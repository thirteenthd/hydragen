// engine/src/hydragen/hydragen_v2_serve.cpp - the v2 serve binary (§308 M1b item 2).
//
// WHAT THIS IS: the resident process `serve/server.py` drives over its line protocol, built on the v2 core
// only - ModelCore + VramPool + PagedKvPool + StreamStatePool + PrefixRadixIndex + CompositionHook +
// WideBatchExecutor.  `strata_engine` is still not on the link line: the serve loop is written here against
// the same objects the standalone harness drives, not against the abandoned generation pipeline.
//
// THE PROTOCOL SUBSET (the grammar server.py's StrataEngine writes and reads):
//   out:  READY <max_context> stop            (this engine honours STOP / BSTOP; no hold, no holdb)
//         INFO ...                            (startup facts for the monitor)
//         T <id> / DONE ...                   (a GEN-origin request's token stream and its end line)
//         BT <slot> <id> / BDONE <slot> <produced> <finish> <ms>   (a BGEN-origin slot)
//         PP <done> <total> <ms> <tok/s>      (prompt-read progress, solo requests)
//         BSTAT <windows> <rows> 0 <elapsed_ms>                     (idle heartbeat; never during a request)
//         BADM <slot> 1                       (the slot was busy: the server tries another one, #1994)
//         ERR <reason>                        (this request is refused; no DONE follows)
//   in:   GEN <max_new> [k=v ...] <ids ...> / BGEN <slot> <max_new> [k=v ...] <ids ...>
//         STOP / BSTOP <slot> / QUIT
//
// THE SCHEDULER (M1b item 1, first form): every in-flight request owns one slot; every window is ONE wide
// batch with one row per active slot, so C concurrent streams cost one window, not C.  A slot that finishes
// leaves the next window; a request that arrives joins it.  T <= 16 is the executor's law, so --batch is
// capped at kWindowMaxT and a BGEN onto a busy slot is refused with BADM rather than queued behind a full
// window - the refusal is what the server turns into a structured OVERLOADED answer.
//
// WHAT IS NOT HERE YET, SAID PLAINLY: the prompt is read one cell per window (BulkPrefillPass, M1b item 1c,
// replaces that), and there is no drafter, no session save/restore, no prompt-cache and no vision path.  A
// config that asks for those gets a note at start-up, not a silent ignore.
#include "hydragen/composition.hpp"
#include "hydragen/model_core.hpp"
#include "hydragen/paged_kv.hpp"
#include "hydragen/step_executor.hpp"
#include "hydragen/vram_pool.hpp"

#include "strata/core/geometry.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_runtime_api.h>

#include <poll.h>
#include <errno.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <mutex>
#include <queue>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace hydragen;
using strata::core::kCompiledGeometry;

std::atomic<bool> g_stop_run{false};
void on_signal(int) { g_stop_run = true; }

double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ------------------------------------------------------------------ options
struct Options {
    std::string pack_dir, native_gguf, ple_gguf, expert_profile;
    std::string gdn_state = "bf16";
    int64_t max_context = 16384;
    int batch = 4;
    bool hits = true;
    int64_t tier_mib = 0;            // 0: everything the pools leave, minus the reserve
    int64_t reserve_mib = 640;
    bool residency = true;           // §308 M1b: the L4 epoch swap over the tier (with --hits)
    std::vector<int64_t> eos_ids;    // --eos-ids: the reply-end ids this tokenizer uses (empty: the family default)
    int64_t max_new_default = 0;     // --max-new: the budget a request line does not name
    int64_t res_epoch = 32, res_swaps = 384;
    // §320 defect 2: the tier retarget the prompt read earns, at the prompt->decode transition.  The figure is
    // that epoch's swap budget floor for the whole network (0 = the steady-state epoch budget); -1 disables
    // the break.  A swap is one host->device blob copy queued on the window stream, so the floor is bounded by
    // PCIe, not by enthusiasm: 3,840 slots is ~7.5 GB, which is why the sweep, not the default, carries it.
    int64_t res_break_swaps = 0;
    int64_t prefill_chunk = 16;        // prompt cells per stream per window (0/1 = the M1a one-token arm)
    std::vector<std::string> ignored;
};

// The flags a canonical serve config carries that the v2 core has no answer for.  They are reported, never
// silently accepted: a gate that reads "spec 4" off a config and gets no drafter must not be able to miss it.
bool takes_value(const std::string& f) {
    static const char* kv[] = {"--max-context", "--batch", "--expert-cache", "--kv", "--spec", "--prefill",
        "--prefill-until", "--pcie-frac", "--adapt-swaps", "--expert-cache-cpu-order", "--mtp-gguf",
        "--dflash2-gguf", "--draft-conf", "--draft-vocab", "--prompt-cache", "--conversation-cache",
        "--park", "--park-budget", "--park-min-tokens", "--epoch-cache", "--gdn-state", "--expert-profile",
        "--pack", "--native", "--ple", "--ple-gguf", "--tokens-file", "--max-new", "--max-tokens",
        "--logits-out", "--threads", "--reserve", "--gpus", "--layer-split", "--vision-engine",
        "--prompt-chunk", "--reserve-vram-mib", "--slot-ckpt-pool", "--dec-batch", "--seed",
        "--vram-reserve-mib", "--eos-ids", "--max-new", "--mtp", "--mtp-gguf", "--spec-min-p",
        "--min-p", "--penalty-repeat", "--penalty-freq", "--penalty-presence",
        "--conversation-cache-mib", "--conversation-cache-slots", "--conversation-cache-min-free-mib",
        "--expert-profile-save", "--adapt-every", "--adapt-decay", "--adapt-async", "--prefill-until",
        "--kv-resident"};
    for (const char* k : kv) if (f == k) return true;
    return false;
}

bool parse_args(int argc, char** argv, Options& o, std::string& err) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const std::string v = (i + 1 < argc) ? argv[i + 1] : std::string();
        auto take = [&](const char* name) { if (v.empty()) { err = std::string(name) + " wants a value"; return false; } return true; };
        if (a == "--serve") continue;
        else if (a == "--pack") { if (!take("--pack")) return false; o.pack_dir = v; i += 1; }
        else if (a == "--native") { if (!take("--native")) return false; o.native_gguf = v; i += 1; }
        else if (a == "--ple" || a == "--ple-gguf") { if (!take("--ple")) return false; o.ple_gguf = v; i += 1; }
        else if (a == "--expert-profile") { if (!take("--expert-profile")) return false; o.expert_profile = v; i += 1; }
        else if (a == "--gdn-state") { if (!take("--gdn-state")) return false; o.gdn_state = v; i += 1; }
        else if (a == "--max-context") { if (!take("--max-context")) return false; o.max_context = atoll(v.c_str()); i += 1; }
        else if (a == "--batch") { if (!take("--batch")) return false; o.batch = atoi(v.c_str()); i += 1; }
        else if (a == "--expert-cache") { if (!take("--expert-cache")) return false; i += 1; }   // the tier is sized in MiB here
        else if (a == "--hits") o.hits = true;
        else if (a == "--no-hits") o.hits = false;
        else if (a == "--tier-mib") { if (!take("--tier-mib")) return false; o.tier_mib = atoll(v.c_str()); i += 1; }
        else if (a == "--no-residency") o.residency = false;
        else if (a == "--prefill-chunk") { if (!take("--prefill-chunk")) return false; o.prefill_chunk = atoll(v.c_str()); i += 1; }
        else if (a == "--residency-epoch") { if (!take("--residency-epoch")) return false; o.res_epoch = atoll(v.c_str()); i += 1; }
        else if (a == "--residency-swaps") { if (!take("--residency-swaps")) return false; o.res_swaps = atoll(v.c_str()); i += 1; }
        else if (a == "--residency-break-swaps") {
            if (!take("--residency-break-swaps")) return false; o.res_break_swaps = atoll(v.c_str()); i += 1;
        }
        else if (a == "--reserve-vram-mib" || a == "--reserve" || a == "--vram-reserve-mib") {
            if (!take("--reserve")) return false; o.reserve_mib = atoll(v.c_str()); i += 1;
        }
        // (3) the fixed-completion leg arms an id above every vocab id; (4) the budget it declares.
        else if (a == "--eos-ids") {
            if (!take("--eos-ids")) return false;
            std::istringstream vs(v);
            std::string one;
            while (std::getline(vs, one, ',')) if (!one.empty()) o.eos_ids.push_back(atoll(one.c_str()));
            i += 1;
        }
        else if (a == "--max-new") { if (!take("--max-new")) return false; o.max_new_default = atoll(v.c_str()); i += 1; }
        else if (a.rfind("--", 0) == 0) {
            o.ignored.push_back(a);
            if (takes_value(a) && !v.empty() && v.rfind("--", 0) != 0) i += 1;
        }
        // a bare token list or a stray positional: serve takes none, so it is noted, not guessed at
        else o.ignored.push_back(a);
    }
    if (o.pack_dir.empty() || o.native_gguf.empty()) { err = "--pack and --native are required"; return false; }
    if (o.batch < 1) o.batch = 1;
    if (o.batch > (int) strata::kernels::kWindowMaxT) o.batch = (int) strata::kernels::kWindowMaxT;
    if (o.max_context < 512) o.max_context = 512;
    return true;
}

// ------------------------------------------------------------------ the request line
struct RequestLine {
    bool ok = false;
    bool is_batch = false;
    int slot = -1;
    int64_t max_new = 0;
    std::vector<int32_t> ids;
    // the sampling keys server.py writes into the line
    double temperature = 0.0;
    int top_k = -1;
    double top_p = 1.0;
    uint64_t seed = 0;
    bool ignore_eos = false;
    std::string raw_key_unsupported;
};

RequestLine parse_request(const std::string& line) {
    RequestLine r;
    std::istringstream ss(line);
    std::string head;
    ss >> head;
    if (head == "GEN") r.is_batch = false;
    else if (head == "BGEN") { r.is_batch = true; if (!(ss >> r.slot)) return r; }
    else return r;
    if (!(ss >> r.max_new)) return r;
    std::string tok;
    while (ss >> tok) {
        const std::string eq = tok.substr(0, tok.find('='));
        const bool is_key = tok.find('=') != std::string::npos && !tok.empty() &&
                            (std::isdigit((unsigned char) tok[0]) == 0);
        if (is_key) {
            const std::string val = tok.substr(eq.size() + 1);
            if (eq == "temperature") r.temperature = atof(val.c_str());
            else if (eq == "top_k") r.top_k = atoi(val.c_str());
            else if (eq == "top_p") r.top_p = atof(val.c_str());
            else if (eq == "seed") r.seed = strtoull(val.c_str(), nullptr, 10);
            else if (eq == "ignore_eos") r.ignore_eos = atoi(val.c_str()) != 0;
            else if (eq == "prefill") { /* prefill=1: prompt only; the answer is the last logit, not a token */ }
            else if (r.raw_key_unsupported.empty()) r.raw_key_unsupported = eq;
            continue;
        }
        // server.py writes the prompt as ONE comma-joined blob ("1,2,3"); a hand driver may space them.
        std::istringstream ids(tok);
        std::string one;
        while (std::getline(ids, one, ',')) {
            if (one.empty()) continue;
            r.ids.push_back((int32_t) atoi(one.c_str()));
        }
    }
    r.ok = !r.ids.empty();
    return r;
}

// ------------------------------------------------------------------ a slot
struct Slot {
    bool active = false;
    bool solo = false;                 // GEN-origin: T/DONE.  BGEN-origin: BT/BDONE.
    int id = 0;
    std::vector<int32_t> toks;         // prompt, then every sampled token
    int64_t prompt_tokens = 0;
    int64_t pos = 0;                   // next cell to write
    int64_t max_new = 0, produced = 0;
    bool ignore_eos = false, stop_req = false;
    double t_start = 0, t_first = 0;
    int64_t prompt_ms = 0, decode_ms = 0;
    // a BGEN-origin slot answers its read and its first token on the CONTROL stream (T + DONE), exactly as a solo
    // request does; only the tokens after that travel as BT/BDONE.  The wrapper's batch path is built on that.
    bool admission_done = false;
    double t_admission = 0;
    // the sampling the request asked for
    double temperature = 0.0;
    int top_k = -1;
    double top_p = 1.0;
    uint64_t seed = 0;
    std::mt19937_64 rng;                       // seeded at request start: a `seed=` request is reproducible
    CompositionHook::Stats start_stats{};      // the hook counters at request start, for the DONE deltas
    // pages
    std::vector<PageId> sealed, cur, held_new;
    std::vector<uint64_t> keys;
    bool tables_pushed = false;
};

struct Engine {
    Options o;
    std::string err;
    ModelCore mc;
    VramPool pool;
    PagedKvPool kv;
    StreamStatePool states;
    PrefixRadixIndex radix;
    CompositionHook hook;
    WideBatchExecutor ex;
    std::vector<Slot> slots;
    KvPageGeometry geo{};
    int64_t n_qsa = 0;
    std::vector<int64_t> eos_ids;
    // telemetry
    int64_t windows = 0, rows_total = 0, requests = 0, refused = 0;
    double ms_window_sum = 0.0;
    int64_t hits_lookups = 0, hits_hits = 0;
};

// ------------------------------------------------------------------ sampling
// The sampled path keeps at most 64 candidates, exactly as the shipped engine's does: one pass over the row
// holding an ascending top-k, so the cost is n_vocab comparisons plus the rare improvement.
int32_t sample_row(const float* logits, int64_t n_vocab, Slot& s, std::mt19937_64& rng) {
    if (s.temperature <= 0.0) {
        int64_t best = 0;
        float bv = logits[0];
        for (int64_t v = 1; v < n_vocab; ++v) if (logits[v] > bv) { bv = logits[v]; best = v; }
        return (int32_t) best;
    }
    const int want = s.top_k > 0 ? std::min(s.top_k, 64) : 64;
    std::vector<std::pair<float, int>> top;
    top.reserve((size_t) want + 1);
    for (int64_t v = 0; v < n_vocab; ++v) {
        const float lg = logits[v] / (float) s.temperature;
        if ((int) top.size() < want) {
            size_t at = 0;
            while (at < top.size() && top[at].first < lg) ++at;
            top.insert(top.begin() + (long) at, {lg, (int) v});
        } else if (lg > top.front().first) {
            size_t at = 1;
            while (at < top.size() && top[at].first < lg) ++at;
            top.front() = {lg, (int) v};
            std::rotate(top.begin(), top.begin() + 1, top.begin() + (long) at);
        }
    }
    // ascending, so the mass is walked from the top down; exp() against the largest keeps it finite
    const double mx = (double) top.back().first;
    double sum = 0.0;
    for (auto& c : top) sum += std::exp((double) c.first - mx);
    double cut = sum;
    if (s.top_p < 1.0) {
        double acc = 0.0;
        for (size_t i = top.size(); i-- > 0;) {
            acc += std::exp((double) top[i].first - mx);
            if (acc >= s.top_p * sum) { cut = acc; break; }
        }
    }
    std::uniform_real_distribution<double> u(0.0, cut);
    const double pick = u(rng);
    double acc = 0.0;
    for (size_t i = top.size(); i-- > 0;) {
        acc += std::exp((double) top[i].first - mx);
        if (acc >= pick) return (int32_t) top[i].second;
    }
    return (int32_t) top.back().second;
}

// ------------------------------------------------------------------ pages
bool claim_page(Engine& E, Slot& r) {
    r.cur.assign((size_t) E.n_qsa, kNoPage);
    for (int64_t q = 0; q < E.n_qsa; ++q) {
        r.cur[(size_t) q] = E.kv.alloc_page((int) q);
        if (r.cur[(size_t) q] == kNoPage) return false;
        r.held_new.push_back(r.cur[(size_t) q]);
    }
    return true;
}

void seal_pages(Engine& E, Slot& r, int64_t logical) {
    const int32_t* toks = r.toks.data() + logical * E.geo.page_tokens;
    const uint64_t parent = r.keys.empty() ? 0 : r.keys[(size_t) logical - 1];
    const uint64_t key = PrefixRadixIndex::seal_key(parent, toks, E.geo.page_tokens);
    r.keys.push_back(key);
    for (int64_t q = 0; q < E.n_qsa; ++q) {
        bool deduped = false;
        const PageId owner = E.radix.seal_page(E.kv, (int) q, key, toks, r.cur[(size_t) q], deduped);
        if (deduped) for (auto& p : r.held_new)
            if (p == r.cur[(size_t) q]) { p = kNoPage; break; }
        r.sealed.push_back(owner);
    }
    r.cur.clear();
}

bool push_tables(Engine& E, Slot& r) {
    std::vector<PageId> all = r.sealed;
    for (PageId p : r.cur) all.push_back(p);
    return E.hook.update_pages(r.id, all, E.err);
}

// ------------------------------------------------------------------ slot end
// HYDRAGEN_V2_SERVE_TRACE=1 mirrors the protocol to the log: what arrived, what was parsed, what was
// answered.  Diagnostics only; a gate run never sets it, and it never changes what the engine sends.
static bool v2_trace() { static int t = -1; if (t < 0) t = getenv("HYDRAGEN_V2_SERVE_TRACE") ? 1 : 0; return t == 1; }
static void trace_in(const char* what, const std::string& s) {
    if (!v2_trace()) return;
    std::fprintf(stderr, "trace %s: %s\n", what, s.substr(0, 140).c_str());
    std::fflush(stderr);
}


// The frozen engine's VRAM-pressure warning (issue #2065), at the same place in the request: the v1 core prints
// it when the card has less than 512 MiB free as a request starts, and the frozen gate counts those lines.
static int64_t g_reserve_mib = 640;   // the --vram-reserve-mib in force, for the advice in the warning
static void warn_vram_pressure() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return;
    const long long free_mib = (long long) (free_b >> 20);
    if (free_mib >= 512) return;
    std::fprintf(stderr, "strata serve: WARNING: only %lld MiB of VRAM free at the start of this request "
                         "(below 512 MiB): when the card is this full the driver can page GPU memory to system "
                         "RAM, decode falls to a few tok/s and a window may never finish (#2065). Add "
                         "--vram-reserve-mib %lld to the config's args, or lower --max-context / --batch\n",
                 free_mib, (long long) g_reserve_mib + 512);
    std::fflush(stderr);
}

void end_slot(Engine& E, Slot& r, const char* finish, bool announce = true) {
    if (!r.active) return;
    if (v2_trace()) {
        std::fprintf(stderr, "trace end: slot=%d solo=%d finish=%s produced=%lld pos=%lld prompt=%lld\n",
                     r.id, r.solo ? 1 : 0, finish, (long long) r.produced, (long long) r.pos,
                     (long long) r.prompt_tokens);
        std::fflush(stderr);
    }
    r.decode_ms = (int64_t) (now_ms() - (r.t_first ? r.t_first : r.t_start));
    const auto& st = E.hook.stats();
    const long long hit_e = (long long) (st.hit_entries - r.start_stats.hit_entries);
    const long long look = (long long) ((st.hit_entries + st.miss_entries) -
                                        (r.start_stats.hit_entries + r.start_stats.miss_entries));
    if (r.solo && announce) {
        // DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <drafts_accepted> <drafts_offered>
        //      <reused> <hits> <lookups> <ram_blobs> <file_blobs> <file_mb> <prompt_read>
        std::printf("DONE %lld %lld %lld %lld %s 0 0 0 %lld %lld %lld %lld 0 %lld\n",
                    (long long) r.produced, (long long) r.prompt_tokens, (long long) r.prompt_ms,
                    (long long) r.decode_ms, finish,
                    hit_e, look, (long long) 0, (long long) 0, (long long) r.prompt_tokens);
    } else if (announce) {
        std::printf("BDONE %d %lld %s %.1f\n", r.id, (long long) r.produced, finish,
                    (double) (now_ms() - (r.t_admission ? r.t_admission : r.t_start)));
    }
    std::fflush(stdout);
    E.hook.unbind_stream(r.id);
    for (PageId p : r.held_new) if (p != kNoPage) E.kv.release_page(p);
    r = Slot{};
    r.active = false;
}

// ------------------------------------------------------------------ stdin
struct LineSource {
    std::mutex m;
    std::condition_variable cv;
    std::queue<std::string> q;
    bool eof = false;
};

void reader_loop(LineSource& src) {
    // Poll, never park.  A thread blocked in getline on a pipe the driver still holds open is the one shape
    // the process cannot exit past: the census prints, main returns, and exit() waits forever.  With a 200 ms
    // poll the thread leaves on QUIT (g_stop_run) or on stdin closing, so main's return is a real exit.
    std::string acc;
    char buf[8192];
    for (;;) {
        struct pollfd pf; pf.fd = 0; pf.events = POLLIN; pf.revents = 0;
        const int pr = ::poll(&pf, 1, 200);
        if (pr < 0) { if (errno == EINTR) continue; break; }
        if (pr == 0) { if (g_stop_run.load()) break; continue; }
        const ssize_t n = ::read(0, buf, sizeof buf);
        if (n == 0) break;                                  // the driver closed stdin
        if (n < 0) { if (errno == EINTR) continue; break; }
        for (ssize_t i = 0; i < n; ++i) {
            if (buf[i] != '\n') { acc.push_back(buf[i]); continue; }
            std::string line;
            line.swap(acc);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) {
                {
                    std::lock_guard<std::mutex> g(src.m);
                    src.q.push(std::move(line));
                }
                src.cv.notify_all();
            }
        }
    }
    { std::lock_guard<std::mutex> g(src.m); src.eof = true; }
    src.cv.notify_all();
}

bool handle_line(Engine& E, const std::string& line, std::mt19937_64& rng) {
    if (line == "QUIT" || line == "BYE") { g_stop_run = true; return false; }
    if (line == "STOP") {
        for (auto& r : E.slots) if (r.active && r.solo) r.stop_req = true;
        return true;
    }
    if (line.rfind("BSTOP ", 0) == 0) {
        const int b = atoi(line.c_str() + 6);
        if (b >= 0 && b < (int) E.slots.size()) E.slots[(size_t) b].stop_req = true;
        return true;
    }
    if (line.rfind("VRAM", 0) == 0) {           // the elastic-KV command: v2 sizes its pools at open
        trace_in("VRAM", line);
        std::printf("VRAM refused: the v2 core sizes its pools at start\n");
        std::fflush(stdout);
        return true;
    }
    if (line.rfind("INFO", 0) == 0) return true;
    trace_in("in", line);
    RequestLine rq = parse_request(line);
    if (!rq.ok) { trace_in("unparsed", line); return true; }   // an unknown line: never answer with a guess
    if (v2_trace()) {
        std::fprintf(stderr, "trace parsed: batch=%d slot=%d max_new=%lld ids=%zu temperature=%g ignore_eos=%d%s%s\n",
                     rq.is_batch ? 1 : 0, rq.slot, (long long) rq.max_new, rq.ids.size(), rq.temperature,
                     rq.ignore_eos ? 1 : 0,
                     rq.raw_key_unsupported.empty() ? "" : " first-unsupported-key=",
                     rq.raw_key_unsupported.empty() ? "" : rq.raw_key_unsupported.c_str());
        std::fflush(stderr);
    }
    int slot = -1;
    if (rq.is_batch) {
        if (rq.slot < 0 || rq.slot >= (int) E.slots.size()) {
            trace_in("out BADM slot-out-of-range", line);
            std::printf("BADM %d 1\n", rq.slot); std::fflush(stdout); ++E.refused; return true;
        }
        if (E.slots[(size_t) rq.slot].active) {
            trace_in("out BADM slot-busy", line);
            std::printf("BADM %d 1\n", rq.slot); std::fflush(stdout); ++E.refused; return true;
        }
        slot = rq.slot;
    } else {
        for (size_t i = 0; i < E.slots.size(); ++i)
            if (!E.slots[i].active) { slot = (int) i; break; }
        if (slot < 0) {
            std::printf("ERR OVERLOADED no free slot\n"); std::fflush(stdout); ++E.refused; return true;
        }
    }
    if (v2_trace()) {
        std::fprintf(stderr, "trace admitted: slot=%d solo=%d\n", slot, rq.is_batch ? 0 : 1);
        std::fflush(stderr);
    }
    Slot& r = E.slots[(size_t) slot];
    r = Slot{};
    warn_vram_pressure();
    r.active = true;
    r.id = slot;
    r.solo = !rq.is_batch;
    r.toks = rq.ids;
    r.prompt_tokens = (int64_t) rq.ids.size();
    r.pos = 0;
    r.max_new = rq.max_new > 0 ? rq.max_new
              : (E.o.max_new_default > 0 ? E.o.max_new_default : E.o.max_context);
    r.ignore_eos = rq.ignore_eos;
    r.temperature = rq.temperature;
    r.top_k = rq.top_k;
    r.top_p = rq.top_p;
    r.seed = rq.seed;
    r.rng.seed(rq.seed ? rq.seed : (uint64_t) (E.requests * 1000003u + (unsigned) slot + 0x5deece66dull));
    r.start_stats = E.hook.stats();
    r.t_start = now_ms();
    if (r.prompt_tokens > E.o.max_context) {
        std::printf("ERR prompt %lld exceeds the context %lld\n",
                    (long long) r.prompt_tokens, (long long) E.o.max_context);
        std::fflush(stdout);
        r = Slot{};
        return true;
    }
    if (!E.hook.bind_stream(slot, {}, E.err)) {
        std::printf("ERR bind: %s\n", E.err.c_str()); std::fflush(stdout);
        r = Slot{};
        return true;
    }
    // bind_stream's last step is update_pages(stream, {}): the tables exist and are empty.  From here every
    // page the slot claims has to ride a push_tables, which run_window does on the window that claims it.
    r.tables_pushed = true;
    ++E.requests;
    (void) rng;
    return true;
}

// ------------------------------------------------------------------ the window
bool run_window(Engine& E) {
    std::vector<CompositionHook::WindowRow> wrows;
    std::vector<StepRow> srows;
    int n_feeding = 0;
    for (const auto& r : E.slots) if (r.active && r.pos < (int64_t) r.toks.size()) ++n_feeding;
    // UnifiedScheduler fairness: the row budget is the window's, not the first stream's.  A stream claims at
    // most floor(kWindowMaxT / feeding_streams) prompt cells, so four streams take four cells each and a lone
    // stream still takes sixteen.  Without this a chunked prefill starves every other slot.
    const int64_t share = std::max<int64_t>(1, (int64_t) strata::kernels::kWindowMaxT / std::max(1, n_feeding));
    for (auto& r : E.slots) {
        if (!r.active || r.pos >= (int64_t) r.toks.size()) continue;
        const int64_t pos = r.pos;
        // A stream inside its prompt rides several rows of this window.  The composition's row law is 'each
        // row is that stream's next cell' and begin_window advances pos_next per row, so these rows are
        // exactly consecutive cells; the GDN state is per stream and the recurrence walks the rows in order
        // against it, so the chain is the one the one-token windows walked.  The block stops at the prompt's
        // last cell: an answer token does not exist until its window ran.
        const int64_t chunk = std::max<int64_t>(0, E.o.prefill_chunk);
        int64_t want = 1;
        if (chunk > 1 && pos < r.prompt_tokens)
            want = std::min({chunk, share, r.prompt_tokens - pos,
                             (int64_t) strata::kernels::kWindowMaxT - (int64_t) wrows.size()});
        if (want < 1) continue;   // the window's row budget is spent; this slot rides the next window
        bool claimed = false;
        for (int64_t k = 0; k < want; ++k) {
            const int64_t p = pos + k;
            if (p > 0 && p % E.geo.page_tokens == 0) seal_pages(E, r, p / E.geo.page_tokens - 1);
            if (p % E.geo.page_tokens == 0) {
                if (!claim_page(E, r)) {
                    trace_in("out ERR pool refused a KV page", "");
                    std::printf("ERR OVERLOADED the pool refused a KV page\n");
                    std::fflush(stdout);
                    return false;
                }
                claimed = true;
            }
            CompositionHook::WindowRow w;
            w.stream_id = r.id; w.token = r.toks[(size_t) p]; w.pos = p; w.first = (p == 0);
            wrows.push_back(w);
            StepRow sr; sr.stream_id = r.id; sr.tokens = 1; sr.prefix_cells = p; sr.decode = true;
            srows.push_back(sr);
        }
        if (claimed) {
            // The hook's kernel-visible page table is filled at bind and re-uploaded by update_pages.  A stream
            // that claims a page and never pushes its table writes the window's K/V into a slot the attention
            // gather cannot name (page_table stays all -1, slot_tab never written), so every row after the first
            // attends to nothing and the head answers from local GDN/PLE state alone: wrong logits, from token
            // one.  The standalone harness has always pushed on claim (`if (claimed && !push_tables(s))`); the
            // serve loop claimed the same law in words and gated it on a flag nothing ever set.
            if (!push_tables(E, r)) { std::printf("ERR tables: %s\n", E.err.c_str()); return false; }
        }
    }
    if (v2_trace()) {
        std::fprintf(stderr, "trace window: rows=%zu feeding=%d", wrows.size(), n_feeding);
        for (const auto& r : E.slots)
            if (r.active) std::fprintf(stderr, " [slot %d pos=%lld toks=%zu prompt=%lld max_new=%lld produced=%lld]",
                                       r.id, (long long) r.pos, r.toks.size(), (long long) r.prompt_tokens,
                                       (long long) r.max_new, (long long) r.produced);
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
    }
    if (wrows.empty()) return true;
    StepBatch batch; batch.rows = srows;
    if (!E.hook.begin_window(wrows, E.ex.stream(), E.err)) {
        std::printf("ERR begin_window: %s\n", E.err.c_str()); return false;
    }
    WideBatchExecutor::Stats st;
    if (!E.ex.run(batch, StreamDeviceTable{}, st, E.err)) {
        std::printf("ERR run: %s\n", E.err.c_str()); return false;
    }
    if (!E.hook.finish_window(wrows, E.ex.stream(), E.err)) {
        std::printf("ERR finish_window: %s\n", E.err.c_str()); return false;
    }
    if (cudaStreamSynchronize(E.ex.stream()) != cudaSuccess) { std::printf("ERR sync\n"); return false; }
    ++E.windows;
    E.rows_total += (int64_t) wrows.size();
    E.ms_window_sum += st.ms_window;

    // PP: prompt progress, one line per slot per window that read prompt cells.  server.py's #481 watchdog
    // ends an engine that prints nothing for silence_s + tokens/PP_FLOOR_TOK_S (300 + 335 s on a 16,763-token
    // prompt) unless a PP line resets it; a v2 prompt block is exactly the chunk that line reports.
    {
        std::vector<int64_t> hi(E.slots.size(), -1);
        for (const auto& w : wrows) {
            Slot& pr = E.slots[(size_t) w.stream_id];
            if (w.pos < pr.prompt_tokens && w.pos + 1 > hi[(size_t) w.stream_id])
                hi[(size_t) w.stream_id] = w.pos + 1;
        }
        for (size_t i = 0; i < E.slots.size(); ++i) {
            if (hi[i] < 0) continue;
            Slot& pr = E.slots[i];
            std::printf("PP %lld %lld %.1f\n", (long long) hi[i], (long long) pr.prompt_tokens,
                        (double) (now_ms() - pr.t_start));
        }
        std::fflush(stdout);
    }

    const int64_t n_vocab = kCompiledGeometry.n_vocab;
    std::vector<float> row((size_t) n_vocab);
    for (size_t wi = 0; wi < wrows.size(); ++wi) {
        CompositionHook::WindowRow& w = wrows[wi];
        Slot& r = E.slots[(size_t) w.stream_id];
        const int64_t fed = w.pos;            // the row's own cell: a chunked window has several per slot
        // The row's OWN logits.  logits_dev(stream) is the per-stream copy finish_window fills in row order,
        // so with a chunked prompt block every row of that slot reads the block's LAST row - the answer token
        // happens to be right (the block stops at the prompt's last cell) but every other row of the block is
        // the wrong row's distribution.  head_logits_ holds one row per window row; read it by row index, the
        // way the standalone harness does.
        const float* lg = E.hook.logits_row(wi);
        if (!lg) { std::printf("ERR no logits for slot %d\n", r.id); return false; }
        cudaMemcpy(row.data(), lg, (size_t) n_vocab * 4, cudaMemcpyDeviceToHost);
        if (r.pos + 1 >= r.prompt_tokens && !r.t_first) {
            r.t_first = now_ms();
            r.prompt_ms = (int64_t) (r.t_first - r.t_start);
        }
        std::mt19937_64* use = &r.rng;
        const int32_t best = sample_row(row.data(), n_vocab, r, *use);
        ++r.pos;
        // A prompt position feeds the model and answers nothing.  The answer starts at the position
        // after the last prompt token; counting prompt positions against max_new ended the request
        // inside its own prompt (first smoke: a 96-token prompt with max_new 40 stopped at 40).
        if (fed + 1 >= r.prompt_tokens) {
            ++r.produced;
            // The prompt read just ended for this slot, and its routed census is the census the reply routes.
            // Say so now: the epoch cadence is counted in windows, a decode window is one cell, so left alone
            // the tier's next decision lands `epoch_windows` decoded tokens in - the warm-up transient §320
            // measured at ~30 ms/token over the first ~30-90 tokens of every reply.
            if (r.produced == 1 && E.o.res_break_swaps >= 0)
                E.hook.residency_break(E.o.res_break_swaps);
            const bool eos = std::find(E.eos_ids.begin(), E.eos_ids.end(), best) != E.eos_ids.end();
            if (v2_trace()) {
                std::fprintf(stderr, "trace out %s: slot=%d tok=%d fed=%lld produced=%lld\n",
                             r.solo ? "T" : "BT", r.id, (int) best, (long long) fed, (long long) r.produced);
                std::fflush(stderr);
            }
            if (r.solo || !r.admission_done) {
                // The read's answer: the token and the read's figures, on the control stream.  A batch slot's
                // first token is its admission token; the wrapper releases its control turn on the DONE and
                // only then starts reading the slot's BT queue.
                std::printf("T %d\n", (int) best);
                if (!r.solo) {
                    const auto& hs = E.hook.stats();
                    const long long hit_e = (long long) (hs.hit_entries - r.start_stats.hit_entries);
                    const long long look = (long long) ((hs.hit_entries + hs.miss_entries) -
                                                        (r.start_stats.hit_entries + r.start_stats.miss_entries));
                    std::printf("DONE 1 %lld %lld 0 length 0 0 0 %lld %lld %lld %lld 0 %lld\n",
                                (long long) r.prompt_tokens, (long long) r.prompt_ms,
                                hit_e, look, (long long) 0, (long long) 0, (long long) r.prompt_tokens);
                    r.admission_done = true;
                    r.t_admission = now_ms();
                    // The admission's answer closes with BADM <slot> <cont>: the wrapper's control reader returns
                    // on it, and cont says whether the slot goes on with BT/BDONE or the reply ended here.
                    const bool over = eos && !r.ignore_eos;
                    const bool cont = !r.stop_req && r.produced == 1 && r.max_new > 1 && !over;
                    std::printf("BADM %d %d\n", r.id, cont ? 1 : 0);
                    trace_in("out BADM (the batch admission's answer)", "");
                    if (!cont) { end_slot(E, r, over ? "eos" : "length", false); continue; }
                }
            } else {
                std::printf("BT %d %d\n", r.id, (int) best);
            }
            std::fflush(stdout);
            if (eos && !r.ignore_eos) { end_slot(E, r, "eos"); continue; }
            if (r.produced >= r.max_new) { end_slot(E, r, "length"); continue; }
            if (r.stop_req) { end_slot(E, r, "stop"); continue; }
            r.toks.push_back(best);
        }
    }
    return true;
}


}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    Options o;
    std::string err;
    if (!parse_args(argc, argv, o, err)) { std::fprintf(stderr, "ERR %s\n", err.c_str()); return 2; }
    Engine E;
    E.o = o;
    E.slots.resize((size_t) o.batch);
    for (size_t i = 0; i < E.slots.size(); ++i) E.slots[i].id = (int) i;

    std::fprintf(stderr, "hydragen v2 serve: batch=%d max-context=%lld gdn=%s hits=%d\n",
                o.batch, (long long) o.max_context, o.gdn_state.c_str(), (int) o.hits);
    for (const auto& f : o.ignored) std::fprintf(stderr, "hydragen v2 serve: note, %s is not implemented by the v2 core\n", f.c_str());

    ModelCore::Config mc;
    mc.pack_dir = o.pack_dir;
    mc.native_shards = {o.native_gguf};
    if (!o.ple_gguf.empty()) mc.native_shards.push_back(o.ple_gguf);
    mc.expert_profile = o.expert_profile;
    if (!E.mc.open(mc, E.err)) { std::fprintf(stderr, "ERR model load: %s\n", E.err.c_str()); return 3; }

    E.geo = KvPageGeometry::for_model(kCompiledGeometry, 64, E.err);
    E.n_qsa = kCompiledGeometry.n_qsa_layers();
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    g_reserve_mib = o.reserve_mib;
    const int64_t reserve = o.reserve_mib * (1 << 20);
    if (!E.pool.open((int64_t) free_b - reserve, 0, E.err)) { std::fprintf(stderr, "ERR pool open: %s\n", E.err.c_str()); return 3; }
    if (!E.kv.open(E.geo, E.pool, 65536, E.err)) { std::fprintf(stderr, "ERR kv open: %s\n", E.err.c_str()); return 3; }
    if (!E.states.open(kCompiledGeometry, E.pool, E.err, o.gdn_state != "fp32"))
        { std::fprintf(stderr, "ERR states open: %s\n", E.err.c_str()); return 3; }

    CompositionHook::Config hc;
    hc.max_cells = (o.max_context + 63) / 64 * 64;
    hc.gdn_bf16 = o.gdn_state != "fp32";
    hc.use_hits = o.hits;
    hc.ple_gguf = o.ple_gguf;
    hc.native_gguf = o.native_gguf;
    // §308 M1b: the tier starts from the learned profile and the epoch swap retargets it at the traffic this
    // server is actually serving.  The trace on the standalone arm says the profile's ranking is the limit,
    // not the slots: 672 of 3,936 pairs overlap the C4 run's own hot set, and a per-layer LRU on the same
    // slots is worth 84.6 percent against the fill's 9.6.
    hc.residency.enabled = o.hits && o.residency;
    hc.residency.epoch_windows = o.res_epoch;
    hc.residency.max_swaps_per_epoch = o.res_swaps;
    if (o.hits) {
        const int64_t budget = o.tier_mib > 0 ? o.tier_mib * (1 << 20)
                                              : ((int64_t) free_b - reserve);
        if (!E.mc.open_expert_tier(budget, reserve, E.err))
            { std::fprintf(stderr, "ERR expert tier: %s\n", E.err.c_str()); return 3; }
        if (!E.mc.fill_expert_tier(E.err))
            { std::fprintf(stderr, "ERR expert tier fill: %s\n", E.err.c_str()); return 3; }
    }
    if (!E.hook.open(E.mc, E.kv, E.states, hc, E.err)) { std::fprintf(stderr, "ERR hook open: %s\n", E.err.c_str()); return 3; }
    std::vector<LayerHook*> hs((size_t) kCompiledGeometry.n_layers, &E.hook);
    if (!E.ex.open((int) kCompiledGeometry.n_layers, hs, E.err)) { std::fprintf(stderr, "ERR executor open: %s\n", E.err.c_str()); return 3; }

    // The end-of-reply ids for this tokenizer family (the same set serve/server.py's end_token_ids derives).
    E.eos_ids = {248046, 248044};
    if (!o.eos_ids.empty()) {
        E.eos_ids.clear();
        for (int64_t e : o.eos_ids) E.eos_ids.push_back(e);
        std::fprintf(stderr, "eos ids:");
        for (int64_t e : o.eos_ids) std::printf(" %lld", (long long) e);
        std::fprintf(stderr, " (from --eos-ids; an id above the vocab means no EOS cut)\n");
    }
    // The wrapper sends sampling keys the v2 core has no answer for.  They are named here and counted in the
    // census; a gate that reads a penalty off the config must be able to see that nothing applied it.
    std::fprintf(stderr, "ignored sampling keys (v2 core has no path for them): pen_from, penalty_repeat, "
                "penalty_freq, penalty_presence, min_p, slot_read, hold\n");
    if (o.max_new_default > 0) std::fprintf(stderr, "max-new default: %lld cells\n", (long long) o.max_new_default);

    std::fprintf(stderr, "expert cache %lld slots\n", (long long) E.mc.expert_tier_filled());
    std::fprintf(stderr, "epoch cache: %s (v2 residency: profile fill, then L4 epoch swap every %lld windows)\n",
                hc.residency.enabled ? "on" : "off", (long long) hc.residency.epoch_windows);
    std::fprintf(stderr, "residency break: %s at the prompt->decode transition (epoch swap budget floor %lld)\n",
                o.res_break_swaps >= 0 ? "on" : "off", (long long) o.res_break_swaps);
    std::fprintf(stderr, "prompt chunk: %lld cell%s per stream per window (v2 BulkPrefillPass: a window's rows are\n"
                  "cells, so a prompt block rides one window and its routed experts co-read deduped per layer;\n"
                  "0/1 is the M1a one-token arm)\n",
            (long long) o.prefill_chunk, o.prefill_chunk == 1 ? "" : "s");
    {
        size_t f0 = 0, t0 = 0;
        cudaMemGetInfo(&f0, &t0);
        std::printf("INFO context=%lld kv=pages batch_slots=%d expert_slots=%lld expert_cache_mib=%lld free_mib=%zu\n",
                    (long long) o.max_context, o.batch, (long long) E.mc.expert_tier_filled(),
                    (long long) (E.mc.expert_tier_bytes() >> 20), f0 >> 20);
        // the same numbers for the log: INFO goes to the protocol pipe, and the runner's boot gates -
        // and every later reader of this arm's geometry - read the log file.
        std::fprintf(stderr,
                     "v2 serve geometry: context=%lld kv=pages batch_slots=%d expert_slots=%lld "
                     "expert_cache_mib=%lld free_mib=%zu reserve_mib=%lld tier_mib=%lld\n",
                     (long long) o.max_context, o.batch, (long long) E.mc.expert_tier_filled(),
                     (long long) (E.mc.expert_tier_bytes() >> 20), f0 >> 20,
                     (long long) o.reserve_mib, (long long) o.tier_mib);
        std::fflush(stderr);
    }
    std::printf("READY %lld stop\n", (long long) o.max_context);
    std::fflush(stdout);

    LineSource src;
    // Detached on purpose: it is parked in getline on stdin, which only closes when the process is
    // leaving anyway (QUIT, or the server closing the pipe).  A joinable thread destroyed at main's
    // return is std::terminate - the first smoke died that way after an otherwise clean census.
    std::thread(reader_loop, std::ref(src)).detach();
    std::mt19937_64 rng(0x9e3779b97f4a7c15ull);
    double last_beat = now_ms();

    while (!g_stop_run) {
        // Is anything decoding?  This decides whether the loop may idle at all.
        bool any = false;
        for (auto& r : E.slots) if (r.active) { any = true; break; }

        std::vector<std::string> lines;
        {
            std::unique_lock<std::mutex> g(src.m);
            if (src.q.empty() && !src.eof && !any) {
                // idle: no active request.  Wait for work rather than spin.  With slots in flight this wait is
                // a per-window 200 ms tax (measured: 240-250 ms/token at C4 against 57-82 ms windows), so the
                // loop only sleeps when nothing is decoding.
                src.cv.wait_for(g, std::chrono::milliseconds(200));
            }
            while (!src.q.empty()) { lines.push_back(src.q.front()); src.q.pop(); }
            if (src.eof && lines.empty() && !any) break;
        }
        for (const auto& l : lines) if (!handle_line(E, l, rng)) break;
        if (g_stop_run) break;

        if (!any) {
            // The heartbeat only prints with nothing in flight: server.py's batch-slot reader treats
            // an unrecognised line as the engine answering out of step, so a BSTAT that landed between
            // a BGEN and its BDONE would fail the request.  Idle is the only safe place for it.
            if (now_ms() - last_beat >= 5000.0) {
                last_beat = now_ms();
                std::printf("BSTAT %lld %lld 0 %lld\n", (long long) E.windows, (long long) E.rows_total,
                            (long long) 5000);
                std::fflush(stdout);
            }
            continue;
        }
        if (!run_window(E)) {
            for (auto& r : E.slots) if (r.active) end_slot(E, r, "error");
            continue;
        }
    }

    for (auto& r : E.slots) if (r.active) end_slot(E, r, "stop");
    const auto& c = E.ex.census();
    std::fprintf(stderr, "v2 serve census: windows %lld rows %lld mean %.2f ms/window requests %lld refused %lld "
                "spin_wait_nodes %lld split_violations %lld leaks %lld\n",
                (long long) E.windows, (long long) E.rows_total,
                E.windows ? E.ms_window_sum / (double) E.windows : 0.0,
                (long long) E.requests, (long long) E.refused,
                (long long) c.spin_wait_nodes, (long long) c.split_violations,
                (long long) (E.kv.census().leaks + E.pool.leak_count()));
    std::fflush(stdout);
    // Staged, and only under HYDRAGEN_V2_SERVE_TRACE: a teardown that stalls should name the close it stalled
    // in on its own, rather than leaving the next reader to read /proc.
    const bool vtrace = getenv("HYDRAGEN_V2_SERVE_TRACE") != nullptr;
    auto step = [&](const char* what) { if (vtrace) std::fprintf(stderr, "close: %s\n", what); };
    step("executor");   E.ex.close();
    step("hook");       E.hook.close();
    step("kv");         E.kv.close();
    step("states");     E.states.close();
    step("pool");       E.pool.close();
    step("model");      E.mc.close();
    step("done");
    return 0;
}
