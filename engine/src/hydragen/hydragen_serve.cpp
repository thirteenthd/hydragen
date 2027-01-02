// engine/src/hydragen/hydragen_serve.cpp - the serve binary (§308 M1b item 2; named by §487 M7-C).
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
//         BCOK <slot> <tokens>                (§347 M3-1: a BCO-staged prompt is read to its page boundary)
//         BSTAT <windows> <rows> 0 <elapsed_ms>                     (idle heartbeat; never during a request)
//         ERR BGEN: slot <n> is busy (--batch <n>)   (the slot was busy: the server tries another one, #1994)
//         ERR BGEN: no such free slot <n> (--batch <n>)  (the slot index is out of range)
//         ERR <reason>                        (this request is refused; no DONE follows)
//   in:   GEN <max_new> [k=v ...] <ids ...> / BGEN <slot> <max_new> [k=v ...] <ids ...>
//         GENI <max_new> [k=v ...] <file> <ids ...> / BGENI <slot> <max_new> [k=v ...] <file> <ids ...>
//             (v0.3.5 Lane 2: <file> is the encoder's SVE1 embeddings for the prompt's image pads.  The `--vision`
//             flag arms them; without it every GENI / BGENI line is refused with one ERR line.)
//         BCO <slot> <ids ...>                (§347 M3-1: stage a waiting request's prompt into a reserved slot)
//         STOP / BSTOP <slot> / QUIT
//
// THE SCHEDULER (M1b item 1, first form): every in-flight request owns one slot; every window is ONE wide
// batch with one row per active slot, so C concurrent streams cost one window, not C.  A slot that finishes
// leaves the next window; a request that arrives joins it.  T <= 16 is the executor's law, so --batch is
// capped at kWindowMaxT and a BGEN onto a busy slot is refused with an ERR BGEN line rather than queued behind a full
// window - the refusal is what the server turns into a structured OVERLOADED answer.
//
// WHAT IS NOT HERE YET, SAID PLAINLY: the drafter, the session save/restore, the prompt cache and the vision
// path are each an OPT-IN arm of this process, and the INFO line reports which ones a boot actually engaged.
// A config that asks for something the v2 core has no answer for gets a note at start-up, not a silent ignore.
// The vision arm (v0.3.5 Lane 2) is `--vision`: OFF it answers no GENI / BGENI line; ON it reads the encoder's
// embeddings file, hands the bulk pass its vision descriptor and carries the M-RoPE advance through the stream.
// With no `--vision`, no GENI and no BGENI every path here is the one it was before this lane.
#include "hydragen/composition.hpp"
#include "hydragen/hg_env.hpp"        // M6 (§357): unified env lookup + v0.1.0 default-posture predicates
#include "hydragen/drafter_adapter.hpp"
#include "hydragen/layer_schedule.hpp"
#include "hydragen/lora_adapter.hpp"
#include "hydragen/strata_loop_adapter.hpp"
#include "hydragen/model_core.hpp"
#include "hydragen/paged_kv.hpp"
#include "hydragen/basin_kv.hpp"
#include "hydragen/state_io_service.hpp"
#include "hydragen/step_executor.hpp"
#include "hydragen/tap_recorder.hpp"
#include "hydragen/vram_pool.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/platform/memory.hpp"

#include <cuda_runtime_api.h>

#ifdef _WIN32
// M6-Win (§358): MSVC has no poll.h/unistd.h.  NOMINMAX/WIN32_LEAN_AND_MEAN keep windows.h from
// poisoning std::min/std::max across this TU; the reader_loop's _WIN32 branch uses the stdin
// handle primitives (PeekNamedPipe / WaitForSingleObject) and the CRT _read in place of poll/read.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <io.h>
#else
#include <poll.h>
#include <unistd.h>
#endif
#include <errno.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <deque>
#include <filesystem>
#include <unordered_map>
#include <mutex>
#include <queue>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
// M6-Win (§358): MSVC has no POSIX ssize_t; SSIZE_T (basetsd.h, via windows.h) is the same signed
// size type the reader loop below uses.  Guarded: the Linux build keeps the libc typedef.
typedef SSIZE_T ssize_t;
#endif

// §349 M3-3: the P3 bulk-open predicates and the --batch auto floor live in bulk_prefill.cpp (composition.hpp
// is outside this item's authorized set), so this TU declares them the way hydragen_v2_core_test.cpp does.
// One definition, three callers: the fit loop in bulk_open, the per-slot path here, and the unit test.
namespace hydragen {
int64_t v2_bulk_min_free_mib();
int v2_bulk_open_headroom_action(int64_t free_mib, int64_t min_free_mib, int64_t tried_rows);
int64_t v2_pf_borrow_want_open(int64_t want_open, int64_t tier_bytes);
bool v2_bulk_kv_chunk_trip(int64_t active_non_hold, int64_t free_mib, int64_t chunk_kv_mib);
int64_t v2_auto_admit_min_tier_mib(int64_t boot_tier_mib);
int64_t v2_auto_admit_floor(int64_t boot_tier_mib, int64_t env_mib, bool env_set);
int64_t v2_auto_prefix_entries(int64_t cur, int64_t batch_slots, bool batch_auto, bool explicit_set);
int64_t v2_default_prefill_chunk();   // §472 fix 1: the omitted-flag default (7168) lives with the other bulk constants
bool v2_total_is_12gib(size_t total_b);                                  // §472 fix 3: the 12 GB restore pre-check
bool v2_sio_restore_fundable_bytes(int64_t need_bytes, int64_t pool_free_bytes, int64_t driver_free_mib);
// v0.4.0 M13-A Lane 2: the QaSplit time share and the interleave slice width, defined in bulk_prefill.cpp beside
// v2_pf_sm_reserve_cap_rows and graded by the [m13 qasplit_interleave] unit.  Same one-definition, several-callers
// shape: run_bulk_prefill_slot's wave and the serve loop's tick both call them, the unit grades them.
double v2_qasplit_target_share(int n_decoders, int n_prefillers, double s_min);
bool v2_qasplit_should_decode(int n_decoders, int n_prefillers, double ewma_decode_ms, double ewma_prefill_ms,
                              double s_min, bool just_ran_bulk);
int64_t v2_interleave_slice_tokens(int64_t prefill_chunk, int64_t env_slice_tokens, int64_t page_tokens,
                                   int n_decoders);
// v0.4.0 M13-B Lane 2b: the prefill wave's SM-reserve row cap, same one-definition shape as the laws above.
int64_t v2_pf_sm_reserve_cap_rows(int64_t chunk_rows, int sm_total, int sm_reserve, int n_decoders);
// v0.4.0 M13 Lane 2c: the boot-time interleave slice WIDTH resolved from expert residency, same shape again.
// open_expert_tier has already run when serve() asks, so the live slot count and the routed-expert total are
// both known; the [m13 qasplit_interleave] unit grades the same definition the boot runs.
int64_t v2_resolve_interleave_slice_tokens(int64_t env_slice_tokens, bool env_set, int64_t prefill_chunk,
                                           int64_t vram_expert_slots, int64_t total_routed_experts);
int64_t v2_compute_auto_interleave_slice_tokens(int64_t env_slice_tokens, bool env_set,
                                                int64_t prefill_chunk, int64_t page_tokens,
                                                int n_decoders, double win_ms_ewma,
                                                double pre_ms_per_tok_ewma, double target_tpot_ms,
                                                int64_t vram_expert_slots,
                                                int64_t total_routed_experts);
}  // namespace hydragen

namespace {

using namespace hydragen;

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
    /// §446 (M6-Win3): --pool-affinity (auto|p-cores|pcores|all), validated at parse.  Empty = unset:
    /// the resolved posture is CLI --pool-affinity > env HG_POOL_AFFINITY (hg_env_str) > default auto.
    std::string pool_affinity;
    /// §449 (M6-Win4): --threads N, the CPU expert pool's worker count, validated at parse (N >= 1).
    /// 0 = unset: the resolved posture is CLI --threads > env HG_POOL_THREADS > 0 = AUTO
    /// (composition's v2_resolve_pool_threads: 7 pure physical P-cores on a hybrid CPU with
    /// Auto/PCores affinity, 11 on every non-hybrid CPU).
    int threads = 0;
    int64_t max_context = 16384;
    // M6 (§436): --batch defaults to `auto` - the engine sizes the slots (kWindowMaxT) and calibrates the
    // admission floor from the tier the boot maps (§349 M3-3).  An explicit numeric --batch N (the pre-M6
    // shipped form, and the explicit-OFF contract's --batch 4) clears batch_auto and runs exactly the
    // pre-M6 arm.
    int batch = (int) strata::kernels::kWindowMaxT;
    bool batch_auto = true;            // §349 M3-3: --batch auto (the engine sizes the slots and the floor)
    bool hits = true;
    int64_t tier_mib = 0;            // 0: everything the pools leave, minus the reserve
    int64_t reserve_mib = 640;
    bool residency = true;           // §308 M1b: the L4 epoch swap over the tier (with --hits)
    std::vector<int64_t> eos_ids;    // --eos-ids: the reply-end ids this tokenizer uses (empty: the family default)
    int64_t max_new_default = 0;     // --max-new: the budget a request line does not name
    int64_t res_epoch = 32, res_swaps = 384;
    /// §328f: the PCIe expert share of the decode path's misses (0: every miss goes to the CPU pool, as shipped)
    /// and the tier's unequal per-layer split (off by default: the equal division is the shipped geometry).
    double pcie_frac = 0.0;
    std::string pcie_frac_arg;
    bool tier_rebalance = false;
    int tier_min_slots = 16;
    // §320 defect 2: the tier retarget the prompt read earns, at the prompt->decode transition.  The figure is
    // that epoch's swap budget floor for the whole network (0 = the steady-state epoch budget); -1 disables
    // the break.  A swap is one host->device blob copy queued on the window stream, so the floor is bounded by
    // PCIe, not by enthusiasm: 3,840 slots is ~7.5 GB, which is why the sweep, not the default, carries it.
    int64_t res_break_swaps = 0;
    // §320 defect 3: the conversation cache.  The v2 core has the radix index and the sealed-page law, but the
    // serve path never read the index across requests, so every turn of a conversation re-read its whole prompt
    // (fleet 0.8-2.0 tok/s against the frozen arm's 47.5).  The cache is bounded in conversations AND in pinned
    // KV tokens, because a pinned page is a page the KV window cannot use for the streams that are running.
    bool prefix_cache = true;
    // The budget is in logical KV tokens across the whole cache, and it caps how deep an adopted boundary can
    // sit.  At 16,384 a 20K-token agentic conversation could not be pinned past 16K, so the frozen wave's turns
    // 2-4 re-read ~6,200 tokens each (reuse 70.2%, ttftT234 97.5 s p50) and fleet stayed at 6.1 against the
    // frozen arm's 49.5.  65,536 tokens is 1,024 logical pages x 12 QSA layers = 12,288 physical pages,
    // ~192 MiB of pinned KV: enough to hold three 20K conversations at once.
    // §335-P2B-2: 12 conversations is the shipped budget since the P2B-2 gates - with the §332-P0 prefix levers
    // (touch / chunk-save / no-reown / touch-owner) armed, the wider cache converts reuse into hits instead of
    // thrash.  --prefix-cache-entries or HG_PREFIX_ENTRIES=4 restores the pre-flip budget exactly.
    int64_t prefix_cache_entries = 12, prefix_cache_tokens = 65536;
    bool prefix_entries_explicit = false;  // v0.2.1 F4a: CLI or HG_PREFIX_ENTRIES overrides --batch auto scaling
    // How many page boundaries of ONE conversation stay cached.  The next turn's prompt is the conversation so
    // far, and adoption may not adopt the prompt's last page (the answer token is that page's logits), so the
    // boundary the next turn needs is the one BELOW the deepest.  One boundary and every turn after the first
    // re-reads its whole prompt; three costs 3 state blocks per conversation (63 MiB each at bf16).
    int64_t prefix_cache_depth = 3;
    int64_t prefill_chunk = v2_default_prefill_chunk();   // §472 fix 1: default 7168 rows; --prefill-chunk N overrides verbatim
    // §343 M4-2: the DFlash2 drafter.  ALL default-OFF: no flag, no drafter, no taps, no spec window - the
    // shipped path stays byte-identical to the pre-M4-2 binary.  --draft dflash2 + --draft-model <pack> arm
    // it; --spec K caps the verify window (T = 1 + k_draft <= K, clamped 1..8); --draft-conf P truncates the
    // draft where the cumulative product of the drafter's own confidences falls below P.
    std::string draft, draft_model, draft_vocab;
    int spec = 6;
    float draft_conf = 0.0f;
    // §352 M2-A: the StateIOService posture. HG_STATE_IO is the ONLY thing that arms it: --park /
    // --park-budget / --park-min-tokens are read ONLY when the switch is on, and with the switch off they stay
    // exactly what they were before - ignored flags, reported, no effect.  M6 (§436) flips the DEFAULT ON
    // (host tier 2,048 MiB); an explicit HG_STATE_IO=0 restores the pre-M6 inert posture exactly (hg_env
    // still honors the legacy HYDRAGEN_V2_STATE_IO spelling, with a one-time deprecation warning).
    std::string park_dir;
    int64_t park_budget = 0;             // --park-budget: disk tier bytes, 0 = unbounded
    int64_t park_min_tokens = 1024;      // --park-min-tokens: boundaries below this are never spilled
    bool state_io_host_mib_auto = false; // --state-io-host-mib auto
    int64_t state_io_host_mib = 0;       // --state-io-host-mib <MiB> (0 = unset)
    std::string loop_schedule;           // M12-A: --loop-schedule <spec> (e.g. "0..5:1,6..17:3,18..23:1")
    std::string loop_adapter;            // M19-L: --loop-adapter <safetensors>
    int loop_passes = 2;                 // M19-L: --loop-passes <2|3>
    std::string loop_coda = "universal"; // M19-L: --loop-coda <universal|compact>
    int32_t loop_think_end_id = 248069;  // M19-L: --loop-think-end-id <id>
    int loop_direct_t1 = -1;             // M19-L: --loop-direct-t1 (-1=auto, 0=off, 1=on)
    std::vector<std::string> loras;      // M12-B: --lora <name>=<gguf_path> (repeatable)
    std::string visit_lora;              // M12-B: --visit-lora <spec> (e.g. "0..5:base,6..11:pass1")
    // v0.3.5 Lane 2: `--vision` arms this process's multimodal read - a GENI / BGENI line's SVE1 embeddings
    // file, the image spans the bulk pass stages, the M-RoPE advance and the image-aware conversation-cache
    // key.  OFF by default: the shipped pure-text posture (GEN / BGEN / BCO) is byte-identical, and a GENI or
    // BGENI line is refused with a single ERR line instead of being guessed at.
    bool vision = false;
    // v0.4.0 M14 (§590): --kv <name>, the quantized KV page posture.  --kv has been listed in takes_value() since
    // before this lane existed and its value was consumed and dropped into `ignored` below: this is the field that
    // finally carries it.  EMPTY means "the operator named nothing", which resolve_kv_format() answers with the
    // shipped INT8 page - never with a guess at a quantized one.
    std::string kv;
    std::string expert_usage_path;
    std::string record_draft_taps;       // v0.4.0 M18-C: --record-draft-taps <dir>
    int64_t tap_capture_budget_mib = 0;  // --tap-capture-budget <mib> (0 -> env default)
    int64_t tap_capture_shard_mib = 0;   // --tap-capture-shard <mib> (0 -> env default)
    int tap_capture_stride = 0;          // --tap-capture-stride <n|auto> (0 -> auto)
    bool watch_draft_model = false;      // --watch-draft-model (OR'd with env)
    int cli_specpilot_mode = -1;         // v0.4.0 M19: --specpilot [auto|on|off] (-1=unset, 0=off, 1=on, 2=auto)
    bool draft_conf_auto = false;        // v0.4.0 M19: --draft-conf auto
    bool res_cadence_auto = false;       // v0.4.0 M19: --residency-epoch/swaps auto
    bool prefix_tokens_auto = false;     // v0.4.0 M19: --prefix-cache-tokens auto
    std::vector<std::string> ignored;
};

// The flags a canonical serve config carries that the v2 core has no answer for.  They are reported, never
// silently accepted: a gate that reads "spec 4" off a config and gets no drafter must not be able to miss it.
// §352: the StateIOService switch, read ahead of parse_args.  M6 (§436): the switch defaults ON; the
// shipped arm rule (set, non-empty, and not starting with '0') and the default live in hg_state_io_on().
// This is the ONLY arm for the posture - --park, --park-budget and --park-min-tokens never enable it by
// themselves, and the disk spill stays gated on --park / HG_PARK_DISK.
bool state_io_env_on() {
    return hg_state_io_on();
}

// v0.4.0 M14 (§590): one KV page format NAME -> the enum, or a refusal that lists the accepted names.  The name table
// is the adapter's own (arch_adapter.hpp's parse_kv_format: int8|k8v8|q8_0|q8, k8v4|hybrid, q4|q4_0|k4v4,
// case-insensitive), so serve adds no dialect of its own.  A name the engine cannot carve is NEVER answered with the
// shipped INT8 page: a caller that believed it was running a 4-bit page and got an 8-bit one would read every KV byte
// of the receipt wrong, so the boot stops here instead.  parse_kv_format lowercases for itself.
bool parse_kv_format_name(const std::string& name, KvFormat& out, std::string& err) {
    if (parse_kv_format(name, out)) return true;                 // parse_kv_format lowercases for itself
    err = "--kv / HG_KV_FORMAT '" + name + "' is not a KV page format; accepted: int8|k8v8|q8_0|q8 (the shipped "
          "8-bit K and V planes), k8v4|hybrid (8-bit K with 4-bit V), q4|q4_0|k4v4 (4-bit K and V)";
    return false;
}

// v0.4.0 M14 (§590): the quantized KV page posture, resolved ONCE at boot.  Precedence is `--kv` > HG_KV_FORMAT >
// int8 - the same CLI-over-env-over-shipped-default law --pool-affinity / --threads / --loop-schedule use - and the
// name table is the adapter's own (arch_adapter.hpp's parse_kv_format: int8|k8v8|q8_0|q8, k8v4|hybrid,
// q4|q4_0|k4v4, case-insensitive).  An unknown name is a start-up refusal that lists the accepted names: a serve
// process never answers a format it cannot carve with the shipped one, because a caller that believed it was running
// a 4-bit page and got an 8-bit page would read every KV byte of the receipt wrong.  The adapter side is the same
// law: a 4-arg kv_page_spec for a format an adapter has no arm for refuses (arch_adapter.hpp:393-397), and both
// quantized adapters refuse a head_dim other than 256 rather than returning a page the kernels cannot address.
bool resolve_kv_format(const Options& o, KvFormat& out, std::string& err) {
    std::string name = o.kv;
    if (name.empty()) {
        const char* ev = hg_env("HG_KV_FORMAT");
        if (ev && *ev) name = ev;
    }
    if (name.empty()) { out = KvFormat::kInt8; return true; }   // the shipped page: no flag, no env
    return parse_kv_format_name(name, out, err);
}

bool takes_value(const std::string& f) {
    static const char* kv[] = {"--max-context", "--batch", "--expert-cache", "--kv", "--spec", "--prefill",
        "--prefill-until", "--pcie-frac", "--adapt-swaps", "--expert-cache-cpu-order", "--mtp-gguf",
        "--draft", "--drafter", "--draft-model", "--dflash2-gguf", "--draft-conf", "--draft-vocab",
        "--prompt-cache", "--conversation-cache",
        "--park", "--park-budget", "--park-min-tokens", "--state-io-host-mib", "--epoch-cache", "--gdn-state", "--expert-profile",
        "--pack", "--native", "--gguf", "--ple", "--ple-gguf", "--tokens-file", "--max-new", "--max-tokens",
        "--logits-out", "--threads", "--reserve", "--gpus", "--layer-split", "--vision-engine",
        "--prompt-chunk", "--reserve-vram-mib", "--slot-ckpt-pool", "--dec-batch", "--seed",
        "--vram-reserve-mib", "--eos-ids", "--max-new", "--mtp", "--mtp-gguf", "--spec-min-p",
        "--min-p", "--penalty-repeat", "--penalty-freq", "--penalty-presence",
        "--conversation-cache-mib", "--conversation-cache-slots", "--conversation-cache-min-free-mib",
        "--expert-profile-save", "--adapt-every", "--adapt-decay", "--adapt-async", "--prefill-until",
        "--kv-resident", "--pool-affinity", "--loop-schedule", "--layer-schedule", "--lora", "--visit-lora",
        "--loop-adapter", "--loop-passes", "--loop-coda", "--loop-think-end-id",
        "--expert-usage",
        "--record-draft-taps", "--tap-capture-budget", "--tap-capture-shard", "--tap-capture-stride"};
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
        else if (a == "--native" || a == "--gguf") { if (!take(a.c_str())) return false; o.native_gguf = v; i += 1; }
        else if (a == "--ple" || a == "--ple-gguf") { if (!take("--ple")) return false; o.ple_gguf = v; i += 1; }
        else if (a == "--expert-profile") { if (!take("--expert-profile")) return false; o.expert_profile = v; i += 1; }
        else if (a == "--expert-usage") { if (!take("--expert-usage")) return false; o.expert_usage_path = v; i += 1; }
        else if (a == "--gdn-state") { if (!take("--gdn-state")) return false; o.gdn_state = v; i += 1; }
        else if (a == "--max-context") { if (!take("--max-context")) return false; o.max_context = atoll(v.c_str()); i += 1; }
        else if (a == "--batch") {
            if (!take("--batch")) return false;
            // §349 M3-3: `--batch auto` hands the slot count to the engine.  M6 (§436): `auto` is now the
            // DEFAULT (Options above), so it is the explicit numeric form that changes the posture - it
            // clears batch_auto and runs the pre-M6 fixed-slot arm.  The auto form takes the window ceiling
            // (kWindowMaxT slots) and calibrates the admission floor from the tier the boot actually maps
            // (main(), next to the geometry banner).  Case-insensitive, because server.py and hand-postures
            // both write it.
            std::string lv = v;
            for (char& ch : lv) if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
            if (lv == "auto") { o.batch_auto = true; o.batch = (int) strata::kernels::kWindowMaxT; }
            else { o.batch = atoi(v.c_str()); o.batch_auto = false; }
            i += 1;
        }
        else if (a == "--expert-cache") { if (!take("--expert-cache")) return false; i += 1; }   // the tier is sized in MiB here
        // v0.4.0 M14 (§590): --kv <name>, the quantized KV page posture.  The flag was already listed in
        // takes_value() and fell through to the ignored-flag branch, which consumed its value and printed "not
        // implemented by the v2 core".  It is implemented now, and an unknown name is refused HERE, at the same place
        // and with the same exit code as every other malformed flag value, so a bad --kv never reaches the model load.
        // The HG_KV_FORMAT fallback and the default live in resolve_kv_format(), next to this function.
        else if (a == "--kv") {
            if (!take("--kv")) return false;
            KvFormat kf;
            if (!parse_kv_format_name(v, kf, err)) return false;   // the accepted-name refusal, verbatim
            o.kv = v;                                              // the name the boot echo prints
            i += 1;
        }
        else if (a == "--hits") o.hits = true;
        else if (a == "--no-hits") o.hits = false;
        else if (a == "--tier-mib") { if (!take("--tier-mib")) return false; o.tier_mib = atoll(v.c_str()); i += 1; }
        else if (a == "--no-residency") o.residency = false;
        else if (a == "--prefill-chunk") { if (!take("--prefill-chunk")) return false; o.prefill_chunk = atoll(v.c_str()); i += 1; }
        // §446 (M6-Win3): the CPU expert pool's hybrid-core placement.  Clean error on an unknown word;
        // precedence CLI > env HG_POOL_AFFINITY > auto is resolved where the owning hook Config is built.
        else if (a == "--pool-affinity") {
            if (!take("--pool-affinity")) return false;
            strata::kernels::cpu::PoolAffinity pa;
            if (!parse_pool_affinity(v, pa)) {
                err = "--pool-affinity wants auto|p-cores|pcores|all, got '" + v + "'";
                return false;
            }
            o.pool_affinity = v; i += 1;
        }
        // §449 (M6-Win4): the CPU expert pool's worker count.  Positive integer >= 1, clean error
        // otherwise (the flag used to sit in takes_value() unread).  Precedence CLI > env
        // HG_POOL_THREADS > auto is resolved where the owning hook-A Config is built.
        else if (a == "--threads") {
            if (!take("--threads")) return false;
            char* end = nullptr;
            const long t = std::strtol(v.c_str(), &end, 10);
            if (*end != '\0' || t < 1 || t > 0x7fffffffL) {
                err = "--threads wants a positive integer >= 1, got '" + v + "'";
                return false;
            }
            o.threads = (int) t; i += 1;
        }
        // §343 M4-2 / M11-A1: the drafter flags. --drafter and --draft are aliases; --draft-model keeps
        // --dflash2-gguf; --draft-vocab keeps --mtp-draft-vocab.
        else if (a == "--draft" || a == "--drafter") { if (!take(a.c_str())) return false; o.draft = v; i += 1; }
        else if (a == "--draft-model" || a == "--dflash2-gguf") { if (!take(a.c_str())) return false; o.draft_model = v; i += 1; }
        else if (a == "--draft-vocab" || a == "--mtp-draft-vocab") { if (!take(a.c_str())) return false; o.draft_vocab = v; i += 1; }
        else if (a == "--spec") { if (!take("--spec")) return false; o.spec = atoi(v.c_str()); i += 1; }
        else if (a == "--draft-conf") {
            if (!take("--draft-conf")) return false;
            std::string lv = v;
            for (char& ch : lv) if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
            if (lv == "auto") { o.draft_conf_auto = true; o.draft_conf = 0.25f; }
            else { o.draft_conf_auto = false; o.draft_conf = (float) atof(v.c_str()); }
            i += 1;
        }
        else if (a == "--specpilot") {
            if (!v.empty() && v.rfind("--", 0) != 0) {
                std::string lv = v;
                for (char& ch : lv) if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
                if (lv == "auto") { o.cli_specpilot_mode = 2; i += 1; }
                else if (lv == "on" || lv == "1" || lv == "true") { o.cli_specpilot_mode = 1; i += 1; }
                else if (lv == "off" || lv == "0" || lv == "false") { o.cli_specpilot_mode = 0; i += 1; }
                else {
                    err = "--specpilot wants auto|on|off|1|0, got '" + v + "'";
                    return false;
                }
            } else {
                o.cli_specpilot_mode = 1;
            }
        }
        else if (a == "--record-draft-taps") { if (!take("--record-draft-taps")) return false; o.record_draft_taps = v; i += 1; }
        else if (a == "--tap-capture-budget") { if (!take("--tap-capture-budget")) return false; o.tap_capture_budget_mib = atoll(v.c_str()); i += 1; }
        else if (a == "--tap-capture-shard") { if (!take("--tap-capture-shard")) return false; o.tap_capture_shard_mib = atoll(v.c_str()); i += 1; }
        else if (a == "--tap-capture-stride") {
            if (!take("--tap-capture-stride")) return false;
            std::string lv = v;
            for (char& ch : lv) if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
            o.tap_capture_stride = (lv == "auto") ? 0 : atoi(v.c_str());
            i += 1;
        }
        else if (a == "--watch-draft-model") o.watch_draft_model = true;
        else if (a == "--residency-epoch") {
            if (!take("--residency-epoch")) return false;
            std::string lv = v;
            for (char& ch : lv) if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
            if (lv == "auto") { o.res_cadence_auto = true; o.res_epoch = 32; }
            else { o.res_epoch = atoll(v.c_str()); }
            i += 1;
        }
        else if (a == "--residency-swaps") {
            if (!take("--residency-swaps")) return false;
            std::string lv = v;
            for (char& ch : lv) if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
            if (lv == "auto") { o.res_cadence_auto = true; o.res_swaps = 384; }
            else { o.res_swaps = atoll(v.c_str()); }
            i += 1;
        }
        // §328f: the decode path's PCIe expert share, and the tier's unequal per-layer split.  Both opt-in; with
        // them absent the v2 core runs the geometry and the miss path it ran before.
        else if (a == "--pcie-frac") { if (!take("--pcie-frac")) return false; o.pcie_frac_arg = v; o.pcie_frac = atof(v.c_str()); i += 1; }
        else if (a == "--tier-rebalance") {
            if (!take("--tier-rebalance")) return false;
            o.tier_rebalance = atoi(v.c_str()) != 0;
            i += 1;
        }
        else if (a == "--tier-min-slots") {
            if (!take("--tier-min-slots")) return false;
            o.tier_min_slots = atoi(v.c_str());
            i += 1;
        }
        else if (a == "--residency-break-swaps") {
            if (!take("--residency-break-swaps")) return false;
            o.res_break_swaps = atoll(v.c_str());
            i += 1;
        }
        else if (a == "--no-prefix-cache") o.prefix_cache = false;
        else if (a == "--prefix-cache-entries") {
            if (!take("--prefix-cache-entries")) return false;
            o.prefix_cache_entries = atoll(v.c_str());
            o.prefix_entries_explicit = true;
            i += 1;
        }
        else if (a == "--prefix-cache-tokens") {
            if (!take("--prefix-cache-tokens")) return false;
            std::string lv = v;
            for (char& ch : lv) if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
            if (lv == "auto") { o.prefix_tokens_auto = true; o.prefix_cache_tokens = 65536; }
            else { o.prefix_tokens_auto = false; o.prefix_cache_tokens = atoll(v.c_str()); }
            i += 1;
        }
        else if (a == "--prefix-cache-depth") {
            if (!take("--prefix-cache-depth")) return false;
            o.prefix_cache_depth = atoll(v.c_str());
            i += 1;
        }
        else if (a == "--reserve-vram-mib" || a == "--reserve" || a == "--vram-reserve-mib") {
            if (!take("--reserve")) return false;
            o.reserve_mib = atoll(v.c_str());
            i += 1;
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
        else if (a == "--loop-schedule" || a == "--layer-schedule") { if (!take(a.c_str())) return false; o.loop_schedule = v; i += 1; }
        else if (a == "--loop-adapter") { if (!take("--loop-adapter")) return false; o.loop_adapter = v; i += 1; }
        else if (a == "--loop-passes") {
            if (!take("--loop-passes")) return false;
            char* end = nullptr;
            const long lp = std::strtol(v.c_str(), &end, 10);
            if (end == v.c_str() || *end != '\0' || (lp != 2 && lp != 3)) {
                err = "--loop-passes must be 2 or 3";
                return false;
            }
            o.loop_passes = (int) lp;
            i += 1;
        }
        else if (a == "--loop-coda") {
            if (!take("--loop-coda")) return false;
            LoopCodaMode cm = LoopCodaMode::kUniversal;
            if (!parse_loop_coda_mode(v, cm)) {
                err = "--loop-coda must be universal or compact";
                return false;
            }
            o.loop_coda = loop_coda_mode_name(cm);
            i += 1;
        }
        else if (a == "--loop-think-end-id") {
            if (!take("--loop-think-end-id")) return false;
            char* end = nullptr;
            const long tid = std::strtol(v.c_str(), &end, 10);
            if (end == v.c_str() || *end != '\0' || tid < 0 || tid > 0x7fffffffL) {
                err = "--loop-think-end-id must be a non-negative integer";
                return false;
            }
            o.loop_think_end_id = (int32_t) tid;
            i += 1;
        }
        else if (a == "--loop-direct-t1") {
            if (!v.empty() && v.rfind("--", 0) != 0) {
                std::string lv = v;
                for (char& ch : lv) if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
                if (lv == "1" || lv == "on" || lv == "true") o.loop_direct_t1 = 1;
                else if (lv == "0" || lv == "off" || lv == "false") o.loop_direct_t1 = 0;
                else if (lv == "auto") o.loop_direct_t1 = -1;
                else {
                    err = "--loop-direct-t1 must be 0, 1, on, off, or auto";
                    return false;
                }
                i += 1;
            } else {
                o.loop_direct_t1 = 1;
            }
        }
        else if (a == "--lora") { if (!take("--lora")) return false; o.loras.push_back(v); i += 1; }
        else if (a == "--visit-lora") { if (!take("--visit-lora")) return false; o.visit_lora = v; i += 1; }
        // v0.3.5 Lane 2: the vision arm.  `--vision` takes no value (it stays OUT of takes_value(), so a config
        // that writes `--vision` bare and one that writes `--vision on` both land here instead of stealing the
        // next flag's value).  The legacy `--vision-engine <encoder path>` is still read: server.py writes it for
        // the pre-v2 engine, and the encoder lives in the wrapper, not in this process, so the flag and its value
        // are consumed and REPORTED rather than acted on - the same law as every other flag the core cannot answer.
        else if (a == "--vision") o.vision = true;
        else if (a == "--vision-engine") {
            o.ignored.push_back(a);
            if (takes_value(a) && !v.empty() && v.rfind("--", 0) != 0) i += 1;
        }
        // §352 M2-A: --park is claimed ONLY under HG_STATE_IO=1.  With the switch unset or =0 the
        // flag falls through to the ignored-flag branch below exactly as it always did: the shipped
        // posture never reads these values and the census stays zero (law #4402).
        else if (a == "--park" && state_io_env_on()) {
            if (!take("--park")) return false;
            o.park_dir = v;
            i += 1;
        }
        else if (a == "--park-budget" && state_io_env_on()) {
            if (!take("--park-budget")) return false;
            o.park_budget = atoll(v.c_str());
            i += 1;
        }
        else if (a == "--park-min-tokens" && state_io_env_on()) {
            if (!take("--park-min-tokens")) return false;
            o.park_min_tokens = atoll(v.c_str());
            i += 1;
        }
        else if (a == "--state-io-host-mib") {
            if (!take("--state-io-host-mib")) return false;
            std::string lv = v;
            for (char& ch : lv) if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
            if (lv == "auto") {
                o.state_io_host_mib_auto = true;
                o.state_io_host_mib = 0;
            } else {
                char* end = nullptr;
                const long long m = std::strtoll(v.c_str(), &end, 10);
                if (end == v.c_str() || *end != '\0' || m <= 0) {
                    err = "--state-io-host-mib wants auto or a positive integer MiB, got '" + v + "'";
                    return false;
                }
                o.state_io_host_mib_auto = false;
                o.state_io_host_mib = (int64_t) m;
            }
            i += 1;
        }
        else if (a.rfind("--", 0) == 0) {
            o.ignored.push_back(a);
            if (takes_value(a) && !v.empty() && v.rfind("--", 0) != 0) i += 1;
        }
        // a bare token list or a stray positional: serve takes none, so it is noted, not guessed at
        else o.ignored.push_back(a);
    }
    // M10-A2: --pack is optional when --gguf / --native is provided (direct GGUF loading).
    if (o.native_gguf.empty()) { err = "--gguf (or --native) is required"; return false; }
    if (o.batch < 1) o.batch = 1;
    if (o.batch > (int) strata::kernels::kWindowMaxT) o.batch = (int) strata::kernels::kWindowMaxT;
    if (o.max_context < 512) o.max_context = 512;
    return true;
}

// ------------------------------------------------------------------ the request line
struct RequestLine {
    bool ok = false;
    bool is_batch = false;
    bool co = false;                   // §347 M3-1: BCO — a prompt staged into a reserved free slot
    int slot = -1;
    int64_t max_new = 0;
    std::vector<int32_t> ids;
    // the sampling keys server.py writes into the line
    double temperature = 0.0;
    int top_k = -1;
    double top_p = 1.0;
    uint64_t seed = 0;
    bool ignore_eos = false;
    std::string lora_name;
    int loop_passes = 0;                 // M19-L: 0 = adapter default, 1 = T=1 bypass, or adapter num_passes
    bool loop_passes_bad = false;
    // v0.3.5 Lane 2: a GENI / BGENI line (server.py:2930, :3076, :3437) names the encoder's SVE1 embeddings
    // file for the prompt's image pads, and the #2228 `img_keys=` list carries the wrapper's own key for each
    // picture, in prompt order.  Both stay unset on a GEN / BGEN / BCO line.
    bool vision = false;
    std::string emb_path;
    std::vector<uint64_t> img_keys;
    std::string raw_key_unsupported;
};

RequestLine parse_request(const std::string& line) {
    RequestLine r;
    std::istringstream ss(line);
    std::string head;
    ss >> head;
    if (head == "GEN") r.is_batch = false;
    else if (head == "GENI") { r.is_batch = false; r.vision = true; }     // v0.3.5 Lane 2: the GEN line's vision form
    else if (head == "BGEN") { r.is_batch = true; if (!(ss >> r.slot)) return r; }
    else if (head == "BGENI") { r.is_batch = true; r.vision = true; if (!(ss >> r.slot)) return r; }
    else if (head == "BCO") { r.is_batch = true; r.co = true; if (!(ss >> r.slot)) return r; }
    else return r;
    // §347 M3-1: BCO carries no max_new — the sampling keys and budget arrive with the follower's BGEN.
    if (!r.co && !(ss >> r.max_new)) return r;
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
            else if (eq == "lora") r.lora_name = val;
            else if (eq == "loop_passes") {
                char* end = nullptr;
                const long lp = std::strtol(val.c_str(), &end, 10);
                if (end == val.c_str() || *end != '\0' || lp < 0 || lp > 64) r.loop_passes_bad = true;
                else r.loop_passes = (int) lp;
            }
            else if (eq == "prefill") { /* prefill=1: prompt only; the answer is the last logit, not a token */ }
            // #2228, read the way the shipped engine reads it (generate.cpp:17876-17887): a comma-separated list of
            // hex keys, one per picture in prompt order.  A malformed list is dropped whole - the cache then matches
            // a picture by its embeddings, which is the law that existed before the key was invented.
            else if (eq == "img_keys") {
                r.img_keys.clear();
                std::istringstream ks(val);
                std::string one;
                bool bad = false;
                while (std::getline(ks, one, ',')) {
                    if (one.empty()) continue;
                    char* end = nullptr;
                    const unsigned long long hv = std::strtoull(one.c_str(), &end, 16);
                    if (end == one.c_str() || *end != '\0') { bad = true; break; }
                    r.img_keys.push_back((uint64_t) hv);
                }
                if (bad) r.img_keys.clear();
            }
            else if (r.raw_key_unsupported.empty()) r.raw_key_unsupported = eq;
            continue;
        }
        // v0.3.5 Lane 2: on a GENI / BGENI line the FIRST token without an '=' is the embeddings file the encoder
        // wrote, and the ids start after it - the shipped engine's own law (generate.cpp:17823-17832: "the ids start
        // at the first token without an =").  A file path is therefore never read as an id, and an id list is never
        // read as a path.  A GEN / BGEN / BCO line never takes this arm.
        if (r.vision && r.emb_path.empty()) { r.emb_path = tok; continue; }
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

// ------------------------------------------------- the encoder's SVE1 embeddings file (v0.3.5 Lane 2)
//
// One record, exactly as tools/vision/strata_vision.cpp writes it (strata_vision.cpp:14-15), and exactly as the
// shipped engine reads it (program/generate.cpp:17960-17976, and the compact reader in src/split/tools/sfnx.cpp):
//     int32 {0x31455653 'SVE1', n_tokens, nx, ny, n_embd}  then  float32 [n_tokens][n_embd],
//     row i at grid position (x = i % nx, y = i / nx).
// A request with several pictures is ONE file: the wrapper concatenates the records in prompt order
// (serve/server.py:231-254 combined_embeddings_path + write_temporary, :6896-6902), so the read half walks records
// to end-of-file, and the record order IS the order the prompt's image-pad runs are matched against.
//
// Fail closed: every refusal says what the file should have been, a half-read record is never left behind, and an
// absurd header (a corrupt length that would ask for gigabytes) is refused before anything is allocated.
struct VisionRecord {
    int64_t n_tokens = 0;                 // the grid's rows: nx * ny
    int64_t nx = 0, ny = 0;               // the encoder's grid; the bulk pass's (t, h, w) is (1, ny, nx)
    int64_t off = 0;                      // this record's first float in the caller's row buffer
};

// 'SVE1' as four little-endian int8s - the same constant tools/vision/own/own_reader.h and sfnx.cpp name.
constexpr int32_t kSve1Magic = 0x31455653;

// The cap a real grid can reach: strata-vision's encoder is asked for at most a few thousand rows, and 1 << 20 is
// far above that while keeping a corrupt length from sizing a multi-gigabyte buffer.
constexpr int64_t kSve1MaxRows = 1 << 20;

bool read_sve1_file(const std::string& path, int64_t n_embd, std::vector<VisionRecord>& recs,
                    std::vector<float>& rows, std::string& err) {
    recs.clear();
    rows.clear();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open the embeddings file " + path;
        return false;
    }
    bool ok = true;
    while (ok) {
        int32_t hdr[5];
        const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
        if (got == 0) break;   // a clean end of file: every record in the file is read
        if (got != 5) {
            err = "the embeddings file ends inside a record header";
            ok = false;
            break;
        }
        if (hdr[0] != kSve1Magic) {
            err = "the embeddings file is not a strata-vision record (no SVE1 header)";
            ok = false;
            break;
        }
        if (hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 || (int64_t) hdr[2] * (int64_t) hdr[3] != (int64_t) hdr[1]) {
            err = "the embeddings file has a record whose grid does not match its row count";
            ok = false;
            break;
        }
        if (hdr[1] > kSve1MaxRows) {
            err = "the embeddings file declares " + std::to_string((long long) hdr[1]) + " rows in one record";
            ok = false;
            break;
        }
        if (n_embd <= 0 || (int64_t) hdr[4] != n_embd) {
            err = "the embeddings file is " + std::to_string((long long) hdr[4]) + " wide, this model is " +
                  std::to_string((long long) n_embd);
            ok = false;
            break;
        }
        const size_t off = rows.size();
        const size_t cnt = (size_t) hdr[1] * (size_t) hdr[4];
        // The float block has to fit in the bytes the file actually still has: a corrupt length is refused
        // HERE, before a resize the disk could never fill.
        const long pos = std::ftell(f);
        std::fseek(f, 0, SEEK_END);
        const long fsz = std::ftell(f);
        std::fseek(f, pos, SEEK_SET);
        if (pos < 0 || fsz < pos || cnt * sizeof(float) > (size_t) (fsz - pos)) {
            err = "the embeddings file is short: record " + std::to_string((long long) recs.size() + 1) +
                  " has fewer rows than its header declares";
            ok = false;
            break;
        }
        rows.resize(off + cnt);
        if (std::fread(rows.data() + off, sizeof(float), cnt, f) != cnt) {
            err = "the embeddings file is short: record " + std::to_string((long long) recs.size() + 1) +
                  " has fewer rows than its header declares";
            rows.resize(off);
            ok = false;
            break;
        }
        recs.push_back(VisionRecord{(int64_t) hdr[1], (int64_t) hdr[2], (int64_t) hdr[3], (int64_t) off});
    }
    std::fclose(f);
    if (ok && recs.empty()) {
        err = "the embeddings file holds no strata-vision record";
        ok = false;
    }
    if (!ok) {
        recs.clear();
        rows.clear();
    }
    return ok;
}

// ------------------------------------------------------------------ a slot
struct Slot {
    bool active = false;
    bool solo = false;                 // GEN-origin: T/DONE.  BGEN-origin: BT/BDONE.
    int id = 0;
    int32_t lora_id = 0;               // M12-B: active LoRA adapter id (0 = base)
    int loop_passes = 0;               // M19-L: 0 = default, 1 = T=1 bypass, or active adapter num_passes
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
    bool ctl_err_sent = false;         // C10b: true once ERR went to stdout; suppresses trailing DONE/BDONE
    double t_admission = 0;
    // v0.2.1 F3: pure active decode timing separated from peer bulk_prefill pauses and concurrent fleet share.
    double bulk_pause_ms = 0.0;
    double fleet_decode_ms = 0.0;
    // the sampling the request asked for
    double temperature = 0.0;
    int top_k = -1;
    double top_p = 1.0;
    uint64_t seed = 0;
    std::mt19937_64 rng;                       // seeded at request start: a `seed=` request is reproducible
    std::mt19937_64 draft_rng;                 // Stage C2 (G3): proposal RNG, never perturbs request rng
    CompositionHook::Stats start_stats{};      // the hook counters at request start, for the DONE deltas
    // §331d: the widest window this request rode.  The bench runs its waves at a fixed concurrency, but a request
    // that straddles a wave boundary rides both, and the frozen gate's "hit >= 85% at C1" clause is a per-wave
    // number: it must be scored on requests that were genuinely alone, not on a blend.  conc_max == 1 means this
    // request never shared a decode window with another stream.
    int64_t conc_max = 0;
    // pages
    std::vector<PageId> sealed, cur, held_new;
    std::vector<uint64_t> keys;
    bool tables_pushed = false;
    // conversation cache: cells this slot ADOPTED at admission (the `reused` figure DONE reports), and the keys
    // of the checkpoints this slot saved, oldest first, so the boundaries beyond `--prefix-cache-depth` are the
    // ones that lose their pins.
    int64_t adopted_cells = 0;
    std::vector<uint64_t> ckpt_chain;
    // The deepest page boundary at or below the PROMPT end - the boundary the NEXT turn of this conversation
    // will adopt.  The decode phase keeps sealing pages past it, and the depth trim keeps only the newest
    // `--prefix-cache-depth` keys, which after a 512-token reply are the reply's own boundaries: probe123
    // found the whole prefix in the radix (`cells 11072 pages 2076`) and no state at any of the top four
    // (`try k 173 ... have 0`), so an 11K-token turn re-read 11K tokens.  This key is protected from the trim.
    uint64_t ckpt_keep = 0;
    // §336-A bug 1: the boundary this request ADOPTED at admission (0 = none).  The adopted ancestor is NOT
    // part of ckpt_chain - the chain tracks only the checkpoints THIS request saved - so the per-slot depth
    // trim can never retire it; its eviction belongs to the LRU ck_trim alone.  ck_held_by_other counts it.
    uint64_t adopted_key = 0;
    // §336-A bug 2: monotonic request id assigned at admission (0 = unset).  With HG_PREFIX_FIX on,
    // ck_save keys CkEntry::owner by this id instead of the slot id, so the conversation a slot runs NEXT
    // never inherits - or gets wiped by - the checkpoint ownership of the conversation it ran before.
    int64_t req_id = 0;
    // §336-C1 (5): the prime breakdown, diagnostic only (printed when HG_TELE or HG_PF_STAGE
    // is set, one line per bulk-prefilled request at admission completion).  A prompt's wall splits into:
    // `open` (bulk_open: the pass's buffers and the tier release), `chunks` (the pass itself plus the seal and
    // checkpoint work inside it), `close` (bulk_close: map back and tier restore), `tail_win` (the wall from
    // that close to the window row that fed the last prompt cell - the last 1..64 cells, which only the window
    // path answers), and `head_emit` (the logits read-back and sample that answer the first token).  `ck_save`
    // is the part of `chunks` that is checkpoint work - a sub-total of that span, not a sixth phase - and
    // `total` is the sum of the five spans.  A request that adopted its whole prompt never opened the bulk
    // path, so it prints no line.
    bool pr_bulk = false;
    double pr_open = 0, pr_chunks = 0, pr_ck = 0, pr_close = 0, pr_tail = 0, pr_head = 0;
    int64_t pr_bulk_tok = 0, pr_tail_tok = 0;
    double pr_t_close = 0;             // wall at the end of the bulk_close that ended this request's pass
    // §336-C2 (4): the prime breakdown describes admission, so it prints once per request.  The shipped trigger
    // (`fed + 1 >= prompt_tokens`) stayed true for every decode row of a bulk-prefilled slot and reprinted it.
    bool pr_printed = false;
    // §343 M4-2: DFlash2 drafter state for this conversation.  The drafter is ONE engine-wide ring, so each
    // slot carries the pointers the next draft needs: which window row last fed the drafter (its tap row is
    // the block input), how many committed rows that launch must record, and the pinned prompt-tap capture
    // the bulk pass filled for this request's prompt (freed at the first draft, or at end_slot).
    bool df_started = false;           // begin_turn has run for this turn
    int df_src_row = -1;               // tap row index of the last committed row (hook.tap_row argument)
    int df_src_n = 0;                  // committed rows since the last draft (draft_launch n_new)
    int64_t df_src_pos = -1;           // position of the FIRST of those rows (df_src_pos + df_src_n == pos)
    float* df_host_taps = nullptr;     // pinned prompt-tap capture (bulk-routed prompts only)
    int64_t df_taps_first = 0, df_taps_rows = 0;
    bool df_taps_ready = false;
    int64_t df_offered = 0, df_taken = 0;   // per-request draft fields for DONE
    float df_last_probs[8] = {};            // v0.4.0 M19: last proposed draft probabilities
    int df_last_kd = 0;                     // v0.4.0 M19: last proposed draft count
    uint64_t tap_uid = 0;                   // v0.4.0 M18-C: monotonic per-turn capture ID
    bool tap_record_turn = false;           // v0.4.0 M18-C: stride-selected turn capture flag
    // §345 M4-3B: SpecPilot per-slot state.  sp_cool is the selective-draft cooldown: a draft round whose
    // first pick's confidence fell under the honest S_req(T=C->C+1) threshold skips the full draft_launch
    // and feeds its committed rows through context_from_dev for sp_cool more windows (8) before the ring
    // re-probes a full draft_launch.
    int sp_cool = 0;
    int sp_zero_streak = 0;
    // §v0.3.3 Stage A 3b: the S2-MoE lossless miss gate's per-slot state (the sp_cool pattern: plain
    // ints, 0 B VRAM, 0 extra GPU sync - it modulates draft length only).  sp_miss_cool counts the
    // windows during which this stream's EXTENSION is suppressed (no fresh draft_launch; the anchor row
    // still rides the window); armed when the stream's drafter-side miss EWMA crosses the gate
    // threshold, decremented by the multi path's launch loop, cleared with sp_cool on a mode flip.
    // sp_miss_prev_hit/look are the previous window's per-stream tier counters (the miss-rate delta's
    // baseline; -1 = not yet seeded).  Read BEFORE unbind_stream - the hook's StreamCtx dies with it,
    // the same law as §331d - and a counter that went BACKWARDS re-seeds instead of folding (a fresh
    // bind on a reused slot must never diff against the previous request's counters).
    int sp_miss_cool = 0;
    int64_t sp_miss_prev_hit = -1, sp_miss_prev_look = -1;
    // §347 M3-1: coalesced bulk prefill (BCO/BCOK).  A BCO line stages a waiting request's prompt into a
    // reserved free slot: the slot is admitted (stream bound, prompt held, prefix adopted if one exists) and
    // bulk-prefilled inside the coalesced wave, but it must NOT decode or sample until the follower's BGEN
    // arrives with the same prompt and its sampling keys.  co_bcok marks the one BCOK line emitted when the
    // staged prompt's bulk pass completes; co_since arms the stale guard (a reserved slot whose request died
    // server-side is ended, never held forever).
    bool co_hold = false, co_bcok = false, co_staged = false;
    double co_since = 0.0;
    // v0.4.0 M13-A Lane 2: the interleave yield mark (HG_PREFILL_INTERLEAVE, default ON since Lane 2c; =0 is the
    // opt-out).  The bulk pass sets it
    // when an interleaved SLICE ended mid-prompt: the slot is admitted, it is mid-prompt, and it is back in the
    // bulk queue for the next slice, but it held the device for that slice and its remaining prompt belongs to a
    // bulk tick rather than to this window.  Every window-side guard below reads it the way co_hold reads a slot
    // that owes no rows: without it a sliced prefiller counts as an active prefilling stream, pure_decode goes
    // false at serve.cpp's draft accounting, and every SpecPilot / Hybrid draft window in the batch dies for the
    // whole length of a sliced prompt - the drafting loss the QaSplit law exists to prevent (Catch 1 of the M13-A
    // interleave board).  The mark describes ONE serve-loop pass: it is cleared at the top of each pass and by the
    // r = Slot{} that ends or re-admits the slot.  With the lever off nothing ever sets it, so each guard below is
    // one load and a not-taken branch and the shipped loops are the shipped loops.
    bool bulk_yielded = false;
    // §353 M2-B BasinKV: this slot's spilled pages.  `basin_host` is parallel to `sealed` by LOGICAL page
    // (index i = the i-th 64-token page, one entry covering all 12 QSA layers of it): -1 means the page is in
    // VRAM as always, >= 0 names its BasinKV host slot.  `basin_spilled` counts the entries that are not -1,
    // which is what arms `update_pages_basin` in push_tables and what makes ck_save refuse to pin a VRAM
    // checkpoint over a page this slot no longer holds.  Both stay empty/zero on every un-spilled slot, so an
    // un-spilled stream's request path is the shipped path.
    std::vector<int32_t> basin_host;
        int64_t basin_spilled = 0;
        // §472 fix 3: the StateIOService adopt is attempted at most ONCE per request.  A failed adopt must not be
        // retried inside the same request's bulk/window loop - that retry cycle is the 26,385-iteration livelock.
        bool sio_adopt_attempted = false;
    // v0.3.5 Lane 2: the vision read of a GENI / BGENI request, validated at admission by
    // prepare_vision_request and read from there by the bulk pass (the spans vision_pos names, staged from
    // vision_rows), the M-RoPE wiring (vision_mrope_delta) and the conversation cache (the digest per span).
    // All empty on a GEN / BGEN / BCO line: the shipped pure-text path never touches these fields.
    std::vector<VisionRecord> vision_recs;    // one SVE1 record per picture, in prompt order
    std::vector<float> vision_rows;           // every record's rows, concatenated in the same order
    std::vector<int64_t> vision_pos;          // prompt cell where record k's run of image pads starts
    std::vector<uint64_t> vision_keys;        // the wrapper's img_keys, only when the list covers every picture
    int64_t vision_mrope_delta = 0;           // sum of max(nx, ny) - n_tokens over the prompt's images
    // v0.3.5 Lane 2 (V2-6): the conversation-cache VIEW of `toks`.  Empty on a pure-text slot, and then the two
    // accessors below name `toks` itself - no copy, no second vector, and every page key a GEN / BGEN / BCO request
    // computes is the shipped one, byte for byte.  A validated GENI / BGENI prompt fills it with the SAME tokens
    // except that each run of image pads becomes a digest cell (see the digest block at the end of
    // prepare_vision_request), so the prefix index and the state store name a picture by what it IS - its grid and
    // its embeddings, or the wrapper's key for them - instead of by the pad id every picture shares.  That is the
    // law program/generate.cpp:17984-17991 rides on the pre-v2 line, and it is what makes a second request with the
    // same picture hit the pages the first one sealed while a request with a DIFFERENT picture diverges at the first
    // page that holds image cells and adopts at most the text in front of it.  These views feed KEY sites only -
    // seal_key, seal_page's token argument, lookup_prefix, the coalesce LCP; every place that names a token the
    // model READS (the bulk segment's tokens, the drafter's transcript and tap rows, the window and anchor tokens,
    // the pad scans in prepare_vision_request) keeps `toks`.
    std::vector<int32_t> cache_toks;
    const int32_t* key_toks() const { return cache_toks.empty() ? toks.data() : cache_toks.data(); }
    const std::vector<int32_t>& key_vec() const { return cache_toks.empty() ? toks : cache_toks; }
    };

// v0.3.5 Lane 2: one past the last prompt cell this slot's pictures reach.  0 when the slot carries no
// picture, so every guard that asks the question reads "nothing to cover" on a GEN / BGEN / BCO slot, exactly
// as it did before this lane.
static int64_t vision_bulk_need(const Slot& r) {
    int64_t end = 0;
    for (size_t k = 0; k < r.vision_recs.size(); ++k)
        end = std::max(end, r.vision_pos[k] + r.vision_recs[k].n_tokens);
    return end;
}

// v0.4.0 M13-C Lane 2: one deferred BasinKV spill batch waiting on its spill-stream completion event.
// Every VRAM page stays live and pinned in the radix until ev_done completes, and keyed host slots are
// published only after ev_done completes (PUBLISH-AFTER-COPY).  ev_src/ev_src0 ride with the batch so
// they are recycled only once ev_done guarantees the spill stream has consumed them.
struct PendingBasinSpill {
    struct KeyedPub {
        uint64_t key = 0;
        long long h = -1;
        uint64_t gen = 0;
    };
    struct VramRel {
        PageId page = kNoPage;
        int q = 0;
        uint64_t key = 0;
    };
    cudaEvent_t ev_done = nullptr;
    cudaEvent_t ev_src = nullptr;
    cudaEvent_t ev_src0 = nullptr;
    std::vector<KeyedPub> pubs;
    std::vector<VramRel> rels;
    int64_t moved = 0;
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
    RuntimeGeometry rg{};
    KvPageGeometry geo{};
    int64_t n_qsa = 0;
    std::unique_ptr<ILayerSchedule> schedule;
    int64_t n_visits = 0;
    uint64_t schedule_seed = 0;
    GpuLoraAdapter lora;
    bool lora_on = false;
    bool loop_adapter_on = false;      // M19-L: Strata dual-coda loop adapter active
    StrataLoopAdapter loop_adapter;
    StrataLoopMeta loop_meta{};
    std::vector<int64_t> eos_ids;
    // v0.3.5 Lane 2: the id every image-pad run in a prompt is made of, resolved at boot (--vision only; -1 =
    // no usable id known, and then every GENI / BGENI line is refused with that reason).
    int64_t image_pad_id = -1;
    // telemetry
    int64_t windows = 0, rows_total = 0, requests = 0, refused = 0;
    double ms_window_sum = 0.0;
    // §343 M4-2 / M11-A1: pluggable drafter adapter + scheduler. Both stay null when drafting is OFF so
    // the shipped posture allocates 0 B and never touches speculative paths.
    std::unique_ptr<hydragen::IDrafterAdapter> drafter;
    std::unique_ptr<hydragen::ISpecScheduler> spec_sched;
    hydragen::SpecPilotScheduler* sp_sched = nullptr;
    // v0.4.0 M14 (§590): the quantized KV page posture this engine's pools, hooks and kernels run in (resolve_kv_format
    // in main() sets it: --kv > HG_KV_FORMAT > int8).  kInt8 is the shipped page and the value every pre-M14 receipt
    // ran; a split posture changes the page geometry the pool is carved from and the append/attention kernels every
    // window launches, and it is refused against a drafter below.
    KvFormat kv_format = KvFormat::kInt8;
    std::string kv_name;                 // the name that resolved, for the boot echo (empty = the default posture)
    bool draft_on = false, draft_vocab_head = false;
    int k_draft_max = 5;
    bool draft_multi = false;          // latched once a TRUE multi-slot window is seen (ring invalidated once)
    bool df_inflight = false;          // §343 M4-2b Fix B: a draft graph is running on the drafter stream
    int64_t df_launches = 0;           // every draft_launch call (rounds rejected at kd==0 included)
    int64_t df_multi_windows = 0;      // tripwire: spec windows launched for a multi-slot-riding request
    int64_t df_rounds = 0, df_proposed = 0, df_accepted = 0;
    double df_ms = 0.0;
    // §345 M4-3B / M11-A1: SpecPilot state & counters (the EWMA tables live inside SpecPilotScheduler).
    bool specpilot = false, sp_multi = false;
    int sp_max_t = 8;
    int df_inflight_slot = -1;
    int64_t sp_solo_win = 0, sp_multi_win = 0, sp_multi_rounds = 0, sp_multi_proposed = 0, sp_multi_accepted = 0;
    int64_t sp_launches = 0, sp_skips = 0, sp_ring_adopts = 0, sp_ring_resets = 0;
    // §v0.3.3 Stage A 3b: the S2-MoE lossless miss gate.  sp_miss_gate arms ONLY when SpecPilot is on
    // AND HG_SPECPILOT_MISS_GATE is not =0 (read once at boot, like the other HG_* switches; the state
    // prints in the boot banner and the specpilot census so the Phase 2 A/B arms are auditable).  With
    // it off (or SpecPilot off) every plan is today's bit-identically: the scheduler's miss scale stays
    // all-1.0, cap_rows is never clamped, no cooldown is armed.  sp_pool_ms_per_row_ewma is the
    // engine-level CPU-pool ms-per-row EWMA (Stats::ms_pool delta over the window's rows, alpha 0.25 -
    // the same rate as every other EWMA here); sp_miss_* are the census counters (windows gated,
    // cooldowns armed, launches the cooldown suppressed).  All host-side: 0 B VRAM, 0 extra GPU sync.
    bool sp_miss_gate = false;
    double sp_pool_ms_per_row_ewma = 0.0;
    double sp_pool_ms_prev = 0.0;
    bool sp_pool_ms_seen = false;
    int64_t sp_miss_gate_windows = 0, sp_miss_cooled = 0, sp_miss_skips = 0;
    // §v0.3.3 Stage A 3a-c (Architect ruling msg_735b365181ef): the dynamic drafter ring mapper - the
    // LRU-by-round replacement for the ring = slot id binding - and its recency clock (one tick per
    // window).  Configured at drafter open with the drafter's ring count, reset on every SpecPilot mode
    // flip.  Inert with SpecPilot off: the shipped ring = slot id / ring 0 paths never consult it.
    hydragen::DrafterRingMapper sp_rings;
    int64_t sp_ring_round = 0;
    // §328 A1 probe: the serve-side walls the hook cannot see - the logits read-back (one synchronous
    // n_vocab-float DtoH per window row, into pageable host memory) and the bulk pass's open/close.
    double ms_logits_sum = 0.0, ms_bulk_open_sum = 0.0, ms_bulk_close_sum = 0.0;
    int64_t logits_rows = 0, bulk_opens = 0, bulk_closes = 0;
    int64_t hits_lookups = 0, hits_hits = 0;
    // v0.4.0 M18-C: verified tap flight recorder and window-boundary drafter hot-reload state.
    hydragen::TapFlightRecorder tap_rec;
    bool tap_rec_on = false;
    std::vector<int> tap_rec_layers;
    size_t tap_rec_row_floats = 0;
    cudaStream_t tap_rec_stream = nullptr;
    float* tap_stage_host = nullptr;
    uint64_t tap_uid_next = 1;
    bool watch_draft_model = false;
    std::string active_draft_model_path;
    std::filesystem::file_time_type watch_last_mtime{};
    bool watch_have_mtime = false;
    double watch_pending_since_ms = 0.0;
    std::filesystem::file_time_type watch_pending_mtime{};
    bool watch_pending = false;
    double watch_last_poll_ms = 0.0;
    int64_t drafter_reloads_total = 0;
    std::string pending_reload_path;
    bool pending_reload = false;
    bool pending_reload_emit_wire = false;
    // §347 M3-1: the coalesce census.  bco_cmds counts BCO lines admitted; bco_adopted_full counts follower
    // slots that adopted a co-prefilled shared prefix instead of re-reading it; coprefill_dedup_tokens sums
    // the prompt tokens NOT re-computed because of that adoption; coalesce_passes/segs/rows count the
    // multi-segment bulk_prefill_multi calls, their segment counts, and their rows.  All zero when no BCO
    // ever arrives, which is the COALESCE=0 posture the parity arm asserts.
    int64_t co_bco_cmds = 0, co_adopted_full = 0, co_dedup_tokens = 0;
    int64_t co_passes = 0, co_segs = 0, co_rows = 0;
    // §348 M3-2: the interactive-SLA / VRAM-floor admission census and its EWMA.  Both knobs default 0:
    // unset, the predicates never fire and dec_ewma_ms stays 0.00 on the census line (the shipped path is
    // byte-identical).  The EWMA folds every EXECUTED window's ms at alpha 0.25 and resets at admission
    // whenever no non-hold slot is live: the first request of an idle engine never rides a stale estimate.
    double dec_ewma_ms = 0.0;
    double sla_max_ms = 0.0;             // HG_SLA_MAX_MS (0: inert)
    int64_t admit_min_tier_mib = 0;      // HG_ADMIT_MIN_TIER_MIB (0: inert)
    int64_t refused_sla = 0, refused_vram = 0;
    // §349 M3-3 P3: refusals the BULK PASS itself raises, because the card has no room for the pass's buffers
    // or for the KV its next chunk claims.  The 348 boards could only count these as engine deaths (an
    // ungated bulk dies in iq_embed_rows and leaves no census); this counter is what a structured refusal
    // leaves behind instead.
    int64_t refused_bulk = 0;
    // §331d: the expert tier's hit rate per WAVE, from the hook's per-stream counters (CompositionHook::
    // stream_expert_stats), bucketed by the widest window each request rode.  The engine-wide census line has
    // always been one blended number over both waves, which is why the frozen gate's "hit >= 85% at C1" clause and
    // the reference's 76.1% at C4 could not be scored against it.  `solo` = conc_max 1, `multi` = conc_max >= 2.
    struct WaveAgg { int64_t requests = 0, hit = 0, look = 0; };
    WaveAgg wave_solo, wave_multi, wave_all;
    // conversation cache (§320 defect 3): one entry per cached conversation, keyed by the key of its DEEPEST
    // sealed page.  The key chain is prefix-chained, so that one key names the whole prefix.
    struct CkEntry {
        char* block = nullptr;             // pinned host: the stream state at `pos_next`
        int64_t block_bytes = 0;           // §334-B3: what that block was cut at (the indexer section grows with depth)
        bool block_pinned = false;         // §334-B3: cudaHostAlloc or ::free - the two frees are not interchangeable
        // §352 M2-A: with the StateIOService posture the save is queued on the io stream instead of synced on
        // the compute stream, so the block is complete only when this event completes.  Every reader of the
        // block (ck_adopt's load_state, the spill manifest, the dump, the retire) waits it first.  Null =
        // the block is already complete (the shipped sync path), which is also the only state at STATE_IO=0.
        cudaEvent_t ck_done = nullptr;
        int64_t pos_next = 0;
        int64_t owner = -1;                // the slot id whose conversation this boundary belongs to
        std::vector<PageId> pages;         // interleaved per QSA layer, exactly as update_pages wants them
        std::vector<uint64_t> keys;        // the key each page was sealed under (same interleaving)
        // ---- M9-B B2 (HG_M9B_BASIN_CKPT, default OFF): hybrid backing.  A spilled slot's boundary keeps BOTH
        // halves: its hot pages are VRAM pins in `pages`, its oldest pages live in BasinKV host slots.  These
        // three fields are per LOGICAL page (one page = all Q QSA layers), so `logical_keys[i]` is the page's
        // prefix-chain key and `basin_slots[i]` names the host slot holding it - `h >= 0` host-backed,
        // `h == -1` VRAM-backed.  With the lever off they stay empty and every path below is the shipped one.
        struct BasinRef { int32_t h; uint64_t gen; };
        int64_t logical_pages = 0;
        std::vector<uint64_t> logical_keys;
        std::vector<BasinRef> basin_slots;
    };
    std::unordered_map<uint64_t, CkEntry> ckpt;
    std::deque<uint64_t> ckpt_lru;         // oldest first; the front is the first conversation to lose its pins
    // §334-B3: one state block is ~85 MB at 22K-token depth, and a deepening conversation always needs a bigger
    // one than the boundary it replaces, so the recycle list would otherwise keep every superseded block for the
    // life of the process (124 saves on a 23-module bench).  Blocks carry how they were allocated, because
    // cudaFreeHost and ::free are not interchangeable.
    struct CkBlock { char* p; int64_t bytes; bool pinned; };
    std::vector<CkBlock> ckpt_free;         // recycled state blocks (ptr, capacity, pinned)
    std::unordered_map<PageId, int32_t> ck_refs;                  // the cache's own hold, per page
    std::unordered_map<PageId, std::pair<int32_t, uint64_t>> ck_where;   // layer + key, for the release
    int64_t ckpt_bytes = 0, ck_pages = 0;
    int64_t ckpt_free_bytes = 0, ck_blocks_freed = 0;   // the free list's footprint, and what the bound released
    int64_t prefix_hits = 0, prefix_cells = 0, prefix_saves = 0, prefix_evicts = 0, prefix_pressure = 0;
    // §466 Fix 2 telemetry (coord-accepted addition, same file): the two-stage chunk-trip reclaim's stage
    // counts - Stage 1 non-destructive (checkpoints kept), Stage 2 checkpoint-dropping.  Printed on one
    // close line ONLY when a reclaim fired, so a run that never trips stays byte-identical on the log
    // surface; the line carries refused_bulk beside the stages for the §466 before/after census.
    int64_t bulk_reclaim_stage1 = 0, bulk_reclaim_stage2 = 0;
    // §333-B: the per-slot depth trim used to ck_drop whatever it retired, so a boundary the running streams
    // share - the 16,763-token prime at C4 - vanished for all of them as soon as one saved deeper than
    // --prefix-cache-depth.  These two counters separate the fixed path (unlink: this slot stops holding it while
    // another stream still does) from the real release (drop: nobody holds it), so the path is never blind again.
    int64_t prefix_trim_unlinks = 0, prefix_trim_drops = 0;
    // §336-B2 diagnostic (336-C scoping, Architect ruling msg_cd41707be5fb): the checkpoint path's wall, priced
    // before anyone proposes stream-ordering it.  Counters only; printed on one close line under
    // HG_DECODE_TELE=1.  ck_load covers ck_adopt, which carries the load_state copy inside it.
    double ck_save_ms = 0.0, ck_load_ms = 0.0;
    int64_t ck_save_n = 0, ck_load_n = 0;
    // §353 M2-B BasinKV: the opt-in active-stream KV spill.  HG_BASINKV defaults 0: with it unset or
    // =0 the arena below is never opened (0 B of pinned host RAM, no device mapping, no worker), no slot ever
    // spills, push_tables keeps calling update_pages, ck_save keeps its shipped shape, and the serve request
    // path is byte-identical to the shipped one - which is exactly what Gate 2's parity bar reads.
    bool basin_on = false;
    BasinKvHostArena basin;
    // M9-B B1 (HG_M9B_BASIN_DEDUP, default OFF): the arena's content-addressed refcounted posture.  Unset,
    // basin_spill takes the shipped alloc/copy/release path and the arena's new census fields stay 0.
    bool basin_dedup = false;
    int64_t basin_hot_tokens = 16384;       // HG_BASINKV_HOT_TOKENS: the newest N tokens stay in VRAM
    int64_t basin_spill_after = 24576;      // HG_BASINKV_SPILL_AFTER: a stream at or under this stays whole
    int64_t basin_ckpt_refused = 0;         // ck_save calls refused over a slot with spilled pages
    int64_t basin_peak_vram_mib = 0;        // ACTIVE-STREAM post-spill KV high-water (Gate 3.3's <= 450 MiB bar)
    int64_t basin_pool_kv_mib = 0;          // §380: whole-pool high-water at the same points (disclosure only)
    int64_t basin_pre_kv_mib = 0;           // the all-in-VRAM counterfactual at the same points (disclosure only)
    int64_t basin_copy_fail = 0;            // must stay 0; a spill that fails is disclosed, not hidden
    // v0.4.0 M13-C Lane 2: event-gated deferred BasinKV spill reap (HG_BASINKV_ASYNC_SPILL, default ON since
    // Lane 2c; =0 is the opt-out).
    // Off, basin_spill_stream_ stays null, pending_basin_spills stays empty, and basin_spill executes the
    // shipped synchronous copy/publish/release path untouched.
    bool basin_async_spill = false;
    cudaStream_t basin_spill_stream_ = nullptr;
    std::vector<cudaEvent_t> basin_ev_free_;
    std::deque<PendingBasinSpill> pending_basin_spills;
    // §336-A bug 2: the next request id to hand out at admission (0 is reserved for "no request").  Checkpoint
    // ownership keyed by this id instead of the slot id is what stops ck_trim from wiping a slot's fresh
    // checkpoint because an OLD conversation that happened to run on the same slot sat at the LRU front.
    int64_t next_req_id = 1;
    // §351 (351 M5-A2): the opt-in 2-lane graphed ping-pong.  HG_PINGPONG defaults 0: with it unset
    // or =0 every field below stays at its initializer, E.hook_b is NEVER opened (0 B allocated for it),
    // run_window_pingpong is never reached, and the shipped window path is byte-identical (law #4402).
    bool pingpong = false;
    int pp_min_t = 4;                       // HG_PINGPONG_MIN_T, clamped >= 2: never splits C=1..3
    bool hook_b_open = false;
    CompositionHook hook_b;                 // borrows hook A's pool/RoPE/PLE/residency/streams map
    cudaStream_t pp_stream_b_ = nullptr;    // lane B's compute stream (non-blocking)
    cudaStream_t pp_side_a_ = nullptr, pp_side_b_ = nullptr;   // per-lane CPU-miss fetch streams
    cudaEvent_t pp_ev_join_a_ = nullptr, pp_ev_fetch_a_ = nullptr;
    cudaEvent_t pp_ev_join_b_ = nullptr, pp_ev_fetch_b_ = nullptr;
    cudaEvent_t pp_ev_b_done_ = nullptr;    // orders hook A's residency epoch after lane B's last read
    double hookb_vram_mib = 0.0;            // cudaMemGetInfo delta across hook_b.open()
    int64_t pp_windows = 0, pp_capture_serial = 0, pp_rows_a = 0, pp_rows_b = 0, pp_res_refreshes = 0;
    int64_t pp_last_epochs = 0, pp_last_swaps = 0;   // hook A's residency counters at the last refresh check
    // §352 M2-A: the opt-in StateIOService tier.  HG_STATE_IO defaults 0: with it unset or =0 the
    // service is never opened (0 B for the ring, no stream, no worker thread), every hook below is skipped,
    // and the shipped checkpoint path - sync save_state, ck_drop release, radix-only ck_adopt - is
    // byte-identical (law #4402).  ck_async_saves counts the saves that rode the io stream.
    bool state_io_on = false;
    StateIOService state_io;
    int64_t ck_async_saves = 0;
    // v0.3.2 U5: throttled zero-sync live runtime census for the Monitor dashboard.
    double last_live_census_ms = 0.0;
    bool live_census_dirty = false;
    int64_t live_census_emits = 0;
    // v0.4.0 M13-A Lane 2: the QaSplit time-share state - the bulk tenant's and the decode tenant's claim on one
    // device (HG_PREFILL_INTERLEAVE, default ON since Lane 2c and =0 is the opt-out; the two companion keys are
    // read here and nowhere else).  With the lever set =0 il_on is false: the bulk branch of the serve loop takes
    // its shipped shape, no slice
    // arithmetic is ever computed, the two EWMA figures are never written, every counter below stays 0 and the
    // close line below never prints - the shipped prefill-a-whole-chunk-then-decode posture is byte-identical.
    // Read once at boot into these fields rather than per tick: the loop asks this question every window, and an
    // getenv on the decode side of a 57 ms window is a host cost the lever exists to remove elsewhere.
    bool il_on = false;                  // HG_PREFILL_INTERLEAVE (default ON; serve() resolves it)
    double il_smin = 0.25;               // HG_QASPLIT_SMIN: the decode tenant's floor share of device time
    int64_t il_slice_tokens = 1536;      // HG_INTERLEAVE_CHUNK_TOKENS: resolved at boot / live EWMA budget
    bool il_env_explicit = false;        // true when operator pinned HG_INTERLEAVE_CHUNK_TOKENS > 0
    int pf_sm_reserve = 0;               // HG_PF_SM_RESERVE: SMs held back from a prefill wave (0 = off)
    int device_sms = 0;                  // cudaDevAttrMultiProcessorCount, queried only when pf_sm_reserve > 0
    double il_ewma_dec_ms = 0.0;         // decaying time-share accumulator for v2_qasplit_should_decode
    double il_ewma_pre_ms = 0.0;         // decaying time-share accumulator for v2_qasplit_should_decode
    int64_t bulk_rows_executed_total = 0; // actual rows executed by bulk_prefill / bulk_prefill_multi
    double il_pre_ms_per_tok_ewma = 0.0;  // measured bulk wall ms per executed row (0 = cold)
    double il_win_ms_ewma = 0.0;          // measured single run_window(E) wall ms EWMA (0 = cold)
    bool il_bulk_last = false;           // the alternation guard: a slice ended mid-prompt on the last bulk tick
    int64_t il_slices = 0, il_slice_rows = 0;             // slices run, and the rows they read
    int64_t il_decode_ticks = 0, il_bulk_ticks = 0;      // the two answers QaSplit gave
    double il_slice_ms_sum = 0.0, il_decode_ms_sum = 0.0;
    // v0.4.0 M17-1 Lane 2: async warmup & expert-usage.bin lifecycle.
    bool async_warmup_on = false;
    bool async_warmup_logged_done = false;
    int64_t async_warmup_slice = 128;
    std::string expert_usage_path;
    uint64_t usage_fingerprint = 0;
    std::vector<float> boot_loaded_usage;
    uint64_t boot_loaded_usage_windows = 0;
    double last_usage_save_ms = 0.0;
    int64_t last_usage_save_window = 0;
    // v0.4.0 M19: live autotuning controllers (all default OFF for Gate 2 invariance).
    hydragen::SpecPilotCrossoverController sp_xover;
    hydragen::DraftConfAutotuner conf_tuner;
    bool prefix_tokens_auto = false;
    int64_t total_vram_mib = 0;
    double decode_hit_ewma = 0.0;
    int64_t decode_hit_prev_hit = 0;
    int64_t decode_hit_prev_look = 0;
    bool decode_hit_ewma_init = false;
    bool il_smin_auto = false;
    bool co_defer_auto = false;
    double co_last_arrival_ms = 0.0;
    double co_inter_arrival_ewma_ms = 200.0;
    int64_t co_defer_auto_ms = 0;
};

// v0.3.2 U5: throttled zero-sync live runtime census helpers (defined below prefix_touch_owner).
double live_census_interval_ms();
bool live_census_due(const Engine& E, double min_interval_ms = -1.0);
void ckpt_live_stats(const Engine& E, int64_t& convs, int64_t& ram_bytes);
void emit_runtime_census(Engine& E, int64_t ck_entries, int64_t ck_pins, int64_t ck_convs, int64_t ck_ram_bytes);
void emit_runtime_census(Engine& E);
void maybe_emit_live_census(Engine& E, double min_interval_ms = -1.0, bool force_first = false);

// §351 (351 M5-A2): tier-mutation refresh for the borrowing lane; defined next to run_window_pingpong,
// declared here so the admission/coalesce/grow-back sites can call it.
void pp_refresh_b(Engine& E);
void ck_drop(Engine& E, uint64_t key, bool spill = false);

void refresh_auto_prefix_tokens(Engine& E, int active_c) {
    if (!E.prefix_tokens_auto) return;
    if (E.total_vram_mib <= 0) {
        size_t pf = 0, pt = 0;
        if (cudaMemGetInfo(&pf, &pt) == cudaSuccess) E.total_vram_mib = (int64_t) (pt >> 20);
    }
    const int64_t live_slots = E.mc.expert_slots_live();
    const int64_t slot_bytes = live_slots > 0 ? (E.mc.expert_tier_bytes() / live_slots) : 0;
    const int64_t pool_free_bytes = E.pool.free_chunks() * E.pool.chunk_bytes();
    const int64_t pinned_kv_bytes = E.ck_pages * E.geo.page_bytes;
    E.o.prefix_cache_tokens = hydragen::v2_resolve_serve_auto_prefix_tokens(
        E.total_vram_mib, E.geo.bytes_per_token_all_layers(), E.basin_spill_after,
        active_c, live_slots, E.mc.expert_slots_allocated(),
        slot_bytes, pool_free_bytes, pinned_kv_bytes);
}

void update_decode_hit_ewma(Engine& E, bool fold_ewma = true) {
    const CompositionHook::Stats& hs = E.hook.stats();
    const int64_t hit = hs.hit_entries;
    const int64_t look = hs.hit_entries + hs.miss_entries + hs.pcie_entries;
    if (!E.decode_hit_ewma_init) {
        E.decode_hit_ewma_init = true;
        E.decode_hit_prev_hit = hit;
        E.decode_hit_prev_look = look;
        return;
    }
    const int64_t dhit = hit - E.decode_hit_prev_hit;
    const int64_t dlook = look - E.decode_hit_prev_look;
    E.decode_hit_prev_hit = hit;
    E.decode_hit_prev_look = look;
    if (fold_ewma && dlook > 0 && dhit >= 0) {
        const double w_hit = std::clamp((double) dhit / (double) dlook, 0.0, 1.0);
        E.decode_hit_ewma = 0.85 * E.decode_hit_ewma + 0.15 * w_hit;
        if (E.sp_sched) E.sp_sched->set_solo_miss_rate(1.0 - E.decode_hit_ewma);
        // v0.4.5 Stage C1.3: the C1.1 two-way residency set (the 80% residency re-evaluation that
        // re-armed the crossover's high-vram lever) is gone - the crossover controller is now
        // pure-empirical (the guard-2 probe measures instead of reading residency).  The solo miss
        // rate above still feeds the solo planner.
    }
}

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

// §346 M4-4A: the GPU Top-64 sampler.  top_val/top_id hold the row's exact top-64 as written by
// v2k::logits_topk64_rows: DESCENDING by value, ties by SMALLER id - the same total order sample_row's
// strict-> scans induce.  temperature <= 0 is the pure argmax: top_id[0] is the smallest id among the maxima,
// exactly the first-wins scan above.  temperature > 0 reverses the first `want` entries into the ascending
// list sample_row builds (ascending value; reversing a smaller-id-first tie group puts the LARGER id at the
// lower index, which is where sample_row's insert-before-equal placement leaves it) and runs the IDENTICAL
// exp(lg-mx)/top_p/rng loop on the identical float lg = val / temperature, so a fixed seed draws the
// identical token.  A tail padded with id < 0 (a row with fewer than 64 non-NaN values) shortens the list.
int32_t sample_row_topk64(const float* top_val, const int32_t* top_id, Slot& s, std::mt19937_64& rng) {
    if (s.temperature <= 0.0) return top_id[0];
    int avail = 0;
    while (avail < 64 && top_id[avail] >= 0) ++avail;
    int want = s.top_k > 0 ? std::min(s.top_k, 64) : 64;
    want = std::min(want, avail);
    if (want <= 0) return 0;                       // an all-NaN row: the CPU scan's answer for no data
    std::vector<std::pair<float, int>> top;
    top.reserve((size_t) want);
    for (int j = want; j-- > 0;)
        top.push_back({top_val[j] / (float) s.temperature, (int) top_id[j]});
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

// Stage C2 (G2): exact double-precision mirror of sample_row's filter (top_k, top_p prefix, denominator = cut).
int build_target_dist_full(const float* logits, int64_t n_vocab, double temperature, int top_k, double top_p,
                           int32_t* out_ids, double* out_probs) {
    if (temperature <= 0.0 || n_vocab <= 0) return 0;
    const int want = top_k > 0 ? std::min(top_k, 64) : 64;
    std::vector<std::pair<float, int>> top;
    top.reserve((size_t) want + 1);
    for (int64_t v = 0; v < n_vocab; ++v) {
        const float lg = logits[v] / (float) temperature;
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
    if (top.empty()) return 0;
    const double mx = (double) top.back().first;
    double sum = 0.0;
    for (auto& c : top) sum += std::exp((double) c.first - mx);
    double cut = sum;
    size_t keep_start = 0;
    if (top_p < 1.0) {
        double acc = 0.0;
        for (size_t i = top.size(); i-- > 0;) {
            acc += std::exp((double) top[i].first - mx);
            if (acc >= top_p * sum) {
                cut = acc;
                keep_start = i;
                break;
            }
        }
    }
    if (!(cut > 0.0) || !std::isfinite(cut)) {
        out_ids[0] = (int32_t) top.back().second;
        out_probs[0] = 1.0;
        return 1;
    }
    int n = 0;
    for (size_t i = top.size(); i-- > keep_start;) {
        out_ids[n] = (int32_t) top[i].second;
        out_probs[n] = std::exp((double) top[i].first - mx) / cut;
        ++n;
    }
    return n;
}

// Stage C2 (G2): exact double-precision mirror of sample_row_topk64's filter (top_k, top_p prefix, denominator = cut).
int build_target_dist_topk64(const float* top_val, const int32_t* top_id, double temperature, int top_k, double top_p,
                             int32_t* out_ids, double* out_probs) {
    if (temperature <= 0.0) return 0;
    int avail = 0;
    while (avail < 64 && top_id[avail] >= 0) ++avail;
    int want = top_k > 0 ? std::min(top_k, 64) : 64;
    want = std::min(want, avail);
    if (want <= 0) return 0;
    std::vector<std::pair<float, int>> top;
    top.reserve((size_t) want);
    for (int j = want; j-- > 0;)
        top.push_back({top_val[j] / (float) temperature, (int) top_id[j]});
    const double mx = (double) top.back().first;
    double sum = 0.0;
    for (auto& c : top) sum += std::exp((double) c.first - mx);
    double cut = sum;
    size_t keep_start = 0;
    if (top_p < 1.0) {
        double acc = 0.0;
        for (size_t i = top.size(); i-- > 0;) {
            acc += std::exp((double) top[i].first - mx);
            if (acc >= top_p * sum) {
                cut = acc;
                keep_start = i;
                break;
            }
        }
    }
    if (!(cut > 0.0) || !std::isfinite(cut)) {
        out_ids[0] = (int32_t) top.back().second;
        out_probs[0] = 1.0;
        return 1;
    }
    int n = 0;
    for (size_t i = top.size(); i-- > keep_start;) {
        out_ids[n] = (int32_t) top[i].second;
        out_probs[n] = std::exp((double) top[i].first - mx) / cut;
        ++n;
    }
    return n;
}

// Stage C2 (G3/G4/G13): one Leviathan/Chen stochastic speculative verify step.
// Uses `rng` (Slot::rng) for both accept and residual draws.  When q_dist is null, empty, or q(draft_tok) <= 0,
// treats the step as deterministic q = 1.0 at draft_tok (never divides by 1e-12).
int32_t verify_spec_step(const int32_t* p_ids, const double* p_probs, int p_count,
                         int32_t draft_tok, const DraftStepDist* q_dist,
                         std::mt19937_64& rng, bool& accepted_out) {
    if (p_count <= 0) {
        accepted_out = false;
        return 0;
    }
    double p_d = 0.0;
    for (int k = 0; k < p_count; ++k) {
        if (p_ids[k] == draft_tok) { p_d = p_probs[k]; break; }
    }
    double q_d = 0.0;
    bool q_det = (q_dist == nullptr || q_dist->count <= 0);
    if (!q_det) {
        for (int k = 0; k < q_dist->count; ++k) {
            if (q_dist->tok[k] == draft_tok && q_dist->q[k] > 0.0f) {
                q_d += (double) q_dist->q[k];
            }
        }
        if (q_d <= 0.0) q_det = true;
    }
    if (q_det) q_d = 1.0;

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double u = u01(rng);
    const double alpha = std::min(1.0, p_d / q_d);
    if (u < alpha) {
        accepted_out = true;
        return draft_tok;
    }
    accepted_out = false;
    double res[64];
    double rsum = 0.0;
    for (int k = 0; k < p_count; ++k) {
        double qv = 0.0;
        if (q_det) {
            qv = (p_ids[k] == draft_tok) ? 1.0 : 0.0;
        } else {
            for (int m = 0; m < q_dist->count; ++m) {
                if (q_dist->tok[m] == p_ids[k] && q_dist->q[m] > 0.0f) {
                    qv += (double) q_dist->q[m];
                }
            }
        }
        const double w = std::max(0.0, p_probs[k] - qv);
        res[k] = w;
        rsum += w;
    }
    if (!(rsum > 0.0) || !std::isfinite(rsum)) {
        double psum = 0.0;
        for (int k = 0; k < p_count; ++k) psum += p_probs[k];
        std::uniform_real_distribution<double> up(0.0, std::max(1e-300, psum));
        const double pick = up(rng);
        double acc = 0.0;
        for (int k = 0; k < p_count; ++k) {
            acc += p_probs[k];
            if (acc >= pick) return p_ids[k];
        }
        return p_ids[0];
    }
    std::uniform_real_distribution<double> ur(0.0, rsum);
    const double pick = ur(rng);
    double acc = 0.0;
    for (int k = 0; k < p_count; ++k) {
        acc += res[k];
        if (acc >= pick) return p_ids[k];
    }
    return p_ids[p_count - 1];
}

// Stage C2 (G3): populate DraftLaunchInput::sampling from Slot::draft_rng only when T > 0 and knob is ON.
void fill_draft_sampling(DraftLaunchInput& in, Slot& r) {
    if (r.temperature > 0.0 && hg_spec_sampling_on()) {
        in.sampling.temperature = (float) r.temperature;
        in.sampling.top_k = r.top_k;
        in.sampling.top_p = (float) r.top_p;
        in.sampling.seed = r.draft_rng();
    }
}
bool claim_page(Engine& E, Slot& r) {
    r.cur.assign((size_t) E.n_qsa, kNoPage);
    for (int64_t q = 0; q < E.n_qsa; ++q) {
        r.cur[(size_t) q] = E.kv.alloc_page((int) q);
        if (r.cur[(size_t) q] == kNoPage) {
            for (int64_t k = 0; k < q; ++k) {
                E.kv.release_page(r.cur[(size_t) k]);
                if (!r.held_new.empty()) r.held_new.pop_back();
            }
            r.cur.clear();
            return false;
        }
        r.held_new.push_back(r.cur[(size_t) q]);
    }
    return true;
}

// M12-A + M12-B: prefix-cache root seed (0ull for identity linear schedule with no active LoRA / visit overrides,
// preserving exact shipped Hash64PageKeys; distinct non-zero digest for looped schedules or active LoRAs).
// v0.4.0 M14 Lane 2b adds the KvFormat term: a quantized page seals under its own format seed, and at kInt8 that term
// is 0ull, so the shipped seed is returned verbatim.
uint64_t slot_prefix_seed(const Engine& E, const Slot& r) {
    uint64_t lseed = E.lora_on ? E.lora.prefix_seed(r.lora_id) : 0ull;
    if (E.loop_adapter_on) {
        const int eff_p = (r.loop_passes == 1) ? 1 : E.loop_adapter.num_passes();
        const uint64_t pseed = E.loop_adapter.prefix_seed(eff_p);
        if (pseed != 0ull) lseed = combine_prefix_seed(lseed, pseed);
    }
    const uint64_t base = combine_prefix_seed(E.schedule_seed, lseed);
    const uint64_t fseed = kv_format_prefix_seed(E.kv_format);
    return fseed == 0ull ? base : combine_prefix_seed(base, fseed);
}

bool slot_seen_end_think_before(const Slot& r, int64_t end_excl, int32_t think_end_id) {
    if (think_end_id < 0 || end_excl <= 0 || r.toks.empty()) return false;
    const size_t n = std::min<size_t>((size_t) end_excl, r.toks.size());
    for (size_t i = 0; i < n; ++i) {
        if (r.toks[i] == think_end_id) return true;
    }
    return false;
}

void seal_pages(Engine& E, Slot& r, int64_t logical) {
    // v0.3.5 Lane 2 (V2-6): the KEY view of the prompt (Slot::key_toks): the real tokens on a pure-text slot, the
    // digest cells over a picture run on a vision slot.  Nothing here names a token the model reads.
    const int32_t* toks = r.key_toks() + logical * E.geo.page_tokens;
    const uint64_t parent = r.keys.empty() ? slot_prefix_seed(E, r) : r.keys[(size_t) logical - 1];
    const uint64_t key = PrefixRadixIndex::seal_key(parent, toks, E.geo.page_tokens);
    r.keys.push_back(key);
    for (int64_t q = 0; q < E.n_qsa; ++q) {
        bool deduped = false;
        // seal_page's third argument is the PARENT key: the index hashes (parent, tokens) itself.  Handing it the
        // page's own key - which is what this line used to do - stores every page under a double hash, so the
        // read half (lookup_prefix, which walks the real chain) never finds a single one of them: the conversation
        // cache saved 43 boundaries and adopted none (probe112, hits 0).
        const PageId owner = E.radix.seal_page(E.kv, (int) q, parent, toks, r.cur[(size_t) q], deduped);
        if (deduped) for (auto& p : r.held_new)
            if (p == r.cur[(size_t) q]) { p = owner; break; }
        r.sealed.push_back(owner);
    }
    r.cur.clear();
}

bool push_tables(Engine& E, Slot& r) {
    std::vector<PageId> all = r.sealed;
    for (PageId p : r.cur) all.push_back(p);
    // §353 M2-B BasinKV: a slot that has spilled pages installs its tables through the basin form, which
    // encodes those logical pages as host slots (`-(h + 2)` page-level, `-((h * gpp + g) + 2)` granule-level)
    // instead of VRAM slot ids.  A slot with none - every slot, when HG_BASINKV is off - takes the
    // shipped call below, unchanged.
    if (r.basin_spilled > 0) {
        const int64_t n_logical = (int64_t) all.size() / E.n_qsa;
        if (r.basin_host.size() < (size_t) n_logical) r.basin_host.resize((size_t) n_logical, -1);
        return E.hook.update_pages_basin(r.id, all, r.basin_host, E.err);
    }
    return E.hook.update_pages(r.id, all, E.err);
}

// ------------------------------------------------------------------ §353 M2-B BasinKV
// What a long stream is paying for.  At 128K tokens its 1,922 sealed logical pages carry 24,576 layer-pages -
// 1,584 MiB of K/V/KS/VS plus 96 MiB of co-paged Idx, ~1,632 MiB of VRAM - and that is the wall §348 hit: the
// expert tier has to be carved away to fit the needle battery.  The attention reaches those bytes through the
// per-stream page tables, not through fixed arena bases, so the OLDEST of them can live in mapped-pinned host
// RAM and be read over PCIe by the kernels' host instantiation.  The VRAM slot goes back to the pool, the pool
// hands its free chunks to the driver, and the expert tier spends them.
//
// Three laws keep the blast radius small.  (1) Only SEALED pages move: they are immutable, radix-keyed and
// refcounted, so the copy-out and the release are the same pair end_slot already performs.  (2) Only pages
// outside the newest HG_BASINKV_HOT_TOKENS tokens move, and only once the stream is past
// HG_BASINKV_SPILL_AFTER - a stream at or under that band never moves a page, which is why the
// C1/C4 decode bars do not see the switch.  (3) The spill runs on the serve main lane between bulk chunks and
// at seal boundaries, never inside a captured graph: `qsa_page_table` is a per-stream DYNAMIC pointer, so
// rewriting it outside the graph needs no re-capture, no CPU callback and no spin node.
int64_t basin_kv_mib(Engine& E) {
    const auto kc = E.kv.census();
    return (int64_t) ((double) (kc.slots_live + kc.slots_cached_mapped) * (double) E.geo.page_bytes
                      / (1024.0 * 1024.0));
}

// §380 (a)+(b): the figure the <= 450 MiB bar reads is the ACTIVE-STREAM KV footprint - the VRAM-resident pages
// held by the streams running right now (sealed + cur, kNoPage holes excluded) - which is the same quantity Gate
// 3 core's probe measures when it reported 263 MiB.  basin_kv_mib above is the WHOLE POOL: slots_live plus
// slots_cached_mapped, so it counts the idle prefix-cache checkpoints and mapped-but-cached groups, and a spilled
// page that a checkpoint still pins only drops refcount 2 -> 1 and stays in the sum.  That is why the needle arm
// read pre == post == 852 MiB while the spilling stream itself held about 302 MiB (210 MiB hot window + 92 MiB
// bulk chunk) on top of about 550 MiB of idle pinned checkpoints.  The pool figure is still measured and printed,
// as pool_kv_mib: disclosed, just no longer the bar.
int64_t basin_active_kv_mib(Engine& E) {
    int64_t pages = 0;
    for (const auto& r : E.slots) {
        if (!r.active) continue;
        for (const PageId p : r.sealed) if (p != kNoPage) ++pages;
        for (const PageId p : r.cur) if (p != kNoPage) ++pages;
    }
    return (int64_t) ((double) pages * (double) E.geo.page_bytes / (1024.0 * 1024.0));
}

cudaEvent_t basin_take_event(Engine& E) {
    if (!E.basin_ev_free_.empty()) {
        cudaEvent_t ev = E.basin_ev_free_.back();
        E.basin_ev_free_.pop_back();
        return ev;
    }
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return ev;
}

void basin_recycle_event(Engine& E, cudaEvent_t ev) {
    if (ev) E.basin_ev_free_.push_back(ev);
}

// v0.4.0 M13-C Lane 2: drain completed async BasinKV spill batches (all of them when wait=true).  With
// HG_BASINKV_ASYNC_SPILL off pending_basin_spills is always empty and this returns immediately with zero CUDA
// calls.  Reproduces the exact publish_key -> radix.release -> radix.prune -> evict_cached -> release_free
// chain from the synchronous basin_spill path.
int64_t reap_basin_spills(Engine& E, bool wait) {
    if (E.pending_basin_spills.empty()) return 0;
    int64_t total_moved = 0;
    while (!E.pending_basin_spills.empty()) {
        PendingBasinSpill& b = E.pending_basin_spills.front();
        if (b.ev_done) {
            if (wait) {
                cudaEventSynchronize(b.ev_done);
            } else {
                const cudaError_t q = cudaEventQuery(b.ev_done);
                if (q == cudaErrorNotReady) break;
                if (q != cudaSuccess) cudaGetLastError();
            }
        }
        // PUBLISH-AFTER-COPY: bind keys only after the D2H copies completed on the spill stream.
        for (const auto& pub : b.pubs) E.basin.publish_key(pub.key, pub.h, pub.gen);
        // The VRAM half goes back through the radix, never bare (§358(b) law).
        for (const auto& rel : b.rels) E.radix.release(E.kv, rel.q, rel.key, rel.page);
        if (b.moved > 0) {
            E.radix.prune(E.kv);
            E.kv.evict_cached(b.moved * E.n_qsa);
            E.pool.release_free(b.moved * E.n_qsa * E.geo.page_bytes);
            total_moved += b.moved;
        }
        basin_recycle_event(E, b.ev_done);
        basin_recycle_event(E, b.ev_src);
        basin_recycle_event(E, b.ev_src0);
        E.pending_basin_spills.pop_front();
    }
    if (total_moved > 0) {
        const int64_t post = basin_active_kv_mib(E);
        if (post > E.basin_peak_vram_mib) E.basin_peak_vram_mib = post;
        const int64_t pool = basin_kv_mib(E);
        if (pool > E.basin_pool_kv_mib) E.basin_pool_kv_mib = pool;
        E.live_census_dirty = true;
    }
    return total_moved;
}

// M13-B Lane 2b: the decode tenants beside a prefill wave - the count v2_pf_sm_reserve_cap_rows needs.  A slot
// that has finished its prompt and still has tokens to sample is decoding; a held slot is not competing.
int count_decoding_slots(Engine& E) {
    int n = 0;
    for (const Slot& s : E.slots)
        if (s.active && !s.co_hold && s.pos >= s.prompt_tokens && s.pos < (int64_t) s.toks.size()) ++n;
    return n;
}

// v0.4.0 M13 Lane 2c: every VRAM headroom question serve asks goes through here, and the question it asks is
// one the async spill made possible.  With HG_BASINKV_ASYNC_SPILL now default ON, a D2H spill batch can be
// sitting in flight with its VRAM source pages still held alive by the pending batch (they are released only in
// reap_basin_spills), so `free_bytes` reads tighter than the engine actually is.  CompositionHook's answer is a
// hard refusal, and the Phase 2 A/B caught what that costs: with 52.5 MiB of deferred pages in flight across a
// turn boundary, the elastic tier read the tight figure, shrank the ExpertCache from 3,829 slots to 3,746, and
// the FP reduction order of every later layer moved with it - a greedy run's output changed with no lever
// turned.  So: if a spill batch is pending AND the card is genuinely under the ask, retire the pending batches
// synchronously first, then ask.  The overlap the async spill buys is untouched whenever VRAM is ample, because
// the reap is inside a `free < need` guard and behind a non-empty-queue guard; the only cost is a wait on a
// copy that was going to be waited on anyway.
int64_t reclaim_idle_slot_kv_for_vram(Engine& E, int64_t want_bytes);

bool serve_ensure_vram_headroom(Engine& E, int64_t need_bytes, std::string& gerr) {
    size_t fb = 0, tb = 0;
    if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && (int64_t) fb < need_bytes) {
        if (!E.pending_basin_spills.empty()) {
            reap_basin_spills(E, true);
        }
        reclaim_idle_slot_kv_for_vram(E, need_bytes - (int64_t) fb);
        if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && (int64_t) fb >= need_bytes)
            return true;
    }
    return E.hook.ensure_vram_headroom(need_bytes, gerr);
}

// Spill this slot's oldest sealed pages.  Returns the number of logical pages moved; 0 means nothing moved and
// the slot's tables are untouched.  A full arena is not an error: what already spilled stands, the rest stays
// in VRAM, and the census says so.
int64_t basin_spill(Engine& E, Slot& r) {
    reap_basin_spills(E, false);
    if (!E.basin_on || !E.basin.on()) return 0;
    const int64_t pt = E.geo.page_tokens;
    const int64_t n_logical = (int64_t) r.sealed.size() / E.n_qsa;
    if (r.basin_host.size() < (size_t) n_logical) r.basin_host.resize((size_t) n_logical, -1);
    // The band law, exactly as §372 scopes it: a stream at or under HG_BASINKV_SPILL_AFTER keeps every
    // page in VRAM, which is what keeps the C1/C4 decode bars on the shipped path.  There is deliberately no
    // "the card looks tight, spill anyway" escape here: VRAM pressure is the pool's job (its LRU, its evict and
    // its refusal counters are the shipped response), and a pressure-triggered spill would move the paired
    // Arm B streams onto PCIe reads for reasons the bars were not written to price.
    if (n_logical * pt <= E.basin_spill_after) return 0;
    // The peak figure is sampled HERE, before anything is released: this is the all-in-VRAM counterfactual the
    // spill is measured against (what the stream would have held with BasinKV off), kept apart from the
    // post-spill figure the gate bar reads.
    const int64_t pre = basin_kv_mib(E);
    if (pre > E.basin_pre_kv_mib) E.basin_pre_kv_mib = pre;
    const int64_t hot = std::max<int64_t>(1, E.basin_hot_tokens / pt);
    const bool first = r.basin_spilled == 0;
    int64_t moved = 0;
    bool async_mode = E.basin_async_spill && E.basin_spill_stream_ != nullptr;
    const bool decode_prio = async_mode ? E.ex.decode_prio_active() : false;
    PendingBasinSpill batch;
    bool src_ordered = false;
    if (async_mode) {
        batch.ev_done = basin_take_event(E);
        batch.ev_src = basin_take_event(E);
        if (!decode_prio) batch.ev_src0 = basin_take_event(E);
        if (!batch.ev_done || !batch.ev_src || (!decode_prio && !batch.ev_src0)) {
            basin_recycle_event(E, batch.ev_done);
            basin_recycle_event(E, batch.ev_src);
            basin_recycle_event(E, batch.ev_src0);
            batch.ev_done = batch.ev_src = batch.ev_src0 = nullptr;
            async_mode = false;
        }
    }
    for (int64_t i = 0; i + hot < n_logical; ++i) {
        if (r.basin_host[(size_t) i] >= 0) continue;                       // already host-resident
        const PageId* pages = r.sealed.data() + (size_t) i * (size_t) E.n_qsa;
        // M9-B B1 (HG_M9B_BASIN_DEDUP, default OFF): the logical page's prefix-chain key IS its content
        // address - the same key the VRAM radix sealed it under, covering all Q of its QSA layers.  A page
        // another stream already spilled is SHARED (refcount++, zero D2H bytes, zero PCIe traffic), not
        // copied a second time.  With the lever off, `keyed` is false and this is the shipped alloc/copy
        // path below, line for line.
        const bool keyed = E.basin_dedup && (size_t) i < r.keys.size();
        long long h = -1;
        uint64_t gen = 0;
        bool hit = false;
        // Live spilled pages hold direct r.basin_host refs in E.basin, so dropping an earlier checkpoint keeps them alive.
        const size_t max_evict = E.ckpt_lru.size();
        if (keyed) {
            bool got = E.basin.find_or_alloc(r.keys[(size_t) i], h, gen, hit);
            for (size_t tries = 0; !got && !E.ckpt_lru.empty() && tries < max_evict; ++tries) {
                const size_t before = E.ckpt_lru.size();
                ck_drop(E, E.ckpt_lru.front(), true);
                if (E.ckpt_lru.size() == before) { E.ckpt_lru.pop_front(); continue; }
                ++E.prefix_pressure;
                got = E.basin.find_or_alloc(r.keys[(size_t) i], h, gen, hit);
            }
            if (!got) break;                              // arena full: stop, keep what already moved
        } else {
            h = E.basin.alloc();
            for (size_t tries = 0; h < 0 && !E.ckpt_lru.empty() && tries < max_evict; ++tries) {
                const size_t before = E.ckpt_lru.size();
                ck_drop(E, E.ckpt_lru.front(), true);
                if (E.ckpt_lru.size() == before) { E.ckpt_lru.pop_front(); continue; }
                ++E.prefix_pressure;
                h = E.basin.alloc();
            }
            if (h < 0) break;                             // arena full: stop, keep what already moved
        }
        std::string cerr;
        if (!hit) {
            if (async_mode) {
                if (!src_ordered) {
                    // Source barrier: cover E.ex.stream() and stream 0 whenever decode graphs ride stream 0.
                    cudaEventRecord(batch.ev_src, E.ex.stream());
                    cudaStreamWaitEvent(E.basin_spill_stream_, batch.ev_src, 0);
                    if (!decode_prio) {
                        cudaEventRecord(batch.ev_src0, (cudaStream_t) 0);
                        cudaStreamWaitEvent(E.basin_spill_stream_, batch.ev_src0, 0);
                    }
                    src_ordered = true;
                }
                if (!E.basin.copy_page_from_kv_async(E.kv, pages, h, (void*) E.basin_spill_stream_, cerr)) {
                    E.basin.release(h);
                    ++E.basin_copy_fail;
                    std::fprintf(stderr, "v2 basinkv (m13-c): an async page copy-out failed: %s\n", cerr.c_str());
                    break;
                }
                if (keyed) batch.pubs.push_back({r.keys[(size_t) i], h, gen});
            } else {
                if (!E.basin.copy_page_from_kv(E.kv, pages, h, (void*) E.ex.stream(), cerr)) {
                    E.basin.release(h);                       // unkeyed: straight back to the free list
                    ++E.basin_copy_fail;
                    std::fprintf(stderr, "v2 basinkv (§353): a page copy-out failed: %s\n", cerr.c_str());
                    break;
                }
                // PUBLISH-AFTER-COPY: the key binds only once the bytes are actually in the slot, so a failed
                // copy can never hand a half-written page to the next stream that asks for this key.
                if (keyed) E.basin.publish_key(r.keys[(size_t) i], h, gen);
            }
        }
        r.basin_host[(size_t) i] = (int32_t) h;
        ++r.basin_spilled;
        ++moved;
        // The VRAM half goes back the way end_slot returns a sealed page: THROUGH the radix, never bare
        // (§358(b) law).  A page another stream shares keeps its refcount and its key; ours stops naming it.
        for (int64_t q = 0; q < E.n_qsa; ++q) {
            const size_t ix = (size_t) i * (size_t) E.n_qsa + (size_t) q;
            if (r.sealed[ix] == kNoPage) continue;
            if (async_mode) {
                batch.rels.push_back({r.sealed[ix], (int) q, r.keys[(size_t) i]});
            } else {
                E.radix.release(E.kv, (int) q, r.keys[(size_t) i], r.sealed[ix]);
            }
            r.sealed[ix] = kNoPage;                                        // push_tables reads the host slot
        }
    }
    if (!moved) {
        if (async_mode && !src_ordered) {
            basin_recycle_event(E, batch.ev_done);
            basin_recycle_event(E, batch.ev_src);
            basin_recycle_event(E, batch.ev_src0);
        } else if (async_mode) {
            cudaEventRecord(batch.ev_done, E.basin_spill_stream_);
            E.pending_basin_spills.push_back(std::move(batch));
        }
        return 0;
    }
    if (first) E.basin.note_stream_spilled();
    if (async_mode) {
        cudaEventRecord(batch.ev_done, E.basin_spill_stream_);
        // Multi-stream ordering guard (mandatory): no compute stream may read a half-written host slot.
        // (a) E.ex.stream(), (b) legacy stream 0 when decode_prio_active() is false, (c) ping-pong lane B.
        cudaStreamWaitEvent(E.ex.stream(), batch.ev_done, 0);
        if (!decode_prio) cudaStreamWaitEvent((cudaStream_t) 0, batch.ev_done, 0);
        if (E.pp_stream_b_) cudaStreamWaitEvent(E.pp_stream_b_, batch.ev_done, 0);
        batch.moved = moved;
        E.pending_basin_spills.push_back(std::move(batch));
        E.live_census_dirty = true;
        return moved;
    }
    E.radix.prune(E.kv);
    // Parked chunks buy the expert tier nothing (§334-B1b): unmap the refcount-0 KV groups the spill just
    // created and hand the chunks to the DRIVER, the same pair §336-B2's grow-back uses.
    E.kv.evict_cached(moved * E.n_qsa);
    E.pool.release_free(moved * E.n_qsa * E.geo.page_bytes);
    // The figure Gate 3.3's <= 450 MiB bar reads is the ACTIVE-STREAM KV footprint after the spill landed
    // (§380: active-stream semantics, matching Gate 3 core), high-water over all such samples.  The whole-pool
    // figure is tracked alongside and printed as pool_kv_mib, and `pre` above stays the all-in-VRAM pool
    // counterfactual, so the report can price what the spill avoided without quoting it as the active figure.
    const int64_t post = basin_active_kv_mib(E);
    if (post > E.basin_peak_vram_mib) E.basin_peak_vram_mib = post;
    const int64_t pool = basin_kv_mib(E);
    if (pool > E.basin_pool_kv_mib) E.basin_pool_kv_mib = pool;
    E.live_census_dirty = true;
    return moved;
}

// ------------------------------------------------------------------ conversation cache
// A cached conversation is TWO things at one page boundary: the sealed pages that carry the KV, and the stream's
// running state AT that cell (the GDN recurrence, the conv history, the PLE window, the two PLE predecessors).
// Either half alone is wrong - pages without the state restart the recurrence at zero, state without the pages
// leaves the attention with nothing to gather - so an entry carries both, and adoption takes both or neither.
//
// The pages have to be PINNED to survive the request that made them: end_slot drops the slot's reference, the
// radix entry holds none, and an unmapped page is only a stale key.  A pinned page is KV window the running
// streams cannot use, so the cache is bounded in conversations AND in pinned tokens, and the least-recently-used
// conversation hands its pins back when the budget says so.
// The cache's own hold on a page.  The boundaries of one conversation pin overlapping prefixes, so the hold is
// counted per page: the first entry claims, the last one lets go.  Counted, because evicting a conversation's
// shallower boundary must not unmap pages its deeper boundary is still using.
// §336-A: the two prefix-cache defect fixes below (adopted-ancestor protection + per-request checkpoint
// ownership), default ON; HG_PREFIX_FIX=0 restores the f9fad7b1 behavior byte-identically, so the
// flip-identity check can prove it.  env_bool is defined with the other prefix levers further down.
bool env_bool(const char* k, bool dflt);
bool prefix_no_reown();   // defined with the §332-P0 levers below; ck_save's owner-preserve rule reads it
bool prefix_fix() {
    static const bool on = env_bool("HG_PREFIX_FIX", true);
    return on;
}
// §336-A amendment: the VRAM headroom guard (CompositionHook::ensure_vram_headroom), default ON;
// HG_VRAM_GUARD=0 restores the pre-guard posture byte-identically.
bool vram_guard() {
    static const bool on = env_bool("HG_VRAM_GUARD", true);
    return on;
}
// §336-B2: bidirectional expert-tier elasticity (VramPool::release_free + CompositionHook::try_grow_expert_tier
// wired at end_slot), default ON; HG_VRAM_ELASTIC=0 restores the bae1d34d posture byte-identically.
bool vram_elastic() {
    static const bool on = env_bool("HG_VRAM_ELASTIC", true);
    return on;
}
// §336-B2: the run_window prefill-share fix (the old share divided kWindowMaxT by EVERY feeding stream, so
// decode streams silently ate the prompt budget: 3 decoding + 1 prefilling gave share 4, not 13).
// HG_SCHED_PREFILL_SHARE=0 restores the bae1d34d share byte-identically.
bool sched_prefill_share() {
    static const bool on = env_bool("HG_SCHED_PREFILL_SHARE", true);
    return on;
}

void ck_pin(Engine& E, PageId pg, int layer, uint64_t key) {
    if (pg == kNoPage) return;
    if (++E.ck_refs[pg] == 1) {
        E.kv.claim(pg);
        E.ck_where[pg] = {layer, key};
        ++E.ck_pages;
    }
}

void ck_unpin(Engine& E, PageId pg) {
    if (pg == kNoPage) return;
    auto it = E.ck_refs.find(pg);
    if (it == E.ck_refs.end()) return;
    if (--it->second == 0) {
        E.ck_refs.erase(it);
        auto w = E.ck_where.find(pg);
        if (w != E.ck_where.end()) {
            E.radix.release(E.kv, w->second.first, w->second.second, pg);
            E.ck_where.erase(w);
        }
        --E.ck_pages;
    }
}

// M9-B B2 (HG_M9B_BASIN_CKPT, default OFF): read the lever once per process, the way the other prefix levers
// cache theirs.  Unset, every hybrid branch below is dead and the checkpoint path is the shipped one.
static bool basin_ckpt_on() { static const bool v = hg_m9b_basin_ckpt(); return v; }

void ck_release_pages(Engine& E, Engine::CkEntry& e) {
    for (PageId pg : e.pages) ck_unpin(E, pg);
    e.pages.clear();
    e.keys.clear();
    // M9-B B2: the host half of a hybrid boundary goes back to the arena through the SAME single release
    // point, and the list is cleared immediately so a second call (the supersede path, then shutdown) can
    // never hand the same reference back twice.  An arena that was never opened ignores the release; the
    // shutdown order guarantees the ckpt drain runs BEFORE E.basin.close() computes its leaks.
    for (const Engine::CkEntry::BasinRef s : e.basin_slots)
        if (s.h >= 0) E.basin.release((long long) s.h);
    e.basin_slots.clear();
    e.logical_keys.clear();
    e.logical_pages = 0;
}

// §352 M2-A: an async ck_save (STATE_IO posture) leaves the block being filled on the io stream; this is the
// one place that waits for it.  Every site that reads, recycles or frees a block calls this first, so the
// event's lifetime is exactly the block's uncertainty window.  Null event = the shipped sync path, no wait.
void ck_block_ready(Engine&, Engine::CkEntry& e) {
    if (!e.ck_done) return;
    cudaEventSynchronize(e.ck_done);
    cudaEventDestroy(e.ck_done);
    e.ck_done = nullptr;
}

// Hand a superseded state block to the recycle list, keeping that list short.  A deepening conversation replaces
// its own boundary at every save, so a retired block is one the same conversation will never ask for again; the
// §334-B2 amendment caps the cache at ~4 blocks (HG_PREFIX_STATE_FREE_BLOCKS) and hands the rest straight
// back to the allocator, because a pinned 22 MiB block held for the life of the process is host memory the expert
// tier and the KV pool cannot use.  Oldest first: the newest block is the one the next save of the same stream
// reuses.  0 disables recycling, so every retired block is freed on the spot.
void ck_retire_block(Engine& E, char* blk, int64_t bytes, bool pinned) {
    if (!blk) return;
    E.ckpt_free.push_back({blk, bytes, pinned});
    E.ckpt_free_bytes += bytes;
    static const int64_t cap = [] {
        const char* v = hg_env("HG_PREFIX_STATE_FREE_BLOCKS");
        const int64_t n = v ? std::atoll(v) : 4;
        return n > 0 ? n : 0;
    }();
    while ((int64_t) E.ckpt_free.size() > cap) {
        const Engine::CkBlock dead = E.ckpt_free.front();
        E.ckpt_free.erase(E.ckpt_free.begin());
        E.ckpt_free_bytes -= dead.bytes;
        ++E.ck_blocks_freed;
        if (dead.pinned) cudaFreeHost(dead.p); else std::free(dead.p);
    }
}

// §358 (c): the StateIOService worker thread never touches PagedKvPool or the block recycle list - the pool
// is not thread-safe and main mutates it concurrently (the 352 Gate 4 race: process_job's kv.release_page
// against main's alloc/claim/release).  The worker ENQUEUES retired claims and handed-off state blocks; this
// is the only drain, called from the main thread at every pool site: ck_save, ck_drop, ck_adopt, end_slot,
// state_io_adopt and the close path.  Reaped blocks go through ck_retire_block, so the recycle list and its
// census (state_free_blocks / state_blocks_freed) finally see the handed-off blocks (the 352 io-arm 0/0/0).
void state_io_reap(Engine& E) {
    reap_basin_spills(E, false);
    if (!E.state_io_on) return;
    std::vector<PageId> pages;
    std::vector<StateIOService::RetiredBlock> blocks;
    if (!E.state_io.take_retired(pages, blocks)) return;
    for (PageId p : pages) if (p != kNoPage) E.kv.release_page(p);
    for (const auto& b : blocks) ck_retire_block(E, b.p, b.bytes, b.pinned);
}

int64_t reclaim_idle_slot_kv_for_vram(Engine& E, int64_t want_bytes) {
    if (!E.pending_basin_spills.empty()) reap_basin_spills(E, true);
    state_io_reap(E);
    if (want_bytes <= 0) return 0;
    E.radix.prune(E.kv);
    const int64_t page_bytes = E.geo.page_bytes > 0 ? E.geo.page_bytes : 1;
    const int64_t free_cached = E.kv.slots_free_cached();
    int64_t ev_want = 0, rel_unused = 0;
    hydragen::v2_reclaim_kv_targets(want_bytes, page_bytes, free_cached, 0, ev_want, rel_unused);
    const int64_t ev = E.kv.evict_cached(ev_want);
    const auto ps = E.pool.stats();
    int64_t ev_unused = 0, rel_cap = 0;
    hydragen::v2_reclaim_kv_targets(want_bytes, page_bytes, 0, ps.free_chunks * ps.chunk_bytes,
                                    ev_unused, rel_cap);
    const int64_t rel = E.pool.release_free(rel_cap);
    return ev * page_bytes + rel;
}

// §358 (d): `spill` marks an EVICTIVE drop - the conversation is gone and a later request may adopt its
// state.  Depth-trim calls with spill=false: a trimmed boundary is one this still-running conversation
// replaced on its own, and paying a D2H for it inside the save path is what put 133 spills and 703 MiB of
// eviction traffic on the live C4 waves (ck_save_ms 31.2 vs ctl 8.6).  Whole-conversation eviction spills
// ONLY the deepest boundary of the evicted owner - the one its next turn's chain walk reaches first; the
// shallower ones of the same owner are dead weight the adopt path never asks for.
void ck_drop(Engine& E, uint64_t key, bool spill) {
    state_io_reap(E);                                   // §358 (c)
    auto it = E.ckpt.find(key);
    if (it == E.ckpt.end()) return;
    // §352 M2-A: the eviction site.  BEFORE the checkpoint's page pins go away, hand the sealed page list and
    // the owned state block to the StateIOService.  The service takes its own temporary claim on every page
    // it copies and releases it only when the io-stream D2H lands, so ck_release_pages below cannot pull a
    // slot out from under a copy in flight (the zero-M-D2 law).  When the spill is accepted the block moves
    // to the service and must NOT be retired here.  At STATE_IO=0 this whole branch is skipped and ck_drop is
    // the shipped path byte for byte.
    bool handed_off = false;
    // M9-B: a hybrid spill needs BOTH levers - HG_M9B_BASIN_CKPT to have built the hybrid record, and
    // HG_M9B_BASIN_HYBRID_RESTORE to be able to read it back.  Parking pages the restore can never use would
    // be pure cost, so with only the first lever armed a hybrid boundary retires exactly as it did before B3.
    const bool hyb_spill = E.basin_on && basin_ckpt_on() && hg_m9b_basin_hybrid_restore();
    if (E.state_io_on && spill && (it->second.basin_slots.empty() || hyb_spill)) {
        // M9-B B2/B3: a HYBRID entry (some of its pages are BasinKV host slots) is only worth handing to the
        // StateIO service once the spill can carry BOTH halves.  spill_checkpoint prices the boundary off the
        // page list it is given and files a manifest whose chain must start at page 0, so feeding it the hot
        // half alone would file a manifest nothing can ever adopt.  With HG_M9B_BASIN_CKPT armed the record
        // itself (logical_keys + basin_slots, one row per logical page) is the authority: the call below
        // rebuilds the full interleaved chain, kNoPage at the host-backed positions, and packs those pages'
        // bytes out of the arena HERE, on the main thread - the worker files finished blocks and never touches
        // the arena (the thread-safety law).  With B2 off basin_slots is always empty and this is the shipped
        // guard.
        // §358 (d): deepest-of-remaining-owner guard.  ck_drop_owner and the flush loops walk the LRU, so the
        // owner's deepest entry is the LAST one dropped and is the only one that sees no deeper sibling.
        bool deepest = true;
        // M9-B fix 3: §358 (d) ranks the owner's entries by DEPTH, and for a hybrid entry `keys` holds only the
        // VRAM-backed pages - a 126K stream spilled to BasinKV carries ~256*Q of them while its logical depth is
        // 1,968*Q.  Ranking on keys.size() let a shallower unspilled 24K entry (384*Q) outrank it and veto the
        // spill of the deeper boundary.  logical_pages * n_qsa is the depth the chain actually has; entries
        // without a hybrid record (every shipped entry) keep the shipped figure.
        const int64_t QD = std::max<int64_t>(1, E.n_qsa);
        auto ck_depth = [&](const Engine::CkEntry& ce) -> int64_t {
            return ce.logical_pages > 0 ? ce.logical_pages * QD : (int64_t) ce.keys.size();
        };
        const int64_t my_depth = ck_depth(it->second);
        for (const uint64_t k2 : E.ckpt_lru) {
            if (k2 == key) continue;
            auto o = E.ckpt.find(k2);
            if (o != E.ckpt.end() && o->second.owner == it->second.owner
                    && ck_depth(o->second) > my_depth) { deepest = false; break; }
        }
        if (deepest) {
            ck_block_ready(E, it->second);
            const int64_t logical = (int64_t) it->second.keys.size() / std::max<int64_t>(1, E.n_qsa);
            const int64_t Q = std::max<int64_t>(1, E.n_qsa);
            const int64_t NL = it->second.logical_pages;
            if (hyb_spill && NL > 0 && (int64_t) it->second.basin_slots.size() == NL
                    && (int64_t) it->second.logical_keys.size() == NL) {
                std::vector<PageId> fp((size_t) (NL * Q), kNoPage);
                std::vector<uint64_t> fk((size_t) (NL * Q), 0);
                size_t j = 0;
                bool exact = true;
                for (int64_t i = 0; i < NL && exact; ++i)
                    for (int64_t q = 0; q < Q; ++q) {
                        fk[(size_t) (i * Q + q)] = it->second.logical_keys[(size_t) i];
                        if (it->second.basin_slots[(size_t) i].h >= 0) continue;      // host-backed hole
                        if (j < it->second.pages.size()
                                && it->second.keys[j] == it->second.logical_keys[(size_t) i])
                            fp[(size_t) (i * Q + q)] = it->second.pages[j++];
                    }
                if (!exact || j != it->second.pages.size()) {
                    // The record does not line up page for page.  Retire the boundary rather than file a
                    // manifest whose chain is wrong: nothing was taken, so the retire path below runs as is.
                    std::fprintf(stderr, "basinkv spill skip: record mismatch key=%llx nl=%lld pages=%zu j=%zu\n",
                                 (unsigned long long) key, (long long) NL,
                                 it->second.pages.size(), j);
                } else {
                    // M13 Lane 2b (audit catch 1): pack_layer_page copies out of the arena's pinned host RAM with
                    // CPU memcpy, which does not wait on basin_spill_stream_'s ev_done.  Retire every in-flight
                    // async spill first: a >24K checkpoint saved after basin_spill and evicted to StateIO before
                    // ev_done retires would otherwise file half-written D2H bytes into the parked page.
                    if (!E.pending_basin_spills.empty()) reap_basin_spills(E, true);
                    const int64_t packed = E.state_io.packed_bytes();
                    std::vector<uint8_t*> hb((size_t) (NL * Q), nullptr);
                    bool packed_ok = packed > 0;
                    for (int64_t i = 0; i < NL && packed_ok; ++i) {
                        const Engine::CkEntry::BasinRef s = it->second.basin_slots[(size_t) i];
                        if (s.h < 0) continue;
                        for (int64_t q = 0; q < Q; ++q) {
                            uint8_t* blk = (uint8_t*) std::malloc((size_t) packed);
                            if (!blk || !E.basin.pack_layer_page(s.h, s.gen, (int) q, blk)) {
                                if (blk) std::free(blk);
                                packed_ok = false; break;      // a slot that changed hands: do not file it
                            }
                            hb[(size_t) (i * Q + q)] = blk;
                        }
                    }
                    if (!packed_ok) {
                        for (uint8_t* x : hb) std::free(x);    // never handed over, so freed here
                    } else {
                        handed_off = E.state_io.spill_checkpoint(
                            E.kv, E.ex.stream(), fp, fk, NL * E.geo.page_tokens,
                            it->second.block, it->second.block_bytes, it->second.block_pinned,
                            it->second.pos_next, hb);          // takes the blocks on every path
                    }
                }
            } else {
                handed_off = E.state_io.spill_checkpoint(
                    E.kv, E.ex.stream(), it->second.pages, it->second.keys,
                    logical * E.geo.page_tokens,
                    it->second.block, it->second.block_bytes, it->second.block_pinned,
                    it->second.pos_next);
            }
        }
    }
    ck_release_pages(E, it->second);
    if (it->second.block && !handed_off)
        ck_retire_block(E, it->second.block, it->second.block_bytes, it->second.block_pinned);
    E.ckpt.erase(it);
    for (auto q = E.ckpt_lru.begin(); q != E.ckpt_lru.end(); ++q)
        if (*q == key) { E.ckpt_lru.erase(q); break; }
    // §333-B: a boundary that stops existing must also leave every slot's chain and every slot's protected key, or
    // a slot goes on protecting and re-retiring a key that is already gone and its depth trim retires nothing.
    for (auto& s : E.slots) {
        for (auto q = s.ckpt_chain.begin(); q != s.ckpt_chain.end();)
            q = (*q == key ? s.ckpt_chain.erase(q) : q + 1);
        if (s.ckpt_keep == key) s.ckpt_keep = 0;
        if (s.adopted_key == key) s.adopted_key = 0;   // §336-A: a dead key must leave the adopted marker too
    }
    E.live_census_dirty = true;
}

// Staged KV-page pressure reclaim. Returns 1 if the stage reclaimed or shrank anything worth a retry, 0 otherwise.
static int reclaim_kv_on_pressure(Engine& E, Slot* active_slot, int stage) {
    const int64_t reaped_basin = reap_basin_spills(E, true);
    auto spill_prune_evict_release = [&]() -> int {
        const int64_t spilled = active_slot ? basin_spill(E, *active_slot) : 0;
        E.radix.prune(E.kv);
        const int64_t evicted = E.kv.evict_cached(E.kv.slots_free_cached());
        const auto ps = E.pool.stats();
        const int64_t released = E.pool.release_free(ps.free_chunks * ps.chunk_bytes);
        return (spilled > 0 || evicted > 0 || released > 0) ? 1 : 0;
    };
    if (stage == 1) {
        const int64_t cached_before = E.kv.slots_free_cached();
        state_io_reap(E);
        const int64_t reaped = E.kv.slots_free_cached() - cached_before;
        const int nd = spill_prune_evict_release();
        return (reaped_basin > 0 || reaped > 0 || nd) ? 1 : 0;
    }
    if (stage == 2) {
        int did = 0;
        if (!E.ckpt.empty()) {
            while (!E.ckpt_lru.empty()) {
                const size_t before = E.ckpt_lru.size();
                ck_drop(E, E.ckpt_lru.front(), true);   // §358 (d): pressure flush = eviction
                if (E.ckpt_lru.size() == before) E.ckpt_lru.pop_front();
            }
            E.ckpt.clear();
            ++E.prefix_pressure;
            did = 1;
        }
        if (E.state_io_on) {
            E.state_io.drain();
            did = 1;
        }
        state_io_reap(E);
        const int nd = spill_prune_evict_release();
        return (did || nd) ? 1 : 0;
    }
    if (stage == 3) {
        if (!E.hook.tier_released() && vram_guard()) {
            std::string gerr;
            const int64_t before = E.mc.experts().valid() ? E.mc.experts().mapped_bytes() : 0;
            const bool ok = serve_ensure_vram_headroom(E, 128ll << 20, gerr);
            pp_refresh_b(E);
            const int64_t after = E.mc.experts().valid() ? E.mc.experts().mapped_bytes() : 0;
            return (ok && after < before) ? 1 : 0;
        }
        return 0;
    }
    return 0;
}

// Give back every boundary one conversation holds.  The budget is priced per conversation, not per entry: at C4
// four conversations of ~20K tokens need ~80K pinned tokens, and an entry-by-entry trim nibbled one boundary
// from each of them in turn, so NO conversation kept a checkpoint its next turn could adopt - the frozen C4
// wave measured reuse 70.7% -> 53.5% and wall 1,297.5 -> 2,069.4 s on the post-fix binary. Dropping the oldest
// conversation whole leaves the others usable and is the honest LRU: a conversation that has not been asked
// about recently is the one whose state is worth least.
void ck_drop_owner(Engine& E, int64_t owner) {
    std::vector<uint64_t> keys;
    for (uint64_t k : E.ckpt_lru) {
        auto it = E.ckpt.find(k);
        if (it != E.ckpt.end() && it->second.owner == owner) keys.push_back(k);
    }
    for (uint64_t k : keys) ck_drop(E, k, true);   // §358 (d): whole-conversation eviction; deepest guard inside
    // A slot whose protected boundary just went must stop protecting it, or its depth trim would keep trying to
    // hold a key that no longer exists and the next save would drop nothing.
    for (auto& s : E.slots) {
        // §336-A bug 2: with the fix on, `owner` is a request id, not a slot id - match the slot that is
        // RUNNING that request.  With it off this is the shipped slot-id match, byte for byte.
        if (prefix_fix() ? s.req_id != owner : s.id != owner) continue;
        for (auto q = s.ckpt_chain.begin(); q != s.ckpt_chain.end();)
            q = (E.ckpt.count(*q) ? q + 1 : s.ckpt_chain.erase(q));
        if (s.ckpt_keep && !E.ckpt.count(s.ckpt_keep)) s.ckpt_keep = 0;
    }
}

void ck_trim(Engine& E) {
    // ck_pages counts PER-LAYER pins: one logical page of KV is Q of them.  The budget is spoken in KV tokens, so
    // the two meet at page_tokens * Q.
    const int64_t page_budget =
        E.o.prefix_cache_tokens / std::max<int64_t>(1, E.geo.page_tokens) * std::max<int64_t>(1, E.n_qsa);
    // Never trim to zero: one conversation must be allowed to hold the budget on its own, or a long conversation
    // would evict itself the moment it saved.
    while (E.ckpt_lru.size() > 1 &&
           ((int64_t) E.ckpt.size() > E.o.prefix_cache_entries * std::max<int64_t>(1, E.o.prefix_cache_depth) ||
            E.ck_pages > page_budget)) {
        // §336-A bug 2: an entry owned by a request that is STILL RUNNING is the state that request's next
        // turn will adopt; evicting it mid-flight is what wiped slot 0's fresh C4 Turn-3 checkpoint because an
        // old C1 entry owned by the same slot id sat at the LRU front.  With the fix, walk the LRU for the
        // OLDEST entry whose owner is not any live slot's current request, and only fall back to the LRU
        // front when every entry is live-owned.  With the fix off, this is the shipped front pick.
        uint64_t k = 0;
        if (prefix_fix()) {
            for (uint64_t kk : E.ckpt_lru) {
                auto pre = E.ckpt.find(kk);
                if (pre == E.ckpt.end()) continue;      // stale LRU row; the front path below reaps those
                bool live = false;
                for (const auto& s : E.slots)
                    if (s.active && s.req_id == pre->second.owner) { live = true; break; }
                if (!live) { k = kk; break; }
            }
            if (!k) k = E.ckpt_lru.front();
        } else {
            k = E.ckpt_lru.front();
        }
        auto it = E.ckpt.find(k);
        if (it == E.ckpt.end()) { E.ckpt_lru.pop_front(); continue; }
        const int64_t owner = it->second.owner;
        // One conversation owns everything: there is nobody else to evict, so price it entry by entry instead
        // of emptying the cache (the guard above is what keeps a long conversation from evicting itself).
        int64_t owned = 0;
        for (const auto& kv : E.ckpt) if (kv.second.owner == owner) ++owned;
        if (owner < 0 || owned >= (int64_t) E.ckpt.size()) {
            E.ckpt_lru.pop_front();
            ck_drop(E, k, true);             // §358 (d): evictive; one release path, chains pruned on all of them
            ++E.prefix_evicts;
            continue;
        }
        ck_drop_owner(E, owner);
        ++E.prefix_evicts;
    }
}

// §333-B: does a conversation OTHER than `self` still hold this boundary?  Adoption puts the adopted key in the
// adopting slot's chain and marks it that slot's protected boundary (ck_adopt sets ckpt_chain = {use_key} and
// ckpt_keep = use_key), so the live slots are the complete list of holders at the instant a save runs.  A slot
// whose request has ended holds no chain (end_slot resets the Slot), which is right: its next turn re-adopts by
// walking the radix and finds the entry by key, not by chain.
// §336-A bug 1: with the fix ON, adoption records the ancestor in adopted_key instead of the chain (the chain
// tracks only self-saved checkpoints), so the adopted marker counts as a hold here too.  With the fix OFF the
// marker stays 0 and this check is inert.
bool ck_held_by_other(const Engine& E, int64_t self, uint64_t key) {
    for (const auto& s : E.slots) {
        if (s.id == self) continue;
        if (s.ckpt_keep == key) return true;
        if (s.adopted_key == key) return true;
        for (uint64_t k : s.ckpt_chain) if (k == key) return true;
    }
    return false;
}

// §334-B3 field hunt: hash one checkpoint block field by field and print it.  The block is
// [gdn_state][gdn_conv][ple_hist][ple_prev][pos_next] in exactly the order CompositionHook::save_state writes
// them, so a whole-block mismatch still cannot say which field moved.  Every float field also gets max|x| and
// sum|x|: a field whose hash differs but whose max and sum match to the printed digits is a low-bit difference,
// while a field whose max or sum moves is a real value difference.  The two integer fields print as values, so
// their diff is exact.  The slot id rides on every line because several conversations file at the same pos_next
// concurrently, and without it a cross-run join can only compare multisets, never one stream.  `verb` is "dump"
// at a save site and "load" at an adoption, so one run can say whether the bytes that went into a block are the
// bytes that came out of it - the question the same-path parity FAIL leaves open.  Reached only when
// HG_STATE_DUMP is set; the shipped path never calls it (#4402).
void ck_dump_block(const char* verb, const char* site, Engine& E, int64_t slot, const char* blk,
                   int64_t need, int64_t pos) {
    static const int64_t dump_at = [] {
        const char* v = hg_env("HG_STATE_DUMP");
        return v ? std::atoll(v) : -1;
    }();
    if (dump_at < 0 || (dump_at != 0 && pos != dump_at) || !blk || need <= 0) return;
    auto fnv = [](const char* p, int64_t n) {
        uint64_t h = 1469598103934665603ULL;            // FNV-1a 64
        for (int64_t i = 0; i < n; ++i) { h ^= (unsigned char) p[i]; h *= 1099511628211ULL; }
        return h;
    };
    std::fprintf(stderr, "state %s: site=%s slot=%lld boundary=%lld pos_next=%lld bytes=%lld hash=%016llx\n",
                 verb, site, (long long) slot, (long long) (pos / E.geo.page_tokens * E.geo.page_tokens),
                 (long long) pos, (long long) need, (unsigned long long) fnv(blk, need));
    // §336-C2 gate (c): the raw bytes, on disk, so the mid-chunk snapshot and the shipped end-of-chunk
    // save_state at the SAME boundary can be compared with `cmp` and hashed with sha256sum - a 64-bit digest
    // matching is strong evidence, a byte compare is the proof the gate asks for.  One file per (site, slot,
    // pos_next); HG_STATE_DUMP_DIR is unset in every board arm, so this never runs there.
    static const char* dump_dir = [] {
        const char* v = hg_env("HG_STATE_DUMP_DIR");
        return (v && *v) ? v : nullptr;
    }();
    if (dump_dir && std::strcmp(verb, "dump") == 0) {
        char path[512];
        std::snprintf(path, sizeof path, "%s/%s-slot%lld-pos%lld.bin", dump_dir, site,
                      (long long) slot, (long long) pos);
        if (FILE* f = std::fopen(path, "wb")) {
            const size_t w = std::fwrite(blk, 1, (size_t) need, f);
            std::fclose(f);
            std::fprintf(stderr, "state dump file: %s (%zu/%lld bytes)\n", path, w, (long long) need);
        } else {
            std::fprintf(stderr, "state dump file: %s OPEN FAILED\n", path);
        }
    }
    const int64_t gs = E.hook.state_gdn_state_bytes(), gc = E.hook.state_gdn_conv_bytes(),
                  ph = E.hook.state_ple_bytes(), ix = E.hook.state_idx_bytes();
    const int64_t tl = need - gs - gc - ph - ix;
    if (gs > 0 && gc > 0 && ph > 0 && ix >= 0 && tl == 3 * (int64_t) sizeof(int64_t)) {
        auto absd = [](double v) { return v < 0.0 ? -v : v; };
        auto stats_bf16 = [&](const char* p, int64_t n, double& mx, double& sum) {
            mx = 0.0; sum = 0.0;                       // bf16: the 16 high bits of an IEEE float
            for (int64_t i = 0; i + 1 < n; i += 2) {
                uint16_t w; std::memcpy(&w, p + i, 2);
                uint32_t b = (uint32_t) w << 16; float f; std::memcpy(&f, &b, 4);
                double a = absd((double) f); if (a > mx) mx = a; sum += a;
            }
        };
        auto stats_f32 = [&](const char* p, int64_t n, double& mx, double& sum) {
            mx = 0.0; sum = 0.0;
            for (int64_t i = 0; i + 3 < n; i += 4) {
                float f; std::memcpy(&f, p + i, 4);
                double a = absd((double) f); if (a > mx) mx = a; sum += a;
            }
        };
        double m1, s1, m2, s2, m3, s3, m4 = 0.0, s4 = 0.0;
        stats_bf16(blk, gs, m1, s1);
        stats_f32(blk + gs, gc, m2, s2);
        stats_f32(blk + gs + gc, ph, m3, s3);
        // The indexer span is per layer [idx_tail][idx_dead][idx_block_pos]; the stats cover the two float
        // fields only, so the int32 counter is never read as a float.
        const int64_t fl = E.hook.state_idx_floats_per_layer();
        const int64_t layer_bytes = fl * (int64_t) sizeof(float) + (int64_t) sizeof(int32_t);
        for (int64_t off = 0; ix > 0 && off + layer_bytes <= ix; off += layer_bytes) {
            double mm, ss;
            stats_f32(blk + gs + gc + ph + off, fl * (int64_t) sizeof(float), mm, ss);
            if (mm > m4) m4 = mm;
            s4 += ss;
        }
        int64_t pv0 = 0, pv1 = 0, pn = 0;
        std::memcpy(&pv0, blk + gs + gc + ph + ix, sizeof pv0);
        std::memcpy(&pv1, blk + gs + gc + ph + ix + sizeof pv0, sizeof pv1);
        std::memcpy(&pn, blk + gs + gc + ph + ix + 2 * (int64_t) sizeof(int64_t), sizeof pn);
        std::fprintf(stderr,
                     "state %s parts: slot=%lld pos_next=%lld gdn_state=%lld/%016llx gdn_conv=%lld/%016llx "
                     "ple_hist=%lld/%016llx idx_state=%lld/%016llx ple_prev=%lld,%lld pos_next_field=%lld\n",
                     verb, (long long) slot, (long long) pos,
                     (long long) gs, (unsigned long long) fnv(blk, gs),
                     (long long) gc, (unsigned long long) fnv(blk + gs, gc),
                     (long long) ph, (unsigned long long) fnv(blk + gs + gc, ph),
                     (long long) ix, (unsigned long long) fnv(blk + gs + gc + ph, ix),
                     (long long) pv0, (long long) pv1, (long long) pn);
        std::fprintf(stderr,
                     "state %s stats: slot=%lld pos_next=%lld gdn_state max=%.9g sum=%.9g | "
                     "gdn_conv max=%.9g sum=%.9g | ple_hist max=%.9g sum=%.9g | idx_state max=%.9g sum=%.9g\n",
                     verb, (long long) slot, (long long) pos, m1, s1, m2, s2, m3, s3, m4, s4);
    }
    std::fflush(stderr);
}

// The page boundary this slot just sealed is a place a future request can start: save the state there and pin
// the prefix that reaches it.  The state is complete at this instant - every cell below `p` was fed by an
// earlier window, and this window has not begun - which is why the save sits with the seal and not with the
// window end.
// §336-B2 diagnostic: RAII wall timer for the checkpoint path (Engine::ck_* counters, one v2 tele close
// line).  Two chrono calls per save/adopt; nothing else moves.  ck_adopt carries load_state inside it.
struct CkWall {
    double& acc; int64_t& n; const double t0;
    CkWall(Engine& E, double& a, int64_t& c) : acc(a), n(c), t0(now_ms()) { (void) E; }   // M6-Win: E unused (MSVC C4100)
    ~CkWall() { acc += now_ms() - t0; ++n; }
};

// §358 (d): the timed save body.  CkWall covers exactly this function now - the depth trim and ck_trim that
// used to run inside the timer are eviction policy, not checkpoint cost (352 Gate 4 Arm B: 133 in-timer
// depth-trim spills, 10,092 mallocs, 703 MiB D2H, ck_save_ms 31.2 vs ctl 8.6).  Callers call ck_save below.
void ck_save_body(Engine& E, Slot& r, const char* site, char* pre, int64_t pre_bytes) {
    CkWall ck_wall(E, E.ck_save_ms, E.ck_save_n);
    // §336-C2 (2): `pre` is a state block the CALLER already filled at this boundary - the bulk pass's mid-chunk
    // snapshot, captured inside the chunk that sealed it.  ck_save takes ownership either way: every path below
    // either files the block or retires it, so a caller that hands one over never frees it.
    auto refuse = [&]() { if (pre) ck_retire_block(E, pre, pre_bytes, true); };
    if (!E.o.prefix_cache || r.keys.empty()) { refuse(); return; }
    const int64_t Q = E.n_qsa;
    const int64_t logical = (int64_t) r.keys.size();
    // M9-B B2 (:1312 VRAM-only pricing law, Architect ruling): this budget prices what the save PINNS IN
    // VRAM.  A spilled logical page's bytes already live in host RAM and its VRAM slot went back to the pool
    // at spill time, so counting it here refuses the save of a boundary that costs the card nothing - a 128K
    // stream that spilled pins only its ~16K hot tokens against --prefix-cache-tokens 65536.  The host half
    // is priced by BasinKvHostArena's own host_budget_bytes plus its LRU, and ck_trim keeps pricing E.ck_pages
    // (per-layer VRAM pins), which never counted a spilled page.  With the lever off vram_logical == logical
    // and this is the shipped guard, character for character.
    const bool hybrid = E.basin_on && basin_ckpt_on();
    int64_t vram_logical = logical;
    if (hybrid && r.basin_spilled > 0) {
        vram_logical = 0;
        for (int64_t i = 0; i < logical; ++i) {
            const int32_t bh = i < (int64_t) r.basin_host.size() ? r.basin_host[(size_t) i] : -1;
            if (bh >= 0) continue;                                        // host-backed: no VRAM pin here
            for (int64_t q = 0; q < Q; ++q)
                if ((size_t) (i * Q + q) < r.sealed.size()
                        && r.sealed[(size_t) (i * Q + q)] != kNoPage) { ++vram_logical; break; }
        }
    }
    if (vram_logical * E.geo.page_tokens > E.o.prefix_cache_tokens) { refuse(); return; }   // one conversation may not eat the window
    // A boundary deeper than the budget is still worth saving on its own: the guard above stops a conversation
    // from growing past the window, and the trim below is what actually prices it.  What must not happen is a
    // save that pins more than the whole budget and starves the running streams - the claim path flushes the
    // cache before it refuses a page, so the price is paid in evictions, never in a refused request.
    // §334-B2: the block is the GDN/PLE state at this boundary (gdn_state+gdn_conv+ple_hist+ple_prev+pos_next);
    // its size grows with the depth of the boundary, so cut it at what THIS save needs and recycle only a block
    // that actually fits.  A deep boundary can never be written into a shallow block.
    const int64_t need = E.hook.state_bytes(r.id);
    if (need <= 0) { refuse(); return; }
    if (pre && pre_bytes < need) { refuse(); return; }   // a short block cannot hold this boundary's state
    if (need > E.ckpt_bytes) E.ckpt_bytes = need;      // the high-water mark, for the census
    char* blk = pre;
    int64_t blk_bytes = pre ? pre_bytes : 0;
    bool blk_pinned = (pre != nullptr);   // the caller's snapshot block is pinned by construction
    if (!blk) for (size_t i = E.ckpt_free.size(); i-- > 0;) {
        if (E.ckpt_free[i].bytes >= need) {
            blk = E.ckpt_free[i].p; blk_bytes = E.ckpt_free[i].bytes; blk_pinned = E.ckpt_free[i].pinned;
            E.ckpt_free_bytes -= blk_bytes;
            E.ckpt_free.erase(E.ckpt_free.begin() + (long long) i);
            break;
        }
    }
    if (!blk) {
        char* pinned = nullptr;
        if (cudaHostAlloc((void**) &pinned, (size_t) need, cudaHostAllocDefault) == cudaSuccess && pinned) {
            blk = pinned; blk_bytes = need; blk_pinned = true;
        } else {
            blk = (char*) std::malloc((size_t) need);   // unpinned still works; the copy is just slower
            blk_bytes = need; blk_pinned = false;
        }
    }
    if (!blk) return;
    int64_t pos = 0;
    // §336-C1 (4): the save rides the executor's stream.  Every site that files a checkpoint does so at a
    // boundary its own window or bulk pass just wrote on E.ex.stream() - the bulk pass ends by synchronising
    // that stream, and §334-B3 defect 1 caps a prompt block at the page edge so a boundary arrives only at
    // k == 0 of a window, after the previous window's cudaStreamSynchronize.  The block is therefore complete
    // when ck_dump_block hashes it below: save_state closes its own copies with one stream sync.
    // §352 M2-A: under the StateIOService posture the save is QUEUED, not synced: save_state_async forks
    // E.ex.stream() with an event, waits it on the io stream, and enqueues the same block bytes there.
    // The hot lane returns with the copies merely enqueued and the entry carries ck_done; every later reader
    // (ck_adopt, the spill manifest, the retire) waits that event via ck_block_ready.  Any failure falls back
    // to the shipped sync save_state, so a posture that cannot fork still saves correctly.  At STATE_IO=0 the
    // branch below collapses to exactly the 10e9ab46 line it was.
    cudaEvent_t ck_done = nullptr;
    if (!pre && E.state_io_on && blk_pinned) {   // spec: async only into a PINNED block (pageable D2H would serialize on the hot lane)
        cudaEvent_t fork_ev = nullptr, done_ev = nullptr;
        bool armed = cudaEventCreateWithFlags(&fork_ev, cudaEventDisableTiming) == cudaSuccess;
        if (armed) armed = cudaEventCreateWithFlags(&done_ev, cudaEventDisableTiming) == cudaSuccess;
        if (armed && E.hook.save_state_async(r.id, blk, &pos, E.ex.stream(),
                                             E.state_io.io_stream(), fork_ev, done_ev)) {
            ck_done = done_ev;
            ++E.ck_async_saves;
        } else {
            if (done_ev) cudaEventDestroy(done_ev);
        }
        if (fork_ev) cudaEventDestroy(fork_ev);   // the io stream's wait already holds its own reference
    }
    if (!pre && !ck_done && !E.hook.save_state(r.id, blk, &pos, E.ex.stream())) { ck_retire_block(E, blk, blk_bytes, blk_pinned); return; }
    // A block the caller filled carries its own pos_next in the tail field save_state writes (composition.cpp's
    // state layout), which is the boundary the snapshot was taken at.
    if (pre) std::memcpy(&pos, pre + need - (int64_t) sizeof(int64_t), sizeof pos);
    // §334-B3 discriminator: the same page boundary can be filed from the bulk-prefill pass or from the prompt
    // window, and the board showed the two postures behave differently (fill 0.97 vs 0.27).  HG_STATE_DUMP
    // =<boundary> hashes the saved section at that boundary from whichever site files it, so one run can say
    // whether the two paths agree on the bytes; 0 hashes every boundary.
    if (ck_done && hg_env("HG_STATE_DUMP")) cudaEventSynchronize(ck_done);  // the dump hashes bytes
    ck_dump_block("dump", site, E, r.id, blk, need, pos);
    const uint64_t key = r.keys.back();
    Engine::CkEntry e;
    e.block = blk;
    e.block_bytes = blk_bytes;
    e.block_pinned = blk_pinned;
    e.ck_done = ck_done;
    e.pos_next = pos;
    // The budget is priced per conversation (see ck_trim / ck_drop_owner).  §336-A bug 2: with the fix ON the
    // key is the request's monotonic id, not the slot id - slot 0 running PRIME, then C1, then C4 Agent a3
    // must not make all three conversations one evictable owner.
    e.owner = prefix_fix() ? r.req_id : r.id;
    for (int64_t i = 0; i < logical; ++i) {
        // M9-B B2: a host-backed logical page pins its ARENA slot instead of a VRAM page.  The arena never
        // evicts or repurposes a slot at refcount > 0, so the checkpoint's hold is what keeps the bytes
        // readable; the generation rides along so an adopt that arrives after this entry released the slot
        // (it was recycled for another key) is refused rather than reading a stranger's bytes (§358(b)).
        const int32_t bh = hybrid && i < (int64_t) r.basin_host.size() ? r.basin_host[(size_t) i] : -1;
        if (bh >= 0) {
            const uint64_t g = E.basin.slot_gen((long long) bh);
            if (!E.basin.add_ref((long long) bh, g)) {
                ck_release_pages(E, e);            // unwind every pin this save took, VRAM and host alike
                ck_block_ready(E, e);              // the block may still be filling on the io stream
                if (e.block) ck_retire_block(E, e.block, e.block_bytes, e.block_pinned);
                ++E.basin_ckpt_refused;            // counted: the census says why the boundary is gone
                return;
            }
            e.basin_slots.push_back({bh, g});
            e.logical_keys.push_back(r.keys[(size_t) i]);
            continue;
        }
        for (int64_t q = 0; q < Q; ++q) {
            const PageId pg = r.sealed[(size_t) (i * Q + q)];
            if (pg == kNoPage) continue;
            ck_pin(E, pg, (int) q, r.keys[(size_t) i]);   // the pin: without it end_slot's release unmaps the page
            e.pages.push_back(pg);
            e.keys.push_back(r.keys[(size_t) i]);
        }
        if (hybrid) { e.basin_slots.push_back({-1, 0}); e.logical_keys.push_back(r.keys[(size_t) i]); }
    }
    if (hybrid) e.logical_pages = logical;         // the hybrid record is per logical page, end to end
    auto it = E.ckpt.find(key);
    if (it != E.ckpt.end()) {
        const int64_t prev_owner = it->second.owner;
        ck_block_ready(E, it->second);   // §352: the superseded block may still be filling on the io stream
        ck_release_pages(E, it->second);
        if (it->second.block && it->second.block != blk)
            ck_retire_block(E, it->second.block, it->second.block_bytes, it->second.block_pinned);
        it->second = std::move(e);
        // §336-A bug 2: with the no-reown posture, re-filing a boundary an EARLIER request saved must not
        // move its ownership to the later request - the LRU prices the conversation that made the prefix, and
        // a moved owner is how one request's eviction sweep wipes another request's fresh checkpoint.
        if (prefix_fix() && prefix_no_reown()) it->second.owner = prev_owner;
    } else {
        E.ckpt[key] = std::move(e);
        E.ckpt_lru.push_back(key);
    }
    r.ckpt_chain.push_back(key);
    // Still inside the prompt, and the NEXT page would run past its end: this boundary is the one the next turn
    // of this conversation will look for, so it must not be the one the depth trim throws away.
    if (r.produced == 0 && ((int64_t) r.keys.size() + 1) * E.geo.page_tokens > r.prompt_tokens)
        r.ckpt_keep = key;
    ++E.prefix_saves;
}

// §358 (d): ck_save = reap, then the timed save, then the policy work OUTSIDE the timer: this slot's depth
// trim and the global budget trim.  Their spills are eviction, not checkpoint cost, and the depth trim never
// spills at all - a trimmed boundary is one the running conversation replaced, not one it lost.
void ck_save(Engine& E, Slot& r, const char* site, char* pre = nullptr, int64_t pre_bytes = 0) {
    state_io_reap(E);                                   // §358 (c)
    // §353 M2-B BasinKV: a checkpoint's value is the KV pages it pins (ck_refs / ck_where).  A slot that has
    // spilled pages no longer holds the pages of its oldest boundaries - they went back to the pool and their
    // bytes live in the host arena - so pinning them here would pin bytes the stream does not own and would
    // hold VRAM the spill has already handed back.  Refuse the save (counted and printed on the exit census),
    // and still run the trim below, so the boundaries this slot saved BEFORE it spilled retire on schedule.
    // M9-B B2 (HG_M9B_BASIN_CKPT, default OFF): the hybrid posture saves the boundary anyway - the hot pages
    // pin VRAM as before and each spilled page pins its arena slot, so a spilled conversation keeps a
    // boundary its next turn can adopt (Phase 1 R1/R4 measured warm-turn reuse at ZERO for exactly this
    // refusal).  With the lever off this is the shipped refusal.
    if (E.basin_on && r.basin_spilled > 0 && !basin_ckpt_on()) ++E.basin_ckpt_refused;
    else ck_save_body(E, r, site, pre, pre_bytes);
    // §333-B: retiring THIS slot's reference to a boundary is not the same act as destroying the boundary.  At C4
    // four streams adopt the same 16,763-token prime, and the shipped trim called ck_drop on it the moment any one
    // of them saved deeper than --prefix-cache-depth: the page pins went and the entry went for all four.  332-P0
    // measured that as four C4 Turn-1 requests walking 261 radix pages with `present 0` while the census printed
    // `evicts 1`, because this path never touched the eviction counter.  Unlink here; release only when this slot
    // is the last holder, so a shared boundary stays adoptable and ck_trim stays the only place that prices the
    // cache.  This is a defect fix, not a feature, so it is unconditional; the §333 board pair prices it.
    while ((int64_t) r.ckpt_chain.size() > std::max<int64_t>(1, E.o.prefix_cache_depth)) {
        bool retired = false;
        for (size_t i = 0; i < r.ckpt_chain.size(); ++i) {
            if (r.ckpt_chain[i] == r.ckpt_keep) continue;
            const uint64_t k = r.ckpt_chain[i];
            r.ckpt_chain.erase(r.ckpt_chain.begin() + (long long) i);
            if (ck_held_by_other(E, r.id, k)) {
                ++E.prefix_trim_unlinks;        // another stream still needs it: keep it pinned and adoptable
            } else {
                ck_drop(E, k);                  // §358 (d): depth-trim NEVER spills (spill defaults to false)
                ++E.prefix_trim_drops;
            }
            retired = true;
            break;
        }
        if (!retired) break;              // everything still held is protected
    }
    ck_trim(E);
    E.live_census_dirty = true;
    maybe_emit_live_census(E);
}

// §332-P0: the prefix-cache levers, all opt-in.  With these keys unset the path below is the shipped path
// byte for byte (rule #4402).  The 331f evidence line - `hits 8` of 20 requests, `saves 182 evicts 14 entries
// 11`, reuse 70.2%, 301,504 bulk rows and ttftT1 40-53 s at C4 - says the pages are in the radix but the state
// the next turn needs is not at the boundary it reaches.  Three prices can cause that: the LRU order, the
// per-conversation entry cap, and the pinned-token budget.  One board per lever says which binds.
// M6 (§357): hg_env - HG_* first, HYDRAGEN_V2_* / STRATA_* still resolve (one-time deprecation warning).
int64_t env_i64(const char* k, int64_t dflt) {
    const char* v = hg_env(k);
    return v && *v ? (int64_t) atoll(v) : dflt;
}
// §335-P2B-2: a bool knob whose DEFAULT can be ON.  The `getenv(k) != nullptr` pattern above treats "0" as true,
// so a flipped default could not be reverted with =0.  env_bool resolves an unset or empty value to the default
// and an explicit value to on unless it starts with '0' - the same rule bulk_prefill.cpp's pf_env_on uses.
bool env_bool(const char* k, bool dflt) {
    const char* v = hg_env(k);
    return v ? (v[0] != '0') : dflt;
}
bool prefix_trace() { static const bool on = hg_env("HG_PREFIX_TRACE") != nullptr; return on; }
// The four §332-P0 levers below are default ON since the §335-P2B-2 gates; each honors an explicit =0.
bool prefix_touch_on_adopt() {
    static const bool on = env_bool("HG_PREFIX_TOUCH", true);
    return on;
}
bool prefix_chunk_save() {
    static const bool on = env_bool("HG_PREFIX_CHUNK_SAVE", true);
    return on;
}
bool prefix_no_reown() {
    static const bool on = env_bool("HG_PREFIX_NO_REOWN", true);
    return on;
}
bool prefix_touch_owner() {
    static const bool on = env_bool("HG_PREFIX_TOUCH_OWNER", true);
    return on;
}

// v0.3.2 U5: throttled zero-sync live runtime census for the Monitor dashboard.
// HG_LIVE_CENSUS_MS controls the minimum interval between periodic runtime emissions (default 1500 ms;
// <= 0 disables periodic runtime emission and keeps only the unconditional shutdown census).
double live_census_interval_ms() {
    static const double ms = (double) env_i64("HG_LIVE_CENSUS_MS", 1500);
    return ms;
}

bool live_census_due(const Engine& E, double min_interval_ms) {
    const double base = live_census_interval_ms();
    if (base <= 0.0) return false;
    const double iv = min_interval_ms > 0.0 ? min_interval_ms : base;
    return (now_ms() - E.last_live_census_ms) >= iv;
}

void ckpt_live_stats(const Engine& E, int64_t& convs, int64_t& ram_bytes) {
    std::unordered_set<int64_t> owners;
    owners.reserve(E.ckpt.size());
    ram_bytes = 0;
    for (const auto& kv : E.ckpt) {
        owners.insert(kv.second.owner);
        if (kv.second.block) ram_bytes += kv.second.block_bytes;
    }
    convs = (int64_t) owners.size();
}

void emit_runtime_census(Engine& E, int64_t ck_entries, int64_t ck_pins, int64_t ck_convs, int64_t ck_ram_bytes) {
    const auto kc = E.kv.census();
    const int64_t pinned_kv_tokens = ck_pins / std::max<int64_t>(1, E.n_qsa) * E.geo.page_tokens;
    const int64_t pinned_kv_bytes = ck_pins * E.geo.page_bytes;
    std::fprintf(stderr, "hydragen serve prefix cache: %s hits %lld cells %lld saves %lld evicts %lld entries %lld "
                "pressure_flushes %lld pinned_kv_tokens %lld kv_slots_held %lld touch %d chunk_save %d no_reown %d "
                "touch_owner %d depth_trim_unlinks %lld depth_trim_drops %lld state_block_bytes_high %lld "
                "state_free_blocks %zu state_free_bytes %lld state_blocks_freed %lld "
                "conversations %lld ckpt_ram_bytes %lld pinned_kv_bytes %lld\n",
                E.o.prefix_cache ? "on" : "off", (long long) E.prefix_hits, (long long) E.prefix_cells,
                (long long) E.prefix_saves, (long long) E.prefix_evicts, (long long) ck_entries,
                (long long) E.prefix_pressure,
                (long long) pinned_kv_tokens,
                (long long) (kc.slots_live + kc.slots_cached_mapped + kc.slots_cached_unmapped),
                (int) prefix_touch_on_adopt(), (int) prefix_chunk_save(), (int) prefix_no_reown(),
                (int) prefix_touch_owner(), (long long) E.prefix_trim_unlinks,
                (long long) E.prefix_trim_drops, (long long) E.ckpt_bytes,
                (size_t) E.ckpt_free.size(), (long long) E.ckpt_free_bytes, (long long) E.ck_blocks_freed,
                (long long) ck_convs, (long long) ck_ram_bytes, (long long) pinned_kv_bytes);
    {
        const auto sio = E.state_io.census();
        std::fprintf(stderr, "hydragen serve state_io: on=%d host_mib=%lld disk=%d ck_async_saves=%lld "
                             "ck_save_ms=%.1f spills_host=%lld spills_disk=%lld restores_host=%lld "
                             "restores_disk=%lld pages_spilled=%lld pages_restored=%lld pages_dedup_host=%lld "
                             "bytes_d2h_mib=%.1f bytes_h2d_mib=%.1f disk_write_mib=%.1f disk_read_mib=%.1f "
                             "checksum_fails=%lld leaks=%lld spilled_direct_host=%lld "
                             "bytes_direct_host_mib=%.1f restored_host_arena=%lld bytes_host_arena_mib=%.1f "
                             "host_pages_live=%lld host_bytes_live=%lld ram_manifests_live=%lld "
                             "ram_manifest_bytes_live=%lld ram_convs_live=%lld drops_disk=%lld "
                             "swept_disk=%lld\n",
                     (int) E.state_io_on,
                     E.state_io_on ? (long long) (E.state_io.host_budget_bytes() >> 20) : 0LL,
                     (int) E.state_io.disk_on(),
                     (long long) E.ck_async_saves,
                     E.ck_save_n ? E.ck_save_ms / (double) E.ck_save_n : 0.0,
                     (long long) sio.spills_host, (long long) sio.spills_disk,
                     (long long) sio.restores_host, (long long) sio.restores_disk,
                     (long long) sio.pages_spilled, (long long) sio.pages_restored,
                     (long long) sio.pages_dedup_host,
                     sio.bytes_d2h / (1024.0 * 1024.0), sio.bytes_h2d / (1024.0 * 1024.0),
                     sio.disk_write_bytes / (1024.0 * 1024.0), sio.disk_read_bytes / (1024.0 * 1024.0),
                     (long long) sio.checksum_fails, (long long) sio.leaks,
                     (long long) sio.pages_spilled_direct_host,
                     sio.bytes_direct_host / (1024.0 * 1024.0),
                     (long long) sio.pages_restored_host_arena,
                     sio.bytes_host_arena / (1024.0 * 1024.0),
                     (long long) E.state_io.host_pages_held(),
                     (long long) E.state_io.host_bytes_held(),
                     (long long) E.state_io.ram_manifests_held(),
                     (long long) E.state_io.ram_manifest_bytes_held(),
                     (long long) E.state_io.ram_conversations_held(),
                     (long long) sio.drops_disk,
                     (long long) sio.swept_disk);
    }
    {
        const auto bk = E.basin.census();
        std::fprintf(stderr, "hydragen serve basinkv: on=%d host_mib=%lld hot_tok=%lld spill_after=%lld "
                             "streams_spilled=%lld pages_spilled=%lld bytes_d2h_mib=%.1f "
                             "peak_vram_kv_mib=%.1f pre_kv_mib=%.1f pool_kv_mib=%.1f peak_host_kv_mib=%.1f "
                             "ckpt_refused=%lld copy_fails=%lld slots_live=%lld leaks=%lld "
                             "hits=%lld dup_avoided=%lld evictions=%lld cached_pages=%lld\n",
                     (int) E.basin_on, (long long) (bk.host_budget_bytes >> 20),
                     (long long) E.basin_hot_tokens, (long long) E.basin_spill_after,
                     (long long) bk.streams_spilled, (long long) bk.pages_spilled,
                     bk.bytes_d2h / (1024.0 * 1024.0),
                     (double) E.basin_peak_vram_mib, (double) E.basin_pre_kv_mib,
                     (double) E.basin_pool_kv_mib,
                     bk.peak_host_bytes / (1024.0 * 1024.0),
                     (long long) E.basin_ckpt_refused, (long long) E.basin_copy_fail,
                     (long long) bk.in_use, (long long) bk.leaks,
                     (long long) bk.hits, (long long) bk.dup_avoided,
                     (long long) bk.evictions, (long long) bk.cached_pages);
    }
    {
        const auto hc2 = E.mc.host_expert_census();
        std::fprintf(stderr, "hydragen serve host_experts: mode=%s pin_budget_mib=%lld pinned_mib=%lld "
                             "complement_pinned=%d gguf_mode=%d ram_reads=%lld "
                             "file_reads=%lld file_read_mib=%.1f peak_rss_mib=%lld "
                             "rss_anon_mib=%lld rss_file_mib=%lld vm_lck_mib=%lld pages_released_mib=%lld\n",
                     host_expert_mode_name(hc2.mode), (long long) (hc2.pin_budget_bytes >> 20),
                     (long long) (hc2.pinned_bytes >> 20),
                     (int) hc2.complement_pinned, (int) hc2.gguf_mode,
                     (long long) hc2.ram_reads, (long long) hc2.file_reads,
                     hc2.file_read_bytes / (1024.0 * 1024.0), (long long) process_peak_rss_mib(),
                     (long long) hc2.rss_anon_mib, (long long) hc2.rss_file_mib,
                     (long long) hc2.vm_lck_mib, (long long) hc2.pages_released_mib);
    }
    std::fprintf(stderr, "hydragen serve coalesce: bco_cmds %lld bco_adopted_full %lld coprefill_dedup_tokens %lld "
                         "coalesce_passes %lld coalesce_segs %lld coalesce_rows %lld\n",
                 (long long) E.co_bco_cmds, (long long) E.co_adopted_full, (long long) E.co_dedup_tokens,
                 (long long) E.co_passes, (long long) E.co_segs, (long long) E.co_rows);
    std::fprintf(stderr, "hydragen serve admit: refused_sla %lld refused_vram %lld dec_ewma_ms %.2f refused_bulk %lld\n",
                 (long long) E.refused_sla, (long long) E.refused_vram, E.dec_ewma_ms,
                 (long long) E.refused_bulk);
    {
        const CompositionHook::Census bc =
            E.hook_b_open ? E.hook_b.census() : CompositionHook::Census{};
        std::fprintf(stderr, "hydragen serve pingpong: on=%d min_t=%d windows=%lld capture_serial=%lld "
                             "rows_a=%lld rows_b=%lld hookb_vram_mib=%.1f graph_b_captures=%lld "
                             "graph_b_replays=%lld graph_b_eager=%lld graph_b_repatch_fail=%lld "
                             "graph_b_spin=%lld res_refreshes=%lld\n",
                     (int) E.pingpong, E.pp_min_t, (long long) E.pp_windows,
                     (long long) E.pp_capture_serial, (long long) E.pp_rows_a,
                     (long long) E.pp_rows_b, E.hookb_vram_mib,
                     (long long) bc.captures, (long long) bc.replays,
                     (long long) bc.eager_fallbacks, (long long) bc.repatch_failures,
                     (long long) bc.spin_wait_nodes_at_capture, (long long) E.pp_res_refreshes);
    }
    std::fflush(stderr);
}

void maybe_save_expert_usage(Engine& E, bool force) {
    if (E.expert_usage_path.empty()) return;
    if (!force) {
        const double min_ms = (double) std::max<int64_t>(1000, hydragen::hg_env_i64("HG_EXPERT_USAGE_SAVE_MS", 60000));
        if (E.windows < E.last_usage_save_window + 64 || (now_ms() - E.last_usage_save_ms) < min_ms)
            return;
    }
    std::vector<float> scores;
    uint64_t tot_win = 0;
    if (E.hook.export_expert_usage(scores, &tot_win)) {
        std::string uerr;
        if (hydragen::ResidencyService::save_usage_file(
                E.expert_usage_path, E.rg.n_layers, E.rg.n_expert, E.usage_fingerprint, tot_win, scores, uerr)) {
            E.last_usage_save_ms = now_ms();
            E.last_usage_save_window = E.windows;
            if (force) {
                std::fprintf(stderr, "hydragen serve expert-usage: saved %s (windows=%llu)\n",
                             E.expert_usage_path.c_str(), (unsigned long long) tot_win);
            }
        } else {
            std::fprintf(stderr, "hydragen serve expert-usage: save skipped %s (%s)\n",
                         E.expert_usage_path.c_str(), uerr.c_str());
        }
    }
}

void pump_async_warmup_slice(Engine& E) {
    if (!E.async_warmup_on || E.mc.warmup_complete() || E.mc.expert_slots_live() <= 0) {
        if (E.async_warmup_on && E.mc.warmup_complete() && !E.async_warmup_logged_done) {
            std::fprintf(stderr, "hydragen serve warmup: complete filled_slots=%lld resident=%lld/%lld elapsed_ms=%.1f\n",
                         (long long) E.mc.warmup_filled_slots(),
                         (long long) E.mc.experts().resident(),
                         (long long) E.mc.expert_slots_live(),
                         E.mc.warmup_ms());
            E.async_warmup_logged_done = true;
        }
        return;
    }
    std::string derr;
    if (!E.hook.drain_residency_async(derr)) {
        std::fprintf(stderr, "hydragen serve warmup: async drain failed (%s)\n", derr.c_str());
        E.async_warmup_on = false;
        return;
    }
    std::vector<std::pair<int32_t, int32_t>> seated;
    std::string werr;
    if (!E.mc.warmup_expert_tier_slice(E.async_warmup_slice, &seated, werr)) {
        std::fprintf(stderr, "hydragen serve warmup: slice failed (%s)\n", werr.c_str());
        E.async_warmup_on = false;
        return;
    }
    if (!seated.empty()) {
        E.hook.refresh_residency();
        pp_refresh_b(E);
        E.live_census_dirty = true;
    }
    if (E.mc.warmup_complete() && !E.async_warmup_logged_done) {
        std::fprintf(stderr, "hydragen serve warmup: complete filled_slots=%lld resident=%lld/%lld elapsed_ms=%.1f\n",
                     (long long) E.mc.warmup_filled_slots(),
                     (long long) E.mc.experts().resident(),
                     (long long) E.mc.expert_slots_live(),
                     E.mc.warmup_ms());
        E.async_warmup_logged_done = true;
    }
}

void emit_runtime_census(Engine& E) {
    int64_t convs = 0, ram_bytes = 0;
    ckpt_live_stats(E, convs, ram_bytes);
    emit_runtime_census(E, (int64_t) E.ckpt.size(), E.ck_pages, convs, ram_bytes);
    E.last_live_census_ms = now_ms();
    E.live_census_dirty = false;
    ++E.live_census_emits;
    maybe_save_expert_usage(E, false);
}

void maybe_emit_live_census(Engine& E, double min_interval_ms, bool force_first) {
    const double base = live_census_interval_ms();
    if (base <= 0.0) return;
    if (force_first || live_census_due(E, min_interval_ms)) emit_runtime_census(E);
}

// §334-B3: a natural stop has to name the id that caused it.  Every canary failure in the §334-B2 sweep was a
// finish=stop reply truncated inside the canary token with the engine itself ending the turn, and the log carried
// no id - so "the model decided to stop" and "a corrupted state produced an EOS-looking logit" were
// indistinguishable from the outside.  One line per natural stop, on stderr like the other engine diagnostics.
void log_eos_stop(const Slot& r, int32_t tok, int64_t fed) {
    std::fprintf(stderr, "eos stop: slot=%d tok=%d fed=%lld produced=%lld pos=%lld prompt=%lld adopted=%lld\n",
                 r.id, (int) tok, (long long) fed, (long long) r.produced, (long long) r.pos,
                 (long long) r.prompt_tokens, (long long) r.adopted_cells);
    std::fflush(stderr);
}

// §334-B3 parity instruments, all default OFF (rule #4402: unset, the shipped path is byte-identical).
//
// HG_TEMP0=1 forces the argmax path on every slot.  The adoption parity test has to compare the same
// prompt's token stream with adoption off and on; the bench asks for temperature 0.2, where any divergence can
// always be a sampling draw.  sample_row with temperature <= 0 is a pure argmax over the vocab, so with this
// set a difference between the cold arm and the adopted arm is a state difference and nothing else.
bool force_temp0() {
    static const bool on = hg_env("HG_TEMP0") != nullptr;
    return on;
}
// HG_PREFIX_NO_WINDOW_SAVE=1 keeps the seal (the radix index still owns those pages) but files no
// state checkpoint from the prompt-window path, so the only boundaries available to adopt are the bulk-prefill
// ones.  The ruling's evidence separates those two sources (16,704 clean, 17,344+ truncated); this knob is how
// an arm isolates one of them instead of taking whichever is deepest.
bool no_window_save() {
    static const bool on = hg_env("HG_PREFIX_NO_WINDOW_SAVE") != nullptr;
    return on;
}
// HG_LOGIT_TOPK=<k> prints the k largest logits of the row that produced each reply's FIRST answer
// token.  Token equality says the argmax agreed; this says how far it agreed, which is what separates a
// batch-order rounding difference from a corrupted state that moved the distribution.
void log_logit_topk(const Slot& r, const float* logits, int64_t n_vocab, int32_t chosen) {
    static const int64_t k = env_i64("HG_LOGIT_TOPK", 0);
    if (k <= 0 || !logits) return;
    std::vector<std::pair<float, int>> top;
    top.reserve((size_t) k);
    // A min-heap on the logit: the front is the SMALLEST of the kept set, so a larger logit evicts it and the
    // vector ends up holding the k largest.
    auto smaller = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
        return a.first > b.first;
    };
    for (int64_t v = 0; v < n_vocab; ++v) {
        const float lg = logits[v];
        if ((int64_t) top.size() < k) {
            top.emplace_back(lg, (int) v);
            std::push_heap(top.begin(), top.end(), smaller);
        } else if (lg > top.front().first) {
            std::pop_heap(top.begin(), top.end(), smaller);
            top.back() = {lg, (int) v};
            std::push_heap(top.begin(), top.end(), smaller);
        }
    }
    std::sort(top.begin(), top.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
        return a.first > b.first;
    });
    std::fprintf(stderr, "logitdump: slot=%d pos=%lld prompt=%lld adopted=%lld chosen=%d top:", r.id,
                 (long long) r.pos, (long long) r.prompt_tokens, (long long) r.adopted_cells, (int) chosen);
    for (const auto& t : top) std::fprintf(stderr, " %d=%.5f", t.second, (double) t.first);
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
}

// §346 M4-4A: the same instrument from the GPU Top-64 - the pairs are already the top-64 in the exact order
// the CPU scan would print (descending value, ties by smaller id), so the dump prints the first min(k,
// k_avail) with zero full-row work.
void log_logit_topk(const Slot& r, const float* top_val, const int32_t* top_id, int k_avail, int32_t chosen) {
    static const int64_t k = env_i64("HG_LOGIT_TOPK", 0);
    if (k <= 0 || !top_val) return;
    const int64_t kk = std::min<int64_t>(k, k_avail);
    std::fprintf(stderr, "logitdump: slot=%d pos=%lld prompt=%lld adopted=%lld chosen=%d top:", r.id,
                 (long long) r.pos, (long long) r.prompt_tokens, (long long) r.adopted_cells, (int) chosen);
    for (int64_t j = 0; j < kk; ++j) std::fprintf(stderr, " %d=%.5f", (int) top_id[j], (double) top_val[j]);
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
}

// §336-C2 (3): the drain barrier.  The residency epoch pass can leave a batch of expert copies in flight on its
// own stream; anything in the serve loop that moves the tier slots that batch is writing - the headroom guard, a
// tier grow-back, the bulk pass's tier release, teardown - has to let it land first.  A no-op (no wait, no CUDA
// call) when nothing is in flight, which is every arm that ran its epochs synchronously.
void ck_drain_res(Engine& E, const char* site) {
    std::string gerr;
    if (!E.hook.drain_residency_async(gerr))
        std::fprintf(stderr, "v2 residency drain (§336-C2, %s): %s\n", site, gerr.c_str());
}

// §472 fix 3: the StateIOService restore pre-checks.  A 12 GB card must not take a VRAM-only restore of a
// boundary larger than HG_BASINKV_SPILL_AFTER (the hybrid BasinKV restore that owns that case is M9-B), and
// the restore must be fundable from the parked pool while leaving >= 512 MiB of driver headroom.  Either way
// the caller falls back to a re-prefill instead of hunting for a free card with the pool pinned.
static bool v2_card_12gib() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
    return v2_total_is_12gib(total_b);
}

[[maybe_unused]] static bool v2_sio_restore_fundable(Engine& E, const StateIOService::Restore& rs) {
    const int64_t need = rs.logical_pages * E.n_qsa * E.geo.page_bytes;
    const auto ps = E.pool.stats();
    size_t dfree = 0, dtotal = 0;
    if (cudaMemGetInfo(&dfree, &dtotal) != cudaSuccess) return false;
    return v2_sio_restore_fundable_bytes(need, ps.free_chunks * ps.chunk_bytes, (int64_t)(dfree >> 20));
}

// ------------------------------------------------------------------ v0.3.5 Lane 2 (V2-5): the M-RoPE advance, armed
// The bulk pass LEAVES the rotary advance of the images a chunk completes on the stream context
// (bulk_prefill.cpp:2297-2300: max(t, max(h, w)) - t*h*w per completed image, the mtmd law, <= 0), and the window
// path READS that value back off the same context (composition.hpp:674-682: every staged position is
// `cell + mrope_delta`).  The two lanes that zero it - bind_stream, which hands a fresh slot a 0
// (composition.cpp:994/:1186), and load_state, which zeroes the stream it re-seeded (composition.cpp:4809) -
// therefore have to be followed by a re-arm, or the cells behind a picture continue at their cell index instead
// of at the mtmd position the picture's grid left.  The serve lane is the authority for what the delta IS at a
// cell: it owns the validated prompt (vision_recs / vision_pos), so the subtotal below recomputes the advance of
// every image the prompt has ALREADY completed at that cell and arms it - a value the bulk pass re-reads at each
// chunk start, so a chunked prompt, a re-armed prompt and a prefix-adopted prompt all start every chunk at the
// same position the prompt says.  A chunk that starts at cell 0 has no completed image to count, so a vision
// prompt always begins its first chunk at delta 0 - the law bulk_prefill.cpp:2041 refuses any other posture for.
// A pure-text slot has no records: the subtotal is 0, arm_vision_mrope returns at its first line, and a
// GEN / BGEN / BCO request never touches these calls - the shipped path.

static int64_t vision_mrope_subtotal(const Slot& r, int64_t pos) {
    int64_t d = 0;
    for (size_t k = 0; k < r.vision_recs.size(); ++k) {
        const VisionRecord& im = r.vision_recs[k];
        if (im.n_tokens <= 0) continue;
        // Complete means its last patch sits at cell vision_pos[k] + n_tokens - 1, strictly behind this cell.
        // The mtmd law with this lane's grid reading (t, h, w) = (1, ny, nx): see build_chunk_vision below and
        // program/generate.cpp:18003 (p += max(nx, ny) after an image's pad run), the same advance in both.
        if (r.vision_pos[k] + im.n_tokens <= pos)
            d += std::max<int64_t>(1, std::max(im.nx, im.ny)) - im.n_tokens;   // <= 0: the mtmd sign, always
    }
    return d;
}

// Hand the drafter the value the hook now holds.  The drafter stages its own h_pos rows with its OWN copy
// (mtp_adapter.cpp:1661, :2117, :2183: rotary = cell + mrope_delta), and bind_stream, invalidate_stream,
// invalidate_all and begin_turn each zero it (mtp_adapter.cpp:1667/:1684/:1697/:1734/:1758); the hook, which the
// bulk pass writes as it goes, is the authority.  An unbound drafter stream is a deliberate no-op there.
static void sync_drafter_mrope(Engine& E, Slot& r) {
    if (r.vision_recs.empty() || !E.draft_on || !E.drafter) return;
    E.drafter->set_stream_mrope_delta(r.id, E.hook.stream_mrope_delta(r.id));
}

// ... for every live vision slot, after an event that reset the drafter's whole ring epoch.
static void sync_drafter_mrope_all(Engine& E) {
    if (!E.draft_on || !E.drafter) return;
    for (auto& r : E.slots)
        if (r.active && !r.vision_recs.empty())
            E.drafter->set_stream_mrope_delta(r.id, E.hook.stream_mrope_delta(r.id));
}

// Re-arm this stream's shift to the prompt's value at r.pos (idempotent: it equals what the bulk pass already
// accumulated whenever nothing reset it), then sync the drafter.  Called before every bulk chunk and after every
// state load the serve lane performs.
static void arm_vision_mrope(Engine& E, Slot& r) {
    if (r.vision_recs.empty()) return;   // pure text: no hook write, no drafter write, the shipped line
    E.hook.set_stream_mrope_delta(r.id, vision_mrope_subtotal(r, r.pos));
    sync_drafter_mrope(E, r);
}

// The read half: how much of this prompt is already here, and does a saved state sit at that boundary?
// §352 M2-A: the off-lane adoption path.  The VRAM radix found nothing adoptable - the conversation's pages
// were evicted and/or its checkpoint spilled - but the StateIOService's host RAM tier (or --park disk tier)
// still holds the boundary.  Restore its pages into fresh VRAM slots, register every one through
// PrefixRadixIndex::seal_page (the inline dedup law, unchanged: a page whose content is already mapped
// rebinds to the shared slot and the duplicate goes straight back), then load the boundary's state block.
// The slot ends with exactly the fields the VRAM adoption path would have set; there is no E.ckpt entry, so
// nothing is entered in the chain - the manifest lives in the service and the pages live in the radix.
static bool state_io_adopt_resolved(Engine& E, Slot& r, const StateIOService::Restore& rs, uint64_t root_seed) {
    const int64_t Q = E.n_qsa, P = E.geo.page_tokens;
    if (Q <= 0 || P <= 0 || rs.logical_pages <= 0) {
        if (prefix_trace())
            std::fprintf(stderr, "prefix sio-refuse geometry: slot %lld prompt %lld n_qsa %lld page_tokens "
                         "%lld logical_pages %lld\n",
                         (long long) r.id, (long long) r.prompt_tokens, (long long) Q, (long long) P,
                         (long long) rs.logical_pages);
        return false;
    }
    const int64_t cap = (r.prompt_tokens - 1) / P;   // never adopt the whole prompt (the answer-token law)
    if (rs.logical_pages > cap) {                    // a manifest deeper than the cap is not this boundary
        if (prefix_trace())
            std::fprintf(stderr, "prefix sio-refuse cap: slot %lld prompt %lld logical_pages %lld cap %lld "
                         "pos_next %lld\n",
                         (long long) r.id, (long long) r.prompt_tokens, (long long) rs.logical_pages,
                         (long long) cap, (long long) rs.pos_next);
        return false;
    }
    if (rs.pos_next != rs.logical_pages * P) {
        if (prefix_trace())
            std::fprintf(stderr, "prefix sio-refuse pos_next: slot %lld prompt %lld pos_next %lld "
                         "logical_pages %lld page_tokens %lld\n",
                         (long long) r.id, (long long) r.prompt_tokens, (long long) rs.pos_next,
                         (long long) rs.logical_pages, (long long) P);
        return false;
    }
    // §472 fix 3: pre-checks before minting a single VRAM page.  On a 12 GB card a boundary larger than
    // HG_BASINKV_SPILL_AFTER belongs to the hybrid BasinKV restore (M9-B), not a VRAM-only restore; and a
    // restore the parked pool cannot fund while leaving >= 512 MiB of driver headroom would pin the card at
    // the floor and re-create the livelock it exists to kill.  Both fall through to a re-prefill.
    //
    // M9-B B3 (HG_M9B_BASIN_HYBRID_RESTORE) builds the case that refusal names.  On a 12 GB card a boundary
    // deeper than HG_BASINKV_SPILL_AFTER lands SPLIT across the two tiers: its OLDEST pages come straight out
    // of the StateIO tier into BasinKV host slots (no VRAM slot, no CUDA transfer at all), and only the newest
    // HG_BASINKV_HOT_TOKENS worth of pages are minted as fresh VRAM slots.  The fundability law is then priced
    // on the VRAM slice alone, which is what keeps the >= 512 MiB driver-headroom rule satisfiable instead of
    // making the whole restore impossible.  With the lever off, n_host stays 0 and both guards below are the
    // shipped lines.
    const bool hy_restore = E.basin_on && E.basin.on() && hg_m9b_basin_hybrid_restore();
    const bool too_deep = v2_card_12gib() && E.basin_spill_after > 0
                          && rs.logical_pages * P > E.basin_spill_after;
    if (too_deep && !hy_restore) {
        if (prefix_trace())
            std::fprintf(stderr, "prefix sio-refuse too_deep: slot %lld prompt %lld logical_pages %lld "
                         "spill_after %lld hybrid_off 1\n",
                         (long long) r.id, (long long) r.prompt_tokens, (long long) rs.logical_pages,
                         (long long) E.basin_spill_after);
        return false;
    }
    int64_t n_host = 0;
    // §472 fix 5: trigger the hybrid split on BasinKV's OWN band law, not on the card-size test.
    // `too_deep` is gated by v2_card_12gib() -> v2_total_is_12gib() (bulk_prefill.cpp:380), whose window
    // opens at 12 GiB = 12,288 MiB.  ms01's RTX 3080 Ti reports a cudaMemGetInfo total of 12,155 MiB (the
    // eng log's "free 1190 MiB of 12155 MiB"), 133 MiB BELOW that window, so v2_card_12gib() is FALSE on
    // the very card the hybrid tier was built for: n_host stayed 0, fix 4's pricing never ran, and the
    // shipped `pool_free >= need` pre-check refused silently.  The band that actually decides the split is
    // basin_spill's (hydragen_serve.cpp:879): a stream deeper than HG_BASINKV_SPILL_AFTER has its oldest
    // sealed pages in the host arena, so with B3 armed that is the restore's shape too, whatever the card
    // calls itself.  `too_deep` keeps its shipped meaning for the lever-off refusal above, so a toggle-OFF
    // boot takes exactly the pre-fix lines.
    if (hy_restore && E.basin_spill_after > 0 && rs.logical_pages * P > E.basin_spill_after) {
        const int64_t hot = std::min<int64_t>(rs.logical_pages,
                                              std::max<int64_t>(1, E.basin_hot_tokens / P));
        n_host = rs.logical_pages - hot;
        if (n_host < 0) n_host = 0;
    }
    const int64_t n_vram = rs.logical_pages - n_host;
    // Unified M9-B fix 4 fundability law for BOTH n_host == 0 AND n_host > 0:
    //  * `kv_cached` is what the KV pool already holds mapped at refcount 0 - free to the restore.
    //  * `probe` asks the pool's own budget + floor gate, retrying once after idle-KV reclaim.
    //  * Reclaim unpinned idle KV and parked free chunks before shrinking ExpertCache, keeping the
    //    >= 512 MiB driver-headroom floor untouchable.
    const int64_t need = n_vram * Q * E.geo.page_bytes;
    auto ps = E.pool.stats();
    int64_t pool_free = ps.free_chunks * ps.chunk_bytes;
    int64_t kv_cached = E.kv.slots_free_cached() * E.geo.page_bytes;
    int64_t pool_need = std::max<int64_t>(0, need - kv_cached);
    int64_t need_chunks =
        ps.chunk_bytes > 0 ? (pool_need + ps.chunk_bytes - 1) / ps.chunk_bytes : 0;
    if (!E.pool.probe(need_chunks, Consumer::Kv)) {
        reclaim_idle_slot_kv_for_vram(E, pool_need);
        ps = E.pool.stats();
        pool_free = ps.free_chunks * ps.chunk_bytes;
        kv_cached = E.kv.slots_free_cached() * E.geo.page_bytes;
        pool_need = std::max<int64_t>(0, need - kv_cached);
        need_chunks =
            ps.chunk_bytes > 0 ? (pool_need + ps.chunk_bytes - 1) / ps.chunk_bytes : 0;
        if (!E.pool.probe(need_chunks, Consumer::Kv)) {
            if (prefix_trace())
                std::fprintf(stderr, "prefix sio-refuse pool-probe: slot %lld need %lld kv_cached %lld "
                             "pool_need %lld need_chunks %lld free_chunks %lld chunk_bytes %lld n_host %lld\n",
                             (long long) r.id, (long long) need, (long long) kv_cached,
                             (long long) pool_need, (long long) need_chunks, (long long) ps.free_chunks,
                             (long long) ps.chunk_bytes, (long long) n_host);
            return false;
        }
    }
    const int64_t deficit_bytes = std::max<int64_t>(0, pool_need - pool_free);
    const int64_t target_free = (512ll << 20) + deficit_bytes;
    size_t dfree = 0, dtotal = 0;
    if (cudaMemGetInfo(&dfree, &dtotal) != cudaSuccess) return false;
    if ((int64_t) dfree < target_free) {
        reclaim_idle_slot_kv_for_vram(E, target_free - (int64_t) dfree);
        if (cudaMemGetInfo(&dfree, &dtotal) != cudaSuccess) return false;
    }
    bool reclaimed = false;
    if ((int64_t) dfree < target_free && vram_guard()) {
        auto& xc = E.mc.experts();
        const int64_t floor_b = E.admit_min_tier_mib > 0 ? ((int64_t) E.admit_min_tier_mib << 20) : 0;
        const int64_t shrinkable =
            (xc.valid() && xc.segmented() && xc.mapped_bytes() > floor_b)
            ? (xc.mapped_bytes() - floor_b) : 0;
        if ((int64_t) dfree + shrinkable >= target_free) {
            ck_drain_res(E, "sio-restore");
            std::string gerr;
            if (serve_ensure_vram_headroom(E, target_free, gerr)) {
                pp_refresh_b(E);
                reclaimed = true;
                if (cudaMemGetInfo(&dfree, &dtotal) != cudaSuccess) return false;
            } else if (prefix_trace()) {
                std::fprintf(stderr, "prefix sio-headroom-short: slot %lld target %lld shrinkable %lld "
                             "err %s\n", (long long) r.id, (long long) target_free,
                             (long long) shrinkable, gerr.c_str());
            }
        } else if (prefix_trace()) {
            std::fprintf(stderr, "prefix sio-tier-floor: slot %lld dfree_mib %lld shrinkable %lld "
                         "target_free %lld floor_mib %lld\n", (long long) r.id, (long long) (dfree >> 20),
                         (long long) shrinkable, (long long) target_free,
                         (long long) E.admit_min_tier_mib);
        }
    }
    if ((int64_t) (dfree >> 20) <
        ((deficit_bytes + (1ll << 20) - 1) >> 20) + 512) {
        if (prefix_trace())
            std::fprintf(stderr, "prefix sio-refuse sio-fund: slot %lld need %lld kv_cached %lld "
                         "pool_free %lld pool_need %lld deficit_bytes %lld dfree_mib %lld target_free "
                         "%lld reclaimed %d n_host %lld\n",
                         (long long) r.id, (long long) need, (long long) kv_cached,
                         (long long) pool_free, (long long) pool_need, (long long) deficit_bytes,
                         (long long) (dfree >> 20), (long long) target_free, (int) reclaimed,
                         (long long) n_host);
        return false;
    }
    std::vector<PageId> fresh;
    if (!E.state_io.restore_pages(E.kv, rs, E.ex.stream(), fresh, n_host)) {
        if (prefix_trace())
            std::fprintf(stderr, "prefix sio-refuse restore_pages: slot %lld logical_pages %lld n_host %lld "
                         "n_vram %lld\n", (long long) r.id, (long long) rs.logical_pages,
                         (long long) n_host, (long long) n_vram);
        // §472 fix 3: a refused/partial restore must not leave the card pinned at the floor - the same
        // refcount-0-only chain the bulk pass uses before its fallback re-prefill.
        E.radix.prune(E.kv);
        E.kv.evict_cached(E.kv.slots_free_cached());
        { const auto ps = E.pool.stats(); E.pool.release_free(ps.free_chunks * ps.chunk_bytes); }
        return false;
    }
    if ((int64_t) fresh.size() != n_vram * Q) {
        for (PageId pg : fresh) E.kv.release_page(pg);
        E.radix.prune(E.kv);
        E.kv.evict_cached(E.kv.slots_free_cached());
        { const auto ps = E.pool.stats(); E.pool.release_free(ps.free_chunks * ps.chunk_bytes); }
        return false;
    }
    // The interleaved page/key arrays cover EVERY logical page, host-backed ones included: the page table the
    // slot installs must be complete, and a host-backed position carries kNoPage plus its chain key exactly the
    // way a spilled slot's sealed list does (end_slot skips the kNoPage positions and releases the host slots
    // through the arena instead).  With n_host == 0 this is the shipped size.
    std::vector<PageId> pages((size_t) (rs.logical_pages * Q), kNoPage);
    std::vector<uint64_t> keys(pages.size(), 0);
    uint64_t parent = root_seed;
    int64_t sealed_n = 0;
    int64_t fresh_n = 0;                      // fresh[] entries seal_page has taken charge of
    auto reclaim_card = [&]() {
        E.radix.prune(E.kv);
        E.kv.evict_cached(E.kv.slots_free_cached());
        { const auto ps = E.pool.stats(); E.pool.release_free(ps.free_chunks * ps.chunk_bytes); }
    };
    auto unwind = [&](int64_t upto_n) {
        for (int64_t idx = 0; idx < upto_n; ++idx)
            if (pages[(size_t) idx] != kNoPage)
                E.radix.release(E.kv, (int) (idx % Q), keys[(size_t) idx], pages[(size_t) idx]);
    };
    // B4 audit: a restore that fails halfway used to hand back only the pages it had already sealed.  The fresh
    // slots restore_pages minted but never passed to seal_page belonged to nobody, so they left the pool's
    // ledger with a holder that no path would ever release (the census's `leaks` would carry them to exit).
    auto give_back_fresh = [&]() {
        for (size_t z = (size_t) fresh_n; z < fresh.size(); ++z)
            if (fresh[z] != kNoPage) E.kv.release_page(fresh[z]);
        fresh.clear();
    };
    // M9-B B3: the host half.  Each oldest page is fetched from the StateIO tier and copied straight into a
    // BasinKV host slot on THIS thread - no VRAM slot, no CUDA transfer, and the StateIO worker never touches
    // the arena (the thread-safety law).  Under HG_M9B_BASIN_DEDUP a page whose chain key is already resident
    // is re-pinned instead of re-copied (zero bytes moved); otherwise the slot is allocated unkeyed, filled
    // layer by layer, and published only once every layer landed, so a half-filled slot is never visible under
    // its key.  populate_layer_page arms ever_spilled(), which is what makes the hook build the HOST=true
    // decode instantiation on a boot that never copied a single page out of VRAM (§385 graph-posture catch).
    std::vector<int32_t> hy_basin((size_t) rs.logical_pages, -1);
    std::vector<long long> hy_taken;
    std::vector<uint8_t> hy_tmp;
    auto give_back_host = [&]() {
        for (long long h : hy_taken) E.basin.release(h);
        hy_taken.clear();
    };
    for (int64_t i = 0; i < n_host; ++i) {
        const uint64_t lkey = rs.page_keys[(size_t) (i * Q)];   // lookup_prefix verified this chain
        long long h = -1; uint64_t g = 0; bool need_copy = true;
        if (hg_m9b_basin_dedup() && E.basin.lookup_and_pin(lkey, h, g)) need_copy = false;
        else {
            bool hit = false;
            if (hg_m9b_basin_dedup()) {
                if (!E.basin.find_or_alloc(lkey, h, g, hit)) {
                    give_back_host(); give_back_fresh(); reclaim_card(); return false;
                }
                if (hit) need_copy = false;
            } else {
                h = E.basin.alloc();
                if (h < 0) { give_back_host(); give_back_fresh(); reclaim_card(); return false; }
            }
            if (need_copy) {
                hy_tmp.resize((size_t) E.state_io.packed_bytes());
                bool ok = !hy_tmp.empty();
                for (int64_t q = 0; q < Q && ok; ++q) {
                    bool fd = false;
                    ok = E.state_io.fetch_packed_page(rs.page_keys[(size_t) (i * Q + q)], (int32_t) q,
                                                      hy_tmp.data(), fd)
                      && E.basin.populate_layer_page(h, (int) q, hy_tmp.data());
                }
                if (ok && hg_m9b_basin_dedup()) ok = E.basin.publish_key(lkey, h, g);
                if (!ok) {
                    E.basin.release(h);          // unkeyed or unfilled: it never became anyone's page
                    give_back_host(); give_back_fresh(); reclaim_card(); return false;
                }
            }
        }
        hy_basin[(size_t) i] = (int32_t) h;
        hy_taken.push_back(h);
    }
    for (int64_t i = 0; i < rs.logical_pages; ++i) {
        // v0.3.5 Lane 2 (V2-6): the same key view the lookup above matched, so the chain re-sealed here reproduces
        // the keys the manifest names (Slot::key_toks; real tokens on a pure-text restore).
        const int32_t* toks = r.key_toks() + (size_t) i * (size_t) P;
        const uint64_t key = PrefixRadixIndex::seal_key(parent, toks, P);
        for (int64_t q = 0; q < Q; ++q) {
            const size_t idx = (size_t) (i * Q + q);
            keys[idx] = key;
            if (i < n_host) { ++sealed_n; continue; }   // host-resident: the arena holds these bytes
            bool deduped = false;
            const PageId owner = E.radix.seal_page(E.kv, (int) q, parent, toks,
                                                   fresh[(size_t) fresh_n], deduped);
            ++fresh_n;
            if (owner == kNoPage) {
                unwind(sealed_n); give_back_fresh(); give_back_host(); reclaim_card(); return false;
            }
            pages[idx] = owner;
            ++sealed_n;
        }
        parent = key;
    }
    if (!E.hook.load_state(r.id, rs.state_block.data(), rs.pos_next, E.ex.stream())) {
        unwind(sealed_n);
        give_back_fresh();
        give_back_host();
        reclaim_card();
        return false;
    }
    r.sealed = std::move(pages);
    for (int64_t i = 0; i < rs.logical_pages; ++i) r.keys.push_back(keys[(size_t) i * (size_t) Q]);
    r.held_new = r.sealed;            // end_slot releases every holder this request took, restored ones included
    if (n_host > 0) {
        // §385 GRAPH-POSTURE CATCH: the host-backed positions must be in the slot's basin table, and
        // r.basin_spilled must count them, BEFORE the caller's push_tables runs - that count is what selects
        // update_pages_basin (the `-(h + 2)` / `-((h * gpp + g) + 2)` encoding) instead of the VRAM form.
        r.basin_host = std::move(hy_basin);
        r.basin_spilled = n_host;
        E.basin.note_stream_spilled();
    }
    r.pos = rs.pos_next;
    r.adopted_cells = r.pos;
    // v0.3.5 Lane 2 (V2-5): load_state zeroed the stream's rotary shift (composition.cpp:4809).  A restored
    // boundary that sits behind a picture must re-arm it before anything stages the cells behind it.  A restored
    // boundary of a text prompt has no records and keeps the shipped line.
    arm_vision_mrope(E, r);
    if (prefix_fix()) r.adopted_key = 0;   // no VRAM ckpt entry backs this boundary; the LRU has nothing to price
    r.ckpt_keep = 0;
    ++E.prefix_hits;
    E.prefix_cells += r.pos;
    if (prefix_trace())
        std::fprintf(stderr, "prefix state_io hit: slot %lld prompt %lld adopted_pages %lld adopted_cells %lld "
                     "from_host %lld from_disk %lld\n",
                     (long long) r.id, (long long) r.prompt_tokens, (long long) rs.logical_pages,
                     (long long) r.pos, (long long) rs.from_host_pages, (long long) rs.from_disk_pages);
    E.live_census_dirty = true;
    maybe_emit_live_census(E);
    return true;
}

[[maybe_unused]] bool state_io_adopt(Engine& E, Slot& r) {
    r.sio_adopt_attempted = true;   // sec 472 fix 3: one adopt attempt per request, before any lookup or page mint
    state_io_reap(E);                                   // sec 358 (c): pool work first, then the restore claims
    StateIOService::Restore rs;
    const uint64_t root_seed = slot_prefix_seed(E, r);
    // v0.3.5 Lane 2 (V2-6): the lookup runs on the KEY view (Slot::key_vec) - the same vector on a pure-text slot,
    // the digest cells over a picture run on a vision slot.
    const int64_t sio_upto = (E.geo.page_tokens > 0 && r.prompt_tokens > 1)
        ? ((r.prompt_tokens - 1) / E.geo.page_tokens) * E.geo.page_tokens : 0;
    if (sio_upto <= 0) return false;
    if (!E.state_io.lookup_prefix(r.key_vec(), sio_upto, rs, root_seed)) {
        if (prefix_trace())
            std::fprintf(stderr, "prefix sio-refuse lookup: slot %lld prompt %lld disk %d\n",
                         (long long) r.id, (long long) r.prompt_tokens, (int) E.state_io.disk_on());
        return false;
    }
    return state_io_adopt_resolved(E, r, rs, root_seed);
}

// M9-B B2 (HG_M9B_BASIN_CKPT): acquire a HYBRID boundary's page set for an adopting slot.  The entry record
// is the authority - the spilled pages left the radix when basin_spill released them, so lookup_prefix cannot
// hand them over.  Host-backed logical pages take an arena slot ref (generation-checked: a slot recycled for
// another key since the save is refused, never read); VRAM-backed ones take a pool claim that end_slot's
// `radix.release` balances exactly.  False = everything it took is already given back, so the caller can walk
// to a shallower boundary or re-prefill with nothing held.
bool ck_adopt_hybrid(Engine& E, const Engine::CkEntry& e, int64_t take,
                     std::vector<PageId>& sealed, std::vector<uint64_t>& keys,
                     std::vector<int32_t>& basin_host, int64_t& host_pages) {
    const int64_t Q = E.n_qsa;
    sealed.assign((size_t) (take * Q), kNoPage);
    keys.assign((size_t) (take * Q), 0);
    basin_host.assign((size_t) take, -1);
    host_pages = 0;
    auto unwind = [&]() {
        for (int64_t i = 0; i < take; ++i)
            if (basin_host[(size_t) i] >= 0) E.basin.release((long long) basin_host[(size_t) i]);
        for (size_t ix = 0; ix < sealed.size(); ++ix)
            if (sealed[ix] != kNoPage) E.kv.release_page(sealed[ix]);
        basin_host.assign((size_t) take, -1);
        sealed.assign((size_t) (take * Q), kNoPage);
    };
    if (take <= 0 || Q <= 0 || (int64_t) e.basin_slots.size() != take
            || (int64_t) e.logical_keys.size() != take) { unwind(); return false; }
    size_t cur = 0;                       // cursor into the entry's interleaved VRAM page list
    for (int64_t i = 0; i < take; ++i) {
        const Engine::CkEntry::BasinRef s = e.basin_slots[(size_t) i];
        for (int64_t q = 0; q < Q; ++q) keys[(size_t) (i * Q + q)] = e.logical_keys[(size_t) i];
        if (s.h >= 0) {
            if (!E.basin.add_ref((long long) s.h, s.gen)) { unwind(); return false; }
            basin_host[(size_t) i] = s.h;
            ++host_pages;
            continue;
        }
        if ((int64_t) (cur + (size_t) Q) > (int64_t) e.pages.size()) { unwind(); return false; }
        for (int64_t q = 0; q < Q; ++q) {
            const PageId pg = e.pages[cur + q];
            if (pg == kNoPage || e.keys[cur + q] != e.logical_keys[(size_t) i]) { unwind(); return false; }
            if (!E.kv.claim(pg)) { unwind(); return false; }   // end_slot's radix.release balances this claim
            sealed[(size_t) (i * Q + q)] = pg;
        }
        cur += (size_t) Q;
    }
    return true;
}

bool ck_adopt(Engine& E, Slot& r) {
    state_io_reap(E);                                   // §358 (c)
    CkWall ck_wall(E, E.ck_load_ms, E.ck_load_n);
    if (!E.o.prefix_cache || r.prompt_tokens < E.geo.page_tokens) return false;
    const int64_t Q = E.n_qsa;
    const bool hybrid = E.basin_on && basin_ckpt_on();  // M9-B B2: off = the shipped walk, byte for byte
    std::vector<PageId> pages;
    std::vector<uint64_t> keys;
    const uint64_t root_seed = slot_prefix_seed(E, r);
    // v0.3.5 Lane 2 (V2-6): the VRAM prefix walk runs on the KEY view (Slot::key_vec): real tokens on a pure-text
    // prompt, digest cells over a picture run.  A vision prompt therefore adopts the text pages in front of its
    // first picture - identical keys to what a pure-text run of the same text sealed, at identical mtmd positions -
    // and stops at the first page that holds image cells unless a picture with the SAME grid and the SAME embeddings
    // (or the same wrapper key) sealed that page.  Nothing past a digest mismatch is ever adopted.
    const int64_t cells = E.radix.lookup_prefix(E.kv, r.key_vec(), r.prompt_tokens, pages, keys, root_seed);
    // M9-B fix 3: a hybrid boundary's page 0 can live in the BasinKV host arena, where the VRAM radix has
    // nothing to match - cells == 0 is exactly the shape B2's chain walk exists for.  With HG_STATE_IO off and
    // HG_M9B_BASIN_CKPT on, the walk below is the only path that can find the record, so this early exit must
    // not close it.  With B2 off (the shipped posture) `hybrid` is false and the line is unchanged.
    if (cells <= 0 && !E.state_io_on && !hybrid) return false;   // §352: the off-lane tier gets its chance below
    // The pages run to the deepest boundary the conversation that grew this prefix reached; a saved state exists
    // only at the boundaries this engine actually saved.  Walk back from the page hit to the deepest one with a
    // state and adopt exactly that far - the cells between that boundary and the page hit are re-read.
    int64_t take = 0;
    uint64_t use_key = 0;
    // Never adopt the whole prompt.  The answer token is the logits of the window that feeds the LAST prompt
    // cell, so a slot that adopted every cell would have nothing to feed and would answer nothing: cap the
    // adoption one page short of that, and the final page is re-read.
    const int64_t cap = (r.prompt_tokens - 1) / E.geo.page_tokens;
    int64_t walked = 0, present = 0, pos_mismatch = 0;
    for (int64_t k = std::min(cells / E.geo.page_tokens, cap); k >= 1; --k) {
        const uint64_t key = keys[(size_t) (k - 1) * (size_t) Q];
        ++walked;
        auto it = E.ckpt.find(key);
        if (it == E.ckpt.end() || !it->second.block) continue;
        ++present;
        if (it->second.pos_next != k * E.geo.page_tokens) { ++pos_mismatch; continue; }
        take = k;
        use_key = key;
        break;
    }
    auto give_back = [&](size_t from) {
        for (size_t i = from; i < pages.size(); ++i)
            E.radix.release(E.kv, (int) (i % (size_t) Q), keys[i], pages[i]);
    };
    // M9-B B2 walk catch: basin_spill released the spilled pages THROUGH the radix, so lookup_prefix stops at
    // the spill boundary - often at cells == 0 - and the walk above never reaches a hybrid entry however deep
    // it sits.  Under HG_M9B_BASIN_CKPT, recompute the prompt's own page-chain keys (the same seal_key the
    // seal path filed them with) and take the deepest boundary the cache actually holds, VRAM-only or hybrid.
    // With the lever off this block never runs.
    if (hybrid && cap >= 1) {
        const int64_t P = E.geo.page_tokens;
        std::vector<uint64_t> chain((size_t) cap, 0);
        uint64_t parent = root_seed;
        for (int64_t k = 1; k <= cap; ++k) {
            // v0.3.5 Lane 2 (V2-6): the same key view the radix walk above used (real tokens on a pure-text prompt).
            parent = PrefixRadixIndex::seal_key(parent, r.key_toks() + (size_t) (k - 1) * (size_t) P, P);
            chain[(size_t) k - 1] = parent;
        }
        for (int64_t k = cap; k >= 1; --k) {
            const uint64_t key = chain[(size_t) k - 1];
            auto it = E.ckpt.find(key);
            if (it == E.ckpt.end() || !it->second.block) continue;
            if (it->second.pos_next != k * P) continue;
            if (k > take) { take = k; use_key = key; }   // deeper than the radix hit: the record is the map
            break;
        }
    }
    // Deep StateIO lookup can beat a shallow shared-VRAM prefix (or fill take == 0).
    // If StateIO holds a deeper valid checkpoint (>= 256 tokens deeper when take > 0), adopt it and release
    // the shallow VRAM claims; otherwise fall through seamlessly to the shallow VRAM boundary (or miss).
    {
        const int64_t vram_matched_tok = take * E.geo.page_tokens;
        const int64_t probe_delta_floor =
            std::min<int64_t>(512, std::max<int64_t>(256, E.state_io.config().park_min_tokens));
        if (E.state_io_on && !r.sio_adopt_attempted && cap > 0 &&
            (take == 0 || (r.prompt_tokens - vram_matched_tok) >= probe_delta_floor)) {
            r.sio_adopt_attempted = true;
            state_io_reap(E);
            StateIOService::Restore rs;
            if (E.state_io.lookup_prefix(r.key_vec(), cap * E.geo.page_tokens, rs, root_seed) &&
                rs.logical_pages > 0 && rs.logical_pages <= cap &&
                rs.pos_next == rs.logical_pages * E.geo.page_tokens &&
                (take == 0 || (rs.logical_pages - take) * E.geo.page_tokens >= 256)) {
                if (state_io_adopt_resolved(E, r, rs, root_seed)) {
                    give_back(0);
                    return true;
                }
            }
        }
    }
    if (take == 0) {
        // `radix_pages` high with `present 0` is the eviction story: the pages are still mapped and the walk
        // finds no state at any of them.  `present > 0` with `pos_mismatch` is a keying story.
        if (prefix_trace())
            std::fprintf(stderr, "prefix miss: slot %lld prompt %lld radix_pages %lld walk_cap %lld walked %lld "
                         "present %lld pos_mismatch %lld entries %lld pinned_pages %lld\n",
                         (long long) r.id, (long long) r.prompt_tokens,
                         (long long) (cells / E.geo.page_tokens), (long long) cap, (long long) walked,
                         (long long) present, (long long) pos_mismatch,
                         (long long) E.ckpt.size(), (long long) E.ck_pages);
        give_back(0);
        return false;
    }
    if (prefix_trace())
        std::fprintf(stderr, "prefix hit: slot %lld prompt %lld radix_pages %lld adopted_pages %lld adopted_cells "
                     "%lld entries %lld pinned_pages %lld\n",
                     (long long) r.id, (long long) r.prompt_tokens, (long long) (cells / E.geo.page_tokens),
                     (long long) take, (long long) (take * E.geo.page_tokens),
                     (long long) E.ckpt.size(), (long long) E.ck_pages);
    if (prefix_touch_on_adopt()) {
        // The shared prime is the most-adopted boundary in the process and, being saved first, the first entry
        // in the LRU: the shipped order evicts it while conversations nobody will ask again stay pinned.  Moving
        // the adopted key to the back makes the LRU mean what its name says.
        // HG_PREFIX_TOUCH_OWNER widens the touch to the whole owning conversation.  ck_trim evicts by
        // OWNER (ck_drop_owner), so a single-key touch leaves the rest of that group at the front and the first
        // trim that lands on the group takes the adopted boundary down with it: the 332b tc2t board printed
        // `evicts 1` and then four C4 Turn-1 requests walked 261 radix pages with `present 0` - the prime's pages
        // mapped, its state gone.  If the eviction unit is the owner, the LRU has to rank owners.
        const int64_t ow = E.ckpt.count(use_key) ? E.ckpt[use_key].owner : -1;
        const bool group = prefix_touch_owner() && ow >= 0;
        std::vector<uint64_t> moved;
        for (auto q = E.ckpt_lru.begin(); q != E.ckpt_lru.end();) {
            bool take_lru = *q == use_key;   // M6-Win: renamed from 'take' - it shadowed the adopt count (MSVC C4456)
            if (!take_lru && group) {
                auto it = E.ckpt.find(*q);
                take_lru = (it != E.ckpt.end() && it->second.owner == ow);
            }
            if (take_lru) { moved.push_back(*q); q = E.ckpt_lru.erase(q); } else { ++q; }
        }
        for (uint64_t k : moved) E.ckpt_lru.push_back(k);
    }
    // Adoption moves ownership to the adopting conversation, so a boundary shared by four conversations ends up
    // owned by whichever one asked last - and ck_drop_owner then takes the shared prime down with that one
    // conversation.  Leaving the original owner holds the shared boundary until it is genuinely the LRU front.
    if (!prefix_no_reown()) E.ckpt[use_key].owner = prefix_fix() ? r.req_id : r.id;   // this conversation owns this boundary
    const Engine::CkEntry& e = E.ckpt[use_key];
    ck_block_ready(E, E.ckpt[use_key]);   // §352: an async save may still be filling this block on the io stream
    // M9-B B2: a hybrid entry's page set comes from the record, not from lookup_prefix - the spilled pages
    // left the radix when basin_spill released them.  Acquire it BEFORE the state load so a page that cannot
    // be claimed unwinds with the stream's state untouched.
    std::vector<PageId> hy_sealed;
    std::vector<uint64_t> hy_keys;
    std::vector<int32_t> hy_basin;
    int64_t hy_host = 0;
    const bool hybrid_entry = hybrid && (e.logical_pages == take || (int64_t) pages.size() < take * Q);
    auto hy_give_back = [&]() {
        for (int64_t i = 0; i < take; ++i)
            if (i < (int64_t) hy_basin.size() && hy_basin[(size_t) i] >= 0) E.basin.release(hy_basin[(size_t) i]);
        for (PageId pg : hy_sealed) if (pg != kNoPage) E.kv.release_page(pg);
    };
    if (hybrid_entry) {
        if (e.logical_pages != take || e.pos_next != take * E.geo.page_tokens
                || !ck_adopt_hybrid(E, e, take, hy_sealed, hy_keys, hy_basin, hy_host)) {
            hy_give_back();
            give_back(0);
            return false;
        }
        // §385 GRAPH-POSTURE CATCH: host-resident pages are only reachable once CompositionHook has upgraded
        // this stream's decode attention to the HOST=true instantiation, and that upgrade is armed by
        // ever_spilled().  A hybrid entry sitting in an arena that never copied a page would have slot ids
        // that name nothing - refuse it in the safe direction rather than decode garbage.
        if (hy_host > 0 && !E.basin.ever_spilled()) {
            hy_give_back();
            give_back(0);
            return false;
        }
    }
    // §336-C1 (4): the H2D rides the stream this slot's next window will run on, so the state cannot be
    // overwritten by that window before the copies land, and the drain save_state needs is that stream's tail
    // rather than the whole device.
    if (!E.hook.load_state(r.id, e.block, take * E.geo.page_tokens, E.ex.stream())) {
        if (hybrid_entry) hy_give_back();
        give_back(0);                                   // the pages we claimed for nothing go back
        return false;
    }
    // §334-B3 field hunt, other half: hash the block this adoption just consumed.  Paired with the dump line the
    // same run filed when it saved that boundary, this says whether the checkpoint round trip is faithful; if the
    // two agree field for field, the adoption delta lives OUTSIDE the block (the QSA indexer state is deliberately
    // not serialized) and not in save/restore.
    ck_dump_block("load", "adopt", E, r.id, e.block, e.block_bytes, e.pos_next);
    if (hybrid_entry) {
        r.sealed = std::move(hy_sealed);
        for (int64_t i = 0; i < take; ++i) r.keys.push_back(hy_keys[(size_t) i * (size_t) Q]);
        r.basin_host = std::move(hy_basin);
        // §385 GRAPH-POSTURE CATCH: the adopted host pages must be counted BEFORE push_tables runs, or the
        // slot installs its table through the VRAM-only form and the host half decodes against slot -1.
        r.basin_spilled = hy_host;
        r.held_new = r.sealed;            // end_slot releases every holder this request took, adopted ones included
    } else {
        r.sealed.assign(pages.begin(), pages.begin() + (size_t) (take * Q));
        for (int64_t i = 0; i < take; ++i) r.keys.push_back(keys[(size_t) i * (size_t) Q]);
        r.held_new = r.sealed;            // end_slot releases every holder this request took, adopted ones included
    }
    r.pos = take * E.geo.page_tokens;
    r.adopted_cells = r.pos;
    // §336-A bug 1: with the fix ON the adopted ancestor is recorded as adopted_key and NOT pushed into
    // ckpt_chain - the chain tracks only the checkpoints this request saves itself, so the per-slot depth
    // trim never even sees the ancestor.  At C1 the shared 16,704-token prime survived the three decode
    // pages of saves that used to ck_drop it (chain {16704, ...}, keep overwritten to the prompt-end key,
    // ck_held_by_other false on a solo stream), and every C4 Turn-1 could still adopt it instead of
    // re-prefilling ~2,450 rows each.  Ancestor eviction belongs strictly to the LRU ck_trim, which prices
    // the whole cache; a slot's depth trim only ever releases what that slot created.
    if (prefix_fix()) {
        r.adopted_key = use_key;
    } else {
        r.ckpt_chain = {use_key};   // the adopted boundary is the oldest one this conversation now holds
    }
    r.ckpt_keep = use_key;      // and it is the one the next turn will want, so it stays protected
    // M9-B B2: a hybrid adoption took its holders from the record, so every page lookup_prefix claimed for it
    // is unused and goes back whole - give_back(take*Q) would release only the tail and leak the head.
    give_back(hybrid_entry ? (size_t) 0 : (size_t) (take * Q));
    ++E.prefix_hits;
    E.prefix_cells += r.pos;
    E.live_census_dirty = true;
    maybe_emit_live_census(E);
    return true;
}

// ------------------------------------------------------------------ slot end
// HG_SERVE_TRACE=1 mirrors the protocol to the log: what arrived, what was parsed, what was
// answered.  Diagnostics only; a gate run never sets it, and it never changes what the engine sends.
static bool v2_trace() { static int t = -1; if (t < 0) t = hg_env("HG_SERVE_TRACE") ? 1 : 0; return t == 1; }
static bool v2_tele()  { static int t = -1; if (t < 0) t = hg_env("HG_DECODE_TELE") ? 1 : 0; return t == 1; }
// §336-C1 (5): the prime-breakdown line is armed by the diagnostic switches the board already sets -
// HG_PF_STAGE (the bulk pass's stage probes) or HG_TELE (the name the §336-C1 spec asks for;
// HG_DECODE_TELE, which arms the T=4 split, counts as well).  Diagnostic only: it costs a handful of
// steady_clock reads per bulk pass and one stderr line per bulk-prefilled request.
static bool prime_diag() {
    static int d = -1;
    if (d < 0) d = (v2_tele() || hg_env("HG_PF_STAGE") || hg_env("HG_TELE")) ? 1 : 0;
    return d == 1;
}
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

static void emit_slot_err(Engine& E, Slot& r, const char* fmt, ...) {
    (void) E;
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (r.solo || !r.admission_done) {
        std::printf("ERR %s\n", buf);
        std::fflush(stdout);
        r.ctl_err_sent = true;
    } else {
        std::fprintf(stderr, "v2 batch slot %d: ERR %s\n", r.id, buf);
        std::fflush(stderr);
    }
}

void end_slot(Engine& E, Slot& r, const char* finish, bool announce = true) {
    if (!r.active) return;
    if (E.draft_on && E.drafter && E.df_inflight) {
        // §343 M4-2b Fix B: the request ended with an overlap draft in flight - drain it here so no later
        // window writes the tap buffer under a running graph.  The picks are discarded.
        int32_t d[8]; float p[8]; std::string derr;
        const double t0 = now_ms();
        const int64_t sid = E.df_inflight_slot >= 0 ? (int64_t) E.df_inflight_slot : (int64_t) r.id;
        if (E.drafter->draft_finish(sid, d, p, 8, derr) < 0)
            std::fprintf(stderr, "v2 draft: end drain failed: %s\n", derr.c_str());
        E.df_ms += now_ms() - t0;
        E.df_inflight = false;
        E.df_inflight_slot = -1;
    }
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
    const bool do_announce = announce && !r.ctl_err_sent;
    int64_t s_exp_hit = 0, s_exp_look = 0, s_exp_pcie = 0;
    const bool have_s_exp = E.hook.stream_expert_stats((int64_t) r.id, s_exp_hit, s_exp_look, &s_exp_pcie);
    if (r.solo && do_announce) {
        // DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <drafts_accepted> <drafts_offered>
        //      <reused> <hits> <lookups> <ram_blobs> <file_blobs> <file_mb> <prompt_read>
        // §343 M4-2: the two draft fields carry this request's speculative counts (accepted = draft tokens
        // that survived verify, offered = draft tokens proposed).  SPEC-OFF leaves both at 0, so the line is
        // the pre-M4-2 bytes exactly.
        const long long out_hit = (have_s_exp && s_exp_look > 0) ? (long long) s_exp_hit : hit_e;
        const long long out_look = (have_s_exp && s_exp_look > 0) ? (long long) s_exp_look : look;
        const long long out_pcie = (have_s_exp && s_exp_look > 0) ? (long long) s_exp_pcie : 0LL;
        if (out_pcie > 0)
            std::printf("DONE %lld %lld %lld %lld %s %lld %lld %lld %lld %lld %lld %lld 0 %lld %lld\n",
                        (long long) r.produced, (long long) r.prompt_tokens, (long long) r.prompt_ms,
                        (long long) r.decode_ms, finish,
                        (long long) r.df_taken, (long long) r.df_offered,
                        (long long) r.adopted_cells,
                        out_hit, out_look, (long long) 0, (long long) 0, (long long) r.prompt_tokens,
                        out_pcie);
        else
            std::printf("DONE %lld %lld %lld %lld %s %lld %lld %lld %lld %lld %lld %lld 0 %lld\n",
                        (long long) r.produced, (long long) r.prompt_tokens, (long long) r.prompt_ms,
                        (long long) r.decode_ms, finish,
                        (long long) r.df_taken, (long long) r.df_offered,
                        (long long) r.adopted_cells,
                        out_hit, out_look, (long long) 0, (long long) 0, (long long) r.prompt_tokens);
    } else if (do_announce) {
        // v0.2.1 F3: keep f[4] as wall-clock decode ms for backwards compatibility, and append pure active decode
        // ms (excluding peer bulk_prefill + bulk_close pauses) and non-overlapping fleet share ms.
        const double wall_ms = (double) (now_ms() - (r.t_admission ? r.t_admission : r.t_start));
        const double active_decode_ms = std::max(0.0, wall_ms - r.bulk_pause_ms);
        const double fleet_decode_ms =
            r.fleet_decode_ms > 0.0 ? std::min(active_decode_ms, r.fleet_decode_ms) : active_decode_ms;
        // §v0.3.4 C5: with speculation on the slot's own draft counters ride the line, in the DONE order
        // (accepted then offered).  SPEC-OFF keeps the seven fields byte-identical.
        if (!have_s_exp || s_exp_look <= 0) {
            if (E.draft_on)
                std::printf("BDONE %d %lld %s %.1f %.1f %.1f %lld %lld\n", r.id, (long long) r.produced, finish,
                            wall_ms, active_decode_ms, fleet_decode_ms,
                            (long long) r.df_taken, (long long) r.df_offered);
            else
                std::printf("BDONE %d %lld %s %.1f %.1f %.1f\n", r.id, (long long) r.produced, finish,
                            wall_ms, active_decode_ms, fleet_decode_ms);
        } else if (E.draft_on)
            std::printf("BDONE %d %lld %s %.1f %.1f %.1f %lld %lld hits=%lld lookups=%lld offloaded=%lld\n",
                        r.id, (long long) r.produced, finish, wall_ms, active_decode_ms, fleet_decode_ms,
                        (long long) r.df_taken, (long long) r.df_offered,
                        (long long) s_exp_hit, (long long) s_exp_look, (long long) s_exp_pcie);
        else
            std::printf("BDONE %d %lld %s %.1f %.1f %.1f hits=%lld lookups=%lld offloaded=%lld\n",
                        r.id, (long long) r.produced, finish, wall_ms, active_decode_ms, fleet_decode_ms,
                        (long long) s_exp_hit, (long long) s_exp_look, (long long) s_exp_pcie);
    }
    std::fflush(stdout);
    // §331d: attribute this request's tier counters to its wave bucket BEFORE the stream is unbound - the counters
    // live in the hook's StreamCtx and die with it.  These are the hook's own per-row numbers, so the sums over the
    // buckets reproduce the census line's hit/look instead of being a second opinion on it.
    {
        int64_t sh = 0, sl = 0;
        if (E.hook.stream_expert_stats((int64_t) r.id, sh, sl)) {
            Engine::WaveAgg& w = (r.conc_max <= 1) ? E.wave_solo : E.wave_multi;
            ++w.requests; w.hit += sh; w.look += sl;
            ++E.wave_all.requests; E.wave_all.hit += sh; E.wave_all.look += sl;
            if (v2_tele()) {
                // §331f: `t_end` (host epoch ms at the moment the request closed) is what lets the harvest join
                // this line to the bench trace's (wave, agent, turn) record by time, so the hit rate can be read
                // PER TURN and not only per wave.  The frozen bench's client is a yardstick and is never edited;
                // the join happens in the harvest.  Named fields only, appended at the end, so every existing
                // grep of this line is unaffected.
                std::fprintf(stderr, "v2 tele wave: slot %d conc_max %lld hit %lld look %lld rate %.2f%% "
                                     "prompt %lld produced %lld finish %s t_end %.0f\n",
                             r.id, (long long) r.conc_max, (long long) sh, (long long) sl,
                             sl > 0 ? 100.0 * (double) sh / (double) sl : 0.0,
                             (long long) r.prompt_tokens, (long long) r.produced, finish,
                             (double) std::chrono::duration<double, std::milli>(
                                 std::chrono::system_clock::now().time_since_epoch()).count());
                std::fflush(stderr);
            }
        }
    }
    E.hook.unbind_stream(r.id);
    if (E.draft_on && E.drafter) E.drafter->unbind_stream(r.id);
    // §v0.3.3 Stage A 3a-c (msg_42b92f7f199f): the ring mapper must forget a finished slot as well.  In a
    // steady-state C = 2..3 rolling wave E.sp_multi stays true, so the mode-flip reset() never fires, and a
    // dead slot left in the mapper is the LRU's stalest hold - the next assign() would evict a LIVE
    // stream's ring instead of the dead slot's and hand a running stream a ring another stream still owns.
    if (E.specpilot) E.sp_rings.release(r.id);
    // §358 (b): sealed pages go back THROUGH the radix, never via bare release_page.  The bare release left
    // every sealed key filed against a slot that was still mapped (refcount 0, cached) - and the next
    // conversation's alloc_page recycled exactly those slots for its own bytes.  The previous conversation's
    // next turn then sealed against its own stale keys, seal_page "deduped" onto the foreign live pages, and
    // the request answered from another conversation's KV (the 352 Gate 4 cross-boot canary crossing,
    // reproduced 2/2 in g352-rc-c0d).  radix.release drops the key exactly when the last holder lets go; a
    // page still pinned by a checkpoint keeps its key.  The unsealed r.cur tail was never keyed: bare.
    for (size_t i = 0; i < r.sealed.size(); ++i) {
        if (r.sealed[i] == kNoPage) continue;
        E.radix.release(E.kv, (int) (i % (size_t) E.n_qsa), r.keys[i / (size_t) E.n_qsa], r.sealed[i]);
    }
    for (PageId p : r.cur) if (p != kNoPage) E.kv.release_page(p);   // the unsealed tail: no key to retire
    r.held_new.clear();   // held_new == sealed + cur, and both loops above released every entry exactly once
    // §353 M2-B BasinKV: the host slots are this slot's own allocation, not the radix's, and the sealed loop
    // above skipped their VRAM pages on purpose (the spill released them when it copied them out).  They go
    // back to the arena HERE, or the arena carries a stream's pages for the life of the process and the exit
    // census's leaks term says so.
    if (r.basin_spilled > 0 && !E.pending_basin_spills.empty()) reap_basin_spills(E, true);
    for (int32_t h : r.basin_host) if (h >= 0) E.basin.release(h);
    r.basin_host.clear();
    r.basin_spilled = 0;
    // v0.3.5 Lane 2: the picture read belongs to this request - the embeddings, the pad-run map, the keys and
    // the M-RoPE advance leave with it and are never inherited by the conversation this slot runs next.
    r.vision_recs.clear();
    r.vision_rows.clear();
    r.vision_pos.clear();
    r.vision_keys.clear();
    r.vision_mrope_delta = 0;
    r.cache_toks.clear();   // v0.3.5 Lane 2 (V2-6): the digest view of this prompt leaves with the prompt
    if (r.df_host_taps) { cudaFreeHost(r.df_host_taps); r.df_host_taps = nullptr; }   // §343 M4-2
    r = Slot{};
    r.active = false;
    // §336-B2: bidirectional expert-tier elasticity.  The §336-A guard only ever SHRINKS the tier; these lines
    // are the other direction.  Once the wave that squeezed the card has drained (at most one stream still
    // active), the KV pool's parked chunks are handed to the DRIVER (`release_free` - parked bytes are invisible
    // to `ExpertCache::grow`, which mints driver-direct; the §334-B1b lesson), and the hook grows the tier back
    // toward `full_bytes()` under its 512+128 MiB hysteresis.  With zero active streams (idle between waves) the
    // unpinned cached KV chunks are evicted first: `evict_cached` only ever takes refcount==0 slots, so pinned
    // prefix checkpoints are never touched.  HG_VRAM_ELASTIC=0: this block never runs.
    if (vram_elastic()) {
            auto& xc = E.mc.experts();
            if (xc.valid() && xc.segmented() && xc.mapped_bytes() < xc.full_bytes()) {
                const int64_t want_bytes = xc.full_bytes() - xc.mapped_bytes();
                reclaim_idle_slot_kv_for_vram(E, want_bytes);
                std::string gerr;
                // §336-C2 (3): growing the tier moves the slots a residency batch may be writing.  Land it first.
                ck_drain_res(E, "grow-back");
                if (!E.hook.try_grow_expert_tier(512ll << 20, 128ll << 20, E.ex.stream(), gerr))
                    std::fprintf(stderr, "v2 vram grow-back (§336-B2): failed: %s\n", gerr.c_str());
                pp_refresh_b(E);   // §351 refresh point (c): grow-back moved the owner's residency map
            }
        }
    if (E.prefix_tokens_auto) {
        int active_c = 0;
        for (const auto& s : E.slots) if (s.active && !s.co_hold) ++active_c;
        refresh_auto_prefix_tokens(E, active_c);
    }
    if (announce) {
        E.live_census_dirty = true;
        const double iv = live_census_interval_ms();
        maybe_emit_live_census(E, iv > 0.0 ? std::min(1000.0, iv) : iv,
                               E.requests == 1 || E.live_census_emits == 0);
    }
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
#ifdef _WIN32
        // M6-Win (§358): no poll() on a CRT fd.  stdin here is the pipe server.py writes to:
        // PeekNamedPipe gives the same 200 ms poll semantics (and reports the closed-pipe EOF the
        // POSIX read()==0 break names); a non-pipe handle (console, redirected file) falls back to
        // WaitForSingleObject with the same timeout, and _read returns 0 at its EOF.
        const HANDLE sh = GetStdHandle(STD_INPUT_HANDLE);
        DWORD avail = 0;
        if (!PeekNamedPipe(sh, nullptr, 0, nullptr, &avail, nullptr)) {
            if (GetLastError() == ERROR_BROKEN_PIPE) break;      // the driver closed stdin
            if (WaitForSingleObject(sh, 200) == WAIT_TIMEOUT) {
                if (g_stop_run.load()) break;
                continue;
            }
        } else if (avail == 0) {
            if (g_stop_run.load()) break;
            Sleep(200);
            continue;
        }
        const ssize_t n = _read(0, buf, (unsigned) sizeof buf);
        if (n == 0) break;                                  // the driver closed stdin
        if (n < 0) break;
#else
        struct pollfd pf; pf.fd = 0; pf.events = POLLIN; pf.revents = 0;
        const int pr = ::poll(&pf, 1, 200);
        if (pr < 0) { if (errno == EINTR) continue; break; }
        if (pr == 0) { if (g_stop_run.load()) break; continue; }
        const ssize_t n = ::read(0, buf, sizeof buf);
        if (n == 0) break;                                  // the driver closed stdin
        if (n < 0) { if (errno == EINTR) continue; break; }
#endif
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

// §349 M3-3 (ruling 360, ledger 360): the BCO stdout invariant, as two pure predicates.
//
// A BCO line is fire-and-forget: server.py:2526-2528 writes it and reads NO reply for it.  Engine stdout is a
// strictly paired channel - every token is the reply to the line whose reader is waiting.  Emit a token for a
// BCO line and the client's _control() reader takes it as the reply to the NEXT request: the slot the engine
// believes it refused is released client-side while the engine is still decoding it, two requests collide on
// one slot (g349-auto-scale boot:1124 `done: 1023 tokens` on a max-512 request), and the wave deadlocks with
// the card idle at 210 MHz.  So a BCO line never answers on stdout and never moves the refusal counters - the
// follower's BGEN arrives for the same prompt moments later and evaluates the same gates with its one matched
// reply - and a coalesce wave answers only when at least one pending slot has a reader waiting.  Both are pure
// so [m3_batch_auto_guard] grades the decision table.  The shipped non-co path is byte-identical.
static inline bool v2_line_may_reply(bool co) { return !co; }
static inline bool v2_wave_may_announce(int n_pend, int n_co_hold) {
    return n_pend > 0 && n_pend > n_co_hold;
}

// v0.3.5 Lane 2 (V2-6): FNV-1a 64 - the same hash program/generate.cpp:2359 defines for the pre-v2 vision line and
// paged_kv.cpp:437-443 mixes page keys with (same offset basis, same prime, byte-wise).  Local to this lane: the
// serve translation unit has no include path to generate.cpp's helper, and the digest of a picture has to be the
// same number on both lanes for the two lines to describe the same picture.
static uint64_t vision_fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

// v0.3.5 Lane 2: the GENI / BGENI admission gate.  Everything a vision request must prove is proved HERE,
// before a stream is bound, a page is claimed or a single embedding row is staged, and the answer is exactly
// ONE terminator line (C10b): the refusal names what did not hold, nothing half-read stays on the slot, and
// every refusal sentence is the pre-v2 engine's own (program/generate.cpp:17943, :17982, :17994-17996,
// :18005-18006) so server.py sees the wording it already documents.  True = the picture read is on the slot:
// vision_recs / vision_rows / vision_pos in prompt order, and the prompt's M-RoPE advance.
static bool prepare_vision_request(Engine& E, Slot& r, const RequestLine& rq) {
    auto refuse = [&](const std::string& why) {
        // §349 (ruling 360): only a line with a reader is answered, and answered once.  A BGENI refusal
        // carries the BGEN prefix the batch admission refusals use.
        if (v2_line_may_reply(rq.co)) {
            std::printf("ERR %s%s\n", rq.is_batch ? "BGEN: " : "", why.c_str());
            std::fflush(stdout);
            ++E.refused;
        }
        r.vision_recs.clear();
        r.vision_rows.clear();
        r.vision_pos.clear();
        r.vision_keys.clear();
        r.vision_mrope_delta = 0;
        r.cache_toks.clear();
        return false;
    };
    // The engine-level gate first: a GENI named at a binary that was not started with --vision is refused with
    // the shipped sentence (generate.cpp:17943), which server.py:4694-4695 quotes back to the config author.
    if (!E.o.vision) return refuse("this engine was started without --vision");
    if (E.image_pad_id < 0 || E.image_pad_id >= E.rg.vocab_size)
        return refuse("no usable image token id is known for this model");
    std::string verr;
    if (!read_sve1_file(rq.emb_path, E.rg.n_embd, r.vision_recs, r.vision_rows, verr)) return refuse(verr);
    // #2228, the shipped law (generate.cpp:17987): the wrapper's per-picture key joins the cache digest only
    // when the list covers every record exactly; anything else matches pictures by their embeddings, which is
    // the law that existed before keys were invented.
    if (rq.img_keys.size() == r.vision_recs.size()) r.vision_keys = rq.img_keys;
    // Match the file's records against the prompt's runs of the image-pad id, in prompt order - the shipped
    // walk at generate.cpp:17978-18006: every pad starts a run as long as a record is left to match it, the
    // run must span the record's full row count, and a file that runs out first and a prompt that runs out
    // first are both refusals with the shipped sentences.  Each accepted image advances M-RoPE by
    // max(nx, ny) and consumes n_tokens cells, exactly the bulk pass's own delta law (bulk_prefill.cpp:2297).
    const int64_t pad = E.image_pad_id;
    const int64_t n = r.prompt_tokens;
    size_t k = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (r.toks[(size_t) i] != (int32_t) pad) continue;
        if (k >= r.vision_recs.size())
            return refuse("the prompt has more images than the embeddings file");
        const VisionRecord& im = r.vision_recs[k];
        for (int64_t j = 0; j < im.n_tokens; ++j) {
            if (i + j >= n || r.toks[(size_t) (i + j)] != (int32_t) pad)
                return refuse("image " + std::to_string((long long) (k + 1)) + " has " +
                              std::to_string((long long) im.n_tokens) + " rows but fewer <|image_pad|> tokens");
        }
        r.vision_pos.push_back(i);
        r.vision_mrope_delta += std::max(im.nx, im.ny) - im.n_tokens;
        i += im.n_tokens - 1;   // the loop's ++i lands on the first token after the run
        ++k;
    }
    if (k != r.vision_recs.size()) return refuse("the embeddings file has more images than the prompt");
    if (n > 0 && r.toks[(size_t) (n - 1)] == (int32_t) pad) return refuse("the prompt cannot end in an image");
    // And the picture has to be one the bulk prefill pass can stage.  A patch row's rotary values come from
    // the image's grid, which only the bulk pass builds (bulk_prefill.cpp:2231-2259); the window path stages
    // (v, v, v) for every cell it reads (composition.cpp:2919, :1724, :3582), so a picture that ends up in a
    // window-fed cell would be answered with the wrong positions.  Proved HERE, before the slot exists:
    // bulk prefill requires --prefill-chunk > 256, the chunks run to the deepest page edge below
    // prompt_tokens, and BULK_TAIL (HG_BULK_TAIL, on unless a config says off) carries the prompt's remaining
    // 1..page_tokens-1 cells inside the last chunk - everything except the last cell, which is always the
    // window cell that answers.  With BULK_TAIL on, even a short prompt (2 <= n <= 256, including n <= 64
    // where boundary == 0) rides a tail-only bulk pass covering [0, n - 1).  With BULK_TAIL off, coverage
    // stops at the page edge, so a prompt that never reaches a page edge has cover = 0 < picture_end and is
    // refused by the coverage check below rather than mis-staged later.
    const int64_t pt = E.geo.page_tokens;
    if (pt <= 0) return refuse("this engine has no KV page geometry to plan a picture read against");
    const int64_t boundary = ((n - 1) / pt) * pt;
    const int64_t cover = E.hook.bulk_tail_enabled() ? (n - 1) : boundary;
    if (E.o.prefill_chunk <= 256)
        return refuse("vision prefill requires --prefill-chunk > 256");
    const int64_t picture_end = vision_bulk_need(r);
    if (picture_end > cover)
        return refuse("the last image ends at cell " + std::to_string((long long) (picture_end - 1)) +
                      ", past the last cell the bulk prefill pass covers (" +
                      std::to_string((long long) (cover - 1)) + "); the window path cannot stage an image");
    // ---- V2-6: what the conversation cache compares a picture BY.  The radix index and the state store name every
    // page by a 64-bit FNV over (parent key, the page's token cells, the page's length) (paged_kv.cpp:437-444,
    // paged_kv.hpp:204), so on a prompt whose pads are the bare pad id every picture shares, two requests carrying
    // DIFFERENT pictures seal the SAME page keys - and adoption, dedup and checkpoint reuse would then hand one
    // picture's layer-0 rows and boundary state to another picture.  The pre-v2 vision line answers this by putting
    // a digest in the key instead (program/generate.cpp:17984-17991): a picture is its grid, plus the wrapper's
    // per-picture key when the request's img_keys list covers every record, plus the record's embedding rows when it
    // does not.  This lane copies that law exactly, cell by cell:
    //     grid = {n_tokens, nx, ny} -> h = fnv1a(grid)
    //     keyed:  h = fnv1a(img_keys[k], 8, h)          (#2228, generate.cpp:17987-17988)
    //     else:   h = fnv1a(this record's n_tokens*n_embd floats, h)   (generate.cpp:17990)
    // and writes one 32-bit view of h into each of the run's cells, mixed with the cell's own index so a run is not
    // a block of identical values: a page holds a POSITION-aware view of this picture at this place in this prompt,
    // two different pictures never agree on a cell, and page_hash mixes each cell exactly as it mixes a token id.
    // The cells in front of the first picture stay real tokens, which is what lets a vision request adopt - and be
    // adopted by - the text prefix a pure-text request sealed, at identical mtmd positions (the advance is 0 in
    // front of the first image, vision_mrope_subtotal above).  cache_toks stays exactly as long as toks for the
    // whole request: the decode loop appends to both (see the push_back sites), and the key sites index both the
    // same way.  The digest is computed once, here, after every validation has passed - a refused request never has
    // one, and the slot is cleared.
    r.cache_toks = r.toks;
    const bool keyed = (r.vision_keys.size() == r.vision_recs.size());
    for (size_t z = 0; z < r.vision_recs.size(); ++z) {
        const VisionRecord& im = r.vision_recs[z];
        const int64_t grid[3] = {im.n_tokens, im.nx, im.ny};
        uint64_t h = vision_fnv1a(grid, sizeof grid);
        if (keyed)
            h = vision_fnv1a(&r.vision_keys[z], sizeof(uint64_t), h);
        else
            h = vision_fnv1a(r.vision_rows.data() + im.off,
                             (size_t) im.n_tokens * (size_t) E.rg.n_embd * sizeof(float), h);
        const int64_t start = r.vision_pos[z];
        for (int64_t j = 0; j < im.n_tokens; ++j) {
            const uint64_t v = h * 1099511628211ull + (uint64_t) (uint32_t) (start + j);
            r.cache_toks[(size_t) (start + j)] = (int32_t) (v ^ (v >> 32));
        }
    }
    return true;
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
    if (line == "RELOAD_DRAFTER" || line.rfind("RELOAD_DRAFTER ", 0) == 0) {
        std::string rpath;
        if (line.size() > 14) {
            rpath = line.substr(15);
            const size_t a = rpath.find_first_not_of(" \t\r\n");
            const size_t b = rpath.find_last_not_of(" \t\r\n");
            rpath = (a == std::string::npos) ? std::string() : rpath.substr(a, b - a + 1);
        }
        if (rpath.empty()) rpath = E.active_draft_model_path.empty() ? E.o.draft_model : E.active_draft_model_path;
        E.pending_reload_path = rpath;
        E.pending_reload = true;
        E.pending_reload_emit_wire = true;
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
    int32_t req_lora_id = 0;
    if (!rq.lora_name.empty()) {
        req_lora_id = E.lora_on ? E.lora.find_adapter(rq.lora_name)
                                : ((rq.lora_name == "base" || rq.lora_name == "none" || rq.lora_name == "0") ? 0 : -1);
        if (req_lora_id < 0) {
            if (v2_line_may_reply(rq.co)) {
                std::printf("ERR unknown lora '%s'\n", rq.lora_name.c_str());
                std::fflush(stdout);
                ++E.refused;
            }
            return true;
        }
    }
    if (rq.loop_passes_bad ||
        (E.loop_adapter_on
             ? (rq.loop_passes != 0 && rq.loop_passes != 1 && rq.loop_passes != E.loop_adapter.num_passes())
             : (rq.loop_passes != 0 && rq.loop_passes != 1))) {
        if (v2_line_may_reply(rq.co)) {
            std::printf("ERR invalid loop_passes\n");
            std::fflush(stdout);
            ++E.refused;
        }
        return true;
    }
    int slot = -1;
    if (rq.is_batch) {
        if (rq.slot < 0 || rq.slot >= (int) E.slots.size()) {
            trace_in("out BADM slot-out-of-range", line);
            // §349 (ruling 360): a BCO line skips staging silently - no stdout token, no counter.
            if (v2_line_may_reply(rq.co)) { std::printf("ERR BGEN: no such free slot %d (--batch %zu)\n", rq.slot, E.slots.size()); std::fflush(stdout); ++E.refused; }
            return true;
        }
        if (E.slots[(size_t) rq.slot].active) {
            // §347 M3-1: a BGEN landing on a co_hold slot is the follower arriving for the prompt that was
            // staged there by BCO.  Same prompt: adopt the sampling keys and budget in place — the wave is
            // already reading (or has read) the prompt, and the decode loop takes over at the page boundary.
            // Different prompt: the pairing is broken; refuse rather than answer someone else's prompt.
            // A vision follower never pairs either: server.py does not coalesce a request that carries
            // pictures (server.py:2901, :3085), so a staged hold has no validated embeddings to hand over and
            // a BGENI landing there takes the busy-slot refusal instead.
            Slot& ar = E.slots[(size_t) rq.slot];
            if (ar.co_hold && !rq.co && !rq.vision && ar.lora_id == req_lora_id && ar.loop_passes == rq.loop_passes &&
                ar.prompt_tokens == (int64_t) rq.ids.size() &&
                std::equal(rq.ids.begin(), rq.ids.end(), ar.toks.begin())) {
                ar.co_hold = false;
                ar.max_new = rq.max_new > 0 ? rq.max_new
                           : (E.o.max_new_default > 0 ? E.o.max_new_default : E.o.max_context);
                ar.ignore_eos = rq.ignore_eos;
                ar.temperature = rq.temperature;
                ar.top_k = rq.top_k;
                ar.top_p = rq.top_p;
                ar.seed = rq.seed;
                if (force_temp0()) ar.temperature = 0.0;
                ar.rng.seed(rq.seed ? rq.seed : (uint64_t) (E.requests * 1000003u + (unsigned) rq.slot + 0x5deece66dull));
                ar.draft_rng.seed((rq.seed ? rq.seed : (uint64_t) (E.requests * 1000003u + (unsigned) rq.slot + 0x5deece66dull)) ^ 0x9e3779b97f4a7c15ULL);
                ar.start_stats = E.hook.stats();
                ar.t_start = now_ms();
                trace_in("co-adopt BGEN", line);
                return true;
            }
            trace_in("out BADM slot-busy", line);
            // §349 (ruling 360): a BCO arriving on a busy slot is skipped silently.  The follower's BGEN for
            // the same prompt arrives moments later and evaluates this gate with its one matched reply.
            if (v2_line_may_reply(rq.co)) { std::printf("ERR BGEN: slot %d is busy (--batch %zu)\n", rq.slot, E.slots.size()); std::fflush(stdout); ++E.refused; }
            return true;
        }
        slot = rq.slot;
    } else {
        for (size_t i = 0; i < E.slots.size(); ++i)
            if (!E.slots[i].active) { slot = (int) i; break; }
        if (slot < 0) {
            std::printf("ERR OVERLOADED no free slot\n"); std::fflush(stdout); ++E.refused; return true;
        }
    }
    // §348 M3-2: the opt-in admission gates, refused BEFORE any slot init/bind, in the existing
    // "ERR OVERLOADED" convention (server.py turns the prefix into HTTP 503 + Retry-After).  A BCO
    // follower adopted above already returned inside the busy-slot branch, so follower adoption is never
    // gated here.  active_non_hold counts live slots that are not a staged co-wave hold: at 0 this is a
    // solo arrival on an idle engine, which is NEVER refused, and the EWMA resets so the first request of
    // an idle engine never rides a stale estimate.  Both knobs default 0: unset, both predicates are inert.
    {
        int active_non_hold = 0;
        for (const auto& s : E.slots) if (s.active && !s.co_hold) ++active_non_hold;
        if (active_non_hold == 0) E.dec_ewma_ms = 0.0;
        if (hydragen::V2Admit::sla_trip(E.dec_ewma_ms, E.sla_max_ms, active_non_hold)) {
            // §349 (ruling 360): silent skip for a BCO line; the counters stay clean because a BCO refusal is
            // not a refusal the client was told about - the follower's BGEN is the request that gets gated.
            if (v2_line_may_reply(rq.co)) {
                std::printf("ERR OVERLOADED interactive sla (ewma=%.1fms > max=%.1fms active=%d)\n",
                            E.dec_ewma_ms, E.sla_max_ms, active_non_hold);
                std::fflush(stdout); ++E.refused_sla; ++E.refused; E.live_census_dirty = true;
            }
            return true;
        }
        if (E.admit_min_tier_mib > 0) {
            const int64_t max_new = rq.max_new > 0 ? rq.max_new
                                  : (E.o.max_new_default > 0 ? E.o.max_new_default : E.o.max_context);
            const int64_t cells = std::min<int64_t>((int64_t) rq.ids.size() + max_new, E.o.max_context);
            const auto ps = E.pool.stats();
            const int64_t tier_b = E.mc.experts().bytes();   // the live tier, same source as the §347 fit ladder
            int64_t need_b = 0;
            if (hydragen::V2Admit::vram_trip(active_non_hold, tier_b,
                                             cells * E.geo.bytes_per_token_all_layers(),
                                             ps.free_chunks * ps.chunk_bytes,
                                             E.states.checkpoint_bytes(),
                                             E.admit_min_tier_mib, need_b)) {
                // §349 (ruling 360): silent skip for a BCO line - the wedged g349-auto-scale arm counted 28
                // firings of this gate in its census, and every one of them that landed on a BCO line shifted
                // server.py's reader by one message.
                if (v2_line_may_reply(rq.co)) {
                    std::printf("ERR OVERLOADED vram floor (tier=%lldMiB min=%lldMiB need=%lldMiB)\n",
                                (long long) (tier_b >> 20), (long long) E.admit_min_tier_mib, (long long) (need_b >> 20));
                    std::fflush(stdout); ++E.refused_vram; ++E.refused; E.live_census_dirty = true;
                }
                return true;
            }
        }
    }
    if (v2_trace()) {
        std::fprintf(stderr, "trace admitted: slot=%d solo=%d\n", slot, rq.is_batch ? 0 : 1);
        std::fflush(stderr);
    }
    Slot& r = E.slots[(size_t) slot];
    r = Slot{};
    // §336-A amendment: pay for card headroom BEFORE admission, so the #2065 pressure warning never fires at
    // admission and the request enters with the floor it needs.  The guard retires expert-tier tail segments.
    if (vram_guard()) {
        std::string gerr;
        ck_drain_res(E, "admission");   // §336-C2 (3): the guard retires tier segments; a batch writing them lands first
        if (!serve_ensure_vram_headroom(E, 512ll << 20, gerr))
            std::fprintf(stderr, "v2 vram guard (§336-A): admission shrink failed: %s\n", gerr.c_str());
        pp_refresh_b(E);   // §351 refresh point (c)
    }
    warn_vram_pressure();
    r.active = true;
    r.id = slot;
    r.lora_id = req_lora_id;
    r.loop_passes = rq.loop_passes;
    // §336-A bug 2: checkpoint ownership is per REQUEST, not per slot.  PRIME, C1 and C4 Agent a3 all ran on
    // slot 0, so ck_trim's owner-based eviction took the fresh Turn-3 checkpoint down with the old C1 entries.
    if (prefix_fix()) r.req_id = E.next_req_id++;
    if (E.tap_rec_on) {
        r.tap_uid = E.tap_uid_next++;
        int active_c = 0;
        for (const auto& s : E.slots) if (s.active && !s.co_hold) ++active_c;
        const int stride = E.o.tap_capture_stride > 0
            ? E.o.tap_capture_stride
            : hg_tap_capture_stride(std::max(1, active_c));
        r.tap_record_turn = (stride <= 1) || ((r.tap_uid % (uint64_t) stride) == 0);
    }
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
    if (force_temp0()) r.temperature = 0.0;   // §334-B3 parity instrument; unset, the request's keys stand
    r.seed = rq.seed;
    r.rng.seed(rq.seed ? rq.seed : (uint64_t) (E.requests * 1000003u + (unsigned) slot + 0x5deece66dull));
    r.draft_rng.seed((rq.seed ? rq.seed : (uint64_t) (E.requests * 1000003u + (unsigned) slot + 0x5deece66dull)) ^ 0x9e3779b97f4a7c15ULL);
    r.start_stats = E.hook.stats();
    r.t_start = now_ms();
    if (r.prompt_tokens > E.o.max_context) {
        // §349 (ruling 360): the slot is released either way; only a line with a reader is answered.
        if (v2_line_may_reply(rq.co)) {
            std::printf("ERR prompt %lld exceeds the context %lld\n",
                        (long long) r.prompt_tokens, (long long) E.o.max_context);
            std::fflush(stdout);
        }
        r = Slot{};
        return true;
    }
    // v0.3.5 Lane 2: the GENI / BGENI gate, proved BEFORE a stream is bound or a page is claimed - a vision
    // request is refused whole with one terminator line, or it enters the shipped read with its embeddings,
    // pad-run map and M-RoPE advance on the slot.
    if (rq.vision && !prepare_vision_request(E, r, rq)) {
        r = Slot{};
        return true;
    }
    const bool first_bind_ok = E.hook.bind_stream(slot, {}, E.err);
    if (!first_bind_ok) {
        ck_drain_res(E, "bind-retry");
        int other_active = 0;
        for (size_t i = 0; i < E.slots.size(); ++i)
            if ((int) i != slot && E.slots[i].active) ++other_active;
        if (hydragen::V2GdnScratch::should_evict_cached(other_active))
            E.kv.evict_cached(E.kv.slots_free_cached());
        { const auto ps = E.pool.stats(); E.pool.release_free(ps.free_chunks * ps.chunk_bytes); }
        if (vram_guard()) {
            std::string gerr;
            if (!serve_ensure_vram_headroom(E, hydragen::V2GdnScratch::kBindRetryHeadroomBytes, gerr))
                std::fprintf(stderr, "v2 vram guard (bind-retry): shrink failed: %s\n", gerr.c_str());
            pp_refresh_b(E);
        }
        const bool retry_bind_ok = E.hook.bind_stream(slot, {}, E.err);
        if (hydragen::V2GdnScratch::bind_outcome(first_bind_ok, retry_bind_ok) ==
            hydragen::BindRetryAction::kOverloaded) {
            if (v2_line_may_reply(rq.co)) {
                std::printf("ERR OVERLOADED vram bind (%s)\n", E.err.c_str());
                std::fflush(stdout);
                ++E.refused_vram;
                ++E.refused;
                E.live_census_dirty = true;
            }
            r = Slot{};
            return true;
        }
    }
    E.hook.set_stream_lora(slot, r.lora_id);
    if (E.draft_on && E.drafter && !E.drafter->bind_stream(slot, E.err)) {
        E.hook.unbind_stream(slot);
        if (v2_line_may_reply(rq.co)) {
            std::printf("ERR drafter bind: %s\n", E.err.c_str()); std::fflush(stdout);
        }
        r = Slot{};
        return true;
    }
    // bind_stream's last step is update_pages(stream, {}): the tables exist and are empty.  From here every
    // page the slot claims has to ride a push_tables, which run_window does on the window that claims it.
    r.tables_pushed = true;
    // §320 defect 3: read the radix BEFORE feeding.  A conversation's second turn arrives with its first turn's
    // sealed pages still pinned and its state saved at a page boundary; adopt both and the prompt read starts at
    // that cell instead of at zero.  Adoption is all-or-nothing (see ck_adopt): a half-adopted prefix is the
    // wrong-logits defect wearing a different hat.  v0.3.5 Lane 2 (V2-6): a slot carrying a picture adopts as well -
    // on the digest view of its prompt (Slot::key_toks / Slot::key_vec, see the digest block in
    // prepare_vision_request).  The keys the prefix index and the state store name were TOKENS, and a picture's rows
    // and boundary state come from its EMBEDDINGS, so the first move in this lane was a blanket ban; the digest cell
    // is what makes adoption exact instead of forbidden.  A vision prompt adopts the pages in front of its first
    // picture - the same keys, and at the same mtmd positions, that a pure-text run of the same text sealed - and the
    // walk stops at the first page holding image cells unless a picture with the same grid AND the same embeddings
    // (or the same wrapper key) sealed that page.  Nothing past a digest mismatch is ever adopted.  The advance the
    // adopted cells sit behind is armed here: ck_adopt's state-block path ends in load_state, which zeroes the
    // stream's shift (composition.cpp:4809), and a boundary behind a picture has to continue at the picture's
    // position, not at its cell index.
    if (ck_adopt(E, r)) {
        arm_vision_mrope(E, r);
        if (!push_tables(E, r)) {
            if (v2_line_may_reply(rq.co)) std::printf("ERR tables: %s\n", E.err.c_str());   // §349 (ruling 360)
            r = Slot{};
            return true;
        }
    }
    // §347 M3-1: BCO admission.  The prompt is staged: the slot is stream-bound and prefix-adopted like any
    // other, but it holds no sampling keys and must not decode until the follower's BGEN arrives.  The
    // coalesced wave (main loop) reads it alongside the leader's prompt.
    if (rq.co) {
        r.co_hold = true;
        r.co_staged = true;   // survives adoption: the wave must still fire even when the follower's BGEN
                              // lands in the SAME handle_line drain as the BCO (server.py's control-line
                              // handoff beats one engine loop iteration - the g347-coal race, round 2)
        r.co_since = now_ms();
        r.max_new = 0;
        ++E.co_bco_cmds;
    }
    ++E.requests;
    if (E.co_defer_auto) {
        const double now = now_ms();
        if (E.co_last_arrival_ms > 0.0) {
            const double dt = std::max(0.0, now - E.co_last_arrival_ms);
            E.co_inter_arrival_ewma_ms = 0.80 * E.co_inter_arrival_ewma_ms + 0.20 * dt;
        }
        E.co_last_arrival_ms = now;
        E.co_defer_auto_ms = hydragen::v2_compute_auto_coalesce_defer_ms(E.co_inter_arrival_ewma_ms);
    }
    (void) rng;
    return true;
}

// ------------------------------------------------------------------ bulk prefill (M1b STEP 2, §326)
// §472 fix 3: the non-headroom bulk_open recovery.  A cublasCreate/CUDA exhaustion must not fall through to
// the window drip at an exhausted card: hand the parked pool chunks and refcount-0 KV to the driver, prune the
// radix, and retry the open ONCE.  False = still down; the caller then refuses structurally.
static bool v2_bulk_open_recover_once(Engine& E, int64_t want_open, std::string& err) {
    state_io_reap(E);                                   // §358 (c): land retired state-io claims
    E.radix.prune(E.kv);                                // drop filed keys whose slots are gone
    E.kv.evict_cached(E.kv.slots_free_cached());         // refcount-0 KV groups only
    { const auto ps = E.pool.stats(); E.pool.release_free(ps.free_chunks * ps.chunk_bytes); }  // parked chunks -> driver
    return E.hook.bulk_open(want_open, err);
}

// v0.3.5 Lane 2 (V2-4): the bulk pass's vision descriptor for ONE chunk of a GENI / BGENI prompt, and the law
// that says when a picture may ride the bulk pass at all.
//
// A picture is staged by the bulk prefill pass or it is not staged at all.  The bulk pass builds the M-RoPE
// table of the cells it runs (bulk_prefill.cpp:2231-2259): a patch row gets the mtmd triple of its grid
// position around the image's own cell, every other row gets (v, v, v) at its cell plus the advance the images
// behind it left.  The window path stages (v, v, v) for EVERY cell it reads - the shipped window law,
// composition.cpp:2919 / :1724 / :3582 - which is what a text cell behind an image needs and not what a patch
// run needs: a patch row's three values come from the image's grid.  So every cell of every picture has to lie
// inside a bulk chunk, and a request whose picture cannot (a prompt short enough to skip the bulk pass, a
// picture running into the window-fed tail, a coalesced wave that stops at each segment's page boundary) is
// refused whole instead of being answered with a quietly wrong rotary schedule.
//
// The descriptor is built per chunk, clipped to it.  The API's law (composition.hpp:395-432, validated at
// bulk_prefill.cpp:1991-2033) is one span per chunk for a picture that runs across a chunk boundary, each slice
// starting `patch_start` grid rows into the image and ending at its chunk's last cell; only the slice that
// completes a grid moves the stream's positions (bulk_prefill.cpp:2297-2300), which is how a picture split
// across chunks is counted exactly once.  `host_emb` points into the slot's own row buffer, which outlives
// every chunk of the request.  The SVE1 record's row i sits at (x = i % nx, y = i / nx) and the pass resolves a
// grid index as (i / (h*w), (i / w) % h, i % w), so the (t, h, w) this descriptor names is (1, ny, nx).
struct ChunkVision {
    std::vector<int32_t> thw;                                // (t, h, w) per span entry, in span order
    std::vector<CompositionHook::ImagePatchSpan> spans;      // this chunk's clipped slices, in cell order
    CompositionHook::BulkVisionChunk desc{};
};

// The (t, h, w) grid and the clipped slices ONE bulk chunk stages, and the descriptor the pass is handed.  The
// helper below it fills it from the slot's own validated read; `vision_bulk_need`, next to the Slot above, is the
// coverage question every guard in this section asks.
static bool build_chunk_vision(const Engine& E, const Slot& r, int64_t pos, int64_t len,
                               ChunkVision& vc, std::string& err) {
    vc.thw.clear();
    vc.spans.clear();
    vc.desc = CompositionHook::BulkVisionChunk{};
    vc.desc.base_cell = pos;
    vc.desc.span_cells = len;
    if (r.vision_recs.empty()) return true;   // a pure-text chunk: the null descriptor, the shipped pass line for line
    const int64_t n_embd = E.rg.n_embd;
    const float* rows = r.vision_rows.data();
    for (size_t k = 0; k < r.vision_recs.size(); ++k) {
        const VisionRecord& im = r.vision_recs[k];
        const int64_t b = std::max(r.vision_pos[k], pos);            // the slice's first cell in this chunk
        const int64_t e = std::min(r.vision_pos[k] + im.n_tokens, pos + len);
        if (e <= b) continue;                    // the picture belongs to another chunk: nothing to stage here
        const int64_t patch = b - r.vision_pos[k];                   // grid rows this slice starts at
        const int64_t rows_read = (patch + (e - b)) * n_embd;       // floats the slice reads from the record
        if (patch < 0 || patch >= im.n_tokens || rows_read > im.n_tokens * n_embd ||
            im.off + rows_read > (int64_t) r.vision_rows.size()) {
            err = "vision prefill: image " + std::to_string((long long) (k + 1)) +
                  " cannot be sliced inside the chunk's cells";
            return false;
        }
        CompositionHook::ImagePatchSpan sp;
        sp.seg_off = b - pos;
        sp.n_rows = e - b;
        sp.patch_start = patch;
        sp.host_emb = rows + im.off + patch * n_embd;
        vc.spans.push_back(sp);
        vc.thw.push_back(1);                       // one frame: the mtmd law's t
        vc.thw.push_back((int32_t) im.ny);         // h: the grid's rows, y = i / nx
        vc.thw.push_back((int32_t) im.nx);         // w: the grid's columns, x = i % nx
    }
    vc.desc.mrope_thw = vc.thw.empty() ? nullptr : vc.thw.data();
    vc.desc.img_spans = vc.spans.empty() ? nullptr : vc.spans.data();
    vc.desc.n_img_spans = (int64_t) vc.spans.size();
    return true;
}

// Routes any active slot with N_fresh = prompt_tokens - pos > 256 (when --prefill-chunk > 256) through
// CompositionHook::bulk_prefill up to the deepest 64-token page boundary below prompt_tokens, sealing
// pages AFTER each chunk writes them, saving the conversation checkpoint at that boundary, and leaving
// the final 1..64 prompt tokens for run_window (so T/DONE/BADM/sampling stay in one code path).
bool run_bulk_prefill_slot(Engine& E, Slot& r, int64_t slice_cap_tok = 0) {
    // v0.3.5 Lane 2: a picture is staged by the bulk pass or it is not staged at all (see build_chunk_vision
    // above), and every `return true` below hands the rest of the prompt to the window path.  A fallback that
    // would leave a patch run in a window-fed cell is therefore refused HERE with one terminator line - the
    // covered cells are [this slot's pos, `covered`), and an image reaching past them is not covered.  A slot
    // with no picture returns false from this predicate and takes the shipped fallback untouched.
    auto vision_window_refused = [&](int64_t covered) -> bool {
        const int64_t picture_end = vision_bulk_need(r);
        if (picture_end <= covered) return false;
        trace_in("out ERR vision prefill (window fallback)", "");
        emit_slot_err(E, r, "vision prefill: the last image ends at cell %lld, past the last cell this bulk "
                            "prefill covers (%lld); the window path cannot stage an image",
                      (long long) (picture_end - 1), (long long) (covered > 0 ? covered - 1 : 0));
        ++E.refused; ++E.refused_bulk; E.live_census_dirty = true;
        return true;
    };
    // If another slot in the same batch just finished bulk-prefilling a shared prefix, adopt it before
    // re-reading the same tokens from scratch.  v0.3.5 Lane 2 (V2-6): a slot carrying a picture takes part in this
    // too, because the adoption walk runs on the digest view of its prompt: the pages in front of its first picture
    // are text pages with the same keys a pure-text run would seal, and the walk stops at the first page holding
    // image cells unless the SAME picture (grid and embeddings, or grid and wrapper key) sealed it.  Adopting the
    // cells behind a picture would mean starting inside that picture's layer-0 rows, and a digest mismatch is exactly
    // where the walk stops.  The advance those cells sit behind is armed on the stream here for the same reason the
    // bulk chunk arms it at its own start.
    if (r.pos == 0 && r.keys.empty() && r.cur.empty() && ck_adopt(E, r)) {
        arm_vision_mrope(E, r);
        if (!push_tables(E, r)) {
            emit_slot_err(E, r, "tables: %s", E.err.c_str());
            return false;
        }
        if (r.prompt_tokens - r.pos <= 256 && vision_bulk_need(r) <= r.pos) {
            if (vision_window_refused(r.pos)) return false;
            return true;
        }
    }
    const int64_t pt = E.geo.page_tokens;
    const int64_t boundary = ((r.prompt_tokens - 1) / pt) * pt;
    // §336-C2 (2): the prompt's last cells.  `boundary` is the deepest page edge strictly below prompt_tokens, so
    // the shipped pass stops there and a window of prompt_tokens - boundary rows (1..64 of them) feeds the rest:
    // on PRIME's 16,763 tokens that is 59 rows and, measured on the 336-C1 board, 743 ms of tail window.  With
    // BULK_TAIL those cells ride the last chunk instead, and the state the sealed boundary needs is captured
    // INSIDE that chunk at the boundary - so the checkpoint the next turn adopts is the same bytes, and the
    // window that follows carries one row: the cell that answers.
    const int64_t rem = E.hook.bulk_tail_enabled() ? (r.prompt_tokens - 1 - boundary) : 0;   // 0..pt-1
    const bool tail_only_vision = (boundary == r.pos && rem > 0 && vision_bulk_need(r) > r.pos);
    if (boundary <= r.pos && !tail_only_vision) {
        if (vision_window_refused(r.pos)) return false;
        return true;
    }
    const bool il_slice = (slice_cap_tok > 0);
    int64_t eff_chunk = il_slice ? std::min<int64_t>(E.o.prefill_chunk, slice_cap_tok) : E.o.prefill_chunk;
    // M13-B Lane 2b: HG_PF_SM_RESERVE caps this wave's rows so the decoding tenants keep their SMs.  It composes
    // with HG_PREFILL_INTERLEAVE (the slice width is already in eff_chunk) and with the lever off this never runs.
    if (E.pf_sm_reserve > 0 && E.device_sms > 0)
        eff_chunk = v2_pf_sm_reserve_cap_rows(eff_chunk, E.device_sms, E.pf_sm_reserve, count_decoding_slots(E));
    {
        int active_non_hold = 0;
        for (const auto& s : E.slots) if (s.active && !s.co_hold) ++active_non_hold;
        eff_chunk = hydragen::v2_resolve_concurrent_prefill_chunk(
            eff_chunk, E.total_vram_mib, active_non_hold,
            hydragen::hg_concurrent_prefill_chunk_tokens());
    }
    const int64_t need = std::max<int64_t>(0, boundary - r.pos);
    int64_t want_open = std::min<int64_t>(eff_chunk, std::max<int64_t>(256, need + (rem > 0 ? pt + rem : 0)));
    // §349 M3-3: the PF_BORROW fit ladder the coalesce wave has run since §347 r6/r7, ported to the per-slot
    // path (the same shared predicate, so one arithmetic).  A wide open on a tier that cannot fund it steps
    // down 7168 -> 5120/4096/3584 instead of forcing the shipped release path - and the release path is the one
    // that lands the card at ~505 MiB free and dies in iq_embed_rows under a concurrent flood.  Inert while the
    // mapped tier is >= 4256 MiB, which is every coal/C4 posture this repo gates, so the shipped arm is
    // untouched; it fires on the cold-wave tiers (4150/4426/4738 MiB) the 347 boards named.
    // §466 fix 1 (ruling msg_6c7ba77d6cfd): the coalesce wave pays its KV headroom BEFORE bulk_open borrows
    // the tier's tail (the vram_guard block in run_bulk_prefill_coalesce); the per-slot path never did, so
    // an all-ON C4 wave opened bulk with the expert tier at full ratchet and the §349 admission check
    // refused 9/23 requests at 394 MiB free (§465).  ensure_vram_headroom is a no-op once bulk_open holds
    // the tier (tier_borrowed_, §336-B1), so this is the last moment the tier can still shrink.  The
    // payment comes BEFORE v2_pf_borrow_want_open so the open is fitted inside the PF_BORROW envelope of
    // the LIVE (post-shrink) tier bytes - the §347 round-7 order, matching the coalesce block.  Solo
    // waves (active_non_hold < 2) keep the shipped path byte for byte: a solo C1 prompt is never shrunk
    // or refused by a concurrent-stream guard.
    if (vram_guard()) {
        int active_non_hold = 0;
        for (const auto& s : E.slots) if (s.active && !s.co_hold) ++active_non_hold;
        const bool solo_multichunk = (active_non_hold < 2) && (need + rem > want_open);
        if (active_non_hold >= 2 || solo_multichunk) {
            std::string gerr;
            const auto ps = E.pool.stats();
            const int64_t pool_free = ps.free_chunks * ps.chunk_bytes;
            const int64_t target_toks = (active_non_hold >= 2)
                ? std::min<int64_t>(want_open, need + rem)
                : ((E.basin_on && E.basin_hot_tokens > 0)
                    ? std::min<int64_t>(need + rem, E.basin_hot_tokens)
                    : (need + rem));
            const int64_t kv_need = std::max<int64_t>(0,
                target_toks * E.geo.bytes_per_token_all_layers() - pool_free);
            if (!serve_ensure_vram_headroom(E, (512ll << 20) + kv_need, gerr))
                std::fprintf(stderr, "v2 vram guard (bulk slot wave): shrink failed: %s\n", gerr.c_str());
            pp_refresh_b(E);   // §351 refresh point (c)
        }
    }
    if (vram_guard()) {
        const auto ps_pre = E.pool.stats();
        const int64_t kv_need_pre = std::max<int64_t>(0,
            want_open * E.geo.bytes_per_token_all_layers() - ps_pre.free_chunks * ps_pre.chunk_bytes);
        if (kv_need_pre > 0) reclaim_idle_slot_kv_for_vram(E, kv_need_pre);
    }
    want_open = v2_pf_borrow_want_open(want_open, E.mc.experts().bytes());
    // §336-C2 (3): bulk_open releases the expert tier to fit its buffers, so a residency batch still writing
    // tier slots has to land before it.  This is also where a bulk pass stops the async pipeline for its own
    // duration: the window epochs after it start a fresh batch.
    ck_drain_res(E, "bulk-open");
    const double tele_o0 = v2_tele() ? now_ms() : 0.0;
    const bool pd = prime_diag();
    const double pr_o0 = pd ? now_ms() : 0.0;
    bool opened = E.hook.bulk_open(want_open, E.err);
    if (pd) r.pr_open += now_ms() - pr_o0;   // §336-C1 (5): the pass's buffers + the tier release
    if (v2_tele()) {
        const double ms = now_ms() - tele_o0;
        E.ms_bulk_open_sum += ms; ++E.bulk_opens;
        std::fprintf(stderr, "v2 tele bulk_open(%lld): %.1f ms (tier released inside: %d)\n",
                     (long long) want_open, ms, E.hook.tier_released() ? 1 : 0);
        std::fflush(stderr);
    }
    if (!opened && E.err.rfind("OVERLOADED bulk headroom", 0) != 0) {
        // §472 fix 3: a non-headroom bulk_open failure (cublasCreate failed / CUDA exhaustion) is not a
        // licence to drip the prompt through the window path - at an exhausted card that drip dies in the
        // same place and the next bulk dies again.  Reclaim the driver-visible pool once, retry the open once,
        // and only then refuse structurally.
        std::fprintf(stderr, "hydragen serve bulk: bulk_open(%lld) failed (%s); reclaiming driver-visible chunks, retrying once\n",
                     (long long) want_open, E.err.c_str());
        std::fflush(stderr);
        std::string rerr;
        opened = v2_bulk_open_recover_once(E, want_open, rerr);
        if (!opened) {
            std::fprintf(stderr, "hydragen serve bulk: bulk_open(%lld) retry failed (%s); refusing\n",
                         (long long) want_open, rerr.c_str());
            std::fflush(stderr);
            trace_in("out ERR OVERLOADED bulk headroom (bulk open)", "");
            emit_slot_err(E, r, "OVERLOADED bulk headroom (bulk open)");
            ++E.refused; ++E.refused_bulk; E.live_census_dirty = true;
            return false;
        }
    }
    if (!opened) {
        // §349 M3-3 P3: a headroom refusal is a STRUCTURED refusal of this request, not a licence to drip the
        // prompt through the window path - under a flood the window path holds the card at the same floor and
        // the next bulk dies in the same place.  The caller's pass-level bulk_close (did_bulk is set before the
        // call) is what closes the hook cleanly here, and end_slot("error") retires the slot's pages, so the
        // refusal leaves 0 leaks.
        size_t f_h = 0, t_h = 0;
        if (cudaMemGetInfo(&f_h, &t_h) != cudaSuccess) f_h = 0;
        const int64_t need_mib = v2_bulk_min_free_mib();
        trace_in("out ERR OVERLOADED bulk headroom (bulk open)", "");
        emit_slot_err(E, r, "OVERLOADED bulk headroom (free=%zuMiB need=%lldMiB)",
                      f_h >> 20, (long long) need_mib);
        ++E.refused; ++E.refused_bulk; E.live_census_dirty = true;
                return false;
            }
            const int64_t max_chunk = (std::min<int64_t>(eff_chunk, E.hook.bulk_rows()) / pt) * pt;
    if (max_chunk < pt) {
        std::fprintf(stderr, "hydragen serve bulk: usable chunk %lld < page_tokens %lld; falling back to window path\n",
                     (long long) max_chunk, (long long) pt);
        std::fflush(stderr);
        if (vision_window_refused(r.pos)) return false;   // v0.3.5 Lane 2: a picture cannot ride that fallback
        return true;
    }
    // §336-C1 (5): the chunk span, and the checkpoint work inside it (a sub-total, not a sixth phase).
    const int64_t pr_pos0 = r.pos;
    const double pr_ck0 = pd ? E.ck_save_ms : 0.0;
    const double pr_l0 = pd ? now_ms() : 0.0;
    // §343 M4-2: the zero-VRAM prompt-tap capture.  A solo C1 prompt routed through the bulk pass has its
    // last `window - 1` prompt cells tapped BY THE PASS ITSELF (df2_tap_gr against the pass's own
    // R/bo/inj2, in <= 64-row tiles into one 640 KiB scratch, then cudaMemcpyAsync into pinned host):
    // <= 100 MiB of per-request RAM, 0 B of permanent VRAM, and 0 extra kernels for every caller that
    // passes null - the shipped bulk path is untouched.  If the pinned buffer cannot be had, the capture
    // is simply skipped and the drafter feeds from the window-path taps alone.
    CompositionHook::BulkTapCapture cap;
    bool cap_on = false;
    bool want_cap = false;
    int64_t cap_first = 0;
    size_t cap_bytes = 0;
    const bool want_drafter_cap = E.draft_on && E.drafter && !E.drafter->taps().token_only() && (r.solo || E.specpilot);
    const bool want_rec_cap = E.tap_rec_on && r.tap_record_turn && E.tap_rec_row_floats > 0;
    if ((want_drafter_cap || want_rec_cap) &&
        (r.pos < boundary || (r.pos == boundary && rem > 0 && vision_bulk_need(r) > r.pos))) {
        if (r.df_host_taps) {
            // v0.4.0 M13-A Lane 2: reuse the pinned tap buffer an earlier slice of this turn allocated.
            cap.host = (float*) r.df_host_taps;
            cap.first_pos = r.df_taps_first;
            cap.n_rows = r.prompt_tokens - r.df_taps_first;
            cap_on = true;
        } else {
            int64_t cap_win = 0;
            size_t row_floats = 0;
            if (want_drafter_cap) {
                const TapSpec ts = E.drafter->taps();
                if (ts.ctx_window > 1 && ts.tap_row_floats > 0) {
                    cap_win = r.solo ? (ts.ctx_window - 1) : std::min<int64_t>(ts.ctx_window - 1, 512);
                    row_floats = (size_t) ts.tap_row_floats;
                }
            } else {
                cap_win = std::min<int64_t>(r.prompt_tokens, 512);
                row_floats = E.tap_rec_row_floats;
            }
            if (cap_win > 0 && row_floats > 0) {
                const int64_t first = std::max<int64_t>(0, r.prompt_tokens - cap_win);
                const size_t bytes = (size_t) (r.prompt_tokens - first) * row_floats * sizeof(float);
                if (bytes <= (size_t) 100 * 1024 * 1024) {
                    cap_first = first;
                    cap_bytes = bytes;
                    want_cap = true;
                    if (!il_slice &&
                        cudaHostAlloc((void**) &cap.host, bytes, cudaHostAllocDefault) == cudaSuccess) {
                        cap.first_pos = first;
                        cap.n_rows = r.prompt_tokens - first;
                        cap_on = true;
                        r.df_host_taps = cap.host;
                        r.df_taps_first = first;
                    }
                }
            }
        }
    }
    while (r.pos < boundary || (r.pos == boundary && rem > 0 && vision_bulk_need(r) > r.pos)) {
        const int64_t pos = r.pos;
        // v0.3.5 Lane 2 (V2-5): the pass reads the stream's carried rotary shift when it stages this chunk's
        // cells (bulk_prefill.cpp:2232) and adds to it for the images this chunk completes (:2297-2300).  Arm it
        // to the prompt's value HERE first: idempotent after a chunk that already accumulated it, a re-arm after
        // bind_stream or a state load, and 0 for the first chunk - cell 0 carries nothing (bulk_prefill.cpp:2041).
        arm_vision_mrope(E, r);
        int64_t take = r.pos < boundary ? std::min<int64_t>(max_chunk, boundary - pos) : 0;
        // §336-C2 (2): the chunk that ends at the boundary also carries the prompt's last `rem` cells, so it has
        // to fit the pass.  It normally does, because bulk_open was asked for `need + pt + rem` rows and the
        // chunk width below is still capped by --prefill-chunk, so no shipped chunk boundary moves.  If the pass
        // came back narrower (a 12 GB fit retry), take one page fewer HERE: this chunk becomes the penultimate
        // one and the final chunk is a page plus the tail, which always fits the 256-row floor.  Never a
        // sub-page chunk - a 20-row chunk would stage a whole pass's buffers for nothing.
        int64_t tail = (rem > 0 && pos + take == boundary) ? rem : 0;
        if (tail > 0 && take + tail > E.hook.bulk_rows()) {
            if (take > pt) take -= pt;
            else {
                tail = 0;   // cannot carry it: this request falls back to the shipped window tail
                // v0.3.5 Lane 2: that fallback now covers nothing past this chunk's page edge, so a picture
                // reaching into the prompt's last partial page is refused rather than window-read.
                if (vision_window_refused(boundary)) return false;
            }
        }
        // §349 M3-3 P3(b): the pre-KV-chunk headroom check, BEFORE this chunk claims a page or a snapshot
        // block.  The 348 flood arms showed what an ungated chunk does at concurrency: the pass opens, the
        // chunk claims its KV, and the card runs out between the two - the pool guard answers with
        // "refused a KV page" only after the buffers are already live, and the release-path arms died in
        // iq_embed_rows instead.  A chunk that cannot leave the card its own KV plus the 384 MiB the pass's
        // kernels run in is refused HERE, while the answer is still a 503.  Solo is never refused (the §348
        // law), and the checkpoint cache is flushed first - the same pressure response the page-allocation
        // failure path already makes - so the refusal only happens after the engine has paid for room.
        {
            int active_non_hold = 0;
            for (const auto& s : E.slots) if (s.active && !s.co_hold) ++active_non_hold;
            const int64_t chunk_kv_mib =
                (int64_t) ((take + tail) * E.geo.bytes_per_token_all_layers() >> 20);
            size_t f_k = 0, t_k = 0;
            if (cudaMemGetInfo(&f_k, &t_k) != cudaSuccess) f_k = 0;
            if (v2_bulk_kv_chunk_trip(active_non_hold, (int64_t)(f_k >> 20), chunk_kv_mib)) {
                // §466 fix 2 (ruling msg_6c7ba77d6cfd): the old one-shot reclaim dropped every checkpoint
                // and re-queried cudaMemGetInfo WITHOUT handing parked pool chunks back to the driver -
                // parked bytes are invisible there until release_free unmaps them (vram_pool.hpp:84-92),
                // so the board measured 394->394 MiB and refused 3/4 C4 streams with the prefill cache
                // destroyed for nothing (§465).  Stage 1 is non-destructive: land retired state-io work,
                // prune the radix, unmap refcount-0 cached KV (evict_cached only ever takes refcount==0
                // slots, so pinned checkpoints are never touched), hand parked chunks to the DRIVER,
                // re-query.  Stage 2 runs ONLY if the trip still holds: the §358 (d) checkpoint flush,
                // drain+reap the state-io lane, then the same unmap chain, re-query.  ERR OVERLOADED and
                // refused/refused_bulk fire ONLY if Stage 2 still trips, so the flood's structured-503
                // protection stays a last resort and never fires on reclaimable headroom.
                state_io_reap(E);                                   // §358 (c): land retired claims first
                E.radix.prune(E.kv);
                E.kv.evict_cached(E.kv.slots_free_cached());
                {
                    const auto ps = E.pool.stats();
                    E.pool.release_free(ps.free_chunks * ps.chunk_bytes);
                }
                ++E.bulk_reclaim_stage1;
                if (cudaMemGetInfo(&f_k, &t_k) != cudaSuccess) f_k = 0;
                if (v2_bulk_kv_chunk_trip(active_non_hold, (int64_t)(f_k >> 20), chunk_kv_mib)) {
                    while (!E.ckpt_lru.empty()) ck_drop(E, E.ckpt_lru.front(), true);   // §358 (d): pressure flush = eviction
                    E.ckpt.clear();
                    ++E.prefix_pressure;
                    if (E.state_io_on) E.state_io.drain();
                    state_io_reap(E);
                    E.radix.prune(E.kv);
                    E.kv.evict_cached(E.kv.slots_free_cached());
                    {
                        const auto ps = E.pool.stats();
                        E.pool.release_free(ps.free_chunks * ps.chunk_bytes);
                    }
                    ++E.bulk_reclaim_stage2;
                    if (cudaMemGetInfo(&f_k, &t_k) != cudaSuccess) f_k = 0;
                    if (v2_bulk_kv_chunk_trip(active_non_hold, (int64_t)(f_k >> 20), chunk_kv_mib)) {
                        trace_in("out ERR OVERLOADED bulk headroom (kv chunk)", "");
                        emit_slot_err(E, r, "OVERLOADED bulk headroom (free=%zuMiB need=%lldMiB)",
                                      f_k >> 20, (long long) (chunk_kv_mib + 384));
                        ++E.refused; ++E.refused_bulk; E.live_census_dirty = true;
                        return false;
                    }
                }
            }
        }
        // The snapshot block is allocated BEFORE the pages, because whether it exists decides how many pages
        // this chunk claims.  ck_save takes ownership of it at the seal (or retires it), so nothing here frees
        // it on a path where it was filled.
        const int64_t n_pages = take / pt;
        char* snap = nullptr;
        int64_t snap_bytes = 0;
        if (take > 0 && tail > 0 && (!r.keys.empty() || n_pages > 0)) {
            snap_bytes = E.hook.state_bytes(r.id);
            if (snap_bytes <= 0 ||
                cudaHostAlloc((void**) &snap, (size_t) snap_bytes, cudaHostAllocDefault) != cudaSuccess) {
                snap = nullptr; snap_bytes = 0; tail = 0;
                // v0.3.5 Lane 2: same law as the width fallback above - without the snapshot the chunk cannot
                // carry the tail cells, so a picture inside them is a refusal, not a window read (V2-2's read
                // half proved the file, this is the pass proving it can stage it).
                if (vision_window_refused(boundary)) return false;
            }
        }
        // v0.3.5 Lane 2 (V2-4): this chunk's vision descriptor, built from the slot's own validated read: one
        // clipped slice per picture the chunk's cells cover, (1, ny, nx) per slice, the embedding rows pointing
        // into the slot's row buffer (which outlives every chunk of this request).  A slot with no picture gets
        // the empty descriptor, whose mrope_thw / img_spans / n_img_spans are null / 0 - the shipped pure-text
        // call below, argument for argument.
        ChunkVision cv;
        if (!build_chunk_vision(E, r, pos, take + tail, cv, E.err)) {
            if (snap) ck_retire_block(E, snap, snap_bytes, true);   // the same retirement the pass failure uses
            emit_slot_err(E, r, "%s", E.err.c_str());
            return false;
        }
        const int64_t n_alloc = n_pages + (tail > 0 ? 1 : 0);   // +1: the OPEN partial page the tail writes
        r.cur.clear();
        r.cur.reserve((size_t) (n_alloc * E.n_qsa));
        for (int64_t j = 0; j < n_alloc; ++j) {
            for (int64_t q = 0; q < E.n_qsa; ++q) {
                PageId pg = E.kv.alloc_page((int) q);
                for (int stage = 1; pg == kNoPage && stage <= 2; ++stage) {
                    if (reclaim_kv_on_pressure(E, &r, stage))
                        pg = E.kv.alloc_page((int) q);
                }
                if (pg == kNoPage) {
                    r.cur.clear();
                    trace_in("out ERR pool refused a KV page (bulk)", "");
                    emit_slot_err(E, r, "OVERLOADED the pool refused a KV page");
                    return false;
                }
                r.cur.push_back(pg);
                r.held_new.push_back(pg);
            }
        }
        if (!push_tables(E, r)) {
            emit_slot_err(E, r, "tables: %s", E.err.c_str());
            return false;
        }
        // §336-C2 (2), amended: `take + tail` rows in ONE pass, with the sealed boundary at `take` captured from
        // inside it (each layer lifts its own durable slice into `snap` at save_state's offsets as the pass goes).
        // The pass does not stop at the boundary, so the prompt's last cells ride the chunk that was running
        // anyway and the routed-expert stream happens once.  With tail == 0 this is the dc5b2a0e call exactly
        // (snap_at -1, no block).
        // v0.4.0 M13-A Lane 2: in multi-slice mode allocate the pinned tap buffer lazily once a slice actually
        // reaches cap_first, so early slices pay zero host-pinned RAM and never allocate twice.
        if (!cap_on && want_cap && pos + take + tail > cap_first &&
            cudaHostAlloc((void**) &cap.host, cap_bytes, cudaHostAllocDefault) == cudaSuccess) {
            cap.first_pos = cap_first;
            cap.n_rows = r.prompt_tokens - cap_first;
            cap_on = true;
            r.df_host_taps = cap.host;
            r.df_taps_first = cap_first;
        }
        const int seg_loop_passes = (E.loop_adapter_on && r.loop_passes == 1) ? 1 : 0;
        const bool seg_seen_end_think =
            E.loop_adapter_on && slot_seen_end_think_before(r, pos, E.loop_adapter.think_end_id());
        if (!E.hook.bulk_prefill(r.id, r.toks.data() + pos, take + tail, pos, E.ex.stream(), E.err,
                                 0, nullptr, nullptr, (take > 0 && tail > 0) ? take : -1, snap,
                                 cap_on ? &cap : nullptr,
                                 cv.desc.n_img_spans > 0 ? &cv.desc : nullptr,
                                 seg_loop_passes, seg_seen_end_think)) {
            if (snap) ck_retire_block(E, snap, snap_bytes, true);
            emit_slot_err(E, r, "bulk_prefill: %s", E.err.c_str());
            return false;
        }
        E.bulk_rows_executed_total += (take + tail);
        // §337 (1): the pass wrote indexer block keys into the arena (and into the dense copy for the rows it
        // ran), so the dense `idx_pooled` the window path reads is only as wide as the pass made it.  Mark the
        // stream's copy dirty so the next window re-gathers the sealed blocks from the arena the pages name.
        // bulk_prefill's own file is outside §337's authorized set, so the note comes from the caller.
        E.hook.invalidate_indexer(r.id);
        // Pages now hold written K/V and indexer rows: seal each completed page into the radix index.
        // v0.3.5 Lane 2 (V2-6): sealed under the KEY view (Slot::key_toks) - real tokens on a pure-text chunk, the
        // picture's digest cells on a chunk that staged one, so these are the keys a later turn can match.
        bool any_dedup = false;
        for (int64_t j = 0; j < n_pages; ++j) {
            const int64_t logical = pos / pt + j;
            const int32_t* toks = r.key_toks() + logical * pt;
            const uint64_t parent = r.keys.empty() ? slot_prefix_seed(E, r) : r.keys[(size_t) logical - 1];
            const uint64_t key = PrefixRadixIndex::seal_key(parent, toks, pt);
            r.keys.push_back(key);
            for (int64_t q = 0; q < E.n_qsa; ++q) {
                const PageId raw = r.cur[(size_t) (j * E.n_qsa + q)];
                bool deduped = false;
                const PageId owner = E.radix.seal_page(E.kv, (int) q, parent, toks, raw, deduped);
                if (deduped) {
                    any_dedup = true;
                    for (auto& h : r.held_new) if (h == raw) { h = owner; break; }
                }
                r.sealed.push_back(owner);
            }
        }
        if (tail > 0) {
            // The last page set is the OPEN partial page the tail cells wrote.  It is not sealed - the page is
            // not full - so it stays in r.cur exactly as the window path leaves an open page, and the
            // push_tables below publishes sealed pages plus this one.
            r.cur.erase(r.cur.begin(), r.cur.end() - (long long) E.n_qsa);
        } else {
            r.cur.clear();
        }
        // §353 M2-B BasinKV: the between-chunk spill point.  The chunk's pages are sealed and `r.cur` holds only
        // the open page, so the oldest sealed pages outside the hot band can move to the host arena right here:
        // the NEXT chunk's alloc_page finds room, and the chunks the spill freed go to the driver for the expert
        // tier.  With HG_BASINKV off this returns 0 without touching anything, and the push below is
        // the shipped dedup push, character for character.
        const int64_t basin_moved = basin_spill(E, r);
        if ((any_dedup || basin_moved > 0) && !push_tables(E, r)) {
            emit_slot_err(E, r, "tables: %s", E.err.c_str());
            return false;
        }
        r.pos += take + tail;
        if (take > 0 && tail > 0 && snap && !r.keys.empty()) {
            // The boundary's checkpoint is the block the pass filled INSIDE the chunk.  No second save_state:
            // the bytes were captured at the boundary, before the tail cells moved the state past it.
            ck_save(E, r, "bulk-tail-snap", snap, snap_bytes);
            snap = nullptr;
        }
        // §332: a slot mid-prompt has already sealed whole pages of a shared prefix, but the shipped path saves
        // only at the prompt end - so a stream that arrives later in the same wave finds the pages and no state,
        // and re-reads the whole chunk.  Saving at each sealed boundary inside the pass lets the second stream
        // adopt the work in flight.  Opt-in: it costs one host state copy per chunk.
        if (prefix_chunk_save() && r.pos % E.geo.page_tokens == 0 && r.pos < boundary) ck_save(E, r, "bulk");
        // Reset server.py's #481 watchdog after every bulk chunk.
        const double pp_dt = (double) (now_ms() - r.t_start);
        const int64_t pp_fresh = std::max<int64_t>(0, r.pos - r.adopted_cells);
        if (pp_fresh > 0 && pp_dt >= 1.0)
            std::printf("PP %lld %lld %.1f %.1f\n", (long long) r.pos, (long long) r.prompt_tokens, pp_dt,
                        (double) pp_fresh * 1000.0 / pp_dt);
        else
            std::printf("PP %lld %lld %.1f\n", (long long) r.pos, (long long) r.prompt_tokens, pp_dt);
        std::fflush(stdout);
        // v0.4.0 M13-A Lane 2: in interleave mode a bulk tick executes at most one chunk slice, then returns
        // to the serve loop so fresh commands drain and the decode tenant gets the next tick.
        if (il_slice) break;
    }
    const bool bulk_done = !(r.pos < boundary || (r.pos == boundary && rem > 0 && vision_bulk_need(r) > r.pos));
    if (il_slice) {
        ++E.il_slices;
        E.il_slice_rows += (r.pos - pr_pos0);
    }
    if (bulk_done && r.pos == boundary && r.pos > pr_pos0 && !r.keys.empty()) {
        ck_save(E, r, "bulk-end");
    }
    // §343 M4-2: the capture covered [first_pos, r.pos) - everything the pass actually ran.  The rows the
    // window path still owes (the unabsorbed tail, if any) arrive through the window feed rule instead.
    // v0.4.0 M13-A Lane 2: mark the capture ready (or free an empty one) only when the final bulk slice
    // finishes; intermediate slices retain r.df_host_taps for reuse, and end_slot frees it on cancel/error.
    if (bulk_done) {
        if (cap_on && r.pos > cap.first_pos) {
            if (E.tap_rec_on && r.tap_record_turn && r.df_host_taps && E.tap_rec_row_floats > 0) {
                const int64_t n_rec = r.pos - cap.first_pos;
                HgtdRowMeta metas[16];
                for (int64_t off = 0; off < n_rec; off += 16) {
                    const int chunk = (int) std::min<int64_t>(16, n_rec - off);
                    for (int j = 0; j < chunk; ++j) {
                        const int64_t p = cap.first_pos + off + j;
                        HgtdRowMeta& m = metas[j];
                        m.stream_uid = r.tap_uid;
                        m.pos = (int32_t) p;
                        m.token_id = (p >= 0 && (size_t) p < r.toks.size()) ? r.toks[(size_t) p] : -1;
                        m.next_token_id = (p + 1 < r.prompt_tokens && (size_t) (p + 1) < r.toks.size())
                            ? r.toks[(size_t) (p + 1)] : -1;
                        m.greedy_teacher_id = -1;
                        m.is_assistant = 0;
                    }
                    E.tap_rec.try_enqueue_rows(r.df_host_taps + (size_t) off * E.tap_rec_row_floats, metas, chunk);
                }
            }
            if (want_drafter_cap) {
                r.df_taps_rows = r.pos - cap.first_pos;
                r.df_taps_ready = true;
            } else if (r.df_host_taps) {
                cudaFreeHost(r.df_host_taps);
                r.df_host_taps = nullptr;
            }
        } else if (cap_on && r.df_host_taps) {
            cudaFreeHost(r.df_host_taps);
            r.df_host_taps = nullptr;
        }
    }
    if (pd) {
        r.pr_bulk = true;
        r.pr_chunks += now_ms() - pr_l0;
        r.pr_ck += E.ck_save_ms - pr_ck0;
        r.pr_bulk_tok += r.pos - pr_pos0;
    }
    // v0.3.5 Lane 2 (V2-5): the pass left this stream's rotary advance on the hook's stream context; the drafter
    // stages its rows with a copy of it that begin_turn / invalidate zeroed.  Sync it before the first draft round
    // feeds the prompt's taps (df_draft below), so the tap rows the bulk pass captured land at the mtmd positions.
    if (bulk_done) sync_drafter_mrope(E, r);
    return true;
}

// ------------------------------------------------------------------ §347 M3-1: coalesced multi-slot bulk prefill
// A BCO line stages a waiting request's prompt into a reserved free slot.  When any such prompt is pending,
// the main loop's bulk branch routes ALL pending prompts through one coalesced wave instead of the shipped
// per-slot sequence:
//   * one bulk_open for the wave (the shipped loop already pays one bulk_close per pass),
//   * inline co-prefill dedup: when every segment starts at the same cell and they share a page-aligned
//     token prefix of >= 256, that prefix is read ONCE (the leader's chunks), ck_save'd at the shared
//     boundary, and every follower adopts it through the radix — pages refcounted, state block loaded —
//     instead of re-reading it,
//   * the divergent suffixes ride bulk_prefill_multi: token-independent ops run once over the concatenated
//     rows and only the per-stream state families (GDN, PLE history, QSA indexer/attention, scatter) loop
//     per segment.
// The per-chunk page mechanics below are the shipped run_bulk_prefill_slot sequence, per segment: claim,
// push_tables, pass, invalidate_indexer, seal (radix dedup swaps in the owner page), PP watchdog, and the
// opt-in per-boundary checkpoint save.  tail machinery is absent by posture: BULK_TAIL is pinned 0 for the
// gate arms, and a staged slot owes no window rows until its BGEN adopts.

// §347 M3-1 round 4: finishing-peer bulk DEFER guard (ledger 32d1f586, banked pre-arm).  The board's
// preemption domino: a stream whose turn ends first sends its next-turn BGEN into bulk_open immediately,
// and the open freezes the still-decoding peers ~2.4 s; each frozen peer's next turn then freezes the
// next, leaving every stream staggered ~2.3 s for the whole run, so server.py's wait_lens is always
// empty at BGEN arrival and no BCO ever coalesces.  While any active DECODING peer is within
// HG_COALESCE_DEFER_TOKS (default 32, round 5) of its budget, EVERY slot that owes a bulk pass
// waits at its page boundary — no bulk open, no window drip — until the peers finish, bounded by
// HG_COALESCE_DEFER_MS (default 1500, round 5) from admission measured across ALL bulk-ready
// slots, so a never-finishing peer can never livelock the request and no slot is ever held alone while
// its peers ride a pass (the round-4 wave split).  Gated on HG_COALESCE_PREFILL > 1 (the same key server.py
// reads; M6 §436 flips the shipped default to the validated wave posture 4, so the guard is ON by default
// and an explicit =0 restores the pre-M6 arm): with coalesce off the predicate is constant false and the
// engine stays byte-identical (Arm A, Gate 2, the pre-M6 shipped default).
bool co_defer_on() {
    static const bool on = [] {
        const char* o = hg_env("HG_COALESCE_DEFER");
        if (o && *o) return o[0] != '0';
        return hg_coalesce_prefill_n() > 1;
    }();
    return on;
}
bool co_deferred(const Engine& E, const Slot& r) {
    if (E.co_defer_auto) {
        if (E.co_defer_auto_ms <= 0) return false;
    } else if (!co_defer_on()) {
        return false;
    }
    if (r.pos >= r.prompt_tokens || r.prompt_tokens - r.pos <= 256) return false;
    if (r.pos % E.geo.page_tokens != 0 || !r.cur.empty()) return false;  // not a bulk candidate anyway
    // §347 round 5 (A2, ledger 7499feaf): the defer decision is WAVE-LEVEL.  Round 4's per-slot predicate
    // split the wave - a staged slot released while a direct slot held, and vice versa - giving two
    // single-slot passes where one multi-segment pass was the point.  Every bulk-ready slot now gets the
    // SAME answer: defer only while >= 1 active DECODING peer is within DEFER_TOKS of its budget AND
    // every bulk-ready slot is still within DEFER_MS of admission; when no peer is near-done, or any
    // bulk-ready slot hits DEFER_MS, all of them release into the same pass together.  The r.co_hold
    // early return is gone: a staged slot is a bulk-ready slot like any other, and holding it separately
    // is exactly the split this fix removes.
    const int64_t ms = E.co_defer_auto ? E.co_defer_auto_ms : env_i64("HG_COALESCE_DEFER_MS", 1500);
    // 1-decode-tick wave-level micro-batching: wait at most one measured decode tick when any peer
    // is actively decoding (no EOS-blind max_new - produced check, no per-slot co_hold split).
    const double tick_ms = E.co_defer_auto
        ? ((E.il_win_ms_ewma > 0.0) ? std::clamp(E.il_win_ms_ewma, 8.0, 35.0) : 20.0)
        : (double) ms;
    bool any_decoding = false, all_within = true;
    for (const auto& p : E.slots) {
        if (!p.active) continue;
        if (p.pos >= p.prompt_tokens) {
            any_decoding = true;
        } else if (p.prompt_tokens - p.pos > 256 && p.pos % E.geo.page_tokens == 0 && p.cur.empty()) {
            const double since = p.t_admission ? p.t_admission : p.t_start;
            if (now_ms() - since >= tick_ms) all_within = false;
        }
    }
    return any_decoding && all_within;
}

// §349 M3-3 (ruling 360): `announce` is v2_wave_may_announce() for the wave this chunk belongs to.  A
// coalesce wave's stdout tokens are replies, and a wave whose pending slots are ALL BCO holds has no reader
// waiting for one: an unsolicited ERR there shifts server.py's _control() reader by one message and the
// protocol desyncs exactly as in handle_line.  When reader_slot is null the same text goes to stderr instead, so
// the fault stays visible in the log without entering the paired channel.
bool co_chunk(Engine& E, std::vector<Slot*>& chunk, const std::vector<int64_t>& takes, Slot* reader_slot) {
    const int64_t pt = E.geo.page_tokens;
    std::vector<CompositionHook::BulkSegment> bs;
    // v0.3.5 Lane 2 (V2-4): every segment's vision descriptor is built HERE, before a single page is claimed.
    // BulkVisionChunk names pointers into its own ChunkVision vectors, so the container is sized to the segment
    // count up front: a vector that grew later would move the entries the segment pointers name.  A segment with
    // no picture builds the empty descriptor (n_img_spans 0) and keeps the shipped pure-text segment line.
    std::vector<ChunkVision> cvs(chunk.size());
    auto co_vision_err = [&](const std::string& what) {
        trace_in("out ERR vision prefill (coalesce chunk)", "");
        if (reader_slot) {
            emit_slot_err(E, *reader_slot, "%s", what.c_str());
        } else {   // §349 (ruling 360): an all-co_hold wave has no reader on stdout
            std::fprintf(stderr, "v2 coalesce (unsolicited reply suppressed, ruling 360): ERR %s\n", what.c_str());
            std::fflush(stderr);
        }
    };
    for (size_t i = 0; i < chunk.size(); ++i) {
        Slot& r = *chunk[i];
        // The wave-entry proof, restated as a backstop: a segment's rows stop at its own page boundary, so a
        // picture reaching past that boundary cannot be staged by this wave (it would ride the window path,
        // which stages (v, v, v) for every cell).  A well-formed wave never trips it.
        const int64_t bound = ((r.prompt_tokens - 1) / pt) * pt;
        const int64_t picture_end = vision_bulk_need(r);
        if (picture_end > bound) {
            co_vision_err("vision prefill: slot " + std::to_string((long long) r.id) + "'s last image ends at cell " +
                          std::to_string((long long) (picture_end - 1)) + ", past the last cell a coalesced pass "
                          "covers (" + std::to_string((long long) (bound > 0 ? bound - 1 : 0)) + ")");
            E.err = "co_chunk: vision image past the segment's boundary";
            return false;
        }
        if (!build_chunk_vision(E, r, r.pos, takes[i] > 0 ? takes[i] : 0, cvs[i], E.err)) {
            co_vision_err(E.err);
            return false;
        }
        // v0.3.5 Lane 2 (V2-5): this segment's chunk starts at r.pos; arm the stream's carried rotary shift to
        // the prompt's value there before the pass stages the segment's cells (see run_bulk_prefill_slot above).
        arm_vision_mrope(E, r);
    }
    for (size_t i = 0; i < chunk.size(); ++i) {
        Slot& r = *chunk[i];
        // Bug B hard line (ledger 7499feaf): a segment's rows may never cross its page boundary from the
        // CURRENT pos.  The coldwave/draft50 IMA came from executing a pre-adoption plan after ck_adopt had
        // already moved a follower forward: the take overshot the boundary by the adoption depth and staged
        // past the prompt vector's end (garbage tokens into gather_dev's embedding lookup, poisoned routing
        // into the residency census).  A correct plan never trips this, so tripping it is a memory-safety
        // fault: fail the wave loudly rather than read the slack.
        const int64_t bound = ((r.prompt_tokens - 1) / pt) * pt;
        if (takes[i] <= 0 || takes[i] % pt || r.pos + takes[i] > bound) {
            if (reader_slot) {
                emit_slot_err(E, *reader_slot, "co_chunk: slot %lld take %lld from pos %lld crosses boundary %lld",
                              (long long) r.id, (long long) takes[i], (long long) r.pos, (long long) bound);
            } else {
                std::fprintf(stderr, "v2 coalesce (unsolicited reply suppressed, ruling 360): co_chunk: slot %lld "
                                     "take %lld from pos %lld crosses boundary %lld\n",
                             (long long) r.id, (long long) takes[i], (long long) r.pos, (long long) bound);
                std::fflush(stderr);
            }
            E.err = "co_chunk: plan/execution position drift";
            return false;
        }
        const int64_t n_pages = takes[i] / pt;
        r.cur.clear();
        r.cur.reserve((size_t) (n_pages * E.n_qsa));
        for (int64_t j = 0; j < n_pages; ++j)
            for (int64_t q = 0; q < E.n_qsa; ++q) {
                PageId pg = E.kv.alloc_page((int) q);
                for (int stage = 1; pg == kNoPage && stage <= 2; ++stage) {
                    if (reclaim_kv_on_pressure(E, &r, stage))
                        pg = E.kv.alloc_page((int) q);
                }
                if (pg == kNoPage) {
                    r.cur.clear();
                    trace_in("out ERR pool refused a KV page (coalesce)", "");
                    if (reader_slot) {
                        emit_slot_err(E, *reader_slot, "OVERLOADED the pool refused a KV page");
                    } else {   // §349 (ruling 360): no reader in an all-co_hold wave; keep it in stderr
                        std::fprintf(stderr, "v2 coalesce (unsolicited reply suppressed, ruling 360): "
                                             "ERR OVERLOADED the pool refused a KV page\n");
                        std::fflush(stderr);
                    }
                    return false;
                }
                r.cur.push_back(pg);
                r.held_new.push_back(pg);
            }
        if (!push_tables(E, r)) {
            if (reader_slot) {
                emit_slot_err(E, *reader_slot, "tables: %s", E.err.c_str());
            } else {   // §349 (ruling 360)
                std::fprintf(stderr, "v2 coalesce (unsolicited reply suppressed, ruling 360): ERR tables: %s\n",
                             E.err.c_str());
                std::fflush(stderr);
            }
            return false;
        }
        CompositionHook::BulkSegment sg;
        sg.stream_id = r.id;
        sg.tokens = r.toks.data() + r.pos;
        sg.n = takes[i];
        sg.pos0 = r.pos;
        sg.loop_passes = (E.loop_adapter_on && r.loop_passes == 1) ? 1 : 0;
        sg.seen_end_think_before =
            E.loop_adapter_on && slot_seen_end_think_before(r, sg.pos0, E.loop_adapter.think_end_id());
        // v0.3.5 Lane 2 (V2-4): this segment's clipped slices, null for a segment with no picture.
        if (cvs[i].desc.n_img_spans > 0) sg.vision = &cvs[i].desc;
        bs.push_back(sg);
    }
    if (!E.hook.bulk_prefill_multi(bs, E.ex.stream(), E.err)) {
        if (reader_slot) {
            emit_slot_err(E, *reader_slot, "bulk_prefill_multi: %s", E.err.c_str());
        } else {   // §349 (ruling 360)
            std::fprintf(stderr, "v2 coalesce (unsolicited reply suppressed, ruling 360): "
                                 "ERR bulk_prefill_multi: %s\n", E.err.c_str());
            std::fflush(stderr);
        }
        return false;
    }
    for (const auto& sg : bs) E.bulk_rows_executed_total += sg.n;
    for (size_t i = 0; i < chunk.size(); ++i) {
        Slot& r = *chunk[i];
        const int64_t pos = r.pos, take = takes[i];
        // v0.3.5 Lane 2 (V2-5): the wave left every segment's rotary advance on its stream context; hand the
        // drafter the copy it stages its own rows with (see run_bulk_prefill_slot's tail).
        sync_drafter_mrope(E, r);
        // §337 (1), caller-side note: the pass wrote indexer block keys into the arena; the dense copy the
        // window path reads is re-gathered on the next window.
        E.hook.invalidate_indexer(r.id);
        bool any_dedup = false;
        const int64_t n_pages = take / pt;
        for (int64_t j = 0; j < n_pages; ++j) {
            const int64_t logical = pos / pt + j;
            // v0.3.5 Lane 2 (V2-6): the same KEY view the solo pass seals under (real tokens on a pure-text
            // segment, digest cells where this wave staged a picture), so a follower's ck_adopt below can match.
            const int32_t* toks = r.key_toks() + logical * pt;
            const uint64_t parent = r.keys.empty() ? slot_prefix_seed(E, r) : r.keys[(size_t) logical - 1];
            const uint64_t key = PrefixRadixIndex::seal_key(parent, toks, pt);
            r.keys.push_back(key);
            for (int64_t q = 0; q < E.n_qsa; ++q) {
                const PageId raw = r.cur[(size_t) (j * E.n_qsa + q)];
                bool deduped = false;
                const PageId owner = E.radix.seal_page(E.kv, (int) q, parent, toks, raw, deduped);
                if (deduped) {
                    any_dedup = true;
                    for (auto& h : r.held_new) if (h == raw) { h = owner; break; }
                }
                r.sealed.push_back(owner);
            }
        }
        r.cur.clear();
        // §353 M2-B BasinKV: the between-chunk spill point for the coalesced (BCO) prefill wave - same law as
        // the solo bulk path above: sealed pages only, outside the hot band, on this lane, before the next chunk
        // of the wave allocates.  Returns 0 and changes nothing when the switch is off.
        const int64_t basin_moved = basin_spill(E, r);
        if ((any_dedup || basin_moved > 0) && !push_tables(E, r)) {
            if (reader_slot) {
                emit_slot_err(E, *reader_slot, "tables: %s", E.err.c_str());
            } else {   // §349 (ruling 360)
                std::fprintf(stderr, "v2 coalesce (unsolicited reply suppressed, ruling 360): ERR tables: %s\n",
                             E.err.c_str());
                std::fflush(stderr);
            }
            return false;
        }
        r.pos += take;
        if (prefix_chunk_save() && r.pos % pt == 0 && r.pos < ((r.prompt_tokens - 1) / pt) * pt)
            ck_save(E, r, "bulk");
        // Reset server.py's #481 watchdog after every chunk (a staged slot's waiting request is priced on
        // the same clock; PP is a global liveness line, never attributed to a slot).
        const double pp_dt = (double) (now_ms() - r.t_start);
        const int64_t pp_fresh = std::max<int64_t>(0, r.pos - r.adopted_cells);
        if (pp_fresh > 0 && pp_dt >= 1.0)
            std::printf("PP %lld %lld %.1f %.1f\n", (long long) r.pos, (long long) r.prompt_tokens, pp_dt,
                        (double) pp_fresh * 1000.0 / pp_dt);
        else
            std::printf("PP %lld %lld %.1f\n", (long long) r.pos, (long long) r.prompt_tokens, pp_dt);
        std::fflush(stdout);
    }
    return true;
}

bool run_coalesce_wave(Engine& E, std::vector<Slot*>& pend, int64_t slice_cap_tok = 0) {
    const int64_t pt = E.geo.page_tokens;
    // v0.3.5 Lane 2 (V2-4): a coalesced pass never reads a segment's final partial page - coalesce_plan packs
    // each segment's rows up to its page boundary and the tail cells always ride the window path - so a
    // GENI / BGENI slot whose picture reaches that far cannot ride this wave.  It leaves the wave and is refused
    // whole, with its own terminator, instead of being window-read with the wrong positions: a picture never
    // arrives on a BCO line (server.py:2901, :3085 skip coalesce whenever embeddings are set), so a vision slot
    // in a wave always has a client waiting on the paired channel.  A wave with no picture is untouched.
    {
        std::vector<Slot*> keep;
        keep.reserve(pend.size());
        for (Slot* r : pend) {
            const int64_t bound = ((r->prompt_tokens - 1) / pt) * pt;
            if (vision_bulk_need(*r) <= bound) { keep.push_back(r); continue; }
            trace_in("out ERR vision prefill (coalesce wave)", "");
            emit_slot_err(E, *r, "vision prefill: the last image ends at cell %lld, past the last cell a "
                                 "coalesced pass covers (%lld); the window path cannot stage an image",
                         (long long) (vision_bulk_need(*r) - 1), (long long) (bound > 0 ? bound - 1 : 0));
            ++E.refused; ++E.refused_bulk; E.live_census_dirty = true;
            end_slot(E, *r, "error", !r->co_hold);   // a co_hold (BCO) slot has no reader to answer
        }
        pend.swap(keep);
        if (pend.empty()) return true;   // the wave had nothing left to read; the refused slots are answered
    }
    // The plan (dedup prefix + chunk packing) is the SAME pure function the [coalesce_plan] unit probe
    // scores; the wave below only executes it against real pages and streams.
    std::vector<CompositionHook::CoalesceSeg> ins;
    int64_t total_need = 0;
    for (Slot* r : pend) {
        CompositionHook::CoalesceSeg cs;
        cs.id = r->id;
        // v0.3.5 Lane 2 (V2-6): the KEY view (Slot::key_toks).  coalesce_plan's phase-1 scan compares these cells
        // token by token (composition.hpp:544-549) to find the prefix a wave reads ONCE and then lets the followers
        // adopt, so two prompts sharing a picture share those cells - and two prompts with different pictures stop at
        // the first cell where the digests differ, dedup at most up to the last whole page in front of it.
        cs.toks = r->key_toks();
        cs.prompt_tokens = r->prompt_tokens;
        cs.pos = r->pos;
        cs.prefix_seed = slot_prefix_seed(E, *r);
        ins.push_back(cs);
        const int64_t b = ((r->prompt_tokens - 1) / pt) * pt;
        if (b > r->pos) total_need += b - r->pos;
    }
    if (total_need <= 0) {
        for (Slot* r : pend) r->co_staged = false;
        return true;
    }
    // §349 M3-3 (ruling 360): does this wave have a reader at all?  A wave built only from BCO holds answers
    // no one, so its failure text must not enter the paired stdout channel - see v2_wave_may_announce().
    int n_co_hold = 0;
    for (Slot* r : pend) if (r->co_hold) ++n_co_hold;
    const bool announce = v2_wave_may_announce((int) pend.size(), n_co_hold);
    // C10b: which slot of this wave, if any, has a client blocked reading stdout?  A co_hold (BCO) slot has no
    // reader of its own, so an ERR raised for ANY member of the wave must be charged to that lead slot: it is the
    // only way the waiting client sees a terminator, and ctl_err_sent must land on the slot that suppresses it.
    Slot* reader_slot = nullptr;
    if (announce) for (Slot* r : pend) if (!r->co_hold) { reader_slot = r; break; }
    // ---- one open for the wave.  The width is asked for the whole pending total; the 12 GB fit retry
    // inside bulk_open may grant less, and the packing below adapts to the granted width.
    const bool il_slice = (slice_cap_tok > 0);
    int64_t eff_chunk = il_slice ? std::min<int64_t>(E.o.prefill_chunk, slice_cap_tok) : E.o.prefill_chunk;
    // M13-B Lane 2b: the same SM-reserve cap as the per-slot path - one arithmetic, both wave entries.
    if (E.pf_sm_reserve > 0 && E.device_sms > 0)
        eff_chunk = v2_pf_sm_reserve_cap_rows(eff_chunk, E.device_sms, E.pf_sm_reserve, count_decoding_slots(E));
    {
        int active_non_hold = 0;
        for (const auto& s : E.slots) if (s.active && !s.co_hold) ++active_non_hold;
        if (active_non_hold >= 2) {
            // M19-Y: this is the coalesced-wave site (run_coalesce_wave): pend holds >= 2 prompts read in one
            // layer-major pass, so the resolver's per-slot concurrent-prefill caps do not apply (is_coalesced_wave).
            eff_chunk = hydragen::v2_resolve_concurrent_prefill_chunk(
                eff_chunk, E.total_vram_mib, active_non_hold,
                hydragen::hg_concurrent_prefill_chunk_tokens(), pend.size() >= 2);
        }
    }
    int64_t want_open = std::min<int64_t>(eff_chunk, std::max<int64_t>(256, total_need));
    ck_drain_res(E, "co-bulk-open");
    // §347 M3-1 round 6 (ruling msg_ab48fcdd24b9): pay for the wave's KV pages BEFORE bulk_open
    // borrows the tier's tail.  The shipped path pays at admission (§336-A); the coalesce wave is
    // the only path that claims n_qsa pages per prompt page without that pre-payment, and
    // ensure_vram_headroom is a no-op once a pass holds the tier (tier_borrowed_, §336-B1) - this
    // is the last moment the tier can still shrink.  coldwave Turn 1 died with
    // "OVERLOADED the pool refused a KV page" (board5 boot:28): 4 disjoint 16.8K prompts
    // (~68K tokens x 13440 B/token over all QSA layers ~ 0.9 GiB of NEW KV) on top of
    // bulk_open(7168) with the expert tier still at full ratchet; ck_drop cannot save a wave whose
    // pages are all new, and later turns rode the same waves only after the admission guard had
    // shrunk the tier 3588 -> 3085.
    // Round 7 (ruling msg_f3d6b60bc8e9): two corrections to that payment.  (1) Chunks the VramPool
    // has ALREADY minted are headroom that exists - charging them again over-shrank the tier:
    // draft50 board6 log:1575 shrank 4722 -> 4150 MiB, 36 MiB under the 7168-row pf_need_bytes_
    // (4183 MiB, bulk_prefill.cpp:408-413), so the next bulk pass could not PF_BORROW (log:1613)
    // and died in iq_embed_rows OOM (log:1652).  kv_need now nets out pool_free (stats struct,
    // same fields as the census line).  (2) After the payment, fit want_open inside the PF_BORROW
    // envelope from the LIVE tier bytes: a tier under 4256 MiB steps the open down (5120 / 4096 /
    // 3584) instead of forcing the shipped release path (full unmap + cudaMalloc retry).  coal
    // (~5300-6300 MiB) and coldwave Turns 1-4 (5284/4738/4426/4596) stay above 4256 - want_open
    // unchanged, zero OVERLOADED regression, zero coal regression; draft50 Turn 3 (4150) steps to
    // 5120 and stays on PF_BORROW (tier_borrowed 1, zero unmap, zero cudaMalloc, zero OOM).
    if (vram_guard()) {
        std::string gerr;
        const auto ps = E.pool.stats();
        const int64_t pool_free = ps.free_chunks * ps.chunk_bytes;
        const int64_t kv_need =
            std::max<int64_t>(0, total_need * E.geo.bytes_per_token_all_layers() - pool_free);
        if (kv_need > 0) reclaim_idle_slot_kv_for_vram(E, kv_need);
        if (!serve_ensure_vram_headroom(E, (512ll << 20) + kv_need, gerr))
            std::fprintf(stderr, "v2 vram guard (coalesce wave): shrink failed: %s\n", gerr.c_str());
        pp_refresh_b(E);   // §351 refresh point (c)
    }
    {
        // §349 M3-3: the same shared predicate run_bulk_prefill_slot now calls - one arithmetic in one place,
        // graded by the [m3_batch_auto_guard] unit instead of by eye.  Thresholds and results are unchanged.
        want_open = v2_pf_borrow_want_open(want_open, E.mc.experts().bytes());
    }
    const bool pd = prime_diag();
    const double tele_o0 = v2_tele() ? now_ms() : 0.0;
    const double pr_o0 = pd ? now_ms() : 0.0;
    bool opened = E.hook.bulk_open(want_open, E.err);
        const double open_ms = pd ? now_ms() - pr_o0 : 0.0;
        if (pd) for (Slot* r : pend) r->pr_open += open_ms;   // one open serves the wave; every slot carries it
        if (v2_tele()) {
            const double ms = now_ms() - tele_o0;
            E.ms_bulk_open_sum += ms; ++E.bulk_opens;
            std::fprintf(stderr, "v2 tele bulk_open(%lld): %.1f ms (tier released inside: %d)\n",
                         (long long) want_open, ms, E.hook.tier_released() ? 1 : 0);
            std::fflush(stderr);
        }
        if (!opened && E.err.rfind("OVERLOADED bulk headroom", 0) != 0) {
            // §472 fix 3: same non-headroom recovery as the per-slot path - a cublasCreate/CUDA exhaustion must
            // not fall back to the window drip at an exhausted card.  Reclaim once, retry the open once, then
            // refuse structurally and retire the wave's slots through the caller's error path.
            std::fprintf(stderr, "hydragen serve coalesce: bulk_open(%lld) failed (%s); reclaiming driver-visible chunks, retrying once\n",
                         (long long) want_open, E.err.c_str());
            std::fflush(stderr);
            std::string rerr;
            opened = v2_bulk_open_recover_once(E, want_open, rerr);
            if (!opened) {
                std::fprintf(stderr, "hydragen serve coalesce: bulk_open(%lld) retry failed (%s); refusing\n",
                             (long long) want_open, rerr.c_str());
                std::fflush(stderr);
                trace_in("out ERR OVERLOADED bulk headroom (bulk open)", "");
                if (reader_slot) {
                    emit_slot_err(E, *reader_slot, "OVERLOADED bulk headroom (bulk open)");
                } else {   // §349 (ruling 360): an all-co_hold wave has no reader on stdout
                    std::fprintf(stderr, "ERR OVERLOADED bulk headroom (bulk open)\n");
                    std::fflush(stderr);
                }
                ++E.refused; ++E.refused_bulk; E.live_census_dirty = true;
                for (Slot* r : pend) r->co_staged = false;
                return false;
            }
        }
        if (!opened) {
            std::fprintf(stderr, "hydragen serve coalesce: bulk_open(%lld) failed (%s); falling back to window path\n",
                         (long long) want_open, E.err.c_str());
            std::fflush(stderr);
            for (Slot* r : pend) r->co_staged = false;   // the shipped per-slot path picks them up next pass
            return true;   // non-fatal: staged slots wait for the stale guard, plain slots ride run_window
        }
    const int64_t max_chunk = (std::min<int64_t>(eff_chunk, E.hook.bulk_rows()) / pt) * pt;
    if (max_chunk < pt) {
        std::fprintf(stderr, "hydragen serve coalesce: usable chunk %lld < page_tokens %lld; falling back to window path\n",
                     (long long) max_chunk, (long long) pt);
        std::fflush(stderr);
        for (Slot* r : pend) r->co_staged = false;
        return true;
    }
    // v0.3.5 Lane 2 (V2-6): a wave that carries a picture shares its prefix like any other wave - on the digest
    // view of the prompts (ins[].toks above is Slot::key_toks).  Phase 1 reads the longest prefix every segment
    // agrees on, ONCE, and then lets each follower ADOPT the pages the leader sealed; the cells the scan compares
    // are the picture's digest cells, so two prompts sharing a picture agree on them and two prompts with different
    // pictures stop at the first cell where the digests differ.  The scan floors the shared prefix to a whole page
    // (composition.hpp:553), so a run that is cut in half leaves at most the pages in front of the cut adopted - and
    // those pages are text pages, sealed at the mtmd positions a pure-text prefix of the same text would have.  A
    // wave with no picture compares real tokens and gets the shipped plan, planner call for planner call.
    CompositionHook::CoalescePlan plan = CompositionHook::coalesce_plan(ins, pt, max_chunk);
    // ---- Round 6 (ruling msg_ab48fcdd24b9): phase 1 and phase 2 execute as SEPARATE steps.
    // Round 5's run_plan ran phase 1 (adoption) AND the pre-adoption phase 2 (pl.passes) inside one
    // call and only then noticed the drift - the stale passes packed `boundary - old_pos` rows for
    // a follower that ck_adopt had already moved, and co_chunk's guard tripped the wave (board5
    // draft50 boot:68: slot 2 take 3456 from pos 14464 crosses boundary 16576 - the 1344 overshoot
    // is exactly dedup_prefix; boot:308 the 7168 twin).  Here phase 1 runs alone; after it the plan
    // is REBUILT from every slot's live post-adoption pos and phase 2 runs ONCE from that live
    // plan: zero stale phase 2 by construction.  A follower whose ck_adopt/push_tables failed is
    // still at pos 0 with empty keys, so the rebuilt plan may still pair it with a same-cell peer -
    // the loop runs phase 1 again and re-plans until the live plan holds no dedup prefix.  Every
    // round advances at least the leader by dedup_prefix >= pt against a bounded prompt, so the
    // loop terminates; the bound below only turns a broken planner into a loud wave failure.  When
    // plan.dedup_prefix == 0 the loop never runs and phase 2 executes the original packing -
    // byte-identical to the shipped wave.  co_chunk's boundary guard stays as the backstop.
    auto run_phase1 = [&](const CompositionHook::CoalescePlan& pl) -> bool {
        // ---- phase 1: the shared prefix, read once by the leader, then adopted by every follower.
        Slot* L = pend[(size_t) pl.leader_prefix.front().seg.front()];
        const int64_t lend = ins[(size_t) pl.leader_prefix.front().seg.front()].pos + pl.dedup_prefix;
        for (const auto& c : pl.leader_prefix) {
            std::vector<Slot*> one{ pend[(size_t) c.seg[0]] };
            const double pr_l0 = pd ? now_ms() : 0.0;
            if (!co_chunk(E, one, c.take, reader_slot)) return false;
            if (pd) L->pr_chunks += now_ms() - pr_l0;
            if (il_slice) break;   // one co_chunk slice per interleave bulk tick
        }
        if (((il_slice && L->pos <= lend) || L->pos == lend) && !L->keys.empty()) {
            ck_save(E, *L, "co-dedup");   // the state at the shared boundary, filed under the deepest page key
            for (Slot* f : pend) {
                if (f == L || f->lora_id != L->lora_id || f->loop_passes != L->loop_passes) continue;
                const int64_t f_pos0 = f->pos;
                if (f->pos == 0 && f->keys.empty() && f->cur.empty() && ck_adopt(E, *f) && push_tables(E, *f)) {
                    // v0.3.5 Lane 2 (V2-6): a follower whose adopt matched the leader's pages - digest cells included,
                    // so a picture that differs adopted the text in front of it and nothing more - starts behind that
                    // picture with nothing carrying its advance: pure VRAM adoption stages no state load, and
                    // begin_turn below (or the first draft round) would stage the follower's own rows at cell indices.
                    arm_vision_mrope(E, *f);
                    if (f->pos >= pl.dedup_prefix) ++E.co_adopted_full;
                    if (f->pos > f_pos0) E.co_dedup_tokens += f->pos - f_pos0;
                }
            }
        }
        return true;
    };
    for (int rounds = 0; plan.dedup_prefix > 0 && !plan.leader_prefix.empty(); ++rounds) {
        if (!run_phase1(plan)) return false;
        if (il_slice) {
            for (Slot* r : pend) {
                const int64_t b = ((r->prompt_tokens - 1) / pt) * pt;
                if ((r->co_hold || r->co_staged) && !r->co_bcok && r->pos == b && !r->keys.empty()) {
                    r->co_bcok = true;
                    std::printf("BCOK %d %lld\n", r->id, (long long) r->pos);
                    std::fflush(stdout);
                }
                if (r->pos >= b) r->co_staged = false;
            }
            ++E.il_slices;
            return true;
        }
        if (rounds >= 64) {   // cannot happen: every round advances a pos by >= pt against a bounded prompt
            std::fprintf(stderr, "ERR coalesce: phase-1 rounds exceeded the bound\n");
            std::fflush(stderr);
            E.err = "coalesce: phase-1 round bound";
            return false;
        }
        if (v2_tele()) { std::fprintf(stderr, "v2 tele coalesce: re-plan after adoption drift\n"); std::fflush(stderr); }
        ins.clear();
        for (Slot* r : pend) {
            CompositionHook::CoalesceSeg cs;
            cs.id = r->id;
            cs.toks = r->key_toks();   // v0.3.5 Lane 2 (V2-6): the same KEY view the first plan was built on
            cs.prompt_tokens = r->prompt_tokens;
            cs.pos = r->pos;
            cs.prefix_seed = slot_prefix_seed(E, *r);
            ins.push_back(cs);
        }
        plan = CompositionHook::coalesce_plan(ins, pt, max_chunk);
    }
    // ---- phase 2: the divergent suffixes, packed greedily page-aligned into multi-segment passes.
    for (const auto& c : plan.passes) {
        std::vector<Slot*> chunk;
        for (int si : c.seg) chunk.push_back(pend[(size_t) si]);
        const double pr_l0 = pd ? now_ms() : 0.0;
        if (!co_chunk(E, chunk, c.take, reader_slot)) return false;
        const double chunk_ms = pd ? now_ms() - pr_l0 : 0.0;
        if (pd) for (Slot* r : chunk) r->pr_chunks += chunk_ms;   // a shared chunk's wall belongs to every member
        if (chunk.size() >= 2) {
            ++E.co_passes;
            E.co_segs += (int64_t) chunk.size();
            for (int64_t t : c.take) E.co_rows += t;
        }
        if (il_slice) {
            ++E.il_slices;
            for (int64_t t : c.take) E.il_slice_rows += t;
            break;   // one co_chunk slice per interleave bulk tick
        }
    }
    // ---- BCOK: a staged slot whose prompt is read to its page boundary holds a waiting prompt.
    for (Slot* r : pend) {
        const int64_t b = ((r->prompt_tokens - 1) / pt) * pt;
        if ((r->co_hold || r->co_staged) && !r->co_bcok && r->pos == b && !r->keys.empty()) {
            r->co_bcok = true;
            std::printf("BCOK %d %lld\n", r->id, (long long) r->pos);
            std::fflush(stdout);
        }
        // This wave WAS this prompt's read; a later turn on the same slot rides the shipped path.
        if (!il_slice || r->pos >= b) r->co_staged = false;
    }
    return true;
}

// ------------------------------------------------------------------ §343 M4-2: the draft round
// C1 engage / C4 safe fallback.  The drafter is ONE engine-wide ring (one transcript, one K/V store), so a
// draft round is legal only while a single conversation owns the card: a pure single-slot decode window.
// Anything else - two streams in flight, a stream inside its prompt - runs the standard k=1 window, and the
// first such window after a drafted run invalidates the ring epoch once, so the next C1 turn starts clean.
int sp_claim_ring(Engine& E, Slot& r) {
    int64_t evicted = -1;
    bool fresh = false;
    const int ring = E.sp_rings.assign(r.id, E.sp_ring_round, &evicted, &fresh);
    if (evicted >= 0 && evicted < (int64_t) E.slots.size()) {
        Slot& er = E.slots[(size_t) evicted];
        er.df_started = false;
        er.df_src_row = -1;
        er.df_src_n = 0;
        er.df_src_pos = -1;
    }
    if (fresh && E.drafter && E.drafter->taps().max_rings > 0) {
        r.df_started = false;
    }
    return ring;
}

void df_begin(Engine& E, Slot& r, int ring = 0) {
    if (r.df_started || !E.drafter) return;
    r.df_started = true;
    if (E.sp_sched) E.sp_sched->note_solo_context_pos(r.pos);
    // §345 M4-3B / M11-A1: the ring argument names the pool slot this conversation owns (0 in solo mode;
    // in multi mode, since §v0.3.3 Stage A 3a-c, the E.sp_rings mapper's LRU ring - never the slot id).
    if (E.drafter->begin_turn(r.id, r.toks.data(), r.prompt_tokens, ring)) {
        if (E.specpilot && E.sp_multi) ++E.sp_ring_adopts;
    }
    // v0.3.5 Lane 2 (V2-5): begin_turn adopted the shared prefix or re-seeded the ring, and either way it reset
    // the drafter's copy of the stream's rotary shift (mtp_adapter.cpp:1734/:1758).  The hook is the authority.
    sync_drafter_mrope(E, r);
    r.df_src_row = -1; r.df_src_n = 0; r.df_src_pos = -1;
    if (E.specpilot) E.drafter->set_ring_owner(ring, r.id);
}

// Draft one round for the solo decoding slot via IDrafterAdapter + ISpecScheduler.
// Returns the number of drafts (0 = run the standard k=1 window instead; a draft failure never fails the request).
int df_draft(Engine& E, Slot& r, int32_t* out) {
    if (!E.drafter || !E.spec_sched) return 0;
    const int64_t pos0 = r.pos;
    if (!r.df_started) df_begin(E, r);
    const TapSpec ts = E.drafter->taps();
    const bool token_only = ts.token_only();
    if (r.df_taps_ready) {
        // v0.3.5 Lane 2 (V2-5): the prompt-tap rows the bulk pass captured run through the picture cells, and
        // the drafter stages them with its own copy of the stream's rotary shift (mtp_adapter.cpp:2117) that
        // begin_turn above re-seeded at 0.  Hand it the hook's value before the feed.
        sync_drafter_mrope(E, r);
        if (!token_only) {
            if (cudaStreamSynchronize(E.ex.stream()) != cudaSuccess) return 0;
            std::string ferr;
            if (!E.drafter->on_prefill_taps(r.id, r.toks.data() + r.df_taps_first, r.df_taps_rows,
                                            r.df_taps_first, r.df_host_taps, ferr, 0))
                std::fprintf(stderr, "v2 draft: prompt tap feed failed: %s\n", ferr.c_str());
        }
        r.df_taps_ready = false;
        if (r.df_host_taps) { cudaFreeHost(r.df_host_taps); r.df_host_taps = nullptr; }
    }
    if (pos0 + 8 >= E.o.max_context) return 0;
    std::string derr;
    int32_t d[8]; float p[8];
    for (int j = 0; j < 8; ++j) { d[j] = -1; p[j] = 0.0f; }
    int64_t got = 0;
    const double t0 = now_ms();
    if (!E.df_inflight && E.specpilot && r.sp_cool > 0) {
        --r.sp_cool;
        ++E.sp_skips;
        if (!token_only && r.df_src_n >= 1 && r.df_src_row >= 0 && r.df_src_pos >= 0 &&
            r.df_src_pos + r.df_src_n == pos0 && r.df_src_pos + r.df_src_n <= (int64_t) r.toks.size()) {
            if (!E.drafter->on_window_context(r.id, (const void*) E.hook.tap_row((size_t) r.df_src_row),
                                              r.toks.data() + r.df_src_pos, r.df_src_n, r.df_src_pos, derr, 0))
                std::fprintf(stderr, "v2 draft: solo cooldown feed failed: %s\n", derr.c_str());
            r.df_src_row = -1; r.df_src_n = 0; r.df_src_pos = -1;
        }
        return 0;
    }
    if (E.df_inflight) {
        E.df_inflight = false;
        E.df_inflight_slot = -1;
        got = E.drafter->draft_finish(r.id, d, p, 8, derr);
        if (got < 0) {
            std::fprintf(stderr, "v2 draft: finish failed: %s\n", derr.c_str());
            return 0;
        }
        E.df_ms += now_ms() - t0;
    } else {
        if (!token_only && (r.df_src_n < 1 || r.df_src_row < 0 || r.df_src_pos + r.df_src_n != pos0)) return 0;
        DraftLaunchInput in;
        in.dev_tap_row = token_only ? nullptr : (const void*) E.hook.tap_row((size_t) r.df_src_row);
        in.n_new = token_only ? 1 : r.df_src_n;
        in.pos0 = token_only ? pos0 : r.df_src_pos;
        in.anchor_token = r.toks[(size_t) pos0];
        in.max_draft = E.k_draft_max;
        in.ring = 0;
        in.device_stream = (void*) E.ex.stream();
        fill_draft_sampling(in, r);
        if (!E.drafter->draft_launch(r.id, in, derr)) {
            std::fprintf(stderr, "v2 draft: launch failed: %s\n", derr.c_str());
            return 0;
        }
        ++E.df_launches;
        got = E.drafter->draft_finish(r.id, d, p, 8, derr);
        if (got < 0) {
            std::fprintf(stderr, "v2 draft: finish failed: %s\n", derr.c_str());
            return 0;
        }
        E.df_ms += now_ms() - t0;
    }
    int max_cap = (int) std::min<int64_t>(got, 7);
    if (ts.max_draft_tokens > 0) max_cap = std::min(max_cap, (int) ts.max_draft_tokens);
    int nd = 0;
    for (int j = 0; j < max_cap; ++j) {
        if (d[j] < 0) break;
        ++nd;
    }
    if (nd < 1) return 0;
    // Page-edge cap (§334-B3 law): a spec window never crosses a 64-token page boundary mid-window.
    int row_cap = std::min(E.spec_sched->max_t(), 8);
    const int64_t into = pos0 % E.geo.page_tokens;
    if (into != 0) row_cap = std::min(row_cap, (int) (E.geo.page_tokens - into));
    if (E.specpilot) {
        row_cap = std::min(row_cap, (int) std::min<int64_t>(8, r.max_new - r.produced));
        row_cap = std::min(row_cap, (int) std::min<int64_t>(8, E.o.max_context - pos0 - 8));
    }
    row_cap = std::max(row_cap, 1);
    // v0.4.5 Stage C1.4: unified solo draft planner.  The residency bypass (cli mode 2 + high
    // decode hit + low pool ms/row -> row_cap - 1 with a cumulative-confidence floor) is gone:
    // plan_solo is now the ONLY planner for every solo draft decision.  Its own confidence handling
    // subsumes the floor loop, and the residency heuristic that fed the bypass is gone with C1.3's
    // pure-empirical crossover.  The sp_pool_ms_seen / sp_pool_ms_per_row_ewma fields stay - other
    // code reads them.
    float p_plan[8] = {};
    for (int j = 0; j < nd; ++j)
        p_plan[j] = E.conf_tuner.enabled() ? E.conf_tuner.calibrate_prob(p[j]) : p[j];
    const int kd = E.spec_sched->plan_solo(p_plan, nd, row_cap);
    E.spec_sched->note_draft_ms(false, now_ms() - t0);
    if (kd < 1) {
        E.drafter->on_commit_rollback(r.id, 0, 0, nullptr, 0, 0, 0);
        if (E.specpilot && row_cap >= 2) {
            if (E.o.cli_specpilot_mode != 2) {
                if (++r.sp_zero_streak >= 2) r.sp_cool = 4;
            } else if (E.sp_sched && E.sp_sched->any_solo_multi_seen()) {
                if (++r.sp_zero_streak >= 2) {
                    const int step = std::min(2, r.sp_zero_streak - 2);
                    r.sp_cool = 4 << step;  // geometric cooldown: 4 -> 8 -> 16
                }
            }
        }
        return 0;
    }
    r.df_last_kd = kd;
    for (int j = 0; j < 8; ++j) r.df_last_probs[j] = (j < kd) ? p[j] : 0.0f;
    for (int j = 0; j < kd; ++j) out[j] = d[j];
    return kd;
}

// §v0.3.3 Stage A 3b: forward declaration - the miss-gate telemetry fold is defined beside
// run_spec_window_multi (the three window paths below/after it are its callers).
void sp_note_window_telemetry(Engine& E, const std::vector<CompositionHook::WindowRow>& wrows);

int32_t argmax_row(const float* row, int64_t n_vocab) {
    if (!row || n_vocab <= 0) return -1;
    int32_t best = 0;
    float bv = row[0];
    for (int64_t i = 1; i < n_vocab; ++i) {
        if (row[i] > bv) { bv = row[i]; best = (int32_t) i; }
    }
    return best;
}

void record_verified_window_taps(Engine& E, CompositionHook& hk, Slot& r, int base_row, int64_t pos0, int n_keep,
                                 const int32_t* emitted, const int32_t* greedy_ids, bool is_assistant) {
    if (!E.tap_rec_on || !r.tap_record_turn || n_keep <= 0 || !E.tap_stage_host || E.tap_rec_row_floats == 0) return;
    const int n_copy = std::min(n_keep, 16);
    const float* dev_ptr = hk.tap_row((size_t) base_row);
    if (!dev_ptr) return;
    const size_t n_floats = (size_t) n_copy * E.tap_rec_row_floats;
    if (cudaMemcpyAsync(E.tap_stage_host, dev_ptr, n_floats * sizeof(float),
                        cudaMemcpyDeviceToHost, E.tap_rec_stream) != cudaSuccess) return;
    if (cudaStreamSynchronize(E.tap_rec_stream) != cudaSuccess) return;
    HgtdRowMeta metas[16];
    for (int j = 0; j < n_copy; ++j) {
        HgtdRowMeta& m = metas[j];
        m.stream_uid = r.tap_uid;
        const int64_t p = pos0 + j;
        m.pos = (int32_t) p;
        if (j == 0) {
            m.token_id = (p >= 0 && (size_t) p < r.toks.size()) ? r.toks[(size_t) p] : -1;
        } else {
            m.token_id = emitted ? emitted[j - 1]
                : ((p >= 0 && (size_t) p < r.toks.size()) ? r.toks[(size_t) p] : -1);
        }
        m.next_token_id = emitted ? emitted[j] : -1;
        m.greedy_teacher_id = greedy_ids ? greedy_ids[j] : -1;
        m.is_assistant = is_assistant ? 1 : 0;
    }
    E.tap_rec.try_enqueue_rows(E.tap_stage_host, metas, n_copy);
}

bool perform_drafter_reload(Engine& E, const std::string& path, bool emit_wire) {
    if (!E.draft_on || !E.drafter) {
        if (emit_wire) { std::printf("ERR drafter_reload no active drafter\n"); std::fflush(stdout); }
        return false;
    }
    if (E.df_inflight) {
        int32_t d[8]; float p[8]; std::string derr;
        const double dt0 = now_ms();
        const int64_t sid = E.df_inflight_slot >= 0 ? (int64_t) E.df_inflight_slot : 0;
        if (E.drafter->draft_finish(sid, d, p, 8, derr) < 0)
            std::fprintf(stderr, "v2 draft: reload drain failed: %s\n", derr.c_str());
        E.df_ms += now_ms() - dt0;
        E.df_inflight = false;
        E.df_inflight_slot = -1;
    }
    std::string rerr;
    const double t0 = now_ms();
    if (!E.drafter->reload_weights(path, rerr)) {
        if (emit_wire) {
            std::printf("ERR drafter_reload %s\n", rerr.c_str());
            std::fflush(stdout);
        } else {
            std::fprintf(stderr, "hydragen serve drafter_reload failed: path=%s err=%s\n",
                         path.c_str(), rerr.c_str());
            std::fflush(stderr);
        }
        return false;
    }
    const double ms = now_ms() - t0;
    for (auto& s : E.slots) { s.df_started = false; s.df_src_n = 0; }
    E.active_draft_model_path = path;
    E.drafter_reloads_total = E.drafter->reload_count();
    std::fprintf(stderr, "hydragen serve drafter_reload: path=%s ms=%.1f reloads=%lld\n",
                 path.c_str(), ms, (long long) E.drafter_reloads_total);
    std::fflush(stderr);
    if (emit_wire) {
        std::printf("INFO drafter_reloaded path=%s ms=%.1f reloads=%lld\n",
                    path.c_str(), ms, (long long) E.drafter_reloads_total);
        std::fflush(stdout);
    }
    return true;
}

void poll_watch_draft_model(Engine& E) {
    if (!E.watch_draft_model || !E.draft_on || !E.drafter || E.active_draft_model_path.empty()) return;
    const double now = now_ms();
    if (now - E.watch_last_poll_ms < 250.0) return;
    E.watch_last_poll_ms = now;
    std::error_code ec;
    const auto mt = std::filesystem::last_write_time(E.active_draft_model_path, ec);
    if (ec) return;
    if (!E.watch_have_mtime) {
        E.watch_last_mtime = mt;
        E.watch_have_mtime = true;
        return;
    }
    if (mt == E.watch_last_mtime) {
        E.watch_pending = false;
        return;
    }
    if (!E.watch_pending || mt != E.watch_pending_mtime) {
        E.watch_pending = true;
        E.watch_pending_mtime = mt;
        E.watch_pending_since_ms = now;
        return;
    }
    if (now - E.watch_pending_since_ms >= 1500.0) {
        E.watch_pending = false;
        if (perform_drafter_reload(E, E.active_draft_model_path, false)) {
            E.watch_last_mtime = mt;
        }
    }
}

// One speculative window: 1 anchor row + kd draft rows (WindowRow::speculative), verified against the
// target's own logits with the slot's own sampler, then committed as a prefix.  The page-boundary work is
// the k=1 law verbatim at k == 0; the draft rows never cross a boundary because df_draft capped them.
bool run_spec_window(Engine& E, Slot& r, const int32_t* drafts, int kd) {
    const int64_t pos0 = r.pos;
    if (pos0 % E.geo.page_tokens == 0) {
        if (pos0 > 0) {
            const int64_t logical = pos0 / E.geo.page_tokens - 1;
            if ((int64_t) r.keys.size() <= logical) {
                seal_pages(E, r, logical);
                if (!no_window_save())
                    ck_save(E, r, "window");
            }
            // §353 M2-B BasinKV: the decode spill point.  One page has just sealed, so exactly the oldest page
            // outside the hot band (if any) moves to the host arena here - before claim_page asks the pool for
            // the next one, which is where a 128K stream used to run the card out.  The push_tables below
            // publishes the host encoding; with HG_BASINKV off this call returns 0 and touches nothing.
            basin_spill(E, r);
        }
        bool got = claim_page(E, r);
        for (int stage = 1; !got && stage <= 3; ++stage) {
            if (reclaim_kv_on_pressure(E, &r, stage))
                got = claim_page(E, r);
        }
        if (!got) {
            emit_slot_err(E, r, "OVERLOADED the pool refused a KV page");
            return false;
        }
        if (!push_tables(E, r)) { emit_slot_err(E, r, "tables: %s", E.err.c_str()); return false; }
    }
    std::vector<CompositionHook::WindowRow> wrows;
    std::vector<StepRow> srows;
    wrows.reserve((size_t) kd + 1);
    srows.reserve((size_t) kd + 1);
    const bool loop_bypass = E.loop_adapter_on && r.loop_passes == 1;
    const int32_t loop_end_id = E.loop_adapter_on ? E.loop_adapter.think_end_id() : -1;
    bool loop_seen = E.loop_adapter_on && !loop_bypass &&
                     slot_seen_end_think_before(r, pos0, loop_end_id);
    {
        CompositionHook::WindowRow w;
        w.stream_id = r.id; w.token = r.toks[(size_t) pos0]; w.pos = pos0; w.first = (pos0 == 0);
        w.need_logits = true;
        // §342 law (the M4-A probe's phase B): the WHOLE run - the anchor row included - is one
        // speculative run: begin_window validates that the speculative rows start at the stream's
        // pos_next, and row 0 IS that cell.
        w.speculative = true;
        if (E.loop_adapter_on) {
            if (loop_bypass) w.loop_flag = -1.0f;
            else {
                loop_seen = loop_seen || ((int32_t) w.token == loop_end_id);
                w.loop_flag = loop_seen ? 1.0f : 0.0f;
            }
        }
        wrows.push_back(w);
    }
    for (int j = 0; j < kd; ++j) {
        CompositionHook::WindowRow w;
        w.stream_id = r.id; w.token = drafts[j]; w.pos = pos0 + j + 1; w.first = false;
        w.need_logits = true; w.speculative = true;
        if (E.loop_adapter_on) {
            if (loop_bypass) w.loop_flag = -1.0f;
            else {
                loop_seen = loop_seen || ((int32_t) w.token == loop_end_id);
                w.loop_flag = loop_seen ? 1.0f : 0.0f;
            }
        }
        wrows.push_back(w);
    }
    // One StepRow for the stream's whole run (the §342 probe's law): k cells starting at pos0, so the
    // executor walks GDN/PLE/QSA state through the run once instead of treating each cell as its own
    // single-cell stream run.
    {
        StepRow sr; sr.stream_id = r.id; sr.tokens = kd + 1; sr.prefix_cells = pos0; sr.decode = true;
        srows.push_back(sr);
    }
    if (v2_trace()) {
        std::fprintf(stderr, "trace window: rows=%zu feeding=1 spec=%d slot=%d pos=%lld\n",
                     wrows.size(), kd, r.id, (long long) pos0);
        std::fflush(stderr);
    }
    StepBatch batch; batch.rows = srows;
    if (!E.hook.begin_window(wrows, E.ex.stream(), E.err)) {
        emit_slot_err(E, r, "begin_window: %s", E.err.c_str()); return false;
    }
    WideBatchExecutor::Stats st;
    bool ws_ran = false;
    if (!E.hook.try_run_whole_step(E.ex.stream(), st.ms_window, ws_ran, E.err)) {
        emit_slot_err(E, r, "run: %s", E.err.c_str()); return false;
    }
    if (!ws_ran && !E.ex.run(batch, StreamDeviceTable{}, st, E.err)) {
        emit_slot_err(E, r, "run: %s", E.err.c_str()); return false;
    }
    if (!E.hook.finish_window(wrows, E.ex.stream(), E.err)) {
        emit_slot_err(E, r, "finish_window: %s", E.err.c_str()); return false;
    }
    if (cudaStreamSynchronize(E.ex.stream()) != cudaSuccess) { emit_slot_err(E, r, "sync"); return false; }
    ++E.windows;
    E.rows_total += (int64_t) wrows.size();
    E.ms_window_sum += st.ms_window;
    if (E.sla_max_ms > 0.0 || E.admit_min_tier_mib > 0)     // §348: the admit EWMA (inert when unset)
        E.dec_ewma_ms = E.dec_ewma_ms > 0.0 ? 0.75 * E.dec_ewma_ms + 0.25 * st.ms_window : st.ms_window;
    if (E.specpilot && E.spec_sched) { E.spec_sched->note_window(1, (int) wrows.size(), st.ms_window); ++E.sp_solo_win; }
    sp_note_window_telemetry(E, wrows);   // §v0.3.3 Stage A 3b: the miss gate's telemetry fold
    update_decode_hit_ewma(E);
    // Verify.  Read each row's OWN logits and sample with the slot's own sampler and rng - the exact k=1
    // sampler, consuming r.rng once per emitted token - so the emitted sequence follows the target model's
    // distribution at every temperature and stays seed-reproducible against the k=1 arm.  Stop at the first
    // row whose sample disagrees with the draft: rows 0..j ran on correct inputs, and row j's own sample is
    // the bonus token that replaces the bad draft, so n_keep = j + 1 rows commit.
    const int64_t n_vocab = E.rg.vocab_size;
    std::vector<float> row((size_t) n_vocab), first_row;
    // §346 M4-4A: the GPU Top-64 posture of the parity instrument - the first row's pairs, when the lever is on.
    const bool gtopk = E.hook.gpu_topk_enabled();
    float first_val[64]; int32_t first_id[64];
    std::vector<int32_t> emitted;
    std::vector<int32_t> greedy_ids;
    emitted.reserve((size_t) kd + 1);
    if (E.tap_rec_on && r.tap_record_turn) greedy_ids.reserve((size_t) kd + 1);
    const bool spec_sample = (r.temperature > 0.0) && hg_spec_sampling_on();
    int n_keep = kd + 1;
    for (int j = 0; j <= kd; ++j) {
        const float* lg = E.hook.logits_row((size_t) j);
        const float* tv = gtopk ? E.hook.topk_val_row((size_t) j) : nullptr;
        const int32_t* ti = gtopk ? E.hook.topk_id_row((size_t) j) : nullptr;
        if (gtopk) { if (!tv || !ti) { emit_slot_err(E, r, "no logits for slot %d", r.id); return false; } }
        else if (!lg) { emit_slot_err(E, r, "no logits for slot %d", r.id); return false; }
        int32_t t;
        bool accepted = false;
        if (gtopk) {
            if (j == 0) { std::memcpy(first_val, tv, sizeof first_val); std::memcpy(first_id, ti, sizeof first_id); }
            if (spec_sample && j < kd) {
                int32_t pids[64];
                double pprobs[64];
                const int np = build_target_dist_topk64(tv, ti, r.temperature, r.top_k, r.top_p, pids, pprobs);
                const DraftStepDist* qd = E.drafter ? E.drafter->step_dist(r.id, j) : nullptr;
                t = verify_spec_step(pids, pprobs, np, drafts[j], qd, r.rng, accepted);
            } else {
                t = sample_row_topk64(tv, ti, r, r.rng);
                accepted = (j < kd && t == drafts[j]);
            }
        } else {
            cudaMemcpy(row.data(), lg, (size_t) n_vocab * 4, cudaMemcpyDeviceToHost);
            if (j == 0) first_row = row;
            if (spec_sample && j < kd) {
                int32_t pids[64];
                double pprobs[64];
                const int np = build_target_dist_full(row.data(), n_vocab, r.temperature, r.top_k, r.top_p, pids, pprobs);
                const DraftStepDist* qd = E.drafter ? E.drafter->step_dist(r.id, j) : nullptr;
                t = verify_spec_step(pids, pprobs, np, drafts[j], qd, r.rng, accepted);
            } else {
                t = sample_row(row.data(), n_vocab, r, r.rng);
                accepted = (j < kd && t == drafts[j]);
            }
        }
        emitted.push_back(t);
        if (E.tap_rec_on && r.tap_record_turn)
            greedy_ids.push_back(gtopk ? ti[0] : (r.temperature <= 0.0 ? t : argmax_row(row.data(), n_vocab)));
        n_keep = j + 1;
        if (j < kd && !accepted) break;
        if (std::find(E.eos_ids.begin(), E.eos_ids.end(), t) != E.eos_ids.end() && !r.ignore_eos) break;
        if (r.produced + (int64_t) emitted.size() >= r.max_new) break;
    }
    if (E.tap_rec_on && r.tap_record_turn)
        record_verified_window_taps(E, E.hook, r, 0, pos0, n_keep, emitted.data(), greedy_ids.data(), true);
    // §343 M4-2b Fix B (Architect): kick the NEXT round's draft on the drafter stream cs_ now, before
    // commit_speculative + the ex sync + the stdout flush below, so the draft graph overlaps them.  The
    // committed rows' taps (this window's rows 0..n_keep-1) are device-synced above, and the graph's first
    // nodes copy them into its own landing buffer, so the next window cannot touch the tap buffer before
    // draft_finish has synced cs_ (the engage collect, or the drain on a non-draft window).  A round whose
    // slot ends below is drained and discarded.
    // M11-C: update drafter transcript/commit state BEFORE Fix B async overlap draft_launch so both
    // NgramSuffixAdapter and Dflash2Adapter (and HybridDrafterAdapter's per-round source tracking) hold
    // the exact newly-committed [pos0+1..pos0+n_keep] tokens before the next draft round kicks.
    // (on_commit_rollback is pure CPU bookkeeping with zero GPU sync.)
    if (E.drafter)
        E.drafter->on_commit_rollback(r.id, kd, n_keep - 1, emitted.data(), (int64_t) emitted.size(), pos0 + 1, 0);
    if (E.specpilot) {
        if (E.o.cli_specpilot_mode != 2 && n_keep <= 1) {
            if (++r.sp_zero_streak >= 2) r.sp_cool = 4;
        } else if (n_keep > 1) {
            r.sp_zero_streak = 0;
            r.sp_cool = 0;
        }
    }
    const bool df_ends = r.stop_req ||
        (!r.ignore_eos && std::find(E.eos_ids.begin(), E.eos_ids.end(), emitted.back()) != E.eos_ids.end()) ||
        r.produced + (int64_t) emitted.size() >= r.max_new;
    if (E.draft_on && E.drafter && E.drafter->taps().supports_async_overlap && !df_ends &&
        (!E.specpilot || r.sp_cool <= 0) &&
        r.produced + (int64_t) emitted.size() + 1 < r.max_new &&
        pos0 + n_keep + 8 < E.o.max_context) {
        std::string derr;
        DraftLaunchInput kin;
        kin.dev_tap_row = (const void*) E.hook.tap_row(0);
        kin.n_new = n_keep;
        kin.pos0 = pos0;
        kin.anchor_token = emitted.back();
        kin.max_draft = E.k_draft_max;
        kin.ring = 0;
        kin.device_stream = (void*) E.ex.stream();
        fill_draft_sampling(kin, r);
        if (E.drafter->draft_launch(r.id, kin, derr)) {
            ++E.df_launches;
            E.df_inflight = true;
            E.df_inflight_slot = r.id;
        } else {
            std::fprintf(stderr, "v2 draft: overlap launch failed: %s\n", derr.c_str());
        }
    }
    if (!E.hook.commit_speculative((int64_t) r.id, n_keep, E.ex.stream(), E.err)) {
        emit_slot_err(E, r, "commit_speculative: %s", E.err.c_str()); return false;
    }
    if (cudaStreamSynchronize(E.ex.stream()) != cudaSuccess) { emit_slot_err(E, r, "sync"); return false; }
    // Census, transcript, and the source rows for the next draft.
    ++E.df_rounds;
    E.df_proposed += kd;
    E.df_accepted += n_keep;
    r.df_offered += kd;
    r.df_taken += n_keep - 1;
    if (E.spec_sched) E.spec_sched->note_round_result(kd, n_keep - 1, st.ms_window);
    if (E.conf_tuner.enabled() && kd > 0) {
        E.conf_tuner.note_verify(r.df_last_probs, kd, n_keep - 1);
        double w1 = 0.0, w2 = 0.0;
        if (E.sp_sched) {
            w1 = E.sp_sched->W_solo()[1];
            double min_dw = E.sp_sched->W_solo()[2] - w1;
            for (int t = 3; t <= 6; ++t) {
                const double wt = E.sp_sched->W_solo()[t];
                if (wt > w1) min_dw = std::min(min_dw, (wt - w1) / (double) (t - 1));
            }
            const double max_dw = (0.08 + 1.60 * (1.0 - E.decode_hit_ewma)) * std::max(1.0, w1);
            w2 = w1 + std::clamp(min_dw, 0.5, std::max(0.5, max_dw));
        }
        if (E.conf_tuner.maybe_recalibrate(w1, w2)) {
            // Single-objective calibrated control: probability calibration runs solely through
            // calibrate_prob(p[j]); do not double-gate via cumulative confidence push.
            if (E.spec_sched) E.spec_sched->set_min_conf(0.0f);
            if (E.drafter) E.drafter->set_draft_conf(0.0f);
        }
    }
    if (E.sp_xover.enabled() && E.sp_sched) E.sp_xover.note_solo_w1(E.sp_sched->W_solo()[1]);
    r.pos = pos0 + n_keep;
    r.df_src_row = 0; r.df_src_n = n_keep; r.df_src_pos = pos0;
    // Emit, in order, exactly the k=1 protocol: T/BT per token, the EOS/length/cancel ends, the parity
    // instrument on token one.  A batch slot's admission rode an earlier prefill window (engage requires a
    // pure decode slot), so the BADM block cannot fire here and is deliberately not repeated.
    for (size_t j = 0; j < emitted.size(); ++j) {
        const int32_t best = emitted[j];
        const int64_t fed = pos0 + (int64_t) j;
        ++r.produced;
        if (r.produced == 1) {
            if (gtopk) log_logit_topk(r, first_val, first_id, 64, best);   // §346: straight from the top-64
            else log_logit_topk(r, first_row.data(), n_vocab, best);   // §334-B3 parity instrument
        }
        if ((r.produced == 1 || (E.o.res_cadence_auto && r.produced == 4)) && E.o.res_break_swaps >= 0)
            E.hook.residency_break(E.o.res_break_swaps);
        const bool eos = std::find(E.eos_ids.begin(), E.eos_ids.end(), best) != E.eos_ids.end();
        if (v2_trace()) {
            std::fprintf(stderr, "trace out %s: slot=%d tok=%d fed=%lld produced=%lld spec\n",
                         r.solo ? "T" : "BT", r.id, (int) best, (long long) fed, (long long) r.produced);
            std::fflush(stderr);
        }
        if (r.solo || !r.admission_done) std::printf("T %d\n", (int) best);
        else std::printf("BT %d %d\n", r.id, (int) best);
        std::fflush(stdout);
        if (eos && !r.ignore_eos) { log_eos_stop(r, best, fed); end_slot(E, r, "stop"); return true; }
        if (r.produced >= r.max_new) { end_slot(E, r, "length"); return true; }
        if (r.stop_req) { end_slot(E, r, "cancel"); return true; }
        r.toks.push_back(best);
        if (!r.cache_toks.empty()) r.cache_toks.push_back(best);   // v0.3.5 Lane 2 (V2-6): the key view stays as long as the prompt
    }
    return true;
}

// §v0.3.3 Stage A 3b: fold one finished window's expert-tier telemetry into the miss gate's state.
// Two folds, both host-side (0 B VRAM, 0 extra GPU sync):
//   - the engine-level pool ms-per-row EWMA: Stats::ms_pool is cumulative, so the window observes
//     (ms_pool - sp_pool_ms_prev) / window-rows, folded at alpha 0.25 (the first sample seeds the
//     EWMA directly, the §348 dec_ewma_ms pattern);
//   - the per-stream miss rate: CompositionHook::stream_expert_stats hands back the stream's
//     CUMULATIVE per-bind hit/look counters, so each window observes the delta against the slot's
//     previous snapshot and the miss rate is (delta_look - delta_hit) / delta_look.  The fold itself
//     happens inside the drafter adapter through note_window_telemetry (the ngram/hybrid per-stream
//     state, alpha 0.25 - one EWMA family).  A stream that looked nothing up observes nothing; a
//     snapshot that went BACKWARDS re-seeds (a fresh bind on a reused slot never diffs against the
//     previous request's counters).  Rows of one window may repeat a stream - the delta law makes the
//     repeat a no-op (delta 0), so no per-window container is needed.
// Inert with SpecPilot off: the miss EWMA exists only to feed the SpecPilot miss gate.
void sp_note_window_telemetry(Engine& E, const std::vector<CompositionHook::WindowRow>& wrows) {
    if (!E.specpilot || !E.drafter || wrows.empty()) return;
    const CompositionHook::Stats& hs = E.hook.stats();
    if (!E.sp_pool_ms_seen) { E.sp_pool_ms_seen = true; E.sp_pool_ms_prev = hs.ms_pool; }
    const double dms = hs.ms_pool - E.sp_pool_ms_prev;
    E.sp_pool_ms_prev = hs.ms_pool;
    if (dms > 0.0) {
        const double per_row = dms / (double) wrows.size();
        E.sp_pool_ms_per_row_ewma = E.sp_pool_ms_per_row_ewma > 0.0
            ? 0.75 * E.sp_pool_ms_per_row_ewma + 0.25 * per_row : per_row;
    }
    for (const auto& w : wrows) {
        int64_t hit = 0, look = 0;
        if (!E.hook.stream_expert_stats(w.stream_id, hit, look)) continue;
        Slot& r = E.slots[(size_t) w.stream_id];
        const int64_t dlook = look - r.sp_miss_prev_look;
        const int64_t dhit = hit - r.sp_miss_prev_hit;
        const bool fresh = r.sp_miss_prev_look < 0;
        r.sp_miss_prev_hit = hit;
        r.sp_miss_prev_look = look;
        if (fresh || dlook <= 0 || dhit < 0) continue;   // seed / no lookup / counters went backwards
        const double miss_rate = (double) (dlook - dhit) / (double) dlook;
        E.drafter->note_window_telemetry(w.stream_id, miss_rate, E.sp_pool_ms_per_row_ewma);
    }
}

// §345 M4-3B: one multi-stream speculative window under SpecPilot.  Every decoding stream owns its own
// drafter ring - since §v0.3.3 Stage A 3a-c the ring comes from the E.sp_rings LRU mapper (pool ring,
// never the slot id), the allocator hands out the shared T budget (canonical descending-k_i
// row order - load-bearing for the §344 spec-graph key collapse), and the window carries each stream's
// anchor row plus its k_i draft rows.  Returns 1 = a window ran, 0 = the allocator declined (all k_i
// zero: the standard path runs this window), -1 = error (E.err set; the caller ends the window).
int run_spec_window_multi(Engine& E) {
    std::vector<Slot*> act;
    // §347 M3-1: a co_hold slot owes no rows to any window until its BGEN adopts; it never rides a spec window.
    // §347 round 4: a deferred slot (finishing-peer guard) likewise owes no rows until the peers land.
    // v0.4.0 M13-A Lane 2: a slot that just yielded an interleave slice owes no rows either - its next rows are the
    // next bulk slice, and letting it into a drafted window would put a mid-prompt stream inside a plan built for
    // pure decoding (the pure_decode bar below is what keeps that invariant shipped; this guard keeps it true while
    // the lever is on).
    for (auto& r : E.slots)
        if (r.active && !r.co_hold && !r.bulk_yielded && !co_deferred(E, r) && r.pos < (int64_t) r.toks.size())
            act.push_back(&r);
    const int C = (int) act.size();
    if (C < 2 || C > 4) return 0;
    if (!E.drafter || !E.spec_sched) return 0;
    const TapSpec ts = E.drafter->taps();
    const bool token_only = ts.token_only();
    const int nd_max = ts.max_draft_tokens > 0 ? (int) std::min<int64_t>(ts.max_draft_tokens, 7) : 7;
    const double sp_sreq = E.spec_sched->sreq(C);
    int32_t dset[4][7];
    double prob[4][7];
    int avail[4] = {0, 0, 0, 0};
    // Collect any in-flight overlap round first before launching fresh rounds.
    for (int i = 0; i < C; ++i) {
        if (!(E.df_inflight && E.df_inflight_slot == act[i]->id)) continue;
        E.df_inflight = false; E.df_inflight_slot = -1;
        std::string derr;
        int32_t d[7]; float p[7];
        const double t0 = now_ms();
        const int64_t got = E.drafter->draft_finish(act[i]->id, d, p, 7, derr);
        E.df_ms += now_ms() - t0;
        if (got >= 0) {
            int a = 0;
            const int lim = (int) std::min<int64_t>(got, nd_max);
            for (int m = 0; m < lim; ++m) {
                if (d[m] < 0) break;
                dset[i][a] = d[m]; prob[i][a] = (double) p[m]; ++a;
            }
            avail[i] = a;
            if (a > 0 && prob[i][0] < sp_sreq) act[i]->sp_cool = 8;
        } else {
            std::fprintf(stderr, "v2 draft: multi collect failed: %s\n", derr.c_str());
        }
    }
    for (int i = 0; i < C; ++i) {
        Slot& r = *act[i];
        // §v0.3.3 Stage A 3a-c: the dynamic ring - the mapper hands this stream the pool ring it holds
        // (or the least-recently-used one), never its slot id.  Idempotent within the round: the Fix B
        // kick below re-asks the same mapper and rides the same ring.
        const int ring = sp_claim_ring(E, r);
        if (!r.df_started) df_begin(E, r, ring);
        if (r.df_taps_ready) {
            // v0.3.5 Lane 2 (V2-5): same law as in df_draft's prompt-tap feed.
            sync_drafter_mrope(E, r);
            if (!token_only) {
                if (cudaStreamSynchronize(E.ex.stream()) != cudaSuccess) { E.err = "ex sync before tap feed"; return -1; }
                std::string ferr;
                if (!E.drafter->on_prefill_taps(r.id, r.toks.data() + r.df_taps_first, r.df_taps_rows,
                                                r.df_taps_first, r.df_host_taps, ferr, ring))
                    std::fprintf(stderr, "v2 draft: prompt tap feed failed: %s\n", ferr.c_str());
            }
            r.df_taps_ready = false;
            if (r.df_host_taps) { cudaFreeHost(r.df_host_taps); r.df_host_taps = nullptr; }
        }
        std::string derr;
        const double t0 = now_ms();
        int64_t got = -1;
        int32_t d[7]; float p[7];
        if (avail[i] > 0) {
            // the pre-pass already collected this stream's in-flight round into dset/prob
        } else if (r.sp_cool > 0) {
            --r.sp_cool;
            ++E.sp_skips;
            if (!token_only && r.df_src_n >= 1 && r.df_src_row >= 0 && r.df_src_pos >= 0 &&
                r.df_src_pos + r.df_src_n == r.pos && r.df_src_pos + r.df_src_n <= (int64_t) r.toks.size()) {
                if (!E.drafter->on_window_context(r.id, (const void*) E.hook.tap_row((size_t) r.df_src_row),
                                                  r.toks.data() + r.df_src_pos, r.df_src_n, r.df_src_pos, derr, ring))
                    std::fprintf(stderr, "v2 draft: cooldown feed failed: %s\n", derr.c_str());
                r.df_src_row = -1; r.df_src_n = 0; r.df_src_pos = -1;
            }
        } else if (E.sp_miss_gate && r.sp_miss_cool > 0) {
            // §v0.3.3 Stage A 3b: the miss cooldown - this stream's EXTENSION is suppressed for the
            // cooldown's remaining windows (the sp_cool pattern: no fresh draft_launch, the committed
            // rows still feed the ring through context, the anchor row still rides the window).  0 B
            // VRAM, 0 extra GPU sync; modulates draft length k only (I1).  sp_cool keeps precedence -
            // it is the older, confidence-ruled mechanism and both suppress the same launch.
            --r.sp_miss_cool;
            ++E.sp_miss_skips;
            if (!token_only && r.df_src_n >= 1 && r.df_src_row >= 0 && r.df_src_pos >= 0 &&
                r.df_src_pos + r.df_src_n == r.pos && r.df_src_pos + r.df_src_n <= (int64_t) r.toks.size()) {
                if (!E.drafter->on_window_context(r.id, (const void*) E.hook.tap_row((size_t) r.df_src_row),
                                                  r.toks.data() + r.df_src_pos, r.df_src_n, r.df_src_pos, derr, ring))
                    std::fprintf(stderr, "v2 draft: miss-cooldown feed failed: %s\n", derr.c_str());
                r.df_src_row = -1; r.df_src_n = 0; r.df_src_pos = -1;
            }
        } else if ((token_only || (r.df_src_n >= 1 && r.df_src_row >= 0 && r.df_src_pos + r.df_src_n == r.pos)) &&
                   r.pos + 8 < E.o.max_context) {
            DraftLaunchInput in;
            in.dev_tap_row = token_only ? nullptr : (const void*) E.hook.tap_row((size_t) r.df_src_row);
            in.n_new = token_only ? 1 : r.df_src_n;
            in.pos0 = token_only ? r.pos : r.df_src_pos;
            in.anchor_token = r.toks[(size_t) r.pos];
            in.max_draft = nd_max;
            in.ring = ring;
            in.device_stream = (void*) E.ex.stream();
            fill_draft_sampling(in, r);
            if (E.drafter->draft_launch(r.id, in, derr)) {
                ++E.df_launches; ++E.sp_launches;
                got = E.drafter->draft_finish(r.id, d, p, 7, derr);
                if (got < 0) std::fprintf(stderr, "v2 draft: multi finish failed: %s\n", derr.c_str());
            } else {
                std::fprintf(stderr, "v2 draft: multi launch failed: %s\n", derr.c_str());
            }
            const double dt = now_ms() - t0;
            E.df_ms += dt;
            E.spec_sched->note_draft_ms(true, dt);
        }
        if (got >= 0) {
            int a = 0;
            const int lim = (int) std::min<int64_t>(got, nd_max);
            for (int m = 0; m < lim; ++m) {
                if (d[m] < 0) break;
                dset[i][a] = d[m]; prob[i][a] = (double) p[m]; ++a;
            }
            avail[i] = a;
            if (a > 0 && prob[i][0] < sp_sreq) r.sp_cool = 8;
        }
    }
    const int T_cap = std::min(E.spec_sched->max_t(), 8);
    const int kmax = hydragen::specpilot_kmax(C, T_cap);
    int cap_rows[4], avail_rows[4];
    for (int i = 0; i < C; ++i) {
        Slot& r = *act[i];
        int cap = kmax;
        const int64_t into = r.pos % E.geo.page_tokens;
        if (into != 0) cap = std::min(cap, (int) (E.geo.page_tokens - into));
        cap = std::min(cap, (int) std::min<int64_t>(8, r.max_new - r.produced));
        cap = std::min(cap, (int) std::min<int64_t>(8, E.o.max_context - r.pos - 8));
        cap_rows[i] = std::max(cap, 1);
        avail_rows[i] = avail[i] + 1;
    }
    // §v0.3.3 Stage A 3b: the S2-MoE lossless miss gate.  Armed only when SpecPilot is on AND
    // HG_SPECPILOT_MISS_GATE is not =0 (boot-read, banner-printed): a stream whose miss EWMA crossed
    // kSpecPilotMissThreshold gets its cap_rows clamped (at most ONE draft row this window) and a miss
    // cooldown (extension suppressed for kSpecPilotMissCoolWindows windows, the sp_cool pattern), and
    // every stream's marginal row cost is inflated by its miss EWMA (dW_eff = dW * dW_scale, the
    // 9-argument specpilot_allocate overload).  A cold/clean stream scales at exactly 1.0, so the
    // gate changes a plan only on miss evidence; with the gate off (or SpecPilot off) this block never
    // runs and the plan below is today's bit-identically.  0 B VRAM, 0 extra GPU sync - the miss EWMA
    // is folded from host-side tier counters (sp_note_window_telemetry), and I1 holds: this modulates
    // k, cap_rows and cooldown state only - never verification, sampling, or the tap path.
    double dW_scale[4] = {1.0, 1.0, 1.0, 1.0};
    if (E.sp_miss_gate) {
        bool gated = false;
        for (int i = 0; i < C; ++i) {
            const double m = E.drafter->stream_miss_ewma(act[i]->id);
            dW_scale[i] = hydragen::specpilot_miss_scale(m);
            if (m > hydragen::kSpecPilotMissThreshold) {
                cap_rows[i] = std::min(cap_rows[i], 2);   // a high-miss stream never grows past one draft row
                if (act[i]->sp_miss_cool <= 0) {
                    act[i]->sp_miss_cool = hydragen::kSpecPilotMissCoolWindows;
                    ++E.sp_miss_cooled;
                }
                gated = true;
            }
        }
        if (gated) ++E.sp_miss_gate_windows;
    }
    if (E.sp_sched) E.sp_sched->set_miss_scale(dW_scale);
    double prob_plan[4][7] = {};
    for (int i = 0; i < C; ++i) {
        for (int j = 0; j < avail[i]; ++j)
            prob_plan[i][j] = E.conf_tuner.enabled() ? (double) E.conf_tuner.calibrate_prob((float) prob[i][j]) : prob[i][j];
    }
    const hydragen::SpecPilotPlan pl = E.spec_sched->plan_multi(C, prob_plan, avail_rows, cap_rows);
    if (pl.T <= C) {
        for (int i = 0; i < C; ++i) {
            if (avail[i] > 0) {
                const int r_ring = E.sp_rings.ring_of(act[i]->id);
                E.drafter->on_commit_rollback(act[i]->id, 0, 0, nullptr, 0, 0, r_ring >= 0 ? r_ring : 0);
            }
        }
        return 0;   // every stream disabled (k_i=1): the standard path runs this window
    }
    int dk[4];                                                 // drafts per stream = rows - 1
    for (int i = 0; i < C; ++i) dk[i] = pl.k[i] - 1;
    // conc_max recording, exactly as the standard path does, so wave bucketing sees these windows.
    for (auto* rp : act) if (rp->conc_max < (int64_t) C) rp->conc_max = C;
    // ---- front page work per stream: the exact standard-path sequence (seal_pages + ck_save at a fresh
    // boundary, claim_page with the checkpoint-eviction retry, push_tables on claim).  The page-edge cap
    // above guarantees the boundary arrives as the run's first cell, so this mirrors the k == 0 law.
    for (int oi = 0; oi < C; ++oi) {
        Slot& r = *act[pl.order[oi]];
        const int64_t pos0 = r.pos;
        if (pos0 % E.geo.page_tokens == 0) {
            const int64_t logical = pos0 / E.geo.page_tokens - 1;
            if (pos0 > 0 && (int64_t) r.keys.size() <= logical) {
                seal_pages(E, r, logical);
                if (!no_window_save()) ck_save(E, r, "window");
            }
            // §353 M2-B BasinKV: the decode spill point (see run_spec_window).  The window's own push_tables
            // below publishes the host encoding, and the spill runs on this lane before claim_page.
            basin_spill(E, r);
            bool got = claim_page(E, r);
            for (int stage = 1; !got && stage <= 3; ++stage) {
                if (reclaim_kv_on_pressure(E, &r, stage))
                    got = claim_page(E, r);
            }
            if (!got) {
                emit_slot_err(E, r, "OVERLOADED the pool refused a KV page");
                return -1;
            }
            if (!push_tables(E, r)) { emit_slot_err(E, r, "tables: %s", E.err.c_str()); return -1; }
        }
    }
    // ---- rows in CANONICAL descending-k_i order (load-bearing: the §344 spec-graph key names the
    // per-row group id by first appearance, so the C! row permutations of one k-multiset must collapse
    // to one key).
    const double f3_spec_t0 = now_ms();
    std::vector<CompositionHook::WindowRow> wrows;
    std::vector<StepRow> srows;
    int row_of[4];
    wrows.reserve((size_t) pl.T); srows.reserve((size_t) C);
    for (int oi = 0; oi < C; ++oi) {
        const int i = pl.order[oi];
        Slot& r = *act[i];
        const int64_t pos0 = r.pos;
        const int k = dk[i];
        row_of[i] = (int) wrows.size();
        const bool loop_bypass = E.loop_adapter_on && r.loop_passes == 1;
        const int32_t loop_end_id = E.loop_adapter_on ? E.loop_adapter.think_end_id() : -1;
        bool loop_seen = E.loop_adapter_on && !loop_bypass &&
                         slot_seen_end_think_before(r, pos0, loop_end_id);
        CompositionHook::WindowRow w;
        w.stream_id = r.id; w.token = r.toks[(size_t) pos0]; w.pos = pos0; w.first = (pos0 == 0);
        w.need_logits = true; w.speculative = (k >= 1);
        if (E.loop_adapter_on) {
            if (loop_bypass) w.loop_flag = -1.0f;
            else {
                loop_seen = loop_seen || ((int32_t) w.token == loop_end_id);
                w.loop_flag = loop_seen ? 1.0f : 0.0f;
            }
        }
        wrows.push_back(w);
        for (int j = 0; j < k; ++j) {
            CompositionHook::WindowRow dr;
            dr.stream_id = r.id; dr.token = dset[i][j]; dr.pos = pos0 + j + 1; dr.first = false;
            dr.need_logits = true; dr.speculative = true;
            if (E.loop_adapter_on) {
                if (loop_bypass) dr.loop_flag = -1.0f;
                else {
                    loop_seen = loop_seen || ((int32_t) dr.token == loop_end_id);
                    dr.loop_flag = loop_seen ? 1.0f : 0.0f;
                }
            }
            wrows.push_back(dr);
        }
        StepRow sr; sr.stream_id = r.id; sr.tokens = k + 1; sr.prefix_cells = pos0; sr.decode = true;
        srows.push_back(sr);
    }
    auto emit_multi_err = [&](const char* fmt, const char* msg) {
        Slot* target = act[pl.order[0]];
        for (Slot* s : act) if (s->solo || !s->admission_done) { target = s; break; }
        emit_slot_err(E, *target, fmt, msg);
    };
    if (!E.hook.begin_window(wrows, E.ex.stream(), E.err)) { emit_multi_err("begin_window: %s", E.err.c_str()); return -1; }
    StepBatch batch; batch.rows = srows;
    WideBatchExecutor::Stats st;
    if (!E.ex.run(batch, StreamDeviceTable{}, st, E.err)) { emit_multi_err("run: %s", E.err.c_str()); return -1; }
    if (!E.hook.finish_window(wrows, E.ex.stream(), E.err)) { emit_multi_err("finish_window: %s", E.err.c_str()); return -1; }
    if (cudaStreamSynchronize(E.ex.stream()) != cudaSuccess) { E.err = "ex sync"; return -1; }
    // v0.2.1 Phase 1b F3: mirror run_window's 1/C fleet_decode_ms credit for multi-slot speculative windows.
    {
        const double f3_spec_ms = now_ms() - f3_spec_t0;
        if (f3_spec_ms > 0.0 && C > 0) {
            int n_dec = 0;
            for (int oi = 0; oi < C; ++oi)
                if (act[pl.order[oi]]->active && act[pl.order[oi]]->admission_done) ++n_dec;
            if (n_dec > 0) {
                const double share_ms = f3_spec_ms / (double) n_dec;
                for (int oi = 0; oi < C; ++oi) {
                    Slot& sr = *act[pl.order[oi]];
                    if (sr.active && sr.admission_done) sr.fleet_decode_ms += share_ms;
                }
            }
        }
    }
    ++E.windows;
    E.rows_total += (int64_t) wrows.size();
    E.ms_window_sum += st.ms_window;
    if (E.sla_max_ms > 0.0 || E.admit_min_tier_mib > 0)     // §348: the admit EWMA (inert when unset)
        E.dec_ewma_ms = E.dec_ewma_ms > 0.0 ? 0.75 * E.dec_ewma_ms + 0.25 * st.ms_window : st.ms_window;
    E.spec_sched->note_window(C, (int) wrows.size(), st.ms_window);
    ++E.sp_multi_win;
    sp_note_window_telemetry(E, wrows);   // §v0.3.3 Stage A 3b: the miss gate's telemetry fold
    update_decode_hit_ewma(E);
    // ---- verify per stream, in canonical order: read each row's OWN logits and sample with the slot's
    // own sampler and rng - the exact k=1 sampler - so the emitted sequence follows the target model's
    // distribution at every temperature and stays seed-reproducible against the k=1 arm.
    const int64_t n_vocab = E.rg.vocab_size;
    std::vector<float> row((size_t) n_vocab), first_row;
    // §346 M4-4A: the GPU Top-64 posture of the parity instrument - the first row's pairs, when the lever is on.
    const bool gtopk = E.hook.gpu_topk_enabled();
    float first_val[64]; int32_t first_id[64];
    int win_acc = 0;
    for (int oi = 0; oi < C; ++oi) {
        const int i = pl.order[oi];
        Slot& r = *act[i];
        const int64_t pos0 = r.pos;
        const int k = dk[i];
        const int base = row_of[i];
        r.df_last_kd = k;
        for (int j = 0; j < 8; ++j) r.df_last_probs[j] = (j < k && j < 7) ? (float) prob[i][j] : 0.0f;
        std::vector<int32_t> emitted;
        std::vector<int32_t> greedy_ids;
        emitted.reserve((size_t) k + 1);
        if (E.tap_rec_on && r.tap_record_turn) greedy_ids.reserve((size_t) k + 1);
        const bool spec_sample = (r.temperature > 0.0) && hg_spec_sampling_on();
        int n_keep = k + 1;
        for (int j = 0; j <= k; ++j) {
            const float* lg = E.hook.logits_row((size_t) base + j);
            const float* tv = gtopk ? E.hook.topk_val_row((size_t) base + j) : nullptr;
            const int32_t* ti = gtopk ? E.hook.topk_id_row((size_t) base + j) : nullptr;
            if (gtopk) { if (!tv || !ti) { E.err = "spec window logits row missing"; return -1; } }
            else if (!lg) { E.err = "spec window logits row missing"; return -1; }
            const double tl0 = now_ms();
            int32_t t;
            bool accepted = false;
            if (gtopk) {
                if (j == 0) { std::memcpy(first_val, tv, sizeof first_val); std::memcpy(first_id, ti, sizeof first_id); }
                if (spec_sample && j < k) {
                    int32_t pids[64];
                    double pprobs[64];
                    const int np = build_target_dist_topk64(tv, ti, r.temperature, r.top_k, r.top_p, pids, pprobs);
                    const DraftStepDist* qd = E.drafter ? E.drafter->step_dist(r.id, j) : nullptr;
                    t = verify_spec_step(pids, pprobs, np, dset[i][j], qd, r.rng, accepted);
                } else {
                    t = sample_row_topk64(tv, ti, r, r.rng);
                    accepted = (j < k && t == dset[i][j]);
                }
                E.ms_logits_sum += now_ms() - tl0;   // §346: the actual post-sync topk-read + sample time
            } else {
                cudaMemcpy(row.data(), lg, (size_t) n_vocab * 4, cudaMemcpyDeviceToHost);
                E.ms_logits_sum += now_ms() - tl0;
                if (j == 0) first_row = row;
                if (spec_sample && j < k) {
                    int32_t pids[64];
                    double pprobs[64];
                    const int np = build_target_dist_full(row.data(), n_vocab, r.temperature, r.top_k, r.top_p, pids, pprobs);
                    const DraftStepDist* qd = E.drafter ? E.drafter->step_dist(r.id, j) : nullptr;
                    t = verify_spec_step(pids, pprobs, np, dset[i][j], qd, r.rng, accepted);
                } else {
                    t = sample_row(row.data(), n_vocab, r, r.rng);
                    accepted = (j < k && t == dset[i][j]);
                }
            }
            emitted.push_back(t);
            if (E.tap_rec_on && r.tap_record_turn)
                greedy_ids.push_back(gtopk ? ti[0] : (r.temperature <= 0.0 ? t : argmax_row(row.data(), n_vocab)));
            n_keep = j + 1;
            if (j < k && !accepted) break;
            if (std::find(E.eos_ids.begin(), E.eos_ids.end(), t) != E.eos_ids.end() && !r.ignore_eos) break;
            if (r.produced + (int64_t) emitted.size() >= r.max_new) break;
        }
        if (E.tap_rec_on && r.tap_record_turn)
            record_verified_window_taps(E, E.hook, r, base, pos0, n_keep, emitted.data(), greedy_ids.data(), true);
        const bool eos = std::find(E.eos_ids.begin(), E.eos_ids.end(), emitted.back()) != E.eos_ids.end();
        // M11-C: reconcile drafter transcript/commit state BEFORE Fix B overlap draft_launch (pure CPU, 0 sync).
        const int ring = sp_claim_ring(E, r);
        E.drafter->on_commit_rollback(r.id, k, k >= 1 ? (n_keep - 1) : 0, emitted.data(),
                                      (int64_t) emitted.size(), pos0 + 1, ring);
        // Overlap the NEXT round for the last continuing stream only (one mapped output buffer): kick it
        // on cs_ before the commit/flush below, exactly as the solo Fix B kick does.  Its taps (this
        // window's rows base..base+n_keep-1) are device-synced above.  §v0.3.3 Stage A 3b: a stream in
        // miss cooldown gets no kick either - the cooldown suppresses the extension, launch or async.
        const bool cont = !eos && !r.stop_req &&
                          r.produced + (int64_t) emitted.size() < r.max_new;
        if (ts.supports_async_overlap && cont && oi == C - 1 && r.sp_cool <= 0 && r.sp_miss_cool <= 0 &&
            r.produced + (int64_t) emitted.size() + 1 < r.max_new &&
            pos0 + n_keep + 8 < E.o.max_context) {
            std::string derr;
            DraftLaunchInput kin;
            kin.dev_tap_row = (const void*) E.hook.tap_row((size_t) base);
            kin.n_new = n_keep;
            kin.pos0 = pos0;
            kin.anchor_token = emitted.back();
            kin.max_draft = nd_max;
            // v0.3.3 Stage A 3a-c: reuse the ring resolved above (never the slot id).
            kin.ring = ring;
            kin.device_stream = (void*) E.ex.stream();
            fill_draft_sampling(kin, r);
            if (E.drafter->draft_launch(r.id, kin, derr)) {
                ++E.df_launches; ++E.sp_launches;
                E.df_inflight = true; E.df_inflight_slot = r.id;
            } else {
                std::fprintf(stderr, "v2 draft: multi kick failed: %s\n", derr.c_str());
            }
        }
        if (k >= 1) {
            if (!E.hook.commit_speculative((int64_t) r.id, n_keep, E.ex.stream(), E.err)) {
                emit_slot_err(E, r, "commit_speculative: %s", E.err.c_str()); return -1;
            }
        }
        if (k >= 1) {
            ++E.df_rounds; E.df_proposed += k; E.df_accepted += n_keep;
            r.df_offered += k; r.df_taken += n_keep - 1;
            ++E.sp_multi_rounds; E.sp_multi_proposed += k; E.sp_multi_accepted += n_keep;
            E.spec_sched->note_round_result(k, n_keep - 1, st.ms_window);
            if (E.conf_tuner.enabled()) {
                E.conf_tuner.note_verify(r.df_last_probs, k, n_keep - 1);
                double w1 = 0.0, w2 = 0.0;
                if (E.sp_sched) {
                    w1 = E.sp_sched->W_solo()[1];
                    double min_dw = E.sp_sched->W_solo()[2] - w1;
                    for (int t = 3; t <= 6; ++t) {
                        const double wt = E.sp_sched->W_solo()[t];
                        if (wt > w1) min_dw = std::min(min_dw, (wt - w1) / (double) (t - 1));
                    }
                    const double max_dw = (0.08 + 1.60 * (1.0 - E.decode_hit_ewma)) * std::max(1.0, w1);
                    w2 = w1 + std::clamp(min_dw, 0.5, std::max(0.5, max_dw));
                }
                if (E.conf_tuner.maybe_recalibrate(w1, w2)) {
                    // Single-objective calibrated control: probability calibration runs solely through
                    // calibrate_prob(p[j]); do not double-gate via cumulative confidence push.
                    if (E.spec_sched) E.spec_sched->set_min_conf(0.0f);
                    if (E.drafter) E.drafter->set_draft_conf(0.0f);
                }
            }
        }
        win_acc += (k >= 1) ? (n_keep - 1) : 0;
        r.pos = pos0 + n_keep;
        r.df_src_row = base; r.df_src_n = n_keep; r.df_src_pos = pos0;
        // Emit, in order, exactly the k=1 protocol.
        for (size_t j = 0; j < emitted.size(); ++j) {
            const int32_t best = emitted[j];
            const int64_t fed = pos0 + (int64_t) j;
            ++r.produced;
            if (r.produced == 1) {
                if (gtopk) log_logit_topk(r, first_val, first_id, 64, best);   // §346: straight from the top-64
                else log_logit_topk(r, first_row.data(), n_vocab, best);
            }
            if ((r.produced == 1 || (E.o.res_cadence_auto && r.produced == 4)) && E.o.res_break_swaps >= 0) E.hook.residency_break(E.o.res_break_swaps);
            const bool eos_t = std::find(E.eos_ids.begin(), E.eos_ids.end(), best) != E.eos_ids.end();
            if (v2_trace()) {
                std::fprintf(stderr, "trace out %s: slot=%d tok=%d fed=%lld produced=%lld specm\n",
                             r.solo ? "T" : "BT", r.id, (int) best, (long long) fed, (long long) r.produced);
                std::fflush(stderr);
            }
            if (r.solo || !r.admission_done) std::printf("T %d\n", (int) best);
            else std::printf("BT %d %d\n", r.id, (int) best);
            std::fflush(stdout);
            if (eos_t && !r.ignore_eos) { log_eos_stop(r, best, fed); end_slot(E, r, "stop"); break; }
            if (r.produced >= r.max_new) { end_slot(E, r, "length"); break; }
            if (r.stop_req) { end_slot(E, r, "cancel"); break; }
            r.toks.push_back(best);
            if (!r.cache_toks.empty()) r.cache_toks.push_back(best);   // v0.3.5 Lane 2 (V2-6): key view length sync
        }
    }
    if (E.sp_xover.enabled() && C > 0) {
        const double acc_per_stream = (double) win_acc / (double) C;
        E.sp_xover.note_specpilot_multi(C, acc_per_stream, st.ms_window);
        const double w_multi_est = E.sp_sched ? E.sp_sched->W_multi()[std::min<int>((int) wrows.size(), 8)] : st.ms_window;
        const int prev_min_t = E.pp_min_t;
        E.sp_xover.evaluate(C, w_multi_est);
        if (E.sp_xover.effective_min_t() != prev_min_t)
            E.pp_min_t = E.sp_xover.effective_min_t();
    }
    return 1;
}

// ------------------------------------------------------------------ the window
// §351 (351 M5-A2): the 2-lane graphed ping-pong, the 350 probe's proven lane loop (core_test
// lanes_pingpong) lifted into serve.  One host thread walks the two lanes layer by layer: lane A on
// E.ex.stream() through E.hook, lane B on pp_stream_b_ through E.hook_b, each lane's CPU-miss pool forked
// onto its own side stream with the shipped ev_join/ev_fetch event pair, and a cudaStreamQuery flush after
// every execute so the queued work is actually IN the driver before the thread walks over to the other
// lane - that flush is what makes the two lanes overlap instead of the host serializing them.  Reached only
// when the engage law in run_window says so; with HG_PINGPONG unset this function never runs and
// the shipped window below is byte-identical (law #4402).
//
// Two laws from 350 ride here verbatim:
//   CAPTURE SAFETY - cudaStreamBeginCapture for a (T, layer) key runs inside execute() at layer 0.  If
//   either lane lacks its captured key for its width, this ONE window runs serially (lane A whole, sync,
//   then lane B whole, sync) so no two captures ever overlap across streams; the next window ping-pongs.
//   RESIDENCY ORDERING - hook A owns the tier's single ResidencyService, and its finish_window is where the
//   epoch moves expert slots.  Lane B finishes FIRST and its stream records pp_ev_b_done_, and E.ex.stream()
//   waits on that event BEFORE hook A's finish_window: the epoch cannot move slots while stream B still has
//   queued kernels reading them.  The reverse order is the race single-owner residency exists to kill.
bool run_window_pingpong(Engine& E, const std::vector<CompositionHook::WindowRow>& wrows,
                         size_t nA, double& ms_out) {
    const double t0 = now_ms();
    const int L = (int) E.n_visits;
    const std::vector<CompositionHook::WindowRow> rowsA(wrows.begin(),
                                                        wrows.begin() + (std::ptrdiff_t) nA);
    const std::vector<CompositionHook::WindowRow> rowsB(wrows.begin() + (std::ptrdiff_t) nA,
                                                        wrows.end());
    const size_t nB = rowsB.size();
    const StreamDeviceTable tbl{};   // the paged path reads the per-stream tables, not this one
    const cudaStream_t sA = E.ex.stream(), sB = E.pp_stream_b_;
    // M10-A: async update_pages runs on sA; order sB behind any pending page-table upload without host sync.
    if (cudaEvent_t tev = E.hook.table_upload_event()) cudaStreamWaitEvent(sB, tev, 0);

    if (!E.hook.graph_ready((int) nA) || !E.hook_b.graph_ready((int) nB)) {
        // One serial warmup/capture window.  Lane A captures its (nA, layer) keys on stream A, then lane B
        // captures its (nB, layer) keys on stream B, never at the same time.
        ++E.pp_capture_serial;
        if (!E.hook.begin_window(rowsA, sA, E.err)) {
            std::fprintf(stderr, "ERR pp begin_window A: %s\n", E.err.c_str()); return false; }
        for (int l = 0; l < L; ++l) {
            E.hook.execute(l, tbl, sA);
            if (!E.hook.all_resident(l)) {
                cudaEventRecord(E.pp_ev_join_a_, sA);
                cudaStreamWaitEvent(E.pp_side_a_, E.pp_ev_join_a_, 0);
                E.hook.fetch(l, tbl, E.pp_side_a_);
                cudaEventRecord(E.pp_ev_fetch_a_, E.pp_side_a_);
                cudaStreamWaitEvent(sA, E.pp_ev_fetch_a_, 0);
            }
        }
        if (!E.hook.finish_window(rowsA, sA, E.err)) {
            std::fprintf(stderr, "ERR pp finish_window A: %s\n", E.err.c_str()); return false; }
        if (cudaStreamSynchronize(sA) != cudaSuccess) { std::fprintf(stderr, "ERR pp sync A\n"); return false; }
        if (E.hook.residency_async_pending()) {
            std::string derr;
            if (!E.hook.drain_residency_async(derr)) {
                std::fprintf(stderr, "ERR pp drain_residency_async: %s\n", derr.c_str()); return false;
            }
        }
        {
            const auto& hs_s = E.hook.stats();
            if (hs_s.res_epochs != E.pp_last_epochs || hs_s.res_swaps != E.pp_last_swaps) {
                E.hook_b.refresh_residency(); ++E.pp_res_refreshes;
                E.pp_last_epochs = hs_s.res_epochs; E.pp_last_swaps = hs_s.res_swaps;
            }
        }
        if (!E.hook_b.begin_window(rowsB, sB, E.err)) {
            std::fprintf(stderr, "ERR pp begin_window B: %s\n", E.err.c_str()); return false; }
        for (int l = 0; l < L; ++l) {
            E.hook_b.execute(l, tbl, sB);
            if (!E.hook_b.all_resident(l)) {
                cudaEventRecord(E.pp_ev_join_b_, sB);
                cudaStreamWaitEvent(E.pp_side_b_, E.pp_ev_join_b_, 0);
                E.hook_b.fetch(l, tbl, E.pp_side_b_);
                cudaEventRecord(E.pp_ev_fetch_b_, E.pp_side_b_);
                cudaStreamWaitEvent(sB, E.pp_ev_fetch_b_, 0);
            }
        }
        if (!E.hook_b.finish_window(rowsB, sB, E.err)) {
            std::fprintf(stderr, "ERR pp finish_window B: %s\n", E.err.c_str()); return false; }
        if (cudaStreamSynchronize(sB) != cudaSuccess) { std::fprintf(stderr, "ERR pp sync B\n"); return false; }
    } else {
        // The ping-pong itself: both begin_window calls first (they upload per-window state and gather the
        // indexer on their own streams), then the layer-by-layer interleave.
        const bool res_published = E.hook.residency_async_pending();
        if (!E.hook.begin_window(rowsA, sA, E.err)) {
            std::fprintf(stderr, "ERR pp begin_window A: %s\n", E.err.c_str()); return false; }
        // (b) A's begin_window polls the async publish at its front: if a pending batch went in, the
        // incoming slots are now in the table and lane B's view must reload before it plans a single layer.
        // Also catch cross-mode epoch/swap drift (e.g., C=1..3 -> C>=4).
        const auto& hs_b = E.hook.stats();
        if ((res_published && !E.hook.residency_async_pending()) ||
            hs_b.res_epochs != E.pp_last_epochs || hs_b.res_swaps != E.pp_last_swaps) {
            E.hook_b.refresh_residency(); ++E.pp_res_refreshes;
            E.pp_last_epochs = hs_b.res_epochs; E.pp_last_swaps = hs_b.res_swaps;
        }
        if (!E.hook_b.begin_window(rowsB, sB, E.err)) {
            std::fprintf(stderr, "ERR pp begin_window B: %s\n", E.err.c_str()); return false; }
        E.hook.execute(0, tbl, sA);
        E.hook_b.execute(0, tbl, sB);
        hg_query_take(cudaStreamQuery(sA)); hg_query_take(cudaStreamQuery(sB));   // the capture law in code
        for (int l = 0; l < L; ++l) {
            if (!E.hook.all_resident(l)) {
                cudaEventRecord(E.pp_ev_join_a_, sA);
                cudaStreamWaitEvent(E.pp_side_a_, E.pp_ev_join_a_, 0);
                E.hook.fetch(l, tbl, E.pp_side_a_);
                cudaEventRecord(E.pp_ev_fetch_a_, E.pp_side_a_);
                cudaStreamWaitEvent(sA, E.pp_ev_fetch_a_, 0);
            }
            if (l + 1 < L) { E.hook.execute(l + 1, tbl, sA); hg_query_take(cudaStreamQuery(sA)); }
            if (!E.hook_b.all_resident(l)) {
                cudaEventRecord(E.pp_ev_join_b_, sB);
                cudaStreamWaitEvent(E.pp_side_b_, E.pp_ev_join_b_, 0);
                E.hook_b.fetch(l, tbl, E.pp_side_b_);
                cudaEventRecord(E.pp_ev_fetch_b_, E.pp_side_b_);
                cudaStreamWaitEvent(sB, E.pp_ev_fetch_b_, 0);
            }
            if (l + 1 < L) { E.hook_b.execute(l + 1, tbl, sB); hg_query_take(cudaStreamQuery(sB)); }
        }
        // The epilogue order is the residency law: B first, event, then A's epoch.
        if (!E.hook_b.finish_window(rowsB, sB, E.err)) {
            std::fprintf(stderr, "ERR pp finish_window B: %s\n", E.err.c_str()); return false; }
        cudaEventRecord(E.pp_ev_b_done_, sB);
        cudaStreamWaitEvent(sA, E.pp_ev_b_done_, 0);
        if (!E.hook.finish_window(rowsA, sA, E.err)) {
            std::fprintf(stderr, "ERR pp finish_window A: %s\n", E.err.c_str()); return false; }
        if (cudaStreamSynchronize(sA) != cudaSuccess) { std::fprintf(stderr, "ERR pp sync A\n"); return false; }
        // (a) A's finish_window is where the single ResidencyService fires its epoch (or launches a swap
        // batch): whenever the epoch/swaps counters moved or an async batch is in flight, lane B reloads.
        const auto& hs = E.hook.stats();
        const bool async_pend = E.hook.residency_async_pending();
        if (hs.res_epochs != E.pp_last_epochs || hs.res_swaps != E.pp_last_swaps || async_pend) {
            E.hook_b.refresh_residency(); ++E.pp_res_refreshes;
        }
        if (!async_pend) {
            E.pp_last_epochs = hs.res_epochs; E.pp_last_swaps = hs.res_swaps;
        }
    }
    if (E.hook.failed() || E.hook_b.failed()) {
        std::fprintf(stderr, "ERR pp hook: %s\n", E.hook.failed() ? E.hook.error().c_str()
                                                         : E.hook_b.error().c_str());
        return false;
    }
    ++E.pp_windows; E.pp_rows_a += (int64_t) nA; E.pp_rows_b += (int64_t) nB;
    ms_out = now_ms() - t0;
    return true;
}

// §351 (351 M5-A2): refresh point (c).  Anywhere the shipped loop mutates the tier outside a window -
// bulk_close restoring it, the VRAM guard shrinking it, the elastic grow-back growing it - the owner's
// residency map moved, and lane B's mirror must reload before it plans another layer.  Inert when the
// ping-pong is off (law #4402: hook_b_open is false, nothing happens).
void pp_refresh_b(Engine& E) {
    if (E.hook_b_open) { E.hook_b.refresh_residency(); ++E.pp_res_refreshes; }
}

bool run_window(Engine& E) {
    {
        int c_active = 0;
        for (const auto& s : E.slots)
            if (s.active && !s.co_hold) ++c_active;
        if (c_active < 1) c_active = 1;
        E.hook.set_active_concurrency(c_active);
        const bool ext_dma = !E.pending_basin_spills.empty() ||
                             (E.async_warmup_on && !E.mc.warmup_complete());
        E.hook.set_external_pcie_busy(ext_dma);
    }
    reap_basin_spills(E, false);
    {
        bool any_first_decode = false;
        for (const auto& s : E.slots) {
            if (s.active && !s.co_hold && !s.bulk_yielded &&
                s.pos >= s.prompt_tokens - 1 && s.produced <= 1) {
                any_first_decode = true;
                break;
            }
        }
        if (any_first_decode) {
            ck_drain_res(E, "pre_decode");
            pp_refresh_b(E);
        }
    }
    // §v0.3.3 Stage A 3a-a (Architect ruling msg_735b365181ef): the SpecPilot / 2-lane ping-pong
    // concurrency-band split.  SpecPilot plans the band C = 1..sp_max_c; the ping-pong lane owns the
    // band above it.  sp_max_c is derived from the ping-pong threshold - pp_min_t - 1, capped at the
    // 4-stream multi ceiling - so with the shipped min_t = 4 SpecPilot owns C = 1..3 and C >= 4 hands
    // to ping-pong; with ping-pong unarmed (HG_PINGPONG off, or hook B never opened) SpecPilot keeps
    // the whole 1..4 band.  pp_min_t is clamped >= 2 (the Engine field above), so sp_max_c >= 1.
    // Pure arithmetic: with SpecPilot off, neither site below reads it differently than the shipped
    // clauses did (the engage test n > sp_max_c is implied by pingpong_engageable for every clamped
    // pp_min_t, and the spec-section sites only run under E.specpilot).
    const int sp_max_c = (E.pingpong && E.hook_b_open) ? std::min(4, E.pp_min_t - 1) : 4;
    // §v0.3.3 Stage A 3a-c: the mapper's recency clock - one tick per window, so a ring's LRU age is
    // the last window that used it.
    ++E.sp_ring_round;
    // §343 M4-2: C1 engage / C4 safe fallback, before any row is built.  A pure single-slot decode window
    // drafts; every other window shape runs the standard path, and the first such window after a drafted
    // run drops the ring epoch once so the next C1 turn starts clean (M4-3 moves the multi-stream rings).
    // v0.4.0 M13-A Lane 2 (Catch 1): the bulk_yielded term is what keeps this law alive under interleaving.  A
    // slot sitting mid-prompt flips pure_decode false, and with it the C = 1 engage below, the C = 2..sp_max_c
    // multi engage, and the drafter's ring state - so a 16k-token prompt sliced across a dozen ticks would cost
    // every decoding stream its drafting for the whole prompt.  A yielded slot is mid-prompt BY THE TIME-SHARE
    // LAW (its next cells belong to the next bulk slice), so it is not a stream this window is deciding for.
    if (E.draft_on) {
        int n_act = 0, only = -1;
        bool pure_decode = true;
        for (auto& r : E.slots)
            if (r.active && !r.co_hold && !r.bulk_yielded && r.pos < (int64_t) r.toks.size()) {
                ++n_act; only = r.id;
                if (r.pos < r.prompt_tokens) pure_decode = false;
            }
        // §343 M4-2b Point 2 (Architect, AMENDED): engage on n_act == 1 && pure_decode && r.conc_max <= 1.
        // conc_max is per-request (the recording loop below raises it on every window the request rides),
        // so a single-slot token before the second slot arrives is legitimately C1, and a request that ever
        // rode a multi-slot window never drafts again.  No wave-id heuristics.
        // §345 M4-3B: SpecPilot replaces the M4-3A C1-only latch and the invalidate-on-transition rule.
        // The pool mode follows the live width: one decoding stream rides the solo ring (ring 0, the
        // M4-3A geometry, byte-identical posture); two to four ride their own rings and share one T
        // budget.  A mode flip drains the overlap round, bumps every ring epoch (O(1), no GPU work) and
        // re-arms every turn.  (§v0.3.3 Stage A 3a amends this block, as re-ruled by msg_f617ff109b2f:
        // the multi band is capped at sp_max_c, the multi rings come from E.sp_rings, and the legacy
        // M4-2b conc_max <= 1 bar is dropped under SpecPilot so a stream that came back down to C = 1
        // re-enters plan_solo() - see the comments inside the branch below.)
        if (E.specpilot && E.drafter) {
            // §v0.3.3 Stage A 3a-a: SpecPilot plans the band C = 2..sp_max_c (ping-pong owns C above the
            // ceiling), so the flip and the engage below are both capped at sp_max_c.
            // §v0.3.3 Stage A 3a-c: the ring = slot id binding is gone - E.sp_rings hands every live
            // stream a ring in the pool regardless of its slot id, so the old slot-id guard (any active
            // slot at or past max_rings -> no multi mode) is discharged by construction and no longer
            // gates the flip or the engage.
            // v0.4.5 Stage C1.3: both dispatch sites ask the SAME per-window predicate.  Site A's
            // can_engage_pp carries the engageable(n_act, 2, ...) term (coordinator ruling
            // msg_7329728c6924): on a pure-decode tick wrows.size() == n_act, so sites A and B cannot
            // disagree on one tick - which would otherwise arm the probe at one C and clear it at
            // another.  The predicate is read-only on the probe counters (idempotent across the two
            // calls); only the note methods mutate them.
            const bool xover_pp = E.sp_xover.enabled() && n_act >= 2 &&
                E.sp_xover.should_run_pingpong_window(
                    n_act, pure_decode && E.pingpong && E.hook_b_open &&
                           CompositionHook::pingpong_engageable(n_act, 2, E.hook_b.window_cap()));
            const bool want_multi = E.sp_xover.enabled() ? (n_act >= 2 && !xover_pp) : (n_act >= 2 && n_act <= sp_max_c);
            if (want_multi != E.sp_multi) {
                if (E.df_inflight) {
                    int32_t d[8]; float p[8]; std::string derr;
                    const double t0 = now_ms();
                    const int64_t sid = E.df_inflight_slot >= 0 ? (int64_t) E.df_inflight_slot : 0;
                    if (E.drafter->draft_finish(sid, d, p, 8, derr) < 0)
                        std::fprintf(stderr, "v2 draft: mode drain failed: %s\n", derr.c_str());
                    E.df_ms += now_ms() - t0;
                    E.df_inflight = false; E.df_inflight_slot = -1;
                }
                E.drafter->set_multi_mode(want_multi);
                E.sp_multi = want_multi;
                ++E.sp_ring_resets;
                E.sp_rings.reset();   // 3a-c: re-arm every turn - the mapper's holds age out with the flip
                for (auto& r : E.slots) {
                    r.df_started = false; r.df_src_row = -1; r.df_src_n = 0; r.df_src_pos = -1; r.sp_cool = 0; r.sp_zero_streak = 0;
                    r.sp_miss_cool = 0;   // §v0.3.3 Stage A 3b: the flip re-arms every draft state
                }
            }
            if (want_multi && pure_decode) {
                const int ran = run_spec_window_multi(E);
                if (ran < 0) {
                    Slot* err_slot = nullptr;
                    for (auto& s : E.slots) {
                        if (!s.active || s.co_hold || s.bulk_yielded) continue;
                        if (!err_slot) err_slot = &s;
                        if (s.solo || !s.admission_done) { err_slot = &s; break; }
                    }
                    if (err_slot && !err_slot->ctl_err_sent)
                        emit_slot_err(E, *err_slot, "spec window multi: %s", E.err.c_str());
                    return false;
                }
                if (ran > 0) return true;
            }
            // §v0.3.3 Stage A 3a-b (Architect ruling msg_f617ff109b2f): the C = 1 DRAFTED arm stays under
            // SpecPilot.  df_draft is already planner-mediated - row_cap is capped by spec_sched->max_t()
            // and the SpecPilot-only context caps at :3861-3864, kd = plan_solo(p, nd, row_cap) at :3869
            // decides the round and may decline it entirely, and note_draft_ms(false, ...) at :3870 prices
            // the launch - so this engage only decides whether to ASK.  What the ruling removes is the
            // §343 M4-2b r.conc_max <= 1 BAR: a stream that rode C = 2..3 or the C >= pp_min_t ping-pong
            // band and came back down to C = 1 must re-enter plan_solo, not sit out the rest of its run.
            // Ring discipline is unchanged: a solo window has one stream, so it rides ring 0 (df_begin's
            // default at :3801, in.ring = 0 at :3832, kin.ring = 0 at :4012) and never touches the mapper.
            // The mode-flip reset above (:4586-4593) already cleared df_started when sp_multi went false,
            // and invariant 1 below clears it on every ping-pong window, so the re-entry always re-seeds.
            if (n_act == 1 && pure_decode) {
                Slot& r = E.slots[(size_t) only];
                if (r.max_new - r.produced > 1) {
                    int32_t dset[8];
                    const int kd = df_draft(E, r, dset);
                    if (kd > 0) {
                        if (!run_spec_window(E, r, dset, kd)) return false;
                        return true;
                    }
                }
            }
        } else if (n_act == 1 && pure_decode) {
            Slot& r = E.slots[(size_t) only];
            if (r.conc_max <= 1) {
                E.draft_multi = false;
                if (r.max_new - r.produced > 1) {
                    int32_t dset[8];
                    const int kd = df_draft(E, r, dset);
                    if (kd > 0) {
                        if (n_act > 1 || r.conc_max > 1) ++E.df_multi_windows;
                        if (!run_spec_window(E, r, dset, kd)) return false;
                        return true;
                    }
                }
            }
        } else if (n_act > 1 && !E.draft_multi && E.drafter) {
            E.draft_multi = true;
            E.drafter->invalidate_all();
            for (auto& r : E.slots) {
                r.df_started = false; r.df_src_row = -1; r.df_src_n = 0; r.df_src_pos = -1;
            }
            // v0.3.5 Lane 2 (V2-5): invalidate_all zeroed every drafter stream's rotary shift
            // (mtp_adapter.cpp:1697); re-hand it from the hook, which the bulk pass left at the prompt's value.
            sync_drafter_mrope_all(E);
        }
        if (E.df_inflight && E.drafter) {
            int32_t d[8]; float p[8]; std::string derr;
            const double t0 = now_ms();
            const int64_t sid = E.df_inflight_slot >= 0 ? (int64_t) E.df_inflight_slot : 0;
            if (E.drafter->draft_finish(sid, d, p, 8, derr) < 0)
                std::fprintf(stderr, "v2 draft: drain failed: %s\n", derr.c_str());
            E.df_ms += now_ms() - t0;
            E.df_inflight = false;
            E.df_inflight_slot = -1;
        }
    }
    const double f3_win_t0 = now_ms();
    std::vector<CompositionHook::WindowRow> wrows;
    std::vector<StepRow> srows;
    int n_feeding = 0;
    // §347 M3-1: a co_hold slot is mid-prompt but owes no rows to any window until its BGEN lands.
    // v0.4.0 M13-A Lane 2: a bulk_yielded slot is mid-prompt for the same reason - it is paused at a page boundary
    // by the interleave law and its next cells are the next bulk slice's, not this window's.  Both terms are false
    // on every shipped slot, so the counts are the shipped counts with the lever off.
    for (const auto& r : E.slots)
        if (r.active && !r.co_hold && !r.bulk_yielded && r.pos < (int64_t) r.toks.size()) ++n_feeding;
    // §331d: record the width of the window on every stream riding it, so a request's wave bucket is a fact about
    // the windows it actually shared rather than an assumption about which bench wave sent it.
    for (auto& r : E.slots)
        if (r.active && !r.co_hold && !r.bulk_yielded && r.pos < (int64_t) r.toks.size() &&
            r.conc_max < (int64_t) n_feeding)
            r.conc_max = (int64_t) n_feeding;
    // UnifiedScheduler fairness: the row budget is the window's, not the first stream's.  A stream claims at
    // most floor(kWindowMaxT / feeding_streams) prompt cells, so four streams take four cells each and a lone
    // stream still takes sixteen.  Without this a chunked prefill starves every other slot.
    // §336-B2: the old divisor counted EVERY feeding stream, but a decoding stream only ever claims one row
    // (want stays 1 past the prompt end), so decode streams were charged sixteen rows' worth of budget they
    // never spend: 3 decoding + 1 prefilling gave share 16/4 = 4, and the window ran T=7 while nine of its
    // sixteen slots went begging - 134 such windows on the 336-B1 board, 11.56 s.  The fix charges the window
    // for what the decode streams actually take (one row each) and divides the REST among the prefilling
    // streams: 3dec+1prefill now claims 3 + 13 = 16 rows.  The conc_max/n_feeding recording above is a
    // measurement fact about window width and stays exactly as it was.  HG_SCHED_PREFILL_SHARE=0
    // restores the bae1d34d share byte-identically.
    int64_t n_prefill = 0, n_decode = 0;
    if (sched_prefill_share())
        for (const auto& r : E.slots) {
            if (!r.active || r.co_hold || r.bulk_yielded) continue;   // a yielded slot owes no row: charge it for none
            if (r.pos < r.prompt_tokens) ++n_prefill;
            else if (r.pos < (int64_t) r.toks.size()) ++n_decode;
        }
    const int64_t share = sched_prefill_share()
        ? std::max<int64_t>(1, ((int64_t) strata::kernels::kWindowMaxT - n_decode) / std::max<int64_t>(1, n_prefill))
        : std::max<int64_t>(1, (int64_t) strata::kernels::kWindowMaxT / std::max(1, n_feeding));
    for (auto& r : E.slots) {
        if (!r.active || r.co_hold || r.bulk_yielded || co_deferred(E, r) || r.pos >= (int64_t) r.toks.size())
            continue;
        const int64_t pos = r.pos;
        // A stream inside its prompt rides several rows of this window.  The composition's row law is 'each
        // row is that stream's next cell' and begin_window advances pos_next per row, so these rows are
        // exactly consecutive cells; the GDN state is per stream and the recurrence walks the rows in order
        // against it, so the chain is the one the one-token windows walked.  The block stops at the prompt's
        // last cell: an answer token does not exist until its window ran.
        const int64_t chunk = std::max<int64_t>(0, E.o.prefill_chunk);
        int64_t want = 1;
        if (chunk > 1 && pos < r.prompt_tokens) {
            want = std::min({chunk, share, r.prompt_tokens - pos,
                             (int64_t) strata::kernels::kWindowMaxT - (int64_t) wrows.size()});
            // §334-B3 defect 1: the boundary work in the k-loop below (seal_pages + ck_save) runs BEFORE this
            // window's rows execute - begin_window / run / finish_window and the stream sync all happen after the
            // whole per-slot loop.  A block that starts mid-page and crosses the next 64-token boundary therefore
            // seals a page whose last cells this very window has not written into KV yet, and snapshots a state
            // that is the state at `pos` rather than the state at the boundary it is filed under.  Cap the block
            // at the page edge: a boundary then always arrives as k == 0 of a window, where every cell below it
            // was written by an earlier window and that window's cudaStreamSynchronize has already run.
            const int64_t into_page = pos % E.geo.page_tokens;
            if (into_page != 0 && want > E.geo.page_tokens - into_page)
                want = E.geo.page_tokens - into_page;
        }
        if (want < 1) continue;   // the window's row budget is spent; this slot rides the next window
        bool claimed = false;
        for (int64_t k = 0; k < want; ++k) {
            const int64_t p = pos + k;
            if (p > 0 && p % E.geo.page_tokens == 0) {
                const int64_t logical = p / E.geo.page_tokens - 1;
                // A slot that ADOPTED its prefix arrives with r.keys already naming those pages: the boundary it
                // starts on was sealed by the conversation that grew it, so there is nothing to seal here - and
                // r.cur is empty, so sealing it would read past the vector.
                if ((int64_t) r.keys.size() <= logical) {
                    seal_pages(E, r, logical);
                    if (!no_window_save())
                        ck_save(E, r, "window");   // the state at this cell, plus the pins for the prefix that reaches it
                }
            }
            if (p % E.geo.page_tokens == 0) {
                bool got = claim_page(E, r);
                for (int stage = 1; !got && stage <= 3; ++stage) {
                    if (reclaim_kv_on_pressure(E, &r, stage))
                        got = claim_page(E, r);
                }
                if (!got) {
                    trace_in("out ERR pool refused a KV page", "");
                    emit_slot_err(E, r, "OVERLOADED the pool refused a KV page");
                    return false;
                }
                claimed = true;
            }
            CompositionHook::WindowRow w;
            w.stream_id = r.id; w.token = r.toks[(size_t) p]; w.pos = p; w.first = (p == 0);
            // §336-C2 (1): a cell that is not the prompt's last one, and is not a decoded cell, answers nothing.
            // The head (mix, LM-head GEMM, logits copy-out, the host read, the sample) is dead work for it, and
            // finish_window drops those rows from its launch list.  The last prompt cell and every decode cell
            // still emit, so a pure decode window - every window a reply runs in - is untouched.
            w.need_logits = !E.hook.skip_prompt_logits_enabled() || (p + 1 >= r.prompt_tokens);
            if (E.loop_adapter_on) {
                if (r.loop_passes == 1) {
                    w.loop_flag = -1.0f;
                } else {
                    const int32_t end_id = E.loop_adapter.think_end_id();
                    const bool seen = slot_seen_end_think_before(r, p + 1, end_id);
                    w.loop_flag = seen ? 1.0f : 0.0f;
                }
            }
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
            if (!push_tables(E, r)) { emit_slot_err(E, r, "tables: %s", E.err.c_str()); return false; }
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
    // §351 (351 M5-A2): the ping-pong engage law, evaluated per window.  All of: the knob is on and hook B
    // opened; ABOVE the SpecPilot ceiling (§v0.3.3 Stage A 3a-a: n > sp_max_c - SpecPilot plans the band
    // C = 1..sp_max_c and the lane owns the band above it; the shipped !(draft_on && specpilot) clause
    // that starved the lane entirely under SpecPilot is gone); wide enough (never below min_t) and narrow
    // enough for the two lane caps; a PURE decode window (every row is one fed token of a decoding stream)
    // with distinct stream ids.  A window that fails any test runs the shipped path below verbatim.
    bool pp = false;
    size_t nA = 0;
    // v0.4.5 Stage C1.3: hoisted out of the hook-B block so the 0-accept fold path below can see it:
    // a window the crossover intended for Ping-Pong must never be booked as a 0-accept SpecPilot
    // sample.  Default false: with hook B closed no Ping-Pong window can run, so the fold stays legal.
    bool xover_allows_pp = false;
    if (E.pingpong && E.hook_b_open) {
        const int n = (int) wrows.size();
        bool pure = true, distinct = true;
        for (int a = 0; a < n && pure; ++a) {
            if (wrows[a].pos < E.slots[(size_t) wrows[a].stream_id].prompt_tokens) pure = false;
            for (int b = a + 1; b < n; ++b)
                if (wrows[a].stream_id == wrows[b].stream_id) { distinct = false; break; }
        }
        // v0.4.5 Stage C1.3: site B asks the SAME per-window predicate as site A, with this window's
        // own engage terms.  Read-only on the probe counters, so the two calls on one tick cannot
        // double-advance a probe; only note_pingpong_window / note_specpilot_multi mutate them.
        xover_allows_pp = E.sp_xover.enabled()
            ? E.sp_xover.should_run_pingpong_window(n, pure && distinct && E.pingpong && E.hook_b_open)
            : (n > sp_max_c);
        // v0.4.5 Stage C1.3 engage-trap fix: E.pp_min_t boots at 4 and only moves after an evaluate
        // flips cur_min_t_.  During the C = 2 (or C = 3) initial calibration probe, before any flip,
        // the engage test on E.pp_min_t fails on 2 < 4, so the window would drop to
        // single-lane k = 1 AND the fold path below would book it as a 0-accept SpecPilot sample,
        // poisoning sp_rate_ewma_[2] while pp_samples_[2] stays 0 forever.  Clamp the engage floor to
        // 2 only when the crossover wants ping-pong for this window; E.pp_min_t itself is unchanged.
        // On the crossover-disabled path xover_allows_pp == (n > sp_max_c) with
        // sp_max_c = min(4, E.pp_min_t - 1), which already implies n >= E.pp_min_t, so the clamp
        // cannot alter that path.
        const int eff_pp_min_t = (E.sp_xover.enabled() && xover_allows_pp)
            ? std::min(E.pp_min_t, 2) : E.pp_min_t;
        if (pure && distinct && xover_allows_pp &&
            CompositionHook::pingpong_engageable(n, eff_pp_min_t, E.hook_b.window_cap())) {
            int a_i = 0, b_i = 0;
            CompositionHook::pingpong_split(n, a_i, b_i);
            pp = true; nA = (size_t) a_i;
        }
    }
    WideBatchExecutor::Stats st;
    // C10b: defined before the ping-pong branch so a ping-pong failure can use it as well.  A window whose rows
    // include a BGEN row that was never admitted has a client blocked in _control() waiting for a terminator on
    // stdout; without this the ping-pong path returned false with no line on that channel and hung it for 300 s.
    auto emit_win_err = [&](const char* fmt, const char* msg) {
        Slot* target = nullptr;
        for (const auto& w : wrows) {
            Slot& cand = E.slots[(size_t) w.stream_id];
            if (!target) target = &cand;
            if (cand.solo || !cand.admission_done) { target = &cand; break; }
        }
        if (target) {
            emit_slot_err(E, *target, fmt, msg);
        } else {
            std::fprintf(stderr, "v2 window: ERR ");
            std::fprintf(stderr, fmt, msg);
            std::fprintf(stderr, "\n");
            std::fflush(stderr);
        }
    };
    if (pp) {
        if (!run_window_pingpong(E, wrows, nA, st.ms_window)) {
            emit_win_err("pingpong: %s", E.err.empty() ? "window failed" : E.err.c_str());
            return false;
        }
        if (E.sp_xover.enabled()) {
            const int pp_c = (int) wrows.size();
            E.sp_xover.note_pingpong_window(pp_c, st.ms_window);
            const int t_est = std::min(8, std::max(pp_c, pp_c + (int) std::llround((double) pp_c * std::max(0.0, E.sp_xover.sp_multi_acc_ewma()))));
            const double w_multi_est = E.sp_sched ? E.sp_sched->W_multi()[t_est] : st.ms_window;
            const int prev_min_t = E.pp_min_t;
            E.sp_xover.evaluate(pp_c, w_multi_est);
            if (E.sp_xover.effective_min_t() != prev_min_t)
                E.pp_min_t = E.sp_xover.effective_min_t();
        }
    } else {
    StepBatch batch; batch.rows = srows;
    if (!E.hook.begin_window(wrows, E.ex.stream(), E.err)) {
        emit_win_err("begin_window: %s", E.err.c_str()); return false;
    }
    bool ws_ran = false;
    if (!E.hook.try_run_whole_step(E.ex.stream(), st.ms_window, ws_ran, E.err)) {
        emit_win_err("run: %s", E.err.c_str()); return false;
    }
    if (!ws_ran && !E.ex.run(batch, StreamDeviceTable{}, st, E.err)) {
        emit_win_err("run: %s", E.err.c_str()); return false;
    }
    if (!E.hook.finish_window(wrows, E.ex.stream(), E.err)) {
        emit_win_err("finish_window: %s", E.err.c_str()); return false;
    }
    if (cudaStreamSynchronize(E.ex.stream()) != cudaSuccess) { emit_win_err("%s", "sync"); return false; }
    }
    ++E.windows;
    E.rows_total += (int64_t) wrows.size();
    E.ms_window_sum += st.ms_window;
    bool all_decode = true;
    for (const auto& w : wrows)
        if (w.pos < E.slots[(size_t) w.stream_id].prompt_tokens) { all_decode = false; break; }
    update_decode_hit_ewma(E, all_decode);
    if (E.sla_max_ms > 0.0 || E.admit_min_tier_mib > 0)     // §348: the admit EWMA (inert when unset)
        E.dec_ewma_ms = E.dec_ewma_ms > 0.0 ? 0.75 * E.dec_ewma_ms + 0.25 * st.ms_window : st.ms_window;
    // §345 M4-3B: fold this window's measured cost into the SpecPilot table when it was a pure decode
    // window - the same quantity the allocator prices with.  Prefill rows make the sample meaningless
    // for the decode budget, so they are skipped.
    if (E.specpilot && E.spec_sched) {
        if (all_decode) {
            int n_cls = 0;
            // v0.4.0 M13-A Lane 2: the plan is priced by the streams this window actually ran rows for.  A slot
            // that yielded an interleave slice is active but rode nothing, so counting it would tell the scheduler
            // a wider band than the window had.  Off lever: the term is false on every slot.
            for (const auto& r : E.slots)
                if (r.active && !r.bulk_yielded && r.pos < (int64_t) r.toks.size()) ++n_cls;
            E.spec_sched->note_window(n_cls, (int) wrows.size(), st.ms_window);
            sp_note_window_telemetry(E, wrows);   // §v0.3.3 Stage A 3b: the miss gate's telemetry fold
            // v0.4.5 Stage C1.3: !xover_allows_pp - a window the crossover intended for Ping-Pong is
            // never booked as a 0-accept SpecPilot sample (that would poison sp_rate_ewma_ while the
            // probe measures pp_rate_ewma_).
            if (!pp && !xover_allows_pp && E.sp_xover.enabled() && (int) wrows.size() >= 2) {
                E.sp_xover.note_specpilot_multi((int) wrows.size(), 0.0, st.ms_window);
                const int prev_min_t = E.pp_min_t;
                E.sp_xover.evaluate((int) wrows.size(), st.ms_window);
                if (E.sp_xover.effective_min_t() != prev_min_t)
                    E.pp_min_t = E.sp_xover.effective_min_t();
            }
        }
    }
    if (E.draft_on && E.drafter && !wrows.empty()) {
        const bool token_only = E.drafter->taps().token_only();
        if (E.specpilot) {
            size_t fi = 0;
            if (pp) {
                // §v0.3.3 Stage A 3a-b invariant 1 (msg_f617ff109b2f): a ping-pong window split its rows
                // between E.hook (lane A) and E.hook_b (lane B), so E.hook.tap_row(fi) is NOT that stream's
                // transcript tail - feeding it would write a wrong tail into the ring.  Nothing is fed; the
                // turn is dropped instead, so the first C = 1 window after the lane re-runs df_begin(ring 0)
                // and re-seeds from a row that actually executed.  The drafter needs no ring wipe of its own:
                // begin_turn's LCP rule is transcript-keyed (drafter_adapter.hpp:498), so a re-begin on a
                // stale ring replaces it.  The mapper's holds go with the window.
                while (fi < wrows.size()) {
                    Slot& fr = E.slots[(size_t) wrows[fi].stream_id];
                    fr.df_started = false; fr.df_src_row = -1; fr.df_src_n = 0; fr.df_src_pos = -1;
                    while (fi < wrows.size() && wrows[fi].stream_id == fr.id) ++fi;
                }
                E.sp_rings.reset();
            } else {
            // §v0.3.3 Stage A 3a-b (msg_f617ff109b2f), literal clause: the solo feed needs a window that
            // really holds ONE stream.  A window can hold several streams while the planner declines multi
            // for it (row budget, band, plan_multi returning 0); feeding that window's last group at ring 0
            // would hand a stream that is not solo a solo transcript, which is the aliasing the ruling's
            // one_slot clause exists to prevent.  Same computation as the SpecPilot-off branch below.
            bool sp_one_slot = true;
            for (size_t q = 1; q < wrows.size(); ++q)
                if (wrows[q].stream_id != wrows[0].stream_id) { sp_one_slot = false; break; }
            while (fi < wrows.size()) {
                size_t fj = fi;
                while (fj < wrows.size() && wrows[fj].stream_id == wrows[fi].stream_id) ++fj;
                Slot& fr = E.slots[(size_t) wrows[fi].stream_id];
                // §v0.3.3 Stage A 3a-b (msg_f617ff109b2f): the solo feed clause loses the §343 M4-2b
                // fr.conc_max <= 1 bar - a stream that came back down to C = 1 keeps its ring-0 transcript
                // fed on prefill-tail and kd == 0 standard windows, exactly like a virgin C = 1 stream.
                // §v0.3.3 Stage A 3a-c: the multi ring comes from the mapper, never the slot id - the
                // feed and the spec round must name the SAME ring for a stream.  A solo window has one
                // stream, so it rides ring 0 and never enters the mapper.
                const bool feed = E.sp_multi || sp_one_slot;
                if (feed) {
                    const int ring = E.sp_multi ? sp_claim_ring(E, fr) : 0;
                    if (!fr.df_started) df_begin(E, fr, ring);
                    std::vector<int32_t> ftok;
                    ftok.reserve(fj - fi);
                    for (size_t q = fi; q < fj; ++q) ftok.push_back((int32_t) wrows[q].token);
                    if (!E.drafter->on_window_context(fr.id, token_only ? nullptr : (const void*) E.hook.tap_row(fi),
                                                      ftok.data(), (int64_t) ftok.size(), wrows[fi].pos, E.err, ring))
                        std::fprintf(stderr, "v2 draft: window feed failed: %s\n", E.err.c_str());
                }
                fi = fj;
            }
            }
        } else {
            bool one_slot = true;
            for (const auto& w : wrows) if (w.stream_id != wrows[0].stream_id) { one_slot = false; break; }
            Slot& fr = E.slots[(size_t) wrows[0].stream_id];
            if (one_slot && fr.solo && fr.conc_max <= 1) {
                if (!fr.df_started) df_begin(E, fr);
                std::vector<int32_t> ftok;
                ftok.reserve(wrows.size());
                for (const auto& fw : wrows) ftok.push_back((int32_t) fw.token);
                if (!E.drafter->on_window_context(fr.id, token_only ? nullptr : (const void*) E.hook.tap_row(0),
                                                  ftok.data(), (int64_t) ftok.size(), wrows[0].pos, E.err, 0))
                    std::fprintf(stderr, "v2 draft: window feed failed: %s\n", E.err.c_str());
            }
        }
    }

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
            const double pp_dt = (double) (now_ms() - pr.t_start);
            const int64_t pp_fresh = std::max<int64_t>(0, hi[i] - pr.adopted_cells);
            if (pp_fresh > 0 && pp_dt >= 1.0)
                std::printf("PP %lld %lld %.1f %.1f\n", (long long) hi[i], (long long) pr.prompt_tokens, pp_dt,
                            (double) pp_fresh * 1000.0 / pp_dt);
            else
                std::printf("PP %lld %lld %.1f\n", (long long) hi[i], (long long) pr.prompt_tokens, pp_dt);
        }
        std::fflush(stdout);
    }

    // v0.2.1 F3: credit each already-admitted decoding slot in this window with its 1/k share of the
    // non-overlapping engine decode window time so summing fleet_decode_ms over completed requests gives
    // exact total engine decode wall time.
    {
        const double f3_win_ms = now_ms() - f3_win_t0;
        if (f3_win_ms > 0.0) {
            bool dec_seen[64] = {};
            int n_dec = 0;
            for (const auto& w : wrows) {
                const size_t sid = (size_t) w.stream_id;
                if (sid < E.slots.size() && sid < 64 && !dec_seen[sid] &&
                    E.slots[sid].active && E.slots[sid].admission_done) {
                    dec_seen[sid] = true;
                    ++n_dec;
                }
            }
            if (n_dec > 0) {
                const double share_ms = f3_win_ms / (double) n_dec;
                for (size_t sid = 0; sid < E.slots.size() && sid < 64; ++sid)
                    if (dec_seen[sid]) E.slots[sid].fleet_decode_ms += share_ms;
            }
        }
    }

    const int64_t n_vocab = E.rg.vocab_size;
    std::vector<float> row((size_t) n_vocab);
    const bool prd = prime_diag();   // §336-C1 (5): the prime breakdown's tail/head spans
    for (size_t wi = 0; wi < wrows.size(); ++wi) {
        CompositionHook::WindowRow& w = wrows[wi];
        Slot& r = E.slots[(size_t) w.stream_id];
        const int64_t fed = w.pos;            // the row's own cell: a chunked window has several per slot
        if (prd && r.pr_bulk && fed < r.prompt_tokens) ++r.pr_tail_tok;
        // The row's OWN logits.  logits_dev(stream) is the per-stream copy finish_window fills in row order,
        // so with a chunked prompt block every row of that slot reads the block's LAST row - the answer token
        // happens to be right (the block stops at the prompt's last cell) but every other row of the block is
        // the wrong row's distribution.  head_logits_ holds one row per window row; read it by row index, the
        // way the standalone harness does.
        // §351 (351 M5-A2): rows nA..n-1 of a ping-pong window were produced by E.hook_b, at row index
        // wi - nA in ITS window buffers.  With pp false (every shipped window, PINGPONG=0 or not) hk is
        // E.hook and ri is wi - the shipped reads exactly.
        CompositionHook* hk = (pp && wi >= nA) ? &E.hook_b : &E.hook;
        const size_t ri = (pp && wi >= nA) ? wi - nA : wi;
        const float* lg = hk->logits_row(ri);
        // §346 M4-4A: with the GPU Top-64 lever ON the row's exact top-64 already sits in host memory - the
        // stage-2 kernel wrote it into mapped pinned and the ex sync above drained it - so the 993 KB D2H is
        // gone and the read-back telemetry carries the actual post-sync topk-read + sample time.  With the
        // lever OFF every call, order and measurement below is the shipped one exactly.
        const bool gtopk = hk->gpu_topk_enabled();
        const float* tv = gtopk ? hk->topk_val_row(ri) : nullptr;
        const int32_t* ti = gtopk ? hk->topk_id_row(ri) : nullptr;
        const bool pr_last = prd && fed + 1 == r.prompt_tokens;   // §336-C1 (5): the row that answers token one
        const double pr_h0 = pr_last ? now_ms() : 0.0;
        // §336-C2 (1): a row that emits nothing has no logits to read, no token to sample and no answer to
        // print.  Its cell was still fed to the model by this window - the KV, GDN, PLE and indexer state
        // advanced exactly as before - so the only thing left for it is the slot's position.  With
        // SKIP_PROMPT_LOGITS=0 the flag is true on every row and this is the dc5b2a0e path verbatim.
        if (!w.need_logits) {
            if (E.tap_rec_on && r.tap_record_turn) {
                const int32_t next_tok = (fed + 1 < r.prompt_tokens && (size_t) (fed + 1) < r.toks.size())
                    ? r.toks[(size_t) (fed + 1)] : -1;
                const int32_t neg1 = -1;
                record_verified_window_taps(E, *hk, r, (int) ri, fed, 1, &next_tok, &neg1, false);
            }
            ++r.pos;
            continue;
        }
        if (gtopk) { if (!tv || !ti) { emit_slot_err(E, r, "no logits for slot %d", r.id); return false; } }
        else if (!lg) { emit_slot_err(E, r, "no logits for slot %d", r.id); return false; }
        const double tele_l0 = v2_tele() ? now_ms() : 0.0;
        if (!gtopk) cudaMemcpy(row.data(), lg, (size_t) n_vocab * 4, cudaMemcpyDeviceToHost);
        if (!gtopk && v2_tele()) { E.ms_logits_sum += now_ms() - tele_l0; ++E.logits_rows; }
        if (r.pos + 1 >= r.prompt_tokens && !r.t_first) {
            r.t_first = now_ms();
            r.prompt_ms = (int64_t) (r.t_first - r.t_start);
        }
        std::mt19937_64* use = &r.rng;
        const int32_t best = gtopk ? sample_row_topk64(tv, ti, r, *use)
                                   : sample_row(row.data(), n_vocab, r, *use);
        if (gtopk && v2_tele()) { E.ms_logits_sum += now_ms() - tele_l0; ++E.logits_rows; }
        if (E.tap_rec_on && r.tap_record_turn && fed + 1 >= r.prompt_tokens) {
            const int32_t greedy_id = gtopk ? ti[0] : (r.temperature <= 0.0 ? best : argmax_row(row.data(), n_vocab));
            record_verified_window_taps(E, *hk, r, (int) ri, fed, 1, &best, &greedy_id, true);
        }
        if (pr_last && r.pr_bulk && !r.pr_printed) {
            // §336-C1 (5): admission is complete at this row - the prompt's last cell has been fed and the
            // first answer token sampled - so this is where the prime's wall can be split.  `tail_win` is the
            // interval from the bulk_close that ended the pass to this row (it carries whatever else the
            // scheduler ran in between; the tail cells themselves are `tail_tok`), and `ck_save` is the part
            // of `chunks` that was checkpoint work.
            // §336-C2 (4): the shipped trigger was `fed + 1 >= r.prompt_tokens`, which stays true for every
            // DECODE row of a bulk-prefilled request - so the breakdown reprinted once per decoded token.  With
            // the tail absorbed into the bulk pass (C2-2) that becomes one line per decode step of the longest
            // request on the board.  The breakdown describes admission, so it prints at admission: the exact
            // last prompt cell, once.
            r.pr_head += now_ms() - pr_h0;
            if (r.pr_t_close > 0.0) r.pr_tail = now_ms() - r.pr_t_close;
            const double pr_tot = r.pr_open + r.pr_chunks + r.pr_close + r.pr_tail + r.pr_head;
            std::fprintf(stderr, "v2 tele prime-breakdown: tok=%lld bulk_tok=%lld tail_tok=%lld | open=%.1f "
                                 "chunks=%.1f ck_save=%.1f close=%.1f tail_win=%.1f head_emit=%.1f total=%.1f\n",
                         (long long) r.prompt_tokens, (long long) r.pr_bulk_tok, (long long) r.pr_tail_tok,
                         r.pr_open, r.pr_chunks, r.pr_ck, r.pr_close, r.pr_tail, r.pr_head, pr_tot);
            std::fflush(stderr);
            r.pr_printed = true;
        }
        ++r.pos;
        // A prompt position feeds the model and answers nothing.  The answer starts at the position
        // after the last prompt token; counting prompt positions against max_new ended the request
        // inside its own prompt (first smoke: a 96-token prompt with max_new 40 stopped at 40).
        if (fed + 1 >= r.prompt_tokens) {
            ++r.produced;
            if (r.produced == 1) {
                if (gtopk) log_logit_topk(r, tv, ti, 64, best);   // §346: straight from the top-64
                else log_logit_topk(r, row.data(), n_vocab, best);   // §334-B3 parity instrument
            }
            // The prompt read just ended for this slot, and its routed census is the census the reply routes.
            // Say so now: the epoch cadence is counted in windows, a decode window is one cell, so left alone
            // the tier's next decision lands `epoch_windows` decoded tokens in - the warm-up transient §320
            // measured at ~30 ms/token over the first ~30-90 tokens of every reply.
            if ((r.produced == 1 || (E.o.res_cadence_auto && r.produced == 4)) && E.o.res_break_swaps >= 0)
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
                    // v0.2.1 F1: emit r.adopted_cells in field 8 (`reused`), matching solo DONE at :2397, so BGEN
                    // warm admissions report real cached_tokens and never inflate server-totals prefill_tok_s.
                    std::printf("DONE 1 %lld %lld 0 length 0 0 %lld %lld %lld %lld %lld 0 %lld\n",
                                (long long) r.prompt_tokens, (long long) r.prompt_ms,
                                (long long) r.adopted_cells,
                                hit_e, look, (long long) 0, (long long) 0, (long long) r.prompt_tokens);
                    r.admission_done = true;
                    r.t_admission = now_ms();
                    // The admission's answer closes with BADM <slot> <cont>: the wrapper's control reader returns
                    // on it, and cont says whether the slot goes on with BT/BDONE or the reply ended here.
                    const bool over = eos && !r.ignore_eos;
                    const bool cont = !r.stop_req && r.produced == 1 && r.max_new > 1 && !over;
                    std::printf("BADM %d %d\n", r.id, cont ? 1 : 0);
                    trace_in("out BADM (the batch admission's answer)", "");
                    if (!cont) {
                        if (over) log_eos_stop(r, best, fed);
                        end_slot(E, r, over ? "stop" : "length", false);
                        continue;
                    }
                }
            } else {
                std::printf("BT %d %d\n", r.id, (int) best);
            }
            std::fflush(stdout);
            if (eos && !r.ignore_eos) { log_eos_stop(r, best, fed); end_slot(E, r, "stop"); continue; }   // the wrapper's word for a natural stop (v1 law)
            if (r.produced >= r.max_new) { end_slot(E, r, "length"); continue; }
            // The wrapper's word for ITS stop (preempt STOP / BSTOP, and the slot->solo hand-back) is "cancel":
            // "stop" reads as a natural finish and the wrapper ENDS the request there instead of promoting it
            // to a slot - the §327 C2 fill 0.13 collapse (server.py:2443 kill set, v1 generate.cpp:21066).
            if (r.stop_req) { end_slot(E, r, "cancel"); continue; }
            r.toks.push_back(best);
            if (!r.cache_toks.empty()) r.cache_toks.push_back(best);   // v0.3.5 Lane 2 (V2-6): key view length sync
            if (E.draft_on && E.drafter) E.drafter->on_verified_tokens(r.id, &best, 1, fed + 1);
            // §343 M4-2: this row's tap (row wi of the window just run) is the block input for the next
            // draft, and it is the single committed row since the last draft.  A chunked prompt block
            // overwrites this per emitting row, so it ends on the block's last row - the cell the draft
            // anchors from.
            // §v0.3.3 Stage A 3a-b invariant 2 (msg_f617ff109b2f): NOT on a ping-pong window.  Lane B's rows
            // ran on E.hook_b, so E.hook.tap_row(wi) was never written for them and df_draft would anchor the
            // next draft at a stale cell.  On the first C = 1 window after the lane, !token_only drafters run
            // one standard k = 1 window to re-seed df_begin(ring 0) and this capture, then resume solo
            // drafting; a token_only (ngram) drafter re-seeds from the fed tokens immediately.
            if (E.draft_on && !pp) { r.df_src_row = (int) wi; r.df_src_n = 1; r.df_src_pos = fed; }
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
    // §332: the prefix-cache budget is a serve-config surface.  The rig's serve line passes only
    // --prefix-cache-tokens, so the entry cap (4 conversations x 3 boundaries) and the pinned-token budget both
    // ride their defaults.  These keys price a change without moving a shipped default (rule #4402); the config
    // echo below prints the effective values, so a board cannot be misread as a default board.
    {
        const char* v = hg_env("HG_PREFIX_ENTRIES");
        if (v && *v) {
            o.prefix_cache_entries = std::atoll(v);
            o.prefix_entries_explicit = true;
        }
    }
    o.prefix_cache_entries = v2_auto_prefix_entries(o.prefix_cache_entries, (int64_t) o.batch,
                                                    o.batch_auto, o.prefix_entries_explicit);
    o.prefix_cache_depth = env_i64("HG_PREFIX_DEPTH", o.prefix_cache_depth);
    o.prefix_cache_tokens = env_i64("HG_PREFIX_TOKENS", o.prefix_cache_tokens);
    Engine E;
    E.o = o;
    E.slots.resize((size_t) o.batch);
    for (size_t i = 0; i < E.slots.size(); ++i) E.slots[i].id = (int) i;
    // §348 M3-2: the admission knobs, read ONCE at boot (rule #4402).  Both default 0: unset, the
    // predicates never fire and the shipped path stays byte-identical.  The stderr banner is the knob-
    // engagement proof the 4B arms read: an arm whose knob did not land shows no banner, not a silent miss.
    { const char* v = hg_env("HG_SLA_MAX_MS"); if (v && *v) E.sla_max_ms = std::atof(v); }
    bool admit_floor_from_env = false;   // §349 M3-3: did the operator name the floor?
    E.admit_min_tier_mib = env_i64("HG_ADMIT_MIN_TIER_MIB", 0);
    // §349 M3-3: whether the operator named the floor.  --batch auto calibrates it from the boot tier ONLY
    // when they did not - an explicit env always wins, including an explicit 0 (floor off).
    { const char* v = hg_env("HG_ADMIT_MIN_TIER_MIB");
      admit_floor_from_env = v && *v; }
    if (E.sla_max_ms > 0.0 || E.admit_min_tier_mib > 0)
        std::fprintf(stderr, "hydragen serve admit armed: HG_SLA_MAX_MS=%.1f HG_ADMIT_MIN_TIER_MIB=%lld\n",
                     E.sla_max_ms, (long long) E.admit_min_tier_mib);

    std::fprintf(stderr, "hydragen serve: batch=%d max-context=%lld gdn=%s hits=%d\n",
                o.batch, (long long) o.max_context, o.gdn_state.c_str(), (int) o.hits);
    for (const auto& f : o.ignored) std::fprintf(stderr, "hydragen serve: note, %s is not implemented by the v2 core\n", f.c_str());

    ModelCore::Config mc;
    mc.pack_dir = o.pack_dir;
    if (o.pack_dir.empty()) {
        try {
            mc.native_shards = strata::gguf_split_paths(o.native_gguf);
            if (!mc.native_shards.empty()) o.native_gguf = mc.native_shards[0];
            // M10-B2 / v0.3.1: auto-bind whichever shard holds per_layer_token_embd.weight across
            // single-shard or multi-shard GGUFs (a qwen35moe GGUF has no PLE table -> stays empty).
            if (o.ple_gguf.empty()) {
                for (const std::string& sp : mc.native_shards) {
                    strata::GgufFile sf(sp);
                    if (sf.find("per_layer_token_embd.weight") != nullptr) {
                        o.ple_gguf = sp;
                        break;
                    }
                }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "ERR shard discovery: %s\n", e.what());
            return 3;
        }
    } else {
        mc.native_shards = {o.native_gguf};
        if (!o.ple_gguf.empty()) mc.native_shards.push_back(o.ple_gguf);
    }
    mc.expert_profile = o.expert_profile;
    // §355 M2-C: the host expert tier posture.  HG_HOST_EXPERT_MODE defaults to `arena` - the
    // shipped posture, where the FileExpertSource is never even constructed.  An unknown value REFUSES the
    // boot loudly instead of silently downgrading: a board that believes it is running hybrid while it is
    // running arena is the class of error this ledger keeps paying for.  PIN_MIB bounds the kHybrid
    // pinned-hot complement (0 = pin what fits the free RAM minus HEADROOM_MIB); both knobs are inert at
    // mode=arena, and the boot prints the arm it is taking.
    {
        const char* hv = hg_env("HG_HOST_EXPERT_MODE");
        const std::string want = (hv && *hv) ? hv : "arena";
        ModelCore::HostExpertMode hm;
        if (!parse_host_expert_mode(want, hm)) {
            std::fprintf(stderr, "ERR host_expert_mode: HG_HOST_EXPERT_MODE='%s' is not one of "
                                 "arena|hybrid|mmap\n", want.c_str());
            return 3;
        }
        mc.host_expert_mode = hm;
        mc.host_expert_pin_bytes = env_i64("HG_HOST_EXPERT_PIN_MIB", 0) * (1ll << 20);
        if (mc.host_expert_pin_bytes < 0) mc.host_expert_pin_bytes = 0;
        mc.host_expert_headroom_bytes = env_i64("HG_HOST_EXPERT_HEADROOM_MIB", 8192) * (1ll << 20);
        if (mc.host_expert_headroom_bytes < 0) mc.host_expert_headroom_bytes = 0;
        // The posture line prints only when the operator opted in: the shipped arena boot stays
        // line-for-line what the 5afb601e comparator prints (Gate 2's purity anchor), and the arm is
        // still provable from the unconditional census line at exit, which prints mode=arena there.
        if (hm != ModelCore::HostExpertMode::kArena) {
            std::fprintf(stderr, "hydragen serve host_experts arm: mode=%s pin_mib=%lld headroom_mib=%lld\n",
                         host_expert_mode_name(hm), (long long) (mc.host_expert_pin_bytes >> 20),
                         (long long) (mc.host_expert_headroom_bytes >> 20));
            std::fflush(stderr);
        }
    }
    // §336-C1 (1): the sm_86 exact-switch table.  engine/src/core/nv_defaults.cpp:39-44 is the source of truth
    // for the shipped path, where generate.cpp:4118 calls apply_nv_defaults before the model opens; the v2
    // serve never called it, so the v2 core has been running decode with six exact switches off.  These six
    // are the bitwise-exact members of the table (nv_defaults.hpp: "bit-exact switches" - the two that move
    // timing or launch structure, STRATA_ADAPT_LAG and STRATA_SIDE_MIXER, are deliberately NOT here).  The
    // write is non-overwriting, exactly like apply_nv_defaults: an operator who set a key by hand keeps their
    // value.  It must run BEFORE the model opens, because the table is read at load and at the first decode.
    // nv_defaults.cpp itself is a read-only reference for this TU: the table is not edited, only applied.
    if (env_bool("HG_SM86_PERF", true)) {
        const char* perf_off = std::getenv("STRATA_SM86_PERF");
        if (perf_off && perf_off[0] == '0') {
            std::fprintf(stderr, "hydragen serve: STRATA_SM86_PERF=0 - the sm_86 exact-switch table is skipped\n");
        } else {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.major == 8 && prop.minor == 6) {
                static const char* const kSm86Exact[] = {
                    "STRATA_CPU_IQ_ALL_EXACT1", "STRATA_ATTN_DAILY", "STRATA_GR_UP75",
                    "STRATA_GU_SWIGLU", "STRATA_QSA_ROWS", "STRATA_B6_MMVQ_ROWS"};
                std::string set_line, kept_line;
                for (const char* k : kSm86Exact) {
                    if (std::getenv(k)) { if (!kept_line.empty()) kept_line += ' '; kept_line += k; continue; }
#ifdef _WIN32
                    const bool ok = _putenv_s(k, "1") == 0;
#else
                    const bool ok = setenv(k, "1", 0) == 0;
#endif
                    if (!ok) continue;
                    if (!set_line.empty()) set_line += ' ';
                    set_line += k;
                }
                std::fprintf(stderr, "hydragen serve: sm_86 exact-switch table (nv_defaults.cpp:39-44) - "
                                     "set %s%s\n", set_line.empty() ? "nothing" : set_line.c_str(),
                             kept_line.empty() ? "" : ("; operator values kept: " + kept_line).c_str());
                std::fflush(stderr);
            }
        }
    }
    // v0.4.0 M14 (§590): the KV page posture is resolved here, BEFORE the model load, the drafter opens and the pool
    // is carved, so a format the boot cannot run costs no VRAM and leaves no half-open engine.  A bad `--kv` name
    // never got this far (parse_args refused it); this is the HG_KV_FORMAT refusal, and nothing falls back to int8
    // silently.
    if (!resolve_kv_format(o, E.kv_format, E.err)) {
        std::fprintf(stderr, "ERR %s\n", E.err.c_str());
        return 2;
    }
    E.kv_name = !o.kv.empty() ? o.kv : std::string();
    if (E.kv_name.empty()) {
        const char* ev = hg_env("HG_KV_FORMAT");
        if (ev && *ev) E.kv_name = ev;
    }
    if (!E.mc.open(mc, E.err)) { std::fprintf(stderr, "ERR model load: %s\n", E.err.c_str()); return 3; }
    E.rg = E.mc.runtime_geometry();
    const IModelArchAdapter* arch_adapter = E.mc.adapter();
    if (!arch_adapter) { std::fprintf(stderr, "ERR model load: missing arch adapter\n"); return 3; }

    // §343 M4-2 / M11-A1: pluggable drafter adapter opened BEFORE the free-VRAM query and expert tier,
    // so any drafter VRAM (0 B for token-only adapters, ~445 MiB for DFlash2) is priced into the tier budget.
    // With no --drafter/--draft flag (or "none"/"off"), nothing allocates and the pre-M4-2 card state is preserved.
    hydragen::register_builtin_drafters();
    std::string draft_req = o.draft;
    for (char& ch : draft_req) if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
    bool allow_neural_fallback = false;
    if (draft_req.empty() && !o.draft_model.empty()) {
        // Backward-compatible: --draft-model alone selects dflash2; unset with no --draft-model stays SPEC-OFF.
        draft_req = "dflash2";
    } else if (draft_req == "auto") {
        // M11-C: model-variance-aware --drafter auto resolution.
        if (o.spec <= 1) {
            draft_req = "none";
        } else if (!o.draft_model.empty()) {
            draft_req = "hybrid";
            allow_neural_fallback = true;
        } else if (E.rg.n_mtp_layers > 0 && hydragen::DrafterRegistry::instance().has("mtp")) {
            draft_req = "hybrid";
            allow_neural_fallback = true;
        } else {
            if (E.rg.n_mtp_layers > 0) {
                std::fprintf(stderr, "hydragen serve draft auto: model reports n_mtp_layers=%lld "
                                     "(built-in mtp drafter not registered); selecting zero-VRAM ngram\n",
                             (long long) E.rg.n_mtp_layers);
                std::fflush(stderr);
            }
            draft_req = "ngram";
        }
    }
    if (!draft_req.empty() && draft_req != "none" && draft_req != "off") {
        E.drafter = hydragen::DrafterRegistry::instance().create(draft_req);
        if (!E.drafter) {
            std::string avail_str;
            for (const auto& nm : hydragen::DrafterRegistry::instance().names()) {
                if (!avail_str.empty()) avail_str += '|';
                avail_str += nm;
            }
            if (!avail_str.empty()) avail_str += '|';
            avail_str += "auto|none";
            std::fprintf(stderr, "ERR --drafter/--draft '%s': unknown drafter (registered: %s)\n",
                         o.draft.c_str(), avail_str.c_str());
            return 3;
        }
        size_t df0 = 0, dt0 = 0;
        cudaMemGetInfo(&df0, &dt0);
        hydragen::DrafterOpenConfig dcfg;
        dcfg.geometry = &E.rg;
        dcfg.model_path = o.draft_model;
        dcfg.vocab_path = !o.draft_vocab.empty() ? o.draft_vocab : hg_env_str("HG_DRAFT_VOCAB", "");
        if (argc > 0 && argv[0]) {
            const std::string av0 = argv[0];
            const size_t sl = av0.find_last_of("/\\");
            if (sl != std::string::npos) dcfg.exe_dir = av0.substr(0, sl);
        }
        dcfg.device = 0;
        dcfg.total_vram_mib = (int64_t) (dt0 >> 20);
        dcfg.max_draft = std::min(7, std::max(0, o.spec - 1));
        dcfg.draft_conf = o.draft_conf;
        dcfg.multi_mode_support = (o.cli_specpilot_mode == 2 || o.cli_specpilot_mode == 1)
            ? true
            : ((o.cli_specpilot_mode == 0) ? false : hg_specpilot_on());
        dcfg.native_embed = (void*) &E.mc.embed();
        dcfg.native_head = (const void*) &E.mc.head();
        dcfg.allow_neural_fallback = allow_neural_fallback;
        // §v0.3.3 Stage B 4b: the MTP adapter reads the target's OWN blk.<mtp>.* tensors, so the two
        // drafter requests that can carry it get the target shard list: "mtp" standalone, and "hybrid"
        // (whose neural member hybrid_neural_choice may resolve to the MTP adapter).  dflash2 / ngram /
        // none keep the defaulted-empty vector - they never read it, their boot stays byte-identical.
        if (draft_req == "mtp" || draft_req == "hybrid") dcfg.target_shards = mc.native_shards;
        if (!E.drafter->open(dcfg, E.err)) {
            std::fprintf(stderr, "ERR drafter open (%s): %s\n", draft_req.c_str(), E.err.c_str());
            return 3;
        }
        E.draft_on = true;
        E.k_draft_max = (int) dcfg.max_draft;
        E.specpilot = dcfg.multi_mode_support;
        // §v0.3.3 Stage A 3b: the S2-MoE lossless miss gate arms WITH SpecPilot (the R3 posture)
        // unless the kill switch HG_SPECPILOT_MISS_GATE=0 is set - read once here at boot, like the
        // other HG_* switches, and printed in the boot banner + the specpilot census so the Phase 2
        // A/B arms are auditable.  With SpecPilot off the gate never arms and every plan is the
        // un-gated plan bit-identically.
        E.sp_miss_gate = E.specpilot && hydragen::hg_specpilot_miss_gate();
        E.sp_max_t = (int) std::min<int64_t>(8, std::max<int64_t>(1, env_i64("HG_SPECPILOT_MAX_T", 8)));
        // §v0.3.3 Stage A 3a-c: arm the ring mapper with the drafter's ring count (DFlash2: 4; a
        // token-only drafter with unbounded per-stream transcripts still gets the 4-ring default - its
        // ring argument is ignored).  Inert with SpecPilot off: the shipped ring = slot id paths never
        // consult the mapper.
        E.sp_rings.configure(E.drafter->taps().max_rings > 0 ? (int) E.drafter->taps().max_rings : (int) E.slots.size());
        if (E.specpilot) {
            auto sp = std::make_unique<hydragen::SpecPilotScheduler>(E.sp_max_t, o.draft_conf);
            E.sp_sched = sp.get();
            E.spec_sched = std::move(sp);
        } else {
            E.sp_sched = nullptr;
            E.spec_sched = std::make_unique<hydragen::StaticKSpecScheduler>(E.k_draft_max, o.draft_conf);
        }
        const bool conf_auto = E.draft_on && hg_draft_conf_auto(o.draft_conf_auto);
        E.conf_tuner.configure(conf_auto, o.draft_conf);
        if (E.conf_tuner.enabled()) {
            if (E.spec_sched) E.spec_sched->set_min_conf(0.0f);
            if (E.drafter) E.drafter->set_draft_conf(0.0f);
        }
        const hydragen::SpecCensus dcen = E.drafter->census();
        E.draft_vocab_head = dcen.vocab_head_active;
        std::fprintf(stderr, "hydragen serve draft: %s layers=%d hidden=%lld vram=%lld MiB head=%s "
                             "graphs=%lld wait_nodes=%lld capture=%.1f ms spec=%d conf=%.2f specpilot=%s "
                             "max_t=%d miss_gate=%d\n",
                     E.drafter->name(), (int) E.drafter->taps().layers.size(), (long long) dcen.hidden_dim,
                     (long long) (E.drafter->vram_bytes() >> 20), E.drafter->head_mode(),
                     (long long) dcen.graph_nodes, (long long) dcen.graph_wait_nodes,
                     dcen.ms_capture, E.k_draft_max, (double) o.draft_conf,
                     E.specpilot ? "on" : "off", E.sp_max_t, (int) E.sp_miss_gate);
        std::fflush(stderr);
    }

    {
        // M19-L: parse Strata dual-coda loop adapter header early so schedule derivation/validation runs before KV pool sizing.
        const bool has_loop_adapter = !o.loop_adapter.empty();
        if (has_loop_adapter) {
            if (!parse_strata_loop_safetensors_header(o.loop_adapter, E.loop_meta, E.err)) {
                std::fprintf(stderr, "ERR --loop-adapter: %s\n", E.err.c_str());
                return 3;
            }
        }
        // M12-A: resolve ILayerSchedule (default LinearLayerSchedule; CLI --loop-schedule/--layer-schedule or HG_LOOP_SCHEDULE/HG_LAYER_SCHEDULE).
        std::string lspec = o.loop_schedule;
        if (lspec.empty()) {
            const char* ev = hg_env("HG_LOOP_SCHEDULE");
            if (!ev || !*ev) ev = hg_env("HG_LAYER_SCHEDULE");
            if (ev && *ev) lspec = ev;
        }
        if (!lspec.empty()) {
            E.schedule = parse_loop_schedule(E.rg.n_layers, lspec, E.err);
            if (!E.schedule) { std::fprintf(stderr, "ERR --loop-schedule: %s\n", E.err.c_str()); return 3; }
            if (has_loop_adapter &&
                !validate_strata_loop_schedule(*E.schedule, E.loop_meta, o.loop_passes, E.err)) {
                std::fprintf(stderr, "ERR --loop-adapter schedule mismatch: %s\n", E.err.c_str());
                return 3;
            }
        } else if (has_loop_adapter) {
            E.schedule = build_strata_loop_schedule(E.rg.n_layers, E.loop_meta, o.loop_passes, E.err);
            if (!E.schedule) {
                std::fprintf(stderr, "ERR --loop-adapter schedule: %s\n", E.err.c_str());
                return 3;
            }
        } else {
            E.schedule = std::make_unique<LinearLayerSchedule>(E.rg.n_layers);
            if (!E.schedule->validate(E.err)) { std::fprintf(stderr, "ERR layer_schedule: %s\n", E.err.c_str()); return 3; }
        }
        E.n_visits = E.schedule->n_visits();
        E.schedule_seed = schedule_fingerprint(*E.schedule);
        if (!schedule_is_identity(*E.schedule)) {
            std::fprintf(stderr, "hydragen serve loop-schedule: phys=%lld visits=%lld seed=0x%016llx spec=%s\n",
                         (long long) E.schedule->n_phys_layers(), (long long) E.n_visits,
                         (unsigned long long) E.schedule_seed, lspec.c_str());
            std::fflush(stderr);
        }
    }
    int64_t n_qsa_visits = 0, n_gdn_visits = 0;
    schedule_kv_gdn_counts(*E.schedule, [&](int64_t p) { return strata::core::is_qsa_layer(E.mc.geometry(), p); },
                           n_qsa_visits, n_gdn_visits);
    {
        // v0.4.0 M14 (§590): the 4-arg form, with the resolved format.  With the default posture this is the SAME
        // call the shipped boot made (the 3-arg overload is what a pre-M14 boot ran, and a kInt8 spec is what every
        // shipped page was carved from), so the INT8 geometry, the arena strides and every downstream hash stay
        // exactly as they were.  A quantized name goes to the adapter, and an adapter that has no arm for it refuses
        // (arch_adapter.hpp:393-397) rather than handing back an INT8 page under a 4-bit name.
        KvPageSpec kv_spec = arch_adapter->kv_page_spec(E.rg, 64, E.kv_format, E.err);
        if (!E.err.empty()) { std::fprintf(stderr, "ERR kv_page_spec: %s\n", E.err.c_str()); return 3; }
        kv_spec.n_kv_layers = n_qsa_visits;
        E.geo = KvPageGeometry::from_spec(kv_spec, E.err);
        if (!E.err.empty()) { std::fprintf(stderr, "ERR kv_page_geometry: %s\n", E.err.c_str()); return 3; }
        // The posture echo, in the same shape as the loop-schedule line above: what page the pools were carved from,
        // printed BEFORE the pool opens so a board can be read off the boot log.  It always prints, including the
        // shipped int8 page, because a receipt that does not name its KV format is not a receipt.
        std::fprintf(stderr, "hydragen serve kv-format: requested=%s kv_format=%s page_tokens=%lld page_bytes=%lld "
                             "bytes_per_token=%lld pages_per_chunk=%lld comp_ppc=%lld,%lld,%lld,%lld\n",
                     E.kv_name.empty() ? "(default)" : E.kv_name.c_str(),
                     kv_format_name(E.geo.kv_format), (long long) E.geo.page_tokens, (long long) E.geo.page_bytes,
                     (long long) E.geo.bytes_per_token_all_layers(), (long long) E.geo.pages_per_chunk,
                     (long long) E.geo.comp_ppc[kCompK], (long long) E.geo.comp_ppc[kCompV],
                     (long long) E.geo.comp_ppc[kCompKS], (long long) E.geo.comp_ppc[kCompVS]);
        std::fflush(stderr);
    }
    E.n_qsa = E.geo.n_qsa_layers;
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    E.total_vram_mib = (int64_t) (total_b >> 20);
    g_reserve_mib = o.reserve_mib;
    const int64_t reserve = o.reserve_mib * (1 << 20);
    if (!E.pool.open((int64_t) free_b - reserve, 0, E.err)) { std::fprintf(stderr, "ERR pool open: %s\n", E.err.c_str()); return 3; }
    if (!E.kv.open(E.geo, E.pool, 65536, E.err)) { std::fprintf(stderr, "ERR kv open: %s\n", E.err.c_str()); return 3; }
    {
        StreamStateSpec ss_spec = arch_adapter->stream_state_spec(E.rg, o.gdn_state != "fp32");
        if (ss_spec.n_gdn_layers != n_gdn_visits) {
            const int64_t esz = ss_spec.gdn_bf16 ? 2 : 4;
            ss_spec.n_gdn_layers = n_gdn_visits;
            ss_spec.state_bytes = n_gdn_visits * E.rg.gdn_state_floats_per_layer * esz;
            ss_spec.conv_bytes = n_gdn_visits * E.rg.gdn_conv_floats_per_layer * 4;
            ss_spec.gdn_bytes = ss_spec.state_bytes + ss_spec.conv_bytes;
            ss_spec.total_bytes = ss_spec.gdn_bytes + ss_spec.ple_bytes;
        }
        if (!E.states.open(E.rg, ss_spec, E.pool, E.err))
            { std::fprintf(stderr, "ERR states open: %s\n", E.err.c_str()); return 3; }
    }

    // §352 M2-A: the StateIOService tier, gated STRICTLY by HG_STATE_IO (default ON since the M6 §436 cut;
    // HG_STATE_IO=0 restores the inert arm exactly).  --park,
    // --park-budget and --park-min-tokens are honored only under the switch (they stay parsed-and-ignored
    // otherwise, exactly as b68aa22b ships them), and STRATA_PARK_DISK is not read at all.  With the switch
    // off open() allocates 0 B - no ring, no stream, no worker - and every entry point is inert, so the
    // pre-M6 shipped posture is byte-identical (Gate 2 pins 8c14097c / 5994c3dc against it).
    E.state_io_on = state_io_env_on();
    if (!o.expert_usage_path.empty()) {
        E.expert_usage_path = o.expert_usage_path;
    } else {
        const std::string env_up = hg_env_str("HG_EXPERT_USAGE_PATH", "");
        if (!env_up.empty()) {
            E.expert_usage_path = env_up;
        } else if (E.state_io_on && !o.park_dir.empty()) {
            E.expert_usage_path = (std::filesystem::path(o.park_dir) / "expert-usage.bin").string();
        }
    }
    E.usage_fingerprint = hydragen::ResidencyService::compute_usage_fingerprint(
        E.rg.n_layers, E.rg.n_expert, E.rg.n_embd, E.rg.vocab_size);
    {
        StateIOService::Config sc;
        sc.enabled = E.state_io_on;
        sc.park_dir = o.park_dir;
        int64_t host_mib = 2048;                                   // HG_HOST_KV_MIB default
        bool host_mib_auto = false;
        if (o.state_io_host_mib_auto) {
            host_mib_auto = true;
        } else if (o.state_io_host_mib > 0) {
            host_mib = o.state_io_host_mib;
        } else {
            bool env_auto = false;
            int64_t env_mib = 0;
            if (hydragen::hg_state_io_host_mib_env(env_auto, env_mib)) {
                if (env_auto) host_mib_auto = true;
                else host_mib = env_mib;
            } else if (const char* m = hg_env("HG_HOST_KV_MIB")) {
                host_mib = atoll(m);
            }
        }
        const int64_t host_ram_mib = (int64_t) (strata::platform::total_physical_memory() >> 20);
        if (host_mib_auto) {
            int64_t arena_mib = E.mc.host_expert_arena_bytes() >> 20;
            if (arena_mib <= 0)
                arena_mib = std::max<int64_t>(0, E.mc.host_expert_census().rss_anon_mib);
            host_mib = hydragen::v2_compute_auto_state_io_host_mib(host_ram_mib, arena_mib);
        }
        if (host_mib < 0) host_mib = 0;
        int64_t host_bytes = host_mib * (1ll << 20);
        if (o.park_budget > 0 && o.park_budget < host_bytes) host_bytes = o.park_budget;   // capped by --park-budget
        if (!E.state_io_on) host_bytes = 0;       // inert posture: the echo says 0 B, census stays all-zero
        sc.host_budget_bytes = host_bytes;
        sc.auto_host_budget = host_mib_auto;
        sc.total_host_ram_mib = host_ram_mib;
        sc.min_free_ram_mib = hydragen::hg_state_io_min_free_ram_mib();
        sc.park_budget_bytes = o.park_budget;
        sc.park_min_tokens = o.park_min_tokens;
        sc.write_through = hg_park_write_through();
        sc.schedule_seed = E.schedule_seed;
        if (!E.state_io.open(E.geo, sc, E.err))
            { std::fprintf(stderr, "ERR state_io open: %s\n", E.err.c_str()); return 3; }
        std::fprintf(stderr, "hydragen serve state_io arm: on=%d host_mib=%lld disk=%d park_min_tokens=%lld\n",
                     (int) E.state_io_on, (long long) (host_bytes >> 20),
                     (int) E.state_io.disk_on(), (long long) o.park_min_tokens);
        std::fflush(stderr);
    }

    // §353 M2-B BasinKV: the mapped-pinned host arenas a long stream spills its OLDEST sealed KV pages into.
    // M6 (§436) flips HG_BASINKV to default ON (the g353 validated posture: host 2,048 MiB, hot 16,384,
    // spill_after 24,576); an explicit HG_BASINKV=0 restores the arm exactly - the arena is opened with a 0
    // budget: it allocates 0 B, maps nothing, is never wired into a hook, and every spill site returns 0
    // without touching a page - the pre-M6 shipped posture, which Gate 2 pins at 8c14097c / 5994c3dc.
    //   HOST_MIB      the arena's size (2048 MiB = 2,496 logical pages = ~156K tokens of KV+indexer)
    //   HOT_TOKENS    the newest N tokens of a stream always stay in VRAM (16,384)
    //   SPILL_AFTER   a stream at or under this length keeps 100 pct of its KV in VRAM (24,576), unless the
    //                 card is already under 768 MiB free, in which case spilling starts regardless of length.
    E.basin_on = hg_basinkv_on();
    {
        int64_t bhost_mib = 2048;                                  // HG_BASINKV_HOST_MIB
        if (const char* m = hg_env("HG_BASINKV_HOST_MIB")) bhost_mib = atoll(m);
        if (bhost_mib < 0) bhost_mib = 0;
        size_t bf0 = 0, bt0 = 0;
        cudaMemGetInfo(&bf0, &bt0);
        const char* env_hot = hg_env("HG_BASINKV_HOT_TOKENS");
        const char* env_spill = hg_env("HG_BASINKV_SPILL_AFTER");
        const int64_t exp_hot = (env_hot && *env_hot) ? atoll(env_hot) : 0;
        const int64_t exp_spill = (env_spill && *env_spill) ? atoll(env_spill) : 0;
        const AdaptiveBasinThresholds bt = resolve_basinkv_thresholds(
            E.geo, (int64_t) (bt0 >> 20), o.max_context, exp_hot, exp_spill);
        E.basin_hot_tokens = bt.hot_tokens;
        E.basin_spill_after = (env_spill && *env_spill && exp_spill <= 0) ? 0 : bt.spill_after;
        const bool basin_adaptive = !(env_hot && *env_hot) && !(env_spill && *env_spill);
        if (E.basin_hot_tokens < E.geo.page_tokens) E.basin_hot_tokens = E.geo.page_tokens;
        if (E.basin_spill_after < 0) E.basin_spill_after = 0;
        const int64_t bhost_bytes = E.basin_on ? bhost_mib * (1ll << 20) : 0;   // inert posture: 0 B, no mapping
        E.basin_dedup = hg_m9b_basin_dedup();                                   // M9-B B1, default OFF
        // M9-B fix 3: the arena's refcount machinery - add_ref, and with it B2's pin of a spilled slot - lives
        // behind the arena's dedup_ flag, so arming HG_M9B_BASIN_CKPT alone made every add_ref refuse and every
        // hybrid checkpoint land in basin_ckpt_refused.  The arena therefore opens in refcount mode when EITHER
        // lever is armed.  Keyed spill dedup (B1's behaviour) stays gated on E.basin_dedup at every call site
        // (901, 1867-1888), so the two levers remain independently toggleable, and with both unset this is
        // `false` exactly as before.
        if (!E.basin.open(E.geo, bhost_bytes, E.err, E.basin_dedup || basin_ckpt_on()))
            { std::fprintf(stderr, "ERR basinkv open: %s\n", E.err.c_str()); return 3; }
        // v0.4.0 M13-C Lane 2, shipped by Lane 2c: the least-priority non-blocking stream for deferred BasinKV
        // D2H spills is now the shipped posture (HG_BASINKV_ASYNC_SPILL=0 is the opt-out).  The Phase 2 A/B
        // priced it at nothing measurable: solo 16K cold TTFT 7.890 s against the 7.905 s baseline, and a
        // byte-for-byte identical spill census (3 streams / 767 pages / 629.2 MiB D2H, copy_fails 0, leaks 0),
        // with the fresh-boot restore returning the same continuation tokens in both postures.  Off, no stream
        // or event is allocated and basin_spill stays synchronous - the pre-M13 path.
        E.basin_async_spill = hg_env_bool("HG_BASINKV_ASYNC_SPILL", true);
        if (E.basin_on && E.basin_async_spill) {
            int least_prio = 0, greatest_prio = 0;
            if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess) {
                (void) greatest_prio;
                if (cudaStreamCreateWithPriority(&E.basin_spill_stream_, cudaStreamNonBlocking, least_prio) !=
                    cudaSuccess) {
                    cudaGetLastError();
                    E.basin_spill_stream_ = nullptr;
                    E.basin_async_spill = false;
                    std::fprintf(stderr, "hydragen serve basinkv: async spill stream create failed; staying sync\n");
                }
            } else {
                cudaGetLastError();
                E.basin_async_spill = false;
                std::fprintf(stderr, "hydragen serve basinkv: stream priority query failed; staying sync\n");
            }
        }
        std::fprintf(stderr, "hydragen serve basinkv arm: on=%d host_mib=%lld hot_tok=%lld spill_after=%lld "
                             "host_slots=%lld slot_mib=%.3f mode=%s\n",
                     (int) E.basin_on, (long long) (bhost_bytes >> 20),
                     (long long) E.basin_hot_tokens, (long long) E.basin_spill_after,
                     (long long) E.basin.max_pages(), E.basin.bytes_per_page() / (1024.0 * 1024.0),
                     basin_adaptive ? "adaptive" : "explicit");
        std::fflush(stderr);
    }

    CompositionHook::Config hc;
    hc.max_cells = (o.max_context + 63) / 64 * 64;
    hc.gdn_bf16 = o.gdn_state != "fp32";
    hc.use_hits = o.hits;
    // §346 M4-4A: GPU Top-64/argmax sampling, SHIPPED DEFAULT ON.  Legal only because the §346 gate 2 proves
    // byte-identical transcripts at ON (the §344 SPEC_GRAPH precedent); =0 cleanly reverts to the shipped
    // full-row D2D + pageable D2H + CPU sample_row path in the same binary.
    hc.gpu_topk = env_bool("HG_GPU_TOPK", true);
    // v0.4.0 M14 (§590): the KV page posture the window path's pools, append writers and attention dispatch run in.
    // It is the SAME value the pools were carved from (E.kv_format -> E.geo.kv_format above), and bind_stream refuses a
    // hook whose format disagrees with the pool's geometry, so a hook can never read a page with the wrong kernel.
    // kInt8 - what every pre-M14 boot set implicitly - keeps the shipped posture: bind_stream then sets st.kv_int8 and
    // nothing else, exactly as before.  Hook B (the ping-pong borrower) copies hc, so it inherits the page.
    hc.kv_format = E.kv_format;
    hc.ple_gguf = E.rg.has_ple ? o.ple_gguf : std::string();
    hc.native_gguf = o.native_gguf;
    hc.schedule = E.schedule.get();
    // §446 (M6-Win3): the owning pool's hybrid-core placement.  Precedence CLI --pool-affinity (validated
    // at parse) > env HG_POOL_AFFINITY > default auto.  An unparseable ENV value warns and falls back to
    // auto rather than killing the boot; the CLI form errors cleanly at parse_args.  Hook B (the ping-pong
    // borrower below) copies hc but never reads this: it takes the owner's pool through shared_pool.
    {
        const std::string aff = !o.pool_affinity.empty()
                                    ? o.pool_affinity : hg_env_str("HG_POOL_AFFINITY", "auto");
        strata::kernels::cpu::PoolAffinity pa = strata::kernels::cpu::PoolAffinity::Auto;
        if (!parse_pool_affinity(aff, pa)) {
            std::fprintf(stderr, "hydragen: HG_POOL_AFFINITY '%s' is not auto|p-cores|pcores|all; "
                                 "using auto\n", aff.c_str());
            std::fflush(stderr);
            pa = strata::kernels::cpu::PoolAffinity::Auto;
        }
        hc.pool_affinity = pa;
    }
    // §449 (M6-Win4): the owning pool's worker count.  Precedence CLI --threads (validated at parse) >
    // env HG_POOL_THREADS > default 0 = AUTO (composition's v2_resolve_pool_threads: 7 pure physical
    // P-cores on a hybrid CPU with Auto/PCores affinity, 11 on every non-hybrid CPU - the §331-§358
    // ms01 posture verbatim).  An env value set non-empty but <= 0 warns and falls back to auto rather
    // than killing the boot (same posture as HG_POOL_AFFINITY just above); the CLI form errors cleanly
    // at parse_args.  Hook B copies hc but never reads this: it takes the owner's pool through
    // shared_pool.
    {
        int pt = o.threads;
        if (pt <= 0) {
            const char* raw = hg_env("HG_POOL_THREADS");
            if (raw && raw[0] != '\0') {
                const long long t = hg_env_i64("HG_POOL_THREADS", 0);
                if (t > 0) pt = (int) t;
                else {
                    std::fprintf(stderr, "hydragen: HG_POOL_THREADS '%s' is not a positive "
                                         "integer; using auto\n", raw);
                    std::fflush(stderr);
                }
            }
        }
        hc.pool_threads = pt;
    }
    // §308 M1b: the tier starts from the learned profile and the epoch swap retargets it at the traffic this
    // server is actually serving.  The trace on the standalone arm says the profile's ranking is the limit,
    // not the slots: 672 of 3,936 pairs overlap the C4 run's own hot set, and a per-layer LRU on the same
    // slots is worth 84.6 percent against the fill's 9.6.
    hc.residency.enabled = o.hits && o.residency;
    hc.residency.epoch_windows = o.res_epoch;
    hc.residency.max_swaps_per_epoch = o.res_swaps;
    hc.res_auto_cadence = hg_res_cadence_auto(o.res_cadence_auto);
    // §328 A2: the tier answers window traffic only (a bulk pass runs with the tier released), so the epoch
    // ranks by the window histogram.  HG_RES_COMBINED_RANK=1 restores the §308 single histogram.
    hc.residency.window_ranking = !hg_env("HG_RES_COMBINED_RANK");
    if (const char* m = hg_env("HG_RES_MARGIN_SHIFT")) hc.residency.swap_margin_shift = atoi(m);
    // §331 integrity instrument (kept from §330c): read back K published device slots per epoch and compare each
    // against the arena source blob the residency table claims it holds.  Off by default; the read-back is a
    // blocking D2H, so it belongs on an integrity arm, never on a timing arm.
    if (const char* vv = hg_env("HG_RES_VERIFY"))
        hc.residency.verify_per_epoch = std::min<int64_t>(16, std::max<int64_t>(0, atoll(vv)));
    // §331e: that warning is exactly what §331d learned the hard way.  The cadence-1 arm ran the instrument at
    // budget 2 per DECISION, which at cadence 1 is 2 blocking D2H read-backs inside every timed window: 7,868 of
    // them on one board, against 289 on the cadence-32 arm.  Stride the sampler so its cost tracks the decision
    // rate, not the window rate: budget 2 every 32nd decision reproduces g2's coverage (~260) at cadence 1.
    if (const char* vv = hg_env("HG_RES_VERIFY_STRIDE"))
        hc.residency.verify_stride = std::max<int64_t>(1, atoll(vv));
    // §331 hit-rate levers, all default 0 (the shipped decision, byte-identical): let a transition refill seat
    // the tier it actually has, rank by a per-window decayed score, and order victims by oldest sighting.  The
    // 331m board measured the default path at 59.52% hit / 261,851 MiB churn with 2,898 of 3,314 mapped slots
    // resident; these are the levers that arithmetic names.
    // §331c: `cover_live` is DELETED, not defaulted off.  The 331h-b pair measured it: with the lever on, the
    // layers whose range fell outside the live prefix were seated into other layers' slots with no size class,
    // and layers 33-47 went to 0.14% hit against 68.72% on the same bytes with the lever off.  What replaces it
    // is the global tier below, which places by size class instead of borrowing across ranges.
    if (const char* e = hg_env("HG_RES_REFILL_FULL")) hc.residency.refill_full = atoll(e);
    if (const char* e = hg_env("HG_RES_EWMA")) hc.residency.ewma_permille = atoll(e);
    if (const char* e = hg_env("HG_RES_LRU")) hc.residency.lru_victim = atoll(e);
    // §331c Track A: one global slot pool placed by size class, and the learned profile kept as a standing
    // claim on capacity across restores.  Both default 0 = the shipped per-layer rule, byte-identical.
    if (const char* e = hg_env("HG_RES_GLOBAL")) hc.residency.global_slots = atoll(e);
    if (const char* e = hg_env("HG_RES_PRIOR")) hc.residency.profile_prior = atoll(e);
    // §331d: the frozen comparator's exact adaptive law (generate.cpp:14366-14392) - float usage, +1.0f per routed
    // entry, decayed after EVERY window, a candidate floor of 2.0, an absolute gain of 1.5 over the victim, pairs
    // sorted globally by gain, capped at max_swaps_per_epoch.  The Architect measured that rule on this model and
    // this workload at 85.6/83.7/76.2 percent (C1 Turns 2-4) and 76.1 at C4 on 2,344 slots, against §331c's 63.55
    // on 3,792, and ruled it the law to adopt.  Arming it forces the decision cadence to 1 inside the service, and
    // it takes no profile prior: the traffic decides.  Default 0 = the shipped rule, byte-identical.
    const float boot_route_prior = (float) hydragen::hg_env_f64("HG_ROUTE_PRIOR", 0.0);
    const bool boot_res_async = hydragen::hg_env_bool("HG_RES_ASYNC", true);
    hc.residency.adapt_law = (int) hydragen::hg_expert_rerank_law(
        !o.expert_profile.empty(), boot_res_async, boot_route_prior);
    if (hc.residency.adapt_law == 1) {
        if (const char* d = hg_env("HG_RES_ADAPT_DECAY")) hc.residency.adapt_decay = (float) atof(d);
        if (const char* f = hg_env("HG_RES_ADAPT_FLOOR")) hc.residency.adapt_floor = (float) atof(f);
        if (const char* g = hg_env("HG_RES_ADAPT_GAIN")) hc.residency.adapt_gain = (float) atof(g);
    } else if (hc.residency.adapt_law == 2) {
        if (const char* v = hg_env("HG_EXPERT_RERANK_FAST_HL")) hc.residency.rerank_fast_half_life = (float) atof(v);
        if (const char* v = hg_env("HG_EXPERT_RERANK_SLOW_HL")) hc.residency.rerank_slow_half_life = (float) atof(v);
        if (const char* v = hg_env("HG_EXPERT_RERANK_HYST")) hc.residency.rerank_hyst_ratio = (float) atof(v);
        if (const char* v = hg_env("HG_EXPERT_RERANK_GAIN")) hc.residency.rerank_min_gain = (float) atof(v);
        if (const char* v = hg_env("HG_EXPERT_RERANK_FLOOR")) hc.residency.rerank_cand_floor = (float) atof(v);
    }
    // §329 bank ruling: the static tier rebalance and the SYNCHRONOUS PCIe expert share measured net-negative on
    // this card (§328f board: C1 decode 35.3 -> 33.1, C4 19.2 -> 19.8, T=4 window 73.08 -> 88.88 ms, and 25 s of
    // CPU-pool saving bought with 69 s of upload).  The code stays in the tree because the start2 plan-block fix
    // (ae255af) only has meaning with the PCIe CSR present, but both levers are HELD OFF in the banked build: a
    // flag that asks for one is reported and ignored unless the operator sets HG_LEVERS=1, which is the
    // door the §329B diagnosis arms walk through.  Default path unchanged.
    // §336-C1 (3): that ruling measured mode 1 - the grouped kernel reading the blob straight out of the arena's
    // device alias, uncached, inside the launch.  The staged transport (pcie_mode 2, the shipped engine's graph
    // arm: fetch_blobs + rebase_ptrs beside the CPU pool) is a different mechanism, so it is armed by its own
    // switch, HG_PCIE_STAGED (default ON), and --tier-rebalance stays held off behind HG_LEVERS
    // either way.  HG_PCIE_FRAC is the board's arm knob: a board must be able to move the share without
    // editing the serve line.  The SHIPPED DEFAULT stays 0.0 - asking for a share is still an operator act.
    //
    // §336-C2, CRITICAL FINDING I (the Architect's ruling on the 336-C2 packet): §336-C1's condition
    // `pcie_staged && o.pcie_frac > 0.0` let the CLI flag arm PCIe on its own, because PCIE_STAGED defaults ON.
    // The board rig's serve line carries --pcie-frac 0.5, so BOTH 336-C2 arms silently ran frac 0.500 (pcie_num
    // 128/256, 407,896 fetch_blobs in the banner) - which is the dc5b2a0e parity-family shift (0da7cce7 is exactly
    // c1-a3's frac-0.5 hash), c2ctl's regression against c1-a1, and the reason RES_ASYNC won at C1 (PCIe idle)
    // and lost at T=4 (res_copy_stream_ colliding with 386K unintended fetch_blobs).  A CLI flag is not an opt-in
    // to a lever the bank ruled net-negative: the opt-in is HG_PCIE_FRAC=f with f > 0, or
    // HG_LEVERS=1.  PCIE_STAGED then chooses the transport for whatever share IS opted in.
    const hydragen::PcieFracSpec pf_spec = hydragen::hg_resolve_pcie_frac(o.pcie_frac_arg);
    if (pf_spec.cli_numeric_held_off) {
        std::fprintf(stderr, "hydragen serve: --pcie-frac %.3f is HELD OFF by the §329 bank ruling "
                             "(net-negative in §328f); set HG_PCIE_FRAC=f with f > 0, or "
                             "HG_LEVERS=1, to arm\n", pf_spec.held_off_cli_val);
    }
    const bool pcie_opt_in = (pf_spec.mode != hydragen::PcieFracMode::kOff) || hg_env("HG_LEVERS") != nullptr;
    o.pcie_frac = (pf_spec.mode == hydragen::PcieFracMode::kFixed) ? pf_spec.fixed_frac : 0.0;
    hc.pcie_auto = (pf_spec.mode == hydragen::PcieFracMode::kAuto);
    if (o.tier_rebalance && !pcie_opt_in) {
        std::fprintf(stderr, "hydragen serve: --tier-rebalance is HELD OFF by the §329 bank ruling "
                             "(net-negative in §328f); set HG_PCIE_FRAC=f with f > 0, or "
                             "HG_LEVERS=1, to arm\n");
        o.tier_rebalance = false;
    }
    if (o.pcie_frac > 0.0 && !env_bool("HG_PCIE_STAGED", true)) {
        std::fprintf(stderr, "hydragen serve: --pcie-frac %.3f runs mode 1 (uncached arena reads); "
                             "HG_PCIE_STAGED=1 (the default) runs the staged transport\n", o.pcie_frac);
    }
    // §328f: the PCIe expert share of the decode misses.  The pool refuses the share on its own if the arena is
    // not device-addressable, so asking costs nothing when the pin is missing.
    hc.pcie_frac = o.pcie_frac;
    if (!E.expert_usage_path.empty()) {
        std::error_code uec;
        if (std::filesystem::exists(E.expert_usage_path, uec)) {
            std::string uerr;
            if (hydragen::ResidencyService::load_usage_file(
                    E.expert_usage_path, E.rg.n_layers, E.rg.n_expert, E.usage_fingerprint,
                    E.boot_loaded_usage, &E.boot_loaded_usage_windows, uerr)) {
                bool has_pos_usage = false;
                for (float v : E.boot_loaded_usage) {
                    if (std::isfinite(v) && v > 0.0f) { has_pos_usage = true; break; }
                }
                const bool override_profile = !o.expert_profile.empty() &&
                    hydragen::hg_usage_override_profile_on() &&
                    E.boot_loaded_usage_windows >= (uint64_t) hydragen::hg_usage_override_min_windows();
                bool seeded_rank = false;
                if (o.hits && has_pos_usage && (o.expert_profile.empty() || override_profile)) {
                    seeded_rank = E.mc.seed_ranking_from_usage(E.boot_loaded_usage, uerr);
                }
                std::fprintf(stderr,
                             "hydragen serve expert-usage: loaded %s (windows=%llu, seeded_ranking=%d, override_profile=%d)\n",
                             E.expert_usage_path.c_str(),
                             (unsigned long long) E.boot_loaded_usage_windows,
                             seeded_rank ? 1 : 0,
                             (seeded_rank && override_profile) ? 1 : 0);
            } else {
                E.boot_loaded_usage.clear();
                E.boot_loaded_usage_windows = 0;
                std::fprintf(stderr, "hydragen serve expert-usage: skipped %s (%s)\n",
                             E.expert_usage_path.c_str(), uerr.c_str());
            }
        }
    }
    if (o.hits) {
        const int64_t budget = o.tier_mib > 0 ? o.tier_mib * (1 << 20)
                                              : ((int64_t) free_b - reserve);
        std::vector<int64_t> phys_visits((size_t) E.rg.n_layers, 1);
        for (int64_t p = 0; p < E.rg.n_layers; ++p) phys_visits[(size_t) p] = E.schedule->visit_count(p);
        if (!E.mc.open_expert_tier(budget, reserve, E.err, o.tier_rebalance, o.tier_min_slots,
                                   schedule_is_identity(*E.schedule) ? nullptr : &phys_visits))
            { std::fprintf(stderr, "ERR expert tier: %s\n", E.err.c_str()); return 3; }
        E.async_warmup_on = hydragen::hg_async_warmup_mode(
            E.mc.has_expert_ranking(),
            E.mc.host_expert_mode() == hydragen::ModelCore::HostExpertMode::kHybrid,
            boot_res_async, boot_route_prior);
        E.async_warmup_slice = hydragen::hg_async_warmup_slice_slots();
        if (E.async_warmup_on) {
            E.mc.begin_async_warmup();
            E.async_warmup_logged_done = E.mc.warmup_complete();
            std::fprintf(stderr, "hydragen serve warmup: async=1 target_slots=%lld slice_slots=%lld ranked_pairs=%zu\n",
                         (long long) E.mc.expert_slots_live(), (long long) E.async_warmup_slice,
                         E.mc.expert_ranking().size());
        } else {
            if (!E.mc.fill_expert_tier(E.err))
                { std::fprintf(stderr, "ERR expert tier fill: %s\n", E.err.c_str()); return 3; }
            E.async_warmup_logged_done = true;
        }
        // §355 M2-C: the profile-ranked pinned-hot host complement, immediately after the fill -
        // pin_cache_complement defines the complement as the experts NO VRAM slot holds and refuses until
        // the tier is fully filled (expert_source.cpp:3583).  kArena and kMmap no-op and return true, so
        // the shipped path pays one virtual-free branch and prints nothing new.
        if (!E.mc.pin_host_expert_tier(E.err))
            { std::fprintf(stderr, "ERR host expert pin: %s\n", E.err.c_str()); return 3; }
    }
    if (!E.hook.open(E.mc, E.kv, E.states, hc, E.err)) { std::fprintf(stderr, "ERR hook open: %s\n", E.err.c_str()); return 3; }
    if (!E.boot_loaded_usage.empty()) {
        E.hook.seed_expert_usage(E.boot_loaded_usage, E.boot_loaded_usage_windows);
        std::vector<float>().swap(E.boot_loaded_usage);
    }
    // §353 M2-B BasinKV: wire the host arenas into the hook.  With the switch off the arena is closed and this
    // passes null, which is the posture every shipped attention pool already carries (four null host fields,
    // the shipped kernel instantiation).
    E.hook.set_basin_kv(E.basin_on ? &E.basin : nullptr);
    // M19-L: load and attach Strata dual-coda loop adapter when --loop-adapter is given (0 B / 0 stderr when omitted).
    if (!o.loop_adapter.empty()) {
        StrataLoopConfig lcfg;
        lcfg.path = o.loop_adapter;
        lcfg.num_passes = o.loop_passes;
        LoopCodaMode cm = LoopCodaMode::kUniversal;
        if (!parse_loop_coda_mode(o.loop_coda, cm)) {
            std::fprintf(stderr, "ERR --loop-coda: invalid mode '%s'\n", o.loop_coda.c_str());
            return 3;
        }
        lcfg.coda = cm;
        lcfg.think_end_id = o.loop_think_end_id;
        lcfg.direct_t1 = o.loop_direct_t1;
        if (lcfg.direct_t1 == -1) {
            const char* ev = hg_env("HG_LOOP_DIRECT_T1");
            if (ev && *ev) {
                std::string lv = ev;
                for (char& ch : lv) if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
                if (lv == "1" || lv == "on" || lv == "true") lcfg.direct_t1 = 1;
                else if (lv == "0" || lv == "off" || lv == "false") lcfg.direct_t1 = 0;
            }
        }
        auto fail_loop = [&]() -> int {
            E.loop_adapter.close();
            E.loop_adapter_on = false;
            if (E.state_io_on) { E.state_io.close(); E.state_io_on = false; }
            E.ex.close(); E.hook.close();
            if (E.basin_on) { E.basin.close(); E.basin_on = false; }
            E.kv.close(); E.states.close(); E.pool.close(); E.mc.close();
            return 3;
        };
        const auto& g = E.mc.geometry();
        if (!E.loop_adapter.load(lcfg, g.n_layers, g.n_embd, g.hc, E.err)) {
            std::fprintf(stderr, "ERR --loop-adapter load: %s\n", E.err.c_str());
            return fail_loop();
        }
        if (!E.hook.set_loop_adapter(&E.loop_adapter, E.err)) {
            std::fprintf(stderr, "ERR hook set_loop_adapter: %s\n", E.err.c_str());
            return fail_loop();
        }
        E.loop_adapter_on = E.loop_adapter.active();
    }
    // M12-B: open & load pluggable GPU LoRA adapter bank (0 B when no --lora is supplied).
    {
        std::string vspec = o.visit_lora;
        if (vspec.empty()) {
            const char* ev = hg_env("HG_VISIT_LORA");
            if (ev && *ev) vspec = ev;
        }
        if (!o.loras.empty() || !vspec.empty()) {
            if (!E.lora.open(E.rg.n_layers, E.n_visits, E.err)) {
                std::fprintf(stderr, "ERR lora open: %s\n", E.err.c_str());
                return 3;
            }
            for (const std::string& spec : o.loras) {
                std::string name, path;
                const size_t eq = spec.find('=');
                if (eq != std::string::npos && eq > 0) {
                    name = spec.substr(0, eq);
                    path = spec.substr(eq + 1);
                } else {
                    path = spec;
                    const size_t sl = path.find_last_of("/\\");
                    const std::string base = (sl == std::string::npos) ? path : path.substr(sl + 1);
                    const size_t dot = base.find_last_of('.');
                    name = (dot == std::string::npos || dot == 0) ? base : base.substr(0, dot);
                }
                if (E.lora.load_gguf(path, name, E.rg.n_layers, E.rg.n_expert, E.rg.n_embd, E.err) < 0) {
                    std::fprintf(stderr, "ERR --lora '%s': %s\n", spec.c_str(), E.err.c_str());
                    return 3;
                }
            }
            if (!vspec.empty() && !E.lora.parse_and_set_visit_loras(vspec, E.err)) {
                std::fprintf(stderr, "ERR --visit-lora '%s': %s\n", vspec.c_str(), E.err.c_str());
                return 3;
            }
            if (!E.lora.finalize_device(E.err)) {
                std::fprintf(stderr, "ERR lora finalize: %s\n", E.err.c_str());
                return 3;
            }
            E.lora_on = E.lora.active();
            if (E.lora_on) {
                if (!E.hook.set_lora_adapter(&E.lora, E.err)) {
                    std::fprintf(stderr, "ERR hook set_lora_adapter: %s\n", E.err.c_str());
                    return 3;
                }
                const LoraCensus lc = E.lora.census();
                std::fprintf(stderr, "hydragen serve lora: adapters=%lld max_rank=%lld dense=%lld moe=%lld "
                                     "visit_overrides=%lld vram=%.2f MiB scratch=%.2f MiB\n",
                             (long long) lc.adapters_loaded, (long long) lc.max_rank,
                             (long long) lc.dense_matrices, (long long) lc.moe_layers,
                             (long long) lc.visit_overrides, lc.vram_bytes / (1024.0 * 1024.0),
                             E.hook.lora_scratch_bytes() / (1024.0 * 1024.0));
                std::fflush(stderr);
            }
        }
    }
    // §343 M4-2 / M11-A1: enable_taps ONLY when the active drafter consumes hidden taps (!token_only()).
    // Token-only drafters (NgramSuffixAdapter) and SPEC-OFF leave tap_bytes == 0.
    const bool drafter_needs_taps = E.draft_on && E.drafter && !E.drafter->taps().token_only();
    if (drafter_needs_taps && !E.hook.enable_taps(E.drafter->taps().layer_ints(), E.err)) {
        std::fprintf(stderr, "ERR enable_taps: %s\n", E.err.c_str());
        return 3;
    }
    // v0.4.0 M18-C: verified tap flight recorder (default-OFF: zero allocs, zero CUDA calls, zero stderr lines).
    {
        const std::string tap_dir = !E.o.record_draft_taps.empty() ? E.o.record_draft_taps : hg_tap_capture_dir();
        if (!tap_dir.empty()) {
            if (drafter_needs_taps) {
                E.tap_rec_layers = E.drafter->taps().layer_ints();
            } else {
                const char* ev = hg_env("HG_TAP_LAYERS");
                if (ev && *ev) {
                    std::istringstream ls(ev);
                    std::string tok;
                    while (std::getline(ls, tok, ',')) {
                        if (tok.empty()) continue;
                        const int li = atoi(tok.c_str());
                        if (li >= 0 && li < (int) E.rg.n_layers) E.tap_rec_layers.push_back(li);
                    }
                }
                if (E.tap_rec_layers.empty()) {
                    const int def_layers[] = {5, 15, 25, 35, 45};
                    for (int li : def_layers) {
                        if (li < (int) E.rg.n_layers) E.tap_rec_layers.push_back(li);
                    }
                    if (E.tap_rec_layers.empty()) E.tap_rec_layers.push_back(0);
                }
                if (!E.hook.enable_taps(E.tap_rec_layers, E.err)) {
                    std::fprintf(stderr, "ERR enable_taps: %s\n", E.err.c_str());
                    return 3;
                }
            }
            hydragen::TapFlightRecorder::Config tcfg;
            tcfg.dir = tap_dir;
            tcfg.tap_layers = E.tap_rec_layers;
            tcfg.n_embd = (uint32_t) E.rg.n_embd;
            tcfg.vocab_size = (uint32_t) E.rg.vocab_size;
            tcfg.budget_bytes = E.o.tap_capture_budget_mib > 0
                ? (E.o.tap_capture_budget_mib << 20) : hg_tap_capture_budget_bytes();
            tcfg.shard_bytes = E.o.tap_capture_shard_mib > 0
                ? (E.o.tap_capture_shard_mib << 20) : hg_tap_capture_shard_bytes();
            tcfg.ring_slots = 192;
            if (!E.tap_rec.open(tcfg, E.err)) {
                std::fprintf(stderr, "ERR tap_capture open: %s\n", E.err.c_str());
                return 3;
            }
            E.tap_rec_row_floats = E.tap_rec.row_floats();
            if (cudaStreamCreateWithFlags(&E.tap_rec_stream, cudaStreamNonBlocking) != cudaSuccess) {
                E.tap_rec.close();
                std::fprintf(stderr, "ERR tap_capture stream create failed\n");
                return 3;
            }
            if (cudaHostAlloc((void**) &E.tap_stage_host,
                              16 * E.tap_rec_row_floats * sizeof(float),
                              cudaHostAllocDefault) != cudaSuccess) {
                cudaStreamDestroy(E.tap_rec_stream);
                E.tap_rec_stream = nullptr;
                E.tap_rec.close();
                std::fprintf(stderr, "ERR tap_capture staging alloc failed\n");
                return 3;
            }
            E.tap_rec_on = true;
            const std::string stride_str = E.o.tap_capture_stride > 0
                ? std::to_string(E.o.tap_capture_stride) : std::string("auto");
            std::fprintf(stderr, "hydragen serve tap_capture: dir=%s layers=%zu budget_mib=%lld shard_mib=%lld stride=%s\n",
                         tap_dir.c_str(), E.tap_rec_layers.size(),
                         (long long) (tcfg.budget_bytes >> 20), (long long) (tcfg.shard_bytes >> 20),
                         stride_str.c_str());
            std::fflush(stderr);
        }
    }
    E.watch_draft_model = E.o.watch_draft_model || hg_watch_draft_model_on();
    if (E.watch_draft_model && E.draft_on && !E.o.draft_model.empty()) {
        E.active_draft_model_path = E.o.draft_model;
        std::error_code ec;
        const auto mt = std::filesystem::last_write_time(E.active_draft_model_path, ec);
        if (!ec) { E.watch_last_mtime = mt; E.watch_have_mtime = true; }
    }
    std::vector<LayerHook*> hs((size_t) E.n_visits, &E.hook);
    if (!E.ex.open((int) E.n_visits, hs, E.err)) { std::fprintf(stderr, "ERR executor open: %s\n", E.err.c_str()); return 3; }
    // M10-A: bind execution stream so update_pages / update_pages_basin use batched async pinned H2D on E.ex.stream().
    E.hook.set_exec_stream(E.ex.stream());

    // §351 (351 M5-A2): the second lane.  M6 (§436) flips HG_PINGPONG to default ON (min_t 4, the g351
    // validated posture); an explicit HG_PINGPONG=0 (env_bool, so =0 really turns it off) restores the arm
    // exactly: with it off NOTHING below allocates - E.hook_b stays closed, no streams or events are
    // created, hookb_vram_mib stays 0.0, and the census prints on=0 windows=0 - the pre-M6 shipped serve,
    // byte-identical (law #4402).  With it on, hook B borrows every shared thing from hook A - the CPU expert
    // pool, the RoPE tables, the PLE table, the single ResidencyService, and the streams map itself, so one
    // bind_stream/update_pages surface covers both lanes and no per-stream staging is ever duplicated - and
    // owns only its window buffers, its publish events and its captured graphs, exactly the split the 350
    // probe certified.
    E.pingpong = hg_pingpong_on();
    E.pp_min_t = (int) std::max<int64_t>(2, hg_pingpong_min_t());
    // v0.4.0 M13-A Lane 2, shipped by Lane 2c: the QaSplit interleave lever is default ON (HG_PREFILL_INTERLEAVE=0
    // is the opt-out) and its slice WIDTH is resolved rather than configured.  Both are read once at boot into
    // Engine state so the main loop never queries the environment on the decode side of a window, and
    // HG_QASPLIT_SMIN keeps its shipped 0.25 floor.  HG_INTERLEAVE_CHUNK_TOKENS now means `auto` unless an
    // operator sets a positive integer: unset, empty, "auto"/"AUTO" or any value <= 0 all resolve through
    // v2_resolve_interleave_slice_tokens, which hands 1,536-token sub-chunks to a dense model or to a MoE whose
    // routed experts are >= 85% VRAM-resident, and the whole prefill_chunk to a host-streaming MoE - where a fine
    // slice re-prices the cold-expert PCIe sweep once per slice (+114% H2D per prefill token, measured).  A
    // positive N stays a hard operator override.  open_expert_tier has already run, so both residency figures
    // below are the live ones.
    E.il_on = hg_env_bool("HG_PREFILL_INTERLEAVE", true);
    E.il_smin = hg_env_f64("HG_QASPLIT_SMIN", 0.25);
    E.il_smin_auto = hg_qasplit_smin_auto(); if (E.il_smin_auto) E.il_smin = 0.25;
    E.prefix_tokens_auto = hg_prefix_tokens_auto(o.prefix_tokens_auto);
    refresh_auto_prefix_tokens(E, 1);
    E.co_defer_auto = hg_coalesce_defer_auto();
    {
        const bool xover_auto = E.pingpong && E.specpilot && E.draft_on &&
                                hg_specpilot_crossover_auto(o.cli_specpilot_mode == 2);
        const int64_t total_routed = (int64_t) E.rg.n_layers * (int64_t) E.rg.n_expert;
        const int xover_max_c = (E.drafter && E.drafter->taps().token_only()) ? 6 : 4;
        // v0.4.5 Stage C1.3: the crossover controller is pure-empirical now - high_vram_ only seeds
        // the pp_win_prior fallback for a C with no ping-pong samples yet, and the guard-2 probe
        // measures that C on hardware instead.  The startup figure no longer latches the selector.
        E.sp_xover.configure(xover_auto, xover_max_c, false, E.pp_min_t);
        E.decode_hit_ewma = total_routed > 0
            ? std::clamp((double) E.mc.expert_slots_live() / (double) total_routed, 0.0, 1.0)
            : 1.0;
        if (E.sp_sched) E.sp_sched->set_solo_miss_rate(1.0 - E.decode_hit_ewma);
    }
    {
        int64_t il_env_slice = 0;
        E.il_env_explicit = hydragen::hg_interleave_chunk_tokens_env(il_env_slice);
        const auto& il_geo = E.mc.runtime_geometry();
        E.il_slice_tokens = hydragen::v2_compute_auto_interleave_slice_tokens(
            il_env_slice, E.il_env_explicit, E.o.prefill_chunk, E.geo.page_tokens,
            0, E.il_win_ms_ewma, E.il_pre_ms_per_tok_ewma, 40.0, E.mc.expert_slots_live(),
            (int64_t) il_geo.n_layers * (int64_t) il_geo.n_expert);
    }
    // M13-B Lane 2b: wire HG_PF_SM_RESERVE (default 0 = off).  Off costs nothing: the SM-count attribute is
    // queried only when the lever is set, so the shipped posture issues zero extra CUDA calls.
    E.pf_sm_reserve = (int) hg_env_i64("HG_PF_SM_RESERVE", 0);
    if (E.pf_sm_reserve > 0) {
        if (cudaDeviceGetAttribute(&E.device_sms, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess
                || E.device_sms <= 0) {
            cudaGetLastError();
            std::fprintf(stderr, "HG_PF_SM_RESERVE: SM count unavailable, lever off\n");
            E.pf_sm_reserve = 0;
        }
    }
    if (E.pingpong) {
        CompositionHook::Config bc = hc;
        bc.shared_pool = E.hook.expert_pool();
        bc.shared_rope_cos = const_cast<float*>(E.hook.rope_cos());
        bc.shared_rope_sin = const_cast<float*>(E.hook.rope_sin());
        bc.shared_ple = (E.hook.ple_table() && E.hook.ple_table()->is_open()) ? E.hook.ple_table() : nullptr;
        bc.shared_res_svc = E.hook.residency_service();
        bc.shared_streams = &E.hook.streams_map();
        bc.window_max_t = 4;                 // lane cap: C4 -> 2+2 ... C8 -> 4+4, all inside kGraphMaxT
        bc.residency.enabled = false;        // hook A owns the epoch; hook B only mirrors its view
        bc.allow_whole_step_graph = false;   // M15: ping-pong lane B allocates 0 B of whole-step buffers
        bc.pcie_auto = false;
        bc.pcie_frac = 0.0;
        size_t pf0 = 0, pt0 = 0, pf1 = 0, pt1 = 0;
        cudaMemGetInfo(&pf0, &pt0);
        auto fail_pp = [&]() {
            if (E.state_io_on) { E.state_io.close(); E.state_io_on = false; }
            if (E.hook_b_open) { E.hook_b.close(); E.hook_b_open = false; }
            reap_basin_spills(E, true);
            for (cudaEvent_t ev : E.basin_ev_free_) cudaEventDestroy(ev);
            E.basin_ev_free_.clear();
            if (E.basin_spill_stream_) { cudaStreamDestroy(E.basin_spill_stream_); E.basin_spill_stream_ = nullptr; }
            E.ex.close(); E.hook.close();
            if (E.loop_adapter_on) { std::string derr; E.hook.set_loop_adapter(nullptr, derr); E.loop_adapter.close(); E.loop_adapter_on = false; }
            if (E.lora_on) { E.lora.close(); E.lora_on = false; }
            if (E.basin_on) { E.basin.close(); E.basin_on = false; }
            E.kv.close(); E.states.close(); E.pool.close(); E.mc.close();
            return 3;
        };
        if (!E.hook_b.open(E.mc, E.kv, E.states, bc, E.err)) {
            std::fprintf(stderr, "ERR hook_b open: %s\n", E.err.c_str()); return fail_pp();
        }
        cudaMemGetInfo(&pf1, &pt1);
        E.hookb_vram_mib = (double) (pf0 - pf1) / (1024.0 * 1024.0);
        E.hook_b_open = true;
        // §353 M2-B BasinKV: lane B reads the SAME per-stream page tables hook A owns (§351 shared streams), so
        // a slot that spilled and then runs a window on lane B must see the same host arenas.  Null when off.
        E.hook_b.set_basin_kv(E.basin_on ? &E.basin : nullptr);
        if (E.lora_on && !E.hook_b.set_lora_adapter(&E.lora, E.err)) {
            std::fprintf(stderr, "ERR hook_b set_lora_adapter: %s\n", E.err.c_str());
            return fail_pp();
        }
        if (E.loop_adapter_on && !E.hook_b.set_loop_adapter(&E.loop_adapter, E.err)) {
            std::fprintf(stderr, "ERR hook_b set_loop_adapter: %s\n", E.err.c_str());
            return fail_pp();
        }
        if (E.tap_rec_on && !E.hook_b.enable_taps(E.tap_rec_layers, E.err)) {
            std::fprintf(stderr, "ERR hook_b enable_taps: %s\n", E.err.c_str());
            return fail_pp();
        }
        if (cudaStreamCreateWithFlags(&E.pp_stream_b_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&E.pp_side_a_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&E.pp_side_b_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&E.pp_ev_join_a_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&E.pp_ev_fetch_a_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&E.pp_ev_join_b_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&E.pp_ev_fetch_b_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&E.pp_ev_b_done_, cudaEventDisableTiming) != cudaSuccess) {
            std::fprintf(stderr, "ERR pingpong lane alloc: %s\n", cudaGetErrorString(cudaGetLastError()));
            return fail_pp();
        }
        std::fprintf(stderr, "hydragen serve: 351 M5-A2 ping-pong ON - min_t %d, lane cap %d, "
                             "hook_b borrows pool/rope/ple/res_svc/streams, hookb_vram_mib %.1f\n",
                     E.pp_min_t, E.hook_b.window_cap(), E.hookb_vram_mib);
        std::fflush(stderr);
    }

    // The end-of-reply ids for this tokenizer family (the same set serve/server.py's end_token_ids derives).
    E.eos_ids = {248046, 248044};
    if (!o.eos_ids.empty()) {
        E.eos_ids.clear();
        for (int64_t e : o.eos_ids) E.eos_ids.push_back(e);
        // stdout is the protocol pipe and it is fully buffered: a banner id printed there
        // glues itself onto the front of the first INFO line (" 1000000INFO ..."), the
        // server's INFO parse misses batch_slots, and every request falls to the solo GEN
        // path - the §327 C4 serialization.  The whole banner belongs on stderr.
        std::fprintf(stderr, "eos ids:");
        for (int64_t e : o.eos_ids) std::fprintf(stderr, " %lld", (long long) e);
        std::fprintf(stderr, " (from --eos-ids; an id above the vocab means no EOS cut)\n");
    }
    // The wrapper sends sampling keys the v2 core has no answer for.  They are named here and counted in the
    // census; a gate that reads a penalty off the config must be able to see that nothing applied it.
    std::fprintf(stderr, "ignored sampling keys (v2 core has no path for them): pen_from, penalty_repeat, "
                "penalty_freq, penalty_presence, min_p, slot_read, hold\n");
    if (o.max_new_default > 0) std::fprintf(stderr, "max-new default: %lld cells\n", (long long) o.max_new_default);
    // v0.3.5 Lane 2 (--vision): resolve the id every image-pad run in a prompt is made of.  The model names it
    // <arch>.ple.image_token_id - the key llama-arch.cpp:316 defines, the split loader reads at
    // src/split/src/model.cpp:1349 and the pre-v2 engine's PLE comment names at program/generate.cpp:15565.  A
    // shard that does not carry the key falls back to the id that engine hardcodes for this family (248056),
    // said out loud here; an id outside this model's vocabulary - or no id at all - leaves image_pad_id at -1,
    // and every GENI / BGENI line is refused with that reason rather than guessed at.  With no --vision none
    // of this runs and nothing else about the boot changes.
    if (o.vision) {
        // `mc` is the ModelCore::Config this boot loaded (hydragen_serve.cpp main): ModelCore keeps no public
        // copy of the shard list, so the Config is where the shards to read the key from are named.
        for (const std::string& sp : mc.native_shards) {
            try {
                const strata::GgufFile sf(sp);
                const strata::MetaValue* arch = sf.get("general.architecture");
                if (!arch || arch->type != strata::MetaType::STRING) continue;
                const strata::MetaValue* v = sf.get(arch->s + ".ple.image_token_id");
                if (v && v->is_num() && v->num() >= 0.0 && v->num() < (double) (1ll << 31)) {
                    E.image_pad_id = (int64_t) v->num();
                    break;
                }
            } catch (...) {
                continue;   // a shard that will not parse is not the one to read a key from
            }
        }
        if (E.image_pad_id < 0 && E.rg.vocab_size > 248056) {
            E.image_pad_id = 248056;   // program/generate.cpp:15565 (kImagePad): the shipped fallback
            std::fprintf(stderr, "hydragen serve: vision: no <arch>.ple.image_token_id in the model shard; "
                                 "using the shipped image token id 248056\n");
        }
        if (E.image_pad_id < 0 || E.image_pad_id >= E.rg.vocab_size) {
            std::fprintf(stderr, "hydragen serve: vision: no usable image token id for this model "
                                 "(vocabulary %lld); every GENI / BGENI line will be refused\n",
                         (long long) E.rg.vocab_size);
            E.image_pad_id = -1;
        } else {
            std::fprintf(stderr, "hydragen serve: vision: image token id %lld; GENI / BGENI embeddings are "
                                 "proved at admission and refused whole when they do not hold\n",
                         (long long) E.image_pad_id);
        }
        std::fflush(stderr);
    }

    // U7: the live tier's slot count, not the profile fill.  expert_tier_filled() reads the residents, so a
    // boot without --expert-profile (the shipped profile is cut for a different artifact and read_expert_profile
    // refuses the mismatch) prints 0 and the Monitor's "Experts in VRAM" cell goes blank even though the
    // expert cache is configured and resident.  expert_slots_live() is populated either way.
    std::fprintf(stderr, "expert cache %lld slots\n", (long long) E.mc.expert_slots_live());
    std::fprintf(stderr, "epoch cache: %s (v2 residency: profile fill, then L4 epoch swap every %lld windows)\n",
                hc.residency.enabled ? "on" : "off", (long long) hc.residency.epoch_windows);
    // §331: name the armed policy on stderr (stdout is the protocol pipe - §327).  A board that does not print
    // which levers it ran cannot be compared against the 331m baseline it is supposed to beat.
    if (hc.residency.enabled)
        std::fprintf(stderr, "residency policy 331: global_slots %lld profile_prior %lld refill_full %lld "
                             "ewma_permille %lld lru %lld (0 = the shipped epoch rule) | swaps_per_epoch %lld | "
                             "adapt_law %lld decay %.3f floor %.2f gain %.2f (cadence %lld) | "
                             "verify budget %lld per decision stride %lld\n",
                     (long long) hc.residency.global_slots, (long long) hc.residency.profile_prior,
                     (long long) hc.residency.refill_full,
                     (long long) hc.residency.ewma_permille, (long long) hc.residency.lru_victim,
                     (long long) hc.residency.max_swaps_per_epoch,
                     (long long) hc.residency.adapt_law, (double) hc.residency.adapt_decay,
                     (double) hc.residency.adapt_floor, (double) hc.residency.adapt_gain,
                     hc.residency.adapt_law > 0 ? 1LL : (long long) hc.residency.epoch_windows,
                     (long long) hc.residency.verify_per_epoch, (long long) hc.residency.verify_stride);
    // §331f: name the routing prior on stderr.  STRATA_ROUTE_PRIOR unset resolves to 0.000 = the shipped routing
    // (route_prior_default has been 0 on every card since the owner decision of 2026-10-29, #4402); the frozen
    // v0a-v3 arms pass 0.8.  A board that does not print its lambda cannot be compared against them.
    std::fprintf(stderr, "route prior 331f: STRATA_ROUTE_PRIOR lambda %.3f (%s)\n", (double) E.hook.route_prior(),
                 E.hook.route_prior() > 0.0f ? "cache-conditioned top-10 on the decode windows"
                                             : "off - the shipped routing");
    std::fprintf(stderr, "residency break: %s at the prompt->decode transition (epoch swap budget floor %lld)\n",
                o.res_break_swaps >= 0 ? "on" : "off", (long long) o.res_break_swaps);
    std::fprintf(stderr, "prefix cache: %s (%lld conversations, %lld boundaries each, %lld pinned KV tokens; a "
                        "cached turn starts at a sealed page boundary with the pages and the stream state "
                        "adopted)\n",
                o.prefix_cache ? "on" : "off", (long long) o.prefix_cache_entries,
                (long long) o.prefix_cache_depth, (long long) E.o.prefix_cache_tokens);
    // §335-P2B-2: the flipped prefix posture has to be readable from the log, not inferred from the binary.
    std::fprintf(stderr, "prefix levers (§335-P2B-2): entries %lld touch %d chunk_save %d no_reown %d touch_owner %d\n",
                 (long long) o.prefix_cache_entries, (int) prefix_touch_on_adopt(), (int) prefix_chunk_save(),
                 (int) prefix_no_reown(), (int) prefix_touch_owner());
    // §336-A: name the resolved defect-fix posture the same way - one line, readable from the arm log.
    std::fprintf(stderr, "prefix fix (§336-A): PREFIX_FIX %d (adopted ancestors live outside the depth trim; "
                        "checkpoint owner = per-request id)\n", (int) prefix_fix());
    // §336-A amendment: the VRAM headroom guard, same readability rule.
    std::fprintf(stderr, "vram guard (§336-A): VRAM_GUARD %d (admission + every window keep >= 512 MiB card "
                        "free; the expert tier's tail segments pay)\n", (int) vram_guard());
    // §336-B2: the two new postures, named the same way - the elasticity's other direction and the window
    // share fix.  A board that cannot see which posture it ran cannot be scored against the bae1d34d ctl.
    std::fprintf(stderr, "vram elastic (§336-B2): VRAM_ELASTIC %d (at slot end with <=1 active stream, parked "
                        "KV chunks go to the driver and the expert tier grows back toward full; 512+128 MiB "
                        "hysteresis)\n", (int) vram_elastic());
    std::fprintf(stderr, "sched prefill share (§336-B2): SCHED_PREFILL_SHARE %d (window share = "
                        "(kWindowMaxT - decoding streams) / prefilling streams, not kWindowMaxT / all feeding "
                        "streams)\n", (int) sched_prefill_share());
    std::fprintf(stderr, "prompt chunk: %lld cell%s (<=256: window rows per stream; >256: N_fresh > 256 routed "
                         "to BulkPrefillPass up to %lld rows)\n",
                 (long long) o.prefill_chunk, o.prefill_chunk == 1 ? "" : "s", (long long) o.prefill_chunk);
    // §349 M3-3: --batch auto's admission floor, calibrated from the tier THIS boot mapped rather than from a
    // number an operator typed.  The auto posture's law is that the engine keeps enough of the expert tier
    // standing for the decode path while a bulk pass runs: three quarters of the boot tier, never below the
    // 4,352 MiB the 348 boards showed funds, and never within 512 MiB of the boot figure (a floor that high
    // refuses everything).  An explicit HG_ADMIT_MIN_TIER_MIB always wins.  The banner is the
    // engagement proof the 4A arm reads - a posture that did not land shows no line, not a silent miss.
    if (o.batch_auto) {
        const int64_t boot_tier_mib = (int64_t) (E.mc.expert_tier_bytes() >> 20);
        // The precedence lives in the graded predicate, not in an if here: an explicit env passes straight
        // through, an unset one calibrates.
        E.admit_min_tier_mib = v2_auto_admit_floor(boot_tier_mib, E.admit_min_tier_mib, admit_floor_from_env);
        std::fprintf(stderr, "hydragen serve batch=auto -> slots=%d auto_admit_min_tier_mib=%lld (boot_tier=%lld MiB%s)\n",
                     o.batch, (long long) E.admit_min_tier_mib, (long long) boot_tier_mib,
                     admit_floor_from_env ? ", HG_ADMIT_MIN_TIER_MIB explicit" : "");
        std::fflush(stderr);
    }
    {
        size_t f0 = 0, t0 = 0;
        cudaMemGetInfo(&f0, &t0);
        // v0.3.2 release cut: HYDRAGEN_VERSION comes from engine/CMakeLists.txt
        // (add_compile_definitions); the fallback keeps a hand-compiled TU honest to the same figure.  The
        // INFO line is the protocol surface server.py parses (INFO key=value -> self.info, engine= wins for
        // the version at server.py), and the posture keys carry the flipped defaults' engagement into the
        // wrapper and the Monitor without a second census read.
#ifndef HYDRAGEN_VERSION
#define HYDRAGEN_VERSION "0.4.5"
#endif
        // §v0.3.3 Stage B 4b: when the MTP drafter is active - standalone, or as the hybrid's neural
        // member - the engine names it "mtp" natively, so server.py's shipped draft_mode mapping yields
        // drafting=mtp / drafting_note="Drafting: mtp" with no server change; the residency keys ride
        // the same line into the /metrics engine block.  Every other drafter reports its own name
        // byte-identically (dflash2/hybrid/ngram/none), and with no MTP active neither line below
        // carries an mtp_* key at all (the empty tail keeps the default surfaces byte-identical).
        const hydragen::MtpCensusFacts mtp_facts =
            (E.draft_on && E.drafter) ? E.drafter->mtp_census() : hydragen::MtpCensusFacts{};
        const char* draft_mode = mtp_facts.present
                                     ? "mtp"
                                     : ((E.draft_on && E.drafter) ? E.drafter->name() : "none");
        std::string mtp_info_tail;
        if (mtp_facts.present) {
            mtp_info_tail = std::string(" mtp_active=1 mtp_backend=") + mtp_facts.backend +
                            " mtp_experts=" + mtp_facts.residency +
                            " mtp_total_vram_mib=" + std::to_string(mtp_facts.total_vram_mib) +
                            " mtp_free_mib=" + std::to_string(mtp_facts.free_mib) +
                            " mtp_experts_mib=" + std::to_string(mtp_facts.experts_mib);
        }
        if (E.loop_adapter_on) {
            const StrataLoopMeta& lm = E.loop_adapter.meta();
            mtp_info_tail += " loop_adapter=1 loop_passes=" + std::to_string(E.loop_adapter.num_passes()) +
                             " loop_coda=" + loop_coda_mode_name(E.loop_adapter.coda_mode()) +
                             " loop_direct_t1=" + (E.loop_adapter.direct_t1_enabled() ? "1" : "0") +
                             " loop_core=" + std::to_string(lm.core_start) + ".." + std::to_string(lm.core_end - 1) +
                             " loop_coda_layers=" + std::to_string(lm.coda_start) + ".." + std::to_string(lm.coda_end - 1) +
                             " loop_vram_mib=" + std::to_string(E.loop_adapter.device_bytes() >> 20);
        }
        const long long co_n = hg_coalesce_prefill_n();
        std::fprintf(stderr, "hydragen serve: HydraGen engine=%s posture batch_auto=%d pingpong=%d "
                             "state_io=%d basinkv=%d host_experts=%s coalesce_prefill=%lld draft_mode=%s "
                             "spec_pilot=%d miss_gate=%d vision=%d\n",
                     HYDRAGEN_VERSION, (int) o.batch_auto, (int) E.pingpong, (int) E.state_io_on,
                     (int) E.basin_on, host_expert_mode_name(E.mc.host_expert_mode()), co_n, draft_mode,
                     (int) E.specpilot, (int) E.sp_miss_gate, (int) o.vision);
        std::fflush(stderr);
        std::printf("INFO engine=%s context=%lld kv=pages batch_slots=%d expert_slots=%lld "
                    "expert_cache_mib=%lld free_mib=%zu batch_auto=%d pingpong=%d state_io=%d basinkv=%d "
                    "host_experts=%s coalesce_prefill=%lld draft_mode=%s spec_pilot=%d vision=%d%s\n",
                    HYDRAGEN_VERSION,
                    // U7: expert_slots_live(), not expert_tier_filled() - a boot without --expert-profile fills
                    // no slots (the Monitor's "Experts in VRAM" cell went blank on the 0) while the cache is
                    // configured and resident; the live slot count is populated either way.
                    (long long) o.max_context, o.batch, (long long) E.mc.expert_slots_live(),
                    (long long) (E.mc.expert_tier_bytes() >> 20), f0 >> 20,
                    (int) o.batch_auto, (int) E.pingpong, (int) E.state_io_on, (int) E.basin_on,
                    host_expert_mode_name(E.mc.host_expert_mode()), co_n, draft_mode, (int) E.specpilot,
                    (int) o.vision, mtp_info_tail.c_str());
        // the same numbers for the log: INFO goes to the protocol pipe, and the runner's boot gates -
        // and every later reader of this arm's geometry - read the log file.
        std::fprintf(stderr,
                     "hydragen serve geometry: context=%lld kv=pages batch_slots=%d expert_slots=%lld "
                     "expert_cache_mib=%lld free_mib=%zu reserve_mib=%lld tier_mib=%lld\n",
                     // U7: the same live slot count as the INFO line above - a boot without --expert-profile
                     // reports the tier it has, not the zero residents a profile-less fill would show.
                     (long long) o.max_context, o.batch, (long long) E.mc.expert_slots_live(),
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
    E.last_live_census_ms = last_beat;

    while (!g_stop_run) {
        // v0.4.0 M13-A Lane 2: the interleave yield mark describes one pass (see Slot::bulk_yielded).  A slot that
        // yielded its slice gets its next slice from the bulk branch of the next pass, and in between it is an
        // ordinary active slot again - so the mark can never outlive the tick it describes, and a slot can never be
        // silently skipped twice.  Off lever: nothing has ever set the flag, so this is a load per slot.
        for (auto& r : E.slots) if (r.bulk_yielded) r.bulk_yielded = false;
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
                if (!(E.async_warmup_on && !E.mc.warmup_complete())) {
                    src.cv.wait_for(g, std::chrono::milliseconds(200));
                }
            }
            while (!src.q.empty()) { lines.push_back(src.q.front()); src.q.pop(); }
            if (src.eof && lines.empty() && !any) break;
        }
        for (const auto& l : lines) if (!handle_line(E, l, rng)) break;
        // Recompute `any` after handle_line so newly activated or closed slots take effect this tick.
        any = false;
        for (auto& r : E.slots) if (r.active) { any = true; break; }
        if (g_stop_run) break;
        if (E.pending_reload) {
            const std::string rp = E.pending_reload_path;
            const bool ew = E.pending_reload_emit_wire;
            E.pending_reload = false;
            E.pending_reload_path.clear();
            perform_drafter_reload(E, rp, ew);
        }
        poll_watch_draft_model(E);
        // §347 M3-1: a staged slot whose follower never arrives (the request died server-side after the
        // preslot was reserved) is ended after 60 s, so its stream, pages and pins come back.
        for (auto& r : E.slots)
            if (r.active && r.co_hold && now_ms() - r.co_since > 60000.0)
                end_slot(E, r, "co-stale", false);   // silent: no BGEN was ever answered on this slot

        if (!any) {
            pump_async_warmup_slice(E);
            // v0.3.2 U5: settle any burst-deferred runtime census once the engine goes idle.
            if (E.live_census_dirty && live_census_due(E)) {
                state_io_reap(E);
                emit_runtime_census(E);
            }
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
        bool il_did_decode = false;
        double il_win_t0 = 0.0;
        if (E.o.prefill_chunk > 256) {
            bool did_bulk = false;
            bool bulk_err = false;
            std::vector<int> bulked;   // §336-C1 (5): whose prime this pass's bulk_close belongs to
            // §347 M3-1: collect every prompt the bulk branch would route this pass.  If any of them is a
            // staged BCO prompt, the whole set rides ONE coalesced wave (shared open, inline dedup,
            // multi-segment passes); otherwise the shipped per-slot sequence runs untouched.
            std::vector<Slot*> pend;
            bool any_co = false;
            for (auto& r : E.slots) {
                if (!r.active || r.pos >= r.prompt_tokens) continue;
                if ((r.prompt_tokens - r.pos > 256 || vision_bulk_need(r) > r.pos) &&
                    r.pos % E.geo.page_tokens == 0 && r.cur.empty()) {
                    if (co_deferred(E, r)) continue;  // §347 round 4: hold the open until near-done peers land
                    pend.push_back(&r);
                    if (r.co_hold || r.co_staged) any_co = true;
                }
            }
            // v0.4.0 M13-A Lane 2: QaSplit interleave gate (HG_PREFILL_INTERLEAVE, default ON since Lane 2c).
            // When armed and
            // at least one non-held active slot is already decoding, sort pending bulk slots ascending by remaining
            // prompt tokens (SRPT, tie-break by slot id) and consult v2_qasplit_should_decode.  With E.il_on false
            // nothing below runs and the shipped bulk branch executes verbatim.
            int64_t il_slice_cap = 0;
            bool il_yield_to_decode = false;
            if (E.il_on && !pend.empty()) {
                int n_active_decoders = 0;
                for (const auto& s : E.slots)
                    if (s.active && !s.co_hold && s.pos >= s.prompt_tokens && s.pos < (int64_t) s.toks.size())
                        ++n_active_decoders;
                if (n_active_decoders > 0) {
                    std::sort(pend.begin(), pend.end(), [](const Slot* a, const Slot* b) {
                        const int64_t ra = a->prompt_tokens - a->pos;
                        const int64_t rb = b->prompt_tokens - b->pos;
                        return ra != rb ? ra < rb : a->id < b->id;
                    });
                    if (E.il_smin_auto) {
                        const double tpot_ms = (E.il_win_ms_ewma > 0.0)
                            ? (E.il_win_ms_ewma / (double) std::max(1, n_active_decoders))
                            : 25.0;
                        E.il_smin = hydragen::v2_compute_auto_qasplit_smin(tpot_ms, 40.0);
                    }
                    if (!E.il_env_explicit) {
                        E.il_slice_tokens = hydragen::v2_compute_auto_interleave_slice_tokens(
                            0, false, E.o.prefill_chunk, E.geo.page_tokens,
                            n_active_decoders, E.il_win_ms_ewma, E.il_pre_ms_per_tok_ewma, 40.0,
                            E.mc.expert_slots_live(), (int64_t) E.rg.n_layers * (int64_t) E.rg.n_expert);
                    }
                    if (v2_qasplit_should_decode(n_active_decoders, (int) pend.size(),
                                                 E.il_ewma_dec_ms, E.il_ewma_pre_ms,
                                                 E.il_smin, E.il_bulk_last)) {
                        il_yield_to_decode = true;
                        for (Slot* r : pend) r->bulk_yielded = true;
                        ++E.il_decode_ticks;
                        il_did_decode = true;
                        il_win_t0 = now_ms();
                    } else {
                        il_slice_cap = v2_interleave_slice_tokens(
                            E.o.prefill_chunk, E.il_slice_tokens, E.geo.page_tokens, n_active_decoders);
                        ++E.il_bulk_ticks;
                    }
                }
            }
            if (!il_yield_to_decode && !pend.empty()) {
                bool all_co_hold = true;
                double oldest_co_since = now_ms();
                for (Slot* r : pend) {
                    if (!r->co_hold) { all_co_hold = false; break; }
                    if (r->co_since > 0.0 && r->co_since < oldest_co_since) oldest_co_since = r->co_since;
                }
                if (all_co_hold && (now_ms() - oldest_co_since) < 50.0) {
                    std::unique_lock<std::mutex> g(src.m);
                    if (src.q.empty() && !src.eof) src.cv.wait_for(g, std::chrono::milliseconds(1));
                    continue;
                }
            }
            const int64_t bulk_rows_t0 = E.bulk_rows_executed_total;
            const double f3_bulk_t0 = (pend.empty() || il_yield_to_decode) ? 0.0 : now_ms();
            if (!il_yield_to_decode && (any_co || ((co_defer_on() || E.co_defer_auto || E.il_on) && pend.size() >= 2))) {
                // §347 round 5 (A3, ledger 7499feaf): with the defer guard on, >= 2 slots released together
                // ride ONE shared wave even when none is BCO-staged - the wave predicate no longer depends
                // on server.py emitting BCO lines (bco_cmds becomes report-only for round 5).
                // v0.3.5 Lane 5b: a coalesced wave never reads a segment's final partial page, so vision
                // slots whose picture runs into that tail page go through run_bulk_prefill_slot inside this
                // same did_bulk epoch instead of hitting run_coalesce_wave's refusal.
                std::vector<Slot*> wave_pend;
                std::vector<Slot*> solo_bulk_pend;
                wave_pend.reserve(pend.size());
                for (Slot* r : pend) {
                    const int64_t bound = ((r->prompt_tokens - 1) / E.geo.page_tokens) * E.geo.page_tokens;
                    if (vision_bulk_need(*r) <= bound) wave_pend.push_back(r);
                    else solo_bulk_pend.push_back(r);
                }
                if (!(wave_pend.size() >= 2 || any_co)) {
                    for (Slot* r : wave_pend) solo_bulk_pend.push_back(r);
                    wave_pend.clear();
                }
                if (!wave_pend.empty()) {
                    did_bulk = true;
                    if (prime_diag()) for (Slot* r : wave_pend) bulked.push_back(r->id);
                    if (!run_coalesce_wave(E, wave_pend, il_slice_cap)) {
                        for (Slot* r : wave_pend)
                            if (r->active) end_slot(E, *r, "error", !r->co_hold);
                        bulk_err = true;
                    }
                }
                if (!(il_slice_cap > 0 && did_bulk)) {
                    for (Slot* r : solo_bulk_pend) {
                        did_bulk = true;
                        if (prime_diag()) bulked.push_back(r->id);
                        if (!run_bulk_prefill_slot(E, *r, il_slice_cap)) {
                            end_slot(E, *r, "error");
                            bulk_err = true;
                        }
                        if (il_slice_cap > 0) break;   // one slice per interleave bulk tick
                    }
                }
            } else if (!il_yield_to_decode) {
                for (Slot* r : pend) {
                    did_bulk = true;
                    if (prime_diag()) bulked.push_back(r->id);
                    if (!run_bulk_prefill_slot(E, *r, il_slice_cap)) {
                        end_slot(E, *r, "error");
                        bulk_err = true;
                    }
                    if (il_slice_cap > 0) break;   // one slice of the front SRPT slot per interleave bulk tick
                }
            }
            if (did_bulk) {
                std::string cerr;
                const bool tele_was_released = E.hook.tier_released();
                const double tele_c0 = v2_tele() ? now_ms() : 0.0;
                const double pr_c0 = prime_diag() ? now_ms() : 0.0;
                const bool okc = E.hook.bulk_close(E.ex.stream(), cerr);
                pp_refresh_b(E);   // §351 refresh point (c): bulk_close restored the tier, the map moved
                if (prime_diag()) {
                    // One close serves the whole pass; every slot that bulked in it carries it, because the
                    // prime line is per request.  pr_t_close anchors the tail-window span below.
                    const double pr_c1 = now_ms();
                    for (int sid : bulked) {
                        Slot& br = E.slots[(size_t) sid];
                        if (!br.active || !br.pr_bulk) continue;
                        br.pr_close += pr_c1 - pr_c0;
                        br.pr_t_close = pr_c1;
                    }
                }
                if (v2_tele() && tele_was_released) {
                    const double ms = now_ms() - tele_c0;
                    E.ms_bulk_close_sum += ms; ++E.bulk_closes;
                    if (okc) E.hook.note_tier_restore(ms);
                    std::fprintf(stderr, "v2 tele bulk_close: %.1f ms (tier live again: %d)\n",
                                 ms, E.hook.tier_released() ? 0 : 1);
                    std::fflush(stderr);
                }
                if (!okc) {
                    std::fprintf(stderr, "hydragen serve bulk: bulk_close failed: %s\n", cerr.c_str());
                    std::fflush(stderr);
                }
                // v0.2.1 F3: charge the full bulk_prefill + bulk_close stall to every already-admitted slot
                // that sat paused while peers ran prefill.
                const double f3_bulk_wall = now_ms() - f3_bulk_t0;
                const int64_t bulk_rows_done = E.bulk_rows_executed_total - bulk_rows_t0;
                if (bulk_rows_done > 0 && f3_bulk_wall > 0.0) {
                    const double sample = f3_bulk_wall / (double) bulk_rows_done;
                    E.il_pre_ms_per_tok_ewma = (E.il_pre_ms_per_tok_ewma > 0.0)
                        ? (0.70 * E.il_pre_ms_per_tok_ewma + 0.30 * sample)
                        : sample;
                }
                if (f3_bulk_wall > 0.0) {
                    for (auto& s_r : E.slots)
                        if (s_r.active && s_r.admission_done) s_r.bulk_pause_ms += f3_bulk_wall;
                }
                if (il_slice_cap > 0) {
                    const double bw = f3_bulk_wall > 0.0 ? f3_bulk_wall : 0.0;
                    E.il_ewma_pre_ms = E.il_ewma_pre_ms * 0.85 + bw;
                    E.il_ewma_dec_ms *= 0.85;
                    E.il_bulk_last = true;
                    E.il_slice_ms_sum += bw;
                }
                E.live_census_dirty = true;
                if (live_census_due(E)) emit_runtime_census(E);
            }
            // §347 round 5 (A1, ledger 7499feaf): with the defer guard on, a pass that bulked anything ends
            // here - the shipped fall-through into run_window dripped prompt cells from the slots that were
            // NOT in this pass right after the wave, re-staggering the peers the defer guard exists to
            // align.  Gated on co_defer_on(): with coalesce off this is the shipped `if (bulk_err)`.
            if (bulk_err || (did_bulk && (co_defer_on() || E.co_defer_auto || il_slice_cap > 0))) continue;
        }
        // §336-A amendment: enter every decode window with >= 512 MiB card free, so iq_embed_rows and the
        // T=4 decode scratch can never OOM.  The guard waits for the device before it shrinks, and it is a
        // cudaMemGetInfo fast path whenever the card already has the headroom (all of C1: 815 MiB free).
        if (vram_guard()) {
            std::string gerr;
            if (!serve_ensure_vram_headroom(E, 512ll << 20, gerr))
                std::fprintf(stderr, "v2 vram guard (§336-A): window shrink failed: %s\n", gerr.c_str());
            pp_refresh_b(E);   // §351 refresh point (c)
        }
        if (!E.hook.tier_released()) pump_async_warmup_slice(E);
        const double win_t0 = now_ms();
        if (!run_window(E)) {
            for (auto& r : E.slots) if (r.active) end_slot(E, r, "error");
            continue;
        }
        const double win_ms = std::max(0.0, now_ms() - win_t0);
        E.il_win_ms_ewma = (E.il_win_ms_ewma > 0.0)
            ? (0.80 * E.il_win_ms_ewma + 0.20 * win_ms)
            : win_ms;
        if (il_did_decode) {
            const double dw = std::max(0.0, now_ms() - il_win_t0);
            E.il_ewma_dec_ms = E.il_ewma_dec_ms * 0.85 + dw;
            E.il_ewma_pre_ms *= 0.85;
            E.il_bulk_last = false;
            E.il_decode_ms_sum += dw;
        }
        E.live_census_dirty = true;
        if (live_census_due(E)) emit_runtime_census(E);
    }

    for (auto& r : E.slots) if (r.active) end_slot(E, r, "stop");
    // The cache's pins are references the process holds ON PURPOSE; hand them back before the census so `leaks`
    // counts only references nobody owns - that figure is a gate clause.  The census line still reports what the
    // cache was holding at close, so snapshot it on the way out.
    const int64_t ck_entries_at_close = (int64_t) E.ckpt.size();
    const int64_t ck_pins_at_close = E.ck_pages;
    int64_t ck_convs_at_close = 0, ck_ram_bytes_at_close = 0;
    ckpt_live_stats(E, ck_convs_at_close, ck_ram_bytes_at_close);
    while (!E.ckpt_lru.empty()) ck_drop(E, E.ckpt_lru.front());   // shutdown drain: no future reader, no spill
    E.ckpt.clear();
    // §352 M2-A: the drop-all above may have handed every last boundary to the off-lane tier;
    // drain the worker BEFORE the census prints (the counters must be final) and before
    // E.kv.close() (every SpillJob holds a PagedKvPool* and a temporary claim until it lands).
    maybe_save_expert_usage(E, true);
    E.state_io.close();
    state_io_reap(E);       // §358 (c): anything the drained worker retired after the close reap lands here
    reap_basin_spills(E, true);   // v0.4.0 M13-C: retire pending async spills before basin/kv close
    // §353 M2-B BasinKV: every slot's host slots went back in end_slot; close() frees the pinned block and
    // reports whatever a stream was still holding (the census's leaks term, a gate clause that must read 0).
    E.basin.close();
    const auto& c = E.ex.census();
    const auto kc = E.kv.census();
    std::fprintf(stderr, "hydragen serve census: windows %lld rows %lld mean %.2f ms/window requests %lld refused %lld "
                "spin_wait_nodes %lld split_violations %lld leaks %lld\n",
                (long long) E.windows, (long long) E.rows_total,
                E.windows ? E.ms_window_sum / (double) E.windows : 0.0,
                (long long) E.requests, (long long) E.refused,
                (long long) c.spin_wait_nodes, (long long) c.split_violations,
                (long long) (kc.leaks + E.pool.leak_count()));
    // §336-B2: the physical-chunk ledger with the elasticity counters.  `releases` is the count of parked chunks
    // `VramPool::release_free` handed back to the DRIVER - the only transfer the expert tier can spend, because
    // `ExpertCache::grow` mints its segments driver-direct and a parked chunk buys it nothing (§334-B1b).  The
    // elasticity-proof gate clause reads this line; `leaks` above stays the leak law (minted - free - held).
    {
        const auto ps = E.pool.stats();
        std::fprintf(stderr, "hydragen serve vram pool: chunk %.2f MiB budget %lld minted %lld free %lld kv %lld "
                             "state %lld cache %lld takes %lld gives %lld double_gives %lld refused_floor %lld "
                             "refused_budget %lld releases %lld\n",
                     ps.chunk_bytes / (1024.0 * 1024.0), (long long) ps.budget_chunks,
                     (long long) ps.minted_chunks, (long long) ps.free_chunks, (long long) ps.kv_chunks,
                     (long long) ps.state_chunks, (long long) ps.cache_chunks,
                     (long long) ps.takes, (long long) ps.gives, (long long) ps.double_gives,
                     (long long) ps.refused_floor, (long long) ps.refused_budget, (long long) ps.releases);
    }
    // v0.3.2 U5: emit the 7 Monitor-scraped census lines via the shared helper so shutdown and live
    // snapshots carry the exact same schema and field order.
    emit_runtime_census(E, ck_entries_at_close, ck_pins_at_close, ck_convs_at_close, ck_ram_bytes_at_close);
    // §466 fix 2 telemetry (coord-accepted): printed ONLY when a reclaim fired, so a run that never trips
    // the chunk guard leaves the shipped close surface byte-identical.  stage1/stage2 beside refused_bulk
    // is the before/after census the §466 report requires.
    if (E.bulk_reclaim_stage1 || E.bulk_reclaim_stage2)
        std::fprintf(stderr, "hydragen serve bulk reclaim: stage1 %lld stage2 %lld refused_bulk %lld\n",
                     (long long) E.bulk_reclaim_stage1, (long long) E.bulk_reclaim_stage2,
                     (long long) E.refused_bulk);
    // §328: the expert tier's own line.  The census above never carried the hit rate, which is why a decode
    // wall of 140 ms could not be read off a run's log.  `rate` is the share of routed entries the GPU
    // computed from a resident slot; `pool` is the CPU pool's wall, the term the residency exists to shrink.
    {
        const auto& hstats = E.hook.stats();   // M6-Win: renamed from 'hs' - it shadowed an outer local (MSVC C4456)
        const long long look = (long long) (hstats.hit_entries + hstats.miss_entries + hstats.pcie_entries);
        std::fprintf(stderr, "hydragen serve expert: hit %lld look %lld rate %.2f%% hit_layers %lld started %lld "
                             "overlapped %lld | pool %.1f ms over %lld calls (%.3f ms/call) gpu_hit %.1f ms | "
                             "residency epochs %lld swaps %lld copy %.1f MiB counts window %lld bulk %lld (rank %s) "
                             "async %lld/%lld "
                             "| pcie entries %lld groups %lld\n",
                     (long long) hstats.hit_entries, look,
                     look ? 100.0 * (double) hstats.hit_entries / (double) look : 0.0,
                     (long long) hstats.hit_layers, (long long) hstats.hit_started_layers,
                     (long long) hstats.overlapped_layers, hstats.ms_pool, (long long) hstats.pool_calls,
                     hstats.pool_calls ? hstats.ms_pool / (double) hstats.pool_calls : 0.0, hstats.ms_hit,
                     (long long) hstats.res_epochs, (long long) hstats.res_swaps,
                     (double) hstats.res_copy_bytes / (1024.0 * 1024.0),
                     (long long) E.hook.residency_stats().mass_window,
                     (long long) E.hook.residency_stats().mass_bulk,
                     E.hook.residency_stats().ranking_is_window ? "window" : "combined",
                     // §336-C2 (3): the async publish's own census - batches published by a poll at a window's
                     // front (commits) versus batches whose copies had not retired when the poll ran
                     // (deferred).  Both are ZERO host wait; a deferral costs a window of misses, not a stall.
                     (long long) E.hook.residency_stats().async_commits,
                     (long long) E.hook.residency_stats().async_deferred,
                     (long long) hstats.pcie_entries, (long long) hstats.pcie_groups);
        if (hstats.pcie_auto_active_windows + hstats.pcie_auto_gated_windows > 0) {
            std::fprintf(stderr, "hydragen serve pcie_auto: active_win %lld gated_win %lld last_num %d/256 "
                                 "bw_pcie %.2f GB/s bw_cpu %.2f GB/s frac_max %.3f\n",
                         (long long) hstats.pcie_auto_active_windows,
                         (long long) hstats.pcie_auto_gated_windows,
                         (int) hstats.pcie_auto_last_num,
                         hstats.pcie_cal_bw_pcie_gbs,
                         hstats.pcie_cal_bw_cpu_gbs,
                         hstats.pcie_auto_frac_max);
        }
        // §331d: the per-wave hit rate the frozen gate's C1 clause and the reference's C4 figure are actually
        // talking about.  `solo` counts only requests that never shared a decode window with another stream;
        // `concurrent` counts those that rode a window of two or more.  The `sum` tail is the self-check: the
        // per-stream attribution walks the pool's own plan list, so it must reproduce the census hit/look.
        std::fprintf(stderr, "hydragen serve wave hit: solo requests %lld hit %lld look %lld rate %.2f%% | "
                             "concurrent requests %lld hit %lld look %lld rate %.2f%% | "
                             "sum %lld/%lld rate %.2f%% vs census %lld/%lld rate %.2f%%\n",
                     (long long) E.wave_solo.requests, (long long) E.wave_solo.hit, (long long) E.wave_solo.look,
                     E.wave_solo.look ? 100.0 * (double) E.wave_solo.hit / (double) E.wave_solo.look : 0.0,
                     (long long) E.wave_multi.requests, (long long) E.wave_multi.hit, (long long) E.wave_multi.look,
                     E.wave_multi.look ? 100.0 * (double) E.wave_multi.hit / (double) E.wave_multi.look : 0.0,
                     (long long) E.wave_all.hit, (long long) E.wave_all.look,
                     E.wave_all.look ? 100.0 * (double) E.wave_all.hit / (double) E.wave_all.look : 0.0,
                     (long long) hstats.hit_entries, look,
                     look ? 100.0 * (double) hstats.hit_entries / (double) look : 0.0);
        // §337: the decode graph's own line.  `captures` counts FULL n_layers passes (one per T-key rebuild),
        // `replays` counts layer launches that went out as cudaGraphLaunch, `eager_fallbacks` counts the eligible
        // layers that still ran the eager body.  `spin_wait_nodes` is the wait-class node census across every
        // captured graph and must be 0 (v007 §5): a graph that carries a wait node is a GPU spin, not a launch.
        // `idx_gathers` is the lazy gather's count - the shipped path gathered once per QSA layer per row.
        // `repatches` counts the layers whose per-stream pointers had to be rewritten because the window's row
        // identity moved; a steady-state window contributes ZERO.  `repatch_failures` is the §339 binding clause:
        // a node whose parameter cannot be located or patched falls that layer back to eager and lands here.
        // `active_keys` is the live key count: this line prints before E.hook.close() (line ~2403), and Option A
        // never destroys a graph on unbind, so the count here is the count the run actually held.
        std::fprintf(stderr, "hydragen serve graph: dec_graph=%d active_keys=%lld captures=%lld replays=%lld "
                             "repatches=%lld repatch_failures=%lld eager_fallbacks=%lld nodes=%lld "
                             "spin_wait_nodes=%lld idx_gathers=%lld\n",
                     (int) E.hook.dec_graph_enabled(), (long long) E.hook.graph_active_keys(),
                     (long long) hstats.graph_captures, (long long) hstats.graph_replays,
                     (long long) hstats.graph_repatches, (long long) hstats.graph_repatch_failures,
                     (long long) hstats.graph_eager_fallbacks, (long long) hstats.graph_nodes,
                     (long long) hstats.graph_spin_wait_nodes, (long long) hstats.idx_gathers);
        // §351 (351 M5-A2): `hydragen serve pingpong:` is emitted via emit_runtime_census() above.
        // §344 M4-3A: the speculative-window graph's own census, a SIBLING of the line above and never folded
        // into it, so a non-spec window's numbers cannot move.  Every field is 0 with SPEC OFF: no spec window
        // exists, so no spec graph is captured, replayed or patched.  `spec_repatches` counts the LAYERS whose
        // distinct-stream patch table actually pushed a changed value (a steady-state window contributes ZERO),
        // `spec_repatch_failures` is the binding clause and must stay 0, `spec_eager_fallbacks` counts eligible
        // layers that still ran the eager body plus one per window whose key set was full, and
        // `spec_spin_wait_nodes` is the wait-class census across every captured spec graph (v007 §5: 0).
        // `spec_keys` is the live structural-key count, read before E.hook.close() for the same reason as
        // `active_keys` above.
        std::fprintf(stderr, "hydragen serve spec_graph: spec_graph=%d spec_keys=%lld spec_captures=%lld "
                             "spec_replays=%lld spec_repatches=%lld spec_repatch_failures=%lld "
                             "spec_eager_fallbacks=%lld spec_spin_wait_nodes=%lld\n",
                     (int) E.hook.spec_graph_enabled(), (long long) E.hook.spec_graph_active_keys(),
                     (long long) hstats.spec_graph_captures, (long long) hstats.spec_graph_replays,
                     (long long) hstats.spec_graph_repatches, (long long) hstats.spec_graph_repatch_failures,
                     (long long) hstats.spec_graph_eager_fallbacks, (long long) hstats.spec_graph_spin_wait_nodes);
        if (E.hook.whole_step_graph_enabled() || hstats.ws_replays > 0 || hstats.ws_captures > 0) {
            std::fprintf(stderr, "hydragen serve whole_step: enabled=%d keys=%lld captures=%lld replays=%lld "
                                 "repatches=%lld repatch_failures=%lld fallbacks=%lld all_hit_layers=%lld "
                                 "miss_layers=%lld\n",
                         (int) E.hook.whole_step_graph_enabled(), (long long) E.hook.whole_step_active_keys(),
                         (long long) hstats.ws_captures, (long long) hstats.ws_replays,
                         (long long) hstats.ws_repatches, (long long) hstats.ws_repatch_failures,
                         (long long) hstats.ws_fallbacks, (long long) hstats.ws_all_hit_layers,
                         (long long) hstats.ws_miss_layers);
        }
        if (E.hook.m7a_fast_combine_enabled() || hstats.all_hit_combine_layers > 0 ||
            hstats.fused_t1_combine_layers > 0) {
            std::fprintf(stderr, "hydragen serve m7a: enabled=%d all_hit_combine_layers=%lld "
                                 "fused_t1_combine_layers=%lld\n",
                         (int) E.hook.m7a_fast_combine_enabled(),
                         (long long) hstats.all_hit_combine_layers,
                         (long long) hstats.fused_t1_combine_layers);
        }
        // §342 M4-A: the speculative-verify census.  Every field here is zero unless a caller asked for taps or
        // put a WindowRow::speculative row in a window, and the serve path does neither - this line is the census
        // evidence for the gate's "zero tap/snap VRAM with SPEC OFF" clause.  `tap_bytes` is 0 until enable_taps
        // allocates, and `spec_snap_bytes` is the per-stream rollback total, which is lazy: 0 until a stream
        // rides its first spec window.  It prints after the graph line and before close(), like active_keys.
        std::fprintf(stderr, "hydragen serve spec: taps=%d tap_bytes=%lld spec_windows=%lld spec_rows=%lld "
                             "spec_commits=%lld spec_rollbacks=%lld spec_replay_rows=%lld tap_launches=%lld "
                             "spec_snap_bytes=%lld spec_commit_graph_replays=%lld\n",
                     (int) E.hook.taps_enabled(), (long long) E.hook.tap_bytes(),
                     (long long) hstats.spec_windows, (long long) hstats.spec_rows,
                     (long long) hstats.spec_commits, (long long) hstats.spec_rollbacks,
                     (long long) hstats.spec_replay_rows, (long long) hstats.tap_launches,
                     (long long) E.hook.spec_snap_bytes_total(),
                     (long long) hstats.spec_commit_graph_replays);
        const hydragen::SpecCensus dcen = (E.draft_on && E.drafter) ? E.drafter->census() : hydragen::SpecCensus{};
        std::fprintf(stderr, "hydragen serve draft: mode %s vram_mib %lld head %s rounds %lld proposed %lld "
                             "accepted %lld mean_acc %.2f draft_ms %.1f (%.2f ms/r) ctx_ms %.1f "
                             "spec_windows %lld spec_rollbacks %lld launches %lld (%.2f ms/l)\n",
                     (E.draft_on && E.drafter) ? E.drafter->name() : "off",
                     (long long) ((E.draft_on && E.drafter) ? (E.drafter->vram_bytes() >> 20) : 0),
                     (E.draft_on && E.drafter) ? E.drafter->head_mode() : "native",
                     (long long) E.df_rounds, (long long) E.df_proposed, (long long) E.df_accepted,
                     E.df_rounds ? (double) E.df_accepted / (double) E.df_rounds : 0.0,
                     E.df_ms, E.df_rounds ? E.df_ms / (double) E.df_rounds : 0.0,
                     dcen.ms_ctx,
                     (long long) hstats.spec_windows, (long long) hstats.spec_rollbacks,
                     (long long) E.df_launches,
                     E.df_launches ? E.df_ms / (double) E.df_launches : 0.0);
        std::fprintf(stderr, "hydragen serve draft2: turn_adopts %lld turn_resets %lld ring_invalidations %lld "
                             "ctx_rows %lld graphs %lld wait_nodes %lld multi_slot_spec_windows %lld "
                             "hybrid_ngram_rounds %lld hybrid_neural_rounds %lld "
                             "hybrid_chain_rounds %lld hybrid_chain_proposed %lld hybrid_chain_accepted %lld "
                             "ngram_corpus_hits %lld ngram_corpus_tokens %lld\n",
                     (long long) dcen.ring_adopts, (long long) dcen.turn_resets,
                     (long long) dcen.ring_invalidations, (long long) dcen.ctx_rows,
                     (long long) dcen.graph_nodes, (long long) dcen.graph_wait_nodes,
                     (long long) E.df_multi_windows,
                     (long long) dcen.hybrid_ngram_rounds, (long long) dcen.hybrid_neural_rounds,
                     (long long) dcen.hybrid_chain_rounds, (long long) dcen.hybrid_chain_proposed,
                     (long long) dcen.hybrid_chain_accepted,
                     (long long) dcen.ngram_corpus_hits, (long long) dcen.ngram_corpus_tokens);
        {
            static constexpr double kDefSolo[9]  = {0.0, 19.5, 26.0, 32.2, 38.4, 44.5, 52.2, 60.5, 69.0};
            static constexpr double kDefMulti[9] = {0.0, 20.0, 29.0, 38.0, 46.5, 55.8, 64.5, 73.0, 81.3};
            const double* ws = E.sp_sched ? E.sp_sched->W_solo() : kDefSolo;
            const double* wm = E.sp_sched ? E.sp_sched->W_multi() : kDefMulti;
            const double ds = E.sp_sched ? E.sp_sched->D_solo() : 0.0;
            const double dm = E.sp_sched ? E.sp_sched->D_multi() : 0.0;
            const double sp_mean = E.sp_multi_rounds > 0
                ? (double) E.sp_multi_accepted / (double) E.sp_multi_rounds : 0.0;
            std::fprintf(stderr, "hydragen serve specpilot: %s solo_spec_win %lld multi_spec_win %lld "
                                 "multi_rounds %lld multi_proposed %lld multi_accepted %lld "
                                 "multi_mean_acc %.2f "
                                 "multi_draft_launches %lld multi_draft_skips %lld "
                                 "multi_ring_adopts %lld multi_ring_resets %lld "
                                 "W_solo %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f "
                                 "W_multi %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f "
                                 "D_solo %.2f D_multi %.2f "
                                 "miss_gate=%s miss_gate_windows %lld miss_cooled %lld miss_skips %lld "
                                 "pool_ms_per_row %.4f\n",
                         E.specpilot ? "on" : "off",
                         (long long) E.sp_solo_win, (long long) E.sp_multi_win,
                         (long long) E.sp_multi_rounds,
                         (long long) E.sp_multi_proposed, (long long) E.sp_multi_accepted, sp_mean,
                         (long long) E.sp_launches, (long long) E.sp_skips,
                         (long long) E.sp_ring_adopts, (long long) E.sp_ring_resets,
                         ws[1], ws[2], ws[3], ws[4], ws[5], ws[6], ws[7], ws[8],
                         wm[1], wm[2], wm[3], wm[4], wm[5], wm[6], wm[7], wm[8],
                         ds, dm,
                         // §v0.3.3 Stage A 3b: the miss gate's A/B readout - armed state, the windows
                         // it gated, the cooldowns it armed, the launches they suppressed, and the
                         // engine-level pool ms-per-row EWMA the gate's telemetry feeds.
                         E.sp_miss_gate ? "on" : "off",
                         (long long) E.sp_miss_gate_windows, (long long) E.sp_miss_cooled,
                         (long long) E.sp_miss_skips, E.sp_pool_ms_per_row_ewma);
        }
        // §v0.3.3 Stage B 4b: the MTP residency census - the resolved values the adapter's own boot
        // banner stated at the decision, repeated here beside the SpecPilot block so the end-of-run log
        // carries them with the rest of the drafter's facts.  Gated on present: a boot without an
        // active MTP drafter prints nothing, the census surface stays byte-identical to pre-4b.
        {
            const hydragen::MtpCensusFacts mf =
                (E.draft_on && E.drafter) ? E.drafter->mtp_census() : hydragen::MtpCensusFacts{};
            if (mf.present) {
                std::fprintf(stderr, "hydragen serve mtp: draft_mode=mtp backend=%s experts=%s "
                                     "total_vram_mib=%lld free_mib=%lld experts_mib=%lld\n",
                             mf.backend, mf.residency, (long long) mf.total_vram_mib,
                             (long long) mf.free_mib, (long long) mf.experts_mib);
                std::fflush(stderr);
            }
        }
        if (v2_tele())
            std::fprintf(stderr, "v2 tele serve: logits read-back %.1f ms over %lld rows (%.2f ms/row) | "
                                 "bulk_open %lld x mean %.1f ms | bulk_close %lld x mean %.1f ms\n",
                         E.ms_logits_sum, (long long) E.logits_rows,
                         E.logits_rows ? E.ms_logits_sum / (double) E.logits_rows : 0.0,
                         (long long) E.bulk_opens,
                         E.bulk_opens ? E.ms_bulk_open_sum / (double) E.bulk_opens : 0.0,
                         (long long) E.bulk_closes,
                         E.bulk_closes ? E.ms_bulk_close_sum / (double) E.bulk_closes : 0.0);
        if (v2_tele())   // §336-B2 diagnostic: the checkpoint path's wall (336-C scoping input)
            std::fprintf(stderr, "v2 tele ckpt: saves %lld ms %.1f | loads %lld ms %.1f\n",
                         (long long) E.ck_save_ms,
                         E.ck_save_n ? E.ck_save_ms / (double) E.ck_save_n : 0.0,
                         (long long) E.ck_load_ms,
                         E.ck_load_n ? E.ck_load_ms / (double) E.ck_load_n : 0.0);
    }
    if (E.il_on) {
        std::fprintf(stderr, "hydragen serve interleave: on=1 smin=%.3f slice_tok=%lld "
                             "decode_ticks=%lld bulk_ticks=%lld slices=%lld slice_rows=%lld "
                             "ewma_dec_ms=%.2f ewma_pre_ms=%.2f slice_ms_sum=%.1f decode_ms_sum=%.1f\n",
                     E.il_smin, (long long) E.il_slice_tokens,
                     (long long) E.il_decode_ticks, (long long) E.il_bulk_ticks,
                     (long long) E.il_slices, (long long) E.il_slice_rows,
                     E.il_ewma_dec_ms, E.il_ewma_pre_ms, E.il_slice_ms_sum, E.il_decode_ms_sum);
        std::fflush(stderr);
    }
    {
        const auto& rst = E.hook.residency_stats();
        if (E.sp_xover.enabled() || E.conf_tuner.enabled() || E.prefix_tokens_auto ||
            E.il_smin_auto || E.co_defer_auto || rst.cadence_bursts > 0 || rst.cadence_quiets > 0) {
            std::fprintf(stderr, "hydragen serve autotune: xover=%d min_t=%d flips=%lld conf_auto=%d conf=%.3f recals=%lld "
                                 "cad_bursts=%lld cad_quiets=%lld prefix_auto=%d prefix_tok=%lld smin_auto=%d smin=%.3f "
                                 "defer_auto=%d defer_ms=%lld\n",
                         (int) E.sp_xover.enabled(), E.sp_xover.effective_min_t(),
                         (long long) E.sp_xover.flips(),
                         (int) E.conf_tuner.enabled(), (double) E.conf_tuner.current_conf(),
                         (long long) E.conf_tuner.recalibrations(),
                         (long long) rst.cadence_bursts, (long long) rst.cadence_quiets,
                         (int) E.prefix_tokens_auto, (long long) E.o.prefix_cache_tokens,
                         (int) E.il_smin_auto, E.il_smin,
                         (int) E.co_defer_auto, (long long) E.co_defer_auto_ms);
            std::fflush(stderr);
        }
    }
    const auto& bs = E.hook.bulk_stats();
    if (bs.chunks > 0) {
        std::fprintf(stderr, "hydragen serve bulk: chunks %lld rows %lld wall %.1f ms (%.1f tok/s) entries %lld ring %lld "
                             "h2d %.1f MiB (%.2f MB/tok)\n",
                     (long long) bs.chunks, (long long) bs.rows, bs.ms,
                     bs.ms > 0.0 ? (double) bs.rows / (bs.ms / 1000.0) : 0.0,
                     (long long) bs.entries, (long long) bs.ring_slots,
                     (double) bs.h2d_bytes / (1024.0 * 1024.0),
                     bs.rows > 0 ? (double) bs.h2d_bytes / (1000.0 * 1000.0 * (double) bs.rows) : 0.0);
    }
    std::fflush(stdout);
    // Staged, and only under HG_SERVE_TRACE: a teardown that stalls should name the close it stalled
    // in on its own, rather than leaving the next reader to read /proc.
    const bool vtrace = hg_env("HG_SERVE_TRACE") != nullptr;
    auto step = [&](const char* what) { if (vtrace) std::fprintf(stderr, "close: %s\n", what); };
    // §351 (351 M5-A2): lane B goes first and hardest: its close() destroys its captured graphs (which name
    // pp_stream_b_) and frees only what it owns - its borrowed streams, pool, RoPE, PLE and residency service
    // stay owned by hook A and go with the shipped closes below.  With the knob off hook_b_open is false and
    // every handle here is null: the shipped teardown, byte-identical.
    if (E.hook_b_open) {
        if (E.loop_adapter_on) { std::string derr; E.hook_b.set_loop_adapter(nullptr, derr); }
        step("hook_b");  E.hook_b.close();
        E.hook_b_open = false;
    }
    if (E.pp_stream_b_) cudaStreamDestroy(E.pp_stream_b_);
    if (E.pp_side_a_)   cudaStreamDestroy(E.pp_side_a_);
    if (E.pp_side_b_)   cudaStreamDestroy(E.pp_side_b_);
    if (E.pp_ev_join_a_)  cudaEventDestroy(E.pp_ev_join_a_);
    if (E.pp_ev_fetch_a_) cudaEventDestroy(E.pp_ev_fetch_a_);
    if (E.pp_ev_join_b_)  cudaEventDestroy(E.pp_ev_join_b_);
    if (E.pp_ev_fetch_b_) cudaEventDestroy(E.pp_ev_fetch_b_);
    if (E.pp_ev_b_done_)  cudaEventDestroy(E.pp_ev_b_done_);
    for (cudaEvent_t ev : E.basin_ev_free_) cudaEventDestroy(ev);
    E.basin_ev_free_.clear();
    if (E.basin_spill_stream_) { cudaStreamDestroy(E.basin_spill_stream_); E.basin_spill_stream_ = nullptr; }
    if (E.tap_rec_on) {
        E.tap_rec.close();
        const auto ts = E.tap_rec.stats();
        std::fprintf(stderr, "hydragen serve tap_capture: enqueued=%lld written=%lld dropped=%lld shards=%lld evicted=%lld bytes=%lld\n",
                     (long long) ts.enqueued_rows, (long long) ts.written_rows, (long long) ts.dropped_rows,
                     (long long) ts.shards_opened, (long long) ts.shards_evicted, (long long) ts.bytes_written);
        std::fflush(stderr);
        if (E.tap_stage_host) { cudaFreeHost(E.tap_stage_host); E.tap_stage_host = nullptr; }
        if (E.tap_rec_stream) { cudaStreamDestroy(E.tap_rec_stream); E.tap_rec_stream = nullptr; }
        E.tap_rec_on = false;
    }
    step("executor");   E.ex.close();
    if (E.loop_adapter_on) { std::string derr; E.hook.set_loop_adapter(nullptr, derr); }
    step("hook");       E.hook.close();
    if (E.loop_adapter_on) { step("loop_adapter"); E.loop_adapter.close(); E.loop_adapter_on = false; }
    step("lora");       E.lora.close();
    step("kv");         E.kv.close();
    step("states");     E.states.close();
    step("pool");       E.pool.close();
    step("model");      E.mc.close();
    step("done");
    return 0;
}
