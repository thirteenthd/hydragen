// engine/src/hydragen/composition.cpp - the real per-layer composition (M1a-3).  See composition.hpp for the
// laws this file enforces; the numbers it must reproduce are the §308 M1-G2 gates.
//
// RULING (coordinator msg_7ce1ecc3ad61; architect concurrence msg_be6b8853bba3): the layer.cpp keep-list is
// rescinded, and this file composes NATIVELY against the allowed strata_kernels closure.  The sequence below is
// the Verifier's observed per-layer kernel sequence (src/core/verify.cpp:1339-2645, READ as documentation and
// never compiled or linked here) transcribed onto the v2 paged pools: the same batched entries the shipped
// engine runs for a decode window, in the shipped order, with the shipped env defaults.  The arms transcribed
// are the oracle's arms: one row per stream (the `batch_rec_` row shape), G=1, the doorbell/rings plan arm,
// pcie_num 0, tail-skip OFF, hits and CPU bit-identical (`--expert-cache-cpu-order`, R4.2h's parity
// quantizer).  The Verifier's in-file branch streams (STRATA_DF_BRANCH / STRATA_SIDE_MIXER / the shared-expert
// fork's event plumbing) are ORDER-OF-LAUNCH devices: with the sm_86 defaults (side mixer 0, DF_BRANCH off
// under batch_rec_) the oracle itself runs everything in line on one stream; where the Verifier forks (the
// shared expert), the same launches run on a dedicated stream here - stream placement changes timing, never
// arithmetic.
//
// WHY THE CPU POOL PATH IS THE PARITY PATH: the frozen oracle config (§308, recorded in status-m1a.txt) makes
// GPU hits and CPU-pool experts bit-identical (`--expert-cache-cpu-order`, R4.2h's parity quantizer), so the
// parity runs route every routed expert through the same CPU pool and compare sums.  `use_hits` exists for the
// speed runs; it changes residency, not arithmetic.
#include "hydragen/composition.hpp"
#include "hydragen/hg_env.hpp"      // M6 (§357): unified env lookup (HG_* > HYDRAGEN_V2_* > STRATA_*)

#include "strata/core/layout.hpp"
#include "strata/core/sm120_series.hpp"   // §331f: strata::route_prior_resolve (STRATA_ROUTE_PRIOR)
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_family.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/verify_kernels.hpp"   // §336-C1 (3): fetch_blobs + rebase_ptrs (the staged PCIe transport).
                                              // A standalone strata_kernels header - its definitions live in
                                              // kernels/cuda/verify_kernels.cu, not in core/verify.cpp, so this
                                              // include pulls no verify.cpp linkage into the v2 core.
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/dflash2.hpp"    // §342 M4-A: df2_tap_gr, the shipped DFlash2 layer tap.  A standalone
                                        // strata_kernels header (kernels/cuda/dflash2.cu), so like
                                        // verify_kernels.hpp above it pulls no engine/dflash2.cpp into the v2
                                        // core - the boundary law of engine/cmake/hydragen_v2.cmake holds.
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/route_prior.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "hydragen/basin_kv.hpp"      // §353 M2-B BasinKV (the host arenas a wired hook spills into)
#include "hydragen/dev_hit_plan.hpp"  // v0.4.0 M15: 1-warp device hit-plan + D3 SM-wait conditional signal kernels
#include "hydragen/pf_ffn.hpp"        // M12-B: v2ffn::shared_gate_scale for split shared-expert LoRA
#include "hydragen/v2_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace hydragen {

namespace sk = strata::kernels;
namespace sc = strata::core;

/// §446 (M6-Win3): the --pool-affinity / HG_POOL_AFFINITY word.  'auto', 'p-cores'/'pcores', 'all';
/// anything else is false with `out` untouched (the serve path prints one clean error).
bool parse_pool_affinity(const std::string& s, sk::cpu::PoolAffinity& out) {
    if (s == "auto") { out = sk::cpu::PoolAffinity::Auto; return true; }
    if (s == "p-cores" || s == "pcores") { out = sk::cpu::PoolAffinity::PCores; return true; }
    if (s == "all") { out = sk::cpu::PoolAffinity::All; return true; }
    return false;
}

bool m7a_fused_hits_eligible(bool m7a_on, bool dec_fast, bool hits_on, int64_t pub_entries,
                             bool dec_batch_c, int n) {
    if (!dec_fast || !hits_on || pub_entries <= 0 || !dec_batch_c) return false;
    return m7a_on ? (n >= 1 && n <= 16) : (n > 1 && n <= 8);
}

bool m7a_all_hit_combine_eligible(bool m7a_on, bool fused_hits, int64_t pub_entries, int n, int K) {
    return m7a_on && fused_hits && n >= 1 && K > 0 && pub_entries == (int64_t) n * (int64_t) K;
}

/// §449 (M6-Win4): the owning pool's worker count (declared composition.hpp; the unit suite grades the
/// whole table).  Explicit >0 wins VERBATIM; a hybrid CPU with a hybrid-aware affinity answers 0 and
/// lets the pool's own rule (pool.cpp:798) size the workers to max(1, p_cores - 1) pure physical
/// P-cores; everything else takes default_non_hybrid - the count every certified ms01 stage §331-§358
/// ran with.  Pure: no topology call here, the caller passes what detect_cpu_topology saw.
int v2_resolve_pool_threads(int explicit_threads, bool is_hybrid,
                            sk::cpu::PoolAffinity affinity, int default_non_hybrid) {
    if (explicit_threads > 0) return explicit_threads;
    if (is_hybrid && affinity != sk::cpu::PoolAffinity::All) return 0;
    return default_non_hybrid;
}

/// §446 (M6-Win3): the affinity name for the startup line (same words parse_pool_affinity takes).
static const char* pool_affinity_name(sk::cpu::PoolAffinity a) {
    switch (a) {
        case sk::cpu::PoolAffinity::Auto: return "auto";
        case sk::cpu::PoolAffinity::PCores: return "p-cores";
        default: return "all";
    }
}

// The publish staging and the parts staging are pinned at FIXED addresses; the copies cross at those
// addresses, exactly like the shipped token graph's mapped copies.
static bool host_pin(void** p, size_t bytes, const char* what, std::string& err) {
    if (cudaHostAlloc(p, bytes, cudaHostAllocDefault | cudaHostAllocPortable) != cudaSuccess) {
        err = std::string("composition: pinning ") + what + " failed";
        return false;
    }
    return true;
}

// The Verifier's env switches, read the same way (verify.cpp:110-184, 415-473).  The names and defaults are
// the shipped ones; the parity runs never set them, so both sides resolve to the same arms.
// M6 (§357): hg_env - HG_* first, HYDRAGEN_V2_* / STRATA_* still resolve (one-time deprecation warning);
// a name outside the HG_ family resolves to itself exactly as std::getenv did.  The shipped resolution
// rule (atoi != 0) is kept verbatim.
static bool env_on(const char* name, bool def) {
    const char* e = hg_env(name);
    return e == nullptr ? def : std::atoi(e) != 0;
}

// §328 A1 probe: one host-wall sample that fires on EVERY return path, so an early `return` inside a phase
// cannot hide a wait.  Inert when the probe is off (no clock read, no accumulation).
static double tele_clock_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct TeleSpan {
    bool on; double& acc; double t0;
    TeleSpan(bool tele_on, double& a) : on(tele_on), acc(a), t0(tele_on ? tele_clock_ms() : 0.0) {}
    ~TeleSpan() { if (on) acc += tele_clock_ms() - t0; }
};

// verify.cpp:415 device_is_sm75(), reimplemented (that TU is not linked): the STRATA_QIL default.
static bool device_sm75() {
    static const bool ok = [] {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return major > 7 || (major == 7 && minor >= 5);
    }();
    return ok;
}

CompositionHook::~CompositionHook() { close(); }

bool CompositionHook::open(ModelCore& model, PagedKvPool& kv, StreamStatePool& states, const Config& cfg,
                           std::string& err) {
    if (open_) { err = "CompositionHook::open: already open"; return false; }
    model_ = &model; kv_ = &kv; states_ = &states; cfg_ = cfg;
    // §346 M4-4A: the GPU Top-64 lever comes from Config (serve arms it from HG_GPU_TOPK; the
    // core_test arms leave it false and keep the shipped full-row read-back byte-for-byte).
    gpu_topk_ = cfg.gpu_topk;
    std::fprintf(stderr, "hydragen v2 composition: 346 M4-4A - GPU_TOPK %d (0 = the shipped full-row "
                         "D2D + CPU sample_row path)\n", (int) gpu_topk_);
    // §366 (350 M5-A): the borrow posture, resolved once here.  With every Config borrow knob at its default
    // (nullptr / 0) this is the shipped owning path exactly: owns_* all true, mt_cap_ = kWindowMaxT = 16, and
    // every allocation and free below behaves as it did before.  A second hook that passes shared_pool +
    // shared_rope_cos/sin borrows instead of building, and its close() skips those frees.
    {   // the same arithmetic, through the one predicate the unit suite grades (posture_for)
        const Posture p = posture_for(cfg_);
        mt_cap_ = p.mt_cap; owns_pool_ = p.owns_pool; owns_rope_ = p.owns_rope; owns_ple_ = p.owns_ple;
        // §351 (351 M5-A2): the streams borrow, resolved here and nowhere else.  Default nullptr keeps
        // streams_p_ at &streams_ (the shipped map) and owns_streams_ true; naming another hook's map makes
        // every lookup below - begin_window's bind check, the graph signature, update_pages, save/load_state -
        // read the OWNER's streams, and close() skips the per-stream frees.
        owns_streams_ = p.owns_streams;
        if (!owns_streams_) streams_p_ = cfg_.shared_streams;
    }
    std::fprintf(stderr, "hydragen v2 composition: 366 M5-A borrow posture - pool %s rope %s ple %s, "
                         "window_max_t %d -> MT_ %d (own = built here, borrow = the owner frees it)\n",
                 owns_pool_ ? "own" : "BORROW", owns_rope_ ? "own" : "BORROW",
                 owns_ple_ ? "own" : "BORROW", cfg_.window_max_t, mt_cap_);
    // §351: the streams axis prints on its own line and ONLY when borrowed, so the shipped (PINGPONG=0) serve
    // log keeps the 366 line byte-for-byte - the parity driver diffs these lines.
    if (!owns_streams_)
        std::fprintf(stderr, "hydragen v2 composition: 351 M5-A2 streams borrow - streams BORROW, "
                             "window_max_t %d -> MT_ %d (the owner binds, unbinds and frees)\n",
                     cfg_.window_max_t, mt_cap_);
    // §336-C1: the decode-parity switches, read once here (never per layer).  Default-ON, and every one of
    // them restores the 10e9ab46 path exactly at =0 (rule #4402): DEC_FAST off keeps the blocking hit-event
    // wait, the host miss-zeroing and the standalone moe_hit_add; PCIE_STAGED off keeps pcie_mode 1;
    // CKPT_STREAM off keeps the two device-wide syncs around the checkpoint copies.  HG_HIT_TIMING=1
    // asks for the blocking hit-event wait back on its own, so the =0 posture's ms_hit census still reads.
    dec_fast_ = env_on("HG_DEC_FAST", true);
    hit_timing_ = env_on("HG_HIT_TIMING", false);
    pcie_staged_ = env_on("HG_PCIE_STAGED", true);
    ckpt_stream_ = env_on("HG_CKPT_STREAM", true);
    std::fprintf(stderr, "hydragen v2 composition: 336-C1 switches - DEC_FAST %d HIT_TIMING %d PCIE_STAGED %d "
                         "CKPT_STREAM %d (0 = the 10e9ab46 path)\n",
                 (int) dec_fast_, (int) hit_timing_, (int) pcie_staged_, (int) ckpt_stream_);
    // §336-C2: the decode-parity follow-on switches, read once here for the same reason (rule #4402).
    // SKIP_PROMPT_LOGITS drops the head work of rows that answer nothing; BULK_TAIL lets the prompt's last
    // cells ride the last bulk chunk with a mid-chunk state snapshot at the sealed boundary; RES_ASYNC moves
    // the epoch swap's H2D onto its own stream behind the window's last-layer event.
    skip_prompt_logits_ = env_on("HG_SKIP_PROMPT_LOGITS", true);
    bulk_tail_ = env_on("HG_BULK_TAIL", true);
    res_async_ = env_on("HG_RES_ASYNC", true);
    std::fprintf(stderr, "hydragen v2 composition: 336-C2 switches - SKIP_PROMPT_LOGITS %d BULK_TAIL %d "
                         "RES_ASYNC %d (0 = the dc5b2a0e path)\n",
                 (int) skip_prompt_logits_, (int) bulk_tail_, (int) res_async_);
    // v0.4.0 M13-B: the stream-priority tier, read once here for the same reason (rule #4402).  Lane 2c ships it
    // ON - HG_DECODE_STREAM_PRIO=0 is the opt-out - because the Phase 2 A/B measured what the default-off
    // posture costs a live decode tenant: a 7.5-7.8 s worst-case inter-token stall when a cold 16K prefill lands
    // on 1-4 streaming decoders, against 0.47-1.85 s once the decode streams hold the greatest stream priority.
    // The range query still runs ONLY when the lever is on, so the opt-out posture issues no extra CUDA call and
    // keeps the pre-M13 log lines byte-for-byte; with the lever on, the shipped log gains the one line below and
    // the parity harness must clear the key from the ambient shell rather than assume a compiled-in default.
    // It parses through hg_env_bool - the same parser WideBatchExecutor::open() uses for the same name - not
    // through this file's env_on, so one spelling of the lever cannot arm one half of the feature and not the
    // other.
    stream_prio_ = hg_env_bool("HG_DECODE_STREAM_PRIO", true);
    if (stream_prio_) {
        int least = 0, greatest = 0;
        if (cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess) {
            stream_prio_least_ = least;
            stream_prio_greatest_ = greatest;
            std::fprintf(stderr, "hydragen v2 composition: M13-B stream priority - decode SH at greatest %d, "
                                 "background DMA at least %d\n", stream_prio_greatest_, stream_prio_least_);
        } else {
            cudaGetLastError();
            stream_prio_ = false;         // no range available: the shipped creates are the fallback
        }
    }
    // §337: the decode-graph pair, read once here for the same reason (rule #4402).  IDX_LAZY_GATHER moves the
    // indexer gather and the residency mirror to the window's front; DEC_GRAPH captures the block front per
    // layer for T=1..4 and replays it.  DEC_GRAPH is inert unless IDX_LAZY_GATHER is also on (the gather's
    // block count is a pos-derived value a capture would bake), and both at =0 is the 811df2e1 path exactly.
    idx_lazy_gather_ = env_on("HG_IDX_LAZY_GATHER", true);
    dec_graph_ = env_on("HG_DEC_GRAPH", true);
    std::fprintf(stderr, "hydragen v2 composition: 337 switches - IDX_LAZY_GATHER %d DEC_GRAPH %d "
                         "(0 = the 811df2e1 path)\n",
                 (int) idx_lazy_gather_, (int) dec_graph_);
    // §344 M4-3A: the speculative-window graph.  Default ON, but inert unless BOTH §337 switches are on: the
    // capture rides the same block front, and the same law that makes it capturable (no pos-derived host
    // scalar inside the graph) is the lazy gather's.  =0 is the §342 eager spec verify, byte for byte, which is
    // the paired control arm gate 4 scores the exec reduction against.
    set_spec_graph_locked();
    std::fprintf(stderr, "hydragen v2 composition: 344 switch - SPEC_GRAPH %d "
                         "(0 = the eager spec verify of 342)\n", (int) spec_graph_);
    // v0.4.0 M15: auto-tier high-VRAM fastpaths (>= 85% routed experts resident in VRAM).
    // Print zero extra boot log lines when both resolve false (12 GB Flash-Next boot stderr stays byte-identical).
    {
        const int64_t vram_slots = model.expert_slots_live();
        const auto& rg = model.runtime_geometry();
        const int64_t total_routed = (int64_t) rg.n_layers * (int64_t) rg.n_expert;
        m7a_fast_combine_ = v2_resolve_high_vram_fastpath(vram_slots, total_routed, hg_m7a_fast_combine_mode());
        ws_sm_wait_ = cfg_.allow_whole_step_graph &&
                      v2_resolve_high_vram_fastpath(vram_slots, total_routed, hg_ws_sm_wait_mode());
        whole_step_graph_ = ws_sm_wait_;
        if (m7a_fast_combine_ || ws_sm_wait_) {
            std::fprintf(stderr, "hydragen v2 composition: M15 high-VRAM fastpath - M7A_FAST_COMBINE %d "
                                 "WS_SM_WAIT %d (slots %lld/%lld)\n",
                         (int) m7a_fast_combine_, (int) ws_sm_wait_,
                         (long long) vram_slots, (long long) total_routed);
        }
    }
    // §308 M1b: the residency service counts the routing from the first window and, at each epoch
    // boundary, retargets the tier's slots toward the live hot set.  It only ever runs when the hit
    // path is on, because the table it updates (res_) is the hit path's residency view.
    // §367 (350 M5-A): ONE service per tier.  A hook that names Config::shared_res_svc feeds that service with
    // its routing and never fires a swap of its own; the owner alone retargets the tier, and the borrower
    // reloads its own residency view with refresh_residency() after each epoch advance.  A borrower that also
    // asked for its own epoch cadence would be a bug in the caller, not a configuration, so it is refused here
    // rather than silently downgraded.
    res_owner_ = (cfg_.shared_res_svc == nullptr);
    if (!res_owner_ && cfg_.residency.enabled) {
        err = "CompositionHook: a hook with Config::shared_res_svc must leave Config::residency disabled "
              "(single-owner residency, 367)";
        return false;
    }
    res_svc_p_ = res_owner_ ? &res_svc_ : cfg_.shared_res_svc;
    if (res_owner_) {
        ResidencyService::Config res_cfg = cfg_.residency;
        res_cfg.auto_cadence = cfg_.res_auto_cadence;
        res_svc_.open(res_cfg, model.geometry().n_layers, model.geometry().n_expert);
    }
    std::fprintf(stderr, "hydragen v2 composition: 367 residency - owner %d cadence %lld max_swaps %lld\n",
                 (int) res_owner_, (long long) (res_owner_ ? cfg_.residency.epoch_windows : 0),
                 (long long) (res_owner_ ? cfg_.residency.max_swaps_per_epoch : 0));
    const sc::ModelGeometry& g = model.geometry();

    // The co-paged indexer stores POOLED FP16 rows (§308); the kernels read the flag from the environment at
    // first use, so it must be set before any QSA shape is asked for.  (The shipped `qsa_set_kv_int8` global
    // steers only the legacy session's KV-mode selection - layer.cpp, off the keep-list; this core wires the
    // int8 pools explicitly in bind_stream, so it is not called.)
#ifdef _WIN32
    _putenv_s("STRATA_IDX_POOL_F16", "1");   // MSVC: _putenv_s is the setenv(..., ..., 1) form
#else
    setenv("STRATA_IDX_POOL_F16", "1", 1);
#endif

    // Parity contract with the build-303 oracle: the oracle runs the native pack, and `--native` pins the whole
    // arithmetic toggle set (generate.cpp:4782-4783 applied at 5693-5711/5730).  The v2 core must run the SAME
    // pinned kernels or the dlogit gate compares different math.  Defaults not touched by --native keep their
    // shipped values (fast_attn/fast_select/publish_kernel/fused_gdn ON, native_flash_attn_short OFF).
    sk::gr_set_fp32_activations(false);
    sk::gr_set_native_mmvf(true);
    // (The `sc::layer_set_fused_gr` / `sc::layer_set_native_bf16` toggles the committed composition pinned are
    // layer.cpp's own block-path switches - defined in layer.cpp, read by no linked kernel.  With layer.cpp off
    // the keep-list they are not called; the kernel-level toggles below are what pin this core's arithmetic.)
    sk::ple_set_native_bf16(true);
    sk::shared_expert_set_native_bf16(true);
    sk::native_moe_combine_set_enabled(true);
    sk::native_gdn_set_enabled(true);
    sk::native_router_set_enabled(true);
    sk::native_qsa_set_enabled(true);
    sk::native_qsa_indexer_set_enabled(true);
    sk::native_rope_set_enabled(true);
    sk::ple_set_native_postops(true);

    sh_ = sc::qsa_shapes(g);
    if (g.has_indexer() && !sh_.idx_pool_f16) { err = "CompositionHook: the indexer pool did not come up FP16"; return false; }

    // The PLE hash constants and the rope config come from the model file, exactly as the oracle resolves
    // them (generate.cpp:5272-5294): artifact defaults, overridden by the shard's own metadata keys.  Zeroed
    // PleConsts is a divide-by-zero in ngram_rows - the SIGFPE this replaced.
    ple_consts_ = sk::ple_artifact_consts();
    rope_ = sk::rope_scaling();
    if (g.rope_freq_base > 0.0) rope_.freq_base = g.rope_freq_base;
    if (!cfg_.native_gguf.empty()) {
        try {
            strata::GgufFile mg(cfg_.native_gguf);
            const strata::MetaValue* av = mg.get("general.architecture");
            const std::string pfx = (av && !av->s.empty() ? av->s : std::string(strata::model_family_arch(g.family))) + ".";
            if (const strata::MetaValue* v = mg.get(pfx + "rope.freq_base")) rope_.freq_base = v->num();
            if (const strata::MetaValue* v = mg.get(pfx + "rope.scaling.type")) {
                const std::string t = v->s;
                if (t == "none") rope_.type = sk::RopeScalingType::None;
                else if (t == "linear") rope_.type = sk::RopeScalingType::Linear;
                else if (t == "yarn") rope_.type = sk::RopeScalingType::YaRN;
                else { err = "CompositionHook: unknown rope.scaling.type '" + t + "'"; return false; }
            }
            if (const strata::MetaValue* v = mg.get(pfx + "rope.scaling.factor")) rope_.factor = v->num();
            if (const strata::MetaValue* v = mg.get(pfx + "rope.scaling.original_context_length")) rope_.orig_ctx = v->num();
            auto arr = [&](const char* k, std::vector<uint64_t>& out) {
                const strata::MetaValue* v = mg.get(pfx + k);
                if (v == nullptr || v->type != strata::MetaType::ARRAY) return false;
                for (const strata::MetaValue& e : v->items) out.push_back(e.u);
                return true;
            };
            std::vector<uint64_t> pm, pv, po;
            const bool a1 = arr("ple.layer_multipliers", pm), a2 = arr("ple.head_vocab_sizes", pv),
                         a3 = arr("ple.head_offsets", po);
            if (a1 || a2 || a3) {
                std::string perr;
                if (!(a1 && a2 && a3) ||
                    !sk::ple_consts_from_arrays(pm, pv, po, 0, ple_consts_, perr)) {
                    err = "CompositionHook: the PLE hash constants in the model file are not usable: " +
                          ((a1 && a2 && a3) ? perr : std::string("one of the three arrays is missing"));
                    return false;
                }
            }
            if (const strata::MetaValue* v = mg.get(pfx + "ple.eos_token_id")) {
                if (v->is_num() && (int64_t) v->u > 0) ple_consts_.eos_token_id = (int32_t) v->u;
            }
        } catch (const std::exception& e) { err = std::string("CompositionHook: metadata shard: ") + e.what(); return false; }
    }

    n_qsa_ = 0; n_gdn_ = 0;
    n_phys_layers_ = g.n_layers;
    if (cfg_.schedule != nullptr) {
        if (!cfg_.schedule->validate(err)) {
            err = "CompositionHook: invalid layer schedule: " + err;
            return false;
        }
        if (cfg_.schedule->n_phys_layers() != g.n_layers) {
            err = "CompositionHook: schedule n_phys_layers (" + std::to_string(cfg_.schedule->n_phys_layers()) +
                  ") != model n_layers (" + std::to_string(g.n_layers) + ")";
            return false;
        }
        sched_ = cfg_.schedule;
        default_sched_.reset();
    } else {
        default_sched_ = std::make_unique<LinearLayerSchedule>(g.n_layers);
        sched_ = default_sched_.get();
    }
    n_visits_ = sched_->n_visits();
    visit_phys_.resize((size_t) n_visits_);
    visit_repeat_.assign((size_t) n_visits_, 0);
    visit_is_qsa_.resize((size_t) n_visits_);
    visit_qsa_ord_.assign((size_t) n_visits_, -1);
    visit_gdn_ord_.assign((size_t) n_visits_, -1);
    qsa_visit_phys_.clear();
    gdn_visit_phys_.clear();
    phys_visit_count_.assign((size_t) n_phys_layers_, 0);
    for (int64_t p = 0; p < n_phys_layers_; ++p) phys_visit_count_[(size_t) p] = sched_->visit_count(p);
    if (res_owner_) res_svc_.set_visit_weights(phys_visit_count_);
    gdn_norm_w_.clear();
    qsa_knorm_w_.clear();
    std::vector<int> visit_seen((size_t) n_phys_layers_, 0);
    for (int64_t v = 0; v < n_visits_; ++v) {
        const int64_t phys = sched_->weight_layer(v);
        visit_phys_[(size_t) v] = phys;
        visit_repeat_[(size_t) v] = visit_seen[(size_t) phys]++;
        const bool is_q = sc::is_qsa_layer(g, phys);
        visit_is_qsa_[(size_t) v] = is_q ? 1 : 0;
        const std::string bp = "blk." + std::to_string(phys) + ".";
        if (is_q) {
            visit_qsa_ord_[(size_t) v] = n_qsa_++;
            qsa_visit_phys_.push_back(phys);
            if (g.has_indexer()) {
                const sc::WeightRef* wikn = model_->weights().find((bp + "indexer.k_norm.weight").c_str());
                qsa_knorm_w_.push_back(wikn ? (const float*) wikn->data : nullptr);
            }
        } else {
            visit_gdn_ord_[(size_t) v] = n_gdn_++;
            gdn_visit_phys_.push_back(phys);
            const sc::WeightRef* wnm = model_->weights().find((bp + "ssm_norm.weight").c_str());
            gdn_norm_w_.push_back(wnm ? (const float*) wnm->data : nullptr);
        }
    }
    if (kv_->geometry().n_qsa_layers < n_qsa_) {
        err = "CompositionHook: PagedKvPool n_qsa_layers (" + std::to_string(kv_->geometry().n_qsa_layers) +
              ") < schedule QSA visits (" + std::to_string(n_qsa_) + ")";
        return false;
    }
    if (states_->bytes().n_gdn_layers < n_gdn_) {
        err = "CompositionHook: StreamStatePool n_gdn_layers (" + std::to_string(states_->bytes().n_gdn_layers) +
              ") < schedule GDN visits (" + std::to_string(n_gdn_) + ")";
        return false;
    }
    topk_ = g.n_expert_used;

    // The CPU expert pool: the same adapter the shipped drive uses, minus the tier (parity: no cache, no
    // residency - every routed expert is computed by the pool).  §366: a borrower takes the owner's pool
    // instead of building its own - the ping-pong probe is single-threaded, so the two lanes enter the pool
    // one at a time and the shared pool needs no lock.  §446 (M6-Win3): the owning pool takes
    // cfg.pool_affinity (default Auto).  Parity: on a NON-hybrid CPU detect_cpu_topology takes the exact
    // same branch for Auto as for All (pool.cpp:337 Windows, :517 Linux: `affinity == All || !is_hybrid`,
    // and the hybrid worker-count rule at pool.cpp:798 is gated on is_hybrid too), so the 12 GB / Ryzen
    // fleet's pool - pin, host_works, worker cores, count - is byte-identical to ExpertPool(n) before.
    // §449 (M6-Win4): the worker COUNT is resolved, not hardcoded.  The default pool_threads 0 on a
    // hybrid CPU with Auto/PCores affinity hands the count to pool.cpp:798 -> max(1, p_cores - 1) = 7
    // pure physical P-cores on the 8P+12E i7-14700K (the §449 audit: the hardcoded 11 spilled 4 workers
    // onto SMT siblings / E-cores).  On a NON-hybrid CPU the helper returns 11 VERBATIM, so the Ryzen
    // fleet builds the exact ExpertPool(11) it built before.  An explicit pool_threads > 0 still wins
    // verbatim through pool.cpp:793.  detect_cpu_topology(true, affinity) is the same pure read the
    // ExpertPool ctor performs internally (pool.cpp:734); a borrower never runs it.
    static_assert((int) sk::cpu::PoolAffinity::Auto == 0 && (int) sk::cpu::PoolAffinity::All == 2,
                  "PoolAffinity enum values must match v2_resolve_hybrid_pool_open");
    sk::cpu::PoolAffinity eff_aff = cfg_.pool_affinity;
    if (owns_pool_) {
        const sk::cpu::CpuTopology topo = sk::cpu::detect_cpu_topology(true, cfg_.pool_affinity);
        const bool explicit_aff = (cfg_.pool_affinity != sk::cpu::PoolAffinity::Auto) ||
                                  (hg_env("HG_POOL_AFFINITY") != nullptr);
        int nw = 0;
        int eff_aff_i = (int) cfg_.pool_affinity;
        v2_resolve_hybrid_pool_open(cfg.pool_threads, topo.is_hybrid, topo.p_cores, topo.e_cores,
                                    (int) cfg_.pool_affinity, explicit_aff, hg_pool_hybrid_ecores_on(),
                                    11, nw, eff_aff_i);
        eff_aff = (sk::cpu::PoolAffinity) eff_aff_i;
        pool_ = new sk::cpu::ExpertPool(nw, true, true, eff_aff);
        const int64_t pool_threads = (int64_t) pool_->workers() + (pool_->host_works() ? 1 : 0);
        pool_->set_auto_task_min_rows(hg_pool_auto_tasks_for_pool_threads(pool_threads));
    } else {
        pool_ = cfg_.shared_pool;
    }
    if (owns_pool_)
        std::fprintf(stderr, "hydragen pool: workers=%d affinity=%s hybrid=%d (p=%d e=%d)\n",
                     pool_->workers(), pool_affinity_name(eff_aff), (int) pool_->is_hybrid(),
                     pool_->p_cores(), pool_->e_cores());
    disp_.pool = pool_;
    disp_.src = &model.expert_source();
    disp_.n_expert = g.n_expert;
    disp_.hit_cpu_order = true;
    disp_.jobs.resize((size_t) g.n_expert);

    // ---- the warm GPU hit path (M1-G3).  The tier is opened and profile-filled by the caller BEFORE open();
    // the residency table is static for the run (no admission, no eviction - the frozen config's
    // --adapt-swaps 0), so res_ is read-only from here.  host_res makes the pool skip resident rows; the plan
    // sink hands back the GPU's groups, and the publish callback launches them on the fetch stream beside the
    // pool (the intra-layer GPU||CPU overlap the gate measures).  Parity: the frozen oracle ran its own tier
    // (--expert-cache 2048, --expert-cache-cpu-order), so hits are the oracle's arithmetic, not a deviation.
    if (cfg_.use_hits) {
        sc::ExpertCache& xc = model_->experts();
        if (!xc.valid()) { err = "CompositionHook: use_hits needs an open expert tier"; close(); return false; }
        res_.assign((size_t) g.n_layers * (size_t) g.n_expert, (int32_t) sc::kNotResident);
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e)
                res_[(size_t) l * (size_t) g.n_expert + (size_t) e] = xc.slot_of(l, e);
        // §331f: STRATA_ROUTE_PRIOR=lambda (opt-in, changes the output) - cache-conditioned routing, the shipped
        // engine's residency-biased top-10 (src/kernels/cuda/route_prior.cu, called for a verify window at
        // verify.cpp:2235).  Read exactly the way the shipped engine reads it (verify.cpp:287-290): the value is
        // read once, any set value is the user's own, unset resolves through route_prior_default, which has been
        // 0 on every card since the owner decision of 2026-10-29 (#4402).  Unset therefore means this hook never
        // calls the kernel and the v2 path stays byte-identical (owner rule).  The frozen v0a-v3 arms pass 0.8.
        static const char* const rp_env = hg_env("HG_ROUTE_PRIOR");   // M6 (§357): legacy STRATA_ROUTE_PRIOR still resolves
        route_prior_ = strata::route_prior_resolve(rp_env, false, false, 0.0);
        res_dirty_ = true;
        const int64_t cap = (int64_t) mt_cap_ * topk_;
        // The pool writes every plan array unconditionally - start2[fetches] included, even with no PCIe share -
        // so the block carries all of them: counts(4), start(cap+1), dst(cap), tok(cap), ptr(cap)+ptr2(cap) as
        // u64 pairs, start2(cap+1), dst2(64) as u64 pairs.
        plan_i32_ = 4 + (cap + 1) + 2 * cap;
        ptr_off_ = (plan_i32_ + 1) & ~1ll;   // the u64 array starts on an even int32 index
        // ptr occupies [ptr_off_, ptr_off_ + 2*cap) as u64 pairs and ptr2 the next 2*cap int32 after it, so the
        // start2 array has to begin at ptr_off_ + 4*cap.  Putting it at ptr_off_ + 2*cap aliases it onto ptr2:
        // the pool writes ptr2[q] then start2[q] for the same group, the small CSR offsets win, and the grouped
        // kernel dereferences an address like 3 - `copy_from_mapped launch: an illegal memory access` on the
        // first window of the first request (measured, §328f arm `v2-328f`, 2026-12-05).
        s2_off_ = ptr_off_ + 4 * cap;
        d2_off_ = (s2_off_ + (cap + 1) + 1) & ~1ll;
        h_plan_.assign((size_t) d2_off_ + 2 * 64, 0);
        h_ptr_ = (unsigned long long*) (h_plan_.data() + ptr_off_);
        sink_.counts = h_plan_.data();
        sink_.start = h_plan_.data() + 4;
        sink_.dst = h_plan_.data() + 4 + (cap + 1);
        sink_.tok = sink_.dst + cap;
        sink_.ptr = h_ptr_;
        sink_.ptr2 = h_ptr_ + cap;
        sink_.start2 = h_plan_.data() + s2_off_;
        sink_.dst2 = (unsigned long long*) (h_plan_.data() + d2_off_);
        sink_.cap = cap;
        sink_.publish = &CompositionHook::publish_hit_plan;
        sink_.ctx = this;
        disp_.host_res = res_.data();
        disp_.cache_base = xc.device_slot(0);
        disp_.cache_slot_off = xc.slot_offsets();
        disp_.cache_blob = (int64_t) sk::cpu::expert_layout().max_blob;
        disp_.plan = &sink_;
        if (whole_step_graph_) {
            const int64_t ns = xc.full_slots();
            if (ns > 0) {
                std::vector<uint64_t> soff((size_t) ns);
                for (int64_t si = 0; si < ns; ++si) soff[(size_t) si] = xc.slot_offset(si);
                if (cudaMalloc((void**) &slot_off_dev_, (size_t) ns * sizeof(uint64_t)) != cudaSuccess ||
                    cudaMemcpy(slot_off_dev_, soff.data(), (size_t) ns * sizeof(uint64_t),
                               cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "CompositionHook: M15 slot_off_dev allocation failed"; close(); return false;
                }
            }
            ws_disp_ = disp_;
            ws_disp_.plan = nullptr;       // pure CPU miss dispatch: zero CUDA calls
            ws_disp_.pcie_num = 0;
        }
        /// §328f (PCIe expert streaming on the decode path).  The v2 window asked the pool for a plan and got one,
        /// but never told it what SHARE of the misses may come over PCIe: `pcie_num` stayed 0, so
        /// `pcie_ok` was false at expert_source.cpp:5058, `m` was 0, and 100% of the misses went to the CPU pool -
        /// while the frozen v0a-v3 comparator splits its misses ~50/50 CPU/PCIe.  The sink already carried the
        /// PCIe arrays (ptr2/start2/dst2 above); what was missing was the share, the mode, and the second grouped
        /// launch that consumes the groups.  Mode 1 = the grouped kernel reads the arena's device alias directly
        /// (no staging buffer, no host CUDA call inside the window - the failure mode issue #31 documents for the
        /// DMA mode).  If the arena is not registered, `pcie_layer` is false and the pool takes m = 0: the layer
        /// runs exactly as it did, which is why this is safe to ask for unconditionally.
        if (cfg_.pcie_frac > 0.0) {
            const int64_t fn = (int64_t) (cfg_.pcie_frac * 256.0);
            disp_.pcie_num = (int32_t) std::max<int64_t>(1, std::min<int64_t>(256, fn));
            // §336-C1 (3): the PCIe share's transport.  Mode 1 (10e9ab46) hands the grouped kernel the ARENA's
            // device alias and the kernel reads the blob over PCIe inside the launch, uncached and beside the
            // CPU pool's own reads of the same pages - §328f measured that as the net-negative arm (25 s of
            // pool saving bought with 69 s of upload).  Mode 2 (the shipped engine's graph arm) stages the
            // blobs into a VRAM buffer with `fetch_blobs` and points the plan at the staging with
            // `rebase_ptrs`, both stream-ordered on the publish stream beside the CPU pool, so the grouped
            // launch reads VRAM.  The pool gates each layer's fetches at `staging_cap` (expert_source.cpp:5113),
            // so the cap is the arm's real share limit and HG_PCIE_CAP moves it for BOTH modes - the
            // mode-1-vs-mode-2 parity check needs the same cap on both sides.
            int64_t pcie_cap = 64;   // M6-Win: renamed from 'cap' - it shadowed an outer local (MSVC C4456)   // 10e9ab46: mode 1 asks for the pool's own hard limit, with no buffer behind it
            const char* cap_env = hg_env("HG_PCIE_CAP");
            const int64_t cap_set = cap_env ? std::atoll(cap_env) : 0;
            if (cap_set > 0) pcie_cap = cap_set;
            if (pcie_staged_) {
                if (cap_set <= 0) pcie_cap = kPcieStagingBlobs;
                const int64_t bb = (int64_t) sk::cpu::expert_layout().max_blob;
                if (cudaMalloc((void**) &pcie_staging_, (size_t) pcie_cap * (size_t) bb) != cudaSuccess) {
                    err = "CompositionHook: the PCIe staging buffer could not be allocated";
                    close(); return false;
                }
                pcie_staging_cap_ = pcie_cap;
                sink_.pcie_mode = 2;
                sink_.staging_cap = pcie_cap;
            } else {
                sink_.pcie_mode = 1;
                sink_.staging_cap = pcie_cap;
            }
            int64_t pcie_layers = 0;
            for (int64_t l = 0; l < g.n_layers; ++l)
                if (disp_.src->pcie_layer(l)) ++pcie_layers;
            std::fprintf(stderr, "hydragen v2 composition: PCIe expert share on decode path - pcie_num %d/256 "
                                 "(frac %.3f), mode %d (%s), staging cap %lld, %lld/%lld layers device-addressable\n",
                         disp_.pcie_num, cfg_.pcie_frac, sink_.pcie_mode,
                         sink_.pcie_mode == 2 ? "fetch_blobs stages into VRAM" : "direct from the arena",
                         (long long) sink_.staging_cap, (long long) pcie_layers, (long long) g.n_layers);
        } else if (cfg_.pcie_auto) {
            int64_t pcie_layers = 0;
            int64_t cal_l = -1;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                if (disp_.src && disp_.src->pcie_layer(l)) {
                    ++pcie_layers;
                    if (cal_l < 0) cal_l = l;
                }
            }
            bool wddm_inert = false;
#if defined(_WIN32)
            if (!hg_pcie_wddm_auto_on()) {
                int cur_dev = 0;
                cudaDeviceProp dprop{};
                if (cudaGetDevice(&cur_dev) == cudaSuccess &&
                    cudaGetDeviceProperties(&dprop, cur_dev) == cudaSuccess &&
                    dprop.tccDriver == 0) {
                    wddm_inert = true;
                }
            }
#endif
            if (wddm_inert || pcie_layers <= 0 || whole_step_graph_ || !res_owner_) {
                pcie_auto_active_ = false;
                disp_.pcie_num = 0;
                std::fprintf(stderr, "hydragen v2 composition: PCIe auto-share inert "
                                     "(pcie_layers=%lld/%lld, whole_step_graph=%d, wddm_inert=%d, 0 B staging)\n",
                             (long long) pcie_layers, (long long) g.n_layers, (int) whole_step_graph_,
                             (int) wddm_inert);
            } else {
                const auto& lay_cal = sk::cpu::expert_layout();
                const int64_t max_blob = (int64_t) lay_cal.max_blob;
                int64_t pcie_cap = 64;
                const char* cap_env = hg_env("HG_PCIE_CAP");
                const int64_t cap_set = cap_env ? std::atoll(cap_env) : 0;
                if (cap_set > 0) pcie_cap = cap_set;
                if (pcie_staged_) {
                    if (cap_set <= 0) pcie_cap = kPcieStagingBlobs;
                    if (cudaMalloc((void**) &pcie_staging_, (size_t) pcie_cap * (size_t) max_blob) != cudaSuccess) {
                        err = "CompositionHook: the PCIe staging buffer could not be allocated";
                        close(); return false;
                    }
                    pcie_staging_cap_ = pcie_cap;
                    sink_.pcie_mode = 2;
                    sink_.staging_cap = pcie_cap;
                } else {
                    sink_.pcie_mode = 1;
                    sink_.staging_cap = pcie_cap;
                }
                const int64_t bb = (cal_l >= 0) ? (int64_t) lay_cal.blob_bytes(cal_l) : 0;
                std::vector<const uint8_t*> cal_blobs;
                if (cal_l >= 0 && bb > 0) {
                    cal_blobs.reserve(16);
                    for (int64_t k = 0; k < g.n_expert && (int64_t) cal_blobs.size() < 16; ++k) {
                        const uint8_t* bp = disp_.src->blob_stable(cal_l, k);
                        if (bp != nullptr) cal_blobs.push_back(bp);
                    }
                }
                double bw_pcie = 12.0;
                if (pcie_staging_ != nullptr && !cal_blobs.empty() && bb > 0 && pcie_cap > 0) {
                    for (int w = 0; w < 4; ++w) {
                        const uint8_t* src_b = cal_blobs[(size_t) (w % (int) cal_blobs.size())];
                        uint8_t* dst_b = pcie_staging_ + (size_t) (w % (int) pcie_cap) * (size_t) max_blob;
                        (void) cudaMemcpy(dst_b, src_b, (size_t) bb, cudaMemcpyHostToDevice);
                    }
                    (void) cudaDeviceSynchronize();
                    const int reps = 8;
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < reps; ++r) {
                        const uint8_t* src_b = cal_blobs[(size_t) (r % (int) cal_blobs.size())];
                        uint8_t* dst_b = pcie_staging_ + (size_t) (r % (int) pcie_cap) * (size_t) max_blob;
                        (void) cudaMemcpy(dst_b, src_b, (size_t) bb, cudaMemcpyHostToDevice);
                    }
                    (void) cudaDeviceSynchronize();
                    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    bw_pcie = (double) ((int64_t) reps * bb) / (std::max(1e-6, sec) * 1e9);
                }
                double bw_cpu = 8.0;
                if (!cal_blobs.empty() && bb > 0) {
                    volatile uint64_t warm_sink = 0;
                    for (const uint8_t* bp : cal_blobs) {
                        uint64_t acc = 0;
                        for (int64_t off = 0; off + 8 <= bb; off += 64) {
                            uint64_t v = 0;
                            std::memcpy(&v, bp + off, sizeof(v));
                            acc += v;
                        }
                        warm_sink += acc;
                    }
                    (void) warm_sink;
                    const int nth = std::min<int>(8, std::max<int>(1, pool_ ? pool_->workers() : 4));
                    std::vector<std::thread> ths;
                    ths.reserve((size_t) nth);
                    std::vector<uint64_t> sums((size_t) nth, 0);
                    std::atomic<int> ready{0};
                    std::atomic<bool> go{false};
                    for (int ti = 0; ti < nth; ++ti) {
                        ths.emplace_back([&, ti]() {
                            ready.fetch_add(1, std::memory_order_release);
                            while (!go.load(std::memory_order_acquire)) {
                                std::this_thread::yield();
                            }
                            uint64_t acc = 0;
                            for (size_t bi = (size_t) ti; bi < cal_blobs.size(); bi += (size_t) nth) {
                                const uint8_t* bp = cal_blobs[bi];
                                for (int64_t off = 0; off + 8 <= bb; off += 64) {
                                    uint64_t v = 0;
                                    std::memcpy(&v, bp + off, sizeof(v));
                                    acc += v;
                                }
                            }
                            sums[(size_t) ti] = acc;
                        });
                    }
                    while (ready.load(std::memory_order_acquire) < nth) {
                        std::this_thread::yield();
                    }
                    const auto t0 = std::chrono::steady_clock::now();
                    go.store(true, std::memory_order_release);
                    for (auto& th : ths) th.join();
                    volatile uint64_t total_sink = 0;
                    for (uint64_t s_val : sums) total_sink += s_val;
                    (void) total_sink;
                    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    const double total_bytes = (double) cal_blobs.size() * (double) bb;
                    bw_cpu = std::max(8.0, total_bytes / (std::max(1e-6, sec) * 1e9));
                }
                pcie_frac_max_ = std::max(0.05, std::min(hg_pcie_auto_max_frac(), bw_pcie / (bw_cpu + bw_pcie)));
                pcie_cur_frac_ = std::min(0.12, 0.5 * pcie_frac_max_);
                pcie_pool_share_ewma_ = 0.45;
                pcie_dyn_cap_ = std::min(0.16, pcie_frac_max_);
                pcie_ms_on_ewma_ = 0.0;
                pcie_ms_off_ewma_ = 0.0;
                pcie_on_samples_ = 0;
                pcie_off_samples_ = 0;
                pcie_elig_count_ = 0;
                pcie_win_was_probe_off_ = false;
                pcie_win_rows_ = 1;
                pcie_win_spec_solo_ = false;
                pcie_auto_active_ = true;
                disp_.pcie_num = (int32_t) std::max<int64_t>(1, std::min<int64_t>(256, std::llround(pcie_cur_frac_ * 256.0)));
                st_.pcie_cal_bw_pcie_gbs = bw_pcie;
                st_.pcie_cal_bw_cpu_gbs = bw_cpu;
                st_.pcie_auto_frac_max = pcie_frac_max_;
                st_.pcie_auto_last_num = disp_.pcie_num;
                std::fprintf(stderr, "hydragen v2 composition: PCIe auto-share armed - bw_pcie=%.2f GB/s "
                                     "bw_cpu=%.2f GB/s frac_max=%.3f init_num=%d/256 mode=%d staging_cap=%lld "
                                     "(%lld/%lld layers addressable)\n",
                             bw_pcie, bw_cpu, pcie_frac_max_, disp_.pcie_num,
                             (int) sink_.pcie_mode, (long long) sink_.staging_cap,
                             (long long) pcie_layers, (long long) g.n_layers);
            }
        }
        if (cudaMalloc((void**) &plan_dev_, h_plan_.size() * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void**) &hit_out_, (size_t) mt_cap_ * topk_ * g.n_embd * 4) != cudaSuccess ||
            cudaMalloc(&hit_scratch_, sk::native_expert_scratch_bytes((int64_t) mt_cap_ * topk_, g.n_ff)) != cudaSuccess ||
            cudaMalloc(&nat_xq_win_, (size_t) mt_cap_ * (g.n_embd / 32) * 36) != cudaSuccess ||
            cudaEventCreate(&ev_hit_a_) != cudaSuccess || cudaEventCreate(&ev_hit_b_) != cudaSuccess) {
            err = "CompositionHook: the hit path could not allocate"; close(); return false;
        }
        const auto& lay = sk::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l) had_gu_any_ = had_gu_any_ || lay.fmt[l].had_gu;
        if (had_gu_any_) {
            if (cudaMalloc((void**) &nat_xr_win_, (size_t) mt_cap_ * g.n_embd * 4) != cudaSuccess) {
                err = "CompositionHook: the Hadamard staging failed"; close(); return false;
            }
            had_sx_ = (const float*) sk::hadamard_device_signs(sk::cpu::hadamard_signs((int) g.n_embd), (int) g.n_embd);
            had_sh_ = (const float*) sk::hadamard_device_signs(sk::cpu::hadamard_signs((int) g.n_ff), (int) g.n_ff);
            if (had_sx_ == nullptr || had_sh_ == nullptr) { err = "CompositionHook: the Hadamard signs failed"; close(); return false; }
        }
    }

    if (!owns_ple_) {
        // §366 (350 M5-A): the borrower maps nothing - the owner's PLE shard is the same read-only table, and
        // the ping-pong's issue/collect pair is self-contained per row and runs on one host thread, so two
        // hooks sharing it never interleave inside a row.  close() leaves the borrowed table alone.
        if (model_->runtime_geometry().has_ple && !cfg_.shared_ple->is_open()) {
            err = "CompositionHook: the borrowed PLE table is not open";
            if (owns_pool_) delete pool_;
            pool_ = nullptr;
            return false;
        }
    } else if (!cfg_.ple_gguf.empty() && model_->runtime_geometry().has_ple) {
        sk::PleIoOptions pio;   // default: mmap the second shard
        if (!ple_table_.open(cfg_.ple_gguf, err, pio)) {
            err = "CompositionHook: PLE table open: " + err;
            if (owns_pool_) delete pool_;
            pool_ = nullptr;
            return false;
        }
    }
    if (model_->runtime_geometry().has_ple) {
        const sk::PleTable* pt_chk = ple_table();
        if (pt_chk && pt_chk->is_open()) {
            if ((int64_t) pt_chk->head_dim() * sk::PLE_N_HEADS != g.n_embd) {
                err = "CompositionHook: PLE table head_dim (" + std::to_string(pt_chk->head_dim()) + ") * " +
                      std::to_string(sk::PLE_N_HEADS) + " != n_embd (" + std::to_string(g.n_embd) + ")";
                if (owns_ple_) ple_table_.close();
                if (owns_pool_) { delete pool_; pool_ = nullptr; }
                return false;
            }
            for (int h = 0; h < sk::PLE_N_HEADS; ++h) {
                if (ple_consts_.offset[h] > pt_chk->rows() ||
                    ple_consts_.vocab[h] > pt_chk->rows() - ple_consts_.offset[h]) {
                    err = "CompositionHook: PLE head " + std::to_string(h) + " range [" +
                          std::to_string(ple_consts_.offset[h]) + ", +" + std::to_string(ple_consts_.vocab[h]) +
                          ") exceeds PLE table rows (" + std::to_string(pt_chk->rows()) + ")";
                    if (owns_ple_) ple_table_.close();
                    if (owns_pool_) { delete pool_; pool_ = nullptr; }
                    return false;
                }
            }
        }
    }

    // One RoPE table for the hook's capacity, shared by every stream's QsaStates (float64-built on the host).
    // §366: with both shared_rope_cos and shared_rope_sin set the hook borrows the owner's tables - same
    // capacity, same rope config, so the numbers are identical and the VRAM is not paid twice.  The owner
    // already registered them with sk::rope_table_set (a process-global), so the borrower skips that too.
    if (!owns_rope_) {
        rope_cos_ = cfg_.shared_rope_cos;
        rope_sin_ = cfg_.shared_rope_sin;
    } else {
        if (cudaMalloc((void**) &rope_cos_, (size_t) cfg.max_cells * (sh_.n_rot / 2) * 4) != cudaSuccess ||
            cudaMalloc((void**) &rope_sin_, (size_t) cfg.max_cells * (sh_.n_rot / 2) * 4) != cudaSuccess) {
            err = "CompositionHook: the RoPE tables failed"; close(); return false;
        }
        std::vector<float> hc((size_t) cfg.max_cells * (sh_.n_rot / 2)), hs((size_t) cfg.max_cells * (sh_.n_rot / 2));
        sk::build_rope_table((int) sh_.n_rot, rope_, (int) cfg.max_cells, hc.data(), hs.data());
        cudaMemcpy(rope_cos_, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(rope_sin_, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
        if (sh_.n_rot == 64) sk::rope_table_set(rope_cos_, rope_sin_, (int) cfg.max_cells, rope_);
    }
    if (!alloc_window(err)) { close(); return false; }
    // §328 A1 probe: the per-window wall split.  Off unless asked for, so a gate arm runs without it.
    tele_ = Tele{};
    tele_.on = env_on("HG_DECODE_TELE", false);
    if (tele_.on && (cudaEventCreate(&ev_win_a_) != cudaSuccess || cudaEventCreate(&ev_win_b_) != cudaSuccess)) {
        err = "CompositionHook: the anatomy probe could not create its events"; close(); return false;
    }
    if (tele_.on)
        std::fprintf(stderr, "v2 tele: anatomy probe ON (HG_DECODE_TELE): per-window split bucketed by "
                             "rows, per-layer hit counts, tier release/restore walls\n");
    open_ = true;
    return true;
}

// The window buffers: the Verifier's own set (record_window's locals, verify.cpp:1339-1420 + the init sizing
// at 946-948), sized by the same kWindowMaxT.  The v2 window is one wide batch, so these live once per hook,
// not once per stream - the same law that makes the shipped window graph capturable (fixed addresses).
bool CompositionHook::alloc_window(std::string& err) {
    const sc::ModelGeometry& g = model_->geometry();
    const bool has_hc = g.has_hyper_connections();
    const bool has_idx = g.has_indexer();
    const bool has_ple = model_->runtime_geometry().has_ple;
    const int64_t N = g.n_embd, HC = g.hc, HC_BUF = has_hc ? HC : 1, K = topk_, C = g.ssm_conv_channels,
                  ZV = g.ssm_value_dim, HV = g.ssm_v_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv,
                  IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, NFF = g.n_ff_shexp;
    MT_ = mt_cap_;   // §366: window_cap_for(cfg_.window_max_t); kWindowMaxT unless a lane asked for less
    // M10-B2: dense GQA has no indexer (idx_block==0, idx_top_k==0); cap_=2048 gives 32 bounded-split decode
    // chunks (~8.5 MiB scratch regardless of 4K..262K context) and avoids div-by-zero on idx_block.
    cap_ = has_idx ? sk::qsa_selection_width(sk::kTopkMaxCells, sh_) : 2048;
    max_blocks_ = has_idx ? (cfg_.max_cells / sh_.idx_block + 2) : 0;
    attn_scratch_floats_ = sk::qsa_decode_attn_scratch_floats(cap_, sh_);
    n_vocab_ = g.n_vocab;
    // The Verifier sizes this scratch as max(max(N, ZV), NH*HD) (verify.cpp:957).  On the shipped geometry
    // NH*HD == ZV (24*256 == 6144), so the missing term is latent here, but any geometry whose attention
    // output is the widest tensor would overflow the window buffer.
    const int64_t zmax = std::max(N, std::max(ZV, NH * HD));
    auto alloc = [&](void** p, size_t floats, int elem, const char* what) {
        if (floats == 0) { *p = nullptr; return true; }
        if (cudaMalloc(p, floats * (size_t) elem) != cudaSuccess) {
            err = std::string("CompositionHook: the window buffer ") + what + " failed";
            return false;
        }
        return true;
    };
    const size_t hc_dim = has_hc ? (size_t) (HC * N) : 0;
    if (!alloc((void**) &R_, (size_t) MT_ * HC_BUF * N, 4, "R") ||
        !alloc((void**) &xn_, has_hc ? (size_t) MT_ * HC * N : 0, 4, "xn") ||
        !alloc((void**) &emb_, (size_t) MT_ * N, 4, "emb") ||
        !alloc((void**) &mixed_, (size_t) MT_ * N, 4, "mixed") ||
        !alloc((void**) &head_mixed_, (size_t) MT_ * N, 4, "head_mixed") ||
        !alloc((void**) &bo_, (size_t) MT_ * N, 4, "bo") ||
        !alloc((void**) &shared_, (size_t) MT_ * N, 4, "shared") ||
        !alloc((void**) &ple_win_, has_ple ? (size_t) MT_ * N : 0, 4, "ple_win") ||
        !alloc((void**) &ple_val_win_, has_ple ? (size_t) MT_ * N : 0, 4, "ple_val") ||
        !alloc((void**) &ple_key_win_, has_ple ? (size_t) MT_ * hc_dim : 0, 4, "ple_key") ||
        !alloc((void**) &inj_, has_hc ? (size_t) MT_ * HC : 0, 4, "inj") ||
        !alloc((void**) &inj2_, has_hc ? (size_t) MT_ * HC : 0, 4, "inj2") ||
        !alloc((void**) &rs_, has_hc ? (size_t) MT_ * HC : 0, 4, "rs") ||
        !alloc((void**) &lo_, has_hc ? (size_t) MT_ * g.hc_lr : 0, 4, "lo") ||
        !alloc((void**) &tok_dev_, (size_t) MT_, 4, "tok") ||
        !alloc((void**) &step_dev_, (size_t) MT_ * sk::kStepCount, 4, "step") ||
        !alloc((void**) &pos_dev_, (size_t) MT_ * (NH + NKV + IQ), 4, "pos") ||
        !alloc((void**) &qkv_L_, n_gdn_ > 0 ? (size_t) n_gdn_ * MT_ * C : 0, 4, "qkv_L") ||
        !alloc((void**) &h_L_, n_gdn_ > 0 ? (size_t) n_gdn_ * MT_ * C : 0, 4, "h_L") ||
        !alloc((void**) &gate_L_, n_gdn_ > 0 ? (size_t) n_gdn_ * MT_ * HV : 0, 4, "gate_L") ||
        !alloc((void**) &beta_L_, n_gdn_ > 0 ? (size_t) n_gdn_ * MT_ * HV : 0, 4, "beta_L") ||
        !alloc((void**) &z_, (size_t) MT_ * zmax, 4, "z") ||
        !alloc((void**) &y_, (size_t) MT_ * zmax, 4, "y") ||
        !alloc((void**) &idx_raw_L_, has_idx ? (size_t) n_qsa_ * MT_ * ID : 0, 4, "idx_raw_L") ||
        !alloc((void**) &qfull_, (size_t) MT_ * NH * 2 * HD, 4, "qfull") ||
        !alloc((void**) &qidx_, has_idx ? (size_t) MT_ * IQ * ID : 0, 4, "qidx") ||
        !alloc((void**) &qcur_, (size_t) MT_ * NH * HD, 4, "qcur") ||
        !alloc((void**) &attn_, (size_t) MT_ * NH * HD, 4, "attn") ||
        !alloc((void**) &attn32_, (size_t) MT_ * NH * HD, 4, "attn32") ||
        !alloc((void**) &kcur_, (size_t) MT_ * NKV * HD, 4, "kcur") ||
        !alloc((void**) &vcur_, (size_t) MT_ * NKV * HD, 4, "vcur") ||
        !alloc((void**) &scores_, has_idx ? (size_t) MT_ * max_blocks_ : 0, 4, "scores") ||
        !alloc((void**) &sel_, has_idx ? (size_t) MT_ * cap_ : 0, 4, "sel") ||
        !alloc((void**) &attn_scratch_, (size_t) MT_ * attn_scratch_floats_, 4, "attn_scratch") ||
        !alloc((void**) &head_logits_, (size_t) MT_ * n_vocab_, 4, "head_logits") ||
        !alloc((void**) &router_logits_, (size_t) MT_ * NE, 4, "router_logits") ||
        !alloc((void**) &ids_dev_, (size_t) MT_ * K, 4, "ids") ||
        !alloc((void**) &w_dev_, (size_t) MT_ * K, 4, "w") ||
        !alloc((void**) &sh_gate_, (size_t) MT_ * NFF, 4, "sh_gate") ||
        !alloc((void**) &sh_up_, (size_t) MT_ * NFF, 4, "sh_up") ||
        !alloc((void**) &sh_g_, (size_t) MT_, 4, "sh_g") ||
        !alloc((void**) &parts_dev_, (size_t) MT_ * K * N, 4, "parts") ||
        (has_ple && cudaMalloc((void**) &ple_scratch_win_, sk::ple_block_scratch_bytes() + hc_dim * 4) != cudaSuccess) ||
        cudaMalloc((void**) &xq_, (size_t) MT_ * (zmax / 32) * 36) != cudaSuccess ||
        cudaMalloc((void**) &xil_, sk::native_q8_1_il_bytes((int) zmax, (int) MT_)) != cudaSuccess ||
        cudaMalloc((void**) &one_dev_, 4) != cudaSuccess) {
        if (err.empty()) err = "CompositionHook: a window buffer failed";
        return false;
    }
    const int32_t one = 1;
    cudaMemcpy(one_dev_, &one, 4, cudaMemcpyHostToDevice);
    // §331f / M15: the device residency mirror.  Allocated ONLY when route_prior_ > 0 OR whole_step_graph_ is ON.
    // With both OFF, VRAM footprint moves by 0 bytes.
    if ((route_prior_ > 0.0f || whole_step_graph_) && !res_.empty()) {
        if (!alloc((void**) &res_dev_, (size_t) g.n_layers * (size_t) g.n_expert, 4, "res_dev")) return false;
        if (!host_pin((void**) &h_res_dev_, res_.size() * sizeof(int32_t), "h_res_dev", err)) return false;
        res_dirty_ = true;
    }
    if (!host_pin((void**) &h_tok_, (size_t) MT_ * 4, "h_tok", err) ||
        !host_pin((void**) &h_step_, (size_t) MT_ * sk::kStepCount * 4, "h_step", err) ||
        !host_pin((void**) &h_pos_, (size_t) MT_ * (NH + NKV + IQ) * 4, "h_pos", err) ||
        !host_pin((void**) &h_x_, (size_t) MT_ * N * 4, "h_x", err) ||
        !host_pin((void**) &h_ids_, (size_t) MT_ * K * 4, "h_ids", err) ||
        !host_pin((void**) &h_w_, (size_t) MT_ * K * 4, "h_w", err) ||
        !host_pin((void**) &h_ymiss_, (size_t) MT_ * K * N * 4, "h_ymiss", err) ||
        (has_ple && !host_pin((void**) &ple_emb_rows_, (size_t) MT_ * N * 4, "ple_emb_rows", err))) return false;
    // v0.4.0 M15 (D3): mapped-pinned doorbell/reply cells ((n_visits_ + 1) * 4 B so index V is the step-done flag)
    // + per-visit pinned ids (n_visits_ * MT_ * K * 4 B).  Allocated ONLY when whole_step_graph_ is ON (0 B off).
    if (whole_step_graph_ && !res_.empty()) {
        const size_t flag_bytes = (size_t) (n_visits_ + 1) * sizeof(uint32_t);
        if (cudaHostAlloc((void**) &h_ws_doorbell_, flag_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_ws_reply_, flag_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d_ws_doorbell_, h_ws_doorbell_, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d_ws_reply_, h_ws_reply_, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &y_miss_dev_, h_ymiss_, 0) != cudaSuccess ||
            !host_pin((void**) &h_ws_ids_, (size_t) n_visits_ * (size_t) MT_ * (size_t) K * sizeof(int32_t), "h_ws_ids", err) ||
            cudaEventCreate(&ev_ws_a_) != cudaSuccess || cudaEventCreate(&ev_ws_b_) != cudaSuccess) {
            err = "CompositionHook: M15 whole-step host/event staging failed";
            return false;
        }
        std::memset(h_ws_doorbell_, 0, flag_bytes);
        std::memset(h_ws_reply_, 0, flag_bytes);
    }
    // §346 M4-4A: the GPU Top-64 scratch + mapped pinned output, ONLY with the lever on.  Device scratch is
    // MT_ x 32 x 64 pairs (256 KiB at MT_=16); the output is MT_ x 64 val/id pairs (8 KiB), written by the
    // stage-2 kernel straight into host-addressable pinned memory.
    if (gpu_topk_) {
        if (!alloc((void**) &topk_scratch_val_, (size_t) MT_ * v2k::kTopkBlocksPerRow * v2k::kTopk, 4,
                   "topk_scratch_val") ||
            !alloc((void**) &topk_scratch_id_, (size_t) MT_ * v2k::kTopkBlocksPerRow * v2k::kTopk, 4,
                   "topk_scratch_id")) return false;
        if (!host_pin((void**) &h_topk_val_, (size_t) MT_ * v2k::kTopk * 4, "h_topk_val", err) ||
            !host_pin((void**) &h_topk_id_, (size_t) MT_ * v2k::kTopk * 4, "h_topk_id", err)) return false;
    }
    if (cudaEventCreate(&ev_pub_) != cudaSuccess ||
        cudaEventCreate(&ev_sh_fork_) != cudaSuccess ||
        cudaEventCreate(&ev_sh_join_) != cudaSuccess) {
        err = "CompositionHook: the window events failed"; return false;
    }
    if (stream_prio_) {
        if (cudaStreamCreateWithPriority(&sh_stream_, cudaStreamNonBlocking, stream_prio_greatest_) != cudaSuccess) {
            err = "CompositionHook: the shared-expert stream failed"; return false;
        }
    } else {
        if (cudaStreamCreateWithFlags(&sh_stream_, cudaStreamNonBlocking) != cudaSuccess) {
            err = "CompositionHook: the shared-expert stream failed"; return false;
        }
    }
    // §336-C2 (3): the residency swap's own stream, plus the two disable-timing events that hand work to it -
    // `ev_res_start_` is taken on the COMPUTE stream after the window's last layer (the copies wait on it, so
    // no H2D can rewrite a slot a kernel is still reading), `ev_res_done_` closes the batch on the COPY stream
    // (the publish polls it).  Non-blocking on purpose: this stream must never join the legacy default stream,
    // which would put the whole device back in the wait.  Inert with RES_ASYNC=0 (no stream, no events).
    if (res_async_) {
        if (stream_prio_) {
            // M13-B: the residency swap is background DMA - it takes the least priority so it can never
            // out-rank a decode window riding `sh_stream_` or the executor's `cap_`.
            if (cudaStreamCreateWithPriority(&res_copy_stream_, cudaStreamNonBlocking, stream_prio_least_) != cudaSuccess) {
                err = "CompositionHook: the residency copy stream failed"; return false;
            }
        } else {
            if (cudaStreamCreateWithFlags(&res_copy_stream_, cudaStreamNonBlocking) != cudaSuccess) {
                err = "CompositionHook: the residency copy stream failed"; return false;
            }
        }
        if (cudaEventCreateWithFlags(&ev_res_start_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_res_done_, cudaEventDisableTiming) != cudaSuccess) {
            err = "CompositionHook: the residency copy events failed"; return false;
        }
    }
    return true;
}

void CompositionHook::free_window() {
    void* ps[] = { (void*) R_, (void*) xn_, (void*) emb_, (void*) mixed_, (void*) head_mixed_, (void*) bo_,
                   (void*) shared_, (void*) ple_win_, (void*) ple_val_win_, (void*) ple_key_win_, (void*) inj_,
                   (void*) inj2_, (void*) rs_, (void*) lo_, (void*) tok_dev_, (void*) step_dev_, (void*) pos_dev_,
                   (void*) qkv_L_, (void*) h_L_, (void*) gate_L_, (void*) beta_L_, (void*) z_, (void*) y_,
                   (void*) idx_raw_L_, (void*) qfull_, (void*) qidx_, (void*) qcur_, (void*) attn_, (void*) attn32_,
                   (void*) kcur_, (void*) vcur_, (void*) scores_, (void*) sel_, (void*) attn_scratch_,
                   (void*) head_logits_, (void*) router_logits_, (void*) ids_dev_, (void*) w_dev_,
                   (void*) sh_gate_, (void*) sh_up_, (void*) sh_g_, (void*) parts_dev_, (void*) ple_scratch_win_,
                   (void*) xq_, (void*) xil_, (void*) one_dev_, (void*) res_dev_,
                   (void*) topk_scratch_val_, (void*) topk_scratch_id_ };
    for (void* p : ps) if (p) cudaFree(p);
    R_ = xn_ = emb_ = mixed_ = head_mixed_ = bo_ = shared_ = ple_win_ = ple_val_win_ = ple_key_win_ = nullptr;
    inj_ = inj2_ = rs_ = lo_ = nullptr;
    tok_dev_ = step_dev_ = pos_dev_ = nullptr;
    qkv_L_ = h_L_ = gate_L_ = beta_L_ = z_ = y_ = idx_raw_L_ = nullptr;
    qfull_ = qidx_ = qcur_ = attn_ = attn32_ = kcur_ = vcur_ = nullptr;
    scores_ = attn_scratch_ = head_logits_ = router_logits_ = w_dev_ = nullptr;
    sel_ = ids_dev_ = nullptr;
    sh_gate_ = sh_up_ = sh_g_ = parts_dev_ = nullptr;
    ple_scratch_win_ = nullptr;
    xq_ = xil_ = nullptr; one_dev_ = nullptr;
    topk_scratch_val_ = nullptr;
    topk_scratch_id_ = nullptr;
    void* hs[] = { (void*) h_tok_, (void*) h_step_, (void*) h_pos_, (void*) h_x_, (void*) h_ids_, (void*) h_w_,
                   (void*) h_ymiss_, (void*) h_res_dev_, (void*) ple_emb_rows_,
                   (void*) h_topk_val_, (void*) h_topk_id_,
                   (void*) h_ws_doorbell_, (void*) h_ws_reply_, (void*) h_ws_ids_ };
    for (void* p : hs) if (p) cudaFreeHost(p);
    h_tok_ = h_step_ = h_pos_ = h_ids_ = nullptr;
    h_x_ = h_w_ = h_ymiss_ = nullptr;
    ple_emb_rows_ = nullptr;
    h_topk_val_ = nullptr;
    h_topk_id_ = nullptr;
    h_ws_doorbell_ = h_ws_reply_ = nullptr;
    d_ws_doorbell_ = d_ws_reply_ = nullptr;
    h_ws_ids_ = nullptr;
    y_miss_dev_ = nullptr;
    h_res_dev_ = nullptr; res_dev_ = nullptr;
    if (slot_off_dev_) { cudaFree(slot_off_dev_); slot_off_dev_ = nullptr; }
    if (ev_ws_a_) { cudaEventDestroy(ev_ws_a_); ev_ws_a_ = nullptr; }
    if (ev_ws_b_) { cudaEventDestroy(ev_ws_b_); ev_ws_b_ = nullptr; }
    if (ev_pub_) { cudaEventDestroy(ev_pub_); ev_pub_ = nullptr; }
    if (plan_dev_) cudaFree(plan_dev_);
    if (hit_out_) cudaFree(hit_out_);
    if (hit_scratch_) cudaFree(hit_scratch_);
    if (nat_xq_win_) cudaFree(nat_xq_win_);
    if (nat_xr_win_) cudaFree(nat_xr_win_);
    plan_dev_ = nullptr;
    hit_scratch_ = nullptr;
    nat_xq_win_ = nullptr;
    hit_out_ = nullptr;
    nat_xr_win_ = nullptr;
    if (ev_hit_a_) { cudaEventDestroy(ev_hit_a_); ev_hit_a_ = nullptr; }
    if (ev_hit_b_) { cudaEventDestroy(ev_hit_b_); ev_hit_b_ = nullptr; }
    res_.clear(); h_plan_.clear(); h_ptr_ = nullptr; sink_ = strata::core::GpuPlanSink{};
    res_dirty_ = false; route_prior_ = 0.0f;
    if (ev_sh_fork_) { cudaEventDestroy(ev_sh_fork_); ev_sh_fork_ = nullptr; }
    if (ev_sh_join_) { cudaEventDestroy(ev_sh_join_); ev_sh_join_ = nullptr; }
    if (sh_stream_) { cudaStreamDestroy(sh_stream_); sh_stream_ = nullptr; }
    MT_ = 0;
}

// §331f: keep the device mirror of res_ current for route_prior_top10.  One memcpy of the whole table (48 x 512
// int32 = 96 KiB) through pinned staging, queued on the window's OWN stream: the residency publish queued its
// slot copies on that same stream at the end of the previous window, so the driver orders the mirror after them
// without a host sync and without a wait node anywhere.  Lazy by design - the upload runs at the first router of
// a window that changed residency, so a window that changed nothing pays nothing, and an arm with the prior off
// never calls this at all.
bool CompositionHook::sync_res_dev(cudaStream_t s, std::string& err) {
    if (res_dev_ == nullptr || res_.empty()) return true;
    if (h_res_dev_ == nullptr) { err = "composition: the residency mirror has no pinned staging"; return false; }
    std::memcpy(h_res_dev_, res_.data(), res_.size() * sizeof(int32_t));
    if (cudaMemcpyAsync(res_dev_, h_res_dev_, res_.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s) !=
        cudaSuccess) {
        err = "composition: the residency mirror upload failed";
        return false;
    }
    res_dirty_ = false;
    return true;
}

void CompositionHook::close() {
    // §336-C2 (3): a batch still moving bytes lands before anything here is torn down - the events it is
    // tracked by are destroyed at the bottom of this function, and the residency table it publishes into is
    // the one the tier's own close reads.
    // §367: only the OWNER drains.  A borrowing hook has no batch of its own (it never fires a swap), and
    // draining the owner's service through the borrower would publish the owner's pending pairs into the
    // borrower's private res_ - exactly the stale-map failure single-owner residency exists to prevent.
    if (open_ && res_owner_ && res_svc_.async_pending()) {
        std::string derr;
        if (!res_svc_.drain_async(model_->experts(), res_, derr))
            std::fprintf(stderr, "hydragen v2 composition: %s\n", derr.c_str());
        res_dirty_ = true;
    }
    if (tele_.on && tele_.windows > 0) {
        // The last window's GPU span has no following begin_window to close it; the stream is idle by here.
        if (win_pair_ && hg_query_take(cudaEventSynchronize(ev_win_b_)) == cudaSuccess) {
            float ms = 0.f;
            if (hg_query_take(cudaEventElapsedTime(&ms, ev_win_a_, ev_win_b_)) == cudaSuccess) {
                tele_.ms_gpu += ms;
                if (tele_prev_T_ >= 0 && tele_prev_T_ < kTeleMaxT) tele_.hist_gpu[tele_prev_T_] += ms;
            }
        }
        win_pair_ = false;
        tele_dump(tele_.windows);
    }
    if (ev_win_a_) { cudaEventDestroy(ev_win_a_); ev_win_a_ = nullptr; }
    if (ev_win_b_) { cudaEventDestroy(ev_win_b_); ev_win_b_ = nullptr; }
    win_pair_ = false;
    // §337 (2): the captured graphs name per-stream pointers, so they go before the streams they reference.
    destroy_graphs();
    // §344 M4-3A: same law for the spec-window graphs - their edit tables name this hook's window buffers and
    // the streams' state slices, so they go before both.
    destroy_spec_graphs();
    destroy_ws_graphs();
    basin_graph_host_ = false;   // §385: the graphs are gone, so the next open starts HOST=false and re-upgrades
    bulk_free_buffers();
    tier_released_ = false;
    tier_target_bytes_ = 0;
    // §351 (351 M5-A2): a borrower never frees what it did not bind.  The owner's streams outlive this hook's
    // close(); the serve loop unbinds them on the owner.  With owns_streams_ true (the shipped path) this is
    // the shipped teardown verbatim.
    if (owns_streams_) {
        for (auto& e : streams_) free_stream(e.second);
        streams_.clear();
    }
    table_stage_.close();
    table_stream_ = nullptr;
    // §342 M4-A: the tap capture buffer belongs to enable_taps, not to open() - with the taps never asked for
    // these are already null and this costs nothing.  The per-stream rollback buffers went with free_stream.
    if (tap_dev_) cudaFree(tap_dev_);
    if (tap_scratch_) cudaFree(tap_scratch_);
    if (tap_ref_dev_) cudaFree(tap_ref_dev_);
    tap_dev_ = nullptr; tap_scratch_ = nullptr; tap_ref_dev_ = nullptr; tap_bytes_ = 0;
    if (z_spec_) cudaFree(z_spec_);
    z_spec_ = nullptr; z_spec_bytes_ = 0;
    // §344 M4-3A: the hook-level normalized-row snapshot went with the graphs that name it, like z_spec_.
    if (ple_norm_snap_) cudaFree(ple_norm_snap_);
    ple_norm_snap_ = nullptr; ple_norm_snap_bytes_ = 0;
    taps_on_ = false; tap_ref_mode_ = 0;
    tap_layers_.clear(); tap_slot_.clear(); tap_slot_phys_.clear();
    gdn_norm_w_.clear(); qsa_knorm_w_.clear();
    win_spec_ = false; win_spec_streams_.clear();
    free_lora_scratch();
    lora_ = nullptr;
    free_loop_scratch();
    loop_adapter_ = nullptr;
    win_all_bypass_ = false;
    free_window();
    // §336-C2 (3): the residency copy stream and its two events belong to open(), and any batch they were
    // tracking was drained at the top of this function.
    if (ev_res_start_) { cudaEventDestroy(ev_res_start_); ev_res_start_ = nullptr; }
    if (ev_res_done_) { cudaEventDestroy(ev_res_done_); ev_res_done_ = nullptr; }
    if (res_copy_stream_) { cudaStreamDestroy(res_copy_stream_); res_copy_stream_ = nullptr; }
    // §336-C1 (3): the mode-2 PCIe staging belongs to open(), not to a window - it outlives every bulk pass and
    // every tier release, and it exists only when pcie_frac > 0 && pcie_staged_.
    if (pcie_staging_) cudaFree(pcie_staging_);
    pcie_staging_ = nullptr; pcie_staging_cap_ = 0;
    pcie_auto_active_ = false;
    ext_pcie_busy_ = false;
    res_win_hit0_ = 0;
    res_win_look0_ = 0;
    active_c_ = 1;
    pcie_frac_max_ = 0.0;
    pcie_cur_frac_ = 0.0;
    pcie_pool_share_ewma_ = 0.45;
    pcie_win_t0_ = 0.0;
    pcie_win_pool0_ = 0.0;
    pcie_win_eligible_ = false;
    pcie_dyn_cap_ = 0.0;
    pcie_ms_on_ewma_ = 0.0;
    pcie_ms_off_ewma_ = 0.0;
    pcie_on_samples_ = 0;
    pcie_off_samples_ = 0;
    pcie_elig_count_ = 0;
    pcie_win_was_probe_off_ = false;
    pcie_win_rows_ = 1;
    pcie_win_spec_solo_ = false;
    row_pcie_win_.clear();
    // §366 (350 M5-A): a borrower never frees what it did not build.  The pointers still go null, so a second
    // close() of the same hook stays as inert as it always was, and the owner's pool / RoPE tables / PLE shard
    // outlive every borrower's teardown.
    if (owns_rope_) {
        if (rope_cos_) cudaFree(rope_cos_);
        if (rope_sin_) cudaFree(rope_sin_);
    }
    rope_cos_ = nullptr; rope_sin_ = nullptr;
    if (owns_ple_ && ple_table_.is_open()) ple_table_.close();
    if (owns_pool_) delete pool_;
    pool_ = nullptr;
    disp_ = sc::ExpertDispatch{};
    default_sched_.reset();
    sched_ = nullptr;
    n_visits_ = n_phys_layers_ = 0;
    visit_phys_.clear();
    visit_repeat_.clear();
    visit_is_qsa_.clear();
    visit_qsa_ord_.clear();
    visit_gdn_ord_.clear();
    qsa_visit_phys_.clear();
    gdn_visit_phys_.clear();
    phys_visit_count_.clear();
    open_ = false;
}

void CompositionHook::free_lora_scratch() {
    if (h_row_lora_) { cudaFreeHost(h_row_lora_); h_row_lora_ = nullptr; }
    if (win_lora_ids_dev_) { cudaFree(win_lora_ids_dev_); win_lora_ids_dev_ = nullptr; }
    if (lora_tmp_dev_) { cudaFree(lora_tmp_dev_); lora_tmp_dev_ = nullptr; }
    if (lora_sh_tmp_dev_) { cudaFree(lora_sh_tmp_dev_); lora_sh_tmp_dev_ = nullptr; }
    if (lora_moe_tmp_dev_) { cudaFree(lora_moe_tmp_dev_); lora_moe_tmp_dev_ = nullptr; }
    if (moe_lora_out_dev_) { cudaFree(moe_lora_out_dev_); moe_lora_out_dev_ = nullptr; }
    lora_scratch_bytes_ = 0;
}

bool CompositionHook::set_lora_adapter(const ILoraAdapter* adapter, std::string& err) {
    const bool was_active = (lora_ != nullptr && lora_->active());
    const bool now_active = (adapter != nullptr && adapter->active());
    if (was_active != now_active || (now_active && adapter != lora_)) {
        destroy_graphs();
        destroy_spec_graphs();
        destroy_ws_graphs();
    }
    free_lora_scratch();
    lora_ = adapter;
    if (!now_active || !open_) return true;
    const sc::ModelGeometry& g = model_->geometry();
    const int64_t rmax = std::max<int64_t>(1, adapter->max_rank());
    const int64_t id_elems = std::max<int64_t>(1, n_visits_) * (int64_t) MT_;
    const size_t id_bytes = (size_t) id_elems * sizeof(int32_t);
    const size_t tmp_bytes = 3 * (size_t) MT_ * (size_t) rmax * sizeof(float);
    const size_t moe_tmp_bytes = (size_t) MT_ * (size_t) std::max<int64_t>(1, topk_) * (size_t) rmax * sizeof(float);
    const size_t moe_out_bytes = (size_t) MT_ * (size_t) g.n_embd * sizeof(float);
    if (cudaHostAlloc((void**) &h_row_lora_, id_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc((void**) &win_lora_ids_dev_, id_bytes) != cudaSuccess ||
        cudaMalloc((void**) &lora_tmp_dev_, tmp_bytes) != cudaSuccess ||
        cudaMalloc((void**) &lora_sh_tmp_dev_, tmp_bytes) != cudaSuccess ||
        cudaMalloc((void**) &lora_moe_tmp_dev_, moe_tmp_bytes) != cudaSuccess ||
        cudaMalloc((void**) &moe_lora_out_dev_, moe_out_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        free_lora_scratch();
        lora_ = nullptr;
        err = "CompositionHook::set_lora_adapter: failed to allocate per-hook LoRA scratch";
        return false;
    }
    std::memset(h_row_lora_, 0, id_bytes);
    cudaMemset(win_lora_ids_dev_, 0, id_bytes);
    lora_scratch_bytes_ = (int64_t) (id_bytes + tmp_bytes + tmp_bytes + moe_tmp_bytes + moe_out_bytes);
    return true;
}

bool CompositionHook::set_stream_lora(int64_t stream_id, int32_t lora_id) {
    auto it = sm().find(stream_id);
    if (it == sm().end()) return false;
    it->second.lora_id = lora_id;
    return true;
}

int32_t CompositionHook::stream_lora(int64_t stream_id) const {
    auto it = sm().find(stream_id);
    if (it == sm().end()) return 0;
    return it->second.lora_id;
}

void CompositionHook::free_loop_scratch() {
    if (loop_R_anchor_) { cudaFree(loop_R_anchor_); loop_R_anchor_ = nullptr; }
    if (loop_R_m0_) { cudaFree(loop_R_m0_); loop_R_m0_ = nullptr; }
    if (loop_R_mprev_) { cudaFree(loop_R_mprev_); loop_R_mprev_ = nullptr; }
    if (loop_dn_) { cudaFree(loop_dn_); loop_dn_ = nullptr; }
    if (loop_tmp_) { cudaFree(loop_tmp_); loop_tmp_ = nullptr; }
    if (loop_flag_dev_) { cudaFree(loop_flag_dev_); loop_flag_dev_ = nullptr; }
    if (h_loop_flag_) { cudaFreeHost(h_loop_flag_); h_loop_flag_ = nullptr; }
    loop_scratch_bytes_ = 0;
}

bool CompositionHook::loop_skip_visit(int layer) const {
    return loop_adapter_ != nullptr && loop_adapter_->active() && win_all_bypass_ &&
           layer >= 0 && layer < (int) visit_repeat_.size() && visit_repeat_[(size_t) layer] >= 1;
}

bool CompositionHook::set_loop_adapter(const StrataLoopAdapter* adapter, std::string& err) {
    const bool was_active = (loop_adapter_ != nullptr && loop_adapter_->active());
    const bool now_active = (adapter != nullptr && adapter->active());
    if (was_active != now_active || (now_active && adapter != loop_adapter_)) {
        destroy_graphs();
        destroy_spec_graphs();
        destroy_ws_graphs();
        if (pf_) bulk_close();
    }
    free_loop_scratch();
    loop_adapter_ = nullptr;
    win_all_bypass_ = false;
    if (!now_active) return true;
    if (!open_) {
        err = "CompositionHook::set_loop_adapter: hook is not open";
        return false;
    }
    const sc::ModelGeometry& g = model_->geometry();
    if (!g.has_hyper_connections()) {
        err = "CompositionHook::set_loop_adapter: model has no hyper-connections";
        return false;
    }
    if (adapter->hc_dim() != g.hc_dim()) {
        err = "CompositionHook::set_loop_adapter: adapter hc_dim mismatch";
        return false;
    }
    if (adapter->n_embd() != g.n_embd) {
        err = "CompositionHook::set_loop_adapter: adapter n_embd mismatch";
        return false;
    }
    const int64_t hc_dim = g.hc_dim();
    const int64_t r_max = std::max<int64_t>(1, std::max(adapter->meta().r_mix, adapter->meta().r_lora));
    const size_t r_bytes = (size_t) MT_ * (size_t) hc_dim * sizeof(float);
    const size_t tmp_bytes = (size_t) MT_ * (size_t) r_max * sizeof(float);
    const size_t flag_bytes = (size_t) MT_ * sizeof(float);
    if (cudaMalloc((void**) &loop_R_anchor_, r_bytes) != cudaSuccess ||
        cudaMalloc((void**) &loop_R_m0_, r_bytes) != cudaSuccess ||
        cudaMalloc((void**) &loop_R_mprev_, r_bytes) != cudaSuccess ||
        cudaMalloc((void**) &loop_dn_, r_bytes) != cudaSuccess ||
        cudaMalloc((void**) &loop_tmp_, tmp_bytes) != cudaSuccess ||
        cudaMalloc((void**) &loop_flag_dev_, flag_bytes) != cudaSuccess ||
        cudaHostAlloc((void**) &h_loop_flag_, flag_bytes, cudaHostAllocDefault) != cudaSuccess) {
        (void) cudaGetLastError();
        free_loop_scratch();
        loop_adapter_ = nullptr;
        err = "CompositionHook::set_loop_adapter: failed to allocate per-hook loop scratch";
        return false;
    }
    std::memset(h_loop_flag_, 0, flag_bytes);
    cudaMemset(loop_flag_dev_, 0, flag_bytes);
    loop_scratch_bytes_ = (int64_t) (4 * r_bytes + tmp_bytes + flag_bytes + flag_bytes);
    loop_adapter_ = adapter;
    return true;
}

bool CompositionHook::bind_stream(int64_t stream_id, std::vector<PageId> pages, std::string& err) {
    if (!open_) { err = "CompositionHook::bind_stream: not open"; return false; }
    if (sm().count(stream_id)) { err = "CompositionHook::bind_stream: already bound"; return false; }
    const sc::ModelGeometry& g = model_->geometry();
    StreamCtx c{};
    c.id = stream_id;
    c.mrope_delta = 0;   // v0.3.5 V1.2: a fresh stream is a pure-text stream until a vision pass says otherwise
    c.handle = states_->acquire(stream_id);
    if (c.handle.stream_id < 0) { err = "CompositionHook: the state pool refused a handle"; return false; }

    // The GDN running state: the StreamStatePool block is the durable copy.  Mode A (fp32) runs the kernels
    // directly on it; Mode B (bf16, §308 default) keeps the durable block bf16 and runs the kernels on an fp32
    // scratch slice, swapped around each GDN layer - the toggle changes the STORED precision, not the math.
    const StreamStateBytes& sb = states_->bytes();
    const GdnScratchAlloc gdn_mode =
        V2GdnScratch::alloc_mode(cfg_.gdn_bf16, n_gdn_, sb.state_floats_per_layer, strata::core::vmm_available());
    if (gdn_mode != GdnScratchAlloc::kNone) {
        const size_t gdn_bytes = V2GdnScratch::scratch_bytes(sb.state_floats_per_layer, n_gdn_);
        if (gdn_mode == GdnScratchAlloc::kVmm) {
            c.gdn_state_vmm = std::make_unique<strata::core::VmmRange>();
            if (!c.gdn_state_vmm->reserve(gdn_bytes) ||
                !c.gdn_state_vmm->map_range(0, c.gdn_state_vmm->chunks(),
                                            []() -> strata::core::VmmChunk { return 0; })) {
                c.gdn_state_vmm->release();
                c.gdn_state_vmm.reset();
                c.gdn_state_f32 = nullptr;
                err = "CompositionHook: the GDN fp32 scratch failed";
                free_stream(c);
                return false;
            }
            c.gdn_state_f32 = (float*) c.gdn_state_vmm->base();
        } else if (cudaMalloc((void**) &c.gdn_state_f32, gdn_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "CompositionHook: the GDN fp32 scratch failed";
            free_stream(c);
            return false;
        }
        cudaMemset(c.gdn_state_f32, 0, gdn_bytes);
        c.gdn_state_bf16 = (uint16_t*) c.handle.gdn_state;
    } else {
        c.gdn_state_f32 = (float*) c.handle.gdn_state;   // the durable block IS fp32 (or null when n_gdn_ == 0)
        c.gdn_state_bf16 = nullptr;
    }

    // Per-QSA-layer states on the paged arenas.  The kernels address at GRANULE granularity (s.page_size = 4
    // cells, kv_q8.cu: `page = table[cell / page_size]; row = (page*kv_heads + h)*page_size + off`), and one
    // pool page (64 cells) is exactly 16 consecutive granule pages inside its slot.  So the kernel-visible
    // table entry for granule j is `slot_local * 16 + (j % 16)`, and the arena's per-slot byte layout
    // ([slot][granule][head][cell]) matches the kernel's row arithmetic exactly: 16 granules x kv_heads x 4 x
    // head_dim = comp_stride[kCompK].  A second, slot-granular table feeds the indexer gather/scatter.
    const int64_t page_tokens = kv_->geometry().page_tokens > 0 ? kv_->geometry().page_tokens : 64;
    const int64_t granules = cfg_.max_cells / sh_.page_size;          // 4-cell entries, the kernel's table
    c.slot_slots = cfg_.max_cells / page_tokens + 2;                  // pool pages (default 64 cells)
    c.tables_granules = granules;
    const size_t total_table_elems = (size_t) n_qsa_ * (size_t) (granules + c.slot_slots);
    if (total_table_elems > 0 &&
        cudaMalloc((void**) &c.tables_dev, total_table_elems * sizeof(int32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "CompositionHook: contiguous page-table allocation failed";
        free_stream(c);
        return false;
    }
    const int64_t pooled_rows = sh_.idx_block > 0 ? (cfg_.max_cells / sh_.idx_block + 2) : 0;
    // v0.4.0 M14 (§590): the hook's KV posture and the pool's page geometry must answer the SAME format, or the four
    // arena planes this loop hands the kernels are not the planes the kernels would read.  hydragen serve resolves
    // the format once (--kv / HG_KV_FORMAT), asks the adapter for that page, and opens PagedKvPool from the geometry
    // the adapter answered; a hook configured for a posture the pool was not carved for is a wiring error, so it is
    // refused here instead of being answered with the int8 planes under a quantized flag.
    if (kv_->geometry().kv_format != cfg_.kv_format) {
        err = "CompositionHook::bind_stream: the hook asks for " + std::string(kv_format_name(cfg_.kv_format)) +
              " KV pages, the paged pool was opened as " + std::string(kv_format_name(kv_->geometry().kv_format));
        free_stream(c);
        return false;
    }
    for (int64_t qi = 0; qi < n_qsa_; ++qi) {
        sc::QsaState st{};
        // THE QUANTIZATION FLAGS THE SHIPPED WINDOW PATH ALREADY READS (§590).  kInt8 - every pre-M14 receipt and
        // every arm that does not pass --kv - sets the one flag it always set, and nothing else: byte-identical.
        // The two split postures reuse the flag PAIRS the shipped code already branches on (kv_int8+kv_hybrid for
        // K8V4, kv_int8+kv_q4 for K4V4, plus the Walsh-Hadamard rotation the 4-bit quantizer requires) because those
        // are the flags graph_shape (:1911-1917) hashes per bound stream and the flags basin_pools (:2825) tests.  A
        // posture that left them where kInt8 left them would replay a captured graph whose branches are the wrong
        // ones; no new flag, no new graph_shape term, no new cache key exists here.
        st.kv_int8 = true;
        if (cfg_.kv_format == KvFormat::kK8V4) st.kv_hybrid = true;
        else if (cfg_.kv_format == KvFormat::kQ4) { st.kv_q4 = true; st.kv_rot = true; }
        st.k_q = (int8_t*) kv_->arena_base((int) qi, kCompK);
        st.v_q = (int8_t*) kv_->arena_base((int) qi, kCompV);
        st.k_scale = (uint16_t*) kv_->arena_base((int) qi, kCompKS);
        st.v_scale = (uint16_t*) kv_->arena_base((int) qi, kCompVS);
        if (!st.k_q || !st.v_q || !st.k_scale || !st.v_scale) {
            err = "CompositionHook: the paged arena has no base for QSA ordinal " + std::to_string(qi);
            free_stream(c); return false;
        }
        st.page_table = c.tables_dev + qi * granules;
        int32_t* slot_tab = c.tables_dev + n_qsa_ * granules + qi * c.slot_slots;
        const bool has_idx = kv_->geometry().comp_active(kCompIdx) && sh_.idx_dim > 0 && sh_.idx_block > 0;
        if ((has_idx && (cudaMalloc((void**) &st.idx_tail, (size_t) (sh_.idx_block - 1) * sh_.idx_dim * 4) != cudaSuccess ||
                         cudaMalloc((void**) &st.idx_dead, (size_t) sh_.idx_dim * 4) != cudaSuccess ||
                         cudaMalloc((void**) &st.idx_pooled, (size_t) pooled_rows * sh_.idx_dim * 2) != cudaSuccess ||
                         cudaMalloc((void**) &st.idx_block_pos, 4) != cudaSuccess)) ||
            cudaMalloc((void**) &st.step, (size_t) sk::kStepCount * 4) != cudaSuccess ||
            cudaMalloc((void**) &st.attention_status, 4) != cudaSuccess ||
            cudaMalloc((void**) &st.pos_dev, (size_t) g.n_head * 4) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "CompositionHook: per-state staging failed"; free_stream(c); return false;
        }
        if (has_idx) {
            cudaMemset(st.idx_tail, 0, (size_t) (sh_.idx_block - 1) * sh_.idx_dim * 4);
            cudaMemset(st.idx_dead, 0, (size_t) sh_.idx_dim * 4);
            cudaMemset(st.idx_pooled, 0, (size_t) pooled_rows * sh_.idx_dim * 2);
            // §334-B3 defect 3: idx_block_pos is the indexer's cursor - how many pooled rows this stream has written.
            // Zero it on bind.
            cudaMemset(st.idx_block_pos, 0, 4);
        }
        st.n_pages = granules;
        st.max_cells = cfg_.max_cells;
        st.idx_pooled_rows = pooled_rows;
        st.kv_mode = 0;
        st.cos_tab = rope_cos_;
        st.sin_tab = rope_sin_;
        st.owns_rope = false;
        st.map = {};
        st.host = {};
        c.qsa.push_back(st);
        c.slot_tab.push_back(slot_tab);
        c.qsa_layers.push_back(qsa_visit_phys_[(size_t) qi]);
    }

    // PLE: the durable history lives in the state handle; the staging is per stream at fixed addresses.
    // The run's emb_dev/scratch point at the WINDOW buffers (rebound per row in begin_window).
    if (ple_open()) {
        c.ple.table = ple_table();
        const sc::WeightTable& wt = model_->weights();
        const sc::WeightRef* wk = wt.find("blk.1.ple_key.weight");
        const sc::WeightRef* wv = wt.find("blk.1.ple_value.weight");
        const sc::WeightRef* wnk = wt.find("blk.1.ple_norm_key.weight");
        const sc::WeightRef* wnq = wt.find("blk.1.ple_norm_query.weight");
        const sc::WeightRef* wnc = wt.find("blk.1.ple_norm_conv.weight");
        const sc::WeightRef* wc = wt.find("blk.1.ple_conv1d.weight");
        if (!wk || !wv || !wnk || !wnq || !wnc || !wc) {
            err = "CompositionHook: the pack has no blk.1.ple_* tensors but a PLE table was opened";
            free_stream(c); return false;
        }
        if (!wk->quantized()) c.ple.w.key_bf16 = (const uint16_t*) wk->data;
        else {
            c.ple.w.key_codes = (const uint8_t*) wk->data;
            c.ple.w.key_scales = (const float*) ((const uint8_t*) wk->data + wk->codes_bytes);
            if (wk->native_data) {
                c.ple.w.key_native_data = wk->native_data;
                c.ple.w.key_native_type = wk->native_type;
                c.ple.w.key_native_q8_1 = wk->native_q8_1;
            }
        }
        c.ple.w.value_bf16 = (const uint16_t*) wv->data;
        c.ple.w.norm_key = (const float*) wnk->data;
        c.ple.w.norm_query = (const float*) wnq->data;
        c.ple.w.norm_conv = (const float*) wnc->data;
        c.ple.w.conv1d_f16 = (const uint16_t*) wc->data;
        c.ple.hist = (float*) c.handle.ple_hist;
        if (!host_pin((void**) &c.ple_token_host, 4, "ple_token", err) ||
            !host_pin((void**) &c.ple_prev_host, 8, "ple_prev", err) ||
            !host_pin((void**) &c.ple_emb_host, (size_t) g.n_embd * 4, "ple_emb", err)) {
            free_stream(c); return false;
        }
        cudaMemset(c.ple.hist, 0, (size_t) sk::NG_HIST * (size_t) g.hc_dim() * 4);
        c.ple.token = c.ple_token_host;
        c.ple.prev = c.ple_prev_host;
        c.ple.emb_host = c.ple_emb_host;
        c.ple.consts = ple_consts_;
    }

    if (cudaMalloc((void**) &c.logits, (size_t) g.n_vocab * 4) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "CompositionHook: the logits buffer failed"; free_stream(c); return false;
    }
    auto [it, ok] = sm().emplace(stream_id, std::move(c));
    if (!ok) { free_stream(it->second); err = "CompositionHook::bind_stream: emplace failed"; return false; }
    if (!update_pages(stream_id, pages, err)) { free_stream(it->second); sm().erase(it); return false; }
    return true;
}

void CompositionHook::free_stream(StreamCtx& c) {
    // M10-A: drain any in-flight async page-table H2D before releasing c.tables_dev.
    if (c.tables_dev) {
        std::string ignore_err;
        (void) table_stage_.wait_idle(ignore_err);
        cudaFree(c.tables_dev);
        c.tables_dev = nullptr;
    }
    c.tables_granules = 0;
    for (auto& st : c.qsa) {
        st.page_table = nullptr;   // sub-slice of c.tables_dev (freed above)
        if (st.idx_tail) cudaFree(st.idx_tail);
        if (st.idx_dead) cudaFree(st.idx_dead);
        if (st.idx_pooled) cudaFree(st.idx_pooled);
        if (st.idx_block_pos) cudaFree(st.idx_block_pos);
        if (st.step) cudaFree(st.step);
        if (st.attention_status) cudaFree(st.attention_status);
        if (st.pos_dev) cudaFree(st.pos_dev);
    }
    c.qsa.clear();
    c.slot_tab.clear();   // sub-slices of c.tables_dev (freed above)
    if (c.gdn_state_vmm) {
        c.gdn_state_vmm->release();
        c.gdn_state_vmm.reset();
        c.gdn_state_f32 = nullptr;
    } else if (c.gdn_state_f32 && cfg_.gdn_bf16) {
        cudaFree(c.gdn_state_f32);   // fp32 mode: owned by the state pool
    }
    c.gdn_state_f32 = nullptr;
    if (c.ple_token_host) cudaFreeHost(c.ple_token_host);
    if (c.ple_prev_host) cudaFreeHost(c.ple_prev_host);
    if (c.ple_emb_host) cudaFreeHost(c.ple_emb_host);
    if (c.logits) cudaFree(c.logits);
    free_spec_snap(c);   // §342 M4-A: null unless this stream ever rode a speculative window
    if (c.handle.stream_id >= 0 && states_) states_->release(c.handle);
    c.handle = StreamStatePool::Handle{};
    c.mrope_delta = 0;   // v0.3.5 V1.2: the per-stream rotary shift dies with the stream
}

void CompositionHook::unbind_stream(int64_t stream_id) {
    auto it = sm().find(stream_id);
    if (it == sm().end()) return;
    // §337 (2), Option A: free_stream below cudaFrees the per-stream staging a captured graph names (page_table,
    // the four indexer buffers, the fp32 GDN scratch, the pinned PLE staging).  The graphs are NOT destroyed -
    // they are keyed by T and reused for the hook's lifetime - so what matters is that no replay may run against
    // the pointers that are about to go away.  Clearing every signature forces the next window to patch its own
    // pointers in before it launches.
    invalidate_graph_sigs();
    free_stream(it->second);
    sm().erase(it);
}

// v0.3.5 V1.2 (concurrent-safe per-stream M-RoPE): the stream's rotary shift lives in the StreamCtx (composition
// .hpp, StreamCtx::mrope_delta).  A stream whose prompt carried interleaved M-RoPE images rotates at
// `cell + mrope_delta` while every cell index stays as it was, so the delta is consulted wherever a window stages
// h_pos_/pos_dev_ or hands the indexer a row-position vector, and per-stream by construction: nothing here is
// hook-wide state, two streams in the same window read their own.  The value is set only between a stream's passes
// (never mid-window), so a captured graph never races it.  Reading an unbound stream reads 0; setting an unbound
// stream is a no-op the caller may ignore (the binding is what owns the state).
void CompositionHook::set_stream_mrope_delta(int64_t stream_id, int64_t delta) {
    auto it = sm().find(stream_id);
    if (it == sm().end()) return;
    it->second.mrope_delta = delta;
}

int64_t CompositionHook::stream_mrope_delta(int64_t stream_id) const {
    const auto& m = *streams_p_;   // sm() is the mutable accessor; the const path reads the map directly
    auto it = m.find(stream_id);
    return it == m.end() ? 0 : it->second.mrope_delta;
}

// ---- §337 (2), Option A: the per-layer decode graph, captured once per (T, layer) and repatched ----------
// One graph per (T, layer), T in 1..4, built ONCE for the hook's lifetime.  A capture is the block front through
// the three publish copies; the publish event and the shared expert stay eager.  Nothing inside a capture reads a
// host scalar that changes per window: positions, block counts and the step vector all reach the kernels through
// the window's device buffers, uploaded by begin_window ahead of the launch.
//
// What DOES move between windows is the row identity: row t's per-stream state slices are kernel arguments, so a
// capture bakes the pointers of the streams that happened to be in the window when it was taken.  Rather than
// recapture on every row change (an instantiate inside a window span), the capture records an EDIT TABLE: for each
// kernel node, which of its parameter bytes hold one of the ten per-stream pointers.  A replay compares the
// window's signature against the signature these parameters name; equal means ZERO patching, and a move costs a
// handful of memcpys plus one driver call per edited node.  The table is built by matching the captured pointer
// VALUE inside each node's parameter storage (parameter sizes from cuFuncGetParamInfo), so no kernel signature is
// duplicated here and no launch site carries a patch hook.
#if defined(__linux__) || defined(_WIN32)
#if defined(__linux__)
#include <dlfcn.h>
#include <cuda.h>   // the driver types only: the entry points below are resolved by dlopen, never linked
namespace {
typedef CUresult (*cg_get_params_fn)(CUgraphNode, CUDA_KERNEL_NODE_PARAMS*);
typedef CUresult (*cg_set_exec_params_fn)(CUgraphExec, CUgraphNode, const CUDA_KERNEL_NODE_PARAMS*);
typedef CUresult (*cg_param_info_fn)(CUfunction, size_t, size_t*, size_t*);
struct CgDriver {
    void* h = nullptr;
    cg_get_params_fn get = nullptr;
    cg_set_exec_params_fn set = nullptr;
    cg_param_info_fn info = nullptr;
    CgDriver() {
        h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        if (!h) return;
        // The _v2 names, not the plain ones: cuda.h maps cuGraphKernelNodeGetParams to ..._v2 and
        // CUDA_KERNEL_NODE_PARAMS is the v2 struct with the kern/ctx tail.  The plain symbols are the v1 ABI -
        // resolving those with a v2 struct would walk off the end of it.
        get = (cg_get_params_fn) dlsym(h, "cuGraphKernelNodeGetParams_v2");
        set = (cg_set_exec_params_fn) dlsym(h, "cuGraphExecKernelNodeSetParams_v2");
        info = (cg_param_info_fn) dlsym(h, "cuFuncGetParamInfo");
    }
    bool ok() const { return get && set && info; }
};
#elif defined(_WIN32)
// M6-Win2 (§443): the same three driver entry points on Windows, resolved from nvcuda.dll - the same
// never-linked law as the Linux branch.  WIN32_LEAN_AND_MEAN + NOMINMAX keep windows.h's min/max macros
// out of this TU (the C2589 class M6-Win hit in model_core.cpp).  CUDAAPI (__cdecl) on the typedefs:
// these are the driver's C entry points, and a mismatched calling convention would corrupt the struct
// arguments the edit table passes.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cuda.h>   // the same driver types: resolved by GetProcAddress, never linked
namespace {
typedef CUresult (CUDAAPI *cg_get_params_fn)(CUgraphNode, CUDA_KERNEL_NODE_PARAMS*);
typedef CUresult (CUDAAPI *cg_set_exec_params_fn)(CUgraphExec, CUgraphNode, const CUDA_KERNEL_NODE_PARAMS*);
typedef CUresult (CUDAAPI *cg_param_info_fn)(CUfunction, size_t, size_t*, size_t*);
struct CgDriver {
    HMODULE h = nullptr;
    cg_get_params_fn get = nullptr;
    cg_set_exec_params_fn set = nullptr;
    cg_param_info_fn info = nullptr;
    CgDriver() {
        h = LoadLibraryA("nvcuda.dll");
        if (!h) return;
        // The _v2 names, not the plain ones - the same ABI law as the Linux branch above: the plain
        // symbols are the v1 ABI and a v2 CUDA_KERNEL_NODE_PARAMS would walk off the end of them.
        get = (cg_get_params_fn) GetProcAddress(h, "cuGraphKernelNodeGetParams_v2");
        set = (cg_set_exec_params_fn) GetProcAddress(h, "cuGraphExecKernelNodeSetParams_v2");
        info = (cg_param_info_fn) GetProcAddress(h, "cuFuncGetParamInfo");
    }
    bool ok() const { return get && set && info; }
};
#endif
const CgDriver& cgdrv() { static CgDriver d; return d; }
}   // namespace
#endif

void CompositionHook::dyn_slots(const DynPtrs& d, void** out) {
    out[0] = d.gdn_conv;
    out[1] = d.gdn_state;
    out[2] = d.gdn_state_bf16;
    out[3] = d.qsa_page_table;
    out[4] = d.qsa_idx_tail;
    out[5] = d.qsa_idx_dead;
    out[6] = d.qsa_idx_pooled;
    out[7] = d.qsa_idx_block_pos;
    out[8] = d.qsa_host;
    out[9] = d.ple_hist;
    out[10] = d.qsa_slot_tab;
    out[11] = (void*) (uintptr_t) d.max_cells;   // a VALUE, not an address (see dyn_slot_is_value)
}

// The ten per-stream pointers this layer's block front can read.  The KV pools are NOT here: `QsaState::k_q`,
// `v_q`, `k_scale`, `v_scale`, `k_pool`, `v_pool` are `kv_->arena_base(...)` (composition.cpp:672), the same
// address for every stream, so they are fixed window-side addresses like x_win_.  The rope tables are not here
// either: a stream may BORROW them (owns_rope false), so two streams can legitimately share one table, and a
// shared value would make a by-value match ambiguous.  They are in the shape hash instead, so a window whose rope
// tables differ from the captured one runs eager.
CompositionHook::DynPtrs CompositionHook::dyn_for(int layer, const StreamCtx& c) const {
    const sc::ModelGeometry& g = model_->geometry();
    DynPtrs d;
    d.ple_hist = c.ple.hist;
    if (visit_is_qsa_[(size_t) layer]) {
        const int64_t qi = visit_qsa_ord_[(size_t) layer];
        const sc::QsaState& st = c.qsa[(size_t) qi];
        d.qsa_page_table = st.page_table;
        d.qsa_idx_tail = st.idx_tail;
        d.qsa_idx_dead = st.idx_dead;
        d.qsa_idx_pooled = st.idx_pooled;
        d.qsa_idx_block_pos = st.idx_block_pos;
        d.qsa_host = (void*) &c.qsa[(size_t) qi].host;
        d.qsa_slot_tab = c.slot_tab[(size_t) qi];
        d.max_cells = g.has_indexer() ? st.max_cells : 0;   // by-value at composition.cpp:1868; 0 when no indexer
    } else {
        const int64_t gi = visit_gdn_ord_[(size_t) layer];
        const StreamStateBytes& sb = states_->bytes();
        d.gdn_conv = (float*) c.handle.gdn_conv + (size_t) gi * sb.conv_floats_per_layer;
        if (cfg_.gdn_bf16) {
            d.gdn_state = c.gdn_state_f32 + (size_t) gi * sb.state_floats_per_layer;
            d.gdn_state_bf16 = c.gdn_state_f32 ? c.gdn_state_bf16 + (size_t) gi * sb.state_floats_per_layer : nullptr;
        } else {
            d.gdn_state = (float*) c.handle.gdn_state + (size_t) gi * sb.state_floats_per_layer;
        }
    }
    return d;
}

int64_t CompositionHook::graph_active_keys() const {
    int64_t n = 0;
    for (int t = 1; t <= kGraphMaxT; ++t) if (graph_[t].valid) ++n;
    return n;
}

// §366 (350 M5-A): the live census.  A gate clause that says "spin-wait nodes 0" should be able to ask the
// graphs that are actually installed at the end of an arm, not only the ones counted at capture time: this
// walks every (T, layer) graph object the hook still holds, cudaGraphGetNodes over each, cudaGraphNodeGetType
// over each node, and classifies with the SAME raw values the capture census uses (0x07 event wait, 0x08
// stream wait, 0x0c the batched-memop/doorbell class), while also keeping the raw histogram so the report can
// show which enum values this CUDA actually produced.  Read-only: no launch, no patch, no allocation beyond a
// scratch node list per graph.
CompositionHook::Census CompositionHook::census() const {
    Census c;
    const int64_t n_layers = n_visits_;
    for (int t = 1; t <= kGraphMaxT; ++t) {
        if (!graph_[t].valid) continue;
        for (int64_t l = 0; l < n_layers && l < (int64_t) graph_[t].layer.size(); ++l) {
            const cudaGraph_t gr = graph_[t].layer[l].graph;
            if (!gr) continue;
            ++c.live_graphs;
            size_t n = 0;
            if (cudaGraphGetNodes(gr, nullptr, &n) != cudaSuccess) continue;
            std::vector<cudaGraphNode_t> nodes(n);
            if (n && cudaGraphGetNodes(gr, nodes.data(), &n) != cudaSuccess) continue;
            c.nodes += (int64_t) n;
            for (cudaGraphNode_t nd : nodes) {
                cudaGraphNodeType ty;
                if (cudaGraphNodeGetType(nd, &ty) != cudaSuccess) { ++c.other_nodes; continue; }
                const int raw = (int) ty;
                if (raw >= 0 && raw < 16) ++c.type_hist[raw];
                if (raw == 0x07 || raw == 0x08) ++c.wait_nodes;
                else if (raw == 0x0c) ++c.batch_memop_nodes;
                else if (ty != cudaGraphNodeTypeKernel && ty != cudaGraphNodeTypeMemcpy &&
                         ty != cudaGraphNodeTypeMemset) ++c.other_nodes;
            }
        }
    }
    c.captures = st_.graph_captures;
    c.replays = st_.graph_replays;
    c.eager_fallbacks = st_.graph_eager_fallbacks;
    c.repatch_failures = st_.graph_repatch_failures;
    c.spin_wait_nodes_at_capture = st_.graph_spin_wait_nodes;
    return c;
}

void CompositionHook::invalidate_indexer(int64_t stream_id) {
    auto it = sm().find(stream_id);
    if (it != sm().end()) it->second.idx_dirty = true;
}

// ============================================================================ §342 M4-A
// Speculative verify, exact commit/rollback, and the DFlash2 layer tap.
//
// THE LAW THIS SECTION ENFORCES.  A speculative run of k proposals for one stream rides ONE window.  While it
// is verified, no durable state of that stream may move: the GDN conv history and recurrent state, the PLE
// history, and the QSA indexer's running tail are all advanced by the run's rows, and a rejected proposal would
// leave its mark in them.  So the run is verified with the kernels' NON-MUTATING halves (verify_kernels.hpp:33-51
// states this for the GDN pair: the verify half writes only the per-token outputs, the commit half replays the
// kept prefix and writes the state), and the parts that have no non-mutating form - the PLE history advance,
// which is in place, and the indexer append, which updates a running tail - are snapshotted before the window
// and replayed for the kept prefix at commit.  What is deliberately NOT snapshotted: the recurrent state (the
// commit halves make a snapshot of it unnecessary) and the paged KV / pooled indexer rows (a rejected cell sits
// above `pos_next`: the next step overwrites the KV cell, and a pooled block row is rewritten when that block
// seals again, which happens before any reader can address it as sealed).
//
// ZERO-OVERHEAD LAW.  None of this runs unless a window carries a `speculative` row or a caller calls
// `enable_taps`: the buffers are lazy, the branches are on one bool, and with the feature unused the hook's
// allocation set and launch list are the c16e246b ones.

bool CompositionHook::enable_taps(const std::vector<int>& layers, std::string& err) {
    if (!open_) { err = "CompositionHook::enable_taps: the hook is not open"; return false; }
    if (taps_on_) { err = "CompositionHook::enable_taps: taps are already enabled"; return false; }
    if (layers.empty()) { err = "enable_taps: the layer list is empty"; return false; }
    const sc::ModelGeometry& g = model_->geometry();
    for (int l : layers)
        if (l < 0 || l >= (int) n_visits_) {
            err = "enable_taps: layer " + std::to_string(l) + " is outside 0.." + std::to_string(n_visits_ - 1);
            return false;
        }
    tap_layers_ = layers;
    tap_slot_.assign((size_t) n_visits_, -1);
    tap_slot_phys_.assign((size_t) g.n_layers, -1);
    for (size_t i = 0; i < tap_layers_.size(); ++i) {
        tap_slot_[(size_t) tap_layers_[i]] = (int) i;
        if (tap_layers_[i] >= 0 && tap_layers_[i] < g.n_layers)
            tap_slot_phys_[(size_t) tap_layers_[i]] = (int) i;
    }
    // (MT_, n_taps, n_embd) f32: 16 x 5 x 2560 x 4 B = 800 KB at this geometry.  The row stride is n_taps*N so
    // one df2_tap_gr launch fills this layer's slot for every row of the window, exactly as verify.cpp:2488 does.
    tap_bytes_ = (int64_t) MT_ * (int64_t) tap_layers_.size() * g.n_embd * (int64_t) sizeof(float);
    if (cudaMalloc((void**) &tap_dev_, (size_t) tap_bytes_) != cudaSuccess) {
        tap_dev_ = nullptr; tap_bytes_ = 0; tap_layers_.clear(); tap_slot_.clear(); tap_slot_phys_.clear();
        err = "enable_taps: the tap capture buffer could not be allocated";
        return false;
    }
    cudaMemset(tap_dev_, 0, (size_t) tap_bytes_);
    const int64_t tap_hc = g.hc > 0 ? g.hc : 1;
    if (cudaMalloc((void**) &tap_scratch_, (size_t) tap_hc * (size_t) g.n_embd * sizeof(float)) != cudaSuccess) {
        cudaFree(tap_dev_); tap_dev_ = nullptr; tap_scratch_ = nullptr; tap_bytes_ = 0;
        tap_layers_.clear(); tap_slot_.clear(); tap_slot_phys_.clear();
        err = "enable_taps: the tap reference scratch could not be allocated";
        return false;
    }
    taps_on_ = true;
    return true;
}

void CompositionHook::tap_reference_mode(int mode) { tap_ref_mode_ = mode < 0 ? 0 : (mode > 2 ? 2 : mode); }

const float* CompositionHook::tap_row_ref(size_t wi) const {
    if (!taps_on_ || !tap_ref_dev_ || wi >= rows_.size()) return nullptr;
    return tap_ref_dev_ + wi * tap_layers_.size() * model_->geometry().n_embd;
}

int CompositionHook::tap_layer(int i) const {
    if (i < 0 || i >= (int) tap_layers_.size()) return -1;
    return tap_layers_[(size_t) i];
}

const float* CompositionHook::tap_row(size_t wi) const {
    if (!taps_on_ || wi >= rows_.size()) return nullptr;
    return tap_dev_ + wi * tap_layers_.size() * model_->geometry().n_embd;
}

// The per-stream rollback set.  Allocated the first time THIS stream rides a speculative window, never before.
// §344 M4-3A: the normalized-row snapshot left this list - it is ONE hook-level buffer (ple_norm_snap_)
// addressed by window row, because a captured memcpy node bakes its destination and a per-stream destination
// cannot be repatched.  What stays here is per-stream by nature: the PLE history block and the indexer tails.
bool CompositionHook::ensure_spec_snap(StreamCtx& c, std::string& err) {
    // M11-A1 Catch A: guard on c.keep_dev (always allocated), NOT c.ple_hist_snap (pb == 0 on models without
    // PLE like Qwen3.6-35B-A3B, where cudaMalloc(&p, 0) returns cudaSuccess with nullptr and would re-enter
    // every window, leaking c.keep_dev and shifting its device address under captured S2 commit graphs).
    if (c.keep_dev) return true;
    const StreamStateBytes& sb = states_->bytes();
    const int64_t pb = sb.ple_bytes;                                            // 0 when model has no PLE
    const int64_t ib = state_idx_bytes();                                       // tail + dead + block_pos (0 when no indexer)
    if ((pb > 0 && cudaMalloc((void**) &c.ple_hist_snap, (size_t) pb) != cudaSuccess) ||
        (ib > 0 && cudaMalloc((void**) &c.idx_snap, (size_t) ib) != cudaSuccess) ||
        cudaMalloc((void**) &c.keep_dev, sizeof(int32_t)) != cudaSuccess) {
        free_spec_snap(c);
        err = "ensure_spec_snap: a rollback buffer could not be allocated";
        return false;
    }
    c.spec_snap_bytes = pb + ib + (int64_t) sizeof(int32_t);
    return true;
}

void CompositionHook::free_spec_snap(StreamCtx& c) {
    for (int k = 0; k <= kSpecMaxK; ++k) {
        if (c.commit_graph[k]) {
            cudaGraphExecDestroy(c.commit_graph[k]);
            c.commit_graph[k] = nullptr;
        }
    }
    if (c.ple_hist_snap) cudaFree(c.ple_hist_snap);
    if (c.idx_snap) cudaFree(c.idx_snap);
    if (c.keep_dev) cudaFree(c.keep_dev);
    c.ple_hist_snap = nullptr; c.idx_snap = nullptr; c.keep_dev = nullptr;
    c.spec_snap_bytes = 0;
    c.spec_pending = false; c.spec_k = 0; c.spec_first = -1;
}

bool CompositionHook::spec_pending(int64_t stream_id) const {
    auto it = sm().find(stream_id);
    return it != sm().end() && it->second.spec_pending;
}

int CompositionHook::spec_run_len(int64_t stream_id) const {
    auto it = sm().find(stream_id);
    return it != sm().end() ? (int) it->second.spec_k : 0;
}

int64_t CompositionHook::spec_first(int64_t stream_id) const {
    auto it = sm().find(stream_id);
    return it != sm().end() ? it->second.spec_first : -1;
}

int64_t CompositionHook::spec_snap_bytes(int64_t stream_id) const {
    auto it = sm().find(stream_id);
    return it != sm().end() ? it->second.spec_snap_bytes : 0;
}

int64_t CompositionHook::spec_snap_bytes_total() const {
    int64_t t = 0;
    for (const auto& e : sm()) t += e.second.spec_snap_bytes;
    return t;
}

// Write exactly what the first `n_keep` proposals would have written, and nothing more.  Called after the window
// that verified them and before the next window starts: the commit reads that window's per-layer scratch rows
// (qkv_L_, h_L_, gate_L_, beta_L_, the z copy the spec path keeps, idx_raw_L_) and its step records, all of
// which the next begin_window overwrites.

bool CompositionHook::commit_speculative(int64_t stream_id, int n_keep, cudaStream_t s, std::string& err) {
    if (!open_) { err = "commit_speculative: the hook is not open"; return false; }
    auto it = sm().find(stream_id);
    if (it == sm().end()) { err = "commit_speculative: the stream is not bound"; return false; }
    StreamCtx& c = it->second;
    if (!c.spec_pending) { err = "commit_speculative: this stream has no speculative run awaiting a commit"; return false; }
    if (n_keep < 1 || n_keep > c.spec_k) {
        err = "commit_speculative: n_keep " + std::to_string(n_keep) + " is outside the run 1.." + std::to_string(c.spec_k);
        return false;
    }
    // Locate the run's first window row.  A new begin_window would have replaced rows_, so a commit that arrives
    // that late is a caller bug and is refused, not guessed at.
    int first_row = -1;
    for (size_t t = 0; t < rows_.size(); ++t)
        if (rows_[t].speculative && rows_[t].stream_id == stream_id) { first_row = (int) t; break; }
    if (first_row < 0 || first_row + c.spec_k > (int) rows_.size()) {
        err = "commit_speculative: the run's window rows are gone - commit before the next begin_window";
        return false;
    }
    const sc::ModelGeometry& g = model_->geometry();
    const float EPS = (float) g.rms_eps;
    const bool gdn_silu = model_->runtime_geometry().gdn_silu_gate;
    const int64_t C = g.ssm_conv_channels, ZV = g.ssm_value_dim, HV = g.ssm_v_heads,
                  HK = g.ssm_k_heads, ID = g.idx_key_dim;
    const int64_t NH = g.n_head;   // v0.3.5 V1.2: the kept rows' rope_pos_dev stride (the window's pos_dev_ Q block is row-major NH)
    const StreamStateBytes& sb = states_->bytes();
    // M11-A1 (M8 S2 b7014a4c law): n_keep ALWAYS rides the synchronous 4-byte upload ahead of cudaGraphLaunch.
    // M8 dbg9/dbg12 proved same-stream async H2D / captured memcpy nodes can race against graph kernel reads on ms01.
    if (cudaMemcpy(c.keep_dev, &n_keep, sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "commit_speculative: the keep count could not be uploaded";
        return false;
    }

    // ---- GDN: the commit halves, one launch triple per GDN layer (3 * n_gdn_ nodes) ----------------
    // The conv history and the recurrent state still hold the PRE-window values (the verify half never wrote
    // them), so gdn_conv_commit folds the kept prefix into the history and gdn_step_norm_multi with a real
    // keep-row runs the kept prefix and writes the state - the same arithmetic, in the same order, as the
    // single-token path would have run for those tokens.
    if (n_gdn_ > 0) {
        if ((int64_t) gdn_norm_w_.size() != n_gdn_) {
            err = "commit_speculative: pre-resolved GDN norm weights do not match n_gdn_";
            return false;
        }
        for (int64_t gi = 0; gi < n_gdn_; ++gi) {
            if (!gdn_norm_w_[(size_t) gi]) {
                err = "commit_speculative: a GDN layer is missing ssm_norm.weight";
                return false;
            }
        }
        const size_t r0 = (size_t) first_row;
        auto run_gdn_commit_pass = [&](std::string& lerr) -> bool {
            for (int64_t gi = 0; gi < n_gdn_; ++gi) {
                float* qkv = qkv_L_ + (size_t) gi * MT_ * C + r0 * C;
                float* hb = h_L_ + (size_t) gi * MT_ * C + r0 * C;
                float* gate = gate_L_ + (size_t) gi * MT_ * HV + r0 * HV;
                float* beta = beta_L_ + (size_t) gi * MT_ * HV + r0 * HV;
                float* zz = z_spec_ + (size_t) gi * MT_ * ZV + r0 * ZV;
                float* cx = (float*) c.handle.gdn_conv + (size_t) gi * sb.conv_floats_per_layer;
                sk::gdn_conv_commit(cx, qkv, (int) C, c.keep_dev, (void*) s);
                float* stx = c.gdn_state_f32 + (size_t) gi * sb.state_floats_per_layer;
                sk::gdn_step_norm_multi(stx, hb, (int) C, gate, beta, zz, gdn_norm_w_[(size_t) gi], EPS,
                                        y_ + r0 * ZV, (int) HK, (int) HV, c.spec_k, c.keep_dev, (void*) s, 0,
                                        nullptr, gdn_silu);
                if (!gdn_state_out(c, gi, s)) { lerr = "commit_speculative: gdn_state_out failed"; return false; }
            }
            return true;
        };

        bool gdn_replayed = false;
        const bool cg_on = hg_commit_graph_on();
        if (cg_on && first_row == 0 && c.spec_k >= 1 && c.spec_k <= kSpecMaxK) {
            cudaGraphExec_t& gx = c.commit_graph[c.spec_k];
            if (!gx) {
                cudaGraph_t graph = nullptr;
                const cudaError_t beg = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
                if (beg == cudaSuccess) {
                    std::string cerr;
                    const bool ok = run_gdn_commit_pass(cerr);   // launches are RECORDED, not run
                    const cudaError_t end_err = cudaStreamEndCapture(s, &graph);
                    if (!ok || end_err != cudaSuccess || graph == nullptr) {
                        (void) cudaGetLastError();
                        if (graph) cudaGraphDestroy(graph);
                    } else {
                        size_t n_nodes = 0;
                        int64_t wait_nodes = 0;
                        if (cudaGraphGetNodes(graph, nullptr, &n_nodes) == cudaSuccess && n_nodes > 0) {
                            std::vector<cudaGraphNode_t> nodes(n_nodes);
                            if (cudaGraphGetNodes(graph, nodes.data(), &n_nodes) == cudaSuccess) {
                                for (cudaGraphNode_t nd : nodes) {
                                    cudaGraphNodeType ty{};
                                    if (cudaGraphNodeGetType(nd, &ty) == cudaSuccess) {
                                        const int raw = (int) ty;
                                        if (raw == 0x07 || raw == 0x08 || raw == 0x0c) ++wait_nodes;
                                    }
                                }
                            }
                        }
                        if (cudaGraphInstantiate(&gx, graph, 0ULL) == cudaSuccess) {
                            ++st_.spec_commit_graph_captures;
                            st_.spec_commit_graph_nodes += (int64_t) n_nodes;
                            st_.spec_commit_graph_spin_wait_nodes += wait_nodes;
                        } else {
                            gx = nullptr;
                            (void) cudaGetLastError();
                        }
                        cudaGraphDestroy(graph);
                        // M8 dbg11 (41263080): clear any sticky runtime flag left by stream capture on Windows/Linux.
                        (void) cudaGetLastError();
                    }
                } else {
                    (void) cudaGetLastError();
                }
            }
            if (gx) {
                if (cudaGraphLaunch(gx, s) == cudaSuccess) {
                    gdn_replayed = true;
                    ++st_.spec_commit_graph_replays;
                } else {
                    (void) cudaGetLastError();
                }
            }
        }
        if (!gdn_replayed) {
            std::string lerr;
            if (!run_gdn_commit_pass(lerr)) { err = lerr; return false; }
        }
    }

    // ---- PLE: restore the history, then replay the kept advances ------------------------------------
    // ple_history_advance has no non-mutating form, so the pre-window hist was snapshotted at begin_window and
    // each row's normalized row was copied out of the window scratch before its advance ran.
    if (ple_open()) {
        if (n_keep < c.spec_k) {
            if (!ple_norm_snap_) { err = "commit_speculative: the normalized-row snapshot is not allocated"; return false; }
            if (cudaMemcpyAsync(c.ple.hist, c.ple_hist_snap, (size_t) sb.ple_bytes,
                                cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                err = "commit_speculative: the PLE history could not be restored";
                return false;
            }
            const size_t hc_dim = (size_t) g.hc_dim();
            for (int j = 0; j < n_keep; ++j) {
                // §344 M4-3A: the normalized rows live in ONE hook-level buffer, addressed by WINDOW ROW
                // (row first_row + j of the window that verified this run), not by run index inside a
                // per-stream buffer.  Same bytes, and now the copy node that wrote them has a fixed address.
                sk::ple_history_advance(c.ple.hist, ple_norm_snap_ + (size_t) (first_row + j) * hc_dim,
                                        (void*) s, (int) hc_dim);
                ++st_.spec_replay_rows;
            }
        }
        c.ple_prev[0] = c.spec_ple_prev[n_keep][0];
        c.ple_prev[1] = c.spec_ple_prev[n_keep][1];
        c.ple_token = c.spec_ple_token[n_keep];
    }

    // ---- QSA: restore the indexer tails, then replay the kept appends -------------------------------
    // The append updates a running tail (and seals a block into the dense pooled rows); the restore puts the
    // tail back and the replay re-runs exactly the kept rows from the raw keys the window already computed.
    // The dense pooled rows the REJECTED rows sealed are left alone: a block row is rewritten when that block
    // seals again, which happens before any reader can address it as sealed.
    if (g.has_indexer() && sh_.idx_block > 0 && sh_.idx_dim > 0) {
    const int64_t tb = (sh_.idx_block - 1) * sh_.idx_dim * (int64_t) sizeof(float);
    const int64_t db = sh_.idx_dim * (int64_t) sizeof(float);
    for (int64_t qi = 0; qi < n_qsa_; ++qi) {
        const int64_t phys = qsa_visit_phys_[(size_t) qi];
        const float* ikn_w = ((size_t) qi < qsa_knorm_w_.size()) ? qsa_knorm_w_[(size_t) qi] : nullptr;
        if (!ikn_w) {
            const std::string bp = "blk." + std::to_string(phys) + ".";
            const sc::WeightRef* wikn = model_->weights().find((bp + "indexer.k_norm.weight").c_str());
            if (!wikn) { err = "commit_speculative: " + bp + "indexer.k_norm.weight is not in the dense table"; return false; }
            ikn_w = (const float*) wikn->data;
        }
        sc::QsaState& sx = c.qsa[(size_t) qi];
        if (n_keep < c.spec_k) {
            char* snap = (char*) c.idx_snap + (size_t) qi * (tb + db + (int64_t) sizeof(int32_t));
            if (cudaMemcpyAsync(sx.idx_tail, snap, (size_t) tb, cudaMemcpyDeviceToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(sx.idx_dead, snap + tb, (size_t) db, cudaMemcpyDeviceToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(sx.idx_block_pos, snap + tb + db, sizeof(int32_t), cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                err = "commit_speculative: an indexer tail could not be restored";
                return false;
            }
            const float* raw = idx_raw_L_ + (size_t) qi * MT_ * ID + (size_t) first_row * ID;
            for (int j = 0; j < n_keep; ++j) {
                const sk::QsaIndexerBuffers ib{sx.idx_tail, sx.idx_dead, sx.idx_pooled, sx.idx_block_pos};
                sk::native_qsa_indexer_append(raw + (size_t) j * ID,
                                              step_dev_ + (size_t) (first_row + j) * sk::kStepCount + sk::kStepPos, 0,
                                              ikn_w, EPS, ib, sh_, sx.max_cells, rope_, (void*) s,
                                              // v0.3.5 V1.1/V1.2: the kept rows' rotary positions ride the window's
                                              // pos_dev_ Q block (begin_window staged cell + mrope_delta there);
                                              // delta 0 staged exactly the cells, so the pure-text commit is bit-
                                              // identical and the buffer is the window's own staging, valid through
                                              // this commit (begin_window has not been called again).
                                              pos_dev_ + (size_t) (first_row + j) * NH,
                                              nullptr);   // v0.3.5 Lane 1b (V1c): a commit names no chunk table
                ++st_.spec_replay_rows;
            }
        }
        // The sealed blocks the KEPT rows closed go to the paged arena now (the window deferred them).
        for (int j = 0; j < n_keep; ++j) {
            const int64_t pos = c.spec_first + j;
            if (!scatter_indexer(c, qi, pos, s)) { err = "commit_speculative: scatter_indexer failed"; return false; }
        }
    }
    }

    // ---- the stream's own position ------------------------------------------------------------------
    c.pos_next = c.spec_first + n_keep;
    if (n_keep < c.spec_k) ++st_.spec_rollbacks; else ++st_.spec_commits;
    c.spec_pending = false;
    c.spec_k = 0;
    c.spec_first = -1;
    return true;
}

// close() only.  An edit table holds node handles whose parameters name this hook's window buffers and the
// streams' staging, so the graphs go before the streams and buffers they read.
void CompositionHook::destroy_graphs() {
    st_.graph_active_keys_at_close = graph_active_keys();   // the census prints after close(), so count it here
    for (int t = 1; t <= kGraphMaxT; ++t) {
        GraphKey& k = graph_[t];
        for (GraphLayer& gl : k.layer) {
            if (gl.exec) { cudaGraphExecDestroy(gl.exec); gl.exec = nullptr; }
            if (gl.graph) { cudaGraphDestroy(gl.graph); gl.graph = nullptr; }
            gl.nodes.clear();
        }
        k.layer.clear();
        k.valid = false;
        k.t = 0;
    }
}

// unbind_stream(): the pointers a capture named are about to be cudaFreed, but the graph itself stays valid -
// the next window with new pointers repatches it.  Clearing the signature is what forces that repatch.  A replay
// can never slip past this: the signature mixes in the row's stream_id, so even if the allocator hands a new
// stream the very same addresses, the signature moved and the patch runs.
void CompositionHook::invalidate_graph_sigs() {
    for (int t = 1; t <= kGraphMaxT; ++t)
        for (GraphLayer& gl : graph_[t].layer) gl.last_sig = 0;
    invalidate_ws_sigs();
}

bool CompositionHook::graph_eligible(int t) const {
    if (!dec_graph_ || !idx_lazy_gather_) return false;
    if (t < 1 || t > kGraphMaxT || graph_dead_[t]) return false;
    if ((int) rows_.size() != t) return false;
    // §342 M4-A: a window carrying a speculative run bypasses the exec graphs.  A 337 graph replays a fixed
    // launch list for its T key; the spec path changes WHICH launches run (the GDN verify halves instead of
    // the committing ones, no state write, no indexer scatter), so a spec window runs the eager body.  Normal
    // T=1..4 windows never enter this loop's body and keep riding the graphs exactly as §337 shipped them.
    for (const WindowRow& r : rows_) if (r.speculative) return false;
#if !defined(__linux__) && !defined(_WIN32)
    return false;                       // the driver entry points the edit table needs are Linux-only here
#else
    if (!cgdrv().ok()) return false;    // a driver without the v2 node-param ABI: every layer stays eager
    // Distinct stream ids: the capture bakes row t's per-stream pointers into slot t of every window buffer, so
    // a window that repeats a stream would need a per-row ordering the T key alone does not describe.
    for (int a = 0; a < t; ++a) {
        if (sm().find(rows_[(size_t) a].stream_id) == sm().end()) return false;
        for (int b = a + 1; b < t; ++b)
            if (rows_[(size_t) a].stream_id == rows_[(size_t) b].stream_id) return false;
    }
    return true;
#endif   // M6-Win: the Linux-only tail folded into #else - identical Linux tokens, no unreachable code on MSVC (C4702)
}

// FNV-1a over the row identity a capture of this window would bake: the stream ids and the ten per-stream
// pointers of every row, plus the two switches that change the launch list.  Deliberately NOT the page-table
// CONTENTS or `pos`: those reach the kernels through device buffers the graph re-reads on every replay.  Bit 0 is
// forced so a real signature can never collide with the 0 that unbind leaves behind.
uint64_t CompositionHook::graph_sig(int t) const {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](uint64_t v) {
        for (int i = 0; i < 8; ++i) { h ^= (v >> (i * 8)) & 0xffull; h *= 1099511628211ull; }
    };
    mix((uint64_t) t);
    for (int r = 0; r < t; ++r) {
        const WindowRow& w = rows_[(size_t) r];
        auto it = sm().find(w.stream_id);
        if (it == sm().end()) return 0;
        mix((uint64_t) (uintptr_t) w.stream_id);
        const StreamCtx& c = it->second;
        mix((uint64_t) (uintptr_t) c.ple.hist);
        mix((uint64_t) (uintptr_t) c.gdn_state_f32);
        mix((uint64_t) (uintptr_t) c.gdn_state_bf16);
        mix((uint64_t) (uintptr_t) c.handle.gdn_state);
        mix((uint64_t) (uintptr_t) c.handle.gdn_conv);
        for (const auto& st : c.qsa) {
            mix((uint64_t) (uintptr_t) st.page_table);
            mix((uint64_t) (uintptr_t) st.idx_tail);
            mix((uint64_t) (uintptr_t) st.idx_dead);
            mix((uint64_t) (uintptr_t) st.idx_pooled);
            mix((uint64_t) (uintptr_t) st.idx_block_pos);
        }
    }
    mix(route_prior_ > 0.0f ? 1ull : 0ull);
    mix((cfg_.use_hits && !res_.empty()) ? 1ull : 0ull);
    return h | 1ull;
}

// The per-stream state that changes which branches launch, or that a kernel takes as a VALUE rather than a
// pointer.  A graph is keyed by (T, layer) alone, so a window whose shape differs from the captured one runs
// eager rather than replay a chain with the wrong branches or a stale capacity.  `max_cells` is the clearest
// case: native_qsa_indexer_append is handed it as an int64 argument (composition.cpp:1536).
int CompositionHook::graph_shape(int t) const {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](uint64_t v) {
        for (int i = 0; i < 8; ++i) { h ^= (v >> (i * 8)) & 0xffull; h *= 1099511628211ull; }
    };
    mix(cfg_.gdn_bf16 ? 1ull : 0ull);
    mix(ple_open() ? 1ull : 0ull);
    mix(route_prior_ > 0.0f ? 1ull : 0ull);
    mix((lora_ && lora_->active()) ? 1ull : 0ull);
    if (loop_adapter_ && loop_adapter_->active()) {
        mix(1ull);
        mix((uint64_t) loop_adapter_->num_passes());
        mix(win_all_bypass_ ? 1ull : 0ull);
    }
    for (int r = 0; r < t; ++r) {
        auto it = sm().find(rows_[(size_t) r].stream_id);
        if (it == sm().end()) return -1;
        const StreamCtx& c = it->second;
        // Only what changes WHICH BRANCHES launch.  The per-stream ADDRESSES are not here (the edit table
        // rewrites them) and neither is `max_cells` (the edit table rewrites that value too): mixing them in
        // would veto every window whose row set moved, which is the churn this design exists to absorb.
        for (const auto& st : c.qsa) {
            mix(st.kv_rot ? 1ull : 0ull);
            mix(st.kv_hybrid ? 1ull : 0ull);
            mix(st.kv_q4 ? 1ull : 0ull);
            mix(st.kv_int8 ? 1ull : 0ull);
            mix((uint64_t) st.kv_mode);
        }
    }
    return (int) (h & 0x7fffffffull);
}

// Recompute the window's graph posture once, at the window's front, so a per-layer replay is a signature
// compare and nothing else.
void CompositionHook::graph_window_state(int t) {
    win_graph_ok_ = false;
    win_sig_ = 0;
    win_shape_ = 0;
    if (!dec_graph_ || !idx_lazy_gather_) return;
    if (!graph_eligible(t)) return;
    const uint64_t s = graph_sig(t);
    const int sh = graph_shape(t);
    if (s == 0 || sh < 0) return;
    win_sig_ = s;
    win_shape_ = sh;
    win_graph_ok_ = true;
}

// Capture every layer of this window's block front, inspect every node, build the edit table, instantiate.  On
// any failure the partial key is dropped and the caller falls back to eager for this T, permanently.
bool CompositionHook::capture_graph_key(int t, cudaStream_t s) {
    const int L = (int) n_visits_;
    if (L <= 0) return false;
    graph_[t] = GraphKey{};
    graph_[t].layer.resize((size_t) L);
    graph_[t].t = t;
    for (int l = 0; l < L; ++l) {
        if (!capture_graph_layer(t, l, s)) {
            for (GraphLayer& gl : graph_[t].layer) {
                if (gl.exec) { cudaGraphExecDestroy(gl.exec); gl.exec = nullptr; }
                if (gl.graph) { cudaGraphDestroy(gl.graph); gl.graph = nullptr; }
                gl.nodes.clear();
            }
            graph_[t].valid = false;
            return false;
        }
    }
    graph_[t].valid = true;
    ++st_.graph_captures;   // one per FULL n_layers pass, per the §339 census law
    return true;
}

bool CompositionHook::capture_graph_layer(int t, int layer, cudaStream_t s) {
#if !defined(__linux__) && !defined(_WIN32)
    (void) t; (void) layer; (void) s;
    return false;
#else
    GraphLayer& gl = graph_[t].layer[(size_t) layer];
    // The refusal reason goes INTO the message, not into the bit bucket: an async fault from an earlier call
    // poisons the context and shows up here as a capture refusal, so "begin capture refused" alone sends the
    // reader hunting in the wrong direction.  350 M5-A hit exactly that.
    const cudaError_t beg = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    if (beg != cudaSuccess) {
        (void) cudaGetLastError();
        err_ = "graph capture T=" + std::to_string(t) + " layer " + std::to_string(layer) +
               ": begin capture refused (" + cudaGetErrorString(beg) + ")";
        return false;
    }
    execute_pre_body(layer, s);
    cudaGraph_t graph = nullptr;
    const cudaError_t end_err = cudaStreamEndCapture(s, &graph);
    if (failed_) {                 // the body latched an error: the stream is openable again, the run is not
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (end_err != cudaSuccess || graph == nullptr) {
        // An EndCapture refusal means the capture was invalidated: the stream is not a normal stream any more,
        // so this is not a layer that can quietly run eager - the run stops with the reason (the §334 law).
        (void) cudaGetLastError();
        err_ = "graph capture T=" + std::to_string(t) + " layer " + std::to_string(layer) + ": " +
               std::string(cudaGetErrorString(end_err));
        failed_ = true;
        return false;
    }
    auto drop = [&]() { cudaGraphDestroy(graph); graph = nullptr; gl.nodes.clear(); };

    // v007 §5: a captured graph may carry no wait node.  Count the whole wait class - event wait (0x07), stream
    // wait (0x08) and the batched-memop node (0x0c, the doorbell's spin) - and let the census answer.  An
    // unrecognised node type is not replayed blind.
    size_t nn = 0;
    if (cudaGraphGetNodes(graph, nullptr, &nn) != cudaSuccess) { drop(); err_ = "graph census failed"; return false; }
    std::vector<cudaGraphNode_t> nodes(nn);
    if (nn && cudaGraphGetNodes(graph, nodes.data(), &nn) != cudaSuccess) { drop(); err_ = "graph census failed"; return false; }
    st_.graph_nodes += (int64_t) nn;
    for (cudaGraphNode_t nd : nodes) {
        cudaGraphNodeType ty = cudaGraphNodeTypeKernel;
        if (cudaGraphNodeGetType(nd, &ty) != cudaSuccess) { drop(); err_ = "graph node type unreadable"; return false; }
        const int raw = (int) ty;
        if (raw == 0x07 || raw == 0x08 || raw == 0x0c) ++st_.graph_spin_wait_nodes;
        else if (raw != (int) cudaGraphNodeTypeKernel && raw != (int) cudaGraphNodeTypeMemcpy &&
                 raw != (int) cudaGraphNodeTypeMemset) {
            drop();
            err_ = "graph capture T=" + std::to_string(t) + " layer " + std::to_string(layer) +
                   ": node type " + std::to_string(raw) + " is not replayable here";
            return false;
        }
    }

    // The dynamic values this capture baked in, one block of kDynSlots per row.  The ruling's assertions: every
    // entry is a real address (>= 0x100000, so a small integer or a flag can never match by accident) and the
    // rows' values do not alias, because a shared value would make a by-value match ambiguous and a patch would
    // write one row's pointer over another's.
    std::vector<void*> dyn((size_t) t * kDynSlots, nullptr);
    for (int r = 0; r < t; ++r) {
        auto it = sm().find(rows_[(size_t) r].stream_id);
        if (it == sm().end()) { drop(); err_ = "graph capture: a row is unbound"; return false; }
        void* s_[kDynSlots];
        dyn_slots(dyn_for(layer, it->second), s_);
        for (int k = 0; k < kDynSlots; ++k) {
            dyn[(size_t) r * kDynSlots + (size_t) k] = s_[k];
            if (dyn_slot_is_value(k)) {
                // The value slot is a capacity, not an address: it is legitimately EQUAL across rows (every
                // stream in a config has the same capacity), so the pointer assertions do not apply to it.  Zero
                // means this layer has no indexer at all (a GDN layer), which is simply no edit.  A non-zero
                // value must stay below 0x100000, or the by-value match could land on a pointer parameter.
                if ((uintptr_t) s_[k] >= 0x100000ull) {
                    drop();
                    err_ = "graph capture T=" + std::to_string(t) + " layer " + std::to_string(layer) +
                           ": the by-value capacity slot looks like an address";
                    return false;
                }
                continue;
            }
            if (!s_[k]) continue;
            if ((uintptr_t) s_[k] < 0x100000ull) {
                drop();
                err_ = "graph capture T=" + std::to_string(t) + " layer " + std::to_string(layer) +
                       ": dynamic slot " + std::to_string(k) + " holds a value below 0x100000";
                return false;
            }
            for (int r2 = 0; r2 < r; ++r2)
                if (dyn[(size_t) r2 * kDynSlots + (size_t) k] == s_[k]) {
                    drop();
                    err_ = "graph capture T=" + std::to_string(t) + " layer " + std::to_string(layer) +
                           ": dynamic slot " + std::to_string(k) + " aliases across rows";
                    return false;
                }
        }
    }
    for (size_t a = 0; a < dyn.size(); ++a) {
        if (dyn_slot_is_value((int) (a % (size_t) kDynSlots))) continue;
        for (size_t b = a + 1; b < dyn.size(); ++b)
            if (dyn[a] && dyn[a] == dyn[b]) {
                drop();
                err_ = "graph capture T=" + std::to_string(t) + " layer " + std::to_string(layer) +
                       ": two dynamic fields share one address";
                return false;
            }
    }

    for (cudaGraphNode_t nd : nodes) {
        cudaGraphNodeType ty = cudaGraphNodeTypeKernel;
        cudaGraphNodeGetType(nd, &ty);
        if (ty != cudaGraphNodeTypeKernel) continue;
        CUDA_KERNEL_NODE_PARAMS np{};
        if (cgdrv().get((CUgraphNode) nd, &np) != CUDA_SUCCESS) { drop(); err_ = "node params unreadable"; return false; }
        if (np.extra) { drop(); err_ = "graph node built with an extra[] pack: not ours"; return false; }
        GraphNode cn;
        cn.node = nd;
        cn.func = (void*) np.func;
        cn.gx = np.gridDimX; cn.gy = np.gridDimY; cn.gz = np.gridDimZ;
        cn.bx = np.blockDimX; cn.by = np.blockDimY; cn.bz = np.blockDimZ; cn.shm = np.sharedMemBytes;
        for (size_t i = 0;; ++i) {
            size_t off = 0, sz = 0;
            if (cgdrv().info((CUfunction) np.func, i, &off, &sz) != CUDA_SUCCESS) break;
            (void) off;   // the parameter's offset in the ABI struct: the copy is per-parameter, not by offset
            if (!np.kernelParams || !np.kernelParams[i]) { drop(); err_ = "kernel parameter storage missing"; return false; }
            std::vector<char> b(sz);
            std::memcpy(b.data(), np.kernelParams[i], sz);
            // Find the dynamic pointers by VALUE.  Only the per-stream state slices are candidates and each is a
            // full 8-byte word at its natural alignment, so a match is unambiguous.  A parameter the chain never
            // reads simply gets no edit.
            for (size_t o = 0; o + 8 <= sz; o += 8) {
                void* v = nullptr;
                std::memcpy(&v, b.data() + o, 8);
                if (!v) continue;
                for (size_t k = 0; k < dyn.size(); ++k) {
                    if (!dyn[k]) continue;
                    // A pointer may sit anywhere, including inside a by-value struct (QsaAttnPools carries
                    // page_table).  A by-value int64 is only matched in a parameter that is EXACTLY 8 bytes, so
                    // it can never be mistaken for a field of a wider by-value struct (QsaShape, RopeScaling).
                    if (dyn_slot_is_value((int) k)) {
                        if (sz != 8) continue;
                        if ((uintptr_t) dyn[k] >= 0x100000ull) continue;
                    }
                    if (v == dyn[k]) {
                        GraphNode::Edit e;
                        e.param = (int) i; e.off = o; e.slot = (int) k;
                        cn.edit.push_back(e);
                        break;
                    }
                }
            }
            cn.arg.push_back(std::move(b));
        }
        if (cn.edit.empty()) continue;                    // fixed-argument node: nothing to rewrite
        for (auto& b : cn.arg) cn.argp.push_back(b.data());
        gl.nodes.push_back(std::move(cn));
    }
    if (cudaGraphInstantiate(&gl.exec, graph, 0ULL) != cudaSuccess) {
        (void) cudaGetLastError();
        drop();
        err_ = "graph instantiate T=" + std::to_string(t) + " layer " + std::to_string(layer) + " failed";
        return false;
    }
    gl.graph = graph;                 // kept alive: the edit table holds this graph's node handles
    gl.last_sig = 0;                  // force the first replay to patch in the row identity it names
    gl.shape = win_shape_;
    return true;
#endif
}

// Rewrite the per-stream pointers of one layer graph.  Only nodes whose stored bytes actually moved get a driver
// call, so a window that changed one row out of four costs the nodes that name that row.
bool CompositionHook::patch_graph_layer(GraphLayer& gl, int t, int layer) {
#if !defined(__linux__) && !defined(_WIN32)
    (void) gl; (void) t; (void) layer;
    return false;
#else
    // Stack, not heap: this runs once per layer per window whose row identity moved, so a std::vector here would
    // be a malloc in the hot path 48 times a window.
    void* dyn[(size_t) kGraphMaxT * kDynSlots];
    for (size_t i = 0; i < (size_t) t * kDynSlots; ++i) dyn[i] = nullptr;
    for (int r = 0; r < t; ++r) {
        auto it = sm().find(rows_[(size_t) r].stream_id);
        if (it == sm().end()) return false;
        void* s_[kDynSlots];
        dyn_slots(dyn_for(layer, it->second), s_);
        for (int k = 0; k < kDynSlots; ++k) dyn[(size_t) r * kDynSlots + (size_t) k] = s_[k];
    }
    for (GraphNode& cn : gl.nodes) {
        bool moved = false;
        for (const auto& e : cn.edit) {
            if (e.param < 0 || (size_t) e.param >= cn.arg.size() || e.off + 8 > cn.arg[e.param].size()) {
                ++st_.graph_repatch_failures;
                return false;
            }
            void* cur = nullptr;
            std::memcpy(&cur, cn.arg[e.param].data() + e.off, 8);
            if ((size_t) e.slot >= (size_t) t * kDynSlots) { ++st_.graph_repatch_failures; return false; }
            void* want = dyn[(size_t) e.slot];
            if (dyn_slot_is_value(e.slot)) {
                // A by-value capacity is never 0 and never looks like an address (asserted at capture); a move
                // here is a different stream in this row, which is exactly what the patch exists for.
                if ((uintptr_t) want == 0 || (uintptr_t) want >= 0x100000ull) { ++st_.graph_repatch_failures; return false; }
            } else {
                // A field the capture saw as a real address cannot come back null: that would mean a bound stream
                // lost a buffer, and patching a null in would fault the replay instead of reporting anything.
                if (!want && cur) { ++st_.graph_repatch_failures; return false; }
                if (want && (uintptr_t) want < 0x100000ull) { ++st_.graph_repatch_failures; return false; }
            }
            if (cur == want) continue;
            std::memcpy(cn.arg[e.param].data() + e.off, &want, 8);
            moved = true;
        }
        if (!moved) continue;
        CUDA_KERNEL_NODE_PARAMS np{};
        np.func = (CUfunction) cn.func;
        np.gridDimX = cn.gx; np.gridDimY = cn.gy; np.gridDimZ = cn.gz;
        np.blockDimX = cn.bx; np.blockDimY = cn.by; np.blockDimZ = cn.bz;
        np.sharedMemBytes = cn.shm;
        np.kernelParams = cn.argp.data();
        np.extra = nullptr;
        if (cgdrv().set((CUgraphExec) gl.exec, (CUgraphNode) cn.node, &np) != CUDA_SUCCESS) {
            (void) cudaGetLastError();
            ++st_.graph_repatch_failures;
            return false;
        }
    }
    return true;
#endif
}

// The replay: signature first (steady-state windows patch nothing), then the shape gate, then the launch.  A
// layer that cannot be patched cleanly marks itself bad and runs eager from here on, counting the failure the
// gate reads.
bool CompositionHook::launch_graph_layer(int t, int layer, cudaStream_t s) {
    GraphKey& k = graph_[t];
    if (layer < 0 || layer >= (int) k.layer.size()) return false;
    GraphLayer& gl = k.layer[(size_t) layer];
    if (!gl.exec || gl.bad) return false;
    if (gl.shape != win_shape_) return false;
    if (gl.last_sig != win_sig_) {
        if (!patch_graph_layer(gl, t, layer)) {
            gl.bad = true;
            ++st_.graph_eager_fallbacks;
            return false;
        }
        gl.last_sig = win_sig_;
        ++st_.graph_repatches;
    }
    if (cudaGraphLaunch(gl.exec, s) != cudaSuccess) {
        (void) cudaGetLastError();
        gl.bad = true;
        return false;
    }
    ++st_.graph_replays;
    return true;
}

// ============================================================================ §344 M4-3A
// CUDA-graphed speculative verify.
//
// WHAT MOVES, AND WHAT MAY NOT.  A §337 graph is keyed by T alone: a shipped decode window is one row per
// stream, so T rows name T streams and the launch list is a function of T.  A speculative window breaks both
// halves.  Its rows REPEAT a stream (a run of k proposals sits in one slot), and the run structure changes
// WHICH launches run: one gdn_conv_l2_multi / gdn_step_norm_multi pair per RUN with the non-writing verify
// half, no gdn_state_out for a spec row, the z_spec_ copy per GDN layer, the normalized-row copy per spec row.
// So the spec cache is keyed by the EXACT launch signature - (T, C, the per-row group id by first appearance,
// the per-row speculative flag, the shape).  Two windows with the same key issue the same launches in the same
// order with the same grid shapes, which is what makes a replay correct and a recapture unnecessary.
//
// THE PATCH TABLE IS INDEXED BY DISTINCT STREAM, NOT BY ROW.  With rows repeating a stream, a row-indexed
// table would hold the same pointer kDynSlots times and the by-value match inside a node's parameters would be
// ambiguous (two slots, one match, the first wins: the second row's edit would never be built, and a later
// stream change would leave a stale pointer in the graph).  C * kDynSlots entries, streams in first-appearance
// order, is unambiguous: every captured kernel parameter maps to exactly one (group, slot) pair.
//
// WHY THE SNAPSHOT BUFFERS HAD TO BECOME HOOK-LEVEL.  Option A repatches KERNEL nodes only
// (cuGraphExecKernelNodeSetParams); a memcpy node's src/dst are baked.  The z_spec_ copy and the
// normalized-row copy are memcpy nodes, so both destinations must be the same address in every window of the
// key.  z_spec_ already was (hook-level, row-indexed); ple_norm_snap_ is now the same, addressed by window row.
//
// THE FALLBACK LAW.  Any doubt runs eager and says so in the census: an ineligible window is not counted, an
// eligible window whose capture failed, whose patch failed, or whose key set is full counts in
// spec_graph_eager_fallbacks, and a layer that failed to patch is never retried (gl.bad).  spec_graph_repatch_failures
// staying 0 is the binding clause.

void CompositionHook::set_spec_graph_locked() {
    // open() only: the switch is resolved ONCE here, never per layer (rule #4402), and it can never be on
    // unless both §337 switches it depends on are on.
    spec_graph_ = dec_graph_ && idx_lazy_gather_ && env_on("HG_SPEC_GRAPH", true);
}

void CompositionHook::set_spec_graph(bool on) {
    // Probe-only: the sg1/sg2 arms flip the switch inside one process so the SPEC_GRAPH=1 and SPEC_GRAPH=0
    // phases share the model, the pool, the streams and the binary.  It can never turn the feature on past the
    // two §337 switches it depends on, and it takes effect at the next window's front.
    spec_graph_ = on && dec_graph_ && idx_lazy_gather_;
}

bool CompositionHook::spec_graph_eligible(int t) const {
    if (!win_spec_) return false;
    if (!spec_graph_ || !dec_graph_ || !idx_lazy_gather_) return false;
    if (t < 2 || t > kSpecGraphMaxT || t > MT_) return false;
    if (win_spec_c_ < 1 || win_spec_c_ > kSpecGraphMaxC) return false;
#if !defined(__linux__) && !defined(_WIN32)
    return false;                       // the driver entry points the edit table needs are Linux-only here
#else
    if (!cgdrv().ok()) return false;    // a driver without the v2 node-param ABI: every layer stays eager
    // Every row must name a bound stream: the patch table reads each distinct stream's state slices.
    for (const WindowRow& r : rows_)
        if (sm().find(r.stream_id) == sm().end()) return false;
    return true;
#endif   // M6-Win: the Linux-only tail folded into #else - identical Linux tokens, no unreachable code on MSVC (C4702)
}

// The window's spec-graph posture, computed ONCE at its front, exactly like graph_window_state for T-keys.
void CompositionHook::spec_graph_window_state(int t) {
    win_spec_graph_ok_ = false;
    win_spec_key_ = -1;
    win_spec_c_ = 0;
    win_row_group_.assign((size_t) (t > 0 ? t : 0), 0);
    win_group_stream_.clear();
    if (!win_spec_) return;
    if (!spec_graph_ || !dec_graph_ || !idx_lazy_gather_) return;
    // Group ids by FIRST APPEARANCE: row r belongs to group g = the index of its stream in the window's
    // distinct-stream list.  The key and the patch table both use this order, so a later window whose streams
    // are different objects in the same pattern repatches the same slots.
    for (int r = 0; r < t; ++r) {
        const int64_t sid = rows_[(size_t) r].stream_id;
        int g = -1;
        for (size_t q = 0; q < win_group_stream_.size(); ++q)
            if (win_group_stream_[(size_t) q] == sid) { g = (int) q; break; }
        if (g < 0) { g = (int) win_group_stream_.size(); win_group_stream_.push_back(sid); }
        win_row_group_[(size_t) r] = g;
    }
    win_spec_c_ = (int) win_group_stream_.size();
    if (!spec_graph_eligible(t)) return;
    const int sh = graph_shape(t);
    if (sh < 0) return;
    // The T-key path leaves win_shape_ 0 for a spec window (graph_eligible refuses it), so claiming it here
    // cannot disturb a non-spec window: win_graph_ok_ is false for this window either way.
    win_shape_ = sh;
    int ki = spec_graph_find_key(t);
    if (ki < 0) ki = spec_graph_new_key(t);
    if (ki < 0) {
        // The key set is full: a clean eager fallback, counted once per window, never a recapture storm.
        ++st_.spec_graph_eager_fallbacks;
        return;
    }
    win_spec_key_ = ki;
    win_spec_graph_ok_ = true;
}

int CompositionHook::spec_graph_find_key(int t) const {
    for (size_t i = 0; i < spec_keys_.size(); ++i) {
        const SpecGraphKey& k = spec_keys_[(size_t) i];
        if (!k.valid) continue;
        if (k.t != t || k.c != win_spec_c_ || k.shape != win_shape_) continue;
        bool same = true;
        for (int r = 0; r < t && same; ++r) {
            if (k.group[(size_t) r] != (int8_t) win_row_group_[(size_t) r]) { same = false; break; }
            if (k.spec[(size_t) r] != (int8_t) (rows_[(size_t) r].speculative ? 1 : 0)) same = false;
        }
        if (same) return (int) i;
    }
    return -1;
}

int CompositionHook::spec_graph_new_key(int t) {
    if ((int) spec_keys_.size() >= kSpecGraphMaxKeys) return -1;
    SpecGraphKey k;
    k.t = t;
    k.c = win_spec_c_;
    k.shape = win_shape_;
    k.group.resize((size_t) t);
    k.spec.resize((size_t) t);
    for (int r = 0; r < t; ++r) {
        k.group[(size_t) r] = (int8_t) win_row_group_[(size_t) r];
        k.spec[(size_t) r] = (int8_t) (rows_[(size_t) r].speculative ? 1 : 0);
    }
    k.layer.assign((size_t) n_visits_, GraphLayer{});
    spec_keys_.push_back(std::move(k));
    return (int) spec_keys_.size() - 1;
}

// The dynamic values a spec capture baked, one block of kDynSlots per DISTINCT stream, first-appearance order.
bool CompositionHook::spec_graph_dyn(int layer, std::vector<void*>& dyn) const {
    const int C = win_spec_c_;
    if (C < 1 || C > kSpecGraphMaxC) return false;
    dyn.assign((size_t) C * kDynSlots, nullptr);
    for (int g = 0; g < C; ++g) {
        auto it = sm().find(win_group_stream_[(size_t) g]);
        if (it == sm().end()) return false;
        void* s_[kDynSlots];
        dyn_slots(dyn_for(layer, it->second), s_);
        for (int k = 0; k < kDynSlots; ++k) dyn[(size_t) g * kDynSlots + (size_t) k] = s_[k];
    }
    // Slot kPtrSlots is a VALUE (the indexer's by-value capacity), matched inside a parameter by comparing the
    // 8 bytes.  Two distinct streams with DIFFERENT capacities would make that match ambiguous - the first
    // matching slot wins, and the second stream's capacity would never be patched.  Every stream in a hook
    // shares hcfg.max_cells, so refusing here costs nothing real and closes the ambiguity by construction.
    for (int g = 1; g < C; ++g)
        if (dyn[(size_t) g * kDynSlots + (size_t) kPtrSlots] != dyn[(size_t) kPtrSlots]) return false;
    return true;
}

bool CompositionHook::capture_spec_graph_key(int ki, cudaStream_t s) {
    if (ki < 0 || ki >= (int) spec_keys_.size()) return false;
    SpecGraphKey& k = spec_keys_[(size_t) ki];
    const int L = (int) n_visits_;
    if (L <= 0 || k.layer.size() != (size_t) L) return false;
    for (int l = 0; l < L; ++l) {
        if (!capture_spec_graph_layer(ki, l, s)) {
            for (GraphLayer& gl : k.layer) {
                if (gl.exec) { cudaGraphExecDestroy(gl.exec); gl.exec = nullptr; }
                if (gl.graph) { cudaGraphDestroy(gl.graph); gl.graph = nullptr; }
                gl.nodes.clear();
            }
            k.valid = false;
            return false;
        }
    }
    k.valid = true;
    ++st_.spec_graph_captures;   // one per FULL n_layers pass, the same census law as the §337 line
    return true;
}

bool CompositionHook::capture_spec_graph_layer(int ki, int layer, cudaStream_t s) {
#if !defined(__linux__) && !defined(_WIN32)
    (void) ki; (void) layer; (void) s;
    return false;
#else
    if (ki < 0 || ki >= (int) spec_keys_.size()) return false;
    SpecGraphKey& k = spec_keys_[(size_t) ki];
    if (layer < 0 || layer >= (int) k.layer.size()) return false;
    GraphLayer& gl = k.layer[(size_t) layer];
    const std::string tag = "spec graph T=" + std::to_string(k.t) + " C=" + std::to_string(k.c) +
                            " layer " + std::to_string(layer);
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        (void) cudaGetLastError();
        err_ = tag + ": begin capture refused";
        return false;
    }
    execute_pre_body(layer, s);
    cudaGraph_t graph = nullptr;
    const cudaError_t end_err = cudaStreamEndCapture(s, &graph);
    if (failed_) {                 // the body latched an error: the stream is openable again, the run is not
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (end_err != cudaSuccess || graph == nullptr) {
        // An EndCapture refusal means the capture was invalidated: the stream is not a normal stream any more,
        // so this is not a layer that can quietly run eager - the run stops with the reason (the §334 law).
        (void) cudaGetLastError();
        err_ = tag + ": " + std::string(cudaGetErrorString(end_err));
        failed_ = true;
        return false;
    }
    auto drop = [&]() { cudaGraphDestroy(graph); graph = nullptr; gl.nodes.clear(); };

    // v007 §5, the same audit the §337 capture runs: a captured graph may carry no wait node.  Counted into the
    // SPEC census so a spec graph can never hide inside the §337 line's numbers.
    size_t nn = 0;
    if (cudaGraphGetNodes(graph, nullptr, &nn) != cudaSuccess) { drop(); err_ = tag + ": graph census failed"; return false; }
    std::vector<cudaGraphNode_t> nodes(nn);
    if (nn && cudaGraphGetNodes(graph, nodes.data(), &nn) != cudaSuccess) { drop(); err_ = tag + ": graph census failed"; return false; }
    st_.spec_graph_nodes += (int64_t) nn;
    for (cudaGraphNode_t nd : nodes) {
        cudaGraphNodeType ty = cudaGraphNodeTypeKernel;
        if (cudaGraphNodeGetType(nd, &ty) != cudaSuccess) { drop(); err_ = tag + ": node type unreadable"; return false; }
        const int raw = (int) ty;
        if (raw == 0x07 || raw == 0x08 || raw == 0x0c) ++st_.spec_graph_spin_wait_nodes;
        else if (raw != (int) cudaGraphNodeTypeKernel && raw != (int) cudaGraphNodeTypeMemcpy &&
                 raw != (int) cudaGraphNodeTypeMemset) {
            drop();
            err_ = tag + ": node type " + std::to_string(raw) + " is not replayable here";
            return false;
        }
    }

    // The dynamic values this capture baked, kDynSlots per DISTINCT stream.  Same assertions as the §337
    // capture, over C blocks instead of T: every entry is a real address (>= 0x100000), the value slot is a
    // small integer, and no two fields share one address - with DISTINCT streams in the table, a collision
    // here means two streams genuinely share a state slice, which a by-value patch could never separate.
    std::vector<void*> dyn;
    if (!spec_graph_dyn(layer, dyn)) { drop(); err_ = tag + ": the distinct-stream table is unusable"; return false; }
    for (size_t a = 0; a < dyn.size(); ++a) {
        const int slot = (int) (a % (size_t) kDynSlots);
        if (dyn_slot_is_value(slot)) {
            if ((uintptr_t) dyn[a] >= 0x100000ull) {
                drop();
                err_ = tag + ": the by-value capacity slot looks like an address";
                return false;
            }
            continue;
        }
        if (!dyn[a]) continue;
        if ((uintptr_t) dyn[a] < 0x100000ull) {
            drop();
            err_ = tag + ": dynamic slot " + std::to_string(slot) + " holds a value below 0x100000";
            return false;
        }
        for (size_t b = a + 1; b < dyn.size(); ++b)
            if (dyn[b] && dyn[a] == dyn[b]) {
                drop();
                err_ = tag + ": dynamic slot " + std::to_string(slot) + " aliases across distinct streams";
                return false;
            }
    }

    for (cudaGraphNode_t nd : nodes) {
        cudaGraphNodeType ty = cudaGraphNodeTypeKernel;
        cudaGraphNodeGetType(nd, &ty);
        if (ty != cudaGraphNodeTypeKernel) continue;
        CUDA_KERNEL_NODE_PARAMS np{};
        if (cgdrv().get((CUgraphNode) nd, &np) != CUDA_SUCCESS) { drop(); err_ = tag + ": node params unreadable"; return false; }
        if (np.extra) { drop(); err_ = tag + ": graph node built with an extra[] pack: not ours"; return false; }
        GraphNode cn;
        cn.node = nd;
        cn.func = (void*) np.func;
        cn.gx = np.gridDimX; cn.gy = np.gridDimY; cn.gz = np.gridDimZ;
        cn.bx = np.blockDimX; cn.by = np.blockDimY; cn.bz = np.blockDimZ; cn.shm = np.sharedMemBytes;
        for (size_t i = 0;; ++i) {
            size_t off = 0, sz = 0;
            if (cgdrv().info((CUfunction) np.func, i, &off, &sz) != CUDA_SUCCESS) break;
            (void) off;   // the parameter's offset in the ABI struct: the copy is per-parameter, not by offset
            if (!np.kernelParams || !np.kernelParams[i]) { drop(); err_ = tag + ": kernel parameter storage missing"; return false; }
            std::vector<char> b(sz);
            std::memcpy(b.data(), np.kernelParams[i], sz);
            for (size_t o = 0; o + 8 <= sz; o += 8) {
                void* v = nullptr;
                std::memcpy(&v, b.data() + o, 8);
                if (!v) continue;
                // M6-Win2: the loop variable is named `di`, not `k` - MSVC /W4 C4456: `k` would hide the
                // SpecGraphKey reference of this function.  Warning-only rename, values identical on both
                // platforms (the §440 law).
                for (size_t di = 0; di < dyn.size(); ++di) {
                    if (!dyn[di]) continue;
                    if (dyn_slot_is_value((int) di)) {
                        if (sz != 8) continue;
                        if ((uintptr_t) dyn[di] >= 0x100000ull) continue;
                    }
                    if (v == dyn[di]) {
                        GraphNode::Edit e;
                        e.param = (int) i; e.off = o; e.slot = (int) di;   // slot = group*kDynSlots + field
                        cn.edit.push_back(e);
                        break;
                    }
                }
            }
            cn.arg.push_back(std::move(b));
        }
        if (cn.edit.empty()) continue;                    // fixed-argument node: nothing to rewrite
        for (auto& b : cn.arg) cn.argp.push_back(b.data());
        gl.nodes.push_back(std::move(cn));
    }
    if (cudaGraphInstantiate(&gl.exec, graph, 0ULL) != cudaSuccess) {
        (void) cudaGetLastError();
        drop();
        err_ = tag + ": instantiate failed";
        return false;
    }
    gl.graph = graph;                 // kept alive: the edit table holds this graph's node handles
    gl.last_sig = 0;                  // unused by the spec path (the patch is value-driven, not signature-driven)
    gl.shape = win_shape_;
    gl.bad = false;
    return true;
#endif
}

// Rewrite the distinct-stream pointers of one spec layer graph.  There is no signature to compare against:
// rebuilding C * kDynSlots values (C <= 4, so 44 loads) is cheaper than hashing them, and the per-node
// "did any byte move" test is what decides whether a driver call runs at all.  A steady-state window - the
// same streams in the same pattern - therefore costs ZERO cuGraphExecKernelNodeSetParams calls, and a
// stream-rebind cohort costs one per node whose values moved.
bool CompositionHook::patch_spec_graph_layer(SpecGraphKey& k, GraphLayer& gl, int layer, int t) {
#if !defined(__linux__) && !defined(_WIN32)
    (void) k; (void) gl; (void) layer; (void) t;
    return false;
#else
    if (t != k.t || win_spec_c_ != k.c) return false;   // the key names a different window shape
    std::vector<void*> dyn;
    if (!spec_graph_dyn(layer, dyn)) { ++st_.spec_graph_repatch_failures; return false; }
    const size_t nslots = dyn.size();
    bool moved_any = false;
    for (GraphNode& cn : gl.nodes) {
        bool moved = false;
        for (const auto& e : cn.edit) {
            if (e.param < 0 || (size_t) e.param >= cn.arg.size() || e.off + 8 > cn.arg[e.param].size()) {
                ++st_.spec_graph_repatch_failures;
                return false;
            }
            void* cur = nullptr;
            std::memcpy(&cur, cn.arg[e.param].data() + e.off, 8);
            if ((size_t) e.slot >= nslots) { ++st_.spec_graph_repatch_failures; return false; }
            void* want = dyn[(size_t) e.slot];
            if (dyn_slot_is_value(e.slot)) {
                if ((uintptr_t) want == 0 || (uintptr_t) want >= 0x100000ull) {
                    ++st_.spec_graph_repatch_failures;
                    return false;
                }
            } else {
                // A field the capture saw as a real address cannot come back null: patching a null in would
                // fault the replay instead of reporting anything.
                if (!want && cur) { ++st_.spec_graph_repatch_failures; return false; }
                if (want && (uintptr_t) want < 0x100000ull) { ++st_.spec_graph_repatch_failures; return false; }
            }
            if (cur == want) continue;
            std::memcpy(cn.arg[e.param].data() + e.off, &want, 8);
            moved = true;
        }
        if (!moved) continue;
        CUDA_KERNEL_NODE_PARAMS np{};
        np.func = (CUfunction) cn.func;
        np.gridDimX = cn.gx; np.gridDimY = cn.gy; np.gridDimZ = cn.gz;
        np.blockDimX = cn.bx; np.blockDimY = cn.by; np.blockDimZ = cn.bz;
        np.sharedMemBytes = cn.shm;
        np.kernelParams = cn.argp.data();
        np.extra = nullptr;
        if (cgdrv().set((CUgraphExec) gl.exec, (CUgraphNode) cn.node, &np) != CUDA_SUCCESS) {
            (void) cudaGetLastError();
            ++st_.spec_graph_repatch_failures;
            return false;
        }
        moved_any = true;
    }
    if (moved_any) ++st_.spec_graph_repatches;   // one per LAYER whose parameters actually moved
    return true;
#endif
}

bool CompositionHook::launch_spec_graph_layer(int ki, int layer, cudaStream_t s) {
    if (ki < 0 || ki >= (int) spec_keys_.size()) return false;
    SpecGraphKey& k = spec_keys_[(size_t) ki];
    if (layer < 0 || layer >= (int) k.layer.size()) return false;
    GraphLayer& gl = k.layer[(size_t) layer];
    if (!gl.exec || gl.bad) return false;
    if (gl.shape != win_shape_) return false;
    if (!patch_spec_graph_layer(k, gl, layer, (int) rows_.size())) {
        gl.bad = true;
        return false;
    }
    if (cudaGraphLaunch(gl.exec, s) != cudaSuccess) {
        (void) cudaGetLastError();
        gl.bad = true;
        return false;
    }
    ++st_.spec_graph_replays;
    return true;
}

// close() only.  The edit tables name this hook's window buffers and the streams' staging, so the spec graphs
// go before the streams and the buffers they read, exactly like destroy_graphs.
void CompositionHook::destroy_spec_graphs() {
    st_.spec_graph_active_keys_at_close = (int64_t) spec_keys_.size();
    for (SpecGraphKey& k : spec_keys_) {
        for (GraphLayer& gl : k.layer) {
            if (gl.exec) { cudaGraphExecDestroy(gl.exec); gl.exec = nullptr; }
            if (gl.graph) { cudaGraphDestroy(gl.graph); gl.graph = nullptr; }
            gl.nodes.clear();
        }
        k.layer.clear();
        k.valid = false;
    }
    spec_keys_.clear();
    win_spec_graph_ok_ = false;
    win_spec_key_ = -1;
    win_spec_c_ = 0;
    win_row_group_.clear();
    win_group_stream_.clear();
}

// ============================================================================ v0.4.0 M15 (D3)
// Solo 1-thread SM-wait whole-step conditional CUDA graph (HG_WS_SM_WAIT, auto ON when >= 85% resident).
// Zero worker threads, zero mutexes/CVs, zero driver batch-memop nodes.

namespace {
inline void ws_cpu_pause() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#endif
}
}  // namespace

int64_t CompositionHook::whole_step_active_keys() const {
    int64_t n = 0;
    for (const WsGraphKey& k : ws_keys_) if (k.valid) ++n;
    return n;
}

void CompositionHook::destroy_ws_graphs() {
    st_.ws_active_keys_at_close = whole_step_active_keys();
    for (WsGraphKey& k : ws_keys_) {
        if (k.exec) { cudaGraphExecDestroy(k.exec); k.exec = nullptr; }
        if (k.graph) { cudaGraphDestroy(k.graph); k.graph = nullptr; }
        k.layer_nodes.clear();
        k.valid = false;
    }
    ws_keys_.clear();
}

void CompositionHook::invalidate_ws_sigs() {
    for (WsGraphKey& k : ws_keys_) k.last_sig = 0;
}

int CompositionHook::ws_shape(int t) const {
    const int base = graph_shape(t);
    if (base < 0) return -1;
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](uint64_t v) {
        for (int i = 0; i < 8; ++i) { h ^= (v >> (i * 8)) & 0xffull; h *= 1099511628211ull; }
    };
    mix((uint64_t) base);
    mix(taps_on_ ? 1ull : 0ull);
    mix((uint64_t) tap_layers_.size());
    mix((uint64_t) tap_ref_mode_);
    mix(dec_fast_ ? 1ull : 0ull);
    mix(had_gu_any_ ? 1ull : 0ull);
    mix(basin_graph_host_ ? 1ull : 0ull);
    mix((lora_ && lora_->active()) ? 1ull : 0ull);
    if (loop_adapter_ && loop_adapter_->active()) {
        mix(1ull);
        mix((uint64_t) loop_adapter_->num_passes());
        mix(win_all_bypass_ ? 1ull : 0ull);
    }
    return (int) (h & 0x7fffffffull);
}

uint64_t CompositionHook::ws_sig(int t, int c, const std::vector<int64_t>& group_streams) const {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](uint64_t v) {
        for (int i = 0; i < 8; ++i) { h ^= (v >> (i * 8)) & 0xffull; h *= 1099511628211ull; }
    };
    mix((uint64_t) t);
    mix((uint64_t) c);
    for (int g = 0; g < c; ++g) {
        const int64_t sid = group_streams[(size_t) g];
        auto it = sm().find(sid);
        if (it == sm().end()) return 0;
        mix((uint64_t) sid);
        const StreamCtx& ctx = it->second;
        mix((uint64_t) (uintptr_t) ctx.ple.hist);
        mix((uint64_t) (uintptr_t) ctx.gdn_state_f32);
        mix((uint64_t) (uintptr_t) ctx.gdn_state_bf16);
        mix((uint64_t) (uintptr_t) ctx.handle.gdn_state);
        mix((uint64_t) (uintptr_t) ctx.handle.gdn_conv);
        for (const auto& qs : ctx.qsa) {
            mix((uint64_t) (uintptr_t) qs.page_table);
            mix((uint64_t) (uintptr_t) qs.idx_tail);
            mix((uint64_t) (uintptr_t) qs.idx_dead);
            mix((uint64_t) (uintptr_t) qs.idx_pooled);
            mix((uint64_t) (uintptr_t) qs.idx_block_pos);
            mix((uint64_t) qs.max_cells);
        }
    }
    mix(route_prior_ > 0.0f ? 1ull : 0ull);
    mix(taps_on_ ? 1ull : 0ull);
    mix((lora_ && lora_->active()) ? 1ull : 0ull);
    if (loop_adapter_ && loop_adapter_->active()) {
        mix(1ull);
        mix((uint64_t) loop_adapter_->num_passes());
        mix(win_all_bypass_ ? 1ull : 0ull);
    }
    return h | 1ull;
}

int CompositionHook::ws_find_or_new_key(int t, int c, int shape, const std::vector<int>& row_group) {
    for (size_t i = 0; i < ws_keys_.size(); ++i) {
        const WsGraphKey& k = ws_keys_[i];
        if (k.spec != win_spec_ || k.t != t || k.c != c || k.shape != shape) continue;
        bool same = true;
        for (int r = 0; r < t && same; ++r) {
            if (k.group[(size_t) r] != (int8_t) row_group[(size_t) r]) same = false;
            if (k.spec_flags[(size_t) r] != (int8_t) (rows_[(size_t) r].speculative ? 1 : 0)) same = false;
        }
        if (same) return (int) i;
    }
    if ((int) ws_keys_.size() >= kWsGraphMaxKeys) return -1;
    WsGraphKey k;
    k.spec = win_spec_;
    k.t = t;
    k.c = c;
    k.shape = shape;
    k.group.resize((size_t) t);
    k.spec_flags.resize((size_t) t);
    for (int r = 0; r < t; ++r) {
        k.group[(size_t) r] = (int8_t) row_group[(size_t) r];
        k.spec_flags[(size_t) r] = (int8_t) (rows_[(size_t) r].speculative ? 1 : 0);
    }
    k.layer_nodes.resize((size_t) n_visits_);
    ws_keys_.push_back(std::move(k));
    return (int) ws_keys_.size() - 1;
}

bool CompositionHook::ws_dyn_for_layer(int layer, int c, const std::vector<int64_t>& group_streams,
                                       std::vector<void*>& dyn) const {
    if (c != 1 || (int) group_streams.size() != c) return false;
    dyn.assign((size_t) c * kDynSlots, nullptr);
    auto it = sm().find(group_streams[0]);
    if (it == sm().end()) return false;
    void* s_[kDynSlots];
    dyn_slots(dyn_for(layer, it->second), s_);
    for (int slot = 0; slot < kDynSlots; ++slot)
        dyn[(size_t) slot] = s_[slot];
    return true;
}

bool CompositionHook::ws_capture_key(int ki, const std::vector<int64_t>& group_streams, cudaStream_t s) {
#if (!defined(__linux__) && !defined(_WIN32)) || !defined(CUDART_VERSION) || CUDART_VERSION < 12040
    (void) ki; (void) group_streams; (void) s;
    return false;
#else
    if (!ws_sm_wait_ || !cgdrv().ok()) return false;
    if (ki < 0 || ki >= (int) ws_keys_.size()) return false;
    WsGraphKey& k = ws_keys_[(size_t) ki];
    const sc::ModelGeometry& g = model_->geometry();
    const int V = (int) n_visits_;
    const int n = k.t;
    const int64_t N = g.n_embd, NFF_EXP = g.n_ff, NFF_SH = g.n_ff_shexp, K = topk_, NE = g.n_expert, HC = g.hc;
    if (V <= 0) return false;

    cudaGraph_t master = nullptr;
    if (cudaGraphCreate(&master, 0) != cudaSuccess || !master) {
        (void) cudaGetLastError();
        err_ = "ws_capture: cudaGraphCreate failed";
        return false;
    }
    auto drop = [&]() {
        if (master) { cudaGraphDestroy(master); master = nullptr; }
        for (auto& v : k.layer_nodes) v.clear();
    };
    k.layer_nodes.assign((size_t) V, {});

    std::unordered_set<cudaGraphNode_t> seen_nodes;
    std::vector<cudaGraphNode_t> prev_deps;

    const auto& lay = sk::cpu::expert_layout();
    const uint64_t cache_base_addr = (uint64_t) (uintptr_t) model_->experts().device_slot(0);
    static const bool dec_batch_c = env_on("STRATA_DEC_BATCH", true);
    static const bool no_multi_gr = env_on("STRATA_NO_MULTI_GR", false);
    const bool fused_hits = m7a_fused_hits_eligible(m7a_fast_combine_, dec_fast_, true, 1, dec_batch_c, n) &&
                            sk::native_moe_combine_enabled() &&
                            sk::native_moe_combine_hits_supported(parts_dev_, shared_, bo_, N, K, n);
    int32_t* cnt = plan_dev_;
    int32_t* gs = plan_dev_ + 4;
    int32_t* dst = plan_dev_ + 4 + (sink_.cap + 1);
    int32_t* tok = dst + sink_.cap;
    unsigned long long* gp = (unsigned long long*) (plan_dev_ + ptr_off_);

    auto get_stream_deps = [&](std::vector<cudaGraphNode_t>& out) -> bool {
        out.clear();
        cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
        const cudaGraphNode_t* deps = nullptr;
        size_t ndep = 0;
#if CUDART_VERSION >= 13000
        if (cudaStreamGetCaptureInfo(s, &cst, nullptr, nullptr, &deps, nullptr, &ndep) != cudaSuccess) return false;
#else
        if (cudaStreamGetCaptureInfo_v2(s, &cst, nullptr, nullptr, &deps, &ndep) != cudaSuccess) return false;
#endif
        if (deps && ndep > 0) out.assign(deps, deps + ndep);
        return true;
    };

    for (int l = 0; l < V; ++l) {
        const int64_t phys = visit_phys_[(size_t) l];
        const std::string tag = "ws_capture T=" + std::to_string(n) + " visit " + std::to_string(l) +
                                " (phys " + std::to_string(phys) + ")";
        const std::string bp = "blk." + std::to_string(phys) + ".";
        const sc::WeightRef* wgi = model_->weights().find((bp + "ffn_gate_inp_shexp.weight").c_str());
        const sc::WeightRef* wsg = model_->weights().find((bp + "ffn_gate_shexp.weight").c_str());
        const sc::WeightRef* wsu = model_->weights().find((bp + "ffn_up_shexp.weight").c_str());
        const sc::WeightRef* wsd = model_->weights().find((bp + "ffn_down_shexp.weight").c_str());
        if (!wgi || !wsg || !wsu || !wsd || !wsg->native_data || !wsu->native_data || !wsd->native_data) {
            drop(); err_ = tag + ": shared expert native weights missing"; return false;
        }
        sk::NativeSharedWeights nsw;
        nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
        nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
        nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
        nsw.q8_1 = xq_;

        const auto& fmt = lay.fmt[(size_t) phys];
        sk::NativeExpertLayout exp_L = sk::native_expert_layout(fmt.gu_type, fmt.d_type, N, NFF_EXP);
        if (fmt.had_d) { exp_L.had_block = fmt.had_block; exp_L.d_signs = had_sh_; }

        cudaGraphConditionalHandle cond_h = 0;
        if (cudaGraphConditionalHandleCreate(&cond_h, master, 0, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            drop(); err_ = tag + ": conditional handle create failed"; return false;
        }

        const cudaError_t beg_a = cudaStreamBeginCaptureToGraph(
            s, master, prev_deps.empty() ? nullptr : prev_deps.data(), nullptr, prev_deps.size(),
            cudaStreamCaptureModeThreadLocal);
        if (beg_a != cudaSuccess) {
            (void) cudaGetLastError();
            drop(); err_ = tag + ": begin capture SegA failed (" + cudaGetErrorString(beg_a) + ")"; return false;
        }
        bool seg_a_ok = true;
        std::string seg_a_err;
        execute_pre_body(l, s, h_ws_ids_ + (size_t) l * (size_t) MT_ * (size_t) K);
        if (failed_) {
            seg_a_ok = false;
            seg_a_err = err_;
        } else {
            try {
                // D3: fork shared expert onto sh_stream_ so it runs concurrently on spare SMs alongside
                // dev_hit_plan_and_signal + quantize_q8_1_rows + native_expert_grouped.
                if (cudaEventRecord(ev_sh_fork_, s) != cudaSuccess ||
                    cudaStreamWaitEvent(sh_stream_, ev_sh_fork_, 0) != cudaSuccess) {
                    throw std::runtime_error("ev_sh_fork failed");
                }
                const bool has_sh_lora = (lora_ && lora_->active() && lora_->has_shared_expert(phys) &&
                                          win_lora_ids_dev_ && lora_sh_tmp_dev_);
                if (has_sh_lora) {
                    static const bool fused_swiglu_q81 = [] {
                        const char* v = std::getenv("STRATA_FUSED_SWIGLU_Q81");
                        return v == nullptr || std::atoi(v) != 0;
                    }();
                    const int32_t* row_lora_v = win_lora_ids_dev_ + (size_t) l * (size_t) MT_;
                    const int stride = (int) lora_->dense_adapter_stride();
                    const bool fused_lora = hg_lora_fused_on();
                    sk::native_quantize_q8_1(mixed_, xq_, (int) N, n, (void*) sh_stream_);
                    sk::native_mmvq(wsg->native_type, wsg->native_data, xq_, sh_gate_, (int) N, (int) NFF_SH, n, (void*) sh_stream_);
                    sk::native_mmvq(wsu->native_type, wsu->native_data, xq_, sh_up_, (int) N, (int) NFF_SH, n, (void*) sh_stream_);
                    lora_k::LoraDenseTarget sh_tgts[2];
                    int sh_nt = 0;
                    if (lora_->has_dense(phys, LoraTarget::kShGate))
                        sh_tgts[sh_nt++] = { sh_gate_, (int) NFF_SH, (int) (phys * (int64_t) LoraTarget::kDenseCount + (int64_t) LoraTarget::kShGate) };
                    if (lora_->has_dense(phys, LoraTarget::kShUp))
                        sh_tgts[sh_nt++] = { sh_up_, (int) NFF_SH, (int) (phys * (int64_t) LoraTarget::kDenseCount + (int64_t) LoraTarget::kShUp) };
                    if (sh_nt > 0 && !lora_k::dense_multi_add_f32(mixed_, lora_sh_tmp_dev_, lora_->dense_descs_dev(),
                                                                  row_lora_v, n, (int) N, lora_->max_rank(), stride,
                                                                  sh_tgts, sh_nt, (void*) sh_stream_, fused_lora)) {
                        throw std::runtime_error("shared gate/up LoRA failed");
                    }
                    if (fused_swiglu_q81) {
                        sk::native_swiglu_quantize_q8_1(sh_gate_, sh_up_, xq_, (int) NFF_SH, n, (void*) sh_stream_);
                        if (lora_->has_dense(phys, LoraTarget::kShDown)) {
                            if (!lora_k::swiglu_pair_f32(sh_gate_, sh_up_, sh_gate_, n, (int) NFF_SH, (void*) sh_stream_))
                                throw std::runtime_error("shared swiglu failed");
                        }
                    } else {
                        if (!lora_k::swiglu_pair_f32(sh_gate_, sh_up_, sh_gate_, n, (int) NFF_SH, (void*) sh_stream_))
                            throw std::runtime_error("shared swiglu failed");
                        sk::native_quantize_q8_1(sh_gate_, xq_, (int) NFF_SH, n, (void*) sh_stream_);
                    }
                    sk::native_mmvq(wsd->native_type, wsd->native_data, xq_, shared_, (int) NFF_SH, (int) N, n, (void*) sh_stream_);
                    if (lora_->has_dense(phys, LoraTarget::kShDown)) {
                        const int toff = (int) (phys * (int64_t) LoraTarget::kDenseCount + (int64_t) LoraTarget::kShDown);
                        if (!lora_k::dense_add_f32(sh_gate_, shared_, lora_sh_tmp_dev_, lora_->dense_descs_dev(),
                                                   row_lora_v, n, (int) NFF_SH, (int) N, lora_->max_rank(),
                                                   stride, toff, (void*) sh_stream_, fused_lora))
                            throw std::runtime_error("shared down LoRA failed");
                    }
                    if (n > 1)
                        sk::bf16_gemv_fp32_mmvf_multi(mixed_, N, (const uint16_t*) wgi->data, sh_g_, 1, N, 1, n, (void*) sh_stream_);
                    else
                        sk::bf16_gemv_fp32_mmvf(mixed_, (const uint16_t*) wgi->data, sh_g_, (int) N, 1, (void*) sh_stream_);
                    if (!lora_k::sigmoid_scale_rows_f32(shared_, sh_g_, n, (int) N, (void*) sh_stream_))
                        throw std::runtime_error("shared sigmoid scale failed");
                } else {
                    sk::shared_expert_multi(n, mixed_, nullptr, nsw, (const uint16_t*) wgi->data,
                                            sh_gate_, sh_up_, sh_g_, shared_, N, NFF_SH, (void*) sh_stream_, nullptr, 0);
                }
                if (cudaEventRecord(ev_sh_join_, sh_stream_) != cudaSuccess) {
                    throw std::runtime_error("ev_sh_join record failed");
                }
                DevHitPlanParams dhp{};
                dhp.ids_dev = ids_dev_;
                dhp.res_layer_dev = res_dev_ + (size_t) phys * (size_t) NE;
                dhp.cache_base_addr = cache_base_addr;
                dhp.slot_off_dev = slot_off_dev_;
                dhp.n_tok = n;
                dhp.K = (int) K;
                dhp.n_expert = (int) NE;
                dhp.cap = (int) sink_.cap;
                dhp.plan_dev = plan_dev_;
                dhp.ptr_off = (int) ptr_off_;
                dhp.all_hit_flag_dev = nullptr;
                dhp.stream = (void*) s;
                if (!build_dev_hit_plan_and_signal_cuda(dhp, (uint64_t) cond_h, d_ws_doorbell_ + l, nullptr)) {
                    seg_a_ok = false;
                    seg_a_err = tag + ": build_dev_hit_plan_and_signal_cuda unavailable";
                } else {
                    const float* xsrc = mixed_;
                    if (fmt.had_gu && had_gu_any_) {
                        sk::hadamard_rows(mixed_, nat_xr_win_, n, N, fmt.had_block, had_sx_, s);
                        xsrc = nat_xr_win_;
                    }
                    sk::quantize_q8_1_rows(xsrc, n, N, nat_xq_win_, (void*) s);
                    sk::native_expert_grouped(exp_L, gp, gs, cnt, dst, tok, sink_.cap, sink_.cap,
                                              nat_xq_win_, hit_scratch_, hit_out_, (void*) s, 0);
                    if (cudaStreamWaitEvent(s, ev_sh_join_, 0) != cudaSuccess) {
                        throw std::runtime_error("ev_sh_join wait failed");
                    }
                }
            } catch (const std::exception& e) {
                seg_a_ok = false;
                seg_a_err = tag + ": " + e.what();
            }
        }
        std::vector<cudaGraphNode_t> seg_a_deps;
        if (seg_a_ok && !get_stream_deps(seg_a_deps)) {
            seg_a_ok = false;
            seg_a_err = tag + ": get_stream_deps failed";
        }
        cudaGraph_t cap_out = nullptr;
        const cudaError_t end_a = cudaStreamEndCapture(s, &cap_out);
        if (!seg_a_ok) {
            drop(); err_ = seg_a_err; return false;
        }
        if (end_a != cudaSuccess || cap_out != master) {
            (void) cudaGetLastError();
            drop(); err_ = tag + ": end capture SegA failed (" + cudaGetErrorString(end_a) + ")";
            failed_ = true;
            return false;
        }

        size_t nn = 0;
        if (cudaGraphGetNodes(master, nullptr, &nn) != cudaSuccess) {
            drop(); err_ = tag + ": cudaGraphGetNodes failed"; return false;
        }
        std::vector<cudaGraphNode_t> all_nodes(nn);
        if (nn && cudaGraphGetNodes(master, all_nodes.data(), &nn) != cudaSuccess) {
            drop(); err_ = tag + ": cudaGraphGetNodes read failed"; return false;
        }
        std::vector<void*> dyn;
        if (!ws_dyn_for_layer(l, k.c, group_streams, dyn)) {
            drop(); err_ = tag + ": distinct-stream dyn table unusable"; return false;
        }
        for (size_t a = 0; a < dyn.size(); ++a) {
            const int slot = (int) (a % (size_t) kDynSlots);
            if (dyn_slot_is_value(slot)) {
                if ((uintptr_t) dyn[a] >= 0x100000ull) { drop(); err_ = tag + ": value slot looks like addr"; return false; }
                continue;
            }
            if (!dyn[a]) continue;
            if ((uintptr_t) dyn[a] < 0x100000ull) { drop(); err_ = tag + ": ptr slot < 0x100000"; return false; }
        }
        for (cudaGraphNode_t nd : all_nodes) {
            if (!seen_nodes.insert(nd).second) continue;
            cudaGraphNodeType ty = cudaGraphNodeTypeKernel;
            if (cudaGraphNodeGetType(nd, &ty) != cudaSuccess || ty != cudaGraphNodeTypeKernel) continue;
            CUDA_KERNEL_NODE_PARAMS np{};
            if (cgdrv().get((CUgraphNode) nd, &np) != CUDA_SUCCESS) { drop(); err_ = tag + ": node params unreadable"; return false; }
            if (np.extra) { drop(); err_ = tag + ": node uses extra[]"; return false; }
            GraphNode cn;
            cn.node = nd;
            cn.func = (void*) np.func;
            cn.gx = np.gridDimX; cn.gy = np.gridDimY; cn.gz = np.gridDimZ;
            cn.bx = np.blockDimX; cn.by = np.blockDimY; cn.bz = np.blockDimZ; cn.shm = np.sharedMemBytes;
            for (size_t pi = 0;; ++pi) {
                size_t poff = 0, psz = 0;
                if (cgdrv().info((CUfunction) np.func, pi, &poff, &psz) != CUDA_SUCCESS) break;
                (void) poff;
                if (!np.kernelParams || !np.kernelParams[pi]) { drop(); err_ = tag + ": param storage missing"; return false; }
                std::vector<char> buf(psz);
                std::memcpy(buf.data(), np.kernelParams[pi], psz);
                for (size_t off = 0; off + 8 <= psz; off += 8) {
                    void* v = nullptr;
                    std::memcpy(&v, buf.data() + off, 8);
                    if (!v) continue;
                    for (size_t di = 0; di < dyn.size(); ++di) {
                        if (!dyn[di]) continue;
                        if (dyn_slot_is_value((int) (di % (size_t) kDynSlots))) {
                            if (psz != 8 || (uintptr_t) dyn[di] >= 0x100000ull) continue;
                        }
                        if (v == dyn[di]) {
                            GraphNode::Edit ed;
                            ed.param = (int) pi; ed.off = off; ed.slot = (int) di;
                            cn.edit.push_back(ed);
                            break;
                        }
                    }
                }
                cn.arg.push_back(std::move(buf));
            }
            if (cn.edit.empty()) continue;
            for (auto& buf : cn.arg) cn.argp.push_back(buf.data());
            k.layer_nodes[(size_t) l].push_back(std::move(cn));
        }

        // D3: conditional node depends directly on seg_a_deps (zero top-level wait node).
        // 1-thread SM wait-and-reset executes strictly inside THEN (miss branch); ELSE has zero wait nodes.
        cudaGraphNodeParams cnp{};
        cnp.type = cudaGraphNodeTypeConditional;
        cnp.conditional.handle = cond_h;
        cnp.conditional.type = cudaGraphCondTypeIf;
        cnp.conditional.size = 2;
        cudaGraphNode_t cond_node = nullptr;
#if CUDART_VERSION >= 13000
        const cudaError_t crc = cudaGraphAddNode(
            &cond_node, master, seg_a_deps.empty() ? nullptr : seg_a_deps.data(), nullptr, seg_a_deps.size(), &cnp);
#else
        const cudaError_t crc = cudaGraphAddNode(
            &cond_node, master, seg_a_deps.empty() ? nullptr : seg_a_deps.data(), seg_a_deps.size(), &cnp);
#endif
        if (crc != cudaSuccess || !cond_node || !cnp.conditional.phGraph_out[0] || !cnp.conditional.phGraph_out[1]) {
            (void) cudaGetLastError();
            drop(); err_ = tag + ": cudaGraphAddNode(Conditional size=2) failed (" + cudaGetErrorString(crc) + ")";
            return false;
        }
        seen_nodes.insert(cond_node);

        // THEN branch (cond != 0: has misses -> ws_wait_and_reset_cuda -> copy_rows_from_mapped -> combine).
        {
            cudaGraph_t then_g = cnp.conditional.phGraph_out[0];
            const cudaError_t beg_t = cudaStreamBeginCaptureToGraph(
                s, then_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
            if (beg_t != cudaSuccess) {
                (void) cudaGetLastError();
                drop(); err_ = tag + ": begin capture THEN failed"; return false;
            }
            bool ok_t = true;
            std::string err_t;
            try {
                ws_wait_and_reset_cuda(d_ws_reply_ + l, (void*) s);
                sk::copy_rows_from_mapped(parts_dev_, y_miss_dev_, (int64_t) n * K, N, dst, cnt + 1, (void*) s);
                if (fused_hits) {
                    sk::native_moe_combine_multi_hits_added(parts_dev_, hit_out_, dst, cnt + 1, w_dev_, shared_,
                                                            bo_, N, K, n, (void*) s);
                } else {
                    sk::moe_hit_add(parts_dev_, hit_out_, dst, cnt + 1, sink_.cap, N, (void*) s);
                    if (dec_batch_c && n > 1 && sk::native_moe_combine_enabled())
                        sk::native_moe_combine_multi(parts_dev_, w_dev_, shared_, bo_, N, K, n, (void*) s);
                    else
                        for (int r = 0; r < n; ++r)
                            sk::native_moe_combine(parts_dev_ + (size_t) r * K * N, w_dev_ + r * K,
                                                   shared_ + (size_t) r * N, bo_ + (size_t) r * N, N, K, (void*) s);
                }
            } catch (const std::exception& e) { ok_t = false; err_t = e.what(); }
            cudaGraph_t out_t = nullptr;
            const cudaError_t end_t = cudaStreamEndCapture(s, &out_t);
            if (!ok_t || end_t != cudaSuccess || out_t != then_g) {
                (void) cudaGetLastError();
                drop(); err_ = tag + ": capture THEN failed" + (err_t.empty() ? "" : (": " + err_t));
                if (end_t != cudaSuccess) failed_ = true;
                return false;
            }
        }

        // ELSE branch (cond == 0: all-hit -> zero wait nodes, direct native_moe_combine_multi(hit_out_)).
        {
            cudaGraph_t else_g = cnp.conditional.phGraph_out[1];
            const cudaError_t beg_e = cudaStreamBeginCaptureToGraph(
                s, else_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
            if (beg_e != cudaSuccess) {
                (void) cudaGetLastError();
                drop(); err_ = tag + ": begin capture ELSE failed"; return false;
            }
            bool ok_e = true;
            std::string err_e;
            try {
                if (sk::native_moe_combine_enabled())
                    sk::native_moe_combine_multi(hit_out_, w_dev_, shared_, bo_, N, K, n, (void*) s);
                else
                    for (int r = 0; r < n; ++r)
                        sk::native_moe_combine(hit_out_ + (size_t) r * K * N, w_dev_ + r * K,
                                               shared_ + (size_t) r * N, bo_ + (size_t) r * N, N, K, (void*) s);
            } catch (const std::exception& e) { ok_e = false; err_e = e.what(); }
            cudaGraph_t out_e = nullptr;
            const cudaError_t end_e = cudaStreamEndCapture(s, &out_e);
            if (!ok_e || end_e != cudaSuccess || out_e != else_g) {
                (void) cudaGetLastError();
                drop(); err_ = tag + ": capture ELSE failed" + (err_e.empty() ? "" : (": " + err_e));
                if (end_e != cudaSuccess) failed_ = true;
                return false;
            }
        }

        // Segment B: optional MoE LoRA accumulation + optional DFlash2 tap + last-visit residual + done signal.
        const bool has_moe_lora = (lora_ && lora_->active() && lora_->has_moe(phys) && moe_lora_out_dev_ != nullptr);
        const int tap_s = (taps_on_ && l < (int) tap_slot_.size()) ? tap_slot_[(size_t) l] : -1;
        const bool need_seg_b = has_moe_lora || (tap_s >= 0) || (l == V - 1);
        if (need_seg_b) {
            const cudaError_t beg_b = cudaStreamBeginCaptureToGraph(
                s, master, &cond_node, nullptr, 1, cudaStreamCaptureModeThreadLocal);
            if (beg_b != cudaSuccess) {
                (void) cudaGetLastError();
                drop(); err_ = tag + ": begin capture SegB failed"; return false;
            }
            bool ok_b = true;
            std::string err_b;
            try {
                if (has_moe_lora) {
                    sk::add_inplace(bo_, moe_lora_out_dev_, (int64_t) n * N, (void*) s);
                }
                if (tap_s >= 0) {
                    const int64_t nt = (int64_t) tap_layers_.size();
                    sk::df2_tap_gr(R_, HC * N, bo_, N, inj2_, HC, tap_dev_ + (size_t) tap_s * N, nt * N,
                                   n, N, (int) HC, (void*) s);
                }
                if (l == V - 1) {
                    if (!g.has_hyper_connections()) {
                        sk::add_inplace(R_, bo_, (int64_t) n * N, (void*) s);
                    } else if (dec_batch_c && !no_multi_gr) {
                        sk::gr_write_multi(R_, bo_, inj2_, sk::GrShapes{N, g.hc, g.hc_lr}, R_, n, (void*) s);
                    } else {
                        for (int r = 0; r < n; ++r)
                            sk::gr_write(R_ + (size_t) r * HC * N, bo_ + (size_t) r * N, inj2_ + (size_t) r * HC,
                                         sk::GrShapes{N, g.hc, g.hc_lr}, R_ + (size_t) r * HC * N, (void*) s);
                    }
                    ws_signal_done_cuda(d_ws_doorbell_ + V, (void*) s);
                }
            } catch (const std::exception& e) { ok_b = false; err_b = e.what(); }
            if (ok_b && !get_stream_deps(prev_deps)) { ok_b = false; err_b = "get_stream_deps SegB"; }
            cudaGraph_t out_b = nullptr;
            const cudaError_t end_b = cudaStreamEndCapture(s, &out_b);
            if (!ok_b || end_b != cudaSuccess || out_b != master) {
                (void) cudaGetLastError();
                drop(); err_ = tag + ": capture SegB failed" + (err_b.empty() ? "" : (": " + err_b));
                if (end_b != cudaSuccess) failed_ = true;
                return false;
            }
            size_t nb = 0;
            if (cudaGraphGetNodes(master, nullptr, &nb) == cudaSuccess && nb > 0) {
                std::vector<cudaGraphNode_t> bnodes(nb);
                if (cudaGraphGetNodes(master, bnodes.data(), &nb) == cudaSuccess)
                    for (cudaGraphNode_t nd : bnodes) seen_nodes.insert(nd);
            }
        } else {
            prev_deps.assign(1, cond_node);
        }
    }

    const cudaError_t irc = cudaGraphInstantiate(&k.exec, master, 0ULL);
    if (irc != cudaSuccess || !k.exec) {
        (void) cudaGetLastError();
        drop();
        err_ = "ws_capture T=" + std::to_string(n) + ": cudaGraphInstantiate failed (" + cudaGetErrorString(irc) + ")";
        return false;
    }
    k.graph = master;
    k.valid = true;
    k.last_sig = 0;
    ++st_.ws_captures;
    return true;
#endif
}

bool CompositionHook::ws_patch_key(WsGraphKey& k, const std::vector<int64_t>& group_streams) {
#if !defined(__linux__) && !defined(_WIN32)
    (void) k; (void) group_streams;
    return false;
#else
    const int V = (int) n_visits_;
    if ((int) k.layer_nodes.size() != V) return false;
    std::vector<void*> dyn;
    bool moved_any = false;
    for (int l = 0; l < V; ++l) {
        auto& nodes = k.layer_nodes[(size_t) l];
        if (nodes.empty()) continue;
        if (!ws_dyn_for_layer(l, k.c, group_streams, dyn)) {
            ++st_.ws_repatch_failures;
            return false;
        }
        const size_t nslots = dyn.size();
        for (GraphNode& cn : nodes) {
            bool moved = false;
            for (const auto& ed : cn.edit) {
                if (ed.param < 0 || (size_t) ed.param >= cn.arg.size() || ed.off + 8 > cn.arg[(size_t) ed.param].size() ||
                    ed.slot < 0 || (size_t) ed.slot >= nslots) {
                    ++st_.ws_repatch_failures;
                    return false;
                }
                void* cur = nullptr;
                std::memcpy(&cur, cn.arg[(size_t) ed.param].data() + ed.off, 8);
                void* want = dyn[(size_t) ed.slot];
                if (dyn_slot_is_value(ed.slot % kDynSlots)) {
                    if ((uintptr_t) want == 0 || (uintptr_t) want >= 0x100000ull) {
                        ++st_.ws_repatch_failures;
                        return false;
                    }
                } else {
                    if (!want && cur) { ++st_.ws_repatch_failures; return false; }
                    if (want && (uintptr_t) want < 0x100000ull) { ++st_.ws_repatch_failures; return false; }
                }
                if (cur == want) continue;
                std::memcpy(cn.arg[(size_t) ed.param].data() + ed.off, &want, 8);
                moved = true;
            }
            if (!moved) continue;
            CUDA_KERNEL_NODE_PARAMS np{};
            np.func = (CUfunction) cn.func;
            np.gridDimX = cn.gx; np.gridDimY = cn.gy; np.gridDimZ = cn.gz;
            np.blockDimX = cn.bx; np.blockDimY = cn.by; np.blockDimZ = cn.bz;
            np.sharedMemBytes = cn.shm;
            np.kernelParams = cn.argp.data();
            np.extra = nullptr;
            if (cgdrv().set((CUgraphExec) k.exec, (CUgraphNode) cn.node, &np) != CUDA_SUCCESS) {
                (void) cudaGetLastError();
                ++st_.ws_repatch_failures;
                return false;
            }
            moved_any = true;
        }
    }
    if (moved_any) ++st_.ws_repatches;
    return true;
#endif
}

bool CompositionHook::try_run_whole_step(cudaStream_t s, double& ms_out, bool& ran_out, std::string& err) {
    ran_out = false;
    ms_out = 0.0;
    if (loop_adapter_ && loop_adapter_->active()) return true;
    if (!whole_step_graph_ || !ws_sm_wait_) return true;
    if (!open_ || failed_) { if (failed_) { err = err_; return false; } return true; }
    const int n = (int) rows_.size();
    const int max_t = std::min<int>((int) MT_, kWsGraphMaxT);
    if (n < 1 || n > max_t) return true;
    if (!dec_graph_ || !idx_lazy_gather_ || !dec_fast_) return true;
    if (!cfg_.use_hits || res_.empty() || disp_.pcie_num > 0) return true;
    if (!res_dev_ || !slot_off_dev_ || !d_ws_doorbell_ || !d_ws_reply_ || !h_ws_ids_ || !y_miss_dev_) return true;
    const sc::ModelGeometry& g = model_->geometry();
    if (taps_on_ && (!g.has_hyper_connections() || tap_ref_mode_ != 0)) return true;
#if (!defined(__linux__) && !defined(_WIN32)) || !defined(CUDART_VERSION) || CUDART_VERSION < 12040
    (void) s;
    return true;
#else
    if (!cgdrv().ok()) return true;

    std::vector<int> row_group((size_t) n, 0);
    std::vector<int64_t> group_streams;
    for (int r = 0; r < n; ++r) {
        const int64_t sid = rows_[(size_t) r].stream_id;
        if (sm().find(sid) == sm().end()) return true;
        int gi = -1;
        for (size_t q = 0; q < group_streams.size(); ++q)
            if (group_streams[q] == sid) { gi = (int) q; break; }
        if (gi < 0) { gi = (int) group_streams.size(); group_streams.push_back(sid); }
        row_group[(size_t) r] = gi;
    }
    const int c = (int) group_streams.size();
    if (c != 1) return true;   // D3: strictly solo C=1 (!pingpong) only
    if (!win_spec_ && n != 1) return true;
    if (win_spec_ && (!spec_graph_ || c > kSpecGraphMaxC)) return true;

    const int sh = ws_shape(n);
    const uint64_t sig = ws_sig(n, c, group_streams);
    if (sh < 0 || sig == 0) return true;

    const int ki = ws_find_or_new_key(n, c, sh, row_group);
    if (ki < 0) { ++st_.ws_fallbacks; return true; }
    WsGraphKey& k = ws_keys_[(size_t) ki];
    if (k.bad) { ++st_.ws_fallbacks; return true; }

    if (!k.valid) {
        if (!ws_capture_key(ki, group_streams, s)) {
            k.bad = true;
            if (!ws_logged_) {
                ws_logged_ = true;
                std::fprintf(stderr, "hydragen v2 whole_step_graph: capture failed T=%d: %s (fallback to shipped path)\n",
                             n, err_.c_str());
            }
            if (failed_) { err = err_; return false; }
            if (hg_query_take(cudaStreamQuery(s)) == cudaErrorStreamCaptureInvalidated) {
                failed_ = true;
                err_ = "whole_step_graph capture invalidated the stream";
                err = err_;
                return false;
            }
            err_.clear();
            ++st_.ws_fallbacks;
            return true;
        }
    }

    if (k.last_sig != sig) {
        if (!ws_patch_key(k, group_streams)) {
            k.bad = true;
            ++st_.ws_fallbacks;
            return true;
        }
        k.last_sig = sig;
    }

    const int V = (int) n_visits_;
    const int64_t K = topk_, NE = g.n_expert;
    const bool invariant_pool = (win_spec_ && !cfg_.gdn_bf16) || cfg_.spec_invariant_pool;

    std::memset(h_ws_doorbell_, 0, (size_t) (V + 1) * sizeof(uint32_t));
    std::memset(h_ws_reply_, 0, (size_t) (V + 1) * sizeof(uint32_t));
    ws_disp_.host_res = res_.data();
    ws_failed_ = false;
    ws_err_.clear();
    ws_miss_layers_step_ = 0;
    ws_ms_pool_step_ = 0.0;

    if (cudaEventRecord(ev_ws_a_, s) != cudaSuccess ||
        cudaGraphLaunch(k.exec, s) != cudaSuccess) {
        const cudaError_t e = cudaGetLastError();
        failed_ = true;
        err_ = std::string("whole_step_graph launch failed: ") + cudaGetErrorString(e);
        err = err_;
        return false;
    }
    if (g.has_indexer() && sh_.idx_block > 0) {
        for (int64_t qi = 0; qi < n_qsa_; ++qi) {
            for (int r = 0; r < n; ++r) {
                if (rows_[(size_t) r].speculative) continue;
                if ((rows_[(size_t) r].pos + 1) % sh_.idx_block != 0) continue;
                StreamCtx& ctx = sm().at(rows_[(size_t) r].stream_id);
                if (!scatter_indexer(ctx, qi, rows_[(size_t) r].pos, s)) {
                    failed_ = true;
                    err_ = "whole_step_graph: scatter_indexer failed";
                    err = err_;
                    return false;
                }
            }
        }
    }
    if (cudaEventRecord(ev_ws_b_, s) != cudaSuccess) {
        const cudaError_t e = cudaGetLastError();
        failed_ = true;
        err_ = std::string("whole_step_graph ev_ws_b failed: ") + cudaGetErrorString(e);
        err = err_;
        return false;
    }
    (void) hg_query_take(cudaStreamQuery(s));   // flush command buffer immediately

    const volatile uint32_t* db_ro = (const volatile uint32_t*) h_ws_doorbell_;
    volatile uint32_t* db_rw = (volatile uint32_t*) h_ws_doorbell_;
    volatile uint32_t* rep_rw = (volatile uint32_t*) h_ws_reply_;
    int next_l = 0;
    int idle_spins = 0;
    for (;;) {
        int hit_l = -1;
        for (int l = next_l; l < V; ++l) {
            if (db_ro[l] != 0u) { hit_l = l; break; }
        }
        if (hit_l >= 0) {
            idle_spins = 0;
            std::atomic_thread_fence(std::memory_order_acquire);
            db_rw[hit_l] = 0u;
            const int64_t phys = visit_phys_[(size_t) hit_l];
            const auto tp0 = std::chrono::steady_clock::now();
            ws_disp_.layers = (int) phys;
            ws_disp_.failed = false;
            ws_disp_.fail = nullptr;
            sc::expert_pool_dispatch_multi(
                ws_disp_, h_x_, h_ws_ids_ + (size_t) hit_l * (size_t) MT_ * (size_t) K, n, (int) K, h_ymiss_,
                invariant_pool ? sk::cpu::NativeArithmetic::WindowInvariant : sk::cpu::NativeArithmetic::Default);
            ws_ms_pool_step_ += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tp0).count();
            if (ws_disp_.fail != nullptr && !ws_failed_) {
                ws_failed_ = true;
                ws_err_ = "whole_step visit " + std::to_string(hit_l) + " (phys " + std::to_string(phys) +
                          "): expert pool: " + ws_disp_.fail;
            }
            std::atomic_thread_fence(std::memory_order_release);
            rep_rw[hit_l] = 1u;
            ++ws_miss_layers_step_;
            next_l = hit_l + 1;
            continue;
        }
        if (db_ro[V] != 0u) break;
        ws_cpu_pause();
        if (++idle_spins > 200000) {
            idle_spins = 0;
            const cudaError_t sq = hg_query_take(cudaStreamQuery(s));
            if (sq != cudaErrorNotReady) break;
        }
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        const cudaError_t e = cudaGetLastError();
        failed_ = true;
        err_ = std::string("whole_step_graph sync failed: ") + cudaGetErrorString(e);
        err = err_;
        return false;
    }

    if (ws_failed_) {
        failed_ = true;
        err_ = ws_err_;
        err = err_;
        return false;
    }

    float ms = 0.0f;
    if (hg_query_take(cudaEventElapsedTime(&ms, ev_ws_a_, ev_ws_b_)) == cudaSuccess) ms_out = (double) ms;

    for (int l = 0; l < V; ++l) {
        const int64_t phys = visit_phys_[(size_t) l];
        const int32_t* ids_l = h_ws_ids_ + (size_t) l * (size_t) MT_ * (size_t) K;
        res_svc_p_->note((int) phys, ids_l, n * K, ResidencyService::Origin::Window);
        int l_hits = 0;
        const size_t lbase = (size_t) phys * (size_t) NE;
        for (int i = 0; i < n * (int) K; ++i) {
            const int32_t e = ids_l[i];
            if (e >= 0 && e < (int32_t) NE && res_[lbase + (size_t) e] >= 0) {
                ++l_hits;
                if ((int) row_ctx_.size() == n) {
                    auto it = sm().find(row_ctx_[(size_t) (i / (int) K)]);
                    if (it != sm().end()) ++it->second.exp_hit;
                }
            }
        }
        if ((int) row_ctx_.size() == n) {
            for (int r = 0; r < n; ++r) {
                auto it = sm().find(row_ctx_[(size_t) r]);
                if (it != sm().end()) it->second.exp_look += K;
            }
        }
        const int l_misses = n * (int) K - l_hits;
        st_.hit_entries += l_hits;
        st_.miss_entries += l_misses;
        if (l_hits > 0) ++st_.hit_layers;
        if (l_misses == 0) ++st_.ws_all_hit_layers; else ++st_.ws_miss_layers;
        if (tele_.on && phys < kTeleMaxLayers) {
            tele_.layer_hit[phys] += l_hits;
            tele_.layer_miss[phys] += l_misses;
            tele_.hit_since_restore += l_hits;
            tele_.look_since_restore += n * K;
        }
    }
    st_.routed_entries += (int64_t) V * (int64_t) n * K;
    st_.pool_calls += ws_miss_layers_step_ * n;
    st_.ms_pool += ws_ms_pool_step_;
    if (taps_on_) st_.tap_launches += (int64_t) tap_layers_.size();
    ++st_.ws_replays;
    ran_out = true;
    return true;
#endif
}


/// §331d: read one stream's own tier counters.  bind_stream builds a fresh StreamCtx and refuses a double bind, and
/// unbind_stream erases it, so these are per-request by construction - the caller reads them before unbinding.
bool CompositionHook::stream_expert_stats(int64_t stream_id, int64_t& hit, int64_t& look, int64_t* pcie) const {
    auto it = sm().find(stream_id);
    if (it == sm().end()) {
        if (pcie) *pcie = 0;
        return false;
    }
    hit = it->second.exp_hit;
    look = it->second.exp_look;
    if (pcie) *pcie = it->second.exp_pcie;
    return true;
}

bool PinnedPageTableStaging::ensure(size_t elems, std::string& err) {
    if (elems == 0) return true;
    if (!ev) {
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "PinnedPageTableStaging: cudaEventCreateWithFlags failed";
            return false;
        }
    }
    if (elems <= cap && host != nullptr) return true;
    if (!wait_idle(err)) return false;
    if (host) {
        cudaFreeHost(host);
        host = nullptr;
        cap = 0;
    }
    if (cudaHostAlloc((void**) &host, elems * sizeof(int32_t), cudaHostAllocDefault | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        host = nullptr;
        err = "PinnedPageTableStaging: cudaHostAlloc failed";
        return false;
    }
    cap = elems;
    return true;
}

bool PinnedPageTableStaging::wait_idle(std::string& err) {
    if (!pending || !ev) return true;
    if (cudaEventSynchronize(ev) != cudaSuccess) {
        cudaGetLastError();
        err = "PinnedPageTableStaging: cudaEventSynchronize failed";
        return false;
    }
    pending = false;
    return true;
}

bool PinnedPageTableStaging::upload_async(int32_t* dst_dev, size_t elems, cudaStream_t stream, std::string& err) {
    if (elems == 0) return true;
    if (!host || elems > cap || !dst_dev) {
        err = "PinnedPageTableStaging: upload_async called with unready staging or null dst";
        return false;
    }
    if (cudaMemcpyAsync(dst_dev, host, elems * sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        cudaGetLastError();
        err = "PinnedPageTableStaging: cudaMemcpyAsync failed";
        return false;
    }
    if (ev) {
        if (cudaEventRecord(ev, stream) != cudaSuccess) {
            cudaGetLastError();
            err = "PinnedPageTableStaging: cudaEventRecord failed";
            return false;
        }
        pending = true;
    }
    ++uploads;
    // Standalone / stream-0 callers without a bound non-blocking execution stream keep synchronous visibility.
    if (stream == nullptr) {
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
            cudaGetLastError();
            err = "PinnedPageTableStaging: cudaStreamSynchronize(0) failed";
            return false;
        }
        pending = false;
    }
    return true;
}

void PinnedPageTableStaging::close() {
    std::string ignore_err;
    (void) wait_idle(ignore_err);
    if (host) { cudaFreeHost(host); host = nullptr; }
    if (ev) { cudaEventDestroy(ev); ev = nullptr; }
    cap = 0;
    pending = false;
    uploads = 0;
}

void fill_page_tables_host(int32_t* dst, int64_t n_qsa, int64_t granules, int64_t slot_slots, int64_t gpp,
                           const PagedKvPool& kv, const std::vector<PageId>& pages,
                           const std::vector<int32_t>* host_slots) {
    const size_t total = (size_t) n_qsa * (size_t) (granules + slot_slots);
    std::fill_n(dst, total, int32_t(-1));
    if (n_qsa <= 0 || pages.empty()) return;
    const int64_t n_logical = (int64_t) pages.size() / n_qsa;
    int32_t* gt_base = dst;
    int32_t* st_base = dst + (size_t) n_qsa * (size_t) granules;
    for (int64_t qi = 0; qi < n_qsa; ++qi) {
        int32_t* gt = gt_base + (size_t) qi * (size_t) granules;
        int32_t* st_tab = st_base + (size_t) qi * (size_t) slot_slots;
        for (int64_t i = 0; i < n_logical; ++i) {
            if (host_slots) {
                const int32_t h = i < (int64_t) host_slots->size() ? (*host_slots)[(size_t) i] : -1;
                if (h >= 0) {
                    st_tab[(size_t) i] = -(h + 2);
                    for (int64_t g = 0; g < gpp; ++g)
                        gt[(size_t) i * (size_t) gpp + (size_t) g] = -((h * (int32_t) gpp + (int32_t) g) + 2);
                    continue;
                }
            }
            const PageId pg = pages[(size_t) i * (size_t) n_qsa + (size_t) qi];
            if (pg == kNoPage) continue;
            const int32_t slot = (int32_t) kv.slot_local(pg);
            st_tab[(size_t) i] = slot;
            for (int64_t g = 0; g < gpp; ++g)
                gt[(size_t) i * (size_t) gpp + (size_t) g] = slot * (int32_t) gpp + (int32_t) g;
        }
    }
}

bool CompositionHook::update_pages(int64_t stream_id, const std::vector<PageId>& pages, std::string& err,
                                   cudaStream_t stream) {
    auto it = sm().find(stream_id);
    if (it == sm().end()) { err = "update_pages: unknown stream"; return false; }
    StreamCtx& c = it->second;
    const int64_t n_logical = n_qsa_ > 0 ? (int64_t) pages.size() / n_qsa_ : 0;
    if (n_logical > c.slot_slots) { err = "update_pages: the slot table overflowed"; return false; }
    // §337 (1): the dense `idx_pooled` copy holds the arena rows these tables NAME.
    {
        const size_t common = std::min(c.pages_seen.size(), pages.size());
        if (common != pages.size() || common != c.pages_seen.size()) c.idx_dirty = true;
        for (size_t i = 0; i < common && c.idx_dirty == false; ++i)
            if (c.pages_seen[i] != pages[i]) { c.idx_dirty = true; break; }
    }
    c.pages_seen = pages;
    c.basin_spilled = 0;      // §353: the shipped table form has no host page, so this stream's pools stay pure
    c.basin_host_slots.clear();
    const int64_t page_tokens = kv_->geometry().page_tokens > 0 ? kv_->geometry().page_tokens : 64;
    const int64_t gpp = page_tokens / sh_.page_size;            // granules per pool page (16)
    const size_t total_elems = (size_t) n_qsa_ * (size_t) (c.tables_granules + c.slot_slots);
    if (!table_stage_.ensure(total_elems, err) || !table_stage_.wait_idle(err)) return false;
    fill_page_tables_host(table_stage_.host, n_qsa_, c.tables_granules, c.slot_slots, gpp, *kv_, pages, nullptr);
    const cudaStream_t target_stream = stream ? stream : table_stream_;
    return table_stage_.upload_async(c.tables_dev, total_elems, target_stream, err);
}

// §353 M2-B BasinKV + M10-A batched async pinned upload: the spilled-page form of `update_pages`.
bool CompositionHook::update_pages_basin(int64_t stream_id, const std::vector<PageId>& pages,
                                         const std::vector<int32_t>& host_slots, std::string& err,
                                         cudaStream_t stream) {
    auto it = sm().find(stream_id);
    if (it == sm().end()) { err = "update_pages_basin: unknown stream"; return false; }
    if (basin_ == nullptr || !basin_->on()) { err = "update_pages_basin: no host arena is wired"; return false; }
    StreamCtx& c = it->second;
    const int64_t n_logical = n_qsa_ > 0 ? (int64_t) pages.size() / n_qsa_ : 0;
    if (n_logical > c.slot_slots) { err = "update_pages_basin: the slot table overflowed"; return false; }
    {
        const size_t common = std::min(c.pages_seen.size(), pages.size());
        if (common != pages.size() || common != c.pages_seen.size()) c.idx_dirty = true;
        for (size_t i = 0; i < common && c.idx_dirty == false; ++i)
            if (c.pages_seen[i] != pages[i]) { c.idx_dirty = true; break; }
    }
    c.pages_seen = pages;
    int64_t n_host = 0;
    for (int32_t h : host_slots) if (h >= 0) ++n_host;
    c.basin_spilled = n_host;      // §353: the per-stream test basin_pools reads; 0 keeps the shipped kernels
    c.basin_host_slots = host_slots;
    const int64_t page_tokens = kv_->geometry().page_tokens > 0 ? kv_->geometry().page_tokens : 64;
    const int64_t gpp = page_tokens / sh_.page_size;            // granules per pool page (16)
    const size_t total_elems = (size_t) n_qsa_ * (size_t) (c.tables_granules + c.slot_slots);
    if (!table_stage_.ensure(total_elems, err) || !table_stage_.wait_idle(err)) return false;
    fill_page_tables_host(table_stage_.host, n_qsa_, c.tables_granules, c.slot_slots, gpp, *kv_, pages, &host_slots);
    const cudaStream_t target_stream = stream ? stream : table_stream_;
    return table_stage_.upload_async(c.tables_dev, total_elems, target_stream, err);
}

// §353 M2-B BasinKV: the attention pools' host fields.  A null arena (or a closed arena) leaves them null, as
// does any pool format other than the INT8 one the v2 core spills.  `require_spilled` is the §374 (A) split,
// re-scoped by §385 (Option D): the bulk prompt site passes true, so an un-spilled prompt stays on the cp.async
// i8v3 instantiation; the decode site passes false and is gated on the arena's process-lifetime ever_spilled()
// rather than the per-stream flag, because its one T=1..8 graph is captured once and graph_shape/graph_sig do not
// carry basin_spilled - begin_window destroys and re-captures those graphs exactly once, on the first page that
// ever spills, so a graph never replays a posture its page tables do not carry.  Before that first spill every
// decode call keeps null host fields and runs the shipped HOST=false instantiation byte for byte, which is the
// whole point: a bench that never spills pays nothing.  In both postures a page-table entry >= 0 still reads the
// VRAM arena through the same expressions the shipped kernels use, so the math is bit-exact and an un-spilled
// stream issues zero PCIe reads.
// With the arena closed (HG_BASINKV=0) every site keeps null fields and the shipped HOST=false
// instantiations, byte for byte.
void CompositionHook::basin_pools(int64_t qsa_i, const StreamCtx& c, sk::QsaAttnPools& p,
                                  bool require_spilled) const {
    if (basin_ == nullptr || !basin_->on()) return;
    if (require_spilled) { if (c.basin_spilled == 0) return; } else { if (!basin_->ever_spilled()) return; }
    if (!p.k_q || !p.v_q || !p.k_scale || !p.v_scale) return;
    p.host_k_q = basin_->dev_k_q((int) qsa_i);
    p.host_v_q = basin_->dev_v_q((int) qsa_i);
    p.host_k_scale = basin_->dev_k_scale((int) qsa_i);
    p.host_v_scale = basin_->dev_v_scale((int) qsa_i);
    p.host_reads = basin_reads_;   // §374 (A): null unless the probe registered a counter
}

bool CompositionHook::begin_window(const std::vector<WindowRow>& rows, cudaStream_t s, std::string& err) {
    const double tele_t0 = tele_.on ? tele_now_ms() : 0.0;   // §328 A1: the window's host wall starts here
    if (pf_ || tier_released_) {
        const bool tele_was_released = tier_released_;
        const double tele_r0 = tele_.on ? tele_now_ms() : 0.0;
        if (!bulk_close(s, err)) return false;
        // §328 A1: the tier rebuild inside the window's front (only when a rebuild actually happened).
        if (tele_.on && tele_was_released) tele_restore(tele_now_ms() - tele_r0, err);
    }
    // §336-C2 (3): publish the residency batch the PREVIOUS window queued, here at the window's front and
    // before any layer plans a pool.  A poll, never a wait: if the copies retired, the pairs enter the
    // residency table and this window can hit them; if they did not, they stay misses for one more window and
    // the census counts a deferral.  Either way the host did not stop.
    if (res_owner_ && res_async_ && res_svc_p_->async_pending() &&
        res_svc_p_->commit_async(model_->experts(), res_))
        res_dirty_ = true;   // §331f: the publish retargeted slots the router's mirror reads
    res_win_hit0_ = st_.hit_entries;
    res_win_look0_ = st_.hit_entries + st_.miss_entries + st_.pcie_entries;
    rows_ = rows;
    row_ctx_.clear();
    const sc::ModelGeometry& g = model_->geometry();
    if ((int64_t) rows_.size() > MT_) { err = "begin_window: the window is wider than kWindowMaxT"; return false; }
    for (const auto& r : rows) {
        auto it = sm().find(r.stream_id);
        if (it == sm().end()) { err = "begin_window: stream is not bound"; return false; }
        row_ctx_.push_back(r.stream_id);
    }
    const int64_t NH = g.n_head, NKV = g.n_head_kv, IQ = g.idx_q_heads;
    // ---- §342 M4-A: the window's speculative runs -----------------------------------------------
    // A shipped window has no speculative row: this block reads one bool per row, leaves win_spec_ false, and
    // issues nothing.  Where a run exists it is validated (contiguous, 1..kSpecMaxK rows, one stream, starting
    // at that stream's pos_next), the stream's rollback buffers come into being, and the state the causal
    // verify WILL touch - the PLE history and the indexer tails - is snapshotted.  The GDN halves need no
    // snapshot: their verify form does not write them.
    win_spec_ = false;
    win_row_run_first_.assign(rows_.size(), -1);
    win_spec_streams_.clear();
    for (const auto& r : rows_) if (r.speculative) { win_spec_ = true; break; }
    if (win_spec_) {
        int64_t spec_rows_n = 0;
        for (size_t t = 0; t < rows_.size(); ) {
            if (!rows_[t].speculative) { ++t; continue; }
            const int64_t sid = rows_[t].stream_id;
            size_t u = t;
            while (u < rows_.size() && rows_[u].speculative && rows_[u].stream_id == sid) ++u;
            const int k = (int) (u - t);
            if (k > kSpecMaxK) {
                err = "begin_window: a speculative run of " + std::to_string(k) + " rows exceeds kSpecMaxK (" +
                      std::to_string(kSpecMaxK) + ")";
                return false;
            }
            StreamCtx& c = sm().at(sid);
            if (c.spec_pending) {
                err = "begin_window: stream " + std::to_string(sid) +
                      " carries a speculative run that was never committed";
                return false;
            }
            for (size_t v = t; v < u; ++v) {
                if (rows_[v].pos != c.pos_next + (int64_t) (v - t)) {
                    err = "begin_window: a speculative run must be contiguous from the stream's pos_next";
                    return false;
                }
                win_row_run_first_[v] = (int) t;
            }
            if (!ensure_spec_snap(c, err)) return false;
            if (!z_spec_) {
                const int64_t zb = n_gdn_ * (int64_t) MT_ * g.ssm_value_dim * (int64_t) sizeof(float);
                if (cudaMalloc((void**) &z_spec_, (size_t) zb) != cudaSuccess) {
                    z_spec_ = nullptr; z_spec_bytes_ = 0;
                    err = "begin_window: the speculative z copy could not be allocated";
                    return false;
                }
                z_spec_bytes_ = zb;
            }
            // §344 M4-3A: the hook-level normalized-row snapshot, allocated on the SAME first speculative
            // window as z_spec_ and never before: MT_ x NG_HC_DIM floats, 16 x 10240 x 4 = 655,360 B = 640 KiB
            // at MT_=16 (320 KiB at MT_=8).  With SPEC OFF neither buffer exists, so the shipped posture's
            // snap VRAM is still exactly 0.
            if (ple_open() && !ple_norm_snap_) {
                const int64_t nb = (int64_t) MT_ * g.hc_dim() * (int64_t) sizeof(float);
                if (cudaMalloc((void**) &ple_norm_snap_, (size_t) nb) != cudaSuccess) {
                    ple_norm_snap_ = nullptr; ple_norm_snap_bytes_ = 0;
                    err = "begin_window: the speculative normalized-row snapshot could not be allocated";
                    return false;
                }
                ple_norm_snap_bytes_ = nb;
            }
            const StreamStateBytes& sb = states_->bytes();
            if (ple_open() &&
                cudaMemcpyAsync(c.ple_hist_snap, c.ple.hist, (size_t) sb.ple_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                err = "begin_window: the PLE history snapshot failed";
                return false;
            }
            if (g.has_indexer() && sh_.idx_block > 0 && sh_.idx_dim > 0) {
                const int64_t tb = (sh_.idx_block - 1) * sh_.idx_dim * (int64_t) sizeof(float);
                const int64_t db = sh_.idx_dim * (int64_t) sizeof(float);
                for (int64_t qi = 0; qi < n_qsa_; ++qi) {
                    sc::QsaState& sx = c.qsa[(size_t) qi];
                    char* snap = (char*) c.idx_snap + (size_t) qi * (tb + db + (int64_t) sizeof(int32_t));
                    if (cudaMemcpyAsync(snap, sx.idx_tail, (size_t) tb, cudaMemcpyDeviceToDevice, s) != cudaSuccess ||
                        cudaMemcpyAsync(snap + tb, sx.idx_dead, (size_t) db, cudaMemcpyDeviceToDevice, s) != cudaSuccess ||
                        cudaMemcpyAsync(snap + tb + db, sx.idx_block_pos, sizeof(int32_t), cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                        err = "begin_window: an indexer tail snapshot failed";
                        return false;
                    }
                }
            }
            c.spec_first = rows_[t].pos;
            c.spec_k = k;
            c.spec_pending = true;
            c.spec_ple_prev[0][0] = c.ple_prev[0];
            c.spec_ple_prev[0][1] = c.ple_prev[1];
            c.spec_ple_token[0] = c.ple_token;
            win_spec_streams_.push_back(sid);
            spec_rows_n += k;
            t = u;
        }
        ++st_.spec_windows;
        st_.spec_rows += spec_rows_n;
    }
    for (size_t t = 0; t < rows_.size(); ++t) {
        const WindowRow& r = rows_[t];
        StreamCtx& c = sm().at(r.stream_id);
        if (r.pos != c.pos_next) {
            err = "begin_window: stream " + std::to_string(r.stream_id) + " is at cell " +
                  std::to_string(c.pos_next) + ", the window asked for " + std::to_string(r.pos);
            return false;
        }
        c.pos_next = r.pos + 1;
        h_tok_[t] = (int32_t) r.token;
        if (sh_.idx_block > 0 && sh_.idx_dim > 0) {
            sk::qsa_step_fill(h_step_ + t * sk::kStepCount, r.pos, sh_);
        } else {
            int32_t* sr = h_step_ + t * sk::kStepCount;
            sr[sk::kStepPos] = (int32_t) r.pos;
            sr[sk::kStepNKv] = (int32_t) (r.pos + 1);
            sr[sk::kStepNBid] = 0;
            sr[sk::kStepWidth] = (int32_t) (r.pos + 1);
        }
        // v0.3.5 V1.2: the three h_pos_ blocks carry ROTARY positions (cell + mrope_delta); h_step_ above keeps
        // naming KV cells.  mrope_delta 0 (every pure-text stream) stages exactly what 0.3.4 staged.
        const int32_t rope_pos = (int32_t) (r.pos + c.mrope_delta);
        for (int64_t h = 0; h < NH; ++h) h_pos_[(size_t) t * NH + h] = rope_pos;
        // §334-B2 BUG 1: the K block of h_pos_ starts at MT_*NH, not MT_*NKV (the buffer is pinned as
        // MT_*(NH+NKV+IQ) and the uploads below read h_pos_+MT_*NH for pos_k and h_pos_+MT_*(NH+NKV) for the
        // indexer heads - verify.cpp:3060 uses the same MT_*NH base).  With MT_*NKV the K positions were never
        // written at all (pos_k stayed zero, so every n>1 window RoPE-rotated K at position 0) and the writes
        // landed inside the Q block, clobbering the Q positions of rows t>=2.
        for (int64_t h = 0; h < NKV; ++h) h_pos_[(size_t) MT_ * NH + t * NKV + h] = rope_pos;
        for (int64_t h = 0; h < IQ; ++h) h_pos_[(size_t) MT_ * (NH + NKV) + t * IQ + h] = rope_pos;
        // The PLE token window advances before the stage: prev = the two tokens behind this one.  The row is
        // staged into the window's ple_ buffer (the Verifier's ple_ + t*N), the gather being the shipped
        // ple_issue_token + ple_finish_token pair (layer.cpp, transcribed: ngram_rows + table issue/collect).
        if (ple_open()) {
            c.ple_prev_host[0] = (int32_t) c.ple_prev[0];
            c.ple_prev_host[1] = (int32_t) c.ple_prev[1];
            *c.ple_token_host = (int32_t) r.token;
            uint32_t rows16[sk::PLE_N_HEADS];
            const int32_t tok32 = (int32_t) r.token;
            // ngram_rows takes int32 predecessors.  c.ple_prev is int64[2]: casting it to int32_t* would make the
            // callee read [lo(prev0), hi(prev0)] on little-endian - the second predecessor would be the high word of
            // the first (0 or -1), not prev1.  Materialize the int32 pair instead.
            const int32_t prev32[2] = { (int32_t) c.ple_prev[0], (int32_t) c.ple_prev[1] };
            sk::ngram_rows(&tok32, prev32, 1, ple_consts_, rows16);
            if (!ple_table()->issue(rows16)) { err = "begin_window PLE: the table has no slot for the row"; return false; }
            // §334-B2 BUG 2: the collect lands in this row's own pinned buffer.  c.ple_emb_host is one buffer per
            // stream, so with a multi-row window the next row's collect overwrote it while this row's upload was
            // still in flight on the window stream - the PLE row and therefore ple_hist for that row was garbage.
            float* ple_row_host = ple_emb_rows_ + (size_t) t * (size_t) g.n_embd;
            if (!ple_table()->collect(ple_row_host, err)) { err = "begin_window PLE: the table collect failed"; return false; }
            if (cudaMemcpyAsync(ple_win_ + t * g.n_embd, ple_row_host, (size_t) g.n_embd * 4,
                                cudaMemcpyHostToDevice, s) != cudaSuccess) {
                err = "begin_window PLE: the row upload failed"; return false;
            }
            c.ple_prev[0] = c.ple_prev[1];
            c.ple_prev[1] = r.token;
            c.ple_token = r.token;
            if (r.speculative) {
                // §342 M4-A: record the pair a commit that keeps j of this run's rows must restore.  The host
                // pair advances row by row exactly as the shipped path does, so the j-th entry is what a
                // j-token single-token decode would have left behind.
                const int jj = (int) t - win_row_run_first_[t] + 1;
                c.spec_ple_prev[jj][0] = c.ple_prev[0];
                c.spec_ple_prev[jj][1] = c.ple_prev[1];
                c.spec_ple_token[jj] = c.ple_token;
            }
            c.ple.emb_dev = ple_win_ + t * g.n_embd;
            c.ple.scratch = (float*) ple_scratch_win_;
        }
        // Per-state step/position mirrors (the kernels take the window pointers; these keep the states honest).
        for (auto& st : c.qsa) {
            if (cudaMemcpyAsync(st.step, h_step_ + t * sk::kStepCount, (size_t) sk::kStepCount * 4,
                                cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(st.pos_dev, h_pos_ + t * NH, (size_t) NH * 4, cudaMemcpyHostToDevice, s) != cudaSuccess) {
                err = "begin_window: a state mirror upload failed"; return false;
            }
        }
    }
    const int n = (int) rows_.size();
    if (cudaMemcpyAsync(tok_dev_, h_tok_, (size_t) n * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(step_dev_, h_step_, (size_t) n * sk::kStepCount * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(pos_dev_, h_pos_, (size_t) n * NH * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(pos_dev_ + MT_ * NH, h_pos_ + MT_ * NH, (size_t) n * NKV * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        (IQ > 0 && cudaMemcpyAsync(pos_dev_ + MT_ * (NH + NKV), h_pos_ + MT_ * (NH + NKV), (size_t) n * IQ * 4,
                        cudaMemcpyHostToDevice, s) != cudaSuccess)) {
        err = "begin_window: a window upload failed"; return false;
    }
    if (lora_ && lora_->active() && h_row_lora_ && win_lora_ids_dev_) {
        // M12-B: upload per-(visit, row) effective adapter ids once per window to fixed device addresses so
        // captured CUDA graphs mix Base + LoRA-1 + LoRA-2 (and per-visit LoRAs) with zero breaks/recaptures.
        for (int64_t v = 0; v < n_visits_; ++v) {
            int32_t* dst = h_row_lora_ + v * (int64_t) MT_;
            for (int t = 0; t < n; ++t) {
                const StreamCtx& c = sm().at(rows_[(size_t) t].stream_id);
                dst[t] = lora_->effective_id(c.lora_id, v);
            }
        }
        if (cudaMemcpyAsync(win_lora_ids_dev_, h_row_lora_,
                            (size_t) n_visits_ * (size_t) MT_ * sizeof(int32_t),
                            cudaMemcpyHostToDevice, s) != cudaSuccess) {
            err = "begin_window: LoRA adapter-id table upload failed"; return false;
        }
    }
    // §337 (1): the two host-side bookkeeping steps a window used to repeat move to its front.  The residency
    // mirror is one upload per window when the tier retargeted slots (it was per layer before, and inside a
    // captured layer it would be a graph node).  The indexer gather runs once per DIRTY stream instead of once
    // per QSA layer per row: 12 launches per row per window before, one per dirty stream per window now.  A
    // stream that only decoded since its last gather is not dirty and gathers nothing.  With the switch off this
    // block does nothing and gather_indexer stays at its per-layer site in execute_pre_body.
    if (idx_lazy_gather_) {
        if ((route_prior_ > 0.0f || whole_step_graph_) && res_dirty_ && res_dev_ != nullptr && !sync_res_dev(s, err)) {
            err = "begin_window: the residency mirror upload failed";
            return false;
        }
        for (size_t t = 0; t < rows_.size(); ++t) {
            StreamCtx& c = sm().at(rows_[t].stream_id);
            if (!c.idx_dirty) continue;
            for (int64_t qi = 0; qi < n_qsa_; ++qi) {
                if (!gather_indexer(c, qi, rows_[t].pos, s, rows_[t].stream_id)) {
                    err = "begin_window: gather_indexer failed";
                    return false;
                }
                ++st_.idx_gathers;
            }
            c.idx_dirty = false;
        }
    }
    // Embeddings: the native gather (the pack's token_embd is served by NativeEmbed; the skip law at
    // model_core.cpp keeps the quantized copy out of the dense table), then the residual broadcast
    // (verify.cpp:1466-1470: gather_dev + broadcast_streams).
    if (model_->embed().bytes() == 0) {
        err = "begin_window: the native embedding gather is not loaded (the pack must be native)";
        return false;
    }
    if (g.has_hyper_connections()) {
        model_->embed().gather_dev(tok_dev_, n, emb_, (void*) s);
        sk::broadcast_streams(emb_, R_, g.n_embd, (int) g.hc, (int) n, (void*) s);   // M6-Win: explicit (int) - the kernel signature already takes int (MSVC C4244)
    } else {
        model_->embed().gather_dev(tok_dev_, n, R_, (void*) s);
    }
    // §385 (Option D): the one-time graph upgrade, decided at process scope before this window's posture is
    // computed.  A BasinKV hook now starts HOST=false, so a stream that never spills pays the shipped kernel
    // exactly.  The first page that has ever spilled in this process destroys the HOST=false graphs WITHOUT
    // marking graph_dead_ - the slots go invalid, so graph_window_state below re-captures them HOST=true, and
    // basin_pools wires the host fields from then on.  At most one destroy/re-capture per hook lifetime, never
    // per stream, and a stream that spills after the upgrade still replays a graph that names its arena.
    if (basin_ != nullptr && basin_->on() && basin_->ever_spilled() && !basin_graph_host_) {
        destroy_graphs();
        destroy_spec_graphs();
        destroy_ws_graphs();
        basin_graph_host_ = true;
    }
    // §337 (2), Option A: the graph posture for this window, computed ONCE here.  A per-layer replay then costs a
    // signature compare, not a scan: the edit table was built at capture, and a window whose row identity matches
    // what the graphs already name patches nothing at all.
    if (loop_adapter_ && loop_adapter_->active() && h_loop_flag_ && loop_flag_dev_) {
        bool all_bypass = !rows_.empty();
        for (int t = 0; t < n; ++t) {
            const float fl = rows_[(size_t) t].loop_flag;
            h_loop_flag_[t] = fl;
            if (fl >= 0.0f) all_bypass = false;
        }
        win_all_bypass_ = all_bypass;
        if (cudaMemcpyAsync(loop_flag_dev_, h_loop_flag_, (size_t) n * sizeof(float),
                            cudaMemcpyHostToDevice, s) != cudaSuccess) {
            err = "begin_window: loop flag upload failed";
            return false;
        }
    } else {
        win_all_bypass_ = false;
    }
    graph_window_state((int) rows_.size());
    // §344 M4-3A: the spec window's own posture, computed at the same point and only for a window that carries
    // a speculative run.  It reads rows_ exactly as it stands here, so the group map names the same rows the
    // block front is about to run.
    spec_graph_window_state((int) rows_.size());
    if (tele_.on) {
        // The window's span starts after its staging: ev_win_a_ brackets the per-layer kernels and the head,
        // and the previous window's span (recorded in finish_window) is closed here, once the serve path has
        // synchronized the stream - a CPU read of an event pair, never a GPU wait.
        if (win_pair_) {
            float ms = 0.f;
            if (hg_query_take(cudaEventElapsedTime(&ms, ev_win_a_, ev_win_b_)) == cudaSuccess) {
                tele_.ms_gpu += ms;
                if (tele_prev_T_ >= 0 && tele_prev_T_ < kTeleMaxT) tele_.hist_gpu[tele_prev_T_] += ms;
            }
            win_pair_ = false;
        }
        if (hg_query_take(cudaEventRecord(ev_win_a_, s)) == cudaSuccess) { win_pair_ = true; tele_prev_T_ = (int) rows_.size(); }
        tele_t0_ = tele_t0;
        tele_pool0_ = st_.ms_pool;
    }
    if (pcie_auto_active_) {
        pcie_win_t0_ = tele_clock_ms();
        pcie_win_pool0_ = st_.ms_pool;
        const int wn = (int) rows_.size();
        const bool spec_solo = (active_c_ <= 1 && win_spec_);
        const bool res_pend = (res_svc_p_ != nullptr && res_svc_p_->async_pending());
        pcie_win_eligible_ = (active_c_ < 4 && (spec_solo ? (wn <= 8) : (wn < 4)) &&
                              !ext_pcie_busy_ && !res_pend && pcie_frac_max_ > 0.0);
        int32_t pnum = 0;
        if (pcie_win_eligible_) {
            ++pcie_elig_count_;
            if (pcie_dyn_cap_ < 0.02 && (pcie_elig_count_ % 64) == 0) {
                pcie_dyn_cap_ = std::min(pcie_frac_max_, 0.08);
            }
            const double step_max = std::min(pcie_frac_max_, pcie_dyn_cap_);
            const int64_t probe_mod = (pcie_off_samples_ < 2) ? 4 : 12;
            if (step_max > 0.02 && (pcie_elig_count_ % probe_mod) == 0) {
                pnum = 0;
                pcie_win_was_probe_off_ = true;
            } else {
                pnum = compute_auto_pcie_num(
                    active_c_, wn, ext_pcie_busy_, res_pend, step_max,
                    pcie_cur_frac_, pcie_pool_share_ewma_, 0.0, 0.0, false, spec_solo);
                pcie_win_was_probe_off_ = (pnum == 0);
            }
        } else {
            pnum = 0;
            pcie_win_was_probe_off_ = false;
        }
        pcie_win_rows_ = std::max(1, wn);
        pcie_win_spec_solo_ = spec_solo;
        disp_.pcie_num = pnum;
        st_.pcie_auto_last_num = pnum;
        if (pnum > 0) {
            ++st_.pcie_auto_active_windows;
        } else {
            ++st_.pcie_auto_gated_windows;
        }
    }
    return true;
}

bool CompositionHook::gather_indexer(StreamCtx& c, int64_t qsa_i, int64_t pos, cudaStream_t s,
                                     int64_t stream_id) {
    if (!kv_->geometry().comp_active(kCompIdx) || sh_.idx_dim <= 0 || sh_.idx_block <= 0) return true;
    const int64_t n_bid = pos / sh_.idx_block;          // sealed blocks behind this token
    if (n_bid <= 0) return true;
    // The slot table is 64-CELL granular, one entry per pool page, and the co-paged IDX arena strides by the
    // page's pooled rows, one per idx_block cells: rows-per-page is the POOL page (64 cells), not the KV
    // streaming granule (sh_.page_size = 4 cells).  The granule figure indexed slot_tab past its end from
    // block 13 on and faulted the first scatter past the rounded allocation: block 128, pos 515, window 516.
    const int64_t rows_per_page = kv_->geometry().page_tokens / sh_.idx_block;
    const int32_t* pt = c.slot_tab[(size_t) qsa_i];     // slot-granular (one entry per 64-cell pool page)
    const uint16_t* arena = (const uint16_t*) kv_->arena_base((int) qsa_i, kCompIdx);
    uint16_t* dense = (uint16_t*) c.qsa[(size_t) qsa_i].idx_pooled;
    // §353 M2-B BasinKV: a SPILLED page's indexer row lives in this layer's mapped-pinned host arena,
    // and idx_gather_kernel decodes the <= -2 entries against it.  With no arena wired (the shipped
    // posture), or with no spilled page in this stream, the argument is null and the gather is the
    // shipped gather.
    const uint16_t* host_idx = (basin_ && basin_->on() && c.basin_spilled > 0)
                                   ? basin_->dev_idx((int) qsa_i) : nullptr;
    const bool ok = v2k::idx_gather_f16(arena, pt, dense, (int) n_bid, (int) sh_.idx_dim,
                                        (int) rows_per_page, s, host_idx, basin_idx_reads_);
    if (!ok) {
        // §541 A-GI: the wrapper printed the CUDA code (and whether it was already pending on entry); this
        // line names WHICH stream and WHICH QSA layer asked for the gather, so a fault caught inside a
        // coalesce wave can be tied to the segment that produced the state.  Failure path only.
        std::fprintf(stderr, "gather_indexer: FAILED stream=%lld qsa_i=%lld pos=%lld n_bid=%lld "
                             "rows_per_page=%lld slot_slots=%lld idx_dim=%lld pt=%p arena=%p dense=%p "
                             "host_idx=%p stream=%p\n",
                     (long long) stream_id, (long long) qsa_i, (long long) pos, (long long) n_bid,
                     (long long) rows_per_page, (long long) c.slot_slots, (long long) sh_.idx_dim,
                     (const void*) pt, (const void*) arena, (void*) dense,
                     (const void*) host_idx, (void*) s);
        std::fflush(stderr);
    }
    return ok;
}

// §375 discriminator (3): the probe needs the row the gather actually produced, plus the same law the gather
// used, to byte-compare it against this layer's mapped-pinned host arena.  Read-only; no shipped path calls it.
// Both the dense window (`idx_pooled`) and the slot table (`slot_tab`) are cudaMalloc'd, so this helper is the
// only place allowed to touch them: it copies the slot entry and the row out through CUDA.  The first cut
// returned the raw device row and indexed `slot_tab` on the host, which faulted the probe (SIGSEGV at the
// first host-page row, PC inside this function).
bool CompositionHook::idx_row_view(int64_t stream_id, int64_t qsa_i, int64_t block,
                                   uint16_t* host_row, int64_t host_row_cap,
                                   int32_t* slot, int64_t* idx_dim, int64_t* rows_per_page) const {
    auto it = sm().find(stream_id);
    if (it == sm().end() || qsa_i < 0 || qsa_i >= n_qsa_) return false;
    const StreamCtx& c = it->second;
    if (qsa_i >= (int64_t) c.qsa.size() || qsa_i >= (int64_t) c.slot_tab.size()) return false;
    if (c.qsa[(size_t) qsa_i].idx_pooled == nullptr || c.slot_tab[(size_t) qsa_i] == nullptr) return false;
    if (block < 0 || sh_.idx_block <= 0 || sh_.idx_dim <= 0) return false;
    const int64_t rpp = kv_->geometry().page_tokens / sh_.idx_block;   // the gather's own law
    if (rpp <= 0) return false;
    const int64_t page = block / rpp;
    if (page >= c.slot_slots) return false;      // slot_tab holds exactly slot_slots entries
    if (slot == nullptr || idx_dim == nullptr || rows_per_page == nullptr) return false;
    if (cudaEvent_t tev = table_stage_.pending_event()) (void) cudaEventSynchronize(tev);
    if (cudaMemcpy(slot, c.slot_tab[(size_t) qsa_i] + page, sizeof(int32_t),
                   cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    const uint16_t* dense = (const uint16_t*) c.qsa[(size_t) qsa_i].idx_pooled + block * sh_.idx_dim;
    if (host_row != nullptr) {
        if (host_row_cap < sh_.idx_dim) return false;
        if (cudaMemcpy(host_row, dense, (size_t) sh_.idx_dim * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    }
    *idx_dim = sh_.idx_dim;
    *rows_per_page = rpp;
    return true;
}

bool CompositionHook::scatter_indexer(StreamCtx& c, int64_t qsa_i, int64_t pos, cudaStream_t s) {
    if (!kv_->geometry().comp_active(kCompIdx) || sh_.idx_dim <= 0 || sh_.idx_block <= 0) return true;
    if ((pos + 1) % sh_.idx_block != 0) return true;    // no block sealed on this token
    const int64_t b = (pos + 1) / sh_.idx_block - 1;    // the row indexer_key_append just wrote
    const int64_t rows_per_page = kv_->geometry().page_tokens / sh_.idx_block;   // see gather_indexer
    const uint16_t* dense = (const uint16_t*) c.qsa[(size_t) qsa_i].idx_pooled;
    uint16_t* arena = (uint16_t*) kv_->arena_base((int) qsa_i, kCompIdx);
    const int32_t* pt = c.slot_tab[(size_t) qsa_i];
    return v2k::idx_scatter_f16(dense, arena, pt, (int) b, (int) sh_.idx_dim, (int) rows_per_page, s);
}

bool CompositionHook::gdn_state_in(StreamCtx& c, int64_t gdn_i, cudaStream_t s) {
    if (!cfg_.gdn_bf16) return true;
    const StreamStateBytes& sb = states_->bytes();
    return v2k::cvt_bf16_to_f32(c.gdn_state_bf16 + (size_t) gdn_i * sb.state_floats_per_layer,
                                c.gdn_state_f32 + (size_t) gdn_i * sb.state_floats_per_layer,
                                (size_t) sb.state_floats_per_layer, s);
}

bool CompositionHook::gdn_state_out(StreamCtx& c, int64_t gdn_i, cudaStream_t s) {
    if (!cfg_.gdn_bf16) return true;
    const StreamStateBytes& sb = states_->bytes();
    return v2k::cvt_f32_to_bf16(c.gdn_state_f32 + (size_t) gdn_i * sb.state_floats_per_layer,
                                c.gdn_state_bf16 + (size_t) gdn_i * sb.state_floats_per_layer,
                                (size_t) sb.state_floats_per_layer, s);
}

// ------------------------------------------------------------------ execute: the block front (pre)
// The Verifier's `pre(l, grp)` (verify.cpp:1490-2270) for the oracle's arms: G=1, batch_rec_ rows, side mixer
// off (sm_86 default), DF_BRANCH off under batch_rec_, QFUSE off (so q8_attn/q8_ffn are always false and every
// projection quantizes in line, exactly like the oracle's decode windows).
// §337: `execute` is the dispatcher (graph replay, or the eager pair below).  `execute_pre_body` is the block
// front through the three publish copies - the half a CUDA graph can hold - and `post_publish` is the eager half:
// the publish event, then the shared expert on its own stream.  Splitting at the copies is what keeps every
// event record outside the graph: an event recorded inside a capture is capture-scoped, and a host
// cudaEventSynchronize on it fails (the §334 capture lesson).
void CompositionHook::execute(int layer, const StreamDeviceTable& table, cudaStream_t s) {
    TeleSpan tele_exec(tele_.on, tele_.ms_exec);   // §328 A1: the block front's host wall (prep + launches)
    (void) table;
    if (failed_) return;
    if (loop_skip_visit(layer)) return;
    const int n = (int) rows_.size();
    // The window's posture was computed once at its front (graph_window_state), so a replay here is a signature
    // compare against what these graphs' parameters already name: a steady-state window issues ZERO patch calls.
    //
    // §344 M4-3A: a window that carries a speculative run rides its OWN cache, keyed by the window's exact
    // launch signature instead of by T.  The capture/launch split is the §334 law unchanged - the capture wraps
    // the block front only, never post_publish - and the §337 T-key path below is not consulted for this window
    // at all (graph_eligible refuses any window with a speculative row, so win_graph_ok_ is false here).
    if (win_spec_graph_ok_) {
        SpecGraphKey& sk_ = spec_keys_[(size_t) win_spec_key_];
        if (!sk_.valid && !sk_.bad && layer == 0) {
            if (!capture_spec_graph_key(win_spec_key_, s)) {
                sk_.bad = true;                     // this signature runs eager from here on
                if (!spec_graph_logged_ && !failed_) {
                    spec_graph_logged_ = true;
                    std::fprintf(stderr, "hydragen v2 spec graph: capture failed (%s): eager for this shape from here\n",
                                 err_.c_str());
                }
                // Same law as the T-key path: a layer that falls back to eager on a healthy stream is benign, a
                // poisoned stream stops the run loudly.  capture_spec_graph_layer latches failed_ itself when
                // EndCapture refuses, which is the invalidated-capture case.
                if (failed_) return;
                if (hg_query_take(cudaStreamQuery(s)) == cudaErrorStreamCaptureInvalidated) {
                    failed_ = true;
                    err_ = "spec graph capture invalidated the stream at layer " + std::to_string(layer);
                    return;
                }
                ++st_.spec_graph_eager_fallbacks;
            }
        }
        if (sk_.valid && launch_spec_graph_layer(win_spec_key_, layer, s)) {
            post_publish(layer, s);
            return;
        }
        if (sk_.valid) ++st_.spec_graph_eager_fallbacks;
    }
    if (win_graph_ok_) {
        GraphKey& k = graph_[n];
        if (!k.valid && !graph_dead_[n] && layer == 0) {
            if (capture_graph_key(n, s)) {
                // fall through to the launch below
            } else {
                graph_dead_[n] = true;
                if (!graph_logged_ && !failed_) {
                    graph_logged_ = true;
                    std::fprintf(stderr, "hydragen v2 graph: capture failed T=%d: %s (eager for T=%d from here)\n",
                                 n, err_.c_str(), n);
                }
                // A capture invalidated mid-way leaves its stream returning errors for everything after.  A layer
                // that falls back to eager on a healthy stream is a benign outcome; a poisoned stream must stop
                // the run loudly rather than feed the board garbage.
                if (hg_query_take(cudaStreamQuery(s)) == cudaErrorStreamCaptureInvalidated) {
                    failed_ = true;
                    err_ = "graph capture invalidated the stream at layer " + std::to_string(layer);
                    return;
                }
                ++st_.graph_eager_fallbacks;
            }
        }
        if (k.valid && launch_graph_layer(n, layer, s)) {
            post_publish(layer, s);
            return;
        }
        if (k.valid) ++st_.graph_eager_fallbacks;   // this window's shape moved, or this layer went bad
    }
    execute_pre_body(layer, s);
    if (failed_) return;
    post_publish(layer, s);
}

// §342 M4-A single-layer bisection.  The copy must ride the launch stream: a plain cudaMemcpy goes on the
// legacy NULL stream, which is not ordered against a non-blocking stream, so it reads buffers the launches
// have not finished writing - the same arm then gives different tables run to run.

// The same map, from host memory: the CPU expert pool's own inputs live in pinned staging, not on the device.

void CompositionHook::execute_pre_body(int layer, cudaStream_t s, int32_t* ids_dst) {
    if (failed_) return;
    const int n = (int) rows_.size();
    if (n <= 0 || n > MT_) { failed_ = true; err_ = "execute: the window is empty or wider than the buffers"; return; }
    const sc::ModelGeometry& g = model_->geometry();
    const int64_t N = g.n_embd, HC = g.hc, K = topk_, C = g.ssm_conv_channels, ZV = g.ssm_value_dim,
                  HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv,
                  IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, NFF = g.n_ff;
    (void) NFF;   // M6-Win: unused in this arm (MSVC C4189); the declaration stays so the geometry list reads whole
    const float EPS = (float) g.rms_eps;
    const bool has_hc = g.has_hyper_connections();
    const bool has_idx = g.has_indexer();
    const bool gdn_silu = model_->runtime_geometry().gdn_silu_gate;
    if (layer < 0 || layer >= (int) n_visits_) {
        failed_ = true; err_ = "execute: visit " + std::to_string(layer) + " is out of range"; return;
    }
    const int64_t phys = visit_phys_[(size_t) layer];
    const bool qsa = visit_is_qsa_[(size_t) layer] != 0;
    const int64_t qsa_i = visit_qsa_ord_[(size_t) layer];
    const int64_t gdn_i = visit_gdn_ord_[(size_t) layer];
    const bool lora_active = (lora_ != nullptr && lora_->active() && win_lora_ids_dev_ != nullptr);
    const int32_t* row_lora_v = lora_active ? (win_lora_ids_dev_ + (size_t) layer * (size_t) MT_) : nullptr;
    auto apply_dense_lora = [&](LoraTarget tgt, const float* x, float* y, int in_dim, int out_dim) {
        if (!lora_active || !lora_->has_dense(phys, tgt)) return;
        const int target_off = (int) (phys * (int64_t) LoraTarget::kDenseCount + (int64_t) tgt);
        if (!lora_k::dense_add_f32(x, y, lora_tmp_dev_, lora_->dense_descs_dev(), row_lora_v,
                                   n, in_dim, out_dim, lora_->max_rank(),
                                   (int) lora_->dense_adapter_stride(), target_off, (void*) s,
                                   hg_lora_fused_on())) {
            failed_ = true;
            err_ = "execute: dense LoRA launch failed at visit " + std::to_string(layer);
        }
    };
    const std::string bp = "blk." + std::to_string(phys) + ".";
    auto need = [&](const char* name) -> const sc::WeightRef* {
        const sc::WeightRef* w = model_->weights().find((bp + name).c_str());
        if (!w && !failed_) { failed_ = true; err_ = "execute layer " + std::to_string(layer) + ": " + bp + name +
                                                     " is not in the dense table"; }
        return w;
    };
    auto native_of = [&](const sc::WeightRef* w, const char* name) -> bool {
        if (!w) return false;
        if (!w->native_data) {
            failed_ = true;
            err_ = "execute layer " + std::to_string(layer) + ": " + bp + name +
                   " has no native image (the oracle runs the native pack; so must this core)";
            return false;
        }
        return true;
    };
    // The window's rows must all be bound; row t owns index t of every window buffer.
    for (size_t r = 0; r < rows_.size(); ++r) {
        StreamCtx& c = sm().at(rows_[r].stream_id);
        if (qsa) {
            // §337 (1): with the lazy gather on, begin_window already pulled this stream's sealed blocks into the
            // dense copy (once, when it was dirty).  With it off this is the 811df2e1 site, unchanged.
            if (!idx_lazy_gather_ &&
                !gather_indexer(c, qsa_i, rows_[r].pos, s, rows_[r].stream_id)) { failed_ = true; err_ = "gather_indexer failed"; return; }
        } else if (!gdn_state_in(c, gdn_i, s)) {
            failed_ = true; err_ = "gdn_state_in failed"; return;
        }
    }

    // ---- the residual / hyper-connection reads.  When has_hc (qwen4exp), runs the shipped fused_gr_read_multi
    // (with explicit geometry for multi-size Flash-Next / Qwen4-35B-A3B).  When !has_hc (qwen35moe), runs the plain
    // pre-norm residual: optional R += bo, then RMSNorm(R, attn_norm / post_attention_norm) -> mixed.
    const sc::WeightRef* wn[2] = {};
    const sc::WeightRef* wd[2] = {};
    const sc::WeightRef* wu[2] = {};
    const sc::WeightRef* wi[2] = {};
    if (has_hc) {
        const char* pfx[2] = { "hc_attn_", "hc_ffn_" };
        for (int half = 0; half < 2; ++half) {
            wn[half] = need((std::string(pfx[half]) + "norm.weight").c_str());
            wd[half] = need((std::string(pfx[half]) + "down.weight").c_str());
            wu[half] = need((std::string(pfx[half]) + "up.weight").c_str());
            wi[half] = need((std::string(pfx[half]) + "inject.weight").c_str());
            if (!wn[half] || !wd[half] || !wu[half] || !wi[half]) return;
        }
    } else {
        wn[0] = need("attn_norm.weight");
        wn[1] = need("post_attention_norm.weight");
        if (!wn[0] || !wn[1]) return;
    }
    auto gr_read_group = [&](int half, bool apply, const float* inj_prev, float* inj_out) -> bool {
        if (!has_hc) {
            if (apply) sk::add_inplace(R_, bo_, (int64_t) n * N, (void*) s);
            sk::native_qsa_rms_norm_weighted(R_, (const float*) wn[half]->data, mixed_, (int) N, n, EPS, (void*) s);
            return false;
        }
        sk::FusedGrArgs fa[sk::kFusedGrWideT]{};
        for (int t = 0; t < n; ++t) {
            sk::FusedGrArgs& a = fa[t];
            a.R = R_ + (size_t) t * HC * N; a.R_out = R_ + (size_t) t * HC * N; a.apply = apply;
            a.bo_prev = bo_ + (size_t) t * N; a.inj_prev = inj_prev + (size_t) t * HC;
            a.w_norm = const_cast<float*>((const float*) wn[half]->data); a.w_down = (const uint16_t*) wd[half]->data;
            a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
            a.q8_down = (const uint8_t*) wd[half]->hc_q8; a.q8_up = (const uint8_t*) wu[half]->hc_q8;
            a.q8_inject = (const uint8_t*) wi[half]->hc_q8;
            a.s_down = wd[half]->q8_scale; a.s_up = wu[half]->q8_scale;
            a.eps = EPS; a.lo = lo_ + (size_t) t * g.hc_lr; a.rs = rs_ + (size_t) t * HC;
            a.inject_out = inj_out + (size_t) t * HC; a.mixed = mixed_ + (size_t) t * N;
            a.n_embd = N; a.hc = HC; a.hc_lr = g.hc_lr;
        }
        if (sk::fused_gr_read_persist(fa, n, (void*) s)) return false;
        return sk::fused_gr_read_multi(fa, n, xn_, (void*) s, nullptr, 0);
    };

    // quant_in / mm: the Verifier's lambdas (verify.cpp:1643-1660), STRATA_QIL / STRATA_MMVQ_IL at their
    // shipped defaults.  With one row per stream the interleave arms apply only to multi-row windows.
    static const bool mmvq_il = env_on("STRATA_MMVQ_IL", true);
    static const bool qil = [] {
        const char* e = std::getenv("STRATA_QIL");
        return e ? std::atoi(e) != 0 : device_sm75();
    }();
    bool il_ready = false;
    auto quant_in = [&](const float* x, int n_in) {
        if (qil && mmvq_il && n >= 2 && n <= 4) {
            sk::native_quantize_q8_1_il(x, xq_, xil_, n_in, n, (void*) s);
            il_ready = true;
            return;
        }
        sk::native_quantize_q8_1(x, xq_, n_in, n, (void*) s);
        il_ready = false;
    };
    auto mm = [&](const sc::WeightRef* w, float* out, int n_in, int n_out) {
        if (mmvq_il && sk::native_mmvq_il_supported(w->native_type, n, n_out)) {
            if (!il_ready && n >= 2) {
                sk::native_q8_1_interleave(xq_, xil_, n_in, n, (void*) s);
                il_ready = true;
            }
            sk::native_mmvq_il(w->native_type, w->native_data, xq_, xil_, out, n_in, n_out, n, (void*) s);
        } else {
            sk::native_mmvq(w->native_type, w->native_data, xq_, out, n_in, n_out, n, (void*) s);
        }
    };


    // ---- PLE (verify.cpp:1490-1596): the layer-1 block.  `pending` is the layer-split's coverage question;
    // v2 never splits a layer, so pending = (layer > 0), and the layer-1 block's gr_write flushes layer 0's
    // pending ffn write before the PLE block reads R.
    if (layer == 1 && ple_open()) {
        bool perr_ok = true;
        const sk::PleWeights& pw0 = sm().at(rows_[0].stream_id).ple.w;
        const bool multi_write = n > 1;   // dec_batch on, STRATA_NO_MULTI_GR off, ple_post off (STRATA_DF_PLE default)
        if (multi_write) sk::gr_write_multi(R_, bo_, inj2_, sk::GrShapes{N, HC, g.hc_lr}, R_, n, (void*) s);
        static const bool ple_batch = [] {
            const char* e = std::getenv("STRATA_PLE_BATCH");
            return e != nullptr && e[0] == '1';
        }();
        const bool nkey = pw0.key_native_data != nullptr && pw0.key_bf16 == nullptr;
        const bool ple_batch_kv = n > 1 && pw0.key_bf16 != nullptr && pw0.value_bf16 != nullptr &&
                                  sk::ple_native_bf16_enabled() && sk::ple_native_postops_enabled();
        const bool batched = !ple_batch_kv && ple_batch && n > 1 && (pw0.key_bf16 || nkey) &&
                             sk::ple_native_bf16_enabled();
        if (ple_batch_kv) {
            sk::bf16_gemv_fp32_mmvf_multi(ple_win_, N, pw0.key_bf16, xn_, HC * N, N, HC * N, n, (void*) s);
            sk::bf16_gemv_fp32_mmvf_multi(ple_win_, N, pw0.value_bf16, z_, N, N, N, n, (void*) s);
        } else if (batched) {
            if (pw0.key_bf16)
                sk::bf16_gemv_fp32_mmvf_multi(ple_win_, N, pw0.key_bf16, ple_key_win_, HC * N, N, HC * N, n,
                                              (void*) s);
            else {
                sk::native_quantize_q8_1(ple_win_, xq_, (int) N, n, (void*) s);
                sk::native_mmvq(pw0.key_native_type, pw0.key_native_data, xq_, ple_key_win_, (int) N, (int) (HC * N),
                                n, (void*) s);
            }
            sk::bf16_gemv_fp32_mmvf_multi(ple_win_, N, pw0.value_bf16, ple_val_win_, N, N, N, n, (void*) s);
        }
        for (int t = 0; t < n && perr_ok; ++t) {
            StreamCtx& c = sm().at(rows_[t].stream_id);
            sk::PleWeights pw = c.ple.w;
            // wk->native_q8_1 is shared across ModelCore; redirect to hook-private xq_
            // to avoid a concurrent sA || sB race during Ping-Pong Layer-1 PLE without extra cudaMalloc.
            if (pw.key_native_q8_1 != nullptr) pw.key_native_q8_1 = xq_;
            if (batched) {
                pw.pre_key = ple_key_win_ + (size_t) t * (size_t) (HC * N);
                pw.pre_value = ple_val_win_ + (size_t) t * N;
            }
            if (!multi_write)
                sk::gr_write(R_ + (size_t) t * HC * N, bo_ + (size_t) t * N, inj2_ + (size_t) t * HC,
                             sk::GrShapes{N, HC, g.hc_lr}, R_ + (size_t) t * HC * N, (void*) s);
            sk::PleOut po{};
            po.normalized = (float*) ((uint8_t*) ple_scratch_win_ + sk::ple_block_scratch_bytes());
            po.result = R_ + (size_t) t * HC * N;
            float* hist = c.ple.hist;
            if (ple_batch_kv)
                sk::ple_block_projected(xn_ + (size_t) t * HC * N, z_ + (size_t) t * N, po.result, hist, pw, po,
                                        ple_scratch_win_, (void*) s, (int) N, (int) HC);
            else
                sk::ple_block(ple_win_ + (size_t) t * N, po.result, hist, pw, po, ple_scratch_win_, (void*) s,
                              (int) N, (int) HC);
            if (rows_[t].speculative && ple_norm_snap_) {
                // §342 M4-A: ple_history_advance is in place and ple_scratch_win_ is row-aliased, so the row
                // this advance consumes is copied out before the advance runs.  A rollback puts the history back
                // and replays exactly the kept rows' advances from here.
                // §344 M4-3A: the destination is row t of the HOOK-LEVEL snapshot, not slot j of the stream's
                // own buffer.  A captured graph bakes this address, so it has to be one the next window - with
                // other streams in these rows - shares.  commit_speculative reads the same rows by index.
                const size_t hc_dim = (size_t) g.hc_dim();
                if (cudaMemcpyAsync(ple_norm_snap_ + (size_t) t * hc_dim, po.normalized,
                                    hc_dim * sizeof(float), cudaMemcpyDeviceToDevice,
                                    s) != cudaSuccess) {
                    failed_ = true; err_ = "execute PLE: the normalized-row snapshot failed"; perr_ok = false;
                }
            }
            sk::ple_history_advance(hist, po.normalized, (void*) s, (int) (HC * N));
        }
        (void) perr_ok;
    }
    const bool loop_on = (loop_adapter_ != nullptr && loop_adapter_->active());
    const int loop_pass = (layer >= 0 && layer < (int) visit_repeat_.size()) ? visit_repeat_[(size_t) layer] : 0;
    if (loop_on) {
        const StrataLoopMeta& lm = loop_adapter_->meta();
        const size_t r_bytes = (size_t) n * (size_t) g.hc_dim() * sizeof(float);
        if (strata_loop_save_anchor_before(lm, (int) phys, loop_pass) && !win_all_bypass_) {
            if (cudaMemcpyAsync(loop_R_anchor_, R_, r_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                failed_ = true;
                err_ = "execute: loop save_anchor_before failed";
                return;
            }
        }
        if (strata_loop_run_workspace_entry(lm, (int) phys, loop_pass)) {
            if (cudaMemcpyAsync(R_, loop_R_anchor_, r_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                failed_ = true;
                err_ = "execute: loop workspace_entry copy failed";
                return;
            }
        }
        if (strata_loop_run_cross_pass_mixer(lm, (int) phys, loop_pass)) {
            if (!loop_adapter_->apply_cross_pass_mixer((int) phys, R_, loop_R_mprev_, loop_dn_, loop_tmp_,
                                                       n, (void*) s)) {
                failed_ = true;
                err_ = "execute: loop cross_pass_mixer failed";
                return;
            }
        }
    }
    bool prev_materialized = false;
    if (loop_on && !win_all_bypass_ && layer > 0) {
        const int prev_phys = (int) visit_phys_[(size_t) layer - 1];
        const int prev_pass = visit_repeat_[(size_t) layer - 1];
        prev_materialized = strata_loop_materialize_after(loop_adapter_->meta(), loop_adapter_->num_passes(),
                                                          prev_phys, prev_pass, true, (int) phys, loop_pass);
    }
    // verify.cpp:1590: the PLE block's gr_write already applied layer 0's FFN half into R, so layer 1's first
    // read must not fold it a second time (pending = l > 0 && !cvec().covers(l-1), and the flush covers it).
    const bool pending = layer > 0 && !(layer == 1 && ple_open()) && !prev_materialized;
    const bool q8_attn = gr_read_group(0, pending, inj2_, inj_);   // always false here (qcnt_ off)

    if (!qsa) {
        // ======================= GDN (verify.cpp:1660-1812, the batch_rec_ arms) =======================
        const sc::WeightRef* wqkv = need("attn_qkv.weight");
        const sc::WeightRef* wg = need("attn_gate.weight");
        const sc::WeightRef* wout = need("ssm_out.weight");
        const sc::WeightRef* wa = need("ssm_alpha.weight");
        const sc::WeightRef* wb = need("ssm_beta.weight");
        const sc::WeightRef* wc = need("ssm_conv1d.weight");
        const sc::WeightRef* wnm = need("ssm_norm.weight");
        const sc::WeightRef* wdt = need("ssm_dt.bias");
        const sc::WeightRef* wsa = need("ssm_a");
        if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return;
        if (!native_of(wqkv, "attn_qkv.weight") || !native_of(wg, "attn_gate.weight") ||
            !native_of(wout, "ssm_out.weight")) return;
        float* qkv = qkv_L_ + (size_t) gdn_i * MT_ * C;
        float* hb = h_L_ + (size_t) gdn_i * MT_ * C;
        float* gate = gate_L_ + (size_t) gdn_i * MT_ * HV;
        float* beta = beta_L_ + (size_t) gdn_i * MT_ * HV;
        const StreamStateBytes& sb = states_->bytes();
        if (!q8_attn) quant_in(mixed_, (int) N);
        const bool gdn_lora_qkv = lora_active && lora_->has_dense(phys, LoraTarget::kAttnQkv);
        const bool gdn_lora_gate = lora_active && lora_->has_dense(phys, LoraTarget::kAttnGate);
        const bool gdn_lora_batch = gdn_lora_qkv || gdn_lora_gate;
        if (gdn_lora_batch) {
            mm(wqkv, qkv, (int) N, (int) C);
            mm(wg, z_, (int) N, (int) ZV);
            lora_k::LoraDenseTarget tgts[2];
            int nt = 0;
            if (gdn_lora_qkv) tgts[nt++] = { qkv, (int) C, (int) (phys * (int64_t) LoraTarget::kDenseCount + (int64_t) LoraTarget::kAttnQkv) };
            if (gdn_lora_gate) tgts[nt++] = { z_, (int) ZV, (int) (phys * (int64_t) LoraTarget::kDenseCount + (int64_t) LoraTarget::kAttnGate) };
            if (!lora_k::dense_multi_add_f32(mixed_, lora_tmp_dev_, lora_->dense_descs_dev(), row_lora_v,
                                              n, (int) N, lora_->max_rank(), (int) lora_->dense_adapter_stride(),
                                              tgts, nt, (void*) s, hg_lora_fused_on())) {
                failed_ = true;
                err_ = "execute: GDN multi-target LoRA launch failed at visit " + std::to_string(layer);
            }
        } else {
            mm(wqkv, qkv, (int) N, (int) C);
        }
        if (failed_) return;
        // The conv: contiguous rows may be proposals for the same slot (the Verifier's batch_rec_ loop); in v2
        // every row is its own slot, so each row advances its own conv history and commits it.
        // §342 M4-A: a speculative run takes ONE launch with commit=false - the history is read, never written,
        // and h[t] is the causal conv over [history | qkv_0..qkv_t] for every row of the run.
        for (int t = 0; t < n; ) {
            if (!rows_[t].speculative) {
                StreamCtx& c = sm().at(rows_[t].stream_id);
                const float* cx = (float*) c.handle.gdn_conv + (size_t) gdn_i * sb.conv_floats_per_layer;
                sk::gdn_conv_l2_multi(cx, qkv + (size_t) t * C, (const float*) wc->data, hb + (size_t) t * C, (int) C,
                                      (int) (2 * HK), EPS, 1, (void*) s, 0, true);
                ++t;
                continue;
            }
            const int t0 = t;
            while (t < n && rows_[t].speculative && rows_[t].stream_id == rows_[t0].stream_id) ++t;
            StreamCtx& c = sm().at(rows_[t0].stream_id);
            const float* cx = (float*) c.handle.gdn_conv + (size_t) gdn_i * sb.conv_floats_per_layer;
            sk::gdn_conv_l2_multi(cx, qkv + (size_t) t0 * C, (const float*) wc->data, hb + (size_t) t0 * C, (int) C,
                                  (int) (2 * HK), EPS, t - t0, (void*) s, 0, false);
        }
        sk::gdn_ab_multi(mixed_, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                         (const float*) wsa->data, gate, beta, (int) N, (int) HV, n, (void*) s);
        if (!gdn_lora_batch) {
            mm(wg, z_, (int) N, (int) ZV);
            // M12-B Catch #4: apply attn_gate LoRA BEFORE z_spec_ D2D snapshot so commit_speculative replays LoRA z_.
            apply_dense_lora(LoraTarget::kAttnGate, mixed_, z_, (int) N, (int) ZV);
            if (failed_) return;
        }
        if (win_spec_ && z_spec_) {
            // §342 M4-A: z_ names this layer's projection only until the next layer overwrites it, and the
            // commit runs after the window.  One D2D copy per GDN layer of a SPEC window; nothing otherwise.
            if (cudaMemcpyAsync(z_spec_ + (size_t) gdn_i * MT_ * ZV, z_, (size_t) n * ZV * sizeof(float),
                                cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                failed_ = true; err_ = "execute: the speculative z copy failed"; return;
            }
        }
        // The recurrence: one state per row (the Verifier's per-slot gdn_step_norm_multi loop; a one-row window
        // keeps its token, so n_keep = one).  §342 M4-A: a speculative run takes ONE launch with n_keep =
        // nullptr - the verify half, which reads the state, writes y for every row of the run, and leaves the
        // state exactly as it found it (verify_kernels.hpp:53-65).
        for (int t = 0; t < n; ) {
            if (!rows_[t].speculative) {
                StreamCtx& c = sm().at(rows_[t].stream_id);
                float* stx = c.gdn_state_f32 + (size_t) gdn_i * sb.state_floats_per_layer;
                sk::gdn_step_norm_multi(stx, hb + (size_t) t * C, (int) C, gate + (size_t) t * HV,
                                        beta + (size_t) t * HV, z_ + (size_t) t * ZV, (const float*) wnm->data, EPS,
                                        y_ + (size_t) t * ZV, (int) HK, (int) HV, 1, one_dev_, (void*) s, 0, nullptr,
                                        gdn_silu);
                ++t;
                continue;
            }
            const int t0 = t;
            while (t < n && rows_[t].speculative && rows_[t].stream_id == rows_[t0].stream_id) ++t;
            StreamCtx& c = sm().at(rows_[t0].stream_id);
            float* stx = c.gdn_state_f32 + (size_t) gdn_i * sb.state_floats_per_layer;
            sk::gdn_step_norm_multi(stx, hb + (size_t) t0 * C, (int) C, gate + (size_t) t0 * HV,
                                    beta + (size_t) t0 * HV, z_ + (size_t) t0 * ZV, (const float*) wnm->data, EPS,
                                    y_ + (size_t) t0 * ZV, (int) HK, (int) HV, t - t0, nullptr, (void*) s, 0, nullptr,
                                    gdn_silu);
        }
        quant_in(y_, (int) ZV);
        mm(wout, bo_, (int) ZV, (int) N);
        apply_dense_lora(LoraTarget::kSsmOut, y_, bo_, (int) ZV, (int) N);
        if (failed_) return;
        for (size_t r = 0; r < rows_.size(); ++r) {
            if (rows_[r].speculative) continue;   // §342 M4-A: the verify half leaves the durable state alone
            StreamCtx& c = sm().at(rows_[r].stream_id);
            if (!gdn_state_out(c, gdn_i, s)) { failed_ = true; err_ = "gdn_state_out failed"; return; }
        }
    } else {
        // ======================= QSA / Dense GQA (verify.cpp:1812-2232, the batch_rec_ arms) =======================
        const sc::WeightRef* wik = has_idx ? need("indexer.k_proj.weight") : nullptr;
        const sc::WeightRef* wq = need("attn_q.weight");
        const sc::WeightRef* wk = need("attn_k.weight");
        const sc::WeightRef* wv = need("attn_v.weight");
        const sc::WeightRef* wo = need("attn_output.weight");
        const sc::WeightRef* wiq = has_idx ? need("indexer.q_proj.weight") : nullptr;
        const sc::WeightRef* wqn = need("attn_q_norm.weight");
        const sc::WeightRef* wkn = need("attn_k_norm.weight");
        const sc::WeightRef* wiqn = has_idx ? need("indexer.q_norm.weight") : nullptr;
        const sc::WeightRef* wikn = has_idx ? need("indexer.k_norm.weight") : nullptr;
        if (!wq || !wk || !wv || !wo || !wqn || !wkn) return;
        if (has_idx && (!wik || !wiq || !wiqn || !wikn)) return;
        if (!native_of(wq, "attn_q.weight") || !native_of(wk, "attn_k.weight") || !native_of(wv, "attn_v.weight") ||
            !native_of(wo, "attn_output.weight")) return;
        sc::QsaState& st0 = sm().at(rows_[0].stream_id).qsa[(size_t) qsa_i];
        // v0.3.5 Lane 1b (V1c): the window's M-RoPE table is named, and here it is null.  The positions handed to
        // these lambdas already carry the interleaved advance (begin_window stages cell + mrope_delta into pos_dev_,
        // and the commit and drafter appends read that staging), so the shipped one-position law is the right law
        // for a window, and no window launch can pick up a chunk table another stream's pass owns.
        auto norm_rope_on = [&](float* data, const sc::WeightRef* norm, int rows, int cols, const int32_t* pos) {
            if (sk::native_qsa_enabled())
                sk::native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, (void*) s);
            else
                sk::rms_norm_weighted(data, (const float*) norm->data, rows, cols, EPS, (void*) s);
            if (sk::native_rope_enabled())
                sk::native_rope_apply(data, data, rows, cols, (int) sh_.n_rot, rope_, pos, (void*) s, nullptr);
            else
                sk::rope_neox_apply(data, data, rows, cols, (int) sh_.n_rot, st0.cos_tab, st0.sin_tab, pos, (void*) s,
                                    nullptr);
        };
        const bool fuse_nr = sk::native_qsa_enabled() && sk::native_rope_enabled() &&
                             sk::native_norm_rope_usable((int) HD, (int) sh_.n_rot);
        auto norm_rope = [&](float* data, const sc::WeightRef* norm, int rows, int cols, const int32_t* pos) {
            if (fuse_nr && sk::native_norm_rope_usable(cols, (int) sh_.n_rot)) {
                sk::native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols,
                                             (int) sh_.n_rot, EPS, rope_, pos, (void*) s, nullptr);
                return;
            }
            norm_rope_on(data, norm, rows, cols, pos);
        };
        float* idx_raw = has_idx ? (idx_raw_L_ + (size_t) qsa_i * MT_ * ID) : nullptr;
        static const bool qb_q4 = env_on("STRATA_DF_QB_Q4", true);
        static const bool dec_batch = env_on("STRATA_DEC_BATCH", true);
        const bool qb = dec_batch && n > 1 && sk::native_qsa_enabled() && sk::native_rope_enabled() &&
                        (!st0.kv_q4 || qb_q4);
        const int32_t* pos_k = pos_dev_ + MT_ * NH;
        const int32_t* pos_i = pos_dev_ + MT_ * (NH + NKV);
        if (!q8_attn) quant_in(mixed_, (int) N);
        // The indexer's keys (QSA only), then the K/V projections, their norms and RoPE, and the KV append.
        if (has_idx) {
            if (qb)
                sk::bf16_gemv_fp32_mmvf_multi(mixed_, N, (const uint16_t*) wik->data, idx_raw, ID, N, ID, n, (void*) s);
            else
                for (int t = 0; t < n; ++t)
                    sk::bf16_gemv_fp32_mmvf(mixed_ + (size_t) t * N, (const uint16_t*) wik->data, idx_raw + (size_t) t * ID,
                                            (int) N, (int) ID, (void*) s);
        }
        const bool qsa_lora_k = lora_active && lora_->has_dense(phys, LoraTarget::kAttnK);
        const bool qsa_lora_v = lora_active && lora_->has_dense(phys, LoraTarget::kAttnV);
        const bool qsa_lora_q = lora_active && lora_->has_dense(phys, LoraTarget::kAttnQ);
        const bool qsa_lora_batch = qsa_lora_k || qsa_lora_v || qsa_lora_q;
        if (qsa_lora_batch) {
            mm(wk, kcur_, (int) N, (int) (NKV * HD));
            mm(wv, vcur_, (int) N, (int) (NKV * HD));
            mm(wq, qfull_, (int) N, (int) (NH * 2 * HD));
            lora_k::LoraDenseTarget tgts[3];
            int nt = 0;
            if (qsa_lora_k) tgts[nt++] = { kcur_, (int) (NKV * HD), (int) (phys * (int64_t) LoraTarget::kDenseCount + (int64_t) LoraTarget::kAttnK) };
            if (qsa_lora_v) tgts[nt++] = { vcur_, (int) (NKV * HD), (int) (phys * (int64_t) LoraTarget::kDenseCount + (int64_t) LoraTarget::kAttnV) };
            if (qsa_lora_q) tgts[nt++] = { qfull_, (int) (NH * 2 * HD), (int) (phys * (int64_t) LoraTarget::kDenseCount + (int64_t) LoraTarget::kAttnQ) };
            if (!lora_k::dense_multi_add_f32(mixed_, lora_tmp_dev_, lora_->dense_descs_dev(), row_lora_v,
                                              n, (int) N, lora_->max_rank(), (int) lora_->dense_adapter_stride(),
                                              tgts, nt, (void*) s, hg_lora_fused_on())) {
                failed_ = true;
                err_ = "execute: QSA multi-target LoRA launch failed at visit " + std::to_string(layer);
            }
        } else {
            mm(wk, kcur_, (int) N, (int) (NKV * HD));
            mm(wv, vcur_, (int) N, (int) (NKV * HD));
        }
        if (failed_) return;
        if (qb) norm_rope(kcur_, wkn, (int) (n * NKV), (int) HD, pos_k);
        else for (int t = 0; t < n; ++t)
            norm_rope(kcur_ + (size_t) t * NKV * HD, wkn, (int) NKV, (int) HD, pos_dev_ + t * NH);
        if (st0.kv_rot) {   // K and V rotated before they are stored (kv_q4.hpp); int8 KV: never
            sk::fwht256_inplace_cuda(kcur_, (int64_t) n * NKV, (void*) s);
            sk::fwht256_inplace_cuda(vcur_, (int64_t) n * NKV, (void*) s);
        } else if (st0.kv_hybrid) {
            sk::fwht256_inplace_cuda(vcur_, (int64_t) n * NKV, (void*) s);
        }
        // The queries: the projection, the q|gate split, norm + RoPE, the rotation.
        if (!qsa_lora_batch) {
            mm(wq, qfull_, (int) N, (int) (NH * 2 * HD));
            if (failed_) return;
        }
        if (qb) {
            if (fuse_nr)
                sk::native_qsa_rms_norm_rope(qfull_, (int) (2 * HD), (const float*) wqn->data, qcur_, (int) (n * NH), (int) HD,
                                             (int) sh_.n_rot, EPS, rope_, pos_dev_, (void*) s, nullptr);
            else {
                sk::copy_rows_strided(qcur_, qfull_, (int64_t) n * NH, HD, 2 * HD, (void*) s);
                norm_rope(qcur_, wqn, (int) (n * NH), (int) HD, pos_dev_);
            }
            if (st0.kv_rot) sk::fwht256_inplace_cuda(qcur_, (int64_t) n * NH, (void*) s);
        } else {
            for (int t = 0; t < n; ++t) {
                if (fuse_nr)
                    sk::native_qsa_rms_norm_rope(qfull_ + (size_t) t * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data,
                                                 qcur_ + (size_t) t * NH * HD, (int) NH, (int) HD, (int) sh_.n_rot, EPS,
                                                 rope_, pos_dev_ + t * NH, (void*) s, nullptr);
                else {
                    sk::copy_rows_strided(qcur_ + (size_t) t * NH * HD, qfull_ + (size_t) t * NH * 2 * HD, NH, HD, 2 * HD,
                                          (void*) s);
                    norm_rope(qcur_ + (size_t) t * NH * HD, wqn, (int) NH, (int) HD, pos_dev_ + t * NH);
                }
                if (st0.kv_rot) sk::fwht256_inplace_cuda(qcur_ + (size_t) t * NH * HD, NH, (void*) s);
            }
        }
        // The indexer's query (QSA only).
        if (has_idx) {
            if (qb) {
                sk::bf16_gemv_fp32_mmvf_multi(mixed_, N, (const uint16_t*) wiq->data, qidx_, IQ * ID, N, IQ * ID, n,
                                              (void*) s);
                norm_rope(qidx_, wiqn, (int) (n * IQ), (int) ID, pos_i);
            } else {
                for (int t = 0; t < n; ++t) {
                    float* qx = qidx_ + (size_t) t * IQ * ID;
                    sk::bf16_gemv_fp32_mmvf(mixed_ + (size_t) t * N, (const uint16_t*) wiq->data, qx, (int) N,
                                            (int) (IQ * ID), (void*) s);
                    norm_rope(qx, wiqn, (int) IQ, (int) ID, pos_dev_ + t * NH);
                }
            }
        }
        auto attn_pools = [this, qsa_i, has_idx](const sc::QsaState& st, const StreamCtx& c) {
            sk::QsaAttnPools p{};
            p.page_table = st.page_table;
            // v0.4.0 M14 (§590): the SPLIT postures are selected by the POOL'S OWN format, not by a flag pair, because
            // the geometry the pages were carved from is the only authority on what the four arenas hold.  The nibble
            // planes live in k_q/v_q and k_scale/v_scale - the same fields the INT8 posture uses, at the strides
            // KvPageGeometry::from_spec derived for the format - and `kv_q4_split` names the layout to the attention
            // kernels (2 = K8V4: int8 K + nibble V, 3 = K4V4: nibbles both sides; qsa_decode_attn.hpp:23-40, and the
            // decode kernel's attn_kv_mode maps them to its modes 5 and 4, the prompt dispatch to its 6 and 5).  The
            // two packed arms below are UNTOUCHED and stay reachable exactly as they were: they answer the packed
            // block_q4_0 postures of the other lanes, which a pool carved as int8 or as a split format keeps
            // addressing through their own planes (p.k_q4/p.v_q4), never through these four.
            const KvFormat fmt = kv_->geometry().kv_format;
            if (fmt == KvFormat::kK8V4 || fmt == KvFormat::kQ4) {
                p.k_q = st.k_q; p.v_q = st.v_q; p.k_scale = st.k_scale; p.v_scale = st.v_scale;
                p.kv_q4_split = fmt == KvFormat::kK8V4 ? 2 : 3;
            }
            else if (st.kv_hybrid) { p.k_q = st.k_q; p.k_scale = st.k_scale; p.v_q4 = st.v_q4; }
            else if (st.kv_q4) { p.k_q4 = st.k_q4; p.v_q4 = st.v_q4; }
            else if (st.kv_int8) { p.k_q = st.k_q; p.v_q = st.v_q; p.k_scale = st.k_scale; p.v_scale = st.v_scale; }
            else { p.k_pool = st.k_pool; p.v_pool = st.v_pool; }
            basin_pools(qsa_i, c, p, false);
            if (has_idx && cfg_.qsa_tail_residual && kv_->moments_enabled()) {
                p.tail_vram_moments = kv_->moments_base();
                p.tail_basin_moments = (basin_ != nullptr && basin_->moments_enabled()) ? basin_->moments_base() : nullptr;
                p.tail_slot_tab = c.slot_tab[(size_t) qsa_i];
                p.tail_n_qsa_layers = (int32_t) n_qsa_;
                p.tail_qsa_layer = (int32_t) qsa_i;
                p.tail_page_tokens = (int32_t) kv_->geometry().page_tokens;
                p.tail_beta = cfg_.qsa_tail_beta;
            }
            return p;
        };
        for (int t = 0; t < n; ++t) {
            StreamCtx& cx = sm().at(rows_[t].stream_id);
            sc::QsaState& sx = cx.qsa[(size_t) qsa_i];
            if (sx.kv_mode != 0) { failed_ = true; err_ = "execute: KV streaming is not wired in the v2 core"; return; }
            if (kv_->geometry().kv_format == KvFormat::kK8V4 || kv_->geometry().kv_format == KvFormat::kQ4) {
                // v0.4.0 M14 (§590): the split append.  The K/V rotation this lane already ran (:3688-3693 - K4V4
                // rotates both, K8V4 rotates V only, exactly kv_q4.hpp:81-84's contract) put the rows in the posture's
                // own basis, and these writers quantize what they are handed.  No host mirror: st.host is bound empty
                // (:1148) and KV streaming is refused for this posture below, so a split page has no host copy to keep
                // and KvSplitHostPools stays the nullptr default kv_q4.hpp documents.
                if (kv_->geometry().kv_format == KvFormat::kK8V4)
                    sk::kv_append_k8v4_split_step(sx.k_q, sx.v_q, sx.k_scale, sx.v_scale, sx.page_table,
                                                  step_dev_ + t * sk::kStepCount, kcur_ + (size_t) t * NKV * HD,
                                                  vcur_ + (size_t) t * NKV * HD, sh_, (void*) s);
                else
                    sk::kv_append_q4_split_step(sx.k_q, sx.v_q, sx.k_scale, sx.v_scale, sx.page_table,
                                                step_dev_ + t * sk::kStepCount, kcur_ + (size_t) t * NKV * HD,
                                                vcur_ + (size_t) t * NKV * HD, sh_, (void*) s);
            } else {
                sk::kv_append_q8_step(sx.k_q, sx.v_q, sx.k_scale, sx.v_scale, sx.page_table,
                                      step_dev_ + t * sk::kStepCount, kcur_ + (size_t) t * NKV * HD,
                                      vcur_ + (size_t) t * NKV * HD, sh_, (void*) s, &sx.host);
            }
            if (has_idx) {
                const sk::QsaIndexerBuffers ib{sx.idx_tail, sx.idx_dead, sx.idx_pooled, sx.idx_block_pos};
                sk::native_qsa_indexer_append(idx_raw + (size_t) t * ID, step_dev_ + t * sk::kStepCount + sk::kStepPos, 0,
                                              (const float*) wikn->data, EPS, ib, sh_, sx.max_cells, rope_, (void*) s,
                                              // v0.3.5 V1.1/V1.2: the decode row's rotary position from the staged
                                              // pos_dev_ Q block (row t, the NH stride begin_window uploaded at);
                                              // delta 0 staged the cells, so the pure-text decode is bit-identical.
                                              pos_dev_ + (size_t) t * NH,
                                              nullptr);   // v0.3.5 Lane 1b (V1c): a decode row names no chunk table
                sk::qsa_block_scores(sx.idx_pooled, sx.idx_dead, qidx_ + (size_t) t * IQ * ID, step_dev_ + t * sk::kStepCount,
                                     1, max_blocks_, sh_, scores_ + (size_t) t * max_blocks_, (void*) s);
                sk::qsa_block_topk(scores_ + (size_t) t * max_blocks_, step_dev_ + t * sk::kStepCount, 1, max_blocks_, cap_,
                                   sh_, sel_ + (size_t) t * cap_, (void*) s);
                sk::qsa_decode_attn_batch(qcur_ + (size_t) t * NH * HD, attn_pools(sx, cx), sel_ + (size_t) t * cap_,
                                          step_dev_ + t * sk::kStepCount, cap_, sh_,
                                          attn_scratch_ + (size_t) t * attn_scratch_floats_, attn_ + (size_t) t * NH * HD, 1,
                                          (void*) s);
            } else {
                // M10-B2 dense causal GQA: ids == nullptr triggers bounded-split dense mode over [0, step[kStepNKv]).
                sk::qsa_decode_attn_batch(qcur_ + (size_t) t * NH * HD, attn_pools(sx, cx), nullptr,
                                          step_dev_ + t * sk::kStepCount, cap_, sh_,
                                          attn_scratch_ + (size_t) t * attn_scratch_floats_, attn_ + (size_t) t * NH * HD, 1,
                                          (void*) s);
            }
        }
        // v0.4.0 M14 (§590) THE INVERSE-HADAMARD GAP, FIXED.  A lane that stores ROTATED V must rotate the attention
        // output back: the output is the probability-weighted mix of the stored rows, so it lives in whatever basis
        // the V plane was written in.  The shipped code rotated V for the hybrid posture at :3692 and applied the
        // inverse only under kv_rot (:3808 as it stood), which is consistent for the packed K4V4 posture - where the
        // same flag also rotates q at :3706 - and wrong for any lane that set kv_hybrid without kv_rot: pre-M14 the
        // pair never occurred in this lane (bind_stream set kv_int8 alone), so no shipped receipt carries the bug, and
        // the K8V4 posture wired here is the first lane that would.  kv_q4.hpp:81-84 states the contract this closes -
        // K8V4 leaves K unrotated INT8, quantizes ROTATED V, and "the caller only rotates the output back
        // (layer.cpp st.kv_rot || st.kv_hybrid)".  K4V4 (kv_rot) is unchanged; kInt8 sets neither flag and stays out.
        if (st0.kv_rot || st0.kv_hybrid) sk::fwht256_inplace_cuda(attn_, (int64_t) n * NH, (void*) s);   // back: H^-1 = H
        if (qb) sk::native_qsa_gate_apply(attn_, qfull_, attn32_, (int) (n * NH), (int) HD, (void*) s);
        else for (int t = 0; t < n; ++t)
            sk::native_qsa_gate_apply(attn_ + (size_t) t * NH * HD, qfull_ + (size_t) t * NH * 2 * HD,
                                      attn32_ + (size_t) t * NH * HD, (int) NH, (int) HD, (void*) s);
        quant_in(attn32_, (int) (NH * HD));
        mm(wo, bo_, (int) (NH * HD), (int) N);
        apply_dense_lora(LoraTarget::kAttnO, attn32_, bo_, (int) (NH * HD), (int) N);
        if (failed_) return;
    }

    if (loop_on && !win_all_bypass_ && loop_adapter_->has_block_lora((int) phys, loop_pass)) {
        if (!loop_adapter_->apply_block_lora((int) phys, loop_pass, /*is_mlp=*/false, mixed_, bo_,
                                             loop_flag_dev_, loop_tmp_, n, (void*) s)) {
            failed_ = true;
            err_ = "execute: loop attn block LoRA failed";
            return;
        }
    }
    // ---- the FFN-side read, then the router (verify.cpp:2178-2232).  STRATA_LFUSE default off: the shared
    // expert's gate row does NOT ride in the router launch (sg_ready stays false, the flag word is 0).
    const bool q8_ffn = gr_read_group(1, true, inj_, inj2_);
    (void) q8_ffn;
    const sc::WeightRef* w_router = model_->weights().find((bp + "ffn_gate_inp.weight").c_str());
    static const bool dec_batch_r = env_on("STRATA_DEC_BATCH", true);
    try {
        if (!w_router) { failed_ = true; err_ = "execute: ffn_gate_inp.weight is missing"; return; }
        if (dec_batch_r && n > 1 && sk::native_router_enabled() && NE == 512 && K == 10) {
            sk::bf16_gemv_fp32_mmvf_multi(mixed_, N, (const uint16_t*) w_router->data, router_logits_, NE, N, NE, n,
                                          (void*) s);
            sk::native_router_top10_multi(router_logits_, ids_dev_, w_dev_, n, (void*) s);
        } else if (NE == 512 && K == 10) {
            for (int t = 0; t < n; ++t) {
                sk::bf16_gemv_fp32_mmvf(mixed_ + (size_t) t * N, (const uint16_t*) w_router->data,
                                        router_logits_ + (size_t) t * NE, (int) N, (int) NE, (void*) s);
                sk::native_router_top10(router_logits_ + (size_t) t * NE, ids_dev_ + t * K, w_dev_ + t * K, (void*) s);
            }
        } else if (sk::native_router_topk_supported((int) NE, (int) K)) {
            if (dec_batch_r && n > 1)
                sk::bf16_gemv_fp32_mmvf_multi(mixed_, N, (const uint16_t*) w_router->data, router_logits_, NE, N, NE, n,
                                              (void*) s);
            else
                for (int t = 0; t < n; ++t)
                    sk::bf16_gemv_fp32_mmvf(mixed_ + (size_t) t * N, (const uint16_t*) w_router->data,
                                            router_logits_ + (size_t) t * NE, (int) N, (int) NE, (void*) s);
            sk::native_router_topk(router_logits_, ids_dev_, w_dev_, (int) NE, (int) K, n, (void*) s);
        } else {
            if (dec_batch_r && n > 1)
                sk::bf16_gemv_fp32_mmvf_multi(mixed_, N, (const uint16_t*) w_router->data, router_logits_, NE, N, NE, n,
                                              (void*) s);
            else
                for (int t = 0; t < n; ++t)
                    sk::bf16_gemv_fp32_mmvf(mixed_ + (size_t) t * N, (const uint16_t*) w_router->data,
                                            router_logits_ + (size_t) t * NE, (int) N, (int) NE, (void*) s);
            sk::router_top10(router_logits_, n, (int) NE, (int) K, ids_dev_, w_dev_, (void*) s);
        }
    } catch (const std::exception& e) {
        failed_ = true; err_ = "execute router layer " + std::to_string(layer) + ": " + e.what(); return;
    }

    // §331f: STRATA_ROUTE_PRIOR=lambda (opt-in, changes the output) - the shipped engine's cache-conditioned
    // routing, the same kernel entry it calls for a verify window at verify.cpp:2235 (route_prior.cu, arXiv
    // 2412.00099 untrained): the top-10 is picked AGAIN from this layer's logits with `lambda` added to the logit
    // of every expert the tier already holds.  The SELECTION is biased; the WEIGHTS stay the router's own
    // (softmax over the unbiased 512, renormalised over the 10 picked), so the prior moves which experts run,
    // not how much they count.  WHY HERE: after the router and before the publish below, so ids_/w_ carry the
    // prior's choice into the pool plan, the tier hit counters and res_svc_.note() - what is measured is what
    // actually ran, and the residency law then learns from the routing the prior produced.  Unset env resolves
    // to lambda 0 (route_prior_default has been 0 on every card since 2026-10-29, #4402) and this block never
    // executes: the unset path is byte-identical, which is the owner rule and the units control gate.
    // The kernel reads this layer's residency row from res_dev_, the device mirror of res_ (see sync_res_dev):
    // a memcpy on this same stream, never a wait node.
    if (route_prior_ > 0.0f && NE == 512 && K == 10 && res_dev_ != nullptr) {
        // §337 (1): with the lazy gather on, begin_window already pushed the mirror for this window (it runs the
        // same call once, ahead of layer 0), and `res_dirty_` is false for the whole window after that - a tier
        // restore retargets at a window boundary, never between two layers of one window.  The call is gated off
        // here on purpose: a memcpy whose HOST-side fill runs only during capture would replay stale bytes.
        // With the switch off this is the 811df2e1 per-layer site, unchanged.
        if (!idx_lazy_gather_ && res_dirty_ && !sync_res_dev(s, err_)) { failed_ = true; return; }
        sk::route_prior_top10(router_logits_, res_dev_ + (size_t) phys * (size_t) NE, route_prior_,
                              ids_dev_, w_dev_, n, (void*) s);
    }

    // M12-B: post-routing GPU MoE LoRA runs inside execute_pre_body() (captured inside §337/§344 CUDA graph)
    // directly over (mixed_, ids_dev_, w_dev_) into moe_lora_out_dev_, bypassing the CPU IQ3 pool completely;
    // fetch() folds moe_lora_out_dev_ into bo_ right after native_moe_combine.
    if (lora_active && lora_->has_moe(phys)) {
        if (!lora_k::moe_post_route_f32(mixed_, ids_dev_, w_dev_, moe_lora_out_dev_, lora_moe_tmp_dev_,
                                        lora_->moe_descs_dev(), row_lora_v, n, (int) N, (int) K,
                                        lora_->max_rank(), (int) lora_->moe_adapter_stride(), (int) phys,
                                        /*accumulate_into_out=*/false, (void*) s)) {
            failed_ = true;
            err_ = "execute: post-routing MoE LoRA launch failed at visit " + std::to_string(layer);
            return;
        }
    }


    // ---- the publish: x/ids/weights to pinned staging, the event marking the crossing.  No GPU wait node
    // anywhere: the host waits on the event in fetch(), the pool runs on the CPU, the GPU goes to the shared
    // expert below.  (The shipped doorbell's pinned publish is the same three spans; the rings/plan machinery
    // behind it feeds the GPU grouped launch, which the parity path does not run.)
    if (cudaMemcpyAsync(h_x_, mixed_, (size_t) n * N * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaMemcpyAsync(ids_dst ? ids_dst : h_ids_, ids_dev_, (size_t) n * K * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaMemcpyAsync(h_w_, w_dev_, (size_t) n * K * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess) {
        failed_ = true; err_ = "execute: the publish staging failed"; return;
    }
}

// §337: the eager half of the layer, run after the block front whether that front was issued eagerly or replayed
// from a graph.  The event and the fork/join are the same calls in the same order as the 811df2e1 body.
void CompositionHook::post_publish(int layer, cudaStream_t s) {
    if (failed_) return;
    if (loop_skip_visit(layer)) return;
    const int n = (int) rows_.size();
    const sc::ModelGeometry& g = model_->geometry();
    const int64_t N = g.n_embd, NFF = g.n_ff_shexp;
    if (cudaEventRecord(ev_pub_, s) != cudaSuccess) {
        failed_ = true; err_ = "execute: the publish staging failed"; return;
    }

    // ---- the shared expert (verify.cpp:2270-2312), forked onto its own stream after the publish - the
    // shipped STRATA_SH_FORK_LATE order (publish first, then fork), so the pool's wall time overlaps it.
    const int64_t phys = visit_phys_[(size_t) layer];
    const std::string bp = "blk." + std::to_string(phys) + ".";
    auto need = [&](const char* name) -> const sc::WeightRef* {
        const sc::WeightRef* w = model_->weights().find((bp + name).c_str());
        if (!w && !failed_) { failed_ = true; err_ = "execute layer " + std::to_string(layer) + ": " + bp + name +
                                                     " is not in the dense table"; }
        return w;
    };
    auto native_of = [&](const sc::WeightRef* w, const char* name) -> bool {
        if (!w) return false;
        if (!w->native_data) {
            failed_ = true;
            err_ = "execute layer " + std::to_string(layer) + ": " + bp + name +
                   " has no native image (the oracle runs the native pack; so must this core)";
            return false;
        }
        return true;
    };
    const sc::WeightRef* wgi = need("ffn_gate_inp_shexp.weight");
    const sc::WeightRef* wsg = need("ffn_gate_shexp.weight");
    const sc::WeightRef* wsu = need("ffn_up_shexp.weight");
    const sc::WeightRef* wsd = need("ffn_down_shexp.weight");
    if (!wgi || !wsg || !wsu || !wsd) return;
    if (!native_of(wsg, "ffn_gate_shexp.weight") || !native_of(wsu, "ffn_up_shexp.weight") ||
        !native_of(wsd, "ffn_down_shexp.weight")) return;
    sk::NativeSharedWeights nsw;
    nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
    nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
    nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
    nsw.q8_1 = xq_;
    if (cudaEventRecord(ev_sh_fork_, s) != cudaSuccess ||
        cudaStreamWaitEvent(sh_stream_, ev_sh_fork_, 0) != cudaSuccess) {
        failed_ = true; err_ = "execute: the shared-expert fork could not join"; return;
    }
    try {
        bool any_sh_lora_row = false;
        if (lora_ && lora_->active() && lora_->has_shared_expert(phys) &&
            h_row_lora_ && win_lora_ids_dev_ && lora_sh_tmp_dev_) {
            const int32_t* h_row = h_row_lora_ + (size_t) layer * (size_t) MT_;
            for (int t = 0; t < n; ++t) {
                if (h_row[t] > 0) { any_sh_lora_row = true; break; }
            }
        }
        if (any_sh_lora_row) {
            // M12-B Catch #5 + Phase 2b bit-exact base-row law: split shared-expert path on sh_stream_ using
            // dedicated lora_sh_tmp_dev_.  Uses sk::native_swiglu_quantize_q8_1 (non-mutating on sh_gate_/sh_up_)
            // and lora_k::sigmoid_scale_rows_f32 (matching shared_expert.cu:186) so lora_id==0 rows stay 0.000e+00
            // bit-exact to sk::shared_expert_multi even inside mixed [base, lora1] wide batches.
            static const bool fused_swiglu_q81 = [] {
                const char* v = std::getenv("STRATA_FUSED_SWIGLU_Q81");
                return v == nullptr || std::atoi(v) != 0;
            }();
            const int32_t* row_lora_v = win_lora_ids_dev_ + (size_t) layer * (size_t) MT_;
            const int stride = (int) lora_->dense_adapter_stride();
            const bool fused_lora = hg_lora_fused_on();
            auto sh_lora = [&](LoraTarget tgt, const float* x, float* y, int in_d, int out_d) -> bool {
                if (!lora_->has_dense(phys, tgt)) return true;
                const int toff = (int) (phys * (int64_t) LoraTarget::kDenseCount + (int64_t) tgt);
                return lora_k::dense_add_f32(x, y, lora_sh_tmp_dev_, lora_->dense_descs_dev(), row_lora_v,
                                             n, in_d, out_d, lora_->max_rank(), stride, toff, (void*) sh_stream_,
                                             fused_lora);
            };
            sk::native_quantize_q8_1(mixed_, xq_, (int) N, n, (void*) sh_stream_);
            sk::native_mmvq(wsg->native_type, wsg->native_data, xq_, sh_gate_, (int) N, (int) NFF, n, (void*) sh_stream_);
            sk::native_mmvq(wsu->native_type, wsu->native_data, xq_, sh_up_, (int) N, (int) NFF, n, (void*) sh_stream_);
            {
                lora_k::LoraDenseTarget sh_tgts[2];
                int sh_nt = 0;
                if (lora_->has_dense(phys, LoraTarget::kShGate))
                    sh_tgts[sh_nt++] = { sh_gate_, (int) NFF, (int) (phys * (int64_t) LoraTarget::kDenseCount + (int64_t) LoraTarget::kShGate) };
                if (lora_->has_dense(phys, LoraTarget::kShUp))
                    sh_tgts[sh_nt++] = { sh_up_, (int) NFF, (int) (phys * (int64_t) LoraTarget::kDenseCount + (int64_t) LoraTarget::kShUp) };
                if (sh_nt > 0 && !lora_k::dense_multi_add_f32(mixed_, lora_sh_tmp_dev_, lora_->dense_descs_dev(),
                                                              row_lora_v, n, (int) N, lora_->max_rank(), stride,
                                                              sh_tgts, sh_nt, (void*) sh_stream_, fused_lora)) {
                    failed_ = true; err_ = "post_publish: shared gate/up LoRA failed"; return;
                }
            }
            if (fused_swiglu_q81) {
                sk::native_swiglu_quantize_q8_1(sh_gate_, sh_up_, xq_, (int) NFF, n, (void*) sh_stream_);
                if (lora_->has_dense(phys, LoraTarget::kShDown)) {
                    if (!lora_k::swiglu_pair_f32(sh_gate_, sh_up_, sh_gate_, n, (int) NFF, (void*) sh_stream_)) {
                        failed_ = true; err_ = "post_publish: shared swiglu failed"; return;
                    }
                }
            } else {
                if (!lora_k::swiglu_pair_f32(sh_gate_, sh_up_, sh_gate_, n, (int) NFF, (void*) sh_stream_)) {
                    failed_ = true; err_ = "post_publish: shared swiglu failed"; return;
                }
                sk::native_quantize_q8_1(sh_gate_, xq_, (int) NFF, n, (void*) sh_stream_);
            }
            sk::native_mmvq(wsd->native_type, wsd->native_data, xq_, shared_, (int) NFF, (int) N, n, (void*) sh_stream_);
            if (!sh_lora(LoraTarget::kShDown, sh_gate_, shared_, (int) NFF, (int) N)) {
                failed_ = true; err_ = "post_publish: shared down LoRA failed"; return;
            }
            if (n > 1)
                sk::bf16_gemv_fp32_mmvf_multi(mixed_, N, (const uint16_t*) wgi->data, sh_g_, 1, N, 1, n, (void*) sh_stream_);
            else
                sk::bf16_gemv_fp32_mmvf(mixed_, (const uint16_t*) wgi->data, sh_g_, (int) N, 1, (void*) sh_stream_);
            if (!lora_k::sigmoid_scale_rows_f32(shared_, sh_g_, n, (int) N, (void*) sh_stream_)) {
                failed_ = true; err_ = "post_publish: shared sigmoid scale failed"; return;
            }
        } else {
            // shared_expert_native_bf16 is pinned on (the --native toggle set), so the f32->bf16 bulk conversion is
            // skipped exactly as the shipped code skips it; the flag word is 0 (no lfuse, no sg gate).
            sk::shared_expert_multi(n, mixed_, nullptr, nsw, (const uint16_t*) wgi->data, sh_gate_, sh_up_, sh_g_,
                                    shared_, N, NFF, (void*) sh_stream_, nullptr, 0);
        }
    } catch (const std::exception& e) {
        failed_ = true; err_ = "execute shared expert layer " + std::to_string(layer) + ": " + e.what(); return;
    }
    if (cudaEventRecord(ev_sh_join_, sh_stream_) != cudaSuccess) {
        failed_ = true; err_ = "execute: the shared-expert join could not be recorded"; return;
    }
}

// The plan the pool published becomes a grouped launch on the fetch stream: one H2D copy of the plan block,
// then native_expert_grouped writing this window's hit rows into hit_out_.  This runs INSIDE the pool dispatch
// (the pool publishes before it starts its own jobs), so the GPU's experts and the CPU's misses are in flight
// together.  A memcpy and a launch: no wait node, no doorbell.
void CompositionHook::publish_hit_plan(void* ctx) {
    CompositionHook& h = *(CompositionHook*) ctx;
    if (h.failed_) return;
    cudaStream_t s = h.pub_stream_;
    h.pub_entries_ = h.sink_.counts[1];
    if (cudaMemcpyAsync(h.plan_dev_, h.h_plan_.data(), h.h_plan_.size() * sizeof(int32_t),
                        cudaMemcpyHostToDevice, s) != cudaSuccess) {
        h.failed_ = true; h.err_ = "publish_hit_plan: the plan copy failed"; return;
    }
    if (h.sink_.counts[1] <= 0) return;   // nothing resident this layer: no GPU work
    const sc::ModelGeometry& g = h.model_->geometry();
    const auto& lay = sk::cpu::expert_layout();
    const auto& f = lay.fmt[(size_t) h.disp_.layers];
    sk::NativeExpertLayout L = sk::native_expert_layout(f.gu_type, f.d_type, g.n_embd, g.n_ff);
    if (f.had_d) { L.had_block = f.had_block; L.d_signs = h.had_sh_; }
    int32_t* cnt = h.plan_dev_;
    int32_t* gs = h.plan_dev_ + 4;
    int32_t* dst = h.plan_dev_ + 4 + (h.sink_.cap + 1);
    int32_t* tok = dst + h.sink_.cap;
    unsigned long long* gp = (unsigned long long*) (h.plan_dev_ + h.ptr_off_);
    if (cudaEventRecord(h.ev_hit_a_, s) != cudaSuccess) { h.failed_ = true; h.err_ = "publish_hit_plan: event a"; return; }
    sk::native_expert_grouped(L, gp, gs, cnt, dst, tok, h.sink_.cap, h.sink_.cap, h.nat_xq_win_,
                              h.hit_scratch_, h.hit_out_, (void*) s, 0);
    /// §328f: the PCIe share, beside the CPU pool's jobs and on the same stream as the VRAM groups above (so the
    /// two launches cannot race each other's scratch).  The pool put its PCIe groups after the VRAM entries in the
    /// same dst/tok arrays, indexed by start2, with the blobs at the arena's device aliases in ptr2.  v1's
    /// comparator does exactly this (verify.cpp:2421); v2 had the arrays and never the launch.  `kPcieGroupRows`
    /// (verify.hpp:768) is the launch's group-row count: a few groups, not cap of them.
    if (h.sink_.counts[2] > 0) {
        static constexpr int64_t kPcieGroupRows = 4;   // verify.hpp:768, restated: v2 does not include verify.hpp
        unsigned long long* gp2 = gp + h.sink_.cap;
        int32_t* gs2 = h.plan_dev_ + h.s2_off_;
        /// §336-C1 (3): the staged transport (the shipped engine's graph arm, verify.cpp's fetch_blobs +
        /// rebase_ptrs pair).  ptr2 arrives holding the ARENA's device aliases; the fetch kernel pulls the
        /// blobs those aliases name into VRAM staging with coalesced 16-byte loads, and rebase_ptrs rewrites
        /// ptr2 to the staging slots.  Both ride the publish stream, so they are ordered after the plan copy
        /// above and before the grouped launch below, and they run beside the CPU pool's own jobs exactly as
        /// the VRAM groups do.  The pool already capped this layer's fetches at sink_.staging_cap
        /// (expert_source.cpp:5113), which is the buffer's slot count, so the fetch never runs past it.
        if (h.sink_.pcie_mode == 2 && h.pcie_staging_) {
            const int64_t bb = (int64_t) lay.blob_bytes(h.disp_.layers);
            sk::fetch_blobs(gp2, cnt + 2, h.pcie_staging_, bb, (int) h.pcie_staging_cap_, (void*) s);
            sk::rebase_ptrs(gp2, cnt + 2, h.pcie_staging_, bb, (void*) s);
        }
        sk::native_expert_grouped(L, gp2, gs2, cnt + 2, dst, tok, h.sink_.cap, h.sink_.cap, h.nat_xq_win_,
                                  h.hit_scratch_, h.hit_out_, (void*) s, kPcieGroupRows);
    }
    if (cudaEventRecord(h.ev_hit_b_, s) != cudaSuccess) { h.failed_ = true; h.err_ = "publish_hit_plan: event b"; return; }
    hg_query_take(cudaEventQuery(h.ev_hit_b_));   // one driver entry: let the queued work start beside the pool
                                                  // §541: the probe tolerates NotReady, so it eats its own code
}

// ------------------------------------------------------------------ fetch: the pool and the combine (post)
// The Verifier's `post(l, grp)` expert path (verify.cpp:2350-2510) for the parity arms: the plan comes from the
// host pool (the doorbell/rings arm), the parts cross at fixed pinned addresses, and the combine is the pinned
// native multi arm.  The GPU grouped launch and the hit path are the residency optimization the parity runs
// route around (bit-identical by `--expert-cache-cpu-order`, R4.2h).
void CompositionHook::fetch(int layer, const StreamDeviceTable& table, cudaStream_t s) {
    (void) table;
    if (failed_) return;
    if (loop_skip_visit(layer)) return;
    const int n = (int) rows_.size();
    if (n <= 0 || n > MT_) return;   // execute already latched the failure
    const sc::ModelGeometry& g = model_->geometry();
    const int64_t N = g.n_embd, K = topk_;
    const int64_t phys = visit_phys_[(size_t) layer];
    const bool qsa = visit_is_qsa_[(size_t) layer] != 0;
    const int64_t qsa_i = visit_qsa_ord_[(size_t) layer];

    // The publish event: a CPU wait, never a GPU one.
    {
        TeleSpan tele_pub(tele_.on, tele_.ms_pub_wait);   // §328 A1: how much of the window is THIS wait
        if (cudaEventSynchronize(ev_pub_) != cudaSuccess) {
            failed_ = true; err_ = "fetch layer " + std::to_string(layer) + ": the publish event failed"; return;
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);

    const auto tp0 = std::chrono::steady_clock::now();
    // ---- the warm hit split (M1-G3): the per-token q8_1 activations the grouped kernels read, the zeroed hit
    // rows in the parts staging (v2 copies every row, so the host zeroes what the GPU owns), then the pool
    // dispatch - whose plan block decides residency and calls publish_hit_plan, launching the GPU's experts on
    // THIS stream before the pool's own jobs start.  The residency table is static, so the decision is exact.
    const bool hits_on = cfg_.use_hits && !res_.empty();
    int n_hit_rows = 0;
    if (hits_on) {
        const auto& lay = sk::cpu::expert_layout();
        const auto& f = lay.fmt[(size_t) phys];
        const float* xsrc = mixed_;
        if (f.had_gu && had_gu_any_) {
            sk::hadamard_rows(mixed_, nat_xr_win_, n, N, f.had_block, had_sx_, s);
            xsrc = nat_xr_win_;
        }
        sk::quantize_q8_1_rows(xsrc, n, N, nat_xq_win_, (void*) s);
        // §336-C1 (2b): with DEC_FAST the parts upload is `copy_rows_from_mapped`, which writes +0.0 into every
        // row the plan lists (the pool's own device-side zeroing, expert_source.cpp:5331) - so the host does not
        // zero the resident rows first.  The count still runs: it is the same residency lookup the pool makes,
        // and the residency table is static, so a row counted here is exactly a row the plan will list.
        for (int i = 0; i < n * (int) K; ++i)
            if (res_[(size_t) phys * (size_t) g.n_expert + (size_t) h_ids_[i]] >= 0) {
                if (!dec_fast_) std::memset(h_ymiss_ + (size_t) i * N, 0, (size_t) N * 4);
                ++n_hit_rows;
            }
        pub_stream_ = s;
        pub_entries_ = 0;
    }
    // The verify-window pool path (expert_source.cpp:4933) - the arm the shipped engine runs for a native pack.
    // The single-token `expert_pool_dispatch` REFUSES native packs (plan v0.3 P6); calling it left every layer's
    // expert parts silently stale (disp_.failed latches and the old code never checked it) - the parity bug.
    // With plan/host_res/peer/fs all null, every entry is a CPU miss: the `--expert-cache-cpu-order` arm.
    disp_.layers = (int) phys;
    // §342 M4-A: a speculative window must give a token the same expert row it would get in a single-row window.
    // Under Default the pool picks row arithmetic from the job's token count - ggml-cpu's singleton dot at nt == 1,
    // Strata's multi-token IQ kernels at nt >= 2 (native_expert.cpp:493/505/553) - and that 1-ULP difference flips
    // an act_quant_any bucket, which is what moves the durable state across a speculative run.  WindowInvariant
    // keeps the nt == 1 arithmetic at every width (native_gu_rows_invariant / native_down_rows_invariant), which is
    // the same choice generate.cpp makes for lossless speculative verify windows (drive_pool_multi_invariant).
    // §343 M4-2b Fix A (Architect adjudication): WindowInvariant exists for fp32 bit-exact parity (2.98e-8);
    // under bf16 serving the state already truncates once per window (3.9e-3, ~100,000x larger), so forcing it
    // on every speculative window only costs the AVX2 multi-token expert weight sharing (native_gu_mt_min=2;
    // the CPU pool scales ~4.9x from T=1 5.66 ms to T=6 27.85 ms).  bf16 spec windows take Default arithmetic.
    const bool invariant_pool = (win_spec_ && !cfg_.gdn_bf16) || cfg_.spec_invariant_pool;
    sc::expert_pool_dispatch_multi(disp_, h_x_, h_ids_, n, (int) K, h_ymiss_,
                                   invariant_pool ? sk::cpu::NativeArithmetic::WindowInvariant
                                                  : sk::cpu::NativeArithmetic::Default);
    st_.ms_pool += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    st_.pool_calls += n;
    st_.routed_entries += (int64_t) n * K;
    res_svc_p_->note((int) phys, h_ids_, n * K, ResidencyService::Origin::Window);
    /// §328f: the PCIe share's rows.  The pool plans them (kind 1) and the GPU computes them from the arena, but
    /// nobody zeroes the row: the pool SKIPS the host memset for kind 0/1 rows because in the v1 window
    /// `copy_rows_from_mapped_kernel` zeroes them on the device (expert_source.cpp:5331), and the v2 upload is the
    /// plain `copy_from_mapped`.  The resident rows were zeroed before the dispatch; the streamed ones are zeroed
    /// HERE, before the parts cross, or the combine adds a stale row on top of the GPU's answer.
    int pcie_now = 0;
    if (hits_on && disp_.pcie_num > 0 && sink_.counts[2] > 0) {
        const int32_t e0 = sink_.start2[0], e1 = sink_.counts[1];
        for (int32_t j = e0; j < e1; ++j) {
            const int32_t i = sink_.dst[j];
            if (i < 0 || i >= n * (int) K) continue;
            // §336-C1 (2b): the streamed rows are in the plan's dst list too, so copy_rows_from_mapped zeroes
            // them on the device; the count stays either way, because the census's hit rate must not absorb
            // them.
            if (!dec_fast_) std::memset(h_ymiss_ + (size_t) i * N, 0, (size_t) N * 4);
            ++pcie_now;
        }
        st_.pcie_entries += pcie_now;
        st_.pcie_groups += sink_.counts[2];
    }
    {   // HG_TRACE=<path>: the routed pairs of every layer of every window, for the residency
        // study (which hot set a slot budget must hold).  Diagnostic tap: stripped before gate runs.
        static const char* trp = hg_env("HG_TRACE");
        static FILE* tf = nullptr;
        if (trp && *trp) {
            if (!tf) tf = std::fopen(trp, "wb");
            if (tf) {
                const int32_t th[2] = { (int32_t) layer, (int32_t) (n * (int) K) };
                std::fwrite(th, sizeof(int32_t), 2, tf);
                std::fwrite(h_ids_, sizeof(int32_t), (size_t) n * (size_t) K, tf);
            }
        }
    }
    if (hits_on) {
        // §328f: the census's hit rate stays the tier's hit rate.  A PCIe-streamed expert was NOT resident; it was
        // computed by the GPU anyway.  Counting it as a hit would let the streaming share hide inside the number
        // the residency work is measured by.
        st_.hit_entries += pub_entries_ - pcie_now;
        st_.miss_entries += (int64_t) n * K - pub_entries_;
        // §331d: per-stream attribution of the SAME numbers the census line reports above.  The pool's plan list is
        // the census's own basis: dst[0 .. start2[0]) are the VRAM-resident entries and dst[start2[0] .. counts[1])
        // the PCIe-streamed ones, and dst[j] is the entry's row of parts, `token * K + j`.  So the per-row counts
        // below sum to exactly `pub_entries_ - pcie_now`, and each row owes K lookups.  row_ctx_ names the stream
        // each row belongs to (begin_window fills it for this window).
        if ((int) row_ctx_.size() == n) {
            row_hit_win_.assign((size_t) n, 0);
            row_pcie_win_.assign((size_t) n, 0);
            const int32_t vend = sink_.counts[2] > 0 ? sink_.start2[0] : sink_.counts[1];
            for (int32_t j = 0; j < vend; ++j) {
                const int32_t i = sink_.dst[j];
                if (i < 0 || i >= n * (int) K) continue;
                ++row_hit_win_[(size_t) i / (size_t) K];
            }
            if (disp_.pcie_num > 0 && sink_.counts[2] > 0) {
                const int32_t e0 = sink_.start2[0], e1 = sink_.counts[1];
                for (int32_t j = e0; j < e1; ++j) {
                    const int32_t i = sink_.dst[j];
                    if (i < 0 || i >= n * (int) K) continue;
                    ++row_pcie_win_[(size_t) i / (size_t) K];
                }
            }
            for (int row = 0; row < n; ++row) {
                auto it = sm().find(row_ctx_[(size_t) row]);
                if (it == sm().end()) continue;
                it->second.exp_hit += row_hit_win_[(size_t) row];
                it->second.exp_pcie += row_pcie_win_[(size_t) row];
                it->second.exp_look += (int64_t) K;
            }
        }
        if (tele_.on && phys >= 0 && phys < kTeleMaxLayers) {
            tele_.layer_hit[phys] += pub_entries_ - pcie_now;
            tele_.layer_miss[phys] += (int64_t) n * K - pub_entries_ + pcie_now;
            tele_.hit_since_restore += pub_entries_ - pcie_now;
            tele_.look_since_restore += (int64_t) n * K;
        }
        if (pub_entries_ > 0) {
            ++st_.hit_layers;
            if (hg_query_take(cudaEventQuery(ev_hit_b_)) == cudaErrorNotReady) ++st_.overlapped_layers;   // GPU still busy
            if (hg_query_take(cudaEventQuery(ev_hit_a_)) == cudaSuccess) ++st_.hit_started_layers;   // GPU ran beside the pool
        }
    }
    if (disp_.fail != nullptr) {   // a latched pool failure is fatal: never let stale parts ride on
        failed_ = true;
        err_ = "fetch layer " + std::to_string(layer) + ": expert pool: " + disp_.fail;
        return;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);

    // §336-C1 (2c): the fused combine arm.  `native_moe_combine_multi_hits_added` is `native_moe_combine_multi`
    // with `moe_hit_add` folded into the same launch (native_moe.hpp:19-25): for the rows the plan lists the
    // part it reads is parts + hits, bitwise what the add-then-combine pair produced.  It takes the k = 10 vec4
    // shape only, so the support probe decides, and everything else runs the 10e9ab46 pair exactly.
    static const bool dec_batch_c = env_on("STRATA_DEC_BATCH", true);
    const bool fused_hits = m7a_fused_hits_eligible(m7a_fast_combine_, dec_fast_, hits_on, pub_entries_,
                                                    dec_batch_c, n) &&
                            sk::native_moe_combine_enabled() &&
                            sk::native_moe_combine_hits_supported(parts_dev_, shared_, bo_, N, K, (int) n);
    const bool all_hit_combine = m7a_all_hit_combine_eligible(m7a_fast_combine_, fused_hits,
                                                              pub_entries_, n, (int) K);
    {   // §328 A1: the parts upload - the mapped copy, the hit add, and the wait on the hit kernel's end event.
        TeleSpan tele_up(tele_.on, tele_.ms_upload);
        // The parts ride to the device at fixed addresses (the mapped-copy law), then the combine runs on the side
        // stream and joins the shared expert by event; the executor's own event rejoins this stream to the window.
        float* y_dev = nullptr;
        if (cudaHostGetDevicePointer((void**) &y_dev, h_ymiss_, 0) != cudaSuccess || !y_dev) {
            failed_ = true; err_ = "fetch: the parts staging is not pinned"; return;
        }
        // §336-C1 (2b): the row-wise upload.  `copy_rows_from_mapped` moves the same n*K rows of N floats and
        // writes +0.0 into the rows the plan lists, so the host never zeroes them (the shipped window path
        // zeroes them in this same kernel, expert_source.cpp:5331).  The plan block is already on the device -
        // publish_hit_plan copied it on THIS stream before its launches - so the row list is stream-ordered
        // ahead of this kernel.  No publish this layer (pub_entries_ == 0) means no resident row this layer, so
        // the plain full copy has nothing to zero and stays exactly as it was.
        if (all_hit_combine) {
            // M7-A: every routed row is already in hit_out_ on this stream; skip mapped PCIe copy completely.
        } else if (hits_on && pub_entries_ > 0 && dec_fast_)
            sk::copy_rows_from_mapped(parts_dev_, y_dev, (int64_t) n * K, N,
                                      plan_dev_ + 4 + (sink_.cap + 1), plan_dev_ + 1, (void*) s);
        else
            sk::copy_from_mapped(parts_dev_, y_dev, (int64_t) n * K * N, (void*) s);
        if (hits_on && pub_entries_ > 0) {
            if (!fused_hits) {
                // The GPU's rows join the CPU's: parts += hit_out for exactly the planned entry rows (the same
                // moe_hit_add the shipped window path uses; the plan's counts[1] is the device-side entry count).
                sk::moe_hit_add(parts_dev_, hit_out_, plan_dev_ + 4 + (sink_.cap + 1), plan_dev_ + 1,
                                sink_.cap, N, (void*) s);
            }
            // §336-C1 (2a): the host wait on the hit kernel's END event is a serialisation point - the window
            // cannot issue its combine until the GPU's grouped launch has finished, which throws away the
            // CPU-pool||GPU overlap the hit path exists for.  Nothing in the chain needs it: the grouped
            // launch, the add and the combine all ride this same stream (pub_stream_ is set to `s` above), so
            // the stream orders them.  The events stay recorded either way, so the non-blocking
            // cudaEventQuery census (overlapped_layers / hit_started_layers) still reads, and ms_hit keeps
            // filling whenever the span has closed.  DEC_FAST=0 puts the blocking wait back (the 10e9ab46
            // posture); HG_HIT_TIMING=1 asks for it back on the fast path, where it is the only way
            // ms_hit sees the whole span.
            const bool hit_wait = hit_timing_ || !dec_fast_;
            if (hit_wait) {
                if (hg_query_take(cudaEventSynchronize(ev_hit_b_)) == cudaSuccess) {
                    float ms = 0.f;
                    if (hg_query_take(cudaEventElapsedTime(&ms, ev_hit_a_, ev_hit_b_)) == cudaSuccess) st_.ms_hit += ms;
                }
            } else {
                float ms = 0.f;
                // §541 A-GI: THIS line is the A-GI 400.  On the shipped fast path (`hit_wait == false`) the
                // span is read without waiting, so whenever the grouped launch is still moving - the census
                // counted 811 such layers on the A-GI board - cudaEventElapsedTime answers cudaErrorInvalidValue
                // and the `== cudaSuccess` test walks past it, leaving the code in the calling thread's
                // last-error slot.  The next `cudaGetLastError() == cudaSuccess` to be asked is a kernel
                // wrapper's, and it convicts a launch that never failed: `begin_window: gather_indexer failed`,
                // 16/16, with a healthy stream.  hg_query_take eats the census's own answer.
                if (hg_query_take(cudaEventElapsedTime(&ms, ev_hit_a_, ev_hit_b_)) == cudaSuccess) st_.ms_hit += ms;
            }
        }
    }
    TeleSpan tele_cmb(tele_.on, tele_.ms_combine);   // §328 A1: the block tail's issue time (join + combine)
    if (cudaStreamWaitEvent(s, ev_sh_join_, 0) != cudaSuccess) {
        failed_ = true; err_ = "fetch: the shared expert could not join"; return;
    }
    if (fused_hits && n == 1) ++st_.fused_t1_combine_layers;
    if (all_hit_combine) ++st_.all_hit_combine_layers;
    if (all_hit_combine)
        sk::native_moe_combine_multi(hit_out_, w_dev_, shared_, bo_, N, K, (int) n, (void*) s);
    else if (fused_hits)
        sk::native_moe_combine_multi_hits_added(parts_dev_, hit_out_, plan_dev_ + 4 + (sink_.cap + 1),
                                                plan_dev_ + 1, w_dev_, shared_, bo_, N, K, (int) n, (void*) s);
    else if (dec_batch_c && n > 1 && sk::native_moe_combine_enabled())
        sk::native_moe_combine_multi(parts_dev_, w_dev_, shared_, bo_, N, K, n, (void*) s);
    else
        for (int t = 0; t < n; ++t)
            sk::native_moe_combine(parts_dev_ + (size_t) t * K * N, w_dev_ + t * K, shared_ + (size_t) t * N,
                                   bo_ + (size_t) t * N, N, K, (void*) s);
    if (lora_ && lora_->active() && lora_->has_moe(phys) && moe_lora_out_dev_) {
        sk::add_inplace(bo_, moe_lora_out_dev_, (int64_t) n * N, (void*) s);
    }
    const bool loop_on = (loop_adapter_ != nullptr && loop_adapter_->active());
    const int loop_pass = (layer >= 0 && layer < (int) visit_repeat_.size()) ? visit_repeat_[(size_t) layer] : 0;
    if (loop_on && !win_all_bypass_ && loop_adapter_->has_block_lora((int) phys, loop_pass)) {
        if (!loop_adapter_->apply_block_lora((int) phys, loop_pass, /*is_mlp=*/true, mixed_, bo_,
                                             loop_flag_dev_, loop_tmp_, n, (void*) s)) {
            failed_ = true;
            err_ = "fetch: loop mlp block LoRA failed";
            return;
        }
    }
    if (taps_on_) {
        // §342 M4-A: the layer's completed output - R with this FFN half's write folded in, the mean over the hc
        // streams - captured for the drafter, right after the combine and before the last layer's final
        // gr_write.  The shipped DFlash2 tap does the fold and the mean in one launch (dflash2.hpp:104-108),
        // called exactly as verify.cpp:2488-2490 calls it: rows of the window, row stride n_taps*N, this layer's
        // slot inside that stride.  The reference arm is the fallback the same shipped tap uses where DFlash2 is
        // not linked (verify.cpp:2491-2497): copy the row, gr_write the fold, take the mean.  A tap is a probe -
        // it writes only tap_dev_ and never feeds back into the arithmetic.
        int slot = -1;
        if (loop_on) {
            if (strata_loop_is_tap_visit(loop_adapter_->meta(), loop_adapter_->num_passes(),
                                         (int) phys, loop_pass, win_all_bypass_) &&
                phys < (int64_t) tap_slot_phys_.size()) {
                slot = tap_slot_phys_[(size_t) phys];
            }
        } else {
            slot = layer < (int) tap_slot_.size() ? tap_slot_[(size_t) layer] : -1;
        }
        if (slot >= 0) {
            const int64_t HC = g.hc, nt = (int64_t) tap_layers_.size();
            if (tap_ref_mode_ != 1) {
                sk::df2_tap_gr(R_, HC * N, bo_, N, inj2_, HC, tap_dev_ + (size_t) slot * N, nt * N, n, N, (int) HC,
                               (void*) s);
            }
            if (tap_ref_mode_ != 0) {
                // The reference arm, verify.cpp:2491-2497's fallback.  In mode 2 it lands in its own buffer, so
                // ONE window feeds both captures and the c4 comparison needs no replay.
                if (tap_ref_mode_ == 2 && !tap_ref_dev_) {
                    if (cudaMalloc((void**) &tap_ref_dev_, (size_t) tap_bytes_) != cudaSuccess) {
                        tap_ref_dev_ = nullptr;
                        failed_ = true; err_ = "fetch: the tap reference buffer could not be allocated"; return;
                    }
                    cudaMemset(tap_ref_dev_, 0, (size_t) tap_bytes_);
                }
                float* dst = tap_ref_mode_ == 2 ? tap_ref_dev_ : tap_dev_;
                if (!dst) { failed_ = true; err_ = "fetch: no destination for the reference tap"; return; }
                for (int t = 0; t < n; ++t) {
                    if (cudaMemcpyAsync(tap_scratch_, R_ + (size_t) t * HC * N, (size_t) HC * N * sizeof(float),
                                        cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                        failed_ = true; err_ = "fetch: the tap reference copy failed"; return;
                    }
                    sk::gr_write(tap_scratch_, bo_ + (size_t) t * N, inj2_ + (size_t) t * HC,
                                 sk::GrShapes{N, g.hc, g.hc_lr}, tap_scratch_, (void*) s);
                    sk::hc_mean_streams(tap_scratch_, dst + ((size_t) t * nt + (size_t) slot) * N, N, (int) HC,
                                        (void*) s);
                }
            }
            ++st_.tap_launches;
        }
    }
    // The last layer's FFN half lands in R here (verify.cpp:2500-2504, the non-fused head arm: fuse_head_gr is
    // off by default on this box).  Every other layer's FFN half is folded by the next layer's first mixer read.
    bool mat_after = (layer == (int) n_visits_ - 1);
    if (loop_on && !win_all_bypass_) {
        const bool has_next = (layer + 1 < (int) n_visits_);
        const int next_phys = has_next ? (int) visit_phys_[(size_t) layer + 1] : -1;
        const int next_pass = has_next ? visit_repeat_[(size_t) layer + 1] : -1;
        mat_after = mat_after || strata_loop_materialize_after(loop_adapter_->meta(), loop_adapter_->num_passes(),
                                                               (int) phys, loop_pass, has_next, next_phys, next_pass);
    }
    if (mat_after) {
        if (!g.has_hyper_connections()) {
            sk::add_inplace(R_, bo_, (int64_t) n * N, (void*) s);
        } else {
            static const bool no_multi_gr = env_on("STRATA_NO_MULTI_GR", false);
            if (dec_batch_c && !no_multi_gr)
                sk::gr_write_multi(R_, bo_, inj2_, sk::GrShapes{N, g.hc, g.hc_lr}, R_, n, (void*) s);
            else
                for (int t = 0; t < n; ++t)
                    sk::gr_write(R_ + (size_t) t * g.hc * N, bo_ + (size_t) t * N, inj2_ + (size_t) t * g.hc,
                                 sk::GrShapes{N, g.hc, g.hc_lr}, R_ + (size_t) t * g.hc * N, (void*) s);
        }
    }
    if (loop_on && !win_all_bypass_) {
        const StrataLoopMeta& lm = loop_adapter_->meta();
        const size_t r_bytes = (size_t) n * (size_t) g.hc_dim() * sizeof(float);
        if (strata_loop_save_anchor_after(lm, (int) phys, loop_pass)) {
            if (cudaMemcpyAsync(loop_R_anchor_, R_, r_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                failed_ = true;
                err_ = "fetch: loop save_anchor_after failed";
                return;
            }
        }
        if (strata_loop_save_mprev_after(lm, (int) phys, loop_pass)) {
            if (loop_pass == 0) {
                if (cudaMemcpyAsync(loop_R_m0_, R_, r_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                    failed_ = true;
                    err_ = "fetch: loop save R_m0 failed";
                    return;
                }
            }
            if (cudaMemcpyAsync(loop_R_mprev_, R_, r_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                failed_ = true;
                err_ = "fetch: loop save R_mprev failed";
                return;
            }
            if (loop_pass == loop_adapter_->num_passes() - 1) {
                if (!loop_adapter_->restore_bypass_rows(R_, loop_R_m0_, loop_flag_dev_, n, (void*) s)) {
                    failed_ = true;
                    err_ = "fetch: loop restore_bypass_rows failed";
                    return;
                }
            }
        }
    }
    if (qsa) {
        for (size_t r = 0; r < rows_.size(); ++r) {
            if (rows_[r].speculative) continue;   // §342 M4-A: a proposal's sealed block goes to the arena at
                                                  // commit, for the kept prefix only (commit_speculative)
            StreamCtx& c = sm().at(rows_[r].stream_id);
            if (!scatter_indexer(c, qsa_i, rows_[r].pos, s)) { failed_ = true; err_ = "scatter_indexer failed"; return; }
        }
    }
}

// ------------------------------------------------------------------ the head (verify.cpp:2530-2645)
// §336-C2 (1): the emit list - which window rows the head must answer for.  A row feeding a prompt cell emits
// nothing, and skipping it drops that row's output_hc mix, its LM-head GEMM and its logits copy-out.  With
// SKIP_PROMPT_LOGITS=0, or when every row emits (every decode window), the list is 0..T-1 and finish_window's
// launch sequence is the shipped one exactly.
int CompositionHook::build_emit(const std::vector<WindowRow>& rows) {
    emit_n_ = 0;
    for (int t = 0; t < (int) rows.size() && emit_n_ < kTeleMaxT; ++t)
        if (!skip_prompt_logits_ || rows[(size_t) t].need_logits) emit_[emit_n_++] = t;
    return emit_n_;
}

bool CompositionHook::finish_window(const std::vector<WindowRow>& rows, cudaStream_t s, std::string& err) {
    if (failed_) { err = err_; return false; }
    const int T = (int) rows.size();
    if (T <= 0 || T > MT_) { err = "finish_window: the window is empty or wider than the buffers"; return false; }
    const sc::ModelGeometry& g = model_->geometry();
    const int64_t N = g.n_embd, HC = g.hc;
    const bool has_hc = g.has_hyper_connections();
    const float EPS = (float) g.rms_eps;
    const sc::WeightRef* hn = has_hc ? model_->weights().find("output_hc_norm.weight")
                                     : model_->weights().find("output_norm.weight");
    const sc::WeightRef* hd = has_hc ? model_->weights().find("output_hc_down.weight") : nullptr;
    const sc::WeightRef* hu = has_hc ? model_->weights().find("output_hc_up.weight") : nullptr;
    if (has_hc ? (!hn || !hd || !hu) : !hn) {
        err = has_hc ? "finish_window: an output_hc_* weight is missing"
                     : "finish_window: output_norm.weight is missing";
        return false;
    }
    static const bool head_mix_multi = env_on("STRATA_HEAD_MIX_MULTI", true);
    static const bool mmvq_il = env_on("STRATA_MMVQ_IL", true);
    if (res_async_ && ev_res_start_ && cudaEventRecord(ev_res_start_, s) != cudaSuccess) {
        err = "finish_window: the residency start event failed to record"; return false;
    }
    const int ne = build_emit(rows);
    for (int h0 = 0; h0 < ne; h0 += sk::kFusedGrMaxT) {
        const int HT = std::min(ne - h0, sk::kFusedGrMaxT);
        bool q8_head = false;
        if (!has_hc) {
            if (!model_->head().loaded()) { err = "finish_window: the native head is not loaded"; return false; }
            bool contiguous = true;
            for (int k = 1; k < HT; ++k) if (emit_[h0 + k] != emit_[h0] + k) { contiguous = false; break; }
            if (contiguous) {
                sk::native_qsa_rms_norm_weighted(R_ + (size_t) emit_[h0] * N, (const float*) hn->data,
                                                 head_mixed_ + (size_t) h0 * N, (int) N, HT, EPS, (void*) s);
            } else {
                for (int k = 0; k < HT; ++k)
                    sk::native_qsa_rms_norm_weighted(R_ + (size_t) emit_[h0 + k] * N, (const float*) hn->data,
                                                     head_mixed_ + (size_t) (h0 + k) * N, (int) N, 1, EPS, (void*) s);
            }
        } else {
        const bool mix_q8 = hd->hc_q8 != nullptr && hu->hc_q8 != nullptr && model_->head().loaded();
        if (mix_q8) {
            sk::FusedGrArgs fa[sk::kFusedGrMaxT]{};
            for (int k = 0; k < HT; ++k) {
                const int t = emit_[h0 + k];
                sk::FusedGrArgs& a = fa[k];
                a.R = R_ + (size_t) t * HC * N; a.R_out = R_ + (size_t) t * HC * N; a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.w_inject = nullptr;
                a.q8_down = (const uint8_t*) hd->hc_q8; a.q8_up = (const uint8_t*) hu->hc_q8;
                a.eps = EPS; a.lo = lo_ + (size_t) t * g.hc_lr; a.rs = rs_ + (size_t) t * HC;
                a.mixed = head_mixed_ + (size_t) (h0 + k) * N;
                a.n_embd = N; a.hc = HC; a.hc_lr = g.hc_lr;
            }
            q8_head = sk::fused_gr_read_multi(fa, HT, xn_ + (size_t) h0 * HC * N, (void*) s, nullptr, 0);
        } else if (head_mix_multi && model_->head().loaded()) {
            if (hn->kind != sc::WeightKind::F32 || hd->kind != sc::WeightKind::Bf16InF32 ||
                hu->kind != sc::WeightKind::Bf16InF32) {
                err = "finish_window: the output_hc_* weights have the wrong engine forms"; return false;
            }
            sk::FusedGrArgs fa[sk::kFusedGrMaxT]{};
            for (int k = 0; k < HT; ++k) {
                const int t = emit_[h0 + k];
                sk::FusedGrArgs& a = fa[k];
                a.R = R_ + (size_t) t * HC * N; a.R_out = R_ + (size_t) t * HC * N; a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.eps = EPS;
                a.lo = lo_ + (size_t) t * g.hc_lr; a.rs = rs_ + (size_t) t * HC;
                a.mixed = head_mixed_ + (size_t) (h0 + k) * N;
                a.n_embd = N; a.hc = HC; a.hc_lr = g.hc_lr;
            }
            q8_head = sk::fused_gr_read_multi(fa, HT, xn_ + (size_t) h0 * HC * N, (void*) s, nullptr, 0);
        } else {
            err = "finish_window: no head-mixer arm is available (head loaded=" +
                  std::to_string((int) model_->head().loaded()) + ")";
            return false;
        }
        }
        if (!model_->head().loaded()) { err = "finish_window: the native head is not loaded"; return false; }
        if (!q8_head) sk::native_quantize_q8_1(head_mixed_ + (size_t) h0 * N, xq_, (int) N, HT, (void*) s);
        if (mmvq_il && sk::native_mmvq_il_supported(model_->head().type(), HT, (int) g.n_vocab)) {
            if (HT >= 2) sk::native_q8_1_interleave(xq_, xil_, (int) N, HT, (void*) s);
            sk::native_mmvq_il(model_->head().type(), model_->head().weights(), xq_, xil_,
                               head_logits_ + (size_t) h0 * g.n_vocab, (int) N, (int) g.n_vocab, HT, (void*) s);
        } else {
            sk::native_mmvq(model_->head().type(), model_->head().weights(), xq_,
                            head_logits_ + (size_t) h0 * g.n_vocab, (int) N, (int) g.n_vocab, HT, (void*) s);
        }
    }
    // The copy-out stays per row and per stream - row wi's logits belong in ITS stream's buffer - but it walks
    // the emit list, and slice k is the row the head wrote for emit_[k].  A row that emits nothing leaves its
    // buffer untouched; the serve loop only reads that buffer after sample_row, which a pure prompt window skips.
    // §346 M4-4A: with the GPU Top-64 lever ON the full-row D2D is dead work - the sampler only ever reads the
    // row's top-64 (512 B), so the kernel reads the head's own slices and writes the (val,id) pairs straight
    // into mapped pinned h_topk_val_/h_topk_id_, slice k = emit_[k]'s row, exactly the mapping topk_*_row
    // resolves.  The kernel rides the window stream, so the serve loop's existing stream sync before the read
    // loop orders it; nothing else consumes c.logits on the serve path.
    if (gpu_topk_) {
        if (!v2k::logits_topk64_rows(head_logits_, ne, g.n_vocab, topk_scratch_val_, topk_scratch_id_,
                                     h_topk_val_, h_topk_id_, s)) {
            err = "finish_window: the top-64 kernel failed"; return false;
        }
    } else {
        for (int k = 0; k < ne; ++k) {
            StreamCtx& c = sm().at(rows[emit_[k]].stream_id);
            if (cudaMemcpyAsync(c.logits, head_logits_ + (size_t) k * g.n_vocab, (size_t) g.n_vocab * 4,
                                cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                err = "finish_window: the logits copy-out failed"; return false;
            }
        }
    }
    // The epoch boundary sits here, after every kernel of the window has been queued on this stream.
    // SHIPPED: the swap's copies queue behind them on the SAME stream, so the driver orders a slot's rewrite
    // after its last read and before the next window's grouped launch.  No wait node, no host sync - but the
    // serve loop's stream sync then drains them too, and that is the term §336-C2 (3) moves off the token path.
    // ASYNC: the copies go to the hook's copy stream behind the last-layer event taken above, the victims leave
    // the residency table at once, and the incoming pairs publish when the copies retire (see begin_window).
    // §367: the epoch boundary belongs to the tier's ONE owner.  A borrowing hook never fires it - its own res_
    // would move while the owner's map stayed put, and the two would then disagree about who owns which slot.
    // The borrower's view is reloaded by refresh_residency(), which the caller runs after any window where the
    // owner's epoch count advanced.  The stats below still read the shared service, so a borrowing lane's census
    // line reports the tier's real epoch and swap counts rather than a zero of its own.
    if (!res_.empty() && res_owner_) {
        if (res_svc_p_ && res_svc_p_->enabled()) {
            const int64_t win_hits = st_.hit_entries - res_win_hit0_;
            const int64_t win_look = (st_.hit_entries + st_.miss_entries + st_.pcie_entries) - res_win_look0_;
            res_svc_p_->note_window_hit_stats(win_hits, win_look, ext_pcie_busy_);
        }
        const bool use_async = res_async_ && res_copy_stream_ && ev_res_start_ && ev_res_done_;
        const bool ok = use_async
            ? res_svc_p_->epoch_window_end_async(model_->experts(), model_->expert_source(), res_, (void*) s,
                                                 (void*) res_copy_stream_, (void*) ev_res_start_,
                                                 (void*) ev_res_done_, err, &model_->expert_ranking())
            : res_svc_p_->epoch_window_end(model_->experts(), model_->expert_source(), res_, (void*) s, err,
                                           &model_->expert_ranking());
        if (!ok) { failed_ = true; err_ = err; return false; }
    }
    if (route_prior_ > 0.0f || whole_step_graph_) {
        const bool res_mutated = (res_svc_p_->stats().swaps != st_.res_swaps);
        if (route_prior_ > 0.0f || res_mutated) res_dirty_ = true;
    }
    st_.res_epochs = res_svc_p_->stats().epochs;
    st_.res_swaps = res_svc_p_->stats().swaps;
    st_.res_copy_bytes = res_svc_p_->stats().copy_bytes;
    if (tele_.on) tele_window_end(s);   // §328 A1: close the window's split
    if (pcie_auto_active_ && pcie_win_eligible_) {
        const double win_ms = tele_clock_ms() - pcie_win_t0_;
        const double pool_ms = st_.ms_pool - pcie_win_pool0_;
        (void) compute_auto_pcie_num(
            active_c_, pcie_win_rows_, false, false, pcie_frac_max_,
            pcie_cur_frac_, pcie_pool_share_ewma_, pool_ms, win_ms, true, pcie_win_spec_solo_);
        if (win_ms > 0.0) {
            const double mpr = win_ms / (double) std::max(1, pcie_win_rows_);
            if (pcie_win_was_probe_off_) {
                pcie_ms_off_ewma_ = (pcie_off_samples_++ == 0)
                    ? mpr
                    : (0.75 * pcie_ms_off_ewma_ + 0.25 * mpr);
                if (pcie_on_samples_ >= 3 && pcie_off_samples_ >= 1) {
                    if (pcie_ms_on_ewma_ > pcie_ms_off_ewma_ * 1.015) {
                        pcie_dyn_cap_ *= 0.35;
                        if (pcie_dyn_cap_ < 0.03) pcie_dyn_cap_ = 0.0;
                    } else if (pcie_ms_on_ewma_ < pcie_ms_off_ewma_ * 0.985) {
                        pcie_dyn_cap_ = std::min(pcie_frac_max_, std::max(0.08, pcie_dyn_cap_ + 0.06));
                    }
                }
            } else if (disp_.pcie_num > 0) {
                pcie_ms_on_ewma_ = (pcie_on_samples_++ == 0)
                    ? mpr
                    : (0.80 * pcie_ms_on_ewma_ + 0.20 * mpr);
            }
        }
        pcie_win_eligible_ = false;
    }
    return true;
}

// ---------------------------------------------------------------- §328 A1 anatomy probe
double CompositionHook::tele_now_ms() const { return tele_clock_ms(); }

void CompositionHook::tele_window_end(cudaStream_t s) {
    const int T = (int) rows_.size();
    if (win_pair_ && cudaEventRecord(ev_win_b_, s) != cudaSuccess) win_pair_ = false;
    const double wall = tele_now_ms() - tele_t0_;
    const double pool = st_.ms_pool - tele_pool0_;
    ++tele_.windows;
    tele_.rows += T;
    tele_.ms_host += wall;
    tele_.ms_pool += pool;
    if (T >= 0 && T < kTeleMaxT) { ++tele_.hist_n[T]; tele_.hist_ms[T] += wall; tele_.hist_pool[T] += pool; }
    ++tele_.windows_since_restore;
    tele_.ms_since_restore += wall;
    if (!res_.empty()) {
        int64_t live = 0;
        for (int32_t v : res_) if (v >= 0) ++live;
        tele_.resident_pairs = live;
    }
    if (tele_.windows % 512 == 0) tele_dump(tele_.windows);
}

void CompositionHook::note_tier_restore(double ms) {
    if (!tele_.on) return;
    tele_restore(ms, err_);
}

void CompositionHook::tele_restore(double ms, std::string& err) {
    (void) err;
    // The windows between the previous rebuild and this one are the arm's post-restore decode: that is the
    // hit rate §328 A1 asks for, measured before the epoch cadence has had a chance to retarget anything.
    if (tele_.windows_since_restore > 0)
        std::fprintf(stderr, "v2 tele decode-after-restore: windows %lld wall %.1f ms mean %.2f ms/window "
                             "expert hit %lld/%lld (%.1f%%)\n",
                     (long long) tele_.windows_since_restore, tele_.ms_since_restore,
                     tele_.ms_since_restore / (double) tele_.windows_since_restore,
                     (long long) tele_.hit_since_restore, (long long) tele_.look_since_restore,
                     100.0 * (double) tele_.hit_since_restore / (double) std::max<int64_t>(1, tele_.look_since_restore));
    ++tele_.tier_restores;
    tele_.ms_tier_restore += ms;
    tele_.ms_since_restore = 0; tele_.windows_since_restore = 0;   // M6-Win: split the chained assignment (MSVC C4244 double->int64 through the shared '='); both fields still become zero, same order
    tele_.hit_since_restore = tele_.look_since_restore = 0;
    std::fflush(stderr);
}

void CompositionHook::tele_dump(int64_t windows) const {
    const double w = (double) std::max<int64_t>(1, windows);
    std::fprintf(stderr,
                 "v2 tele win %lld rows %lld | ms/window: host %.2f gpu %.2f pool %.2f pub_wait %.2f "
                 "upload %.2f combine %.2f exec %.2f | resident pairs %lld\n",
                 (long long) tele_.windows, (long long) tele_.rows,
                 tele_.ms_host / w, tele_.ms_gpu / w, tele_.ms_pool / w, tele_.ms_pub_wait / w,
                 tele_.ms_upload / w, tele_.ms_combine / w, tele_.ms_exec / w,
                 (long long) tele_.resident_pairs);
    int64_t hit = 0, look = 0;
    for (int l = 0; l < kTeleMaxLayers; ++l) { hit += tele_.layer_hit[l]; look += tele_.layer_hit[l] + tele_.layer_miss[l]; }
    std::fprintf(stderr, "v2 tele expert: hit %lld look %lld rate %.2f%% | tier restores %lld wall %.1f ms\n",
                 (long long) hit, (long long) look, 100.0 * (double) hit / (double) std::max<int64_t>(1, look),
                 (long long) tele_.tier_restores, tele_.ms_tier_restore);
    // §328 A1 item (1): the hit share of EVERY layer, not the network mean - a tier that seats the hot set
    // unevenly shows up here long before the mean moves.
    if (model_) {
        const int64_t nl = std::min<int64_t>(model_->geometry().n_layers, kTeleMaxLayers);
        std::fprintf(stderr, "v2 tele layers:");
        for (int64_t l = 0; l < nl; ++l) {
            const int64_t lk = tele_.layer_hit[l] + tele_.layer_miss[l];
            std::fprintf(stderr, " %lld:%.1f", (long long) l,
                         lk ? 100.0 * (double) tele_.layer_hit[l] / (double) lk : 0.0);
        }
        std::fprintf(stderr, "\n");
    }
    for (int T = 1; T < kTeleMaxT; ++T) {
        if (!tele_.hist_n[T]) continue;
        const double n = (double) tele_.hist_n[T];
        std::fprintf(stderr, "v2 tele T=%d n=%lld host %.2f gpu %.2f pool %.2f ms/window\n",
                     T, (long long) tele_.hist_n[T], tele_.hist_ms[T] / n, tele_.hist_gpu[T] / n,
                     tele_.hist_pool[T] / n);
    }
    std::fflush(stderr);
}

const float* CompositionHook::logits_dev(int64_t stream_id) const {
    auto it = sm().find(stream_id);
    return it == sm().end() ? nullptr : it->second.logits;
}

const float* CompositionHook::logits_row(size_t row) const {
    // head_logits_ is MT_ rows wide; a row past the window is out of the window's data.
    if (row >= (size_t) MT_) return nullptr;
    // §336-C2 (1): the head wrote its slices in EMIT order, so a window row is found by looking it up.  While
    // every row emits this is `head_logits_ + row * n_vocab` exactly - the shipped expression.  A row that
    // emits nothing has no slice: nullptr, and the serve loop never asks for one (it skips sample_row there).
    const int64_t n_vocab = model_->geometry().n_vocab;
    for (int k = 0; k < emit_n_; ++k)
        if ((size_t) emit_[k] == row) return head_logits_ + (size_t) k * (size_t) n_vocab;
    return nullptr;
}

// §346 M4-4A: the top-64 of the window row, resolved through the SAME emit list as logits_row - slice k of
// h_topk_val_/h_topk_id_ is the row the head wrote for emit_[k].  Host memory: the caller reads it after the
// window stream's sync, no copy involved.
const float* CompositionHook::topk_val_row(size_t row) const {
    if (!gpu_topk_ || row >= (size_t) MT_) return nullptr;
    for (int k = 0; k < emit_n_; ++k)
        if ((size_t) emit_[k] == row) return h_topk_val_ + (size_t) k * v2k::kTopk;
    return nullptr;
}

const int32_t* CompositionHook::topk_id_row(size_t row) const {
    if (!gpu_topk_ || row >= (size_t) MT_) return nullptr;
    for (int k = 0; k < emit_n_; ++k)
        if ((size_t) emit_[k] == row) return h_topk_id_ + (size_t) k * v2k::kTopk;
    return nullptr;
}

// §336-C2 (3): the two halves of the async publish, from the serve loop's side.
// `commit_residency_async` is the poll - it runs at the front of begin_window and never waits.
// `drain_residency_async` is the barrier - it waits once, and the serve loop calls it before anything that
// moves tier slots or reads slot bytes from the host (bulk_open, the headroom guard, a tier grow, close).
bool CompositionHook::commit_residency_async() {
    if (!open_ || !res_owner_ || !res_svc_p_->async_pending()) return false;
    const bool got = res_svc_p_->commit_async(model_->experts(), res_);
    if (got) res_dirty_ = true;   // §331f: the publish retargeted slots the router's mirror reads
    return got;
}

bool CompositionHook::drain_residency_async(std::string& err) {
    // §367: a borrowing hook has no batch of its own to drain, and draining the owner's here would publish the
    // owner's pending pairs into this hook's private res_.  The owner drains; the borrower refreshes.
    if (!open_ || !res_owner_ || !res_svc_p_ || !model_ || res_.empty()) return true;
    if (!res_svc_p_->async_pending()) return true;
    const bool ok = res_svc_p_->drain_async(model_->experts(), res_, err);
    res_dirty_ = true;
    st_.res_epochs = res_svc_p_->stats().epochs;
    st_.res_swaps = res_svc_p_->stats().swaps;
    st_.res_copy_bytes = res_svc_p_->stats().copy_bytes;
    return ok;
}

void CompositionHook::set_active_concurrency(int c_active) {
    active_c_ = c_active > 1 ? c_active : 1;
    if (res_owner_ && res_svc_p_) res_svc_p_->set_active_concurrency(active_c_);
}

int32_t CompositionHook::compute_auto_pcie_num(int active_c, int window_rows, bool ext_busy,
                                               bool res_async_pending, double frac_max,
                                               double& cur_frac, double& pool_share_ewma,
                                               double last_pool_ms, double last_win_ms,
                                               bool update_ewma,
                                               bool spec_solo) {
    if (update_ewma && last_win_ms > 0.0) {
        const double win_ms = std::max(0.1, last_win_ms);
        const double pool_ms = std::max(0.0, last_pool_ms);
        const double pool_share = std::max(0.0, std::min(1.0, pool_ms / win_ms));
        pool_share_ewma = 0.85 * pool_share_ewma + 0.15 * pool_share;
        if (pool_share_ewma > 0.55) {
            cur_frac = std::min(frac_max, cur_frac + 0.02);
        } else if (pool_share_ewma < 0.35) {
            cur_frac = std::max(0.0, cur_frac - 0.02);
        }
    }
    const bool row_gated = spec_solo ? (window_rows > 8) : (window_rows >= 4);
    if (active_c >= 4 || row_gated || ext_busy || res_async_pending || frac_max <= 0.0) return 0;
    const double c_scale = (active_c <= 1) ? 1.0 : 0.65;
    const double eff = std::max(0.0, std::min(frac_max, cur_frac * c_scale));
    return (eff > 0.002) ? (int32_t) std::max<int64_t>(1, std::min<int64_t>(256, std::llround(eff * 256.0))) : 0;
}

bool CompositionHook::export_expert_usage(std::vector<float>& scores_out, uint64_t* total_windows_out) const {
    return (open_ && res_svc_p_) ? res_svc_p_->export_usage_scores(scores_out, total_windows_out) : false;
}

void CompositionHook::seed_expert_usage(const std::vector<float>& scores, uint64_t prior_windows) {
    if (open_ && res_owner_ && res_svc_p_) res_svc_p_->seed_usage_scores(scores, prior_windows);
}

void CompositionHook::residency_break(int64_t min_swaps) {
    // The service decides at its own epoch boundary; this only says "the census you have been counting is the
    // one that matters now".  A caller with hits off (res_ empty) gets nothing: epoch_window_end returns at
    // once, which is the same answer the cadence would have given.
    // §367: the policy belongs to the tier's one owner.  A borrower asking for a break is a caller bug, and
    // silently advancing the shared epoch from a lane that never fires it would make the cadence untraceable.
    if (!res_owner_) return;
    res_svc_p_->break_epoch(min_swaps);
}

// §367 (350 M5-A): reload this hook's residency view from the tier.  The tier's ONE owner moves slots at its
// epoch boundary; every other hook over that tier must re-read where its experts live before it next plans a
// pool, or its `disp_.host_res` hit test names slots another expert now owns and the pool computes the wrong
// expert for a row it believes is resident.  Same lookup the hook already ran once at open() (composition.cpp
// res_ build), so the only new thing is that it now runs once per epoch instead of once per process.
void CompositionHook::refresh_residency() {
    if (!open_ || res_.empty() || model_ == nullptr) return;
    const sc::ModelGeometry& g = model_->geometry();
    sc::ExpertCache& xc = model_->experts();
    if (!xc.valid()) return;   // the tier is released (a bulk pass holds it); the next refresh re-reads it
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (int64_t e = 0; e < g.n_expert; ++e)
            res_[(size_t) l * (size_t) g.n_expert + (size_t) e] = xc.slot_of(l, e);
    res_dirty_ = true;   // the router's device mirror must follow the new table
}

// §334-B2 amendment (Architect audit), CORRECTED by the §334-B3 root-cause audit (msg_1705c439e7dc).
// The pooled indexer block keys are NOT part of the checkpoint and must not be: they live in the pool's
// co-paged index component (kCompIdx), ck_pin pins those pages along with the KV pages, and gather_indexer
// rebuilds the per-layer indexer rows from them.  Serializing idx_pooled copied 62.5 MB per 22K-token stream
// into every block for a copy nothing reads - blocks went from ~22 MiB to 84.7 MB, 36 entries reached 47.9 GB
// of engine RSS, and the board hit the VRAM cliff.  That half of the earlier note stands.
// What the earlier note got wrong is the running state.  native_qsa_indexer.cu append_first populates
// b.dead (c.qsa[qi].idx_dead) ONLY at pos==0, and qsa_select.cu reads idx_dead on every subsequent QSA block
// selection for the whole conversation, so an adopted stream that never had it restored selects blocks with
// an all-zero spare key.  idx_tail (the raw tail of the block being filled) and idx_block_pos are the same
// class of state.  None of them is carried by the pages.  They are small: per QSA layer that is
// (idx_block-1)*idx_dim*4 + idx_dim*4 + 4 bytes, about 2 KiB, ~24 KiB for the whole stream against a
// 66 MB block.  They are serialized here.
int64_t CompositionHook::state_bytes(int64_t stream_id) const {
    if (sm().find(stream_id) == sm().end() || !states_) return 0;
    const StreamStateBytes& sb = states_->bytes();
    return sb.gdn_bytes + sb.ple_bytes + state_idx_bytes() + 3 * (int64_t) sizeof(int64_t);
}

// §334-B3 instrument: the same split, field by field, so a checkpoint hash can be taken per field instead of per
// block.  save_state writes gdn_state (bf16 block) then gdn_conv (fp32) then ple_hist (fp32) then the per-layer
// indexer running state then ple_prev[2] then pos_next, so these four lengths plus 3*sizeof(int64_t) tile the
// block exactly.
int64_t CompositionHook::state_gdn_state_bytes() const { return states_ ? states_->bytes().state_bytes : 0; }
int64_t CompositionHook::state_gdn_conv_bytes() const { return states_ ? states_->bytes().conv_bytes : 0; }
int64_t CompositionHook::state_ple_bytes() const { return states_ ? states_->bytes().ple_bytes : 0; }

// The per-QSA-layer indexer running state, in the order save_state writes it: for each layer idx_tail, then
// idx_dead, then idx_block_pos.  The float part (idx_tail + idx_dead) is what the instrument takes stats over;
// idx_block_pos is an int32 counter and rides the hash only.
int64_t CompositionHook::state_idx_floats_per_layer() const {
    return sh_.idx_dim ? (sh_.idx_block - 1) * sh_.idx_dim + sh_.idx_dim : 0;
}
int64_t CompositionHook::state_idx_bytes() const {
    if (!sh_.idx_dim || n_qsa_ <= 0) return 0;
    return n_qsa_ * (state_idx_floats_per_layer() * (int64_t) sizeof(float) + (int64_t) sizeof(int32_t));
}

bool CompositionHook::save_state(int64_t stream_id, void* host_dst, int64_t* pos_out, cudaStream_t s) {
    auto it = sm().find(stream_id);
    if (it == sm().end() || !states_ || !host_dst) return false;
    StreamCtx& c = it->second;
    const StreamStateBytes& sb = states_->bytes();
    // §334-B3 defect 2, the save half: the window kernels run on E.ex.stream(), a cudaStreamNonBlocking stream,
    // and cudaMemcpy is ordered only against the legacy default stream.  A checkpoint taken while a window is
    // still in flight therefore copies a half-updated GDN/PLE block - which is what a ck_save issued inside the
    // prompt-window loop produced.  Order the save against the device before reading any of it.
    // §336-C1 (4): with HG_CKPT_STREAM=1 and a caller-supplied stream, that ordering is the STREAM's
    // own - the serve saves at a boundary its window on `s` just wrote, so every kernel that touched this
    // handle is already ahead of these copies in `s`'s queue.  The device-wide sync (which drains the CPU
    // expert pool's peers, the residency swaps and every other stream in the process: 1,830 ms of ck_save on
    // the 336-B2 board) goes away, and the copies ride `s` in order.  One stream sync closes the block.
    const bool ck_str = ckpt_stream_ && s != nullptr;
    if (!ck_str && cudaDeviceSynchronize() != cudaSuccess) return false;
    auto d2h = [&](void* dst, const void* src, size_t bytes) {
        return ck_str ? cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, s) == cudaSuccess
                      : cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    };
    char* p = (char*) host_dst;
    // The durable block is what the next window reads: in BF16 mode gdn_state_in re-derives the FP32 scratch
    // from it at every GDN layer, so the scratch is deliberately NOT part of the checkpoint.
    if (sb.gdn_bytes > 0 && !d2h(p, c.handle.gdn_state, (size_t) sb.gdn_bytes)) return false;
    p += sb.gdn_bytes;
    if (sb.ple_bytes > 0 && !d2h(p, c.handle.ple_hist, (size_t) sb.ple_bytes)) return false;
    p += sb.ple_bytes;
    // §334-B3 root cause (msg_1705c439e7dc): the indexer running state, per QSA layer, in the order load_state
    // mirrors it.  idx_dead is populated only at pos==0 and read on every later block selection, so an adopted
    // stream that never restores it selects QSA blocks with an all-zero spare key - which is exactly the shape
    // of the same-path parity failure: byte-identical logits at the adoption boundary, divergent one decode step
    // into the adopted run.
    if (n_qsa_ > 0 && sh_.idx_dim > 0) {
        if ((int64_t) c.qsa.size() != n_qsa_) return false;   // the block would not tile; refuse rather than write a short one
        const int64_t tb = (sh_.idx_block - 1) * sh_.idx_dim * (int64_t) sizeof(float);
        const int64_t db = sh_.idx_dim * (int64_t) sizeof(float);
        for (int64_t qi = 0; qi < n_qsa_; ++qi) {
            const strata::core::QsaState& qs = c.qsa[(size_t) qi];
            if (!qs.idx_tail || !qs.idx_dead || !qs.idx_block_pos) return false;
            if (!d2h(p, qs.idx_tail, (size_t) tb)) return false;
            p += tb;
            if (!d2h(p, qs.idx_dead, (size_t) db)) return false;
            p += db;
            if (!d2h(p, qs.idx_block_pos, sizeof(int32_t))) return false;
            p += sizeof(int32_t);
        }
    }
    if (ck_str && cudaStreamSynchronize(s) != cudaSuccess) return false;
    std::memcpy(p, c.ple_prev, sizeof c.ple_prev);
    p += sizeof c.ple_prev;
    std::memcpy(p, &c.pos_next, sizeof c.pos_next);
    p += sizeof c.pos_next;
    if (pos_out) *pos_out = c.pos_next;
    return true;
}

// §352 M2-A: the async twin, additive and inert until the StateIOService posture calls it.  Same fields,
// same order, same bytes as save_state; the difference is the ordering mechanism.  save_state's stream
// path SYNCS the compute stream (the hot lane waits ~ms for the copy); save_state_async FORKS it: an
// event on compute_stream, a wait on io_stream, and the copies queue on io_stream behind that wait.  The
// hot lane returns with the copies merely enqueued; the block is complete when ev_done completes, and the
// checkpoint path (ck_adopt's load_state, the spill's manifest) waits that event before reading it.
// On any failure the io_stream is drained before returning false, so the caller's sync fallback can
// re-take the save into the same buffer without racing a half-queued copy.
bool CompositionHook::save_state_async(int64_t stream_id, void* host_dst, int64_t* pos_out,
                                       cudaStream_t compute_stream, cudaStream_t io_stream,
                                       cudaEvent_t ev_fork, cudaEvent_t ev_done) {
    auto it = sm().find(stream_id);
    if (it == sm().end() || !states_ || !host_dst) return false;
    if (!compute_stream || !io_stream || !ev_fork || !ev_done) return false;
    StreamCtx& c = it->second;
    const StreamStateBytes& sb = states_->bytes();
    if (cudaEventRecord(ev_fork, compute_stream) != cudaSuccess) return false;
    if (cudaStreamWaitEvent(io_stream, ev_fork, 0) != cudaSuccess) return false;
    auto d2h = [&](void* dst, const void* src, size_t bytes) {
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, io_stream) == cudaSuccess;
    };
    auto bail = [&]() {
        cudaStreamSynchronize(io_stream);   // no half-queued copy may outlive the false return
        return false;
    };
    char* p = (char*) host_dst;
    if (sb.gdn_bytes > 0 && !d2h(p, c.handle.gdn_state, (size_t) sb.gdn_bytes)) return bail();
    p += sb.gdn_bytes;
    if (sb.ple_bytes > 0 && !d2h(p, c.handle.ple_hist, (size_t) sb.ple_bytes)) return bail();
    p += sb.ple_bytes;
    if (n_qsa_ > 0 && sh_.idx_dim > 0) {
        if ((int64_t) c.qsa.size() != n_qsa_) return bail();
        const int64_t tb = (sh_.idx_block - 1) * sh_.idx_dim * (int64_t) sizeof(float);
        const int64_t db = sh_.idx_dim * (int64_t) sizeof(float);
        for (int64_t qi = 0; qi < n_qsa_; ++qi) {
            const strata::core::QsaState& qs = c.qsa[(size_t) qi];
            if (!qs.idx_tail || !qs.idx_dead || !qs.idx_block_pos) return bail();
            if (!d2h(p, qs.idx_tail, (size_t) tb)) return bail();
            p += tb;
            if (!d2h(p, qs.idx_dead, (size_t) db)) return bail();
            p += db;
            if (!d2h(p, qs.idx_block_pos, sizeof(int32_t))) return bail();
            p += sizeof(int32_t);
        }
    }
    // The host-side tail fields (ple_prev, pos_next) live at block offsets the queued D2H copies never
    // touch, so they are written here, on the hot lane, with no wait: the copies are still in flight on
    // io_stream, and ev_done - recorded after them - completes exactly when the whole block is complete.
    // A reader of the block (ck_adopt's load_state, the spill manifest) waits that event first.
    std::memcpy(p, c.ple_prev, sizeof c.ple_prev);
    p += sizeof c.ple_prev;
    std::memcpy(p, &c.pos_next, sizeof c.pos_next);
    p += sizeof c.pos_next;
    if (cudaEventRecord(ev_done, io_stream) != cudaSuccess) {
        cudaStreamSynchronize(io_stream);
        return false;
    }
    if (pos_out) *pos_out = c.pos_next;
    return true;
}

bool CompositionHook::load_state(int64_t stream_id, const void* host_src, int64_t pos_next, cudaStream_t s) {
    auto it = sm().find(stream_id);
    if (it == sm().end() || !states_ || !host_src) return false;
    StreamCtx& c = it->second;
    const StreamStateBytes& sb = states_->bytes();
    const char* p = (const char*) host_src;
    // §334-B3 defect 2, the load half: nothing may write this handle after we hand it a state.  The handle was
    // last touched by some other stream's window on a non-blocking stream, so drain the device first.
    // §336-C1 (4): the stream path queues its H2D copies on `s` - the stream the adopting window is about to
    // run on - so nothing can write the handle behind them and the drain they need is `s`'s own tail, not the
    // whole device.  The boundary check still runs before a byte is queued.
    const bool ck_str = ckpt_stream_ && s != nullptr;
    if (!ck_str && cudaDeviceSynchronize() != cudaSuccess) return false;
    // Validate the boundary before touching the handle: the block tail carries pos_next, and a block that does
    // not match the boundary we were offered must leave this stream exactly as it was.
    int64_t saved_pos = 0;
    std::memcpy(&saved_pos, (const char*) host_src + sb.gdn_bytes + sb.ple_bytes + state_idx_bytes()
                + sizeof c.ple_prev, sizeof saved_pos);
    if (saved_pos != pos_next) return false;      // the block is not the state at the boundary we were offered
    auto h2d = [&](void* dst, const void* src, size_t bytes) {
        return ck_str ? cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess
                      : cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    };
    if (sb.gdn_bytes > 0 && !h2d(c.handle.gdn_state, p, (size_t) sb.gdn_bytes)) return false;
    p += sb.gdn_bytes;
    if (sb.ple_bytes > 0 && !h2d(c.handle.ple_hist, p, (size_t) sb.ple_bytes)) return false;
    p += sb.ple_bytes;
    if (n_qsa_ > 0 && sh_.idx_dim > 0) {
        if ((int64_t) c.qsa.size() != n_qsa_) return false;
        const int64_t tb = (sh_.idx_block - 1) * sh_.idx_dim * (int64_t) sizeof(float);
        const int64_t db = sh_.idx_dim * (int64_t) sizeof(float);
        for (int64_t qi = 0; qi < n_qsa_; ++qi) {
            strata::core::QsaState& qs = c.qsa[(size_t) qi];
            if (!qs.idx_tail || !qs.idx_dead || !qs.idx_block_pos) return false;
            if (!h2d(qs.idx_tail, p, (size_t) tb)) return false;
            p += tb;
            if (!h2d(qs.idx_dead, p, (size_t) db)) return false;
            p += db;
            if (!h2d(qs.idx_block_pos, p, sizeof(int32_t))) return false;
            p += sizeof(int32_t);
        }
    }
    std::memcpy(c.ple_prev, p, sizeof c.ple_prev);
    p += sizeof c.ple_prev;
    c.pos_next = saved_pos;
    c.mrope_delta = 0;   // v0.3.5 V1.2: the saved block carries no delta (its layout is frozen), so an adopted stream restarts pure-text; persisting a stream's delta across parks is a later lane
    // §334-B3 root cause item 2 (msg_1705c439e7dc): the sync above is not enough.  host_src is a pinned
    // cudaHostAlloc block and these copies issue on the legacy default stream, while the window kernels run on
    // E.ex.stream() (cudaStreamNonBlocking) - so the copies return asynchronously against the stream that is
    // about to read this state, and the first adopted window can run on a half-written one.  Drain again after
    // the last H2D copy.  On the stream path the drain is the same act on a smaller scope: one
    // cudaStreamSynchronize on the stream the copies rode.
    if (ck_str) { if (cudaStreamSynchronize(s) != cudaSuccess) return false; }
    else if (cudaDeviceSynchronize() != cudaSuccess) return false;
    // §337 (1): the block carries idx_tail / idx_dead / idx_block_pos but NOT the pooled rows (they live in the
    // pool's co-paged index component, and serializing them cost 62.5 MB per stream - see the note above
    // state_bytes).  So an adopted stream's dense copy is empty against a cursor that says otherwise: dirty it,
    // and the next begin_window re-gathers from the arena the adopted pages name.
    c.idx_dirty = true;
    return true;
}

}  // namespace hydragen

