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
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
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
#include "hydragen/v2_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace hydragen {

namespace sk = strata::kernels;
namespace sc = strata::core;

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
static bool env_on(const char* name, bool def) {
    const char* e = std::getenv(name);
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
    // §308 M1b: the residency service counts the routing from the first window and, at each epoch
    // boundary, retargets the tier's slots toward the live hot set.  It only ever runs when the hit
    // path is on, because the table it updates (res_) is the hit path's residency view.
    res_svc_.open(cfg_.residency, model.geometry().n_layers, model.geometry().n_expert);
    const sc::ModelGeometry& g = model.geometry();

    // The co-paged indexer stores POOLED FP16 rows (§308); the kernels read the flag from the environment at
    // first use, so it must be set before any QSA shape is asked for.  (The shipped `qsa_set_kv_int8` global
    // steers only the legacy session's KV-mode selection - layer.cpp, off the keep-list; this core wires the
    // int8 pools explicitly in bind_stream, so it is not called.)
    setenv("STRATA_IDX_POOL_F16", "1", 1);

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
    if (!sh_.idx_pool_f16) { err = "CompositionHook: the indexer pool did not come up FP16"; return false; }

    // The PLE hash constants and the rope config come from the model file, exactly as the oracle resolves
    // them (generate.cpp:5272-5294): artifact defaults, overridden by the shard's own metadata keys.  Zeroed
    // PleConsts is a divide-by-zero in ngram_rows - the SIGFPE this replaced.
    ple_consts_ = sk::ple_artifact_consts();
    rope_ = sk::rope_scaling();
    if (!cfg_.native_gguf.empty()) {
        try {
            strata::GgufFile mg(cfg_.native_gguf);
            const std::string pfx = std::string(strata::model_family_arch(g.family)) + ".";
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
        } catch (const std::exception& e) { err = std::string("CompositionHook: metadata shard: ") + e.what(); return false; }
    }

    n_qsa_ = 0; n_gdn_ = 0;
    for (int64_t l = 0; l < g.n_layers; ++l)
        if (sc::is_qsa_layer(g, l)) ++n_qsa_; else ++n_gdn_;
    topk_ = g.n_expert_used;

    // The CPU expert pool: the same adapter the shipped drive uses, minus the tier (parity: no cache, no
    // residency - every routed expert is computed by the pool).
    pool_ = new sk::cpu::ExpertPool(cfg.pool_threads);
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
        static const char* const rp_env = std::getenv("STRATA_ROUTE_PRIOR");
        route_prior_ = strata::route_prior_resolve(rp_env, false, false, 0.0);
        // §333: the device-resolved hit plan.  Resolved HERE, before alloc_window(), because the residency
        // mirror it reads is sized by the same test.  Default OFF: no block, no stream, no event, and every
        // branch below tests bypass_ before it changes anything (#4402 - the unset arm is byte-identical).
        bypass_ = env_on("HYDRAGEN_V2_HIT_BYPASS", false) && cfg_.use_hits && !res_.empty() &&
                  sk::cpu::expert_layout().native;
        res_dirty_ = true;
        const int64_t cap = (int64_t) sk::kWindowMaxT * topk_;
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
        bp_nslots_ = (int32_t) xc.full_slots();   // §333: the device writer bounds a slot before it trusts it
        disp_.plan = &sink_;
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
            sink_.pcie_mode = 1;
            // The pool gates each PCIe fetch on `fetches < P.staging_cap` (expert_source.cpp:5113) before it even
            // looks at the mode, so a sink that leaves the cap at 0 plans no PCIe group at all.  Mode 1 never
            // touches the staging buffer itself - ptr2 carries the arena's device alias and the copy-engine fetch
            // is skipped (P.fetch is called with 0 blobs when pcie_mode != 0) - so the cap is asked for without a
            // buffer, at the pool's own hard limit of 64 groups per layer.
            sink_.staging_cap = 64;
            int64_t pcie_layers = 0;
            for (int64_t l = 0; l < g.n_layers; ++l)
                if (disp_.src->pcie_layer(l)) ++pcie_layers;
            std::fprintf(stderr, "hydragen v2 composition: PCIe expert share on decode path - pcie_num %d/256 "
                                 "(frac %.3f), mode 1 (direct from the arena), %lld/%lld layers device-addressable\n",
                         disp_.pcie_num, cfg_.pcie_frac, (long long) pcie_layers, (long long) g.n_layers);
        }
        if (cudaMalloc((void**) &plan_dev_, h_plan_.size() * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void**) &hit_out_, (size_t) sk::kWindowMaxT * topk_ * g.n_embd * 4) != cudaSuccess ||
            cudaMalloc(&hit_scratch_, sk::native_expert_scratch_bytes((int64_t) sk::kWindowMaxT * topk_, g.n_ff)) != cudaSuccess ||
            cudaMalloc(&nat_xq_win_, (size_t) sk::kWindowMaxT * (g.n_embd / 32) * 36) != cudaSuccess ||
            cudaEventCreate(&ev_hit_a_) != cudaSuccess || cudaEventCreate(&ev_hit_b_) != cudaSuccess) {
            err = "CompositionHook: the hit path could not allocate"; close(); return false;
        }
        bp_out_ = hit_out_;   // §333: the shipped path (and a bypass arm before its first layer) uses parity 0
        const auto& lay = sk::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l) had_gu_any_ = had_gu_any_ || lay.fmt[l].had_gu;
        if (had_gu_any_) {
            if (cudaMalloc((void**) &nat_xr_win_, (size_t) sk::kWindowMaxT * g.n_embd * 4) != cudaSuccess) {
                err = "CompositionHook: the Hadamard staging failed"; close(); return false;
            }
            had_sx_ = (const float*) sk::hadamard_device_signs(sk::cpu::hadamard_signs((int) g.n_embd), (int) g.n_embd);
            had_sh_ = (const float*) sk::hadamard_device_signs(sk::cpu::hadamard_signs((int) g.n_ff), (int) g.n_ff);
            if (had_sx_ == nullptr || had_sh_ == nullptr) { err = "CompositionHook: the Hadamard signs failed"; close(); return false; }
        }
    }

    if (!cfg_.ple_gguf.empty()) {
        sk::PleIoOptions pio;   // default: mmap the second shard
        if (!ple_table_.open(cfg_.ple_gguf, err, pio)) {
            err = "CompositionHook: PLE table open: " + err;
            delete pool_; pool_ = nullptr;
            return false;
        }
    }

    // One RoPE table for the hook's capacity, shared by every stream's QsaStates (float64-built on the host).
    if (cudaMalloc((void**) &rope_cos_, (size_t) cfg.max_cells * (sh_.n_rot / 2) * 4) != cudaSuccess ||
        cudaMalloc((void**) &rope_sin_, (size_t) cfg.max_cells * (sh_.n_rot / 2) * 4) != cudaSuccess) {
        err = "CompositionHook: the RoPE tables failed"; close(); return false;
    }
    {
        std::vector<float> hc((size_t) cfg.max_cells * (sh_.n_rot / 2)), hs((size_t) cfg.max_cells * (sh_.n_rot / 2));
        sk::build_rope_table((int) sh_.n_rot, rope_, (int) cfg.max_cells, hc.data(), hs.data());
        cudaMemcpy(rope_cos_, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(rope_sin_, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
        if (sh_.n_rot == 64) sk::rope_table_set(rope_cos_, rope_sin_, (int) cfg.max_cells, rope_);
    }
    if (!alloc_window(err)) { close(); return false; }
    // §328 A1 probe: the per-window wall split.  Off unless asked for, so a gate arm runs without it.
    tele_ = Tele{};
    tele_.on = env_on("HYDRAGEN_V2_DECODE_TELE", false);
    if (tele_.on && (cudaEventCreate(&ev_win_a_) != cudaSuccess || cudaEventCreate(&ev_win_b_) != cudaSuccess)) {
        err = "CompositionHook: the anatomy probe could not create its events"; close(); return false;
    }
    if (tele_.on)
        std::fprintf(stderr, "v2 tele: anatomy probe ON (HYDRAGEN_V2_DECODE_TELE): per-window split bucketed by "
                             "rows, per-layer hit counts, tier release/restore walls\n");
    // §332: the T=1 anatomy probe (HYDRAGEN_V2_T1_PROBE=1).  Default OFF = byte-identical (#4402): the event ring
    // is not created, t1_rec() returns on its first bool test, and no counter is touched.
    t1_ = T1Probe{};
    t1_.on = env_on("HYDRAGEN_V2_T1_PROBE", false);
    if (t1_.on && !t1_open(err)) { close(); return false; }
    if (t1_.on)
        std::fprintf(stderr, "v2 t1 probe: ON (HYDRAGEN_V2_T1_PROBE): per-stage GPU spans and host walls for T=1 "
                             "decode windows only; %d cudaEventRecord entries per layer-window are counted and "
                             "reported, because they perturb the wall they measure\n", kT1PerLayer);
    if (bypass_ && !bypass_open(err)) { close(); return false; }
    if (bypass_)
        std::fprintf(stderr, "v2 hit bypass: ON (HYDRAGEN_V2_HIT_BYPASS): native_expert_grouped for the resident "
                             "share is planned ON DEVICE from ids_dev_ + the residency mirror and issued beside "
                             "the publish, so it never waits for the host plan; the miss list the same kernel "
                             "emits lets the host SKIP the pool dispatch, the streamed-row zeroing, the parts "
                             "upload and the hit add when a layer-window has no misses.  Skip and pipeline only "
                             "- no device-side wait on host state exists in this path\n");
    open_ = true;
    return true;
}

// The window buffers: the Verifier's own set (record_window's locals, verify.cpp:1339-1420 + the init sizing
// at 946-948), sized by the same kWindowMaxT.  The v2 window is one wide batch, so these live once per hook,
// not once per stream - the same law that makes the shipped window graph capturable (fixed addresses).
bool CompositionHook::alloc_window(std::string& err) {
    const sc::ModelGeometry& g = model_->geometry();
    const int64_t N = g.n_embd, HC = g.hc, K = topk_, C = g.ssm_conv_channels, ZV = g.ssm_value_dim,
                  HV = g.ssm_v_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv, IQ = g.idx_q_heads,
                  ID = g.idx_key_dim, NE = g.n_expert, NFF = g.n_ff;
    MT_ = sk::kWindowMaxT;
    cap_ = sk::qsa_selection_width(sk::kTopkMaxCells, sh_);
    max_blocks_ = cfg_.max_cells / sh_.idx_block + 2;
    attn_scratch_floats_ = sk::qsa_decode_attn_scratch_floats(cap_, sh_);
    n_vocab_ = g.n_vocab;
    const int64_t zmax = std::max(N, ZV);
    auto alloc = [&](void** p, size_t floats, int elem, const char* what) {
        if (cudaMalloc(p, floats * (size_t) elem) != cudaSuccess) {
            err = std::string("CompositionHook: the window buffer ") + what + " failed";
            return false;
        }
        return true;
    };
    if (!alloc((void**) &R_, (size_t) MT_ * HC * N, 4, "R") ||
        !alloc((void**) &xn_, (size_t) MT_ * HC * N, 4, "xn") ||
        !alloc((void**) &emb_, (size_t) MT_ * N, 4, "emb") ||
        !alloc((void**) &mixed_, (size_t) MT_ * N, 4, "mixed") ||
        !alloc((void**) &head_mixed_, (size_t) MT_ * N, 4, "head_mixed") ||
        !alloc((void**) &bo_, (size_t) MT_ * N, 4, "bo") ||
        !alloc((void**) &shared_, (size_t) MT_ * N, 4, "shared") ||
        !alloc((void**) &ple_win_, (size_t) MT_ * N, 4, "ple_win") ||
        !alloc((void**) &ple_val_win_, (size_t) MT_ * N, 4, "ple_val") ||
        !alloc((void**) &ple_key_win_, (size_t) MT_ * sk::NG_HC_DIM, 4, "ple_key") ||
        !alloc((void**) &inj_, (size_t) MT_ * HC, 4, "inj") ||
        !alloc((void**) &inj2_, (size_t) MT_ * HC, 4, "inj2") ||
        !alloc((void**) &rs_, (size_t) MT_ * HC, 4, "rs") ||
        !alloc((void**) &lo_, (size_t) MT_ * g.hc_lr, 4, "lo") ||
        !alloc((void**) &tok_dev_, (size_t) MT_, 4, "tok") ||
        !alloc((void**) &step_dev_, (size_t) MT_ * sk::kStepCount, 4, "step") ||
        !alloc((void**) &pos_dev_, (size_t) MT_ * (NH + NKV + IQ), 4, "pos") ||
        !alloc((void**) &qkv_L_, (size_t) n_gdn_ * MT_ * C, 4, "qkv_L") ||
        !alloc((void**) &h_L_, (size_t) n_gdn_ * MT_ * C, 4, "h_L") ||
        !alloc((void**) &gate_L_, (size_t) n_gdn_ * MT_ * HV, 4, "gate_L") ||
        !alloc((void**) &beta_L_, (size_t) n_gdn_ * MT_ * HV, 4, "beta_L") ||
        !alloc((void**) &z_, (size_t) MT_ * zmax, 4, "z") ||
        !alloc((void**) &y_, (size_t) MT_ * zmax, 4, "y") ||
        !alloc((void**) &idx_raw_L_, (size_t) n_qsa_ * MT_ * ID, 4, "idx_raw_L") ||
        !alloc((void**) &qfull_, (size_t) MT_ * NH * 2 * HD, 4, "qfull") ||
        !alloc((void**) &qidx_, (size_t) MT_ * IQ * ID, 4, "qidx") ||
        !alloc((void**) &qcur_, (size_t) MT_ * NH * HD, 4, "qcur") ||
        !alloc((void**) &attn_, (size_t) MT_ * NH * HD, 4, "attn") ||
        !alloc((void**) &attn32_, (size_t) MT_ * NH * HD, 4, "attn32") ||
        !alloc((void**) &kcur_, (size_t) MT_ * NKV * HD, 4, "kcur") ||
        !alloc((void**) &vcur_, (size_t) MT_ * NKV * HD, 4, "vcur") ||
        !alloc((void**) &scores_, (size_t) MT_ * max_blocks_, 4, "scores") ||
        !alloc((void**) &sel_, (size_t) MT_ * cap_, 4, "sel") ||
        !alloc((void**) &attn_scratch_, (size_t) MT_ * attn_scratch_floats_, 4, "attn_scratch") ||
        !alloc((void**) &head_logits_, (size_t) MT_ * n_vocab_, 4, "head_logits") ||
        !alloc((void**) &router_logits_, (size_t) MT_ * NE, 4, "router_logits") ||
        !alloc((void**) &ids_dev_, (size_t) MT_ * K, 4, "ids") ||
        !alloc((void**) &w_dev_, (size_t) MT_ * K, 4, "w") ||
        !alloc((void**) &sh_gate_, (size_t) MT_ * NFF, 4, "sh_gate") ||
        !alloc((void**) &sh_up_, (size_t) MT_ * NFF, 4, "sh_up") ||
        !alloc((void**) &sh_g_, (size_t) MT_, 4, "sh_g") ||
        !alloc((void**) &parts_dev_, (size_t) MT_ * K * N, 4, "parts") ||
        cudaMalloc((void**) &ple_scratch_win_, sk::ple_block_scratch_bytes() + (size_t) sk::NG_HC_DIM * 4) != cudaSuccess ||
        cudaMalloc((void**) &xq_, (size_t) MT_ * (zmax / 32) * 36) != cudaSuccess ||
        cudaMalloc((void**) &xil_, sk::native_q8_1_il_bytes((int) zmax, (int) MT_)) != cudaSuccess ||
        cudaMalloc((void**) &one_dev_, 4) != cudaSuccess) {
        if (err.empty()) err = "CompositionHook: a window buffer failed";
        return false;
    }
    const int32_t one = 1;
    cudaMemcpy(one_dev_, &one, 4, cudaMemcpyHostToDevice);
    // §331f: the route prior's device residency mirror.  Allocated ONLY when the prior is on, so an arm with
    // STRATA_ROUTE_PRIOR unset moves neither the VRAM budget nor the launch sequence by a byte.  48 x 512 int32
    // = 96 KiB, plus the same pinned on the host for a non-stalling upload.
    if ((route_prior_ > 0.0f || bypass_) && !res_.empty()) {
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
        !host_pin((void**) &h_ymiss_, (size_t) MT_ * K * N * 4, "h_ymiss", err)) return false;
    if (cudaEventCreate(&ev_pub_) != cudaSuccess ||
        cudaEventCreate(&ev_sh_fork_) != cudaSuccess ||
        cudaEventCreate(&ev_sh_join_) != cudaSuccess) {
        err = "CompositionHook: the window events failed"; return false;
    }
    if (cudaStreamCreateWithFlags(&sh_stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "CompositionHook: the shared-expert stream failed"; return false;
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
                   (void*) xq_, (void*) xil_, (void*) one_dev_, (void*) res_dev_ };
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
    void* hs[] = { (void*) h_tok_, (void*) h_step_, (void*) h_pos_, (void*) h_x_, (void*) h_ids_, (void*) h_w_,
                   (void*) h_ymiss_, (void*) h_res_dev_ };
    for (void* p : hs) if (p) cudaFreeHost(p);
    h_tok_ = h_step_ = h_pos_ = h_ids_ = nullptr;
    h_x_ = h_w_ = h_ymiss_ = nullptr;
    h_res_dev_ = nullptr; res_dev_ = nullptr;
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
    // §333: the bypass's own block, stream and events (all null unless the gate was on).
    if (hit_out_b_) cudaFree(hit_out_b_);
    if (dplan_dev_) cudaFree(dplan_dev_);
    if (miss_dev_) cudaFree(miss_dev_);
    if (miss_dev_b_) cudaFree(miss_dev_b_);
    if (slot_off_dev_) cudaFree(slot_off_dev_);
    cudaFree(ids_bp_dev_[0]); cudaFree(ids_bp_dev_[1]);
    ids_bp_dev_[0] = ids_bp_dev_[1] = nullptr;
    if (dhit_scratch_) cudaFree(dhit_scratch_);
    if (h_miss_) cudaFreeHost(h_miss_);
    if (h_miss_b_) cudaFreeHost(h_miss_b_);
    dplan_dev_ = miss_dev_ = miss_dev_b_ = nullptr; slot_off_dev_ = nullptr; dhit_scratch_ = nullptr;
    hit_out_b_ = bp_out_ = nullptr; h_miss_ = h_miss_b_ = nullptr; bp_par_ = 0;
    if (ev_xq_) { cudaEventDestroy(ev_xq_); ev_xq_ = nullptr; }
    if (ev_pub_x_) { cudaEventDestroy(ev_pub_x_); ev_pub_x_ = nullptr; }
    if (ev_miss_) { cudaEventDestroy(ev_miss_); ev_miss_ = nullptr; }
    if (hit_stream_) { cudaStreamDestroy(hit_stream_); hit_stream_ = nullptr; }
    bp_nslots_ = 0; bypass_ = false;
    bp_layers_ = bp_skip_ = bp_mismatch_ = bp_entries_ = 0;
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
    if (tele_.on && tele_.windows > 0) {
        // The last window's GPU span has no following begin_window to close it; the stream is idle by here.
        if (win_pair_ && cudaEventSynchronize(ev_win_b_) == cudaSuccess) {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, ev_win_a_, ev_win_b_) == cudaSuccess) {
                tele_.ms_gpu += ms;
                if (tele_prev_T_ >= 0 && tele_prev_T_ < kTeleMaxT) tele_.hist_gpu[tele_prev_T_] += ms;
            }
        }
        win_pair_ = false;
        tele_dump(tele_.windows);
    }
    // §332: like the tele's window span, the last window's stage chain has no following begin_window to
    // read it; the stream is idle by here, so read it and print the anatomy.  With the probe off this is a
    // bool test over an empty vector.
    if (t1_.on) {
        if (t1_pending_) t1_read_prev();
        t1_pending_ = false;
        t1_dump();
    }
    // §333: what the bypass actually skipped.  Reported on its own line so a board arm reads it without the
    // anatomy probe; a mismatch count above 0 is a hard stop, not a rounding error.
    if (bypass_ && bp_layers_ > 0)
        std::fprintf(stderr,
                     "v2 hit bypass layer-windows %lld | host path SKIPPED (zero misses) %lld (%.2f%%) | expert "
                     "rows computed from the device plan %lld | device/host plan mismatches %lld\n",
                     (long long) bp_layers_, (long long) bp_skip_,
                     100.0 * (double) bp_skip_ / (double) bp_layers_, (long long) bp_entries_,
                     (long long) bp_mismatch_);
    for (cudaEvent_t& e : t1_ev_) if (e) cudaEventDestroy(e);
    t1_ev_.clear();
    if (ev_win_a_) { cudaEventDestroy(ev_win_a_); ev_win_a_ = nullptr; }
    if (ev_win_b_) { cudaEventDestroy(ev_win_b_); ev_win_b_ = nullptr; }
    win_pair_ = false;
    bulk_free_buffers();
    tier_released_ = false;
    tier_target_bytes_ = 0;
    for (auto& e : streams_) free_stream(e.second);
    streams_.clear();
    free_window();
    if (rope_cos_) { cudaFree(rope_cos_); rope_cos_ = nullptr; }
    if (rope_sin_) { cudaFree(rope_sin_); rope_sin_ = nullptr; }
    if (ple_table_.is_open()) ple_table_.close();
    delete pool_; pool_ = nullptr;
    disp_ = sc::ExpertDispatch{};
    open_ = false;
}

bool CompositionHook::bind_stream(int64_t stream_id, std::vector<PageId> pages, std::string& err) {
    if (!open_) { err = "CompositionHook::bind_stream: not open"; return false; }
    if (streams_.count(stream_id)) { err = "CompositionHook::bind_stream: already bound"; return false; }
    const sc::ModelGeometry& g = model_->geometry();
    StreamCtx c{};
    c.id = stream_id;
    c.handle = states_->acquire(stream_id);
    if (c.handle.stream_id < 0) { err = "CompositionHook: the state pool refused a handle"; return false; }

    // The GDN running state: the StreamStatePool block is the durable copy.  Mode A (fp32) runs the kernels
    // directly on it; Mode B (bf16, §308 default) keeps the durable block bf16 and runs the kernels on an fp32
    // scratch slice, swapped around each GDN layer - the toggle changes the STORED precision, not the math.
    const StreamStateBytes sb = StreamStateBytes::for_model(g, cfg_.gdn_bf16);
    if (cfg_.gdn_bf16) {
        if (cudaMalloc((void**) &c.gdn_state_f32, (size_t) sb.state_floats_per_layer * (size_t) n_gdn_ * 4) != cudaSuccess) {
            err = "CompositionHook: the GDN fp32 scratch failed"; free_stream(c); return false;
        }
        cudaMemset(c.gdn_state_f32, 0, (size_t) sb.state_floats_per_layer * (size_t) n_gdn_ * 4);
        c.gdn_state_bf16 = (uint16_t*) c.handle.gdn_state;
    } else {
        c.gdn_state_f32 = (float*) c.handle.gdn_state;   // the durable block IS fp32
        c.gdn_state_bf16 = nullptr;
    }

    // Per-QSA-layer states on the paged arenas.  The kernels address at GRANULE granularity (s.page_size = 4
    // cells, kv_q8.cu: `page = table[cell / page_size]; row = (page*kv_heads + h)*page_size + off`), and one
    // pool page (64 cells) is exactly 16 consecutive granule pages inside its slot.  So the kernel-visible
    // table entry for granule j is `slot_local * 16 + (j % 16)`, and the arena's per-slot byte layout
    // ([slot][granule][head][cell]) matches the kernel's row arithmetic exactly: 16 granules x kv_heads x 4 x
    // head_dim = comp_stride[kCompK].  A second, slot-granular table feeds the indexer gather/scatter.
    const int64_t granules = cfg_.max_cells / sh_.page_size;          // 4-cell entries, the kernel's table
    c.slot_slots = cfg_.max_cells / 64 + 2;                           // 64-cell pool pages
    const int64_t pooled_rows = cfg_.max_cells / sh_.idx_block + 2;
    std::vector<int64_t> qsa_layers;
    for (int64_t l = 0; l < g.n_layers; ++l)
        if (sc::is_qsa_layer(g, l)) qsa_layers.push_back(l);
    for (int64_t qi = 0; qi < n_qsa_; ++qi) {
        sc::QsaState st{};
        st.kv_int8 = true;
        st.k_q = (int8_t*) kv_->arena_base((int) qi, kCompK);
        st.v_q = (int8_t*) kv_->arena_base((int) qi, kCompV);
        st.k_scale = (uint16_t*) kv_->arena_base((int) qi, kCompKS);
        st.v_scale = (uint16_t*) kv_->arena_base((int) qi, kCompVS);
        if (!st.k_q || !st.v_q || !st.k_scale || !st.v_scale) {
            err = "CompositionHook: the paged arena has no base for QSA ordinal " + std::to_string(qi);
            free_stream(c); return false;
        }
        int32_t* slot_tab = nullptr;
        if (cudaMalloc((void**) &st.page_table, (size_t) granules * 4) != cudaSuccess ||
            cudaMalloc((void**) &slot_tab, (size_t) c.slot_slots * 4) != cudaSuccess ||
            cudaMalloc((void**) &st.idx_tail, (size_t) (sh_.idx_block - 1) * sh_.idx_dim * 4) != cudaSuccess ||
            cudaMalloc((void**) &st.idx_dead, (size_t) sh_.idx_dim * 4) != cudaSuccess ||
            cudaMalloc((void**) &st.idx_pooled, (size_t) pooled_rows * sh_.idx_dim * 2) != cudaSuccess ||
            cudaMalloc((void**) &st.idx_block_pos, 4) != cudaSuccess ||
            cudaMalloc((void**) &st.step, (size_t) sk::kStepCount * 4) != cudaSuccess ||
            cudaMalloc((void**) &st.attention_status, 4) != cudaSuccess ||
            cudaMalloc((void**) &st.pos_dev, (size_t) g.n_head * 4) != cudaSuccess) {
            err = "CompositionHook: per-state staging failed"; free_stream(c); return false;
        }
        cudaMemset(st.idx_tail, 0, (size_t) (sh_.idx_block - 1) * sh_.idx_dim * 4);
        cudaMemset(st.idx_dead, 0, (size_t) sh_.idx_dim * 4);
        cudaMemset(st.idx_pooled, 0, (size_t) pooled_rows * sh_.idx_dim * 2);
        std::vector<int32_t> pt((size_t) granules, -1);
        cudaMemcpy(st.page_table, pt.data(), (size_t) granules * 4, cudaMemcpyHostToDevice);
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
        c.qsa_layers.push_back(qsa_layers[(size_t) qi]);
    }

    // PLE: the durable history lives in the state handle; the staging is per stream at fixed addresses.
    // The run's emb_dev/scratch point at the WINDOW buffers (rebound per row in begin_window).
    if (ple_table_.is_open()) {
        c.ple.table = &ple_table_;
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
            !host_pin((void**) &c.ple_emb_host, (size_t) sk::NG_N_EMBD * 4, "ple_emb", err)) {
            free_stream(c); return false;
        }
        cudaMemset(c.ple.hist, 0, (size_t) sk::NG_HIST * sk::NG_HC_DIM * 4);
        c.ple.token = c.ple_token_host;
        c.ple.prev = c.ple_prev_host;
        c.ple.emb_host = c.ple_emb_host;
        c.ple.consts = ple_consts_;
    }

    if (cudaMalloc((void**) &c.logits, (size_t) g.n_vocab * 4) != cudaSuccess) {
        err = "CompositionHook: the logits buffer failed"; free_stream(c); return false;
    }
    auto [it, ok] = streams_.emplace(stream_id, c);
    if (!ok) { free_stream(it->second); err = "CompositionHook::bind_stream: emplace failed"; return false; }
    if (!update_pages(stream_id, pages, err)) { free_stream(it->second); streams_.erase(it); return false; }
    return true;
}

void CompositionHook::free_stream(StreamCtx& c) {
    for (auto& st : c.qsa) {
        if (st.page_table) cudaFree(st.page_table);
        if (st.idx_tail) cudaFree(st.idx_tail);
        if (st.idx_dead) cudaFree(st.idx_dead);
        if (st.idx_pooled) cudaFree(st.idx_pooled);
        if (st.idx_block_pos) cudaFree(st.idx_block_pos);
        if (st.step) cudaFree(st.step);
        if (st.attention_status) cudaFree(st.attention_status);
        if (st.pos_dev) cudaFree(st.pos_dev);
    }
    c.qsa.clear();
    for (int32_t* t : c.slot_tab) if (t) cudaFree(t);
    c.slot_tab.clear();
    if (c.gdn_state_f32 && cfg_.gdn_bf16) cudaFree(c.gdn_state_f32);   // fp32 mode: owned by the state pool
    c.gdn_state_f32 = nullptr;
    if (c.ple_token_host) cudaFreeHost(c.ple_token_host);
    if (c.ple_prev_host) cudaFreeHost(c.ple_prev_host);
    if (c.ple_emb_host) cudaFreeHost(c.ple_emb_host);
    if (c.logits) cudaFree(c.logits);
    if (c.handle.stream_id >= 0 && states_) states_->release(c.handle);
    c.handle = StreamStatePool::Handle{};
}

void CompositionHook::unbind_stream(int64_t stream_id) {
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) return;
    free_stream(it->second);
    streams_.erase(it);
}

/// §331d: read one stream's own tier counters.  bind_stream builds a fresh StreamCtx and refuses a double bind, and
/// unbind_stream erases it, so these are per-request by construction - the caller reads them before unbinding.
bool CompositionHook::stream_expert_stats(int64_t stream_id, int64_t& hit, int64_t& look) const {
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) return false;
    hit = it->second.exp_hit;
    look = it->second.exp_look;
    return true;
}

bool CompositionHook::update_pages(int64_t stream_id, const std::vector<PageId>& pages, std::string& err) {
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) { err = "update_pages: unknown stream"; return false; }
    StreamCtx& c = it->second;
    const int64_t n_logical = (int64_t) pages.size() / n_qsa_;
    if (n_logical > c.slot_slots) { err = "update_pages: the slot table overflowed"; return false; }
    const int64_t gpp = 64 / sh_.page_size;                    // granules per pool page (16)
    for (int64_t qi = 0; qi < n_qsa_; ++qi) {
        std::vector<int32_t> gt((size_t) c.qsa[(size_t) qi].n_pages, -1);
        std::vector<int32_t> st_tab((size_t) c.slot_slots, -1);
        for (int64_t i = 0; i < n_logical; ++i) {
            const PageId pg = pages[(size_t) i * (size_t) n_qsa_ + (size_t) qi];
            const int32_t slot = (int32_t) kv_->slot_local(pg);
            st_tab[(size_t) i] = slot;
            for (int64_t g = 0; g < gpp; ++g) gt[(size_t) i * (size_t) gpp + (size_t) g] = slot * (int32_t) gpp + (int32_t) g;
        }
        if (cudaMemcpyAsync(c.qsa[(size_t) qi].page_table, gt.data(), (size_t) c.qsa[(size_t) qi].n_pages * 4,
                            cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpyAsync(c.slot_tab[(size_t) qi], st_tab.data(), (size_t) c.slot_slots * 4,
                            cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "update_pages: a table upload failed"; return false;
        }
    }
    return true;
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
    rows_ = rows;
    row_ctx_.clear();
    const sc::ModelGeometry& g = model_->geometry();
    if ((int64_t) rows_.size() > MT_) { err = "begin_window: the window is wider than kWindowMaxT"; return false; }
    for (const auto& r : rows) {
        auto it = streams_.find(r.stream_id);
        if (it == streams_.end()) { err = "begin_window: stream is not bound"; return false; }
        row_ctx_.push_back(r.stream_id);
    }
    const int64_t NH = g.n_head, NKV = g.n_head_kv, IQ = g.idx_q_heads;
    for (size_t t = 0; t < rows_.size(); ++t) {
        const WindowRow& r = rows_[t];
        StreamCtx& c = streams_.at(r.stream_id);
        if (r.pos != c.pos_next) {
            err = "begin_window: stream " + std::to_string(r.stream_id) + " is at cell " +
                  std::to_string(c.pos_next) + ", the window asked for " + std::to_string(r.pos);
            return false;
        }
        c.pos_next = r.pos + 1;
        h_tok_[t] = (int32_t) r.token;
        sk::qsa_step_fill(h_step_ + t * sk::kStepCount, r.pos, sh_);
        for (int64_t h = 0; h < NH; ++h) h_pos_[(size_t) t * NH + h] = (int32_t) r.pos;
        for (int64_t h = 0; h < NKV; ++h) h_pos_[(size_t) MT_ * NKV + t * NKV + h] = (int32_t) r.pos;
        for (int64_t h = 0; h < IQ; ++h) h_pos_[(size_t) MT_ * (NH + NKV) + t * IQ + h] = (int32_t) r.pos;
        // The PLE token window advances before the stage: prev = the two tokens behind this one.  The row is
        // staged into the window's ple_ buffer (the Verifier's ple_ + t*N), the gather being the shipped
        // ple_issue_token + ple_finish_token pair (layer.cpp, transcribed: ngram_rows + table issue/collect).
        if (ple_table_.is_open()) {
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
            if (!ple_table_.issue(rows16)) { err = "begin_window PLE: the table has no slot for the row"; return false; }
            if (!ple_table_.collect(c.ple_emb_host, err)) { err = "begin_window PLE: the table collect failed"; return false; }
            if (cudaMemcpyAsync(ple_win_ + t * g.n_embd, c.ple_emb_host, (size_t) sk::NG_N_EMBD * 4,
                                cudaMemcpyHostToDevice, s) != cudaSuccess) {
                err = "begin_window PLE: the row upload failed"; return false;
            }
            c.ple_prev[0] = c.ple_prev[1];
            c.ple_prev[1] = r.token;
            c.ple_token = r.token;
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
        cudaMemcpyAsync(pos_dev_ + MT_ * (NH + NKV), h_pos_ + MT_ * (NH + NKV), (size_t) n * IQ * 4,
                        cudaMemcpyHostToDevice, s) != cudaSuccess) {
        err = "begin_window: a window upload failed"; return false;
    }
    // Embeddings: the native gather (the pack's token_embd is served by NativeEmbed; the skip law at
    // model_core.cpp keeps the quantized copy out of the dense table), then the residual broadcast
    // (verify.cpp:1466-1470: gather_dev + broadcast_streams).
    if (model_->embed().bytes() == 0) {
        err = "begin_window: the native embedding gather is not loaded (the pack must be native)";
        return false;
    }
    model_->embed().gather_dev(tok_dev_, n, emb_, (void*) s);
    sk::broadcast_streams(emb_, R_, g.n_embd, g.hc, n, (void*) s);
    if (tele_.on) {
        // The window's span starts after its staging: ev_win_a_ brackets the per-layer kernels and the head,
        // and the previous window's span (recorded in finish_window) is closed here, once the serve path has
        // synchronized the stream - a CPU read of an event pair, never a GPU wait.
        if (win_pair_) {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, ev_win_a_, ev_win_b_) == cudaSuccess) {
                tele_.ms_gpu += ms;
                if (tele_prev_T_ >= 0 && tele_prev_T_ < kTeleMaxT) tele_.hist_gpu[tele_prev_T_] += ms;
            }
            win_pair_ = false;
        }
        if (cudaEventRecord(ev_win_a_, s) == cudaSuccess) { win_pair_ = true; tele_prev_T_ = (int) rows_.size(); }
        tele_t0_ = tele_t0;
        tele_pool0_ = st_.ms_pool;
    }
    // §332: read the PREVIOUS window's stage chain here.  The serve path has synchronized this stream
    // between windows, which is exactly where the tele reads its window span, so the elapsed reads below
    // never wait; then arm the chain for this window (T=1 only).
    if (t1_.on) {
        if (t1_pending_) t1_read_prev();
        t1_begin_window();
    }
    return true;
}

bool CompositionHook::gather_indexer(StreamCtx& c, int64_t qsa_i, int64_t pos, cudaStream_t s) {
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
    return v2k::idx_gather_f16(arena, pt, dense, (int) n_bid, (int) sh_.idx_dim, (int) rows_per_page, s);
}

bool CompositionHook::scatter_indexer(StreamCtx& c, int64_t qsa_i, int64_t pos, cudaStream_t s) {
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
    const StreamStateBytes sb = StreamStateBytes::for_model(model_->geometry(), true);
    return v2k::cvt_bf16_to_f32(c.gdn_state_bf16 + (size_t) gdn_i * sb.state_floats_per_layer,
                                c.gdn_state_f32 + (size_t) gdn_i * sb.state_floats_per_layer,
                                (size_t) sb.state_floats_per_layer, s);
}

bool CompositionHook::gdn_state_out(StreamCtx& c, int64_t gdn_i, cudaStream_t s) {
    if (!cfg_.gdn_bf16) return true;
    const StreamStateBytes sb = StreamStateBytes::for_model(model_->geometry(), true);
    return v2k::cvt_f32_to_bf16(c.gdn_state_f32 + (size_t) gdn_i * sb.state_floats_per_layer,
                                c.gdn_state_bf16 + (size_t) gdn_i * sb.state_floats_per_layer,
                                (size_t) sb.state_floats_per_layer, s);
}

// ------------------------------------------------------------------ execute: the block front (pre)
// The Verifier's `pre(l, grp)` (verify.cpp:1490-2270) for the oracle's arms: G=1, batch_rec_ rows, side mixer
// off (sm_86 default), DF_BRANCH off under batch_rec_, QFUSE off (so q8_attn/q8_ffn are always false and every
// projection quantizes in line, exactly like the oracle's decode windows).
void CompositionHook::execute(int layer, const StreamDeviceTable& table, cudaStream_t s) {
    TeleSpan tele_exec(tele_.on, tele_.ms_exec);   // §328 A1: the block front's host wall (prep + launches)
    (void) table;
    if (failed_) return;
    const int n = (int) rows_.size();
    if (n <= 0 || n > MT_) { failed_ = true; err_ = "execute: the window is empty or wider than the buffers"; return; }
    // §332 T=1 probe: the chain's first record and this window's host exec wall.  Both are inert unless the
    // probe is on AND this window is one row - the T=1 anatomy the Architect asked for.
    TeleSpan t1_exec_span(t1_.on && n == 1, t1_.h_exec);
    t1_rec(layer, 0, s);
    const sc::ModelGeometry& g = model_->geometry();
    const int64_t N = g.n_embd, HC = g.hc, K = topk_, C = g.ssm_conv_channels, ZV = g.ssm_value_dim,
                  HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv,
                  IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, NFF = g.n_ff;
    constexpr float EPS = 1e-6f;   // verify.cpp:111
    const bool qsa = sc::is_qsa_layer(g, layer);
    int64_t qsa_i = -1, gdn_i = -1;
    {
        int64_t qi = 0, gi = 0;
        for (int64_t l = 0; l < layer; ++l)
            if (sc::is_qsa_layer(g, l)) ++qi; else ++gi;
        qsa_i = qsa ? qi : -1;
        gdn_i = qsa ? -1 : gi;
    }
    const std::string bp = "blk." + std::to_string(layer) + ".";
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
        StreamCtx& c = streams_.at(rows_[r].stream_id);
        if (qsa) {
            if (!gather_indexer(c, qsa_i, rows_[r].pos, s)) { failed_ = true; err_ = "gather_indexer failed"; return; }
        } else if (!gdn_state_in(c, gdn_i, s)) {
            failed_ = true;
            // The CUDA error the launch actually carried: a bare "gdn_state_in failed" makes a deferred device
            // fault look like a bug in this kernel, when the string says which one it really was.
            err_ = std::string("gdn_state_in failed: ") + cudaGetErrorString(cudaGetLastError());
            return;
        }
    }

    // ---- the hyper-connection reads (verify.cpp:1596-1643, the gr_read_group lambda).  The fused read is the
    // shipped multi launch; the q8_1 image (qcnt_) is off (STRATA_QFUSE default off), so the read returns false
    // and every projection quantizes in line - the oracle's arm.
    const sc::WeightRef* wn[2];
    const sc::WeightRef* wd[2];
    const sc::WeightRef* wu[2];
    const sc::WeightRef* wi[2];
    {
        const char* pfx[2] = { "hc_attn_", "hc_ffn_" };
        for (int half = 0; half < 2; ++half) {
            wn[half] = need((std::string(pfx[half]) + "norm.weight").c_str());
            wd[half] = need((std::string(pfx[half]) + "down.weight").c_str());
            wu[half] = need((std::string(pfx[half]) + "up.weight").c_str());
            wi[half] = need((std::string(pfx[half]) + "inject.weight").c_str());
            if (!wn[half] || !wd[half] || !wu[half] || !wi[half]) return;
        }
    }
    auto gr_read_group = [&](int half, bool apply, const float* inj_prev, float* inj_out) -> bool {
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
    if (layer == 1 && ple_table_.is_open()) {
        bool perr_ok = true;
        const sk::PleWeights& pw0 = streams_.at(rows_[0].stream_id).ple.w;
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
                sk::bf16_gemv_fp32_mmvf_multi(ple_win_, N, pw0.key_bf16, ple_key_win_, sk::NG_HC_DIM, N, sk::NG_HC_DIM, n,
                                              (void*) s);
            else {
                sk::native_quantize_q8_1(ple_win_, xq_, (int) N, n, (void*) s);
                sk::native_mmvq(pw0.key_native_type, pw0.key_native_data, xq_, ple_key_win_, (int) N, (int) sk::NG_HC_DIM,
                                n, (void*) s);
            }
            sk::bf16_gemv_fp32_mmvf_multi(ple_win_, N, pw0.value_bf16, ple_val_win_, N, N, N, n, (void*) s);
        }
        for (int t = 0; t < n && perr_ok; ++t) {
            StreamCtx& c = streams_.at(rows_[t].stream_id);
            sk::PleWeights pw = c.ple.w;
            if (batched) {
                pw.pre_key = ple_key_win_ + (size_t) t * sk::NG_HC_DIM;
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
                                        ple_scratch_win_, (void*) s);
            else
                sk::ple_block(ple_win_ + (size_t) t * N, po.result, hist, pw, po, ple_scratch_win_, (void*) s);
            sk::ple_history_advance(hist, po.normalized, (void*) s);
        }
        (void) perr_ok;
    }
    // verify.cpp:1590: the PLE block's gr_write already applied layer 0's FFN half into R, so layer 1's first
    // read must not fold it a second time (pending = l > 0 && !cvec().covers(l-1), and the flush covers it).
    const bool pending = layer > 0 && !(layer == 1 && ple_table_.is_open());
    const bool q8_attn = gr_read_group(0, pending, inj2_, inj_);   // always false here (qcnt_ off)
    t1_rec(layer, 1, s);   // §332: the HC attention read ends (the layer-1 PLE block sits inside it)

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
        const StreamStateBytes sb = StreamStateBytes::for_model(g, cfg_.gdn_bf16);
        if (!q8_attn) quant_in(mixed_, (int) N);
        mm(wqkv, qkv, (int) N, (int) C);
        // The conv: contiguous rows may be proposals for the same slot (the Verifier's batch_rec_ loop); in v2
        // every row is its own slot, so each row advances its own conv history and commits it.
        for (int t = 0; t < n; ++t) {
            StreamCtx& c = streams_.at(rows_[t].stream_id);
            const float* cx = (float*) c.handle.gdn_conv + (size_t) gdn_i * sb.conv_floats_per_layer;
            sk::gdn_conv_l2_multi(cx, qkv + (size_t) t * C, (const float*) wc->data, hb + (size_t) t * C, (int) C,
                                  (int) (2 * HK), EPS, 1, (void*) s, 0, true);
        }
        sk::gdn_ab_multi(mixed_, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                         (const float*) wsa->data, gate, beta, (int) N, (int) HV, n, (void*) s);
        mm(wg, z_, (int) N, (int) ZV);
        // The recurrence: one state per row (the Verifier's per-slot gdn_step_norm_multi loop; a one-row window
        // keeps its token, so n_keep = one).
        for (int t = 0; t < n; ++t) {
            StreamCtx& c = streams_.at(rows_[t].stream_id);
            float* stx = c.gdn_state_f32 + (size_t) gdn_i * sb.state_floats_per_layer;
            sk::gdn_step_norm_multi(stx, hb + (size_t) t * C, (int) C, gate + (size_t) t * HV,
                                    beta + (size_t) t * HV, z_ + (size_t) t * ZV, (const float*) wnm->data, EPS,
                                    y_ + (size_t) t * ZV, (int) HK, (int) HV, 1, one_dev_, (void*) s, 0);
        }
        quant_in(y_, (int) ZV);
        mm(wout, bo_, (int) ZV, (int) N);
        for (size_t r = 0; r < rows_.size(); ++r) {
            StreamCtx& c = streams_.at(rows_[r].stream_id);
            if (!gdn_state_out(c, gdn_i, s)) { failed_ = true; err_ = "gdn_state_out failed"; return; }
        }
    } else {
        // ======================= QSA (verify.cpp:1812-2232, the batch_rec_ arms) =======================
        const sc::WeightRef* wik = need("indexer.k_proj.weight");
        const sc::WeightRef* wq = need("attn_q.weight");
        const sc::WeightRef* wk = need("attn_k.weight");
        const sc::WeightRef* wv = need("attn_v.weight");
        const sc::WeightRef* wo = need("attn_output.weight");
        const sc::WeightRef* wiq = need("indexer.q_proj.weight");
        const sc::WeightRef* wqn = need("attn_q_norm.weight");
        const sc::WeightRef* wkn = need("attn_k_norm.weight");
        const sc::WeightRef* wiqn = need("indexer.q_norm.weight");
        const sc::WeightRef* wikn = need("indexer.k_norm.weight");
        if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return;
        if (!native_of(wq, "attn_q.weight") || !native_of(wk, "attn_k.weight") || !native_of(wv, "attn_v.weight") ||
            !native_of(wo, "attn_output.weight")) return;
        sc::QsaState& st0 = streams_.at(rows_[0].stream_id).qsa[(size_t) qsa_i];
        auto norm_rope_on = [&](float* data, const sc::WeightRef* norm, int rows, int cols, const int32_t* pos) {
            if (sk::native_qsa_enabled())
                sk::native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, (void*) s);
            else
                sk::rms_norm_weighted(data, (const float*) norm->data, rows, cols, EPS, (void*) s);
            if (sk::native_rope_enabled())
                sk::native_rope_apply(data, data, rows, cols, (int) sh_.n_rot, rope_, pos, (void*) s);
            else
                sk::rope_neox_apply(data, data, rows, cols, (int) sh_.n_rot, st0.cos_tab, st0.sin_tab, pos, (void*) s);
        };
        const bool fuse_nr = sk::native_qsa_enabled() && sk::native_rope_enabled() &&
                             sk::native_norm_rope_usable((int) HD, (int) sh_.n_rot);
        auto norm_rope = [&](float* data, const sc::WeightRef* norm, int rows, int cols, const int32_t* pos) {
            if (fuse_nr && sk::native_norm_rope_usable(cols, (int) sh_.n_rot)) {
                sk::native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols,
                                             (int) sh_.n_rot, EPS, rope_, pos, (void*) s);
                return;
            }
            norm_rope_on(data, norm, rows, cols, pos);
        };
        float* idx_raw = idx_raw_L_ + (size_t) qsa_i * MT_ * ID;
        static const bool qb_q4 = env_on("STRATA_DF_QB_Q4", true);
        static const bool dec_batch = env_on("STRATA_DEC_BATCH", true);
        const bool qb = dec_batch && n > 1 && sk::native_qsa_enabled() && sk::native_rope_enabled() &&
                        (!st0.kv_q4 || qb_q4);
        const int32_t* pos_k = pos_dev_ + MT_ * NH;
        const int32_t* pos_i = pos_dev_ + MT_ * (NH + NKV);
        if (!q8_attn) quant_in(mixed_, (int) N);
        // The indexer's keys, then the K/V projections, their norms and RoPE, and the KV append (per row: the
        // batch_rec_ arm; every row is its own slot, so every row's cells go to its own pools).
        if (qb)
            sk::bf16_gemv_fp32_mmvf_multi(mixed_, N, (const uint16_t*) wik->data, idx_raw, ID, N, ID, n, (void*) s);
        else
            for (int t = 0; t < n; ++t)
                sk::bf16_gemv_fp32_mmvf(mixed_ + (size_t) t * N, (const uint16_t*) wik->data, idx_raw + (size_t) t * ID,
                                        (int) N, (int) ID, (void*) s);
        mm(wk, kcur_, (int) N, (int) (NKV * HD));
        mm(wv, vcur_, (int) N, (int) (NKV * HD));
        if (qb) norm_rope(kcur_, wkn, (int) (n * NKV), (int) HD, pos_k);
        else for (int t = 0; t < n; ++t)
            norm_rope(kcur_ + (size_t) t * NKV * HD, wkn, (int) NKV, (int) HD, pos_dev_ + t * NH);
        if (st0.kv_rot) {   // K and V rotated before they are stored (kv_q4.hpp); int8 KV: never
            sk::fwht256_inplace_cuda(kcur_, (int64_t) n * NKV, (void*) s);
            sk::fwht256_inplace_cuda(vcur_, (int64_t) n * NKV, (void*) s);
        } else if (st0.kv_hybrid) {
            sk::fwht256_inplace_cuda(vcur_, (int64_t) n * NKV, (void*) s);
        }
        // idx_snap: the batch_rec_ arm snapshots each slot's tail only when its rows do NOT keep (proposals);
        // every v2 row keeps, so the snapshot is skipped exactly as the shipped code skips it (keep_rows).
        for (int t = 0; t < n; ++t) {
            sc::QsaState& sx = streams_.at(rows_[t].stream_id).qsa[(size_t) qsa_i];
            sk::kv_append_q8_step(sx.k_q, sx.v_q, sx.k_scale, sx.v_scale, sx.page_table, step_dev_ + t * sk::kStepCount,
                                  kcur_ + (size_t) t * NKV * HD, vcur_ + (size_t) t * NKV * HD, sh_, (void*) s,
                                  &sx.host);
        }
        for (int t = 0; t < n; ++t) {
            sc::QsaState& sx = streams_.at(rows_[t].stream_id).qsa[(size_t) qsa_i];
            const sk::QsaIndexerBuffers ib{sx.idx_tail, sx.idx_dead, sx.idx_pooled, sx.idx_block_pos};
            sk::native_qsa_indexer_append(idx_raw + (size_t) t * ID, step_dev_ + t * sk::kStepCount + sk::kStepPos, 0,
                                          (const float*) wikn->data, EPS, ib, sh_, sx.max_cells, rope_, (void*) s);
        }
        // The queries: the projection, the q|gate split, norm + RoPE, the rotation (the q_chain lambda).
        mm(wq, qfull_, (int) N, (int) (NH * 2 * HD));
        if (qb) {
            if (fuse_nr)
                sk::native_qsa_rms_norm_rope(qfull_, 2 * HD, (const float*) wqn->data, qcur_, (int) (n * NH), (int) HD,
                                             (int) sh_.n_rot, EPS, rope_, pos_dev_, (void*) s);
            else {
                sk::copy_rows_strided(qcur_, qfull_, (int64_t) n * NH, HD, 2 * HD, (void*) s);
                norm_rope(qcur_, wqn, (int) (n * NH), (int) HD, pos_dev_);
            }
            if (st0.kv_rot) sk::fwht256_inplace_cuda(qcur_, (int64_t) n * NH, (void*) s);
        } else {
            for (int t = 0; t < n; ++t) {
                if (fuse_nr)
                    sk::native_qsa_rms_norm_rope(qfull_ + (size_t) t * NH * 2 * HD, 2 * HD, (const float*) wqn->data,
                                                 qcur_ + (size_t) t * NH * HD, (int) NH, (int) HD, (int) sh_.n_rot, EPS,
                                                 rope_, pos_dev_ + t * NH, (void*) s);
                else {
                    sk::copy_rows_strided(qcur_ + (size_t) t * NH * HD, qfull_ + (size_t) t * NH * 2 * HD, NH, HD, 2 * HD,
                                          (void*) s);
                    norm_rope(qcur_ + (size_t) t * NH * HD, wqn, (int) NH, (int) HD, pos_dev_ + t * NH);
                }
                if (st0.kv_rot) sk::fwht256_inplace_cuda(qcur_ + (size_t) t * NH * HD, NH, (void*) s);
            }
        }
        // The indexer's query.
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
        // The selection and attention: the batch_rec_ per-row loop (verify.cpp:2110-2135).  Every row reads its
        // own slot's pooled rows and pools.  `qsa_attn_pools` / `qsa_kv_resolve` are layer.cpp's helpers
        // (core/layer.hpp:408-409), off the keep-list; their bodies are transcribed here.  The resolve is a
        // no-op unless the state streams KV (kv_mode 1); the v2 pool maps every admitted page resident, so the
        // shipped `if (st.kv_mode != 1) return;` guard is the whole arm.
        auto attn_pools = [](const sc::QsaState& st) {
            sk::QsaAttnPools p{};
            p.page_table = st.page_table;
            if (st.kv_hybrid) { p.k_q = st.k_q; p.k_scale = st.k_scale; p.v_q4 = st.v_q4; }
            else if (st.kv_q4) { p.k_q4 = st.k_q4; p.v_q4 = st.v_q4; }
            else if (st.kv_int8) { p.k_q = st.k_q; p.v_q = st.v_q; p.k_scale = st.k_scale; p.v_scale = st.v_scale; }
            else { p.k_pool = st.k_pool; p.v_pool = st.v_pool; }
            return p;
        };
        for (int t = 0; t < n; ++t) {
            sc::QsaState& sx = streams_.at(rows_[t].stream_id).qsa[(size_t) qsa_i];
            if (sx.kv_mode != 0) { failed_ = true; err_ = "execute: KV streaming is not wired in the v2 core"; return; }
            sk::qsa_block_scores(sx.idx_pooled, sx.idx_dead, qidx_ + (size_t) t * IQ * ID, step_dev_ + t * sk::kStepCount,
                                 1, max_blocks_, sh_, scores_ + (size_t) t * max_blocks_, (void*) s);
            sk::qsa_block_topk(scores_ + (size_t) t * max_blocks_, step_dev_ + t * sk::kStepCount, 1, max_blocks_, cap_,
                               sh_, sel_ + (size_t) t * cap_, (void*) s);
            sk::qsa_decode_attn_batch(qcur_ + (size_t) t * NH * HD, attn_pools(sx), sel_ + (size_t) t * cap_,
                                      step_dev_ + t * sk::kStepCount, cap_, sh_,
                                      attn_scratch_ + (size_t) t * attn_scratch_floats_, attn_ + (size_t) t * NH * HD, 1,
                                      (void*) s);
        }
        if (st0.kv_rot) sk::fwht256_inplace_cuda(attn_, (int64_t) n * NH, (void*) s);   // back: H^-1 = H
        if (qb) sk::native_qsa_gate_apply(attn_, qfull_, attn32_, (int) (n * NH), (int) HD, (void*) s);
        else for (int t = 0; t < n; ++t)
            sk::native_qsa_gate_apply(attn_ + (size_t) t * NH * HD, qfull_ + (size_t) t * NH * 2 * HD,
                                      attn32_ + (size_t) t * NH * HD, (int) NH, (int) HD, (void*) s);
        quant_in(attn32_, (int) (NH * HD));
        mm(wo, bo_, (int) (NH * HD), (int) N);
    }
    t1_rec(layer, 2, s);   // §332: the GDN or the QSA block ends here

    // ---- the FFN-side read, then the router (verify.cpp:2178-2232).  STRATA_LFUSE default off: the shared
    // expert's gate row does NOT ride in the router launch (sg_ready stays false, the flag word is 0).
    const bool q8_ffn = gr_read_group(1, true, inj_, inj2_);
    (void) q8_ffn;
    t1_rec(layer, 3, s);   // §332: the FFN-side HC read ends here
    const sc::WeightRef* w_router = model_->weights().find((bp + "ffn_gate_inp.weight").c_str());
    static const bool dec_batch_r = env_on("STRATA_DEC_BATCH", true);
    try {
        if (dec_batch_r && n > 1 && w_router != nullptr && sk::native_router_enabled() && NE == 512 && K == 10) {
            sk::bf16_gemv_fp32_mmvf_multi(mixed_, N, (const uint16_t*) w_router->data, router_logits_, NE, N, NE, n,
                                          (void*) s);
            sk::native_router_top10_multi(router_logits_, ids_dev_, w_dev_, n, (void*) s);
        } else {
            for (int t = 0; t < n; ++t) {
                // moe_route (layer.cpp:172, transcribed): the bf16 router GEMV + the pinned native top-10.
                const sc::WeightRef* wr = w_router ? w_router
                                                   : model_->weights().find((bp + "ffn_gate_inp.weight").c_str());
                if (!wr) { failed_ = true; err_ = "execute: ffn_gate_inp.weight is missing"; return; }
                sk::bf16_gemv_fp32_mmvf(mixed_ + (size_t) t * N, (const uint16_t*) wr->data,
                                        router_logits_ + (size_t) t * NE, (int) N, (int) NE, (void*) s);
                sk::native_router_top10(router_logits_ + (size_t) t * NE, ids_dev_ + t * K, w_dev_ + t * K, (void*) s);
            }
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
        if (res_dirty_ && !sync_res_dev(s, err_)) { failed_ = true; return; }
        sk::route_prior_top10(router_logits_, res_dev_ + (size_t) layer * (size_t) NE, route_prior_,
                              ids_dev_, w_dev_, n, (void*) s);
    }
    t1_rec(layer, 4, s);   // §332: the router and (opt-in) the residency prior end here

    // §333: the device-resolved hit plan.  ids_dev_ and res_dev_ are already on this stream, so the resident
    // share of this window's routed experts is planned and launched HERE instead of after the ids cross to the
    // host and the pool's plan crosses back - the §332 anatomy priced that round-trip at 7.82 ms of host wait
    // per T=1 token against 0.51 ms of actual transfer.  The q8_1 quantize moves with the launch, because the
    // grouped kernel reads nat_xq_win_ and must not read it before it is written.
    //
    // hit_stream_ forks at ev_xq_, a stream-event edge and the only edge this path needs: the plan kernel reads
    // ids_dev_ and res_dev_ (both written earlier on cap_) and the grouped launch reads nat_xq_win_ (written
    // just now).  Nothing on hit_stream_ looks at host state, so there is nothing there for it to wait for -
    // which is what keeps spin_wait_nodes at 0 by construction, not by inspection.  The launch gets its own
    // scratch: the host plan's PCIe launch runs on the fetch stream beside it and the two must not share one.
    //
    // The residency tier cannot move under this launch: swaps happen at the residency epoch boundary in
    // begin_window, never mid-window, and the PCIe share streams from the pool's own arena (mode 1 reads the
    // arena's device alias; the copy-engine fetch is skipped), not from the tier's slots.
    if (bypass_) {
        // §333: this layer-window's parity.  Everything the bypass writes lands in the parity-1 pair on odd
        // layers, so the fetch stream's combine of the PREVIOUS layer reads the other one.
        bp_par_ ^= 1;
        bp_out_ = bp_par_ ? hit_out_b_ : hit_out_;
        int32_t* const mdev = bp_par_ ? miss_dev_b_ : miss_dev_;
        int32_t* const mhost = bp_par_ ? h_miss_b_ : h_miss_;
        // The plan kernel and the grouped launch share one stream so the launch is ordered behind its plan for
        // free.  The SERIAL diagnostic folds them onto the window stream: same plan, same rows, no overlap.
        const cudaStream_t hs = bp_serial_ ? s : hit_stream_;
        // §333: this layer's quantize writes nat_xq_win_, and the PREVIOUS layer's grouped launch on hit_stream_
        // is still reading it.  The shipped path has that ordering for free - its grouped launch runs on the
        // fetch stream, and the executor rejoins the fetch stream to the window stream by event before the next
        // layer runs.  hit_stream_ is the bypass's own stream, so the edge has to be stated: a stream-event
        // dependency on the window stream, never a host wait and never a device-side wait on host state.
        if (bp_layers_ > 0 && cudaStreamWaitEvent(s, ev_hit_b_, 0) != cudaSuccess) {
            failed_ = true; err_ = "execute layer " + std::to_string(layer) + ": the hit-stream join failed"; return;
        }
        // The plan kernel reads this layer's residency row from res_dev_, so the mirror must be current: the
        // route-prior block above uploads it only when the prior is on.  A memcpy on this stream, never a wait.
        if (res_dirty_ && !sync_res_dev(s, err_)) { failed_ = true; return; }
        const auto& blay = sk::cpu::expert_layout();
        const auto& bf = blay.fmt[(size_t) layer];
        const float* bxsrc = mixed_;
        if (bf.had_gu && had_gu_any_) {
            sk::hadamard_rows(mixed_, nat_xr_win_, n, N, bf.had_block, had_sx_, (void*) s);
            bxsrc = nat_xr_win_;
        }
        sk::quantize_q8_1_rows(bxsrc, n, N, nat_xq_win_, (void*) s);
        // The plan kernel reads the routed ids on hit_stream_, and the NEXT layer's router writes ids_dev_ on the
        // window stream (native_router_top10 at the head of execute).  Nothing orders the two: the shipped path
        // never has a device reader of ids_dev_, because its plan is resolved on the host and the grouped launch
        // reads the plan, not the ids.  Copy the ids into this layer's parity buffer on the stream that produced
        // them - 40 bytes at T=1 - and the launch reads a buffer no router is writing.  Layer L+2's copy is
        // ordered behind layer L's launch by the hit-stream join above, which is what makes two buffers enough.
        if (cudaMemcpyAsync(ids_bp_dev_[bp_par_], ids_dev_, (size_t) n * K * 4, cudaMemcpyDeviceToDevice,
                            s) != cudaSuccess) {
            failed_ = true; err_ = "execute layer " + std::to_string(layer) + ": the ids parity copy failed"; return;
        }
        if (cudaEventRecord(ev_xq_, s) != cudaSuccess ||
            (!bp_serial_ && cudaStreamWaitEvent(hit_stream_, ev_xq_, 0) != cudaSuccess)) {
            failed_ = true; err_ = "execute layer " + std::to_string(layer) + ": the bypass fork failed"; return;
        }
        v2k::HitPlan hp;
        hp.ids = ids_bp_dev_[bp_par_];
        hp.res_row = res_dev_ + (size_t) layer * (size_t) NE;
        hp.n_expert = (int) NE;
        hp.n_slots = bp_nslots_;
        hp.n_entries = n * (int) K;
        hp.K = (int) K;
        hp.cache_base = (unsigned long long) (uintptr_t) disp_.cache_base;
        hp.blob_bytes = (unsigned long long) disp_.cache_blob;
        hp.slot_off = (const unsigned long long*) slot_off_dev_;   // the DEVICE mirror of the arena's slot offsets
        hp.counts = dplan_dev_;
        hp.start = dplan_dev_ + 4;
        hp.dst = dplan_dev_ + 4 + (int) (sink_.cap + 1);
        hp.tok = hp.dst + (int) sink_.cap;
        hp.ptr = (unsigned long long*) (dplan_dev_ + ptr_off_);
        hp.miss = mdev;
        hp.cap = (int) sink_.cap;
        if (!v2k::resolve_hit_plan(hp, hs)) {
            failed_ = true; err_ = "execute layer " + std::to_string(layer) + ": resolve_hit_plan failed"; return;
        }
        if (cudaMemcpyAsync(mhost, mdev, (size_t) (sink_.cap + 1) * 4, cudaMemcpyDeviceToHost,
                            hs) != cudaSuccess ||
            cudaEventRecord(ev_miss_, hs) != cudaSuccess ||
            cudaEventRecord(ev_hit_a_, hs) != cudaSuccess) {
            failed_ = true; err_ = "execute layer " + std::to_string(layer) + ": the bypass miss copy failed";
            return;
        }
        // The shipped hit path's shape (publish_hit_plan): a VALUE layout built from the const fmt entry, with
        // the Hadamard fields set on the copy - expert_layout() hands back a const reference.
        sk::NativeExpertLayout L = sk::native_expert_layout(bf.gu_type, bf.d_type, N, NFF);
        if (bf.had_d) { L.had_block = bf.had_block; L.d_signs = had_sh_; }
        // §333: the probe's expert-hit span (slots 13/14) belongs to THIS launch under the bypass - the pool's
        // publish never launches a VRAM group here, and on a zero-miss layer its dispatch is skipped entirely, so
        // gating the pair on the bypass and recording it on hit_stream_ keeps the span real for every layer-window
        // instead of leaving a pair of events unrecorded for the probe to read.
        t1_rec(layer, 13, hs);
        sk::native_expert_grouped(L, hp.ptr, hp.start, hp.counts, hp.dst, hp.tok, (int64_t) sink_.cap,
                                  (int64_t) sink_.cap, nat_xq_win_, dhit_scratch_, bp_out_, (void*) hs, 0);
        t1_rec(layer, 14, hs);
        if (cudaGetLastError() != cudaSuccess) {
            failed_ = true;
            err_ = "execute layer " + std::to_string(layer) + ": native_expert_grouped (device plan) failed";
            return;
        }
        if (cudaEventRecord(ev_hit_b_, hs) != cudaSuccess) {
            failed_ = true; err_ = "execute layer " + std::to_string(layer) + ": the bypass event b failed"; return;
        }
        ++bp_layers_;
    }

    // ---- the publish: x/ids/weights to pinned staging, the event marking the crossing.  No GPU wait node
    // anywhere: the host waits on the event in fetch(), the pool runs on the CPU, the GPU goes to the shared
    // expert below.  (The shipped doorbell's pinned publish is the same three spans; the rings/plan machinery
    // behind it feeds the GPU grouped launch, which the parity path does not run.)
    t1_rec(layer, 5, s);   // §332: 5 -> 6 below IS the publish DtoH transfer span on this stream
    // §333: under the bypass the activations do not cross until the host knows whether it needs them - about
    // half the T=1 layer-windows never do.  The test is first in the || chain, so an unset arm issues exactly
    // the same three copies in exactly the same order as before.
    if ((!bypass_ && cudaMemcpyAsync(h_x_, mixed_, (size_t) n * N * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess) ||
        cudaMemcpyAsync(h_ids_, ids_dev_, (size_t) n * K * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaMemcpyAsync(h_w_, w_dev_, (size_t) n * K * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaEventRecord(ev_pub_, s) != cudaSuccess) {
        failed_ = true; err_ = "execute: the publish staging failed"; return;
    }
    t1_rec(layer, 6, s);

    // ---- the shared expert (verify.cpp:2270-2312), forked onto its own stream after the publish - the
    // shipped STRATA_SH_FORK_LATE order (publish first, then fork), so the pool's wall time overlaps it.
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
    t1_rec(layer, 11, sh_stream_);   // §332: the shared expert's own span starts on its stream
    try {
        // shared_expert_native_bf16 is pinned on (the --native toggle set), so the f32->bf16 bulk conversion is
        // skipped exactly as the shipped code skips it; the flag word is 0 (no lfuse, no sg gate).
        sk::shared_expert_multi(n, mixed_, nullptr, nsw, (const uint16_t*) wgi->data, sh_gate_, sh_up_, sh_g_,
                                shared_, N, NFF, (void*) sh_stream_, nullptr, 0);
    } catch (const std::exception& e) {
        failed_ = true; err_ = "execute shared expert layer " + std::to_string(layer) + ": " + e.what(); return;
    }
    if (cudaEventRecord(ev_sh_join_, sh_stream_) != cudaSuccess) {
        failed_ = true; err_ = "execute: the shared-expert join could not be recorded"; return;
    }
    t1_rec(layer, 12, sh_stream_);   // §332: ...and ends at its join event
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
    // §332: the GPU expert-hit span (the grouped launch) bracketed here.  §333: under the bypass the pair belongs
    // to the device-resolved launch on hit_stream_ (execute records it there), and these two events are the SAME
    // handles - recording them here would overwrite that span with an empty one.
    if (!h.bypass_) h.t1_rec(h.disp_.layers, 13, s);
    // §333: under the bypass the pair already brackets the DEVICE-resolved launch on hit_stream_.  Recording it
    // again here would re-point ev_hit_b_ at this stream's PCIe launch, and the hit add's wait on ev_hit_b_
    // would then read hit_out_ rows the device launch had not finished writing.  The PCIe launch needs no event
    // of its own: it is issued on the fetch stream, the same stream the add runs on.
    if (!h.bypass_ && cudaEventRecord(h.ev_hit_a_, s) != cudaSuccess) {
        h.failed_ = true; h.err_ = "publish_hit_plan: event a"; return;
    }
    // §333: with the bypass on, the resident share was already planned and launched from the DEVICE plan on
    // hit_stream_ beside the router.  The pool's plan is still built (it decides the PCIe share and the census
    // counts the same entries), but launching its VRAM groups again would compute the same rows twice into the
    // same output and race one scratch across two streams.
    if (!h.bypass_)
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
        sk::native_expert_grouped(L, gp2, gs2, cnt + 2, dst, tok, h.sink_.cap, h.sink_.cap, h.nat_xq_win_,
                                  h.hit_scratch_, h.bp_out_, (void*) s, kPcieGroupRows);
    }
    if (!h.bypass_ && cudaEventRecord(h.ev_hit_b_, s) != cudaSuccess) {
        h.failed_ = true; h.err_ = "publish_hit_plan: event b"; return;
    }
    if (!h.bypass_) h.t1_rec(h.disp_.layers, 14, s);   // §333: the bypass records this pair on hit_stream_
    (void) cudaEventQuery(h.ev_hit_b_);   // one driver entry: let the queued work start beside the pool
    (void) cudaGetLastError();            // ...and its status is not a launch failure for the next wrapper
}

// ------------------------------------------------------------------ fetch: the pool and the combine (post)
// The Verifier's `post(l, grp)` expert path (verify.cpp:2350-2510) for the parity arms: the plan comes from the
// host pool (the doorbell/rings arm), the parts cross at fixed pinned addresses, and the combine is the pinned
// native multi arm.  The GPU grouped launch and the hit path are the residency optimization the parity runs
// route around (bit-identical by `--expert-cache-cpu-order`, R4.2h).
void CompositionHook::fetch(int layer, const StreamDeviceTable& table, cudaStream_t s) {
    (void) table;
    if (failed_) return;
    const int n = (int) rows_.size();
    if (n <= 0 || n > MT_) return;   // execute already latched the failure
    const sc::ModelGeometry& g = model_->geometry();
    const int64_t N = g.n_embd, K = topk_;
    const bool qsa = sc::is_qsa_layer(g, layer);
    int64_t qsa_i = -1;
    if (qsa) { int64_t qi = 0; for (int64_t l = 0; l < layer; ++l) if (sc::is_qsa_layer(g, l)) ++qi; qsa_i = qi; }

    // The publish event: a CPU wait, never a GPU one.
    {
        TeleSpan tele_pub(tele_.on, tele_.ms_pub_wait);   // §328 A1: how much of the window is THIS wait
        TeleSpan t1_pubwait(t1_.on && n == 1, t1_.h_pub_wait);   // §332: the same wait, T=1 only
        TeleSpan t1_pubwait4(t1_.on && n == 4, t1_.h_pub_wait4);   // §333: the same wait, T=4 (the bypass pays here too)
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
    bool bp_zero = false;   // §333: this layer-window has no CPU miss at all (the device plan and the host agree)
    if (hits_on) {
        if (!bypass_) {   // §333: under the bypass execute() already quantized on the window stream, beside the
                          // launch that reads it; repeating it here would quantize the same rows twice.
            const auto& lay = sk::cpu::expert_layout();
            const auto& f = lay.fmt[(size_t) layer];
            const float* xsrc = mixed_;
            if (f.had_gu && had_gu_any_) {
                sk::hadamard_rows(mixed_, nat_xr_win_, n, N, f.had_block, had_sx_, s);
                xsrc = nat_xr_win_;
            }
            sk::quantize_q8_1_rows(xsrc, n, N, nat_xq_win_, (void*) s);
        }
        t1_rec(layer, 7, s);   // §332: the q8_1 activation quant ends here
        if (bypass_) {
            // §333: the host's own read of the same two tables the device plan read.  The miss list the device
            // emitted lands on hit_stream_, forked at ev_xq_ BEFORE the publish was even enqueued, so by the
            // time the publish wait above returned this copy has usually landed: the wait below is a driver
            // entry, not a stall.  The two views must agree ENTRY FOR ENTRY - the GPU has already computed the
            // rows the device plan named, so a set that differs from the host's would either compute a row
            // twice or leave one out of the combine.  A disagreement latches the window: same class of defect
            // as plan_rejects != 0, and stale parts must never ride into a combine.
            if (cudaEventSynchronize(ev_miss_) != cudaSuccess) {
                failed_ = true;
                err_ = "fetch layer " + std::to_string(layer) + ": the device miss list never landed";
                return;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            int hmi[512];
            int host_miss = 0;
            for (int i = 0; i < n * (int) K; ++i) {
                const int32_t e = h_ids_[i];
                const int32_t sl = (e >= 0 && e < (int32_t) g.n_expert)
                                       ? res_[(size_t) layer * (size_t) g.n_expert + (size_t) e] : sc::kNotResident;
                if (sl >= 0 && sl < bp_nslots_) continue;   // resident: the GPU already has this row
                if (host_miss < 512) hmi[host_miss] = i;
                ++host_miss;
            }
            const int32_t* const mh = bp_par_ ? h_miss_b_ : h_miss_;
            const int dev_miss = (int) mh[0];
            if (dev_miss != host_miss || host_miss > (int) sink_.cap) {
                ++bp_mismatch_; failed_ = true;
                err_ = "fetch layer " + std::to_string(layer) + ": the device hit plan sees " +
                       std::to_string(dev_miss) + " misses, the host sees " + std::to_string(host_miss);
                return;
            }
            for (int m = 0; m < host_miss; ++m)
                if ((int32_t) mh[1 + m] != hmi[m]) {
                    ++bp_mismatch_; failed_ = true;
                    err_ = "fetch layer " + std::to_string(layer) + ": the device hit plan and the host disagree on miss " +
                           std::to_string(m);
                    return;
                }
            bp_zero = (host_miss == 0);
            if (bp_zero) ++bp_skip_;
        }
        if (!bp_zero)
            for (int i = 0; i < n * (int) K; ++i)
                if (res_[(size_t) layer * (size_t) g.n_expert + (size_t) h_ids_[i]] >= 0) {
                    std::memset(h_ymiss_ + (size_t) i * N, 0, (size_t) N * 4);
                    ++n_hit_rows;
                }
        pub_stream_ = s;
        // §333: with no misses the pool never runs, so publish_hit_plan never sets pub_entries_; the device
        // plan launched every routed entry, and that is what the census below must count.
        pub_entries_ = bp_zero ? n * (int) K : 0;
    }
    // The verify-window pool path (expert_source.cpp:4933) - the arm the shipped engine runs for a native pack.
    // The single-token `expert_pool_dispatch` REFUSES native packs (plan v0.3 P6); calling it left every layer's
    // expert parts silently stale (disp_.failed latches and the old code never checked it) - the parity bug.
    // With plan/host_res/peer/fs all null, every entry is a CPU miss: the `--expert-cache-cpu-order` arm.
    disp_.layers = layer;
    if (bp_zero) {
        // §333: nothing to dispatch.  Every routed row was computed on the GPU beside the router, so the pool
        // call, the streamed-row zeroing above and the parts upload below are all skipped, and the combine
        // reads the GPU's rows where parts_dev_ would have been.  The shipped engine has the same shape for
        // the same case (native_moe_combine_multi_hits, "0.0f + hit[i], without the zero fill and the add
        // launch"), which is why this is a skip and not a different arithmetic.
        bp_entries_ += (int64_t) n * K;
        // The census's gpu_hit comes from this pair; a skipped layer never reaches the add block where the
        // elapsed time is read, so read it here - a query, never a wait.  A layer whose launch is still running
        // simply does not add to gpu_hit this window, which makes the bypass arm's gpu_hit a lower bound.
        if (cudaEventQuery(ev_hit_b_) == cudaSuccess) {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, ev_hit_a_, ev_hit_b_) == cudaSuccess) st_.ms_hit += ms;
        }
        // Informational queries must not leave their status in the last-error slot: every launch wrapper here
        // decides its own success with cudaGetLastError(), and a NotReady or a failed elapsed read would be
        // reported as the next layer's kernel launch failing.
        (void) cudaGetLastError();
    } else {
        if (bypass_) {
            // §333: this layer owes CPU work, so the activations cross now - execute() skipped the copy because
            // about half the T=1 layer-windows never need it.  The fetch stream already waits on the executor's
            // join event from execute(), so this copy cannot pass the mixer's write to mixed_, and the next
            // layer's write is queued behind this stream's own end event.
            if (cudaMemcpyAsync(h_x_, mixed_, (size_t) n * N * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
                cudaEventRecord(ev_pub_x_, s) != cudaSuccess || cudaEventSynchronize(ev_pub_x_) != cudaSuccess) {
                failed_ = true;
                err_ = "fetch layer " + std::to_string(layer) + ": the late activation publish failed";
                return;
            }
        }
        sc::expert_pool_dispatch_multi(disp_, h_x_, h_ids_, n, (int) K, h_ymiss_);
        st_.pool_calls += n;
    }
    st_.ms_pool += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    t1_rec(layer, 8, s);   // §332: the pool dispatch ends (its grouped launch was enqueued inside it)
    st_.routed_entries += (int64_t) n * K;
    res_svc_.note((int) layer, h_ids_, n * K, ResidencyService::Origin::Window);
    /// §328f: the PCIe share's rows.  The pool plans them (kind 1) and the GPU computes them from the arena, but
    /// nobody zeroes the row: the pool SKIPS the host memset for kind 0/1 rows because in the v1 window
    /// `copy_rows_from_mapped_kernel` zeroes them on the device (expert_source.cpp:5331), and the v2 upload is the
    /// plain `copy_from_mapped`.  The resident rows were zeroed before the dispatch; the streamed ones are zeroed
    /// HERE, before the parts cross, or the combine adds a stale row on top of the GPU's answer.
    int pcie_now = 0;
    // §333: on a skipped layer the pool never ran, so sink_.counts[2] is the PREVIOUS layer's PCIe plan - reading
    // it here would zero rows this layer does not own and inflate the streaming counters.
    if (!bp_zero && hits_on && disp_.pcie_num > 0 && sink_.counts[2] > 0) {
        const int32_t e0 = sink_.start2[0], e1 = sink_.counts[1];
        for (int32_t j = e0; j < e1; ++j) {
            const int32_t i = sink_.dst[j];
            if (i < 0 || i >= n * (int) K) continue;
            std::memset(h_ymiss_ + (size_t) i * N, 0, (size_t) N * 4);
            ++pcie_now;
        }
        st_.pcie_entries += pcie_now;
        st_.pcie_groups += sink_.counts[2];
    }
    {   // HYDRAGEN_V2_TRACE=<path>: the routed pairs of every layer of every window, for the residency
        // study (which hot set a slot budget must hold).  Diagnostic tap: stripped before gate runs.
        static const char* trp = getenv("HYDRAGEN_V2_TRACE");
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
            if (bp_zero) {
                // §333: the pool's plan list is the usual basis, and it did not run this layer.  Every entry
                // was resident and GPU-computed, so each row owes K hits - the same number the plan would show.
                for (int row = 0; row < n; ++row) row_hit_win_[(size_t) row] = (int) K;
            } else {
            const int32_t vend = sink_.counts[2] > 0 ? sink_.start2[0] : sink_.counts[1];
            for (int32_t j = 0; j < vend; ++j) {
                const int32_t i = sink_.dst[j];
                if (i < 0 || i >= n * (int) K) continue;
                ++row_hit_win_[(size_t) i / (size_t) K];
            }
            }
            for (int row = 0; row < n; ++row) {
                auto it = streams_.find(row_ctx_[(size_t) row]);
                if (it == streams_.end()) continue;
                it->second.exp_hit += row_hit_win_[(size_t) row];
                it->second.exp_look += (int64_t) K;
            }
        }
        if (tele_.on && layer >= 0 && layer < kTeleMaxLayers) {
            tele_.layer_hit[layer] += pub_entries_ - pcie_now;
            tele_.layer_miss[layer] += (int64_t) n * K - pub_entries_ + pcie_now;
            tele_.hit_since_restore += pub_entries_ - pcie_now;
            tele_.look_since_restore += (int64_t) n * K;
        }
        if (pub_entries_ > 0) {
            ++st_.hit_layers;
            if (cudaEventQuery(ev_hit_b_) == cudaErrorNotReady) ++st_.overlapped_layers;   // GPU still busy
            if (cudaEventQuery(ev_hit_a_) == cudaSuccess) ++st_.hit_started_layers;   // GPU ran beside the pool
            // A NotReady from a census query is a counter, not a launch failure: clear it, or the next launch
            // wrapper's cudaGetLastError() reports it as its own and latches a window that never faulted.
            (void) cudaGetLastError();
        }
    }
    // §332: the per-token residency anatomy the census cannot answer.  A T=1 layer-window is ALL-GPU when
    // every routed entry was computed on the GPU: either VRAM-resident or PCIe-streamed (zero_cpu_layers -
    // zero CPU work at all), or strictly VRAM-resident, the census's own hit definition (all_vram_layers).
    // The two differ exactly by the streaming share.  The Architect asked for this fraction because a layer
    // with no CPU miss still pays the publish round-trip, the zeroing pass and the copy_from_mapped.
    if (t1_.on && n == 1) {
        ++t1_.layers;
        if (hits_on) {
            if ((int64_t) n * K - pub_entries_ <= 0) ++t1_.zero_cpu_layers;
            if ((int64_t) n * K - (pub_entries_ - pcie_now) <= 0) ++t1_.all_vram_layers;
        }
    }
    // §333: the same anatomy on the T=4 path, where the bypass's saving has to show too.  Host counters only:
    // the event chain stays T=1-only, so a T=4 window pays no extra cudaEventRecord.
    if (t1_.on && n == 4) {
        ++t1_.layers4;
        if (hits_on) {
            if ((int64_t) n * K - pub_entries_ <= 0) ++t1_.zero4;
            if ((int64_t) n * K - (pub_entries_ - pcie_now) <= 0) ++t1_.all_vram4;
        }
    }
    if (disp_.fail != nullptr) {   // a latched pool failure is fatal: never let stale parts ride on
        failed_ = true;
        err_ = "fetch layer " + std::to_string(layer) + ": expert pool: " + disp_.fail;
        return;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);

    {   // §328 A1: the parts upload - the mapped copy, the hit add, and the wait on the hit kernel's end event.
        TeleSpan tele_up(tele_.on, tele_.ms_upload);
        TeleSpan t1_up(t1_.on && n == 1, t1_.h_upload);   // §332: the same span, T=1 only
        TeleSpan t1_up4(t1_.on && n == 4, t1_.h_upload4);   // §333: the same span, T=4
        // The parts ride to the device at fixed addresses (the mapped-copy law), then the combine runs on the side
        // stream and joins the shared expert by event; the executor's own event rejoins this stream to the window.
        float* y_dev = nullptr;
        if (cudaHostGetDevicePointer((void**) &y_dev, h_ymiss_, 0) != cudaSuccess || !y_dev) {
            failed_ = true; err_ = "fetch: the parts staging is not pinned"; return;
        }
        // §333: with no misses there are no parts to upload and nothing to add - the GPU's rows are already in
        // hit_out_ and the combine reads them there.
        if (!bp_zero) sk::copy_from_mapped(parts_dev_, y_dev, (int64_t) n * K * N, (void*) s);
        if (!bp_zero && hits_on && pub_entries_ > 0) {
            // The GPU's rows join the CPU's: parts += hit_out for exactly the planned entry rows (the same
            // moe_hit_add the shipped window path uses; the plan's counts[1] is the device-side entry count).
            sk::moe_hit_add(parts_dev_, bp_out_, plan_dev_ + 4 + (sink_.cap + 1), plan_dev_ + 1,
                            sink_.cap, N, (void*) s);
            if (cudaEventSynchronize(ev_hit_b_) == cudaSuccess) {
                float ms = 0.f;
                if (cudaEventElapsedTime(&ms, ev_hit_a_, ev_hit_b_) == cudaSuccess) st_.ms_hit += ms;
            }
            (void) cudaGetLastError();   // the census read's status is not the next launch's failure
        }
    }
    t1_rec(layer, 9, s);   // §332: the parts upload ends here
    TeleSpan tele_cmb(tele_.on, tele_.ms_combine);   // §328 A1: the block tail's issue time (join + combine)
    TeleSpan t1_cmb(t1_.on && n == 1, t1_.h_combine);   // §332: the same span, T=1 only
    if (cudaStreamWaitEvent(s, ev_sh_join_, 0) != cudaSuccess) {
        failed_ = true; err_ = "fetch: the shared expert could not join"; return;
    }
    // §333: a zero-miss layer's routed rows never left the GPU.  hit_out_ carries them in exactly the parts
    // layout (row token*K + k), because the device plan wrote ent_dst = the entry index; a zeroed parts row
    // plus moe_hit_add is the same value, so the combine's arithmetic is unchanged.  The rows are ordered
    // behind the launch by a stream-event edge - the join, never a wait node.
    if (bp_zero && cudaStreamWaitEvent(s, ev_hit_b_, 0) != cudaSuccess) {
        failed_ = true; err_ = "fetch: the device expert launch could not join the combine"; return;
    }
    float* cbase = bp_zero ? bp_out_ : parts_dev_;
    static const bool dec_batch_c = env_on("STRATA_DEC_BATCH", true);
    if (dec_batch_c && n > 1 && sk::native_moe_combine_enabled())
        sk::native_moe_combine_multi(cbase, w_dev_, shared_, bo_, N, K, n, (void*) s);
    else
        for (int t = 0; t < n; ++t)
            sk::native_moe_combine(cbase + (size_t) t * K * N, w_dev_ + t * K, shared_ + (size_t) t * N,
                                   bo_ + (size_t) t * N, N, K, (void*) s);
    // The last layer's FFN half lands in R here (verify.cpp:2500-2504, the non-fused head arm: fuse_head_gr is
    // off by default on this box).  Every other layer's FFN half is folded by the next layer's first mixer read.
    if (layer == (int) g.n_layers - 1) {
        static const bool no_multi_gr = env_on("STRATA_NO_MULTI_GR", false);
        if (dec_batch_c && !no_multi_gr)
            sk::gr_write_multi(R_, bo_, inj2_, sk::GrShapes{N, g.hc, g.hc_lr}, R_, n, (void*) s);
        else
            for (int t = 0; t < n; ++t)
                sk::gr_write(R_ + (size_t) t * g.hc * N, bo_ + (size_t) t * N, inj2_ + (size_t) t * g.hc,
                             sk::GrShapes{N, g.hc, g.hc_lr}, R_ + (size_t) t * g.hc * N, (void*) s);
    }
    if (qsa) {
        for (size_t r = 0; r < rows_.size(); ++r) {
            StreamCtx& c = streams_.at(rows_[r].stream_id);
            if (!scatter_indexer(c, qsa_i, rows_[r].pos, s)) { failed_ = true; err_ = "scatter_indexer failed"; return; }
        }
    }
    t1_rec(layer, 10, s);   // §332: the fetch ends (combine, gr_write and the indexer scatter all issued)
}

// ------------------------------------------------------------------ the head (verify.cpp:2530-2645)
bool CompositionHook::finish_window(const std::vector<WindowRow>& rows, cudaStream_t s, std::string& err) {
    if (failed_) { err = err_; return false; }
    const int T = (int) rows.size();
    if (T <= 0 || T > MT_) { err = "finish_window: the window is empty or wider than the buffers"; return false; }
    const sc::ModelGeometry& g = model_->geometry();
    const int64_t N = g.n_embd, HC = g.hc;
    constexpr float EPS = 1e-6f;
    // §332: the norm+head block.  Its pair sits in the two slots past the per-layer block, so the head is a
    // per-window span while every other stage is per-layer.
    t1_rec((int) g.n_layers, kT1HeadA, s);
    const sc::WeightRef* hn = model_->weights().find("output_hc_norm.weight");
    const sc::WeightRef* hd = model_->weights().find("output_hc_down.weight");
    const sc::WeightRef* hu = model_->weights().find("output_hc_up.weight");
    if (!hn || !hd || !hu) { err = "finish_window: an output_hc_* weight is missing"; return false; }
    static const bool head_mix_multi = env_on("STRATA_HEAD_MIX_MULTI", true);
    static const bool mmvq_il = env_on("STRATA_MMVQ_IL", true);
    for (int h0 = 0; h0 < T; h0 += sk::kFusedGrMaxT) {
        const int HT = std::min(T - h0, sk::kFusedGrMaxT);
        const bool mix_q8 = hd->hc_q8 != nullptr && hu->hc_q8 != nullptr && model_->head().loaded();
        bool q8_head = false;
        if (mix_q8) {
            sk::FusedGrArgs fa[sk::kFusedGrMaxT]{};
            for (int t = h0; t < h0 + HT; ++t) {
                sk::FusedGrArgs& a = fa[t - h0];
                a.R = R_ + (size_t) t * HC * N; a.R_out = R_ + (size_t) t * HC * N; a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.w_inject = nullptr;
                a.q8_down = (const uint8_t*) hd->hc_q8; a.q8_up = (const uint8_t*) hu->hc_q8;
                a.eps = EPS; a.lo = lo_ + (size_t) t * g.hc_lr; a.rs = rs_ + (size_t) t * HC;
                a.mixed = head_mixed_ + (size_t) t * N;
            }
            q8_head = sk::fused_gr_read_multi(fa, HT, xn_ + (size_t) h0 * HC * N, (void*) s, nullptr, 0);
        } else if (head_mix_multi && model_->head().loaded()) {
            if (hn->kind != sc::WeightKind::F32 || hd->kind != sc::WeightKind::Bf16InF32 ||
                hu->kind != sc::WeightKind::Bf16InF32) {
                err = "finish_window: the output_hc_* weights have the wrong engine forms"; return false;
            }
            sk::FusedGrArgs fa[sk::kFusedGrMaxT]{};
            for (int t = h0; t < h0 + HT; ++t) {
                sk::FusedGrArgs& a = fa[t - h0];
                a.R = R_ + (size_t) t * HC * N; a.R_out = R_ + (size_t) t * HC * N; a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.eps = EPS;
                a.lo = lo_ + (size_t) t * g.hc_lr; a.rs = rs_ + (size_t) t * HC; a.mixed = head_mixed_ + (size_t) t * N;
            }
            q8_head = sk::fused_gr_read_multi(fa, HT, xn_ + (size_t) h0 * HC * N, (void*) s, nullptr, 0);
        } else {
            // The per-token mixer (lm_head_mix) lives in layer.cpp, off the keep-list; the pinned arms above
            // cover the native pack (head_mix_multi defaults on for CUDA).  Anything else is a boundary event.
            err = "finish_window: no head-mixer arm is available (head loaded=" +
                  std::to_string((int) model_->head().loaded()) + ")";
            return false;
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
    for (int t = 0; t < T; ++t) {
        StreamCtx& c = streams_.at(rows[t].stream_id);
        if (cudaMemcpyAsync(c.logits, head_logits_ + (size_t) t * g.n_vocab, (size_t) g.n_vocab * 4,
                            cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
            err = "finish_window: the logits copy-out failed"; return false;
        }
    }
    t1_rec((int) g.n_layers, kT1HeadB, s);   // §332: the head ends with the logits copy-out
    // The epoch boundary sits here, after every kernel of the window has been queued on this stream:
    // the swap's copies queue behind them on the SAME stream, so the driver orders a slot's rewrite
    // after its last read and before the next window's grouped launch.  No wait node, no host sync.
    // §333: the epoch pass rewrites (and re-purposes) arena slots on THIS stream.  Shipped, the window's last
    // grouped launch runs on a stream the executor has already rejoined here, so a slot's rewrite can never pass
    // its last read.  Under the bypass that launch runs on hit_stream_, which nothing else knows about: state the
    // edge, or an eviction that lands while the window's device-plan launch is still reading the arena is an
    // illegal access - reported at whatever innocent kernel checks the flag next, and silent as wrong data
    // otherwise.  A stream-event edge on the window stream: no host wait, no device-side wait on host state.
    if (bypass_ && bp_layers_ > 0 && cudaStreamWaitEvent(s, ev_hit_b_, 0) != cudaSuccess) {
        failed_ = true; err_ = "finish_window: the hit stream could not join the epoch pass"; return false;
    }
    if (!res_.empty() && !res_svc_.epoch_window_end(model_->experts(), model_->expert_source(),
                                                   res_, (void*) s, err, &model_->expert_ranking())) {
        failed_ = true; err_ = err; return false;
    }
    // §333: the epoch pass above rewrote res_, so the device mirror is stale for the next window's plan kernel.
    // The route prior already needed the same refresh for the router; the bypass needs it whether the prior is
    // on or not, or a layer would plan against the residency of an earlier epoch and the host's entry-for-entry
    // check would latch the window.
    if (route_prior_ > 0.0f || bypass_) res_dirty_ = true;   // §331f: the publish may have retargeted slots the router reads
    st_.res_epochs = res_svc_.stats().epochs;
    st_.res_swaps = res_svc_.stats().swaps;
    st_.res_copy_bytes = res_svc_.stats().copy_bytes;
    if (tele_.on) tele_window_end(s);   // §328 A1: close the window's split
    if (t1_.on) t1_end_window();        // §332: close the T=1 stage chain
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
    tele_.windows_since_restore = tele_.ms_since_restore = 0;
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

// --------------------------------------------------------------- §332 T=1 anatomy probe
// The event ring: kT1PerLayer slots per layer plus the head pair.  Created only when the env asks; with the
// env unset the ring stays empty and t1_rec() never reaches a CUDA call, which is the byte-identical half
// of the #4402 proof (the other half is the A/B: the token stream is identical with the probe ON too,
// because an event record observes a stream, it never orders one).
// §333: the device-resolved hit plan's own state, allocated only when the gate is on, so an unset arm moves
// neither the VRAM budget nor the launch sequence by a byte.  The plan block is the shipped layout at its OWN
// address: the §328f law says two writers need two blocks - one bad offset there aliased start2 onto ptr2 and
// produced `copy_from_mapped launch: an illegal memory access` on the first window of the first request.
bool CompositionHook::bypass_open(std::string& err) {
    const sc::ModelGeometry& g = model_->geometry();
    if (sink_.cap <= 0 || sink_.cap > 512) {
        err = "CompositionHook: the bypass needs a plan cap within 512"; return false;
    }
    if (bp_nslots_ <= 0) { err = "CompositionHook: the bypass needs the tier's slot count"; return false; }
    if (cudaMalloc((void**) &hit_out_b_, (size_t) sk::kWindowMaxT * topk_ * model_->geometry().n_embd * 4) != cudaSuccess ||
        cudaMalloc((void**) &ids_bp_dev_[0], (size_t) MT_ * topk_ * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void**) &ids_bp_dev_[1], (size_t) MT_ * topk_ * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void**) &dplan_dev_, (size_t) h_plan_.size() * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void**) &miss_dev_, (size_t) (sink_.cap + 1) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void**) &miss_dev_b_, (size_t) (sink_.cap + 1) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&dhit_scratch_, sk::native_expert_scratch_bytes((int64_t) sk::kWindowMaxT * topk_, g.n_ff)) != cudaSuccess) {
        err = "CompositionHook: the bypass plan block failed"; return false;
    }
    if (!host_pin((void**) &h_miss_, (size_t) (sink_.cap + 1) * sizeof(int32_t), "h_miss", err) ||
        !host_pin((void**) &h_miss_b_, (size_t) (sink_.cap + 1) * sizeof(int32_t), "h_miss_b", err)) return false;
    if (disp_.cache_slot_off) {   // a variable-stride arena: mirror the offsets the shipped writer reads
        if (cudaMalloc((void**) &slot_off_dev_, (size_t) bp_nslots_ * sizeof(unsigned long long)) != cudaSuccess ||
            cudaMemcpy(slot_off_dev_, disp_.cache_slot_off, (size_t) bp_nslots_ * sizeof(unsigned long long),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "CompositionHook: the slot-offset mirror failed"; return false;
        }
    }
    if (cudaEventCreate(&ev_xq_) != cudaSuccess || cudaEventCreate(&ev_pub_x_) != cudaSuccess ||
        cudaEventCreate(&ev_miss_) != cudaSuccess) {
        err = "CompositionHook: the bypass events failed"; return false;
    }
    if (cudaStreamCreateWithFlags(&hit_stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "CompositionHook: the bypass stream failed"; return false;
    }
    // §333-A DIAGNOSTIC (not a shipping lever): HYDRAGEN_V2_HIT_BYPASS_SERIAL=1 runs the plan kernel and the
    // grouped launch on the WINDOW stream instead of hit_stream_.  Nothing about the plan, the rows or the
    // combine changes - only whether the launch overlaps the publish, the CPU pool and the PCIe share.  It is how
    // the bypass's run-to-run nondeterminism is bisected: serial-and-identical means an ordering gap, serial-and-
    // different means the device plan itself.
    bp_serial_ = env_on("HYDRAGEN_V2_HIT_BYPASS_SERIAL", false);
    if (bp_serial_)
        std::fprintf(stderr, "v2 hit bypass: SERIAL diagnostic - the device plan and launch run on the window "
                             "stream (no overlap; wall time will be worse than the shipped path)\n");
    return true;
}

bool CompositionHook::t1_open(std::string& err) {
    const int64_t nl = model_->geometry().n_layers;
    if (nl <= 0 || nl > kTeleMaxLayers) {
        err = "CompositionHook: the T1 probe needs a layer count within kTeleMaxLayers";
        return false;
    }
    t1_ev_.assign((size_t) nl * (size_t) kT1PerLayer + 2, nullptr);
    for (cudaEvent_t& e : t1_ev_)
        if (cudaEventCreate(&e) != cudaSuccess) {
            err = "CompositionHook: the T1 probe could not create its event ring";
            return false;
        }
    return true;
}

void CompositionHook::t1_begin_window() {
    t1_live_ = (rows_.size() == 1);
    t1_pool0_ = st_.ms_pool;
}

void CompositionHook::t1_end_window() {
    // §333: the T=4 anatomy is host walls and counters, so it closes on every T=4 window; the event chain
    // below stays T=1-only because its records perturb the wall they measure.
    if (t1_.on && rows_.size() == 4) { ++t1_.windows4; t1_.h_pool4 += st_.ms_pool - t1_pool0_; }
    if (!t1_live_ || failed_) return;   // a window that latched a failure has an incomplete chain: drop it
    ++t1_.windows;
    t1_.h_pool += st_.ms_pool - t1_pool0_;
    t1_prev_T_ = 1;
    t1_pending_ = true;
    t1_live_ = false;
}

void CompositionHook::t1_read_prev() {
    if (!t1_.on || !t1_pending_) return;
    t1_pending_ = false;
    const int nl = (int) model_->geometry().n_layers;
    float ms = 0.f;
    auto span = [&](int i, int j) -> double {
        if (cudaEventElapsedTime(&ms, t1_ev_[i], t1_ev_[j]) != cudaSuccess) {
            ++t1_.span_stalls;
            // Clear it.  Every launch wrapper in this core decides its own success with cudaGetLastError(), so a
            // probe span whose events were never recorded would otherwise be reported as the NEXT layer's kernel
            // launch failing - observed as `gdn_state_in failed: invalid resource handle` on a zero-miss layer,
            // where the §333 bypass skips the pool dispatch and with it publish_hit_plan's 13/14 records.
            (void) cudaGetLastError();
            return 0.0;
        }
        ++t1_.span_reads;
        return (double) ms;
    };
    for (int l = 0; l < nl; ++l) {
        const int b = l * kT1PerLayer;
        t1_.g_hc_attn += span(b + 0, b + 1);
        const double attn = span(b + 1, b + 2);
        if (sc::is_qsa_layer(model_->geometry(), l)) t1_.g_qsa += attn; else t1_.g_gdn += attn;
        t1_.g_hc_ffn += span(b + 2, b + 3);
        t1_.g_router += span(b + 3, b + 4);
        t1_.g_pre_pub += span(b + 4, b + 5);
        t1_.g_pub_dtoh += span(b + 5, b + 6);
        t1_.g_post_pub += span(b + 6, b + 7);
        t1_.g_quant_pool += span(b + 7, b + 8);
        t1_.g_upload += span(b + 8, b + 9);
        t1_.g_combine += span(b + 9, b + 10);
        t1_.g_shared += span(b + 11, b + 12);
        t1_.g_hit += span(b + 13, b + 14);
        if (l + 1 < nl) t1_.g_inter += span(b + 10, b + kT1PerLayer + 0);   // the host round-trip between layers
    }
    t1_.g_head += span(nl * kT1PerLayer + kT1HeadA, nl * kT1PerLayer + kT1HeadB);
}

void CompositionHook::t1_dump() const {
    if (!t1_.on || t1_.windows <= 0) return;
    const double w = (double) t1_.windows;
    const double chain = t1_.g_hc_attn + t1_.g_gdn + t1_.g_qsa + t1_.g_hc_ffn + t1_.g_router + t1_.g_pre_pub +
                         t1_.g_pub_dtoh + t1_.g_post_pub + t1_.g_quant_pool + t1_.g_upload + t1_.g_combine +
                         t1_.g_inter + t1_.g_head;
    std::fprintf(stderr,
                 "v2 t1 probe windows %lld layer-windows %lld | GPU ms/token: hc_attn %.2f gdn %.2f qsa %.2f "
                 "hc_ffn %.2f router %.2f pre_pub %.2f publish_dtoH %.2f post_pub %.2f quant_pool %.2f "
                 "upload %.2f combine %.2f inter_layer %.2f head %.2f | chain sum %.2f\n",
                 (long long) t1_.windows, (long long) t1_.layers,
                 t1_.g_hc_attn / w, t1_.g_gdn / w, t1_.g_qsa / w, t1_.g_hc_ffn / w, t1_.g_router / w,
                 t1_.g_pre_pub / w, t1_.g_pub_dtoh / w, t1_.g_post_pub / w, t1_.g_quant_pool / w,
                 t1_.g_upload / w, t1_.g_combine / w, t1_.g_inter / w, t1_.g_head / w, chain / w);
    std::fprintf(stderr,
                 "v2 t1 probe nested GPU ms/token: shared_expert %.2f expert_hit %.2f (inside the chain spans "
                 "above, never added to the sum) | host ms/token: exec %.2f pub_wait %.2f upload %.2f "
                 "combine %.2f pool %.2f\n",
                 t1_.g_shared / w, t1_.g_hit / w, t1_.h_exec / w, t1_.h_pub_wait / w, t1_.h_upload / w,
                 t1_.h_combine / w, t1_.h_pool / w);
    std::fprintf(stderr,
                 "v2 t1 probe residency: layers with ZERO CPU-miss rows %lld/%lld (%.2f%%) | all VRAM-resident "
                 "(census hit) %lld/%lld (%.2f%%) | probe overhead: event records %lld (%.1f per token), "
                 "span reads %lld, not-ready %lld\n",
                 (long long) t1_.zero_cpu_layers, (long long) t1_.layers,
                 100.0 * (double) t1_.zero_cpu_layers / (double) std::max<int64_t>(1, t1_.layers),
                 (long long) t1_.all_vram_layers, (long long) t1_.layers,
                 100.0 * (double) t1_.all_vram_layers / (double) std::max<int64_t>(1, t1_.layers),
                 (long long) t1_.records, (double) t1_.records / w, (long long) t1_.span_reads,
                 (long long) t1_.span_stalls);
    // §333: the same three host walls and the same zero-miss fraction on the T=4 path, per token.  The bypass
    // is aimed at both, and the Architect's gate is T=4 host 40.43 -> <= 33 ms, so the saving has to be
    // readable here rather than inferred from the tele's all-rows line.
    if (t1_.layers4 > 0) {
        const double w4 = (double) std::max<int64_t>(1, t1_.windows4);
        std::fprintf(stderr,
                     "v2 t1 probe T=4 windows %lld layer-windows %lld | host ms/window: pub_wait %.2f upload %.2f "
                     "pool %.2f | layers with ZERO CPU-miss rows %lld/%lld (%.2f%%) | all VRAM-resident %.2f%%\n",
                     (long long) t1_.windows4, (long long) t1_.layers4, t1_.h_pub_wait4 / w4, t1_.h_upload4 / w4,
                     t1_.h_pool4 / w4, (long long) t1_.zero4, (long long) t1_.layers4,
                     100.0 * (double) t1_.zero4 / (double) t1_.layers4,
                     100.0 * (double) t1_.all_vram4 / (double) t1_.layers4);
    }
    std::fflush(stderr);
}

const float* CompositionHook::logits_dev(int64_t stream_id) const {
    auto it = streams_.find(stream_id);
    return it == streams_.end() ? nullptr : it->second.logits;
}

const float* CompositionHook::logits_row(size_t row) const {
    // head_logits_ is MT_ rows wide; a row past the window is out of the window's data.
    if (row >= (size_t) MT_) return nullptr;
    return head_logits_ + row * (size_t) model_->geometry().n_vocab;
}

void CompositionHook::residency_break(int64_t min_swaps) {
    // The service decides at its own epoch boundary; this only says "the census you have been counting is the
    // one that matters now".  A caller with hits off (res_ empty) gets nothing: epoch_window_end returns at
    // once, which is the same answer the cadence would have given.
    res_svc_.break_epoch(min_swaps);
}

int64_t CompositionHook::state_bytes(int64_t stream_id) const {
    auto it = streams_.find(stream_id);
    if (it == streams_.end() || !states_) return 0;
    const StreamStateBytes& sb = states_->bytes();
    return sb.gdn_bytes + sb.ple_bytes + 3 * (int64_t) sizeof(int64_t);   // + ple_prev[2] and pos_next
}

bool CompositionHook::save_state(int64_t stream_id, void* host_dst, int64_t* pos_out) {
    auto it = streams_.find(stream_id);
    if (it == streams_.end() || !states_ || !host_dst) return false;
    StreamCtx& c = it->second;
    const StreamStateBytes& sb = states_->bytes();
    char* p = (char*) host_dst;
    // The durable block is what the next window reads: in BF16 mode gdn_state_in re-derives the FP32 scratch
    // from it at every GDN layer, so the scratch is deliberately NOT part of the checkpoint.
    if (cudaMemcpy(p, c.handle.gdn_state, (size_t) sb.gdn_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    p += sb.gdn_bytes;
    if (cudaMemcpy(p, c.handle.ple_hist, (size_t) sb.ple_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    p += sb.ple_bytes;
    std::memcpy(p, c.ple_prev, sizeof c.ple_prev);
    p += sizeof c.ple_prev;
    std::memcpy(p, &c.pos_next, sizeof c.pos_next);
    if (pos_out) *pos_out = c.pos_next;
    return true;
}

bool CompositionHook::load_state(int64_t stream_id, const void* host_src, int64_t pos_next) {
    auto it = streams_.find(stream_id);
    if (it == streams_.end() || !states_ || !host_src) return false;
    StreamCtx& c = it->second;
    const StreamStateBytes& sb = states_->bytes();
    const char* p = (const char*) host_src;
    if (cudaMemcpy(c.handle.gdn_state, p, (size_t) sb.gdn_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    p += sb.gdn_bytes;
    if (cudaMemcpy(c.handle.ple_hist, p, (size_t) sb.ple_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    p += sb.ple_bytes;
    std::memcpy(c.ple_prev, p, sizeof c.ple_prev);
    p += sizeof c.ple_prev;
    int64_t saved_pos = 0;
    std::memcpy(&saved_pos, p, sizeof saved_pos);
    if (saved_pos != pos_next) return false;      // the block is not the state at the boundary we were offered
    c.pos_next = pos_next;
    return true;
}

}  // namespace hydragen

