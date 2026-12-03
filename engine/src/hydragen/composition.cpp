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
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_family.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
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

// Debug aid (STRATA_V2_DUMP=path): row 0 of the current window at each block stage, to localize a parity
// divergence.  Never set in a gate run.  Records: {int32 tag_len, tag, int32 layer, int32 n, n float32}.
static void v2_dump_host(const char* tag, int layer, const float* host, int64_t n) {
    static const char* path = std::getenv("STRATA_V2_DUMP");
    if (path == nullptr || host == nullptr || !path[0]) return;
    static FILE* f = nullptr;
    if (f == nullptr) { f = std::fopen(path, "ab"); if (f == nullptr) return; }
    const int32_t tl = (int32_t) std::strlen(tag), lv = (int32_t) layer, nn = (int32_t) n;
    std::fwrite(&tl, 4, 1, f); std::fwrite(tag, 1, (size_t) tl, f);
    std::fwrite(&lv, 4, 1, f); std::fwrite(&nn, 4, 1, f);
    std::fwrite(host, 4, (size_t) n, f);
    std::fflush(f);
}
static void v2_dump_row(const char* tag, int layer, const float* dev, int64_t n) {
    static const char* path = std::getenv("STRATA_V2_DUMP");
    if (path == nullptr || dev == nullptr) return;
    static FILE* f = nullptr;
    static float* h = nullptr;
    static int64_t cap = 0;
    if (f == nullptr) { f = std::fopen(path, "ab"); if (f == nullptr) return; }
    if (n > cap) {
        if (h != nullptr) cudaFreeHost(h);
        h = nullptr; cap = 0;
        if (cudaMallocHost((void**) &h, (size_t) n * 4) != cudaSuccess) { cudaGetLastError(); return; }
        cap = n;
    }
    // Order the copy against the window stream: the composition runs on a non-default stream and a legacy-stream
    // cudaMemcpy is NOT ordered against it - without this the dumps read stale/zero buffers (the exactly-zero
    // mix0/hmix rows and the one-stage-lag duplication were this artifact).
    if (cudaDeviceSynchronize() != cudaSuccess) { cudaGetLastError(); return; }
    if (cudaMemcpy(h, dev, (size_t) n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { cudaGetLastError(); return; }
    const int32_t tl = (int32_t) std::strlen(tag), nn = (int32_t) n;
    std::fwrite(&tl, 4, 1, f); std::fwrite(tag, 1, tl, f);
    std::fwrite(&layer, 4, 1, f); std::fwrite(&nn, 4, 1, f);
    std::fwrite(h, 4, nn, f);
    std::fflush(f);
}

static void v2_dump_bytes(const char* tag, int layer, const void* dev, int64_t nbytes) {
    static const char* path = std::getenv("STRATA_V2_DUMP");
    if (path == nullptr || dev == nullptr || (nbytes & 3) || nbytes <= 0) return;
    static FILE* f = nullptr;
    static unsigned char* h = nullptr;
    static int64_t cap = 0;
    if (f == nullptr) { f = std::fopen(path, "ab"); if (f == nullptr) return; }
    if (nbytes > cap) {
        if (h != nullptr) cudaFreeHost(h);
        h = nullptr; cap = 0;
        if (cudaMallocHost((void**) &h, (size_t) nbytes) != cudaSuccess) { cudaGetLastError(); return; }
        cap = nbytes;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { cudaGetLastError(); return; }
    if (cudaMemcpy(h, dev, (size_t) nbytes, cudaMemcpyDeviceToHost) != cudaSuccess) { cudaGetLastError(); return; }
    const int32_t tl = (int32_t) std::strlen(tag), nn = (int32_t) (nbytes >> 2);
    std::fwrite(&tl, 4, 1, f); std::fwrite(tag, 1, tl, f);
    std::fwrite(&layer, 4, 1, f); std::fwrite(&nn, 4, 1, f);
    std::fwrite(h, 1, (size_t) nbytes, f);
    std::fflush(f);
}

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
        cudaMalloc((void**) &xq_, (size_t) MT_ * (N / 32) * 36) != cudaSuccess ||
        cudaMalloc((void**) &xil_, (size_t) MT_ * (N / 32) * 36) != cudaSuccess ||
        cudaMalloc((void**) &one_dev_, 4) != cudaSuccess) {
        if (err.empty()) err = "CompositionHook: a window buffer failed";
        return false;
    }
    const int32_t one = 1;
    cudaMemcpy(one_dev_, &one, 4, cudaMemcpyHostToDevice);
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
                   (void*) xq_, (void*) xil_, (void*) one_dev_ };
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
                   (void*) h_ymiss_ };
    for (void* p : hs) if (p) cudaFreeHost(p);
    h_tok_ = h_step_ = h_pos_ = h_ids_ = nullptr;
    h_x_ = h_w_ = h_ymiss_ = nullptr;
    if (ev_pub_) { cudaEventDestroy(ev_pub_); ev_pub_ = nullptr; }
    if (ev_sh_fork_) { cudaEventDestroy(ev_sh_fork_); ev_sh_fork_ = nullptr; }
    if (ev_sh_join_) { cudaEventDestroy(ev_sh_join_); ev_sh_join_ = nullptr; }
    if (sh_stream_) { cudaStreamDestroy(sh_stream_); sh_stream_ = nullptr; }
    MT_ = 0;
}

void CompositionHook::close() {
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
    rows_ = rows;
    row_ctx_.clear();
    const sc::ModelGeometry& g = model_->geometry();
    // Diagnostic ablations: zero a state stream at every window start (pos > 0) to measure that
    // stream's contribution to the residual decode-step divergence. Never set for a gate run.
    static const bool zero_gdn = env_on("STRATA_V2_ZERO_GDN", false);
    static const bool zero_ple = env_on("STRATA_V2_ZERO_PLE", false);
    static const bool zero_conv = env_on("STRATA_V2_ZERO_CONV", false);
    if ((zero_gdn || zero_ple || zero_conv) && !rows.empty() && rows[0].pos > 0) {
        const StreamStateBytes sb = StreamStateBytes::for_model(g, cfg_.gdn_bf16);
        for (auto& kv : streams_) {
            StreamCtx& c = kv.second;
            if (zero_gdn) {
                cudaMemsetAsync(c.handle.gdn_state, 0, (size_t) sb.state_bytes, s);
                cudaMemsetAsync(c.handle.gdn_conv, 0, (size_t) sb.conv_bytes, s);
                if (cfg_.gdn_bf16 && c.gdn_state_f32)
                    cudaMemsetAsync(c.gdn_state_f32, 0,
                                    (size_t) sb.state_floats_per_layer * (size_t) n_gdn_ * 4, s);
            }
            if (zero_conv) cudaMemsetAsync(c.handle.gdn_conv, 0, (size_t) sb.conv_bytes, s);
            if (zero_ple) cudaMemsetAsync(c.handle.ple_hist, 0, (size_t) sb.ple_bytes, s);
        }
    }
    if (!rows.empty() && rows[0].pos == 1)
        for (auto& kv : streams_)
            v2_dump_row("plehist", -3, (const float*) kv.second.handle.ple_hist,
                        (int64_t) sk::NG_HIST * sk::NG_HC_DIM);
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
            v2_dump_host("pleconst", -9, (const float*) (const void*) &ple_consts_, (int) (sizeof(ple_consts_) / 4));
            sk::ngram_rows(&tok32, prev32, 1, ple_consts_, rows16);
            v2_dump_host("plerow", -1, (const float*) (const void*) rows16, sk::PLE_N_HEADS);
            {
                int32_t aux[4] = { (int32_t) c.ple_prev[0], (int32_t) c.ple_prev[1],
                                   (int32_t) r.token, (int32_t) r.stream_id };
                v2_dump_host("pleprv", -1, (const float*) (const void*) aux, 4);
            }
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
    v2_dump_row("emb", -1, emb_, g.n_embd);
    v2_dump_row("R0", -1, R_, g.hc * g.n_embd);
    v2_dump_row("ple", -1, ple_win_, g.n_embd);
    return true;
}

bool CompositionHook::gather_indexer(StreamCtx& c, int64_t qsa_i, int64_t pos, cudaStream_t s) {
    const int64_t n_bid = pos / sh_.idx_block;          // sealed blocks behind this token
    if (n_bid <= 0) return true;
    const int64_t rows_per_page = sh_.page_size / sh_.idx_block;
    const int32_t* pt = c.slot_tab[(size_t) qsa_i];     // slot-granular (one entry per 64-cell pool page)
    const uint16_t* arena = (const uint16_t*) kv_->arena_base((int) qsa_i, kCompIdx);
    uint16_t* dense = (uint16_t*) c.qsa[(size_t) qsa_i].idx_pooled;
    return v2k::idx_gather_f16(arena, pt, dense, (int) n_bid, (int) sh_.idx_dim, (int) rows_per_page, s);
}

bool CompositionHook::scatter_indexer(StreamCtx& c, int64_t qsa_i, int64_t pos, cudaStream_t s) {
    if ((pos + 1) % sh_.idx_block != 0) return true;    // no block sealed on this token
    const int64_t b = (pos + 1) / sh_.idx_block - 1;    // the row indexer_key_append just wrote
    const int64_t rows_per_page = sh_.page_size / sh_.idx_block;
    const uint16_t* dense = (const uint16_t*) c.qsa[(size_t) qsa_i].idx_pooled;
    uint16_t* arena = (uint16_t*) kv_->arena_base((int) qsa_i, kCompIdx);
    const int32_t* pt = c.slot_tab[(size_t) qsa_i];
    return v2k::idx_scatter_f16(dense, arena, pt, (int) b, (int) sh_.idx_dim, (int) rows_per_page, s);
}

bool CompositionHook::gdn_state_in(StreamCtx& c, int64_t gdn_i, cudaStream_t s) {
    if (!cfg_.gdn_bf16) return true;
    const StreamStateBytes sb = StreamStateBytes::for_model(model_->geometry(), true);
    if (gdn_i == 20)
        std::fprintf(stderr, "diag gdn_in gdn_i=%lld: bf16=%p off=%llu state_f/l=%llu n_gdn=%lld state_bytes=%llu conv=%p conv_bytes=%llu f32=%p\n",
                     (long long) gdn_i, (const void*) c.gdn_state_bf16,
                     (unsigned long long) (gdn_i * sb.state_floats_per_layer * 2),
                     (unsigned long long) sb.state_floats_per_layer, (long long) n_gdn_,
                     (unsigned long long) sb.state_bytes, (void*) c.handle.gdn_conv,
                     (unsigned long long) sb.conv_bytes, (void*) c.gdn_state_f32), std::fflush(stderr);
    if (gdn_i == 20 && cfg_.gdn_bf16) {   // same span through the driver's own copy engine
        cudaError_t me = cudaMemcpy(c.gdn_state_f32 + (size_t) gdn_i * sb.state_floats_per_layer,
                                    c.gdn_state_bf16 + (size_t) gdn_i * sb.state_floats_per_layer,
                                    (size_t) sb.state_floats_per_layer * 2, cudaMemcpyDeviceToDevice);
        std::fprintf(stderr, "diag memcpy gdn_i=20: %s\n", cudaGetErrorString(me)), std::fflush(stderr);
        if (me != cudaSuccess) cudaGetLastError();
    }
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
    (void) table;
    if (failed_) return;
    if (cudaError_t le = cudaGetLastError(); le != cudaSuccess)   // sticky-error probe
        std::fprintf(stderr, "diag sticky pre-execute L%d: %s\n", layer, cudaGetErrorString(le)), std::fflush(stderr);
    if (layer == 28 && cudaDeviceSynchronize() != cudaSuccess) {   // fault carried in from layer 27's tail?
        cudaError_t le = cudaGetLastError();
        std::fprintf(stderr, "diag gdn fault carried into L28 entry: %s\n", cudaGetErrorString(le)), std::fflush(stderr);
        failed_ = true; err_ = "gdn fault"; return;
    }
    const int n = (int) rows_.size();
    if (n <= 0 || n > MT_) { failed_ = true; err_ = "execute: the window is empty or wider than the buffers"; return; }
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
            failed_ = true; err_ = "gdn_state_in failed"; return;
        } else if (layer == 28 && cudaDeviceSynchronize() != cudaSuccess) {   // localize: the conversion itself
            cudaGetLastError();
            std::fprintf(stderr, "diag gdn fault L28 in the state-in conversion\n"), std::fflush(stderr);
            failed_ = true; err_ = "gdn fault"; return;
        } else if (layer == 28 && cfg_.gdn_bf16) {
            std::fprintf(stderr, "diag gdn L28 state-in clean\n"), std::fflush(stderr);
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
    if (layer == 0) {   // one-time diag: the mixer weights as the dense table hands them over (metadata only -
        // a shape-only pack row's data pointer can be unmapped, and dereferencing it is exactly what to catch)
        for (int half = 0; half < 2; ++half) {
            const sc::WeightRef* w4[4] = { wn[half], wd[half], wu[half], wi[half] };
            const char* nm[4] = { "norm", "down", "up", "inject" };
            for (int j = 0; j < 4; ++j)
                std::fprintf(stderr, "diag hc w L0 half%d %s: kind=%d bytes=%lld data=%p native=%p ntype=%d\n", half,
                             nm[j], (int) w4[j]->kind, (long long) w4[j]->bytes, (const void*) w4[j]->data,
                             (const void*) w4[j]->native_data, (int) w4[j]->native_type);
            std::fflush(stderr);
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
            if (t == 0) v2_dump_row("Rpre", 1, R_, HC * N);
            if (batched) {
                pw.pre_key = ple_key_win_ + (size_t) t * sk::NG_HC_DIM;
                pw.pre_value = ple_val_win_ + (size_t) t * N;
            }
            if (!multi_write)
                sk::gr_write(R_ + (size_t) t * HC * N, bo_ + (size_t) t * N, inj2_ + (size_t) t * HC,
                             sk::GrShapes{N, HC, g.hc_lr}, R_ + (size_t) t * HC * N, (void*) s);
            if (t == 0) v2_dump_row("inj2", 1, inj2_ + (size_t) t * HC, HC);
            if (t == 0) v2_dump_row("Rmid", 1, R_, HC * N);
            sk::PleOut po{};
            po.normalized = (float*) ((uint8_t*) ple_scratch_win_ + sk::ple_block_scratch_bytes());
            po.result = R_ + (size_t) t * HC * N;
            po.conv = ple_key_win_;   // DIAGNOSTIC: capture the conv row (ple_key_win_ is unused at n == 1)
            float* hist = c.ple.hist;
            static bool ple_diag_done = false;
            if (!ple_diag_done) { ple_diag_done = true;   // one-shot: ple_block returns silently on any null input
                std::fprintf(stderr, "diag ple L1 t%d: emb=%p hidden=%p hist=%p result=%p scratch=%p key=%p val=%p conv=%p\n",
                             t, (const void*) (ple_win_ + (size_t) t * N), (const void*) po.result, (const void*) hist,
                             (const void*) po.result, (const void*) ple_scratch_win_, (const void*) pw.key_bf16,
                             (const void*) pw.value_bf16, (const void*) pw.conv1d_f16), std::fflush(stderr); }
            if (ple_batch_kv)
                sk::ple_block_projected(xn_ + (size_t) t * HC * N, z_ + (size_t) t * N, po.result, hist, pw, po,
                                        ple_scratch_win_, (void*) s);
            else
                sk::ple_block(ple_win_ + (size_t) t * N, po.result, hist, pw, po, ple_scratch_win_, (void*) s);
            sk::ple_history_advance(hist, po.normalized, (void*) s);
            if (t == 0) {
                v2_dump_row("Rple", 1, R_, HC * N);
                v2_dump_row("plenorm", 1, po.normalized, sk::NG_HC_DIM);
                if (po.conv) v2_dump_row("pleconv", 1, po.conv, sk::NG_HC_DIM);
            }
        }
        (void) perr_ok;
    }
    // verify.cpp:1590: the PLE block's gr_write already applied layer 0's FFN half into R, so layer 1's first
    // read must not fold it a second time (pending = l > 0 && !cvec().covers(l-1), and the flush covers it).
    const bool pending = layer > 0 && !(layer == 1 && ple_table_.is_open());
    const bool q8_attn = gr_read_group(0, pending, inj2_, inj_);   // always false here (qcnt_ off)
    v2_dump_row("mix0", layer, mixed_, N);
    if (layer == 28 && cudaDeviceSynchronize() != cudaSuccess) {   // localize: fault before quant_in?
        cudaGetLastError();
        std::fprintf(stderr, "diag gdn fault L28 before quant_in\n"), std::fflush(stderr);
        failed_ = true; err_ = "gdn fault"; return;
    }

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
        if (layer == 28) {
            std::fprintf(stderr, "diag gdnw L28: qkv kind=%d bytes=%llu data=%p native=%p type=%d | gate native=%p type=%d | out native=%p type=%d\n",
                         (int) wqkv->kind, (unsigned long long) wqkv->bytes, (const void*) wqkv->data,
                         (const void*) wqkv->native_data, wqkv->native_type,
                         (const void*) wg->native_data, wg->native_type,
                         (const void*) wout->native_data, wout->native_type);
            FILE* m = fopen("/proc/self/maps", "r");   // which mapping holds the L28 native pointer?
            char ln[512];
            while (m && fgets(ln, sizeof ln, m))
                if (strstr(ln, "gguf") || strstr(ln, "77a73")) fputs(ln, stderr);
            if (m) fclose(m);
            std::fflush(stderr);
        }
        float* qkv = qkv_L_ + (size_t) gdn_i * MT_ * C;
        float* hb = h_L_ + (size_t) gdn_i * MT_ * C;
        float* gate = gate_L_ + (size_t) gdn_i * MT_ * HV;
        float* beta = beta_L_ + (size_t) gdn_i * MT_ * HV;
        const StreamStateBytes sb = StreamStateBytes::for_model(g, cfg_.gdn_bf16);
        #define V2_GDN_SYNC(tag) do { if (cfg_.gdn_bf16 && cudaDeviceSynchronize() != cudaSuccess) { \
            cudaGetLastError(); std::fprintf(stderr, "diag gdn fault L%d after %s\n", layer, tag), std::fflush(stderr); \
            failed_ = true; err_ = "gdn fault"; return; } } while (0)
        if (!q8_attn) quant_in(mixed_, (int) N);
        V2_GDN_SYNC("mm-wqkv");
        mm(wqkv, qkv, (int) N, (int) C);
        V2_GDN_SYNC("conv-loop");
        // The conv: contiguous rows may be proposals for the same slot (the Verifier's batch_rec_ loop); in v2
        // every row is its own slot, so each row advances its own conv history and commits it.
        for (int t = 0; t < n; ++t) {
            StreamCtx& c = streams_.at(rows_[t].stream_id);
            const float* cx = (float*) c.handle.gdn_conv + (size_t) gdn_i * sb.conv_floats_per_layer;
            if (gdn_i == 0 && t == 0 && !rows_.empty() && rows_[0].pos <= 2) {   // DIAGNOSTIC: conv commit check
                v2_dump_row("cx0", layer, cx, 8);
                v2_dump_row("cx1", layer, cx + sb.conv_floats_per_layer / 3, 8);
                v2_dump_row("cx2", layer, cx + 2 * (sb.conv_floats_per_layer / 3), 8);
                v2_dump_row("qkv0", layer, qkv + (size_t) t * C, 8);
            }
            sk::gdn_conv_l2_multi(cx, qkv + (size_t) t * C, (const float*) wc->data, hb + (size_t) t * C, (int) C,
                                  (int) (2 * HK), EPS, 1, (void*) s, 0, true);
        }
        V2_GDN_SYNC("conv-committed");
        sk::gdn_ab_multi(mixed_, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                         (const float*) wsa->data, gate, beta, (int) N, (int) HV, n, (void*) s);
        V2_GDN_SYNC("ab-multi");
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
        V2_GDN_SYNC("recurrence");
        mm(wout, bo_, (int) ZV, (int) N);
        v2_dump_row("attn", layer, bo_, N);
        for (size_t r = 0; r < rows_.size(); ++r) {
            StreamCtx& c = streams_.at(rows_[r].stream_id);
            if (!gdn_state_out(c, gdn_i, s)) { failed_ = true; err_ = "gdn_state_out failed"; return; }
        }
        V2_GDN_SYNC("state-out");
        #undef V2_GDN_SYNC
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
        if (qsa_i == 0 && !rows_.empty() && rows_[0].pos <= 2) {   // DIAGNOSTIC: KV arena carryover across windows
            auto& sx0 = streams_.at(rows_[0].stream_id).qsa[0];
            v2_dump_row("kva", layer, (const float*) sx0.k_q, 1024);
            v2_dump_row("vva", layer, (const float*) sx0.v_q, 1024);
            v2_dump_row("dead", layer, (const float*) sx0.idx_dead, 64);
            v2_dump_row("tail", layer, (const float*) sx0.idx_tail, 256);
            v2_dump_row("ksa", layer, (const float*) sx0.k_scale, 64);   // FP16 cells: decode as half on the host
            v2_dump_row("vsa", layer, (const float*) sx0.v_scale, 64);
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
            if (qsa_i == 0 && !rows_.empty() && rows_[0].pos <= 2) {   // DIAGNOSTIC: block scores + selection
                v2_dump_row("scor", layer, scores_ + (size_t) t * max_blocks_, 8);
                v2_dump_row("sel", layer, (const float*) (sel_ + (size_t) t * cap_), 8);
            }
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
        v2_dump_row("attn", layer, bo_, N);
    }

    // ---- the FFN-side read, then the router (verify.cpp:2178-2232).  STRATA_LFUSE default off: the shared
    // expert's gate row does NOT ride in the router launch (sg_ready stays false, the flag word is 0).
    const bool q8_ffn = gr_read_group(1, true, inj_, inj2_);
    v2_dump_row("mix1", layer, mixed_, N);
    (void) q8_ffn;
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
    if (layer == 28 && cudaDeviceSynchronize() != cudaSuccess) {
        cudaGetLastError();
        std::fprintf(stderr, "diag moe fault L28 after router\n"), std::fflush(stderr);
        failed_ = true; err_ = "moe fault"; return;
    }

    // ---- the publish: x/ids/weights to pinned staging, the event marking the crossing.  No GPU wait node
    // anywhere: the host waits on the event in fetch(), the pool runs on the CPU, the GPU goes to the shared
    // expert below.  (The shipped doorbell's pinned publish is the same three spans; the rings/plan machinery
    // behind it feeds the GPU grouped launch, which the parity path does not run.)
    if (cudaMemcpyAsync(h_x_, mixed_, (size_t) n * N * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaMemcpyAsync(h_ids_, ids_dev_, (size_t) n * K * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaMemcpyAsync(h_w_, w_dev_, (size_t) n * K * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaEventRecord(ev_pub_, s) != cudaSuccess) {
        failed_ = true; err_ = "execute: the publish staging failed"; return;
    }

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
    try {
        // shared_expert_native_bf16 is pinned on (the --native toggle set), so the f32->bf16 bulk conversion is
        // skipped exactly as the shipped code skips it; the flag word is 0 (no lfuse, no sg gate).
        sk::shared_expert_multi(n, mixed_, nullptr, nsw, (const uint16_t*) wgi->data, sh_gate_, sh_up_, sh_g_,
                                shared_, N, NFF, (void*) sh_stream_, nullptr, 0);
        if (layer == 9) v2_dump_bytes("q81A", layer, xq_, 4096);
    } catch (const std::exception& e) {
        failed_ = true; err_ = "execute shared expert layer " + std::to_string(layer) + ": " + e.what(); return;
    }
    if (cudaEventRecord(ev_sh_join_, sh_stream_) != cudaSuccess) {
        failed_ = true; err_ = "execute: the shared-expert join could not be recorded"; return;
    }
    if (layer == 28 && cudaDeviceSynchronize() != cudaSuccess) {
        cudaGetLastError();
        std::fprintf(stderr, "diag moe fault L28 after publish+shared-fork\n"), std::fflush(stderr);
        failed_ = true; err_ = "moe fault"; return;
    }
}

// ------------------------------------------------------------------ fetch: the pool and the combine (post)
// The Verifier's `post(l, grp)` expert path (verify.cpp:2350-2510) for the parity arms: the plan comes from the
// host pool (the doorbell/rings arm), the parts cross at fixed pinned addresses, and the combine is the pinned
// native multi arm.  The GPU grouped launch and the hit path are the residency optimization the parity runs
// route around (bit-identical by `--expert-cache-cpu-order`, R4.2h).
void CompositionHook::fetch(int layer, const StreamDeviceTable& table, cudaStream_t s) {
    (void) table;
    if (failed_) return;
    if (cudaError_t le = cudaGetLastError(); le != cudaSuccess)   // sticky-error probe
        std::fprintf(stderr, "diag sticky pre-fetch L%d: %s\n", layer, cudaGetErrorString(le)), std::fflush(stderr);
    const int n = (int) rows_.size();
    if (n <= 0 || n > MT_) return;   // execute already latched the failure
    const sc::ModelGeometry& g = model_->geometry();
    const int64_t N = g.n_embd, K = topk_;
    const bool qsa = sc::is_qsa_layer(g, layer);
    int64_t qsa_i = -1;
    if (qsa) { int64_t qi = 0; for (int64_t l = 0; l < layer; ++l) if (sc::is_qsa_layer(g, l)) ++qi; qsa_i = qi; }

    // The publish event: a CPU wait, never a GPU one.
    if (cudaEventSynchronize(ev_pub_) != cudaSuccess) {
        failed_ = true; err_ = "fetch layer " + std::to_string(layer) + ": the publish event failed"; return;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);

    const auto tp0 = std::chrono::steady_clock::now();
    // The verify-window pool path (expert_source.cpp:4933) - the arm the shipped engine runs for a native pack.
    // The single-token `expert_pool_dispatch` REFUSES native packs (plan v0.3 P6); calling it left every layer's
    // expert parts silently stale (disp_.failed latches and the old code never checked it) - the parity bug.
    // With plan/host_res/peer/fs all null, every entry is a CPU miss: the `--expert-cache-cpu-order` arm.
    disp_.layers = layer;
    sc::expert_pool_dispatch_multi(disp_, h_x_, h_ids_, n, (int) K, h_ymiss_);
    st_.ms_pool += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    st_.pool_calls += n;
    st_.routed_entries += (int64_t) n * K;
    if (layer == 0 && disp_.fail != nullptr)
        std::fprintf(stderr, "diag pool fail L0: %s (fail_layer=%lld)\n", disp_.fail,
                     (long long) disp_.fail_layer), std::fflush(stderr);
    std::atomic_thread_fence(std::memory_order_seq_cst);

    // The parts ride to the device at fixed addresses (the mapped-copy law), then the combine runs on the side
    // stream and joins the shared expert by event; the executor's own event rejoins this stream to the window.
    float* y_dev = nullptr;
    if (cudaHostGetDevicePointer((void**) &y_dev, h_ymiss_, 0) != cudaSuccess || !y_dev) {
        failed_ = true; err_ = "fetch: the parts staging is not pinned"; return;
    }
    sk::copy_from_mapped(parts_dev_, y_dev, (int64_t) n * K * N, (void*) s);
    if (layer == 28 && cudaDeviceSynchronize() != cudaSuccess) {
        cudaGetLastError();
        std::fprintf(stderr, "diag fetch fault L28 after copy_from_mapped\n"), std::fflush(stderr);
        failed_ = true; err_ = "fetch fault"; return;
    }
    if (cudaStreamWaitEvent(s, ev_sh_join_, 0) != cudaSuccess) {
        failed_ = true; err_ = "fetch: the shared expert could not join"; return;
    }
    static const bool dec_batch_c = env_on("STRATA_DEC_BATCH", true);
    if (dec_batch_c && n > 1 && sk::native_moe_combine_enabled())
        sk::native_moe_combine_multi(parts_dev_, w_dev_, shared_, bo_, N, K, n, (void*) s);
    else
        for (int t = 0; t < n; ++t)
            sk::native_moe_combine(parts_dev_ + (size_t) t * K * N, w_dev_ + t * K, shared_ + (size_t) t * N,
                                   bo_ + (size_t) t * N, N, K, (void*) s);
    if (layer == 28 && cudaDeviceSynchronize() != cudaSuccess) {
        cudaGetLastError();
        std::fprintf(stderr, "diag fetch fault L28 after combine\n"), std::fflush(stderr);
        failed_ = true; err_ = "fetch fault"; return;
    }
    if (layer == 9) { v2_dump_row("parts", layer, parts_dev_, K * N); v2_dump_row("shrd", layer, shared_, N); }
    v2_dump_row("moeW2", layer, w_dev_, n * K); v2_dump_row("shrd2", layer, shared_, n * N);
    v2_dump_row("moeW", layer, w_dev_, K);
    v2_dump_row("ffn", layer, bo_, N);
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
        v2_dump_row("Rf", layer, R_, g.hc * N);
    }
    if (qsa) {
        for (size_t r = 0; r < rows_.size(); ++r) {
            StreamCtx& c = streams_.at(rows_[r].stream_id);
            if (!scatter_indexer(c, qsa_i, rows_[r].pos, s)) { failed_ = true; err_ = "scatter_indexer failed"; return; }
        }
    }
}

// ------------------------------------------------------------------ the head (verify.cpp:2530-2645)
bool CompositionHook::finish_window(const std::vector<WindowRow>& rows, cudaStream_t s, std::string& err) {
    if (failed_) { err = err_; return false; }
    const int T = (int) rows.size();
    if (T <= 0 || T > MT_) { err = "finish_window: the window is empty or wider than the buffers"; return false; }
    const sc::ModelGeometry& g = model_->geometry();
    const int64_t N = g.n_embd, HC = g.hc;
    constexpr float EPS = 1e-6f;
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
        if (h0 == 0) v2_dump_row("hmix", -2, head_mixed_, N);
        if (!q8_head) sk::native_quantize_q8_1(head_mixed_ + (size_t) h0 * N, xq_, (int) N, HT, (void*) s);
        if (mmvq_il && sk::native_mmvq_il_supported(model_->head().type(), HT, (int) g.n_vocab)) {
            if (HT >= 2) sk::native_q8_1_interleave(xq_, xil_, (int) N, HT, (void*) s);
            sk::native_mmvq_il(model_->head().type(), model_->head().weights(), xq_, xil_,
                               head_logits_ + (size_t) h0 * g.n_vocab, (int) N, (int) g.n_vocab, HT, (void*) s);
        } else {
            sk::native_mmvq(model_->head().type(), model_->head().weights(), xq_,
                            head_logits_ + (size_t) h0 * g.n_vocab, (int) N, (int) g.n_vocab, HT, (void*) s);
        }
        if (h0 == 0) v2_dump_row("logits", -2, head_logits_, g.n_vocab);
    }
    for (int t = 0; t < T; ++t) {
        StreamCtx& c = streams_.at(rows[t].stream_id);
        if (cudaMemcpyAsync(c.logits, head_logits_ + (size_t) t * g.n_vocab, (size_t) g.n_vocab * 4,
                            cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
            err = "finish_window: the logits copy-out failed"; return false;
        }
    }
    return true;
}

const float* CompositionHook::logits_dev(int64_t stream_id) const {
    auto it = streams_.find(stream_id);
    return it == streams_.end() ? nullptr : it->second.logits;
}

}  // namespace hydragen
