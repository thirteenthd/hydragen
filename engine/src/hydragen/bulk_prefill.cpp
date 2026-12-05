// hydragen v2 (v007 §4 item 4) - the fused prompt-kernel pass, §323 M1b.
//
// The verify window reads the prompt one cell per row, so its prompt rate is the window law's asymptote:
// window_ms(T) = 19.9 + 13.60*T, so T/(0.0199 + 0.01360*T) tops out at 73.5 tok/s at ANY row width, and T=16
// (kWindowMaxT) already sits at 92% of it (§322 item 1, probe130).  The frozen arm reads the same prime at
// 2,269 tok/s because it reads the prompt with fused prompt-kernel passes over thousands of rows.  This file is
// the v2 core's side of that: the orchestration - the layer-major loop, the causal span, the GDN multi-token
// recurrence, the expert grouping, the state carry at chunk boundaries - written against the same
// strata_kernels entries the frozen arm calls.  engine/src/prefill/ is the read-only reference for the call
// sequence (prefill.cpp:4600-5300 the QSA stages, 6700-6900 the expert stages); it is NOT linked here, exactly
// like core/verify.cpp.
//
// What this pass is NOT: a second engine, a second pool, or a second arithmetic.  Every write goes through the
// pools the window writes - PagedKvPool pages addressed by the same device page table, the StreamStatePool's GDN
// state and PLE history, the co-paged indexer rows - so a chunk and a window are interchangeable at any cell
// boundary, and the caller keeps owning pages, seals and admission.  The kernels are the shipped ones, and where
// a shipped kernel has a batched form the pass uses it: `kv_append_q8_steps` (kv_q8.hpp: the same stores, the
// tokens' cells are distinct), `native_qsa_indexer_append_batch` ("leaves the buffers exactly as n calls of the
// single append in order would"), `gdn_conv_l2_multi`/`gdn_step_norm_multi` at n_tok up to kVerifyLongT, the
// batched projections, and the grouped GPU experts the M1-G3 hit path already runs.  The one place the pass
// changes arithmetic is the tensor-core prompt attention (qsa_prompt_attn.hpp: "NOT bitwise equal to
// qsa_decode_attn_batch") - the frozen arm's own prime path, which is the yardstick §317's arm law measures
// against.  HYDRAGEN_V2_PF_ATTN_OLD=1 puts the window's attention kernel back for a parity run.
//
// The expert tier is the pass's bandwidth question, and it sets the chunk size.  A prompt chunk routes
// rows x topk entries over the 512 experts of every layer, so each layer reads its touched experts ONCE for the
// whole chunk: the PCIe cost per token falls in proportion to the chunk, which is why the frozen arm's law is a
// 7,168-row chunk on a 512-slot ring.  Here the chunk is bounded by VRAM instead: the residual stream is HC x
// n_embd per row and the parts buffer is K x n_embd per row, so the pass sizes its buffers, takes what the pools
// left, and halves the chunk until it fits.  Resident groups read their tier slot's address; the rest are pulled
// into a small ring (two halves, so the next wave's copies run beside the current wave's compute).

#include "hydragen/composition.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "strata/core/layout.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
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
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/core/expert_source.hpp"

#include "hydragen/v2_kernels.hpp"
#include "hydragen/pf_ffn.hpp"

namespace hydragen {

namespace sk = strata::kernels;
namespace sc = strata::core;

namespace {
constexpr float EPS = 1e-6f;   // composition.cpp:752 (verify.cpp:111)
// The GDN conv/ab/step kernels take at most kVerifyMaxT rows per launch (verify_kernels.cu:1134/1222/1269), so
// the recurrence runs in window-sized row blocks; qkv/h stay narrow and the chunk's rows ride through them one
// block at a time while the expert path below works at full chunk width.
constexpr int64_t kPfGdnBlock = sk::kVerifyMaxT;
inline bool pf_env_on(const char* n, bool d) {
    const char* v = std::getenv(n);
    return v ? (v[0] != '0') : d;
}
}  // namespace

// ------------------------------------------------------------------ open / allocation ------------------------------------------------------

bool CompositionHook::bulk_open(int64_t max_rows, std::string& err) {
    if (!open_) { err = "bulk_open: the hook is not open"; return false; }
    pf_dbg_ = pf_env_on("HYDRAGEN_V2_PF_DEBUG", false);
    pf_i8_ = pf_env_on("HYDRAGEN_V2_PF_I8", false);
    pf_wmma_ = pf_env_on("HYDRAGEN_V2_PF_WMMA", true);
    pf_wmma_hits_ = pf_wmma_misses_ = 0;
    pf_f16ffn_ = pf_env_on("HYDRAGEN_V2_PF_F16FFN", true);
    pf_f16_hits_ = pf_f16_misses_ = 0;
    if (const char* v = std::getenv("HYDRAGEN_V2_PF_WMMA_MIN")) pf_wmma_min_ = std::atoll(v);
    bool env_wave_entries = false;
    if (const char* v = std::getenv("HYDRAGEN_V2_PF_WAVE")) { const long long q = std::atoll(v); if (q > 0) pf_wave_ = q; }
    if (const char* v = std::getenv("HYDRAGEN_V2_PF_WAVE_ENTRIES")) {
        const long long q = std::atoll(v);
        if (q > 0) { pf_wave_entries_ = q; env_wave_entries = true; }
    }
    if (const char* v = std::getenv("HYDRAGEN_V2_PF_RING")) { const long long q = std::atoll(v); if (q > 0) pf_ring_slots_ = q; }
    if (pf_ring_slots_ < 2) pf_ring_slots_ = 2;
    if (pf_wave_ > pf_ring_slots_ / 2) pf_wave_ = pf_ring_slots_ / 2;
    if (max_rows <= 0) {
        const char* v = std::getenv("HYDRAGEN_V2_PF_ROWS");
        max_rows = v ? std::atoll(v) : 7168;
    }
    if (pf_) {
        if (pf_rows_ >= max_rows) return true;
        bulk_free_buffers();
    }
    // The grouped expert kernel is the pass's FFN and its format law is per layer: a pass that would run a layer
    // the kernel cannot serve is refused here rather than mid-chunk.
    const sk::cpu::ExpertLayout& lay = sk::cpu::expert_layout();
    if ((int64_t) lay.fmt.size() != model_->geometry().n_layers) {
        err = "bulk_open: the expert layout is for another model"; return false;
    }
    for (int64_t l = 0; l < model_->geometry().n_layers; ++l)
        if (!sk::native_expert_supported(lay.fmt[(size_t) l].gu_type, lay.fmt[(size_t) l].d_type,
                                         (int) model_->geometry().n_embd, (int) model_->geometry().n_ff)) {
            err = "bulk_open: layer " + std::to_string(l) + "'s expert formats have no grouped kernel";
            return false;
        }
    pf_slot_bytes_ = (lay.max_blob + 255) & ~(size_t) 255;

    // §325 ruling (tier release during bulk prime): release the ~6.4 GB VRAM expert tier's physical segments so
    // 4-7K-row chunks stream experts from RAM without competing against the decode tier.  The VMM virtual range
    // stays reserved, and `bulk_close` (or `begin_window` at the prompt->decode transition) restores and refills
    // it via the 07f76352 residency-break mechanism.  Small chunks that already fit beside the tier keep it warm.
    size_t f_before = 0, t_total = 0;
    cudaMemGetInfo(&f_before, &t_total);
    const int64_t est_need = max_rows * 450000ll + pf_ring_slots_ * pf_slot_bytes_ + (450ll << 20);
    if (!tier_released_ && pf_env_on("HYDRAGEN_V2_PF_TIER_RELEASE", true) && cfg_.use_hits &&
        model_->experts().valid() && model_->experts().segmented() &&
        model_->experts().mapped_bytes() > 0 &&
        (max_rows >= 2048 || (int64_t) f_before < est_need + (512ll << 20))) {
        const auto t_rel = std::chrono::steady_clock::now();
        tier_target_bytes_ = model_->experts().mapped_bytes();
        if (!model_->experts().shrink(0, err)) return false;
        model_->experts().clear_residency();
        std::fill(res_.begin(), res_.end(), sc::kNotResident);
        tier_released_ = true;
        size_t f_after = 0;
        cudaMemGetInfo(&f_after, &t_total);
        const double rel_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rel).count();
        std::fprintf(stderr, "bulk: released expert tier (%lld MiB -> 0 MiB) in %.1f ms; card free %zu -> %zu MiB\n",
                     (long long) (tier_target_bytes_ >> 20), rel_ms, f_before >> 20, f_after >> 20);
    }

    // Take what is actually free and shrink the chunk until the pass fits: a smaller chunk is slower, never wrong.
    int64_t tried = max_rows;
    for (;;) {
        pf_rows_ = tried;
        if (!env_wave_entries)
            pf_wave_entries_ = std::min<int64_t>(16384, std::max<int64_t>(2048, tried * 4));
        if (bulk_alloc(err)) break;
        bulk_free_buffers();
        if (tried < 256) {
            std::string rerr;
            (void) restore_expert_tier(nullptr, rerr);
            return false;
        }
        err.clear();
        tried /= 2;
        std::fprintf(stderr, "bulk: %lld rows did not fit; retrying at %lld\n", (long long) (tried * 2),
                     (long long) tried);
    }
    size_t f_open = 0;
    cudaMemGetInfo(&f_open, &t_total);
    std::fprintf(stderr,
                 "bulk: prompt pass open, %lld rows, ring %lld x %lld B (pinned_host %d), wave %lld x %lld, "
                 "sel batch %lld, free %zu MiB of %zu MiB, tier_released %d\n",
                 (long long) pf_rows_, (long long) pf_ring_slots_, (long long) pf_slot_bytes_,
                 pf_->h_ring ? 1 : 0, (long long) pf_wave_, (long long) pf_wave_entries_,
                 (long long) pf_sel_batch_, f_open >> 20, t_total >> 20, tier_released_ ? 1 : 0);
    return true;
}

void CompositionHook::bulk_free_buffers() {
    if (!pf_) return;
    Pf& p = *pf_;
    if (p.copy_stream) cudaStreamSynchronize(p.copy_stream);
    auto f = [](void* x) { if (x) cudaFree(x); };
    f(p.R); f(p.xn); f(p.emb); f(p.mixed); f(p.bo); f(p.shared); f(p.ple); f(p.inj); f(p.inj2); f(p.rs); f(p.lo);
    f(p.tok); f(p.step); f(p.pos); f(p.qkv); f(p.h); f(p.gate); f(p.beta); f(p.z); f(p.y); f(p.idx_raw);
    f(p.qfull); f(p.qidx); f(p.qcur); f(p.attn); f(p.attn32); f(p.kcur); f(p.vcur); f(p.scores); f(p.sel);
    f(p.head_mixed); f(p.head_logits); f(p.head_key); f(p.head_val); f(p.xil);
    f(p.router_logits); f(p.ids); f(p.w);
    f(p.sh_gate); f(p.sh_up); f(p.sh_g); f(p.parts); f(p.xq); f(p.xr); f(p.xq_e); f(p.expert_scratch);
    f(p.plan_dev); f(p.ring); f(p.keep_dev); f(p.nkeep_dev); f(p.ple_scratch); f(p.x_i8); f(p.scratch_i8); f(p.xh); f(p.bounds_dev);
    f(p.xf); f(p.gu_out); f(p.hh); f(p.dm);
    auto g = [](void* x) { if (x) cudaFreeHost(x); };
    g(p.h_tok); g(p.h_step); g(p.h_pos); g(p.h_ids); g(p.h_w); g(p.h_ple); g(p.h_plan); g(p.h_ent_tok);
    g(p.h_ent_dst); g(p.h_grp_start); g(p.h_grp_ptr); g(p.h_nkeep); g(p.h_ring);
    for (int i = 1; i < pf_plan_depth_; ++i) g(p.h_plan_slot[i]);
    for (int i = 0; i < pf_plan_depth_; ++i)
        if (p.ev_plan[i]) cudaEventDestroy(p.ev_plan[i]);
    for (int i = 0; i < 2; ++i) {
        if (p.ev_copy[i]) cudaEventDestroy(p.ev_copy[i]);
        if (p.ev_calc[i]) cudaEventDestroy(p.ev_calc[i]);
    }
    if (p.ev_expert_a) cudaEventDestroy(p.ev_expert_a);
    if (p.te0) cudaEventDestroy(p.te0);
    if (p.te1) cudaEventDestroy(p.te1);
    if (p.ev_expert_b) cudaEventDestroy(p.ev_expert_b);
    if (p.copy_stream) cudaStreamDestroy(p.copy_stream);
    delete pf_;
    pf_ = nullptr;
    pf_rows_ = 0;
}

bool CompositionHook::restore_expert_tier(cudaStream_t s, std::string& err) {
    if (!tier_released_) return true;
    sc::ExpertCache& xc = model_->experts();
    if (!xc.valid() || !xc.segmented()) { tier_released_ = false; return true; }
    size_t f_before = 0, t_total = 0;
    cudaMemGetInfo(&f_before, &t_total);
    const auto t0 = std::chrono::steady_clock::now();
    // Restore the tier's physical segments up to its pre-release mapped size, preserving at least 512 MiB of
    // card headroom so the #2065 VRAM-pressure warning never fires during decode.
    int64_t want = tier_target_bytes_ > 0 ? tier_target_bytes_ : (xc.full_bytes() + xc.segment_bytes());
    const int64_t headroom = 512ll << 20;
    if ((int64_t) f_before > headroom && (int64_t) f_before - headroom < want)
        want = (int64_t) f_before - headroom;
    std::string gerr;
    if (!xc.grow(want, gerr) && xc.slots() <= 0) {
        err = "bulk_close: expert tier grow failed: " + gerr;
        return false;
    }
    const auto t1 = std::chrono::steady_clock::now();
    tier_released_ = false;

    // Refill the restored slots at the prompt->decode transition via the 07f76352 residency-break mechanism
    // (hottest prompt-routed experts first, profile fallback for any remaining empty slots so fill == 1.000).
    // When the residency service is off (standalone --hits without HYDRAGEN_V2_RESIDENCY), refill from profile.
    if (!res_.empty()) {
        std::fill(res_.begin(), res_.end(), sc::kNotResident);
        if (res_svc_.enabled()) {
            res_svc_.break_epoch(xc.slots());
            if (!res_svc_.epoch_window_end(xc, model_->expert_source(), res_, (void*) s, err,
                                           &model_->expert_ranking())) {
                return false;
            }
            st_.res_epochs = res_svc_.stats().epochs;
            st_.res_swaps = res_svc_.stats().swaps;
            st_.res_copy_bytes = res_svc_.stats().copy_bytes;
        } else {
            if (!model_->fill_expert_tier(err)) return false;
            const sc::ModelGeometry& g = model_->geometry();
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    res_[(size_t) l * (size_t) g.n_expert + (size_t) e] = xc.slot_of(l, e);
        }
    }
    const auto t2 = std::chrono::steady_clock::now();
    size_t f_after = 0;
    cudaMemGetInfo(&f_after, &t_total);
    std::fprintf(stderr,
                 "bulk: restored expert tier: %lld/%lld live slots (%lld MiB), %lld resident in %.1f ms "
                 "(grow %.1f + refill %.1f); card free %zu -> %zu MiB\n",
                 (long long) xc.slots(), (long long) xc.full_slots(), (long long) (xc.bytes() >> 20),
                 (long long) xc.resident(),
                 std::chrono::duration<double, std::milli>(t2 - t0).count(),
                 std::chrono::duration<double, std::milli>(t1 - t0).count(),
                 std::chrono::duration<double, std::milli>(t2 - t1).count(),
                 f_before >> 20, f_after >> 20);
    return true;
}

bool CompositionHook::bulk_close(cudaStream_t s, std::string& err) {
    bulk_free_buffers();
    return restore_expert_tier(s, err);
}

void CompositionHook::bulk_close() {
    std::string dummy;
    if (!bulk_close(nullptr, dummy))
        std::fprintf(stderr, "bulk: the expert tier restore FAILED: %s\n", dummy.c_str());
}

bool CompositionHook::bulk_alloc(std::string& err) {
    pf_ = new Pf{};
    Pf& p = *pf_;
    const sc::ModelGeometry& g = model_->geometry();
    const int64_t PF = pf_rows_, N = g.n_embd, HC = g.hc, K = topk_, C = g.ssm_conv_channels;
    const int64_t GB = std::min<int64_t>(kPfGdnBlock, PF);
    const int64_t ZV = g.ssm_value_dim, HV = g.ssm_v_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, NFF = g.n_ff;
    const int64_t POSW = NH + NKV + IQ;
    const int64_t capE = PF * K;
    p.plan_i32 = (int32_t) (4 + (capE + 1) + 2 * capE);
    p.ptr_off = (p.plan_i32 + 1) & ~1;
    const int64_t plan_words = p.ptr_off + 2 * capE;

    bool ok = true;
    auto dev = [&](void** dst, size_t bytes, const char* what) {
        if (cudaMalloc(dst, bytes) != cudaSuccess) { *dst = nullptr; err = std::string("bulk: ") + what + " failed"; ok = false; return false; }
        return true;
    };
    auto pin = [&](void** dst, size_t bytes, const char* what) {
        if (cudaMallocHost(dst, bytes) != cudaSuccess) { *dst = nullptr; err = std::string("bulk: pinned ") + what + " failed"; ok = false; return false; }
        return true;
    };
    // Chunk-wide: the residual stream, the per-layer mix, the FFN parts.  These set the chunk's VRAM price.
    dev((void**) &p.R, (size_t) PF * HC * N * 4, "R");
    dev((void**) &p.emb, (size_t) PF * N * 4, "emb");
    dev((void**) &p.mixed, (size_t) PF * N * 4, "mixed");
    dev((void**) &p.bo, (size_t) PF * N * 4, "bo");
    dev((void**) &p.shared, (size_t) PF * N * 4, "shared");
    dev((void**) &p.parts, (size_t) PF * K * N * 4, "parts");
    dev((void**) &p.ple, (size_t) PF * N * 4, "ple");
    dev((void**) &p.head_val, (size_t) PF * N * 4, "ple_val");
    dev((void**) &p.head_key, (size_t) PF * sk::NG_HC_DIM * 4, "ple_key");
    dev((void**) &p.inj, (size_t) PF * HC * 4, "inj");
    dev((void**) &p.inj2, (size_t) PF * HC * 4, "inj2");
    dev((void**) &p.rs, (size_t) PF * HC * 4, "rs");
    dev((void**) &p.lo, (size_t) PF * g.hc_lr * 4, "lo");
    dev((void**) &p.tok, (size_t) PF * 4, "tok");
    dev((void**) &p.step, (size_t) PF * sk::kStepCount * 4, "step");
    dev((void**) &p.pos, (size_t) PF * POSW * 4, "pos");
    dev((void**) &p.qfull, (size_t) PF * NH * 2 * HD * 4, "qfull");
    dev((void**) &p.qidx, (size_t) PF * IQ * ID * 4, "qidx");
    dev((void**) &p.qcur, (size_t) PF * NH * HD * 4, "qcur");
    dev((void**) &p.attn, (size_t) PF * NH * HD * 4, "attn");
    dev((void**) &p.attn32, (size_t) PF * NH * HD * 4, "attn32");
    dev((void**) &p.kcur, (size_t) PF * NKV * HD * 4, "kcur");
    dev((void**) &p.vcur, (size_t) PF * NKV * HD * 4, "vcur");
    dev((void**) &p.idx_raw, (size_t) PF * ID * 4, "idx_raw");
    dev((void**) &p.router_logits, (size_t) PF * NE * 4, "router_logits");
    dev((void**) &p.ids, (size_t) PF * K * 4, "ids");
    dev((void**) &p.w, (size_t) PF * K * 4, "w");
    dev((void**) &p.sh_gate, (size_t) PF * NFF * 4, "sh_gate");
    dev((void**) &p.sh_up, (size_t) PF * NFF * 4, "sh_up");
    dev((void**) &p.sh_g, (size_t) PF * 4, "sh_g");
    // The widest projection input the pass quantizes: n_embd, the GDN value dim, or the attention output
    // (n_head * head_dim).  composition.cpp sizes its window buffers by the same zmax.
    const int64_t zmax = std::max(N, std::max(ZV, NH * HD));
    dev(&p.xq, (size_t) PF * (zmax / 32) * 36, "xq");
    dev(&p.xq_e, (size_t) PF * (N / 32) * 36, "xq_e");
    if (had_gu_any_) dev((void**) &p.xr, (size_t) PF * N * 4, "xr");
    // The scorer's scratch is one sel_batch wide and is reused by every batch (prefill.cpp's m.sel_scores); the
    // selection array is NOT: the prompt attention takes the whole chunk at once and reads one row of `sel` per
    // query, so `sel` must be pf_rows_ wide (prefill.cpp's m.sel_ids is T x cap).  Sizing it for the batch is what
    // faulted a chunk wider than 256 rows.
    dev((void**) &p.scores, (size_t) pf_sel_batch_ * max_blocks_ * 4, "scores");
    dev((void**) &p.sel, (size_t) pf_rows_ * cap_ * 4, "sel");
    // Row-blocked: the GDN stage's wide channel buffers.
    dev((void**) &p.qkv, (size_t) GB * C * 4, "qkv");
    dev((void**) &p.h, (size_t) GB * C * 4, "h");
    dev((void**) &p.gate, (size_t) GB * HV * 4, "gate");
    dev((void**) &p.beta, (size_t) GB * HV * 4, "beta");
    dev((void**) &p.z, (size_t) GB * std::max(N, ZV) * 4, "z");
    dev((void**) &p.y, (size_t) GB * ZV * 4, "y");
    // The head is the window's (kFusedGrWideT rows); the plan is the pool's layout at chunk width.
    dev((void**) &p.head_mixed, (size_t) sk::kFusedGrWideT * N * 4, "head_mixed");
    dev((void**) &p.head_logits, (size_t) sk::kFusedGrWideT * n_vocab_ * 4, "head_logits");
    dev(&p.xil, (int64_t) sk::native_q8_1_il_bytes((int) zmax, (int) sk::kFusedGrMaxT), "xil");
    dev((void**) &p.plan_dev, (size_t) plan_words * 4, "plan_dev");
    dev((void**) &p.ring, (size_t) pf_ring_slots_ * pf_slot_bytes_, "expert ring");
    dev((void**) &p.keep_dev, 16 * 4, "keep");
    dev((void**) &p.nkeep_dev, 4, "nkeep");
    dev(&p.expert_scratch, sk::native_expert_scratch_bytes(pf_wave_entries_, g.n_ff), "expert scratch");
    if (pf_i8_) dev(&p.x_i8, (size_t) PF * (N / 32) * 36, "int8 activation image");
    // Sized by zmax, not N: the widest projection input the tensor-core arm converts is the attention output
    // (n_head * head_dim = 6144 here), which is wider than n_embd.  Sizing it by N wrote past the end of the
    // buffer on every wo projection - invisible in the allocator's slack at 512 rows, an illegal access at 2048.
    dev(&p.xh, (size_t) PF * zmax * 2, "fp16 activation image");
    pf_xh_cols_ = zmax; pf_xh_cap_ = (int64_t) PF * zmax;
    dev((void**) &p.bounds_dev, 2 * sizeof(int32_t), "gemm bounds");
    if (pf_i8_) dev(&p.scratch_i8, sk::native_expert_i8_scratch_bytes(pf_wave_entries_, pf_wave_, g.n_ff), "int8 expert scratch");
    // The FP16 tensor-core FFN works in the plan's sorted ENTRY space, so these are sized by the wave's entry
    // cap rather than by the chunk's rows: the gathered activations, the gate/up product, its FP16 SwiGLU, and
    // the down product before the scatter back into token-major parts rows.
    dev((void**) &p.xf, (size_t) pf_wave_entries_ * N * 2, "fp16 entry activations");
    dev((void**) &p.gu_out, (size_t) pf_wave_entries_ * 2 * g.n_ff * 4, "fp16 gate/up product");
    dev((void**) &p.hh, (size_t) pf_wave_entries_ * g.n_ff * 2, "fp16 swiglu image");
    dev((void**) &p.dm, (size_t) pf_wave_entries_ * N * 4, "fp16 down product");
    dev(&p.ple_scratch, sk::ple_block_scratch_bytes() + (size_t) sk::NG_HC_DIM * 4, "ple scratch");
    // fused_gr_read_multi's scratch holds up to kFusedGrWideT tokens (fused_gr.hpp:72).
    dev((void**) &p.xn, (size_t) sk::kFusedGrWideT * HC * N * 4, "xn");
    pin((void**) &p.h_tok, (size_t) PF * 4, "h_tok");
    pin((void**) &p.h_step, (size_t) PF * sk::kStepCount * 4, "h_step");
    pin((void**) &p.h_pos, (size_t) PF * POSW * 4, "h_pos");
    pin((void**) &p.h_ids, (size_t) PF * K * 4, "h_ids");
    pin((void**) &p.h_w, (size_t) PF * K * 4, "h_w");
    pin((void**) &p.h_ple, (size_t) PF * sk::NG_N_EMBD * 4, "h_ple");
    pin((void**) &p.h_nkeep, 4, "h_nkeep");
    pin((void**) &p.h_plan, (size_t) plan_words * 4, "h_plan");
    p.h_plan_slot[0] = p.h_plan;
    for (int i = 1; i < pf_plan_depth_; ++i)
        pin((void**) &p.h_plan_slot[i], (size_t) plan_words * 4, "h_plan_slot");
    for (int i = 0; i < pf_plan_depth_; ++i)
        if (cudaEventCreateWithFlags(&p.ev_plan[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
    pin((void**) &p.h_ent_tok, (size_t) capE * 4, "h_ent_tok");
    pin((void**) &p.h_ent_dst, (size_t) capE * 4, "h_ent_dst");
    pin((void**) &p.h_grp_start, (size_t) (capE + 1) * 4, "h_grp_start");
    pin((void**) &p.h_grp_ptr, (size_t) capE * 8, "h_grp_ptr");
    if (ok) {
        // Pinned host staging ring for async PCIe Gen4 DMA of expert blobs (falls back to pageable if OOM).
        if (cudaHostAlloc((void**) &p.h_ring, (size_t) pf_ring_slots_ * (size_t) pf_slot_bytes_,
                          cudaHostAllocDefault) != cudaSuccess) {
            p.h_ring = nullptr;
            (void) cudaGetLastError();
        }
    }
    if (p.h_plan) std::memset(p.h_plan, 0, (size_t) plan_words * 4);   // a plan slot that is never written reads as 0
    p.h_ptr = reinterpret_cast<unsigned long long*>(p.h_plan + p.ptr_off);
    if (ok) {
        for (int i = 0; i < 2; ++i) {
            if (cudaEventCreate(&p.ev_copy[i]) != cudaSuccess) ok = false;
            if (cudaEventCreate(&p.ev_calc[i]) != cudaSuccess) ok = false;
        }
        if (cudaEventCreate(&p.ev_expert_a) != cudaSuccess) ok = false;
        if (cudaEventCreate(&p.te0) != cudaSuccess) ok = false;
        if (cudaEventCreate(&p.te1) != cudaSuccess) ok = false;
        if (cudaEventCreate(&p.ev_expert_b) != cudaSuccess) ok = false;
        if (cudaStreamCreateWithFlags(&p.copy_stream, cudaStreamNonBlocking) != cudaSuccess) ok = false;
        const int32_t ones[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        if (cudaMemcpy(p.keep_dev, ones, sizeof ones, cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
    }
    if (!ok) { if (err.empty()) err = "bulk: allocation failed"; return false; }
    return true;
}

// ------------------------------------------------------------------ the pass ---------------------------------------------------------------

bool CompositionHook::bulk_prefill(int64_t stream_id, const int32_t* tokens, int64_t n, int64_t pos0,
                                   cudaStream_t s, std::string& err, int64_t logits_stride,
                                   void (*on_logits)(void* ctx, int64_t abs_pos, const float* logits),
                                   void* cb_ctx) {
    if (!pf_) { err = "bulk_prefill: the pass is not open"; return false; }
    if (n <= 0 || n > pf_rows_) { err = "bulk_prefill: n is out of range"; return false; }
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) { err = "bulk_prefill: the stream is not bound"; return false; }
    StreamCtx& c = it->second;
    if (c.pos_next != pos0) {
        err = "bulk_prefill: stream " + std::to_string(stream_id) + " is at cell " + std::to_string(c.pos_next) +
              ", the pass was asked for " + std::to_string(pos0);
        return false;
    }
    const sc::ModelGeometry& g = model_->geometry();
    const int64_t N = g.n_embd, HC = g.hc, K = topk_, NE = g.n_expert, NFF = g.n_ff;
    const int64_t NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv, IQ = g.idx_q_heads, ID = g.idx_key_dim;
    const int64_t C = g.ssm_conv_channels, ZV = g.ssm_value_dim, HV = g.ssm_v_heads, HK = g.ssm_k_heads;
    const int64_t POSW = NH + NKV + IQ, capE = pf_rows_ * K;
    const int64_t GB = std::min<int64_t>(kPfGdnBlock, pf_rows_);
    Pf& p = *pf_;
    const bool ple_open = ple_table_.is_open();

    // ---- stage the chunk: the window's begin_window at chunk width -------------------------------------
    std::memcpy(p.h_tok, tokens, (size_t) n * 4);
    for (int64_t t = 0; t < n; ++t) {
        sk::qsa_step_fill(p.h_step + t * sk::kStepCount, pos0 + t, sh_);
        for (int64_t h = 0; h < NH; ++h) p.h_pos[(size_t) t * NH + h] = (int32_t) (pos0 + t);
        for (int64_t h = 0; h < NKV; ++h) p.h_pos[(size_t) n * NH + (size_t) t * NKV + h] = (int32_t) (pos0 + t);
        for (int64_t h = 0; h < IQ; ++h) p.h_pos[(size_t) n * (NH + NKV) + (size_t) t * IQ + h] = (int32_t) (pos0 + t);
    }
    if (ple_open) {
        // The shipped ple_issue_token + ple_finish_token pair per row (composition.cpp:646-667), staged into one
        // pinned block so the chunk costs one H2D instead of n.  ngram_rows takes int32 predecessors - the int64
        // pair is materialized, never cast (composition.cpp:652).
        uint32_t rows16[sk::PLE_N_HEADS];
        for (int64_t t = 0; t < n; ++t) {
            const int32_t tok32 = tokens[t];
            const int32_t prev32[2] = { (int32_t) c.ple_prev[0], (int32_t) c.ple_prev[1] };
            sk::ngram_rows(&tok32, prev32, 1, ple_consts_, rows16);
            if (!ple_table_.issue(rows16)) { err = "bulk PLE: the table has no slot for the row"; return false; }
            if (!ple_table_.collect(c.ple_emb_host, err)) { err = "bulk PLE: the table collect failed"; return false; }
            std::memcpy(p.h_ple + t * sk::NG_N_EMBD, c.ple_emb_host, (size_t) sk::NG_N_EMBD * 4);
            c.ple_prev[0] = c.ple_prev[1];
            c.ple_prev[1] = tokens[t];
            c.ple_token = tokens[t];
        }
        c.ple.emb_dev = p.ple;
        c.ple.scratch = (float*) p.ple_scratch;
    }
    if (cudaMemcpyAsync(p.tok, p.h_tok, (size_t) n * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(p.step, p.h_step, (size_t) n * sk::kStepCount * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(p.pos, p.h_pos, (size_t) n * POSW * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        (ple_open && cudaMemcpyAsync(p.ple, p.h_ple, (size_t) n * sk::NG_N_EMBD * 4, cudaMemcpyHostToDevice, s) != cudaSuccess)) {
        err = "bulk: the chunk's inputs failed to upload"; return false;
    }
    model_->embed().gather_dev(p.tok, n, p.emb, s);
    sk::broadcast_streams(p.emb, p.R, N, HC, n, s);

    const auto t_wall = std::chrono::steady_clock::now();
    cudaEventRecord(p.ev_expert_a, s);

    // Stage timers (HYDRAGEN_V2_PF_DEBUG=1): ev_expert_a/b bracket the whole sweep, so the stage split needs
    // its own pair.  Each tend syncs, which serialises the stages: a diagnostic arm, not the default path.
    double t_pre = 0, t_qsa = 0, t_exp = 0, t_head = 0;
    double t_q1 = 0, t_q2 = 0, t_q3 = 0, t_q4 = 0, t_q5 = 0;   // the QSA arm's five sub-stages
    // The pass launches unchecked, so an async fault surfaces at the NEXT checked call and names the wrong
    // kernel.  A sync plus the error read at a stage boundary names the stage that actually faulted.
    auto pf_ck = [&](const char* tag) {
        if (!pf_dbg_) return;
        if (cudaStreamSynchronize(s) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            std::fprintf(stderr, "pf fault at %s: %s\n", tag, cudaGetErrorString(cudaGetLastError()));
            std::fflush(stderr);
        }
    };
    auto tend = [&](double* acc, const char* tag = "?") {
        if (!pf_dbg_) return;
        cudaEventRecord(p.te1, s);
        if (cudaEventSynchronize(p.te1) == cudaSuccess) {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, p.te0, p.te1) == cudaSuccess) *acc += ms;
        }
        pf_ck(tag);
    };

    std::string bp = "blk.";
    auto need = [&](int layer, const char* name) -> const sc::WeightRef* {
        const sc::WeightRef* w = model_->weights().find((bp + std::to_string(layer) + "." + name).c_str());
        if (!w) err = "bulk: blk." + std::to_string(layer) + "." + name + " is not in the dense table";
        return w;
    };
    // The hyper-connection read: the shipped wide launch, one call per kFusedGrWideT rows (composition.cpp:806).
    // The return mirrors gr_read_group's: true only when the read also wrote the q8_1 images, which is what tells
    // the projections whether they still have to quantize in line (qcnt_ is off, so it stays false - the oracle's
    // arm, composition.cpp:910).
    auto gr_read = [&](int layer, int half, bool apply, const float* inj_prev, float* inj_out, bool* q8_out) -> bool {
        if (q8_out) *q8_out = false;
        const char* pfx = half ? "hc_ffn_" : "hc_attn_";
        const sc::WeightRef* Hn = need(layer, (std::string(pfx) + "norm.weight").c_str());
        const sc::WeightRef* Hd = need(layer, (std::string(pfx) + "down.weight").c_str());
        const sc::WeightRef* Hu = need(layer, (std::string(pfx) + "up.weight").c_str());
        const sc::WeightRef* Hi = need(layer, (std::string(pfx) + "inject.weight").c_str());
        if (!Hn || !Hd || !Hu || !Hi) return false;
        for (int64_t base = 0; base < n; base += sk::kFusedGrWideT) {
            const int HT = (int) std::min<int64_t>(sk::kFusedGrWideT, n - base);
            sk::FusedGrArgs fa[sk::kFusedGrWideT]{};
            for (int t = 0; t < HT; ++t) {
                const int64_t r = base + t;
                sk::FusedGrArgs& a = fa[t];
                a.R = p.R + (size_t) r * HC * N; a.R_out = p.R + (size_t) r * HC * N; a.apply = apply;
                a.bo_prev = p.bo + (size_t) r * N; a.inj_prev = inj_prev + (size_t) r * HC;
                a.w_norm = const_cast<float*>((const float*) Hn->data); a.w_down = (const uint16_t*) Hd->data;
                a.w_up = (const uint16_t*) Hu->data; a.w_inject = (const uint16_t*) Hi->data;
                a.q8_down = (const uint8_t*) Hd->hc_q8; a.q8_up = (const uint8_t*) Hu->hc_q8;
                a.q8_inject = (const uint8_t*) Hi->hc_q8;
                a.s_down = Hd->q8_scale; a.s_up = Hu->q8_scale;
                a.eps = EPS; a.lo = p.lo + (size_t) r * g.hc_lr; a.rs = p.rs + (size_t) r * HC;
                a.inject_out = inj_out + (size_t) r * HC; a.mixed = p.mixed + (size_t) r * N;
            }
            if (sk::fused_gr_read_persist(fa, HT, (void*) s)) continue;
            const bool q8 = sk::fused_gr_read_multi(fa, HT, p.xn, (void*) s, nullptr, 0);
            if (q8_out) *q8_out = *q8_out || q8;
        }
        return true;
    };
    // Which activation the next projection reads: mm below takes no input pointer because the window's
    // quantize/mm pair shares p.xq implicitly, so the tensor-core arm tracks the same handoff here.
    const float* q_src = nullptr;
    int q_nin = 0;
    int64_t q_gen = 0, xh_gen = -1;
    auto quant_in = [&](const float* x, int n_in, int n_rows) {
        // Same column cap as the projection below: the q8_1 columns are independent and contiguous, so a chunk
        // quantizes in groups of kVerifyMaxT and each group's bytes sit where the group's mm launch reads them.
        q_src = x; q_nin = n_in; ++q_gen;
        const size_t col_bytes = sk::native_q8_1_bytes(n_in, 1);
        for (int64_t b = 0; b < n_rows; b += sk::kVerifyMaxT) {
            const int ng = (int) std::min<int64_t>(sk::kVerifyMaxT, n_rows - b);
            sk::native_quantize_q8_1(x + (size_t) b * n_in, (char*) p.xq + (size_t) b * col_bytes, n_in, ng,
                                     (void*) s);
        }
    };
    // The MMVQ kernel serves at most MAX_NCOLS columns per launch (native_mmvq.cu:896, MAX_NCOLS =
    // STRATA_VERIFY_MAX_T), and the q8_1 columns are contiguous (native_q8_1_bytes = ncols * (n_in/32) *
    // sizeof(Q81Block)), so a chunk's activations are read in column groups of kVerifyMaxT.  Each group's
    // result lands at its own row of `out`, exactly as the window's n-row call writes its rows.
    auto mm_raw = [&](int ty, const void* data, float* out, int n_in, int n_out, int64_t n_rows) {
        const size_t col_bytes = sk::native_q8_1_bytes(n_in, 1);
        for (int64_t b = 0; b < n_rows; b += sk::kVerifyMaxT) {
            const int ng = (int) std::min<int64_t>(sk::kVerifyMaxT, n_rows - b);
            sk::native_mmvq(ty, data, (const char*) p.xq + (size_t) b * col_bytes, out + (size_t) b * n_out, n_in,
                            n_out, ng, (void*) s);
        }
    };
    // The FP16 tensor-core IQ GEMM (iq_kernels.hpp:188) at chunk width, as one group whose bounds are the chunk's
    // rows.  mmvq is a dp4a kernel: it measured 0.4 TFLOP/s on this model's projections, which is what holds the
    // sweep near the window's rate.  gemm_iq_f16_grouped dequantizes each weight superblock once per 256-row tile
    // into shared memory and runs m16n16k16 FP16 MMAs with FP32 sums - the same tensor-core choice the frozen
    // prime makes with llama.cpp's MMQ (prefill.cpp), reached through the allowed kernel closure.  It validates its
    // own shapes and returns false when a shape or type is not covered, so the dp4a path stays the fallback.
    auto mm_tc = [&](const sc::WeightRef* w, float* out, int64_t n_in, int64_t n_out, int64_t n_rows) -> bool {
        if (!pf_wmma_ || n_rows < pf_wmma_min_ || q_nin != n_in || !q_src) return false;
        // The image buffer holds PF * zmax halves; a shape that would not fit falls back to dp4a rather than
        // writing past it.
        if (n_rows > pf_rows_ || n_in > pf_xh_cols_ || n_rows * n_in > pf_xh_cap_) return false;
        if (xh_gen != q_gen) {
            sk::f32_to_f16_bulk(q_src, (uint16_t*) p.xh, (int64_t) n_rows * n_in, (void*) s);
            xh_gen = q_gen;
        }
        const size_t rb = sk::iq_row_bytes(w->native_type, (int) n_in);
        if (!rb) return false;
        const int32_t hb[2] = {0, (int32_t) n_rows};
        if (cudaMemcpyAsync(p.bounds_dev, hb, sizeof(hb), cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
        const bool took = sk::gemm_iq_f16_grouped(w->native_type, w->native_data, rb * (size_t) n_out, (int) n_out,
                                                  (int) n_in, p.xh, (int) n_in, p.bounds_dev, 1, (int) n_rows, out,
                                                  (int) n_out, (void*) s);
        if (took) ++pf_wmma_hits_; else ++pf_wmma_misses_;
        return took;
    };
    auto mm = [&](const sc::WeightRef* w, float* out, int n_in, int n_out, int n_rows) {
        if (!w || !w->native_data) { err = "bulk: a projection has no native image"; return false; }
        if (mm_tc(w, out, n_in, n_out, n_rows)) return true;
        mm_raw(w->native_type, w->native_data, out, n_in, n_out, n_rows);
        return true;
    };
    // The BF16 MMVF kernel carries the same column cap; its rows are the strided x/y planes the window uses.
    auto bfmm = [&](const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in,
                    int64_t n_out, int64_t n_rows) {
        for (int64_t b = 0; b < n_rows; b += sk::kVerifyMaxT) {
            const int ng = (int) std::min<int64_t>(sk::kVerifyMaxT, n_rows - b);
            sk::bf16_gemv_fp32_mmvf_multi(x + (size_t) b * ldx, ldx, w, y + (size_t) b * ldy, ldy, n_in, n_out, ng,
                                          (void*) s);
        }
    };
    // The QSA norm+RoPE pair, transcribed from composition.cpp:975-994 (the fused arm and its fallback).
    const bool fuse_nr = sk::native_qsa_enabled() && sk::native_rope_enabled() &&
                         sk::native_norm_rope_usable((int) HD, (int) sh_.n_rot);
    // The fused norm+RoPE and the native RoPE both cap their row count at 65,535 (gridDim.y, and their own
    // argument check throws above it).  A 7,168-row chunk carries n*NH = 172,032 q rows and n*IQ indexer rows,
    // so the pass goes round them in blocks: rows are independent and `positions` is indexed per row, so a
    // block boundary is exact.  The window path never sees this because MT_ is 16.
    constexpr int kNrMaxRows = 65535;
    auto norm_rope = [&](float* data, const sc::WeightRef* norm, int rows, int cols, const int32_t* pos,
                         const float* cos_tab, const float* sin_tab) {
        for (int r0 = 0; r0 < rows; r0 += kNrMaxRows) {
            const int nb = rows - r0 < kNrMaxRows ? rows - r0 : kNrMaxRows;
            const int32_t* pp = pos ? pos + r0 : nullptr;
            float* d = data + (int64_t) r0 * cols;
            if (fuse_nr && sk::native_norm_rope_usable(cols, (int) sh_.n_rot)) {
                sk::native_qsa_rms_norm_rope(d, cols, (const float*) norm->data, d, nb, cols, (int) sh_.n_rot,
                                             EPS, rope_, pp, (void*) s);
                continue;
            }
            if (sk::native_qsa_enabled())
                sk::native_qsa_rms_norm_weighted(d, (const float*) norm->data, d, cols, nb, EPS, (void*) s);
            else
                sk::rms_norm_weighted(d, (const float*) norm->data, nb, cols, EPS, (void*) s);
            if (sk::native_rope_enabled())
                sk::native_rope_apply(d, d, nb, cols, (int) sh_.n_rot, rope_, pp, (void*) s);
            else
                sk::rope_neox_apply(d, d, nb, cols, (int) sh_.n_rot, cos_tab, sin_tab, pp, (void*) s);
        }
    };
    auto attn_pools = [](const sc::QsaState& st) {
        sk::QsaAttnPools q{};
        q.page_table = st.page_table;
        if (st.kv_hybrid) { q.k_q = st.k_q; q.k_scale = st.k_scale; q.v_q4 = st.v_q4; }
        else if (st.kv_q4) { q.k_q4 = st.k_q4; q.v_q4 = st.v_q4; }
        else if (st.kv_int8) { q.k_q = st.k_q; q.v_q = st.v_q; q.k_scale = st.k_scale; q.v_scale = st.v_scale; }
        else { q.k_pool = st.k_pool; q.v_pool = st.v_pool; }
        return q;
    };

    std::vector<int32_t> cnt((size_t) NE), off((size_t) NE + 1), order((size_t) n * K), fill;
    const int64_t half_slots = pf_ring_slots_ / 2;
    const int RB = 2 * sk::kVerifyMaxT;   // gdn_step_norm_multi takes n_tok up to kVerifyLongT
    // The ring's two halves outlive a layer: the wave counter restarts per layer, so a copy stream that only waits
    // from wave 2 on would overwrite a blob the PREVIOUS layer's last wave is still reading.  Give both halves a
    // snapshot here so every wave's wait has something to wait for.
    if (cudaEventRecord(p.ev_calc[0], s) != cudaSuccess || cudaEventRecord(p.ev_calc[1], s) != cudaSuccess ||
        cudaEventRecord(p.ev_copy[0], p.copy_stream) != cudaSuccess ||
        cudaEventRecord(p.ev_copy[1], p.copy_stream) != cudaSuccess) {
        err = "bulk: the ring open event failed"; return false;
    }
    for (int i = 0; i < pf_plan_depth_; ++i)
        if (cudaEventRecord(p.ev_plan[i], s) != cudaSuccess) { err = "bulk: the plan open event failed"; return false; }

    // A NaN census: where in the layer the first NaN appears.  Off unless HYDRAGEN_V2_PF_NANSCAN=1; it syncs, so
    // it is a diagnostic, never a measurement.
    const bool pf_nanscan_ = pf_env_on("HYDRAGEN_V2_PF_NANSCAN", false);
    std::vector<float> nh;
    auto nan_scan = [&](int64_t layer, const char* what, const float* dev, size_t nfloats) {
        if (!pf_nanscan_) return;
        const size_t take = std::min<size_t>(nfloats, (size_t) 1 << 20);
        nh.resize(take);
        if (cudaMemcpy(nh.data(), dev, take * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return;
        size_t nn = 0;
        for (size_t i = 0; i < take; ++i) if (!(nh[i] == nh[i])) ++nn;
        if (nn) std::fprintf(stderr, "pf nan: layer %lld %s: %zu NaN of %zu\n",
                             (long long) layer, what, nn, take);
    };

    if (pf_nanscan_) {
        // Poison the two buffers a missing write would otherwise hide: an unfilled ring slot reads as whatever
        // cudaMalloc left there, and a stale parts row reads as the previous chunk's answer.
        cudaMemsetAsync(p.ring, 0x7f, (size_t) pf_ring_slots_ * pf_slot_bytes_, s);
        cudaMemsetAsync(p.parts, 0x7f, (size_t) n * K * N * 4, s);
    }

    for (int64_t layer = 0; layer < g.n_layers; ++layer) {
        if (pf_dbg_) cudaEventRecord(p.te0, s);
        const bool qsa = sc::is_qsa_layer(g, layer);
        int64_t qsa_i = -1, gdn_i = -1;
        {
            int64_t qi = 0, gi = 0;
            for (int64_t l = 0; l < layer; ++l) if (sc::is_qsa_layer(g, l)) ++qi; else ++gi;
            qsa_i = qsa ? qi : -1;
            gdn_i = qsa ? -1 : gi;
        }
        const sc::QsaState* st0 = qsa ? &c.qsa[(size_t) qsa_i] : nullptr;
        if (qsa && st0->kv_mode != 0) { err = "bulk: KV streaming is not wired in the v2 core"; return false; }

        // The layer front: the indexer gather (one call for every block behind the chunk) or the GDN state lift.
        if (qsa) {
            if (!gather_indexer(c, qsa_i, pos0, s)) { err = "bulk: gather_indexer failed"; return false; }
        } else if (!gdn_state_in(c, gdn_i, s)) { err = "bulk: gdn_state_in failed"; return false; }

        const bool pending = layer > 0 && !(layer == 1 && ple_open);

        // ---- PLE (composition.cpp:856-906), the layer-1 block, at chunk width.  It comes BEFORE the
        // attention-side read (composition.cpp:910): the gr_write below flushes the previous layer's pending ffn
        // write before the PLE block reads R. ----------------------------------------------------------
        if (layer == 1 && ple_open) {
            sk::gr_write_multi(p.R, p.bo, p.inj2, sk::GrShapes{N, g.hc, g.hc_lr}, p.R, (int) n, (void*) s);
            const sk::PleWeights& pw0 = c.ple.w;
            const bool nkey = pw0.key_native_data != nullptr && pw0.key_bf16 == nullptr;
            const bool ple_batch_kv = n > 1 && pw0.key_bf16 != nullptr && pw0.value_bf16 != nullptr &&
                                      sk::ple_native_bf16_enabled() && sk::ple_native_postops_enabled();
            static const bool ple_batch = [] {
                const char* e = std::getenv("STRATA_PLE_BATCH");
                return e != nullptr && e[0] == '1';
            }();
            const bool batched = !ple_batch_kv && ple_batch && n > 1 && (pw0.key_bf16 || nkey) &&
                                 sk::ple_native_bf16_enabled();
            // The projected arm's xn/z planes are the window's 16-row planes (kFusedGrWideT rows), so the
            // projection and the per-row block walk the chunk in 16-row blocks: a 512-row write into a 16-row
            // plane is the out-of-range store this pass used to take. ------------------------------------
            const int64_t PB = sk::kVerifyMaxT;
            if (ple_batch_kv) {
                for (int64_t b = 0; b < n; b += PB) {
                    const int64_t nb = std::min(PB, n - b);
                    bfmm(p.ple + (size_t) b * N, N, pw0.key_bf16, p.xn, HC * N, N, HC * N, nb);
                    bfmm(p.ple + (size_t) b * N, N, pw0.value_bf16, p.z, N, N, N, nb);
                    for (int64_t t = 0; t < nb; ++t) {
                        const int64_t row = b + t;
                        sk::PleWeights pw = c.ple.w;
                        sk::PleOut po{};
                        po.normalized = (float*) ((uint8_t*) p.ple_scratch + sk::ple_block_scratch_bytes());
                        po.result = p.R + (size_t) row * HC * N;
                        float* hist = c.ple.hist;
                        sk::ple_block_projected(p.xn + (size_t) t * HC * N, p.z + (size_t) t * N, po.result, hist, pw, po,
                                                p.ple_scratch, (void*) s);
                        sk::ple_history_advance(hist, po.normalized, (void*) s);
                    }
                }
            } else {
            if (ple_batch_kv) { /* unreachable: the block above took this arm */ } else if (batched) {
                if (pw0.key_bf16)
                    bfmm(p.ple, N, pw0.key_bf16, p.head_key, sk::NG_HC_DIM, N, sk::NG_HC_DIM, n);
                else {
                    quant_in(p.ple, (int) N, (int) n);
                    mm_raw(pw0.key_native_type, pw0.key_native_data, p.head_key, (int) N, (int) sk::NG_HC_DIM, n);
                }
                bfmm(p.ple, N, pw0.value_bf16, p.head_val, N, N, N, n);
            }
            for (int64_t t = 0; t < n; ++t) {
                sk::PleWeights pw = c.ple.w;
                if (batched) {
                    pw.pre_key = p.head_key + (size_t) t * sk::NG_HC_DIM;
                    pw.pre_value = p.head_val + (size_t) t * N;
                }
                sk::PleOut po{};
                po.normalized = (float*) ((uint8_t*) p.ple_scratch + sk::ple_block_scratch_bytes());
                po.result = p.R + (size_t) t * HC * N;
                float* hist = c.ple.hist;
                sk::ple_block(p.ple + (size_t) t * N, po.result, hist, pw, po, p.ple_scratch, (void*) s);
                sk::ple_history_advance(hist, po.normalized, (void*) s);
            }
            }
        }

        // The attention-side hyper-connection read (composition.cpp:910), always run: `apply` is the layer
        // split's coverage flag, and v2 never splits a layer, so pending is (layer > 0) except at the PLE block.
        bool q8_attn = false;
        if (!gr_read((int) layer, 0, pending, p.inj2, p.inj, &q8_attn)) return false;

        if (!qsa) {
            // ---- GDN (composition.cpp:912-958): the same kernels in the same order, at chunk width ------
            const sc::WeightRef* wqkv = need((int) layer, "attn_qkv.weight");
            const sc::WeightRef* wg = need((int) layer, "attn_gate.weight");
            const sc::WeightRef* wout = need((int) layer, "ssm_out.weight");
            const sc::WeightRef* wa = need((int) layer, "ssm_alpha.weight");
            const sc::WeightRef* wb = need((int) layer, "ssm_beta.weight");
            const sc::WeightRef* wc = need((int) layer, "ssm_conv1d.weight");
            const sc::WeightRef* wnm = need((int) layer, "ssm_norm.weight");
            const sc::WeightRef* wdt = need((int) layer, "ssm_dt.bias");
            const sc::WeightRef* wsa = need((int) layer, "ssm_a");
            if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
            float* stx = c.gdn_state_f32 +
                         (size_t) gdn_i * StreamStateBytes::for_model(g, cfg_.gdn_bf16).state_floats_per_layer;
            // The conv history lives in the stream handle (composition.cpp:937); the recurrence state is `stx`.
            const float* cx = (float*) c.handle.gdn_conv +
                              (size_t) gdn_i * StreamStateBytes::for_model(g, cfg_.gdn_bf16).conv_floats_per_layer;
            for (int64_t base = 0; base < n; base += GB) {
                const int nb = (int) std::min<int64_t>(GB, n - base);
                if (!q8_attn) quant_in(p.mixed + (size_t) base * N, (int) N, nb);
                if (!mm(wqkv, p.qkv, (int) N, (int) C, nb)) return false;
                // The block's rows continue ONE stream, so this is the Verifier's long-window conv arm: every row
                // reads the history plus the earlier rows of the block (commit false), and one commit advances the
                // history by the block.  The window's per-row commit=true arm is the per-slot case, not this one.
                sk::gdn_conv_l2_multi(cx, p.qkv, (const float*) wc->data, p.h, (int) C, (int) (2 * HK), EPS, nb,
                                      (void*) s, 0, false);
                *p.h_nkeep = nb;
                if (cudaMemcpyAsync(p.nkeep_dev, p.h_nkeep, 4, cudaMemcpyHostToDevice, s) != cudaSuccess) {
                    err = "bulk: the conv commit failed"; return false;
                }
                sk::gdn_conv_commit((float*) cx, p.qkv, (int) C, (const int32_t*) p.nkeep_dev, (void*) s);
                sk::gdn_ab_multi(p.mixed + (size_t) base * N, (const uint16_t*) wa->data,
                                      (const uint16_t*) wb->data, (const float*) wdt->data, (const float*) wsa->data,
                                      p.gate, p.beta, (int) N, (int) HV, nb, (void*) s);
                if (!mm(wg, p.z, (int) N, (int) ZV, nb)) return false;
                // n_keep null and t_out_begin 0: every row of the block is kept and emits its y, and the state
                // walks the block in place, which is the recurrence the chunk needs.
                sk::gdn_step_norm_multi(stx, p.h, (int) C, p.gate, p.beta, p.z, (const float*) wnm->data, EPS, p.y,
                                        (int) HK, (int) HV, nb, nullptr, (void*) s, 0);
                quant_in(p.y, (int) ZV, nb);
                if (!mm(wout, p.bo + (size_t) base * N, (int) ZV, (int) N, nb)) return false;
            }
            if (!gdn_state_out(c, gdn_i, s)) { err = "bulk: gdn_state_out failed"; return false; }
        } else {
            if (pf_dbg_) { tend(&t_pre, "pre"); cudaEventRecord(p.te0, s); }
            // ---- QSA (composition.cpp:959-1107) ---------------------------------------------------------
            sc::QsaState& sx = c.qsa[(size_t) qsa_i];
            const sc::WeightRef* wik = need((int) layer, "indexer.k_proj.weight");
            const sc::WeightRef* wq = need((int) layer, "attn_q.weight");
            const sc::WeightRef* wk = need((int) layer, "attn_k.weight");
            const sc::WeightRef* wv = need((int) layer, "attn_v.weight");
            const sc::WeightRef* wo = need((int) layer, "attn_output.weight");
            const sc::WeightRef* wiq = need((int) layer, "indexer.q_proj.weight");
            const sc::WeightRef* wqn = need((int) layer, "attn_q_norm.weight");
            const sc::WeightRef* wkn = need((int) layer, "attn_k_norm.weight");
            const sc::WeightRef* wiqn = need((int) layer, "indexer.q_norm.weight");
            const sc::WeightRef* wikn = need((int) layer, "indexer.k_norm.weight");
            if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
            const int32_t* pos_k = p.pos + n * NH;
            const int32_t* pos_i = p.pos + n * (NH + NKV);
            if (!q8_attn) quant_in(p.mixed, (int) N, (int) n);
            bfmm(p.mixed, N, (const uint16_t*) wik->data, p.idx_raw, (int) ID, N, (int) ID, n);
            if (!mm(wk, p.kcur, (int) N, (int) (NKV * HD), (int) n)) return false;
            if (!mm(wv, p.vcur, (int) N, (int) (NKV * HD), (int) n)) return false;
            norm_rope(p.kcur, wkn, (int) (n * NKV), (int) HD, pos_k, sx.cos_tab, sx.sin_tab);
            if (sx.kv_rot) {
                sk::fwht256_inplace_cuda(p.kcur, n * NKV, (void*) s);
                sk::fwht256_inplace_cuda(p.vcur, n * NKV, (void*) s);
            } else if (sx.kv_hybrid) {
                sk::fwht256_inplace_cuda(p.vcur, n * NKV, (void*) s);
            }
            // The prompt's KV write: one batched append for the chunk (the cells are distinct, so the stores are
            // the stores the window makes one row at a time - kv_q8.hpp).
            sk::kv_append_q8_steps(sx.k_q, sx.v_q, sx.k_scale, sx.v_scale, sx.page_table, p.step,
                                        sk::kStepCount, p.kcur, p.vcur, (int) (NKV * HD), (int) n, sh_, (void*) s,
                                        &sx.host);
            if (pf_dbg_) { tend(&t_q1, "q1"); cudaEventRecord(p.te0, s); }
            const sk::QsaIndexerBuffers ib{sx.idx_tail, sx.idx_dead, sx.idx_pooled, sx.idx_block_pos};
            sk::native_qsa_indexer_append_batch(p.idx_raw, n, pos0, 0, (const float*) wikn->data, EPS, ib, sh_,
                                                sx.max_cells, rope_, (void*) s);
            if (pf_dbg_) { tend(&t_q2, "q2"); cudaEventRecord(p.te0, s); }
            if (!mm(wq, p.qfull, (int) N, (int) (NH * 2 * HD), (int) n)) return false;
            if (fuse_nr) {
                for (int64_t r0 = 0; r0 < n * NH; r0 += kNrMaxRows) {
                    const int nb = (int) (n * NH - r0 < kNrMaxRows ? n * NH - r0 : kNrMaxRows);
                    sk::native_qsa_rms_norm_rope(p.qfull + r0 * 2 * HD, 2 * HD, (const float*) wqn->data,
                                                 p.qcur + r0 * HD, nb, (int) HD, (int) sh_.n_rot, EPS, rope_,
                                                 p.pos + r0, (void*) s);
                }
            }
            else {
                sk::copy_rows_strided(p.qcur, p.qfull, n * NH, HD, 2 * HD, (void*) s);
                norm_rope(p.qcur, wqn, (int) (n * NH), (int) HD, p.pos, sx.cos_tab, sx.sin_tab);
            }
            if (sx.kv_rot) sk::fwht256_inplace_cuda(p.qcur, n * NH, (void*) s);
            bfmm(p.mixed, N, (const uint16_t*) wiq->data, p.qidx, (int) (IQ * ID), N, (int) (IQ * ID), n);
            norm_rope(p.qidx, wiqn, (int) (n * IQ), (int) ID, pos_i, sx.cos_tab, sx.sin_tab);
            if (pf_dbg_) { tend(&t_q3, "q3"); cudaEventRecord(p.te0, s); }
            // Selection: the window's own block scorer and top-k, batched over sel_batch queries (prefill.cpp's
            // sel_batch law).
            for (int64_t t0 = 0; t0 < n; t0 += pf_sel_batch_) {
                const int nb = (int) std::min<int64_t>(pf_sel_batch_, n - t0);
                sk::qsa_block_scores(sx.idx_pooled, sx.idx_dead, p.qidx + (size_t) t0 * IQ * ID,
                                     p.step + t0 * sk::kStepCount, nb, (int) max_blocks_, sh_,
                                     p.scores, (void*) s);
                sk::qsa_block_topk(p.scores, p.step + t0 * sk::kStepCount, nb,
                                        (int) max_blocks_, (int) cap_, sh_, p.sel + (size_t) t0 * cap_, (void*) s);
            }
            if (pf_dbg_) { tend(&t_q4, "q4"); cudaEventRecord(p.te0, s); }
            if (pf_env_on("HYDRAGEN_V2_PF_ATTN_OLD", false)) {
                for (int64_t t0 = 0; t0 < n; t0 += 32) {
                    const int nb = (int) std::min<int64_t>(32, n - t0);
                    sk::qsa_decode_attn_batch(p.qcur + (size_t) t0 * NH * HD, attn_pools(sx),
                                                   p.sel + (size_t) t0 * cap_, p.step + t0 * sk::kStepCount,
                                                   (int) cap_, sh_, attn_scratch_, p.attn + (size_t) t0 * NH * HD, nb,
                                                   (void*) s);
                }
            } else if (!sk::qsa_prompt_attn_batch(p.qcur, attn_pools(sx), p.sel, p.step, (int) cap_, sh_, p.attn,
                                                  (int) n, (void*) s)) {
                err = "bulk: the prompt attention failed (geometry or a null pool)"; return false;
            }
            if (pf_dbg_) pf_ck("q5 attn");
            if (sx.kv_rot) sk::fwht256_inplace_cuda(p.attn, n * NH, (void*) s);
            sk::native_qsa_gate_apply(p.attn, p.qfull, p.attn32, (int) (n * NH), (int) HD, (void*) s);
            quant_in(p.attn32, (int) (NH * HD), (int) n);
            if (!mm(wo, p.bo, (int) (NH * HD), (int) N, (int) n)) return false;
            if (pf_dbg_) pf_ck("q5 wo");
            nan_scan(layer, "attn out", p.bo, (size_t) n * N);
            // The indexer rows the chunk sealed go back to the co-paged arena.
            for (int64_t pos = pos0; pos < pos0 + n; ++pos)
                if ((pos + 1) % sh_.idx_block == 0 && !scatter_indexer(c, qsa_i, pos, s)) { err = "bulk: scatter_indexer failed"; return false; }
            if (pf_dbg_) pf_ck("q5 scatter");
        }

        if (pf_dbg_) { tend(&t_q5, "q5"); tend(&t_qsa, "qsa"); cudaEventRecord(p.te0, s); }
        // ---- the FFN-side read, the router, the grouped experts, the shared expert ----------------------
        bool q8_ffn = false;
        if (!gr_read((int) layer, 1, true, p.inj, p.inj2, &q8_ffn)) return false;
        (void) q8_ffn;
        const sc::WeightRef* w_router = need((int) layer, "ffn_gate_inp.weight");
        if (!w_router) return false;
        bfmm(p.mixed, N, (const uint16_t*) w_router->data, p.router_logits, (int) NE, N, (int) NE, n);
        sk::native_router_top10_multi(p.router_logits, p.ids, p.w, (int) n, (void*) s);
        if (cudaMemcpyAsync(p.h_ids, p.ids, (size_t) n * K * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaMemcpyAsync(p.h_w, p.w, (size_t) n * K * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaEventRecord(ev_pub_, s) != cudaSuccess) { err = "bulk: the publish staging failed"; return false; }

        // The shared expert does not need the routing, so it runs on its own stream while the host groups the
        // entries - the same overlap the window buys with the publish event (composition.cpp:1146-1174).
        const sc::WeightRef* wgi = need((int) layer, "ffn_gate_inp_shexp.weight");
        const sc::WeightRef* wsg = need((int) layer, "ffn_gate_shexp.weight");
        const sc::WeightRef* wsu = need((int) layer, "ffn_up_shexp.weight");
        const sc::WeightRef* wsd = need((int) layer, "ffn_down_shexp.weight");
        if (!wgi || !wsg || !wsu || !wsd) return false;
        if (!wsg->native_data || !wsu->native_data || !wsd->native_data) { err = "bulk: the shared expert has no native image"; return false; }
        sk::NativeSharedWeights nsw;
        nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
        nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
        nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
        nsw.q8_1 = p.xq;
        if (cudaEventRecord(ev_sh_fork_, s) != cudaSuccess ||
            cudaStreamWaitEvent(sh_stream_, ev_sh_fork_, 0) != cudaSuccess) { err = "bulk: the shared fork failed"; return false; }
        for (int64_t b = 0; b < n; b += sk::kVerifyMaxT) {
            const int nb = (int) std::min<int64_t>(sk::kVerifyMaxT, n - b);
            sk::shared_expert_multi(nb, p.mixed + (size_t) b * N, nullptr, nsw, (const uint16_t*) wgi->data,
                                    p.sh_gate + (size_t) b * NFF, p.sh_up + (size_t) b * NFF, p.sh_g + b,
                                    p.shared + (size_t) b * N, N, NFF, (void*) sh_stream_, nullptr, 0);
        }
        if (cudaEventRecord(ev_sh_join_, sh_stream_) != cudaSuccess) { err = "bulk: the shared join failed"; return false; }

        if (cudaEventSynchronize(ev_pub_) != cudaSuccess) { err = "bulk: the publish event failed"; return false; }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        res_svc_.note((int) layer, p.h_ids, n * K);

        // The activations the grouped kernels read (composition.cpp:1241-1245: rotate when the layer folds, then
        // quantize the rows).
        const sk::cpu::ExpertLayout& lay = sk::cpu::expert_layout();
        const auto& f = lay.fmt[(size_t) layer];
        sk::NativeExpertLayout L = sk::native_expert_layout(f.gu_type, f.d_type, (int) N, (int) NFF);
        if (f.had_d) { L.had_block = f.had_block; L.d_signs = had_sh_; }
        const float* xsrc = p.mixed;
        if (f.had_gu && had_gu_any_) {
            sk::hadamard_rows(p.mixed, p.xr, (int) n, (int) N, f.had_block, had_sx_, (void*) s);
            xsrc = p.xr;
        }
        sk::quantize_q8_1_rows(xsrc, (int) n, (int) N, p.xq_e, (void*) s);
        // The int8 prompt experts (OWN-I8, i8_expert_rule.hpp): the shipped rule decides per layer, and the
        // activation image is MMQ's form ({float d; int8 q[32]}), not the q8_1 half2 pair the grouped path reads.
        const int64_t pf_avg = (n * K) / std::max<int64_t>(1, std::min<int64_t>(NE, n * K));
        const bool use_i8 = pf_i8_ && sk::native_expert_i8_prompt(L, pf_avg * pf_wave_);
        if (use_i8) sk::native_expert_i8_quantize(xsrc, (int) n, (int) N, p.x_i8, (void*) s);
        if (pf_dbg_ && layer == 0)
            std::fprintf(stderr, "pf route layer 0: i8 %d avg_group_entries %lld  geom cap %lld max_blocks %lld sel_batch %lld idx_block %d\n",
                         (int) use_i8, (long long) (pf_avg * pf_wave_), (long long) cap_, (long long) max_blocks_,
                         (long long) pf_sel_batch_, (int) sh_.idx_block);

        // Group the entries by expert (a counting sort over the expert count) and run them in waves: resident
        // groups read their tier slot's address, the rest are pulled into the ring's other half while this half
        // computes.  A wave is capped in groups AND in entries, so an expert that takes more rows than the cap
        // splits into more groups of the same blob.  The plan block keeps the pool's layout (counts|start|dst|tok,
        // then the u64 group pointers) so the launch reads it the way publish_hit_plan's does.
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int64_t e = 0; e < n * K; ++e) ++cnt[(size_t) p.h_ids[e]];
        off[0] = 0;
        for (int64_t e = 0; e < NE; ++e) off[(size_t) e + 1] = off[(size_t) e] + cnt[(size_t) e];
        fill = off;
        for (int64_t e = 0; e < n * K; ++e) order[(size_t) fill[(size_t) p.h_ids[e]]++] = (int32_t) e;

        // Pack each layer's blobs at its own 256-byte-aligned stride inside the ring so H2D never transfers
        // dead padding for layers whose blobs are smaller than max_blob.
        const int64_t blob_bytes = (int64_t) lay.blob_bytes((size_t) layer);
        const int64_t layer_stride = (blob_bytes + 255) & ~(int64_t) 255;

        int64_t wave = 0;
        int64_t done_in_e = 0;
        std::vector<int32_t> wave_exp, wave_slot;
        wave_exp.reserve((size_t) pf_wave_);
        wave_slot.reserve((size_t) pf_wave_);
        for (int64_t e = 0; e < NE;) {
            while (e < NE && (cnt[(size_t) e] == 0 || done_in_e >= cnt[(size_t) e])) { ++e; done_in_e = 0; }
            if (e >= NE) break;
            const int half = (int) (wave & 1);
            int n_groups = 0;
            int64_t n_entries = 0;
            int64_t max_take = 0;              // the widest group in this wave: gemm_iq_f16_grouped max_rows
            wave_exp.clear();
            wave_slot.clear();
            bool all_h2d = true;
            while (e < NE && n_groups < (int) pf_wave_ && n_entries < pf_wave_entries_) {
                if (done_in_e >= cnt[(size_t) e]) { ++e; done_in_e = 0; continue; }
                const int64_t take = std::min(cnt[(size_t) e] - done_in_e, pf_wave_entries_ - n_entries);
                if (take > max_take) max_take = take;
                p.h_grp_start[n_groups] = (int32_t) n_entries;
                const int32_t slot = res_.empty() ? -1 : res_[(size_t) layer * NE + (size_t) e];
                if (slot >= 0) { ++pf_stats_.tier_hits; all_h2d = false; }
                wave_exp.push_back((int32_t) e);
                wave_slot.push_back(slot);
                for (int64_t r = 0; r < take; ++r) {
                    const int64_t oe = order[off[(size_t) e] + (size_t) (done_in_e + r)];
                    p.h_ent_tok[n_entries + r] = (int32_t) (oe / K);
                    p.h_ent_dst[n_entries + r] = (int32_t) oe;   // the entry's own row of parts
                }
                n_entries += take;
                done_in_e += take;
                ++n_groups;
                if (done_in_e >= cnt[(size_t) e]) { ++e; done_in_e = 0; }
            }
            if (n_groups > half_slots) { err = "bulk: the expert ring overflowed"; return false; }

            // Wait for the previous DMA out of this pinned host half before refilling it, and order the device
            // ring half behind the compute wave that last read it.
            if (p.h_ring != nullptr && cudaEventSynchronize(p.ev_copy[half]) != cudaSuccess) {
                err = "bulk: the ring host event failed"; return false;
            }
            if (cudaStreamWaitEvent(p.copy_stream, p.ev_calc[half], 0) != cudaSuccess) {
                err = "bulk: the ring wait failed"; return false;
            }
            uint8_t* d_run = p.ring + (size_t) half * (size_t) half_slots * (size_t) pf_slot_bytes_;
            uint8_t* h_run = p.h_ring ? (p.h_ring + (size_t) half * (size_t) half_slots * (size_t) pf_slot_bytes_) : nullptr;

            if (all_h2d && h_run != nullptr && n_groups > 0) {
                // Fast path (100% of waves when the tier is released): pack all wave blobs into the pinned host
                // half at `layer_stride`, then issue ONE contiguous PCIe Gen4 H2D transfer on `copy_stream`.
                for (int gg = 0; gg < n_groups; ++gg) {
                    const uint8_t* src = model_->expert_source().blob_stable((int) layer, wave_exp[(size_t) gg]);
                    if (!src) { err = "bulk: an expert blob is not stable in the source"; return false; }
                    std::memcpy(h_run + (size_t) gg * (size_t) layer_stride, src, (size_t) blob_bytes);
                    p.h_grp_ptr[gg] = (unsigned long long) (d_run + (size_t) gg * (size_t) layer_stride);
                }
                const size_t xfer_bytes = (size_t) (n_groups - 1) * (size_t) layer_stride + (size_t) blob_bytes;
                if (cudaMemcpyAsync(d_run, h_run, xfer_bytes, cudaMemcpyHostToDevice, p.copy_stream) != cudaSuccess) {
                    err = "bulk: the expert pull failed"; return false;
                }
                pf_stats_.ring_slots += n_groups;
                pf_stats_.h2d_bytes += (int64_t) xfer_bytes;
            } else {
                int64_t rpos = 0;
                for (int gg = 0; gg < n_groups; ++gg) {
                    const int32_t slot = wave_slot[(size_t) gg];
                    const bool seat = (slot < 0) || pf_f16ffn_;
                    if (!seat) {
                        p.h_grp_ptr[gg] = (unsigned long long) model_->experts().device_slot((size_t) slot);
                        continue;
                    }
                    uint8_t* d_dst = d_run + (size_t) rpos * (size_t) layer_stride;
                    p.h_grp_ptr[gg] = (unsigned long long) d_dst;
                    if (slot >= 0) {
                        const void* src = model_->experts().device_slot((size_t) slot);
                        if (cudaMemcpyAsync(d_dst, src, (size_t) blob_bytes, cudaMemcpyDeviceToDevice, p.copy_stream) != cudaSuccess) {
                            err = "bulk: the expert D2D copy failed"; return false;
                        }
                    } else {
                        const uint8_t* src = model_->expert_source().blob_stable((int) layer, wave_exp[(size_t) gg]);
                        if (!src) { err = "bulk: an expert blob is not stable in the source"; return false; }
                        const void* copy_src = src;
                        if (h_run != nullptr) {
                            uint8_t* h_dst = h_run + (size_t) rpos * (size_t) layer_stride;
                            std::memcpy(h_dst, src, (size_t) blob_bytes);
                            copy_src = h_dst;
                        }
                        if (cudaMemcpyAsync(d_dst, copy_src, (size_t) blob_bytes, cudaMemcpyHostToDevice, p.copy_stream) != cudaSuccess) {
                            err = "bulk: the expert pull failed"; return false;
                        }
                        pf_stats_.h2d_bytes += blob_bytes;
                    }
                    ++rpos;
                    ++pf_stats_.ring_slots;
                }
            }
            // The plan block is pinned and its upload is async, so later waves must not rewrite a block an
            // earlier upload is still reading: four blocks rotate and a block waits on its own upload event
            // before it is reused.  plan_dev itself is safe - its upload and its launch share one stream.
            const int ps = (int) (wave % pf_plan_depth_);
            if (cudaEventSynchronize(p.ev_plan[ps]) != cudaSuccess) {
                err = "bulk: the plan block event failed"; return false;
            }
            int32_t* hp = p.h_plan_slot[ps];
            unsigned long long* hp_ptr = reinterpret_cast<unsigned long long*>(hp + p.ptr_off);
            int32_t* dst_h = hp + 4 + (capE + 1);
            int32_t* tok_h = dst_h + capE;
            p.h_grp_start[n_groups] = (int32_t) n_entries;   // the sentinel the kernel's range read needs
            // The group addresses go where the upload reads them: the plan's own pointer array, not the grouping
            // scratch they were counted into.  Uploading the wrong array hands the kernel stale blob addresses.
            std::memcpy(hp_ptr, p.h_grp_ptr, (size_t) n_groups * 8);
            // ...and so do the group's entry offsets: the plan's start array is words 4..4+n_groups, and the
            // counting sort keeps them in its own scratch.
            std::memcpy(hp + 4, p.h_grp_start, (size_t) (n_groups + 1) * 4);
            hp[0] = n_groups;
            hp[1] = (int32_t) n_entries;
            std::memcpy(dst_h, p.h_ent_dst, (size_t) n_entries * 4);
            std::memcpy(tok_h, p.h_ent_tok, (size_t) n_entries * 4);
            if (cudaMemcpyAsync(p.plan_dev, hp, (size_t) (4 + n_groups + 1) * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(p.plan_dev + 4 + (capE + 1), dst_h, (size_t) n_entries * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(p.plan_dev + 4 + (capE + 1) + capE, tok_h, (size_t) n_entries * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(p.plan_dev + p.ptr_off, hp_ptr, (size_t) n_groups * 8, cudaMemcpyHostToDevice, s) != cudaSuccess) {
                err = "bulk: the plan upload failed"; return false;
            }
            if (cudaEventRecord(p.ev_plan[ps], s) != cudaSuccess) { err = "bulk: the plan block event failed"; return false; }
            // The ring's copies were issued on the copy stream: record the event AFTER them and let the compute
            // stream wait, so the launch cannot read a blob that is still in flight.
            if (cudaEventRecord(p.ev_copy[half], p.copy_stream) != cudaSuccess ||
                cudaStreamWaitEvent(s, p.ev_copy[half], 0) != cudaSuccess) { err = "bulk: the ring join failed"; return false; }
            if (pf_dbg_) {
                std::fprintf(stderr, "pf wave %lld layer %d: groups %d entries %lld cap %lld gu %d d %d blob %zu stride %lld gu_row %zu up_off %zu down_off %zu bytes %zu tail %zu had %d\n",
                             (long long) wave, (int) layer, n_groups, (long long) n_entries, (long long) pf_wave_entries_,
                             L.gu_type, L.d_type, lay.blob_bytes((size_t) layer), (long long) layer_stride,
                             L.gu_row, L.up_off, L.down_off, L.bytes, L.tail_off, (int) L.had_block);
                int32_t tmin = INT32_MAX, tmax = INT32_MIN, dmin = INT32_MAX, dmax = INT32_MIN;
                for (int64_t ee = 0; ee < n_entries; ++ee) {
                    tmin = std::min(tmin, p.h_ent_tok[ee]); tmax = std::max(tmax, p.h_ent_tok[ee]);
                    dmin = std::min(dmin, p.h_ent_dst[ee]); dmax = std::max(dmax, p.h_ent_dst[ee]);
                }
                int in_ring = 0, out_ring = 0;
                const unsigned long long ring_lo = (unsigned long long) p.ring, ring_hi = ring_lo + (unsigned long long) pf_ring_slots_ * pf_slot_bytes_;
                for (int gg = 0; gg < n_groups; ++gg) {
                    const unsigned long long q = (unsigned long long) p.h_grp_ptr[gg];
                    if (q >= ring_lo && q < ring_hi) ++in_ring; else ++out_ring;
                }
                std::fprintf(stderr, "pf check: ent_tok [%d, %d] of %lld  ent_dst [%d, %d] of %lld  groups in-ring %d tier %d  xq %zu B scratch %zu B parts %zu B\n",
                             tmin, tmax, (long long) pf_rows_, dmin, dmax, (long long) (pf_rows_ * K), in_ring, out_ring,
                             (size_t) (pf_rows_ * (N / 32) * 36), (size_t) sk::native_expert_scratch_bytes(pf_wave_entries_, g.n_ff),
                             (size_t) (pf_rows_ * K * N * 4));
                std::fprintf(stderr, "pf f16 ffn: on %d  waves taken %lld handed back %lld  max_take %lld\n",
                             (int) pf_f16ffn_, (long long) pf_f16_hits_, (long long) pf_f16_misses_,
                             (long long) max_take);
                std::fflush(stderr);
            }
            // The FP16 tensor-core FFN: the same plan, the same ring, and the two grouped GEMMs the frozen
            // prompt arm runs under STRATA_PF_WMMA=1 (prefill.cpp:6789-6800, read-only reference).  That GEMM
            // indexes activations and outputs by ENTRY, so the chunk's rows are gathered into the plan's
            // sorted entry order first, and the down product is scattered back onto the token-major parts rows
            // the shipped combine reads.  A wave the GEMM will not take falls back to the staged route below.
            bool ffn_f16 = false;
            if (pf_f16ffn_ && n_groups > 0) {
                const uint8_t* run = d_run;
                v2ffn::gather_f16_rows(xsrc, p.plan_dev + 4 + (capE + 1) + capE, p.xf, n_entries, (int) N, s);
                bool ok = sk::gemm_iq_f16_grouped(L.gu_type, run, (size_t) layer_stride, (int) (2 * g.n_ff),
                                                  (int) N, p.xf, (int) N, p.plan_dev + 4, n_groups, (int) max_take,
                                                  p.gu_out, (int) (2 * g.n_ff), (void*) s);
                if (ok) {
                    v2ffn::swiglu_split_f16(p.gu_out, p.hh, n_entries, (int) g.n_ff, false, s);
                    if (f.had_d) sk::hadamard_rows_f16(p.hh, n_entries, (int) g.n_ff, L.had_block, had_sh_, (void*) s);
                    ok = sk::gemm_iq_f16_grouped(L.d_type, run + L.down_off, (size_t) layer_stride, (int) N,
                                                 (int) g.n_ff, p.hh, (int) g.n_ff, p.plan_dev + 4, n_groups,
                                                 (int) max_take, p.dm, (int) N, (void*) s);
                    if (ok) {
                        v2ffn::scatter_f32_rows(p.dm, p.plan_dev + 4 + (capE + 1), p.parts, n_entries, (int) N, s);
                        ffn_f16 = true;
                        ++pf_f16_hits_;
                    }
                }
                if (!ffn_f16) ++pf_f16_misses_;
            }
            if (!ffn_f16) {
                if (use_i8)
                    sk::native_expert_i8(L, (const unsigned long long*) (p.plan_dev + p.ptr_off), p.plan_dev + 4,
                                         p.plan_dev, p.plan_dev + 4 + (capE + 1), p.plan_dev + 4 + (capE + 1) + capE,
                                         (int) pf_wave_, (int) pf_wave_entries_, p.x_i8, p.scratch_i8, p.parts, (void*) s);
                else
                    sk::native_expert_grouped(L, (const unsigned long long*) (p.plan_dev + p.ptr_off), p.plan_dev + 4,
                                              p.plan_dev, p.plan_dev + 4 + (capE + 1), p.plan_dev + 4 + (capE + 1) + capE,
                                              (int) pf_wave_entries_, (int) pf_wave_entries_, p.xq_e, p.expert_scratch,
                                              p.parts, (void*) s, n_groups);   // grid_groups: this wave's groups, not the cap
            }
            // Recorded after the launch: the next wave that reuses this half waits for this launch to finish.
            if (cudaEventRecord(p.ev_calc[half], s) != cudaSuccess) { err = "bulk: the wave event failed"; return false; }
            if (pf_dbg_) { std::fprintf(stderr, "pf wave %lld launched\n", (long long) wave); std::fflush(stderr); }
            pf_stats_.entries += n_entries;
            ++wave;
        }

        if (pf_dbg_) pf_ck("waves");
        if (cudaStreamWaitEvent(s, ev_sh_join_, 0) != cudaSuccess) { err = "bulk: the shared expert could not join"; return false; }
        sk::native_moe_combine_multi(p.parts, p.w, p.shared, p.bo, N, K, (int) n, (void*) s);
        if (pf_dbg_) pf_ck("combine");
        nan_scan(layer, "parts", p.parts, (size_t) n * K * N);
        nan_scan(layer, "ffn out", p.bo, (size_t) n * N);
        if (layer + 1 == g.n_layers) {
            sk::gr_write_multi(p.R, p.bo, p.inj2, sk::GrShapes{N, g.hc, g.hc_lr}, p.R, (int) n, (void*) s);
            if (pf_dbg_) pf_ck("gr_write");
        }
    }

    // The tier retargets on the pass's own routing census when the tier is still resident; when bulk_open released
    // the tier for wide streaming, the prompt's counts keep accumulating in res_svc_ and bulk_close (at the
    // prompt->decode transition) restores and refills the tier in one pass via 07f76352.
    if (!tier_released_ && !res_.empty() && res_svc_.enabled()) {
        res_svc_.break_epoch(pf_res_swaps_);
        if (!res_svc_.epoch_window_end(model_->experts(), model_->expert_source(), res_, (void*) s, err,
                                       &model_->expert_ranking()))
            return false;
    }

    if (pf_dbg_) tend(&t_exp, "exp");
    if (pf_dbg_) cudaEventRecord(p.te0, s);

    if (cudaEventRecord(p.ev_expert_b, s) != cudaSuccess || cudaEventSynchronize(p.ev_expert_b) != cudaSuccess) {
        err = "bulk: the pass did not finish"; return false;
    }
    float ms_span = 0.f;
    if (cudaEventElapsedTime(&ms_span, p.ev_expert_a, p.ev_expert_b) == cudaSuccess) pf_stats_.ms_expert += ms_span;
    pf_stats_.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wall).count();
    ++pf_stats_.chunks;
    pf_stats_.rows += n;
    c.pos_next = pos0 + n;

    // The head, always including the chunk's last cell (the answer's first token).  This is finish_window's
    // head block (composition.cpp:1338-1400) at chunk width: the output_hc_* mixer with apply=false, the q8 arm
    // when the pack carries hc_q8 images, the native head's own type/weights, and the IL projection when the
    // head supports it.  The shipped env gates (STRATA_HEAD_MIX_MULTI, STRATA_MMVQ_IL) default on; the pass
    // takes the shipped defaults rather than re-reading the environment.
    std::vector<int64_t> rows;
    if (logits_stride > 0)
        for (int64_t t = 0; t < n; ++t)
            if ((pos0 + t) % logits_stride == 0) rows.push_back(t);
    if (rows.empty() || rows.back() != n - 1) rows.push_back(n - 1);
    const sc::WeightRef* hn = model_->weights().find("output_hc_norm.weight");
    const sc::WeightRef* hd = model_->weights().find("output_hc_down.weight");
    const sc::WeightRef* hu = model_->weights().find("output_hc_up.weight");
    if (!hn || !hd || !hu) { err = "bulk: an output_hc_* weight is missing"; return false; }
    if (!model_->head().loaded()) { err = "bulk: the native head is not loaded"; return false; }
    for (size_t r0 = 0; r0 < rows.size(); r0 += sk::kFusedGrMaxT) {
        const int HT = (int) std::min<size_t>(sk::kFusedGrMaxT, rows.size() - r0);
        const bool mix_q8 = hd->hc_q8 != nullptr && hu->hc_q8 != nullptr;
        bool q8_head = false;
        if (mix_q8) {
            sk::FusedGrArgs fa[sk::kFusedGrMaxT]{};
            for (int t = 0; t < HT; ++t) {
                const int64_t r = rows[r0 + (size_t) t];
                sk::FusedGrArgs& a = fa[t];
                a.R = p.R + (size_t) r * HC * N; a.R_out = p.R + (size_t) r * HC * N; a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.w_inject = nullptr;
                a.q8_down = (const uint8_t*) hd->hc_q8; a.q8_up = (const uint8_t*) hu->hc_q8;
                a.eps = EPS; a.lo = p.lo + (size_t) r * g.hc_lr; a.rs = p.rs + (size_t) r * HC;
                a.mixed = p.head_mixed + (size_t) t * N;
            }
            q8_head = sk::fused_gr_read_multi(fa, HT, p.xn, (void*) s, nullptr, 0);
        } else {
            if (hn->kind != sc::WeightKind::F32 || hd->kind != sc::WeightKind::Bf16InF32 ||
                hu->kind != sc::WeightKind::Bf16InF32) {
                err = "bulk: the output_hc_* weights have the wrong engine forms"; return false;
            }
            sk::FusedGrArgs fa[sk::kFusedGrMaxT]{};
            for (int t = 0; t < HT; ++t) {
                const int64_t r = rows[r0 + (size_t) t];
                sk::FusedGrArgs& a = fa[t];
                a.R = p.R + (size_t) r * HC * N; a.R_out = p.R + (size_t) r * HC * N; a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.eps = EPS;
                a.lo = p.lo + (size_t) r * g.hc_lr; a.rs = p.rs + (size_t) r * HC;
                a.mixed = p.head_mixed + (size_t) t * N;
            }
            q8_head = sk::fused_gr_read_multi(fa, HT, p.xn, (void*) s, nullptr, 0);
        }
        if (!q8_head) sk::native_quantize_q8_1(p.head_mixed, p.xq, (int) N, HT, (void*) s);
        if (sk::native_mmvq_il_supported(model_->head().type(), HT, (int) g.n_vocab)) {
            if (HT >= 2) sk::native_q8_1_interleave(p.xq, p.xil, (int) N, HT, (void*) s);
            sk::native_mmvq_il(model_->head().type(), model_->head().weights(), p.xq, p.xil,
                               p.head_logits, (int) N, (int) g.n_vocab, HT, (void*) s);
        } else {
            sk::native_mmvq(model_->head().type(), model_->head().weights(), p.xq,
                            p.head_logits, (int) N, (int) g.n_vocab, HT, (void*) s);
        }
        if (cudaStreamSynchronize(s) != cudaSuccess) { err = "bulk: the head did not finish"; return false; }
        for (int t = 0; t < HT; ++t)
            if (on_logits) on_logits(cb_ctx, pos0 + rows[r0 + t], p.head_logits + (size_t) t * n_vocab_);
    }
    if (pf_dbg_) {
        tend(&t_head, "head");
        std::fprintf(stderr, "pf stages: pre %.1f ms  qsa %.1f ms  expert %.1f ms  head %.1f ms  wmma %d/%d\n",
                     t_pre, t_qsa, t_exp, t_head, (int) pf_wmma_hits_, (int) (pf_wmma_hits_ + pf_wmma_misses_));
        std::fprintf(stderr, "pf qsa: kv+proj %.1f  indexer %.1f  q+qidx %.1f  select %.1f  attn %.1f  tail %.1f\n",
                     t_q1, t_q2, t_q3, t_q4, t_q5, t_qsa - t_q1 - t_q2 - t_q3 - t_q4 - t_q5);
    }
    return true;
}

}  // namespace hydragen
