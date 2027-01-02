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
// against.  HG_PF_ATTN_OLD=1 puts the window's attention kernel back for a parity run.
//
// The expert tier is the pass's bandwidth question, and it sets the chunk size.  A prompt chunk routes
// rows x topk entries over the 512 experts of every layer, so each layer reads its touched experts ONCE for the
// whole chunk: the PCIe cost per token falls in proportion to the chunk, which is why the frozen arm's law is a
// 7,168-row chunk on a 512-slot ring.  Here the chunk is bounded by VRAM instead: the residual stream is HC x
// n_embd per row and the parts buffer is K x n_embd per row, so the pass sizes its buffers, takes what the pools
// left, and halves the chunk until it fits.  Resident groups read their tier slot's address; the rest are pulled
// into a small ring (two halves, so the next wave's copies run beside the current wave's compute).

#include "hydragen/composition.hpp"
#include "hydragen/basin_kv.hpp"    // v0.2.1 F5: BasinKvHostArena::host_base / valid / geometry
#include "hydragen/hg_env.hpp"      // M6 (§357): unified env lookup (HG_* > HYDRAGEN_V2_* > STRATA_*)

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "strata/core/layout.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/dflash2.hpp"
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
#include "strata/kernels/router_top10.hpp"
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
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/moe_fused_q36.hpp"
#include "strata/prefill/pf_fused_override.hpp"

#include "hydragen/v2_kernels.hpp"
#include "hydragen/pf_ffn.hpp"

namespace hydragen {

// §358 (a): the gdn_fast tile plan.  Every tile it returns is in [gdn_min_rows, GB]: when the FINAL tile would
// land in 1..gdn_min_rows-1 rows, the PENULTIMATE tile gives back gdn_min_rows rows so the tail clears the
// mm_native_f16 floor.  The 352 Gate 4 boot error was exactly a 48-row final tile (18,480 = 9*2048 + 48 with
// GB=2048, gdn_min_rows=64) surfacing mid-board as "bulk: GDN input cuBLAS GEMM failed": mm_native_f16 refuses
// n_rows < pf_wmma_min_, and the refusal unwinds the whole prefill.  Exposed (not static) so the Gate 1 unit
// arm asserts the plan for the two pre-registered cases n=2,096 and n=4,144 against the SHIPPED function.
int64_t pf_gdn_tile_nb(int64_t n, int64_t base, int64_t GB, int64_t gdn_min_rows) {
    const int64_t left = n - base;
    if (left > GB && left < GB + gdn_min_rows) return GB - gdn_min_rows;   // balance the penultimate tile
    return std::min<int64_t>(GB, left);
}

namespace sk = strata::kernels;
namespace sc = strata::core;

namespace {
constexpr float EPS = 1e-6f;   // composition.cpp:752 (verify.cpp:111)
// §326: full-chunk block sizes for the tensor-core HC and GDN stages (2,048 rows saturates Ampere tensor cores
// while bounding scratch VRAM to ~380 MiB at 7,168-row chunks).
constexpr int64_t kPfGdnBlock = 2048;
constexpr int64_t kPfGrBlock = 2048;
constexpr int64_t kPfDeqElems = 32ll * 1024 * 1024;   // 64 MiB FP16 weight dequant scratch (fits attn_q un-sliced)
// M6 (§357): the lookups route through hydragen::hg_env - HG_* first, HYDRAGEN_V2_* / STRATA_* still
// resolve with a one-time deprecation warning.  The resolution rules are the shipped ones exactly.
inline bool pf_env_on(const char* n, bool d) {
    const char* v = hg_env(n);
    return v ? (v[0] != '0') : d;
}
inline int64_t pf_env_i64(const char* n, int64_t d) {
    const char* v = hg_env(n);
    return v ? std::atoll(v) : d;
}
// §334-C1: Strata's own fused prompt expert kernels (strata_pf_own: src/prefill/moe_fused_iq.cu, #136).  Default ON
// since the Step 3b merge ruling (Architect, ledger da2d58bd): HG_PF_FUSED=0 is the clean revert and sets no
// override, so every fused reader falls back to the environment and the shipped path is the f16 grouped GEMM again -
// proven byte-identical to the pre-fused tree (md5 ed2b909505fa25799c8ed143885a8160 on the deterministic temp=0
// harness).  With the override set, an unset STRATA_PF_FUSED reads as kPfFusedKernelsOnly and all 48 layers take the
// fused int8 path without a second variable.
inline bool pf_fused_on() {
    static const bool on = [] {
        if (!pf_env_on("HG_PF_FUSED", true)) return false;
        strata::prefill::pf_fused_override().store(strata::prefill::kPfFusedKernelsOnly);
        return true;
    }();
    return on;
}
// §334-C1 Step 2: the frozen engine's own rule for which layers may run on the fused native kernels
// (prefill.cpp:5365-5370): a Hadamard-folded layer only qualifies at block 128 on the trellis type pairs, whose
// types native_supported() answers for only with STRATA_PF_FUSED_TQ=1.  Every other folded layer keeps the staged
// path, so the fused arm must not take it either.
inline bool pf_is_q36_fused(const sk::cpu::NativeFmt& f) {
    return f.n_embd == strata::prefill::fused_q36::kQ36Embd && f.n_ff == strata::prefill::fused_q36::kQ36FF;
}
inline bool pf_fused_layer_ok(const sk::cpu::NativeFmt& f) {
    if (f.n_embd == strata::prefill::fused::kMoeEmbd && f.n_ff == strata::prefill::fused::kMoeFF) {
        if (!strata::prefill::fused::native_supported(f.gu_type, f.d_type)) return false;
        if (!f.had_gu && !f.had_d) return true;
        return f.had_block == 128 &&
               ((f.gu_type == 145 && f.d_type == 146) || (f.gu_type == 144 && f.d_type == 144));
    }
    if (pf_is_q36_fused(f)) {
        if (f.had_gu || f.had_d) return false;
        return strata::prefill::fused_q36::native_supported_ext(f.gu_type, f.d_type);
    }
    return false;
}
// The fused arm's buffers.  File-scope rather than Pf members because this line's file ownership is
// bulk_prefill.cpp plus the CMake wiring - composition.hpp is not in it.  bulk_free_buffers() releases them.
void* pf_fused_xa = nullptr;        // act_bytes(pf_rows_, n_embd): the layer input as int8, natural order
void* pf_fused_ha = nullptr;        // act_bytes(pf_wave_entries_, n_ff): the SwiGLU image as int8
void* pf_fused_scratch = nullptr;   // group_bytes(pf_wave_entries_, pf_wave_): the fused group tables
bool pf_fused_all_ = false;         // every layer fused-covered: the FP16 FFN trio is not allocated
int64_t pf_fused_waves_ = 0;        // waves that ran experts_native (probe counter)
int64_t pf_fused_layers_ = 0;       // layers that took the fused path (probe counter)
// §334-C1 Step 3: the zero-host-sync fused arm (prefill.cpp:5429-5499 ported).  The wave loop's per-layer plan is
// replaced by a cross-layer blob stream on p.copy_stream plus fused::group() on the GPU, so the router readback,
// the host counting sort and the plan upload leave the 48-layer loop entirely.  HG_PF_FUSED_WAVE=1 keeps
// the Step 2 arm (fused launches inside the wave loop) for A/B against it.
bool pf_fused_ring_ = false;        // this pass takes the Step 3 arm
int pf_fring_slots_ = 0;            // the cross-layer ring's slots (HG_PF_FRING, default 512)
// §334-C1 Step 3b lever (c) (Architect ruling, ledger 8e5830b6): the ring streams the whole 48 x 512 blob set per
// chunk whatever the row count, so its H2D per token is (48 x 512 x blob) / rows - 8 MB/tok at 7,168 rows but 38
// MB/tok at 1,024, and a short prompt measured SLOWER than the OFF path (33.5 s vs 30.6 s on the temp=0 harness).
// Below this row count a pass dispatches to the Step 2 routed-only fused wave arm instead, which streams only the
// experts a wave actually routes.  The threshold is the crossover the Step 3b sweep measures; 0 keeps the ring on
// every pass so the sweep can price it.
int64_t pf_fused_min_rows_ = 0;     // HG_PF_FUSED_MIN_ROWS
void* pf_fused_slot = nullptr;      // [pf_rows_ * K] int32: fused::group's pair -> dm row map
void* pf_fused_src = nullptr;       // [pf_rows_ * K] int32: fused::group's dm row -> token map
void* pf_fring = nullptr;           // pf_fring_slots_ x pf_slot_bytes_: the cross-layer blob ring
uint8_t* pf_hring = nullptr;        // 2 x pf_fring_slots_ blobs of PINNED host staging (unregistered source ranges)
bool pf_f_free_copy_ = false;       // PROBE-only diagnostic: issue the ring's copies with no give-back wait
cudaEvent_t* pf_f_ev_copy = nullptr;  // [pf_fring_slots_]: a slot's H2D has landed
cudaEvent_t* pf_f_ev_calc = nullptr;  // [pf_fring_slots_]: a slot's batch has been consumed
int32_t* pf_h_ids[4] = {};          // pinned router readbacks, one layer of slack each
cudaEvent_t pf_ev_pub[4] = {};      // ... and their events
std::vector<int32_t> pf_f_seq;          // the pass's streamed (layer * NE + expert), layer-major then expert order
std::vector<int32_t> pf_f_seq_start;    // [n_layers + 1]: seq index where each layer's blobs start
int64_t pf_f_streamed_ = 0, pf_f_launches_ = 0, pf_f_resident_ = 0, pf_f_staged_ = 0;   // probe counters
// (staged = the blob's source range is not registered, so it was memcpy'd into the pinned host ring first)
// §335-P2A: launch-storm batching (Architect ruling, dev ledger).  Strictly opt-in per #4402: with
// HG_PF_BATCH unset the pass runs the per-block scatter loop and the per-token PLE block exactly
// as they ran at e50b770a.  The one buffer the ON path adds is the batched PLE block's gate scalars.
bool pf_batch_ = false;             // HG_PF_BATCH, read at bulk_open
bool pf_batch_scatter_ = false;     // PF_BATCH and the scatter family's sub-flag (default on within ON)
bool pf_batch_ple_ = false;         // PF_BATCH and the PLE family's sub-flag (default on within ON)
float* pf_ple_gate = nullptr;       // [pf_rows_ * NG_HC] floats: gate[t * hc + c] for the batched PLE block
// §335-P2B(a): ONE persistent pinned host ring, shared by both arms.  The wave arm's ring
// (pf_ring_slots_ x pf_slot_bytes_ = 298.2 MiB) and the fused arm's staging twin (2 x pf_fring_slots_ x
// pf_slot_bytes_ = 1,192.8 MiB) were allocated and released on every bulk_open/bulk_close pair: 7,753 MB of pinned
// host churn over the 20 pairs of the f335m1 board, at the 2.31 GB/s cudaMallocHost rate this box measures
// (516.7 ms for one 1,192.8 MB call) - 2.85-3.36 s of the 12.355 s open+close total.  The geometry is constant
// across turns, so the buffer is pinned once at the largest size any open asks for and reused.  Host RAM only:
// nothing about the card's footprint changes.  Default ON since the §335-P2B-1 gates - HG_PF_PINRING=0
// keeps the shipped per-open allocation byte-identical to a2a14431.
bool pf_pinring_ = false;              // HG_PF_PINRING (default 1, resolved at every bulk_open)
bool pf_pinring_banner_ = false;       // the resolved value is printed once, stderr only
uint8_t* pf_pin_ring_ = nullptr;       // the shared pinned buffer
size_t pf_pin_ring_bytes_ = 0;         // what it currently holds
// Grow-on-demand: an open that needs more than the current buffer replaces it.  Nothing is in flight at
// bulk_alloc time, so replacing it here is safe.  Null only when the pin itself failed.
inline uint8_t* pf_pin_ring_get(size_t need, std::string& err) {
    if (pf_pin_ring_bytes_ >= need) return pf_pin_ring_;
    if (pf_pin_ring_) { cudaFreeHost(pf_pin_ring_); pf_pin_ring_ = nullptr; pf_pin_ring_bytes_ = 0; }
    if (cudaHostAlloc((void**) &pf_pin_ring_, need, cudaHostAllocDefault) != cudaSuccess) {
        pf_pin_ring_ = nullptr;
        (void) cudaGetLastError();
        err = "bulk: the shared pinned ring failed";
        return nullptr;
    }
    pf_pin_ring_bytes_ = need;
    std::fprintf(stderr, "bulk: shared pinned ring (§335-P2B): %zu MiB pinned once for every pass\n", need >> 20);
    return pf_pin_ring_;
}
// The ruling frees the ring on CompositionHook::close; composition.cpp is outside this line's authorized files, so
// the release sits here instead.  The CUDA context reclaims pinned host memory at teardown either way - this only
// makes the release explicit and ordered ahead of it.
struct PfPinRingExit {
    ~PfPinRingExit() { if (pf_pin_ring_) { cudaFreeHost(pf_pin_ring_); pf_pin_ring_ = nullptr; pf_pin_ring_bytes_ = 0; } }
};
PfPinRingExit pf_pin_ring_exit_;
// §406(d): a lazy persistent pool for the DISJOINT unpinned host copies of the fused ring's issue pass.  A run
// of consecutive unpinned entries copies into its own pf_hring slot (slot = k % 2*ring, so a run shorter than
// the ring is pairwise disjoint), and each entry's ev_calc give-back wait has already run before its copy is
// submitted - the same ordering the shipped serial loop imposes per iteration.  An arena source pins every
// blob, so arena never submits: it spawns 0 threads and allocates 0 B.  blob_parts() is a const read of the
// mapping (thread-safe); its np==0 fallback goes through blob_stable(), which takes its own mutex.
struct PfCopyPool {
    struct Job { sc::ExpertSource* src; int64_t l, e; uint8_t* dst; uint64_t nb; };
    static constexpr int kMaxT = 8, kMaxJobs = 8;
    std::thread th[kMaxT];
    int nt = 0;
    std::mutex mu;
    std::condition_variable work_cv, done_cv;
    Job jobs[kMaxJobs];
    int njobs = 0, next = 0, ndone = 0;
    bool busy = false, quit = false;
    int capacity() { ensure(); return nt; }
    void ensure() {
        if (nt > 0 || quit) return;
        unsigned hc = std::thread::hardware_concurrency();
        nt = std::max(4, std::min(kMaxT, hc > 0 ? (int) hc / 2 : 4));   // 4-8 threads on any serving box
        for (int i = 0; i < nt; ++i) th[i] = std::thread([this] { worker(); });
    }
    void worker() {
        for (;;) {
            int j = -1;
            {
                std::unique_lock<std::mutex> lk(mu);
                work_cv.wait(lk, [this] { return quit || (busy && next < njobs); });
                if (quit) return;
                if (busy && next < njobs) j = next++;
            }
            if (j < 0) continue;
            const Job& jb = jobs[j];
            sc::BlobPart parts[3];
            const int np = jb.src->blob_parts(jb.l, jb.e, parts);
            if (np > 0) {
                for (int i = 0; i < np; ++i) std::memcpy(jb.dst + parts[i].at, parts[i].p, (size_t) parts[i].n);
            } else {
                const uint8_t* b = jb.src->blob_stable(jb.l, jb.e);
                if (b != nullptr) std::memcpy(jb.dst, b, (size_t) jb.nb);
            }
            { std::lock_guard<std::mutex> lk(mu); ++ndone; }
            done_cv.notify_all();
        }
    }
    bool add(const Job& jb) {
        if (njobs >= kMaxJobs) return false;
        jobs[njobs++] = jb;
        return true;
    }
    // Submit the collected run and wait for every copy.  The wait is the fork-join point: the H2D issue for
    // the run's entries follows immediately, ordered on the copy stream exactly as the serial loop ordered it.
    void join() {
        if (njobs == 0) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            busy = true; next = 0; ndone = 0;
        }
        work_cv.notify_all();
        {
            std::unique_lock<std::mutex> lk(mu);
            done_cv.wait(lk, [this] { return ndone >= njobs; });
            busy = false;
        }
        njobs = 0;
    }
    ~PfCopyPool() {
        { std::lock_guard<std::mutex> lk(mu); quit = true; }
        work_cv.notify_all();
        for (int i = 0; i < nt; ++i) if (th[i].joinable()) th[i].join();
    }
};
PfCopyPool pf_copy_pool_;
// The fused coverage test, factored out of bulk_alloc so bulk_open can price the arm's buffers before it decides
// how much of the expert tier to release (the dispatch: "bulk_open() dynamic tier release must budget p.dm + ring").
inline bool pf_fused_covered_all() {
    if (!pf_fused_on()) return false;
    const sk::cpu::ExpertLayout& xl = sk::cpu::expert_layout();
    if (!xl.native || xl.n_layers <= 0 || (int64_t) xl.fmt.size() < xl.n_layers) return false;
    for (int64_t l = 0; l < xl.n_layers; ++l)
        if (!pf_fused_layer_ok(xl.fmt[(size_t) l])) return false;
    return true;
}
// gather_f32_rows lives in pf_ffn.cu; declared here rather than in pf_ffn.hpp, which is outside this line's files.
// §335-P2A: the two batched entries the launch-storm arm calls, same arrangement.
}  // namespace
namespace v2ffn {
void gather_f32_rows(const float* src, const int32_t* src_row, float* dst, int64_t rows, int width, cudaStream_t s);
bool ple_postops_batch(float* key_proj, float* hidden, const float* val_proj, float* hist,
                       const float* norm_key, const float* norm_query, const float* norm_conv,
                       const uint16_t* conv_w, float* gate_scratch, int n_tok, int n_cols, int hc,
                       int kern, int history, int dil, float eps, cudaStream_t s);
}
namespace v2k {
bool idx_scatter_batch_f16(const uint16_t* dense, uint16_t* arena, const int32_t* page_table,
                           int b_first, int n_b, int idx_dim, int rows_per_page, cudaStream_t s);
}
namespace {
inline bool pf_dequant_f16_ok(int ty, int64_t cols) {
    if (cols <= 0) return false;
    if (ty == 16 || ty == 17 || ty == 18 || ty == 21 || ty == 22 || ty == 29)
        return (cols % 256 == 0) && sk::iq_row_bytes(ty, (int) cols) > 0;
    if (!sk::dequant_bf16_supported(ty)) return false;
    if (ty == 11 || ty == 12 || ty == 13 || ty == 14 || ty == 23) return cols % 256 == 0;
    if (ty == 42) return cols % 64 == 0;
    return cols % 32 == 0;
}
}  // namespace

// ------------------------------------------------------------------ §349 M3-3 P3: the open headroom law ---------
//
// The 348 boards banked the shape of the failure this section closes.  Every `iq_embed_rows: out of memory`
// death in the flood arms sits directly behind a `bulk: prompt pass open ... free 505 MiB of 12150 MiB,
// tier_released 1, tier_borrowed 0` line (ms01 /var/tmp/opt348/logs/strata-g348r6-ovl-calib-fix.log: 3 OOMs,
// 4 `engine started:` lines, 0 `v2 serve admit:` census lines - a dead-before-census arm leaves no census, so
// the refuse counters of that round are unrecoverable).  The release path's cudaMallocs land the card at
// ~505 MiB free whatever the boot tier (6394 and 4300 both read 505), the KV page claims and iq_embed_rows
// then exhaust what is left, and the engine dies mid-pass.  The pass asks for room BEFORE it starts.
//
// These are free functions rather than members so the unit test grades the SHIPPED predicate instead of a
// shadow: bulk_prefill.cpp's fit loop and hydragen_v2_serve.cpp's per-slot path both call them, and
// hydragen_v2_core_test.cpp links this TU (§348's precedent for V2Admit).

/// The knob: the free MiB the pass requires at open.  0 disables the guard; the shipped default is 512.
int64_t v2_bulk_min_free_mib() {
    const char* e = hg_env("HG_BULK_MIN_FREE_MIB");
    return e ? std::atoll(e) : 512;
}

/// What the fit loop does with a measured free figure: 0 = take this chunk, 1 = retry narrower,
/// 2 = refuse with a structured OVERLOADED.  The narrowest chunk (256 rows) is bounded by the hard 384 MiB
/// floor: at or above it the pass runs narrow, below it the card is already spoken for and the request is
/// refused instead of started.
int v2_bulk_open_headroom_action(int64_t free_mib, int64_t min_free_mib, int64_t tried_rows) {
    if (min_free_mib <= 0) return 0;
    if (free_mib >= min_free_mib) return 0;
    if (tried_rows > 256) return 1;
    return free_mib >= 384 ? 0 : 2;
}

/// The PF_BORROW want_open fit ladder (§347 r6/r7 law, now shared by run_coalesce_wave and
/// run_bulk_prefill_slot): a wide open is narrowed only while the mapped tier is under 4256 MiB, so a tier
/// that can fund the pass keeps the shipped 7168-row chunk and the coal C4 arm keeps its shipped shape.
int64_t v2_pf_borrow_want_open(int64_t want_open, int64_t tier_bytes) {
    if (want_open <= 4096 || tier_bytes >= (4256ll << 20)) return want_open;
    if (tier_bytes >= (3600ll << 20)) return 5120;
    if (tier_bytes >= (3100ll << 20)) return 4096;
    return 3584;
}

/// The pre-KV-chunk headroom predicate (§349 P3b): a chunk about to claim its pages must leave the card the
/// chunk's own KV plus the 384 MiB the pass's kernels run in.  Solo is never refused (the §348 law).
bool v2_bulk_kv_chunk_trip(int64_t active_non_hold, int64_t free_mib, int64_t chunk_kv_mib) {
    return active_non_hold >= 2 && free_mib < chunk_kv_mib + 384;
}

// §472 fix 3: the SIO restore pre-checks' pure predicates (declared in hydragen_v2_serve.cpp and graded by
// the [m9s sio_prechecks] unit).  A 12 GB card must not take a VRAM-only restore of a boundary larger than
// HG_BASINKV_SPILL_AFTER (the hybrid BasinKV restore that owns that case is M9-B), and the restore must be
// fundable from the parked pool while leaving >= 512 MiB of driver headroom.
bool v2_total_is_12gib(size_t total_b) {
    return total_b >= (12ull << 30) && total_b < (13ull << 30);
}

bool v2_sio_restore_fundable_bytes(int64_t need_bytes, int64_t pool_free_bytes, int64_t driver_free_mib) {
    if (pool_free_bytes < need_bytes) return false;
    const int64_t need_mib = (need_bytes + (1 << 20) - 1) >> 20;
    return driver_free_mib >= need_mib + 512;
}

/// The shipped --prefill-chunk default (§472 fix 1): 7,168 prompt rows per bulk pass.  An explicit
/// --prefill-chunk N overrides it verbatim (serve.cpp parses the flag into Options::prefill_chunk), so this is
/// only the omitted-flag default.
int64_t v2_default_prefill_chunk() { return 7168; }

/// The --batch auto admission floor (§472 fix 2): a 12 GB boot tier keeps 68% of it under a 4,352 MiB funds
/// floor and a boot-512 cap - 4,352 MiB on the 6,394 MiB boot the boards run, not the old 75% figure
/// (4,795 MiB) that shrank the decode path by ~440 MiB and pushed the C4 flood into refusals.  Boots above
/// 7,680 MiB keep 75%: the larger cards have the headroom the old law was written for.  An explicit
/// HG_ADMIT_MIN_TIER_MIB wins verbatim (v2_auto_admit_floor).
int64_t v2_auto_admit_min_tier_mib(int64_t boot_tier_mib) {
    if (boot_tier_mib <= 0) return 0;
    if (boot_tier_mib > 7680)
        return std::min(boot_tier_mib - 512, std::max<int64_t>(4352, boot_tier_mib * 75 / 100));
    const int64_t floor = std::max<int64_t>(4352, boot_tier_mib * 68 / 100);
    return std::min(boot_tier_mib - 512, floor);
}

/// The precedence rule the --batch auto boot runs: an explicit HG_ADMIT_MIN_TIER_MIB always wins
/// (including an explicit 0, which means "floor off, on purpose"); only an UNSET knob lets auto calibrate.
int64_t v2_auto_admit_floor(int64_t boot_tier_mib, int64_t env_mib, bool env_set) {
    return env_set ? env_mib : v2_auto_admit_min_tier_mib(boot_tier_mib);
}

/// v0.2.1 F4a: under `--batch auto`, scale `--prefix-cache-entries` up to at least `max(16, batch_slots)`
/// so C=16 active sessions do not self-evict each other's checkpoints.  An explicit CLI flag or
/// `HG_PREFIX_ENTRIES` env var always wins verbatim, and fixed numeric `--batch N` keeps `cur` untouched.
int64_t v2_auto_prefix_entries(int64_t cur, int64_t batch_slots, bool batch_auto, bool explicit_set) {
    if (explicit_set || !batch_auto) return cur;
    return std::max(cur, std::max<int64_t>(16, batch_slots));
}

/// v0.4.0 M13-B: the prefill wave's SM-reserve row cap.  A bulk wave that claims every SM of the device is a
/// tenant that keeps a greatest-priority decode stream (HG_DECODE_STREAM_PRIO, M13-B) waiting for SMs it has
/// already been promised.  Reserving `sm_reserve` of `sm_total` SMs for decode bounds the wave's rows to the
/// fraction of the device it may actually use: `chunk_rows * (sm_total - sm_reserve) / sm_total`, rounded DOWN
/// to a 256-row page multiple (the narrowest chunk the fit loop will take, see v2_bulk_open_headroom_action)
/// and floored at that same 256 rows, so a wave never narrows itself into a fraction of a page block.
/// `n_decoders <= 0` means nothing is decoding beside the wave, `sm_reserve <= 0` means nothing is reserved,
/// and `sm_total <= sm_reserve` means the reserve covers the whole device: all three leave `chunk_rows`
/// untouched, which is the shipped shape.  A chunk already narrower than one page block is out of the fit
/// loop's contract and is likewise left untouched: a cap may not widen the wave it is capping.  Pure by law -
/// no environment read, no CUDA call - so the unit suite grades the shipped predicate; `HG_PF_SM_RESERVE`
/// (default 0) is the caller's to read.
int64_t v2_pf_sm_reserve_cap_rows(int64_t chunk_rows, int sm_total, int sm_reserve, int n_decoders) {
    const int64_t kPageRows = 256;                       // the fit loop's narrowest chunk, in rows
    if (chunk_rows < kPageRows || n_decoders <= 0 || sm_reserve <= 0 || sm_total <= sm_reserve)
        return chunk_rows;                               // out of contract or nothing reserved: untouched
    int64_t rows = chunk_rows * (int64_t) (sm_total - sm_reserve) / (int64_t) sm_total;
    rows = rows / kPageRows * kPageRows;                 // round DOWN to a page multiple
    if (rows < kPageRows) rows = kPageRows;              // the floor: never less than one page block
    return rows;
}

// ------------------------------------------------------------------ v0.4.0 M13-A Lane 2: the QaSplit time share ----
//
// A bulk pass and a decode window are two tenants of one device, and the shipped loop lets the bulk tenant run a
// whole 7168-row chunk before the decode tenant gets another tick.  The measurement that shaped this section is
// the M13-A interleave board: a 12-stream flood with three long prompts in it kept its aggregate prompt rate but
// lost decode smoothness, because one chunk is 4-8 window times long.  Slicing the chunk and handing the device
// back between slices recovers the decode side, and the question the serve loop then has to answer every tick is
// the one these three functions answer: HOW MUCH of the device's time the decode tenant is owed (QaSplit's
// target share), whether THIS tick belongs to the decode tenant, and how many tokens one slice of the prefill
// tenant may carry.  All three are pure - no environment read, no CUDA call - so the unit suite grades the
// arithmetic the serve loop actually runs, exactly as v2_pf_sm_reserve_cap_rows does above.
//
// The knobs (HG_PREFILL_INTERLEAVE default OFF, HG_QASPLIT_SMIN default 0.25, HG_INTERLEAVE_CHUNK_TOKENS
// default 1536) belong to the caller: an OFF lever never reaches these functions, and every untouched posture
// inside them returns the shipped figure.

/// The decode tenant's owed share of the device's time.  With `n_decoders` streams decoding beside
/// `n_prefillers` bulk slots the fair share is the count ratio `n_dec / (n_dec + n_pre)`, and `s_min` is the
/// floor the operator refuses to go under: the share is `max(s_min, ratio)`, clamped into [0.05, 0.95] so a
/// degenerate count cannot starve either tenant.  `n_decoders <= 0` means nobody is decoding - the share is 0,
/// which is the shipped posture (the loop never asks the question).  `n_prefillers <= 0` means nothing is
/// prefiling: the whole device is the decode tenant's, which is likewise what the shipped loop does.
double v2_qasplit_target_share(int n_decoders, int n_prefillers, double s_min) {
    if (n_decoders <= 0) return 0.0;
    if (n_prefillers <= 0) return 1.0;
    const double dec = (double) n_decoders, pre = (double) n_prefillers;
    const double ratio = dec / (dec + pre);
    const double want = s_min > ratio ? s_min : ratio;
    return want < 0.05 ? 0.05 : (want > 0.95 ? 0.95 : want);
}

/// Is THIS tick the decode tenant's?  The tenant's measured share is what its own work has been taking of the
/// device's time - `ewma_decode_ms / (ewma_decode_ms + ewma_prefill_ms)` over the ticks so far - and it decodes
/// whenever that measured share has fallen under what it is owed.  Nothing decoding answers false (no rows to
/// run); nothing prefilling answers true (no chunk waiting).  `just_ran_bulk` answers true unconditionally: it
/// is the alternation guard - a slot that just finished a slice has already had the device, so the next tick is
/// the decode tenant's by law rather than by measurement, and no EWMA tuning can starve a decode stream behind a
/// slice that keeps winning.  A pair of EWMA figures under 1e-3 ms is a division hazard, not a measurement: the
/// denominator floor makes the ratio 0, which is under any target, so an unmeasured engine decodes first.
bool v2_qasplit_should_decode(int n_decoders, int n_prefillers, double ewma_decode_ms, double ewma_prefill_ms,
                              double s_min, bool just_ran_bulk) {
    if (n_decoders <= 0) return false;
    if (n_prefillers <= 0) return true;
    if (just_ran_bulk) return true;
    const double dec = ewma_decode_ms > 0.0 ? ewma_decode_ms : 0.0;
    const double pre = ewma_prefill_ms > 0.0 ? ewma_prefill_ms : 0.0;
    const double denom = dec + pre < 1e-3 ? 1e-3 : dec + pre;
    return (dec / denom) < v2_qasplit_target_share(n_decoders, n_prefillers, s_min);
}

/// How many tokens one interleave slice of a bulk chunk carries.  `prefill_chunk` is the shipped chunk the wave
/// already sized (page-multiple, bounded by the fit loop); `env_slice_tokens` is HG_INTERLEAVE_CHUNK_TOKENS.
/// The slice is the requested width clamped into [256, prefill_chunk] - it may not be narrower than the
/// narrowest chunk the pass will run, and a slice may not be wider than the chunk it is a slice of - and then
/// rounded DOWN to a whole page block, because a slice boundary is a seal boundary and a seal only closes a
/// whole page (`r.pos % E.geo.page_tokens == 0` is the bulk-eligibility predicate's own page law).  A width that
/// rounds below one page block takes one page block, and if the shipped chunk is itself narrower than a page
/// block the chunk is out of the slicing contract and stays untouched: the law slices a chunk, never widens or
/// rebuilds one.  `n_decoders <= 0` is the OFF posture - nothing is decoding beside the pass, so the shipped
/// chunk stands; a non-positive requested width means "do not slice" and likewise returns `prefill_chunk`.
int64_t v2_interleave_slice_tokens(int64_t prefill_chunk, int64_t env_slice_tokens, int64_t page_tokens,
                                   int n_decoders) {
    if (n_decoders <= 0 || prefill_chunk <= 0 || page_tokens <= 0 || env_slice_tokens <= 0)
        return prefill_chunk;                              // OFF posture, or nothing to slice
    int64_t want = env_slice_tokens;
    if (want < 256) want = 256;                            // the narrowest chunk the pass runs
    if (want > prefill_chunk) want = prefill_chunk;        // a slice is not wider than its chunk
    want = want / page_tokens * page_tokens;               // round DOWN to a whole page block
    if (want < page_tokens) want = page_tokens;            // never a fraction of a page
    if (want > prefill_chunk) return prefill_chunk;        // the chunk itself is under one page block
    return want;
}

// v0.4.0 M13 Lane 2c: what width the boot should ASK that per-tick clamp for, resolved from the model's own
// expert residency instead of from a constant.  The Phase 2 A/B settled why this cannot be one number: on a
// host-streaming MoE - 4,032 of 24,576 routed expert slots resident here, 16.4% - one 1,536-token slice draws
// 1,536 x top-8 = 12,288 expert selections per layer, which touches essentially every cold expert
// (1 - (511/512)^12288 ~ 100%) and so pays the full PCIe cold-expert sweep once PER SLICE.  Measured on the
// frozen binary: 24 bulk chunks at 7.61 MB of H2D per prefill token against 48-54 chunks at 14.46-16.30
// MB/token, +114% PCIe amplification, and a slower prefill than the posture that never sliced.  A dense model
// (no routed experts at all) and a MoE whose routed experts are essentially all in VRAM (>= 85% resident) pay
// no such sweep; there the fine 1,536-token width is pure compute and buys the tightest decode windows.
// So the law is residency-aware: an explicit operator width wins; else dense or >= 85% resident slices fine,
// and a host-streaming MoE slices at the chunk boundary, which still opens a QaSplit decode window between
// every prefill_chunk and amplifies PCIe by exactly nothing.  Pure CPU, no environment read - the serve boot
// resolves it once and the [m13 qasplit_interleave] unit grades this same definition.
int64_t v2_resolve_interleave_slice_tokens(int64_t env_slice_tokens, bool env_set, int64_t prefill_chunk,
                                           int64_t vram_expert_slots, int64_t total_routed_experts) {
    if (env_set && env_slice_tokens > 0) return env_slice_tokens;   // an explicit HG_INTERLEAVE_CHUNK_TOKENS wins
    const int64_t chunk = prefill_chunk > 0 ? prefill_chunk : 7168; // the shipped chunk, if none was configured
    if (total_routed_experts <= 0) return 1536;                     // dense: there is no expert sweep to amplify
    if (vram_expert_slots >= 0 && vram_expert_slots * 100 >= total_routed_experts * 85)
        return 1536;                                                // >= 85% resident: sub-chunk slicing is free
    return chunk;                                                   // host-streaming MoE: chunk-boundary slicing
}

// Burst-time-budgeted interleave slice computation (model-agnostic, measured EWMAs + TPOT).
// Uses true per-window decode ms EWMA (win_ms_ewma) and true per-row bulk prefill ms/token EWMA
// (pre_ms_per_tok_ewma) rather than decaying time-share accumulators.  Cold concurrent slices seed
// at 1,024 tokens so active decoders never stall for a full chunk pass.
int64_t v2_compute_auto_interleave_slice_tokens(int64_t env_slice_tokens, bool env_set,
                                                int64_t prefill_chunk, int64_t page_tokens,
                                                int n_decoders, double win_ms_ewma,
                                                double pre_ms_per_tok_ewma, double target_tpot_ms,
                                                int64_t vram_expert_slots,
                                                int64_t total_routed_experts) {
    if (env_set && env_slice_tokens > 0) return env_slice_tokens;
    const int64_t chunk = prefill_chunk > 0 ? prefill_chunk : 7168;
    const int64_t pt = page_tokens > 0 ? page_tokens : 64;
    if (n_decoders <= 0) return chunk;
    const double live_tpot = (win_ms_ewma > 0.0) ? (win_ms_ewma / (double) n_decoders) : 25.0;
    const double sla_tpot = (target_tpot_ms > 0.0) ? target_tpot_ms : 40.0;
    const bool host_streaming =
        (vram_expert_slots > 0 && total_routed_experts > 0 && vram_expert_slots < total_routed_experts);
    const double base_burst_ms = host_streaming ? 2200.0 : 280.0;
    const double min_burst_ms = host_streaming ? 1100.0 : 140.0;
    const double eff_burst_ms = (live_tpot > 0.875 * sla_tpot)
        ? std::clamp(base_burst_ms * (0.875 * sla_tpot) / live_tpot, min_burst_ms, base_burst_ms)
        : base_burst_ms;
    const int64_t cold_seed = std::min<int64_t>(chunk, host_streaming ? 2048 : 1024);
    if (pre_ms_per_tok_ewma <= 0.0) {
        return std::min<int64_t>(chunk, std::max<int64_t>(pt, (cold_seed / pt) * pt));
    }
    int64_t want = (int64_t) (eff_burst_ms / std::max(0.02, pre_ms_per_tok_ewma));
    const int64_t lo = std::min<int64_t>(chunk, std::max<int64_t>(host_streaming ? 2048 : 512, pt));
    const int64_t hi = std::min<int64_t>(chunk, host_streaming ? 4096 : 2048);
    want = std::clamp(want, lo, hi);
    want = (want / pt) * pt;
    const int64_t min_aligned = std::min<int64_t>(chunk, pt);
    if (want < min_aligned) want = min_aligned;
    return std::min<int64_t>(want, chunk);
}

/// v0.2.1 F5: stage one QSA layer's BasinKV host-spilled pages into an existing idle VRAM scratch region
/// (0 extra cudaMalloc) and build a remapped granule page_table into a caller-owned PINNED host slice
/// `pinned_pt_host[0..n_granules-1]` for genuinely non-blocking cudaMemcpyAsync.
/// Returns true and updates `pools` when staging fits in `slack_bytes` and `pinned_pt_host` is valid;
/// returns false (leaving `pools` untouched, graceful fallback to PCIe HOST=true reads) otherwise.
bool v2_stage_basin_layer_qsa(const BasinKvHostArena& basin, const PagedKvPool& kv, int qsa_i, int64_t n_qsa,
                              const std::vector<PageId>& pages_seen, const std::vector<int32_t>& host_slots,
                              int64_t n_granules, int64_t page_size, uint8_t* slack_base, int64_t slack_bytes,
                              int32_t* pinned_pt_host, int64_t pinned_pt_cap,
                              cudaStream_t s, sk::QsaAttnPools& pools) {
    if (!basin.on() || !slack_base || slack_bytes <= 0 || n_qsa <= 0 || page_size <= 0 || n_granules <= 0)
        return false;
    if (!pinned_pt_host || n_granules > pinned_pt_cap)
        return false;
    if (!pools.host_k_q || !pools.host_v_q || !pools.host_k_scale || !pools.host_v_scale)
        return false;
    const KvPageGeometry& geo = basin.geometry();
    if (qsa_i < 0 || qsa_i >= geo.n_qsa_layers) return false;
    const int64_t n_logical = (int64_t) pages_seen.size() / n_qsa;
    const int64_t gpp = geo.page_tokens / page_size;
    if (n_logical <= 0 || gpp <= 0 || n_logical * gpp > n_granules) return false;

    std::vector<int32_t> uniq;
    uniq.reserve(host_slots.size());
    for (int64_t i = 0; i < n_logical && i < (int64_t) host_slots.size(); ++i) {
        const int32_t h = host_slots[(size_t) i];
        if (h >= 0) {
            if (!basin.valid(h)) return false;
            uniq.push_back(h);
        }
    }
    if (uniq.empty()) return false;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

    const int64_t M = (int64_t) uniq.size();
    auto align256 = [](int64_t x) -> int64_t { return (x + 255ll) & ~255ll; };
    const int64_t sz_k  = M * geo.comp_stride[kCompK];
    const int64_t sz_v  = M * geo.comp_stride[kCompV];
    const int64_t sz_ks = M * geo.comp_stride[kCompKS];
    const int64_t sz_vs = M * geo.comp_stride[kCompVS];
    const int64_t sz_pt = n_granules * (int64_t) sizeof(int32_t);
    const int64_t off_k  = 0;
    const int64_t off_v  = off_k  + align256(sz_k);
    const int64_t off_ks = off_v  + align256(sz_v);
    const int64_t off_vs = off_ks + align256(sz_ks);
    const int64_t off_pt = off_vs + align256(sz_vs);
    const int64_t total_need = off_pt + align256(sz_pt);
    if (total_need > slack_bytes) return false;

    uint8_t* dst_k  = slack_base + off_k;
    uint8_t* dst_v  = slack_base + off_v;
    uint8_t* dst_ks = slack_base + off_ks;
    uint8_t* dst_vs = slack_base + off_vs;
    int32_t* dst_pt = (int32_t*) (slack_base + off_pt);

    const uint8_t* src_ptrs[4] = {
        (const uint8_t*) basin.host_base(qsa_i, kCompK),
        (const uint8_t*) basin.host_base(qsa_i, kCompV),
        (const uint8_t*) basin.host_base(qsa_i, kCompKS),
        (const uint8_t*) basin.host_base(qsa_i, kCompVS),
    };
    uint8_t* dst_ptrs[4] = { dst_k, dst_v, dst_ks, dst_vs };
    const int64_t strides[4] = {
        geo.comp_stride[kCompK], geo.comp_stride[kCompV],
        geo.comp_stride[kCompKS], geo.comp_stride[kCompVS],
    };
    for (int c = 0; c < 4; ++c) {
        if (!src_ptrs[c]) return false;
        int64_t idx = 0;
        while (idx < M) {
            int64_t run = 1;
            while (idx + run < M && uniq[(size_t) (idx + run)] == uniq[(size_t) idx] + (int32_t) run)
                ++run;
            const uint8_t* src = src_ptrs[c] + (size_t) uniq[(size_t) idx] * (size_t) strides[c];
            uint8_t* dst = dst_ptrs[c] + (size_t) idx * (size_t) strides[c];
            if (cudaMemcpyAsync(dst, src, (size_t) run * (size_t) strides[c],
                                cudaMemcpyHostToDevice, s) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            idx += run;
        }
    }

    std::fill_n(pinned_pt_host, (size_t) n_granules, -1);
    for (int64_t i = 0; i < n_logical; ++i) {
        const int32_t h = i < (int64_t) host_slots.size() ? host_slots[(size_t) i] : -1;
        if (h >= 0) {
            auto it = std::lower_bound(uniq.begin(), uniq.end(), h);
            const int32_t local_h = (int32_t) (it - uniq.begin());
            for (int64_t g = 0; g < gpp; ++g)
                pinned_pt_host[(size_t) i * (size_t) gpp + (size_t) g] =
                    -((local_h * (int32_t) gpp + (int32_t) g) + 2);
            continue;
        }
        const PageId pg = pages_seen[(size_t) i * (size_t) n_qsa + (size_t) qsa_i];
        if (pg == kNoPage) continue;
        const int32_t slot = (int32_t) kv.slot_local(pg);
        for (int64_t g = 0; g < gpp; ++g)
            pinned_pt_host[(size_t) i * (size_t) gpp + (size_t) g] = slot * (int32_t) gpp + (int32_t) g;
    }
    if (cudaMemcpyAsync(dst_pt, pinned_pt_host, (size_t) sz_pt, cudaMemcpyHostToDevice, s) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }

    pools.page_table   = dst_pt;
    pools.host_k_q     = (const int8_t*) dst_k;
    pools.host_v_q     = (const int8_t*) dst_v;
    pools.host_k_scale = (const uint16_t*) dst_ks;
    pools.host_v_scale = (const uint16_t*) dst_vs;
    return true;
}

// ------------------------------------------------------------------ open / allocation ------------------------------------------------------

bool CompositionHook::bulk_open(int64_t max_rows, std::string& err) {
    if (!open_) { err = "bulk_open: the hook is not open"; return false; }
    pf_dbg_ = pf_env_on("HG_PF_DEBUG", false);
    pf_probe_ = pf_env_on("HG_PF_PROBE", false);
    pf_stage_ = pf_env_on("HG_PF_STAGE", false);   // §328 B3: record-only stage spans
    pf_stage_basin_ = hg_v021_pf_stage_basin();    // v0.2.1 F5: stage BasinKV spilled pages into ST_QSA slack (default OFF)
    pf_alloc_census_ = pf_env_on("HG_PF_ALLOC", false);   // §329: per-buffer footprint census
    pf_skip_h2d_ = pf_probe_ && pf_env_on("HG_PF_SKIP_H2D", false);
    pf_skip_ffn_ = pf_probe_ && pf_env_on("HG_PF_SKIP_FFN", false);
    pf_skip_wave_ = pf_probe_ && pf_env_on("HG_PF_SKIP_WAVE", false);
    pf_i8_ = pf_env_on("HG_PF_I8", false);
    pf_wmma_ = pf_env_on("HG_PF_WMMA", true);
    pf_wmma_hits_ = pf_wmma_misses_ = 0;
    pf_f16ffn_ = pf_env_on("HG_PF_F16FFN", true);
    pf_f16_hits_ = pf_f16_misses_ = 0;
    if (const char* v = hg_env("HG_PF_WMMA_MIN")) pf_wmma_min_ = std::atoll(v);
    bool env_wave_entries = false;
    if (const char* v = hg_env("HG_PF_WAVE")) { const long long q = std::atoll(v); if (q > 0) pf_wave_ = q; }
    if (const char* v = hg_env("HG_PF_WAVE_ENTRIES")) {
        const long long q = std::atoll(v);
        if (q > 0) { pf_wave_entries_ = q; env_wave_entries = true; }
    }
    if (const char* v = hg_env("HG_PF_RING")) { const long long q = std::atoll(v); if (q > 0) pf_ring_slots_ = q; }
    if (const char* v = hg_env("HG_PF_PLAN_DEPTH")) {
        const long long q = std::atoll(v);
        if (q >= 1 && q <= 16) pf_plan_depth_ = (int) q;
    }
    if (const char* v = hg_env("HG_PF_RING_DEPTH")) {
        const long long q = std::atoll(v);
        if (q >= 1 && q <= 16) pf_ring_depth_ = (int) q;
    }
    // §335-P2B(a): the shared pinned host ring.  Default ON since the §335-P2B-1 gates (10/10 paired board at
    // f15e0af1, parity both shapes); HG_PF_PINRING=0 restores the per-open allocation byte-identically to
    // a2a14431.  The resolved value is printed once, stderr only.
    pf_pinring_ = pf_env_on("HG_PF_PINRING", true);
    if (pf_pinring_ && !pf_pinring_banner_) {
        pf_pinring_banner_ = true;
        std::fprintf(stderr, "bulk: pinned host ring (§335-P2B): HG_PF_PINRING=1 (pinned once, reused every pass)\n");
    }
    if (pf_ring_slots_ < pf_ring_depth_) pf_ring_slots_ = pf_ring_depth_;
    if (pf_wave_ > pf_ring_slots_ / pf_ring_depth_) pf_wave_ = pf_ring_slots_ / pf_ring_depth_;
    if (max_rows <= 0) {
        const char* v = hg_env("HG_PF_ROWS");
        max_rows = v ? std::atoll(v) : 7168;
    }
    if (pf_) {
        if (pf_rows_ >= max_rows) {
            if (res_owner_ && res_svc_.enabled()) res_svc_.reset_bulk_counts();
            return true;
        }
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

    // §335-P2A: the launch-storm batching flag, opt-in per #4402.  The banner prints the resolved value on
    // stderr every open, so a parity run can prove which arm produced the token stream it is hashing.
    pf_batch_ = pf_env_on("HG_PF_BATCH", true);
    // §335-P2A diagnostic: the two families can be switched independently WITHIN the ON arm (both
    // default to the PF_BATCH value, so the shipped ON posture is unchanged).  A parity run that
    // enables one family alone localizes a divergence without any further code change.
    pf_batch_scatter_ = pf_batch_ && pf_env_on("HG_PF_BATCH_SCATTER", true);
    pf_batch_ple_ = pf_batch_ && pf_env_on("HG_PF_BATCH_PLE", true);
    fprintf(stderr, "pf batch launch storm (§335-P2A): HG_PF_BATCH=%d scatter=%d ple=%d\n",
            pf_batch_ ? 1 : 0, pf_batch_scatter_ ? 1 : 0, pf_batch_ple_ ? 1 : 0);

    // §334-C1 Step 3: price the zero-host-sync fused arm's buffers BEFORE the tier release below decides how much
    // of the tier to keep, because they are large and the release is what funds them.  fused::group() groups the
    // whole layer on the GPU, so experts_native's products are in the layer's entry space rather than a wave's:
    // dm is rows*K*N floats (660.6 MiB at 7,168 rows on this geometry, against the wave loop's 151 MiB), ha is
    // act_bytes(rows*K, n_ff) (92.9 MiB against 21.2), slot/src add rows*K*8, and the cross-layer ring adds
    // pf_fring_slots_ * pf_slot_bytes_ (596 MiB at 256 slots, against the wave ring's 298).  Net +881 MiB at the
    // shipped geometry, which the tier keep has to give up; bulk_close restores the tier either way.
    // Lever (c) of the Step 3b ruling: the ring streams the whole 48 x 512 blob set per chunk whatever the row count,
    // so on short chunks it moves 35.98 MB/tok against the wave arm's 9.10 and loses.  Measured crossover on one
    // 4,096-token prompt (ring vs the Step 2 routed-only wave arm): 1,024 rows +48.0% worse, 2,048 +9.9%, 3,072 a wash,
    // 4,096 -3.3% better.  Default 1,024 (§336-B1 arm-3 promotion): the §334-C1 crossover was measured while the
    // fused ring competed with ~45 cudaMallocs for the tier's room; with the §336-B1 zero-copy tail borrow funding
    // the pass, the 3-arm board made the ring arm strictly dominant at every width (PRIME 1,859.4 tok/s, C4 wall
    // 138.0 s, gaps 12.82 pct, expert_rate 83.44), so chunks below 4,096 now take the ring too.
    const char* min_rows_env = hg_env("HG_PF_FUSED_MIN_ROWS");
    const bool min_rows_explicit = (min_rows_env != nullptr && min_rows_env[0] != '\0');
    const bool borrow_mode = pf_env_on("HG_PF_BORROW", true);
    // Restore the 1,024-row fused ring crossover; sized_fring below right-sizes the ring borrow
    // proportionally for chunks under 4,096 rows so concurrent slices stay on the fused ring.
    const int64_t default_min_rows = 1024;
    pf_fused_min_rows_ = min_rows_explicit ? std::atoll(min_rows_env) : default_min_rows;
    pf_fused_ring_ = pf_fused_covered_all() && !pf_env_on("HG_PF_FUSED_WAVE", false)
                     && max_rows >= pf_fused_min_rows_;
    if (pf_fused_covered_all() && !pf_fused_ring_ && pf_fused_min_rows_ > 0)
        fprintf(stderr, "pf fused arm: rows %lld below min_rows %lld - this pass takes the Step 2 wave arm\n",
                (long long) max_rows, (long long) pf_fused_min_rows_);
    const char* fring_env = hg_env("HG_PF_FRING");
    const bool fring_explicit = (fring_env != nullptr && fring_env[0] != '\0');
    const int64_t base_fring = fring_explicit ? std::atoll(fring_env) : 512;
    int64_t sized_fring = base_fring;
    if (!fring_explicit && borrow_mode && max_rows < 4096) {
        sized_fring = ((base_fring * std::max<int64_t>(256, max_rows)) + 4095) / 4096;
        sized_fring = (sized_fring + 31) & ~31LL;
    }
    pf_fring_slots_ = pf_fused_ring_
        ? (int) std::min<int64_t>(1024, std::max<int64_t>(32, sized_fring))
        : 0;
    pf_f_free_copy_ = pf_fring_slots_ > 0 && pf_probe_ && pf_env_on("HG_PF_FREECOPY", false);
    // §406(d): a non-arena host tier stages unpinned blobs through the fused ring's pinned twin; taking the
    // one-time cudaMallocHost here (grow-on-demand shared ring, 2 x ring x slot bytes) keeps it out of the
    // PRIME TTFT, where the lazy first-blob arm used to pay it.  An arena tier never stages: 0 B here.
    if (pf_fring_slots_ > 0 && pf_borrow_ && pf_hring == nullptr &&
        model_->host_expert_mode() != ModelCore::HostExpertMode::kArena) {
        std::string rerr;
        pf_hring = pf_pin_ring_get((size_t) (2 * pf_fring_slots_) * pf_slot_bytes_, rerr);
        if (pf_hring == nullptr) (void) cudaGetLastError();
    }
    int64_t pf_fused_extra = 0;
    if (pf_fring_slots_ > 0) {
        // A delta over the §329 census, which already prices the wave loop's dm/ha at wave-entry scale and the wave
        // ring: Step 3 replaces both.  The wave ring and its pinned host twin go unused when this arm runs, so they
        // come back as room.
        const sc::ModelGeometry& gg = model_->geometry();
        const int64_t rows_k = max_rows * (int64_t) topk_;
        const int64_t we = pf_wave_entries_;
        pf_fused_extra = (rows_k - we) * (int64_t) gg.n_embd * 4        // dm: wave rows -> layer entry rows
                       + (rows_k - we) * (int64_t) gg.n_ff * 9 / 8      // ha, same widening
                       + rows_k * 8                                     // slot + src
                       + (int64_t) (pf_fring_slots_ - pf_ring_slots_) * (int64_t) pf_slot_bytes_   // ring swap
                       + (8ll << 20);                                   // group tables and slack
    }

    // §336-B1 (2): the zero-copy tier borrow, decided BEFORE the §329 release below decides anything, because the
    // two are alternative fundings of the same footprint.  The release unmaps the tier (device sync + VMM unmap,
    // 148 ms open / 758 ms on the PRIME chunk) so ~45 cudaMallocs can find the pass's ~4 GiB beside it, then
    // bulk_close maps it back and refills every slot (143 ms / 359 ms PRIME).  The borrow takes the tier's own
    // tail instead: one device sync plus arithmetic at open, and at close no grow, no map, and a refill bounded
    // by the slots actually overwritten.  It needs the plan, so the plan is priced here at the requested width,
    // with the same wave-entry law the fit loop uses - the borrow line and the allocation agree to the byte.
    // HG_PF_BORROW=0 restores the shipped release + cudaMalloc path exactly.
    pf_borrow_ = pf_env_on("HG_PF_BORROW", true);
    if (!pf_borrow_banner_) {
        pf_borrow_banner_ = true;
        std::fprintf(stderr, "pf borrow tier tail (§336-B1): HG_PF_BORROW=%d "
                             "(scratch aliasing + zero-copy expert-tier tail + lazy pinned rings)\n",
                     pf_borrow_ ? 1 : 0);
        std::fflush(stderr);
    }
    // §325/§329 arithmetic, hoisted above the §336-B1 borrow decision so both fundings read one copy of the free
    // bytes, the §329 estimate and the keep ask.  The borrow does NOT reuse the release's keep line (amendment 1
    // below): it prices the tier against its own aliased plan.  Under HG_PF_BORROW=0 nothing between
    // here and the §329 block allocates anything, so the hoist cannot move a byte of the shipped path.
    size_t f_before = 0, t_total = 0;
    cudaMemGetInfo(&f_before, &t_total);
    const int64_t est_need = max_rows * 450000ll + pf_ring_slots_ * pf_slot_bytes_ + (450ll << 20) + pf_fused_extra;
    // §446 (M6-Win3): demand-aware tier-keep.  hg_env keeps the legacy HYDRAGEN_V2_/STRATA_ alias and its
    // one-time deprecation warning.  An explicit value (non-null, non-empty) wins VERBATIM - 0, 1200,
    // 4086, whatever the operator wrote (Gate 2 pinned parity rides 1200, the §325 full release rides 0).
    // Unset resolves through v2_auto_pf_tier_keep_mib: 4,086 MiB verbatim at or below an 8,192 MiB tier
    // (the 12 GB fleet, ms01's 6,394 MiB: byte-identical to the shipped pf_env_i64 default), and the
    // tier's own MiB above it (24 GB+ cards: the §336-B1 borrow then takes only the pass's footprint).
    // The one shipped edge this moves by ruling: HG_PF_TIER_KEEP_MIB="" read 0 (atoll of the empty
    // string) and now reads as unset - an empty value is the auto arm, the §446 rule.
    const char* keep_raw = hg_env("HG_PF_TIER_KEEP_MIB");
    const bool keep_env_set = keep_raw != nullptr && keep_raw[0] != '\0';
    const int64_t tier_bytes = (model_ && model_->experts().valid()) ? model_->experts().bytes() : 0;
    const int64_t keep_ask_mib =
        v2_auto_pf_tier_keep_mib(tier_bytes, keep_raw ? std::atoll(keep_raw) : 0, keep_env_set);
    std::fprintf(stderr, "bulk: tier keep ask (§329/§446): %lld MiB (%s; HG_PF_TIER_KEEP_MIB %s; tier %lld MiB) "
                         "(0 = the §325 full release)\n",
                 (long long) keep_ask_mib, keep_env_set ? "env verbatim" : "auto",
                 keep_raw ? keep_raw : "unset", (long long) (tier_bytes >> 20));
    const bool tier_release_arm =
        pf_env_on("HG_PF_TIER_RELEASE", true) && cfg_.use_hits &&
        model_->experts().valid() && model_->experts().segmented() &&
        model_->experts().mapped_bytes() > 0 &&
        (max_rows >= 2048 || (int64_t) f_before < est_need + (512ll << 20));

    pf_fused_printed_ = false;
    if (pf_borrow_ && !tier_released_ && !tier_borrowed_ && tier_release_arm) {
        pf_rows_ = max_rows;
        if (!env_wave_entries)
            pf_wave_entries_ = std::min<int64_t>(16384, std::max<int64_t>(2048, max_rows * 4));
        std::string perr;
        // §336-B1 amendment 1 (Architect ruling, 2026-12-08): the borrow keeps the tier against its OWN aliased
        // footprint, capped by the §329 keep ask.  The interim in f7f3c4ed (reuse the §329 release's un-aliased
        // room line) is REJECTED: it kept 1,333 of 3,792 slots where the aliased plan leaves 1,839 warm, and the
        // 506 warm slots it threw away are exactly the aliasing gain this item exists to buy - it also left no
        // room for FRING=512 on the ring arm.  keep_ask_mib == 0 is the §325 full release: keep_slots = 0, which
        // borrow_expert_tail() answers with clear_residency().  Parity is judged at a PINNED keep
        // (HG_PF_TIER_KEEP_MIB=1200), where both arms land on the same keep_slots; at the shipped ask the
        // keep line reads live free VRAM, so the two postures differ by a slot or two, which the ruling accepts
        // as noise rather than a reason to cripple the borrow's VRAM win.
        if (!pf_plan_buffers(perr)) {
            std::fprintf(stderr, "bulk: the §336-B1 footprint plan failed (%s); taking the shipped release path\n",
                         perr.c_str());
            bulk_free_buffers();
        } else {
            sc::ExpertCache& xc = model_->experts();
            int64_t keep_slots = 0;
            if (keep_ask_mib > 0)
                keep_slots = xc.slots_within(std::max<int64_t>(
                    0, std::min<int64_t>(xc.bytes() - pf_need_bytes_, keep_ask_mib << 20)));
            // §446: the auto ask lands keep_slots just below xc.slots(), so the avail line inside
            // borrow_expert_tail() (xc.bytes() - xc.slot_offset(keep_slots) >= pf_need_bytes_) is the one
            // thing that could still bounce a fundable pass to the VMM release path.  It cannot fail as
            // the arithmetic stands: slots_within() counts the slots WHOLLY inside its argument, and the
            // argument is capped at xc.bytes() - pf_need_bytes_, so slot_offset(keep_slots) <= that cap
            // and avail >= pf_need_bytes_ by construction (uniform slots: keep_slots*blob_ <= the cap;
            // sized slots: off_[keep_slots] <= the cap, expert_cache.cpp:495-501).  The walk-down is the
            // guard that keeps it that way if the two functions' rounding ever diverges: step keep_slots
            // down one at a time until the tail funds the pass - never a spurious release fallback.
            while (keep_slots > 0 &&
                   xc.bytes() - (int64_t) xc.slot_offset(keep_slots) < pf_need_bytes_)
                --keep_slots;
            if (xc.bytes() < pf_need_bytes_ || keep_slots >= xc.slots()) {
                std::fprintf(stderr, "bulk: no tier borrow (tier %lld MiB, need %lld MiB, %lld of %lld slots kept); "
                                     "taking the shipped release path\n",
                             (long long) (xc.bytes() >> 20), (long long) (pf_need_bytes_ >> 20),
                             (long long) keep_slots, (long long) xc.slots());
                std::fflush(stderr);
            } else if (!borrow_expert_tail(keep_slots, perr)) {
                tier_borrowed_ = false;
                tier_kept_slots_ = 0;
                pf_borrow_base_ = nullptr;
                pf_borrow_bytes_ = 0;
                std::fprintf(stderr, "bulk: no tier borrow (need %lld MiB, tier %lld MiB / %lld slots%s); taking the "
                                     "shipped release path\n",
                             (long long) (pf_need_bytes_ >> 20), (long long) (xc.bytes() >> 20),
                             (long long) xc.slots(),
                             perr.empty() ? "" : (", " + perr).c_str());
                std::fflush(stderr);
            }
        }
    }

    // §325 ruling (tier release during bulk prime): release the ~6.4 GB VRAM expert tier's physical segments so
    // 4-7K-row chunks stream experts from RAM without competing against the decode tier.  The VMM virtual range
    // stays reserved, and `bulk_close` (or `begin_window` at the prompt->decode transition) restores and refills
    // it via the 07f76352 residency-break mechanism.  Small chunks that already fit beside the tier keep it warm.
    // §336-B1: f_before / t_total / est_need moved above the borrow decision (one copy of the numbers).
    // §329 arm (a): HG_PF_TIER_KEEP_MIB keeps that much of the tier's LEADING segments mapped across the
    // pass instead of releasing the whole thing.  The slice is trimmed to what actually fits beside the pass
    // (kept + est_need + headroom <= free) and rounded DOWN to a segment boundary, so a keep request can never
    // starve the KV page pool the way §328 B2's unconditional keep did.  The kept slots keep their bytes AND their
    // residency entries, so they stay warm through the prefill (D2D reuse) and the transition refill covers only
    // the slots the shrink released.  keep 0 = §325 exactly: shrink(0), clear_residency(), full refill.
    // Default 4,086 MiB since the §335-P2B-2 gates: keeping the tier's leading segments mapped across the pass is
    // what holds the transition refill cheap.  HG_PF_TIER_KEEP_MIB=0 restores the §325 full release.
    // §336-B1: keep_ask_mib and its banner moved above the borrow decision (one copy of the numbers).
    if (!tier_released_ && !tier_borrowed_ && tier_release_arm) {
        const auto t_rel = std::chrono::steady_clock::now();
        sc::ExpertCache& xc = model_->experts();
        tier_target_bytes_ = xc.mapped_bytes();
        int64_t keep_bytes = 0, keep_segs = 0, pf_need = est_need, room = 0;
        if (keep_ask_mib > 0) {
            // Releasing the tier's segments is what funds the keep: the card can spare everything the free
            // bytes plus the tier's own bytes leave after the pass and the 512 MiB headroom are paid for.
            // The pass's price comes from the §329 footprint census, not from est_need: at 7,168 rows
            // est_need (450,000 B/row + ring + 450 MiB) came in 149 MiB under the measured 4,123 MiB, the
            // keep landed 968 MiB over its ask because shrink() rounds UP to a segment, and the sweep died
            // in its first kernel launch with 179 MiB of card left.  This geometry measures 433,868 B/row of
            // per-row buffers plus 1,291 MB that does not scale with rows (copy ring, entry-space FFN
            // images, GDN row blocks, dequant scratch); at 4,352 rows the model says 3,031 MiB against
            // 3,024 MiB measured.  Round the keep DOWN to whole segments so it can never exceed the room.
            pf_need = max_rows * 433868ll + (1291ll << 20) + pf_fused_extra;
            room = (int64_t) f_before + tier_target_bytes_ - pf_need - (512ll << 20);
            keep_bytes = std::min(keep_ask_mib << 20, room);
            if (keep_bytes < 0) keep_bytes = 0;
            keep_segs = xc.segments_for(keep_bytes, false);
        }
        if (res_owner_ && res_svc_.async_pending()) {
            if (!res_svc_.drain_async(xc, res_, err)) return false;
            if (whole_step_graph_ || route_prior_ > 0.0f) res_dirty_ = true;
        }
        if (!xc.shrink_segments(keep_segs, err)) return false;
        tier_kept_slots_ = xc.slots();
        if (keep_segs > 0) {
            xc.invalidate_residency_at_or_above(tier_kept_slots_);
            for (auto& r : res_)
                if (r >= tier_kept_slots_) r = sc::kNotResident;
            res_svc_.invalidate_at_or_above(tier_kept_slots_);   // §336-C2 (3): plus a batch whose publish is pending
        } else {
            xc.clear_residency();
            std::fill(res_.begin(), res_.end(), sc::kNotResident);
            res_svc_.invalidate_at_or_above(0);                  // the whole tier is gone: nothing may publish into it
        }
        if (route_prior_ > 0.0f || whole_step_graph_) res_dirty_ = true;   // §331f / M15: the released tier is not the tier the router reads
        tier_released_ = true;
        size_t f_after = 0;
        cudaMemGetInfo(&f_after, &t_total);
        const double rel_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rel).count();
        std::fprintf(stderr, "bulk: released expert tier (%lld MiB -> %lld MiB, %lld slots kept) in %.1f ms; "
                             "card free %zu -> %zu MiB  (keep ask %lld MiB, pass need %lld MiB, room %lld MiB)\n",
                     (long long) (tier_target_bytes_ >> 20), (long long) (xc.mapped_bytes() >> 20),
                     (long long) tier_kept_slots_, rel_ms, f_before >> 20, f_after >> 20,
                     (long long) (keep_ask_mib), (long long) (pf_need >> 20), (long long) (room >> 20));
    }

    // Take what is actually free and shrink the chunk until the pass fits: a smaller chunk is slower, never wrong.
    int64_t tried = max_rows;
    // §349 P3: the guard's engagement proof is a line, not silence (the #4402 pattern).
    static bool pf_headroom_once = false;
    const int64_t min_free_mib = v2_bulk_min_free_mib();
    if (!pf_headroom_once) {
        pf_headroom_once = true;
        std::fprintf(stderr, "bulk: open headroom guard (§349 P3): HG_BULK_MIN_FREE_MIB=%lld MiB "
                             "(0 disables; the 256-row floor holds a hard 384 MiB)\n", (long long) min_free_mib);
        std::fflush(stderr);
    }
    for (;;) {
        pf_rows_ = tried;
        if (!env_wave_entries)
            pf_wave_entries_ = std::min<int64_t>(16384, std::max<int64_t>(2048, tried * 4));
        if (bulk_alloc(err)) {
            // §349 P3: the alloc SUCCEEDED, but on the tier-released cudaMalloc path it can land the card at
            // the ~505 MiB the 348 boards measured, which the KV page claims and iq_embed_rows then exhaust
            // into a fatal OOM mid-pass.  Ask now, while the answer can still be a refusal and not a corpse.
            // The borrow path allocates no device bytes, so it stays out of this decision - which is what keeps
            // the coal C4 arm (PF_BORROW=1 on a 6,314 MiB tier) on its shipped shape.
            int action = 0;
            size_t f_now = 0;
            if (tier_released_) {
                if (cudaMemGetInfo(&f_now, &t_total) == cudaSuccess)
                    action = v2_bulk_open_headroom_action((int64_t)(f_now >> 20), min_free_mib, tried);
                if (action) bulk_free_buffers();
                if (action == 2) {
                    std::string rerr;
                    (void) restore_expert_tier(nullptr, rerr);
                    err = "OVERLOADED bulk headroom (free=" + std::to_string((long long)(f_now >> 20)) + "MiB)";
                    std::fprintf(stderr, "bulk: %s at %lld rows (min_free %lld MiB) - the pass refuses rather "
                                         "than dying in iq_embed_rows\n", err.c_str(), (long long) tried,
                                 (long long) min_free_mib);
                    std::fflush(stderr);
                    return false;
                }
                if (action == 1) {
                    tried /= 2;
                    std::fprintf(stderr, "bulk: %lld rows left %zu MiB free (< %lld MiB); retrying at %lld\n",
                                 (long long) (tried * 2), f_now >> 20, (long long) min_free_mib,
                                 (long long) tried);
                    std::fflush(stderr);
                    continue;
                }
            }
            break;
        }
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
                 "bulk: prompt pass open, %lld rows, ring %lld x %lld B (pinned_host %d, groups %d), wave %lld x %lld, "
                 "plan blocks %d, sel batch %lld, free %zu MiB of %zu MiB, tier_released %d, tier_borrowed %d, "
                 "pinned_ring %zu MiB\n",
                 (long long) pf_rows_, (long long) pf_ring_slots_, (long long) pf_slot_bytes_,
                 // pinned_host reports the pass's pinned staging ring.  On a fused pass the wave ring is never
                 // allocated (bulk_alloc skips it when the fused ring is on), so the field read 0 there even
                 // though the fused arm's staging twin was pinned.  With the §335-P2B shared ring, either arm
                 // means the same buffer, so report it.  Flag off, this expression is the shipped one.
                 // §336-B1: at PF_BORROW=1 both rings are lazy, so this reads 0 at open and the pinned_ring field
                 // below is the honest one - the bytes actually pinned so far, 0 until a blob turns out to sit on
                 // an unregistered source range (host_staged == 0 on every banked board, so: never).
                 (pf_->h_ring || (pf_pinring_ && pf_hring)) ? 1 : 0, pf_ring_depth_, (long long) pf_wave_, (long long) pf_wave_entries_,
                 pf_plan_depth_, (long long) pf_sel_batch_, f_open >> 20, t_total >> 20, tier_released_ ? 1 : 0,
                 tier_borrowed_ ? 1 : 0, (pf_pinring_ ? pf_pin_ring_bytes_ : 0) >> 20);
    if (res_owner_ && res_svc_.enabled()) res_svc_.reset_bulk_counts();
    return true;
}

void CompositionHook::bulk_free_buffers() {
    if (!pf_) return;
    Pf& p = *pf_;
    if (p.copy_stream) cudaStreamSynchronize(p.copy_stream);
    // §336-B1: with the zero-copy borrow the device pointers below are the expert tier's OWN bytes.  Nothing of
    // the pass's is on the card: drop the aliases and free no device memory at all.  The sync is the same one
    // shrink_segments() used to pay before unmapping - no pass kernel may still be reading a slot the tier is
    // about to refill.
    if (tier_borrowed_) cudaDeviceSynchronize();
    if (p.cublas) { cublasDestroy((cublasHandle_t) p.cublas); p.cublas = nullptr; }
    auto f = [this](void* x) { if (x && !tier_borrowed_) cudaFree(x); };
    f(p.R); f(p.xn); f(p.emb); f(p.mixed); f(p.bo); f(p.shared); f(p.ple); f(p.inj); f(p.inj2); f(p.rs); f(p.lo);
    f(p.tok); f(p.step); f(p.pos); f(p.qkv); f(p.h); f(p.gate); f(p.beta); f(p.z); f(p.y); f(p.ab); f(p.idx_raw);
    f(p.qfull); f(p.qidx); f(p.qcur); f(p.attn); f(p.attn32); f(p.kcur); f(p.vcur); f(p.scores); f(p.sel);
    f(p.head_mixed); f(p.head_logits); f(p.head_key); f(p.head_val); f(p.xil);
    f(p.router_logits); f(p.ids); f(p.w);
    f(p.sh_gate); f(p.sh_up); f(p.sh_g); f(p.sh_h16); f(p.parts); f(p.xq); f(p.xr); f(p.xq_e); f(p.expert_scratch);
    f(p.plan_dev); f(p.ring); f(p.keep_dev); f(p.nkeep_dev); f(p.ple_scratch); f(p.x_i8); f(p.scratch_i8);
    f(p.deq_w); f(p.xh); f(p.xbf); f(p.hc_xn16); f(p.hc_lo16); f(p.hc_gated); f(p.bounds_dev);
    f(p.xf); f(p.gu_out); f(p.hh); f(p.dm);
    f(p.tap_scratch); p.tap_scratch = nullptr;   // §343 M4-2: the prompt-tap capture scratch (armed passes only)
    // §334-C1 Step 2: the fused arm's buffers (file-scope: composition.hpp is outside this line's ownership).
    f(pf_fused_xa); f(pf_fused_ha); f(pf_fused_scratch);
    pf_fused_xa = pf_fused_ha = pf_fused_scratch = nullptr;
    // §334-C1 Step 3: the zero-host-sync arm's maps, cross-layer ring, its events and its router readbacks.
    f(pf_fused_slot); f(pf_fused_src); f(pf_fring);
    pf_fused_slot = pf_fused_src = pf_fring = nullptr;
    // §335-P2A: the batched PLE block's gate scalars.
    f(pf_ple_gate);
    pf_ple_gate = nullptr;
    // §335-P2B(a): with the shared ring the buffer outlives the pass - only this pass's alias is dropped.
    if (!pf_pinring_ && pf_hring) cudaFreeHost(pf_hring);
    pf_hring = nullptr;
    for (int i = 0; pf_f_ev_copy && i < pf_fring_slots_; ++i) cudaEventDestroy(pf_f_ev_copy[i]);
    for (int i = 0; pf_f_ev_calc && i < pf_fring_slots_; ++i) cudaEventDestroy(pf_f_ev_calc[i]);
    delete[] pf_f_ev_copy; delete[] pf_f_ev_calc;
    pf_f_ev_copy = pf_f_ev_calc = nullptr;
    for (int i = 0; i < 4; ++i) {
        if (pf_h_ids[i]) cudaFreeHost(pf_h_ids[i]);
        pf_h_ids[i] = nullptr;
        if (pf_ev_pub[i]) cudaEventDestroy(pf_ev_pub[i]);
        pf_ev_pub[i] = nullptr;
    }
    auto g = [](void* x) { if (x) cudaFreeHost(x); };
    g(p.h_tok); g(p.h_step); g(p.h_pos); g(p.h_ids); g(p.h_w); g(p.h_ple); g(p.h_plan); g(p.h_ent_tok);
    g(p.h_ent_dst); g(p.h_grp_start); g(p.h_grp_ptr); g(p.h_nkeep);
    g(p.h_row_lora); p.h_row_lora = nullptr;
    if (p.row_lora) { cudaFree(p.row_lora); p.row_lora = nullptr; }
    if (p.lora_tmp) { cudaFree(p.lora_tmp); p.lora_tmp = nullptr; }
    if (p.lora_sh_tmp) { cudaFree(p.lora_sh_tmp); p.lora_sh_tmp = nullptr; }
    if (p.lora_moe_tmp) { cudaFree(p.lora_moe_tmp); p.lora_moe_tmp = nullptr; }
    f(p.loop_R_anchor); f(p.loop_R_m0); f(p.loop_R_mprev); f(p.loop_dn); f(p.loop_tmp); f(p.loop_flag_dev);
    p.loop_R_anchor = p.loop_R_m0 = p.loop_R_mprev = p.loop_dn = p.loop_tmp = p.loop_flag_dev = nullptr;
    g(p.h_loop_flag); p.h_loop_flag = nullptr;
    // v0.3.5 V1.3 + Lane 1b (V1c): the chunk M-RoPE table is the pass's own pair of blocks - the device table and
    // the pinned host staging it is uploaded through.  Every launch that used the table named it as an argument, so
    // these frees drop the engine's last reference to it; there is no slot to unbind.
    if (p.mrope_dev) { cudaFree(p.mrope_dev); p.mrope_dev = nullptr; p.mrope_dev_cap = 0; }
    g(p.h_mrope); p.h_mrope = nullptr; p.h_mrope_cap = 0;   // g(): cudaFreeHost on a non-null block
    if (!pf_pinring_) g(p.h_ring);   // §335-P2B(a): the shared ring is not this pass's to free
    for (int i = 1; i < pf_plan_depth_; ++i) g(p.h_plan_slot[i]);
    for (int i = 0; i < pf_plan_depth_; ++i)
        if (p.ev_plan[i]) cudaEventDestroy(p.ev_plan[i]);
    for (int i = 0; i < pf_ring_depth_; ++i) {
        if (p.ev_copy[i]) cudaEventDestroy(p.ev_copy[i]);
        if (p.ev_calc[i]) cudaEventDestroy(p.ev_calc[i]);
    }
    if (p.ev_expert_a) cudaEventDestroy(p.ev_expert_a);
    if (p.te0) cudaEventDestroy(p.te0);
    if (p.te1) cudaEventDestroy(p.te1);
    if (p.ev_expert_b) cudaEventDestroy(p.ev_expert_b);
    if (p.cs0) cudaEventDestroy(p.cs0);
    if (p.cs1) cudaEventDestroy(p.cs1);
    for (int k = 0; k < Pf::pf_n_stage_; ++k) {
        for (size_t i = 0; i < p.st_a[k].size(); ++i) {
            if (p.st_a[k][i]) cudaEventDestroy(p.st_a[k][i]);
            if (p.st_b[k][i]) cudaEventDestroy(p.st_b[k][i]);
            p.st_a[k][i] = p.st_b[k][i] = nullptr;
        }
        p.st_a[k].clear();
        p.st_b[k].clear();
    }
    p.pf_stage_slots = 0;
    if (p.copy_stream) cudaStreamDestroy(p.copy_stream);
    delete pf_;
    pf_ = nullptr;
    pf_rows_ = 0;
    // §336-B1: every entry in the plan points into the Pf block that just went away.
    pf_reqs_.clear();
    pf_plan_rows_ = -1;
    pf_qsa_slack_base_ = nullptr;
    pf_qsa_slack_bytes_ = 0;
    if (pf_stage_pt_host_) cudaFreeHost(pf_stage_pt_host_);
    pf_stage_pt_host_ = nullptr;
    pf_stage_pt_granules_ = 0;
    pf_stage_pt_max_segs_ = 0;
}

// §336-A VRAM headroom guard.  The prefix fix raises the expert hit rate, and the §331 residency law reads a
// high hit rate as full-residency-safe: on the 12 GB board the tier ratcheted to 3,792/3,792 slots (6,314 MiB),
// the card fell to 179 MiB, and the serve died in iq_embed_rows before wave 4 finished (#2065 fired first).
// The guard runs at admission and before every window: when free bytes fall under the floor it retires whole
// tier segments from the tail - the §329 partial-release mechanism, round-DOWN so free >= floor is guaranteed -
// and drops the residency entries that pointed past the kept slice, exactly the cleanup the §329 keep does at
// bulk_open.  It shrinks only the bytes the shortfall demands, so live slots stay far above the 3,250 floor.
bool CompositionHook::ensure_vram_headroom(int64_t min_free_bytes, std::string& err) {
    // §336-B1: while the pass holds the tier's tail, the tier's bytes are the pass's buffers.  Shrinking segments
    // out from under them - or reporting the card as short of headroom because the tier is still mapped, which is
    // exactly the state a borrow leaves it in - would destroy a live pass.  The guard is a no-op by construction:
    // it never runs inside a pass, and a borrowed pass has asked the card for no bytes at all.
    if (tier_borrowed_) return true;
    if (tier_released_ || !model_ || !model_->experts().valid() || !model_->experts().segmented() ||
        model_->experts().mapped_bytes() <= 0)
        return true;
    sc::ExpertCache& xc = model_->experts();
    size_t f_now = 0, t_total = 0;
    cudaMemGetInfo(&f_now, &t_total);
    if ((int64_t) f_now >= min_free_bytes) return true;
    const int64_t before_bytes = xc.mapped_bytes();
    const int64_t before_slots = xc.slots();
    const int64_t need = min_free_bytes - (int64_t) f_now;
    const int64_t target = std::max<int64_t>(0, before_bytes - need);
    const int64_t keep_segs = xc.segments_for(target, false);   // round DOWN: the floor can never be overshot
    const int64_t cur_segs = xc.segments_for(before_bytes, true);
    if (keep_segs >= cur_segs) return true;                     // nothing left to give
    if (res_owner_ && res_svc_.async_pending()) {
        if (!res_svc_.drain_async(xc, res_, err)) return false;
        if (whole_step_graph_ || route_prior_ > 0.0f) res_dirty_ = true;
    }
    if (!xc.shrink_segments(keep_segs, err)) return false;      // waits for the device first (expert_cache.hpp)
    const int64_t live = xc.slots();
    xc.invalidate_residency_at_or_above(live);
    for (auto& r : res_)
        if (r >= live) r = sc::kNotResident;
    res_svc_.invalidate_at_or_above(live);   // §336-C2 (3): a pending publish must not name a removed slot
    if (route_prior_ > 0.0f || whole_step_graph_) res_dirty_ = true;                 // §331f / M15: the shrunk tier is not the tier the router reads
    size_t f_after = 0;
    cudaMemGetInfo(&f_after, &t_total);
    std::fprintf(stderr, "v2 vram guard (§336-A): shrank expert tier (%lld MiB -> %lld MiB, %lld/%lld live slots); "
                         "card free %zu -> %zu MiB (floor %lld MiB)\n",
                 (long long) (before_bytes >> 20), (long long) (xc.mapped_bytes() >> 20),
                 (long long) before_slots, (long long) live, f_now >> 20, f_after >> 20,
                 (long long) (min_free_bytes >> 20));
    return true;
}

// §336-B2: the grow-back direction of the bidirectional expert-tier elasticity.  The §336-A guard retires tier
// segments when a wave squeezes the card; nothing ever gave those bytes back, so a tier shrunk once stayed shrunk
// for the life of the process (the shipped board's live_slots_min 3,365 against a 3,792 full tier).  This runs at
// slot end, when the wave that squeezed has drained: parked KV chunks have already been handed to the driver by
// the serve's `VramPool::release_free` call, and the tier mints its segments driver-direct, so the reclaimed
// bytes are spendable here.  The refill law is the §336-B1 borrow-return law: rewind the admission cursors at
// the OLD slot line and let one residency epoch (swap floor = the delta) seat ONLY the new slots - the kept
// slice's warm blobs and residency entries are never disturbed.
bool CompositionHook::try_grow_expert_tier(int64_t headroom_bytes, int64_t min_delta_bytes,
                                           cudaStream_t s, std::string& err) {
    // Fast-path no-op: a pass owns the tier (released or borrowed), or the tier is already whole.
    if (tier_released_ || tier_borrowed_ || !model_ || !model_->experts().valid() ||
        !model_->experts().segmented() || model_->experts().mapped_bytes() >= model_->experts().full_bytes())
        return true;
    sc::ExpertCache& xc = model_->experts();
    size_t f_now = 0, t_total = 0;
    if (cudaMemGetInfo(&f_now, &t_total) != cudaSuccess) return false;
    // Hysteresis: grow ONLY when the card can hand over min_delta_bytes ON TOP of the standing headroom.  A tier
    // shrunk to admit a new wave sits with the card near the 512 MiB floor; without this line the next slot end
    // would buy the bytes straight back and the guard would shrink them again - thrash, and a refill per leg.
    if ((int64_t) f_now < headroom_bytes + min_delta_bytes) return true;
    const int64_t before_bytes = xc.mapped_bytes();
    const int64_t want = std::min<int64_t>(xc.full_bytes(), before_bytes + ((int64_t) f_now - headroom_bytes));
    const int64_t old_slots = xc.slots();
    std::string gerr;
    const bool grow_ok = xc.grow(want, gerr);
    if (xc.slots() <= old_slots) {
        if (!grow_ok) { err = "try_grow_expert_tier: grow failed: " + gerr; return false; }
        return true;                                  // granularity rounded the ask to nothing: no refill needed
    }
    const auto t0 = std::chrono::steady_clock::now();
    xc.rewind_admission_cursors(old_slots);           // the regrown range must be fillable
    if (!res_.empty()) {
        std::vector<std::pair<int32_t, int32_t>> live_rank;
        const bool has_live = res_svc_.build_live_ranking(&model_->expert_ranking(), live_rank);
        const auto& refill_rank = has_live ? live_rank : model_->expert_ranking();
        if (res_svc_.enabled()) {
            res_svc_.break_epoch(xc.slots() - old_slots);
            if (!res_svc_.epoch_window_end(xc, model_->expert_source(), res_, (void*) s, err,
                                           &refill_rank))
                return false;
            st_.res_epochs = res_svc_.stats().epochs;
            st_.res_swaps = res_svc_.stats().swaps;
            st_.res_copy_bytes = res_svc_.stats().copy_bytes;
        } else {
            // Residency off (standalone --hits without HG_RESIDENCY): refill from the profile, the
            // shipped fallback.  The kept slice's entries are intact, so only the empty slots are written.
            if (!model_->fill_expert_tier_with_ranking(refill_rank, err)) return false;
            const sc::ModelGeometry& g = model_->geometry();
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    res_[(size_t) l * (size_t) g.n_expert + (size_t) e] = xc.slot_of(l, e);
        }
    }
    if (route_prior_ > 0.0f || whole_step_graph_) res_dirty_ = true;       // §331f / M15: the regrown tier is not the tier the router read
    const auto t1 = std::chrono::steady_clock::now();
    size_t f_after = 0;
    cudaMemGetInfo(&f_after, &t_total);
    std::fprintf(stderr, "v2 vram grow-back (§336-B2): grew expert tier (%lld MiB -> %lld MiB, %lld -> %lld/%lld "
                         "live slots, refilled %lld in %.1f ms); card free %zu -> %zu MiB\n",
                 (long long) (before_bytes >> 20), (long long) (xc.mapped_bytes() >> 20),
                 (long long) old_slots, (long long) xc.slots(), (long long) xc.full_slots(),
                 (long long) (xc.slots() - old_slots),
                 std::chrono::duration<double, std::milli>(t1 - t0).count(),
                 f_now >> 20, f_after >> 20);
    std::fflush(stderr);
    return true;
}

bool CompositionHook::restore_expert_tier(cudaStream_t s, std::string& err) {
    // §336-B1: return the borrowed tail.  The tier never lost a segment, so there is no grow, no map, no address
    // that moved: reopen the admission cursors at the kept line and let the residency service refill exactly the
    // slots the pass overwrote - the same direct pinned-DMA path the §329 partial keep uses, bounded by the
    // borrowed count instead of the whole tier.
    if (tier_borrowed_) {
        sc::ExpertCache& xc = model_->experts();
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t kept = tier_kept_slots_;
        const int64_t borrowed = xc.slots() - kept;
        xc.rewind_admission_cursors(kept);
        if (!res_.empty()) {
            std::vector<std::pair<int32_t, int32_t>> live_rank;
            const bool has_live = res_svc_.build_live_ranking(&model_->expert_ranking(), live_rank);
            const auto& refill_rank = has_live ? live_rank : model_->expert_ranking();
            if (res_svc_.enabled()) {
                res_svc_.break_epoch(borrowed > 0 ? borrowed : 0);
                if (!res_svc_.epoch_window_end(xc, model_->expert_source(), res_, (void*) s, err,
                                               &refill_rank))
                    return false;
                st_.res_epochs = res_svc_.stats().epochs;
                st_.res_swaps = res_svc_.stats().swaps;
                st_.res_copy_bytes = res_svc_.stats().copy_bytes;
            } else {
                // Residency off (standalone --hits without HG_RESIDENCY): refill from the profile, the
                // shipped fallback.  The kept slice's entries are intact, so only the empty slots are written.
                if (!model_->fill_expert_tier_with_ranking(refill_rank, err)) return false;
                const sc::ModelGeometry& g = model_->geometry();
                for (int64_t l = 0; l < g.n_layers; ++l)
                    for (int64_t e = 0; e < g.n_expert; ++e)
                        res_[(size_t) l * (size_t) g.n_expert + (size_t) e] = xc.slot_of(l, e);
            }
        }
        if (route_prior_ > 0.0f || whole_step_graph_) res_dirty_ = true;   // §331f / M15: a refill re-seats slots; the next window's router
                                                      // must read the restored table, not the borrowed one
        const auto t1 = std::chrono::steady_clock::now();
        tier_borrowed_ = false;
        tier_kept_slots_ = 0;
        pf_borrow_base_ = nullptr;
        pf_borrow_bytes_ = 0;
        size_t f_now = 0, t_total = 0;
        cudaMemGetInfo(&f_now, &t_total);
        std::fprintf(stderr,
                     "bulk: returned the borrowed tier tail (§336-B1): %lld/%lld live slots (%lld MiB), %lld "
                     "resident, %lld slots refilled in %.1f ms (no grow, no unmap); card free %zu MiB\n",
                     (long long) xc.slots(), (long long) xc.full_slots(), (long long) (xc.bytes() >> 20),
                     (long long) xc.resident(), (long long) borrowed,
                     std::chrono::duration<double, std::milli>(t1 - t0).count(), f_now >> 20);
        std::fflush(stderr);
        return true;
    }
    if (!tier_released_) return true;
    sc::ExpertCache& xc = model_->experts();
    if (!xc.valid() || !xc.segmented()) { tier_released_ = false; return true; }
    size_t f_before = 0, t_total = 0;
    cudaMemGetInfo(&f_before, &t_total);
    const auto t0 = std::chrono::steady_clock::now();
    // Restore the tier's physical segments up to its pre-release mapped size, preserving at least 512 MiB of
    // card headroom so the #2065 VRAM-pressure warning never fires during decode.  The headroom bounds the
    // bytes ADDED, not the absolute target: after a §329 partial keep the tier is already mapped to its kept
    // slice, and comparing an absolute target against free - headroom left that slice above the cap and grew
    // nothing (measured: 4,043 MiB kept, 3,443 MiB free, want 2,931 MiB, grow 0.0 ms, decode 22.0 tok/s
    // against the control's 23.2 because decode then ran on a 68 % tier).  keep 0 maps nothing, so the
    // default path is unchanged.
    int64_t want = tier_target_bytes_ > 0 ? tier_target_bytes_ : (xc.full_bytes() + xc.segment_bytes());
    const int64_t headroom = 512ll << 20;
    const int64_t spare = (int64_t) f_before > headroom ? (int64_t) f_before - headroom : 0;
    if (xc.mapped_bytes() + spare < want) want = xc.mapped_bytes() + spare;
    std::string gerr;
    if (!xc.grow(want, gerr) && xc.slots() <= 0) {
        err = "bulk_close: expert tier grow failed: " + gerr;
        return false;
    }
    const auto t1 = std::chrono::steady_clock::now();
    tier_released_ = false;

    // Refill the restored slots at the prompt->decode transition via the 07f76352 residency-break mechanism
    // (hottest prompt-routed experts first, profile fallback for any remaining empty slots so fill == 1.000).
    // When the residency service is off (standalone --hits without HG_RESIDENCY), refill from profile.
    const bool partial_keep = tier_kept_slots_ > 0 && tier_kept_slots_ < xc.slots();
    if (partial_keep) xc.rewind_admission_cursors(tier_kept_slots_);   // the regrown range must be fillable
    if (!res_.empty()) {
        // A partial release left the kept slice's bytes and residency entries intact: wiping res_ here would
        // discard the warm entries and pay a full refill on every leg, which is the cost §329 is trying to remove.
        if (!partial_keep) std::fill(res_.begin(), res_.end(), sc::kNotResident);
        std::vector<std::pair<int32_t, int32_t>> live_rank;
        const bool has_live = res_svc_.build_live_ranking(&model_->expert_ranking(), live_rank);
        const auto& refill_rank = has_live ? live_rank : model_->expert_ranking();
        if (res_svc_.enabled()) {
            res_svc_.break_epoch(partial_keep ? xc.slots() - tier_kept_slots_ : xc.slots());
            if (!res_svc_.epoch_window_end(xc, model_->expert_source(), res_, (void*) s, err,
                                           &refill_rank)) {
                return false;
            }
            st_.res_epochs = res_svc_.stats().epochs;
            st_.res_swaps = res_svc_.stats().swaps;
            st_.res_copy_bytes = res_svc_.stats().copy_bytes;
        } else {
            if (!model_->fill_expert_tier_with_ranking(refill_rank, err)) return false;
            const sc::ModelGeometry& g = model_->geometry();
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    res_[(size_t) l * (size_t) g.n_expert + (size_t) e] = xc.slot_of(l, e);
        }
    }
    if (route_prior_ > 0.0f || whole_step_graph_) res_dirty_ = true;   // §331f / M15: a restore re-seats slots; the next window's router must
                                                  // read the restored table, not the released one
    const auto t2 = std::chrono::steady_clock::now();
    tier_kept_slots_ = 0;   // the tier is whole again: the next release starts from the §325 baseline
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

// §336-B1 (1): the pass's buffer plan, priced before a device byte is committed.  Every device buffer the pass
// touches is classified by how long it lives, and the class decides where it sits:
//
//   PERSISTENT  live across the whole layer loop, or written before it: the residual stream and the mixer rows,
//     the chunk's embeddings and PLE rows, the per-row hyper-connection state (rs/lo/xn), the plan block, the
//     PCIe expert rings - the fused cross-layer ring streams AHEAD of the compute, so it is live in every phase
//     of every layer - and the activation images the stages share (xh, xbf, deq_w, xq, xq_e, xr, hc_*).
//   QSA / GDN   the attention stage.  A layer is one or the other (is_qsa_layer), never both, and the stage is
//     over the moment its output lands in p.bo.
//   MOE         the routed half of the FFN stage: router, expert entry images, the grouped GEMMs and the products
//     their combine reads.  It starts after the attention-side hyper-connection read and ends at
//     native_moe_combine_multi.
//   SHARED      the shared expert's gate/up/gated/down rows.  It is NOT part of the MOE union: when the cuBLAS
//     fast path is not taken the shared expert runs on sh_stream_ (the fork at ev_sh_fork_), CONCURRENT with the
//     routed experts on the compute stream, so its rows must not share a byte with anything the routed experts
//     touch.  It is still phase-bounded: the join (ev_sh_join_) is waited on by the compute stream at the
//     combine, so no attention stage is ever live beside it.
//
// So the arena is max(qsa, gdn, moe + shared) rather than the sum of five separate allocations: at 7,168 rows on
// this geometry that trades ~3.3 GiB of stage buffers for one arena, ~1.1-1.5 GiB back depending on the arm.
// QSA, GDN and MOE all start at the arena's base (only one is live at a time); SHARED starts after the MOE
// extent, which is exactly the window in which it is live.
//
// A buffer's class is looked up by its census name, so the allocation list below stays exactly where it was:
// one source of truth for the sizes.  A name missing from the table defaults to PERSISTENT - it costs arena
// room and never correctness - and says so on stderr the moment it happens.
//
// This function pins the pass's host arrays (host RAM, and their order relative to each other is the shipped
// one) and RECORDS the device bytes.  bulk_alloc() commits those: one cudaMalloc per buffer at PF_BORROW=0,
// one bump pass over the expert tier's borrowed tail at PF_BORROW=1.
bool CompositionHook::pf_plan_buffers(std::string& err) {
    if (!pf_) pf_ = new Pf{};
    Pf& p = *pf_;
    const sc::ModelGeometry& g = model_->geometry();
    const bool has_hc = g.has_hyper_connections();
    const bool has_idx = g.has_indexer();
    const bool has_ple = model_->runtime_geometry().has_ple;
    const int64_t PF = pf_rows_, N = g.n_embd, HC = g.hc, HC_BUF = has_hc ? HC : 1, K = topk_, C = g.ssm_conv_channels;
    const int64_t GB = std::min<int64_t>(kPfGdnBlock, PF);
    const int64_t GRB = std::min<int64_t>(kPfGrBlock, PF);
    const int64_t ZV = g.ssm_value_dim, HV = g.ssm_v_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, NFF_SH = g.n_ff_shexp;
    const int64_t POSW = NH + NKV + IQ;
    const int64_t capE = PF * K;
    p.plan_i32 = (int32_t) (4 + (capE + 1) + 2 * capE);
    p.ptr_off = (p.plan_i32 + 1) & ~1;
    const int64_t plan_words = p.ptr_off + 2 * capE;

    bool ok = true;
    pf_reqs_.clear();
    pf_alloc_pin_ = 0;
    pf_alloc_tab_.clear();
    struct PfClsRow { const char* what; uint8_t cls; };
    static const PfClsRow kPfCls[] = {
        // The QSA stage: the scorer's wide query/key rows, the block scores and selection, the attention output.
        {"qfull", kPfQsa}, {"qidx", kPfQsa}, {"qcur", kPfQsa}, {"attn", kPfQsa}, {"attn32", kPfQsa},
        {"kcur", kPfQsa}, {"vcur", kPfQsa}, {"idx_raw", kPfQsa}, {"scores", kPfQsa}, {"sel", kPfQsa},
        // The GDN stage: the row-blocked channel buffers.
        {"qkv", kPfGdn}, {"h", kPfGdn}, {"gate", kPfGdn}, {"beta", kPfGdn}, {"z", kPfGdn}, {"y", kPfGdn},
        {"ab", kPfGdn},
        // The FFN stage: the router, the routed experts and their entry-space products.
        {"shared", kPfShared}, {"parts", kPfMoe}, {"router_logits", kPfMoe}, {"ids", kPfMoe}, {"w", kPfMoe},
        {"sh_gate", kPfShared}, {"sh_up", kPfShared}, {"sh_g", kPfShared}, {"sh_h16", kPfShared},
        {"expert scratch", kPfMoe}, {"int8 activation image", kPfMoe}, {"int8 expert scratch", kPfMoe},
        {"fp16 entry activations", kPfMoe}, {"fp16 gate/up product", kPfMoe}, {"fp16 swiglu image", kPfMoe},
        {"fp16 down product", kPfMoe}, {"fused int8 activations", kPfMoe},
        {"fused int8 swiglu image", kPfMoe}, {"fused group tables", kPfMoe},
        {"fused pair -> dm row map", kPfMoe}, {"fused dm row -> token map", kPfMoe},
        // Loop adapter scratch (allocated only when loop_adapter_ is active; loop_dn aliases kPfQsa).
        {"loop_R_anchor", kPfPersist}, {"loop_R_m0", kPfPersist}, {"loop_R_mprev", kPfPersist},
        {"loop_tmp", kPfPersist}, {"loop_flag_dev", kPfPersist}, {"loop_dn", kPfQsa},
    };
    auto cls_of = [&](const char* what) -> uint8_t {
        for (const PfClsRow& row : kPfCls)
            if (std::strcmp(row.what, what) == 0) return row.cls;
        std::fprintf(stderr, "pf footprint (§336-B1): '%s' is not in the lifetime table - held persistent\n", what);
        return kPfPersist;
    };
    auto dev = [&](void** dst, size_t bytes, const char* what) {
        pf_reqs_.push_back(PfReq{dst, bytes, what, cls_of(what)});
        return true;
    };
    auto pin = [&](void** dst, size_t bytes, const char* what) {
        pf_alloc_pin_ += (int64_t) bytes;
        if (pf_alloc_census_) pf_alloc_tab_.emplace_back(std::string(what) + "*", (int64_t) bytes);
        if (cudaMallocHost(dst, bytes) != cudaSuccess) { *dst = nullptr; err = std::string("bulk: pinned ") + what + " failed"; ok = false; return false; }
        return true;
    };
    // Chunk-wide: the residual stream, the per-layer mix, the FFN parts.  These set the chunk's VRAM price.
    const size_t hc_dim = has_hc ? (size_t) (HC * N) : 0;
    dev((void**) &p.R, (size_t) PF * HC_BUF * N * 4, "R");
    dev((void**) &p.emb, (size_t) PF * N * 4, "emb");
    dev((void**) &p.mixed, (size_t) PF * N * 4, "mixed");
    dev((void**) &p.bo, (size_t) PF * N * 4, "bo");
    dev((void**) &p.shared, (size_t) PF * N * 4, "shared");
    dev((void**) &p.parts, (size_t) PF * K * N * 4, "parts");
    dev((void**) &p.ple, has_ple ? (size_t) PF * N * 4 : 0, "ple");
    dev((void**) &p.head_val, has_ple ? (size_t) PF * N * 4 : 0, "ple_val");
    dev((void**) &p.head_key, has_ple ? (size_t) PF * hc_dim * 4 : 0, "ple_key");
    dev((void**) &p.inj, has_hc ? (size_t) PF * HC * 4 : 0, "inj");
    dev((void**) &p.inj2, has_hc ? (size_t) PF * HC * 4 : 0, "inj2");
    dev((void**) &p.rs, has_hc ? (size_t) PF * HC * 4 : 0, "rs");
    if (loop_adapter_ && loop_adapter_->active()) {
        const size_t l_r_bytes = (size_t) PF * hc_dim * 4;
        const size_t l_rk = (size_t) std::max<int64_t>(1, std::max(loop_adapter_->meta().r_mix, loop_adapter_->meta().r_lora));
        dev((void**) &p.loop_R_anchor, l_r_bytes, "loop_R_anchor");
        dev((void**) &p.loop_R_m0, l_r_bytes, "loop_R_m0");
        dev((void**) &p.loop_R_mprev, l_r_bytes, "loop_R_mprev");
        dev((void**) &p.loop_dn, l_r_bytes, "loop_dn");
        dev((void**) &p.loop_tmp, (size_t) PF * l_rk * 4, "loop_tmp");
        dev((void**) &p.loop_flag_dev, (size_t) PF * 4, "loop_flag_dev");
        pin((void**) &p.h_loop_flag, (size_t) PF * 4, "h_loop_flag");
    }
    dev((void**) &p.lo, has_hc ? (size_t) PF * g.hc_lr * 4 : 0, "lo");
    dev((void**) &p.tok, (size_t) PF * 4, "tok");
    dev((void**) &p.step, (size_t) PF * sk::kStepCount * 4, "step");
    dev((void**) &p.pos, (size_t) PF * POSW * 4, "pos");
    dev((void**) &p.qfull, (size_t) PF * NH * 2 * HD * 4, "qfull");
    dev((void**) &p.qidx, has_idx ? (size_t) PF * IQ * ID * 4 : 0, "qidx");
    dev((void**) &p.qcur, (size_t) PF * NH * HD * 4, "qcur");
    dev((void**) &p.attn, (size_t) PF * NH * HD * 4, "attn");
    dev((void**) &p.attn32, (size_t) PF * NH * HD * 4, "attn32");
    dev((void**) &p.kcur, (size_t) PF * NKV * HD * 4, "kcur");
    dev((void**) &p.vcur, (size_t) PF * NKV * HD * 4, "vcur");
    dev((void**) &p.idx_raw, has_idx ? (size_t) PF * ID * 4 : 0, "idx_raw");
    dev((void**) &p.router_logits, (size_t) PF * NE * 4, "router_logits");
    dev((void**) &p.ids, (size_t) PF * K * 4, "ids");
    dev((void**) &p.w, (size_t) PF * K * 4, "w");
    dev((void**) &p.sh_gate, (size_t) PF * NFF_SH * 4, "sh_gate");
    dev((void**) &p.sh_up, (size_t) PF * NFF_SH * 4, "sh_up");
    dev((void**) &p.sh_g, (size_t) PF * 4, "sh_g");
    dev((void**) &p.sh_h16, (size_t) PF * NFF_SH * 2, "sh_h16");
    // The widest projection input the pass quantizes: n_embd, the GDN value dim, or the attention output
    // (n_head * head_dim).  composition.cpp sizes its window buffers by the same zmax.
    const int64_t zmax = std::max(std::max(N, g.n_ff_shexp), std::max(ZV, NH * HD));
    dev(&p.xq, (size_t) PF * (zmax / 32) * 36, "xq");
    dev(&p.xq_e, (size_t) PF * (N / 32) * 36, "xq_e");
    if (had_gu_any_) dev((void**) &p.xr, (size_t) PF * N * 4, "xr");
    dev((void**) &p.scores, has_idx ? (size_t) pf_sel_batch_ * max_blocks_ * 4 : 0, "scores");
    dev((void**) &p.sel, has_idx ? (size_t) pf_rows_ * cap_ * 4 : 0, "sel");
    // Row-blocked: the GDN stage's wide channel buffers.
    dev((void**) &p.qkv, n_gdn_ > 0 ? (size_t) GB * C * 4 : 0, "qkv");
    dev((void**) &p.h, n_gdn_ > 0 ? (size_t) GB * C * 4 : 0, "h");
    dev((void**) &p.gate, n_gdn_ > 0 ? (size_t) GB * HV * 4 : 0, "gate");
    dev((void**) &p.beta, n_gdn_ > 0 ? (size_t) GB * HV * 4 : 0, "beta");
    dev((void**) &p.z, n_gdn_ > 0 ? (size_t) GB * std::max(N, ZV) * 4 : 0, "z");
    dev((void**) &p.y, n_gdn_ > 0 ? (size_t) GB * ZV * 4 : 0, "y");
    dev((void**) &p.ab, n_gdn_ > 0 ? (size_t) GB * 2 * HV * 4 : 0, "ab");
    // The head is the window's (kFusedGrWideT rows); the plan is the pool's layout at chunk width.
    dev((void**) &p.head_mixed, (size_t) sk::kFusedGrWideT * N * 4, "head_mixed");
    dev((void**) &p.head_logits, (size_t) sk::kFusedGrWideT * n_vocab_ * 4, "head_logits");
    dev(&p.xil, (int64_t) sk::native_q8_1_il_bytes((int) zmax, (int) sk::kFusedGrMaxT), "xil");
    dev((void**) &p.plan_dev, (size_t) plan_words * 4, "plan_dev");
    if (pf_fring_slots_ == 0)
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
    dev((void**) &p.xbf, (size_t) PF * N * 2, "bf16 activation image");
    dev((void**) &p.hc_xn16, has_hc ? (size_t) GRB * HC * N * 2 : 0, "hc_xn16");
    dev((void**) &p.hc_lo16, has_hc ? (size_t) GRB * g.hc_lr * 2 : 0, "hc_lo16");
    dev((void**) &p.hc_gated, has_hc ? (size_t) GRB * HC * N * 4 : 0, "hc_gated");
    dev((void**) &p.deq_w, (size_t) kPfDeqElems * 2, "deq_w");
    p.deq_cap = kPfDeqElems;
    dev((void**) &p.bounds_dev, 2 * sizeof(int32_t), "gemm bounds");
    if (pf_i8_) dev(&p.scratch_i8, sk::native_expert_i8_scratch_bytes(pf_wave_entries_, pf_wave_, g.n_ff), "int8 expert scratch");
    // The FP16 tensor-core FFN works in the plan's sorted ENTRY space, so these are sized by the wave's entry
    // cap rather than by the chunk's rows: the gathered activations, the gate/up product, its FP16 SwiGLU, and
    // the down product before the scatter back into token-major parts rows.
    // §334-C1 Step 2: when the fused prompt kernels cover every layer, the FP16 tensor-core FFN's entry-space trio
    // (xf / gu_out / hh: 180 MiB at wave_entries 16,384 on this geometry) is never touched and p.dm is reused as the
    // fused down product.  The fused arm pays act_bytes(rows, n_embd) + act_bytes(wave_entries, n_ff) + the group
    // tables instead: net -147 MiB at the shipped geometry, which is what keeps live_slots off the floor.
    pf_fused_all_ = false;
    if (pf_fused_on()) {
        const sk::cpu::ExpertLayout& xl = sk::cpu::expert_layout();
        pf_fused_all_ = xl.native && xl.n_layers > 0 && (int64_t) xl.fmt.size() >= xl.n_layers;
        int n_sup = 0, n_fold = 0;
        for (int64_t l = 0; l < xl.n_layers; ++l) {
            const sk::cpu::NativeFmt& fl = xl.fmt[(size_t) l];
            if (pf_fused_layer_ok(fl)) ++n_sup;
            else pf_fused_all_ = false;
            if (fl.had_gu || fl.had_d) ++n_fold;
        }
        if (!pf_fused_printed_) {
            pf_fused_printed_ = true;
            std::fprintf(stderr, "pf fused layers: covered %d of %lld  native_supported %d  hadamard-folded %d\n",
                         pf_fused_all_ ? (int) xl.n_layers : 0, (long long) xl.n_layers, n_sup, n_fold);
            std::fflush(stderr);
        }
    }
    if (!pf_fused_all_) {
        dev((void**) &p.xf, (size_t) pf_wave_entries_ * N * 2, "fp16 entry activations");
        dev((void**) &p.gu_out, (size_t) pf_wave_entries_ * 2 * g.n_ff * 4, "fp16 gate/up product");
        dev((void**) &p.hh, (size_t) pf_wave_entries_ * g.n_ff * 2, "fp16 swiglu image");
    }
    // §334-C1 Step 3: with the zero-host-sync arm, experts_native works in the LAYER's entry space (fused::group
    // groups all rows*K pairs at once), so dm/ha/scratch widen from the wave's cap to the chunk's, and the arm adds
    // group()'s two maps plus the cross-layer blob ring and its events.  The wave ring and its pinned host twin are
    // not allocated at all: the wave loop never runs on this arm.
    const int64_t pf_f_rows = pf_fring_slots_ ? capE : pf_wave_entries_;
    dev((void**) &p.dm, (size_t) pf_f_rows * N * 4, "fp16 down product");
    if (pf_fused_all_) {
        dev(&pf_fused_xa, (size_t) strata::prefill::fused::act_bytes((int64_t) pf_rows_, (int64_t) g.n_embd),
            "fused int8 activations");
        dev(&pf_fused_ha, (size_t) strata::prefill::fused::act_bytes(pf_f_rows, (int64_t) g.n_ff),
            "fused int8 swiglu image");
        dev(&pf_fused_scratch,
            (size_t) strata::prefill::fused::group_bytes(pf_f_rows, pf_fring_slots_ ? (int) NE : (int) pf_wave_),
            "fused group tables");
        if (pf_fring_slots_ > 0) {
            dev(&pf_fused_slot, (size_t) capE * 4, "fused pair -> dm row map");
            dev(&pf_fused_src, (size_t) capE * 4, "fused dm row -> token map");
            dev(&pf_fring, (size_t) pf_fring_slots_ * pf_slot_bytes_, "fused cross-layer blob ring");
            // Pinned host staging for source ranges the arena did not register: a pageable DMA runs at a fraction of
            // the link, so those blobs are memcpy'd here and the DMA reads pinned memory.  Host RAM, not card RAM;
            // 2 x the device ring so a staging slot is free by the issue bound (see pf_issue).
            // §336-B1 (3): the pin is LAZY at PF_BORROW=1.  Every banked board reports host_staged == 0 across all
            // 168,104 blobs (ArenaExpertSource registers 100 pct of the source ranges), so this buffer is never
            // touched - yet it cost 1,192.8 MiB of cudaMallocHost = 517 ms on the PRIME open, every open.  pf_issue
            // pins it on the first blob whose source range turns out not to be registered; the copy then takes the
            // identical path it took when the eager pin succeeded.  PF_BORROW=0 keeps the eager pin, here, at the
            // shipped point in the allocation sequence.
            if (!pf_borrow_) {
                if (pf_pinring_) {
                    // §335-P2B(a): the same pinned buffer every pass, instead of a fresh 1,192.8 MiB pin per open.
                    pf_hring = pf_pin_ring_get((size_t) (2 * pf_fring_slots_) * pf_slot_bytes_, err);
                    if (pf_hring == nullptr) return false;
                } else if (!pf_hring) {
                    if (cudaMallocHost((void**) &pf_hring, (size_t) (2 * pf_fring_slots_) * pf_slot_bytes_) != cudaSuccess) {
                        err = "bulk: the fused pinned staging ring failed";
                        return false;
                    }
                }
            }
            pf_f_ev_copy = new cudaEvent_t[pf_fring_slots_];
            pf_f_ev_calc = new cudaEvent_t[pf_fring_slots_];
            for (int i = 0; i < pf_fring_slots_; ++i) {
                if (cudaEventCreateWithFlags(&pf_f_ev_copy[i], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&pf_f_ev_calc[i], cudaEventDisableTiming) != cudaSuccess) {
                    err = "bulk: the fused ring events failed";
                    return false;
                }
            }
            for (int i = 0; i < 4; ++i) {
                pin((void**) &pf_h_ids[i], (size_t) capE * 4, "fused router readback");
                if (cudaEventCreateWithFlags(&pf_ev_pub[i], cudaEventDisableTiming) != cudaSuccess) {
                    err = "bulk: the fused publish event failed";
                    return false;
                }
            }
        }
    }
    dev(&p.ple_scratch, has_ple ? (sk::ple_block_scratch_bytes() + hc_dim * 4) : 0, "ple scratch");
    // §335-P2A: the batched PLE block keeps its per-(token,stream) gate scalars in device memory; the
    // normalized rows reuse p.head_key, so this is the whole extra footprint of the ON arm.
    if (pf_batch_ple_ && has_ple) dev((void**) &pf_ple_gate, (size_t) PF * (size_t) HC * 4, "ple gate batch");
    // fused_gr_read_multi's scratch holds up to kFusedGrWideT tokens (fused_gr.hpp:72).
    dev((void**) &p.xn, has_hc ? (size_t) sk::kFusedGrWideT * HC * N * 4 : 0, "xn");
    pin((void**) &p.h_tok, (size_t) PF * 4, "h_tok");
    pin((void**) &p.h_step, (size_t) PF * sk::kStepCount * 4, "h_step");
    pin((void**) &p.h_pos, (size_t) PF * POSW * 4, "h_pos");
    pin((void**) &p.h_ids, (size_t) PF * K * 4, "h_ids");
    pin((void**) &p.h_w, (size_t) PF * K * 4, "h_w");
    if (has_ple) pin((void**) &p.h_ple, (size_t) PF * N * 4, "h_ple");
    else p.h_ple = nullptr;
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
    if (ok && !pf_borrow_ && pf_fring_slots_ == 0) {
        // §336-B1 (3): at PF_BORROW=1 this pin is lazy too.  The wave arm reads the staging ring only for a blob
        // whose source range the arena did not register, and host_staged has been 0 on every banked board; the
        // ring is pinned on the first wave that actually needs it (see the wave loop's issue block), on the
        // identical path.  PF_BORROW=0 pins it here, as shipped.
        // Pinned host staging ring for async PCIe Gen4 DMA of expert blobs (falls back to pageable if OOM).
        if (pf_pinring_) {
            // §335-P2B(a): reuse the shared buffer; a failure still degrades to pageable copies, as before.
            std::string rerr;
            p.h_ring = pf_pin_ring_get((size_t) pf_ring_slots_ * (size_t) pf_slot_bytes_, rerr);
            if (p.h_ring == nullptr) (void) cudaGetLastError();
        } else if (cudaHostAlloc((void**) &p.h_ring, (size_t) pf_ring_slots_ * (size_t) pf_slot_bytes_,
                                 cudaHostAllocDefault) != cudaSuccess) {
            p.h_ring = nullptr;
            (void) cudaGetLastError();
        }
    }
    if (p.h_plan) std::memset(p.h_plan, 0, (size_t) plan_words * 4);   // a plan slot that is never written reads as 0
    p.h_ptr = reinterpret_cast<unsigned long long*>(p.h_plan + p.ptr_off);
    if (!ok) { if (err.empty()) err = "bulk: allocation failed"; return false; }

    // The footprint census, by lifetime class, 256 B per buffer: every buffer starts on a slot boundary, which is
    // what lets the same layout be carved out of the expert tier's slot arena.  Printed at every open and at
    // every fit retry, because §336-B1's whole claim is arithmetic a reader can check against the §329 census.
    pf_sum_persist_ = pf_sum_qsa_ = pf_sum_gdn_ = pf_sum_moe_ = pf_sum_shared_ = 0;
    for (const PfReq& r : pf_reqs_) {
        const int64_t b = (int64_t) ((r.bytes + 255) & ~(size_t) 255);
        switch (r.cls) {
            case kPfQsa:    pf_sum_qsa_    += b; break;
            case kPfGdn:    pf_sum_gdn_    += b; break;
            case kPfMoe:    pf_sum_moe_    += b; break;
            case kPfShared: pf_sum_shared_ += b; break;
            default:        pf_sum_persist_ += b; break;
        }
    }
    // QSA, GDN and MOE never live beside each other; the shared expert does live beside MOE (its own stream), so
    // the arena is the largest of the three phase footprints with the shared expert's rows added to the FFN one.
    pf_arena_bytes_ = std::max(pf_sum_qsa_, std::max(pf_sum_gdn_, pf_sum_moe_ + pf_sum_shared_));
    pf_need_bytes_ = pf_sum_persist_ + pf_arena_bytes_;
    pf_plan_rows_ = pf_rows_;
    std::fprintf(stderr,
                 "pf footprint (§336-B1): rows %lld  persistent %lld MiB  qsa %lld MiB  gdn %lld MiB  moe %lld MiB"
                 "  shared %lld MiB  arena %lld MiB  total_need %lld MiB  (%lld B/row)\n",
                 (long long) pf_rows_, (long long) (pf_sum_persist_ >> 20), (long long) (pf_sum_qsa_ >> 20),
                 (long long) (pf_sum_gdn_ >> 20), (long long) (pf_sum_moe_ >> 20),
                 (long long) (pf_sum_shared_ >> 20),
                 (long long) (pf_arena_bytes_ >> 20), (long long) (pf_need_bytes_ >> 20),
                 (long long) (pf_need_bytes_ / (pf_rows_ > 0 ? pf_rows_ : 1)));
    std::fflush(stderr);
    return true;
}

// §446 (M6-Win3): the demand-aware tier-keep ask, declared in composition.hpp.  Pure - no env, no model,
// no CUDA - so the --unit suite grades the whole table with zero VRAM (the bulk_open site feeds it
// hg_env's raw value and the live tier bytes).
int64_t v2_auto_pf_tier_keep_mib(int64_t tier_bytes, int64_t env_mib, bool env_set) {
    if (env_set) return env_mib;                                  // explicit env always wins verbatim
    if (tier_bytes > (8192ll << 20)) return tier_bytes >> 20;     // 24 GB+ cards: the tier's own MiB
    return 4086;                                                  // 12 GB fleet: the shipped §335-P2B-2 default
}

// §336-B1 (2): zero-copy borrow of the expert tier's tail.  The §329 release pays a device sync plus a VMM unmap
// at open (148 ms, 758 ms on the PRIME chunk) and a map + grow + refill at close (143 ms, 359 ms PRIME) so that
// ~45 cudaMalloc/cudaFree pairs can find ~4 GiB beside the tier.  The tier's tail bytes ARE that memory: park
// the residency table below the borrow line and bump-allocate the pass out of the tail, and the open costs one
// sync plus arithmetic.  Nothing is unmapped, so the close has no grow at all - only the blobs that lived in the
// borrowed slots have to come back, and the residency service refills exactly those over the pinned DMA path.
// The tier's addresses never move, so nothing that holds an address into it goes stale.
bool CompositionHook::borrow_expert_tail(int64_t keep_slots, std::string& err) {
    sc::ExpertCache& xc = model_->experts();
    if (!xc.valid() || !xc.segmented() || xc.slots() <= 0 || xc.bytes() < pf_need_bytes_) return false;
    if (keep_slots < 0 || keep_slots >= xc.slots()) return false;   // nothing kept, or nothing to lend
    if (res_owner_ && res_svc_.async_pending()) {
        if (!res_svc_.drain_async(xc, res_, err)) return false;
        if (whole_step_graph_ || route_prior_ > 0.0f) res_dirty_ = true;
    }
    // No decode kernel may still be reading the slots about to be overwritten.  This is the same device sync the
    // §329 release pays inside shrink_segments(); it is the one cost the borrow cannot avoid.
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "bulk borrow: the device sync failed"; return false; }
    const int64_t avail = xc.bytes() - (int64_t) xc.slot_offset(keep_slots);
    if (avail < pf_need_bytes_) return false;
    pf_borrow_base_ = xc.device_slot((int32_t) keep_slots);
    if (pf_borrow_base_ == nullptr) { err = "bulk borrow: the tier gave no address for its tail"; return false; }
    pf_borrow_bytes_ = avail;
    // The tail's blobs stop being readable, cleanly: the cache drops their entries and parks every layer's
    // admission cursor at its live ceiling (so admit() cannot hand out a borrowed slot), and the hook's own
    // residency mirror follows.  keep_slots == 0 is the §325 full release: the shipped path calls
    // clear_residency() there, so the borrow calls the same thing.
    if (keep_slots > 0) {
        xc.invalidate_residency_at_or_above(keep_slots);
        for (auto& r : res_)
            if (r >= keep_slots) r = sc::kNotResident;
        res_svc_.invalidate_at_or_above(keep_slots);   // §336-C2 (3): plus a batch whose publish is pending
    } else {
        xc.clear_residency();
        std::fill(res_.begin(), res_.end(), sc::kNotResident);
        res_svc_.invalidate_at_or_above(0);
    }
    if (route_prior_ > 0.0f || whole_step_graph_) res_dirty_ = true;   // §331f / M15: the borrowed tier is not the tier the router reads
    tier_borrowed_ = true;
    tier_kept_slots_ = keep_slots;
    std::fprintf(stderr,
                 "bulk: borrowed expert tier tail (§336-B1): %lld of %lld slots kept (%lld MiB), %lld slots / "
                 "%lld MiB borrowed for the pass (need %lld MiB, arena %lld MiB); resident %lld; no unmap, no cudaMalloc\n",
                 (long long) keep_slots, (long long) xc.slots(), (long long) (xc.bytes_of(keep_slots) >> 20),
                 (long long) (xc.slots() - keep_slots), (long long) (avail >> 20),
                 (long long) (pf_need_bytes_ >> 20), (long long) (pf_arena_bytes_ >> 20),
                 (long long) xc.resident());
    std::fflush(stderr);
    return true;
}

bool CompositionHook::bulk_alloc(std::string& err) {
    if (pf_plan_rows_ != pf_rows_ && !pf_plan_buffers(err)) return false;
    Pf& p = *pf_;
    const sc::ModelGeometry& g = model_->geometry();
    const int64_t K = topk_, NE = g.n_expert, NFF = g.n_ff;   // the probe print's geometry line
    bool ok = true;
    pf_alloc_dev_ = 0;
    // §336-B1: commit the plan.  PF_BORROW=0, or a tier with nothing to lend: the shipped per-buffer cudaMalloc,
    // in the shipped order.  PF_BORROW=1: one bump pass over the borrowed tail - the persistent set first, then
    // the layer-phase unions inside one arena (QSA, GDN and the routed MoE union share the arena's base because
    // only one is live at a time; the shared expert's union sits after the routed extent, the window it shares).
    if (tier_borrowed_) {
        uint8_t* cur = pf_borrow_base_;
        for (const PfReq& r : pf_reqs_) {
            if (r.cls != kPfPersist) continue;
            if (r.bytes == 0) { *r.dst = nullptr; continue; }
            *r.dst = (void*) cur; cur += (int64_t) ((r.bytes + 255) & ~(size_t) 255);
        }
        uint8_t* arena = (uint8_t*) (((uintptr_t) cur + 255) & ~(uintptr_t) 255);
        int64_t off[5] = {0, 0, 0, 0, 0};
        off[kPfShared] = pf_sum_moe_;   // the shared expert's rows sit after the routed extent: the two are live
                                        // together, and the arena is sized for exactly that window
        for (const PfReq& r : pf_reqs_) {
            if (r.cls == kPfPersist) continue;
            if (r.bytes == 0) { *r.dst = nullptr; continue; }
            *r.dst = (void*) (arena + off[r.cls]);
            off[r.cls] += (int64_t) ((r.bytes + 255) & ~(size_t) 255);
        }
        cur = arena + pf_arena_bytes_;
        pf_alloc_dev_ = (int64_t) (cur - pf_borrow_base_);
        if (pf_alloc_census_)
            for (const PfReq& r : pf_reqs_) pf_alloc_tab_.emplace_back(r.what, (int64_t) r.bytes);
        if (off[kPfQsa] > pf_arena_bytes_ || off[kPfGdn] > pf_arena_bytes_ ||
            off[kPfMoe] > pf_sum_moe_ || off[kPfShared] > pf_arena_bytes_ ||
            pf_alloc_dev_ > pf_borrow_bytes_) {
            err = "bulk borrow: the pass's plan does not fit the borrowed tier tail";
            return false;
        }
        // v0.2.1 F5: idle VRAM slack during ST_QSA (past the kPfQsa footprint, all the way to the borrowed
        // tail's end).  Zero extra VRAM allocated; cleared in bulk_free_buffers().
        pf_qsa_slack_base_ = arena + off[kPfQsa];
        pf_qsa_slack_bytes_ = (int64_t) ((pf_borrow_base_ + pf_borrow_bytes_) - pf_qsa_slack_base_);
    } else {
        auto dev = [&](void** dst, size_t bytes, const char* what) {
            if (bytes == 0) { *dst = nullptr; return; }
            pf_alloc_dev_ += (int64_t) bytes;
            if (pf_alloc_census_) pf_alloc_tab_.emplace_back(what, (int64_t) bytes);
            if (cudaMalloc(dst, bytes) != cudaSuccess) { *dst = nullptr; err = std::string("bulk: ") + what + " failed"; ok = false; }
        };
        for (const PfReq& r : pf_reqs_) dev(r.dst, r.bytes, r.what);
        // v0.2.1 F5: when PF_BORROW=0, p.dm (kPfMoe) is 100% idle during ST_QSA.
        const int64_t pf_f_rows = pf_fring_slots_ ? (pf_rows_ * K) : pf_wave_entries_;
        pf_qsa_slack_base_ = (ok && p.dm) ? (uint8_t*) p.dm : nullptr;
        pf_qsa_slack_bytes_ = (ok && p.dm) ? (int64_t) pf_f_rows * g.n_embd * 4 : 0;
    }
    // v0.2.1 Phase 1b: persistent pinned host staging for F5 remapped granule page tables (0 B when OFF).
    // Disjoint slice per (qsa_i, seg_idx) so cudaMemcpyAsync stays genuinely non-blocking across all 12 QSA
    // layers and all segments without host sync or aliasing.  Non-fatal on failure (falls back to HOST=true).
    if (pf_stage_pt_host_) { cudaFreeHost(pf_stage_pt_host_); pf_stage_pt_host_ = nullptr; }
    pf_stage_pt_granules_ = 0;
    pf_stage_pt_max_segs_ = 0;
    if (ok && pf_stage_basin_ && n_qsa_ > 0 && sh_.page_size > 0 && cfg_.max_cells > 0) {
        const int max_segs = 4;
        const int64_t max_gran = (cfg_.max_cells + sh_.page_size - 1) / sh_.page_size;
        const size_t pt_bytes = (size_t) n_qsa_ * (size_t) max_segs * (size_t) max_gran * sizeof(int32_t);
        if (cudaHostAlloc((void**) &pf_stage_pt_host_, pt_bytes, cudaHostAllocDefault) == cudaSuccess) {
            pf_stage_pt_granules_ = max_gran;
            pf_stage_pt_max_segs_ = max_segs;
        } else {
            cudaGetLastError();
            pf_stage_pt_host_ = nullptr;
        }
    }
    // M12-B: per-pass LoRA scratch (allocated directly ONLY when lora_->active(), 0 B when OFF).
    if (ok && lora_ != nullptr && lora_->active()) {
        const int64_t rmax = std::max<int64_t>(1, lora_->max_rank());
        const size_t id_bytes = (size_t) std::max<int64_t>(1, n_visits_) * (size_t) pf_rows_ * sizeof(int32_t);
        const size_t tmp_bytes = (size_t) std::max<int64_t>(pf_rows_, 3 * (int64_t) sk::kVerifyMaxT) * (size_t) rmax * sizeof(float);
        const size_t moe_tmp_bytes = (size_t) pf_rows_ * (size_t) std::max<int64_t>(1, K) * (size_t) rmax * sizeof(float);
        if (cudaHostAlloc((void**) &p.h_row_lora, id_bytes, cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc((void**) &p.row_lora, id_bytes) != cudaSuccess ||
            cudaMalloc((void**) &p.lora_tmp, tmp_bytes) != cudaSuccess ||
            cudaMalloc((void**) &p.lora_sh_tmp, tmp_bytes) != cudaSuccess ||
            cudaMalloc((void**) &p.lora_moe_tmp, moe_tmp_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "bulk: LoRA scratch allocation failed";
            ok = false;
        }
    }
    if (ok) {
        cublasHandle_t ch = nullptr;
        if (cublasCreate(&ch) != CUBLAS_STATUS_SUCCESS) { err = "bulk: cublasCreate failed"; ok = false; }
        else { cublasSetMathMode(ch, CUBLAS_DEFAULT_MATH); p.cublas = ch; }
        for (int i = 0; i < pf_ring_depth_; ++i) {
            if (cudaEventCreate(&p.ev_copy[i]) != cudaSuccess) ok = false;
            if (cudaEventCreate(&p.ev_calc[i]) != cudaSuccess) ok = false;
        }
        if (cudaEventCreate(&p.ev_expert_a) != cudaSuccess) ok = false;
        if (cudaEventCreate(&p.te0) != cudaSuccess) ok = false;
        if (cudaEventCreate(&p.te1) != cudaSuccess) ok = false;
        if (cudaEventCreate(&p.ev_expert_b) != cudaSuccess) ok = false;
        if (cudaEventCreate(&p.cs0) != cudaSuccess) ok = false;      // §328 B1: the copy stream's span markers
        if (cudaEventCreate(&p.cs1) != cudaSuccess) ok = false;
        p.pf_stage_slots = std::max<int>(50, (int) (2 * n_visits_ + 4));
        for (int k = 0; k < Pf::pf_n_stage_ && ok; ++k) {
            p.st_a[k].assign((size_t) p.pf_stage_slots, nullptr);
            p.st_b[k].assign((size_t) p.pf_stage_slots, nullptr);
            for (int i = 0; i < p.pf_stage_slots; ++i) {
                // Timing events, created only for the probe arm: the shipped path never sees them.
                if (pf_stage_ && (cudaEventCreate(&p.st_a[k][i]) != cudaSuccess ||
                                  cudaEventCreate(&p.st_b[k][i]) != cudaSuccess)) { ok = false; break; }
            }
        }
        p.seen_blob.assign((size_t) g.n_layers * (size_t) NE, 0);
        if (stream_prio_) {
            // M13-B: the ring's H2D stream is background DMA - the least priority tier, so a prefill wave's
            // copies queue behind a greatest-priority decode window instead of ahead of it.
            if (cudaStreamCreateWithPriority(&p.copy_stream, cudaStreamNonBlocking, stream_prio_least_) != cudaSuccess) ok = false;
        } else {
            if (cudaStreamCreateWithFlags(&p.copy_stream, cudaStreamNonBlocking) != cudaSuccess) ok = false;
        }
        const int32_t ones[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        if (cudaMemcpy(p.keep_dev, ones, sizeof ones, cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
    }
    if (!ok) { if (err.empty()) err = "bulk: allocation failed"; return false; }
    if (pf_probe_)
        std::fprintf(stderr, "pf probe alloc: rows %lld device %lld MiB (%lld B/row) pinned %lld MiB  "
                             "geom N %lld HC %lld K %lld NE %lld NFF %lld layers %lld  ring %lld x %lld B\n",
                     (long long) pf_rows_, (long long) (pf_alloc_dev_ >> 20), (long long) (pf_alloc_dev_ / pf_rows_),
                     (long long) (pf_alloc_pin_ >> 20),
                     (long long) g.n_embd, (long long) g.hc, (long long) K, (long long) NE, (long long) NFF,
                     (long long) g.n_layers, (long long) pf_ring_slots_, (long long) pf_slot_bytes_);
    if (pf_alloc_census_) {
        // §329 anatomy: every buffer the pass asks for, biggest first.  Run the census at two row counts and
        // difference per buffer: the slope is that buffer's per-row price, the intercept is its fixed price.
        auto tab = pf_alloc_tab_;
        std::sort(tab.begin(), tab.end(), [](const std::pair<std::string, int64_t>& a,
                                             const std::pair<std::string, int64_t>& b) { return a.second > b.second; });
        sc::ExpertCache& xc = model_->experts();
        size_t cf = 0, ct = 0;
        cudaMemGetInfo(&cf, &ct);
        std::fprintf(stderr, "pf alloc census: rows %lld device %lld MiB pinned %lld MiB free %zu MiB of %zu MiB  "
                             "tier slots %lld/%lld stride %lld B segment %lld MiB mapped %lld MiB\n",
                     (long long) pf_rows_, (long long) (pf_alloc_dev_ >> 20), (long long) (pf_alloc_pin_ >> 20),
                     cf >> 20, ct >> 20,
                     (long long) (xc.valid() ? xc.slots() : -1), (long long) (xc.valid() ? xc.full_slots() : -1),
                     (long long) (xc.valid() ? xc.bytes_of(1) : -1), (long long) (xc.valid() ? xc.segment_bytes() >> 20 : -1),
                     (long long) (xc.valid() ? xc.mapped_bytes() >> 20 : -1));
        for (size_t i = 0; i < tab.size(); ++i)
            std::fprintf(stderr, "pf alloc  %-24s %11lld B %9lld B/row\n", tab[i].first.c_str(),
                         (long long) tab[i].second, (long long) (tab[i].second / (pf_rows_ > 0 ? pf_rows_ : 1)));
    }
    return true;
}

// ------------------------------------------------------------------ the pass ---------------------------------------------------------------

// §336-C2 (2), amended per the Architect's ruling on the 336-C2 packet: the wrapper.  `bulk_prefill_range`
// below is the chunk body; this is the only thing between a caller and it, and it forwards.
//
// WHY THE FIRST SHAPE WAS WRONG.  The first implementation ran the chunk as TWO ranges - [pos0, pos0+snap_at)
// then [pos0+snap_at, pos0+n) - with `save_state` between them.  That is byte-correct (gate (c) passed: the
// mid-chunk block equalled the shipped save at the same boundary, 66,314,312 B, sha256 1b8b5dea...) and it is
// also, as measured on the 336-C2 board, the whole regression: two ranges are two complete 48-layer passes, so
// PRIME went chunks 18 -> 34, layers 864 -> 1,632, streamed blobs +402,946, chunks-phase +1,585 ms to buy a
// 629 ms tail window.  Padding the 58-row tail range up to pf_wmma_min_ would still have double-streamed.
//
// WHAT THE SINGLE PASS DOES INSTEAD.  One pass over all n rows: every stateless projection (QKV, O, HC, FFN,
// router, shared expert) and every routed expert runs ONCE, and the routed-expert PCIe stream happens ONCE.
// Only the three ops that are genuinely sequential in rows split at the boundary - the PLE history advance, the
// GDN conv + recurrence, the QSA indexer append - and each layer lifts its own durable slice into the caller's
// block at save_state's offsets at the moment its first half finishes.  That is sound because all three are
// documented to leave their state exactly as row-at-a-time calls would (native_qsa_indexer_append_batch:
// "leaving the buffers exactly as n calls of the single append in order would"; native_ple_postops_batch:
// "element for element the arithmetic of T calls of native_ple_postops with the history advanced after each"),
// and the shipped pass already calls the GDN pair once per GB block with the state carried between blocks - an
// interior split is the same arithmetic at a smaller block.  What must NOT split is any GEMM: a sub-64-row GEMM
// falls off the tensor-core path, which is why the projections stay on the full block and only the stateful
// kernels take the halves.  Gate (c) is what proves every per-layer slice offset is right.
bool CompositionHook::bulk_prefill(int64_t stream_id, const int32_t* tokens, int64_t n, int64_t pos0,
                                   cudaStream_t s, std::string& err, int64_t logits_stride,
                                   void (*on_logits)(void* ctx, int64_t abs_pos, const float* logits),
                                   void* cb_ctx, int64_t snap_at, void* snap_host, const BulkTapCapture* tap_cap,
                                   const BulkVisionChunk* vision_chunk,
                                   int loop_passes, bool seen_end_think_before) {
    if (snap_host != nullptr && (snap_at <= 0 || snap_at >= n)) {
        // A block with no interior boundary is a caller bug, and silently skipping the capture would hand
        // ck_save an uninitialised block.  Refuse loudly instead.
        err = "bulk_prefill: snap_at must be inside (0, n) when a snapshot block is supplied (snap_at " +
              std::to_string(snap_at) + ", n " + std::to_string(n) + ")";
        return false;
    }
    // §347 M3-1: the single-slot call is a one-segment sweep.  off stays 0 and every per-segment loop has
    // exactly one iteration, so the launch sequence below is the shipped pass, byte for byte.
    PfSeg sg;
    sg.stream_id = stream_id;
    sg.tokens = tokens;
    sg.n = n;
    sg.pos0 = pos0;
    sg.snap_at = snap_at;
    sg.snap = snap_host != nullptr ? (char*) snap_host : nullptr;
    sg.snap_on = snap_host != nullptr;
    sg.logits_stride = logits_stride;
    sg.on_logits = on_logits;
    sg.cb_ctx = cb_ctx;
    // v0.3.5 V1 (the Architect's public-API ruling): the caller's vision descriptor lands on this segment's
    // private PfSeg, so the serve lane never touches the private struct.  A null descriptor leaves every field
    // at its default (no spans, no grid, no base cell) and the stream's mrope_delta at 0 - the shipped pass.
    if (vision_chunk != nullptr) {
        sg.mrope_thw = vision_chunk->mrope_thw;
        sg.mrope_base_cell = vision_chunk->base_cell;
        sg.mrope_span_cells = vision_chunk->span_cells;
        sg.img_spans = vision_chunk->img_spans;
        sg.n_img_spans = vision_chunk->n_img_spans;
    }
    sg.loop_passes = loop_passes;
    sg.seen_end_think_before = seen_end_think_before;
    std::vector<PfSeg> segs(1, sg);
    return bulk_prefill_multi_range(segs, s, err, tap_cap);
}

// §347 M3-1: the coalesced entry.  BulkSegment -> PfSeg (the stream pointers and buffer offsets resolve
// inside multi_range, where streams_ is in scope); each segment carries its own head law (logits_stride /
// on_logits / cb_ctx), so a probe can score per-segment logits exactly as the single-slot call does.
bool CompositionHook::bulk_prefill_multi(const std::vector<BulkSegment>& in, cudaStream_t s, std::string& err,
                                         const BulkTapCapture* tap_cap) {
    std::vector<PfSeg> segs;
    segs.reserve(in.size());
    for (const BulkSegment& b : in) {
        if (b.snap_host != nullptr && (b.snap_at <= 0 || b.snap_at >= b.n)) {
            err = "bulk_prefill_multi: snap_at must be inside (0, n) when a snapshot block is supplied (snap_at " +
                  std::to_string(b.snap_at) + ", n " + std::to_string(b.n) + ")";
            return false;
        }
        PfSeg sg;
        sg.stream_id = b.stream_id;
        sg.tokens = b.tokens;
        sg.n = b.n;
        sg.pos0 = b.pos0;
        sg.snap_at = b.snap_at;
        sg.snap = b.snap_host != nullptr ? (char*) b.snap_host : nullptr;
        sg.snap_on = b.snap_host != nullptr;
        sg.logits_stride = b.logits_stride;
        sg.on_logits = b.on_logits;
        sg.cb_ctx = b.cb_ctx;
        // v0.3.5 V1 (the Architect's public-API ruling): every BulkSegment carries its own vision descriptor
        // (BulkSegment::vision), copied into the private PfSeg exactly as the single-slot entry copies its
        // trailing parameter.  A null descriptor is the shipped pure-text segment.
        if (b.vision != nullptr) {
            sg.mrope_thw = b.vision->mrope_thw;
            sg.mrope_base_cell = b.vision->base_cell;
            sg.mrope_span_cells = b.vision->span_cells;
            sg.img_spans = b.vision->img_spans;
            sg.n_img_spans = b.vision->n_img_spans;
        }
        sg.loop_passes = b.loop_passes;
        sg.seen_end_think_before = b.seen_end_think_before;
        segs.push_back(sg);
    }
    return bulk_prefill_multi_range(segs, s, err, tap_cap);
}

bool CompositionHook::bulk_prefill_multi_range(const std::vector<PfSeg>& segs_in, cudaStream_t s, std::string& err,
                                               const BulkTapCapture* tap_cap) {
    if (!pf_) { err = "bulk_prefill: the pass is not open"; return false; }
    if (segs_in.empty()) { err = "bulk_prefill: no segments"; return false; }
    std::vector<PfSeg> segs = segs_in;
    int64_t n = 0;
    for (PfSeg& sg : segs) {
        if (sg.n <= 0) { err = "bulk_prefill: n is out of range"; return false; }
        auto it = sm().find(sg.stream_id);
        if (it == sm().end()) { err = "bulk_prefill: the stream is not bound"; return false; }
        sg.c = &it->second;
        if (sg.c->pos_next != sg.pos0) {
            err = "bulk_prefill: stream " + std::to_string(sg.stream_id) + " is at cell " +
                  std::to_string(sg.c->pos_next) + ", the pass was asked for " + std::to_string(sg.pos0);
            return false;
        }
        if (sg.snap != nullptr && (sg.snap_at <= 0 || sg.snap_at >= sg.n)) {
            err = "bulk_prefill: snap_at must be inside (0, n) when a snapshot block is supplied (snap_at " +
                  std::to_string(sg.snap_at) + ", n " + std::to_string(sg.n) + ")";
            return false;
        }
        sg.snap_on = sg.snap != nullptr;
        sg.off = n;
        n += sg.n;
    }
    for (size_t i = 0; i < segs.size(); ++i)
        for (size_t j = i + 1; j < segs.size(); ++j)
            if (segs[i].stream_id == segs[j].stream_id) {
                err = "bulk_prefill: two segments name the same stream"; return false;
            }
    if (n > pf_rows_) { err = "bulk_prefill: n is out of range"; return false; }
    const sc::ModelGeometry& g = model_->geometry();
    const bool has_hc = g.has_hyper_connections();
    const bool has_idx = g.has_indexer();
    const bool gdn_silu = model_->runtime_geometry().gdn_silu_gate;
    const float eps = (float) g.rms_eps;
    const int64_t N = g.n_embd, HC = g.hc, K = topk_, NE = g.n_expert, NFF = g.n_ff, NFF_SH = g.n_ff_shexp;
    const int64_t NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv, IQ = g.idx_q_heads, ID = g.idx_key_dim;
    const int64_t C = g.ssm_conv_channels, ZV = g.ssm_value_dim, HV = g.ssm_v_heads, HK = g.ssm_k_heads;
    const int64_t POSW = NH + NKV + IQ, capE = pf_rows_ * K;
    const int64_t GB = std::min<int64_t>(kPfGdnBlock, pf_rows_);
    const int64_t GRB = std::min<int64_t>(kPfGrBlock, pf_rows_);
    Pf& p = *pf_;
    const bool ple_open = this->ple_open();
    if (p.cublas) cublasSetStream((cublasHandle_t) p.cublas, s);

    // ---- v0.3.5 V1.3: interleaved M-RoPE for the chunk ----------------------------------------------------
    // An SVE1 image interleaves (t, h, w) rotary triples into the prompt's rows (the mtmd law: t = p,
    // h = p + y, w = p + x) and the stream's rotary positions then run max(t, h, w) - t*h*w behind its cell
    // indices for good (a single-frame (1, h, w) grid: max(h, w) - h*w).  Cells stay cells everywhere - relative_pos_device, h_step_, the page tables, the range
    // checks and the pos_base % idx_block law all keep naming KV cells - and only the RoPE angle moves.  With no
    // image span anywhere and every stream's mrope_delta 0 (the shipped pure-text pass) the block below builds
    // nothing: the chunk's table pointer stays null exactly as in 0.3.4, mrope_pos_base stays 0 at every
    // native_qsa_indexer_append_batch call, the staging below keeps its shipped lines, and no delta moves.
    //
    // With an image (or a stream whose rotary positions are already shifted) the chunk needs a table: the rope
    // kernels resolve the position they are given through strata::kernels::mrope_pos(tab, staged, pair), and the
    // indexer's completed blocks through tab[pos_base + idx_block*b], so the staged values become KEYS into one
    // chunk-local device table and the table holds the true rotary triples (the values the angles come from).
    // Two streams in one chunk share cell indices, so the table is SLICED: every segment gets its own row region
    // [mrope_row_off, mrope_row_off + n) and its own idx_block-aligned block region, all DISJOINT and all above
    // index 0 - index 0 stays the (0, 0, 0) identity entry the p0 == 0 arm (append_first) reads for cell 0's zero
    // angle, which is also why a chunk that STARTS at cell 0 while its stream already carries a shift is refused.
    // A segment with no image inside a table chunk takes the table law too (the chunk names one table to every
    // launch it enqueues, so the law can only be chunk-wide): its triples are (v, v, v) with v the cell of
    // a row and the shifted base of a block, which resolves to exactly the angle the shipped pass computed, so a
    // mixed chunk cannot move a pure-text stream's logits by one bit.
    //
    // The descriptor is the PUBLIC BulkVisionChunk (the Architect's ruling: the serve lane reaches it through
    // bulk_prefill's trailing parameter and BulkSegment::vision, never through the private PfSeg).  It may
    // describe a whole prompt that runs over several chunks: the pass maps every span's cells
    // [base_cell + seg_off, + n_rows) onto this segment's rows, stages only the spans this chunk covers WHOLE,
    // ignores the spans that belong to the chunks before and after it (their rotary advance already rode the
    // stream's mrope_delta), and refuses a span it covers only partly - so a chunked prompt is chunked at its
    // image span boundaries.
    //
    // v0.3.5 Lane 1b (V1c): the table travels as an argument.  chunk_mtab below is the pointer every rope and
    // indexer launch of THIS chunk names, so a kernel this pass enqueues can never read the table another stream's
    // pass owns, and nothing has to be armed or unbound: the pass neither reads nor writes the process-global
    // table slot, and a pure-text chunk is simply chunk_mtab == nullptr - the shipped law.  The guard that used to
    // arm that slot for a whole chunk (its arm() bookkeeping and its destructor sync) is gone: naming the table per
    // launch is what keeps one stream's table off another stream's launches.
    const int64_t RB = sh_.idx_block > 0 ? (int64_t) sh_.idx_block : 1;
    bool mrope_table_mode = false;
    // v0.3.5 V1 (the Architect's public-API ruling) + the chunk-split fixup: one slice of one span of the
    // caller's descriptor, resolved onto one segment's rows.  The descriptor may describe a whole prompt that
    // runs over several chunks, so a slice lying wholly in another chunk is skipped here (that chunk stages
    // it), while a slice straddling this chunk's boundary is a refusal: the caller declares one span per chunk
    // with a patch_start slice of the image.  row0 is the SLICE's first row inside this segment, so segment row
    // t carries grid index patch_start + (t - row0), and the image's own cell - the rotary base every patch of
    // it shares - is sg.pos0 + row0 - patch_start.  A completed block's base cell can name a negative row
    // (cell_b = RB * b just below sg.pos0, t in [-(RB-1), -1]): when patch_start + t >= row0 that cell lies
    // inside this same image in the chunk that staged it earlier, and the triple built here agrees with the
    // triple that chunk staged for it.  Only a span completing its grid (patch_start + n_rows == t*h*w) moves
    // the stream's rotary delta.
    struct MappedSpan {
        int64_t row0 = 0;                    ///< the slice's first row inside this segment
        int64_t n_rows = 0;                  ///< its staged cells (the validated eff_rows of the slice, > 0)
        int64_t patch_start = 0;             ///< the grid index the slice starts at (0: whole image)
        int64_t t = 0, h = 0, w = 0;         ///< the vision reader's grid (the mtmd law's (t, h, w))
        const float* host_emb = nullptr;     ///< the caller-owned embedding, the slice's [n_rows][N] rows
    };
    std::vector<std::vector<MappedSpan>> mspans(segs.size());
    for (size_t si = 0; si < segs.size(); ++si) {
        const PfSeg& sg = segs[si];
        if (sg.n_img_spans < 0 || (sg.n_img_spans > 0 && (sg.img_spans == nullptr || sg.mrope_thw == nullptr))) {
            err = "bulk_prefill: an image span list or its (t, h, w) grid is missing"; return false;
        }
        if (sg.mrope_base_cell < 0 || sg.mrope_span_cells < 0) {
            err = "bulk_prefill: a vision chunk declares a negative base_cell or span_cells"; return false;
        }
        int64_t cov_cur = sg.mrope_base_cell;   // the descriptor is sorted: the cells its slices have covered
        for (int64_t k = 0; k < sg.n_img_spans; ++k) {
            const ImagePatchSpan& sp = sg.img_spans[k];
            const int64_t t = sg.mrope_thw[3 * k], h = sg.mrope_thw[3 * k + 1], w = sg.mrope_thw[3 * k + 2];
            const int64_t grid = (t > 0 && h > 0 && w > 0) ? t * h * w : 0;
            if (sp.seg_off < 0 || sp.n_rows < 0 || sp.host_emb == nullptr || grid <= 0 ||
                sp.patch_start < 0 || sp.patch_start >= grid) {
                err = "bulk_prefill: an image span is missing its embedding, has a (t, h, w) entry that is not "
                      "positive, or a patch_start outside its grid";
                return false;
            }
            // the slice's cells: n_rows, or every grid row from patch_start when the caller declares 0.
            const int64_t eff = sp.n_rows > 0 ? sp.n_rows : grid - sp.patch_start;
            if (eff <= 0 || sp.patch_start + eff > grid) {
                err = "bulk_prefill: an image span's row count runs past its grid (patch_start + n_rows must "
                      "stay within t*h*w)";
                return false;
            }
            const int64_t b = sg.mrope_base_cell + sp.seg_off, e = b + eff;   // the cells THIS slice covers
            if (b < cov_cur) {
                err = "bulk_prefill: an image span is out of row order or overlaps the span before it";
                return false;
            }
            if (sg.mrope_span_cells > 0 && e > sg.mrope_base_cell + sg.mrope_span_cells) {
                err = "bulk_prefill: an image span lies outside the cell range its descriptor declares";
                return false;
            }
            cov_cur = e;
            if (e <= sg.pos0 || b >= sg.pos0 + sg.n) continue;   // another chunk's slice: nothing to stage here
            if (b < sg.pos0 || e > sg.pos0 + sg.n) {
                err = "bulk_prefill: an image span slice starts before this chunk's first cell or runs past its "
                      "last cell - declare one span per chunk with a patch_start slice of the image";
                return false;
            }
            if (sp.patch_start > 0 && b != sg.pos0) {
                err = "bulk_prefill: an image span continuing from an earlier chunk must start its slice at "
                      "this chunk's first cell (the patch_start rows before it belong to the chunk before it)";
                return false;
            }
            if (sp.patch_start + eff < grid && e != sg.pos0 + sg.n) {
                err = "bulk_prefill: an image span whose slice is incomplete must end at this chunk's last cell "
                      "(the grid rows after it belong to the chunk after it)";
                return false;
            }
            mspans[si].push_back(MappedSpan{ b - sg.pos0, eff, sp.patch_start, t, h, w, sp.host_emb });
        }
        if (sg.c->mrope_delta > 0) {
            err = "bulk_prefill: stream " + std::to_string(sg.stream_id) + " has a positive mrope_delta " +
                  "(the interleaved M-RoPE law only shifts rotary positions backwards)";
            return false;
        }
        if (sg.pos0 == 0 && sg.c->mrope_delta != 0) {
            err = "bulk_prefill: stream " + std::to_string(sg.stream_id) + " starts a chunk at cell 0 while its "
                  "mrope_delta is " + std::to_string(sg.c->mrope_delta) + " (cell 0 is the (0, 0, 0) identity the "
                  "append_first arm reads, so a shifted chunk cannot start at it)";
            return false;
        }
        // Only a chunk that actually stages an image, or a stream that already carries a shift, leaves the
        // pure-text law: a descriptor whose spans all belong to other chunks changes nothing here.
        if (!mspans[si].empty() || sg.c->mrope_delta != 0) mrope_table_mode = true;
    }
    int64_t mrope_len = 0;
    if (mrope_table_mode) {
        int64_t cur = 1;                       // index 0 stays the identity triple (append_first reads it)
        for (PfSeg& sg : segs) {
            sg.mrope_table = true;
            sg.mrope_row_off = cur;
            cur += sg.n;
            int64_t p0s[2] = { sg.pos0, 0 }, ns[2] = { sg.n, 0 };
            const int halves = sg.snap_on ? 2 : 1;   // the mid-chunk capture splits the indexer append in two
            if (sg.snap_on) { ns[0] = sg.snap_at; p0s[1] = sg.pos0 + sg.snap_at; ns[1] = sg.n - sg.snap_at; }
            for (int h = 0; h < halves; ++h) {
                // native_qsa_indexer_append_batch's own block law (native_qsa_indexer.cu:434): the blocks it
                // launches are the ones whose last cell idx_block*b + (idx_block-1) lies in [p0, p0 + n).
                const int64_t first = p0s[h] <= RB - 1 ? 0 : p0s[h] / RB;
                const int64_t hi = p0s[h] + ns[h] >= RB ? (p0s[h] + ns[h] - RB) / RB : -1;
                if (hi < first) continue;                    // no completed block: its pos_base is never used
                // off is round_up(max(cur, RB * first), RB), so it is idx_block-divisible by construction and >=
                // both terms of the clamp; pb = off - RB * first is therefore >= 0 and pb % RB == 0 - exactly the
                // pos_base law append_batch throws on (native_qsa_indexer.cu:408) - for every block of every half.
                const int64_t off = ((std::max(cur, RB * first) + RB - 1) / RB) * RB;
                int32_t& pb = h == 0 ? sg.mrope_pos_base : sg.mrope_pos_base_snap;
                pb = (int32_t) (off - RB * first);           // >= 0, idx_block-divisible: the kernel's own law
                sg.mrope_block_off[h] = off;
                sg.mrope_first_block[h] = first;
                cur = off + RB * (hi - first + 1);
            }
        }
        mrope_len = cur;
        if (mrope_len > (int64_t) INT32_MAX / 3) {
            err = "bulk_prefill: the chunk's M-RoPE table is too large"; return false;
        }
        if (mrope_len > p.mrope_dev_cap) {
            if (p.mrope_dev) cudaFree(p.mrope_dev);
            p.mrope_dev = nullptr;
            p.mrope_dev_cap = 0;
            if (cudaMalloc((void**) &p.mrope_dev, (size_t) mrope_len * 3 * sizeof(int32_t)) != cudaSuccess) {
                err = "bulk_prefill: the chunk's M-RoPE table failed to allocate"; return false;
            }
            p.mrope_dev_cap = mrope_len;
        }
        // v0.3.5 Lane 1b (V1c): the host side of the table is PINNED, which is what lets the upload below ride the
        // chunk's own stream instead of a synchronous copy on the legacy default stream.  It fails closed: without
        // the staging block there is no table and the pass refuses, because the alternative - falling back on the
        // process-global slot - is the cross-stream leak this lane exists to close.
        if (mrope_len > p.h_mrope_cap) {
            if (p.h_mrope) cudaFreeHost(p.h_mrope);
            p.h_mrope = nullptr;
            p.h_mrope_cap = 0;
            if (cudaHostAlloc((void**) &p.h_mrope, (size_t) mrope_len * 3 * sizeof(int32_t),
                              cudaHostAllocDefault) != cudaSuccess) {
                err = "bulk_prefill: the chunk's M-RoPE table staging failed to allocate"; return false;
            }
            p.h_mrope_cap = mrope_len;
        }
    }

    // ---- §336-C2 (2), amended: the mid-chunk capture, assembled INSIDE this one pass ------------------------
    // At the row where the sealed page boundary falls, each layer lifts its own durable slice into the caller's
    // block at save_state's exact byte offsets, and the pass never stops.  One pass means one set of projections,
    // one routed-expert PCIe stream, one layer visit - the two-range version paid all of that twice (PRIME:
    // chunks 18 -> 34, layers 864 -> 1,632, +402,946 streamed blobs).
    //
    // The offsets come from StreamStateBytes, the same struct save_state walks (composition.cpp:2021-2075), so
    // the block this assembles is comparable byte for byte with a shipped save at the same boundary.  Gate (c) is
    // what catches a wrong per-layer slice offset - it is the whole point of the gate.
    // §347 M3-1: the capture is per segment - each segment carries its own block, boundary and counters.
    bool any_snap = false;
    for (PfSeg& sg : segs) if (sg.snap_on) any_snap = true;
    if (any_snap && !states_) { err = "bulk snapshot: the stream state pool is missing"; return false; }
    static const StreamStateBytes k_no_states{};
    const StreamStateBytes& ssb = states_ ? states_->bytes() : k_no_states;
    const int64_t st_f = ssb.state_floats_per_layer, cv_f = ssb.conv_floats_per_layer;
    const int64_t st_esz = cfg_.gdn_bf16 ? 2 : 4;                // the handle's state dtype (paged_kv.cpp:466)
    const int64_t tb_bytes = (sh_.idx_block - 1) * sh_.idx_dim * (int64_t) sizeof(float);
    const int64_t db_bytes = sh_.idx_dim * (int64_t) sizeof(float);
    const int64_t qsa_stride = tb_bytes + db_bytes + (int64_t) sizeof(int32_t);
    for (PfSeg& sg : segs) {                                     // the staging loop below overwrites these at
        sg.snap_ple_prev[0] = sg.c->ple_prev[0];                  // the boundary row when PLE is open
        sg.snap_ple_prev[1] = sg.c->ple_prev[1];
    }
    auto snap_gdn = [&](PfSeg& sg, int64_t gdn_i) {       // this layer's state + conv, at save_state's offsets
        if (cudaMemcpyAsync(sg.snap + gdn_i * st_f * st_esz, sg.c->handle.gdn_state + (size_t) gdn_i * st_f * st_esz,
                            (size_t) st_f * st_esz, cudaMemcpyDeviceToHost, s) != cudaSuccess) return false;
        if (cudaMemcpyAsync(sg.snap + ssb.state_bytes + gdn_i * cv_f * 4,
                            sg.c->handle.gdn_conv + (size_t) gdn_i * cv_f * 4,
                            (size_t) cv_f * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess) return false;
        ++sg.snap_gdn_n;
        return true;
    };
    auto snap_qsa = [&](PfSeg& sg, int64_t qi) {          // this QSA layer's indexer running state
        const sc::QsaState& qs = sg.c->qsa[(size_t) qi];
        char* q = sg.snap + ssb.gdn_bytes + ssb.ple_bytes + qi * qsa_stride;
        if (cudaMemcpyAsync(q, qs.idx_tail, (size_t) tb_bytes, cudaMemcpyDeviceToHost, s) != cudaSuccess) return false;
        if (cudaMemcpyAsync(q + tb_bytes, qs.idx_dead, (size_t) db_bytes, cudaMemcpyDeviceToHost, s) != cudaSuccess) return false;
        if (cudaMemcpyAsync(q + tb_bytes + db_bytes, qs.idx_block_pos, sizeof(int32_t), cudaMemcpyDeviceToHost, s) != cudaSuccess) return false;
        ++sg.snap_qsa_n;
        return true;
    };

    // ---- stage the chunk: the window's begin_window at chunk width -------------------------------------
    for (PfSeg& sg : segs) {
        std::memcpy(p.h_tok + sg.off, sg.tokens, (size_t) sg.n * 4);
        for (int64_t t = 0; t < sg.n; ++t) {
            const int64_t r = sg.off + t;
            if (has_idx && sh_.idx_block > 0 && sh_.idx_dim > 0) {
                sk::qsa_step_fill(p.h_step + r * sk::kStepCount, sg.pos0 + t, sh_);
            } else {
                int32_t* sr = p.h_step + r * sk::kStepCount;
                sr[sk::kStepPos] = (int32_t) (sg.pos0 + t);
                sr[sk::kStepNKv] = (int32_t) (sg.pos0 + t + 1);
                sr[sk::kStepNBid] = 0;
                sr[sk::kStepWidth] = (int32_t) (sg.pos0 + t + 1);
            }
            // v0.3.5 V1.3: the three h_pos blocks carry RoPE positions (the shipped pass feeds them only to the
            // rope kernels, and h_step_ above keeps naming KV cells).  Pure-text chunk: the cells, byte for byte.
            // Table chunk: the row's KEY in the chunk table, which the rope kernels resolve to the row's true
            // (t, h, w) triple - for a pure-text row that triple is the cell itself.
            const int32_t hrow = sg.mrope_table ? (int32_t) (sg.mrope_row_off + t) : (int32_t) (sg.pos0 + t);
            for (int64_t h = 0; h < NH; ++h) p.h_pos[(size_t) r * NH + h] = hrow;
            for (int64_t h = 0; h < NKV; ++h) p.h_pos[(size_t) n * NH + (size_t) r * NKV + h] = hrow;
            for (int64_t h = 0; h < IQ; ++h) p.h_pos[(size_t) n * (NH + NKV) + (size_t) r * IQ + h] = hrow;
        }
        // v0.3.5 V1.3 + the Architect's public-API amendment: the rotary advance this chunk's images leave on the
        // stream is applied AFTER the chunk table is built (below), so the table reads the delta the stream
        // carried IN and an image is never counted twice.  No mapped span here means no shift at all.
    }
    if (ple_open) {
        // §326: compute all n*16 n-gram row indices on host in exact token order, then gather the whole chunk in
        // one PleTable::gather_batch() call (page dedupe + full 256-deep SSD queue instead of n serial reads).
        // §347 M3-1: the n-gram chain is per stream (each segment carries its own two predecessors); the
        // gather stays ONE call over all n rows.
        std::vector<uint32_t> ple_rows((size_t) n * sk::PLE_N_HEADS);
        for (PfSeg& sg : segs) {
            for (int64_t t = 0; t < sg.n; ++t) {
                const int32_t tok32 = sg.tokens[t];
                const int32_t prev32[2] = { (int32_t) sg.c->ple_prev[0], (int32_t) sg.c->ple_prev[1] };
                sk::ngram_rows(&tok32, prev32, 1, ple_consts_,
                               ple_rows.data() + (size_t) (sg.off + t) * sk::PLE_N_HEADS);
                sg.c->ple_prev[0] = sg.c->ple_prev[1];
                sg.c->ple_prev[1] = sg.tokens[t];
                sg.c->ple_token = sg.tokens[t];
                // The PLE predecessors are host-side state, so the boundary's copy is taken here, at the row the
                // sealed page ends on - the same two int64s save_state writes at the block's tail.
                if (sg.snap_on && t == sg.snap_at - 1) {
                    sg.snap_ple_prev[0] = sg.c->ple_prev[0];
                    sg.snap_ple_prev[1] = sg.c->ple_prev[1];
                }
            }
        }
        if (!ple_table()->gather_batch(ple_rows.data(), (size_t) n, p.h_ple, err)) {
            err = "bulk PLE: gather_batch failed: " + err; return false;
        }
        for (PfSeg& sg : segs) {
            sg.c->ple.emb_dev = p.ple;
            sg.c->ple.scratch = (float*) p.ple_scratch;
        }
    }
    if (cudaMemcpyAsync(p.tok, p.h_tok, (size_t) n * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(p.step, p.h_step, (size_t) n * sk::kStepCount * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(p.pos, p.h_pos, (size_t) n * POSW * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        (ple_open && cudaMemcpyAsync(p.ple, p.h_ple, (size_t) n * (size_t) N * 4, cudaMemcpyHostToDevice, s) != cudaSuccess)) {
        err = "bulk: the chunk's inputs failed to upload"; return false;
    }
    // v0.3.5 V1.3: the chunk table, built on the host in one sweep and uploaded whole before any launch names it
    // (nothing that reads a position launches before this point: the staging above is host-side and the PLE
    // gather below reads none).  Row region: the (t, h, w) triple of every row, at its key.  Block region: the
    // rotary base of every completed block the kernel will name - the cell idx_block*b, shifted by the M-RoPE
    // delta of the cells behind it - in all three slots, because a pooled block key is one vector rotated by one
    // position (append_blocks reads pos_base + idx_block*b with no per-row look-up, which is the same rotary the
    // window path's rope_pos_dev law produces for a single-row append: block base + delta).  Index 0 and every
    // gap between the live regions stay (0, 0, 0), and no law looks them up.
    if (mrope_table_mode) {
        // v0.3.5 Lane 1b (V1c): the staging block is the pass's pinned p.h_mrope, reused from chunk to chunk, so the
        // span this chunk's table uses is cleared before it is filled - index 0 and the gaps between the live regions
        // stay the (0, 0, 0) identity, exactly as the zero-initialised local vector this replaces left them.
        std::memset(p.h_mrope, 0, (size_t) mrope_len * 3 * sizeof(int32_t));
        for (size_t si = 0; si < segs.size(); ++si) {
            const PfSeg& sg = segs[si];
            // the rotary triple of segment row t: the mtmd law over the image spans THIS chunk covers, on top of
            // the advance the images behind this row left and the delta the stream carried in from the chunk before.
            auto triple = [&](int64_t t) -> std::array<int32_t, 3> {
                int64_t d = sg.c->mrope_delta;
                for (const MappedSpan& sp : mspans[si]) {
                    const int64_t i = sp.patch_start + (t - sp.row0);   // the grid index of segment row t
                    if (i < 0) break;                        // the row lies before this span's image itself
                    if (i < sp.patch_start + sp.n_rows) {
                        // patch i of the (t, h, w) grid (the mtmd law t = p, h = p + y, w = p + x): the image's
                        // rotary base p - its own cell sg.pos0 + sp.row0 - sp.patch_start, shifted by the
                        // carried delta - STAYS CONSTANT across every patch of the image; the patch's frame,
                        // grid row and grid column add to it.  A single-frame grid (h*w rows) reduces to
                        // exactly (p, p + y, p + x), and frame f of a multi-frame grid sits at rotary p + f,
                        // one cell behind its cell position for each frame.  A row before this chunk's slice
                        // (i < patch_start: a completed block's base cell naming image rows an earlier chunk
                        // staged) resolves onto the same image, at the same base that chunk used.
                        const int64_t p = sg.pos0 + sp.row0 - sp.patch_start + d, hw = sp.h * sp.w;
                        const int64_t frame = i / hw, y = (i / sp.w) % sp.h, x = i % sp.w;
                        return { (int32_t) (p + frame), (int32_t) (p + frame + y), (int32_t) (p + frame + x) };
                    }
                    if (sp.patch_start + sp.n_rows == sp.t * sp.h * sp.w)   // only a completed image advances
                        d += std::max(sp.t, std::max(sp.h, sp.w)) - sp.t * sp.h * sp.w;   // the mtmd law (<= 0)
                }
                const int32_t v = (int32_t) (sg.pos0 + t + d);
                return { v, v, v };
            };
            for (int64_t t = 0; t < sg.n; ++t) {
                const auto tr = triple(t);
                int32_t* e = p.h_mrope + (size_t) (sg.mrope_row_off + t) * 3;
                e[0] = tr[0]; e[1] = tr[1]; e[2] = tr[2];
            }
            int64_t p0s[2] = { sg.pos0, 0 }, ns[2] = { sg.n, 0 };
            const int halves = sg.snap_on ? 2 : 1;
            if (sg.snap_on) { ns[0] = sg.snap_at; p0s[1] = sg.pos0 + sg.snap_at; ns[1] = sg.n - sg.snap_at; }
            for (int h = 0; h < halves; ++h) {
                if (sg.mrope_block_off[h] == 0) continue;
                const int64_t hi = p0s[h] + ns[h] >= RB ? (p0s[h] + ns[h] - RB) / RB : -1;
                for (int64_t b = sg.mrope_first_block[h]; b <= hi; ++b) {
                    const auto tr = triple(RB * b - sg.pos0);   // the block's cell base, as the kernel names it
                    int32_t* e = p.h_mrope +
                                 (size_t) (sg.mrope_block_off[h] + RB * (b - sg.mrope_first_block[h])) * 3;
                    e[0] = tr[0]; e[1] = tr[0]; e[2] = tr[0];
                }
            }
        }
        // v0.3.5 Lane 1b (V1c), replacing the v0.3.5 fixup (htab lifetime): the upload is cudaMemcpyAsync on the
        // chunk's own stream because its source is the pass's PINNED staging block, not a local vector.  From pinned
        // memory an async copy is enqueued in order ahead of every launch below it on s, with no pageable-staging
        // caveat, and p.h_mrope outlives the chunk (bulk_free_buffers frees it).  The table is small
        // (mrope_len * 3 int32s), and bulk_prefill_multi_range ends with a cudaStreamSynchronize(s) ("bulk: the head
        // did not finish") before a later chunk writes the staging block again.
        if (cudaMemcpyAsync(p.mrope_dev, p.h_mrope, (size_t) mrope_len * 3 * sizeof(int32_t),
                            cudaMemcpyHostToDevice, s) != cudaSuccess) {
            err = "bulk: the chunk's M-RoPE table failed to upload"; return false;
        }
    }
    // v0.3.5 Lane 1b (V1c): the table the pass names.  Every rope and indexer launch below takes this pointer as an
    // argument: null is the shipped pure-text law, and a non-null value is THIS chunk's device table, finished by the
    // copy above before any of those launches was enqueued.
    const int32_t* chunk_mtab = mrope_table_mode ? p.mrope_dev : nullptr;
    // v0.3.5 V1.3 + the Architect's public-API amendment + the chunk-split fixup: the images THIS chunk
    // COMPLETES advance the stream's rotary positions behind its cell indices - max(t, h, w) - t*h*w per image,
    // the mtmd law, <= 0 - so the decode windows, the drafter and the next chunk of the same prompt continue at
    // cell + mrope_delta.  It runs after the table above, which needed the delta the stream carried in.  A span
    // is counted exactly once, in the chunk holding its final patch (patch_start + n_rows == t*h*w): a span that
    // started in an earlier chunk contributes nothing here, and one whose slice is still incomplete passes its
    // advance to the chunk that completes it; a descriptor whose spans all belong to other chunks changes
    // nothing.  No mapped span: no change, the shipped pure-text pass.
    for (size_t si = 0; si < segs.size(); ++si)
        for (const MappedSpan& sp : mspans[si])
            if (sp.patch_start + sp.n_rows == sp.t * sp.h * sp.w)
                segs[si].c->mrope_delta += std::max(sp.t, std::max(sp.h, sp.w)) - sp.t * sp.h * sp.w;
    const bool lora_active = (lora_ != nullptr && lora_->active() && p.h_row_lora != nullptr && p.row_lora != nullptr);
    if (lora_active) {
        for (int64_t v = 0; v < n_visits_; ++v) {
            int32_t* dst = p.h_row_lora + (size_t) v * (size_t) n;
            for (const PfSeg& sg : segs) {
                const int32_t eid = lora_->effective_id(sg.c->lora_id, v);
                for (int64_t t = 0; t < sg.n; ++t) dst[(size_t) (sg.off + t)] = eid;
            }
        }
        if (cudaMemcpyAsync(p.row_lora, p.h_row_lora,
                            (size_t) n_visits_ * (size_t) n * sizeof(int32_t),
                            cudaMemcpyHostToDevice, s) != cudaSuccess) {
            err = "bulk: LoRA adapter-id upload failed"; return false;
        }
    }
    const bool loop_on = (loop_adapter_ != nullptr && loop_adapter_->active());
    bool pf_all_bypass = false;
    if (loop_on) {
        if (!has_hc || loop_adapter_->hc_dim() != g.hc_dim()) {
            err = "bulk: loop adapter requires matching hyper-connection hc_dim";
            return false;
        }
        if (!p.loop_R_anchor || !p.loop_R_m0 || !p.loop_R_mprev || !p.loop_dn ||
            !p.loop_tmp || !p.loop_flag_dev || !p.h_loop_flag) {
            err = "bulk: loop scratch was not planned";
            return false;
        }
        const int32_t think_end_id = loop_adapter_->think_end_id();
        pf_all_bypass = !segs.empty();
        for (const PfSeg& sg : segs) {
            if (sg.loop_passes == 1) {
                for (int64_t r = 0; r < sg.n; ++r) p.h_loop_flag[(size_t) (sg.off + r)] = -1.0f;
            } else {
                pf_all_bypass = false;
                bool sg_seen = sg.seen_end_think_before;
                for (int64_t r = 0; r < sg.n; ++r) {
                    if (think_end_id >= 0 && sg.tokens && sg.tokens[r] == think_end_id) sg_seen = true;
                    p.h_loop_flag[(size_t) (sg.off + r)] = sg_seen ? 1.0f : 0.0f;
                }
            }
        }
        if (cudaMemcpyAsync(p.loop_flag_dev, p.h_loop_flag, (size_t) n * sizeof(float),
                            cudaMemcpyHostToDevice, s) != cudaSuccess) {
            err = "bulk: loop flag upload failed";
            return false;
        }
    }
    if (has_hc) {
        model_->embed().gather_dev(p.tok, n, p.emb, s);
        // v0.3.5 V1.4 (Layer-0 SVE1 injection): the gather put the image_pad token's own vector on every image row;
        // the caller's SVE1 embedding slice replaces it row for row (sp.host_emb holds exactly the span's staged
        // rows - the [n_rows][N] block starting at grid row patch_start), ahead of the hyper-connection broadcast
        // that copies the row into its HC streams.  Everything else about an image row stays the token's: p.tok,
        // the PLE n-gram rows and the staged positions are the image_pad token's, because an image is one cell
        // wide in the index and only the residual stream's content is replaced.  The embedding block is
        // caller-owned host memory, live until the chunk ends.  No spans (every pure-text chunk) means no copy
        // and no change.
        for (size_t si = 0; si < segs.size(); ++si)
            for (const MappedSpan& sp : mspans[si]) {
                const PfSeg& sg = segs[si];
                if (cudaMemcpyAsync(p.emb + (size_t) (sg.off + sp.row0) * N, sp.host_emb,
                                    (size_t) sp.n_rows * N * 4, cudaMemcpyHostToDevice, s) != cudaSuccess) {
                    err = "bulk: an SVE1 embedding failed to upload"; return false;
                }
            }
        sk::broadcast_streams(p.emb, p.R, N, (int) HC, (int) n, s);   // M6-Win: explicit (int) - the kernel signature already takes int (MSVC C4244)
    } else {
        model_->embed().gather_dev(p.tok, n, p.R, s);
        // v0.3.5 V1.4: the same Layer-0 SVE1 injection as in the hyper-connection arm above, into the gathered
        // residual rows themselves.  No spans, no copy, no change.
        for (size_t si = 0; si < segs.size(); ++si)
            for (const MappedSpan& sp : mspans[si]) {
                const PfSeg& sg = segs[si];
                if (cudaMemcpyAsync(p.R + (size_t) (sg.off + sp.row0) * N, sp.host_emb,
                                    (size_t) sp.n_rows * N * 4, cudaMemcpyHostToDevice, s) != cudaSuccess) {
                    err = "bulk: an SVE1 embedding failed to upload"; return false;
                }
            }
    }

    // §328 B1: per-chunk probe state.  seen_blob spans the whole pass (it is what makes a re-stream visible);
    // the counters below are per chunk.
    if (pf_probe_) {
        p.probe_refetch = p.probe_distinct = p.probe_layer_distinct = 0;
        p.h_pub = p.h_sort = p.h_issue = p.h_planup = p.h_ffn = p.h_rest = 0.0;
        p.c_copy = 0.0;
    }
    for (int k = 0; k < Pf::pf_n_stage_; ++k) { p.st_n[k] = 0; p.st_ms[k] = 0.0; }
    const int64_t ring0 = pf_stats_.ring_slots, h2d0 = pf_stats_.h2d_bytes, tier0 = pf_stats_.tier_hits;
    const auto t_wall = std::chrono::steady_clock::now();
    cudaEventRecord(p.ev_expert_a, s);

    // Stage timers (HG_PF_DEBUG=1): disjoint per-stage GPU timings (each tend syncs, diagnostic only).
    double t_ple = 0, t_hc = 0, t_gdn = 0, t_qsa = 0, t_rtr_sh = 0, t_exp = 0, t_head = 0;
    double t_q1 = 0, t_q2 = 0, t_q3 = 0, t_q4 = 0, t_q5 = 0;   // the QSA arm's five sub-stages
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
        if (hg_query_take(cudaEventSynchronize(p.te1)) == cudaSuccess) {
            float ms = 0.f;
            if (hg_query_take(cudaEventElapsedTime(&ms, p.te0, p.te1)) == cudaSuccess) *acc += ms;
        }
        pf_ck(tag);
    };

    // cuBLAS FP16 / BF16 -> FP32 tensor-core GEMM helpers: Y[T, N_out] = X[T, K_in] @ W[N_out, K_in]^T (row-major).
    auto cublas_gemm = [&](const void* x16, cudaDataType_t xty, const void* w16, cudaDataType_t wty,
                           float* y, int64_t T, int64_t N_out, int64_t K_in, int64_t ldy) -> bool {
        if (!p.cublas || T <= 0 || N_out <= 0 || K_in <= 0) return false;
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t st = cublasGemmEx(
            (cublasHandle_t) p.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            (int) N_out, (int) T, (int) K_in, &alpha,
            w16, wty, (int) K_in,
            x16, xty, (int) K_in, &beta,
            y, CUDA_R_32F, (int) ldy,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return st == CUBLAS_STATUS_SUCCESS;
    };
    auto gemm_f16 = [&](const uint16_t* x16, const uint16_t* w16, float* y,
                        int64_t T, int64_t N_out, int64_t K_in, int64_t ldy = 0) -> bool {
        return cublas_gemm(x16, CUDA_R_16F, w16, CUDA_R_16F, y, T, N_out, K_in, ldy > 0 ? ldy : N_out);
    };
    auto gemm_bf16 = [&](const uint16_t* x16, const uint16_t* w16, float* y,
                         int64_t T, int64_t N_out, int64_t K_in, int64_t ldy = 0) -> bool {
        return cublas_gemm(x16, CUDA_R_16BF, w16, CUDA_R_16BF, y, T, N_out, K_in, ldy > 0 ? ldy : N_out);
    };
    // Dequantize a native quantized weight into p.deq_w (sliced if larger than deq_cap) and multiply on cuBLAS FP16.
    auto mm_native_f16 = [&](const sc::WeightRef* w, const uint16_t* x16, float* out,
                             int64_t n_in, int64_t n_out, int64_t n_rows) -> bool {
        if (!pf_wmma_ || !p.cublas || !p.deq_w || !w || !w->native_data || n_rows < pf_wmma_min_) return false;
        if (!pf_dequant_f16_ok(w->native_type, n_in)) return false;
        const int64_t slice_rows = std::min<int64_t>(n_out, p.deq_cap / n_in);
        if (slice_rows <= 0) return false;
        for (int64_t r0 = 0; r0 < n_out; r0 += slice_rows) {
            const int64_t nr = std::min<int64_t>(slice_rows, n_out - r0);
            sk::dequant_f16(w->native_type, w->native_data, r0, nr, n_in, p.deq_w, (void*) s);
            if (!gemm_f16(x16, p.deq_w, out + r0, n_rows, nr, n_in, n_out)) return false;
        }
        ++pf_wmma_hits_;
        return true;
    };

    // Activation conversion caches (invalidated whenever p.mixed is rewritten by gr_read).
    const float* q_src = nullptr;
    int q_nin = 0, q_nrows = 0;
    int64_t q_gen = 0, xh_gen = -1, q8_gen = -1;
    const float* bf_src = nullptr;
    int64_t bf_rows = 0, bf_cols = 0;
    auto invalidate_act_cache = [&]() {
        q_src = nullptr; q_nin = 0; q_nrows = 0;
        xh_gen = -1; q8_gen = -1;
        bf_src = nullptr; bf_rows = 0; bf_cols = 0;
    };

    std::string bp = "blk.";
    auto need = [&](int layer, const char* name) -> const sc::WeightRef* {
        const sc::WeightRef* w = model_->weights().find((bp + std::to_string(layer) + "." + name).c_str());
        if (!w) err = "bulk: blk." + std::to_string(layer) + "." + name + " is not in the dense table";
        return w;
    };
    // Full-chunk hyper-connection read (§326): when chunk width >= 32 and weights are resident BF16, run
    // hc_write_norm_bf16 + cuBLAS BF16 (w_down, w_inject, w_up) + hc_silu_bf16 + hc_mix_r in GRB=2048 blocks,
    // replacing 448 decode-GEMV launches per half-layer.  Falls back to fused_gr_read_multi for tiny chunks or Q8 HC.
    auto gr_read = [&](int layer, int half, bool apply, const float* inj_prev, float* inj_out, bool* q8_out) -> bool {
        if (q8_out) *q8_out = false;
        invalidate_act_cache();
        if (!has_hc) {
            const sc::WeightRef* wn = need(layer, half ? "post_attention_norm.weight" : "attn_norm.weight");
            if (!wn) return false;
            if (apply) sk::add_inplace(p.R, p.bo, n * N, (void*) s);
            sk::native_qsa_rms_norm_weighted(p.R, (const float*) wn->data, p.mixed, (int) N, (int) n, eps, (void*) s);
            return true;
        }
        const char* pfx = half ? "hc_ffn_" : "hc_attn_";
        const sc::WeightRef* Hn = need(layer, (std::string(pfx) + "norm.weight").c_str());
        const sc::WeightRef* Hd = need(layer, (std::string(pfx) + "down.weight").c_str());
        const sc::WeightRef* Hu = need(layer, (std::string(pfx) + "up.weight").c_str());
        const sc::WeightRef* Hi = need(layer, (std::string(pfx) + "inject.weight").c_str());
        if (!Hn || !Hd || !Hu || !Hi) return false;
        if (pf_wmma_ && p.cublas && n >= 32 &&
            Hn->data && Hd->data && Hu->data && Hi->data &&
            !Hd->q8_scale && !Hu->q8_scale && !Hi->q8_scale &&
            Hd->kind == sc::WeightKind::Bf16InF32 && Hu->kind == sc::WeightKind::Bf16InF32 &&
            Hi->kind == sc::WeightKind::Bf16InF32) {
            if (pf_probe_) ++p.a_hc_fast;
            for (int64_t base = 0; base < n; base += GRB) {
                const int64_t nb = std::min<int64_t>(GRB, n - base);
                v2ffn::hc_write_norm_bf16(p.R + (size_t) base * HC * N, p.bo + (size_t) base * N,
                                          inj_prev ? inj_prev + (size_t) base * HC : nullptr, apply,
                                          (const float*) Hn->data, eps, p.rs + (size_t) base * HC,
                                          p.hc_xn16, nb, (int) N, (int) HC, s);
                if (!gemm_bf16(p.hc_xn16, (const uint16_t*) Hd->data, p.lo + (size_t) base * g.hc_lr,
                               nb, g.hc_lr, HC * N) ||
                    !gemm_bf16(p.hc_xn16, (const uint16_t*) Hi->data, inj_out + (size_t) base * HC,
                               nb, HC, HC * N)) {
                    err = "bulk: HC down/inject cuBLAS GEMM failed"; return false;
                }
                v2ffn::hc_silu_bf16(p.lo + (size_t) base * g.hc_lr, p.hc_lo16, nb * g.hc_lr, (int) HC, s);
                if (!gemm_bf16(p.hc_lo16, (const uint16_t*) Hu->data, p.hc_gated, nb, HC * N, g.hc_lr)) {
                    err = "bulk: HC up cuBLAS GEMM failed"; return false;
                }
                v2ffn::hc_mix_r(p.R + (size_t) base * HC * N, p.rs + (size_t) base * HC,
                                (const float*) Hn->data, p.hc_gated, p.mixed + (size_t) base * N,
                                nb, (int) N, (int) HC, s);
            }
            return true;
        }
        if (pf_probe_) ++p.a_hc_slow;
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
                a.eps = eps; a.lo = p.lo + (size_t) r * g.hc_lr; a.rs = p.rs + (size_t) r * HC;
                a.inject_out = inj_out + (size_t) r * HC; a.mixed = p.mixed + (size_t) r * N;
                a.n_embd = N; a.hc = HC; a.hc_lr = g.hc_lr;
            }
            if (sk::fused_gr_read_persist(fa, HT, (void*) s)) continue;
            const bool q8 = sk::fused_gr_read_multi(fa, HT, p.xn, (void*) s, nullptr, 0);
            if (q8_out) *q8_out = *q8_out || q8;
        }
        return true;
    };
    // Lazy activation handoff: record the source pointer and only quantize q8_1 if a projection falls back to mm_raw.
    auto quant_in = [&](const float* x, int n_in, int n_rows) {
        q_src = x; q_nin = n_in; q_nrows = n_rows; ++q_gen;
    };
    auto ensure_q8_1 = [&]() {
        if (q8_gen == q_gen || !q_src) return;
        const size_t col_bytes = sk::native_q8_1_bytes(q_nin, 1);
        for (int64_t b = 0; b < q_nrows; b += sk::kVerifyMaxT) {
            const int ng = (int) std::min<int64_t>(sk::kVerifyMaxT, q_nrows - b);
            sk::native_quantize_q8_1(q_src + (size_t) b * q_nin, (char*) p.xq + (size_t) b * col_bytes, q_nin, ng,
                                     (void*) s);
        }
        q8_gen = q_gen;
    };
    auto ensure_xh = [&](int64_t n_in, int64_t n_rows) -> bool {
        if (q_nin != n_in || !q_src || n_rows > pf_rows_ || n_in > pf_xh_cols_ || n_rows * n_in > pf_xh_cap_)
            return false;
        if (xh_gen != q_gen) {
            sk::f32_to_f16_bulk(q_src, (uint16_t*) p.xh, (int64_t) n_rows * n_in, (void*) s);
            xh_gen = q_gen;
        }
        return true;
    };
    auto mm_raw = [&](int ty, const void* data, float* out, int n_in, int n_out, int64_t n_rows) {
        ensure_q8_1();
        const size_t col_bytes = sk::native_q8_1_bytes(n_in, 1);
        for (int64_t b = 0; b < n_rows; b += sk::kVerifyMaxT) {
            const int ng = (int) std::min<int64_t>(sk::kVerifyMaxT, n_rows - b);
            sk::native_mmvq(ty, data, (const char*) p.xq + (size_t) b * col_bytes, out + (size_t) b * n_out, n_in,
                            n_out, ng, (void*) s);
        }
    };
    auto mm_tc = [&](const sc::WeightRef* w, float* out, int64_t n_in, int64_t n_out, int64_t n_rows) -> bool {
        if (!pf_wmma_ || n_rows < pf_wmma_min_ || !ensure_xh(n_in, n_rows)) return false;
        if (mm_native_f16(w, (const uint16_t*) p.xh, out, n_in, n_out, n_rows)) return true;
        const size_t rb = sk::iq_row_bytes(w->native_type, (int) n_in);
        if (!rb) { ++pf_wmma_misses_; return false; }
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
    // Full-chunk BF16 projection via cuBLAS when chunk width >= 32 (cached BF16 activation image); falls back to
    // bf16_gemv_fp32_mmvf_multi for short chunks or strided inputs.
    auto bfmm = [&](const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in,
                    int64_t n_out, int64_t n_rows) {
        if (pf_wmma_ && p.cublas && p.xbf && n_rows >= 32 && ldx == n_in && n_in <= N && n_rows <= pf_rows_) {
            if (bf_src != x || bf_rows != n_rows || bf_cols != n_in) {
                sk::f32_to_bf16_bulk(x, p.xbf, n_rows * n_in, (void*) s);
                bf_src = x; bf_rows = n_rows; bf_cols = n_in;
            }
            if (gemm_bf16(p.xbf, w, y, n_rows, n_out, n_in, ldy)) return;
        }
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
        // v0.3.5 Lane 1b (V1c): every launch here names chunk_mtab - this chunk's table, null on a pure-text chunk -
        // so the fallback arms rotate with the same table the fused arm does, and none of them reads the global slot.
        for (int r0 = 0; r0 < rows; r0 += kNrMaxRows) {
            const int nb = rows - r0 < kNrMaxRows ? rows - r0 : kNrMaxRows;
            const int32_t* pp = pos ? pos + r0 : nullptr;
            float* d = data + (int64_t) r0 * cols;
            if (fuse_nr && sk::native_norm_rope_usable(cols, (int) sh_.n_rot)) {
                sk::native_qsa_rms_norm_rope(d, cols, (const float*) norm->data, d, nb, cols, (int) sh_.n_rot,
                                             EPS, rope_, pp, (void*) s, chunk_mtab);
                continue;
            }
            if (sk::native_qsa_enabled())
                sk::native_qsa_rms_norm_weighted(d, (const float*) norm->data, d, cols, nb, EPS, (void*) s);
            else
                sk::rms_norm_weighted(d, (const float*) norm->data, nb, cols, EPS, (void*) s);
            if (sk::native_rope_enabled())
                sk::native_rope_apply(d, d, nb, cols, (int) sh_.n_rot, rope_, pp, (void*) s, chunk_mtab);
            else
                sk::rope_neox_apply(d, d, nb, cols, (int) sh_.n_rot, cos_tab, sin_tab, pp, (void*) s, chunk_mtab);
        }
    };
    // §353 M2-B BasinKV: the lambda gained the QSA ordinal and the stream context (the three call sites below
    // pass the `qsa_i` and the `PfSeg::c` that are already in scope there) so it can hand the attention pools
    // this layer's mapped-pinned host arenas - and only to a stream that actually has a spilled page.  With no
    // arena wired, or no spilled page, basin_pools() leaves the four fields null and these are the exact pools
    // this lambda always returned: the shipped prompt-attention path, the shipped kernels.
    auto attn_pools = [this](const sc::QsaState& st, const StreamCtx& c, int64_t qsa_i) {
        sk::QsaAttnPools q{};
        q.page_table = st.page_table;
        // v0.4.0 M14 (§590): the SPLIT postures are keyed on the pool's own page format, exactly as the window path's
        // lambda does (composition.cpp's attn_pools), because the geometry the pages were carved from is what decides
        // what these four arenas hold.  A split posture fills k_q/v_q + k_scale/v_scale at the format's strides and
        // names the layout with kv_q4_split (2 = K8V4, 3 = K4V4), which the prompt dispatch maps to its KV_MODE 6 / 5
        // instantiations (qsa_prompt_attn.cu:96 and the batch dispatch); the packed arms below stay reachable exactly
        // as they were for a pool that is not a split one.  basin_pools and v2_stage_basin_layer_qsa need no new arm
        // at all: they move geo_.comp_stride bytes per page verbatim (§590's layout law), so a spilled split page is
        // staged and restored byte for byte with no format-aware code here.
        const KvFormat fmt = kv_->geometry().kv_format;
        if (fmt == KvFormat::kK8V4 || fmt == KvFormat::kQ4) {
            q.k_q = st.k_q; q.v_q = st.v_q; q.k_scale = st.k_scale; q.v_scale = st.v_scale;
            q.kv_q4_split = fmt == KvFormat::kK8V4 ? 2 : 3;
        }
        else if (st.kv_hybrid) { q.k_q = st.k_q; q.k_scale = st.k_scale; q.v_q4 = st.v_q4; }
        else if (st.kv_q4) { q.k_q4 = st.k_q4; q.v_q4 = st.v_q4; }
        else if (st.kv_int8) { q.k_q = st.k_q; q.v_q = st.v_q; q.k_scale = st.k_scale; q.v_scale = st.v_scale; }
        else { q.k_pool = st.k_pool; q.v_pool = st.v_pool; }
        basin_pools(qsa_i, c, q, true);   // §374 (A): the BULK PROMPT site requires an actual spilled page, so
                                          // an un-spilled prompt stays on the SM80+ cp.async i8v3 instantiation
        return q;
    };

    std::vector<int32_t> cnt((size_t) NE), off((size_t) NE + 1), order((size_t) n * K), fill;
    std::vector<int32_t> active_e;
    active_e.reserve((size_t) NE);
    const int64_t slot_cap = pf_ring_slots_ / pf_ring_depth_;
    int64_t global_wave = 0;
    const bool pf_dbg_verbose = [] { const char* v = hg_env("HG_PF_DEBUG"); return v && v[0] >= '2'; }();
    // Give all rotating ring and plan slots an initial event snapshot so every wave's wait is well-defined.
    for (int i = 0; i < pf_ring_depth_; ++i) {
        if (cudaEventRecord(p.ev_calc[i], s) != cudaSuccess ||
            cudaEventRecord(p.ev_copy[i], p.copy_stream) != cudaSuccess) {
            err = "bulk: the ring open event failed"; return false;
        }
    }
    for (int i = 0; i < pf_plan_depth_; ++i)
        if (cudaEventRecord(p.ev_plan[i], s) != cudaSuccess) { err = "bulk: the plan open event failed"; return false; }
    if (pf_probe_ && cudaEventRecord(p.cs0, p.copy_stream) != cudaSuccess) {
        err = "bulk: the copy span event failed"; return false;   // §328 B1: the copy stream's span, read at chunk end
    }

    // A NaN census: where in the layer the first NaN appears.  Off unless HG_PF_NANSCAN=1; it syncs, so
    // it is a diagnostic, never a measurement.
    const bool pf_nanscan_ = pf_env_on("HG_PF_NANSCAN", false);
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
        if (p.ring) cudaMemsetAsync(p.ring, 0x7f, (size_t) pf_ring_slots_ * pf_slot_bytes_, s);
        if (pf_fring) cudaMemsetAsync(pf_fring, 0x7f, (size_t) pf_fring_slots_ * pf_slot_bytes_, s);
        cudaMemsetAsync(p.parts, 0x7f, (size_t) n * K * N * 4, s);
    }

    // §328 B3: stage spans that only record.  cudaEventRecord on the pass's own stream costs the GPU nothing
    // between kernels, so the pipeline stays exactly as shipped; the elapsed times are read after the chunk
    // sync.  Spans within one bucket are disjoint and sequential on `s`, so their sum is that stage's GPU time.
    const int ST_HC_A = 0, ST_HC_F = 1, ST_PLE = 2, ST_GDN = 3, ST_QSA = 4, ST_SH = 5, ST_WAVE = 6,
              ST_COMB = 7, ST_HEAD = 8;
    auto st_beg = [&](int k) {
        if (!pf_stage_ || p.st_n[k] >= p.pf_stage_slots) return;
        cudaEventRecord(p.st_a[k][(size_t) p.st_n[k]], s);
    };
    auto st_end = [&](int k) {
        if (!pf_stage_ || p.st_n[k] >= p.pf_stage_slots) return;
        cudaEventRecord(p.st_b[k][(size_t) p.st_n[k]], s);
        ++p.st_n[k];
    };

    // §334-C1 Step 3: the cross-layer blob stream, built before the first layer runs.  Which blobs the chunk must
    // bring in is a residency question, not a routing one - every (layer, expert) the tier does not hold, in visit
    // then expert order - so the answer exists up front and the router never has to reach the host
    // (prefill.cpp:4362-4416's StreamEntry walk, minus the peer-held and kva cases v2 does not have).  An expert the
    // routing does not pick still gets a slot and is given back with its batch, exactly as the frozen engine does.
    size_t pf_k_issued = 0, pf_k_consumed = 0;
    if (pf_fring_slots_ > 0) {
        pf_f_seq.clear();
        pf_f_seq_start.assign((size_t) n_visits_ + 1, 0);
        for (int64_t v = 0; v < n_visits_; ++v) {
            const int64_t pl = visit_phys_[(size_t) v];
            pf_f_seq_start[(size_t) v] = (int32_t) pf_f_seq.size();
            for (int64_t e = 0; e < NE; ++e) {
                const int32_t slot = res_.empty() ? -1 : res_[(size_t) pl * NE + (size_t) e];
                if (slot >= 0) continue;
                pf_f_seq.push_back((int32_t) (pl * NE + e));
            }
        }
        pf_f_seq_start[(size_t) n_visits_] = (int32_t) pf_f_seq.size();
        for (int i = 0; i < pf_fring_slots_; ++i)
            if (cudaEventRecord(pf_f_ev_calc[i], s) != cudaSuccess) {
                err = "bulk: the fused ring open event failed"; return false;
            }
        std::fprintf(stderr, "pf fused ring: %d slots x %lld B, %zu blobs to stream of %lld possible (%lld tier hits)\n",
                     pf_fring_slots_, (long long) pf_slot_bytes_, pf_f_seq.size(),
                     (long long) (n_visits_ * NE), (long long) (n_visits_ * NE) - (long long) pf_f_seq.size());
        std::fflush(stderr);
    }
    // Issue the ring's H2D copies up to (exclusive) seq index `upto`, in order on the copy stream.  A slot's reuse
    // waits on the GPU event its consuming batch records - never on the host - so the copy stream runs as far ahead
    // of the compute as the ring allows and the host never blocks inside the layer loop.
    auto pf_issue = [&](size_t upto) -> bool {
        // §406(d): unpinned entries are copied into their own pf_hring slot via blob_parts() - the shipped
        // route ran blob_stable() (stage_mu_, the 257-slot scan, three memcpys into a pageable stage_buf_)
        // and then a second memcpy into the ring, so every PRIME blob moved twice through host memory.  Runs
        // of consecutive unpinned entries are copied in parallel by the lazy pool into disjoint slots; the
        // per-entry ev_calc give-back wait still runs before its copy is submitted, exactly as the serial
        // loop ordered it, and upto - pf_k_issued < 2 * pf_fring_slots_ bounds the run inside the ring.
        sc::ExpertSource& ES = model_->expert_source();
        auto pf_hring_slot = [&](size_t k) {
            return pf_hring + (k % (size_t) (2 * pf_fring_slots_)) * pf_slot_bytes_;
        };
        auto pf_issue_one = [&](size_t k, const uint8_t* hsrc) -> bool {
            const size_t slot = k % (size_t) pf_fring_slots_;
            uint8_t* dst = (uint8_t*) pf_fring + slot * pf_slot_bytes_;
            const int32_t le = pf_f_seq[k];
            const int64_t l = le / NE, e = le % NE;
            const int64_t nb = (int64_t) sk::cpu::expert_layout().blob_bytes((size_t) l);
            if (!pf_skip_h2d_) {   // Step 3b diagnostic arm: the ring keeps whatever the last pass left in it
                if (cudaMemcpyAsync(dst, hsrc, (size_t) nb, cudaMemcpyHostToDevice, p.copy_stream) != cudaSuccess) {
                    err = "bulk: the fused expert pull failed"; return false;
                }
            }
            if (cudaEventRecord(pf_f_ev_copy[slot], p.copy_stream) != cudaSuccess) {
                err = "bulk: the fused ring copy event failed"; return false;
            }
            pf_stats_.ring_slots++;
            pf_stats_.h2d_bytes += nb;
            ++pf_f_streamed_;
            if (pf_probe_) {
                uint8_t& seen = p.seen_blob[(size_t) l * (size_t) NE + (size_t) e];
                if (seen) ++p.probe_refetch; else { seen = 1; ++p.probe_distinct; }
            }
            return true;
        };
        while (pf_k_issued < upto) {
            const size_t k = pf_k_issued;
            const int32_t le = pf_f_seq[k];
            const int64_t l = le / NE, e = le % NE;
            const size_t slot = k % (size_t) pf_fring_slots_;
            // Diagnostic arm for the Step 3b attribution: with the ring's give-back wait in place, the copies-only and
            // compute-only and full walls all land within 13% of each other (3,012 / 2,887 / 3,273 ms), which means the
            // copy stream is being paced by the compute stream through ev_calc rather than by the link.  Dropping the
            // wait measures the raw H2D rate in the real blob shape against the real source pages.  The copies then
            // race the batches that read the same slots, so this arm is for timing only and never leaves PROBE.
            if (!pf_f_free_copy_ && cudaStreamWaitEvent(p.copy_stream, pf_f_ev_calc[slot], 0) != cudaSuccess) {
                err = "bulk: the fused ring wait failed"; return false;
            }
            const int64_t nb = (int64_t) sk::cpu::expert_layout().blob_bytes((size_t) l);
            (void) nb;   // M6-Win: unused in this arm (MSVC C4189); the layout call stays - it is the arm's own probe
            const bool unpinned = !pf_skip_h2d_ && !ES.pinned((int) l, (int) e);
            // §336-B1 (3): the staging ring is pinned on the first blob that actually needs it.  Every banked
            // board reports host_staged == 0 - ArenaExpertSource registers 100 pct of the source ranges - so
            // the eager pin bought 1,137 MiB of cudaMallocHost (517 ms on the PRIME open) for a buffer no pass
            // ever read.  A pin failure is not fatal: the DMA reads the source pageable, exactly as it did
            // when the eager pin failed under PF_PINRING=0.  PF_BORROW=0 pinned it in bulk_alloc and never
            // comes here.  (§406(d) pre-allocates it at bulk_open for a non-arena host tier, so the one-time
            // cudaMallocHost leaves the PRIME TTFT; this lazy arm stays for the arena-failure fallback.)
            if (unpinned && pf_hring == nullptr && pf_borrow_) {
                std::string rerr;
                pf_hring = pf_pin_ring_get((size_t) (2 * pf_fring_slots_) * pf_slot_bytes_, rerr);
                if (pf_hring == nullptr) (void) cudaGetLastError();
            }
            if (unpinned && pf_hring != nullptr) {
                // Collect the run of consecutive unpinned entries starting at k (bounded by the pool and by
                // half the hring so the slots stay disjoint), do each entry's give-back wait in order, then
                // fork-join the copies and issue the run's H2D in the shipped order.
                const int cap = pf_copy_pool_.capacity();
                size_t run = 0;
                while (pf_k_issued + run < upto && (int) run < cap) {
                    const size_t kk = pf_k_issued + run;
                    const int32_t le2 = pf_f_seq[kk];
                    const int64_t l2 = le2 / NE, e2 = le2 % NE;
                    if (!pf_skip_h2d_ && ES.pinned((int) l2, (int) e2)) break;
                    const size_t slot2 = kk % (size_t) pf_fring_slots_;
                    if (run > 0 && !pf_f_free_copy_ &&
                        cudaStreamWaitEvent(p.copy_stream, pf_f_ev_calc[slot2], 0) != cudaSuccess) {
                        err = "bulk: the fused ring wait failed"; return false;
                    }
                    const uint64_t nb2 = (uint64_t) sk::cpu::expert_layout().blob_bytes((size_t) l2);
                    if (!pf_copy_pool_.add({&ES, l2, e2, pf_hring_slot(kk), nb2})) break;   // cap <= kMaxJobs
                    ++run;
                }
                if (run == 0) return false;   // unreachable: entry k entered this branch unpinned
                pf_copy_pool_.join();
                for (size_t i = 0; i < run; ++i) {
                    if (!pf_issue_one(k + i, pf_hring_slot(k + i))) return false;
                    ++pf_f_staged_;
                }
                pf_k_issued += run;
                continue;
            }
            // Pinned entries (and unpinned ones with no ring available) keep the shipped single-entry route.
            // pf_skip_h2d_ is the Step 3b timing arm; it never stages, so it never needs a source pointer.
            const uint8_t* hsrc = nullptr;
            if (!pf_skip_h2d_) {
                const uint8_t* src = ES.blob_stable((int) l, (int) e);
                if (!src) { err = "bulk: an expert blob is not stable in the source"; return false; }
                hsrc = src;
            }
            if (!pf_issue_one(k, hsrc)) return false;
            ++pf_k_issued;
        }
        return true;
    };

    for (int64_t layer = 0; layer < n_visits_; ++layer) {
        const int loop_pass = (layer >= 0 && layer < (int64_t) visit_repeat_.size()) ? visit_repeat_[(size_t) layer] : 0;
        if (loop_on && pf_all_bypass && loop_pass >= 1) {
            if (any_snap) {
                const bool qsa_sk = visit_is_qsa_[(size_t) layer] != 0;
                const int64_t qsa_i_sk = visit_qsa_ord_[(size_t) layer];
                const int64_t gdn_i_sk = visit_gdn_ord_[(size_t) layer];
                for (PfSeg& sg : segs) {
                    if (!sg.snap_on) continue;
                    if (!qsa_sk) {
                        if (!snap_gdn(sg, gdn_i_sk)) { err = "bulk snapshot: the GDN slice copy failed"; return false; }
                    } else if (has_idx) {
                        if (!snap_qsa(sg, qsa_i_sk)) { err = "bulk snapshot: the indexer state copy failed"; return false; }
                    }
                }
            }
            continue;
        }
        if (pf_dbg_) cudaEventRecord(p.te0, s);
        const int64_t phys = visit_phys_[(size_t) layer];
        const bool qsa = visit_is_qsa_[(size_t) layer] != 0;
        const int64_t qsa_i = visit_qsa_ord_[(size_t) layer];
        const int64_t gdn_i = visit_gdn_ord_[(size_t) layer];
        const int32_t* row_lora_v = lora_active ? (p.row_lora + (size_t) layer * (size_t) n) : nullptr;
        auto pf_lora_dense = [&](LoraTarget tgt, const float* x, float* y, int64_t row_off, int n_rows,
                                 int in_dim, int out_dim) -> bool {
            if (!lora_active || !lora_->has_dense(phys, tgt)) return true;
            const int target_off = (int) (phys * (int64_t) LoraTarget::kDenseCount + (int64_t) tgt);
            if (!lora_k::dense_add_f32(x, y, p.lora_tmp, lora_->dense_descs_dev(), row_lora_v + row_off,
                                       n_rows, in_dim, out_dim, lora_->max_rank(),
                                       (int) lora_->dense_adapter_stride(), target_off, (void*) s)) {
                err = "bulk: dense LoRA launch failed";
                return false;
            }
            return true;
        };
        auto pf_lora_dense_f16 = [&](LoraTarget tgt, const uint16_t* x16, float* y, int64_t row_off, int n_rows,
                                     int in_dim, int out_dim) -> bool {
            if (!lora_active || !lora_->has_dense(phys, tgt)) return true;
            const int target_off = (int) (phys * (int64_t) LoraTarget::kDenseCount + (int64_t) tgt);
            if (!lora_k::dense_add_f16in(x16, y, p.lora_tmp, lora_->dense_descs_dev(), row_lora_v + row_off,
                                         n_rows, in_dim, out_dim, lora_->max_rank(),
                                         (int) lora_->dense_adapter_stride(), target_off, (void*) s)) {
                err = "bulk: dense f16-in LoRA launch failed";
                return false;
            }
            return true;
        };
        const sc::QsaState* st0 = qsa ? &segs[0].c->qsa[(size_t) qsa_i] : nullptr;
        if (qsa && st0->kv_mode != 0) { err = "bulk: KV streaming is not wired in the v2 core"; return false; }

        // The layer front: the indexer gather (one call for every block behind the chunk) or the GDN state lift.
        // §347 M3-1: per stream - each segment's own dense copy / own state block.
        if (qsa) {
            st_beg(ST_QSA);
            for (PfSeg& sg : segs)
                if (!gather_indexer(*sg.c, qsa_i, sg.pos0, s)) { err = "bulk: gather_indexer failed"; return false; }
            st_end(ST_QSA);
        } else {
            st_beg(ST_GDN);
            for (PfSeg& sg : segs)
                if (!gdn_state_in(*sg.c, gdn_i, s)) { err = "bulk: gdn_state_in failed"; return false; }
            st_end(ST_GDN);
        }

        // ---- PLE (composition.cpp:856-906), the layer-1 block, at chunk width.  It comes BEFORE the
        // attention-side read (composition.cpp:910): the gr_write below flushes the previous layer's pending ffn
        // write before the PLE block reads R. ----------------------------------------------------------
        if (layer == 1 && ple_open) {
            st_beg(ST_PLE);
            if (pf_dbg_) cudaEventRecord(p.te0, s);
            sk::gr_write_multi(p.R, p.bo, p.inj2, sk::GrShapes{N, g.hc, g.hc_lr}, p.R, (int) n, (void*) s);
            const sk::PleWeights& pw0 = segs[0].c->ple.w;   // the fold's weights are model-wide; every stream shares them
            const bool nkey = pw0.key_native_data != nullptr && pw0.key_bf16 == nullptr;
            const bool ple_batch_kv = n > 1 && pw0.key_bf16 != nullptr && pw0.value_bf16 != nullptr &&
                                      sk::ple_native_bf16_enabled() && sk::ple_native_postops_enabled();
            static const bool ple_batch = [] {
                const char* e = std::getenv("STRATA_PLE_BATCH");
                return e != nullptr && e[0] == '1';
            }();
            const bool batched = !ple_batch_kv && ple_batch && n > 1 && (pw0.key_bf16 || nkey) &&
                                 sk::ple_native_bf16_enabled();
            if (ple_batch_kv) {
                // Full-chunk cuBLAS BF16 projections into p.head_key / p.head_val (1 launch each instead of 448).
                bfmm(p.ple, N, pw0.key_bf16, p.head_key, HC * N, N, HC * N, n);
                bfmm(p.ple, N, pw0.value_bf16, p.head_val, N, N, N, n);
            } else if (batched) {
                if (pw0.key_bf16)
                    bfmm(p.ple, N, pw0.key_bf16, p.head_key, HC * N, N, HC * N, n);
                else {
                    quant_in(p.ple, (int) N, (int) n);
                    mm_raw(pw0.key_native_type, pw0.key_native_data, p.head_key, (int) N, (int) (HC * N), n);
                }
                bfmm(p.ple, N, pw0.value_bf16, p.head_val, N, N, N, n);
            }
            // The postops over rows [r0, r0+rows).  The history advance is the only row-sequential part of the
            // PLE block, so it is the only part the boundary splits; the projections above stay on the full
            // chunk.  The batched kernel is documented as "element for element the arithmetic of T calls of
            // native_ple_postops with the history advanced after each", so a call over a row range leaves the
            // history exactly where the shipped single call over the whole chunk leaves it at that row.
            // §347 M3-1: the history is per stream, so the postops loop per segment; `r0` is a buffer row.
            const bool ple_batch_postops = ple_batch_kv
                    ? pf_batch_ple_
                    : (batched && pf_batch_ple_ && sk::ple_native_postops_enabled());
            auto ple_postops = [&](PfSeg& sg, int64_t r0, int64_t rows) -> bool {
                if (rows <= 0) return true;
                if (ple_batch_postops) {
                    // §335-P2A: the whole block in five launches (pf_ffn.cu), bitwise the values of the loop.
                    if (!v2ffn::ple_postops_batch(p.head_key + (size_t) r0 * HC * N, p.R + (size_t) r0 * HC * N,
                                                  p.head_val + (size_t) r0 * N, sg.c->ple.hist,
                                                  pw0.norm_key, pw0.norm_query, pw0.norm_conv, pw0.conv1d_f16,
                                                  pf_ple_gate, (int) rows, (int) N, (int) HC, sk::PLE_CONV_KERNEL,
                                                  sk::NG_HIST, sk::NGRAM_SIZE, sk::NG_RMS_EPS, s))
                        return false;
                    return true;
                }
                if (ple_batch_kv) {
                    for (int64_t row = r0; row < r0 + rows; ++row) {
                        sk::PleWeights pw = sg.c->ple.w;
                        sk::PleOut po{};
                        po.normalized = (float*) ((uint8_t*) p.ple_scratch + sk::ple_block_scratch_bytes());
                        po.result = p.R + (size_t) row * HC * N;
                        float* hist = sg.c->ple.hist;
                        sk::ple_block_projected(p.head_key + (size_t) row * HC * N, p.head_val + (size_t) row * N,
                                                po.result, hist, pw, po, p.ple_scratch, (void*) s, (int) N, (int) HC);
                        sk::ple_history_advance(hist, po.normalized, (void*) s, (int) (HC * N));
                    }
                    return true;
                }
                for (int64_t t = r0; t < r0 + rows; ++t) {
                    sk::PleWeights pw = sg.c->ple.w;
                    if (batched) {
                        pw.pre_key = p.head_key + (size_t) t * (size_t) (HC * N);
                        pw.pre_value = p.head_val + (size_t) t * N;
                    }
                    sk::PleOut po{};
                    po.normalized = (float*) ((uint8_t*) p.ple_scratch + sk::ple_block_scratch_bytes());
                    po.result = p.R + (size_t) t * HC * N;
                    float* hist = sg.c->ple.hist;
                    sk::ple_block(p.ple + (size_t) t * N, po.result, hist, pw, po, p.ple_scratch, (void*) s,
                                  (int) N, (int) HC);
                    sk::ple_history_advance(hist, po.normalized, (void*) s, (int) (HC * N));
                }
                return true;
            };
            for (PfSeg& sg : segs) {
                if (!ple_postops(sg, sg.off, sg.snap_on ? sg.snap_at : sg.n)) { err = "bulk: ple_postops_batch failed"; return false; }
                if (sg.snap_on) {
                    // The PLE history is one contiguous per-stream block, so the boundary's copy is a single lift at
                    // save_state's offset (right after the GDN state) - the same bytes the shipped save writes.
                    if (cudaMemcpyAsync(sg.snap + ssb.gdn_bytes, sg.c->ple.hist, (size_t) ssb.ple_bytes,
                                        cudaMemcpyDeviceToHost, s) != cudaSuccess) {
                        err = "bulk snapshot: the PLE history copy failed"; return false;
                    }
                    ++sg.snap_ple_n;
                    if (!ple_postops(sg, sg.off + sg.snap_at, sg.n - sg.snap_at)) { err = "bulk: ple_postops_batch failed"; return false; }
                }
            }
            st_end(ST_PLE);
            if (pf_dbg_) { tend(&t_ple, "ple"); cudaEventRecord(p.te0, s); }
        }

        if (loop_on) {
            const StrataLoopMeta& lm = loop_adapter_->meta();
            const size_t r_bytes = (size_t) n * (size_t) g.hc_dim() * sizeof(float);
            if (strata_loop_save_anchor_before(lm, (int) phys, loop_pass) && !pf_all_bypass) {
                if (cudaMemcpyAsync(p.loop_R_anchor, p.R, r_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                    err = "bulk: loop save_anchor_before failed";
                    return false;
                }
            }
            if (strata_loop_run_workspace_entry(lm, (int) phys, loop_pass)) {
                if (cudaMemcpyAsync(p.R, p.loop_R_anchor, r_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                    err = "bulk: loop workspace_entry copy failed";
                    return false;
                }
            }
            if (strata_loop_run_cross_pass_mixer(lm, (int) phys, loop_pass)) {
                if (!loop_adapter_->apply_cross_pass_mixer((int) phys, p.R, p.loop_R_mprev, p.loop_dn, p.loop_tmp,
                                                           (int) n, (void*) s, p.cublas)) {
                    err = "bulk: loop cross_pass_mixer failed";
                    return false;
                }
            }
        }
        bool prev_materialized = false;
        if (loop_on && !pf_all_bypass && layer > 0) {
            const int prev_phys = (int) visit_phys_[(size_t) layer - 1];
            const int prev_pass = visit_repeat_[(size_t) layer - 1];
            prev_materialized = strata_loop_materialize_after(loop_adapter_->meta(), loop_adapter_->num_passes(),
                                                              prev_phys, prev_pass, true, (int) phys, loop_pass);
        }
        const bool pending = layer > 0 && !(layer == 1 && ple_open) && !prev_materialized;

        // The attention-side hyper-connection read (composition.cpp:910), always run: `apply` is the layer
        // split's coverage flag, and v2 never splits a layer, so pending is (layer > 0) except at the PLE block.
        bool q8_attn = false;
        st_beg(ST_HC_A);
        if (!gr_read((int) phys, 0, pending, p.inj2, p.inj, &q8_attn)) return false;
        st_end(ST_HC_A);
        if (pf_dbg_) { tend(&t_hc, "hc_attn"); cudaEventRecord(p.te0, s); }

        if (!qsa) {
            st_beg(ST_GDN);
            // ---- GDN (§326): full-chunk tensor-core projections + register-resident recurrence (GB=2048) ----
            const sc::WeightRef* wqkv = need((int) phys, "attn_qkv.weight");
            const sc::WeightRef* wg = need((int) phys, "attn_gate.weight");
            const sc::WeightRef* wout = need((int) phys, "ssm_out.weight");
            const sc::WeightRef* wa = need((int) phys, "ssm_alpha.weight");
            const sc::WeightRef* wb = need((int) phys, "ssm_beta.weight");
            const sc::WeightRef* wc = need((int) phys, "ssm_conv1d.weight");
            const sc::WeightRef* wnm = need((int) phys, "ssm_norm.weight");
            const sc::WeightRef* wdt = need((int) phys, "ssm_dt.bias");
            const sc::WeightRef* wsa = need((int) phys, "ssm_a");
            if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
            const int64_t st_stride = ssb.state_floats_per_layer;
            const int64_t cv_stride = ssb.conv_floats_per_layer;
            // §336-C2 (2): the shipped row term is a bare `n >= 32`, but this fast path's projections go through
            // mm_native_f16, which REFUSES below pf_wmma_min_ (64 by default) and whose refusal surfaces as
            // "GDN input cuBLAS GEMM failed".  A shipped chunk is a page multiple >= 64, so the mismatch never
            // bit; the mid-chunk split's tail range (1..63 rows) hits it.  The widening is therefore gated on
            // BULK_TAIL itself: with the lever OFF the predicate is the shipped one, character for character.
            const int64_t gdn_min_rows = bulk_tail_ ? std::max<int64_t>(32, pf_wmma_min_) : 32;
            const bool gdn_fast = pf_wmma_ && p.cublas && p.deq_w && g.ssm_state_size == 128 &&
                                  n >= gdn_min_rows &&
                                  (C % 128 == 0) && wa->data && wb->data &&
                                  wa->kind == sc::WeightKind::Bf16InF32 && wb->kind == sc::WeightKind::Bf16InF32 &&
                                  pf_dequant_f16_ok(wqkv->native_type, N) && pf_dequant_f16_ok(wg->native_type, N) &&
                                  pf_dequant_f16_ok(wout->native_type, ZV);
            if (pf_probe_) { if (gdn_fast) ++p.a_gdn_fast; else ++p.a_gdn_slow; }
            if (gdn_fast) {
                for (int64_t base = 0; base < n; ) {
                    // §358 (a): balanced plan - no tile ever lands under gdn_min_rows (see pf_gdn_tile_nb).
                    const int64_t nb = pf_gdn_tile_nb(n, base, GB, gdn_min_rows);
                    const float* xblk = p.mixed + (size_t) base * N;
                    sk::f32_to_f16_bulk(xblk, (uint16_t*) p.xh, nb * N, (void*) s);
                    sk::f32_to_bf16_bulk(xblk, p.xbf, nb * N, (void*) s);
                    if (!mm_native_f16(wqkv, (const uint16_t*) p.xh, p.qkv, N, C, nb) ||
                        !mm_native_f16(wg, (const uint16_t*) p.xh, p.z, N, ZV, nb) ||
                        !gemm_bf16(p.xbf, (const uint16_t*) wa->data, p.ab, nb, HV, N, 2 * HV) ||
                        !gemm_bf16(p.xbf, (const uint16_t*) wb->data, p.ab + HV, nb, HV, N, 2 * HV)) {
                        err = "bulk: GDN input cuBLAS GEMM failed"; return false;
                    }
                    if (!pf_lora_dense(LoraTarget::kAttnQkv, xblk, p.qkv, base, (int) nb, (int) N, (int) C) ||
                        !pf_lora_dense(LoraTarget::kAttnGate, xblk, p.z, base, (int) nb, (int) N, (int) ZV))
                        return false;
                    v2ffn::gdn_gates(p.ab, (const float*) wdt->data, (const float*) wsa->data,
                                     p.gate, p.beta, nb, (int) HV, s);
                    // §336-C2 (2), amended: the boundary falls inside this block.  Every GEMM above stays on the
                    // full nb rows - a sub-64-row GEMM leaves the tensor-core path - and only the two kernels
                    // that carry state across rows take the halves.  Both are documented to leave their buffers
                    // exactly as row-at-a-time calls would (gdn_conv_l2 updates hist[c*3+0..2] "at the end of the
                    // chunk"; gdn_rec_cols_pipe holds the recurrence "in registers across all `rows` tokens of
                    // the block"), and the shipped pass already calls them once per GB block with the state
                    // carried forward, so an interior split is the same arithmetic at a smaller block.
                    // §347 M3-1: the conv history and the recurrence are per stream, so these two kernels walk
                    // the segment slices of this block; a one-segment block is the shipped call untouched.
                    for (PfSeg& sg : segs) {
                        const int64_t s0 = std::max<int64_t>(base, sg.off);
                        const int64_t s1 = std::min<int64_t>(base + nb, sg.off + sg.n);
                        if (s0 >= s1) continue;
                        float* stx = sg.c->gdn_state_f32 + (size_t) gdn_i * st_stride;
                        float* cx = (float*) sg.c->handle.gdn_conv + (size_t) gdn_i * cv_stride;
                        const int64_t a = s0 - base, b = s1 - base;
                        // The boundary row is ABSOLUTE in the pass (sg.off + sg.snap_at), exactly as shipped
                        // (`base <= snap_at && snap_at < base + nb`); a/b are block-relative.  Comparing the two
                        // spaces killed the snapshot whenever the boundary sat in a non-first GB block - the
                        // 16,763-token prime's last chunk (n 2427 > GB 2048) proved it on the g347-ctl arm.
                        const bool snap_here = sg.snap_on &&
                                               base <= sg.off + sg.snap_at && sg.off + sg.snap_at < base + nb;
                        const int64_t sp = snap_here ? (sg.off + sg.snap_at) - base : b;
                        if (sp > a) {
                            v2ffn::gdn_conv_l2(cx, p.qkv + (size_t) a * C, (const float*) wc->data,
                                               p.h + (size_t) a * C, (int) (sp - a), (int) C, (int) HK, eps, s);
                            v2ffn::gdn_rec_cols_pipe(stx, p.h + (size_t) a * C, p.gate + (size_t) a * HV,
                                                     p.beta + (size_t) a * HV, p.y + (size_t) a * ZV, (int) (sp - a),
                                                     (int) C, (int) HK, (int) HV, s);
                        }
                        if (snap_here) {
                            // The handle's slice for this layer, at save_state's offsets: in BF16 mode the durable
                            // block is re-derived from the fp32 scratch, so the conversion has to run before the lift
                            // (it is a no-op in fp32 mode, where the scratch IS the durable block).  The layer-end
                            // gdn_state_out below runs again over the finished state, exactly as shipped.
                            if (!gdn_state_out(*sg.c, gdn_i, s)) { err = "bulk: gdn_state_out failed"; return false; }
                            if (!snap_gdn(sg, gdn_i)) { err = "bulk snapshot: the GDN slice copy failed"; return false; }
                            const int64_t rest = b - sp;
                            v2ffn::gdn_conv_l2(cx, p.qkv + (size_t) sp * C, (const float*) wc->data,
                                               p.h + (size_t) sp * C, (int) rest, (int) C, (int) HK, eps, s);
                            v2ffn::gdn_rec_cols_pipe(stx, p.h + (size_t) sp * C, p.gate + (size_t) sp * HV,
                                                     p.beta + (size_t) sp * HV, p.y + (size_t) sp * ZV, (int) rest,
                                                     (int) C, (int) HK, (int) HV, s);
                        }
                    }
                    v2ffn::gdn_out_norm_f16(p.z, (const float*) wnm->data, eps, p.y, (uint16_t*) p.xh, nb, (int) HV, s, gdn_silu);
                    if (!mm_native_f16(wout, (const uint16_t*) p.xh, p.bo + (size_t) base * N, ZV, N, nb)) {
                        err = "bulk: GDN out cuBLAS GEMM failed"; return false;
                    }
                    if (!pf_lora_dense_f16(LoraTarget::kSsmOut, (const uint16_t*) p.xh,
                                           p.bo + (size_t) base * N, base, (int) nb, (int) ZV, (int) N))
                        return false;
                    base += nb;
                }
                invalidate_act_cache();
            } else {
                const int64_t gdn_small = std::min<int64_t>(sk::kVerifyMaxT, pf_rows_);
                for (int64_t base = 0; base < n; ) {
                    // §336-C2 (2), amended: when the boundary falls inside this block the block ends at the
                    // boundary instead.  These kernels already carry the conv history and the recurrence from
                    // block to block, so the per-block arithmetic is the shipped one untouched; gdn_small is
                    // kVerifyMaxT, far above any row floor, so no GEMM narrows.  The capture then lands exactly
                    // where a shipped block end lands, which is the cheapest honest place to take it.
                    // §347 M3-1: every segment's boundary is such a place; the block ends at the earliest one.
                    int64_t bend = std::min<int64_t>(base + gdn_small, n);
                    for (PfSeg& sg : segs)
                        if (sg.snap_on && base < sg.off + sg.snap_at && sg.off + sg.snap_at < bend)
                            bend = sg.off + sg.snap_at;
                    const int nb = (int) (bend - base);
                    if (!q8_attn) quant_in(p.mixed + (size_t) base * N, (int) N, nb);
                    if (!mm(wqkv, p.qkv, (int) N, (int) C, nb)) return false;
                    if (!pf_lora_dense(LoraTarget::kAttnQkv, p.mixed + (size_t) base * N, p.qkv, base, nb, (int) N, (int) C))
                        return false;
                    for (PfSeg& sg : segs) {
                        const int64_t s0 = std::max<int64_t>(base, sg.off), s1 = std::min<int64_t>(bend, sg.off + sg.n);
                        if (s0 >= s1) continue;
                        float* cx = (float*) sg.c->handle.gdn_conv + (size_t) gdn_i * cv_stride;
                        const int64_t a = s0 - base, b = s1 - base;
                        sk::gdn_conv_l2_multi(cx, p.qkv + (size_t) a * C, (const float*) wc->data,
                                              p.h + (size_t) a * C, (int) C, (int) (2 * HK), eps, (int) (b - a),
                                              (void*) s, 0, false);
                        *p.h_nkeep = (int) (b - a);
                        if (cudaMemcpyAsync(p.nkeep_dev, p.h_nkeep, 4, cudaMemcpyHostToDevice, s) != cudaSuccess) {
                            err = "bulk: the conv commit failed"; return false;
                        }
                        sk::gdn_conv_commit(cx, p.qkv + (size_t) a * C, (int) C, (const int32_t*) p.nkeep_dev, (void*) s);
                    }
                    sk::gdn_ab_multi(p.mixed + (size_t) base * N, (const uint16_t*) wa->data,
                                          (const uint16_t*) wb->data, (const float*) wdt->data, (const float*) wsa->data,
                                          p.gate, p.beta, (int) N, (int) HV, nb, (void*) s);
                    if (!mm(wg, p.z, (int) N, (int) ZV, nb)) return false;
                    if (!pf_lora_dense(LoraTarget::kAttnGate, p.mixed + (size_t) base * N, p.z, base, nb, (int) N, (int) ZV))
                        return false;
                    for (PfSeg& sg : segs) {
                        const int64_t s0 = std::max<int64_t>(base, sg.off), s1 = std::min<int64_t>(bend, sg.off + sg.n);
                        if (s0 >= s1) continue;
                        float* stx = sg.c->gdn_state_f32 + (size_t) gdn_i * st_stride;
                        const int64_t a = s0 - base, b = s1 - base;
                        sk::gdn_step_norm_multi(stx, p.h + (size_t) a * C, (int) C, p.gate + (size_t) a * HV,
                                                p.beta + (size_t) a * HV, p.z + (size_t) a * ZV,
                                                (const float*) wnm->data, eps, p.y + (size_t) a * ZV,
                                                (int) HK, (int) HV, (int) (b - a), nullptr, (void*) s, 0, nullptr, gdn_silu);
                        if (sg.snap_on && bend == sg.off + sg.snap_at && s1 == bend) {
                            if (!gdn_state_out(*sg.c, gdn_i, s)) { err = "bulk: gdn_state_out failed"; return false; }
                            if (!snap_gdn(sg, gdn_i)) { err = "bulk snapshot: the GDN slice copy failed"; return false; }
                        }
                    }
                    quant_in(p.y, (int) ZV, nb);
                    if (!mm(wout, p.bo + (size_t) base * N, (int) ZV, (int) N, nb)) return false;
                    if (!pf_lora_dense(LoraTarget::kSsmOut, p.y, p.bo + (size_t) base * N, base, nb, (int) ZV, (int) N))
                        return false;
                    base = bend;
                }
            }
            for (PfSeg& sg : segs)
                if (!gdn_state_out(*sg.c, gdn_i, s)) { err = "bulk: gdn_state_out failed"; return false; }
            st_end(ST_GDN);
            if (pf_dbg_) { tend(&t_gdn, "gdn"); cudaEventRecord(p.te0, s); }
        } else {
            st_beg(ST_QSA);
            // ---- QSA / Dense GQA (composition.cpp:959-1107) ----------------------------------------------
            sc::QsaState& sx0 = segs[0].c->qsa[(size_t) qsa_i];
            const sc::WeightRef* wik = has_idx ? need((int) phys, "indexer.k_proj.weight") : nullptr;
            const sc::WeightRef* wq = need((int) phys, "attn_q.weight");
            const sc::WeightRef* wk = need((int) phys, "attn_k.weight");
            const sc::WeightRef* wv = need((int) phys, "attn_v.weight");
            const sc::WeightRef* wo = need((int) phys, "attn_output.weight");
            const sc::WeightRef* wiq = has_idx ? need((int) phys, "indexer.q_proj.weight") : nullptr;
            const sc::WeightRef* wqn = need((int) phys, "attn_q_norm.weight");
            const sc::WeightRef* wkn = need((int) phys, "attn_k_norm.weight");
            const sc::WeightRef* wiqn = has_idx ? need((int) phys, "indexer.q_norm.weight") : nullptr;
            const sc::WeightRef* wikn = has_idx ? need((int) phys, "indexer.k_norm.weight") : nullptr;
            if (!wq || !wk || !wv || !wo || !wqn || !wkn) return false;
            if (has_idx && (!wik || !wiq || !wiqn || !wikn)) return false;
            const int32_t* pos_k = p.pos + n * NH;
            const int32_t* pos_i = p.pos + n * (NH + NKV);
            if (!q8_attn) quant_in(p.mixed, (int) N, (int) n);
            if (has_idx) bfmm(p.mixed, N, (const uint16_t*) wik->data, p.idx_raw, (int) ID, N, (int) ID, n);
            if (!mm(wk, p.kcur, (int) N, (int) (NKV * HD), (int) n)) return false;
            if (!pf_lora_dense(LoraTarget::kAttnK, p.mixed, p.kcur, 0, (int) n, (int) N, (int) (NKV * HD))) return false;
            if (!mm(wv, p.vcur, (int) N, (int) (NKV * HD), (int) n)) return false;
            if (!pf_lora_dense(LoraTarget::kAttnV, p.mixed, p.vcur, 0, (int) n, (int) N, (int) (NKV * HD))) return false;
            norm_rope(p.kcur, wkn, (int) (n * NKV), (int) HD, pos_k, sx0.cos_tab, sx0.sin_tab);
            if (sx0.kv_rot) {
                sk::fwht256_inplace_cuda(p.kcur, n * NKV, (void*) s);
                sk::fwht256_inplace_cuda(p.vcur, n * NKV, (void*) s);
            } else if (sx0.kv_hybrid) {
                sk::fwht256_inplace_cuda(p.vcur, n * NKV, (void*) s);
            }
            for (PfSeg& sg : segs) {
                sc::QsaState& sx = sg.c->qsa[(size_t) qsa_i];
                if (kv_->geometry().kv_format == KvFormat::kK8V4 || kv_->geometry().kv_format == KvFormat::kQ4) {
                    // v0.4.0 M14 (§590): the split batched append, the same dispatch the window path runs.  The
                    // rotation that put these rows in the posture's basis already ran above (:3298-3303 - K4V4
                    // rotates K and V, K8V4 rotates V only, kv_q4.hpp:81-84's contract), and the batched split
                    // writers are graph-capturable the way kv_append_q8_steps is: position and page come from device
                    // memory, the VRAM page is written only when the page table names one.  No host mirror: st.host is
                    // bound empty (composition.cpp's bind_stream) and KV streaming is refused for any kv_mode != 0
                    // (:2986), so there is no host copy of a split page to keep in step here.
                    if (kv_->geometry().kv_format == KvFormat::kK8V4)
                        sk::kv_append_k8v4_split_steps(sx.k_q, sx.v_q, sx.k_scale, sx.v_scale, sx.page_table,
                                                       p.step + sg.off * sk::kStepCount, sk::kStepCount, (int) sg.n,
                                                       p.kcur + (size_t) sg.off * NKV * HD,
                                                       p.vcur + (size_t) sg.off * NKV * HD, sh_, (void*) s);
                    else
                        sk::kv_append_q4_split_steps(sx.k_q, sx.v_q, sx.k_scale, sx.v_scale, sx.page_table,
                                                     p.step + sg.off * sk::kStepCount, sk::kStepCount, (int) sg.n,
                                                     p.kcur + (size_t) sg.off * NKV * HD,
                                                     p.vcur + (size_t) sg.off * NKV * HD, sh_, (void*) s);
                } else {
                    sk::kv_append_q8_steps(sx.k_q, sx.v_q, sx.k_scale, sx.v_scale, sx.page_table,
                                           p.step + sg.off * sk::kStepCount, sk::kStepCount,
                                           p.kcur + (size_t) sg.off * NKV * HD, p.vcur + (size_t) sg.off * NKV * HD,
                                           (int) (NKV * HD), (int) sg.n, sh_, (void*) s, &sx.host);
                }
            }
            if (pf_dbg_) { tend(&t_q1, "q1"); cudaEventRecord(p.te0, s); }
            if (has_idx) {
                for (PfSeg& sg : segs) {
                    sc::QsaState& sx = sg.c->qsa[(size_t) qsa_i];
                    const sk::QsaIndexerBuffers ib{sx.idx_tail, sx.idx_dead, sx.idx_pooled, sx.idx_block_pos};
                    if (sg.snap_on) {
                        sk::native_qsa_indexer_append_batch(p.idx_raw + (size_t) sg.off * ID, sg.snap_at, sg.pos0,
                                                            sg.mrope_pos_base,
                                                            (const float*) wikn->data, eps, ib, sh_, sx.max_cells, rope_,
                                                            (void*) s, chunk_mtab);
                        if (!snap_qsa(sg, qsa_i)) { err = "bulk snapshot: the indexer state copy failed"; return false; }
                        sk::native_qsa_indexer_append_batch(p.idx_raw + (size_t) (sg.off + sg.snap_at) * ID,
                                                            sg.n - sg.snap_at, sg.pos0 + sg.snap_at,
                                                            sg.mrope_pos_base_snap,
                                                            (const float*) wikn->data, eps, ib, sh_, sx.max_cells, rope_,
                                                            (void*) s, chunk_mtab);
                    } else {
                        sk::native_qsa_indexer_append_batch(p.idx_raw + (size_t) sg.off * ID, sg.n, sg.pos0,
                                                            sg.mrope_pos_base,
                                                            (const float*) wikn->data, eps, ib, sh_, sx.max_cells, rope_,
                                                            (void*) s, chunk_mtab);
                    }
                }
            }
            if (pf_dbg_) { tend(&t_q2, "q2"); cudaEventRecord(p.te0, s); }
            if (!mm(wq, p.qfull, (int) N, (int) (NH * 2 * HD), (int) n)) return false;
            if (!pf_lora_dense(LoraTarget::kAttnQ, p.mixed, p.qfull, 0, (int) n, (int) N, (int) (NH * 2 * HD))) return false;
            if (fuse_nr) {
                for (int64_t r0 = 0; r0 < n * NH; r0 += kNrMaxRows) {
                    const int nb = (int) (n * NH - r0 < kNrMaxRows ? n * NH - r0 : kNrMaxRows);
                    sk::native_qsa_rms_norm_rope(p.qfull + r0 * 2 * HD, (int) (2 * HD), (const float*) wqn->data,
                                                 p.qcur + r0 * HD, nb, (int) HD, (int) sh_.n_rot, eps, rope_,
                                                 p.pos + r0, (void*) s, chunk_mtab);
                }
            }
            else {
                sk::copy_rows_strided(p.qcur, p.qfull, n * NH, HD, 2 * HD, (void*) s);
                norm_rope(p.qcur, wqn, (int) (n * NH), (int) HD, p.pos, sx0.cos_tab, sx0.sin_tab);
            }
            if (sx0.kv_rot) sk::fwht256_inplace_cuda(p.qcur, n * NH, (void*) s);
            if (has_idx) {
                bfmm(p.mixed, N, (const uint16_t*) wiq->data, p.qidx, (int) (IQ * ID), N, (int) (IQ * ID), n);
                norm_rope(p.qidx, wiqn, (int) (n * IQ), (int) ID, pos_i, sx0.cos_tab, sx0.sin_tab);
            }
            if (pf_dbg_) { tend(&t_q3, "q3"); cudaEventRecord(p.te0, s); }
            if (has_idx) {
                for (PfSeg& sg : segs) {
                    sc::QsaState& sx = sg.c->qsa[(size_t) qsa_i];
                    for (int64_t t0 = sg.off; t0 < sg.off + sg.n; t0 += pf_sel_batch_) {
                        const int nb = (int) std::min<int64_t>(pf_sel_batch_, sg.off + sg.n - t0);
                        const int64_t active = (int64_t) p.h_step[(size_t) ((t0 + nb - 1) * sk::kStepCount + sk::kStepNBid)] + 1;
                        if (!sk::qsa_block_scores_tc(sx.idx_pooled, sx.idx_dead, p.qidx + (size_t) t0 * IQ * ID,
                                                     p.step + t0 * sk::kStepCount, nb, (int) max_blocks_, sh_,
                                                     p.scores, (void*) s, active)) {
                            sk::qsa_block_scores(sx.idx_pooled, sx.idx_dead, p.qidx + (size_t) t0 * IQ * ID,
                                                 p.step + t0 * sk::kStepCount, nb, (int) max_blocks_, sh_,
                                                 p.scores, (void*) s, active);
                        }
                        sk::qsa_block_topk(p.scores, p.step + t0 * sk::kStepCount, nb,
                                           (int) max_blocks_, (int) cap_, sh_, p.sel + (size_t) t0 * cap_, (void*) s, active);
                    }
                }
            }
            if (pf_dbg_) { tend(&t_q4, "q4"); cudaEventRecord(p.te0, s); }
            auto staged_attn_pools = [&](sc::QsaState& sx, StreamCtx& c, size_t seg_idx) {
                sk::QsaAttnPools ap = attn_pools(sx, c, qsa_i);
                if (pf_stage_basin_ && basin_ != nullptr && c.basin_spilled > 0 &&
                    pf_stage_pt_host_ != nullptr && (int) seg_idx < pf_stage_pt_max_segs_) {
                    int32_t* pt_slice = pf_stage_pt_host_ +
                        ((size_t) qsa_i * (size_t) pf_stage_pt_max_segs_ + seg_idx) * (size_t) pf_stage_pt_granules_;
                    v2_stage_basin_layer_qsa(*basin_, *kv_, (int) qsa_i, n_qsa_,
                                             c.pages_seen, c.basin_host_slots,
                                             sx.n_pages, sh_.page_size,
                                             pf_qsa_slack_base_, pf_qsa_slack_bytes_,
                                             pt_slice, pf_stage_pt_granules_, s, ap);
                }
                return ap;
            };
            if (segs.size() == 1) {
                const int32_t* sel_ptr = has_idx ? p.sel : nullptr;
                if (pf_env_on("HG_PF_ATTN_OLD", false)) {
                    for (int64_t t0 = 0; t0 < n; t0 += 32) {
                        const int nb = (int) std::min<int64_t>(32, n - t0);
                        sk::qsa_decode_attn_batch(p.qcur + (size_t) t0 * NH * HD, attn_pools(sx0, *segs[0].c, qsa_i),
                                                      sel_ptr ? (sel_ptr + (size_t) t0 * cap_) : nullptr,
                                                      p.step + t0 * sk::kStepCount,
                                                      (int) cap_, sh_, attn_scratch_, p.attn + (size_t) t0 * NH * HD, nb,
                                                      (void*) s);
                    }
                } else if (!sk::qsa_prompt_attn_batch(p.qcur, staged_attn_pools(sx0, *segs[0].c, 0), sel_ptr, p.step,
                                                      (int) cap_, sh_, p.attn, (int) n, (void*) s)) {
                    err = "bulk: the prompt attention failed (geometry or a null pool)"; return false;
                }
            } else {
                for (size_t seg_idx = 0; seg_idx < segs.size(); ++seg_idx) {
                    PfSeg& sg = segs[seg_idx];
                    sc::QsaState& sx = sg.c->qsa[(size_t) qsa_i];
                    const int32_t* sel_ptr = has_idx ? (p.sel + (size_t) sg.off * cap_) : nullptr;
                    if (!sk::qsa_prompt_attn_batch(p.qcur + (size_t) sg.off * NH * HD, staged_attn_pools(sx, *sg.c, seg_idx),
                                                   sel_ptr, p.step + sg.off * sk::kStepCount,
                                                   (int) cap_, sh_, p.attn + (size_t) sg.off * NH * HD,
                                                   (int) sg.n, (void*) s)) {
                        err = "bulk: the prompt attention failed (geometry or a null pool)"; return false;
                    }
                }
            }
            if (pf_dbg_) pf_ck("q5 attn");
            // v0.4.0 M14 (§590): the same inverse-Hadamard gap, fixed the same way as the window path (see
            // composition.cpp's execute QSA tail).  The bulk pass already rotated V for the hybrid posture at :3301
            // and applied the inverse only under kv_rot, which is right for K4V4 and wrong for a lane that sets
            // kv_hybrid without kv_rot - the K8V4 posture.  kv_q4.hpp:81-84's contract is the law: K8V4 stores
            // ROTATED V, so "the caller only rotates the output back (st.kv_rot || st.kv_hybrid)".  kInt8 sets
            // neither flag and stays out of both terms exactly as it did.
            if (sx0.kv_rot || sx0.kv_hybrid) sk::fwht256_inplace_cuda(p.attn, n * NH, (void*) s);
            sk::native_qsa_gate_apply(p.attn, p.qfull, p.attn32, (int) (n * NH), (int) HD, (void*) s);
            quant_in(p.attn32, (int) (NH * HD), (int) n);
            if (!mm(wo, p.bo, (int) (NH * HD), (int) N, (int) n)) return false;
            if (!pf_lora_dense(LoraTarget::kAttnO, p.attn32, p.bo, 0, (int) n, (int) (NH * HD), (int) N)) return false;
            if (pf_dbg_) pf_ck("q5 wo");
            nan_scan(layer, "attn out", p.bo, (size_t) n * N);
            if (kv_->geometry().comp_active(kCompIdx) && sh_.idx_dim > 0) {
                if (pf_batch_scatter_) {
                    // §335-P2A: the chunk's sealed indexer rows go back in ONE launch per QSA layer (was one per
                    // sealed block: 1,792 launches per 7,168-row chunk, 21,504 per pass).  Same homes, same bytes:
                    // the rows are independent, so the loop's per-block launches and this grid write identical
                    // (slot, row) cells.  b_first/b_last are the loop's b = (pos + 1) / idx_block - 1 at the
                    // chunk's first and last sealed positions.
                    // §347 M3-1: each stream's pooled rows and page table are its own, so the launch is per segment
                    // with the segment's own position window.
                    for (PfSeg& sg : segs) {
                        const int64_t b_first = (sg.pos0 + sh_.idx_block) / sh_.idx_block - 1;
                        const int64_t b_last = (sg.pos0 + sg.n) / sh_.idx_block - 1;
                        if (b_last >= b_first) {
                            const int64_t rows_per_page = kv_->geometry().page_tokens / sh_.idx_block;
                            if (!v2k::idx_scatter_batch_f16((const uint16_t*) sg.c->qsa[(size_t) qsa_i].idx_pooled,
                                                            (uint16_t*) kv_->arena_base((int) qsa_i, kCompIdx),
                                                            sg.c->slot_tab[(size_t) qsa_i], (int) b_first,
                                                            (int) (b_last - b_first + 1),
                                                            (int) sh_.idx_dim, (int) rows_per_page, s)) {
                                err = "bulk: idx_scatter_batch failed"; return false;
                            }
                        }
                    }
                } else {
                    for (PfSeg& sg : segs)
                        for (int64_t pos = sg.pos0; pos < sg.pos0 + sg.n; ++pos)
                            if ((pos + 1) % sh_.idx_block == 0 && !scatter_indexer(*sg.c, qsa_i, pos, s)) { err = "bulk: scatter_indexer failed"; return false; }
                }
            }
            st_end(ST_QSA);
            if (pf_dbg_) { tend(&t_q5, "q5"); cudaEventRecord(p.te0, s); }
        }

        if (loop_on && !pf_all_bypass && loop_adapter_->has_block_lora((int) phys, loop_pass)) {
            if (!loop_adapter_->apply_block_lora((int) phys, loop_pass, /*is_mlp=*/false, p.mixed, p.bo,
                                                 p.loop_flag_dev, p.loop_tmp, (int) n, (void*) s, p.cublas)) {
                err = "bulk: loop attn block LoRA failed";
                return false;
            }
        }

        // ---- the FFN-side read, the router, the shared expert, the grouped routed experts ---------------
        bool q8_ffn = false;
        st_beg(ST_HC_F);
        if (!gr_read((int) phys, 1, true, p.inj, p.inj2, &q8_ffn)) return false;
        st_end(ST_HC_F);
        (void) q8_ffn;
        if (pf_dbg_) { tend(&t_hc, "hc_ffn"); cudaEventRecord(p.te0, s); }
        st_beg(ST_SH);
        const sc::WeightRef* w_router = need((int) phys, "ffn_gate_inp.weight");
        if (!w_router) return false;
        bfmm(p.mixed, N, (const uint16_t*) w_router->data, p.router_logits, (int) NE, N, (int) NE, n);
        if (NE == 512 && K == 10) {
            sk::native_router_top10_multi(p.router_logits, p.ids, p.w, (int) n, (void*) s);
        } else if (sk::native_router_topk_supported((int) NE, (int) K)) {
            sk::native_router_topk(p.router_logits, p.ids, p.w, (int) NE, (int) K, (int) n, (void*) s);
        } else {
            sk::router_top10(p.router_logits, (int) n, (int) NE, (int) K, p.ids, p.w, (void*) s);
        }
        // §334-C1 Step 3: on the zero-host-sync arm the router readback goes to a four-deep pinned ring and is not
        // waited on here at all - the residency census below reads it three layers late, by which time the GPU has
        // long since produced it.  The wave loop's arm keeps its single buffer and its in-layer wait.
        if (pf_fring_slots_ > 0) {
            const int pb = (int) layer & 3;
            if (cudaMemcpyAsync(pf_h_ids[pb], p.ids, (size_t) n * K * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
                cudaEventRecord(pf_ev_pub[pb], s) != cudaSuccess) {
                err = "bulk: the fused publish staging failed"; return false;
            }
        } else if (cudaMemcpyAsync(p.h_ids, p.ids, (size_t) n * K * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaMemcpyAsync(p.h_w, p.w, (size_t) n * K * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaEventRecord(ev_pub_, s) != cudaSuccess) { err = "bulk: the publish staging failed"; return false; }

        // Shared expert (§326): full-chunk tensor-core path queued on `s` right after ev_pub_, so the GPU computes
        // the shared expert while the host waits on ev_pub_ and runs the counting sort.
        const sc::WeightRef* wgi = need((int) phys, "ffn_gate_inp_shexp.weight");
        const sc::WeightRef* wsg = need((int) phys, "ffn_gate_shexp.weight");
        const sc::WeightRef* wsu = need((int) phys, "ffn_up_shexp.weight");
        const sc::WeightRef* wsd = need((int) phys, "ffn_down_shexp.weight");
        if (!wgi || !wsg || !wsu || !wsd) return false;
        if (!wsg->native_data || !wsu->native_data || !wsd->native_data) { err = "bulk: the shared expert has no native image"; return false; }
        const bool sh_fast = pf_wmma_ && p.cublas && p.deq_w && n >= pf_wmma_min_ &&
                             wgi->data && wgi->kind == sc::WeightKind::Bf16InF32 &&
                             pf_dequant_f16_ok(wsg->native_type, N) && pf_dequant_f16_ok(wsu->native_type, N) &&
                             pf_dequant_f16_ok(wsd->native_type, NFF_SH);
        if (pf_probe_) { if (sh_fast) ++p.a_sh_fast; else ++p.a_sh_slow; }
        if (sh_fast) {
            quant_in(p.mixed, (int) N, (int) n);
            if (!ensure_xh(N, n) ||
                !mm_native_f16(wsg, (const uint16_t*) p.xh, p.sh_gate, N, NFF_SH, n) ||
                !mm_native_f16(wsu, (const uint16_t*) p.xh, p.sh_up, N, NFF_SH, n)) {
                err = "bulk: shared expert gate/up cuBLAS GEMM failed"; return false;
            }
            if (!pf_lora_dense(LoraTarget::kShGate, p.mixed, p.sh_gate, 0, (int) n, (int) N, (int) NFF_SH) ||
                !pf_lora_dense(LoraTarget::kShUp, p.mixed, p.sh_up, 0, (int) n, (int) N, (int) NFF_SH))
                return false;
            v2ffn::swiglu_pair_f16(p.sh_gate, p.sh_up, p.sh_h16, n, (int) NFF_SH, s);
            if (!mm_native_f16(wsd, p.sh_h16, p.shared, NFF_SH, N, n)) {
                err = "bulk: shared expert down cuBLAS GEMM failed"; return false;
            }
            if (!pf_lora_dense_f16(LoraTarget::kShDown, p.sh_h16, p.shared, 0, (int) n, (int) NFF_SH, (int) N))
                return false;
            bfmm(p.mixed, N, (const uint16_t*) wgi->data, p.sh_g, 1, N, 1, n);
            v2ffn::shared_gate_scale(p.shared, p.sh_g, n, (int) N, s);
        } else {
            sk::NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = p.xq;
            if (cudaEventRecord(ev_sh_fork_, s) != cudaSuccess ||
                cudaStreamWaitEvent(sh_stream_, ev_sh_fork_, 0) != cudaSuccess) { err = "bulk: the shared fork failed"; return false; }
            if (lora_active && lora_->has_shared_expert(phys)) {
                static const bool fused_swiglu_q81 = [] {
                    const char* v = std::getenv("STRATA_FUSED_SWIGLU_Q81");
                    return v == nullptr || std::atoi(v) != 0;
                }();
                const int stride = (int) lora_->dense_adapter_stride();
                const bool fused_lora = hg_lora_fused_on();
                auto sh_lora = [&](LoraTarget tgt, const float* x, float* y, int64_t row_off, int nb, int in_d, int out_d) -> bool {
                    if (!lora_->has_dense(phys, tgt)) return true;
                    const int toff = (int) (phys * (int64_t) LoraTarget::kDenseCount + (int64_t) tgt);
                    return lora_k::dense_add_f32(x, y, p.lora_sh_tmp, lora_->dense_descs_dev(),
                                                 row_lora_v + row_off, nb, in_d, out_d,
                                                 lora_->max_rank(), stride, toff, (void*) sh_stream_,
                                                 fused_lora);
                };
                for (int64_t b = 0; b < n; b += sk::kVerifyMaxT) {
                    const int nb = (int) std::min<int64_t>(sk::kVerifyMaxT, n - b);
                    const float* xb = p.mixed + (size_t) b * N;
                    float* gb = p.sh_gate + (size_t) b * NFF_SH;
                    float* ub = p.sh_up + (size_t) b * NFF_SH;
                    float* sb = p.shared + (size_t) b * N;
                    sk::native_quantize_q8_1(xb, p.xq, (int) N, nb, (void*) sh_stream_);
                    sk::native_mmvq(wsg->native_type, wsg->native_data, p.xq, gb, (int) N, (int) NFF_SH, nb, (void*) sh_stream_);
                    sk::native_mmvq(wsu->native_type, wsu->native_data, p.xq, ub, (int) N, (int) NFF_SH, nb, (void*) sh_stream_);
                    lora_k::LoraDenseTarget sh_tgts[2];
                    int sh_nt = 0;
                    if (lora_->has_dense(phys, LoraTarget::kShGate))
                        sh_tgts[sh_nt++] = { gb, (int) NFF_SH, (int) (phys * (int64_t) LoraTarget::kDenseCount + (int64_t) LoraTarget::kShGate) };
                    if (lora_->has_dense(phys, LoraTarget::kShUp))
                        sh_tgts[sh_nt++] = { ub, (int) NFF_SH, (int) (phys * (int64_t) LoraTarget::kDenseCount + (int64_t) LoraTarget::kShUp) };
                    if (sh_nt > 0 && !lora_k::dense_multi_add_f32(xb, p.lora_sh_tmp, lora_->dense_descs_dev(),
                                                                  row_lora_v + b, nb, (int) N, lora_->max_rank(),
                                                                  stride, sh_tgts, sh_nt, (void*) sh_stream_, fused_lora)) {
                        err = "bulk: shared gate/up LoRA failed"; return false;
                    }
                    if (fused_swiglu_q81) {
                        sk::native_swiglu_quantize_q8_1(gb, ub, p.xq, (int) NFF_SH, nb, (void*) sh_stream_);
                        if (lora_->has_dense(phys, LoraTarget::kShDown)) {
                            if (!lora_k::swiglu_pair_f32(gb, ub, gb, nb, (int) NFF_SH, (void*) sh_stream_)) { err = "bulk: sh swiglu failed"; return false; }
                        }
                    } else {
                        if (!lora_k::swiglu_pair_f32(gb, ub, gb, nb, (int) NFF_SH, (void*) sh_stream_)) { err = "bulk: sh swiglu failed"; return false; }
                        sk::native_quantize_q8_1(gb, p.xq, (int) NFF_SH, nb, (void*) sh_stream_);
                    }
                    sk::native_mmvq(wsd->native_type, wsd->native_data, p.xq, sb, (int) NFF_SH, (int) N, nb, (void*) sh_stream_);
                    if (!sh_lora(LoraTarget::kShDown, gb, sb, b, nb, (int) NFF_SH, (int) N)) { err = "bulk: sh_down LoRA failed"; return false; }
                    if (nb > 1)
                        sk::bf16_gemv_fp32_mmvf_multi(xb, N, (const uint16_t*) wgi->data, p.sh_g + b, 1, N, 1, nb, (void*) sh_stream_);
                    else
                        sk::bf16_gemv_fp32_mmvf(xb, (const uint16_t*) wgi->data, p.sh_g + b, (int) N, 1, (void*) sh_stream_);
                    if (!lora_k::sigmoid_scale_rows_f32(sb, p.sh_g + b, nb, (int) N, (void*) sh_stream_)) { err = "bulk: sh sigmoid scale failed"; return false; }
                }
            } else {
                for (int64_t b = 0; b < n; b += sk::kVerifyMaxT) {
                    const int nb = (int) std::min<int64_t>(sk::kVerifyMaxT, n - b);
                    sk::shared_expert_multi(nb, p.mixed + (size_t) b * N, nullptr, nsw, (const uint16_t*) wgi->data,
                                            p.sh_gate + (size_t) b * NFF_SH, p.sh_up + (size_t) b * NFF_SH, p.sh_g + b,
                                            p.shared + (size_t) b * N, N, NFF_SH, (void*) sh_stream_, nullptr, 0);
                }
            }
            if (cudaEventRecord(ev_sh_join_, sh_stream_) != cudaSuccess) { err = "bulk: the shared join failed"; return false; }
        }
        st_end(ST_SH);
        if (pf_dbg_) { tend(&t_rtr_sh, "rtr+sh"); cudaEventRecord(p.te0, s); }

        const auto t_pub0 = std::chrono::steady_clock::now();   // §328 B1: the router readback's host stall
        if (pf_fring_slots_ > 0) {
            // The census, not the critical path: layer l-3's readback has been on the GPU's stream for three layers,
            // so this wait costs the pass nothing while the tier still sees every layer's routing.
            if (layer >= 3) {
                const int pb = (int) (layer - 3) & 3;
                if (cudaEventSynchronize(pf_ev_pub[pb]) != cudaSuccess) {
                    err = "bulk: the fused publish event failed"; return false;
                }
                std::atomic_thread_fence(std::memory_order_seq_cst);
                res_svc_.note((int) visit_phys_[(size_t) (layer - 3)], pf_h_ids[pb], n * K);
            }
        } else {
        if (cudaEventSynchronize(ev_pub_) != cudaSuccess) { err = "bulk: the publish event failed"; return false; }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        res_svc_.note((int) phys, p.h_ids, n * K);
        }
        if (pf_probe_) p.h_pub += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_pub0).count();

        // Routed expert preparation: skip q8_1 / int8 quantization when pf_f16ffn_ is active (quantize lazily on fallback).
        const sk::cpu::ExpertLayout& lay = sk::cpu::expert_layout();
        const auto& f = lay.fmt[(size_t) phys];
        sk::NativeExpertLayout L = sk::native_expert_layout(f.gu_type, f.d_type, (int) N, (int) NFF);
        if (f.had_d) { L.had_block = f.had_block; L.d_signs = had_sh_; }
        const float* xsrc = p.mixed;
        if (f.had_gu && had_gu_any_) {
            sk::hadamard_rows(p.mixed, p.xr, (int) n, (int) N, f.had_block, had_sx_, (void*) s);
            xsrc = p.xr;
        }
        // §334-C1 Step 2: the fused prompt arm.  quantize_act_native once per layer over the chunk's rows in natural
        // order; experts_native then reads each entry's activation row through the plan's token-row array, so no
        // gather into entry space is needed.  A Hadamard-folded down rotates inside experts_native between
        // set_down_rotation(true, signs) and the reset after the layer's waves (prefill.cpp:5425 / 5501).
        const bool use_fused = pf_fused_all_ && pf_fused_layer_ok(f);
        const bool use_fused_q36 = use_fused && pf_is_q36_fused(f);
        if (use_fused) {
            if (use_fused_q36) {
                strata::prefill::fused_q36::quantize_act_native(xsrc, n, (int) N, pf_fused_xa, (void*) s);
            } else {
                if (f.had_d) strata::prefill::fused::set_down_rotation(true, had_sh_);
                strata::prefill::fused::quantize_act_native(xsrc, n, (int) N, pf_fused_xa, (void*) s);
            }
            ++pf_fused_layers_;
        }
        const int64_t pf_avg = (n * K) / std::max<int64_t>(1, std::min<int64_t>(NE, n * K));
        const bool use_i8 = pf_i8_ && sk::native_expert_i8_prompt(L, pf_avg * pf_wave_);
        // §334-C1: what Strata's fused prompt kernels would take for this chunk - whether the shipped quant pair is
        // covered on this card, and the activation / grouping scratch the fused launch needs.  Read-only report: the
        // fused launch itself lands with the parity-gated arm.
        if (pf_fused_on() && layer == 0)
            std::fprintf(stderr,
                         "pf fused: native_supported %d gu_type %d d_type %d  rows %lld  act_bytes %.1f MiB"
                         "  group_bytes %.1f MiB  staged_fallbacks %d  override %d\n",
                         pf_fused_layer_ok(f) ? 1 : 0, L.gu_type, L.d_type,
                         (long long) n, strata::prefill::fused::act_bytes(n, (int) N) / 1048576.0,
                         strata::prefill::fused::group_bytes(n * K, (int) NE) / 1048576.0,
                         use_fused_q36 ? strata::prefill::fused_q36::staged_blob_fallbacks()
                                       : strata::prefill::fused::staged_blob_fallbacks(),
                         strata::prefill::pf_fused_override().load());
        bool fallback_q_ready = false;
        auto ensure_fallback_q = [&]() {
            if (fallback_q_ready) return;
            sk::quantize_q8_1_rows(xsrc, (int) n, (int) N, p.xq_e, (void*) s);
            if (use_i8) sk::native_expert_i8_quantize(xsrc, (int) n, (int) N, p.x_i8, (void*) s);
            fallback_q_ready = true;
        };
        if (pf_probe_) { if (use_i8) ++p.a_i8; else ++p.a_i16; }
        if (!pf_f16ffn_) ensure_fallback_q();
        if (pf_dbg_ && layer == 0)
            std::fprintf(stderr, "pf route layer 0: i8 %d f16ffn %d wave %lld avg_group_entries %lld  geom cap %lld max_blocks %lld sel_batch %lld idx_block %d\n",
                         (int) use_i8, (int) pf_f16ffn_, (long long) pf_wave_, (long long) (pf_avg * pf_wave_),
                         (long long) cap_, (long long) max_blocks_, (long long) pf_sel_batch_, (int) sh_.idx_block);

        // Counting sort entries by expert, then sort active experts by descending row count (§326) so hot experts
        // pack together and gemm_iq_f16_grouped's grid.y = n_groups * ceil(max_take / 256) launches minimal empty CTAs.
        // §334-C1 Step 3: fused::group() does this on the GPU from p.ids, so on the ring arm the host never reads
        // the router's output at all - active_e stays empty and the wave loop below runs zero iterations.
        if (pf_fring_slots_ == 0) {
        const auto t_sort0 = std::chrono::steady_clock::now();   // §328 B1: the host-side routing sort
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int64_t e = 0; e < n * K; ++e) ++cnt[(size_t) p.h_ids[e]];
        off[0] = 0;
        for (int64_t e = 0; e < NE; ++e) off[(size_t) e + 1] = off[(size_t) e] + cnt[(size_t) e];
        fill = off;
        for (int64_t e = 0; e < n * K; ++e) order[(size_t) fill[(size_t) p.h_ids[e]]++] = (int32_t) e;
        active_e.clear();
        for (int64_t e = 0; e < NE; ++e) if (cnt[(size_t) e] > 0) active_e.push_back((int32_t) e);
        std::sort(active_e.begin(), active_e.end(), [&](int32_t a, int32_t b) {
            if (cnt[(size_t) a] != cnt[(size_t) b]) return cnt[(size_t) a] > cnt[(size_t) b];
            return a < b;
        });
        if (pf_probe_) {
            p.h_sort += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_sort0).count();
            p.probe_layer_distinct += (int64_t) active_e.size();
        }
        }

        const int64_t blob_bytes = (int64_t) lay.blob_bytes((size_t) phys);
        const int64_t layer_stride = (blob_bytes + 255) & ~(int64_t) 255;

        int64_t wave = 0;
        size_t aidx = 0;
        int64_t done_in_e = 0;
        std::vector<int32_t> wave_exp, wave_slot;
        wave_exp.reserve((size_t) pf_wave_);
        wave_slot.reserve((size_t) pf_wave_);
        st_beg(ST_WAVE);
        while (!pf_skip_wave_ && aidx < active_e.size()) {
            const int32_t cur_e0 = active_e[aidx];
            if (done_in_e >= cnt[(size_t) cur_e0]) { ++aidx; done_in_e = 0; continue; }
            const int rslot = (int) (global_wave % pf_ring_depth_);
            const auto t_wave0 = std::chrono::steady_clock::now();   // §328 B1: per-wave host accounting
            double w_issue = 0, w_plan = 0, w_ffn = 0;
            int n_groups = 0;
            int64_t n_entries = 0;
            int64_t max_take = 0;
            wave_exp.clear();
            wave_slot.clear();
            bool all_h2d = true;
            while (aidx < active_e.size() && n_groups < (int) pf_wave_ && n_entries < pf_wave_entries_) {
                const int64_t e = active_e[aidx];
                const int64_t rem = cnt[(size_t) e] - done_in_e;
                if (rem <= 0) { ++aidx; done_in_e = 0; continue; }
                // Avoid splitting an expert across two waves (duplicate PCIe blob transfer) when it fits whole in the next wave.
                if (n_groups > 0 && rem > pf_wave_entries_ - n_entries && rem <= pf_wave_entries_) break;
                const int64_t take = std::min(rem, pf_wave_entries_ - n_entries);
                if (take > max_take) max_take = take;
                p.h_grp_start[n_groups] = (int32_t) n_entries;
                const int32_t slot = res_.empty() ? -1 : res_[(size_t) phys * NE + (size_t) e];
                if (slot >= 0) { ++pf_stats_.tier_hits; all_h2d = false; }
                if (pf_probe_ && (slot < 0 || (pf_f16ffn_ && !use_fused))) {
                    // A blob this pass has already streamed in an earlier chunk is a redundant reload: the
                    // §328 B1 term that separates v2's MB/tok from the frozen arm's.
                    uint8_t& seen = p.seen_blob[(size_t) phys * (size_t) NE + (size_t) e];
                    if (seen) ++p.probe_refetch; else { seen = 1; ++p.probe_distinct; }
                }
                wave_exp.push_back((int32_t) e);
                wave_slot.push_back(slot);
                for (int64_t r = 0; r < take; ++r) {
                    const int64_t oe = order[off[(size_t) e] + (size_t) (done_in_e + r)];
                    p.h_ent_tok[n_entries + r] = (int32_t) (oe / K);
                    p.h_ent_dst[n_entries + r] = (int32_t) oe;
                }
                n_entries += take;
                done_in_e += take;
                ++n_groups;
                if (done_in_e >= cnt[(size_t) e]) { ++aidx; done_in_e = 0; }
            }
            if (n_groups > slot_cap) { err = "bulk: the expert ring overflowed"; return false; }

            if (cudaStreamWaitEvent(p.copy_stream, p.ev_calc[rslot], 0) != cudaSuccess) {
                err = "bulk: the ring wait failed"; return false;
            }
            uint8_t* d_run = p.ring + (size_t) rslot * (size_t) slot_cap * (size_t) pf_slot_bytes_;
            uint8_t* h_run = p.h_ring ? (p.h_ring + (size_t) rslot * (size_t) slot_cap * (size_t) pf_slot_bytes_) : nullptr;

            bool all_pinned = all_h2d && n_groups > 0;
            if (all_pinned) {
                for (int gg = 0; gg < n_groups; ++gg)
                    if (!model_->expert_source().pinned((int) phys, wave_exp[(size_t) gg])) { all_pinned = false; break; }
            }
            const auto t_issue0 = std::chrono::steady_clock::now();   // §328 B1: the ring issue's host cost
            if (pf_skip_h2d_) {
                // Diagnostic arm only: the ring keeps whatever the previous wave left in it, so the results are
                // invalid.  The wall is the point — this prices the PCIe transfer out of the expert stage.
                for (int gg = 0; gg < n_groups; ++gg)
                    p.h_grp_ptr[gg] = (unsigned long long) (d_run + (size_t) gg * (size_t) layer_stride);
                pf_stats_.ring_slots += n_groups;
            } else if (all_pinned) {
                for (int gg = 0; gg < n_groups; ++gg) {
                    const uint8_t* src = model_->expert_source().blob_stable((int) phys, wave_exp[(size_t) gg]);
                    if (!src) { err = "bulk: an expert blob is not stable in the source"; return false; }
                    uint8_t* d_dst = d_run + (size_t) gg * (size_t) layer_stride;
                    p.h_grp_ptr[gg] = (unsigned long long) d_dst;
                    if (cudaMemcpyAsync(d_dst, src, (size_t) blob_bytes, cudaMemcpyHostToDevice, p.copy_stream) != cudaSuccess) {
                        err = "bulk: the pinned expert pull failed"; return false;
                    }
                }
                pf_stats_.ring_slots += n_groups;
                pf_stats_.h2d_bytes += (int64_t) n_groups * blob_bytes;
            } else if (all_h2d && h_run != nullptr && n_groups > 0) {
                if (cudaEventSynchronize(p.ev_copy[rslot]) != cudaSuccess) {
                    err = "bulk: the ring host event failed"; return false;
                }
                for (int gg = 0; gg < n_groups; ++gg) {
                    // §406(d): blob_parts() straight into the pinned run slot; blob_stable()'s pageable
                    // stage_buf_ is only the fallback for sources it cannot slice.
                    uint8_t* h_dst = h_run + (size_t) gg * (size_t) layer_stride;
                    sc::BlobPart parts[3];
                    const int np = model_->expert_source().blob_parts((int) phys, wave_exp[(size_t) gg], parts);
                    if (np > 0) {
                        for (int i = 0; i < np; ++i) std::memcpy(h_dst + parts[i].at, parts[i].p, (size_t) parts[i].n);
                    } else {
                        const uint8_t* src = model_->expert_source().blob_stable((int) phys, wave_exp[(size_t) gg]);
                        if (!src) { err = "bulk: an expert blob is not stable in the source"; return false; }
                        std::memcpy(h_dst, src, (size_t) blob_bytes);
                    }
                    p.h_grp_ptr[gg] = (unsigned long long) (d_run + (size_t) gg * (size_t) layer_stride);
                }
                const size_t xfer_bytes = (size_t) (n_groups - 1) * (size_t) layer_stride + (size_t) blob_bytes;
                if (cudaMemcpyAsync(d_run, h_run, xfer_bytes, cudaMemcpyHostToDevice, p.copy_stream) != cudaSuccess) {
                    err = "bulk: the expert pull failed"; return false;
                }
                pf_stats_.ring_slots += n_groups;
                pf_stats_.h2d_bytes += (int64_t) xfer_bytes;
            } else {
                if (h_run != nullptr && cudaEventSynchronize(p.ev_copy[rslot]) != cudaSuccess) {
                    err = "bulk: the ring host event failed"; return false;
                }
                int64_t rpos = 0;
                for (int gg = 0; gg < n_groups; ++gg) {
                    const int32_t slot = wave_slot[(size_t) gg];
                    const bool seat = (slot < 0) || (pf_f16ffn_ && !use_fused);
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
                        const bool notpinned = !model_->expert_source().pinned((int) phys, wave_exp[(size_t) gg]);
                        // §336-B1 (3): the wave arm's staging ring is pinned on the first blob that needs it, for
                        // the same reason as the fused arm's (see pf_issue): host_staged has been 0 on every
                        // banked board, and the eager 298.2 MiB pin was paid at every open anyway.  A pin failure
                        // leaves h_run null and the copy reads the source pageable, as under PF_PINRING=0.
                        if (pf_borrow_ && h_run == nullptr && notpinned) {
                            std::string rerr;
                            p.h_ring = pf_pin_ring_get((size_t) pf_ring_slots_ * (size_t) pf_slot_bytes_, rerr);
                            if (p.h_ring == nullptr) (void) cudaGetLastError();
                            else h_run = p.h_ring + (size_t) rslot * (size_t) slot_cap * (size_t) pf_slot_bytes_;
                        }
                        const void* copy_src = nullptr;
                        if (h_run != nullptr && notpinned) {
                            // §406(d): blob_parts() straight into the pinned slot; blob_stable() only as fallback.
                            uint8_t* h_dst = h_run + (size_t) rpos * (size_t) layer_stride;
                            sc::BlobPart parts[3];
                            const int np = model_->expert_source().blob_parts((int) phys, wave_exp[(size_t) gg], parts);
                            if (np > 0) {
                                for (int i = 0; i < np; ++i) std::memcpy(h_dst + parts[i].at, parts[i].p, (size_t) parts[i].n);
                            } else {
                                const uint8_t* src = model_->expert_source().blob_stable((int) phys, wave_exp[(size_t) gg]);
                                if (!src) { err = "bulk: an expert blob is not stable in the source"; return false; }
                                std::memcpy(h_dst, src, (size_t) blob_bytes);
                            }
                            copy_src = h_dst;
                        } else {
                            const uint8_t* src = model_->expert_source().blob_stable((int) phys, wave_exp[(size_t) gg]);
                            if (!src) { err = "bulk: an expert blob is not stable in the source"; return false; }
                            copy_src = src;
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
            if (pf_probe_) { w_issue = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_issue0).count(); p.h_issue += w_issue; }
            const auto t_plan0 = std::chrono::steady_clock::now();   // §328 B1: the plan block's host cost
            const int ps = (int) (global_wave % pf_plan_depth_);
            if (cudaEventSynchronize(p.ev_plan[ps]) != cudaSuccess) {
                err = "bulk: the plan block event failed"; return false;
            }
            int32_t* hp = p.h_plan_slot[ps];
            unsigned long long* hp_ptr = reinterpret_cast<unsigned long long*>(hp + p.ptr_off);
            int32_t* dst_h = hp + 4 + (capE + 1);
            int32_t* tok_h = dst_h + capE;
            p.h_grp_start[n_groups] = (int32_t) n_entries;
            std::memcpy(hp_ptr, p.h_grp_ptr, (size_t) n_groups * 8);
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
            if (cudaEventRecord(p.ev_copy[rslot], p.copy_stream) != cudaSuccess ||
                cudaStreamWaitEvent(s, p.ev_copy[rslot], 0) != cudaSuccess) { err = "bulk: the ring join failed"; return false; }
            if (pf_probe_) { w_plan = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_plan0).count(); p.h_planup += w_plan; }
            const auto t_ffn0 = std::chrono::steady_clock::now();    // §328 B1: the FFN launch block's host cost
            if (pf_dbg_verbose || (pf_dbg_ && layer == 0 && wave < 4)) {
                std::fprintf(stderr, "pf wave %lld layer %d: groups %d entries %lld max_take %lld avg_take %.1f gu %d d %d pinned %d\n",
                             (long long) wave, (int) layer, n_groups, (long long) n_entries, (long long) max_take,
                             n_groups > 0 ? (double) n_entries / n_groups : 0.0, L.gu_type, L.d_type, all_pinned ? 1 : 0);
                std::fflush(stderr);
            }
            bool ffn_f16 = pf_skip_ffn_ && n_groups > 0;   // diagnostic arm: no routed FFN launch at all
            // §334-C1 Step 2: the fused launch, mirroring prefill.cpp:8235-8249.  One Batch for the wave's groups -
            // their blob pointers are already in p.h_grp_ptr, the resident ones at their device slot, the streamed
            // ones at the ring - the group bounds are the plan's own group-start array, and the down product lands in
            // p.dm for the existing scatter into token-major parts rows.
            if (!pf_skip_ffn_ && use_fused && n_groups > 0 && n_groups <= strata::prefill::fused::kMaxBatch) {
                strata::prefill::fused::group_bounds(p.plan_dev + 4, n_groups, pf_fused_scratch, (void*) s);
                if (use_fused_q36) {
                    const strata::prefill::fused_q36::NativeGeom ng36{L.gu_type, L.d_type, L.gu_row, L.d_row, L.up_off, L.down_off};
                    strata::prefill::fused_q36::Batch fb36;
                    fb36.e0 = 0;
                    fb36.e1 = n_groups;
                    for (int gg = 0; gg < n_groups; ++gg) fb36.blob[gg] = (const uint8_t*) p.h_grp_ptr[gg];
                    strata::prefill::fused_q36::experts_native_ext(fb36, ng36, n_groups, n_entries, pf_fused_scratch,
                                                                   pf_fused_xa, p.plan_dev + 4 + (capE + 1) + capE,
                                                                   pf_fused_ha, p.dm, (void*) s);
                } else {
                    const strata::prefill::fused::NativeGeom ng{L.gu_type, L.d_type, L.gu_row, L.d_row, L.up_off, L.down_off};
                    strata::prefill::fused::Batch fb;
                    fb.e0 = 0;
                    fb.e1 = n_groups;
                    for (int gg = 0; gg < n_groups; ++gg) fb.blob[gg] = (const uint8_t*) p.h_grp_ptr[gg];
                    strata::prefill::fused::want_dm_f16(false);
                    strata::prefill::fused::experts_native(fb, ng, n_groups, n_entries, pf_fused_scratch, pf_fused_xa,
                                                           p.plan_dev + 4 + (capE + 1) + capE, pf_fused_ha, p.dm, (void*) s);
                }
                v2ffn::scatter_f32_rows(p.dm, p.plan_dev + 4 + (capE + 1), p.parts, n_entries, (int) N, s);
                ffn_f16 = true;
                ++pf_fused_waves_;
            } else if (!pf_skip_ffn_ && pf_f16ffn_ && p.xf && n_groups > 0) {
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
            if (!pf_skip_ffn_ && !ffn_f16) {
                ensure_fallback_q();
                if (use_i8)
                    sk::native_expert_i8(L, (const unsigned long long*) (p.plan_dev + p.ptr_off), p.plan_dev + 4,
                                         p.plan_dev, p.plan_dev + 4 + (capE + 1), p.plan_dev + 4 + (capE + 1) + capE,
                                         (int) pf_wave_, (int) pf_wave_entries_, p.x_i8, p.scratch_i8, p.parts, (void*) s);
                else
                    sk::native_expert_grouped(L, (const unsigned long long*) (p.plan_dev + p.ptr_off), p.plan_dev + 4,
                                              p.plan_dev, p.plan_dev + 4 + (capE + 1), p.plan_dev + 4 + (capE + 1) + capE,
                                              (int) pf_wave_entries_, (int) pf_wave_entries_, p.xq_e, p.expert_scratch,
                                              p.parts, (void*) s, n_groups);
            }
            if (cudaEventRecord(p.ev_calc[rslot], s) != cudaSuccess) { err = "bulk: the wave event failed"; return false; }
            pf_stats_.entries += n_entries;
            if (pf_probe_) {
                w_ffn = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_ffn0).count();
                p.h_ffn += w_ffn;
                p.h_rest += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_wave0).count() - w_issue - w_plan - w_ffn;
            }
            ++wave;
            ++global_wave;
        }

        // §334-C1 Step 3: the zero-host-sync expert stage (prefill.cpp:5429-5499 ported).  group() puts the chunk's
        // rows*K pairs into expert order on the GPU; the launches then walk the layer's experts in batches of at
        // most kMaxBatch, at most a third of the ring streamed per batch, and each batch joins the copy stream
        // through an event.  Nothing here reads the router, the plan or a ring slot back to the host.
        if (pf_fring_slots_ > 0) {
            if (!use_fused) { err = "bulk: the fused ring arm met a layer the fused kernels do not cover"; return false; }
            // The ring's free window is [consumed, consumed + ring): a slot may only be re-issued once the batch
            // that read its previous occupant has been launched, because that launch is what enqueues the
            // cudaEventRecord the copy stream waits on.  Issuing past that window makes the wait refer to an older
            // record and lets a copy overwrite a slot a pending batch still reads - the frozen engine's give_back
            // (prefill.cpp:5496-5499) is the same invariant.
            const int64_t ahead = std::min<int64_t>(layer + 2, n_visits_);
            const size_t want = (size_t) pf_f_seq_start[(size_t) ahead];
            if (!pf_issue(pf_f_free_copy_ ? std::min(want, pf_k_issued + (size_t) 2048)
                                          : std::min(want, pf_k_consumed + (size_t) pf_fring_slots_))) return false;
            const strata::prefill::fused::NativeGeom ng{L.gu_type, L.d_type, L.gu_row, L.d_row, L.up_off, L.down_off};
            strata::prefill::fused::group(p.ids, n * K, (int) K, (int) NE, pf_fused_scratch,
                                          (int32_t*) pf_fused_slot, (int32_t*) pf_fused_src, (void*) s);
            const size_t kend = (size_t) pf_f_seq_start[(size_t) layer + 1];
            size_t k = (size_t) pf_f_seq_start[(size_t) layer];
            const size_t per = std::max<size_t>(1, (size_t) pf_fring_slots_ / 3);
            const int per_launch = strata::prefill::fused::kMaxBatch;
            const int32_t lbase = (int32_t) (phys * NE);
            for (int32_t e = 0; e < NE; ) {
                strata::prefill::fused::Batch b;
                b.e0 = e;
                const size_t k0 = k;
                for (; e < NE && e - b.e0 < per_launch; ++e) {
                    if (k < kend && pf_f_seq[k] == lbase + e) {
                        if (k - k0 == per) break;   // at most a third of the ring streamed per launch (prefill.cpp:5433)
                        b.blob[e - b.e0] = (const uint8_t*) pf_fring +
                                           (k % (size_t) pf_fring_slots_) * pf_slot_bytes_;
                        ++k;
                    } else {                        // not streamed: resident, read in place at its device slot
                        const int32_t slot = res_.empty() ? -1 : res_[(size_t) phys * NE + (size_t) e];
                        if (slot < 0) { err = "bulk: the fused blob stream lost an expert"; return false; }
                        b.blob[e - b.e0] = (const uint8_t*) model_->experts().device_slot((size_t) slot);
                        ++pf_f_resident_;
                        ++pf_stats_.tier_hits;
                    }
                }
                b.e1 = e;
                if (k > k0 &&
                    cudaStreamWaitEvent(s, pf_f_ev_copy[(k - 1) % (size_t) pf_fring_slots_], 0) != cudaSuccess) {
                    err = "bulk: the fused ring join failed"; return false;
                }
                if (!pf_skip_ffn_) {   // Step 3b diagnostic arm: the H2D stream with no expert kernels competing
                if (use_fused_q36) {
                    const strata::prefill::fused_q36::NativeGeom ng36{L.gu_type, L.d_type, L.gu_row, L.d_row, L.up_off, L.down_off};
                    strata::prefill::fused_q36::Batch b36;
                    b36.e0 = b.e0; b36.e1 = b.e1;
                    for (int bi = 0; bi < b.e1 - b.e0; ++bi) b36.blob[bi] = b.blob[bi];
                    strata::prefill::fused_q36::experts_native_ext(b36, ng36, (int) NE, n * K, pf_fused_scratch,
                                                                   pf_fused_xa, (const int32_t*) pf_fused_src,
                                                                   pf_fused_ha, p.dm, (void*) s);
                } else {
                    strata::prefill::fused::want_dm_f16(false);
                    strata::prefill::fused::experts_native(b, ng, (int) NE, n * K, pf_fused_scratch, pf_fused_xa,
                                                           (const int32_t*) pf_fused_src, pf_fused_ha, p.dm, (void*) s);
                }
                }
                for (size_t kk = k0; kk < k; ++kk)
                    if (cudaEventRecord(pf_f_ev_calc[kk % (size_t) pf_fring_slots_], s) != cudaSuccess) {
                        err = "bulk: the fused slot release failed"; return false;
                    }
                // The batch just launched is what frees those slots: advance the watermark and refill the ring to
                // the top of its window, so the copy stream stays a full ring ahead of the compute (prefill.cpp:5498).
                pf_k_consumed = std::max(pf_k_consumed, k);
                if (!pf_issue(pf_f_free_copy_ ? std::min(want, pf_k_issued + (size_t) 2048)
                                              : std::min(want, pf_k_consumed + (size_t) pf_fring_slots_))) return false;
                ++pf_f_launches_;
            }
            // parts stays pair-major, the layout native_moe_combine_multi already reads: pair p's product sits at
            // dm row slot[p], so the combine is a gather by group()'s map rather than the wave plan's scatter.
            v2ffn::gather_f32_rows(p.dm, (const int32_t*) pf_fused_slot, p.parts, n * K, (int) N, s);
            pf_stats_.entries += n * K;
        }

        if (use_fused && f.had_d) strata::prefill::fused::set_down_rotation(false, nullptr);
        if (pf_fused_on()) {
            std::fprintf(stderr, "pf fused waves: layers %lld waves %lld staged_fallbacks %d ring %d streamed %lld "
                                 "launches %lld resident %lld host_staged %lld\n",
                         (long long) pf_fused_layers_, (long long) pf_fused_waves_,
                         strata::prefill::fused::staged_blob_fallbacks(),
                         pf_fring_slots_, (long long) pf_f_streamed_, (long long) pf_f_launches_,
                         (long long) pf_f_resident_, (long long) pf_f_staged_);
            std::fflush(stderr);
        }
        if (pf_probe_ && cudaEventRecord(p.cs1, p.copy_stream) != cudaSuccess) {
            err = "bulk: the copy span event failed"; return false;
        }
        st_end(ST_WAVE);
        if (pf_dbg_) pf_ck("waves");
        st_beg(ST_COMB);
        if (!sh_fast && cudaStreamWaitEvent(s, ev_sh_join_, 0) != cudaSuccess) {
            err = "bulk: the shared expert could not join"; return false;
        }
        sk::native_moe_combine_multi(p.parts, p.w, p.shared, p.bo, N, K, (int) n, (void*) s);
        if (lora_active && lora_->has_moe(phys)) {
            if (!lora_k::moe_post_route_f32(p.mixed, p.ids, p.w, p.bo, p.lora_moe_tmp,
                                            lora_->moe_descs_dev(), row_lora_v, (int) n, (int) N, (int) K,
                                            lora_->max_rank(), (int) lora_->moe_adapter_stride(), (int) phys,
                                            /*accumulate_into_out=*/true, (void*) s)) {
                err = "bulk: post-routing MoE LoRA launch failed";
                return false;
            }
        }
        if (loop_on && !pf_all_bypass && loop_adapter_->has_block_lora((int) phys, loop_pass)) {
            if (!loop_adapter_->apply_block_lora((int) phys, loop_pass, /*is_mlp=*/true, p.mixed, p.bo,
                                                 p.loop_flag_dev, p.loop_tmp, (int) n, (void*) s, p.cublas)) {
                err = "bulk: loop mlp block LoRA failed";
                return false;
            }
        }
        if (pf_dbg_) pf_ck("combine");
        nan_scan(layer, "parts", p.parts, (size_t) n * K * N);
        nan_scan(layer, "ffn out", p.bo, (size_t) n * N);
        if (tap_cap && taps_on_) {
            // §343 M4-2: the zero-VRAM prompt-tap capture, at exactly the point the window path takes its
            // tap (composition.cpp:2787, right after the combine and before any later fold of bo into R).
            // Rows of THIS chunk that fall in the capture window go through the same shipped df2_tap_gr in
            // <= 64-row tiles into one 64*N*4 B scratch, then straight to pinned host.  Inactive callers
            // (tap_cap == null, the shipped default) run zero extra kernels and allocate zero bytes here.
            // §347 M3-1: the capture window is absolute positions, so it is intersected per segment.
            int slot = -1;
            if (loop_on) {
                if (strata_loop_is_tap_visit(loop_adapter_->meta(), loop_adapter_->num_passes(),
                                             (int) phys, loop_pass, pf_all_bypass) &&
                    phys < (int64_t) tap_slot_phys_.size()) {
                    slot = tap_slot_phys_[(size_t) phys];
                }
            } else {
                slot = layer < (int) tap_slot_.size() ? tap_slot_[(size_t) layer] : -1;
            }
            for (PfSeg& sg : segs) {
                const int64_t lo = std::max<int64_t>(sg.pos0, tap_cap->first_pos);
                const int64_t hi = std::min<int64_t>(sg.pos0 + sg.n, tap_cap->first_pos + tap_cap->n_rows);
                if (slot >= 0 && hi > lo) {
                    const int64_t tap_hc = g.hc, nt = (int64_t) tap_layers_.size();   // M6-Win: renamed from 'HC' - it shadowed the pass-level HC (MSVC C4456)
                    if (!p.tap_scratch &&
                        cudaMalloc((void**) &p.tap_scratch, (size_t) 64 * (size_t) N * sizeof(float)) != cudaSuccess) {
                        p.tap_scratch = nullptr;
                        err = "bulk: the prompt-tap capture scratch could not be allocated";
                        return false;
                    }
                    for (int64_t r0 = lo - sg.pos0; r0 < hi - sg.pos0; r0 += 64) {
                        const int tr = (int) std::min<int64_t>(64, hi - sg.pos0 - r0);
                        const int64_t r = sg.off + r0;
                        sk::df2_tap_gr(p.R + (size_t) r * tap_hc * N, tap_hc * N, p.bo + (size_t) r * N, N,
                                       p.inj2 + (size_t) r * tap_hc, tap_hc, p.tap_scratch, N, tr, N, (int) tap_hc, (void*) s);
                        const int64_t abs_row = sg.pos0 + r0;
                        float* dst = tap_cap->host + ((abs_row - tap_cap->first_pos) * nt + (int64_t) slot) * N;
                        if (cudaMemcpyAsync(dst, p.tap_scratch, (size_t) tr * N * sizeof(float),
                                            cudaMemcpyDeviceToHost, s) != cudaSuccess) {
                            err = "bulk: the prompt-tap capture copy failed";
                            return false;
                        }
                    }
                }
            }
        }
        bool mat_after = (layer + 1 == n_visits_);
        if (loop_on && !pf_all_bypass) {
            const bool has_next = (layer + 1 < n_visits_);
            const int next_phys = has_next ? (int) visit_phys_[(size_t) layer + 1] : -1;
            const int next_pass = has_next ? visit_repeat_[(size_t) layer + 1] : -1;
            mat_after = mat_after || strata_loop_materialize_after(loop_adapter_->meta(), loop_adapter_->num_passes(),
                                                                   (int) phys, loop_pass, has_next, next_phys, next_pass);
        }
        if (mat_after) {
            if (has_hc) {
                sk::gr_write_multi(p.R, p.bo, p.inj2, sk::GrShapes{N, g.hc, g.hc_lr}, p.R, (int) n, (void*) s);
                if (pf_dbg_) pf_ck("gr_write");
            } else {
                sk::add_inplace(p.R, p.bo, n * N, (void*) s);
                if (pf_dbg_) pf_ck("res_add");
            }
        }
        if (loop_on && !pf_all_bypass) {
            const StrataLoopMeta& lm = loop_adapter_->meta();
            const size_t r_bytes = (size_t) n * (size_t) g.hc_dim() * sizeof(float);
            if (strata_loop_save_anchor_after(lm, (int) phys, loop_pass)) {
                if (cudaMemcpyAsync(p.loop_R_anchor, p.R, r_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                    err = "bulk: loop save_anchor_after failed";
                    return false;
                }
            }
            if (strata_loop_save_mprev_after(lm, (int) phys, loop_pass)) {
                if (loop_pass == 0) {
                    if (cudaMemcpyAsync(p.loop_R_m0, p.R, r_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                        err = "bulk: loop save R_m0 failed";
                        return false;
                    }
                }
                if (cudaMemcpyAsync(p.loop_R_mprev, p.R, r_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                    err = "bulk: loop save R_mprev failed";
                    return false;
                }
                if (loop_pass == loop_adapter_->num_passes() - 1) {
                    if (!loop_adapter_->restore_bypass_rows(p.R, p.loop_R_m0, p.loop_flag_dev, (int) n, (void*) s)) {
                        err = "bulk: loop restore_bypass_rows failed";
                        return false;
                    }
                }
            }
        }
        st_end(ST_COMB);
        if (pf_dbg_) tend(&t_exp, "exp");
    }

    // A stream whose PLE table is closed never runs the PLE block, so its history region is whatever the handle
    // holds for the whole pass.  Lift it here - still inside the pass's event span, so the tail write below sees
    // it landed - and gate (c) stays a byte comparison rather than a comparison against uninitialised memory.
    for (PfSeg& sg : segs) {
        if (!sg.snap_on || ple_open || ssb.ple_bytes <= 0) continue;
        if (cudaMemcpyAsync(sg.snap + ssb.gdn_bytes, sg.c->handle.ple_hist, (size_t) ssb.ple_bytes,
                            cudaMemcpyDeviceToHost, s) != cudaSuccess) {
            err = "bulk snapshot: the PLE history copy failed"; return false;
        }
        ++sg.snap_ple_n;
    }

    // §334-C1 Step 3: the census lags the pass by three layers, so the last three layers' routing is noted here -
    // their readbacks landed long ago and the tier's census stays complete.
    if (pf_fring_slots_ > 0) {
        for (int64_t l = std::max<int64_t>(0, n_visits_ - 3); l < n_visits_; ++l) {
            const int pb = (int) (l & 3);
            if (cudaEventSynchronize(pf_ev_pub[pb]) != cudaSuccess) {
                err = "bulk: the fused publish event failed"; return false;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            res_svc_.note((int) visit_phys_[(size_t) l], pf_h_ids[pb], n * K);
        }
    }

    // The tier retargets on the pass's own routing census when the tier is still resident; when bulk_open released
    // the tier for wide streaming, the prompt's counts keep accumulating in res_svc_ and bulk_close (at the
    // prompt->decode transition) restores and refills the tier in one pass via 07f76352.
    // §336-B1: with the zero-copy borrow the tier is mapped and its tail IS the pass's scratch.  The residency
    // service seats by scanning live slots for ones no entry claims (residency_service.cpp:642) and then
    // assign_slot()s what it finds (residency_service.cpp:554) - the borrowed slots have no entries by
    // construction, so an un-gated retarget here would DMA expert blobs across the pass's own buffers and publish
    // them as resident.  The prompt's counts keep accumulating in res_svc_; the borrow return at bulk_close does
    // the one refill, bounded by the slots actually overwritten.
    if (!tier_released_ && !tier_borrowed_ && !res_.empty() && res_svc_.enabled()) {
        res_svc_.break_epoch(pf_res_swaps_);
        if (!res_svc_.epoch_window_end(model_->experts(), model_->expert_source(), res_, (void*) s, err,
                                       &model_->expert_ranking()))
            return false;
    }

    if (pf_dbg_) cudaEventRecord(p.te0, s);

    if (cudaEventRecord(p.ev_expert_b, s) != cudaSuccess || cudaEventSynchronize(p.ev_expert_b) != cudaSuccess) {
        err = "bulk: the pass did not finish"; return false;
    }
    float ms_span = 0.f;
    // §541 A-GI: a census read of an event span must eat its own non-success answer (hg_query_take) - an
    // unconsumed code here outlives the pass and convicts the next window's kernel launch.
    if (hg_query_take(cudaEventElapsedTime(&ms_span, p.ev_expert_a, p.ev_expert_b)) == cudaSuccess) pf_stats_.ms_expert += ms_span;
    pf_stats_.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wall).count();
    ++pf_stats_.chunks;
    pf_stats_.rows += n;
    for (PfSeg& sg : segs) {
        sg.c->pos_next = sg.pos0 + sg.n;
        if (!sg.snap_on) continue;
        // One pass, one chunk, one boundary.  If a stateful layer never saw the boundary the block would be
        // silently short - refuse instead.  The per-layer lifts were queued before the pass's closing event, so
        // the event sync above has already landed them in host memory.
        const int64_t want_qsa_snap = has_idx ? n_qsa_ : 0;
        if (sg.snap_gdn_n != n_gdn_ || sg.snap_qsa_n != want_qsa_snap ||
            sg.snap_ple_n != ((ple_open || ssb.ple_bytes > 0) ? 1 : 0)) {
            err = "bulk snapshot: the boundary did not reach every stateful layer (gdn " +
                  std::to_string(sg.snap_gdn_n) + "/" + std::to_string(n_gdn_) + ", qsa " +
                  std::to_string(sg.snap_qsa_n) + "/" + std::to_string(want_qsa_snap) + ", ple " +
                  std::to_string(sg.snap_ple_n) + ")";
            return false;
        }
        // The block's tail, in save_state's order: the PLE predecessors as of the boundary row, then pos_next AT
        // the boundary - not the chunk's end, which is what c.pos_next now holds for the stream.
        char* snap_tail = sg.snap + ssb.gdn_bytes + ssb.ple_bytes + state_idx_bytes();
        std::memcpy(snap_tail, sg.snap_ple_prev, sizeof sg.snap_ple_prev);
        const int64_t pos_at_snap = sg.pos0 + sg.snap_at;
        std::memcpy(snap_tail + sizeof sg.snap_ple_prev, &pos_at_snap, sizeof pos_at_snap);
        std::fprintf(stderr,
                     "pf snapshot single-pass: rows %lld boundary %lld slices gdn %lld/%lld qsa %lld/%lld ple %lld\n",
                     (long long) sg.n, (long long) sg.snap_at, (long long) sg.snap_gdn_n, (long long) n_gdn_,
                     (long long) sg.snap_qsa_n, (long long) n_qsa_, (long long) sg.snap_ple_n);
        std::fflush(stderr);
    }
    if (pf_probe_) {
        float cs_ms = 0.f;
        if (hg_query_take(cudaEventElapsedTime(&cs_ms, p.cs0, p.cs1)) == cudaSuccess) p.c_copy += cs_ms;
        const double wall = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_wall).count();
        const int64_t ring_c = pf_stats_.ring_slots - ring0, h2d_c = pf_stats_.h2d_bytes - h2d0;
        const int64_t tier_c = pf_stats_.tier_hits - tier0;
        const double hsum = p.h_pub + p.h_sort + p.h_issue + p.h_planup + p.h_ffn + p.h_rest;
        std::fprintf(stderr,
                     "pf probe chunk rows %lld wall %.1f ms (%.1f tok/s)  expert_gpu %.1f  copy_span %.1f (%.1f%% of wall)\n",
                     (long long) n, wall, 1000.0 * n / wall, ms_span, p.c_copy, 100.0 * p.c_copy / wall);
        std::fprintf(stderr,
                     "pf probe blobs: streamed %lld distinct %lld refetched %lld (%.1f%%)  layer_distinct %lld  "
                     "tier_hits %lld  h2d %.1f MiB (%.2f MB/tok)\n",
                     (long long) ring_c, (long long) p.probe_distinct, (long long) p.probe_refetch,
                     100.0 * (double) p.probe_refetch / (double) std::max<int64_t>(1, ring_c),
                     (long long) p.probe_layer_distinct, (long long) tier_c,
                     (double) h2d_c / (1024.0 * 1024.0), (double) h2d_c / (double) n / (1024.0 * 1024.0));
        std::fprintf(stderr,
                     "pf probe host ms: pub %.1f sort %.1f issue %.1f plan %.1f ffn_launch %.1f rest %.1f"
                     "  sum %.1f (%.1f%% of wall)\n",
                     p.h_pub, p.h_sort, p.h_issue, p.h_planup, p.h_ffn, p.h_rest, hsum, 100.0 * hsum / wall);
        std::fprintf(stderr,
                     "pf probe arms (cumulative): gdn fast %lld slow %lld  hc fast %lld slow %lld  "
                     "shared fast %lld slow %lld  routed i8 %lld f16 %lld\n",
                     (long long) p.a_gdn_fast, (long long) p.a_gdn_slow, (long long) p.a_hc_fast,
                     (long long) p.a_hc_slow, (long long) p.a_sh_fast, (long long) p.a_sh_slow,
                     (long long) p.a_i8, (long long) p.a_i16);
        std::fflush(stderr);
    }

    // The head, always including the chunk's last cell (the answer's first token).  This is finish_window's
    // head block (composition.cpp:1338-1400) at chunk width: the output_hc_* mixer with apply=false, the q8 arm
    // when the pack carries hc_q8 images, the native head's own type/weights, and the IL projection when the
    // head supports it.  The shipped env gates (STRATA_HEAD_MIX_MULTI, STRATA_MMVQ_IL) default on; the pass
    // takes the shipped defaults rather than re-reading the environment.
    st_beg(ST_HEAD);
    // §347 M3-1: the head answers the stride rows plus the last row of EVERY segment.  Each row carries its
    // absolute position and its own logits callback (only the single-slot wrapper ever sets a callback).
    struct HeadRow { int64_t buf_row, pos; void (*fn)(void*, int64_t, const float*); void* ctx; };
    std::vector<HeadRow> rows;
    for (PfSeg& sg : segs) {
        if (sg.logits_stride > 0)
            for (int64_t t = 0; t < sg.n; ++t)
                if ((sg.pos0 + t) % sg.logits_stride == 0)
                    rows.push_back({sg.off + t, sg.pos0 + t, sg.on_logits, sg.cb_ctx});
        if (rows.empty() || rows.back().buf_row != sg.off + sg.n - 1)
            rows.push_back({sg.off + sg.n - 1, sg.pos0 + sg.n - 1, sg.on_logits, sg.cb_ctx});
    }
    const sc::WeightRef* hn = has_hc ? model_->weights().find("output_hc_norm.weight")
                                     : model_->weights().find("output_norm.weight");
    const sc::WeightRef* hd = has_hc ? model_->weights().find("output_hc_down.weight") : nullptr;
    const sc::WeightRef* hu = has_hc ? model_->weights().find("output_hc_up.weight") : nullptr;
    if (has_hc ? (!hn || !hd || !hu) : !hn) {
        err = has_hc ? "bulk: an output_hc_* weight is missing" : "bulk: output_norm.weight is missing";
        return false;
    }
    if (!model_->head().loaded()) { err = "bulk: the native head is not loaded"; return false; }
    for (size_t r0 = 0; r0 < rows.size(); r0 += sk::kFusedGrMaxT) {
        const int HT = (int) std::min<size_t>(sk::kFusedGrMaxT, rows.size() - r0);
        bool q8_head = false;
        if (!has_hc) {
            for (int t = 0; t < HT; ++t) {
                const int64_t r = rows[r0 + (size_t) t].buf_row;
                sk::native_qsa_rms_norm_weighted(p.R + (size_t) r * N, (const float*) hn->data,
                                                 p.head_mixed + (size_t) t * N, (int) N, 1, eps, (void*) s);
            }
        } else {
        const bool mix_q8 = hd->hc_q8 != nullptr && hu->hc_q8 != nullptr;
        if (mix_q8) {
            sk::FusedGrArgs fa[sk::kFusedGrMaxT]{};
            for (int t = 0; t < HT; ++t) {
                const int64_t r = rows[r0 + (size_t) t].buf_row;
                sk::FusedGrArgs& a = fa[t];
                a.R = p.R + (size_t) r * HC * N; a.R_out = p.R + (size_t) r * HC * N; a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.w_inject = nullptr;
                a.q8_down = (const uint8_t*) hd->hc_q8; a.q8_up = (const uint8_t*) hu->hc_q8;
                a.eps = eps; a.lo = p.lo + (size_t) r * g.hc_lr; a.rs = p.rs + (size_t) r * HC;
                a.mixed = p.head_mixed + (size_t) t * N;
                a.n_embd = N; a.hc = HC; a.hc_lr = g.hc_lr;
            }
            q8_head = sk::fused_gr_read_multi(fa, HT, p.xn, (void*) s, nullptr, 0);
        } else {
            if (hn->kind != sc::WeightKind::F32 || hd->kind != sc::WeightKind::Bf16InF32 ||
                hu->kind != sc::WeightKind::Bf16InF32) {
                err = "bulk: the output_hc_* weights have the wrong engine forms"; return false;
            }
            sk::FusedGrArgs fa[sk::kFusedGrMaxT]{};
            for (int t = 0; t < HT; ++t) {
                const int64_t r = rows[r0 + (size_t) t].buf_row;
                sk::FusedGrArgs& a = fa[t];
                a.R = p.R + (size_t) r * HC * N; a.R_out = p.R + (size_t) r * HC * N; a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.eps = eps;
                a.lo = p.lo + (size_t) r * g.hc_lr; a.rs = p.rs + (size_t) r * HC;
                a.mixed = p.head_mixed + (size_t) t * N;
                a.n_embd = N; a.hc = HC; a.hc_lr = g.hc_lr;
            }
            q8_head = sk::fused_gr_read_multi(fa, HT, p.xn, (void*) s, nullptr, 0);
        }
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
        for (int t = 0; t < HT; ++t) {
            const HeadRow& hr = rows[r0 + (size_t) t];
            if (hr.fn) hr.fn(hr.ctx, hr.pos, p.head_logits + (size_t) t * n_vocab_);
        }
    }
    st_end(ST_HEAD);
    if (pf_dbg_) {
        tend(&t_head, "head");
        t_qsa = t_q1 + t_q2 + t_q3 + t_q4 + t_q5;
        std::fprintf(stderr, "pf stages: ple %.1f  hc %.1f  gdn %.1f  qsa %.1f  rtr+sh %.1f  expert %.1f  head %.1f ms  wmma %d/%d  f16ffn %lld/%lld\n",
                     t_ple, t_hc, t_gdn, t_qsa, t_rtr_sh, t_exp, t_head,
                     (int) pf_wmma_hits_, (int) (pf_wmma_hits_ + pf_wmma_misses_),
                     (long long) pf_f16_hits_, (long long) (pf_f16_hits_ + pf_f16_misses_));
        std::fprintf(stderr, "pf qsa: kv+proj %.1f  indexer %.1f  q+qidx %.1f  select %.1f  attn+wo %.1f ms\n",
                     t_q1, t_q2, t_q3, t_q4, t_q5);
    }

    // §328 B3: the stage table.  Read after the chunk's own sync, so every span has completed; nothing in the
    // pass was made to wait for these events, so the pipeline the numbers describe is the shipped one.
    if (pf_stage_) {
        static const char* kStageName[Pf::pf_n_stage_] = {
            "hc_attn", "hc_ffn", "ple", "gdn", "qsa", "rtr+shared", "expert_wave", "combine+gr", "head" };
        double sum = 0.0;
        for (int k = 0; k < Pf::pf_n_stage_; ++k) {
            for (int i = 0; i < p.st_n[k]; ++i) {
                float ms = 0.f;
                if (hg_query_take(cudaEventElapsedTime(&ms, p.st_a[k][i], p.st_b[k][i])) == cudaSuccess) p.st_ms[k] += ms;
            }
            sum += p.st_ms[k];
        }
        const double wall = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_wall).count();
        std::fprintf(stderr, "pf stage ms:");
        for (int k = 0; k < Pf::pf_n_stage_; ++k)
            std::fprintf(stderr, "  %s %.1f(%d)", kStageName[k], p.st_ms[k], p.st_n[k]);
        std::fprintf(stderr, "  span_sum %.1f of wall %.1f ms (%.1f%%)\n", sum, wall, 100.0 * sum / wall);
        const double hc = p.st_ms[ST_HC_A] + p.st_ms[ST_HC_F];
        const double nonexp = hc + p.st_ms[ST_PLE] + p.st_ms[ST_GDN] + p.st_ms[ST_QSA] +
                              p.st_ms[ST_SH] + p.st_ms[ST_COMB] + p.st_ms[ST_HEAD];
        std::fprintf(stderr,
                     "pf stage groups rows %lld: HC %.1f  GDN %.1f  QSA %.1f  shared_FFN %.1f  norm+head+PLE %.1f"
                     "  NON-EXPERT %.1f  routed_expert %.1f  stream_idle %.1f ms\n",
                     (long long) n, hc, p.st_ms[ST_GDN], p.st_ms[ST_QSA], p.st_ms[ST_SH],
                     p.st_ms[ST_PLE] + p.st_ms[ST_COMB] + p.st_ms[ST_HEAD], nonexp, p.st_ms[ST_WAVE],
                     wall - sum);
        std::fflush(stderr);
    }
    // §347 M3-1: per-wave segment packing, the census the coalesce packet needs.  Printed only for a real
    // multi-segment pass, so the single-slot pass keeps its shipped output byte for byte.
    if (segs.size() > 1) {
        std::fprintf(stderr, "pf coalesce segs %zu rows %lld:", segs.size(), (long long) n);
        for (PfSeg& sg : segs)
            std::fprintf(stderr, " stream %lld n %lld pos %lld", (long long) sg.stream_id,
                         (long long) sg.n, (long long) sg.pos0);
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
    }
    return true;
}

}  // namespace hydragen
