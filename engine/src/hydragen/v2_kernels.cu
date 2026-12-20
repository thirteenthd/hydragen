// engine/src/hydragen/v2_kernels.cu - see v2_kernels.hpp.  Pure addressing and packing; the model math stays
// in the shipped kernels.
#include "hydragen/v2_kernels.hpp"

#include <cstdio>   // §541 A-GI: the gather-fault instrument (failure path only)

// §541 M9-A ITEM 3 (A-P2.3): the fused GDN cast reuses strata's OWN bit converters rather than restating a
// rounding rule here, so the fp16 and bf16 halves it writes are the same 16 bits strata's to_f16_kernel and
// to_bf16_kernel write (f16_bits.hpp saturates an overflowing finite to inf and keeps inf/NaN; bf16_bits.hpp
// is round-to-nearest-even with the NaN quieting).  Headers only - no shipped kernel is touched.
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/bf16_bits.hpp"

namespace sk = strata::kernels;

namespace hydragen {
namespace v2k {

namespace {

// §353 M2-B BasinKV: `host_arena` (null on every shipped call) is the mapped-pinned Idx arena of the SPILLED
// pages.  A page-table entry <= -2 names host slot h = -(slot + 2); the spill copied the page's kCompIdx
// bytes verbatim, so the row law below is the VRAM row law with a different base.  Entries >= 0 and the -1
// mask mean exactly what they meant, and with a null host arena a <= -2 entry reads as zeros like an absent
// page - the safe direction, never a wild address.
__global__ void idx_gather_kernel(const uint16_t* __restrict__ arena, const int32_t* __restrict__ page_table,
                                  uint16_t* __restrict__ dense, int n_bid, int idx_dim, int rows_per_page,
                                  const uint16_t* __restrict__ host_arena,
                                  unsigned long long* __restrict__ host_hits) {
    const int b = blockIdx.x;
    if (b >= n_bid) return;
    const int32_t slot = page_table[b / rows_per_page];
    uint16_t* dst = dense + (int64_t) b * idx_dim;
    const uint16_t* src = nullptr;
    if (slot >= 0) src = arena + ((int64_t) slot * rows_per_page + (b % rows_per_page)) * idx_dim;
    else if (slot <= -2 && host_arena != nullptr) {
        src = host_arena + ((int64_t)(-(slot + 2)) * rows_per_page + (b % rows_per_page)) * idx_dim;
        // §375 discriminator (2): prove the indexer's host refill actually ran.  Null on every shipped call.
        if (host_hits != nullptr && threadIdx.x == 0) atomicAdd(host_hits, 1ULL);
    }
    if (src == nullptr) {                            // an absent page reads as zeros, like the KV path
        for (int i = threadIdx.x; i < idx_dim; i += blockDim.x) dst[i] = 0;
        return;
    }
    for (int i = threadIdx.x; i < idx_dim; i += blockDim.x) dst[i] = src[i];
}

__global__ void idx_scatter_kernel(const uint16_t* __restrict__ dense, uint16_t* __restrict__ arena,
                                   const int32_t* __restrict__ page_table, int b, int idx_dim, int rows_per_page) {
    const int32_t slot = page_table[b / rows_per_page];
    if (slot < 0) return;                            // no home for it: the dense window still holds the row
    const uint16_t* src = dense + (int64_t) b * idx_dim;
    uint16_t* dst = arena + ((int64_t) slot * rows_per_page + (b % rows_per_page)) * idx_dim;
    for (int i = threadIdx.x; i < idx_dim; i += blockDim.x) dst[i] = src[i];
}

// §335-P2A (a): the chunk's newly sealed indexer rows scattered back in ONE launch.  The per-block loop in
// the bulk pass cost 21,504 launches per 7,168-row chunk (1,792 sealed blocks x 12 QSA layers) for 38.7 ms of
// GPU work.  Rows are independent - each lands in its own (slot, row) home - so one block per row here writes
// exactly the bytes the loop wrote, one launch per QSA layer instead of one per block.
__global__ void idx_scatter_batch_kernel(const uint16_t* __restrict__ dense, uint16_t* __restrict__ arena,
                                         const int32_t* __restrict__ page_table, int b_first, int n_b,
                                         int idx_dim, int rows_per_page) {
    const int b = b_first + blockIdx.x;
    if (b >= b_first + n_b) return;
    const int32_t slot = page_table[b / rows_per_page];
    if (slot < 0) return;                            // no home for it: the dense window still holds the row
    const uint16_t* src = dense + (int64_t) b * idx_dim;
    uint16_t* dst = arena + ((int64_t) slot * rows_per_page + (b % rows_per_page)) * idx_dim;
    for (int i = threadIdx.x; i < idx_dim; i += blockDim.x) dst[i] = src[i];
}

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t u = (uint32_t) in[i] << 16;       // BF16 is the high half of an FP32
    out[i] = __int_as_float(u);                      // REINTERPRET the bits - (float)u would CONVERT the value
}

__device__ inline uint16_t pack_bf16(float f) {
    // round-to-nearest-even, the same pack the BF16 stores everywhere use
    uint32_t u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "f"(f));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = pack_bf16(in[i]);
}

// ---------------------------------------------------------------- §346 M4-4A: deterministic GPU Top-64
// The serve sampler's law (hydragen_v2_serve.cpp sample_row): the argmax scan keeps the FIRST max (strict >),
// and the top-k boundary admits only on STRICTLY greater, so a tie at any rank keeps the SMALLER id.  The
// final list is descending by value, ties by ascending id.  That is a TOTAL order on (val, id) pairs (ids are
// unique), so a block argmax under it is deterministic regardless of the reduction tree, and the two stages
// below reproduce the CPU's kept set and order exactly.
constexpr int kTopkThreads = 256;

struct Cand { float v; int id; };   // id < 0: empty slot (padding)

__device__ inline bool cand_better(const Cand& a, const Cand& b) {
    if (a.id < 0) return false;
    if (b.id < 0) return true;
    if (a.v != b.v) return a.v > b.v;      // NaN never reaches here: dropped at load
    return a.id < b.id;
}

__device__ inline Cand block_best(Cand c) {
    __shared__ Cand sh[kTopkThreads];
    sh[threadIdx.x] = c;
    __syncthreads();
    for (int stride = kTopkThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const Cand other = sh[threadIdx.x + stride];
            if (cand_better(other, sh[threadIdx.x])) sh[threadIdx.x] = other;
        }
        __syncthreads();
    }
    const Cand out = sh[0];
    __syncthreads();                       // the next round must not overwrite while others read
    return out;
}

// Stage 1: block (row, blk) reduces its chunk of the row to an exact local top-64, extraction order = the
// final order.  Each thread holds its strided elements in registers (MAXE >= ceil(chunk / kTopkThreads));
// 64 rounds of (local best, block argmax, kill the winner at its owner) walk the chunk once.
template <int MAXE>
__global__ void topk64_stage1_kernel(const float* __restrict__ logits, int64_t n_vocab, int chunk,
                                     float* __restrict__ scratch_val, int32_t* __restrict__ scratch_id) {
    const int row = blockIdx.x;
    const int blk = blockIdx.y;
    const int64_t row0 = (int64_t) row * n_vocab;
    const int64_t chunk0 = (int64_t) blk * chunk;          // row-relative chunk base
    float v[MAXE];
    unsigned char dead[MAXE];
    int n_e = 0;
    for (int e = 0; e < MAXE; ++e) {
        const int64_t off = chunk0 + (int64_t) e * kTopkThreads + threadIdx.x;
        if (off < n_vocab) {
            const float f = logits[row0 + off];
            v[e] = f;
            dead[e] = (f != f) ? 1 : 0;                    // NaN is dropped, never displaces a finite value
            n_e = e + 1;
        } else dead[e] = 1;
    }
    float* sv = scratch_val + ((int64_t) row * gridDim.y + blk) * v2k::kTopk;
    int32_t* si = scratch_id + ((int64_t) row * gridDim.y + blk) * v2k::kTopk;
    for (int round = 0; round < v2k::kTopk; ++round) {
        Cand best{0.0f, -1};
        for (int e = 0; e < n_e; ++e) {
            if (dead[e]) continue;
            const Cand c{v[e], (int) (chunk0 + (int64_t) e * kTopkThreads + threadIdx.x)};
            if (cand_better(c, best)) best = c;
        }
        best = block_best(best);
        if (best.id < 0) { sv[round] = -INFINITY; si[round] = -1; continue; }   // chunk exhausted
        sv[round] = best.v;
        si[round] = best.id;
        const int64_t win = (int64_t) best.id - chunk0 - threadIdx.x;           // only the owner kills
        if (win >= 0 && win % kTopkThreads == 0) {
            const int e = (int) (win / kTopkThreads);
            if (e < n_e) dead[e] = 1;
        }
    }
}

// Stage 2: one block per row merges the kTopkBlocksPerRow x 64 local winners into the final top-64 and writes
// it straight into mapped pinned host memory (8 KiB per 16 rows against 993 KB per row for the full row).
__global__ void topk64_stage2_kernel(const float* __restrict__ scratch_val, const int32_t* __restrict__ scratch_id,
                                     float* __restrict__ out_val, int32_t* __restrict__ out_id) {
    const int row = blockIdx.x;
    const int64_t base = (int64_t) row * v2k::kTopkBlocksPerRow * v2k::kTopk;
    constexpr int N_E = v2k::kTopkBlocksPerRow * v2k::kTopk / kTopkThreads;   // 8 candidates per thread
    float v[N_E];
    int id[N_E];
    unsigned char dead[N_E];
    for (int e = 0; e < N_E; ++e) {
        const int idx = e * kTopkThreads + threadIdx.x;
        v[e] = scratch_val[base + idx];
        id[e] = scratch_id[base + idx];
        dead[e] = (id[e] < 0) ? 1 : 0;
    }
    float* ov = out_val + (int64_t) row * v2k::kTopk;
    int32_t* oi = out_id + (int64_t) row * v2k::kTopk;
    for (int round = 0; round < v2k::kTopk; ++round) {
        Cand best{0.0f, -1};
        for (int e = 0; e < N_E; ++e) {
            if (dead[e]) continue;
            const Cand c{v[e], id[e]};
            if (cand_better(c, best)) best = c;
        }
        best = block_best(best);
        if (best.id < 0) { ov[round] = -INFINITY; oi[round] = -1; continue; }
        ov[round] = best.v;
        oi[round] = best.id;
        for (int e = 0; e < N_E; ++e) if (!dead[e] && id[e] == best.id) { dead[e] = 1; break; }
    }
}

}  // namespace

// §541 (M9-A ITEM 1, A-GI): the launch-hygiene pair every wrapper below uses.  The shipped wrappers judged
// their own launch with `cudaGetLastError() == cudaSuccess`, which cannot tell "this launch failed" from
// "some other call on this thread failed earlier and nobody consumed it" - CUDA records every non-success
// return in the calling thread's last-error slot and a successful call never clears it.  A tolerated probe
// upstream (an `cudaEventQuery` that accepts cudaErrorNotReady as the expected answer) therefore poisoned the
// next gather's verdict: the A-GI 400 `begin_window: gather_indexer failed` on a stream that was fine.
// The upstream fix is hg_query_take (composition.hpp), which makes every tolerated probe eat its own code.
// These two helpers are the second half: a wrapper must not convict a launch for a code it did not produce.
// That is NOT a blind clear - the inherited code, its string and the wrapper that inherited it are printed,
// and a sticky context error printed here still fails every later sync loudly.  A code that appears only
// AFTER the launch fails launch_ok exactly as before.
namespace {

inline cudaError_t take_inherited(const char* what, cudaStream_t s) {
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) {
        std::fprintf(stderr, "v2k %s: clearing an error this launch did not cause: pre=%d(%s) stream=%p "
                             "(a tolerated probe upstream never consumed its status - §541 A-GI)\n",
                     what, (int) pre, cudaGetErrorString(pre), (const void*) s);
        std::fflush(stderr);
        (void) cudaGetLastError();
    }
    return pre;
}

inline bool launch_ok(const char* what, cudaStream_t s) {
    const cudaError_t post = cudaGetLastError();
    if (post != cudaSuccess) {
        std::fprintf(stderr, "v2k %s: launch failed post=%d(%s) stream=%p\n",
                     what, (int) post, cudaGetErrorString(post), (const void*) s);
        std::fflush(stderr);
        return false;
    }
    return true;
}

}  // namespace

// §541 M9-A ITEM 3 (A-P2.3, HG_M9A_GDN_FUSE, default OFF at the call site): the GDN input tile, cast once.
// The shipped path calls sk::f32_to_f16_bulk then sk::f32_to_bf16_bulk on the same nb x n_embd f32 block, so the
// block is read twice (16 MiB per 2,048-row tile at n_embd 2,048) for two outputs that are each half its size.
// One kernel, one read, both images.  Bit-identical to the two shipped calls because both halves go through the
// same strata::kernels converters the shipped elementwise kernels call.
namespace {

__global__ void f32_to_f16_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ h,
                                       uint16_t* __restrict__ b, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float v = x[i]; h[i] = sk::f16_from_f32(v); b[i] = sk::bf16_from_f32(v); }
}

}  // namespace

bool f32_to_f16_bf16_bulk(const float* in, uint16_t* f16_out, uint16_t* bf16_out, size_t n, cudaStream_t s) {
    if (n == 0) return true;
    (void) take_inherited("f32_to_f16_bf16_bulk", s);
    f32_to_f16_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(in, f16_out, bf16_out, (int64_t) n);
    return launch_ok("f32_to_f16_bf16_bulk", s);
}

bool logits_topk64_rows(const float* logits, int ne, int64_t n_vocab, float* scratch_val, int32_t* scratch_id,
                        float* out_val, int32_t* out_id, cudaStream_t s) {
    if (ne <= 0) return true;
    if (!logits || !scratch_val || !scratch_id || !out_val || !out_id || n_vocab <= 0) return false;
    const int chunk = (int) ((n_vocab + v2k::kTopkBlocksPerRow - 1) / v2k::kTopkBlocksPerRow);
    const int per_thread = (chunk + kTopkThreads - 1) / kTopkThreads;
    (void) take_inherited("logits_topk64_rows", s);
    dim3 g1((unsigned) ne, v2k::kTopkBlocksPerRow);
    if (per_thread <= 32)
        topk64_stage1_kernel<32><<<g1, kTopkThreads, 0, s>>>(logits, n_vocab, chunk, scratch_val, scratch_id);
    else if (per_thread <= 64)
        topk64_stage1_kernel<64><<<g1, kTopkThreads, 0, s>>>(logits, n_vocab, chunk, scratch_val, scratch_id);
    else if (per_thread <= 128)
        topk64_stage1_kernel<128><<<g1, kTopkThreads, 0, s>>>(logits, n_vocab, chunk, scratch_val, scratch_id);
    else return false;   // a vocab wider than the register staging: the caller keeps the full-row path
    topk64_stage2_kernel<<<(unsigned) ne, kTopkThreads, 0, s>>>(scratch_val, scratch_id, out_val, out_id);
    return launch_ok("logits_topk64_rows", s);
}

bool idx_gather_f16(const uint16_t* arena, const int32_t* page_table, uint16_t* dense,
                    int n_bid, int idx_dim, int rows_per_page, cudaStream_t s,
                    const uint16_t* host_arena, unsigned long long* host_hits) {
    if (n_bid <= 0) return true;
    // §541 A-GI instrument (the Architect's diagnostic, msg_b76b69635eab): a ~75-block 1D launch cannot fail
    // launch-time on a live stream without poisoning the context UNLESS the calling thread's last-error slot
    // was already non-zero when we got here - a successful cudaMemcpyAsync does not clear it.  PEEK before the
    // launch (peek never consumes), TAKE after, and if the two agree the launch itself added nothing: the
    // error is upstream of this wrapper and the line below names it.
    const cudaError_t pre = take_inherited("idx_gather_f16", s);
    idx_gather_kernel<<<n_bid, 128, 0, s>>>(arena, page_table, dense, n_bid, idx_dim, rows_per_page,
                                            host_arena, host_hits);
    const cudaError_t post = cudaGetLastError();
    if (post != cudaSuccess) {
        std::fprintf(stderr, "v2k idx_gather_f16: pre=%d(%s) post=%d(%s) stale=%d "
                             "n_bid=%d idx_dim=%d rows_per_page=%d arena=%p page_table=%p dense=%p "
                             "host_arena=%p stream=%p\n",
                     (int) pre, cudaGetErrorString(pre), (int) post, cudaGetErrorString(post),
                     (int) (pre == post), n_bid, idx_dim, rows_per_page,
                     (const void*) arena, (const void*) page_table, (void*) dense,
                     (const void*) host_arena, (const void*) s);
        std::fflush(stderr);
        return false;
    }
    return true;
}

bool idx_scatter_f16(const uint16_t* dense, uint16_t* arena, const int32_t* page_table,
                     int b, int idx_dim, int rows_per_page, cudaStream_t s) {
    (void) take_inherited("idx_scatter_f16", s);
    idx_scatter_kernel<<<1, 128, 0, s>>>(dense, arena, page_table, b, idx_dim, rows_per_page);
    return launch_ok("idx_scatter_f16", s);
}

bool idx_scatter_batch_f16(const uint16_t* dense, uint16_t* arena, const int32_t* page_table,
                           int b_first, int n_b, int idx_dim, int rows_per_page, cudaStream_t s) {
    if (n_b <= 0) return true;
    (void) take_inherited("idx_scatter_batch_f16", s);
    idx_scatter_batch_kernel<<<(unsigned) n_b, 128, 0, s>>>(dense, arena, page_table, b_first, n_b,
                                                            idx_dim, rows_per_page);
    return launch_ok("idx_scatter_batch_f16", s);
}

bool cvt_bf16_to_f32(const uint16_t* in, float* out, size_t n, cudaStream_t s) {
    (void) take_inherited("cvt_bf16_to_f32", s);
    bf16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(in, out, n);
    return launch_ok("cvt_bf16_to_f32", s);
}

bool cvt_f32_to_bf16(const float* in, uint16_t* out, size_t n, cudaStream_t s) {
    (void) take_inherited("cvt_f32_to_bf16", s);
    f32_to_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(in, out, n);
    return launch_ok("cvt_f32_to_bf16", s);
}

}  // namespace v2k
}  // namespace hydragen
