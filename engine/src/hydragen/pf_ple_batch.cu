// engine/src/hydragen/pf_ple_batch.cu - the §335-P2A chunk-wide Layer-1 PLE block (the five kernels and
// the ple_postops_batch launcher, moved out of pf_ffn.cu).
//
// FLAG LAW: this TU MUST compile with the same floating-point flags as strata_kernels, which holds the
// reference chain it is bitwise-identical to (native_gr_norm.cu's weighted_rms_norm<1024>, and
// native_ple_postops.cu's gate/broadcast/conv_residual/history kernels).  strata_kernels is built with
// --use_fast_math (build.ninja FLAGS); hydragen_v2_core is not.  A verbatim transcription compiled
// WITHOUT it diverges at 1-2 ULP per norm/gate (div.rn vs div.approx, precise expf/sqrtf vs the
// approximate forms, FTZ) - enough to flip the PLE gate's argmax and cascade through the stream
// (§335-P2A parity: 94/256 T-lines, unit A/B ab_ple_335.cu: reference lib vs verbatim source copy in a
// non-fast-math TU = 16843/163840 elements differ; same copy in a fast-math TU = 0).  hydragen_v2.cmake
// sets --use_fast_math on this file alone; the rest of the target keeps its shipped codegen.
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace hydragen {
namespace v2ffn {
namespace {

constexpr int PF_BLOCK = 256;

__device__ __forceinline__ float pf_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---- §335-P2A (b/c): the Layer-1 PLE block at chunk width, five launches for the whole chunk ----------------
//
// The bulk pass ran the PLE block as one `ple_block_projected` + `ple_history_advance` per token: seven
// launches per token (three weighted_rms_norm<1024>, gate, broadcast, conv_residual, history_advance),
// 21,013 + 7,005 + 7,004 of them per 7,168-row chunk plus the broadcast/conv pair - a launch storm that
// costs ~1.7 s of host cudaLaunchKernel time inside the 2,887 ms compute chain (§335 Phase 1 packet).
//
// These kernels are element-for-element transcriptions of native_ple_postops.cu's per-token kernels in
// their batched shapes (the same shapes native_ple_postops_batch uses): the norms keep the
// weighted_rms_norm<1024> reduction and its RUN-TIME divisor, the gate keeps SUM_ROWS' 512-thread /
// eight-partial-lane shape and the materialized MUL (never a dot FMA), the conv keeps the __fmul_rn /
// __fadd_rn tap order and the silu shape (compiled with the reference's --use_fast_math, per the flag
// law above).  The sequential `ple_history_advance` semantics survive
// exactly: the conv taps for token t read normalized[t-9], normalized[t-6], normalized[t-3] - rows the
// same chunk already produced - and the pre-chunk history only for taps before the chunk; the history
// left behind is the last nine normalized rows, which is what T successive ple_history_advance calls
// leave (history_batch_kernel's own claim, transcribed here).
//
// The `gated` row is not materialized: the norm-conv kernel recomputes it as the broadcast's
// __fmul_rn(value, gate) and the conv kernel recomputes it per element - same bits, one less buffer.
// The normalized rows land in the projected-key buffer (dead after the gate), so the chunk needs no
// T x 10240 scratch at all; only the per-(token,stream) gate scalars, rows x hc floats.

constexpr int PLE_NORM_BLOCK = 1024;      // weighted_rms_norm<1024>'s block for 2560 columns
constexpr int PF_PLE_MAX_COLS = 4096;     // shared-row bound; the launcher refuses wider geometries
constexpr int PF_PLE_MAX_HIST = 9;        // NG_HIST = (PLE_CONV_KERNEL - 1) * NGRAM_SIZE

// weighted_rms_norm<1024> (native_gr_norm.cu) with the gamma row repeating every hc rows, applied to
// `rows x n_cols` rows; input may alias output (each column is owned by one thread, read before write).
__global__ void ple_norm_kernel(const float* __restrict__ input, const float* __restrict__ gamma,
                                float* __restrict__ output, int n_cols, int hc, float epsilon) {
    __shared__ float sums[32];
    const int tid = threadIdx.x;
    const size_t row = (size_t) blockIdx.x * n_cols;
    const float* in = input + row;
    float* out = output + row;
    const float* gam = gamma + (size_t) (blockIdx.x % hc) * n_cols;
    float partial = 0.0f;
    for (int col = tid; col < n_cols; col += PLE_NORM_BLOCK) { const float v = in[col]; partial += v * v; }
    partial = pf_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < PLE_NORM_BLOCK / 32) partial = sums[lane];
    partial = pf_warp_sum(partial);
    const float mean = partial / (float) n_cols;      // the run-time divisor, as weighted_rms_norm divides
    const float scale = rsqrtf(mean + epsilon);
    for (int col = tid; col < n_cols; col += PLE_NORM_BLOCK) out[col] = scale * in[col] * gam[col];
}

// norm_query(hidden) fused with gate_kernel: the normalized query row stays in shared (it is dead once
// the gate scalar is written), and the gate's dot keeps gate_kernel's exact 512-thread reduction with
// warps 16..31 of this 1024-thread block idle.  gate[blockIdx.x] is the batch's gate[t * hc + c] slot.
__global__ void ple_norm_gate_kernel(const float* __restrict__ hidden, const float* __restrict__ gamma,
                                     const float* __restrict__ key_norm, float* __restrict__ gate,
                                     int n_cols, int hc, float epsilon, float gscale) {
    __shared__ float qn[PF_PLE_MAX_COLS];
    __shared__ float sums[32];
    __shared__ float partials[32];
    const int tid = threadIdx.x;
    const size_t row = (size_t) blockIdx.x * n_cols;
    const float* in = hidden + row;
    const float* gam = gamma + (size_t) (blockIdx.x % hc) * n_cols;
    float partial = 0.0f;
    for (int col = tid; col < n_cols; col += PLE_NORM_BLOCK) { const float v = in[col]; partial += v * v; }
    partial = pf_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < PLE_NORM_BLOCK / 32) partial = sums[lane];
    partial = pf_warp_sum(partial);
    const float scale = rsqrtf(partial / (float) n_cols + epsilon);
    for (int col = tid; col < n_cols; col += PLE_NORM_BLOCK) qn[col] = scale * in[col] * gam[col];
    // The gate dot below reads qn[d] for d = tid + j*512, so threads 0..511 read cells written by warps
    // 16..31 above.  Without this barrier those reads race the writes (the §335-P2A argmax flip at token
    // 5: Architect root cause, verified).  Every cross-thread shared read in this file is now behind one.
    __syncthreads();
    if (tid < 512) {                                  // gate_kernel's SUM_ROWS shape, warps 0..15
        float sums8[8] = {};
        const float* krow = key_norm + row;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = tid + j * 512;
            const float p = d < n_cols ? __fmul_rn(krow[d], qn[d]) : 0.0f;
            sums8[j] += p;
        }
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += sums8[j];
        s = pf_warp_sum(s);
        if (lane == 0) partials[tid / 32] = s;
    }
    __syncthreads();
    if (tid < 512) {
        float s = lane < 16 ? partials[lane] : 0.0f;
        s = pf_warp_sum(s);
        if (tid == 0) {
            const float sv = __fmaf_rn(gscale, s, 0.0f);   // ggml SCALE's zero bias
            const float mag = sqrtf(fmaxf(fabsf(sv), 1e-6f));
            const float sgn = float((sv > 0.0f) - (sv < 0.0f));
            gate[blockIdx.x] = 1.0f / (1.0f + expf(-__fmul_rn(sgn, mag)));
        }
    }
}

// broadcast_kernel + the norm_conv weighted_rms_norm, fused: gated = value * gate recomputed into
// shared, normalized written over the (now dead) projected-key row.
__global__ void ple_norm_conv_kernel(const float* __restrict__ value, const float* __restrict__ gate,
                                     const float* __restrict__ gamma, float* __restrict__ normalized,
                                     int n_cols, int hc, float epsilon) {
    __shared__ float gated[PF_PLE_MAX_COLS];
    __shared__ float sums[32];
    const int tid = threadIdx.x;
    const size_t row = (size_t) blockIdx.x * n_cols;
    const float g = gate[blockIdx.x];
    const float* val = value + (size_t) (blockIdx.x / hc) * n_cols;
    for (int col = tid; col < n_cols; col += PLE_NORM_BLOCK) gated[col] = __fmul_rn(val[col], g);
    float partial = 0.0f;
    for (int col = tid; col < n_cols; col += PLE_NORM_BLOCK) { const float v = gated[col]; partial += v * v; }
    partial = pf_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < PLE_NORM_BLOCK / 32) partial = sums[lane];
    partial = pf_warp_sum(partial);
    const float scale = rsqrtf(partial / (float) n_cols + epsilon);
    const float* gam = gamma + (size_t) (blockIdx.x % hc) * n_cols;
    float* out = normalized + row;
    for (int col = tid; col < n_cols; col += PLE_NORM_BLOCK) out[col] = scale * gated[col] * gam[col];
}

// conv_residual_batch_kernel (native_ple_postops.cu) with the gated row recomputed inline.
__global__ void ple_conv_res_kernel(const float* __restrict__ hist, const float* __restrict__ normalized,
                                    const uint16_t* __restrict__ conv_w, float* __restrict__ hidden,
                                    const float* __restrict__ value, const float* __restrict__ gate,
                                    int n_tok, int n_cols, int hc, int kern, int history, int dil) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int d = hc * n_cols;
    if (i >= (size_t) n_tok * d) return;
    const int t = (int) (i / d), c = (int) (i % d);
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kern; ++k) {
        const int p = t - history + dil * k;          // the token this tap reads (k == kern-1: this one)
        const float x = p >= 0 ? normalized[(size_t) p * d + c] : hist[(size_t) c * history + (history + p)];
        const float wk = __half2float(__ushort_as_half(conv_w[c * kern + k]));
        const float term = __fmul_rn(x, wk);
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    const float gated = __fmul_rn(value[(size_t) t * n_cols + c % n_cols], gate[(size_t) t * hc + c / n_cols]);
    hidden[i] = __fadd_rn(hidden[i], __fadd_rn(gated, activation));
}

// history_batch_kernel: the history after the chunk - the last `history` normalized rows, older ones
// from the history when n_tok < history.  Exactly what n_tok successive ple_history_advance calls leave.
__global__ void ple_history_kernel(float* __restrict__ hist, const float* __restrict__ normalized,
                                   int n_tok, int d, int history) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d) return;
    float h[PF_PLE_MAX_HIST];
    for (int r = 0; r < history; ++r) {
        const int p = n_tok - history + r;
        h[r] = p >= 0 ? normalized[(size_t) p * d + c] : hist[(size_t) c * history + (n_tok + r)];
    }
    for (int r = 0; r < history; ++r) hist[(size_t) c * history + r] = h[r];
}

}  // namespace

// The whole Layer-1 PLE block for `n_tok` rows in five launches.  `key_proj` (n_tok x hc*n_cols) holds the
// projected keys and is normalized in place, then reused to hold the normalized gated rows; `hidden`
// (n_tok x hc*n_cols) becomes the result; `val_proj` (n_tok x n_cols); `gate_scratch` >= n_tok*hc floats;
// `hist` is the row-fastest [channel][history] PLE history, advanced past the chunk.  Bitwise the values
// of n_tok ple_block_projected + ple_history_advance calls in order.  Returns false (nothing launched)
// for geometries the shared-row bound refuses, so the caller can keep the per-token loop.
bool ple_postops_batch(float* key_proj, float* hidden, const float* val_proj, float* hist,
                       const float* norm_key, const float* norm_query, const float* norm_conv,
                       const uint16_t* conv_w, float* gate_scratch, int n_tok, int n_cols, int hc,
                       int kern, int history, int dil, float eps, cudaStream_t s) {
    if (n_tok <= 0 || n_cols <= 0 || hc <= 0 || n_cols > PF_PLE_MAX_COLS || history > PF_PLE_MAX_HIST ||
        kern > PF_PLE_MAX_HIST || !key_proj || !hidden || !val_proj || !hist || !gate_scratch)
        return false;
    const int d = hc * n_cols;
    const unsigned rows = (unsigned) ((int64_t) n_tok * hc);
    ple_norm_kernel<<<rows, PLE_NORM_BLOCK, 0, s>>>(key_proj, norm_key, key_proj, n_cols, hc, eps);
    ple_norm_gate_kernel<<<rows, PLE_NORM_BLOCK, 0, s>>>(hidden, norm_query, key_proj, gate_scratch,
                                                         n_cols, hc, eps, 1.0f / sqrtf((float) n_cols));
    ple_norm_conv_kernel<<<rows, PLE_NORM_BLOCK, 0, s>>>(val_proj, gate_scratch, norm_conv, key_proj,
                                                         n_cols, hc, eps);
    const unsigned blocks = (unsigned) (((int64_t) n_tok * d + PF_BLOCK - 1) / PF_BLOCK);
    ple_conv_res_kernel<<<blocks, PF_BLOCK, 0, s>>>(hist, key_proj, conv_w, hidden, val_proj, gate_scratch,
                                                    n_tok, n_cols, hc, kern, history, dil);
    ple_history_kernel<<<(unsigned) ((d + PF_BLOCK - 1) / PF_BLOCK), PF_BLOCK, 0, s>>>(hist, key_proj,
                                                                                       n_tok, d, history);
    return cudaGetLastError() == cudaSuccess;
}
}  // namespace v2ffn
}  // namespace hydragen
