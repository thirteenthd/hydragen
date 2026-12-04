// engine/src/hydragen/pf_ffn.cu - see pf_ffn.hpp.  The bulk prompt pass's FFN elementwise/addressing kernels.
// One of them is a port and says so; the other two are pure addressing, in the same law as v2_kernels.cu:
// the model math stays in the shipped kernels, these only move rows.
#include "hydragen/pf_ffn.hpp"

#include <cuda_fp16.h>

namespace hydragen {
namespace v2ffn {
namespace {

constexpr int PF_BLOCK = 256;

/// The reference's conversion funnel (engine/src/prefill/kernels.cu:69-73): clamp to the FP16 range and let a
/// NaN through, so an overflow becomes the largest finite half rather than an infinity.
__device__ __forceinline__ uint16_t pf_hf_sat(float f) {
    return __half_as_ushort(__float2half_rn(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f)));
}

// Port of swiglu_split_f16_kernel (engine/src/prefill/kernels.cu:2311-2320), row/element mapping unchanged.
__global__ void swiglu_split_f16_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16,
                                        int64_t rows, int n_ff, bool interleaved) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_ff) return;
    const int64_t r = i / n_ff, k = i % n_ff;
    const float* row = gu + r * 2 * n_ff;
    const float g = interleaved ? row[2 * k] : row[k], u = interleaved ? row[2 * k + 1] : row[n_ff + k];
    h16[i] = pf_hf_sat(g / (1.0f + __expf(-g)) * u);
}

// One thread per FP32 quad: read a row of the chunk through its entry's token, write four halves.
__global__ void gather_f16_rows_kernel(const float* __restrict__ src, const int32_t* __restrict__ tok,
                                       uint16_t* __restrict__ dst, int64_t rows, int per) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * per) return;
    const int64_t r = i / per, j = i % per;
    const float4 v = reinterpret_cast<const float4*>(src)[(int64_t) tok[r] * per + j];
    uint16_t* d = dst + (i << 2);
    d[0] = pf_hf_sat(v.x); d[1] = pf_hf_sat(v.y); d[2] = pf_hf_sat(v.z); d[3] = pf_hf_sat(v.w);
}

// One thread per FP32 quad: a sorted-entry row finds its token-major row in the pass's parts buffer.
__global__ void scatter_f32_rows_kernel(const float* __restrict__ src, const int32_t* __restrict__ dst_row,
                                        float* __restrict__ dst, int64_t rows, int per) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * per) return;
    const int64_t r = i / per, j = i % per;
    reinterpret_cast<float4*>(dst)[(int64_t) dst_row[r] * per + j] =
        reinterpret_cast<const float4*>(src)[r * per + j];
}

}  // namespace

void swiglu_split_f16(const float* gu, uint16_t* h16, int64_t rows, int n_ff, bool interleaved, cudaStream_t s) {
    if (rows <= 0 || n_ff <= 0) return;
    const int64_t n = rows * (int64_t) n_ff;
    swiglu_split_f16_kernel<<<(unsigned) ((n + PF_BLOCK - 1) / PF_BLOCK), PF_BLOCK, 0, s>>>(gu, h16, rows, n_ff,
                                                                                           interleaved);
}

void gather_f16_rows(const float* src, const int32_t* tok, uint16_t* dst, int64_t rows, int width, cudaStream_t s) {
    if (rows <= 0 || width <= 0 || width % 4 != 0) return;
    const int per = width / 4;
    const int64_t n = rows * (int64_t) per;
    gather_f16_rows_kernel<<<(unsigned) ((n + PF_BLOCK - 1) / PF_BLOCK), PF_BLOCK, 0, s>>>(src, tok, dst, rows, per);
}

void scatter_f32_rows(const float* src, const int32_t* dst_row, float* dst, int64_t rows, int width, cudaStream_t s) {
    if (rows <= 0 || width <= 0 || width % 4 != 0) return;
    const int per = width / 4;
    const int64_t n = rows * (int64_t) per;
    scatter_f32_rows_kernel<<<(unsigned) ((n + PF_BLOCK - 1) / PF_BLOCK), PF_BLOCK, 0, s>>>(src, dst_row, dst, rows,
                                                                                           per);
}

}  // namespace v2ffn
}  // namespace hydragen
