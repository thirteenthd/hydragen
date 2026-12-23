// engine/src/hydragen/lora_kernels.cu - v0.3.0 M12-B pure CUDA kernels for multi-LoRA dense projections
// and post-routing GPU MoE LoRA.  Zero cuBLAS, zero host sync, zero wait/spin nodes (100% CUDA-graph safe).
#include "hydragen/lora_adapter.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace hydragen {
namespace lora_k {
namespace {

__device__ __forceinline__ float load_w16(const void* ptr, int64_t idx, int is_bf16) {
    if (is_bf16) {
        const __nv_bfloat16* p = static_cast<const __nv_bfloat16*>(ptr);
        return __bfloat162float(p[idx]);
    }
    const __half* p = static_cast<const __half*>(ptr);
    return __half2float(p[idx]);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v) {
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) out = warp_reduce_sum(out);
    return out;
}

// Kernel 1 (F32 input): tmp[row * max_rank + r] = dot(x[row, :], A[aid][r, :])
__global__ void k_lora_a_f32(const float* __restrict__ x,
                             float* __restrict__ tmp,
                             const LoraMatrixDesc* __restrict__ descs,
                             const int32_t* __restrict__ row_lora,
                             int n_rows, int in_dim, int max_rank,
                             int stride_adapter_descs, int target_off) {
    const int row = (int) blockIdx.x;
    const int r = (int) blockIdx.y;
    if (row >= n_rows || r >= max_rank) return;
    const int32_t aid = row_lora[row];
    if (aid <= 0) return;
    const LoraMatrixDesc desc = descs[(int64_t) aid * stride_adapter_descs + target_off];
    if (r >= desc.rank || desc.A == nullptr) return;

    const float* xr = x + (int64_t) row * in_dim;
    const int64_t a_off = (int64_t) r * in_dim;
    float sum = 0.0f;
    for (int i = (int) threadIdx.x; i < in_dim; i += (int) blockDim.x) {
        sum += xr[i] * load_w16(desc.A, a_off + i, desc.is_bf16);
    }
    sum = block_reduce_sum_256(sum);
    if (threadIdx.x == 0) {
        tmp[(int64_t) row * max_rank + r] = sum;
    }
}

// Kernel 1 (FP16 input): tmp[row * max_rank + r] = dot(f16(x[row, :]), A[aid][r, :])
__global__ void k_lora_a_f16in(const uint16_t* __restrict__ x_f16,
                               float* __restrict__ tmp,
                               const LoraMatrixDesc* __restrict__ descs,
                               const int32_t* __restrict__ row_lora,
                               int n_rows, int in_dim, int max_rank,
                               int stride_adapter_descs, int target_off) {
    const int row = (int) blockIdx.x;
    const int r = (int) blockIdx.y;
    if (row >= n_rows || r >= max_rank) return;
    const int32_t aid = row_lora[row];
    if (aid <= 0) return;
    const LoraMatrixDesc desc = descs[(int64_t) aid * stride_adapter_descs + target_off];
    if (r >= desc.rank || desc.A == nullptr) return;

    const __half* xr = reinterpret_cast<const __half*>(x_f16) + (int64_t) row * in_dim;
    const int64_t a_off = (int64_t) r * in_dim;
    float sum = 0.0f;
    for (int i = (int) threadIdx.x; i < in_dim; i += (int) blockDim.x) {
        sum += __half2float(xr[i]) * load_w16(desc.A, a_off + i, desc.is_bf16);
    }
    sum = block_reduce_sum_256(sum);
    if (threadIdx.x == 0) {
        tmp[(int64_t) row * max_rank + r] = sum;
    }
}

// Kernel 2: y[row, o] += scale * sum_{r=0..rank-1} B[aid][o, r] * tmp[row, r]
__global__ void k_lora_b_add_f32(float* __restrict__ y,
                                 const float* __restrict__ tmp,
                                 const LoraMatrixDesc* __restrict__ descs,
                                 const int32_t* __restrict__ row_lora,
                                 int n_rows, int out_dim, int max_rank,
                                 int stride_adapter_descs, int target_off) {
    const int o = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int row = (int) blockIdx.y;
    if (row >= n_rows || o >= out_dim) return;
    const int32_t aid = row_lora[row];
    if (aid <= 0) return;
    const LoraMatrixDesc desc = descs[(int64_t) aid * stride_adapter_descs + target_off];
    const int rank = desc.rank;
    if (rank <= 0 || desc.B == nullptr) return;

    const float* tr = tmp + (int64_t) row * max_rank;
    const int64_t b_off = (int64_t) o * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        acc += load_w16(desc.B, b_off + r, desc.is_bf16) * tr[r];
    }
    y[(int64_t) row * out_dim + o] += desc.scale * acc;
}

// MoE Kernel 1: moe_tmp[(row * K + k) * max_rank + r] = dot(x[row, :], A_all[e, r, :])
__global__ void k_lora_moe_a_f32(const float* __restrict__ x,
                                 const int32_t* __restrict__ ids,
                                 float* __restrict__ moe_tmp,
                                 const LoraMoeDesc* __restrict__ descs,
                                 const int32_t* __restrict__ row_lora,
                                 int n_rows, int N, int K, int max_rank,
                                 int stride_adapter_moe, int phys) {
    const int idx = (int) blockIdx.x;
    const int r = (int) blockIdx.y;
    const int total = n_rows * K;
    if (idx >= total || r >= max_rank) return;
    const int row = idx / K;
    const int32_t aid = row_lora[row];
    if (aid <= 0) return;
    const LoraMoeDesc desc = descs[(int64_t) aid * stride_adapter_moe + phys];
    if (r >= desc.rank || desc.A_all == nullptr) return;

    const int32_t e = ids[idx];
    if (e < 0 || e >= desc.n_expert) {
        if (threadIdx.x == 0) moe_tmp[(int64_t) idx * max_rank + r] = 0.0f;
        return;
    }
    const float* xr = x + (int64_t) row * N;
    const int64_t a_off = ((int64_t) e * desc.rank + r) * N;
    float sum = 0.0f;
    for (int i = (int) threadIdx.x; i < N; i += (int) blockDim.x) {
        sum += xr[i] * load_w16(desc.A_all, a_off + i, desc.is_bf16);
    }
    sum = block_reduce_sum_256(sum);
    if (threadIdx.x == 0) {
        moe_tmp[(int64_t) idx * max_rank + r] = sum;
    }
}

// MoE Kernel 2: out[row, o] = (acc ? out[row, o] : 0) + sum_k w[row, k] * scale * dot(B_all[e, o, :], moe_tmp[row, k, :])
__global__ void k_lora_moe_b_f32(const int32_t* __restrict__ ids,
                                 const float* __restrict__ w,
                                 float* __restrict__ out_buf,
                                 const float* __restrict__ moe_tmp,
                                 const LoraMoeDesc* __restrict__ descs,
                                 const int32_t* __restrict__ row_lora,
                                 int n_rows, int N, int K, int max_rank,
                                 int stride_adapter_moe, int phys,
                                 int accumulate) {
    const int o = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int row = (int) blockIdx.y;
    if (row >= n_rows || o >= N) return;
    const int32_t aid = row_lora[row];
    if (aid <= 0) {
        if (!accumulate) out_buf[(int64_t) row * N + o] = 0.0f;
        return;
    }
    const LoraMoeDesc desc = descs[(int64_t) aid * stride_adapter_moe + phys];
    const int rank = desc.rank;
    if (rank <= 0 || desc.B_all == nullptr) {
        if (!accumulate) out_buf[(int64_t) row * N + o] = 0.0f;
        return;
    }

    float tot = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int idx = row * K + k;
        const int32_t e = ids[idx];
        if (e < 0 || e >= desc.n_expert) continue;
        const float wk = w[idx];
        const float* tr = moe_tmp + (int64_t) idx * max_rank;
        const int64_t b_off = ((int64_t) e * N + o) * rank;
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) {
            acc += load_w16(desc.B_all, b_off + r, desc.is_bf16) * tr[r];
        }
        tot += wk * acc;
    }
    const float val = desc.scale * tot;
    if (accumulate) out_buf[(int64_t) row * N + o] += val;
    else out_buf[(int64_t) row * N + o] = val;
}

__global__ void k_swiglu_pair_f32(const float* __restrict__ gate,
                                  const float* __restrict__ up,
                                  float* __restrict__ out,
                                  int64_t n_elems) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    const float g = gate[i];
    const float sig = 1.0f / (1.0f + expf(-g));
    out[i] = (g * sig) * up[i];
}

}  // namespace

bool dense_add_f32(const float* x, float* y, float* tmp,
                   const LoraMatrixDesc* descs, const int32_t* row_lora,
                   int n_rows, int in_dim, int out_dim, int max_rank,
                   int stride_adapter_descs, int target_off, void* stream) {
    if (n_rows <= 0 || max_rank <= 0 || in_dim <= 0 || out_dim <= 0) return true;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    constexpr int kChunk = 32768;
    for (int r0 = 0; r0 < n_rows; r0 += kChunk) {
        const int nr = (n_rows - r0 < kChunk) ? (n_rows - r0) : kChunk;
        const dim3 grid_a((unsigned) nr, (unsigned) max_rank, 1);
        k_lora_a_f32<<<grid_a, 256, 0, s>>>(
            x + (int64_t) r0 * in_dim, tmp + (int64_t) r0 * max_rank,
            descs, row_lora + r0, nr, in_dim, max_rank, stride_adapter_descs, target_off);
        const dim3 grid_b((unsigned) ((out_dim + 255) / 256), (unsigned) nr, 1);
        k_lora_b_add_f32<<<grid_b, 256, 0, s>>>(
            y + (int64_t) r0 * out_dim, tmp + (int64_t) r0 * max_rank,
            descs, row_lora + r0, nr, out_dim, max_rank, stride_adapter_descs, target_off);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool dense_add_f16in(const uint16_t* x_f16, float* y, float* tmp,
                     const LoraMatrixDesc* descs, const int32_t* row_lora,
                     int n_rows, int in_dim, int out_dim, int max_rank,
                     int stride_adapter_descs, int target_off, void* stream) {
    if (n_rows <= 0 || max_rank <= 0 || in_dim <= 0 || out_dim <= 0) return true;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    constexpr int kChunk = 32768;
    for (int r0 = 0; r0 < n_rows; r0 += kChunk) {
        const int nr = (n_rows - r0 < kChunk) ? (n_rows - r0) : kChunk;
        const dim3 grid_a((unsigned) nr, (unsigned) max_rank, 1);
        k_lora_a_f16in<<<grid_a, 256, 0, s>>>(
            x_f16 + (int64_t) r0 * in_dim, tmp + (int64_t) r0 * max_rank,
            descs, row_lora + r0, nr, in_dim, max_rank, stride_adapter_descs, target_off);
        const dim3 grid_b((unsigned) ((out_dim + 255) / 256), (unsigned) nr, 1);
        k_lora_b_add_f32<<<grid_b, 256, 0, s>>>(
            y + (int64_t) r0 * out_dim, tmp + (int64_t) r0 * max_rank,
            descs, row_lora + r0, nr, out_dim, max_rank, stride_adapter_descs, target_off);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool moe_post_route_f32(const float* x, const int32_t* ids, const float* w,
                        float* out_buf, float* moe_tmp,
                        const LoraMoeDesc* descs, const int32_t* row_lora,
                        int n_rows, int N, int K, int max_rank,
                        int stride_adapter_moe, int phys,
                        bool accumulate_into_out, void* stream) {
    if (n_rows <= 0 || max_rank <= 0 || N <= 0 || K <= 0) return true;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    constexpr int kChunk = 32768;
    for (int r0 = 0; r0 < n_rows; r0 += kChunk) {
        const int nr = (n_rows - r0 < kChunk) ? (n_rows - r0) : kChunk;
        const dim3 grid_a((unsigned) (nr * K), (unsigned) max_rank, 1);
        k_lora_moe_a_f32<<<grid_a, 256, 0, s>>>(
            x + (int64_t) r0 * N, ids + (int64_t) r0 * K,
            moe_tmp + (int64_t) r0 * K * max_rank,
            descs, row_lora + r0, nr, N, K, max_rank, stride_adapter_moe, phys);
        const dim3 grid_b((unsigned) ((N + 255) / 256), (unsigned) nr, 1);
        k_lora_moe_b_f32<<<grid_b, 256, 0, s>>>(
            ids + (int64_t) r0 * K, w + (int64_t) r0 * K,
            out_buf + (int64_t) r0 * N, moe_tmp + (int64_t) r0 * K * max_rank,
            descs, row_lora + r0, nr, N, K, max_rank, stride_adapter_moe, phys,
            accumulate_into_out ? 1 : 0);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool swiglu_pair_f32(const float* gate, const float* up, float* out,
                     int64_t rows, int n_ff, void* stream) {
    const int64_t n_elems = rows * (int64_t) n_ff;
    if (n_elems <= 0) return true;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const unsigned grid = (unsigned) ((n_elems + 255) / 256);
    k_swiglu_pair_f32<<<grid, 256, 0, s>>>(gate, up, out, n_elems);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace lora_k
}  // namespace hydragen
