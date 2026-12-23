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

__device__ __forceinline__ float4 load_w16_vec4(const void* ptr, int64_t idx4, int is_bf16) {
    const uint2 u = reinterpret_cast<const uint2*>(ptr)[idx4];
    float4 f;
    if (is_bf16) {
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        f.x = f0.x; f.y = f0.y; f.z = f1.x; f.w = f1.y;
    } else {
        const __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        f.x = f0.x; f.y = f0.y; f.z = f1.x; f.w = f1.y;
    }
    return f;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_128(float v) {
    __shared__ float smem[4];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = (threadIdx.x < 4) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) out = warp_reduce_sum(out);
    return out;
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
// Keeps max_rank parallel blocks per row (high SM occupancy at T=1) with float4+uint2 vectorized loads.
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
    float sum = 0.0f;
    if ((in_dim & 3) == 0 && ((uintptr_t) xr & 15u) == 0 && ((uintptr_t) desc.A & 7u) == 0) {
        const int in4 = in_dim >> 2;
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        const int64_t a4_off = (int64_t) r * in4;
        for (int i4 = (int) threadIdx.x; i4 < in4; i4 += 128) {
            const float4 xv = xr4[i4];
            const float4 wv = load_w16_vec4(desc.A, a4_off + i4, desc.is_bf16);
            sum = fmaf(xv.x, wv.x, sum);
            sum = fmaf(xv.y, wv.y, sum);
            sum = fmaf(xv.z, wv.z, sum);
            sum = fmaf(xv.w, wv.w, sum);
        }
    } else {
        const int64_t a_off = (int64_t) r * in_dim;
        for (int i = (int) threadIdx.x; i < in_dim; i += 128) {
            sum = fmaf(xr[i], load_w16(desc.A, a_off + i, desc.is_bf16), sum);
        }
    }
    sum = block_reduce_sum_128(sum);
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
    float sum = 0.0f;
    if ((in_dim & 3) == 0 && ((uintptr_t) xr & 7u) == 0 && ((uintptr_t) desc.A & 7u) == 0) {
        const int in4 = in_dim >> 2;
        const int64_t a4_off = (int64_t) r * in4;
        for (int i4 = (int) threadIdx.x; i4 < in4; i4 += 128) {
            const float4 xv = load_w16_vec4(xr, i4, 0);
            const float4 wv = load_w16_vec4(desc.A, a4_off + i4, desc.is_bf16);
            sum = fmaf(xv.x, wv.x, sum);
            sum = fmaf(xv.y, wv.y, sum);
            sum = fmaf(xv.z, wv.z, sum);
            sum = fmaf(xv.w, wv.w, sum);
        }
    } else {
        const int64_t a_off = (int64_t) r * in_dim;
        for (int i = (int) threadIdx.x; i < in_dim; i += 128) {
            sum = fmaf(__half2float(xr[i]), load_w16(desc.A, a_off + i, desc.is_bf16), sum);
        }
    }
    sum = block_reduce_sum_128(sum);
    if (threadIdx.x == 0) {
        tmp[(int64_t) row * max_rank + r] = sum;
    }
}

// Kernel 2 (vec4 coalesced fast path): B is stored transposed [rank, out_dim].
// Every warp reads B_T[r * out_dim + o4*4] with 100% coalesced 128-byte transactions.
__global__ void k_lora_b_add_vec4_f32(float* __restrict__ y,
                                      const float* __restrict__ tmp,
                                      const LoraMatrixDesc* __restrict__ descs,
                                      const int32_t* __restrict__ row_lora,
                                      int n_rows, int out_dim, int max_rank,
                                      int stride_adapter_descs, int target_off) {
    const int row = (int) blockIdx.y;
    if (row >= n_rows) return;
    const int32_t aid = row_lora[row];
    if (aid <= 0) return;
    const LoraMatrixDesc desc = descs[(int64_t) aid * stride_adapter_descs + target_off];
    const int rank = desc.rank;
    if (rank <= 0 || desc.B == nullptr) return;

    __shared__ float s_tmp[256];
    const float* tr = tmp + (int64_t) row * max_rank;
    const bool use_smem = (rank <= 256);
    if (use_smem) {
        for (int r = (int) threadIdx.x; r < rank; r += (int) blockDim.x) {
            s_tmp[r] = tr[r];
        }
        __syncthreads();
    }

    const int out4 = out_dim >> 2;
    const int o4 = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (o4 >= out4) return;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const int is_bf16 = desc.is_bf16;
    const void* B = desc.B;
    if (use_smem) {
        for (int r = 0; r < rank; ++r) {
            const float tv = s_tmp[r];
            const float4 wv = load_w16_vec4(B, (int64_t) r * out4 + o4, is_bf16);
            a0 = fmaf(wv.x, tv, a0);
            a1 = fmaf(wv.y, tv, a1);
            a2 = fmaf(wv.z, tv, a2);
            a3 = fmaf(wv.w, tv, a3);
        }
    } else {
        for (int r = 0; r < rank; ++r) {
            const float tv = tr[r];
            const float4 wv = load_w16_vec4(B, (int64_t) r * out4 + o4, is_bf16);
            a0 = fmaf(wv.x, tv, a0);
            a1 = fmaf(wv.y, tv, a1);
            a2 = fmaf(wv.z, tv, a2);
            a3 = fmaf(wv.w, tv, a3);
        }
    }
    const float sc = desc.scale;
    float4* y4 = reinterpret_cast<float4*>(y + (int64_t) row * out_dim);
    float4 cur = y4[o4];
    cur.x = fmaf(sc, a0, cur.x);
    cur.y = fmaf(sc, a1, cur.y);
    cur.z = fmaf(sc, a2, cur.z);
    cur.w = fmaf(sc, a3, cur.w);
    y4[o4] = cur;
}

// Kernel 2 (scalar coalesced fallback for non-multiple-of-4 or unaligned out_dim): B is stored transposed [rank, out_dim].
__global__ void k_lora_b_add_f32(float* __restrict__ y,
                                 const float* __restrict__ tmp,
                                 const LoraMatrixDesc* __restrict__ descs,
                                 const int32_t* __restrict__ row_lora,
                                 int n_rows, int out_dim, int max_rank,
                                 int stride_adapter_descs, int target_off) {
    const int row = (int) blockIdx.y;
    if (row >= n_rows) return;
    const int32_t aid = row_lora[row];
    if (aid <= 0) return;
    const LoraMatrixDesc desc = descs[(int64_t) aid * stride_adapter_descs + target_off];
    const int rank = desc.rank;
    if (rank <= 0 || desc.B == nullptr) return;

    __shared__ float s_tmp[256];
    const float* tr = tmp + (int64_t) row * max_rank;
    const bool use_smem = (rank <= 256);
    if (use_smem) {
        for (int r = (int) threadIdx.x; r < rank; r += (int) blockDim.x) {
            s_tmp[r] = tr[r];
        }
        __syncthreads();
    }

    const int o = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (o >= out_dim) return;

    float acc = 0.0f;
    if (use_smem) {
        for (int r = 0; r < rank; ++r) {
            acc = fmaf(load_w16(desc.B, (int64_t) r * out_dim + o, desc.is_bf16), s_tmp[r], acc);
        }
    } else {
        for (int r = 0; r < rank; ++r) {
            acc = fmaf(load_w16(desc.B, (int64_t) r * out_dim + o, desc.is_bf16), tr[r], acc);
        }
    }
    y[(int64_t) row * out_dim + o] = fmaf(desc.scale, acc, y[(int64_t) row * out_dim + o]);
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

// Matches shared_expert.cu:173-204 bit-for-bit so base rows inside mixed LoRA batches
// match sk::shared_expert_multi at 0.000e+00.
__global__ void k_sigmoid_scale_rows_vec4(float4* __restrict__ out4, const float* __restrict__ g, int n4) {
    const int t = (int) blockIdx.y;
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n4) {
        const float gt = __fdividef(1.0f, 1.0f + __expf(-__ldg(g + t)));
        float4 v = out4[(size_t) t * (size_t) n4 + (size_t) i];
        v.x *= gt;
        v.y *= gt;
        v.z *= gt;
        v.w *= gt;
        out4[(size_t) t * (size_t) n4 + (size_t) i] = v;
    }
}

__global__ void k_sigmoid_scale_rows_scalar(float* __restrict__ out, const float* __restrict__ g, int n) {
    const int t = (int) blockIdx.y;
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        const float gt = __fdividef(1.0f, 1.0f + __expf(-g[t]));
        out[(size_t) t * (size_t) n + (size_t) i] *= gt;
    }
}

}  // namespace

bool dense_add_f32(const float* x, float* y, float* tmp,
                   const LoraMatrixDesc* descs, const int32_t* row_lora,
                   int n_rows, int in_dim, int out_dim, int max_rank,
                   int stride_adapter_descs, int target_off, void* stream) {
    if (n_rows <= 0 || max_rank <= 0 || in_dim <= 0 || out_dim <= 0) return true;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    constexpr int kChunk = 32768;
    const bool b_vec4 = ((out_dim & 3) == 0 && ((uintptr_t) y & 15u) == 0);
    for (int r0 = 0; r0 < n_rows; r0 += kChunk) {
        const int nr = (n_rows - r0 < kChunk) ? (n_rows - r0) : kChunk;
        const dim3 grid_a((unsigned) nr, (unsigned) max_rank, 1);
        k_lora_a_f32<<<grid_a, 128, 0, s>>>(
            x + (int64_t) r0 * in_dim, tmp + (int64_t) r0 * max_rank,
            descs, row_lora + r0, nr, in_dim, max_rank, stride_adapter_descs, target_off);
        if (b_vec4) {
            const int out4 = out_dim >> 2;
            const dim3 grid_b((unsigned) ((out4 + 63) / 64), (unsigned) nr, 1);
            k_lora_b_add_vec4_f32<<<grid_b, 64, 0, s>>>(
                y + (int64_t) r0 * out_dim, tmp + (int64_t) r0 * max_rank,
                descs, row_lora + r0, nr, out_dim, max_rank, stride_adapter_descs, target_off);
        } else {
            const dim3 grid_b((unsigned) ((out_dim + 127) / 128), (unsigned) nr, 1);
            k_lora_b_add_f32<<<grid_b, 128, 0, s>>>(
                y + (int64_t) r0 * out_dim, tmp + (int64_t) r0 * max_rank,
                descs, row_lora + r0, nr, out_dim, max_rank, stride_adapter_descs, target_off);
        }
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
    const bool b_vec4 = ((out_dim & 3) == 0 && ((uintptr_t) y & 15u) == 0);
    for (int r0 = 0; r0 < n_rows; r0 += kChunk) {
        const int nr = (n_rows - r0 < kChunk) ? (n_rows - r0) : kChunk;
        const dim3 grid_a((unsigned) nr, (unsigned) max_rank, 1);
        k_lora_a_f16in<<<grid_a, 128, 0, s>>>(
            x_f16 + (int64_t) r0 * in_dim, tmp + (int64_t) r0 * max_rank,
            descs, row_lora + r0, nr, in_dim, max_rank, stride_adapter_descs, target_off);
        if (b_vec4) {
            const int out4 = out_dim >> 2;
            const dim3 grid_b((unsigned) ((out4 + 63) / 64), (unsigned) nr, 1);
            k_lora_b_add_vec4_f32<<<grid_b, 64, 0, s>>>(
                y + (int64_t) r0 * out_dim, tmp + (int64_t) r0 * max_rank,
                descs, row_lora + r0, nr, out_dim, max_rank, stride_adapter_descs, target_off);
        } else {
            const dim3 grid_b((unsigned) ((out_dim + 127) / 128), (unsigned) nr, 1);
            k_lora_b_add_f32<<<grid_b, 128, 0, s>>>(
                y + (int64_t) r0 * out_dim, tmp + (int64_t) r0 * max_rank,
                descs, row_lora + r0, nr, out_dim, max_rank, stride_adapter_descs, target_off);
        }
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

bool sigmoid_scale_rows_f32(float* y, const float* g, int n_rows, int n_embd, void* stream) {
    if (n_rows <= 0 || n_embd <= 0) return true;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    constexpr int kThreads = 256;
    if ((n_embd & 3) == 0 && ((uintptr_t) y & 15u) == 0) {
        const int n4 = n_embd >> 2;
        const dim3 grid((unsigned) ((n4 + kThreads - 1) / kThreads), (unsigned) n_rows, 1);
        k_sigmoid_scale_rows_vec4<<<grid, kThreads, 0, s>>>(reinterpret_cast<float4*>(y), g, n4);
    } else {
        const dim3 grid((unsigned) ((n_embd + kThreads - 1) / kThreads), (unsigned) n_rows, 1);
        k_sigmoid_scale_rows_scalar<<<grid, kThreads, 0, s>>>(y, g, n_embd);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace lora_k
}  // namespace hydragen
