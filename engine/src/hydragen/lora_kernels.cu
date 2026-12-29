// engine/src/hydragen/lora_kernels.cu - v0.3.0 M12-B pure CUDA kernels for multi-LoRA dense projections
// and post-routing GPU MoE LoRA.  Zero cuBLAS, zero host sync, zero wait/spin nodes (100% CUDA-graph safe).
#include "hydragen/lora_adapter.hpp"
#include "hydragen/hg_env.hpp"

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

constexpr int kMaxMultiTargets = 3;
constexpr int kMultiBOut4PerCta = 64;  // 64 threads * 1 float4 = 256 floats/CTA (matches k_lora_b_add_vec4_f32)
constexpr int kMultiChunk = 10922;     // 3 * 10922 = 32766 <= 32768

struct MultiTargetPack {
    float* y[kMaxMultiTargets];
    int out4[kMaxMultiTargets];
    int target_off[kMaxMultiTargets];
    int cta_base[kMaxMultiTargets + 1];
    int n_targets;
};

inline bool fused_ab_enabled() {
    return hg_env_bool("HG_LORA_FUSED", true);
}

inline bool can_use_multi_ab(const LoraDenseTarget* targets, int n_targets,
                             bool allow_fused, MultiTargetPack& pack) {
    if (!allow_fused || !fused_ab_enabled()) return false;
    if (targets == nullptr || n_targets < 2 || n_targets > kMaxMultiTargets) return false;
    pack.n_targets = n_targets;
    pack.cta_base[0] = 0;
    for (int m = 0; m < n_targets; ++m) {
        const LoraDenseTarget& t = targets[m];
        if (t.y == nullptr || t.out_dim < 4 || (t.out_dim & 3) != 0 || ((uintptr_t) t.y & 15u) != 0u) {
            return false;
        }
        const int o4 = t.out_dim >> 2;
        const int blocks = (o4 + kMultiBOut4PerCta - 1) / kMultiBOut4PerCta;
        pack.y[m] = t.y;
        pack.out4[m] = o4;
        pack.target_off[m] = t.target_off;
        pack.cta_base[m + 1] = pack.cta_base[m] + blocks;
    }
    return pack.cta_base[n_targets] > 0;
}

// 2-stage batched multi-target Phase A: computes tmp[(m * n_rows + row) * max_rank + r]
// once per target with bit-exact arithmetic matching k_lora_a_f32 / k_lora_a_f16in.
template <bool kF16In>
__global__ void k_lora_multi_a(const void* __restrict__ x,
                               float* __restrict__ tmp,
                               const LoraMatrixDesc* __restrict__ descs,
                               const int32_t* __restrict__ row_lora,
                               int n_rows, int in_dim, int max_rank,
                               int stride_adapter_descs,
                               MultiTargetPack pack) {
    const int row = (int) blockIdx.x;
    const int r = (int) blockIdx.y;
    const int m = (int) blockIdx.z;
    if (row >= n_rows || r >= max_rank || m >= pack.n_targets) return;
    const int32_t aid = row_lora[row];
    if (aid <= 0) return;
    const LoraMatrixDesc desc = descs[(int64_t) aid * stride_adapter_descs + pack.target_off[m]];
    if (r >= desc.rank || desc.A == nullptr) return;

    float sum = 0.0f;
    if (kF16In) {
        const __half* xr = reinterpret_cast<const __half*>(x) + (int64_t) row * in_dim;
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
    } else {
        const float* xr = static_cast<const float*>(x) + (int64_t) row * in_dim;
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
    }
    sum = block_reduce_sum_128(sum);
    if (threadIdx.x == 0) {
        tmp[((int64_t) m * n_rows + row) * max_rank + r] = sum;
    }
}

// 2-stage batched multi-target Phase B: vec4 coalesced B_T add across 2..3 targets
// with bit-exact arithmetic matching k_lora_b_add_vec4_f32.
__global__ void k_lora_multi_b_add_vec4_f32(const float* __restrict__ tmp,
                                            const LoraMatrixDesc* __restrict__ descs,
                                            const int32_t* __restrict__ row_lora,
                                            int n_rows, int max_rank,
                                            int stride_adapter_descs,
                                            MultiTargetPack pack) {
    const int bx = (int) blockIdx.x;
    const int row = (int) blockIdx.y;
    if (row >= n_rows) return;
    const int32_t aid = row_lora[row];
    if (aid <= 0) return;

    int m = 0;
    while (m < pack.n_targets && bx >= pack.cta_base[m + 1]) {
        ++m;
    }
    if (m >= pack.n_targets) return;
    const int tile = bx - pack.cta_base[m];

    const LoraMatrixDesc desc = descs[(int64_t) aid * stride_adapter_descs + pack.target_off[m]];
    const int rank = desc.rank;
    if (rank <= 0 || desc.B == nullptr) return;

    __shared__ float s_tmp[256];
    const float* tr = tmp + ((int64_t) m * n_rows + row) * max_rank;
    const bool use_smem = (rank <= 256);
    if (use_smem) {
        for (int r = (int) threadIdx.x; r < rank; r += 64) {
            s_tmp[r] = tr[r];
        }
        __syncthreads();
    }

    const int out4 = pack.out4[m];
    const int o4 = tile * kMultiBOut4PerCta + (int) threadIdx.x;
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
    float4* y4 = reinterpret_cast<float4*>(pack.y[m] + (int64_t) row * (out4 << 2));
    float4 cur = y4[o4];
    cur.x = fmaf(sc, a0, cur.x);
    cur.y = fmaf(sc, a1, cur.y);
    cur.z = fmaf(sc, a2, cur.z);
    cur.w = fmaf(sc, a3, cur.w);
    y4[o4] = cur;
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
    float sum = 0.0f;
    if ((N & 3) == 0 && ((uintptr_t) xr & 15u) == 0u && ((uintptr_t) desc.A_all & 7u) == 0u) {
        const int n4 = N >> 2;
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        const int64_t a4_off = ((int64_t) e * desc.rank + r) * n4;
        for (int i4 = (int) threadIdx.x; i4 < n4; i4 += 128) {
            const float4 xv = xr4[i4];
            const float4 wv = load_w16_vec4(desc.A_all, a4_off + i4, desc.is_bf16);
            sum = fmaf(xv.x, wv.x, sum);
            sum = fmaf(xv.y, wv.y, sum);
            sum = fmaf(xv.z, wv.z, sum);
            sum = fmaf(xv.w, wv.w, sum);
        }
    } else {
        const int64_t a_off = ((int64_t) e * desc.rank + r) * N;
        for (int i = (int) threadIdx.x; i < N; i += 128) {
            sum = fmaf(xr[i], load_w16(desc.A_all, a_off + i, desc.is_bf16), sum);
        }
    }
    sum = block_reduce_sum_128(sum);
    if (threadIdx.x == 0) {
        moe_tmp[(int64_t) idx * max_rank + r] = sum;
    }
}

// MoE Kernel 2 (vec4 coalesced fast path): B_all is stored transposed as B_T_all [n_expert, rank, N].
__global__ void k_lora_moe_b_vec4_f32(const int32_t* __restrict__ ids,
                                      const float* __restrict__ w,
                                      float* __restrict__ out_buf,
                                      const float* __restrict__ moe_tmp,
                                      const LoraMoeDesc* __restrict__ descs,
                                      const int32_t* __restrict__ row_lora,
                                      int n_rows, int N, int K, int max_rank,
                                      int stride_adapter_moe, int phys,
                                      int accumulate) {
    const int n4 = N >> 2;
    const int o4 = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int row = (int) blockIdx.y;
    if (row >= n_rows || o4 >= n4) return;
    float4* out4 = reinterpret_cast<float4*>(out_buf + (int64_t) row * N);
    const int32_t aid = row_lora[row];
    if (aid <= 0) {
        if (!accumulate) out4[o4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const LoraMoeDesc desc = descs[(int64_t) aid * stride_adapter_moe + phys];
    const int rank = desc.rank;
    if (rank <= 0 || desc.B_all == nullptr) {
        if (!accumulate) out4[o4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    const int is_bf16 = desc.is_bf16;
    const bool b_aligned = (((uintptr_t) desc.B_all & 7u) == 0u);
    for (int k = 0; k < K; ++k) {
        const int idx = row * K + k;
        const int32_t e = ids[idx];
        if (e < 0 || e >= desc.n_expert) continue;
        const float wk = w[idx];
        const float* tr = moe_tmp + (int64_t) idx * max_rank;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (b_aligned) {
            const int64_t e_base = (int64_t) e * rank;
            for (int r = 0; r < rank; ++r) {
                const float tv = tr[r];
                const float4 wv = load_w16_vec4(desc.B_all, (e_base + r) * n4 + o4, is_bf16);
                a0 = fmaf(wv.x, tv, a0);
                a1 = fmaf(wv.y, tv, a1);
                a2 = fmaf(wv.z, tv, a2);
                a3 = fmaf(wv.w, tv, a3);
            }
        } else {
            const int64_t e_base = (int64_t) e * rank;
            const int base_o = o4 << 2;
            for (int r = 0; r < rank; ++r) {
                const float tv = tr[r];
                const int64_t b_row = (e_base + r) * N + base_o;
                a0 = fmaf(load_w16(desc.B_all, b_row + 0, is_bf16), tv, a0);
                a1 = fmaf(load_w16(desc.B_all, b_row + 1, is_bf16), tv, a1);
                a2 = fmaf(load_w16(desc.B_all, b_row + 2, is_bf16), tv, a2);
                a3 = fmaf(load_w16(desc.B_all, b_row + 3, is_bf16), tv, a3);
            }
        }
        t0 = fmaf(wk, a0, t0);
        t1 = fmaf(wk, a1, t1);
        t2 = fmaf(wk, a2, t2);
        t3 = fmaf(wk, a3, t3);
    }
    const float sc = desc.scale;
    if (accumulate) {
        float4 cur = out4[o4];
        cur.x = fmaf(sc, t0, cur.x);
        cur.y = fmaf(sc, t1, cur.y);
        cur.z = fmaf(sc, t2, cur.z);
        cur.w = fmaf(sc, t3, cur.w);
        out4[o4] = cur;
    } else {
        out4[o4] = make_float4(sc * t0, sc * t1, sc * t2, sc * t3);
    }
}

// MoE Kernel 2 (scalar coalesced fallback for non-multiple-of-4 or unaligned N):
// B_all is stored transposed as B_T_all [n_expert, rank, N].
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
        const int64_t e_base = (int64_t) e * rank;
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) {
            acc = fmaf(load_w16(desc.B_all, (e_base + r) * N + o, desc.is_bf16), tr[r], acc);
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
                   int stride_adapter_descs, int target_off, void* stream,
                   bool allow_fused) {
    (void) allow_fused;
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
                     int stride_adapter_descs, int target_off, void* stream,
                     bool allow_fused) {
    (void) allow_fused;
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

bool dense_multi_add_f32(const float* x, float* tmp,
                         const LoraMatrixDesc* descs, const int32_t* row_lora,
                         int n_rows, int in_dim, int max_rank,
                         int stride_adapter_descs,
                         const LoraDenseTarget* targets, int n_targets,
                         void* stream, bool allow_fused) {
    if (n_rows <= 0 || n_targets <= 0 || max_rank <= 0 || in_dim <= 0) return true;
    if (targets == nullptr) return false;
    MultiTargetPack pack{};
    if (can_use_multi_ab(targets, n_targets, allow_fused, pack)) {
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        for (int r0 = 0; r0 < n_rows; r0 += kMultiChunk) {
            const int nr = (n_rows - r0 < kMultiChunk) ? (n_rows - r0) : kMultiChunk;
            MultiTargetPack cpack = pack;
            for (int m = 0; m < n_targets; ++m) {
                cpack.y[m] = pack.y[m] + (int64_t) r0 * (pack.out4[m] << 2);
            }
            const dim3 grid_a((unsigned) nr, (unsigned) max_rank, (unsigned) n_targets);
            k_lora_multi_a<false><<<grid_a, 128, 0, s>>>(
                x + (int64_t) r0 * in_dim, tmp, descs, row_lora + r0,
                nr, in_dim, max_rank, stride_adapter_descs, cpack);
            const dim3 grid_b((unsigned) cpack.cta_base[n_targets], (unsigned) nr, 1);
            k_lora_multi_b_add_vec4_f32<<<grid_b, 64, 0, s>>>(
                tmp, descs, row_lora + r0,
                nr, max_rank, stride_adapter_descs, cpack);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    for (int m = 0; m < n_targets; ++m) {
        if (!dense_add_f32(x, targets[m].y, tmp, descs, row_lora, n_rows, in_dim,
                           targets[m].out_dim, max_rank, stride_adapter_descs,
                           targets[m].target_off, stream, false)) {
            return false;
        }
    }
    return true;
}

bool dense_multi_add_f16in(const uint16_t* x_f16, float* tmp,
                           const LoraMatrixDesc* descs, const int32_t* row_lora,
                           int n_rows, int in_dim, int max_rank,
                           int stride_adapter_descs,
                           const LoraDenseTarget* targets, int n_targets,
                           void* stream, bool allow_fused) {
    if (n_rows <= 0 || n_targets <= 0 || max_rank <= 0 || in_dim <= 0) return true;
    if (targets == nullptr) return false;
    MultiTargetPack pack{};
    if (can_use_multi_ab(targets, n_targets, allow_fused, pack)) {
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        for (int r0 = 0; r0 < n_rows; r0 += kMultiChunk) {
            const int nr = (n_rows - r0 < kMultiChunk) ? (n_rows - r0) : kMultiChunk;
            MultiTargetPack cpack = pack;
            for (int m = 0; m < n_targets; ++m) {
                cpack.y[m] = pack.y[m] + (int64_t) r0 * (pack.out4[m] << 2);
            }
            const dim3 grid_a((unsigned) nr, (unsigned) max_rank, (unsigned) n_targets);
            k_lora_multi_a<true><<<grid_a, 128, 0, s>>>(
                x_f16 + (int64_t) r0 * in_dim, tmp, descs, row_lora + r0,
                nr, in_dim, max_rank, stride_adapter_descs, cpack);
            const dim3 grid_b((unsigned) cpack.cta_base[n_targets], (unsigned) nr, 1);
            k_lora_multi_b_add_vec4_f32<<<grid_b, 64, 0, s>>>(
                tmp, descs, row_lora + r0,
                nr, max_rank, stride_adapter_descs, cpack);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    for (int m = 0; m < n_targets; ++m) {
        if (!dense_add_f16in(x_f16, targets[m].y, tmp, descs, row_lora, n_rows, in_dim,
                             targets[m].out_dim, max_rank, stride_adapter_descs,
                             targets[m].target_off, stream, false)) {
            return false;
        }
    }
    return true;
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
    const bool b_vec4 = ((N & 3) == 0 && ((uintptr_t) out_buf & 15u) == 0u);
    for (int r0 = 0; r0 < n_rows; r0 += kChunk) {
        const int nr = (n_rows - r0 < kChunk) ? (n_rows - r0) : kChunk;
        const dim3 grid_a((unsigned) (nr * K), (unsigned) max_rank, 1);
        k_lora_moe_a_f32<<<grid_a, 128, 0, s>>>(
            x + (int64_t) r0 * N, ids + (int64_t) r0 * K,
            moe_tmp + (int64_t) r0 * K * max_rank,
            descs, row_lora + r0, nr, N, K, max_rank, stride_adapter_moe, phys);
        if (b_vec4) {
            const int n4 = N >> 2;
            const dim3 grid_b((unsigned) ((n4 + 63) / 64), (unsigned) nr, 1);
            k_lora_moe_b_vec4_f32<<<grid_b, 64, 0, s>>>(
                ids + (int64_t) r0 * K, w + (int64_t) r0 * K,
                out_buf + (int64_t) r0 * N, moe_tmp + (int64_t) r0 * K * max_rank,
                descs, row_lora + r0, nr, N, K, max_rank, stride_adapter_moe, phys,
                accumulate_into_out ? 1 : 0);
        } else {
            const dim3 grid_b((unsigned) ((N + 255) / 256), (unsigned) nr, 1);
            k_lora_moe_b_f32<<<grid_b, 256, 0, s>>>(
                ids + (int64_t) r0 * K, w + (int64_t) r0 * K,
                out_buf + (int64_t) r0 * N, moe_tmp + (int64_t) r0 * K * max_rank,
                descs, row_lora + r0, nr, N, K, max_rank, stride_adapter_moe, phys,
                accumulate_into_out ? 1 : 0);
        }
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
