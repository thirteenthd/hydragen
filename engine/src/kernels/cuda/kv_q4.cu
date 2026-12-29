// src/kernels/cuda/kv_q4.cu - see include/strata/kernels/kv_q4.hpp. Q4_0 KV with Walsh-Hadamard rotation
// (from PR #21 by code-martin; KV-streaming integration and the deterministic group maximum added on merge).
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q8.hpp"   // KV_Q8_GROUP: the K8V4 posture's K plane is kv_q8.cu's INT8 group size
#include "strata/kernels/kv_stream.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>   // M14 self-test arms: the step array uploaded for the launched append wrapper

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_q4: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// Fast Walsh-Hadamard Transform for N = 256: one warp per row, 8 values per lane in registers.
// Orthonormal (scale 1/sqrt(256) = 1/16), so it is its own inverse.
__global__ void fwht256_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t n_rows, float scale) {
    constexpr int warp_size = 32;
    constexpr int N = 256;
    constexpr int el_w = N / warp_size;   // 8

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;

    const float* row_src = src + r * N;
    float* row_dst = dst + r * N;

    float reg[el_w];
    const int lane = threadIdx.x;

#pragma unroll
    for (int i = 0; i < el_w; ++i) reg[i] = row_src[i * warp_size + lane] * scale;

    // the low 5 index bits live across lanes
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val = reg[j];
            const float val2 = __shfl_xor_sync(0xffffffffu, val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }
    // the high 3 bits across each lane's registers
#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < el_w; ++i) row_dst[i * warp_size + lane] = reg[i];
}

// One 32-value group in one warp (lane = element), ggml's q4_0: d = (the value of largest |x|) / -8,
// q = clamp(trunc(x / d + 8.5), 0, 15). Returns the scale bits; `byte` is lane t's packed byte for t < 16
// (element t in the low nibble, t + 16 in the high one). Ties in |x| resolve to the larger value in EVERY lane,
// so all lanes agree on d (a plain `a > amax` could leave lanes with opposite signs and one block two scales).
__device__ __forceinline__ uint16_t q4_group(float x, int lane, uint8_t& byte) {
    float amax = fabsf(x), mval = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, amax, o);
        const float v = __shfl_xor_sync(0xffffffffu, mval, o);
        if (a > amax || (a == amax && v > mval)) { amax = a; mval = v; }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    int q = __float2int_rz(x * id + 8.5f);
    const uint8_t qc = (uint8_t) (q < 0 ? 0 : (q > 15 ? 15 : q));
    const uint8_t qhi = __shfl_down_sync(0xffffffffu, qc, 16);
    byte = (uint8_t) (qc | (qhi << 4));
    (void) lane;
    return f16_from_f32(d);
}

__device__ __forceinline__ void q4_store(uint8_t* pool, long long row, int b, int lane, uint16_t d, uint8_t byte) {
    block_q4_0* blk = reinterpret_cast<block_q4_0*>(pool + row * (long long) sizeof(block_q4_0) * 8) + b;
    if (lane == 0) blk->d = d;
    if (lane < 16) blk->qs[lane] = byte;
}

// One block = one 32-value group of one KV head of K (plane 0) or V (plane 1) for token step_idx; 32 threads.
__global__ void kv_append_q4_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                    int step_stride, int planes,
                                    const float* __restrict__ kcur, const float* __restrict__ vcur,
                                    int kv_heads, int head_dim, int page_size, KvHostPools host) {
    const int step_idx = (int) (blockIdx.z / (unsigned) planes);
    const bool is_v = (blockIdx.z % (unsigned) planes) == 1u;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    const int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const long long step_off = (long long) step_idx * kv_heads * head_dim;
    const float x = (is_v ? vcur : kcur)[step_off + h * head_dim + b * QK4_0 + t];
    uint8_t byte;
    const uint16_t d = q4_group(x, t, byte);
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) q4_store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + (pos % page_size), b, t, d, byte);
    if (host.k_q4 != nullptr)
        q4_store(is_v ? host.v_q4 : host.k_q4, ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size), b, t,
                 d, byte);
}

// The prompt path: grid (T, kv_heads, groups), K then V; also into the staging pool (identity layout) when given.
__global__ void kv_append_q4_batch_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                          const int32_t* __restrict__ table, int64_t pos0,
                                          const float* __restrict__ K, const float* __restrict__ V,
                                          int kv_heads, int head_dim, int page_size, int is_v_grid, KvHostPools host,
                                          KvHostPools stage) {
    const long long t = blockIdx.x;
    const long long pos = pos0 + t;
    const int h = blockIdx.y, b = blockIdx.z, th = threadIdx.x;
    const bool is_v = is_v_grid != 0;
    const float x = (is_v ? V : K)[t * (kv_heads * head_dim) + h * head_dim + b * QK4_0 + th];
    uint8_t byte;
    const uint16_t d = q4_group(x, th, byte);
    const long long page = (long long) table[pos / page_size];
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (page >= 0) q4_store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + (pos % page_size), b, th, d, byte);
    if (host.k_q4 != nullptr) q4_store(is_v ? host.v_q4 : host.k_q4, row_id, b, th, d, byte);
    if (stage.k_q4 != nullptr) q4_store(is_v ? stage.v_q4 : stage.k_q4, row_id, b, th, d, byte);
}

// Gather step[kStepWidth] cells into FP16 scratch (the non-fused attention paths)
__global__ void kv_gather_q4_kernel(const uint8_t* __restrict__ k_q4, const uint8_t* __restrict__ v_q4,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int blocks_per_head = head_dim / QK4_0;                        // 8
    const int bytes_per_head = blocks_per_head * sizeof(block_q4_0);    // 144
    const long long total_blocks = n_ids * kv_heads * blocks_per_head;

    const long long blk_idx = (long long) blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;

    const int t = threadIdx.x;
    const long long id = blk_idx / (kv_heads * blocks_per_head);
    const int rem = (int) (blk_idx % (kv_heads * blocks_per_head));
    const int h = rem / blocks_per_head;
    const int b = rem % blocks_per_head;

    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);

    const block_q4_0* k_blk = reinterpret_cast<const block_q4_0*>(k_q4 + row * bytes_per_head) + b;
    const block_q4_0* v_blk = reinterpret_cast<const block_q4_0*>(v_q4 + row * bytes_per_head) + b;
    const float kd = f32_from_f16(k_blk->d);
    const float vd = f32_from_f16(v_blk->d);
    const int j = t < 16 ? t : (t - 16);
    const uint8_t k_byte = k_blk->qs[j];
    const uint8_t v_byte = v_blk->qs[j];
    const int kq = (t < 16) ? ((k_byte & 0x0F) - 8) : ((k_byte >> 4) - 8);
    const int vq = (t < 16) ? ((v_byte & 0x0F) - 8) : ((v_byte >> 4) - 8);
    const long long dst_offset = ((id * kv_heads + h) * head_dim) + (b * QK4_0 + t);
    k_scratch[dst_offset] = f16_from_f32((float) kq * kd);
    v_scratch[dst_offset] = f16_from_f32((float) vq * vd);
}

void need_256(const QsaShapes& s, const char* what) {
    if (s.head_dim != 256) {
        std::fprintf(stderr, "%s: head_dim must be 256 (the Hadamard transform's size)\n", what);
        std::exit(1);
    }
}

// M14 (§590): a split page IS four planes; a missing one is a wiring error, not a posture to degrade - the same
// law as need_256 and qsa_decode_attn's "incomplete KV pools".
void need_planes(const char* what, const void* k_codes, const void* v_codes, const void* k_scale, const void* v_scale) {
    if (!k_codes || !v_codes || !k_scale || !v_scale) {
        std::fprintf(stderr, "%s: the split posture needs all four planes (the codes and the scales of K and V)\n",
                     what);
        std::exit(1);
    }
}

// The split-plane store of one 32-value group of one row: `byte` is lane t's packed byte exactly as `q4_store`
// packs it into block_q4_0::qs (element t in the low nibble, t + 16 in the high one), so the two layouts hold the
// same nibbles in the same order and the kernels unpack them with the same two masks.  `lane < 16` is the guard
// q4_store has: lanes 16..31 hold no byte of their own (their codes ride lane t - 16's byte).
__device__ __forceinline__ void q4_split_store(int8_t* codes, uint16_t* scales, long long row, int b, int head_dim,
                                               int lane, uint16_t d, uint8_t byte) {
    if (lane < QK4_0 / 2) codes[row * (head_dim / 2) + b * (QK4_0 / 2) + lane] = (int8_t) byte;
    if (lane == 0) scales[row * (head_dim / QK4_0) + b] = d;
}

// One block = one 32-value group of one KV head for token step_idx; 32 threads.  Same grid, same warp reduce and
// same quantizer as kv_append_q4_kernel; only the store differs.  `sides` is 3 (K and V: the symmetric posture),
// 2 (V only: K8V4's nibble half, its K plane is the int8 kernel's) or 1 (K only).
__global__ void kv_append_q4_split_kernel(int8_t* __restrict__ k_codes, int8_t* __restrict__ v_codes,
                                          uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
                                          const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                          int step_stride, int sides, const float* __restrict__ kcur,
                                          const float* __restrict__ vcur, int kv_heads, int head_dim, int page_size,
                                          KvSplitHostPools host) {
    const int n_sides = sides == 3 ? 2 : 1;
    const int step_idx = (int) (blockIdx.z / (unsigned) n_sides);
    const bool is_v = sides == 3 ? (blockIdx.z & 1u) : sides == 2;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    const int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const long long step_off = (long long) step_idx * kv_heads * head_dim;
    const float x = (is_v ? vcur : kcur)[step_off + h * head_dim + b * QK4_0 + t];
    uint8_t byte;
    const uint16_t d = q4_group(x, t, byte);
    const long long page = (long long) table[pos / page_size];
    if (page >= 0)
        q4_split_store(is_v ? v_codes : k_codes, is_v ? v_scale : k_scale,
                       (page * kv_heads + h) * page_size + (pos % page_size), b, head_dim, t, d, byte);
    if (host.k_codes != nullptr)
        q4_split_store(is_v ? host.v_codes : host.k_codes, is_v ? host.v_scale : host.k_scale,
                       ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size), b, head_dim, t, d, byte);
}

// The prompt path: grid (T, kv_heads, groups), K then V; also into the staging pool (identity layout) when given.
__global__ void kv_append_q4_split_batch_kernel(int8_t* __restrict__ k_codes, int8_t* __restrict__ v_codes,
                                                uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
                                                const int32_t* __restrict__ table, int64_t pos0,
                                                const float* __restrict__ K, const float* __restrict__ V,
                                                int kv_heads, int head_dim, int page_size, int is_v_grid,
                                                KvSplitHostPools host, KvSplitHostPools stage) {
    const long long t = blockIdx.x;
    const long long pos = pos0 + t;
    const int h = blockIdx.y, b = blockIdx.z, th = threadIdx.x;
    const bool is_v = is_v_grid != 0;
    const float x = (is_v ? V : K)[t * (kv_heads * head_dim) + h * head_dim + b * QK4_0 + th];
    uint8_t byte;
    const uint16_t d = q4_group(x, th, byte);
    const long long page = (long long) table[pos / page_size];
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (page >= 0)
        q4_split_store(is_v ? v_codes : k_codes, is_v ? v_scale : k_scale,
                       (page * kv_heads + h) * page_size + (pos % page_size), b, head_dim, th, d, byte);
    if (host.k_codes != nullptr)
        q4_split_store(is_v ? host.v_codes : host.k_codes, is_v ? host.v_scale : host.k_scale, row_id, b, head_dim,
                       th, d, byte);
    if (stage.k_codes != nullptr)
        q4_split_store(is_v ? stage.v_codes : stage.k_codes, is_v ? stage.v_scale : stage.k_scale, row_id, b,
                       head_dim, th, d, byte);
}

// The K8V4 posture's K plane: one block = one 64-value group of one KV head for token step_idx; 64 threads, one
// value each.  The arithmetic is kv_q8.cu's `kv_append_q8_kernel` line for line (the per-warp |x| maximum through
// shared memory in a fixed order, scale = fp16(amax / 127), codes quantized against the STORED scale, clamped to
// +-127), so a split page's K plane is byte-identical to an INT8 page's.
__global__ void kv_append_k8_split_kernel(int8_t* __restrict__ k_codes, uint16_t* __restrict__ k_scale,
                                          const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                          int step_stride, const float* __restrict__ kcur, int kv_heads, int head_dim,
                                          int page_size, KvSplitHostPools host) {
    const int step_idx = (int) blockIdx.z;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    const int h = blockIdx.x, g = blockIdx.y, t = threadIdx.x;
    const int groups = head_dim / KV_Q8_GROUP;
    const float x = kcur[(long long) step_idx * kv_heads * head_dim + h * head_dim + g * KV_Q8_GROUP + t];
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float warp_max[2];
    if ((t & 31) == 0) warp_max[t >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(warp_max[0], warp_max[1]);
    const uint16_t sbits = f16_from_f32(amax / 127.0f);
    const float sf = f32_from_f16(sbits);                          // quantize against the STORED scale
    int q = 0;
    if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        k_codes[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) k_scale[row * groups + g] = sbits;
    }
    if (host.k_codes != nullptr) {
        const long long row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        host.k_codes[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) host.k_scale[row * groups + g] = sbits;
    }
}

// The same K plane on the prompt path: grid (T, kv_heads, 64-value groups); also into the staging pool when given.
__global__ void kv_append_k8_split_batch_kernel(int8_t* __restrict__ k_codes, uint16_t* __restrict__ k_scale,
                                                const int32_t* __restrict__ table, int64_t pos0,
                                                const float* __restrict__ K, int kv_heads, int head_dim, int page_size,
                                                KvSplitHostPools host, KvSplitHostPools stage) {
    const long long t = blockIdx.x;
    const long long pos = pos0 + t;
    const int h = blockIdx.y, g = blockIdx.z, th = threadIdx.x;
    const int groups = head_dim / KV_Q8_GROUP;
    const float x = K[t * (kv_heads * head_dim) + h * head_dim + g * KV_Q8_GROUP + th];
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float warp_max[2];
    if ((th & 31) == 0) warp_max[th >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(warp_max[0], warp_max[1]);
    const uint16_t sbits = f16_from_f32(amax / 127.0f);
    const float sf = f32_from_f16(sbits);
    int q = 0;
    if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    const long long row = (pos / page_size) * kv_heads + h, local = pos % page_size;
    const long long host_row = (row * page_size) + local;   // the identity layout: block, head, position in block
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        const long long vr = (page * kv_heads + h) * page_size + local;
        k_codes[vr * head_dim + g * KV_Q8_GROUP + th] = (int8_t) q;
        if (th == 0) k_scale[vr * groups + g] = sbits;
    }
    if (host.k_codes != nullptr) {
        host.k_codes[host_row * head_dim + g * KV_Q8_GROUP + th] = (int8_t) q;
        if (th == 0) host.k_scale[host_row * groups + g] = sbits;
    }
    if (stage.k_codes != nullptr) {
        stage.k_codes[host_row * head_dim + g * KV_Q8_GROUP + th] = (int8_t) q;
        if (th == 0) stage.k_scale[host_row * groups + g] = sbits;
    }
}

}  // namespace

void fwht256_cuda(const float* src, float* dst, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    const int rows_per_block = 4;
    const int64_t num_blocks = (n_rows + rows_per_block - 1) / rows_per_block;
    fwht256_kernel<<<dim3((unsigned) num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        src, dst, n_rows, 1.0f / 16.0f);
    check("fwht256 launch");
}

void kv_append_q4_steps(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                        int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                        void* stream, const KvHostPools* host) {
    if (n_steps <= 0) return;
    need_256(s, "kv_append_q4");
    const int planes = (v_q4 == nullptr || (v_q4 == k_q4 && vcur == kcur)) ? 1 : 2;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0), (unsigned) (n_steps * planes));
    kv_append_q4_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
        k_q4, v_q4, page_table, step, step_stride, planes, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{});
    check("kv_append_q4 launch");
}

void kv_append_q4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    kv_append_q4_steps(k_q4, v_q4, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

void kv_append_q4(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T, const float* K,
                  const float* V, const QsaShapes& s, void* stream, const KvHostPools* host, const KvHostPools* stage) {
    if (T <= 0) return;
    need_256(s, "kv_append_q4");
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0));
    cudaStream_t cs = (cudaStream_t) stream;
    const KvHostPools h = host ? *host : KvHostPools{}, st = stage ? *stage : KvHostPools{};
    for (int is_v = 0; is_v < 2; ++is_v)
        kv_append_q4_batch_kernel<<<grid, 32, 0, cs>>>(k_q4, v_q4, page_table, pos0, K, V, (int) s.n_head_kv,
                                                       (int) s.head_dim, (int) s.page_size, is_v, h, st);
    check("kv_append_q4 batch launch");
}

void kv_gather_q4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                       const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                       uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    const int blocks_per_head = (int) (s.head_dim / QK4_0);
    const int64_t total_blocks = max_ids * s.n_head_kv * blocks_per_head;
    const int rows_per_block = 4;
    const unsigned num_blocks = (unsigned) ((total_blocks + rows_per_block - 1) / rows_per_block);
    kv_gather_q4_kernel<<<dim3(num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        k_q4, v_q4, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
        v_scratch);
    check("kv_gather_q4 launch");
}

// ---- M14 (§590): the split-plane postures ------------------------------------------------------------------

void kv_append_q4_split_steps(int8_t* k_codes, int8_t* v_codes, uint16_t* k_scale, uint16_t* v_scale,
                              const int32_t* page_table, const int32_t* step, int step_stride, int n_steps,
                              const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                              const KvSplitHostPools* host) {
    if (n_steps <= 0) return;
    need_256(s, "kv_append_q4_split");
    need_planes("kv_append_q4_split", k_codes, v_codes, k_scale, v_scale);
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0), (unsigned) (n_steps * 2));
    kv_append_q4_split_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
        k_codes, v_codes, k_scale, v_scale, page_table, step, step_stride, 3, kcur, vcur, (int) s.n_head_kv,
        (int) s.head_dim, (int) s.page_size, host ? *host : KvSplitHostPools{});
    check("kv_append_q4_split launch");
}

void kv_append_q4_split_step(int8_t* k_codes, int8_t* v_codes, uint16_t* k_scale, uint16_t* v_scale,
                             const int32_t* page_table, const int32_t* step, const float* kcur, const float* vcur,
                             const QsaShapes& s, void* stream, const KvSplitHostPools* host) {
    kv_append_q4_split_steps(k_codes, v_codes, k_scale, v_scale, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

void kv_append_q4_split(int8_t* k_codes, int8_t* v_codes, uint16_t* k_scale, uint16_t* v_scale,
                        const int32_t* page_table, int64_t pos0, int64_t T, const float* K, const float* V,
                        const QsaShapes& s, void* stream, const KvSplitHostPools* host,
                        const KvSplitHostPools* stage) {
    if (T <= 0) return;
    need_256(s, "kv_append_q4_split");
    need_planes("kv_append_q4_split", k_codes, v_codes, k_scale, v_scale);
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0));
    cudaStream_t cs = (cudaStream_t) stream;
    const KvSplitHostPools h = host ? *host : KvSplitHostPools{}, st = stage ? *stage : KvSplitHostPools{};
    for (int is_v = 0; is_v < 2; ++is_v)
        kv_append_q4_split_batch_kernel<<<grid, 32, 0, cs>>>(k_codes, v_codes, k_scale, v_scale, page_table, pos0, K,
                                                            V, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
                                                            is_v, h, st);
    check("kv_append_q4_split batch launch");
}

void kv_append_k8v4_split_steps(int8_t* k_codes, int8_t* v_codes, uint16_t* k_scale, uint16_t* v_scale,
                                const int32_t* page_table, const int32_t* step, int step_stride, int n_steps,
                                const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                                const KvSplitHostPools* host) {
    if (n_steps <= 0) return;
    need_256(s, "kv_append_k8v4_split");
    need_planes("kv_append_k8v4_split", k_codes, v_codes, k_scale, v_scale);
    cudaStream_t cs = (cudaStream_t) stream;
    const KvSplitHostPools h = host ? *host : KvSplitHostPools{};
    kv_append_k8_split_kernel<<<dim3((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP),
                                     (unsigned) n_steps),
                                KV_Q8_GROUP, 0, cs>>>(k_codes, k_scale, page_table, step, step_stride, kcur,
                                                      (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, h);
    check("kv_append_k8v4_split K launch");
    kv_append_q4_split_kernel<<<dim3((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0), (unsigned) n_steps),
                                32, 0, cs>>>(k_codes, v_codes, k_scale, v_scale, page_table, step, step_stride, 2,
                                             kcur, vcur, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, h);
    check("kv_append_k8v4_split V launch");
}

void kv_append_k8v4_split_step(int8_t* k_codes, int8_t* v_codes, uint16_t* k_scale, uint16_t* v_scale,
                               const int32_t* page_table, const int32_t* step, const float* kcur, const float* vcur,
                               const QsaShapes& s, void* stream, const KvSplitHostPools* host) {
    kv_append_k8v4_split_steps(k_codes, v_codes, k_scale, v_scale, page_table, step, 0, 1, kcur, vcur, s, stream,
                               host);
}

void kv_append_k8v4_split(int8_t* k_codes, int8_t* v_codes, uint16_t* k_scale, uint16_t* v_scale,
                          const int32_t* page_table, int64_t pos0, int64_t T, const float* K, const float* V,
                          const QsaShapes& s, void* stream, const KvSplitHostPools* host,
                          const KvSplitHostPools* stage) {
    if (T <= 0) return;
    need_256(s, "kv_append_k8v4_split");
    need_planes("kv_append_k8v4_split", k_codes, v_codes, k_scale, v_scale);
    cudaStream_t cs = (cudaStream_t) stream;
    const KvSplitHostPools h = host ? *host : KvSplitHostPools{}, st = stage ? *stage : KvSplitHostPools{};
    kv_append_k8_split_batch_kernel<<<dim3((unsigned) T, (unsigned) s.n_head_kv,
                                           (unsigned) (s.head_dim / KV_Q8_GROUP)),
                                      KV_Q8_GROUP, 0, cs>>>(k_codes, k_scale, page_table, pos0, K, (int) s.n_head_kv,
                                                            (int) s.head_dim, (int) s.page_size, h, st);
    check("kv_append_k8v4_split K batch launch");
    kv_append_q4_split_batch_kernel<<<dim3((unsigned) T, (unsigned) s.n_head_kv,
                                           (unsigned) (s.head_dim / QK4_0)),
                                      32, 0, cs>>>(k_codes, v_codes, k_scale, v_scale, page_table, pos0, K, V,
                                                   (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, 1, h, st);
    check("kv_append_k8v4_split V batch launch");
}

// ---- M14 self-test device arms -------------------------------------------------------------------------------
//
// The runner [m14 kv_split_planes] (hydragen_v2_core_test.cpp) calls.  It takes the FP16-exact reference block the
// TEST built, uploads it with the page table and the step array the test chose, launches ONE shipped append wrapper
// over it, and copies back the planes that wrapper wrote: the K8V4 split writer, the INT8 writer, the K4V4 split
// writer and the packed (non-split) Q4_0 writer, so the same block reaches every posture the page format offers.
// Nothing here quantizes, dequantizes or compares: what is graded is the launched kernel's own arithmetic, against
// the source the caller handed in, so the reference is the block - not a host mirror of the quantizer.  The
// `host`/`stage` pools stay null: the arm grades the VRAM plane a permuted page table routes to, which is the layout
// the posture ships.  Every device buffer gets 64 guard bytes and is painted with 0x5A before the launch, so a row
// the writer never touched decodes to a wrong value instead of to whatever the allocator returned.
//
// Output buffers are caller-owned and sized from the caller's own shape constants over
// rows = n_blocks * n_head_kv * page_size: head_dim/2 code bytes + head_dim/32 fp16 scales for a nibble plane,
// head_dim code bytes + head_dim/64 fp16 scales for an int8 plane, head_dim/QK4_0 * sizeof(block_q4_0) for a packed
// one.  Returns 0, or the cudaError_t of the first failure as an int; every allocation is freed on every path.

namespace {

enum SelfTestArm {
    kSelfTestK8V4 = 1,     // kv_append_k8v4_split_steps: the int8 K plane and the nibble V plane
    kSelfTestQ8 = 2,       // kv_append_q8_steps: the int8 K and V planes of an INT8 page
    kSelfTestQ4Split = 3,  // kv_append_q4_split_steps: the nibble K and V planes (K4V4, full Hadamard)
    kSelfTestQ4Packed = 4, // kv_append_q4_steps: the same Q4_0 codes in the interleaved block_q4_0 layout
};

/// The geometry the arms run on: the artifact's own KV heads and head_dim, the test's page size.  The step stride is
/// kStepCount, the layout qsa.hpp defines; an append kernel reads only kStepPos, and the other three entries are
/// uploaded as the zeros a step buffer holds before its first `qsa_step_write`.
QsaShapes selftest_shapes(int64_t page_size) {
    QsaShapes s = qsa_real_shapes();
    s.page_size = page_size;
    return s;
}

int selftest_run(int arm, const int32_t* page_table, int64_t n_blocks, int64_t page_size, int64_t n_steps,
                 const float* ksrc, const float* vsrc, int8_t* k_codes, int8_t* v_codes, uint16_t* k_scale,
                 uint16_t* v_scale, uint8_t* packed_k, uint8_t* packed_v) {
    if (!page_table || !ksrc || !vsrc || n_blocks <= 0 || page_size <= 0 || n_steps <= 0)
        return (int) cudaErrorInvalidValue;
    const QsaShapes s = selftest_shapes(page_size);
    if (s.head_dim != 256 || s.n_head_kv <= 0) return (int) cudaErrorInvalidValue;  // need_256's rule, without the exit
    const int kv_heads = (int) s.n_head_kv, head_dim = (int) s.head_dim;
    const int64_t rows = n_blocks * kv_heads * page_size;

    // The plane buffers this arm writes (K codes, V codes, K scales, V scales, packed K, packed V) and their sizes.
    void* const out_host[6] = {k_codes, v_codes, k_scale, v_scale, packed_k, packed_v};
    size_t out_bytes[6] = {};
    switch (arm) {
        case kSelfTestK8V4:
            out_bytes[0] = (size_t) (rows * head_dim);
            out_bytes[1] = (size_t) (rows * (head_dim / 2));
            out_bytes[2] = (size_t) (rows * (head_dim / KV_Q8_GROUP) * sizeof(uint16_t));
            out_bytes[3] = (size_t) (rows * (head_dim / QK4_0) * sizeof(uint16_t));
            break;
        case kSelfTestQ8:
            out_bytes[0] = (size_t) (rows * head_dim);
            out_bytes[1] = (size_t) (rows * head_dim);
            out_bytes[2] = (size_t) (rows * (head_dim / KV_Q8_GROUP) * sizeof(uint16_t));
            out_bytes[3] = (size_t) (rows * (head_dim / KV_Q8_GROUP) * sizeof(uint16_t));
            break;
        case kSelfTestQ4Split:
            out_bytes[0] = (size_t) (rows * (head_dim / 2));
            out_bytes[1] = (size_t) (rows * (head_dim / 2));
            out_bytes[2] = (size_t) (rows * (head_dim / QK4_0) * sizeof(uint16_t));
            out_bytes[3] = (size_t) (rows * (head_dim / QK4_0) * sizeof(uint16_t));
            break;
        case kSelfTestQ4Packed:
            out_bytes[4] = (size_t) (rows * (head_dim / QK4_0) * sizeof(block_q4_0));
            out_bytes[5] = (size_t) (rows * (head_dim / QK4_0) * sizeof(block_q4_0));
            break;
        default:
            return (int) cudaErrorInvalidValue;
    }
    for (int i = 0; i < 6; ++i)
        if (out_bytes[i] && out_host[i] == nullptr) return (int) cudaErrorInvalidValue;

    const int64_t n_src = n_steps * s.n_head_kv * head_dim;
    float* d_src[2] = {nullptr, nullptr};
    int32_t *d_table = nullptr, *d_step = nullptr;
    void* d_out[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    cudaError_t err = cudaSuccess;
    auto alloc = [&](void** pp, size_t bytes) {
        if (err != cudaSuccess) return;
        if (cudaMalloc(pp, bytes + 64) != cudaSuccess || *pp == nullptr) { err = cudaErrorMemoryAllocation; return; }
        cudaMemset(*pp, 0x5A, bytes + 64);
    };
    alloc((void**) &d_src[0], (size_t) (n_src * sizeof(float)));
    alloc((void**) &d_src[1], (size_t) (n_src * sizeof(float)));
    alloc((void**) &d_table, (size_t) (n_blocks * sizeof(int32_t)));
    alloc((void**) &d_step, (size_t) (n_steps * kStepCount * sizeof(int32_t)));
    for (int i = 0; i < 6 && err == cudaSuccess; ++i)
        if (out_bytes[i]) alloc(&d_out[i], out_bytes[i]);

    if (err == cudaSuccess) {
        err = cudaMemcpy(d_src[0], ksrc, (size_t) (n_src * sizeof(float)), cudaMemcpyHostToDevice);
        if (err == cudaSuccess) err = cudaMemcpy(d_src[1], vsrc, (size_t) (n_src * sizeof(float)), cudaMemcpyHostToDevice);
    }
    if (err == cudaSuccess) err = cudaMemcpy(d_table, page_table, (size_t) (n_blocks * sizeof(int32_t)), cudaMemcpyHostToDevice);
    std::vector<int32_t> h_step;
    if (err == cudaSuccess) {
        h_step.assign((size_t) n_steps * kStepCount, 0);
        for (int64_t i = 0; i < n_steps; ++i) h_step[(size_t) i * kStepCount + kStepPos] = (int32_t) i;  // step i writes cell i
        err = cudaMemcpy(d_step, h_step.data(), (size_t) (n_steps * kStepCount * sizeof(int32_t)), cudaMemcpyHostToDevice);
    }

    if (err == cudaSuccess) {
        switch (arm) {
            case kSelfTestK8V4:
                kv_append_k8v4_split_steps((int8_t*) d_out[0], (int8_t*) d_out[1], (uint16_t*) d_out[2],
                                           (uint16_t*) d_out[3], d_table, d_step, kStepCount, (int) n_steps, d_src[0],
                                           d_src[1], s, nullptr);
                break;
            case kSelfTestQ8:
                kv_append_q8_steps((int8_t*) d_out[0], (int8_t*) d_out[1], (uint16_t*) d_out[2],
                                   (uint16_t*) d_out[3], d_table, d_step, kStepCount, d_src[0], d_src[1],
                                   (int) (kv_heads * head_dim), (int) n_steps, s, nullptr, nullptr);
                break;
            case kSelfTestQ4Split:
                kv_append_q4_split_steps((int8_t*) d_out[0], (int8_t*) d_out[1], (uint16_t*) d_out[2],
                                         (uint16_t*) d_out[3], d_table, d_step, kStepCount, (int) n_steps, d_src[0],
                                         d_src[1], s, nullptr);
                break;
            case kSelfTestQ4Packed:
                kv_append_q4_steps((uint8_t*) d_out[4], (uint8_t*) d_out[5], d_table, d_step, kStepCount,
                                   (int) n_steps, d_src[0], d_src[1], s, nullptr);
                break;
        }
        err = cudaDeviceSynchronize();
    }
    for (int i = 0; i < 6 && err == cudaSuccess; ++i)
        if (out_bytes[i]) err = cudaMemcpy(out_host[i], d_out[i], out_bytes[i], cudaMemcpyDeviceToHost);
    for (int i = 0; i < 2; ++i) cudaFree(d_src[i]);
    cudaFree(d_table);
    cudaFree(d_step);
    for (int i = 0; i < 6; ++i) cudaFree(d_out[i]);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "kv_q4 self-test: %s\n", cudaGetErrorString(err));
        return (int) err;
    }
    return 0;
}

}  // namespace

/// The K8V4 arm: `k_codes`/`k_scale` are the int8 plane (head_dim codes + head_dim/64 fp16 scales per row),
/// `v_codes`/`v_scale` the nibble plane (head_dim/2 + head_dim/32).  See the block comment above.
int kv_split_selftest_k8v4(const int32_t* page_table, int64_t n_blocks, int64_t page_size, int64_t n_steps,
                           const float* ksrc, const float* vsrc, int8_t* k_codes, int8_t* v_codes,
                           uint16_t* k_scale, uint16_t* v_scale) {
    return selftest_run(kSelfTestK8V4, page_table, n_blocks, page_size, n_steps, ksrc, vsrc, k_codes, v_codes,
                        k_scale, v_scale, nullptr, nullptr);
}

/// The INT8 arm: both planes are int8 (head_dim codes + head_dim/64 fp16 scales per row), which is what
/// kv_append_q8_steps writes for an INT8 page.
int kv_split_selftest_q8(const int32_t* page_table, int64_t n_blocks, int64_t page_size, int64_t n_steps,
                         const float* ksrc, const float* vsrc, int8_t* k_codes, int8_t* v_codes,
                         uint16_t* k_scale, uint16_t* v_scale) {
    return selftest_run(kSelfTestQ8, page_table, n_blocks, page_size, n_steps, ksrc, vsrc, k_codes, v_codes,
                        k_scale, v_scale, nullptr, nullptr);
}

/// The K4V4 arm (the full-Hadamard posture): both planes are nibble planes (head_dim / 2 code bytes +
/// head_dim / 32 fp16 scales per row), K and V quantized by the same `q4_group` the packed posture uses.
int kv_split_selftest_q4(const int32_t* page_table, int64_t n_blocks, int64_t page_size, int64_t n_steps,
                         const float* ksrc, const float* vsrc, int8_t* k_codes, int8_t* v_codes,
                         uint16_t* k_scale, uint16_t* v_scale) {
    return selftest_run(kSelfTestQ4Split, page_table, n_blocks, page_size, n_steps, ksrc, vsrc, k_codes, v_codes,
                        k_scale, v_scale, nullptr, nullptr);
}

/// The same source through the NON-split writer: `packed_k`/`packed_v` hold `block_q4_0` blocks
/// (head_dim / QK4_0 of them per row), the interleaved layout the split planes are compared against.
int kv_split_selftest_q4_packed(const int32_t* page_table, int64_t n_blocks, int64_t page_size, int64_t n_steps,
                                const float* ksrc, const float* vsrc, uint8_t* packed_k, uint8_t* packed_v) {
    return selftest_run(kSelfTestQ4Packed, page_table, n_blocks, page_size, n_steps, ksrc, vsrc, nullptr, nullptr,
                        nullptr, nullptr, packed_k, packed_v);
}

/// The interleaved block's size, and the packed row stride, answered by the TU that WRITES the layout.  `q4_store`
/// strides a row by `sizeof(block_q4_0) * 8` - the 8 is the literal it hard-codes, and `need_256` accepts no head_dim
/// other than 256, where 8 IS head_dim / QK4_0 blocks.  A caller that transcribed 18 B / 144 B would read the wrong
/// offset if the block ever changed; a caller that asks reads what the kernel stores.
int kv_q4_block_bytes() {
    return (int) sizeof(block_q4_0);
}

int64_t kv_q4_packed_row_bytes(int64_t head_dim) {
    if (head_dim <= 0 || head_dim % QK4_0 != 0) return -1;
    return (head_dim / QK4_0) * (int64_t) sizeof(block_q4_0);
}

}  // namespace strata::kernels
