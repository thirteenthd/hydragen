// src/kernels/cuda/qsa_decode_attn.cu - see include/strata/kernels/qsa_decode_attn.hpp.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#if defined(STRATA_HIP_GFX906)
#include "strata/kernels/gfx_arch.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int HD = 256;          // head_dim
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;   // query heads per KV head (12 for Flash-Next; 1..16, a multiple of 4)
static_assert(G % 4 == 0 && G <= 16, "qsa_decode_attn: query heads per KV head must be 4, 8, 12 or 16 (float4 probability rows, the 16-lane score reduce)");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv, "qsa_decode_attn is compiled for core/geometry.hpp");
constexpr int CHUNK = 64;        // cells per block
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// 8 consecutive values of one cell's key or value row for KV head `kvh`, dimensions [d0, d0+8).
// Per-format bodies; `load8` below is the KV_MODE dispatcher. value=false is the K side, true the V side.
__device__ __forceinline__ void load8_f16(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * HD + d0;
    const uint4 raw = *reinterpret_cast<const uint4*>(base);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}
__device__ __forceinline__ void load8_q8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const int8_t* codes = (value ? p.v_q : p.k_q) + row * HD + d0;
    const uint16_t sbits = (value ? p.v_scale : p.k_scale)[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint2 raw = *reinterpret_cast<const uint2*>(codes);
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
}
__device__ __forceinline__ void load8_q4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((value ? p.v_q4 : p.k_q4) + row * bytes_per_head) + b;
    const float d = __half2float(__ushort_as_half(blk->d));
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    const uint8_t* bytes = blk->qs + j;
    if (rem < 16) {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] & 0x0F) - 8) * d;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] >> 4) - 8) * d;
    }
}
// M14 (§590): the SPLIT-plane nibble load - the same 4-bit values as load8_q4, but read out of the pool's code
// plane (`codes`, head_dim/2 bytes per row) with its own scale plane (`scales`, one fp16 per 32 values) instead of
// out of the packed block_q4_0.  The nibble law is identical - element j in the low nibble of byte j, element
// j + 16 in the high one - so the unpacking below is load8_q4's arithmetic with the 18-byte block's `d` taken
// from the scale plane.  d0 is always a multiple of 8, so one 8-byte load covers it: the group is d0 / 32, the
// byte offset inside the group is (d0 % 32) % 16, and the half-group the values ride in is the low or high nibble.
__device__ __forceinline__ void load8_q4_split(const int8_t* codes, const uint16_t* scales, long long row, int d0,
                                               float* out) {
    const int b = d0 / QK4_0, rem = d0 % QK4_0;
    const uint2 raw = *reinterpret_cast<const uint2*>(codes + row * (HD / 2) + b * (QK4_0 / 2) + (rem % 16));
    const uint8_t* by = reinterpret_cast<const uint8_t*>(&raw);
    const float d = __half2float(__ushort_as_half(scales[row * (HD / QK4_0) + b]));
    if (rem < 16) {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int) (by[k] & 0x0F) - 8) * d;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int) (by[k] >> 4) - 8) * d;
    }
}
// One element `d` of a SPLIT nibble plane (the V loop's own dimension index).  The scalar form of the load above:
// one byte, one scale, the same -8 bias.  Works against the VRAM plane or the host arena's, whichever is passed.
__device__ __forceinline__ float v1_q4_split(const int8_t* codes, const uint16_t* scales, long long row, int d) {
    const int b = d / QK4_0, rem = d % QK4_0;
    const float sc = __half2float(__ushort_as_half(scales[row * (HD / QK4_0) + b]));
    const int j = rem < 16 ? rem : rem - 16;
    const uint8_t byte = (uint8_t) codes[row * (HD / 2) + b * (QK4_0 / 2) + j];
    const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
    return (float) nibble * sc;
}
template <int KV_MODE>
__device__ __forceinline__ void load8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    if constexpr (KV_MODE == 0) load8_f16(p, value, row, d0, out);
    else if constexpr (KV_MODE == 1) load8_q8(p, value, row, d0, out);
    else if constexpr (KV_MODE == 3) {
        // hybrid K8V4: both sides are defined - K unrotated INT8, V rotated Q4_0 - so a value=true call
        // reads the Q4_0 pool instead of dereferencing the null v_q (no call site does today; PR review)
        if (value) load8_q4(p, value, row, d0, out);
        else load8_q8(p, value, row, d0, out);
    } else if constexpr (KV_MODE == 4)   // split K4V4: both planes are nibbles (kv_q4.hpp's split writers)
        load8_q4_split(value ? p.v_q : p.k_q, value ? p.v_scale : p.k_scale, row, d0, out);
    else if constexpr (KV_MODE == 5) {   // split K8V4: K stays INT8 with a scale per 64, V is the nibble plane
        if (value) load8_q4_split(p.v_q, p.v_scale, row, d0, out);
        else load8_q8(p, value, row, d0, out);
    } else load8_q4(p, value, row, d0, out);
}

// §353 M2-B BasinKV: the same INT8 load against the mapped-pinned HOST arena.  `row` is the row the caller
// computed from the decoded host slot, so the arena's inside-page layout is the VRAM arena's byte for byte
// (the spill copies comp_stride bytes verbatim).  The arithmetic is load8_q8's, bit for bit: codes as exact
// int8, one fp16 scale per 64 values, applied in FP32.  Only the base pointers differ.
__device__ __forceinline__ void load8_q8_host(const QsaAttnPools& p, bool value, long long row, int d0,
                                              float* out) {
    const int8_t* codes = (value ? p.host_v_q : p.host_k_q) + row * HD + d0;
    const uint16_t sbits = (value ? p.host_v_scale : p.host_k_scale)[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint2 raw = *reinterpret_cast<const uint2*>(codes);
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
}
// M14 (§590): the split planes' host twin.  The host arena is the verbatim spill of one component's arena, so a
// spilled page's nibble plane and scale plane have exactly the layout the VRAM planes have, and `row` is the row
// the caller decoded from the host slot (see load8_q8_host).
__device__ __forceinline__ void load8_q4_split_host(const QsaAttnPools& p, bool value, long long row, int d0,
                                                    float* out) {
    load8_q4_split(value ? p.host_v_q : p.host_k_q, value ? p.host_v_scale : p.host_k_scale, row, d0, out);
}
// The §372 host dispatcher: a spilled cell reads the host arena, every other cell reads the VRAM pool.
// The shipped v1 pool format (KV_MODE 1) and the two split postures (4, 5) are the formats BasinKV spills; the
// other modes fall through to the unchanged load8 so a host instantiation of another mode still compiles.
template <int KV_MODE>
__device__ __forceinline__ void load8_host(const QsaAttnPools& p, bool host_row, bool value, long long row,
                                           int d0, float* out) {
    if constexpr (KV_MODE == 1) {
        if (host_row) load8_q8_host(p, value, row, d0, out);
        else load8_q8(p, value, row, d0, out);
    } else if constexpr (KV_MODE == 4) {
        if (host_row) load8_q4_split_host(p, value, row, d0, out);
        else load8_q4_split(value ? p.v_q : p.k_q, value ? p.v_scale : p.k_scale, row, d0, out);
    } else if constexpr (KV_MODE == 5) {
        if (value) {
            if (host_row) load8_q4_split_host(p, true, row, d0, out);
            else load8_q4_split(p.v_q, p.v_scale, row, d0, out);
        } else {
            if (host_row) load8_q8_host(p, false, row, d0, out);
            else load8_q8(p, false, row, d0, out);
        }
    } else load8<KV_MODE>(p, value, row, d0, out);
}

// One cell's G probabilities (G/4 broadcast float4 loads) into the G accumulators: every accumulator takes one fmaf,
// so the sums are the per-head loop's, bit for bit, for any G.
template <int GG> __device__ __forceinline__ void fold_cell(float (&acc)[GG], const float* w, float v) {
    const float4* w4 = reinterpret_cast<const float4*>(w);
    if constexpr (GG == 12) {   // Flash-Next: the expressions this replaced, so its device code is unchanged
        const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2];
        acc[0] = fmaf(w0.x, v, acc[0]);  acc[1] = fmaf(w0.y, v, acc[1]);
        acc[2] = fmaf(w0.z, v, acc[2]);  acc[3] = fmaf(w0.w, v, acc[3]);
        acc[4] = fmaf(w1.x, v, acc[4]);  acc[5] = fmaf(w1.y, v, acc[5]);
        acc[6] = fmaf(w1.z, v, acc[6]);  acc[7] = fmaf(w1.w, v, acc[7]);
        acc[8] = fmaf(w2.x, v, acc[8]);  acc[9] = fmaf(w2.y, v, acc[9]);
        acc[10] = fmaf(w2.z, v, acc[10]); acc[11] = fmaf(w2.w, v, acc[11]);
        return;
    }
#pragma unroll
    for (int i = 0; i < GG / 4; ++i) {
        const float4 x = w4[i];
        acc[4 * i + 0] = fmaf(x.x, v, acc[4 * i + 0]);
        acc[4 * i + 1] = fmaf(x.y, v, acc[4 * i + 1]);
        acc[4 * i + 2] = fmaf(x.z, v, acc[4 * i + 2]);
        acc[4 * i + 3] = fmaf(x.w, v, acc[4 * i + 3]);
    }
}

// the q8_v3 kernel's value loop: Flash-Next (12 heads per KV head) keeps the expressions this kernel always had (its device code is
// unchanged); any other G folds the cell with fold_cell.  A template, so the branch not taken is not instantiated (G is not 12 in a
// non-Flash-Next build, and the 12-element initialiser below would not compile).
template <int GG> __device__ __forceinline__ void fold_cell_v3(float (&acc)[GG], const float* w, float v) {
    if constexpr (GG == 12) {
        const float4 p0 = *reinterpret_cast<const float4*>(&w[0]);
        const float4 p1 = *reinterpret_cast<const float4*>(&w[4]);
        const float4 p2 = *reinterpret_cast<const float4*>(&w[8]);
        const float pr[GG] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w, p2.x, p2.y, p2.z, p2.w};
#pragma unroll
        for (int h = 0; h < GG; ++h) acc[h] = fmaf(pr[h], v, acc[h]);
    } else {
        fold_cell<GG>(acc, w, v);
    }
}


// Exact-intent score reduce-scatter: the same butterfly pairs as twelve warp_sum calls,
// with 16 shuffle exchanges instead of 60. Used only by the opt-in gfx906 INT8
// query-swizzled specialization; softmax, value accumulation and merge are unchanged.
__device__ __forceinline__ float reduce12_gfx906(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}
__device__ __forceinline__ int reduce12_head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// The chunk kernel's body; `p` is the query's KV pools (the call's one set, or blockIdx.z's slot's set).
// (the body is a device function so the batch window's rows kernel below can run it over each query's own pools without
// the default kernel's signature, or the function-pointer types the pre-sm_75 / HIP selections build, changing)
// §353 M2-B: `HOST` is the BasinKV instantiation - a cell whose page-table entry is <= -2 reads the
// mapped-pinned host arena instead of the VRAM pool.  Every other instantiation (all the shipped ones)
// compiles the HOST arms away: `HOST` is a template parameter, not a runtime test, so the shipped kernels
// carry no extra instruction and no extra shared byte.
// §380 (c): the host-row tag bit, the same law qsa_prompt_attn.cu:126 uses.  A row index never approaches
// 2^40 (a 65,536-page arena tops out near 5e5), so bit 40 marks "this cell's KV lives in the mapped-pinned host
// arena" without disturbing the index.  It is set once, when the row is built, and read by bit-test in the K and
// V loops; in the HOST=false instantiation it is never set and every test folds away at compile time, so the
// shipped kernels keep the instructions they had.
constexpr long long kHostRowBit = 1ll << 40;

template <int KV_MODE, bool LANE_CELL, bool QUERY_SWIZZLE, bool REDUCE12, bool HOST = false>
__device__ __forceinline__ void attn_chunk_body(const float* __restrict__ q, QsaAttnPools p,
                                                const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
                                                int n_kv_heads, int page_size, float scale,
                                                float* __restrict__ part_acc, float* __restrict__ part_m,
                                                float* __restrict__ part_l, int n_chunks, int cap,
                                                long long scratch_stride) {
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads
    __shared__ float sp[G][CHUNK];                // scores, then probabilities
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // Opt-in gfx906 batched attention: a bijective XOR of query dimensions in LDS only. It swaps the two
    // float4 halves of lanes whose bit 2 is set, retaining 16-byte alignment and the 12 KB tile.
    // The scoring reads undo this permutation; FP operands and operation order are unchanged.
    static_assert(!QUERY_SWIZZLE || !LANE_CELL, "query swizzle is for warp scoring only");
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        const int sd = QUERY_SWIZZLE ? (d ^ ((d >> 3) & 4)) : d;
        sq[i / HD][sd] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            else if constexpr (HOST) {
                // §353 M2-B BasinKV: page <= -2 is a SPILLED page.  h = -(page + 2) is the granule-level index
                // into this layer's mapped-pinned host arena (CompositionHook::update_pages_basin encodes
                // -((h_page * gpp + g) + 2)), and the spill copied the page's comp_stride bytes verbatim, so
                // the row law below is the VRAM row law with a different base - the same bytes, the same order.
                if (page <= -2) {
                    const long long h = -(page + 2);
                    // §374 (A): proof of life.  Without this counter a spilled page that the graph never wired
                    // to the host arena falls through as r = -1 and is masked to weight 0 - a wrong answer with
                    // no crash and no census line.  serve passes host_reads = nullptr, so this branch is a null
                    // check and nothing else there.
                    if (p.host_reads != nullptr) atomicAdd(p.host_reads, 1ULL);
                    // §380 (c): tag the row HERE, once.  The three loops below used to re-derive host-residency
                    // by re-reading p.page_table[ids[c0 + c] / page_size] from GLOBAL memory for every cell in
                    // both the K loop and the V loop - 256 threads x 64 cells x 2 loops = 32,768 redundant
                    // global loads per block per QSA layer, and they kept ids/page_table/page_size/c0 live.  That
                    // is the tax measured on the C4 arm, where not one page was spilled: T=1 gpu 18.63 -> 18.93
                    // ms and T=2 Lane B 38.39 -> 40.79 ms.
                    r = ((h * n_kv_heads + kvh) * page_size + (cell % page_size)) | kHostRowBit;
                }
            }
        }
        srow[t] = r;
    }
    __syncthreads();
    if constexpr (LANE_CELL) {
        // S25 (STRATA_ATTN_LANECELL=1): thread t scores cell t % 64 for heads 3 (t / 64) .. +2 by itself - the same
        // 8-dimension partial per former lane (the identical expression), then the former warp_sum's butterfly as
        // lane 0 ran it (a[l] += a[l + o] for o = 16 .. 1), so every score is bit-identical without 12 shuffle
        // reductions per cell
        constexpr int HPT = G * CHUNK / THREADS;   // heads per thread (3)
        const int c = t % CHUNK, h0 = (t / CHUNK) * HPT;
        if (c >= n_here || srow[c] < 0) {
#pragma unroll
            for (int j = 0; j < HPT; ++j) sp[h0 + j][c] = -FLT_MAX;
        } else {
            const long long raw = srow[c];
            const bool ch = HOST && ((raw & kHostRowBit) != 0);
            const long long rv = HOST ? (raw & ~kHostRowBit) : raw;
            float a[HPT][32];
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                float k8[8];
                load8_host<KV_MODE>(p, ch, false, rv, l * 8, k8);
#pragma unroll
                for (int j = 0; j < HPT; ++j) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8 + 4]);
                    float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    a[j][l] = s;
                }
            }
#pragma unroll
            for (int j = 0; j < HPT; ++j) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                    for (int l = 0; l < o; ++l) a[j][l] = a[j][l] + a[j][l + o];
                sp[h0 + j][c] = a[j][0] * scale;
            }
        }
    } else
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        const long long raw = srow[c];
        const bool ch = HOST && ((raw & kHostRowBit) != 0);
        const long long rv = HOST ? (raw & ~kHostRowBit) : raw;
        if constexpr (REDUCE12) {
        float k8[8];
        load8_host<KV_MODE>(p, ch, false, rv, lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = QUERY_SWIZZLE ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            part[h] = s;
        }
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) sp[head][c] = score * scale;
        } else {
        float k8[8];
        load8_host<KV_MODE>(p, ch, false, rv, lane * 8, k8);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = QUERY_SWIZZLE ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            s = warp_sum(s);
            if (lane == 0) sp[h][c] = s * scale;
        }
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        const long long raw = srow[c];
        const bool ch = HOST && ((raw & kHostRowBit) != 0);
        const long long rv = HOST ? (raw & ~kHostRowBit) : raw;
        float v;
        if constexpr (KV_MODE == 0) {
            v = __half2float(__ushort_as_half(p.v_pool[rv * HD + t]));
        } else if constexpr (KV_MODE == 1) {
            if (ch) {   // §353 M2-B BasinKV: the same dequant against the mapped-pinned host arena
                const float sc = __half2float(
                    __ushort_as_half(p.host_v_scale[rv * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
                v = (float) p.host_v_q[rv * HD + t] * sc;
            } else {
                const float sc = __half2float(__ushort_as_half(p.v_scale[rv * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
                v = (float) p.v_q[rv * HD + t] * sc;
            }
        } else if constexpr (KV_MODE == 2 || KV_MODE == 3) {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
            constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
            const int b = t / QK4_0;
            const int rem = t % QK4_0;
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + rv * bytes_per_head) + b;
            const float d = __half2float(__ushort_as_half(blk->d));
            const int j = rem < 16 ? rem : (rem - 16);
            const uint8_t byte = blk->qs[j];
            const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            v = (float) nibble * d;
        } else {   // modes 4 and 5 (§590): V is the split nibble plane, one fp16 scale per 32 values
            v = ch ? v1_q4_split(p.host_v_q, p.host_v_scale, rv, t) : v1_q4_split(p.v_q, p.v_scale, rv, t);
        }
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

// §353 M2-B: `HOST` is the BasinKV instantiation (a cell whose page-table entry is <= -2 reads the
// mapped-pinned host arena).  It defaults false, so every existing instantiation - and every shipped launch
// site below - names exactly the kernel it named before.
template <int KV_MODE, bool LANE_CELL = false, bool QUERY_SWIZZLE = false, bool REDUCE12 = false,
          bool HOST = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                             const int32_t* __restrict__ ids,
                                                             const int32_t* __restrict__ step, int n_kv_heads,
                                                             int page_size, float scale, float* __restrict__ part_acc,
                                                             float* __restrict__ part_m, float* __restrict__ part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0) {
    attn_chunk_body<KV_MODE, LANE_CELL, QUERY_SWIZZLE, REDUCE12, HOST>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                                       part_acc, part_m, part_l, n_chunks, cap,
                                                                       scratch_stride);
}

// The same blocks for queries of different slots: query blockIdx.z reads its own slot's pools, everything else is
// attn_chunk_kernel's batched form (qsa_decode_attn_slots).
template <int KV_MODE, bool LANE_CELL>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_kernel(const float* __restrict__ q, QsaAttnSlotPools ps,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* __restrict__ part_acc,
                                                                   float* __restrict__ part_m,
                                                                   float* __restrict__ part_l, int n_chunks, int cap,
                                                                   long long scratch_stride) {
    attn_chunk_body<KV_MODE, LANE_CELL, false, false>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                      part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

// Batch windows: query blockIdx.z attends over its own slot's pools (rows.p[z]); the default kernel otherwise.
template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_kernel(const float* __restrict__ q, QsaAttnPoolsRows rows,
                                                                  const int32_t* __restrict__ ids,
                                                                  const int32_t* __restrict__ step, int n_kv_heads,
                                                                  int page_size, float scale,
                                                                  float* __restrict__ part_acc,
                                                                  float* __restrict__ part_m,
                                                                  float* __restrict__ part_l, int n_chunks, int cap,
                                                                  long long scratch_stride) {
    attn_chunk_body<KV_MODE, false, false, false>(q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                  part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

#if !defined(__HIPCC__)
// Turing (INT8 pools): attn_chunk_kernel<1> bit for bit, rearranged for the SM's shared-memory pipe, which the
// default kernel saturates (its time grew with the queries even with the SMs half empty).  Three changes, none to an
// operand or the order of an operation:
//   - the lane's slice of the 12 query heads (8 dimensions each) is read from shared memory once, into registers,
//     instead of two 16-byte reads per head per cell (with a two-way bank conflict at lane * 8);
//   - the 12 heads' lane sums are reduced with reduce12_gfx906 (16 shuffles, each sum warp_sum's pairs) instead of
//     12 warp_sums (60 shuffles);
//   - the probabilities are stored cell-major, so the value loop reads a cell's 12 as three 16-byte broadcasts.
// RTX 2080 Ti, 2051 selected cells: 1 / 2 / 3 / 4 queries 51.6 / 78.5 / 110 / 146 -> 34.5 / 41.0 / 73.0 / 84.9 us
// (with the merge); 600 cells 45.9 / 74.6 / 105 / 137 -> 28.6 / 32.8 / 33.5 / 33.3 us.  STRATA_ATTN_V3=0 keeps the
// default kernel; =1 takes this one on any CUDA card.
__global__ void __launch_bounds__(THREADS) attn_chunk_q8_v3_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ step, int n_kv_heads,
                                                                   int page_size, float scale, float* __restrict__ part_acc,
                                                                   float* __restrict__ part_m, float* __restrict__ part_l,
                                                                   int n_chunks, int cap = 0, long long scratch_stride = 0) {
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ __align__(16) float spt[CHUNK][G];   // cell-major: one cell's 12 heads are 3 float4
    __shared__ long long srow[CHUNK];
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // stored with the gfx906 swizzle (the two float4 halves of lanes with bit 2 swapped): fewer conflicts on the one read
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        sq[i / HD][d ^ ((d >> 3) & 4)] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    float qr[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const int qflip = lane & 4;
        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
        qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
        qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
    }
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) spt[c][lane] = -FLT_MAX;
            continue;
        }
        float k8[8];
        load8<1>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h)
            part[h] = k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                      k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) spt[c][head] = score * scale;
    }
    __syncthreads();
    for (int h = warp; h < G; h += WARPS) {
        const float a = spt[lane][h], b = spt[lane + 32][h];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
        const float v = (float) p.v_q[srow[c] * HD + t] * sc;
        fold_cell_v3<G>(acc, &spt[c][0], v);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}
bool attn_v3_on() {
    static int on[16] = {};   // by device ordinal: 0 unknown, 1 yes, -1 no
    static const int env = [] { const char* v = std::getenv("STRATA_ATTN_V3"); return v ? (v[0] == '0' ? 0 : 1) : -1; }();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        on[dev] = ok && strata::sm75_default(maj, mnr) ? 1 : -1;   // Turing only, with STRATA_SM75_PERF=1
    }
    return on[dev] > 0;
}
#endif

// PR #540 (sskver): the same attention with fewer shuffles and less shared-memory traffic, bit for bit the kernel
// above (same operands, same order); +7% prompt speed on a V100, where this kernel reads every prompt chunk.  It
// uses more registers (80 vs 38 on sm_70), so on CUDA it runs on cards below sm_75 only, and exists only in the
// experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON).  HIP: built for wave32 cards (not the gfx906 wave64 backend) and
// run on gfx103x (RDNA2), with 8 cells per step and the butterfly's lane exchanges in registers (DPP / permlanex16)
// instead of ds_bpermute: there the score loop is bound by the LDS pipe (the q reads and ds_bpermute share it), not by
// occupancy - 8 cells per step at 7 waves/SIMD beat 1 cell at 9.  Every other card keeps exactly the kernel above.
// Fork (lab/upsync): built on every CUDA build too, for STRATA_ATTN_DAILY=1 (see daily_attn below).  With NC 2 and
// no DPP it is the Daily's (be4cf1c) attn_chunk_kernel line for line - the same reduce12 scores, the same cell-major
// probabilities and the same four-cell value fold - except that `spt` shares `sq`'s storage here (no arithmetic
// change).  Without the variable nothing selects it on a card at or above sm_75.
#if defined(STRATA_EXPERIMENTAL_SM60) || !defined(__HIPCC__) || !defined(STRATA_HIP_GFX906)
#define STRATA_ATTN_PRE75_BUILT 1
#endif
#if defined(STRATA_ATTN_PRE75_BUILT)
// A butterfly step's lane exchange, `M` = 1, 2, 4, 8 or 16.  DPP (HIP, wave32): in registers - DPP row_xmask within a
// 16-lane row, v_permlanex16 across the two rows - instead of ds_bpermute; the same value moves, so every sum is
// unchanged bit for bit.
template <bool DPP, int M> __device__ __forceinline__ float shfl_x(float v) {
#if defined(__HIPCC__)
    if constexpr (DPP) {
        const int x = __float_as_int(v);
        if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false));
        else return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xF, 0xF, false));   // row_xmask:M
    }
#endif
    return __shfl_xor_sync(0xffffffffu, v, M);
}
// warp_sum / warp_max with the same pairing order (xor 16, 8, 4, 2, 1)
template <bool DPP> __device__ __forceinline__ float warp_sum_x(float v) {
    v += shfl_x<DPP, 16>(v); v += shfl_x<DPP, 8>(v); v += shfl_x<DPP, 4>(v); v += shfl_x<DPP, 2>(v); v += shfl_x<DPP, 1>(v);
    return v;
}
template <bool DPP> __device__ __forceinline__ float warp_max_x(float v) {
    v = fmaxf(v, shfl_x<DPP, 16>(v)); v = fmaxf(v, shfl_x<DPP, 8>(v)); v = fmaxf(v, shfl_x<DPP, 4>(v));
    v = fmaxf(v, shfl_x<DPP, 2>(v)); v = fmaxf(v, shfl_x<DPP, 1>(v));
    return v;
}
// The 12 heads' lane sums (`part[12..15]` zero), reduce-scattered with warp_sum's pairing order (xor 16, 8, 4, 2, 1):
// every output adds the same two operands at every level, so each sum is bit for bit warp_sum's (float add commutes),
// for 16 shuffles instead of 12 x 5.  Lane l ends holding head head_of_lane(l); lanes l and l^1 agree.
template <bool DPP> __device__ __forceinline__ float reduce12(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + shfl_x<DPP, 16>(hi ? part[i] : part[i + 8]);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + shfl_x<DPP, 8>(hi ? r8[i] : r8[i + 4]);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + shfl_x<DPP, 4>(hi ? r4[i] : r4[i + 2]);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + shfl_x<DPP, 2>(hi2 ? r2[0] : r2[1]);
    return r1 + shfl_x<DPP, 1>(r1);
}
__device__ __forceinline__ int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// One V element of pool row `row`, dimension `d` (the value loop's own thread index), per KV format.
template <int KV_MODE>
__device__ __forceinline__ float load_v1(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(p.v_pool[row * HD + d]));
    } else if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(p.v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
        return (float) p.v_q[row * HD + d] * sc;
    } else if constexpr (KV_MODE == 2 || KV_MODE == 3) {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float dd = __half2float(__ushort_as_half(blk->d));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    } else {   // modes 4 and 5 (§590): V is the split nibble plane
        return v1_q4_split(p.v_q, p.v_scale, row, d);
    }
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel_pre75(const float* __restrict__ q, QsaAttnPools p,
                                                             const int32_t* __restrict__ ids,
                                                             const int32_t* __restrict__ step, int n_kv_heads,
                                                             int page_size, float scale, float* __restrict__ part_acc,
                                                             float* __restrict__ part_m, float* __restrict__ part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0) {
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads (dead once the scores are done)
    __shared__ float sp[G][CHUNK];                // scores
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    // probabilities, cell-major: the value loop reads one cell's 12 as three float4.  They are first written after the
    // __syncthreads that ends the score phase, the last reader of sq, so they share its storage (64 x 12 of its 256 x 12
    // floats) and the block's shared memory stays what it was before the cell-major layout.
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    static_assert(CHUNK * G <= G * HD, "spt must fit in sq");
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.  NC cells per step
    // (warp + 8 * (i + j)): a lane's q slice comes out of shared memory once for all of them, which cuts the traffic
    // that bounds this phase (24 x 16 B per lane per cell, against the FMAs) by NC; every dot product is the same
    // expression as for a single cell, so the scores are unchanged.
    constexpr int NC = NC_;   // CUDA 2 (4 measured slower on a V100: the registers cost occupancy); HIP gfx103x 8
    const int hd = head_of_lane(lane);
    for (int i = 0; i < CHUNK / WARPS; i += NC) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
            float pp[NC][16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                               kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                const float sj = reduce12<DPP_>(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
            }
        } else {
            for (int k = 0; k < NC; ++k) {   // a masked or out-of-range cell in the group: one cell at a time
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float s = reduce12<DPP_>(part, lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
            }
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x<DPP_>(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum_x<DPP_>(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    // One cell's 12 weights (three broadcast float4 loads) into the 12 accumulators; the cells are folded in
    // ascending order, so the sums are the plain loop's, bit for bit.
    const auto fold = [&](int c, float v) {
        fold_cell<G>(acc, spt[c], v);
    };
    int c = 0;
    // four cells at a time with their V loads issued together (the loop was one dependent load chain per cell);
    // a group holding a masked cell (page -1, rare) leaves this loop and the scalar one below finishes the chunk.
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
        const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
        fold(c, v0);
        fold(c + 1, v1);
        fold(c + 2, v2);
        fold(c + 3, v3);
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        fold(c, load_v1<KV_MODE>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}
#endif  // STRATA_ATTN_PRE75_BUILT

__global__ void __launch_bounds__(HD) attn_merge_kernel(const float* __restrict__ part_acc,
                                                        const float* __restrict__ part_m,
                                                        const float* __restrict__ part_l, int n_chunks,
                                                        float* __restrict__ attn, long long scratch_stride = 0) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part_m[(kvh * n_chunks + c) * G + hl]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * G + hl];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot * G + hl], w, L);
        acc = fmaf(part_acc[((size_t) slot * G + hl) * HD + d], w, acc);
    }
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

// attn_merge_kernel's arithmetic in the same chunk order, with two changes that leave every output bit as it was
// (the Daily's 3effa9d5, from Hardin22; qsa_merge_daily_parity compares the two kernels on the same partials, all four
// KV formats):
//
// (1) Bounded by the width.  The chunk kernel writes m = -FLT_MAX, l = 0 for every chunk with c0 >= step[kStepWidth]
//     (its `n_here <= 0` exit) and the merge skips exactly those, so it can stop at n_act = ceil(width / CHUNK):
//     fmaxf with -FLT_MAX never changes M, and a skipped chunk never touches L or acc.  The drafter's merge walks its
//     whole capacity (--mtp-window 32768: 512 chunks) at every context, where a short context fills one or two.
// (2) Loads batched.  attn_merge_kernel loads part_l / part_acc behind its `m == -FLT_MAX` branch, so the compiler
//     issues each chunk's l and acc loads inside that chunk's branch: a few dependent L2 round trips per chunk.  Here
//     the m, l and acc of U chunks are loaded first, guarded only by the chunk index, then consumed in chunk order.
//     The skip is a select on the loaded m instead of a branch, so the loads cannot move back behind it.  The values
//     selected are the very fmaf's attn_merge_kernel computes (same operands, same order), and a skipped chunk leaves
//     L and acc as they were, as its `continue` does.
constexpr int kMergeU = 16;

template <int U, bool TAIL>
__device__ __forceinline__ void merge_max_block(const float* __restrict__ pm, int c0, int n_act, float& M) {
    float mm[U];
#pragma unroll
    for (int u = 0; u < U; ++u) mm[u] = (!TAIL || c0 + u < n_act) ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
#pragma unroll
    for (int u = 0; u < U; ++u)
        if (!TAIL || c0 + u < n_act) M = fmaxf(M, mm[u]);
}

template <int U, bool TAIL>
__device__ __forceinline__ void merge_sum_block(const float* __restrict__ pm, const float* __restrict__ pl,
                                                const float* __restrict__ pa, int c0, int n_act, float M, float& L,
                                                float& acc) {
    float mm[U], ll[U], aa[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const bool in = !TAIL || c0 + u < n_act;
        mm[u] = in ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
        ll[u] = in ? pl[(size_t) (c0 + u) * G] : 0.0f;
        aa[u] = in ? pa[(size_t) (c0 + u) * G * HD] : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const float w = __expf(mm[u] - M);
        const float L_next = fmaf(ll[u], w, L);
        const float acc_next = fmaf(aa[u], w, acc);
        const bool live = !(mm[u] == -FLT_MAX);   // attn_merge_kernel: `if (m == -FLT_MAX) continue;`
        L = live ? L_next : L;
        acc = live ? acc_next : acc;
    }
}

template <int U>
__global__ void __launch_bounds__(HD) attn_merge_v2_kernel(const float* __restrict__ part_acc,
                                                           const float* __restrict__ part_m,
                                                           const float* __restrict__ part_l, int n_chunks,
                                                           const int32_t* __restrict__ steps,
                                                           float* __restrict__ attn, long long scratch_stride = 0) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    // the step record the chunk kernel read for this query (attn_chunk_kernel: step + blockIdx.z * kStepCount)
    const int width = __ldg(steps + (size_t) blockIdx.y * kStepCount + kStepWidth);
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    // chunk c of this head: part_m / part_l [(kvh * n_chunks + c) * G + hl], part_acc [that * HD + d]
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * HD + (size_t) d;
    const int n_full = n_act - n_act % U;
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_max_block<U, false>(pm, c0, n_act, M);
    if (n_full < n_act) merge_max_block<U, true>(pm, n_full, n_act, M);
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_sum_block<U, false>(pm, pl, pa, c0, n_act, M, L, acc);
    if (n_full < n_act) merge_sum_block<U, true>(pm, pl, pa, n_full, n_act, M, L, acc);
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

#if defined(STRATA_HIP_GFX906)
// The compat backend can target other architectures. Check the calling thread's current device,
// caching only its last ordinal so a layer split or another thread cannot reuse the wrong answer.
bool query_swizzle_gfx906_device() {
    static thread_local int cached_device = -1;
    static thread_local bool cached_supported = false;
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device < 0) {
        cached_device = -1;
        cached_supported = false;
        (void) hipGetLastError();
        return false;
    }
    if (device != cached_device) {
        cached_device = -1;
        cached_supported = false;
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
        cached_supported = gfx_arch_is(prop.gcnArchName, "gfx906") && prop.warpSize == 64;
        cached_device = device;
    }
    return cached_supported;
}
#endif

// Fork (lab/upsync): STRATA_ATTN_DAILY=1 runs the Daily's (be4cf1c) decode attention on every CUDA card: the chunk
// pass on PR #540's kernel (attn_chunk_kernel_pre75<M, 2, false>, the Daily's attn_chunk_kernel), bit for bit the
// default kernel's partials.  CUDA only; unset or anything but "1" keeps upstream 0.1.42's kernels.
// STRATA_ATTN_PRE75=0 still turns the chunk kernel off (A/B).
// 147-verify: unset, it is on for a compute capability 12.0 card (sm120_series.hpp; RTX PRO 5000, a 4-token verify round
// -2.6%, bitwise); STRATA_ATTN_DAILY=0 (anything but "1") keeps upstream's kernels there too.
[[maybe_unused]] bool daily_attn() {
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_DAILY");
        if (v == nullptr) return -1;
        return v[0] == '1' && v[1] == '\0' ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && strata::sm120_default(maj, mnr) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}

#if defined(STRATA_ATTN_PRE75_BUILT)
// CUDA: the current device is below sm_75 (experimental build) or STRATA_ATTN_DAILY=1 (any card); HIP: it is gfx103x
// (per device: a layer split can mix cards).
// STRATA_ATTN_PRE75=0 turns PR #540's kernel off (A/B); on HIP =1 also runs it on another wave32 card.
bool pre75_attn() {
    static const int env = [] {
        const char* e = std::getenv("STRATA_ATTN_PRE75");
        return e == nullptr ? -1 : e[0] == '0' ? 0 : e[0] == '1' ? 1 : -1;
    }();
    if (env == 0) return false;
#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60)
    return daily_attn();   // the ready-made engine: upstream's attn_chunk_kernel unless STRATA_ATTN_DAILY=1
#else
#if !defined(__HIPCC__)
    if (daily_attn()) return true;
#endif
    static int cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
#if defined(__HIPCC__)
    if (cc[dev] == 0) {   // 2: gfx103x, 1: another card
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        cc[dev] = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ? 2 : 1;
    }
    return env == 1 || cc[dev] == 2;
#else
    if (cc[dev] == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc[dev] = 10 * major + minor;
    }
    return cc[dev] < 75;
#endif
#endif  // ready-made CUDA engine
}
// `PRE` picks PR #540's kernel; the environment's choice is STRATA_ATTN_CHUNK.
#if defined(__HIPCC__)
#define STRATA_ATTN_CHUNK_SEL(M, PRE) ((PRE) ? attn_chunk_kernel_pre75<M, 8, true> : attn_chunk_kernel<M>)
#else
#define STRATA_ATTN_CHUNK_SEL(M, PRE) ((PRE) ? attn_chunk_kernel_pre75<M> : attn_chunk_kernel<M>)
#endif
#define STRATA_ATTN_CHUNK(M) STRATA_ATTN_CHUNK_SEL(M, pre75_attn())
#else
#define STRATA_ATTN_CHUNK_SEL(M, PRE) attn_chunk_kernel<M>
#define STRATA_ATTN_CHUNK(M) attn_chunk_kernel<M>
#endif

// S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
bool lane_cell_attn() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    return on;
}

// 0 fp16, 1 int8, 2 q4_0, 3 int8 K with q4_0 V, 4 split K4V4, 5 split K8V4 (§590).  The two split postures CANNOT
// be derived from pointer nullness: a nibble plane lives in k_q/v_q exactly where the int8 codes live, with the
// scales in k_scale/v_scale exactly where the int8 scales live.  So a caller that wants one names it in
// `kv_q4_split` - 2 = split K8V4, 3 = split K4V4, the pairing QsaAttnPools documents and the prompt dispatch uses;
// this file's mode numbers differ from the prompt file's because 2 and 3 are its packed postures already.  With the
// field 0 - every call that exists today - the mode is derived as it always was.
int attn_kv_mode(const QsaAttnPools& p) {
    if (p.kv_q4_split == 2) return 5;   // split K8V4: int8 K, nibble V
    if (p.kv_q4_split == 3) return 4;   // split K4V4: nibbles on both sides
    return p.k_q4 != nullptr ? 2 : (p.k_q != nullptr && p.v_q4 != nullptr ? 3 : (p.k_q != nullptr ? 1 : 0));
}

// A split posture IS four planes: a missing code or scale plane is a wiring error the entry points refuse, the
// same way "incomplete KV pools" is refused below.  A posture value that is neither 0, 2 nor 3 is refused too.
bool split_posture_complete(const QsaAttnPools& p) {
    if (p.kv_q4_split == 0) return true;
    if (p.kv_q4_split != 2 && p.kv_q4_split != 3) return false;
    return p.k_q != nullptr && p.v_q != nullptr && p.k_scale != nullptr && p.v_scale != nullptr;
}

// A BasinKV (host-read) instantiation of a split posture needs the host mirror of all four planes; the shipped
// int8 posture's host path is the four host_* fields too, so the test is the same shape as the shipped one.
bool split_host_posture_complete(const QsaAttnPools& p) {
    return p.host_k_q != nullptr && p.host_v_q != nullptr && p.host_k_scale != nullptr &&
           p.host_v_scale != nullptr;
}

// STRATA_ATTN_MERGE_V2: 1 merges with attn_merge_v2_kernel, 0 with attn_merge_kernel.  Unset it follows
// STRATA_ATTN_DAILY (the Daily had it on by default on NVIDIA), so upstream's merger stays the default.
int attn_merge_v2() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_MERGE_V2");
        return v != nullptr && *v != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    return env >= 0 ? env : (daily_attn() ? 1 : 0);
}

// the merge of `n_q` queries' partials: v2 = 0 attn_merge_kernel, 1 attn_merge_v2_kernel (bitwise the same output)
void launch_merge(int v2, const float* part_acc, const float* part_m, const float* part_l, int n_chunks,
                  const int32_t* steps, float* attn, long long stride, unsigned n_head, unsigned n_q, cudaStream_t st) {
    if (v2)
        attn_merge_v2_kernel<kMergeU><<<dim3(n_head, n_q), HD, 0, st>>>(part_acc, part_m, part_l, n_chunks, steps,
                                                                         attn, stride);
    else
        attn_merge_kernel<<<dim3(n_head, n_q), HD, 0, st>>>(part_acc, part_m, part_l, n_chunks, attn, stride);
}

// qsa_decode_attn_batch's chunk pass: `n_q` queries' partials into `scratch` (one stride each).  `kernel` < 0 is the
// environment's choice (lane cell, gfx906 swizzle, STRATA_ATTN_DAILY / PR #540); 0 is attn_chunk_kernel and 1 PR #540's
// kernel where it is built (the parity harness: never the environment).
void launch_chunks_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, cudaStream_t st, int kernel) {
    const int kv_mode = attn_kv_mode(pools);
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    // per query: [acc: n_chunks*n_head*HD][m: n_chunks*n_head][l: n_chunks*n_head], all offsets from one stride
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    // §353 M2-B BasinKV: a call whose pools carry a host arena has spilled pages, and its chunk pass runs the
    // HOST instantiation of the shipped default kernel - same template family, same launch shape, same math,
    // one different base pointer per spilled cell.  This takes precedence over a NAMED kernel on purpose: the
    // named arms (the parity harness's 0 and 1) have no host instantiation, so a spilled stream routed through
    // one would decode a `<= -2` entry as a VRAM row and read before the arena.  With the host fields null -
    // every path that has not spilled, and every Gate 2 run, where the arena is closed - this arm cannot fire at
    // all and the selection below is exactly the shipped selection.
    if (kv_mode == 1 && pools.host_k_q && pools.host_v_q && pools.host_k_scale && pools.host_v_scale) {
        attn_chunk_kernel<1, false, false, false, true><<<grid, THREADS, 0, st>>>(
            q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
            n_chunks, (int) cap, stride);
        return;
    }
    // §590: the same law for the two split postures - spilled pages mean the HOST instantiation, and the named
    // arms below have no host instantiation.  All four host planes must be set: the spill copies four component
    // arenas, so a split posture that spilled has all four.
    if ((kv_mode == 4 || kv_mode == 5) && split_host_posture_complete(pools)) {
        if (kv_mode == 4)
            attn_chunk_kernel<4, false, false, false, true><<<grid, THREADS, 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                n_chunks, (int) cap, stride);
        else
            attn_chunk_kernel<5, false, false, false, true><<<grid, THREADS, 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                n_chunks, (int) cap, stride);
        return;
    }
#if defined(STRATA_ATTN_PRE75_BUILT)
    const bool pre = kernel < 0 ? pre75_attn() : kernel == 1;
#endif
    // S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
    const bool lane_cell = kernel < 0 && lane_cell_attn();
#if defined(STRATA_HIP_GFX906)
    static const bool query_swizzle = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    const bool use_query_swizzle = kernel < 0 && query_swizzle && !lane_cell && kv_mode == 1 &&
                                   query_swizzle_gfx906_device();
    static const bool query_swizzle_trace = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE") != nullptr;
    static thread_local bool query_swizzle_said = false;
    if (query_swizzle_trace && !query_swizzle_said) {
        query_swizzle_said = true;
        std::fprintf(stderr, "strata attn-query-swizzle: active=%d nq=%lld cap=%lld kv_mode=%d lane_cell=%d\n",
                     use_query_swizzle, (long long) n_q, (long long) cap, kv_mode, lane_cell);
    }
#endif
#define STRATA_ATTN_LC(M) attn_chunk_kernel<M, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (lane_cell) {
        if (kv_mode == 5) STRATA_ATTN_LC(5);
        else if (kv_mode == 4) STRATA_ATTN_LC(4);
        else if (kv_mode == 3) STRATA_ATTN_LC(3);
        else if (kv_mode == 2) STRATA_ATTN_LC(2);
        else if (kv_mode == 1) STRATA_ATTN_LC(1);
        else STRATA_ATTN_LC(0);
    } else
#undef STRATA_ATTN_LC
#if defined(STRATA_HIP_GFX906)
    // Opt-in INT8 batched attention: prefill, verification and MTP (including n_q=1).
    // Other pool formats and lane-cell scoring keep their paths; qsa_decode_attn_step is unchanged.
    // A k8v4 model's MTP drafter uses INT8 pools and can therefore take this path.
    if (use_query_swizzle) {
        // use_query_swizzle already requires INT8, warp scoring, and the calling
        // thread's current device to be exactly gfx906 with a 64-lane wavefront.
        static const bool reduce12 = [] {
            const char* v = std::getenv("STRATA_GFX906_ATTN_REDUCE12");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        if (reduce12) {
            attn_chunk_kernel<1, false, true, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps,
                (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            static const bool trace = [] {
                const char* v = std::getenv("STRATA_GFX906_ATTN_REDUCE12_TRACE");
                return v && v[0] == '1' && v[1] == '\0';
            }();
            static thread_local bool said = false;
            if (trace && !said) {
                said = true;
                std::fprintf(stderr, "strata attn-reduce12: selected=1 query_swizzle=1 kv_mode=1 nq=%lld cap=%lld\n",
                             (long long) n_q, (long long) cap);
            }
        } else {
            attn_chunk_kernel<1, false, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps,
                (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        }
    } else
#endif
#if !defined(__HIPCC__)
    if (kernel < 0 && kv_mode == 1 && attn_v3_on())   // (the parity harness names its kernel: never the environment)
        attn_chunk_q8_v3_kernel<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size,
                                                          scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else
#endif
    if (kv_mode == 5)
        STRATA_ATTN_CHUNK_SEL(5, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
    else if (kv_mode == 4)
        STRATA_ATTN_CHUNK_SEL(4, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
    else if (kv_mode == 3)
        STRATA_ATTN_CHUNK_SEL(3, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
    else if (kv_mode == 2)
        STRATA_ATTN_CHUNK_SEL(2, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
    else if (kv_mode == 1)
        STRATA_ATTN_CHUNK_SEL(1, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
    else
        STRATA_ATTN_CHUNK_SEL(0, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
}

// qsa_decode_attn_batch's merge pass over the partials launch_chunks_batch wrote; `v2` names the merge kernel
void launch_merge_batch(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch, float* attn,
                        int64_t n_q, int v2, cudaStream_t st) {
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const float* part_acc = scratch;
    const float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    const float* part_l = part_m + (size_t) n_chunks * s.n_head;
    launch_merge(v2, part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head, (unsigned) n_q, st);
}

// M10-B1/B2 multi-G (G=8, G=12) + dense causal GQA (DENSE=true, ids==nullptr, bounded-split loop over n=step[kStepNKv])
// kernel family.  Shipped Flash-Next (G=12, DENSE=false) stays on attn_chunk_kernel / attn_merge_kernel untouched (0 drift).
template <int GG, int KV_MODE, bool HOST, bool DENSE>
__global__ void __launch_bounds__(THREADS) attn_chunk_multi_g_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                     const int32_t* __restrict__ ids,
                                                                     const int32_t* __restrict__ step, int n_kv_heads,
                                                                     int page_size, float scale,
                                                                     float* __restrict__ part_acc,
                                                                     float* __restrict__ part_m,
                                                                     float* __restrict__ part_l, int n_chunks,
                                                                     int cap, long long scratch_stride) {
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * GG) * HD;
    if constexpr (!DENSE) ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[GG][HD];
    __shared__ float sp[GG][CHUNK];
    __shared__ long long srow[CHUNK];
    __shared__ float sm_chunk[GG];
    __shared__ float sl_chunk[GG];
    const int n_ids = __ldg(step + (DENSE ? kStepNKv : kStepWidth));
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int slot = kvh * n_chunks + chunk;
    if (chunk * CHUNK >= n_ids) {
        if (t < GG) { part_m[slot * GG + t] = -FLT_MAX; part_l[slot * GG + t] = 0.0f; }
        return;
    }
    for (int i = t; i < GG * HD; i += THREADS)
        sq[i / HD][i % HD] = q[(size_t) (kvh * GG) * HD + i];
    float run_m[GG], run_l[GG], run_acc[GG];
#pragma unroll
    for (int h = 0; h < GG; ++h) { run_m[h] = -FLT_MAX; run_l[h] = 0.0f; run_acc[h] = 0.0f; }
    const int step_chunks = DENSE ? n_chunks : (n_ids + CHUNK);
    for (int ci = chunk; ci * CHUNK < n_ids; ci += step_chunks) {
        const int c0 = ci * CHUNK;
        const int n_here = min(CHUNK, n_ids - c0);
        __syncthreads();
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int cell = DENSE ? (c0 + t) : ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                else if constexpr (HOST) {
                    if (page <= -2) {
                        const long long h = -(page + 2);
                        if (p.host_reads != nullptr) atomicAdd(p.host_reads, 1ULL);
                        r = ((h * n_kv_heads + kvh) * page_size + (cell % page_size)) | kHostRowBit;
                    }
                }
            }
            srow[t] = r;
        }
        __syncthreads();
        for (int c = warp; c < CHUNK; c += WARPS) {
            if (c >= n_here || srow[c] < 0) {
                if (lane < GG) sp[lane][c] = -FLT_MAX;
                continue;
            }
            const long long raw = srow[c];
            const bool ch = HOST && ((raw & kHostRowBit) != 0);
            const long long rv = HOST ? (raw & ~kHostRowBit) : raw;
            float k8[8];
            load8_host<KV_MODE>(p, ch, false, rv, lane * 8, k8);
#pragma unroll
            for (int h = 0; h < GG; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                s = warp_sum(s);
                if (lane == 0) sp[h][c] = s * scale;
            }
        }
        __syncthreads();
        for (int h = warp; h < GG; h += WARPS) {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float m = warp_max(fmaxf(a, b));
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
            sp[h][lane] = ea;
            sp[h][lane + 32] = eb;
            const float l = warp_sum(ea + eb);
            if (lane == 0) { sm_chunk[h] = m; sl_chunk[h] = l; }
        }
        __syncthreads();
        float acc_c[GG];
#pragma unroll
        for (int h = 0; h < GG; ++h) acc_c[h] = 0.0f;
        for (int c = 0; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            const long long raw = srow[c];
            const bool ch = HOST && ((raw & kHostRowBit) != 0);
            const long long rv = HOST ? (raw & ~kHostRowBit) : raw;
            float v;
            if constexpr (KV_MODE == 0) {
                v = __half2float(__ushort_as_half(p.v_pool[rv * HD + t]));
            } else if constexpr (KV_MODE == 1) {
                if (ch) {
                    const float sc = __half2float(
                        __ushort_as_half(p.host_v_scale[rv * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
                    v = (float) p.host_v_q[rv * HD + t] * sc;
                } else {
                    const float sc = __half2float(__ushort_as_half(p.v_scale[rv * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
                    v = (float) p.v_q[rv * HD + t] * sc;
                }
            } else if constexpr (KV_MODE == 2 || KV_MODE == 3) {   // packed Q4_0 V (kv_q4.hpp)
                constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
                const int b = t / QK4_0;
                const int rem = t % QK4_0;
                const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + rv * bytes_per_head) + b;
                const float d = __half2float(__ushort_as_half(blk->d));
                const int j = rem < 16 ? rem : (rem - 16);
                const uint8_t byte = blk->qs[j];
                const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
                v = (float) nibble * d;
            } else {   // modes 4 and 5 (§590): V is the split nibble plane, one fp16 scale per 32 values
                v = ch ? v1_q4_split(p.host_v_q, p.host_v_scale, rv, t) : v1_q4_split(p.v_q, p.v_scale, rv, t);
            }
#pragma unroll
            for (int h = 0; h < GG; ++h) acc_c[h] = fmaf(sp[h][c], v, acc_c[h]);
        }
#pragma unroll
        for (int h = 0; h < GG; ++h) {
            const float mc = sm_chunk[h], lc = sl_chunk[h];
            if (mc == -FLT_MAX) continue;
            const float mn = fmaxf(run_m[h], mc);
            const float a_old = run_m[h] == -FLT_MAX ? 0.0f : __expf(run_m[h] - mn);
            const float a_new = __expf(mc - mn);
            run_l[h] = fmaf(run_l[h], a_old, lc * a_new);
            run_acc[h] = fmaf(run_acc[h], a_old, acc_c[h] * a_new);
            run_m[h] = mn;
        }
    }
    if (t < GG) { part_m[slot * GG + t] = run_m[t]; part_l[slot * GG + t] = run_l[t]; }
#pragma unroll
    for (int h = 0; h < GG; ++h) part_acc[((size_t) slot * GG + h) * HD + t] = run_acc[h];
}

template <int GG>
__global__ void __launch_bounds__(HD) attn_merge_multi_g_kernel(const float* __restrict__ part_acc,
                                                                const float* __restrict__ part_m,
                                                                const float* __restrict__ part_l, int n_chunks,
                                                                float* __restrict__ attn,
                                                                long long scratch_stride = 0) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x;
    const int kvh = h / GG, hl = h % GG;
    const int d = threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part_m[(kvh * n_chunks + c) * GG + hl]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * GG + hl];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot * GG + hl], w, L);
        acc = fmaf(part_acc[((size_t) slot * GG + hl) * HD + d], w, acc);
    }
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

// M20 (v0.5.0): Co-paged 1-slot pruned-tail value moment residual helpers & fused merge kernel.
constexpr int kTailMaxPages = 4096;

inline bool tail_residual_active(const QsaAttnPools& p) {
    return p.tail_vram_moments != nullptr && p.tail_slot_tab != nullptr && p.tail_n_qsa_layers > 0;
}

__device__ __forceinline__ float block_sum_256(float v, float* red8) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) red8[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? red8[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) red8[0] = s;
    }
    __syncthreads();
    const float out = red8[0];
    __syncthreads();
    return out;
}

__global__ void __launch_bounds__(HD) qsa_compute_page_moment_kernel(const void* __restrict__ k_base,
                                                                     const void* __restrict__ v_base,
                                                                     const uint16_t* __restrict__ k_scale,
                                                                     const uint16_t* __restrict__ v_scale,
                                                                     int kv_mode, int64_t slot_local,
                                                                     int page_tokens, int native_granule,
                                                                     int n_head_kv,
                                                                     QsaHeadMoment* __restrict__ dst_moments) {
    const int kvh = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    const int gpp = page_tokens / native_granule;
    float k_sum = 0.0f;
    float v_sum = 0.0f;
    for (int t = 0; t < page_tokens; ++t) {
        const int g = t / native_granule;
        const int off = t % native_granule;
        const long long row = (((long long) slot_local * gpp + g) * n_head_kv + kvh) * native_granule + off;
        float kv_k = 0.0f;
        float kv_v = 0.0f;
        if (kv_mode == 0) {
            const uint16_t* k_f16 = static_cast<const uint16_t*>(k_base);
            const uint16_t* v_f16 = static_cast<const uint16_t*>(v_base);
            kv_k = __half2float(__ushort_as_half(k_f16[row * HD + d]));
            kv_v = __half2float(__ushort_as_half(v_f16[row * HD + d]));
        } else if (kv_mode == 1) {
            const int8_t* k_q = static_cast<const int8_t*>(k_base);
            const int8_t* v_q = static_cast<const int8_t*>(v_base);
            const float ksc = __half2float(__ushort_as_half(k_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
            const float vsc = __half2float(__ushort_as_half(v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
            kv_k = (float) k_q[row * HD + d] * ksc;
            kv_v = (float) v_q[row * HD + d] * vsc;
        } else if (kv_mode == 5) {
            const int8_t* k_q = static_cast<const int8_t*>(k_base);
            const int8_t* v_q = static_cast<const int8_t*>(v_base);
            const float ksc = __half2float(__ushort_as_half(k_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
            kv_k = (float) k_q[row * HD + d] * ksc;
            kv_v = v1_q4_split(v_q, v_scale, row, d);
        } else if (kv_mode == 4) {
            const int8_t* k_q = static_cast<const int8_t*>(k_base);
            const int8_t* v_q = static_cast<const int8_t*>(v_base);
            kv_k = v1_q4_split(k_q, k_scale, row, d);
            kv_v = v1_q4_split(v_q, v_scale, row, d);
        }
        k_sum += kv_k;
        v_sum += kv_v;
    }
    const float inv_n = page_tokens > 0 ? (1.0f / (float) page_tokens) : 0.0f;
    const float k_mean = k_sum * inv_n;
    const float v_mean = v_sum * inv_n;

    __shared__ float red_k[8];
    __shared__ float red_v[8];
    const int lane = d & 31;
    const int warp = d >> 5;
    float k_amax = warp_max(fabsf(k_mean));
    float v_amax = warp_max(fabsf(v_mean));
    if (lane == 0) {
        red_k[warp] = k_amax;
        red_v[warp] = v_amax;
    }
    __syncthreads();
    if (warp == 0) {
        float mk = (lane < 8) ? red_k[lane] : 0.0f;
        float mv = (lane < 8) ? red_v[lane] : 0.0f;
        mk = warp_max(mk);
        mv = warp_max(mv);
        if (lane == 0) {
            red_k[0] = mk;
            red_v[0] = mv;
        }
    }
    __syncthreads();
    k_amax = red_k[0];
    v_amax = red_v[0];

    const float k_sc = k_amax > 0.0f ? (k_amax / 127.0f) : 0.0f;
    const float v_sc = v_amax > 0.0f ? (v_amax / 127.0f) : 0.0f;
    const int qk = k_sc > 0.0f ? max(-127, min(127, __float2int_rn(k_mean / k_sc))) : 0;
    const int qv = v_sc > 0.0f ? max(-127, min(127, __float2int_rn(v_mean / v_sc))) : 0;
    dst_moments[kvh].k_mu_q[d] = (int8_t) qk;
    dst_moments[kvh].v_bar_q[d] = (int8_t) qv;
    if (d == 0) {
        dst_moments[kvh].k_scale = k_sc;
        dst_moments[kvh].v_scale = v_sc;
        dst_moments[kvh].n_tok = (uint16_t) page_tokens;
        dst_moments[kvh].pad0 = 0;
        dst_moments[kvh].pad1 = 0;
    }
}

template <int GG, int U, bool V2>
__global__ void __launch_bounds__(HD) attn_merge_tail_kernel(const float* __restrict__ part_acc,
                                                             const float* __restrict__ part_m,
                                                             const float* __restrict__ part_l, int n_chunks,
                                                             const float* __restrict__ q, QsaAttnPools p,
                                                             const int32_t* __restrict__ ids,
                                                             const int32_t* __restrict__ steps, int n_kv_heads,
                                                             int cap, float scale, float* __restrict__ attn,
                                                             long long scratch_stride) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    q += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    ids += (size_t) blockIdx.y * (size_t) cap;
    steps += (size_t) blockIdx.y * kStepCount;

    const int h = blockIdx.x;
    const int kvh = h / GG, hl = h % GG;
    const int d = threadIdx.x;

    float M = -FLT_MAX;
    float L = 0.0f;
    float acc = 0.0f;
    if constexpr (V2 && GG == G) {
        const int width_act = __ldg(steps + kStepWidth);
        const int n_act = width_act > 0 ? min(n_chunks, (width_act - 1) / CHUNK + 1) : 0;
        const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
        const float* pm = part_m + base;
        const float* pl = part_l + base;
        const float* pa = part_acc + base * HD + (size_t) d;
        const int n_full = n_act - n_act % U;
        for (int c0 = 0; c0 < n_full; c0 += U) merge_max_block<U, false>(pm, c0, n_act, M);
        if (n_full < n_act) merge_max_block<U, true>(pm, n_full, n_act, M);
        for (int c0 = 0; c0 < n_full; c0 += U) merge_sum_block<U, false>(pm, pl, pa, c0, n_act, M, L, acc);
        if (n_full < n_act) merge_sum_block<U, true>(pm, pl, pa, n_full, n_act, M, L, acc);
    } else {
        for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part_m[(kvh * n_chunks + c) * GG + hl]);
        for (int c = 0; c < n_chunks; ++c) {
            const int slot = kvh * n_chunks + c;
            const float m = part_m[slot * GG + hl];
            if (m == -FLT_MAX) continue;
            const float w = __expf(m - M);
            L = fmaf(part_l[slot * GG + hl], w, L);
            acc = fmaf(part_acc[((size_t) slot * GG + hl) * HD + d], w, acc);
        }
    }

    const int n_kv = __ldg(steps + kStepNKv);
    const int width = __ldg(steps + kStepWidth);
    const int pt = p.tail_page_tokens > 0 ? p.tail_page_tokens : 64;
    if (width >= n_kv || n_kv < pt || !p.tail_vram_moments || !p.tail_slot_tab || p.tail_n_qsa_layers <= 0) {
        attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
        return;
    }

    __shared__ uint32_t sel_cnt[kTailMaxPages];
    __shared__ float red[8];
    const int n_sealed = min(n_kv / pt, kTailMaxPages);
    for (int pg = d; pg < n_sealed; pg += HD) sel_cnt[pg] = 0u;
    __syncthreads();
    for (int i = d; i < width; i += HD) {
        const int cell = ids[i];
        if (cell >= 0) {
            const int pg = cell / pt;
            if (pg < n_sealed) atomicAdd(&sel_cnt[pg], 1u);
        }
    }
    __syncthreads();

    const float qd = q[(size_t) h * HD + d];
    const float beta = fminf(fmaxf(p.tail_beta, 0.05f), 2.0f);
    const float log_beta = logf(beta);
    float m_P = -FLT_MAX, S_P = 0.0f, v_P = 0.0f;
    for (int pg = 0; pg < n_sealed; ++pg) {
        const int sc = (int) sel_cnt[pg];
        if (sc >= pt) continue;
        const int32_t slot = __ldg(p.tail_slot_tab + pg);
        if (slot == -1) continue;
        const QsaHeadMoment* mom = nullptr;
        if (slot >= 0) {
            mom = p.tail_vram_moments +
                  ((size_t) slot * (size_t) p.tail_n_qsa_layers + (size_t) p.tail_qsa_layer) * (size_t) n_kv_heads +
                  (size_t) kvh;
        } else if (slot <= -2 && p.tail_basin_moments != nullptr) {
            const size_t hs = (size_t) (-(slot + 2));
            mom = p.tail_basin_moments +
                  (hs * (size_t) p.tail_n_qsa_layers + (size_t) p.tail_qsa_layer) * (size_t) n_kv_heads +
                  (size_t) kvh;
        } else {
            continue;
        }
        const int n_tok = (int) mom->n_tok;
        const int n_rem = n_tok - sc;
        if (n_rem <= 0) continue;
        const float kd = (float) mom->k_mu_q[d] * mom->k_scale;
        const float dot = block_sum_256(qd * kd, red);
        const float ell = scale * dot + logf((float) n_rem) + log_beta;
        const float vd = (float) mom->v_bar_q[d] * mom->v_scale;
        const float m_new = fmaxf(m_P, ell);
        const float w_old = (m_P == -FLT_MAX) ? 0.0f : __expf(m_P - m_new);
        const float w_cur = __expf(ell - m_new);
        S_P = fmaf(S_P, w_old, w_cur);
        v_P = fmaf(v_P, w_old, w_cur * vd);
        m_P = m_new;
    }

    float out_d = 0.0f;
    if (S_P > 0.0f && m_P != -FLT_MAX) {
        const float log_Z_P = m_P + logf(S_P);
        const float v_res = v_P / S_P;
        if (L > 0.0f && M != -FLT_MAX) {
            const float m_comb = fmaxf(M, log_Z_P);
            const float w_E = __expf(M - m_comb);
            const float alpha_E = L * w_E;
            const float alpha_P = __expf(log_Z_P - m_comb);
            const float denom = alpha_E + alpha_P;
            out_d = denom > 0.0f ? (acc * w_E + alpha_P * v_res) / denom : 0.0f;
        } else {
            out_d = v_res;
        }
    } else {
        out_d = L > 0.0f ? acc / L : 0.0f;
    }
    attn[(size_t) h * HD + d] = out_d;
}

inline float f16_to_f32_host(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline float v1_q4_split_host(const int8_t* codes, const uint16_t* scales, int64_t row, int d) {
    const int b = d / QK4_0;
    const int rem = d % QK4_0;
    const float sc = f16_to_f32_host(scales[row * (HD / QK4_0) + b]);
    const int j = rem < 16 ? rem : rem - 16;
    const uint8_t byte = (uint8_t) codes[row * (HD / 2) + b * (QK4_0 / 2) + j];
    const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
    return (float) nibble * sc;
}

template <int GG, bool DENSE>
void launch_multi_g_decode(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, cudaStream_t st) {
    const int kv_mode = attn_kv_mode(pools);
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    // A spilled stream runs the HOST instantiation (the same law as launch_chunks_batch): the four host planes are
    // the spill's verbatim copy of the four component arenas, so a posture has them exactly when it spilled.
    const bool host = (kv_mode == 1 || kv_mode == 4 || kv_mode == 5) && split_host_posture_complete(pools);
#define STRATA_MG(MODE, HOSTFLAG) attn_chunk_multi_g_kernel<GG, MODE, HOSTFLAG, DENSE><<<grid, THREADS, 0, st>>>(      \
    q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks,              \
    (int) cap, stride)
    if (host) {
        if (kv_mode == 4) STRATA_MG(4, true);
        else if (kv_mode == 5) STRATA_MG(5, true);
        else STRATA_MG(1, true);
    } else if (kv_mode == 4) {
        STRATA_MG(4, false);
    } else if (kv_mode == 5) {
        STRATA_MG(5, false);
    } else if (kv_mode == 1) {
        STRATA_MG(1, false);
    } else if (kv_mode == 0) {
        STRATA_MG(0, false);
    } else if (kv_mode == 2) {
        STRATA_MG(2, false);
    } else {
        STRATA_MG(3, false);
    }
#undef STRATA_MG
    if constexpr (!DENSE) {
        if (tail_residual_active(pools)) {
            attn_merge_tail_kernel<GG, kMergeU, false><<<dim3((unsigned) s.n_head, (unsigned) n_q), HD, 0, st>>>(
                part_acc, part_m, part_l, n_chunks, q, pools, ids, steps, (int) s.n_head_kv, (int) cap, scale, attn,
                stride);
            return;
        }
    }
    attn_merge_multi_g_kernel<GG><<<dim3((unsigned) s.n_head, (unsigned) n_q), HD, 0, st>>>(
        part_acc, part_m, part_l, n_chunks, attn, stride);
}

}  // namespace

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    const int64_t g_ratio = s.n_head_kv > 0 ? (s.n_head / s.n_head_kv) : 0;
    const bool dense = (ids == nullptr);
    if (s.head_dim != HD || (g_ratio != G && g_ratio != 8) || s.n_head != g_ratio * s.n_head_kv ||
        cap <= 0 || !scratch || !steps || !pools.page_table || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_batch: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    if (!split_posture_complete(pools)) {   // §590: a named split posture IS four planes
        std::fprintf(stderr, "qsa_decode_attn_batch: incomplete split KV pools\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    if (g_ratio == G && !dense) {
        launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, st, -1);
        if (tail_residual_active(pools)) {
            const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
            const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
            const float* part_acc = scratch;
            const float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
            const float* part_l = part_m + (size_t) n_chunks * s.n_head;
            const float scale = 1.0f / sqrtf((float) HD);
            if (attn_merge_v2())
                attn_merge_tail_kernel<G, kMergeU, true><<<dim3((unsigned) s.n_head, (unsigned) n_q), HD, 0, st>>>(
                    part_acc, part_m, part_l, n_chunks, q, pools, ids, steps, (int) s.n_head_kv, (int) cap, scale,
                    attn, stride);
            else
                attn_merge_tail_kernel<G, kMergeU, false><<<dim3((unsigned) s.n_head, (unsigned) n_q), HD, 0, st>>>(
                    part_acc, part_m, part_l, n_chunks, q, pools, ids, steps, (int) s.n_head_kv, (int) cap, scale,
                    attn, stride);
        } else {
            launch_merge_batch(steps, cap, s, scratch, attn, n_q, attn_merge_v2(), st);
        }
    } else if (g_ratio == 8 && dense) {
        launch_multi_g_decode<8, true>(q, pools, nullptr, steps, cap, s, scratch, attn, n_q, st);
    } else if (g_ratio == 8 && !dense) {
        launch_multi_g_decode<8, false>(q, pools, ids, steps, cap, s, scratch, attn, n_q, st);
    } else {
        launch_multi_g_decode<G, true>(q, pools, nullptr, steps, cap, s, scratch, attn, n_q, st);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool qsa_decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if (n_q > kQsaAttnMaxSlots) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_slots: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kv_mode(pools.p[0]);
    for (int64_t z = 0; z < n_q; ++z) {
        if (!pools.p[z].page_table) {
            std::fprintf(stderr, "qsa_decode_attn_slots: missing page table\n");
            std::exit(1);
        }
        if (attn_kv_mode(pools.p[z]) != kv_mode) return false;
        if (!split_posture_complete(pools.p[z])) return false;   // §590: a named split posture IS four planes
    }
    const bool lane_cell = lane_cell_attn();
    // only where qsa_decode_attn_batch runs attn_chunk_kernel; its other variants keep the per-query calls
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (!lane_cell && pre75_attn()) return false;
#endif
#if defined(STRATA_HIP_GFX906)
    static const bool query_swizzle = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    if (query_swizzle && !lane_cell && kv_mode == 1 && query_swizzle_gfx906_device()) return false;
#endif
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
#define STRATA_ATTN_SLOTS(M, LC) attn_chunk_slots_kernel<M, LC><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (lane_cell) {
        if (kv_mode == 5) STRATA_ATTN_SLOTS(5, true);
        else if (kv_mode == 4) STRATA_ATTN_SLOTS(4, true);
        else if (kv_mode == 3) STRATA_ATTN_SLOTS(3, true);
        else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, true);
        else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, true);
        else STRATA_ATTN_SLOTS(0, true);
    } else {
        if (kv_mode == 5) STRATA_ATTN_SLOTS(5, false);
        else if (kv_mode == 4) STRATA_ATTN_SLOTS(4, false);
        else if (kv_mode == 3) STRATA_ATTN_SLOTS(3, false);
        else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, false);
        else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, false);
        else STRATA_ATTN_SLOTS(0, false);
    }
#undef STRATA_ATTN_SLOTS
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_slots: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

void qsa_decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    const QsaAttnPools& pools = rows.p[0];
    if (rows.n != n_q || n_q > kAttnRowsMax || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 ||
        !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kv_mode(pools);
    if (!split_posture_complete(pools)) {   // §590: a named split posture IS four planes
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: incomplete split KV pools\n");
        std::exit(1);
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
    // The plain kernel is what qsa_decode_attn_batch runs unless one of its variants is on (lane-cell scoring, the
    // pre-sm_75 / gfx103x kernel, the gfx906 swizzle): there each row goes through that call, one launch per row.
    static const bool lane_cell_rows = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    bool per_row = lane_cell_rows;
#if defined(STRATA_ATTN_PRE75_BUILT)
    per_row = per_row || pre75_attn();
#endif
#if defined(STRATA_HIP_GFX906)
    per_row = true;
#endif
    if (per_row) {
        for (int64_t r = 0; r < n_q; ++r)
            qsa_decode_attn_batch(q + (size_t) r * s.n_head * HD, rows.p[r], ids + (size_t) r * cap,
                                  steps + (size_t) r * kStepCount, cap, s, scratch + (size_t) r * stride,
                                  attn + (size_t) r * s.n_head * HD, 1, stream);
        return;
    }
#define STRATA_ATTN_ROWS(M) attn_chunk_rows_kernel<M><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, \
        (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (kv_mode == 5) STRATA_ATTN_ROWS(5);
    else if (kv_mode == 4) STRATA_ATTN_ROWS(4);
    else if (kv_mode == 3) STRATA_ATTN_ROWS(3);
    else if (kv_mode == 2) STRATA_ATTN_ROWS(2);
    else if (kv_mode == 1) STRATA_ATTN_ROWS(1);
    else STRATA_ATTN_ROWS(0);
#undef STRATA_ATTN_ROWS
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    const int64_t chunks = (cap + CHUNK - 1) / CHUNK;
    return (uint64_t) chunks * (uint64_t) s.n_head * (HD + 2) + 64;
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !step ||
        !pools.page_table) {
        std::fprintf(stderr, "qsa_decode_attn: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kv_mode(pools);   // §590: modes 4 and 5 are the split postures, named not inferred
    if (kv_mode >= 4 ? !split_posture_complete(pools) : kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
                     : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                                     : (!pools.k_pool || !pools.v_pool)))) {
        std::fprintf(stderr, "qsa_decode_attn: incomplete KV pools\n");
        std::exit(1);
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv);
    cudaStream_t st = (cudaStream_t) stream;
#if !defined(__HIPCC__)
    if (kv_mode == 1 && attn_v3_on())
        attn_chunk_q8_v3_kernel<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                          scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else
#endif
    if (kv_mode == 5)
        STRATA_ATTN_CHUNK(5)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 4)
        STRATA_ATTN_CHUNK(4)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 3)
        STRATA_ATTN_CHUNK(3)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 2)
        STRATA_ATTN_CHUNK(2)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 1)
        STRATA_ATTN_CHUNK(1)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else
        STRATA_ATTN_CHUNK(0)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    if (tail_residual_active(pools)) {
        if (attn_merge_v2())
            attn_merge_tail_kernel<G, kMergeU, true><<<dim3((unsigned) s.n_head, 1u), HD, 0, st>>>(
                part_acc, part_m, part_l, n_chunks, q, pools, ids, step, (int) s.n_head_kv, (int) cap, scale, attn,
                0);
        else
            attn_merge_tail_kernel<G, kMergeU, false><<<dim3((unsigned) s.n_head, 1u), HD, 0, st>>>(
                part_acc, part_m, part_l, n_chunks, q, pools, ids, step, (int) s.n_head_kv, (int) cap, scale, attn,
                0);
    } else {
        launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, step, attn, 0, (unsigned) s.n_head, 1u, st);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

// qsa_merge_daily_parity: qsa_decode_attn_batch's two passes apart, the chunk kernel and the merge named by the
// arguments (never the environment), so the Daily's kernels and upstream's can be run on the same inputs and the
// outputs compared bit for bit.  The engine never calls these.
void qsa_decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk,
                                 void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        !q || !ids || !steps || !pools.page_table || (daily_chunk != 0 && daily_chunk != 1)) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, (cudaStream_t) stream, daily_chunk);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_merge_only(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch,
                                float* attn, int64_t n_q, int v2, void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        (v2 != 0 && v2 != 1) || !steps || !attn) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, v2, (cudaStream_t) stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_compute_page_moment(const void* k_base, const void* v_base,
                             const uint16_t* k_scale, const uint16_t* v_scale,
                             int kv_mode, int64_t slot_local, int64_t page_tokens,
                             int64_t native_granule, int64_t n_head_kv,
                             QsaHeadMoment* dst_moments, void* stream) {
    if (!k_base || !v_base || !dst_moments || slot_local < 0 ||
        page_tokens <= 0 || native_granule <= 0 || (page_tokens % native_granule) != 0 || n_head_kv <= 0 ||
        (kv_mode != 0 && kv_mode != 1 && kv_mode != 4 && kv_mode != 5) ||
        (kv_mode != 0 && (!k_scale || !v_scale))) {
        std::fprintf(stderr, "qsa_compute_page_moment: invalid arguments or missing buffers\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    qsa_compute_page_moment_kernel<<<dim3(1u, (unsigned) n_head_kv), HD, 0, st>>>(
        k_base, v_base, k_scale, v_scale, kv_mode, slot_local, (int) page_tokens, (int) native_granule,
        (int) n_head_kv, dst_moments);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_compute_page_moment: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_compute_page_moment_cpu(const uint8_t* packed_page, const int64_t comp_off[4],
                                 int kv_mode, int64_t page_tokens, int64_t native_granule,
                                 int64_t n_head_kv, QsaHeadMoment* dst_host) {
    if (!packed_page || !comp_off || !dst_host ||
        page_tokens <= 0 || native_granule <= 0 || (page_tokens % native_granule) != 0 || n_head_kv <= 0 ||
        (kv_mode != 0 && kv_mode != 1 && kv_mode != 4 && kv_mode != 5)) {
        return;
    }
    const uint8_t* k_raw = packed_page + comp_off[0];
    const uint8_t* v_raw = packed_page + comp_off[1];
    const uint16_t* k_scale = (kv_mode == 0) ? nullptr : reinterpret_cast<const uint16_t*>(packed_page + comp_off[2]);
    const uint16_t* v_scale = (kv_mode == 0) ? nullptr : reinterpret_cast<const uint16_t*>(packed_page + comp_off[3]);
    const uint16_t* k_f16 = (kv_mode == 0) ? reinterpret_cast<const uint16_t*>(k_raw) : nullptr;
    const uint16_t* v_f16 = (kv_mode == 0) ? reinterpret_cast<const uint16_t*>(v_raw) : nullptr;
    const int8_t* k_q = (kv_mode != 0) ? reinterpret_cast<const int8_t*>(k_raw) : nullptr;
    const int8_t* v_q = (kv_mode != 0) ? reinterpret_cast<const int8_t*>(v_raw) : nullptr;
    const float inv_n = 1.0f / (float) page_tokens;

    for (int64_t kvh = 0; kvh < n_head_kv; ++kvh) {
        float k_mean[HD] = {};
        float v_mean[HD] = {};
        for (int64_t t = 0; t < page_tokens; ++t) {
            const int64_t g = t / native_granule;
            const int64_t off = t % native_granule;
            const int64_t row = (g * n_head_kv + kvh) * native_granule + off;
            for (int d = 0; d < HD; ++d) {
                float kv_k = 0.0f;
                float kv_v = 0.0f;
                if (kv_mode == 0) {
                    kv_k = f16_to_f32_host(k_f16[row * HD + d]);
                    kv_v = f16_to_f32_host(v_f16[row * HD + d]);
                } else if (kv_mode == 1) {
                    const float ksc = f16_to_f32_host(k_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]);
                    const float vsc = f16_to_f32_host(v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]);
                    kv_k = (float) k_q[row * HD + d] * ksc;
                    kv_v = (float) v_q[row * HD + d] * vsc;
                } else if (kv_mode == 5) {
                    const float ksc = f16_to_f32_host(k_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]);
                    kv_k = (float) k_q[row * HD + d] * ksc;
                    kv_v = v1_q4_split_host(v_q, v_scale, row, d);
                } else if (kv_mode == 4) {
                    kv_k = v1_q4_split_host(k_q, k_scale, row, d);
                    kv_v = v1_q4_split_host(v_q, v_scale, row, d);
                }
                k_mean[d] += kv_k;
                v_mean[d] += kv_v;
            }
        }
        float k_amax = 0.0f;
        float v_amax = 0.0f;
        for (int d = 0; d < HD; ++d) {
            k_mean[d] *= inv_n;
            v_mean[d] *= inv_n;
            k_amax = std::max(k_amax, std::fabs(k_mean[d]));
            v_amax = std::max(v_amax, std::fabs(v_mean[d]));
        }
        const float k_sc = k_amax > 0.0f ? (k_amax / 127.0f) : 0.0f;
        const float v_sc = v_amax > 0.0f ? (v_amax / 127.0f) : 0.0f;
        QsaHeadMoment& m = dst_host[kvh];
        for (int d = 0; d < HD; ++d) {
            const long qk = k_sc > 0.0f ? std::max(-127L, std::min(127L, std::lrintf(k_mean[d] / k_sc))) : 0L;
            const long qv = v_sc > 0.0f ? std::max(-127L, std::min(127L, std::lrintf(v_mean[d] / v_sc))) : 0L;
            m.k_mu_q[d] = (int8_t) qk;
            m.v_bar_q[d] = (int8_t) qv;
        }
        m.k_scale = k_sc;
        m.v_scale = v_sc;
        m.n_tok = (uint16_t) page_tokens;
        m.pad0 = 0;
        m.pad1 = 0;
    }
}

}  // namespace strata::kernels
