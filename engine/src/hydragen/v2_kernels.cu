// engine/src/hydragen/v2_kernels.cu - see v2_kernels.hpp.  Pure addressing and packing; the model math stays
// in the shipped kernels.
#include "hydragen/v2_kernels.hpp"

namespace hydragen {
namespace v2k {

namespace {

__global__ void idx_gather_kernel(const uint16_t* __restrict__ arena, const int32_t* __restrict__ page_table,
                                  uint16_t* __restrict__ dense, int n_bid, int idx_dim, int rows_per_page) {
    const int b = blockIdx.x;
    if (b >= n_bid) return;
    const int32_t slot = page_table[b / rows_per_page];
    uint16_t* dst = dense + (int64_t) b * idx_dim;
    if (slot < 0) {                                  // an absent page reads as zeros, like the KV path
        for (int i = threadIdx.x; i < idx_dim; i += blockDim.x) dst[i] = 0;
        return;
    }
    const uint16_t* src = arena + ((int64_t) slot * rows_per_page + (b % rows_per_page)) * idx_dim;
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

}  // namespace

bool idx_gather_f16(const uint16_t* arena, const int32_t* page_table, uint16_t* dense,
                    int n_bid, int idx_dim, int rows_per_page, cudaStream_t s) {
    if (n_bid <= 0) return true;
    idx_gather_kernel<<<n_bid, 128, 0, s>>>(arena, page_table, dense, n_bid, idx_dim, rows_per_page);
    return cudaGetLastError() == cudaSuccess;
}

bool idx_scatter_f16(const uint16_t* dense, uint16_t* arena, const int32_t* page_table,
                     int b, int idx_dim, int rows_per_page, cudaStream_t s) {
    idx_scatter_kernel<<<1, 128, 0, s>>>(dense, arena, page_table, b, idx_dim, rows_per_page);
    return cudaGetLastError() == cudaSuccess;
}

bool cvt_bf16_to_f32(const uint16_t* in, float* out, size_t n, cudaStream_t s) {
    bf16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(in, out, n);
    return cudaGetLastError() == cudaSuccess;
}

bool cvt_f32_to_bf16(const float* in, uint16_t* out, size_t n, cudaStream_t s) {
    f32_to_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(in, out, n);
    return cudaGetLastError() == cudaSuccess;
}

// §333: the device-side hit-plan resolver.  See the HitPlan contract in the header.  One block, one pass: the
// resident flags go to shared memory, thread 0 does the (at most cap-wide) prefix sum, then every thread writes
// its own group's arrays.  No atomics, so the plan is a deterministic function of ids + residency - the host
// re-derives the same miss list from its own copy of the same two tables and the two must agree entry for entry.
constexpr int kHitPlanMax = 512;   // cap = kWindowMaxT * top-k (16 * 10 = 160 today), with headroom

__global__ void resolve_hit_plan_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ res_row,
                                        const int n_expert, const int n_slots, const int n_entries, const int K,
                                        const unsigned long long cache_base, const unsigned long long blob_bytes,
                                        const unsigned long long* __restrict__ slot_off,
                                        int32_t* __restrict__ counts, int32_t* __restrict__ start,
                                        int32_t* __restrict__ dst, int32_t* __restrict__ tok,
                                        unsigned long long* __restrict__ ptr, int32_t* __restrict__ miss) {
    __shared__ int s_res[kHitPlanMax];
    __shared__ int s_pref[kHitPlanMax + 1];
    const int t = (int) threadIdx.x;
    int slot = -1;
    if (t < n_entries) {
        const int e = ids[t];
        if (e >= 0 && e < n_expert) {
            const int sl = res_row[e];
            if (sl >= 0 && sl < n_slots) slot = sl;
        }
        s_res[t] = (slot >= 0) ? 1 : 0;
    }
    __syncthreads();
    if (t == 0) {
        int pref = 0;
        for (int i = 0; i < n_entries; ++i) { s_pref[i] = pref; if (s_res[i]) ++pref; }
        s_pref[n_entries] = pref;
        counts[0] = n_entries;   // one group per routed entry; a miss's group is empty and the kernel skips it
        counts[1] = pref;        // the entries those groups actually cover
        counts[2] = 0;           // the device plan never streams over PCIe: a miss stays on the host path
        counts[3] = 0;
        miss[0] = n_entries - pref;
    }
    __syncthreads();
    if (t < n_entries) {
        start[t] = s_pref[t];    // an empty group's start equals the next group's, which is what makes it empty
        if (s_res[t]) {
            const int sl = res_row[ids[t]];
            dst[s_pref[t]] = t;
            tok[s_pref[t]] = t / K;
            ptr[t] = cache_base + (slot_off ? slot_off[sl] : (unsigned long long) sl * blob_bytes);
        } else {
            miss[1 + (t - s_pref[t])] = t;   // the miss entries, in entry order
        }
    } else if (t == n_entries) {
        start[t] = s_pref[n_entries];        // the CSR terminator
    }
}

bool resolve_hit_plan(const HitPlan& p, cudaStream_t s) {
    if (!p.ids || !p.res_row || !p.counts || !p.start || !p.dst || !p.tok || !p.ptr || !p.miss) return false;
    if (p.K <= 0 || p.n_expert <= 0 || p.n_slots <= 0) return false;
    if (p.cap <= 0 || p.cap > kHitPlanMax || p.n_entries < 0 || p.n_entries > p.cap) return false;
    if (p.n_entries == 0) {   // an empty window is legal: an empty plan, and no expert work at all
        p.counts[0] = p.counts[1] = p.counts[2] = p.counts[3] = 0;
        p.miss[0] = 0;
        return true;
    }
    resolve_hit_plan_kernel<<<1, (unsigned) (p.cap + 1), 0, s>>>(
        p.ids, p.res_row, p.n_expert, p.n_slots, p.n_entries, p.K, p.cache_base, p.blob_bytes, p.slot_off,
        p.counts, p.start, p.dst, p.tok, p.ptr, p.miss);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace v2k
}  // namespace hydragen
