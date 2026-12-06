// engine/src/hydragen/v2_kernels.cu - see v2_kernels.hpp.  Pure addressing and packing; the model math stays
// in the shipped kernels.
#include "hydragen/v2_kernels.hpp"

#include <cstdio>   // the launch wrappers below name the CUDA error they are swallowing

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
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) fprintf(stderr, "v2 cvt_bf16_to_f32 launch: %s\n", cudaGetErrorString(e));
    return e == cudaSuccess;
}

bool cvt_f32_to_bf16(const float* in, uint16_t* out, size_t n, cudaStream_t s) {
    f32_to_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(in, out, n);
    return cudaGetLastError() == cudaSuccess;
}

// §333: the device-side hit-plan resolver.  See the HitPlan contract in the header.  One block, one pass: the
// The plan is built by grouping entries by EXPERT, the way the host pool does it: the expert ids are small
// (512 today), so a counting sort in shared memory is a few hundred shared ops and gives the grouped kernel
// one group per DISTINCT resident expert with that expert's entries contiguous.  Grouping one-entry-per-
// routed-entry instead would be simpler and correct, but two tokens routed to the same expert would decode
// that expert's weights twice - a real cost at T=4 and above, where the sharing exists.
// The whole CSR build runs in thread 0: at cap 160 entries it is a microsecond of issue, it needs no atomics,
// and the plan is then a deterministic function of ids + residency, entry for entry.  The host re-derives the
// same miss list from its own copy of the same two tables and the two must agree.
constexpr int kHitPlanMax = 512;   // cap = kWindowMaxT * top-k (16 * 10 = 160 today), with headroom
constexpr int kHitPlanExperts = 1024;   // the counting sort's expert domain (Qwen3.6: 512)

__global__ void resolve_hit_plan_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ res_row,
                                        const int n_expert, const int n_slots, const int n_entries, const int K,
                                        const unsigned long long cache_base, const unsigned long long blob_bytes,
                                        const unsigned long long* __restrict__ slot_off,
                                        int32_t* __restrict__ counts, int32_t* __restrict__ start,
                                        int32_t* __restrict__ dst, int32_t* __restrict__ tok,
                                        unsigned long long* __restrict__ ptr, int32_t* __restrict__ miss) {
    __shared__ int s_exp[kHitPlanMax];        // this entry's expert id, or -1 when out of range
    __shared__ int s_slot[kHitPlanMax];       // its resident slot, or -1 when the row is not in VRAM
    __shared__ int s_cnt[kHitPlanExperts];    // entries per expert, then the write cursor
    __shared__ int s_off[kHitPlanExperts];    // where each expert's entries start in the entry arrays
    __shared__ int s_grp[kHitPlanExperts];    // expert -> group index, or -1 when it has no entries
    const int t = (int) threadIdx.x;
    if (t < n_entries) {
        int e = ids[t], sl = -1;
        if (e >= 0 && e < n_expert) {
            const int r = res_row[e];
            if (r >= 0 && r < n_slots) sl = r;
        }
        s_exp[t] = e;
        s_slot[t] = sl;
    }
    __syncthreads();
    if (t != 0) return;
    // The block is cap+1 threads wide and the expert domain is wider than that, so the histogram's counters are
    // zeroed here, in the one thread that reads them - a parallel zero would leave s_cnt[n_expert > blockDim]
    // uninitialised and hand the grouped kernel a plan built from garbage counts.
    for (int x = 0; x < n_expert; ++x) s_cnt[x] = 0;
    for (int i = 0; i < n_entries; ++i)
        if (s_slot[i] >= 0) ++s_cnt[s_exp[i]];
    int groups = 0, entries = 0;
    for (int x = 0; x < n_expert; ++x) {
        s_grp[x] = (s_cnt[x] > 0) ? groups++ : -1;
        s_off[x] = entries;
        entries += s_cnt[x];
    }
    counts[0] = groups;   // one group per DISTINCT resident expert, exactly as the host pool plans it
    counts[1] = entries;  // the entries those groups cover
    counts[2] = 0;        // the device plan never streams over PCIe: a miss stays on the host path
    counts[3] = 0;
    for (int x = 0, g = 0; x < n_expert; ++x)
        if (s_grp[x] >= 0) start[g++] = s_off[x];
    start[groups] = entries;   // the CSR terminator the grouped kernel reads as group `groups`' start
    for (int x = 0; x < n_expert; ++x) s_cnt[x] = s_off[x];   // reuse the counts as fill cursors
    int nmiss = 0;
    for (int i = 0; i < n_entries; ++i) {
        if (s_slot[i] < 0) { miss[1 + nmiss++] = i; continue; }   // the miss entries, in entry order
        const int ex = s_exp[i], q = s_cnt[ex]++;
        dst[q] = i;
        tok[q] = i / K;
        ptr[s_grp[ex]] = cache_base + (slot_off ? (unsigned long long) slot_off[s_slot[i]]
                                                : (unsigned long long) s_slot[i] * blob_bytes);
    }
    miss[0] = nmiss;
}

bool resolve_hit_plan(const HitPlan& p, cudaStream_t s) {
    if (!p.ids || !p.res_row || !p.counts || !p.start || !p.dst || !p.tok || !p.ptr || !p.miss) return false;
    if (p.K <= 0 || p.n_expert <= 0 || p.n_expert > kHitPlanExperts || p.n_slots <= 0) return false;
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
