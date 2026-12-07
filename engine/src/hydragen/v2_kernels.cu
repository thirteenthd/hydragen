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

bool idx_scatter_batch_f16(const uint16_t* dense, uint16_t* arena, const int32_t* page_table,
                           int b_first, int n_b, int idx_dim, int rows_per_page, cudaStream_t s) {
    if (n_b <= 0) return true;
    idx_scatter_batch_kernel<<<(unsigned) n_b, 128, 0, s>>>(dense, arena, page_table, b_first, n_b,
                                                            idx_dim, rows_per_page);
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

}  // namespace v2k
}  // namespace hydragen
