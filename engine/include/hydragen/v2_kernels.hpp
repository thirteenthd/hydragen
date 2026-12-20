// engine/include/hydragen/v2_kernels.hpp - the three small addressing kernels the composition needs.
//
// These are NOT new model math: they move bytes.  (1) The indexer gather/scatter implements the co-paged
// indexer plan the prior worker priced (§308): the paged arena holds one FP16 indexer row per idx_block cells
// inside each page; `qsa_index_step` wants a dense per-stream window; the gather copies the sealed rows into
// the window before the layer and the scatter writes the newly sealed row back.  (2/3) The BF16 GDN state
// toggle (§308) stores the recurrent state as BF16 in the StreamStatePool and runs the GDN kernels in FP32;
// the conversion is a round-to-nearest BF16 pack/unpack, no arithmetic beyond that.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace hydragen {
namespace v2k {

/// Gather `n_bid` sealed indexer rows from one layer's paged indexer arena into the dense per-stream window.
/// Row b lives in page `page_table[b / rows_per_page]` (slot id; -1: absent -> the row stays zero), at
/// `arena + slot * rows_per_page * idx_dim + (b % rows_per_page) * idx_dim` (FP16 halves).
/// §353 M2-B BasinKV: `host_arena` (null by default, i.e. every shipped call) is that layer's mapped-pinned
/// Idx arena; an entry <= -2 names host slot h = -(entry + 2) and reads
/// `host_arena + h * rows_per_page * idx_dim + (b % rows_per_page) * idx_dim`.
bool idx_gather_f16(const uint16_t* arena, const int32_t* page_table, uint16_t* dense,
                    int n_bid, int idx_dim, int rows_per_page, cudaStream_t s,
                    const uint16_t* host_arena = nullptr,
                    unsigned long long* host_hits = nullptr);

/// Scatter the one newly sealed indexer row (index `b`) from the dense window back to its paged slot.
bool idx_scatter_f16(const uint16_t* dense, uint16_t* arena, const int32_t* page_table,
                     int b, int idx_dim, int rows_per_page, cudaStream_t s);

/// BF16 -> FP32 (the GDN state entering the kernels).
bool cvt_bf16_to_f32(const uint16_t* in, float* out, size_t n, cudaStream_t s);

/// FP32 -> BF16, round-to-nearest-even (the GDN state leaving the kernels).
bool cvt_f32_to_bf16(const float* in, uint16_t* out, size_t n, cudaStream_t s);

/// §541 M9-A ITEM 3 (A-P2.3): one read of `in`, both images written.  The shipped GDN tile path calls
/// sk::f32_to_f16_bulk and sk::f32_to_bf16_bulk back to back, so the nb x n_embd f32 block crosses the L2/L1
/// boundary twice (16 MiB per 2,048-row tile at n_embd 2,048).  The rounding is strata's by construction: both
/// halves come from f16_from_f32 / bf16_from_f32 in strata/kernels/{f16,bf16}_bits.hpp, the very functions
/// strata's to_f16_kernel / to_bf16_kernel call, so the fused cast is bit-identical to the two shipped calls.
bool f32_to_f16_bf16_bulk(const float* in, uint16_t* f16_out, uint16_t* bf16_out, size_t n, cudaStream_t s);

/// §346 M4-4A: deterministic 2-stage GPU Top-64 for each of `ne` logit rows (row r at `logits + r * n_vocab`).
/// Stage 1: kTopkBlocksPerRow blocks per row reduce their chunk to an exact local top-64 in `scratch_val` /
/// `scratch_id` (device, ne x kTopkBlocksPerRow x 64 each).  Stage 2: one block per row merges the 32 x 64
/// candidates into the final top-64 and writes it to `out_val` / `out_id` (mapped pinned host, ne x 64 each).
/// The order is EXACTLY the serve.cpp sample_row law: sorted DESCENDING by value, ties broken strictly by
/// SMALLER id (the strict > at the argmax scan and at the top-k boundary keep the smallest id), so the greedy
/// top-1 and any top-k <= 64 draw are bit-identical to the CPU sampler.  NaN never displaces a finite value:
/// NaN entries are dropped, and a row with fewer than 64 non-NaN values pads the tail with val -inf, id -1.
bool logits_topk64_rows(const float* logits, int ne, int64_t n_vocab,
                        float* scratch_val, int32_t* scratch_id,
                        float* out_val, int32_t* out_id, cudaStream_t s);

constexpr int kTopk = 64;               ///< the fixed top-k (the CPU sampler's own cap)
constexpr int kTopkBlocksPerRow = 32;   ///< stage-1 blocks per row

}  // namespace v2k
}  // namespace hydragen
