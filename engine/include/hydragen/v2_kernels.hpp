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
bool idx_gather_f16(const uint16_t* arena, const int32_t* page_table, uint16_t* dense,
                    int n_bid, int idx_dim, int rows_per_page, cudaStream_t s);

/// Scatter the one newly sealed indexer row (index `b`) from the dense window back to its paged slot.
bool idx_scatter_f16(const uint16_t* dense, uint16_t* arena, const int32_t* page_table,
                     int b, int idx_dim, int rows_per_page, cudaStream_t s);

/// BF16 -> FP32 (the GDN state entering the kernels).
bool cvt_bf16_to_f32(const uint16_t* in, float* out, size_t n, cudaStream_t s);

/// FP32 -> BF16, round-to-nearest-even (the GDN state leaving the kernels).
bool cvt_f32_to_bf16(const float* in, uint16_t* out, size_t n, cudaStream_t s);

}  // namespace v2k
}  // namespace hydragen
