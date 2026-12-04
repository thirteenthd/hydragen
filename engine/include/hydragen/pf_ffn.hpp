// engine/include/hydragen/pf_ffn.hpp - the bulk prompt pass's FFN helpers (M1b, ledger 324).
//
// The FP16 tensor-core expert route (gemm_iq_f16_grouped over the pass's contiguous expert-major ring) needs
// three small elementwise/addressing steps the shipped closure does not offer to this target:
//   * the SwiGLU that turns the gate/up product into the down product's FP16 input,
//   * the gather that lays a chunk's activations out in the plan's sorted entry order (the grouped GEMM
//     indexes activations by entry, not by token),
//   * the scatter that returns the down product to the pass's token-major parts rows the shipped combine reads.
// The first is a port; the reference stays read-only and off this link line, and is named at its lines below.
#ifndef HYDRAGEN_PF_FFN_HPP
#define HYDRAGEN_PF_FFN_HPP

#include <cuda_runtime.h>
#include <cstdint>

namespace hydragen {
namespace v2ffn {

/// Ported from `strata::prefill::swiglu_split_f16`: the kernel is engine/src/prefill/kernels.cu:2311-2320 and
/// its launcher :3279-3283, both read-only here (strata_engine is never on this link line).  `gu` is
/// rows x 2*n_ff FP32 - gate in 0..n_ff and up in n_ff..2n_ff, or interleaved when the pack's gate/up rows
/// alternate - and `h16` is rows x n_ff FP16, saturated through the same funnel the reference uses.
void swiglu_split_f16(const float* gu, uint16_t* h16, int64_t rows, int n_ff, bool interleaved, cudaStream_t s);

/// dst row r = the FP16 image of src row `tok[r]` (`width` FP32).  Requires width % 4 == 0.
void gather_f16_rows(const float* src, const int32_t* tok, uint16_t* dst, int64_t rows, int width, cudaStream_t s);

/// dst row `dst_row[r]` = src row r (`width` FP32).  Requires width % 4 == 0.
void scatter_f32_rows(const float* src, const int32_t* dst_row, float* dst, int64_t rows, int width, cudaStream_t s);

}  // namespace v2ffn
}  // namespace hydragen

#endif  // HYDRAGEN_PF_FFN_HPP
