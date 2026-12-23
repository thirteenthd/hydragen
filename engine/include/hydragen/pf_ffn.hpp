// engine/include/hydragen/pf_ffn.hpp - the bulk prompt pass's elementwise, HC, GDN, and FFN helpers (M1b, §324/§326).
//
// All kernels here are v2-native (zero strata_engine link): elementwise/addressing and chunk-wide HC/GDN
// helpers matching the read-only reference math in engine/src/prefill/kernels.cu.
#ifndef HYDRAGEN_PF_FFN_HPP
#define HYDRAGEN_PF_FFN_HPP

#include <cuda_runtime.h>
#include <cstdint>

namespace hydragen {
namespace v2ffn {

/// Ported from `strata::prefill::swiglu_split_f16`: `gu` is rows x 2*n_ff FP32 (gate 0..n_ff, up n_ff..2*n_ff,
/// or interleaved), `h16` is rows x n_ff FP16 saturated to [-65504, 65504].
void swiglu_split_f16(const float* gu, uint16_t* h16, int64_t rows, int n_ff, bool interleaved, cudaStream_t s);

/// Ported from `strata::prefill::swiglu_pair`: `g` and `u` are rows x n_ff FP32, `h16` is rows x n_ff FP16.
void swiglu_pair_f16(const float* g, const float* u, uint16_t* h16, int64_t rows, int n_ff, cudaStream_t s);

/// In-place scale of shared expert output: `y[t, d] *= sigmoid(g[t])` for t in 0..rows-1, d in 0..n_embd-1.
void shared_gate_scale(float* y, const float* g, int64_t rows, int n_embd, cudaStream_t s);

/// dst row r = the FP16 image of src row `tok[r]` (`width` FP32).  Requires width % 4 == 0.
void gather_f16_rows(const float* src, const int32_t* tok, uint16_t* dst, int64_t rows, int width, cudaStream_t s);

/// dst row `dst_row[r]` = src row r (`width` FP32).  Requires width % 4 == 0.
void scatter_f32_rows(const float* src, const int32_t* dst_row, float* dst, int64_t rows, int width, cudaStream_t s);

// ---- Full-chunk hyper-connection helpers (§326; reference: engine/src/prefill/kernels.cu) ----

/// Optional in-place `R += bo_prev * 2*sigmoid(inj_prev / hc)` (when `apply`), followed by per-stream RMS scale
/// `rs[t*hc + c]` and normalized BF16 image `xn16[t*hc*n_embd + c*n_embd + d]`.
void hc_write_norm_bf16(float* R, const float* bo_prev, const float* inj_prev, bool apply,
                        const float* w_norm, float eps, float* rs_out, uint16_t* xn16,
                        int64_t rows, int n_embd, int hc, cudaStream_t s);

/// `lo16[i] = bf16(silu(lo[i] / hc))` for `i in 0..n-1`.
void hc_silu_bf16(const float* lo, uint16_t* lo16, int64_t n, int hc, cudaStream_t s);

/// `mixed[t, d] = (1/hc) * sum_c (R[t, c, d] * rs[t, c] * w_norm[c, d]) * sigmoid(gated[t, c, d])`.
void hc_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated,
              float* mixed, int64_t rows, int n_embd, int hc, cudaStream_t s);

// ---- Full-chunk GDN helpers (§326; reference: engine/src/prefill/kernels.cu) ----

/// `gate[t, h] = softplus(ab[t, 2*hv + h] + dt[h]) * ssm_a[h]`, `beta[t, h] = sigmoid(ab[t, 2*hv + hv + h])`.
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta,
               int64_t rows, int hv, cudaStream_t s);

/// Tiled 4-tap causal conv + SiLU + L2 norm over the first `2*hk` heads (state_size = 128), plus conv history
/// update `hist[c*3 + 0..2]` at the end of the chunk.
void gdn_conv_l2(float* hist, const float* qkv, const float* conv_w, float* h,
                 int64_t rows, int channels, int hk, float eps, cudaStream_t s);

/// Software-pipelined column-split GDN recurrence (`state_size = 128`), holding state in registers across all
/// `rows` tokens of the block and writing unnormalized output `oc_out[rows, hv * 128]`.
void gdn_rec_cols_pipe(float* state, const float* h, const float* gate, const float* beta,
                       float* oc_out, int64_t rows, int channels, int hk, int hv, cudaStream_t s);

/// Per-head RMS norm + gamma + gate(z), writing FP16 directly to `y16[rows, hv * 128]`.
/// `silu_gate == false` uses sigmoid(z) (qwen4exp); `silu_gate == true` uses SiLU(z) (qwen35moe).
void gdn_out_norm_f16(const float* z, const float* gamma, float eps, const float* y, uint16_t* y16,
                      int64_t rows, int hv, cudaStream_t s, bool silu_gate = false);

}  // namespace v2ffn
}  // namespace hydragen

#endif  // HYDRAGEN_PF_FFN_HPP
