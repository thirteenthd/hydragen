// src/prefill/moe_fused_iq_down_ext.cuh - modular down-projection extension predicates for
// strata::prefill::fused / fused_q36 (Track M: model/quant-specific kernel extension).
//
// Backend-neutral pure C++ header: no CUDA, HIP, or SYCL intrinsics and no runtime header includes,
// so it stays safe when included from moe_fused_iq.cu (including the fused_q36 rename compile) and
// does not pull device headers into any host or SYCL translation unit.
//
// Scope: IQ3_S down-projection eligibility on geometries whose down K dimension is a whole multiple
// of the 256-value super-block (e.g. n_ff = 512 in the Qwen3.6 copy; Flash-Next's n_ff = 640 is
// excluded at compile time because 640 % 256 != 0).  Opt-in via STRATA_PF_FUSED_IQ3S_DOWN=1 so the
// default path remains byte-identical.
#pragma once

#include <cstdlib>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_DOWN_EXT_HD __host__ __device__
#else
#define STRATA_DOWN_EXT_HD
#endif

namespace strata::prefill::down_ext {

/// True when a down-projection row of 256-value super-blocks (such as IQ3_S) fits evenly along K.
STRATA_DOWN_EXT_HD constexpr bool iq3s_down_geom_ok(int d_rows_k) {
    return d_rows_k > 0 && (d_rows_k % 256) == 0;
}

/// True when native_kernel / native_w11_kernel should treat WT as a 256-value super-block walk on
/// the down-projection side (matching GU256 / KQD256).
STRATA_DOWN_EXT_HD constexpr bool is_iq3s_down_gu256(int wt, int iq3s_type, int d_rows_k) {
    return wt == iq3s_type && iq3s_down_geom_ok(d_rows_k);
}

/// Gate/up compatibility for an IQ3_S down projection.  IQ3_S down reads natural-order int8 H and
/// requires no code sums (has_min == false), so i-quant and K-quant gate/up layers qualify, while
/// Q2_0, Q8_0, Q6_K, NVFP4, and trellis pairs keep their dedicated pairing rules.
STRATA_DOWN_EXT_HD constexpr bool iq3s_down_gu_ok(int gu_type, int q20_type, int q80_type, int q6k_type,
                                                  int nvfp4_type, bool is_tq_gu) {
    return gu_type != q20_type && gu_type != q80_type && gu_type != q6k_type &&
           gu_type != nvfp4_type && !is_tq_gu;
}

/// True when (gu_type, d_type) is an eligible IQ3_S down-projection pair for geometry d_rows_k.
STRATA_DOWN_EXT_HD constexpr bool is_iq3s_down_pair(int gu_type, int d_type, int iq3s_type, int d_rows_k,
                                                    int q20_type, int q80_type, int q6k_type, int nvfp4_type,
                                                    bool is_tq_gu) {
    return d_type == iq3s_type && iq3s_down_geom_ok(d_rows_k) &&
           iq3s_down_gu_ok(gu_type, q20_type, q80_type, q6k_type, nvfp4_type, is_tq_gu);
}

/// Opt-in capability gate: STRATA_PF_FUSED_IQ3S_DOWN=1.  Default OFF preserves prior behavior.
inline bool iq3s_down_env_requested() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_IQ3S_DOWN");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

}  // namespace strata::prefill::down_ext

#undef STRATA_DOWN_EXT_HD
