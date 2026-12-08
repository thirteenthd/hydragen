// engine/src/hydragen/pf_ffn.cu - see pf_ffn.hpp.  The bulk prompt pass's v2-native elementwise, HC, GDN,
// and FFN addressing kernels (§324/§326).
#include "hydragen/pf_ffn.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace hydragen {
namespace v2ffn {
namespace {

constexpr int PF_BLOCK = 256;
constexpr int GDN_S = 128;
constexpr int GDN_RG = 4;
constexpr int GDN_RPG = GDN_S / GDN_RG;   // 32
constexpr int GDN_CB = 32;
constexpr int GDN_NCB = GDN_S / GDN_CB;   // 4

__device__ __forceinline__ float pf_sigm(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

/// Clamp to the FP16 range and let a NaN through, so an overflow becomes the largest finite half rather than inf.
__device__ __forceinline__ uint16_t pf_hf_sat(float f) {
    return __half_as_ushort(__float2half_rn(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f)));
}

__device__ __forceinline__ uint16_t pf_bf16(float f) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}

__device__ __forceinline__ float pf_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float pf_block_sum(float v, float* sh) {
    v = pf_warp_sum(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    const int nw = blockDim.x >> 5;
    float s = threadIdx.x < nw ? sh[threadIdx.x] : 0.0f;
    if (threadIdx.x < 32) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (threadIdx.x == 0) sh[0] = s;
    }
    __syncthreads();
    return sh[0];
}

// ---- FFN elementwise & addressing ----

__global__ void swiglu_split_f16_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16,
                                        int64_t rows, int n_ff, bool interleaved) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_ff) return;
    const int64_t r = i / n_ff, k = i % n_ff;
    const float* row = gu + r * 2 * n_ff;
    const float g = interleaved ? row[2 * k] : row[k], u = interleaved ? row[2 * k + 1] : row[n_ff + k];
    h16[i] = pf_hf_sat(g / (1.0f + __expf(-g)) * u);
}

__global__ void swiglu_pair_f16_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                       uint16_t* __restrict__ h16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = g[i];
    h16[i] = pf_hf_sat(a / (1.0f + __expf(-a)) * u[i]);
}

__global__ void shared_gate_scale_kernel(float* __restrict__ y, const float* __restrict__ g,
                                         int64_t rows, int n_embd) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_embd) return;
    const int64_t t = i / n_embd;
    y[i] *= pf_sigm(g[t]);
}

__global__ void gather_f16_rows_kernel(const float* __restrict__ src, const int32_t* __restrict__ tok,
                                       uint16_t* __restrict__ dst, int64_t rows, int per) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * per) return;
    const int64_t r = i / per, j = i % per;
    const float4 v = reinterpret_cast<const float4*>(src)[(int64_t) tok[r] * per + j];
    uint16_t* d = dst + (i << 2);
    d[0] = pf_hf_sat(v.x); d[1] = pf_hf_sat(v.y); d[2] = pf_hf_sat(v.z); d[3] = pf_hf_sat(v.w);
}

__global__ void scatter_f32_rows_kernel(const float* __restrict__ src, const int32_t* __restrict__ dst_row,
                                        float* __restrict__ dst, int64_t rows, int per) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * per) return;
    const int64_t r = i / per, j = i % per;
    reinterpret_cast<float4*>(dst)[(int64_t) dst_row[r] * per + j] =
        reinterpret_cast<const float4*>(src)[r * per + j];
}

// §334-C1 Step 3: the fused arm's combine.  fused::group() groups the layer's rows on the GPU and hands back
// slot[pair] = the row of dm that pair's product landed on, so the pair-major `parts` rows the shipped combine
// already reads are a gather, not a scatter: parts[p] = dm[slot[p]].  (The wave loop's plan knows each row's pair
// index directly; the zero-host-sync grouping does not, and building the inverse map on the GPU would cost a pass.)
__global__ void gather_f32_rows_kernel(const float* __restrict__ src, const int32_t* __restrict__ src_row,
                                       float* __restrict__ dst, int64_t rows, int per) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * per) return;
    const int64_t r = i / per, j = i % per;
    reinterpret_cast<float4*>(dst)[i] =
        reinterpret_cast<const float4*>(src)[(int64_t) src_row[r] * per + j];
}

// ---- Hyper-connection kernels (ported from engine/src/prefill/kernels.cu) ----

__global__ void __launch_bounds__(PF_BLOCK)
hc_write_norm_bf16_kernel(float* __restrict__ R, const float* __restrict__ bo_prev,
                          const float* __restrict__ inj_prev, bool apply,
                          const float* __restrict__ w_norm, float eps,
                          float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                          int n_embd, int hc) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;          // t * hc + c
    const int64_t t = row / hc;
    const int c = (int) (row % hc);
    float* r = R + row * n_embd;
    const float* wn = w_norm + (int64_t) c * n_embd;
    uint16_t* xo = xn16 + row * n_embd;
    float ss = 0.0f;
    if (apply) {
        const float* bo = bo_prev + t * n_embd;
        const float sc = 2.0f * pf_sigm(inj_prev[row] / (float) hc);
        for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
            const float v = fmaf(bo[d], sc, r[d]);
            r[d] = v;
            ss += v * v;
        }
    } else {
        for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
            const float v = r[d];
            ss += v * v;
        }
    }
    const float rs = rsqrtf(pf_block_sum(ss, sh) / (float) n_embd + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
        const float v = r[d] * rs * wn[d];
        xo[d] = pf_bf16(v);
    }
}

__global__ void hc_silu_bf16_kernel(const float* __restrict__ lo, uint16_t* __restrict__ lo16,
                                    int64_t n, float inv_hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = lo[i] * inv_hc;
    lo16[i] = pf_bf16(x / (1.0f + __expf(-x)));
}

__global__ void hc_mix_r_kernel(const float* __restrict__ R, const float* __restrict__ rs,
                                const float* __restrict__ w_norm, const float* __restrict__ gated,
                                float* __restrict__ mixed, int64_t rows, int n_embd, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_embd) return;
    const int64_t t = i / n_embd;
    const int d = (int) (i % n_embd);
    const int64_t D = (int64_t) hc * n_embd;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const int64_t j = t * D + (int64_t) c * n_embd + d;
        const float x = R[j] * rs[t * hc + c] * w_norm[(int64_t) c * n_embd + d];
        s = fmaf(x, pf_sigm(gated[j]), s);
    }
    mixed[i] = s / (float) hc;
}

// ---- GDN kernels (ported from engine/src/prefill/kernels.cu) ----

__global__ void gdn_gates_kernel(const float* __restrict__ ab, const float* __restrict__ dt,
                                 const float* __restrict__ ssm_a, float* __restrict__ gate,
                                 float* __restrict__ beta, int64_t rows, int hv) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * hv) return;
    const int64_t t = i / hv;
    const int h = (int) (i % hv);
    const float v = ab[t * 2 * hv + h] + dt[h];
    gate[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta[i] = pf_sigm(ab[t * 2 * hv + hv + h]);
}

constexpr int CONVW_TOK = 32;
__global__ void __launch_bounds__(128)
gdn_conv_w_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                  const float* __restrict__ w, float* __restrict__ h,
                  int64_t T, int C, int hk, float eps) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t tb = ((int64_t) blockIdx.y * 4 + warp) * CONVW_TOK;
    if (tb >= T) return;
    const int64_t te = tb + CONVW_TOK < T ? tb + CONVW_TOK : T;
    const int c0 = blockIdx.x * 128 + lane * 4;
    const bool norm = (int) blockIdx.x < 2 * hk;
    float wr[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) wr[i][k] = w[(c0 + i) * 4 + k];
    auto input = [&](int64_t t) -> float4 {
        if (t >= 0) return *reinterpret_cast<const float4*>(qkv + t * C + c0);
        return make_float4(hist[(c0 + 0) * 3 + (int) (t + 3)], hist[(c0 + 1) * 3 + (int) (t + 3)],
                           hist[(c0 + 2) * 3 + (int) (t + 3)], hist[(c0 + 3) * 3 + (int) (t + 3)]);
    };
    float4 p0 = input(tb - 3), p1 = input(tb - 2), p2 = input(tb - 1);
#pragma unroll 4
    for (int64_t t = tb; t < te; ++t) {
        const float4 x = *reinterpret_cast<const float4*>(qkv + t * C + c0);
        const float xv[4] = {x.x, x.y, x.z, x.w}, a0[4] = {p0.x, p0.y, p0.z, p0.w},
                    a1[4] = {p1.x, p1.y, p1.z, p1.w}, a2[4] = {p2.x, p2.y, p2.z, p2.w};
        float o[4];
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float s = a0[i] * wr[i][0] + a1[i] * wr[i][1] + a2[i] * wr[i][2] + xv[i] * wr[i][3];
            o[i] = s / (1.0f + __expf(-s));
            sq = fmaf(o[i], o[i], sq);
        }
        if (norm) {
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
            const float rn = rsqrtf(sq + eps);
#pragma unroll
            for (int i = 0; i < 4; ++i) o[i] *= rn;
        }
        *reinterpret_cast<float4*>(h + t * C + c0) = make_float4(o[0], o[1], o[2], o[3]);
        p0 = p1; p1 = p2; p2 = x;
    }
}

__global__ void gdn_conv_hist_kernel(float* __restrict__ hist, const float* __restrict__ qkv,
                                     int64_t T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3] = v[0]; hist[c * 3 + 1] = v[1]; hist[c * 3 + 2] = v[2];
}

__global__ void __launch_bounds__(GDN_CB * GDN_RG)
gdn_rec_cols_pipe_kernel(float* __restrict__ state, const float* __restrict__ h,
                         const float* __restrict__ gate, const float* __restrict__ beta,
                         float* __restrict__ oc_out, int64_t T, int C, int HK, int HV) {
    constexpr int NT = GDN_CB * GDN_RG, LPT = GDN_S / NT;   // 128 threads, LPT = 1
    __shared__ float sk[GDN_S], sq[GDN_S], red[GDN_RG][GDN_CB];
    const int head = blockIdx.x / GDN_NCB, cb = blockIdx.x % GDN_NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * GDN_CB + c, col = cb * GDN_CB + c;
    const int qh = head % HK;
    float s[GDN_RPG];
    float* base = state + ((size_t) (rg * GDN_RPG) * HV + head) * GDN_S + col;
    const size_t rs = (size_t) HV * GDN_S;
#pragma unroll
    for (int r = 0; r < GDN_RPG; ++r) s[r] = base[r * rs];
    float nq[LPT], nk[LPT], nv = 0.0f, ng = 0.0f, nb = 0.0f;
    auto fetch = [&](int64_t t) {
        const float* ht = h + t * C;
#pragma unroll
        for (int u = 0; u < LPT; ++u) {
            nq[u] = ht[qh * GDN_S + tid + u * NT];
            nk[u] = ht[HK * GDN_S + qh * GDN_S + tid + u * NT];
        }
        nv = ht[2 * HK * GDN_S + head * GDN_S + col];
        ng = gate[t * HV + head];
        nb = beta[t * HV + head];
    };
    if (T > 0) fetch(0);
    for (int64_t t = 0; t < T; ++t) {
        float cq[LPT], ck[LPT];
#pragma unroll
        for (int u = 0; u < LPT; ++u) { cq[u] = nq[u]; ck[u] = nk[u]; }
        const float cv = nv, cg = ng, cbt = nb;
        __syncthreads();
#pragma unroll
        for (int u = 0; u < LPT; ++u) { sq[tid + u * NT] = cq[u]; sk[tid + u * NT] = ck[u]; }
        __syncthreads();
        if (t + 1 < T) fetch(t + 1);
        const float g = __expf(cg);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < GDN_RPG; ++r) kv = fmaf(s[r], sk[rg * GDN_RPG + r], kv);
        red[rg][c] = kv;
        __syncthreads();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (cv - g * kv_col) * cbt;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < GDN_RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * GDN_RPG + r] * delta);
            o = fmaf(s[r], sq[rg * GDN_RPG + r], o);
        }
        __syncthreads();
        red[rg][c] = o;
        __syncthreads();
        if (rg == 0)
            oc_out[t * (int64_t) HV * GDN_S + head * GDN_S + col] =
                (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * rsqrtf((float) GDN_S);
    }
#pragma unroll
    for (int r = 0; r < GDN_RPG; ++r) base[r * rs] = s[r];
}

__global__ void __launch_bounds__(GDN_S)
gdn_out_norm_f16_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                        float eps, const float* __restrict__ y, uint16_t* __restrict__ y16, int HV) {
    __shared__ float wsum[4];
    const int64_t t = blockIdx.x;
    const int head = blockIdx.y, col = threadIdx.x;
    const size_t at = (size_t) t * HV * GDN_S + (size_t) head * GDN_S + col;
    const float oc = y[at];
    float sp = pf_warp_sum(oc * oc);
    if ((col & 31) == 0) wsum[col >> 5] = sp;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float v = oc * rsqrtf(ss / (float) GDN_S + eps) * gamma[col] * pf_sigm(z[at]);
    y16[at] = pf_hf_sat(v);
}

}  // namespace

void swiglu_split_f16(const float* gu, uint16_t* h16, int64_t rows, int n_ff, bool interleaved, cudaStream_t s) {
    if (rows <= 0 || n_ff <= 0) return;
    const int64_t n = rows * (int64_t) n_ff;
    swiglu_split_f16_kernel<<<(unsigned) ((n + PF_BLOCK - 1) / PF_BLOCK), PF_BLOCK, 0, s>>>(gu, h16, rows, n_ff,
                                                                                           interleaved);
}

void swiglu_pair_f16(const float* g, const float* u, uint16_t* h16, int64_t rows, int n_ff, cudaStream_t s) {
    if (rows <= 0 || n_ff <= 0) return;
    const int64_t n = rows * (int64_t) n_ff;
    swiglu_pair_f16_kernel<<<(unsigned) ((n + PF_BLOCK - 1) / PF_BLOCK), PF_BLOCK, 0, s>>>(g, u, h16, n);
}

void shared_gate_scale(float* y, const float* g, int64_t rows, int n_embd, cudaStream_t s) {
    if (rows <= 0 || n_embd <= 0) return;
    const int64_t n = rows * (int64_t) n_embd;
    shared_gate_scale_kernel<<<(unsigned) ((n + PF_BLOCK - 1) / PF_BLOCK), PF_BLOCK, 0, s>>>(y, g, rows, n_embd);
}

void gather_f16_rows(const float* src, const int32_t* tok, uint16_t* dst, int64_t rows, int width, cudaStream_t s) {
    if (rows <= 0 || width <= 0 || width % 4 != 0) return;
    const int per = width / 4;
    const int64_t n = rows * (int64_t) per;
    gather_f16_rows_kernel<<<(unsigned) ((n + PF_BLOCK - 1) / PF_BLOCK), PF_BLOCK, 0, s>>>(src, tok, dst, rows, per);
}

void scatter_f32_rows(const float* src, const int32_t* dst_row, float* dst, int64_t rows, int width, cudaStream_t s) {
    if (rows <= 0 || width <= 0 || width % 4 != 0) return;
    const int per = width / 4;
    const int64_t n = rows * (int64_t) per;
    scatter_f32_rows_kernel<<<(unsigned) ((n + PF_BLOCK - 1) / PF_BLOCK), PF_BLOCK, 0, s>>>(src, dst_row, dst, rows,
                                                                                           per);
}

void gather_f32_rows(const float* src, const int32_t* src_row, float* dst, int64_t rows, int width, cudaStream_t s) {
    if (rows <= 0 || width <= 0 || width % 4 != 0) return;
    const int per = width / 4;
    const int64_t n = rows * (int64_t) per;
    gather_f32_rows_kernel<<<(unsigned) ((n + PF_BLOCK - 1) / PF_BLOCK), PF_BLOCK, 0, s>>>(src, src_row, dst, rows,
                                                                                          per);
}

void hc_write_norm_bf16(float* R, const float* bo_prev, const float* inj_prev, bool apply,
                        const float* w_norm, float eps, float* rs_out, uint16_t* xn16,
                        int64_t rows, int n_embd, int hc, cudaStream_t s) {
    if (rows <= 0 || n_embd <= 0 || hc <= 0) return;
    hc_write_norm_bf16_kernel<<<(unsigned) (rows * hc), PF_BLOCK, 0, s>>>(
        R, bo_prev, inj_prev, apply, w_norm, eps, rs_out, xn16, n_embd, hc);
}

void hc_silu_bf16(const float* lo, uint16_t* lo16, int64_t n, int hc, cudaStream_t s) {
    if (n <= 0 || hc <= 0) return;
    hc_silu_bf16_kernel<<<(unsigned) ((n + PF_BLOCK - 1) / PF_BLOCK), PF_BLOCK, 0, s>>>(lo, lo16, n, 1.0f / (float) hc);
}

void hc_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated,
              float* mixed, int64_t rows, int n_embd, int hc, cudaStream_t s) {
    if (rows <= 0 || n_embd <= 0 || hc <= 0) return;
    const int64_t n = rows * (int64_t) n_embd;
    hc_mix_r_kernel<<<(unsigned) ((n + PF_BLOCK - 1) / PF_BLOCK), PF_BLOCK, 0, s>>>(
        R, rs, w_norm, gated, mixed, rows, n_embd, hc);
}

void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta,
               int64_t rows, int hv, cudaStream_t s) {
    if (rows <= 0 || hv <= 0) return;
    const int64_t n = rows * (int64_t) hv;
    gdn_gates_kernel<<<(unsigned) ((n + PF_BLOCK - 1) / PF_BLOCK), PF_BLOCK, 0, s>>>(
        ab, dt, ssm_a, gate, beta, rows, hv);
}

void gdn_conv_l2(float* hist, const float* qkv, const float* conv_w, float* h,
                 int64_t rows, int channels, int hk, float eps, cudaStream_t s) {
    if (rows <= 0 || channels <= 0 || channels % 128 != 0) return;
    const dim3 grid((unsigned) (channels / 128), (unsigned) ((rows + 4 * CONVW_TOK - 1) / (4 * CONVW_TOK)));
    gdn_conv_w_kernel<<<grid, 128, 0, s>>>(hist, qkv, conv_w, h, rows, channels, hk, eps);
    gdn_conv_hist_kernel<<<(unsigned) (channels / 128), 128, 0, s>>>(hist, qkv, rows, channels);
}

void gdn_rec_cols_pipe(float* state, const float* h, const float* gate, const float* beta,
                       float* oc_out, int64_t rows, int channels, int hk, int hv, cudaStream_t s) {
    if (rows <= 0 || hv <= 0 || hk <= 0) return;
    gdn_rec_cols_pipe_kernel<<<(unsigned) (hv * GDN_NCB), dim3(GDN_CB, GDN_RG), 0, s>>>(
        state, h, gate, beta, oc_out, rows, channels, hk, hv);
}

void gdn_out_norm_f16(const float* z, const float* gamma, float eps, const float* y, uint16_t* y16,
                      int64_t rows, int hv, cudaStream_t s) {
    if (rows <= 0 || hv <= 0) return;
    gdn_out_norm_f16_kernel<<<dim3((unsigned) rows, (unsigned) hv), GDN_S, 0, s>>>(z, gamma, eps, y, y16, hv);
}

// ---- §335-P2A (b/c): the Layer-1 PLE block at chunk width, five launches for the whole chunk ----------------
//
// The bulk pass ran the PLE block as one `ple_block_projected` + `ple_history_advance` per token: seven
// launches per token (three weighted_rms_norm<1024>, gate, broadcast, conv_residual, history_advance),
// 21,013 + 7,005 + 7,004 of them per 7,168-row chunk plus the broadcast/conv pair - a launch storm that
// costs ~1.7 s of host cudaLaunchKernel time inside the 2,887 ms compute chain (§335 Phase 1 packet).
//
// These kernels are element-for-element transcriptions of native_ple_postops.cu's per-token kernels in
// their batched shapes (the same shapes native_ple_postops_batch uses): the norms keep the
// weighted_rms_norm<1024> reduction and its RUN-TIME divisor, the gate keeps SUM_ROWS' 512-thread /
// eight-partial-lane shape and the materialized MUL (never a dot FMA), the conv keeps the __fmul_rn /
// __fadd_rn tap order and the precise silu.  The sequential `ple_history_advance` semantics survive
// exactly: the conv taps for token t read normalized[t-9], normalized[t-6], normalized[t-3] - rows the
// same chunk already produced - and the pre-chunk history only for taps before the chunk; the history
// left behind is the last nine normalized rows, which is what T successive ple_history_advance calls
// leave (history_batch_kernel's own claim, transcribed here).
//
// The `gated` row is not materialized: the norm-conv kernel recomputes it as the broadcast's
// __fmul_rn(value, gate) and the conv kernel recomputes it per element - same bits, one less buffer.
// The normalized rows land in the projected-key buffer (dead after the gate), so the chunk needs no
// T x 10240 scratch at all; only the per-(token,stream) gate scalars, rows x hc floats.

constexpr int PLE_NORM_BLOCK = 1024;      // weighted_rms_norm<1024>'s block for 2560 columns
constexpr int PF_PLE_MAX_COLS = 4096;     // shared-row bound; the launcher refuses wider geometries
constexpr int PF_PLE_MAX_HIST = 9;        // NG_HIST = (PLE_CONV_KERNEL - 1) * NGRAM_SIZE

// weighted_rms_norm<1024> (native_gr_norm.cu) with the gamma row repeating every hc rows, applied to
// `rows x n_cols` rows; input may alias output (each column is owned by one thread, read before write).
__global__ void ple_norm_kernel(const float* __restrict__ input, const float* __restrict__ gamma,
                                float* __restrict__ output, int n_cols, int hc, float epsilon) {
    __shared__ float sums[32];
    const int tid = threadIdx.x;
    const size_t row = (size_t) blockIdx.x * n_cols;
    const float* in = input + row;
    float* out = output + row;
    const float* gam = gamma + (size_t) (blockIdx.x % hc) * n_cols;
    float partial = 0.0f;
    for (int col = tid; col < n_cols; col += PLE_NORM_BLOCK) { const float v = in[col]; partial += v * v; }
    partial = pf_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < PLE_NORM_BLOCK / 32) partial = sums[lane];
    partial = pf_warp_sum(partial);
    const float mean = partial / (float) n_cols;      // the run-time divisor, as weighted_rms_norm divides
    const float scale = rsqrtf(mean + epsilon);
    for (int col = tid; col < n_cols; col += PLE_NORM_BLOCK) out[col] = scale * in[col] * gam[col];
}

// norm_query(hidden) fused with gate_kernel: the normalized query row stays in shared (it is dead once
// the gate scalar is written), and the gate's dot keeps gate_kernel's exact 512-thread reduction with
// warps 16..31 of this 1024-thread block idle.  gate[blockIdx.x] is the batch's gate[t * hc + c] slot.
__global__ void ple_norm_gate_kernel(const float* __restrict__ hidden, const float* __restrict__ gamma,
                                     const float* __restrict__ key_norm, float* __restrict__ gate,
                                     int n_cols, int hc, float epsilon, float gscale) {
    __shared__ float qn[PF_PLE_MAX_COLS];
    __shared__ float sums[32];
    __shared__ float partials[32];
    const int tid = threadIdx.x;
    const size_t row = (size_t) blockIdx.x * n_cols;
    const float* in = hidden + row;
    const float* gam = gamma + (size_t) (blockIdx.x % hc) * n_cols;
    float partial = 0.0f;
    for (int col = tid; col < n_cols; col += PLE_NORM_BLOCK) { const float v = in[col]; partial += v * v; }
    partial = pf_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < PLE_NORM_BLOCK / 32) partial = sums[lane];
    partial = pf_warp_sum(partial);
    const float scale = rsqrtf(partial / (float) n_cols + epsilon);
    for (int col = tid; col < n_cols; col += PLE_NORM_BLOCK) qn[col] = scale * in[col] * gam[col];
    // The gate dot below reads qn[d] for d = tid + j*512, so threads 0..511 read cells written by warps
    // 16..31 above.  Without this barrier those reads race the writes (the §335-P2A argmax flip at token
    // 5: Architect root cause, verified).  Every cross-thread shared read in this file is now behind one.
    __syncthreads();
    if (tid < 512) {                                  // gate_kernel's SUM_ROWS shape, warps 0..15
        float sums8[8] = {};
        const float* krow = key_norm + row;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = tid + j * 512;
            const float p = d < n_cols ? __fmul_rn(krow[d], qn[d]) : 0.0f;
            sums8[j] += p;
        }
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += sums8[j];
        s = pf_warp_sum(s);
        if (lane == 0) partials[tid / 32] = s;
    }
    __syncthreads();
    if (tid < 512) {
        float s = lane < 16 ? partials[lane] : 0.0f;
        s = pf_warp_sum(s);
        if (tid == 0) {
            const float sv = __fmaf_rn(gscale, s, 0.0f);   // ggml SCALE's zero bias
            const float mag = sqrtf(fmaxf(fabsf(sv), 1e-6f));
            const float sgn = float((sv > 0.0f) - (sv < 0.0f));
            gate[blockIdx.x] = 1.0f / (1.0f + expf(-__fmul_rn(sgn, mag)));
        }
    }
}

// broadcast_kernel + the norm_conv weighted_rms_norm, fused: gated = value * gate recomputed into
// shared, normalized written over the (now dead) projected-key row.
__global__ void ple_norm_conv_kernel(const float* __restrict__ value, const float* __restrict__ gate,
                                     const float* __restrict__ gamma, float* __restrict__ normalized,
                                     int n_cols, int hc, float epsilon) {
    __shared__ float gated[PF_PLE_MAX_COLS];
    __shared__ float sums[32];
    const int tid = threadIdx.x;
    const size_t row = (size_t) blockIdx.x * n_cols;
    const float g = gate[blockIdx.x];
    const float* val = value + (size_t) (blockIdx.x / hc) * n_cols;
    for (int col = tid; col < n_cols; col += PLE_NORM_BLOCK) gated[col] = __fmul_rn(val[col], g);
    float partial = 0.0f;
    for (int col = tid; col < n_cols; col += PLE_NORM_BLOCK) { const float v = gated[col]; partial += v * v; }
    partial = pf_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < PLE_NORM_BLOCK / 32) partial = sums[lane];
    partial = pf_warp_sum(partial);
    const float scale = rsqrtf(partial / (float) n_cols + epsilon);
    const float* gam = gamma + (size_t) (blockIdx.x % hc) * n_cols;
    float* out = normalized + row;
    for (int col = tid; col < n_cols; col += PLE_NORM_BLOCK) out[col] = scale * gated[col] * gam[col];
}

// conv_residual_batch_kernel (native_ple_postops.cu) with the gated row recomputed inline.
__global__ void ple_conv_res_kernel(const float* __restrict__ hist, const float* __restrict__ normalized,
                                    const uint16_t* __restrict__ conv_w, float* __restrict__ hidden,
                                    const float* __restrict__ value, const float* __restrict__ gate,
                                    int n_tok, int n_cols, int hc, int kern, int history, int dil) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int d = hc * n_cols;
    if (i >= (size_t) n_tok * d) return;
    const int t = (int) (i / d), c = (int) (i % d);
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kern; ++k) {
        const int p = t - history + dil * k;          // the token this tap reads (k == kern-1: this one)
        const float x = p >= 0 ? normalized[(size_t) p * d + c] : hist[(size_t) c * history + (history + p)];
        const float wk = __half2float(__ushort_as_half(conv_w[c * kern + k]));
        const float term = __fmul_rn(x, wk);
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    const float gated = __fmul_rn(value[(size_t) t * n_cols + c % n_cols], gate[(size_t) t * hc + c / n_cols]);
    hidden[i] = __fadd_rn(hidden[i], __fadd_rn(gated, activation));
}

// history_batch_kernel: the history after the chunk - the last `history` normalized rows, older ones
// from the history when n_tok < history.  Exactly what n_tok successive ple_history_advance calls leave.
__global__ void ple_history_kernel(float* __restrict__ hist, const float* __restrict__ normalized,
                                   int n_tok, int d, int history) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d) return;
    float h[PF_PLE_MAX_HIST];
    for (int r = 0; r < history; ++r) {
        const int p = n_tok - history + r;
        h[r] = p >= 0 ? normalized[(size_t) p * d + c] : hist[(size_t) c * history + (n_tok + r)];
    }
    for (int r = 0; r < history; ++r) hist[(size_t) c * history + r] = h[r];
}

// The whole Layer-1 PLE block for `n_tok` rows in five launches.  `key_proj` (n_tok x hc*n_cols) holds the
// projected keys and is normalized in place, then reused to hold the normalized gated rows; `hidden`
// (n_tok x hc*n_cols) becomes the result; `val_proj` (n_tok x n_cols); `gate_scratch` >= n_tok*hc floats;
// `hist` is the row-fastest [channel][history] PLE history, advanced past the chunk.  Bitwise the values
// of n_tok ple_block_projected + ple_history_advance calls in order.  Returns false (nothing launched)
// for geometries the shared-row bound refuses, so the caller can keep the per-token loop.
bool ple_postops_batch(float* key_proj, float* hidden, const float* val_proj, float* hist,
                       const float* norm_key, const float* norm_query, const float* norm_conv,
                       const uint16_t* conv_w, float* gate_scratch, int n_tok, int n_cols, int hc,
                       int kern, int history, int dil, float eps, cudaStream_t s) {
    if (n_tok <= 0 || n_cols <= 0 || hc <= 0 || n_cols > PF_PLE_MAX_COLS || history > PF_PLE_MAX_HIST ||
        kern > PF_PLE_MAX_HIST || !key_proj || !hidden || !val_proj || !hist || !gate_scratch)
        return false;
    const int d = hc * n_cols;
    const unsigned rows = (unsigned) ((int64_t) n_tok * hc);
    ple_norm_kernel<<<rows, PLE_NORM_BLOCK, 0, s>>>(key_proj, norm_key, key_proj, n_cols, hc, eps);
    ple_norm_gate_kernel<<<rows, PLE_NORM_BLOCK, 0, s>>>(hidden, norm_query, key_proj, gate_scratch,
                                                         n_cols, hc, eps, 1.0f / sqrtf((float) n_cols));
    ple_norm_conv_kernel<<<rows, PLE_NORM_BLOCK, 0, s>>>(val_proj, gate_scratch, norm_conv, key_proj,
                                                         n_cols, hc, eps);
    const unsigned blocks = (unsigned) (((int64_t) n_tok * d + PF_BLOCK - 1) / PF_BLOCK);
    ple_conv_res_kernel<<<blocks, PF_BLOCK, 0, s>>>(hist, key_proj, conv_w, hidden, val_proj, gate_scratch,
                                                    n_tok, n_cols, hc, kern, history, dil);
    ple_history_kernel<<<(unsigned) ((d + PF_BLOCK - 1) / PF_BLOCK), PF_BLOCK, 0, s>>>(hist, key_proj,
                                                                                       n_tok, d, history);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace v2ffn
}  // namespace hydragen
