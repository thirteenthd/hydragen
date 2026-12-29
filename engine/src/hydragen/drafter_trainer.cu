// engine/src/hydragen/drafter_trainer.cu - M18-B CUDA DF2P micro-trainer and lossless pack merger.
#include "hydragen/drafter_trainer.hpp"

#include "hydragen/dflash2_drafter.hpp"
#include "hydragen/tap_recorder.hpp"

#include "ggml.h"
#include "strata/core/native_head.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace hydragen {

namespace {

// Portable IEEE-754 float32 <-> float16 conversion (matches ggml fp16 bit layout).
inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_f16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = (int32_t) ((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant |= 0x00800000u;
        const uint32_t shift = (uint32_t) (14 - exp);
        uint32_t half_m = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (half_m & 1u))) ++half_m;
        return (uint16_t) (sign | half_m);
    }
    if (exp >= 31) {
        if (exp == 143 && mant != 0) return (uint16_t) (sign | 0x7E00u);
        return (uint16_t) (sign | 0x7C00u);
    }
    uint32_t h = sign | ((uint32_t) exp << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) h;
}

inline bool atomic_replace_file(const std::string& tmp_path, const std::string& out_path, std::string& err) {
#if defined(_WIN32)
    if (MoveFileExA(tmp_path.c_str(), out_path.c_str(),
                    MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        return true;
    }
    std::error_code ec;
    std::filesystem::remove(out_path, ec);
    ec.clear();
    std::filesystem::rename(tmp_path, out_path, ec);
    if (ec) {
        err = "drafter trainer: failed to move " + tmp_path + " to " + out_path + ": " + ec.message();
        return false;
    }
    return true;
#else
    std::error_code ec;
    std::filesystem::rename(tmp_path, out_path, ec);
    if (ec) {
        err = "drafter trainer: failed to rename " + tmp_path + " to " + out_path + ": " + ec.message();
        return false;
    }
    return true;
#endif
}

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    DevBuf() = default;
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void reset() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }
    bool alloc(size_t b, std::string& err, const char* label) {
        reset();
        if (b == 0) return true;
        const cudaError_t e = cudaMalloc(&ptr, b);
        if (e != cudaSuccess) {
            err = std::string("drafter trainer: cudaMalloc failed for ") + label + ": " + cudaGetErrorString(e);
            return false;
        }
        bytes = b;
        return true;
    }
    template <typename T>
    T* as() { return static_cast<T*>(ptr); }
    template <typename T>
    const T* as() const { return static_cast<const T*>(ptr); }
};

struct CublasCtx {
    cublasHandle_t h = nullptr;
    CublasCtx() = default;
    ~CublasCtx() { if (h) cublasDestroy(h); }
    bool init(std::string& err) {
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            err = "drafter trainer: cublasCreate failed";
            return false;
        }
        return true;
    }
};

// Track peak VRAM delta via cudaMemGetInfo.
inline uint64_t sample_used_vram() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return (total_b >= free_b) ? (uint64_t) (total_b - free_b) : 0;
}

// Forward: h[b,c] = h_final_base[b,c] + conv_m(d_mlp) + conv_a(d_o),
// then inv_rms[b] = rsqrt(mean(h[b]^2) + eps),
// then for b >= 1 (d = b - 1): fn[d,c] = h[b,c] * inv_rms[b] * (norm_w[c] + delta_gamma[c]).
// Grid: B (8), Block: 256.
__global__ void conv_rmsnorm_fwd_kernel(const float* __restrict__ h_final_base,
                                        const float* __restrict__ d_mlp,
                                        const float* __restrict__ d_o,
                                        const float* __restrict__ base_m_res,
                                        const float* __restrict__ dyn_m_half,
                                        const float* __restrict__ base_a_res,
                                        const float* __restrict__ dyn_a_half,
                                        const float* __restrict__ norm_w,
                                        const float* __restrict__ delta_gamma,
                                        float* __restrict__ h_out,
                                        float* __restrict__ inv_rms_out,
                                        float* __restrict__ fn_out,
                                        int N, int group, int dyn_half, float eps) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int groups = N / group;
    __shared__ float red[8];

    float ss = 0.0f;
    for (int c = tid; c < N; c += blockDim.x) {
        const int g = c / group;
        const size_t idx = (size_t) b * (size_t) N + (size_t) c;
        const float k0_m = base_m_res[c] + dyn_m_half[(size_t) b * (size_t) dyn_half + (size_t) g];
        const float k0_a = base_a_res[c] + dyn_a_half[(size_t) b * (size_t) dyn_half + (size_t) g];
        float hv = h_final_base[idx] + k0_m * d_mlp[idx] + k0_a * d_o[idx];
        if (b > 0) {
            const size_t prev = (size_t) (b - 1) * (size_t) N + (size_t) c;
            const float k1_m = base_m_res[N + c] + dyn_m_half[(size_t) b * (size_t) dyn_half + (size_t) groups + (size_t) g];
            const float k1_a = base_a_res[N + c] + dyn_a_half[(size_t) b * (size_t) dyn_half + (size_t) groups + (size_t) g];
            hv += k1_m * d_mlp[prev] + k1_a * d_o[prev];
        }
        h_out[idx] = hv;
        ss += hv * hv;
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    if (tid == 0) {
        for (int w = 0; w < 8; ++w) tot += red[w];
        const float inv = rsqrtf(tot / (float) N + eps);
        inv_rms_out[b] = inv;
        red[0] = inv;
    }
    __syncthreads();
    if (b >= 1) {
        const float inv = red[0];
        const int d = b - 1;
        for (int c = tid; c < N; c += blockDim.x) {
            const float hv = h_out[(size_t) b * (size_t) N + (size_t) c];
            fn_out[(size_t) d * (size_t) N + (size_t) c] = hv * inv * (norm_w[c] + delta_gamma[c]);
        }
    }
}

// Backward RMSNorm over rows d = 0..6 (corresponding to b = 1..7).
// Grid: D (7), Block: 256. Zeroes d_h[0..N-1] via separate memset before launch.
__global__ void rmsnorm_bwd_kernel(const float* __restrict__ d_fn,
                                   const float* __restrict__ h_out,
                                   const float* __restrict__ inv_rms_out,
                                   const float* __restrict__ norm_w,
                                   const float* __restrict__ delta_gamma,
                                   float* __restrict__ d_h,
                                   float* __restrict__ d_delta_gamma,
                                   int N) {
    const int d = blockIdx.x;
    const int b = d + 1;
    const int tid = threadIdx.x;
    const float inv = inv_rms_out[b];
    __shared__ float red[8];

    float dot = 0.0f;
    for (int c = tid; c < N; c += blockDim.x) {
        const float df = d_fn[(size_t) d * (size_t) N + (size_t) c];
        const float hv = h_out[(size_t) b * (size_t) N + (size_t) c];
        const float gw = norm_w[c] + delta_gamma[c];
        dot += df * gw * hv;
    }
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    if ((tid & 31) == 0) red[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += red[w];
        red[0] = tot * (inv * inv / (float) N);
    }
    __syncthreads();
    const float scale_dot = red[0];
    for (int c = tid; c < N; c += blockDim.x) {
        const float df = d_fn[(size_t) d * (size_t) N + (size_t) c];
        const float hv = h_out[(size_t) b * (size_t) N + (size_t) c];
        const float gw = norm_w[c] + delta_gamma[c];
        d_h[(size_t) b * (size_t) N + (size_t) c] = (df * gw - hv * scale_dot) * inv;
        atomicAdd(&d_delta_gamma[c], df * hv * inv);
    }
}

// Backward 2-tap grouped dynamic conv transpose over B=8 rows.
__global__ void conv_bwd_kernel(const float* __restrict__ d_h,
                                const float* __restrict__ base_m_res,
                                const float* __restrict__ dyn_m_half,
                                const float* __restrict__ base_a_res,
                                const float* __restrict__ dyn_a_half,
                                float* __restrict__ d_d_mlp,
                                float* __restrict__ d_d_o,
                                int B, int N, int group, int dyn_half) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * N) return;
    const int b = i / N;
    const int c = i % N;
    const int g = c / group;
    const int groups = N / group;

    const float k0_m = base_m_res[c] + dyn_m_half[(size_t) b * (size_t) dyn_half + (size_t) g];
    const float k0_a = base_a_res[c] + dyn_a_half[(size_t) b * (size_t) dyn_half + (size_t) g];
    float gm = k0_m * d_h[i];
    float ga = k0_a * d_h[i];
    if (b + 1 < B) {
        const int next = (b + 1) * N + c;
        const float k1_m = base_m_res[N + c] + dyn_m_half[(size_t) (b + 1) * (size_t) dyn_half + (size_t) groups + (size_t) g];
        const float k1_a = base_a_res[N + c] + dyn_a_half[(size_t) (b + 1) * (size_t) dyn_half + (size_t) groups + (size_t) g];
        gm += k1_m * d_h[next];
        ga += k1_a * d_h[next];
    }
    d_d_mlp[i] = gm;
    d_d_o[i] = ga;
}

// Geometrically discounted cross-entropy loss and softmax gradient over D=7 rows x U vocab.
// targets[d] in [0, U-1], or -1 to ignore.
// weights[d] = 0.80^d (normalized by sum of active weights).
// Grid: D (7), Block: 256.
__global__ void ce_loss_grad_kernel(const float* __restrict__ logits,
                                    const int32_t* __restrict__ targets,
                                    const float* __restrict__ row_weights,
                                    float weight_norm,
                                    float* __restrict__ d_logits,
                                    float* __restrict__ losses,
                                    int32_t* __restrict__ top1_hits,
                                    int U) {
    const int d = blockIdx.x;
    const int tid = threadIdx.x;
    const int32_t tgt = targets[d];
    const float* row = logits + (size_t) d * (size_t) U;
    float* grow = d_logits + (size_t) d * (size_t) U;

    if (tgt < 0 || tgt >= U || weight_norm <= 0.0f) {
        for (int u = tid; u < U; u += blockDim.x) grow[u] = 0.0f;
        if (tid == 0) {
            losses[d] = 0.0f;
            top1_hits[d] = -1;
        }
        return;
    }

    __shared__ float smax[8];
    __shared__ int sarg[8];
    __shared__ float ssum[8];

    float lmax = -INFINITY;
    int larg = 0;
    for (int u = tid; u < U; u += blockDim.x) {
        const float v = row[u];
        if (v > lmax) {
            lmax = v;
            larg = u;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, lmax, o);
        const int oa = __shfl_xor_sync(0xffffffffu, larg, o);
        if (ov > lmax || (ov == lmax && oa < larg)) {
            lmax = ov;
            larg = oa;
        }
    }
    if ((tid & 31) == 0) {
        smax[tid >> 5] = lmax;
        sarg[tid >> 5] = larg;
    }
    __syncthreads();
    if (tid == 0) {
        float bm = smax[0];
        int ba = sarg[0];
        for (int w = 1; w < 8; ++w) {
            if (smax[w] > bm || (smax[w] == bm && sarg[w] < ba)) {
                bm = smax[w];
                ba = sarg[w];
            }
        }
        smax[0] = bm;
        top1_hits[d] = (ba == tgt) ? 1 : 0;
    }
    __syncthreads();
    const float gmax = smax[0];

    float lsum = 0.0f;
    for (int u = tid; u < U; u += blockDim.x) {
        lsum += __expf(row[u] - gmax);
    }
    for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
    if ((tid & 31) == 0) ssum[tid >> 5] = lsum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += ssum[w];
        ssum[0] = tot;
        const float p_tgt = __expf(row[tgt] - gmax) / fmaxf(tot, 1e-12f);
        losses[d] = -logf(fmaxf(p_tgt, 1e-12f)) * (row_weights[d] / weight_norm);
    }
    __syncthreads();
    const float inv_sum = 1.0f / fmaxf(ssum[0], 1e-12f);
    const float wscale = row_weights[d] / weight_norm;
    for (int u = tid; u < U; u += blockDim.x) {
        const float p = __expf(row[u] - gmax) * inv_sum;
        grow[u] = (p - (u == tgt ? 1.0f : 0.0f)) * wscale;
    }
}

__global__ void sum_sq_kernel(const float* __restrict__ g, float* __restrict__ out, size_t n) {
    __shared__ float red[8];
    const size_t tid = threadIdx.x;
    float s = 0.0f;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + tid; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = g[i];
        s += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((tid & 31) == 0) red[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += red[w];
        atomicAdd(out, tot);
    }
}

__global__ void adamw_kernel(float* __restrict__ p,
                             float* __restrict__ g,
                             float* __restrict__ m,
                             float* __restrict__ v,
                             size_t n,
                             float lr, float wd, float grad_scale,
                             float bc1, float bc2) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gi = g[i] * grad_scale;
    const float mi = 0.9f * m[i] + 0.1f * gi;
    const float vi = 0.999f * v[i] + 0.001f * gi * gi;
    m[i] = mi;
    v[i] = vi;
    const float mh = mi / bc1;
    const float vh = vi / bc2;
    float pi = p[i];
    pi -= lr * wd * pi;
    pi -= lr * (mh / (sqrtf(vh) + 1e-8f));
    p[i] = pi;
    g[i] = 0.0f;
}

struct TrainWindow {
    Dflash2Drafter::LastLayerFeatures feat;
    int32_t targets[Dflash2Drafter::kDrafts] = {-1, -1, -1, -1, -1, -1, -1};
};

}  // namespace

// ---- Host-callable Q8_0 / Q4_0 helpers ------------------------------------------------------------------------------

void df2_dequantize_q8_0_row(const uint8_t* src, int cols, float* dst) {
    const int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + (size_t) b * 34u;
        const uint16_t dh = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        const float d = f16_to_f32(dh);
        for (int i = 0; i < 32; ++i) {
            dst[b * 32 + i] = d * (float) (int8_t) blk[2 + i];
        }
    }
}

void df2_quantize_q8_0_row(const float* src, int cols, uint8_t* dst) {
    const int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
        const float d = amax / 127.0f;
        const uint16_t dh = f32_to_f16(d);
        const float id = (d > 0.0f) ? (1.0f / f16_to_f32(dh)) : 0.0f;
        uint8_t* blk = dst + (size_t) b * 34u;
        blk[0] = (uint8_t) (dh & 0xFFu);
        blk[1] = (uint8_t) ((dh >> 8) & 0xFFu);
        for (int i = 0; i < 32; ++i) {
            int q = (int) std::lrint(x[i] * id);
            q = std::max(-127, std::min(127, q));
            blk[2 + i] = (uint8_t) (int8_t) q;
        }
    }
}

void df2_dequantize_q4_0_row(const uint8_t* src, int cols, float* dst) {
    const int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + (size_t) b * 18u;
        const uint16_t dh = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        const float d = f16_to_f32(dh);
        for (int i = 0; i < 16; ++i) {
            const uint8_t byte = blk[2 + i];
            const int q0 = (int) (byte & 0x0Fu) - 8;
            const int q1 = (int) (byte >> 4) - 8;
            dst[b * 32 + i] = (float) q0 * d;
            dst[b * 32 + i + 16] = (float) q1 * d;
        }
    }
}

void df2_quantize_q4_0_row(const float* src, int cols, uint8_t* dst) {
    const int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        float max_v = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float av = std::fabs(x[i]);
            if (av > amax) {
                amax = av;
                max_v = x[i];
            }
        }
        const float d = max_v / -8.0f;
        const uint16_t dh = f32_to_f16(d);
        const float d_eff = f16_to_f32(dh);
        const float id = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
        uint8_t* blk = dst + (size_t) b * 18u;
        blk[0] = (uint8_t) (dh & 0xFFu);
        blk[1] = (uint8_t) ((dh >> 8) & 0xFFu);
        for (int i = 0; i < 16; ++i) {
            int q0 = (int) std::floor(x[i] * id + 8.5f);
            int q1 = (int) std::floor(x[i + 16] * id + 8.5f);
            q0 = std::max(0, std::min(15, q0));
            q1 = std::max(0, std::min(15, q1));
            blk[2 + i] = (uint8_t) ((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
        }
    }
}

// ---- Lossless DF2P merge & atomic write ------------------------------------------------------------------------------

bool df2_merge_pack_deltas(const std::string& base_path,
                           const std::string& out_path,
                           const std::string& down_proj_name,
                           const std::vector<float>& A_down,
                           const std::vector<float>& B_down,
                           int rank_down,
                           const std::string& o_proj_name,
                           const std::vector<float>& A_o,
                           const std::vector<float>& B_o,
                           int rank_o,
                           const std::vector<float>& delta_gamma,
                           std::string& err) {
    std::FILE* fin = std::fopen(base_path.c_str(), "rb");
    if (!fin) {
        err = "drafter trainer: cannot open base pack " + base_path;
        return false;
    }
    struct Closer { std::FILE* f; ~Closer() { if (f) std::fclose(f); } } c_in{fin};

    uint32_t hdr[3] = {};
    if (std::fread(hdr, 4, 3, fin) != 3) {
        err = "drafter trainer: base pack shorter than header";
        return false;
    }
    if (hdr[2] > (64u << 20)) {
        err = "drafter trainer: base pack index too large";
        return false;
    }
    std::vector<uint8_t> head(12u + (size_t) hdr[2]);
    std::memcpy(head.data(), hdr, 12);
    if (std::fread(head.data() + 12, 1, hdr[2], fin) != hdr[2]) {
        err = "drafter trainer: base pack index truncated";
        return false;
    }
    Df2PackIndex idx;
    if (!df2_parse_index(head.data(), head.size(), idx, err)) return false;

    const std::string tmp_path = out_path + ".tmp";
    std::FILE* fout = std::fopen(tmp_path.c_str(), "wb");
    if (!fout) {
        err = "drafter trainer: cannot create output temp file " + tmp_path;
        return false;
    }
    Closer c_out{fout};

    if (std::fwrite(head.data(), 1, head.size(), fout) != head.size()) {
        err = "drafter trainer: failed writing DF2P header";
        return false;
    }

    const int64_t data_off = (int64_t) head.size();
    std::vector<uint8_t> raw;
    std::vector<float> row_f32;
    std::vector<uint8_t> out_row;

    auto merge_lowrank = [&](const Df2PackIndex::Tensor& t,
                             const std::vector<float>& A,
                             const std::vector<float>& B,
                             int rank) -> bool {
        const int rows = (int) t.rows;
        const int cols = (int) t.cols;
        if (rank <= 0 || A.size() != (size_t) rank * (size_t) cols ||
            B.size() != (size_t) rows * (size_t) rank) {
            err = "drafter trainer: low-rank delta shape mismatch for " + t.name;
            return false;
        }
        const bool is_q8 = (t.dtype == "q8_0");
        const bool is_q4 = (t.dtype == "q4_0");
        if (!is_q8 && !is_q4) {
            err = "drafter trainer: unsupported dtype " + t.dtype + " for " + t.name;
            return false;
        }
        const size_t row_bytes = is_q8 ? (size_t) (cols / 32) * 34u : (size_t) (cols / 32) * 18u;
        if (t.bytes != row_bytes * (size_t) rows) {
            err = "drafter trainer: tensor byte size mismatch for " + t.name;
            return false;
        }
        row_f32.resize((size_t) cols);
        out_row.resize(row_bytes);
        for (int r = 0; r < rows; ++r) {
            const uint8_t* src_row = raw.data() + (size_t) r * row_bytes;
            if (is_q8) df2_dequantize_q8_0_row(src_row, cols, row_f32.data());
            else df2_dequantize_q4_0_row(src_row, cols, row_f32.data());

            const float* br = B.data() + (size_t) r * (size_t) rank;
            for (int k = 0; k < rank; ++k) {
                const float bvk = br[k];
                if (bvk == 0.0f) continue;
                const float* ak = A.data() + (size_t) k * (size_t) cols;
                for (int c = 0; c < cols; ++c) {
                    row_f32[(size_t) c] += bvk * ak[(size_t) c];
                }
            }
            if (is_q8) df2_quantize_q8_0_row(row_f32.data(), cols, out_row.data());
            else df2_quantize_q4_0_row(row_f32.data(), cols, out_row.data());
            std::memcpy(raw.data() + (size_t) r * row_bytes, out_row.data(), row_bytes);
        }
        return true;
    };

    for (const auto& t : idx.tensors) {
#if defined(_WIN32)
        if (_fseeki64(fin, data_off + (long long) t.off, SEEK_SET) != 0) {
#else
        if (fseeko(fin, (off_t) (data_off + (int64_t) t.off), SEEK_SET) != 0) {
#endif
            err = "drafter trainer: seek failed reading " + t.name;
            return false;
        }
        raw.resize((size_t) t.bytes);
        if (std::fread(raw.data(), 1, (size_t) t.bytes, fin) != (size_t) t.bytes) {
            err = "drafter trainer: short read for " + t.name;
            return false;
        }

        if (t.name == down_proj_name && rank_down > 0) {
            if (!merge_lowrank(t, A_down, B_down, rank_down)) return false;
        } else if (t.name == o_proj_name && rank_o > 0) {
            if (!merge_lowrank(t, A_o, B_o, rank_o)) return false;
        } else if (t.name == "norm.weight" && !delta_gamma.empty()) {
            if (t.dtype != "f32" || t.bytes != delta_gamma.size() * sizeof(float)) {
                err = "drafter trainer: norm.weight shape mismatch during merge";
                return false;
            }
            float* nw = reinterpret_cast<float*>(raw.data());
            for (size_t i = 0; i < delta_gamma.size(); ++i) nw[i] += delta_gamma[i];
        }

#if defined(_WIN32)
        if (_fseeki64(fout, data_off + (long long) t.off, SEEK_SET) != 0) {
#else
        if (fseeko(fout, (off_t) (data_off + (int64_t) t.off), SEEK_SET) != 0) {
#endif
            err = "drafter trainer: seek failed writing " + t.name;
            return false;
        }
        if (std::fwrite(raw.data(), 1, (size_t) t.bytes, fout) != (size_t) t.bytes) {
            err = "drafter trainer: short write for " + t.name;
            return false;
        }
    }

    if (std::fflush(fout) != 0) {
        err = "drafter trainer: fflush failed on " + tmp_path;
        return false;
    }
    std::fclose(c_out.f);
    c_out.f = nullptr;

    return atomic_replace_file(tmp_path, out_path, err);
}

// ---- Main CUDA trainer -----------------------------------------------------------------------------------------------

bool train_dflash2_drafter(const DrafterTrainConfig& cfg, DrafterTrainResult& res) {
    res = DrafterTrainResult{};
    const auto t_start = std::chrono::steady_clock::now();
    auto finish_err = [&](const std::string& msg) {
        res.ok = false;
        res.err = msg;
        res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        return false;
    };

    if (cfg.base_drafter_path.empty()) return finish_err("drafter trainer: base_drafter_path is required");
    if (cfg.taps_path.empty()) return finish_err("drafter trainer: taps_path is required");
    if (cfg.out_path.empty()) return finish_err("drafter trainer: out_path is required");
    if (cfg.gguf_shards.empty()) return finish_err("drafter trainer: gguf_shards is required");
    if (cfg.rank < 1 || cfg.rank > 128) return finish_err("drafter trainer: rank must be in 1..128");

    if (cudaSetDevice(cfg.device) != cudaSuccess) {
        return finish_err("drafter trainer: cudaSetDevice failed");
    }

    // 1. Load .hgtd tap records.
    HgtdHeader hdr;
    std::vector<HgtdRecord> records;
    std::string err;
    if (!load_hgtd_path(cfg.taps_path, hdr, records, err)) {
        return finish_err(err);
    }
    if (records.empty()) {
        return finish_err("drafter trainer: no HGTD records found in " + cfg.taps_path);
    }
    res.n_records = (int64_t) records.size();

    // 2. Load base Dflash2Drafter.
    Dflash2Drafter drafter;
    if (!drafter.load(cfg.base_drafter_path, cfg.device, err)) {
        return finish_err(err);
    }
    const Df2PackIndex& idx = drafter.pack_index();
    const int N = idx.N;
    const int I = idx.I;
    const int L = idx.L;
    const int attn_in = idx.NH * idx.HD;
    const int B = Dflash2Drafter::kRows;
    const int D = Dflash2Drafter::kDrafts;
    const int R = cfg.rank;
    const int dyn_half = idx.dyn_half;
    const int group = idx.group;
    const float eps = idx.eps;

    if ((int) hdr.n_taps != (int) idx.taps.size() || (int) hdr.n_embd != N) {
        return finish_err("drafter trainer: HGTD geometry (n_taps=" + std::to_string(hdr.n_taps) +
                          ", n_embd=" + std::to_string(hdr.n_embd) + ") does not match DF2P pack (n_taps=" +
                          std::to_string(idx.taps.size()) + ", N=" + std::to_string(N) + ")");
    }
    const int64_t vocab_size = (hdr.vocab_size > 0) ? (int64_t) hdr.vocab_size : idx.vocab;
    if (vocab_size <= 0) {
        return finish_err("drafter trainer: invalid vocab_size");
    }

    // 3. Load ONLY NativeEmbed (0 B VRAM) and NativeHead (~350 MiB VRAM).
    strata::core::NativeEmbed embed;
    strata::core::NativeHead head;
    if (!embed.load(cfg.gguf_shards, N, vocab_size, err, /*skip_arch_guard=*/true)) {
        return finish_err(err);
    }
    if (!head.load(cfg.gguf_shards, N, vocab_size, err, /*skip_arch_guard=*/true)) {
        return finish_err(err);
    }
    if (!drafter.bind_native(embed, head, vocab_size, err)) {
        return finish_err(err);
    }

    uint64_t peak_vram = sample_used_vram();

    // 4. Build active sub-vocabulary U <= max_vocab_sub.
    std::vector<int32_t> vocab_sub;
    std::unordered_map<int32_t, int32_t> tok_to_sub;
    const int32_t cap_u = (int32_t) std::min<int64_t>(std::max(1, cfg.max_vocab_sub), vocab_size);
    auto add_vocab_id = [&](int32_t tid) {
        if (tid < 0 || (int64_t) tid >= vocab_size) return;
        if ((int32_t) vocab_sub.size() >= cap_u) return;
        if (tok_to_sub.find(tid) == tok_to_sub.end()) {
            tok_to_sub[tid] = (int32_t) vocab_sub.size();
            vocab_sub.push_back(tid);
        }
    };
    for (const auto& rec : records) {
        add_vocab_id(rec.meta.token_id);
        add_vocab_id(rec.meta.next_token_id);
        add_vocab_id(rec.meta.greedy_teacher_id);
    }
    for (int32_t id = 0; id < (int32_t) vocab_size && (int32_t) vocab_sub.size() < cap_u; ++id) {
        add_vocab_id(id);
    }
    const int U = (int) vocab_sub.size();
    res.vocab_sub_size = (int64_t) U;

    // 5. Gather sub-vocab rows from NativeHead, dequantize to FP32, upload W_head_sub [U, N].
    DevBuf d_vocab_ids, d_head_rows_raw, d_W_head;
    if (!d_vocab_ids.alloc((size_t) U * sizeof(int32_t), err, "vocab_ids") ||
        !d_head_rows_raw.alloc((size_t) U * head.row_bytes(), err, "head_rows_raw") ||
        !d_W_head.alloc((size_t) U * (size_t) N * sizeof(float), err, "W_head_sub")) {
        return finish_err(err);
    }
    if (cudaMemcpy(d_vocab_ids.ptr, vocab_sub.data(), (size_t) U * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        return finish_err("drafter trainer: failed uploading vocab_sub ids");
    }
    strata::kernels::gather_rows(static_cast<const uint8_t*>(head.weights()), head.row_bytes(),
                                 d_vocab_ids.as<int32_t>(), (int64_t) U,
                                 d_head_rows_raw.as<uint8_t>(), nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        return finish_err("drafter trainer: gather_rows failed for sub-vocab");
    }
    std::vector<uint8_t> h_head_raw((size_t) U * head.row_bytes());
    if (cudaMemcpy(h_head_raw.data(), d_head_rows_raw.ptr, h_head_raw.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return finish_err("drafter trainer: failed downloading sub-vocab rows");
    }
    d_head_rows_raw.reset();
    d_vocab_ids.reset();

    const ggml_type_traits* traits = ggml_get_type_traits((ggml_type) head.type());
    if (!traits || !traits->to_float) {
        return finish_err("drafter trainer: unsupported head quant type for dequantization");
    }
    std::vector<float> h_W_head((size_t) U * (size_t) N);
    for (int u = 0; u < U; ++u) {
        traits->to_float(h_head_raw.data() + (size_t) u * head.row_bytes(),
                         h_W_head.data() + (size_t) u * (size_t) N,
                         N);
    }
    if (cudaMemcpy(d_W_head.ptr, h_W_head.data(), h_W_head.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        return finish_err("drafter trainer: failed uploading W_head_sub");
    }
    h_W_head.clear();
    h_head_raw.clear();

    // 6. Read last-layer conv base kernels and final norm weight.
    const std::string last_prefix = "layers." + std::to_string(L - 1) + ".";
    std::vector<float> h_base_m_full, h_base_a_full, h_norm_w;
    if (!drafter.copy_f32_tensor_to_host(last_prefix + "mlp_conv.base_kernel", h_base_m_full, err) ||
        !drafter.copy_f32_tensor_to_host(last_prefix + "attention_conv.base_kernel", h_base_a_full, err) ||
        !drafter.copy_f32_tensor_to_host("norm.weight", h_norm_w, err)) {
        return finish_err(err);
    }
    if ((int) h_base_m_full.size() < 4 * N || (int) h_base_a_full.size() < 4 * N || (int) h_norm_w.size() != N) {
        return finish_err("drafter trainer: unexpected base_kernel or norm.weight size");
    }

    // 7. Segment records into contiguous trajectories.
    std::vector<std::vector<size_t>> trajs;
    for (size_t i = 0; i < records.size(); ++i) {
        if (trajs.empty()) {
            trajs.push_back({i});
            continue;
        }
        const auto& prev = records[trajs.back().back()].meta;
        const auto& cur = records[i].meta;
        if (cur.stream_uid != prev.stream_uid || cur.pos != prev.pos + 1) {
            trajs.push_back({i});
        } else {
            trajs.back().push_back(i);
        }
    }

    // 8. Extract last-layer features for valid assistant anchor positions (capped at 512 windows).
    const size_t kMaxWindows = 512;
    const size_t tap_row_floats = (size_t) hdr.n_taps * (size_t) N;
    std::vector<TrainWindow> windows;
    std::vector<float> traj_taps;
    std::vector<int32_t> traj_toks;

    for (const auto& traj : trajs) {
        if (windows.size() >= kMaxWindows) break;
        const size_t len = traj.size();
        if (len < (size_t) (D + 2)) continue;

        traj_taps.resize(len * tap_row_floats);
        traj_toks.resize(len);
        for (size_t j = 0; j < len; ++j) {
            const auto& r = records[traj[j]];
            traj_toks[j] = r.meta.token_id;
            dequantize_hgtd_taps(r, hdr.n_taps, hdr.n_embd, traj_taps.data() + j * tap_row_floats);
        }

        // Collect candidate anchor indices s in [1, len - D - 1]
        std::vector<size_t> anchors;
        for (size_t s = 1; s + (size_t) D < len; ++s) {
            if (records[traj[s]].meta.is_assistant) {
                anchors.push_back(s);
            }
        }
        if (anchors.empty()) {
            for (size_t s = 1; s + (size_t) D < len; ++s) {
                anchors.push_back(s);
            }
        }
        if (anchors.empty()) continue;

        drafter.begin_turn(traj_toks.data(), (int64_t) len, 0);
        int64_t fed = 0;
        for (size_t s : anchors) {
            if (windows.size() >= kMaxWindows) break;
            if ((int64_t) s > fed) {
                if (!drafter.context_from_host(traj_taps.data() + (size_t) fed * tap_row_floats,
                                               (int64_t) s - fed, fed, err, 0)) {
                    return finish_err(err);
                }
                fed = (int64_t) s;
            }
            TrainWindow w;
            if (!drafter.extract_last_layer_features((int64_t) s, traj_toks[s], w.feat, err, 0)) {
                return finish_err(err);
            }
            int active_targets = 0;
            for (int d = 1; d <= D; ++d) {
                const auto& prev_meta = records[traj[s + (size_t) d - 1]].meta;
                const auto& cur_meta = records[traj[s + (size_t) d]].meta;
                const int32_t raw_tgt = (prev_meta.greedy_teacher_id >= 0) ? prev_meta.greedy_teacher_id
                                                                           : cur_meta.token_id;
                auto it = tok_to_sub.find(raw_tgt);
                w.targets[d - 1] = (it != tok_to_sub.end()) ? it->second : -1;
                if (w.targets[d - 1] >= 0) ++active_targets;
            }
            if (active_targets > 0) {
                windows.push_back(std::move(w));
            }
        }
    }

    if (windows.empty()) {
        return finish_err("drafter trainer: no valid training windows extracted from HGTD records");
    }

    // 9. Deterministic train/val split.
    std::vector<size_t> order(windows.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 rng(cfg.seed);
    std::shuffle(order.begin(), order.end(), rng);

    size_t n_val = 0;
    if (windows.size() >= 2) {
        n_val = (size_t) std::max<int64_t>(1, (int64_t) std::llround((double) windows.size() * (double) cfg.val_frac));
        if (n_val >= windows.size()) n_val = windows.size() - 1;
    }
    const size_t n_train = (windows.size() >= 2) ? (windows.size() - n_val) : 1;
    std::vector<size_t> train_idx(order.begin(), order.begin() + (std::ptrdiff_t) n_train);
    std::vector<size_t> val_idx;
    if (windows.size() >= 2) {
        val_idx.assign(order.begin() + (std::ptrdiff_t) n_train, order.end());
    } else {
        val_idx = train_idx;
    }
    res.n_windows_train = (int64_t) train_idx.size();
    res.n_windows_val = (int64_t) val_idx.size();

    // 10. Allocate trainable parameters, grads, AdamW moments, and scratch buffers.
    CublasCtx blas;
    if (!blas.init(err)) return finish_err(err);

    const size_t sz_Ad = (size_t) R * (size_t) I;
    const size_t sz_Bd = (size_t) N * (size_t) R;
    const size_t sz_Ao = (size_t) R * (size_t) attn_in;
    const size_t sz_Bo = (size_t) N * (size_t) R;
    const size_t sz_dg = (size_t) N;

    DevBuf d_Ad, d_Bd, d_Ao, d_Bo, d_dg;
    DevBuf d_gAd, d_gBd, d_gAo, d_gBo, d_gdg;
    DevBuf d_mAd, d_mBd, d_mAo, d_mBo, d_mdg;
    DevBuf d_vAd, d_vBd, d_vAo, d_vBo, d_vdg;
    DevBuf d_base_m, d_base_a, d_norm_w;
    DevBuf d_h_base, d_swiglu, d_attn, d_dyn_m, d_dyn_a;
    DevBuf d_zd, d_dd_mlp, d_zo, d_dd_o;
    DevBuf d_h_out, d_inv_rms, d_fn, d_logits;
    DevBuf d_dlogits, d_dfn, d_dh, d_g_dmlp, d_g_do, d_dzd, d_dzo;
    DevBuf d_targets, d_row_w, d_losses, d_top1, d_gnorm;

    bool ok_alloc =
        d_Ad.alloc(sz_Ad * 4, err, "Ad") && d_Bd.alloc(sz_Bd * 4, err, "Bd") &&
        d_Ao.alloc(sz_Ao * 4, err, "Ao") && d_Bo.alloc(sz_Bo * 4, err, "Bo") &&
        d_dg.alloc(sz_dg * 4, err, "dg") &&
        d_gAd.alloc(sz_Ad * 4, err, "gAd") && d_gBd.alloc(sz_Bd * 4, err, "gBd") &&
        d_gAo.alloc(sz_Ao * 4, err, "gAo") && d_gBo.alloc(sz_Bo * 4, err, "gBo") &&
        d_gdg.alloc(sz_dg * 4, err, "gdg") &&
        d_mAd.alloc(sz_Ad * 4, err, "mAd") && d_mBd.alloc(sz_Bd * 4, err, "mBd") &&
        d_mAo.alloc(sz_Ao * 4, err, "mAo") && d_mBo.alloc(sz_Bo * 4, err, "mBo") &&
        d_mdg.alloc(sz_dg * 4, err, "mdg") &&
        d_vAd.alloc(sz_Ad * 4, err, "vAd") && d_vBd.alloc(sz_Bd * 4, err, "vBd") &&
        d_vAo.alloc(sz_Ao * 4, err, "vAo") && d_vBo.alloc(sz_Bo * 4, err, "vBo") &&
        d_vdg.alloc(sz_dg * 4, err, "vdg") &&
        d_base_m.alloc((size_t) 2 * N * 4, err, "base_m") &&
        d_base_a.alloc((size_t) 2 * N * 4, err, "base_a") &&
        d_norm_w.alloc((size_t) N * 4, err, "norm_w") &&
        d_h_base.alloc((size_t) B * N * 4, err, "h_base") &&
        d_swiglu.alloc((size_t) B * I * 4, err, "swiglu") &&
        d_attn.alloc((size_t) B * (size_t) attn_in * 4, err, "attn") &&
        d_dyn_m.alloc((size_t) B * dyn_half * 4, err, "dyn_m") &&
        d_dyn_a.alloc((size_t) B * dyn_half * 4, err, "dyn_a") &&
        d_zd.alloc((size_t) B * R * 4, err, "zd") &&
        d_dd_mlp.alloc((size_t) B * N * 4, err, "dd_mlp") &&
        d_zo.alloc((size_t) B * R * 4, err, "zo") &&
        d_dd_o.alloc((size_t) B * N * 4, err, "dd_o") &&
        d_h_out.alloc((size_t) B * N * 4, err, "h_out") &&
        d_inv_rms.alloc((size_t) B * 4, err, "inv_rms") &&
        d_fn.alloc((size_t) D * N * 4, err, "fn") &&
        d_logits.alloc((size_t) D * U * 4, err, "logits") &&
        d_dlogits.alloc((size_t) D * U * 4, err, "dlogits") &&
        d_dfn.alloc((size_t) D * N * 4, err, "dfn") &&
        d_dh.alloc((size_t) B * N * 4, err, "dh") &&
        d_g_dmlp.alloc((size_t) B * N * 4, err, "g_dmlp") &&
        d_g_do.alloc((size_t) B * N * 4, err, "g_do") &&
        d_dzd.alloc((size_t) B * R * 4, err, "dzd") &&
        d_dzo.alloc((size_t) B * R * 4, err, "dzo") &&
        d_targets.alloc((size_t) D * sizeof(int32_t), err, "targets") &&
        d_row_w.alloc((size_t) D * sizeof(float), err, "row_w") &&
        d_losses.alloc((size_t) D * sizeof(float), err, "losses") &&
        d_top1.alloc((size_t) D * sizeof(int32_t), err, "top1") &&
        d_gnorm.alloc(sizeof(float), err, "gnorm");
    if (!ok_alloc) return finish_err(err);

    cudaMemcpy(d_base_m.ptr, h_base_m_full.data() + 2 * N, (size_t) 2 * N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_base_a.ptr, h_base_a_full.data() + 2 * N, (size_t) 2 * N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_norm_w.ptr, h_norm_w.data(), (size_t) N * 4, cudaMemcpyHostToDevice);

    float h_row_w[D];
    for (int d = 0; d < D; ++d) h_row_w[d] = std::pow(0.80f, (float) d);
    cudaMemcpy(d_row_w.ptr, h_row_w, sizeof(h_row_w), cudaMemcpyHostToDevice);

    // Zero-init B_down, B_o, delta_gamma for exact step-0 parity; small normal init for A_down, A_o.
    std::vector<float> h_Ad(sz_Ad), h_Ao(sz_Ao);
    std::normal_distribution<float> nd_d(0.0f, 1.0f / std::sqrt((float) I));
    std::normal_distribution<float> nd_o(0.0f, 1.0f / std::sqrt((float) attn_in));
    for (auto& v : h_Ad) v = nd_d(rng);
    for (auto& v : h_Ao) v = nd_o(rng);

    cudaMemcpy(d_Ad.ptr, h_Ad.data(), sz_Ad * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_Ao.ptr, h_Ao.data(), sz_Ao * 4, cudaMemcpyHostToDevice);
    cudaMemset(d_Bd.ptr, 0, sz_Bd * 4);
    cudaMemset(d_Bo.ptr, 0, sz_Bo * 4);
    cudaMemset(d_dg.ptr, 0, sz_dg * 4);
    cudaMemset(d_gAd.ptr, 0, sz_Ad * 4); cudaMemset(d_gBd.ptr, 0, sz_Bd * 4);
    cudaMemset(d_gAo.ptr, 0, sz_Ao * 4); cudaMemset(d_gBo.ptr, 0, sz_Bo * 4);
    cudaMemset(d_gdg.ptr, 0, sz_dg * 4);
    cudaMemset(d_mAd.ptr, 0, sz_Ad * 4); cudaMemset(d_mBd.ptr, 0, sz_Bd * 4);
    cudaMemset(d_mAo.ptr, 0, sz_Ao * 4); cudaMemset(d_mBo.ptr, 0, sz_Bo * 4);
    cudaMemset(d_mdg.ptr, 0, sz_dg * 4);
    cudaMemset(d_vAd.ptr, 0, sz_Ad * 4); cudaMemset(d_vBd.ptr, 0, sz_Bd * 4);
    cudaMemset(d_vAo.ptr, 0, sz_Ao * 4); cudaMemset(d_vBo.ptr, 0, sz_Bo * 4);
    cudaMemset(d_vdg.ptr, 0, sz_dg * 4);

    peak_vram = std::max(peak_vram, sample_used_vram());

    const float one = 1.0f, zero = 0.0f;
    auto upload_window = [&](const TrainWindow& w) -> float {
        cudaMemcpy(d_h_base.ptr, w.feat.h_final_base.data(), (size_t) B * N * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_swiglu.ptr, w.feat.swiglu_act.data(), (size_t) B * I * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_attn.ptr, w.feat.attn_act.data(), (size_t) B * (size_t) attn_in * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_dyn_m.ptr, w.feat.dyn_m_half.data(), (size_t) B * dyn_half * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_dyn_a.ptr, w.feat.dyn_a_half.data(), (size_t) B * dyn_half * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_targets.ptr, w.targets, (size_t) D * sizeof(int32_t), cudaMemcpyHostToDevice);
        float wnorm = 0.0f;
        for (int d = 0; d < D; ++d) {
            if (w.targets[d] >= 0 && w.targets[d] < U) wnorm += h_row_w[d];
        }
        return wnorm;
    };

    auto run_forward = [&](float wnorm, double& out_loss, int& out_hits, int& out_valid) {
        cublasSgemm(blas.h, CUBLAS_OP_T, CUBLAS_OP_N, R, B, I, &one,
                    d_Ad.as<float>(), I, d_swiglu.as<float>(), I, &zero, d_zd.as<float>(), R);
        cublasSgemm(blas.h, CUBLAS_OP_T, CUBLAS_OP_N, N, B, R, &one,
                    d_Bd.as<float>(), R, d_zd.as<float>(), R, &zero, d_dd_mlp.as<float>(), N);
        cublasSgemm(blas.h, CUBLAS_OP_T, CUBLAS_OP_N, R, B, attn_in, &one,
                    d_Ao.as<float>(), attn_in, d_attn.as<float>(), attn_in, &zero, d_zo.as<float>(), R);
        cublasSgemm(blas.h, CUBLAS_OP_T, CUBLAS_OP_N, N, B, R, &one,
                    d_Bo.as<float>(), R, d_zo.as<float>(), R, &zero, d_dd_o.as<float>(), N);

        conv_rmsnorm_fwd_kernel<<<B, 256>>>(
            d_h_base.as<float>(), d_dd_mlp.as<float>(), d_dd_o.as<float>(),
            d_base_m.as<float>(), d_dyn_m.as<float>(),
            d_base_a.as<float>(), d_dyn_a.as<float>(),
            d_norm_w.as<float>(), d_dg.as<float>(),
            d_h_out.as<float>(), d_inv_rms.as<float>(), d_fn.as<float>(),
            N, group, dyn_half, eps);

        cublasSgemm(blas.h, CUBLAS_OP_T, CUBLAS_OP_N, U, D, N, &one,
                    d_W_head.as<float>(), N, d_fn.as<float>(), N, &zero, d_logits.as<float>(), U);

        ce_loss_grad_kernel<<<D, 256>>>(
            d_logits.as<float>(), d_targets.as<int32_t>(), d_row_w.as<float>(),
            wnorm, d_dlogits.as<float>(), d_losses.as<float>(), d_top1.as<int32_t>(), U);

        float h_losses[D] = {};
        int32_t h_hits[D] = {};
        cudaMemcpy(h_losses, d_losses.ptr, sizeof(h_losses), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_hits, d_top1.ptr, sizeof(h_hits), cudaMemcpyDeviceToHost);
        out_loss = 0.0;
        out_hits = 0;
        out_valid = 0;
        for (int d = 0; d < D; ++d) {
            if (h_hits[d] >= 0) {
                out_loss += (double) h_losses[d];
                out_hits += h_hits[d];
                ++out_valid;
            }
        }
    };

    // 11. MANDATORY STEP-0 PARITY CHECK against LastLayerFeatures::fn_ref.
    {
        const TrainWindow& w0 = windows[train_idx[0]];
        const float wnorm = upload_window(w0);
        double loss0 = 0.0;
        int hits0 = 0, valid0 = 0;
        run_forward(wnorm, loss0, hits0, valid0);
        std::vector<float> h_fn((size_t) D * (size_t) N);
        cudaMemcpy(h_fn.data(), d_fn.ptr, h_fn.size() * 4, cudaMemcpyDeviceToHost);
        float max_abs = 0.0f;
        for (size_t k = 0; k < h_fn.size(); ++k) {
            max_abs = std::max(max_abs, std::fabs(h_fn[k] - w0.feat.fn_ref[k]));
        }
        res.step0_parity_max_abs = max_abs;
        if (max_abs >= 1e-4f) {
            return finish_err("drafter trainer: step-0 parity check failed (max_abs=" +
                              std::to_string(max_abs) + " >= 1e-4)");
        }
    }

    auto eval_split = [&](const std::vector<size_t>& split, double& avg_loss, double& top1_acc) {
        double sum_loss = 0.0;
        int sum_hits = 0, sum_valid = 0;
        for (size_t wi : split) {
            const float wnorm = upload_window(windows[wi]);
            double l = 0.0;
            int h = 0, v = 0;
            run_forward(wnorm, l, h, v);
            sum_loss += l;
            sum_hits += h;
            sum_valid += v;
        }
        avg_loss = split.empty() ? 0.0 : (sum_loss / (double) split.size());
        top1_acc = (sum_valid > 0) ? ((double) sum_hits / (double) sum_valid) : 0.0;
    };

    double tr_top1_tmp = 0.0;
    eval_split(train_idx, res.train_loss_init, tr_top1_tmp);
    eval_split(val_idx, res.val_loss_init, res.val_top1_init);

    // 12. Optimization loop (exact analytic backward + gradient clip norm 1.0 + AdamW).
    const int kBatch = (int) std::min<size_t>(8, train_idx.size());
    size_t cursor = 0;
    for (int step = 1; step <= cfg.steps; ++step) {
        cudaMemset(d_gAd.ptr, 0, sz_Ad * 4);
        cudaMemset(d_gBd.ptr, 0, sz_Bd * 4);
        cudaMemset(d_gAo.ptr, 0, sz_Ao * 4);
        cudaMemset(d_gBo.ptr, 0, sz_Bo * 4);
        cudaMemset(d_gdg.ptr, 0, sz_dg * 4);

        const float inv_bs = 1.0f / (float) kBatch;
        for (int bi = 0; bi < kBatch; ++bi) {
            const size_t wi = train_idx[cursor % train_idx.size()];
            ++cursor;
            const float wnorm = upload_window(windows[wi]);
            double l = 0.0;
            int h = 0, v = 0;
            run_forward(wnorm, l, h, v);

            // d_fn = d_logits @ W_head_sub
            cublasSgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, N, D, U, &inv_bs,
                        d_W_head.as<float>(), N, d_dlogits.as<float>(), U, &zero, d_dfn.as<float>(), N);

            // RMSNorm backward (row 0 of d_h stays zero).
            cudaMemset(d_dh.ptr, 0, (size_t) B * N * 4);
            rmsnorm_bwd_kernel<<<D, 256>>>(
                d_dfn.as<float>(), d_h_out.as<float>(), d_inv_rms.as<float>(),
                d_norm_w.as<float>(), d_dg.as<float>(), d_dh.as<float>(), d_gdg.as<float>(), N);

            // Conv transpose backward.
            const int conv_blk = (B * N + 255) / 256;
            conv_bwd_kernel<<<conv_blk, 256>>>(
                d_dh.as<float>(), d_base_m.as<float>(), d_dyn_m.as<float>(),
                d_base_a.as<float>(), d_dyn_a.as<float>(),
                d_g_dmlp.as<float>(), d_g_do.as<float>(), B, N, group, dyn_half);

            // Low-rank down_proj backward.
            cublasSgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_T, R, N, B, &one,
                        d_zd.as<float>(), R, d_g_dmlp.as<float>(), N, &one, d_gBd.as<float>(), R);
            cublasSgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, R, B, N, &one,
                        d_Bd.as<float>(), R, d_g_dmlp.as<float>(), N, &zero, d_dzd.as<float>(), R);
            cublasSgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_T, I, R, B, &one,
                        d_swiglu.as<float>(), I, d_dzd.as<float>(), R, &one, d_gAd.as<float>(), I);

            // Low-rank o_proj backward.
            cublasSgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_T, R, N, B, &one,
                        d_zo.as<float>(), R, d_g_do.as<float>(), N, &one, d_gBo.as<float>(), R);
            cublasSgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, R, B, N, &one,
                        d_Bo.as<float>(), R, d_g_do.as<float>(), N, &zero, d_dzo.as<float>(), R);
            cublasSgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_T, attn_in, R, B, &one,
                        d_attn.as<float>(), attn_in, d_dzo.as<float>(), R, &one, d_gAo.as<float>(), attn_in);
        }

        // Global L2 gradient clipping at norm 1.0.
        cudaMemset(d_gnorm.ptr, 0, sizeof(float));
        sum_sq_kernel<<<64, 256>>>(d_gAd.as<float>(), d_gnorm.as<float>(), sz_Ad);
        sum_sq_kernel<<<64, 256>>>(d_gBd.as<float>(), d_gnorm.as<float>(), sz_Bd);
        sum_sq_kernel<<<64, 256>>>(d_gAo.as<float>(), d_gnorm.as<float>(), sz_Ao);
        sum_sq_kernel<<<64, 256>>>(d_gBo.as<float>(), d_gnorm.as<float>(), sz_Bo);
        sum_sq_kernel<<<16, 256>>>(d_gdg.as<float>(), d_gnorm.as<float>(), sz_dg);
        float gnorm_sq = 0.0f;
        cudaMemcpy(&gnorm_sq, d_gnorm.ptr, sizeof(float), cudaMemcpyDeviceToHost);
        const float gnorm = std::sqrt(std::max(0.0f, gnorm_sq));
        const float gscale = (gnorm > 1.0f) ? (1.0f / gnorm) : 1.0f;

        const float bc1 = 1.0f - std::pow(0.9f, (float) step);
        const float bc2 = 1.0f - std::pow(0.999f, (float) step);
        auto step_param = [&](DevBuf& p, DevBuf& g, DevBuf& m, DevBuf& v, size_t n) {
            const int blocks = (int) ((n + 255) / 256);
            adamw_kernel<<<blocks, 256>>>(p.as<float>(), g.as<float>(), m.as<float>(), v.as<float>(),
                                          n, cfg.lr, cfg.weight_decay, gscale, bc1, bc2);
        };
        step_param(d_Ad, d_gAd, d_mAd, d_vAd, sz_Ad);
        step_param(d_Bd, d_gBd, d_mBd, d_vBd, sz_Bd);
        step_param(d_Ao, d_gAo, d_mAo, d_vAo, sz_Ao);
        step_param(d_Bo, d_gBo, d_mBo, d_vBo, sz_Bo);
        step_param(d_dg, d_gdg, d_mdg, d_vdg, sz_dg);
        res.steps_run = step;
    }

    cudaDeviceSynchronize();
    eval_split(train_idx, res.train_loss_final, tr_top1_tmp);
    eval_split(val_idx, res.val_loss_final, res.val_top1_final);
    peak_vram = std::max(peak_vram, sample_used_vram());
    res.peak_vram_bytes = peak_vram;

    // 13. Copy trained deltas to host and merge atomically into out_path.
    std::vector<float> h_Bd(sz_Bd), h_Bo(sz_Bo), h_dg(sz_dg);
    cudaMemcpy(h_Ad.data(), d_Ad.ptr, sz_Ad * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_Bd.data(), d_Bd.ptr, sz_Bd * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_Ao.data(), d_Ao.ptr, sz_Ao * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_Bo.data(), d_Bo.ptr, sz_Bo * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_dg.data(), d_dg.ptr, sz_dg * 4, cudaMemcpyDeviceToHost);

    if (!df2_merge_pack_deltas(cfg.base_drafter_path, cfg.out_path,
                               last_prefix + "mlp.down_proj.weight", h_Ad, h_Bd, R,
                               last_prefix + "self_attn.o_proj.weight", h_Ao, h_Bo, R,
                               h_dg, err)) {
        return finish_err(err);
    }

    res.ok = true;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    return true;
}

}  // namespace hydragen
