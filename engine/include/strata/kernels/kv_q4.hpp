// include/strata/kernels/kv_q4.hpp - Q4_0 KV storage with Walsh-Hadamard rotation for the QSA layers (`--kv q4_0`).
//
// From PR #21 (code-martin). K and V are rotated by the orthonormal 256-point Hadamard matrix H before they are
// quantized to ggml's q4_0 (32 values per block: an fp16 scale + 16 bytes of 4-bit codes, 144 B per head per cell,
// 576 B per cell for K and V of both heads, vs 1,056 B in INT8). The rotation spreads a head's outlier channels
// over all 256 dimensions, which is what makes 4 bits usable. The query is rotated the same way, so
// <Hq, Hk> = <q, k> and the scores are unchanged, and the attention output (a mix of rotated values) is rotated
// back with H (self-inverse). What is lossy is the 4-bit rounding itself: measured, not assumed, in
// bench/results/2026-09-27-kv-q4.
//
// With KV streaming (--kv-resident) the codes live in the host copy and the resident slots like INT8's (KvHostPools
// k_q4/v_q4, the same block granule), so both options combine.
#pragma once

#include "strata/kernels/qsa.hpp"

#include <cstdint>

namespace strata::kernels {

inline constexpr int QK4_0 = 32;

#pragma pack(push, 1)
struct block_q4_0 {
    uint16_t d;             // scale (fp16 bits)
    uint8_t qs[QK4_0 / 2];  // 32 4-bit codes: element j in the low nibble of qs[j], j + 16 in the high one
};
#pragma pack(pop)

static_assert(sizeof(block_q4_0) == 18, "block_q4_0 must be 18 bytes");

/// Bytes per cell and KV head: 8 blocks of 32 for head_dim 256 -> 144.
inline uint64_t kv_q4_bytes_per_head(int head_dim) { return (uint64_t) (head_dim / QK4_0) * sizeof(block_q4_0); }

/// Bytes per cell (one token, one layer): K and V of every KV head.
inline uint64_t kv_q4_bytes_per_cell(const QsaShapes& s) {
    return (uint64_t) s.n_head_kv * kv_q4_bytes_per_head((int) s.head_dim) * 2;
}

/// Orthonormal Fast Walsh-Hadamard Transform of rows of 256 floats (scale 1/16): its own inverse.
void fwht256_cuda(const float* src, float* dst, int64_t n_rows, void* stream);
inline void fwht256_inplace_cuda(float* data, int64_t n_rows, void* stream) { fwht256_cuda(data, data, n_rows, stream); }

/// Append the (already rotated) cell at step[kStepPos]. With a host copy (KV streaming) it is written there too,
/// and to VRAM only if its block is resident.
void kv_append_q4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host = nullptr);

void kv_append_q4_steps(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                        int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                        void* stream, const KvHostPools* host = nullptr);

/// The prompt path: T consecutive (rotated) cells from pos0, K/V [T, n_head_kv, 256]; also into `stage` (identity
/// layout, the one-layer staging pool of a streamed session) when given.
void kv_append_q4(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T, const float* K,
                  const float* V, const QsaShapes& s, void* stream, const KvHostPools* host = nullptr,
                  const KvHostPools* stage = nullptr);

/// Gather step[kStepWidth] cells named by `ids` into FP16 scratch [id][kv_head][head_dim] (still rotated).
void kv_gather_q4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                       const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                       uint16_t* v_scratch, void* stream);

// ---- M14 (§590): the SPLIT-plane 4-bit postures -------------------------------------------------------------
//
// The four functions below write the same Q4_0 quantizer (`q4_group`: d = (value of largest |x|) / -8,
// q = clamp(trunc(x/d + 8.5), 0, 15), the deterministic group maximum) into SPLIT PLANES instead of llama.cpp's
// packed `block_q4_0`: the codes of every row in one contiguous array, the scales in another.  A row's 128 code
// bytes hold 256 values, element j in the LOW nibble of byte j and element j + 16 in the HIGH nibble of byte j -
// the identical nibble law `block_q4_0::qs` uses, which is what lets the attention kernels read the two layouts
// with the same unpacking - and 8 fp16 scales per row, one per 32 values.  The planes are power-of-two sized
// (128 B and 16 B per row for head_dim 256), so a 64-token page tiles the driver's 2 MiB physical chunk exactly,
// which the packed 18-byte block cannot do (see arch_adapter.hpp's KvFormat note); the pool, the BasinKV host
// arena and StateIOService therefore need no new layout law.
//
// Per cell and KV head the split planes cost 128 + 16 = 144 B, byte for byte what the packed block costs, so the
// engine's memory ledger does not change shape: K4V4 is 576 B per cell (2 KV heads, K and V), K8V4 is 816 B
// (int8 K: 256 codes + 4 fp16 scales; nibble V: 128 + 8).
//
// The rotation contract is the packed postures' (kv_q4.hpp above): K4V4 quantizes ROTATED K and V, so the caller
// rotates q and rotates the attention output back with H; K8V4 leaves K unrotated INT8 and quantizes ROTATED V,
// so the caller only rotates the output back (layer.cpp `st.kv_rot || st.kv_hybrid`).  These writers quantize what
// they are handed: `kcur`/`vcur` (or `K`/`V`) are already in the posture's own basis.

/// The host mirror (KV streaming) and the prompt path's staging pool of the four SPLIT planes: the same four
/// arrays `QsaAttnPools`'s `k_q`/`v_q`/`k_scale`/`v_scale` and its four `host_*` fields point at when
/// `kv_q4_split` is non-zero.  NOT `KvHostPools`'s `k_q4`/`v_q4` pair: those carry the packed block_q4_0 posture,
/// and a split page is not a sequence of 18-byte blocks.
struct KvSplitHostPools {
    int8_t* k_codes = nullptr;    ///< [block][kv_head][page_size][head_dim / 2] nibbles
    int8_t* v_codes = nullptr;
    uint16_t* k_scale = nullptr;  ///< [block][kv_head][page_size][head_dim / 32] fp16
    uint16_t* v_scale = nullptr;
    bool present() const { return k_codes != nullptr; }
};

/// Bytes of one SPLIT 4-bit plane per cell and KV head: head_dim/2 code bytes plus head_dim/32 fp16 scales.
inline uint64_t kv_q4_split_bytes_per_head(int head_dim) {
    return (uint64_t) (head_dim / 2) + (uint64_t) (head_dim / QK4_0) * 2;
}

/// The symmetric posture (K4V4): both planes nibbles with one fp16 scale per 32 values.  Graph-capturable like
/// `kv_append_q4_steps`: the position and the page come from device memory, the VRAM page is written only when
/// `page_table[pos / page_size] >= 0`, and the host copy (when given) is always written.
void kv_append_q4_split_steps(int8_t* k_codes, int8_t* v_codes, uint16_t* k_scale, uint16_t* v_scale,
                              const int32_t* page_table, const int32_t* step, int step_stride, int n_steps,
                              const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                              const KvSplitHostPools* host = nullptr);
void kv_append_q4_split_step(int8_t* k_codes, int8_t* v_codes, uint16_t* k_scale, uint16_t* v_scale,
                             const int32_t* page_table, const int32_t* step, const float* kcur, const float* vcur,
                             const QsaShapes& s, void* stream, const KvSplitHostPools* host = nullptr);

/// The prompt path: T consecutive cells from pos0, K/V [T, n_head_kv, 256]; also into `stage` (identity layout,
/// the one-layer staging pool of a streamed session) when given.
void kv_append_q4_split(int8_t* k_codes, int8_t* v_codes, uint16_t* k_scale, uint16_t* v_scale,
                        const int32_t* page_table, int64_t pos0, int64_t T, const float* K, const float* V,
                        const QsaShapes& s, void* stream, const KvSplitHostPools* host = nullptr,
                        const KvSplitHostPools* stage = nullptr);

/// The asymmetric posture (K8V4): K stays INT8 with one fp16 scale per 64 values - `kv_q8.hpp`'s quantizer,
/// `scale = fp16(max|x| / 127)`, `code = clamp(rint(x / scale), -127, 127)` against the STORED scale, one 64-value
/// group per block - and V is the split nibble plane above.  Two launches, the way the shipped hybrid append
/// already runs its three (`kv_stream.hpp` `kv_hybrid_k_half` / `kv_hybrid_v_half`).
void kv_append_k8v4_split_steps(int8_t* k_codes, int8_t* v_codes, uint16_t* k_scale, uint16_t* v_scale,
                                const int32_t* page_table, const int32_t* step, int step_stride, int n_steps,
                                const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                                const KvSplitHostPools* host = nullptr);
void kv_append_k8v4_split_step(int8_t* k_codes, int8_t* v_codes, uint16_t* k_scale, uint16_t* v_scale,
                               const int32_t* page_table, const int32_t* step, const float* kcur, const float* vcur,
                               const QsaShapes& s, void* stream, const KvSplitHostPools* host = nullptr);

void kv_append_k8v4_split(int8_t* k_codes, int8_t* v_codes, uint16_t* k_scale, uint16_t* v_scale,
                          const int32_t* page_table, int64_t pos0, int64_t T, const float* K, const float* V,
                          const QsaShapes& s, void* stream, const KvSplitHostPools* host = nullptr,
                          const KvSplitHostPools* stage = nullptr);

}  // namespace strata::kernels
