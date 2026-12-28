// include/strata/kernels/qsa_decode_attn.hpp - plan v0.3 P3/P7: split-K decode attention over the selected cells.
//
// The first attention kernel runs one block per query head (24 blocks on a 48-SM part), reads each key row with one
// thread (uncoalesced) and walks every selected cell serially for the values; at a 4K context (2,051 selected
// cells) that costs ~0.3-0.5 ms per QSA layer.  This one reads the KV POOLS directly through the page table and the
// selection ids (no gather copy), in chunks of CHUNK cells per block, and serves all `n_head / n_head_kv` query
// heads that share a KV head from one read of the chunk:
//
//     grid (ceil(cap / CHUNK), n_head_kv):  s = q.k * scale for 12 heads x CHUNK cells, chunk max m and sum l,
//                                           acc = p . V  ->  partials
//     grid (n_head):                        merge the chunks with the usual log-sum-exp rescale
//
// FP16 pools or INT8 pools (codes + fp16 scale per 64 values, `kv_q8.hpp`).  The grid is sized by the capacity;
// the real count comes from `step[kStepWidth]` as for every other capturable QSA kernel.
#pragma once

#include "strata/kernels/qsa.hpp"

#include <cstdint>

namespace strata::kernels {

struct QsaAttnPools {
    const uint16_t* k_pool = nullptr;   ///< fp16 [page][kv_head][page_size][head_dim], or null when int8
    const uint16_t* v_pool = nullptr;
    // M14 (§590): the four KV planes carry TWO layouts, chosen by `kv_q4_split` below.  With it 0 they are the
    // shipped ones (int8 codes, one fp16 scale per 64 values).  With it 2 (split K8V4) the K pair stays the shipped
    // int8 pair and the V pair is the nibble plane with a scale per 32 values.  With it 3 (split K4V4) `k_q`/`v_q`
    // hold 4-bit NIBBLES - head_dim/2 bytes per row, element j in the low nibble of byte j and j + 16 in the high
    // one - and `k_scale`/`v_scale` one fp16 per 32 values (head_dim/32 entries per row).
    const int8_t* k_q = nullptr;        ///< int8 codes, same layout; 4-bit nibbles when `kv_q4_split` is 2 or 3
    const int8_t* v_q = nullptr;
    const uint16_t* k_scale = nullptr;  ///< fp16 [page][kv_head][page_size][head_dim / 64]; / 32 when split
    const uint16_t* v_scale = nullptr;
    const uint8_t* k_q4 = nullptr;      ///< q4_0 block_q4_0 [page][kv_head][page_size][head_dim / 32 * 18]
    const uint8_t* v_q4 = nullptr;
    const int32_t* page_table = nullptr;
    // §353 M2-B BasinKV: the mapped-pinned HOST arena of the SPILLED pages, one arena per QSA layer with the
    // layout of the four fields above.  A page-table entry <= -2 names host slot h = -(page + 2); entries
    // >= 0 and the -1 mask mean exactly what they meant.  All four stay null on every path that has no
    // spilled pages, and a null posture costs nothing at the load: the host loads are compiled into a
    // separate kernel instantiation, not into a branch the shipped kernels pay.
    const int8_t* host_k_q = nullptr;
    const int8_t* host_v_q = nullptr;
    const uint16_t* host_k_scale = nullptr;
    const uint16_t* host_v_scale = nullptr;
    // §374 (A): the host-read proof counter.  A spilled page must be PROVEN to be read through the host arena,
    // not silently masked: the probe wires a device counter here and asserts it moved (decode and prompt legs
    // separately).  serve passes nullptr, and a null counter costs the shipped kernels nothing - the increment
    // lives only in the HOST=true instantiation's page <= -2 branch.
    unsigned long long* host_reads = nullptr;
    // M14 (§590): the SPLIT-PLANE 4-bit postures.  0 (every shipped call) means the pointers above mean what they
    // always meant, and the kernel mode is derived from which of them are null exactly as before.  A non-zero
    // value names the posture directly, because no pointer-nullness test can tell a nibble plane from an int8 one:
    //   2 = split K8V4 - K int8 with a scale per 64 values, V nibbles with one per 32
    //   3 = split K4V4 - both K and V are nibble planes with one fp16 scale per 32 values
    // Which kernel mode each file maps them to is written in that file: the decode and prompt kernels number their
    // modes differently, and both already use 2 and 3 for the PACKED block_q4_0 postures.
    // A non-zero posture requires k_q, v_q, k_scale and v_scale (and, for a spilled/BasinKV call, the four
    // host_* fields) to be set; the entry points that take it refuse an incomplete one.
    uint8_t kv_q4_split = 0;
};

/// Batch windows: every query's own K/V pools - query z reads p[z] (z < n).  n = 0: the call's one `pools`.
inline constexpr int kAttnRowsMax = 8;
struct QsaAttnPoolsRows {
    QsaAttnPools p[kAttnRowsMax];
    int n = 0;
};

/// Scratch floats for `cap` selected cells: partial accumulators, maxima and sums.
uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s);

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream);

/// Plan v0.3 P5: `n_q` queries at once, each with its own selection: q [n_q, n_head, 256], ids [n_q, cap], steps
/// [n_q, kStepCount], attn [n_q, n_head, 256]; scratch is `n_q` times the single-query size.
void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);

/// Up to this many queries of different slots in one qsa_decode_attn_slots call.
constexpr int kQsaAttnMaxSlots = 8;

/// One KV pool set per query of a qsa_decode_attn_slots call (passed by value as a kernel argument).
struct QsaAttnSlotPools {
    QsaAttnPools p[kQsaAttnMaxSlots];
};

/// qsa_decode_attn_batch for `n_q` queries that each attend over their OWN pools (`pools.p[i]`, one KV cache per batch
/// slot): one launch instead of one call per query, every block computing exactly what the per-query call computes.
/// The pools must all have one KV format. False (nothing launched) where the per-query call would run another kernel
/// (n_q > kQsaAttnMaxSlots, mixed formats, the pre-sm_75 / gfx103x or gfx906 variants): the caller loops instead.
bool qsa_decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);
/// For src/kernels/qsa_merge_daily_parity.cpp only: qsa_decode_attn_batch's two passes apart, whatever the environment
/// says.  `chunks_only` runs the chunk pass into `scratch` with `daily_chunk` 0: attn_chunk_kernel (upstream's default),
/// 1: the Daily's (attn_chunk_kernel_pre75, what STRATA_ATTN_DAILY=1 picks on CUDA).  `merge_only` merges those
/// partials with `v2` 0: attn_merge_kernel, 1: attn_merge_v2_kernel (STRATA_ATTN_MERGE_V2, on with STRATA_ATTN_DAILY).
/// Width must not exceed an unaligned cap (the chunk pass keeps its upstream contract); for aligned caps the grid
/// bounds widths above cap.  One input can go through every pair and the outputs be compared bit for bit.
void qsa_decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk,
                                 void* stream);
void qsa_decode_attn_merge_only(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch,
                                float* attn, int64_t n_q, int v2, void* stream);
/// qsa_decode_attn_batch for up to kAttnRowsMax queries of DIFFERENT sequences (batch slots), query z attending
/// over rows.p[z] - one launch instead of one per query, the same per-query arithmetic (bit-identical outputs).
void qsa_decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);

}  // namespace strata::kernels
