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

/// §333: resolve this window's RESIDENT share into the grouped kernel's plan arrays ON THE DEVICE.
///
/// The shipped decode path builds that plan on the host: the router's ids cross to the host, the expert pool's
/// plan sink writes counts/start/dst/tok/ptr, and the block crosses back before native_expert_grouped can start.
/// The §332 anatomy priced that round-trip at 7.82 ms of host wait per T=1 token against 0.51 ms of actual
/// transfer, and found that about half the T=1 layer-windows have no CPU miss at all and pay it anyway.  Both
/// inputs are already on the device - ids_dev_ from the router, res_dev_ from the §331f residency mirror - so
/// this kernel writes the same arrays where they live and the launch is issued beside the publish.
///
/// One group per routed entry, an entry's group EMPTY (start[g] == start[g+1]) when its expert is not resident:
/// native_expert_grouped reads its counts on the device and skips an empty group, so a window with no resident
/// expert is a legal launch that does nothing rather than a wait.  Nothing here waits on host state - the miss
/// list is a report the host reads at its own pace, never a gate on this launch.
///
/// Addressing is the shipped writer's, verbatim (expert_source.cpp:5097-5104): the blob is
/// `cache_base + (slot_off ? slot_off[slot] : slot * blob_bytes)`, with cache_base = ExpertCache::device_slot(0).
/// A slot outside [0, n_slots) counts as a miss, so a stale mirror can never aim the kernel at memory the tier
/// does not own.
struct HitPlan {
    const int32_t* ids;              ///< device: the router's n_entries expert ids (ids_dev_)
    const int32_t* res_row;          ///< device: this layer's residency row (n_expert int32; <0 = not resident)
    int n_expert;                    ///< entries in res_row
    int n_slots;                     ///< the arena's slot count: a slot at or above it is treated as a miss
    int n_entries;                   ///< rows * K, at most cap
    int K;                           ///< top-k: entry i belongs to window row i / K
    unsigned long long cache_base;   ///< the tier arena's device base (ExpertCache::device_slot(0))
    unsigned long long blob_bytes;   ///< bytes per slot when the arena is fixed-stride
    const unsigned long long* slot_off;  ///< device: per-slot offsets, or null for a fixed-stride arena
    int32_t* counts;                 ///< device plan: [0] groups, [1] entries, [2] PCIe groups, [3] pad
    int32_t* start;                  ///< device plan: cap+1 group starts
    int32_t* dst;                    ///< device plan: cap entry rows (the hit_out/parts row index)
    int32_t* tok;                    ///< device plan: cap entry tokens (the window row)
    unsigned long long* ptr;         ///< device plan: cap group blob addresses
    int32_t* miss;                   ///< device: [0] miss count, [1..cap] the miss entry indices, in order
    int cap;                         ///< the plan block's capacity (kWindowMaxT * K)
};

/// One thread block, one pass, no atomics: identical ids and residency produce identical plan bytes.
bool resolve_hit_plan(const HitPlan& p, cudaStream_t s);

}  // namespace v2k
}  // namespace hydragen
