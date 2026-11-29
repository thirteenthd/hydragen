// include/strata/kernels/kv_stream.hpp - KV streaming for the QSA layers (docs/kv-streaming-design.md).
//
// A streamed QSA layer keeps its AUTHORITATIVE K/V in pinned, device-mapped host memory, laid out exactly as a
// fully resident pool with the identity page table would be. VRAM holds a pool of `n_slots` pages (one page =
// `page_size` = 4 cells = one indexer block, all KV heads, K and V: 4,224 B in int8), and the page table becomes a
// RESIDENCY MAP: `page_table[block]` is the slot holding that block, or -1.
//
// Every reader (`qsa_decode_attn_*`, `kv_gather_*`) is unchanged: it goes through the page table as before. What
// changes is that after the selection and before the attention, `kv_stream_resolve` makes every block the
// selection names resident - on device, inside the captured graphs:
//   1. one block of 1,024 threads walks the selected ids: a resident block gets this call's epoch and its clock
//      reference bit, a missing block is claimed once (page_table -1 -> -2) into a miss list;
//   2. the same block picks one victim slot per miss with a CLOCK sweep (second chance) that never takes a slot
//      this call uses, re-points the page table (old block -> -1, new block -> slot);
//   3. a copy kernel reads the missed blocks from the host copy (zero-copy, over PCIe) into their slots.
// Writers (`kv_append_*`) write the host copy always, and the slot only if the block is resident, so the slots
// never go stale and nothing needs invalidating - not after a rejected draft, not on a conversation-cache resume.
//
// A RING (the MTP drafter, which only ever reads its last `window` cells) uses the same host copy with a static
// table `block -> block % n_slots` and no resolve: the ring is refilled from the host copy on a resume.
#pragma once

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace strata::kernels {

/// The host copy of one layer's K/V: device-mapped pointers (UVA) into pinned memory, identity layout
/// `[block][kv_head][page_size][head_dim]`. All null when the layer is fully resident.
struct KvHostPools {
    uint16_t* k_pool = nullptr;   ///< fp16 mode
    uint16_t* v_pool = nullptr;
    int8_t* k_q = nullptr;        ///< int8 mode: codes
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;  ///< int8 mode: fp16 scale per 64 values
    uint16_t* v_scale = nullptr;
    uint8_t* k_q4 = nullptr;      ///< q4_0 mode (kv_q4.hpp): block_q4_0 codes, 144 B per cell and head
    uint8_t* v_q4 = nullptr;
    bool present() const { return k_pool != nullptr || k_q != nullptr || k_q4 != nullptr; }
};

/// The KV storage format, for the functions below that move whole blocks (`fmt`): fp16, int8 (+ scales), q4_0, and
/// K8V4 (`--kv k8v4`: K as int8 codes + scales, V as rotated q4_0 - three runs, `k_q`, `k_scale`, `v_q4`).
/// (A bool `int8` argument still reads as kKvF16 / kKvInt8.)  kKvHybrid is 3, the number conversation snapshots
/// already give K8V4.
enum KvFormat : int { kKvF16 = 0, kKvInt8 = 1, kKvQ4 = 2, kKvHybrid = 3 };

/// K8V4's halves as the single-format append kernels see them, so a hybrid layer's host copy (and the prompt path's
/// staging pool) is written by the same calls that write its VRAM pools: K is "int8 whose V is K", V is "q4_0 whose
/// K is V" - the folded duplicate the hybrid appends already make (layer.cpp).  Both fields of a half point at the
/// same array on purpose: the kernels test the K-side pointer for presence and pick K or V per lane.
inline KvHostPools kv_hybrid_k_half(const KvHostPools& h) {
    KvHostPools r;
    r.k_q = h.k_q; r.v_q = h.k_q; r.k_scale = h.k_scale; r.v_scale = h.k_scale;
    return r;
}
inline KvHostPools kv_hybrid_v_half(const KvHostPools& h) {
    KvHostPools r;
    r.k_q4 = h.v_q4; r.v_q4 = h.v_q4;
    return r;
}

/// The residency map of a streamed layer, all device memory at fixed addresses (the graphs bake them in).
/// cow-m1d: one registered streamed state, scanned by resolve for join-at-fetch. Only `conv` mutates
/// after init, and only as a single 4-byte aligned store, so a concurrent scan never sees a torn entry.
struct CowPeer {
    int32_t conv = -1;      ///< fork lineage; -1: not in any lineage, never joins and never joined
    int32_t hhead = 0;      ///< join headroom: joined pins cost the FETCHER's window, so a range takes at most this many foreign joins (device-atomic; the host seeds it at init/reset)
    int32_t ord = 0;        ///< QSA ordinal: the join target must share the layer arena
    int32_t base = 0;       ///< slot_base of the state's arena range
    int32_t n_slots = 0;
    int32_t n_blocks = 0;   ///< its table's length
    int32_t* pt = nullptr;  ///< its page table (null: entry free)
    int32_t floor = 0x7FFFFFFF;  ///< cow-m1e: byte-identity floor in COMPLETE pages: blocks >= floor
                                 ///< diverge across the lineage (each member generates its own tail), so
                                 ///< no sharing path may name them. Lowered by every fork of the lineage.
};

/// cow-m1e: a lineage hint table (one of kCowLinTabs rolling tables per arena): block -> the block's
/// shared-region slot, -1 never fetched there, -2 fetch in flight. A map consults the table indexed
/// by its registry conv % kCowLinTabs, so one table serves the whole fork lineage; the host zeroes
/// it when a tab slot is handed to a new lineage (stale hints from a dead lineage would only cost a
/// rollback round-trip, never a corruption).
inline constexpr int kCowLinTabs = 16;

struct KvStreamMap {
    int32_t* page_table = nullptr;  ///< (n_blocks,) block -> slot, or -1
    int32_t* slot_block = nullptr;  ///< (n_slots,) slot -> block, or -1
    int32_t* slot_stamp = nullptr;  ///< (n_slots,) the resolve epoch that last used the slot
    int32_t* slot_ref = nullptr;    ///< (n_slots,) clock reference bit
    int32_t* ctl = nullptr;         ///< kKvCtlInts: epoch, hand, misses of the last call, overflow, u64 counters
    int32_t* miss_block = nullptr;  ///< (n_slots,)
    int32_t* miss_slot = nullptr;   ///< (n_slots,)
    int64_t n_blocks = 0;
    int64_t n_slots = 0;
    /// cow-m1: this map's local slot j names pool page (slot_base + j) in the layer's global arena;
    /// 0: the pool is private and the identity holds. Set once at state init; graph-baked.
    int64_t slot_base = 0;
    /// cow-m1: (arena capacity,) refcounts over arena pages, host-managed (fork/release), device-read by
    /// the clock sweep: a slot named by another session's table (use > 1) is never taken as its owner's victim.
    int* slot_use = nullptr;
    /// cow-m1d: join-at-fetch registry (arena-global device array, entries registered at state init).
    CowPeer* reg = nullptr;
    int reg_n = 0;
    unsigned long long* join_ctr = nullptr;   ///< telemetry: joins of this arena
    /// cow-m1e: the per-lineage shared region at the arena's far end: slots [shared_base,
    /// shared_base + n_shared) owned by NO session window. A lineage member missing a cold block
    /// consults its hint table first: a sibling's fetched page is adopted with a refcount pin (one
    /// host->VRAM copy per LINEAGE, not per window), and a block nobody fetched claims the hint so
    /// the fetch lands on a region slot whose eviction clock is the region's own sweep. A region
    /// slot is victimizable only while slot_use == 0: no live table entry names it, hence no gather
    /// can be reading it - the PIN LAW holds by construction and pinning a shared page costs no
    /// session window anything. Null/zero when sharing is off: every code path degrades to M-C1d.
    int32_t* lin_all = nullptr;       ///< (kCowLinTabs, n_blocks) rolling lineage hint tables
    int32_t shared_base = 0;          ///< arena-global slot index where the region starts
    int32_t n_shared = 0;             ///< 0: sharing off for this map
    int32_t* sblk = nullptr;          ///< (n_shared,) shared slot -> block it holds, or -1
    int32_t* sst  = nullptr;          ///< (n_shared,) epoch stamp (per-map epochs: aliasing only skips a candidate, conservative)
    int32_t* srf  = nullptr;          ///< (n_shared,) clock reference bit
    /// §235 tail-slot pin law: (n_shared,) the hint tab slot (conv % kCowLinTabs) that armed sblk[j].
    /// When a region slot is re-armed, the OLD block's hint must die in the PREVIOUS owner's tab —
    /// clearing it in the claimer's tab left the old lineage's hint dangling at a slot whose bytes
    /// were about to move, and that lineage then adopted foreign KV. Also the adoption revalidation:
    /// a joiner pins only when sblk/sconv still name its block in its own tab. -1: never armed.
    int32_t* sconv = nullptr;
    int32_t* miss_sh = nullptr;       ///< (n_slots,) blocks whose lineage fetch this call claimed
    int32_t* miss_sh_slot = nullptr;  ///< (n_slots,) their arena-global slots (same slot_base basis as miss_slot)
    unsigned long long* sh_ctr = nullptr; ///< telemetry: committed lineage fetches
};

inline constexpr int kKvCtlInts = 16;   ///< [0] epoch [1] hand [2] misses [3] overflow; u64 at [4] misses, [6] lookups, [8] calls
/// Bytes of the map's arrays besides the page table (which the state already has): 5 per-slot ints + ctl.
inline uint64_t kv_stream_map_bytes(int64_t n_slots) { return (uint64_t) n_slots * 4 * 7 + kKvCtlInts * 4; }   // cow-m1e: + miss_sh, miss_sh_slot

/// Every block evicted: page table all -1, slots free, counters zero.
void kv_stream_reset(const KvStreamMap& m, void* stream);

/// cow-m1d: after a host-side admission splice: re-hold every spliced entry whose source still names the
/// same page (device atomicAdd, racing no host read-modify-write), revert the rest to cold. And before a
/// map reset: drop the holds this map pins on foreign pages. Both grid-stride table scans.
void kv_stream_cow_fork_join(const KvStreamMap& to, const KvStreamMap& from, void* stream);
void kv_stream_cow_release(const KvStreamMap& m, void* stream);
// P2-C.6: pin drop + cold (-1) of the borrowed entries, for holders that survive their pins.
void kv_stream_cow_release_cold(const KvStreamMap& m, void* stream);
// P2-C.6 (zombie cure): drop one table's pins on a named arena range, colding the entries.
void kv_stream_cow_unpin_range(int32_t* pt, long long n_blocks, int* use,
                               long long base, long long n, void* stream);

/// Make every block named by the selections of `n_q` queries resident (ids [n_q][cap], width from
/// steps[q * kStepCount + kStepWidth]). Capturable. `n_slots` must hold the distinct blocks of one call
/// (n_q x (cap / page_size + 2)); a call that cannot sets ctl[3] (see `kv_stream_counters`).
void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream);

/// Multi-slot grouped KV resolve: resolves up to kKvResolveMaxGroups distinct streamed slots in
/// one resolve launch (`grid = ng`) and one copy launch (`grid = (copy_x, ng)`). Every group in `g` MUST name a
/// distinct KvStreamMap (cross-slot disjointness) and satisfy `ntok[i] * max_pages_per_q <= map[i].n_slots`.
inline constexpr int kKvResolveMaxGroups = 8;
struct KvResolveGroups {
    KvStreamMap  map[kKvResolveMaxGroups] = {};
    QsaAttnPools slots[kKvResolveMaxGroups] = {};
    KvHostPools  host[kKvResolveMaxGroups] = {};
    int fmt[kKvResolveMaxGroups] = {};
    int first[kKvResolveMaxGroups] = {};
    int ntok[kKvResolveMaxGroups] = {};
    int ng = 0;
};

void kv_stream_resolve_groups(const KvResolveGroups& g, const int32_t* ids, const int32_t* steps, int64_t cap,
                              const QsaShapes& s, void* stream);

/// The static ring table `block -> block % n_slots`.
void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream);

/// Copy blocks [b0, b1) of the host copy into the pool pages `page_table` names (host-side table `phys(b)`
/// computed as `b % n_slots`: the ring restore). Not capturable.
void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream);

/// Copy the first `n_blocks` blocks of the host copy into a fully resident (identity-layout) pool: the prompt
/// path's staging of one layer. Not capturable (DMA).
void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream);

/// #579 #613 (HIP A/B, STRATA_KV_HOST_DMA=1): the reverse of kv_stage_from_host for blocks [b0, b1) - the staging
/// pool's blocks into the host copy, by DMA, so the prompt path's append need not write host memory from a kernel.
/// Not capturable.
void kv_unstage_to_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                        const QsaShapes& s, void* stream);

struct KvStreamCounters {
    uint64_t misses = 0, lookups = 0, calls = 0;
    bool overflow = false;
    uint32_t overflow_count = 0;
};
/// Synchronous read of the counters (debug and the end-of-request summary).
KvStreamCounters kv_stream_counters(const KvStreamMap& m);

/// Bytes of one block (page) of K and V together.
uint64_t kv_block_bytes(const QsaShapes& s, int fmt);

}  // namespace strata::kernels
