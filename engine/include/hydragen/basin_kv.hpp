#pragma once
// §353 M2-B "BasinKV": the mapped-pinned HOST arenas that hold the SPILLED oldest pages of a long stream.
//
// The §348 wall: a 128K-token stream keeps 24,576 layer-pages of QSA KV + indexer resident - 1,584 MiB of
// K/V/KS/VS plus 96 MiB of co-paged Idx, ~1,632 MiB of VRAM before a single expert slot is loaded - so the
// 18K-128K needle battery can only pass at full tier by carving the expert tier away.  BasinKV moves the
// OLDEST sealed pages of a stream into host RAM that the GPU can address directly (cudaHostAlloc mapped,
// i.e. PCIe reads inside the attention kernel), and hands their VRAM chunks back to the driver for the
// expert tier.  The stream keeps attending over them: the page table entry for a spilled granule is
// `-(h + 2)` where `h` is this arena's slot, and the attention kernel reads the host arena for those cells.
//
// THE ENCODING LAW (§372, shared with the kernels and CompositionHook::update_pages_basin):
//   page >= 0   a VRAM arena slot, exactly as before;
//   page == -1  masked (a page the KV streaming could not make resident) - unchanged, never BasinKV's;
//   page <= -2  spilled; the host slot is `h = -(page + 2)`.
// The encoding is GRANULE-level in `QsaState::page_table` (a 64-cell pool page is `64 / page_size` granules,
// so a spilled page's granule entries are `-((h * gpp + g) + 2)`) and PAGE-level in `slot_tab` (the indexer
// gather's table).  Both decode to the same `h`.
//
// THE GATE LAW (§352's pattern, unchanged): with HG_BASINKV unset or 0 this class is never opened.
// `open()` with a zero budget allocates 0 bytes and every entry point refuses; the census prints zeros; the
// kernels' host fields stay null and their host loads live in a separate template instantiation, so the
// shipped path's device code is the code it already has.
//
// LIFETIME LAW: a page is copied out BEFORE its VRAM is released, and the copy is synchronized before the
// radix release, so a recycled slot can never be read mid-copy.  A spilled page's host slot is held by
// exactly one stream and released by `end_slot` (or by `close()` at shutdown); `leaks` is the count still
// held at close, and the gates require it to be 0.
//
// Threading: the spill path runs on the serve main lane only (the same lane that seals and pushes tables),
// so the arena holds no lock and no worker thread.  Nothing else touches it.

#include <algorithm>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "hydragen/paged_kv.hpp"

namespace strata {
namespace kernels {
struct QsaHeadMoment;
}  // namespace kernels
}  // namespace strata

namespace hydragen {

/// Result of resolving adaptive byte-budget BasinKV spillover thresholds (v0.3.0).
struct AdaptiveBasinThresholds {
    int64_t hot_tokens = 16384;
    int64_t spill_after = 24576;
    int64_t hot_budget_mib = 210;
    bool adaptive = true;   ///< false when explicit_hot_tokens > 0 or explicit_spill_after > 0
};

/// Pure byte-budget threshold law for BasinKV (v0.3.0):
///   - Explicit overrides (> 0) always win verbatim.
///   - When unset (<= 0), allocates a VRAM-tier per-stream hot KV byte budget (210 MiB on <16 GB,
///     336 MiB on 16 GB, linear >=525 MiB on >=24 GB) divided by logical page size
///     (`geo.n_qsa_layers * geo.page_bytes`), with a 1.5x hysteresis band (`spill_after`).
///   - On 12 GB Qwen3.8-Flash-Next (12 QSA layers * 71,680 B = 860,160 B/page), yields exactly
///     256 pages = 16,384 hot_tokens and 384 pages = 24,576 spill_after.
inline AdaptiveBasinThresholds resolve_basinkv_thresholds(const KvPageGeometry& geo,
                                                          int64_t total_vram_mib,
                                                          int64_t max_context,
                                                          int64_t explicit_hot_tokens,
                                                          int64_t explicit_spill_after) {
    AdaptiveBasinThresholds out;
    const int64_t pt = geo.page_tokens > 0 ? geo.page_tokens : 64;
    int64_t hot_mib = 210;
    if (total_vram_mib >= 22528) {
        hot_mib = std::max<int64_t>(525, (total_vram_mib * 525) / 24576);
    } else if (total_vram_mib >= 15360) {
        hot_mib = 336;
    }
    out.hot_budget_mib = hot_mib;

    const int64_t bytes_per_logical_page = geo.n_qsa_layers * geo.page_bytes;
    int64_t hot_pages = 256;
    if (bytes_per_logical_page > 0) {
        hot_pages = std::max<int64_t>(16, (hot_mib * (1ll << 20)) / bytes_per_logical_page);
    }
    const int64_t spill_pages = hot_pages + std::max<int64_t>(8, hot_pages / 2);

    int64_t hot_tok = hot_pages * pt;
    int64_t spill_tok = spill_pages * pt;
    if (max_context > 0) {
        const int64_t max_aligned = (max_context / pt) * pt;
        if (max_aligned > 0 && hot_tok > max_aligned) hot_tok = max_aligned;
        if (max_aligned > 0 && spill_tok > max_aligned) spill_tok = max_aligned;
    }

    const bool has_exp_hot = explicit_hot_tokens > 0;
    const bool has_exp_spill = explicit_spill_after > 0;
    out.adaptive = !(has_exp_hot || has_exp_spill);
    out.hot_tokens = has_exp_hot ? explicit_hot_tokens : hot_tok;
    out.spill_after = has_exp_spill ? explicit_spill_after : spill_tok;
    if (out.hot_tokens < pt) out.hot_tokens = pt;
    if (out.spill_after < 0) out.spill_after = 0;
    return out;
}

class BasinKvHostArena {
public:
    struct Census {
        bool on = false;
        int64_t host_budget_bytes = 0;
        int64_t max_pages = 0;          ///< host slots minted (one logical page, all QSA layers)
        int64_t streams_spilled = 0;    ///< distinct streams that spilled at least one page
        int64_t pages_spilled = 0;      ///< logical pages moved host-side (all five comps, all layers)
        int64_t bytes_d2h = 0;          ///< the device->host copy volume
        int64_t in_use = 0;             ///< host slots held right now
        int64_t peak_host_bytes = 0;    ///< high-water of in_use * bytes per page
        int64_t peak_kv_chunks = 0;     ///< high-water of the KV pool's held chunks, sampled at spill points
        int64_t chunk_bytes = 0;        ///< the chunk size that figure is quoted in
        int64_t leaks = 0;              ///< host slots still held at close
        // ---- M9-B B1 (HG_M9B_BASIN_DEDUP): appended, never reordered.  Existing parsers read the fields
        // above by position; these four are 0 in every posture that does not arm the dedup path, so the
        // shipped census line keeps its shape and its values.
        int64_t hits = 0;               ///< find_or_alloc lookups that found the key already resident
        int64_t dup_avoided = 0;        ///< logical pages whose D2H was skipped (0 bytes moved, refcount++)
        int64_t evictions = 0;          ///< refcount==0 cached slots repurposed for a new key (slot_gen bumped)
        int64_t cached_pages = 0;       ///< keyed slots resident RIGHT NOW with refcount==0 (LRU-eligible)
    };

    /// `budget_bytes` 0: refuse to arm - the arena stays closed, allocates nothing, and reports zeros.
    /// `dedup` (M9-B B1, HG_M9B_BASIN_DEDUP): content-addressed refcounted slots.  Default false keeps the
    /// shipped slot law exactly: one slot per spill, released back to the free list, no key, no refcount.
    bool open(const KvPageGeometry& geo, int64_t budget_bytes, std::string& err, bool dedup = false);
    /// Frees the arenas.  Returns the number of host slots a stream was still holding (the leak figure),
    /// and records it in the census so the exit line can print it after close too.
    int64_t close();

    bool on() const { return on_; }
    const KvPageGeometry& geometry() const { return geo_; }
    int64_t max_pages() const { return max_pages_; }
    int64_t bytes_per_page() const { return bytes_per_page_; }
    Census census() const { return census_; }
    /// §385 (Option D): has this arena spilled even one page in its lifetime?  Process-scope and monotonic - the
    /// census is not zeroed between windows - so a hook that sees true here never goes back to the HOST=false
    /// graph posture.  That is the whole point: the graph upgrade below happens at most once per hook lifetime.
    /// M9-B B3 extends the predicate to `populated_`: a page filled straight out of the StateIO tier (a fresh
    /// boot that restored a boundary deeper than the spill line, with no device->host copy ever run) is just as
    /// host-resident as a spilled one, and decoding it against the HOST=false graph would read slot -1.
    bool ever_spilled() const { return census_.pages_spilled > 0 || populated_; }

    /// One host slot for one logical page.  -1 when the arena is full: the caller stops spilling and the
    /// page stays in VRAM, which is the safe direction (a spill that cannot be served is never an error).
    long long alloc();
    /// Give one holder's reference back.  Shipped posture: the slot goes straight to the free list.  Under
    /// HG_M9B_BASIN_DEDUP the slot's refcount drops by one, and at 0 a KEYED slot keeps its bytes resident
    /// (LRU-eligible, `cached_pages`) instead of being handed to the free list - that residency is what makes
    /// the next stream's identical page a hit rather than a copy.  A cached slot is NOT a leak; only a slot
    /// still at refcount > 0 at close() is.
    void release(long long h);

    // ---- M9-B B3 (HG_M9B_BASIN_HYBRID_RESTORE): the host<->host bridge to the StateIO tier ----
    //
    // A spilled page already lives in mapped host RAM, so moving it to the StateIO tier - or bringing a
    // restored page back - is a memcpy, never a CUDA transfer.  Both directions run on the SERVE MAIN LANE
    // (the arena's thread law): the StateIO worker is handed finished packed blocks and never touches this
    // object.  The block layout is HostPagePool's: the five components [K|V|KS|VS|Idx] at the geometry's
    // comp_stride offsets, one block per (logical page, QSA layer).

    /// Copy one (layer) slice of a host slot into a packed block.  `expected_gen` is checked (§358(b)): a slot
    /// whose incarnation changed since the caller looked it up is refused, not read.  A slot no holder owns is
    /// refused too - it can be LRU-evicted at any moment, and a torn page on the disk tier is worse than a
    /// page that never spilled.
    bool pack_layer_page(long long h, uint64_t expected_gen, int layer, uint8_t* dst) const;

    /// The mirror: fill one (layer) slice of a host slot from a packed block, arming ever_spilled() so the hook
    /// picks the HOST=true instantiation even on a boot that never copied a page out.
    bool populate_layer_page(long long h, int layer, const uint8_t* src);
    bool valid(long long h) const { return on_ && h >= 0 && h < max_pages_ && held_[(size_t) h] != 0; }

    // ---------------------------------------------------------------- M9-B B1 (HG_M9B_BASIN_DEDUP)
    // Content-addressed, refcounted host slots.  The key is the logical page's PREFIX-CHAIN key - the exact
    // `r.keys[i]` the VRAM radix already computes with PrefixRadixIndex::seal_key, which covers all n_qsa QSA
    // layers of that page (one BasinKV slot is one logical page across every layer, so one key names it).
    // Two streams that sealed the same tokens hold the same key, so the second one shares the resident slot
    // instead of paying a second D2H of the same bytes.
    //
    // THE PUBLISH-AFTER-COPY LAW: a miss allocates the slot UNKEYED (refcount 1, has_key false); the key is
    // bound only once the copy has succeeded.  A failed copy returns the unkeyed slot to the free list, so a
    // half-written slot can never be handed to another stream.
    //
    // THE ANTI-ALIASING LAW (§358(b), same shape as PagedKvPool::slot_gen): every slot carries a monotonic
    // generation, bumped when a refcount==0 cached slot is evicted and repurposed for a new key.  A holder
    // that names {h, gen} cannot pin a later incarnation of the same physical slot: add_ref(h, stale_gen)
    // refuses.  A slot at refcount > 0 is NEVER evicted, repurposed or freed.
    bool dedup_enabled() const { return dedup_; }

    /// HIT: the key is resident - refcount++, evictable-LRU removal on the 0->1 edge, `out_hit` true, and
    /// `census_.hits` / `census_.dup_avoided` count the copy that did not happen.  MISS: hands back an
    /// UNKEYED slot (refcount 1) for the caller to fill and then publish, evicting the LRU refcount==0
    /// cached slot when the free list is empty.  FALSE: the arena is closed, the dedup posture is off, or
    /// every slot is pinned (refcount > 0) - the caller keeps the page in VRAM, the safe direction.
    bool find_or_alloc(uint64_t key, long long& out_h, uint64_t& out_gen, bool& out_hit);

    /// Bind `key` to the slot the caller just filled.  Refuses (leaving the slot unkeyed and still owned by
    /// the caller) on a generation mismatch, and if the key somehow already names ANOTHER slot the copy stays
    /// valid but unshared - never a second key for one slot, never a lost page.
    bool publish_key(uint64_t key, long long h, uint64_t expected_gen);

    /// Take an extra reference on a slot the caller already names, generation-checked.  False = the slot is
    /// gone, out of range, or a different incarnation (`slot_gen(h) != expected_gen`).
    bool add_ref(long long h, uint64_t expected_gen);

    /// Look a key up and pin it in one step (the adopt path's acquire).  False = not resident.
    bool lookup_and_pin(uint64_t key, long long& out_h, uint64_t& out_gen);

    uint64_t slot_gen(long long h) const {
        return on_ && h >= 0 && h < max_pages_ ? slot_gen_[(size_t) h] : 0ull;
    }
    int32_t refcount(long long h) const {
        return on_ && h >= 0 && h < max_pages_ ? refs_[(size_t) h] : 0;
    }
    bool keyed(long long h) const {
        return on_ && h >= 0 && h < max_pages_ && has_key_[(size_t) h] != 0;
    }

    /// Copy one logical page's five components, for every QSA layer, out of the VRAM arena into host slot
    /// `h`.  `pages[qi]` are the pool page ids the stream sealed at that logical index; every one must be
    /// mapped.  The copies are issued on `s` (the lane that wrote the page, so ordering is the stream's own)
    /// and this call SYNCHRONIZES before returning true: the caller releases the VRAM only afterwards.
    bool copy_page_from_kv(PagedKvPool& kv, const int32_t* pages, long long h, void* s, std::string& err);

    /// v0.4.0 M13-C: the same copy, WITHOUT the retire wait.  The D2H copies are issued on `s` and the call
    /// returns as soon as they are queued: the caller owns the ordering (an event on `s`, or an explicit
    /// `cudaStreamSynchronize`) and must retire them BEFORE releasing the VRAM slots, exactly the lifetime law
    /// `copy_page_from_kv` enforces for itself.  The census is counted here, once: `copy_page_from_kv` is this
    /// call plus the wait and never counts a second time.
    bool copy_page_from_kv_async(PagedKvPool& kv, const int32_t* pages, long long h, void* s, std::string& err);

    /// The device-addressable base of one (layer, component) arena: what the kernels' host fields point at.
    void* dev_base(int layer, KvComp comp) const;
    /// v0.2.1 F5: the pinned host-side base of one (layer, component) arena for explicit H2D staging.
    void* host_base(int layer, KvComp comp) const;
    const int8_t* dev_k_q(int layer) const { return (const int8_t*) dev_base(layer, kCompK); }
    const int8_t* dev_v_q(int layer) const { return (const int8_t*) dev_base(layer, kCompV); }
    const uint16_t* dev_k_scale(int layer) const { return (const uint16_t*) dev_base(layer, kCompKS); }
    const uint16_t* dev_v_scale(int layer) const { return (const uint16_t*) dev_base(layer, kCompVS); }
    const uint16_t* dev_idx(int layer) const { return (const uint16_t*) dev_base(layer, kCompIdx); }

    /// Census bookkeeping the serve/probe paths feed at their spill points.
    void note_stream_spilled();
    void note_kv_chunks(int64_t kv_chunks, int64_t chunk_bytes);

    /// v0.5.0 M20: optional on-demand VMM-backed GPU VRAM shadow moments (0 B until enabled and populated).
    bool enable_moments(VramPool& pool, int64_t n_head_kv, std::string& err);
    bool moments_enabled() const { return moment_range_ != nullptr && moment_n_head_kv_ > 0; }
    const strata::kernels::QsaHeadMoment* moments_base() const;
    strata::kernels::QsaHeadMoment* moment_addr(long long h, int layer) const;
    int64_t moments_chunks_held() const;

private:
    bool ensure_moment_mapped(long long h, int layer);
    int64_t offset(int layer, KvComp comp) const;   ///< byte offset of that arena inside the block
    void unkey_locked(long long h);                 ///< drop a slot's key + generation bump (eviction)
    void lru_push(long long h);                     ///< a keyed refcount==0 slot becomes evictable
    void lru_erase(long long h);                    ///< it stopped being evictable (a holder took it)

    bool on_ = false;
    bool dedup_ = false;                            ///< M9-B B1 posture, fixed at open()
    bool populated_ = false;                        ///< M9-B B3: a slot was filled straight from the StateIO tier
    KvPageGeometry geo_{};
    int64_t max_pages_ = 0;
    int64_t bytes_per_page_ = 0;                    ///< one logical page, all layers, all five comps
    int64_t total_bytes_ = 0;
    uint8_t* host_ = nullptr;                       ///< the cudaHostAlloc block (host view)
    uint8_t* dev_ = nullptr;                        ///< the same block, device view (UVA: the same address)
    std::deque<long long> free_;
    std::vector<uint8_t> held_;
    // M9-B B1: the content-addressed layer.  `held_` keeps its shipped meaning (the slot is out of the free
    // list); `refs_` counts the holders on top of that, and a keyed slot at refs_==0 sits in `cached_lru_`
    // with its bytes intact until an eviction repurposes it.
    std::vector<int32_t> refs_;                     ///< slot -> refcount (0 while unkeyed/cached)
    std::vector<uint64_t> slot_gen_;                ///< slot -> incarnation, bumped on repurpose (§358(b))
    std::vector<uint64_t> key_;                     ///< slot -> prefix-chain key (valid iff has_key_)
    std::vector<uint8_t> has_key_;
    std::vector<uint8_t> in_lru_;                   ///< slot is in cached_lru_ (keyed && refs_==0)
    std::deque<long long> cached_lru_;              ///< evictable slots, oldest touch first
    std::unordered_map<uint64_t, long long> by_key_;
    std::vector<int64_t> off_;                     ///< [layer * kCompCount + comp] -> byte offset in the block
    VramPool* moment_pool_ = nullptr;
    std::unique_ptr<strata::core::VmmRange> moment_range_;  ///< v0.5.0 M20: [h][layer][kv_head]
    std::vector<uint8_t> moment_chunk_mapped_;
    int64_t moment_n_head_kv_ = 0;
    int64_t moment_page_bytes_ = 0;
    int64_t moment_chunks_ = 0;
    Census census_{};
};

}  // namespace hydragen
