// engine/include/hydragen/paged_kv.hpp - PagedKvPool + PrefixRadixIndex + StreamStatePool + admission gate
// (v007 §3, §4.2).  Append-only sequence memory is paged and content-addressed; fixed-size recurrent running
// state is allocated only while a stream is active.  Nothing here pre-allocates a per-slot context.
//
// THE DEDUP LAW, IN ONE LINE: identical content maps to ONE physical page, everywhere - admission prefix hit,
// concurrent cold burst, and the page seal during decode/chunked prefill.  A page is immutable once sealed; only
// the partial tail page is private.  Refcounts decide eviction; a refcount==0 page stays cached (it is a prefix
// hit waiting to happen) until LRU eviction returns its chunks to the VramPool.
//
// WHY PAGES ARE SLOTS INSIDE 2 MiB CHUNKS: the driver's physical granularity is 2 MiB, a QSA page is ~70 KiB,
// so pages are carved out of chunks and each slot keeps a STABLE device address - which is what a block table
// and a captured graph need.  Sharing happens at page-slot granularity; capacity moves between KV and the
// expert cache at chunk granularity, through VramPool.
#pragma once

#include "hydragen/arch_adapter.hpp"
#include "hydragen/layer_schedule.hpp"
#include "hydragen/vram_pool.hpp"

#include "strata/core/geometry.hpp"

#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata {
namespace kernels {
struct QsaHeadMoment;
}  // namespace kernels
}  // namespace strata

namespace hydragen {

/// The five component arenas one QSA layer needs.  A page slot is NOT one interleaved region: the engine's
/// paged kernels (`kv_append_step`, `qsa_attend_step`, `qsa_block_scores_slots`, `qsa_decode_attn_slots`)
/// address a pool as `base + page * stride(component)` with the stride fixed by the shapes, so each component
/// lives in its own contiguous arena and slot `L` sits at `L * stride` inside its component.  One shared slot
/// index keeps the dedup law intact: a page is ONE id, backed (or evicted) across all five components at once.
/// §307's geometry correction lands here: the co-paged indexer holds the POOLED FP16 rows (one per idx_block
/// cells, `idx_key_dim` wide) - exactly what the oracle's `STRATA_IDX_POOL_F16` pool stores - not a raw key
/// per token.  64 B/token/layer, zero indexer quantization against the oracle, zero top-K recall risk (§308).
enum KvComp { kCompK = 0, kCompV, kCompKS, kCompVS, kCompIdx, kCompCount };

/// The QSA page geometry, derived from ModelGeometry - never transcribed by hand.
struct KvPageGeometry {
    int64_t native_granule = 4;   ///< QSA's native KV granule in cells (one indexer block, qsa_real_shapes)
    int64_t page_tokens = 64;     ///< the dedup page, a whole multiple of the native granule
    int64_t n_qsa_layers = 12;
    bool has_indexer = true;      ///< M10-A: false for dense-GQA families (idx_key_bytes == 0, kCompIdx inactive)
    KvFormat kv_format = KvFormat::kInt8;   ///< M14 (§590): which code format the K and V planes hold
    int64_t kv_codes_bytes = 0;   ///< one page, one layer: the K and V codes (INT8 today, split planes in M14)
    int64_t kv_scale_bytes = 0;   ///< FP16 scales (one per 64 values in the INT8 posture, per 32 in the 4-bit ones)
    int64_t idx_key_bytes = 0;    ///< the co-paged pooled FP16 indexer rows for the same page (one per idx_block cells)
    int64_t page_bytes = 0;       ///< all three, one layer: the accounting unit a slot holds
    int64_t pages_per_chunk = 0;  ///< how many slots fit in one physical chunk (the binding component)

    /// Per-component: the kernel's stride law (bytes a slot advances inside that component's arena) and how
    /// many slots of that component fit in one 2 MiB chunk.  Every stride divides 2 MiB exactly, so a
    /// component arena has no packing slack and `base + L * stride` is the kernel's own addressing.
    int64_t comp_stride[kCompCount] = {};
    int64_t comp_ppc[kCompCount] = {};

    /// M10-A: whether component `c` is present for this model family (false for kCompIdx when !has_indexer).
    bool comp_active(int c) const { return c >= 0 && c < kCompCount && comp_stride[c] > 0; }

    static KvPageGeometry for_model(const strata::core::ModelGeometry& g, int64_t page_tokens, std::string& err,
                                    const ILayerSchedule* sched = nullptr);
    /// M10-A: construct directly from an IModelArchAdapter's declarative KvPageSpec (supports has_indexer == false).
    static KvPageGeometry from_spec(const KvPageSpec& spec, std::string& err);
    /// Bytes of KV+indexer one token costs across all QSA layers (the accounting the gates quote).
    int64_t bytes_per_token_all_layers() const { return page_tokens > 0 ? n_qsa_layers * page_bytes / page_tokens : 0; }
    std::string describe() const;
};

using PageId = int32_t;
inline constexpr PageId kNoPage = -1;

/// One arena per QSA layer: page slots carved from VramPool chunks, each slot a stable device address.
class PagedKvPool {
public:
    bool open(const KvPageGeometry& geo, VramPool& pool, int64_t max_pages_per_layer, std::string& err);
    /// Unmaps everything back to the pool.  Returns the number of slots still claimed (the leak figure).
    int64_t close();

    PageId alloc_page(int layer, void* stream = nullptr);  ///< a free slot, minting a chunk if the arena needs one
    bool claim(PageId id);                        ///< an extra holder for an existing slot (re-backs it if evicted)
    void release_page(PageId id);                 ///< refcount==0 path: cached, LRU-eligible, address kept
    bool is_mapped(PageId id) const;              ///< its chunk is backed by physical VRAM
    /// §358 (b): the slot's allocation generation.  Bumped ONLY when alloc_page mints/recycles the slot, so a
    /// radix entry that names {slot, gen} cannot alias a later incarnation of the same physical slot.
    uint64_t slot_gen(PageId id) const {
        return id >= 0 && id < (int64_t) slot_gen_.size() ? slot_gen_[(size_t) id] : 0ull;
    }
    uint8_t* comp_addr(PageId id, int comp) const;  ///< stable device address in one component arena
    uint8_t* page_addr(PageId id) const { return comp_addr(id, kCompK); }  ///< the K component (M0's slot address)
    int64_t slots_total() const { return (int64_t) slot_state_.size(); }
    int64_t slots_free_cached() const { return free_cached_; }   ///< refcount==0 cached slots (still mapped)
    int64_t chunks_held() const {
        int64_t n = 0;
        for (uint8_t m : group_mapped_) n += m != 0;
        return n;
    }
    const KvPageGeometry& geometry() const { return geo_; }

    /// LRU: unmap cached (refcount==0) slots until `pages_wanted` are unmapped or none are left.  A chunk whose
    /// every slot is cached goes back to the VramPool whole.  Returns the number of slots actually unmapped.
    int64_t evict_cached(int64_t pages_wanted);

    /// The gate-2 census: slots claimed by a live refcount, cached-mapped slots, and leaked slots (a slot whose
    /// refcount went negative or was released twice).
    struct Census { int64_t slots_live = 0, slots_cached_mapped = 0, slots_cached_unmapped = 0, leaks = 0; };
    Census census() const;

    /// The per-slot refcount, exposed for the tests and the gate report.
    int32_t refcount(PageId id) const { return id >= 0 && id < (int32_t) refs_.size() ? refs_[id] : -1; }
    /// The slot's index inside its layer's arena - the number the kernels multiply by `comp_stride`.
    int64_t slot_local(PageId id) const { return local_of(id); }

    /// Base address of one layer's component arena (the kernel-addressable contiguous block: slot L sits at
    /// base + L * comp_stride[comp]).  The composition wires these into the QsaStates, so the kernels' page
    /// tables carry SLOT ids into this arena - the paged law, not a per-stream buffer.
    void* arena_base(int layer, KvComp comp) const;

    /// v0.5.0 M20: optional on-demand VMM-backed GPU moment storage (0 B VA and 0 B VRAM unless enabled).
    bool enable_moments(int64_t n_head_kv, std::string& err);
    bool moments_enabled() const { return moment_range_ != nullptr && moment_n_head_kv_ > 0; }
    int64_t moments_n_head_kv() const { return moment_n_head_kv_; }
    const strata::kernels::QsaHeadMoment* moments_base() const;
    strata::kernels::QsaHeadMoment* moment_addr(PageId id) const;
    bool ensure_moment_mapped(PageId id);
    bool compute_page_moment(PageId id, void* stream);
    int64_t moments_chunks_held() const;

private:
    /// The backing unit is a CODES group: `pages_per_chunk` slots (`comp_ppc[kCompK]` for every posture shipped
    /// so far - 64 for the real INT8 geometry, exactly one 2 MiB codes chunk per tensor).  Backing a group maps
    /// whole-group chunks plus the fractional chunks that cover its slots; those fractional chunks are refcounted
    /// across groups.  M14 (§590) makes the set of whole-group components DERIVED, not named: an asymmetric page
    /// (K8V4) has a V plane half the size of its K plane, so 128 V slots - not 64 - fit one chunk, and V rides the
    /// fractional refcounts while K is still mapped as one whole chunk per group.
    int64_t group_of(PageId id) const {
        return (id / max_slots_per_layer_) * n_groups_ + (id % max_slots_per_layer_) / group_slots_;
    }
    int64_t layer_of(PageId id) const { return id / max_slots_per_layer_; }
    int64_t local_of(PageId id) const { return id % max_slots_per_layer_; }
    /// Whether one 2 MiB chunk of component `c` is exactly one group's slots: then the group IS that component's
    /// backing unit (map/unmap by group ordinal); otherwise the component is packed several groups per chunk and
    /// every map of it is refcounted.  True for K and V in the INT8 posture, for K only in K8V4.
    bool is_whole_group_comp(int c) const { return geo_.comp_active(c) && geo_.comp_ppc[c] == group_slots_; }
    bool ensure_group_backed(int64_t layer, int64_t group);
    void touch_group(int64_t ggroup);
    /// The scale/indexer components pack several groups into one 2 MiB chunk, so their maps are refcounted.
    int64_t frac_ordinal(int64_t layer, int comp, int64_t group) const;
    bool map_frac(int64_t layer, int comp, int64_t group);
    void unmap_frac(int64_t layer, int comp, int64_t group);
    void unmap_group_components(int64_t layer, int64_t group);

    KvPageGeometry geo_{};
    VramPool* pool_ = nullptr;
    // One reserved VA range per (QSA layer, component); slot L sits at L * comp_stride inside its component.
    std::vector<std::unique_ptr<strata::core::VmmRange>> comp_ranges_;  ///< [layer * kCompCount + comp]
    std::vector<int8_t> slot_state_;      ///< slot: 0 never allocated, 1 mapped+claimed, 2 mapped+cached, 3 cached+unmapped
    std::vector<uint64_t> slot_gen_;      ///< §358 (b): slot -> allocation generation (bumped by alloc_page only)
    std::vector<int32_t> refs_;           ///< slot -> refcount
    std::vector<int32_t> group_live_;     ///< global group ordinal -> slots with refcount>0
    std::vector<uint8_t> group_mapped_;   ///< global group ordinal -> K/V chunks backed
    std::vector<int32_t> frac_refs_;      ///< global fractional-chunk ordinal (scale/idx comps) -> map refcount
    std::deque<int64_t> lru_groups_;      ///< groups with live==0, oldest last-use first (eviction order)
    std::unordered_map<int64_t, bool> in_lru_;
    std::vector<int64_t> next_local_;   ///< per layer: the next slot to carve.  One shared counter would spread a
                                        ///  layer's pages across the whole arena and pay a chunk per page.
    int64_t free_cached_ = 0, leaks_ = 0;
    int64_t max_slots_per_layer_ = 0;
    int64_t group_slots_ = 0;           ///< geo_.pages_per_chunk: slots per backing group (the binding code plane)
    int64_t n_groups_ = 0;              ///< backing groups per layer
    int64_t n_frac_[kCompCount] = {};   ///< chunk count per component (0 for an inactive one)
    int64_t frac_base_ = 0;             ///< frac chunks per layer (the components that are not whole-group)
    std::unique_ptr<strata::core::VmmRange> moment_range_;  ///< v0.5.0 M20: [slot_local][layer][kv_head]
    std::vector<uint8_t> moment_chunk_mapped_;
    int64_t moment_n_head_kv_ = 0;
    int64_t moment_page_bytes_ = 0;
    int64_t moment_chunks_ = 0;
    bool open_ = false;
};

/// Content-addressed prefix index: key = hash64(parent_key, tokens[0..P-1]) per layer.
struct Hash64PageKey {
    uint64_t hash = 0;    ///< the content hash of (parent, tokens)
    int32_t layer = -1;
    bool operator==(const Hash64PageKey& o) const { return hash == o.hash && layer == o.layer; }
};
struct Hash64PageKeyHash { size_t operator()(const Hash64PageKey& k) const { return (size_t) k.hash; } };

class PrefixRadixIndex {
public:
    /// FNV-1a over the parent key and the page's tokens: cheap, deterministic, and enough to key a cache whose
    /// worst-case miss is a recompute, never a corruption (a collision would merge two prefixes' pages, which
    /// the parity gate catches; 64-bit collision probability over 10^6 pages is ~3e-8).
    static uint64_t page_hash(uint64_t parent, const int32_t* tokens, int64_t n);

    struct AttachResult { int64_t pages_hit = 0, pages_new = 0, tokens_covered = 0; };

    /// Admission / burst: walk the token prefix, attach existing pages (refcount++) and mint+insert the missing
    /// ones.  `out_pages[i]` is the page and `out_keys[i]` the content key it was claimed under; handing both to
    /// `release` is what gives the page back.
    AttachResult attach_prefix(PagedKvPool& pool, const std::vector<int32_t>& tokens, int64_t upto,
                               std::vector<PageId>& out_pages, std::vector<uint64_t>& out_keys,
                               uint64_t root_seed = 0);

    /// The longest prefix this index already holds: walk the token pages from the start, stop at the first page
    /// with no mapped page, and claim (refcount++) every page hit.  out_pages is interleaved per QSA layer
    /// exactly as CompositionHook::update_pages wants it and out_keys carries the key each page was claimed
    /// under; handing both back to release() is what gives them up again.  Returns the number of CELLS covered
    /// (0 when the first page missed), so the caller knows where to start feeding.
    ///
    /// This is the read half of the conversation cache.  attach_prefix is the WRITE half - it allocates a fresh
    /// page for every miss, which is right when the sequence is being grown and wrong when the question is
    /// "how much of this prompt is already here?".
    int64_t lookup_prefix(PagedKvPool& pool, const std::vector<int32_t>& tokens, int64_t upto,
                          std::vector<PageId>& out_pages, std::vector<uint64_t>& out_keys,
                          uint64_t root_seed = 0);
    /// Page seal: a stream finished a full page of tokens.  If an identical (parent, tokens) page exists, rebind
    /// to it and free the duplicate; otherwise claim this page under the key.  Returns the page now owning the
    /// content and sets `deduped` when the caller's page was returned to the pool.
    PageId seal_page(PagedKvPool& pool, int layer, uint64_t parent, const int32_t* tokens, PageId mine,
                     bool& deduped);
    /// One holder's release: the pool's refcount decides, and a key whose page reached 0 stops naming it.
    void release(PagedKvPool& pool, int layer, uint64_t key, PageId id);
    /// The key a page WOULD have, for a caller that grew it itself (the seal path).
    static uint64_t seal_key(uint64_t parent, const int32_t* tokens, int64_t page_tokens) {
        return page_hash(parent, tokens, page_tokens);
    }
    int64_t keyed_pages() const { return (int64_t) by_key_.size(); }
    int64_t hits() const { return hits_; }
    int64_t dedups() const { return dedups_; }
    /// Drop cached (refcount==0) entries after the pool evicted their slots.
    int64_t prune(PagedKvPool& pool);

private:
    /// §358 (b): an entry names a slot INCARNATION, not just a slot id.  A bare release_page leaves a cached
    /// slot mapped with its key still filed; alloc_page then recycles that slot for different content and the
    /// stale entry would hand the old key's readers the new owner's bytes (the 352 Gate 4 cross-boot aliasing).
    struct RadixEntry { PageId id; uint64_t gen; };
    std::unordered_map<Hash64PageKey, RadixEntry, Hash64PageKeyHash> by_key_;
    int64_t hits_ = 0, dedups_ = 0;
};

/// The fixed-size mutable running state of one ACTIVE stream: the 36 GDN layers' recurrence + conv history and
/// the PLE history, minted from the VramPool while the stream is active and returned the moment it is not.
///
/// §308 owner ruling: the GDN recurrent state is BF16 by DEFAULT (FP32 inner accumulation, FP32 conv state,
/// FP32 PLE), with an fp32 mode kept as the oracle/debug form.  The toggle is decided at `open` and every
/// handle follows it; a BF16 state costs 63.2 MiB and rounds up to one 64 MiB chunked range per stream.
struct StreamStateBytes {
    int64_t gdn_floats_per_layer = 0;   ///< state + conv floats per GDN layer (the M0 census figure)
    int64_t state_floats_per_layer = 0; ///< the recurrent state only: S * h_v * S
    int64_t conv_floats_per_layer = 0;  ///< the conv history only: conv_channels * (d_conv - 1)
    int64_t n_gdn_layers = 0;
    int64_t state_bytes = 0;            ///< all GDN layers' recurrent state (BF16 or FP32 per `gdn_bf16`)
    int64_t conv_bytes = 0;             ///< all GDN layers' conv history, FP32 (never BF16)
    int64_t gdn_bytes = 0;              ///< state_bytes + conv_bytes (the region before the PLE)
    int64_t ple_bytes = 0;              ///< the PLE history window (FP32)
    bool gdn_bf16 = true;               ///< §308: bf16 default; fp32 = the oracle/debug mode
    int64_t total = 0;
    static StreamStateBytes for_model(const strata::core::ModelGeometry& g, bool gdn_bf16 = true,
                                      const ILayerSchedule* sched = nullptr);
    /// M10-A: construct directly from an IModelArchAdapter's StreamStateSpec (supports total == 0).
    static StreamStateBytes from_spec(const RuntimeGeometry& rg, const StreamStateSpec& spec);
};

class StreamStatePool {
public:
    struct Handle {
        int64_t stream_id = -1;
        uint8_t* gdn_state = nullptr;    ///< (n_gdn_layers, gdn_floats_per_layer) BF16 or FP32 per open mode
        uint8_t* gdn_conv = nullptr;     ///< (n_gdn_layers, conv_floats) FP32 always
        uint8_t* ple_hist = nullptr;     ///< device: the PLE history rows
        int64_t chunks = 0;
    };

    bool open(const strata::core::ModelGeometry& g, VramPool& pool, std::string& err, bool gdn_bf16 = true,
              const ILayerSchedule* sched = nullptr);
    /// M10-A: open directly from RuntimeGeometry + StreamStateSpec (supports total_bytes == 0 with 0 VRAM).
    bool open(const RuntimeGeometry& rg, const StreamStateSpec& spec, VramPool& pool, std::string& err);
    int64_t close();                                   ///< returns the number of still-active handles

    /// Mint a state for a new active stream (null handle: refused by the pool's floor/budget).
    Handle acquire(int64_t stream_id);
    /// Return it: every chunk goes back to the VramPool.  `zero_on_release` is not done - the next owner zeroes.
    bool release(Handle& h);
    int64_t active() const { return active_; }
    int64_t peak_active() const { return peak_active_; }
    const StreamStateBytes& bytes() const { return bytes_; }

    /// Branch checkpoint: copy a stream's running state into a pool-backed block keyed by a radix node, and the
    /// reverse (a fork initialises from the checkpoint with zero prefix recompute).  Refcounted like a page.
    int64_t checkpoint_bytes() const { return bytes_.total; }
    int64_t save_checkpoint(uint64_t node_key, const Handle& h, void* stream);
    int64_t load_checkpoint(uint64_t node_key, Handle& h, void* stream) const;
    int64_t drop_checkpoint(uint64_t node_key);
    int64_t checkpoints() const { return (int64_t) checkpoints_.size(); }

private:
    struct Ckpt { std::unique_ptr<strata::core::VmmRange> range; int32_t refs; };
    StreamStateBytes bytes_{};
    VramPool* pool_ = nullptr;
    std::unordered_map<uint64_t, Ckpt> checkpoints_;
    std::unordered_map<int64_t, std::unique_ptr<strata::core::VmmRange>> active_ranges_;  ///< stream -> its state range
    int64_t active_ = 0, peak_active_ = 0;
    bool open_ = false;
};

/// The loud admission gate (v007 §2.6): a new stream is refused BEFORE anything is minted, with a structured
/// reason, when either the VramPool expert-cache floor or the interactive-SLA line would be breached.
struct AdmissionDecision {
    enum class Reason { Admit, OverloadedVramFloor, OverloadedSla, OverloadedBudget };
    bool admit = false;
    Reason reason = Reason::Admit;
    int64_t need_chunks = 0;        ///< what the stream would have taken
    int64_t free_chunks = 0;        ///< and what was free when it asked
    int64_t floor_chunks = 0;
    double est_step_ms = 0.0;       ///< the projected step time with this stream added
    std::string describe() const;   ///< the structured OVERLOADED line the serve front-end will carry
};

class AdmissionGate {
public:
    struct Config {
        int64_t max_interactive_step_ms = 40;   ///< the SLA floor: a step may not run past this
        int64_t page_tokens = 64;
        double sla_headroom = 1.15;             ///< refuse when the projection exceeds the line by this factor
    };

    void configure(const Config& c) { cfg_ = c; }
    const Config& config() const { return cfg_; }

    /// Feed the executor's measured step times: `ms` for a window of `rows` rows.  The projection is a linear
    /// per-row model over the rolling window, which is what §298 measured to be the right shape (the wide-batch
    /// cost is linear in rows once the miss union is taken).
    void report_step(double ms, int64_t rows);

    /// Ask before minting.  `new_stream_tokens` is the arriving conversation's expected working set.
    AdmissionDecision check(const PagedKvPool& kv, const StreamStatePool& states, const VramPool& pool,
                            const KvPageGeometry& geo, int64_t new_stream_tokens) const;

    double last_step_ms() const { return last_step_ms_; }
    double per_row_ms() const { return per_row_ms_; }

private:
    Config cfg_{};
    double last_step_ms_ = 0.0, per_row_ms_ = 0.0;
    int64_t last_rows_ = 0;
};

}  // namespace hydragen
