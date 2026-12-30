// include/hydragen/model_core.hpp - the loaded model, on the low-level libraries only (§306 boundary).
//
// This is M1a item 2: WeightTable + NativeDense + ArenaExpertSource + ExpertCache + NativeEmbed/NativeHead,
// wired into hydragen_v2_core.  It deliberately touches NONE of the abandoned generation pipeline: the link
// line is `strata_core`, `strata_artifact` and the GPU runtime, never `strata_engine`, so `generate.cpp`,
// `verify.cpp`, `mtp.cpp` and the drafters are not merely unused at runtime - they are not in the binary.
//
// WHY THIS OBJECT EXISTS RATHER THAN A CALLER WIRING THE PIECES ITSELF: the M1-G1 gate asks for a LIVE expert
// slot census "on the loaded model, not a projection".  A live census is only meaningful if the load order is
// the one that fixes the card's remaining VRAM: dense weights first (the fixed cost), then the conversation
// pool's budget, then the expert tier from what is actually left.  Getting that order wrong inflates the
// census, which is the exact error class this project keeps paying for, so the order lives in one place here.
//
// WHAT IT DOES NOT DO: it computes no layer math and owns no KV/state memory.  The paged pools belong to
// PagedKvPool/StreamStatePool, and the per-layer kernel composition belongs to layer_exec.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "hydragen/arch_adapter.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/weights.hpp"

namespace hydragen {

class ModelCore {
public:
    /// §355 M2-C: which HOST tier serves the experts the VRAM tier does not hold.
    /// kArena is the shipped posture (100 pct): the ~40 GiB IQ3 host arena, every expert pinned.
    /// kHybrid opens the FileExpertSource (read-only mmap of experts.bin, or of the GGUF shards in
    /// place for a native pack) and, after the VRAM tier fills, pins a profile-ranked HOT complement
    /// bounded by `host_expert_pin_bytes`; the cold tail stays in the mmap.  kMmap is the same source
    /// with NO complement pinned - 0 B of anonymous pinned RAM, every miss reads the mapped files.
    /// The default is kArena and nothing else is reachable unless the operator asks for it.
    enum class HostExpertMode : int { kArena = 0, kHybrid = 1, kMmap = 2 };

    struct Config {
        std::string pack_dir;                  ///< the artifact pack: index.txt, experts.bin, native_experts.txt
        std::vector<std::string> native_shards;///< the model's GGUF shards (--native first, then --ple-gguf)
        std::string expert_profile;            ///< --expert-profile ranking; empty: no static plan
        int threads = 11;                      ///< the CPU expert arena's loader threads (the 5900X's 11)
        bool include_ple_key = true;           ///< the PLE key tensor is served natively
        /// §355 M2-C host-tier posture (inert at the default: kArena builds exactly what it built before).
        HostExpertMode host_expert_mode = HostExpertMode::kArena;
        int64_t host_expert_pin_bytes = 0;     ///< kHybrid's pinned-hot budget; 0 = pin what fits (kResidentWhatFits)
        int64_t host_expert_headroom_bytes = 8ll << 30;  ///< RAM pin_cache_complement must leave free
    };

    ModelCore() = default;
    ~ModelCore();
    ModelCore(const ModelCore&) = delete;
    ModelCore& operator=(const ModelCore&) = delete;

    /// Load the model.  `err` says which step failed and with how much VRAM free, because a load that fails
    /// halfway on a 12 GB card otherwise gets blamed on the wrong tier.
    bool open(const Config& cfg, std::string& err);
    void close();

    const strata::core::ModelGeometry& geometry() const { return g_; }
    /// M10-A: architecture-agnostic runtime geometry & adapter resolved once at ModelCore::open().
    const RuntimeGeometry& runtime_geometry() const { return rg_; }
    const IModelArchAdapter* adapter() const { return adapter_.get(); }
    bool loaded() const { return loaded_; }

    strata::core::WeightTable& weights() { return wt_; }
    strata::core::NativeDense& native_dense() { return dense_; }
    /// §355 M2-C: polymorphic.  kArena returns the ArenaExpertSource it always returned; kHybrid/kMmap
    /// return the FileExpertSource.  Every consumer (composition's dispatch, bulk_prefill's staging and
    /// bounce ring, the residency service) already goes through the ExpertSource virtuals, so the base
    /// reference is the whole interface they use.
    strata::core::ExpertSource& expert_source() { return *src_; }
    strata::core::NativeHead& head() { return head_; }
    strata::core::NativeEmbed& embed() { return embed_; }
    strata::core::ExpertCache& experts() { return cache_; }
    const std::vector<std::pair<int32_t, int32_t>>& expert_ranking() const { return ranked_; }

    /// The bytes the dense weights + native projections + head + embed occupy on the card.  This is the fixed
    /// cost every capacity gate subtracts first; it is MEASURED here (what the loaders actually took), not the
    /// pack's advertised size.
    int64_t fixed_vram_bytes() const { return fixed_bytes_; }

    /// Open the VRAM-resident expert tier over `budget_bytes` of device memory: one slot per (layer, expert)
    /// candidate, sized per layer the way the pack's native blobs are sized.  Call this AFTER the conversation
    /// pool has taken its budget, or the census is a projection wearing a live number's clothes.
    /// `reserve_bytes` stays unallocated - the card's headroom the engine never spends.
    /// @param rebalance       §328f: split the tier UNEQUALLY across layers by the expert profile's mass
    ///                        (best mass-per-byte first) instead of the equal `q` per layer.  Off by default.
    /// @param min_slots_per_layer §328f: the floor `rebalance` leaves every layer, hot or cold.
    bool open_expert_tier(int64_t budget_bytes, int64_t reserve_bytes, std::string& err,
                          bool rebalance = false, int min_slots_per_layer = 16,
                          const std::vector<int64_t>* visit_weights = nullptr);

    /// Fill the open tier from the profile ranking: admit + copy the hottest blobs into slots (the shipped
    /// drive's profile fill, generate.cpp:9100-9125, same law: one slot per ranked pair until the tier is
    /// full, then a read-back of one slot proves the residency table and the bytes agree).  Call AFTER
    /// open_expert_tier.  Idempotent: a second call fills nothing.
    bool fill_expert_tier(std::string& err);
    bool fill_expert_tier_with_ranking(const std::vector<std::pair<int32_t, int32_t>>& ranking,
                                       std::string& err);
    int64_t expert_tier_filled() const { return cache_.resident(); }
    int64_t host_expert_arena_bytes() const;

    /// v0.4.0 M17-1: incremental sliced warmup helpers & usage-seeded ranking.
    bool has_expert_ranking() const { return !ranked_.empty(); }
    bool seed_ranking_from_usage(const std::vector<float>& scores, std::string& err);
    void begin_async_warmup();
    bool warmup_complete() const;
    int64_t warmup_filled_slots() const { return warmup_filled_slots_; }
    double warmup_ms() const { return warmup_ms_; }
    bool warmup_expert_tier_slice(int64_t max_slots,
                                  std::vector<std::pair<int32_t, int32_t>>* newly_seated,
                                  std::string& err);

    /// §355 M2-C: after `fill_expert_tier`, pin the profile-ranked HOT complement of the VRAM tier in
    /// host RAM (kHybrid only; kArena/kMmap are a no-op that returns true).  Call AFTER the fill:
    /// `pin_cache_complement` requires the tier fully filled (expert_source.cpp:3583) because the
    /// complement is defined as the experts NO slot holds.  `host_expert_pin_bytes` bounds it (0 =
    /// pin what fits the available RAM minus headroom); the ranking is the profile's, so the pinned
    /// prefix is the hottest experts the VRAM tier could not seat.
    bool pin_host_expert_tier(std::string& err);

    /// v0.3.4 C2: the elastic shrink guard's shape on a cache.  `guard_slots` comes back as the number of TAIL slots
    /// `guard_mib` MiB of blob bytes covers (`ExpertCache::slots_within`, the same tail a VRAM shrink gives back),
    /// and the function returns the lend region the guard asks `pin_cache_complement` to keep in RAM:
    /// `max(slots / 2, slots - guard_slots)`, so a guard can never take more than half the tier.  A knob of 0 - or a
    /// cache with no slots - returns `slots`, which the arm test `lend_from_slot < n_slots` refuses exactly as it
    /// refuses today's `-1`: no guard, and every byte of today's behaviour is unchanged.
    static int64_t shrink_guard_lend_from_slot(const strata::core::ExpertCache& cache, int64_t guard_mib,
                                               int64_t& guard_slots);

    /// The knob's shipped default, declared HERE so the call site and the [c2 shrink_guard] unit grade one number
    /// (the same "the shipped default lives where the unit can read it" law hg_env.hpp:104-146 records).  2,048 MiB
    /// of blob bytes - the tail a mid-run shrink takes back on a kHybrid boot; `HG_HYBRID_SHRINK_GUARD_MIB=0` is the
    /// kill switch, and it is the only posture the guard never touches.
    static constexpr int64_t kShrinkGuardDefaultMib = 2048;

    /// §355 M2-C: the host tier's live census - what mode is loaded, how much host RAM is pinned for
    /// experts, and the reads each tier has served.  All zeros in kArena mode (no FileExpertSource).
    struct HostExpertCensus {
        HostExpertMode mode = HostExpertMode::kArena;
        int64_t pin_budget_bytes = 0;      ///< the configured kHybrid budget (0 = what-fits)
        int64_t pinned_bytes = 0;          ///< the pinned complement's registered prefix
        int64_t resident_bytes = 0;        ///< the compact copy's total bytes
        bool complement_pinned = false;    ///< a pinned complement exists
        bool gguf_mode = false;            ///< experts read from the GGUF shards in place
        int64_t ram_reads = 0;             ///< blobs served from the pinned complement
        int64_t file_reads = 0;            ///< blobs read from the mapped files
        uint64_t file_read_bytes = 0;      ///< bytes those reads (and the prompt path's copies) moved
        // §400 (M2-C ruling): the live process-memory fields, sampled at the census call - which
        // the sampling law puts while the tier is open, after serving work, before close().  The
        // pinned complement and the arena live in rss_anon; the gguf_mode cold tail's touched pages
        // live in rss_file; the page-locked footprint is vm_lck.  -1 where unreadable.
        int64_t rss_anon_mib = -1;
        int64_t rss_file_mib = -1;
        int64_t vm_lck_mib = -1;
        // §401: MiB of page-cache duplicates released right after the complement was built
        // (drop_cached_pages with keep = not pinned). 0 on the arena path and off Linux.
        int64_t pages_released_mib = 0;
    };
    HostExpertCensus host_expert_census() const;
    // §406(d): bulk_prefill prices the fused ring's pinned staging twin off the host tier's shape - only a
    // non-arena tier has unpinned blobs to stage, so only that posture pre-allocates the twin at bulk_open.
    HostExpertMode host_expert_mode() const { return host_mode_; }

    /// Live census: slots the tier actually has backed now, and the (layer, expert) pairs it can hold.
    int64_t expert_slots_live() const { return cache_.slots(); }
    int64_t expert_slots_allocated() const { return cache_.full_slots(); }
    int64_t expert_tier_bytes() const { return cache_.bytes(); }

    /// One line per tier, in the units the gate report uses.
    std::string describe_census() const;

private:
    strata::core::ModelGeometry g_;
    std::unique_ptr<IModelArchAdapter> adapter_;
    RuntimeGeometry rg_{};
    strata::core::WeightTable wt_;
    strata::core::NativeDense dense_;
    // §355 M2-C: the host expert source is polymorphic.  Exactly one of the two is built, by
    // Config::host_expert_mode, and `src_` names it; every consumer reads it through ExpertSource.
    std::unique_ptr<strata::core::ArenaExpertSource> arena_src_;
    std::unique_ptr<strata::core::FileExpertSource> file_src_;
    strata::core::ExpertSource* src_ = nullptr;
    HostExpertMode host_mode_ = HostExpertMode::kArena;   // set from Config at open()
    int64_t host_expert_pin_bytes_ = 0;
    int64_t host_pages_released_bytes_ = 0;  // §401: bytes drop_cached_pages gave back at boot
    int64_t host_expert_headroom_bytes_ = 8ll << 30;
    strata::core::NativeHead head_;
    strata::core::NativeEmbed embed_;
    strata::core::ExpertCache cache_;
    std::vector<std::pair<int32_t, int32_t>> ranked_;   ///< the profile's ranking, for the residency service
    std::vector<float> usage_scores_;
    int64_t profile_slots_ = 0;
    std::vector<std::pair<int32_t, int32_t>> warmup_order_;
    size_t warmup_cursor_ = 0;
    bool warmup_done_ = false;
    bool warmup_verified_ = false;
    bool warmup_wrapped_ = false;
    int64_t warmup_filled_slots_ = 0;
    int64_t warmup_filled_bytes_ = 0;
    int64_t warmup_last_resident_ = 0;
    double warmup_ms_ = 0.0;
    void* weight_arena_ = nullptr;
    uint64_t weight_arena_bytes_ = 0;
    int64_t fixed_bytes_ = 0;
    bool loaded_ = false;
};

/// §355 M2-C: the operator-facing names of HostExpertMode, and the parser the serve env knob uses.
/// `parse_host_expert_mode` accepts exactly "arena" | "hybrid" | "mmap" (case-sensitive); anything
/// else returns false and the serve path refuses the boot rather than silently downgrading.
const char* host_expert_mode_name(ModelCore::HostExpertMode m);
bool parse_host_expert_mode(const std::string& s, ModelCore::HostExpertMode& out);

/// §355 M2-C: the process's peak resident set in MiB - VmHWM from /proc/self/status on Linux, the
/// peak working set on Windows, -1 where neither is readable.  This is the number the host-tier
/// census line reports: the pinned arena and the pinned complement both live in it.
int64_t process_peak_rss_mib();

/// §400 (M2-C ruling, Option (a) upgraded): the process's live memory accounting from
/// /proc/self/status.  VmHWM is a process-lifetime latch - one process that has already run an
/// arena leg reports the arena's peak on every later leg - so the host-tier bars bind the LIVE
/// fields instead: rss_anon (the pinned complement and the arena are anonymous pages), rss_file
/// (the mapped expert files' touched pages), vm_lck (the page-locked footprint), vm_swap.
/// Sampled while the tier is open, after serving work, strictly before close().  -1 where a
/// field is unreadable; on Windows vm_hwm is the peak working set and rss_anon the current one,
/// the rest 0 (the gates instrument Linux builds).
struct ProcessMemMiB {
    int64_t vm_hwm = -1;
    int64_t rss_anon = -1;
    int64_t rss_file = -1;
    int64_t vm_lck = -1;
    int64_t vm_swap = -1;
};
ProcessMemMiB process_mem_mib();

}  // namespace hydragen
