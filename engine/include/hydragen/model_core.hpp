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
#include <string>
#include <vector>

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/weights.hpp"

namespace hydragen {

class ModelCore {
public:
    struct Config {
        std::string pack_dir;                  ///< the artifact pack: index.txt, experts.bin, native_experts.txt
        std::vector<std::string> native_shards;///< the model's GGUF shards (--native first, then --ple-gguf)
        std::string expert_profile;            ///< --expert-profile ranking; empty: no static plan
        int threads = 11;                      ///< the CPU expert arena's loader threads (the 5900X's 11)
        bool include_ple_key = true;           ///< the PLE key tensor is served natively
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
    bool loaded() const { return loaded_; }

    strata::core::WeightTable& weights() { return wt_; }
    strata::core::NativeDense& native_dense() { return dense_; }
    strata::core::ArenaExpertSource& expert_source() { return src_; }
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
                          bool rebalance = false, int min_slots_per_layer = 16);

    /// Fill the open tier from the profile ranking: admit + copy the hottest blobs into slots (the shipped
    /// drive's profile fill, generate.cpp:9100-9125, same law: one slot per ranked pair until the tier is
    /// full, then a read-back of one slot proves the residency table and the bytes agree).  Call AFTER
    /// open_expert_tier.  Idempotent: a second call fills nothing.
    bool fill_expert_tier(std::string& err);
    int64_t expert_tier_filled() const { return cache_.resident(); }

    /// Live census: slots the tier actually has backed now, and the (layer, expert) pairs it can hold.
    int64_t expert_slots_live() const { return cache_.slots(); }
    int64_t expert_slots_allocated() const { return cache_.full_slots(); }
    int64_t expert_tier_bytes() const { return cache_.bytes(); }

    /// One line per tier, in the units the gate report uses.
    std::string describe_census() const;

private:
    strata::core::ModelGeometry g_;
    strata::core::WeightTable wt_;
    strata::core::NativeDense dense_;
    strata::core::ArenaExpertSource src_;
    strata::core::NativeHead head_;
    strata::core::NativeEmbed embed_;
    strata::core::ExpertCache cache_;
    std::vector<std::pair<int32_t, int32_t>> ranked_;   ///< the profile's ranking, for the residency service
    int64_t profile_slots_ = 0;
    void* weight_arena_ = nullptr;
    uint64_t weight_arena_bytes_ = 0;
    int64_t fixed_bytes_ = 0;
    bool loaded_ = false;
};

}  // namespace hydragen
