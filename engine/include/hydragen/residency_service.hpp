// engine/include/hydragen/residency_service.hpp - §308 M1b: the L4 epoch swap over the expert tier.
//
// WHY IT EXISTS, MEASURED ON THIS BOX.  The static profile fill on the C4 four-stream arm hits 9.6 percent.
// The routed-pair trace of that same run (/tmp/m1btr, 214,656 layer-windows) says why the fill is the wrong
// ranking rather than the wrong capacity: the run routes to 19,277 distinct (layer, expert) pairs, and the
// learned profile's first 3,936 ranked pairs share only 672 of them - the profile ranks a DIFFERENT corpus.
// Scoring that trace, a perfect per-layer LRU reaches 84.6 percent on the SAME 1,824 slots the static fill
// used, and 93.0 percent at 3,936.  The card was never the limit; the ranking was.
//
// So this service counts the routing the process actually does and, at each epoch boundary, retargets the
// tier's slots toward the live hot set.  It is a POLICY, not a cache: `ExpertCache::admit` still never evicts
// (R4.1 keeps eviction a measured question), and every eviction here is an explicit, counted, per-layer
// decision with a bounded per-epoch byte budget.
#ifndef HYDRAGEN_RESIDENCY_SERVICE_HPP
#define HYDRAGEN_RESIDENCY_SERVICE_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace strata { namespace core { class ArenaExpertSource; class ExpertCache; } }

namespace hydragen {

class ResidencyService {
public:
    struct Config {
        bool enabled = false;
        int64_t epoch_windows = 32;         ///< windows per epoch: the swap cadence
        int64_t max_swaps_per_epoch = 384;  ///< bounds the PCIe bytes one epoch can add
        int decay_shift = 1;                ///< counts >>= 1 per epoch: an old hot set cools
    };
    struct Stats {
        int64_t epochs = 0;
        int64_t swaps = 0;
        int64_t copy_bytes = 0;
        int64_t last_epoch_swaps = 0;
        int64_t refused_no_source = 0;
    };

    void open(const Config& cfg, int64_t n_layers, int64_t n_expert);
    void close();
    bool enabled() const { return cfg_.enabled; }
    const Config& config() const { return cfg_; }
    const Stats& stats() const { return st_; }

    /// One layer-window's routed ids (`n` rows x topk).  Cheap: a u32 histogram the swap decision reads.
    void note(int layer, const int32_t* ids, int64_t n) {
        if (!cfg_.enabled || layer < 0) return;
        uint32_t* c = &count_[(size_t) layer * (size_t) n_expert_];
        for (int64_t i = 0; i < n; ++i) ++c[(size_t) ids[i]];
    }

    /// One window done.  At the epoch boundary, retarget the tier: for every layer, the resident pairs the
    /// counts no longer favour give their slot to the counted pairs that are not resident, hottest candidate
    /// first, never evicting a pair hotter than its candidate, up to the per-epoch cap.
    ///
    /// The copies go on `stream` - the stream the NEXT window's expert kernels run on - so the driver orders
    /// them: no wait node, no host sync, and the swap overlaps the window that follows.  `res` is the hook's
    /// residency table (layer*n_expert -> slot, or kNotResident); it is updated in place and ExpertCache's own
    /// table follows through `replace`, so the pool and the hook keep agreeing on who is resident.
    bool epoch_window_end(strata::core::ExpertCache& cache, strata::core::ArenaExpertSource& src,
                          std::vector<int32_t>& res, void* stream, std::string& err);

private:
    Config cfg_;
    Stats st_{};
    int64_t n_layers_ = 0, n_expert_ = 0;
    int64_t windows_ = 0;
    std::vector<uint32_t> count_;   ///< per (layer, expert): this epoch's routing mass
};

}  // namespace hydragen

#endif
