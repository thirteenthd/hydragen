// engine/src/hydragen/residency_service.cpp - the epoch decision (§308 M1b).
#include "hydragen/residency_service.hpp"

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"   // the pack's per-layer blob size: a swap copies the blob, not the slot

#include <algorithm>
#include <utility>

namespace hydragen {

namespace sc = strata::core;

void ResidencyService::open(const Config& cfg, int64_t n_layers, int64_t n_expert) {
    cfg_ = cfg;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    windows_ = 0;
    st_ = Stats{};
    if (cfg_.enabled) count_.assign((size_t) n_layers_ * (size_t) n_expert_, 0u);
}

void ResidencyService::close() { count_.clear(); n_layers_ = n_expert_ = 0; cfg_ = Config{}; }

bool ResidencyService::epoch_window_end(sc::ExpertCache& cache, sc::ArenaExpertSource& src,
                                        std::vector<int32_t>& res, void* stream, std::string& err) {
    if (!cfg_.enabled || res.empty()) return true;
    if (++windows_ < cfg_.epoch_windows) return true;
    windows_ = 0;
    ++st_.epochs;
    st_.last_epoch_swaps = 0;

    const auto& lay = strata::kernels::cpu::expert_layout();
    int64_t budget = cfg_.max_swaps_per_epoch;

    // Pass 1: decide.  Per layer, the counted non-resident pairs sorted hottest-first, and the resident pairs
    // sorted coolest-first.  A candidate takes a resident's slot only while the resident is strictly cooler,
    // so a swap is always a move up in observed routing mass - never a coin flip.
    struct Swap { int32_t layer, victim, incoming, slot; };
    std::vector<Swap> plan;
    std::vector<std::pair<int64_t, int32_t>> want, held;
    std::vector<std::pair<int32_t, int32_t>> advise;
    for (int64_t L = 0; L < n_layers_ && budget > 0; ++L) {
        const uint32_t* c = &count_[(size_t) L * (size_t) n_expert_];
        int32_t* r = &res[(size_t) L * (size_t) n_expert_];
        want.clear(); held.clear();
        for (int32_t e = 0; e < (int32_t) n_expert_; ++e) {
            if (r[e] != sc::kNotResident) held.emplace_back((int64_t) c[e], e);
            else if (c[e] > 0) want.emplace_back((int64_t) c[e], e);
        }
        if (want.empty() || held.empty()) continue;
        std::sort(want.begin(), want.end(), std::greater<std::pair<int64_t, int32_t>>());
        std::sort(held.begin(), held.end());
        size_t vi = 0;
        for (const auto& w : want) {
            if (budget <= 0) break;
            while (vi < held.size() && held[vi].first >= w.first) ++vi;   // nothing cooler left to take
            if (vi >= held.size()) break;
            const int32_t victim = held[vi].second;
            const int32_t slot = r[victim];
            plan.push_back({(int32_t) L, victim, w.second, slot});
            held[vi] = {w.first, w.second};      // the slot now holds the incoming pair
            ++vi;
            --budget;
        }
    }
    if (plan.empty()) {
        for (auto& v : count_) v >>= cfg_.decay_shift;
        return true;
    }

    // Pass 2: warm the host pages first.  The arena is one mmap of the pack; a pair this epoch never touched
    // faults during its copy, and a fault inside a queued copy is the one thing that would put the swap on the
    // token path's critical line.  advise_pairs is the same block-warm the startup fill uses.
    advise.reserve(plan.size());
    for (const auto& s : plan) advise.emplace_back(s.layer, s.incoming);
    src.advise_pairs(advise.data(), (int64_t) advise.size());

    // Pass 3: copy on the window stream, then publish.  The order matters: the residency table must not name a
    // slot whose bytes have not been queued yet, and the driver orders the copy ahead of the next window's
    // grouped launch because both sit on this stream.
    for (const auto& s : plan) {
        const uint8_t* b = src.blob_stable(s.layer, s.incoming);
        if (b == nullptr) { ++st_.refused_no_source; continue; }
        const int64_t nb = (int64_t) lay.blob_bytes(s.layer);
        if (!cache.fill_slot(s.slot, b, stream, err, nb)) {
            err = "residency epoch: slot " + std::to_string(s.slot) + ": " + err;
            return false;
        }
        cache.replace(s.layer, s.victim, s.incoming);
        int32_t* r = &res[(size_t) s.layer * (size_t) n_expert_];
        r[s.victim] = sc::kNotResident;
        r[s.incoming] = s.slot;
        ++st_.swaps;
        ++st_.last_epoch_swaps;
        st_.copy_bytes += nb;
    }

    for (auto& v : count_) v >>= cfg_.decay_shift;
    return true;
}

}  // namespace hydragen
