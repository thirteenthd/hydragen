// engine/src/hydragen/residency_service.cpp - the epoch decision (§308 M1b).
#include "hydragen/residency_service.hpp"

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"   // the pack's per-layer blob size: a swap copies the blob, not the slot

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <utility>

namespace hydragen {

namespace sc = strata::core;

namespace {
// §330 P0: host-phase clock for the epoch pass.  Cheap (two clock reads per phase) and only ever summed, so it
// can sit inside the per-swap loop without moving the number it measures.
inline int64_t ns_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t).count();
}
}  // namespace

void ResidencyService::free_staging() {
    for (int i = 0; i < 2; ++i) {
        if (pin_ev_[i]) {
            cudaEventSynchronize(static_cast<cudaEvent_t>(pin_ev_[i]));
            cudaEventDestroy(static_cast<cudaEvent_t>(pin_ev_[i]));
            pin_ev_[i] = nullptr;
        }
        if (pin_buf_[i]) {
            cudaFreeHost(pin_buf_[i]);
            pin_buf_[i] = nullptr;
        }
    }
    pin_bytes_ = 0;
}

void ResidencyService::open(const Config& cfg, int64_t n_layers, int64_t n_expert) {
    free_staging();
    cfg_ = cfg;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    windows_ = 0;
    force_epoch_ = false;
    force_swaps_ = 0;
    st_ = Stats{};
    if (cfg_.enabled)    count_w_.assign((size_t) n_layers_ * (size_t) n_expert_, 0u);
    count_b_.assign((size_t) n_layers_ * (size_t) n_expert_, 0u);
}

void ResidencyService::close() {
    if (cfg_.enabled && st_.epochs > 0) {
        // §330 P0: the epoch pass has never been span-instrumented; §329 P2 attributed ~11 ms of every T=1
        // window to it by subtraction.  Print the split at teardown so the claim is a measurement.
        const double ms = 1e6;
        std::fprintf(stderr,
                     "residency pass: epochs %lld swaps %lld copy_mb %lld | host ms decide %.1f warm %.1f "
                     "stage %.1f issue %.1f sync %.1f total %.1f | per-epoch %.2f ms (cadence %lld windows)\n",
                     (long long) st_.epochs, (long long) st_.swaps, (long long) (st_.copy_bytes >> 20),
                     st_.decide_ns / ms, st_.warm_ns / ms, st_.stage_ns / ms, st_.issue_ns / ms, st_.sync_ns / ms,
                     (st_.decide_ns + st_.warm_ns + st_.stage_ns + st_.issue_ns + st_.sync_ns) / ms,
                     (double) (st_.decide_ns + st_.warm_ns + st_.stage_ns + st_.issue_ns + st_.sync_ns) / ms /
                         (double) st_.epochs,
                     (long long) cfg_.epoch_windows);
    }
    free_staging();
    count_w_.clear();
    count_b_.clear();
    n_layers_ = n_expert_ = 0;
    cfg_ = Config{};
}

bool ResidencyService::epoch_window_end(sc::ExpertCache& cache, sc::ArenaExpertSource& src,
                                        std::vector<int32_t>& res, void* stream, std::string& err,
                                        const std::vector<std::pair<int32_t, int32_t>>* fallback_ranking) {
    if (!cfg_.enabled || res.empty()) return true;
    const int64_t live_slots = cache.slots();
    if (live_slots <= 0) return true;   // tier physically released (e.g. during bulk prime)
    if (++windows_ < cfg_.epoch_windows && !force_epoch_) return true;
    windows_ = 0;
    force_epoch_ = false;
    ++st_.epochs;
    st_.last_epoch_swaps = 0;

    // §328 A2: the tier answers WINDOW traffic - a bulk pass runs with the tier released (bulk_open clears
    // residency), so its routing mass describes a corpus the tier is never asked about.  Rank by the window
    // histogram whenever it has mass; before the first window, or with window_ranking off (note() then puts
    // every origin in count_b_), this reads the single combined histogram §308 read.
    const bool use_window = cfg_.window_ranking && st_.mass_window > 0;
    const std::vector<uint32_t>& cnt = use_window ? count_w_ : count_b_;
    st_.ranking_is_window = use_window;

    const auto& lay = strata::kernels::cpu::expert_layout();
    int64_t budget = cfg_.max_swaps_per_epoch;
    if (force_swaps_ > budget) budget = force_swaps_;
    force_swaps_ = 0;

    // Pass 1: decide.  Per layer, fill any empty live slots first (e.g. after a bulk-prime tier release + grow)
    // from the counted routing mass (and optionally fallback_ranking if a layer still has empty slots), then swap
    // resident pairs the counts no longer favour for strictly hotter non-resident candidates, up to the per-layer
    // budget share.
    struct Swap { int32_t layer, victim, incoming, slot; };
    std::vector<Swap> plan;
    std::vector<std::pair<int64_t, int32_t>> want, held;
    std::vector<std::pair<int32_t, int32_t>> advise;
    std::vector<std::vector<int32_t>> fb_per_layer;
    bool fb_built = false;

    const int64_t per_layer = std::max<int64_t>(1, budget / n_layers_);
    auto t_dec = std::chrono::steady_clock::now();
    for (int64_t L = 0; L < n_layers_; ++L) {
        int64_t layer_budget = per_layer;
        const uint32_t* c = &cnt[(size_t) L * (size_t) n_expert_];
        int32_t* r = &res[(size_t) L * (size_t) n_expert_];
        int64_t lo = 0, hi = 0;
        cache.layer_slot_range(L, lo, hi);
        if (hi > live_slots) hi = live_slots;

        std::vector<uint8_t> slot_used((size_t) std::max<int64_t>(0, hi - lo), 0);
        std::vector<uint8_t> expert_taken((size_t) n_expert_, 0);
        want.clear(); held.clear();
        for (int32_t e = 0; e < (int32_t) n_expert_; ++e) {
            if (r[e] != sc::kNotResident) {
                held.emplace_back((int64_t) c[e], e);
                expert_taken[(size_t) e] = 1;
                if (r[e] >= lo && r[e] < hi) slot_used[(size_t) (r[e] - lo)] = 1;
            } else if (c[e] > 0) {
                want.emplace_back((int64_t) c[e], e);
            }
        }
        std::vector<int32_t> empty_slots;
        for (int64_t s = lo; s < hi; ++s)
            if (!slot_used[(size_t) (s - lo)]) empty_slots.push_back((int32_t) s);

        if (want.empty() && empty_slots.empty()) continue;
        std::sort(want.begin(), want.end(), std::greater<std::pair<int64_t, int32_t>>());
        size_t wi = 0, ei = 0;
        while (ei < empty_slots.size() && wi < want.size() && layer_budget > 0) {
            const int32_t inc = want[wi++].second;
            plan.push_back({(int32_t) L, -1, inc, empty_slots[ei++]});
            expert_taken[(size_t) inc] = 1;
            --layer_budget;
            --budget;
        }
        if (ei < empty_slots.size() && layer_budget > 0 && fallback_ranking && !fallback_ranking->empty()) {
            if (!fb_built) {
                fb_per_layer.resize((size_t) n_layers_);
                for (const auto& pr : *fallback_ranking)
                    if (pr.first >= 0 && pr.first < n_layers_ && pr.second >= 0 && pr.second < n_expert_)
                        fb_per_layer[(size_t) pr.first].push_back(pr.second);
                fb_built = true;
            }
            for (int32_t inc : fb_per_layer[(size_t) L]) {
                if (ei >= empty_slots.size() || layer_budget <= 0) break;
                if (expert_taken[(size_t) inc]) continue;
                plan.push_back({(int32_t) L, -1, inc, empty_slots[ei++]});
                expert_taken[(size_t) inc] = 1;
                --layer_budget;
                --budget;
            }
        }
        if (wi >= want.size() || held.empty() || layer_budget <= 0) continue;
        std::sort(held.begin(), held.end());
        size_t vi = 0;
        for (; wi < want.size(); ++wi) {
            const auto& w = want[wi];
            if (layer_budget <= 0) break;
            // §328 A2b: take a slot only when the candidate is DECISIVELY hotter than the coolest holder.  The
            // band scales with the holder's own count (a count-2 holder needs a count-3 candidate at shift=1,
            // a count-20 holder needs 30), because the counts are a decayed sample of a few hundred routed
            // entries per layer per epoch and adjacent counts are the same temperature.  shift=30 collapses
            // the band to one count, which is the pre-A2b rule.
            while (vi < held.size() &&
                   held[vi].first + std::max<uint32_t>(1u, held[vi].first >> cfg_.swap_margin_shift) > w.first) ++vi;
            if (vi >= held.size()) break;
            const int32_t victim = held[vi].second;
            const int32_t slot = r[victim];
            plan.push_back({(int32_t) L, victim, w.second, slot});
            held[vi] = {w.first, w.second};      // the slot now holds the incoming pair
            ++vi;
            --layer_budget;
            --budget;
        }
    }
    st_.decide_ns += ns_since(t_dec);
    if (plan.empty()) {
        for (auto& v : count_w_) v >>= cfg_.decay_shift;
        for (auto& v : count_b_) v >>= cfg_.decay_shift;
        st_.mass_window >>= cfg_.decay_shift;
        st_.mass_bulk >>= cfg_.decay_shift;
        return true;
    }

    // Pass 2: warm the host pages first.  The arena is one mmap of the pack; a pair this epoch never touched
    // faults during its copy, and a fault inside a queued copy is the one thing that would put the swap on the
    // token path's critical line.  advise_pairs is the same block-warm the startup fill uses.
    advise.reserve(plan.size());
    for (const auto& s : plan) advise.emplace_back(s.layer, s.incoming);
    auto t_warm = std::chrono::steady_clock::now();
    src.advise_pairs(advise.data(), (int64_t) advise.size());
    st_.warm_ns += ns_since(t_warm);

    // For large bulk refills (>= 64 blobs, e.g. prompt->decode tier restore after bulk prime), stage through a
    // tiny pinned double-buffer so PCIe runs at pinned DMA bandwidth instead of pageable bounce-buffer speed.
    bool use_pin = plan.size() >= 64 && lay.max_blob > 0;
    if (use_pin && (pin_buf_[0] == nullptr || pin_bytes_ < lay.max_blob)) {
        free_staging();
        bool pok = true;
        for (int i = 0; i < 2; ++i) {
            cudaEvent_t ev = nullptr;
            if (cudaHostAlloc((void**) &pin_buf_[i], lay.max_blob, cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                pok = false;
                if (ev) cudaEventDestroy(ev);
                break;
            }
            pin_ev_[i] = ev;
        }
        if (pok) pin_bytes_ = lay.max_blob;
        else { free_staging(); (void) cudaGetLastError(); use_pin = false; }
    }

    // Pass 3: copy on the window stream, then publish.  The order matters: the residency table must not name a
    // slot whose bytes have not been queued yet, and the driver orders the copy ahead of the next window's
    // grouped launch because both sit on this stream.
    cudaStream_t cu_s = static_cast<cudaStream_t>(stream);
    int64_t staged = 0;
    for (const auto& s : plan) {
        auto t_stage = std::chrono::steady_clock::now();
        const uint8_t* b = src.blob_stable(s.layer, s.incoming);
        if (b == nullptr) { ++st_.refused_no_source; st_.stage_ns += ns_since(t_stage); continue; }
        const int64_t nb = (int64_t) lay.blob_bytes(s.layer);
        const uint8_t* copy_src = b;
        const int h = use_pin ? (int) (staged & 1) : 0;
        if (use_pin) {
            cudaEvent_t ev = static_cast<cudaEvent_t>(pin_ev_[h]);
            if (staged >= 2) {
                st_.stage_ns += ns_since(t_stage);
                auto t_sync = std::chrono::steady_clock::now();
                if (cudaEventSynchronize(ev) != cudaSuccess) {
                    err = "residency epoch: pinned staging event failed";
                    return false;
                }
                st_.sync_ns += ns_since(t_sync);
                t_stage = std::chrono::steady_clock::now();
            }
            std::memcpy(pin_buf_[h], b, (size_t) nb);
            copy_src = pin_buf_[h];
        }
        st_.stage_ns += ns_since(t_stage);
        auto t_issue = std::chrono::steady_clock::now();
        if (!cache.fill_slot(s.slot, copy_src, stream, err, nb)) {
            err = "residency epoch: slot " + std::to_string(s.slot) + ": " + err;
            return false;
        }
        if (use_pin) {
            cudaEventRecord(static_cast<cudaEvent_t>(pin_ev_[h]), cu_s);
            ++staged;
        }
        int32_t* r = &res[(size_t) s.layer * (size_t) n_expert_];
        if (s.victim >= 0) {
            cache.replace(s.layer, s.victim, s.incoming);
            r[s.victim] = sc::kNotResident;
        } else {
            cache.assign_slot(s.layer, s.incoming, s.slot);
        }
        r[s.incoming] = s.slot;
        st_.issue_ns += ns_since(t_issue);
        ++st_.swaps;
        ++st_.last_epoch_swaps;
        st_.copy_bytes += nb;
    }
    if (use_pin && staged > 0) {
        // Ensure the last two pinned buffers have finished DMA before returning (caller may call again immediately).
        const int wait_n = staged >= 2 ? 2 : 1;
        auto t_sync = std::chrono::steady_clock::now();
        for (int i = 0; i < wait_n; ++i)
            cudaEventSynchronize(static_cast<cudaEvent_t>(pin_ev_[i]));
        st_.sync_ns += ns_since(t_sync);
    }

    for (auto& v : count_w_) v >>= cfg_.decay_shift;
    for (auto& v : count_b_) v >>= cfg_.decay_shift;
    st_.mass_window >>= cfg_.decay_shift;
    st_.mass_bulk >>= cfg_.decay_shift;
    return true;
}

}  // namespace hydragen
