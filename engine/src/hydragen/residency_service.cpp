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

void ResidencyService::decay_counts() {
    // One epoch of cooling.  §328 A2 split the census into the tier's own corpus (window) and the prompt-side
    // mass, and both masses decay with it; the async handoff paths call this so a plan that was handed to the
    // worker cools the counts exactly as the synchronous return does.
    for (auto& v : count_w_) v >>= cfg_.decay_shift;
    for (auto& v : count_b_) v >>= cfg_.decay_shift;
    st_.mass_window >>= cfg_.decay_shift;
    st_.mass_bulk >>= cfg_.decay_shift;
}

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

// §330 async: the pinned staging ring the worker runs ahead by.  One slot per plan entry the decode thread is
// willing to publish at a single boundary, so the ring bounds both the pinned bytes and the chunk size.
bool ResidencyService::alloc_ring(std::string& err) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (lay.max_blob <= 0) { err = "residency async: no blob layout"; return false; }
    free_ring();
    bool ok = true;
    for (int64_t i = 0; i < ring_n_; ++i) {
        cudaEvent_t ev = nullptr;
        if (cudaHostAlloc((void**) &ring_buf_[i], lay.max_blob, cudaHostAllocDefault) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            ok = false;
            if (ev) cudaEventDestroy(ev);
            break;
        }
        ring_ev_[i] = ev;
    }
    ring_bytes_ = ok ? (size_t) lay.max_blob : 0;
    if (!ok) {
        free_ring();
        (void) cudaGetLastError();
        err = "residency async: pinned ring allocation failed";
    }
    return ok;
}

void ResidencyService::free_ring() {
    for (int64_t i = 0; i < ring_n_; ++i) {
        if (ring_ev_[i]) {
            cudaEventSynchronize(static_cast<cudaEvent_t>(ring_ev_[i]));
            cudaEventDestroy(static_cast<cudaEvent_t>(ring_ev_[i]));
            ring_ev_[i] = nullptr;
        }
        if (ring_buf_[i]) {
            cudaFreeHost(ring_buf_[i]);
            ring_buf_[i] = nullptr;
        }
    }
    ring_bytes_ = 0;
}

// §330 async: the background staging worker.  It reads the source arena (pointer arithmetic plus madvise) and
// writes pinned host slots.  It never touches ExpertCache, the residency table, VRAM or any CUDA stream except
// to wait on a ring slot's completion event - so nothing it does is visible to a decode window, and the decode
// thread never blocks on it.
void ResidencyService::worker_main(sc::ArenaExpertSource& src) {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        // §330c RING LAW: staging is bounded by PUBLICATION, not by the ring event.  Pinned slot i % ring_n_ is
        // free only once entry i - ring_n_ has been published, because publication is what enqueues that slot's
        // DMA and records its event.  Waiting on the event alone does not enforce it: with a plan backlog deeper
        // than the ring (measured backlog_max 1777 against ring 64 on the §330 async board) the event for entry
        // i - ring_n_ has never been recorded, cudaEventSynchronize on a never-recorded or already-complete event
        // returns at once, and the memcpy below lands on bytes that were never copied to the device - publishing
        // the wrong expert into a slot the residency table then names resident.
        cv_.wait(lk, [&] {
            if (worker_stop_) return true;
            const size_t lim = cfg_.ring_bound
                                   ? std::min(plan_.size(), plan_pos_ + (size_t) ring_n_)
                                   : plan_.size();
            return staged_upto_ < lim;
        });
        if (worker_stop_) break;
        const size_t i = staged_upto_;
        const size_t stage_lim = cfg_.ring_bound
                                     ? std::min(plan_.size(), plan_pos_ + (size_t) ring_n_)
                                     : plan_.size();
        if (i >= stage_lim) continue;                       // spurious wake
        const Entry e = plan_[i];
        lk.unlock();

        const size_t r = i % (size_t) ring_n_;
        // The slot may still be in a DMA the decode thread queued.  Waiting here costs the worker, not the
        // token path; the decode thread only ever records the event.
        if (i >= (size_t) ring_n_ && ring_ev_[r]) cudaEventSynchronize(static_cast<cudaEvent_t>(ring_ev_[r]));

        // Page warming belongs here now: a fault costs this thread, never the window that follows.
        const std::pair<int32_t, int32_t> pr{e.layer, e.incoming};
        auto tw = std::chrono::steady_clock::now();
        src.advise_pairs(&pr, 1);
        st_.warm_ns += ns_since(tw);

        const uint8_t* b = src.blob_stable(e.layer, e.incoming);
        auto ts = std::chrono::steady_clock::now();
        if (b != nullptr) std::memcpy(ring_buf_[r], b, (size_t) e.bytes);
        st_.stage_ns += ns_since(ts);

        lk.lock();
        if (b == nullptr) { ++st_.refused_no_source; if (i < plan_bad_.size()) plan_bad_[i] = 1; }
        staged_upto_ = i + 1;
    }
}

// §330 async: publish the staged prefix of the pending plan.  Runs on the decode thread, at a window boundary,
// and enqueues every copy on the window stream - the same ordering law the synchronous pass has always had.
int64_t ResidencyService::publish_staged(sc::ExpertCache& cache, std::vector<int32_t>& res,
                                         void* stream, std::string& err) {
    if (plan_.empty() || plan_pos_ >= plan_.size()) return 0;
    size_t staged;
    std::vector<uint8_t> bad;
    {
        std::lock_guard<std::mutex> g(mu_);
        staged = staged_upto_;
        const size_t lim = std::min(staged, plan_pos_ + (size_t) ring_n_);
        const size_t from = plan_pos_, to = std::min(lim, plan_bad_.size());
        bad.assign(plan_bad_.begin() + (long) from, plan_bad_.begin() + (long) std::max(from, to));
        bad.resize((size_t) (lim - from), 1);   // no flag yet = treat as unstaged
    }
    const size_t lim = std::min(staged, plan_pos_ + (size_t) ring_n_);
    if (lim <= plan_pos_) { ++st_.async_starved; return 0; }

    // §330c: the publish cursor is a LOCAL until the chunk is enqueued.  plan_pos_ is the worker's staging bound
    // (see the ring law in worker_main), so it advances under mu_, once the copies of this chunk are queued - a
    // worker that woke on a half-advanced cursor could restage a slot whose DMA had not been enqueued.
    size_t p = plan_pos_;
    auto t0 = std::chrono::steady_clock::now();
    int64_t n = 0;
    for (size_t k = 0; p < lim; ++k, ++p) {
        const Entry& e = plan_[p];
        if (bad[k]) { ++st_.refused_no_source; inflight_[(size_t) e.layer * (size_t) n_expert_ + e.incoming] = 0; continue; }
        const size_t r = p % (size_t) ring_n_;
        if (!cache.fill_slot(e.slot, ring_buf_[r], stream, err, e.bytes)) {
            err = "residency async publish: slot " + std::to_string(e.slot) + ": " + err;
            { std::lock_guard<std::mutex> g(mu_); plan_pos_ = p; }
            cv_.notify_all();
            return -1;
        }
        cudaEventRecord(static_cast<cudaEvent_t>(ring_ev_[r]), static_cast<cudaStream_t>(stream));
        int32_t* rr = &res[(size_t) e.layer * (size_t) n_expert_];
        if (e.victim >= 0) {
            cache.replace(e.layer, e.victim, e.incoming);
            rr[e.victim] = sc::kNotResident;
        } else {
            cache.assign_slot(e.layer, e.incoming, e.slot);
        }
        rr[e.incoming] = e.slot;
        inflight_[(size_t) e.layer * (size_t) n_expert_ + e.incoming] = 0;
        // §330c integrity: sample a few published slots per epoch and re-read them at the next boundary, so the
        // claim tested is "the bytes in VRAM are the arena bytes of the expert the table names", not "a copy ran".
        if (cfg_.verify_per_epoch > 0 && verify_taken_ < cfg_.verify_per_epoch) {
            verify_pending_.push_back({e.layer, e.incoming, e.slot, (int32_t) r, e.bytes});
            ++verify_taken_;
        }
        ++st_.swaps;
        ++st_.last_epoch_swaps;
        st_.copy_bytes += e.bytes;
        ++n;
    }
    st_.async_publish_ns += ns_since(t0);
    if (n > 0) ++st_.async_chunks;
    {
        std::lock_guard<std::mutex> g(mu_);
        plan_pos_ = p;
        const size_t backlog = plan_.size() - p;
        if ((int64_t) backlog > st_.async_backlog_max) st_.async_backlog_max = (int64_t) backlog;
        // Did the worker already have a full ring staged ahead of the publish cursor at this boundary?  When this
        // is high, publication is NOT staging-limited; when it is low with a deep plan, the ring bound is the
        // limiter and the swap rate is capped at ring_n_ per window.
        if (p < plan_.size() && staged_upto_ >= p + (size_t) ring_n_) ++st_.async_ring_bound;
        if (p >= plan_.size()) {
            // The worker has completed every entry (publication cannot outrun staging), so it is parked in its
            // wait; reset the handoff state under the lock it parks on.
            plan_.clear();
            plan_bad_.clear();
            plan_pos_ = 0;
            staged_upto_ = 0;
        }
    }
    cv_.notify_all();   // the worker parks at the publication bound; this is what releases it
    return n;
}


// §330c integrity: the re-checkpoint half of the slot checksum.  Every slot sampled at the previous boundary is
// read back from VRAM and compared against the arena source blob for the pair the residency table still names in
// it.  The copy that filled it is ordered on the window stream behind the event recorded for its staging slot, so
// waiting on that slot's current event is sufficient even if the staging slot has since been reused (a later
// event on the same stream is ordered after an earlier one).  This is the check the §330 boards did not have:
// a ring race that publishes the wrong expert's bytes raises the hit rate and keeps every leak counter at zero.
void ResidencyService::verify_recheckpoint(sc::ExpertCache& cache, sc::ArenaExpertSource& src,
                                           std::vector<int32_t>& res, std::string& err) {
    if (verify_pending_.empty()) return;
    for (const Verify& v : verify_pending_) {
        // A slot that changed hands since the publish legitimately holds other bytes: skip, never fail.
        const int32_t cur = cache.slot_of(v.layer, v.incoming);
        if (cur != v.slot) { ++st_.verify_skipped; continue; }
        if (v.ring >= 0 && v.ring < ring_n_ && ring_ev_[v.ring])
            cudaEventSynchronize(static_cast<cudaEvent_t>(ring_ev_[v.ring]));
        const uint8_t* b = src.blob_stable(v.layer, v.incoming);
        if (b == nullptr) { ++st_.verify_skipped; continue; }
        std::string verr;
        if (cache.verify_slot(v.slot, b, verr, v.bytes)) { ++st_.verify_checked; continue; }
        ++st_.verify_checked;
        // verify_slot reports a driver failure and a byte mismatch in the same shape; only the second is a
        // checksum failure.
        if (verr.find("differs from the arena") == std::string::npos) {
            if (err.empty()) err = "residency verify read-back: " + verr;
            ++st_.verify_skipped;
            continue;
        }
        ++st_.verify_bad;
        if (st_.verify_bad <= 5) {   // enough detail to localise the slot class without flooding a board log
            std::fprintf(stderr, "residency verify MISMATCH: layer %d expert %d slot %d (%lld B published): %s\n",
                         (int) v.layer, (int) v.incoming, (int) v.slot, (long long) v.bytes, verr.c_str());
            std::fflush(stderr);
        }
    }
    verify_pending_.clear();
}


void ResidencyService::open(const Config& cfg, int64_t n_layers, int64_t n_expert) {
    free_staging();
    free_ring();
    cfg_ = cfg;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    windows_ = 0;
    force_epoch_ = false;
    force_swaps_ = 0;
    st_ = Stats{};
    ring_n_ = cfg_.async_epoch ? std::min<int64_t>(64, std::max<int64_t>(1, cfg_.stage_ring)) : 0;
    if (worker_.joinable()) {
        { std::lock_guard<std::mutex> g(mu_); worker_stop_ = true; }
        cv_.notify_all();
        worker_.join();
        worker_up_ = false;
    }
    worker_stop_ = false;
    plan_.clear();
    plan_bad_.clear();
    plan_pos_ = 0;
    staged_upto_ = 0;
    if (cfg_.enabled)    count_w_.assign((size_t) n_layers_ * (size_t) n_expert_, 0u);
    count_b_.assign((size_t) n_layers_ * (size_t) n_expert_, 0u);
    if (cfg_.enabled)    inflight_.assign((size_t) n_layers_ * (size_t) n_expert_, 0u);
    else                 inflight_.clear();
}

void ResidencyService::close() {
    {
        std::lock_guard<std::mutex> g(mu_);
        worker_stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    worker_up_ = false;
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
        if (cfg_.async_epoch) {
            std::fprintf(stderr,
                         "residency async: ring %lld x %zu B | decode-thread publish ms %.1f over %lld chunks "
                         "| starved %lld deferred %lld backlog_max %lld ring_bound %lld law %s | worker warm ms %.1f "
                         "stage ms %.1f\n",
                         (long long) ring_n_, ring_bytes_, st_.async_publish_ns / ms,
                         (long long) st_.async_chunks, (long long) st_.async_starved,
                         (long long) st_.async_deferred, (long long) st_.async_backlog_max,
                         (long long) st_.async_ring_bound, cfg_.ring_bound ? "on" : "OFF-TEST",
                         st_.warm_ns / ms, st_.stage_ns / ms);
        }
        if (cfg_.verify_per_epoch > 0) {
            // Samples still queued when the board ended never got their re-checkpoint window; count them, do not
            // quietly drop them.
            st_.verify_skipped += (int64_t) verify_pending_.size();
            verify_pending_.clear();
            std::fprintf(stderr,
                         "residency verify: device read-backs checked %lld MISMATCH %lld skipped %lld "
                         "(budget %lld per epoch)\n",
                         (long long) st_.verify_checked, (long long) st_.verify_bad,
                         (long long) st_.verify_skipped, (long long) cfg_.verify_per_epoch);
        }
    }
    free_staging();
    free_ring();
    count_w_.clear();
    count_b_.clear();
    inflight_.clear();
    n_layers_ = n_expert_ = 0;
    cfg_ = Config{};
}

bool ResidencyService::epoch_window_end(sc::ExpertCache& cache, sc::ArenaExpertSource& src,
                                        std::vector<int32_t>& res, void* stream, std::string& err,
                                        const std::vector<std::pair<int32_t, int32_t>>* fallback_ranking,
                                        bool drain_now) {
    if (!cfg_.enabled || res.empty()) return true;
    const int64_t live_slots = cache.slots();
    if (live_slots <= 0) return true;   // tier physically released (e.g. during bulk prime)

    // §330 async: drain the staging ring at EVERY window end, not only at epoch boundaries - the plan of one
    // epoch is published in fixed-size chunks over the windows that follow it, each chunk enqueued on the
    // window stream ahead of that window's kernels.
    const bool async = cfg_.async_epoch && !drain_now && ring_n_ > 0;
    if (async) {
        // §330c: re-checkpoint the slots published at the PREVIOUS boundary before queueing anything new - they
        // have now survived the window that could first read them, which is the "first read" half of the check.
        if (cfg_.verify_per_epoch > 0) verify_recheckpoint(cache, src, res, err);
        if (publish_staged(cache, res, stream, err) < 0) return false;
    } else if (!plan_.empty()) {
        // A synchronous pass (the bulk-prefill tier restore) is about to rebuild what the tier holds.  Any
        // plan still draining was decided against the table that pass is replacing: drop it rather than let it
        // publish into slots the restore has already reassigned.
        std::lock_guard<std::mutex> g(mu_);
        for (size_t i = plan_pos_; i < plan_.size(); ++i)
            inflight_[(size_t) plan_[i].layer * (size_t) n_expert_ + plan_[i].incoming] = 0;
        plan_.clear();
        plan_bad_.clear();
        plan_pos_ = 0;
        staged_upto_ = 0;
        cv_.notify_all();
    }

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
    std::vector<Entry> plan;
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
        const uint8_t* fl = inflight_.empty() ? nullptr : &inflight_[(size_t) L * (size_t) n_expert_];
        const int64_t nbL = (int64_t) lay.blob_bytes(L);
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
            } else if (c[e] > 0 && (fl == nullptr || !fl[e])) {
                // A pair already queued for a slot by an earlier epoch is not in the table yet; re-deciding it
                // would seat the same pair in a second slot.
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
            plan.push_back({(int32_t) L, -1, inc, empty_slots[ei++], nbL});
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
                if (fl != nullptr && fl[inc]) continue;
                plan.push_back({(int32_t) L, -1, inc, empty_slots[ei++], nbL});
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
            plan.push_back({(int32_t) L, victim, w.second, slot, nbL});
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

    if (async) {
        // §330: hand the plan to the staging worker.  Nothing is copied or published here; the decode thread
        // returns to the token path and the plan lands on later window boundaries, in ring-sized chunks.
        if (!plan_.empty()) {
            ++st_.async_deferred;              // the previous epoch's plan is still draining
            decay_counts();
            return true;
        }
        if (ring_bytes_ == 0 && !alloc_ring(err)) {
            ring_n_ = 0;                      // no ring: this and later epochs take the synchronous path
            (void) cudaGetLastError();
            err.clear();
        } else if (ring_bytes_ != 0) {
            for (const auto& e : plan) inflight_[(size_t) e.layer * (size_t) n_expert_ + e.incoming] = 1;
            verify_taken_ = 0;            // §330c: the checksum sample budget is per decision, not per board
            // Samples still queued from the plan being replaced will never get their re-checkpoint window.
            // Count them, do not quietly drop them - the close line's skipped must explain the gap between
            // budget x epochs and the checked count.
            st_.verify_skipped += (int64_t) verify_pending_.size();
            verify_pending_.clear();
            {
                std::lock_guard<std::mutex> g(mu_);
                plan_ = std::move(plan);
                plan_bad_.assign(plan_.size(), 0);
                plan_pos_ = 0;
                staged_upto_ = 0;
            }
            if (!worker_up_) {
                worker_up_ = true;
                worker_ = std::thread([this, &src] { worker_main(src); });
            }
            cv_.notify_all();
            decay_counts();
            return true;
        }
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
