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

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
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
        /// §328 A2: rank the tier by the traffic the tier actually serves.  A `BulkPrefillPass` layer runs
        /// with the tier RELEASED (bulk_open clears residency), so its routing mass is a census of prompt
        /// tokens the tier will never be asked about; mixing it into the same histogram ranks the tier by a
        /// corpus it does not serve.  Off keeps the single combined histogram (the §308 path, byte-identical).
        bool window_ranking = true;
        /// §328 A2b: a hysteresis band on the swap.  The counts are a decayed sample of a few hundred routed
        /// entries per layer per epoch, so a pair at count 2 and a pair at count 3 are the same temperature.
        /// Taking that slot costs a PCIe blob copy inside the next window, and 328c measured what an unbanded
        /// rule spends: 482,053 swaps / 794 GiB of copies in one wave, ~16 ms of DMA per C1 window.  A victim
        /// is only taken when the candidate is hotter by `victim + (victim >> shift)`; shift=30 makes the band
        /// one count, which is the pre-A2b rule (strictly hotter).
        int swap_margin_shift = 1;
        // §330: run the epoch pass's byte-moving off the decode thread.  The decision and the publication stay
        // on the decode thread (see the publication rule at `epoch_window_end`); a worker thread only warms
        // source pages and fills the pinned staging ring ahead of the boundaries that will drain it.
        bool async_epoch = false;
        int64_t stage_ring = 64;            ///< pinned staging slots the worker runs ahead by
        /// §330c integrity check: read back K published DEVICE slots per epoch and compare them against the arena
        /// source blob for the pair the residency table names in that slot.  This is the checksum the §330 boards
        /// lacked: it asks whether the bytes in VRAM are the bytes the table claims, not whether the copy ran.
        /// 0 = off (the default; the engine path stays byte-identical).
        int64_t verify_per_epoch = 0;
        /// §330c TEST-ONLY: set false to reproduce the pre-fix staging race on the same binary, so the defect is a
        /// measurement rather than an assertion.  Nothing on a proof arm should ever set it; the async close table
        /// prints the law state and the serve path warns when it is off.
        bool ring_bound = true;
    };
    /// Who routed the ids a `note` reports.  The default is Bulk so a caller that says nothing is assumed to
    /// be the bulk pass; the window path names Window explicitly.
    enum class Origin : uint8_t { Window = 0, Bulk = 1 };
    struct Stats {
        int64_t epochs = 0;
        int64_t swaps = 0;
        int64_t copy_bytes = 0;
        int64_t last_epoch_swaps = 0;
        int64_t refused_no_source = 0;
        int64_t mass_window = 0;   ///< the live window-side counts (decayed, like the ranking itself)
        int64_t mass_bulk = 0;     ///< and the bulk-prefill-side counts
        bool ranking_is_window = false;  ///< which of the two the last decision read
        // §330 P0: the split of the epoch pass by host phase.  §329 P2 put ~11 ms of every T=1 window outside
        // every instrumented span and credited it to this pass; these counters measure that claim per phase so
        // the async move is judged against a number, not an attribution.
        int64_t decide_ns = 0;        // pass 1: census scan, per-layer sort, swap plan
        int64_t warm_ns = 0;          // pass 2: source page warming (advise_pairs)
        int64_t stage_ns = 0;         // pass 3: blob_stable + host copy into the pinned staging buffer
        int64_t issue_ns = 0;         // pass 3: cudaMemcpyAsync + cudaEventRecord
        int64_t sync_ns = 0;          // pass 3: cudaEventSynchronize waits on the staging buffers
        // §330 async path: what the decode thread actually paid, and whether the worker kept up.
        int64_t async_publish_ns = 0;  // decode-thread cost of publishing staged swaps
        int64_t async_chunks = 0;      // boundaries at which at least one staged swap was published
        int64_t async_starved = 0;     // boundaries with a plan pending and nothing staged yet
        int64_t async_deferred = 0;    // epoch boundaries that skipped a decision: the last plan still draining
        int64_t async_backlog_max = 0; // deepest unpublished plan backlog, in swaps
        int64_t async_ring_bound = 0;  // §330c: worker wakes that found staging already at the publication bound
        // §330c integrity: device-slot read-backs compared against the arena source blob they should equal.
        int64_t verify_checked = 0;    // read-backs compared
        int64_t verify_bad = 0;        // and the mismatches: a slot the table names resident holds other bytes
        int64_t verify_skipped = 0;    // slots that changed hands before the re-checkpoint, so not comparable
    };

    ResidencyService() = default;
    ~ResidencyService() { close(); }
    ResidencyService(const ResidencyService&) = delete;
    ResidencyService& operator=(const ResidencyService&) = delete;

    void open(const Config& cfg, int64_t n_layers, int64_t n_expert);
    void close();
    bool enabled() const { return cfg_.enabled; }
    const Config& config() const { return cfg_; }
    const Stats& stats() const { return st_; }

    /// One layer-window's routed ids (`n` rows x topk).  Cheap: a u32 histogram the swap decision reads.
    void note(int layer, const int32_t* ids, int64_t n, Origin o = Origin::Bulk) {
        if (!cfg_.enabled || layer < 0) return;
        const bool win = (o == Origin::Window) && cfg_.window_ranking;
        uint32_t* c = &(win ? count_w_ : count_b_)[(size_t) layer * (size_t) n_expert_];
        for (int64_t i = 0; i < n; ++i) ++c[(size_t) ids[i]];
        if (win) st_.mass_window += n; else st_.mass_bulk += n;
    }

    /// Decide at the NEXT window end whatever the epoch counter says, and raise that epoch's swap budget to
    /// `min_swaps` for the decision.  The serve path calls this the moment a slot's prompt read ends: the
    /// prompt's routed census is the census the reply is about to route, and the cadence alone does not use it
    /// in time - a decode window is one cell, so `epoch_windows` windows is `epoch_windows` decoded tokens,
    /// and §320 measured the reply's first ~30-90 tokens paying ~30 ms/token while the tier catches up.
    /// The budget floor is the other half: one prompt read can name a hot set far larger than the steady-state
    /// per-epoch cap can seat in a single decision.
    void break_epoch(int64_t min_swaps = 0) {
        force_epoch_ = true;
        if (min_swaps > force_swaps_) force_swaps_ = min_swaps;
    }

    /// One window done.  At the epoch boundary, retarget the tier: for every layer, any empty live slots (e.g.
    /// after a bulk-prime tier release + grow) are filled first from the counted routing mass (and optionally
    /// `fallback_ranking` if a layer still has empty slots), then resident pairs the counts no longer favour give
    /// their slot to counted non-resident pairs, hottest candidate first, never evicting a pair hotter than its
    /// candidate, up to the per-epoch cap.
    ///
    /// The copies go on `stream` - the stream the NEXT window's expert kernels run on - so the driver orders
    /// them: no wait node, no host sync, and the swap overlaps the window that follows.  `res` is the hook's
    /// residency table (layer*n_expert -> slot, or kNotResident); it is updated in place and ExpertCache's own
    /// table follows through `replace`/`assign_slot`, so the pool and the hook keep agreeing on who is resident.
    ///
    /// §330 ASYNC (`Config::async_epoch`, and only when `drain_now` is false): the same law, one epoch late.
    /// PUBLICATION RULE - a swap decided from the census of epoch N is written into its slot by a
    /// cudaMemcpyAsync enqueued on the window stream at a boundary of epoch N+1 or later, and the residency
    /// table names that slot in the same call, before that boundary's next window enqueues a single kernel.  So
    /// (a) the tier's visible content changes only at window boundaries, never mid-window; (b) the table never
    /// names a slot whose bytes have not already been queued ahead of the reader on the same stream; (c) a slot
    /// is never overwritten while a window that could still read it is in flight, because the write is enqueued
    /// after that window's kernels and before the next window's.  The background worker touches no table, no
    /// cache and no VRAM: it only warms source pages and fills pinned host staging slots, so there is no
    /// decode-visible race to lose.  `drain_now` = true (the default, and what the bulk-prefill tier restore
    /// uses) runs the whole pass synchronously, as before.
    bool epoch_window_end(strata::core::ExpertCache& cache, strata::core::ArenaExpertSource& src,
                          std::vector<int32_t>& res, void* stream, std::string& err,
                          const std::vector<std::pair<int32_t, int32_t>>* fallback_ranking = nullptr,
                          bool drain_now = true);

private:
    void free_staging();
    void decay_counts();              ///< one epoch's cooling, applied to both histograms and their masses
    bool alloc_ring(std::string& err);      // §330 async: pinned staging ring + its completion events
    void free_ring();
    void worker_main(strata::core::ArenaExpertSource& src);   // §330 async: warm + stage, never publish
    // Publish the staged prefix of the pending plan on `stream` and name its slots in the tables.
    int64_t publish_staged(strata::core::ExpertCache& cache, std::vector<int32_t>& res,
                           void* stream, std::string& err);
    /// §330c integrity: re-read the device slots published at the PREVIOUS boundary and compare each against the
    /// arena source blob for the pair the residency table still names in it.  A slot that changed hands in the
    /// meantime is skipped, not failed.
    void verify_recheckpoint(strata::core::ExpertCache& cache, strata::core::ArenaExpertSource& src,
                             std::vector<int32_t>& res, std::string& err);

    Config cfg_;
    Stats st_{};
    int64_t n_layers_ = 0, n_expert_ = 0;
    int64_t windows_ = 0;
    bool force_epoch_ = false;      ///< break_epoch: decide at the next window end
    int64_t force_swaps_ = 0;       ///< and raise that epoch's swap budget to at least this
    std::vector<uint32_t> count_w_;   ///< per (layer, expert): window-side routing mass (the tier's own corpus)
    std::vector<uint32_t> count_b_;   ///< and bulk-prefill-side mass (combined into count_w_ when window_ranking is off)
    // Small pinned double-buffer for large tier refills (>= 64 blobs, e.g. prompt->decode restore after bulk
    // tier release) so H2D copies run at pinned PCIe bandwidth instead of pageable bounce-buffer speed.
    uint8_t* pin_buf_[2] = {nullptr, nullptr};
    size_t pin_bytes_ = 0;
    void* pin_ev_[2] = {nullptr, nullptr};

    // ---- §330 async staging -------------------------------------------------------------
    // A swap decided at a boundary is queued here; the worker fills pinned slot (i % ring) for plan entry i,
    // and the decode thread publishes entries in the same order.  Entry i's bytes are therefore in pinned slot
    // i % ring before entry i is enqueued onto the window stream.
    //
    // §330c RING LAW, and the defect this replaces.  The slot for entry i is free only once the DMA of entry
    // i - ring has been ENQUEUED by publication and completed.  Waiting on ring_ev_[r] alone does not enforce
    // that: the event is recorded by publish_staged, so while the plan backlog exceeds the ring (measured
    // backlog_max 1777 against ring 64 on the §330 async board) the event for entry i - ring has not been
    // recorded at all, cudaEventSynchronize on a never-recorded or stale event returns immediately, and the
    // worker memcpy's entry i over entry i - ring's staged bytes BEFORE they were ever copied to the device.
    // Publication then sends the wrong expert's bytes into a slot and names that slot resident - fast, high
    // "hit rate", wrong weights.  So the worker must be bounded by PUBLICATION, not by an event: it may stage
    // entry i only while i < plan_pos_ + ring.  That is the staging-rate bound per window, and the shape stays.
    struct Entry { int32_t layer, victim, incoming, slot; int64_t bytes; };
    std::vector<Entry> plan_;       ///< decided, in publication order
    std::vector<uint8_t> plan_bad_; ///< per plan entry: the worker could not stage it (set under mu_)
    std::vector<uint8_t> inflight_; ///< per (layer, expert): already queued for a slot, not yet in the table
    size_t plan_pos_ = 0;           ///< next entry the decode thread will publish (decode thread writes it under mu_)
    size_t staged_upto_ = 0;        ///< entries the worker has filled (worker writes, under mu_)
    int64_t ring_n_ = 0;            ///< pinned staging slots in use (<= 64)
    uint8_t* ring_buf_[64] = {};
    void* ring_ev_[64] = {};
    size_t ring_bytes_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread worker_;
    bool worker_stop_ = false;
    bool worker_up_ = false;

    // §330c integrity sampling: the slots published at the last boundary, re-read at the next one.  `ring` is the
    // staging slot that fed the copy; its event, on the window stream, is the ordering proof that the copy landed
    // before the read-back runs (a later event on the same stream is ordered after an earlier one, so a reused
    // staging slot only ever makes the wait stronger).
    struct Verify { int32_t layer, incoming, slot, ring; int64_t bytes; };
    std::vector<Verify> verify_pending_;
    int64_t verify_taken_ = 0;      ///< samples taken for the plan now draining (reset when a plan is installed)
};

}  // namespace hydragen

#endif
