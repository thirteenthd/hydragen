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
#include <utility>
#include <vector>

namespace strata { namespace core { class ExpertSource; class ExpertCache; } }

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
        /// §331 integrity instrument (kept from §330c, where it caught the async staging race): read back K
        /// published DEVICE slots per epoch and compare each against the arena source blob for the pair the
        /// residency table names in that slot.  This is the check the §330 boards lacked - it asks whether the
        /// bytes in VRAM are the bytes the table claims, not whether a copy ran.  0 = off (the default, and the
        /// engine path stays byte-identical); the read-back is a blocking D2H, so it belongs on an integrity arm,
        /// never on a timing arm.
        int64_t verify_per_epoch = 0;
        /// §331e TIMING CATCH: the read-back is a SYNCHRONOUS D2H inside the timed board, so a per-epoch budget
        /// is a per-epoch stall.  §331d measured the cost of not striding: cadence 1 x budget 2 = 7,868 read-backs
        /// on one board, against 289 on the cadence-32 arm.  Sample only every `verify_stride`-th decision, so the
        /// instrument's cost scales with the DECISION rate and not with it times 2.  1 = the §331c behaviour.
        int64_t verify_stride = 1;
        // ---- §331 hit-rate levers.  Every one defaults to 0, which leaves the shipped decision exactly as
        // §328/§330 left it; the 331m board measured that default path at 59.52% hit / 261,851 MiB churn and
        // every §331 throughput clause failing, so these are the levers the gap-closure arm turns on. ----
        /// §331c GLOBAL TIER: the 331h-b pair measured why the per-layer partition cannot reach the gate.  The
        /// shipped rule starves layers 42-47 (24.38% hit, floor 15.0) and the cover arm that borrowed slots
        /// across layers killed them outright (33-41 at 0.14%), while the frozen reference (v0a-v3,
        /// `expert_cache_per_layer=false`) reaches 82.4-94.3% at C1 on 2,344 slots with 15,151 swaps because
        /// its slot pool is GLOBAL: demand, not a fixed per-layer range, decides how many slots a layer holds.
        /// The boot fill keeps per-layer admission (that is where ExpertCache::admit runs, and its range is the
        /// boot path's size safety); the epoch pass never calls admit(), so every placement decision below picks
        /// a slot by SIZE CLASS: a pair may only enter a slot whose arena
        /// room is at least its own layer's blob (the pack's blobs run 1,305,600 to 2,329,600 bytes, which is
        /// exactly why §316 turned per-layer admission on - a global cursor handed a layer-28 pair a slot sized
        /// for layer 0 and the copy spilled into the next slot).  The size check is what makes the global form
        /// safe; the per-layer range was the workaround.  §331h's cover_live lever is retired by this mode:
        /// there are no ranges left to cover.
        /// Default ON since the §335-P2B-2 gates: with the shipped epoch rule (cadence 32) the last four layers
        /// starve to ~20 pct hit and the census loses 6.5 points, so the global pool is the shipped posture.
        /// HYDRAGEN_V2_RES_GLOBAL=0 restores the pre-flip rule byte-identically.
        int64_t global_slots = 1;
        /// §331c profile-as-prior: the `--expert-profile` ranking stays in the candidate score after boot, so a
        /// tier restore seats the hot global distribution instead of re-learning it from a thin census.  The
        /// prior is a per-layer Zipf weight on the profile's rank WITHIN the layer (48 sightings for the
        /// layer's hottest pair, 48/(k+1) after that, in the same 1024-per-sighting fixed point as `score_`),
        /// it is NEVER decayed and never cleared at a restore, and it enters only the CANDIDATE side: a resident
        /// pair with prior mass and no traffic is still evictable, because the prior claims capacity, it does
        /// not protect idleness.  0 = the shipped rule (profile used only as the leftover fallback).
        int64_t profile_prior = 0;
        /// §331 refill: the transition refill's per-layer cap is `budget / n_layers`, which is SMALLER than the
        /// slots a covered layer actually has (measured: 3,314 live / 48 = 69 per layer against 79-slot ranges),
        /// so a full refill leaves 416 mapped slots empty - the arithmetic behind `2898 resident of 3314`.  With
        /// this on, a transition refill is bounded by the global budget and the tier's real slots, not by a
        /// per-layer share.
        int64_t refill_full = 0;
        /// §331 ewma: rank by a per-WINDOW exponentially decayed score (fixed point, 1024 = one routed entry)
        /// instead of the per-epoch histogram that `decay_shift` halves.  970 = the frozen comparator's
        /// `--adapt-decay 0.97`; 0 keeps the raw epoch histogram (the shipped rule).  The epoch histogram is a
        /// 32-window sample of ~320 routed entries per layer spread over 512 experts, and an integer halving
        /// zeroes every count of 1, so the shipped ranking is noise at the temperature that matters.
        int64_t ewma_permille = 0;
        /// §331 lru: order victims by oldest sighting (count as tiebreak) instead of lowest count.  The header's
        /// own trace says a perfect per-layer LRU is worth 84.6% on 1,824 slots and 93.0% on 3,936, which is
        /// the ranking this policy is 25 points under.
        int64_t lru_victim = 0;
        /// §331d THE EXACT LAW, copied rather than approximated from the frozen comparator
        /// (`engine/src/program/generate.cpp:14362-14392`, the arm that runs `--adapt-every 1
        /// --adapt-decay 0.97 --adapt-min-gain 1.5`).  §331c's ewma kept the shipped cadence - one decision
        /// every `epoch_windows` (32) windows - and the frozen log prices that: a 0.97 decay applied every 32
        /// windows has an effective half-life of ~726 windows, a flat static average across a whole turn, while
        /// the comparator decays EVERY window (half-life ~22.7 windows) and admits only what the traffic
        /// decides.  Under this law the ranking statistic is a float `usage_` (+1.0f per routed entry,
        /// `*= adapt_decay` after EVERY window), the decision runs every window (cadence 1 is enforced HERE, not
        /// merely requested), a candidate must reach `adapt_floor` so a single sighting never moves a blob, a
        /// swap needs `cand >= victim + adapt_gain`, the same-layer pairs are sorted GLOBALLY by gain, and the
        /// round is capped at `max_swaps_per_epoch`.  That tracks the ~23-token local working set and filters
        /// single-hit noise: the reference carries +15-25 points of hit at 5.5x lower churn on the same model
        /// and workload.  Arming it replaces the §331c global planner's eviction ranking only - the size-classed
        /// global POOL stays, because that is what makes a same-layer swap safe at these blob sizes (§316).
        /// §331e MEASURED COROLLARY: the law must not own seating.  §331d armed it INSTEAD of `plan_global` and so
        /// removed the tier's only free-slot seating; the restore refill re-seats only what the residency table
        /// already names, so residents decayed 1,791 -> 756 across 20 restores, census hit fell 63.55 -> 19.03, and
        /// every layer with zero residents froze (no victim, therefore no legal Swap).  Under §331e the seating
        /// half of `plan_global` runs first and the law gets the budget it leaves.
        /// Default ON since the §335-P2B-2 gates: the law's usage-decayed candidate set is what holds the tail
        /// layers, and it runs at cadence 1 (see the `residency policy 331:` boot line).
        /// HYDRAGEN_V2_RES_ADAPT_LAW=0 restores the pre-flip epoch rule byte-identically.
        int64_t adapt_law = 1;
        float adapt_decay = 0.97f;   ///< usage *= this after every window (the comparator's --adapt-decay)
        float adapt_floor = 2.0f;    ///< a non-resident pair must reach this usage to be a candidate at all
        float adapt_gain = 1.5f;     ///< and must beat its victim by at least this (--adapt-min-gain)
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
        // §331c: a planned Swap whose victim does not actually own the named slot is dropped before any copy.
        // Publishing one would move a slot out from under a third expert and leave the residency table naming
        // more experts than there are slots (the first §331c board measured 9,959 entries on 3,340 live slots).
        int64_t plan_rejects = 0;
        // §331d: the law's own accounting, so a per-window cadence is judged on numbers and not on the banner.
        int64_t windows_seen = 0;    ///< window ends the pass ran over (swaps/window, decide ms/window)
        int64_t law_pairs = 0;       ///< pairs the exact law proposed, before the round cap
        int64_t law_capped = 0;      ///< and the pairs the cap dropped (gain-ranked, so the coldest)
        int64_t law_empty_slots = 0; ///< max live slots found with no resident at a decision (the law never seats into one)
        // §331e: seating and eviction are different acts with different costs, and one churn number cannot tell
        // whether a policy moved bytes to fill holes or to chase traffic.  Split them at the publish site, where a
        // Swap's `victim < 0` IS the distinction, so the ledger can price each half.
        int64_t seat_swaps = 0;      ///< Swaps into a free slot (victim < 0)
        int64_t evict_swaps = 0;     ///< and Swaps that took a resident's slot
        int64_t seat_bytes = 0;      ///< churn attributable to seating
        int64_t evict_bytes = 0;     ///< and to eviction
        int64_t verify_epochs = 0;   ///< decisions the checksum sampler actually ran on (stride x budget)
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
        // §331 integrity: device-slot read-backs compared against the arena source blob they should equal.
        int64_t verify_checked = 0;    // read-backs compared
        int64_t verify_bad = 0;        // and the mismatches: a slot the table names resident holds other bytes
        int64_t verify_skipped = 0;    // slots that changed hands before the re-checkpoint, so not comparable
        // §336-C2 (3): the async publish census.  `commits` are batches whose copy event had retired at the
        // next begin_window, so they published with ZERO host wait; `deferred` are batches that had not
        // retired and stayed unpublished for another window (their pairs read as misses meanwhile, which is
        // the cost this clause prices).  `pending_swaps` is the pairs currently in flight.
        int64_t async_commits = 0;
        int64_t async_deferred = 0;
        int64_t async_pending_swaps = 0;
        // §416: the lookahead census counters are NOT here.  Stats is a member of ResidencyService, which
        // CompositionHook embeds by value, so growing Stats would grow sizeof(CompositionHook) and move
        // hydragen_v2_serve's .text (G1 forbids that).  The three counters live in the process-static
        // LookaheadCounters below instead - same zero-on-the-shipped-path guarantee, no size change.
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

    // ---- §416 M5-B Phase-1 (a): the lookahead hint hook -------------------------------------------
    // A 100 %-accurate oracle probe of the CEILING a next-window predictor could buy: the caller hands
    // the upcoming window's routed ids to the service before the epoch decision runs, and plan_adapt_law
    // (a) refuses to offer a predicted resident as a victim and (b) adds a bounded boost
    // (adapt_gain + adapt_floor) to a predicted non-resident's score so it can win a slot it would not
    // win on trailing usage alone.  The boost is bounded and the plan stays inside max_swaps_per_epoch
    // and the law's size-class legality (the slot is still the victim's own), so plan_rejects cannot
    // move.  DEFAULT-NULL: la_ == nullptr leaves the shipped decision exactly as it is, with zero extra
    // allocation and one never-taken branch per expert.  The caller owns the storage; it must outlive
    // the decision.  ids must be sorted ascending and unique per layer.
    struct LookaheadHint {
        int32_t lo = -1, hi = -1;      ///< inclusive layer range the hint covers (-1 = inert)
        const int32_t* off = nullptr;  ///< n_layers_+1 offsets into ids
        const int32_t* ids = nullptr;  ///< per-layer predicted expert ids, sorted, unique
    };
    // §416: the lookahead census.  All three stay zero while the hint hook is default-null, which is the
    // shipped path.  `hints_received` counts hints handed to set_lookahead_hint; `victims_protected` counts
    // residents the adapt law skipped as victims because the hint predicted them for the upcoming window;
    // `bonus_promoted` counts planned Swaps whose incoming expert cleared the floor/margin ONLY because of
    // the hint's bounded boost.  PROCESS-STATIC (see the la_ note below): the probe runs one arm per
    // process, and keeping them out of Stats keeps sizeof(ResidencyService) - and so serve's .text - fixed.
    struct LookaheadCounters { int64_t hints_received = 0, victims_protected = 0, bonus_promoted = 0; };
    static LookaheadCounters la_st_;
    static LookaheadCounters lookahead_counters() { return la_st_; }
    static void reset_lookahead_counters() { la_st_ = LookaheadCounters{}; }
    void set_lookahead_hint(const LookaheadHint* h) { la_ = h; if (h) ++la_st_.hints_received; }
    const LookaheadHint* lookahead_hint() const { return la_; }

    /// §416: the routed ids note() just saw, mirrored to a probe observer.  Default-null: one
    /// never-taken branch inside note(); the shipped path never sets it.
    typedef void (*RouteObserver)(void* ctx, int32_t layer, const int32_t* ids, int64_t n);
    void set_route_observer(RouteObserver fn, void* ctx) { ro_fn_ = fn; ro_ctx_ = ctx; }

    /// §416: per-layer hit-rate accounting for the probe's census.  OFF by default: the vectors stay
    /// empty, note_layer_hits early-exits, and the shipped path allocates nothing.  The probe enables
    /// this after open() and reads the arrays at the arm verdict.
    void enable_layer_hits();
    void note_layer_hits(int32_t layer, int64_t hits, int64_t misses);
    const std::vector<int64_t>& layer_hits() const { return layer_hit_; }
    const std::vector<int64_t>& layer_misses() const { return layer_miss_; }

    /// §416 unit seam: the adapt-law decision core over a caller-owned residency table, with no
    /// ExpertCache (the cache is read only for the empty-slot stat, which the seam skips).  This is
    /// EXACTLY the code epoch_window_end runs when adapt_law > 0 - plan_adapt_law calls this same
    /// core - so the unit can prove protection, bounded promotion and victim/slot consistency
    /// (the invariant that keeps plan_rejects at zero) without a tier or a GPU.
    struct PlanRow { int32_t layer, victim, incoming, slot; };
    bool plan_adapt_law_probe(std::vector<int32_t>& res, int64_t budget, std::vector<PlanRow>& out);

    /// One layer-window's routed ids (`n` rows x topk).  Cheap: a u32 histogram the swap decision reads.
    void note(int layer, const int32_t* ids, int64_t n, Origin o = Origin::Bulk) {
        if (!cfg_.enabled || layer < 0) return;
        if (ro_fn_) ro_fn_(ro_ctx_, layer, ids, n);   // §416: default-null probe observer; one branch
        const bool win = (o == Origin::Window) && cfg_.window_ranking;
        uint32_t* c = &(win ? count_w_ : count_b_)[(size_t) layer * (size_t) n_expert_];
        for (int64_t i = 0; i < n; ++i) ++c[(size_t) ids[i]];
        if (win) st_.mass_window += n; else st_.mass_bulk += n;
        // §331: the same sightings, kept as a per-window decayed score and a recency stamp.  Window traffic
        // only, because that is the traffic the tier is asked about (a bulk pass runs with the tier released).
        if (win && adaptive_) {
            const size_t base = (size_t) layer * (size_t) n_expert_;
            for (int64_t i = 0; i < n; ++i) {
                score_[base + (size_t) ids[i]] += 1024u;      // fixed point: 1024 == one routed entry
                last_[base + (size_t) ids[i]] = window_stamp_;
            }
        }
        // §331d: the exact law's statistic.  Float usage, +1.0f per routed entry, exactly as the comparator's
        // `drive.d.usage` (generate.cpp:14375-14379 reads the same shape).  Window traffic only, for the §328 A2
        // reason: a bulk pass runs with the tier released, so its mass is a corpus the tier is never asked about.
        if (win && cfg_.adapt_law > 0) {
            const size_t ubase = (size_t) layer * (size_t) n_expert_;
            for (int64_t i = 0; i < n; ++i) usage_[ubase + (size_t) ids[i]] += 1.0f;
        }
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
    bool epoch_window_end(strata::core::ExpertCache& cache, strata::core::ExpertSource& src,
                          std::vector<int32_t>& res, void* stream, std::string& err,
                          const std::vector<std::pair<int32_t, int32_t>>* fallback_ranking = nullptr);

    /// §336-C2 (3): the SAME decision, with the copies on their own stream instead of the window's.
    /// `ev_start` was recorded on the compute stream after the window's last layer, so
    /// `cudaStreamWaitEvent(copy_stream, ev_start)` orders every H2D after the last kernel that could READ the
    /// victim slot.  The victims leave `res` immediately (the next window cannot name a slot being rewritten)
    /// and the incoming pairs are stashed: `commit_async` publishes them once the copies retire.  The
    /// transition refill (break_epoch) and any batch still in flight fall back to the shipped synchronous
    /// publish inside this call, so a caller can arm the async path unconditionally.
    bool epoch_window_end_async(strata::core::ExpertCache& cache, strata::core::ExpertSource& src,
                                std::vector<int32_t>& res, void* compute_stream, void* copy_stream,
                                void* ev_start, void* ev_done, std::string& err,
                                const std::vector<std::pair<int32_t, int32_t>>* fallback_ranking = nullptr);
    /// Poll the copy event: retired, publish the stashed pairs in `res` and ExpertCache's table and return
    /// true; not retired, leave everything as it is (the pairs stay misses) and return false.  No host wait.
    bool commit_async(strata::core::ExpertCache& cache, std::vector<int32_t>& res);
    /// Block on the copy event once and publish.  Call before anything that moves tier slots or reads slot
    /// bytes back: bulk_open, ensure_vram_headroom, try_grow_expert_tier, a transition refill, close.
    bool drain_async(strata::core::ExpertCache& cache, std::vector<int32_t>& res, std::string& err);
    bool async_pending() const { return !pending_.empty(); }

    /// §336-C2 (3): the tier moved - slots at or above `slot` no longer exist.  Drop from a batch whose publish
    /// is still pending - that publish would hand the kernel a slot that is not there.  It is NOT a residency-
    /// table scrub: the shipped tier-move sites own the hook's mirror, and scrubbing it from here moved the
    /// all-off expert census in parity clause (a).  The copies are safe: tier moves wait for the device first.
    void invalidate_at_or_above(int64_t slot);

private:
    void free_staging();
    /// §331c: the one decision pass when the tier is a GLOBAL pool.  Same output as the per-layer pass - a plan
    /// of (layer, victim, incoming, slot) - but the slots come from one size-class index instead of 48 ranges,
    /// and a pair only ever enters a slot whose arena room fits its blob.
    struct Swap { int32_t layer, victim, incoming, slot; };
    /// `seat_only` runs steps 1-3b (slot census, candidate ranking, free-slot seating, profile fallback) and
    /// returns before the eviction pass.  §331e needs exactly that half: the adapt law is a swap law, and on v2
    /// nothing else seats, so seating comes from here and the ranking comes from the law.
    bool plan_global(strata::core::ExpertCache& cache, std::vector<int32_t>& res,
                     const std::vector<uint32_t>& cnt,
                     const std::vector<std::pair<int32_t, int32_t>>* fallback_ranking,
                     int64_t budget, std::vector<Swap>& plan, bool seat_only = false);
    /// §331d: the exact comparator law as a decision pass.  Same output as the other two planners - a plan of
    /// (layer, victim, incoming, slot) - but the pairing is generate.cpp:14366-14392 verbatim: per layer,
    /// candidates are the non-resident pairs with usage >= adapt_floor sorted hottest first, victims are the
    /// layer's residents sorted coldest first, the i-th candidate is paired with the i-th victim while
    /// `cand >= victim + adapt_gain`, and every layer's pairs are then sorted GLOBALLY by gain and cut to the
    /// round cap.  The slot is the victim's own, which is size-safe because the victim is a resident of the same
    /// layer (the §316 spill law), so this pass needs no size-class index.
    bool plan_adapt_law(strata::core::ExpertCache& cache, std::vector<int32_t>& res,
                        int64_t budget, std::vector<Swap>& plan);
    /// §416: the cache-free half of plan_adapt_law - the ranking, protection/boost and pairing over `res`
    /// and usage_.  plan_adapt_law takes the empty-slot stat and then calls this; plan_adapt_law_probe
    /// calls the same core, so the unit seam and the epoch cannot drift apart.
    bool plan_adapt_law_core(std::vector<int32_t>& res, int64_t budget, std::vector<Swap>& plan);
    /// §331c: seed `prior_` once from the profile ranking (rank WITHIN each layer), never again.
    void seed_prior(const std::vector<std::pair<int32_t, int32_t>>& ranking);
    /// §331 integrity: re-read the device slots published at the PREVIOUS boundary and compare each against the
    /// arena source blob for the pair the residency table still names in it.  A slot that changed hands in the
    /// meantime is skipped, not failed.
    void verify_recheckpoint(strata::core::ExpertCache& cache, strata::core::ExpertSource& src,
                             std::string& err);
    Config cfg_;
    Stats st_{};
    int64_t n_layers_ = 0, n_expert_ = 0;
    // §331 adaptive ranking state: only allocated when ewma_permille or lru_victim is armed, so the shipped
    // path allocates nothing and note() does nothing it did not do before.
    bool adaptive_ = false;
    uint32_t window_stamp_ = 0;             ///< one per window, the recency clock `last_` stamps
    std::vector<uint32_t> score_;           ///< [layer*n_expert] decayed score, 1024 == one routed entry
    std::vector<uint32_t> last_;            ///< [layer*n_expert] window_stamp_ of the last sighting
    // §331c: the profile's standing claim on capacity, in the same fixed point as score_.  Seeded once from the
    // ranking, never decayed, never cleared at a restore, and read only on the candidate side of a decision.
    std::vector<uint32_t> prior_;
    // §331d: the exact law's ranking statistic - one float per (layer, expert), +1.0f per routed entry, decayed
    // by adapt_decay after EVERY window.  Allocated only when the law is armed, so the shipped path allocates
    // nothing.  This is the comparator's `drive.d.usage`, and it is the whole difference: at cadence 32 the
    // §331c fixed-point score averages a turn, at cadence 1 this one tracks a token window.
    std::vector<float> usage_;
    // §416 M5-B Phase-1: the lookahead hook state.  All inert by default - la_ null means plan_adapt_law
    // runs the shipped ranking untouched; ro_fn_ null means note() does what it always did; the hit-rate
    // vectors stay empty until a probe calls enable_layer_hits().  Nothing here allocates on the shipped path.
    // PROCESS-STATIC for the same reason as the L3 state and the counters: CompositionHook embeds this service
    // by value, so an instance member here would grow sizeof(CompositionHook) and move serve's .text.  The
    // probe runs one arm per process, so process-global scope is the right lifetime; serve never arms these.
    static const LookaheadHint* la_;   ///< non-owning; the caller keeps the arrays alive
    static RouteObserver ro_fn_;
    static void* ro_ctx_;
    static std::vector<int64_t> layer_hit_, layer_miss_;   ///< [layer] routed-entry hit/miss census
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

    // §331 integrity sampling: the slots published at the last boundary, re-read at the next one.  `verify_stream_`
    // is the stream those copies were enqueued on: ExpertCache::verify_slot reads back on the LEGACY stream, which
    // is NOT ordered against a non-blocking stream's copies (expert_cache.hpp:239-244 says so explicitly), so the
    // re-checkpoint syncs this stream first.  The pinned double-buffer's events are re-recorded by later epochs,
    // so they are not an unambiguous proof for a particular copy; the stream sync is.
    struct Verify { int32_t layer, incoming, slot; int64_t bytes; };
    std::vector<Verify> verify_pending_;
    bool verify_sample_ = false;    ///< §331e: does THIS decision take checksum samples (verify_stride gate)
    int64_t verify_taken_ = 0;      ///< samples taken for the decision now publishing (reset at each boundary)
    void* verify_stream_ = nullptr; ///< the stream the sampled copies were enqueued on

    /// §336-C2 (3): a swap whose H2D is in flight on the copy stream.  The victim is already gone from `res`
    /// (it was evicted at issue time, so no window can read the slot being rewritten); the incoming pair is
    /// published by `publish_pending` when the copies retire.  `victim >= 0` records the ExpertCache::replace
    /// that has to happen at publish, not at issue.
    struct Pending { int32_t layer, victim, incoming, slot; int64_t bytes; };
    std::vector<Pending> pending_;
    /// Set for the duration of one epoch_window_end_async call: the copies go to `async_copy_` behind
    /// `async_ev_start_` and the publish is deferred.  Null = the shipped synchronous publish.  `void*` rather
    /// than cudaStream_t/cudaEvent_t for the same reason the rest of this header takes streams as void*: it is
    /// included by TUs that do not pull in the CUDA headers.
    void* async_copy_ = nullptr;
    void* async_ev_start_ = nullptr, *async_ev_done_ = nullptr;
    void* async_compute_ = nullptr;   ///< the window's stream, for the verify sampler's ordering note
    /// Publish the stashed pairs (ExpertCache's table + the hook's residency table + the verify sample).
    void publish_pending(strata::core::ExpertCache& cache, std::vector<int32_t>& res);
};

}  // namespace hydragen

#endif
