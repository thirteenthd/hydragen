// engine/include/strata/runtime/lane_runtime.hpp - the v0.0.3 lane-runtime interface contract (§292 W2).
//
// THE FROZEN CONTRACT the M1+ engine work must satisfy (v003-lane-runtime.md §6.5: W2's interface
// contract freezes before W1's M1 merges; M1's publish API lands here as a header). Prose companion:
// doc/designs/lane-runtime-interfaces.md.
//
// THE KEEP/REPLACE BOUNDARY (v003-lane-runtime.md §2, pinned to symbols): this header EXPRESSES CALLS
// to the kept services - strata::kernels, the Verifier graph machinery (record_window, exec_bm_,
// run_slot_rows, set_stream, set_pre_launch), the flagA/flagB/flag_ doorbell protocol (flag_order.hpp),
// the CPU pool (expert_pool_dispatch_multi), PCIe staging (pcie_layer, PcieModel, set_pcie_balance),
// ExpertCache + VMM (set_segment_bytes) - it NEVER reimplements them. No CUDA calls live in this
// runtime: it composes the kept services as a library and moves host state between them through
// queues and epoch-stamped publications (L2).
//
// Five components, queues between them, no shared mutable state (§3):
//
//   AdmissionService --ready-queue--> LaneRunner --window-completions--> (emit, KV commit)
//         ^                               |                                   ^
//         | reservations                  | per-layer doorbell service        | KV/slot lifecycle
//         |                               v                                   |
//   ResidencyService (generations, epoch reclaim) <--supply-needs-- StagingService (one copy-engine queue)
//         ^                                                          ^
//         +-------------- VMM segments / ExpertCache <--------------+ (prefill reads, park, miss-fill, prefetch = clients)
//
// Design laws L1-L6 (mp-epoch-architecture.md §2) are mapped to components in the prose doc; the
// binding Architect amendments (v003-lane-runtime.md §6) are marked "A1..A5" at each clause below.
#pragma once

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/verify.hpp"

#include <atomic>
#include <cstdint>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace strata {
namespace runtime {

// ---------------------------------------------------------------- the epoch vocabulary (M1) ----
// A generation = (table contents, slot->expert map, epoch stamp) (mp-epoch §4). Windows launch
// against ONE generation (L3); the epoch counter advances at window launch, and the epoch a window
// completed at is what L4 reclaim counts back from.

struct Epoch {
    uint64_t value = 0;   ///< monotonic window epoch (the counter `in_flight` tracking hangs on, mp-epoch §5)
};

struct Generation {
    uint64_t id = 0;      ///< monotonic generation id; == the epoch stamp of its publish
    Epoch epoch;          ///< the epoch this generation launched against
};

/// One changed residency-table entry: (table index, slot-or-(-1)) - exactly the (index, entry) pair
/// shape the existing pre-launch patch hook carries (generate.cpp res_sync -> strata::kernels::res_patch).
struct ResidencyPatch {
    int32_t index = -1;   ///< layer * n_expert + expert into the residency table
    int32_t entry = -1;   ///< the slot now holding that expert, or -1 (no longer resident)
};

/// L4 reclaim answer for one cache slot (mp-epoch L4 + Architect amendment A4).
struct SlotReclaim {
    bool restageable = false;   ///< epoch_now - last_plan >= in_flight_depth + 1, pins included as live plans
    uint64_t last_plan = 0;     ///< epoch of the last window that PLANNED this slot (MAX over CoW aliases, A4)
    int64_t live_plans = 0;     ///< live plans on it: in-flight windows, fork pins (slot_use > 1), park captures (A4)
};

/// Coverage stats: the capacity metric the §294 gate reads (route-dump res=1 fraction, §290 style),
/// served live instead of only by offline replay.
struct CoverageStats {
    double rows_res1 = 0.0;     ///< rows-weighted fraction of routed entries served from the GPU tier
    int64_t slots_live = 0;     ///< ExpertCache::slots() (post-shrink)
    int64_t slots_claimed = 0;  ///< ExpertCache::resident()
    uint64_t epoch = 0;         ///< the epoch these stats were sampled at
};

// ------------------------------------------------------------------ the queue vocabulary (L2) ----
// Bounded MPMC queues with a close() for shutdown. The queue is the ONLY channel between components:
// no component reaches into another's state (L2). Blocking pops are how a component waits; the
// LaneRunner uses try_pop only (it must never block on supply or admission - §3).

template <class T>
class Queue {
public:
    explicit Queue(size_t cap = 0) : cap_(cap) {}   ///< cap 0: unbounded
    bool push(T v) {                                ///< false once closed
        std::unique_lock<std::mutex> lk(m_);
        if (closed_) return false;
        if (cap_ && q_.size() >= cap_) return false;   ///< bounded: the producer sheds or retries (callers decide)
        q_.push_back(std::move(v));
        cv_.notify_one();
        return true;
    }
    bool pop(T& out) {                              ///< blocks; false when closed AND drained
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return closed_ || !q_.empty(); });
        if (q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }
    bool try_pop(T& out) {                          ///< never blocks (the lane's only queue wait - §3)
        std::unique_lock<std::mutex> lk(m_);
        if (q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }
    void close() { std::lock_guard<std::mutex> lk(m_); closed_ = true; cv_.notify_all(); }
    size_t size() const { std::lock_guard<std::mutex> lk(m_); return q_.size(); }
    bool closed() const { std::lock_guard<std::mutex> lk(m_); return closed_; }
private:
    mutable std::mutex m_;
    std::condition_variable cv_;
    std::deque<T> q_;
    size_t cap_ = 0;
    bool closed_ = false;
};

/// A ready window: the rows AdmissionService publishes for the LaneRunner to replay.
struct ReadyWindow {
    std::vector<int> rows;          ///< slot IDs, one per row (Verifier::run_slot_rows `rows`)
    std::vector<int32_t> tokens;    ///< tokens[s] = the next token of row s
    std::vector<int64_t> pos;       ///< pos[s] = the position tokens[s] sits at
    Generation gen;                 ///< the generation this window was admitted against (L3)
};

/// A window completion: what the LaneRunner publishes after run_slot_rows returns.
struct WindowCompletion {
    Generation gen;                 ///< the generation that launched (its plans retire at this epoch, L4)
    std::vector<int32_t> out;       ///< out[s] = the greedy pick after row s's token
    double lane_ms = 0.0;           ///< the window's lane wall (lane-cycle telemetry, mp-epoch §0.3)
    bool ok = false;
    std::string err;
};

/// What the LaneRunner publishes when a window LAUNCHES: the epoch stamp L4 counts from, and the
/// rows whose slots become planned (last_plan := this epoch).
struct WindowLaunch {
    uint64_t epoch = 0;
    Generation gen;
    std::vector<int> rows;
};

// --------------------------------------------------------------------- ResidencyService (M1) ----
// The ONLY owner of the expert cache (ExpertCache + VMM segments, reused as-is: set_segment_bytes,
// shrink/grow with fixed addresses). A generation publish = patch the changed (index, entry) pairs
// into the exact mapped table copies the captured graphs read, ordered before the graph launch on
// the same stream (A3a/A3b), then flip the generation register. It never overwrites a slot an
// in-flight or planned window reads (L1).

class ResidencyService {
public:
    ResidencyService();
    ~ResidencyService();
    ResidencyService(const ResidencyService&) = delete;
    ResidencyService& operator=(const ResidencyService&) = delete;

    bool open(strata::core::ExpertCache& cache, std::string& err);   ///< borrows; this service is its only writer

    /// THE M1 PUBLISH API (v003-lane-runtime.md §6.5: M1's publish API lands as a header in the
    /// skeleton). Patches `pairs` into every mapped table copy of every lane (the ver_b two-stage
    /// split patches BOTH stage copies, A3c), stream-ordered before the next launch, and flips the
    /// generation. `pairs` come from ExpertDispatch::res_dirty / res_dirty_idx; the existing
    /// full-table-upload fallback (res_patch_pairs overflow) stays inside M1's implementation.
    bool publish(const std::vector<ResidencyPatch>& pairs, std::string& err);

    /// Installs `publish` as each lane's pre-launch hook (Verifier::set_pre_launch) so a window
    /// launches against the newest generation (L3). One hook per lane; a lane's hook patches that
    /// lane's own table copies.
    void install_publish_hook(class LaneRunner& lane);

    /// L4: is `slot` restageable at `epoch_now`? Fork pins (slot_use > 1) and park captures count as
    /// live plans (A4); donor last_plan is the MAX over all CoW aliases (A4).
    SlotReclaim restageable(int32_t slot, uint64_t epoch_now) const;

    /// A4: a park capture (donor lookup + capture) registers as a live plan for its duration; the
    /// returned token must be released when the capture ends.
    struct ParkPin { int64_t token = 0; };
    ParkPin pin_for_park_capture(int32_t donor_slot);
    void release_park_pin(ParkPin p);

    /// A4: arena detach/trim is epoch-gated - freeing VA an in-flight kernel touches is an L1
    /// violation in VMM clothing. M1 implements the gate; the contract keeps it off the lane.
    bool arena_trim_epoch_gated(int64_t slot_lo, int64_t slot_hi, uint64_t epoch_now, std::string& err);

    /// The epoch a launch would take (monotonic; == the in_flight-tracking epoch counter).
    uint64_t epoch_next() const;

    CoverageStats coverage() const;

    /// Supply-needs: StagingService asks which slots a copy-in would restage and whether it is safe.
    /// false = refuse the job (the slot is still planned; L1), with `why` for telemetry.
    bool supply_allowed(int32_t slot, uint64_t epoch_now, std::string& why) const;

private:
    struct Impl;
    Impl* impl_;
};

// --------------------------------------------------------------------- StagingService (M4) ----
// One queue owning the copy engines (L5). Every H2D/D2D/D2H OUTSIDE the per-layer doorbell path is a
// client: miss-fill, prefill read (chunked), adapt prefetch, park/checkpoint. Priority classes are
// fixed by §3: miss-fill > prefill-read > prefetch > park. The fund floor (STRATA_COW_CACHE_FUND /
// STRATA_COW_FUND_MIN_PCT) bounds the backing the jobs may claim.
//
// THE DOORBELL EXCEPTION (A1): the per-layer PCIe-share copies a window's flagB waits on are served
// INLINE by the LaneRunner's pool callback (raise_flag_b_ordered on the Verifier's copy stream) -
// moving them behind this queue would put a thread hop on the doorbell path and is forbidden. The
// StagingService's relation to them is BUDGET ONLY: it owns the PcieModel/set_pcie_balance
// arbitration that decides each window's GPU/PCIe share before launch.

enum class StagingClass : int { MissFill = 0, PrefillRead = 1, Prefetch = 2, Park = 3 };   ///< §3 order

struct StagingJob {
    StagingClass cls = StagingClass::Prefetch;
    int64_t layer = -1;
    int32_t expert = -1;
    int32_t slot = -1;              ///< destination slot (H2D) or source (D2H park)
    int64_t bytes = 0;
    int64_t window_id = -1;         ///< the window/request this transfer serves (-1: unattached, e.g. park)
    bool chunk_last = false;        ///< prefill reads arrive as a chunk sequence; the last chunk completes the read
};

/// THE TRANSFER JOURNAL (blueprint §3, W3 finding): every executed transfer records
/// {bytes, timestamp, client class, window id} - the §295 overlap gate is unmeasurable without it
/// (route-dump stamps are stdio-flush-lagged to ~98 % duty; dmon rxpci has no copy-engine
/// attribution). Consumers drain the journal queue; it is the copy engine's own attribution.
struct TransferRecord {
    int64_t bytes = 0;
    uint64_t t_ns = 0;              ///< monotonic clock at completion
    StagingClass cls = StagingClass::Prefetch;
    int64_t window_id = -1;         ///< the window the transfer is attributed to
    int32_t slot = -1;
};

struct StagingBudget {
    strata::core::PcieModel* pcie_model = nullptr;   ///< reused as-is; Verifier::set_pcie_balance serves it
    int64_t fund_floor_bytes = 0;                    ///< STRATA_COW_CACHE_FUND / FUND_MIN_PCT floor
};

class StagingService {
public:
    StagingService();
    ~StagingService();
    StagingService(const StagingService&) = delete;
    StagingService& operator=(const StagingService&) = delete;

    bool open(const StagingBudget& budget, ResidencyService& residency, std::string& err);
    void run();                       ///< the staging thread's loop: highest class first, under the fund floor
    void stop();

    bool submit(const StagingJob& job);   ///< client entry (AdmissionService prefill reads, M3 prefetch, park)
    int64_t queued(StagingClass cls) const;
    double bytes_moved() const;           ///< overlap-ratio telemetry (mp-epoch §0.1)
    /// The transfer journal: pop completed TransferRecords (blocking pop / try_pop both exist on
    /// Queue). M4 fills it as each copy lands; the §295 overlap gate reads it beside the lane's
    /// per-window launch/completion stamps.
    bool pop_transfer(TransferRecord& rec);
    Queue<TransferRecord>& journal();
private:
    struct Impl;
    Impl* impl_;
};

// -------------------------------------------------------------------- AdmissionService (M2) ----
// The request path OFF the lane (the §293 win: prefill read 1217-1423 ms + admission block
// 358-944 ms per request move here). Prefill read = a chunked StagingService client; slot
// allocation, KV layout, lend/refill, arena reservation collateral (stage-C funder, reused as-is);
// publishes ReadyWindows. Reads run beside in-flight windows only on epoch generations (A2).

struct AdmissionConfig {
    int64_t chunk_bytes = 0;              ///< prefill read chunk size (each chunk = one StagingJob)
    int64_t collateral_floor_bytes = 0;   ///< arena reservation collateral (stage-C funder)
};

class AdmissionService {
public:
    AdmissionService();
    ~AdmissionService();
    AdmissionService(const AdmissionService&) = delete;
    AdmissionService& operator=(const AdmissionService&) = delete;

    bool open(const AdmissionConfig& cfg, ResidencyService& residency, StagingService& staging, std::string& err);
    void run();                           ///< the admission thread's loop
    void stop();

    /// Accepts a request (prompt tokens); allocation + chunked prefill read + lend/refill happen on
    /// the admission thread; the finished row lands on the ready queue.
    bool accept(const std::vector<int32_t>& prompt, std::string& err);

    /// The lane's ready queue: AdmissionService publishes, LaneRunner try_pops.
    Queue<ReadyWindow>& ready();
private:
    struct Impl;
    Impl* impl_;
};

// ------------------------------------------------------------------------ LaneRunner (M2+) ----
// Owns M Verifier instances (M=1 primary, mp-epoch §3) and replays windows CONTINUOUSLY from the
// ready queue. It NEVER blocks on admission, supply, or I/O: no ready rows -> the lane idles and the
// Scheduler sees that as demand (§3). No pipeline work runs inline in the between-window gap (L6).
//
// THE DOORBELL SERVICE (A1): the pool callback below runs ON THE LANE THREAD inside run_slot_rows -
// no thread hop - and must answer a doorbell within the layer's execution budget (gpu-section
// ~1.6 ms/layer, §291). GATE (calibrated, blueprint §6.1): adapter delta = p99 per-event
// (flag-set -> pool-response) with lane-runtime ON MINUS the same-binary knob-OFF control, under
// +0.1 ms, computed from the per-event stamps below, never cross-run. The 0.5 ms absolute is the
// campaign end-state target (M4/M5 era), re-derived from per-event baseline once the stamps exist -
// the §291 per-window proxy (p50 0.46 / p99 0.99 ms) understates the true tail and is not a
// baseline. If the per-event baseline shows servicing eating materially into the ~1.6 ms
// gpu-section budget, that is a FINDING pricing a future pool-dispatch optimization; it does not
// gate §292. The P6 plan-first publish order (plan/flagA -> GPU resident experts -> PCIe share
// staged/flagB -> streamed experts -> CPU rows/flag_ -> combine) is the CAPTURED GRAPH'S CONTRACT;
// the adapter serves it by calling expert_pool_dispatch_multi, which owns that order internally.

/// PER-EVENT DOORBELL STAMPS (W3 finding msg_a8c9b52ecd8f + Architect calibration): the real p99
/// is only measurable per event - per-window means (the §291 bal-tele proxy) hide the tail. The
/// adapter records, per layer event, the adapter-entry and adapter-return steady-clock stamps; the
/// per-event service interval is return - entry, and the gate delta is that p99 ON minus the
/// same-binary knob-OFF control's (the control arm must emit the same per-event stamps from the
/// existing pool callback - an M2 bench obligation, see the prose contract). The GPU-side flag-set
/// moment stays where it already lives: the kept balancer's per-step GPU-clock words
/// (set_pcie_balance / h_bal_, verify.hpp:749) when active. Cost: two clock reads + one ring
/// write per layer event - no lock, no allocation, no thread hop (A1 preserved).
struct DoorbellStamp {
    int64_t window_id = -1;   ///< the lane's monotonic window counter
    int64_t layer = -1;       ///< the layer event (ExpertDispatch::layers at entry)
    uint64_t entry_ns = 0;    ///< steady clock at adapter call
    uint64_t return_ns = 0;   ///< steady clock at adapter return
};

/// Single-producer (lane thread) / single-consumer (telemetry drain) fixed ring: the stamp path
/// never blocks and never allocates. Overwritten slots (reader too slow) count in dropped().
class DoorbellStampRing {
public:
    explicit DoorbellStampRing(size_t cap_pow2 = 8192);
    void write(const DoorbellStamp& s);            ///< producer; never blocks
    size_t drain(std::vector<DoorbellStamp>& out); ///< consumer, oldest first; returns how many
    uint64_t dropped() const;
    size_t capacity() const;
private:
    std::vector<DoorbellStamp> slots_;
    std::atomic<uint64_t> next_{0};                ///< producer index
    uint64_t read_ = 0;                            ///< consumer index (single consumer)
    size_t mask_ = 0;
    std::atomic<uint64_t> dropped_{0};
};

/// The pool-callback context: `user` for the PoolMultiFn below. Kept tiny so the doorbell path is
/// one indirection plus the kept dispatch call.
struct PoolAdapter {
    strata::core::ExpertDispatch* d = nullptr;
    int64_t window_id = -1;
    DoorbellStampRing* stamps = nullptr;   ///< null = stamps off (zero cost on the doorbell path)
};

class LaneRunner {
public:
    LaneRunner();
    ~LaneRunner();
    LaneRunner(const LaneRunner&) = delete;
    LaneRunner& operator=(const LaneRunner&) = delete;

    struct Lane {
        strata::core::Verifier* ver = nullptr;      ///< reused as-is: record_window, exec_bm_, replay (owned by the composition)
        strata::core::ExpertDispatch* pool = nullptr;   ///< the kept CPU-pool dispatch state (owned by the composition)
        strata::core::SessionState* ss = nullptr;   ///< the lane's slot sessions (init_slots)
        int n_stages = 1;                           ///< ver_b layer split: BOTH stage copies patch pre-launch (A3c)
        std::unique_ptr<DoorbellStampRing> stamps;  ///< per-lane per-event doorbell stamps (M2 gate source)
        int64_t window_seq = 0;                     ///< monotonic window id for the stamps/journal join
        PoolAdapter adapter;                        ///< the run_slot_rows `user`: refreshed per window
    };

    bool open(int m_lanes, std::string& err);
    void set_lane_verifier(int lane, strata::core::Verifier& ver, strata::core::ExpertDispatch& pool);
    void set_pcie_balance(strata::core::PcieModel* model);   ///< per-window GPU/PCIe share (StagingService budget)

    /// The lane thread's loop: try_pop the ready queue; empty -> idle (no fake work); else
    /// run_slot_rows with the doorbell adapter below; publish WindowLaunch at launch and
    /// WindowCompletion at return.
    void run(int lane);
    void stop();

    /// THE POOL CALLBACK (doorbell adapter) - the exact PoolMultiFn the kept graph machinery calls.
    /// `user` is a PoolAdapter. Body: stamp entry (if a ring is set), set d->layers = layer, call
    /// strata::core::expert_pool_dispatch_multi(*d, ...), stamp return - nothing else on this path
    /// (A1: direct call, no queue hop, no allocation). Public so the contract is testable without
    /// a live lane.
    static void pool_doorbell(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k,
                              float* out, int64_t layer);

    /// The per-lane stamp ring: telemetry drains it (single consumer); the lane thread writes it.
    DoorbellStampRing& doorbell_stamps(int lane);

    Queue<ReadyWindow>* ready_queue = nullptr;          ///< set by the composition (AdmissionService::ready())
    Queue<WindowCompletion>* completion_queue = nullptr;
    Queue<WindowLaunch>* launch_queue = nullptr;        ///< the epoch stamps L4 counts from
private:
    struct Impl;
    Impl* impl_;
};

// --------------------------------------------------------------------------- Scheduler (M5) ----
// Control plane only (mp-epoch §3): budgets and the lane-count governor M. M=1 + continuous supply
// is the primary configuration; M moves only on measured wire utilization and lane cycle time,
// under the row-cap and host-chain-cost trade. The governor is a placeholder until M5.

struct SchedulerBudgets {
    int64_t patch_budget_pairs = 0;      ///< bound the generation flip by patch count as well as swap count (mp-epoch §7)
    int64_t vmm_churn_cap_bytes = 0;     ///< VMM segment churn is a new PCIe consumer; §285-style cap
    int m_min = 1, m_max = 1;            ///< M governor bounds (M5 opens m_max)
};

class Scheduler {
public:
    Scheduler();
    ~Scheduler();
    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    bool open(const SchedulerBudgets& budgets, std::string& err);
    void run();                          ///< the control thread's loop: read telemetry, move M within [m_min, m_max]
    void stop();

    int m_desired() const;               ///< the governor's current answer (placeholder: always m_min until M5)
private:
    struct Impl;
    Impl* impl_;
};

}   // namespace runtime
}   // namespace strata
