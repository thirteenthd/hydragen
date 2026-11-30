// engine/src/program/lane_runtime.cpp - the v0.0.3 lane-runtime skeleton (§292 W2): compile-clean
// shells for the five components of the interface contract (lane_runtime.hpp; prose:
// doc/designs/lane-runtime-interfaces.md).
//
// NO CUDA CALLS: this file composes the kept services as a library. The only kept-service call it
// makes is the doorbell adapter's expert_pool_dispatch_multi (a host function; the CPU pool owns
// the P6 plan-publish order internally). The shells refuse with a named err until the milestone
// that fills them lands (M1: ResidencyService; M2: AdmissionService + LaneRunner; M4:
// StagingService; M5: Scheduler). Nothing here is wired into the `strata` target yet - the
// --lane-runtime opt-in (v003-lane-runtime.md §5) arrives with M2; the default path stays
// byte-identical.
#include "strata/runtime/lane_runtime.hpp"

#include <chrono>
#include <thread>

namespace strata {
namespace runtime {

// --------------------------------------------------------------------- ResidencyService (M1) ----

struct ResidencyService::Impl {
    strata::core::ExpertCache* cache = nullptr;
    std::atomic<uint64_t> epoch{0};
    std::atomic<uint64_t> generation{0};
};

ResidencyService::ResidencyService() : impl_(new Impl()) {}
ResidencyService::~ResidencyService() { delete impl_; }

bool ResidencyService::open(strata::core::ExpertCache& cache, std::string& err) {
    impl_->cache = &cache;
    (void) err;
    return true;   // borrowing the opened cache; the epoch counters start at 0
}

bool ResidencyService::publish(const std::vector<ResidencyPatch>& pairs, std::string& err) {
    (void) pairs;
    err = "lane-runtime: ResidencyService::publish is the M1 epoch-publish API - implemented by W1's M1 work";
    return false;
}

void ResidencyService::install_publish_hook(LaneRunner& lane) {
    (void) lane;   // M1: Verifier::set_pre_launch per lane; the hook calls publish()
}

SlotReclaim ResidencyService::restageable(int32_t slot, uint64_t epoch_now) const {
    (void) slot; (void) epoch_now;
    return SlotReclaim{};   // M1: the L4 rule + pin accounting (A4)
}

ResidencyService::ParkPin ResidencyService::pin_for_park_capture(int32_t donor_slot) {
    (void) donor_slot;
    return ParkPin{};   // M1: A4 - a park capture registers as a live plan for its duration
}

void ResidencyService::release_park_pin(ParkPin p) { (void) p; }

bool ResidencyService::arena_trim_epoch_gated(int64_t slot_lo, int64_t slot_hi, uint64_t epoch_now, std::string& err) {
    (void) slot_lo; (void) slot_hi; (void) epoch_now;
    err = "lane-runtime: epoch-gated arena trim is M1 (A4: freeing VA an in-flight kernel touches is an L1 violation)";
    return false;
}

uint64_t ResidencyService::epoch_next() const { return impl_->epoch.load(std::memory_order_relaxed) + 1; }

CoverageStats ResidencyService::coverage() const { return CoverageStats{}; }   // M3: live res=1 counters

bool ResidencyService::supply_allowed(int32_t slot, uint64_t epoch_now, std::string& why) const {
    (void) slot; (void) epoch_now;
    why = "lane-runtime: supply gating is M1/M3";
    return false;
}

// --------------------------------------------------------------------- StagingService (M4) ----

struct StagingService::Impl {
    StagingBudget budget;
    ResidencyService* residency = nullptr;
    Queue<StagingJob> q_miss{256}, q_prefill{256}, q_prefetch{256}, q_park{256};   // §3 priority classes
    Queue<TransferRecord> journal{4096};   // per-transfer {bytes, t_ns, class, window id} (W3 finding)
    std::atomic<bool> stop{false};
    std::atomic<double> bytes{0.0};
};

StagingService::StagingService() : impl_(new Impl()) {}
StagingService::~StagingService() { delete impl_; }

bool StagingService::open(const StagingBudget& budget, ResidencyService& residency, std::string& err) {
    impl_->budget = budget;
    impl_->residency = &residency;
    (void) err;
    return true;   // the queue and the budget register; the copy-engine worker arrives with M4
}

void StagingService::run() {
    // M4: highest class first (miss-fill > prefill-read > prefetch > park), each job checked
    // against ResidencyService::supply_allowed (L1/L4) and the fund floor before its copy runs.
    // Each executed copy appends a TransferRecord to the journal (bytes, t_ns, class, window id).
    while (!impl_->stop.load(std::memory_order_relaxed)) {
        StagingJob job;
        if (impl_->q_miss.try_pop(job) || impl_->q_prefill.try_pop(job) ||
            impl_->q_prefetch.try_pop(job) || impl_->q_park.try_pop(job)) {
            continue;   // M4 executes the copy through the kept PCIe staging primitives
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));   // placeholder backoff (M4: condvar wake)
    }
}

void StagingService::stop() { impl_->stop.store(true); }

bool StagingService::submit(const StagingJob& job) {
    switch (job.cls) {
        case StagingClass::MissFill:    return impl_->q_miss.push(job);
        case StagingClass::PrefillRead: return impl_->q_prefill.push(job);
        case StagingClass::Prefetch:    return impl_->q_prefetch.push(job);
        case StagingClass::Park:        return impl_->q_park.push(job);
    }
    return false;
}

int64_t StagingService::queued(StagingClass cls) const {
    switch (cls) {
        case StagingClass::MissFill:    return (int64_t) impl_->q_miss.size();
        case StagingClass::PrefillRead: return (int64_t) impl_->q_prefill.size();
        case StagingClass::Prefetch:    return (int64_t) impl_->q_prefetch.size();
        case StagingClass::Park:        return (int64_t) impl_->q_park.size();
    }
    return 0;
}

double StagingService::bytes_moved() const { return impl_->bytes.load(std::memory_order_relaxed); }

bool StagingService::pop_transfer(TransferRecord& rec) { return impl_->journal.pop(rec); }

Queue<TransferRecord>& StagingService::journal() { return impl_->journal; }

// -------------------------------------------------------------------- AdmissionService (M2) ----

struct AdmissionService::Impl {
    AdmissionConfig cfg;
    ResidencyService* residency = nullptr;
    StagingService* staging = nullptr;
    Queue<ReadyWindow> ready{64};
    std::atomic<bool> stop{false};
};

AdmissionService::AdmissionService() : impl_(new Impl()) {}
AdmissionService::~AdmissionService() { delete impl_; }

bool AdmissionService::open(const AdmissionConfig& cfg, ResidencyService& residency, StagingService& staging,
                            std::string& err) {
    impl_->cfg = cfg;
    impl_->residency = &residency;
    impl_->staging = &staging;
    (void) err;
    return true;
}

void AdmissionService::run() {
    // M2: per request - slot allocation + KV layout + arena reservation collateral (stage-C
    // funder), the prefill read as a chunk sequence of StagingClass::PrefillRead jobs, lend/refill,
    // then publish the ReadyWindow against the current generation (A2: reads beside in-flight
    // windows are safe only on epoch generations).
    while (!impl_->stop.load(std::memory_order_relaxed))
        std::this_thread::sleep_for(std::chrono::milliseconds(10));   // placeholder (M2: request queue)
}

void AdmissionService::stop() { impl_->stop.store(true); }

bool AdmissionService::accept(const std::vector<int32_t>& prompt, std::string& err) {
    (void) prompt;
    err = "lane-runtime: AdmissionService::accept is the M2 off-lane request path";
    return false;
}

Queue<ReadyWindow>& AdmissionService::ready() { return impl_->ready; }

// ------------------------------------------------------------------------ LaneRunner (M2+) ----

struct LaneRunner::Impl {
    std::vector<Lane> lanes;            ///< the composition constructs Verifiers/ExpertDispatch and hands pointers in
    Queue<ReadyWindow>* ready = nullptr;
    Queue<WindowCompletion>* completion = nullptr;
    Queue<WindowLaunch>* launch = nullptr;
    std::atomic<bool> stop{false};
};

LaneRunner::LaneRunner() : impl_(new Impl()) {}
LaneRunner::~LaneRunner() { delete impl_; }

bool LaneRunner::open(int m_lanes, std::string& err) {
    impl_->lanes.resize((size_t) m_lanes);
    (void) err;
    return true;   // M=1 primary (mp-epoch §3); the composition constructs the Verifiers and hands them in
}

void LaneRunner::set_lane_verifier(int lane, strata::core::Verifier& ver, strata::core::ExpertDispatch& pool) {
    if (lane < 0) return;
    if (impl_->lanes.size() <= (size_t) lane) impl_->lanes.resize((size_t) lane + 1);
    impl_->lanes[(size_t) lane].ver = &ver;     ///< borrowed: the composition keeps them alive for the lane's life
    impl_->lanes[(size_t) lane].pool = &pool;
}

void LaneRunner::set_pcie_balance(strata::core::PcieModel* model) {
    (void) model;   // M2: forwards to every lane Verifier's set_pcie_balance (the kept balancer)
}

// ---- per-event doorbell stamps (M2 gate source) -------------------------------------------

DoorbellStampRing::DoorbellStampRing(size_t cap_pow2) {
    size_t cap = 8;
    while (cap < cap_pow2) cap <<= 1;   // round up to a power of two
    slots_.resize(cap);
    mask_ = cap - 1;
}

void DoorbellStampRing::write(const DoorbellStamp& s) {
    const uint64_t i = next_.fetch_add(1, std::memory_order_relaxed);
    if (i - read_ >= slots_.size()) ++dropped_;   // reader too slow: the oldest unread is being overwritten
    slots_[i & mask_] = s;                        // single producer; the consumer only reads below `next_`
}

size_t DoorbellStampRing::drain(std::vector<DoorbellStamp>& out) {
    const uint64_t upto = next_.load(std::memory_order_acquire);
    size_t n = 0;
    while (read_ < upto) { out.push_back(slots_[read_ & mask_]); ++read_; ++n; }
    return n;
}

uint64_t DoorbellStampRing::dropped() const { return dropped_.load(std::memory_order_relaxed); }
size_t DoorbellStampRing::capacity() const { return slots_.size(); }

DoorbellStampRing& LaneRunner::doorbell_stamps(int lane) {
    if (lane < 0) lane = 0;
    if (impl_->lanes.size() <= (size_t) lane) impl_->lanes.resize((size_t) lane + 1);
    Lane& L = impl_->lanes[(size_t) lane];
    if (!L.stamps) L.stamps = std::make_unique<DoorbellStampRing>();
    return *L.stamps;
}

void LaneRunner::run(int lane) {
    (void) lane;   // M2: the body below runs against impl_->lanes[lane]
    // M2: the continuous-replay loop. try_pop ONLY (never blocks on supply/admission - §3); an
    // empty queue idles the lane and the Scheduler sees demand (L6: no pipeline work inline).
    while (!impl_->stop.load(std::memory_order_relaxed)) {
        ReadyWindow w;
        if (!impl_->ready || !impl_->ready->try_pop(w)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));   // placeholder idle (M2: condvar wake)
            continue;
        }
        // M2 body: publish WindowLaunch (epoch stamp, planned rows) -> Verifier::run_slot_rows(
        // w.rows, S, w.tokens, w.pos, &LaneRunner::pool_doorbell, &lane.adapter, out, err) with
        // lane.adapter = PoolAdapter{lane.pool, lane.window_seq++, lane.stamps.get()} -> publish
        // WindowCompletion. The graph machinery serves flagA/flagB/flag_ around the callback.
        break;
    }
}

void LaneRunner::stop() { impl_->stop.store(true); }

void LaneRunner::pool_doorbell(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k,
                               float* out, int64_t layer) {
    // THE DOORBELL ADAPTER (A1): runs on the lane thread inside run_slot_rows - no thread hop, no
    // queue, no allocation. It answers within the layer's execution budget (gpu-section ~1.6
    // ms/layer, §291). GATE (calibrated): adapter delta = per-event p99 ON minus same-binary
    // knob-OFF control < +0.1 ms, from the stamps below - never cross-run. expert_pool_dispatch_multi
    // owns the P6 order (plan/flagA first, then the PCIe share/flagB, then the CPU rows/flag_).
    PoolAdapter* a = (PoolAdapter*) user;
    const bool stamp = a->stamps != nullptr;
    const uint64_t t0 = stamp ? std::chrono::steady_clock::now().time_since_epoch().count() : 0;
    a->d->layers = layer;
    strata::core::expert_pool_dispatch_multi(*a->d, x_f, ids, n_tok, k, out);
    if (stamp) {
        DoorbellStamp s;
        s.window_id = a->window_id;
        s.layer = layer;
        s.entry_ns = t0;
        s.return_ns = std::chrono::steady_clock::now().time_since_epoch().count();
        a->stamps->write(s);
    }
}

// --------------------------------------------------------------------------- Scheduler (M5) ----

struct Scheduler::Impl {
    SchedulerBudgets budgets;
    std::atomic<bool> stop{false};
};

Scheduler::Scheduler() : impl_(new Impl()) {}
Scheduler::~Scheduler() { delete impl_; }

bool Scheduler::open(const SchedulerBudgets& budgets, std::string& err) {
    impl_->budgets = budgets;
    (void) err;
    return true;
}

void Scheduler::run() {
    // M5: read lane-cycle / wire-utilization telemetry, move M within [m_min, m_max] under the
    // row-cap and host-chain-cost trade (mp-epoch §3); enforce the patch and VMM-churn budgets.
    while (!impl_->stop.load(std::memory_order_relaxed))
        std::this_thread::sleep_for(std::chrono::milliseconds(100));   // placeholder (M5: governor)
}

void Scheduler::stop() { impl_->stop.store(true); }

int Scheduler::m_desired() const { return impl_->budgets.m_min; }   // governor placeholder until M5

}   // namespace runtime
}   // namespace strata
