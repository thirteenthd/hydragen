// include/strata/program/idle_detach_tick.hpp - §251 idle-silence auto-detach tick planner.
//
// The serve loop between requests sleeps on an unconditional condition-variable wait, so a
// batch slot that finished its request and stayed `cached` (STRATA_SLOT_DETACH_MS) only
// detaches when the NEXT line of stdin arrives: after a burst, the idle slots keep their
// session arenas out of the expert cache for as long as the client stays silent.  This
// planner turns that wait into a timer: the loop sleeps only until the next detach deadline,
// runs the sweep, and goes back to sleeping forever the moment nothing is idle-cached
// (zero wakeups, zero log lines in the true steady state).
//
// Coalescing: a burst's slots go idle within a second of each other, and one sweep with all
// of them expired reclaims once (cow_reclaim + ab_recover) instead of one GPU sync per slot.
// The plan therefore aims at the LAST deadline that starts within `coalesce_ms` of the
// earliest, so one timed wake-up detaches the whole burst.
//
// Pure and header-only: no GPU, no OS dependency, unit-testable on any build.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program {

struct IdleSlotSnap {
    bool active = false;
    bool cached = false;
    bool partial = false;
    bool has_idle_time = false;
    int64_t idle_since_ms = 0;
};

struct IdleTickPlan {
    bool armed = false;
    int64_t wait_ms = 0;
    size_t eligible_count = 0;
};

/// Computes the next wait duration for the `--serve` idle loop so idle-cached batch
/// slots auto-detach cleanly after `slot_detach_ms` of stdin silence without polling.
inline IdleTickPlan plan_idle_detach_tick(const std::vector<IdleSlotSnap>& slots,
                                           int64_t now_ms,
                                           int64_t slot_detach_ms,
                                           bool enabled = true,
                                           int64_t max_coalesce_ms = 1000,
                                           int64_t pad_ms = 5) {
    if (!enabled || slot_detach_ms <= 0) return {};
    size_t eligible = 0;
    int64_t earliest_due = 0;
    for (const IdleSlotSnap& s : slots) {
        if (s.active || !s.cached || s.partial || !s.has_idle_time) continue;
        const int64_t due = s.idle_since_ms + slot_detach_ms;
        if (eligible == 0 || due < earliest_due) earliest_due = due;
        ++eligible;
    }
    // nothing idle-cached: the serve loop sleeps on the unconditional wait, zero timer wakeups
    if (eligible == 0) return {};
    const int64_t coalesce_ms = std::min<int64_t>(std::max<int64_t>(0, max_coalesce_ms),
                                                  std::max<int64_t>(0, slot_detach_ms / 4));
    // aim at the LAST deadline that starts within the coalescing window of the earliest:
    // one timed wake-up then detaches every expired slot in one sweep (one reclaim)
    int64_t target_due = earliest_due;
    for (const IdleSlotSnap& s : slots) {
        if (s.active || !s.cached || s.partial || !s.has_idle_time) continue;
        const int64_t due = s.idle_since_ms + slot_detach_ms;
        if (due <= earliest_due + coalesce_ms && due > target_due) target_due = due;
    }
    if (target_due <= now_ms) return {true, 0, eligible};
    return {true, (target_due - now_ms) + std::max<int64_t>(0, pad_ms), eligible};
}

}  // namespace strata::program
