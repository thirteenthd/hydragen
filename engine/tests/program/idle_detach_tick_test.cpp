// idle_detach_tick_test.cpp: unit tests for the §251 idle-silence auto-detach tick planner
// (header-only, no GPU).
#include "strata/program/idle_detach_tick.hpp"

#include <cstdio>
#include <vector>

using strata::program::IdleSlotSnap;
using strata::program::IdleTickPlan;
using strata::program::plan_idle_detach_tick;

static int fails = 0;
#define CHECK(c)                                                             \
    do {                                                                     \
        if (!(c)) {                                                          \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c);          \
            ++fails;                                                         \
        }                                                                    \
    } while (0)

static IdleSlotSnap idle_cached(int64_t idle_since_ms) {
    IdleSlotSnap s;
    s.active = false;
    s.cached = true;
    s.partial = false;
    s.has_idle_time = true;
    s.idle_since_ms = idle_since_ms;
    return s;
}

int main() {
    const int64_t now = 1'000'000;   // an arbitrary steady-clock-style "now" in ms

    // 1. The kill switches: disabled, no detach window, and no slots at all stay unarmed.
    {
        std::vector<IdleSlotSnap> slots{idle_cached(now)};
        IdleTickPlan p = plan_idle_detach_tick(slots, now, 15000, /*enabled=*/false);
        CHECK(!p.armed && p.wait_ms == 0 && p.eligible_count == 0);

        p = plan_idle_detach_tick(slots, now, 0);
        CHECK(!p.armed && p.wait_ms == 0 && p.eligible_count == 0);

        p = plan_idle_detach_tick(slots, now, -5);
        CHECK(!p.armed && p.wait_ms == 0 && p.eligible_count == 0);

        p = plan_idle_detach_tick({}, now, 15000);
        CHECK(!p.armed && p.wait_ms == 0 && p.eligible_count == 0);
    }

    // 2. Slots that must never arm the tick: active, uncached, partial, no idle timestamp.
    {
        std::vector<IdleSlotSnap> slots;
        IdleSlotSnap act = idle_cached(now);
        act.active = true;
        slots.push_back(act);
        IdleSlotSnap unc = idle_cached(now);
        unc.cached = false;
        slots.push_back(unc);
        IdleSlotSnap par = idle_cached(now);
        par.partial = true;
        slots.push_back(par);
        IdleSlotSnap no_t = idle_cached(now);
        no_t.has_idle_time = false;
        no_t.idle_since_ms = 0;
        slots.push_back(no_t);

        IdleTickPlan p = plan_idle_detach_tick(slots, now, 15000);
        CHECK(!p.armed && p.wait_ms == 0 && p.eligible_count == 0);

        // one eligible slot among the ineligible: armed, and it alone counts
        slots.push_back(idle_cached(now));
        p = plan_idle_detach_tick(slots, now, 15000);
        CHECK(p.armed && p.eligible_count == 1);
    }

    // 3. A single eligible slot with a future deadline: wait exactly (due - now) + pad.
    {
        std::vector<IdleSlotSnap> slots{idle_cached(now)};
        IdleTickPlan p = plan_idle_detach_tick(slots, now, 15000);
        CHECK(p.armed && p.wait_ms == 15000 + 5 && p.eligible_count == 1);
    }

    // 4. A burst finishing inside the coalescing window: one wake-up detaches ALL of them.
    //    idle_since 0 / +250 / +600 at slot_detach_ms 15000: dues +15000 / +15250 / +15600,
    //    coalesce = min(1000, 15000/4 = 3750) = 1000 -> target the +15600 deadline.
    {
        std::vector<IdleSlotSnap> slots{idle_cached(now), idle_cached(now + 250),
                                        idle_cached(now + 600)};
        IdleTickPlan p = plan_idle_detach_tick(slots, now, 15000);
        CHECK(p.armed && p.eligible_count == 3);
        CHECK(p.wait_ms == 15600 + 5);
    }

    // 5. Slots farther apart than the coalescing window: sweep the near one, NOT the far one.
    //    idle_since 0 / +8000: dues +15000 / +23000, window +15000..+16000 -> target +15000.
    {
        std::vector<IdleSlotSnap> slots{idle_cached(now), idle_cached(now + 8000)};
        IdleTickPlan p = plan_idle_detach_tick(slots, now, 15000);
        CHECK(p.armed && p.eligible_count == 2);
        CHECK(p.wait_ms == 15000 + 5);
    }

    // 6. A small slot_detach_ms scales the window: coalesce = slot_detach_ms / 4 (400 -> 100).
    {
        // dues +400 / +480: inside the 100 ms window -> coalesce to +480
        std::vector<IdleSlotSnap> near{idle_cached(now), idle_cached(now + 80)};
        IdleTickPlan p = plan_idle_detach_tick(near, now, 400);
        CHECK(p.armed && p.eligible_count == 2);
        CHECK(p.wait_ms == 480 + 5);

        // dues +400 / +520: +520 is past the 100 ms window -> target +400 only
        std::vector<IdleSlotSnap> far{idle_cached(now), idle_cached(now + 120)};
        p = plan_idle_detach_tick(far, now, 400);
        CHECK(p.armed && p.eligible_count == 2);
        CHECK(p.wait_ms == 400 + 5);

        // a negative max_coalesce_ms clamps to 0: only the earliest deadline itself is targeted
        p = plan_idle_detach_tick(near, now, 400, true, /*max_coalesce_ms=*/-1);
        CHECK(p.armed && p.wait_ms == 400 + 5);
    }

    // 7. Already-overdue slots: armed with a zero wait (sweep now), single and coalesced.
    {
        std::vector<IdleSlotSnap> slots{idle_cached(now - 20000)};
        IdleTickPlan p = plan_idle_detach_tick(slots, now, 15000);
        CHECK(p.armed && p.wait_ms == 0 && p.eligible_count == 1);

        slots.push_back(idle_cached(now - 16000));
        slots.push_back(idle_cached(now - 15001));
        p = plan_idle_detach_tick(slots, now, 15000);
        CHECK(p.armed && p.wait_ms == 0 && p.eligible_count == 3);
    }

    // 8. The pad: zero pad waits exactly to the deadline, a negative pad clamps to 0.
    {
        std::vector<IdleSlotSnap> slots{idle_cached(now)};
        IdleTickPlan p = plan_idle_detach_tick(slots, now, 15000, true, 1000, /*pad_ms=*/0);
        CHECK(p.armed && p.wait_ms == 15000);

        p = plan_idle_detach_tick(slots, now, 15000, true, 1000, /*pad_ms=*/-100);
        CHECK(p.armed && p.wait_ms == 15000);
    }

    if (fails) {
        std::printf("idle_detach_tick_test: %d FAILURES\n", fails);
        return 1;
    }
    std::printf("idle_detach_tick_test: all checks passed\n");
    return 0;
}
