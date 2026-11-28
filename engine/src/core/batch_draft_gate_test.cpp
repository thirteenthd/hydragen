// src/core/batch_draft_gate_test.cpp - Track 2 (§247): the batch draft gate's policy arms.
//
// Pure logic: warmup protection, the low-hit pause, the probe's exponential backoff, the
// immediate resume, the spare-row priority under scarcity, the zero-spare full-window pack and
// the enabled=false passthrough.  No device, no environment.
#include <strata/core/batch_draft_gate.hpp>

#include <cstdio>

using strata::core::BatchDraftGateConfig;
using strata::core::DraftRowCandidate;
using strata::core::mtp_cohort_slot_cap;
using strata::core::plan_batch_draft_rows;
using strata::core::SlotDraftGate;

static int failures = 0;
#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            ++failures;                                                    \
        }                                                                  \
    } while (0)

static void gate_arms() {
    BatchDraftGateConfig cfg;   // defaults: enabled, min_hit 0.25, warmup 4, probe 8..64

    // A fresh slot is trusted: it drafts, and the warmup protects it even at zero acceptance.
    SlotDraftGate g;
    CHECK(g.want_draft(cfg));
    CHECK(!g.is_probe(cfg));
    for (int i = 0; i < 3; ++i) g.observe_drafted(1, 0, cfg);   // rounds 1..3: all rejected
    CHECK(g.state == SlotDraftGate::State::Active);             // warmup: no pause before round 4
    CHECK(g.pauses == 0);

    // Round 4: the EMA (0.0) is under min_hit and the warmup is over -> pause.
    g.observe_drafted(1, 0, cfg);
    CHECK(g.state == SlotDraftGate::State::Paused);
    CHECK(g.pauses == 1);
    CHECK(!g.want_draft(cfg));          // the probe is not due yet
    CHECK(g.probe_interval == cfg.probe_init);

    // The probe waits probe_interval undrafted windows.
    for (int i = 0; i < cfg.probe_init - 1; ++i) {
        g.observe_undrafted();
        CHECK(!g.want_draft(cfg));
    }
    g.observe_undrafted();              // paused_steps == probe_interval
    CHECK(g.want_draft(cfg));
    CHECK(g.is_probe(cfg));

    // A rejected probe doubles the interval: 8 -> 16 -> 32 -> 64, capped at probe_max.
    g.observe_drafted(1, 0, cfg);       // the probe lands nothing
    CHECK(g.state == SlotDraftGate::State::Paused);
    CHECK(g.probe_interval == 16);
    CHECK(g.probe_rejects == 1);
    for (int i = 0; i < 16; ++i) g.observe_undrafted();
    CHECK(g.want_draft(cfg));
    g.observe_drafted(1, 0, cfg);
    CHECK(g.probe_interval == 32);
    for (int i = 0; i < 32; ++i) g.observe_undrafted();
    g.observe_drafted(1, 0, cfg);
    CHECK(g.probe_interval == 64);
    for (int i = 0; i < 64; ++i) g.observe_undrafted();
    g.observe_drafted(1, 0, cfg);
    CHECK(g.probe_interval == 64);      // the cap holds
    CHECK(g.probe_rejects == 4);

    // An accepted probe resumes at once, credited to at least resume_hit.
    for (int i = 0; i < 64; ++i) g.observe_undrafted();
    CHECK(g.want_draft(cfg));
    g.observe_drafted(1, 1, cfg);       // the probe lands one token
    CHECK(g.state == SlotDraftGate::State::Active);
    CHECK(g.resumes == 1);
    CHECK(g.ema >= cfg.resume_hit);
    CHECK(g.probe_interval == cfg.probe_init);
    CHECK(g.want_draft(cfg));

    // The EMA tracks a mediocre stream without pausing it (rate 0.5 > min_hit).
    SlotDraftGate h;
    for (int i = 0; i < 10; ++i) h.observe_drafted(2, 1, cfg);
    CHECK(h.state == SlotDraftGate::State::Active);
    CHECK(h.ema > 0.49 && h.ema < 0.51);
    CHECK(h.total_offered == 20 && h.total_accepted == 10);

    // min_hit <= 0: never pause, but the counters and the gate's shape stay intact.
    BatchDraftGateConfig nohit = cfg;
    nohit.min_hit = 0.0;
    SlotDraftGate z;
    for (int i = 0; i < 20; ++i) z.observe_drafted(1, 0, nohit);
    CHECK(z.state == SlotDraftGate::State::Active);
    CHECK(z.pauses == 0);
    CHECK(z.want_draft(nohit));

    // enabled=false: the passthrough - always draft, never pause, whatever the acceptance.
    BatchDraftGateConfig off = cfg;
    off.enabled = false;
    SlotDraftGate p;
    for (int i = 0; i < 40; ++i) p.observe_drafted(1, 0, off);
    CHECK(p.state == SlotDraftGate::State::Active);
    CHECK(p.pauses == 0);
    CHECK(p.want_draft(off));
    CHECK(!p.is_probe(off));

    // reset(): a fresh conversation trusts the slot again.
    g.reset();
    CHECK(g.state == SlotDraftGate::State::Active && g.ema == 1.0 && g.probe_interval == 8);
    CHECK(g.drafted_rounds == 0 && g.undrafted_rounds == 0 && g.pauses == 0 && g.resumes == 0);
}

static void planner_arms() {
    // Scarce spare rows go to the highest EMA first; slot index breaks ties.
    std::vector<DraftRowCandidate> c = {
        {0, true, 0.30, 1},
        {1, true, 0.80, 1},
        {2, true, 0.55, 1},
    };
    std::vector<int> e = plan_batch_draft_rows(c, 5, 1);   // nact 3, spare 2
    CHECK(e[1] == 1 && e[2] == 1 && e[0] == 0);            // 0.80 then 0.55

    // An ineligible slot (paused gate, no drafter, no room) takes nothing: the two rows go to
    // the two eligible candidates (0.55 first, then 0.30).
    c[1].eligible = false;
    e = plan_batch_draft_rows(c, 5, 1);
    CHECK(e[1] == 0 && e[2] == 1 && e[0] == 1);

    // Zero spare: nact == win_cap packs every slot into one window, no drafts, zero rotation.
    std::vector<DraftRowCandidate> full(8);
    for (int i = 0; i < 8; ++i) full[(size_t) i] = {i, true, 0.9, 1};
    std::vector<int> f = plan_batch_draft_rows(full, 8, 1);
    for (int i = 0; i < 8; ++i) CHECK(f[(size_t) i] == 0);

    // nact > win_cap: still no spare rows (the window simply holds them all, one row each).
    std::vector<DraftRowCandidate> over(10);
    for (int i = 0; i < 10; ++i) over[(size_t) i] = {i, true, 0.9, 1};
    std::vector<int> o = plan_batch_draft_rows(over, 8, 1);
    for (size_t i = 0; i < over.size(); ++i) CHECK(o[i] == 0);

    // DF2 (max_per_slot > 1): spare rows deal round-robin over the EMA order - first dibs to the
    // top slot, then the next, until the rows run out or every candidate hits its cap.
    std::vector<DraftRowCandidate> d = {
        {0, true, 0.20, 3},
        {1, true, 0.90, 3},
        {2, true, 0.50, 3},
    };
    std::vector<int> r = plan_batch_draft_rows(d, 6, 3);   // nact 3, spare 3
    CHECK(r[1] == 1 && r[2] == 1 && r[0] == 1);
    r = plan_batch_draft_rows(d, 7, 3);                    // spare 4: 0.90 takes a second
    CHECK(r[1] == 2 && r[2] == 1 && r[0] == 1);
    r = plan_batch_draft_rows(d, 12, 3);                   // spare 9: everyone fills to cap 3
    CHECK(r[0] == 3 && r[1] == 3 && r[2] == 3);
    r = plan_batch_draft_rows(d, 15, 3);                   // spare 12: caps hold, none wasted
    CHECK(r[0] == 3 && r[1] == 3 && r[2] == 3);

    // max_extra caps one slot below max_per_slot: the rows pass to the next candidate.
    std::vector<DraftRowCandidate> m = {
        {0, true, 0.90, 1},
        {1, true, 0.10, 3},
    };
    r = plan_batch_draft_rows(m, 5, 3);                    // spare 3: 0.90 takes 1, 0.10 takes 2
    CHECK(r[0] == 1 && r[1] == 2);
}

static void cohort_cap_arms() {
    // mtp_cohort_slot_cap: the cohort grows past win_cap / 2 only as slots actually pause -
    // each paused slot frees its draft row, so its freed row funds the cap's extra slot.
    const int p_exp[7] = {0, 1, 2, 4, 6, 8, 10};
    const int cap_exp[7] = {4, 4, 5, 6, 7, 8, 8};
    for (int i = 0; i < 7; ++i)
        CHECK(mtp_cohort_slot_cap(8, p_exp[i], true) == cap_exp[i]);
    // Gate off: the fixed 2-rows-a-slot layout, whatever the pause count.
    for (int i = 0; i < 7; ++i)
        CHECK(mtp_cohort_slot_cap(8, p_exp[i], false) == 4);
}

int main() {
    gate_arms();
    planner_arms();
    cohort_cap_arms();
    if (failures != 0) {
        std::printf("%d checks FAILED\n", failures);
        return 1;
    }
    std::printf("batch draft gate: all logic arms pass (0 checks failed)\n");
    return 0;
}
