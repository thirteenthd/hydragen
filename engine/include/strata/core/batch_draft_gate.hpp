#pragma once
// Track 2 (§247): the batch draft gate's pure policy (HydraGen fork, Phase 5 Track 2).
//
// --batch-mtp and STRATA_BATCH_DF2 give every active batch slot a draft row in every window,
// whatever the slot's acceptance rate is and however many slots are running.  Under mixed
// concurrency that wastes GPU time twice over: low-acceptance streams pay a drafter forward pass
// for proposals the target rejects, and a full window (nact >= win_cap) leaves no spare rows at
// all, so the fixed 2-rows-a-slot layout caps the window at win_cap / 2 streams.
//
// This header holds the policy that fixes both, as arithmetic on numbers the caller already has:
// no device calls, no environment reads, so the CPU test pins the whole thing.
//
//   * SlotDraftGate tracks one slot's draft acceptance as an EMA over its drafted rounds.  A slot
//     whose EMA falls under min_hit (after warmup_rounds drafted rounds) pauses: it keeps its row
//     in the window undrafted, and the gate probes it again after probe_interval undrafted windows,
//     doubling the interval on every rejected probe (up to probe_max) and resuming the moment a
//     probe lands a token.
//   * plan_batch_draft_rows packs the window: every active slot takes one row, and the spare rows
//     (win_cap - nact) go to the eligible slots with the highest EMA first, so scarce draft rows
//     follow the streams that actually use them.
//
// The env knobs (HG_BATCH_DRAFT_GATE / HG_BATCH_DRAFT_MIN_HIT via hg_getenv) live at the call
// site in generate.cpp, not here.

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::core {

/// The gate's configuration, as the caller read it.  enabled=false restores the fixed
/// always-draft behavior exactly as it was before this policy existed.
struct BatchDraftGateConfig {
    bool enabled = true;
    double min_hit = 0.25;        // a drafted round's accepted/offered EMA under this pauses the slot;
                                  // <= 0 disables pausing but keeps the spare-row allocation
    double resume_hit = 0.35;     // the EMA a resumed slot is credited with (hysteresis over min_hit)
    double ema_alpha = 0.25;      // the round's weight in the EMA
    int warmup_rounds = 4;        // drafted rounds before a slot may pause
    int probe_init = 8;           // undrafted windows before the first probe after a pause
    int probe_max = 64;           // the probe interval's exponential-backoff cap
};

/// One slot's drafting state.  The caller drives it once per window the slot is in:
/// observe_drafted() when the window carried draft rows for it, observe_undrafted() when it did
/// not.  want_draft() decides the NEXT window; is_probe() says whether a drafted round is a probe.
struct SlotDraftGate {
    enum class State { Active, Paused };

    State state = State::Active;
    double ema = 1.0;             // acceptance EMA over drafted rounds (fresh slots start trusted)
    int probe_interval = 8;       // undrafted windows to wait before the next probe
    int paused_steps = 0;         // undrafted windows since the pause (or since the last probe)

    int drafted_rounds = 0;       // rounds that carried draft rows for this slot
    int undrafted_rounds = 0;     // rounds that ran the slot without drafts
    int total_offered = 0;        // draft rows offered across the drafted rounds
    int total_accepted = 0;       // of those, the rows the target kept
    int pauses = 0, resumes = 0, probe_rejects = 0;

    bool want_draft(const BatchDraftGateConfig& cfg) const {
        return !cfg.enabled || state == State::Active ||
               (state == State::Paused && paused_steps >= probe_interval);
    }
    bool is_probe(const BatchDraftGateConfig& cfg) const {
        return cfg.enabled && state == State::Paused && paused_steps >= probe_interval;
    }

    /// A window that carried draft rows for the slot: `offered` of them, `accepted` kept.
    void observe_drafted(int offered, int accepted, const BatchDraftGateConfig& cfg) {
        if (offered <= 0) { observe_undrafted(); return; }
        ++drafted_rounds;
        total_offered += offered;
        total_accepted += accepted;
        const double rate = (double) accepted / (double) offered;
        if (state == State::Paused) {
            // this round was a probe
            if (accepted > 0) {
                state = State::Active;
                ema = std::max(rate, cfg.resume_hit);
                probe_interval = cfg.probe_init;
                paused_steps = 0;
                ++resumes;
            } else {
                probe_interval = std::min(cfg.probe_max, probe_interval * 2);
                paused_steps = 0;
                ++probe_rejects;
            }
            return;
        }
        ema = (drafted_rounds == 1) ? rate : (1.0 - cfg.ema_alpha) * ema + cfg.ema_alpha * rate;
        if (cfg.enabled && cfg.min_hit > 0.0 && drafted_rounds >= cfg.warmup_rounds && ema < cfg.min_hit) {
            state = State::Paused;
            paused_steps = 0;
            probe_interval = cfg.probe_init;
            ++pauses;
        }
    }

    /// A window that ran the slot with no draft rows: a paused slot counts toward its probe.
    void observe_undrafted() {
        if (state == State::Paused) ++paused_steps;
        ++undrafted_rounds;
    }

    /// A fresh conversation in the slot: trust it again from the top.
    void reset() {
        state = State::Active;
        ema = 1.0;
        probe_interval = 8;
        paused_steps = 0;
        drafted_rounds = undrafted_rounds = total_offered = total_accepted = 0;
        pauses = resumes = probe_rejects = 0;
    }
};

/// One active slot's claim on the window's spare rows.
struct DraftRowCandidate {
    int slot = 0;
    bool eligible = false;    // may take a spare draft row at all (gate, drafter ready, room)
    double ema = 1.0;         // its acceptance EMA (the priority)
    int max_extra = 0;        // the most spare rows it can use this window
};

/// Pack the window: `candidates` are the active slots (each already holds its one token row),
/// `win_cap` is the window's row budget, `max_per_slot` the most draft rows one slot may carry
/// (1 for MTP, kDrafts for DFlash2).  Returns the spare draft rows per candidate, in candidate
/// order.  nact >= win_cap: no spare rows at all - every active slot runs its one row in the same
/// window, zero rotation.  Otherwise the spare rows go to the eligible candidates in EMA-descending
/// order (slot index breaks ties): with max_per_slot == 1 the top slots take one row each; with
/// more, the rows deal round-robin over that order, so the highest-EMA slots get first dibs when
/// the rows are scarce and the load shares evenly when they are not.
inline std::vector<int> plan_batch_draft_rows(const std::vector<DraftRowCandidate>& candidates,
                                              int win_cap, int max_per_slot) {
    std::vector<int> extra(candidates.size(), 0);
    const int nact = (int) candidates.size();
    const int spare = std::max(0, win_cap - nact);
    if (spare <= 0 || max_per_slot <= 0) return extra;
    std::vector<int> order;
    order.reserve((size_t) nact);
    for (size_t i = 0; i < candidates.size(); ++i) {
        const DraftRowCandidate& c = candidates[i];
        const int cap = std::min(max_per_slot, c.max_extra);
        if (c.eligible && cap > 0) order.push_back((int) i);
    }
    std::sort(order.begin(), order.end(), [&](int x, int y) {
        if (candidates[(size_t) x].ema != candidates[(size_t) y].ema)
            return candidates[(size_t) x].ema > candidates[(size_t) y].ema;
        return candidates[(size_t) x].slot < candidates[(size_t) y].slot;
    });
    int given = 0;
    while (given < spare) {
        bool moved = false;
        for (int i : order) {
            if (given >= spare) break;
            const int cap = std::min(max_per_slot, candidates[(size_t) i].max_extra);
            if (extra[(size_t) i] < cap) { ++extra[(size_t) i]; ++given; moved = true; }
        }
        if (!moved) break;   // every eligible candidate is at its cap
    }
    return extra;
}

/// Cohort slot cap for --batch-mtp windows of `win_cap` rows: each non-paused slot wants 2
/// rows (token + draft), each paused slot wants 1 row.  Zero paused slots -> win_cap / 2
/// (preserving 4x2 drafting at N=8); all paused -> win_cap (8x1 packing).
inline int mtp_cohort_slot_cap(int win_cap, int n_paused, bool gate_enabled) {
    const int base = std::max(1, win_cap / 2);
    if (!gate_enabled || n_paused <= 0) return base;
    const int p = std::min(n_paused, win_cap);
    return std::min(win_cap, std::max(base, (win_cap + p) / 2));
}

}  // namespace strata::core
