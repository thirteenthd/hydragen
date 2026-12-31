// engine/src/hydragen/drafter_adapter.cpp - DrafterRegistry & built-in drafter registration (M11-A1).
#include "hydragen/drafter_adapter.hpp"
#include "hydragen/dflash2_adapter.hpp"
#include "hydragen/hybrid_drafter_adapter.hpp"
#include "hydragen/mtp_adapter.hpp"
#include "hydragen/ngram_suffix_adapter.hpp"

#include <cctype>
#include <mutex>

namespace hydragen {

namespace {
std::string to_lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& ch : out) ch = (char) std::tolower((unsigned char) ch);
    return out;
}
}  // namespace

DrafterRegistry& DrafterRegistry::instance() {
    static DrafterRegistry reg;
    return reg;
}

void DrafterRegistry::register_drafter(const std::string& name, Factory fn) {
    const std::string key = to_lower_ascii(name);
    for (auto& e : entries_) {
        if (e.name == key) { e.fn = std::move(fn); return; }
    }
    entries_.push_back(Entry{key, std::move(fn)});
}

bool DrafterRegistry::has(const std::string& name) const {
    const std::string key = to_lower_ascii(name);
    for (const auto& e : entries_) if (e.name == key) return true;
    return false;
}

std::unique_ptr<IDrafterAdapter> DrafterRegistry::create(const std::string& name) const {
    const std::string key = to_lower_ascii(name);
    for (const auto& e : entries_) {
        if (e.name == key) return e.fn();
    }
    return nullptr;
}

std::vector<std::string> DrafterRegistry::names() const {
    std::vector<std::string> out;
    out.reserve(entries_.size());
    for (const auto& e : entries_) out.push_back(e.name);
    return out;
}

void register_builtin_drafters() {
    static std::once_flag once;
    std::call_once(once, []() {
        register_dflash2_drafter();
        register_ngram_suffix_drafter();
        register_hybrid_drafter();
        register_mtp_drafter();
    });
}

// ------------------------------------------------------------------ SpecPilotCrossoverController (M19-1)

void SpecPilotCrossoverController::configure(bool enabled, int max_c, bool high_vram_85pct,
                                               int initial_min_t) {
    enabled_ = enabled;
    max_c_ = std::clamp(max_c, 2, 6);
    high_vram_ = high_vram_85pct;
    cur_min_t_ = std::max(2, initial_min_t);
    w1_solo_ms_ = 0.0;
    flips_ = 0;
    for (int c = 0; c <= kMaxTrackedC; ++c) {
        sp_rate_ewma_[c] = 0.0;
        pp_rate_ewma_[c] = 0.0;
        sp_acc_ewma_[c] = 0.0;
        sp_samples_[c] = 0;
        pp_samples_[c] = 0;
        flips_at_c_[c] = 0;
        use_pp_for_c_[c] = (c >= cur_min_t_);
        dwell_windows_[c] = 0;
        pp_probe_windows_[c] = 0;
    }
}

bool SpecPilotCrossoverController::should_use_pingpong(int active_c) const {
    if (!enabled_) return active_c >= cur_min_t_;
    if (active_c <= 1) return false;
    if (active_c > max_c_) return true;
    return use_pp_for_c_[active_c];
}

void SpecPilotCrossoverController::note_solo_w1(double w1_ms) {
    if (w1_ms > 0.5) {
        w1_solo_ms_ = (w1_solo_ms_ > 0.5) ? (0.85 * w1_solo_ms_ + 0.15 * w1_ms) : w1_ms;
    }
}

void SpecPilotCrossoverController::note_specpilot_multi(int active_c, double accepted_per_stream,
                                                          double w_multi_ms) {
    if (active_c < 2 || active_c > kMaxTrackedC || w_multi_ms <= 0.5) return;
    const double acc = std::max(0.0, accepted_per_stream);
    const double inst_rate = (double) active_c * (1.0 + acc) / std::max(0.5, w_multi_ms);
    if (sp_samples_[active_c] == 0) {
        sp_rate_ewma_[active_c] = inst_rate;
        sp_acc_ewma_[active_c] = acc;
    } else {
        sp_rate_ewma_[active_c] = 0.85 * sp_rate_ewma_[active_c] + 0.15 * inst_rate;
        sp_acc_ewma_[active_c] = 0.85 * sp_acc_ewma_[active_c] + 0.15 * acc;
    }
    ++sp_samples_[active_c];
}

void SpecPilotCrossoverController::note_pingpong_window(int active_c, double pp_window_ms) {
    if (active_c < 2 || active_c > kMaxTrackedC || pp_window_ms <= 0.5) return;
    const double inst_rate = (double) active_c / std::max(0.5, pp_window_ms);
    if (pp_samples_[active_c] == 0) {
        pp_rate_ewma_[active_c] = inst_rate;
    } else {
        pp_rate_ewma_[active_c] = 0.85 * pp_rate_ewma_[active_c] + 0.15 * inst_rate;
    }
    ++pp_samples_[active_c];
}

bool SpecPilotCrossoverController::evaluate(int active_c, double w_multi_est_ms) {
    (void) w_multi_est_ms;
    if (!enabled_ || active_c < 2 || active_c > max_c_) return false;
    ++dwell_windows_[active_c];
    const int need_dwell = std::min(64, 16 << std::min(2, flips_at_c_[active_c]));
    if (dwell_windows_[active_c] < need_dwell) return false;
    const double margin = (flips_at_c_[active_c] >= 2) ? 1.20 : 1.08;
    if (!use_pp_for_c_[active_c]) {
        if (sp_samples_[active_c] <= 0) return false;
        const double rate_sp = sp_rate_ewma_[active_c];
        double rate_pp = 0.0;
        if (pp_samples_[active_c] > 0) {
            rate_pp = pp_rate_ewma_[active_c];
        } else {
            const double acc_guard = high_vram_ ? 0.85 : 0.35;
            if (w1_solo_ms_ <= 0.5 || sp_acc_ewma_[active_c] >= acc_guard) return false;
            const double pp_win_prior =
                w1_solo_ms_ * (high_vram_ ? (0.85 + 0.30 * (double) active_c) : (0.60 + 1.00 * (double) active_c));
            rate_pp = (double) active_c / std::max(0.5, pp_win_prior);
        }
        if (rate_pp > margin * rate_sp) {
            use_pp_for_c_[active_c] = true;
        } else {
            return false;
        }
    } else {
        if (pp_samples_[active_c] <= 0 || sp_samples_[active_c] <= 0) return false;
        if (sp_rate_ewma_[active_c] > margin * pp_rate_ewma_[active_c]) {
            use_pp_for_c_[active_c] = false;
        } else {
            // M19-Y: C=2 probe.  Ping-pong is selected for this C, yet SpecPilot does not beat it by the flip-back
            // margin (sp_rate <= margin * pp_rate): the selection may be stale.  After a probe window (128 windows,
            // scaled by the flips already seen at this C) force ping-pong off for this C and recompute cur_min_t_
            // exactly like a flip - but do NOT count it as a flip: this is a correction of a stale selection, not
            // a rate-driven reversal.
            ++pp_probe_windows_[active_c];
            if (pp_probe_windows_[active_c] >= 128 << std::min(2, std::max(0, flips_at_c_[active_c] - 1))) {
                pp_probe_windows_[active_c] = 0;
                dwell_windows_[active_c] = 0;
                use_pp_for_c_[active_c] = false;
                int next_min = max_c_ + 1;
                for (int c = 2; c <= max_c_; ++c) {
                    if (use_pp_for_c_[c]) {
                        next_min = c;
                        break;
                    }
                }
                cur_min_t_ = next_min;
            }
            return false;
        }
    }
    dwell_windows_[active_c] = 0;
    ++flips_at_c_[active_c];
    ++flips_;
    int next_min = max_c_ + 1;
    for (int c = 2; c <= max_c_; ++c) {
        if (use_pp_for_c_[c]) {
            next_min = c;
            break;
        }
    }
    cur_min_t_ = next_min;
    return true;
}

// ------------------------------------------------------------------ DraftConfAutotuner (M19-1)

void DraftConfAutotuner::configure(bool enabled, float init_conf) {
    enabled_ = enabled;
    cur_conf_ = enabled ? std::clamp(init_conf, 0.08f, 0.45f) : init_conf;
    verify_windows_ = 0;
    recalibrations_ = 0;
    for (int b = 0; b < kBins; ++b) {
        const double c_b = ((double) b + 0.5) / (double) kBins;
        trials_[b] = 4.0;
        hits_[b] = 4.0 * c_b;
    }
}

void DraftConfAutotuner::note_verify(const float* probs, int kd, int n_accepted) {
    if (!enabled_ || !probs || kd <= 0) return;
    const int clamped_acc = std::max(0, std::min(kd, n_accepted));
    const int n_obs = std::min(kd, clamped_acc + 1);
    for (int j = 0; j < n_obs; ++j) {
        const float p = probs[j];
        if (!(p >= 0.0f && p <= 1.0f)) continue;
        int b = (int) (p * 8.0f);
        if (b < 0) b = 0;
        if (b >= kBins) b = kBins - 1;
        trials_[b] *= 0.995;
        hits_[b] *= 0.995;
        trials_[b] += 1.0;
        if (j < clamped_acc) hits_[b] += 1.0;
    }
    ++verify_windows_;
}

double DraftConfAutotuner::bin_rate(int b) const {
    if (b < 0 || b >= kBins) return 0.0;
    return hits_[b] / std::max(1e-6, trials_[b]);
}

float DraftConfAutotuner::recalibrate_now(double w1_ms, double w2_ms) {
    const double p_req = (w1_ms > 0.5 && w2_ms > w1_ms)
                             ? std::clamp((w2_ms - w1_ms) / w2_ms, 0.10, 0.45)
                             : 0.20;
    double p_mono[kBins] = {};
    for (int b = 0; b < kBins; ++b) {
        const double p_hat = hits_[b] / std::max(1e-6, trials_[b]);
        p_mono[b] = (b == 0) ? p_hat : std::max(p_mono[b - 1], p_hat);
    }
    bool found = false;
    int best_b = 0;
    for (int b = 0; b < kBins; ++b) {
        if (p_mono[b] >= p_req) {
            found = true;
            best_b = b;
            break;
        }
    }
    const float p_star = found ? ((float) best_b / (float) kBins) : 0.45f;
    cur_conf_ = std::clamp(0.80f * cur_conf_ + 0.20f * p_star, 0.08f, 0.45f);
    ++recalibrations_;
    return cur_conf_;
}

bool DraftConfAutotuner::maybe_recalibrate(double w1_ms, double w2_ms) {
    if (!enabled_ || verify_windows_ <= 0 || (verify_windows_ % 16) != 0) return false;
    recalibrate_now(w1_ms, w2_ms);
    return true;
}

}  // namespace hydragen
