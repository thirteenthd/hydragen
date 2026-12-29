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
    cur_min_t_ = std::max(2, initial_min_t);
    high_vram_ = high_vram_85pct;
    sp_multi_acc_ewma_ = 1.20;
    pp_ms_per_row_ewma_ = 0.0;
    pp_seeded_ = false;
    flips_ = 0;
    for (int c = 0; c <= kMaxTrackedC; ++c) {
        use_pp_for_c_[c] = (c >= cur_min_t_);
        dwell_windows_[c] = 0;
    }
}

bool SpecPilotCrossoverController::should_use_pingpong(int active_c) const {
    if (!enabled_) return active_c >= cur_min_t_;
    if (active_c <= 1) return false;
    if (active_c > max_c_) return true;
    return use_pp_for_c_[active_c];
}

void SpecPilotCrossoverController::note_solo_w1(double w1_ms) {
    if (w1_ms > 0.5 && !pp_seeded_) {
        pp_ms_per_row_ewma_ = w1_ms * (high_vram_ ? 0.85 : 0.62);
        pp_seeded_ = true;
    }
}

void SpecPilotCrossoverController::note_specpilot_multi(int active_c, double accepted_per_stream,
                                                          double w_multi_ms) {
    if (active_c >= 2) {
        sp_multi_acc_ewma_ = 0.90 * sp_multi_acc_ewma_ + 0.10 * std::max(0.0, accepted_per_stream);
        if (!pp_seeded_ && w_multi_ms > 0.5) {
            pp_ms_per_row_ewma_ = (w_multi_ms / (double) active_c) * (high_vram_ ? 0.90 : 0.72);
            pp_seeded_ = true;
        }
    }
}

void SpecPilotCrossoverController::note_pingpong_window(int active_c, double pp_window_ms) {
    if (active_c >= 2 && pp_window_ms > 0.5) {
        const double sample = pp_window_ms / (double) active_c;
        if (!pp_seeded_) {
            pp_ms_per_row_ewma_ = sample;
            pp_seeded_ = true;
        } else {
            pp_ms_per_row_ewma_ = 0.88 * pp_ms_per_row_ewma_ + 0.12 * sample;
        }
    }
}

bool SpecPilotCrossoverController::evaluate(int active_c, double w_multi_est_ms) {
    if (!enabled_ || active_c < 2 || active_c > max_c_ || !pp_seeded_ || w_multi_est_ms <= 0.5) {
        return false;
    }
    ++dwell_windows_[active_c];
    if (dwell_windows_[active_c] < 16) return false;
    const double rate_sp = (double) active_c * (1.0 + sp_multi_acc_ewma_) / std::max(1.0, w_multi_est_ms);
    const double rate_pp = 1.0 / std::max(0.5, pp_ms_per_row_ewma_);
    if (!use_pp_for_c_[active_c] && rate_pp > 1.06 * rate_sp) {
        use_pp_for_c_[active_c] = true;
    } else if (use_pp_for_c_[active_c] && rate_sp > 1.06 * rate_pp) {
        use_pp_for_c_[active_c] = false;
    } else {
        return false;
    }
    dwell_windows_[active_c] = 0;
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
    cur_conf_ = enabled ? std::clamp(init_conf, 0.08f, 0.60f) : init_conf;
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
                             ? std::clamp((w2_ms - w1_ms) / w1_ms, 0.10, 0.65)
                             : 0.25;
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
    const float p_star = found ? ((float) best_b / (float) kBins) : 0.60f;
    cur_conf_ = std::clamp(0.80f * cur_conf_ + 0.20f * p_star, 0.08f, 0.60f);
    ++recalibrations_;
    return cur_conf_;
}

bool DraftConfAutotuner::maybe_recalibrate(double w1_ms, double w2_ms) {
    if (!enabled_ || verify_windows_ <= 0 || (verify_windows_ % 16) != 0) return false;
    recalibrate_now(w1_ms, w2_ms);
    return true;
}

}  // namespace hydragen
