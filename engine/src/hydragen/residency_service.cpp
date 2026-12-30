// engine/src/hydragen/residency_service.cpp - the epoch decision (§308 M1b).
#include "hydragen/residency_service.hpp"
#include "hydragen/hg_env.hpp"        // M6 (§357): unified env lookup (HG_* > HYDRAGEN_V2_* > STRATA_*)

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"   // the pack's per-layer blob size: a swap copies the blob, not the slot

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <utility>

namespace hydragen {

namespace sc = strata::core;

namespace {
inline uint64_t fnv1a_update(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline void put_le32(uint8_t* out, uint32_t v) {
    out[0] = (uint8_t) (v & 0xFFu);
    out[1] = (uint8_t) ((v >> 8) & 0xFFu);
    out[2] = (uint8_t) ((v >> 16) & 0xFFu);
    out[3] = (uint8_t) ((v >> 24) & 0xFFu);
}

inline void put_le64(uint8_t* out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out[i] = (uint8_t) ((v >> (i * 8)) & 0xFFULL);
}

inline uint32_t get_le32(const uint8_t* in) {
    return (uint32_t) in[0] | ((uint32_t) in[1] << 8) |
           ((uint32_t) in[2] << 16) | ((uint32_t) in[3] << 24);
}

inline uint64_t get_le64(const uint8_t* in) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= ((uint64_t) in[i] << (i * 8));
    return v;
}

inline uint32_t layer_max_count(const std::vector<uint32_t>& counts, int64_t n_layers,
                                int64_t n_expert, int64_t L) {
    if ((int64_t) counts.size() != n_layers * n_expert) return 0u;
    const size_t base = (size_t) L * (size_t) n_expert;
    uint32_t max_b = 0u;
    for (int64_t e = 0; e < n_expert; ++e) {
        const uint32_t v = counts[base + (size_t) e];
        if (v > max_b) max_b = v;
    }
    return max_b;
}

inline float prompt_count_bonus(bool use_prompt_bonus, uint32_t count_b_val, uint32_t max_b_l) {
    if (!use_prompt_bonus || max_b_l == 0u || count_b_val == 0u) return 0.0f;
    return 16.0f * ((float) count_b_val / (float) max_b_l);
}

constexpr size_t kUsageHeaderBytes = 48;
constexpr uint32_t kUsageVersion = 1u;

// §330 P0: host-phase clock for the epoch pass.  Cheap (two clock reads per phase) and only ever summed, so it
// can sit inside the per-swap loop without moving the number it measures.
inline int64_t ns_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t).count();
}

// §335-P2B(b): the transition refill's host-side staging.  The shipped path (untouched when the flag is off)
// double-buffers two max_blob pinned buffers and waits on the copy from two issues ago before it reuses one, so at
// most two blobs are ever in flight and every blob pays a host memcpy first: on the f335m1 board that refill moved
// ~2.61 GB per turn in 163.8 ms = 16.0 GB/s, against the 25.65 GB/s this link sustains in situ (floor 101.8 ms).
// Two changes, default ON since the §335-P2B-1 gates (10/10 paired board at f15e0af1, parity both shapes) -
// HG_RES_DIRECT=0 keeps the shipped path byte-identical to a2a14431:
//   * a blob whose source range the expert source reports as pinned is DMA'd straight out of blob_stable.  That
//     pointer is documented to stay valid for the source's lifetime (expert_source.hpp:199-201) precisely for
//     "a copy that runs asynchronously long after the call (the adaptive tier's swap-ins)", and note_async_read
//     covers the recycle rule (#1237) - so there is no staging copy and no per-blob host wait at all;
//   * a blob that is not pinned keeps the memcpy, through a deeper ring (HG_RES_STAGE_SLOTS, default 8),
//     so eight copies are in flight instead of two.
// File-scope rather than ResidencyService members because residency_service.hpp is outside this line's authorized
// files - the same precedent bulk_prefill.cpp records for the fused arm's buffers.
// M6 (§357): hg_env - HG_* first, HYDRAGEN_V2_* / STRATA_* still resolve (one-time deprecation warning).
inline int res_env_i(const char* n, int dflt) {
    const char* v = hg_env(n);
    return v && v[0] ? std::atoi(v) : dflt;
}
inline bool res_direct_on() { static const bool on = res_env_i("HG_RES_DIRECT", 1) != 0; return on; }
constexpr int kResStageMax = 32;
uint8_t* res_stage_[kResStageMax] = {};
void* res_stage_ev_[kResStageMax] = {};
int res_stage_slots_ = 0;
size_t res_stage_bytes_ = 0;
int64_t res_direct_n_ = 0, res_staged_n_ = 0;   // which half an epoch took (printed only with the flag on)
bool res_amode_pending_ = false;   // §406(c): the async arm's staging ring has copies in flight on async_copy_
void free_res_stage() {
    for (int i = 0; i < res_stage_slots_; ++i) {
        if (res_stage_ev_[i]) {
            cudaEventSynchronize(static_cast<cudaEvent_t>(res_stage_ev_[i]));
            cudaEventDestroy(static_cast<cudaEvent_t>(res_stage_ev_[i]));
            res_stage_ev_[i] = nullptr;
        }
        if (res_stage_[i]) { cudaFreeHost(res_stage_[i]); res_stage_[i] = nullptr; }
    }
    res_stage_slots_ = 0;
    res_stage_bytes_ = 0;
}
// Allocate (or re-allocate larger) the deep ring.  False leaves the caller on the shipped 2-deep path.
bool alloc_res_stage_n(size_t blob_bytes, int want, std::string& err);
bool alloc_res_stage(size_t blob_bytes, std::string& err) {
    static const int want = std::max(2, std::min(kResStageMax, res_env_i("HG_RES_STAGE_SLOTS", 8)));
    return alloc_res_stage_n(blob_bytes, want, err);
}
// §406(c): the async arm's staging ring takes an explicit depth (16-32 slots, ~35-70 MiB at blob size)
// instead of the deep path's env default; arena plans never reach it (no unpinned pair, so 0 B allocated).
bool alloc_res_stage_n(size_t blob_bytes, int want, std::string& err) {
    want = std::max(2, std::min(kResStageMax, want));
    if (res_stage_slots_ == want && res_stage_bytes_ >= blob_bytes) return true;
    free_res_stage();
    int got = 0;
    for (int i = 0; i < want; ++i) {
        cudaEvent_t ev = nullptr;
        if (cudaHostAlloc((void**) &res_stage_[i], blob_bytes, cudaHostAllocDefault) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            if (ev) cudaEventDestroy(ev);
            break;
        }
        res_stage_ev_[i] = ev;
        ++got;
    }
    res_stage_slots_ = got;      // so the cleanup below sees what was actually pinned
    res_stage_bytes_ = blob_bytes;
    if (got < 2) {
        free_res_stage();
        err.clear();
        (void) cudaGetLastError();
        return false;
    }
    std::fprintf(stderr, "v2 res staging (§335-P2B): %d pinned slots x %zu B = %.1f MiB\n",
                 got, blob_bytes, (double) ((int64_t) got * (int64_t) blob_bytes) / (1024.0 * 1024.0));
    return true;
}
struct ResStageExit { ~ResStageExit() { free_res_stage(); } };
ResStageExit res_stage_exit_;
}  // namespace

void ResidencyService::free_staging() {
    for (int i = 0; i < 2; ++i) {
        if (pin_ev_[i]) {
            cudaEventSynchronize(static_cast<cudaEvent_t>(pin_ev_[i]));
            cudaEventDestroy(static_cast<cudaEvent_t>(pin_ev_[i]));
            pin_ev_[i] = nullptr;
        }
        if (pin_buf_[i]) {
            cudaFreeHost(pin_buf_[i]);
            pin_buf_[i] = nullptr;
        }
    }
    pin_bytes_ = 0;
}


// §331 integrity: the re-checkpoint half of the device-slot checksum, ported from the §330c async harness onto the
// synchronous publish path.  Every slot sampled at the previous boundary is read back from VRAM and compared
// against the arena source blob for the pair the residency table STILL names in it.  This is the check the §330
// boards did not have: a staging race that publishes the wrong expert's bytes raises the hit rate, lowers the pool
// cost and keeps every leak counter at zero - which is exactly what the §330 async arm showed (hit 58.61 -> 87.56%,
// C1 31.9 -> 54.6, canary 0/5 with cross_leaks 0).  "A copy ran" is not the claim; "the bytes in the slot are the
// arena bytes of the expert the table names" is.
void ResidencyService::verify_recheckpoint(sc::ExpertCache& cache, sc::ExpertSource& src,
                                           std::string& err) {
    if (verify_pending_.empty()) return;
    // Ordering proof first.  The publish pass enqueued these copies on the caller's stream; verify_slot reads
    // back on the legacy stream, which is not ordered against a non-blocking stream (expert_cache.hpp:239-244).
    // One host-side sync of the publish stream puts every sampled copy in the past.
    if (verify_stream_ != nullptr) cudaStreamSynchronize(static_cast<cudaStream_t>(verify_stream_));
    for (const Verify& v : verify_pending_) {
        // A slot that changed hands since the publish legitimately holds other bytes: skip, never fail.
        const int32_t cur = cache.slot_of(v.layer, v.incoming);
        if (cur != v.slot) { ++st_.verify_skipped; continue; }
        const uint8_t* b = src.blob_stable(v.layer, v.incoming);
        if (b == nullptr) { ++st_.verify_skipped; continue; }
        std::string verr;
        if (cache.verify_slot(v.slot, b, verr, v.bytes)) { ++st_.verify_checked; continue; }
        ++st_.verify_checked;
        // verify_slot reports a driver failure and a byte mismatch in the same shape; only the second is a
        // checksum failure, so a read-back that could not run must not be counted as corrupt bytes.
        if (verr.find("differs from the arena") == std::string::npos) {
            if (err.empty()) err = "residency verify read-back: " + verr;
            ++st_.verify_skipped;
            continue;
        }
        ++st_.verify_bad;
        if (st_.verify_bad <= 5) {   // enough detail to localise the slot class without flooding a board log
            std::fprintf(stderr, "residency verify MISMATCH: layer %d expert %d slot %d (%lld B published): %s\n",
                         (int) v.layer, (int) v.incoming, (int) v.slot, (long long) v.bytes, verr.c_str());
            std::fflush(stderr);
        }
    }
    verify_pending_.clear();
}

void ResidencyService::open(const Config& cfg, int64_t n_layers, int64_t n_expert) {
    free_staging();
    cfg_ = cfg;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    windows_ = 0;
    force_epoch_ = false;
    force_swaps_ = 0;
    st_ = Stats{};
    cad_hits_ = 0;
    cad_lookups_ = 0;
    cad_ext_pcie_busy_ = false;
    cad_h_base_ = -1.0;
    cad_quiet_streak_ = 0;
    eff_epoch_windows_ = cfg_.auto_cadence ? 12 : std::max<int64_t>(1, cfg_.epoch_windows);
    eff_max_swaps_ = cfg_.auto_cadence ? std::max<int64_t>(768, 2 * cfg_.max_swaps_per_epoch)
                                       : std::max<int64_t>(1, cfg_.max_swaps_per_epoch);
    cad_epochs_run_ = 0;
    cad_win_since_eval_ = 0;
    spike_hits_ = 0;
    spike_lookups_ = 0;
    spike_wins_ = 0;
    st_.effective_epoch_windows = eff_epoch_windows_;
    st_.effective_max_swaps = eff_max_swaps_;
    verify_pending_.clear();
    verify_taken_ = 0;
    verify_stream_ = nullptr;
    if (cfg_.enabled)    count_w_.assign((size_t) n_layers_ * (size_t) n_expert_, 0u);
    count_b_.assign((size_t) n_layers_ * (size_t) n_expert_, 0u);
    // §331: the adaptive ranking state exists only when a lever asks for it.
    adaptive_ = cfg_.enabled && (cfg_.ewma_permille > 0 || cfg_.lru_victim > 0);
    window_stamp_ = 0;
    if (adaptive_) {
        score_.assign((size_t) n_layers_ * (size_t) n_expert_, 0u);
        last_.assign((size_t) n_layers_ * (size_t) n_expert_, 0u);
    }
    // §331c: the prior is seeded from the profile ranking at the first decision that sees one (open() does not
    // get the ranking), and it is empty until then.  A fresh open starts with no prior: the profile belongs to
    // the model, and a service re-opened over a different model must not inherit the old one's claims.
    prior_.clear();
    // §331d: the exact law's float usage, allocated only when the law is armed - the shipped path and the §331c
    // planners allocate nothing extra.  48 x 512 floats = 96 KiB.
    usage_.clear();
    fast_ewma_.clear();
    slow_ewma_.clear();
    twoscale_cnt_.clear();
    active_concurrency_ = 1;
    prior_windows_ = 0;
    const size_t total_pairs = (size_t) n_layers_ * (size_t) n_expert_;
    if (cfg_.enabled && cfg_.adapt_law == 1)
        usage_.assign(total_pairs, 0.0f);
    if (cfg_.enabled && cfg_.adapt_law == 2)
        fast_ewma_.assign(total_pairs, 0.0f);
    if (cfg_.enabled && (cfg_.adapt_law == 1 || cfg_.adapt_law == 2)) {
        slow_ewma_.assign(total_pairs, 0.0f);
        twoscale_cnt_.assign(total_pairs, 0u);
    }
    visit_weights_.clear();
    non_uniform_visits_ = false;
    total_visits_ = n_layers_;
}

void ResidencyService::set_visit_weights(const std::vector<int64_t>& visit_counts) {
    visit_weights_.clear();
    non_uniform_visits_ = false;
    total_visits_ = n_layers_;
    if ((int64_t) visit_counts.size() != n_layers_ || n_layers_ <= 0) return;
    int64_t mn = visit_counts[0], mx = visit_counts[0], tot = 0;
    for (int64_t w : visit_counts) {
        const int64_t cw = w > 0 ? w : 1;
        if (cw < mn) mn = cw;
        if (cw > mx) mx = cw;
        tot += cw;
    }
    if (mx <= mn) return;   // uniform (LinearLayerSchedule) -> exact shipped code path
    visit_weights_.resize((size_t) n_layers_);
    for (int64_t l = 0; l < n_layers_; ++l) visit_weights_[(size_t) l] = visit_counts[(size_t) l] > 0 ? visit_counts[(size_t) l] : 1;
    non_uniform_visits_ = true;
    total_visits_ = tot;
    prior_.clear();         // re-seed with new weights if prior is armed
}

void ResidencyService::close() {
    if (cfg_.enabled && st_.epochs > 0) {
        // §330 P0: the epoch pass has never been span-instrumented; §329 P2 attributed ~11 ms of every T=1
        // window to it by subtraction.  Print the split at teardown so the claim is a measurement.
        const double ms = 1e6;
        const int64_t cadence = cfg_.adapt_law > 0 ? 1 : cfg_.epoch_windows;
        const double total_ms = (double) (st_.decide_ns + st_.warm_ns + st_.stage_ns + st_.issue_ns + st_.sync_ns) / ms;
        std::fprintf(stderr,
                     "residency pass: epochs %lld swaps %lld copy_mb %lld | host ms decide %.1f warm %.1f "
                     "stage %.1f issue %.1f sync %.1f total %.1f | per-epoch %.2f ms (cadence %lld windows) "
                     "| plan_rejects %lld | windows %lld swaps/window %.2f total ms/window %.3f "
                     "| law pairs %lld capped %lld empty_slots %lld "
                     "| seated %lld (%lld MiB) evicted %lld (%lld MiB)\n",
                     (long long) st_.epochs, (long long) st_.swaps, (long long) (st_.copy_bytes >> 20),
                     st_.decide_ns / ms, st_.warm_ns / ms, st_.stage_ns / ms, st_.issue_ns / ms, st_.sync_ns / ms,
                     total_ms,
                     total_ms / (double) st_.epochs,
                     (long long) cadence,
                     (long long) st_.plan_rejects,
                     (long long) st_.windows_seen,
                     st_.windows_seen > 0 ? (double) st_.swaps / (double) st_.windows_seen : 0.0,
                     st_.windows_seen > 0 ? total_ms / (double) st_.windows_seen : 0.0,
                     (long long) st_.law_pairs, (long long) st_.law_capped, (long long) st_.law_empty_slots,
                     (long long) st_.seat_swaps, (long long) (st_.seat_bytes >> 20),
                     (long long) st_.evict_swaps, (long long) (st_.evict_bytes >> 20));
    }
    if (cfg_.verify_per_epoch > 0) {
        // Samples still queued when the board ended never got their re-checkpoint window; count them, do not
        // quietly drop them - the close line's skipped must explain the gap between budget x epochs and checked.
        st_.verify_skipped += (int64_t) verify_pending_.size();
        verify_pending_.clear();
        std::fprintf(stderr,
                     "residency verify: device read-backs checked %lld MISMATCH %lld skipped %lld "
                     "(budget %lld per decision, stride %lld, decisions sampled %lld of %lld)\n",
                     (long long) st_.verify_checked, (long long) st_.verify_bad,
                     (long long) st_.verify_skipped, (long long) cfg_.verify_per_epoch,
                     (long long) cfg_.verify_stride, (long long) st_.verify_epochs, (long long) st_.epochs);
    }
    free_staging();
    count_w_.clear();
    count_b_.clear();
    score_.clear();
    last_.clear();
    prior_.clear();
    usage_.clear();
    fast_ewma_.clear();
    slow_ewma_.clear();
    twoscale_cnt_.clear();
    active_concurrency_ = 1;
    prior_windows_ = 0;
    visit_weights_.clear();
    non_uniform_visits_ = false;
    total_visits_ = 0;
    adaptive_ = false;
    n_layers_ = n_expert_ = 0;
    cad_hits_ = 0;
    cad_lookups_ = 0;
    cad_ext_pcie_busy_ = false;
    cad_h_base_ = -1.0;
    cad_quiet_streak_ = 0;
    eff_epoch_windows_ = 32;
    eff_max_swaps_ = 384;
    cad_epochs_run_ = 0;
    cad_win_since_eval_ = 0;
    spike_hits_ = 0;
    spike_lookups_ = 0;
    spike_wins_ = 0;
    cfg_ = Config{};
    // §336-C2 (3): the service does not own the copy stream or its events (the hook does, and destroys them in
    // its own close), so closing here only drops what it owns: the unpublished batch and the arm flags.
    pending_.clear();
    async_copy_ = async_ev_start_ = async_ev_done_ = async_compute_ = nullptr;
}

void ResidencyService::note_window_hit_stats(int64_t delta_hits, int64_t delta_lookups,
                                             bool ext_pcie_busy) {
    if (!cfg_.enabled || !cfg_.auto_cadence) return;
    if (delta_lookups > 0) {
        cad_hits_ += delta_hits;
        cad_lookups_ += delta_lookups;
        spike_hits_ += delta_hits;
        spike_lookups_ += delta_lookups;
        ++spike_wins_;
        if (!ext_pcie_busy && !cad_ext_pcie_busy_ && cad_h_base_ > 0.0 &&
            spike_wins_ >= 3 && spike_lookups_ > 0) {
            const double h_recent = (double) spike_hits_ / (double) spike_lookups_;
            if (h_recent < cad_h_base_ - 0.10) {
                force_epoch_ = true;
            }
        }
    }
    cad_ext_pcie_busy_ = cad_ext_pcie_busy_ || ext_pcie_busy;
}

void ResidencyService::update_auto_cadence_epoch() {
    if (!cfg_.auto_cadence) return;
    const double h_e = (cad_lookups_ > 0)
        ? ((double) cad_hits_ / (double) cad_lookups_)
        : (cad_h_base_ >= 0.0 ? cad_h_base_ : 0.0);
    if (cad_h_base_ < 0.0) {
        cad_h_base_ = h_e;
    }
    ++cad_epochs_run_;
    const bool is_burst = !cad_ext_pcie_busy_ &&
        (cad_epochs_run_ <= 2 || h_e < cad_h_base_ - 0.08);
    if (std::fabs(h_e - cad_h_base_) < 0.005) {
        ++cad_quiet_streak_;
    } else {
        cad_quiet_streak_ = 0;
    }
    const bool is_quiet = !is_burst && (cad_ext_pcie_busy_ || cad_quiet_streak_ >= 2);
    if (is_burst) {
        eff_epoch_windows_ = 12;
        eff_max_swaps_ = std::max<int64_t>(768, 2 * cfg_.max_swaps_per_epoch);
        ++st_.cadence_bursts;
        cad_quiet_streak_ = 0;
    } else if (is_quiet) {
        eff_epoch_windows_ = 64;
        eff_max_swaps_ = std::max<int64_t>(64, cfg_.max_swaps_per_epoch / 2);
        ++st_.cadence_quiets;
    } else {
        eff_epoch_windows_ = std::max<int64_t>(1, cfg_.epoch_windows);
        eff_max_swaps_ = std::max<int64_t>(1, cfg_.max_swaps_per_epoch);
    }
    cad_h_base_ = 0.85 * cad_h_base_ + 0.15 * h_e;
    st_.effective_epoch_windows = eff_epoch_windows_;
    st_.effective_max_swaps = eff_max_swaps_;
    cad_hits_ = 0;
    cad_lookups_ = 0;
    cad_ext_pcie_busy_ = false;
    cad_win_since_eval_ = 0;
    spike_hits_ = 0;
    spike_lookups_ = 0;
    spike_wins_ = 0;
}

bool ResidencyService::epoch_window_end(sc::ExpertCache& cache, sc::ExpertSource& src,
                                        std::vector<int32_t>& res, void* stream, std::string& err,
                                        const std::vector<std::pair<int32_t, int32_t>>* fallback_ranking) {
    if (!cfg_.enabled || res.empty()) return true;
    const int64_t live_slots = cache.slots();
    if (live_slots <= 0) return true;   // tier physically released (e.g. during bulk prime)
    // §336-C2 (3): a batch whose H2D is still in flight lands BEFORE this decision publishes anything, or a
    // second plan could retarget a slot the first batch is rewriting.  In the common case commit_async already
    // published it at the next window's front and this is a no-op; it fires only when the copies outlived a
    // whole window, which is the case the async clause has to price honestly.
    if (!pending_.empty() && !drain_async(cache, res, err)) return false;
    // §331 ewma: the score decays once per WINDOW, which is the cadence the frozen comparator runs its
    // adaptation at (`--adapt-every 1 --adapt-decay 0.97`, and the v2 serve command line carries those flags
    // even though the v2 core has no consumer for them).  The shipped epoch histogram decays once per
    // `epoch_windows` by an integer shift, which turns every count of 1 into 0 and makes the tail of the
    // ranking pure noise.
    ++window_stamp_;
    const bool had_prior_windows = (st_.windows_seen > 0);
    ++st_.windows_seen;   // §331d: swaps/window and ms/window are per WINDOW numbers; the epoch count is not enough
    if (cfg_.ewma_permille > 0) {
        const uint64_t d = (uint64_t) cfg_.ewma_permille;
        for (auto& v : score_) v = (uint32_t) (((uint64_t) v * d) / 1000ull);
    }
    // §331d: the exact law's statistic, decayed at the same per-window cadence.  Worth stating plainly because it
    // narrows what this arm actually changes: the §331c ewma arm ALREADY decayed its score every window
    // (permille/1000 at each window end, above), so its time constant was ~22.7 windows too.  What §331c ran at
    // cadence 32 was the DECISION, and its pairing rule was `cand >= victim << swap_margin_shift` - a factor of
    // two - in a fixed point where one routed entry is 1024.  The comparator decides every window and admits on
    // an ABSOLUTE difference: a candidate needs usage >= 2.0 and must beat its victim by 1.5.  Those three -
    // cadence, the absolute floor, and the absolute gain - are the variables here, plus the global gain sort.
    if (cfg_.adapt_law == 1) {
        const float d = cfg_.adapt_decay;
        for (auto& v : usage_) v *= d;
        if (!slow_ewma_.empty()) {
            const float d_slow = std::exp(-0.69314718f / std::max(4.0f, cfg_.rerank_slow_half_life));
            for (auto& v : slow_ewma_) v *= d_slow;
        }
    } else if (cfg_.adapt_law == 2) {
        const float c_eff = (float) std::max(1, active_concurrency_);
        const float hl_fast = std::max(1.0f, cfg_.rerank_fast_half_life) * c_eff;
        const float hl_slow = std::max(4.0f, cfg_.rerank_slow_half_life) * std::sqrt(c_eff);
        const float d_fast = std::exp(-0.69314718f / hl_fast);
        const float d_slow = std::exp(-0.69314718f / hl_slow);
        for (auto& v : fast_ewma_) v *= d_fast;
        for (auto& v : slow_ewma_) v *= d_slow;
    }
    const bool transition_refill = force_epoch_;   // §331 refill: set by break_epoch(), i.e. prompt->decode
    if (cfg_.auto_cadence) {
        ++cad_win_since_eval_;
        if (cad_win_since_eval_ >= eff_epoch_windows_ || force_epoch_) {
            update_auto_cadence_epoch();
        }
    }
    // A cadence of 1 decides at every window end, which is what a transition refill wants.  §331d: the exact law
    // FORCES cadence 1 rather than trusting the caller's epoch_windows - a law armed at cadence 32 would silently
    // re-measure the §331c arm and the ledger would not say so.
    const int64_t cadence = (cfg_.adapt_law > 0 && !cfg_.auto_cadence)
        ? 1
        : (cfg_.auto_cadence ? eff_epoch_windows_ : cfg_.epoch_windows);
    if (++windows_ < cadence && !force_epoch_) return true;
    windows_ = 0;
    force_epoch_ = false;
    spike_hits_ = 0;
    spike_lookups_ = 0;
    spike_wins_ = 0;
    if (!slow_ewma_.empty() && (int64_t) slow_ewma_.size() == n_layers_ * n_expert_) {
        for (int64_t L = 0; L < n_layers_; ++L) {
            const size_t base = (size_t) L * (size_t) n_expert_;
            float max_l = 0.0f;
            for (int64_t e = 0; e < n_expert_; ++e) {
                const float v = slow_ewma_[base + (size_t) e];
                if (std::isfinite(v) && v > max_l) max_l = v;
            }
            if (max_l > 8.0f) {
                const float scale = 8.0f / max_l;
                for (int64_t e = 0; e < n_expert_; ++e) {
                    slow_ewma_[base + (size_t) e] *= scale;
                }
            }
        }
    }
    ++st_.epochs;
    st_.last_epoch_swaps = 0;

    // §331 integrity: re-read the slots published at the PREVIOUS boundary before this one decides or queues
    // anything, so every sampled slot has already been read by at least one window kernel.  Off by default.
    if (cfg_.verify_per_epoch > 0) verify_recheckpoint(cache, src, err);
    verify_taken_ = 0;   // the checksum sample budget is per decision, not per board
    // §331e: the read-back is a SYNCHRONOUS D2H, so a per-decision budget at cadence 1 is a stall every window -
    // §331d paid 7,868 of them on one board where the cadence-32 arm paid 289.  Sample every `verify_stride`-th
    // decision instead, and count the decisions that sampled, so the instrument's coverage stays a number on the
    // close line rather than a claim about it.  0-mismatch stays co-mandatory either way.
    verify_sample_ = cfg_.verify_per_epoch > 0 &&
                     (cfg_.verify_stride <= 1 || (st_.epochs % cfg_.verify_stride) == 0);
    if (verify_sample_) ++st_.verify_epochs;

    // §328 A2: the tier answers WINDOW traffic - a bulk pass runs with the tier released (bulk_open clears
    // residency), so its routing mass describes a corpus the tier is never asked about.  Rank by the window
    // histogram whenever it has mass; before the first window, or with window_ranking off (note() then puts
    // every origin in count_b_), this reads the single combined histogram §308 read.
    const bool use_window = cfg_.window_ranking && st_.mass_window > 0;
    // §331 ewma: the ranking statistic becomes the per-window decayed score.  It is window traffic by
    // construction (note() only feeds it Window origins), so the census reads it as a window rank.
    const bool use_ewma = cfg_.ewma_permille > 0;
    const std::vector<uint32_t>& cnt = use_ewma ? score_ : (use_window ? count_w_ : count_b_);
    st_.ranking_is_window = use_window || use_ewma;

    const auto& lay = strata::kernels::cpu::expert_layout();
    int64_t budget = cfg_.auto_cadence ? eff_max_swaps_ : cfg_.max_swaps_per_epoch;
    if (force_swaps_ > budget) budget = force_swaps_;
    force_swaps_ = 0;

    // Pass 1: decide.  Per layer, fill any empty live slots first (e.g. after a bulk-prime tier release + grow)
    // from the counted routing mass (and optionally fallback_ranking if a layer still has empty slots), then swap
    // resident pairs the counts no longer favour for strictly hotter non-resident candidates, up to the per-layer
    // budget share.
    std::vector<Swap> plan;      // §331c: Swap is a service type now - both planners emit the same plan
    std::vector<std::pair<int64_t, int32_t>> want, held;
    std::vector<std::pair<int32_t, int32_t>> advise;

    const int64_t per_layer = std::max<int64_t>(1, budget / n_layers_);
    // §331 refill: a transition refill (break_epoch from the prompt->decode tier restore) is bounded by the
    // tier's real slots and the global budget, not by budget/n_layers.  Measured on the 331m keep-OFF arm: live
    // 3,314 gave a per-layer cap of 3314/48 = 69 against 79-slot ranges, and the resident count was exactly
    // 42 covered layers x 69 + the partial layer = 2,898 of 3,314 mapped slots.
    // The profile fallback, built once: it is also the demand estimate that sizes a layer's borrow.
    std::vector<std::vector<int32_t>> fb_per_layer;
    if (fallback_ranking && !fallback_ranking->empty()) {
        fb_per_layer.resize((size_t) n_layers_);
        for (const auto& pr : *fallback_ranking)
            if (pr.first >= 0 && pr.first < n_layers_ && pr.second >= 0 && pr.second < n_expert_)
                fb_per_layer[(size_t) pr.first].push_back(pr.second);
    }
    std::vector<uint8_t> live_used((size_t) live_slots, 0);
    int64_t live_occ = 0;
    for (int32_t s_id : res) {
        if (s_id >= 0 && (int64_t) s_id < live_slots && !live_used[(size_t) s_id]) {
            live_used[(size_t) s_id] = 1;
            ++live_occ;
        }
    }
    const int64_t hole_count = live_slots - live_occ;
    const bool has_holes = (hole_count > 0);
    const bool sync_hole_refill = transition_refill && has_holes;
    auto t_dec = std::chrono::steady_clock::now();
    if (cfg_.adapt_law == 2) {
        if (has_holes) {
            const float w_fast = cfg_.rerank_fast_weight;
            const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
            if (twoscale_cnt_.size() != total) twoscale_cnt_.assign(total, 0u);
            const bool has_cb = ((int64_t) count_b_.size() == n_layers_ * n_expert_);
            for (int64_t L = 0; L < n_layers_; ++L) {
                const size_t base = (size_t) L * (size_t) n_expert_;
                const uint32_t max_b_l = (had_prior_windows && has_cb)
                    ? layer_max_count(count_b_, n_layers_, n_expert_, L)
                    : 0u;
                for (int64_t e = 0; e < n_expert_; ++e) {
                    const size_t i = base + (size_t) e;
                    const float bonus = prompt_count_bonus(
                        had_prior_windows && has_cb, has_cb ? count_b_[i] : 0u, max_b_l);
                    const float s = w_fast * fast_ewma_[i] + (1.0f - w_fast) * slow_ewma_[i] + bonus;
                    twoscale_cnt_[i] = (s > 0.0f)
                        ? std::max<uint32_t>(1u, (uint32_t) std::min<double>(4.0e9, std::ceil((double) s * 1024.0)))
                        : (count_w_[i] + count_b_[i]);
                }
            }
            const int64_t seat_budget = sync_hole_refill ? std::max(budget, hole_count) : budget;
            plan_global(cache, res, twoscale_cnt_, fallback_ranking, seat_budget, plan, /*seat_only=*/true);
        }
        if (!sync_hole_refill) {
            std::vector<uint8_t> planned_inc((size_t) n_layers_ * (size_t) n_expert_, 0);
            for (const auto& sw : plan) {
                if (sw.layer >= 0 && sw.layer < n_layers_ && sw.incoming >= 0 && sw.incoming < n_expert_) {
                    planned_inc[(size_t) sw.layer * (size_t) n_expert_ + (size_t) sw.incoming] = 1;
                }
            }
            const int64_t remaining = budget - (int64_t) plan.size();
            if (remaining > 0) {
                plan_twoscale_law(cache, res, remaining, /*transition_refill=*/sync_hole_refill, plan, &planned_inc);
            }
        }
    }
    else if (cfg_.adapt_law > 0) {
        // §331d/§331e: the exact comparator law (generate.cpp:14366-14392) for the EVICTION RANKING only - the
        // tier is still the one size-classed global pool, which is what makes a same-layer swap safe at these blob
        // sizes - and it takes no profile prior, no per-layer floor and no cursors: the traffic decides every
        // window, on an absolute floor and an absolute gain.  §331e adds the half §331d showed was missing: seat
        // the holes first, from the same census and the profile fallback that §331c used, then let the law spend
        // what the round budget leaves.  Order matters - a hole filled by the law's floor-2.0 candidate would
        // compete for the same budget as a hole filled by the profile's hottest pair.
        if (has_holes) {
            const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
            if (twoscale_cnt_.size() != total) twoscale_cnt_.assign(total, 0u);
            const bool has_fb = (fallback_ranking != nullptr && !fallback_ranking->empty());
            const bool has_cb = ((int64_t) count_b_.size() == n_layers_ * n_expert_);
            for (int64_t L = 0; L < n_layers_; ++L) {
                const size_t base = (size_t) L * (size_t) n_expert_;
                const uint32_t max_b_l = (had_prior_windows && has_cb)
                    ? layer_max_count(count_b_, n_layers_, n_expert_, L)
                    : 0u;
                for (int64_t e = 0; e < n_expert_; ++e) {
                    const size_t i = base + (size_t) e;
                    const float u = (i < usage_.size()) ? usage_[i] : 0.0f;
                    const float sl = (i < slow_ewma_.size()) ? slow_ewma_[i] : 0.0f;
                    const float bonus = prompt_count_bonus(
                        had_prior_windows && has_cb, has_cb ? count_b_[i] : 0u, max_b_l);
                    const float s = 0.70f * u + 0.30f * sl;
                    const float s_total = s + bonus;
                    if (s_total > 0.0f) {
                        twoscale_cnt_[i] = std::max<uint32_t>(
                            1u, (uint32_t) std::min<double>(4.0e9, std::ceil((double) s_total * 1024.0)));
                    } else {
                        twoscale_cnt_[i] = has_fb ? 0u : ((i < count_w_.size() ? count_w_[i] : 0u) +
                                                          (i < count_b_.size() ? count_b_[i] : 0u));
                    }
                }
            }
            const int64_t seat_budget = sync_hole_refill ? std::max(budget, hole_count) : budget;
            plan_global(cache, res, twoscale_cnt_, fallback_ranking, seat_budget, plan, /*seat_only=*/true);
        }
        if (!sync_hole_refill) {
            std::vector<uint8_t> planned_inc((size_t) n_layers_ * (size_t) n_expert_, 0);
            for (const auto& sw : plan) {
                if (sw.layer >= 0 && sw.layer < n_layers_ && sw.incoming >= 0 && sw.incoming < n_expert_) {
                    planned_inc[(size_t) sw.layer * (size_t) n_expert_ + (size_t) sw.incoming] = 1;
                }
            }
            const int64_t left = budget - (int64_t) plan.size();
            if (left > 0) {
                plan_adapt_law(cache, res, left, plan, /*transition_refill=*/sync_hole_refill, &planned_inc);
            }
        }
    }
    else if (cfg_.global_slots) {
        // §331c: ONE pool, one decision.  The per-layer loop below is the shipped rule and stays byte-identical;
        // the global pass seats every candidate from one size-class index instead of 48 fixed ranges, which is
        // what the 331h-b tables say the gate needs (layers 42-47 hold 24.38% under the shipped ranges and 0.23%
        // under cross-layer cover, while the reference's global pool reaches 82.4-94.3% at C1).
        plan_global(cache, res, cnt, fallback_ranking, budget, plan);
    }
    else for (int64_t L = 0; L < n_layers_; ++L) {
        int64_t layer_budget = non_uniform_visits_
            ? std::max<int64_t>(1, (budget * visit_weights_[(size_t) L]) / std::max<int64_t>(1, total_visits_))
            : per_layer;
        const uint32_t* c = &cnt[(size_t) L * (size_t) n_expert_];
        int32_t* r = &res[(size_t) L * (size_t) n_expert_];
        const bool interleaved = cache.has_interleaved_layer_slots();
        std::vector<uint8_t> expert_taken((size_t) n_expert_, 0);
        std::vector<int32_t> empty_slots;
        want.clear(); held.clear();
        if (interleaved) {
            const auto& ls = cache.layer_slots(L);
            const auto live_end = std::lower_bound(ls.begin(), ls.end(), (int32_t) live_slots);
            const int64_t live_layer_slots = (int64_t) (live_end - ls.begin());
            if (cfg_.refill_full && transition_refill) {
                layer_budget = std::max(per_layer, live_layer_slots);
            }
            std::vector<uint8_t> used_idx((size_t) live_layer_slots, 0);
            for (int32_t e = 0; e < (int32_t) n_expert_; ++e) {
                if (r[e] != sc::kNotResident) {
                    held.emplace_back((int64_t) c[e], e);
                    expert_taken[(size_t) e] = 1;
                    if (r[e] >= 0 && r[e] < live_slots) {
                        const auto it = std::lower_bound(ls.begin(), live_end, r[e]);
                        if (it != live_end && *it == r[e]) {
                            used_idx[(size_t) (it - ls.begin())] = 1;
                        }
                    }
                } else if (c[e] > 0) {
                    want.emplace_back((int64_t) c[e], e);
                }
            }
            for (int64_t idx = 0; idx < live_layer_slots; ++idx) {
                if (!used_idx[(size_t) idx]) {
                    empty_slots.push_back(ls[(size_t) idx]);
                }
            }
        } else {
            int64_t lo = 0, hi = 0;
            cache.layer_slot_range(L, lo, hi);
            if (hi > live_slots) hi = live_slots;
            if (cfg_.refill_full && transition_refill) {
                // 331h measured why the obvious version of this is wrong. Raising the cap to the GLOBAL
                // budget (3,314 at a serve-shape refill) lets the early layers seat their whole want
                // list - under the ewma rule that list is every expert seen in the last ~100 windows,
                // hundreds per layer - and the pool is exhausted before layer 8. The arm that tried it
                // (v2-331h-hit) seated resident == live yet hit 22.18%, with hit_layers down 61%
                // (72,415 vs 187,961) and pool latency up to 0.441 ms/call. What a transition refill
                // actually needs is a per-layer FLOOR at the layer's own range width: 3,314 live slots
                // / 48 = 69 while layer_slot_range hands out 79, and a layer whose range fell past the
                // live prefix (hi == lo) still gets its floor so a covered tier can seat it. The global
                // budget still caps the total.
                layer_budget = std::max(per_layer, hi - lo);
            }

            std::vector<uint8_t> slot_used((size_t) std::max<int64_t>(0, hi - lo), 0);
            for (int32_t e = 0; e < (int32_t) n_expert_; ++e) {
                if (r[e] != sc::kNotResident) {
                    held.emplace_back((int64_t) c[e], e);
                    expert_taken[(size_t) e] = 1;
                    if (r[e] >= lo && r[e] < hi) slot_used[(size_t) (r[e] - lo)] = 1;
                } else if (c[e] > 0) {
                    want.emplace_back((int64_t) c[e], e);
                }
            }
            for (int64_t s = lo; s < hi; ++s)
                if (!slot_used[(size_t) (s - lo)])
                    empty_slots.push_back((int32_t) s);
        }

        const bool has_fb = !fb_per_layer.empty() && !fb_per_layer[(size_t) L].empty();
        if (want.empty() && empty_slots.empty() && !has_fb) continue;
        const size_t lbase = (size_t) L * (size_t) n_expert_;
        if (cfg_.lru_victim)
            std::sort(want.begin(), want.end(), [&](const std::pair<int64_t, int32_t>& a,
                                                    const std::pair<int64_t, int32_t>& b) {
                if (a.first != b.first) return a.first > b.first;
                return last_[lbase + (size_t) a.second] > last_[lbase + (size_t) b.second];
            });
        else
            std::sort(want.begin(), want.end(), std::greater<std::pair<int64_t, int32_t>>());
        size_t wi = 0, ei = 0;
        while (ei < empty_slots.size() && wi < want.size() && layer_budget > 0) {
            const int32_t inc = want[wi++].second;
            plan.push_back({(int32_t) L, -1, inc, empty_slots[ei++]});
            expert_taken[(size_t) inc] = 1;
            --layer_budget;
            --budget;
        }
        if (ei < empty_slots.size() && layer_budget > 0 && !fb_per_layer.empty()) {
            for (int32_t inc : fb_per_layer[(size_t) L]) {
                if (ei >= empty_slots.size() || layer_budget <= 0) break;
                if (expert_taken[(size_t) inc]) continue;
                plan.push_back({(int32_t) L, -1, inc, empty_slots[ei++]});
                expert_taken[(size_t) inc] = 1;
                --layer_budget;
                --budget;
            }
        }
        if (wi >= want.size() || held.empty() || layer_budget <= 0) continue;
        if (cfg_.lru_victim)
            // Oldest sighting first: the header's own trace prices a perfect per-layer LRU at 84.6% on 1,824
            // slots and 93.0% on 3,936, which is the ranking this policy sits 25 points under.  The count stays
            // the tiebreak, so a holder that is stale but still hot is taken only after one that is stale and
            // cold, and the §328 A2b band below still refuses a swap the traffic does not decisively favour.
            std::sort(held.begin(), held.end(), [&](const std::pair<int64_t, int32_t>& a,
                                                    const std::pair<int64_t, int32_t>& b) {
                if (last_[lbase + (size_t) a.second] != last_[lbase + (size_t) b.second])
                    return last_[lbase + (size_t) a.second] < last_[lbase + (size_t) b.second];
                return a.first < b.first;
            });
        else
            std::sort(held.begin(), held.end());
        size_t vi = 0;
        for (; wi < want.size(); ++wi) {
            const auto& w = want[wi];
            if (layer_budget <= 0) break;
            // §328 A2b: take a slot only when the candidate is DECISIVELY hotter than the coolest holder.  The
            // band scales with the holder's own count (a count-2 holder needs a count-3 candidate at shift=1,
            // a count-20 holder needs 30), because the counts are a decayed sample of a few hundred routed
            // entries per layer per epoch and adjacent counts are the same temperature.  shift=30 collapses
            // the band to one count, which is the pre-A2b rule.
            while (vi < held.size() &&
                   held[vi].first + std::max<uint32_t>(1u, (uint32_t) (held[vi].first >> cfg_.swap_margin_shift)) > w.first) ++vi;   // M6-Win: explicit (uint32_t) - the count is non-negative and fits (MSVC C4244)
            if (vi >= held.size()) break;
            const int32_t victim = held[vi].second;
            const int32_t slot = r[victim];
            plan.push_back({(int32_t) L, victim, w.second, slot});
            held[vi] = {w.first, w.second};      // the slot now holds the incoming pair
            ++vi;
            --layer_budget;
            --budget;
        }
    }
    st_.decide_ns += ns_since(t_dec);
    // §331c: the plan must be internally consistent before a single byte moves.  A Swap that names a victim the
    // cache does not believe owns that slot would take the slot out from under a third expert, so the residency
    // table ends up naming more experts than there are slots and the tier's fill is fiction.  The shipped
    // per-layer plan cannot produce one (its victim and slot come from the same per-layer held table); the global
    // planner is filtered here so the class is impossible rather than merely unlikely.  A dropped swap is
    // counted on the pass line, never hidden.
    if (!plan.empty()) {
        size_t keep = 0;
        for (size_t i = 0; i < plan.size(); ++i) {
            const Swap& sw = plan[i];
            if (sw.victim >= 0 && cache.slot_of(sw.layer, sw.victim) != sw.slot) { ++st_.plan_rejects; continue; }
            if (keep != i) plan[keep] = sw;
            ++keep;
        }
        plan.resize(keep);
    }
    if (plan.empty()) {
        for (auto& v : count_w_) v >>= cfg_.decay_shift;
        for (auto& v : count_b_) v >>= cfg_.decay_shift;
        st_.mass_window >>= cfg_.decay_shift;
        st_.mass_bulk >>= cfg_.decay_shift;
        return true;
    }

    // Pass 2: warm the host pages first.  The arena is one mmap of the pack; a pair this epoch never touched
    // faults during its copy, and a fault inside a queued copy is the one thing that would put the swap on the
    // token path's critical line.  advise_pairs is the same block-warm the startup fill uses.
    // §406(b): only pairs the source does NOT already pin need warming - a MADV_WILLNEED on a page that is
    // already resident and pinned is pure syscall tax (189,156 of them per board on the hot experts) and it
    // re-inflates the file-cache footprint behind the complement.  An empty list skips the call entirely.
    advise.reserve(plan.size());
    bool any_unpinned = false;
    for (const auto& s : plan) {
        if (src.pinned(s.layer, s.incoming)) continue;
        any_unpinned = true;
        advise.emplace_back(s.layer, s.incoming);
    }
    auto t_warm = std::chrono::steady_clock::now();
    if (!advise.empty()) src.advise_pairs(advise.data(), (int64_t) advise.size());
    st_.warm_ns += ns_since(t_warm);

    // §336-C2 (3): the async arm.  The copies ride the residency service's own stream, gated behind the event
    // the window recorded after its LAST layer, so the serve's stream sync no longer waits for them and the
    // H2D overlaps the LM head, the sampling and the next window's front.  Two conditions keep it honest: at
    // most one batch may be in flight (the eviction below is only safe while nothing else retargets slots), and
    // this must not be a transition refill - break_epoch seats hundreds of pairs at once and the tier restore's
    // publish is what the first decode window reads.  Either way the shipped publish runs, byte-identical.
    const bool amode = async_copy_ != nullptr && !sync_hole_refill && pending_.empty();
    if (amode &&
        cudaStreamWaitEvent(static_cast<cudaStream_t>(async_copy_),
                            static_cast<cudaEvent_t>(async_ev_start_), 0) != cudaSuccess) {
        err = "residency epoch async: the copy stream could not wait on the window's event";
        return false;
    }
    // For large bulk refills (>= 64 blobs, e.g. prompt->decode tier restore after bulk prime), stage through a
    // tiny pinned double-buffer so PCIe runs at pinned DMA bandwidth instead of pageable bounce-buffer speed.
    // §336-C2 (3): the async arm never stages.  The staging ring's reuse needs an event wait on the stream the
    // copy ran on, and a host wait inside finish_window is exactly what this arm exists to remove; the copies
    // go straight from the arena's host pages, which is the shipped small-plan path (the driver pipelines its
    // own bounce buffer for a pageable H2D, and §335 measured the pinned ring to be net-negative below the
    // bulk-refill sizes anyway).
    bool use_pin = plan.size() >= 64 && lay.max_blob > 0;
    // §335-P2B(b): with HG_RES_DIRECT the epoch DMAs pinned source ranges straight into the slot and stages
    // only the unpinned remainder, through a deeper ring.  A failed deep-ring allocation leaves the shipped path.
    bool deep = false;
    bool amode_pin = false;
    if (use_pin && !amode && res_direct_on()) deep = alloc_res_stage((size_t) lay.max_blob, err);
    // §406(c): the async arm stages too.  Feeding pageable stage_buf_ to cudaMemcpyAsync forces the driver's
    // synchronous bounce (issue 2,736.6 ms vs 632.3), so the async arm gets its own lazily allocated pinned
    // staging ring (32 slots x max_blob ~ 70 MiB; an arena plan has no unpinned pair and allocates 0 B).  The
    // ring's slots are reused only under the in-loop event sync below; across epochs the prior batch's done
    // event is retired once, before the first write into a slot that batch read.
    if (use_pin && amode && any_unpinned) {
        if (res_amode_pending_) {
            cudaEventSynchronize(static_cast<cudaEvent_t>(async_ev_done_));
            res_amode_pending_ = false;
        }
        amode_pin = alloc_res_stage_n((size_t) lay.max_blob, 32, err);
    }
    if (use_pin && !amode && !deep && (pin_buf_[0] == nullptr || pin_bytes_ < lay.max_blob)) {
        free_staging();
        bool pok = true;
        for (int i = 0; i < 2; ++i) {
            cudaEvent_t ev = nullptr;
            if (cudaHostAlloc((void**) &pin_buf_[i], lay.max_blob, cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                pok = false;
                if (ev) cudaEventDestroy(ev);
                break;
            }
            pin_ev_[i] = ev;
        }
        if (pok) pin_bytes_ = lay.max_blob;
        else { free_staging(); (void) cudaGetLastError(); use_pin = false; }
    }

    // Pass 3: copy on the window stream, then publish.  The order matters: the residency table must not name a
    // slot whose bytes have not been queued yet, and the driver orders the copy ahead of the next window's
    // grouped launch because both sit on this stream.
    cudaStream_t cu_s = static_cast<cudaStream_t>(stream);
    int64_t staged = 0;
    const bool ring_deep = deep || amode_pin;   // which pinned ring the staging copies land in
    for (const auto& s : plan) {
        auto t_stage = std::chrono::steady_clock::now();
        const int64_t nb = (int64_t) lay.blob_bytes(s.layer);
        const uint8_t* copy_src = nullptr;
        const bool direct = deep && src.pinned(s.layer, s.incoming);
        // The async arm already DMAs a pinned source range in place (no driver bounce); it needs the ring
        // only for the unpinned remainder.
        const bool apin_ok = amode && !direct && src.pinned(s.layer, s.incoming);
        const int depth = ring_deep ? res_stage_slots_ : 2;
        const int h = use_pin ? (int) (staged % depth) : 0;
        cudaEvent_t stage_ev = nullptr;
        // §335-P2B(b): a pinned source range needs no staging at all - the DMA reads it where it lies.  The rest
        // keep the memcpy, into a ring 8 deep instead of 2 so eight copies are in flight, not two.
        // §406(c): an unpinned blob is copied straight into the pinned ring slot via blob_parts() - going
        // through blob_stable() first was a double copy (its pageable stage_buf_ took three memcpys of its own).
        // blob_parts() reports 0 for sources it cannot slice (a RAM-copy complement hit, unbuffered reads, an
        // exchange override, the I/O prefetch, a closed mapping); those keep the shipped blob_stable() route.
        if (use_pin && !direct && !apin_ok) {
            stage_ev = static_cast<cudaEvent_t>(ring_deep ? res_stage_ev_[h] : pin_ev_[h]);
            if (staged >= depth) {
                st_.stage_ns += ns_since(t_stage);
                auto t_sync = std::chrono::steady_clock::now();
                if (cudaEventSynchronize(stage_ev) != cudaSuccess) {
                    err = "residency epoch: pinned staging event failed";
                    return false;
                }
                st_.sync_ns += ns_since(t_sync);
                t_stage = std::chrono::steady_clock::now();
            }
            uint8_t* dst = ring_deep ? res_stage_[h] : pin_buf_[h];
            sc::BlobPart parts[3];
            const int np = src.blob_parts(s.layer, s.incoming, parts);
            if (np > 0) {
                for (int i = 0; i < np; ++i) std::memcpy(dst + parts[i].at, parts[i].p, (size_t) parts[i].n);
            } else {
                const uint8_t* b = src.blob_stable(s.layer, s.incoming);
                if (b == nullptr) { ++st_.refused_no_source; st_.stage_ns += ns_since(t_stage); continue; }
                std::memcpy(dst, b, (size_t) nb);
            }
            copy_src = dst;
        } else {
            const uint8_t* b = src.blob_stable(s.layer, s.incoming);
            if (b == nullptr) { ++st_.refused_no_source; st_.stage_ns += ns_since(t_stage); continue; }
            copy_src = b;
        }
        st_.stage_ns += ns_since(t_stage);
        auto t_issue = std::chrono::steady_clock::now();
        // §336-C2 (3): in the async arm the copy rides the residency stream (already ordered behind the
        // window's last-layer event); otherwise it rides the window's stream exactly as before.
        if (!cache.fill_slot(s.slot, copy_src, amode ? async_copy_ : stream, err, nb)) {
            err = "residency epoch: slot " + std::to_string(s.slot) + ": " + err;
            return false;
        }
        if (direct) {
            // #1237: the queued copy reads a buffer this source handed out; it is not recycled under it.  The
            // note names the stream the copy was queued on, which in the async arm is the residency stream, not
            // the window's.
            src.note_async_read(copy_src, amode ? async_copy_ : stream);
            ++res_direct_n_;
        } else if (use_pin && !apin_ok) {
            // §406(c): the staging event watches the stream the copy actually ran on - in the async arm that
            // is the residency stream, not the window's (the in-loop reuse sync below waits on this event).
            cudaEventRecord(stage_ev, amode ? static_cast<cudaStream_t>(async_copy_) : cu_s);
            ++staged;
            if (ring_deep) ++res_staged_n_;
        }
        int32_t* r = &res[(size_t) s.layer * (size_t) n_expert_];
        if (amode) {
            // Evict now, publish later.  The victim leaves the hook's table at issue time, so the NEXT window
            // cannot name the slot this copy is rewriting; the incoming pair is not published until the copy
            // event retires, so no window can read half-written bytes.  ExpertCache's own table moves at
            // publish, in the same order the shipped path uses it (replace for a swap, assign_slot for a seat).
            if (s.victim >= 0) r[s.victim] = sc::kNotResident;
            pending_.push_back({s.layer, s.victim, s.incoming, s.slot, nb});
        } else {
            if (s.victim >= 0) {
                cache.replace(s.layer, s.victim, s.incoming);
                r[s.victim] = sc::kNotResident;
            } else {
                cache.assign_slot(s.layer, s.incoming, s.slot);
            }
            r[s.incoming] = s.slot;
        }
        // §331 integrity: sample a few published slots per epoch and re-read them at the next boundary, so the
        // claim tested is "the bytes in VRAM are the arena bytes of the expert the table names", not "a copy ran".
        // The async arm defers the sample to publish (a read-back of a copy still in flight is not a test).
        if (!amode && cfg_.verify_per_epoch > 0 && verify_sample_ && verify_taken_ < cfg_.verify_per_epoch) {
            verify_pending_.push_back({s.layer, s.incoming, s.slot, nb});
            verify_stream_ = stream;
            ++verify_taken_;
        }
        st_.issue_ns += ns_since(t_issue);
        // §331e: seating (victim < 0, a hole filled) and eviction (a resident displaced) are different acts with
        // different costs; one churn number cannot say which half a policy spent.  Split at the publish site, where
        // the distinction is already in the Swap.
        if (s.victim < 0) { ++st_.seat_swaps; st_.seat_bytes += nb; }
        else { ++st_.evict_swaps; st_.evict_bytes += nb; }
        ++st_.swaps;
        ++st_.last_epoch_swaps;
        st_.copy_bytes += nb;
    }
    if (amode) {
        // One event closes the batch: everything the copy stream was told to do sits behind it.  The next
        // begin_window polls it (commit_async) and publishes with ZERO host wait; drain_async waits on it.
        if (cudaEventRecord(static_cast<cudaEvent_t>(async_ev_done_),
                            static_cast<cudaStream_t>(async_copy_)) != cudaSuccess) {
            err = "residency epoch async: the copy-stream event failed to record";
            return false;
        }
        async_compute_ = stream;   // the verify sampler reads back against this stream (expert_cache.hpp:239-244)
        st_.async_pending_swaps = (int64_t) pending_.size();
        // §406(c): the async arm does NOT host-wait its staging ring at epoch end (that wait is exactly what
        // this arm exists to remove); the next staging epoch retires this batch's event once, before writing
        // into a ring slot that batch read.
        if (amode_pin && staged > 0) res_amode_pending_ = true;
    }
    if (use_pin && !amode && staged > 0) {
        // Ensure the last two pinned buffers have finished DMA before returning (caller may call again immediately).
        // §335-P2B(b): a deep ring has that many slots in flight, and only the ones this epoch actually wrote carry
        // an event.  With every blob direct there is nothing to wait on: the copies sit on the caller's stream and
        // the source pointers are stable for the source's lifetime.
        const int wait_n = deep ? (int) std::min<int64_t>(staged, res_stage_slots_) : (staged >= 2 ? 2 : 1);
        auto t_sync = std::chrono::steady_clock::now();
        for (int i = 0; i < wait_n; ++i)
            cudaEventSynchronize(static_cast<cudaEvent_t>(deep ? res_stage_ev_[i] : pin_ev_[i]));
        st_.sync_ns += ns_since(t_sync);
    }
    if (deep) {
        // Gate evidence, flag-gated so the shipped log stays byte-identical: how the epoch's copies were sourced.
        std::fprintf(stderr, "v2 res refill (§335-P2B): plan %zu blobs, direct DMA %lld, staged %lld, ring %d x %zu B\n",
                     plan.size(), (long long) res_direct_n_, (long long) res_staged_n_,
                     res_stage_slots_, res_stage_bytes_);
        res_direct_n_ = res_staged_n_ = 0;
    }

    for (auto& v : count_w_) v >>= cfg_.decay_shift;
    for (auto& v : count_b_) v >>= cfg_.decay_shift;
    st_.mass_window >>= cfg_.decay_shift;
    st_.mass_bulk >>= cfg_.decay_shift;
    return true;
}

// ---------------------------------------------------------------- §336-C2 (3): the async publish
//
// WHY THE COPIES LEAVE THE WINDOW'S STREAM.  The shipped epoch pass queues its H2D on the window's own stream:
// that is what orders a slot's rewrite after its last read, and it costs nothing in correctness.  It costs
// decode time in throughput, because the serve loop's `cudaStreamSynchronize(E.ex.stream())` after
// finish_window drains the whole queue - the LM head, the logits copy-out, AND every residency byte the epoch
// queued.  §330 P0 timed the pass by phase and §329 P2 put ~11 ms of every T=1 window outside every
// instrumented span; this arm moves that term off the token path's critical line.
//
// What replaces the stream ordering is an event and an eviction:
//   * `ev_start` is recorded on the compute stream at the top of finish_window - after the last layer's
//     kernels, before the LM head - and the copy stream waits on it, so no copy can start while a kernel is
//     still READING the victim's slot.
//   * the victim leaves the hook's residency table at issue time, so the next window cannot name that slot, and
//     the incoming pair is not in the table until its bytes are provably in place.  The table is what the pool
//     plans against (`disp_.host_res`), so the eviction is the whole safety argument on the read side.
// The publish itself is a host-side table write, so it can wait for the copies to retire without costing a
// kernel launch: `commit_async` polls at the next window's front and publishes if the event retired (zero
// wait), or leaves the pairs as misses for one more window (the deferred census).

bool ResidencyService::epoch_window_end_async(sc::ExpertCache& cache, sc::ExpertSource& src,
                                              std::vector<int32_t>& res, void* compute_stream,
                                              void* copy_stream, void* ev_start, void* ev_done,
                                              std::string& err,
                                              const std::vector<std::pair<int32_t, int32_t>>* fallback_ranking) {
    if (copy_stream == nullptr || ev_start == nullptr || ev_done == nullptr)
        return epoch_window_end(cache, src, res, compute_stream, err, fallback_ranking);
    async_copy_ = copy_stream;
    async_ev_start_ = ev_start;
    async_ev_done_ = ev_done;
    const bool ok = epoch_window_end(cache, src, res, compute_stream, err, fallback_ranking);
    // The arm is off for the next call.  async_ev_done_ and async_compute_ stay armed: they belong to the
    // batch this call may have left in flight, and commit/drain/verify need them until it publishes.
    async_copy_ = nullptr;
    async_ev_start_ = nullptr;
    if (!ok && !pending_.empty()) {
        // A copy failed mid-batch: the slots it was rewriting are not trustworthy and no event was recorded,
        // so drop the batch rather than publish pairs whose bytes may be partial.  The victims are already out
        // of the table, which is the safe direction (they read as misses, never as half-written hits).
        pending_.clear();
        st_.async_pending_swaps = 0;
    }
    return ok;
}

void ResidencyService::publish_pending(sc::ExpertCache& cache, std::vector<int32_t>& res) {
    for (const auto& p : pending_) {
        int32_t* r = &res[(size_t) p.layer * (size_t) n_expert_];
        if (p.victim >= 0) cache.replace(p.layer, p.victim, p.incoming);
        else cache.assign_slot(p.layer, p.incoming, p.slot);
        r[p.incoming] = p.slot;
        // §331 integrity, deferred half: the read-back now tests bytes that are provably in the slot.
        if (cfg_.verify_per_epoch > 0 && verify_sample_ && verify_taken_ < cfg_.verify_per_epoch) {
            verify_pending_.push_back({p.layer, p.incoming, p.slot, p.bytes});
            verify_stream_ = async_compute_;
            ++verify_taken_;
        }
    }
    pending_.clear();
    st_.async_pending_swaps = 0;
}

bool ResidencyService::commit_async(sc::ExpertCache& cache, std::vector<int32_t>& res) {
    if (pending_.empty() || async_ev_done_ == nullptr) return false;
    const cudaError_t q = cudaEventQuery(static_cast<cudaEvent_t>(async_ev_done_));
    if (q != cudaSuccess) {
        // cudaErrorNotReady is the expected answer for a batch still moving bytes: publish nothing, wait for
        // nothing, and let the pairs read as misses this window.  Any other error is left to drain_async,
        // which reports it on a stream sync instead of guessing.
        ++st_.async_deferred;
        return false;
    }
    publish_pending(cache, res);
    ++st_.async_commits;
    return true;
}

bool ResidencyService::drain_async(sc::ExpertCache& cache, std::vector<int32_t>& res, std::string& err) {
    if (pending_.empty()) return true;
    if (async_ev_done_ == nullptr) { pending_.clear(); st_.async_pending_swaps = 0; return true; }
    const cudaError_t e = cudaEventSynchronize(static_cast<cudaEvent_t>(async_ev_done_));
    if (e != cudaSuccess) {
        err = std::string("residency async drain: the copy event failed: ") + cudaGetErrorString(e);
        return false;
    }
    publish_pending(cache, res);
    ++st_.async_commits;
    return true;
}

// §336-C2 (3): the tier shrank (or was released).  This scrubs ONLY the async batch - the copies already
// landed (every tier move waits for the device before it unmaps), but a publish still pending would name a
// slot that no longer exists.  It is deliberately NOT a residency-table scrub: the shipped tier-move sites own
// the hook's mirror (bulk_prefill.cpp:466/470 and :1178/1182 scrub the cache and, in the keep-0 branch, the
// mirror), and scrubbing `res` here as well changed the shipped path with every switch OFF - parity clause
// (a) caught it, the all-off expert census moved 6102/5469 -> 5623/4972 and the token stream with it.
void ResidencyService::invalidate_at_or_above(int64_t slot) {
    if (pending_.empty()) return;   // the shipped synchronous publish has nothing in flight
    size_t w = 0;
    for (size_t i = 0; i < pending_.size(); ++i)
        if (pending_[i].slot < slot) pending_[w++] = pending_[i];
    pending_.resize(w);
    st_.async_pending_swaps = (int64_t) pending_.size();
}

// ---------------------------------------------------------------- §331c: the GLOBAL tier
//
// ONE POOL, PLACED BY SIZE CLASS.  §316 turned per-layer admission on because a global cursor handed a
// layer-28 pair a slot sized for layer 0 and the copy spilled into the neighbour (model_core.cpp:239-242) -
// the pack's blobs run 1,305,600 to 2,329,600 bytes, so a slot is only safe for a blob it physically fits.
// The 331h-b pair measured the price of that workaround: a fixed 79-slot range starves layers 42-47 to
// 24.38% (floor 15.0), and the arm that borrowed slots across layers without a size-class rule drove them to
// 0.23%.  The frozen reference reaches 82.4-94.3% at C1 on 2,344 slots with 15,151 swaps because its pool is
// global: demand decides how many slots a layer holds.  So keep the pool global and put the SIZE check where
// the range used to be - `slot_room(slot) >= blob_bytes(layer)`, enforced at every placement in this function.
//
// Two rules keep the failure modes of §331h out of the global form:
//   * BEST FIT, not first fit.  A candidate takes the SMALLEST free slot that fits it, so the big classes stay
//     free for the layers that need them.  A `std::map` keyed by arena room gives that with lower_bound, and
//     the same lower_bound IS the size check: no entry at or above the blob means no slot can hold it.
//   * A per-layer cap at the layer's own size-class count (never below budget/n_layers).  331h-hit raised the
//     transition cap to the whole pool and layer 0 seated its entire want list before layer 8, ending at
//     resident == live with a 22.18% hit; the floor law from 331h-b is what stops that, and in the global form
//     the floor is the layer's class census rather than a range width.
bool ResidencyService::plan_global(sc::ExpertCache& cache, std::vector<int32_t>& res,
                                   const std::vector<uint32_t>& cnt,
                                   const std::vector<std::pair<int32_t, int32_t>>* fallback_ranking,
                                   int64_t budget, std::vector<Swap>& plan, bool seat_only) {
    const int64_t live = cache.slots();
    if (live <= 0 || budget <= 0) return true;
    const auto& lay = strata::kernels::cpu::expert_layout();
    // §331c: the profile prior is seeded once, from the ranking the caller already carries, and then lives for
    // the rest of the run - including across every tier restore, which is the point.
    if (cfg_.profile_prior > 0 && prior_.empty() && fallback_ranking && !fallback_ranking->empty())
        seed_prior(*fallback_ranking);

    // 1. Slot census.  A slot is free when NO residency entry names it anywhere: in the global form there is no
    //    "another layer's range" to ask about, so this bitmap is the whole truth about slot use (after the boot
    //    fill the epoch pass is the only writer).  Index the free ones by arena room, ascending.
    std::vector<uint8_t> used((size_t) live, 0);
    for (int64_t L = 0; L < n_layers_; ++L) {
        const int32_t* r = &res[(size_t) L * (size_t) n_expert_];
        for (int32_t e = 0; e < (int32_t) n_expert_; ++e)
            if (r[e] != sc::kNotResident && r[e] >= 0 && r[e] < live) used[(size_t) r[e]] = 1;
    }
    std::map<int64_t, std::vector<int32_t>> free_by_room;   // arena room -> the free slots of that class
    std::map<int64_t, int64_t> total_by_room;               // arena room -> how many slots the tier has
    for (int32_t s = 0; s < (int32_t) live; ++s) {
        const int64_t room = (int64_t) cache.slot_room(s);
        ++total_by_room[room];
        if (!used[(size_t) s]) free_by_room[room].push_back(s);
    }
    if (seat_only && free_by_room.empty()) return true;
    // A layer's own claim on the pool: how many slots in the WHOLE tier are sized for it (the smallest class
    // that fits its blob).  This replaces `hi - lo` from the per-layer pass, and it is the cap that keeps the
    // global form from repeating 331h-hit's starvation: a 1,305,600-byte layer could physically use every slot
    // in the tier, but it may never hold more than its own class has, which leaves the big classes to the layers
    // that need them.  This pack's classes: 1,305,600 x632, 1,408,000 x474, 1,510,400 x474, 1,715,200 x237,
    // 1,766,400 x79, 1,868,800 x869, 1,971,200 x316, 2,176,000 x237, 2,329,600 x474 (3,792 slots, 6,314 MiB).
    std::vector<int64_t> own_class((size_t) n_layers_, 0);
    for (int64_t L = 0; L < n_layers_; ++L) {
        const auto it = total_by_room.lower_bound((int64_t) lay.blob_bytes(L));
        own_class[(size_t) L] = it == total_by_room.end() ? 0 : it->second;
    }
    // Best fit: the SMALLEST class that can hold the blob, and if that class is drained, the next one up.  A
    // small blob landing in a big class is legal (the size test passed) but it is the last resort, because the
    // bytes it wastes are bytes a big-blob layer can never use again.
    auto take_slot = [&](int64_t need) -> int32_t {
        for (auto it = free_by_room.lower_bound(need); it != free_by_room.end(); ++it) {
            std::vector<int32_t>& v = it->second;
            while (!v.empty()) {
                const int32_t s = v.back();
                v.pop_back();
                if (!used[(size_t) s]) { used[(size_t) s] = 1; return s; }   // skip one claimed this pass
            }
        }
        return -1;
    };

    // 2. Candidates, ranked globally: every non-resident pair with a score.  With the prior armed the score is
    //    observed + standing claim, so a restore seats the hot global distribution instead of re-learning it
    //    from the thin census that survives a tier release.
    struct Cand { uint64_t score; uint32_t observed; int32_t layer, expert; uint32_t stamp; };
    std::vector<Cand> cands;
    // The prior lives in score_'s 1024-per-sighting fixed point, so it is only comparable when the EWMA ranking
    // is armed.  Against the raw epoch histogram (counts of 1..N) a 49,152 claim would be a units error, and the
    // shipped path must stay byte-identical anyway.
    const bool use_prior = cfg_.profile_prior > 0 && cfg_.ewma_permille > 0 && !prior_.empty();
    for (int64_t L = 0; L < n_layers_; ++L) {
        const uint32_t* c = &cnt[(size_t) L * (size_t) n_expert_];
        const int32_t* r = &res[(size_t) L * (size_t) n_expert_];
        const uint32_t* p = use_prior ? &prior_[(size_t) L * (size_t) n_expert_] : nullptr;
        for (int32_t e = 0; e < (int32_t) n_expert_; ++e) {
            if (r[e] != sc::kNotResident) continue;
            const uint64_t scv = (uint64_t) c[e] + (p ? (uint64_t) p[e] : 0ull);
            if (scv == 0) continue;
            const uint32_t stamp = adaptive_ ? last_[(size_t) L * (size_t) n_expert_ + (size_t) e] : 0u;
            cands.push_back({scv, c[e], (int32_t) L, e, stamp});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.stamp != b.stamp) return a.stamp > b.stamp;      // recency breaks a tie, as the LRU lever does
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });

    // 3. Seat into free slots, best-fit and size-checked, under one global budget with a per-layer cap.
    //    Seating order is BIGGEST BLOB FIRST, then score: a layer-0 pair that takes a class-47 slot costs layer
    //    47 a slot it physically cannot replace, so the pairs with the fewest legal slots choose first.  331h's
    //    cover arm failed in exactly this way - it offered slots in pool order, small blobs ate the big classes,
    //    and layers 33-41 finished at 0.14% hit.
    const int64_t per_layer = std::max<int64_t>(1, budget / n_layers_);
    auto layer_cap_share = [&](int64_t L) -> int64_t {
        if (!non_uniform_visits_) return per_layer;
        return std::max<int64_t>(1, (budget * visit_weights_[(size_t) L]) / std::max<int64_t>(1, total_visits_));
    };
    std::vector<int64_t> taken((size_t) n_layers_, 0);
    std::vector<uint8_t> planned((size_t) n_layers_ * (size_t) n_expert_, 0);
    std::vector<size_t> seat_order(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) seat_order[i] = i;
    std::sort(seat_order.begin(), seat_order.end(), [&](size_t a, size_t b) {
        const int64_t ba = (int64_t) lay.blob_bytes(cands[a].layer);
        const int64_t bb = (int64_t) lay.blob_bytes(cands[b].layer);
        if (ba != bb) return ba > bb;
        if (cands[a].score != cands[b].score) return cands[a].score > cands[b].score;
        if (non_uniform_visits_) {
            const int64_t wa = visit_weights_[(size_t) cands[a].layer];
            const int64_t wb = visit_weights_[(size_t) cands[b].layer];
            if (wa != wb) return wa > wb;
        }
        return cands[a].stamp > cands[b].stamp;
    });
    for (size_t k = 0; k < seat_order.size() && budget > 0; ++k) {
        const Cand& cd = cands[seat_order[k]];
        const int64_t cap = std::max(layer_cap_share(cd.layer), own_class[(size_t) cd.layer]);
        if (taken[(size_t) cd.layer] >= cap) continue;
        const int64_t need = (int64_t) lay.blob_bytes(cd.layer);
        const int32_t slot = take_slot(need);                  // best-fit, and the size check itself
        if (slot < 0) continue;                                // no class in this tier can hold that blob
        plan.push_back({cd.layer, -1, cd.expert, slot});
        planned[(size_t) cd.layer * (size_t) n_expert_ + (size_t) cd.expert] = 1;
        ++taken[(size_t) cd.layer];
        --budget;
    }
    // 3b. The profile's own order for whatever is still empty (the shipped leftover law, now global): with the
    //     prior armed every profile pair is already a candidate, so this only runs when the prior is off.
    if (budget > 0 && fallback_ranking) {
        std::vector<std::pair<int32_t, int32_t>> weighted_fb;
        const std::vector<std::pair<int32_t, int32_t>>* fb_use = fallback_ranking;
        if (non_uniform_visits_) {
            weighted_fb = *fallback_ranking;
            std::stable_sort(weighted_fb.begin(), weighted_fb.end(),
                             [&](const std::pair<int32_t, int32_t>& a, const std::pair<int32_t, int32_t>& b) {
                                 const int64_t wa = (a.first >= 0 && a.first < n_layers_) ? visit_weights_[(size_t) a.first] : 0;
                                 const int64_t wb = (b.first >= 0 && b.first < n_layers_) ? visit_weights_[(size_t) b.first] : 0;
                                 return wa > wb;
                             });
            fb_use = &weighted_fb;
        }
        for (const auto& pr : *fb_use) {
            if (budget <= 0) break;
            if (pr.first < 0 || pr.first >= n_layers_ || pr.second < 0 || pr.second >= n_expert_) continue;
            const size_t at = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
            if (res[at] != sc::kNotResident || planned[at]) continue;
            const int64_t cap = std::max(layer_cap_share(pr.first), own_class[(size_t) pr.first]);
            if (taken[(size_t) pr.first] >= cap) continue;
            const int64_t need = (int64_t) lay.blob_bytes(pr.first);
            const int32_t slot = take_slot(need);
            if (slot < 0) continue;
            plan.push_back({pr.first, -1, pr.second, slot});
            planned[at] = 1;
            ++taken[(size_t) pr.first];
            --budget;
        }
    }

    // §331e: seating, and nothing else.  This is the ONLY code on the v2 path that puts a pair into an empty live
    // slot: the tier is released and restored 20 times a board, and the restore's refill re-seats only the experts
    // the residency table already names.  §331d armed the law INSTEAD of this planner and so deleted the seating
    // half - residents then decayed 1,791 -> 756 across the restores, census hit fell 63.55 -> 19.03, and every
    // layer that reached zero residents froze for good, because a same-layer swap law with no victim can never
    // seat there.  The law keeps the eviction ranking; the holes are filled here.
    if (seat_only) return true;

    // 4. Eviction: a non-resident candidate takes the slot of the COLDEST SIZE-COMPATIBLE resident it beats by
    //    the §328 A2b band.  "Size-compatible" is the whole point of the global form - its slot's arena room must
    //    fit the incoming blob, which is the check §316's partition was standing in for.  The prior is NOT in
    //    this comparison: it claims free capacity, it does not protect a slot against traffic, so an idle holder
    //    with a big profile rank is still evictable, and a hot candidate cannot outvote a resident that is
    //    actually being routed.
    //
    //    THE VICTIM MUST BELONG TO THE CANDIDATE'S OWN LAYER, and this is a surface limit, not a policy choice.
    //    The publish path below (pass 3) carries ONE layer per Swap: `cache.replace(s.layer, s.victim,
    //    s.incoming)` transfers the slot inside that layer.  A cross-layer entry therefore seats (victim_layer,
    //    incoming_expert) - a pair nobody asked for - and orphans the entry that used to own the victim's old
    //    slot, so the residency table ends up naming more experts than there are slots.  The first §331c board
    //    measured exactly that: `3340/3792 live slots, 9959 resident`, census flat at 56.42% and churn up.
    //    A cross-layer move needs an ExpertCache unseat primitive (clear one residency entry and decrement the
    //    admission counter), which lives in engine/src/core/ - outside §331c's declared surface.  So the global
    //    form here is global for CAPACITY (free slots are placed anywhere in the tier, by size class, under the
    //    class census cap, ranked by demand + prior) and same-layer for STEALING.
    struct Held { uint32_t score; uint32_t stamp; int32_t at; };   // at = layer * n_expert + expert
    std::map<int32_t, std::map<int64_t, std::vector<Held>>> held;  // layer -> size class -> its residents
    for (int64_t L = 0; L < n_layers_; ++L) {
        const uint32_t* c = &cnt[(size_t) L * (size_t) n_expert_];
        const int32_t* r = &res[(size_t) L * (size_t) n_expert_];
        std::map<int64_t, std::vector<Held>>& by_room = held[(int32_t) L];
        for (int32_t e = 0; e < (int32_t) n_expert_; ++e) {
            const int32_t slot = r[e];
            if (slot < 0 || slot >= live) continue;
            const size_t at = (size_t) L * (size_t) n_expert_ + (size_t) e;
            by_room[(int64_t) cache.slot_room(slot)].push_back(
                {c[e], adaptive_ ? last_[at] : 0u, (int32_t) at});
        }
    }
    const bool by_lru = cfg_.lru_victim && adaptive_;
    for (auto& layer_kv : held)
        for (auto& kv : layer_kv.second)
            std::sort(kv.second.begin(), kv.second.end(), [&](const Held& a, const Held& b) {
                if (by_lru && a.stamp != b.stamp) return a.stamp < b.stamp;   // oldest sighting first
                if (a.score != b.score) return a.score < b.score;             // coldest first
                return a.stamp < b.stamp;
            });
    std::map<int32_t, std::map<int64_t, size_t>> cursor;   // layer -> class -> next candidate victim
    std::vector<uint8_t> evicted((size_t) n_layers_ * (size_t) n_expert_, 0);
    auto next_victim = [&](int32_t layer, int64_t room) -> Held* {
        const auto lit = held.find(layer);
        if (lit == held.end()) return nullptr;
        const auto kv = lit->second.find(room);
        if (kv == lit->second.end()) return nullptr;
        std::vector<Held>& v = kv->second;
        size_t& i = cursor[layer][room];
        while (i < v.size() && evicted[(size_t) v[i].at]) ++i;
        return i < v.size() ? &v[i] : nullptr;
    };
    for (const Cand& cd : cands) {
        if (budget <= 0) break;
        const size_t at = (size_t) cd.layer * (size_t) n_expert_ + (size_t) cd.expert;
        if (planned[at]) continue;                                       // already seated this pass
        const int64_t cap = std::max(layer_cap_share(cd.layer), own_class[(size_t) cd.layer]);
        if (taken[(size_t) cd.layer] >= cap) continue;
        const int64_t need = (int64_t) lay.blob_bytes(cd.layer);
        // The coldest same-layer resident across every class that can physically hold this blob.  Classes are
        // keyed by arena room, so `lower_bound(need)` starts exactly where the compatible ones begin.
        int64_t best_room = -1;
        Held* best = nullptr;
        const auto lit = held.find(cd.layer);
        if (lit == held.end()) continue;                                 // this layer holds nothing
        for (auto it = lit->second.lower_bound(need); it != lit->second.end(); ++it) {
            Held* h = next_victim(cd.layer, it->first);
            if (h && (!best || (by_lru ? h->stamp < best->stamp : h->score < best->score))) {
                best = h;
                best_room = it->first;
            }
        }
        if (!best) continue;                                             // no compatible resident left
        if (best->score + std::max<uint32_t>(1u, best->score >> cfg_.swap_margin_shift) > cd.observed)
            continue;                                                    // its coldest holder still wins
        const int32_t victim_layer = (int32_t) (best->at / (uint32_t) n_expert_);
        const int32_t victim = (int32_t) (best->at % (uint32_t) n_expert_);
        const int32_t slot = res[(size_t) best->at];
        if (victim_layer != cd.layer) {          // the publish path is single-layer; never emit a cross-layer Swap
            evicted[(size_t) best->at] = 1;
            continue;
        }
        if (slot < 0 || slot >= live || (int64_t) cache.slot_room(slot) < need) {
            evicted[(size_t) best->at] = 1;   // defensive: never re-offer a slot that failed its size test
            continue;
        }
        plan.push_back({victim_layer, victim, cd.expert, slot});
        evicted[(size_t) best->at] = 1;
        ++cursor[cd.layer][best_room];
        planned[at] = 1;
        ++taken[(size_t) cd.layer];
        --budget;
    }
    return true;
}

/// §331d: the frozen comparator's adaptive-tier rule, transcribed from `generate.cpp:14366-14392` rather than
/// re-derived, because the Architect measured that exact rule on this model and this workload (85.6 / 83.7 / 76.2
/// percent of ALL routed entries at C1 Turns 2-4, 76.1 at C4) on 2,344 slots and 15,151 swaps, while §331c's
/// planner sat at 63.55 percent with 1,448 MORE slots.  The shape is: per layer, the candidates are the
/// non-resident pairs whose decayed usage reached `adapt_floor` (a single sighting never moves a 1.9 MB blob),
/// the victims are that layer's residents sorted coldest first, the i-th hottest candidate is paired with the
/// i-th coldest victim while `cand >= victim + adapt_gain`, and every layer's pairs are then sorted GLOBALLY by
/// gain and cut to the round cap.  Pairings stay inside their layer - which is also what the single-layer publish
/// path at the top of pass 3 requires, and what the §331c g1 VOID arm learned the hard way.  The slot is the
/// victim's own, so the swap is size-safe by the §316 spill law without a size-class lookup.
bool ResidencyService::plan_adapt_law(sc::ExpertCache& cache, std::vector<int32_t>& res,
                                      int64_t budget, std::vector<Swap>& plan,
                                      bool transition_refill,
                                      const std::vector<uint8_t>* already_planned) {
    if (budget <= 0 || usage_.empty()) return true;
    if (cfg_.auto_cadence && !transition_refill) {
        const int64_t steady_cap = std::max<int64_t>(
            16, budget / (2 * (int64_t) std::max(1, active_concurrency_)));
        budget = std::min(budget, steady_cap);
    }
    // The comparator's tier is always full, so its rule has no empty-slot case.  A v2 tier can come up short after
    // a bulk release + restore, and this pass deliberately does NOT seat into a hole: seating is the transition
    // refill's job, and a hole filled by a floor-2.0 candidate would spend churn with no gain to price.  Count the
    // worst case instead, so an underfill shows up on the pass line instead of being inferred from the census.
    const int64_t empties = cache.slots() - cache.resident();
    if (empties > st_.law_empty_slots) st_.law_empty_slots = empties;

    struct Pair { float gain; int32_t layer, victim, incoming, slot; };
    std::vector<Pair> pairs;
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t L = 0; L < n_layers_; ++L) {
        const float* u = usage_.data() + (size_t) L * (size_t) n_expert_;
        const int32_t* r = res.data() + (size_t) L * (size_t) n_expert_;
        cand.clear();
        vict.clear();
        for (int32_t e = 0; e < n_expert_; ++e) {
            if (r[e] == sc::kNotResident) {
                if (already_planned && (*already_planned)[(size_t) L * (size_t) n_expert_ + (size_t) e]) continue;
                if (u[e] >= cfg_.adapt_floor) cand.emplace_back(u[e], e);
            }
            else vict.emplace_back(u[e], e);
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(),
                  [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            // generate.cpp:14387 - the round stops at the first pair that does not clear the margin.  The lists are
            // sorted, so every later pair is worse on both sides; `break`, not `continue`.
            const float req = (cfg_.auto_cadence && !transition_refill)
                ? (1.12f * vict[i].first + cfg_.adapt_gain)
                : (vict[i].first + cfg_.adapt_gain);
            if (cand[i].first < req) break;
            pairs.push_back({cand[i].first - vict[i].first, (int32_t) L, vict[i].second, cand[i].second,
                             r[vict[i].second]});
        }
    }
    st_.law_pairs += (int64_t) pairs.size();
    // generate.cpp:14391-14392 - one global gain ranking, then the cap.  Layers with real traffic win capacity from
    // layers with none; the cap drops the coldest pairs of the whole board, not a per-layer share.
    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) { return a.gain > b.gain; });
    const size_t take = std::min<size_t>(pairs.size(), (size_t) budget);
    st_.law_capped += (int64_t) (pairs.size() - take);
    for (size_t i = 0; i < take; ++i)
        plan.push_back({pairs[i].layer, pairs[i].victim, pairs[i].incoming, pairs[i].slot});
    return true;
}

bool ResidencyService::plan_twoscale_law(sc::ExpertCache& cache, std::vector<int32_t>& res,
                                         int64_t budget, bool transition_refill,
                                         std::vector<Swap>& plan,
                                         const std::vector<uint8_t>* already_planned) {
    if (budget <= 0 || fast_ewma_.empty() || slow_ewma_.empty()) return true;
    const int64_t empties = cache.slots() - cache.resident();
    if (empties > st_.law_empty_slots) st_.law_empty_slots = empties;

    int64_t swap_cap = budget;
    if (!transition_refill) {
        const int64_t c_div = (active_concurrency_ <= 1) ? 6 : (4 * (int64_t) active_concurrency_);
        const int64_t steady_cap = std::max<int64_t>(4, cfg_.max_swaps_per_epoch / c_div);
        swap_cap = std::min(budget, steady_cap);
    }

    struct Pair { float gain; int32_t layer, victim, incoming, slot; };
    std::vector<Pair> pairs;
    std::vector<std::pair<float, int32_t>> cand, vict;
    const float w_fast = cfg_.rerank_fast_weight;
    const float w_slow = 1.0f - w_fast;
    for (int64_t L = 0; L < n_layers_; ++L) {
        const float visit_w = non_uniform_visits_ ? (float) visit_weights_[(size_t) L] : 1.0f;
        const size_t base = (size_t) L * (size_t) n_expert_;
        const float* fe = fast_ewma_.data() + base;
        const float* se = slow_ewma_.data() + base;
        const int32_t* r = res.data() + base;
        cand.clear();
        vict.clear();
        for (int32_t e = 0; e < n_expert_; ++e) {
            const float s = visit_w * (w_fast * fe[e] + w_slow * se[e]);
            if (r[e] == sc::kNotResident) {
                if (already_planned && (*already_planned)[(size_t) L * (size_t) n_expert_ + (size_t) e]) continue;
                if (s >= cfg_.rerank_cand_floor) cand.emplace_back(s, e);
            } else {
                vict.emplace_back(s, e);
            }
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(),
                  [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                      if (a.first != b.first) return a.first > b.first;
                      return a.second < b.second;
                  });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                              if (a.first != b.first) return a.first < b.first;
                              return a.second < b.second;
                          });
        for (size_t i = 0; i < nc; ++i) {
            const float s_cand = cand[i].first;
            const float s_vict = vict[i].first;
            if (!(s_cand >= cfg_.rerank_hyst_ratio * s_vict &&
                  (s_cand - s_vict) >= cfg_.rerank_min_gain)) {
                break;
            }
            pairs.push_back({s_cand - s_vict, (int32_t) L, vict[i].second, cand[i].second,
                             r[vict[i].second]});
        }
    }
    const int64_t proposed = (int64_t) pairs.size();
    st_.law_pairs += proposed;
    std::sort(pairs.begin(), pairs.end(),
              [](const Pair& a, const Pair& b) { return a.gain > b.gain; });
    const int64_t take = std::min<int64_t>(proposed, std::max<int64_t>(0, swap_cap));
    const int64_t dropped = std::max<int64_t>(0, proposed - swap_cap);
    st_.law_capped += dropped;
    ++st_.twoscale_decisions;
    for (int64_t i = 0; i < take; ++i) {
        plan.push_back({pairs[(size_t) i].layer, pairs[(size_t) i].victim,
                        pairs[(size_t) i].incoming, pairs[(size_t) i].slot});
    }
    return true;
}

uint64_t ResidencyService::compute_usage_fingerprint(int64_t n_layers, int64_t n_expert,
                                                     int64_t n_embd, int64_t vocab_size) {
    uint64_t h = 14695981039346656037ULL;
    static const char kTag[7] = {'H', 'G', 'U', 'S', '-', 'v', '1'};
    h = fnv1a_update(h, kTag, sizeof(kTag));
    uint8_t buf[8];
    const int64_t vals[4] = {n_layers, n_expert, n_embd, vocab_size};
    for (int64_t v : vals) {
        put_le64(buf, (uint64_t) v);
        h = fnv1a_update(h, buf, sizeof(buf));
    }
    return h;
}

bool ResidencyService::save_usage_file(const std::string& path, int64_t n_layers, int64_t n_expert,
                                       uint64_t fingerprint, uint64_t total_windows,
                                       const std::vector<float>& scores, std::string& err) {
    if (path.empty()) {
        err = "save_usage_file: empty path";
        return false;
    }
    if (n_layers <= 0 || n_expert <= 0 || (int64_t) scores.size() != n_layers * n_expert) {
        err = "save_usage_file: invalid dimensions or score count";
        return false;
    }
    const size_t n_floats = (size_t) n_layers * (size_t) n_expert;
    std::vector<float> payload(n_floats, 0.0f);
    for (size_t i = 0; i < n_floats; ++i) {
        const float v = scores[i];
        payload[i] = (std::isfinite(v) && v >= 0.0f) ? v : 0.0f;
    }
    const size_t payload_bytes = n_floats * sizeof(float);
    const uint64_t payload_fnv1a = fnv1a_update(14695981039346656037ULL, payload.data(), payload_bytes);

    uint8_t hdr[kUsageHeaderBytes];
    std::memset(hdr, 0, sizeof(hdr));
    hdr[0] = 'H';
    hdr[1] = 'G';
    hdr[2] = 'U';
    hdr[3] = 'S';
    put_le32(hdr + 4, kUsageVersion);
    put_le32(hdr + 8, (uint32_t) (int32_t) n_layers);
    put_le32(hdr + 12, (uint32_t) (int32_t) n_expert);
    put_le64(hdr + 16, fingerprint);
    put_le64(hdr + 24, total_windows);
    put_le64(hdr + 32, payload_fnv1a);
    put_le64(hdr + 40, 0ULL);

    const std::filesystem::path dst(path);
    const std::filesystem::path tmp(path + ".tmp");
    if (dst.has_parent_path() && !dst.parent_path().empty()) {
        std::error_code ec;
        std::filesystem::create_directories(dst.parent_path(), ec);
        if (ec) {
            err = "save_usage_file: failed to create parent directory: " + ec.message();
            return false;
        }
    }

    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            err = "save_usage_file: cannot open temp file for write: " + tmp.string();
            return false;
        }
        ofs.write(reinterpret_cast<const char*>(hdr), (std::streamsize) sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(payload.data()), (std::streamsize) payload_bytes);
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            err = "save_usage_file: write failed for " + tmp.string();
            return false;
        }
        ofs.close();
    }

    std::error_code ec;
    std::filesystem::rename(tmp, dst, ec);
    if (ec) {
        std::error_code ec2;
        std::filesystem::remove(dst, ec2);
        ec.clear();
        std::filesystem::rename(tmp, dst, ec);
    }
    if (ec) {
        std::error_code ec3;
        std::filesystem::remove(tmp, ec3);
        err = "save_usage_file: rename failed: " + ec.message();
        return false;
    }
    return true;
}

bool ResidencyService::load_usage_file(const std::string& path, int64_t expected_n_layers,
                                       int64_t expected_n_expert, uint64_t expected_fingerprint,
                                       std::vector<float>& scores_out, uint64_t* total_windows_out,
                                       std::string& err) {
    if (expected_n_layers <= 0 || expected_n_expert <= 0) {
        err = "load_usage_file: invalid expected dimensions";
        return false;
    }
    const std::filesystem::path src_path(path);
    std::error_code ec;
    if (!std::filesystem::exists(src_path, ec) || ec) {
        err = "load_usage_file: file does not exist: " + path;
        return false;
    }
    const uint64_t expected_floats = (uint64_t) expected_n_layers * (uint64_t) expected_n_expert;
    const uint64_t expected_payload_bytes = expected_floats * 4ULL;
    const uint64_t expected_size = (uint64_t) kUsageHeaderBytes + expected_payload_bytes;
    const uint64_t actual_size = std::filesystem::file_size(src_path, ec);
    if (ec || actual_size != expected_size) {
        err = "load_usage_file: size mismatch (got " + std::to_string(actual_size) +
              ", expected " + std::to_string(expected_size) + ")";
        return false;
    }

    std::ifstream ifs(src_path, std::ios::binary);
    if (!ifs.is_open()) {
        err = "load_usage_file: cannot open file: " + path;
        return false;
    }
    uint8_t hdr[kUsageHeaderBytes];
    ifs.read(reinterpret_cast<char*>(hdr), (std::streamsize) sizeof(hdr));
    if (!ifs.good()) {
        err = "load_usage_file: failed reading header";
        return false;
    }
    if (hdr[0] != 'H' || hdr[1] != 'G' || hdr[2] != 'U' || hdr[3] != 'S') {
        err = "load_usage_file: bad magic header";
        return false;
    }
    const uint32_t version = get_le32(hdr + 4);
    const int32_t n_layers = (int32_t) get_le32(hdr + 8);
    const int32_t n_expert = (int32_t) get_le32(hdr + 12);
    const uint64_t fingerprint = get_le64(hdr + 16);
    const uint64_t total_windows = get_le64(hdr + 24);
    const uint64_t payload_fnv1a = get_le64(hdr + 32);
    if (version != kUsageVersion) {
        err = "load_usage_file: unsupported version " + std::to_string(version);
        return false;
    }
    if ((int64_t) n_layers != expected_n_layers || (int64_t) n_expert != expected_n_expert) {
        err = "load_usage_file: dimension mismatch";
        return false;
    }
    if (fingerprint != expected_fingerprint) {
        err = "load_usage_file: model fingerprint mismatch";
        return false;
    }

    std::vector<float> tmp_scores((size_t) expected_floats, 0.0f);
    ifs.read(reinterpret_cast<char*>(tmp_scores.data()), (std::streamsize) expected_payload_bytes);
    if (!ifs.good()) {
        err = "load_usage_file: failed reading payload";
        return false;
    }
    const uint64_t actual_fnv1a =
        fnv1a_update(14695981039346656037ULL, tmp_scores.data(), (size_t) expected_payload_bytes);
    if (actual_fnv1a != payload_fnv1a) {
        err = "load_usage_file: payload checksum mismatch";
        return false;
    }
    for (float v : tmp_scores) {
        if (!std::isfinite(v) || v < 0.0f) {
            err = "load_usage_file: payload contains non-finite or negative value";
            return false;
        }
    }
    scores_out.swap(tmp_scores);
    if (total_windows_out != nullptr) *total_windows_out = total_windows;
    return true;
}

bool ResidencyService::export_usage_scores(std::vector<float>& scores_out,
                                           uint64_t* total_windows_out) const {
    if (n_layers_ <= 0 || n_expert_ <= 0) return false;
    const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
    scores_out.assign(total, 0.0f);
    float max_s = 0.0f;
    for (size_t i = 0; i < total; ++i) {
        float v = 0.0f;
        if (cfg_.adapt_law == 2 && i < slow_ewma_.size() && i < fast_ewma_.size()) {
            v = slow_ewma_[i] + 0.25f * fast_ewma_[i];
        } else if (cfg_.adapt_law == 1 && i < usage_.size()) {
            v = (i < slow_ewma_.size() ? slow_ewma_[i] : 0.0f) + 0.25f * usage_[i];
        } else if (i < count_w_.size() && i < count_b_.size()) {
            v = (float) count_w_[i] + 0.25f * (float) count_b_[i];
        }
        if (!std::isfinite(v) || v < 0.0f) v = 0.0f;
        scores_out[i] = v;
        if (v > max_s) max_s = v;
    }
    if (max_s <= 0.0f) return false;
    if (total_windows_out != nullptr) {
        *total_windows_out = (uint64_t) (std::max<int64_t>(0, prior_windows_) + st_.windows_seen);
    }
    return true;
}

void ResidencyService::seed_usage_scores(const std::vector<float>& scores,
                                         uint64_t prior_windows) {
    if (n_layers_ <= 0 || n_expert_ <= 0) return;
    if ((int64_t) scores.size() != n_layers_ * n_expert_) return;
    prior_windows_ = (int64_t) prior_windows;
    for (int64_t L = 0; L < n_layers_; ++L) {
        const size_t base = (size_t) L * (size_t) n_expert_;
        float max_l = 0.0f;
        for (int64_t e = 0; e < n_expert_; ++e) {
            const float v = scores[base + (size_t) e];
            if (std::isfinite(v) && v > max_l) max_l = v;
        }
        const float scale = (max_l > 8.0f) ? (8.0f / max_l) : 1.0f;
        for (int64_t e = 0; e < n_expert_; ++e) {
            const size_t idx = base + (size_t) e;
            const float raw = scores[idx];
            const float norm_s = (std::isfinite(raw) && raw > 0.0f) ? (raw * scale) : 0.0f;
            if (cfg_.adapt_law == 2 && idx < slow_ewma_.size() && idx < fast_ewma_.size()) {
                slow_ewma_[idx] = norm_s;
                fast_ewma_[idx] = 0.5f * norm_s;
            } else if (cfg_.adapt_law == 1) {
                if (idx < slow_ewma_.size()) slow_ewma_[idx] = norm_s;
                if (idx < usage_.size()) usage_[idx] = 0.5f * norm_s;
            }
        }
    }
}

bool ResidencyService::build_live_ranking(const std::vector<std::pair<int32_t, int32_t>>* fallback_ranking,
                                          std::vector<std::pair<int32_t, int32_t>>& out) const {
    out.clear();
    if (n_layers_ <= 0 || n_expert_ <= 0 || cfg_.adapt_law <= 0 || st_.windows_seen <= 0) return false;
    const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
    std::vector<float> scores(total, 0.0f);
    float max_s = 0.0f;
    const bool has_cb = ((int64_t) count_b_.size() == n_layers_ * n_expert_);
    if (cfg_.adapt_law == 2) {
        if (fast_ewma_.size() != total || slow_ewma_.size() != total) return false;
        const float w_fast = cfg_.rerank_fast_weight;
        const float w_slow = 1.0f - w_fast;
        for (int64_t L = 0; L < n_layers_; ++L) {
            const size_t base = (size_t) L * (size_t) n_expert_;
            float max_sl = 0.0f;
            for (int64_t e = 0; e < n_expert_; ++e) {
                const float v = slow_ewma_[base + (size_t) e];
                if (std::isfinite(v) && v > max_sl) max_sl = v;
            }
            const float slow_scale_l = (max_sl > 8.0f) ? (8.0f / max_sl) : 1.0f;
            const uint32_t max_b_l = has_cb ? layer_max_count(count_b_, n_layers_, n_expert_, L) : 0u;
            for (int64_t e = 0; e < n_expert_; ++e) {
                const size_t idx = base + (size_t) e;
                const float sl = slow_ewma_[idx] * slow_scale_l;
                const float bonus = prompt_count_bonus(has_cb, has_cb ? count_b_[idx] : 0u, max_b_l);
                float s = w_fast * fast_ewma_[idx] + w_slow * sl + bonus;
                if (!std::isfinite(s) || s < 0.0f) s = 0.0f;
                scores[idx] = s;
                if (s > max_s) max_s = s;
            }
        }
    } else if (cfg_.adapt_law == 1) {
        if (usage_.size() != total) return false;
        const bool has_slow = ((int64_t) slow_ewma_.size() == n_layers_ * n_expert_);
        for (int64_t L = 0; L < n_layers_; ++L) {
            const size_t base = (size_t) L * (size_t) n_expert_;
            float max_sl = 0.0f;
            if (has_slow) {
                for (int64_t e = 0; e < n_expert_; ++e) {
                    const float v = slow_ewma_[base + (size_t) e];
                    if (std::isfinite(v) && v > max_sl) max_sl = v;
                }
            }
            const float slow_scale_l = (max_sl > 8.0f) ? (8.0f / max_sl) : 1.0f;
            const uint32_t max_b_l = has_cb ? layer_max_count(count_b_, n_layers_, n_expert_, L) : 0u;
            for (int64_t e = 0; e < n_expert_; ++e) {
                const size_t idx = base + (size_t) e;
                const float sl = has_slow ? (slow_ewma_[idx] * slow_scale_l) : 0.0f;
                const float bonus = prompt_count_bonus(has_cb, has_cb ? count_b_[idx] : 0u, max_b_l);
                float s = 0.70f * usage_[idx] + 0.30f * sl + bonus;
                if (!std::isfinite(s) || s < 0.0f) s = 0.0f;
                scores[idx] = s;
                if (s > max_s) max_s = s;
            }
        }
    } else {
        return false;
    }
    if (max_s <= 0.0f) return false;

    const int64_t kNoPrior = std::numeric_limits<int64_t>::max();
    std::vector<int64_t> prior_rank(total, kNoPrior);
    if (fallback_ranking && !fallback_ranking->empty()) {
        for (size_t i = 0; i < fallback_ranking->size(); ++i) {
            const auto& pr = (*fallback_ranking)[i];
            if (pr.first >= 0 && pr.first < n_layers_ && pr.second >= 0 && pr.second < n_expert_) {
                const size_t idx = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                if (prior_rank[idx] == kNoPrior) prior_rank[idx] = (int64_t) i;
            }
        }
    }

    struct RankedEntry {
        bool has_pos;
        float score;
        int64_t prior_r;
        int32_t expert;
    };
    std::vector<std::vector<RankedEntry>> by_layer((size_t) n_layers_);
    for (int64_t L = 0; L < n_layers_; ++L) {
        auto& bucket = by_layer[(size_t) L];
        bucket.reserve((size_t) n_expert_);
        const size_t base = (size_t) L * (size_t) n_expert_;
        for (int64_t e = 0; e < n_expert_; ++e) {
            const size_t idx = base + (size_t) e;
            const float s = scores[idx];
            const bool has_pos = std::isfinite(s) && s > 0.0f;
            bucket.push_back({has_pos, has_pos ? s : 0.0f, prior_rank[idx], (int32_t) e});
        }
        std::sort(bucket.begin(), bucket.end(), [](const RankedEntry& a, const RankedEntry& b) {
            if (a.has_pos != b.has_pos) return a.has_pos;
            if (a.has_pos && a.score != b.score) return a.score > b.score;
            if (a.prior_r != b.prior_r) return a.prior_r < b.prior_r;
            return a.expert < b.expert;
        });
    }

    out.reserve(total);
    for (int64_t rank = 0; rank < n_expert_; ++rank) {
        for (int64_t L = 0; L < n_layers_; ++L) {
            out.emplace_back((int32_t) L, by_layer[(size_t) L][(size_t) rank].expert);
        }
    }
    return true;
}

/// §331c: the profile's standing claim on capacity, in the same 1024-per-sighting fixed point as `score_`.
/// The weight is a Zipf on the pair's rank WITHIN its own layer: the layer's hottest pair carries 48 sightings
/// of claim, the k-th carries 48/(k+1), so the 48th carries 1.  48 is not a free parameter - it is the shipped
/// tier's slots-per-layer order of magnitude (79 at 3,792 slots), and the sum over a layer's first 79 pairs is
/// ~235 sightings, which is what a genuinely hot expert accumulates in one 32-window epoch at decay 0.97.  A
/// prior that outranked real traffic would freeze the tier at a corpus it did not serve, which is the §308
/// finding this file opens with; a prior this size only wins where the traffic is silent.
void ResidencyService::seed_prior(const std::vector<std::pair<int32_t, int32_t>>& ranking) {
    if (cfg_.profile_prior <= 0 || n_layers_ <= 0 || n_expert_ <= 0) return;
    prior_.assign((size_t) n_layers_ * (size_t) n_expert_, 0u);
    std::vector<int64_t> rank_in_layer((size_t) n_layers_, 0);
    for (const auto& pr : ranking) {
        if (pr.first < 0 || pr.first >= n_layers_ || pr.second < 0 || pr.second >= n_expert_) continue;
        const int64_t k = rank_in_layer[(size_t) pr.first]++;
        if (k >= n_expert_) continue;                       // a layer has no more experts to rank
        const double vw = non_uniform_visits_ ? (double) visit_weights_[(size_t) pr.first] : 1.0;
        const double w = (48.0 / (double) (k + 1)) * vw;
        prior_[(size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second] = (uint32_t) (w * 1024.0);
    }
}

}  // namespace hydragen
