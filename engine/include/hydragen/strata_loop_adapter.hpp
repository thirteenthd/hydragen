// engine/include/hydragen/strata_loop_adapter.hpp - Native Strata Dual-Coda Loop Adapter
// (strata_dual_coda_loop_v1) public contract.
//
// 100% CUDA-header-free so host-only TUs and unit tests can include this header without pulling
// in cuda_runtime.h, cuda_bf16.h, or cublas_v2.h.  CUDA pointers and device state live inside
// StrataLoopAdapter::Impl; CUDA streams and cuBLAS handles are passed as void*.
//
// All mutable GPU scratch (dn_scratch, tmp_scratch, R_dev, R_mprev_dev, R_m0_dev, loop_flag_dev)
// is passed in per call by the caller so Ping-Pong dual-stream execution is race-free.
#pragma once

#include "hydragen/layer_schedule.hpp"

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hydragen {

enum class LoopCodaMode : int {
    kUniversal = 0,
    kCompact = 1,
};

struct StrataLoopConfig {
    std::string path;
    int num_passes = 2;
    LoopCodaMode coda = LoopCodaMode::kUniversal;
    int32_t think_end_id = 248069;
    int direct_t1 = -1;  // -1 = auto from bypass_effort_off, 0 = off, 1 = on
};

struct StrataLoopMeta {
    std::string format;
    int core_start = 0;
    int core_end = 0;
    int coda_start = 0;
    int coda_end = 0;
    int r_lora = 0;
    int r_mix = 0;
    bool bypass_effort_off = false;
    int max_passes_in_file = 1;
};

// --- Pure CPU-testable helpers ---

inline bool parse_loop_coda_mode(const std::string& s, LoopCodaMode& out) {
    std::string lower;
    lower.reserve(s.size());
    for (unsigned char ch : s) {
        lower.push_back(static_cast<char>(std::tolower(ch)));
    }
    if (lower == "universal") {
        out = LoopCodaMode::kUniversal;
        return true;
    }
    if (lower == "compact") {
        out = LoopCodaMode::kCompact;
        return true;
    }
    return false;
}

inline const char* loop_coda_mode_name(LoopCodaMode m) {
    return (m == LoopCodaMode::kCompact) ? "compact" : "universal";
}

bool parse_strata_loop_safetensors_header(const std::string& path,
                                          StrataLoopMeta& meta,
                                          std::string& err);

inline std::unique_ptr<LoopedCoreSchedule> build_strata_loop_schedule(
    int64_t n_layers, const StrataLoopMeta& meta, int num_passes, std::string& err) {
    err.clear();
    if (n_layers <= 0) {
        err = "build_strata_loop_schedule: n_layers must be positive";
        return nullptr;
    }
    if (num_passes < 1) {
        err = "build_strata_loop_schedule: num_passes must be >= 1";
        return nullptr;
    }
    if (meta.core_start < 0 || meta.core_end <= meta.core_start || meta.core_end > n_layers) {
        err = "build_strata_loop_schedule: invalid core layer range [" +
              std::to_string(meta.core_start) + ", " + std::to_string(meta.core_end) +
              ") for n_layers=" + std::to_string(n_layers);
        return nullptr;
    }
    std::vector<RepeatSegment> segs;
    if (meta.core_start > 0) {
        segs.push_back(RepeatSegment{0, meta.core_start - 1, 1});
    }
    segs.push_back(RepeatSegment{meta.core_start, meta.core_end - 1, num_passes});
    if (meta.core_end < n_layers) {
        segs.push_back(RepeatSegment{meta.core_end, n_layers - 1, 1});
    }
    auto sched = std::make_unique<LoopedCoreSchedule>(n_layers, std::move(segs));
    if (!sched->validate(err)) {
        return nullptr;
    }
    return sched;
}

inline bool validate_strata_loop_schedule(const ILayerSchedule& sched,
                                          const StrataLoopMeta& meta,
                                          int num_passes,
                                          std::string& err) {
    auto exp = build_strata_loop_schedule(sched.n_phys_layers(), meta, num_passes, err);
    if (!exp) {
        return false;
    }
    if (sched.n_phys_layers() != exp->n_phys_layers()) {
        err = "validate_strata_loop_schedule: physical layer count mismatch";
        return false;
    }
    if (sched.n_visits() != exp->n_visits()) {
        err = "validate_strata_loop_schedule: visit count mismatch (got " +
              std::to_string(sched.n_visits()) + ", expected " +
              std::to_string(exp->n_visits()) + ")";
        return false;
    }
    for (int64_t v = 0; v < exp->n_visits(); ++v) {
        if (sched.weight_layer(v) != exp->weight_layer(v)) {
            err = "validate_strata_loop_schedule: visit " + std::to_string(v) +
                  " maps to layer " + std::to_string(sched.weight_layer(v)) +
                  " (expected " + std::to_string(exp->weight_layer(v)) + ")";
            return false;
        }
    }
    return true;
}

inline bool strata_loop_save_anchor_after(const StrataLoopMeta& meta, int phys, int pass) {
    return meta.core_start > 0 && pass == 0 && phys == meta.core_start - 1;
}

inline bool strata_loop_save_anchor_before(const StrataLoopMeta& meta, int phys, int pass) {
    return meta.core_start == 0 && pass == 0 && phys == 0;
}

inline bool strata_loop_save_mprev_after(const StrataLoopMeta& meta, int phys, int pass) {
    return pass >= 0 && phys == meta.core_end - 1;
}

inline bool strata_loop_run_workspace_entry(const StrataLoopMeta& meta, int phys, int pass) {
    return pass >= 1 && phys == meta.core_start;
}

inline bool strata_loop_run_cross_pass_mixer(const StrataLoopMeta& meta, int phys, int pass) {
    return pass >= 1 && phys >= meta.core_start && phys < meta.core_end;
}

inline bool strata_loop_materialize_after(const StrataLoopMeta& meta, int num_passes,
                                          int phys, int pass,
                                          bool has_next, int next_phys, int next_pass) {
    if (num_passes < 2) {
        return false;
    }
    return strata_loop_save_anchor_after(meta, phys, pass) ||
           strata_loop_save_mprev_after(meta, phys, pass) ||
           (has_next && (strata_loop_run_workspace_entry(meta, next_phys, next_pass) ||
                         strata_loop_run_cross_pass_mixer(meta, next_phys, next_pass))) ||
           !has_next;
}

inline bool strata_loop_is_tap_visit(const StrataLoopMeta& meta, int num_passes,
                                     int phys, int pass, bool all_bypass) {
    if (phys >= meta.core_start && phys < meta.core_end) {
        return pass == (all_bypass ? 0 : (num_passes - 1));
    }
    return pass == 0;
}

inline uint64_t strata_loop_prefix_seed(uint64_t adapter_digest,
                                        int active_passes,
                                        LoopCodaMode coda) {
    if (adapter_digest == 0ull) {
        return 0ull;
    }
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix(0x5354524c4f4f5031ull);
    mix(adapter_digest);
    mix(static_cast<uint64_t>(active_passes));
    mix(static_cast<uint64_t>(coda));
    return (h == 0ull) ? 1ull : h;
}

// --- Resident GPU adapter ---

class StrataLoopAdapter {
public:
    static constexpr float kLoraScale = 0.25f;

    StrataLoopAdapter();
    ~StrataLoopAdapter();

    StrataLoopAdapter(const StrataLoopAdapter&) = delete;
    StrataLoopAdapter& operator=(const StrataLoopAdapter&) = delete;

    bool load(const StrataLoopConfig& cfg,
              int64_t n_layers, int64_t n_embd, int64_t hc,
              std::string& err);
    void close();

    bool active() const { return active_; }
    const StrataLoopMeta& meta() const { return meta_; }
    int num_passes() const { return num_passes_; }
    LoopCodaMode coda_mode() const { return coda_; }
    int32_t think_end_id() const { return think_end_id_; }
    bool direct_t1_enabled() const { return direct_t1_; }
    int64_t n_embd() const { return n_embd_; }
    int64_t hc() const { return hc_; }
    int64_t hc_dim() const { return hc_dim_; }
    size_t device_bytes() const { return device_bytes_; }
    uint64_t digest() const { return digest_; }
    uint64_t prefix_seed(int active_passes) const {
        return active_ ? strata_loop_prefix_seed(digest_, active_passes, coda_) : 0ull;
    }
    const std::vector<float>& cd_omega_host() const { return cd_omega_host_; }

    bool has_block_lora(int phys, int pass) const {
        if (!active_) {
            return false;
        }
        const bool in_core_lora = (pass >= 1 && pass < num_passes_ &&
                                   phys >= meta_.core_start && phys < meta_.core_end);
        const bool in_coda_lora = (pass == 0 &&
                                   phys >= meta_.coda_start && phys < meta_.coda_end);
        return in_core_lora || in_coda_lora;
    }

    // All CUDA entry points are const and accept caller-owned scratch buffers + void* stream.
    bool apply_cross_pass_mixer(int phys, float* R_dev, const float* R_mprev_dev,
                                float* dn_scratch, float* tmp_scratch,
                                int n_tok, void* stream,
                                void* cublas_handle = nullptr) const;

    bool apply_block_lora(int phys, int pass, bool is_mlp,
                          const float* mixed_dev, float* bo_dev,
                          const float* loop_flag_dev, float* tmp_scratch,
                          int n_tok, void* stream,
                          void* cublas_handle = nullptr) const;

    bool restore_bypass_rows(float* R_dev, const float* R_m0_dev,
                             const float* loop_flag_dev,
                             int n_tok, void* stream) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    bool active_ = false;
    StrataLoopMeta meta_{};
    int num_passes_ = 2;
    LoopCodaMode coda_ = LoopCodaMode::kUniversal;
    int32_t think_end_id_ = 248069;
    bool direct_t1_ = false;
    int64_t n_embd_ = 0;
    int64_t hc_ = 0;
    int64_t hc_dim_ = 0;
    size_t device_bytes_ = 0;
    uint64_t digest_ = 0;
    std::vector<float> cd_omega_host_;
};

}  // namespace hydragen
