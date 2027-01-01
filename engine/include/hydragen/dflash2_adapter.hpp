// engine/include/hydragen/dflash2_adapter.hpp - IDrafterAdapter implementation wrapping Dflash2Drafter
// with M8 S1 (--draft-vocab auto-tier policy) and RuntimeGeometry compatibility validation (M11-A2).
//
// CUDA-header-free public header so CPU-only tests and registries can inspect S1 resolution and geometry checks.
#pragma once

#include "hydragen/drafter_adapter.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hydragen {

/// Result of resolving the M8 S1 --draft-vocab auto-tier policy.
struct DraftVocabResolution {
    std::string path;               ///< resolved draft_vocab.bin path (empty -> native full head)
    bool explicit_override = false; ///< true when operator passed explicit --draft-vocab / HG_DRAFT_VOCAB
    bool auto_tier_armed = false;   ///< true when >= 16 GB GPU auto-discovered draft_vocab.bin
    bool explicitly_disabled = false; ///< true when operator passed "none" or "0"
};

/// M8 S1 --draft-vocab auto-tier policy (M11-A2):
///   - explicit_arg == "none" or "0" (case-insensitive): force native full head even on >= 16 GB GPUs.
///   - explicit_arg non-empty: explicit path always wins (including opt-in on 12 GB GPUs).
///   - explicit_arg empty:
///       * total_vram_mib >= 15360 (>= 16 GB): auto-discover draft_vocab.bin in:
///           <draft_model_dir>/draft_vocab.bin, engine/data/draft_vocab.bin, data/draft_vocab.bin,
///           and relative to exe_dir; fall back gracefully to native full head if absent.
///       * total_vram_mib < 15360 (< 16 GB, e.g. 12 GB RTX 3080 Ti): default OFF (opt-in) to preserve
///           12 GB ExpertCache VRAM slots.
DraftVocabResolution resolve_draft_vocab_path(const std::string& explicit_arg,
                                              int64_t total_vram_mib,
                                              const std::string& draft_model_path,
                                              const std::string& exe_dir = "");

/// Validates that a target model's RuntimeGeometry matches a DFlash2 pack's hidden dimension and tap layers.
bool validate_dflash2_geometry(const RuntimeGeometry& rg,
                               int64_t draft_hidden,
                               const std::vector<int>& tap_layers,
                               std::string& err);

/// I3 (v0.3.3 Stage A) boot validation of the pack's taps: `pack_taps` (the DF2P index's `taps`) must be exactly
/// the tap layers the engine actually captures - `engine_taps`, the TapSpec::layers list serve hands to
/// CompositionHook::enable_taps - and every tap must be below the trunk layer count `trunk_layers` the model
/// reports.  A mismatch is a hard boot failure; the message names both the pack's taps and the engine's taps.
///
/// CONTRACT GUARD ONLY (v0.3.3 Stage A task 2b): Dflash2Adapter::taps() builds its TapSpec::layers list FROM the
/// drafter's own idx_.taps, so at the adapter's call site `pack_taps` and `engine_taps` are the same list and the
/// equality comparison can never fail - it guards the TapSpec contract (a future taps() that stopped deriving from
/// the pack would trip it), not the pack.  The range test duplicates validate_dflash2_geometry's tap-range test but
/// stays because this function takes trunk_layers directly.  The check that actually catches a pack built for a
/// different tap set is in df2_parse_index: fc.weight's column count must equal the pack's own taps.size() * N
/// (the tap-concat projection's width), and the tap count is bounded there too.
bool validate_dflash2_taps(const std::vector<int>& pack_taps,
                           const std::vector<int64_t>& engine_taps,
                           int64_t trunk_layers,
                           std::string& err);

/// IDrafterAdapter implementation wrapping Dflash2Drafter (M11-A2).
class Dflash2Adapter final : public IDrafterAdapter {
public:
    Dflash2Adapter();
    ~Dflash2Adapter() override;

    const char* name() const override { return "dflash2"; }
    TapSpec taps() const override;

    using IDrafterAdapter::open;
    bool open(const DrafterOpenConfig& cfg, std::string& err) override;

    bool bind_stream(int64_t stream_id, std::string& err) override;
    void unbind_stream(int64_t stream_id) override;
    // §v0.3.3 Stage A 3b (msg_42b92f7f199f, ruling iii): per-stream miss telemetry for the standalone
    // --drafter dflash2 arm, so the SpecPilot miss gate never reads a silent cold prior here.
    void note_window_telemetry(int64_t stream_id, double miss_rate, double pool_ms_per_row) override;
    double stream_miss_ewma(int64_t stream_id) const override;

    bool begin_turn(int64_t stream_id, const int32_t* prompt_tokens, int64_t n_tokens, int ring = 0) override;

    bool on_prefill_taps(int64_t stream_id, const int32_t* token_ids, int64_t n_tokens, int64_t pos0,
                         const float* tap_rows, std::string& err, int ring = 0) override;

    bool on_window_context(int64_t stream_id, const void* dev_tap_rows, const int32_t* token_ids,
                           int64_t n_tokens, int64_t pos0, std::string& err, int ring = 0) override;

    void set_multi_mode(bool multi) override;
    void set_ring_owner(int ring, int64_t stream_id) override;
    void invalidate_stream(int64_t stream_id) override;
    void invalidate_all() override;

    bool draft_launch(int64_t stream_id, const DraftLaunchInput& in, std::string& err) override;
    int64_t draft_finish(int64_t stream_id, int32_t* out_ids, float* out_probs, int64_t out_cap,
                         std::string& err) override;
    const DraftStepDist* step_dist(int64_t stream_id, int step) const override;

    void on_commit_rollback(int64_t stream_id, int64_t proposed, int64_t accepted,
                            const int32_t* committed_tokens, int64_t n_committed,
                            int64_t pos_first_emitted, int ring = 0) override;

    uint64_t vram_bytes() const override;
    const char* head_mode() const override { return vocab_head_active_ ? "vocab" : "native"; }
    SpecCensus census() const override;

    bool reload_weights(const std::string& path, std::string& err) override;
    int64_t reload_count() const override;

    void set_draft_conf(float c) override;
    float draft_conf() const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool open_ = false;
    bool vocab_head_active_ = false;
    float draft_conf_ = 0.0f;
    int64_t proposed_total_ = 0;
    int64_t accepted_total_ = 0;
};

/// Registers "dflash2" with DrafterRegistry::instance().
void register_dflash2_drafter();

}  // namespace hydragen
