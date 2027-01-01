// engine/include/hydragen/hybrid_drafter_adapter.hpp - Tiered HybridDrafterAdapter (M11-C, v0.3.0).
//
// Composes an always-open zero-VRAM NgramSuffixAdapter with an optional secondary neural IDrafterAdapter
// (Dflash2Adapter when --draft-model is supplied, extensible to future built-in MTP adapters).
//
// ZERO-TAX & CUDA-FREE HEADER LAW:
//   - Includes NO CUDA headers; all device pointers stay opaque via IDrafterAdapter.
//   - When no neural drafter is armed (empty model_path, or --drafter auto graceful fallback on
//     incompatible pack geometry), taps().token_only() == true and vram_bytes() == 0.
#pragma once

#include "hydragen/drafter_adapter.hpp"
#include "hydragen/ngram_suffix_adapter.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

namespace hydragen {

// ------------------------------------------------------------------ §v0.3.3 Stage B 4b: the hybrid's
// neural member - a pure, header-inline decision so the whole table is gradeable without a GPU (the
// [hybrid neural choice] unit arm) and serve's boot line names the SAME pairing open() engages.

/// Which neural member a HybridDrafterAdapter arms beside its zero-VRAM n-gram tier.
enum class HybridNeuralMember {
    kNone = 0,     ///< zero-VRAM ngram only: nothing armed, or the neural member refused at boot
    kDflash2 = 1,  ///< Dflash2Adapter (the M11-C secondary: an injected drafter or --draft-model)
    kMtp = 2,      ///< MtpAdapter (the target model's own blk.<mtp>.* layer)
};

/// v0.3.6 L3: detects whether `model_path` points to a standalone Flash-Next MTP rt-dir
/// (tools/mtp_rt.py output containing dense.txt).  Pure host filesystem probe using std::error_code
/// so nonexistent paths, regular files (such as .df2p packs), or permission errors return false
/// without throwing.
inline bool is_mtp_rt_pack_dir(const std::string& model_path) {
    if (model_path.empty()) return false;
    std::error_code ec;
    const std::filesystem::path dir(model_path);
    if (!std::filesystem::is_directory(dir, ec) || ec) return false;
    ec.clear();
    return std::filesystem::is_regular_file(dir / "dense.txt", ec) && !ec;
}

/// The pairing decision, in the task's precedence order:
///   1. a neural drafter was injected -> stay dflash2, byte-identically;
///   2. a standalone Flash-Next MTP rt-dir is armed (model_path_set && model_path_is_mtp_rt) ->
///      mtp when the registry carries "mtp", else ngram only;
///   3. any other armed model_path (a DF2P pack) -> stay dflash2, byte-identically (the exact
///      fallback message texts included);
///   4. else the model reports an MTP layer (n_mtp_layers > 0) AND the registry carries "mtp" -> mtp;
///   5. else ngram only.
/// Pure: no registry, no CUDA, no engine state - the caller reads the facts (geometry, registry,
/// rt-dir probe) and passes them in.  The defaulted 5th parameter keeps every existing 4-argument
/// call 100% bit-identical.
inline HybridNeuralMember hybrid_neural_choice(bool neural_injected, bool model_path_set,
                                               int64_t n_mtp_layers, bool mtp_registered,
                                               bool model_path_is_mtp_rt = false) {
    if (neural_injected) return HybridNeuralMember::kDflash2;
    if (model_path_set && model_path_is_mtp_rt) {
        return mtp_registered ? HybridNeuralMember::kMtp : HybridNeuralMember::kNone;
    }
    if (model_path_set) return HybridNeuralMember::kDflash2;
    if (n_mtp_layers > 0 && mtp_registered) return HybridNeuralMember::kMtp;
    return HybridNeuralMember::kNone;
}

/// Tiered HybridDrafterAdapter (M11-C): tries zero-cost CPU NgramSuffixAdapter first on each round;
/// falls through to the secondary neural drafter (DFlash2) when no strong n-gram match (>= min_match_len)
/// exists, while keeping both adapters' transcripts and context rings synchronized across every round.
class HybridDrafterAdapter final : public IDrafterAdapter {
public:
    explicit HybridDrafterAdapter(std::unique_ptr<IDrafterAdapter> neural_override = nullptr,
                                  int64_t min_match_len = 0,
                                  int64_t skip_min_len = -1);
    ~HybridDrafterAdapter() override = default;

    const char* name() const override { return fell_back_to_ngram_ ? "ngram" : "hybrid"; }
    TapSpec taps() const override;

    using IDrafterAdapter::open;
    bool open(const DrafterOpenConfig& cfg, std::string& err) override;

    bool bind_stream(int64_t stream_id, std::string& err) override;
    void unbind_stream(int64_t stream_id) override;

    /// v0.3.5 V1.5: the stream's M-RoPE rotary shift, forwarded to both members (the hybrid stages no
    /// positions of its own - each member's rings and transcripts are what the shift belongs to).
    void set_stream_mrope_delta(int64_t stream_id, int64_t delta) override;

    bool begin_turn(int64_t stream_id, const int32_t* prompt_tokens, int64_t n_tokens, int ring = 0) override;

    bool on_prefill_taps(int64_t stream_id, const int32_t* token_ids, int64_t n_tokens, int64_t pos0,
                         const float* tap_rows, std::string& err, int ring = 0) override;

    bool on_window_context(int64_t stream_id, const void* dev_tap_rows, const int32_t* token_ids,
                           int64_t n_tokens, int64_t pos0, std::string& err, int ring = 0) override;

    void on_verified_tokens(int64_t stream_id, const int32_t* tokens, int64_t n_tokens, int64_t pos0) override;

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
    const char* head_mode() const override;
    SpecCensus census() const override;
    bool reload_weights(const std::string& path, std::string& err) override;
    int64_t reload_count() const override;

    void set_draft_conf(float c) override;
    float draft_conf() const override;

    /// §v0.3.3 Stage B 4b: forwards to the active neural member (the MTP adapter answers; dflash2 and
    /// the not-present default do not), so the serve census reports the MTP residency even when the
    /// MTP tier is the hybrid's neural member rather than the standalone drafter.
    MtpCensusFacts mtp_census() const override;

    /// Inspection helpers for serve banner and unit tests.
    bool neural_active() const { return neural_active_; }
    const char* neural_name() const { return (neural_active_ && neural_) ? neural_->name() : "none"; }
    int64_t min_match_len() const { return min_match_len_; }
    int64_t skip_min_len() const { return skip_min_len_; }
    int64_t ngram_rounds() const { return ngram_rounds_; }
    int64_t neural_rounds() const { return neural_rounds_; }

    /// v0.3.3 Stage A 3a-d: the per-tier empirical acceptance calibration.  The hybrid reports the
    /// n-gram tiers' observed-acceptance EWMAs (Tier 1 fast skip / Tier 2 consensus) instead of 1.0f
    /// when it was opened with the SpecPilot posture (DrafterOpenConfig::multi_mode_support).
    bool acceptance_calibrated() const { return calib_on_; }
    double acceptance_ewma_t1() const { return accept_ewma_t1_; }
    double acceptance_ewma_t2() const { return accept_ewma_t2_; }

    /// §v0.3.3 Stage A 3b (S2-MoE lossless miss gate): folds one window's miss-rate observation into
    /// the stream's miss EWMA (the IDrafterAdapter hook; the hybrid's own per-stream state, mirroring
    /// the per-tier acceptance EWMAs - plain member, no per-window allocation).  Pure host
    /// bookkeeping in both postures; only serve's gate (SpecPilot on AND HG_SPECPILOT_MISS_GATE not
    /// =0) reads the EWMA.  The fold is independent of which tier staged the round: the miss rate is
    /// the expert tier's, not the drafter's.
    void note_window_telemetry(int64_t stream_id, double miss_rate, double pool_ms_per_row) override;
    /// The stream's folded miss EWMA (kMissEwmaPrior for an unbound stream).  Read BEFORE unbind.
    double stream_miss_ewma(int64_t stream_id) const override;

private:
    enum class RoundSource : uint8_t { kNone = 0, kNgram = 1, kNeural = 2, kConsensus = 3 };

    struct StreamState {
        RoundSource source = RoundSource::kNone;
        std::vector<int32_t> ngram_ids;
        std::vector<float> ngram_probs;
        // v0.3.3 Stage A 3a-d: which n-gram tier staged this round's drafts (1 = Tier-1 fast skip,
        // 2 = Tier-2 consensus, 0 = pure ngram / none), so on_commit_rollback can attribute the
        // verifier's accept/reject to the right per-tier EWMA.
        uint8_t offer_tier = 0;
        // §v0.3.3 Stage A 3b: the stream's expert-tier miss EWMA (cold prior = the un-gated posture).
        // Dies with the state at unbind_stream, the same law as the tier counters it mirrors.
        double miss_ewma = kMissEwmaPrior;
        // M16: neural-tail lookup chaining attribution for the current round.
        int64_t neural_prefix_len = 0;
        int64_t chained_len = 0;
    };

    int64_t maybe_chain_neural_tail(StreamState& st, int64_t stream_id, int32_t* ids, float* probs,
                                    int64_t got_neural, int64_t out_cap);

    NgramSuffixAdapter ngram_;
    std::unique_ptr<IDrafterAdapter> neural_;
    bool neural_injected_ = false;
    bool neural_active_ = false;
    bool fell_back_to_ngram_ = false;
    bool open_ = false;
    int64_t min_match_len_ = 3;
    int64_t min_match_override_ = 0;
    int64_t skip_min_len_ = 8;
    int64_t skip_min_override_ = -1;

    std::unordered_map<int64_t, StreamState> streams_;
    int64_t ngram_rounds_ = 0;
    int64_t neural_rounds_ = 0;
    int64_t proposed_total_ = 0;
    int64_t accepted_total_ = 0;
    // v0.3.3 Stage A 3a-d: per-tier empirical acceptance calibration, gated on the SpecPilot posture at
    // open (DrafterOpenConfig::multi_mode_support).  Off: the two n-gram tier sites keep reporting 1.0f
    // exactly as shipped.  On: Tier 1 (fast skip) and Tier 2 (consensus) carry their own observed-
    // acceptance EWMA, folded in on_commit_rollback from the rounds whose n-gram drafts the verifier
    // actually saw (a Tier-2 disagreement commits the neural drafts and observes nothing here).  The
    // pure-ngram path observes through the sub-adapter's own EWMA.  Folded in both postures.
    bool calib_on_ = false;
    double accept_ewma_t1_ = kAcceptancePrior;
    double accept_ewma_t2_ = kAcceptancePrior;

    // M16: hybrid neural-tail lookup chaining state.
    int64_t max_draft_ = 5;
    bool chain_on_ = true;
    int64_t chain_min_match_ = 3;
    double chain_conf_ = 0.35;
    float draft_conf_ = 0.0f;
    bool chain_conf_auto_ = false;
    int64_t chain_rounds_ = 0;
    int64_t chain_proposed_ = 0;
    int64_t chain_accepted_ = 0;
    double accept_ewma_chain_ = 0.75;
};

/// Registers "hybrid" with DrafterRegistry::instance().
void register_hybrid_drafter();

}  // namespace hydragen
