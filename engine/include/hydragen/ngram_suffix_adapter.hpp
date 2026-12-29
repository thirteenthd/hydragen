// engine/include/hydragen/ngram_suffix_adapter.hpp - Zero-VRAM model-agnostic NgramSuffixAdapter (M11-B).
//
// PLUG-IN BOUNDARY PROOF (doc/designs/v030-modular-architecture.md section 2, M11-B):
//   - Implements IDrafterAdapter with 0 B VRAM (taps().token_only() == true, no --draft-model required).
//   - Works identically across Qwen3.8-Flash-Next, Qwen4-35B-A3B, Qwen3.6-35B-A3B, and any future MoE.
//   - 100% CUDA-header-free, deterministic CPU suffix/n-gram lookup over each stream's sliding token transcript.
#pragma once

#include "hydragen/drafter_adapter.hpp"

#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

namespace hydragen {

/// Zero-VRAM model-agnostic suffix/n-gram speculative drafter (M11-B).
class NgramSuffixAdapter final : public IDrafterAdapter {
public:
    explicit NgramSuffixAdapter(int n_min = 2, int n_max = 8, int max_draft = 5,
                                size_t max_history = 16384);
    ~NgramSuffixAdapter() override = default;

    const char* name() const override { return "ngram"; }
    TapSpec taps() const override;

    using IDrafterAdapter::open;
    bool open(const DrafterOpenConfig& cfg, std::string& err) override;

    bool bind_stream(int64_t stream_id, std::string& err) override;
    void unbind_stream(int64_t stream_id) override;

    bool begin_turn(int64_t stream_id, const int32_t* prompt_tokens, int64_t n_tokens, int ring = 0) override;

    bool on_prefill_taps(int64_t stream_id, const int32_t* token_ids, int64_t n_tokens, int64_t pos0,
                         const float* tap_rows, std::string& err, int ring = 0) override;

    bool on_window_context(int64_t stream_id, const void* dev_tap_rows, const int32_t* token_ids,
                           int64_t n_tokens, int64_t pos0, std::string& err, int ring = 0) override;

    void on_verified_tokens(int64_t stream_id, const int32_t* tokens, int64_t n_tokens, int64_t pos0) override;

    void invalidate_stream(int64_t stream_id) override;
    void invalidate_all() override;

    bool draft_launch(int64_t stream_id, const DraftLaunchInput& in, std::string& err) override;
    int64_t draft_finish(int64_t stream_id, int32_t* out_ids, float* out_probs, int64_t out_cap,
                         std::string& err) override;

    void on_commit_rollback(int64_t stream_id, int64_t proposed, int64_t accepted,
                            const int32_t* committed_tokens, int64_t n_committed,
                            int64_t pos_first_emitted, int ring = 0) override;

    uint64_t vram_bytes() const override { return 0; }
    const char* head_mode() const override { return "none"; }
    SpecCensus census() const override;

    /// Read-only inspection helpers (used by HybridDrafterAdapter and unit tests).
    size_t active_stream_count() const { return streams_.size(); }
    int64_t stream_transcript_len(int64_t stream_id) const;
    int64_t last_match_len(int64_t stream_id) const;

    /// M16: read-only intra-window tail extension over per-stream transcript and verified corpus ring.
    int64_t extend_tail(int64_t stream_id, const int32_t* neural_prefix, int64_t n_neural,
                        int64_t max_extra, int64_t min_match_len, int32_t* out_ids,
                        bool* from_corpus_out = nullptr);

    /// v0.3.3 Stage A 3a-d: the empirical acceptance calibration.  `acceptance_calibrated()` names the
    /// posture the adapter was opened with (DrafterOpenConfig::multi_mode_support, the SpecPilot flag);
    /// `acceptance_ewma()` is the observed-acceptance EWMA the calibrated rounds report.
    bool acceptance_calibrated() const { return calib_on_; }
    double acceptance_ewma() const { return accept_ewma_; }

    /// §v0.3.3 Stage A 3b (S2-MoE lossless miss gate): folds one window's miss-rate observation into
    /// the stream's miss EWMA (the IDrafterAdapter hook; same per-stream state the acceptance
    /// calibration lives in - plain member, no per-window allocation).  Pure host bookkeeping in both
    /// postures; only serve's gate (SpecPilot on AND HG_SPECPILOT_MISS_GATE not =0) reads the EWMA.
    void note_window_telemetry(int64_t stream_id, double miss_rate, double pool_ms_per_row) override;
    /// The stream's folded miss EWMA (kMissEwmaPrior for an unbound stream).  Read BEFORE unbind.
    double stream_miss_ewma(int64_t stream_id) const override;

private:
    struct StreamTranscript {
        std::vector<int32_t> tokens;
        int64_t base_pos = 0;
        std::vector<int32_t> staged_ids;
        std::vector<float> staged_probs;
        int64_t last_match_len = 0;
        // §v0.3.3 Stage A 3b: the stream's expert-tier miss EWMA (cold prior = the un-gated posture).
        // Dies with the transcript at unbind_stream, the same law as the tier counters it mirrors.
        double miss_ewma = kMissEwmaPrior;
    };

    void append_at(StreamTranscript& st, const int32_t* toks, int64_t count, int64_t pos0);
    void append_corpus_verified(int64_t stream_id, const int32_t* toks, int64_t count, int64_t pos0);
    void trim_history(StreamTranscript& st);

    int n_min_ = 2;
    int n_max_ = 8;
    int max_draft_ = 5;
    size_t max_history_ = 16384;
    bool open_ = false;

    std::unordered_map<int64_t, StreamTranscript> streams_;
    // Small bounded archive of recently unbound transcripts so multi-turn solo sessions adopt prefixes in O(LCP)
    // across end_slot -> unbind_stream -> bind_stream -> begin_turn while keeping memory strictly bounded.
    static constexpr size_t kMaxCachedTranscripts = 4;
    std::deque<std::vector<int32_t>> cached_transcripts_;

    int64_t rounds_ = 0;
    int64_t proposed_ = 0;
    int64_t accepted_ = 0;
    int64_t ring_adopts_ = 0;
    int64_t turn_resets_ = 0;
    int64_t ring_invalidations_ = 0;
    int64_t ctx_rows_ = 0;
    double ms_draft_ = 0.0;
    // v0.3.3 Stage A 3a-d: empirical acceptance calibration, gated on the SpecPilot posture at open
    // (DrafterOpenConfig::multi_mode_support).  Off: the adapter keeps reporting 1.0f exactly as shipped.
    // On: staged drafts carry the EWMA of the acceptance observed in on_commit_rollback.  The EWMA is
    // folded in both postures (pure bookkeeping); only the reported probability is gated.
    bool calib_on_ = false;
    double accept_ewma_ = kAcceptancePrior;

    // M16: 0 B-VRAM cross-slot verified reply corpus ring (HG_NGRAM_CORPUS).
    bool corpus_on_ = true;
    size_t corpus_cap_ = 65536;
    std::vector<int32_t> corpus_tokens_;
    int64_t corpus_last_stream_ = -1;
    int64_t corpus_last_end_pos_ = -1;
    int64_t corpus_hits_ = 0;
    int64_t corpus_tokens_proposed_ = 0;
};

/// Registers "ngram" with DrafterRegistry::instance().
void register_ngram_suffix_drafter();

}  // namespace hydragen
