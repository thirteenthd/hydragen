// engine/src/hydragen/hybrid_drafter_adapter.cpp - Tiered HybridDrafterAdapter (M11-C, v0.3.0).
#include "hydragen/hybrid_drafter_adapter.hpp"
#include "hydragen/hg_env.hpp"

#include <algorithm>
#include <cstdio>

namespace hydragen {

HybridDrafterAdapter::HybridDrafterAdapter(std::unique_ptr<IDrafterAdapter> neural_override,
                                           int64_t min_match_len,
                                           int64_t skip_min_len)
    : neural_(std::move(neural_override)),
      neural_injected_(neural_ != nullptr),
      min_match_override_(min_match_len),
      skip_min_override_(skip_min_len) {}

TapSpec HybridDrafterAdapter::taps() const {
    if (neural_active_ && neural_) {
        TapSpec ts = neural_->taps();
        if (chain_on_ && ts.max_draft_tokens > 0) {
            ts.max_draft_tokens = std::max(ts.max_draft_tokens, ngram_.taps().max_draft_tokens);
        }
        return ts;
    }
    return ngram_.taps();
}

bool HybridDrafterAdapter::open(const DrafterOpenConfig& cfg, std::string& err) {
    open_ = false;
    neural_active_ = false;
    fell_back_to_ngram_ = false;
    streams_.clear();
    ngram_rounds_ = 0;
    neural_rounds_ = 0;
    proposed_total_ = 0;
    accepted_total_ = 0;
    // v0.3.3 Stage A 3a-d: the per-tier acceptance calibration arms with the SpecPilot posture (the
    // flag serve passes at open); with SpecPilot off the tier sites keep reporting 1.0f as shipped.
    calib_on_ = cfg.multi_mode_support;
    accept_ewma_t1_ = kAcceptancePrior;
    accept_ewma_t2_ = kAcceptancePrior;
    max_draft_ = cfg.max_draft > 0 ? std::min<int64_t>(7, cfg.max_draft) : 5;
    chain_on_ = hg_hybrid_lookup_chain_on();
    chain_min_match_ = std::max<int64_t>(2, hg_hybrid_chain_min_match());
    draft_conf_ = std::clamp(cfg.draft_conf, 0.0f, 1.0f);
    chain_conf_auto_ = hg_hybrid_chain_conf_auto();
    const double env_cc = hg_hybrid_chain_conf();
    chain_conf_ = std::max<double>(cfg.draft_conf > 0.0f ? (double) cfg.draft_conf : 0.0, env_cc);
    chain_rounds_ = 0;
    chain_proposed_ = 0;
    chain_accepted_ = 0;
    accept_ewma_chain_ = 0.75;

    if (min_match_override_ > 0) {
        min_match_len_ = std::max<int64_t>(2, min_match_override_);
    } else {
        min_match_len_ = std::max<int64_t>(2, hg_env_i64("HG_HYBRID_NGRAM_MIN_MATCH", 3));
    }
    if (skip_min_override_ >= 0) {
        skip_min_len_ = skip_min_override_;
    } else {
        skip_min_len_ = std::max<int64_t>(0, hg_env_i64("HG_HYBRID_NGRAM_SKIP_MIN", 8));
    }

    if (!ngram_.open(cfg, err)) return false;

    // §v0.3.3 Stage B 4b / v0.3.6 L3: the neural member comes from the one pure decision
    // (hybrid_neural_choice, the header): an injected drafter stays dflash2 byte-identically;
    // a standalone Flash-Next MTP rt-dir (--draft-model <rt-dir>, containing dense.txt) pairs
    // ngram+mtp when "mtp" is registered; any other model_path (a DF2P pack) stays dflash2
    // byte-identically; else an MTP-layer model with the registry's "mtp" arm takes the MTP
    // adapter; else ngram only.  The registry and filesystem probe stay here - the decision
    // function stays pure.
    const bool mtp_registered = DrafterRegistry::instance().has("mtp");
    const int64_t n_mtp_layers = cfg.geometry ? cfg.geometry->n_mtp_layers : 0;
    const bool model_path_is_mtp_rt = is_mtp_rt_pack_dir(cfg.model_path);
    const HybridNeuralMember member =
        hybrid_neural_choice(neural_injected_, !cfg.model_path.empty(), n_mtp_layers, mtp_registered,
                             model_path_is_mtp_rt);
    // The member's registry name; dflash2's messages below stay byte-identical to the M11-C texts.
    const char* member_name = (member == HybridNeuralMember::kMtp) ? "mtp" : "dflash2";

    const bool want_neural = member != HybridNeuralMember::kNone;
    if (want_neural) {
        if (!neural_) {
            neural_ = DrafterRegistry::instance().create(member_name);
        }
        if (!neural_) {
            if (cfg.allow_neural_fallback) {
                std::fprintf(stderr, "hydragen serve hybrid: neural drafter unavailable in registry; "
                                     "falling back to zero-VRAM ngram\n");
                std::fflush(stderr);
                fell_back_to_ngram_ = true;
            } else {
                err = std::string("hybrid drafter: secondary '") + member_name + "' drafter is not registered";
                return false;
            }
        } else {
            std::string nerr;
            if (neural_->open(cfg, nerr)) {
                neural_active_ = true;
            } else if (cfg.allow_neural_fallback) {
                std::fprintf(stderr, "hydragen serve hybrid: neural drafter incompatible/unavailable (%s); "
                                     "falling back to zero-VRAM ngram (0 B VRAM)\n", nerr.c_str());
                std::fflush(stderr);
                neural_.reset();
                neural_active_ = false;
                fell_back_to_ngram_ = true;
            } else {
                err = nerr;
                return false;
            }
        }
    }

    // §v0.3.3 Stage B 4b: ONE boot line naming the ENGAGED pairing - the member that survived the
    // resolution above, not the one asked for (a refused neural member ends as "ngram only").
    const char* pairing = (fell_back_to_ngram_ || !neural_active_)
                              ? "ngram only"
                              : ((member == HybridNeuralMember::kMtp) ? "ngram+mtp" : "ngram+dflash2");
    std::fprintf(stderr, "hydragen serve hybrid: drafter pairing %s\n", pairing);
    std::fflush(stderr);

    open_ = true;
    return true;
}

bool HybridDrafterAdapter::bind_stream(int64_t stream_id, std::string& err) {
    if (!open_) { err = "hybrid drafter: not open"; return false; }
    streams_[stream_id] = StreamState{};
    if (!ngram_.bind_stream(stream_id, err)) return false;
    if (neural_active_ && neural_) {
        if (!neural_->bind_stream(stream_id, err)) {
            ngram_.unbind_stream(stream_id);
            streams_.erase(stream_id);
            return false;
        }
    }
    return true;
}

void HybridDrafterAdapter::unbind_stream(int64_t stream_id) {
    streams_.erase(stream_id);
    ngram_.unbind_stream(stream_id);
    if (neural_active_ && neural_) neural_->unbind_stream(stream_id);
}

// v0.3.5 V1.5: forward the stream's M-RoPE rotary shift to both members.  The hybrid's own StreamState holds
// only the round's draft ids and probabilities - nothing to shift - so it is pure plumbing here: the ngram
// member stages no stream positions and inherits the interface no-op, and the neural member takes the shift
// where it stages positions (until MtpAdapter overrides the hook itself, the base no-op keeps every tier's
// 0.3.4 behavior line for line).
void HybridDrafterAdapter::set_stream_mrope_delta(int64_t stream_id, int64_t delta) {
    ngram_.set_stream_mrope_delta(stream_id, delta);
    if (neural_active_ && neural_) neural_->set_stream_mrope_delta(stream_id, delta);
}

bool HybridDrafterAdapter::begin_turn(int64_t stream_id, const int32_t* prompt_tokens, int64_t n_tokens, int ring) {
    StreamState& st = streams_[stream_id];
    st.source = RoundSource::kNone;
    st.ngram_ids.clear();
    st.ngram_probs.clear();
    const bool g_adopted = ngram_.begin_turn(stream_id, prompt_tokens, n_tokens, ring);
    if (neural_active_ && neural_) {
        // Return the neural adapter's adoption status so serve never skips prompt tap backfill
        // when ngram adopted a cached transcript that the neural context ring does not hold.
        return neural_->begin_turn(stream_id, prompt_tokens, n_tokens, ring);
    }
    return g_adopted;
}

bool HybridDrafterAdapter::on_prefill_taps(int64_t stream_id, const int32_t* token_ids, int64_t n_tokens,
                                           int64_t pos0, const float* tap_rows, std::string& err, int ring) {
    if (!ngram_.on_prefill_taps(stream_id, token_ids, n_tokens, pos0, nullptr, err, ring)) return false;
    if (neural_active_ && neural_) {
        return neural_->on_prefill_taps(stream_id, token_ids, n_tokens, pos0, tap_rows, err, ring);
    }
    return true;
}

bool HybridDrafterAdapter::on_window_context(int64_t stream_id, const void* dev_tap_rows, const int32_t* token_ids,
                                             int64_t n_tokens, int64_t pos0, std::string& err, int ring) {
    if (!ngram_.on_window_context(stream_id, nullptr, token_ids, n_tokens, pos0, err, ring)) return false;
    if (neural_active_ && neural_) {
        return neural_->on_window_context(stream_id, dev_tap_rows, token_ids, n_tokens, pos0, err, ring);
    }
    return true;
}

void HybridDrafterAdapter::on_verified_tokens(int64_t stream_id, const int32_t* tokens,
                                              int64_t n_tokens, int64_t pos0) {
    ngram_.on_verified_tokens(stream_id, tokens, n_tokens, pos0);
    if (neural_active_ && neural_) {
        neural_->on_verified_tokens(stream_id, tokens, n_tokens, pos0);
    }
}

void HybridDrafterAdapter::set_multi_mode(bool multi) {
    ngram_.set_multi_mode(multi);
    if (neural_active_ && neural_) neural_->set_multi_mode(multi);
}

void HybridDrafterAdapter::set_ring_owner(int ring, int64_t stream_id) {
    ngram_.set_ring_owner(ring, stream_id);
    if (neural_active_ && neural_) neural_->set_ring_owner(ring, stream_id);
}

void HybridDrafterAdapter::invalidate_stream(int64_t stream_id) {
    auto it = streams_.find(stream_id);
    if (it != streams_.end()) {
        it->second.source = RoundSource::kNone;
        it->second.offer_tier = 0;
        it->second.ngram_ids.clear();
        it->second.ngram_probs.clear();
        it->second.neural_prefix_len = 0;
        it->second.chained_len = 0;
    }
    ngram_.invalidate_stream(stream_id);
    if (neural_active_ && neural_) neural_->invalidate_stream(stream_id);
}

void HybridDrafterAdapter::invalidate_all() {
    for (auto& kv : streams_) {
        kv.second.source = RoundSource::kNone;
        kv.second.offer_tier = 0;
        kv.second.ngram_ids.clear();
        kv.second.ngram_probs.clear();
        kv.second.neural_prefix_len = 0;
        kv.second.chained_len = 0;
    }
    ngram_.invalidate_all();
    if (neural_active_ && neural_) neural_->invalidate_all();
}

bool HybridDrafterAdapter::draft_launch(int64_t stream_id, const DraftLaunchInput& in, std::string& err) {
    if (!open_) { err = "hybrid drafter: not open"; return false; }
    StreamState& st = streams_[stream_id];
    st.source = RoundSource::kNone;
    st.ngram_ids.clear();
    st.ngram_probs.clear();
    st.offer_tier = 0;
    st.neural_prefix_len = 0;
    st.chained_len = 0;

    if (!neural_active_ || !neural_) {
        if (!ngram_.draft_launch(stream_id, in, err)) return false;
        int32_t tmp_ids[8] = {};
        float tmp_probs[8] = {};
        const int64_t got = ngram_.draft_finish(stream_id, tmp_ids, tmp_probs, 8, err);
        if (got < 0) return false;
        st.ngram_ids.assign(tmp_ids, tmp_ids + got);
        st.ngram_probs.assign(tmp_probs, tmp_probs + got);
        st.source = RoundSource::kNgram;
        ++ngram_rounds_;
        return true;
    }

    // 1. Always try zero-cost CPU NgramSuffixAdapter first (~2 us).
    DraftLaunchInput ngram_in = in;
    ngram_in.dev_tap_row = nullptr;
    ngram_in.pos0 = (in.dev_tap_row != nullptr) ? (in.pos0 + in.n_new) : in.pos0;
    ngram_in.n_new = 1;
    if (!ngram_.draft_launch(stream_id, ngram_in, err)) return false;

    int32_t tmp_ids[8] = {};
    float tmp_probs[8] = {};
    const int64_t got_ngram = ngram_.draft_finish(stream_id, tmp_ids, tmp_probs, 8, err);
    if (got_ngram < 0) return false;
    const int64_t match_len = ngram_.last_match_len(stream_id);

    // 2. Two-threshold arbitration (M11-C Phase 2b):
    //    - Tier 1 (Fast Skip): match_len >= skip_min_len_ (default 8) -> unmistakable verbatim block repeat;
    //      skip neural draft launch and keep neural ring warm via on_window_context.
    //    - Tier 2 (Async Neural Consensus): min_match_len_ <= match_len < skip_min_len_ (default 3..7) ->
    //      launch neural drafter asynchronously on cs_ (preserving Fix B overlap, 0 sync stall!) and adopt
    //      the n-gram continuation in draft_finish ONLY if neural's first token agrees (ngram_ids[0] == neural_ids[0]).
    //    - Tier 3 (Pure Neural): match_len < min_match_len_ or < 2 drafts -> pure neural round.
    if (skip_min_len_ > 0 && got_ngram >= 2 && match_len >= skip_min_len_) {
        if (in.dev_tap_row != nullptr && in.n_new > 0) {
            if (!neural_->on_window_context(stream_id, in.dev_tap_row, nullptr, in.n_new, in.pos0, err, in.ring)) {
                return false;
            }
        }
        // Forward the anchor token even when Tier-1 skips neural draft_launch so cell P is recorded
        // in the neural transcript (e.g. if Tier-1 fires on round 1 after prefill).
        if (!neural_->on_window_context(stream_id, nullptr, &in.anchor_token, 1, in.pos0 + in.n_new, err,
                                        in.ring)) {
            return false;
        }
        st.ngram_ids.assign(tmp_ids, tmp_ids + got_ngram);
        // v0.3.3 Stage A 3a-d: Tier 1 (fast skip) reports its own observed-acceptance EWMA instead of
        // the unearned 1.0f when opened with the SpecPilot posture; SpecPilot-off keeps 1.0f as shipped.
        st.ngram_probs.assign((size_t) got_ngram, calib_on_ ? (float) accept_ewma_t1_ : 1.0f);
        st.offer_tier = 1;
        st.source = RoundSource::kNgram;
        ++ngram_rounds_;
        return true;
    }

    if (got_ngram >= 2 && match_len >= min_match_len_) {
        st.ngram_ids.assign(tmp_ids, tmp_ids + got_ngram);
        // v0.3.3 Stage A 3a-d: Tier 2 (consensus) reports its own observed-acceptance EWMA; the round
        // observes through this tier's EWMA only when the consensus agrees (draft_finish keeps the
        // n-gram source) - a disagreement commits the neural drafts and observes nothing here.
        st.ngram_probs.assign((size_t) got_ngram, calib_on_ ? (float) accept_ewma_t2_ : 1.0f);
        st.offer_tier = 2;
        ngram_.on_commit_rollback(stream_id, 0, 0, nullptr, 0, 0, in.ring);
        if (!neural_->draft_launch(stream_id, in, err)) {
            st.ngram_ids.clear();
            st.ngram_probs.clear();
            return false;
        }
        st.source = RoundSource::kConsensus;
        return true;
    }

    // Tier 3 — Pure Neural: clear unused n-gram staged buffers and delegate to neural tier.
    ngram_.on_commit_rollback(stream_id, 0, 0, nullptr, 0, 0, in.ring);
    if (!neural_->draft_launch(stream_id, in, err)) return false;
    st.source = RoundSource::kNeural;
    ++neural_rounds_;
    return true;
}

int64_t HybridDrafterAdapter::maybe_chain_neural_tail(StreamState& st, int64_t stream_id,
                                                      int32_t* ids, float* probs,
                                                      int64_t got_neural, int64_t out_cap) {
    const int64_t target_cap = std::min<int64_t>(std::min<int64_t>(out_cap, 8),
                                                 max_draft_ > 0 ? max_draft_ : out_cap);
    if (!chain_on_ || got_neural < 1 || target_cap <= 1) return std::min(got_neural, out_cap);
    int64_t k_neural = 0;
    double cum = 1.0;
    const int64_t walk_lim = std::min(got_neural, target_cap);
    for (int64_t j = 0; j < walk_lim; ++j) {
        cum *= (probs ? (double) probs[j] : 1.0);
        if (cum < chain_conf_) break;
        ++k_neural;
    }
    if (k_neural < 1 || k_neural >= target_cap) return std::min(got_neural, out_cap);
    int32_t ext_ids[8] = {};
    const int64_t got_ext = ngram_.extend_tail(stream_id, ids, k_neural, target_cap - k_neural,
                                               chain_min_match_, ext_ids);
    if (got_ext < 1) return std::min(got_neural, out_cap);
    for (int64_t m = 0; m < got_ext; ++m) {
        ids[k_neural + m] = ext_ids[m];
        if (probs != nullptr) {
            probs[k_neural + m] = calib_on_ ? (float) accept_ewma_chain_ : 1.0f;
        }
    }
    st.neural_prefix_len = k_neural;
    st.chained_len = got_ext;
    ++chain_rounds_;
    return k_neural + got_ext;
}

int64_t HybridDrafterAdapter::draft_finish(int64_t stream_id, int32_t* out_ids, float* out_probs,
                                           int64_t out_cap, std::string& err) {
    if (!open_) { err = "hybrid drafter: not open"; return -1; }
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) return 0;
    StreamState& st = it->second;
    if (st.source == RoundSource::kConsensus && neural_active_ && neural_) {
        int32_t n_ids[8] = {};
        float n_probs[8] = {};
        const int64_t got_neural = neural_->draft_finish(stream_id, n_ids, n_probs, 8, err);
        if (got_neural < 0) return -1;
        if (got_neural >= 1 && !st.ngram_ids.empty() && st.ngram_ids[0] == n_ids[0]) {
            const int64_t count = std::min<int64_t>(out_cap, (int64_t) st.ngram_ids.size());
            for (int64_t j = 0; j < count; ++j) {
                if (out_ids) out_ids[j] = st.ngram_ids[(size_t) j];
                if (out_probs) out_probs[j] = st.ngram_probs[(size_t) j];
            }
            st.source = RoundSource::kNgram;
            ++ngram_rounds_;
            return count;
        }
        const int64_t count = maybe_chain_neural_tail(st, stream_id, n_ids, n_probs, got_neural, out_cap);
        for (int64_t j = 0; j < count; ++j) {
            if (out_ids) out_ids[j] = n_ids[j];
            if (out_probs) out_probs[j] = n_probs[j];
        }
        st.ngram_ids.clear();
        st.ngram_probs.clear();
        st.source = RoundSource::kNeural;
        ++neural_rounds_;
        return count;
    }
    if (st.source == RoundSource::kNgram) {
        const int64_t count = std::min<int64_t>(out_cap, (int64_t) st.ngram_ids.size());
        for (int64_t j = 0; j < count; ++j) {
            if (out_ids) out_ids[j] = st.ngram_ids[(size_t) j];
            if (out_probs) out_probs[j] = st.ngram_probs[(size_t) j];
        }
        return count;
    }
    if (st.source == RoundSource::kNeural && neural_active_ && neural_) {
        int32_t n_ids[8] = {};
        float n_probs[8] = {};
        const int64_t n_cap = std::min<int64_t>(out_cap, 8);
        const int64_t got_neural = neural_->draft_finish(stream_id, n_ids, n_probs, n_cap, err);
        if (got_neural < 0) return -1;
        const int64_t count = maybe_chain_neural_tail(st, stream_id, n_ids, n_probs, got_neural, out_cap);
        for (int64_t j = 0; j < count; ++j) {
            if (out_ids) out_ids[j] = n_ids[j];
            if (out_probs) out_probs[j] = n_probs[j];
        }
        return count;
    }
    return 0;
}

const DraftStepDist* HybridDrafterAdapter::step_dist(int64_t stream_id, int step) const {
    if (!neural_active_ || !neural_) return nullptr;
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) return nullptr;
    const StreamState& st = it->second;
    // G13: only pure-neural steps carry the neural proposal distribution; ngram rounds and chained
    // ngram-tail tokens must return nullptr so verify treats them as deterministic q = 1.0.
    if (st.source != RoundSource::kNeural) return nullptr;
    if (st.chained_len > 0 && step >= st.neural_prefix_len) return nullptr;
    return neural_->step_dist(stream_id, step);
}

void HybridDrafterAdapter::on_commit_rollback(int64_t stream_id, int64_t proposed, int64_t accepted,
                                              const int32_t* committed_tokens, int64_t n_committed,
                                              int64_t pos_first_emitted, int ring) {
    proposed_total_ += proposed;
    accepted_total_ += accepted;
    auto it = streams_.find(stream_id);
    const RoundSource src = (it != streams_.end()) ? it->second.source : RoundSource::kNone;
    const uint8_t offer_tier = (it != streams_.end()) ? it->second.offer_tier : 0;
    const int64_t neural_prefix_len = (it != streams_.end()) ? it->second.neural_prefix_len : 0;
    const int64_t chained_len = (it != streams_.end()) ? it->second.chained_len : 0;
    if (it != streams_.end()) {
        it->second.source = RoundSource::kNone;
        it->second.offer_tier = 0;
        it->second.ngram_ids.clear();
        it->second.ngram_probs.clear();
        it->second.neural_prefix_len = 0;
        it->second.chained_len = 0;
    }
    // v0.3.3 Stage A 3a-d: per-tier acceptance observation.  A round's n-gram drafts reached the
    // verifier only when the round ended on the n-gram source: Tier 1 keeps kNgram, Tier 2 keeps it
    // exactly when the consensus agreed (draft_finish rewrote the source to kNgram).  A Tier-2
    // disagreement commits the neural drafts and observes nothing here; the pure-ngram path
    // (offer_tier 0) observes through the sub-adapter's own EWMA in the fold below.
    if (src == RoundSource::kNgram) {
        if (offer_tier == 1) accept_ewma_t1_ = acceptance_ewma_step(accept_ewma_t1_, proposed, accepted);
        else if (offer_tier == 2) accept_ewma_t2_ = acceptance_ewma_step(accept_ewma_t2_, proposed, accepted);
    }

    if ((src == RoundSource::kNeural || src == RoundSource::kConsensus) && neural_active_ && neural_) {
        if (chained_len > 0 && neural_prefix_len > 0) {
            const int64_t n_prop = std::min(proposed, neural_prefix_len);
            const int64_t n_acc = std::min(accepted, n_prop);
            const int64_t c_prop = std::max<int64_t>(0, proposed - neural_prefix_len);
            const int64_t c_acc = (accepted > neural_prefix_len)
                                      ? std::min(c_prop, accepted - neural_prefix_len)
                                      : 0;
            chain_proposed_ += c_prop;
            chain_accepted_ += c_acc;
            if (c_prop > 0 && accepted >= neural_prefix_len) {
                accept_ewma_chain_ = acceptance_ewma_step(accept_ewma_chain_, c_prop, c_acc);
            }
            neural_->on_commit_rollback(stream_id, n_prop, n_acc, committed_tokens, n_committed,
                                        pos_first_emitted, ring);
            ngram_.on_commit_rollback(stream_id, 0, 0, committed_tokens, n_committed,
                                      pos_first_emitted, ring);
        } else {
            neural_->on_commit_rollback(stream_id, proposed, accepted, committed_tokens, n_committed,
                                        pos_first_emitted, ring);
            ngram_.on_commit_rollback(stream_id, 0, 0, committed_tokens, n_committed,
                                      pos_first_emitted, ring);
        }
    } else {
        ngram_.on_commit_rollback(stream_id, proposed, accepted, committed_tokens, n_committed,
                                  pos_first_emitted, ring);
        if (neural_active_ && neural_) {
            neural_->on_commit_rollback(stream_id, 0, 0, committed_tokens, n_committed,
                                        pos_first_emitted, ring);
        }
    }
}

uint64_t HybridDrafterAdapter::vram_bytes() const {
    return (neural_active_ && neural_) ? neural_->vram_bytes() : 0;
}

const char* HybridDrafterAdapter::head_mode() const {
    return (neural_active_ && neural_) ? neural_->head_mode() : "none";
}

SpecCensus HybridDrafterAdapter::census() const {
    const SpecCensus gc = ngram_.census();
    if (!neural_active_ || !neural_) {
        SpecCensus c = gc;
        c.rounds = ngram_rounds_;
        c.proposed = proposed_total_;
        c.accepted = accepted_total_;
        c.hybrid_ngram_rounds = ngram_rounds_;
        c.hybrid_neural_rounds = 0;
        c.hybrid_chain_rounds = chain_rounds_;
        c.hybrid_chain_proposed = chain_proposed_;
        c.hybrid_chain_accepted = chain_accepted_;
        c.ngram_corpus_hits = gc.ngram_corpus_hits;
        c.ngram_corpus_tokens = gc.ngram_corpus_tokens;
        return c;
    }
    const SpecCensus nc = neural_->census();
    SpecCensus c = nc;
    c.rounds = ngram_rounds_ + neural_rounds_;
    c.proposed = proposed_total_;
    c.accepted = accepted_total_;
    c.ms_draft = gc.ms_draft + nc.ms_draft;
    c.hybrid_ngram_rounds = ngram_rounds_;
    c.hybrid_neural_rounds = neural_rounds_;
    c.hybrid_chain_rounds = chain_rounds_;
    c.hybrid_chain_proposed = chain_proposed_;
    c.hybrid_chain_accepted = chain_accepted_;
    c.ngram_corpus_hits = gc.ngram_corpus_hits;
    c.ngram_corpus_tokens = gc.ngram_corpus_tokens;
    return c;
}

bool HybridDrafterAdapter::reload_weights(const std::string& path, std::string& err) {
    if (!neural_active_ || !neural_) {
        err = "hybrid drafter: no active neural drafter for reload_weights";
        return false;
    }
    return neural_->reload_weights(path, err);
}

int64_t HybridDrafterAdapter::reload_count() const {
    return (neural_active_ && neural_) ? neural_->reload_count() : 0;
}

void HybridDrafterAdapter::set_draft_conf(float c) {
    const float clamped = std::clamp(c, 0.0f, 1.0f);
    draft_conf_ = clamped;
    if (neural_) neural_->set_draft_conf(clamped);
    if (chain_conf_auto_) {
        chain_conf_ = std::max(0.25, (double) clamped + 0.08);
    }
}

float HybridDrafterAdapter::draft_conf() const {
    return draft_conf_;
}

// §v0.3.3 Stage B 4b: the MTP residency facts ride the active neural member - the MTP adapter answers
// with its resolved residency; dflash2 and the not-present default answer with the defaulted struct,
// so every non-MTP pairing keeps the pre-4b census surface.
MtpCensusFacts HybridDrafterAdapter::mtp_census() const {
    return (neural_active_ && neural_) ? neural_->mtp_census() : MtpCensusFacts{};
}

// §v0.3.3 Stage A 3b (S2-MoE lossless miss gate): the per-stream miss EWMA folds into the hybrid's
// own per-stream state (the same StreamState the tier attribution lives in), alpha 0.25 (one EWMA
// family), independent of which tier staged the round - the miss rate is the expert tier's signal,
// not the drafter's.  An unbound stream has nothing to fold; pool_ms_per_row is engine-level
// telemetry serve keeps and the census reports.
void HybridDrafterAdapter::note_window_telemetry(int64_t stream_id, double miss_rate, double) {
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) return;
    it->second.miss_ewma = miss_rate_ewma_step(it->second.miss_ewma, miss_rate);
}

double HybridDrafterAdapter::stream_miss_ewma(int64_t stream_id) const {
    auto it = streams_.find(stream_id);
    return it == streams_.end() ? kMissEwmaPrior : it->second.miss_ewma;
}

void register_hybrid_drafter() {
    DrafterRegistry::instance().register_drafter("hybrid", []() {
        return std::make_unique<HybridDrafterAdapter>();
    });
}

}  // namespace hydragen
