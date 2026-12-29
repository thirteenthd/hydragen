// engine/src/hydragen/ngram_suffix_adapter.cpp - Zero-VRAM model-agnostic NgramSuffixAdapter (M11-B).
#include "hydragen/ngram_suffix_adapter.hpp"
#include "hydragen/hg_env.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace hydragen {

NgramSuffixAdapter::NgramSuffixAdapter(int n_min, int n_max, int max_draft, size_t max_history)
    : n_min_(std::max(1, n_min)),
      n_max_(std::max(std::max(1, n_min), n_max)),
      max_draft_(std::max(1, std::min(7, max_draft))),
      max_history_(std::max<size_t>(64, max_history)) {}

TapSpec NgramSuffixAdapter::taps() const {
    TapSpec ts;
    ts.hidden_states = false;
    ts.needs_vocab_taps = false;
    ts.max_draft_tokens = max_draft_;
    ts.ctx_window = 0;
    ts.tap_row_floats = 0;
    ts.max_rings = 0;                // unbounded per-stream transcripts
    ts.supports_async_overlap = false;
    return ts;
}

bool NgramSuffixAdapter::open(const DrafterOpenConfig& cfg, std::string&) {
    if (cfg.max_draft > 0) {
        max_draft_ = (int) std::max<int64_t>(1, std::min<int64_t>(7, cfg.max_draft));
    }
    // v0.3.3 Stage A 3a-d: the acceptance calibration arms with the SpecPilot posture (the flag serve
    // passes at open).  With SpecPilot off the adapter keeps reporting 1.0f exactly as shipped.
    calib_on_ = cfg.multi_mode_support;
    accept_ewma_ = kAcceptancePrior;
    corpus_on_ = hg_ngram_corpus_on();
    corpus_cap_ = (size_t) std::max<long long>(256, hg_ngram_corpus_cap());
    corpus_tokens_.clear();
    corpus_last_stream_ = -1;
    corpus_last_end_pos_ = -1;
    corpus_hits_ = 0;
    corpus_tokens_proposed_ = 0;
    open_ = true;
    return true;
}

bool NgramSuffixAdapter::bind_stream(int64_t stream_id, std::string&) {
    streams_[stream_id] = StreamTranscript{};
    return true;
}

void NgramSuffixAdapter::unbind_stream(int64_t stream_id) {
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) return;
    if (!it->second.tokens.empty() && it->second.base_pos == 0) {
        cached_transcripts_.push_front(std::move(it->second.tokens));
        while (cached_transcripts_.size() > kMaxCachedTranscripts) cached_transcripts_.pop_back();
    }
    streams_.erase(it);
}

void NgramSuffixAdapter::trim_history(StreamTranscript& st) {
    if (st.tokens.size() <= max_history_) return;
    const size_t drop = st.tokens.size() - max_history_;
    st.tokens.erase(st.tokens.begin(), st.tokens.begin() + (std::ptrdiff_t) drop);
    st.base_pos += (int64_t) drop;
}

void NgramSuffixAdapter::append_at(StreamTranscript& st, const int32_t* toks, int64_t count, int64_t pos0) {
    if (!toks || count <= 0) return;
    if (pos0 < st.base_pos) {
        const int64_t skip = st.base_pos - pos0;
        if (skip >= count) return;
        toks += skip;
        count -= skip;
        pos0 = st.base_pos;
    }
    const int64_t rel = pos0 - st.base_pos;
    if (rel <= (int64_t) st.tokens.size()) {
        // Truncate any rejected/stale tail past pos0 before appending committed tokens.
        st.tokens.resize((size_t) rel);
        st.tokens.insert(st.tokens.end(), toks, toks + count);
        ctx_rows_ += count;
    } else {
        // Non-contiguous jump: reset sliding window anchored at pos0.
        st.tokens.assign(toks, toks + count);
        st.base_pos = pos0;
        ctx_rows_ += count;
    }
    trim_history(st);
}

void NgramSuffixAdapter::append_corpus_verified(int64_t stream_id, const int32_t* toks,
                                                int64_t count, int64_t pos0) {
    if (!corpus_on_ || !toks || count <= 0) return;
    if (stream_id == corpus_last_stream_ && corpus_last_end_pos_ >= 0) {
        if (pos0 < corpus_last_end_pos_) {
            const int64_t skip = corpus_last_end_pos_ - pos0;
            if (skip >= count) return;
            toks += skip;
            count -= skip;
            pos0 += skip;
        }
        if (pos0 != corpus_last_end_pos_) {
            if (!corpus_tokens_.empty() && corpus_tokens_.back() != -1) {
                corpus_tokens_.push_back(-1);
            }
        }
    } else {
        if (!corpus_tokens_.empty() && corpus_tokens_.back() != -1) {
            corpus_tokens_.push_back(-1);
        }
    }
    for (int64_t i = 0; i < count; ++i) {
        if (toks[i] >= 0) corpus_tokens_.push_back(toks[i]);
    }
    corpus_last_stream_ = stream_id;
    corpus_last_end_pos_ = pos0 + count;
    if (corpus_tokens_.size() > corpus_cap_) {
        const size_t drop = std::min(corpus_tokens_.size(),
                                     std::max<size_t>(corpus_tokens_.size() - corpus_cap_, corpus_cap_ / 4));
        corpus_tokens_.erase(corpus_tokens_.begin(), corpus_tokens_.begin() + (std::ptrdiff_t) drop);
    }
}

void NgramSuffixAdapter::on_verified_tokens(int64_t stream_id, const int32_t* tokens,
                                            int64_t n_tokens, int64_t pos0) {
    if (!tokens || n_tokens <= 0) return;
    append_corpus_verified(stream_id, tokens, n_tokens, pos0);
}

bool NgramSuffixAdapter::begin_turn(int64_t stream_id, const int32_t* prompt_tokens, int64_t n_tokens, int) {
    StreamTranscript& st = streams_[stream_id];
    st.staged_ids.clear();
    st.staged_probs.clear();
    st.last_match_len = 0;
    if (!prompt_tokens || n_tokens <= 0) {
        st.tokens.clear();
        st.base_pos = 0;
        ++turn_resets_;
        return false;
    }

    auto compute_lcp = [&](const std::vector<int32_t>& prev) -> size_t {
        const size_t lim = std::min<size_t>(prev.size(), (size_t) n_tokens);
        size_t lcp = 0;
        while (lcp < lim && prev[lcp] == prompt_tokens[lcp]) ++lcp;
        return lcp;
    };

    // 1. Check active stream transcript (multi-turn without unbind).
    if (!st.tokens.empty() && st.base_pos == 0) {
        const size_t lcp = compute_lcp(st.tokens);
        if (lcp > 0) {
            st.tokens.resize(lcp);
            if ((int64_t) lcp < n_tokens) {
                st.tokens.insert(st.tokens.end(), prompt_tokens + lcp, prompt_tokens + n_tokens);
                ctx_rows_ += (n_tokens - (int64_t) lcp);
            }
            trim_history(st);
            ++ring_adopts_;
            return true;
        }
    }

    // 2. Check recently unbound transcripts (multi-turn across end_slot -> unbind -> bind).
    size_t best_idx = cached_transcripts_.size();
    size_t best_lcp = 0;
    for (size_t i = 0; i < cached_transcripts_.size(); ++i) {
        const size_t lcp = compute_lcp(cached_transcripts_[i]);
        if (lcp > best_lcp) {
            best_lcp = lcp;
            best_idx = i;
        }
    }
    if (best_lcp > 0 && best_idx < cached_transcripts_.size()) {
        st.tokens = cached_transcripts_[best_idx];
        st.base_pos = 0;
        st.tokens.resize(best_lcp);
        if ((int64_t) best_lcp < n_tokens) {
            st.tokens.insert(st.tokens.end(), prompt_tokens + best_lcp, prompt_tokens + n_tokens);
            ctx_rows_ += (n_tokens - (int64_t) best_lcp);
        }
        trim_history(st);
        ++ring_adopts_;
        return true;
    }

    // 3. Cold turn reset.
    if ((size_t) n_tokens > max_history_) {
        const int64_t drop = n_tokens - (int64_t) max_history_;
        st.tokens.assign(prompt_tokens + drop, prompt_tokens + n_tokens);
        st.base_pos = drop;
    } else {
        st.tokens.assign(prompt_tokens, prompt_tokens + n_tokens);
        st.base_pos = 0;
    }
    ctx_rows_ += n_tokens;
    ++turn_resets_;
    return false;
}

bool NgramSuffixAdapter::on_prefill_taps(int64_t stream_id, const int32_t* token_ids, int64_t n_tokens,
                                         int64_t pos0, const float*, std::string&, int) {
    if (!token_ids || n_tokens <= 0) return true;
    StreamTranscript& st = streams_[stream_id];
    // Avoid overwriting if begin_turn already populated [pos0, pos0 + n_tokens).
    if (pos0 + n_tokens <= st.base_pos + (int64_t) st.tokens.size()) return true;
    append_at(st, token_ids, n_tokens, pos0);
    return true;
}

bool NgramSuffixAdapter::on_window_context(int64_t stream_id, const void*, const int32_t* token_ids,
                                           int64_t n_tokens, int64_t pos0, std::string&, int) {
    if (!token_ids || n_tokens <= 0) return true;
    StreamTranscript& st = streams_[stream_id];
    if (pos0 + n_tokens <= st.base_pos + (int64_t) st.tokens.size()) return true;
    append_at(st, token_ids, n_tokens, pos0);
    return true;
}

void NgramSuffixAdapter::invalidate_stream(int64_t stream_id) {
    auto it = streams_.find(stream_id);
    if (it != streams_.end()) {
        it->second.tokens.clear();
        it->second.base_pos = 0;
        it->second.staged_ids.clear();
        it->second.staged_probs.clear();
        it->second.last_match_len = 0;
    }
    ++ring_invalidations_;
}

void NgramSuffixAdapter::invalidate_all() {
    for (auto& kv : streams_) {
        kv.second.tokens.clear();
        kv.second.base_pos = 0;
        kv.second.staged_ids.clear();
        kv.second.staged_probs.clear();
        kv.second.last_match_len = 0;
    }
    cached_transcripts_.clear();
    ++ring_invalidations_;
}

bool NgramSuffixAdapter::draft_launch(int64_t stream_id, const DraftLaunchInput& in, std::string& err) {
    if (!open_) { err = "ngram adapter: not open"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    StreamTranscript& st = streams_[stream_id];
    st.staged_ids.clear();
    st.staged_probs.clear();
    st.last_match_len = 0;

    // Synchronize anchor token at logical position in.pos0 so the suffix ending with anchor_token is present.
    if (in.anchor_token >= 0) {
        const int64_t end_pos = st.base_pos + (int64_t) st.tokens.size();
        if (in.pos0 == end_pos) {
            st.tokens.push_back(in.anchor_token);
            trim_history(st);
        } else if (in.pos0 >= st.base_pos && in.pos0 < end_pos) {
            const size_t idx = (size_t) (in.pos0 - st.base_pos);
            st.tokens.resize(idx + 1);
            st.tokens[idx] = in.anchor_token;
        }
    }

    const int64_t k_lim = in.max_draft > 0
        ? std::min<int64_t>(in.max_draft, (int64_t) max_draft_)
        : (int64_t) max_draft_;
    const size_t len = st.tokens.size();
    bool matched = false;
    if (k_lim > 0 && len >= (size_t) (n_min_ + 1)) {
        const int max_n = std::min<int>(n_max_, (int) (len - 1));
        const int32_t* data = st.tokens.data();
        for (int n = max_n; n >= n_min_ && !matched; --n) {
            const int32_t* needle = data + (len - (size_t) n);
            const int32_t last_tok = needle[n - 1];
            // Search backward from most recent strictly earlier position that has >= 1 continuation token.
            for (size_t start = len - (size_t) n; start-- > 0; ) {
                if (data[start + (size_t) n - 1] != last_tok) continue;
                if (n > 1 && std::memcmp(data + start, needle, (size_t) (n - 1) * sizeof(int32_t)) != 0) continue;
                // Longest suffix + most recent match found. Propose up to k_lim continuation tokens
                // (LZ77-style extension across newly proposed tokens handles short periodic loops cleanly).
                const size_t cont_start = start + (size_t) n;
                for (int64_t j = 0; j < k_lim; ++j) {
                    const size_t src = cont_start + (size_t) j;
                    int32_t tok = -1;
                    if (src < len) {
                        tok = data[src];
                    } else {
                        const size_t ext = src - len;
                        if (ext < st.staged_ids.size()) tok = st.staged_ids[ext];
                        else break;
                    }
                    st.staged_ids.push_back(tok);
                    // v0.3.3 Stage A 3a-d: the calibrated adapter reports its observed-acceptance EWMA
                    // instead of the unearned 1.0f; SpecPilot-off keeps the shipped certainty.
                    st.staged_probs.push_back(calib_on_ ? (float) accept_ewma_ : 1.0f);
                }
                st.last_match_len = (int64_t) n;
                matched = true;
                break;
            }
        }
    }
    // M16 Priority 2: secondary lookup in the cross-slot verified reply corpus ring.
    if (!matched && k_lim > 0 && corpus_on_ && !corpus_tokens_.empty()) {
        const int min_cn = std::max(n_min_, 3);
        if (len >= (size_t) min_cn) {
            const int max_cn = std::min<int>(n_max_, (int) len);
            const int32_t* data = st.tokens.data();
            const size_t clen = corpus_tokens_.size();
            const int32_t* cdata = corpus_tokens_.data();
            for (int n = max_cn; n >= min_cn && !matched; --n) {
                if (clen <= (size_t) n) continue;
                const int32_t* needle = data + (len - (size_t) n);
                bool valid_needle = true;
                for (int k = 0; k < n; ++k) {
                    if (needle[k] < 0) { valid_needle = false; break; }
                }
                if (!valid_needle) continue;
                const int32_t last_tok = needle[n - 1];
                for (size_t start = clen - (size_t) n; start-- > 0; ) {
                    if (cdata[start + (size_t) n - 1] != last_tok) continue;
                    if (n > 1 && std::memcmp(cdata + start, needle, (size_t) (n - 1) * sizeof(int32_t)) != 0) continue;
                    const size_t cont_start = start + (size_t) n;
                    if (cont_start >= clen || cdata[cont_start] < 0) continue;
                    for (int64_t j = 0; j < k_lim; ++j) {
                        const size_t src = cont_start + (size_t) j;
                        if (src >= clen || cdata[src] < 0) break;
                        st.staged_ids.push_back(cdata[src]);
                        st.staged_probs.push_back(calib_on_ ? (float) accept_ewma_ : 1.0f);
                    }
                    if (!st.staged_ids.empty()) {
                        st.last_match_len = (int64_t) n;
                        ++corpus_hits_;
                        corpus_tokens_proposed_ += (int64_t) st.staged_ids.size();
                        matched = true;
                        break;
                    }
                }
            }
        }
    }
    ++rounds_;
    const auto t1 = std::chrono::steady_clock::now();
    ms_draft_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

int64_t NgramSuffixAdapter::draft_finish(int64_t stream_id, int32_t* out_ids, float* out_probs,
                                         int64_t out_cap, std::string& err) {
    if (!open_) { err = "ngram adapter: not open"; return -1; }
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) return 0;
    const auto& ids = it->second.staged_ids;
    const auto& probs = it->second.staged_probs;
    const int64_t count = std::min<int64_t>(out_cap, (int64_t) ids.size());
    for (int64_t j = 0; j < count; ++j) {
        if (out_ids) out_ids[j] = ids[(size_t) j];
        if (out_probs) out_probs[j] = probs[(size_t) j];
    }
    return count;
}

int64_t NgramSuffixAdapter::extend_tail(int64_t stream_id, const int32_t* neural_prefix, int64_t n_neural,
                                        int64_t max_extra, int64_t min_match_len, int32_t* out_ids,
                                        bool* from_corpus_out) {
    if (from_corpus_out) *from_corpus_out = false;
    if (!open_ || !neural_prefix || n_neural < 1 || max_extra < 1 || !out_ids) return 0;

    const int v_cap = std::min<int>(32, n_max_);
    if (v_cap < 1) return 0;
    int32_t vbuf[32] = {};
    int v_len = 0;

    auto it = streams_.find(stream_id);
    if (n_neural >= v_cap) {
        std::memcpy(vbuf, neural_prefix + (n_neural - v_cap), (size_t) v_cap * sizeof(int32_t));
        v_len = v_cap;
    } else {
        const int need_prev = v_cap - (int) n_neural;
        if (it != streams_.end() && !it->second.tokens.empty()) {
            const auto& st_toks = it->second.tokens;
            const size_t take = std::min<size_t>(st_toks.size(), (size_t) need_prev);
            std::memcpy(vbuf, st_toks.data() + (st_toks.size() - take), take * sizeof(int32_t));
            v_len = (int) take;
        }
        std::memcpy(vbuf + v_len, neural_prefix, (size_t) n_neural * sizeof(int32_t));
        v_len += (int) n_neural;
    }

    const int min_n = (int) std::max<int64_t>(2, min_match_len);
    if (v_len < min_n) return 0;

    // Priority 1: per-stream verified transcript (strictly read-only).
    if (it != streams_.end()) {
        const auto& st_toks = it->second.tokens;
        const size_t len = st_toks.size();
        if (len >= (size_t) min_n) {
            const int32_t* data = st_toks.data();
            const int max_n = std::min<int>(n_max_, v_len);
            for (int n = max_n; n >= min_n; --n) {
                if (len <= (size_t) n) continue;
                const int32_t* needle = vbuf + (v_len - n);
                const int32_t last_tok = needle[n - 1];
                for (size_t start = len - (size_t) n; start-- > 0; ) {
                    if (data[start + (size_t) n - 1] != last_tok) continue;
                    if (n > 1 && std::memcmp(data + start, needle, (size_t) (n - 1) * sizeof(int32_t)) != 0) continue;
                    const size_t cont_start = start + (size_t) n;
                    int64_t got = 0;
                    for (; got < max_extra && (cont_start + (size_t) got) < len; ++got) {
                        out_ids[got] = data[cont_start + (size_t) got];
                    }
                    if (got >= 1) return got;
                }
            }
        }
    }

    // Priority 2: cross-slot verified reply corpus ring (strictly read-only, never cross -1 sentinel).
    if (corpus_on_ && !corpus_tokens_.empty()) {
        const int min_cn = std::max(min_n, 3);
        if (v_len >= min_cn) {
            const size_t clen = corpus_tokens_.size();
            const int32_t* cdata = corpus_tokens_.data();
            const int max_cn = std::min<int>(n_max_, v_len);
            for (int n = max_cn; n >= min_cn; --n) {
                if (clen <= (size_t) n) continue;
                const int32_t* needle = vbuf + (v_len - n);
                bool valid_needle = true;
                for (int k = 0; k < n; ++k) {
                    if (needle[k] < 0) { valid_needle = false; break; }
                }
                if (!valid_needle) continue;
                const int32_t last_tok = needle[n - 1];
                for (size_t start = clen - (size_t) n; start-- > 0; ) {
                    if (cdata[start + (size_t) n - 1] != last_tok) continue;
                    if (n > 1 && std::memcmp(cdata + start, needle, (size_t) (n - 1) * sizeof(int32_t)) != 0) continue;
                    const size_t cont_start = start + (size_t) n;
                    if (cont_start >= clen || cdata[cont_start] < 0) continue;
                    int64_t got = 0;
                    for (; got < max_extra; ++got) {
                        const size_t src = cont_start + (size_t) got;
                        if (src >= clen || cdata[src] < 0) break;
                        out_ids[got] = cdata[src];
                    }
                    if (got >= 1) {
                        ++corpus_hits_;
                        corpus_tokens_proposed_ += got;
                        if (from_corpus_out) *from_corpus_out = true;
                        return got;
                    }
                }
            }
        }
    }

    return 0;
}

void NgramSuffixAdapter::on_commit_rollback(int64_t stream_id, int64_t proposed, int64_t accepted,
                                            const int32_t* committed_tokens, int64_t n_committed,
                                            int64_t pos_first_emitted, int) {
    proposed_ += proposed;
    accepted_ += accepted;
    // v0.3.3 Stage A 3a-d: fold this round's observed acceptance into the EWMA.  A round that offered
    // nothing observes nothing (the hybrid's tier-2/3 bookkeeping commits pass proposed == 0).  Folded
    // in both postures; only the reported probability is gated on the SpecPilot posture.
    accept_ewma_ = acceptance_ewma_step(accept_ewma_, proposed, accepted);
    if (committed_tokens && n_committed > 0) {
        append_corpus_verified(stream_id, committed_tokens, n_committed, pos_first_emitted);
    }
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) return;
    it->second.staged_ids.clear();
    it->second.staged_probs.clear();
    if (committed_tokens && n_committed > 0) {
        append_at(it->second, committed_tokens, n_committed, pos_first_emitted);
    }
}

SpecCensus NgramSuffixAdapter::census() const {
    SpecCensus c;
    c.rounds = rounds_;
    c.proposed = proposed_;
    c.accepted = accepted_;
    c.ring_adopts = ring_adopts_;
    c.turn_resets = turn_resets_;
    c.ring_invalidations = ring_invalidations_;
    c.ctx_rows = ctx_rows_;
    c.graph_nodes = 0;
    c.graph_wait_nodes = 0;
    c.ms_draft = ms_draft_;
    c.ms_ctx = 0.0;
    c.ms_capture = 0.0;
    c.hidden_dim = 0;
    c.vocab_head_active = false;
    c.ngram_corpus_hits = corpus_hits_;
    c.ngram_corpus_tokens = corpus_tokens_proposed_;
    return c;
}

// §v0.3.3 Stage A 3b (S2-MoE lossless miss gate): the per-stream miss EWMA folds here - the same
// per-stream state (StreamTranscript) the acceptance calibration lives in, alpha 0.25 (one EWMA
// family).  An unbound stream has nothing to fold; pool_ms_per_row is engine-level telemetry the
// adapter records nowhere of its own (serve keeps the engine EWMA and the census readout).
void NgramSuffixAdapter::note_window_telemetry(int64_t stream_id, double miss_rate, double) {
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) return;
    it->second.miss_ewma = miss_rate_ewma_step(it->second.miss_ewma, miss_rate);
}

double NgramSuffixAdapter::stream_miss_ewma(int64_t stream_id) const {
    auto it = streams_.find(stream_id);
    return it == streams_.end() ? kMissEwmaPrior : it->second.miss_ewma;
}

int64_t NgramSuffixAdapter::stream_transcript_len(int64_t stream_id) const {
    auto it = streams_.find(stream_id);
    return it == streams_.end() ? 0 : (int64_t) it->second.tokens.size();
}

int64_t NgramSuffixAdapter::last_match_len(int64_t stream_id) const {
    auto it = streams_.find(stream_id);
    return it == streams_.end() ? 0 : it->second.last_match_len;
}

void register_ngram_suffix_drafter() {
    DrafterRegistry::instance().register_drafter("ngram", []() {
        return std::make_unique<NgramSuffixAdapter>();
    });
}

}  // namespace hydragen
