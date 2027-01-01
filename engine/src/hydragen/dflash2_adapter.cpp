// engine/src/hydragen/dflash2_adapter.cpp - Dflash2Adapter + M8 S1 auto-tier policy (M11-A2).
#include "hydragen/dflash2_adapter.hpp"
#include "hydragen/dflash2_drafter.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <unordered_map>
#include <unordered_set>

namespace hydragen {

namespace {

std::string lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& ch : out) ch = (char) std::tolower((unsigned char) ch);
    return out;
}

const char* arch_family_str(ArchFamily f) {
    switch (f) {
        case ArchFamily::kQwen4Exp:  return "qwen4exp";
        case ArchFamily::kQwen35Moe: return "qwen35moe";
        default:                     return "unknown";
    }
}

bool regular_file_exists(const std::filesystem::path& p) {
    std::error_code ec;
    return !p.empty() && std::filesystem::is_regular_file(p, ec);
}

bool vocab_file_fits_target(const std::string& path, int64_t vocab_size) {
    if (vocab_size <= 0) return true;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    int32_t v = 0;
    size_t count = 0;
    bool ok = true;
    while (std::fread(&v, 4, 1, f) == 1) {
        if (v < 0 || (int64_t) v >= vocab_size) { ok = false; break; }
        ++count;
    }
    std::fclose(f);
    return ok && count > 0;
}

std::string tap_list_str(const std::vector<int64_t>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(v[i]);
    }
    return s.empty() ? "(none)" : s;
}

}  // namespace

DraftVocabResolution resolve_draft_vocab_path(const std::string& explicit_arg,
                                              int64_t total_vram_mib,
                                              const std::string& draft_model_path,
                                              const std::string& exe_dir) {
    DraftVocabResolution res;
    if (!explicit_arg.empty()) {
        const std::string low = lower_ascii(explicit_arg);
        if (low == "none" || low == "0" || low == "off" || low == "false") {
            res.explicitly_disabled = true;
            return res;
        }
        res.path = explicit_arg;
        res.explicit_override = true;
        return res;
    }
    // S1 auto-tier threshold: >= 16 GB GPUs (15360 MiB to account for driver-reported VRAM on 16 GB cards).
    // < 16 GB GPUs (e.g. 12 GB RTX 3080 Ti at ~12155 MiB) keep --draft-vocab OFF by default (opt-in).
    constexpr int64_t kAutoTierMinVramMib = 15360;
    if (total_vram_mib < kAutoTierMinVramMib) return res;

    namespace fs = std::filesystem;
    std::vector<fs::path> candidates;
    if (!draft_model_path.empty()) {
        const fs::path dm(draft_model_path);
        if (dm.has_parent_path()) candidates.push_back(dm.parent_path() / "draft_vocab.bin");
    }
    candidates.push_back(fs::path("engine") / "data" / "draft_vocab.bin");
    candidates.push_back(fs::path("data") / "draft_vocab.bin");
    if (!exe_dir.empty()) {
        const fs::path ed(exe_dir);
        candidates.push_back(ed / "draft_vocab.bin");
        candidates.push_back(ed / "data" / "draft_vocab.bin");
        candidates.push_back(ed / "engine" / "data" / "draft_vocab.bin");
        candidates.push_back(ed / ".." / "data" / "draft_vocab.bin");
        candidates.push_back(ed / ".." / "engine" / "data" / "draft_vocab.bin");
    }
    for (const auto& c : candidates) {
        if (regular_file_exists(c)) {
            res.path = c.string();
            res.auto_tier_armed = true;
            return res;
        }
    }
    return res;
}

bool validate_dflash2_geometry(const RuntimeGeometry& rg,
                               int64_t draft_hidden,
                               const std::vector<int>& tap_layers,
                               std::string& err) {
    if (rg.n_embd <= 0 || rg.n_layers <= 0) {
        err = "dflash2 adapter: invalid target RuntimeGeometry (n_embd=" + std::to_string(rg.n_embd) +
              ", n_layers=" + std::to_string(rg.n_layers) + ")";
        return false;
    }
    if (draft_hidden > 0 && rg.n_embd != draft_hidden) {
        err = "dflash2 adapter: target n_embd=" + std::to_string(rg.n_embd) +
              " does not match DFlash2 pack hidden=" + std::to_string(draft_hidden) +
              " (family '" + std::string(arch_family_str(rg.arch_family)) + "' is incompatible with this DF2P pack)";
        return false;
    }
    for (int l : tap_layers) {
        if (l < 0 || (int64_t) l >= rg.n_layers) {
            err = "dflash2 adapter: tap layer " + std::to_string(l) +
                  " is out of range for target n_layers=" + std::to_string(rg.n_layers) +
                  " (family '" + std::string(arch_family_str(rg.arch_family)) + "')";
            return false;
        }
    }
    return true;
}

// CONTRACT GUARD (v0.3.3 Stage A task 2b): at the adapter's call site taps() builds engine_taps FROM the pack's
// idx_.taps, so the equality below can never fail there - it guards the TapSpec contract, and the range test
// duplicates validate_dflash2_geometry's tap-range test but stays because trunk_layers comes in directly.  The
// check that catches a pack built for a different tap set is df2_parse_index's: fc.weight's columns must equal the
// pack's own taps.size() * N (see dflash2_drafter.cpp).
bool validate_dflash2_taps(const std::vector<int>& pack_taps,
                           const std::vector<int64_t>& engine_taps,
                           int64_t trunk_layers,
                           std::string& err) {
    const std::vector<int64_t> pack64(pack_taps.begin(), pack_taps.end());
    if (pack64 != engine_taps) {
        err = "dflash2 adapter: the pack's taps {" + tap_list_str(pack64) +
              "} do not match the tap layers the engine captures {" + tap_list_str(engine_taps) + "} (TapSpec::layers)";
        return false;
    }
    for (size_t i = 0; i < engine_taps.size(); ++i) {
        if (engine_taps[i] < 0 || engine_taps[i] >= trunk_layers) {
            err = "dflash2 adapter: tap layer " + std::to_string(engine_taps[i]) + " (pack taps {" + tap_list_str(pack64) +
                  ", engine taps {" + tap_list_str(engine_taps) + "}) is out of range for trunk n_layers=" +
                  std::to_string(trunk_layers);
            return false;
        }
    }
    return true;
}

struct Dflash2Adapter::Impl {
    Dflash2Drafter drafter;
    // §v0.3.3 Stage A 3b (msg_42b92f7f199f, ruling iii): the bound-stream set becomes a per-stream miss
    // EWMA map.  Standalone --drafter dflash2 with --specpilot is an R3 live arm, and a drafter that
    // answers stream_miss_ewma() with the cold prior would let the gate read 0.0 forever and never
    // throttle a stream whose experts are missing.  Same prior and alpha as the ngram and hybrid folds.
    std::unordered_map<int64_t, double> streams;
    // Stage C2 (G12): per-stream snapshot of the 7 rows x 16 proposal distributions copied inside
    // draft_finish (never read live from Dflash2Drafter's single-buffered h_out_).
    struct StreamDist {
        std::array<DraftStepDist, Dflash2Drafter::kDrafts> steps;
    };
    std::unordered_map<int64_t, StreamDist> step_dists;
};

Dflash2Adapter::Dflash2Adapter() : impl_(std::make_unique<Impl>()) {}
Dflash2Adapter::~Dflash2Adapter() = default;

TapSpec Dflash2Adapter::taps() const {
    TapSpec ts;
    ts.hidden_states = true;
    ts.needs_vocab_taps = true;
    ts.max_rings = Dflash2Drafter::kRings;
    ts.supports_async_overlap = true;
    if (open_) {
        for (int l : impl_->drafter.tap_layers()) ts.layers.push_back((int64_t) l);
        ts.max_draft_tokens = impl_->drafter.ndraft();
        ts.ctx_window = impl_->drafter.ctx_window();
        ts.tap_row_floats = impl_->drafter.tap_row_floats();
    }
    return ts;
}

bool Dflash2Adapter::open(const DrafterOpenConfig& cfg, std::string& err) {
    // open() is this adapter's session boundary (IDrafterAdapter has no close()), so a re-open starts with
    // no per-stream telemetry instead of carrying the previous pack's EWMAs into the new one.
    impl_->streams.clear();
    impl_->step_dists.clear();
    draft_conf_ = std::clamp(cfg.draft_conf, 0.0f, 1.0f);
    if (cfg.model_path.empty()) {
        err = "dflash2 adapter: --draft-model <DF2P pack> is required";
        return false;
    }
    if (!cfg.geometry) {
        err = "dflash2 adapter: target RuntimeGeometry is required";
        return false;
    }
    if (!cfg.native_embed || !cfg.native_head) {
        err = "dflash2 adapter: target NativeEmbed and NativeHead handles are required";
        return false;
    }
    // Validate geometry against the DF2P v1 pack header (12 B + index_len) before uploading weights to VRAM,
    // so an incompatible target model (e.g. N=2048 qwen35moe) fails immediately with 0 B VRAM allocated.
    {
        Df2PackIndex probe_idx;
        std::string perr;
        std::FILE* pf = std::fopen(cfg.model_path.c_str(), "rb");
        if (pf) {
            uint8_t hdr[12] = {};
            const size_t got = std::fread(hdr, 1, sizeof(hdr), pf);
            if (got == 12 && std::memcmp(hdr, "DF2P", 4) == 0) {
                uint32_t idx_len = 0;
                std::memcpy(&idx_len, hdr + 8, 4);
                if (idx_len > 0 && idx_len < (1u << 24)) {
                    std::vector<uint8_t> buf(12u + (size_t) idx_len);
                    std::memcpy(buf.data(), hdr, 12);
                    if (std::fread(buf.data() + 12, 1, idx_len, pf) == idx_len &&
                        df2_parse_index(buf.data(), buf.size(), probe_idx, perr)) {
                        std::fclose(pf);
                        pf = nullptr;
                        if (!validate_dflash2_geometry(*cfg.geometry, probe_idx.N, probe_idx.taps, err)) {
                            return false;
                        }
                    }
                }
            }
            if (pf) std::fclose(pf);
        }
    }
    if (!impl_->drafter.load(cfg.model_path, cfg.device, err)) return false;
    if (!validate_dflash2_geometry(*cfg.geometry, impl_->drafter.hidden(), impl_->drafter.tap_layers(), err)) {
        return false;
    }
    auto* embed = static_cast<strata::core::NativeEmbed*>(cfg.native_embed);
    const auto* head = static_cast<const strata::core::NativeHead*>(cfg.native_head);
    if (!impl_->drafter.bind_native(*embed, *head, cfg.geometry->vocab_size, err)) return false;

    const DraftVocabResolution vres =
        resolve_draft_vocab_path(cfg.vocab_path, cfg.total_vram_mib, cfg.model_path, cfg.exe_dir);
    vocab_head_active_ = false;
    if (!vres.path.empty()) {
        if (vres.explicit_override) {
            if (!impl_->drafter.bind_vocab(vres.path, err)) return false;
            vocab_head_active_ = true;
        } else if (vres.auto_tier_armed) {
            std::string verr;
            if (vocab_file_fits_target(vres.path, cfg.geometry->vocab_size) &&
                impl_->drafter.bind_vocab(vres.path, verr)) {
                vocab_head_active_ = true;
                std::fprintf(stderr, "[dflash2_adapter] S1 auto-tier (>=16 GB, %lld MiB): armed %s\n",
                             (long long) cfg.total_vram_mib, vres.path.c_str());
            } else {
                std::fprintf(stderr, "[dflash2_adapter] S1 auto-tier skipped %s (%s); keeping native head\n",
                             vres.path.c_str(), verr.empty() ? "vocab range mismatch" : verr.c_str());
            }
        }
    }

    if (!impl_->drafter.prepare(err)) return false;
    if (cfg.multi_mode_support && !impl_->drafter.prepare_multi(err)) return false;
    open_ = true;
    // I3 (v0.3.3 Stage A) boot validation of the taps: the pack's taps (the DF2P index's `taps`) must be exactly
    // the tap layers the engine actually captures - TapSpec::layers, the list serve hands to
    // CompositionHook::enable_taps - and every tap must be below the trunk layer count the model reports.  Taken
    // through taps() so the check covers the adapter's whole contract, not the drafter's private copy.  A mismatch
    // is a hard boot failure; the message names both the pack's taps and the engine's taps.
    {
        const TapSpec ts = taps();
        if (!validate_dflash2_taps(impl_->drafter.tap_layers(), ts.layers, cfg.geometry->n_layers, err)) {
            open_ = false;
            return false;
        }
    }
    return true;
}

bool Dflash2Adapter::bind_stream(int64_t stream_id, std::string&) {
    impl_->streams.try_emplace(stream_id, kMissEwmaPrior);   // a re-bind keeps a live stream's EWMA
    return true;
}

void Dflash2Adapter::unbind_stream(int64_t stream_id) {
    impl_->streams.erase(stream_id);
    impl_->step_dists.erase(stream_id);
}

// §v0.3.3 Stage A 3b (ruling iii): the miss-EWMA fold for the standalone dflash2 arm.  The engine folds
// every window's tier counters through here; pool_ms_per_row stays engine-level telemetry (serve keeps
// that EWMA and the census readout), so the adapter stores only the per-stream miss rate.
void Dflash2Adapter::note_window_telemetry(int64_t stream_id, double miss_rate, double) {
    auto it = impl_->streams.find(stream_id);
    if (it == impl_->streams.end()) return;
    it->second = miss_rate_ewma_step(it->second, miss_rate);
}

double Dflash2Adapter::stream_miss_ewma(int64_t stream_id) const {
    auto it = impl_->streams.find(stream_id);
    return it == impl_->streams.end() ? kMissEwmaPrior : it->second;
}

bool Dflash2Adapter::begin_turn(int64_t, const int32_t* prompt_tokens, int64_t n_tokens, int ring) {
    if (!open_) return false;
    return impl_->drafter.begin_turn(prompt_tokens, n_tokens, ring);
}

bool Dflash2Adapter::on_prefill_taps(int64_t, const int32_t*, int64_t n_tokens, int64_t pos0,
                                     const float* tap_rows, std::string& err, int ring) {
    if (!open_ || !tap_rows || n_tokens <= 0) return true;
    return impl_->drafter.context_from_host(tap_rows, n_tokens, pos0, err, ring);
}

bool Dflash2Adapter::on_window_context(int64_t, const void* dev_tap_rows, const int32_t* token_ids,
                                       int64_t n_tokens, int64_t pos0, std::string& err, int ring) {
    if (!open_ || n_tokens <= 0) return true;
    if (dev_tap_rows != nullptr) {
        if (!impl_->drafter.context_from_dev(static_cast<const float*>(dev_tap_rows), n_tokens, pos0, err, ring))
            return false;
    }
    if (token_ids != nullptr) {
        impl_->drafter.note_tokens(token_ids, n_tokens, pos0, ring);
    }
    return true;
}

void Dflash2Adapter::set_multi_mode(bool multi) {
    if (open_) impl_->drafter.set_multi_mode(multi);
}

void Dflash2Adapter::set_ring_owner(int ring, int64_t stream_id) {
    if (open_ && ring >= 0 && ring < Dflash2Drafter::kRings) {
        impl_->drafter.set_ring_owner(ring, (int) stream_id);
    }
}

void Dflash2Adapter::invalidate_stream(int64_t stream_id) {
    impl_->step_dists.erase(stream_id);
    if (!open_) return;
    if (impl_->drafter.multi_mode()) {
        for (int r = 0; r < Dflash2Drafter::kRings; ++r) {
            if (impl_->drafter.ring_state(r).owner_slot_id == (int) stream_id) {
                impl_->drafter.invalidate_ring(r);
            }
        }
    } else {
        impl_->drafter.invalidate_ring(0);
    }
}

void Dflash2Adapter::invalidate_all() {
    impl_->step_dists.clear();
    if (!open_) return;
    if (impl_->drafter.multi_mode()) {
        for (int r = 0; r < Dflash2Drafter::kRings; ++r) {
            impl_->drafter.invalidate_ring(r);
        }
    } else {
        impl_->drafter.invalidate_ring(0);
    }
}

bool Dflash2Adapter::draft_launch(int64_t, const DraftLaunchInput& in, std::string& err) {
    if (!open_) { err = "dflash2 adapter: not open"; return false; }
    if (!in.dev_tap_row || in.n_new < 1) { err = "dflash2 adapter: missing tap row"; return false; }
    return impl_->drafter.draft_launch(static_cast<const float*>(in.dev_tap_row), (int) in.n_new,
                                       in.pos0, in.anchor_token, err, in.ring,
                                       in.sampling.temperature, in.sampling.top_k,
                                       in.sampling.top_p, in.sampling.seed);
}

int64_t Dflash2Adapter::draft_finish(int64_t stream_id, int32_t* out_ids, float* out_probs, int64_t out_cap,
                                     std::string& err) {
    if (!open_) { err = "dflash2 adapter: not open"; return -1; }
    int32_t tmp_ids[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    float tmp_probs[8] = {};
    int32_t cand_tok[Dflash2Drafter::kDrafts * 16] = {};
    float cand_q[Dflash2Drafter::kDrafts * 16] = {};
    if (!impl_->drafter.draft_finish(tmp_ids, tmp_probs, err, cand_tok, cand_q)) return -1;
    // Snapshot all 7 rows x 16 pairs for this stream before any subsequent launch overwrites h_out_.
    Impl::StreamDist& sd = impl_->step_dists[stream_id];
    for (int r = 0; r < Dflash2Drafter::kDrafts; ++r) {
        DraftStepDist& d = sd.steps[(size_t) r];
        d.count = 0;
        for (int k = 0; k < 16; ++k) {
            const int32_t tid = cand_tok[r * 16 + k];
            const float qv = cand_q[r * 16 + k];
            if (tid >= 0 && qv > 0.0f) {
                d.tok[d.count] = tid;
                d.q[d.count] = qv;
                ++d.count;
            }
        }
    }
    const int64_t lim = std::min<int64_t>(out_cap, impl_->drafter.ndraft());
    int64_t count = 0;
    for (int64_t j = 0; j < lim; ++j) {
        if (tmp_ids[j] < 0) break;
        if (out_ids) out_ids[j] = tmp_ids[j];
        if (out_probs) out_probs[j] = tmp_probs[j];
        ++count;
    }
    return count;
}

const DraftStepDist* Dflash2Adapter::step_dist(int64_t stream_id, int step) const {
    if (step < 0 || step >= Dflash2Drafter::kDrafts) return nullptr;
    auto it = impl_->step_dists.find(stream_id);
    if (it == impl_->step_dists.end()) return nullptr;
    const DraftStepDist& d = it->second.steps[(size_t) step];
    return d.count > 0 ? &d : nullptr;
}

void Dflash2Adapter::on_commit_rollback(int64_t, int64_t proposed, int64_t accepted,
                                        const int32_t* committed_tokens, int64_t n_committed,
                                        int64_t pos_first_emitted, int ring) {
    proposed_total_ += proposed;
    accepted_total_ += accepted;
    if (open_ && committed_tokens && n_committed > 0) {
        impl_->drafter.note_tokens(committed_tokens, n_committed, pos_first_emitted, ring);
    }
}

uint64_t Dflash2Adapter::vram_bytes() const {
    return open_ ? impl_->drafter.vram_bytes() : 0;
}

SpecCensus Dflash2Adapter::census() const {
    SpecCensus c;
    c.proposed = proposed_total_;
    c.accepted = accepted_total_;
    c.vocab_head_active = vocab_head_active_;
    if (open_) {
        c.rounds = impl_->drafter.rounds;
        c.ring_adopts = impl_->drafter.turn_adopts;
        c.turn_resets = impl_->drafter.turn_resets;
        c.ring_invalidations = impl_->drafter.ring_invalidations;
        c.ctx_rows = impl_->drafter.ctx_rows;
        c.graph_nodes = impl_->drafter.graph_nodes;
        c.graph_wait_nodes = impl_->drafter.graph_wait_nodes;
        c.ms_draft = impl_->drafter.ms_draft;
        c.ms_ctx = impl_->drafter.ms_ctx;
        c.ms_capture = impl_->drafter.ms_capture;
        c.hidden_dim = impl_->drafter.hidden();
    }
    return c;
}

bool Dflash2Adapter::reload_weights(const std::string& path, std::string& err) {
    if (!open_) { err = "dflash2 adapter: not open"; return false; }
    return impl_->drafter.reload_weights(path, err);
}

int64_t Dflash2Adapter::reload_count() const {
    return open_ ? impl_->drafter.reloads : 0;
}

void Dflash2Adapter::set_draft_conf(float c) {
    draft_conf_ = std::clamp(c, 0.0f, 1.0f);
}

float Dflash2Adapter::draft_conf() const {
    return draft_conf_;
}

void register_dflash2_drafter() {
    DrafterRegistry::instance().register_drafter("dflash2", []() {
        return std::make_unique<Dflash2Adapter>();
    });
}

}  // namespace hydragen
