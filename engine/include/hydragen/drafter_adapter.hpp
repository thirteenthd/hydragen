// engine/include/hydragen/drafter_adapter.hpp - the v0.3.0 M11 speculative-decoding contracts
// (doc/designs/v030-modular-architecture.md section 2).
//
// ZERO-TAX & CUDA-FREE HEADER LAW:
//   - Adapter dispatch happens strictly at round boundaries (draft_launch, draft_finish, on_commit_rollback),
//     NEVER inside GPU kernels or captured CUDA graphs.
//   - This header includes NO CUDA headers, so CPU code (tests, the registry, token-only drafters, and
//     schedulers) can hold IDrafterAdapter / ISpecScheduler cleanly.
//   - Device pointers cross the interface only as opaque const void* / void*.
#pragma once

#include "hydragen/arch_adapter.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace hydragen {

/// What a drafter consumes from the target model. `layers` empty && !hidden_states == token-only
/// (zero-VRAM n-gram/suffix); hidden-tap drafters (DFlash2/EAGLE/MTP) name the target layers they read.
struct TapSpec {
    std::vector<int64_t> layers;      ///< target layer indices whose hidden activations feed the drafter
    bool hidden_states = false;       ///< true: tap rows are hidden activations; false: token ids only
    int64_t max_draft_tokens = 0;     ///< the drafter's block ceiling (0: the scheduler picks the width)
    bool needs_vocab_taps = false;    ///< true: the drafter also binds the target's embed/head (DFlash2)
    int64_t ctx_window = 0;           ///< prompt tap context window (for bulk-prefill host tap capture)
    int64_t tap_row_floats = 0;       ///< floats per captured tap row (n_taps * n_embd; 0 for token-only)
    int max_rings = 0;                ///< ring capacity in multi mode (0 = unbounded per-stream)
    bool supports_async_overlap = false;  ///< true: draft_launch may overlap commit_speculative asynchronously

    /// Token-only drafter: no taps at all (zero tap VRAM, zero bulk-prefill host tap staging).
    bool token_only() const { return layers.empty() && !hidden_states; }

    /// Convenience conversion to int layer indices for CompositionHook::enable_taps.
    std::vector<int> layer_ints() const {
        std::vector<int> out;
        out.reserve(layers.size());
        for (int64_t l : layers) out.push_back((int) l);
        return out;
    }
};

/// The round & lifecycle counters every drafter reports (serve exit census + unit verification).
struct SpecCensus {
    int64_t rounds = 0;               ///< draft rounds run
    int64_t proposed = 0;             ///< draft tokens proposed across rounds
    int64_t accepted = 0;             ///< draft tokens the verifier accepted
    int64_t ring_adopts = 0;          ///< turns that adopted the drafter's context ring / transcript
    int64_t turn_resets = 0;          ///< turns that reset the drafter's context
    int64_t ring_invalidations = 0;   ///< explicit ring invalidations (e.g. C1->C4 transition)
    int64_t ctx_rows = 0;             ///< context rows ingested
    int64_t graph_nodes = 0;          ///< captured drafter CUDA graph nodes (0 for CPU drafters)
    int64_t graph_wait_nodes = 0;     ///< wait-class nodes inside captured drafter graphs (must stay 0)
    double ms_draft = 0.0;            ///< cumulative drafter execution ms
    double ms_ctx = 0.0;              ///< cumulative context-feed ms
    double ms_capture = 0.0;          ///< startup graph capture ms
    int64_t hidden_dim = 0;           ///< drafter hidden dimension (0 for token-only)
    bool vocab_head_active = false;   ///< true when S1 pruned draft-vocab head is armed
    int64_t hybrid_ngram_rounds = 0;  ///< M11-C: hybrid rounds served by zero-cost n-gram tier
    int64_t hybrid_neural_rounds = 0; ///< M11-C: hybrid rounds served by secondary neural tier
    int64_t hybrid_chain_rounds = 0;  ///< M16: hybrid rounds extended via lookup chaining
    int64_t hybrid_chain_proposed = 0;///< M16: chained suffix draft tokens proposed
    int64_t hybrid_chain_accepted = 0;///< M16: chained suffix draft tokens accepted
    int64_t ngram_corpus_hits = 0;    ///< M16: secondary corpus ring hits
    int64_t ngram_corpus_tokens = 0;  ///< M16: tokens proposed from corpus ring hits
};

/// §v0.3.3 Stage B 4b: the MTP residency facts the serve census and the Monitor report.  A virtual on
/// IDrafterAdapter with a not-present default, so every drafter that is not the MTP (or does not carry
/// an MTP neural member) keeps the defaulted answer and the default boot/census surfaces stay
/// byte-identical.  The numbers are the RESOLVED values at the adapter's open() decision - the same
/// figures the adapter's own residency banner prints - repeated here so one reader (the serve census
/// line, the INFO protocol line) can report them without re-querying the card.
struct MtpCensusFacts {
    bool present = false;         ///< true when an MTP drafter is the active neural member
    const char* backend = "";     ///< "gguf" (the target's own blk.<mtp>.* tensors) | "rt" (Flash-Next rt-dir)
    const char* residency = "";   ///< "host" | "vram" (the routed-expert tier's resolved residency)
    int64_t total_vram_mib = 0;   ///< the card's total VRAM in MiB at the residency decision
    int64_t free_mib = 0;         ///< the card's free VRAM in MiB at the residency decision
    int64_t experts_mib = 0;      ///< the routed-expert tier as allocated, in MiB
};

// ------------------------------------------------------------------ S2-MoE lossless miss gate (v0.3.3 Stage A 3b)
//
// The expert tier's per-stream miss rate is the one signal the planner cannot see: W[9] prices a
// row by the MEASURED window cost, but a stream whose routed experts keep missing the tier pays a
// future marginal row the table has not seen yet (the CPU pool computes more of it).  The miss gate
// folds that rate into a per-stream EWMA (host-side counters only - CompositionHook::stream_expert_stats
// and Stats::ms_pool, zero GPU sync, zero VRAM), inflates the stream's marginal row cost in
// specpilot_allocate (dW_eff = dW * dW_scale), clamps the window's cap_rows, and cools the stream's
// extension for a few windows.  It modulates draft length & scheduling ONLY (I1): verification,
// sampling and the tap path are untouched, and every scale of 1.0 reproduces the un-gated plan
// bit-identically (I2 - dW * 1.0 == dW exactly in IEEE-754).

/// The cold prior for a stream's miss EWMA: 0.0 - the un-gated posture (scale exactly 1.0) holds
/// until the stream's own miss evidence arrives.  Unlike the acceptance prior (0.5, which had to
/// displace an unearned certainty), 0.0 keeps a cold stream out of the gate by construction.
inline constexpr double kMissEwmaPrior = 0.0;

/// One EWMA step (alpha 0.25 - the acceptance EWMA's rate, §348: ONE EWMA family, no second one) of
/// a stream's per-window miss rate (delta miss / delta look over the window).  The observation is
/// clamped to [0, 1]; a window that observed nothing is never folded (the caller skips it).
inline double miss_rate_ewma_step(double ewma, double miss_rate) {
    const double obs = std::min(1.0, std::max(0.0, miss_rate));
    return 0.75 * ewma + 0.25 * obs;
}

/// The miss-gate constants (the Architect's ruling, fixed here so the unit suite grades the same
/// numbers serve arms the gate with): a stream is gated once its miss EWMA EXCEEDS the threshold,
/// its marginal row cost scales at 1 + gain * miss_ewma, and its extension is cooled for
/// kSpecPilotMissCoolWindows windows per high-miss event.
inline constexpr double kSpecPilotMissThreshold = 0.35;
inline constexpr double kSpecPilotMissScaleGain = 2.0;
inline constexpr int kSpecPilotMissCoolWindows = 4;

/// The miss gate's per-stream marginal-cost scale from a stream's miss EWMA: a cold/clean stream
/// (EWMA 0) scales at EXACTLY 1.0 - the un-gated plan, bit-identically - and a fully-missing stream
/// (EWMA 1) pays 1 + kSpecPilotMissScaleGain times the marginal row cost.  Out-of-range input
/// clamps to [0, 1].
inline double specpilot_miss_scale(double miss_ewma) {
    const double m = std::min(1.0, std::max(0.0, miss_ewma));
    return 1.0 + kSpecPilotMissScaleGain * m;
}

/// Open-time configuration passed from serve (or tests) into IDrafterAdapter::open().
/// CUDA-free: target embed/head pointers are passed opaquely when taps().needs_vocab_taps is true.
struct DrafterOpenConfig {
    const RuntimeGeometry* geometry = nullptr;
    std::string model_path;           ///< --draft-model / --dflash2-gguf (unused by token-only drafters)
    std::string vocab_path;           ///< --draft-vocab / HG_DRAFT_VOCAB ("none"/"0" disables auto-tier)
    std::string exe_dir;              ///< directory of the running binary (for S1 auto-discovery)
    int device = 0;                   ///< CUDA device ordinal
    int64_t total_vram_mib = 0;       ///< total GPU VRAM in MiB (S1 >= 16 GB auto-tier decision)
    int64_t max_draft = 5;            ///< min(7, max(0, spec - 1))
    bool multi_mode_support = false;  ///< prepare multi-stream structures (SpecPilot)
    void* native_embed = nullptr;     ///< opaque strata::core::NativeEmbed* (optional)
    const void* native_head = nullptr;///< opaque const strata::core::NativeHead* (optional)
    bool allow_neural_fallback = false; ///< M11-C (--drafter auto): gracefully fall back to zero-VRAM ngram if neural pack is incompatible
    // §v0.3.3 Stage B: the target model's GGUF shards, for the MTP adapter's direct backend (it reads
    // the target's OWN blk.<mtp>.* tensors; cfg.model_path names a standalone pack instead).  Empty
    // for every other drafter; the MTP adapter refuses when BOTH are empty.
    std::vector<std::string> target_shards;
    float draft_conf = 0.0f;          ///< M16: optional draft confidence floor forwarded to adapters
};

/// Per-round sampling parameters forwarded to drafters when temperature > 0.
struct DraftSampling {
    float temperature = 0.0f;
    int top_k = -1;
    float top_p = 1.0f;
    uint64_t seed = 0;
};

/// Per-step proposal distribution q(v) emitted by a neural drafter at T > 0 (Stage C2).
/// `count == 0` (or a nullptr return from IDrafterAdapter::step_dist) means deterministic q = 1.0.
struct DraftStepDist {
    int count = 0;
    int32_t tok[16] = {};
    float q[16] = {};
};

/// Per-round inputs for IDrafterAdapter::draft_launch().
struct DraftLaunchInput {
    const void* dev_tap_row = nullptr;///< opaque device tap pointer (E.hook.tap_row), nullptr for token-only
    int64_t n_new = 0;                ///< committed rows since last draft
    int64_t pos0 = 0;                 ///< starting cell of those rows (or anchor position for token-only)
    int32_t anchor_token = -1;        ///< token at the current decode position
    int64_t max_draft = 0;            ///< maximum drafts requested for this round (0 = adapter ceiling)
    int ring = 0;                     ///< ring slot (0 in solo mode, slot_id in multi mode)
    void* device_stream = nullptr;    ///< opaque cudaStream_t (optional)
    DraftSampling sampling;           ///< defaulted to greedy (temperature = 0)
};

/// Uniform drafter lifecycle contract (M11). All device pointers are opaque so CPU drafters, schedulers,
/// the registry, and unit tests stay completely CUDA-header-free.
class IDrafterAdapter {
public:
    virtual ~IDrafterAdapter() = default;

    virtual const char* name() const = 0;
    virtual TapSpec taps() const = 0;

    /// One-time setup & RuntimeGeometry validation; false with `err` on failure.
    virtual bool open(const DrafterOpenConfig& cfg, std::string& err) = 0;

    /// Convenience open for token-only drafters / simple unit harnesses.
    bool open(std::string& err) { return open(DrafterOpenConfig{}, err); }

    /// Attach / detach one conversation stream's drafter context (rings, transcripts).
    virtual bool bind_stream(int64_t stream_id, std::string& err) = 0;
    virtual void unbind_stream(int64_t stream_id) = 0;

    /// v0.3.5 V1.5 (interleaved M-RoPE hooks): the stream's rotary shift.  An SVE1 image with the vision
    /// reader's (t, h, w) grid moves the stream's RoPE angles max(t, h, w) - t*h*w behind its cell indices for
    /// good (the mtmd law; a single-frame (1, h, w) grid: max(h, w) - h*w), and the shift accumulates over a
    /// prompt that carried several images.  Cells stay
    /// cells: the drafter's rings, transcripts and step rows keep naming KV cells, and only the staged rotary
    /// positions move.  Base = virtual no-op, so every adapter that stages no positions of its own (and the
    /// whole 0.3.4 caller set, which never calls this) stays link-safe and byte-identical; the adapters that
    /// do stage a stream's positions (MtpAdapter) keep the shift in their per-stream state and shift only
    /// their h_pos staging with it.  CompositionHook carries the same shift on its stream context
    /// (CompositionHook::set_stream_mrope_delta), which is where the bulk prefill pass leaves a prompt's
    /// images; the caller hands the value to both after the prefill.
    virtual void set_stream_mrope_delta(int64_t stream_id, int64_t delta) { (void) stream_id; (void) delta; }

    /// Begin a turn with `prompt_tokens[0..n_tokens-1]`. Returns true when an existing context prefix was adopted.
    virtual bool begin_turn(int64_t stream_id, const int32_t* prompt_tokens, int64_t n_tokens, int ring = 0) {
        (void) stream_id; (void) prompt_tokens; (void) n_tokens; (void) ring;
        return false;
    }

    /// Feed prompt/prefill host taps (or tokens). `tap_rows` is null for token-only drafters.
    virtual bool on_prefill_taps(int64_t stream_id, const int32_t* token_ids, int64_t n_tokens, int64_t pos0,
                                 const float* tap_rows, std::string& err, int ring = 0) {
        (void) stream_id; (void) token_ids; (void) n_tokens; (void) pos0;
        (void) tap_rows; (void) err; (void) ring;
        return true;
    }

    /// Feed committed standard-window rows (device taps and/or token IDs) so the drafter context stays continuous.
    virtual bool on_window_context(int64_t stream_id, const void* dev_tap_rows, const int32_t* token_ids,
                                   int64_t n_tokens, int64_t pos0, std::string& err, int ring = 0) {
        (void) stream_id; (void) dev_tap_rows; (void) token_ids; (void) n_tokens;
        (void) pos0; (void) err; (void) ring;
        return true;
    }

    /// M16: notification for verified emitted tokens (including non-speculative windows).
    virtual void on_verified_tokens(int64_t stream_id, const int32_t* tokens, int64_t n_tokens, int64_t pos0) {
        (void) stream_id; (void) tokens; (void) n_tokens; (void) pos0;
    }

    /// §v0.3.3 Stage A 3b (S2-MoE lossless miss gate): feed one finished window's expert-tier
    /// telemetry for `stream_id` - the stream's miss rate over the window (delta miss / delta look,
    /// [0, 1], from CompositionHook::stream_expert_stats read BEFORE unbind_stream) and the
    /// engine-level CPU-pool ms-per-row EWMA sample (Stats::ms_pool over the window's rows).  Base =
    /// virtual no-op so every adapter stays link-safe; the adapters that carry the acceptance-
    /// calibration state (ngram / hybrid) fold the per-stream miss EWMA here.  Pure host bookkeeping:
    /// 0 B VRAM, 0 extra GPU sync, no plan or sampling effect of its own.
    virtual void note_window_telemetry(int64_t stream_id, double miss_rate, double pool_ms_per_row) {
        (void) stream_id; (void) miss_rate; (void) pool_ms_per_row;
    }

    /// The stream's folded miss EWMA (kMissEwmaPrior for a cold or unbound stream: the gate never
    /// arms on a stream with no miss evidence).  Read BEFORE unbind_stream, the same law as
    /// CompositionHook::stream_expert_stats; the base returns the cold prior (link-safe no-op).
    virtual double stream_miss_ewma(int64_t stream_id) const { (void) stream_id; return kMissEwmaPrior; }

    /// Multi-stream ring management (no-ops for stateless / unbounded per-stream drafters).
    virtual void set_multi_mode(bool multi) { (void) multi; }
    virtual void set_ring_owner(int ring, int64_t stream_id) { (void) ring; (void) stream_id; }
    virtual void invalidate_stream(int64_t stream_id) { (void) stream_id; }
    virtual void invalidate_all() {}

    /// Optional per-step proposal distribution q(v) for T > 0 speculative verification (Stage C2, G10b).
    /// Base returns nullptr (deterministic q = 1.0, the ngram case).  `draft_finish`'s signature stays frozen.
    virtual const DraftStepDist* step_dist(int64_t stream_id, int step) const {
        (void) stream_id; (void) step;
        return nullptr;
    }

    /// Launch one draft round for `stream_id` beside the verifier.
    virtual bool draft_launch(int64_t stream_id, const DraftLaunchInput& in, std::string& err) = 0;

    /// Collect the proposed token IDs (and optional per-draft probabilities into `out_probs` if non-null).
    /// Returns count >= 0 of valid drafts, or -1 on error (setting `err`).
    virtual int64_t draft_finish(int64_t stream_id, int32_t* out_ids, float* out_probs, int64_t out_cap,
                                 std::string& err) = 0;

    /// Reconcile the drafter's context after the verifier committed `committed_tokens[0..n_committed-1]`
    /// (anchor + `accepted` surviving drafts) out of `proposed` drafts, starting at `pos_first_emitted`.
    virtual void on_commit_rollback(int64_t stream_id, int64_t proposed, int64_t accepted,
                                    const int32_t* committed_tokens, int64_t n_committed,
                                    int64_t pos_first_emitted, int ring = 0) = 0;

    /// Convenience rollback overload (for unit callers without a token buffer).
    void on_commit_rollback(int64_t stream_id, int64_t proposed, int64_t accepted) {
        on_commit_rollback(stream_id, proposed, accepted, nullptr, 0, 0, 0);
    }

    virtual uint64_t vram_bytes() const { return 0; }
    virtual const char* head_mode() const { return "none"; }
    virtual SpecCensus census() const = 0;

    /// M18-B: hot-reload drafter weights in place without recapturing CUDA graphs.
    virtual bool reload_weights(const std::string& path, std::string& err) {
        (void) path;
        err = std::string(name()) + ": reload_weights not supported";
        return false;
    }
    virtual int64_t reload_count() const { return 0; }

    /// M19-1: runtime draft confidence floor tuning (no-op for adapters that ignore it).
    virtual void set_draft_conf(float c) { (void) c; }
    virtual float draft_conf() const { return 0.0f; }

    /// §v0.3.3 Stage B 4b: the MTP residency facts for the serve census / Monitor (see MtpCensusFacts).
    /// Virtual with a not-present default so every adapter that is not the MTP stays link-safe and its
    /// census surface unchanged; MtpAdapter overrides it, and HybridDrafterAdapter forwards to its
    /// active neural member.
    virtual MtpCensusFacts mtp_census() const { return MtpCensusFacts{}; }
};

// ------------------------------------------------------------------ DrafterRegistry

/// Singleton factory registry for IDrafterAdapter implementations (mirrors ArchRegistry in arch_adapter.hpp).
class DrafterRegistry {
public:
    using Factory = std::function<std::unique_ptr<IDrafterAdapter>()>;

    static DrafterRegistry& instance();

    void register_drafter(const std::string& name, Factory fn);
    bool has(const std::string& name) const;
    std::unique_ptr<IDrafterAdapter> create(const std::string& name) const;
    std::vector<std::string> names() const;

private:
    struct Entry {
        std::string name;
        Factory fn;
    };
    std::vector<Entry> entries_;
};

/// Idempotently registers all compiled-in M11 drafter adapters with DrafterRegistry.
void register_builtin_drafters();

// ------------------------------------------------------------------ SpecPilot pure allocator (M4-3B / M11)
//
// Single pure-CPU definition shared by SpecPilotScheduler, dflash2_drafter.hpp, hydragen_serve.cpp, and
// [m4 specpilot] / [m11 spec_adapter] unit tests.

struct SpecPilotPlan {
    int C = 0;
    int k[4] = {0, 0, 0, 0};        ///< rows per stream (1 = anchor only = the per-stream disable)
    int order[4] = {0, 1, 2, 3};    ///< canonical row order: stream indices, k descending, ties by index
    int T = 0;                      ///< window rows = sum(k_i)
    double expected = 0.0;          ///< expected committed tokens at the chosen posture
};

/// The per-stream row ceiling from the concurrency (rows, anchor included).
inline int specpilot_kmax(int C, int T_cap) {
    if (C <= 1) return T_cap;
    if (C == 2) return std::min(4, T_cap - 1);
    return std::min(3, T_cap - C + 1);
}

/// Fold one window's measured cost into the EWMA table (alpha 0.08).
inline void specpilot_note_window(double W[9], int T, double ms) {
    if (T < 1 || T > 8 || ms <= 0.0) return;
    W[T] = 0.92 * W[T] + 0.08 * ms;
}

/// M16: dynamic marginal-row cost floor scaled to the observed base window latency.
inline double specpilot_dw_floor(double w_base) {
    return w_base <= 0.0 ? 5.0 : std::min(5.0, std::max(0.5, 0.10 * w_base));
}

/// Cooldown threshold S_req for growing a C-row step to C+1 rows.
inline double specpilot_sreq(int C, const double W[9], double D_launch, double dW_floor = 5.0) {
    if (C < 1 || C > 7 || W[C] <= 0.0) return 0.0;
    const double dW = std::max(dW_floor, W[C + 1] - W[C]);
    return (double) C * (dW + (C > 1 ? D_launch : 0.0)) / W[C];
}

/// Greedy marginal-utility allocation over C streams (1..4), with the optional per-stream
/// marginal-cost scale `dW_scale` (the S2-MoE lossless miss gate, v0.3.3 Stage A 3b) and
/// marginal-row cost floor `dW_floor` (M16).  The growth test prices stream i's step at
/// dW_eff = dW * dW_scale[i].  An all-1.0 scale with dW_floor == 5.0 reproduces the pre-3b
/// plan BIT-IDENTICALLY.
inline SpecPilotPlan specpilot_allocate(int C, const double p[4][7], const int avail[4],
                                        const int cap_in[4], const double W[9],
                                        int T_cap, double conf_floor, double D_launch,
                                        const double dW_scale[4], double dW_floor) {
    SpecPilotPlan pl;
    pl.C = C;
    int cap[4];
    double cum[4][7];
    int ndraft = 0;
    for (int i = 0; i < C; ++i) {
        cap[i] = std::min(cap_in[i], avail[i]);
        if (cap[i] < 1) cap[i] = 1;
        double c = 1.0;
        for (int m = 0; m < 7; ++m) { c *= p[i][m]; cum[i][m] = c; }
        pl.k[i] = 1;
    }
    for (int i = 0; i < C; ++i) {
        pl.T += pl.k[i];
        pl.expected += 1.0;
        for (int m = 0; m < pl.k[i] - 1; ++m) pl.expected += cum[i][m];
    }
    while (pl.T < T_cap) {
        int best = -1;
        double bestS = 0.0;
        for (int i = 0; i < C; ++i) {
            if (pl.k[i] >= cap[i]) continue;
            const double S = cum[i][pl.k[i] - 1];
            if (S > bestS) { bestS = S; best = i; }
        }
        if (best < 0) break;
        const double w0 = W[pl.T] > 0.0 ? W[pl.T] : 1.0;
        const double dW = std::max(dW_floor, W[pl.T + 1] - W[pl.T]);
        const bool first_draft = (pl.k[best] == 1);
        const double add = dW * dW_scale[best] + (first_draft && C > 1 ? D_launch : 0.0);
        const double W_tot = w0 + (C > 1 ? (double) ndraft * D_launch : 0.0);
        if (!(bestS > pl.expected * add / W_tot && bestS >= conf_floor)) break;
        pl.k[best]++;
        pl.T++;
        pl.expected += bestS;
        if (first_draft) ++ndraft;
    }
    for (int i = 0; i < 4; ++i) pl.order[i] = i;
    for (int a = 1; a < C; ++a)
        for (int b = a; b > 0; --b) {
            const int x = pl.order[b - 1], y = pl.order[b];
            if (pl.k[x] > pl.k[y] || (pl.k[x] == pl.k[y] && x < y)) break;
            pl.order[b - 1] = y; pl.order[b] = x;
        }
    return pl;
}

/// 9-arg overload (v0.3.3 Stage A 3b): delegates with dW_floor = 5.0 (pre-M16 bit-identical).
inline SpecPilotPlan specpilot_allocate(int C, const double p[4][7], const int avail[4],
                                        const int cap_in[4], const double W[9],
                                        int T_cap, double conf_floor, double D_launch,
                                        const double dW_scale[4]) {
    return specpilot_allocate(C, p, avail, cap_in, W, T_cap, conf_floor, D_launch, dW_scale, 5.0);
}

/// Greedy marginal-utility allocation over C streams (1..4) - the un-scaled posture (the signature
/// every pre-3b call site and unit test uses).  Delegates to the scaled overload with an all-1.0
/// scale: bit-identical plans by the law above, one allocator body, no drift.
inline SpecPilotPlan specpilot_allocate(int C, const double p[4][7], const int avail[4],
                                        const int cap_in[4], const double W[9],
                                        int T_cap, double conf_floor, double D_launch) {
    static constexpr double kNoScale[4] = {1.0, 1.0, 1.0, 1.0};
    return specpilot_allocate(C, p, avail, cap_in, W, T_cap, conf_floor, D_launch, kNoScale);
}

// ------------------------------------------------------------------ ISpecScheduler

/// Live per-T latency & acceptance telemetry read by ISpecScheduler.
struct SpecLatencyTelemetry {
    int64_t t_batch = 0;            ///< active decoding streams / window token count
    double decode_ms_per_tok = 0.0; ///< recent decode latency at this T
    double verify_ms = 0.0;         ///< recent verify cost at this T
    double accept_rate = 0.0;       ///< drafter accept rate over the recent window
};

/// Draft-width & admission policy contract (M11).
class ISpecScheduler {
public:
    virtual ~ISpecScheduler() = default;

    virtual const char* name() const = 0;

    /// True if this scheduler governs multi-stream (C=2..4) speculative windows.
    virtual bool supports_multi() const { return false; }

    /// Maximum total verify rows T (anchor + drafts) allowed by this policy.
    virtual int max_t() const = 0;

    /// Whether to run speculation for a window with telemetry `tele`.
    virtual bool admit_speculative(const SpecLatencyTelemetry& tele) = 0;

    /// The draft width k for the next round (0: skip this round).
    virtual int64_t draft_width(const SpecLatencyTelemetry& tele) = 0;

    /// Plan solo draft count kd (0..nd) given drafter probabilities `probs[0..nd-1]` and row cap `row_cap`
    /// (anchor included, already clamped by page edge, max_new, and max_context).
    virtual int plan_solo(const float* probs, int nd, int row_cap) = 0;

    /// Plan multi-stream speculative allocation for C in 2..4 streams.
    virtual SpecPilotPlan plan_multi(int C, const double p[4][7], const int avail_rows[4],
                                     const int cap_rows[4]) = 0;

    /// Selective-draft cooldown threshold S_req(C); 0.0 when no cooldown applies.
    virtual double sreq(int C) const { (void) C; return 0.0; }

    /// Feed measured window latency (ms) for concurrency class `conc_class` (1=solo, >1=multi) and width `rows`.
    virtual void note_window(int conc_class, int rows, double ms_window) {
        (void) conc_class; (void) rows; (void) ms_window;
    }

    /// Feed one draft round's wall time (ms) into the launch-cost EWMA.
    virtual void note_draft_ms(bool multi, double dt_ms) { (void) multi; (void) dt_ms; }

    /// Feed finished round counts back into the scheduler.
    virtual void note_round_result(int64_t proposed, int64_t accepted, double round_ms) = 0;

    /// M19-1: runtime minimum confidence floor tuning (no-op base default).
    virtual void set_min_conf(float c) { (void) c; }
    virtual float min_conf() const { return 0.0f; }
};

/// Static-K / confidence-truncated solo scheduler (default M4-3A / --draft posture when HG_SPECPILOT=0).
class StaticKSpecScheduler final : public ISpecScheduler {
public:
    StaticKSpecScheduler(int k_draft_max, float draft_conf)
        : k_draft_max_(std::max(0, std::min(7, k_draft_max))), draft_conf_(draft_conf) {}

    const char* name() const override { return "static_k"; }
    bool supports_multi() const override { return false; }
    int max_t() const override { return k_draft_max_ + 1; }

    bool admit_speculative(const SpecLatencyTelemetry& tele) override {
        return k_draft_max_ > 0 && tele.t_batch <= 1;
    }

    int64_t draft_width(const SpecLatencyTelemetry& tele) override {
        return admit_speculative(tele) ? (int64_t) k_draft_max_ : 0;
    }

    int plan_solo(const float* probs, int nd, int row_cap) override {
        int kd = std::min(k_draft_max_, std::max(0, nd));
        if (row_cap < 2) return 0;
        kd = std::min(kd, row_cap - 1);
        if (draft_conf_ > 0.0f && probs != nullptr) {
            double cum = 1.0;
            for (int j = 0; j < kd; ++j) {
                cum *= (double) probs[j];
                if (cum < (double) draft_conf_) { kd = j; break; }
            }
        }
        return std::max(0, kd);
    }

    SpecPilotPlan plan_multi(int C, const double[4][7], const int[4], const int[4]) override {
        SpecPilotPlan pl;
        pl.C = C;
        for (int i = 0; i < C && i < 4; ++i) { pl.k[i] = 1; pl.order[i] = i; }
        pl.T = C;
        pl.expected = (double) C;
        return pl;
    }

    void note_round_result(int64_t proposed, int64_t accepted, double round_ms) override {
        ++rounds_;
        proposed_ += proposed;
        accepted_ += accepted;
        ms_total_ += round_ms;
    }

    int64_t rounds() const { return rounds_; }
    int64_t proposed() const { return proposed_; }
    int64_t accepted() const { return accepted_; }
    void set_min_conf(float c) override { draft_conf_ = std::clamp(c, 0.0f, 1.0f); }
    float min_conf() const override { return draft_conf_; }

private:
    int k_draft_max_ = 5;
    float draft_conf_ = 0.0f;
    int64_t rounds_ = 0, proposed_ = 0, accepted_ = 0;
    double ms_total_ = 0.0;
};

/// Adaptive SpecPilot scheduler (M4-3B / M11-A1) wrapping specpilot_allocate / specpilot_note_window / sreq.
class SpecPilotScheduler final : public ISpecScheduler {
public:
    SpecPilotScheduler(int max_t, float draft_conf)
        : max_t_(std::max(1, std::min(8, max_t))), draft_conf_(draft_conf) {}

    const char* name() const override { return "specpilot"; }
    bool supports_multi() const override { return true; }
    int max_t() const override { return max_t_; }

    bool admit_speculative(const SpecLatencyTelemetry& tele) override {
        return max_t_ >= 2 && tele.t_batch >= 1 && tele.t_batch <= 4;
    }

    int64_t draft_width(const SpecLatencyTelemetry& tele) override {
        if (!admit_speculative(tele)) return 0;
        const int c = (int) std::max<int64_t>(1, std::min<int64_t>(4, tele.t_batch));
        return std::max<int64_t>(0, (int64_t) specpilot_kmax(c, max_t_) - 1);
    }

    static constexpr double kSpecPilotSoloSlope = 0.18;
    static constexpr double kSpecPilotMultiSlope = 0.22;

    int plan_solo(const float* probs, int nd, int row_cap) override {
        const int T_cap = std::min(max_t_, 8);
        if (row_cap < 2 || nd <= 0) return 0;
        double sp_p[4][7] = {};
        int sp_avail[4] = {1, 1, 1, 1};
        int sp_cap[4] = {1, 1, 1, 1};
        const int lim = std::min(nd, 7);
        for (int m = 0; m < lim; ++m) sp_p[0][m] = probs ? (double) probs[m] : 1.0;
        sp_avail[0] = lim + 1;
        sp_cap[0] = std::max(1, std::min(T_cap, row_cap));
        const double conf_floor = draft_conf_ > 0.0f ? (double) draft_conf_ : 0.0;
        static constexpr double kSoloNoMissScale[4] = {1.0, 1.0, 1.0, 1.0};
        const SpecPilotPlan pl =
            specpilot_allocate(1, sp_p, sp_avail, sp_cap, W_solo_, T_cap, conf_floor, D_solo_,
                               kSoloNoMissScale, eff_solo_dw_floor(W_solo_[1]));
        const int kd = std::max(0, pl.k[0] - 1);
        // kd=1 exploration probe (C4 Phase 1b, placement fix): fires only when the planner
        // itself saw no value (kd == 0), only while uncalibrated (draft_conf_ <= 0), and only
        // until any solo-multi window has been observed.  A calibrated planner is trusted from
        // the first window instead of being capped down to kd=1.
        if (kd == 0 && seen_solo_[1] && !any_solo_multi_seen() && nd >= 1 && row_cap >= 2 &&
            draft_conf_ <= 0.0f) {
            return 1;
        }
        return kd;
    }

    SpecPilotPlan plan_multi(int C, const double p[4][7], const int avail_rows[4],
                             const int cap_rows[4]) override {
        const int T_cap = std::min(max_t_, 8);
        const double conf_floor = draft_conf_ > 0.0f ? (double) draft_conf_ : 0.0;
        const double base = (C >= 1 && C <= 8 && W_multi_[C] > 0.0) ? (W_multi_[C] / (double) C) : W_multi_[1];
        return specpilot_allocate(C, p, avail_rows, cap_rows, W_multi_, T_cap, conf_floor, D_multi_,
                                  miss_scale_, specpilot_dw_floor(base));
    }

    double sreq(int C) const override {
        if (C <= 1) {
            return specpilot_sreq(C, W_solo_, D_solo_, eff_solo_dw_floor(W_solo_[1]));
        }
        const double base = (C <= 8 && W_multi_[C] > 0.0) ? (W_multi_[C] / (double) C) : W_multi_[1];
        return specpilot_sreq(C, W_multi_, D_multi_, specpilot_dw_floor(base));
    }

    void set_solo_miss_rate(double miss_rate) {
        solo_miss_rate_ = std::clamp(miss_rate, 0.0, 1.0);
        has_solo_miss_rate_ = true;
    }

    double eff_solo_slope() const {
        return has_solo_miss_rate_ ? std::clamp(0.04 + 0.14 * solo_miss_rate_, 0.04, 0.18)
                                   : kSpecPilotSoloSlope;
    }

    double eff_solo_dw_floor(double w_base) const {
        return has_solo_miss_rate_
                   ? (w_base <= 0.0 ? 5.0
                                    : std::min(5.0, std::max(0.4, (0.03 + 0.07 * solo_miss_rate_) * w_base)))
                   : specpilot_dw_floor(w_base);
    }

    void note_solo_context_pos(int64_t pos0) {
        if (last_solo_pos_ >= 0 && std::llabs(pos0 - last_solo_pos_) >= 2048) {
            for (int t = 1; t <= 8; ++t) seen_solo_[t] = false;
        }
        last_solo_pos_ = pos0;
    }

    /// §v0.3.3 Stage A 3b: the miss gate's per-stream marginal-cost scale for plan_multi.  All-1.0
    /// (the default, and every value until serve arms the gate) reproduces the un-scaled plan
    /// bit-identically; serve rewrites all four entries every multi window when the gate is armed.
    void set_miss_scale(const double s[4]) {
        for (int i = 0; i < 4; ++i) miss_scale_[i] = s[i];
    }
    const double* miss_scale() const { return miss_scale_; }

    void note_window(int conc_class, int rows, double ms_window) override {
        if (rows < 1 || rows > 8 || ms_window <= 0.0) return;
        const bool solo = (conc_class <= 1);
        double* W = solo ? W_solo_ : W_multi_;
        bool* seen = solo ? seen_solo_ : seen_multi_;
        const double slope = solo ? eff_solo_slope() : kSpecPilotMultiSlope;
        // v0.4.5 Stage C1.4: the first sight of a row seeds the EWMA table with the measured window
        // directly (no boot-prior blend); later samples fold with alpha 0.08 as before.  A stale boot
        // prior at a row the hardware has never run would otherwise hand the planner a fabricated
        // cliff and starve deeper drafts.
        const bool was_seen = seen[rows];
        seen[rows] = true;
        if (!was_seen) W[rows] = ms_window;
        else specpilot_note_window(W, rows, ms_window);
        int base_t = 0;
        for (int t = 1; t <= 8; ++t) {
            if (seen[t]) { base_t = t; break; }
        }
        if (base_t > 0) {
            const double w_base = solo ? W[base_t] : (W[base_t] / (double) base_t);
            const double fl = solo ? eff_solo_dw_floor(w_base) : specpilot_dw_floor(w_base);
            for (int t = base_t + 1; t <= 8; ++t) {
                if (!seen[t]) {
                    W[t] = W[base_t] * (1.0 + slope * (double) (t - base_t));
                    W[t] = std::max(W[t], W[t - 1] + fl);
                }
            }
        }
        // v0.4.5 Stage C1.4: solo forward re-anchor.  The base_t extrapolation above anchors unseen
        // entries to the FIRST seen row, which can sit far below `rows`; rebuild every entry above the
        // fresh sample so a stale sample above `rows` can never hold an unphysical cliff that starves
        // deeper drafts.  This runs AFTER the base_t loop on purpose - the base_t loop would otherwise
        // clobber this fresh ramp.
        if (solo) {
            for (int t = rows + 1; t <= 8; ++t) {
                const double fl = eff_solo_dw_floor(W[t - 1]);
                if (!seen[t]) {
                    W[t] = std::max(W[t - 1] + fl, W[t - 1] * (1.0 + slope));
                } else {
                    const double hi = W[t - 1] * (1.0 + std::max(0.22, 1.8 * slope));
                    W[t] = std::clamp(W[t], W[t - 1] + fl, std::max(W[t - 1] + fl, hi));
                }
            }
        }
        if (solo && has_solo_miss_rate_) {
            for (int t = rows - 1; t >= 1; --t) {
                if (!seen_solo_[t]) {
                    W_solo_[t] = std::max(1.0, W_solo_[t + 1] / (1.0 + slope));
                } else {
                    const double lo = std::max(1.0, W_solo_[t + 1] / (1.0 + std::max(0.22, 1.5 * slope)));
                    const double hi = std::max(lo, std::max(1.0, W_solo_[t + 1] - eff_solo_dw_floor(W_solo_[t + 1])));
                    W_solo_[t] = std::clamp(W_solo_[t], lo, hi);
                }
            }
        }
    }

    void note_draft_ms(bool multi, double dt_ms) override {
        if (multi) D_multi_ = 0.9 * D_multi_ + 0.1 * dt_ms;
        else D_solo_ = 0.9 * D_solo_ + 0.1 * dt_ms;
    }

    void note_round_result(int64_t proposed, int64_t accepted, double round_ms) override {
        ++rounds_;
        proposed_ += proposed;
        accepted_ += accepted;
        ms_total_ += round_ms;
    }

    const double* W_solo() const { return W_solo_; }
    const double* W_multi() const { return W_multi_; }
    bool seen_solo(int t) const { return (t >= 1 && t <= 8) ? seen_solo_[t] : false; }
    bool any_solo_multi_seen() const {
        for (int t = 2; t <= 8; ++t) if (seen_solo_[t]) return true;
        return false;
    }
    double D_solo() const { return D_solo_; }
    double D_multi() const { return D_multi_; }
    void set_min_conf(float c) override { draft_conf_ = std::clamp(c, 0.0f, 1.0f); }
    float min_conf() const override { return draft_conf_; }

private:
    int max_t_ = 8;
    float draft_conf_ = 0.0f;
    double W_solo_[9]  = {0.0, 19.5, 26.0, 32.2, 38.4, 44.5, 52.2, 60.5, 69.0};
    double W_multi_[9] = {0.0, 20.0, 29.0, 38.0, 46.5, 55.8, 64.5, 73.0, 81.3};
    bool seen_solo_[9] = {};
    bool seen_multi_[9] = {};
    double D_solo_ = 0.0;
    double D_multi_ = 0.0;
    double solo_miss_rate_ = 0.0;
    bool has_solo_miss_rate_ = false;
    int64_t last_solo_pos_ = -1;
    // §v0.3.3 Stage A 3b: the miss gate's per-stream marginal-cost scale (all-1.0 = the un-gated,
    // bit-identical posture until serve arms the gate and rewrites it every multi window).
    double miss_scale_[4] = {1.0, 1.0, 1.0, 1.0};
    int64_t rounds_ = 0, proposed_ = 0, accepted_ = 0;
    double ms_total_ = 0.0;
};

// ------------------------------------------------------------------ acceptance calibration (v0.3.3 Stage A 3a-d)
//
// The n-gram tiers used to report every staged draft at probability 1.0f - a certainty the drafter has
// never demonstrated.  The planner prices a growth step with the CUMULATIVE product of the reported
// probabilities (specpilot_allocate), so 1.0f made every n-gram round look free.  These two pure
// helpers replace that with an EWMA of the acceptance the adapter actually observed in
// on_commit_rollback (drafts offered vs accepted).  Pure CPU, no engine state: the unit suite grades
// them with no GPU.  The adapters gate the REPORTED probability on the SpecPilot posture they see at
// open (DrafterOpenConfig::multi_mode_support); with SpecPilot off they keep reporting 1.0f exactly as
// shipped, and the EWMA is folded either way (pure bookkeeping, zero behaviour change).

/// The neutral prior for a cold adapter's acceptance EWMA: 0.5, the maximally uncertain rate in
/// [0, 1].  It keeps a cold adapter out of both failure modes - 0 would freeze every plan at the
/// anchor row until the first observation lands, 1.0 is the unearned certainty this replaces.
inline constexpr double kAcceptancePrior = 0.5;

/// One EWMA step (alpha 0.25, the §348 admission EWMA's rate) of the observed per-round acceptance
/// accepted/proposed.  A round that offered nothing (proposed <= 0) observes nothing and returns the
/// EWMA unchanged.  The observation is clamped to [0, 1], and the prior keeps the result strictly
/// above 0: a cold or badly-rejecting adapter never collapses to "never draft again" on one sample.
inline double acceptance_ewma_step(double ewma, int64_t proposed, int64_t accepted, double alpha = 0.25) {
    if (proposed <= 0) return ewma;
    const double obs = std::min(1.0, std::max(0.0, (double) accepted / (double) proposed));
    return (1.0 - alpha) * ewma + alpha * obs;
}

// ------------------------------------------------------------------ DrafterRingMapper (v0.3.3 Stage A 3a-c)
//
// The serve used to bind a stream's drafter ring to its slot id (ring = r.id): with --batch auto's 16
// slots against DFlash2's 4-ring pool that pinned streams to rings statically, and any active slot at
// or past max_rings had no ring in the pool at all.  The mapper hands rings out LRU-by-round instead:
// a live stream keeps the ring it holds, a stream without a ring takes the least-recently-used one,
// and a ring held by a stream outside the window's live set is simply evicted - the drafter's ring
// state is transcript-keyed and self-defending (begin_turn's LCP rule), so a reused ring needs no
// cleanup here.  Pure CPU bookkeeping (no CUDA, no engine state), the ring count a constructor
// parameter, so the unit suite grades it with no GPU.
//
// Contract: while the number of simultaneously live streams is <= n_rings, no two live streams share
// a ring (serve asks for at most 4 at a time - the multi spec band - against a 4-ring pool).  A
// released ring ages to the front of the LRU queue, so a free ring always beats a held one.
struct DrafterRingMapper {
    explicit DrafterRingMapper(int n_rings = 4) { configure(n_rings); }

    void configure(int n_rings) {
        n_rings_ = std::max(1, n_rings);
        owner_.assign((size_t) n_rings_, -1);       // ring -> stream id holding it (-1: free)
        last_use_.assign((size_t) n_rings_, -1);    // ring -> the round it was last handed out
        held_.clear();                              // stream id -> its ring
    }

    /// Hand `stream_id` a ring for `round` (a monotonic window counter) and return it.  Idempotent:
    /// re-asking for a stream that still holds its ring - within a round or a later one - returns the
    /// same ring and refreshes its recency.
    int assign(int64_t stream_id, int64_t round, int64_t* evicted_stream_out,
               bool* freshly_assigned_out = nullptr) {
        const auto it = held_.find(stream_id);
        if (it != held_.end()) {
            const int ring = it->second;
            if (ring >= 0 && ring < n_rings_ && owner_[(size_t) ring] == stream_id) {
                last_use_[(size_t) ring] = round;
                if (evicted_stream_out) *evicted_stream_out = -1;
                if (freshly_assigned_out) *freshly_assigned_out = false;
                return ring;
            }
            held_.erase(it);   // defensive: a hold the owner vector no longer agrees with
        }
        // Least-recently-used ring: smallest last_use, ties by smallest index.  A ring still held by a
        // stream outside this window's live set is simply evicted - that stream is no longer live.
        int best = 0;
        for (int r = 1; r < n_rings_; ++r)
            if (last_use_[(size_t) r] < last_use_[(size_t) best]) best = r;
        const int64_t prev = owner_[(size_t) best];
        if (prev >= 0) held_.erase(prev);
        owner_[(size_t) best] = stream_id;
        held_[stream_id] = best;
        last_use_[(size_t) best] = round;
        if (evicted_stream_out) *evicted_stream_out = (prev >= 0 ? prev : -1);
        if (freshly_assigned_out) *freshly_assigned_out = true;
        return best;
    }

    int assign(int64_t stream_id, int64_t round) {
        return assign(stream_id, round, nullptr, nullptr);
    }

    /// Release a stream's hold; its ring becomes reusable and ages to the front of the LRU queue.
    /// Pure bookkeeping - the drafter's ring state is transcript-keyed, so nothing on the device
    /// needs to happen for a release.
    void release(int64_t stream_id) {
        const auto it = held_.find(stream_id);
        if (it == held_.end()) return;
        const int ring = it->second;
        held_.erase(it);
        if (ring >= 0 && ring < n_rings_ && owner_[(size_t) ring] == stream_id) {
            owner_[(size_t) ring] = -1;
            last_use_[(size_t) ring] = -1;
        }
    }

    void reset() { configure(n_rings_); }

    int n_rings() const { return n_rings_; }

    /// The ring `stream_id` holds, or -1 (inspection: the census and the unit suite).
    int ring_of(int64_t stream_id) const {
        const auto it = held_.find(stream_id);
        return it == held_.end() ? -1 : it->second;
    }

private:
    int n_rings_ = 4;
    std::vector<int64_t> owner_;
    std::vector<int64_t> last_use_;
    std::unordered_map<int64_t, int> held_;
};

// ------------------------------------------------------------------ M19-1 adaptive controllers (pure CPU)

/// Controller 1: dynamic SpecPilot <-> ping-pong crossover selector based on measured throughput rates.
class SpecPilotCrossoverController {
public:
    static constexpr int kMaxTrackedC = 8;
    void configure(bool enabled, int max_c, bool high_vram_85pct, int initial_min_t = 4);
    void set_high_vram(bool hi) { high_vram_ = hi; }
    bool enabled() const { return enabled_; }
    int max_c() const { return max_c_; }
    int effective_min_t() const { return cur_min_t_; }
    int64_t flips() const { return flips_; }
    double sp_multi_acc_ewma() const { return sp_samples_[2] > 0 ? sp_acc_ewma_[2] : 1.20; }
    double pp_ms_per_row_ewma() const {
        return (pp_samples_[2] > 0 && pp_rate_ewma_[2] > 0.0) ? (1.0 / pp_rate_ewma_[2]) : 0.0;
    }
    double sp_rate_ewma(int c) const { return (c >= 0 && c <= kMaxTrackedC) ? sp_rate_ewma_[c] : 0.0; }
    double pp_rate_ewma(int c) const { return (c >= 0 && c <= kMaxTrackedC) ? pp_rate_ewma_[c] : 0.0; }
    double sp_acc_ewma(int c) const { return (c >= 0 && c <= kMaxTrackedC) ? sp_acc_ewma_[c] : 0.0; }
    int flips_at(int c) const { return (c >= 0 && c <= kMaxTrackedC) ? flips_at_c_[c] : 0; }
    // v0.4.5 Stage C1.3: probe-state accessors (the host-side unit tests pin the drain arithmetic).
    int pp_init_probe_rem(int c) const { return (c >= 0 && c <= kMaxTrackedC) ? pp_init_probe_rem_[c] : 0; }
    int sp_reprobe_rem(int c) const { return (c >= 0 && c <= kMaxTrackedC) ? sp_reprobe_rem_[c] : 0; }
    int pp_since_reprobe(int c) const { return (c >= 0 && c <= kMaxTrackedC) ? pp_since_reprobe_[c] : 0; }
    bool should_use_pingpong(int active_c) const;
    /// v0.4.5 Stage C1.3: the per-window mode predicate.  Non-const (it may ARM a probe) but it must
    /// never DECREMENT a probe counter on read: both dispatch sites ask it on the same tick, so a read
    /// side effect would fire twice per tick and land the 4th probe window in the wrong place.
    bool should_run_pingpong_window(int active_c, bool can_engage_pp = true);
    void note_solo_w1(double w1_ms);
    void note_specpilot_multi(int active_c, double accepted_per_stream, double w_multi_ms);
    void note_pingpong_window(int active_c, double pp_window_ms);
    bool evaluate(int active_c, double w_multi_est_ms);

private:
    bool enabled_ = false;
    int max_c_ = 4;
    bool high_vram_ = false;
    int cur_min_t_ = 4;
    int64_t flips_ = 0;
    double w1_solo_ms_ = 0.0;
    double sp_rate_ewma_[kMaxTrackedC + 1] = {};
    double pp_rate_ewma_[kMaxTrackedC + 1] = {};
    double sp_acc_ewma_[kMaxTrackedC + 1] = {};
    int sp_samples_[kMaxTrackedC + 1] = {};
    int pp_samples_[kMaxTrackedC + 1] = {};
    int flips_at_c_[kMaxTrackedC + 1] = {};
    bool use_pp_for_c_[kMaxTrackedC + 1] = {};
    int dwell_windows_[kMaxTrackedC + 1] = {};
    // v0.4.5 Stage C1.3: the guard-2 probe.  pp_init_probe_rem_ counts the initial calibration
    // windows (ping-pong measured instead of trusting pp_win_prior); sp_reprobe_rem_ counts the
    // recovery re-probe windows (SpecPilot re-measured while ping-pong is selected); pp_since_reprobe_
    // is the backoff clock (128/256/512 windows since the last flip at this C).  pp_probe_c_ /
    // sp_reprobe_c_ name the C each probe was armed at: the predicate is asked with n_act at site A
    // and wrows.size() at site B, and a probe armed at one C and noted at another can never drain.
    int pp_init_probe_rem_[kMaxTrackedC + 1] = {};
    int sp_reprobe_rem_[kMaxTrackedC + 1] = {};
    int pp_since_reprobe_[kMaxTrackedC + 1] = {};
    int pp_probe_c_ = -1;
    int sp_reprobe_c_ = -1;
};

/// Controller 2: 8-bin unbiased conditional reliability curve for automatic draft confidence tuning.
class DraftConfAutotuner {
public:
    static constexpr int kBins = 8;
    void configure(bool enabled, float init_conf = 0.25f);
    bool enabled() const { return enabled_; }
    float current_conf() const { return cur_conf_; }
    float scheduler_cum_conf() const {
        return enabled_ ? std::clamp(0.06f + 0.42f * cur_conf_, 0.12f, 0.25f) : cur_conf_;
    }
    int64_t verify_windows() const { return verify_windows_; }
    int64_t recalibrations() const { return recalibrations_; }
    void note_verify(const float* probs, int kd, int n_accepted);
    bool maybe_recalibrate(double w1_ms, double w2_ms);
    float recalibrate_now(double w1_ms, double w2_ms);
    double bin_rate(int b) const;
    float calibrate_prob(float raw) const;

private:
    void rebuild_isotonic();
    bool enabled_ = false;
    float cur_conf_ = 0.25f;
    int64_t verify_windows_ = 0;
    int64_t recalibrations_ = 0;
    double trials_[kBins] = {};
    double hits_[kBins] = {};
    double prob_sum_[kBins] = {};
    float iso_x_[kBins] = {};
    float iso_y_[kBins] = {};
};

}  // namespace hydragen
