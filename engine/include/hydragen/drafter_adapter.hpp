// engine/include/hydragen/drafter_adapter.hpp - the v0.3.0 M11 speculative-decoding contracts (§364/§456
// deliverable 4; doc/designs/v030-modular-architecture.md section 2).  INTERFACE ONLY at this scaffold stage:
// zero implementation coupling - Dflash2Adapter / NgramSuffixAdapter / SpecPilot porting is M11-A/B work.
//
// The zero-tax law applies here too: a drafter is dispatched at round boundaries (launch/finish/commit), never
// from inside a captured graph node.  The types below are host-side descriptors and opaque device handles -
// this header includes no CUDA, so CPU code (tests, the registry, the scheduler) can hold an IDrafterAdapter.
//
// Lifecycle per the design doc: open -> bind_stream / unbind_stream per stream; on_prefill_taps feeds the
// prompt's taps; draft_launch / draft_finish run one draft round beside the verifier; on_commit_rollback
// reconciles the drafter's context with what the verifier accepted; census reports the round counters.
// TapSpec declares what the drafter consumes from the target: empty for token-only drafters (n-gram/suffix),
// hidden taps for DFlash2/EAGLE/MTP.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace hydragen {

/// What a drafter consumes from the target model.  `layers` empty == token-only (zero-VRAM n-gram/suffix);
/// hidden-tap drafters (DFlash2/EAGLE/MTP) name the target layers whose activations they read.
struct TapSpec {
    std::vector<int64_t> layers;    ///< target layer indices whose hidden activations feed the drafter
    bool hidden_states = false;     ///< true: tap rows are hidden activations; false: token ids only
    int64_t max_draft_tokens = 0;   ///< the drafter's block ceiling (0: the scheduler picks the width)
    bool needs_vocab_taps = false;  ///< true: the drafter also binds the target's embed/head (DFlash2 does)

    /// Token-only drafter: no taps at all (the NgramSuffixAdapter posture).
    bool token_only() const { return layers.empty() && !hidden_states; }
};

/// The round counters every drafter reports (the `census` lifecycle step; the serve census lines print it).
struct SpecCensus {
    int64_t rounds = 0;         ///< draft rounds run
    int64_t proposed = 0;       ///< draft tokens proposed across rounds
    int64_t accepted = 0;       ///< draft tokens the verifier accepted
    int64_t ring_adopts = 0;    ///< turns that adopted the drafter's context ring (epoch kept)
};

/// The drafter lifecycle (M11).  Device pointers are OPAQUE (a cudaStream_t / device buffer as void*): the
/// interface never names a CUDA type, so the core, the tests and a CPU-only drafter share it.
class IDrafterAdapter {
public:
    virtual ~IDrafterAdapter() = default;

    virtual const char* name() const = 0;
    virtual TapSpec taps() const = 0;

    /// One-time setup (load weights / capture graphs); false with `err` on failure.
    virtual bool open(std::string& err) = 0;

    /// Attach / detach one conversation stream's drafter context (rings, transcripts).
    virtual bool bind_stream(int64_t stream_id, std::string& err) = 0;
    virtual void unbind_stream(int64_t stream_id) = 0;

    /// Feed the prompt/committed context for a turn.  `token_ids` are host ids; `tap_rows` (host, row-major,
    /// taps x n_tokens x n_embd) is null for a token-only drafter.
    virtual void on_prefill_taps(int64_t stream_id, const int32_t* token_ids, int64_t n_tokens, int64_t pos0,
                                 const float* tap_rows) = 0;

    /// Launch one draft round for `stream_id` beside the verifier.  `device_stream` is the opaque stream
    /// handle; `max_draft` is the width the ISpecScheduler chose for this round.
    virtual bool draft_launch(int64_t stream_id, void* device_stream, int64_t max_draft, std::string& err) = 0;

    /// Wait for the round and read the proposed ids (host copy; count returned, ids into `out_ids`).
    virtual int64_t draft_finish(int64_t stream_id, int32_t* out_ids, int64_t out_cap) = 0;

    /// Reconcile the drafter's context after the verifier committed `accepted` of `proposed` drafts (the
    /// rollback half of the generic verify/commit contract).
    virtual void on_commit_rollback(int64_t stream_id, int64_t proposed, int64_t accepted) = 0;

    virtual SpecCensus census() const = 0;
};

/// The draft-width / admission policy (M11).  Reads live per-T latency telemetry from the wide-batch executor
/// and answers the two window-setup questions: run speculation at all this window, and how wide.
struct SpecLatencyTelemetry {
    int64_t t_batch = 0;            ///< the window's token count (the per-T latency key)
    double decode_ms_per_tok = 0.0; ///< recent decode latency at this T
    double verify_ms = 0.0;         ///< recent verify cost at this T
    double accept_rate = 0.0;       ///< drafter accept rate over the recent window
};

class ISpecScheduler {
public:
    virtual ~ISpecScheduler() = default;

    virtual const char* name() const = 0;

    /// Whether to run speculation for a window of `tele.t_batch` tokens (admission policy).
    virtual bool admit_speculative(const SpecLatencyTelemetry& tele) = 0;

    /// The draft width k for the next round (0: skip this round).
    virtual int64_t draft_width(const SpecLatencyTelemetry& tele) = 0;

    /// Feed the finished round back in (the telemetry the policy steers on).
    virtual void note_round_result(int64_t proposed, int64_t accepted, double round_ms) = 0;
};

}  // namespace hydragen
