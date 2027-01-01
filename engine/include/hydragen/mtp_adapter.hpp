// engine/include/hydragen/mtp_adapter.hpp - the clean-sheet MTP draft adapter (v0.3.3 Stage B).
//
// TWO LOADER BACKENDS, ONE ADAPTER:
//   1. direct GGUF: the target model's OWN `blk.<mtp>.*` tensors (the MTP layer of a Qwen4-family
//      checkpoint, read from the target shards through strata::GgufModel).  Every tensor the loader
//      reads is shape-gated against the geometry BEFORE a single byte reaches the device (mtp_gate_check
//      below is the shipped gate, pure CPU, and the [mtp] unit arm grades it).
//   2. standalone Flash-Next MTP: the rt-dir written by tools/mtp_rt.py (experts.bin + dense.bin +
//      dense.txt) for a model whose MTP layer ships as its own packed GGUF.
//
// RESIDENCY LAW (HG_MTP_EXPERTS_VRAM, default "auto"): the routed-expert tier is allocated ONCE at
// open(), BEFORE any trunk ExpertCache sizing can claim the bytes, and is NEVER evicted into or taken
// from trunk slots.  "auto" picks HOST whenever the card is under the 20480 MiB floor (so every 12 GB
// and 16 GB card keeps 100 % of its trunk ExpertCache for both families), and VRAM only when the card
// is >= 20480 MiB AND its free VRAM covers the routed bytes plus a 1 GiB headroom; "1" forces VRAM,
// "0" forces host.  Host = cudaHostAlloc(cudaHostAllocMapped) + cudaHostGetDevicePointer (0 B VRAM,
// the K experts read over PCIe UVA).  mtp_residency_decide() below is the shipped decision, pure CPU.
//
// KERNEL REUSE, NO NEW MATH: the draft step runs the shipped kernels only - native_mmvq, gr_read /
// gr_write, native_qsa_rms_norm_{weighted,grouped}, native_rope_apply, kv_append, qsa_decode_attn,
// native_router_topk, shared_expert_multi, native_expert_grouped / moe_grouped_s2 (+ the shared
// moe_group_resident group builder), moe_combine, the trunk NativeHead for draft logits.  The MTP
// layer attends over its OWN dense sliding-window K/V (a per-stream FP16 ring, no SessionState, no
// indexer state); the four `blk.<mtp>.indexer.*` tensors are skipped with a logged line - a missing
// indexer must not refuse.
//
// CUDA-header-free public header (opaque device pointers), the drafter_adapter.hpp law: CPU-only
// tests and the registry hold the adapter cleanly.  The pure helpers (residency decision, geometry
// derivation, shape gate) live HERE so the unit suite grades the shipped code, not a copy.
#pragma once

#include "hydragen/drafter_adapter.hpp"
#include "strata/kernels/qsa.hpp"   // strata::kernels::QsaShapes (mtp_kernel_shapes below); the header carries no CUDA headers, so this stays CPU-safe

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hydragen {

// ------------------------------------------------------------------ the residency law (pure)

/// HG_MTP_EXPERTS_VRAM parse: "auto" (default) | "1" (force VRAM) | "0" (force host).
enum class MtpResidencyMode { Auto, ForceVram, ForceHost };

/// Where the routed-expert tier lives once allocated.
enum class MtpExpertsResidency { Host, Vram };

inline constexpr uint64_t kMibBytes = 1024ull * 1024ull;
inline constexpr uint64_t kGibBytes = 1024ull * kMibBytes;
/// The auto rule's headroom: VRAM only when the card's free VRAM covers the routed bytes PLUS this.
inline constexpr uint64_t kMtpResidencyHeadroomBytes = 1ull * kGibBytes;
/// The auto rule's card floor (msg_a87c1dcb9438): HOST whenever the card is under this many MiB
/// (STRICT less-than), so every 12 GB and 16 GB card keeps 100 % of its trunk ExpertCache.  Named in
/// MiB because the parameter that carries it is; mtp_residency_decide converts it exactly once.
inline constexpr int64_t kMtpResidencyAutoFloorMiB = 20480;

/// Parses the HG_MTP_EXPERTS_VRAM value.  False (out unchanged) for anything but "auto"/"1"/"0"
/// (empty string reads as "auto", the shipped default).
bool mtp_residency_mode_parse(const std::string& raw, MtpResidencyMode& out);

/// The shipped auto decision, unit-explicit (msg_f0c3b9882199): `total_vram_mib` is MiB, `free_bytes`
/// and `expert_bytes` are bytes.  HOST whenever `total_vram_mib < kMtpResidencyAutoFloorMiB` (strict);
/// else VRAM iff `free_bytes >= expert_bytes + kMtpResidencyHeadroomBytes`.  The forced modes ignore
/// both.  The single MiB->byte conversion happens exactly once inside, so the 20480 floor and the
/// 1 GiB headroom can never be applied at the wrong scale.  Pure - the [mtp] unit arm grades this.
MtpExpertsResidency mtp_residency_decide(MtpResidencyMode mode, int64_t total_vram_mib, uint64_t free_bytes,
                                         uint64_t expert_bytes);

// ------------------------------------------------------------------ MTP geometry (pure)

/// The MTP layer's geometry, derived from the target RuntimeGeometry.  Qwen4-35B-A3B (measured):
/// N=2048, FF=512, NE=256, K=8, HC=4, hc_lr=256, head_dim=256, n_head=16, n_head_kv=2, H=8192.
struct MtpGeometry {
    int64_t n_embd = 0;    ///< N: one residual stream's width
    int64_t n_ff = 0;      ///< FF: the routed expert width (the shared expert matches it)
    int64_t n_expert = 0;  ///< NE
    int64_t k_expert = 0;  ///< K: experts routed per token
    int64_t hc = 0;        ///< HC: hyper-connection streams
    int64_t hc_lr = 0;     ///< the HC bottleneck rank
    int64_t head_dim = 0;  ///< HD
    int64_t n_head = 0;    ///< NH
    int64_t n_head_kv = 0; ///< NKV
    int64_t n_rot = 0;     ///< rotated rope channels (the target's rope config; the MTP layer shares it)
    /// H: the hyper-connection stack's width - hc streams of n_embd (Qwen4: 4 * 2048 = 8192).
    int64_t hc_dim() const { return hc * n_embd; }
};

/// Derives the MTP geometry from the target's RuntimeGeometry.  False (with `err`) when the target
/// reports no MTP layer or any dimension the layer cannot run (non-positive, n_head not a multiple
/// of n_head_kv, n_rot out of (0, head_dim]).
/// v0.3.6 L3 (the standalone Flash-Next rt-dir guard): `external_rt_pack` is the rt-pack exemption the
/// adapter passes when the MTP layer ships OUTSIDE the trunk GGUF (tools/mtp_rt.py's experts.bin +
/// dense.bin + dense.txt).  Such a trunk legitimately reports n_mtp_layers == 0, so ONLY that one
/// refusal is skipped when the caller declares an external rt pack; every dimension, head-multiple,
/// n_rot, head_dim and shared-FF check still runs in both postures.  The defaulted parameter keeps
/// every existing 3-argument call (and the synthetic unit-test branch) bit-identical.
bool mtp_geometry_from_runtime(const RuntimeGeometry& rg, MtpGeometry& out, std::string& err,
                               bool external_rt_pack = false);

/// The QsaShapes the draft layer hands the shipped QSA kernel family: kv_append_step's append and
/// qsa_decode_attn_batch's dense window attention - the adapter's only two kernel-family entry
/// points.  The layer runs NO indexer (its four blk.<mtp>.indexer.* tensors are skipped, the
/// dense-ring law above), but the family's entry points take a COMPLETE geometry: kv_append_step
/// validates one and refuses a half-set-up QsaShapes ("qsa: kv_append: geometry is not set up") -
/// the 0.3.3 regression this function exists to prevent.  The idx_* fields are inert on the dense
/// path (no indexer kernel is launched; the append/decode kernels read only n_head, n_head_kv,
/// head_dim and page_size), so they carry the TARGET's declared indexer geometry when the target
/// declares one, and valid sentinels when it does not - an indexer-less trunk's zeros would fail
/// validate() just the same (idx_n_head 1..32 else 1, idx_dim >= n_rot else head_dim, idx_block
/// >= 2 else 4, idx_top_k the layer's own selection window kMtpAttnWindow).  The layer's own
/// indexer weights are never loaded, so they are not a source.  page_size stays 1 (the dense
/// ring's granule: one page = one cell, identity page table) and idx_pool_f16 stays 0 (no indexer
/// pool exists).  Pure - the [mtp kernel shapes] unit arm grades it against validate()'s own
/// predicates for both an indexer-bearing and an indexer-less target.
strata::kernels::QsaShapes mtp_kernel_shapes(const RuntimeGeometry& rg, const MtpGeometry& g);

/// The empty-state reset of one stream's ring bookkeeping: the single sequence begin_turn's no-LCP
/// path and invalidate_stream/invalidate_all both apply, so an invalidated stream and a freshly
/// bound one are in exactly the same state and the next feed re-seeds the ring from empty (the
/// ring_last < 0 branch), where a stale ring_last would make ring_advance refuse the re-feed as a
/// gap.  dflash2's law (Dflash2Drafter::invalidate_ring): the transcript is cleared WITH the ring's
/// coverage - the ring's rows were computed from the old lineage's tokens.  Pure.
void mtp_reset_stream_context(int64_t& ring_last, int64_t& ring_valid, int64_t& pre_base, int64_t& pre_last,
                              bool& feed_dirty, std::vector<int32_t>& transcript);

// ------------------------------------------------------------------ the fail-closed shape gate (pure)

/// One tensor as the loader sees it: the GGUF name, its shape IN GGUF ORDER (dim 0 varies fastest),
/// and the ggml type id.
struct MtpTensorView {
    std::string name;
    std::vector<uint64_t> shape;
    int type = 0;
};

/// One refusal: the tensor, the geometry-derived expected shape, and what the file actually held.
struct MtpGateIssue {
    std::string tensor;
    std::string expected;
    std::string got;
};

/// The 26 tensors the MTP layer reads, with their geometry-derived expected shapes (GGUF order:
/// dim 0 varies fastest; 2-D linears are {n_in, n_out}, 3-D expert tensors {n_in, n_out, NE}).
/// `p` is the layer prefix ("blk.40." for Qwen4-35B-A3B's MTP layer).  Shipped table - the loader
/// and the [mtp] gate arm both grade against it.
std::vector<std::pair<std::string, std::vector<uint64_t>>> mtp_gate_table(const MtpGeometry& g,
                                                                           const std::string& p);

/// The four `indexer.*` tensors: SKIPPED with a logged line when present, never required - the MTP
/// layer has no indexer state, and a missing indexer must not refuse.
std::vector<std::string> mtp_gate_skipped(const std::string& p);

/// The shipped fail-closed gate.  Every one of the 26 required tensors must be present with exactly
/// its geometry-derived shape; anything else in `tensors` (a name outside the required+skipped set,
/// or a duplicate) is also refused.  Issues name the tensor and both shapes.  False => the loader
/// must not allocate a single device byte.
bool mtp_gate_check(const MtpGeometry& g, const std::string& prefix,
                    const std::vector<MtpTensorView>& tensors, std::vector<std::string>& skipped_indexers,
                    std::vector<MtpGateIssue>& issues);

/// Whether a 3-D expert tensor's ggml type is one the native expert path can read.  The contract is
/// "native-quantized, and never assume the 2-bit cpu::BLOB layout": Q4_K / Q5_K / Q6_K / Q8_0 and the
/// IQ* family all pass here; the loader additionally checks the (gate/up, down) PAIR against
/// native_expert_supported() at boot, so an uncovered pair refuses loudly instead of mis-reading.
bool mtp_expert_type_ok(int ggml_type);

// ------------------------------------------------------------------ the Qwen4 <-> dense-contract name map

/// One row of the WRITTEN-DOWN name map (addendum 4b): a GGUF source tensor (already prefixed) and the
/// dense-contract name it feeds, with the dense-contract rows/cols (dense.txt orientation) and kind.
/// A source that feeds TWO contract tensors - the eh_proj split (first/second N inputs) and the two
/// down_inject column splits (first LR outputs + last HC) - carries TWO rows sharing `source`, told
/// apart by `part`.  The three routed-expert tensors are blob rows: empty `dense`, kind "blob".
struct MtpNameMapRow {
    std::string source;  ///< the GGUF tensor name, prefixed ("blk.40.attn_q.weight")
    std::string dense;   ///< the dense-contract name ("self_attn.q_proj.weight"); "" for blob rows
    int64_t rows = 0;    ///< dense-contract rows (for blob rows: the GGUF dim-0)
    int64_t cols = 0;    ///< dense-contract cols (for blob rows: the GGUF dim-1)
    std::string kind;    ///< the dense.txt kind: f32 | bf16 | q8_0 | blob
    std::string part;    ///< the split tag: "" | "embedding" | "hidden" | "down" | "inject" | "gate" | "up"
};

/// The written-down map: all 26 gate-table sources to their dense-contract names - 23 sources feed the
/// 26 contract names (eh_proj and the two down_inject tensors each split into two rows) and the three
/// ffn_*_exps tensors are blob rows with no dense name.  Both backends print it at boot; the
/// Flash-Next backend grades dense.txt against it (unknown rows refuse by name).
std::vector<MtpNameMapRow> mtp_name_map(const MtpGeometry& g, const std::string& prefix);

/// Enforces the map against the shipped gate table: every row's source must be present with exactly
/// the shape the split/blob relation predicts (a 2-D linear's dense {rows, cols} is the GGUF {cols,
/// rows}; a norm's dense {1, W} is the GGUF {W}; eh_proj {2N, N} = fc_embedding + fc_hidden; a
/// down_inject {H, LR+HC} = down {LR, H} + inject {HC, H}), every gate-table source must be covered
/// exactly, and the dense destinations must be the 26 contract names.  A renamed or re-shaped source
/// refuses BY NAME (issues name it).  False => issues non-empty; both backends call this at boot
/// before a single byte is uploaded.
bool mtp_name_map_check(const MtpGeometry& g, const std::string& prefix, std::vector<MtpGateIssue>& issues);

// ------------------------------------------------------------------ the adapter

/// The MTP draft adapter (IDrafterAdapter).  Registered under the name "mtp".
class MtpAdapter final : public IDrafterAdapter {
public:
    MtpAdapter();
    ~MtpAdapter() override;

    const char* name() const override { return "mtp"; }
    TapSpec taps() const override;

    using IDrafterAdapter::open;
    bool open(const DrafterOpenConfig& cfg, std::string& err) override;

    bool bind_stream(int64_t stream_id, std::string& err) override;
    void unbind_stream(int64_t stream_id) override;
    // v0.3.5 V1.5 (interleaved M-RoPE hooks, the scope ruling's follow-up line): the serve lane hands the
    // stream's accumulated rotary shift here after a vision prefill, alongside the same value it gives
    // CompositionHook::set_stream_mrope_delta.  It lands on the StreamState the h_pos stagings read
    // (rotary = cell + mrope_delta); the ring's cells, transcript and step rows keep naming cells.  An
    // unbound stream is a no-op, and the invalidate/begin_turn resets zero the shift with the ring re-seed.
    void set_stream_mrope_delta(int64_t stream_id, int64_t delta) override;
    // The dflash2 invalidate law (Dflash2Drafter::invalidate_ring): a multi-stream window interrupting
    // a single-stream draft lineage makes the bound streams' ring rows stale - reset the ring's
    // bookkeeping AND the transcript together (mtp_reset_stream_context, the sequence begin_turn's
    // no-LCP path shares) so the next feed re-seeds the ring from empty instead of tripping
    // ring_advance's gap refusal, and count it in the census (SpecCensus::ring_invalidations).
    void invalidate_stream(int64_t stream_id) override;
    void invalidate_all() override;
    // The dflash2 telemetry law (ruling iii): per-stream miss EWMA on the bound-stream map, folded
    // with miss_rate_ewma_step, cold prior for unbound streams.  pool_ms_per_row stays engine-level.
    void note_window_telemetry(int64_t stream_id, double miss_rate, double pool_ms_per_row) override;
    double stream_miss_ewma(int64_t stream_id) const override;

    bool begin_turn(int64_t stream_id, const int32_t* prompt_tokens, int64_t n_tokens, int ring = 0) override;
    bool on_prefill_taps(int64_t stream_id, const int32_t* token_ids, int64_t n_tokens, int64_t pos0,
                         const float* tap_rows, std::string& err, int ring = 0) override;
    bool on_window_context(int64_t stream_id, const void* dev_tap_rows, const int32_t* token_ids, int64_t n_tokens,
                           int64_t pos0, std::string& err, int ring = 0) override;

    bool draft_launch(int64_t stream_id, const DraftLaunchInput& in, std::string& err) override;
    int64_t draft_finish(int64_t stream_id, int32_t* out_ids, float* out_probs, int64_t out_cap,
                         std::string& err) override;
    const DraftStepDist* step_dist(int64_t stream_id, int step) const override;
    void on_commit_rollback(int64_t stream_id, int64_t proposed, int64_t accepted, const int32_t* committed_tokens,
                            int64_t n_committed, int64_t pos_first_emitted, int ring = 0) override;

    uint64_t vram_bytes() const override;
    const char* head_mode() const override { return "native"; }
    SpecCensus census() const override;
    /// §v0.3.3 Stage B 4b: the resolved residency facts (backend, expert tier, the card's state at the
    /// decision) for the serve census line and the INFO protocol line; reads the same Impl fields the
    /// boot residency banner prints.  present is false until open() succeeds.
    MtpCensusFacts mtp_census() const override;

    // Impl is declared here - PUBLIC, but an incomplete type (the definition lives in the .cpp, with
    // every CUDA type inside it) - because the .cpp's forward helpers (mtp_front / mtp_rest /
    // mtp_stream_alloc / mtp_feed_taps) take it by reference.  The pimpl pointer stays private, and
    // no CUDA type crosses this header.
    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
    bool open_ = false;
};

/// Registers "mtp" with DrafterRegistry::instance().
void register_mtp_drafter();

// ------------------------------------------------------------------ the layer's own dense KV law
//
// The MTP layer attends over its OWN K/V: a per-stream FP16 ring of kMtpKvCap cells (page_size 1,
// an identity page table), read through a sliding window of the last kMtpAttnWindow cells.  No
// SessionState, no indexer, no trunk pool.  The window matches the trunk QSA layers' selection
// budget (idx_top_k 2048 on the measured artifact); the cap is two windows so a round's appends and
// the window's read range never collide.
inline constexpr int64_t kMtpKvCap = 8192;
inline constexpr int64_t kMtpAttnWindow = 2048;

}  // namespace hydragen
