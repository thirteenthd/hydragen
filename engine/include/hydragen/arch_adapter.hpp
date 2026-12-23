// engine/include/hydragen/arch_adapter.hpp - the v0.3.0 M10 model-architecture adapter contract (§364/§456).
//
// THE ZERO-TAX MODULARITY LAW (doc/designs/v030-modular-architecture.md): this interface is dispatched ONLY at
// model-load and window-setup boundaries - never inside per-token GPU kernels and never inside captured CUDA
// graph nodes.  Everything here is pure host-side data: no CUDA, no pool, no kernel header.  The scaffold stage
// wires these classes into tests + the registry only; the shipped serve path is untouched.
//
// The contract: a model family answers four questions for the architecture-agnostic core -
//   * derive_geometry:      the GGUF's strata::core::ModelGeometry -> an architecture-agnostic RuntimeGeometry
//                           (the M10-A replacement for compile-time-only kCompiledGeometry at orchestration
//                           boundaries; kernels stay specialized on tile/head dims by template, as today).
//   * kv_page_spec:         the declarative KV page (heads, widths, quant terms, optional co-paged indexer) whose
//                           bytes match hydragen::KvPageGeometry::for_model (paged_kv.cpp:29-79) byte-for-byte.
//   * stream_state_spec:    the optional recurrent-state footprint (GDN recurrence + conv + PLE), 0 B for a
//                           pure-attention MoE, matching StreamStateBytes::for_model (paged_kv.cpp:472-490).
//   * required_dense_tensors: the per-layer dense WeightTable names (the routed ffn_*_exps blobs are ExpertSource
//                           business and are NOT listed; the names mirror strata::core::layer_tensors,
//                           family_layout.hpp:154-218, minus those three).
//
// The field map is verified against the real headers in docs/reports/report-m10-scaffold.md section 2 BEFORE
// this file was written; every §456-named field exists in strata::core::ModelGeometry or is a documented
// derivation of it.
#pragma once

#include "strata/core/geometry.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hydragen {

/// Which model family an adapter serves (§456).  Mirrors strata::ModelFamily (model_family.hpp:15-19) without
/// depending on the GGUF layer's vocabulary beyond the arch string.
enum class ArchFamily { kQwen4Exp, kQwen35Moe, kUnknown };

/// What one layer's attention is: GDN linear/recurrent, QSA sparse full attention (co-paged indexer), or plain
/// dense GQA (the qwen35moe attention - same shapes, no indexer).
enum class LayerAttnKind { kGdn, kQsa, kGqa };

/// The residual topology: Flash-Next's gated hyper-connections + PLE n-gram window, or a plain pre-norm residual.
enum class ResidualKind { kHyperConnPle, kPreNorm };

/// The 2 MiB VMM physical chunk (strata/core/vmm.hpp:3 "chunks of the device's granularity (2 MiB)").  The
/// reference pool queries the driver (vram_pool.cpp:12); the spec checks the same law as pure arithmetic.
inline constexpr int64_t kVmmChunkBytes = 2 * 1024 * 1024;

/// The architecture-agnostic runtime geometry (§456): the shape the orchestration boundaries need, whatever the
/// family.  `from_model_geometry` / `to_model_geometry` are a lossless round-trip: the §456 field list is the
/// required minimum, and the fidelity fields below carry the remaining ModelGeometry numbers (ssm_*, hc, rope,
/// interval, MTP, rms_eps) so the round-trip rebuilds the struct exactly - the kernels' static_asserts read
/// those, so a lossy round-trip would be a drift the build could not catch.
struct RuntimeGeometry {
    ArchFamily arch_family = ArchFamily::kUnknown;
    ResidualKind residual_kind = ResidualKind::kPreNorm;

    // ---- the §456 contract fields --------------------------------------------------------------
    int64_t n_layers = 0;        ///< ModelGeometry::n_layers (trunk; MTP counted separately)
    int64_t n_kv_layers = 0;     ///< = ModelGeometry::n_qsa_layers() - the full-attention (paged-KV) layers
    int64_t n_gdn_layers = 0;    ///< = ModelGeometry::n_gdn_layers() - the recurrent layers
    int64_t n_embd = 0;
    int64_t n_ff = 0;            ///< routed expert FFN width
    int64_t n_ff_shared = 0;     ///< = ModelGeometry::n_ff_shexp
    int64_t n_head = 0;
    int64_t n_head_kv = 0;
    int64_t head_dim = 0;
    int64_t n_expert = 0;
    int64_t n_expert_used = 0;
    int64_t vocab_size = 0;      ///< = ModelGeometry::n_vocab
    bool has_ple = false;        ///< PLE n-gram history exists (== has_hc: the window is hc_dim-wide)
    bool has_hc = false;         ///< = ModelGeometry::has_hyper_connections()
    bool has_indexer = false;    ///< = ModelGeometry::has_indexer()
    int64_t idx_block = 0;       ///< indexer pooling block (the KV page's native granule)
    int64_t idx_dim = 0;         ///< = ModelGeometry::idx_key_dim
    int64_t gdn_state_floats_per_layer = 0;   ///< ssm_state_size * ssm_v_heads * ssm_state_size (paged_kv.cpp:475)
    int64_t gdn_conv_floats_per_layer = 0;    ///< ssm_conv_channels * (ssm_d_conv - 1)      (paged_kv.cpp:476)
    int64_t ple_bytes = 0;                    ///< 128 rows * hc * n_embd * 4 when has_ple   (paged_kv.cpp:486-487)
    std::vector<LayerAttnKind> layer_attn;    ///< per trunk layer; layer_attn_kind(l) reads it

    // ---- round-trip fidelity fields (the rest of ModelGeometry; see the header note) -----------
    int64_t qsa_interval = 0;    ///< full_attention_interval; 1 == every layer full attention (pure-attention MoE)
    int64_t ssm_state_size = 0;
    int64_t ssm_k_heads = 0;
    int64_t ssm_v_heads = 0;
    int64_t ssm_d_conv = 0;
    int64_t ssm_conv_channels = 0;
    int64_t ssm_value_dim = 0;
    int64_t hc = 0;
    int64_t hc_lr = 0;
    int64_t idx_q_heads = 0;
    int64_t idx_top_k = 0;
    int64_t n_rot = 0;
    int64_t n_mtp_layers = 0;
    double rms_eps = 0.0;
    double rope_freq_base = 0.0;
    bool gdn_silu_gate = false;  ///< false = sigmoid(z) (qwen4exp), true = SiLU(z) (qwen35moe)

    /// The kind of layer `l` (0-based trunk layer).  Out-of-range reads as kGdn only when the vector is empty -
    /// a derived fallback, never a silent wrong answer for a valid index.
    LayerAttnKind layer_attn_kind(int l) const {
        if (l < 0 || l >= (int) layer_attn.size()) return LayerAttnKind::kGdn;
        return layer_attn[(size_t) l];
    }

    /// The 1:1 map from the model file's geometry (the field-by-field table lives in
    /// docs/reports/report-m10-scaffold.md section 2.1; every read comes from geometry.hpp:23-68).
    static inline RuntimeGeometry from_model_geometry(const strata::core::ModelGeometry& g) {
        RuntimeGeometry r;
        switch (g.family) {
        case strata::ModelFamily::Qwen4Exp:   r.arch_family = ArchFamily::kQwen4Exp;  break;
        case strata::ModelFamily::Qwen35Moe:  r.arch_family = ArchFamily::kQwen35Moe; break;
        default:                              r.arch_family = ArchFamily::kUnknown;  break;
        }
        r.has_hc = g.has_hyper_connections();
        r.has_indexer = g.has_indexer();
        // The PLE window is the hc_dim-wide n-gram history (paged_kv.cpp:485-487): it exists exactly when the
        // family runs hyper-connections.  qwen35moe (hc = 0, family_layout.hpp:65) has none.
        r.has_ple = r.has_hc;
        r.residual_kind = r.has_hc ? ResidualKind::kHyperConnPle : ResidualKind::kPreNorm;

        r.n_layers = g.n_layers;
        r.n_kv_layers = g.n_qsa_layers();
        r.n_gdn_layers = g.n_gdn_layers();
        r.n_embd = g.n_embd;
        r.n_ff = g.n_ff;
        r.n_ff_shared = g.n_ff_shexp;
        r.n_head = g.n_head;
        r.n_head_kv = g.n_head_kv;
        r.head_dim = g.head_dim;
        r.n_expert = g.n_expert;
        r.n_expert_used = g.n_expert_used;
        r.vocab_size = g.n_vocab;
        r.idx_block = g.idx_block;
        r.idx_dim = g.idx_key_dim;
        r.gdn_state_floats_per_layer = g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;   // paged_kv.cpp:475
        r.gdn_conv_floats_per_layer = g.ssm_conv_channels * (g.ssm_d_conv - 1);               // paged_kv.cpp:476
        r.ple_bytes = r.has_ple ? 128 * g.hc * g.n_embd * 4 : 0;                              // paged_kv.cpp:486-487

        r.qsa_interval = g.qsa_interval;
        r.ssm_state_size = g.ssm_state_size;
        r.ssm_k_heads = g.ssm_k_heads;
        r.ssm_v_heads = g.ssm_v_heads;
        r.ssm_d_conv = g.ssm_d_conv;
        r.ssm_conv_channels = g.ssm_conv_channels;
        r.ssm_value_dim = g.ssm_value_dim;
        r.hc = g.hc;
        r.hc_lr = g.hc_lr;
        r.idx_q_heads = g.idx_q_heads;
        r.idx_top_k = g.idx_top_k;
        r.n_rot = g.n_rot;
        r.n_mtp_layers = g.n_mtp_layers;
        r.rms_eps = g.rms_eps;
        r.rope_freq_base = g.rope_freq_base;
        r.gdn_silu_gate = (g.family == strata::ModelFamily::Qwen35Moe);

        r.layer_attn.clear();
        r.layer_attn.reserve((size_t) (g.n_layers > 0 ? g.n_layers : 0));
        for (int64_t l = 0; l < g.n_layers; ++l)
            r.layer_attn.push_back(strata::core::is_qsa_layer(g, l) ? LayerAttnKind::kQsa : LayerAttnKind::kGdn);
        return r;
    }

    /// The exact inverse of from_model_geometry (graded by the [m10 arch_adapter] unit).
    inline strata::core::ModelGeometry to_model_geometry() const {
        strata::core::ModelGeometry g;
        switch (arch_family) {
        case ArchFamily::kQwen4Exp:   g.family = strata::ModelFamily::Qwen4Exp;   break;
        case ArchFamily::kQwen35Moe:  g.family = strata::ModelFamily::Qwen35Moe;  break;
        default:                      g.family = strata::ModelFamily::Unknown;    break;
        }
        g.n_embd = n_embd;
        g.n_layers = n_layers;
        g.qsa_interval = qsa_interval;
        g.n_vocab = vocab_size;
        g.rms_eps = rms_eps;
        g.ssm_state_size = ssm_state_size;
        g.ssm_k_heads = ssm_k_heads;
        g.ssm_v_heads = ssm_v_heads;
        g.ssm_d_conv = ssm_d_conv;
        g.ssm_conv_channels = ssm_conv_channels;
        g.ssm_value_dim = ssm_value_dim;
        g.n_head = n_head;
        g.n_head_kv = n_head_kv;
        g.head_dim = head_dim;
        g.n_rot = n_rot;
        g.idx_q_heads = idx_q_heads;
        g.idx_key_dim = idx_dim;
        g.idx_block = idx_block;
        g.idx_top_k = idx_top_k;
        g.hc = hc;
        g.hc_lr = hc_lr;
        g.n_expert = n_expert;
        g.n_expert_used = n_expert_used;
        g.n_ff = n_ff;
        g.n_ff_shexp = n_ff_shared;
        g.n_mtp_layers = n_mtp_layers;
        g.rope_freq_base = rope_freq_base;
        return g;
    }
};

/// The declarative KV page (§456).  Byte-for-byte the arithmetic of KvPageGeometry::for_model
/// (paged_kv.cpp:29-79) for a family that has an indexer; `has_indexer == false` drops the indexer term
/// (idx_key_bytes == 0), which the reference (qwen4exp-only) cannot express.
struct KvPageSpec {
    int64_t n_kv_layers = 0;      ///< the paged (full-attention) layers
    int64_t page_tokens = 0;
    int64_t native_granule = 0;   ///< the page must be a whole multiple of this (paged_kv.cpp:31-39)
    bool has_indexer = false;
    int64_t kv_codes_bytes = 0;   ///< INT8 K and V codes, one page one layer   (paged_kv.cpp:44)
    int64_t kv_scale_bytes = 0;   ///< FP16 scales, one per 64 values           (paged_kv.cpp:45)
    int64_t idx_key_bytes = 0;    ///< co-paged pooled FP16 indexer rows        (paged_kv.cpp:47)
    int64_t page_bytes = 0;       ///< the three summed                       (paged_kv.cpp:48)

    /// Bytes of KV+indexer one token costs across all paged layers (paged_kv.hpp:58).
    int64_t bytes_per_token_all_layers() const {
        return page_tokens > 0 ? n_kv_layers * page_bytes / page_tokens : 0;
    }

    /// The kernel stride law (paged_kv.cpp:57-77) as pure arithmetic against the 2 MiB chunk: the page fits one
    /// chunk, and every component stride (K/V = kv_codes_bytes/2, scales = kv_scale_bytes/2, indexer =
    /// idx_key_bytes) divides the chunk exactly, so a component arena carries no unaddressable slack.
    bool vmm_2mib_aligned() const {
        if (page_bytes <= 0 || page_bytes > kVmmChunkBytes) return false;
        // paged_kv.cpp:57-77 per-component strides: K/V INT8 codes (kv_codes_bytes/2 each), FP16 scales
        // (kv_scale_bytes/2 each), pooled indexer rows.  The shipped pool is qwen4exp-only so it always
        // grades the indexer component; a family WITHOUT an indexer has no such component to address, so
        // it is skipped here (the deviation is documented in report-m10-scaffold.md section 2.5).
        const int64_t strides[3] = { kv_codes_bytes / 2, kv_scale_bytes / 2, idx_key_bytes };
        for (int c = 0; c < 3; ++c) {
            if (c == 2 && !has_indexer) continue;
            const int64_t s = strides[c];
            if (s <= 0 || kVmmChunkBytes % s != 0) return false;
        }
        return true;
    }
};

/// The fixed-size mutable running state of one active stream (§456): 0 B for a pure-attention MoE.
/// Byte-for-byte the arithmetic of StreamStateBytes::for_model (paged_kv.cpp:472-490) for a family with PLE;
/// `has_ple == false` gates the PLE term to 0 (the reference's `hc > 0 ? hc : 4` fallback at :487 is
/// unreachable for a model that has no PLE - see report section 2.3).
struct StreamStateSpec {
    int64_t n_gdn_layers = 0;
    bool gdn_bf16 = true;         ///< §308: BF16 recurrent state by default; conv and PLE stay FP32
    int64_t state_bytes = 0;      ///< all GDN layers' recurrent state            (paged_kv.cpp:482)
    int64_t conv_bytes = 0;       ///< all GDN layers' conv history, FP32         (paged_kv.cpp:483)
    int64_t gdn_bytes = 0;        ///< state + conv                               (paged_kv.cpp:484)
    int64_t ple_bytes = 0;        ///< the PLE history window, FP32               (paged_kv.cpp:486-487)
    int64_t total_bytes = 0;      ///< gdn + ple                                  (paged_kv.cpp:488)

    /// Whether the model has any recurrent per-stream state at all (a pure-attention MoE has none).
    bool has_recurrent_state() const { return n_gdn_layers > 0 || ple_bytes > 0; }
};

/// The M10 adapter interface (§456).  Called at model load and window setup only - the zero-tax law.
class IModelArchAdapter {
public:
    virtual ~IModelArchAdapter() = default;

    virtual ArchFamily family() const = 0;
    virtual const char* name() const = 0;

    /// Whether this adapter serves a GGUF whose general.architecture string is `arch`.
    virtual bool matches_gguf_arch(const std::string& arch) const = 0;

    /// Fill `out` from the model file's geometry; false with `err` when the file contradicts the family.
    virtual bool derive_geometry(const strata::core::ModelGeometry& g, RuntimeGeometry& out, std::string& err) const = 0;

    /// Validate that the compiled strata_kernels / hydragen_v2_core instantiations support `rg` cleanly,
    /// returning false with a descriptive `err` for any unsupported dimension or family invariant.
    virtual bool validate_kernel_support(const RuntimeGeometry& rg, std::string& err) const = 0;

    /// The KV page for `rg` at `page_tokens` (<= 0 selects the family default, 64); false with `err` when the
    /// page cannot be carved from the 2 MiB VMM chunks.
    virtual KvPageSpec kv_page_spec(const RuntimeGeometry& rg, int64_t page_tokens, std::string& err) const = 0;

    /// The per-stream recurrent-state footprint for `rg` (never fails: a pure-attention MoE yields total 0).
    virtual StreamStateSpec stream_state_spec(const RuntimeGeometry& rg, bool gdn_bf16) const = 0;

    /// The dense WeightTable tensor names layer `layer` requires (routed ffn_*_exps blobs excluded).
    virtual std::vector<std::string> required_dense_tensors(const RuntimeGeometry& rg, int layer) const = 0;

    /// Whether the family is loadable straight from GGUF into WeightTable + ExpertSource (the M10-A direct
    /// loader goal) rather than only through an offline --pack conversion.
    virtual bool supports_direct_gguf() const = 0;
};

/// The registry (§456): arch string or family -> adapter; null for anything unknown (the caller refuses the
/// model with its own message, exactly as check_architecture does today).  Declared here, defined in
/// qwen4_exp_adapter.cpp - the one TU that sees both concrete adapter classes without an include-order
/// dependency (the authorized file set has no arch_adapter.cpp; both adapter TUs are always linked together
/// by hydragen_v2.cmake, so the definitions are never missing from a target that sees this header).
class Qwen4ExpAdapter;
class Qwen35MoeAdapter;
class ArchAdapterRegistry {
public:
    static std::unique_ptr<IModelArchAdapter> create_for_arch(const std::string& general_arch);
    static std::unique_ptr<IModelArchAdapter> create(ArchFamily f);
};

}  // namespace hydragen
