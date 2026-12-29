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

/// M14 (§590): how the K and V planes of one page hold their codes.  `kInt8` is the shipped posture - INT8 codes
/// with one FP16 scale per 64 values on both sides, byte-for-byte the page the engine writes today.  `kK8V4` is
/// the asymmetric posture: K stays INT8 (scale per 64), V becomes 4-bit nibbles with one FP16 scale per 32 values.
/// `kQ4` is the symmetric posture: both sides nibbles, FP16 scale per 32 on both sides.
///
/// The 4-bit planes are SPLIT PLANES - the codes of every row in one contiguous array, the scales in another -
/// NOT the packed `block_q4_0` of llama.cpp (`kv_q4.hpp:24-30`).  A `block_q4_0` is 18 B per 32 values, so one
/// row is 256/32*18 = 144 B and one 64-token page is 64*2*144 = 18,432 B per layer; 2,097,152 % 18,432 = 16,384,
/// so a packed page cannot tile the driver's 2 MiB physical chunk and the pool refuses it (paged_kv.cpp:134-140),
/// besides breaking the 16-byte `uint4` alignment the kernels load with.  A power-of-two split-plane stride keeps
/// `pages_per_chunk` a power of two, so the BasinKV host arena, `v2_stage_basin_layer_qsa` and `StateIOService`
/// need no change at all: they spill `comp_stride` bytes per page verbatim, whatever those bytes are.
enum class KvFormat : int { kInt8 = 0, kK8V4 = 1, kQ4 = 2 };

inline const char* kv_format_name(KvFormat f) {
    switch (f) {
        case KvFormat::kK8V4: return "k8v4";
        case KvFormat::kQ4: return "q4";
        default: return "int8";
    }
}

/// The KV-format term of the prefix-cache root seed (M14 Lane 2b).  A quantized page seals under its own domain, so a
/// `--park` directory or a `PrefixRadixIndex` root shared across postures can never let an INT8 checkpoint be adopted
/// for a nibble page (or the other way round).  `kInt8` answers 0, which is the "no term" value `slot_prefix_seed`
/// short-circuits on: the shipped Hash64PageKeys, every Gate 2 hash and every existing park cache are unchanged.
inline uint64_t kv_format_prefix_seed(KvFormat f) {
    switch (f) {
        case KvFormat::kK8V4: return 0x4d31345f4b385634ull;  // "M14_K8V4"
        case KvFormat::kQ4:   return 0x4d31345f4b345634ull;  // "M14_K4V4"
        default:              return 0ull;                   // kInt8: preserves shipped Hash64PageKeys
    }
}

/// The `--kv`-style name -> format, case-insensitive: `int8`, `k8v8`, `q8_0`, `q8` select the shipped posture;
/// `k8v4`, `hybrid` select the asymmetric one; `q4`, `q4_0`, `k4v4` select the symmetric one.  False (and an
/// untouched `out`) for any other name, so a caller keeps its own refusal message for an unknown option.
inline bool parse_kv_format(const std::string& name, KvFormat& out) {
    std::string s;
    s.reserve(name.size());
    for (char c : name) s.push_back(c >= 'A' && c <= 'Z' ? (char) (c + ('a' - 'A')) : c);
    if (s == "int8" || s == "k8v8" || s == "q8_0" || s == "q8") { out = KvFormat::kInt8; return true; }
    if (s == "k8v4" || s == "hybrid") { out = KvFormat::kK8V4; return true; }
    if (s == "q4" || s == "q4_0" || s == "k4v4") { out = KvFormat::kQ4; return true; }
    return false;
}

/// The four component strides one quantized page needs (M14).  With `kv_cells = n_head_kv * head_dim` and a page
/// of `P` tokens: `kInt8` carries P*kv_cells codes per side and P*(kv_cells/64)*2 scale bytes per side; `kK8V4`
/// keeps K as it is and halves the V codes (P*kv_cells/2) with a scale per 32 values (P*(kv_cells/32)*2); `kQ4`
/// halves both code planes and takes the per-32 scale on both.  Every stride is a power of two times a power of
/// two for the shipped shapes (kv_cells is a multiple of 64), which is what keeps the 2 MiB chunk exact.
struct KvPlaneLayout {
    int64_t k_codes = 0;
    int64_t v_codes = 0;
    int64_t k_scale = 0;
    int64_t v_scale = 0;
};

/// Fills `out` from the family's geometry and the requested format.  False with `err` when the format's quantizer
/// cannot address the row - the 4-bit postures need a 256-wide head (the instantiated kernel width, HD) and a
/// `kv_cells` the 64- and 32-value scale groups divide exactly.
inline bool kv_plane_layout(int64_t kv_cells, int64_t page_tokens, KvFormat fmt, KvPlaneLayout& out, std::string& err) {
    err.clear();   // a carvable page must not leave a previous refusal in `err`
    if (kv_cells <= 0 || page_tokens <= 0) {
        err = "KvPageSpec: kv_cells and page_tokens must both be positive";
        return false;
    }
    if (fmt == KvFormat::kInt8) {
        out.k_codes = page_tokens * kv_cells;
        out.v_codes = page_tokens * kv_cells;
        out.k_scale = page_tokens * (kv_cells / 64) * 2;
        out.v_scale = page_tokens * (kv_cells / 64) * 2;
        return true;
    }
    if (kv_cells % 64 != 0) {
        err = "KvPageSpec: the " + std::string(kv_format_name(fmt)) + " page needs kv_cells (n_head_kv * head_dim = " +
              std::to_string(kv_cells) + ") to be a whole multiple of 64";
        return false;
    }
    const int64_t q4_codes = page_tokens * (kv_cells / 2);      // two nibbles per byte
    const int64_t scale32 = page_tokens * (kv_cells / 32) * 2;  // one FP16 per 32 values
    if (fmt == KvFormat::kQ4) {
        out.k_codes = q4_codes;
        out.v_codes = q4_codes;
        out.k_scale = scale32;
        out.v_scale = scale32;
    } else {   // kK8V4: the K plane stays the shipped INT8 plane
        out.k_codes = page_tokens * kv_cells;
        out.v_codes = q4_codes;
        out.k_scale = page_tokens * (kv_cells / 64) * 2;
        out.v_scale = scale32;
    }
    return true;
}

/// The declarative KV page (§456).  Byte-for-byte the arithmetic of KvPageGeometry::for_model
/// (paged_kv.cpp:29-79) for a family that has an indexer; `has_indexer == false` drops the indexer term
/// (idx_key_bytes == 0), which the reference (qwen4exp-only) cannot express.
struct KvPageSpec {
    int64_t n_kv_layers = 0;      ///< the paged (full-attention) layers
    int64_t page_tokens = 0;
    int64_t native_granule = 0;   ///< the page must be a whole multiple of this (paged_kv.cpp:31-39)
    bool has_indexer = false;
    KvFormat kv_format = KvFormat::kInt8;   ///< M14 (§590): which code format the K and V planes hold
    int64_t kv_codes_bytes = 0;   ///< K and V codes, one page one layer          (paged_kv.cpp:44)
    int64_t kv_scale_bytes = 0;   ///< FP16 scales, one per 64 values             (paged_kv.cpp:45)
    int64_t idx_key_bytes = 0;    ///< co-paged pooled FP16 indexer rows          (paged_kv.cpp:47)
    int64_t page_bytes = 0;       ///< the three summed                           (paged_kv.cpp:48)
    // M14 (§590): the four component strides when they are NOT the symmetric INT8 pair.  A zero keeps the shipped
    // law (half the code total, half the scale total), so every spec built by a 3-arg kv_page_spec is unchanged.
    int64_t k_codes_bytes = 0;    ///< the K plane's codes, one page one layer
    int64_t v_codes_bytes = 0;    ///< the V plane's codes
    int64_t k_scale_bytes = 0;    ///< the K plane's FP16 scales
    int64_t v_scale_bytes = 0;    ///< the V plane's FP16 scales

    /// Bytes of KV+indexer one token costs across all paged layers (paged_kv.hpp:58).
    int64_t bytes_per_token_all_layers() const {
        return page_tokens > 0 ? n_kv_layers * page_bytes / page_tokens : 0;
    }

    /// The four component strides: an explicit plane size wins, otherwise the shipped symmetric INT8 split of the
    /// two totals, which is what every 3-arg `kv_page_spec` produces.
    int64_t eff_k_codes() const { return k_codes_bytes > 0 ? k_codes_bytes : kv_codes_bytes / 2; }
    int64_t eff_v_codes() const { return v_codes_bytes > 0 ? v_codes_bytes : kv_codes_bytes / 2; }
    int64_t eff_k_scale() const { return k_scale_bytes > 0 ? k_scale_bytes : kv_scale_bytes / 2; }
    int64_t eff_v_scale() const { return v_scale_bytes > 0 ? v_scale_bytes : kv_scale_bytes / 2; }

    /// The kernel stride law (paged_kv.cpp:57-77) as pure arithmetic against the 2 MiB chunk: the page fits one
    /// chunk, and every component stride (the four KV planes and the indexer rows) divides the chunk exactly, so
    /// a component arena carries no unaddressable slack.
    bool vmm_2mib_aligned() const {
        if (page_bytes <= 0 || page_bytes > kVmmChunkBytes) return false;
        // paged_kv.cpp:57-77 per-component strides, one entry per component of KvComp (paged_kv.hpp:39): the K
        // codes, the V codes, the K scales, the V scales and the pooled indexer rows.  A family WITHOUT an
        // indexer has no such component to address, so it is skipped here (the deviation is documented in
        // report-m10-scaffold.md section 2.5).
        const int64_t strides[5] = { eff_k_codes(), eff_v_codes(), eff_k_scale(), eff_v_scale(), idx_key_bytes };
        for (int c = 0; c < 5; ++c) {
            if (c == 4 && !has_indexer) continue;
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

    /// M14 (§590): the same page in a chosen code format.  NOT pure virtual: a family that has not opted in keeps
    /// answering the format-neutral request, and any other format is refused here rather than handed back as a
    /// page its kernels cannot read.  An adapter that supports the quantized postures overrides this and keeps
    /// its 3-arg body - and therefore its shipped numbers - untouched.
    virtual KvPageSpec kv_page_spec(const RuntimeGeometry& rg, int64_t page_tokens, KvFormat fmt, std::string& err) const {
        if (fmt == KvFormat::kInt8) return kv_page_spec(rg, page_tokens, err);
        err = "KvPageSpec: the " + std::string(name()) + " adapter has no " + kv_format_name(fmt) + " page format";
        return KvPageSpec{};
    }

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
