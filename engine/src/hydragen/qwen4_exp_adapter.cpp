// engine/src/hydragen/qwen4_exp_adapter.cpp - the Qwen4Exp adapter bodies (§364/§456 deliverable 2).
//
// The byte arithmetic below is the shipped pool arithmetic transcribed line-for-line from
// engine/src/hydragen/paged_kv.cpp (KvPageGeometry::for_model :29-79, StreamStateBytes::for_model :472-490),
// verified field-by-field in docs/reports/report-m10-scaffold.md section 2 BEFORE coding.  The [m10
// arch_adapter] unit and the zero-CUDA probe recompute the reference formulas from the same source and demand
// byte-for-byte equality on Qwen3.8-Flash-Next (48 layers = 36 GDN + 12 QSA).
//
// Zero-tax law: this TU is host-only data arithmetic.  It is linked into hydragen_v2_core and exercised by the
// registry + tests; the shipped serve path does not call it in this scaffold stage.
#include "hydragen/qwen4_exp_adapter.hpp"

#include "hydragen/qwen35_moe_adapter.hpp"  // for the registry definitions below (see arch_adapter.hpp note)

namespace hydragen {

bool Qwen4ExpAdapter::arch_matches(const std::string& arch) {
    return arch == "qwen4exp" || arch == "qwen4" || arch == "qwen4moe" ||
           arch == "qwen3_8_flash_next" || arch == "qwen4_moe";
}

bool Qwen4ExpAdapter::derive_geometry(const strata::core::ModelGeometry& g, RuntimeGeometry& out,
                                      std::string& err) const {
    err.clear();
    // The family's structural invariants (the shape every published qwen4exp file matches, geometry.hpp:24-60):
    // a 3:1-style GDN/QSA interleave, a co-paged sparse indexer, and gated hyper-connections with the PLE window.
    if (g.qsa_interval < 2) {
        err = "qwen4exp: full_attention_interval = " + std::to_string(g.qsa_interval) +
              ", the family interleaves GDN and QSA layers (interval >= 2)";
        return false;
    }
    if (g.n_layers <= 0 || g.n_layers % g.qsa_interval != 0) {
        err = "qwen4exp: block_count = " + std::to_string(g.n_layers) + " is not a whole multiple of "
              "full_attention_interval = " + std::to_string(g.qsa_interval);
        return false;
    }
    if (!g.has_indexer()) {
        err = "qwen4exp: attention.indexer.head_count = " + std::to_string(g.idx_q_heads) +
              ", QSA layers co-page the pooled indexer";
        return false;
    }
    if (!g.has_hyper_connections()) {
        err = "qwen4exp: hyper_connection.count = " + std::to_string(g.hc) +
              ", the family runs the gated (hyper-connection) residual";
        return false;
    }
    out = RuntimeGeometry::from_model_geometry(g);
    out.gdn_silu_gate = false;
    // from_model_geometry labels full-attention layers kQsa; for this family that is exactly right (the
    // indexer is validated above).  layer_attn is the authoritative per-layer record the M12 schedule and the
    // window setup read; the interval stays a fidelity field for the ModelGeometry round-trip.
    return true;
}

bool Qwen4ExpAdapter::validate_kernel_support(const RuntimeGeometry& rg, std::string& err) const {
    err.clear();
    if (rg.n_layers <= 0) { err = "qwen4exp: n_layers must be positive"; return false; }
    const bool gr_ok = (rg.n_embd == 2560 && rg.hc == 4 && rg.hc_lr == 320) ||
                       (rg.n_embd == 2048 && rg.hc == 4 && rg.hc_lr == 256);
    if (!gr_ok) {
        err = "qwen4exp: unsupported (n_embd=" + std::to_string(rg.n_embd) + ", hc=" + std::to_string(rg.hc) +
              ", hc_lr=" + std::to_string(rg.hc_lr) + "); compiled fused_gr supports (2560,4,320) and (2048,4,256)";
        return false;
    }
    if (rg.n_head <= 0 || rg.n_head_kv <= 0 || rg.n_head % rg.n_head_kv != 0) {
        err = "qwen4exp: invalid head_count/head_count_kv";
        return false;
    }
    const int64_t g_ratio = rg.n_head / rg.n_head_kv;
    if (g_ratio != 12 && g_ratio != 8) {
        err = "qwen4exp: unsupported GQA ratio G=" + std::to_string(g_ratio) + " (compiled kernels support G=12 and G=8)";
        return false;
    }
    if (rg.head_dim != 256 || rg.n_rot != 64) {
        err = "qwen4exp: unsupported head_dim/n_rot (" + std::to_string(rg.head_dim) + "/" +
              std::to_string(rg.n_rot) + "); compiled kernels require 256/64";
        return false;
    }
    if (rg.idx_q_heads != 4 || rg.idx_dim != 128 || rg.idx_block != 4) {
        err = "qwen4exp: unsupported indexer geometry (q_heads=" + std::to_string(rg.idx_q_heads) +
              ", dim=" + std::to_string(rg.idx_dim) + ", block=" + std::to_string(rg.idx_block) +
              "); compiled kernels require (4,128,4)";
        return false;
    }
    if (rg.n_gdn_layers > 0 && (rg.ssm_state_size != 128 || rg.ssm_d_conv != 4 || rg.ssm_conv_channels % 128 != 0)) {
        err = "qwen4exp: unsupported GDN geometry (state_size=" + std::to_string(rg.ssm_state_size) +
              ", d_conv=" + std::to_string(rg.ssm_d_conv) + ", conv_channels=" +
              std::to_string(rg.ssm_conv_channels) + ")";
        return false;
    }
    if (rg.n_ff <= 0 || rg.n_ff % 64 != 0 || rg.n_ff_shared <= 0 || rg.n_ff_shared % 64 != 0) {
        err = "qwen4exp: unsupported FFN width (n_ff=" + std::to_string(rg.n_ff) +
              ", n_ff_shared=" + std::to_string(rg.n_ff_shared) + ")";
        return false;
    }
    if (rg.n_expert <= 0 || rg.n_expert > 512 || rg.n_expert_used < 1 || rg.n_expert_used > 15 ||
        rg.n_expert_used > rg.n_expert) {
        err = "qwen4exp: unsupported MoE counts (n_expert=" + std::to_string(rg.n_expert) +
              ", n_expert_used=" + std::to_string(rg.n_expert_used) + ")";
        return false;
    }
    return true;
}

KvPageSpec Qwen4ExpAdapter::kv_page_spec(const RuntimeGeometry& rg, int64_t page_tokens, std::string& err) const {
    err.clear();
    KvPageSpec s;
    // paged_kv.cpp:31 - the QSA native granule IS one indexer block.
    s.native_granule = rg.idx_block > 0 ? rg.idx_block : 4;
    if (page_tokens <= 0) page_tokens = 64;                       // paged_kv.cpp:32
    if (page_tokens % s.native_granule != 0) {                    // paged_kv.cpp:33-39
        err = "KvPageSpec: the page (" + std::to_string(page_tokens) + " tokens) must be a whole multiple of the "
              "QSA native granule (" + std::to_string(s.native_granule) + " cells)";
        return s;
    }
    s.page_tokens = page_tokens;
    if (rg.qsa_interval <= 0) {                                   // paged_kv.cpp:41
        err = "KvPageSpec: the model has no QSA layers";
        return s;
    }
    s.n_kv_layers = rg.n_layers / rg.qsa_interval;                // paged_kv.cpp:42 (= rg.n_kv_layers for a
    if (s.n_kv_layers != rg.n_kv_layers) {                        // derived geometry; refuse a contradictory one)
        err = "KvPageSpec: n_kv_layers = " + std::to_string(rg.n_kv_layers) + " contradicts n_layers " +
              std::to_string(rg.n_layers) + " / interval " + std::to_string(rg.qsa_interval);
        return s;
    }
    s.has_indexer = rg.has_indexer;
    const int64_t kv_cells = rg.n_head_kv * rg.head_dim;          // paged_kv.cpp:43
    s.kv_codes_bytes = page_tokens * kv_cells * 2;                // paged_kv.cpp:44 (INT8 K and V)
    s.kv_scale_bytes = page_tokens * (kv_cells * 2 / 64) * 2;     // paged_kv.cpp:45 (FP16 per 64 values)
    const int64_t idx_cells = rg.idx_dim;                         // paged_kv.cpp:46 (one pooled row per block)
    s.idx_key_bytes = s.has_indexer ? (page_tokens / s.native_granule) * idx_cells * 2 : 0;   // paged_kv.cpp:47
    s.page_bytes = s.kv_codes_bytes + s.kv_scale_bytes + s.idx_key_bytes;                     // paged_kv.cpp:48
    // paged_kv.cpp:49-56: the page must fit one physical chunk.  The reference asks the driver
    // (VramPool::granularity, vram_pool.cpp:12); the spec checks the same 2 MiB law as pure arithmetic.
    if (s.page_bytes > kVmmChunkBytes) {
        err = "KvPageSpec: a page (" + std::to_string(s.page_bytes) + " B) exceeds the 2 MiB physical chunk";
        return s;
    }
    // paged_kv.cpp:57-77: every component stride must divide the chunk exactly, or the arena carries slack
    // the kernels cannot address.  Graded on the built spec so the caller can act on vmm_2mib_aligned().
    if (!s.vmm_2mib_aligned()) err = "KvPageSpec: a component stride does not divide the 2 MiB chunk";
    return s;
}

// M14 (§590): the same page carrying the K8V4 / Q4_0 SPLIT PLANES.  The shipped 3-arg body above is untouched:
// this arm calls it, keeps every answer it gave for the INT8 posture (page_tokens, native_granule, n_kv_layers,
// idx_key_bytes - the co-paged pooled FP16 QSA indexer rows are quantized by nobody, §456) and re-cuts only the
// four KV planes.  A failure returns an EMPTY spec with `err` set, so a caller that ignored the error cannot
// mistake a half-cut quantized page for a carvable one.
KvPageSpec Qwen4ExpAdapter::kv_page_spec(const RuntimeGeometry& rg, int64_t page_tokens, KvFormat fmt,
                                         std::string& err) const {
    KvPageSpec s = kv_page_spec(rg, page_tokens, err);              // the shipped validation, and the INT8 page
    if (!err.empty() || fmt == KvFormat::kInt8) return s;           // the INT8 request IS the shipped page
    const int64_t kv_cells = rg.n_head_kv * rg.head_dim;            // paged_kv.cpp:43
    if (rg.head_dim != 256) {   // the quantized attention kernels are HD = 256 instantiations (qsa_decode_attn.cu:23)
        err = "KvPageSpec: the " + std::string(kv_format_name(fmt)) + " page needs head_dim 256, this model has " +
              std::to_string(rg.head_dim);
        return KvPageSpec{};
    }
    KvPlaneLayout pl;
    if (!kv_plane_layout(kv_cells, s.page_tokens, fmt, pl, err)) return KvPageSpec{};
    s.kv_format = fmt;
    s.k_codes_bytes = pl.k_codes;                                   // the K plane's codes, one page one layer
    s.v_codes_bytes = pl.v_codes;
    s.k_scale_bytes = pl.k_scale;                                   // the K plane's FP16 scales
    s.v_scale_bytes = pl.v_scale;
    s.kv_codes_bytes = pl.k_codes + pl.v_codes;                     // the two totals, for the accounting line
    s.kv_scale_bytes = pl.k_scale + pl.v_scale;
    s.page_bytes = s.kv_codes_bytes + s.kv_scale_bytes + s.idx_key_bytes;
    if (s.page_bytes > kVmmChunkBytes) {                            // the same 2 MiB law, on the quantized total
        err = "KvPageSpec: a " + std::string(kv_format_name(fmt)) + " page (" + std::to_string(s.page_bytes) +
              " B) exceeds the 2 MiB physical chunk";
        return KvPageSpec{};
    }
    if (!s.vmm_2mib_aligned()) {
        err = "KvPageSpec: a " + std::string(kv_format_name(fmt)) + " component stride does not divide the 2 MiB chunk";
        return KvPageSpec{};
    }
    return s;
}

StreamStateSpec Qwen4ExpAdapter::stream_state_spec(const RuntimeGeometry& rg, bool gdn_bf16) const {
    StreamStateSpec b;
    b.n_gdn_layers = rg.n_gdn_layers;                             // paged_kv.cpp:474
    const int64_t state_floats = rg.gdn_state_floats_per_layer;   // paged_kv.cpp:475
    const int64_t conv_floats = rg.gdn_conv_floats_per_layer;     // paged_kv.cpp:476
    const int64_t esz = gdn_bf16 ? 2 : 4;                         // paged_kv.cpp:480 (§308: BF16 default)
    b.gdn_bf16 = gdn_bf16;
    b.state_bytes = b.n_gdn_layers * state_floats * esz;          // paged_kv.cpp:482
    b.conv_bytes = b.n_gdn_layers * conv_floats * 4;              // paged_kv.cpp:483 (conv stays FP32)
    b.gdn_bytes = b.state_bytes + b.conv_bytes;                   // paged_kv.cpp:484
    // paged_kv.cpp:485-487: the PLE window, 128 rows of hc_dim-wide FP32 embeddings.  Gated on has_ple
    // (report section 2.3): on this family has_ple == (hc > 0), so the reference's `hc > 0 ? hc : 4`
    // fallback is unreachable and the two formulas agree byte-for-byte.
    b.ple_bytes = rg.has_ple ? 128 * rg.hc * rg.n_embd * 4 : 0;
    b.total_bytes = b.gdn_bytes + b.ple_bytes;                    // paged_kv.cpp:488
    return b;
}

std::vector<std::string> Qwen4ExpAdapter::required_dense_tensors(const RuntimeGeometry& rg, int layer) const {
    std::vector<std::string> t;
    if (layer < 0 || layer >= (int) rg.layer_attn.size()) return t;
    const std::string bp = "blk." + std::to_string(layer) + ".";
    auto add = [&](const char* n) { t.push_back(bp + n); };
    // MoE dense rows, every layer (bulk_prefill.cpp:2677, 2696-2699).  The routed ffn_{gate,up,down}_exps
    // blobs are ExpertSource storage, not dense-table entries, and are deliberately not listed.
    add("ffn_gate_inp.weight");
    add("ffn_gate_inp_shexp.weight");
    add("ffn_gate_shexp.weight");
    add("ffn_up_shexp.weight");
    add("ffn_down_shexp.weight");
    // The gated residual, every layer (bulk_prefill.cpp:1854-1858).
    if (rg.has_hc) {
        add("hc_attn_norm.weight");
        add("hc_attn_down.weight");
        add("hc_attn_up.weight");
        add("hc_attn_inject.weight");
        add("hc_ffn_norm.weight");
        add("hc_ffn_down.weight");
        add("hc_ffn_up.weight");
        add("hc_ffn_inject.weight");
    }
    switch (rg.layer_attn_kind(layer)) {
    case LayerAttnKind::kGdn:      // bulk_prefill.cpp:2353-2361
        add("attn_qkv.weight");
        add("attn_gate.weight");
        add("ssm_out.weight");
        add("ssm_alpha.weight");
        add("ssm_beta.weight");
        add("ssm_conv1d.weight");
        add("ssm_norm.weight");
        add("ssm_dt.bias");
        add("ssm_a");
        break;
    case LayerAttnKind::kQsa:      // bulk_prefill.cpp:2509-2518
        add("attn_q.weight");
        add("attn_k.weight");
        add("attn_v.weight");
        add("attn_output.weight");
        add("indexer.k_proj.weight");
        add("indexer.q_proj.weight");
        add("attn_q_norm.weight");
        add("attn_k_norm.weight");
        add("indexer.q_norm.weight");
        add("indexer.k_norm.weight");
        break;
    case LayerAttnKind::kGqa:      // not a qwen4exp layer kind; empty attention block, MoE rows stand
        break;
    }
    return t;
}

// ---------------------------------------------------------------- the registry (declared in arch_adapter.hpp)
//
// Defined here because this TU includes both adapter headers, so the concrete classes are complete without
// any include-order assumption.  hydragen_v2.cmake always links both adapter TUs into the same target, so
// every consumer of ArchAdapterRegistry gets these symbols.

std::unique_ptr<IModelArchAdapter> ArchAdapterRegistry::create_for_arch(const std::string& general_arch) {
    if (Qwen4ExpAdapter::arch_matches(general_arch)) return std::make_unique<Qwen4ExpAdapter>();
    if (Qwen35MoeAdapter::arch_matches(general_arch)) return std::make_unique<Qwen35MoeAdapter>();
    return nullptr;
}

std::unique_ptr<IModelArchAdapter> ArchAdapterRegistry::create(ArchFamily f) {
    switch (f) {
    case ArchFamily::kQwen4Exp:  return std::make_unique<Qwen4ExpAdapter>();
    case ArchFamily::kQwen35Moe: return std::make_unique<Qwen35MoeAdapter>();
    default:                     return nullptr;
    }
}

}  // namespace hydragen
