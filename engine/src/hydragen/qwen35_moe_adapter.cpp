// engine/src/hydragen/qwen35_moe_adapter.cpp - the Qwen3.5/3.6 MoE adapter bodies (§364/§456 deliverable 3).
//
// The family's shape rules are the shipped reader's: family_layout.hpp:63-66 forces hc = hc_lr = 0 (plain
// pre-norm residual) and idx_q_heads = idx_key_dim = 0 (dense attention, no sparse indexer) for qwen35moe.
// A pure-attention MoE is expressed as qsa_interval == 1 (every layer full attention -> n_gdn_layers == 0),
// which makes StreamStateSpec::total_bytes == 0 - the §456 requirement the qwen4exp-only reference formula
// cannot express (report section 2.3).
//
// The KV page arithmetic is the same paged_kv.cpp:29-48 transcription as the Qwen4Exp adapter, with the
// indexer term gated off (idx_key_bytes == 0).  Each adapter keeps its own copy: zero coupling between
// families, per the design doc.
#include "hydragen/qwen35_moe_adapter.hpp"

namespace hydragen {

bool Qwen35MoeAdapter::arch_matches(const std::string& arch) {
    return arch == "qwen35moe" || arch == "qwen3_6_moe" || arch == "qwen3moe";
}

bool Qwen35MoeAdapter::derive_geometry(const strata::core::ModelGeometry& g, RuntimeGeometry& out,
                                       std::string& err) const {
    err.clear();
    if (g.qsa_interval < 1) {
        err = "qwen35moe: full_attention_interval = " + std::to_string(g.qsa_interval) +
              ", this family allows 1 (pure attention) or a GDN/QSA interleave (>= 2)";
        return false;
    }
    if (g.n_layers <= 0 || g.n_layers % g.qsa_interval != 0) {
        err = "qwen35moe: block_count = " + std::to_string(g.n_layers) + " is not a whole multiple of "
              "full_attention_interval = " + std::to_string(g.qsa_interval);
        return false;
    }
    // The reader's forced family rules (family_layout.hpp:65-66): a file that contradicts them is refused here
    // exactly as the q36 path refuses it at load.
    if (g.has_hyper_connections()) {
        err = "qwen35moe: hyper_connection.count = " + std::to_string(g.hc) +
              ", this family runs the plain pre-norm residual (hc = 0)";
        return false;
    }
    if (g.has_indexer()) {
        err = "qwen35moe: attention.indexer.head_count = " + std::to_string(g.idx_q_heads) +
              ", this family's attention is dense GQA (no sparse indexer)";
        return false;
    }
    // GDN layers need the recurrent widths; a pure-attention model (interval 1) may carry none.
    if (g.n_layers / g.qsa_interval < g.n_layers &&
        (g.ssm_state_size <= 0 || g.ssm_v_heads <= 0 || g.ssm_k_heads <= 0 || g.ssm_d_conv <= 0)) {
        err = "qwen35moe: the model interleaves GDN layers but carries no ssm.* widths";
        return false;
    }
    out = RuntimeGeometry::from_model_geometry(g);
    out.gdn_silu_gate = true;
    // This family's full-attention layers are dense GQA, not QSA: relabel the generic kQsa.
    for (LayerAttnKind& k : out.layer_attn)
        if (k == LayerAttnKind::kQsa) k = LayerAttnKind::kGqa;
    return true;
}

bool Qwen35MoeAdapter::validate_kernel_support(const RuntimeGeometry& rg, std::string& err) const {
    err.clear();
    if (rg.n_layers <= 0) { err = "qwen35moe: n_layers must be positive"; return false; }
    if (rg.has_hc || rg.has_ple || rg.has_indexer) {
        err = "qwen35moe: expected plain pre-norm dense GQA (hc=0, ple=0, indexer=0)";
        return false;
    }
    if (rg.n_embd <= 0 || rg.n_embd % 256 != 0) {
        err = "qwen35moe: n_embd=" + std::to_string(rg.n_embd) + " must be a positive multiple of 256";
        return false;
    }
    if (rg.n_head <= 0 || rg.n_head_kv <= 0 || rg.n_head % rg.n_head_kv != 0) {
        err = "qwen35moe: invalid head_count/head_count_kv";
        return false;
    }
    const int64_t g_ratio = rg.n_head / rg.n_head_kv;
    if (g_ratio != 8 && g_ratio != 12) {
        err = "qwen35moe: unsupported GQA ratio G=" + std::to_string(g_ratio) +
              " (compiled attention kernels support G=8 and G=12)";
        return false;
    }
    if (rg.head_dim != 256 || rg.n_rot != 64) {
        err = "qwen35moe: unsupported head_dim/n_rot (" + std::to_string(rg.head_dim) + "/" +
              std::to_string(rg.n_rot) + "); compiled kernels require 256/64";
        return false;
    }
    if (rg.n_gdn_layers > 0 && (rg.ssm_state_size != 128 || rg.ssm_d_conv != 4 || rg.ssm_conv_channels % 128 != 0)) {
        err = "qwen35moe: unsupported GDN geometry (state_size=" + std::to_string(rg.ssm_state_size) +
              ", d_conv=" + std::to_string(rg.ssm_d_conv) + ", conv_channels=" +
              std::to_string(rg.ssm_conv_channels) + ")";
        return false;
    }
    if (rg.n_ff <= 0 || rg.n_ff % 64 != 0 || rg.n_ff_shared <= 0 || rg.n_ff_shared % 64 != 0) {
        err = "qwen35moe: unsupported FFN width (n_ff=" + std::to_string(rg.n_ff) +
              ", n_ff_shared=" + std::to_string(rg.n_ff_shared) + ")";
        return false;
    }
    if (rg.n_expert <= 0 || rg.n_expert > 512 || rg.n_expert_used < 1 || rg.n_expert_used > 15 ||
        rg.n_expert_used > rg.n_expert) {
        err = "qwen35moe: unsupported MoE counts (n_expert=" + std::to_string(rg.n_expert) +
              ", n_expert_used=" + std::to_string(rg.n_expert_used) + ")";
        return false;
    }
    return true;
}

KvPageSpec Qwen35MoeAdapter::kv_page_spec(const RuntimeGeometry& rg, int64_t page_tokens, std::string& err) const {
    err.clear();
    KvPageSpec s;
    // paged_kv.cpp:31 - the page granule; with no indexer the block term is the default 4 cells.
    s.native_granule = rg.idx_block > 0 ? rg.idx_block : 4;
    if (page_tokens <= 0) page_tokens = 64;                       // paged_kv.cpp:32
    if (page_tokens % s.native_granule != 0) {                    // paged_kv.cpp:33-39
        err = "KvPageSpec: the page (" + std::to_string(page_tokens) + " tokens) must be a whole multiple of the "
              "page granule (" + std::to_string(s.native_granule) + " cells)";
        return s;
    }
    s.page_tokens = page_tokens;
    if (rg.qsa_interval <= 0) {                                   // paged_kv.cpp:41
        err = "KvPageSpec: the model has no full-attention layers";
        return s;
    }
    s.n_kv_layers = rg.n_layers / rg.qsa_interval;                // paged_kv.cpp:42
    if (s.n_kv_layers != rg.n_kv_layers) {
        err = "KvPageSpec: n_kv_layers = " + std::to_string(rg.n_kv_layers) + " contradicts n_layers " +
              std::to_string(rg.n_layers) + " / interval " + std::to_string(rg.qsa_interval);
        return s;
    }
    s.has_indexer = rg.has_indexer;                               // false for this family (derive_geometry)
    const int64_t kv_cells = rg.n_head_kv * rg.head_dim;          // paged_kv.cpp:43
    s.kv_codes_bytes = page_tokens * kv_cells * 2;                // paged_kv.cpp:44 (INT8 K and V)
    s.kv_scale_bytes = page_tokens * (kv_cells * 2 / 64) * 2;     // paged_kv.cpp:45 (FP16 per 64 values)
    const int64_t idx_cells = rg.idx_dim;                         // paged_kv.cpp:46
    s.idx_key_bytes = s.has_indexer ? (page_tokens / s.native_granule) * idx_cells * 2 : 0;   // §456: == 0
    s.page_bytes = s.kv_codes_bytes + s.kv_scale_bytes + s.idx_key_bytes;                     // paged_kv.cpp:48
    if (s.page_bytes > kVmmChunkBytes) {                          // paged_kv.cpp:51-56 (2 MiB law, pure math)
        err = "KvPageSpec: a page (" + std::to_string(s.page_bytes) + " B) exceeds the 2 MiB physical chunk";
        return s;
    }
    if (!s.vmm_2mib_aligned()) err = "KvPageSpec: a component stride does not divide the 2 MiB chunk";
    return s;
}

// M14 (§590): the same page carrying the K8V4 / Q4_0 SPLIT PLANES, built the same way the qwen4exp arm does it -
// call the shipped 3-arg body, keep its answers (a family with no indexer keeps idx_key_bytes 0 and no kCompIdx
// component), re-cut the four KV planes.  A failure returns an EMPTY spec with `err` set.
KvPageSpec Qwen35MoeAdapter::kv_page_spec(const RuntimeGeometry& rg, int64_t page_tokens, KvFormat fmt,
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

StreamStateSpec Qwen35MoeAdapter::stream_state_spec(const RuntimeGeometry& rg, bool gdn_bf16) const {
    StreamStateSpec b;
    b.n_gdn_layers = rg.n_gdn_layers;                             // 0 for a pure-attention MoE
    const int64_t state_floats = rg.gdn_state_floats_per_layer;   // paged_kv.cpp:475
    const int64_t conv_floats = rg.gdn_conv_floats_per_layer;     // paged_kv.cpp:476
    const int64_t esz = gdn_bf16 ? 2 : 4;                         // paged_kv.cpp:480 (§308: BF16 default)
    b.gdn_bf16 = gdn_bf16;
    b.state_bytes = b.n_gdn_layers * state_floats * esz;          // paged_kv.cpp:482
    b.conv_bytes = b.n_gdn_layers * conv_floats * 4;              // paged_kv.cpp:483 (conv stays FP32)
    b.gdn_bytes = b.state_bytes + b.conv_bytes;                   // paged_kv.cpp:484
    b.ple_bytes = rg.has_ple ? 128 * rg.hc * rg.n_embd * 4 : 0;   // has_ple == false here (pre-norm family)
    b.total_bytes = b.gdn_bytes + b.ple_bytes;                    // paged_kv.cpp:488; 0 for pure attention
    return b;
}

std::vector<std::string> Qwen35MoeAdapter::required_dense_tensors(const RuntimeGeometry& rg, int layer) const {
    std::vector<std::string> t;
    if (layer < 0 || layer >= (int) rg.layer_attn.size()) return t;
    const std::string bp = "blk." + std::to_string(layer) + ".";
    auto add = [&](const char* n) { t.push_back(bp + n); };
    // MoE dense rows, every layer (q36_engine.cu:1064-1068; the routed ffn_{gate,up,down}_exps blobs are
    // ExpertSource storage and are deliberately not listed).
    add("ffn_gate_inp.weight");
    add("ffn_gate_shexp.weight");
    add("ffn_up_shexp.weight");
    add("ffn_down_shexp.weight");
    add("ffn_gate_inp_shexp.weight");
    // The plain pre-norm residual (q36_engine.cu:1044-1045; family_layout.hpp:179-183) - no hc_* tensors.
    add("attn_norm.weight");
    add("post_attention_norm.weight");
    switch (rg.layer_attn_kind(layer)) {
    case LayerAttnKind::kGdn:      // q36_engine.cu:1047-1055
        add("attn_qkv.weight");
        add("attn_gate.weight");
        add("ssm_out.weight");
        add("ssm_alpha.weight");
        add("ssm_beta.weight");
        add("ssm_dt.bias");
        add("ssm_a");
        add("ssm_conv1d.weight");
        add("ssm_norm.weight");
        break;
    case LayerAttnKind::kGqa:      // q36_engine.cu:1057-1062 - dense GQA, NO indexer.* tensors
        add("attn_q.weight");
        add("attn_k.weight");
        add("attn_v.weight");
        add("attn_output.weight");
        add("attn_q_norm.weight");
        add("attn_k_norm.weight");
        break;
    case LayerAttnKind::kQsa:      // not a qwen35moe layer kind (derive_geometry relabels it)
        break;
    }
    return t;
}

}  // namespace hydragen
