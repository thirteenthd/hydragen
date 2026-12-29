// engine/include/hydragen/qwen35_moe_adapter.hpp - the M10 cross-family adapter: Qwen3.5/3.6 MoE class
// (§364/§456 deliverable 3).  Plain pre-norm residual (has_hc = false, has_ple = false), dense GQA attention
// (has_indexer = false, idx_key_bytes == 0), GDN recurrent layers where the model has them - and a
// pure-attention MoE (qsa_interval == 1 -> n_gdn_layers == 0) yields StreamStateSpec::total_bytes == 0.
//
// The family's shape rules come from the shipped reader: family_layout.hpp:63-66 forces hc = hc_lr = 0 and
// idx_q_heads = idx_key_dim = 0 for qwen35moe; the q36 loader (q36_engine.cu:1044-1068) names the per-layer
// tensors this adapter's required_dense_tensors returns.
#pragma once

#include "hydragen/arch_adapter.hpp"

#include <string>
#include <vector>

namespace hydragen {

class Qwen35MoeAdapter final : public IModelArchAdapter {
public:
    /// The GGUF arch strings this family answers to (§456): the shipped key plus the aliases.
    static bool arch_matches(const std::string& arch);

    ArchFamily family() const override { return ArchFamily::kQwen35Moe; }
    const char* name() const override { return "qwen35moe"; }
    bool matches_gguf_arch(const std::string& arch) const override { return arch_matches(arch); }

    bool derive_geometry(const strata::core::ModelGeometry& g, RuntimeGeometry& out, std::string& err) const override;

    bool validate_kernel_support(const RuntimeGeometry& rg, std::string& err) const override;

    KvPageSpec kv_page_spec(const RuntimeGeometry& rg, int64_t page_tokens, std::string& err) const override;
    /// M14 (§590): the same page with the K8V4 / Q4_0 split planes; the INT8 posture answers the 3-arg body above.
    KvPageSpec kv_page_spec(const RuntimeGeometry& rg, int64_t page_tokens, KvFormat fmt, std::string& err) const override;

    StreamStateSpec stream_state_spec(const RuntimeGeometry& rg, bool gdn_bf16) const override;

    std::vector<std::string> required_dense_tensors(const RuntimeGeometry& rg, int layer) const override;

    bool supports_direct_gguf() const override { return true; }   // the q36 path already loads GGUF directly
};

}  // namespace hydragen
