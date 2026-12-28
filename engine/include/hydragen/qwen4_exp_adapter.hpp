// engine/include/hydragen/qwen4_exp_adapter.hpp - the M10 reference adapter: Qwen3.8-Flash-Next and its
// same-family sizes (§364/§456 deliverable 2).  The reference implementation of IModelArchAdapter: its
// KvPageSpec / StreamStateSpec arithmetic is the shipped pool arithmetic (paged_kv.cpp:29-79, 472-490)
// transcribed line-for-line, so the M10-B bit-exact gates compare a spec that is already byte-identical.
//
// Same-family multi-size (M10-B proof target): Qwen4-35B-A3B (40 layers = 30 GDN + 10 QSA, smaller
// n_embd/n_ff/n_expert) runs through this same compiled adapter via RuntimeGeometry - no recompile, no
// second class.  The adapter reads every dimension from the geometry, never from kCompiledGeometry.
#pragma once

#include "hydragen/arch_adapter.hpp"

#include <string>
#include <vector>

namespace hydragen {

class Qwen4ExpAdapter final : public IModelArchAdapter {
public:
    /// The GGUF arch strings this family answers to (§456): the shipped key plus the two aliases the
    /// registry may meet from converters / future packs.
    static bool arch_matches(const std::string& arch);

    ArchFamily family() const override { return ArchFamily::kQwen4Exp; }
    const char* name() const override { return "qwen4exp"; }
    bool matches_gguf_arch(const std::string& arch) const override { return arch_matches(arch); }

    bool derive_geometry(const strata::core::ModelGeometry& g, RuntimeGeometry& out, std::string& err) const override;

    bool validate_kernel_support(const RuntimeGeometry& rg, std::string& err) const override;

    KvPageSpec kv_page_spec(const RuntimeGeometry& rg, int64_t page_tokens, std::string& err) const override;
    /// M14 (§590): the same page with the K8V4 / Q4_0 split planes; the INT8 posture answers the 3-arg body above.
    KvPageSpec kv_page_spec(const RuntimeGeometry& rg, int64_t page_tokens, KvFormat fmt, std::string& err) const override;

    StreamStateSpec stream_state_spec(const RuntimeGeometry& rg, bool gdn_bf16) const override;

    std::vector<std::string> required_dense_tensors(const RuntimeGeometry& rg, int layer) const override;

    bool supports_direct_gguf() const override { return true; }   // the M10-A direct GGUF loader target
};

}  // namespace hydragen
