// engine/src/hydragen/lora_adapter.cpp - v0.3.0 M12-B GpuLoraAdapter implementation (programmatic + GGUF
// loader, device descriptor upload, per-visit overrides, and deterministic prefix-cache seeding).
#include "hydragen/lora_adapter.hpp"

#include "strata/artifact/gguf_reader.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace hydragen {
namespace {

uint64_t fnv64_mix(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ull;
    return h;
}

uint64_t fnv64_bytes(uint64_t h, const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    // Round-to-nearest-even to BF16
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding = 0x7fffu + lsb;
    u += rounding;
    return (uint16_t) (u >> 16);
}

uint16_t f32_to_f16_bits(float v) {
    const __half h = __float2half_rn(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16_bits_to_f32(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

float bf16_bits_to_f32(uint16_t bits) {
    const uint32_t u = ((uint32_t) bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool decode_gguf_tensor_f32(const strata::GgufFile& gf, const strata::TensorInfo& ti,
                            std::vector<float>& out, std::string& err) {
    const int64_t ne = (int64_t) ti.elements();
    if (ne <= 0) {
        err = "LoRA GGUF tensor '" + ti.name + "' is empty";
        return false;
    }
    const uint8_t* raw = gf.tensor_data(ti);
    if (!raw) {
        err = "LoRA GGUF tensor '" + ti.name + "' has null data";
        return false;
    }
    out.resize((size_t) ne);
    if (ti.type == 0u) {  // GGML_TYPE_F32
        std::memcpy(out.data(), raw, (size_t) ne * sizeof(float));
        return true;
    }
    if (ti.type == 1u) {  // GGML_TYPE_F16
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw);
        for (int64_t i = 0; i < ne; ++i) out[(size_t) i] = f16_bits_to_f32(src[i]);
        return true;
    }
    if (ti.type == 30u) {  // GGML_TYPE_BF16
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw);
        for (int64_t i = 0; i < ne; ++i) out[(size_t) i] = bf16_bits_to_f32(src[i]);
        return true;
    }
    err = "LoRA GGUF tensor '" + ti.name + "' has unsupported GGML type " +
          std::to_string(ti.type) + " (expected F32/F16/BF16)";
    return false;
}

}  // namespace

GpuLoraAdapter::~GpuLoraAdapter() { close(); }

bool GpuLoraAdapter::open(int64_t n_phys_layers, int64_t n_visits, std::string& err) {
    if (open_) { err = "GpuLoraAdapter::open: already open"; return false; }
    if (n_phys_layers <= 0 || n_visits <= 0) {
        err = "GpuLoraAdapter::open: n_phys_layers and n_visits must be positive";
        return false;
    }
    n_phys_ = n_phys_layers;
    n_visits_ = n_visits;
    max_rank_ = 0;
    names_.assign(1, "base");
    adapter_seeds_.assign(1, 0ull);
    visit_lora_.assign((size_t) n_visits_, -1);
    has_visit_overrides_ = false;
    visit_override_seed_ = 0ull;
    const size_t dstride = (size_t) dense_adapter_stride();
    const size_t mstride = (size_t) moe_adapter_stride();
    dense_descs_.assign(dstride, LoraMatrixDesc{});
    moe_descs_.assign(mstride, LoraMoeDesc{});
    has_dense_mask_.assign(dstride, 0u);
    has_moe_mask_.assign(mstride, 0u);
    census_ = LoraCensus{};
    weight_vram_bytes_ = 0;
    finalized_ = false;
    active_ = false;
    open_ = true;
    return true;
}

void GpuLoraAdapter::close() {
    for (void* p : device_allocs_) {
        if (p) cudaFree(p);
    }
    device_allocs_.clear();
    if (dense_descs_dev_) { cudaFree(dense_descs_dev_); dense_descs_dev_ = nullptr; }
    if (moe_descs_dev_) { cudaFree(moe_descs_dev_); moe_descs_dev_ = nullptr; }
    names_.clear();
    adapter_seeds_.clear();
    visit_lora_.clear();
    dense_descs_.clear();
    moe_descs_.clear();
    has_dense_mask_.clear();
    has_moe_mask_.clear();
    has_visit_overrides_ = false;
    visit_override_seed_ = 0ull;
    n_phys_ = 0;
    n_visits_ = 0;
    max_rank_ = 0;
    weight_vram_bytes_ = 0;
    census_ = LoraCensus{};
    finalized_ = false;
    active_ = false;
    open_ = false;
}

int32_t GpuLoraAdapter::find_adapter(const std::string& name) const {
    if (name.empty() || name == "base" || name == "none" || name == "0") return 0;
    for (size_t i = 1; i < names_.size(); ++i) {
        if (names_[i] == name) return (int32_t) i;
    }
    return -1;
}

int32_t GpuLoraAdapter::begin_adapter(const std::string& name, std::string& err) {
    if (!open_) { err = "GpuLoraAdapter::begin_adapter: adapter bank not open"; return -1; }
    if (name.empty() || name == "base" || name == "none") {
        err = "GpuLoraAdapter::begin_adapter: adapter name '" + name + "' is reserved";
        return -1;
    }
    if (find_adapter(name) >= 0) {
        err = "GpuLoraAdapter::begin_adapter: duplicate adapter name '" + name + "'";
        return -1;
    }
    const int32_t id = (int32_t) names_.size();
    names_.push_back(name);
    uint64_t h = 1469598103934665603ull;
    h = fnv64_mix(h, 0x4d31324c4f524141ull);  // "M12LORAA"
    h = fnv64_bytes(h, name.data(), name.size());
    h = fnv64_mix(h, (uint64_t) id);
    adapter_seeds_.push_back(h == 0ull ? 1ull : h);
    dense_descs_.resize((size_t) names_.size() * (size_t) dense_adapter_stride(), LoraMatrixDesc{});
    moe_descs_.resize((size_t) names_.size() * (size_t) moe_adapter_stride(), LoraMoeDesc{});
    census_.adapters_loaded = (int64_t) names_.size() - 1;
    finalized_ = false;
    return id;
}

bool GpuLoraAdapter::add_dense_proj(int32_t adapter_id, int64_t phys, LoraTarget target,
                                    int64_t in_dim, int64_t out_dim, int32_t rank, float alpha,
                                    const float* A_f32, const float* B_f32, std::string& err,
                                    bool store_bf16) {
    if (!open_) { err = "GpuLoraAdapter::add_dense_proj: not open"; return false; }
    if (adapter_id <= 0 || adapter_id >= (int32_t) names_.size()) {
        err = "GpuLoraAdapter::add_dense_proj: invalid adapter_id";
        return false;
    }
    const int32_t t_idx = (int32_t) target;
    if (phys < 0 || phys >= n_phys_ || t_idx < 0 || t_idx >= (int32_t) LoraTarget::kDenseCount) {
        err = "GpuLoraAdapter::add_dense_proj: invalid phys layer or dense target";
        return false;
    }
    if (in_dim <= 0 || out_dim <= 0 || rank <= 0 || !A_f32 || !B_f32) {
        err = "GpuLoraAdapter::add_dense_proj: invalid matrix dimensions or null pointer";
        return false;
    }
    const size_t nA = (size_t) rank * (size_t) in_dim;
    const size_t nB = (size_t) out_dim * (size_t) rank;
    std::vector<uint16_t> hA(nA), hB(nB);
    for (size_t i = 0; i < nA; ++i) hA[i] = store_bf16 ? f32_to_bf16_bits(A_f32[i]) : f32_to_f16_bits(A_f32[i]);
    // M12-B Phase 2b: transpose B [out_dim, rank] -> B_T [rank, out_dim] on host at load time so
    // k_lora_b_add_f32 reads B_T[r * out_dim + o] with 100% coalesced 128-byte warp transactions.
    for (int64_t r = 0; r < rank; ++r) {
        const size_t dst_row = (size_t) r * (size_t) out_dim;
        for (int64_t o = 0; o < out_dim; ++o) {
            const float v = B_f32[(size_t) o * (size_t) rank + (size_t) r];
            hB[dst_row + (size_t) o] = store_bf16 ? f32_to_bf16_bits(v) : f32_to_f16_bits(v);
        }
    }

    void* dA = nullptr;
    void* dB = nullptr;
    const size_t bytesA = nA * sizeof(uint16_t);
    const size_t bytesB = nB * sizeof(uint16_t);
    if (cudaMalloc(&dA, bytesA) != cudaSuccess || cudaMalloc(&dB, bytesB) != cudaSuccess) {
        if (dA) cudaFree(dA);
        if (dB) cudaFree(dB);
        err = "GpuLoraAdapter::add_dense_proj: cudaMalloc failed";
        return false;
    }
    if (cudaMemcpy(dA, hA.data(), bytesA, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dB, hB.data(), bytesB, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dA);
        cudaFree(dB);
        err = "GpuLoraAdapter::add_dense_proj: cudaMemcpy H2D failed";
        return false;
    }
    device_allocs_.push_back(dA);
    device_allocs_.push_back(dB);

    const size_t target_off = (size_t) phys * (size_t) LoraTarget::kDenseCount + (size_t) t_idx;
    LoraMatrixDesc& desc = dense_descs_[(size_t) adapter_id * (size_t) dense_adapter_stride() + target_off];
    desc.A = dA;
    desc.B = dB;
    desc.rank = rank;
    desc.scale = alpha / (float) rank;
    desc.is_bf16 = store_bf16 ? 1 : 0;
    desc.pad = 0;

    has_dense_mask_[target_off] = 1u;
    if (rank > max_rank_) max_rank_ = rank;
    census_.max_rank = max_rank_;
    ++census_.dense_matrices;
    weight_vram_bytes_ += (int64_t) (bytesA + bytesB);
    census_.vram_bytes = weight_vram_bytes_;

    uint64_t& seed = adapter_seeds_[(size_t) adapter_id];
    seed = fnv64_mix(seed, (uint64_t) phys);
    seed = fnv64_mix(seed, (uint64_t) t_idx);
    seed = fnv64_mix(seed, (uint64_t) rank);
    seed = fnv64_bytes(seed, hA.data(), std::min<size_t>(bytesA, 256));
    seed = fnv64_bytes(seed, hB.data(), std::min<size_t>(bytesB, 256));
    if (seed == 0ull) seed = 1ull;

    finalized_ = false;
    return true;
}

bool GpuLoraAdapter::add_moe_exps(int32_t adapter_id, int64_t phys, int64_t n_expert, int64_t n_embd,
                                  int32_t rank, float alpha, const float* A_f32, const float* B_f32,
                                  std::string& err, bool store_bf16) {
    if (!open_) { err = "GpuLoraAdapter::add_moe_exps: not open"; return false; }
    if (adapter_id <= 0 || adapter_id >= (int32_t) names_.size()) {
        err = "GpuLoraAdapter::add_moe_exps: invalid adapter_id";
        return false;
    }
    if (phys < 0 || phys >= n_phys_ || n_expert <= 0 || n_embd <= 0 || rank <= 0 || !A_f32 || !B_f32) {
        err = "GpuLoraAdapter::add_moe_exps: invalid dimensions or null pointer";
        return false;
    }
    const size_t nA = (size_t) n_expert * (size_t) rank * (size_t) n_embd;
    const size_t nB = (size_t) n_expert * (size_t) n_embd * (size_t) rank;
    std::vector<uint16_t> hA(nA), hB(nB);
    for (size_t i = 0; i < nA; ++i) hA[i] = store_bf16 ? f32_to_bf16_bits(A_f32[i]) : f32_to_f16_bits(A_f32[i]);
    // M15-B: transpose each expert B [n_embd, rank] -> B_T [rank, n_embd] on host at load time so
    // k_lora_moe_b_vec4_f32 reads B_T_all with coalesced 128-byte warp transactions.
    for (int64_t e = 0; e < n_expert; ++e) {
        const size_t e_src_base = (size_t) e * (size_t) n_embd * (size_t) rank;
        const size_t e_dst_base = (size_t) e * (size_t) rank * (size_t) n_embd;
        for (int32_t r = 0; r < rank; ++r) {
            const size_t dst_row = e_dst_base + (size_t) r * (size_t) n_embd;
            for (int64_t o = 0; o < n_embd; ++o) {
                const float v = B_f32[e_src_base + (size_t) o * (size_t) rank + (size_t) r];
                hB[dst_row + (size_t) o] = store_bf16 ? f32_to_bf16_bits(v) : f32_to_f16_bits(v);
            }
        }
    }

    void* dA = nullptr;
    void* dB = nullptr;
    const size_t bytesA = nA * sizeof(uint16_t);
    const size_t bytesB = nB * sizeof(uint16_t);
    if (cudaMalloc(&dA, bytesA) != cudaSuccess || cudaMalloc(&dB, bytesB) != cudaSuccess) {
        if (dA) cudaFree(dA);
        if (dB) cudaFree(dB);
        err = "GpuLoraAdapter::add_moe_exps: cudaMalloc failed";
        return false;
    }
    if (cudaMemcpy(dA, hA.data(), bytesA, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dB, hB.data(), bytesB, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dA);
        cudaFree(dB);
        err = "GpuLoraAdapter::add_moe_exps: cudaMemcpy H2D failed";
        return false;
    }
    device_allocs_.push_back(dA);
    device_allocs_.push_back(dB);

    LoraMoeDesc& desc = moe_descs_[(size_t) adapter_id * (size_t) moe_adapter_stride() + (size_t) phys];
    desc.A_all = dA;
    desc.B_all = dB;
    desc.rank = rank;
    desc.n_expert = (int32_t) n_expert;
    desc.scale = alpha / (float) rank;
    desc.is_bf16 = store_bf16 ? 1 : 0;

    has_moe_mask_[(size_t) phys] = 1u;
    if (rank > max_rank_) max_rank_ = rank;
    census_.max_rank = max_rank_;
    ++census_.moe_layers;
    weight_vram_bytes_ += (int64_t) (bytesA + bytesB);
    census_.vram_bytes = weight_vram_bytes_;

    uint64_t& seed = adapter_seeds_[(size_t) adapter_id];
    seed = fnv64_mix(seed, 0x4d4f45ull);
    seed = fnv64_mix(seed, (uint64_t) phys);
    seed = fnv64_mix(seed, (uint64_t) rank);
    seed = fnv64_bytes(seed, hA.data(), std::min<size_t>(bytesA, 256));
    seed = fnv64_bytes(seed, hB.data(), std::min<size_t>(bytesB, 256));
    if (seed == 0ull) seed = 1ull;

    finalized_ = false;
    return true;
}

bool GpuLoraAdapter::parse_target_name(const std::string& stem, LoraTarget& out, bool& is_moe) {
    is_moe = false;
    if (stem == "attn_q") { out = LoraTarget::kAttnQ; return true; }
    if (stem == "attn_k") { out = LoraTarget::kAttnK; return true; }
    if (stem == "attn_v") { out = LoraTarget::kAttnV; return true; }
    if (stem == "attn_output") { out = LoraTarget::kAttnO; return true; }
    if (stem == "attn_qkv") { out = LoraTarget::kAttnQkv; return true; }
    if (stem == "attn_gate") { out = LoraTarget::kAttnGate; return true; }
    if (stem == "ssm_out") { out = LoraTarget::kSsmOut; return true; }
    if (stem == "ffn_gate_shexp") { out = LoraTarget::kShGate; return true; }
    if (stem == "ffn_up_shexp") { out = LoraTarget::kShUp; return true; }
    if (stem == "ffn_down_shexp") { out = LoraTarget::kShDown; return true; }
    if (stem == "ffn_exps" || stem == "ffn_moe_lora") {
        out = LoraTarget::kMoeExps;
        is_moe = true;
        return true;
    }
    return false;
}

int32_t GpuLoraAdapter::load_gguf(const std::string& path, const std::string& name,
                                  int64_t n_phys_layers, int64_t n_expert, int64_t n_embd,
                                  std::string& err, float scale_override) {
    if (!open_) { err = "GpuLoraAdapter::load_gguf: not open"; return -1; }
    if (n_phys_layers != n_phys_) {
        err = "GpuLoraAdapter::load_gguf: n_phys_layers mismatch";
        return -1;
    }
    try {
        strata::GgufFile gf(path);
        float alpha_meta = 0.0f;
        if (const strata::MetaValue* mv = gf.get("adapter.lora.alpha")) {
            alpha_meta = (float) mv->num();
        }
        struct Pair {
            int64_t phys = -1;
            LoraTarget target = LoraTarget::kAttnQ;
            bool is_moe = false;
            const strata::TensorInfo* a = nullptr;
            const strata::TensorInfo* b = nullptr;
        };
        std::unordered_map<std::string, Pair> pairs;
        for (const strata::TensorInfo& ti : gf.tensors()) {
            const std::string& nm = ti.name;
            if (nm.rfind("blk.", 0) != 0) continue;
            const size_t dot1 = nm.find('.', 4);
            if (dot1 == std::string::npos) continue;
            const int64_t phys = std::atoll(nm.substr(4, dot1 - 4).c_str());
            if (phys < 0 || phys >= n_phys_) continue;
            const std::string rest = nm.substr(dot1 + 1);
            bool is_a = false, is_b = false;
            std::string stem;
            auto strip_suffix = [&](const std::string& suf) -> bool {
                if (rest.size() > suf.size() && rest.compare(rest.size() - suf.size(), suf.size(), suf) == 0) {
                    stem = rest.substr(0, rest.size() - suf.size());
                    return true;
                }
                return false;
            };
            if (strip_suffix(".weight.lora_a") || strip_suffix(".weight.lora_A") || strip_suffix(".lora_a")) is_a = true;
            else if (strip_suffix(".weight.lora_b") || strip_suffix(".weight.lora_B") || strip_suffix(".lora_b")) is_b = true;
            else continue;
            LoraTarget tgt{};
            bool is_moe = false;
            if (!parse_target_name(stem, tgt, is_moe)) continue;
            const std::string key = std::to_string(phys) + ":" + stem;
            Pair& pr = pairs[key];
            pr.phys = phys;
            pr.target = tgt;
            pr.is_moe = is_moe;
            if (is_a) pr.a = &ti;
            if (is_b) pr.b = &ti;
        }
        if (pairs.empty()) {
            err = "GpuLoraAdapter::load_gguf: no recognized blk.<l>.<proj>.weight.lora_{a,b} tensors in '" + path + "'";
            return -1;
        }
        const int32_t aid = begin_adapter(name, err);
        if (aid < 0) return -1;
        int64_t loaded_cnt = 0;
        std::vector<float> fA, fB;
        for (const auto& kv : pairs) {
            const Pair& pr = kv.second;
            if (!pr.a || !pr.b) {
                err = "GpuLoraAdapter::load_gguf: incomplete lora_a/lora_b pair for '" + kv.first + "'";
                return -1;
            }
            if (!decode_gguf_tensor_f32(gf, *pr.a, fA, err) ||
                !decode_gguf_tensor_f32(gf, *pr.b, fB, err)) {
                return -1;
            }
            if (!pr.is_moe) {
                if (pr.a->shape.size() < 2 || pr.b->shape.size() < 2) {
                    err = "GpuLoraAdapter::load_gguf: dense LoRA tensor rank < 2 for '" + kv.first + "'";
                    return -1;
                }
                // GGML convention: ne[0] is contiguous inner dim.
                // lora_a: ne = [in_dim, rank] -> row-major [rank, in_dim]
                // lora_b: ne = [rank, out_dim] -> row-major [out_dim, rank]
                const int64_t in_dim = (int64_t) pr.a->shape[0];
                const int64_t rA = (int64_t) pr.a->shape[1];
                const int64_t rB = (int64_t) pr.b->shape[0];
                const int64_t out_dim = (int64_t) pr.b->shape[1];
                if (rA <= 0 || rA != rB) {
                    err = "GpuLoraAdapter::load_gguf: mismatched rank for '" + kv.first + "'";
                    return -1;
                }
                const float alpha = scale_override > 0.0f
                                        ? (scale_override * (float) rA)
                                        : (alpha_meta > 0.0f ? alpha_meta : (float) rA);
                if (!add_dense_proj(aid, pr.phys, pr.target, in_dim, out_dim, (int32_t) rA, alpha,
                                    fA.data(), fB.data(), err, true)) {
                    return -1;
                }
                ++loaded_cnt;
            } else {
                if (pr.a->shape.size() < 3 || pr.b->shape.size() < 3) {
                    err = "GpuLoraAdapter::load_gguf: MoE LoRA tensor must be 3D for '" + kv.first + "'";
                    return -1;
                }
                // lora_a: ne = [N, rank, n_expert], lora_b: ne = [rank, N, n_expert]
                const int64_t dim_n = (int64_t) pr.a->shape[0];
                const int64_t rA = (int64_t) pr.a->shape[1];
                const int64_t neA = (int64_t) pr.a->shape[2];
                const int64_t rB = (int64_t) pr.b->shape[0];
                const int64_t dim_nb = (int64_t) pr.b->shape[1];
                const int64_t neB = (int64_t) pr.b->shape[2];
                if (rA <= 0 || rA != rB || dim_n != dim_nb || dim_n != n_embd || neA != neB || neA != n_expert) {
                    err = "GpuLoraAdapter::load_gguf: MoE LoRA shape mismatch for '" + kv.first + "'";
                    return -1;
                }
                const float alpha = scale_override > 0.0f
                                        ? (scale_override * (float) rA)
                                        : (alpha_meta > 0.0f ? alpha_meta : (float) rA);
                if (!add_moe_exps(aid, pr.phys, n_expert, n_embd, (int32_t) rA, alpha,
                                  fA.data(), fB.data(), err, true)) {
                    return -1;
                }
                ++loaded_cnt;
            }
        }
        if (loaded_cnt == 0) {
            err = "GpuLoraAdapter::load_gguf: zero tensors loaded from '" + path + "'";
            return -1;
        }
        return aid;
    } catch (const std::exception& e) {
        err = std::string("GpuLoraAdapter::load_gguf: ") + e.what();
        return -1;
    }
}

bool GpuLoraAdapter::set_visit_lora(int64_t visit, int32_t adapter_id, std::string& err) {
    if (!open_) { err = "GpuLoraAdapter::set_visit_lora: not open"; return false; }
    if (visit < 0 || visit >= n_visits_) {
        err = "GpuLoraAdapter::set_visit_lora: visit " + std::to_string(visit) + " out of range";
        return false;
    }
    if (adapter_id < -1 || adapter_id >= (int32_t) names_.size()) {
        err = "GpuLoraAdapter::set_visit_lora: adapter_id " + std::to_string(adapter_id) + " out of range";
        return false;
    }
    visit_lora_[(size_t) visit] = adapter_id;
    has_visit_overrides_ = false;
    int64_t ov = 0;
    uint64_t h = 1469598103934665603ull;
    h = fnv64_mix(h, 0x4d3132564c4f5241ull);  // "M12VLORA"
    for (int64_t v = 0; v < n_visits_; ++v) {
        if (visit_lora_[(size_t) v] >= 0) {
            has_visit_overrides_ = true;
            ++ov;
            h = fnv64_mix(h, (uint64_t) v);
            h = fnv64_mix(h, (uint64_t) visit_lora_[(size_t) v]);
            if (visit_lora_[(size_t) v] > 0) h = fnv64_mix(h, adapter_seeds_[(size_t) visit_lora_[(size_t) v]]);
        }
    }
    visit_override_seed_ = has_visit_overrides_ ? (h == 0ull ? 1ull : h) : 0ull;
    census_.visit_overrides = ov;
    return true;
}

bool GpuLoraAdapter::parse_and_set_visit_loras(const std::string& spec, std::string& err) {
    if (!open_) { err = "GpuLoraAdapter::parse_and_set_visit_loras: not open"; return false; }
    auto trim = [](const std::string& in) -> std::string {
        size_t a = 0, b = in.size();
        while (a < b && std::isspace((unsigned char) in[a])) ++a;
        while (b > a && std::isspace((unsigned char) in[b - 1])) --b;
        return in.substr(a, b - a);
    };
    auto parse_i64 = [](const std::string& s, int64_t& out) -> bool {
        if (s.empty()) return false;
        for (char c : s) if (!std::isdigit((unsigned char) c)) return false;
        char* end = nullptr;
        const long long v = std::strtoll(s.c_str(), &end, 10);
        if (!end || *end != '\0' || v < 0) return false;
        out = (int64_t) v;
        return true;
    };
    const std::string trimmed = trim(spec);
    if (trimmed.empty()) return true;
    size_t pos = 0;
    while (pos <= trimmed.size()) {
        size_t comma = trimmed.find(',', pos);
        const std::string raw = trim(comma == std::string::npos ? trimmed.substr(pos) : trimmed.substr(pos, comma - pos));
        if (raw.empty()) {
            err = "parse_and_set_visit_loras: empty clause in '" + spec + "'";
            return false;
        }
        const size_t colon = raw.find(':');
        if (colon == std::string::npos) {
            err = "parse_and_set_visit_loras: expected '<visits>:<adapter>', got '" + raw + "'";
            return false;
        }
        const std::string range_str = trim(raw.substr(0, colon));
        const std::string adapter_str = trim(raw.substr(colon + 1));
        int32_t aid = find_adapter(adapter_str);
        if (aid < 0) {
            int64_t num_id = -1;
            if (parse_i64(adapter_str, num_id) && num_id < (int64_t) names_.size()) {
                aid = (int32_t) num_id;
            } else {
                err = "parse_and_set_visit_loras: unknown adapter '" + adapter_str + "'";
                return false;
            }
        }
        int64_t first = 0, last = 0;
        const size_t dots = range_str.find("..");
        if (dots != std::string::npos) {
            if (!parse_i64(trim(range_str.substr(0, dots)), first) ||
                !parse_i64(trim(range_str.substr(dots + 2)), last) || first > last) {
                err = "parse_and_set_visit_loras: invalid visit range '" + range_str + "'";
                return false;
            }
        } else {
            if (!parse_i64(range_str, first)) {
                err = "parse_and_set_visit_loras: invalid visit index '" + range_str + "'";
                return false;
            }
            last = first;
        }
        for (int64_t v = first; v <= last; ++v) {
            if (!set_visit_lora(v, aid, err)) return false;
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return true;
}

bool GpuLoraAdapter::finalize_device(std::string& err) {
    if (!open_) { err = "GpuLoraAdapter::finalize_device: not open"; return false; }
    if (dense_descs_dev_) { cudaFree(dense_descs_dev_); dense_descs_dev_ = nullptr; }
    if (moe_descs_dev_) { cudaFree(moe_descs_dev_); moe_descs_dev_ = nullptr; }
    active_ = (census_.adapters_loaded > 0 && (census_.dense_matrices > 0 || census_.moe_layers > 0));
    if (!active_) {
        census_.vram_bytes = weight_vram_bytes_;
        finalized_ = true;
        return true;
    }
    const size_t dbytes = dense_descs_.size() * sizeof(LoraMatrixDesc);
    const size_t mbytes = moe_descs_.size() * sizeof(LoraMoeDesc);
    if (cudaMalloc((void**) &dense_descs_dev_, dbytes) != cudaSuccess ||
        cudaMalloc((void**) &moe_descs_dev_, mbytes) != cudaSuccess) {
        if (dense_descs_dev_) { cudaFree(dense_descs_dev_); dense_descs_dev_ = nullptr; }
        if (moe_descs_dev_) { cudaFree(moe_descs_dev_); moe_descs_dev_ = nullptr; }
        err = "GpuLoraAdapter::finalize_device: descriptor table cudaMalloc failed";
        return false;
    }
    if (cudaMemcpy(dense_descs_dev_, dense_descs_.data(), dbytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(moe_descs_dev_, moe_descs_.data(), mbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dense_descs_dev_); dense_descs_dev_ = nullptr;
        cudaFree(moe_descs_dev_); moe_descs_dev_ = nullptr;
        err = "GpuLoraAdapter::finalize_device: descriptor table cudaMemcpy failed";
        return false;
    }
    census_.vram_bytes = weight_vram_bytes_ + (int64_t) (dbytes + mbytes);
    finalized_ = true;
    return true;
}

int32_t GpuLoraAdapter::effective_id(int32_t stream_lora_id, int64_t visit) const {
    if (has_visit_overrides_ && visit >= 0 && visit < n_visits_) {
        const int32_t ov = visit_lora_[(size_t) visit];
        if (ov >= 0) return ov;
    }
    if (stream_lora_id > 0 && stream_lora_id < (int32_t) names_.size()) return stream_lora_id;
    return 0;
}

bool GpuLoraAdapter::has_dense(int64_t phys, LoraTarget target) const {
    if (!active() || phys < 0 || phys >= n_phys_) return false;
    const int32_t t = (int32_t) target;
    if (t < 0 || t >= (int32_t) LoraTarget::kDenseCount) return false;
    return has_dense_mask_[(size_t) phys * (size_t) LoraTarget::kDenseCount + (size_t) t] != 0;
}

bool GpuLoraAdapter::has_shared_expert(int64_t phys) const {
    return has_dense(phys, LoraTarget::kShGate) ||
           has_dense(phys, LoraTarget::kShUp) ||
           has_dense(phys, LoraTarget::kShDown);
}

bool GpuLoraAdapter::has_moe(int64_t phys) const {
    if (!active() || phys < 0 || phys >= n_phys_) return false;
    return has_moe_mask_[(size_t) phys] != 0;
}

uint64_t GpuLoraAdapter::prefix_seed(int32_t stream_lora_id) const {
    if (!active()) return 0ull;
    const uint64_t aseed = (stream_lora_id > 0 && stream_lora_id < (int32_t) adapter_seeds_.size())
                               ? adapter_seeds_[(size_t) stream_lora_id]
                               : 0ull;
    if (aseed == 0ull && !has_visit_overrides_) return 0ull;
    uint64_t h = 1469598103934665603ull;
    h = fnv64_mix(h, 0x4d31325052454649ull);
    h = fnv64_mix(h, aseed);
    h = fnv64_mix(h, visit_override_seed_);
    return h == 0ull ? 1ull : h;
}

}  // namespace hydragen
