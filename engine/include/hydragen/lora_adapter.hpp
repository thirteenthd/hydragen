// engine/include/hydragen/lora_adapter.hpp - v0.3.0 Milestone M12-B: pluggable multi-LoRA & per-visit LoRA
// contract (doc/designs/v030-modular-architecture.md).  100% CUDA-header-free so host-only TUs and unit suites
// can include it without pulling in cuda_runtime.h.
//
// DESIGN LAWS:
//   1. Zero-LoRA posture: when no adapter is attached (or adapter_id == 0 with no visit overrides), zero device
//      scratch is allocated, zero LoRA kernels launch, and outputs stay 0.000e+00 bit-identical.
//   2. CUDA-graph safe (§337/§344): per-row adapter ids live in a fixed-address device table
//      `win_lora_ids_dev_[visit * MT + row]` uploaded once per window in begin_window(), so mixing Base + LoRA-1
//      + LoRA-2 in one wide batch (or per-visit LoRAs on a LoopedCoreSchedule) requires ZERO graph breaks and
//      ZERO recaptures.
//   3. Post-routing GPU MoE LoRA: routed MoE LoRAs run on GPU over `(x, ids_dev_, w_dev_)` via custom pure CUDA
//      kernels — completely bypassing the CPU IQ3 worker pool and overlapping its wall inside execute_pre_body().
//   4. Prefix-cache isolation: `prefix_seed(stream_lora_id)` returns 0ull for base + no visit overrides (keeping
//      exact shipped Hash64PageKeys) and a non-zero content digest for any active LoRA / visit-LoRA configuration.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace hydragen {

/// Dense projection targets supported by ILoraAdapter (plus kMoeExps for routed MoE experts).
enum class LoraTarget : int32_t {
    kAttnQ = 0,
    kAttnK = 1,
    kAttnV = 2,
    kAttnO = 3,
    kAttnQkv = 4,
    kAttnGate = 5,
    kSsmOut = 6,
    kShGate = 7,
    kShUp = 8,
    kShDown = 9,
    kDenseCount = 10,
    kMoeExps = 10,
};

/// Device-resident descriptor for one dense low-rank update: y += scale * (x @ A^T) @ B^T.
/// A is [rank, in_dim] row-major, B is stored transposed [rank, out_dim] row-major (BF16 when is_bf16 != 0, else FP16)
/// so k_lora_b_add reads B[r, o..o+3] with 100% coalesced 128-byte warp transactions.
struct LoraMatrixDesc {
    const void* A = nullptr;
    const void* B = nullptr;
    int32_t rank = 0;
    float scale = 0.0f;
    int32_t is_bf16 = 1;
    int32_t pad = 0;
};

/// Device-resident descriptor for post-routing GPU MoE LoRA at one physical layer:
///   out[t] += sum_k w[t,k] * scale * ((x[t] @ A[e]^T) @ B[e]^T),  e = ids[t,k]
/// A_all is [n_expert, rank, N] row-major, B_all is stored transposed as B_T_all [n_expert, rank, N]
/// row-major (BF16 when is_bf16 != 0, else FP16) so k_lora_moe_b_vec4_f32 reads B_T_all with
/// coalesced 128-byte warp transactions.
struct LoraMoeDesc {
    const void* A_all = nullptr;
    const void* B_all = nullptr;
    int32_t rank = 0;
    int32_t n_expert = 0;
    float scale = 0.0f;
    int32_t is_bf16 = 1;
};

struct LoraCensus {
    int64_t adapters_loaded = 0;
    int64_t max_rank = 0;
    int64_t dense_matrices = 0;
    int64_t moe_layers = 0;
    int64_t visit_overrides = 0;
    int64_t vram_bytes = 0;
};

/// Pluggable LoRA contract consumed by CompositionHook and BulkPrefillPass.
class ILoraAdapter {
public:
    virtual ~ILoraAdapter() = default;

    virtual bool active() const = 0;
    virtual int32_t num_adapters() const = 0;   ///< includes id 0 (base)
    virtual int32_t find_adapter(const std::string& name) const = 0;
    virtual int32_t max_rank() const = 0;
    virtual int64_t n_phys_layers() const = 0;

    /// Effective adapter id for a stream with `stream_lora_id` at logical visit `visit`.
    /// Per-visit overrides take precedence over stream_lora_id when configured (>= 0).
    virtual int32_t effective_id(int32_t stream_lora_id, int64_t visit) const = 0;

    /// Fast host-side presence queries (O(1), used to skip unused target launches completely).
    virtual bool has_dense(int64_t phys, LoraTarget target) const = 0;
    virtual bool has_shared_expert(int64_t phys) const = 0;
    virtual bool has_moe(int64_t phys) const = 0;

    /// Prefix-cache seed: 0ull when base (stream_lora_id <= 0) and no visit overrides are active;
    /// non-zero deterministic digest otherwise so Base and LoRA prefixes never alias.
    virtual uint64_t prefix_seed(int32_t stream_lora_id) const = 0;

    virtual LoraCensus census() const = 0;

    /// Immutable device descriptor tables (uploaded once in finalize_device()).
    /// Dense index: [adapter_id * dense_adapter_stride() + phys * kDenseCount + target]
    /// MoE   index: [adapter_id * moe_adapter_stride() + phys]
    virtual const LoraMatrixDesc* dense_descs_dev() const = 0;
    virtual const LoraMoeDesc* moe_descs_dev() const = 0;
    virtual int64_t dense_adapter_stride() const = 0;
    virtual int64_t moe_adapter_stride() const = 0;
};

/// Concrete GPU LoRA bank supporting multiple adapters, programmatic construction, GGUF loading,
/// and per-visit LoRA overrides composing with LoopedCoreSchedule.
class GpuLoraAdapter final : public ILoraAdapter {
public:
    GpuLoraAdapter() = default;
    ~GpuLoraAdapter() override;
    GpuLoraAdapter(const GpuLoraAdapter&) = delete;
    GpuLoraAdapter& operator=(const GpuLoraAdapter&) = delete;

    bool open(int64_t n_phys_layers, int64_t n_visits, std::string& err);
    void close();

    /// Register a new named adapter (returns id >= 1, or -1 on error).
    int32_t begin_adapter(const std::string& name, std::string& err);

    /// Add one dense projection LoRA from FP32 host matrices A [rank, in_dim] and B [out_dim, rank].
    bool add_dense_proj(int32_t adapter_id, int64_t phys, LoraTarget target,
                        int64_t in_dim, int64_t out_dim, int32_t rank, float alpha,
                        const float* A_f32, const float* B_f32, std::string& err,
                        bool store_bf16 = true);

    /// Add routed MoE expert LoRAs for one physical layer from FP32 host matrices
    /// A_f32 [n_expert, rank, n_embd] and B_f32 [n_expert, n_embd, rank].
    bool add_moe_exps(int32_t adapter_id, int64_t phys, int64_t n_expert, int64_t n_embd,
                      int32_t rank, float alpha, const float* A_f32, const float* B_f32,
                      std::string& err, bool store_bf16 = true);

    /// Load a LoRA GGUF file (`blk.<phys>.<proj>.weight.lora_a` / `.lora_b`, F32/F16/BF16).
    /// Returns adapter_id >= 1 on success, or -1 with `err` on failure.
    int32_t load_gguf(const std::string& path, const std::string& name,
                      int64_t n_phys_layers, int64_t n_expert, int64_t n_embd,
                      std::string& err, float scale_override = 0.0f);

    /// Bind a specific adapter id (0 = base, >= 1 = adapter) to logical visit `visit` (or -1 to clear).
    bool set_visit_lora(int64_t visit, int32_t adapter_id, std::string& err);

    /// Parse a CLI `--visit-lora` spec such as "0..5:base,6..11:pass1,12..17:pass2" or "6..11:1".
    bool parse_and_set_visit_loras(const std::string& spec, std::string& err);

    /// Upload descriptor tables to GPU and finalize per-adapter prefix seeds.
    bool finalize_device(std::string& err);

    bool active() const override { return finalized_ && active_; }
    int32_t num_adapters() const override { return (int32_t) names_.size(); }
    int32_t find_adapter(const std::string& name) const override;
    int32_t max_rank() const override { return max_rank_; }
    int64_t n_phys_layers() const override { return n_phys_; }
    int32_t effective_id(int32_t stream_lora_id, int64_t visit) const override;
    bool has_dense(int64_t phys, LoraTarget target) const override;
    bool has_shared_expert(int64_t phys) const override;
    bool has_moe(int64_t phys) const override;
    uint64_t prefix_seed(int32_t stream_lora_id) const override;
    LoraCensus census() const override { return census_; }

    const LoraMatrixDesc* dense_descs_dev() const override { return dense_descs_dev_; }
    const LoraMoeDesc* moe_descs_dev() const override { return moe_descs_dev_; }
    int64_t dense_adapter_stride() const override { return n_phys_ * (int64_t) LoraTarget::kDenseCount; }
    int64_t moe_adapter_stride() const override { return n_phys_; }

    /// Map a GGUF projection stem ("attn_q", "attn_k", ..., "ffn_down_shexp", "ffn_exps") to LoraTarget.
    static bool parse_target_name(const std::string& stem, LoraTarget& out, bool& is_moe);

private:
    bool open_ = false;
    bool finalized_ = false;
    bool active_ = false;
    int64_t n_phys_ = 0;
    int64_t n_visits_ = 0;
    int32_t max_rank_ = 0;

    std::vector<std::string> names_;            // index 0 = "base"
    std::vector<uint64_t> adapter_seeds_;       // per-adapter content digest (0 for base)
    std::vector<int32_t> visit_lora_;           // [n_visits], -1 = inherit stream_lora_id
    bool has_visit_overrides_ = false;
    uint64_t visit_override_seed_ = 0;

    std::vector<LoraMatrixDesc> dense_descs_;   // [num_adapters * n_phys * kDenseCount]
    std::vector<LoraMoeDesc> moe_descs_;        // [num_adapters * n_phys]
    std::vector<uint8_t> has_dense_mask_;       // [n_phys * kDenseCount]
    std::vector<uint8_t> has_moe_mask_;         // [n_phys]

    std::vector<void*> device_allocs_;          // all A/B weight buffers owned by this adapter bank
    LoraMatrixDesc* dense_descs_dev_ = nullptr;
    LoraMoeDesc* moe_descs_dev_ = nullptr;
    int64_t weight_vram_bytes_ = 0;
    LoraCensus census_{};
};

/// Pure-CUDA LoRA kernel launchers (zero cuBLAS, zero host sync, 100% CUDA-graph-capturable).
/// `stream` is a `cudaStream_t` passed as `void*` so this header stays CUDA-header-free.
namespace lora_k {

struct LoraDenseTarget {
    float* y = nullptr;
    int out_dim = 0;
    int target_off = 0;
};

bool dense_add_f32(const float* x, float* y, float* tmp,
                   const LoraMatrixDesc* descs, const int32_t* row_lora,
                   int n_rows, int in_dim, int out_dim, int max_rank,
                   int stride_adapter_descs, int target_off, void* stream,
                   bool allow_fused = true);

bool dense_add_f16in(const uint16_t* x_f16, float* y, float* tmp,
                     const LoraMatrixDesc* descs, const int32_t* row_lora,
                     int n_rows, int in_dim, int out_dim, int max_rank,
                     int stride_adapter_descs, int target_off, void* stream,
                     bool allow_fused = true);

/// Apply 1..3 dense LoRA targets that share the EXACT same input `x` [n_rows, in_dim]
/// (e.g. QSA/GQA {K, V, Q}, GDN {QKV, Gate}, or SharedExpert {ShGate, ShUp}).
/// When `fused_ab` is enabled and eligible (`n_rows <= 16`, `max_rank <= 64`, `in_dim <= 4096`,
/// `(in_dim & 3) == 0`, and every target has `(out_dim & 3) == 0` with 16B-aligned `y`), executes
/// ALL `n_targets` in ONE single CUDA kernel launch with ZERO global `tmp` writes/reads.
/// Otherwise falls back cleanly to per-target `dense_add_f32` / `dense_add_f16in` using `tmp`.
bool dense_multi_add_f32(const float* x, float* tmp,
                         const LoraMatrixDesc* descs, const int32_t* row_lora,
                         int n_rows, int in_dim, int max_rank,
                         int stride_adapter_descs,
                         const LoraDenseTarget* targets, int n_targets,
                         void* stream, bool allow_fused = true);

bool dense_multi_add_f16in(const uint16_t* x_f16, float* tmp,
                           const LoraMatrixDesc* descs, const int32_t* row_lora,
                           int n_rows, int in_dim, int max_rank,
                           int stride_adapter_descs,
                           const LoraDenseTarget* targets, int n_targets,
                           void* stream, bool allow_fused = true);

bool moe_post_route_f32(const float* x, const int32_t* ids, const float* w,
                        float* out_buf, float* moe_tmp,
                        const LoraMoeDesc* descs, const int32_t* row_lora,
                        int n_rows, int N, int K, int max_rank,
                        int stride_adapter_moe, int phys,
                        bool accumulate_into_out, void* stream);

bool swiglu_pair_f32(const float* gate, const float* up, float* out,
                     int64_t rows, int n_ff, void* stream);

bool sigmoid_scale_rows_f32(float* y, const float* g, int n_rows, int n_embd, void* stream);

}  // namespace lora_k

}  // namespace hydragen
