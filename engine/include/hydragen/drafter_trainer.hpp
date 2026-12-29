// engine/include/hydragen/drafter_trainer.hpp - M18-B CUDA DF2P micro-trainer and pack merger.
//
// CUDA-header-free public header for CLI callers and CPU unit checks.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace hydragen {

struct DrafterTrainConfig {
    std::string base_drafter_path;
    std::string taps_path;
    std::string out_path;
    std::vector<std::string> gguf_shards;
    int steps = 80;
    float lr = 1e-3f;
    float weight_decay = 1e-2f;
    int rank = 16;
    int max_vocab_sub = 8192;
    float val_frac = 0.15f;
    uint64_t seed = 42;
    int device = 0;
};

struct DrafterTrainResult {
    bool ok = false;
    int steps_run = 0;
    int64_t n_records = 0;
    int64_t n_windows_train = 0;
    int64_t n_windows_val = 0;
    int64_t vocab_sub_size = 0;
    float step0_parity_max_abs = 0.0f;
    double train_loss_init = 0.0;
    double train_loss_final = 0.0;
    double val_loss_init = 0.0;
    double val_loss_final = 0.0;
    double val_top1_init = 0.0;
    double val_top1_final = 0.0;
    uint64_t peak_vram_bytes = 0;
    double elapsed_ms = 0.0;
    std::string err;
};

// Pure host-callable GGML Q8_0 (34 B / 32 elems) and Q4_0 (18 B / 32 elems) row helpers.
void df2_quantize_q8_0_row(const float* src, int cols, uint8_t* dst);
void df2_dequantize_q8_0_row(const uint8_t* src, int cols, float* dst);
void df2_quantize_q4_0_row(const float* src, int cols, uint8_t* dst);
void df2_dequantize_q4_0_row(const uint8_t* src, int cols, float* dst);

// Merge low-rank deltas (B_down @ A_down, B_o @ A_o) and delta_gamma into a base DF2P pack
// and write the merged pack atomically to out_path.
bool df2_merge_pack_deltas(const std::string& base_path,
                           const std::string& out_path,
                           const std::string& down_proj_name,
                           const std::vector<float>& A_down,
                           const std::vector<float>& B_down,
                           int rank_down,
                           const std::string& o_proj_name,
                           const std::vector<float>& A_o,
                           const std::vector<float>& B_o,
                           int rank_o,
                           const std::vector<float>& delta_gamma,
                           std::string& err);

// Train last-layer low-rank adapters + final RMSNorm delta for a DFlash2 DF2P pack.
bool train_dflash2_drafter(const DrafterTrainConfig& cfg, DrafterTrainResult& res);

}  // namespace hydragen
