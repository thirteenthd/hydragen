// engine/src/hydragen/mtp_adapter.cpp - the clean-sheet MTP draft adapter (v0.3.3 Stage B).
//
// Two loader backends behind one IDrafterAdapter (the header records the law; this file is the
// machinery):
//   * direct GGUF  - the target's OWN blk.<mtp>.* tensors through strata::GgufModel (split-shard
//                    aware, mmap, no CUDA on the read side).  The 26 required tensors are shape-gated
//                    against the geometry BEFORE any device byte is allocated (mtp_gate_check), and the
//                    written-down Qwen4 <-> dense-contract name map (mtp_name_map) is enforced against
//                    the same table, so a renamed tensor refuses BY NAME.
//   * Flash-Next   - the rt-dir written by tools/mtp_rt.py (experts.bin + dense.bin + dense.txt).
//                    moe_grouped_s2 reads blobs ONLY in the engine's COMPILED expert layout, so this
//                    backend refuses at boot when the pack's geometry (N, FF) differs from the
//                    cpu::H / cpu::FF constants the build was compiled with.
//
// NUMERICAL CONVENTIONS (code-derived, quoted at each site):
//   * gr_read's w_norm is "(hc*n_embd) per-stream RMSNorm gamma, STORED AS (1 + w) by the converter"
//     (gr.hpp L83-84), and the rt pack applies exactly that fold - mtp_rt.py L84: "F32 norm weights:
//     raw GemmaRMSNorm w -> 1 + w".  The GGUF stores raw w, so THIS loader folds +1 into every F32
//     norm weight at boot (enorm, hnorm, the q/k norms, the three hc norms): the direct backend then
//     computes the same effective weights as the shipped Flash-Next path, which consumes the already
//     +1-applied pack bytes through the same y*w kernels (mtp.cpp f32() + native_qsa_rms_norm_*).
//   * The hc mix matrices (down/up/inject), the router and the shared gate are NOT norms: no +1,
//     type-converted to the BF16 uint16 manifest layout gr.hpp pins, RNE here.
//   * The file orientations of {H, hc_lr+HC} / {hc_lr, H} / {H, hc_lr} already equal the gr.hpp
//     manifest layout (GGUF dim-0-fastest): column k of a {H, .} tensor is manifest row k, and
//     {hc_lr, H} is row-major in the manifest's (i, k) order - no permutation, a pure type conversion.
//   * dense.txt (rows, cols) is the GGUF (cols, rows) relabel - the byte layout is identical.
//   * EPS = 1e-6f, the shipped MTP constant (mtp.cpp L94).
//   * hnorm runs the WEIGHTED form (native_qsa_rms_norm_weighted over HC*N columns): shipping's
//     hnorm_stream_ default is false, so the grouped form is NOT used.
//
// KERNEL REUSE, NO NEW MATH: every step below is a shipped kernel call (native_mmvq, gr_read/gr_write,
// native_qsa_rms_norm_{weighted,grouped}, native_qsa_rms_norm_rope / native_rope_apply, kv_append_step,
// qsa_decode_attn_batch, native_router_topk / router_top10, bf16_gemv_fp32_mmvf, moe_group_resident +
// native_expert_grouped / moe_grouped_s2, shared_expert_multi, moe_combine, argmax_rows / sample_tokens,
// row_top_prob(_split), the trunk NativeEmbed/NativeHead).  The forward order mirrors the shipped
// MtpDrafter's record_front / record_rest (src/core/mtp.cpp L1054-1410) and its capture_round /
// capture_step chain (L1455-1517) with the GGUF-native tensor names substituted.
//
// The MTP layer's rope is the pinned NATIVE path (native_rope_apply over im.rope, seeded from the
// process-resolved default at open and overridden by the target's rope_freq_base when it declares
// one): the rope_neox table fallback belongs to a trunk SessionState, which this layer deliberately
// does not own - a round with the native rope disabled is refused, not mis-rotated.
// The layer's attention is over its OWN dense sliding-window FP16 K/V ring (the header's kMtpKvCap /
// kMtpAttnWindow law), no indexer, no trunk pool.  The four `blk.<mtp>.indexer.*` tensors are skipped
// with a logged line - a missing indexer must not refuse.
#include "hydragen/mtp_adapter.hpp"

#include "hydragen/hg_env.hpp"
#include "hydragen/v2_kernels.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/native_head.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/quant/dequant.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <type_traits>
#include <unordered_map>

namespace hydragen {

// §v0.3.3 Stage B 4b (defect 2b): the two function-local `using namespace strata::kernels;` directives
// (mtp_front / mtp_rest) are gone - a blanket using-DIRECTIVE pulls the whole kernel namespace into
// every unqualified lookup of those bodies.  The file-scope alias below (the convention
// composition.cpp and dflash2_drafter.cpp already use) plus the explicit using-DECLARATIONS that
// follow replace it: each name the draft passes call resolves to exactly one declaration, listed here,
// and nothing else from strata::kernels is visible unqualified in this TU.
namespace sk = strata::kernels;

// The 34 names the two draft passes resolved through the old directives - 32 functions + 2 types,
// measured name-by-name against the kernel headers (every one declared in namespace strata::kernels) -
// plus the 3 verify_kernels names MtpAdapter::draft_launch already called unqualified with no
// using-directive in scope (broadcast_streams / copy_row_to_first / mtp_select: latent unresolved
// references in 42b0f6dc, fixed by the same declarations).  rope_neox appears only in comments here and
// NativeSharedWeights is already strata::kernels-qualified: neither needs a declaration.
using sk::add_streams_broadcast;
using sk::argmax_rows;
using sk::argmax_rows_wanted;
using sk::bf16_gemv_fp32_mmvf;
using sk::broadcast_streams;
using sk::copy_row_to_first;
using sk::f32_to_bf16_bulk;
using sk::gr_read;
using sk::gr_write;
using sk::kv_append_step;
using sk::moe_combine;
using sk::moe_group_resident;
using sk::moe_grouped_s2;
using sk::mtp_select;
using sk::multi_block_head_ops;
using sk::native_expert_grouped;
using sk::native_mmvq;
using sk::native_norm_rope_usable;
using sk::native_qsa_gate_apply;
using sk::native_qsa_rms_norm_rope;
using sk::native_qsa_rms_norm_weighted;
using sk::native_quantize_q8_1;
using sk::native_rope_apply;
using sk::native_rope_enabled;
using sk::native_router_topk;
using sk::native_router_topk_supported;
using sk::quantize_q8_0_scaled;
using sk::qsa_decode_attn_batch;
using sk::rope_scaling;
using sk::router_top10;
using sk::row_top_prob;
using sk::row_top_prob_split;
using sk::sample_tokens;
using sk::shared_expert_multi;
using sk::shared_expert_native_bf16_enabled;
// The two types the draft passes name (qsa_decode_attn.hpp / sampler.hpp).
using sk::QsaAttnPools;
using sk::SamplerParams;

namespace {

constexpr float kMtpEps = 1e-6f;  // the shipped MTP constant (src/core/mtp.cpp L94)
constexpr int kMtpMaxFront = 8;   // the front pass's row ceiling: native_mmvq's ncols contract is 1..8
                                  // (the shipping xq_ is native_q8_1_bytes(_, 8) and the engine's verify
                                  // window holds 8 rows), so n_new <= 7 committed + the anchor
constexpr int kMtpMaxDrafts = 7;  // the draft ceiling (the trunk's block width)
constexpr int kMtpStagedRows = kMtpMaxFront + kMtpMaxDrafts;  // front cells + chain cells per launch

// ggml type ids this file branches on (the GGUF file format's ids).
constexpr int kGGTF32 = 0;
constexpr int kGGTQ8_0 = 8;
constexpr int kGGTBF16 = 30;

std::string shape_str(const std::vector<uint64_t>& s) {
    std::string out = "{";
    for (size_t i = 0; i < s.size(); ++i) {
        if (i) out += ", ";
        out += std::to_string(s[i]);
    }
    return out + "}";
}

/// f32 -> BF16 bits, round-to-nearest-even (the host-side twin of the device f32_to_bf16_bulk
/// contract; ggml's conversion rounds to nearest, ties to even).
uint16_t f32_to_bf16_rne(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounded = bits + 0x7FFFu + lsb;
    return (uint16_t)(rounded >> 16);
}

/// Dequantize `n` contiguous values of a GGUF quantized type to F32 through the shipped scalar
/// reference dequantizer (strata/quant/dequant.hpp - "the host-side readers of a quantized tensor").
/// False + nothing written for a type the dequantizer does not handle.
bool dequant_to_f32(int ggml_type, const void* src, float* dst, int64_t n) {
    const auto t = (strata::quant::Type)ggml_type;
    if (!strata::quant::can_dequant(t)) return false;
    return strata::quant::dequant_row(t, src, dst, n);
}

/// The BF16 manifest repack of one weight: source values (any dequantizable type, or BF16/F32) ->
/// `dst` BF16 bits, RNE.  Used for the gr mix matrices, the router and the shared gate.
bool repack_bf16(int ggml_type, const void* src, uint16_t* dst, int64_t n) {
    if (ggml_type == kGGTBF16) {
        std::memcpy(dst, src, (size_t)n * 2);
        return true;
    }
    std::vector<float> f((size_t)n);
    if (ggml_type == kGGTF32) {
        std::memcpy(f.data(), src, (size_t)n * 4);
    } else if (!dequant_to_f32(ggml_type, src, f.data(), n)) {
        return false;
    }
    for (int64_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_rne(f[(size_t)i]);
    return true;
}

/// The (1+w) fold for a norm weight the y*w kernels consume (gr.hpp's w_norm contract + mtp_rt.py's
/// Gemma "+1"): F32 source -> 1 + w.  Any other type is refused (the measured table's norms are F32;
/// a non-F32 norm means the wrong file).
bool repack_norm_plus_one(int ggml_type, const void* src, float* dst, int64_t n) {
    if (ggml_type != kGGTF32) return false;
    const float* f = (const float*)src;
    for (int64_t i = 0; i < n; ++i) dst[i] = 1.0f + f[i];
    return true;
}

std::string cuda_err(const char* what) {
    const cudaError_t e = cudaGetLastError();
    return std::string(what) + ": " + cudaGetErrorString(e);
}

// ------------------------------------------------------------------ the Flash-Next rt-dir

struct RtDense {
    std::string name, kind;
    int64_t rows = 0, cols = 0, off = 0, bytes = 0;
};

/// dense.txt: "name kind rows cols offset bytes" (mtp_rt.py L12).  False + `err` on a malformed line.
bool rt_parse_dense_txt(const std::string& path, std::vector<RtDense>& out, std::string& err) {
    std::ifstream f(path);
    if (!f) {
        err = "mtp: cannot open " + path;
        return false;
    }
    std::string line;
    int64_t ln = 0;
    while (std::getline(f, line)) {
        ++ln;
        if (line.empty()) continue;
        std::istringstream is(line);
        RtDense d;
        if (!(is >> d.name >> d.kind >> d.rows >> d.cols >> d.off >> d.bytes)) {
            err = "mtp: " + path + ":" + std::to_string(ln) + " is not 'name kind rows cols offset bytes'";
            return false;
        }
        out.push_back(d);
    }
    return true;
}

bool rt_read_file(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "mtp: cannot open " + path;
        return false;
    }
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    f.seekg(0, std::ios::beg);
    out.resize((size_t)n);
    if (n > 0 && (f.read((char*)out.data(), n), !f)) {
        err = "mtp: short read on " + path;
        return false;
    }
    return true;
}

// ------------------------------------------------------------------ device allocation helper

struct DevAlloc {
    std::vector<void*> ptrs;
    uint64_t bytes = 0;
    void* take(size_t n, std::string& err) {
        n = (n + 255) / 256 * 256;
        void* p = nullptr;
        if (cudaMalloc(&p, n) != cudaSuccess) {
            err = cuda_err("mtp: cudaMalloc");
            return nullptr;
        }
        ptrs.push_back(p);
        bytes += n;
        return p;
    }
    void release() {
        for (void* p : ptrs) cudaFree(p);
        ptrs.clear();
        bytes = 0;
    }
};

}  // namespace

// ------------------------------------------------------------------ the pure helpers (the header's law)

bool mtp_residency_mode_parse(const std::string& raw, MtpResidencyMode& out) {
    if (raw.empty() || raw == "auto") {
        out = MtpResidencyMode::Auto;
        return true;
    }
    if (raw == "1") {
        out = MtpResidencyMode::ForceVram;
        return true;
    }
    if (raw == "0") {
        out = MtpResidencyMode::ForceHost;
        return true;
    }
    return false;
}

MtpExpertsResidency mtp_residency_decide(MtpResidencyMode mode, int64_t total_vram_mib, uint64_t free_bytes,
                                         uint64_t expert_bytes) {
    switch (mode) {
        case MtpResidencyMode::ForceVram: return MtpExpertsResidency::Vram;
        case MtpResidencyMode::ForceHost: return MtpExpertsResidency::Host;
        case MtpResidencyMode::Auto: break;
    }
    // auto (msg_f0c3b9882199's corrected law): HOST whenever the card is under the 20480 MiB floor
    // (STRICT less-than - a 20480 MiB card is not under it), so every 12 GB and 16 GB card keeps 100 %
    // of its trunk ExpertCache; else VRAM only when the free bytes cover the routed bytes PLUS the
    // 1 GiB headroom.  Each term is used at its own unit exactly once: the floor compares against
    // `total_vram_mib` in MiB, the headroom against the byte counts - no term is ever converted twice.
    if (total_vram_mib < kMtpResidencyAutoFloorMiB) return MtpExpertsResidency::Host;
    return free_bytes >= expert_bytes + kMtpResidencyHeadroomBytes ? MtpExpertsResidency::Vram
                                                                   : MtpExpertsResidency::Host;
}

bool mtp_geometry_from_runtime(const RuntimeGeometry& rg, MtpGeometry& out, std::string& err,
                               bool external_rt_pack) {
    // v0.3.6 L3: the standalone Flash-Next rt-dir exemption.  A pack written by tools/mtp_rt.py carries
    // its MTP layer outside the trunk GGUF (experts.bin + dense.bin + dense.txt), so the trunk's own
    // GGUF legitimately reports n_mtp_layers == 0 - the shipped law refuses that ONLY for the direct
    // GGUF backend (external_rt_pack == false).  Every guard below stays unconditional in both postures.
    if (!external_rt_pack && rg.n_mtp_layers <= 0) {
        err = "mtp: the target reports no MTP layer (n_mtp_layers = " + std::to_string(rg.n_mtp_layers) + ")";
        return false;
    }
    const int64_t dims[] = {rg.n_embd, rg.n_ff, rg.n_expert, rg.n_expert_used, rg.hc, rg.hc_lr, rg.head_dim,
                            rg.n_head, rg.n_head_kv};
    const char* names[] = {"n_embd", "n_ff", "n_expert", "n_expert_used", "hc", "hc_lr", "head_dim", "n_head",
                           "n_head_kv"};
    for (int i = 0; i < 9; ++i)
        if (dims[i] <= 0) {
            err = std::string("mtp: target geometry ") + names[i] + " = " + std::to_string(dims[i]) +
                  ", it must be positive";
            return false;
        }
    if (rg.n_head % rg.n_head_kv != 0) {
        err = "mtp: n_head " + std::to_string(rg.n_head) + " is not a multiple of n_head_kv " +
              std::to_string(rg.n_head_kv);
        return false;
    }
    if (rg.n_rot <= 0 || rg.n_rot > rg.head_dim || rg.n_rot % 2 != 0) {
        err = "mtp: target n_rot = " + std::to_string(rg.n_rot) + " is not in (0, head_dim] or odd; the MTP "
              "layer shares the trunk's rope config";
        return false;
    }
    // The native rope path is the only rope this layer has (no SessionState table to fall back on):
    // its contract is n_rot == 64 with head_dim 128 or 256.
    if (rg.n_rot != 64 || (rg.head_dim != 128 && rg.head_dim != 256)) {
        err = "mtp: the native rope path needs n_rot == 64 and head_dim in {128, 256}; the target has n_rot " +
              std::to_string(rg.n_rot) + ", head_dim " + std::to_string(rg.head_dim) +
              "; there is no rope_neox fallback in this adapter";
        return false;
    }
    if (rg.n_ff_shared != rg.n_ff) {
        err = "mtp: expert_shared_feed_forward_length " + std::to_string(rg.n_ff_shared) +
              " != expert_feed_forward_length " + std::to_string(rg.n_ff) +
              "; this adapter reads one FFN width for the routed and the shared expert";
        return false;
    }
    out.n_embd = rg.n_embd;
    out.n_ff = rg.n_ff;
    out.n_expert = rg.n_expert;
    out.k_expert = rg.n_expert_used;
    out.hc = rg.hc;
    out.hc_lr = rg.hc_lr;
    out.head_dim = rg.head_dim;
    out.n_head = rg.n_head;
    out.n_head_kv = rg.n_head_kv;
    out.n_rot = rg.n_rot;
    return true;
}

strata::kernels::QsaShapes mtp_kernel_shapes(const RuntimeGeometry& rg, const MtpGeometry& g) {
    // Every field is written below, so the shapes start from a default-constructed struct - NOT from
    // the kernel family's shipped real-shape reader (qsa.hpp): that function reads STRATA_IDX_POOL_F16
    // through a function-local static (the first caller wins, process-wide), and the serve opens the
    // draft BEFORE CompositionHook::open runs its own setenv (composition.cpp) - reaching that reader
    // here with the env var still unset would latch the static to 0, the hook's setenv would then come
    // too late, and the hook would refuse the indexer pool ("the indexer pool did not come up FP16" -
    // the live-arm failure one gate past the 0.3.3 geometry fix).  The [mtp pool-latch order] unit arm
    // pins this law, and the [mtp no-early-qsa-call] arm scans this file and the header for the symbol
    // so no future edit can silently reintroduce the early call.  The attention half comes from the
    // layer's geometry, the indexer half from the TARGET's
    // declared indexer geometry when it declares one and valid sentinels when it does not - the
    // fields are inert on this layer's dense path (no indexer kernel runs; the append/decode kernels
    // read only n_head, n_head_kv, head_dim and page_size), but the kernel family's validate()
    // refuses a half-set-up QsaShapes, so they must be complete.  The layer's own blk.<mtp>.indexer.*
    // tensors are skipped at load, so they are never a source.  mtp_geometry_from_runtime guarantees
    // n_rot == 64 (even, <= head_dim in {128, 256}), so the idx_dim fallback (head_dim) always
    // clears validate()'s n_rot <= idx_dim.
    strata::kernels::QsaShapes s;   // default-constructed: every field is overwritten below
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.n_rot = g.n_rot;
    s.idx_n_head = (rg.idx_q_heads > 0 && rg.idx_q_heads <= 32) ? rg.idx_q_heads : 1;
    s.idx_dim = (rg.idx_dim >= g.n_rot) ? rg.idx_dim : g.head_dim;
    s.idx_block = (rg.idx_block >= 2) ? rg.idx_block : 4;
    s.idx_top_k = kMtpAttnWindow;  // the layer's own selection window: the dense ring reads the last kMtpAttnWindow cells
    s.page_size = 1;               // one page = one cell: the dense ring's granule (identity page table)
    s.idx_pool_f16 = 0;            // no indexer pool exists on this layer
    return s;
}

void mtp_reset_stream_context(int64_t& ring_last, int64_t& ring_valid, int64_t& pre_base, int64_t& pre_last,
                              bool& feed_dirty, std::vector<int32_t>& transcript) {
    ring_last = -1;  // the ring is empty: the next feed takes the re-seed branch (ring_last < 0)
    ring_valid = 0;
    pre_base = -1;   // the tap feed's staging range is empty
    pre_last = -1;
    feed_dirty = false;
    transcript.clear();  // dflash2's law: the transcript goes WITH the ring's coverage
}

std::vector<std::pair<std::string, std::vector<uint64_t>>> mtp_gate_table(const MtpGeometry& g,
                                                                           const std::string& p) {
    const int64_t N = g.n_embd, FF = g.n_ff, NE = g.n_expert, HC = g.hc, LR = g.hc_lr;
    const int64_t HD = g.head_dim, NH = g.n_head, NKV = g.n_head_kv, H = g.hc_dim();
    // GGUF order: dim 0 varies fastest.  2-D linears are {n_in, n_out}; the 3-D expert tensors are
    // {n_in, n_out, NE} with each expert's slice contiguous.  Measured against Qwen4-35B-A3B's
    // blk.40.* table (30 tensors: the 26 here + the 4 indexer skips).
    return {
        {p + "attn_q.weight", {(uint64_t)N, (uint64_t)(2 * NH * HD)}},
        {p + "attn_k.weight", {(uint64_t)N, (uint64_t)(NKV * HD)}},
        {p + "attn_v.weight", {(uint64_t)N, (uint64_t)(NKV * HD)}},
        {p + "attn_output.weight", {(uint64_t)(NH * HD), (uint64_t)N}},
        {p + "attn_q_norm.weight", {(uint64_t)HD}},
        {p + "attn_k_norm.weight", {(uint64_t)HD}},
        {p + "ffn_gate_inp.weight", {(uint64_t)N, (uint64_t)NE}},
        {p + "ffn_gate_inp_shexp.weight", {(uint64_t)N}},
        {p + "ffn_gate_shexp.weight", {(uint64_t)N, (uint64_t)FF}},
        {p + "ffn_up_shexp.weight", {(uint64_t)N, (uint64_t)FF}},
        {p + "ffn_down_shexp.weight", {(uint64_t)FF, (uint64_t)N}},
        {p + "ffn_gate_exps.weight", {(uint64_t)N, (uint64_t)FF, (uint64_t)NE}},
        {p + "ffn_up_exps.weight", {(uint64_t)N, (uint64_t)FF, (uint64_t)NE}},
        {p + "ffn_down_exps.weight", {(uint64_t)FF, (uint64_t)N, (uint64_t)NE}},
        {p + "hc_attn_down_inject.weight", {(uint64_t)H, (uint64_t)(LR + HC)}},
        {p + "hc_ffn_down_inject.weight", {(uint64_t)H, (uint64_t)(LR + HC)}},
        {p + "hc_attn_up.weight", {(uint64_t)LR, (uint64_t)H}},
        {p + "hc_ffn_up.weight", {(uint64_t)LR, (uint64_t)H}},
        {p + "hc_attn_norm.weight", {(uint64_t)H}},
        {p + "hc_ffn_norm.weight", {(uint64_t)H}},
        {p + "nextn.eh_proj.weight", {(uint64_t)(2 * N), (uint64_t)N}},
        {p + "nextn.enorm.weight", {(uint64_t)N}},
        {p + "nextn.hnorm.weight", {(uint64_t)H}},
        {p + "nextn.hc_head_up.weight", {(uint64_t)LR, (uint64_t)H}},
        {p + "nextn.hc_head_down.weight", {(uint64_t)H, (uint64_t)LR}},
        {p + "nextn.hc_head_norm.weight", {(uint64_t)H}},
    };
}

std::vector<std::string> mtp_gate_skipped(const std::string& p) {
    // The MTP layer has NO indexer state (the contract: dense sliding-window attention, no SessionState,
    // no indexer): these four are skipped with a logged line when present and never required.
    return {p + "indexer.k_proj.weight", p + "indexer.q_proj.weight", p + "indexer.k_norm.weight",
            p + "indexer.q_norm.weight"};
}

bool mtp_gate_check(const MtpGeometry& g, const std::string& prefix, const std::vector<MtpTensorView>& tensors,
                    std::vector<std::string>& skipped_indexers, std::vector<MtpGateIssue>& issues) {
    const auto table = mtp_gate_table(g, prefix);
    const auto skipped = mtp_gate_skipped(prefix);
    std::unordered_map<std::string, const MtpTensorView*> by_name;
    for (const auto& t : tensors) {
        if (!by_name.emplace(t.name, &t).second) {
            issues.push_back({t.name, "one tensor of this name", "a duplicate entry"});
        }
    }
    for (const auto& [name, want] : table) {
        const auto it = by_name.find(name);
        if (it == by_name.end()) {
            issues.push_back({name, shape_str(want), "missing from the file"});
            continue;
        }
        if (it->second->shape != want) {
            issues.push_back({name, shape_str(want), shape_str(it->second->shape)});
        }
    }
    for (const auto& t : tensors) {
        bool known = false;
        for (const auto& [name, _] : table)
            if (name == t.name) known = true;
        if (!known)
            for (const auto& s : skipped)
                if (s == t.name) known = true;
        if (!known) issues.push_back({t.name, "the 26 required + 4 skipped indexer tensors", "an unknown tensor"});
        else if (std::find(skipped.begin(), skipped.end(), t.name) != skipped.end()) skipped_indexers.push_back(t.name);
    }
    return issues.empty();
}

bool mtp_expert_type_ok(int ggml_type) {
    // The contract: native-quantized, and never assume the 2-bit cpu::BLOB layout.  Q4_K / Q5_K / Q6_K /
    // Q8_0 and the IQ* family all pass; the loader checks the (gate/up, down) PAIR against
    // native_expert_supported() on top of this, so an uncovered pair refuses loudly.
    switch (ggml_type) {
        case 2:   // Q4_0
        case 6:   // Q5_0
        case 8:   // Q8_0
        case 11:  // Q3_K
        case 12:  // Q4_K
        case 13:  // Q5_K
        case 14:  // Q6_K
        case 16:  // IQ2_XXS
        case 17:  // IQ2_XS
        case 18:  // IQ3_XXS
        case 20:  // IQ4_NL
        case 21:  // IQ3_S
        case 22:  // IQ2_S
        case 23:  // IQ4_XS
        case 42:  // Q2_0
            return true;
        default:
            return false;
    }
}

// ------------------------------------------------------------------ the written-down name map (addendum 4b)

std::vector<MtpNameMapRow> mtp_name_map(const MtpGeometry& g, const std::string& p) {
    const int64_t N = g.n_embd, FF = g.n_ff, NE = g.n_expert, HC = g.hc, LR = g.hc_lr;
    const int64_t HD = g.head_dim, NH = g.n_head, NKV = g.n_head_kv, H = g.hc_dim();
    // (source suffix, dense name, dense rows, dense cols, kind, part).  The dense rows/cols are the
    // dense.txt orientation (the GGUF (cols, rows) relabel).  23 sources feed the 26 contract names:
    // eh_proj and the two down_inject tensors each split into two rows; the three ffn_*_exps tensors
    // are blob rows (empty dense name).
    std::vector<MtpNameMapRow> rows;
    auto add = [&](const char* src, const char* dense, int64_t r, int64_t c, const char* kind,
                   const char* part = "") {
        rows.push_back({p + src, dense, r, c, kind, part});
    };
    add("attn_q.weight", "self_attn.q_proj.weight", 2 * NH * HD, N, "q8_0");
    add("attn_k.weight", "self_attn.k_proj.weight", NKV * HD, N, "q8_0");
    add("attn_v.weight", "self_attn.v_proj.weight", NKV * HD, N, "q8_0");
    add("attn_output.weight", "self_attn.o_proj.weight", N, NH * HD, "q8_0");
    add("attn_q_norm.weight", "self_attn.q_norm.weight", 1, HD, "f32");
    add("attn_k_norm.weight", "self_attn.k_norm.weight", 1, HD, "f32");
    add("ffn_gate_inp.weight", "mlp.gate.weight", NE, N, "bf16");
    add("ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight", 1, N, "bf16");
    add("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight", FF, N, "q8_0");
    add("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight", FF, N, "q8_0");
    add("ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight", N, FF, "q8_0");
    add("hc_attn_down_inject.weight", "attn_hyper_connection.input_mix_weight_down.weight", LR, H, "bf16", "down");
    add("hc_attn_down_inject.weight", "attn_hyper_connection.block_inject_weight.weight", HC, H, "bf16", "inject");
    add("hc_ffn_down_inject.weight", "mlp_hyper_connection.input_mix_weight_down.weight", LR, H, "bf16", "down");
    add("hc_ffn_down_inject.weight", "mlp_hyper_connection.block_inject_weight.weight", HC, H, "bf16", "inject");
    add("hc_attn_up.weight", "attn_hyper_connection.input_mix_weight_up.weight", H, LR, "bf16");
    add("hc_ffn_up.weight", "mlp_hyper_connection.input_mix_weight_up.weight", H, LR, "bf16");
    add("hc_attn_norm.weight", "attn_hyper_connection.hc_norm.weight", 1, H, "f32");
    add("hc_ffn_norm.weight", "mlp_hyper_connection.hc_norm.weight", 1, H, "f32");
    add("nextn.eh_proj.weight", "fc_embedding.weight", N, N, "q8_0", "embedding");
    add("nextn.eh_proj.weight", "fc_hidden.weight", N, N, "q8_0", "hidden");
    add("nextn.enorm.weight", "pre_fc_norm_embedding.weight", 1, N, "f32");
    add("nextn.hnorm.weight", "pre_fc_norm_hidden.weight", 1, H, "f32");
    add("nextn.hc_head_up.weight", "hyper_connection_mixer.input_mix_weight_up.weight", H, LR, "bf16");
    add("nextn.hc_head_down.weight", "hyper_connection_mixer.input_mix_weight_down.weight", LR, H, "bf16");
    add("nextn.hc_head_norm.weight", "hyper_connection_mixer.hc_norm.weight", 1, H, "f32");
    // The routed experts: no dense-contract name (the rt pack's experts.bin blob rows).
    rows.push_back({p + "ffn_gate_exps.weight", "", N, FF, "blob", "gate"});
    rows.push_back({p + "ffn_up_exps.weight", "", N, FF, "blob", "up"});
    rows.push_back({p + "ffn_down_exps.weight", "", FF, N, "blob", "down"});
    return rows;
}

namespace {

/// The 26 dense-contract names a complete pack must carry (the shipped MtpDrafter's read set).
const std::vector<std::string>& kMtpContractNames() {
    static const std::vector<std::string> names = {
        "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight", "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",      "attn_hyper_connection.hc_norm.weight",
        "mlp_hyper_connection.hc_norm.weight", "hyper_connection_mixer.hc_norm.weight",
        "attn_hyper_connection.input_mix_weight_down.weight", "attn_hyper_connection.input_mix_weight_up.weight",
        "attn_hyper_connection.block_inject_weight.weight",   "mlp_hyper_connection.input_mix_weight_down.weight",
        "mlp_hyper_connection.input_mix_weight_up.weight",    "mlp_hyper_connection.block_inject_weight.weight",
        "hyper_connection_mixer.input_mix_weight_down.weight",
        "hyper_connection_mixer.input_mix_weight_up.weight",  "mlp.gate.weight",
        "mlp.shared_expert_gate.weight",                      "fc_embedding.weight",
        "fc_hidden.weight",                                   "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",                            "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",                            "mlp.shared_expert.gate_proj.weight",
        "mlp.shared_expert.up_proj.weight",                   "mlp.shared_expert.down_proj.weight"};
    return names;
}

}  // namespace

bool mtp_name_map_check(const MtpGeometry& g, const std::string& prefix, std::vector<MtpGateIssue>& issues) {
    const int64_t N = g.n_embd, FF = g.n_ff, NE = g.n_expert, HC = g.hc, LR = g.hc_lr;
    const auto map = mtp_name_map(g, prefix);
    const auto table = mtp_gate_table(g, prefix);
    auto gate_shape = [&](const std::string& name, std::vector<uint64_t>& out) {
        for (const auto& [n, s] : table)
            if (n == name) {
                out = s;
                return true;
            }
        return false;
    };
    // (1) every map row's source must be a gate-table tensor with the shape the relation predicts.
    std::unordered_map<std::string, int> src_rows;
    for (const auto& r : map) src_rows[r.source] += 1;
    for (const auto& r : map) {
        std::vector<uint64_t> got;
        if (!gate_shape(r.source, got)) {
            issues.push_back({r.source, "a tensor of the gate table", "the name map names it, the gate table does not"});
            continue;
        }
        std::vector<uint64_t> want;
        const bool eh = r.source == prefix + "nextn.eh_proj.weight";
        const bool di = r.source == prefix + "hc_attn_down_inject.weight" ||
                        r.source == prefix + "hc_ffn_down_inject.weight";
        if (r.kind == "blob") {
            want = r.part == "down" ? std::vector<uint64_t>{(uint64_t)FF, (uint64_t)N, (uint64_t)NE}
                                    : std::vector<uint64_t>{(uint64_t)N, (uint64_t)FF, (uint64_t)NE};
        } else if (eh) {
            want = {(uint64_t)(2 * N), (uint64_t)N};
        } else if (di) {
            want = {(uint64_t)g.hc_dim(), (uint64_t)(LR + HC)};
        } else if (r.rows == 1) {
            want = {(uint64_t)r.cols};  // a norm: dense {1, W} is the GGUF {W}
        } else {
            want = {(uint64_t)r.cols, (uint64_t)r.rows};  // a 2-D linear: dense {rows, cols} is the GGUF {cols, rows}
        }
        if (got != want)
            issues.push_back({r.source, shape_str(want), shape_str(got)});
    }
    // (2) every gate-table source must be covered by the map exactly (a split source twice).
    for (const auto& [name, _] : table) {
        const auto it = src_rows.find(name);
        const int have = it == src_rows.end() ? 0 : it->second;
        const bool split = name == prefix + "nextn.eh_proj.weight" ||
                           name == prefix + "hc_attn_down_inject.weight" ||
                           name == prefix + "hc_ffn_down_inject.weight";
        if (have != (split ? 2 : 1))
            issues.push_back({name, split ? "two name-map rows (the split)" : "one name-map row",
                              std::to_string(have) + " row(s)"});
    }
    // (3) the dense destinations must be exactly the 26 contract names.
    const auto& contract = kMtpContractNames();
    std::unordered_map<std::string, int> dests;
    for (const auto& r : map)
        if (!r.dense.empty()) dests[r.dense] += 1;
    for (const auto& name : contract) {
        const auto it = dests.find(name);
        if (it == dests.end() || it->second != 1)
            issues.push_back({name, "exactly one name-map row",
                              it == dests.end() ? "no name-map row" : std::to_string(it->second) + " rows"});
    }
    for (const auto& [name, n] : dests) {
        bool known = false;
        for (const auto& c : contract)
            if (c == name) known = true;
        if (!known) issues.push_back({name, "one of the 26 dense-contract names", "an unknown destination"});
    }
    return issues.empty();
}

// ------------------------------------------------------------------ the adapter's state

namespace {
constexpr const char* kMtpUnitSyntheticPath = "__hydragen_mtp_unit_synthetic__";
MtpAdapter::Impl*& unit_active_impl() {
    static MtpAdapter::Impl* p = nullptr;
    return p;
}
}  // namespace

struct MtpAdapter::Impl {
    // ---- telemetry (the dflash2 law, ruling iii): per-stream miss EWMA on the bound-stream map.
    std::unordered_map<int64_t, double> streams;

    // ---- resolved config
    MtpGeometry geo;
    std::string prefix;  // "blk.40." (direct backend)
    bool flash_next = false;
    MtpResidencyMode mode = MtpResidencyMode::Auto;
    MtpExpertsResidency residency = MtpExpertsResidency::Host;
    uint64_t expert_bytes = 0;     // the routed tier as allocated
    uint64_t free_at_decide = 0;   // the card's free VRAM at the decision
    int64_t total_vram_mib_at_decide = 0;
    int device = 0;
    int64_t vocab = 0;
    int64_t trunk_layers = -1;  // the trunk's last layer index (the tap layer), -1 before open

    const strata::core::NativeEmbed* embed = nullptr;
    const strata::core::NativeHead* head = nullptr;

    // ---- the layer's shapes
    strata::kernels::GrShapes gs{};
    strata::kernels::QsaShapes qs{};
    // v0.3.3 Stage B Round 3 (Architect addendum): the rope config the layer's kernels rotate with.
    // open() seeds it from the process-resolved default and overrides freq_base from the target's
    // geometry when it declares one (> 0) - the same posture as the trunk's CompositionHook::open
    // (composition.cpp:294-295).  The forward passes read im.rope, never the global directly.
    strata::kernels::RopeScaling rope{};

    // ---- dense weights (device).  The native-MMVQ tensors keep their GGUF blocks verbatim; the gr
    // mix matrices, the router and the shared gate are BF16-repacked; the norms are F32 with +1 folded.
    void* w_lin[7] = {nullptr};  // attn_q, attn_k, attn_v, attn_o | shexp g, u, d
    int w_lin_type[7] = {};
    void* w_fc_emb = nullptr;
    void* w_fc_hidden = nullptr;
    int w_fc_type = kGGTQ8_0;
    uint16_t *bf_attn_down = nullptr, *bf_attn_up = nullptr, *bf_attn_inject = nullptr;
    uint16_t *bf_ffn_down = nullptr, *bf_ffn_up = nullptr, *bf_ffn_inject = nullptr;
    uint16_t *bf_head_down = nullptr, *bf_head_up = nullptr;
    uint16_t *bf_router = nullptr;
    uint16_t *bf_shexp_gate = nullptr;  // ffn_gate_inp_shexp (the shared scalar gate, BF16)
    float *f32_enorm = nullptr, *f32_hnorm = nullptr, *f32_q_norm = nullptr, *f32_k_norm = nullptr;
    float *f32_attn_norm = nullptr, *f32_ffn_norm = nullptr, *f32_head_norm = nullptr;
    strata::kernels::NativeSharedWeights shn{};

    // ---- the routed-expert tier (the residency law's subject)
    void* experts_dev = nullptr;  // what the kernels read (VRAM, or the mapped alias of host memory)
    void* experts_host = nullptr; // the cudaHostAlloc block when residency == Host
    size_t expert_blob = 0;       // bytes per expert
    strata::kernels::NativeExpertLayout expert_layout{};  // direct backend only

    // ---- per-device shared
    void* page_table = nullptr;  // identity [kMtpKvCap] int32 (page_size 1)
    cudaStream_t own_stream = nullptr;
    DevAlloc dev;
    bool unit_no_kernels = false;  // unit-test synthetic open only (never set in production)

    // ---- per-stream state
    struct StreamState {
        // the ring's bookkeeping (absolute cells; slot = cell % kMtpKvCap)
        int64_t ring_last = -1;  // the highest cell written (-1: the ring is empty)
        int64_t ring_valid = 0;  // the contiguous valid cells ending at ring_last, capped at kMtpKvCap
        // v0.3.5 V1.5 (interleaved M-RoPE hooks): the stream's rotary shift (IDrafterAdapter::
        // set_stream_mrope_delta).  Every cell of this ring stays a cell - h_step, the slot arithmetic and the
        // transcript indexing keep naming cells - and only the staged h_pos rows rotate at cell + delta.  0
        // unless a vision feed set it, and 0 is the 0.3.4 staging line for line.
        int64_t mrope_delta = 0;
        // the tap feed staging: a PERSISTENT ring of kMtpAttnWindow rows indexed by cell % cap, so
        // every feed between two draft_launches lands (the window feed tiles the committed rows; the
        // cooldown feeds re-feed single rows; the pre-feed seeds the prompt tail).  [pre_base, pre_last]
        // is the range of cells it holds (-1/-1: empty).
        void* pre_taps = nullptr;
        int64_t pre_base = -1;
        int64_t pre_last = -1;
        bool feed_dirty = false;
        // the transcript (position-indexed token ids; the front pass reads the committed cells' tokens)
        std::vector<int32_t> transcript;

        // arena-carved (the front pass runs kMtpMaxFront rows at most; the chain one row at a time)
        float *emb = nullptr, *en = nullptr, *e2 = nullptr, *h2 = nullptr, *hn = nullptr;
        float *R0 = nullptr, *mixed = nullptr, *inj = nullptr, *mixed2 = nullptr, *inject2 = nullptr;
        float *sample = nullptr, *dummy_inj = nullptr;
        float *kcur = nullptr, *vcur = nullptr;
        float *qfull = nullptr, *qcur = nullptr, *attn = nullptr, *attn32 = nullptr;
        float *bo = nullptr, *y = nullptr;
        float *logits = nullptr, *head_logits = nullptr;
        float *parts = nullptr;
        float *sh_gate = nullptr, *sh_up = nullptr, *sh_g = nullptr, *sh_out = nullptr;
        float *x_bf16 = nullptr;  // (typed below as uint16)
        int32_t* ids = nullptr;
        float* w = nullptr;
        int32_t* ent_dst = nullptr;
        int32_t* ent_tok = nullptr;
        int32_t* grp_start = nullptr;
        int32_t* grp_counts = nullptr;
        unsigned long long* grp_ptr = nullptr;
        uint8_t* hit_xq = nullptr;
        float* hit_xs = nullptr;
        void* hit_scratch = nullptr;
        void* exp_scratch = nullptr;
        void* xq = nullptr;    // the Q8_1 activation scratch (multi-column)
        void* xq81 = nullptr;  // the direct backend's routed-expert activation (Q8_1 of mixed_)
        void* xq_sh = nullptr; // the shared expert's Q8_1 scratch (nw.q8_1)
        uint16_t* xbf = nullptr;
        float* attn_scratch = nullptr;
        void* arg_scratch = nullptr;
        void* top_scratch = nullptr;
        strata::kernels::GrWorkspace grws;
        void* gr_base = nullptr;

        // the round's staged inputs (device)
        int32_t* tok_dev = nullptr;
        int32_t* row_dev = nullptr;   // {anchor row, seed row}
        int32_t* out_ids_dev = nullptr;
        float* probs_dev = nullptr;
        // Stage C2: T > 0 proposal sampling scratch and per-step DraftStepDist snapshots.
        float* topk_scratch_val = nullptr;
        int32_t* topk_scratch_id = nullptr;
        float* h_topk_val = nullptr;
        int32_t* h_topk_id = nullptr;
        float* d_topk_val = nullptr;
        int32_t* d_topk_id = nullptr;
        int32_t* h_pick_stage = nullptr;
        DraftStepDist step_dists[kMtpMaxDrafts] = {};
        float* Rin = nullptr;  // the front cells' hidden inputs (HC*N per row)

        // mapped host staging (the kernels read it in place; draft_finish reads h_out/h_prob)
        int32_t* h_tok = nullptr;
        int32_t* h_step = nullptr;  // [kMtpStagedRows][4]
        int32_t* h_pos = nullptr;   // [kMtpStagedRows][NH]
        int32_t* h_step_attn = nullptr;  // [kMtpMaxDrafts][4]
        int32_t* h_ids_attn = nullptr;   // [kMtpMaxDrafts][kMtpAttnWindow]
        int32_t* h_out = nullptr;
        float* h_prob = nullptr;

        DevAlloc arena;
        void* k_pool = nullptr;
        void* v_pool = nullptr;

        // the round in flight
        int64_t pending_n = 0;
        uint64_t vram = 0;

        // Frees every per-stream allocation.  The arena covers gr_base, pre_taps, and every carve (a
        // second cudaFree of an arena-owned pointer would be a double free); the K/V pools were raw
        // cudaMalloc, the staging buffers cudaHostAlloc.
        ~StreamState() {
            if (k_pool) cudaFree(k_pool);
            if (v_pool) cudaFree(v_pool);
            arena.release();
            for (void* p : {(void*)h_tok,   (void*)h_step,      (void*)h_pos,        (void*)h_step_attn,
                            (void*)h_ids_attn, (void*)h_out, (void*)h_prob,
                            (void*)h_topk_val, (void*)h_topk_id, (void*)h_pick_stage})
                if (p) cudaFreeHost(p);
        }
    };
    std::unordered_map<int64_t, StreamState> states;

    // ---- census
    int64_t rounds = 0, proposed = 0, accepted = 0, ctx_rows = 0, ring_adopts = 0, turn_resets = 0,
            ring_invalidations = 0;
    double ms_draft = 0.0, ms_ctx = 0.0;

    ~Impl() {
        // StreamState's own destructor frees every per-stream allocation; clearing the map runs them.
        states.clear();
        void* ptrs[] = {w_lin[0], w_lin[1], w_lin[2], w_lin[3], w_lin[4], w_lin[5], w_lin[6], w_fc_emb, w_fc_hidden,
                        bf_attn_down, bf_attn_up, bf_attn_inject, bf_ffn_down, bf_ffn_up, bf_ffn_inject, bf_head_down,
                        bf_head_up, bf_router, bf_shexp_gate, f32_enorm, f32_hnorm, f32_q_norm, f32_k_norm,
                        f32_attn_norm, f32_ffn_norm, f32_head_norm, experts_dev, page_table};
        for (void* p : ptrs)
            if (p) cudaFree(p);
        if (experts_host) cudaFreeHost(experts_host);
        if (own_stream) cudaStreamDestroy(own_stream);
        dev.release();
        if (unit_no_kernels && unit_active_impl() == this) unit_active_impl() = nullptr;
    }
};

// ------------------------------------------------------------------ construction

MtpAdapter::MtpAdapter() : impl_(std::make_unique<Impl>()) {}
MtpAdapter::~MtpAdapter() = default;

TapSpec MtpAdapter::taps() const {
    TapSpec ts;
    ts.hidden_states = true;
    ts.needs_vocab_taps = true;  // the trunk NativeEmbed + NativeHead
    ts.max_draft_tokens = 7;
    ts.tap_row_floats = open_ ? impl_->geo.n_embd : 0;  // the tap row is the stream MEAN [N]
    ts.ctx_window = kMtpAttnWindow;
    ts.max_rings = 0;  // unbounded per-stream state
    ts.supports_async_overlap = false;
    if (open_) ts.layers.push_back(impl_->trunk_layers);  // the last trunk layer's hidden state
    return ts;
}

// ------------------------------------------------------------------ open(): the two loaders

namespace {

/// The MTP layer's index from the metadata shard: block_count - 1 (the last block; block_count counts
/// the MTP layer itself - measured: Qwen4-35B-A3B carries block_count 41 and its MTP layer at blk.40).
bool mtp_layer_prefix(const strata::GgufFile& meta, std::string& prefix, std::string& err) {
    auto get_int = [&](const char* key, int64_t& out) {
        for (const char* p : {"qwen4exp.", ""}) {
            const std::string k = std::string(p) + key;
            if (const auto* v = meta.get(k.c_str())) {
                if (!v->is_num() || (int64_t)v->u <= 0) {
                    err = std::string("mtp: GGUF key ") + k + " is not a positive integer";
                    return false;
                }
                out = (int64_t)v->u;
                return true;
            }
        }
        err = std::string("mtp: the GGUF carries no ") + key + " (tried qwen4exp." + key + " and " + key + ")";
        return false;
    };
    int64_t block_count = 0, nextn = 0;
    if (!get_int("block_count", block_count)) return false;
    if (!get_int("nextn_predict_layers", nextn)) return false;
    if (nextn < 1) {
        err = "mtp: nextn_predict_layers = " + std::to_string(nextn) + "; this GGUF carries no MTP layer";
        return false;
    }
    prefix = "blk." + std::to_string(block_count - 1) + ".";
    return true;
}

}  // namespace

bool MtpAdapter::open(const DrafterOpenConfig& cfg, std::string& err) {
    // open() is this adapter's session boundary (IDrafterAdapter has no close()), so a re-open starts
    // with no per-stream telemetry instead of carrying the previous session's EWMAs into the new one.
    impl_->streams.clear();
    open_ = false;
    if (!cfg.geometry) {
        err = "mtp: target RuntimeGeometry is required";
        return false;
    }
    if (cfg.model_path == kMtpUnitSyntheticPath && cfg.target_shards.empty() && !cfg.native_embed &&
        !cfg.native_head) {
        if (!mtp_geometry_from_runtime(*cfg.geometry, impl_->geo, err)) return false;
        impl_->vocab = cfg.geometry->vocab_size;
        impl_->trunk_layers = cfg.geometry->n_layers - 1;
        impl_->device = cfg.device;
        if (cudaSetDevice(cfg.device) != cudaSuccess) {
            err = cuda_err("mtp: cudaSetDevice");
            return false;
        }
        if (cudaStreamCreate(&impl_->own_stream) != cudaSuccess) {
            err = cuda_err("mtp: cudaStreamCreate");
            return false;
        }
        const MtpGeometry& g = impl_->geo;
        impl_->gs = strata::kernels::GrShapes{g.n_embd, g.hc, g.hc_lr};
        impl_->qs = mtp_kernel_shapes(*cfg.geometry, g);
        impl_->rope = rope_scaling();
        if (cfg.geometry->rope_freq_base > 0.0) impl_->rope.freq_base = cfg.geometry->rope_freq_base;
        impl_->unit_no_kernels = true;
        unit_active_impl() = impl_.get();
        open_ = true;
        return true;
    }
    if (!cfg.native_embed || !cfg.native_head) {
        err = "mtp: target NativeEmbed and NativeHead handles are required (token_embd/output stay with the trunk;"
              " draft_vocab.bin is ignored)";
        return false;
    }
    // v0.3.6 L3: the backend decision is hoisted ABOVE the geometry derivation.  A standalone Flash-Next
    // rt-dir (--draft-model <rt-dir>) reads an MTP layer the trunk GGUF does not carry, and that trunk
    // legitimately reports n_mtp_layers == 0; the rt-pack exemption rides on `flash_next` (the synthetic
    // unit branch above stays the untouched 3-argument call).
    const bool flash_next = !cfg.model_path.empty();
    if (!mtp_geometry_from_runtime(*cfg.geometry, impl_->geo, err, flash_next)) return false;
    impl_->embed = (const strata::core::NativeEmbed*)cfg.native_embed;
    impl_->head = (const strata::core::NativeHead*)cfg.native_head;
    impl_->vocab = cfg.geometry->vocab_size;
    impl_->trunk_layers = cfg.geometry->n_layers - 1;
    impl_->device = cfg.device;
    if (cudaSetDevice(cfg.device) != cudaSuccess) {
        err = cuda_err("mtp: cudaSetDevice");
        return false;
    }
    if (cudaStreamCreate(&impl_->own_stream) != cudaSuccess) {
        err = cuda_err("mtp: cudaStreamCreate");
        return false;
    }

    const MtpGeometry& g = impl_->geo;
    impl_->gs = strata::kernels::GrShapes{g.n_embd, g.hc, g.hc_lr};
    impl_->qs = mtp_kernel_shapes(*cfg.geometry, g);
    // v0.3.3 Stage B Round 3 (Architect addendum): the layer's rope config - the process-resolved
    // default, then the target's own rope_freq_base when it declares one (> 0), exactly the posture
    // the trunk's CompositionHook::open takes (composition.cpp:294-295).  A model that declares a
    // custom base must not have its draft layer silently rotate on the default.
    impl_->rope = rope_scaling();
    if (cfg.geometry->rope_freq_base > 0.0) impl_->rope.freq_base = cfg.geometry->rope_freq_base;

    // ---- the source: a standalone Flash-Next rt-dir, else the target's own GGUF shards.
    // v0.3.6 L3: `flash_next` itself is resolved above, ahead of the geometry derivation.
    impl_->flash_next = flash_next;
    if (!flash_next && cfg.target_shards.empty()) {
        err = "mtp: --draft-model <rt-dir> or the target's GGUF shards (DrafterOpenConfig::target_shards) "
              "is required";
        return false;
    }

    // ---- the residency mode (the header's law).
    MtpResidencyMode mode;
    const std::string raw = hg_mtp_experts_vram();
    if (!mtp_residency_mode_parse(raw, mode)) {
        err = "mtp: HG_MTP_EXPERTS_VRAM = \"" + raw + "\"; it must be auto, 1 or 0";
        return false;
    }
    impl_->mode = mode;

    std::vector<MtpTensorView> views;      // direct backend: every blk.<mtp>.* tensor in the file
    std::vector<RtDense> rt_dense;         // flash-next backend: dense.txt
    std::vector<uint8_t> rt_dense_bin;     // flash-next backend: dense.bin
    std::vector<uint8_t> rt_experts_bin;   // flash-next backend: experts.bin
    std::unique_ptr<strata::GgufModel> model;  // direct backend (the layer need not outlive open())
    std::vector<uint8_t> direct_experts;       // direct backend: the assembled tier (host)
    const MtpGeometry& gg = impl_->geo;
    const int64_t N = gg.n_embd, FF = gg.n_ff, NE = gg.n_expert, HC = gg.hc, LR = gg.hc_lr;
    const int64_t HD = gg.head_dim, NH = gg.n_head, NKV = gg.n_head_kv, H = gg.hc_dim();

    if (flash_next) {
        // ---- backend 2: the standalone Flash-Next MTP rt-dir.
        const std::string dir = cfg.model_path;
        if (!rt_parse_dense_txt(dir + "/dense.txt", rt_dense, err)) return false;
        if (!rt_read_file(dir + "/dense.bin", rt_dense_bin, err)) return false;
        if (!rt_read_file(dir + "/experts.bin", rt_experts_bin, err)) return false;
        // THE COMPILED-GEOMETRY GUARD: moe_grouped_s2 reads the blobs ONLY in the engine's compiled
        // expert layout (cpu/expert.hpp's kCompiledGeometry constants), so a pack whose geometry differs
        // from the build's refuses here, loudly, instead of mis-reading every blob.  Backend 1 needs no
        // such guard: its geometry is fully runtime through NativeExpertLayout.
        if ((int64_t)strata::kernels::cpu::H != N || (int64_t)strata::kernels::cpu::FF != FF) {
            err = "mtp: the Flash-Next pack's geometry (N=" + std::to_string(N) + ", FF=" + std::to_string(FF) +
                  ") differs from the engine's compiled expert geometry (H=" +
                  std::to_string(strata::kernels::cpu::H) + ", FF=" + std::to_string(strata::kernels::cpu::FF) +
                  "); moe_grouped_s2 reads blobs only in the compiled layout - refusing";
            return false;
        }
        // The routed tier's footprint: mtp_rt.py's blob is 3 * (H * FF * 18 / 64) bytes per expert - H
        // is n_embd (the reduction width), NOT hc_dim - and the file must hold NE of them.  At the
        // measured geometry: 3 * (2560 * 640 * 18 / 64) = 1,382,400 B = cpu::BLOB, and experts.bin is
        // 512 * 1,382,400 = 707,788,800 B = 675.0 MiB.
        const size_t blob = (size_t)(3ull * ((uint64_t)N * (uint64_t)FF * 18 / 64));
        if (blob != strata::kernels::cpu::BLOB) {
            err = "mtp: internal: the pack blob (" + std::to_string(blob) +
                  ") differs from the compiled cpu::BLOB (" + std::to_string(strata::kernels::cpu::BLOB) + ")";
            return false;
        }
        if (rt_experts_bin.size() != (size_t)NE * blob) {
            err = "mtp: experts.bin holds " + std::to_string(rt_experts_bin.size()) + " bytes, but " +
                  std::to_string(NE) + " experts of " + std::to_string(blob) + " B are expected (" +
                  std::to_string((size_t)NE * blob) + ")";
            return false;
        }
        impl_->expert_blob = blob;
        // The name map, enforced: every contract name present at the packed rows/cols and kind; the
        // indexer rows and the trunk-owned output/token_embd tolerated; anything else refuses by name.
        auto find_dense = [&](const std::string& name) -> const RtDense* {
            for (const auto& d : rt_dense)
                if (d.name == name) return &d;
            return nullptr;
        };
        const std::vector<MtpNameMapRow> map = mtp_name_map(g, "");
        std::vector<MtpGateIssue> map_issues;
        // The gate-table relation the map encodes (the split/blob shapes) is prefix-free in shape, so
        // it is graded once here; the dense.txt rows/cols/kind are graded against the map below.
        if (!mtp_name_map_check(g, "", map_issues)) {
            std::string m = "mtp: the name map does not hold against the gate table:";
            for (const auto& i : map_issues) m += "\n  " + i.tensor + ": expected " + i.expected + ", got " + i.got;
            err = m;
            return false;
        }
        for (const auto& r : map) {
            if (r.dense.empty()) continue;  // blob rows: experts.bin, graded by size above
            const RtDense* d = find_dense(r.dense);
            if (!d) {
                map_issues.push_back({r.dense, "a dense.txt row", "missing from the pack"});
                continue;
            }
            if (d->rows != r.rows || d->cols != r.cols || d->kind != r.kind)
                map_issues.push_back({r.dense,
                                      "rows=" + std::to_string(r.rows) + " cols=" + std::to_string(r.cols) +
                                          " kind=" + r.kind,
                                      "rows=" + std::to_string(d->rows) + " cols=" + std::to_string(d->cols) +
                                          " kind=" + d->kind});
        }
        for (const auto& d : rt_dense) {
            bool known = false;
            for (const auto& r : map)
                if (r.dense == d.name) known = true;
            if (!known) {
                // the measured pack tolerates the three indexer rows and the trunk-owned head/embed rows
                static const char* tolerated[] = {"output.weight", "token_embd.weight",
                                                  "self_attn.indexer.index_qk_proj.weight",
                                                  "self_attn.indexer.k_layernorm.weight",
                                                  "self_attn.indexer.q_layernorm.weight"};
                for (const char* t : tolerated)
                    if (d.name == t) known = true;
            }
            if (!known) map_issues.push_back({d.name, "the 26 contract names (+ the tolerated rows)",
                                              "an unknown dense.txt row"});
        }
        if (!map_issues.empty()) {
            std::string m = "mtp: the Flash-Next pack does not match the dense-contract name map:";
            for (const auto& i : map_issues) m += "\n  " + i.tensor + ": expected " + i.expected + ", got " + i.got;
            err = m;
            return false;
        }
        // The orientations: dense.txt (rows, cols) is the GGUF (cols, rows) relabel; the map's rows/cols
        // ARE the expected orientation, graded row by row above.  (The draft's transposed check_orient
        // table is gone: down {LR,H}, up {H,LR}, inject {HC,H}, mlp.gate {NE,N}, q {2*NH*HD,N},
        // k/v {NKV*HD,N}, o {N,NH*HD}, shexp g/u {FF,N}, shexp d {N,FF}, norms {1,W}, fc {N,N}.)
    } else {
        // ---- backend 1: the target's OWN blk.<mtp>.* tensors.
        try {
            model = std::make_unique<strata::GgufModel>(strata::GgufModel::open(cfg.target_shards[0]));
        } catch (const std::exception& e) {
            err = std::string("mtp: ") + e.what();
            return false;
        }
        std::string pfx;
        if (!mtp_layer_prefix(model->meta(), pfx, err)) return false;
        impl_->prefix = pfx;
        // Every tensor of the MTP layer goes through the gate: the 26 required + the 4 indexer skips +
        // anything else the file carries under the prefix (an unknown tensor is refused, fail-closed).
        for (size_t s = 0; s < model->size(); ++s) {
            for (const auto& t : model->shard(s).tensors()) {
                if (t.name.compare(0, pfx.size(), pfx) == 0) {
                    MtpTensorView v;
                    v.name = t.name;
                    v.shape = t.shape;
                    v.type = (int)t.type;
                    views.push_back(std::move(v));
                }
            }
        }
        std::vector<std::string> skipped;
        std::vector<MtpGateIssue> issues;
        if (!mtp_gate_check(g, pfx, views, skipped, issues)) {
            std::string m = "mtp: the MTP layer's tensors do not match the target geometry:";
            for (const auto& i : issues)
                m += "\n  " + i.tensor + ": expected " + i.expected + ", got " + i.got;
            err = m;
            return false;
        }
        for (const auto& s : skipped)
            std::fprintf(stderr, "[mtp_adapter] skipping %s (the MTP layer has no indexer state)\n", s.c_str());
        // The written-down name map, enforced against the same table: a renamed or re-shaped source
        // refuses BY NAME before a single byte is uploaded.
        {
            std::vector<MtpGateIssue> mi;
            if (!mtp_name_map_check(g, pfx, mi)) {
                std::string m = "mtp: the name map does not hold against the gate table:";
                for (const auto& i : mi) m += "\n  " + i.tensor + ": expected " + i.expected + ", got " + i.got;
                err = m;
                return false;
            }
        }
        // The expert tensors' types: native-quantized, and the (gate/up, down) pair must have grouped
        // kernels at these dimensions - an uncovered pair refuses here, not at the first draft.
        const auto* t_gate = model->find(pfx + "ffn_gate_exps.weight");
        const auto* t_up = model->find(pfx + "ffn_up_exps.weight");
        const auto* t_down = model->find(pfx + "ffn_down_exps.weight");
        if (!t_gate || !t_up || !t_down) {  // the gate already proved they exist; belt and braces
            err = "mtp: the expert tensors vanished between the gate and the type check";
            return false;
        }
        const int gu_type = (int)t_gate->type, d_type = (int)t_down->type;
        if ((int)t_up->type != gu_type) {
            err = "mtp: ffn_gate_exps is " + std::to_string(gu_type) + " but ffn_up_exps is " +
                  std::to_string((int)t_up->type) + "; the native expert blob needs one gate/up type";
            return false;
        }
        if (!mtp_expert_type_ok(gu_type) || !mtp_expert_type_ok(d_type)) {
            err = "mtp: the MTP layer's expert tensors are not a native-quantized type the expert path reads "
                  "(gate/up " + std::to_string(gu_type) + ", down " + std::to_string(d_type) + ")";
            return false;
        }
        if (!strata::kernels::native_expert_supported(gu_type, d_type, N, FF)) {
            err = "mtp: no grouped-expert kernels for (gate/up " + std::to_string(gu_type) + ", down " +
                  std::to_string(d_type) + ") at n_embd " + std::to_string(N) + ", n_ff " + std::to_string(FF) +
                  "; refusing rather than mis-reading the blobs";
            return false;
        }
        impl_->expert_layout = strata::kernels::native_expert_layout(gu_type, d_type, N, FF);
        impl_->expert_blob = impl_->expert_layout.bytes;
        // The tier assembly: [gate rows | up rows | down rows] per expert (iq_kernels.hpp's native blob
        // layout), each plane a verbatim copy of that expert's GGUF slice - the slice's rows ARE the
        // blob's rows (raw GGUF blocks, no permutation).  Byte-exactness is checked, fail-closed.
        const auto& L = impl_->expert_layout;
        if (L.tail_off != 0 || L.had_block != 0) {
            err = "mtp: the native expert layout carries a tail or a Hadamard fold this loader cannot assemble";
            return false;
        }
        auto tensor_buf = [&](const std::string& name, std::vector<uint8_t>& dst) {
            dst.clear();
            size_t shard = 0;
            const auto* t = model->find(name, &shard);
            if (!t || !model->in_bounds(*t, shard)) {
                err = "mtp: " + name + " is missing or out of bounds";
                return false;
            }
            const uint64_t n = strata::tensor_payload_bytes(*t);
            dst.resize((size_t)n);
            std::memcpy(dst.data(), model->shard(shard).tensor_data(*t), (size_t)n);
            return true;
        };
        std::vector<uint8_t> b_gate, b_up, b_down;
        if (!tensor_buf(pfx + "ffn_gate_exps.weight", b_gate)) return false;
        if (!tensor_buf(pfx + "ffn_up_exps.weight", b_up)) return false;
        if (!tensor_buf(pfx + "ffn_down_exps.weight", b_down)) return false;
        const size_t slice_g = b_gate.size() / (size_t)NE, slice_u = b_up.size() / (size_t)NE,
                     slice_d = b_down.size() / (size_t)NE;
        if (slice_g != L.up_off || slice_u != L.down_off - L.up_off || slice_d != L.bytes - L.down_off) {
            err = "mtp: the expert slices do not tile the native layout (gate " + std::to_string(slice_g) +
                  " vs up_off " + std::to_string(L.up_off) + ", up " + std::to_string(slice_u) + " vs " +
                  std::to_string(L.down_off - L.up_off) + ", down " + std::to_string(slice_d) + " vs " +
                  std::to_string(L.bytes - L.down_off) + ")";
            return false;
        }
        direct_experts.resize((size_t)NE * L.bytes);
        for (int64_t e = 0; e < NE; ++e) {
            uint8_t* dst = direct_experts.data() + (size_t)e * L.bytes;
            std::memcpy(dst, b_gate.data() + (size_t)e * slice_g, slice_g);
            std::memcpy(dst + L.up_off, b_up.data() + (size_t)e * slice_u, slice_u);
            std::memcpy(dst + L.down_off, b_down.data() + (size_t)e * slice_d, slice_d);
        }
        // The dense weights: verbatim blocks for the native-MMVQ tensors, host repacks for the gr
        // manifests / router / shared gate, +1-folded F32 for the norms, and the eh_proj column split.
        // §v0.3.3 Stage B 4b (ms01 Class 1): the out-parameter is generic (auto&) - the call sites pass
        // typed pointer lvalues (*nm.dst is float*, *m.dst is uint16_t*), which never bind to void*&.
        // take() returns void*, and C++ will not implicitly convert that to a typed pointer, so the
        // assignment casts through decltype(dst); the call sites are untouched.
        auto dev_copy = [&](auto& dst, const void* src, size_t n, const char* what) {
            dst = static_cast<std::decay_t<decltype(dst)>>(impl_->dev.take(n, err));
            if (!dst) return false;
            if (cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = cuda_err((std::string("mtp: upload ") + what).c_str());  // ms01 Class 2: cuda_err takes const char*
                return false;
            }
            return true;
        };
        struct Lin {
            const char* name;
            int slot;
        };
        const Lin lins[] = {{"attn_q.weight", 0},        {"attn_k.weight", 1},     {"attn_v.weight", 2},
                            {"attn_output.weight", 3},   {"ffn_gate_shexp.weight", 4},
                            {"ffn_up_shexp.weight", 5},  {"ffn_down_shexp.weight", 6}};
        for (const auto& l : lins) {
            const std::string name = pfx + l.name;
            std::vector<uint8_t> buf;
            if (!tensor_buf(name, buf)) return false;
            size_t shard = 0;
            const int ty = (int)model->find(name, &shard)->type;
            if (!strata::kernels::native_mmvq_supported(ty)) {
                err = "mtp: " + name + " has type " + std::to_string(ty) + ", which native_mmvq does not read";
                return false;
            }
            if (!dev_copy(impl_->w_lin[l.slot], buf.data(), buf.size(), name.c_str())) return false;
            impl_->w_lin_type[l.slot] = ty;
        }
        // eh_proj {2N, N}: the first N inputs are fc_embedding, the second N are fc_hidden.  The split
        // is block-aligned (every quantized type's block divides N at the measured geometry), so it is
        // a per-column copy of whole blocks - byte-exact, type-preserving, no dequant.
        {
            const std::string name = pfx + "nextn.eh_proj.weight";
            std::vector<uint8_t> buf;
            if (!tensor_buf(name, buf)) return false;
            size_t shard = 0;
            const int ty = (int)model->find(name, &shard)->type;
            if (!strata::kernels::native_mmvq_supported(ty)) {
                err = "mtp: " + name + " has type " + std::to_string(ty) + ", which native_mmvq does not read";
                return false;
            }
            int be = 0, bb = 0;
            if (!strata::block_geometry((uint32_t)ty, be, bb) || be <= 0 ||
                (2 * N) % (int64_t)be != 0 || N % (int64_t)be != 0) {
                err = "mtp: " + name + " cannot be split at the input axis (block geometry)";
                return false;
            }
            const int64_t blocks_eh = (2 * N) / be, blocks_half = N / be;
            std::vector<uint8_t> emb((size_t)N * blocks_half * bb), hid(emb.size());
            for (int64_t o = 0; o < N; ++o) {
                std::memcpy(emb.data() + (size_t)o * blocks_half * bb,
                            buf.data() + (size_t)o * blocks_eh * bb, (size_t)blocks_half * bb);
                std::memcpy(hid.data() + (size_t)o * blocks_half * bb,
                            buf.data() + ((size_t)o * blocks_eh + blocks_half) * bb, (size_t)blocks_half * bb);
            }
            if (!dev_copy(impl_->w_fc_emb, emb.data(), emb.size(), "fc_embedding (eh_proj split)")) return false;
            if (!dev_copy(impl_->w_fc_hidden, hid.data(), hid.size(), "fc_hidden (eh_proj split)")) return false;
            impl_->w_fc_type = ty;
        }
        // The norms: F32 with the +1 fold (the conventions the header records).
        struct Norm {
            const char* name;
            float** dst;
            int64_t n;
        };
        const Norm norms[] = {{"nextn.enorm.weight", &impl_->f32_enorm, N},
                              {"nextn.hnorm.weight", &impl_->f32_hnorm, H},
                              {"attn_q_norm.weight", &impl_->f32_q_norm, HD},
                              {"attn_k_norm.weight", &impl_->f32_k_norm, HD},
                              {"hc_attn_norm.weight", &impl_->f32_attn_norm, H},
                              {"hc_ffn_norm.weight", &impl_->f32_ffn_norm, H},
                              {"nextn.hc_head_norm.weight", &impl_->f32_head_norm, H}};
        for (const auto& nm : norms) {
            const std::string name = pfx + nm.name;
            size_t shard = 0;
            const auto* t = model->find(name, &shard);
            if (!t || t->type != kGGTF32 || t->shape.size() != 1 || t->shape[0] != (uint64_t)nm.n ||
                !model->in_bounds(*t, shard)) {
                err = "mtp: " + name + " is not the F32 1-D norm the +1 fold reads";
                return false;
            }
            std::vector<float> f((size_t)nm.n);
            std::memcpy(f.data(), model->shard(shard).tensor_data(*t), (size_t)nm.n * 4);
            std::vector<float> g((size_t)nm.n);
            if (!repack_norm_plus_one(kGGTF32, f.data(), g.data(), nm.n)) {
                err = "mtp: " + name + " norm repack failed";
                return false;
            }
            if (!dev_copy(*nm.dst, g.data(), (size_t)nm.n * 4, name.c_str())) return false;
        }
        // The gr mix matrices / router / shared gate: BF16 manifest layouts.  The down_inject tensors
        // split at the column axis: the first LR columns are the manifest's w_down rows, the last HC
        // the w_inject rows - both straight contiguous copies (column k IS manifest row k).
        struct Mix {
            const char* name;
            uint16_t** dst;
            int64_t n;  // elements to repack (the source may hold more: the down_inject split)
            int64_t src_off;
        };
        const Mix mixes[] = {
            {"hc_attn_down_inject.weight", &impl_->bf_attn_down, LR * H, 0},
            {"hc_attn_down_inject.weight", &impl_->bf_attn_inject, HC * H, LR * H},
            {"hc_ffn_down_inject.weight", &impl_->bf_ffn_down, LR * H, 0},
            {"hc_ffn_down_inject.weight", &impl_->bf_ffn_inject, HC * H, LR * H},
            {"hc_attn_up.weight", &impl_->bf_attn_up, LR * H, 0},
            {"hc_ffn_up.weight", &impl_->bf_ffn_up, LR * H, 0},
            {"nextn.hc_head_up.weight", &impl_->bf_head_up, LR * H, 0},
            {"nextn.hc_head_down.weight", &impl_->bf_head_down, LR * H, 0},
            {"ffn_gate_inp.weight", &impl_->bf_router, NE * N, 0},
            {"ffn_gate_inp_shexp.weight", &impl_->bf_shexp_gate, N, 0},
        };
        for (const auto& m : mixes) {
            const std::string name = pfx + m.name;
            size_t shard = 0;
            const auto* t = model->find(name, &shard);
            if (!t || !model->in_bounds(*t, shard)) {
                err = "mtp: " + name + " is missing or out of bounds";
                return false;
            }
            const int64_t n = (int64_t)t->elements();
            if (n < m.src_off + m.n) {
                err = "mtp: " + name + " is too small for the manifest split";
                return false;
            }
            // The slice's byte offset: the source's element e lives in block e/be, so a column split's
            // start must be block-aligned (be | src_off, i.e. be | H for the down_inject halves) - a
            // quantized source's column slices then ARE the manifest's rows, verbatim.
            int be = 1, bb = 2;
            if (!strata::block_geometry((uint32_t)t->type, be, bb) || be <= 0 || bb <= 0 ||
                (uint64_t)m.src_off % (uint64_t)be != 0) {
                err = "mtp: " + name + " split is not block-aligned (type " + std::to_string((int)t->type) + ")";
                return false;
            }
            const uint64_t bytes = strata::tensor_payload_bytes(*t);
            std::vector<uint8_t> buf((size_t)bytes);
            std::memcpy(buf.data(), model->shard(shard).tensor_data(*t), (size_t)bytes);
            std::vector<uint16_t> bf((size_t)m.n);
            const uint8_t* slice = buf.data() + ((uint64_t)m.src_off / (uint64_t)be) * (uint64_t)bb;
            if (!repack_bf16((int)t->type, slice, bf.data(), m.n)) {
                err = "mtp: " + name + " cannot be repacked to the BF16 manifest layout (type " +
                      std::to_string((int)t->type) + ")";
                return false;
            }
            if (!dev_copy(*m.dst, bf.data(), (size_t)m.n * 2, name.c_str())) return false;
        }
        // The shared expert's native projections (shared_expert_multi's multi-column MMVQ): the
        // ffn_*_shexp tensors are already uploaded verbatim as w_lin[4..6].
        impl_->shn.gate_type = impl_->w_lin_type[4];
        impl_->shn.up_type = impl_->w_lin_type[5];
        impl_->shn.down_type = impl_->w_lin_type[6];
        impl_->shn.gate_data = impl_->w_lin[4];
        impl_->shn.up_data = impl_->w_lin[5];
        impl_->shn.down_data = impl_->w_lin[6];
    }

    // ---- the residency decision proper: the card's state NOW, before this adapter claims anything.
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        err = cuda_err("mtp: cudaMemGetInfo");
        return false;
    }
    const uint64_t expert_bytes = (uint64_t)NE * impl_->expert_blob;
    impl_->expert_bytes = expert_bytes;
    impl_->free_at_decide = free_bytes;
    impl_->total_vram_mib_at_decide = cfg.total_vram_mib;
    impl_->residency = mtp_residency_decide(mode, cfg.total_vram_mib, free_bytes, expert_bytes);
    const char* res_str = impl_->residency == MtpExpertsResidency::Vram ? "vram" : "host";
    std::fprintf(stderr,
                 "[mtp_adapter] residency: HG_MTP_EXPERTS_VRAM=%s  total=%lld MiB  free=%llu MiB (%llu B)  "
                 "experts=%llu MiB (%llu B)  floor=%lld MiB  headroom=%llu MiB  ->  experts=%s\n",
                 raw.c_str(), (long long)cfg.total_vram_mib, (unsigned long long)(free_bytes >> 20),
                 (unsigned long long)free_bytes, (unsigned long long)(expert_bytes >> 20),
                 (unsigned long long)expert_bytes, (long long)kMtpResidencyAutoFloorMiB,
                 (unsigned long long)(kMtpResidencyHeadroomBytes >> 20), res_str);

    // ---- the expert tier: allocated FIRST (the residency law: at boot, before any trunk ExpertCache
    // sizing can claim the bytes; never evicted into or taken from trunk slots).
    const size_t arena_bytes = (size_t)expert_bytes;
    if (impl_->residency == MtpExpertsResidency::Vram) {
        if (cudaMalloc(&impl_->experts_dev, arena_bytes) != cudaSuccess) {
            // ms01 Class 2: cuda_err takes const char* - the concatenated message needs .c_str().
            err = cuda_err((std::string("mtp: cudaMalloc for the routed experts (") +
                           std::to_string(arena_bytes >> 20) + " MiB").c_str());
            return false;
        }
    } else {
        // Host: mapped pinned memory, 0 B VRAM; the K experts read over PCIe UVA.  cudaHostGetDevicePointer
        // gives the kernels their alias.
        void* h = nullptr;
        void* alias = nullptr;
        if (cudaHostAlloc(&h, arena_bytes, cudaHostAllocMapped) != cudaSuccess) {
            err = cuda_err("mtp: cudaHostAlloc for the routed experts");
            return false;
        }
        if (cudaHostGetDevicePointer(&alias, h, 0) != cudaSuccess) {
            cudaFreeHost(h);
            err = cuda_err("mtp: cudaHostGetDevicePointer");
            return false;
        }
        impl_->experts_host = h;
        impl_->experts_dev = alias;
    }
    if (flash_next) {
        // experts.bin: verbatim into the tier (VRAM copy, or straight into the mapped host block).
        if (impl_->residency == MtpExpertsResidency::Vram) {
            if (cudaMemcpy(impl_->experts_dev, rt_experts_bin.data(), rt_experts_bin.size(),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                err = cuda_err("mtp: experts.bin upload");
                return false;
            }
        } else {
            std::memcpy(impl_->experts_host, rt_experts_bin.data(), rt_experts_bin.size());
        }
    } else {
        if (impl_->residency == MtpExpertsResidency::Vram) {
            if (cudaMemcpy(impl_->experts_dev, direct_experts.data(), direct_experts.size(),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                err = cuda_err("mtp: expert tier upload");
                return false;
            }
        } else {
            std::memcpy(impl_->experts_host, direct_experts.data(), direct_experts.size());
        }
        direct_experts.clear();
        direct_experts.shrink_to_fit();
    }

    // ---- the Flash-Next dense weights (backend 1 uploaded theirs inside its branch above).
    if (flash_next) {
        auto find_dense = [&](const std::string& name) -> const RtDense* {
            for (const auto& d : rt_dense)
                if (d.name == name) return &d;
            return nullptr;
        };
        // §v0.3.3 Stage B 4b (ms01 Class 1): generic out-parameter (auto&), same reason as dev_copy -
        // the norm/mix/proj call sites pass float* / uint16_t* / void* lvalues, which never bind to
        // void*&.  take()'s void* is cast through decltype(dst) to each typed destination.
        auto up = [&](const char* name, auto& dst, size_t n) {
            const RtDense* d = find_dense(name);
            if (!d || (size_t)d->bytes != n || (size_t)d->off + n > rt_dense_bin.size()) {
                err = std::string("mtp: dense.bin does not hold ") + name + " (" + std::to_string(n) + " B)";
                return false;
            }
            dst = static_cast<std::decay_t<decltype(dst)>>(impl_->dev.take(n, err));
            if (!dst) return false;
            if (cudaMemcpy(dst, rt_dense_bin.data() + d->off, n, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = cuda_err((std::string("mtp: upload ") + name).c_str());  // ms01 Class 2: cuda_err takes const char*
                return false;
            }
            return true;
        };
        // The norms: the rt pack applied the Gemma "+1" already (mtp_rt.py L84) - verbatim.
        if (!up("pre_fc_norm_embedding.weight", impl_->f32_enorm, (size_t)N * 4) ||
            !up("pre_fc_norm_hidden.weight", impl_->f32_hnorm, (size_t)H * 4) ||
            !up("self_attn.q_norm.weight", impl_->f32_q_norm, (size_t)HD * 4) ||
            !up("self_attn.k_norm.weight", impl_->f32_k_norm, (size_t)HD * 4) ||
            !up("attn_hyper_connection.hc_norm.weight", impl_->f32_attn_norm, (size_t)H * 4) ||
            !up("mlp_hyper_connection.hc_norm.weight", impl_->f32_ffn_norm, (size_t)H * 4) ||
            !up("hyper_connection_mixer.hc_norm.weight", impl_->f32_head_norm, (size_t)H * 4))
            return false;
        // The mix matrices: BF16 manifest layouts, verbatim.
        if (!up("attn_hyper_connection.input_mix_weight_down.weight", impl_->bf_attn_down, (size_t)LR * H * 2) ||
            !up("attn_hyper_connection.input_mix_weight_up.weight", impl_->bf_attn_up, (size_t)H * LR * 2) ||
            !up("attn_hyper_connection.block_inject_weight.weight", impl_->bf_attn_inject, (size_t)HC * H * 2) ||
            !up("mlp_hyper_connection.input_mix_weight_down.weight", impl_->bf_ffn_down, (size_t)LR * H * 2) ||
            !up("mlp_hyper_connection.input_mix_weight_up.weight", impl_->bf_ffn_up, (size_t)H * LR * 2) ||
            !up("mlp_hyper_connection.block_inject_weight.weight", impl_->bf_ffn_inject, (size_t)HC * H * 2) ||
            !up("hyper_connection_mixer.input_mix_weight_down.weight", impl_->bf_head_down, (size_t)LR * H * 2) ||
            !up("hyper_connection_mixer.input_mix_weight_up.weight", impl_->bf_head_up, (size_t)H * LR * 2) ||
            !up("mlp.gate.weight", impl_->bf_router, (size_t)NE * N * 2) ||
            !up("mlp.shared_expert_gate.weight", impl_->bf_shexp_gate, (size_t)N * 2))
            return false;
        // The Q8_0 projections: verbatim GGUF-block Q8_0.
        if (!up("fc_embedding.weight", impl_->w_fc_emb, (size_t)N * N * 34 / 32) ||
            !up("fc_hidden.weight", impl_->w_fc_hidden, (size_t)N * N * 34 / 32) ||
            !up("self_attn.q_proj.weight", impl_->w_lin[0], (size_t)(2 * NH * HD) * N * 34 / 32) ||
            !up("self_attn.k_proj.weight", impl_->w_lin[1], (size_t)(NKV * HD) * N * 34 / 32) ||
            !up("self_attn.v_proj.weight", impl_->w_lin[2], (size_t)(NKV * HD) * N * 34 / 32) ||
            !up("self_attn.o_proj.weight", impl_->w_lin[3], (size_t)N * (NH * HD) * 34 / 32) ||
            !up("mlp.shared_expert.gate_proj.weight", impl_->w_lin[4], (size_t)FF * N * 34 / 32) ||
            !up("mlp.shared_expert.up_proj.weight", impl_->w_lin[5], (size_t)FF * N * 34 / 32) ||
            !up("mlp.shared_expert.down_proj.weight", impl_->w_lin[6], (size_t)N * FF * 34 / 32))
            return false;
        for (int i = 0; i < 7; ++i) impl_->w_lin_type[i] = kGGTQ8_0;
        impl_->w_fc_type = kGGTQ8_0;
        impl_->shn.gate_type = impl_->shn.up_type = impl_->shn.down_type = kGGTQ8_0;
        impl_->shn.gate_data = impl_->w_lin[4];
        impl_->shn.up_data = impl_->w_lin[5];
        impl_->shn.down_data = impl_->w_lin[6];
    }

    // (The shared expert's Q8_1 scratch is PER-STREAM - st.xq_sh in mtp_stream_alloc - because the
    // kernel writes it on every call and streams run concurrently; mtp_rest hands a local copy of
    // shn with that pointer set.  Backend 1 additionally passes its pre-quantized mixed_ as
    // x_q8_1_ready, so the scratch is only written on backend 2's path.)

    // ---- the identity page table (page_size 1: logical cell == physical slot).
    {
        std::vector<int32_t> pt((size_t)kMtpKvCap);
        for (int64_t i = 0; i < kMtpKvCap; ++i) pt[(size_t)i] = (int32_t)i;
        impl_->page_table = impl_->dev.take((size_t)kMtpKvCap * 4, err);
        if (!impl_->page_table) return false;
        if (cudaMemcpy(impl_->page_table, pt.data(), (size_t)kMtpKvCap * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = cuda_err("mtp: page table upload");
            return false;
        }
    }

    // ---- the derived-geometry boot prints (addendum 4a/4b).
    std::fprintf(stderr,
                 "[mtp_adapter] backend=%s  %sgeometry: N=%lld FF=%lld NE=%lld K=%lld HC=%lld hc_lr=%lld "
                 "HD=%lld NH=%lld NKV=%lld n_rot=%lld H=%lld\n",
                 flash_next ? "flash-next-rt" : "direct-gguf",
                 flash_next ? "" : (impl_->prefix + " (MTP layer; prefix = blk.<block_count-1>).").c_str(),
                 (long long)N, (long long)FF, (long long)NE, (long long)gg.k_expert, (long long)HC, (long long)LR,
                 (long long)HD, (long long)NH, (long long)NKV, (long long)gg.n_rot, (long long)H);
    {
        const std::vector<MtpNameMapRow> map = mtp_name_map(g, impl_->flash_next ? "" : impl_->prefix);
        std::fprintf(stderr, "[mtp_adapter] name map (%zu rows: source -> dense rows x cols kind):\n", map.size());
        for (const auto& r : map) {
            if (r.dense.empty())
                std::fprintf(stderr, "[mtp_adapter]   %s -> (blob: %s, %lld x %lld)\n", r.source.c_str(),
                             r.part.c_str(), (long long)r.rows, (long long)r.cols);
            else
                std::fprintf(stderr, "[mtp_adapter]   %s -> %s  %lld x %lld  %s%s\n", r.source.c_str(),
                             r.dense.c_str(), (long long)r.rows, (long long)r.cols, r.kind.c_str(),
                             r.part.empty() ? "" : ("  [part " + r.part + "]").c_str());
        }
    }

    open_ = true;
    return true;
}

// ------------------------------------------------------------------ the lifecycle

namespace {

// The per-stream device allocations, built IN PLACE into the map's StreamState: the state owns device
// memory with a freeing destructor and no move semantics of its own, so a failed bind erases the
// partial entry (its destructor frees whatever was allocated) instead of moving one out of a local.
bool mtp_stream_alloc(MtpAdapter::Impl& im, MtpAdapter::Impl::StreamState& st, std::string& err) {
    const MtpGeometry& g = im.geo;
    const int64_t N = g.n_embd, FF = g.n_ff, NE = g.n_expert, K = g.k_expert, HC = g.hc;
    const int64_t NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t HCN = HC * N;
    auto& a = st.arena;
    auto take = [&](size_t n, void** dst) {
        *dst = a.take(n, err);
        return *dst != nullptr;
    };
    const int cap_cols = kMtpMaxFront;
    if (!take((size_t)kMtpMaxFront * 4, (void**)&st.tok_dev)) return false;
    if (!take(2 * 4, (void**)&st.row_dev)) return false;
    if (!take((size_t)kMtpMaxDrafts * 4, (void**)&st.out_ids_dev)) return false;
    if (!take((size_t)kMtpMaxDrafts * 4, (void**)&st.probs_dev)) return false;
    if (!take((size_t)v2k::kTopkBlocksPerRow * v2k::kTopk * 4, (void**)&st.topk_scratch_val)) return false;
    if (!take((size_t)v2k::kTopkBlocksPerRow * v2k::kTopk * 4, (void**)&st.topk_scratch_id)) return false;
    if (!take((size_t)kMtpMaxFront * HCN * 4, (void**)&st.Rin)) return false;
    if (!take((size_t)kMtpMaxFront * HCN * 4, (void**)&st.R0)) return false;
    if (!take((size_t)kMtpMaxFront * N * 4, (void**)&st.emb)) return false;
    if (!take((size_t)kMtpMaxFront * N * 4, (void**)&st.en)) return false;
    if (!take((size_t)kMtpMaxFront * N * 4, (void**)&st.e2)) return false;
    if (!take((size_t)kMtpMaxFront * HCN * 4, (void**)&st.hn)) return false;
    if (!take((size_t)kMtpMaxFront * HCN * 4, (void**)&st.h2)) return false;
    if (!take((size_t)kMtpMaxFront * N * 4, (void**)&st.mixed)) return false;
    if (!take((size_t)kMtpMaxFront * HC * 4, (void**)&st.inj)) return false;
    if (!take((size_t)kMtpMaxFront * HC * 4, (void**)&st.inject2)) return false;
    if (!take((size_t)N * 4, (void**)&st.sample)) return false;
    if (!take((size_t)HC * 4, (void**)&st.dummy_inj)) return false;
    if (!take((size_t)kMtpMaxFront * NKV * HD * 4, (void**)&st.kcur)) return false;
    if (!take((size_t)kMtpMaxFront * NKV * HD * 4, (void**)&st.vcur)) return false;
    if (!take((size_t)(NH * 2 * HD) * 4, (void**)&st.qfull)) return false;
    if (!take((size_t)(NH * HD) * 4, (void**)&st.qcur)) return false;
    if (!take((size_t)(NH * HD) * 4, (void**)&st.attn)) return false;
    if (!take((size_t)(NH * HD) * 4, (void**)&st.attn32)) return false;
    if (!take((size_t)N * 4, (void**)&st.bo)) return false;
    if (!take((size_t)N * 4, (void**)&st.y)) return false;
    if (!take((size_t)NE * 4, (void**)&st.logits)) return false;
    if (!take((size_t)im.vocab * 4, (void**)&st.head_logits)) return false;
    if (!take((size_t)K * N * 4, (void**)&st.parts)) return false;
    if (!take((size_t)FF * 4, (void**)&st.sh_gate)) return false;
    if (!take((size_t)FF * 4, (void**)&st.sh_up)) return false;
    if (!take(4, (void**)&st.sh_g)) return false;
    if (!take((size_t)N * 4, (void**)&st.sh_out)) return false;
    if (!take((size_t)N * 2, (void**)&st.xbf)) return false;
    if (!take((size_t)K * 4, (void**)&st.ids)) return false;
    if (!take((size_t)K * 4, (void**)&st.w)) return false;
    if (!take((size_t)kMtpMaxFront * K * 8, (void**)&st.grp_ptr)) return false;
    if (!take(((size_t)kMtpMaxFront * K + 1) * 4, (void**)&st.grp_start)) return false;
    if (!take(4 * 4, (void**)&st.grp_counts)) return false;
    if (!take((size_t)kMtpMaxFront * K * 4, (void**)&st.ent_dst)) return false;
    if (!take((size_t)kMtpMaxFront * K * 4, (void**)&st.ent_tok)) return false;
    if (!take((size_t)kMtpMaxFront * (N / 32) * 34, (void**)&st.hit_xq)) return false;
    if (!take((size_t)kMtpMaxFront * (N / 32) * 4, (void**)&st.hit_xs)) return false;
    if (!take(strata::kernels::moe_hit_grouped_scratch_bytes((int64_t)kMtpMaxFront * K, N, FF),
              (void**)&st.hit_scratch))
        return false;
    if (!take(strata::kernels::native_expert_scratch_bytes((int64_t)kMtpMaxFront * K, FF), (void**)&st.exp_scratch))
        return false;
    if (!take(strata::kernels::native_q8_1_bytes((int)std::max(N, NH * HD), cap_cols), (void**)&st.xq)) return false;
    if (!take(strata::kernels::native_q8_1_bytes((int)N, 1), (void**)&st.xq81)) return false;
    if (!take(strata::kernels::native_q8_1_bytes((int)std::max(N, FF), 1), (void**)&st.xq_sh)) return false;
    if (!take((uint64_t)strata::kernels::qsa_decode_attn_scratch_floats(kMtpAttnWindow, im.qs) * 4,
              (void**)&st.attn_scratch))
        return false;
    if (!take(strata::kernels::argmax_rows_scratch_bytes(1), (void**)&st.arg_scratch)) return false;
    if (!take(strata::kernels::row_top_prob_scratch_bytes(1), (void**)&st.top_scratch)) return false;
    // Both scratch buffers contract "zero before the first launch" (verify_kernels.hpp L188/L193);
    // cudaMalloc does not guarantee zeros, so the bind zeroes them once - each launch leaves them
    // zeroed for the next.
    if (cudaMemset(st.arg_scratch, 0, strata::kernels::argmax_rows_scratch_bytes(1)) != cudaSuccess ||
        cudaMemset(st.top_scratch, 0, strata::kernels::row_top_prob_scratch_bytes(1)) != cudaSuccess) {
        err = cuda_err("mtp: head-ops scratch zeroing");
        return false;
    }
    const size_t gr_bytes = strata::kernels::gr_workspace_bytes(im.gs);
    st.gr_base = a.take(gr_bytes, err);
    if (!st.gr_base) return false;
    strata::kernels::gr_workspace_init(im.gs, st.gr_base, st.grws);
    if (!take((size_t)kMtpAttnWindow * N * 4, (void**)&st.pre_taps)) return false;
    if (cudaMalloc(&st.k_pool, (size_t)kMtpKvCap * NKV * HD * 2) != cudaSuccess) {
        err = cuda_err("mtp: K/V ring (K pool)");
        return false;
    }
    if (cudaMalloc(&st.v_pool, (size_t)kMtpKvCap * NKV * HD * 2) != cudaSuccess) {
        err = cuda_err("mtp: K/V ring (V pool)");
        return false;
    }
    st.vram = a.bytes + (size_t)kMtpKvCap * NKV * HD * 4;
    auto mk = [&](void** p, size_t n) {
        return cudaHostAlloc(p, n, cudaHostAllocMapped) == cudaSuccess;
    };
    if (!mk((void**)&st.h_tok, (size_t)kMtpMaxFront * 4) ||
        !mk((void**)&st.h_step, (size_t)kMtpStagedRows * 4 * 4) ||
        !mk((void**)&st.h_pos, (size_t)kMtpStagedRows * NH * 4) ||
        !mk((void**)&st.h_step_attn, (size_t)kMtpMaxDrafts * 4 * 4) ||
        !mk((void**)&st.h_ids_attn, (size_t)kMtpMaxDrafts * kMtpAttnWindow * 4) ||
        !mk((void**)&st.h_out, (size_t)kMtpMaxDrafts * 4) ||
        !mk((void**)&st.h_prob, (size_t)kMtpMaxDrafts * 4) ||
        !mk((void**)&st.h_topk_val, (size_t)v2k::kTopk * 4) ||
        !mk((void**)&st.h_topk_id, (size_t)v2k::kTopk * 4) ||
        !mk((void**)&st.h_pick_stage, 4)) {
        err = "mtp: the mapped staging allocation failed";
        return false;
    }
    if (cudaHostGetDevicePointer((void**)&st.d_topk_val, st.h_topk_val, 0) != cudaSuccess ||
        cudaHostGetDevicePointer((void**)&st.d_topk_id, st.h_topk_id, 0) != cudaSuccess) {
        err = cuda_err("mtp: mapped topk device pointer");
        return false;
    }
    return true;
}

}  // namespace

bool MtpAdapter::bind_stream(int64_t stream_id, std::string& err) {
    // The dflash2 law: the telemetry prior is emplaced on bind (a re-bind keeps a live stream's EWMA).
    // The GPU state needs open() (the geometry); without it the telemetry alone still works.
    impl_->streams.try_emplace(stream_id, kMissEwmaPrior);
    if (!open_) return true;
    if (impl_->states.count(stream_id)) return true;
    if (!mtp_stream_alloc(*impl_, impl_->states[stream_id], err)) {
        impl_->states.erase(stream_id);  // the destructor frees the partial allocation
        return false;
    }
    return true;
}

void MtpAdapter::unbind_stream(int64_t stream_id) {
    impl_->streams.erase(stream_id);
    impl_->states.erase(stream_id);
}

// v0.3.5 V1.5 (interleaved M-RoPE hooks): the drafter half of the shift handoff.  After a vision prefill the
// serve lane sets the same accumulated shift on CompositionHook (which the bulk pass leaves on the stream
// context) and here; HybridDrafterAdapter forwards it to both members.  The value only ever reads into the
// h_pos staging (rotary = cell + mrope_delta, mtp_adapter.cpp's seed-ring and window-feed lines): the ring's
// cells, the transcript and the step rows keep naming KV cells, and a stream that was never bound - or an
// adapter that never sees a vision feed, delta 0 - stays on the shipped line for line.  An unbound stream is
// a deliberate no-op: the adapter has no state to carry the shift, and bind_stream hands it a fresh 0.
void MtpAdapter::set_stream_mrope_delta(int64_t stream_id, int64_t delta) {
    auto it = impl_->states.find(stream_id);
    if (it != impl_->states.end()) it->second.mrope_delta = delta;
}

// The dflash2 invalidate law (Dflash2Adapter::invalidate_stream -> Dflash2Drafter::invalidate_ring):
// a multi-stream window interrupting a single-stream draft lineage makes the bound streams' ring rows
// stale.  serve flips the draft mode through invalidate_all() (hydragen_serve.cpp) and cannot reset
// the adapter's per-stream ring itself, so without these overrides a stream keeps a stale ring_last
// and ring_advance refuses its next feed ("gap: cells were never fed").  Reset the ring's bookkeeping
// AND the transcript together (the shared mtp_reset_stream_context) so the next feed re-seeds the
// ring from empty, and count the invalidation in the census.
void MtpAdapter::invalidate_stream(int64_t stream_id) {
    if (!open_) return;
    auto it = impl_->states.find(stream_id);
    if (it != impl_->states.end()) {
        auto& st = it->second;
        mtp_reset_stream_context(st.ring_last, st.ring_valid, st.pre_base, st.pre_last, st.feed_dirty,
                                 st.transcript);
        st.mrope_delta = 0;  // v0.3.5 V1.5: the re-seeded ring restarts the stream's cells at 0, and the old
                             // prompt's rotary shift goes with them (the caller re-sets it after the new
                             // prompt's prefill - the same law as CompositionHook's load_state reset).
        for (int j = 0; j < kMtpMaxDrafts; ++j) st.step_dists[j].count = 0;
    }
    impl_->ring_invalidations += 1;
}

void MtpAdapter::invalidate_all() {
    if (!open_) return;
    for (auto& kv : impl_->states) {
        auto& st = kv.second;
        mtp_reset_stream_context(st.ring_last, st.ring_valid, st.pre_base, st.pre_last, st.feed_dirty,
                                 st.transcript);
        st.mrope_delta = 0;  // v0.3.5 V1.5: same re-seed reset as in invalidate_stream
        for (int j = 0; j < kMtpMaxDrafts; ++j) st.step_dists[j].count = 0;
    }
    impl_->ring_invalidations += 1;
}

// §v0.3.3 Stage A 3b (ruling iii): the miss-EWMA fold.  pool_ms_per_row stays engine-level telemetry
// (serve keeps that EWMA and the census readout), so the adapter stores only the per-stream miss rate.
// It works with no pack opened: an unbound stream simply has no entry (the cold prior reads).
void MtpAdapter::note_window_telemetry(int64_t stream_id, double miss_rate, double) {
    auto it = impl_->streams.find(stream_id);
    if (it == impl_->streams.end()) return;
    it->second = miss_rate_ewma_step(it->second, miss_rate);
}

double MtpAdapter::stream_miss_ewma(int64_t stream_id) const {
    auto it = impl_->streams.find(stream_id);
    return it == impl_->streams.end() ? kMissEwmaPrior : it->second;
}

// begin_turn: the transcript-keyed LCP adoption.  The MTP layer's context IS the KV ring plus the
// transcript; when the new prompt shares a prefix with the stored transcript the ring stays valid over
// it (adopted), and when it shares none the transcript and the ring's content are both stale - reset.
bool MtpAdapter::begin_turn(int64_t stream_id, const int32_t* prompt_tokens, int64_t n_tokens, int ring) {
    (void)ring;
    if (!open_) return false;
    auto it = impl_->states.find(stream_id);
    if (it == impl_->states.end() || !prompt_tokens || n_tokens <= 0) return false;
    auto& st = it->second;
    int64_t lcp = 0;
    const int64_t m = (int64_t)std::min<size_t>((size_t)n_tokens, st.transcript.size());
    while (lcp < m && prompt_tokens[(size_t)lcp] == st.transcript[(size_t)lcp]) ++lcp;
    if (lcp > 0) {
        if (st.ring_last >= lcp) {
            const int64_t ring_lo = st.ring_last - st.ring_valid + 1;
            if (lcp - 1 < ring_lo) {
                mtp_reset_stream_context(st.ring_last, st.ring_valid, st.pre_base, st.pre_last, st.feed_dirty,
                                         st.transcript);
                st.mrope_delta = 0;  // v0.3.5 V1.5: the transcript is replaced whole, so the stream's cells
                                     // re-seed at 0 and the old prompt's rotary shift goes with the old transcript
                st.transcript.assign(prompt_tokens, prompt_tokens + n_tokens);
                impl_->turn_resets += 1;
                return false;
            }
            st.ring_last = lcp - 1;
            st.ring_valid = st.ring_last - ring_lo + 1;
            if (st.pre_last >= lcp) {
                if (st.pre_base >= lcp) {
                    st.pre_base = -1;
                    st.pre_last = -1;
                    st.feed_dirty = false;
                } else {
                    st.pre_last = lcp - 1;
                }
            }
        }
        st.transcript.resize((size_t)lcp);
        st.transcript.insert(st.transcript.end(), prompt_tokens + lcp, prompt_tokens + n_tokens);
        impl_->ring_adopts += 1;
        return true;
    }
    mtp_reset_stream_context(st.ring_last, st.ring_valid, st.pre_base, st.pre_last, st.feed_dirty, st.transcript);
    st.mrope_delta = 0;  // v0.3.5 V1.5: the no-shared-prefix reset re-seeds the stream's cells at 0
    st.transcript.assign(prompt_tokens, prompt_tokens + n_tokens);
    impl_->turn_resets += 1;
    return false;
}

namespace {

/// The tap feed's common body: the transcript update (last-write-wins), the tap staging into the
/// PERSISTENT ring (so several feeds between two draft_launches all land), and the census.  The copy
/// runs on `own_stream` and the function synchronises it (the pre-feed's host buffer is freed right
/// after the call returns; the window feed's device rows are live until the next window).
bool mtp_feed_taps(MtpAdapter::Impl& im, MtpAdapter::Impl::StreamState& st, const int32_t* token_ids,
                   int64_t n_tokens, int64_t pos0, const float* taps, bool device_taps, std::string& err) {
    const int64_t N = im.geo.n_embd;
    if (n_tokens > kMtpAttnWindow) {
        err = "mtp: a feed of " + std::to_string(n_tokens) + " rows exceeds the staging window (" +
              std::to_string(kMtpAttnWindow) + ")";
        return false;
    }
    st.transcript.resize((size_t)std::max<size_t>(st.transcript.size(), (size_t)(pos0 + n_tokens)), 0);
    if (token_ids)
        for (int64_t i = 0; i < n_tokens; ++i) st.transcript[(size_t)(pos0 + i)] = token_ids[i];
    if (taps) {
        // The rows land at their cell's ring slot (cell % kMtpAttnWindow), so the window feed (which
        // tiles the committed rows) and the cooldown feeds (single-row re-feeds) all survive until the
        // next draft_launch seeds them.  The destination wraps at most once, so it is one copy or two.
        const int64_t src = pos0;  // n_tokens <= cap: every fed row is staged
        const int64_t slot = src % kMtpAttnWindow;
        const cudaMemcpyKind kind = device_taps ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
        const float* base = taps;
        const size_t row = (size_t)N * 4;
        cudaError_t e;
        if (slot + n_tokens <= kMtpAttnWindow) {
            e = cudaMemcpyAsync((float*)st.pre_taps + (size_t)slot * N, base, (size_t)n_tokens * row, kind,
                                im.own_stream);
        } else {
            const int64_t hi = kMtpAttnWindow - slot;
            e = cudaMemcpyAsync((float*)st.pre_taps + (size_t)slot * N, base, (size_t)hi * row, kind, im.own_stream);
            if (e == cudaSuccess)
                e = cudaMemcpyAsync(st.pre_taps, base + (size_t)hi * N, (size_t)(n_tokens - hi) * row, kind,
                                    im.own_stream);
        }
        if (e != cudaSuccess) {
            err = cuda_err("mtp: tap feed");
            return false;
        }
        if (cudaStreamSynchronize(im.own_stream) != cudaSuccess) {
            err = cuda_err("mtp: tap feed sync");
            return false;
        }
        if (st.pre_last < 0)
            st.pre_base = src;
        else
            st.pre_base = std::min(st.pre_base, src);
        st.pre_last = std::max(st.pre_last, pos0 + n_tokens - 1);
        st.feed_dirty = true;
        im.ctx_rows += n_tokens;
    }
    return true;
}

}  // namespace

bool MtpAdapter::on_prefill_taps(int64_t stream_id, const int32_t* token_ids, int64_t n_tokens, int64_t pos0,
                                 const float* tap_rows, std::string& err, int ring) {
    (void)ring;
    if (!open_ || n_tokens <= 0) return true;
    auto it = impl_->states.find(stream_id);
    if (it == impl_->states.end()) return true;  // unbound: nothing to feed
    // The synchronous H2D: serve frees the host buffer right after this returns.
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = mtp_feed_taps(*impl_, it->second, token_ids, n_tokens, pos0, tap_rows, false, err);
    impl_->ms_ctx +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return ok;
}

bool MtpAdapter::on_window_context(int64_t stream_id, const void* dev_tap_rows, const int32_t* token_ids,
                                   int64_t n_tokens, int64_t pos0, std::string& err, int ring) {
    (void)ring;
    if (!open_ || n_tokens <= 0) return true;
    auto it = impl_->states.find(stream_id);
    if (it == impl_->states.end()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok =
        mtp_feed_taps(*impl_, it->second, token_ids, n_tokens, pos0, (const float*)dev_tap_rows, true, err);
    impl_->ms_ctx +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return ok;
}

// ------------------------------------------------------------------ the forward (the shipped order)

namespace {

/// The front pass for T cells (K/V only): the shipped record_front's order - gather, enorm, fc_embedding,
/// hnorm, fc_hidden in 8-row chunks, the residual add, the attention hc read, k/v, the K norm + rope,
/// and the ring append.  `step_st`/`pos_st` point at the cells' staged step records / rope positions.
bool mtp_front(MtpAdapter::Impl& im, MtpAdapter::Impl::StreamState& st, int T, const int32_t* step_st,
               const int32_t* pos_st, cudaStream_t cs, std::string& err) {
    // §v0.3.3 Stage B 4b (defect 2b): the blanket `using namespace strata::kernels;` that stood here is
    // replaced by the file-scope alias + explicit using-declarations at the top of namespace hydragen.
    const MtpGeometry& g = im.geo;
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    im.embed->gather_dev(st.tok_dev, T, st.emb, cs);
    native_qsa_rms_norm_weighted(st.emb, im.f32_enorm, st.en, (int)N, T, kMtpEps, cs);
    native_quantize_q8_1(st.en, st.xq, (int)N, T, cs);
    native_mmvq(im.w_fc_type, im.w_fc_emb, st.xq, st.e2, (int)N, (int)N, T, cs);
    // The WEIGHTED hnorm (shipping's hnorm_stream_ = false default: one RMS over the whole HC*N stack).
    native_qsa_rms_norm_weighted(st.Rin, im.f32_hnorm, st.hn, (int)(HC * N), T, kMtpEps, cs);
    for (int c0 = 0; c0 < T * HC; c0 += 8) {
        const int nc = (int)std::min<int64_t>(8, T * HC - c0);
        native_quantize_q8_1(st.hn + (size_t)c0 * N, st.xq, (int)N, nc, cs);
        native_mmvq(im.w_fc_type, im.w_fc_hidden, st.xq, st.h2 + (size_t)c0 * N, (int)N, (int)N, nc, cs);
    }
    add_streams_broadcast(st.h2, st.e2, st.R0, N, (int)HC, T, cs);
    // The attention hyper-connection: a READ (no write-back) - mixed feeds k/v, inject rides to the rest.
    for (int t = 0; t < T; ++t)
        gr_read(st.R0 + (size_t)t * HC * N, im.f32_attn_norm, im.bf_attn_down, im.bf_attn_up, im.bf_attn_inject,
                kMtpEps, im.gs, st.grws, st.mixed + (size_t)t * N, st.inj + (size_t)t * HC, cs);
    native_quantize_q8_1(st.mixed, st.xq, (int)N, T, cs);
    native_mmvq(im.w_lin_type[1], im.w_lin[1], st.xq, st.kcur, (int)N, (int)(NKV * HD), T, cs);
    native_mmvq(im.w_lin_type[2], im.w_lin[2], st.xq, st.vcur, (int)N, (int)(NKV * HD), T, cs);
    // The K norm + rope: fused over the one-token window when usable, else the pair.  Positions are the
    // ABSOLUTE cell (the staged NH copies), the rope im.rope.  No rope_neox fallback:
    // draft_launch has already refused a run without the native rope.
    // v0.3.5 Lane 1b (V1c): the M-RoPE table argument is now named as well, and here it is null.  A draft takes
    // its rotary from the positions the adapter staged in its own host block (st.h_pos); it stages no chunk
    // table, and with a null table the kernel resolves each staged position directly - the law 0.3.4 ran.
    const bool fuse = native_rope_enabled() && native_norm_rope_usable((int)HD, (int)g.n_rot);
    if (T == 1 && fuse) {
        native_qsa_rms_norm_rope(st.kcur, (int)HD, im.f32_k_norm, st.kcur, (int)NKV, (int)HD, (int)g.n_rot,
                                 kMtpEps, im.rope, pos_st, cs, nullptr);
    } else {
        native_qsa_rms_norm_weighted(st.kcur, im.f32_k_norm, st.kcur, (int)HD, (int)(T * NKV), kMtpEps, cs);
        for (int t = 0; t < T; ++t)
            native_rope_apply(st.kcur + (size_t)t * NKV * HD, st.kcur + (size_t)t * NKV * HD, (int)NKV, (int)HD,
                              (int)g.n_rot, im.rope, pos_st + (size_t)t * NH, cs, nullptr);
    }
    // The ring append: one step record per cell (kStepPos = the slot; the identity table + page_size 1
    // put the cell's K/V at slot*NKV*HD + h*HD).
    for (int t = 0; t < T; ++t)
        kv_append_step((uint16_t*)st.k_pool, (uint16_t*)st.v_pool, (const int32_t*)im.page_table,
                       step_st + (size_t)t * 4, st.kcur + (size_t)t * NKV * HD,
                       st.vcur + (size_t)t * NKV * HD, im.qs, cs);
    return true;
}

/// The full layer for row 0 (the shipped record_rest's order, T = 1): q + norm + rope, the window
/// attention over the ring, the gate, o, the MLP hc (the attention write folded in), the router, the
/// routed experts (the residency tier), the shared expert, the combine, the residual write, the head
/// mixer, the trunk head, and the pick + probability.  `pos_st` is the attended cell's rope positions;
/// `step_attn_st`/`ids_attn_st` its staged step record and window ids.
bool mtp_rest(MtpAdapter::Impl& im, MtpAdapter::Impl::StreamState& st, const int32_t* pos_st,
              const int32_t* step_attn_st, const int32_t* ids_attn_st, cudaStream_t cs, std::string& err,
              const DraftSampling* samp = nullptr, int step_idx = 0) {
    // §v0.3.3 Stage B 4b (defect 2b): the blanket `using namespace strata::kernels;` that stood here is
    // replaced by the file-scope alias + explicit using-declarations at the top of namespace hydragen.
    const MtpGeometry& g = im.geo;
    const int64_t N = g.n_embd, K = g.k_expert, NE = g.n_expert, NH = g.n_head, HD = g.head_dim;
    // ---- dense attention over the ring's window
    native_mmvq(im.w_lin_type[0], im.w_lin[0], st.xq, st.qfull, (int)N, (int)(NH * 2 * HD), 1, cs);
    // v0.3.5 Lane 1b (V1c): the Q side names its M-RoPE table as well, and it is null for the same reason as the
    // K side of mtp_front - the attended cell's rotary is what the adapter staged in pos_st (its own st.h_pos),
    // never a bulk chunk's table.
    const bool fuse = native_rope_enabled() && native_norm_rope_usable((int)HD, (int)g.n_rot);
    if (fuse) {
        native_qsa_rms_norm_rope(st.qfull, (int)(2 * HD), im.f32_q_norm, st.qcur, (int)NH, (int)HD, (int)g.n_rot,
                                 kMtpEps, im.rope, pos_st, cs, nullptr);
    } else {
        if (cudaMemcpy2DAsync(st.qcur, (size_t)HD * 4, st.qfull, (size_t)HD * 2 * 4, (size_t)HD * 4, (size_t)NH,
                              cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
            err = cuda_err("mtp: q split");
            return false;
        }
        native_qsa_rms_norm_weighted(st.qcur, im.f32_q_norm, st.qcur, (int)HD, (int)NH, kMtpEps, cs);
        native_rope_apply(st.qcur, st.qcur, (int)NH, (int)HD, (int)g.n_rot, im.rope, pos_st, cs, nullptr);
    }
    QsaAttnPools pools;
    pools.k_pool = (const uint16_t*)st.k_pool;
    pools.v_pool = (const uint16_t*)st.v_pool;
    pools.page_table = (const int32_t*)im.page_table;
    qsa_decode_attn_batch(st.qcur, pools, ids_attn_st, step_attn_st, kMtpAttnWindow, im.qs, st.attn_scratch,
                          st.attn, 1, cs);
    native_qsa_gate_apply(st.attn, st.qfull, st.attn32, (int)NH, (int)HD, cs);
    native_quantize_q8_1(st.attn32, st.xq, (int)(NH * HD), 1, cs);
    native_mmvq(im.w_lin_type[3], im.w_lin[3], st.xq, st.bo, (int)(NH * HD), (int)N, 1, cs);
    // ---- the MLP hyper-connection: the attention write folded in (gr_write), then the MLP read
    // (gr_read), which OVERWRITES mixed_ (the single buffer the router and the experts read).
    gr_write(st.R0, st.bo, st.inj, im.gs, st.R0, cs);
    gr_read(st.R0, im.f32_ffn_norm, im.bf_ffn_down, im.bf_ffn_up, im.bf_ffn_inject, kMtpEps, im.gs, st.grws,
            st.mixed, st.inject2, cs);
    // ---- MoE: the router, the routed experts (the residency tier), the shared expert, the combine
    bf16_gemv_fp32_mmvf(st.mixed, im.bf_router, st.logits, N, NE, cs);
    if (native_router_topk_supported((int)NE, (int)K))
        native_router_topk(st.logits, st.ids, st.w, (int)NE, (int)K, 1, cs);
    else
        router_top10(st.logits, 1, (int)NE, (int)K, st.ids, st.w, cs);
    moe_group_resident(st.ids, (int)K, (int)K, (const uint8_t*)im.experts_dev, (int64_t)im.expert_blob, st.grp_ptr,
                       st.grp_start, st.grp_counts, st.ent_dst, st.ent_tok, cs);
    if (im.flash_next) {
        quantize_q8_0_scaled(st.mixed, st.hit_xq, st.hit_xs, (int64_t)N, cs);
        moe_grouped_s2(st.grp_ptr, st.grp_start, st.grp_counts, st.ent_dst, st.ent_tok, K, K, st.hit_xq, st.hit_xs,
                       st.hit_scratch, st.parts, cs);
    } else {
        // The direct backend's activations are Q8_1 (the native grouped kernel's contract); the shared
        // expert reads the SAME pre-quantized image (x_q8_1_ready), so neither quantizes twice.
        native_quantize_q8_1(st.mixed, st.xq81, (int)N, 1, cs);
        native_expert_grouped(im.expert_layout, st.grp_ptr, st.grp_start, st.grp_counts, st.ent_dst, st.ent_tok, K,
                              K, st.xq81, st.exp_scratch, st.parts, cs);
    }
    const bool need_bf16_x = !shared_expert_native_bf16_enabled();
    if (need_bf16_x) f32_to_bf16_bulk(st.mixed, st.xbf, N, cs);
    // A LOCAL copy of the shared weights: the q8_1 scratch is per-stream (st.xq_sh) and the kernel
    // writes it on every call, so writing it into the Impl-wide shn would race across streams.
    strata::kernels::NativeSharedWeights shn = im.shn;
    shn.q8_1 = st.xq_sh;
    const void* xq_ready = im.flash_next ? nullptr : (const void*)st.xq81;
    shared_expert_multi(1, st.mixed, st.xbf, shn, (const uint16_t*)im.bf_shexp_gate, st.sh_gate, st.sh_up,
                        st.sh_g, st.sh_out, N, g.n_ff, cs, xq_ready, 0);
    moe_combine(st.parts, st.w, st.sh_out, st.y, N, K, cs);
    gr_write(st.R0, st.y, st.inject2, im.gs, st.R0, cs);
    // ---- the final mixer (no inject: the last mixer has no write-back to gate) and the trunk head
    gr_read(st.R0, im.f32_head_norm, im.bf_head_down, im.bf_head_up, nullptr, kMtpEps, im.gs, st.grws, st.sample,
            st.dummy_inj, cs);
    native_quantize_q8_1(st.sample, st.xq, (int)N, 1, cs);
    native_mmvq(im.head->type(), im.head->weights(), st.xq, st.head_logits, (int)N, (int)im.vocab, 1, cs);
    // The pick: at T <= 0 stay byte-identical to the shipped arm (argmax_rows where wanted, greedy sampler
    // elsewhere); at T > 0 extract top-64, cap the proposal support to 16 so DraftStepDist holds q losslessly,
    // sample from q with splitmix64 keyed by in.sampling.seed, and keep raw T=1.0 prob in st.probs_dev.
    if (samp == nullptr || !(samp->temperature > 0.0f)) {
        if (step_idx >= 0 && step_idx < kMtpMaxDrafts) st.step_dists[step_idx].count = 0;
        if (argmax_rows_wanted()) {
            argmax_rows(st.head_logits, 1, (int)im.vocab, st.arg_scratch, st.out_ids_dev, cs);
        } else {
            SamplerParams sp;
            sp.greedy = true;
            sp.temperature = 0.0f;
            sample_tokens(st.head_logits, 1, (int)im.vocab, nullptr, 0, sp, st.out_ids_dev, cs);
        }
    } else {
        if (!v2k::logits_topk64_rows(st.head_logits, 1, (int64_t)im.vocab, st.topk_scratch_val, st.topk_scratch_id,
                                     st.d_topk_val, st.d_topk_id, cs)) {
            err = "mtp: logits_topk64_rows failed";
            return false;
        }
        if (cudaStreamSynchronize(cs) != cudaSuccess) {
            err = cuda_err("mtp: topk64 sampling sync");
            return false;
        }
        int avail = 0;
        while (avail < 16 && st.h_topk_id[avail] >= 0) ++avail;
        int want = (samp->top_k > 0) ? std::min(samp->top_k, 16) : 16;
        want = std::min(want, avail);
        int32_t pick_tok = (avail > 0) ? st.h_topk_id[0] : 0;
        DraftStepDist& sd = st.step_dists[step_idx];
        sd.count = 0;
        if (want > 0) {
            double lg[16];
            for (int k = 0; k < want; ++k) lg[k] = (double)st.h_topk_val[k] / (double)samp->temperature;
            const double mx = lg[0];
            double sum = 0.0;
            for (int k = 0; k < want; ++k) sum += std::exp(lg[k] - mx);
            int keep = want;
            double cut = sum;
            if (samp->top_p > 0.0f && samp->top_p < 1.0f) {
                double acc = 0.0;
                const double thresh = (double)samp->top_p * sum;
                for (int k = 0; k < want; ++k) {
                    acc += std::exp(lg[k] - mx);
                    if (acc >= thresh) {
                        keep = k + 1;
                        cut = acc;
                        break;
                    }
                }
            }
            if (!(cut > 0.0) || !std::isfinite(cut)) {
                sd.count = 1;
                sd.tok[0] = st.h_topk_id[0];
                sd.q[0] = 1.0f;
                pick_tok = sd.tok[0];
            } else {
                sd.count = keep;
                for (int k = 0; k < keep; ++k) {
                    sd.tok[k] = st.h_topk_id[k];
                    sd.q[k] = (float)(std::exp(lg[k] - mx) / cut);
                }
                uint64_t s = samp->seed ^ ((uint64_t)(step_idx + 1) * 0x9e3779b97f4a7c15ULL);
                s += 0x9e3779b97f4a7c15ULL;
                s = (s ^ (s >> 30)) * 0xbf58476d1ce4e5b9ULL;
                s = (s ^ (s >> 27)) * 0x94d049bb133111ebULL;
                s = s ^ (s >> 31);
                const double u = (double)(s >> 11) * (1.0 / 9007199254740992.0);
                double cdf = 0.0;
                int pick_k = keep - 1;
                for (int k = 0; k < keep; ++k) {
                    cdf += (double)sd.q[k];
                    if (u < cdf) { pick_k = k; break; }
                }
                pick_tok = sd.tok[pick_k];
            }
        }
        *st.h_pick_stage = pick_tok;
        if (cudaMemcpyAsync(st.out_ids_dev, st.h_pick_stage, 4, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            err = cuda_err("mtp: sampled pick upload");
            return false;
        }
    }
    if (multi_block_head_ops())
        row_top_prob_split(st.head_logits, 1, (int)im.vocab, st.out_ids_dev, st.probs_dev, st.top_scratch, cs);
    else
        row_top_prob(st.head_logits, 1, (int)im.vocab, st.out_ids_dev, st.probs_dev, cs);
    return true;
}

}  // namespace

// ------------------------------------------------------------------ the round

bool MtpAdapter::draft_launch(int64_t stream_id, const DraftLaunchInput& in, std::string& err) {
    if (!open_) {
        err = "mtp: the adapter is not open";
        return false;
    }
    auto sit = impl_->states.find(stream_id);
    if (sit == impl_->states.end()) {
        err = "mtp: stream " + std::to_string(stream_id) + " is not bound";
        return false;
    }
    auto& st = sit->second;
    const MtpGeometry& g = impl_->geo;
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head;
    const int64_t HCN = HC * N;
    if (in.n_new < 1) {
        err = "mtp: draft_launch needs at least one committed row (n_new = " + std::to_string(in.n_new) + ")";
        return false;
    }
    if (in.n_new + 1 > kMtpMaxFront) {
        err = "mtp: n_new " + std::to_string(in.n_new) + " exceeds the front pass's ceiling (" +
              std::to_string(kMtpMaxFront - 1) + ")";
        return false;
    }
    if (!in.dev_tap_row) {
        err = "mtp: draft_launch needs the device tap rows (hidden-tap drafter)";
        return false;
    }
    if (!native_rope_enabled()) {
        err = "mtp: the native rope is not enabled; this adapter has no rope_neox fallback";
        return false;
    }
    cudaStream_t cs = in.device_stream ? (cudaStream_t)in.device_stream : impl_->own_stream;
    const auto t0 = std::chrono::steady_clock::now();

    const int64_t a = in.pos0;              // the first committed cell
    const int64_t P = a + in.n_new;         // the anchor cell (= the engine's r.pos)
    const int T = (int)in.n_new + 1;        // the committed rows + the anchor
    int max_steps = 0;
    if (impl_->unit_no_kernels) {
        max_steps = (int)std::min<int64_t>(
            kMtpMaxDrafts, in.max_draft > 0 ? in.max_draft : kMtpMaxDrafts);
    } else {
        const int mtp_cap = hg_mtp_max_steps_cap(impl_->residency == MtpExpertsResidency::Vram);
        const int cap_lim = (int) std::min<int64_t>(kMtpMaxDrafts, mtp_cap);
        max_steps = (int) std::min<int64_t>(
            cap_lim, in.max_draft > 0 ? in.max_draft : cap_lim);
    }
    const int n_chain = max_steps - 1;
    const int64_t W = P + n_chain;          // the last cell this launch writes

    // ---- the ring bookkeeping: writing cells [c0, c1] extends the ring's CONTIGUOUS valid range only
    // when the write is contiguous with what the ring holds; a gap refuses (fail-closed), and so does
    // a cell whose slot a full lap has recycled.  On an EMPTY ring the range starts at c0 - cells below
    // were never fed, and every window this adapter computes clamps to the range it holds (lo), so the
    // prompt tail may legitimately start past cell 0.  Then this launch's cells.
    auto ring_advance = [&](int64_t c0, int64_t c1) -> bool {
        if (c1 < c0) return true;
        if (st.ring_last < 0) {
            if (c1 - c0 + 1 > kMtpKvCap) return false;
            st.ring_valid = c1 - c0 + 1;
            st.ring_last = c1;
            return true;
        }
        if (c0 > st.ring_last + 1) return false;              // a gap: cells were never fed
        if (c0 <= st.ring_last - kMtpKvCap) return false;     // the slot was recycled: too old
        const int64_t new_hi = (int64_t)std::max<int64_t>(c1, st.ring_last + 1);
        const int64_t added = (int64_t)std::max<int64_t>(0, new_hi - (st.ring_last + 1));
        st.ring_valid = (int64_t)std::min<int64_t>(kMtpKvCap, st.ring_valid + added);
        st.ring_last = (int64_t)std::max<int64_t>(st.ring_last, c1);
        return true;
    };
    // ---- the seed: the staged feed's cells BELOW this round's first committed cell, when a feed landed
    // since the last round.  Only the cells contiguous with the ring are seeded; a staged range that
    // starts beyond the ring's reach is a true gap and refuses BY NAME (the ring-empty first draft is
    // exempt: its window clamps to the seeded range - the prompt tail may start past cell 0).  The
    // Rin rows are the staged taps at the cells' ring slots; the tokens come from the transcript, and
    // a cell the feeds never named a token for refuses BY NAME.
    if (st.feed_dirty) {
        const int64_t seed_prev_last = st.ring_last;
        const int64_t seed_prev_valid = st.ring_valid;
        auto restore_seed_ring = [&]() {
            st.ring_last = seed_prev_last;
            st.ring_valid = seed_prev_valid;
        };
        const int64_t s0 = std::max(st.pre_base, st.ring_last + 1);
        const int64_t s1 = std::min(st.pre_last, in.pos0 - 1);
        if (s0 <= s1) {
            if (st.ring_last >= 0 && st.pre_base > st.ring_last + 1) {
                err = "mtp: the staged tap feed does not continue the K/V ring (a gap below cell " +
                      std::to_string(st.ring_last + 1) + ")";
                return false;
            }
            if (!ring_advance(s0, s1)) {
                restore_seed_ring();
                err = "mtp: the staged tap feed does not continue the K/V ring (a gap or a recycled slot)";
                return false;
            }
            const int64_t lo = st.ring_last - st.ring_valid + 1;
            // Chunked at the staging ring's wrap as well as the front pass's ceiling, so every chunk's
            // Rin rows are contiguous in the staging buffer.
            for (int64_t c = s0; c <= s1;) {
                const int64_t chunk = std::min<int64_t>(
                    std::min((int64_t)kMtpMaxFront, s1 - c + 1), kMtpAttnWindow - (c % kMtpAttnWindow));
                const int nc = (int)chunk;
                for (int i = 0; i < nc; ++i) {
                    const int64_t cell = c + i;
                    if ((size_t)cell >= st.transcript.size()) {
                        restore_seed_ring();
                        err = "mtp: the token at cell " + std::to_string(cell) +
                              " was never fed (the transcript does not cover it)";
                        return false;
                    }
                    st.h_tok[i] = st.transcript[(size_t)cell];
                    st.h_step[(size_t)i * 4 + 0] = (int32_t)(cell % kMtpKvCap);
                    st.h_step[(size_t)i * 4 + 1] = (int32_t)std::min<int64_t>(cell - lo + 1, kMtpKvCap);
                    st.h_step[(size_t)i * 4 + 2] = 0;
                    st.h_step[(size_t)i * 4 + 3] = (int32_t)std::min<int64_t>(cell - lo + 1, kMtpAttnWindow);
                    // v0.3.5 V1.5: the staged RoPE positions rotate at the stream's M-RoPE shift (the h_step
                    // rows above keep naming cells; delta 0 is the shipped line for line).
                    for (int64_t h = 0; h < NH; ++h) st.h_pos[(size_t)i * NH + h] = (int32_t) (cell + st.mrope_delta);
                }
                if (cudaMemcpyAsync(st.tok_dev, st.h_tok, (size_t)nc * 4, cudaMemcpyHostToDevice, cs) !=
                    cudaSuccess) {
                    restore_seed_ring();
                    err = cuda_err("mtp: seed token staging");
                    return false;
                }
                broadcast_streams((const float*)st.pre_taps + (size_t)(c % kMtpAttnWindow) * N, st.Rin, N,
                                  (int)HC, nc, cs);
                if (!impl_->unit_no_kernels && !mtp_front(*impl_, st, nc, st.h_step, st.h_pos, cs, err)) {
                    restore_seed_ring();
                    return false;
                }
                c += chunk;
            }
        }
        st.feed_dirty = false;
    }

    // ---- the round's cells: the committed rows' tokens from the transcript (fail-closed when a cell
    // was never fed), the anchor's from in.anchor_token.
    for (int64_t t = 0; t < in.n_new; ++t) {
        const int64_t cell = a + t;
        if ((size_t)cell >= st.transcript.size()) {
            err = "mtp: the token at cell " + std::to_string(cell) + " was never fed (the transcript does not "
                  "cover it); feed it through on_window_context/on_prefill_taps";
            return false;
        }
        st.h_tok[t] = st.transcript[(size_t)cell];
    }
    st.h_tok[in.n_new] = in.anchor_token;
    if (st.transcript.size() < (size_t)(P + 1)) st.transcript.resize((size_t)(P + 1), 0);
    st.transcript[(size_t)P] = in.anchor_token;

    // Advance only the committed range [a .. P-1] permanently; advance the speculative range [P .. W]
    // temporarily for staging and kernel launch, then rewind to committed_last/committed_valid before
    // returning true (or restore prev_last/prev_valid on any early error return).
    const int64_t prev_last = st.ring_last;
    const int64_t prev_valid = st.ring_valid;
    auto restore_ring_err = [&]() {
        st.ring_last = prev_last;
        st.ring_valid = prev_valid;
    };
    if (!ring_advance(a, P - 1)) {
        restore_ring_err();
        err = "mtp: the round's cells do not continue the K/V ring (a gap or a recycled slot)";
        return false;
    }
    const int64_t committed_last = st.ring_last;
    const int64_t committed_valid = st.ring_valid;
    if (!ring_advance(P, W)) {
        restore_ring_err();
        err = "mtp: the round's cells do not continue the K/V ring (a gap or a recycled slot)";
        return false;
    }
    const int64_t lo = st.ring_last - st.ring_valid + 1;
    // The step/pos staging for every cell this launch writes (front cells [a, a+T), chain cells
    // [a+T, W]); the attention records for the attended cells (the anchor + the chain cells).
    for (int64_t c = a; c <= W; ++c) {
        const int row = (int)(c - a);
        st.h_step[(size_t)row * 4 + 0] = (int32_t)(c % kMtpKvCap);
        st.h_step[(size_t)row * 4 + 1] = (int32_t)std::min<int64_t>(c - lo + 1, kMtpKvCap);
        st.h_step[(size_t)row * 4 + 2] = 0;
        st.h_step[(size_t)row * 4 + 3] = (int32_t)std::min<int64_t>(c - lo + 1, kMtpAttnWindow);
        // v0.3.5 V1.5: same shift as the seed-ring staging above - rotary = cell + mrope_delta, delta 0 shipped
        for (int64_t h = 0; h < NH; ++h) st.h_pos[(size_t)row * NH + h] = (int32_t) (c + st.mrope_delta);
    }
    // The attention window per attended cell: the last min(valid, kMtpAttnWindow) cells, ids mod-normalized
    // onto the ring's slots (the shipped window_ids kernel writes linear indices - wrong for a ring).
    for (int i = 0; i < max_steps; ++i) {
        const int64_t c = P + i;
        const int64_t valid = c - lo + 1;
        const int64_t count = (int64_t)std::min<int64_t>(valid, kMtpAttnWindow);
        st.h_step_attn[(size_t)i * 4 + 0] = (int32_t)(c % kMtpKvCap);
        st.h_step_attn[(size_t)i * 4 + 1] = (int32_t)std::min<int64_t>(valid, kMtpKvCap);
        st.h_step_attn[(size_t)i * 4 + 2] = 0;
        st.h_step_attn[(size_t)i * 4 + 3] = (int32_t)count;
        for (int64_t j = 0; j < count; ++j)
            st.h_ids_attn[(size_t)i * kMtpAttnWindow + j] = (int32_t)(((c - count + 1 + j) % kMtpKvCap + kMtpKvCap) %
                                                                      kMtpKvCap);
    }
    // The row selector rides the H2D below: {anchor row, seed row}.  record_rest runs on front row
    // T-1 (the anchor); mtp_select seeds from row 0 (copy_row_to_first has moved the anchor's row to
    // the front by then), and the chain's argmax/sampler output always lands at ids[0].
    // H2D the round's small staging.
    if (cudaMemcpyAsync(st.tok_dev, st.h_tok, (size_t)T * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
        restore_ring_err();
        err = cuda_err("mtp: token staging");
        return false;
    }
    {
        int32_t row_host[2] = {(int32_t)(T - 1), 0};
        if (cudaMemcpyAsync(st.row_dev, row_host, 8, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            restore_ring_err();
            err = cuda_err("mtp: row staging");
            return false;
        }
    }
    if (impl_->unit_no_kernels) {
        st.pending_n = max_steps;
        impl_->rounds += 1;
        impl_->proposed += max_steps;
        st.ring_last = committed_last;
        st.ring_valid = committed_valid;
        return true;
    }
    // The front cells' Rin_: the tap broadcast (row t = dev_tap_row[t]; the anchor = the LAST committed
    // row's tap - the anchor's own tap is not in the feed, per the serve contract).
    broadcast_streams((const float*)in.dev_tap_row, st.Rin, N, (int)HC, (int)in.n_new, cs);
    broadcast_streams((const float*)in.dev_tap_row + (size_t)(in.n_new - 1) * N, st.Rin + (size_t)in.n_new * HCN,
                      N, (int)HC, 1, cs);

    // ---- the round: one front pass over the T cells, then the full layer at the anchor, then the chain.
    if (!mtp_front(*impl_, st, T, st.h_step, st.h_pos, cs, err)) {
        restore_ring_err();
        return false;
    }
    if (T > 1) {
        // The anchor's intermediates to row 0 (the shipped capture_round's copy + re-quantize).
        copy_row_to_first(st.row_dev, st.R0, HCN, st.inj, (int64_t)HC, st.mixed, N, cs);
        native_quantize_q8_1(st.mixed, st.xq, (int)N, 1, cs);
    }
    const DraftSampling* samp_ptr = (in.sampling.temperature > 0.0f) ? &in.sampling : nullptr;
    if (!mtp_rest(*impl_, st, st.h_pos + (size_t)(T - 1) * NH, st.h_step_attn, st.h_ids_attn, cs, err,
                  samp_ptr, 0)) {
        restore_ring_err();
        return false;
    }
    // Draft 0 to the mapped output + the chain's next input seeded from the anchor's final residual.
    mtp_select(st.R0, HCN, st.out_ids_dev, st.row_dev + 1, st.Rin, st.tok_dev, st.h_out, 0, cs, st.probs_dev,
               st.h_prob);
    for (int j = 1; j < max_steps; ++j) {
        const int row = (int)(T - 1 + j);  // the chain cell P+j's staging row
        if (!mtp_front(*impl_, st, 1, st.h_step + (size_t)row * 4, st.h_pos + (size_t)row * NH, cs, err)) {
            restore_ring_err();
            return false;
        }
        if (!mtp_rest(*impl_, st, st.h_pos + (size_t)row * NH, st.h_step_attn + (size_t)j * 4,
                      st.h_ids_attn + (size_t)j * kMtpAttnWindow, cs, err, samp_ptr, j)) {
            restore_ring_err();
            return false;
        }
        mtp_select(st.R0, HCN, st.out_ids_dev, st.row_dev + 1, st.Rin, st.tok_dev, st.h_out, j, cs, st.probs_dev,
                   st.h_prob);
    }
    for (int j = max_steps; j < kMtpMaxDrafts; ++j) st.step_dists[j].count = 0;
    if (cudaStreamSynchronize(cs) != cudaSuccess) {
        restore_ring_err();
        err = cuda_err("mtp: the draft chain");
        return false;
    }
    st.pending_n = max_steps;
    impl_->rounds += 1;
    impl_->proposed += max_steps;
    impl_->ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.ring_last = committed_last;
    st.ring_valid = committed_valid;
    return true;
}

int64_t MtpAdapter::draft_finish(int64_t stream_id, int32_t* out_ids, float* out_probs, int64_t out_cap,
                                 std::string& err) {
    auto it = impl_->states.find(stream_id);
    if (!open_ || it == impl_->states.end()) {
        err = "mtp: stream " + std::to_string(stream_id) + " is not bound";
        return -1;
    }
    auto& st = it->second;
    const int64_t n = (int64_t)std::min<int64_t>(st.pending_n, out_cap);
    for (int64_t j = 0; j < n; ++j) {
        out_ids[j] = st.h_out[j];
        if (out_probs) out_probs[j] = st.h_prob[j];
    }
    st.pending_n = 0;
    return n;
}

const DraftStepDist* MtpAdapter::step_dist(int64_t stream_id, int step) const {
    if (!open_ || step < 0 || step >= kMtpMaxDrafts) return nullptr;
    auto it = impl_->states.find(stream_id);
    if (it == impl_->states.end()) return nullptr;
    const DraftStepDist& d = it->second.step_dists[step];
    return d.count > 0 ? &d : nullptr;
}

// The rollback is bookkeeping only: the ring is keyed by absolute cell, the committed rows are re-fed
// by the next round's front pass (dev_tap_row names exactly them), and the rejected drafts' cells are
// overwritten as positions advance - every cell a window reads has been written since.
void MtpAdapter::on_commit_rollback(int64_t stream_id, int64_t proposed, int64_t accepted,
                                    const int32_t* committed_tokens, int64_t n_committed,
                                    int64_t pos_first_emitted, int ring) {
    (void)proposed; (void)ring;
    impl_->accepted += accepted;
    if (open_ && committed_tokens && n_committed > 0 && pos_first_emitted >= 0) {
        auto it = impl_->states.find(stream_id);
        if (it != impl_->states.end()) {
            auto& st = it->second;
            const size_t need = (size_t)(pos_first_emitted + n_committed);
            if (st.transcript.size() < need) st.transcript.resize(need, 0);
            for (int64_t i = 0; i < n_committed; ++i)
                st.transcript[(size_t)(pos_first_emitted + i)] = committed_tokens[i];
        }
    }
}

uint64_t MtpAdapter::vram_bytes() const {
    if (!open_) return 0;
    uint64_t b = impl_->dev.bytes;
    if (impl_->residency == MtpExpertsResidency::Vram) b += impl_->expert_bytes;
    for (const auto& [id, st] : impl_->states) b += st.vram;
    return b;
}

SpecCensus MtpAdapter::census() const {
    SpecCensus c;
    c.rounds = impl_->rounds;
    c.proposed = impl_->proposed;
    c.accepted = impl_->accepted;
    c.ring_adopts = impl_->ring_adopts;
    c.turn_resets = impl_->turn_resets;
    c.ring_invalidations = impl_->ring_invalidations;
    c.ctx_rows = impl_->ctx_rows;
    c.ms_draft = impl_->ms_draft;
    c.ms_ctx = impl_->ms_ctx;
    c.hidden_dim = open_ ? impl_->geo.n_embd : 0;
    c.vocab_head_active = false;
    return c;
}

// §v0.3.3 Stage B 4b: the resolved residency facts, read from the same Impl fields the boot residency
// banner prints (open() stores them at the decision: expert_bytes / free_at_decide /
// total_vram_mib_at_decide / residency / flash_next).  present stays false until open() succeeded.
MtpCensusFacts MtpAdapter::mtp_census() const {
    MtpCensusFacts f;
    if (!open_ || !impl_) return f;
    f.present = true;
    f.backend = impl_->flash_next ? "rt" : "gguf";
    f.residency = impl_->residency == MtpExpertsResidency::Vram ? "vram" : "host";
    f.total_vram_mib = impl_->total_vram_mib_at_decide;
    f.free_mib = (int64_t) (impl_->free_at_decide >> 20);
    f.experts_mib = (int64_t) (impl_->expert_bytes >> 20);
    return f;
}

void register_mtp_drafter() {
    DrafterRegistry::instance().register_drafter("mtp", []() { return std::make_unique<MtpAdapter>(); });
}

bool mtp_unit_get_stream_state(int64_t stream_id, int64_t& ring_last, int64_t& ring_valid, int64_t& pre_base,
                               int64_t& pre_last, bool& feed_dirty, std::vector<int32_t>& transcript) {
    MtpAdapter::Impl* im = unit_active_impl();
    if (!im) return false;
    auto it = im->states.find(stream_id);
    if (it == im->states.end()) return false;
    const auto& st = it->second;
    ring_last = st.ring_last;
    ring_valid = st.ring_valid;
    pre_base = st.pre_base;
    pre_last = st.pre_last;
    feed_dirty = st.feed_dirty;
    transcript = st.transcript;
    return true;
}

bool mtp_unit_set_ring_state(int64_t stream_id, int64_t ring_last, int64_t ring_valid, int64_t pre_base,
                             int64_t pre_last, bool feed_dirty) {
    MtpAdapter::Impl* im = unit_active_impl();
    if (!im) return false;
    auto it = im->states.find(stream_id);
    if (it == im->states.end()) return false;
    auto& st = it->second;
    st.ring_last = ring_last;
    st.ring_valid = ring_valid;
    st.pre_base = pre_base;
    st.pre_last = pre_last;
    st.feed_dirty = feed_dirty;
    return true;
}

}  // namespace hydragen