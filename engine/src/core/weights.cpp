// src/core/weights.cpp - the dense-weight loader.  See the header for the engine-vs-pack distinction.
#include "strata/core/weights.hpp"
#include <vector>
#include <cmath>

#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/platform/memory.hpp"

#include <cinttypes>
#include <cuda_runtime.h>

#include <chrono>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace strata::core {
namespace {

constexpr uint64_t CHUNK = 8ull << 20;   // 8 MiB of SOURCE per staging round

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct IndexRow {
    std::string name;
    int file = 0;
    WeightKind kind = WeightKind::Verbatim;
    uint64_t src_off = 0, src_bytes = 0, dst_off = 0, dst_bytes = 0;
    int64_t ne0 = 0, ne1 = 0;
    int code_bits = 0, code_bias = 0, group_elems = 0, codebook = 0, has_offset = 0;
    uint64_t codes_bytes = 0, scales_bytes = 0, offset_bytes = 0;
    int scales_fp16 = 0;
    int act_kind = 0;
    bool raw16 = false;   ///< plan v0.3 P6: already 16-bit in the file (kinds 4/5)
};

/// How a segment's bytes must be transformed on the way from the pack to the arena.
enum class Conv : int {
    Copy = 0,      ///< the bytes are already the engine form
    Bf16High = 1,  ///< f32 container holding a bf16 value: take the high 16 bits
    ToF16 = 2,     ///< f32 container holding an f16 value: a real round-to-nearest-even conversion
    WidenF16 = 3,  ///< fp16 bits to be held as f32: EXACT, and the reason this path exists at all
};

/// One contiguous run of a tensor's source span with a single destination range and one transform.
///
/// THE SEGMENT LIST IS WHY THIS LOADER CAN CHANGE WIDTHS PLANE BY PLANE.  A quantized tensor used to be one
/// verbatim span, which is only correct when every plane is already in engine form - and for 90 of the 303
/// quantized tensors the scale plane is fp16 in the pack and must be f32 in the arena.
struct Seg {
    uint64_t src_off = 0;   ///< relative to the row's src_off
    uint64_t src_bytes = 0;
    uint64_t dst_off = 0;   ///< relative to the row's dst_off
    uint64_t dst_bytes = 0;
    Conv conv = Conv::Copy;
};

const char* file_name(int id) {
    switch (id) {
        case 0: return "dense.bin";
        case 1: return "embd.bin";
        case 2: return "experts.bin";
        case 3: return "extra.bin";   // plan v0.3 P6: a native pack's float tensors that the base pack quantized
        default: return nullptr;
    }
}

/// UTF-16 path for CreateFile-free portability: the loader uses `std::fopen`, which on Windows takes an ANSI
/// path.  The pack lives beside the executable in practice, but a pack under a user directory with a
/// non-ASCII name would silently fail to open, so the caller gets the errno rather than a null pointer.
bool read_at(std::FILE* f, uint64_t off, void* dst, size_t n, std::string& err, const char* what) {
#if defined(_WIN32)
    if (_fseeki64(f, (long long) off, SEEK_SET) != 0) { err = std::string(what) + ": seek failed"; return false; }
#else
    if (fseeko(f, (off_t) off, SEEK_SET) != 0) { err = std::string(what) + ": seek failed"; return false; }
#endif
    if (std::fread(dst, 1, n, f) != n) { err = std::string(what) + ": short read"; return false; }
    return true;
}

// ---- M10-A2 (v0.3.0 direct GGUF loader): engine-form rules matching tools/iq_pack.py FORM ----

bool is_gguf_excluded_dense(const std::string& name, int64_t n_layers = -1) {
    if (name == "per_layer_token_embd.weight") return true;
    if (n_layers >= 0 && name.rfind("blk.", 0) == 0) {
        char* end = nullptr;
        const long long l = std::strtoll(name.c_str() + 4, &end, 10);
        if (end != name.c_str() + 4 && *end == '.' && l >= n_layers) return true;
    }
    if (name.size() > 12 &&
        (name.ends_with(".ffn_gate_exps.weight") ||
         name.ends_with(".ffn_up_exps.weight") ||
         name.ends_with(".ffn_down_exps.weight"))) {
        return true;
    }
    return false;
}

std::string strip_blk_prefix(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return name;
    size_t p = 4;
    while (p < name.size() && name[p] >= '0' && name[p] <= '9') ++p;
    if (p > 4 && p < name.size() && name[p] == '.') return name.substr(p + 1);
    return name;
}

// Desired engine WeightKind for a float GGUF tensor (types: 0=F32, 1=F16, 30=BF16).
WeightKind gguf_target_float_kind(const std::string& name, uint32_t gguf_type) {
    const std::string sfx = strip_blk_prefix(name);
    if (sfx == "ffn_gate_inp.weight" || sfx == "ffn_gate_inp_shexp.weight" ||
        sfx == "hc_attn_down.weight" || sfx == "hc_attn_up.weight" || sfx == "hc_attn_inject.weight" ||
        sfx == "hc_ffn_down.weight" || sfx == "hc_ffn_up.weight" || sfx == "hc_ffn_inject.weight" ||
        sfx == "output_hc_down.weight" || sfx == "output_hc_up.weight" ||
        sfx == "indexer.k_proj.weight" || sfx == "indexer.q_proj.weight" ||
        sfx == "ssm_alpha.weight" || sfx == "ssm_beta.weight" ||
        sfx == "ple_key.weight" || sfx == "ple_value.weight") {
        return WeightKind::Bf16InF32;
    }
    if (sfx == "ple_conv1d.weight") return WeightKind::F16InF32;
    if (sfx == "attn_q_norm.weight" || sfx == "attn_k_norm.weight" ||
        sfx == "hc_attn_norm.weight" || sfx == "hc_ffn_norm.weight" ||
        sfx == "output_hc_norm.weight" || sfx == "indexer.q_norm.weight" ||
        sfx == "indexer.k_norm.weight" || sfx == "ple_norm_conv.weight" ||
        sfx == "ple_norm_key.weight" || sfx == "ple_norm_query.weight" ||
        sfx == "ssm_a" || sfx == "ssm_conv1d.weight" || sfx == "ssm_dt.bias" ||
        sfx == "ssm_norm.weight" || sfx == "attn_norm.weight" ||
        sfx == "post_attention_norm.weight" || sfx == "output_norm.weight") {
        return WeightKind::F32;
    }
    if (gguf_type == 30) return WeightKind::Bf16InF32;
    if (gguf_type == 1) return WeightKind::F16InF32;
    return WeightKind::F32;
}

uint16_t bf16_rne_from_f32(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0) return (uint16_t) ((u >> 16) | 0x0040u);
    const uint32_t bias = 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) ((u + bias) >> 16);
}

bool is_gguf_float_type(uint32_t t) { return t == 0 || t == 1 || t == 30; }

bool can_dequant_gguf_type(uint32_t t) {
    switch (t) {
    case 0:   // F32
    case 1:   // F16
    case 30:  // BF16
    case 2:   // Q4_0
    case 6:   // Q5_0
    case 7:   // Q5_1
    case 8:   // Q8_0
    case 11:  // Q3_K
    case 12:  // Q4_K
    case 13:  // Q5_K
    case 14:  // Q6_K
    case 20:  // IQ4_NL
    case 23:  // IQ4_XS
    case 42:  // Q2_0
        return true;
    default:
        return false;
    }
}

uint64_t gguf_row_bytes(uint32_t type, int64_t ne0) {
    int be = 0, bb = 0;
    if (!strata::block_geometry(type, be, bb) || ne0 <= 0 || (ne0 % be) != 0) return 0;
    return (uint64_t) (ne0 / be) * (uint64_t) bb;
}

bool dequant_gguf_rows_to_f32(uint32_t type, const uint8_t* src, int64_t ne0, int64_t n_rows, float* dst,
                              std::string& err) {
    if (n_rows <= 0) return true;
    int be = 0, bb = 0;
    if (!strata::block_geometry(type, be, bb) || ne0 <= 0 || (ne0 % be) != 0) {
        err = "invalid block geometry for type " + std::to_string(type) + " ne0=" + std::to_string(ne0);
        return false;
    }
    const uint64_t elems = (uint64_t) ne0 * (uint64_t) n_rows;
    if (type == 0) { strata::dequantize_f32(src, dst, (int) elems); return true; }
    if (type == 1) { strata::dequantize_f16(src, dst, (int) elems); return true; }
    if (type == 30) { strata::dequantize_bf16(src, dst, (int) elems); return true; }
    const uint64_t n_blocks = elems / (uint64_t) be;
    for (uint64_t b = 0; b < n_blocks; ++b) {
        const uint8_t* sp = src + b * (uint64_t) bb;
        float* dp = dst + b * (uint64_t) be;
        switch (type) {
        case 2:  strata::dequantize_q4_0(sp, dp); break;
        case 6:  strata::dequantize_q5_0(sp, dp); break;
        case 7:  strata::dequantize_q5_1(sp, dp); break;
        case 8:  strata::dequantize_q8_0(sp, dp); break;
        case 11: strata::dequantize_q3_K(sp, dp); break;
        case 12: strata::dequantize_q4_K(sp, dp); break;
        case 13: strata::dequantize_q5_K(sp, dp); break;
        case 14: strata::dequantize_q6_K(sp, dp); break;
        case 20: strata::dequantize_iq4_nl(sp, dp); break;
        case 23: strata::dequantize_iq4_xs(sp, dp); break;
        case 42: strata::dequantize_q2_0(sp, dp); break;
        default:
            err = "unsupported quantized dense GGUF type " + std::to_string(type);
            return false;
        }
    }
    return true;
}

struct GgufSplitDims {
    int64_t conv_dim = 0;
    int64_t value_dim = 0;
    int64_t hc_lr = 0;
    int64_t hc = 0;
    int64_t ssm_v_heads = 0;
};

GgufSplitDims read_gguf_split_dims(const strata::GgufFile& meta) {
    GgufSplitDims d;
    const strata::MetaValue* av = meta.get("general.architecture");
    if (!av || av->s.empty()) return d;
    const std::string p = av->s + ".";
    auto num = [&](const char* key) -> int64_t {
        const strata::MetaValue* v = meta.get(p + key);
        return (v && v->is_num()) ? (int64_t) v->u : 0;
    };
    const int64_t ss = num("ssm.state_size");
    const int64_t sk = num("ssm.group_count");
    const int64_t sv = num("ssm.inner_size");
    d.ssm_v_heads = num("ssm.time_step_rank");
    d.value_dim = sv;
    if (ss > 0 && sk > 0 && sv > 0) d.conv_dim = 2 * ss * sk + sv;
    d.hc = num("hyper_connection.count");
    d.hc_lr = num("hyper_connection.low_rank");
    return d;
}

struct MergedSplit {
    std::string name0;
    std::string name1;
    int64_t rows0 = 0;
    int64_t rows1 = 0;
};

// Returns 0 if `t` is not a merged llama.cpp tensor (or separate tensors already exist),
// 1 if `t` splits cleanly into `out`, or -1 on dimension mismatch (with `err` set).
int classify_merged_tensor(const strata::GgufModel& gm, const strata::TensorInfo& t, const GgufSplitDims& d,
                           MergedSplit& out, std::string& err) {
    if (t.shape.size() != 2 || t.name.rfind("blk.", 0) != 0) return 0;
    size_t p = 4;
    while (p < t.name.size() && t.name[p] >= '0' && t.name[p] <= '9') ++p;
    if (p == 4 || p >= t.name.size() || t.name[p] != '.') return 0;
    const std::string pfx = t.name.substr(0, p + 1);
    const std::string sfx = t.name.substr(p + 1);

    if (sfx == "attn_qkv_gate.weight") {
        if (gm.find(pfx + "attn_qkv.weight") || gm.find(pfx + "attn_gate.weight")) return 0;
        if (d.conv_dim <= 0 || d.value_dim <= 0 || (uint64_t) (d.conv_dim + d.value_dim) != t.shape[1]) {
            err = "WeightTable: merged " + t.name + " ne1=" + std::to_string(t.shape[1]) +
                  " does not match conv_dim+value_dim=" + std::to_string(d.conv_dim + d.value_dim);
            return -1;
        }
        out = {pfx + "attn_qkv.weight", pfx + "attn_gate.weight", d.conv_dim, d.value_dim};
        return 1;
    }
    if (sfx == "hc_attn_down_inject.weight" || sfx == "hc_ffn_down_inject.weight") {
        const std::string base = (sfx[3] == 'a') ? "hc_attn_" : "hc_ffn_";
        if (gm.find(pfx + base + "down.weight") || gm.find(pfx + base + "inject.weight")) return 0;
        if (d.hc_lr <= 0 || d.hc <= 0 || (uint64_t) (d.hc_lr + d.hc) != t.shape[1]) {
            err = "WeightTable: merged " + t.name + " ne1=" + std::to_string(t.shape[1]) +
                  " does not match hc_lr+hc=" + std::to_string(d.hc_lr + d.hc);
            return -1;
        }
        out = {pfx + base + "down.weight", pfx + base + "inject.weight", d.hc_lr, d.hc};
        return 1;
    }
    if (sfx == "ssm_beta_alpha.weight") {
        if (gm.find(pfx + "ssm_beta.weight") || gm.find(pfx + "ssm_alpha.weight")) return 0;
        const int64_t vh = d.ssm_v_heads > 0 ? d.ssm_v_heads : ((t.shape[1] % 2 == 0) ? (int64_t) (t.shape[1] / 2) : 0);
        if (vh <= 0 || (uint64_t) (2 * vh) != t.shape[1]) {
            err = "WeightTable: merged " + t.name + " ne1=" + std::to_string(t.shape[1]) +
                  " does not match 2*ssm_v_heads=" + std::to_string(2 * vh);
            return -1;
        }
        out = {pfx + "ssm_beta.weight", pfx + "ssm_alpha.weight", vh, vh};
        return 1;
    }
    return 0;
}

uint64_t align256(uint64_t b) { return (b + 255ull) & ~255ull; }

}  // namespace

bool WeightTable::pool_bytes(const std::string& pack_dir, uint64_t& out, std::string& err,
                             const std::set<std::string>* skip) {
    const std::string path = pack_dir + "/index.txt";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    char line[1024];
    out = 0;
    uint64_t pool = 0, compact = 0;
    int align = 0;
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#') {
            unsigned long long p = 0;
            int a = 0, tensors = 0;
            if (std::sscanf(line, "# align %d pool %llu tensors %d", &a, &p, &tensors) == 3) { pool = p; align = a; }
            continue;
        }
        if (skip == nullptr) continue;
        char name[256] = {0};
        unsigned long long dst_bytes = 0, dummy = 0;
        int i1 = 0, i2 = 0;
        if (std::sscanf(line, "%255s %d %d %llu %llu %llu %llu", name, &i1, &i2, &dummy, &dummy, &dummy, &dst_bytes) != 7)
            continue;
        if (skip->count(name)) continue;
        const uint64_t a = align > 0 ? (uint64_t) align : 256;
        compact += (dst_bytes + a - 1) / a * a;
    }
    std::fclose(f);
    if (pool == 0) { err = "no '# align ... pool ...' header in " + path; return false; }
    out = skip ? compact : pool;
    return true;
}

bool WeightTable::pool_bytes_gguf(const std::vector<std::string>& shards, uint64_t& out, std::string& err,
                                  const std::set<std::string>* skip, int64_t n_layers) {
    out = 0;
    if (shards.empty()) { err = "WeightTable::pool_bytes_gguf: no GGUF shards provided"; return false; }
    try {
        strata::GgufModel gm(shards);
        const GgufSplitDims sd = read_gguf_split_dims(gm.shard(0));
        uint64_t total = 0;
        for (size_t s = 0; s < gm.size(); ++s) {
            for (const auto& t : gm.shard(s).tensors()) {
                if (is_gguf_excluded_dense(t.name, n_layers)) continue;
                if (skip && skip->count(t.name)) continue;
                if (!can_dequant_gguf_type(t.type)) continue;
                MergedSplit ms;
                const int mc = classify_merged_tensor(gm, t, sd, ms, err);
                if (mc < 0) return false;
                if (mc > 0) {
                    const uint64_t ne0 = t.shape[0];
                    const WeightKind wk0 = gguf_target_float_kind(ms.name0, t.type);
                    const WeightKind wk1 = gguf_target_float_kind(ms.name1, t.type);
                    total += align256(ne0 * (uint64_t) ms.rows0 * (wk0 == WeightKind::F32 ? 4ull : 2ull));
                    total += align256(ne0 * (uint64_t) ms.rows1 * (wk1 == WeightKind::F32 ? 4ull : 2ull));
                } else {
                    const WeightKind wk = gguf_target_float_kind(t.name, t.type);
                    const uint64_t elems = t.elements();
                    const uint64_t dst_bytes = elems * (wk == WeightKind::F32 ? 4ull : 2ull);
                    total += align256(dst_bytes);
                }
            }
        }
        out = total;
        return true;
    } catch (const std::exception& e) {
        err = std::string("WeightTable::pool_bytes_gguf: ") + e.what();
        return false;
    }
}

bool WeightTable::index_code_bits(const std::string& pack_dir, const std::string& name, int& code_bits,
                                  std::string& err) {
    const std::string path = pack_dir + "/index.txt";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    char line[1024];
    code_bits = -1;
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        char row[256] = {0};
        unsigned long long dummy = 0;
        long long ne = 0;
        int i1 = 0, i2 = 0, bits = 0;
        // the first ten fields of the row `load` parses: name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 code_bits
        if (std::sscanf(line, "%255s %d %d %llu %llu %llu %llu %lld %lld %d", row, &i1, &i2, &dummy, &dummy, &dummy,
                        &dummy, &ne, &ne, &bits) != 10)
            continue;
        if (name == row) { code_bits = bits; break; }
    }
    std::fclose(f);
    return true;
}

bool WeightTable::read_bf16_host(const std::string& name, std::vector<uint16_t>& out, std::string& err) const {
    const auto it = table_.find(name);
    if (it == table_.end()) { err = name + ": no such tensor"; return false; }
    const WeightRef& r = it->second;
    const char* fn = file_name(r.file_id);
    if (fn == nullptr || r.kind != WeightKind::Bf16InF32) { err = name + ": not a bf16 row of a pack file"; return false; }
    const uint64_t elems = (uint64_t) r.elements;
    const bool raw16 = r.src_bytes == elems * 2;
    if (!raw16 && r.src_bytes != elems * 4) { err = name + ": unexpected source size"; return false; }
    std::FILE* f = std::fopen((pack_dir_ + "/" + fn).c_str(), "rb");
    if (!f) { err = "cannot open " + pack_dir_ + "/" + fn; return false; }
    out.resize((size_t) elems);
    bool ok = true;
    if (raw16) {
        ok = read_at(f, r.src_off, out.data(), (size_t) (elems * 2), err, name.c_str());
    } else {
        std::vector<uint32_t> tmp((size_t) std::min<uint64_t>(elems, 1u << 22));
        for (uint64_t done = 0; ok && done < elems;) {
            const uint64_t n = std::min<uint64_t>(tmp.size(), elems - done);
            ok = read_at(f, r.src_off + done * 4, tmp.data(), (size_t) (n * 4), err, name.c_str());
            for (uint64_t i = 0; ok && i < n; ++i) out[(size_t) (done + i)] = (uint16_t) (tmp[(size_t) i] >> 16);
            done += n;
        }
    }
    std::fclose(f);
    return ok;
}

bool WeightTable::load(const std::string& pack_dir, void* arena_base, uint64_t arena_bytes, std::string& err,
                       const std::set<std::string>* skip) {
    const std::string path = pack_dir + "/index.txt";
    std::FILE* idx = std::fopen(path.c_str(), "rb");
    if (!idx) { err = "cannot open " + path + " (run tools/pack_index.py)"; return false; }

    uint64_t pool = 0;
    int align = 0;
    std::vector<IndexRow> rows;
    char line[1024];
    while (std::fgets(line, sizeof line, idx)) {
        if (line[0] == '#') {
            unsigned long long p = 0;
            int a = 0, t = 0;
            if (std::sscanf(line, "# align %d pool %llu tensors %d", &a, &p, &t) == 3) { pool = p; align = a; }
            continue;
        }
        IndexRow r;
        char name[256] = {0};
        int kind = 0;
        // The format is written by tools/pack_index.py and is space-separated with no quoting; a name with a
        // space in it would break the parse, which is why the parser REFUSES rather than taking what it got.
        const int n = std::sscanf(line,
                                  "%255s %d %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNd64 " %" SCNd64 " %d %d %d %d %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %d %d",
                                  name, &r.file, &kind, &r.src_off, &r.src_bytes, &r.dst_off, &r.dst_bytes,
                                  &r.ne0, &r.ne1, &r.code_bits, &r.code_bias, &r.group_elems, &r.codebook,
                                  &r.has_offset, &r.codes_bytes, &r.scales_bytes, &r.offset_bytes,
                                  &r.scales_fp16, &r.act_kind);
        if (n != 19) {
            // A malformed index line is a WRONG BYTE OFFSET waiting to happen, and a wrong offset decodes to
            // a plausible weight.  Refuse loudly instead of loading the rows that happened to parse.
            err = "index.txt: could not parse a row (" + std::to_string(n) + " of 19 fields)";
            std::fclose(idx);
            return false;
        }
        r.name = name;
        // plan v0.3 P6: a standalone native pack (tools/iq_pack.py) stores 16-bit floats as they are in the GGUF:
        // index kinds 4 (BF16) and 5 (F16) are copied and take the engine forms of kinds 1 and 3
        if (kind == 4 || kind == 5) {
            r.raw16 = true;
            kind = kind == 4 ? (int) WeightKind::Bf16InF32 : (int) WeightKind::F16InF32;
        }
        r.kind = (WeightKind) kind;
        rows.push_back(r);
    }
    std::fclose(idx);

    if (pool == 0 || rows.empty()) { err = "index.txt has no header or no rows"; return false; }
    // Plan v0.3 P1: a skip set compacts the arena.  Kept rows are re-placed in index order at the index's
    // alignment; skipped rows keep their metadata and get no bytes.
    std::vector<bool> skipped(rows.size(), false);
    if (skip != nullptr) {
        const uint64_t a = align > 0 ? (uint64_t) align : 256;
        uint64_t at = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (skip->count(rows[i].name)) { skipped[i] = true; continue; }
            rows[i].dst_off = at;
            at += (rows[i].dst_bytes + a - 1) / a * a;
        }
        pool = at;
    }
    if (arena_bytes < pool) {
        err = "arena is " + std::to_string(arena_bytes) + " B but the index needs " + std::to_string(pool);
        return false;
    }

    // Two pinned staging buffers, both reused.  Pinned because a 5 GB pageable upload spends its time in the
    // driver copying through a bounce buffer, and bounded by CHUNK rather than by the largest tensor.
    //
    // STAGE_OUT IS NOT OPTIONAL.  The first version of this loop converted the values straight into the
    // destination pointer - which is DEVICE memory - from host code.  A host write to a device address is
    // undefined behaviour, and on this driver it does not fault: it corrupts whatever the address maps to in
    // the host's own space, which is nothing at all, so the tensor would have loaded as the UNCONVERTED pack
    // bytes and every BF16 weight would have been read as 32-bit garbage.  Converted data goes to a host
    // buffer and crosses the bus once.
    //
    // STAGE_OUT IS TWICE STAGE_IN because a conversion can now GROW: widening an fp16 scale plane to f32
    // doubles it.  Sized at CHUNK it would have written 8 MiB past the end of a pinned allocation for every
    // one of the 90 widened tensors - a heap corruption that would have been blamed on whatever ran next.
    void* stage_in = nullptr;
    void* stage_out = nullptr;
    if (cudaHostAlloc(&stage_in, CHUNK, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&stage_out, CHUNK * 2, cudaHostAllocDefault) != cudaSuccess) {
        err = "cudaHostAlloc for the staging buffers failed";
        if (stage_in) cudaFreeHost(stage_in);
        if (stage_out) cudaFreeHost(stage_out);
        return false;
    }

    uint8_t* dst_base = (uint8_t*) arena_base;
    std::FILE* cur = nullptr;
    int cur_file = -1;
    table_.clear();
    report_ = LoadReport{};
    pack_dir_ = pack_dir;

    const double t_read0 = now_ms();
    double upload_ms = 0;
    for (size_t row_i = 0; row_i < rows.size(); ++row_i) {
        const IndexRow& r = rows[row_i];
        if (skipped[row_i]) {
            WeightRef wr;
            wr.data = nullptr;
            wr.resident = false;
            wr.bytes = r.dst_bytes;
            wr.ne0 = r.ne0;
            wr.ne1 = r.ne1;
            wr.elements = r.ne0 * (r.ne1 > 0 ? r.ne1 : 1);
            wr.kind = r.kind;
            wr.code_bits = r.code_bits;
            wr.code_bias = r.code_bias;
            wr.group_elems = r.group_elems;
            wr.codebook_iq4nl = r.codebook != 0;
            wr.has_offset = r.has_offset != 0;
            wr.codes_bytes = r.codes_bytes;
            wr.scales_bytes = r.scales_bytes;
            wr.offset_bytes = r.offset_bytes;
            wr.src_off = r.src_off;
            wr.src_bytes = r.src_bytes;
            wr.file_id = r.file;
            wr.scales_fp16 = r.scales_fp16 != 0;
            wr.act_kind = r.act_kind;
            table_[r.name] = wr;
            ++report_.tensors;
            continue;
        }
        if (r.code_bits != 0 && r.dst_bytes == 0) {
            // plan v0.3 P6: a native pack's row that carries a shape only - the GGUF form must serve it
            err = r.name + ": this pack holds the tensor only in its GGUF form (run with --native SHARD1)";
            cudaFreeHost(stage_in); cudaFreeHost(stage_out);
            return false;
        }
        if (r.file != cur_file) {
            if (cur) std::fclose(cur);
            const char* fn = file_name(r.file);
            const std::string p = pack_dir + "/" + (fn ? fn : "?");
            cur = std::fopen(p.c_str(), "rb");
            if (!cur) { err = "cannot open " + p; cudaFreeHost(stage_in); cudaFreeHost(stage_out); return false; }
            cur_file = r.file;
#if !defined(_WIN32)
            // ask for this file's remaining rows up front so their reads overlap
            for (size_t j = row_i; j < rows.size(); ++j)
                if (rows[j].file == r.file && !skipped[j])
                    strata::platform::advise_willneed(fileno(cur), rows[j].src_off, rows[j].src_bytes);
#endif
        }

        // ---- the segment list: what this tensor's bytes are, plane by plane, in both forms
        Seg segs[3];
        int n_segs = 0;
        bool bad = false;
        uint64_t sum_src = 0, sum_dst = 0;
        if (r.codes_bytes != 0) {
            // A quantized tensor: codes, then scales, then the optional offset plane, each contiguous in the
            // source span in that order (pack_index.py verifies the contiguity and refuses otherwise).
            segs[n_segs++] = Seg{0, r.codes_bytes, 0, r.codes_bytes, Conv::Copy};
            if (r.scales_bytes) {
                const uint64_t src_scale_bytes = r.scales_fp16 ? r.scales_bytes / 2 : r.scales_bytes;
                if (r.scales_fp16 && (r.scales_bytes % 2 || src_scale_bytes * 2 != r.scales_bytes)) {
                    err = r.name + ": an fp16 scale plane of an odd byte count";
                    bad = true;
                }
                segs[n_segs++] = Seg{r.codes_bytes, src_scale_bytes, r.codes_bytes, r.scales_bytes,
                                     r.scales_fp16 ? Conv::WidenF16 : Conv::Copy};
            }
            if (r.offset_bytes) {
                const uint64_t after = r.codes_bytes + (r.scales_fp16 ? r.scales_bytes / 2 : r.scales_bytes);
                segs[n_segs++] = Seg{after, r.offset_bytes, r.codes_bytes + r.scales_bytes, r.offset_bytes,
                                     Conv::Copy};
            }
        } else {
            // Everything else is one run whose transform is the row's kind.  The two promoted types shrink
            // 4 B/elem to 2; the rest are already the engine form.
            Conv c = Conv::Copy;
            if (r.raw16) c = Conv::Copy;
            else if (r.kind == WeightKind::Bf16InF32) c = Conv::Bf16High;
            else if (r.kind == WeightKind::F16InF32) c = Conv::ToF16;
            const uint64_t elems = (uint64_t) r.ne0 * (uint64_t) (r.ne1 > 0 ? r.ne1 : 1);
            if (c != Conv::Copy && (r.src_bytes != elems * 4 || r.dst_bytes != elems * 2)) {
                // A promoted type is 4 B/elem in and 2 B/elem out, and nothing else.  If those two numbers do
                // not say so, the shape and the byte counts disagree and the element count this loop would
                // use to walk the source is not the element count the pack wrote.
                char buf[320];
                std::snprintf(buf, sizeof buf,
                              "%s: a promoted tensor of %llu elements is %llu B in and %llu B out, not %llu/%llu",
                              r.name.c_str(), (unsigned long long) elems, (unsigned long long) r.src_bytes,
                              (unsigned long long) r.dst_bytes, (unsigned long long) (elems * 4),
                              (unsigned long long) (elems * 2));
                err = buf;
                bad = true;
            }
            segs[n_segs++] = Seg{0, r.src_bytes, 0, r.dst_bytes, c};
        }
        for (int i = 0; i < n_segs; ++i) { sum_src += segs[i].src_bytes; sum_dst += segs[i].dst_bytes; }
        // The segment list is this loop's own idea of the layout, and it is the ONLY thing standing between a
        // mis-sized plane and a wrong byte offset.  It is checked against both recorded totals, not trusted.
        if (!bad && (sum_src != r.src_bytes || sum_dst != r.dst_bytes)) {
            char buf[360];
            std::snprintf(buf, sizeof buf,
                          "%s: the segments cover %llu/%llu B but the index says %llu/%llu - the plane layout "
                          "this loader built is not the one the index describes",
                          r.name.c_str(), (unsigned long long) sum_src, (unsigned long long) sum_dst,
                          (unsigned long long) r.src_bytes, (unsigned long long) r.dst_bytes);
            err = buf;
            bad = true;
        }
        if (bad) { cudaFreeHost(stage_in); cudaFreeHost(stage_out); return false; }

        for (int si = 0; si < n_segs; ++si) {
            const Seg& s = segs[si];
            const bool widening = (s.conv == Conv::WidenF16);
            if (widening && (s.src_bytes & 1ull)) {
                err = r.name + ": an fp16 plane with an odd source byte count";
                cudaFreeHost(stage_in); cudaFreeHost(stage_out);
                return false;
            }
            uint64_t done = 0;
            while (done < s.src_bytes) {
                uint64_t n = std::min(CHUNK, s.src_bytes - done);
                // WIDENING NEVER SPLITS AN ELEMENT.  CHUNK is even, so a full chunk cannot, but the tail of a
                // plane whose length is odd would - and half an fp16 is a plausible-looking scale.
                if (widening && (n & 1ull)) {
                    if (n == 1) { err = r.name + ": an fp16 plane ending on a half element"; cudaFreeHost(stage_in); cudaFreeHost(stage_out); return false; }
                    n -= 1;
                }
                if (!read_at(cur, r.src_off + s.src_off + done, stage_in, (size_t) n, err, r.name.c_str())) {
                    cudaFreeHost(stage_in); cudaFreeHost(stage_out);
                    return false;
                }
                const uint8_t* src = (const uint8_t*) stage_in;
                const void* host_src = src;
                uint64_t out_bytes = n;
                uint64_t out_at = s.dst_off + done;

                switch (s.conv) {
                    case Conv::Copy:
                        break;
                    case Conv::Bf16High: {
                        // THE HIGH 16 BITS ARE THE BF16 ENCODING, exactly - not a rounding.  A bf16 value is
                        // the top half of its f32 image, and the pack promoted it without changing it, so
                        // this is a copy with a stride.
                        const uint64_t elems = n / 4;
                        out_bytes = elems * 2;
                        uint8_t* o = (uint8_t*) stage_out;
                        for (uint64_t i = 0; i < elems; ++i) {
                            uint32_t v;
                            std::memcpy(&v, src + i * 4, 4);
                            const uint16_t h = (uint16_t) (v >> 16);
                            std::memcpy(o + i * 2, &h, 2);
                        }
                        host_src = stage_out;
                        out_at = s.dst_off + done / 2;
                        break;
                    }
                    case Conv::ToF16: {
                        const uint64_t elems = n / 4;
                        out_bytes = elems * 2;
                        uint8_t* o = (uint8_t*) stage_out;
                        for (uint64_t i = 0; i < elems; ++i) {
                            float v;
                            std::memcpy(&v, src + i * 4, 4);
                            const uint16_t h = strata::kernels::f16_from_f32(v);
                            std::memcpy(o + i * 2, &h, 2);
                        }
                        host_src = stage_out;
                        out_at = s.dst_off + done / 2;
                        break;
                    }
                    case Conv::WidenF16: {
                        // fp16 bits -> f32.  EXACT: every fp16 value is an f32 value, including the
                        // subnormals, so this cannot change a single weight - which is why the engine may do
                        // it at all, and why doing it costs 10.88 MiB rather than a second kernel family.
                        const uint64_t elems = n / 2;
                        out_bytes = elems * 4;
                        float* o = (float*) stage_out;
                        for (uint64_t i = 0; i < elems; ++i) {
                            uint16_t h;
                            std::memcpy(&h, src + i * 2, 2);
                            o[i] = strata::kernels::f32_from_f16(h);
                        }
                        host_src = stage_out;
                        out_at = s.dst_off + done * 2;
                        break;
                    }
                }

                const double u0 = now_ms();
                if (cudaMemcpy(dst_base + r.dst_off + out_at, host_src, out_bytes, cudaMemcpyHostToDevice) !=
                    cudaSuccess) {
                    err = "cudaMemcpy failed for " + r.name;
                    cudaFreeHost(stage_in); cudaFreeHost(stage_out);
                    return false;
                }
                upload_ms += now_ms() - u0;
                done += n;
            }
        }

        WeightRef wr;
        wr.data = dst_base + r.dst_off;
        wr.bytes = r.dst_bytes;
        wr.ne0 = r.ne0;
        wr.ne1 = r.ne1;
        wr.elements = r.ne0 * (r.ne1 > 0 ? r.ne1 : 1);
        wr.kind = r.kind;
        wr.code_bits = r.code_bits;
        wr.code_bias = r.code_bias;
        wr.group_elems = r.group_elems;
        wr.codebook_iq4nl = r.codebook != 0;
        wr.has_offset = r.has_offset != 0;
        wr.codes_bytes = r.codes_bytes;
        wr.scales_bytes = r.scales_bytes;
        wr.offset_bytes = r.offset_bytes;
        wr.src_off = r.src_off;
        wr.src_bytes = r.src_bytes;
        wr.file_id = r.file;
        wr.scales_fp16 = r.scales_fp16 != 0;
        wr.act_kind = r.act_kind;
        table_[r.name] = wr;

        ++report_.tensors;
        if ((r.kind == WeightKind::Bf16InF32 || r.kind == WeightKind::F16InF32) && !r.raw16) {
            ++report_.re_rounded;
            report_.bytes_saved += r.src_bytes - r.dst_bytes;
        }
    }
    if (cur) std::fclose(cur);
    cudaFreeHost(stage_in);
    cudaFreeHost(stage_out);

    report_.arena_bytes = pool;
    report_.read_ms = now_ms() - t_read0 - upload_ms;
    report_.upload_ms = upload_ms;
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "cudaDeviceSynchronize after the load failed"; return false; }
    return true;
}

bool WeightTable::load_gguf(const std::vector<std::string>& shards, void* arena_base, uint64_t arena_bytes,
                            std::string& err, const std::set<std::string>* skip, int64_t n_layers) {
    if (shards.empty()) { err = "WeightTable::load_gguf: no GGUF shards provided"; return false; }
    try {
        strata::GgufModel gm(shards);
        const GgufSplitDims sd = read_gguf_split_dims(gm.shard(0));
        uint64_t need = 0;
        for (size_t s = 0; s < gm.size(); ++s) {
            for (const auto& t : gm.shard(s).tensors()) {
                if (is_gguf_excluded_dense(t.name, n_layers)) continue;
                if (!gm.in_bounds(t, s)) { err = "WeightTable::load_gguf: truncated tensor " + t.name; return false; }
                if (skip && skip->count(t.name)) continue;
                if (!can_dequant_gguf_type(t.type)) {
                    err = "WeightTable::load_gguf: quantized tensor " + t.name + " (" + t.type_name() +
                          ") is not in the native skip set and has no CPU dequantizer";
                    return false;
                }
                MergedSplit ms;
                const int mc = classify_merged_tensor(gm, t, sd, ms, err);
                if (mc < 0) return false;
                if (mc > 0) {
                    const uint64_t ne0 = t.shape[0];
                    if (gguf_row_bytes(t.type, (int64_t) ne0) == 0) {
                        err = "WeightTable::load_gguf: invalid row block geometry for merged " + t.name;
                        return false;
                    }
                    const WeightKind wk0 = gguf_target_float_kind(ms.name0, t.type);
                    const WeightKind wk1 = gguf_target_float_kind(ms.name1, t.type);
                    need += align256(ne0 * (uint64_t) ms.rows0 * (wk0 == WeightKind::F32 ? 4ull : 2ull));
                    need += align256(ne0 * (uint64_t) ms.rows1 * (wk1 == WeightKind::F32 ? 4ull : 2ull));
                } else {
                    if (!is_gguf_float_type(t.type) &&
                        (t.shape.empty() || gguf_row_bytes(t.type, (int64_t) t.shape[0]) == 0)) {
                        err = "WeightTable::load_gguf: invalid row block geometry for " + t.name;
                        return false;
                    }
                    const WeightKind wk = gguf_target_float_kind(t.name, t.type);
                    need += align256(t.elements() * (wk == WeightKind::F32 ? 4ull : 2ull));
                }
            }
        }
        if (arena_bytes < need) {
            err = "WeightTable::load_gguf: arena is " + std::to_string(arena_bytes) + " B but GGUF dense weights need " +
                  std::to_string(need) + " B";
            return false;
        }
        void* stage = nullptr;
        if (need > 0 && cudaHostAlloc(&stage, CHUNK, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            err = "WeightTable::load_gguf: cudaHostAlloc staging failed";
            return false;
        }

        uint8_t* dst_base = (uint8_t*) arena_base;
        uint64_t at = 0;
        table_.clear();
        report_ = LoadReport{};
        pack_dir_.clear();
        const double t0 = now_ms();
        double upload_ms = 0.0;
        std::vector<float> dq_buf;

        auto record_skipped = [&](const std::string& name, int64_t ne0, int64_t ne1, uint32_t gtype,
                                  uint64_t src_off, uint64_t src_bytes) {
            const uint64_t elems = (uint64_t) ne0 * (uint64_t) ne1;
            const bool is_flt = is_gguf_float_type(gtype);
            WeightRef wr;
            wr.data = nullptr;
            wr.resident = false;
            wr.ne0 = ne0;
            wr.ne1 = ne1;
            wr.elements = (int64_t) elems;
            if (!is_flt) {
                wr.kind = WeightKind::Verbatim;
                wr.code_bits = 1;  // non-zero marks quantized for NativeDense::load()
                wr.bytes = 0;
            } else {
                wr.kind = gguf_target_float_kind(name, gtype);
                wr.code_bits = 0;
                wr.bytes = elems * (wr.kind == WeightKind::F32 ? 4ull : 2ull);
            }
            wr.src_off = src_off;
            wr.src_bytes = src_bytes;
            wr.file_id = -1;
            table_[name] = wr;
            ++report_.tensors;
        };

        auto upload_slice = [&](const std::string& name, const uint8_t* raw, uint32_t gtype,
                                int64_t ne0, int64_t ne1, uint64_t elems,
                                uint64_t src_off, uint64_t src_bytes) -> bool {
            const WeightKind wk = gguf_target_float_kind(name, gtype);
            const uint64_t dst_elem_bytes = (wk == WeightKind::F32) ? 4ull : 2ull;
            const uint64_t dst_bytes = elems * dst_elem_bytes;
            const uint64_t dst_off = at;
            at += align256(dst_bytes);

            const bool is_flt = is_gguf_float_type(gtype);
            const bool exact_copy =
                (wk == WeightKind::F32 && gtype == 0) ||
                (wk == WeightKind::F16InF32 && gtype == 1) ||
                (wk == WeightKind::Bf16InF32 && gtype == 30);

            if (is_flt) {
                const uint64_t max_chunk_elems = CHUNK / dst_elem_bytes;
                uint64_t done = 0;
                while (done < elems) {
                    const uint64_t n = std::min<uint64_t>(max_chunk_elems, elems - done);
                    const uint64_t out_bytes = n * dst_elem_bytes;
                    if (exact_copy) {
                        std::memcpy(stage, raw + done * dst_elem_bytes, (size_t) out_bytes);
                    } else if (wk == WeightKind::F32) {
                        float* o = (float*) stage;
                        if (gtype == 30) {
                            const uint16_t* in16 = (const uint16_t*) raw + done;
                            for (uint64_t i = 0; i < n; ++i) {
                                const uint32_t u = (uint32_t) in16[i] << 16;
                                std::memcpy(&o[i], &u, 4);
                            }
                        } else {  // F16 -> F32
                            const uint16_t* in16 = (const uint16_t*) raw + done;
                            for (uint64_t i = 0; i < n; ++i) o[i] = strata::kernels::f32_from_f16(in16[i]);
                        }
                    } else if (wk == WeightKind::Bf16InF32) {
                        uint16_t* o = (uint16_t*) stage;
                        if (gtype == 0) {  // F32 -> BF16
                            const float* in32 = (const float*) raw + done;
                            for (uint64_t i = 0; i < n; ++i) o[i] = bf16_rne_from_f32(in32[i]);
                        } else {  // F16 -> BF16
                            const uint16_t* in16 = (const uint16_t*) raw + done;
                            for (uint64_t i = 0; i < n; ++i)
                                o[i] = bf16_rne_from_f32(strata::kernels::f32_from_f16(in16[i]));
                        }
                    } else {  // F16InF32
                        uint16_t* o = (uint16_t*) stage;
                        if (gtype == 0) {  // F32 -> F16
                            const float* in32 = (const float*) raw + done;
                            for (uint64_t i = 0; i < n; ++i) o[i] = strata::kernels::f16_from_f32(in32[i]);
                        } else {  // BF16 -> F16
                            const uint16_t* in16 = (const uint16_t*) raw + done;
                            for (uint64_t i = 0; i < n; ++i) {
                                const uint32_t u = (uint32_t) in16[i] << 16;
                                float v = 0.0f;
                                std::memcpy(&v, &u, 4);
                                o[i] = strata::kernels::f16_from_f32(v);
                            }
                        }
                    }
                    const double u0 = now_ms();
                    if (cudaMemcpy(dst_base + dst_off + done * dst_elem_bytes, stage, (size_t) out_bytes,
                                   cudaMemcpyHostToDevice) != cudaSuccess) {
                        cudaGetLastError();
                        err = "WeightTable::load_gguf: cudaMemcpy failed for " + name;
                        return false;
                    }
                    upload_ms += now_ms() - u0;
                    done += n;
                }
            } else {
                const uint64_t rb = gguf_row_bytes(gtype, ne0);
                if (rb == 0) {
                    err = "WeightTable::load_gguf: invalid row geometry for quantized " + name;
                    return false;
                }
                const int64_t total_rows = (ne0 > 0) ? (int64_t) (elems / (uint64_t) ne0) : 0;
                const uint64_t max_chunk_elems = CHUNK / dst_elem_bytes;
                const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_chunk_elems / (uint64_t) ne0));
                int64_t row_done = 0;
                while (row_done < total_rows) {
                    const int64_t nr = std::min<int64_t>(rows_per_chunk, total_rows - row_done);
                    const uint64_t n = (uint64_t) nr * (uint64_t) ne0;
                    const uint64_t out_bytes = n * dst_elem_bytes;
                    if (dq_buf.size() < n) dq_buf.resize((size_t) n);
                    std::string dq_err;
                    if (!dequant_gguf_rows_to_f32(gtype, raw + (uint64_t) row_done * rb, ne0, nr, dq_buf.data(),
                                                  dq_err)) {
                        err = "WeightTable::load_gguf: dequant " + name + ": " + dq_err;
                        return false;
                    }
                    if (wk == WeightKind::F32) {
                        std::memcpy(stage, dq_buf.data(), (size_t) out_bytes);
                    } else if (wk == WeightKind::Bf16InF32) {
                        uint16_t* o = (uint16_t*) stage;
                        for (uint64_t i = 0; i < n; ++i) o[i] = bf16_rne_from_f32(dq_buf[(size_t) i]);
                    } else {
                        uint16_t* o = (uint16_t*) stage;
                        for (uint64_t i = 0; i < n; ++i) o[i] = strata::kernels::f16_from_f32(dq_buf[(size_t) i]);
                    }
                    const double u0 = now_ms();
                    if (cudaMemcpy(dst_base + dst_off + (uint64_t) row_done * (uint64_t) ne0 * dst_elem_bytes,
                                   stage, (size_t) out_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                        cudaGetLastError();
                        err = "WeightTable::load_gguf: cudaMemcpy failed for " + name;
                        return false;
                    }
                    upload_ms += now_ms() - u0;
                    row_done += nr;
                }
            }

            WeightRef wr;
            wr.data = dst_base + dst_off;
            wr.resident = true;
            wr.bytes = dst_bytes;
            wr.ne0 = ne0;
            wr.ne1 = ne1;
            wr.elements = (int64_t) elems;
            wr.kind = wk;
            wr.code_bits = 0;
            wr.src_off = src_off;
            wr.src_bytes = src_bytes;
            wr.file_id = -1;
            table_[name] = wr;
            ++report_.tensors;
            if (!exact_copy) ++report_.re_rounded;
            return true;
        };

        for (size_t s = 0; s < gm.size(); ++s) {
            const strata::GgufFile& gf = gm.shard(s);
            for (const auto& t : gf.tensors()) {
                if (is_gguf_excluded_dense(t.name, n_layers)) continue;
                const uint64_t elems = t.elements();
                const int64_t ne0 = t.shape.empty() ? 0 : (int64_t) t.shape[0];
                const int64_t ne1 = t.shape.size() > 1 ? (int64_t) t.shape[1] : 1;
                const bool is_skipped = (skip && skip->count(t.name) != 0);

                MergedSplit ms;
                const int mc = classify_merged_tensor(gm, t, sd, ms, err);
                if (mc < 0) { if (stage) cudaFreeHost(stage); return false; }

                if (mc > 0) {
                    const uint64_t rb = gguf_row_bytes(t.type, ne0);
                    if (rb == 0) {
                        if (stage) cudaFreeHost(stage);
                        err = "WeightTable::load_gguf: invalid row geometry for merged " + t.name;
                        return false;
                    }
                    const uint64_t bytes0 = (uint64_t) ms.rows0 * rb;
                    const uint64_t bytes1 = (uint64_t) ms.rows1 * rb;
                    const uint64_t off0 = gf.data_start() + t.offset;
                    const uint64_t off1 = off0 + bytes0;
                    if (is_skipped) {
                        record_skipped(ms.name0, ne0, ms.rows0, t.type, off0, bytes0);
                        record_skipped(ms.name1, ne0, ms.rows1, t.type, off1, bytes1);
                    } else {
                        const uint8_t* raw = gf.tensor_data(t);
                        if (!upload_slice(ms.name0, raw, t.type, ne0, ms.rows0, (uint64_t) ne0 * (uint64_t) ms.rows0,
                                          off0, bytes0) ||
                            !upload_slice(ms.name1, raw + bytes0, t.type, ne0, ms.rows1,
                                          (uint64_t) ne0 * (uint64_t) ms.rows1, off1, bytes1)) {
                            if (stage) cudaFreeHost(stage);
                            return false;
                        }
                    }
                    continue;
                }

                if (is_skipped) {
                    record_skipped(t.name, ne0, ne1, t.type, gf.data_start() + t.offset,
                                   strata::tensor_payload_bytes(t));
                    continue;
                }

                if (!upload_slice(t.name, gf.tensor_data(t), t.type, ne0, ne1, elems,
                                  gf.data_start() + t.offset, strata::tensor_payload_bytes(t))) {
                    if (stage) cudaFreeHost(stage);
                    return false;
                }
            }
        }
        if (stage) cudaFreeHost(stage);
        report_.arena_bytes = at;
        report_.read_ms = now_ms() - t0 - upload_ms;
        report_.upload_ms = upload_ms;
        if (need > 0 && cudaDeviceSynchronize() != cudaSuccess) {
            cudaGetLastError();
            err = "WeightTable::load_gguf: cudaDeviceSynchronize failed";
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("WeightTable::load_gguf: ") + e.what();
        return false;
    }
}

const WeightRef* WeightTable::find(const std::string& name) const {
    const auto it = table_.find(name);
    return it == table_.end() ? nullptr : &it->second;
}

void WeightTable::hc_q8_names(int64_t n_layers, std::set<std::string>& out) {
    for (int64_t l = 0; l < n_layers; ++l)
        for (const char* h : {"hc_attn_", "hc_ffn_"})
            for (const char* m : {"down", "up"})
                out.insert("blk." + std::to_string(l) + "." + h + m + ".weight");
}

bool WeightTable::load_hc_q8(const std::string& pack_dir, uint64_t& bytes, std::string& err) {
    bytes = 0;
    std::vector<WeightRef*> todo;
    for (auto& [name, w] : table_) {
        const bool hc = name.find(".hc_attn_down.") != std::string::npos || name.find(".hc_attn_up.") != std::string::npos ||
                        name.find(".hc_ffn_down.") != std::string::npos || name.find(".hc_ffn_up.") != std::string::npos;
        if (!hc || w.resident) continue;
        // the pack holds BF16 either promoted to f32 (4 B/elem) or as it is in the GGUF (a native pack, 2 B/elem)
        if (w.kind != WeightKind::Bf16InF32 || w.ne0 % 32 != 0 ||
            (w.src_bytes != (uint64_t) w.elements * 4 && w.src_bytes != (uint64_t) w.elements * 2)) {
            err = "STRATA_HC_REQ8: " + name + " is not a BF16 tensor of whole 32-value blocks";
            return false;
        }
        todo.push_back(&w);
    }
    if (todo.empty()) return true;
    auto al = [](uint64_t b) { return (b + 255) & ~(uint64_t) 255; };
    uint64_t total = 0;
    for (const WeightRef* w : todo) total += al((uint64_t) w->elements) + al((uint64_t) w->elements / 32 * 4);
    uint8_t* dev = nullptr;
    if (cudaMalloc((void**) &dev, total) != cudaSuccess) { err = "STRATA_HC_REQ8: cudaMalloc failed"; return false; }
    std::vector<float> src;
    std::vector<int8_t> q;
    std::vector<float> sc;
    uint64_t at = 0;
    for (WeightRef* w : todo) {
        const char* fn = file_name(w->file_id);
        const std::string path = pack_dir + "/" + (fn ? fn : "?");
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { err = "STRATA_HC_REQ8: cannot open " + path; return false; }
        src.resize((size_t) w->elements);
        const bool raw16 = w->src_bytes == (uint64_t) w->elements * 2;
#if defined(_WIN32)
        bool ok = _fseeki64(f, (long long) w->src_off, SEEK_SET) == 0;
#else
        bool ok = fseeko(f, (off_t) w->src_off, SEEK_SET) == 0;   // 64-bit: a pack's dense file can pass 2 GiB
#endif
        if (ok && raw16) {
            std::vector<uint16_t> h(src.size());
            ok = std::fread(h.data(), 2, h.size(), f) == h.size();
            for (size_t i = 0; ok && i < h.size(); ++i) {
                const uint32_t b = (uint32_t) h[i] << 16;   // bf16 -> f32 is exact
                std::memcpy(&src[i], &b, 4);
            }
        } else if (ok) {
            ok = std::fread(src.data(), 4, src.size(), f) == src.size();
        }
        std::fclose(f);
        if (!ok) { err = "STRATA_HC_REQ8: cannot read the source bytes"; return false; }
        const size_t nb = src.size() / 32;
        q.resize(src.size());
        sc.resize(nb);
        for (size_t b = 0; b < nb; ++b) {   // Q8_0's rule: d = amax / 127, q = round-to-nearest-even(x / d)
            float amax = 0.f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[b * 32 + j]));
            const float d = amax / 127.f, id = d > 0.f ? 1.f / d : 0.f;
            sc[b] = d;
            for (int j = 0; j < 32; ++j) q[b * 32 + j] = (int8_t) std::nearbyint(src[b * 32 + j] * id);
        }
        uint8_t* codes = dev + at;
        at += al(q.size());
        float* scales = (float*) (dev + at);
        at += al(sc.size() * 4);
        if (cudaMemcpy(codes, q.data(), q.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(scales, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "STRATA_HC_REQ8: upload failed";
            return false;
        }
        w->data = codes;
        w->q8_scale = scales;
        w->resident = true;
        w->bytes = q.size() + sc.size() * 4;
    }
    bytes = total;
    return true;
}

}  // namespace strata::core
