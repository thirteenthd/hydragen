// engine/src/hydragen/dflash2_drafter.cpp - the §343 M4-2 clean-sheet DFlash2 drafter.
//
// Everything between the standalone strata_kernels and the v2 serve: the DF2P v1 index parser, the
// Q4_0/Q8_0 tiling upload, the per-round kernel sequence (context update into the tagged K/V rings,
// the 8-row block, the target head over rows 1..7, top-16, the candidate selector's walk), the
// spin-free graph capture over the drafter's own tap landing, and the O(1) ring-epoch continuity.
// The math is the documented DFlash2 round (engine/src/core/dflash2.cpp served as the read-only
// reference for tensor names and the call order); the code here is written fresh in hydragen:: and
// links nothing from strata_engine, dflash2.cpp, generate.cpp, verify.cpp or mtp.cpp.
#include "hydragen/dflash2_drafter.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/elementwise.hpp"      // copy_i32_from_mapped (the mapped meta's graph entry)
#include "strata/kernels/native_mmvq.hpp"      // the target head's MMVQ and its q8_1 activation format
#include "strata/kernels/verify_kernels.hpp"   // gather_rows (the pruned draft head's row gather)
#include "strata/core/native_head.hpp"

namespace hydragen {

namespace sk = strata::kernels;

namespace {

/// A clock for the census counters (same shape the v2 serve uses).
struct Clock {
    using tp = std::chrono::steady_clock::time_point;
    static tp now() { return std::chrono::steady_clock::now(); }
    static double ms_since(tp t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    }
};

/// Make the device current for the scope (the v2 serve is single-GPU; this keeps the calls honest
/// when a probe opens the drafter on a card other than the default).
struct OnDevice {
    int prev = -1;
    explicit OnDevice(int d) { cudaGetDevice(&prev); if (d != prev) cudaSetDevice(d); }
    ~OnDevice() { if (prev >= 0) cudaSetDevice(prev); }
};

/// Mapped pinned staging: host-visible, and the device reads/writes it through the alias pointer.
bool mapped(size_t bytes, void** host, void** dev) {
    if (cudaHostAlloc(host, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    if (cudaHostGetDevicePointer(dev, *host, 0) != cudaSuccess) {
        cudaFreeHost(*host);
        *host = nullptr;
        return false;
    }
    return true;
}

}  // namespace

// ---- the index parser (unit-testable: no GPU, no real pack) ---------------------------------------------------------

bool df2_parse_index(const uint8_t* head, size_t head_bytes, Df2PackIndex& out, std::string& err) {
    // The parser FILLS the index, it does not decorate one: clear it first, so a caller that reuses the
    // struct across packs (a retry, a re-open, a unit fixture probing several bad indexes in a row) can
    // never see a previous pack's tensors or has_* flags leak into this verdict.  Without this reset a
    // missing required key reads as present and a stale tensor row reads as the pack's own, which is
    // exactly how two of the family gate's named refusals were proven to pass while never firing.
    out = Df2PackIndex{};
    if (head_bytes < 12) { err = "df2p: the pack is shorter than its header"; return false; }
    uint32_t hdr[3];
    std::memcpy(hdr, head, 12);
    if (std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) { err = "df2p: not a DF2P v1 pack"; return false; }
    if (12 + (size_t) hdr[2] > head_bytes) { err = "df2p: the pack's index is cut short"; return false; }
    const char* p = (const char*) head + 12;
    uint64_t total = 0;
    size_t i = 0;
    while (i < hdr[2]) {
        size_t j = i;
        while (j < hdr[2] && p[j] != '\n') ++j;
        const std::string line(p + i, j - i);
        i = j + 1;
        char a[256], b[64], c[256];
        long long v1, v2, v3, v4;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            const std::string key = b;
            if (key == "hidden") out.N = std::atoi(c);
            else if (key == "layers") out.L = std::atoi(c);
            else if (key == "heads") out.NH = std::atoi(c);
            else if (key == "kv_heads") out.NKV = std::atoi(c);
            else if (key == "head_dim") out.HD = std::atoi(c);
            else if (key == "inter") out.I = std::atoi(c);
            else if (key == "window") out.window = std::atoi(c);
            else if (key == "rope_theta") out.theta = (float) std::atof(c);
            else if (key == "eps") out.eps = (float) std::atof(c);
            else if (key == "conv_group") out.group = std::atoi(c);
            else if (key == "conv_kernel") { out.conv_kernel = std::atoi(c); out.has_conv_kernel = true; }
            else if (key == "block") { out.block = std::atoi(c); out.has_block = true; }
            else if (key == "rank") out.rank = std::atoi(c);
            else if (key == "mask_token") out.mask_token = std::atoi(c);
            else if (key == "vocab") out.vocab = std::atoll(c);
            else if (key == "taps") {
                out.taps.clear();
                for (const char* q = c; *q;) { out.taps.push_back(std::atoi(q)); while (*q && *q != ',') ++q; if (*q == ',') ++q; }
            }
        } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
            Df2PackIndex::Tensor t;
            t.name = a; t.dtype = b; t.rows = v1; t.cols = v2; t.off = (uint64_t) v3; t.bytes = (uint64_t) v4;
            out.tensors.push_back(t);
            total = std::max(total, t.off + t.bytes);
        }
    }
    if (out.tensors.empty()) { err = "df2p: the index holds no tensors"; return false; }
    // The accepted DFlash2 family (v0.3.3 Stage A): hidden N a positive multiple of 512 up to 3072, inter I a positive
    // multiple of 512, GQA = NH / NKV in {4, 8}, head_dim 128, selector rank 256, L <= 8 layers, and the attention
    // window inside the ring (window + 16 <= kRing).  Flash-Next (N=2560, NH=32, NKV=8, I=7680, window=2048) passes
    // exactly as before; the published Qwen4-35B-A3B drafter (N=2048, NH=16, NKV=2, I=6144, window=2048) passes too.
    // Every other shape is rejected naming the field and the value read, so a bad pack is diagnosable from the boot log.
    if (out.N % 512 != 0 || out.N < 512 || out.N > 3072) {
        err = "df2p: hidden N=" + std::to_string(out.N) + " is not a multiple of 512 in 512..3072";
        return false;
    }
    if (out.I % 512 != 0 || out.I < 512) {
        err = "df2p: inter I=" + std::to_string(out.I) + " is not a positive multiple of 512";
        return false;
    }
    if (out.NKV <= 0 || out.NH <= 0 || out.NH % out.NKV != 0) {
        err = "df2p: heads NH=" + std::to_string(out.NH) + " and kv_heads NKV=" + std::to_string(out.NKV) + " do not divide";
        return false;
    }
    const int gqa = out.NH / out.NKV;
    if (gqa != 4 && gqa != 8) {
        err = "df2p: GQA = NH / NKV = " + std::to_string(gqa) + " (NH=" + std::to_string(out.NH) + ", NKV=" + std::to_string(out.NKV) +
              ") is not 4 or 8";
        return false;
    }
    if (out.HD != 128) {
        err = "df2p: head_dim HD=" + std::to_string(out.HD) + " is not 128";
        return false;
    }
    if (out.rank != 256) {
        err = "df2p: selector rank=" + std::to_string(out.rank) + " is not 256";
        return false;
    }
    if (out.L > 8) {
        err = "df2p: layers L=" + std::to_string(out.L) + " exceeds 8";
        return false;
    }
    if (out.window + 16 > Dflash2Drafter::kRing) {
        err = "df2p: window=" + std::to_string(out.window) + " does not fit the ring (window + 16 <= " +
              std::to_string(Dflash2Drafter::kRing) + ")";
        return false;
    }
    if (out.group <= 0) out.group = 64;
    // The conv scratch law (Ruling, msg_43c89c18b06d): the drafter's dyn_ row must equal the output width of the
    // pack's kernel_projection.weight, which is 4 * (N / conv_group) rows - measured on the shipped Flash-Next pack:
    // layers.0.attention_conv.kernel_projection.weight is 640 x 2560 at conv_group 16, N 2560.  The conv kernels read
    // two-tap halves of that row at [0, 2*groups) and [2*groups, 4*groups), so dyn_stride = 4 * groups and
    // dyn_half = 2 * groups with groups = N / conv_group.  At conv_group 16 that is 640 / 320 for Flash-Next and
    // 512 / 256 for Qwen4-35B-A3B (N 2048); deriving it from N / 4 instead would only be right by coincidence at
    // conv_group 16 and would misalign every other group, so the group must divide N and the row must stay a
    // multiple of the 16-wide quant block.
    if (out.N % out.group != 0) {
        err = "df2p: conv_group=" + std::to_string(out.group) + " does not divide hidden N=" + std::to_string(out.N);
        return false;
    }
    const int conv_groups = out.N / out.group;
    if ((4 * conv_groups) % 16 != 0) {
        err = "df2p: conv_group=" + std::to_string(out.group) + " gives a conv row of 4 * (N / conv_group) = " +
              std::to_string(4 * conv_groups) + ", not a multiple of the 16-wide quant block";
        return false;
    }
    out.dyn_stride = 4 * conv_groups;
    out.dyn_half = 2 * conv_groups;
    // The pack's own projection must agree with that row: gemm({kernel_projection}, {dyn_}) writes rows the conv
    // kernels then read at dyn_stride, so a pack carrying a different width is refused here rather than corrupting
    // the convolution.
    for (const char* ap : {"layers.0.attention_conv.kernel_projection.weight", "layers.0.mlp_conv.kernel_projection.weight"}) {
        if (const auto* kp = out.find(ap)) {
            if (kp->rows != out.dyn_stride) {
                err = std::string("df2p: ") + ap + " has " + std::to_string(kp->rows) +
                      " rows but conv_group=" + std::to_string(out.group) + " x hidden N=" + std::to_string(out.N) +
                      " implies a dyn row of " + std::to_string(out.dyn_stride) + " (4 * N / conv_group)";
                return false;
            }
        }
    }
    // The family law's two fixed counts, REQUIRED (Ruling 1): the dynamic convolution is two-tap (df2_conv sums
    // o < 2; base_kernel and kernel_projection are laid out for it) and the block is the drafter's 8 rows
    // (Dflash2Drafter::kRows == kDf2Rows; the graphs capture 1..8 rows and the meta layout is 8 wide).  A pack that
    // omits either key is refused by name - dflash2_pack.py has always written both and the shipped pack carries
    // both, so an index without them is hand-edited or foreign, not an old pack to be indulged.
    if (!out.has_conv_kernel) {
        err = "df2p: the index carries no conv_kernel key (the family's dynamic convolution is two-tap; a pack must state it)";
        return false;
    }
    if (out.conv_kernel != 2) {
        err = "df2p: conv_kernel=" + std::to_string(out.conv_kernel) + " is not 2 (the family's dynamic convolution is two-tap)";
        return false;
    }
    if (!out.has_block) {
        err = "df2p: the index carries no block key (the drafter captures Dflash2Drafter::kRows rows per block; a pack must state it)";
        return false;
    }
    if (out.block != Dflash2Drafter::kRows) {
        err = "df2p: block=" + std::to_string(out.block) + " is not " + std::to_string(Dflash2Drafter::kRows) +
              " (the block's row count, kDf2Rows)";
        return false;
    }
    // The tap bound (v0.3.3 Stage A task 2b): the tap list must be non-empty, and the tap row width taps.size() * N -
    // the fc.weight gemm's n_in, and the int tap_n every consumer computes (record_context, context_run) - must fit
    // the int range the accepted hidden is multiplied in, so an absurd count is refused at the gate and never reaches
    // a kernel launch, where the wrapped int would make the quantizer read out of bounds.
    if (out.taps.empty()) {
        err = "df2p: the index lists no taps (the tap-concat projection needs at least one)";
        return false;
    }
    // A repeated tap layer (v0.3.3 Stage A, Ruling 2): the engine captures one tap per layer and the tap-concat
    // projection's width counts the list, so a duplicated entry would leave one captured slice unaccounted for and
    // another read twice - refused here, naming the layer.
    {
        std::vector<int> sorted = out.taps;
        std::sort(sorted.begin(), sorted.end());
        for (size_t i = 1; i < sorted.size(); ++i) {
            if (sorted[i] == sorted[i - 1]) {
                err = "df2p: the tap list repeats layer " + std::to_string(sorted[i]) + " (taps " +
                      std::to_string(out.taps.size()) + " entries; each tap must name one distinct trunk layer)";
                return false;
            }
        }
    }
    const int64_t tap_row = (int64_t) out.taps.size() * (int64_t) out.N;
    if (tap_row > (int64_t) INT_MAX) {
        err = "df2p: taps count=" + std::to_string(out.taps.size()) + " x hidden N=" + std::to_string(out.N) +
              " gives a tap row of " + std::to_string(tap_row) + " floats, past the int range the kernels' tap_n uses";
        return false;
    }
    // The tap-concat projection's column count IS the tap row width: the shipped Flash-Next pack's fc.weight is
    // 2560 x 12800 for 5 taps x N 2560, and record_context quantizes tap rows of taps.size() * N floats into the
    // scratch alloc() sizes from that same number while the gemm reads n_in columns of it.  A pack built for a
    // different tap set carries a different column count, and the disagreement would read past the quantized rows -
    // so it is refused here, before any weight is uploaded, naming both numbers.  (A pack with no fc.weight at all
    // is a different failure: the first round's gemm names the missing tensor.)
    if (const auto* fc = out.find("fc.weight")) {
        if (fc->cols != tap_row) {
            err = "df2p: fc.weight has " + std::to_string(fc->cols) + " columns but the pack's taps list (" +
                  std::to_string(out.taps.size()) + " taps x hidden N=" + std::to_string(out.N) + ") implies " +
                  std::to_string(tap_row);
            return false;
        }
    }
    out.data_bytes = total;
    return true;
}

// ---- lifetime ------------------------------------------------------------------------------------------------------

Dflash2Drafter::~Dflash2Drafter() {
    if (device_ < 0) return;
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    for (auto& e : exec_solo_) if (e) cudaGraphExecDestroy(e);
    for (auto& set : exec_multi_) for (auto& e : set) if (e) cudaGraphExecDestroy(e);
    for (auto& e : ev_ctx_) if (e) cudaEventDestroy(e);
    for (auto& e : ev_hs_) if (e) cudaEventDestroy(e);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    if (cs_) cudaStreamDestroy(cs_);
    if (cs2_) cudaStreamDestroy(cs2_);
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_out_) cudaFreeHost(h_out_);
    if (dvocab_) cudaFree(dvocab_);
    if (dhead_) cudaFree(dhead_);
    if (blob_) cudaFree(blob_);
    auto free_dev = [&](void* p) { if (p) cudaFree(p); };
    free_dev(d_meta_); free_dev(xq_); free_dev(xil_); free_dev(xqp_); free_dev(xdp_); free_dev(xqc_); free_dev(xdc_);
    free_dev(rt_ctx_); free_dev(rope_inv_); free_dev(fcy_); free_dev(kc_); free_dev(vc_);
    free_dev(h_); free_dev(xn_); free_dev(dyn_); free_dev(q_); free_dev(qn_); free_dev(k_); free_dev(v_);
    free_dev(kblk_); free_dev(o_); free_dev(gate_); free_dev(up_); free_dev(mlp_); free_dev(part_); free_dev(fn_);
    free_dev(logits_); free_dev(topval_); free_dev(toptok_); free_dev(topscratch_); free_dev(hsel_);
    free_dev(tap_landing_); free_dev(tag_);
    for (int l = 0; l < 8; ++l) { free_dev(kring_[l]); free_dev(vring_[l]); }
}

bool Dflash2Drafter::load(const std::string& path, int device, std::string& err) {
    device_ = device;
    const OnDevice on_device(device_);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { err = "dflash2 drafter: cannot open " + path; return false; }
    struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    // the whole index into memory (it is a few tens of KB), then the data blob tensor by tensor
    uint32_t hdr[3];
    if (std::fread(hdr, 4, 3, f) != 3) { err = "dflash2 drafter: " + path + " is too short for a DF2P header"; return false; }
    std::vector<uint8_t> index(12 + (size_t) hdr[2]);
    std::memcpy(index.data(), hdr, 12);
    if (hdr[2] > (64u << 20)) { err = "dflash2 drafter: the pack's index is absurdly large"; return false; }
    if (std::fread(index.data() + 12, 1, hdr[2], f) != hdr[2]) { err = "dflash2 drafter: the pack's index is cut short"; return false; }
    if (!df2_parse_index(index.data(), index.size(), idx_, err)) return false;
    // The compiled attention instantiation for this pack's head geometry (v0.3.3 Stage A): Flash-Next's
    // <Kv=8, Gqa=4> stays the default; the published Qwen4-35B-A3B drafter's <Kv=2, Gqa=8> is the other
    // compiled pair.  A pack the family gate accepts but no instantiation covers fails here, before any VRAM.
    if (!sk::df2_attention_geometry(idx_.NKV, idx_.NH)) {
        err = "dflash2 drafter: the pack's attention geometry (heads NH=" + std::to_string(idx_.NH) + ", kv_heads NKV=" +
              std::to_string(idx_.NKV) + ") has no compiled DFlash2 attention instantiation (compiled: NH=32/NKV=8 Flash-Next, " +
              "NH=16/NKV=2 Qwen4)";
        return false;
    }
    const uint64_t total = idx_.data_bytes;
    const long data_off = 12 + (long) hdr[2];
    if (cudaMalloc((void**) &blob_, total) != cudaSuccess) {
        err = "dflash2 drafter: the pack does not fit in VRAM (" + std::to_string(total >> 20) + " MiB)";
        return false;
    }
    vram_ += total;
    uint64_t max_bytes = 0;
    for (const auto& t : idx_.tensors) max_bytes = std::max(max_bytes, t.bytes);
    std::vector<uint8_t> stage(max_bytes);
    uint8_t* tmp = nullptr;
    if (cudaMalloc((void**) &tmp, max_bytes) != cudaSuccess) { err = "dflash2 drafter: upload scratch"; return false; }
    struct TmpFree { uint8_t* p; ~TmpFree() { cudaFree(p); } } tmp_free{tmp};
    for (const auto& t : idx_.tensors) {
#if defined(_WIN32)
        _fseeki64(f, data_off + (long long) t.off, SEEK_SET);
#else
        fseeko(f, data_off + (off_t) t.off, SEEK_SET);
#endif
        if (std::fread(stage.data(), 1, t.bytes, f) != t.bytes) { err = "dflash2 drafter: the pack is shorter than its index"; return false; }
        if (t.dtype == "q8_0") {
            // GGUF Q8_0 blocks -> the df2_gemm tiled layout in place: the int8 plane, then the fp16 scale plane
            if (cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2 drafter: weight upload failed"; return false; }
            sk::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols, (int) t.cols, t.rows * t.cols / 32, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2 drafter: weight conversion failed"; return false; }
        } else if (t.dtype == "q4_0" && t.name.find("_codebook") != std::string::npos) {
            // the selector's codebooks stay in raw block order (df2_select reads them row by row, cb_q4)
            if (cudaMemcpy(blob_ + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2 drafter: weight upload failed"; return false; }
        } else if (t.dtype == "q4_0") {
            if (cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2 drafter: weight upload failed"; return false; }
            sk::df2_q4_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols / 2, (int) t.cols, t.rows * t.cols / 32, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2 drafter: weight conversion failed"; return false; }
            q4_ = true;
        } else if (cudaMemcpy(blob_ + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2 drafter: weight upload failed";
            return false;
        }
    }
    if (!make_streams(err)) return false;
    return alloc(err);
}

bool Dflash2Drafter::reload_weights(const std::string& path, std::string& err) {
    if (!loaded()) { err = "dflash2 drafter: reload_weights requires a loaded drafter"; return false; }
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { err = "dflash2 drafter: cannot open " + path; return false; }
    struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};

    uint32_t hdr[3] = {};
    if (std::fread(hdr, 4, 3, f) != 3) {
        err = "dflash2 drafter: " + path + " is too short for a DF2P header";
        return false;
    }
    if (hdr[2] > (64u << 20)) {
        err = "dflash2 drafter: the pack index is absurdly large";
        return false;
    }
    std::vector<uint8_t> index(12u + (size_t) hdr[2]);
    std::memcpy(index.data(), hdr, 12);
    if (std::fread(index.data() + 12, 1, hdr[2], f) != hdr[2]) {
        err = "dflash2 drafter: the pack index is cut short";
        return false;
    }
    Df2PackIndex new_idx;
    if (!df2_parse_index(index.data(), index.size(), new_idx, err)) return false;

    if (new_idx.N != idx_.N || new_idx.L != idx_.L || new_idx.NH != idx_.NH || new_idx.NKV != idx_.NKV ||
        new_idx.HD != idx_.HD || new_idx.I != idx_.I || new_idx.window != idx_.window ||
        new_idx.group != idx_.group || new_idx.rank != idx_.rank || new_idx.mask_token != idx_.mask_token ||
        new_idx.conv_kernel != idx_.conv_kernel || new_idx.block != idx_.block ||
        new_idx.dyn_stride != idx_.dyn_stride || new_idx.dyn_half != idx_.dyn_half ||
        new_idx.vocab != idx_.vocab || new_idx.taps != idx_.taps) {
        err = "dflash2 drafter: reload_weights geometry mismatch with loaded pack";
        return false;
    }
    if (new_idx.tensors.size() != idx_.tensors.size() || new_idx.data_bytes != idx_.data_bytes) {
        err = "dflash2 drafter: reload_weights tensor table size mismatch with loaded pack";
        return false;
    }
    for (size_t k = 0; k < idx_.tensors.size(); ++k) {
        const auto& a = idx_.tensors[k];
        const auto& b = new_idx.tensors[k];
        if (a.name != b.name || a.dtype != b.dtype || a.rows != b.rows || a.cols != b.cols ||
            a.off != b.off || a.bytes != b.bytes) {
            err = "dflash2 drafter: reload_weights tensor mismatch at entry " + std::to_string(k) +
                  " (" + a.name + " vs " + b.name + ")";
            return false;
        }
    }

    const int64_t data_off = 12LL + (int64_t) hdr[2];
#if defined(_WIN32)
    if (_fseeki64(f, 0, SEEK_END) != 0) { err = "dflash2 drafter: seek failed on " + path; return false; }
    const int64_t file_size = _ftelli64(f);
#else
    if (fseeko(f, 0, SEEK_END) != 0) { err = "dflash2 drafter: seek failed on " + path; return false; }
    const int64_t file_size = (int64_t) ftello(f);
#endif
    if (file_size < 0 || (uint64_t) file_size < (uint64_t) data_off + new_idx.data_bytes) {
        err = "dflash2 drafter: reload_weights file is shorter than declared data blob";
        return false;
    }

    const OnDevice on_device(device_);
    if (cs_ && cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dflash2 drafter: reload_weights drain cs_: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cs2_ && cudaStreamSynchronize(cs2_) != cudaSuccess) {
        err = std::string("dflash2 drafter: reload_weights drain cs2_: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }

    const size_t kring0_bytes = (idx_.L > 0 && kring_[0])
        ? ((size_t) kRingPool * (size_t) idx_.NKV * (size_t) idx_.HD * sizeof(float))
        : 0;
    const size_t slot_cap = std::min<size_t>(kring0_bytes / 2u, 2u << 20);
    if (slot_cap == 0) {
        err = "dflash2 drafter: reload_weights staging buffer unavailable";
        return false;
    }
    uint8_t* dev_stage[2] = {
        reinterpret_cast<uint8_t*>(kring_[0]),
        reinterpret_cast<uint8_t*>(kring_[0]) + slot_cap
    };

    // Declare pageable fallback before StageGuard so StageGuard drains cs_ before either is freed.
    std::vector<uint8_t> hfallback[2];
    struct StageGuard {
        cudaStream_t cs = nullptr;
        uint8_t* hpin[2] = {nullptr, nullptr};
        cudaEvent_t ev[2] = {nullptr, nullptr};
        ~StageGuard() {
            if (cs) cudaStreamSynchronize(cs);
            for (int i = 0; i < 2; ++i) {
                if (ev[i]) cudaEventDestroy(ev[i]);
                if (hpin[i]) cudaFreeHost(hpin[i]);
            }
        }
    } sg;
    sg.cs = cs_;

    for (int i = 0; i < 2; ++i) {
        if (cudaHostAlloc((void**) &sg.hpin[i], slot_cap, cudaHostAllocDefault) != cudaSuccess) {
            sg.hpin[i] = nullptr;
            (void) cudaGetLastError();
            hfallback[i].resize(slot_cap);
        }
        if (cudaEventCreateWithFlags(&sg.ev[i], cudaEventDisableTiming) != cudaSuccess) {
            sg.ev[i] = nullptr;
            err = "dflash2 drafter: reload_weights event create failed";
            return false;
        }
    }
    auto host_ptr = [&](int i) -> uint8_t* {
        return sg.hpin[i] ? sg.hpin[i] : hfallback[i].data();
    };
    bool ev_armed[2] = {false, false};
    int bi = 0;

    auto wait_slot = [&](int i) -> bool {
        if (ev_armed[i]) {
            if (cudaEventSynchronize(sg.ev[i]) != cudaSuccess) {
                err = std::string("dflash2 drafter: reload_weights event wait failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
            ev_armed[i] = false;
        }
        return true;
    };
    auto finish_slot = [&](int i) -> bool {
        if (cudaEventRecord(sg.ev[i], cs_) != cudaSuccess) {
            err = std::string("dflash2 drafter: reload_weights event record failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return false;
        }
        ev_armed[i] = true;
        bi ^= 1;
        return true;
    };

    for (const auto& t : new_idx.tensors) {
#if defined(_WIN32)
        if (_fseeki64(f, data_off + (long long) t.off, SEEK_SET) != 0) {
#else
        if (fseeko(f, (off_t) (data_off + (int64_t) t.off), SEEK_SET) != 0) {
#endif
            err = "dflash2 drafter: reload_weights seek failed for " + t.name;
            return false;
        }
        if (t.dtype == "q8_0") {
            const int64_t nb = t.cols / 32;
            const size_t row_raw = (size_t) nb * 34u;
            const int64_t row_step = (row_raw > 0) ? (int64_t) (((slot_cap / row_raw) / 8u) * 8u) : 0;
            if (nb <= 0 || row_step < 8) {
                err = "dflash2 drafter: reload_weights staging slot too small for " + t.name;
                return false;
            }
            for (int64_t row0 = 0; row0 < t.rows; row0 += row_step) {
                const int64_t rc = std::min<int64_t>(row_step, t.rows - row0);
                const size_t chunk_b = (size_t) rc * row_raw;
                if (!wait_slot(bi)) return false;
                if (std::fread(host_ptr(bi), 1, chunk_b, f) != chunk_b) {
                    err = "dflash2 drafter: reload_weights short read for " + t.name;
                    return false;
                }
                if (cudaMemcpyAsync(dev_stage[bi], host_ptr(bi), chunk_b, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
                    err = "dflash2 drafter: reload_weights upload failed for " + t.name;
                    return false;
                }
                sk::df2_q8_tile(dev_stage[bi],
                                blob_ + t.off + (uint64_t) row0 * (uint64_t) t.cols,
                                blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols +
                                    (uint64_t) row0 * (uint64_t) nb * 2u,
                                (int) t.cols, rc * nb, cs_);
                if (!finish_slot(bi)) return false;
            }
        } else if (t.dtype == "q4_0" && t.name.find("_codebook") == std::string::npos) {
            const int64_t nb = t.cols / 32;
            const size_t row_raw = (size_t) nb * 18u;
            const int64_t row_step = (row_raw > 0) ? (int64_t) (((slot_cap / row_raw) / 8u) * 8u) : 0;
            if (nb <= 0 || row_step < 8) {
                err = "dflash2 drafter: reload_weights staging slot too small for " + t.name;
                return false;
            }
            for (int64_t row0 = 0; row0 < t.rows; row0 += row_step) {
                const int64_t rc = std::min<int64_t>(row_step, t.rows - row0);
                const size_t chunk_b = (size_t) rc * row_raw;
                if (!wait_slot(bi)) return false;
                if (std::fread(host_ptr(bi), 1, chunk_b, f) != chunk_b) {
                    err = "dflash2 drafter: reload_weights short read for " + t.name;
                    return false;
                }
                if (cudaMemcpyAsync(dev_stage[bi], host_ptr(bi), chunk_b, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
                    err = "dflash2 drafter: reload_weights upload failed for " + t.name;
                    return false;
                }
                sk::df2_q4_tile(dev_stage[bi],
                                blob_ + t.off + (uint64_t) row0 * (uint64_t) (t.cols / 2),
                                blob_ + t.off + (uint64_t) (t.rows * t.cols / 2) +
                                    (uint64_t) row0 * (uint64_t) nb * 2u,
                                (int) t.cols, rc * nb, cs_);
                if (!finish_slot(bi)) return false;
            }
        } else {
            for (uint64_t off = 0; off < t.bytes; off += slot_cap) {
                const size_t chunk_b = (size_t) std::min<uint64_t>((uint64_t) slot_cap, t.bytes - off);
                if (!wait_slot(bi)) return false;
                if (std::fread(host_ptr(bi), 1, chunk_b, f) != chunk_b) {
                    err = "dflash2 drafter: reload_weights short read for " + t.name;
                    return false;
                }
                if (cudaMemcpyAsync(blob_ + t.off + off, host_ptr(bi), chunk_b, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
                    err = "dflash2 drafter: reload_weights upload failed for " + t.name;
                    return false;
                }
                if (!finish_slot(bi)) return false;
            }
        }
    }

    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dflash2 drafter: reload_weights sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }

    for (int r = 0; r < kRings; ++r) {
        ++rings_[r].epoch;
        rings_[r].have_ctx = 0;
        rings_[r].toks.clear();
    }
    ++reloads;
    return true;
}

bool Dflash2Drafter::copy_f32_tensor_to_host(const std::string& name, std::vector<float>& out,
                                             std::string& err) const {
    if (!loaded()) { err = "dflash2 drafter: pack not loaded"; return false; }
    const auto* t = idx_.find(name);
    if (!t) { err = "dflash2 drafter: tensor not found: " + name; return false; }
    if (t->dtype != "f32" || (t->bytes % sizeof(float)) != 0) {
        err = "dflash2 drafter: tensor " + name + " is not f32";
        return false;
    }
    const OnDevice on_device(device_);
    out.resize((size_t) (t->bytes / sizeof(float)));
    if (cudaMemcpy(out.data(), blob_ + t->off, t->bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "dflash2 drafter: copy_f32_tensor_to_host failed for " + name;
        return false;
    }
    return true;
}

bool Dflash2Drafter::copy_tensor_bytes_to_host(const std::string& name, std::vector<uint8_t>& out,
                                               std::string& err) const {
    if (!loaded()) { err = "dflash2 drafter: pack not loaded"; return false; }
    const auto* t = idx_.find(name);
    if (!t) { err = "dflash2 drafter: tensor not found: " + name; return false; }
    const OnDevice on_device(device_);
    out.resize((size_t) t->bytes);
    if (cudaMemcpy(out.data(), blob_ + t->off, t->bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "dflash2 drafter: copy_tensor_bytes_to_host failed for " + name;
        return false;
    }
    return true;
}

static float* f32at(const uint8_t* blob, const Df2PackIndex& idx, const char* name);
bool Dflash2Drafter::extract_last_layer_features(int64_t anchor_pos, int32_t anchor_tok,
                                                 LastLayerFeatures& out, std::string& err, int ring) {
    if (!bound_) { err = "dflash2 drafter: not bound"; return false; }
    if (ring < 0 || ring >= kRings) { err = "dflash2 drafter: ring out of range"; return false; }
    if (anchor_pos < 0) { err = "dflash2 drafter: anchor_pos out of range"; return false; }

    const OnDevice on_device(device_);
    const RingGeom g = geom_for(ring);
    const int B = kRows, N = idx_.N, NH = idx_.NH, NKV = idx_.NKV, I = idx_.I;
    const int attn_in = NH * idx_.HD;
    const int dyn_stride = idx_.dyn_stride, dyn_half = idx_.dyn_half;

    for (int i = 0; i < 8; ++i) {
        h_meta_[8 + i] = (int32_t) (anchor_pos + i);
    }
    h_meta_[16] = anchor_tok;
    h_meta_[17] = (int32_t) anchor_pos;
    h_meta_[18] = rings_[ring].epoch;
    h_meta_[24] = anchor_tok;
    for (int i = 1; i < 8; ++i) h_meta_[24 + i] = idx_.mask_token;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    sk::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);

    out.h_final_base.assign((size_t) B * (size_t) N, 0.0f);
    out.fn_ref.assign((size_t) kDrafts * (size_t) N, 0.0f);
    out.swiglu_act.assign((size_t) B * (size_t) I, 0.0f);
    out.attn_act.assign((size_t) B * (size_t) attn_in, 0.0f);
    out.dyn_m_half.assign((size_t) B * (size_t) dyn_half, 0.0f);
    out.dyn_a_half.assign((size_t) B * (size_t) dyn_half, 0.0f);

    std::vector<int8_t> h_xqp((size_t) B * (size_t) attn_in);
    std::vector<float> h_xdp((size_t) B * (size_t) (attn_in / 32));
    std::vector<float> h_gate((size_t) B * (size_t) I);
    std::vector<float> h_up((size_t) B * (size_t) I);
    std::vector<float> h_dyn_a((size_t) B * (size_t) dyn_stride);
    std::vector<float> h_dyn_m((size_t) B * (size_t) dyn_stride);

    try {
        fork_ = false;
        sk::df2_rope_table_inv(d_meta_ + 8, B, rope_inv_, rt_blk_, cs_);
        embed_(d_meta_ + 24, B, h_, cs_);
        sk::df2_rms_quant(h_, f32at(blob_, idx_, "layers.0.input_layernorm.weight"), xn_, B, N, idx_.eps, xqp_, xdp_, cs_);
        for (int l = 0; l < idx_.L; ++l) {
            const bool is_last = (l + 1 == idx_.L);
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = f32at(blob_, idx_, (p + "attention_conv.base_kernel").c_str());
            const std::string ap = p + "attention_conv.kernel_projection.weight";
            const std::string qp = p + "self_attn.q_proj.weight", kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            gemm({ap.c_str()}, {dyn_}, B, cs_, xqp_, xdp_);
            if (is_last) {
                cudaMemcpyAsync(h_dyn_a.data(), dyn_, h_dyn_a.size() * sizeof(float), cudaMemcpyDeviceToHost, cs_);
            }
            sk::df2_conv_quant(xn_, dyn_, dyn_stride, base_a, B, N, idx_.group, xqp_, xdp_, cs_);
            gemm({qp.c_str(), kp.c_str(), vp.c_str()}, {q_, k_, v_}, B, cs_, xqp_, xdp_);
            sk::df2_norm_rope_qk(q_, k_, f32at(blob_, idx_, (p + "self_attn.q_norm.weight").c_str()),
                                 f32at(blob_, idx_, (p + "self_attn.k_norm.weight").c_str()), rt_blk_, qn_, kblk_,
                                 B, NH, NKV, idx_.eps, cs_);
            sk::df2_attention(qn_, kbase(l, g), vbase(l, g), kblk_, v_, d_meta_ + 17, g.slots, g.window, part_, xqp_, xdp_, cs_, tagbase(g), d_meta_ + 18);
            if (is_last) {
                cudaMemcpyAsync(h_xqp.data(), xqp_, h_xqp.size(), cudaMemcpyDeviceToHost, cs_);
                cudaMemcpyAsync(h_xdp.data(), xdp_, h_xdp.size() * sizeof(float), cudaMemcpyDeviceToHost, cs_);
            }
            gemm({(p + "self_attn.o_proj.weight").c_str()}, {o_}, B, cs_, xqp_, xdp_);
            sk::df2_conv_rms_quant(o_, dyn_ + dyn_half, dyn_stride, base_a + 2 * N, h_,
                                   f32at(blob_, idx_, (p + "post_attention_layernorm.weight").c_str()), xn_,
                                   B, N, idx_.group, idx_.eps, xqp_, xdp_, cs_);
            const float* base_m = f32at(blob_, idx_, (p + "mlp_conv.base_kernel").c_str());
            const std::string mp = p + "mlp_conv.kernel_projection.weight";
            const std::string gp = p + "mlp.gate_proj.weight", up = p + "mlp.up_proj.weight";
            gemm({mp.c_str()}, {dyn_}, B, cs_, xqp_, xdp_);
            if (is_last) {
                cudaMemcpyAsync(h_dyn_m.data(), dyn_, h_dyn_m.size() * sizeof(float), cudaMemcpyDeviceToHost, cs_);
            }
            sk::df2_conv_quant(xn_, dyn_, dyn_stride, base_m, B, N, idx_.group, xqp_, xdp_, cs_);
            gemm({gp.c_str(), up.c_str()}, {gate_, up_}, B, cs_, xqp_, xdp_);
            if (is_last) {
                cudaMemcpyAsync(h_gate.data(), gate_, h_gate.size() * sizeof(float), cudaMemcpyDeviceToHost, cs_);
                cudaMemcpyAsync(h_up.data(), up_, h_up.size() * sizeof(float), cudaMemcpyDeviceToHost, cs_);
            }
            sk::df2_swiglu_quant(gate_, up_, B, I, xqp_, xdp_, cs_);
            gemm({(p + "mlp.down_proj.weight").c_str()}, {mlp_}, B, cs_, xqp_, xdp_);
            const std::string next_gamma = l + 1 < idx_.L ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            sk::df2_conv_rms_quant(mlp_, dyn_ + dyn_half, dyn_stride, base_m + 2 * N, h_, f32at(blob_, idx_, next_gamma.c_str()),
                                   l + 1 < idx_.L ? xn_ : fn_, B, N, idx_.group, idx_.eps, xqp_, xdp_, cs_);
            if (is_last) {
                cudaMemcpyAsync(out.h_final_base.data(), h_, out.h_final_base.size() * sizeof(float), cudaMemcpyDeviceToHost, cs_);
                cudaMemcpyAsync(out.fn_ref.data(), fn_ + N, out.fn_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, cs_);
            }
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("dflash2 drafter: extract_last_layer_features sync failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    const int nb = attn_in / 32;
    for (int b = 0; b < B; ++b) {
        const size_t row_off = (size_t) b * (size_t) attn_in;
        const size_t blk_off = (size_t) b * (size_t) nb;
        for (int c = 0; c < attn_in; ++c) {
            out.attn_act[row_off + (size_t) c] = (float) h_xqp[row_off + (size_t) c] * h_xdp[blk_off + (size_t) (c / 32)];
        }
        const size_t d_src = (size_t) b * (size_t) dyn_stride + (size_t) dyn_half;
        const size_t d_dst = (size_t) b * (size_t) dyn_half;
        std::memcpy(out.dyn_a_half.data() + d_dst, h_dyn_a.data() + d_src, (size_t) dyn_half * sizeof(float));
        std::memcpy(out.dyn_m_half.data() + d_dst, h_dyn_m.data() + d_src, (size_t) dyn_half * sizeof(float));
    }
    const size_t bi = (size_t) B * (size_t) I;
    for (size_t k = 0; k < bi; ++k) {
        const float gval = h_gate[k];
        out.swiglu_act[k] = (gval / (1.0f + std::exp(-gval))) * h_up[k];
    }
    return true;
}

bool Dflash2Drafter::make_streams(std::string& err) {
    // the draft round runs beside the verifier: a high-priority stream keeps it from queueing behind
    // an async commit's work (the v007 posture: no spin nodes, so priority is the only scheduler lever)
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, hi) != cudaSuccess ||
        cudaStreamCreateWithPriority(&cs2_, cudaStreamNonBlocking, hi) != cudaSuccess) { err = "dflash2 drafter: stream"; return false; }
    if (cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess) { err = "dflash2 drafter: events"; return false; }
    for (int l = 0; l < 8; ++l)
        if (cudaEventCreateWithFlags(&ev_ctx_[l], cudaEventDisableTiming) != cudaSuccess) { err = "dflash2 drafter: events"; return false; }
    for (auto& e : ev_hs_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) { err = "dflash2 drafter: events"; return false; }
    return true;
}

bool Dflash2Drafter::alloc(std::string& err) {
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (cudaMalloc((void**) p, n * sizeof(T)) != cudaSuccess) return false;
        vram_ += n * sizeof(T);
        return true;
    };
    const size_t B = kRows;
    // The conv scratch geometry comes from the parsed index (dyn_stride = 4 * (N / conv_group), dyn_half =
    // 2 * (N / conv_group) - Flash-Next 640 / 320, Qwen4-35B-A3B 512 / 256, both at conv_group 16).  df2_parse_index
    // derived it once and checked it against the pack's own kernel_projection rows, so the gemm's write stride and
    // the conv kernels' read stride are the same number by construction.
    const int dyn_stride = idx_.dyn_stride;
    // nt: the tap count every activation scratch is sized from (v0.3.3 Stage A task 2b).  The four planar-quantization
    // buffers hold up to kRows rows of one tap row - nt * N values: record_context quantizes the tap rows of width
    // taps.size() * N into xqc_/xdc_ and the fc.weight gemm reads n_in columns of them.  The literal 5 they carried
    // was the Flash-Next pack's tap count; df2_parse_index accepts any tap count, so a pack with more than 5 taps
    // wrote past the allocation.  Flash-Next's five taps give the identical sizes as before (5 * N * 8 + 4096 /
    // 5 * N / 32 * 8 + 64); the block's xqp_/xdp_ take the same nt sizing and never need more than 8 * N of it.
    const int nt = (int) std::max<size_t>(idx_.taps.size(), 1);
    bool ok = dev(&d_meta_, 32) &&
              dev(&xq_, sk::native_q8_1_bytes(idx_.N, kRows) + 4096) &&
              dev(&xil_, sk::native_q8_1_il_bytes(idx_.N, kRows) + 4096) &&
              dev(&xqp_, (size_t) nt * idx_.N * 8 + 4096) && dev(&xdp_, (size_t) nt * idx_.N / 32 * 8 + 64) &&
              dev(&xqc_, (size_t) nt * idx_.N * 8 + 4096) && dev(&xdc_, (size_t) nt * idx_.N / 32 * 8 + 64) &&
              dev(&rt_ctx_, 2 * B * 128) && dev(&rope_inv_, 64) &&
              dev(&fcy_, B * idx_.N) && dev(&kc_, B * idx_.NKV * idx_.HD) && dev(&vc_, B * idx_.NKV * idx_.HD) &&
              dev(&h_, B * idx_.N) && dev(&xn_, B * idx_.N) && dev(&dyn_, B * dyn_stride) &&
              dev(&q_, B * idx_.NH * idx_.HD) && dev(&qn_, B * idx_.NH * idx_.HD) &&
              dev(&k_, B * idx_.NKV * idx_.HD) && dev(&v_, B * idx_.NKV * idx_.HD) && dev(&kblk_, B * idx_.NKV * idx_.HD) &&
              dev(&o_, B * idx_.N) && dev(&gate_, B * idx_.I) && dev(&up_, B * idx_.I) && dev(&mlp_, B * idx_.N) &&
              dev(&part_, (size_t) sk::kDf2MaxChunks * 8 * 32 * 130) && dev(&fn_, B * idx_.N) &&   // 8: the most partial groups any compiled attention instantiation holds (Flash-Next Kv=8 x 1, Qwen4 Kv=2 x 2)
              dev(&topval_, kDrafts * 16) && dev(&toptok_, kDrafts * 16) &&
              dev(&hsel_, kDrafts * (size_t) idx_.rank) &&
              dev(&topscratch_, (size_t) kDrafts * sk::kDf2TopBlocks * sk::kDf2TopK * 2) &&
              dev(&tap_landing_, (size_t) kRows * nt * (size_t) idx_.N);
    // §345 M4-3B: one kRingPool-slot allocation per layer.  Solo mode addresses pool slots [0, kRing)
    // with the pack's window (byte-identical kernel parameters to §344); multi mode addresses ring r
    // at pool slots [r*kRingMulti, (r+1)*kRingMulti) - pure base-pointer arithmetic, since df2_kv_ring
    // writes slot pos % slots and df2_attention reads (lo + k) % slots, both relative to the base.
    for (int l = 0; ok && l < idx_.L; ++l)
        ok = dev(&kring_[l], (size_t) kRingPool * idx_.NKV * idx_.HD) && dev(&vring_[l], (size_t) kRingPool * idx_.NKV * idx_.HD);
    if (!ok) { err = "dflash2 drafter: the drafter's buffers do not fit in VRAM"; return false; }
    void* hd = nullptr; void* dd = nullptr;
    if (!mapped(32 * 4, &hd, &dd)) { err = "dflash2 drafter: mapped meta staging"; return false; }
    h_meta_ = (int32_t*) hd;
    m_meta_ = (int32_t*) dd;
    // Pinned mapped output (512 ints = 2,048 bytes):
    //   ints +0..+15    = out_tok_       (7 picks used)
    //   ints +16..+31   = out_prob_      (floats: raw T=1.0 peak probs)
    //   ints +32..+159  = out_cand_tok_  (8 rows x 16, row i at +32 + 16*i, i in 0..6)
    //   ints +160..+287 = out_cand_q_    (8 rows x 16 floats, row i at +160 + 16*i, i in 0..6)
    if (!mapped(512 * 4, &hd, &dd)) { err = "dflash2 drafter: mapped output"; return false; }
    h_out_ = (int32_t*) hd;
    out_tok_ = (int32_t*) dd;
    out_prob_ = (float*) dd + 16;
    out_cand_tok_ = (int32_t*) dd + 32;
    out_cand_q_ = (float*) dd + 160;
    rt_blk_ = rt_ctx_ + B * 128;
    cudaMemset(rt_ctx_, 0, 2 * B * 128 * 4);
    sk::df2_rope_inv(idx_.theta, rope_inv_, nullptr);
    if (cudaMalloc((void**) &tag_, (size_t) kRingPool * 8) != cudaSuccess) { err = "dflash2 drafter: ring tags"; return false; }
    vram_ += (uint64_t) kRingPool * 8;
    cudaMemset(tag_, 0xff, (size_t) kRingPool * 8);   // -1: no slot holds a context row yet
    cudaMemset(xqp_, 0, (size_t) nt * idx_.N * 8 + 4096);
    cudaMemset(xdp_, 0, ((size_t) nt * idx_.N / 32 * 8 + 64) * 4);
    cudaMemset(xqc_, 0, (size_t) nt * idx_.N * 8 + 4096);
    cudaMemset(xdc_, 0, ((size_t) nt * idx_.N / 32 * 8 + 64) * 4);
    for (int l = 0; l < idx_.L; ++l) {
        cudaMemset(kring_[l], 0, (size_t) kRingPool * idx_.NKV * idx_.HD * 4);
        cudaMemset(vring_[l], 0, (size_t) kRingPool * idx_.NKV * idx_.HD * 4);
    }
    return cudaDeviceSynchronize() == cudaSuccess;
}

// ---- binding the target's own embed and head ------------------------------------------------------------------------

void Dflash2Drafter::EmbedFn::operator()(const int32_t* tok, int n, float* out, cudaStream_t cs) const {
    e->gather_dev(tok, n, out, cs);
}

bool Dflash2Drafter::bind_native(strata::core::NativeEmbed& embed, const strata::core::NativeHead& head,
                                int64_t n_vocab, std::string& err) {
    if (!blob_) { err = "dflash2 drafter: load the pack first"; return false; }
    if (!head.loaded() || head.on_host()) { err = "dflash2 drafter: the drafter needs the native head resident in VRAM"; return false; }
    if (head.device() != device_) { err = "dflash2 drafter: the native head is on another device"; return false; }
    if (n_vocab <= 0) n_vocab = idx_.vocab;
    const OnDevice on_device(device_);
    embed_.e = &embed;
    head_w_ = head.weights();
    native_head_w_ = head.weights();
    native_n_vocab_ = n_vocab;
    head_type_ = head.type();
    head_row_bytes_ = head.row_bytes();
    n_dvocab_ = n_vocab;
    if ((n_dvocab_ + sk::kDf2TopBlocks - 1) / sk::kDf2TopBlocks > 4096) { err = "dflash2 drafter: the head has too many rows for the top-k"; return false; }
    if (!logits_ && cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) != cudaSuccess) {
        err = "dflash2 drafter: the draft logits do not fit"; return false;
    }
    vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
    bound_ = true;
    std::fprintf(stderr, "[dflash2_drafter] head native: %lld rows, drafter %.0f MiB of VRAM (%s weights)\n",
                 (long long) n_dvocab_, (double) vram_ / 1048576.0, q4_ ? "Q4_0" : "Q8_0");
    return true;
}

bool Dflash2Drafter::bind_vocab(const std::string& vocab_file, std::string& err) {
    if (!bound_) { err = "dflash2 drafter: bind the native head first"; return false; }
    if (head_row_bytes_ == 0 || !native_head_w_) { err = "dflash2 drafter: the bound head exposes no row stride"; return false; }
    const OnDevice on_device(device_);
    std::FILE* f = std::fopen(vocab_file.c_str(), "rb");
    if (!f) { err = "dflash2 drafter: cannot open " + vocab_file; return false; }
    std::vector<int32_t> ids;
    int32_t v;
    while (std::fread(&v, 4, 1, f) == 1) ids.push_back(v);
    std::fclose(f);
    if (ids.empty()) { err = "dflash2 drafter: " + vocab_file + " holds no token ids"; return false; }
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] < 0 || (native_n_vocab_ > 0 && (int64_t) ids[i] >= native_n_vocab_)) {
            err = "dflash2 drafter: " + vocab_file + " id[" + std::to_string(i) + "]=" + std::to_string(ids[i]) +
                  " is outside target vocab 0.." + std::to_string(native_n_vocab_ - 1);
            return false;
        }
    }
    // Gather the subset's head rows out of the full native head once (the same GGUF blocks native_mmvq
    // consumes, so a pruned row is bitwise the full head's row), and run the draft head over those.
    int32_t* dv = nullptr;
    uint8_t* dh = nullptr;
    if (cudaMalloc((void**) &dv, ids.size() * 4) != cudaSuccess ||
        cudaMalloc((void**) &dh, (size_t) ids.size() * head_row_bytes_) != cudaSuccess) {
        if (dv) cudaFree(dv);
        if (dh) cudaFree(dh);
        err = "dflash2 drafter: the draft vocabulary's head rows do not fit";
        return false;
    }
    if (cudaMemcpy(dv, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dv); cudaFree(dh);
        err = "dflash2 drafter: the draft vocabulary ids could not be uploaded";
        return false;
    }
    sk::gather_rows((const uint8_t*) native_head_w_, head_row_bytes_, dv, (int64_t) ids.size(), dh, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaFree(dv); cudaFree(dh);
        err = "dflash2 drafter: the draft vocabulary's row gather";
        return false;
    }
    const int64_t new_rows = (int64_t) ids.size();
    float* new_logits = nullptr;
    if (cudaMalloc((void**) &new_logits, (size_t) kDrafts * (size_t) new_rows * 4) != cudaSuccess) {
        cudaFree(dv); cudaFree(dh);
        err = "dflash2 drafter: the pruned draft logits do not fit";
        return false;
    }
    // All new allocations succeeded: now release any previous pruned vocab & old logits cleanly (no UAF/leak).
    if (dvocab_) { cudaFree(dvocab_); dvocab_ = nullptr; }
    if (dhead_) { cudaFree(dhead_); dhead_ = nullptr; }
    if (dvocab_vram_ > 0) { vram_ -= dvocab_vram_; dvocab_vram_ = 0; }
    if (logits_) {
        cudaFree(logits_);
        vram_ -= (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
        logits_ = nullptr;
    }
    dvocab_ = dv;   // M8 D0 fix: top-k maps columns back through dvocab_ (freed only on re-bind or ~Dflash2Drafter)
    dhead_ = dh;
    head_w_ = dhead_;
    logits_ = new_logits;
    n_dvocab_ = new_rows;
    dvocab_vram_ = (uint64_t) ids.size() * 4 + (uint64_t) ids.size() * head_row_bytes_;
    vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4 + dvocab_vram_;
    std::fprintf(stderr, "[dflash2_drafter] head vocab: %lld rows gathered (%.1f MiB), drafter %.0f MiB of VRAM\n",
                 (long long) n_dvocab_, (double) ((int64_t) ids.size() * head_row_bytes_) / 1048576.0, (double) vram_ / 1048576.0);
    return true;
}

// ---- the round's kernels ---------------------------------------------------------------------------------------------

static float* f32at(const uint8_t* blob, const Df2PackIndex& idx, const char* name) {
    const auto* t = idx.find(name);
    if (!t) throw std::runtime_error(std::string("dflash2 drafter: tensor ") + name + " is missing from the pack");
    return (float*) (blob + t->off);
}

void Dflash2Drafter::gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols,
                          cudaStream_t cs, const void* xq, const float* xd) {
    sk::Df2Mat mats[3];
    int n = 0, n_in = 0;
    auto o = outs.begin();
    for (const char* name : names) {
        const auto* t = idx_.find(name);
        if (!t) throw std::runtime_error(std::string("dflash2 drafter: tensor ") + name + " is missing from the pack");
        mats[n] = sk::Df2Mat{blob_ + t->off, *o++, (int) t->rows, t->dtype == "q4_0"};
        if (n == 0) n_in = (int) t->cols;
        ++n;
    }
    sk::df2_gemm(mats, n, xq, xd, n_in, ncols, cs);
}

Dflash2Drafter::RingGeom Dflash2Drafter::geom_for(int ring) const {
    // Solo mode: ring 0 spans the whole big ring (pool slots [0, kRing), the pack's 2048 window) -
    // exactly the §344 geometry.  Multi mode: ring r is the 528-slot slice with a 512 window.
    if (!multi_) return RingGeom{0, kRing, idx_.window};
    return RingGeom{ring, kRingMulti, kWindowMulti};
}

void Dflash2Drafter::set_multi_mode(bool multi) {
    if (multi == multi_) return;
    multi_ = multi;
    // O(1) and device-free: the epoch bump makes every recorded slot of every ring stale at once;
    // no K/V byte is touched.  The pool's two geometries never overlap a live ring's slots while the
    // other mode is running, because a mode switch just staled them all.
    for (auto& rs : rings_) { ++rs.epoch; rs.have_ctx = 0; rs.toks.clear(); rs.owner_slot_id = -1; }
    ++mode_switches;
}

bool Dflash2Drafter::record_kv(int n, cudaStream_t cs, const void* xq, const float* xd, const int32_t* pos, std::string& err,
                               const RingGeom& g) {
    const int N = idx_.N, NKV = idx_.NKV, HD = idx_.HD;
    (void) N; (void) HD;   // M6-Win: unused in this recorder (MSVC C4189); the geometry list stays whole
    try {
        for (int l = 0; l < idx_.L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            gemm({kp.c_str(), vp.c_str()}, {kc_, vc_}, n, cs, xq, xd);
            sk::df2_kv_ring(kc_, vc_, f32at(blob_, idx_, (p + "self_attn.k_norm.weight").c_str()), pos, rt_ctx_,
                            kbase(l, g), vbase(l, g), g.slots, n, NKV, idx_.eps, cs, tagbase(g), d_meta_ + 18);
            if (fork_) cudaEventRecord(ev_ctx_[l], cs);   // layer l's keys and values are in the ring
        }
    } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}

bool Dflash2Drafter::record_context(const float* taps, int n, cudaStream_t cs, std::string& err, bool rope, const RingGeom& g) {
    const int N = idx_.N;
    const int tap_n = (int) idx_.taps.size() * N;
    try {
        if (rope) sk::df2_rope_table_inv(d_meta_ + 0, n, rope_inv_, rt_ctx_, cs);
        sk::df2_quant_rows(taps, tap_n, n, xqc_, xdc_, cs);
        gemm({"fc.weight"}, {fcy_}, n, cs, xqc_, xdc_);
        sk::df2_rms_quant(fcy_, f32at(blob_, idx_, "hidden_norm.weight"), nullptr, n, N, idx_.eps, xqc_, xdc_, cs);
        if (!record_kv(n, cs, xqc_, xdc_, d_meta_ + 0, err, g)) return false;
    } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}

bool Dflash2Drafter::record_block(cudaStream_t cs, std::string& err, bool rope, const RingGeom& g) {
    const int B = kRows, N = idx_.N, NH = idx_.NH, NKV = idx_.NKV, HD = idx_.HD, I = idx_.I;
    (void) HD;   // M6-Win: unused in this recorder (MSVC C4189); the geometry list stays whole
    // The conv scratch geometry comes from the parsed index (dyn_stride = 4 * (N / conv_group), dyn_half =
    // 2 * (N / conv_group) - Flash-Next 640 / 320, Qwen4-35B-A3B 512 / 256, both at conv_group 16): the attention /
    // mlp conv dynamic projections write [B][dyn_stride] rows, the input convolution's two taps sit at
    // [0, 2 * N / group) of each row and the residual convolution's at [dyn_half, dyn_half + 2 * N / group).
    const int dyn_stride = idx_.dyn_stride, dyn_half = idx_.dyn_half;
    try {
        if (rope) sk::df2_rope_table_inv(d_meta_ + 8, B, rope_inv_, rt_blk_, cs);
        embed_(d_meta_ + 24, B, h_, cs);
        sk::df2_rms_quant(h_, f32at(blob_, idx_, "layers.0.input_layernorm.weight"), xn_, B, N, idx_.eps, xqp_, xdp_, cs);
        for (int l = 0; l < idx_.L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = f32at(blob_, idx_, (p + "attention_conv.base_kernel").c_str());
            const std::string ap = p + "attention_conv.kernel_projection.weight";
            const std::string qp = p + "self_attn.q_proj.weight", kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            gemm({ap.c_str()}, {dyn_}, B, cs, xqp_, xdp_);
            sk::df2_conv_quant(xn_, dyn_, dyn_stride, base_a, B, N, idx_.group, xqp_, xdp_, cs);
            gemm({qp.c_str(), kp.c_str(), vp.c_str()}, {q_, k_, v_}, B, cs, xqp_, xdp_);
            sk::df2_norm_rope_qk(q_, k_, f32at(blob_, idx_, (p + "self_attn.q_norm.weight").c_str()),
                                 f32at(blob_, idx_, (p + "self_attn.k_norm.weight").c_str()), rt_blk_, qn_, kblk_,
                                 B, NH, NKV, idx_.eps, cs);
            if (fork_) cudaStreamWaitEvent(cs, ev_ctx_[l], 0);   // this layer's context keys are in the ring
            sk::df2_attention(qn_, kbase(l, g), vbase(l, g), kblk_, v_, d_meta_ + 17, g.slots, g.window, part_, xqp_, xdp_, cs, tagbase(g), d_meta_ + 18);
            gemm({(p + "self_attn.o_proj.weight").c_str()}, {o_}, B, cs, xqp_, xdp_);
            sk::df2_conv_rms_quant(o_, dyn_ + dyn_half, dyn_stride, base_a + 2 * N, h_,
                                   f32at(blob_, idx_, (p + "post_attention_layernorm.weight").c_str()), xn_,
                                   B, N, idx_.group, idx_.eps, xqp_, xdp_, cs);
            const float* base_m = f32at(blob_, idx_, (p + "mlp_conv.base_kernel").c_str());
            const std::string mp = p + "mlp_conv.kernel_projection.weight";
            const std::string gp = p + "mlp.gate_proj.weight", up = p + "mlp.up_proj.weight";
            gemm({mp.c_str()}, {dyn_}, B, cs, xqp_, xdp_);
            sk::df2_conv_quant(xn_, dyn_, dyn_stride, base_m, B, N, idx_.group, xqp_, xdp_, cs);
            gemm({gp.c_str(), up.c_str()}, {gate_, up_}, B, cs, xqp_, xdp_);
            sk::df2_swiglu_quant(gate_, up_, B, I, xqp_, xdp_, cs);
            gemm({(p + "mlp.down_proj.weight").c_str()}, {mlp_}, B, cs, xqp_, xdp_);
            // the next layer's input norm; after the last layer the final norm -> fn_, the rows the head reads
            const std::string next_gamma = l + 1 < idx_.L ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            sk::df2_conv_rms_quant(mlp_, dyn_ + dyn_half, dyn_stride, base_m + 2 * N, h_, f32at(blob_, idx_, next_gamma.c_str()),
                                   l + 1 < idx_.L ? xn_ : fn_, B, N, idx_.group, idx_.eps, xqp_, xdp_, cs);
        }
        // rows 1..7 are the drafts' rows: the head over them in the target's own format, top-16, the selector's walk
        sk::native_quantize_q8_1(fn_ + N, xq_, N, ndraft_, cs);
        sk::df2_quant_rows(fn_ + N, N, ndraft_, xqp_, xdp_, cs);
        const bool hs_fork = fork_ && cs2_ != nullptr && ev_hs_[0] != nullptr;   // the selector's projection beside the head
        if (hs_fork) {
            cudaEventRecord(ev_hs_[0], cs);
            cudaStreamWaitEvent(cs2_, ev_hs_[0], 0);
            gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, ndraft_, cs2_, xqp_, xdp_);
            cudaEventRecord(ev_hs_[1], cs2_);
        }
        sk::native_mmvq(head_type_, head_w_, xq_, logits_, N, (int) n_dvocab_, ndraft_, cs);
        sk::df2_topk(logits_, (int) n_dvocab_, dvocab_, ndraft_, topscratch_, topval_, toptok_, cs);
        if (hs_fork) cudaStreamWaitEvent(cs, ev_hs_[1], 0);
        else gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, ndraft_, cs, xqp_, xdp_);
        const auto* pred = idx_.find("candidate_selector.predecessor_codebook");
        const auto* succ = idx_.find("candidate_selector.successor_codebook");
        if (!pred || !succ) throw std::runtime_error("dflash2 drafter: the pack has no candidate selector");
        sk::df2_select_sampled(hsel_, topval_, toptok_, reinterpret_cast<const uint16_t*>(blob_ + pred->off),
                               reinterpret_cast<const uint16_t*>(blob_ + succ->off), idx_.rank, ndraft_, d_meta_ + 16,
                               out_tok_, out_prob_, d_meta_ + 19, out_cand_tok_, out_cand_q_, cs, pred->dtype == "q4_0");
    } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}

// ---- graphs ----------------------------------------------------------------------------------------------------------

bool Dflash2Drafter::capture(cudaGraphExec_t* slot, const RingGeom& g, int n, std::string& err) {
    if (*slot) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "dflash2 drafter: begin capture"; return false; }
    sk::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
    sk::df2_rope_table_inv(d_meta_, 16, rope_inv_, rt_ctx_, cs_);   // the context rows' and the block's tables in one launch, before the split
    // v007 wait-node law (counted the way composition.cpp:1378 counts the decode graph's nodes): a captured
    // graph must carry NO event/wait-class node.  A cs2_ fork/join inside the capture would land exactly such
    // nodes (EventRecord/EventWaitHandle), so the graphs are captured single-stream on cs_: record_context,
    // record_block, the selector fork and the head all replay in one launch, kernel/memcpy/memset nodes only.
    // The cs2_ machinery stays for the eager paths; fork_ stays false for the whole capture.
    fork_ = false;
    bool ok = record_context(tap_landing_, n, cs_, err, false, g);
    if (ok) ok = record_block(cs_, err, false, g);
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) { if (graph) cudaGraphDestroy(graph); return false; }
    if (ce != cudaSuccess || cudaGraphInstantiate(slot, graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("dflash2 drafter: capture: ") + cudaGetErrorString(ce);
        return false;
    }
    // d1 census: node count and the wait-class count, taken the same way the v2 decode graph census takes it.
    if (size_t nn = 0; cudaGraphGetNodes(graph, nullptr, &nn) == cudaSuccess) {
        graph_nodes += (int64_t) nn;
        std::vector<cudaGraphNode_t> nd(nn);
        if (cudaGraphGetNodes(graph, nd.data(), &nn) == cudaSuccess)
            for (auto node : nd) {
                cudaGraphNodeType ty = cudaGraphNodeTypeKernel;
                if (cudaGraphNodeGetType(node, &ty) != cudaSuccess) continue;
                const int raw = (int) ty;
                if (raw == 0x06 || raw == 0x07 || raw == 0x08 || raw == 0x0c) ++graph_wait_nodes;
            }
    }
    cudaGraphDestroy(graph);
    cudaGraphUpload(*slot, cs_);
    cudaStreamSynchronize(cs_);
    return true;
}

bool Dflash2Drafter::prepare(std::string& err) {
    if (!bound_) { err = "dflash2 drafter: not bound"; return false; }
    const OnDevice on_device(device_);
    const Clock::tp t0 = Clock::now();
    for (int i = 0; i < 8; ++i) h_meta_[i] = i;   // valid positions while the capture runs the kernels' parameter checks
    const RingGeom solo = geom_for(0);            // solo mode: the §344 big-ring geometry
    for (int n = 1; n <= kRows; ++n)
        if (!capture(&exec_solo_[n], solo, n, err)) return false;
    ms_capture = Clock::ms_since(t0);
    return true;
}

bool Dflash2Drafter::prepare_multi(std::string& err) {
    if (!bound_) { err = "dflash2 drafter: not bound"; return false; }
    const OnDevice on_device(device_);
    const Clock::tp t0 = Clock::now();
    const bool was = multi_;
    multi_ = true;                                // the multi geometry, whatever the live mode is
    bool ok = true;
    for (int r = 0; r < kRings && ok; ++r) {
        const RingGeom g = geom_for(r);
        for (int n = 1; n <= kRows && ok; ++n)   // n_new = committed rows since the last round: up to
                                                 // k_max+1 = 5 at C==2, so capture the full 1..8 set
            if (!capture(&exec_multi_[r][n], g, n, err)) ok = false;
    }
    multi_ = was;
    ms_capture += Clock::ms_since(t0);
    return ok;
}

// ---- the context ring --------------------------------------------------------------------------------------------------
// §345 M4-3B: every entry point names the pool ring it addresses.  All rounds run on the drafter's own
// stream cs_ and are serialized by it: a round writes the pinned h_meta_, copies it into d_meta_ with a
// stream-ordered copy, and its graph reads only d_meta_ - so a fresh round may be enqueued while an
// earlier graph still runs on cs_ (the copy lands after it), but the mapped OUTPUT h_out_ is single
// buffered: the caller must draft_finish an in-flight round before launching the next one.

bool Dflash2Drafter::context_run(const float* taps_dev, int64_t n, int64_t pos0, std::string& err, int ring) {
    const OnDevice on_device(device_);
    const RingGeom g = geom_for(ring);
    const int tap_n = (int) idx_.taps.size() * idx_.N;
    for (int64_t r0 = 0; r0 < n; r0 += kRows) {
        const int m = (int) std::min<int64_t>(kRows, n - r0);
        for (int i = 0; i < m; ++i) h_meta_[i] = (int32_t) (pos0 + r0 + i);
        h_meta_[18] = rings_[ring].epoch;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        sk::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        if (!record_context(taps_dev + (size_t) r0 * (size_t) tap_n, m, cs_, err, true, g)) return false;
        if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2 drafter: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    }
    rings_[ring].have_ctx = std::max<int64_t>(rings_[ring].have_ctx, pos0 + n);
    ctx_rows += n;
    return true;
}

bool Dflash2Drafter::context_from_dev(const float* taps_dev, int64_t n, int64_t pos0, std::string& err, int ring) {
    if (!bound_) { err = "dflash2 drafter: not bound"; return false; }
    if (ring < 0 || ring >= kRings) { err = "dflash2 drafter: ring out of range"; return false; }
    if (n < 1 || pos0 < 0) { err = "dflash2 drafter: context rows out of range"; return false; }
    // §343 M4-2b: clamp.  Rows the ring already covers (from an adopted earlier turn) are skipped; the
    // tap row stride is (n_taps * N) f32.  Without this, an adopted prompt would be re-recorded whole
    // and the adoption would save nothing but the epoch bump.
    if (pos0 < rings_[ring].have_ctx) {
        const int64_t skip = std::min(n, rings_[ring].have_ctx - pos0);
        taps_dev += (size_t) skip * (size_t) idx_.taps.size() * (size_t) idx_.N;
        pos0 += skip; n -= skip;
    }
    if (n < 1) return true;
    const Clock::tp t0 = Clock::now();
    const bool ok = context_run(taps_dev, n, pos0, err, ring);
    ms_ctx += Clock::ms_since(t0);
    return ok;
}

bool Dflash2Drafter::context_from_host(const float* taps_host, int64_t n, int64_t pos0, std::string& err, int ring) {
    if (!bound_) { err = "dflash2 drafter: not bound"; return false; }
    if (ring < 0 || ring >= kRings) { err = "dflash2 drafter: ring out of range"; return false; }
    if (n < 1 || pos0 < 0) { err = "dflash2 drafter: context rows out of range"; return false; }
    const OnDevice on_device(device_);
    const Clock::tp t0 = Clock::now();
    const size_t row = (size_t) idx_.taps.size() * (size_t) idx_.N;
    // §343 M4-2b: same clamp as context_from_dev - the adopted prefix's rows are already in the ring.
    if (pos0 < rings_[ring].have_ctx) {
        const int64_t skip = std::min(n, rings_[ring].have_ctx - pos0);
        taps_host += (size_t) skip * row;
        pos0 += skip; n -= skip;
    }
    if (n < 1) return true;
    for (int64_t r0 = 0; r0 < n; r0 += kRows) {
        const int m = (int) std::min<int64_t>(kRows, n - r0);
        if (cudaMemcpyAsync(tap_landing_, taps_host + (size_t) r0 * row, (size_t) m * row * 4, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            err = "dflash2 drafter: the host rows' upload";
            ms_ctx += Clock::ms_since(t0);
            return false;
        }
        if (!context_run(tap_landing_, m, pos0 + r0, err, ring)) { ms_ctx += Clock::ms_since(t0); return false; }
    }
    ms_ctx += Clock::ms_since(t0);
    return true;
}

bool Dflash2Drafter::begin_turn(const int32_t* prompt_ids, int64_t prompt_len, int ring) {
    if (ring < 0 || ring >= kRings) ring = 0;      // defensive: callers map slot -> ring; never out of the pool
    // §343 M4-2b: the old contract demanded the ring cover the caller's whole committed prefix
    // (lcp >= adopt_pos), which a shorter previous conversation can never satisfy - adoption could
    // not fire, and the M4-2 board measured turn_adopts 0 with every turn re-feeding its prompt.
    // The sound rule is the reverse: adopt exactly when the ring's transcript is a TRUE PREFIX of
    // the new turn's cells.  Then have_ctx <= ring size == lcp, no recorded cell sits past the
    // divergence, the epoch (and every adopted K/V slot) stays valid, and the clamped feeds record
    // only the new cells.  §345: the transcript and epoch are per-ring; the return value names
    // which branch ran so the SpecPilot census can count multi-ring adopts.
    // v0.4.5 Stage C1.2: branched-LCP retention.  Adoption no longer demands the pure unbranched
    // append (lcp == rs.toks.size()): a turn that strips a think block or branches after a tool call
    // has 0 < lcp < rs.toks.size() and keeps the shared prefix's K/V.  The discarded branch's recorded
    // cells [lcp, have_ctx) are invalidated on-device (tag := -1, at most two stream-ordered memsets
    // wrapping at most once) BEFORE any later context_run / draft_launch on cs_.  Safety invariant:
    // the kernel only accepts a slot whose tag equals (epoch | position) exactly, so a -1 tag never
    // matches, and a sibling prefix-cache adoption of [lcp, prompt_len) re-records its own cells with
    // the live epoch - it can never match a discarded branch's K/V.
    RingState& rs = rings_[ring];
    int64_t lcp = 0;
    const int64_t want = std::min(prompt_len, (int64_t) rs.toks.size());
    while (lcp < want && rs.toks[(size_t) lcp] == prompt_ids[(size_t) lcp]) ++lcp;
    if (lcp > 0) {
        const RingGeom g = geom_for(ring);
        const int64_t ring_lo = std::max<int64_t>(0, rs.have_ctx - (int64_t) g.slots);
        if (rs.have_ctx == 0 || lcp > ring_lo) {
            bool invalidate_ok = true;
            if (rs.have_ctx > lcp) {
                if (device_ >= 0 && cs_ != nullptr && tag_ != nullptr) {
                    const OnDevice on_device(device_);
                    int64_t* const tb = tagbase(g);
                    const int64_t n_disc = rs.have_ctx - lcp;
                    // Positions [lcp, have_ctx) map to slots [lcp % slots, ...) and wrap at most once
                    // (n_disc < g.slots because lcp > ring_lo); split the fill at the wrap point.
                    const int64_t wrap = ((lcp / (int64_t) g.slots) + 1) * (int64_t) g.slots;
                    const int64_t first_len = std::min(n_disc, wrap - lcp);
                    invalidate_ok = cudaMemsetAsync(tb + (lcp % (int64_t) g.slots), 0xFF,
                                                    (size_t) first_len * sizeof(int64_t), cs_) == cudaSuccess;
                    if (invalidate_ok && n_disc > first_len) {
                        invalidate_ok = cudaMemsetAsync(tb, 0xFF,
                                                        (size_t) (n_disc - first_len) * sizeof(int64_t), cs_) == cudaSuccess;
                    }
                    if (invalidate_ok) tags_invalidated += n_disc;
                } else {
                    invalidate_ok = false;         // no device path to invalidate through: do not adopt
                }
            }
            if (invalidate_ok) {
                rs.have_ctx = std::min<int64_t>(rs.have_ctx, lcp);
                rs.toks.resize((size_t) lcp);
                rs.toks.insert(rs.toks.end(), prompt_ids + lcp, prompt_ids + prompt_len);
                ++turn_adopts;
                return true;
            }
            // memset failed (or no device path): never leave a half-invalidated ring adopted -
            // fall through to the O(1) epoch reset below.
        }
        // Otherwise (lcp == 0 or lcp <= ring_lo, the discarded tail wrapped the whole ring): the
        // existing O(1) reset path below.
    }
    ++turn_resets;
    ++rs.epoch;                                     // O(1): every stale slot of this ring stops matching its tag
    rs.have_ctx = 0;                                // the epoch bump staled every recorded cell of this ring
    rs.toks.clear();
    rs.toks.insert(rs.toks.end(), prompt_ids, prompt_ids + prompt_len);
    return false;
}

void Dflash2Drafter::note_tokens(const int32_t* ids, int64_t n, int64_t pos0, int ring) {
    if (pos0 < 0 || n < 1) return;
    if (ring < 0 || ring >= kRings) ring = 0;      // defensive clamp, as in begin_turn
    RingState& rs = rings_[ring];
    if ((int64_t) rs.toks.size() > pos0) {
        // §343 M4-2b: an adopted prompt already carries these cells - re-walking the prompt window by
        // window must be a no-op, not a truncate-and-reappend (that would chop the transcript back to
        // the window end and break the prefix for every later begin_turn).  Walk the matching run from
        // pos0; only a genuine divergence truncates.
        int64_t keep = pos0;
        while (keep < (int64_t) rs.toks.size() && keep < pos0 + n &&
               rs.toks[(size_t) keep] == ids[(size_t) (keep - pos0)]) ++keep;
        if (keep >= pos0 + n) return;                       // the whole batch is already noted
        rs.toks.resize((size_t) keep);
        rs.toks.insert(rs.toks.end(), ids + (keep - pos0), ids + n);
        return;
    }
    if ((int64_t) rs.toks.size() < pos0) return;    // a gap: the transcript stops being a prefix; leave it (the next begin_turn starts over)
    rs.toks.insert(rs.toks.end(), ids, ids + n);
}

// ---- one draft round ----------------------------------------------------------------------------------------------------

bool Dflash2Drafter::draft_launch_common(int n_new, int64_t pos0, int32_t anchor, std::string& err, int ring,
                                         float temperature, int top_k, float top_p, uint64_t seed) {
    const int64_t s = pos0 + n_new;
    for (int i = 0; i < 8; ++i) { h_meta_[i] = (int32_t) (pos0 + std::min(i, n_new - 1)); h_meta_[8 + i] = (int32_t) (s + i); }
    h_meta_[16] = anchor;
    h_meta_[17] = (int32_t) s;
    h_meta_[18] = rings_[ring].epoch;
    int32_t temp_bits = 0, top_p_bits = 0;
    std::memcpy(&temp_bits, &temperature, sizeof(temp_bits));
    std::memcpy(&top_p_bits, &top_p, sizeof(top_p_bits));
    h_meta_[19] = temp_bits;
    h_meta_[20] = (int32_t) top_k;
    h_meta_[21] = top_p_bits;
    h_meta_[22] = (int32_t) (seed & 0xffffffffull);
    h_meta_[23] = (int32_t) ((seed >> 32) & 0xffffffffull);
    h_meta_[24] = anchor;
    for (int i = 1; i < 8; ++i) h_meta_[24 + i] = idx_.mask_token;
    for (int i = 0; i < kDrafts; ++i) {
        ((volatile int32_t*) h_out_)[i] = -1;
        volatile int32_t* ct = (volatile int32_t*) h_out_ + 32 + i * sk::kDf2TopK;
        volatile float* cq = (volatile float*) h_out_ + 160 + i * sk::kDf2TopK;
        for (int j = 0; j < sk::kDf2TopK; ++j) {
            ct[j] = -1;
            cq[j] = 0.0f;
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    cudaGraphExec_t* slot = multi_ ? &exec_multi_[ring][n_new] : &exec_solo_[n_new];
    if (!*slot) {
        // §345: a multi graph not yet used is captured on first use (the serve path never pre-captures;
        // only the mp1 probe calls prepare_multi).  Capture runs on cs_, stream-ordered after whatever
        // round is already queued, and cudaStreamSynchronize below leaves cs_ drained.
        if (!capture(slot, geom_for(ring), n_new, err)) return false;
    }
    if (cudaGraphLaunch(*slot, cs_) != cudaSuccess) { err = std::string("dflash2 drafter: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    return true;
}

bool Dflash2Drafter::draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, std::string& err, int ring,
                                  float temperature, int top_k, float top_p, uint64_t seed) {
    if (!bound_) { err = "dflash2 drafter: not bound"; return false; }
    if (ring < 0 || ring >= kRings) { err = "dflash2 drafter: ring out of range"; return false; }
    if (n_new < 1 || n_new > kRows) { err = "dflash2 drafter: draft rows out of range"; return false; }
    if (!multi_ && !exec_solo_[n_new]) { err = "dflash2 drafter: prepare() did not capture exec_solo_[" + std::to_string(n_new) + "]"; return false; }
    if (multi_ && !exec_multi_[ring][n_new]) { err = "dflash2 drafter: prepare_multi() did not capture exec_multi_[" + std::to_string(ring) + "][" + std::to_string(n_new) + "]"; return false; }
    const OnDevice on_device(device_);
    const size_t row = (size_t) idx_.taps.size() * (size_t) idx_.N;
    // the graphs read only tap_landing_: copy the committed rows in on cs_, stream-ordered before the launch
    if (cudaMemcpyAsync(tap_landing_, taps_dev, (size_t) n_new * row * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
        err = "dflash2 drafter: the tap rows' copy into the landing";
        return false;
    }
    return draft_launch_common(n_new, pos0, anchor, err, ring, temperature, top_k, top_p, seed);
}

bool Dflash2Drafter::draft_launch_host(const float* taps_host, int n_new, int64_t pos0, int32_t anchor, std::string& err, int ring,
                                       float temperature, int top_k, float top_p, uint64_t seed) {
    if (!bound_) { err = "dflash2 drafter: not bound"; return false; }
    if (ring < 0 || ring >= kRings) { err = "dflash2 drafter: ring out of range"; return false; }
    if (n_new < 1 || n_new > kRows) { err = "dflash2 drafter: draft rows out of range"; return false; }
    if (!multi_ && !exec_solo_[n_new]) { err = "dflash2 drafter: prepare() did not capture exec_solo_[" + std::to_string(n_new) + "]"; return false; }
    if (multi_ && !exec_multi_[ring][n_new]) { err = "dflash2 drafter: prepare_multi() did not capture exec_multi_[" + std::to_string(ring) + "][" + std::to_string(n_new) + "]"; return false; }
    const OnDevice on_device(device_);
    const size_t row = (size_t) idx_.taps.size() * (size_t) idx_.N;
    if (cudaMemcpyAsync(tap_landing_, taps_host, (size_t) n_new * row * 4, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
        err = "dflash2 drafter: the tap rows' upload";
        return false;
    }
    return draft_launch_common(n_new, pos0, anchor, err, ring, temperature, top_k, top_p, seed);
}

bool Dflash2Drafter::draft_finish(int32_t* drafts, float* probs, std::string& err,
                                  int32_t* cand_tok, float* cand_q) {
    const OnDevice on_device(device_);
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2 drafter: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    for (int i = 0; i < kDrafts; ++i) {
        drafts[i] = ((volatile int32_t*) h_out_)[i];
        if (probs) probs[i] = ((volatile float*) h_out_)[16 + i];
        if (cand_tok) {
            const volatile int32_t* ct = (const volatile int32_t*) h_out_ + 32 + i * sk::kDf2TopK;
            for (int j = 0; j < sk::kDf2TopK; ++j) cand_tok[i * sk::kDf2TopK + j] = ct[j];
        }
        if (cand_q) {
            const volatile float* cq = (const volatile float*) h_out_ + 160 + i * sk::kDf2TopK;
            for (int j = 0; j < sk::kDf2TopK; ++j) cand_q[i * sk::kDf2TopK + j] = cq[j];
        }
    }
    ++rounds;
    return true;
}

}  // namespace hydragen
