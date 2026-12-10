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
    if (out.NH != 32 || out.NKV != 8 || out.HD != 128 || out.rank != 256 || out.N != 2560 || out.L > 8 ||
        out.window + 16 > Dflash2Drafter::kRing) {
        err = "df2p: the pack's shape is not the Flash-Next drafter this engine was written for";
        return false;
    }
    if (out.group <= 0) out.group = 64;
    out.data_bytes = total;
    return true;
}

// ---- lifetime ------------------------------------------------------------------------------------------------------

Dflash2Drafter::~Dflash2Drafter() {
    if (device_ < 0) return;
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    for (auto& e : exec_) if (e) cudaGraphExecDestroy(e);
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
    const int nt = (int) std::max<size_t>(idx_.taps.size(), 1);
    bool ok = dev(&d_meta_, 32) &&
              dev(&xq_, sk::native_q8_1_bytes(idx_.N, kRows) + 4096) &&
              dev(&xil_, sk::native_q8_1_il_bytes(idx_.N, kRows) + 4096) &&
              dev(&xqp_, (size_t) 5 * idx_.N * 8 + 4096) && dev(&xdp_, (size_t) 5 * idx_.N / 32 * 8 + 64) &&
              dev(&xqc_, (size_t) 5 * idx_.N * 8 + 4096) && dev(&xdc_, (size_t) 5 * idx_.N / 32 * 8 + 64) &&
              dev(&rt_ctx_, 2 * B * 128) && dev(&rope_inv_, 64) &&
              dev(&fcy_, B * idx_.N) && dev(&kc_, B * idx_.NKV * idx_.HD) && dev(&vc_, B * idx_.NKV * idx_.HD) &&
              dev(&h_, B * idx_.N) && dev(&xn_, B * idx_.N) && dev(&dyn_, B * 640) &&
              dev(&q_, B * idx_.NH * idx_.HD) && dev(&qn_, B * idx_.NH * idx_.HD) &&
              dev(&k_, B * idx_.NKV * idx_.HD) && dev(&v_, B * idx_.NKV * idx_.HD) && dev(&kblk_, B * idx_.NKV * idx_.HD) &&
              dev(&o_, B * idx_.N) && dev(&gate_, B * idx_.I) && dev(&up_, B * idx_.I) && dev(&mlp_, B * idx_.N) &&
              dev(&part_, (size_t) sk::kDf2MaxChunks * 8 * 32 * 130) && dev(&fn_, B * idx_.N) &&
              dev(&topval_, kDrafts * 16) && dev(&toptok_, kDrafts * 16) &&
              dev(&hsel_, kDrafts * (size_t) idx_.rank) &&
              dev(&topscratch_, (size_t) kDrafts * sk::kDf2TopBlocks * sk::kDf2TopK * 2) &&
              dev(&tap_landing_, (size_t) kRows * nt * (size_t) idx_.N);
    for (int l = 0; ok && l < idx_.L; ++l)
        ok = dev(&kring_[l], (size_t) kRing * idx_.NKV * idx_.HD) && dev(&vring_[l], (size_t) kRing * idx_.NKV * idx_.HD);
    if (!ok) { err = "dflash2 drafter: the drafter's buffers do not fit in VRAM"; return false; }
    void* hd = nullptr; void* dd = nullptr;
    if (!mapped(32 * 4, &hd, &dd)) { err = "dflash2 drafter: mapped meta staging"; return false; }
    h_meta_ = (int32_t*) hd;
    m_meta_ = (int32_t*) dd;
    if (!mapped(64 * 4, &hd, &dd)) { err = "dflash2 drafter: mapped output"; return false; }
    h_out_ = (int32_t*) hd;
    out_tok_ = (int32_t*) dd;         // the selector writes its 7 picks here (host-visible through h_out_) ...
    out_prob_ = (float*) dd + 16;     // ... and their probabilities at +16 ints
    rt_blk_ = rt_ctx_ + B * 128;
    cudaMemset(rt_ctx_, 0, 2 * B * 128 * 4);
    sk::df2_rope_inv(idx_.theta, rope_inv_, nullptr);
    if (cudaMalloc((void**) &tag_, (size_t) kRing * 8) != cudaSuccess) { err = "dflash2 drafter: ring tags"; return false; }
    vram_ += (uint64_t) kRing * 8;
    cudaMemset(tag_, 0xff, (size_t) kRing * 8);   // -1: no slot holds a context row yet
    cudaMemset(xqp_, 0, (size_t) 5 * idx_.N * 8 + 4096);
    cudaMemset(xdp_, 0, ((size_t) 5 * idx_.N / 32 * 8 + 64) * 4);
    cudaMemset(xqc_, 0, (size_t) 5 * idx_.N * 8 + 4096);
    cudaMemset(xdc_, 0, ((size_t) 5 * idx_.N / 32 * 8 + 64) * 4);
    for (int l = 0; l < idx_.L; ++l) {
        cudaMemset(kring_[l], 0, (size_t) kRing * idx_.NKV * idx_.HD * 4);
        cudaMemset(vring_[l], 0, (size_t) kRing * idx_.NKV * idx_.HD * 4);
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
    if (head_row_bytes_ == 0) { err = "dflash2 drafter: the bound head exposes no row stride"; return false; }
    const OnDevice on_device(device_);
    std::FILE* f = std::fopen(vocab_file.c_str(), "rb");
    if (!f) { err = "dflash2 drafter: cannot open " + vocab_file; return false; }
    std::vector<int32_t> ids;
    int32_t v;
    while (std::fread(&v, 4, 1, f) == 1) ids.push_back(v);
    std::fclose(f);
    if (ids.empty()) { err = "dflash2 drafter: " + vocab_file + " holds no token ids"; return false; }
    // Gather the subset's head rows out of the bound head once (the same GGUF blocks native_mmvq
    // consumes, so a pruned row is bitwise the full head's row), and run the draft head over those.
    int32_t* dv = nullptr;
    uint8_t* dh = nullptr;
    if (cudaMalloc((void**) &dv, ids.size() * 4) != cudaSuccess ||
        cudaMalloc((void**) &dh, (size_t) ids.size() * head_row_bytes_) != cudaSuccess) {
        if (dv) cudaFree(dv);
        err = "dflash2 drafter: the draft vocabulary's head rows do not fit";
        return false;
    }
    cudaMemcpy(dv, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
    sk::gather_rows((const uint8_t*) head_w_, head_row_bytes_, dv, (int64_t) ids.size(), dh, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaFree(dv); cudaFree(dh);
        err = "dflash2 drafter: the draft vocabulary's row gather";
        return false;
    }
    cudaFree(dv);
    dvocab_ = dv;   // the top-k maps its columns back through this
    dhead_ = dh;
    head_w_ = dhead_;
    const int64_t old_rows = n_dvocab_;
    n_dvocab_ = (int64_t) ids.size();
    // the logits shrink with the head: re-allocate and re-account
    if (logits_) { cudaFree(logits_); vram_ -= (uint64_t) kDrafts * (uint64_t) old_rows * 4; logits_ = nullptr; }
    if (cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) != cudaSuccess) {
        err = "dflash2 drafter: the pruned draft logits do not fit";
        return false;
    }
    vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4 + (uint64_t) ids.size() * 4 + (uint64_t) ids.size() * head_row_bytes_;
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

bool Dflash2Drafter::record_kv(int n, cudaStream_t cs, const void* xq, const float* xd, const int32_t* pos, std::string& err) {
    const int N = idx_.N, NKV = idx_.NKV, HD = idx_.HD;
    try {
        for (int l = 0; l < idx_.L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            gemm({kp.c_str(), vp.c_str()}, {kc_, vc_}, n, cs, xq, xd);
            sk::df2_kv_ring(kc_, vc_, f32at(blob_, idx_, (p + "self_attn.k_norm.weight").c_str()), pos, rt_ctx_,
                            kring_[l], vring_[l], kRing, n, NKV, idx_.eps, cs, tag_, d_meta_ + 18);
            if (fork_) cudaEventRecord(ev_ctx_[l], cs);   // layer l's keys and values are in the ring
        }
    } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}

bool Dflash2Drafter::record_context(const float* taps, int n, cudaStream_t cs, std::string& err, bool rope) {
    const int N = idx_.N;
    const int tap_n = (int) idx_.taps.size() * N;
    try {
        if (rope) sk::df2_rope_table_inv(d_meta_ + 0, n, rope_inv_, rt_ctx_, cs);
        sk::df2_quant_rows(taps, tap_n, n, xqc_, xdc_, cs);
        gemm({"fc.weight"}, {fcy_}, n, cs, xqc_, xdc_);
        sk::df2_rms_quant(fcy_, f32at(blob_, idx_, "hidden_norm.weight"), nullptr, n, N, idx_.eps, xqc_, xdc_, cs);
        if (!record_kv(n, cs, xqc_, xdc_, d_meta_ + 0, err)) return false;
    } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}

bool Dflash2Drafter::record_block(cudaStream_t cs, std::string& err, bool rope) {
    const int B = kRows, N = idx_.N, NH = idx_.NH, NKV = idx_.NKV, HD = idx_.HD, I = idx_.I;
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
            sk::df2_conv_quant(xn_, dyn_, 640, base_a, B, N, idx_.group, xqp_, xdp_, cs);
            gemm({qp.c_str(), kp.c_str(), vp.c_str()}, {q_, k_, v_}, B, cs, xqp_, xdp_);
            sk::df2_norm_rope_qk(q_, k_, f32at(blob_, idx_, (p + "self_attn.q_norm.weight").c_str()),
                                 f32at(blob_, idx_, (p + "self_attn.k_norm.weight").c_str()), rt_blk_, qn_, kblk_,
                                 B, NH, NKV, idx_.eps, cs);
            if (fork_) cudaStreamWaitEvent(cs, ev_ctx_[l], 0);   // this layer's context keys are in the ring
            sk::df2_attention(qn_, kring_[l], vring_[l], kblk_, v_, d_meta_ + 17, kRing, idx_.window, part_, xqp_, xdp_, cs, tag_, d_meta_ + 18);
            gemm({(p + "self_attn.o_proj.weight").c_str()}, {o_}, B, cs, xqp_, xdp_);
            sk::df2_conv_rms_quant(o_, dyn_ + 320, 640, base_a + 2 * N, h_,
                                   f32at(blob_, idx_, (p + "post_attention_layernorm.weight").c_str()), xn_,
                                   B, N, idx_.group, idx_.eps, xqp_, xdp_, cs);
            const float* base_m = f32at(blob_, idx_, (p + "mlp_conv.base_kernel").c_str());
            const std::string mp = p + "mlp_conv.kernel_projection.weight";
            const std::string gp = p + "mlp.gate_proj.weight", up = p + "mlp.up_proj.weight";
            gemm({mp.c_str()}, {dyn_}, B, cs, xqp_, xdp_);
            sk::df2_conv_quant(xn_, dyn_, 640, base_m, B, N, idx_.group, xqp_, xdp_, cs);
            gemm({gp.c_str(), up.c_str()}, {gate_, up_}, B, cs, xqp_, xdp_);
            sk::df2_swiglu_quant(gate_, up_, B, I, xqp_, xdp_, cs);
            gemm({(p + "mlp.down_proj.weight").c_str()}, {mlp_}, B, cs, xqp_, xdp_);
            // the next layer's input norm; after the last layer the final norm -> fn_, the rows the head reads
            const std::string next_gamma = l + 1 < idx_.L ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            sk::df2_conv_rms_quant(mlp_, dyn_ + 320, 640, base_m + 2 * N, h_, f32at(blob_, idx_, next_gamma.c_str()),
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
        sk::df2_select(hsel_, topval_, toptok_, reinterpret_cast<const uint16_t*>(blob_ + pred->off),
                       reinterpret_cast<const uint16_t*>(blob_ + succ->off), idx_.rank, ndraft_, d_meta_ + 16,
                       out_tok_, out_prob_, cs, pred->dtype == "q4_0");
    } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}

// ---- graphs ----------------------------------------------------------------------------------------------------------

bool Dflash2Drafter::capture(int n, std::string& err) {
    if (exec_[n]) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "dflash2 drafter: begin capture"; return false; }
    sk::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
    sk::df2_rope_table_inv(d_meta_, 16, rope_inv_, rt_ctx_, cs_);   // the context rows' and the block's tables in one launch, before the split
    // v007 wait-node law (counted the way composition.cpp:1378 counts the decode graph's nodes): a captured
    // graph must carry NO event/wait-class node.  A cs2_ fork/join inside the capture would land exactly such
    // nodes (EventRecord/EventWaitHandle), so the graphs are captured single-stream on cs_: record_context,
    // record_block, the selector fork and the head all replay in one launch, kernel/memcpy/memset nodes only.
    // The cs2_ machinery stays for the eager paths; fork_ stays false for the whole capture.
    fork_ = false;
    bool ok = record_context(tap_landing_, n, cs_, err, false);
    if (ok) ok = record_block(cs_, err, false);
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) { if (graph) cudaGraphDestroy(graph); return false; }
    if (ce != cudaSuccess || cudaGraphInstantiate(&exec_[n], graph, 0) != cudaSuccess) {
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
    cudaGraphUpload(exec_[n], cs_);
    cudaStreamSynchronize(cs_);
    return true;
}

bool Dflash2Drafter::prepare(std::string& err) {
    if (!bound_) { err = "dflash2 drafter: not bound"; return false; }
    const OnDevice on_device(device_);
    const Clock::tp t0 = Clock::now();
    for (int i = 0; i < 8; ++i) h_meta_[i] = i;   // valid positions while the capture runs the kernels' parameter checks
    for (int n = 1; n <= kRows; ++n)
        if (!capture(n, err)) return false;
    ms_capture = Clock::ms_since(t0);
    return true;
}

// ---- the context ring --------------------------------------------------------------------------------------------------

bool Dflash2Drafter::context_run(const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    const int tap_n = (int) idx_.taps.size() * idx_.N;
    for (int64_t r0 = 0; r0 < n; r0 += kRows) {
        const int m = (int) std::min<int64_t>(kRows, n - r0);
        for (int i = 0; i < m; ++i) h_meta_[i] = (int32_t) (pos0 + r0 + i);
        h_meta_[18] = epoch_;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        sk::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        if (!record_context(taps_dev + (size_t) r0 * (size_t) tap_n, m, cs_, err, true)) return false;
        if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2 drafter: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    }
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
    ctx_rows += n;
    return true;
}

bool Dflash2Drafter::context_from_dev(const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    if (!bound_) { err = "dflash2 drafter: not bound"; return false; }
    if (n < 1 || pos0 < 0) { err = "dflash2 drafter: context rows out of range"; return false; }
    // §343 M4-2b: clamp.  Rows the ring already covers (from an adopted earlier turn) are skipped; the
    // tap row stride is (n_taps * N) f32.  Without this, an adopted prompt would be re-recorded whole
    // and the adoption would save nothing but the epoch bump.
    if (pos0 < have_ctx_) {
        const int64_t skip = std::min(n, have_ctx_ - pos0);
        taps_dev += (size_t) skip * (size_t) idx_.taps.size() * (size_t) idx_.N;
        pos0 += skip; n -= skip;
    }
    if (n < 1) return true;
    const Clock::tp t0 = Clock::now();
    const bool ok = context_run(taps_dev, n, pos0, err);
    ms_ctx += Clock::ms_since(t0);
    return ok;
}

bool Dflash2Drafter::context_from_host(const float* taps_host, int64_t n, int64_t pos0, std::string& err) {
    if (!bound_) { err = "dflash2 drafter: not bound"; return false; }
    if (n < 1 || pos0 < 0) { err = "dflash2 drafter: context rows out of range"; return false; }
    const OnDevice on_device(device_);
    const Clock::tp t0 = Clock::now();
    const size_t row = (size_t) idx_.taps.size() * (size_t) idx_.N;
    // §343 M4-2b: same clamp as context_from_dev - the adopted prefix's rows are already in the ring.
    if (pos0 < have_ctx_) {
        const int64_t skip = std::min(n, have_ctx_ - pos0);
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
        if (!context_run(tap_landing_, m, pos0 + r0, err)) { ms_ctx += Clock::ms_since(t0); return false; }
    }
    ms_ctx += Clock::ms_since(t0);
    return true;
}

void Dflash2Drafter::begin_turn(const int32_t* prompt_ids, int64_t prompt_len) {
    // §343 M4-2b: the old contract demanded the ring cover the caller's whole committed prefix
    // (lcp >= adopt_pos), which a shorter previous conversation can never satisfy - adoption could
    // not fire, and the M4-2 board measured turn_adopts 0 with every turn re-feeding its prompt.
    // The sound rule is the reverse: adopt exactly when the ring's transcript is a TRUE PREFIX of
    // the new turn's cells.  Then have_ctx_ <= ring size == lcp, no recorded cell sits past the
    // divergence, the epoch (and every adopted K/V slot) stays valid, and the clamped feeds record
    // only the new cells.
    int64_t lcp = 0;
    const int64_t want = std::min(prompt_len, (int64_t) ring_toks_.size());
    while (lcp < want && ring_toks_[(size_t) lcp] == prompt_ids[(size_t) lcp]) ++lcp;
    if (lcp > 0 && lcp == (int64_t) ring_toks_.size()) {
        ++turn_adopts;
        ring_toks_.insert(ring_toks_.end(), prompt_ids + lcp, prompt_ids + prompt_len);
    } else {
        ++turn_resets;
        ++epoch_;                                       // O(1): every stale slot of every layer stops matching its tag
        have_ctx_ = 0;                                  // the epoch bump staled every recorded cell
        ring_toks_.clear();
        ring_toks_.insert(ring_toks_.end(), prompt_ids, prompt_ids + prompt_len);
    }
}

void Dflash2Drafter::note_tokens(const int32_t* ids, int64_t n, int64_t pos0) {
    if (pos0 < 0 || n < 1) return;
    if ((int64_t) ring_toks_.size() > pos0) {
        // §343 M4-2b: an adopted prompt already carries these cells - re-walking the prompt window by
        // window must be a no-op, not a truncate-and-reappend (that would chop the transcript back to
        // the window end and break the prefix for every later begin_turn).  Walk the matching run from
        // pos0; only a genuine divergence truncates.
        int64_t keep = pos0;
        while (keep < (int64_t) ring_toks_.size() && keep < pos0 + n &&
               ring_toks_[(size_t) keep] == ids[(size_t) (keep - pos0)]) ++keep;
        if (keep >= pos0 + n) return;                       // the whole batch is already noted
        ring_toks_.resize((size_t) keep);
        ring_toks_.insert(ring_toks_.end(), ids + (keep - pos0), ids + n);
        return;
    }
    if ((int64_t) ring_toks_.size() < pos0) return;    // a gap: the transcript stops being a prefix; leave it (the next begin_turn starts over)
    ring_toks_.insert(ring_toks_.end(), ids, ids + n);
}

// ---- one draft round ----------------------------------------------------------------------------------------------------

bool Dflash2Drafter::draft_launch_common(int n_new, int64_t pos0, int32_t anchor, std::string& err) {
    const int64_t s = pos0 + n_new;
    for (int i = 0; i < 8; ++i) { h_meta_[i] = (int32_t) (pos0 + std::min(i, n_new - 1)); h_meta_[8 + i] = (int32_t) (s + i); }
    h_meta_[16] = anchor;
    h_meta_[17] = (int32_t) s;
    h_meta_[18] = epoch_;
    h_meta_[24] = anchor;
    for (int i = 1; i < 8; ++i) h_meta_[24 + i] = idx_.mask_token;
    for (int i = 0; i < kDrafts; ++i) ((volatile int32_t*) h_out_)[i] = -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (cudaGraphLaunch(exec_[n_new], cs_) != cudaSuccess) { err = std::string("dflash2 drafter: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    return true;
}

bool Dflash2Drafter::draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
    if (!bound_) { err = "dflash2 drafter: not bound"; return false; }
    if (n_new < 1 || n_new > kRows) { err = "dflash2 drafter: draft rows out of range"; return false; }
    if (!exec_[n_new]) { err = "dflash2 drafter: prepare() did not capture exec_[" + std::to_string(n_new) + "]"; return false; }
    const OnDevice on_device(device_);
    const size_t row = (size_t) idx_.taps.size() * (size_t) idx_.N;
    // the graphs read only tap_landing_: copy the committed rows in on cs_, stream-ordered before the launch
    if (cudaMemcpyAsync(tap_landing_, taps_dev, (size_t) n_new * row * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
        err = "dflash2 drafter: the tap rows' copy into the landing";
        return false;
    }
    return draft_launch_common(n_new, pos0, anchor, err);
}

bool Dflash2Drafter::draft_launch_host(const float* taps_host, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
    if (!bound_) { err = "dflash2 drafter: not bound"; return false; }
    if (n_new < 1 || n_new > kRows) { err = "dflash2 drafter: draft rows out of range"; return false; }
    if (!exec_[n_new]) { err = "dflash2 drafter: prepare() did not capture exec_[" + std::to_string(n_new) + "]"; return false; }
    const OnDevice on_device(device_);
    const size_t row = (size_t) idx_.taps.size() * (size_t) idx_.N;
    if (cudaMemcpyAsync(tap_landing_, taps_host, (size_t) n_new * row * 4, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
        err = "dflash2 drafter: the tap rows' upload";
        return false;
    }
    return draft_launch_common(n_new, pos0, anchor, err);
}

bool Dflash2Drafter::draft_finish(int32_t* drafts, float* probs, std::string& err) {
    const OnDevice on_device(device_);
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2 drafter: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    for (int i = 0; i < kDrafts; ++i) {
        drafts[i] = ((volatile int32_t*) h_out_)[i];
        if (probs) probs[i] = ((volatile float*) h_out_)[16 + i];
    }
    ++rounds;
    return true;
}

}  // namespace hydragen
