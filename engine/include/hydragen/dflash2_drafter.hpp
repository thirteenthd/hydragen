// engine/include/hydragen/dflash2_drafter.hpp - the §343 M4-2 clean-sheet DFlash2 drafter for the v2 core.
//
// CLEAN-SHEET BOUNDARY LAW (ledger 343): this class is a fresh implementation in hydragen:: over the
// STANDALONE strata_kernels (strata/kernels/dflash2.hpp, native_mmvq.hpp, elementwise.hpp,
// verify_kernels.hpp) and the v2 ModelCore's own NativeEmbed/NativeHead.  It never links, includes at
// link time, or calls strata::core::Dflash2Drafter, strata_engine, generate.cpp, verify.cpp or mtp.cpp.
// engine/src/core/dflash2.cpp and include/strata/core/dflash2.hpp were read as READ-ONLY documentation
// of the DF2P v1 pack format and the kernel call sequence; nothing from them enters this target.
//
// What it is: a 5-layer draft transformer (hidden 2560, 32 q heads / 8 kv heads x 128, inter 7680, a
// 2048-window non-causal attention over a K/V ring, dynamic 2-tap convolutions, a candidate selector)
// that turns the target model's taps at {5,15,25,35,45} into 7 draft tokens per round on one CUDA graph.
// The round runs on its own high-priority stream beside the verifier's stream; the graphs are captured
// once per committed-row count n = 1..8 over the drafter's OWN tap landing buffer, so a launch never
// depends on where the caller's taps live: draft_launch copies the rows in, then replays.
//
// Ring continuity is O(1): every context row is stamped (epoch << 32 | position) and the attention
// ignores a slot whose stamp is not the position it expects.  A new conversation turn whose prefix the
// ring still holds keeps the epoch (truncate the transcript, keep the K/V); anything else bumps the
// epoch - one integer, and every stale slot of every layer is invisible at once.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace strata::core { class NativeEmbed; class NativeHead; }

namespace hydragen {

/// One parsed DF2P v1 pack: the cfg scalars and the tensor table (offsets into the pack's data blob).
/// Split out of Dflash2Drafter::load so the index parser is unit-testable with no GPU and no real pack.
struct Df2PackIndex {
    struct Tensor {
        std::string name, dtype;
        int64_t rows = 0, cols = 0;
        uint64_t off = 0, bytes = 0;
    };
    int N = 0, L = 0, NH = 0, NKV = 0, HD = 0, I = 0, window = 0;
    int group = 64, rank = 0, mask_token = 0;
    float theta = 1e7f, eps = 1e-6f;
    int64_t vocab = 0;
    std::vector<int> taps;
    std::vector<Tensor> tensors;
    uint64_t data_bytes = 0;                       // the blob size the index implies
    const Tensor* find(const std::string& name) const {
        for (const Tensor& t : tensors) if (t.name == name) return &t;
        return nullptr;
    }
};

/// Parse a DF2P v1 index (the first 12 + index_len bytes of the pack).  Validates the shapes the v2
/// drafter was written for (32 q heads, 8 kv heads, head_dim 128, rank 256, hidden 2560, L <= 8).
bool df2_parse_index(const uint8_t* head, size_t head_bytes, Df2PackIndex& out, std::string& err);

/// The drafter.  Lifetime: construct, load(pack), bind_native(model.embed(), model.head()) (or
/// bind_vocab for the pruned-head comparison row), prepare() (captures the graphs), then
/// begin_turn / context_from_host / context_from_dev / draft_launch / draft_finish per round.
class Dflash2Drafter {
public:
    static constexpr int kRows = 8;             ///< context rows per update, and the block's row count
    static constexpr int kDrafts = 7;           ///< drafts per round (block rows 1..7)
    static constexpr int kRing2048 = 2048;      ///< the attention window's row count
    static constexpr int kRing = 2064;          ///< ring slots (> window + kRows)

    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// Read the pack, tile its Q4_0/Q8_0 matrices into the df2_gemm layout (the selector's codebooks
    /// stay in raw block order), upload, allocate the drafter's buffers, create its streams.
    bool load(const std::string& path, int device, std::string& err);

    /// Bind the TARGET's own embedding table and output head (the default: 0 MiB of duplicate head).
    /// The head must be resident on the drafter's device (the v2 serve's NativeHead always is).
    bool bind_native(strata::core::NativeEmbed& embed, const strata::core::NativeHead& head, int64_t n_vocab, std::string& err);
    /// The non-binding comparison row: gather a vocabulary subset's head rows (ids read from a
    /// little-endian int32 file) out of the bound head and run the draft head over those rows only.
    bool bind_vocab(const std::string& vocab_file, std::string& err);

    const std::vector<int>& tap_layers() const { return idx_.taps; }
    int hidden() const { return idx_.N; }
    int64_t ctx_window() const { return idx_.window; }   // the drafter's attention window (2048)
    size_t tap_row_floats() const { return (size_t) idx_.taps.size() * (size_t) idx_.N; }
    int64_t vram_bytes() const { return vram_; }
    bool loaded() const { return blob_ != nullptr; }
    bool bound() const { return bound_; }
    int ndraft() const { return ndraft_; }

    /// Capture exec_[n] for n = 1..8 over the drafter's tap_landing_ (call after bind, before rounds).
    bool prepare(std::string& err);

    // ---- the context ring ----------------------------------------------------------------------------
    /// Feed prompt/committed tap rows into the ring.  `taps_host` rows are (n_taps * N) f32 each; the
    /// copy into tap_landing_ and the record run in chunks of <= kRows.  Both entry points are
    /// synchronous (they drain cs_ before returning) so the caller's tap storage is free afterwards.
    /// §343 M4-2b: both entry points clamp.  Rows already covered by the ring (pos0 < have_ctx_) are
    /// skipped - after a begin_turn adoption the prompt's adopted prefix must not be re-recorded.
    bool context_from_host(const float* taps_host, int64_t n, int64_t pos0, std::string& err);
    bool context_from_dev(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);

    /// A new conversation turn (§343 M4-2b).  Adoption is the ring's transcript being a TRUE PREFIX of
    /// the new turn's cells: every cell the ring's K/V covers was computed from the same token ids, so
    /// the epoch stays and the feeds skip what is adopted (context_from_* clamp below have_ctx_).  Any
    /// other turn bumps the epoch - O(1), every stale slot of every layer stops matching its tag - and
    /// clears have_ctx_, because the epoch bump makes every recorded cell stale.
    void begin_turn(const int32_t* prompt_ids, int64_t prompt_len);
    /// Note the committed decode tokens (the transcript the next begin_turn takes its LCP against).
    void note_tokens(const int32_t* ids, int64_t n, int64_t pos0);
    /// Drop the ring (a multi-stream window interrupts a single-stream draft lineage).
    void invalidate_ring() { ++epoch_; have_ctx_ = 0; ring_toks_.clear(); ++ring_invalidations; }

    // ---- one draft round ------------------------------------------------------------------------------
    /// Launch the round on cs_: copy the n_new committed rows' taps (device pointer, or the drafter's
    /// own landing for a host-fed caller) into tap_landing_, then replay exec_[n_new].  The block's
    /// anchor token sits at position pos0 + n_new.  Asynchronous: draft_finish collects.
    bool draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, std::string& err);
    /// The host-fed variant (a bulk-captured prompt's last row): copy the row H2D into tap_landing_.
    bool draft_launch_host(const float* taps_host, int n_new, int64_t pos0, int32_t anchor, std::string& err);
    /// Drain cs_ and read the 7 picks + their selector probabilities out of the mapped output.
    bool draft_finish(int32_t* drafts, float* probs, std::string& err);

    // census counters (the serve's draft line reads these)
    int64_t rounds = 0;
    double ms_draft = 0.0, ms_ctx = 0.0, ms_capture = 0.0;
    int64_t ctx_rows = 0;
    int64_t graph_nodes = 0;        // nodes across exec_[1..8] (the d1 graph census)
    int64_t graph_wait_nodes = 0;   // wait-class nodes; the v007 law says this must be 0
    // §343 M4-2 ring-continuity census: begin_turn adopt vs epoch-bump, and the multi-slot latch.
    int64_t turn_adopts = 0, turn_resets = 0, ring_invalidations = 0;

private:
    bool alloc(std::string& err);
    bool make_streams(std::string& err);
    void gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols,
              cudaStream_t cs, const void* xq, const float* xd);
    bool record_kv(int n, cudaStream_t cs, const void* xq, const float* xd, const int32_t* pos, std::string& err);
    bool record_context(const float* taps, int n, cudaStream_t cs, std::string& err, bool rope);
    bool record_block(cudaStream_t cs, std::string& err, bool rope);
    bool capture(int n, std::string& err);
    bool context_run(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    bool draft_launch_common(int n_new, int64_t pos0, int32_t anchor, std::string& err);

    struct EmbedFn {
        strata::core::NativeEmbed* e = nullptr;
        void operator()(const int32_t* tok, int n, float* out, cudaStream_t cs) const;
    };

    int device_ = -1;
    Df2PackIndex idx_;
    uint8_t* blob_ = nullptr;                      // the pack's data blob (tiled in place)
    bool q4_ = false;                              // the pack's matrices are Q4_0

    // bound head / embed
    EmbedFn embed_;
    const void* head_w_ = nullptr;
    int head_type_ = -1;
    size_t head_row_bytes_ = 0;
    int64_t n_dvocab_ = 0;
    int32_t* dvocab_ = nullptr;                    // the vocab subset's id map (null: the full head)
    uint8_t* dhead_ = nullptr;                     // its gathered rows (null: the target's own head)
    int ndraft_ = kDrafts;
    bool bound_ = false;

    // streams / graphs
    cudaStream_t cs_ = nullptr, cs2_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;
    cudaEvent_t ev_ctx_[8] = {}, ev_hs_[2] = {};
    cudaGraphExec_t exec_[9] = {};                 // exec_[n] for n = 1..8
    bool fork_ = false;                            // set only while capturing the fork/join body

    // device buffers (the reference's names, kept so the kernel call sequence reads against the docs)
    int32_t* d_meta_ = nullptr;                    // [0..7] ctx pos, [8..15] block pos, 16 anchor, 17 s, 18 epoch, 24..31 block toks
    int32_t* m_meta_ = nullptr;                    // the mapped host meta's device alias
    int32_t* h_meta_ = nullptr;                    // pinned mapped host meta
    int32_t* h_out_ = nullptr;                     // pinned mapped output: 7 picks, probs at +16 ints
    int32_t* out_tok_ = nullptr;                   // h_out_'s device alias
    float* out_prob_ = nullptr;
    uint8_t* xq_ = nullptr;  float* xd_ = nullptr; // the head's q8_1 activations
    uint8_t* xil_ = nullptr;                       // its interleaved copy (native_mmvq_il)
    uint8_t* xqp_ = nullptr; float* xdp_ = nullptr;  // block scratch (planar q8)
    uint8_t* xqc_ = nullptr; float* xdc_ = nullptr;  // context scratch (planar q8)
    float* rt_ctx_ = nullptr;                      // ctx rope table (and at +kRows*128, the block's)
    float* rt_blk_ = nullptr;
    double* rope_inv_ = nullptr;
    float* fcy_ = nullptr, *kc_ = nullptr, *vc_ = nullptr;
    float* h_ = nullptr, *xn_ = nullptr, *dyn_ = nullptr;
    float* q_ = nullptr, *qn_ = nullptr, *k_ = nullptr, *v_ = nullptr, *kblk_ = nullptr, *o_ = nullptr;
    float* gate_ = nullptr, *up_ = nullptr, *mlp_ = nullptr, *part_ = nullptr, *fn_ = nullptr;
    float* logits_ = nullptr;
    float* topval_ = nullptr; int32_t* toptok_ = nullptr; uint32_t* topscratch_ = nullptr;
    float* hsel_ = nullptr;
    float* tap_landing_ = nullptr;                 // kRows * n_taps * N: the graphs' only tap source
    float* kring_[8] = {}; float* vring_[8] = {};  // per-layer context rings (kRing slots)
    int64_t* tag_ = nullptr;                       // per-slot (epoch << 32 | position)

    int32_t epoch_ = 1;
    int64_t have_ctx_ = 0;                         // highest position + 1 the ring covers
    std::vector<int32_t> ring_toks_;               // the transcript the ring was filled for

    uint64_t vram_ = 0;
};

}  // namespace hydragen
