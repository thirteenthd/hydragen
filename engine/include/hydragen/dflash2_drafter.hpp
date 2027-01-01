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
//
// §345 M4-3B: the ring is a PARTITIONED POOL.  Solo mode (one conversation on the card) keeps the
// M4-3A posture exactly: ring 0 spans 2064 pool slots with the pack's 2048 window, and exec_solo_[1..8]
// carry byte-identical kernel parameters to the 344 graphs.  Multi mode (2..4 conversations) splits the
// same 2112-slot pool into 4 non-overlapping 528-slot rings (window 512), each with its own RingState
// (epoch / have_ctx / transcript / owner) and lazily captured exec_multi_[ring][1..8].  The split is
// pure pointer arithmetic: df2_kv_ring and df2_attention take the ring base, the slot count and the tag
// base as arguments, so ring r is kring_[l] + r*528*row, tag_ + r*528 - no kernel change, no GPU
// memset.  set_multi_mode(bool) bumps every ring's epoch and clears its bookkeeping in O(1).
#pragma once

#include "hydragen/drafter_adapter.hpp"

#include <algorithm>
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
    // The family law's two fixed counts (v0.3.3 Stage A): the conv is two-tap and the block is Dflash2Drafter::kRows
    // (== kDf2Rows) rows.  Both are REQUIRED in the index (Ruling 1, msg_43c89c18b06d): df2_parse_index refuses a pack
    // that omits either one by name, because dflash2_pack.py has always emitted both and the shipped pack carries both,
    // so a missing key means a hand-edited or foreign index rather than an old pack.
    int conv_kernel = 0, block = 0;
    bool has_conv_kernel = false, has_block = false;
    // The conv scratch geometry, derived once at parse time from the pack's own conv_group (Ruling: the drafter's
    // dyn_ row must equal kernel_projection.weight's output width, which is 4 * (N / conv_group) rows - 640/320 for
    // Flash-Next at conv_group 16, 512/256 for Qwen4-35B-A3B, and exact for any accepted group).  Every consumer
    // reads these instead of re-deriving N / 4, so the gemm's write stride and the conv kernels' read stride cannot
    // drift apart.
    int dyn_stride = 0, dyn_half = 0;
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

/// Parse a DF2P v1 index (the first 12 + index_len bytes of the pack).  Validates the accepted DFlash2 family
/// (v0.3.3 Stage A): hidden N a positive multiple of 512 up to 3072, inter I a positive multiple of 512,
/// GQA = NH / NKV in {4, 8}, head_dim 128, rank 256, L <= 8, window + 16 <= kRing, the pack's conv_group
/// against the derived scratch row (dyn_stride = N / 4, half = N / 8), the family law's fixed counts (conv_kernel
/// == 2, block == kDf2Rows; a pack leaving either out takes the law's value), a non-empty tap list whose
/// taps.size() * N fits the int range the kernels' tap_n uses, and fc.weight's column count against that tap row
/// width.  A rejection names the offending field.
bool df2_parse_index(const uint8_t* head, size_t head_bytes, Df2PackIndex& out, std::string& err);

/// The drafter.  Lifetime: construct, load(pack), bind_native(model.embed(), model.head()) (or
/// bind_vocab for the pruned-head comparison row), prepare() (captures the graphs), then
/// begin_turn / context_from_host / context_from_dev / draft_launch / draft_finish per round.
class Dflash2Drafter {
public:
    static constexpr int kRows = 8;             ///< context rows per update, and the block's row count
    static constexpr int kDrafts = 7;           ///< drafts per round (block rows 1..7)
    static constexpr int kRing2048 = 2048;      ///< the attention window's row count
    static constexpr int kRing = 2064;          ///< solo ring slots (> window + kRows)
    // §345 M4-3B: the partitioned pool.  4 x 528 = 2112 slots (86.5 MiB of K/V rings, +2.0 MiB over the
    // 2064-slot 84.5 MiB solo ring).  Solo mode uses pool slots [0, 2064) exactly as 344 did; multi mode
    // uses ring r = pool slots [r*528, (r+1)*528) with a 512 window (> window + kRows law again).
    static constexpr int kRings = 4;            ///< multi-mode rings
    static constexpr int kRingPool = 2112;      ///< pool slots (4 x 528)
    static constexpr int kRingMulti = 528;      ///< per-ring slots in multi mode
    static constexpr int kWindowMulti = 512;    ///< per-ring attention window in multi mode

    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// Read the pack, tile its Q4_0/Q8_0 matrices into the df2_gemm layout (the selector's codebooks
    /// stay in raw block order), upload, allocate the drafter's buffers, create its streams.
    bool load(const std::string& path, int device, std::string& err);

    /// M18-B: hot-reload weights from an identically-shaped DF2P pack in place with 0 B persistent
    /// VRAM delta and zero CUDA graph recaptures.
    bool reload_weights(const std::string& path, std::string& err);

    /// Read-only accessors for DrafterTrainer.
    const Df2PackIndex& pack_index() const { return idx_; }
    int device_ordinal() const { return device_; }

    /// Copy an f32 tensor from the live device pack blob to host memory.
    bool copy_f32_tensor_to_host(const std::string& name, std::vector<float>& out, std::string& err) const;

    /// Copy raw tensor bytes from the live device pack blob to host memory.
    bool copy_tensor_bytes_to_host(const std::string& name, std::vector<uint8_t>& out, std::string& err) const;

    /// M18-B: last-layer activations captured synchronously for DrafterTrainer step-0 parity and
    /// low-rank fine-tuning.
    struct LastLayerFeatures {
        std::vector<float> h_final_base;   // [kRows * N] final h_ after layer L-1 conv_rms_quant
        std::vector<float> fn_ref;         // [kDrafts * N] exact fn_ + N output from Dflash2Drafter
        std::vector<float> swiglu_act;     // [kRows * I] exact silu(gate_) * up_ feeding layers.{L-1}.mlp.down_proj
        std::vector<float> attn_act;       // [kRows * NH * HD] exact dequantized (xqp_, xdp_) feeding layers.{L-1}.self_attn.o_proj
        std::vector<float> dyn_m_half;     // [kRows * dyn_half] MLP residual conv dynamic terms
        std::vector<float> dyn_a_half;     // [kRows * dyn_half] Attn residual conv dynamic terms
    };

    /// Run the exact record_block layer loop synchronously on cs_ (assuming context rows 0..anchor_pos-1
    /// were already fed via context_from_host) and extract layer L-1 features and final outputs.
    bool extract_last_layer_features(int64_t anchor_pos, int32_t anchor_tok,
                                     LastLayerFeatures& out, std::string& err, int ring = 0);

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

    /// Capture exec_solo_[n] for n = 1..8 over the drafter's tap_landing_ (call after bind, before
    /// rounds).  Byte-identical to the §343/§344 posture: same kernel parameters, same graph census.
    bool prepare(std::string& err);
    /// §345: capture exec_multi_[r][n] for r = 0..3, n = 1..4 eagerly (the gate-3 mp1 probe).  The
    /// serve path does NOT call this: it captures each multi graph lazily at its first draft_launch.
    bool prepare_multi(std::string& err);

    // ---- the context ring ----------------------------------------------------------------------------
    /// Feed prompt/committed tap rows into the ring.  `taps_host` rows are (n_taps * N) f32 each; the
    /// copy into tap_landing_ and the record run in chunks of <= kRows.  Both entry points are
    /// synchronous (they drain cs_ before returning) so the caller's tap storage is free afterwards.
    /// §343 M4-2b: both entry points clamp.  Rows already covered by the ring (pos0 < have_ctx_) are
    /// skipped - after a begin_turn adoption the prompt's adopted prefix must not be re-recorded.
    /// §345: the ring-indexed overloads address one pool ring; the old signatures are ring-0 calls.
    bool context_from_host(const float* taps_host, int64_t n, int64_t pos0, std::string& err, int ring);
    bool context_from_dev(const float* taps_dev, int64_t n, int64_t pos0, std::string& err, int ring);
    bool context_from_host(const float* taps_host, int64_t n, int64_t pos0, std::string& err) {
        return context_from_host(taps_host, n, pos0, err, 0);
    }
    bool context_from_dev(const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
        return context_from_dev(taps_dev, n, pos0, err, 0);
    }

    /// A new conversation turn (§343 M4-2b).  Adoption is the ring's transcript being a TRUE PREFIX of
    /// the new turn's cells: every cell the ring's K/V covers was computed from the same token ids, so
    /// the epoch stays and the feeds skip what is adopted (context_from_* clamp below have_ctx_).  Any
    /// other turn bumps the epoch - O(1), every stale slot of every layer stops matching its tag - and
    /// clears have_ctx_, because the epoch bump makes every recorded cell stale.  §345: returns true on
    /// adoption (epoch kept) so the serve's SpecPilot census can count multi-ring adopts.
    bool begin_turn(const int32_t* prompt_ids, int64_t prompt_len, int ring);
    bool begin_turn(const int32_t* prompt_ids, int64_t prompt_len) { return begin_turn(prompt_ids, prompt_len, 0); }
    /// Note the committed decode tokens (the transcript the next begin_turn takes its LCP against).
    void note_tokens(const int32_t* ids, int64_t n, int64_t pos0, int ring);
    void note_tokens(const int32_t* ids, int64_t n, int64_t pos0) { note_tokens(ids, n, pos0, 0); }
    /// Drop the ring (a multi-stream window interrupts a single-stream draft lineage).
    void invalidate_ring(int ring) {
        ++rings_[ring].epoch; rings_[ring].have_ctx = 0; rings_[ring].toks.clear(); ++ring_invalidations;
    }
    void invalidate_ring() { invalidate_ring(0); }

    // ---- §345 M4-3B: the partitioned pool's mode --------------------------------------------------------
    /// The per-ring bookkeeping.  epoch_ is the tag's high word; have_ctx the highest position + 1 the
    /// ring covers; toks the transcript the ring was filled for; owner_slot_id the serve slot the ring
    /// was last assigned to (-1: unowned).  All host-side: a mode switch touches no device byte.
    struct RingState {
        int32_t epoch = 1;
        int64_t have_ctx = 0;
        std::vector<int32_t> toks;
        int owner_slot_id = -1;
    };
    /// O(1) mode switch: bump every ring's epoch, clear have_ctx/transcript, no GPU memset.  Solo mode
    /// legalizes ring 0 only (the 2064-slot big ring); multi mode legalizes rings 0..3 (528 each).
    void set_multi_mode(bool multi);
    bool multi_mode() const { return multi_; }
    const RingState& ring_state(int ring) const { return rings_[ring]; }
    void set_ring_owner(int ring, int slot_id) { rings_[ring].owner_slot_id = slot_id; }

    // ---- one draft round ------------------------------------------------------------------------------
    /// Launch the round on cs_: copy the n_new committed rows' taps (device pointer, or the drafter's
    /// own landing for a host-fed caller) into tap_landing_, then replay the ring's exec_[n_new].  The
    /// block's anchor token sits at position pos0 + n_new.  Asynchronous: draft_finish collects.
    /// §345: a multi-ring launch replays exec_multi_[ring][n_new], captured lazily on first use.
    bool draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, std::string& err, int ring,
                      float temperature = 0.0f, int top_k = -1, float top_p = 1.0f, uint64_t seed = 0);
    /// The host-fed variant (a bulk-captured prompt's last row): copy the row H2D into tap_landing_.
    bool draft_launch_host(const float* taps_host, int n_new, int64_t pos0, int32_t anchor, std::string& err, int ring,
                           float temperature = 0.0f, int top_k = -1, float top_p = 1.0f, uint64_t seed = 0);
    bool draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
        return draft_launch(taps_dev, n_new, pos0, anchor, err, 0);
    }
    bool draft_launch_host(const float* taps_host, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
        return draft_launch_host(taps_host, n_new, pos0, anchor, err, 0);
    }
    /// Drain cs_ and read the 7 picks + their selector probabilities (and optional 7 x 16 proposal distributions)
    /// out of the mapped output.  When non-null, `cand_tok` and `cand_q` each hold kDrafts * 16 elements.
    bool draft_finish(int32_t* drafts, float* probs, std::string& err,
                      int32_t* cand_tok = nullptr, float* cand_q = nullptr);

    // census counters (the serve's draft line reads these)
    int64_t rounds = 0;
    double ms_draft = 0.0, ms_ctx = 0.0, ms_capture = 0.0;
    int64_t ctx_rows = 0;
    int64_t graph_nodes = 0;        // nodes across every captured graph (the d1 graph census)
    int64_t graph_wait_nodes = 0;   // wait-class nodes; the v007 law says this must be 0
    // §343 M4-2 ring-continuity census: begin_turn adopt vs epoch-bump, and the multi-slot latch.
    int64_t turn_adopts = 0, turn_resets = 0, ring_invalidations = 0;
    // v0.4.5 Stage C1.2: discarded-branch tags invalidated by begin_turn's branched-LCP retention.
    int64_t tags_invalidated = 0;
    // §345: the mode-switch census (a switch bumps every ring once).
    int64_t mode_switches = 0;
    // M18-B: hot-reload counter.
    int64_t reloads = 0;

private:
    bool alloc(std::string& err);
    bool make_streams(std::string& err);
    void gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols,
              cudaStream_t cs, const void* xq, const float* xd);
    // §345: every ring-touching recorder names WHICH ring it writes (pool offset, slot count, window).
    struct RingGeom { int ring = 0; int slots = kRing; int window = 0; };
    RingGeom geom_for(int ring) const;
    float* kbase(int l, const RingGeom& g) const { return kring_[l] + (size_t) g.ring * kRingMulti * idx_.NKV * idx_.HD; }
    float* vbase(int l, const RingGeom& g) const { return vring_[l] + (size_t) g.ring * kRingMulti * idx_.NKV * idx_.HD; }
    int64_t* tagbase(const RingGeom& g) const { return tag_ + (size_t) g.ring * kRingMulti; }
    bool record_kv(int n, cudaStream_t cs, const void* xq, const float* xd, const int32_t* pos, std::string& err,
                   const RingGeom& g);
    bool record_context(const float* taps, int n, cudaStream_t cs, std::string& err, bool rope, const RingGeom& g);
    bool record_block(cudaStream_t cs, std::string& err, bool rope, const RingGeom& g);
    bool capture(cudaGraphExec_t* slot, const RingGeom& g, int n, std::string& err);
    bool context_run(const float* taps_dev, int64_t n, int64_t pos0, std::string& err, int ring);
    bool draft_launch_common(int n_new, int64_t pos0, int32_t anchor, std::string& err, int ring,
                             float temperature = 0.0f, int top_k = -1, float top_p = 1.0f, uint64_t seed = 0);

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
    const void* native_head_w_ = nullptr;          // full target head (retained so bind_vocab re-bind gathers cleanly)
    int64_t native_n_vocab_ = 0;                   // full target vocab size (for bounds validation in bind_vocab)
    int head_type_ = -1;
    size_t head_row_bytes_ = 0;
    int64_t n_dvocab_ = 0;
    int32_t* dvocab_ = nullptr;                    // the vocab subset's id map (null: the full head)
    uint8_t* dhead_ = nullptr;                     // its gathered rows (null: the target's own head)
    uint64_t dvocab_vram_ = 0;                     // tracked VRAM of dvocab_ + dhead_ for clean re-bind accounting
    int ndraft_ = kDrafts;
    bool bound_ = false;

    // streams / graphs
    cudaStream_t cs_ = nullptr, cs2_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;
    cudaEvent_t ev_ctx_[8] = {}, ev_hs_[2] = {};
    cudaGraphExec_t exec_solo_[9] = {};            // exec_solo_[n] for n = 1..8 (the §344 exec_ set)
    cudaGraphExec_t exec_multi_[kRings][9] = {};   // §345: lazy, ring r x n = 1..8
    bool multi_ = false;                           // pool mode (set_multi_mode)
    bool fork_ = false;                            // set only while capturing the fork/join body

    // device buffers (the reference's names, kept so the kernel call sequence reads against the docs)
    int32_t* d_meta_ = nullptr;                    // [0..7] ctx pos, [8..15] block pos, 16 anchor, 17 s, 18 epoch, [19..23] samp_meta, 24..31 block toks
    int32_t* m_meta_ = nullptr;                    // the mapped host meta's device alias
    int32_t* h_meta_ = nullptr;                    // pinned mapped host meta
    // Pinned mapped output (512 ints = 2048 B):
    //   +0..+15    out_tok_       (7 picks used)
    //   +16..+31   out_prob_      (floats: raw T=1.0 peak probs for certainty binning)
    //   +32..+159  out_cand_tok_  (8 rows x 16 candidate token ids, row i at +32 + 16*i, i in 0..6)
    //   +160..+287 out_cand_q_    (8 rows x 16 proposal q floats,    row i at +160 + 16*i, i in 0..6)
    int32_t* h_out_ = nullptr;
    int32_t* out_tok_ = nullptr;                   // h_out_'s device alias
    float* out_prob_ = nullptr;
    int32_t* out_cand_tok_ = nullptr;
    float* out_cand_q_ = nullptr;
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
    float* kring_[8] = {}; float* vring_[8] = {};  // per-layer context rings (kRingPool pool slots)
    int64_t* tag_ = nullptr;                       // per-slot (epoch << 32 | position), kRingPool entries

    RingState rings_[kRings];                      // §345: per-ring bookkeeping (ring 0 = the solo ring)

    uint64_t vram_ = 0;
};

// §345 M4-3B / M11-A1: SpecPilotPlan & specpilot_* live in hydragen/drafter_adapter.hpp (included above)
// so CPU-only schedulers, registries, serve, and unit tests share one CUDA-free definition.

}  // namespace hydragen
