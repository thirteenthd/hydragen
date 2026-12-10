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
    bool draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, std::string& err, int ring);
    /// The host-fed variant (a bulk-captured prompt's last row): copy the row H2D into tap_landing_.
    bool draft_launch_host(const float* taps_host, int n_new, int64_t pos0, int32_t anchor, std::string& err, int ring);
    bool draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
        return draft_launch(taps_dev, n_new, pos0, anchor, err, 0);
    }
    bool draft_launch_host(const float* taps_host, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
        return draft_launch_host(taps_host, n_new, pos0, anchor, err, 0);
    }
    /// Drain cs_ and read the 7 picks + their selector probabilities out of the mapped output.
    bool draft_finish(int32_t* drafts, float* probs, std::string& err);

    // census counters (the serve's draft line reads these)
    int64_t rounds = 0;
    double ms_draft = 0.0, ms_ctx = 0.0, ms_capture = 0.0;
    int64_t ctx_rows = 0;
    int64_t graph_nodes = 0;        // nodes across every captured graph (the d1 graph census)
    int64_t graph_wait_nodes = 0;   // wait-class nodes; the v007 law says this must be 0
    // §343 M4-2 ring-continuity census: begin_turn adopt vs epoch-bump, and the multi-slot latch.
    int64_t turn_adopts = 0, turn_resets = 0, ring_invalidations = 0;
    // §345: the mode-switch census (a switch bumps every ring once).
    int64_t mode_switches = 0;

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
    bool draft_launch_common(int n_new, int64_t pos0, int32_t anchor, std::string& err, int ring);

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
    cudaGraphExec_t exec_solo_[9] = {};            // exec_solo_[n] for n = 1..8 (the §344 exec_ set)
    cudaGraphExec_t exec_multi_[kRings][9] = {};   // §345: lazy, ring r x n = 1..8
    bool multi_ = false;                           // pool mode (set_multi_mode)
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
    float* kring_[8] = {}; float* vring_[8] = {};  // per-layer context rings (kRingPool pool slots)
    int64_t* tag_ = nullptr;                       // per-slot (epoch << 32 | position), kRingPool entries

    RingState rings_[kRings];                      // §345: per-ring bookkeeping (ring 0 = the solo ring)

    uint64_t vram_ = 0;
};

// ---- §345 M4-3B: SpecPilot's pure allocation decision ---------------------------------------------------
// The scheduler itself lives in hydragen_v2_serve.cpp (it owns the streams, the windows and the rings);
// what lives HERE is the two decisions that must be identical in the serve and in the gate-1
// [specpilot_alloc] unit test: the shared-budget greedy marginal allocator, and the canonical
// descending-k_i row ordering the §344 spec-graph key collapse depends on.  Header-inline, no GPU,
// no allocation - the unit test and the serve call the same code.
//
// The law (ledger 345 ROUND 2, Architect ruling msg_3d21f0c07720, verbatim): k_i is the ROW count on
// stream i and starts at 1 - one anchor row, zero drafts - which IS the per-stream spec disable;
// k_i = 0 would starve a stream of its committed row and is never used.  While the window's row count
// T = sum(k_i) is below T_cap, take the candidate draft with the highest marginal acceptance
// S* = prod p_{i,m} (depth j = k_i - 1 on stream i*) and accept it iff
//     S* > E * (dW + (j == 0 && C > 1 ? D_launch : 0)) / W_tot(T)   AND   S* >= conf_floor,
// with the monotonic marginal step dW = max(5.0, W[T+1] - W[T]) (2a) and
// W_tot(T) = W[T] + (C > 1 ? n_drafting * D_launch : 0) - the current step's cost INCLUDING the draft
// launches already paid for (2b).  D_launch is the online EWMA of one draft launch+finish wall time
// (solo/multi separate); at C == 1 it is ~0.06 ms and excluded from the rule.  conf_floor =
// o.draft_conf when > 0, else 0.0: with --draft-conf 0.0 the marginal formula governs.
struct SpecPilotPlan {
    int C = 0;
    int k[4] = {0, 0, 0, 0};        ///< rows per stream (1 = anchor only = the per-stream disable)
    int order[4] = {0, 1, 2, 3};    ///< canonical row order: stream indices, k descending, ties by index
    int T = 0;                      ///< window rows = sum(k_i)
    double expected = 0.0;          ///< expected committed tokens at the chosen posture
};

/// The per-stream row ceiling from the concurrency (the ledger's k_max rule; rows, anchor included).
inline int specpilot_kmax(int C, int T_cap) {
    if (C <= 1) return T_cap;
    if (C == 2) return std::min(4, T_cap - 1);
    return std::min(3, T_cap - C + 1);
}

/// Fold one window's measured cost into the EWMA table (alpha 0.08, ledger 345).  W[1..8]; a sample
/// outside the table or non-positive is ignored.
inline void specpilot_note_window(double W[9], int T, double ms) {
    if (T < 1 || T > 8 || ms <= 0.0) return;
    W[T] = 0.92 * W[T] + 0.08 * ms;
}

/// The honest cooldown threshold (2c): the marginal acceptance S* the FIRST draft of a C-row step must
/// beat to justify growing to C+1 rows at all - E = C anchors, no draft launch paid yet, dW the
/// monotonic step.  When the best first-draft confidence p_0 sits below this, a full draft round
/// cannot pay for itself: skip the launch and feed the committed row instead.
inline double specpilot_sreq(int C, const double W[9], double D_launch) {
    if (C < 1 || C > 7 || W[C] <= 0.0) return 0.0;
    const double dW = std::max(5.0, W[C + 1] - W[C]);
    return (double) C * (dW + (C > 1 ? D_launch : 0.0)) / W[C];
}

/// p[i][m] is the drafter's own confidence for stream i's draft m (m = 0..avail[i)-1, in order).
/// avail[i] counts the rows stream i can hold INCLUDING its anchor (collected drafts + 1); cap_in[i]
/// is the per-stream row ceiling already clamped by the page-edge law (k_i <= 64 - (pos_i % 64)
/// mid-page, the 334-B3 law), the remaining max_new and the max-context headroom.  W[1..8] is the EWMA
/// table for this concurrency class (W_solo at C==1, W_multi at C>1).  Streams are indices 0..C-1 in
/// the caller's slot order.
inline SpecPilotPlan specpilot_allocate(int C, const double p[4][7], const int avail[4],
                                        const int cap_in[4], const double W[9],
                                        int T_cap, double conf_floor, double D_launch) {
    SpecPilotPlan pl;
    pl.C = C;
    int cap[4];
    double cum[4][7];
    int ndraft = 0;
    for (int i = 0; i < C; ++i) {
        cap[i] = std::min(cap_in[i], avail[i]);
        if (cap[i] < 1) cap[i] = 1;                    // the anchor row is never negotiable
        double c = 1.0;
        for (int m = 0; m < 7; ++m) { c *= p[i][m]; cum[i][m] = c; }
        pl.k[i] = 1;                                   // start DISABLED: anchor row only
    }
    for (int i = 0; i < C; ++i) {
        pl.T += pl.k[i];
        pl.expected += 1.0;                                   // the anchor row's token always commits
        for (int m = 0; m < pl.k[i] - 1; ++m) pl.expected += cum[i][m];
    }
    while (pl.T < T_cap) {
        int best = -1;
        double bestS = 0.0;
        for (int i = 0; i < C; ++i) {
            if (pl.k[i] >= cap[i]) continue;
            const double S = cum[i][pl.k[i] - 1];             // the draft at depth j = k_i - 1
            if (S > bestS) { bestS = S; best = i; }
        }
        if (best < 0) break;
        const double w0 = W[pl.T] > 0.0 ? W[pl.T] : 1.0;
        const double dW = std::max(5.0, W[pl.T + 1] - W[pl.T]);
        const bool first_draft = (pl.k[best] == 1);
        const double add = dW + (first_draft && C > 1 ? D_launch : 0.0);
        const double W_tot = w0 + (C > 1 ? (double) ndraft * D_launch : 0.0);
        if (!(bestS > pl.expected * add / W_tot && bestS >= conf_floor)) break;
        pl.k[best]++;
        pl.T++;
        pl.expected += bestS;
        if (first_draft) ++ndraft;
    }
    for (int i = 0; i < 4; ++i) pl.order[i] = i;
    // Canonical DESCENDING-k_i ordering (load-bearing for the spec_graph key collapse): sort the C
    // stream indices by k descending, ties by stream index ascending.  Every permutation of the same
    // k multiset lands on one structural key.
    for (int a = 1; a < C; ++a)
        for (int b = a; b > 0; --b) {
            const int x = pl.order[b - 1], y = pl.order[b];
            if (pl.k[x] > pl.k[y] || (pl.k[x] == pl.k[y] && x < y)) break;
            pl.order[b - 1] = y; pl.order[b] = x;
        }
    return pl;
}

}  // namespace hydragen
