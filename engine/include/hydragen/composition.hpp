// engine/include/hydragen/composition.hpp - the real per-layer composition wired into WideBatchExecutor (M1a-3).
//
// BOUNDARY (coordinator ruling msg_7ce1ecc3ad61, 2026-12-03, architect concurrence msg_be6b8853bba3): the
// layer.cpp keep-list is RESCINDED.  This hook composes NATIVELY in engine/src/hydragen/ against the allowed
// strata_kernels closure, transcribing the Verifier's observed per-layer kernel sequence (src/core/verify.cpp
// read as documentation, never linked or patched).  The §306 boundary still bans the pipeline layer:
// `strata_engine` never appears on the link line, and no legacy composition source (layer.cpp included) is
// compiled into hydragen_v2_core.  The anti-bypass invariants stand (architect msg_c033b09a3490): the
// composition runs through PagedKvPool (inline dedup, refcount > 1 on a shared prefix), StreamStatePool,
// VramPool and the AdmissionGate - no private arenas, no bypass of the pools.
//
// THE WINDOW IS THE UNIT OF WORK.  One wide batch = one window: every row is ONE token of ONE stream (the
// shipped engine's `batch_rec_` row shape, the §297 bit-stability law), the window is at most kWindowMaxT
// rows, and the hook's per-layer sequence runs once per window, not once per stream.  All window buffers live
// at FIXED addresses (the Verifier's own law: a captured graph replays those addresses), so a window graph
// survives eviction and mint - the pool moves pages under the slot ids, the slot ids never move under the
// kernels.
//
// THE EXPERT PATH IS THE PARITY PATH.  The router runs on the GPU (the pinned native router); the routed
// experts run through the CPU pool (`expert_pool_dispatch`, the same adapter the shipped drive uses), staged
// across pinned host buffers at fixed addresses with a cudaEvent crossing - never a GPU wait node.  The
// shared expert runs on its own stream, forked after the publish and joined before the combine: the shipped
// STRATA_SH_FORK_LATE order, and the intra-layer GPU||CPU overlap M1-G3 measures.  `use_hits` (the GPU hit
// path) is reserved for the speed runs; the parity runs keep it off, where the frozen oracle config makes the
// two paths bit-identical (`--expert-cache-cpu-order`, R4.2h's parity quantizer).
//
// THE INDEXER IS CO-PAGED.  Pooled FP16 indexer rows live in the paged arena (kCompIdx); per window row the
// sealed blocks are gathered into the stream's dense pooled buffer (gather_indexer), the shipped indexer
// kernels run unchanged, and a block that seals on this token is scattered back (scatter_indexer).  Dense
// per-stream indexer rows would cost 4 x 23500 x 64 x 12 = 721 MiB alone and break the 960 MiB gate;
// co-paged (43,900 unique tokens) costs 34 MiB.
//
// There is no `doorbell_wait` kernel and no batch-memop anywhere in this hook - the census proves it.
#pragma once

#include "hydragen/model_core.hpp"
#include "hydragen/paged_kv.hpp"
#include "hydragen/step_executor.hpp"
#include "hydragen/residency_service.hpp"
#include "hydragen/vram_pool.hpp"

#include "strata/core/expert_source.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cstdint>
#include <cuda_runtime.h>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

namespace hydragen {

class CompositionHook : public LayerHook {
public:
    struct Config {
        int64_t max_cells = 4608;      ///< per-stream context capacity (RoPE table, selection buffers)
        bool gdn_bf16 = true;          ///< §308: bf16 state (Mode B); false = fp32 (Mode A, the oracle form)
        bool use_hits = false;         ///< GPU hit path (off for parity, on for the speed runs)
        /// §328f (PCIe expert streaming on the decode path): the share of each layer's MISSES the GPU computes
        /// itself, reading the expert blob over PCIe from the pinned arena, instead of the CPU pool computing it.
        /// 0 (default) = today's path: every miss goes to the CPU pool.  The pool's `pcie_num`/256 is the fixed
        /// share; the arena must be registered (device-addressable) or the pool refuses the share and the layer
        /// runs as before.
        double pcie_frac = 0.0;
        // §308 M1b: the L4 epoch swap over the tier.  Off by default: the parity arms keep the frozen
        // oracle's static tier, and only the speed arms retarget it from the live routing.
        ResidencyService::Config residency;
        int pool_threads = 11;         ///< the CPU expert pool's workers
        std::string ple_gguf;          ///< the PLE table shard (the second native GGUF); empty: no PLE
        std::string native_gguf;       ///< the metadata shard (first --native): PLE hash constants + rope config
    };

    CompositionHook() = default;
    ~CompositionHook();
    CompositionHook(const CompositionHook&) = delete;
    CompositionHook& operator=(const CompositionHook&) = delete;

    bool open(ModelCore& model, PagedKvPool& kv, StreamStatePool& states, const Config& cfg, std::string& err);
    void close();

    /// Bind a stream to the composition: mint its state handle, allocate its buffers, and wire its QsaStates
    /// onto the paged arenas (pool pointers = the per-layer component arena bases, page table = slot ids).
    /// `pages` is the stream's CURRENT logical-page list; it is refreshed by `update_pages` as the sequence
    /// grows.  A stream that has not run yet passes an empty list and a fresh state handle.
    bool bind_stream(int64_t stream_id, std::vector<PageId> pages, std::string& err);
    void unbind_stream(int64_t stream_id);
    bool update_pages(int64_t stream_id, const std::vector<PageId>& pages, std::string& err);

    /// One row of the window: the stream, the token to embed, and its absolute position in the sequence.
    struct WindowRow {
        int64_t stream_id = 0;
        int64_t token = 0;
        int64_t pos = 0;        ///< absolute cell index (0-based) this row writes
        bool first = false;     ///< the stream's first token: zero the state and broadcast R
    };

    /// Window prep, OUTSIDE the layer loop and outside any capture: embed the token, broadcast the residual,
    /// fill the step records and positions, stage the PLE rows, and refresh the device page tables.
    bool begin_window(const std::vector<WindowRow>& rows, cudaStream_t s, std::string& err);

    /// After the last layer: the final mix + native head for every row; logits land in per-stream device
    /// buffers (`logits_dev(stream_id)`).
    bool finish_window(const std::vector<WindowRow>& rows, cudaStream_t s, std::string& err);
    const float* logits_dev(int64_t stream_id) const;
    /// The window's own row logits: head_logits_ holds one row per window row, in row
    /// order.  logits_dev is the per-stream copy, where the stream's LAST row wins, so a
    /// caller that wants every position's logits - the chunked-prefill parity comparison
    /// against the one-token arm - reads them by row here.
    const float* logits_row(size_t row) const;

    // ---- §323 M1b: the fused prompt-kernel pass (v007 §4 item 4, BulkPrefillPass) ----------------
    //
    // The verify window reads the prompt one cell per row, so its prompt rate is the window law's asymptote
    // (73.5 tok/s measured, §322 item 1).  This pass reads a chunk of consecutive cells of ONE stream through
    // the shipped prompt-kernel entries instead: the batched projections, `kv_append_q8_steps`,
    // `native_qsa_indexer_append_batch`, the batched selection and `qsa_prompt_attn_batch`, the GDN recurrence
    // in its multi-token form, and the grouped GPU experts.  It writes the same pools the window writes -
    // PagedKvPool pages through the same page table, the StreamStatePool's GDN/PLE blocks, the pooled indexer
    // rows - so a chunk and a window are interchangeable at any cell boundary.  It is not a second engine:
    // same weights, same kernels where the arithmetic is shared, no private arenas.
    //
    // STRATA_WINDOW_MAX_T stays 16 and the decode path stays one cell per row: this pass only ever runs for a
    // caller that has more than a mixed-batch's worth of fresh cells (v007 §4's N_fresh > 256 routing).

    /// Allocate the pass's wide buffers for chunks of up to `max_rows` cells (0: the default).  Idempotent.
    /// When the requested width needs the VRAM held by the decode expert tier, releases the tier's physical
    /// segments (`ExpertCache::shrink(0)`) so 4-7K-row chunks stream experts from RAM; `bulk_close` (or the
    /// next `begin_window` at the prompt->decode transition) restores and refills the tier via the 07f76352
    /// residency-break mechanism.  False with `err` when a layer's expert formats have no grouped kernel.
    bool bulk_open(int64_t max_rows, std::string& err);
    bool bulk_close(cudaStream_t s, std::string& err);
    void bulk_close();
    bool bulk_ready() const { return pf_ != nullptr; }
    bool tier_released() const { return tier_released_; }
    int64_t bulk_max_rows() const { return pf_rows_; }

    /// Read `n` consecutive cells of one bound stream - absolute positions `pos0 .. pos0+n-1`, the stream's
    /// `pos_next` must equal `pos0` - through the prompt-kernel entries.  The caller owns the pages exactly as
    /// the window loop owns them: claim the page at every `page_tokens` boundary, seal the finished pages inline,
    /// and `update_pages` before the call, so the device page table covers the whole chunk.
    /// `logits_stride` > 0 also runs the head at every that-many-th cell of the chunk and calls
    /// `on_logits(cb_ctx, absolute_position, logits)`; 0 runs it for the last cell only (the answer token).
    bool bulk_prefill(int64_t stream_id, const int32_t* tokens, int64_t n, int64_t pos0, cudaStream_t s,
                      std::string& err, int64_t logits_stride = 0,
                      void (*on_logits)(void* ctx, int64_t abs_pos, const float* logits) = nullptr,
                      void* cb_ctx = nullptr);

    struct BulkStats {
        int64_t chunks = 0;           ///< prompt chunks the pass has read
        int64_t rows = 0;             ///< cells it has read
        int64_t entries = 0;          ///< routed (token, expert) entries the GPU computed
        int64_t tier_hits = 0;        ///< expert groups served from a resident tier slot
        int64_t ring_slots = 0;       ///< expert blobs pulled over PCIe into the ring
        int64_t h2d_bytes = 0;        ///< the bytes those pulls moved
        double ms = 0.0;              ///< wall time inside the pass (layers + head)
        double ms_expert = 0.0;       ///< the grouped-expert launches (event-measured, summed)
        double ms_copy = 0.0;         ///< the PCIe expert pulls (event-measured, summed)
    };
    const BulkStats& bulk_stats() const { return pf_stats_; }
    // The chunk width the open pass actually holds: a 12 GB card may have shrunk it (bulk_open's fit retry), so a
    // caller that asks for a bigger chunk is refused.  0 when the pass is not open.
    int64_t bulk_rows() const { return pf_ ? pf_rows_ : 0; }

    /// Retarget the expert tier at the next window end, keyed off the routing counted so far (§308 residency
    /// service).  The serve path calls it when a slot's prompt read finishes: the prompt's routed census is
    /// the census its reply is about to route, and waiting for the epoch cadence to notice spends the first
    /// ~30-90 decoded tokens cold.  `min_swaps` floors that epoch's swap budget for the whole network.
    void residency_break(int64_t min_swaps = 0);

    /// §328 A2: what the residency policy saw - the two routing histograms it ranks by, and which one the last
    /// epoch read.  The census line prints it so a tier that is cold is attributable, not guessed.
    const ResidencyService::Stats& residency_stats() const { return res_svc_.stats(); }

    /// The stream's running state, out to a caller-owned host block and back: the GDN recurrence + conv, the PLE
    /// history, the two PLE predecessor ids, and the cell the stream has reached.  The sealed pages carry the
    /// KV; this carries what the recurrence remembers.  A conversation cache needs BOTH at the same boundary:
    /// adopt the pages, load this, and the next request starts feeding at that cell instead of re-reading it.
    /// Host-backed rather than StreamStatePool's device checkpoints on purpose: 63 MiB per entry in VRAM prices
    /// the cache in the same slots the expert tier is fighting for, and the copy costs ~3 ms either way.
    int64_t state_bytes(int64_t stream_id) const;
    bool save_state(int64_t stream_id, void* host_dst, int64_t* pos_out);
    bool load_state(int64_t stream_id, const void* host_src, int64_t pos_next);

    /// LayerHook.  `execute` runs the block front through the router and the publish (and the GPU hits when
    /// enabled); `fetch` runs the CPU pool and the block tail on the side stream.
    void execute(int layer, const StreamDeviceTable& table, cudaStream_t s) override;
    void fetch(int layer, const StreamDeviceTable& table, cudaStream_t s) override;
    bool all_resident(int layer) const override { return false; }   ///< the pool is always in the loop
    bool host_fetch(int layer) const override { (void) layer; return true; }  ///< the pool runs on the host

    /// The rows of the window currently in flight (set by begin_window; read by execute/fetch).
    const std::vector<WindowRow>& window_rows() const { return rows_; }

    struct Stats {
        double ms_pool = 0.0;        ///< wall time in the CPU expert pool
        int64_t pool_calls = 0;      ///< pool dispatches (layers x rows)
        int64_t routed_entries = 0;  ///< (token, expert) entries the pool computed
        int64_t gpu_errors = 0;
        int64_t hit_entries = 0;     ///< routed entries the GPU computed from resident slots
        /// §328f: of those, the entries whose blob was NOT in the tier - the GPU read it over PCIe from the pinned
        /// arena beside the CPU pool.  Counted apart so a hit-rate claim never quietly includes streamed experts.
        int64_t pcie_entries = 0;
        int64_t pcie_groups = 0;     ///< PCIe groups the pool planned
        int64_t miss_entries = 0;    ///< routed entries the CPU pool computed
        int64_t hit_layers = 0;      ///< layer-windows that had at least one GPU hit
        int64_t overlapped_layers = 0;
        int64_t hit_started_layers = 0;   // the GPU reached the hit launch while the pool was still on the CPU  ///< hit launches still running when the CPU pool returned
        double ms_hit = 0.0;         ///< GPU hit-kernel time (event-measured, summed)
        int64_t res_epochs = 0;        ///< epoch boundaries the residency service took
        int64_t res_swaps = 0;         ///< slots it retargeted (each one a bounded PCIe copy)
        int64_t res_copy_bytes = 0;    ///< the bytes those swaps pulled over PCIe
    };
    const Stats& stats() const { return st_; }

    /// §331d: this stream's own expert-tier counters - resident entries it hit, and the entries it asked the tier
    /// about.  False if the stream is not bound (read it BEFORE unbind_stream).  The sums over the live streams
    /// equal the census line's hit/look exactly: the attribution walks the pool's own plan list, the same list
    /// `pub_entries_` counts, and every row of a window contributes K lookups.  That is what makes the C1-only and
    /// C4-only hit clauses measurable - the engine-wide census has always been a blend of both waves.
    bool stream_expert_stats(int64_t stream_id, int64_t& hit, int64_t& look) const;

    // ---- §328 A1 anatomy telemetry (HYDRAGEN_V2_DECODE_TELE=1) -------------------------------------
    // The §328 Track A step A1 asks for a number the census does not carry: the SPLIT of one decode window's
    // wall.  Which term is the wall - the CPU expert pool, the host's wait on the publish event, the parts
    // upload, the combine issue, the launch time, or the GPU span itself - and how does it move with the
    // window's row count and with the tier's live residency?  Every field below is a wall-clock accumulator or
    // a counter: no arithmetic in the composition changes, and with the env off the only cost is one static
    // bool per layer-window.  This is a probe, not a feature: it is gated so a gate arm can run without it.
    static constexpr int kTeleMaxT = 17;           // window rows 0..kWindowMaxT
    static constexpr int kTeleMaxLayers = 64;      // the widest layer count any supported family has
    struct Tele {
        bool on = false;
        // host-side phase walls inside one layer-window (summed over the window's layers)
        double ms_pub_wait = 0.0;   ///< fetch: blocked in cudaEventSynchronize(ev_pub_)
        double ms_pool     = 0.0;   ///< fetch: inside expert_pool_dispatch_multi (mirrors Stats.ms_pool)
        double ms_upload   = 0.0;   ///< fetch: the parts copy + moe_hit_add + the hit-event wait
        double ms_combine  = 0.0;   ///< fetch: the combine / gr_write / indexer-scatter issue time
        double ms_exec     = 0.0;   ///< execute: host time in the block front (prep + kernel launches)
        // window-level
        double ms_host = 0.0;       ///< begin_window entry -> finish_window exit (host wall)
        double ms_gpu  = 0.0;       ///< event span on the window stream, same two points
        int64_t windows = 0, rows = 0;
        int64_t hist_n[kTeleMaxT] = {};      ///< windows per row count
        double  hist_ms[kTeleMaxT] = {};     ///< host wall ms per row count
        double  hist_gpu[kTeleMaxT] = {};    ///< GPU span ms per row count
        double  hist_pool[kTeleMaxT] = {};   ///< CPU-pool ms per row count
        int64_t layer_hit[kTeleMaxLayers] = {}, layer_miss[kTeleMaxLayers] = {};
        int64_t resident_pairs = 0;          ///< pairs naming a live slot, sampled at window end
        int64_t windows_since_restore = 0;   ///< decode windows since the tier was last rebuilt
        double  ms_since_restore = 0.0;
        int64_t hit_since_restore = 0, look_since_restore = 0;
        // The tier rebuild itself: bulk_open's release plus restore_expert_tier's grow and refill.
        int64_t tier_restores = 0;      ///< rebuilds reported (composition's own or the serve loop's)
        double  ms_tier_restore = 0.0;  ///< their total wall
    };
    const Tele& tele() const { return tele_; }

    // ---- §332 T=1 anatomy probe (HYDRAGEN_V2_T1_PROBE=1) -------------------------------------------
    // The §328 tele says a T=1 decode window costs ~19 ms of host wall and ~19 ms of GPU span, and that the CPU
    // expert pool is only ~3 ms of it.  It does not say what the REST is, which is the §332 question: where is
    // the C1 decode headroom after the prefix-cache fix lands?  This probe answers it per STAGE.
    //
    // HOW: a chain of cudaEvent records on the window's own stream (plus one pair on the shared-expert stream and
    // one on the publish stream), read at the NEXT window's front - the same "read the pair where the serve path
    // has already synchronized the stream" law the tele's window span uses (composition.cpp, begin_window).  No
    // new GPU wait node, no new host sync, no arithmetic in the composition changes: the spans are differences of
    // event timestamps taken after the fact, and the only live cost is cudaEventRecord entries (counted below, so
    // the probe reports its own perturbation).
    //
    // DEFAULT OFF = BYTE-IDENTICAL (rule #4402): with the env unset no event is created, t1_rec() returns on the
    // first bool test, and no counter is touched.  Even with the probe ON the token stream is unchanged - events
    // observe, they do not order - which is the stronger half of the A/B proof.
    static constexpr int kT1PerLayer = 15;   // event slots per layer-window:
    //   0  execute entry (after the window-shape check)
    //   1  after the HC attention read (the layer-1 PLE block sits inside this span)
    //   2  after the GDN or QSA block
    //   3  after the HC FFN read
    //   4  after the router and (opt-in) the residency prior
    //   5  before the three publish DtoH copies      6  after them (so 5->6 IS the publish transfer span)
    //   7  after the q8_1 activation quant in fetch  8  after the CPU pool dispatch (its grouped launch is
    //      enqueued inside the dispatch, so 7->8 covers the quant plus the pool wall with the GPU overlapped)
    //   9  after the parts upload (copy_from_mapped + moe_hit_add)   10 at the fetch exit (combine, gr_write,
    //      indexer scatter all issued)
    //   11,12 the shared expert's own span on sh_stream_   13,14 the GPU expert-hit span on the publish stream
    struct T1Probe {
        bool on = false;
        // GPU spans, ms, summed over the T=1 windows measured.  The chain spans (a->b above) tile the window's
        // GPU stream; the nested pair (shared, hit) overlaps them and is reported apart, never added to the sum.
        double g_hc_attn = 0.0, g_gdn = 0.0, g_qsa = 0.0, g_hc_ffn = 0.0, g_router = 0.0;
        double g_pre_pub = 0.0, g_pub_dtoh = 0.0, g_post_pub = 0.0, g_quant_pool = 0.0;
        double g_upload = 0.0, g_combine = 0.0, g_inter = 0.0, g_head = 0.0;
        double g_shared = 0.0, g_hit = 0.0;
        // host walls, ms, summed over the T=1 windows measured (the same spans the tele reports, T=1 only)
        double h_exec = 0.0, h_pub_wait = 0.0, h_upload = 0.0, h_combine = 0.0, h_pool = 0.0;
        int64_t windows = 0;              ///< T=1 windows measured
        int64_t layers = 0;               ///< T=1 layer-windows measured (the denominators below)
        int64_t zero_cpu_layers = 0;      ///< ...whose routed experts were ALL computed on the GPU
        int64_t all_vram_layers = 0;      ///< ...whose routed experts were ALL VRAM-resident (the census's hit)
        int64_t records = 0;              ///< cudaEventRecord entries the probe added (its own overhead)
        int64_t span_reads = 0, span_stalls = 0;   ///< elapsed reads taken, and those not ready (want ~0)
        // §333: the same anatomy on the T=4 path, because that is where the bypass's saving must also show.  The
        // event CHAIN stays T=1-only (its 15 records per layer-window perturb the wall they measure); these are
        // host walls and counters only, so a T=4 window costs no extra cudaEventRecord.
        int64_t windows4 = 0, layers4 = 0, zero4 = 0, all_vram4 = 0;
        double h_pub_wait4 = 0.0, h_upload4 = 0.0, h_pool4 = 0.0;
    };
    const T1Probe& t1() const { return t1_; }

    /// §328 A1: a caller rebuilt the expert tier outside begin_window (the serve loop's bulk_close).  No-op
    /// with the probe off; with it on, this closes the post-restore decode window and its hit rate.
    void note_tier_restore(double ms);

    bool failed() const { return failed_; }
    const std::string& error() const { return err_; }

private:
    struct StreamCtx {
        int64_t id = 0;
        StreamStatePool::Handle handle{};          ///< the StreamStatePool block (GDN/PLE running state)

        // per-QSA-layer states, wired onto the paged arenas
        std::vector<strata::core::QsaState> qsa;
        std::vector<int64_t> qsa_layers;        ///< the layer index behind each QsaState
        std::vector<int32_t*> slot_tab;         ///< per QSA ordinal: 64-cell page -> SLOT id (-1: absent)
        int64_t slot_slots = 0;

        // per-stream device staging the kernels read at fixed addresses
        float* gdn_state_f32 = nullptr;         ///< fp32 scratch the GDN kernels run on (bf16 mode)
        uint16_t* gdn_state_bf16 = nullptr;     ///< the StreamStatePool's bf16 state block
        int32_t* ple_token_host = nullptr;      ///< pinned: the token being decoded
        int32_t* ple_prev_host = nullptr;       ///< pinned: (2,) predecessors, oldest first
        float* ple_emb_host = nullptr;          ///< pinned: the gathered PLE row
        strata::core::PleRun ple{};             ///< hist/emb_dev/scratch/w/table (window-bound where shared)
        int64_t ple_prev[2] = {-1, -1};
        int64_t ple_token = -1;
        int64_t pos_next = 0;                   ///< the next cell this stream will write
        float* logits = nullptr;                ///< device: (n_vocab,)
        // §331d: this stream's own expert-tier counters.  The serve's DONE line reports the DELTA of the CUMULATIVE
        // engine counters between a request's admission and its completion, which is exact only while one stream is
        // in flight; with four streams feeding the same window those deltas overlap each other, and the C1-only
        // clause ("hit >= 85% at C1") cannot be evaluated at all.  These are attributed per ROW at the fetch layer
        // from the pool's own plan list, so a wave's rate is a measurement rather than an inference.
        int64_t exp_hit = 0;
        int64_t exp_look = 0;
    };

    void free_stream(StreamCtx& c);
    bool gather_indexer(StreamCtx& c, int64_t qsa_i, int64_t pos, cudaStream_t s);
    bool scatter_indexer(StreamCtx& c, int64_t qsa_i, int64_t pos, cudaStream_t s);
    bool gdn_state_in(StreamCtx& c, int64_t gdn_i, cudaStream_t s);    ///< bf16 block -> fp32 scratch
    bool gdn_state_out(StreamCtx& c, int64_t gdn_i, cudaStream_t s);   ///< fp32 scratch -> bf16 block

    ModelCore* model_ = nullptr;
    PagedKvPool* kv_ = nullptr;
    StreamStatePool* states_ = nullptr;
    Config cfg_{};
    bool open_ = false;
    bool failed_ = false;
    std::string err_;

    std::unordered_map<int64_t, StreamCtx> streams_;
    std::vector<WindowRow> rows_;                 ///< the window in flight
    std::vector<int64_t> row_ctx_;                ///< window row -> &streams_ entry (stable pointer order)
    std::vector<int32_t> row_hit_win_;            ///< §331d: window row -> resident entries this layer (per-window scratch)

    float* rope_cos_ = nullptr;                   ///< one float64-built RoPE table, shared by all states
    float* rope_sin_ = nullptr;
    strata::kernels::PleTable ple_table_;         ///< shared across streams (host mapping)
    strata::core::ExpertDispatch disp_{};         ///< the CPU pool's adapter
    strata::kernels::cpu::ExpertPool* pool_ = nullptr;
    strata::kernels::PleConsts ple_consts_{};     ///< the artifact constants, overridden by the model file's
    strata::kernels::RopeScaling rope_{};         ///< resolved from the model file (generate.cpp:5272-5277)
    int64_t topk_ = 0;
    int64_t n_qsa_ = 0, n_gdn_ = 0;
    strata::kernels::QsaShapes sh_{};
    Stats st_{};

    // §328 A1 probe state (see Tele).  Off unless HYDRAGEN_V2_DECODE_TELE=1 at open().
    Tele tele_{};
    cudaEvent_t ev_win_a_ = nullptr, ev_win_b_ = nullptr;   ///< the window's GPU span
    bool win_pair_ = false;              ///< ev_win_a_ was recorded and awaits its end event
    int tele_prev_T_ = 0;                ///< the row count the pending span belongs to
    double tele_t0_ = 0.0;               ///< begin_window entry (host wall, ms)
    double tele_pool0_ = 0.0;            ///< Stats.ms_pool at begin_window entry
    double tele_now_ms() const;
    void tele_window_end(cudaStream_t s);
    void tele_restore(double ms, std::string& err);
    void tele_dump(int64_t windows) const;

    // ---- §332 T=1 probe state (see T1Probe).  Off unless HYDRAGEN_V2_T1_PROBE=1 at open().
    T1Probe t1_{};
    std::vector<cudaEvent_t> t1_ev_;     ///< n_layers * kT1PerLayer, then the head pair
    bool t1_pending_ = false;            ///< the pending window's chain is complete and awaits its read
    int t1_prev_T_ = 0;                  ///< the row count the pending chain belongs to
    bool t1_live_ = false;               ///< the window executing right now is a measured (T=1) window
    double t1_pool0_ = 0.0;              ///< Stats.ms_pool at begin_window entry
    static constexpr int kT1HeadA = 0, kT1HeadB = 1;   ///< the head pair's slots, past the per-layer block
    bool t1_open(std::string& err);      ///< create the event ring (open(), env on only)
    void t1_begin_window();
    void t1_end_window();
    void t1_read_prev();                 ///< read the pending window's spans, at the tele's own idle point
    inline void t1_rec(int layer, int slot, cudaStream_t s) {
        if (!t1_.on || !t1_live_) return;
        const size_t i = (size_t) layer * (size_t) kT1PerLayer + (size_t) slot;
        if (i < t1_ev_.size() && cudaEventRecord(t1_ev_[i], s) == cudaSuccess) ++t1_.records;
    }
    void t1_dump() const;

    // ---- the window buffers (the Verifier's set, verify.cpp:1339-1420 + the sizing at 946-948), fixed
    // addresses for the whole hook lifetime: row t of the window owns index t of every buffer.
    bool alloc_window(std::string& err);
    void free_window();
    int MT_ = 0;                                  ///< kWindowMaxT
    int64_t cap_ = 0, max_blocks_ = 0, attn_scratch_floats_ = 0, n_vocab_ = 0;
    float *R_ = nullptr, *xn_ = nullptr, *emb_ = nullptr, *mixed_ = nullptr, *head_mixed_ = nullptr;
    float *bo_ = nullptr, *shared_ = nullptr, *ple_win_ = nullptr, *ple_val_win_ = nullptr;
    float *ple_key_win_ = nullptr, *inj_ = nullptr, *inj2_ = nullptr, *rs_ = nullptr, *lo_ = nullptr;
    int32_t *tok_dev_ = nullptr, *step_dev_ = nullptr, *pos_dev_ = nullptr;
    float *qkv_L_ = nullptr, *h_L_ = nullptr, *gate_L_ = nullptr, *beta_L_ = nullptr;
    float *z_ = nullptr, *y_ = nullptr, *idx_raw_L_ = nullptr;
    float *qfull_ = nullptr, *qidx_ = nullptr, *qcur_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr;
    float *kcur_ = nullptr, *vcur_ = nullptr, *scores_ = nullptr, *attn_scratch_ = nullptr;
    int32_t *sel_ = nullptr;                      // topk selection cells
    float *head_logits_ = nullptr, *router_logits_ = nullptr;
    int32_t* ids_dev_ = nullptr;
    float *w_dev_ = nullptr, *sh_gate_ = nullptr, *sh_up_ = nullptr, *sh_g_ = nullptr, *parts_dev_ = nullptr;
    void* ple_scratch_win_ = nullptr;
    void *xq_ = nullptr, *xil_ = nullptr;         ///< the quantized-column staging (native_mmvq's input)
    int32_t* one_dev_ = nullptr;                  ///< the keep-row constant the GDN kernels read
    // pinned staging: window inputs down, the publish spans and the pool's parts up (fixed addresses)
    int32_t *h_tok_ = nullptr, *h_step_ = nullptr, *h_pos_ = nullptr, *h_ids_ = nullptr;
    float *h_x_ = nullptr, *h_w_ = nullptr, *h_ymiss_ = nullptr;
    cudaEvent_t ev_pub_ = nullptr;                ///< the publish crossing (a CPU wait, never a GPU one)
    static void publish_hit_plan(void* ctx);   ///< the plan sink's publish callback (M1-G3 hits)

    // ---- the warm GPU hit path (M1-G3): resident slots computed by the GPU grouped kernels beside the CPU pool.
    // The pool's own plan sink builds the groups (host_res decides, the pool skips resident rows); the publish
    // callback copies the plan to the device and launches native_expert_grouped on the fetch stream, so the GPU
    // works while the pool runs.  No wait node anywhere: the plan copy is a memcpy, the join is the stream.
    std::vector<int32_t> res_;                 ///< residency: layer*n_expert -> slot, or kNotResident (static)
    // §331f: STRATA_ROUTE_PRIOR (opt-in; unset = 0 = the shipped path, byte-identical).  route_prior_top10 reads
    // the layer's residency table ON DEVICE, so res_ needs a device mirror that tracks every residency publish
    // and every tier release/restore.  Allocated only when the prior is on: an off arm's VRAM footprint, and so
    // the 12 GB tier arithmetic, does not move by a byte.
    int32_t* res_dev_ = nullptr;      ///< device mirror of res_ (n_layers * n_expert int32)
    int32_t* h_res_dev_ = nullptr;    ///< pinned staging for the mirror's upload
    bool res_dirty_ = false;          ///< res_ changed since res_dev_ was last uploaded
    float route_prior_ = 0.0f;        ///< strata::route_prior_resolve(STRATA_ROUTE_PRIOR); 0 = off
    bool sync_res_dev(cudaStream_t s, std::string& err);   ///< upload the mirror when it is dirty

    // ---- §333: the device-resolved hit plan (HYDRAGEN_V2_HIT_BYPASS, opt-in; unset = byte-identical, #4402).
    // The router's ids and the residency mirror are already on the device, so the GPU's expert launch for the
    // RESIDENT share no longer waits for the ids to cross to the host and the pool's plan to come back:
    // v2k::resolve_hit_plan writes native_expert_grouped's plan arrays where the inputs live and the launch is
    // issued on its own stream beside the publish.  The same kernel emits a miss list; when the host finds it
    // empty - about half the T=1 layer-windows per the §332 anatomy - the CPU pool dispatch, the streamed-row
    // zeroing, the parts upload and the hit add are all SKIPPED and the combine reads the GPU's rows directly.
    // Skip and pipeline only: nothing on the device ever waits on host state, so no spin-wait node exists here
    // and none can be created by this path.
    bool bypass_ = false;                        ///< HYDRAGEN_V2_HIT_BYPASS, resolved once at open()
    bool bp_serial_ = false;                     ///< §333-A diagnostic: the device plan/launch on the window stream
    int32_t* ids_bp_dev_[2] = {nullptr, nullptr}; ///< §333: parity copies of the routed ids for the device plan
    // §333: hit_out_ and the miss staging get a second buffer each.  The bypass writes hit_out_ on hit_stream_,
    // which the executor never serializes against the PREVIOUS layer's combine on the fetch stream, and the miss
    // list's D2H copy for layer L+1 can land while fetch(L) is still comparing the pinned copy.  Alternating by
    // layer-window parity removes both: the CPU calls execute(L) -> fetch(L) -> execute(L+1) are strictly
    // ordered, so a buffer chosen in execute and read in fetch cannot be re-chosen under fetch's feet, and
    // L+2's launch already sits behind fetch(L+1) on the executor's ev_fetch_ -> cap_ edge.
    float* hit_out_b_ = nullptr;      ///< hit_out_'s second buffer (parity 1)
    float* bp_out_ = nullptr;         ///< the hit rows this layer-window owns: hit_out_ (parity 0) or hit_out_b_
    int32_t* miss_dev_b_ = nullptr;   ///< the miss list's second device buffer
    int32_t* h_miss_b_ = nullptr;     ///< ...and its pinned host twin
    int bp_par_ = 0;                  ///< the parity of the layer-window in flight
    int32_t* dplan_dev_ = nullptr;               ///< the device-resolved plan block (shipped layout, own address)
    int32_t* miss_dev_ = nullptr;                ///< device: [0] miss count, [1..cap] miss entry indices
    int32_t* h_miss_ = nullptr;                  ///< pinned: the miss list, copied down on the bypass stream
    unsigned long long* slot_off_dev_ = nullptr; ///< device mirror of the tier's per-slot offsets (null: fixed)
    void* dhit_scratch_ = nullptr;               ///< the device launch's scratch (never shares hit_scratch_)
    int32_t bp_nslots_ = 0;                      ///< the arena's slot count: a slot at or above it is a miss
    cudaStream_t hit_stream_ = nullptr;          ///< the device plan + grouped launch's stream
    cudaEvent_t ev_xq_ = nullptr;                ///< q8_1 activations ready on cap_ -> hit_stream_'s fork
    cudaEvent_t ev_pub_x_ = nullptr;             ///< the x publish, enqueued late only when the layer has misses
    cudaEvent_t ev_miss_ = nullptr;              ///< the miss list has landed in h_miss_
    int64_t bp_layers_ = 0;                      ///< layer-windows the device plan ran on
    int64_t bp_skip_ = 0;                        ///< ...where the host path was skipped (zero misses)
    int64_t bp_mismatch_ = 0;                    ///< device/host plan disagreements, entry for entry (must be 0)
    int64_t bp_entries_ = 0;                     ///< expert rows the GPU computed under the bypass
    bool bypass_open(std::string& err);          ///< allocate the block/stream/events (open(), env on only)
public:
    /// §331f: the resolved STRATA_ROUTE_PRIOR lambda this hook runs with (0 = off = the shipped routing).
    float route_prior() const { return route_prior_; }
private:
    strata::core::GpuPlanSink sink_{};         ///< the pool's plan output (host arrays below)
    ResidencyService res_svc_;   // §308 M1b: counts the routing, retargets the tier
    std::vector<int32_t> h_plan_;              ///< one host block: counts|start|dst|tok, then the u64 ptr array
    unsigned long long* h_ptr_ = nullptr;      ///< &h_plan_[ptr_off]
    int64_t plan_i32_ = 0, ptr_off_ = 0;       ///< the block's int32 layout
    int64_t s2_off_ = 0, d2_off_ = 0;          ///< §328f: the PCIe group arrays inside the same block
    int32_t* plan_dev_ = nullptr;              ///< the same block on the device (fixed address)
    float* hit_out_ = nullptr;                 ///< device: the GPU experts' rows (MT x K x N)
    void* hit_scratch_ = nullptr;              ///< native_expert_grouped's scratch
    void* nat_xq_win_ = nullptr;               ///< device: per-token q8_1 activations (MT x (N/32) x 36)
    float* nat_xr_win_ = nullptr;              ///< device: the Hadamard-rotated rows (only when a layer folds)
    const float* had_sx_ = nullptr;            ///< device: the n_embd Hadamard signs (null: no folding)
    const float* had_sh_ = nullptr;            ///< device: the n_ff Hadamard signs (null: no folding)
    bool had_gu_any_ = false;
    cudaEvent_t ev_hit_a_ = nullptr, ev_hit_b_ = nullptr;   ///< the hit launch's span (overlap evidence)
    cudaStream_t pub_stream_ = nullptr;        ///< the fetch stream the publish callback launches on
    int pub_entries_ = 0;                      ///< entries the last publish launched
    cudaEvent_t ev_sh_fork_ = nullptr, ev_sh_join_ = nullptr;   ///< the shared-expert stream's fork/join
    cudaStream_t sh_stream_ = nullptr;            ///< the shared expert's stream (the G||C overlap)

    // ---- §323: the prompt pass's wide buffers.  One block, allocated once, addressed by row index; the pass
    // owns no pool memory and nothing here outlives bulk_close().  The plan block reuses the pool's layout
    // (counts|start|dst|tok, then the u64 group pointers) so the grouped launch reads it the same way.
    struct Pf {
        // residual-stream and mixer buffers, one row per prompt cell
        float *R = nullptr, *xn = nullptr, *emb = nullptr, *mixed = nullptr, *bo = nullptr, *shared = nullptr;
        float *ple = nullptr, *inj = nullptr, *inj2 = nullptr, *rs = nullptr, *lo = nullptr;
        int32_t *tok = nullptr, *step = nullptr, *pos = nullptr;
        float *qkv = nullptr, *h = nullptr, *gate = nullptr, *beta = nullptr, *z = nullptr, *y = nullptr, *ab = nullptr;
        float *idx_raw = nullptr, *qfull = nullptr, *qidx = nullptr, *qcur = nullptr;
        float *attn = nullptr, *attn32 = nullptr, *kcur = nullptr, *vcur = nullptr;
        float *scores = nullptr;                  ///< sel_batch x max_blocks
        int32_t* sel = nullptr;                   ///< sel_batch x cap
        float *head_mixed = nullptr, *head_logits = nullptr;   ///< kFusedGrWideT rows (the window's head)
        float *head_key = nullptr, *head_val = nullptr;        ///< the batched PLE projections, chunk rows
        float *router_logits = nullptr;
        int32_t *ids = nullptr;                   ///< rows x K
        float *w = nullptr;                       ///< rows x K
        float *sh_gate = nullptr, *sh_up = nullptr, *sh_g = nullptr;
        uint16_t* sh_h16 = nullptr;               ///< rows x n_ff: FP16 shared-expert SwiGLU
        float *parts = nullptr;                   ///< rows x K x n_embd: the routed experts' rows
        void *xq = nullptr;                       ///< rows x (n_embd/32) x 36: the q8_1 activations
        void *xq_e = nullptr;                     ///< the grouped experts' q8_1 activations (same shape)
        void *xil = nullptr;                      ///< the interleaved q8_1 rows the head's IL arm reads
        float *xr = nullptr;                      ///< the Hadamard-rotated rows (only when a layer folds)
        void* expert_scratch = nullptr;           ///< native_expert_grouped's scratch
        cudaEvent_t te0 = nullptr, te1 = nullptr;      ///< the debug stage timers
        void* cublas = nullptr;                   ///< cublasHandle_t for chunk-wide FP16/BF16 tensor-core GEMMs
        uint16_t* deq_w = nullptr;                ///< FP16 dequant scratch for dense projections
        int64_t deq_cap = 0;                      ///< capacity of deq_w in halves
        void* xh = nullptr;                       ///< the FP16 activation image (PF * zmax halves)
        uint16_t* xbf = nullptr;                  ///< the BF16 activation image (PF * n_embd halves)
        uint16_t* hc_xn16 = nullptr;              ///< GR_B * hc * n_embd BF16 normalized residual stack
        uint16_t* hc_lo16 = nullptr;              ///< GR_B * hc_lr BF16 low-rank HC state
        float* hc_gated = nullptr;                ///< GR_B * hc * n_embd FP32 HC up projection output
        int32_t* bounds_dev = nullptr;            ///< {0, rows} for the single-group tensor-core GEMM
        void* x_i8 = nullptr;                     ///< the MMQ-form int8 activation image native_expert_i8 reads
        void* scratch_i8 = nullptr;               ///< native_expert_i8's scratch
        // The FP16 tensor-core expert FFN (gemm_iq_f16_grouped over a contiguous ring run), sized by the wave's
        // entry cap: the activations in sorted entry order, the gate/up product, its FP16 SwiGLU, and the down
        // product before the scatter back into the token-major parts rows.
        uint16_t* xf = nullptr;                   ///< wave_entries x n_embd: the FP16 activations, entry order
        float* gu_out = nullptr;                  ///< wave_entries x 2*n_ff: the gate/up product
        uint16_t* hh = nullptr;                   ///< wave_entries x n_ff: the SwiGLU output
        float* dm = nullptr;                      ///< wave_entries x n_embd: the down product, entry order
        int32_t* plan_dev = nullptr;              ///< the grouped launch's plan block (pool layout)
        uint8_t* ring = nullptr;                  ///< the PCIe expert ring (ring_slots x slot_bytes)
        uint8_t* h_ring = nullptr;                ///< pinned host staging ring (same shape; null: pageable fallback)
        cudaStream_t copy_stream = nullptr;       ///< the ring's H2D stream
        cudaEvent_t ev_copy[16] = {};   ///< one per ring group (see pf_ring_depth_)
        cudaEvent_t ev_calc[16] = {};   ///< the compute stream's use of that ring group
        cudaEvent_t ev_expert_a = nullptr, ev_expert_b = nullptr;
        // pinned host staging
        int32_t *h_tok = nullptr, *h_step = nullptr, *h_pos = nullptr, *h_ids = nullptr;
        float *h_ple = nullptr, *h_w = nullptr;
        int32_t* h_plan = nullptr;                ///< the plan block, pinned (slot 0)
        int32_t* h_plan_slot[16] = {};  ///< rotating pinned plan blocks
        cudaEvent_t ev_plan[16] = {};   ///< one per plan block: its upload's end
        unsigned long long* h_ptr = nullptr;
        int32_t* h_ent_tok = nullptr;             ///< pinned: entry -> token (grouped order)
        int32_t* h_ent_dst = nullptr;             ///< pinned: entry -> parts row (token*K + j)
        int32_t* h_grp_start = nullptr;           ///< pinned: group -> first entry
        unsigned long long* h_grp_ptr = nullptr;  ///< pinned: group -> device blob address
        int32_t* keep_dev = nullptr;              ///< the GDN keep-row constants (16 ones)
        int32_t* nkeep_dev = nullptr;             ///< device int: the conv commit's row count
        int32_t* h_nkeep = nullptr;               ///< pinned host staging for nkeep_dev
        void* ple_scratch = nullptr;
        int64_t plan_i32 = 0, ptr_off = 0;
        // §328 B1 anatomy probe (HYDRAGEN_V2_PF_PROBE=1).  Counters and host clocks only: they never change
        // what the pass computes, and they are read out at the chunk's end.
        std::vector<uint8_t> seen_blob;         ///< (layer*n_expert + expert) streamed earlier in this pass
        int64_t probe_refetch = 0;              ///< blobs streamed again in a LATER chunk of the same pass
        int64_t probe_distinct = 0;             ///< distinct (layer,expert) blobs streamed in this pass
        int64_t probe_layer_distinct = 0;       ///< sum over (chunk,layer) of distinct experts routed
        double h_pub = 0, h_sort = 0, h_issue = 0, h_planup = 0, h_ffn = 0, h_rest = 0;  ///< host wall split, ms
        double c_copy = 0;                      ///< the copy stream's span over this chunk, ms
        cudaEvent_t cs0 = nullptr, cs1 = nullptr;   ///< the copy stream's per-layer span markers
        // §328 B1: which compute arm each stage actually took this chunk (a fast path that is
        // never taken is a call-shape defect, and the stage timers alone cannot show it).
        int64_t a_gdn_fast = 0, a_gdn_slow = 0;     ///< GDN: wide pipe vs the kVerifyMaxT block loop
        int64_t a_sh_fast = 0, a_sh_slow = 0;       ///< shared expert: cuBLAS f16 vs the native loop
        int64_t a_i8 = 0, a_i16 = 0;                ///< routed FFN: int8 vs f16 gather
        int64_t a_hc_fast = 0, a_hc_slow = 0;       ///< hyper-connection mixer: cuBLAS f16 vs the q8 arm
        // §328 B3 (HYDRAGEN_V2_PF_STAGE=1): record-only CUDA event spans over the pass's stages.  The
        // HYDRAGEN_V2_PF_DEBUG timers call cudaEventSynchronize at every boundary, which drains the pipeline
        // and so changes what they measure; these only record, and the elapsed times are read once after the
        // chunk's own sync.  Buckets are named in bulk_prefill.cpp's stage table.
        static constexpr int pf_n_stage_ = 9;        ///< span buckets
        static constexpr int pf_stage_slots_ = 50;   ///< spans per bucket per chunk (48 layers + slack)
        cudaEvent_t st_a[pf_n_stage_][pf_stage_slots_] = {};   ///< span starts
        cudaEvent_t st_b[pf_n_stage_][pf_stage_slots_] = {};   ///< span ends
        int st_n[pf_n_stage_] = {};                  ///< spans recorded in this chunk
        double st_ms[pf_n_stage_] = {};              ///< summed GPU ms per bucket, this chunk
    };
    bool bulk_alloc(std::string& err);
    void bulk_free_buffers();
    bool restore_expert_tier(cudaStream_t s, std::string& err);
    Pf* pf_ = nullptr;
    bool tier_released_ = false;
    int64_t tier_kept_slots_ = 0;   ///< slots a partial §329 release left mapped (0 = full §325 release)          ///< bulk_open released the expert tier's physical segments (shrink(0))
    int64_t tier_target_bytes_ = 0;       ///< mapped_bytes before release, restored at prompt->decode transition
    int64_t pf_rows_ = 0;                 ///< the pass's row capacity
    int64_t pf_sel_batch_ = 256;          ///< selection queries per scores launch (prefill.cpp's law)
    int64_t pf_ring_slots_ = 128;         ///< PCIe expert slots (two halves; a deep ring runs the copy beside the compute)
    bool pf_dbg_ = false;                 ///< HYDRAGEN_V2_PF_DEBUG=1: the wave census on stderr
    bool pf_stage_ = false;               ///< HYDRAGEN_V2_PF_STAGE=1: the §328 B3 non-syncing stage spans
    int64_t pf_wmma_hits_ = 0, pf_wmma_misses_ = 0;  ///< how many projections the tensor-core GEMM took
    int64_t pf_f16_hits_ = 0, pf_f16_misses_ = 0;    ///< expert waves the FP16 FFN took / had to hand back
    int64_t pf_xh_cols_ = 0;  ///< widest projection input the FP16 activation image holds (zmax)
    int64_t pf_xh_cap_ = 0;   ///< halves in p.xh: pf_rows_ * pf_xh_cols_
    int pf_plan_depth_ = 4;   ///< rotating pinned plan blocks (the upload is async); HYDRAGEN_V2_PF_PLAN_DEPTH
    int pf_ring_depth_ = 4;   ///< rotating expert ring groups (copy overlaps compute across waves);
                              ///< HYDRAGEN_V2_PF_RING_DEPTH.  The wave loop's plan gate (ev_plan) and the copy
                              ///< stream's ring gate (ev_calc) both cap how far ahead of the expert FFN the host
                              ///< may stage blobs, so they are the pass's copy-pipeline depth.
    int64_t pf_res_swaps_ = 1024;         ///< the tier retarget's swap floor at a chunk's epoch boundary
    bool pf_wmma_ = true;                 ///< HYDRAGEN_V2_PF_WMMA=0: keep the dp4a mmvq for the chunk's projections
    int64_t pf_wmma_min_ = 64;              ///< rows at which the tensor-core GEMM is worth its dequant pass
    bool pf_i8_ = false;                  ///< HYDRAGEN_V2_PF_I8=1: the int8 prompt experts where the shipped rule takes them
    bool pf_f16ffn_ = true;               ///< HYDRAGEN_V2_PF_F16FFN=0: keep the staged (dp4a/int8) expert FFN
    int64_t pf_wave_ = 16;                ///< experts per grouped launch (matches frozen MMQ_GROUP=16; tight max_take)
    int64_t pf_wave_entries_ = 16384;     ///< entries per grouped launch (avoids splitting hot experts at 7,168 rows)
    int64_t pf_slot_bytes_ = 0;           ///< one expert blob
    // §328 B1 anatomy probe.  Diagnostic only: HYDRAGEN_V2_PF_PROBE=1 turns on the census, and the three
    // SKIP knobs price a stage by removing it (results invalid, timing valid) — never ship them enabled.
    bool pf_probe_ = false;               ///< HYDRAGEN_V2_PF_PROBE=1: blob census + host wall split per chunk
    bool pf_skip_h2d_ = false;            ///< stream no expert blobs: the ring keeps stale bytes (timing arm)
    bool pf_skip_ffn_ = false;            ///< launch no routed FFN (timing arm)
    bool pf_skip_wave_ = false;           ///< run no routed-expert wave loop at all (timing arm)
    int64_t pf_alloc_dev_ = 0, pf_alloc_pin_ = 0;   ///< bytes bulk_alloc() asked the card / pinned host for
    bool pf_alloc_census_ = false;        ///< HYDRAGEN_V2_PF_ALLOC=1: per-buffer footprint table (the §329 anatomy step)
    std::vector<std::pair<std::string, int64_t>> pf_alloc_tab_;   ///< (buffer, bytes) in allocation order, census arm only
    BulkStats pf_stats_{};
};

}  // namespace hydragen
