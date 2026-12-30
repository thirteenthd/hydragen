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

#include "hydragen/layer_schedule.hpp"
#include "hydragen/lora_adapter.hpp"
#include "hydragen/strata_loop_adapter.hpp"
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
#include "strata/kernels/window_limits.hpp"

#include <cstdint>
#include <cuda_runtime.h>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

// §353 M2-B BasinKV: forward declarations only.  CompositionHook carries a BasinKvHostArena* (it is null on
// every shipped path) and one helper whose parameter is the attention pool struct; the definitions stay in
// their own headers, so nothing here grows the include graph.
namespace strata { namespace kernels { struct QsaAttnPools; } }

namespace hydragen {

class BasinKvHostArena;

/// §446 (M6-Win3): parse a --pool-affinity / HG_POOL_AFFINITY word: 'auto', 'p-cores' (or 'pcores'),
/// 'all'.  False on anything else, `out` untouched on failure, so the serve path can print one clean
/// error instead of guessing.
bool parse_pool_affinity(const std::string& s, strata::kernels::cpu::PoolAffinity& out);

/// §449 (M6-Win4): resolve the OWNING pool's worker count.  An explicit count (>0) wins VERBATIM -
/// every caller that pins a count keeps its exact posture (pool.cpp:793 short-circuits the pool's own
/// sizing).  Otherwise: a hybrid CPU with a hybrid-aware affinity (Auto or PCores, i.e. != All)
/// answers 0, and the ExpertPool's own rule at pool.cpp:798 (`topo_.is_hybrid && affinity_ != All`)
/// sizes it to max(1, p_cores - 1) pure physical P-cores (7 on the 8P+12E i7-14700K).  Everything
/// else - every non-hybrid CPU (the ms01 Ryzen fleet), affinity All - takes `default_non_hybrid`
/// (11), the count every certified ms01 stage §331-§358 ran with.  Pure: the caller passes what
/// detect_cpu_topology saw; the unit suite grades the whole table with no topology and no CUDA.
int v2_resolve_pool_threads(int explicit_threads, bool is_hybrid,
                            strata::kernels::cpu::PoolAffinity affinity,
                            int default_non_hybrid = 11);

/// §446 (M6-Win3): the demand-aware tier-keep ask, pure so the unit suite grades it with no model and
/// no CUDA context.  An explicit HG_PF_TIER_KEEP_MIB (env_set) wins VERBATIM - 0, 1200, 4086, whatever
/// the operator wrote (Gate 2 pinned parity rides 1200, the §325 full release rides 0).  Otherwise a
/// tier above 8,192 MiB (the 24 GB+ cards) asks for its own size in MiB: the §336-B1 borrow line
/// min(xc.bytes() - pf_need_bytes_, keep_ask_mib << 20) then lands on xc.bytes() - pf_need_bytes_, so
/// borrow_expert_tail() borrows ONLY the pass's exact footprint instead of the 6,064 slots the fixed
/// 4,086 ask left it taking.  At or below 8,192 MiB (the 12 GB fleet - ms01's 6,394 MiB tier) the
/// answer is the shipped 4,086 MiB verbatim: the §335-P2B-2 default, byte-identical (Phase B parity).
int64_t v2_auto_pf_tier_keep_mib(int64_t tier_bytes, int64_t env_mib, bool env_set);

/// v0.4.0 M15 (M7-A fast MoE combine): pure eligibility predicates shared by fetch() and the unit suite.
/// `m7a_fused_hits_eligible` relaxes the fused_hits floor from n > 1 to n >= 1 (up to T=16) when
/// `m7a_on` is true; `m7a_all_hit_combine_eligible` selects the direct hit_out_ combine when every
/// routed row in the layer-window is already resident (pub_entries == n * K).
bool m7a_fused_hits_eligible(bool m7a_on, bool dec_fast, bool hits_on, int64_t pub_entries,
                             bool dec_batch_c, int n);
bool m7a_all_hit_combine_eligible(bool m7a_on, bool fused_hits, int64_t pub_entries, int n, int K);

/// §541 (M9-A ITEM 1, A-GI): the tolerated-probe law, in code.  CUDA records EVERY non-success return in the
/// calling thread's last-error slot, and a successful call never clears it.  So a probe that deliberately
/// tolerates a non-success answer - `cudaEventQuery`/`cudaStreamQuery` asked only "is it done yet", and
/// `cudaErrorNotReady` is the expected answer for work still moving - leaves that code PENDING until the next
/// `cudaGetLastError()`.  In this engine the next one is usually a kernel wrapper's success test
/// (v2_kernels.cu), where a stale 600 reads as "the launch failed": that is the A-GI 400
/// (`begin_window: gather_indexer failed`) with nothing wrong on the stream.  Every tolerated probe in the
/// engine wraps its call in this.  It consumes the code the probe itself created and returns `q` unchanged,
/// so the call site still reads as a test.
inline cudaError_t hg_query_take(cudaError_t q) {
    if (q != cudaSuccess) (void) cudaGetLastError();
    return q;
}

/// M10-A: persistent pinned host staging + event-synchronized single-H2D uploader for per-stream QSA page tables
/// (`page_table` + `slot_tab` across all KV layers).  Replaces the 24x legacy stream-0 synchronous `cudaMemcpy`
/// calls in `CompositionHook::update_pages` / `update_pages_basin` with ONE `cudaMemcpyAsync` on the execution
/// stream.  Zero-tax: allocated once per hook (lazy-grown if max_cells increases), freed in `close()`.
struct PinnedPageTableStaging {
    int32_t* host = nullptr;
    size_t cap = 0;                 ///< capacity in int32_t elements
    cudaEvent_t ev = nullptr;       ///< disable-timing event recorded after each async H2D
    bool pending = false;           ///< true while a prior async H2D may still be reading `host`
    int64_t uploads = 0;            ///< total batched async uploads issued (census / unit tests)

    bool ensure(size_t elems, std::string& err);
    bool wait_idle(std::string& err);
    bool upload_async(int32_t* dst_dev, size_t elems, cudaStream_t stream, std::string& err);
    cudaEvent_t pending_event() const { return pending ? ev : nullptr; }
    void close();
};

/// M10-A: pure host-side page-table layout filler shared by `update_pages`, `update_pages_basin`, and unit tests.
/// Layout of contiguous buffer `dst` (`n_qsa * (granules + slot_slots)` int32_t elements):
///   [0 .. n_qsa * granules)                          -> per-layer granule page_tables (`QsaState::page_table`)
///   [n_qsa * granules .. n_qsa * (granules + slots)) -> per-layer page slot_tabs (`StreamCtx::slot_tab`)
/// When `host_slots != nullptr`, entries with `host_slots[i] >= 0` use the §372 BasinKV negative encoding.
void fill_page_tables_host(int32_t* dst, int64_t n_qsa, int64_t granules, int64_t slot_slots, int64_t gpp,
                           const PagedKvPool& kv, const std::vector<PageId>& pages,
                           const std::vector<int32_t>* host_slots = nullptr);

class CompositionHook : public LayerHook {
    // §351 (351 M5-A2): forward declaration only.  Config::shared_streams borrows a map of these, and the
    // definition stays private below (composition.hpp: StreamCtx) - a caller outside the class can take a
    // streams_map() address with `auto` but never names the type, which is exactly the borrow's surface.
    struct StreamCtx;
public:
    struct Config {
        int64_t max_cells = 4608;      ///< per-stream context capacity (RoPE table, selection buffers)
        bool gdn_bf16 = true;          ///< §308: bf16 state (Mode B); false = fp32 (Mode A, the oracle form)
        bool use_hits = false;         ///< GPU hit path (off for parity, on for the speed runs)
        /// §342 M4-A: force the CPU expert pool's window-invariant arithmetic (`NativeArithmetic::WindowInvariant`)
        /// on every window, not only the speculative ones.  Default OFF: shipped serving and the parity arms keep
        /// `Default` and its bits.  A speculative window is the one place where the same token must produce the
        /// same expert row at width 1 and at width n, and `Default` switches row arithmetic between `nt == 1`
        /// (ggml-cpu's singleton dot) and `nt >= 2` (Strata's multi-token IQ kernels).
        bool spec_invariant_pool = false;
        /// §328f (PCIe expert streaming on the decode path): the share of each layer's MISSES the GPU computes
        /// itself, reading the expert blob over PCIe from the pinned arena, instead of the CPU pool computing it.
        /// 0 (default) = today's path: every miss goes to the CPU pool.  The pool's `pcie_num`/256 is the fixed
        /// share; the arena must be registered (device-addressable) or the pool refuses the share and the layer
        /// runs as before.
        double pcie_frac = 0.0;
        /// v0.4.0 M17-D: closed-loop concurrency-gated PCIe expert share (--pcie-frac auto).
        bool pcie_auto = false;
        /// §346 M4-4A (GPU Top-64/argmax sampling): finish_window runs v2k::logits_topk64_rows on the window's
        /// head_logits_ slices and writes each emitting row's exact top-64 (val,id) pairs into mapped pinned
        /// h_topk_val_/h_topk_id_, skipping the ne x 993 KB D2D into c.logits; the sampler reads the 512 B/row
        /// instead of the full row.  Default FALSE: existing callers (the core_test arms) keep the shipped
        /// full-row path byte-for-byte.  serve arms it from HG_GPU_TOPK (default ON there, legal only
        /// because the §346 gate 2 proves byte-identical output at ON - the §344 SPEC_GRAPH precedent).
        bool gpu_topk = false;
        /// v0.4.0 M14 (§590): the quantized KV page posture every stream this hook binds runs in.  It comes from
        /// hydragen serve's `--kv` / HG_KV_FORMAT resolution (hydragen_serve.cpp), and bind_stream turns it into the
        /// existing `strata::core::QsaState` quantization flags (kv_int8 / kv_hybrid / kv_q4 / kv_rot) plus the
        /// attention pools' `kv_q4_split` posture - so the format travels on the flags the kernels already read and
        /// no new state field, no new arena and no new layout law exists.  KvFormat::kInt8 is the shipped default
        /// and is the exact posture every pre-M14 receipt ran: at that value bind_stream sets the one flag it always
        /// set, the pool selection takes the same branch it always took, the KV append kernel is the same launch,
        /// and the hook is byte-identical.
        KvFormat kv_format = KvFormat::kInt8;
        // ---- §366 (350 M5-A): the standalone 2-lane ping-pong probe's BORROW knobs.  Every one defaults to
        // 0/nullptr, and at those defaults open() takes the shipped OWNING path byte for byte: it constructs
        // its own ExpertPool, cudaMallocs + fills + registers its own RoPE tables, opens its own PLE shard,
        // and sizes the window at strata::kernels::kWindowMaxT (16).  Nothing here changes an existing caller.
        //
        // WHY BORROWING EXISTS.  The M5-A probe runs two graphed decode lanes (Lane A on stream_A, Lane B on
        // stream_B) interleaved LAYER BY LAYER on ONE host thread, so Lane A's CPU expert-pool wall hides behind
        // Lane B's graphed GPU front and the other way round.  Two hooks are needed (each owns its window
        // buffers, its publish event and its captured graphs), but ONE CPU expert pool and ONE RoPE table: the
        // ping-pong is single-threaded, so the pool is never entered by two callers at once and needs no mutex,
        // and a second RoPE table would be duplicated VRAM for identical numbers.  A borrower never frees what
        // it did not construct - close() releases only what it owns (see owns_pool()/owns_rope()/owns_ple()).
        strata::kernels::cpu::ExpertPool* shared_pool = nullptr;   ///< non-null: borrow it, never delete it
        float* shared_rope_cos = nullptr;   ///< BOTH non-null: borrow the tables, skip malloc/copy/rope_table_set
        float* shared_rope_sin = nullptr;   ///< (one null half = the shipped owning path, both tables built here)
        strata::kernels::PleTable* shared_ple = nullptr;  ///< non-null: borrow the mapped shard, never close it
        /// > 0 and <= kWindowMaxT: size MT_ and the hit-path/sink buffers to it, so a narrow lane-B hook costs a
        /// fraction of a window's VRAM.  0 (or anything above kWindowMaxT) keeps the shipped 16 verbatim.
        /// A borrower that shares the owner's RoPE table must not ask for more `max_cells` than that table was
        /// built for; the probe gives both hooks the same capacity.
        int window_max_t = 0;
        /// §367 (350 M5-A Gate 4 amendment): SINGLE-OWNER RESIDENCY.  Non-null: this hook does not open or run
        /// a ResidencyService of its own.  It feeds its routing census into the owner's service - so every lane
        /// of every arm counts into ONE histogram - and it never fires a swap.  Default nullptr = the shipped
        /// owning path, byte-identical for every existing caller.
        /// WHY IT MUST BE ONE OWNER.  Each hook holds a PRIVATE res_ vector (composition.hpp:893, built at
        /// composition.cpp:286) and hands it to the CPU pool as `disp_.host_res` (:325) plus a device mirror for
        /// the router (:638).  Two live services over one shared ExpertPool would each move slots in that tier
        /// while keeping their own map of where the experts are: the second hook's stale res_ then names a slot
        /// another expert now owns, and the pool computes the WRONG expert for a row it believes is a hit.  That
        /// is a correctness failure, not a slowdown, so a borrowing hook must reload its view (refresh_residency)
        /// after every epoch the owner advances.
        ResidencyService* shared_res_svc = nullptr;
        /// §351 (351 M5-A2): ZERO-COPY STREAMS BORROW.  Non-null: this hook does not own a streams map - it
        /// reads and runs the OWNER's, the same map bind_stream/unbind_stream/update_pages maintain.  The
        /// M5-A2 serve ping-pong binds every stream once on hook A and lets hook B run rows of that same map
        /// on its own lane: one page table, one QSA staging set, one state handle per stream, no second copy
        /// of any of it.  A borrower never binds, never unbinds and its close() never frees borrowed streams
        /// (owns_streams()/posture_for report the axis).  Default nullptr = the shipped owning path,
        /// byte-identical for every existing caller.
        std::unordered_map<int64_t, StreamCtx>* shared_streams = nullptr;
        // §308 M1b: the L4 epoch swap over the tier.  Off by default: the parity arms keep the frozen
        // oracle's static tier, and only the speed arms retarget it from the live routing.
        // A hook with `shared_res_svc` set must leave this disabled; open() refuses the combination.
        ResidencyService::Config residency;
        /// §449 (M6-Win4): the CPU expert pool's workers.  0 = AUTO (the new default): the owning pool's
        /// count goes through v2_resolve_pool_threads - 7 pure physical P-cores on a hybrid CPU with
        /// Auto/PCores affinity, 11 on every non-hybrid CPU (the count every certified ms01 stage
        /// §331-§358 ran, verbatim).  Any explicit >0 still wins VERBATIM (pool.cpp:793 short-circuit).
        int pool_threads = 0;
        /// §446 (M6-Win3): hybrid-CPU worker placement for the OWNING pool (a borrower takes the owner's
        /// pool and never reads this).  Auto on a NON-hybrid CPU takes the exact same topology branch as
        /// All (pool.cpp:337 Windows, :517 Linux: `affinity == All || !is_hybrid`), so the Ryzen fleet's
        /// pool is unchanged; on a hybrid CPU (the i7-14700K bench box) Auto keeps the workers on the
        /// physical P-cores, off the E-core straggler barrier.
        strata::kernels::cpu::PoolAffinity pool_affinity = strata::kernels::cpu::PoolAffinity::Auto;
        std::string ple_gguf;          ///< the PLE table shard (the second native GGUF); empty: no PLE
        std::string native_gguf;       ///< the metadata shard (first --native): PLE hash constants + rope config
        /// M12-A: optional logical-visit -> physical-layer schedule (null = LinearLayerSchedule(g.n_layers)).
        /// Caller owns the pointee for the hook's lifetime when non-null.
        const ILayerSchedule* schedule = nullptr;
        /// v0.4.0 M15: allow D3 whole-step SM-wait conditional CUDA graph when residency auto-tiering resolves ON.
        /// Ping-pong lane B sets this false so it allocates 0 B of whole-step buffers even on 24 GB+ GPUs.
        bool allow_whole_step_graph = true;
        /// v0.4.0 M19-1: enable phase-change residency cadence in ResidencyService.
        bool res_auto_cadence = false;
        /// v0.5.0 M20: co-paged 1-slot pruned-tail value moment residual in sparse QSA decode attention.
        /// Default false so standalone callers/tests keep 0.000e+00 baseline unless explicitly armed;
        /// hydragen_serve arms from --qsa-tail-residual / HG_QSA_TAIL_RESIDUAL (default ON in serve).
        bool qsa_tail_residual = false;
        float qsa_tail_beta = 1.0f;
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
    /// M10-A: bind the execution stream used by batched async `update_pages` / `update_pages_basin` uploads.
    /// Null keeps synchronous stream-0 ordering for standalone callers/tests that do not pass an explicit stream.
    void set_exec_stream(cudaStream_t s) { table_stream_ = s; }
    /// M10-A: non-null when an async page-table H2D is pending on `table_stream_` so secondary non-blocking
    /// streams (e.g., ping-pong lane B) can issue `cudaStreamWaitEvent(sB, ev, 0)` without host blocking.
    cudaEvent_t table_upload_event() const { return table_stage_.pending_event(); }
    int64_t page_table_uploads() const { return table_stage_.uploads; }
    bool update_pages(int64_t stream_id, const std::vector<PageId>& pages, std::string& err,
                      cudaStream_t stream = nullptr);
    /// §353 M2-B BasinKV: the spilled-page form of `update_pages`.  `pages` is the same per-QSA-layer
    /// interleaved logical list, carrying `kNoPage` where a page has moved to the host arena; `host_slots[i]`
    /// >= 0 says logical page i lives in BasinKV host slot `host_slots[i]`, whose table entries are encoded
    /// `-(h + 2)` page-level (`slot_tab`, the indexer gather) and `-((h * gpp + g) + 2)` granule-level
    /// (`QsaState::page_table`, the attention kernels).  With every host slot -1 it does exactly what
    /// `update_pages` does; it is only ever called when an arena is wired, and the spill rewrites these
    /// tables OUTSIDE the captured graph, so no graph is re-captured and no spin node enters it.
    bool update_pages_basin(int64_t stream_id, const std::vector<PageId>& pages,
                            const std::vector<int32_t>& host_slots, std::string& err,
                            cudaStream_t stream = nullptr);
    /// §353 M2-B BasinKV: wire (or unwire) the mapped-pinned host arenas.  Null is the shipped posture: the
    /// hook allocates nothing, its pools' host fields stay null, and `update_pages_basin` is never called.
    void set_basin_kv(BasinKvHostArena* arena) { basin_ = arena; }
    BasinKvHostArena* basin_kv() const { return basin_; }
    /// M12-B: attach (or detach) a pluggable GPU LoRA adapter bank.  Null or inactive leaves 0 B of scratch
    /// allocated and keeps the zero-LoRA path 0.000e+00 bit-identical.  Caller owns the pointee.
    bool set_lora_adapter(const ILoraAdapter* adapter, std::string& err);
    const ILoraAdapter* lora_adapter() const { return lora_; }
    bool set_stream_lora(int64_t stream_id, int32_t lora_id);
    int32_t stream_lora(int64_t stream_id) const;
    int64_t lora_scratch_bytes() const { return lora_scratch_bytes_; }
    bool set_loop_adapter(const StrataLoopAdapter* adapter, std::string& err);
    const StrataLoopAdapter* loop_adapter() const { return loop_adapter_; }
    int64_t loop_scratch_bytes() const { return loop_scratch_bytes_; }
    /// §374 (A): register the probe's host-read proof counter (a device unsigned long long).  serve never calls
    /// this, so the field stays null and the kernels' increment is a null check that never fires.
    void set_basin_reads(unsigned long long* dev_counter) { basin_reads_ = dev_counter; }
    /// §375 discriminator (2): the probe's indexer host-hit counter (a device unsigned long long), passed to
    /// idx_gather_f16.  serve never calls this, so the shipped gather keeps its null counter.
    void set_basin_idx_reads(unsigned long long* dev_counter) { basin_idx_reads_ = dev_counter; }
    /// §375 discriminator (3): one gathered indexer row plus the addressing law the probe needs to compare it
    /// against basin_->dev_idx.  Test-only: it reads state and changes none.  The dense window (idx_pooled) and
    /// the slot table (slot_tab) are DEVICE allocations, so the row and the slot come back through CUDA copies -
    /// a caller must never dereference either pointer.  Pass host_row = nullptr to ask only for the law (slot,
    /// idx_dim, rows_per_page) before sizing a buffer.  False on any out-of-range or unbound argument.
    bool idx_row_view(int64_t stream_id, int64_t qsa_i, int64_t block, uint16_t* host_row, int64_t host_row_cap,
                      int32_t* slot, int64_t* idx_dim, int64_t* rows_per_page) const;

    /// One row of the window: the stream, the token to embed, and its absolute position in the sequence.
    struct WindowRow {
        int64_t stream_id = 0;
        int64_t token = 0;
        int64_t pos = 0;        ///< absolute cell index (0-based) this row writes
        bool first = false;     ///< the stream's first token: zero the state and broadcast R
        /// §336-C2 (1): does this row ANSWER anything?  A row that feeds a prompt cell has no token to
        /// sample, so its output_hc mix, its `native_mmvq_il` row and its logits copy-out are dead work.
        /// The caller sets it (`pos + 1 >= prompt_tokens`); HG_SKIP_PROMPT_LOGITS=0 leaves the
        /// head running for every row exactly as dc5b2a0e did.
        bool need_logits = true;
        /// §342 M4-A: this row is a SPECULATIVE proposal of its stream's run.  A window with no speculative row
        /// runs the shipped path exactly - no extra launch, no extra byte, no extra branch taken.  Where they
        /// exist, the rows of one stream's run are CONTIGUOUS in the window, start at that stream's `pos_next`,
        /// and number 1..8; the state they touch is verified without being written, and the caller then decides
        /// how many of them keep with `commit_speculative`.
        bool speculative = false;
        float loop_flag = 0.0f;
    };

    /// Window prep, OUTSIDE the layer loop and outside any capture: embed the token, broadcast the residual,
    /// fill the step records and positions, stage the PLE rows, and refresh the device page tables.
    bool begin_window(const std::vector<WindowRow>& rows, cudaStream_t s, std::string& err);

    /// After the last layer: the final mix + native head for every row; logits land in per-stream device
    /// buffers (`logits_dev(stream_id)`).
    bool finish_window(const std::vector<WindowRow>& rows, cudaStream_t s, std::string& err);

    /// v0.4.0 M15 (D3 solo 1-thread SM-wait whole-step conditional CUDA graph): attempt to run all n_visits_
    /// of the current solo (C == 1, !pp) window (T <= 16) as one master conditional graph.  Inert (returns
    /// true with ran_out=false) when disabled or when the window is ineligible.  Returns false only on a
    /// real runtime/CUDA/pool failure (setting `err`).
    bool try_run_whole_step(cudaStream_t s, double& ms_out, bool& ran_out, std::string& err);
    bool m7a_fast_combine_enabled() const { return m7a_fast_combine_; }
    bool whole_step_graph_enabled() const { return whole_step_graph_; }
    bool ws_sm_wait_enabled() const { return ws_sm_wait_; }
    int64_t whole_step_active_keys() const;
    const float* logits_dev(int64_t stream_id) const;
    /// The window's own row logits: head_logits_ holds one row per window row, in row
    /// order.  logits_dev is the per-stream copy, where the stream's LAST row wins, so a
    /// caller that wants every position's logits - the chunked-prefill parity comparison
    /// against the one-token arm - reads them by row here.
    const float* logits_row(size_t row) const;

    /// §346 M4-4A: with Config::gpu_topk ON, finish_window also leaves each EMITTING window row's exact top-64
    /// in mapped pinned host memory.  These map a window row through the same emit list as logits_row: the
    /// value array is descending (ties by smaller id), the id array is the matching vocab ids (a tail padded
    /// with id -1 means the row held fewer than 64 non-NaN values).  Null when the lever is off or the row
    /// emitted nothing.  The caller must have synced the window stream before reading them.
    const float* topk_val_row(size_t row) const;
    const int32_t* topk_id_row(size_t row) const;
    bool gpu_topk_enabled() const { return gpu_topk_; }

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
    // §336-B1 amendment 2 (Architect ruling): a borrow is a tier teardown of exactly the kind this counter
    // prices, so a borrow arm's bulk_close is timed and logged by the serve path with ZERO serve.cpp edits.
    // Engine internals read the private fields directly (tier_released_ / tier_borrowed_), never this accessor.
    bool tier_released() const { return tier_released_ || tier_borrowed_; }
    int64_t bulk_max_rows() const { return pf_rows_; }

    /// §336-A VRAM headroom guard.  The serve calls it at request admission and before every decode window:
    /// when card-free falls under `min_free_bytes`, retire whole expert-tier segments from the tail (the §329
    /// partial-release mechanism, round-DOWN so the floor is guaranteed) and drop the residency entries that
    /// pointed past the kept slice.  True when the card already has the headroom, the tier is released (a bulk
    /// pass owns it), or the tier cannot shrink; false only when a driver call failed.  No-op arithmetic: it
    /// never runs inside a pass and never grows anything back.
    bool ensure_vram_headroom(int64_t min_free_bytes, std::string& err);

    /// §336-B2: the OTHER direction of the elasticity - grow the expert tier back toward `full_bytes()` when the
    /// card has room again (the serve calls it at slot end, once the wave that squeezed the tier has drained).
    /// Inert while a bulk pass owns the tier (released or borrowed) or the tier is already whole.  Hysteresis:
    /// it grows ONLY when card-free >= `headroom_bytes + min_delta_bytes`, so a tier that was just shrunk for a
    /// new admission cannot immediately regrow the same bytes (shrink/grow thrash).  `want` leaves
    /// `headroom_bytes` on the card, so the #2065 line can never fire behind this either.  On a real grow it
    /// reopens the admission cursors at the old slot line and refills ONLY the new slots (residency epoch with
    /// a swap floor of the delta; profile fill when residency is off), marks the §331f router mirror dirty, and
    /// prints one stderr line.  True when nothing needed growing; false only on a driver failure.
    bool try_grow_expert_tier(int64_t headroom_bytes, int64_t min_delta_bytes, cudaStream_t s, std::string& err);

    /// Read `n` consecutive cells of one bound stream - absolute positions `pos0 .. pos0+n-1`, the stream's
    /// `pos_next` must equal `pos0` - through the prompt-kernel entries.  The caller owns the pages exactly as
    /// the window loop owns them: claim the page at every `page_tokens` boundary, seal the finished pages inline,
    /// and `update_pages` before the call, so the device page table covers the whole chunk.
    /// `logits_stride` > 0 also runs the head at every that-many-th cell of the chunk and calls
    /// `on_logits(cb_ctx, absolute_position, logits)`; 0 runs it for the last cell only (the answer token).
    /// §343 M4-2: zero-VRAM prompt-tap capture.  A non-null `tap_cap` asks the pass to also capture the
    /// DFlash2 tap features (the same df2_tap_gr fold the window path takes at enable_taps layers) for the
    /// chunk rows that fall in [first_pos, first_pos+n_rows), straight into pinned HOST memory.  Inactive
    /// (0 B allocated, 0 extra kernels) when null.  When set: at each tap layer, right after the FFN
    /// combine, <= 64-row tiles run into one 64*N*4 B device scratch and cudaMemcpyAsync into `host`
    /// (row-major [row][tap][N]); the scratch is freed at bulk_close, so the capture costs <= 100 MiB of
    /// pinned host RAM and 0 B of permanent VRAM.
    struct BulkTapCapture {
        int64_t first_pos = 0;      ///< absolute cell of host row 0
        int64_t n_rows = 0;         ///< rows to capture: [first_pos, first_pos + n_rows)
        float* host = nullptr;      ///< pinned host, n_rows * n_taps * N floats
    };
    /// v0.3.5 V1 (the Architect's public-API ruling) + the chunk-split fixup: one SLICE of one SVE1 image
    /// inside a bulk chunk.  `seg_off` counts the slice's first row from the vision chunk's own `base_cell`
    /// (see BulkVisionChunk); the slice occupies `eff` cells [base_cell + seg_off, base_cell + seg_off + eff),
    /// where eff is `n_rows` or, when n_rows is 0, the grid rows t*h*w - patch_start remaining from
    /// `patch_start`.  `patch_start` is the grid index the slice starts at: 0 for a whole image; when an image
    /// runs across a chunk boundary the caller declares one span per chunk, each slice ending at its chunk's
    /// last cell and starting patch_start rows into the grid, so the image's own cell - the rotary base its
    /// patches share - is base_cell + seg_off - patch_start.  `host_emb` is the caller-owned embedding of the
    /// SLICE, float32 [eff][n_embd], row-major, starting at patch_start (patch i of the grid is at grid
    /// coordinates i/(h*w), (i/w)%h and i%w).  The pass stages the rows' (t, h, w) rotary triples around the
    /// image (the mtmd law) and writes host_emb into the layer-0 input rows.  A slice must lie whole inside the
    /// chunk carrying it.  Null / 0 is the pure-text line.
    struct ImagePatchSpan {
        int64_t seg_off = 0;             ///< first slice row, counted from BulkVisionChunk::base_cell
        int64_t n_rows = 0;              ///< staged cells (0: every grid row from patch_start to t*h*w)
        const float* host_emb = nullptr; ///< the slice's [n_rows][n_embd], caller-owned, live until the chunk ends
        int64_t patch_start = 0;         ///< grid index the slice starts at (0: the image's first patch)
    };
    /// The caller-facing vision descriptor of a bulk chunk.  It may describe a whole prompt that spans several
    /// chunks: each chunk stages the spans its cells cover and ignores the rest, so the same descriptor can
    /// ride every slot of a chunked prompt (the spans of one prompt must never cover the same cell twice).
    /// `mrope_thw` is the vision reader's grid, int32 [n_img_spans][3], the k-th entry (t, h, w), required
    /// whenever n_img_spans > 0; the spans (their slices) must be sorted and must not overlap, and a slice that
    /// straddles the boundary of the chunk carrying it is a refusal.  `base_cell` is the absolute
    /// cell the vision chunk's row 0 belongs to; `span_cells` is the cell range the descriptor covers from
    /// base_cell (0: unspecified, only the spans themselves are checked).  A span whose slice completes its grid
    /// (patch_start + eff == t*h*w) advances the stream's rotary positions by max(t, h, w) - t*h*w behind its
    /// cell indices (the mtmd law; a single-frame image: max(h, w) - h*w); a slice that is still incomplete
    /// advances nothing here and the chunk holding its final patches counts it once.  With a null descriptor and
    /// the stream's delta 0 the pass is the 4b95efad sequence line for line, including a null M-RoPE table on
    /// every rope and indexer launch and no embedding copy.
    struct BulkVisionChunk {
        const int32_t* mrope_thw = nullptr;          ///< [n_img_spans][3]: (t, h, w) per span, in span order
        int64_t base_cell = 0;                       ///< the absolute cell of vision chunk row 0
        int64_t span_cells = 0;                      ///< cells the descriptor covers from base_cell (0: unspecified)
        const ImagePatchSpan* img_spans = nullptr;   ///< n_img_spans entries, caller-owned, in row order
        int64_t n_img_spans = 0;
    };
    bool bulk_prefill(int64_t stream_id, const int32_t* tokens, int64_t n, int64_t pos0, cudaStream_t s,
                      std::string& err, int64_t logits_stride = 0,
                      void (*on_logits)(void* ctx, int64_t abs_pos, const float* logits) = nullptr,
                      void* cb_ctx = nullptr,
                      /// §336-C2 (2), amended: mid-chunk durable-state snapshot inside ONE pass.  With `snap_at`
                      /// in (0, n) - always a multiple of the page width - the pass runs all n rows ONCE: every
                      /// projection, every routed expert, every layer visit happens a single time.  Only the
                      /// three genuinely row-sequential ops split at the boundary (the PLE history advance, the
                      /// GDN conv + recurrence, the QSA indexer append), and each layer's own durable slice is
                      /// lifted into the caller's `snap_host` at the EXACT byte offsets `save_state` writes.
                      /// The caller gets the checkpoint the sealed boundary needs without a second save_state and
                      /// without a second pass, so the prompt's last cells ride the chunk that was running
                      /// anyway.  -1/nullptr is the dc5b2a0e single-chunk path, byte for byte.
                      int64_t snap_at = -1, void* snap_host = nullptr,
                      const BulkTapCapture* tap_cap = nullptr,
                      /// v0.3.5 V1 (the Architect's public-API ruling): the chunk's vision descriptor (see
                      /// BulkVisionChunk).  Null is the shipped pure-text pass: no M-RoPE table, no Layer-0
                      /// embedding injection, no delta movement.
                      const BulkVisionChunk* vision_chunk = nullptr,
                      int loop_passes = 0, bool seen_end_think_before = false);

    /// §347 M3-1: coalesced multi-slot bulk prefill.  ONE layer-major sweep reads the chunks of
    /// several bound streams in one pass.  Every token-independent op - embed, the HC reads, all
    /// projections, the PLE fold's projections, the QSA projections, the selection scorer's row
    /// staging, the FFN router, the shared expert, the routed-expert waves and the combine, the
    /// head - runs ONCE over the concatenated `N_tot = sum(segs[i].n)` rows.  Only the four
    /// genuinely per-stream op families loop per segment: the PLE history advance (+ its snap
    /// lift), the GDN conv + recurrence and state in/out (+ snap), the QSA indexer append, block
    /// selection and attention, and the indexer scatter.  Each segment reads `n` consecutive
    /// cells of its own bound stream at absolute positions `pos0 .. pos0+n-1` (that stream's
    /// `pos_next` must equal `pos0`); segments must name distinct streams, and the caller owns
    /// each stream's pages exactly as `bulk_prefill` requires (claim, seal, `update_pages` before
    /// the call).  A one-segment call is the single-slot pass, byte for byte: the per-segment
    /// loops have exactly one iteration and every buffer offset is zero.
    struct BulkSegment {
        int64_t stream_id = 0;
        const int32_t* tokens = nullptr;   ///< `n` host cells
        int64_t n = 0;                     ///< this stream's rows in the pass
        int64_t pos0 = 0;                  ///< absolute cell of this stream's row 0
        int64_t snap_at = -1;              ///< in (0, n): lift this stream's durable slice at that cell
        void* snap_host = nullptr;
        int64_t logits_stride = 0;         ///< per-segment head, same law as `bulk_prefill`
        void (*on_logits)(void* ctx, int64_t abs_pos, const float* logits) = nullptr;
        void* cb_ctx = nullptr;
        /// v0.3.5 V1 (the Architect's public-API ruling): this segment's vision descriptor (see BulkVisionChunk),
        /// the same law as bulk_prefill's trailing parameter; null is the shipped pure-text segment.
        const BulkVisionChunk* vision = nullptr;
        int loop_passes = 0;
        bool seen_end_think_before = false;
    };
    bool bulk_prefill_multi(const std::vector<BulkSegment>& segs, cudaStream_t s, std::string& err,
                            const BulkTapCapture* tap_cap = nullptr);

    /// §347 M3-1: the coalesce plan, as pure logic (no CUDA, no engine state) so the serve wave and the
    /// `[coalesce_plan]` unit probe score the SAME function.  Given the pending prompts (each at its own
    /// `pos`), the page size, and the granted chunk width, it decides:
    ///   * `dedup_prefix` — the longest page-aligned token prefix shared by EVERY segment (all segments
    ///     starting at the same cell), capped by the shallowest boundary and honored only at >= `min_dedup`
    ///     tokens; 0 means no dedup.  The leader reads [pos, pos+dedup_prefix) alone; followers adopt it.
    ///   * `leader_prefix` — the leader's single-segment chunks that read the shared prefix.
    ///   * `passes` — the greedy page-aligned packing of the divergent suffixes: every chunk names its
    ///     segments and their row counts, and no chunk exceeds `max_pack` rows.  A chunk with >= 2
    ///     segments is one multi-segment `bulk_prefill_multi` pass.
    /// Segments whose boundary (deepest page edge strictly below prompt_tokens) is not above `pos` are
    /// skipped everywhere.  `seg` indices name the caller's input vector.
    struct CoalesceSeg {
        int64_t id = 0;
        const int32_t* toks = nullptr;
        int64_t prompt_tokens = 0;
        int64_t pos = 0;
        uint64_t prefix_seed = 0;   ///< M12-B: heterogeneous-LoRA segments never share leader_prefix dedup
    };
    struct CoalesceChunk {
        std::vector<int> seg;          ///< indices into the input
        std::vector<int64_t> take;     ///< rows for each named segment
    };
    struct CoalescePlan {
        int64_t dedup_prefix = 0;
        std::vector<CoalesceChunk> leader_prefix;
        std::vector<CoalesceChunk> passes;
    };
    static CoalescePlan coalesce_plan(const std::vector<CoalesceSeg>& segs, int64_t pt, int64_t max_pack,
                                      int64_t min_dedup = 256) {
        CoalescePlan out;
        const size_t K = segs.size();
        std::vector<int64_t> boundary(K, 0), at(K, 0);
        std::vector<char> live(K, 0);
        for (size_t i = 0; i < K; ++i) {
            boundary[i] = ((segs[i].prompt_tokens - 1) / pt) * pt;
            at[i] = segs[i].pos;
            live[i] = (boundary[i] > segs[i].pos) ? 1 : 0;
        }
        // §348 round-5 ruling (latent §347 bug, exposed at batch 8): resolve the
        // leader (first live segment) BEFORE the >=2-live check, compare against
        // segs[leader] not segs[0] (segs[0] may be dead), and scan L from
        // pos0 = segs[leader].pos with lp relative to pos0.  Phase-1 dedup is
        // gated on pos0 == 0, matching the serve-side adoption gate (f->pos == 0,
        // hydragen_serve.cpp:2149); with the scan bounded by bmin this makes
        // end = pos0 + dedup_prefix <= bmin by construction, so leader_prefix
        // chunks can never schedule takes past a page boundary.
        size_t leader = K;
        int64_t n_live = 0;
        for (size_t i = 0; i < K; ++i) if (live[i]) { if (leader == K) leader = i; ++n_live; }
        if (n_live >= 2) {
            const int64_t pos0 = segs[leader].pos;
            bool same = true;
            int64_t bmin = boundary[leader];
            for (size_t i = 0; i < K; ++i) {
                if (!live[i]) continue;
                if (segs[i].pos != pos0) same = false;
                if (segs[i].prefix_seed != segs[leader].prefix_seed) same = false;
                bmin = std::min(bmin, boundary[i]);
            }
            if (same && pos0 == 0) {
                const int32_t* a = segs[leader].toks;
                int64_t L = pos0;
                while (L < bmin) {
                    bool eq = true;
                    for (size_t i = 0; i < K && eq; ++i)
                        if (live[i] && segs[i].toks[L] != a[L]) eq = false;
                    if (!eq) break;
                    ++L;
                }
                int64_t lp = ((L - pos0) / pt) * pt;
                if (lp >= min_dedup) out.dedup_prefix = lp;
            }
        }
        // leader prefix: the first live segment reads [pos, pos+dedup_prefix) alone.
        if (out.dedup_prefix > 0 && leader < K) {
            const int64_t end = segs[leader].pos + out.dedup_prefix;
            while (at[leader] < end) {
                int64_t take = std::min(max_pack, end - at[leader]);
                take = (take / pt) * pt;
                if (take < pt) break;
                CoalesceChunk c; c.seg.push_back((int) leader); c.take.push_back(take);
                out.leader_prefix.push_back(c);
                at[leader] += take;
            }
        }
        // divergent suffixes: greedy page-aligned packing, one pass at a time.
        for (;;) {
            CoalesceChunk c;
            int64_t budget = max_pack;
            for (size_t i = 0; i < K; ++i) {
                if (!live[i] || at[i] >= boundary[i] || budget < pt) continue;
                int64_t take = std::min(budget, boundary[i] - at[i]);
                take = (take / pt) * pt;
                if (take < pt) continue;
                c.seg.push_back((int) i);
                c.take.push_back(take);
                budget -= take;
            }
            if (c.seg.empty()) break;
            for (size_t j = 0; j < c.seg.size(); ++j) at[(size_t) c.seg[j]] += c.take[j];
            out.passes.push_back(c);
        }
        return out;
    }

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
    /// §336-C2 (2): whether the prompt's last cells may ride the last bulk chunk (HG_BULK_TAIL).
    /// The serve loop asks once per request, never per chunk.
    bool bulk_tail_enabled() const { return bulk_tail_; }

    /** (1) is the serve loop's, not just the head's: with the switch OFF the serve loop must sample EVERY
     *  window row exactly as dc5b2a0e does, or "=0" is not the shipped path (rule #4402). The head gates on
     *  this same flag, so the two halves of the lever move together. */
    bool skip_prompt_logits_enabled() const { return skip_prompt_logits_; }
    /// §337: the switch banner the gate arm reads back (the engine's own posture, not the environment's guess).
    bool idx_lazy_gather_enabled() const { return idx_lazy_gather_; }
    bool dec_graph_enabled() const { return dec_graph_ && idx_lazy_gather_; }

    /// §351 (351 M5-A2): does this hook already hold a captured (T, layer) key set for width `t`?  The serve
    /// ping-pong's CAPTURE-SAFETY LAW reads it: cudaStreamBeginCapture for a T-key runs inside execute() at
    /// layer 0, so a lane whose key is NOT yet captured must run its warmup window serially - two lanes
    /// capturing on two streams inside one interleaved window is the one shape the capture machinery never
    /// saw.  True means "a replay or a repatch, never a capture": graph_[t].valid is set only by a successful
    /// capture_graph_key, and a later sig/shape mismatch costs a repatch or an eager layer, not a recapture.
    bool graph_ready(int t) const { return t >= 1 && t <= kGraphMaxT && graph_[t].valid; }

    /// Retarget the expert tier at the next window end, keyed off the routing counted so far (§308 residency
    /// service).  The serve path calls it when a slot's prompt read finishes: the prompt's routed census is
    /// the census its reply is about to route, and waiting for the epoch cadence to notice spends the first
    /// ~30-90 decoded tokens cold.  `min_swaps` floors that epoch's swap budget for the whole network.
    void residency_break(int64_t min_swaps = 0);

    /// §328 A2: what the residency policy saw - the two routing histograms it ranks by, and which one the last
    /// epoch read.  The census line prints it so a tier that is cold is attributable, not guessed.
    const ResidencyService::Stats& residency_stats() const { return res_svc_p_->stats(); }

    /// §367 (350 M5-A): the service this hook actually feeds - its own when it owns residency, the owner's when
    /// Config::shared_res_svc named one.  Hand this to the second hook's Config to make ONE service cover both
    /// lanes of a two-hook arm.
    ResidencyService* residency_service() const { return res_svc_p_; }
    bool owns_residency() const { return res_owner_; }
    /// §351 (351 M5-A2): the streams map this hook actually runs against - its own when it owns one, the
    /// owner's when Config::shared_streams named one.  Hand `&owner.streams_map()` to the second hook's Config
    /// to make ONE bind/unbind/update_pages surface cover both lanes (the type stays private: callers bind the
    /// address with `auto`, which is the whole intended surface).
    std::unordered_map<int64_t, StreamCtx>& streams_map() { return *streams_p_; }
    bool owns_streams() const { return owns_streams_; }
    /// §367: reload this hook's residency view from the tier after the OWNER's epoch moved slots.  Cheap
    /// (n_layers x n_expert slot_of lookups, once per epoch, not once per window) and it is what keeps a
    /// borrowing lane's `disp_.host_res` - the pool's own hit test - pointing at the right slots.  Marks the
    /// router's device mirror dirty so the next window uploads the new table.
    void refresh_residency();

    /// §336-C2 (3): the async residency batch, published without a host wait.
    /// `commit_residency_async` polls the copy event and publishes the pending (layer, incoming, slot)
    /// entries if it retired; it runs at the FRONT of begin_window, before any layer plans a pool, so a
    /// window never reads a slot whose H2D is still in flight.  Returns true when it published.
    bool commit_residency_async();
    /// Block once on the copy event and publish.  Required before anything that moves tier slots, shrinks or
    /// grows the tier, or reads slot bytes back (bulk_open, ensure_vram_headroom, try_grow_expert_tier, a
    /// break_epoch transition refill, close): those would race the in-flight H2D.
    bool drain_residency_async(std::string& err);
    bool residency_async_pending() const { return res_svc_p_->async_pending(); }
    void set_active_concurrency(int c_active);
    void set_external_pcie_busy(bool busy) { ext_pcie_busy_ = busy; }
    static int32_t compute_auto_pcie_num(int active_c, int window_rows, bool ext_busy,
                                         bool res_async_pending, double frac_max,
                                         double& cur_frac, double& pool_share_ewma,
                                         double last_pool_ms, double last_win_ms,
                                         bool update_ewma,
                                         bool spec_solo = false);
    bool export_expert_usage(std::vector<float>& scores_out, uint64_t* total_windows_out = nullptr) const;
    void seed_expert_usage(const std::vector<float>& scores, uint64_t prior_windows = 0);

    /// The stream's running state, out to a caller-owned host block and back: the GDN recurrence + conv, the PLE
    /// history, the per-QSA-layer indexer running state (idx_tail, idx_dead, idx_block_pos), the two PLE
    /// predecessor ids, and the cell the stream has reached.  The sealed pages carry the KV and the pooled indexer
    /// keys; this carries what the recurrence remembers and the indexer is still accumulating.  A conversation
    /// cache needs BOTH at the same boundary: adopt the pages, load this, and the next request starts feeding at
    /// that cell instead of re-reading it.  Host-backed rather than StreamStatePool's device checkpoints on
    /// purpose: 63 MiB per entry in VRAM prices the cache in the same slots the expert tier is fighting for, and
    /// the copy costs ~3 ms either way.
    int64_t state_bytes(int64_t stream_id) const;
    /// v0.3.5 V1.2 (concurrent-safe per-stream M-RoPE): the stream's rotary-position shift.  An interleaved M-RoPE
    /// image with the vision reader's (t, h, w) grid contributes max(t, h, w) - t*h*w (always <= 0), and the delta
    /// ACCUMULATES: the stream's rotary position
    /// is always `cell + mrope_delta`, so relative_pos_device, h_step_, the page tables, the range checks and the
    /// pos_base % idx_block law keep naming KV cells byte for byte - only the RoPE angle moves.  It lives in the
    /// in-memory StreamCtx only: the save_state/load_state block layout is frozen, so a parked stream restarts at
    /// delta 0 (checkpointing the delta is a later lane).  A pure-text stream's delta is 0 and every consumer below
    /// degenerates to the 0.3.4 expression; set_stream_mrope_delta on an unbound stream is a no-op, reading an
    /// unbound stream reads 0.  Per-stream state, no hook-wide ordering: two streams with different deltas in the
    /// same window each read their own.
    void set_stream_mrope_delta(int64_t stream_id, int64_t delta);
    int64_t stream_mrope_delta(int64_t stream_id) const;
    /// §334-B3 instrument: the field split of a saved block -
    /// [gdn_state][gdn_conv][ple_hist][idx_state][ple_prev][pos_next], the exact order
    /// CompositionHook::save_state writes.  A whole-block hash mismatch cannot say which field moved, and the
    /// amendment's byte-level hunt is a question about fields.  Read-only getters; the shipped path never calls
    /// them (the only caller is inside the HG_STATE_DUMP block).
    int64_t state_gdn_state_bytes() const;
    int64_t state_gdn_conv_bytes() const;
    int64_t state_ple_bytes() const;
    /// §334-B3 root cause (msg_1705c439e7dc): the indexer running state now rides the block.  native_qsa_indexer
    /// .cu populates idx_dead only at pos==0 and qsa_select.cu reads it on every later block selection, so an
    /// adopted stream that never restores it selects QSA blocks with an all-zero spare key.  It is ~2 KiB per QSA
    /// layer, not the pooled keys: idx_pooled stays out, exactly as the §334-B2 audit established.
    int64_t state_idx_floats_per_layer() const;
    int64_t state_idx_bytes() const;
    /// The layer counts the state block is tiled by.  A consumer that names the layer a drift starts in must
    /// read these rather than assume them: the runtime geometry decides, and the compiled geometry header and
    /// the GGUF can disagree (48 layers / interval 4 here is 36 GDN + 12 QSA, not 48 + 12).
    int64_t n_gdn_layers() const { return n_gdn_; }
    int64_t n_qsa_layers() const { return n_qsa_; }
    int64_t n_visits() const { return n_visits_; }
    int64_t n_phys_layers() const { return n_phys_layers_; }
    int64_t visit_phys(int64_t visit) const {
        return (visit >= 0 && visit < n_visits_) ? visit_phys_[(size_t) visit] : -1;
    }
    /// §336-C1 (4): `s` is the caller's compute stream (the serve passes `E.ex.stream()`).  With
    /// HG_CKPT_STREAM=1 and a non-null `s`, the copies ride that stream instead of the legacy default
    /// one: the stream is already ordered against the window kernels that produced the state, so the two
    /// device-wide `cudaDeviceSynchronize()` calls of §334-B3 are replaced by ONE stream sync at the end.
    /// `s == nullptr`, or the switch off, is exactly the 10e9ab46 path (device sync + blocking cudaMemcpy).
    bool save_state(int64_t stream_id, void* host_dst, int64_t* pos_out, cudaStream_t s = nullptr);
    bool load_state(int64_t stream_id, const void* host_src, int64_t pos_next, cudaStream_t s = nullptr);
    /// §352 M2-A (additive, inert when never called): the async twin of save_state for the StateIOService.
    /// Instead of syncing the caller's stream, it records `ev_fork` on `compute_stream`, makes `io_stream`
    /// wait for it, and queues the same block - same fields, same order, same bytes - on `io_stream`.
    /// `ev_done` is recorded on `io_stream` at the tail: the block is complete exactly when that event
    /// completes, and the caller (the checkpoint path) must wait it before reading the block.  Returns false
    /// without touching the block if any step fails, after draining `io_stream` so a sync fallback can
    /// safely re-take the save into the same buffer.
    bool save_state_async(int64_t stream_id, void* host_dst, int64_t* pos_out,
                          cudaStream_t compute_stream, cudaStream_t io_stream,
                          cudaEvent_t ev_fork, cudaEvent_t ev_done);

    /// LayerHook.  `execute` runs the block front through the router and the publish (and the GPU hits when
    /// enabled); `fetch` runs the CPU pool and the block tail on the side stream.
    void execute(int layer, const StreamDeviceTable& table, cudaStream_t s) override;
    void fetch(int layer, const StreamDeviceTable& table, cudaStream_t s) override;
    bool all_resident(int layer) const override { (void) layer; return false; }   // M6-Win: (void) layer - MSVC C4100   ///< the pool is always in the loop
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
        /// §337: the per-layer decode graph's census, and the indexer gather's own count.  Captures are counted
        /// ONE PER FULL n_layers pass for a T-key (not per layer), so `captures` is how many times a key had to be
        /// built; the Option A design expects at most one per T, so <= 4.  `replays` counts layer launches served
        /// by cudaGraphLaunch.  `repatches` counts the layer graphs whose per-stream pointers were rewritten
        /// because the window's row identity moved; `repatch_failures` counts the nodes whose parameter could not
        /// be located or pushed - the binding clause is that it stays 0, and any such layer falls back to eager.
        /// `graph_spin_wait_nodes` sums the wait-class nodes found in every captured graph and must stay 0 (v007 §5).
        int64_t graph_captures = 0;
        int64_t graph_replays = 0;
        int64_t graph_eager_fallbacks = 0;   ///< eligible layers that still ran the eager body
        int64_t graph_active_keys_at_close = 0;   // live (T, layer) graph keys counted in close(), before destroy
        int64_t graph_repatches = 0;
        int64_t graph_repatch_failures = 0;
        int64_t graph_nodes = 0;
        int64_t graph_spin_wait_nodes = 0;
        int64_t idx_gathers = 0;             ///< gather_indexer calls the hook issued
        /// §342 M4-A: the speculative path's own census.  Every counter here stays 0 with SPEC OFF, and the
        /// gate's "zero tap/snap VRAM with SPEC OFF" clause reads `tap_bytes` / `spec_snap_bytes_total`, which
        /// are allocation facts, not activity counts.
        int64_t spec_windows = 0;      ///< windows that carried at least one speculative run
        int64_t spec_rows = 0;         ///< speculative rows verified
        int64_t spec_commits = 0;      ///< commits that kept the whole run (no rollback issued)
        int64_t spec_rollbacks = 0;    ///< commits that dropped at least one proposal
        int64_t spec_replay_rows = 0;  ///< state rows a rollback re-ran (PLE advance + indexer append)
        int64_t tap_launches = 0;      ///< tap captures issued (df2_tap_gr, or the c4 reference arm)
        /// §344 M4-3A: the speculative-window graph's own census, a SIBLING of the §337 line above and never
        /// folded into it, so a non-spec window's numbers cannot move.  `spec_graph_captures` counts FULL
        /// n_layers passes (one per structural key built), `spec_graph_replays` counts layer launches that went
        /// out as cudaGraphLaunch, `spec_graph_repatches` counts the LAYERS whose distinct-stream patch table
        /// actually pushed a changed value (a steady-state window contributes ZERO), `spec_graph_repatch_failures`
        /// is the binding clause and must stay 0, `spec_graph_eager_fallbacks` counts eligible layers that still
        /// ran the eager body plus one per window whose key set was full, and `spec_graph_spin_wait_nodes` is the
        /// wait-class census across every captured spec graph (v007 §5: must stay 0).  Every field is 0 with
        /// SPEC OFF, because no spec window exists to capture.
        int64_t spec_graph_captures = 0;
        int64_t spec_graph_replays = 0;
        int64_t spec_graph_repatches = 0;
        int64_t spec_graph_repatch_failures = 0;
        int64_t spec_graph_eager_fallbacks = 0;
        int64_t spec_graph_nodes = 0;
        int64_t spec_graph_spin_wait_nodes = 0;
        int64_t spec_graph_active_keys_at_close = 0;
        /// M11-A1 (M8 S2): per-stream GDN commit CUDA graph census (3 * n_gdn_ kernel nodes, 0 wait/spin nodes).
        int64_t spec_commit_graph_captures = 0;
        int64_t spec_commit_graph_replays = 0;
        int64_t spec_commit_graph_nodes = 0;
        int64_t spec_commit_graph_spin_wait_nodes = 0;
        /// v0.4.0 M15 (M7-A fast MoE combine): census counters (all 0 when HG_M7A_FAST_COMBINE resolves OFF).
        int64_t all_hit_combine_layers = 0;
        int64_t fused_t1_combine_layers = 0;
        /// v0.4.0 M15 (D3 solo 1-thread SM-wait whole-step conditional graph): all 0 when disabled.
        int64_t ws_captures = 0;
        int64_t ws_replays = 0;
        int64_t ws_repatches = 0;
        int64_t ws_repatch_failures = 0;
        int64_t ws_fallbacks = 0;
        int64_t ws_all_hit_layers = 0;
        int64_t ws_miss_layers = 0;
        int64_t ws_active_keys_at_close = 0;
        /// v0.4.0 M17-D: auto PCIe share telemetry.
        int64_t pcie_auto_active_windows = 0;
        int64_t pcie_auto_gated_windows = 0;
        int32_t pcie_auto_last_num = 0;
        double pcie_cal_bw_pcie_gbs = 0.0;
        double pcie_cal_bw_cpu_gbs = 0.0;
        double pcie_auto_frac_max = 0.0;
    };
    const Stats& stats() const { return st_; }

    /// §331d: this stream's own expert-tier counters - resident entries it hit, and the entries it asked the tier
    /// about.  False if the stream is not bound (read it BEFORE unbind_stream).  The sums over the live streams
    /// equal the census line's hit/look exactly: the attribution walks the pool's own plan list, the same list
    /// `pub_entries_` counts, and every row of a window contributes K lookups.  That is what makes the C1-only and
    /// C4-only hit clauses measurable - the engine-wide census has always been a blend of both waves.
    bool stream_expert_stats(int64_t stream_id, int64_t& hit, int64_t& look, int64_t* pcie = nullptr) const;

    /// §337 (1): the dense `idx_pooled` copy of this stream's sealed indexer blocks is stale.  The hook sets the
    /// flag itself at bind / load_state / a page-table move; the SERVE path calls this after a bulk pass, whose
    /// own file is outside §337's authorized set.  Inert with HG_IDX_LAZY_GATHER=0.
    void invalidate_indexer(int64_t stream_id);

    /// §337 (2): how many T-keys (1..4) currently hold a valid capture.  The gate clause is `active_keys <= 4`,
    /// which the fixed 5-slot cache enforces by construction; this reports it rather than asserting it.
    int64_t graph_active_keys() const;

    // ---- §366 (350 M5-A): read-only borrow/census accessors.  Nothing here launches, patches or allocates:
    // a gate can ask the question AFTER a run instead of trusting only the counters taken at capture time.
    /// What this hook owns vs borrows.  A borrower's close() leaves these alone; the owner frees them once.
    strata::kernels::cpu::ExpertPool* expert_pool() const { return pool_; }
    const float* rope_cos() const { return rope_cos_; }
    const float* rope_sin() const { return rope_sin_; }
    bool owns_pool() const { return owns_pool_; }
    bool owns_rope() const { return owns_rope_; }
    bool owns_ple() const { return owns_ple_; }
    /// The PLE table this hook actually reads: its own mapped shard, or the owner's when shared_ple was set.
    strata::kernels::PleTable* ple_table() { return owns_ple_ ? &ple_table_ : cfg_.shared_ple; }
    const strata::kernels::PleTable* ple_table() const { return owns_ple_ ? &ple_table_ : cfg_.shared_ple; }
    bool ple_open() const { const auto* pt = ple_table(); return pt != nullptr && pt->is_open(); }
    /// The window width this hook's buffers are sized for: strata::kernels::kWindowMaxT unless
    /// Config::window_max_t asked for less.  begin_window refuses a wider window than this.
    int window_cap() const { return MT_; }
    /// The pure predicate open() uses, exposed so the unit suite can grade the arithmetic without a model.
    static int window_cap_for(int requested) {
        return (requested > 0 && requested <= strata::kernels::kWindowMaxT)
                   ? requested : strata::kernels::kWindowMaxT;
    }
    /// §351 (351 M5-A2): the ping-pong's split law, pure so the unit suite grades it with no model: a window
    /// of n rows (n in 4..8) becomes Lane A = ceil(n/2) and Lane B = floor(n/2) - C4 -> 2+2, C5 -> 3+2,
    /// C6 -> 3+3, C7 -> 4+3, C8 -> 4+4.  Both halves stay inside the lane cap (4) and inside kGraphMaxT (8).
    static void pingpong_split(int n, int& nA, int& nB) { nA = (n + 1) / 2; nB = n - nA; }
    /// The engage width law: split only at n >= min_t (never C=1..3 at the shipped min_t = 4) and only while
    /// both halves fit the borrowing lane's window cap.
    static bool pingpong_engageable(int n, int min_t, int lane_cap) {
        return n >= min_t && n <= 2 * lane_cap;
    }
    /// The ownership posture open() resolves from a Config - pure, so the unit suite can grade the borrow
    /// rules with no model, no CUDA context and no allocation.  A half-set RoPE pair is NOT a borrow: both
    /// halves or neither, and the shipped owning path is what a half-set Config gets.
    struct Posture {
        bool owns_pool = true, owns_rope = true, owns_ple = true, owns_res = true;
        bool owns_streams = true;
        int mt_cap = strata::kernels::kWindowMaxT;
    };
    static Posture posture_for(const Config& c) {
        Posture p;
        p.owns_pool = (c.shared_pool == nullptr);
        p.owns_rope = !(c.shared_rope_cos != nullptr && c.shared_rope_sin != nullptr);
        p.owns_ple = (c.shared_ple == nullptr);
        // §367: a hook that names another hook's ResidencyService never runs one of its own.  The predicate is
        // static so the unit suite can grade the rule with no model and no CUDA context, exactly like the
        // pool/RoPE/PLE rules above.
        p.owns_res = (c.shared_res_svc == nullptr);
        // §351: same law for the streams map - the predicate is the pointer alone.
        p.owns_streams = (c.shared_streams == nullptr);
        p.mt_cap = window_cap_for(c.window_max_t);
        return p;
    }
    /// A live walk of every captured graph this hook still holds: cudaGraphGetNodes + cudaGraphNodeGetType over
    /// each (T, layer) key.  The wait class is event-wait (0x07), stream-wait (0x08) and the batched-memop node
    /// (CU_GRAPH_NODE_TYPE_BATCH_MEM_OP == 0x0c, the doorbell's spin); v007 §5 binds all three to 0, and
    /// `batch_memop_nodes` is the 0x0c clause the M5-A gate reads on its own.
    struct Census {
        int64_t live_graphs = 0;             ///< (T, layer) graph objects held right now
        int64_t nodes = 0;                   ///< cudaGraphGetNodes total across them
        int64_t wait_nodes = 0;              ///< 0x07 | 0x08
        int64_t batch_memop_nodes = 0;       ///< 0x0c
        int64_t other_nodes = 0;             ///< not kernel / memcpy / memset
        int64_t captures = 0;                ///< st_.graph_captures (one per full n_layers pass per key)
        int64_t replays = 0;                 ///< st_.graph_replays (layer launches via cudaGraphLaunch)
        int64_t eager_fallbacks = 0;         ///< st_.graph_eager_fallbacks
        int64_t repatch_failures = 0;        ///< st_.graph_repatch_failures
        int64_t spin_wait_nodes_at_capture = 0;   ///< st_.graph_spin_wait_nodes
        /// Raw cudaGraphNodeGetType histogram (index = the enum value as an int).  The classification above is
        /// the shipped capture census's mapping; the histogram is what a report quotes so the number is
        /// auditable against the CUDA version the arm actually ran on.
        int64_t type_hist[16] = {};
    };
    Census census() const;

    // ---- §342 M4-A: speculative verify, exact commit/rollback, and DFlash2 layer taps ------------------
    //
    // Everything here is OFF until a caller asks for it.  `enable_taps` is the only path that allocates
    // `tap_dev_`, and a window with no `WindowRow::speculative` row never enters the spec branch, never
    // allocates a rollback buffer and never issues a spec launch: with the feature unused the hook's VRAM and
    // its launch sequence are the c16e246b ones, byte for byte.
    //
    // TAPS.  `enable_taps({5,15,25,35,45})` names the layers whose post-combine hidden state is captured for
    // the drafter.  The capture is the shipped DFlash2 tap - `df2_tap_gr` folding the pending FFN write and
    // the inject into the hc-stream mean (dflash2.hpp:104-108, called as verify.cpp:2488-2490 calls it) - and
    // it sits in `fetch` right after the combine and before the last layer's final `gr_write`, so what is
    // captured is the same quantity the engine's own tap captures.  Row `wi` of the window in flight owns
    // `n_taps * n_embd` floats at `tap_row(wi)`, layer `i` of the tap list at offset `i * n_embd`.
    // `tap_reference_mode(m)`: 0 = the shipped df2_tap_gr capture only (the default), 1 = the fallback the same
    // shipped tap uses where DFlash2 is not linked (`gr_write` into a scratch row, then `hc_mean_streams`),
    // 2 = BOTH in the same window, the second into `tap_ref_dev_`, so the c4 gate compares the two captures over
    // the same R/bo/inj2 with no replay and no second state advance.
    bool enable_taps(const std::vector<int>& layers, std::string& err);
    void tap_reference_mode(int mode);                 ///< 0 df2, 1 reference, 2 both
    bool taps_enabled() const { return taps_on_; }
    int64_t tap_count() const { return (int64_t) tap_layers_.size(); }
    int tap_layer(int i) const;                        ///< the layer behind tap slot i (-1: out of range)
    const float* tap_dev() const { return tap_dev_; }  ///< (MT_, n_taps, n_embd) f32, or null
    const float* tap_ref_dev() const { return tap_ref_dev_; }   ///< the mode-2 reference capture, or null
    const float* tap_row(size_t wi) const;             ///< row wi of the window in flight, or null
    const float* tap_row_ref(size_t wi) const;         ///< row wi of the reference capture, or null
    int64_t tap_bytes() const { return tap_bytes_; }   ///< 0 until enable_taps allocates

    // SPEC VERIFY.  The window carries each stream's run; the state the run touches (GDN conv history and
    // recurrent state, the PLE history, the QSA indexer's running tail) is verified causally but NOT written,
    // and the caller then commits a prefix.  `commit_speculative(stream, n_keep, s, err)` writes exactly what
    // `n_keep` accepted tokens would have written and nothing else, so a rejected proposal leaves no trace in
    // any state - the law verify_kernels.hpp:33-51 states for the GDN halves, applied to all three stateful
    // parts of this model.  Rejected KV cells sit above `pos_next` and are overwritten by the next step.
    bool commit_speculative(int64_t stream_id, int n_keep, cudaStream_t s, std::string& err);
    static constexpr int kSpecMaxK = 8;            ///< the longest proposal run a window may carry
    bool spec_pending(int64_t stream_id) const;        ///< a spec run awaits its commit
    int spec_run_len(int64_t stream_id) const;         ///< its length (0: none)
    int64_t spec_first(int64_t stream_id) const;       ///< its first cell
    /// The rollback bytes this stream holds (0 until it first rides a spec window: the buffers are lazy).
    int64_t spec_snap_bytes(int64_t stream_id) const;
    /// Rollback bytes across every bound stream - the census's "snap VRAM" figure, 0 with SPEC OFF.
    int64_t spec_snap_bytes_total() const;
    /// §344 M4-3A: the hook-level rollback buffers, allocated on the FIRST speculative window and 0 before
    /// that: the normalized-row snapshot (MT_ x NG_HC_DIM floats) and the per-layer z copy (z_spec_bytes()).
    int64_t spec_norm_rows_bytes() const { return ple_norm_snap_bytes_; }
    int64_t spec_z_bytes() const { return z_spec_bytes_; }

    // ---- §344 M4-3A: CUDA-graphed speculative verify (HG_SPEC_GRAPH) -----------------------
    /// A spec window's block front is captured per layer into a graph keyed by the window's EXACT launch
    /// signature (T, the number of DISTINCT streams, the per-row group / speculative pattern, the shape), and
    /// replayed for any later window with the same signature.  Inert unless DEC_GRAPH and IDX_LAZY_GATHER are
    /// both on; =0 leaves the eager spec verify of §342 exactly as it shipped.
    bool spec_graph_enabled() const { return spec_graph_; }
    /// Probe-only (the sg1/sg2/sg3 arms): flip the switch between phases of ONE process, so the same-binary
    /// SPEC_GRAPH=1 and SPEC_GRAPH=0 arms are compared with nothing else moved.  Takes effect at the next
    /// window; it never turns the switch on when DEC_GRAPH or IDX_LAZY_GATHER is off.
    void set_spec_graph(bool on);
    /// Live structural keys (0 with SPEC OFF): the census prints this before close().
    int64_t spec_graph_active_keys() const { return (int64_t) spec_keys_.size(); }

    // ---- §328 A1 anatomy telemetry (HG_DECODE_TELE=1) -------------------------------------
    // The §328 Track A step A1 asks for a number the census does not carry: the SPLIT of one decode window's
    // wall.  Which term is the wall - the CPU expert pool, the host's wait on the publish event, the parts
    // upload, the combine issue, the launch time, or the GPU span itself - and how does it move with the
    // window's row count and with the tier's live residency?  Every field below is a wall-clock accumulator or
    // a counter: no arithmetic in the composition changes, and with the env off the only cost is one static
    // bool per layer-window.  This is a probe, not a feature: it is gated so a gate arm can run without it.
    static constexpr int kTeleMaxT = 17;           // window rows 0..kWindowMaxT
    static constexpr int kTeleMaxLayers = 256;     // M12-A Catch #2: physical layer telemetry slots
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

    /// §328 A1: a caller rebuilt the expert tier outside begin_window (the serve loop's bulk_close).  No-op
    /// with the probe off; with it on, this closes the post-restore decode window and its hit rate.
    void note_tier_restore(double ms);

    bool failed() const { return failed_; }
    const std::string& error() const { return err_; }

private:
    struct StreamCtx {
        int64_t id = 0;
        int32_t lora_id = 0;                       ///< M12-B: stream's active LoRA id (0 = base)
        StreamStatePool::Handle handle{};          ///< the StreamStatePool block (GDN/PLE running state)

        // per-QSA-layer states, wired onto the paged arenas
        std::vector<strata::core::QsaState> qsa;
        std::vector<int64_t> qsa_layers;        ///< the layer index behind each QsaState
        int32_t* tables_dev = nullptr;          ///< M10-A: single contiguous device block for all page_table + slot_tab
        int64_t tables_granules = 0;            ///< per-layer granule count inside tables_dev
        std::vector<int32_t*> slot_tab;         ///< per QSA ordinal: sub-slices inside tables_dev (64-cell page -> slot)
        int64_t slot_slots = 0;
        /// §353 M2-B BasinKV: how many of this stream's logical pages currently live in the host arena.  Set by
        /// `update_pages_basin` and cleared by `update_pages`, so it is exactly the count of `<= -2` entries the
        /// stream's page tables carry.  A stream with 0 here never sees a host-arena pointer in its attention
        /// pools, which is what keeps an un-spilled stream on the shipped kernel instantiations.
        int64_t basin_spilled = 0;
        std::vector<int32_t> basin_host_slots;  ///< v0.2.1 F5: per-logical-page BasinKV slot (-1 = VRAM)

        // per-stream device staging the kernels read at fixed addresses
        float* gdn_state_f32 = nullptr;         ///< fp32 scratch the GDN kernels run on (bf16 mode)
        std::unique_ptr<strata::core::VmmRange> gdn_state_vmm;  ///< VMM-backed scratch when vmm_available()
        uint16_t* gdn_state_bf16 = nullptr;     ///< the StreamStatePool's bf16 state block
        int32_t* ple_token_host = nullptr;      ///< pinned: the token being decoded
        int32_t* ple_prev_host = nullptr;       ///< pinned: (2,) predecessors, oldest first
        float* ple_emb_host = nullptr;          ///< pinned: the gathered PLE row
        strata::core::PleRun ple{};             ///< hist/emb_dev/scratch/w/table (window-bound where shared)
        int64_t ple_prev[2] = {-1, -1};
        int64_t ple_token = -1;
        int64_t pos_next = 0;                   ///< the next cell this stream will write
        /// v0.3.5 V1.2: this stream's accumulated M-RoPE rotary shift (see set_stream_mrope_delta).  0 unless a
        /// vision segment has been fed; rotary position = cell + mrope_delta.  In-memory only: bind_stream,
        /// free_stream and load_state reset it, and it is deliberately NOT part of the save_state block layout.
        /// Set only between a stream's passes (the drafter's set_stream_mrope_delta or the bulk pass's per-segment
        /// M-RoPE table), never mid-window, so no in-flight kernel can observe the change.
        int64_t mrope_delta = 0;
        float* logits = nullptr;                ///< device: (n_vocab,)
        // §331d: this stream's own expert-tier counters.  The serve's DONE line reports the DELTA of the CUMULATIVE
        // engine counters between a request's admission and its completion, which is exact only while one stream is
        // in flight; with four streams feeding the same window those deltas overlap each other, and the C1-only
        // clause ("hit >= 85% at C1") cannot be evaluated at all.  These are attributed per ROW at the fetch layer
        // from the pool's own plan list, so a wave's rate is a measurement rather than an inference.
        int64_t exp_hit = 0;
        int64_t exp_look = 0;
        int64_t exp_pcie = 0;
        /// §337 (1): the dense `idx_pooled` copy of this stream's sealed indexer blocks needs a re-gather.
        /// True from bind (a fresh stream has an empty dense copy), from load_state (the checkpoint blob carries
        /// idx_tail/idx_dead/idx_block_pos but NOT the pooled rows), from a bulk pass, and from update_pages
        /// whenever an ALREADY-MAPPED page index starts naming a different page.  Appending new pages at the tail
        /// does not dirty it: the gather covers only the sealed blocks behind `pos`, whose pages already exist.
        bool idx_dirty = true;
        std::vector<PageId> pages_seen;      ///< the page list the last update_pages installed (comparison base)

        // ---- §342 M4-A: the speculative rollback set.  LAZY: every pointer is null until this stream first
        // rides a speculative window, and free_stream releases them.  A spec run verifies the state it touches
        // and writes none of it, so the rollback is not a snapshot of the big blocks but of the small running
        // state the causal verify cannot avoid touching: the PLE history (its advance is in place), the
        // normalized rows that advance consumed (ple_scratch_win_ is per-window and row-aliased), and the
        // indexer's per-layer tail / dead / block_pos.  The GDN halves need NO snapshot at all - the verify
        // half leaves the conv history and the recurrent state untouched by construction
        // (verify_kernels.hpp:33-51) and the commit half replays the kept prefix and writes them.  At this
        // model's geometry that is 5.24 MB (hist) + 640 KB (norm rows) + 24.7 KB (indexer) + 4 B per stream.
        float* ple_hist_snap = nullptr;   ///< the whole PLE hist block (StreamStateBytes::ple_bytes)
        // §344 M4-3A: the normalized rows a run consumed are NOT per-stream any more.  They live in ONE
        // hook-level buffer (ple_norm_snap_, MT_ rows), addressed by WINDOW ROW, because a captured graph
        // bakes the memcpy destination and Option A (cuGraphExecKernelNodeSetParams, kernel nodes only)
        // cannot repatch a memcpy node's address.  A per-stream buffer would give every stream's graph a
        // different baked destination, so the second stream's replay would write the first stream's rows.
        float* idx_snap = nullptr;        ///< n_qsa_ * (idx_dim + 2) floats: tail, dead, block_pos
        int32_t* keep_dev = nullptr;      ///< one int32: the n_keep the commit kernels read
        cudaGraphExec_t commit_graph[kSpecMaxK + 1] = {};   ///< M11-A1 (M8 S2): captured GDN commit pass for first_row == 0
        int64_t spec_first = -1;          ///< the run's first cell
        int32_t spec_k = 0;               ///< the run's length (1..8)
        bool spec_pending = false;        ///< the run awaits its commit
        int64_t spec_ple_prev[9][2];      ///< the (prev0, prev1) pair after j rows, j = 0..k
        int64_t spec_ple_token[9];        ///< ple_token after j rows, j = 0..k
        int64_t spec_snap_bytes = 0;      ///< the bytes those four buffers hold (0 = never allocated)
    };

    void free_stream(StreamCtx& c);
    bool gather_indexer(StreamCtx& c, int64_t qsa_i, int64_t pos, cudaStream_t s, int64_t stream_id = -1);
    bool scatter_indexer(StreamCtx& c, int64_t qsa_i, int64_t pos, cudaStream_t s);
    /// §353 M2-B BasinKV: fill the attention pools' four host-arena fields for one QSA ordinal.  A no-op - the
    /// fields stay null - when no arena is wired or when the pools are not the INT8 format BasinKV spills.
    /// §374 (A) splits the two call sites by `require_spilled`, because the CUDA graph is the law here:
    ///   DECODE (composition.cpp's attn_pools -> qsa_decode_attn_batch) passes require_spilled = false.  The T=1..8
    ///     decode graph is captured once, and neither graph_shape() nor graph_sig() carries basin_spilled (the
    ///     edit-table patch only rewrites page_table), so a stream that captured the graph before its first spill
    ///     would replay a HOST=false kernel forever: its `<= -2` entries would fall through to r = -1 and be
    ///     masked to weight 0 - wrong answers, silently.  dev_* bases are hook-lifetime constants, so wiring them
    ///     whenever the arena is on makes the single capture HOST=true; an un-spilled stream still takes the VRAM
    ///     load for every cell (zero PCIe reads, bit-exact), and a spilled or mixed batch needs no break.
    ///   BULK PROMPT (bulk_prefill.cpp) passes require_spilled = true.  Bulk is never graphed, and the un-spilled
    ///     prompt must stay on the SM80+ cp.async i8v3 instantiation - it switches to the v1 register-load host
    ///     arm only when the stream actually has spilled pages.
    /// With no arena wired (HG_BASINKV=0) every site keeps the shipped posture and HOST=false kernels.
    void basin_pools(int64_t qsa_i, const StreamCtx& c, strata::kernels::QsaAttnPools& p,
                     bool require_spilled) const;
    bool gdn_state_in(StreamCtx& c, int64_t gdn_i, cudaStream_t s);    ///< bf16 block -> fp32 scratch
    bool gdn_state_out(StreamCtx& c, int64_t gdn_i, cudaStream_t s);   ///< fp32 scratch -> bf16 block

    ModelCore* model_ = nullptr;
    PagedKvPool* kv_ = nullptr;
    StreamStatePool* states_ = nullptr;
    BasinKvHostArena* basin_ = nullptr;   // §353 M2-B BasinKV; null = not wired (the shipped posture)
    // M12-B: optional pluggable LoRA adapter bank + private per-hook scratch (0 B when null or inactive).
    const ILoraAdapter* lora_ = nullptr;
    int32_t* h_row_lora_ = nullptr;         ///< pinned [n_visits_ * MT_]: per-(visit, row) effective adapter id
    int32_t* win_lora_ids_dev_ = nullptr;   ///< device [n_visits_ * MT_]: fixed-address table for graphed decode
    float* lora_tmp_dev_ = nullptr;         ///< device [MT_ * max_rank]: dense projection LoRA scratch on stream `s`
    float* lora_sh_tmp_dev_ = nullptr;      ///< device [MT_ * max_rank]: dedicated scratch on `sh_stream_` (no race)
    float* lora_moe_tmp_dev_ = nullptr;     ///< device [MT_ * K * max_rank]: post-routing MoE LoRA scratch
    float* moe_lora_out_dev_ = nullptr;     ///< device [MT_ * N]: post-routing MoE LoRA delta folded into bo_ in fetch()
    int64_t lora_scratch_bytes_ = 0;
    void free_lora_scratch();
    const StrataLoopAdapter* loop_adapter_ = nullptr;
    int64_t loop_scratch_bytes_ = 0;
    bool win_all_bypass_ = false;
    float* loop_R_anchor_ = nullptr;
    float* loop_R_m0_ = nullptr;
    float* loop_R_mprev_ = nullptr;
    float* loop_dn_ = nullptr;
    float* loop_tmp_ = nullptr;
    float* loop_flag_dev_ = nullptr;
    float* h_loop_flag_ = nullptr;
    void free_loop_scratch();
    bool loop_skip_visit(int layer) const;
    PinnedPageTableStaging table_stage_{}; // M10-A: persistent pinned staging for batched async update_pages
    cudaStream_t table_stream_ = nullptr;  // M10-A: execution stream bound via set_exec_stream()
    unsigned long long* basin_reads_ = nullptr;   // §374 (A): probe-only host-read counter; null in serve
    unsigned long long* basin_idx_reads_ = nullptr;  // §375 (2): probe-only indexer host-hit counter
    /// §385 (Option D): this hook's decode graphs have already been rebuilt HOST=true.  False until the arena's
    /// first ever spilled page; reset by close(), because close() destroys the graphs anyway.
    bool basin_graph_host_ = false;
    Config cfg_{};
    bool open_ = false;
    bool failed_ = false;
    std::string err_;

    std::unordered_map<int64_t, StreamCtx> streams_;
    // §351 (351 M5-A2): the map this hook actually consults.  &streams_ on the shipped owning path (the
    // default member initializer, so an unopened hook and every existing caller are unchanged); open()
    // rebinds it to Config::shared_streams when one is named, and owns_streams_ goes false.  Every internal
    // lookup goes through sm() so the borrow is one decision at open(), not nineteen at the use sites.
    std::unordered_map<int64_t, StreamCtx>* streams_p_ = &streams_;
    bool owns_streams_ = true;
    std::unordered_map<int64_t, StreamCtx>& sm() { return *streams_p_; }
    const std::unordered_map<int64_t, StreamCtx>& sm() const { return *streams_p_; }
    std::vector<WindowRow> rows_;                 ///< the window in flight
    std::vector<int64_t> row_ctx_;                ///< window row -> &streams_ entry (stable pointer order)
    std::vector<int32_t> row_hit_win_;            ///< §331d: window row -> resident entries this layer (per-window scratch)
    std::vector<int32_t> row_pcie_win_;           ///< v0.4.0 M17-D: window row -> PCIe-streamed entries this layer

    float* rope_cos_ = nullptr;                   ///< one float64-built RoPE table, shared by all states
    float* rope_sin_ = nullptr;
    strata::kernels::PleTable ple_table_;         ///< shared across streams (host mapping)
    strata::core::ExpertDispatch disp_{};         ///< the CPU pool's adapter
    strata::kernels::cpu::ExpertPool* pool_ = nullptr;
    // §366 (350 M5-A): who owns the three shared objects above.  With the Config borrow knobs at their
    // defaults all three are true and close() is exactly the shipped teardown; a borrower sets the ones it
    // borrows to false and its close() skips those frees.  `mt_cap_` is the window width open() sizes for
    // (window_cap_for(cfg_.window_max_t)); alloc_window copies it into MT_ and the hit-path buffers use it.
    bool owns_pool_ = true, owns_rope_ = true, owns_ple_ = true;
    int mt_cap_ = 0;
    strata::kernels::PleConsts ple_consts_{};     ///< the artifact constants, overridden by the model file's
    strata::kernels::RopeScaling rope_{};         ///< resolved from the model file (generate.cpp:5272-5277)
    int64_t topk_ = 0;
    int64_t n_qsa_ = 0, n_gdn_ = 0;
    // M12-A: flat O(1) schedule lookup tables resolved once in open() (never a virtual call in the hot loop).
    std::unique_ptr<LinearLayerSchedule> default_sched_;
    const ILayerSchedule* sched_ = nullptr;
    int64_t n_visits_ = 0, n_phys_layers_ = 0;
    std::vector<int64_t> visit_phys_;
    std::vector<int> visit_repeat_;
    std::vector<uint8_t> visit_is_qsa_;
    std::vector<int64_t> visit_qsa_ord_;
    std::vector<int64_t> visit_gdn_ord_;
    std::vector<int64_t> qsa_visit_phys_;
    std::vector<int64_t> gdn_visit_phys_;
    std::vector<int64_t> phys_visit_count_;
    strata::kernels::QsaShapes sh_{};
    Stats st_{};

    // §328 A1 probe state (see Tele).  Off unless HG_DECODE_TELE=1 at open().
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
    // ---- §342 M4-A: taps and the window's speculative runs ---------------------------------------
    // Both are inert until asked for.  `tap_dev_` exists only after enable_taps; `win_spec_` is false for
    // every shipped window, and the shipped path never reads it beyond one branch on a bool.
    bool taps_on_ = false;                        ///< enable_taps took a layer list
    int tap_ref_mode_ = 0;                        ///< 0 df2, 1 reference (gr_write + hc_mean_streams), 2 both
    std::vector<int> tap_layers_;                 ///< the layers asked for, in slot order
    std::vector<int> tap_slot_;                   ///< layer -> slot in tap_dev_, -1 if not tapped
    std::vector<int> tap_slot_phys_;              ///< physical layer -> slot in tap_dev_, -1 if not tapped
    float* tap_dev_ = nullptr;                    ///< (MT_, n_taps, n_embd) f32; null until enable_taps
    int64_t tap_bytes_ = 0;                       ///< its size (0 = never allocated)
    float* tap_scratch_ = nullptr;                ///< the reference arm's row scratch (n_embd floats)
    float* tap_ref_dev_ = nullptr;                ///< the mode-2 reference capture, same shape as tap_dev_
    bool win_spec_ = false;                       ///< the window in flight carries a spec run
    std::vector<int64_t> win_spec_streams_;       ///< the streams whose runs it carries
    std::vector<int> win_row_run_first_;          ///< row -> window row of its run's first row (-1: not spec)
    /// z_ is a WINDOW buffer (one row set per layer visit), but the commit runs after the window, when z_ names
    /// the LAST GDN layer's projection.  A spec window copies each GDN layer's z rows into z_spec_ as it goes,
    /// so the commit can replay them layer by layer.  Allocated on the first spec window (n_gdn_ x MT_ x ZV
    /// floats, 10.2 MB here), null - and never touched - otherwise.
    float* z_spec_ = nullptr;
    int64_t z_spec_bytes_ = 0;
    std::vector<const float*> gdn_norm_w_;        ///< M11-A1: pre-resolved blk.<l>.ssm_norm.weight per GDN layer
    std::vector<const float*> qsa_knorm_w_;       ///< M11-A1: pre-resolved blk.<l>.indexer.k_norm.weight per QSA layer (if has_indexer)
    bool ensure_spec_snap(StreamCtx& c, std::string& err);   ///< allocate a stream's rollback buffers
    void free_spec_snap(StreamCtx& c);                       ///< release them (free_stream / close)
    // pinned staging: window inputs down, the publish spans and the pool's parts up (fixed addresses)
    int32_t *h_tok_ = nullptr, *h_step_ = nullptr, *h_pos_ = nullptr, *h_ids_ = nullptr;
    float *h_x_ = nullptr, *h_w_ = nullptr, *h_ymiss_ = nullptr;
    // §346 M4-4A: the GPU Top-64 set.  Allocated ONLY with cfg.gpu_topk, so an OFF arm moves neither the VRAM
    // budget nor the launch sequence by a byte.  Device scratch: (MT_, kTopkBlocksPerRow, 64) pairs = 256 KiB
    // at MT_=16.  Output: mapped pinned (MT_, 64) val/id pairs = 8 KiB, written by the stage-2 kernel itself.
    bool gpu_topk_ = false;
    float *topk_scratch_val_ = nullptr;
    int32_t *topk_scratch_id_ = nullptr;
    float *h_topk_val_ = nullptr;
    int32_t *h_topk_id_ = nullptr;
    // §334-B2 BUG 2: one pinned PLE row per window row, not one per stream.  begin_window stages row t into this
    // and uploads it with cudaMemcpyAsync on the window stream; the next row's collect would otherwise overwrite
    // the buffer while row t's copy is still in flight.
    float* ple_emb_rows_ = nullptr;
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
public:
    /// §331f: the resolved STRATA_ROUTE_PRIOR lambda this hook runs with (0 = off = the shipped routing).
    float route_prior() const { return route_prior_; }
private:
    strata::core::GpuPlanSink sink_{};         ///< the pool's plan output (host arrays below)
    ResidencyService res_svc_;   // §308 M1b: counts the routing, retargets the tier
    // §367 (350 M5-A): the service this hook actually drives.  &res_svc_ unless Config::shared_res_svc named
    // another hook's, in which case res_owner_ is false and this hook never opens, breaks or epoch-fires that
    // service - it only notes its routing into it.  With the Config knob at its default this is &res_svc_ and
    // every call below behaves exactly as the shipped single-owner path.
    ResidencyService* res_svc_p_ = &res_svc_;
    bool res_owner_ = true;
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

    // ---- §336-C1: decode parity core.  Four switches, all `env_bool` default-ON, all inert at =0 (the
    // 10e9ab46 path byte-for-byte, rule #4402).  Resolved once in open(); nothing reads the environment per
    // layer.  (1) HG_SM86_PERF lives in the serve TU (it must be set before the model opens).
    // (2) HG_DEC_FAST: the hit-plan path drops the blocking cudaEventSynchronize(ev_hit_b_)
    // (HG_HIT_TIMING=1 asks for it back), uploads the parts with the pool's own device-side row
    // zeroing instead of the host memset + full copy, and folds moe_hit_add into the combine launch.
    // (3) HG_PCIE_STAGED: the PCIe share runs pcie_mode 2 - fetch_blobs + rebase_ptrs stage the
    // blobs into this buffer inside the plan's stream, beside the CPU pool - instead of mode 1's direct
    // reads from the arena's device alias.  (4) HG_CKPT_STREAM: the checkpoint copies ride the
    // caller's stream (see save_state).
    bool dec_fast_ = false;        ///< HG_DEC_FAST (default ON)
    bool hit_timing_ = false;      ///< HG_HIT_TIMING (default OFF: the blocking hit-event wait)
    bool pcie_staged_ = false;     ///< HG_PCIE_STAGED (default ON, only meaningful with pcie_frac > 0)
    bool ckpt_stream_ = false;     ///< HG_CKPT_STREAM (default ON)
    uint8_t* pcie_staging_ = nullptr;      ///< mode 2's staging: kPcieStagingBlobs expert blobs (~37 MiB)
    static constexpr int64_t kPcieStagingBlobs = 16;   ///< the pool gates each layer's fetches at staging_cap
    int64_t pcie_staging_cap_ = 0;         ///< what was actually asked for (HG_PCIE_CAP overrides)
    bool pcie_auto_active_ = false;
    bool ext_pcie_busy_ = false;
    int64_t res_win_hit0_ = 0;
    int64_t res_win_look0_ = 0;
    int active_c_ = 1;
    double pcie_frac_max_ = 0.0;
    double pcie_cur_frac_ = 0.0;
    double pcie_pool_share_ewma_ = 0.45;
    double pcie_win_t0_ = 0.0;
    double pcie_win_pool0_ = 0.0;
    bool pcie_win_eligible_ = false;
    double pcie_dyn_cap_ = 0.0;
    double pcie_ms_on_ewma_ = 0.0;
    double pcie_ms_off_ewma_ = 0.0;
    int64_t pcie_on_samples_ = 0;
    int64_t pcie_off_samples_ = 0;
    int64_t pcie_elig_count_ = 0;
    bool pcie_win_was_probe_off_ = false;
    int pcie_win_rows_ = 1;
    bool pcie_win_spec_solo_ = false;

    // ---- §336-C2: three more switches, the same law (env_bool default-ON; =0 restores dc5b2a0e byte for
    // byte, rule #4402).  Resolved once in open(); nothing reads the environment per layer.
    // (1) HG_SKIP_PROMPT_LOGITS: a window row that feeds a prompt cell answers nothing, so the
    //     output_hc mix, the `native_mmvq_il` row and the logits copy-out for that row are dead work.
    //     finish_window runs the head over the EMITTING rows only and maps `logits_row` through the emit list;
    //     with every row emitting, the emit list is the identity and the launches are the dc5b2a0e launches.
    // (2) HG_BULK_TAIL: the prompt's last cells ride the last bulk chunk instead of a window.  The
    //     pass splits that chunk at the sealed page boundary, snapshots the stream's durable state into the
    //     caller's host block at save_state's byte offsets, and continues - see `bulk_prefill`'s snap_at.
    // (3) HG_RES_ASYNC: the epoch swap's H2D rides its own stream behind an event taken after the
    //     window's last layer, so the serve's `cudaStreamSynchronize(ex.stream())` no longer waits for
    //     residency bytes.  Victims leave the hook's residency table at ISSUE time (so the next window cannot
    //     read a slot being overwritten) and the incoming pairs publish at the next begin_window once the
    //     copy event retires.
    bool skip_prompt_logits_ = false;   ///< HG_SKIP_PROMPT_LOGITS (default ON)
    bool bulk_tail_ = false;            ///< HG_BULK_TAIL (default ON)
    bool res_async_ = false;            ///< HG_RES_ASYNC (default ON)
    cudaStream_t res_copy_stream_ = nullptr;                    ///< (3): the epoch swap's H2D stream
    cudaEvent_t ev_res_start_ = nullptr, ev_res_done_ = nullptr; ///< disable-timing: last layer done / copies done
    // v0.4.0 M13-B HG_DECODE_STREAM_PRIO (default ON since Lane 2c; =0 is the opt-out), resolved ONCE in open()
    // like the §336 switches and
    // never re-read per window.  With it on the shared-expert decode stream (`sh_stream_`) takes the device's
    // greatest stream priority and the background DMA streams (`res_copy_stream_`, the bulk pass's
    // `p.copy_stream`) take the least, so a prefill wave cannot out-rank a decode window.  Off, every create
    // below is the shipped `cudaStreamCreateWithFlags` call.
    bool stream_prio_ = false;
    int stream_prio_greatest_ = 0;      ///< cudaDeviceGetStreamPriorityRange: greatest (highest priority)
    int stream_prio_least_ = 0;         ///< ...: least (lowest priority)
    /// §336-C2 (1): the window rows the head actually answered, in slice order, plus how many.  `logits_row`
    /// maps a window row to its slice through this; while every row emits it is the identity (0..T-1).
    int emit_[kTeleMaxT] = {};   // window rows 0..kWindowMaxT, the same span kTeleMaxT prices
    int emit_n_ = 0;
    /// §336-C2 (1): fill emit_ with the window rows the head must answer for; returns how many there are.
    int build_emit(const std::vector<WindowRow>& rows);
    // ---- §337: two decode levers, the same law (env_bool default-ON; =0 restores 811df2e1 byte for byte,
    // rule #4402).  Resolved once in open(); nothing reads the environment per layer.
    // (1) HG_IDX_LAZY_GATHER: the dense indexer gather runs ONCE PER DIRTY STREAM at the window's
    //     front instead of once per QSA layer per row (12x per row per window before).  The residency mirror
    //     upload moves to the same point, so a window's layers never touch host-side bookkeeping.
    // (2) HG_DEC_GRAPH: the block front through the publish (execute_pre_body) is captured ONCE per
    //     layer into a CUDA graph per row-count T in 1..4, and replayed by cudaGraphLaunch.  It is active only
    //     with (1) on, because the gather's block count is a `pos`-derived VALUE baked into a captured kernel:
    //     with the gather outside the graph, nothing inside the graph depends on a per-window host scalar.
    //     The publish's cudaEventRecord and the shared-expert fork stay eager, so the pool's wall still
    //     overlaps the GPU and no wait node enters a graph.
    bool idx_lazy_gather_ = false;   ///< HG_IDX_LAZY_GATHER (default ON)
    bool dec_graph_ = false;         ///< HG_DEC_GRAPH (default ON; inert without the switch above)
    /// §344 M4-3A: HG_SPEC_GRAPH (default ON, inert unless DEC_GRAPH and IDX_LAZY_GATHER are both on).
    /// ON, a window that carries a speculative run rides a captured graph of its own, keyed by the window's
    /// exact launch signature instead of by T alone.  =0, a spec window runs the §342 eager body exactly as it
    /// shipped, which is what makes the same-binary A/B in gate 4 honest.
    bool spec_graph_ = false;

    // §348 M3-2: 4 -> 8.  Keys 1..4 capture exactly as §337 shipped them (the Gate 2 parity arms ride
    // them); keys 5..8 capture lazily on their first eligible window through the SAME per-key machinery -
    // graph_[t] is sized by this constant and invalidate_graph_sigs/graph_eligible/patch_graph_layer
    // (composition.cpp:1244/:1249/:1549) already scale off it.  The C1..C8 scaling board rides 5..8.
    static constexpr int kGraphMaxT = 8;          ///< the T-keys the cache holds
    static constexpr int kPtrSlots = 11;          ///< per-stream device pointers a capture bakes, per row
    /// Slot 11 is NOT a pointer: `native_qsa_indexer_append` is handed `QsaState::max_cells` as an int64 VALUE
    /// (composition.cpp:1868), so a capture bakes the capacity of the stream that happened to be in that row.
    /// It rides the same edit table, with two extra guards at the match: the parameter must be exactly 8 bytes
    /// (a lone int64, never a field of a by-value struct) and the value must be below 0x100000, so a value slot
    /// can never be confused with a device address.
    static constexpr int kDynSlots = 12;
    static bool dyn_slot_is_value(int k) { return (k % kDynSlots) == kPtrSlots; }

    /// The per-stream device pointers one layer's block front reads.  Everything else in a captured kernel's
    /// arguments is a fixed window address (x_win_/mixed_/R_/inj_/ids_dev_/w_dev_/pos_dev_/step_dev_/res_dev_)
    /// or a pool arena base (`QsaState::k_q` and friends are `kv_->arena_base(...)`, the same value for every
    /// stream), so these eleven are the whole dynamic surface.  A field a layer does not use stays null and simply
    /// gets no edit.
    struct DynPtrs {
        void* gdn_conv = nullptr;         ///< this layer's slice of the state pool's conv history
        void* gdn_state = nullptr;        ///< this layer's fp32 GDN state slice
        void* gdn_state_bf16 = nullptr;   ///< this layer's bf16 GDN state slice
        void* qsa_page_table = nullptr;   ///< this stream's granule-granular KV page table
        void* qsa_idx_tail = nullptr;
        void* qsa_idx_dead = nullptr;
        void* qsa_idx_pooled = nullptr;
        void* qsa_idx_block_pos = nullptr;
        void* qsa_host = nullptr;         ///< the host state block kv_append_q8_step is handed
        void* ple_hist = nullptr;         ///< this stream's PLE history ring
        void* qsa_slot_tab = nullptr;     ///< slot 10: this stream's slot-granular page table (M20 tail moments)
        int64_t max_cells = 0;            ///< slot 11: the indexer's by-value capacity (0 on a GDN layer)
    };
    /// One fixed slot order, shared by the capture's scan and the replay's patch.
    static void dyn_slots(const DynPtrs& d, void** out);
    DynPtrs dyn_for(int layer, const StreamCtx& c) const;

    struct GraphNode {                    ///< one kernel node whose parameters carry dynamic pointers
        cudaGraphNode_t node = nullptr;
        void* func = nullptr;             ///< the CUfunction the node launches (driver handle)
        unsigned gx = 0, gy = 0, gz = 0, bx = 0, by = 0, bz = 0, shm = 0;
        std::vector<std::vector<char>> arg;   ///< per-parameter storage, copied at capture
        std::vector<void*> argp;              ///< kernelParams[] pointing into `arg`
        struct Edit { int param = 0; size_t off = 0; int slot = 0; };   ///< slot = row*kDynSlots + field
        std::vector<Edit> edit;
    };
    struct GraphLayer {                   ///< one (T, layer) graph plus the table that rewrites it
        cudaGraph_t graph = nullptr;      ///< kept alive: the edit table holds this graph's node handles
        cudaGraphExec_t exec = nullptr;
        std::vector<GraphNode> nodes;     ///< only the nodes that carry edits
        uint64_t last_sig = 0;            ///< the window signature these parameters currently name
        int shape = 0;                    ///< the per-stream state the captured branches depend on
        bool bad = false;                 ///< capture/instantiate/patch failed: this layer runs eager
    };
    struct GraphKey {                     ///< one row count T in 1..4, captured once for the hook's lifetime
        bool valid = false;
        int t = 0;
        std::vector<GraphLayer> layer;    ///< n_layers entries
    };
    GraphKey graph_[kGraphMaxT + 1];      ///< keyed ONLY by T (1..4); slot 0 unused
    bool graph_dead_[kGraphMaxT + 1] = {};///< capture/instantiate failed: eager forever for that T
    bool graph_logged_ = false;           ///< the failure line prints once, not per window
    uint64_t win_sig_ = 0;                ///< this window's row identity (see graph_sig)
    int win_shape_ = 0;                   ///< this window's per-stream structural state (see graph_shape)
    bool win_graph_ok_ = false;           ///< this window may ride a graph at all

    // ---- §344 M4-3A: the speculative-window graph cache (a SIBLING of graph_[1..4], never shared) ------
    // WHY A SECOND CACHE.  A §337 graph is keyed by T alone because a shipped decode window is one row per
    // stream: T rows, T streams, and the launch list is a function of T.  A speculative window breaks both
    // halves of that premise.  Its rows repeat a stream (a run of k proposals sits in ONE slot), and the run
    // structure changes WHICH launches run - one gdn_conv_l2_multi / gdn_step_norm_multi per RUN with the
    // non-writing verify half, no gdn_state_out for a spec row, the z_spec_ copy, the normalized-row copy.  So
    // the key must name the launch list exactly: (T, C, the per-row group id by first appearance, the per-row
    // speculative flag, the shape).  Two windows with the same key issue the same launches in the same order,
    // which is what makes a replay correct and a recapture unnecessary.
    static constexpr int kSpecGraphMaxT = 8;      ///< the widest spec window a graph is built for
    static constexpr int kSpecGraphMaxC = 4;      ///< the most DISTINCT streams one spec window may carry
    static constexpr int kSpecGraphMaxKeys = 11;  ///< structural keys held before a window falls back to eager
    ///< 345 ROUND 2 (msg_3d21f0c07720 item 3): 11 = the 5 C1 keys the shipped --spec 6 path needs (T=2..6)
    ///  plus up to 6 canonical C2/C4 keys (the descending-k_i row order collapses a k-multiset's C! row
    ///  permutations to one signature).  Round 1 measured 12 keys costing exactly one live slot more than
    ///  the 2880 floor allows (2879 at 12 keys), so the cap comes back to 11.  The 344 round-2 footprint
    ///  law (~15 MiB per key across 48 layers) bounds the worst case at ~165 MiB, and
    ///  the gate-4 live_slots_min >= 2880 guardrail prices exactly that 11 x 15 MiB retention.
    struct SpecGraphKey {                 ///< one launch signature, captured once for the hook's lifetime
        bool valid = false;               ///< every layer captured and instantiated
        bool bad = false;                 ///< capture failed: this signature runs eager from here on
        int t = 0;                        ///< window rows
        int c = 0;                        ///< distinct streams, in first-appearance order
        std::vector<int8_t> group;        ///< row -> distinct-stream index (0..c-1), first appearance
        std::vector<int8_t> spec;         ///< row -> WindowRow::speculative
        int shape = 0;                    ///< graph_shape() at capture
        std::vector<GraphLayer> layer;    ///< n_layers entries, same GraphLayer shape as the §337 path
    };
    std::vector<SpecGraphKey> spec_keys_;  ///< <= kSpecGraphMaxKeys live signatures
    bool spec_graph_logged_ = false;       ///< the capture-failure line prints once, not per window
    // This window's spec-graph posture, computed once at its front like graph_window_state does for T-keys.
    bool win_spec_graph_ok_ = false;       ///< this window may ride a spec graph at all
    int win_spec_key_ = -1;                ///< its slot in spec_keys_ (-1: none)
    int win_spec_c_ = 0;                   ///< distinct streams in this window (first-appearance order)
    std::vector<int> win_row_group_;       ///< row -> distinct-stream index
    std::vector<int64_t> win_group_stream_;   ///< distinct-stream index -> stream_id
    // The hook-level normalized-row snapshot (MT_ x NG_HC_DIM floats, 640 KiB at MT_=16).  Lazy like z_spec_:
    // 0 bytes with SPEC OFF.  Row t of the window owns row t of this buffer, so the copy node a spec capture
    // records has a fixed address for EVERY stream and EVERY window - the reason the per-stream
    // c.ple_norm_snap of §342 could not ride a graph at all.
    float* ple_norm_snap_ = nullptr;
    int64_t ple_norm_snap_bytes_ = 0;

    /// The block front: layer start through the three D2H publish copies.  Nothing here reads a per-window host
    /// scalar that is not already in a device buffer, which is what makes it capturable.
    /// `ids_dst`: when non-null, overrides h_ids_ as the D2H destination of ids_dev_ (used by M15 D3 whole-step
    /// graph capture so each logical visit writes its own per-visit ids slice).
    void execute_pre_body(int layer, cudaStream_t s, int32_t* ids_dst = nullptr);
    /// The eager half: the publish event, then the shared expert on its own stream (fork/join unchanged).
    void post_publish(int layer, cudaStream_t s);
    /// Recompute this window's graph posture at the window's front: eligibility, signature, shape.  Cheap
    /// (at most 4 rows x 10 pointers) and it is what lets a replay check the signature and do ZERO patching.
    void graph_window_state(int t);
    bool graph_eligible(int t) const;      ///< switch on, T in 1..4, distinct stream ids, T not dead
    uint64_t graph_sig(int t) const;       ///< FNV-1a over the row identity a capture would bake
    int graph_shape(int t) const;          ///< hash of the per-stream state that moves the chain's branches
    bool capture_graph_key(int t, cudaStream_t s);   ///< n_layers captures + inspect + instantiate + edit table
    bool capture_graph_layer(int t, int layer, cudaStream_t s);
    bool launch_graph_layer(int t, int layer, cudaStream_t s);   ///< signature check first, then patch, then launch
    bool patch_graph_layer(GraphLayer& gl, int t, int layer);      ///< rewrite only the nodes whose values moved
    void destroy_graphs();                 ///< close() only: an edit table names this hook's buffers
    void invalidate_graph_sigs();          ///< unbind: the pointers a capture named are going away

    // §344 M4-3A: the spec-window sibling of the six calls above.  Same capture/inspect/instantiate/patch law,
    // same zero-wait-node audit, different key and a patch table indexed by DISTINCT stream.
    void set_spec_graph_locked();          ///< spec_graph_ = the env switch AND the two §337 switches
    void spec_graph_window_state(int t);   ///< at the window's front: posture, group map, key lookup/creation
    bool spec_graph_eligible(int t) const; ///< switches, T and C bounds, every row bound, driver ABI present
    int spec_graph_find_key(int t) const;  ///< the live key matching this window's signature, or -1
    int spec_graph_new_key(int t);         ///< claim a slot for this window's signature (-1: the cache is full)
    bool spec_graph_dyn(int layer, std::vector<void*>& dyn) const;  ///< C x kDynSlots values for this window
    bool capture_spec_graph_key(int ki, cudaStream_t s);            ///< n_layers captures + instantiate
    bool capture_spec_graph_layer(int ki, int layer, cudaStream_t s);
    bool patch_spec_graph_layer(SpecGraphKey& k, GraphLayer& gl, int layer, int t);
    bool launch_spec_graph_layer(int ki, int layer, cudaStream_t s);
    void destroy_spec_graphs();            ///< close() only, before the streams and buffers it names

    // ---- v0.4.0 M15: M7-A fast combine + D3 solo 1-thread SM-wait whole-step conditional graph -----------
    // Zero worker threads, zero mutexes/CVs, zero driver batch-memop nodes.  Each logical visit executes:
    //   Segment A (execute_pre_body -> fork shared expert on sh_stream_ -> dev_hit_plan_and_signal ->
    //              quantize_q8_1_rows -> native_expert_grouped -> join sh_stream_)
    //   -> cudaGraphCondTypeIf(size=2):
    //        THEN (has misses): ws_wait_and_reset_cuda -> copy_rows_from_mapped -> combine
    //        ELSE (all hits):   direct native_moe_combine_multi(hit_out_) (zero wait nodes)
    //   -> Segment B (optional MoE LoRA add_inplace -> optional df2_tap_gr -> last-visit residual + done fence).
    static constexpr int kWsGraphMaxT = 16;
    static constexpr int kWsGraphMaxKeys = 8;
    struct WsGraphKey {
        bool valid = false;
        bool bad = false;
        bool spec = false;
        int t = 0;
        int c = 0;
        int shape = 0;
        std::vector<int8_t> group;
        std::vector<int8_t> spec_flags;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        std::vector<std::vector<GraphNode>> layer_nodes;   ///< [visit] -> dynamic kernel nodes in master
        uint64_t last_sig = 0;
    };
    bool m7a_fast_combine_ = false;
    bool whole_step_graph_ = false;
    bool ws_sm_wait_ = false;
    bool ws_logged_ = false;
    std::vector<WsGraphKey> ws_keys_;
    uint64_t* slot_off_dev_ = nullptr;                     ///< device copy of xc.slot_offset(0..full_slots-1)
    uint32_t* h_ws_doorbell_ = nullptr;                    ///< mapped pinned [n_visits_ + 1] (index V = done)
    uint32_t* d_ws_doorbell_ = nullptr;                    ///< device alias of h_ws_doorbell_
    uint32_t* h_ws_reply_ = nullptr;                       ///< mapped pinned [n_visits_ + 1]
    uint32_t* d_ws_reply_ = nullptr;                       ///< device alias of h_ws_reply_
    int32_t* h_ws_ids_ = nullptr;                          ///< pinned [n_visits_ * MT_ * K]
    float* y_miss_dev_ = nullptr;                          ///< device alias of h_ymiss_
    cudaEvent_t ev_ws_a_ = nullptr, ev_ws_b_ = nullptr;
    strata::core::ExpertDispatch ws_disp_{};
    bool ws_failed_ = false;
    std::string ws_err_;
    int64_t ws_miss_layers_step_ = 0;
    double ws_ms_pool_step_ = 0.0;
    void destroy_ws_graphs();
    void invalidate_ws_sigs();
    int ws_shape(int t) const;
    uint64_t ws_sig(int t, int c, const std::vector<int64_t>& group_streams) const;
    int ws_find_or_new_key(int t, int c, int shape, const std::vector<int>& row_group);
    bool ws_dyn_for_layer(int layer, int c, const std::vector<int64_t>& group_streams, std::vector<void*>& dyn) const;
    bool ws_capture_key(int ki, const std::vector<int64_t>& group_streams, cudaStream_t s);
    bool ws_patch_key(WsGraphKey& k, const std::vector<int64_t>& group_streams);
    // §336-C2 (2), amended: one chunk of the prompt pass.  With `snap_at` in (0, n) the dc5b2a0e body runs ONCE
    // over all n rows and splits only its three row-sequential ops at the boundary, lifting each layer's durable
    // slice into `snap_host` as it goes.  `bulk_prefill` is the thin wrapper that validates and forwards.
    // §347 M3-1: the body is the multi-segment sweep.  A PfSeg is one stream's slice of the pass buffer: rows
    // [off, off+n) of the shared wide buffers, absolute positions [pos0, pos0+n).  `n` inside the body is the
    // TOTAL row count, so every token-independent launch keeps its shipped shape; the per-stream op families
    // walk the segment vector.  With one segment (off 0) the call sequence is the single-slot pass exactly.
    struct PfSeg {
        int64_t stream_id = 0;
        StreamCtx* c = nullptr;
        const int32_t* tokens = nullptr;
        int64_t n = 0, pos0 = 0, off = 0;
        int64_t snap_at = -1;              ///< segment-relative, as in BulkSegment
        char* snap = nullptr;
        bool snap_on = false;
        int64_t logits_stride = 0;
        void (*on_logits)(void* ctx, int64_t abs_pos, const float* logits) = nullptr;
        void* cb_ctx = nullptr;
        // per-segment snapshot scratch (the pass validates the counts at the end, per segment)
        int64_t snap_ple_prev[2] = {-1, -1};
        int64_t snap_gdn_n = 0, snap_qsa_n = 0, snap_ple_n = 0;
        // ---- v0.3.5 V1.3 + the Architect's public-API ruling + the chunk-split fixup: interleaved M-RoPE over
        // this segment's slice of the chunk.  The public bulk_prefill / bulk_prefill_multi entries copy the
        // caller's BulkVisionChunk here (the serve lane never touches this private block): the spans stay the
        // PUBLIC ImagePatchSpan ones counted from mrope_base_cell, and the grid comes from mrope_thw (t, h, w
        // per span).  The pass maps each span's SLICE cells [base_cell + seg_off, + eff_rows) onto this
        // segment's rows, skips slices that belong whole to another chunk, and refuses one this chunk only
        // partly covers.  A null descriptor carries no spans, the stream's mrope_delta stays 0, and every law
        // in the pass is the 0.3.4 line for line.
        const int32_t* mrope_thw = nullptr;          ///< [n_img_spans][3]: (t, h, w) per span, caller-owned
        int64_t mrope_base_cell = 0;                 ///< the absolute cell the vision chunk's row 0 belongs to
        int64_t mrope_span_cells = 0;                ///< cells the descriptor covers from base_cell (0: unchecked)
        const ImagePatchSpan* img_spans = nullptr;   ///< the public struct, n_img_spans entries, in row order
        int64_t n_img_spans = 0;
        // Computed by the pass (bulk_prefill.cpp) when the chunk needs a chunk-local M-RoPE table, which is
        // exactly when some segment carries an image span or some stream has a non-zero mrope_delta: the staged
        // positions become KEYS into that table and the table holds the true rotary triples.  Zero/false is the
        // shipped staging, and such a chunk passes a null table to every launch it makes - v0.3.5 Lane 1b (V1c)
        // carries the table as an argument, never as the process-global slot mrope_table().
        bool mrope_table = false;                ///< this segment's rows take the chunk-table law
        int64_t mrope_row_off = 0;               ///< where the segment's n row keys start in the table
        int64_t mrope_block_off[2] = {0, 0};     ///< where each half's completed blocks start (0 = none)
        int64_t mrope_first_block[2] = {0, 0};   ///< the first block index the kernel names in each half
        int32_t mrope_pos_base = 0;              ///< pos_base for the native_qsa_indexer_append_batch over the
                                                 ///< segment (or its snap_at head half): >= 0 and
                                                 ///< idx_block-divisible, which is that kernel's own law
        int32_t mrope_pos_base_snap = 0;         ///< ...and for its snap_at tail half
        int loop_passes = 0;
        bool seen_end_think_before = false;
    };
    bool bulk_prefill_multi_range(const std::vector<PfSeg>& segs, cudaStream_t s, std::string& err,
                                  const BulkTapCapture* tap_cap);

    // ---- §323: the prompt pass's wide buffers.  One block, allocated once, addressed by row index; the pass
    // owns no pool memory and nothing here outlives bulk_close().  The plan block reuses the pool's layout
    // (counts|start|dst|tok, then the u64 group pointers) so the grouped launch reads it the same way.
    struct Pf {
        // §343 M4-2: the prompt-tap capture's device scratch (64*N*4 B), allocated only when a chunk runs
        // with a non-null BulkTapCapture and freed by bulk_free_buffers.  Null = never armed.
        float* tap_scratch = nullptr;
        // residual-stream and mixer buffers, one row per prompt cell
        float *R = nullptr, *xn = nullptr, *emb = nullptr, *mixed = nullptr, *bo = nullptr, *shared = nullptr;
        float *ple = nullptr, *inj = nullptr, *inj2 = nullptr, *rs = nullptr, *lo = nullptr;
        int32_t *tok = nullptr, *step = nullptr, *pos = nullptr;
        // v0.3.5 V1.3 + Lane 1b (V1c): the chunk-local M-RoPE table, device int32 [cells][3] (t, h, w), plus the
        // pinned host block the pass stages it through.  The pass fills h_mrope, copies it into mrope_dev on the
        // chunk's own stream, and then names mrope_dev to every rope and indexer launch of that chunk: nothing is
        // bound globally, so the host block only has to hold its bytes until those launches have read the copy,
        // which the pass's end-of-chunk stream sync guarantees.  Null with cap 0 unless a chunk ever needed one,
        // grown on demand, freed by bulk_free_buffers.
        int32_t* mrope_dev = nullptr;
        int64_t mrope_dev_cap = 0;               ///< mrope_dev's capacity in triples
        int32_t* h_mrope = nullptr;              ///< pinned host staging of the table (cudaHostAlloc)
        int64_t h_mrope_cap = 0;                 ///< h_mrope's capacity in triples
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
        // M12-B: per-pass LoRA scratch (allocated directly ONLY when lora_->active(), 0 B when OFF).
        int32_t* h_row_lora = nullptr;            ///< pinned [n_visits_ * pf_rows_]
        int32_t* row_lora = nullptr;              ///< device [n_visits_ * pf_rows_]
        float* lora_tmp = nullptr;                ///< device [pf_rows_ * max_rank]
        float* lora_sh_tmp = nullptr;             ///< device [pf_rows_ * max_rank] on sh_stream_
        float* lora_moe_tmp = nullptr;            ///< device [pf_rows_ * K * max_rank]
        float* loop_R_anchor = nullptr;           ///< device [pf_rows_ * hc_dim]
        float* loop_R_m0 = nullptr;               ///< device [pf_rows_ * hc_dim]
        float* loop_R_mprev = nullptr;            ///< device [pf_rows_ * hc_dim]
        float* loop_dn = nullptr;                 ///< device [pf_rows_ * hc_dim]
        float* loop_tmp = nullptr;                ///< device [pf_rows_ * max(r_mix, r_lora)]
        float* loop_flag_dev = nullptr;           ///< device [pf_rows_]
        float* h_loop_flag = nullptr;             ///< pinned [pf_rows_]
        void* ple_scratch = nullptr;
        int64_t plan_i32 = 0, ptr_off = 0;
        // §328 B1 anatomy probe (HG_PF_PROBE=1).  Counters and host clocks only: they never change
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
        // §328 B3 (HG_PF_STAGE=1): record-only CUDA event spans over the pass's stages.  The
        // HG_PF_DEBUG timers call cudaEventSynchronize at every boundary, which drains the pipeline
        // and so changes what they measure; these only record, and the elapsed times are read once after the
        // chunk's own sync.  Buckets are named in bulk_prefill.cpp's stage table.
        static constexpr int pf_n_stage_ = 9;        ///< span buckets
        int pf_stage_slots = 0;                      ///< M12-A Catch #2: max(50, 2*n_visits + 4)
        std::vector<cudaEvent_t> st_a[pf_n_stage_];  ///< span starts
        std::vector<cudaEvent_t> st_b[pf_n_stage_];  ///< span ends
        int st_n[pf_n_stage_] = {};                  ///< spans recorded in this chunk
        double st_ms[pf_n_stage_] = {};              ///< summed GPU ms per bucket, this chunk
    };
    bool bulk_alloc(std::string& err);
    void bulk_free_buffers();
    bool restore_expert_tier(cudaStream_t s, std::string& err);

    // §336-B1 (1): the pass's device footprint, planned before a byte is allocated.  Every device buffer the
    // pass touches is classified by lifetime: PERSISTENT (live across the layer loop, or written before it), or
    // one of the layer-phase unions - a layer runs QSA or GDN, never both, and the FFN stage starts only after
    // the attention stage has written its output into p.bo, so the QSA, GDN and routed-MoE scratch never overlap
    // in time and share ONE arena sized max(qsa, gdn, moe + shared); `shared` is the shared expert, which runs on
    // its own stream beside the routed experts.  pf_plan_buffers() is the single source of truth for the sizes:
    // bulk_alloc() lays the same list out, either with one cudaMalloc per buffer (PF_BORROW=0: byte-identical to
    // 2728120b) or by bump-allocation out of the expert tier's borrowed tail (PF_BORROW=1: no cudaMalloc, no VMM
    // shrink, no grow).
    enum PfCls : uint8_t { kPfPersist = 0, kPfQsa = 1, kPfGdn = 2, kPfMoe = 3, kPfShared = 4 };
    struct PfReq { void** dst; size_t bytes; const char* what; uint8_t cls; };
    bool pf_plan_buffers(std::string& err);     ///< geometry only: fills pf_reqs_, pins the host arrays, sets the census
    // keep_slots is the §329 release's own keep line: the borrow must leave exactly the slots the release
    // would have left, because the resident set across the pass is what the fused arm's launch structure is
    // built from.  See the §336-B1 parity amendment in bulk_prefill.cpp.
    bool borrow_expert_tail(int64_t keep_slots, std::string& err);  ///< §336-B1 (2): take the tier's tail instead of allocating
    std::vector<PfReq> pf_reqs_;
    int64_t pf_plan_rows_ = -1;      ///< the row count pf_reqs_ was planned for (-1: nothing planned)
    int64_t pf_sum_persist_ = 0, pf_sum_qsa_ = 0, pf_sum_gdn_ = 0, pf_sum_moe_ = 0, pf_sum_shared_ = 0;
    int64_t pf_arena_bytes_ = 0;     ///< max(qsa, gdn, moe + shared): the shared layer-phase arena
    int64_t pf_need_bytes_ = 0;      ///< persistent + arena: what the pass asks the card for
    bool pf_borrow_ = false;         ///< HG_PF_BORROW, resolved at every bulk_open
    bool pf_borrow_banner_ = false;  ///< the resolved value is printed once, stderr only
    bool pf_fused_printed_ = false;  ///< the fused-coverage line prints once per bulk_open, not once per plan
    bool tier_borrowed_ = false;     ///< the pass's buffers ARE the expert tier's tail: nothing to free, nothing to grow
    int64_t pf_borrow_bytes_ = 0;    ///< the borrowed tail's bytes
    uint8_t* pf_borrow_base_ = nullptr;
    // v0.2.1 F5 (HG_V021_PF_STAGE_BASIN, default OFF): idle VRAM slack during ST_QSA (tail of the borrowed
    // arena past kPfQsa, or p.dm when PF_BORROW=0) used to H2D-stage one QSA layer's BasinKV spilled pages,
    // plus a persistent pinned host table buffer [n_qsa_ * pf_stage_pt_max_segs_ * pf_stage_pt_granules_]
    // allocated in bulk_alloc (ONLY when pf_stage_basin_ is ON) and freed in bulk_free_buffers so every
    // (qsa_i, seg_idx) slice has disjoint pinned memory for genuinely non-blocking cudaMemcpyAsync.
    bool pf_stage_basin_ = false;
    uint8_t* pf_qsa_slack_base_ = nullptr;
    int64_t pf_qsa_slack_bytes_ = 0;
    int32_t* pf_stage_pt_host_ = nullptr;
    int64_t pf_stage_pt_granules_ = 0;
    int pf_stage_pt_max_segs_ = 0;
    Pf* pf_ = nullptr;
    bool tier_released_ = false;
    int64_t tier_kept_slots_ = 0;   ///< slots a partial §329 release left mapped (0 = full §325 release)          ///< bulk_open released the expert tier's physical segments (shrink(0))
    int64_t tier_target_bytes_ = 0;       ///< mapped_bytes before release, restored at prompt->decode transition
    int64_t pf_rows_ = 0;                 ///< the pass's row capacity
    int64_t pf_sel_batch_ = 256;          ///< selection queries per scores launch (prefill.cpp's law)
    int64_t pf_ring_slots_ = 128;         ///< PCIe expert slots (two halves; a deep ring runs the copy beside the compute)
    bool pf_dbg_ = false;                 ///< HG_PF_DEBUG=1: the wave census on stderr
    bool pf_stage_ = false;               ///< HG_PF_STAGE=1: the §328 B3 non-syncing stage spans
    int64_t pf_wmma_hits_ = 0, pf_wmma_misses_ = 0;  ///< how many projections the tensor-core GEMM took
    int64_t pf_f16_hits_ = 0, pf_f16_misses_ = 0;    ///< expert waves the FP16 FFN took / had to hand back
    int64_t pf_xh_cols_ = 0;  ///< widest projection input the FP16 activation image holds (zmax)
    int64_t pf_xh_cap_ = 0;   ///< halves in p.xh: pf_rows_ * pf_xh_cols_
    int pf_plan_depth_ = 4;   ///< rotating pinned plan blocks (the upload is async); HG_PF_PLAN_DEPTH
    int pf_ring_depth_ = 4;   ///< rotating expert ring groups (copy overlaps compute across waves);
                              ///< HG_PF_RING_DEPTH.  The wave loop's plan gate (ev_plan) and the copy
                              ///< stream's ring gate (ev_calc) both cap how far ahead of the expert FFN the host
                              ///< may stage blobs, so they are the pass's copy-pipeline depth.
    int64_t pf_res_swaps_ = 1024;         ///< the tier retarget's swap floor at a chunk's epoch boundary
    bool pf_wmma_ = true;                 ///< HG_PF_WMMA=0: keep the dp4a mmvq for the chunk's projections
    int64_t pf_wmma_min_ = 64;              ///< rows at which the tensor-core GEMM is worth its dequant pass
    bool pf_i8_ = false;                  ///< HG_PF_I8=1: the int8 prompt experts where the shipped rule takes them
    bool pf_f16ffn_ = true;               ///< HG_PF_F16FFN=0: keep the staged (dp4a/int8) expert FFN
    int64_t pf_wave_ = 16;                ///< experts per grouped launch (matches frozen MMQ_GROUP=16; tight max_take)
    int64_t pf_wave_entries_ = 16384;     ///< entries per grouped launch (avoids splitting hot experts at 7,168 rows)
    int64_t pf_slot_bytes_ = 0;           ///< one expert blob
    // §328 B1 anatomy probe.  Diagnostic only: HG_PF_PROBE=1 turns on the census, and the three
    // SKIP knobs price a stage by removing it (results invalid, timing valid) — never ship them enabled.
    bool pf_probe_ = false;               ///< HG_PF_PROBE=1: blob census + host wall split per chunk
    bool pf_skip_h2d_ = false;            ///< stream no expert blobs: the ring keeps stale bytes (timing arm)
    bool pf_skip_ffn_ = false;            ///< launch no routed FFN (timing arm)
    bool pf_skip_wave_ = false;           ///< run no routed-expert wave loop at all (timing arm)
    int64_t pf_alloc_dev_ = 0, pf_alloc_pin_ = 0;   ///< bytes bulk_alloc() asked the card / pinned host for
    bool pf_alloc_census_ = false;        ///< HG_PF_ALLOC=1: per-buffer footprint table (the §329 anatomy step)
    std::vector<std::pair<std::string, int64_t>> pf_alloc_tab_;   ///< (buffer, bytes) in allocation order, census arm only
    BulkStats pf_stats_{};
};

// §348 M3-2: the serve-side admission predicates (HG_SLA_MAX_MS / HG_ADMIT_MIN_TIER_MIB).
// Inline in the header so hydragen_serve.cpp and the hydragen_v2_core_test unit suite score ONE
// definition - a serve-local copy would let the unit test grade a shadow of the shipped gate.
struct V2Admit {
    /// SLA gate: trips only while other streams are live (active_non_hold >= 1), the knob is set, and the
    /// decode-window EWMA has run past the interactive budget.  Solo (active_non_hold == 0) is NEVER refused.
    static bool sla_trip(double dec_ewma_ms, double sla_max_ms, int active_non_hold) {
        return sla_max_ms > 0.0 && active_non_hold >= 1 && dec_ewma_ms > sla_max_ms;
    }
    /// VRAM-floor gate: need = the incoming request's KV minus the chunks the VramPool has ALREADY minted
    /// (parked headroom is netted out, never double-charged - the §347 round-7 law), plus one stream-state
    /// block.  Trips only when the knob is set, other streams are live, and paying `need` would leave the
    /// expert tier below the floor.  `need_bytes_out` carries the priced figure for the ERR line.
    static bool vram_trip(int active_non_hold, int64_t tier_bytes, int64_t kv_bytes,
                          int64_t pool_free_bytes, int64_t state_block_bytes,
                          int64_t min_tier_mib, int64_t& need_bytes_out) {
        need_bytes_out = (kv_bytes > pool_free_bytes ? kv_bytes - pool_free_bytes : 0) + state_block_bytes;
        return min_tier_mib > 0 && active_non_hold >= 1
            && tier_bytes - need_bytes_out < min_tier_mib * (1ll << 20);
    }
};

enum class GdnScratchAlloc : uint8_t { kNone = 0, kVmm = 1, kCudaMalloc = 2 };
enum class BindRetryAction : uint8_t { kOk = 0, kReclaimAndRetry = 1, kOverloaded = 2 };

struct V2GdnScratch {
    static constexpr int64_t kBindRetryHeadroomBytes = (512ll + 256ll) << 20;

    static size_t scratch_bytes(int64_t state_floats_per_layer, int64_t n_gdn) {
        if (state_floats_per_layer <= 0 || n_gdn <= 0) return 0;
        return (size_t) state_floats_per_layer * (size_t) n_gdn * 4u;
    }

    static GdnScratchAlloc alloc_mode(bool gdn_bf16, int64_t n_gdn,
                                      int64_t state_floats_per_layer, bool vmm_avail) {
        if (!gdn_bf16 || n_gdn <= 0 || state_floats_per_layer <= 0) return GdnScratchAlloc::kNone;
        return vmm_avail ? GdnScratchAlloc::kVmm : GdnScratchAlloc::kCudaMalloc;
    }

    static BindRetryAction bind_outcome(bool first_ok, bool retry_ok) {
        if (first_ok) return BindRetryAction::kOk;
        return retry_ok ? BindRetryAction::kReclaimAndRetry : BindRetryAction::kOverloaded;
    }

    static bool should_evict_cached(int other_active_slots) {
        return other_active_slots == 0;
    }
};

}  // namespace hydragen
