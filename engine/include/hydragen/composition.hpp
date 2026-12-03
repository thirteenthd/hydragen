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
    };
    const Stats& stats() const { return st_; }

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
    cudaEvent_t ev_sh_fork_ = nullptr, ev_sh_join_ = nullptr;   ///< the shared-expert stream's fork/join
    cudaStream_t sh_stream_ = nullptr;            ///< the shared expert's stream (the G||C overlap)
};

}  // namespace hydragen
