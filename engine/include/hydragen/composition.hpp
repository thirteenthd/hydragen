// engine/include/hydragen/composition.hpp - the real per-layer composition inside WideBatchExecutor (M1a-3).
//
// This is the hook that replaces M0's EchoLayer: every layer of every window runs the shipped engine's own
// composition - `block_layer_pre` / `block_layer_post` from layer.cpp - against the v2 paged pools.  layer.cpp
// is the ONE composition source on the keep-list (coordinator ruling msg_3de656539418, 2026-12-02): it compiles
// UNMODIFIED, and the §306 boundary still bans the pipeline layer (generate.cpp, verify.cpp, the drafters), so
// `strata_engine` stays off the link line.
//
// WHAT A WINDOW IS: one wide batch, one row per active stream, one token per row (the token path - the same
// shape the frozen oracle runs with `--prefill-until 1`).  Row-batching is bit-stable per row (the §297
// "4 rows both sides" parity), so a C4 window and four solo runs agree, which is what makes the oracle's solo
// dumps a valid reference for the batched gate cases.
//
// THE EXPERT PATH, AND WHY IT IS THE PARITY PATH: routing comes off the device (the doorbell's pinned
// publish), the CPU pool computes the routed experts into pinned staging at FIXED addresses, and the parts
// ride onto the device with `copy_from_mapped` on the side stream - the same pinned-staging discipline the
// shipped token graph uses.  The GPU hit path (`moe_hit_*`) is OFF for the parity runs: the oracle's frozen
// config makes hits and CPU bit-identical (`--expert-cache-cpu-order`, R4.2h), so routing everything to the
// pool is the same arithmetic with fewer moving parts.  `use_hits` turns the GPU hit path on for the speed
// runs once parity is banked.
//
// THE OVERLAP, WITHOUT A SPIN: `execute(layer)` enqueues the block front, the router and (optionally) the GPU
// hits; the executor then calls `fetch(layer)` on the side stream, where the host waits for the doorbell's
// sequence (a CPU wait, never a GPU one), runs the pool, and enqueues the parts upload plus `block_layer_post`
// on the side stream.  The pool's wall time overlaps the GPU's hit work; the join is an event.  There is no
// `doorbell_wait` kernel and no batch-memop anywhere in this file - the census proves it.
#pragma once

#include "hydragen/model_core.hpp"
#include "hydragen/paged_kv.hpp"
#include "hydragen/step_executor.hpp"
#include "hydragen/vram_pool.hpp"

#include "strata/core/expert_source.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cstdint>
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

    /// LayerHook.  `execute` runs the block front through the router (and the GPU hits when enabled);
    /// `fetch` runs the CPU pool and the block tail on the side stream.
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

        // the composition's buffers, one set per stream (k = 1 row per stream per window)
        void* arena = nullptr;                  ///< one allocation: gdn + qsa bufs + moe bufs + block bufs
        strata::core::GdnBuffers gb{};
        strata::core::QsaBuffers qb{};
        strata::core::MoEBuffers mb{};
        strata::core::BlockBuffers bb{};
        strata::core::Doorbell db{};

        // per-QSA-layer states, wired onto the paged arenas
        std::vector<strata::core::QsaState> qsa;
        std::vector<int64_t> qsa_layers;        ///< the layer index behind each QsaState
        std::vector<int32_t*> slot_tab;         ///< per QSA ordinal: 64-cell page -> SLOT id (-1: absent)
        int64_t slot_slots = 0;

        // per-stream device staging the kernels read at fixed addresses
        float* gdn_state_f32 = nullptr;         ///< fp32 scratch the GDN kernels run on (bf16 mode)
        uint16_t* gdn_state_bf16 = nullptr;     ///< the StreamStatePool's bf16 state block
        float* ple_hist = nullptr;              ///< the PLE history rows (device)
        int32_t* ple_token_host = nullptr;      ///< pinned: the token being decoded
        int32_t* ple_prev_host = nullptr;       ///< pinned: (2,) predecessors, oldest first
        float* ple_emb_host = nullptr;          ///< pinned: the gathered PLE row
        float* ple_emb_dev = nullptr;
        float* ple_scratch = nullptr;
        float* y_miss = nullptr;                ///< pinned: the pool's parts staging
        float* parts_dev = nullptr;             ///< device: the parts the post consumes
        float* logits = nullptr;                ///< device: (n_vocab,)
        float* d_emb = nullptr;                 ///< device: the embedded row
        strata::core::PleRun ple{};
        int64_t ple_prev[2] = {-1, -1};
        int64_t ple_token = -1;
        int64_t pos_next = 0;                   ///< the next cell this stream will write
    };

    bool init_stream_buffers(StreamCtx& c, std::string& err);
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
};

}  // namespace hydragen
