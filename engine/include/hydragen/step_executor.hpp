// engine/include/hydragen/step_executor.hpp - the indirect paged WideBatchExecutor (v007 §5).
//
// One step = ONE wide batch.  The laws this file exists to make unbreakable:
//
//   * `A || B` is never split.  A step's rows execute in a single wide batch; splitting decode across two
//     half-batches cost +44% pool time (§301 measurement) and breaks the dedup law, so the executor counts a
//     split the moment it appears and refuses it.
//   * CUDA graphs are keyed ONLY by bucketed T in {1,2,4,8,12,16}.  A graph keyed by anything else (token
//     count, stream ids, page layout) is a graph-cache explosion; the census reports every key ever captured.
//   * Intra-layer GPU-resident work overlaps the CPU-miss expert fetch through CUDA events.  Overlap is real
//     only if the join is an event wait, so the census counts event nodes in the captured graph.
//   * ZERO GPU spin-wait nodes.  A spin is a batch-memop (wait/write) node in the graph; the census enumerates
//     the instantiated graph's nodes and counts them.  Non-zero fails gate 4.
//
// The per-layer work itself is a hook.  M0 ships the scheduler, the indirection tables and the census; the
// paged QSA/GDN kernels that read a block table are M1.  A hook is therefore free to be an echo, and the
// census is still an honest measurement of the structure - it is read off the captured graph, not asserted.
#pragma once

#include "hydragen/paged_kv.hpp"
#include "hydragen/vram_pool.hpp"

#include <cstdint>
#include <cuda_runtime.h>
#include <unordered_map>
#include <vector>

namespace hydragen {

/// One row of a step: a stream contributing `tokens` cells to this window.  A decode row has tokens == 1;
/// a chunked-prefill row carries a chunk.  Both ride the SAME wide batch.
struct StepRow {
    int64_t stream_id = 0;
    int64_t tokens = 1;          ///< cells this row writes in this window
    int64_t prefix_cells = 0;    ///< cells already resident (its block table's length)
    bool decode = true;
};

/// A step's worth of rows.  `T` is the ROW count - the only thing a graph may be keyed by.
struct StepBatch {
    std::vector<StepRow> rows;

    int64_t T() const { return (int64_t) rows.size(); }
    int64_t cells() const { int64_t c = 0; for (const auto& r : rows) c += r.tokens; return c; }
    bool pure_decode() const { for (const auto& r : rows) if (!r.decode) return false; return true; }

    /// The bucket this T captures into, or -1 when T is outside the contract (T > 16 is a scheduling bug:
    /// the batch must be refused, never silently split).
    int64_t bucket() const;
};

/// Per-row device-side indirection.  A kernel reads this instead of a per-session arena base: row i's KV
/// lives wherever the paged pool happens to have mapped it, and the graph survives the move because the
/// table, not the graph, changes.
struct StreamDeviceTable {
    static constexpr int64_t kMaxRows = 16;

    struct Row {
        uint64_t kv_base;             ///< device VA of this row's KV span for the current layer
        uint64_t state_base;          ///< this row's GDN/PLE running state
        uint64_t comp_base[kCompCount];   ///< this layer's component arena base, per component
        int64_t comp_stride[kCompCount];  ///< the pool's slot stride, per component
        int64_t prefix_cells;         ///< valid cells behind the page table
        int64_t tokens;               ///< cells this row writes
    };
    // A page table follows the rows: row i's pages at page_ofs[i].  Each entry is the pool's SLOT ID, not a raw
    // address: the paged kernels address a slot as `comp_base[c] + slot * comp_stride[c]`, exactly as the pool
    // lays its arenas out, so one table serves all five components and a page that moves only rewrites one id.
    // (M0 stored the K component's VA, which could not address V, the scales or the indexer at all.)
    Row rows[kMaxRows];
    int64_t n_rows = 0;
    int64_t page_ofs[kMaxRows] = {};
    int64_t page_count[kMaxRows] = {};
    std::vector<uint64_t> page_table;  ///< device VAs, one per page of every row

    void* device() const { return dev_; }
    bool upload(cudaStream_t s = nullptr);      ///< host -> device copy of the whole table
    void clear() { n_rows = 0; page_table.clear(); }
    /// Copy the built rows into the executor's own table.  The device buffer stays owned by whoever allocated
    /// it: the graph reads one stable address, and that is the whole point of the indirection.
    void assign_from(const StreamDeviceTable& o);

    StreamDeviceTable() = default;
    ~StreamDeviceTable();
    StreamDeviceTable(const StreamDeviceTable&) = delete;
    StreamDeviceTable& operator=(const StreamDeviceTable&) = delete;

private:
    void* dev_ = nullptr;                        ///< pinned host mirror + its device copy
    void* dev_pin_ = nullptr;
};

/// What a layer does to one wide batch.  M1 replaces the echo with the real QSA/GDN/MoE kernels.
class LayerHook {
public:
    virtual ~LayerHook() = default;
    virtual void execute(int layer, const StreamDeviceTable& table, cudaStream_t s) = 0;
    /// The CPU-miss expert fetch for this layer, issued on the side stream beside `execute`'s GPU work.
    /// It rejoins by event; a spin loop here is the P6 pattern this engine abandons.
    virtual void fetch(int layer, const StreamDeviceTable& table, cudaStream_t s) { (void) layer; (void) table; (void) s; }
    /// True when this layer's experts are all GPU-resident: nothing to overlap.  False means the executor must
    /// issue the CPU-miss fetch on the side stream and join it with an event.
    virtual bool all_resident(int layer) const { (void) layer; return true; }   // M6-Win: (void) layer - MSVC C4100
    /// True when `fetch` runs HOST work (the CPU expert pool): it cannot be captured into a graph, so the
    /// executor runs the window EAGER on two streams with the same event fork/join.  The shipped engine put a
    /// `doorbell_wait` kernel in the graph to solve this - a GPU spin-wait node, banned by the §308 gate - so
    /// the eager fork/join is the spin-free form of the same overlap.
    virtual bool host_fetch(int layer) const { (void) layer; return false; }
};

struct StepCensus {
    int64_t steps = 0;
    int64_t wide_batches = 0;        ///< == steps, or the law was broken
    int64_t split_violations = 0;    ///< must stay 0
    int64_t refused_over_t = 0;      ///< batches refused for T > 16 (never split)
    int64_t graph_captures = 0;
    int64_t graph_reuses = 0;
    int64_t distinct_graph_keys = 0;
    int64_t spin_wait_nodes = 0;     ///< batch-memop nodes across every captured graph: must be 0
    int64_t event_nodes = 0;         ///< overlap joins actually present in the graphs
    int64_t graph_nodes = 0;         ///< node census across captured graphs
    int64_t graph_edges = 0;         ///< edges: > nodes - 1 means the fork/join made a real diamond
    int64_t overlap_layers = 0;      ///< layers where the CPU-miss fetch ran beside the GPU work
    int64_t eager_windows = 0;       ///< windows run eager (host pool in the loop): same fork/join, no graph
};

class WideBatchExecutor {
public:
    struct Stats {
        double ms_window = -1.0;     ///< wall GPU time of the launch; meaningless until a model path exists
        int64_t rows = 0;
        int64_t cells = 0;
        bool graph_hit = false;
    };

    WideBatchExecutor() = default;
    ~WideBatchExecutor();
    WideBatchExecutor(const WideBatchExecutor&) = delete;
    WideBatchExecutor& operator=(const WideBatchExecutor&) = delete;

    bool open(int n_layers, std::vector<LayerHook*> hooks, std::string& err);
    void close();

    /// Run one step.  False: refused (T outside the contract) or a CUDA failure.  A refusal never splits.
    bool run(const StepBatch& batch, const StreamDeviceTable& table, Stats& out, std::string& err);

    /// Fill a row's indirection row from the paged pool: page VAs for `layer`, plus its running-state base.
    static bool build_table(const PagedKvPool& kv, int layer, const StepBatch& batch,
                            const std::vector<std::vector<PageId>>& pages_per_row,
                            const std::vector<uint64_t>& state_base, StreamDeviceTable& out, std::string& err);

    const StepCensus& census() const { return c_; }
    /// The stream windows run on (begin/finish window work must be ordered with `run`).
    cudaStream_t stream() const { return cap_; }
    /// v0.4.0 M13-B: whether `run()` replays the captured graph on `cap_` (true) or on the legacy default
    /// stream 0 (false).  A caller must ask this rather than re-read HG_DECODE_STREAM_PRIO: this TU is the only
    /// place in the engine that launches on stream 0, so it is the single authority on which stream the decode
    /// work actually rides, and anything that orders DMA against it has to agree with the answer.
    bool decode_prio_active() const { return decode_prio_; }
    /// The graph keys ever captured, sorted - the gate reads this against {1,2,4,8,12,16}.
    std::vector<int64_t> graph_keys() const;

private:
    struct Graph {
        cudaGraphExec_t exec = nullptr;
        cudaGraph_t graph = nullptr;
        int64_t nodes_counted = 0;
    };

    bool capture(int64_t bucket, std::string& err);
    bool eager(std::string& err);                  ///< live fork/join for hooks whose fetch runs the host pool
    void count_nodes(Graph& g);

    int n_layers_ = 0;
    std::vector<LayerHook*> hooks_;
    std::unordered_map<int64_t, Graph> graphs_;   ///< keyed by bucketed T ONLY
    StreamDeviceTable table_;
    cudaStream_t side_ = nullptr;                 ///< the CPU-miss fetch stream
    cudaStream_t cap_ = nullptr;                  ///< the stream a step is captured on
    cudaEvent_t ev_fetch_ = nullptr, ev_join_ = nullptr;
    cudaEvent_t t0_ = nullptr, t1_ = nullptr;     ///< window timing
    StepCensus c_{};
    bool open_ = false;
    // v0.4.0 M13-B HG_DECODE_STREAM_PRIO (default ON since Lane 2c; =0 is the opt-out), read ONCE in `open()`
    // and never per call: with the
    // lever on, `side_`/`cap_` are created at the device's greatest stream priority and `run()` replays the
    // captured graph on `cap_` instead of on the default-priority legacy stream 0.  Off, every shipped call
    // below is the shipped call.
    bool decode_prio_ = false;
};

}  // namespace hydragen
