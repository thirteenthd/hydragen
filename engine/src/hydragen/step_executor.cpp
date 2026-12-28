// engine/src/hydragen/step_executor.cpp - see step_executor.hpp for the contract.
#include "hydragen/step_executor.hpp"
#include "hydragen/hg_env.hpp"   // v0.4.0 M13-B: HG_DECODE_STREAM_PRIO (default OFF)

#include <algorithm>
#include <cstring>

namespace hydragen {

namespace {
constexpr int64_t kBuckets[] = {1, 2, 4, 8, 12, 16};
constexpr int64_t kMaxPageEntries = 4096;      // 16 rows x up to 256 pages: the M0 arena's own ceiling
constexpr int kNodeTypeBatchMemOp = 0x0c;      // CU_GRAPH_NODE_TYPE_BATCH_MEM_OP: skipped by cudaGraphNodeType

/// The device-visible shape of `StreamDeviceTable`.  The graph reads THIS address; the pool may move a page
/// and the graph survives, because only the bytes behind the address change.
struct TableBlob {
    int64_t n_rows;
    StreamDeviceTable::Row rows[StreamDeviceTable::kMaxRows];
    int64_t page_ofs[StreamDeviceTable::kMaxRows];
    int64_t page_count[StreamDeviceTable::kMaxRows];
    int64_t n_pages;
};
}  // namespace

int64_t StepBatch::bucket() const {
    const int64_t t = T();
    if (t <= 0) return -1;
    for (int64_t b : kBuckets) if (t <= b) return b;
    return -1;                                  // T > 16: refuse the batch, never split it
}

// ---------------------------------------------------------------- StreamDeviceTable

StreamDeviceTable::~StreamDeviceTable() {
    if (dev_) { cudaFree(dev_); dev_ = nullptr; }
    if (dev_pin_) { cudaFreeHost(dev_pin_); dev_pin_ = nullptr; }
}

void StreamDeviceTable::assign_from(const StreamDeviceTable& o) {
    n_rows = o.n_rows;
    for (int64_t i = 0; i < kMaxRows; ++i) { rows[i] = o.rows[i]; page_ofs[i] = o.page_ofs[i]; page_count[i] = o.page_count[i]; }
    page_table = o.page_table;
}

bool StreamDeviceTable::upload(cudaStream_t s) {
    if (n_rows <= 0) return true;
    const int64_t bytes = (int64_t) sizeof(TableBlob) + (int64_t) page_table.size() * (int64_t) sizeof(uint64_t);
    if (!dev_) {
        if (cudaMalloc(&dev_, (size_t) sizeof(TableBlob) + kMaxPageEntries * sizeof(uint64_t)) != cudaSuccess)
            return false;
        if (cudaHostAlloc(&dev_pin_, (size_t) sizeof(TableBlob) + kMaxPageEntries * sizeof(uint64_t),
                          cudaHostAllocDefault) != cudaSuccess) { dev_pin_ = nullptr; return false; }
    }
    if (bytes > (int64_t) sizeof(TableBlob) + kMaxPageEntries * (int64_t) sizeof(uint64_t)) return false;
    TableBlob* b = (TableBlob*) dev_pin_;
    b->n_rows = n_rows;
    for (int64_t i = 0; i < n_rows; ++i) {
        b->rows[i] = rows[i];
        b->page_ofs[i] = page_ofs[i];
        b->page_count[i] = page_count[i];
    }
    b->n_pages = (int64_t) page_table.size();
    if (!page_table.empty())
        std::memcpy((char*) dev_pin_ + sizeof(TableBlob), page_table.data(),
                    page_table.size() * sizeof(uint64_t));
    return cudaMemcpyAsync(dev_, dev_pin_, (size_t) bytes, cudaMemcpyHostToDevice, s) == cudaSuccess;
}

// ---------------------------------------------------------------- WideBatchExecutor

WideBatchExecutor::~WideBatchExecutor() { close(); }

bool WideBatchExecutor::open(int n_layers, std::vector<LayerHook*> hooks, std::string& err) {
    if (open_) { err = "WideBatchExecutor::open: already open"; return false; }
    if (n_layers <= 0 || (int) hooks.size() != n_layers) { err = "WideBatchExecutor::open: one hook per layer"; return false; }
    for (auto* h : hooks) if (!h) { err = "WideBatchExecutor::open: null layer hook"; return false; }
    n_layers_ = n_layers;
    hooks_ = std::move(hooks);
    // v0.4.0 M13-B HG_DECODE_STREAM_PRIO (default ON since Lane 2c; =0 is the opt-out): the lever is read ONCE
    // here, never in `run()`.  With
    // it on, both decode streams take the device's greatest stream priority and the captured graph replays on
    // `cap_` (which `stream()` returns, so serve-ordered work and the graph stay on one stream).  Off, the
    // short-circuit above issues no CUDA call at all and the two shipped creates below run unchanged.
    int least_prio = 0, greatest_prio = 0;
    decode_prio_ = hg_env_bool("HG_DECODE_STREAM_PRIO", true) &&
                   (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess);
    (void) least_prio;                       // M13-B: only the greatest tier is taken here; MSVC C4189
    if (decode_prio_) {
        if (cudaStreamCreateWithPriority(&side_, cudaStreamNonBlocking, greatest_prio) != cudaSuccess) { err = "side stream"; return false; }
        if (cudaStreamCreateWithPriority(&cap_, cudaStreamNonBlocking, greatest_prio) != cudaSuccess) { err = "capture stream"; return false; }
    } else {
        if (cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking) != cudaSuccess) { err = "side stream"; return false; }
        if (cudaStreamCreateWithFlags(&cap_, cudaStreamNonBlocking) != cudaSuccess) { err = "capture stream"; return false; }
    }
    if (cudaEventCreate(&ev_join_) != cudaSuccess || cudaEventCreate(&ev_fetch_) != cudaSuccess) { err = "events"; return false; }
    if (cudaEventCreate(&t0_) != cudaSuccess || cudaEventCreate(&t1_) != cudaSuccess) { err = "timing events"; return false; }
    open_ = true;
    return true;
}

void WideBatchExecutor::close() {
    for (auto& kv : graphs_) {
        if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
        if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
    }
    graphs_.clear();
    if (side_) { cudaStreamDestroy(side_); side_ = nullptr; }
    if (cap_) { cudaStreamDestroy(cap_); cap_ = nullptr; }
    if (ev_join_) { cudaEventDestroy(ev_join_); ev_join_ = nullptr; }
    if (ev_fetch_) { cudaEventDestroy(ev_fetch_); ev_fetch_ = nullptr; }
    if (t0_) { cudaEventDestroy(t0_); t0_ = nullptr; }
    if (t1_) { cudaEventDestroy(t1_); t1_ = nullptr; }
    open_ = false;
}

bool WideBatchExecutor::build_table(const PagedKvPool& kv, int layer, const StepBatch& batch,
                                    const std::vector<std::vector<PageId>>& pages_per_row,
                                    const std::vector<uint64_t>& state_base, StreamDeviceTable& out,
                                    std::string& err) {
    out.clear();
    (void) layer;                       // a page id already carries its layer; the argument names the table's use
    if (batch.T() > StreamDeviceTable::kMaxRows) { err = "build_table: T exceeds the 16-row window"; return false; }
    if ((int64_t) pages_per_row.size() != batch.T()) { err = "build_table: one page list per row"; return false; }
    out.n_rows = batch.T();
    int64_t ofs = 0;
    for (int64_t i = 0; i < batch.T(); ++i) {
        const auto& pages = pages_per_row[(size_t) i];
        out.page_ofs[i] = ofs;
        out.page_count[i] = (int64_t) pages.size();
        for (PageId p : pages) {
            if (out.page_table.size() >= (size_t) kMaxPageEntries) { err = "build_table: page table too large"; return false; }
            if (!kv.is_mapped(p)) { err = "build_table: a row's page is not backed"; return false; }
            out.page_table.push_back((uint64_t) (int64_t) p);      // the slot id; the kernel applies the stride
        }
        // The row carries the arena bases its pages live in.  Every page of one row is in the same QSA layer, so
        // one set of five bases covers the row; a mismatch is a bug in the caller's page lists, refused here.
        if (!pages.empty()) {
            for (int c = 0; c < kCompCount; ++c) {
                uint8_t* base = kv.comp_addr(pages.front(), c);
                if (!base) { err = "build_table: component arena is not reserved"; return false; }
                // comp_addr = base + local * stride, so recover the arena base from the first page's slot.
                const int64_t local = kv.slot_local(pages.front());
                out.rows[i].comp_base[c] = (uint64_t) (uintptr_t) (base - (size_t) local * (size_t) kv.geometry().comp_stride[c]);
                out.rows[i].comp_stride[c] = kv.geometry().comp_stride[c];
            }
        }
        out.rows[i].state_base = (size_t) i < state_base.size() ? state_base[(size_t) i] : 0;
        out.rows[i].prefix_cells = batch.rows[(size_t) i].prefix_cells;
        out.rows[i].tokens = batch.rows[(size_t) i].tokens;
        ofs += (int64_t) pages.size();
    }
    return true;
}

void WideBatchExecutor::count_nodes(Graph& g) {
    size_t n = 0;
    if (cudaGraphGetNodes(g.graph, nullptr, &n) != cudaSuccess) return;
    std::vector<cudaGraphNode_t> nodes(n);
    if (cudaGraphGetNodes(g.graph, nodes.data(), &n) != cudaSuccess) return;
    g.nodes_counted = (int64_t) n;
    c_.graph_nodes += (int64_t) n;
    for (cudaGraphNode_t node : nodes) {
        cudaGraphNodeType t = cudaGraphNodeTypeKernel;
        if (cudaGraphNodeGetType(node, &t) == cudaSuccess) {
            // A spin-wait is a batch-memop node (the cuStreamWaitValue32 family).  The runtime enum skips its
            // value - 0x0c is CU_GRAPH_NODE_TYPE_BATCH_MEM_OP, absent from cudaGraphNodeType - so the census
            // compares the value.  Nothing else in this engine waits by spinning: any hit is the P6 pattern
            // coming back through the side door.
            if ((int) t == kNodeTypeBatchMemOp) ++c_.spin_wait_nodes;
            if (t == cudaGraphNodeTypeWaitEvent || t == cudaGraphNodeTypeEventRecord) ++c_.event_nodes;
        }
        size_t deg = 0;
        if (cudaGraphNodeGetDependencies(node, nullptr, nullptr, &deg) == cudaSuccess) c_.graph_edges += (int64_t) deg;
    }
}

bool WideBatchExecutor::capture(int64_t bucket, std::string& err) {
    Graph g;
    if (cudaStreamBeginCapture(cap_, cudaStreamCaptureModeRelaxed) != cudaSuccess) { err = "begin capture"; return false; }
    for (int l = 0; l < n_layers_; ++l) {
        hooks_[(size_t) l]->execute(l, table_, cap_);
        if (!hooks_[(size_t) l]->all_resident(l)) {
            // Fork the CPU-miss fetch beside the GPU work and rejoin by event.  The dependency is a graph edge,
            // never a GPU loop watching a flag.
            if (cudaEventRecord(ev_join_, cap_) != cudaSuccess) { err = "record join"; return false; }
            if (cudaStreamWaitEvent(side_, ev_join_, 0) != cudaSuccess) { err = "side wait"; return false; }
            hooks_[(size_t) l]->fetch(l, table_, side_);
            if (cudaEventRecord(ev_fetch_, side_) != cudaSuccess) { err = "record fetch"; return false; }
            if (cudaStreamWaitEvent(cap_, ev_fetch_, 0) != cudaSuccess) { err = "join back"; return false; }
            ++c_.overlap_layers;
        }
    }
    if (cudaStreamEndCapture(cap_, &g.graph) != cudaSuccess) { err = "end capture"; return false; }
    if (cudaGraphInstantiate(&g.exec, g.graph, 0) != cudaSuccess) { cudaGraphDestroy(g.graph); err = "instantiate"; return false; }
    count_nodes(g);
    graphs_[bucket] = g;
    c_.distinct_graph_keys = (int64_t) graphs_.size();
    return true;
}

// The eager window: the same fork/join as `capture`, but issued live because the hook's `fetch` runs the CPU
// expert pool on the host.  The shipped engine captured a `doorbell_wait` kernel to bridge that host work - a
// GPU spin-wait node, which the §308 gate forbids - so the live two-stream fork/join is the spin-free form.
// The overlap is real: row r+1's pool runs on the host while row r's `block_layer_post` runs on the side stream.
bool WideBatchExecutor::eager(std::string& err) {
    for (int l = 0; l < n_layers_; ++l) {
        hooks_[(size_t) l]->execute(l, table_, cap_);
        if (!hooks_[(size_t) l]->all_resident(l)) {
            if (cudaError_t er = cudaEventRecord(ev_join_, cap_); er != cudaSuccess) { err = std::string("record join: ") + cudaGetErrorString(er); return false; }
            if (cudaStreamWaitEvent(side_, ev_join_, 0) != cudaSuccess) { err = "side wait"; return false; }
            hooks_[(size_t) l]->fetch(l, table_, side_);
            if (cudaError_t er = cudaEventRecord(ev_fetch_, side_); er != cudaSuccess) { err = std::string("record fetch: ") + cudaGetErrorString(er); return false; }
            if (cudaStreamWaitEvent(cap_, ev_fetch_, 0) != cudaSuccess) { err = "join back"; return false; }
            ++c_.overlap_layers;
        }
    }
    return true;
}

bool WideBatchExecutor::run(const StepBatch& batch, const StreamDeviceTable& table, Stats& out, std::string& err) {
    out = Stats{};
    if (!open_) { err = "WideBatchExecutor::run: not open"; return false; }
    const int64_t key = batch.bucket();
    if (key < 0) {                       // T > 16: the batch is refused.  Splitting it is the law this file
        ++c_.refused_over_t;             // exists to prevent, so it is not a fallback here.
        err = "step refused: T=" + std::to_string(batch.T()) + " exceeds the 16-row window";
        return false;
    }
    ++c_.steps;
    ++c_.wide_batches;                   // exactly one wide batch per step
    out.rows = batch.T();
    out.cells = batch.cells();
    table_.assign_from(table);         // the graph reads the executor's table address; only its bytes change
    // M13-B: with the lever on the table rides `cap_`, the same stream the graph launches on below; off, the
    // shipped default-stream upload is unchanged.
    if (decode_prio_) {
        if (!table_.upload(cap_)) { err = "device table upload failed"; return false; }
    } else {
        if (!table_.upload()) { err = "device table upload failed"; return false; }
    }

    // A hook whose fetch runs the host expert pool cannot be captured; run the window eager with the same
    // event fork/join.  (The shipped engine's graph-bridging `doorbell_wait` is the spin node we forbid.)
    bool host_fetch = false;
    for (int l = 0; l < n_layers_; ++l)
        if (!hooks_[(size_t) l]->all_resident(l) && hooks_[(size_t) l]->host_fetch(l)) { host_fetch = true; break; }

    if (c_.wide_batches != c_.steps) ++c_.split_violations;    // a step that became two batches is counted, not hidden

    if (host_fetch) {
        ++c_.eager_windows;
        cudaEventRecord(t0_, cap_);
        if (!eager(err)) return false;
        cudaEventRecord(t1_, cap_);
        if (cudaEventSynchronize(t1_) != cudaSuccess) { err = "timing sync"; return false; }
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, t0_, t1_) == cudaSuccess) out.ms_window = (double) ms;
        return true;
    }

    auto it = graphs_.find(key);
    if (it == graphs_.end()) {
        if (!capture(key, err)) return false;
        it = graphs_.find(key);
        ++c_.graph_captures;
    } else {
        ++c_.graph_reuses;
        out.graph_hit = true;
    }

    // M13-B: with the lever on the captured graph replays on `cap_` - the greatest-priority non-blocking
    // stream - which is the whole point of the item: the decode graph is no longer a default-priority
    // tenant of legacy stream 0.  Off, the shipped three calls on stream 0 run unchanged.
    if (decode_prio_) {
        cudaEventRecord(t0_, cap_);
        if (cudaGraphLaunch(it->second.exec, cap_) != cudaSuccess) { err = "graph launch"; return false; }
        cudaEventRecord(t1_, cap_);
    } else {
        cudaEventRecord(t0_, 0);
        if (cudaGraphLaunch(it->second.exec, 0) != cudaSuccess) { err = "graph launch"; return false; }
        cudaEventRecord(t1_, 0);
    }
    if (cudaEventSynchronize(t1_) != cudaSuccess) { err = "timing sync"; return false; }
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, t0_, t1_) == cudaSuccess) out.ms_window = (double) ms;
    return true;
}

std::vector<int64_t> WideBatchExecutor::graph_keys() const {
    std::vector<int64_t> k;
    for (const auto& kv : graphs_) k.push_back(kv.first);
    std::sort(k.begin(), k.end());
    return k;
}

}  // namespace hydragen
