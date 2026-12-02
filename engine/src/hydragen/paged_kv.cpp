// engine/src/hydragen/paged_kv.cpp - see paged_kv.hpp for the contract.
#include "hydragen/paged_kv.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdio>

namespace hydragen {

using strata::core::VmmChunk;
using strata::core::VmmRange;

// ---------------------------------------------------------------- geometry

KvPageGeometry KvPageGeometry::for_model(const strata::core::ModelGeometry& g, int64_t page_tokens, std::string& err) {
    KvPageGeometry s;
    s.native_granule = g.idx_block > 0 ? g.idx_block : 4;      // the QSA native granule IS one indexer block
    if (page_tokens <= 0) page_tokens = 64;
    if (page_tokens % s.native_granule != 0) {
        char buf[192];
        std::snprintf(buf, sizeof buf, "KvPageGeometry: the page (%lld tokens) must be a whole multiple of the QSA "
                                       "native granule (%lld cells)", (long long) page_tokens, (long long) s.native_granule);
        err = buf;
        return s;
    }
    s.page_tokens = page_tokens;
    if (g.qsa_interval <= 0) { err = "KvPageGeometry: the model has no QSA layers"; return s; }
    s.n_qsa_layers = g.n_layers / g.qsa_interval;
    const int64_t kv_cells = g.n_head_kv * g.head_dim;                 // 2 x 256 = 512 values per token, PER TENSOR
    s.kv_codes_bytes = page_tokens * kv_cells * 2;                     // INT8 codes: K and V
    s.kv_scale_bytes = page_tokens * (kv_cells * 2 / 64) * 2;          // one FP16 scale per 64 values
    const int64_t idx_cells = g.idx_q_heads * g.idx_key_dim;           // 4 x 128 = 512 values per indexer key
    s.idx_key_bytes = (page_tokens / s.native_granule) * idx_cells * 2;  // FP16 keys, one per granule
    s.page_bytes = s.kv_codes_bytes + s.kv_scale_bytes + s.idx_key_bytes;
    const uint64_t G = VramPool::granularity();
    if (G == 0) { err = "KvPageGeometry: CUDA VMM is unavailable"; return s; }
    if ((uint64_t) s.page_bytes > G) {
        char buf[192];
        std::snprintf(buf, sizeof buf, "KvPageGeometry: a page (%lld B) exceeds the 2 MiB physical chunk", (long long) s.page_bytes);
        err = buf;
        return s;
    }
    s.pages_per_chunk = (int64_t) (G / (uint64_t) s.page_bytes);
    return s;
}

std::string KvPageGeometry::describe() const {
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "QSA pages: %lld tokens (native granule %lld), %lld B per page per layer (K/V codes %lld, "
                  "scales %lld, FP16 indexer keys %lld), %lld pages per 2 MiB chunk, %lld QSA layers, "
                  "%lld B per token across all layers",
                  (long long) page_tokens, (long long) native_granule, (long long) page_bytes,
                  (long long) kv_codes_bytes, (long long) kv_scale_bytes, (long long) idx_key_bytes,
                  (long long) pages_per_chunk, (long long) n_qsa_layers, (long long) bytes_per_token_all_layers());
    return buf;
}

// ---------------------------------------------------------------- PagedKvPool

bool PagedKvPool::open(const KvPageGeometry& geo, VramPool& pool, int64_t max_pages_per_layer, std::string& err) {
    if (open_) { err = "PagedKvPool::open: already open"; return false; }
    if (geo.page_bytes <= 0 || geo.pages_per_chunk <= 0) { err = "PagedKvPool::open: bad geometry"; return false; }
    if (max_pages_per_layer <= 0) { err = "PagedKvPool::open: the arena must hold at least one page"; return false; }
    geo_ = geo;
    pool_ = &pool;
    max_slots_per_layer_ = max_pages_per_layer;
    const uint64_t G = VramPool::granularity();
    max_chunks_per_layer_ = (max_slots_per_layer_ + geo_.pages_per_chunk - 1) / geo_.pages_per_chunk;
    layer_ranges_.resize((size_t) geo_.n_qsa_layers);
    for (int64_t l = 0; l < geo_.n_qsa_layers; ++l) {
        auto r = std::make_unique<VmmRange>();
        if (!r->reserve((uint64_t) max_chunks_per_layer_ * G)) {
            err = "PagedKvPool::open: the driver refused the arena's virtual address space";
            return false;
        }
        layer_ranges_[(size_t) l] = std::move(r);
    }
    const int64_t slots = max_slots_per_layer_ * geo_.n_qsa_layers;
    slot_state_.assign((size_t) slots, 0);
    refs_.assign((size_t) slots, 0);
    chunk_live_.assign((size_t) max_chunks_per_layer_ * geo_.n_qsa_layers, 0);
    chunk_mapped_.assign((size_t) max_chunks_per_layer_ * geo_.n_qsa_layers, 0);
    next_local_.assign((size_t) geo_.n_qsa_layers, 0);
    open_ = true;
    return true;
}

int64_t PagedKvPool::close() {
    if (!open_) return 0;
    int64_t leaked = 0;
    for (size_t i = 0; i < slot_state_.size(); ++i)
        if (slot_state_[i] == 1) ++leaked;          // claimed and never released
    for (size_t c = 0; c < chunk_mapped_.size(); ++c) {
        if (!chunk_mapped_[c]) continue;
        const int64_t layer = (int64_t) c / max_chunks_per_layer_, local = (int64_t) c % max_chunks_per_layer_;
        pool_->unmap(*layer_ranges_[(size_t) layer], local, Consumer::Kv);
        chunk_mapped_[c] = 0;
    }
    layer_ranges_.clear();
    slot_state_.clear(); refs_.clear(); chunk_live_.clear(); chunk_mapped_.clear();
    lru_chunks_.clear(); in_lru_.clear();
    free_cached_ = 0;
    open_ = false;
    return leaked;
}

bool PagedKvPool::ensure_chunk_backed(int64_t layer, int64_t chunk) {
    const int64_t gchunk = layer * max_chunks_per_layer_ + chunk;
    if (chunk_mapped_[gchunk]) return true;
    if (!pool_->map_range(*layer_ranges_[(size_t) layer], chunk, chunk + 1, Consumer::Kv)) return false;
    chunk_mapped_[gchunk] = 1;
    // A chunk the pool hands over may have held another consumer's bytes (an expert, evicted KV): zero it, the
    // same law as Strata's elastic pool (layer.cpp `pool_grow`).  The pool issues the write so it can keep the
    // unmap behind it.
    if (!pool_->zero_mapped(*layer_ranges_[(size_t) layer], chunk, chunk + 1)) {
        pool_->unmap(*layer_ranges_[(size_t) layer], chunk, Consumer::Kv);
        chunk_mapped_[gchunk] = 0;
        return false;
    }
    in_lru_.erase(gchunk);
    return true;
}

void PagedKvPool::touch_chunk(int64_t gchunk) {
    if (chunk_live_[gchunk] != 0 || in_lru_[gchunk]) return;
    lru_chunks_.push_back(gchunk);
    in_lru_[gchunk] = true;
}

PageId PagedKvPool::alloc_page(int layer) {
    if (!open_ || layer < 0 || layer >= geo_.n_qsa_layers) return kNoPage;
    // Reuse a cached slot in this layer first: its bytes are stale, so the owner overwrites them, but its
    // physical backing is already paid for.
    int64_t& nl = next_local_[(size_t) layer];
    for (int64_t local = 0; local < nl; ++local) {
        const int64_t id = layer * max_slots_per_layer_ + local;
        if (slot_state_[id] == 2) {                       // mapped + cached (refcount 0)
            slot_state_[id] = 1; refs_[id] = 1; --free_cached_;
            const int64_t gchunk = layer * max_chunks_per_layer_ + local / geo_.pages_per_chunk;
            ++chunk_live_[gchunk];
            in_lru_.erase(gchunk);
            std::erase(lru_chunks_, gchunk);
            return (PageId) id;
        }
    }
    if (nl >= max_slots_per_layer_) return kNoPage;      // the arena is exhausted (a policy line, not VRAM)
    const int64_t local = nl++;
    const int64_t chunk = local / geo_.pages_per_chunk;
    if (!ensure_chunk_backed(layer, chunk)) { --nl; return kNoPage; }
    const int64_t id = layer * max_slots_per_layer_ + local;
    slot_state_[id] = 1; refs_[id] = 1;
    ++chunk_live_[layer * max_chunks_per_layer_ + chunk];
    return (PageId) id;
}

bool PagedKvPool::claim(PageId id) {
    if (!open_ || id < 0 || id >= (int64_t) refs_.size()) return false;
    if (slot_state_[id] == 0) return false;                       // never allocated: not ours to claim
    const int64_t layer = layer_of(id), local = local_of(id);
    const int64_t gchunk = layer * max_chunks_per_layer_ + local / geo_.pages_per_chunk;
    if (refs_[id] == 0) {                                         // it was cached: it needs a holder again
        if (!chunk_mapped_[gchunk] && !ensure_chunk_backed(layer, local / geo_.pages_per_chunk)) return false;
        --free_cached_;
        ++chunk_live_[gchunk];
        in_lru_.erase(gchunk);
        std::erase(lru_chunks_, gchunk);
    }
    ++refs_[id];
    slot_state_[id] = 1;
    return true;
}

void PagedKvPool::release_page(PageId id) {
    if (!open_ || id < 0 || id >= (int64_t) refs_.size()) { ++leaks_; return; }
    if (refs_[id] <= 0) { ++leaks_; return; }             // released twice: counted, never a phantom free
    if (--refs_[id] != 0) return;
    const int64_t layer = layer_of(id), local = local_of(id);
    const int64_t gchunk = layer * max_chunks_per_layer_ + local / geo_.pages_per_chunk;
    --chunk_live_[gchunk];
    slot_state_[id] = chunk_mapped_[gchunk] ? 2 : 3;
    ++free_cached_;
    touch_chunk(gchunk);
}

bool PagedKvPool::is_mapped(PageId id) const {
    if (id < 0 || id >= (int64_t) slot_state_.size()) return false;
    return chunk_mapped_[(size_t) chunk_of(id)] != 0;
}

uint8_t* PagedKvPool::page_addr(PageId id) const {
    if (!open_ || id < 0 || id >= (int64_t) slot_state_.size()) return nullptr;
    const int64_t layer = layer_of(id), local = local_of(id);
    return layer_ranges_[(size_t) layer]->base() + (uint64_t) (local / geo_.pages_per_chunk) * VramPool::granularity()
           + (uint64_t) (local % geo_.pages_per_chunk) * geo_.page_bytes;
}

int64_t PagedKvPool::evict_cached(int64_t pages_wanted) {
    if (!open_) return 0;
    int64_t evicted = 0;
    while (evicted < pages_wanted && !lru_chunks_.empty()) {
        const int64_t gchunk = lru_chunks_.front();
        lru_chunks_.pop_front();
        in_lru_.erase(gchunk);
        if (chunk_live_[gchunk] != 0 || !chunk_mapped_[gchunk]) continue;   // raced back into use
        const int64_t layer = gchunk / max_chunks_per_layer_, local = gchunk % max_chunks_per_layer_;
        if (!pool_->unmap(*layer_ranges_[(size_t) layer], local, Consumer::Kv)) continue;
        chunk_mapped_[gchunk] = 0;
        int64_t freed = 0;
        for (int64_t s = 0; s < geo_.pages_per_chunk; ++s) {
            const int64_t id = layer * max_slots_per_layer_ + local * geo_.pages_per_chunk + s;
            if (id >= (int64_t) slot_state_.size()) break;
            if (slot_state_[id] == 2) { slot_state_[id] = 3; ++freed; }
        }
        evicted += freed;
    }
    return evicted;
}

PagedKvPool::Census PagedKvPool::census() const {
    Census c;
    for (size_t i = 0; i < slot_state_.size(); ++i) {
        if (slot_state_[i] == 1) ++c.slots_live;
        else if (slot_state_[i] == 2) ++c.slots_cached_mapped;
        else if (slot_state_[i] == 3) ++c.slots_cached_unmapped;
    }
    c.leaks = leaks_;
    return c;
}

// ---------------------------------------------------------------- PrefixRadixIndex

uint64_t PrefixRadixIndex::page_hash(uint64_t parent, const int32_t* tokens, int64_t n) {
    uint64_t h = 1469598103934665603ull;          // FNV-1a 64
    auto mix = [&h](uint64_t v) { h ^= v; h *= 1099511628211ull; };
    mix(parent);
    for (int64_t i = 0; i < n; ++i) mix((uint64_t) (uint32_t) tokens[i]);
    mix((uint64_t) n);
    return h;
}

PrefixRadixIndex::AttachResult PrefixRadixIndex::attach_prefix(PagedKvPool& pool, const std::vector<int32_t>& tokens,
                                                               int64_t upto, std::vector<PageId>& out_pages,
                                                               std::vector<uint64_t>& out_keys) {
    AttachResult r;
    const int64_t P = pool.geometry().page_tokens;
    if (upto > (int64_t) tokens.size()) upto = (int64_t) tokens.size();
    out_pages.clear();
    out_keys.clear();
    uint64_t parent = 0;
    for (int64_t off = 0; off + P <= upto; off += P) {
        const uint64_t key = page_hash(parent, tokens.data() + off, P);
        for (int64_t l = 0; l < pool.geometry().n_qsa_layers; ++l) {
            Hash64PageKey k{key, (int32_t) l};
            auto it = by_key_.find(k);
            PageId page;
            if (it != by_key_.end() && pool.is_mapped(it->second)) {
                page = it->second;
                pool.claim(page);                       // a second holder for the same content
                ++r.pages_hit;
            } else {
                if (it != by_key_.end()) by_key_.erase(it);            // its slot was evicted under us
                page = pool.alloc_page((int) l);
                if (page == kNoPage) return r;                          // the pool refused: the caller unwinds
                by_key_[k] = page;
                ++r.pages_new;
            }
            out_pages.push_back(page);
            out_keys.push_back(key);
        }
        r.tokens_covered += P;
        parent = key;
    }
    return r;
}

PageId PrefixRadixIndex::seal_page(PagedKvPool& pool, int layer, uint64_t parent, const int32_t* tokens, PageId mine,
                                   bool& deduped) {
    deduped = false;
    const uint64_t key = page_hash(parent, tokens, pool.geometry().page_tokens);
    Hash64PageKey k{key, layer};
    auto it = by_key_.find(k);
    if (it != by_key_.end() && it->second != mine && pool.is_mapped(it->second)) {
        // The content already exists: claim the shared page and hand the duplicate back.  This is the seal-time
        // dedup - two streams that grew the same tokens independently end on one physical page.
        pool.claim(it->second);
        pool.release_page(mine);
        ++dedups_;
        deduped = true;
        return it->second;
    }
    if (it != by_key_.end()) by_key_.erase(it);                        // stale (evicted slot)
    by_key_[k] = mine;
    return mine;
}

void PrefixRadixIndex::release(PagedKvPool& pool, int layer, uint64_t key, PageId id) {
    pool.release_page(id);
    if (pool.refcount(id) != 0) return;                                // other holders keep it alive
    const auto it = by_key_.find(Hash64PageKey{key, layer});
    if (it != by_key_.end() && it->second == id) by_key_.erase(it);    // the key stops naming a dead page
}

int64_t PrefixRadixIndex::prune(PagedKvPool& pool) {
    int64_t dropped = 0;
    for (auto it = by_key_.begin(); it != by_key_.end();) {
        if (!pool.is_mapped(it->second) && pool.refcount(it->second) <= 0) { it = by_key_.erase(it); ++dropped; }
        else ++it;
    }
    return dropped;
}

// ---------------------------------------------------------------- StreamStatePool

StreamStateBytes StreamStateBytes::for_model(const strata::core::ModelGeometry& g) {
    StreamStateBytes b;
    const int64_t n_gdn = g.n_layers - g.n_layers / g.qsa_interval;    // the non-QSA layers run GDN
    b.gdn_floats_per_layer = g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size
                             + g.ssm_conv_channels * (g.ssm_d_conv - 1);   // session.cpp `gdn_state_floats`
    b.gdn_bytes = n_gdn * b.gdn_floats_per_layer * 4;
    // The PLE history: the n-gram window of `hc_dim`-wide embeddings, FP32 (conversation_park_disk.cpp layout).
    const int64_t ple_rows = 128;
    b.ple_bytes = ple_rows * (g.hc > 0 ? g.hc : 4) * g.n_embd * 4;
    b.total = b.gdn_bytes + b.ple_bytes;
    return b;
}

bool StreamStatePool::open(const strata::core::ModelGeometry& g, VramPool& pool, std::string& err) {
    if (open_) { err = "StreamStatePool::open: already open"; return false; }
    bytes_ = StreamStateBytes::for_model(g);
    if (bytes_.total <= 0) { err = "StreamStatePool::open: the model has no GDN state"; return false; }
    pool_ = &pool;
    open_ = true;
    return true;
}

int64_t StreamStatePool::close() {
    if (!open_) return 0;
    for (auto& kv : active_ranges_)
        if (kv.second)
            for (int64_t i = 0; i < kv.second->chunks(); ++i) pool_->unmap(*kv.second, i, Consumer::StreamState);
    active_ranges_.clear();
    for (auto& kv : checkpoints_)
        if (kv.second.range) {
            for (int64_t i = 0; i < kv.second.range->chunks(); ++i) pool_->unmap(*kv.second.range, i, Consumer::StreamState);
            kv.second.range.reset();
        }
    checkpoints_.clear();
    const int64_t still = active_;
    active_ = peak_active_ = 0;
    open_ = false;
    return still;
}

StreamStatePool::Handle StreamStatePool::acquire(int64_t stream_id) {
    Handle h;
    if (!open_) return h;
    const uint64_t G = VramPool::granularity();
    auto r = std::make_unique<VmmRange>();
    if (!r->reserve((uint64_t) ((bytes_.total + (int64_t) G - 1) / G) * G)) return h;
    const int64_t need = r->chunks();
    if (!pool_->probe(need, Consumer::StreamState)) { return h; }      // the floor/budget refused: loud, clean
    if (!pool_->map_range(*r, 0, need, Consumer::StreamState)) { return h; }
    if (!pool_->zero_mapped(*r, 0, need)) {
        for (int64_t i = 0; i < need; ++i) pool_->unmap(*r, i, Consumer::StreamState);
        return h;
    }
    h.stream_id = stream_id;
    h.gdn_state = r->base();
    h.ple_hist = r->base() + (uint64_t) bytes_.gdn_bytes;
    h.chunks = need;
    active_ranges_[stream_id] = std::move(r);      // the range outlives the handle; release() unmaps exactly it
    ++active_;
    if (active_ > peak_active_) peak_active_ = active_;
    return h;
}

bool StreamStatePool::release(Handle& h) {
    if (!open_ || h.stream_id < 0) return false;
    auto it = active_ranges_.find(h.stream_id);
    if (it == active_ranges_.end() || !it->second) return false;
    for (int64_t i = 0; i < it->second->chunks(); ++i) pool_->unmap(*it->second, i, Consumer::StreamState);
    active_ranges_.erase(it);
    h = Handle{};
    --active_;
    return true;
}

int64_t StreamStatePool::save_checkpoint(uint64_t node_key, const Handle& h, void* /*stream*/) {
    if (!open_ || h.stream_id < 0) return -1;
    auto r = std::make_unique<VmmRange>();
    const uint64_t G = VramPool::granularity();
    if (!r->reserve((uint64_t) ((bytes_.total + (int64_t) G - 1) / G) * G)) return -1;
    if (!pool_->map_range(*r, 0, r->chunks(), Consumer::StreamState)) return -1;
    if (cudaMemcpy(r->base(), h.gdn_state, (size_t) bytes_.gdn_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
        for (int64_t i = 0; i < r->chunks(); ++i) pool_->unmap(*r, i, Consumer::StreamState);
        return -1;
    }
    if (cudaMemcpy(r->base() + (uint64_t) bytes_.gdn_bytes, h.ple_hist, (size_t) bytes_.ple_bytes,
                   cudaMemcpyDeviceToDevice) != cudaSuccess) {
        for (int64_t i = 0; i < r->chunks(); ++i) pool_->unmap(*r, i, Consumer::StreamState);
        return -1;
    }
    auto& slot = checkpoints_[node_key];
    if (slot.range)
        for (int64_t i = 0; i < slot.range->chunks(); ++i) pool_->unmap(*slot.range, i, Consumer::StreamState);
    slot.range = std::move(r);
    slot.refs = 1;
    return 0;
}

int64_t StreamStatePool::load_checkpoint(uint64_t node_key, Handle& h, void* /*stream*/) const {
    if (!open_ || h.stream_id < 0) return -1;
    auto it = checkpoints_.find(node_key);
    if (it == checkpoints_.end() || !it->second.range) return -1;
    if (cudaMemcpy(h.gdn_state, it->second.range->base(), (size_t) bytes_.gdn_bytes, cudaMemcpyDeviceToDevice)
            != cudaSuccess) return -1;
    if (cudaMemcpy(h.ple_hist, it->second.range->base() + (uint64_t) bytes_.gdn_bytes, (size_t) bytes_.ple_bytes,
                   cudaMemcpyDeviceToDevice) != cudaSuccess) return -1;
    return 0;
}

int64_t StreamStatePool::drop_checkpoint(uint64_t node_key) {
    auto it = checkpoints_.find(node_key);
    if (it == checkpoints_.end()) return 0;
    if (it->second.range)
        for (int64_t i = 0; i < it->second.range->chunks(); ++i) pool_->unmap(*it->second.range, i, Consumer::StreamState);
    checkpoints_.erase(it);
    return 1;
}

// ---------------------------------------------------------------- AdmissionGate

void AdmissionGate::report_step(double ms, int64_t rows) {
    if (rows <= 0) return;
    last_step_ms_ = ms;
    last_rows_ = rows;
    // A rolling, lightly damped per-row cost: the wide-batch step is linear in rows once the miss union is taken
    // (§298's measurement), so one number carries the projection.
    const double pr = ms / (double) rows;
    per_row_ms_ = per_row_ms_ <= 0.0 ? pr : 0.7 * per_row_ms_ + 0.3 * pr;
}

AdmissionDecision AdmissionGate::check(const PagedKvPool& kv, const StreamStatePool& states, const VramPool& pool,
                                       const KvPageGeometry& geo, int64_t new_stream_tokens) const {
    AdmissionDecision d;
    const uint64_t G = VramPool::granularity();
    // What the arriving stream needs: its KV pages (whole pages only - the tail is private) plus one running
    // state, both in 2 MiB chunks.
    const int64_t pages = (new_stream_tokens + geo.page_tokens - 1) / geo.page_tokens;
    const int64_t kv_bytes = pages * geo.n_qsa_layers * geo.page_bytes;
    const int64_t kv_chunks = (kv_bytes + (int64_t) G - 1) / (int64_t) G;
    const int64_t state_chunks = (states.bytes().total + (int64_t) G - 1) / (int64_t) G;
    d.need_chunks = kv_chunks + state_chunks;
    d.free_chunks = pool.free_chunks();
    d.floor_chunks = pool.floor_chunks();
    if (!pool.probe(d.need_chunks, Consumer::Kv)) {
        // Distinguish the two refusals: the mint budget is spent, or the expert-cache floor is.  The capacity the
        // cache can still reach is its parked free chunks plus the unminted headroom against the budget.
        const auto& ps = pool.stats();
        const int64_t capacity = ps.free_chunks + (ps.budget_chunks - ps.minted_chunks);
        if (capacity >= d.need_chunks) { d.reason = AdmissionDecision::Reason::OverloadedVramFloor; d.admit = false; return d; }
        d.reason = AdmissionDecision::Reason::OverloadedBudget;
        d.admit = false;
        return d;
    }
    // The SLA line: project the next step with this stream added.  With no measurement yet, the first streams
    // are admitted (nothing to project from) - the line becomes real as soon as the executor reports.
    if (per_row_ms_ > 0.0) {
        const int64_t rows_next = std::max<int64_t>(1, states.active() + 1);
        d.est_step_ms = per_row_ms_ * (double) rows_next;
        if (d.est_step_ms > (double) cfg_.max_interactive_step_ms * cfg_.sla_headroom) {
            d.reason = AdmissionDecision::Reason::OverloadedSla;
            d.admit = false;
            return d;
        }
    }
    d.admit = true;
    d.reason = AdmissionDecision::Reason::Admit;
    (void) kv;
    return d;
}

std::string AdmissionDecision::describe() const {
    char buf[256];
    const char* why = reason == Reason::Admit ? "ADMIT"
                    : reason == Reason::OverloadedVramFloor ? "OVERLOADED_VRAM_FLOOR"
                    : reason == Reason::OverloadedSla ? "OVERLOADED_SLA" : "OVERLOADED_BUDGET";
    std::snprintf(buf, sizeof buf, "%s need=%lld free=%lld floor=%lld est_step_ms=%.1f", why,
                  (long long) need_chunks, (long long) free_chunks, (long long) floor_chunks, est_step_ms);
    return buf;
}

}  // namespace hydragen
