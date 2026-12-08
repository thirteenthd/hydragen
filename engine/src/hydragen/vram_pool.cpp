// engine/src/hydragen/vram_pool.cpp - see vram_pool.hpp for the contract.
#include "hydragen/vram_pool.hpp"

#include <cuda_runtime.h>

#include <cstdio>

namespace hydragen {

using strata::core::VmmChunk;

uint64_t VramPool::granularity() { return strata::core::vmm_granularity(); }

VramPool::~VramPool() { close(); }

bool VramPool::open(int64_t budget_bytes, int64_t expert_cache_floor_bytes, std::string& err) {
    if (open_) { err = "VramPool::open: already open"; return false; }
    if (!strata::core::vmm_available()) { err = "VramPool::open: CUDA VMM is not available on this device"; return false; }
    const uint64_t G = strata::core::vmm_granularity();
    if (G == 0) { err = "VramPool::open: VMM granularity reported 0"; return false; }
    if (budget_bytes <= 0) { err = "VramPool::open: the budget must be positive"; return false; }
    s_ = VramPoolStats{};
    s_.chunk_bytes = (int64_t) G;
    s_.budget_chunks = budget_bytes / (int64_t) G;
    s_.floor_chunks = expert_cache_floor_bytes > 0 ? expert_cache_floor_bytes / (int64_t) G : 0;
    if (s_.floor_chunks > s_.budget_chunks) s_.floor_chunks = s_.budget_chunks;
    if (s_.budget_chunks <= 0) { err = "VramPool::open: the budget is smaller than one physical chunk"; return false; }
    free_.clear();
    held_.clear();
    open_ = true;
    return true;
}

int64_t VramPool::close() {
    if (!open_) return 0;
    if (zero_pending_) { cudaDeviceSynchronize(); zero_pending_ = false; }   // same law as unmap()
    int64_t leaked = 0;
    for (VmmChunk h : free_) strata::core::vmm_chunk_free(h);
    free_.clear();
    // Anything still handed out is ours to release at teardown: the driver does not forgive a minted chunk that
    // nobody returned, and the leak figure below is what the gate report reads.
    for (VmmChunk h : held_) strata::core::vmm_chunk_free(h);
    held_.clear();
    // The consumers' chunks are counted here; a consumer that did not give back is a leak, and the gate report
    // reads `leak_count()` rather than trusting a destructor to hide it.
    leaked = s_.kv_chunks + s_.state_chunks + s_.cache_chunks;
    s_.free_chunks = 0; s_.kv_chunks = s_.state_chunks = s_.cache_chunks = 0;
    s_.minted_chunks -= leaked;      // what is still outstanding was never returned to the driver
    open_ = false;
    return leaked;
}

bool VramPool::floor_ok(int64_t need) const {
    // The floor is the capacity that must stay reachable for the expert cache: parked free chunks PLUS the
    // headroom still unminted against the budget.  A take spends one of them whichever way it goes (a parked
    // chunk or a fresh mint), so the line is the same for both paths.
    const int64_t capacity = s_.free_chunks + (s_.budget_chunks - s_.minted_chunks);
    return capacity - need >= s_.floor_chunks;
}

bool VramPool::probe(int64_t chunks_needed, Consumer c) const {
    if (!open_) return false;
    if (chunks_needed <= 0) return true;
    if (s_.free_chunks + (s_.budget_chunks - s_.minted_chunks) < chunks_needed) return false;   // the budget line
    return c == Consumer::ExpertCache || floor_ok(chunks_needed);
}

VmmChunk VramPool::take(Consumer c) {
    if (!open_) return 0;
    if (s_.free_chunks + (s_.budget_chunks - s_.minted_chunks) < 1) { ++s_.refused_budget; return 0; }
    if (c != Consumer::ExpertCache && !floor_ok(1)) { ++s_.refused_floor; return 0; }
    VmmChunk h = 0;
    if (!free_.empty()) { h = free_.back(); free_.pop_back(); --s_.free_chunks; }
    else { h = strata::core::vmm_chunk_new(); if (h == 0) { ++s_.refused_budget; return 0; } ++s_.minted_chunks; }
    ++s_.takes;
    held_.insert(h);
    switch (c) {
        case Consumer::Kv: ++s_.kv_chunks; break;
        case Consumer::StreamState: ++s_.state_chunks; break;
        case Consumer::ExpertCache: ++s_.cache_chunks; break;
    }
    s_.outstanding = s_.minted_chunks - s_.free_chunks;
    return h;
}

void VramPool::give(VmmChunk h, Consumer from) {
    if (h == 0) return;
    if (!open_) { ++s_.double_gives; return; }
    // The handle set is the truth: a chunk handed back twice would otherwise invent a free chunk and the leak
    // count would go negative while the driver's physical chunk was freed once.
    if (held_.erase(h) == 0) { ++s_.double_gives; return; }
    int64_t& held = from == Consumer::Kv ? s_.kv_chunks : from == Consumer::StreamState ? s_.state_chunks : s_.cache_chunks;
    if (held > 0) --held;
    free_.push_back(h);
    ++s_.free_chunks;
    ++s_.gives;
    s_.outstanding = s_.minted_chunks - s_.free_chunks;
}

bool VramPool::map_range(strata::core::VmmRange& r, int64_t lo, int64_t hi, Consumer c) {
    return r.map_range(lo, hi, [&] { return take(c); });
}

bool VramPool::zero_mapped(strata::core::VmmRange& r, int64_t lo, int64_t hi) {
    if (!open_ || lo < 0 || hi <= lo || hi > r.chunks()) return false;
    const uint64_t G = (uint64_t) s_.chunk_bytes;
    if (cudaMemset(r.base() + (uint64_t) lo * G, 0, (size_t) (hi - lo) * G) != cudaSuccess) return false;
    zero_pending_ = true;        // a queued write on this VA: nothing may be unmapped under it until it lands
    return true;
}

bool VramPool::unmap(strata::core::VmmRange& r, int64_t i, Consumer c) {
    if (zero_pending_) {                       // the zero-on-map write has to land before the VA goes away
        if (cudaDeviceSynchronize() != cudaSuccess) return false;
        zero_pending_ = false;
    }
    const VmmChunk h = r.unmap(i);
    if (h == 0) return false;
    give(h, c);
    return true;
}

int64_t VramPool::release_free(int64_t max_bytes) {
    if (!open_ || max_bytes <= 0 || free_.empty()) return 0;
    if (zero_pending_) { cudaDeviceSynchronize(); zero_pending_ = false; }   // same law as unmap()
    const int64_t G = s_.chunk_bytes;
    if (G <= 0) return 0;
    int64_t released = 0;
    // Whole chunks only: the free list IS the granularity.  Newest parked first, matching take()'s back-pop so a
    // release never strands a chunk that the next take would have reused anyway.
    while (!free_.empty() && released + G <= max_bytes) {
        const VmmChunk h = free_.back();
        free_.pop_back();
        strata::core::vmm_chunk_free(h);
        --s_.free_chunks;
        --s_.minted_chunks;      // the driver owns nothing of it now: minted counts chunks we still hold back
        ++s_.releases;
        released += G;
    }
    s_.outstanding = s_.minted_chunks - s_.free_chunks;
    return released;
}

int64_t VramPool::cache_slots_from_free(int64_t slot_bytes) const {
    if (slot_bytes <= 0 || chunk_bytes() <= 0) return 0;
    const int64_t slots_per_chunk = chunk_bytes() / slot_bytes;
    if (slots_per_chunk == 0) return 0;         // a slot bigger than a chunk is the cache's own layout question
    return free_chunks() * slots_per_chunk;
}

void VramPool::set_expert_cache_floor_bytes(int64_t bytes) {
    if (!open_) return;
    s_.floor_chunks = bytes > 0 ? bytes / s_.chunk_bytes : 0;
    if (s_.floor_chunks > s_.budget_chunks) s_.floor_chunks = s_.budget_chunks;
}

}  // namespace hydragen
