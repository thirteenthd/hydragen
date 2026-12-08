// engine/include/hydragen/vram_pool.hpp - the unified 2 MiB CUDA VMM physical chunk pool (v007 §4.1).
//
// One pool of physical chunks, dynamically shared between `PagedKvPool` and `ExpertCache`.  There is NO static
// boot-time split: a chunk that no conversation needs is an expert-cache chunk the next millisecond, and a chunk
// the KV needs is unmapped from the cache above the floor.  The pool mints chunks lazily up to a budget and
// parks freed chunks on its own free list - a chunk only ever leaves the pool at teardown, which is what keeps
// the mint/free cycle leak-checkable.
//
// The floor is the law from §303 V0-v3: KV must never be starved into `OVERFLOW` and the cache must never be
// thrashed to zero, so a KV/state take is REFUSED (loudly, by returning 0 and counting the refusal) once the
// chunks that would remain free fall below the expert-cache floor.  The admission gate in `paged_kv.hpp` asks
// the same question BEFORE minting a stream, so the refusal here is the backstop, not the user-facing answer.
//
// Everything is reached through `strata::core`'s VMM entry points (vmm.hpp): no driver library is linked.
#pragma once

#include "strata/core/vmm.hpp"

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace hydragen {

/// Who is asking for a chunk.  The floor is charged against everyone EXCEPT the expert cache: the cache is the
/// pressure valve, so it may take every free chunk, and it is the first thing shrunk when KV needs room.
enum class Consumer : int { Kv = 0, StreamState = 1, ExpertCache = 2 };

struct VramPoolStats {
    int64_t chunk_bytes = 0;         ///< the driver's granularity (2 MiB on the target cards)
    int64_t budget_chunks = 0;       ///< the ceiling the pool may ever mint
    int64_t minted_chunks = 0;       ///< physical chunks created so far (still owned unless freed to the driver)
    int64_t free_chunks = 0;         ///< parked in the pool, mapped by nobody
    int64_t kv_chunks = 0;           ///< held by KV pages
    int64_t state_chunks = 0;        ///< held by active-stream GDN/PLE state
    int64_t cache_chunks = 0;        ///< held by expert-cache slots
    int64_t floor_chunks = 0;        ///< the expert-cache floor (chunks that must stay reachable)
    int64_t takes = 0, gives = 0;
    int64_t releases = 0;         ///< §334-B1b: parked chunks returned to the driver by `release_free`
    int64_t refused_floor = 0;       ///< takes denied because the expert-cache floor would breach
    int64_t refused_budget = 0;      ///< takes denied because the mint budget would breach
    int64_t double_gives = 0;        ///< a give of a chunk nobody holds (a leak-check trip; must stay 0)
    int64_t outstanding = 0;         ///< minted - free (== kv + state + cache): chunks held by somebody
};

class VramPool {
public:
    VramPool() = default;
    ~VramPool();
    VramPool(const VramPool&) = delete;
    VramPool& operator=(const VramPool&) = delete;

    /// The driver's physical granularity (0: VMM unavailable).  The pool refuses to open on a card without VMM.
    static uint64_t granularity();

    /// `budget_bytes` is the ceiling of physical VRAM this pool may own (measured free minus the reserve line),
    /// `expert_cache_floor_bytes` the chunks that must stay reachable for the cache.  Both round DOWN to whole
    /// chunks.  Nothing is minted here: chunks appear on the first `take`.
    bool open(int64_t budget_bytes, int64_t expert_cache_floor_bytes, std::string& err);
    /// Returns every parked chunk to the driver.  Chunks still held by a consumer are reported, not silently
    /// dropped: `close()` is where a leak becomes visible.  Returns the number of still-outstanding chunks.
    int64_t close();

    /// One physical chunk, or 0 when the take is refused.  `probe` answers the same question without taking
    /// (the admission gate asks before it mints a stream).
    strata::core::VmmChunk take(Consumer c);
    bool probe(int64_t chunks_needed, Consumer c) const;
    /// Hand a chunk back.  `from` must match the consumer that took it; a chunk the pool never minted or already
    /// holds is counted as a double-give and ignored (never a crash, never a phantom free chunk).
    void give(strata::core::VmmChunk h, Consumer from);

    /// Map chunks [lo,hi) of `r` from this pool (see `strata::core::VmmRange::map_range`).  False: refused or a
    /// driver failure; what was already mapped stays mapped.
    bool map_range(strata::core::VmmRange& r, int64_t lo, int64_t hi, Consumer c);
    /// Zero chunks [lo,hi) of an already-mapped span of `r`.  A chunk the pool hands over may carry another
    /// consumer's bytes, and the pool - not the caller - owns the ordering: `unmap` will not release a chunk
    /// while a queued write to it is still in flight, because `cuMemUnmap` under a pending memset faults the
    /// CUDA context (seen in the M0 mint/free cycle).
    bool zero_mapped(strata::core::VmmRange& r, int64_t lo, int64_t hi);
    /// Unmap chunk `i` of `r` and park its physical chunk back in the pool.
    bool unmap(strata::core::VmmRange& r, int64_t i, Consumer c);

    /// §334-B1b: hand parked chunks back to the DRIVER - up to `max_bytes` of the free list is released with
    /// `strata::core::vmm_chunk_free`.  This is the only way a parked chunk becomes visible to `cudaMemGetInfo`
    /// and therefore usable by a consumer that mints outside this pool: the expert cache's own segments are
    /// minted driver-direct (`ExpertCache::grow`), so a chunk parked here buys it nothing.  `free_chunks` AND
    /// `minted_chunks` both go down, which is what keeps `leak_count()` balanced: the chunk is gone, not lost.
    /// The caller owns the pressure decision - this deliberately does not consult the expert-cache floor,
    /// because it exists precisely for the moment the cache is the thing that needs the bytes.
    /// Returns the bytes actually released (0: nothing parked, or the pool is closed).
    int64_t release_free(int64_t max_bytes);

    /// Chunks parked in the pool right now.  The capacity the expert cache can still reach is this plus the
    /// unminted headroom against the budget; `probe` answers that question, this one just reports the free list.
    int64_t free_chunks() const { return s_.free_chunks; }
    int64_t chunk_bytes() const { return s_.chunk_bytes; }
    int64_t floor_chunks() const { return s_.floor_chunks; }
    /// Bytes of expert cache the current free list buys at `slot_bytes` per slot.
    int64_t cache_slots_from_free(int64_t slot_bytes) const;
    const VramPoolStats& stats() const { return s_; }
    /// 0 when the mint/free cycle balances; non-zero is a leak count for the gate report.
    int64_t leak_count() const { return s_.minted_chunks - s_.free_chunks - s_.kv_chunks - s_.state_chunks - s_.cache_chunks; }

    /// Re-arm the floor at runtime (the admission gate's VRAM line is a policy, not a boot constant).
    void set_expert_cache_floor_bytes(int64_t bytes);

private:
    bool floor_ok(int64_t need) const;
    VramPoolStats s_{};
    std::vector<strata::core::VmmChunk> free_;   ///< parked physical chunks
    std::unordered_set<strata::core::VmmChunk> held_;   ///< handed out, by handle: a second give is a bug, not a chunk
    bool zero_pending_ = false;   ///< a zero_mapped write is queued; no unmap may run under it
    bool open_ = false;
};

}  // namespace hydragen
