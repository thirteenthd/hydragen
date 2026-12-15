#pragma once
// §353 M2-B "BasinKV": the mapped-pinned HOST arenas that hold the SPILLED oldest pages of a long stream.
//
// The §348 wall: a 128K-token stream keeps 24,576 layer-pages of QSA KV + indexer resident - 1,584 MiB of
// K/V/KS/VS plus 96 MiB of co-paged Idx, ~1,632 MiB of VRAM before a single expert slot is loaded - so the
// 18K-128K needle battery can only pass at full tier by carving the expert tier away.  BasinKV moves the
// OLDEST sealed pages of a stream into host RAM that the GPU can address directly (cudaHostAlloc mapped,
// i.e. PCIe reads inside the attention kernel), and hands their VRAM chunks back to the driver for the
// expert tier.  The stream keeps attending over them: the page table entry for a spilled granule is
// `-(h + 2)` where `h` is this arena's slot, and the attention kernel reads the host arena for those cells.
//
// THE ENCODING LAW (§372, shared with the kernels and CompositionHook::update_pages_basin):
//   page >= 0   a VRAM arena slot, exactly as before;
//   page == -1  masked (a page the KV streaming could not make resident) - unchanged, never BasinKV's;
//   page <= -2  spilled; the host slot is `h = -(page + 2)`.
// The encoding is GRANULE-level in `QsaState::page_table` (a 64-cell pool page is `64 / page_size` granules,
// so a spilled page's granule entries are `-((h * gpp + g) + 2)`) and PAGE-level in `slot_tab` (the indexer
// gather's table).  Both decode to the same `h`.
//
// THE GATE LAW (§352's pattern, unchanged): with HYDRAGEN_V2_BASINKV unset or 0 this class is never opened.
// `open()` with a zero budget allocates 0 bytes and every entry point refuses; the census prints zeros; the
// kernels' host fields stay null and their host loads live in a separate template instantiation, so the
// shipped path's device code is the code it already has.
//
// LIFETIME LAW: a page is copied out BEFORE its VRAM is released, and the copy is synchronized before the
// radix release, so a recycled slot can never be read mid-copy.  A spilled page's host slot is held by
// exactly one stream and released by `end_slot` (or by `close()` at shutdown); `leaks` is the count still
// held at close, and the gates require it to be 0.
//
// Threading: the spill path runs on the serve main lane only (the same lane that seals and pushes tables),
// so the arena holds no lock and no worker thread.  Nothing else touches it.

#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include "hydragen/paged_kv.hpp"

namespace hydragen {

class BasinKvHostArena {
public:
    struct Census {
        bool on = false;
        int64_t host_budget_bytes = 0;
        int64_t max_pages = 0;          ///< host slots minted (one logical page, all QSA layers)
        int64_t streams_spilled = 0;    ///< distinct streams that spilled at least one page
        int64_t pages_spilled = 0;      ///< logical pages moved host-side (all five comps, all layers)
        int64_t bytes_d2h = 0;          ///< the device->host copy volume
        int64_t in_use = 0;             ///< host slots held right now
        int64_t peak_host_bytes = 0;    ///< high-water of in_use * bytes per page
        int64_t peak_kv_chunks = 0;     ///< high-water of the KV pool's held chunks, sampled at spill points
        int64_t chunk_bytes = 0;        ///< the chunk size that figure is quoted in
        int64_t leaks = 0;              ///< host slots still held at close
    };

    /// `budget_bytes` 0: refuse to arm - the arena stays closed, allocates nothing, and reports zeros.
    bool open(const KvPageGeometry& geo, int64_t budget_bytes, std::string& err);
    /// Frees the arenas.  Returns the number of host slots a stream was still holding (the leak figure),
    /// and records it in the census so the exit line can print it after close too.
    int64_t close();

    bool on() const { return on_; }
    const KvPageGeometry& geometry() const { return geo_; }
    int64_t max_pages() const { return max_pages_; }
    int64_t bytes_per_page() const { return bytes_per_page_; }
    Census census() const { return census_; }
    /// §385 (Option D): has this arena spilled even one page in its lifetime?  Process-scope and monotonic - the
    /// census is not zeroed between windows - so a hook that sees true here never goes back to the HOST=false
    /// graph posture.  That is the whole point: the graph upgrade below happens at most once per hook lifetime.
    bool ever_spilled() const { return census_.pages_spilled > 0; }

    /// One host slot for one logical page.  -1 when the arena is full: the caller stops spilling and the
    /// page stays in VRAM, which is the safe direction (a spill that cannot be served is never an error).
    long long alloc();
    void release(long long h);
    bool valid(long long h) const { return on_ && h >= 0 && h < max_pages_ && held_[(size_t) h] != 0; }

    /// Copy one logical page's five components, for every QSA layer, out of the VRAM arena into host slot
    /// `h`.  `pages[qi]` are the pool page ids the stream sealed at that logical index; every one must be
    /// mapped.  The copies are issued on `s` (the lane that wrote the page, so ordering is the stream's own)
    /// and this call SYNCHRONIZES before returning true: the caller releases the VRAM only afterwards.
    bool copy_page_from_kv(PagedKvPool& kv, const int32_t* pages, long long h, void* s, std::string& err);

    /// The device-addressable base of one (layer, component) arena: what the kernels' host fields point at.
    void* dev_base(int layer, KvComp comp) const;
    const int8_t* dev_k_q(int layer) const { return (const int8_t*) dev_base(layer, kCompK); }
    const int8_t* dev_v_q(int layer) const { return (const int8_t*) dev_base(layer, kCompV); }
    const uint16_t* dev_k_scale(int layer) const { return (const uint16_t*) dev_base(layer, kCompKS); }
    const uint16_t* dev_v_scale(int layer) const { return (const uint16_t*) dev_base(layer, kCompVS); }
    const uint16_t* dev_idx(int layer) const { return (const uint16_t*) dev_base(layer, kCompIdx); }

    /// Census bookkeeping the serve/probe paths feed at their spill points.
    void note_stream_spilled();
    void note_kv_chunks(int64_t kv_chunks, int64_t chunk_bytes);

private:
    int64_t offset(int layer, KvComp comp) const;   ///< byte offset of that arena inside the block

    bool on_ = false;
    KvPageGeometry geo_{};
    int64_t max_pages_ = 0;
    int64_t bytes_per_page_ = 0;                    ///< one logical page, all layers, all five comps
    int64_t total_bytes_ = 0;
    uint8_t* host_ = nullptr;                       ///< the cudaHostAlloc block (host view)
    uint8_t* dev_ = nullptr;                        ///< the same block, device view (UVA: the same address)
    std::deque<long long> free_;
    std::vector<uint8_t> held_;
    std::vector<int64_t> off_;                     ///< [layer * kCompCount + comp] -> byte offset in the block
    Census census_{};
};

}  // namespace hydragen
