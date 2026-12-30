// include/strata/core/expert_cache.hpp - R4: the VRAM-resident expert tier.
//
// **WHY THIS EXISTS, IN ONE PARAGRAPH.** The CPU expert pool is the engine's largest single cost: measured,
// **663.6 MB of expert bytes per token at ~40 GB/s = 16.2 ms**, on a token of ~53 ms, and `test_expert_pool`
// says the pipeline hides **1.055 ms of 19.035** - the CPU work is 96% exposed because the residual chain is
// strictly serial. The only way past it is to stop reading those bytes: put some of the 48 x 512 experts in
// VRAM and let the GPU compute them, so the CPU reads only the misses.
//
// **THE DESIGN IS SIZED AGAINST MEASUREMENTS, NOT AGAINST THE PLAN'S ASSUMPTIONS.**
//
//   * `h_expert` at 4,105 slots, **ten-fold leave-one-out: 0.6447 [0.6110, 0.6750]** (`tools/routing_kfold.py`).
//     The 0.6573 the README published is in-sample and 0.4720 measured a single-prompt CORPUS, not the metric.
//   * VRAM, measured on a live run rather than at startup: **6414 MiB free** with the engine at steady state,
//     against **5413 MiB** for 4,105 slots. It fits, with ~1 GB spare. `strata-device`'s planner agrees and says
//     FITS, but the planner runs before the dense arena exists, so the live figure is the one that counts.
//   * `h_layer` held-out is **0.0456** - only 4.6% of (layer, token) pairs have all ten experts resident - so
//     this cannot be a per-layer grouped kernel and the three-way split is not an optimisation.
//
// **WHAT THIS FILE IS.** The SLOT STORAGE and the RESIDENCY TABLE: it allocates the VRAM, fills it from the host
// arena, and answers `(layer, expert) -> slot or -1`. It computes nothing itself: the GPU computes the experts it
// holds in the verify window's grouped kernels and the prompt path (the hit/miss split), and the CPU pool the rest.
// (Written when nothing consumed the slots yet and `--expert-cache` defaulted to 0; setup's configs use `auto`.)
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "strata/core/vmm.hpp"

namespace strata::core {

/// Where one expert's VRAM lives, or -1.  `int32_t` and not a bool because the slot index is what the kernel
/// needs, and a table that has to be re-derived from a bitmask is a table that will be re-derived differently
/// in the two places that use it.
inline constexpr int32_t kNotResident = -1;

/// **THE STATIC RESIDENCY PLAN, READ BACK FROM THE FILE `tools/make_profile.py` WROTE.**
///
/// `profile.bin` is `STRP`, then `version, n_layers, n_expert, slots, n_ranked`, then `n_ranked` `(layer,
/// expert)` pairs ranked by descending routing frequency, then a `n_layers x n_expert` frequency table.
///
/// **WHY A PROFILE AND NOT THE COMPULSORY-MISS POLICY THIS ENGINE ALREADY HAD.**  Compulsory-miss fills with
/// the first `S` DISTINCT experts the run happens to route, which on this workload is whatever the prompt
/// touched first - it measured `h = 0.4864`.  A profile ranked by frequency over a whole trace is what the
/// plan's `0.6447` refers to, and the CPU's half of the drain is linear in `h`, so the gap is worth about
/// 4 ms of drain.  The point of reading it from a file is that a profile built on ONE prompt can be scored on
/// ANOTHER, which is the only way to know whether it transfers.
///
/// The frequency table is not returned: it is the profile's own working, and the engine measures `h` by
/// running rather than by re-deriving what the file claims.
bool read_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err);

/// #477 (--expert-profile-save): what the adaptive tier learned, as a profile ranking EVERY (layer, expert) pair -
/// the experts resident in VRAM now first (where the swaps left the cache), then the rest; within each, by `heat`
/// (the routing the adaptive tier counted since the start, descending), then by `prior` (the profile the engine
/// started from: an expert this run never routed keeps its old place), then by index.  A start from it begins
/// where this one ended; one with more slots adds the hottest of the rest, one with fewer keeps the hottest.
/// `resident` and `heat`: n_layers x n_expert entries (`heat` may be empty: no counts, the prior decides).
std::vector<std::pair<int32_t, int32_t>> rank_learned_profile(int64_t n_layers, int64_t n_expert,
                                                              const std::vector<uint8_t>& resident,
                                                              const std::vector<double>& heat,
                                                              const std::vector<std::pair<int32_t, int32_t>>& prior);

/// #477: writes `ranked` in tools/make_profile.py's format, byte for byte: `STRP`, `1, n_layers, n_expert,
/// n_ranked, n_ranked` (uint32), the pairs (uint16 layer, uint16 expert), then the n_layers x n_expert int32 table
/// of each pair's rank (-1: not ranked).  Atomically: a `<path>.tmp` beside it, renamed over `path` once complete,
/// so a reader (the next start) never sees half a file.  False with `err` when it could not be written.
bool write_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                          const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err);

/// Free device memory for the expert cache.  On a unified memory system - one memory for the CPU and the GPU, such as
/// the DGX Spark (GB10); CUDA reports it as cudaDevAttrIntegrated - cudaMemGetInfo counts only MemFree, not the page cache - which, with the experts read from the GGUF in place, is mostly those
/// files' clean pages and gives way to a device allocation.  There the figure is MemAvailable less 6 GiB for the OS
/// and the engine's host side (STRATA_UMA_HEADROOM_GIB).  Elsewhere it is cudaMemGetInfo's.  On Windows with an NVIDIA
/// card STRATA_VRAM_FREE=device (opt-in) takes the smaller of that and NVML's figure for the whole card: under WDDM
/// cudaMemGetInfo does not count what other processes hold.  It can only make the figure smaller.
size_t device_free_bytes();

/// One piece of an expert blob that lives contiguously in a source's own memory: `n` bytes at `p`, to land `at` bytes into the blob.
struct BlobPart { const uint8_t* p; uint64_t n; uint64_t at; };

class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    /// Allocates `n_slots * blob_bytes` of DEVICE memory and a `n_layers * n_expert` residency table, and
    /// **CHECKS THE ALLOCATION AGAINST WHAT THE CARD ACTUALLY HAS** rather than assuming the planner was right.
    /// A cache that silently allocates less than it was asked for would report a hit rate for slots it does
    /// not have, which is the shape of error this project keeps paying for.
    bool open(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes, std::string& err);
    /// Plan v0.3 P6: slots of the given sizes, back to back (a native pack's blobs differ per layer, and a
    /// profile-filled tier never moves an expert to another layer's slot, so each slot keeps its first size).
    bool open_sized(const std::vector<int64_t>& slot_bytes, int64_t n_layers, int64_t n_expert, std::string& err);
    /// Byte offset of each slot in the arena (null for uniform slots).
    const uint64_t* slot_offsets() const { return off_.empty() ? nullptr : off_.data(); }
    void close();

    bool valid() const { return base_ != nullptr; }
    /// The slots usable now: all of them, unless `shrink` gave the tail's VRAM back (#533) - then the ones wholly
    /// inside the VRAM still backed, always a prefix.  The prompt path's loan (the last slots) and every report
    /// follow this; `full_slots()` is what `open` allocated.
    int64_t slots() const { return live_slots_; }
    int64_t full_slots() const { return slots_; }
    /// Slots actually claimed.  Not the same as `slots()` - the cache does not evict, so a run that routes
    /// fewer distinct experts than there are slots leaves the rest empty.
    int64_t resident() const { return per_layer_ ? admitted_ : next_free_; }
    /// The bytes of `slots()` (all of the arena unless shrunk); `full_bytes()`: of every slot.
    int64_t bytes() const { return slot_end(live_slots_); }
    int64_t full_bytes() const { return slot_end(slots_); }
    double gib() const { return (double) bytes() / 1073741824.0; }

    /// **#533: HOT VRAM RESIZE, OPT-IN (--vram-elastic).**  With a segment size set before `open`/`open_sized`, the
    /// arena is one reserved address range backed by physical segments of that size (CUDA virtual memory
    /// management) instead of one cudaMalloc, so `shrink` can give the tail's VRAM back to the driver - for another
    /// program - and `grow` can take it again, while every slot keeps its address (the captured graphs, the verify
    /// plan's pointers and the prompt path's loan all hold addresses into it).  0 (the default): one cudaMalloc, as
    /// always.  CUDA only: a HIP build refuses it at open.  The slots past `slots()` after a shrink must hold no
    /// resident expert and no loan: the CALLER evicts them first (they become CPU misses).
    void set_segment_bytes(int64_t seg_bytes) { seg_req_ = seg_bytes > 0 ? seg_bytes : 0; }
    /// STRATA_MMQ_DIRECT: `open_sized` leaves at least `g` bytes of room after each slot's blob (the prompt MMQ
    /// reads a little past a down matrix when it reads an expert in its slot).  Set before opening, like
    /// `set_segment_bytes`; `close` keeps it.  0 (the default): no guard.  The uniform `open` ignores it, and so does
    /// the SYCL engine's open_sized (its slots then have no guard, and `slot_tail` finds no room).
    void set_slot_guard(int64_t g) { guard_req_ = g > 0 ? g : 0; }
    /// The guard the open slots were laid out with: what `open_sized` applied (0 for uniform slots, when closed, and
    /// on SYCL, whose open_sized applies none).
    int64_t slot_guard() const { return guard_; }
    /// A sized slot's arena bytes: the blob plus the guard, 256-byte aligned.
    static int64_t slot_stride(int64_t blob, int64_t guard = 0) { return (blob + guard + 255) / 256 * 256; }
    bool segmented() const { return !segs_.empty(); }
    int64_t segment_bytes() const { return seg_; }
    /// Bytes of the arena backed by VRAM now (a whole number of segments; the arena when not segmented).
    int64_t mapped_bytes() const;
    /// Unmaps every segment past the first `keep_bytes` (rounded UP to a segment boundary): `slots()` becomes the
    /// slots wholly inside what stays.  Waits for the device first.  False with `err` when not segmented or a driver
    /// call failed.
    bool shrink(int64_t keep_bytes, std::string& err);
    // §329: the same release, addressed by segment instead of by bytes, plus the byte->segment law that
    // picks the count.  A caller budgeting the card against other users needs the round-DOWN form: the
    // bytes it keeps must never exceed the bytes it can spare.
    int64_t segments_for(int64_t keep_bytes, bool round_up) const;
    bool shrink_segments(int64_t keep_segs, std::string& err);
    /// Maps segments again up to `want_bytes` (rounded DOWN to a segment, at most the arena; the last, shorter
    /// segment only when `want_bytes` covers the arena).  Stops at the first segment the driver cannot back (false,
    /// `err`: what was mapped by then stays).  The new slots are empty until the caller fills them.
    bool grow(int64_t want_bytes, std::string& err);
    /// The number of leading slots that fit wholly inside the first `bytes` bytes.
    int64_t slots_within(int64_t bytes) const;
    /// The bytes the first `n` slots span.
    int64_t bytes_of(int64_t n) const { return slot_end(n < 0 ? 0 : n > slots_ ? slots_ : n); }

    /// `(layer, expert)` -> slot index, or `kNotResident`.  Bounds-checked: a bad layer or expert returns
    /// `kNotResident` rather than reading whatever is adjacent in the table.
    int32_t slot_of(int64_t layer, int64_t expert) const;
    /// Claims the next free slot for `(layer, expert)`.  Returns the slot, or `kNotResident` when the cache is
    /// full - **it never evicts**, because eviction policy is a measured question (`R4.1`'s LFU-decay vs LRU
    /// sweep) and a placeholder policy would set the hit rate that everything downstream is then sized against.
    int32_t admit(int64_t layer, int64_t expert);

    /// Publish a same-layer replacement after its slot copy has completed.
    void replace(int64_t layer, int32_t old_expert, int32_t new_expert) {
        if (layer < 0 || layer >= n_layers_ || old_expert < 0 || old_expert >= n_expert_ ||
            new_expert < 0 || new_expert >= n_expert_ || old_expert == new_expert) {
            return;
        }
        const size_t old_at = (size_t) layer * (size_t) n_expert_ + (size_t) old_expert;
        const size_t new_at = (size_t) layer * (size_t) n_expert_ + (size_t) new_expert;
        const int32_t s = residency_[old_at];
        if (s == kNotResident) return;
        if (slots_ > 0 && slot_owner_.size() != (size_t) slots_) {
            slot_owner_.assign((size_t) slots_, -1);
            for (size_t i = 0; i < residency_.size(); ++i) {
                const int32_t r = residency_[i];
                if (r >= 0 && (int64_t) r < slots_) slot_owner_[(size_t) r] = (int32_t) i;
            }
        }
        if (residency_[new_at] != kNotResident && residency_[new_at] != s) {
            const int32_t prev_s = residency_[new_at];
            if (prev_s >= 0 && (size_t) prev_s < slot_occupied_.size()) slot_occupied_[(size_t) prev_s] = 0;
            if (prev_s >= 0 && (size_t) prev_s < slot_owner_.size() && slot_owner_[(size_t) prev_s] == (int32_t) new_at)
                slot_owner_[(size_t) prev_s] = -1;
            if (per_layer_) { if (admitted_ > 0) --admitted_; } else { if (next_free_ > 0) --next_free_; }
        }
        residency_[new_at] = s;
        residency_[old_at] = kNotResident;
        if (s >= 0 && (size_t) s < slot_owner_.size()) slot_owner_[(size_t) s] = (int32_t) new_at;
    }

    /// Clear the residency table and admission cursors without freeing the address range (used after shrink(0)
    /// releases physical backing during bulk prime, before grow() + refill at the prompt->decode transition).
    void clear_residency() {
        std::fill(residency_.begin(), residency_.end(), kNotResident);
        std::fill(slot_occupied_.begin(), slot_occupied_.end(), 0);
        std::fill(slot_owner_.begin(), slot_owner_.end(), -1);
        next_free_ = 0;
        admitted_ = 0;
        if (!layer_slots_.empty()) {
            std::fill(layer_next_.begin(), layer_next_.end(), 0);
        } else {
            for (int64_t l = 0; l < n_layers_; ++l) {
                int64_t lo = 0, hi = 0;
                layer_slot_range(l, lo, hi);
                if ((size_t) l < layer_next_.size()) layer_next_[(size_t) l] = (int32_t) lo;
            }
        }
    }

    /// After a PARTIAL shrink() (keep_bytes > 0) the leading slots stay mapped and their bytes are untouched, so
    /// their residency entries must survive: drop only the entries that point at slots at or above `slot`, and
    /// park each layer's admission cursor at the end of that layer's LIVE range so admit() cannot hand out an
    /// unmapped slot before grow() + refill publish it.  clear_residency() throws the whole table away, which is
    /// what makes a full release cost a full refill; a warm tier that survives a prefill needs the kept slice to
    /// stay valid.  Additive: no existing caller's behaviour changes.
    void invalidate_residency_at_or_above(int64_t slot) {
        if (slot < 0) slot = 0;
        int64_t dropped = 0;
        for (auto& r : residency_)
            if (r >= slot) {
                if ((size_t) r < slot_occupied_.size()) slot_occupied_[(size_t) r] = 0;
                if ((size_t) r < slot_owner_.size()) slot_owner_[(size_t) r] = -1;
                r = kNotResident;
                ++dropped;
            }
        // resident() reports the counter, not the table: a drop that leaves the counter alone prints a
        // tier fuller than it is (measured: 2,625 of 3,840 entries live, `3840 resident` printed).
        if (per_layer_) admitted_ -= dropped; else next_free_ -= dropped;
        if (!layer_slots_.empty()) {
            const int64_t cap = std::min(slot, live_slots_);
            for (int64_t l = 0; l < n_layers_; ++l) {
                const auto& ls = layer_slots_[(size_t) l];
                if ((size_t) l < layer_next_.size())
                    layer_next_[(size_t) l] = (int32_t) (std::lower_bound(ls.begin(), ls.end(), (int32_t) cap) - ls.begin());
            }
        } else {
            for (int64_t l = 0; l < n_layers_; ++l) {
                int64_t lo = 0, hi = 0;
                layer_slot_range(l, lo, hi);
                if (hi > live_slots_) hi = live_slots_;
                if (hi < lo) hi = lo;
                if ((size_t) l < layer_next_.size()) layer_next_[(size_t) l] = (int32_t) hi;
            }
        }
    }

    /// After grow() has brought the released slots back, the admission cursors parked by
    /// invalidate_residency_at_or_above must come back with them or nothing can fill the regrown range:
    /// admit() hands out layer_next_[l]++ and a cursor parked at the old live ceiling returns
    /// kNotResident for every one of them, so the refill copies nothing (measured: `refill 0.0 ms`,
    /// decode hits 920 against the control's 2,097).  The kept slice is the leading slots GLOBALLY and
    /// layer ranges are contiguous, so each layer's empty slots start at clamp(kept_slots, lo, hi).
    void rewind_admission_cursors(int64_t kept_slots) {
        if (!layer_slots_.empty()) {
            std::fill(layer_next_.begin(), layer_next_.end(), 0);
        } else {
            for (int64_t l = 0; l < n_layers_; ++l) {
                int64_t lo = 0, hi = 0;
                layer_slot_range(l, lo, hi);
                int64_t c = kept_slots < lo ? lo : (kept_slots > hi ? hi : kept_slots);
                if ((size_t) l < layer_next_.size()) layer_next_[(size_t) l] = (int32_t) c;
            }
        }
    }

    /// Publish a freshly filled empty live slot (after grow() restores backing).
    bool assign_slot(int64_t layer, int32_t expert, int32_t slot) {
        if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return false;
        if (slot < 0 || slot >= live_slots_) return false;
        if (slots_ > 0 && slot_owner_.size() != (size_t) slots_) {
            slot_owner_.assign((size_t) slots_, -1);
            for (size_t i = 0; i < residency_.size(); ++i) {
                const int32_t r = residency_[i];
                if (r >= 0 && (int64_t) r < slots_) slot_owner_[(size_t) r] = (int32_t) i;
            }
        }
        const size_t at = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
        if ((size_t) slot < slot_owner_.size() && slot_owner_[(size_t) slot] >= 0 &&
            slot_owner_[(size_t) slot] != (int32_t) at) {
            const int32_t prev_at = slot_owner_[(size_t) slot];
            if (prev_at >= 0 && (size_t) prev_at < residency_.size() && residency_[(size_t) prev_at] == slot) {
                residency_[(size_t) prev_at] = kNotResident;
                if (per_layer_) { if (admitted_ > 0) --admitted_; } else { if (next_free_ > 0) --next_free_; }
            }
            slot_owner_[(size_t) slot] = -1;
        }
        if (residency_[at] != kNotResident && residency_[at] != slot) {
            const int32_t old_s = residency_[at];
            if (old_s >= 0 && (size_t) old_s < slot_occupied_.size()) slot_occupied_[(size_t) old_s] = 0;
            if (old_s >= 0 && (size_t) old_s < slot_owner_.size() && slot_owner_[(size_t) old_s] == (int32_t) at)
                slot_owner_[(size_t) old_s] = -1;
        }
        if (residency_[at] == kNotResident) { if (per_layer_) ++admitted_; else ++next_free_; }
        residency_[at] = slot;
        if ((size_t) slot < slot_occupied_.size()) slot_occupied_[(size_t) slot] = 1;
        if ((size_t) slot < slot_owner_.size()) slot_owner_[(size_t) slot] = (int32_t) at;
        // Keep the per-layer cursor ahead of every occupied slot.  `admit` hands out `layer_next_[layer]++`
        // without consulting the table, so a refill that publishes slots and leaves the cursor behind would
        // later hand one occupied slot to a second expert - two experts sharing a slot is the read-back
        // mismatch class this project keeps paying for.
        if (!layer_slots_.empty()) {
            if (!layer_next_.empty() && (size_t) layer < layer_next_.size() &&
                (size_t) layer < layer_slots_.size()) {
                int32_t& cur = layer_next_[(size_t) layer];
                const auto& ls = layer_slots_[(size_t) layer];
                while (cur < (int32_t) ls.size() &&
                       (size_t) ls[(size_t) cur] < slot_occupied_.size() &&
                       slot_occupied_[(size_t) ls[(size_t) cur]]) {
                    ++cur;
                }
            }
        } else if (!layer_next_.empty() && (size_t) layer < layer_next_.size() &&
                   layer_next_[(size_t) layer] <= slot) {
            layer_next_[(size_t) layer] = slot + 1;
        }
        return true;
    }

    /// **R4.2g: GIVE EACH LAYER ITS OWN SLOTS.  ROUND 328 MEASURED WHY THE GLOBAL FORM CANNOT WORK.**
    ///
    /// `admit`'s original policy hands out slots in ARRIVAL ORDER from one counter shared by every layer
    /// (`if (next_free_ >= slots_) return kNotResident;`).  A position looks at 10 experts in each of 48
    /// layers, so the first `n_slots` distinct (layer, expert) pairs are **about 26 layers of POSITION 0** -
    /// the cache fills entirely inside the first position it ever sees and never changes again, so hits are
    /// confined to those few layers for the rest of the run.
    ///
    /// Measured, `--expert-cache 256`: **1781 of 60000 = 2.97%**.  `Memory/cache_allocation.py` scores the
    /// same run's routing and says **8 slots per layer is worth 21.4%** and 64 is worth **70.4%**.  The cache
    /// was never short of capacity - it was handing all of it to two layers.
    ///
    /// With this on, layer `l` may only use slots `[l*q, (l+1)*q)` where `q = slots()/n_layers`, the last
    /// layer taking the remainder.  **EVICTION IS STILL ABSENT** - the property the comment above calls
    /// deliberate is preserved exactly; only WHICH slot a layer may take changes.  Default off, so every
    /// caller that predates this flag is bit-for-bit unaffected.
    void set_per_layer_admission(bool on) { per_layer_ = on; }
    bool per_layer_admission() const { return per_layer_; }
    /// The slot range layer `l` may admit into under per-layer admission.  Exposed so a test can check it.
    void layer_slot_range(int64_t layer, int64_t& lo, int64_t& hi) const;

    /// §328f (HydraGen v2 tier rebalance): UNEQUAL per-layer slot counts, opt-in.  Set BEFORE `open_sized`: the
    /// flat slot list must then carry exactly `counts[l]` slots for layer l, laid out in layer order (the sizes
    /// stay per slot).  Unset (the default, every caller that predates this): the uniform division above, bit for
    /// bit as before.  Counts that do not sum to the tier's slot count are REFUSED with `err` - a silently
    /// re-divided tier is the shape of error this file keeps paying for.  The CALLER owns the byte invariant: a
    /// slot may only serve a layer whose blob fits its stride (v2 checks its strides before asking for this).
    bool set_layer_slot_counts(std::vector<int32_t> counts, std::string& err);
    /// Interleaved per-layer slot ownership: slot s belongs to layer slot_layers[s].
    bool set_slot_layer_owners(std::vector<int32_t> slot_layers, std::string& err);
    bool has_interleaved_layer_slots() const { return !layer_slots_.empty(); }
    const std::vector<int32_t>& layer_slots(int64_t layer) const;
    /// The slots layer `l` owns: the table above when set, the uniform q otherwise.
    int64_t layer_slot_count(int64_t layer) const;

    /// The device address of one slot.
    uint8_t* device_slot(int32_t slot);
    const uint8_t* device_slot(int32_t slot) const;

    /// Copies `(layer, expert)`'s blob from `host_blob` into `slot` on `stream`.  Asynchronous: the caller
    /// orders it.  Returns false if the indices are out of range rather than reading past the arena.
    /// `bytes` (plan v0.3 P6): the blob's own size when it is smaller than the slot (a native pack); 0 = the slot.
    bool fill_slot(int32_t slot, const uint8_t* host_blob, void* stream, std::string& err, int64_t bytes = 0);

    /// **THE SAME COPY, BUT BLOCKING, AND THE PROFILE FILL NEEDS IT.**  `fill_slot` is asynchronous because on
    /// the token path the fill and the kernel that reads it are ordered by one stream and waiting would be a
    /// synchronisation per layer.  At STARTUP there is no such ordering to lean on: the source is pageable host
    /// memory, `verify_slot` reads the slot back on the LEGACY stream, and a legacy-stream copy is not ordered
    /// against a `cudaStreamNonBlocking` one.  The first version used the async form and `verify_slot` refused
    /// the whole run with "slot 0 differs from the arena at byte 0" - which is the check doing its job.
    bool fill_slot_blocking(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);
    /// perf-review D-4: `fill_slot_blocking`'s copy on the same (legacy) stream, but queued: many slots are refilled
    /// with one `sync_queued` at the end instead of a wait per slot. Same ordering against earlier work, same bytes.
    bool fill_slot_queued(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);
    /// `fill_slot_queued` for a blob that is not in one piece: each `parts[i].n` bytes at `parts[i].p` go to byte `parts[i].at`
    /// of the slot (the pieces tile the blob).  Same queue, same `sync_queued`.
    bool fill_slot_queued_parts(int32_t slot, const BlobPart* parts, int n, std::string& err);
    bool sync_queued(std::string& err);

    /// Reads `slot` back to the host and compares it to `host_blob`, byte for byte.  **THE ONLY THING THAT SAYS
    /// THE CACHE HOLDS THE EXPERT IT CLAIMS TO.**  A slot table that is right about indices and wrong about
    /// bytes produces a plausible token, which is exactly the failure this project has paid for most often.
    bool verify_slot(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);

    /// Slots filled so far, for the startup report.
    int64_t fills() const { return fills_; }

    /// STRATA_EXPERT_NIBBLE=1 (strata/core/expert_nibble.hpp): called once the startup fill has written every slot
    /// (some of them as 4-bit codes, not GGUF blocks) and checked them.  From then on no slot may be written through
    /// this class: the fill_slot calls stop the engine (they would write GGUF bytes, possibly into a 4-bit slot, and a
    /// wrong expert gives a plausible token, never an error), and `admit` claims nothing.  Never called with the switch
    /// off: an unsealed cache is the one above.
    void seal() { sealed_ = true; }
    bool sealed() const { return sealed_; }

    /// The elastic K/V (--kv-grow): the arena in a VMM range (vmm.hpp) instead of one cudaMalloc, so the K/V can take
    /// single chunks of it and give them back. Applies to the next `open`; ignored where VMM is not available.
    static void set_vmm(bool enabled);
    /// The arena's range (null: one cudaMalloc).
    VmmRange* vmm_range() { return vmm_.get(); }
    /// Byte offset of slot `s` in the arena (s == slots(): the end).
    uint64_t slot_offset(int64_t s) const { return off_.empty() ? (uint64_t) s * (uint64_t) blob_ : off_[(size_t) s]; }
    /// The arena bytes of slot `s` (its blob, any slack and the guard).
    uint64_t slot_room(int32_t s) const { return slot_offset(s + 1) - slot_offset(s); }
    /// STRATA_MMQ_DIRECT: the address `blob` bytes into slot `s` when the slot has room for `need` more bytes there
    /// (null otherwise, or for a bad slot).  Uniform slots too: their stride is the largest blob.
    uint8_t* slot_tail(int32_t s, uint64_t blob, uint64_t need) const {
        if (s < 0 || s >= slots_ || base_ == nullptr) return nullptr;
        return slot_room(s) >= blob + need ? base_ + slot_offset(s) + blob : nullptr;
    }

private:
#if defined(STRATA_USE_HIP)
    bool ensure_blocking_staging(std::size_t bytes, std::string& err);
    uint8_t* blocking_staging_ = nullptr;
    std::size_t blocking_staging_bytes_ = 0;
#endif
    int64_t slot_end(int64_t n) const { return off_.empty() ? n * blob_ : (int64_t) off_[(size_t) n]; }
    bool open_segmented(uint64_t want, std::string& err);
    void release_segmented();
    uint8_t* base_ = nullptr;
    int64_t live_slots_ = 0;            ///< #533: slots() - all of them unless shrunk
    int64_t seg_req_ = 0;               ///< #533: the segment size asked for (0: one cudaMalloc)
    int64_t guard_req_ = 0;             ///< STRATA_MMQ_DIRECT: bytes kept after each sized slot's blob (set_slot_guard)
    int64_t guard_ = 0;                 ///< ...the guard open_sized applied to the open slots (0: none)
    int64_t seg_ = 0;                   ///< #533: the segment size used (a multiple of the driver's granularity)
    uint64_t reserved_ = 0;             ///< #533: the reserved address range's size
    std::vector<unsigned long long> segs_;   ///< #533: each segment's physical handle (0: unmapped)
    std::vector<int64_t> seg_size_;     ///< #533: each segment's size (the last one may be shorter)
    int64_t mapped_segs_ = 0;           ///< #533: segments [0, mapped_segs_) are backed
    std::unique_ptr<VmmRange> vmm_;    ///< the arena's range when it is in VMM (set_vmm)
    std::vector<int32_t> residency_;   ///< [n_layers * n_expert] -> slot or kNotResident
    int64_t slots_ = 0;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    int64_t blob_ = 0;
    int64_t next_free_ = 0;
    int64_t fills_ = 0;
    /// R4.2g.  `per_layer_` off (the default) leaves `next_free_` as the only admission counter, so the
    /// pre-existing path is untouched.
    bool per_layer_ = false;
    std::vector<int32_t> layer_next_;   ///< [n_layers] -> that layer's next free slot
    /// §328f: the unequal per-layer ranges.  `layer_counts_` is what the caller asked for (empty: the uniform
    /// division); `layer_lo_` is its prefix (n_layers+1 entries), built once the slot count is known.
    std::vector<int32_t> layer_counts_;
    std::vector<int64_t> layer_lo_;
    std::vector<int32_t> slot_layers_;
    std::vector<std::vector<int32_t>> layer_slots_;
    std::vector<uint8_t> slot_occupied_;
    std::vector<int32_t> slot_owner_;   ///< [slots_] -> (layer * n_expert_ + expert) or -1
    /// §328f: build `layer_lo_` from `layer_counts_`; false + `err` if the table does not cover the tier exactly.
    bool rebuild_layer_ranges(std::string& err);
    std::vector<uint64_t> off_;         ///< plan v0.3 P6: slot offsets (slots + 1 entries) when sized
    int64_t admitted_ = 0;
    bool sealed_ = false;               ///< STRATA_EXPERT_NIBBLE: `seal` was called (no slot is written after it)
};

}  // namespace strata::core
