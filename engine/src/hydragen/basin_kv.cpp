// §353 M2-B "BasinKV": the host-side half of the active-stream KV spill.  See basin_kv.hpp for the encoding
// law, the gate law and the lifetime law; this file is only the arena, the copy and the census.
#include "hydragen/basin_kv.hpp"

#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace hydragen {

namespace {
constexpr int64_t MiB = 1024ll * 1024ll;
}

bool BasinKvHostArena::open(const KvPageGeometry& geo, int64_t budget_bytes, std::string& err, bool dedup) {
    close();
    census_ = Census{};
    dedup_ = dedup;                                 // M9-B B1: the posture is fixed here, for the arena's life
    if (budget_bytes <= 0) {                       // the gate law: no budget, no allocation, no arm
        err.clear();
        return true;                               // a closed arena is a valid posture, not a failure
    }
    if (geo.page_bytes <= 0 || geo.n_qsa_layers <= 0) {
        err = "basinkv: the page geometry is not open";
        return false;
    }
    geo_ = geo;
    bytes_per_page_ = geo_.page_bytes * geo_.n_qsa_layers;      // one logical page, all layers, five comps
    max_pages_ = budget_bytes / bytes_per_page_;
    if (max_pages_ <= 0) {
        err = "basinkv: the host budget is smaller than one logical page";
        return false;
    }
    // [layer][component] blocks, each `max_pages_ * comp_stride(comp)` bytes.  Every comp_stride is a whole
    // divisor of the 2 MiB chunk (paged_kv.cpp's packing law), so each block starts on a 1 KiB boundary and
    // the kernels' 16-byte uint4 gathers stay aligned inside it.
    off_.assign((size_t) geo_.n_qsa_layers * kCompCount, 0);
    int64_t run = 0;
    for (int64_t l = 0; l < geo_.n_qsa_layers; ++l)
        for (int c = 0; c < kCompCount; ++c) {
            off_[(size_t) l * kCompCount + (size_t) c] = run;
            if (!geo_.comp_active(c)) continue;
            run += max_pages_ * geo_.comp_stride[c];
        }
    total_bytes_ = run;
    if (cudaHostAlloc((void**) &host_, (size_t) total_bytes_, cudaHostAllocMapped) != cudaSuccess) {
        cudaGetLastError();
        host_ = nullptr;
        err = "basinkv: the mapped-pinned host arena could not be allocated";
        return false;
    }
    // Mapped allocation makes the block device-addressable.  Under UVA the device pointer IS the host
    // pointer; ask anyway, and fall back to the host view if a platform ever answers differently.
    void* dp = nullptr;
    if (cudaHostGetDevicePointer(&dp, host_, 0) != cudaSuccess || dp == nullptr) {
        cudaGetLastError();
        dp = host_;
    }
    dev_ = (uint8_t*) dp;
    free_.clear();
    for (int64_t i = 0; i < max_pages_; ++i) free_.push_back(i);   // alloc() pops the front: slot 0 first
    held_.assign((size_t) max_pages_, 0);
    // M9-B B1: the content-addressed bookkeeping exists only when the posture is armed.  With dedup off these
    // stay empty and every shipped path (alloc / release / close) runs exactly as it did.
    if (dedup_) {
        refs_.assign((size_t) max_pages_, 0);
        slot_gen_.assign((size_t) max_pages_, 1);   // 0 is reserved for "no incarnation"
        key_.assign((size_t) max_pages_, 0);
        has_key_.assign((size_t) max_pages_, 0);
        in_lru_.assign((size_t) max_pages_, 0);
        cached_lru_.clear();
        by_key_.clear();
    }
    on_ = true;
    census_.on = true;
    census_.host_budget_bytes = budget_bytes;
    census_.max_pages = max_pages_;
    err.clear();
    return true;
}

int64_t BasinKvHostArena::close() {
    // M9-B B1: under the dedup posture a keyed slot at refcount==0 is CACHED, not held - its bytes are a
    // future hit, and the leak figure counts only the slots a holder still owns.  With the posture off this
    // is the shipped `max_pages_ - free_.size()` figure, byte for byte.
    int64_t leaks = 0;
    if (dedup_) { for (size_t i = 0; i < refs_.size(); ++i) if (refs_[i] > 0) ++leaks; }
    else leaks = (int64_t) (max_pages_ - (int64_t) free_.size());
    if (host_) cudaFreeHost(host_);
    host_ = nullptr;
    dev_ = nullptr;
    if (moment_range_) {
        if (moments_chunks_held() > 0) cudaDeviceSynchronize();
        if (moment_pool_) {
            for (int64_t c = 0; c < moment_chunks_; ++c) {
                if (c < (int64_t) moment_chunk_mapped_.size() && moment_chunk_mapped_[(size_t) c]) {
                    moment_pool_->unmap(*moment_range_, c, Consumer::Kv);
                    moment_chunk_mapped_[(size_t) c] = 0;
                }
            }
        }
        moment_range_.reset();
    }
    moment_chunk_mapped_.clear();
    moment_pool_ = nullptr;
    moment_n_head_kv_ = 0;
    moment_page_bytes_ = 0;
    moment_chunks_ = 0;
    free_.clear();
    held_.clear();
    refs_.clear();
    slot_gen_.clear();
    key_.clear();
    has_key_.clear();
    in_lru_.clear();
    cached_lru_.clear();
    by_key_.clear();
    dedup_ = false;
    off_.clear();
    on_ = false;
    // M9-B fix 4: `populated_` is a per-incarnation predicate, not a lifetime one.  It exists so §385's
    // graph-posture catch (`hy_host > 0 && !E.basin.ever_spilled()`) sees the hybrid restore's fills; if it
    // survived a close/reopen the reopened arena would claim a spill it never made and the catch would be
    // skipped on the boot that most needs it.
    populated_ = false;
    max_pages_ = 0;
    total_bytes_ = 0;
    bytes_per_page_ = 0;
    census_.on = false;                            // the exit census prints the posture at close
    census_.leaks = leaks;
    return leaks;
}

long long BasinKvHostArena::alloc() {
    if (!on_ || free_.empty()) return -1;
    const long long h = free_.front();
    free_.pop_front();
    held_[(size_t) h] = 1;
    if (dedup_) {
        // M9-B fix 3 (§358(b)): a slot that reaches free_ UNKEYED - a miss whose copy failed, or a shipped-path
        // release - never passed through unkey_locked, so its generation would otherwise survive into the next
        // incarnation and a holder still naming {h, old_gen} could pin bytes that are now somebody else's.
        // Every free_ pop therefore starts a new incarnation, exactly as PagedKvPool::alloc_page does.  The
        // shipped (non-dedup) posture never reads slot_gen_, so it stays byte-identical.
        ++slot_gen_[(size_t) h];
        refs_[(size_t) h] = 1; has_key_[(size_t) h] = 0;   // unkeyed, one holder
    }
    census_.in_use++;
    census_.peak_host_bytes = std::max(census_.peak_host_bytes, census_.in_use * bytes_per_page_);
    return h;
}

void BasinKvHostArena::release(long long h) {
    if (!on_ || h < 0 || h >= max_pages_ || held_[(size_t) h] == 0) return;
    if (dedup_ && refs_[(size_t) h] <= 0) {
        // A slot at refs_ == 0 is ALREADY released: keyed, it sits in the LRU as cache; unkeyed, it is back on
        // the free list.  A second let-go must be inert - PagedKvPool::release_page's law for a page released
        // twice ("counted, never a phantom free").  Falling through below would push a resident, still-keyed
        // slot onto the free list and drive in_use negative: the corruption the B4 guard arm exists to catch.
        return;
    }
    if (dedup_ && refs_[(size_t) h] > 0) {
        // M9-B B1: one holder lets go.  At 0 a KEYED slot keeps its bytes resident and becomes the LRU
        // eviction candidate; an unkeyed one (a copy that never published) goes straight back to the pool.
        if (--refs_[(size_t) h] == 0) {
            --census_.in_use;
            if (has_key_[(size_t) h]) lru_push(h);
            else { held_[(size_t) h] = 0; free_.push_back(h); }
        }
        return;
    }
    held_[(size_t) h] = 0;
    free_.push_back(h);
    --census_.in_use;
}

// ------------------------------------------------------------------ M9-B B1 (HG_M9B_BASIN_DEDUP)
// The evictable list is a tombstone LRU: taking a cached slot back out of it (the 0->1 edge) only clears the
// membership bit, and the eviction walk skips dead entries at the front.  That keeps the hot lane's release
// path O(1) - the arena can hold thousands of slots and a spill must not pay a linear scan per page.
void BasinKvHostArena::lru_push(long long h) {
    if (!on_ || in_lru_[(size_t) h]) return;
    in_lru_[(size_t) h] = 1;
    cached_lru_.push_back(h);
    ++census_.cached_pages;
}

void BasinKvHostArena::lru_erase(long long h) {
    if (!on_ || !in_lru_[(size_t) h]) return;
    in_lru_[(size_t) h] = 0;                       // tombstone; the eviction walk drops it later
    --census_.cached_pages;
}

void BasinKvHostArena::unkey_locked(long long h) {
    if (has_key_[(size_t) h]) {
        auto it = by_key_.find(key_[(size_t) h]);
        if (it != by_key_.end() && it->second == h) by_key_.erase(it);
        has_key_[(size_t) h] = 0;
        key_[(size_t) h] = 0;
    }
    ++slot_gen_[(size_t) h];                       // §358(b): the next incarnation is a different slot
}

bool BasinKvHostArena::find_or_alloc(uint64_t key, long long& out_h, uint64_t& out_gen, bool& out_hit) {
    out_h = -1; out_gen = 0; out_hit = false;
    if (!on_ || !dedup_) return false;
    auto it = by_key_.find(key);
    if (it != by_key_.end()) {
        const long long h = it->second;
        if (refs_[(size_t) h] == 0) { lru_erase(h); ++census_.in_use; }
        ++refs_[(size_t) h];
        census_.peak_host_bytes = std::max(census_.peak_host_bytes, census_.in_use * bytes_per_page_);
        out_h = h; out_gen = slot_gen_[(size_t) h]; out_hit = true;
        ++census_.hits; ++census_.dup_avoided;     // the D2H that did not happen
        return true;
    }
    long long h = -1;
    if (!free_.empty()) {
        h = free_.front(); free_.pop_front(); held_[(size_t) h] = 1;
        ++slot_gen_[(size_t) h];                   // M9-B fix 3: a recycled slot is a NEW incarnation (§358(b))
    } else {
        while (!cached_lru_.empty()) {
            const long long c = cached_lru_.front();
            cached_lru_.pop_front();
            if (!in_lru_[(size_t) c] || refs_[(size_t) c] > 0) continue;   // tombstone, or a holder took it
            in_lru_[(size_t) c] = 0;
            --census_.cached_pages;
            unkey_locked(c);
            ++census_.evictions;
            h = c;
            break;
        }
    }
    if (h < 0) return false;                       // every slot pinned: the page stays in VRAM
    refs_[(size_t) h] = 1;
    has_key_[(size_t) h] = 0;                      // PUBLISH-AFTER-COPY: the key lands on publish_key()
    key_[(size_t) h] = key;
    ++census_.in_use;
    census_.peak_host_bytes = std::max(census_.peak_host_bytes, census_.in_use * bytes_per_page_);
    out_h = h; out_gen = slot_gen_[(size_t) h];
    return true;
}

bool BasinKvHostArena::publish_key(uint64_t key, long long h, uint64_t expected_gen) {
    if (!on_ || !dedup_ || !valid(h)) return false;
    if (slot_gen_[(size_t) h] != expected_gen) return false;      // the slot was repurposed under us
    if (has_key_[(size_t) h]) return key_[(size_t) h] == key;     // already published: idempotent
    auto it = by_key_.find(key);
    if (it != by_key_.end() && it->second != h) return false;     // another slot owns it: ours stays unshared
    by_key_[key] = h;
    key_[(size_t) h] = key;
    has_key_[(size_t) h] = 1;
    return true;
}

bool BasinKvHostArena::add_ref(long long h, uint64_t expected_gen) {
    if (!on_ || !dedup_ || h < 0 || h >= max_pages_ || held_[(size_t) h] == 0) return false;
    if (slot_gen_[(size_t) h] != expected_gen) return false;      // §358(b): never a stale incarnation
    if (refs_[(size_t) h] == 0) { lru_erase(h); ++census_.in_use; }
    ++refs_[(size_t) h];
    census_.peak_host_bytes = std::max(census_.peak_host_bytes, census_.in_use * bytes_per_page_);
    return true;
}

bool BasinKvHostArena::lookup_and_pin(uint64_t key, long long& out_h, uint64_t& out_gen) {
    out_h = -1; out_gen = 0;
    if (!on_ || !dedup_) return false;
    auto it = by_key_.find(key);
    if (it == by_key_.end()) return false;
    const long long h = it->second;
    if (!add_ref(h, slot_gen_[(size_t) h])) return false;
    out_h = h; out_gen = slot_gen_[(size_t) h];
    ++census_.hits;
    return true;
}

// ---------------------------------------------------------------- M9-B B3 (HG_M9B_BASIN_HYBRID_RESTORE)
// The StateIO tier's packed block is the five components laid out back to back at the geometry's comp_stride
// offsets, in KvComp order - the same order process_job's D2H loop writes and restore_pages' H2D loop reads
// (state_io_service.cpp:857).  A spilled page is already host-resident, so both directions here are memcpys:
// the hybrid spill costs ZERO device->host bytes, and a hybrid restore costs zero on its host half.
bool BasinKvHostArena::pack_layer_page(long long h, uint64_t expected_gen, int layer, uint8_t* dst) const {
    if (!on_ || !dst || h < 0 || h >= max_pages_) return false;
    if (layer < 0 || layer >= geo_.n_qsa_layers) return false;
    if (held_[(size_t) h] == 0) return false;                  // not a slot at all
    if (dedup_ && (refs_[(size_t) h] == 0 || slot_gen_[(size_t) h] != expected_gen)) return false;
    int64_t off = 0;
    for (int c = 0; c < kCompCount; ++c) {
        if (!geo_.comp_active(c)) continue;
        const uint8_t* src = host_ + offset(layer, (KvComp) c) + (size_t) h * geo_.comp_stride[c];
        std::memcpy(dst + off, src, (size_t) geo_.comp_stride[c]);
        off += geo_.comp_stride[c];
    }
    return true;
}

bool BasinKvHostArena::populate_layer_page(long long h, int layer, const uint8_t* src) {
    if (!on_ || !src || h < 0 || h >= max_pages_ || held_[(size_t) h] == 0) return false;
    if (layer < 0 || layer >= geo_.n_qsa_layers) return false;
    if (dedup_ && refs_[(size_t) h] == 0) return false;        // fill a slot somebody is actually holding
    int64_t off = 0;
    for (int c = 0; c < kCompCount; ++c) {
        if (!geo_.comp_active(c)) continue;
        uint8_t* dst = host_ + offset(layer, (KvComp) c) + (size_t) h * geo_.comp_stride[c];
        std::memcpy(dst, src + off, (size_t) geo_.comp_stride[c]);
        off += geo_.comp_stride[c];
    }
    if (moments_enabled() && ensure_moment_mapped(h, layer)) {
        int64_t comp_off[4] = {};
        int64_t run = 0;
        for (int c = 0; c < 4; ++c) {
            comp_off[c] = run;
            if (geo_.comp_active(c)) run += geo_.comp_stride[c];
        }
        int kv_mode = 1;
        switch (geo_.kv_format) {
            case KvFormat::kInt8: kv_mode = 1; break;
            case KvFormat::kK8V4: kv_mode = 5; break;
            case KvFormat::kQ4:   kv_mode = 4; break;
            default:              kv_mode = 1; break;
        }
        std::vector<strata::kernels::QsaHeadMoment> host_mom((size_t) moment_n_head_kv_);
        strata::kernels::qsa_compute_page_moment_cpu(
            src, comp_off, kv_mode, geo_.page_tokens, geo_.native_granule,
            moment_n_head_kv_, host_mom.data());
        if (cudaMemcpy(moment_addr(h, layer), host_mom.data(), (size_t) moment_page_bytes_,
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
        }
    }
    // §385 GRAPH-POSTURE CATCH: this page is host-resident without ever having been copied out of VRAM, and
    // the hook arms the HOST=true decode instantiation on ever_spilled().  Arm it here, at the first fill.
    populated_ = true;
    return true;
}

int64_t BasinKvHostArena::offset(int layer, KvComp comp) const {
    return off_[(size_t) layer * kCompCount + (size_t) comp];
}

void* BasinKvHostArena::dev_base(int layer, KvComp comp) const {
    if (!on_ || layer < 0 || layer >= (int64_t) geo_.n_qsa_layers || !geo_.comp_active(comp)) return nullptr;
    return dev_ + offset(layer, comp);
}

void* BasinKvHostArena::host_base(int layer, KvComp comp) const {
    if (!on_ || layer < 0 || layer >= (int64_t) geo_.n_qsa_layers || !geo_.comp_active(comp)) return nullptr;
    return host_ + offset(layer, comp);
}

// v0.4.0 M13-C: the copy itself, queued and not waited for.  Everything the shipped call did is here except
// the retire wait, which moved to the wrapper below; the census is counted exactly once, in this body.
bool BasinKvHostArena::copy_page_from_kv_async(PagedKvPool& kv, const int32_t* pages, long long h, void* s,
                                               std::string& err) {
    if (!on_ || !valid(h)) { err = "basinkv: the host slot is not held"; return false; }
    cudaStream_t st = (cudaStream_t) s;
    int64_t bytes = 0;
    for (int64_t l = 0; l < geo_.n_qsa_layers; ++l) {
        const PageId pg = pages[(size_t) l];
        if (pg == kNoPage) continue;               // already host-resident or never mapped: nothing to copy
        if (!kv.is_mapped(pg)) { err = "basinkv: a spilled page's VRAM slot is not mapped"; return false; }
        for (int c = 0; c < kCompCount; ++c) {
            if (!geo_.comp_active(c)) continue;
            const void* src = kv.comp_addr(pg, c);
            if (!src) { err = "basinkv: a component address is null"; return false; }
            uint8_t* dst = host_ + offset((int) l, (KvComp) c) + h * geo_.comp_stride[c];
            if (cudaMemcpyAsync(dst, src, (size_t) geo_.comp_stride[c], cudaMemcpyDeviceToHost, st) !=
                cudaSuccess) {
                cudaGetLastError();
                err = "basinkv: a device->host page copy failed";
                return false;
            }
            bytes += geo_.comp_stride[c];
        }
        if (moments_enabled() && kv.moments_enabled()) {
            const strata::kernels::QsaHeadMoment* src_mom = kv.moment_addr(pg);
            if (src_mom && ensure_moment_mapped(h, (int) l)) {
                if (cudaMemcpyAsync(moment_addr(h, (int) l), src_mom, (size_t) moment_page_bytes_,
                                    cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                    cudaGetLastError();
                }
            }
        }
    }
    census_.bytes_d2h += bytes;
    census_.pages_spilled++;
    return true;
}

// The shipped call: the M13-C copy plus the wait the lifetime law demands.  The copies are issued on the lane
// that wrote the page, and this call does not return true until they retire, so a slot the pool recycles the
// next moment cannot be read mid-transfer.  Zero behaviour change for every existing caller: the error
// strings, the census and the refusal order are the shipped ones.
bool BasinKvHostArena::copy_page_from_kv(PagedKvPool& kv, const int32_t* pages, long long h, void* s,
                                         std::string& err) {
    if (!copy_page_from_kv_async(kv, pages, h, s, err)) return false;
    cudaStream_t st = (cudaStream_t) s;
    // The census already counts the issued copies (M13-C counts them where they are issued, once).  A retire
    // failure is a device fault on a copy that was already queued, so the census keeps the page: no existing
    // caller or unit test reaches this arm - every shipped refusal happens before a copy is issued.
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        err = "basinkv: the page copy did not retire";
        return false;
    }
    return true;
}

void BasinKvHostArena::note_stream_spilled() { ++census_.streams_spilled; }

void BasinKvHostArena::note_kv_chunks(int64_t kv_chunks, int64_t chunk_bytes) {
    census_.chunk_bytes = chunk_bytes;
    if (kv_chunks > census_.peak_kv_chunks) census_.peak_kv_chunks = kv_chunks;
}

bool BasinKvHostArena::enable_moments(VramPool& pool, int64_t n_head_kv, std::string& err) {
    if (!on_) {
        err = "basinkv: arena is not open";
        return false;
    }
    if (n_head_kv <= 0) {
        err = "basinkv: n_head_kv must be positive";
        return false;
    }
    if (moments_enabled()) {
        if (moment_pool_ == &pool && moment_n_head_kv_ == n_head_kv) return true;
        err = "basinkv: moments already enabled with a different pool or n_head_kv";
        return false;
    }
    const uint64_t G = VramPool::granularity();
    if (G == 0) {
        err = "basinkv: CUDA VMM is unavailable for shadow moments";
        return false;
    }
    const int64_t page_bytes = n_head_kv * (int64_t) sizeof(strata::kernels::QsaHeadMoment);
    const uint64_t raw_va =
        (uint64_t) max_pages_ * (uint64_t) geo_.n_qsa_layers * (uint64_t) page_bytes;
    const uint64_t total_va = ((raw_va + G - 1) / G) * G;
    auto r = std::make_unique<strata::core::VmmRange>();
    if (!r->reserve(total_va)) {
        err = "basinkv: failed to reserve shadow moment virtual address space";
        return false;
    }
    moment_pool_ = &pool;
    moment_range_ = std::move(r);
    moment_n_head_kv_ = n_head_kv;
    moment_page_bytes_ = page_bytes;
    moment_chunks_ = (int64_t) (total_va / G);
    moment_chunk_mapped_.assign((size_t) moment_chunks_, 0);
    err.clear();
    return true;
}

const strata::kernels::QsaHeadMoment* BasinKvHostArena::moments_base() const {
    if (!moment_range_) return nullptr;
    return reinterpret_cast<const strata::kernels::QsaHeadMoment*>(moment_range_->base());
}

strata::kernels::QsaHeadMoment* BasinKvHostArena::moment_addr(long long h, int layer) const {
    if (!moments_enabled() || h < 0 || h >= max_pages_ || layer < 0 || layer >= geo_.n_qsa_layers) {
        return nullptr;
    }
    auto* base = reinterpret_cast<strata::kernels::QsaHeadMoment*>(moment_range_->base());
    return base + ((int64_t) h * geo_.n_qsa_layers + (int64_t) layer) * moment_n_head_kv_;
}

bool BasinKvHostArena::ensure_moment_mapped(long long h, int layer) {
    if (!on_ || !moments_enabled() || !moment_pool_ || h < 0 || h >= max_pages_ ||
        layer < 0 || layer >= geo_.n_qsa_layers) {
        return false;
    }
    const int64_t G = (int64_t) VramPool::granularity();
    if (G <= 0) return false;
    const int64_t off = ((int64_t) h * geo_.n_qsa_layers + (int64_t) layer) * moment_page_bytes_;
    const int64_t c0 = off / G;
    const int64_t c1 = (off + moment_page_bytes_ - 1) / G;
    if (c0 < 0 || c1 >= moment_chunks_) return false;
    std::vector<int64_t> mapped_now;
    for (int64_t c = c0; c <= c1; ++c) {
        if (moment_chunk_mapped_[(size_t) c]) continue;
        if (!moment_pool_->probe(1, Consumer::Kv) ||
            !moment_pool_->map_range(*moment_range_, c, c + 1, Consumer::Kv)) {
            for (int64_t mc : mapped_now) {
                moment_pool_->unmap(*moment_range_, mc, Consumer::Kv);
                moment_chunk_mapped_[(size_t) mc] = 0;
            }
            return false;
        }
        if (!moment_pool_->zero_mapped(*moment_range_, c, c + 1)) {
            moment_pool_->unmap(*moment_range_, c, Consumer::Kv);
            for (int64_t mc : mapped_now) {
                moment_pool_->unmap(*moment_range_, mc, Consumer::Kv);
                moment_chunk_mapped_[(size_t) mc] = 0;
            }
            return false;
        }
        moment_chunk_mapped_[(size_t) c] = 1;
        mapped_now.push_back(c);
    }
    if (!mapped_now.empty()) cudaStreamSynchronize((cudaStream_t) 0);
    return true;
}

int64_t BasinKvHostArena::moments_chunks_held() const {
    int64_t n = 0;
    for (uint8_t m : moment_chunk_mapped_) n += m != 0;
    return n;
}

}  // namespace hydragen
