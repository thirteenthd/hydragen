// §353 M2-B "BasinKV": the host-side half of the active-stream KV spill.  See basin_kv.hpp for the encoding
// law, the gate law and the lifetime law; this file is only the arena, the copy and the census.
#include "hydragen/basin_kv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace hydragen {

namespace {
constexpr int64_t MiB = 1024ll * 1024ll;
}

bool BasinKvHostArena::open(const KvPageGeometry& geo, int64_t budget_bytes, std::string& err) {
    close();
    census_ = Census{};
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
    on_ = true;
    census_.on = true;
    census_.host_budget_bytes = budget_bytes;
    census_.max_pages = max_pages_;
    err.clear();
    return true;
}

int64_t BasinKvHostArena::close() {
    const int64_t leaks = (int64_t) (max_pages_ - (int64_t) free_.size());
    if (host_) cudaFreeHost(host_);
    host_ = nullptr;
    dev_ = nullptr;
    free_.clear();
    held_.clear();
    off_.clear();
    on_ = false;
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
    census_.in_use++;
    census_.peak_host_bytes = std::max(census_.peak_host_bytes, census_.in_use * bytes_per_page_);
    return h;
}

void BasinKvHostArena::release(long long h) {
    if (!on_ || h < 0 || h >= max_pages_ || held_[(size_t) h] == 0) return;
    held_[(size_t) h] = 0;
    free_.push_back(h);
    --census_.in_use;
}

int64_t BasinKvHostArena::offset(int layer, KvComp comp) const {
    return off_[(size_t) layer * kCompCount + (size_t) comp];
}

void* BasinKvHostArena::dev_base(int layer, KvComp comp) const {
    if (!on_ || layer < 0 || layer >= (int64_t) geo_.n_qsa_layers) return nullptr;
    return dev_ + offset(layer, comp);
}

bool BasinKvHostArena::copy_page_from_kv(PagedKvPool& kv, const int32_t* pages, long long h, void* s,
                                         std::string& err) {
    if (!on_ || !valid(h)) { err = "basinkv: the host slot is not held"; return false; }
    cudaStream_t st = (cudaStream_t) s;
    int64_t bytes = 0;
    for (int64_t l = 0; l < geo_.n_qsa_layers; ++l) {
        const PageId pg = pages[(size_t) l];
        if (pg == kNoPage) continue;               // already host-resident or never mapped: nothing to copy
        if (!kv.is_mapped(pg)) { err = "basinkv: a spilled page's VRAM slot is not mapped"; return false; }
        for (int c = 0; c < kCompCount; ++c) {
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
    }
    // The lifetime law: the copy is complete before the caller releases the VRAM, so a slot the pool
    // recycles the next moment cannot be read mid-transfer.
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        err = "basinkv: the page copy did not retire";
        return false;
    }
    census_.bytes_d2h += bytes;
    census_.pages_spilled++;
    return true;
}

void BasinKvHostArena::note_stream_spilled() { ++census_.streams_spilled; }

void BasinKvHostArena::note_kv_chunks(int64_t kv_chunks, int64_t chunk_bytes) {
    census_.chunk_bytes = chunk_bytes;
    if (kv_chunks > census_.peak_kv_chunks) census_.peak_kv_chunks = kv_chunks;
}

}  // namespace hydragen
