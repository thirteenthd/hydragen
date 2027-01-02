// engine/src/hydragen/state_io_service.cpp - §352 M2-A StateIOService implementation.  See the header for
// the law.  Everything here is inert when Config::enabled is false: open() allocates nothing, entry points
// return false, the census stays zero.
#include "hydragen/state_io_service.hpp"
#include "hydragen/hg_env.hpp"   // v0.3.4 C3: HG_PARK_PAGECACHE_ISOLATION, the park tier's page-cache knob

#include <sys/stat.h>
#include <sys/types.h>
// M6-Win (§358): MSVC's <sys/stat.h> has no two-arg mkdir and defines S_ISDIR as the mode BIT, not the POSIX test
// macro - which is why file_size below tests st_mode through _stat64.  v0.3.4 C8 took the mkdir/_S_IFMT stand-ins
// out of this file (mkdir_p goes through std::filesystem), and <direct.h> left with _mkdir.
#if defined(__linux__)
// v0.3.4 C3: fileno/fdatasync (<unistd.h>), posix_fadvise and the POSIX_FADV_* constants (<fcntl.h>).  Linux only:
// macOS has neither fdatasync nor posix_fadvise, and the Windows page-cache laws live in FileExpertSource.
#include <fcntl.h>
#include <unistd.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace hydragen {
namespace {

constexpr uint32_t kPageMagic = 0x50534748u;   // 'HGSP'
constexpr uint32_t kCkptMagic = 0x4D434748u;   // 'HGCM'
constexpr uint32_t kTierVersion = 1u;
constexpr int64_t kRingBytes = 32ll * 1024 * 1024;   // the pinned bounce ring, allocated once at open

struct alignas(8) PageFileHdr {
    uint32_t magic = kPageMagic;
    uint32_t version = kTierVersion;
    uint64_t geo_hash = 0;
    uint64_t hash = 0;
    int32_t layer = 0;
    int32_t pad = 0;
    int64_t bytes = 0;
};

struct alignas(8) CkptFileHdr {
    uint32_t magic = kCkptMagic;
    uint32_t version = kTierVersion;
    uint32_t pad = 0;
    uint32_t pad2 = 0;
    uint64_t geo_hash = 0;
    uint64_t key = 0;
    int64_t pos_next = 0;
    int64_t n_keys = 0;        // exact page-key count in the body (n_logical*n_qsa for real spills)
    int64_t n_logical = 0;
    int64_t n_qsa = 0;
    int64_t state_bytes = 0;
};

std::string hex16(uint64_t v) {
    char b[24];
    std::snprintf(b, sizeof b, "%016llx", (unsigned long long) v);
    return std::string(b);
}

bool parse_park_page_filename(const std::filesystem::path& p, int32_t n_qsa,
                              uint64_t& out_hash, int32_t& out_layer) {
    if (n_qsa <= 0) return false;
    const std::string fname = p.filename().string();
    const std::string parent = p.parent_path().filename().string();
    if (fname.size() < 23) return false;
    if (fname.compare(fname.size() - 4, 4, ".bin") != 0) return false;
    if (fname[16] != '_' || fname[17] != 'L') return false;
    uint64_t hash = 0;
    for (size_t i = 0; i < 16; ++i) {
        const char c = fname[i];
        uint64_t nibble = 0;
        if (c >= '0' && c <= '9') nibble = (uint64_t) (c - '0');
        else if (c >= 'a' && c <= 'f') nibble = (uint64_t) (c - 'a' + 10);
        else return false;
        hash = (hash << 4) | nibble;
    }
    if (parent.size() != 2 || parent[0] != fname[0] || parent[1] != fname[1]) return false;
    const std::string layer_str = fname.substr(18, fname.size() - 22);
    if (layer_str.empty()) return false;
    int64_t layer = 0;
    for (char c : layer_str) {
        if (c < '0' || c > '9') return false;
        layer = layer * 10 + (int64_t) (c - '0');
        if (layer >= (int64_t) n_qsa) return false;
    }
    if (std::to_string((int32_t) layer) != layer_str) return false;
    out_hash = hash;
    out_layer = (int32_t) layer;
    return true;
}

bool is_proper_prefix(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
    if (a.empty() || a.size() >= b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(uint64_t)) == 0;
}

void erase_from_deque(std::deque<uint64_t>& dq, uint64_t val) {
    for (auto it = dq.begin(); it != dq.end(); ) {
        if (*it == val) it = dq.erase(it);
        else ++it;
    }
}

// v0.3.4 C8: the whole --park tree is created through std::filesystem, not a hand-rolled '/' split.  The v0.3.3
// mkdir_p walked path[i] == '/' from i = 1 and created every prefix, so a drive-rooted park dir - which is exactly
// what a Windows install hands --park - gave it its first prefix at i = 2: "C:", which MSVC's _stat64 refused and
// then _mkdir refused, and StateIOService::open failed with "cannot create --park tree" and lost the whole disk
// tier.  A backslash path never split at all, so a multi-level one failed at the first missing parent.
// create_directories covers drive roots, mixed separators, UNC paths and a creation that raced another process.
bool mkdir_p(std::string path) {
    if (path.empty()) return false;
    std::error_code ec;
    const std::filesystem::path p(path);
    if (std::filesystem::is_directory(p, ec)) return true;
    ec.clear();
    std::filesystem::create_directories(p, ec);
    if (!ec) return true;
    ec.clear();
    return std::filesystem::is_directory(p, ec);   // somebody else won the race: the directory is there, which is all the caller wanted
}

bool file_size(const std::string& path, int64_t& out) {
#ifdef _WIN32
    struct _stat64 st;
    if (_stat64(path.c_str(), &st) != 0) return false;
#else
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return false;
#endif
    out = (int64_t) st.st_size;
    return true;
}

#if defined(__linux__)
/// v0.3.4 C3: release one park artifact's pages from the OS page cache through this fd - the WRITE path ONLY.  The
/// park tier writes far more than it reads (the measurements this lane was briefed with put its reads at about 2
/// percent of its writes), and an artifact written here was just built from bytes the host pool already holds, so
/// its page-cache copy is a duplicate of RAM with no reader left in the boot.  The read path is deliberately NOT
/// touched: a read artifact is restored INTO HostPagePool, and dropping the cached pages of data that gets read
/// again is the pattern this repo already measured and rejected (ArenaExpertSource::release,
/// core/expert_source.cpp:6544-6549: ~200 major faults a second, +8 ms a window).  POSIX_FADV_DONTNEED only drops
/// CLEAN pages, which is why the caller fdatasync's first: on a still-dirty file the advise is a no-op.
/// HG_PARK_PAGECACHE_ISOLATION is off by default, so the shipped posture never arrives here at all.
void release_park_pages(int fd) {
    if (fd >= 0) (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
}
#endif

/// Write bytes to <path>.tmp then rename() - a torn write can never present as a complete artifact.
bool write_atomic(const std::string& path, const void* hdr, int64_t hdr_bytes,
                  const void* body, int64_t body_bytes, const void* tail, int64_t tail_bytes) {
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    bool ok = std::fwrite(hdr, 1, (size_t) hdr_bytes, f) == (size_t) hdr_bytes;
    if (ok && body_bytes > 0)
        ok = std::fwrite(body, 1, (size_t) body_bytes, f) == (size_t) body_bytes;
    if (ok && tail_bytes > 0)
        ok = std::fwrite(tail, 1, (size_t) tail_bytes, f) == (size_t) tail_bytes;
    if (ok) ok = std::fflush(f) == 0;
#if defined(__linux__)
    // v0.3.4 C3: hand the artifact to the device and let go of its pages (the helper carries the law).  The sync is
    // also what makes the rename carry a COMPLETE artifact: today a power loss can land the new name ahead of the
    // bytes.  A failed sync is NOT a write failure - the file is whole for every reader this process sees, and the
    // artifact's own magic/version/geo-hash/checksum law is what rejects a torn one (read_page_file /
    // read_manifest) - it only skips the release, so nothing here can fail a spill that v0.3.3 accepted.
    if (ok && hg_park_pagecache_isolation()) {
        const int fd = ::fileno(f);
        if (fd >= 0 && ::fdatasync(fd) == 0) release_park_pages(fd);
    }
#endif
    if (ok) ok = std::fclose(f) == 0; else std::fclose(f);
    if (!ok) { std::remove(tmp.c_str()); return false; }
    // v0.3.4 C8: REPLACE the target.  std::rename is MoveFileExW with MOVEFILE_REPLACE_EXISTING on Windows and
    // ::rename on POSIX, so an artifact the header/size validation above already refused is overwritten atomically
    // instead of refusing the spill: on Windows v0.3.3 the rename failed on the name that already existed, and a
    // stale or corrupt .bin could never be repaired.  The .tmp -> final step is still atomic on both platforms.
    std::error_code ec;
    std::filesystem::rename(std::filesystem::path(tmp), std::filesystem::path(path), ec);
    if (ec) { std::remove(tmp.c_str()); return false; }
    return true;
}

}  // namespace

uint64_t StateIOService::fnv64(const void* p, int64_t n, uint64_t h) {
    const uint8_t* b = (const uint8_t*) p;
    for (int64_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

uint64_t StateIOService::geometry_hash(const KvPageGeometry& g) {
    uint64_t h = 1469598103934665603ULL;
    const int32_t scalars[] = { (int32_t) g.page_tokens, (int32_t) g.n_qsa_layers };   // M6-Win: explicit (int32_t) - both are small geometry dims; the hashed bytes are unchanged (MSVC C4838/C4244, GCC -Wnarrowing)
    h = fnv64(scalars, sizeof scalars, h);
    h = fnv64(g.comp_stride, sizeof g.comp_stride, h);
    h = fnv64(g.comp_ppc, sizeof g.comp_ppc, h);
    return h;
}

// ------------------------------------------------------------------ HostPagePool

bool HostPagePool::open(const KvPageGeometry& geo, int64_t budget_bytes, std::string& err) {
    if (open_) { err = "HostPagePool already open"; return false; }
    if (budget_bytes <= 0) { err = "host budget must be positive"; return false; }
    int64_t packed = 0;
    for (int c = 0; c < kCompCount; ++c) packed += geo.comp_stride[c];
    if (packed <= 0) { err = "degenerate page geometry"; return false; }
    geo_ = geo;
    packed_bytes_ = packed;
    budget_ = budget_bytes;
    held_ = 0;
    open_ = true;
    return true;
}

void HostPagePool::close() {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t leaked = 0;
    for (auto& kv : pages_) {
        if (kv.second.data) ++leaked;
        std::free(kv.second.data);
    }
    pages_.clear();
    lru_.clear();
    held_ = 0;
    open_ = false;
    (void) leaked;   // counted by the service's census via bytes_held()/pages() before close
}

bool HostPagePool::has_page(const Hash64PageKey& k) const {
    std::lock_guard<std::mutex> lk(mu_);
    return pages_.find(k) != pages_.end();
}

void HostPagePool::put_page(const Hash64PageKey& k, uint8_t* packed, bool& deduped,
                            std::vector<EvictedPage>* evicted) {
    deduped = false;
    if (!packed) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (!open_) { std::free(packed); return; }
    if (pages_.find(k) != pages_.end()) {            // the inline dedup law, host side
        std::free(packed);
        ++dedups_;
        deduped = true;
        return;
    }
    if (packed_bytes_ > budget_) {                   // cannot ever fit: do not hold it
        if (evicted) evicted->push_back(EvictedPage{k, packed});
        else std::free(packed);
        return;
    }
    pages_.emplace(k, Entry{ packed, ++seq_, 0 });
    lru_.push_back(k);
    held_ += packed_bytes_;
    evict_to_budget_locked(evicted);
}

std::vector<Hash64PageKey> HostPagePool::keys_snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<Hash64PageKey> out;
    out.reserve(pages_.size());
    for (const Hash64PageKey& k : lru_) {
        if (pages_.find(k) != pages_.end()) out.push_back(k);
    }
    return out;
}

bool HostPagePool::copy_out(const Hash64PageKey& k, uint8_t* dst) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = pages_.find(k);
    if (it == pages_.end()) return false;
    std::memcpy(dst, it->second.data, (size_t) packed_bytes_);
    it->second.seq = ++seq_;                          // LRU touch
    return true;
}

bool HostPagePool::hold_page(const Hash64PageKey& k, Held& h) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = pages_.find(k);
    if (it == pages_.end()) return false;
    it->second.seq = ++seq_;                          // LRU touch
    ++guards_;
    h.pool_ = this;
    h.key_ = k;
    h.data = it->second.data;                         // the pinned-for-read pointer
    return true;
}

void HostPagePool::set_budget_bytes(int64_t new_budget_bytes, std::vector<EvictedPage>* evicted) {
    std::vector<EvictedPage> local_evicted;
    EvictCallback cb = nullptr;
    void* ctx = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        budget_ = std::max<int64_t>(0, new_budget_bytes);
        if (!open_) return;
        if (evicted) {
            evict_to_budget_locked(evicted);
            return;
        }
        cb = evict_cb_;
        ctx = evict_ctx_;
        evict_to_budget_locked(&local_evicted);
    }
    if (!local_evicted.empty()) {
        if (cb) cb(ctx, local_evicted);
        else for (auto& e : local_evicted) std::free(e.data);
    }
}

void HostPagePool::release_held(const Hash64PageKey& k) {
    (void) k;   // M6-Win: the key is not needed to balance the guard count (MSVC C4100)
    std::vector<EvictedPage> evicted;
    EvictCallback cb = nullptr;
    void* ctx = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (guards_ > 0) --guards_;
        cb = evict_cb_;
        ctx = evict_ctx_;
        evict_to_budget_locked(cb ? &evicted : nullptr);
    }
    if (!evicted.empty()) {
        if (cb) cb(ctx, evicted);
        else for (auto& e : evicted) std::free(e.data);
    }
}

bool HostPagePool::pin_page(const Hash64PageKey& k) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = pages_.find(k);
    if (it == pages_.end()) return false;
    ++it->second.pin_count;
    return true;
}

void HostPagePool::pin_pages(const std::vector<Hash64PageKey>& keys) {
    if (keys.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (const Hash64PageKey& k : keys) {
        auto it = pages_.find(k);
        if (it != pages_.end()) ++it->second.pin_count;
    }
}

void HostPagePool::unpin_pages(const std::vector<Hash64PageKey>& keys) {
    if (keys.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (const Hash64PageKey& k : keys) {
        auto it = pages_.find(k);
        if (it != pages_.end() && it->second.pin_count > 0) --it->second.pin_count;
    }
}

int64_t HostPagePool::unpinned_bytes_held() const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t unpinned = 0;
    for (const auto& kv : pages_) {
        if (kv.second.pin_count <= 0) unpinned += packed_bytes_;
    }
    return unpinned;
}

void HostPagePool::evict_to_budget_locked(std::vector<EvictedPage>* out) {
    while (held_ > budget_ && guards_ == 0) {
        // True LRU: the victim is the held unpinned entry with the OLDEST touch (seq), not the oldest
        // insertion - copy_out/hold_page move a block to the back of the eviction order without re-queueing it.
        // Never evict a page with pin_count > 0 out from under a live RamManifest.
        auto victim = lru_.end();
        uint64_t best = ~0ull;
        bool freed = false;
        for (auto it = lru_.begin(); it != lru_.end(); ++it) {
            auto e = pages_.find(*it);
            if (e == pages_.end()) { lru_.erase(it); freed = true; break; }   // stale queue entry
            if (e->second.pin_count > 0) continue;
            if (e->second.seq < best) { best = e->second.seq; victim = it; }
        }
        if (victim == lru_.end()) { if (!freed) break; continue; }
        auto e = pages_.find(*victim);
        if (out) out->push_back(EvictedPage{*victim, e->second.data});
        else std::free(e->second.data);
        held_ -= packed_bytes_;
        pages_.erase(e);
        lru_.erase(victim);
        ++evictions_;
    }
}

int64_t HostPagePool::pages() const {
    std::lock_guard<std::mutex> lk(mu_);
    return (int64_t) pages_.size();
}

int64_t HostPagePool::bytes_held() const {
    std::lock_guard<std::mutex> lk(mu_);
    return held_;
}

// ------------------------------------------------------------------ StateIOService

bool StateIOService::open(const KvPageGeometry& geo, const Config& cfg, std::string& err) {
    if (open_) { err = "StateIOService already open"; return false; }
    cfg_ = cfg;
    census_ = Census{};
    disk_on_ = false;
    stop_ = false;
    live_host_budget_bytes_.store(cfg_.host_budget_bytes, std::memory_order_relaxed);
    elastic_probe_seen_ = false;
    if (!cfg_.enabled) return true;                  // inert: 0 B, no stream, no thread
    geo_ = geo;
    geo_hash_ = geometry_hash(geo);
    if (cfg_.schedule_seed != 0ull) geo_hash_ = fnv64(&cfg_.schedule_seed, (int64_t) sizeof(cfg_.schedule_seed), geo_hash_);
    n_qsa_ = geo.n_qsa_layers > 0 ? geo.n_qsa_layers : 0;
    if (n_qsa_ <= 0) { err = "StateIOService: geometry has no QSA layers"; return false; }
    if (!host_.open(geo, cfg_.host_budget_bytes, err)) return false;
    if (cudaStreamCreateWithFlags(&io_stream_, cudaStreamNonBlocking) != cudaSuccess) {
        io_stream_ = nullptr;
        err = "StateIOService: io stream create failed";
        host_.close();
        return false;
    }
    if (cudaHostAlloc((void**) &ring_, (size_t) kRingBytes, cudaHostAllocDefault) != cudaSuccess) {
        ring_ = nullptr;
        err = "StateIOService: bounce ring alloc failed";
        cudaStreamDestroy(io_stream_);
        io_stream_ = nullptr;
        host_.close();
        return false;
    }
    ring_bytes_ = kRingBytes;
    if (!cfg_.park_dir.empty()) {
        if (!mkdir_p(cfg_.park_dir) || !mkdir_p(cfg_.park_dir + "/pages") ||
            !mkdir_p(cfg_.park_dir + "/ckpt")) {
            err = "StateIOService: cannot create --park tree under " + cfg_.park_dir;
            cudaFreeHost(ring_); ring_ = nullptr;
            cudaStreamDestroy(io_stream_); io_stream_ = nullptr;
            host_.close();
            return false;
        }
        disk_on_ = true;
        index_park_dir();
        if (!cfg_.write_through) host_.set_evict_callback(&StateIOService::on_host_evict, this);
    }
    worker_ = std::thread([this] { worker_main(); });
    open_ = true;
    return true;
}

int64_t StateIOService::ram_conversations_held() const {
    if (!open_ || !cfg_.enabled) return 0;
    std::lock_guard<std::mutex> lk(manifest_mu_);
    int64_t count = 0;
    for (const auto& kv : manifests_) {
        bool is_ancestor = false;
        for (const auto& other : manifests_) {
            if (other.first == kv.first) continue;
            if (is_proper_prefix(kv.second.page_keys, other.second.page_keys)) {
                is_ancestor = true;
                break;
            }
        }
        if (!is_ancestor) ++count;
    }
    return count;
}

std::vector<Hash64PageKey> StateIOService::unique_ckpt_pages(const std::vector<uint64_t>& page_keys) const {
    std::vector<Hash64PageKey> out;
    if (n_qsa_ <= 0 || page_keys.empty()) return out;
    std::unordered_set<Hash64PageKey, Hash64PageKeyHash> seen;
    seen.reserve(page_keys.size());
    out.reserve(page_keys.size());
    for (size_t i = 0; i < page_keys.size(); ++i) {
        const Hash64PageKey pk{ page_keys[i], (int32_t) (i % (size_t) n_qsa_) };
        if (seen.insert(pk).second) out.push_back(pk);
    }
    return out;
}

void StateIOService::index_park_dir() {
    if (!disk_on_ || cfg_.park_dir.empty()) return;
    namespace fs = std::filesystem;
    std::error_code ec;
    const int64_t packed = host_.packed_bytes();
    const int64_t expected_page_sz = (int64_t) sizeof(PageFileHdr) + packed + (int64_t) sizeof(uint64_t);

    struct DiskPageRec { fs::file_time_type mtime; Hash64PageKey key; int64_t sz; fs::path path; };
    struct DiskCkptRec {
        fs::file_time_type mtime;
        uint64_t key;
        int64_t sz;
        std::vector<uint64_t> page_keys;
        std::vector<Hash64PageKey> uniq_pages;
    };
    std::vector<DiskPageRec> found_pages;
    std::vector<DiskCkptRec> found_ckpts;
    std::unordered_set<Hash64PageKey, Hash64PageKeyHash> valid_page_keys;
    std::vector<fs::path> sweep_tmp;
    std::vector<fs::path> sweep_bad_pages;
    std::vector<fs::path> sweep_bad_ckpts;

    const fs::path pages_root = fs::path(cfg_.park_dir) / "pages";
    ec.clear();
    if (fs::exists(pages_root, ec)) {
        ec.clear();
        for (auto it = fs::recursive_directory_iterator(pages_root, ec);
             !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
            std::error_code fec;
            if (!it->is_regular_file(fec) || fec) continue;
            const fs::path p = it->path();
            const std::string ext = p.extension().string();
            if (ext == ".tmp") { sweep_tmp.push_back(p); continue; }
            if (ext != ".bin") continue;
            const int64_t sz = (int64_t) it->file_size(fec);
            uint64_t hash = 0;
            int32_t layer = 0;
            const bool valid = (!fec && sz == expected_page_sz &&
                                parse_park_page_filename(p, n_qsa_, hash, layer));
            if (!valid) {
                sweep_bad_pages.push_back(p);
                continue;
            }
            fec.clear();
            const auto mt = it->last_write_time(fec);
            const Hash64PageKey k{hash, layer};
            if (valid_page_keys.insert(k).second) {
                found_pages.push_back({mt, k, sz, p});
            }
        }
    }

    const fs::path ckpt_root = fs::path(cfg_.park_dir) / "ckpt";
    ec.clear();
    if (fs::exists(ckpt_root, ec)) {
        ec.clear();
        for (auto it = fs::directory_iterator(ckpt_root, ec);
             !ec && it != fs::directory_iterator(); it.increment(ec)) {
            std::error_code fec;
            if (!it->is_regular_file(fec) || fec) continue;
            const fs::path p = it->path();
            const std::string ext = p.extension().string();
            if (ext == ".tmp") { sweep_tmp.push_back(p); continue; }
            if (ext != ".bin") continue;
            const int64_t sz = (int64_t) it->file_size(fec);
            bool valid = (!fec && sz > (int64_t) (sizeof(CkptFileHdr) + sizeof(uint64_t)));
            CkptFileHdr h{};
            std::vector<uint64_t> page_keys;
            if (valid) {
                FILE* f = std::fopen(p.string().c_str(), "rb");
                if (!f) {
                    valid = false;
                } else {
                    valid = (std::fread(&h, 1, sizeof h, f) == sizeof h);
                    if (valid) {
                        valid = (h.magic == kCkptMagic && h.version == kTierVersion &&
                                 h.geo_hash == geo_hash_ && h.n_qsa == n_qsa_ &&
                                 h.n_keys > 0 && h.n_keys <= (1ll << 24) &&
                                 h.n_logical >= 0 && h.state_bytes >= 0);
                    }
                    if (valid) {
                        const int64_t want_sz = (int64_t) sizeof(CkptFileHdr) + h.n_keys * 8 +
                                                h.state_bytes + (int64_t) sizeof(uint64_t);
                        valid = (sz == want_sz);
                    }
                    if (valid) {
                        page_keys.resize((size_t) h.n_keys);
                        valid = (std::fread(page_keys.data(), 1, (size_t) h.n_keys * 8, f) ==
                                 (size_t) h.n_keys * 8);
                    }
                    std::fclose(f);
                }
            }
            std::vector<Hash64PageKey> uniq_pages;
            if (valid) {
                uniq_pages = unique_ckpt_pages(page_keys);
                for (const auto& pk : uniq_pages) {
                    if (!valid_page_keys.count(pk)) {
                        valid = false;
                        break;
                    }
                }
            }
            if (valid && !uniq_pages.empty()) {
                const Hash64PageKey& probe = uniq_pages.front();
                const std::string probe_path = page_file_path(probe.hash, probe.layer);
                PageFileHdr ph{};
                FILE* pf = std::fopen(probe_path.c_str(), "rb");
                if (!pf) {
                    valid = false;
                } else {
                    valid = (std::fread(&ph, 1, sizeof ph, pf) == sizeof ph);
                    std::fclose(pf);
                }
                if (valid) {
                    valid = (ph.magic == kPageMagic && ph.version == kTierVersion &&
                             ph.geo_hash == geo_hash_ && ph.hash == probe.hash &&
                             ph.layer == probe.layer && ph.bytes == packed);
                }
            }
            if (!valid) {
                sweep_bad_ckpts.push_back(p);
                continue;
            }
            fec.clear();
            const auto mt = it->last_write_time(fec);
            found_ckpts.push_back({mt, h.key, sz, std::move(page_keys), std::move(uniq_pages)});
        }
    }

    for (const auto& p : sweep_tmp) {
        std::error_code rec;
        fs::remove(p, rec);
    }
    for (const auto& p : sweep_bad_pages) {
        std::error_code rec;
        fs::remove(p, rec);
        ++census_.swept_disk;
    }
    for (const auto& p : sweep_bad_ckpts) {
        std::error_code rec;
        fs::remove(p, rec);
        ++census_.swept_disk;
    }

    std::sort(found_pages.begin(), found_pages.end(),
              [](const DiskPageRec& a, const DiskPageRec& b) { return a.mtime < b.mtime; });
    std::sort(found_ckpts.begin(), found_ckpts.end(),
              [](const DiskCkptRec& a, const DiskCkptRec& b) { return a.mtime < b.mtime; });

    std::lock_guard<std::mutex> lk(disk_mu_);
    for (const auto& r : found_pages) {
        if (disk_pages_.insert(r.key).second) {
            disk_page_bytes_[r.key] = r.sz;
            disk_page_seq_[r.key] = ++disk_seq_;
            disk_bytes_held_ += r.sz;
            disk_page_lru_.push_back(r.key);
        }
    }
    for (auto& r : found_ckpts) {
        if (!disk_ckpt_bytes_.count(r.key)) {
            disk_ckpt_bytes_[r.key] = r.sz;
            disk_ckpt_seq_[r.key] = ++disk_seq_;
            disk_bytes_held_ += r.sz;
            disk_ckpt_bytes_total_ += r.sz;
            disk_ckpt_lru_.push_back(r.key);
            for (const auto& pk : r.uniq_pages) ++disk_page_refs_[pk];
            disk_ckpt_page_keys_[r.key] = std::move(r.page_keys);
            disk_ckpt_pages_[r.key] = std::move(r.uniq_pages);
        }
    }

    // Boot orphan page sweep: unlink any page file with zero manifest references.
    bool swept_any_orphan = false;
    for (const auto& r : found_pages) {
        auto rit = disk_page_refs_.find(r.key);
        if (rit == disk_page_refs_.end() || rit->second <= 0) {
            std::error_code rec;
            fs::remove(r.path, rec);
            auto bit = disk_page_bytes_.find(r.key);
            if (bit != disk_page_bytes_.end()) {
                disk_bytes_held_ -= bit->second;
                if (disk_bytes_held_ < 0) disk_bytes_held_ = 0;
                disk_page_bytes_.erase(bit);
            }
            disk_pages_.erase(r.key);
            disk_page_seq_.erase(r.key);
            disk_page_refs_.erase(r.key);
            ++census_.swept_disk;
            swept_any_orphan = true;
        }
    }
    if (swept_any_orphan) {
        std::deque<Hash64PageKey> compacted;
        for (const Hash64PageKey& k : disk_page_lru_) {
            if (disk_pages_.count(k)) compacted.push_back(k);
        }
        disk_page_lru_.swap(compacted);
    }

    disk_enforce_budget_locked();
}

void StateIOService::on_host_evict(void* ctx, std::vector<HostPagePool::EvictedPage>& evicted) {
    if (ctx) static_cast<StateIOService*>(ctx)->flush_evicted_pages(evicted);
}

void StateIOService::flush_evicted_pages(std::vector<HostPagePool::EvictedPage>& evicted) {
    int64_t wrote = 0;
    for (auto& e : evicted) {
        if (e.data) {
            if (disk_on_) {
                const int64_t before = census_.disk_write_bytes;
                if (write_page_file(e.key, e.data) && census_.disk_write_bytes > before) ++wrote;
            }
            std::free(e.data);
            e.data = nullptr;
        }
    }
    evicted.clear();
    if (wrote > 0) ++census_.spills_disk;
}

void StateIOService::flush_ram_to_disk() {
    if (!disk_on_ || cfg_.write_through) return;
    int64_t wrote = 0;
    std::vector<std::pair<uint64_t, RamManifest>> mlist;
    {
        std::lock_guard<std::mutex> lk(manifest_mu_);
        for (uint64_t mk : manifest_lru_) {
            auto it = manifests_.find(mk);
            if (it != manifests_.end()) mlist.emplace_back(mk, it->second);
        }
    }
    for (const auto& kv : mlist) {
        const auto& m = kv.second;
        const int64_t before = census_.disk_write_bytes;
        if (write_manifest_file_internal(kv.first, m.pos_next, m.page_keys,
                                         m.state.empty() ? nullptr : m.state.data(),
                                         (int64_t) m.state.size(),
                                         /*require_pages_on_disk=*/true) &&
            census_.disk_write_bytes > before) {
            ++wrote;
        }
    }
    if (wrote > 0) ++census_.spills_disk;
}

void StateIOService::close() {
    if (!open_) return;
    open_ = false;
    std::fprintf(stderr, "state_io close: stop+join begin\n");
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        stop_ = true;
    }
    q_cv_.notify_all();
    if (worker_.joinable()) worker_.join();           // drains every queued spill
    std::fprintf(stderr, "state_io close: joined\n");
    // M10-A3: graceful shutdown flush for lazy NVMe write-back (worker is joined, single-threaded here).
    if (disk_on_ && !cfg_.write_through) flush_ram_to_disk();
    host_.set_evict_callback(nullptr, nullptr);
    // Anything the worker never saw (a stop raced with a push) is unwound here: claims back, blocks free.
    for (SpillJob& job : queue_) {
        release_job_pins(job, /*disk_locked=*/false);
        for (size_t i = 0; i < job.pages.size(); ++i) {
            if (job.pool) job.pool->release_page(job.pages[i]);
            std::free(job.blocks[i]);
        }
        outstanding_claims_ -= (int64_t) job.pages.size();
        if (job.state_block) {
            if (job.state_pinned) cudaFreeHost(job.state_block); else std::free(job.state_block);
        }
        if (job.ev_fork) cudaEventDestroy(job.ev_fork);
    }
    queue_.clear();
    // §358 (c): claims retired by drained jobs go back HERE - main thread, pool still open (the serve closes
    // the kv pool only after state_io.close()).  Blocks are freed here too: a handed-off block left in the
    // queue after close() has no future reader, and freeing it keeps the census leak law exact.
    {
        std::lock_guard<std::mutex> lk(retire_mu_);
        if (retire_pool_) for (PageId p : retired_pages_) retire_pool_->release_page(p);
        retired_pages_.clear();
        for (const RetiredBlock& b : retired_blocks_) {
            if (b.pinned) cudaFreeHost(b.p); else std::free(b.p);
        }
        retired_blocks_.clear();
    }
    if (ring_) { cudaFreeHost(ring_); ring_ = nullptr; }
    if (io_stream_) { cudaStreamDestroy(io_stream_); io_stream_ = nullptr; }
    host_.close();
    {
        std::lock_guard<std::mutex> lk(manifest_mu_);
        manifests_.clear();
        ram_ckpt_pages_.clear();
        manifest_lru_.clear();
        manifest_bytes_held_ = 0;
        manifest_seq_ = 0;
    }
    {
        std::lock_guard<std::mutex> lk(disk_mu_);
        disk_pages_.clear();
        disk_page_bytes_.clear();
        disk_page_refs_.clear();
        disk_page_seq_.clear();
        disk_ckpt_bytes_.clear();
        disk_ckpt_pages_.clear();
        disk_ckpt_page_keys_.clear();
        disk_ckpt_seq_.clear();
        disk_page_lru_.clear();
        disk_ckpt_lru_.clear();
        disk_bytes_held_ = 0;
        disk_ckpt_bytes_total_ = 0;
        disk_seq_ = 0;
    }
    disk_on_ = false;
    stop_ = false;
    live_host_budget_bytes_.store(0, std::memory_order_relaxed);
    elastic_probe_seen_ = false;
    census_.leaks = outstanding_claims_.load();       // must be 0: every temporary claim went back
    if (census_.leaks < 0) census_.leaks = 0;
}

std::string StateIOService::page_file_path(uint64_t hash, int32_t layer) const {
    const std::string h = hex16(hash);
    return cfg_.park_dir + "/pages/" + h.substr(0, 2) + "/" + h + "_L" + std::to_string(layer) + ".bin";
}

std::string StateIOService::ckpt_file_path(uint64_t key) const {
    return cfg_.park_dir + "/ckpt/" + hex16(key) + ".bin";
}

bool StateIOService::spill_checkpoint(PagedKvPool& kv, cudaStream_t compute_stream,
                                      const std::vector<PageId>& pages, const std::vector<uint64_t>& keys,
                                      int64_t logical_tokens,
                                      char* state_block, int64_t state_bytes, bool state_pinned,
                                      int64_t pos_next,
                                      const std::vector<uint8_t*>& host_blocks) {
    // M9-B B3: `host_blocks` is parallel to `pages` and non-null exactly where pages[i] == kNoPage - the
    // caller packed those bytes out of the BasinKV host arena on the main thread.  THIS function owns them
    // from the first line to the last: every rejection below frees them, so a caller that handed blocks in
    // never frees them and never uses them again, whatever the return value says.
    auto free_hb = [&](const std::vector<uint8_t*>& v) { for (uint8_t* hb : v) std::free(hb); };
    if (!open_ || !cfg_.enabled || !io_stream_ || state_bytes < 0 || (state_bytes > 0 && !state_block)) {
        free_hb(host_blocks); return false;
    }
    const int64_t Q = n_qsa_;
    if (Q <= 0 || (int64_t) pages.size() != (int64_t) keys.size() || keys.empty()) {
        free_hb(host_blocks); return false;
    }
    if ((int64_t) pages.size() % Q != 0) { free_hb(host_blocks); return false; }
    if (logical_tokens < cfg_.park_min_tokens) { free_hb(host_blocks); return false; }   // --park-min-tokens floor
    const int64_t n_logical = (int64_t) pages.size() / Q;
    auto drop_all = [&](SpillJob& j, bool disk_locked = false) {
        release_job_pins(j, disk_locked);
        for (size_t jx = 0; jx < j.pages.size(); ++jx) {
            kv.release_page(j.pages[jx]);
            std::free(j.blocks[jx]);
        }
        for (uint8_t* hb : j.host_blocks) std::free(hb);
        j.host_blocks.clear();
    };

    SpillJob job;
    job.pool = &kv;
    job.ck_key = keys.back();
    job.n_logical = n_logical;
    job.n_qsa = Q;
    job.pos_next = pos_next;
    job.all_keys = keys;
    job.state_block = state_block;                    // ownership transfers on the accepted path
    job.state_bytes = state_bytes;
    job.state_pinned = state_pinned;

    // M9-B fix 3: the caller's contract is that spill_checkpoint owns every host_blocks entry from the first
    // line to the last.  The loop below MOVES entries into the job one at a time, so a mid-loop failure - or a
    // block handed to us for a position that turns out to be VRAM-backed - used to strand the entries the job
    // never adopted, and drop_all only frees what the job took.  rem_hb tracks exactly those: an entry is
    // nulled the moment the job adopts it, and everything still non-null is freed on every way out.
    std::vector<uint8_t*> rem_hb = host_blocks;
    auto free_rest = [&]() {
        for (uint8_t*& p : rem_hb) { if (p) { std::free(p); p = nullptr; } }
    };
    {
        std::lock_guard<std::mutex> lk(disk_mu_);
        for (size_t i = 0; i < pages.size(); ++i) {
            const Hash64PageKey k{ keys[i], (int32_t) (i % (size_t) Q) };
            if (pages[i] == kNoPage) {
                // M9-B B3 + M10-A3: a hole with a main-thread-packed BasinKV block behind it.  Apply the same
                // host/disk dedup skip that VRAM pages enforce below so repeated >24K evictions never re-write
                // already-parked pages to SSD; skipped entries stay in rem_hb and are freed by free_rest().
                if (i < host_blocks.size() && host_blocks[i]) {
                    const bool in_host = host_.pin_page(k);
                    const bool on_disk = disk_on_ && disk_pages_.count(k) != 0;
                    if ((in_host && (!disk_on_ || !cfg_.write_through || on_disk)) ||
                        (!in_host && on_disk)) {
                        if (in_host) job.pinned_host_keys.push_back(k);
                        if (on_disk) {
                            ++disk_page_refs_[k];
                            job.pinned_disk_keys.push_back(k);
                        }
                        ++census_.pages_dedup_host;
                        continue;
                    }
                    if (in_host) host_.unpin_pages({k});
                    job.host_blocks.push_back(host_blocks[i]);
                    job.host_block_keys.push_back(k);
                    rem_hb[i] = nullptr;                       // the job owns it from here
                }
                continue;
            }
            const bool in_host = host_.pin_page(k);
            const bool on_disk = disk_on_ && disk_pages_.count(k) != 0;
            if (in_host && (!disk_on_ || !cfg_.write_through || on_disk)) {
                job.pinned_host_keys.push_back(k);
                if (on_disk) {
                    ++disk_page_refs_[k];
                    job.pinned_disk_keys.push_back(k);
                }
                ++census_.pages_dedup_host; continue;             // already held (in RAM, or both tiers under write-through)
            }
            if (in_host) host_.unpin_pages({k});
            if (on_disk) {
                ++disk_page_refs_[k];
                job.pinned_disk_keys.push_back(k);
                continue;       // already on the disk tier
            }
            if (!kv.claim(pages[i])) continue;                    // not resident/mappable: skip the page
            uint8_t* blk = nullptr;
            const int64_t packed = host_.packed_bytes();
            if (packed <= 0 || (blk = (uint8_t*) std::malloc((size_t) packed)) == nullptr) {
                kv.release_page(pages[i]);
                drop_all(job, /*disk_locked=*/true);
                free_rest();                       // the tail this loop never reached is still ours
                return false;
            }
            job.pages.push_back(pages[i]);
            job.page_keys.push_back(k);
            job.blocks.push_back(blk);
        }
        free_rest();   // a block handed to us for a VRAM-backed position is never consumed: free it here
    }
    if (job.pages.empty()) {
        // Nothing to copy, but the manifest is still worth filing: the boundary's pages are all already
        // held somewhere in the tier.  Take the state block and let the worker file the manifest.
        if (cudaEventCreateWithFlags(&job.ev_fork, cudaEventDisableTiming) != cudaSuccess) {
            drop_all(job); return false;
        }
        if (cudaEventRecord(job.ev_fork, compute_stream) != cudaSuccess) {
            cudaEventDestroy(job.ev_fork); job.ev_fork = nullptr; drop_all(job); return false;
        }
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            if (stop_) { cudaEventDestroy(job.ev_fork); drop_all(job); return false; }
            queue_.push_back(std::move(job));
        }
        q_cv_.notify_one();
        return true;
    }

    if (cudaEventCreateWithFlags(&job.ev_fork, cudaEventDisableTiming) != cudaSuccess) {
        drop_all(job);
        return false;
    }
    if (cudaEventRecord(job.ev_fork, compute_stream) != cudaSuccess) {
        cudaEventDestroy(job.ev_fork); job.ev_fork = nullptr;
        drop_all(job);
        return false;
    }
    outstanding_claims_ += (int64_t) job.pages.size();
    retire_pool_ = job.pool;      // §358 (c): close() reaps any claims still queued when the service stops
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        if (stop_) {
            outstanding_claims_ -= (int64_t) job.pages.size();
            cudaEventDestroy(job.ev_fork);
            drop_all(job);
            return false;
        }
        queue_.push_back(std::move(job));
    }
    q_cv_.notify_one();
    return true;
}

void StateIOService::worker_main() {
    for (;;) {
        SpillJob job;
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            q_cv_.wait(lk, [this] { return stop_ || !queue_.empty(); });
            if (queue_.empty()) {
                if (stop_) return;
                continue;
            }
            job = std::move(queue_.front());
            queue_.pop_front();
            busy_ = true;
        }
        process_job(job);
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            busy_ = false;
        }
        q_cv_.notify_all();
    }
}

bool StateIOService::take_retired(std::vector<PageId>& pages, std::vector<RetiredBlock>& blocks) {
    std::lock_guard<std::mutex> lk(retire_mu_);
    if (retired_pages_.empty() && retired_blocks_.empty()) return false;
    pages.swap(retired_pages_);
    blocks.swap(retired_blocks_);
    return true;
}

void StateIOService::drain() {
    if (!open_ || !cfg_.enabled) return;
    std::unique_lock<std::mutex> lk(q_mu_);
    // Watchdog: a drain that outlives 30 s is a stuck worker, not a slow disk; say so on stderr
    // every 10 s with the queue state, so a hang names itself instead of eating the arm.
    int waited = 0;
    while (!stop_ && (!queue_.empty() || busy_)) {
        if (q_cv_.wait_for(lk, std::chrono::seconds(5),
                           [this] { return stop_ || (queue_.empty() && !busy_); })) break;
        waited += 5;
        if (waited >= 30 && waited % 10 == 0)
            std::fprintf(stderr, "state_io drain-watch: waited_s=%d queue=%zu busy=%d\n",
                         waited, queue_.size(), (int) busy_);
    }
}

void StateIOService::release_job_pins(SpillJob& job, bool disk_locked) {
    if (!job.pinned_host_keys.empty()) {
        host_.unpin_pages(job.pinned_host_keys);
        job.pinned_host_keys.clear();
    }
    if (!job.pinned_disk_keys.empty()) {
        auto dec_locked = [&]() {
            for (const Hash64PageKey& k : job.pinned_disk_keys) {
                auto rit = disk_page_refs_.find(k);
                if (rit != disk_page_refs_.end()) {
                    --rit->second;
                    if (rit->second <= 0) disk_page_refs_.erase(rit);
                }
            }
            job.pinned_disk_keys.clear();
        };
        if (disk_locked) {
            dec_locked();
        } else {
            std::lock_guard<std::mutex> lk(disk_mu_);
            dec_locked();
        }
    }
}

bool StateIOService::process_job(SpillJob& job) {
    PagedKvPool& kv = *job.pool;
    const int64_t packed = host_.packed_bytes();
    const int64_t batch = ring_bytes_ / (packed > 0 ? packed : 1);
    bool io_ok = true;

    if (!job.pages.empty()) {
        if (cudaStreamWaitEvent(io_stream_, job.ev_fork, 0) != cudaSuccess) io_ok = false;
        for (size_t base = 0; base < job.pages.size() && io_ok; base += (size_t) batch) {
            const size_t n = std::min<size_t>((size_t) batch, job.pages.size() - base);
            for (size_t s = 0; s < n; ++s) {
                const PageId p = job.pages[base + s];
                uint8_t* slot = ring_ + (int64_t) s * packed;
                int64_t off = 0;
                for (int c = 0; c < kCompCount; ++c) {
                    if (!geo_.comp_active(c)) continue;
                    const void* src = kv.comp_addr(p, c);
                    if (!src || cudaMemcpyAsync(slot + off, src, (size_t) geo_.comp_stride[c],
                                                cudaMemcpyDeviceToHost, io_stream_) != cudaSuccess) {
                        io_ok = false;
                        break;
                    }
                    census_.bytes_d2h += geo_.comp_stride[c];
                    off += geo_.comp_stride[c];
                }
                if (!io_ok) break;
            }
            cudaEvent_t ev = nullptr;
            if (io_ok && cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) io_ok = false;
            if (io_ok && cudaEventRecord(ev, io_stream_) != cudaSuccess) io_ok = false;
            if (io_ok && cudaEventSynchronize(ev) != cudaSuccess) io_ok = false;
            if (ev) cudaEventDestroy(ev);
            if (!io_ok) break;
            for (size_t s = 0; s < n; ++s) {
                uint8_t* slot = ring_ + (int64_t) s * packed;
                std::memcpy(job.blocks[base + s], slot, (size_t) packed);
            }
        }
    }

    int64_t copied = 0, deduped = 0;
    bool bypassed_to_disk = false;
    if (io_ok) {
        maybe_recalibrate_host_budget();
        const int64_t host_budget = live_host_budget_bytes_.load(std::memory_order_relaxed);
        const int64_t incoming_bytes = (int64_t) (job.blocks.size() + job.host_blocks.size()) * packed;
        if (should_bypass_ram_for_new_spill(job.ck_key, job.all_keys, incoming_bytes,
                                            job.state_bytes, host_budget)) {
            bypassed_to_disk = true;
            for (size_t i = 0; i < job.blocks.size(); ++i) {
                if (job.blocks[i]) {
                    write_page_file_internal(job.page_keys[i], job.blocks[i], /*enforce_budget=*/false);
                    std::free(job.blocks[i]);
                    job.blocks[i] = nullptr;
                }
            }
            for (size_t i = 0; i < job.host_blocks.size(); ++i) {
                if (job.host_blocks[i]) {
                    write_page_file_internal(job.host_block_keys[i], job.host_blocks[i], /*enforce_budget=*/false);
                    std::free(job.host_blocks[i]);
                    job.host_blocks[i] = nullptr;
                }
            }
            outstanding_claims_ -= (int64_t) job.pages.size();
            const int64_t before = census_.disk_write_bytes;
            if (write_manifest_file_internal(job.ck_key, job.pos_next, job.all_keys,
                                             (const uint8_t*) job.state_block, job.state_bytes,
                                             /*require_pages_on_disk=*/true) &&
                census_.disk_write_bytes > before) {
                ++census_.spills_disk;
            }
        } else {
        if (host_budget > 0 && incoming_bytes > 0) {
            evict_oldest_ram_manifest_for_space(/*protect_key=*/0, incoming_bytes);
        }
        std::vector<HostPagePool::EvictedPage> evicted;
        const bool lazy_disk = disk_on_ && !cfg_.write_through;
        for (size_t i = 0; i < job.blocks.size(); ++i) {
            bool d = false;
            host_.put_page(job.page_keys[i], job.blocks[i], d, lazy_disk ? &evicted : nullptr);   // transfers the block
            if (d) ++deduped; else ++copied;
            job.blocks[i] = nullptr;
        }
        // M9-B B3 (HG_M9B_BASIN_HYBRID_RESTORE): pages whose bytes the main thread packed straight out of the
        // BasinKV host arena.  No D2H was launched for them and none is waited on - the worker only FILES them,
        // which is what keeps this thread from ever touching the arena (the thread-safety law).
        for (size_t i = 0; i < job.host_blocks.size(); ++i) {
            bool d = false;
            host_.put_page(job.host_block_keys[i], job.host_blocks[i], d, lazy_disk ? &evicted : nullptr);
            if (d) ++deduped; else ++copied;
            ++census_.pages_spilled_direct_host;
            census_.bytes_direct_host += packed;
            job.host_blocks[i] = nullptr;
        }
        if (!evicted.empty()) flush_evicted_pages(evicted);
        if (disk_on_ && cfg_.write_through) {
            int64_t wrote = 0;
            for (size_t i = 0; i < job.page_keys.size(); ++i) {
                HostPagePool::Held h;
                if (!host_.hold_page(job.page_keys[i], h) || !h.data) continue;
                const int64_t before = census_.disk_write_bytes;
                if (write_page_file_internal(job.page_keys[i], h.data, /*enforce_budget=*/false) &&
                    census_.disk_write_bytes > before) ++wrote;
            }
            for (size_t i = 0; i < job.host_block_keys.size(); ++i) {
                HostPagePool::Held h;
                if (!host_.hold_page(job.host_block_keys[i], h) || !h.data) continue;
                const int64_t before = census_.disk_write_bytes;
                if (write_page_file_internal(job.host_block_keys[i], h.data, /*enforce_budget=*/false) &&
                    census_.disk_write_bytes > before) ++wrote;
            }
            if (wrote > 0) ++census_.spills_disk;
        }
        }
    } else {
        for (size_t i = 0; i < job.blocks.size(); ++i) std::free(job.blocks[i]);
        for (uint8_t* hb : job.host_blocks) std::free(hb);
        job.host_blocks.clear();
    }
    if (!bypassed_to_disk) {
        census_.pages_spilled += copied;
        census_.pages_dedup_host += deduped;
        if (copied > 0) ++census_.spills_host;
        outstanding_claims_ -= (int64_t) job.pages.size();

        // The manifest: RAM copy always; immediate disk write only when write_through is enabled (lazy write-back
        // persists manifests on RAM eviction and on graceful close()).
        if (io_ok) {
            remember_manifest(job.ck_key, job.pos_next, job.all_keys,
                              (const uint8_t*) job.state_block, job.state_bytes);
            if (disk_on_ && cfg_.write_through) {
                const int64_t before = census_.disk_write_bytes;
                if (write_manifest_file_internal(job.ck_key, job.pos_next, job.all_keys,
                                                 (const uint8_t*) job.state_block, job.state_bytes,
                                                 /*require_pages_on_disk=*/true) &&
                    census_.disk_write_bytes > before)
                    ++census_.spills_disk;
            }
        }
    }

    // Release temporary dedup pins after remember_manifest / write_manifest_file_internal
    // has registered permanent refs (or on error paths).
    release_job_pins(job, /*disk_locked=*/false);

    // §358 (c): every D2H that read these slots has completed, but PagedKvPool is NOT thread-safe and the main
    // thread mutates it concurrently - the shipped line released on THIS thread and raced the pool.  Hand the
    // claims (and the handed-off state block) to the retired queues; the main thread reaps them at its own
    // pool sites via take_retired().  This runs AFTER the manifest read: the block is still owned here until
    // the last reader is done.
    {
        std::lock_guard<std::mutex> lk(retire_mu_);
        for (PageId p : job.pages) retired_pages_.push_back(p);
        if (job.state_block) {
            retired_blocks_.push_back({job.state_block, job.state_bytes, job.state_pinned});
            job.state_block = nullptr;
        }
    }
    if (job.state_block) {
        if (job.state_pinned) cudaFreeHost(job.state_block); else std::free(job.state_block);
        job.state_block = nullptr;
    }
    if (job.ev_fork) { cudaEventDestroy(job.ev_fork); job.ev_fork = nullptr; }
    return io_ok;
}

bool StateIOService::write_page_file(const Hash64PageKey& k, const uint8_t* packed) {
    return write_page_file_internal(k, packed, /*enforce_budget=*/true);
}

bool StateIOService::write_page_file_internal(const Hash64PageKey& k, const uint8_t* packed, bool enforce_budget) {
    const int64_t packed_bytes = host_.packed_bytes();
    const int64_t expected_sz = (int64_t) sizeof(PageFileHdr) + packed_bytes + (int64_t) sizeof(uint64_t);
    const std::string path = page_file_path(k.hash, k.layer);
    // M10-A3: skip-if-exists (in-memory index + on-disk header/size sanity) so already-parked pages incur 0 B SSD wear.
    {
        std::lock_guard<std::mutex> lk(disk_mu_);
        int64_t sz = 0;
        if (disk_pages_.count(k) && file_size(path, sz) && sz == expected_sz) return true;
    }
    {
        int64_t sz = 0;
        if (file_size(path, sz) && sz == expected_sz) {
            FILE* f = std::fopen(path.c_str(), "rb");
            if (f) {
                PageFileHdr eh;
                const bool ok = std::fread(&eh, 1, sizeof eh, f) == sizeof eh &&
                                eh.magic == kPageMagic && eh.version == kTierVersion &&
                                eh.geo_hash == geo_hash_ && eh.hash == k.hash &&
                                eh.layer == k.layer && eh.bytes == packed_bytes;
                std::fclose(f);
                if (ok) {
                    std::lock_guard<std::mutex> lk(disk_mu_);
                    if (disk_pages_.insert(k).second) {
                        disk_page_bytes_[k] = expected_sz;
                        disk_page_seq_[k] = ++disk_seq_;
                        disk_bytes_held_ += expected_sz;
                        disk_page_lru_.push_back(k);
                        if (enforce_budget) disk_enforce_budget_locked();
                    }
                    return true;
                }
            }
        }
    }
    PageFileHdr h;
    h.geo_hash = geo_hash_;
    h.hash = k.hash;
    h.layer = k.layer;
    h.bytes = packed_bytes;
    const uint64_t sum = fnv64(&h, (int64_t) sizeof h, fnv64(packed, packed_bytes));
    mkdir_p(cfg_.park_dir + "/pages/" + hex16(k.hash).substr(0, 2));
    if (!write_atomic(path, &h, (int64_t) sizeof h, packed, packed_bytes, &sum, (int64_t) sizeof sum))
        return false;
    census_.disk_write_bytes += expected_sz;   // §358 (c)
    std::lock_guard<std::mutex> lk(disk_mu_);
    if (!disk_pages_.count(k)) {
        disk_pages_.insert(k);
        disk_page_bytes_[k] = expected_sz;
        disk_bytes_held_ += expected_sz;
        disk_page_lru_.push_back(k);
    }
    disk_page_seq_[k] = ++disk_seq_;
    if (enforce_budget) disk_enforce_budget_locked();
    return true;
}

void StateIOService::disk_unlink_page_locked(const Hash64PageKey& k) {
    std::error_code ec;
    std::filesystem::remove(page_file_path(k.hash, k.layer), ec);
    auto it = disk_page_bytes_.find(k);
    if (it != disk_page_bytes_.end()) {
        disk_bytes_held_ -= it->second;
        if (disk_bytes_held_ < 0) disk_bytes_held_ = 0;
        disk_page_bytes_.erase(it);
    }
    disk_pages_.erase(k);
    disk_page_seq_.erase(k);
    auto rit = disk_page_refs_.find(k);
    if (rit != disk_page_refs_.end() && rit->second <= 0) {
        disk_page_refs_.erase(rit);
    }
}

void StateIOService::disk_remove_ckpt_locked(uint64_t key, bool unlink_file, bool count_drop) {
    erase_from_deque(disk_ckpt_lru_, key);
    auto bit = disk_ckpt_bytes_.find(key);
    if (bit != disk_ckpt_bytes_.end()) {
        if (unlink_file) {
            std::error_code ec;
            std::filesystem::remove(ckpt_file_path(key), ec);
        }
        disk_bytes_held_ -= bit->second;
        if (disk_bytes_held_ < 0) disk_bytes_held_ = 0;
        disk_ckpt_bytes_total_ -= bit->second;
        if (disk_ckpt_bytes_total_ < 0) disk_ckpt_bytes_total_ = 0;
        disk_ckpt_bytes_.erase(bit);
        if (count_drop) ++census_.drops_disk;
    }
    disk_ckpt_seq_.erase(key);
    disk_ckpt_page_keys_.erase(key);
    auto pit = disk_ckpt_pages_.find(key);
    if (pit != disk_ckpt_pages_.end()) {
        std::vector<Hash64PageKey> pages = std::move(pit->second);
        disk_ckpt_pages_.erase(pit);
        for (const Hash64PageKey& pk : pages) {
            auto rit = disk_page_refs_.find(pk);
            if (rit != disk_page_refs_.end()) {
                --rit->second;
                if (rit->second <= 0) {
                    disk_page_refs_.erase(rit);
                    if (disk_pages_.count(pk)) disk_unlink_page_locked(pk);
                }
            }
        }
    }
}

void StateIOService::disk_register_ckpt_locked(uint64_t key, int64_t sz, const std::vector<uint64_t>& page_keys) {
    std::vector<Hash64PageKey> new_pages = unique_ckpt_pages(page_keys);
    auto bit = disk_ckpt_bytes_.find(key);
    if (bit != disk_ckpt_bytes_.end()) {
        // Increment new refs BEFORE decrementing old refs so shared pages never dip to 0 and get unlinked.
        for (const Hash64PageKey& pk : new_pages) ++disk_page_refs_[pk];
        auto old_pit = disk_ckpt_pages_.find(key);
        if (old_pit != disk_ckpt_pages_.end()) {
            for (const Hash64PageKey& pk : old_pit->second) {
                auto rit = disk_page_refs_.find(pk);
                if (rit != disk_page_refs_.end()) {
                    --rit->second;
                    if (rit->second <= 0) {
                        disk_page_refs_.erase(rit);
                        if (disk_pages_.count(pk)) disk_unlink_page_locked(pk);
                    }
                }
            }
        }
        const int64_t delta = sz - bit->second;
        bit->second = sz;
        disk_bytes_held_ += delta;
        if (disk_bytes_held_ < 0) disk_bytes_held_ = 0;
        disk_ckpt_bytes_total_ += delta;
        if (disk_ckpt_bytes_total_ < 0) disk_ckpt_bytes_total_ = 0;
        erase_from_deque(disk_ckpt_lru_, key);
        disk_ckpt_lru_.push_back(key);
    } else {
        disk_ckpt_bytes_[key] = sz;
        disk_bytes_held_ += sz;
        disk_ckpt_bytes_total_ += sz;
        disk_ckpt_lru_.push_back(key);
        for (const Hash64PageKey& pk : new_pages) ++disk_page_refs_[pk];
    }
    disk_ckpt_seq_[key] = ++disk_seq_;
    disk_ckpt_page_keys_[key] = page_keys;
    disk_ckpt_pages_[key] = std::move(new_pages);

    // Adaptive disk ancestor supersession: keep at most 1 immediate proper prefix ancestor on disk,
    // dropping to 0 under >50% park budget pressure.  Supersession is cleanup, NOT counted as drops_disk.
    struct DiskAncRec { uint64_t key; size_t n_keys; };
    std::vector<DiskAncRec> ancestors;
    for (const auto& kv : disk_ckpt_page_keys_) {
        if (kv.first == key) continue;
        if (is_proper_prefix(kv.second, page_keys)) {
            ancestors.push_back({kv.first, kv.second.size()});
        }
    }
    const bool disk_high_pressure =
        cfg_.park_budget_bytes > 0 && (disk_bytes_held_ + disk_ckpt_bytes_total_) * 2 > cfg_.park_budget_bytes;
    const size_t max_kept_disk_ancestors = disk_high_pressure ? 0 : 1;
    if (ancestors.size() > max_kept_disk_ancestors) {
        std::sort(ancestors.begin(), ancestors.end(),
                  [](const DiskAncRec& a, const DiskAncRec& b) { return a.n_keys < b.n_keys; });
        const size_t n_drop = ancestors.size() - max_kept_disk_ancestors;
        for (size_t i = 0; i < n_drop; ++i) {
            disk_remove_ckpt_locked(ancestors[i].key, /*unlink_file=*/true, /*count_drop=*/false);
        }
    }

    disk_enforce_budget_locked();
}

bool StateIOService::write_manifest_file(uint64_t key, int64_t pos_next,
                                         const std::vector<uint64_t>& page_keys,
                                         const uint8_t* state, int64_t state_bytes) {
    return write_manifest_file_internal(key, pos_next, page_keys, state, state_bytes,
                                        /*require_pages_on_disk=*/false);
}

bool StateIOService::write_manifest_file_internal(uint64_t key, int64_t pos_next,
                                                  const std::vector<uint64_t>& page_keys,
                                                  const uint8_t* state, int64_t state_bytes,
                                                  bool require_pages_on_disk) {
    // Ensure any RAM-resident missing page files referenced by this manifest are written to disk first.
    if (n_qsa_ > 0 && !page_keys.empty()) {
        const std::vector<Hash64PageKey> uniq = unique_ckpt_pages(page_keys);
        std::vector<Hash64PageKey> missing;
        {
            std::lock_guard<std::mutex> lk(disk_mu_);
            for (const Hash64PageKey& pk : uniq) {
                if (!disk_pages_.count(pk)) missing.push_back(pk);
            }
        }
        for (const Hash64PageKey& pk : missing) {
            HostPagePool::Held h;
            if (host_.hold_page(pk, h) && h.data) {
                write_page_file_internal(pk, h.data, /*enforce_budget=*/false);
            }
        }
        if (require_pages_on_disk) {
            bool all_present = true;
            {
                std::lock_guard<std::mutex> lk(disk_mu_);
                for (const Hash64PageKey& pk : uniq) {
                    if (!disk_pages_.count(pk)) { all_present = false; break; }
                }
                if (!all_present) {
                    ++census_.drops_disk;
                    disk_enforce_budget_locked();
                }
            }
            if (!all_present) return false;
        }
    }

    const int64_t expected_sz = (int64_t) sizeof(CkptFileHdr) + (int64_t) page_keys.size() * 8 +
                                state_bytes + (int64_t) sizeof(uint64_t);
    const std::string path = ckpt_file_path(key);
    // M10-A3: skip-if-exists for already-persisted identical manifest key.
    {
        std::lock_guard<std::mutex> lk(disk_mu_);
        int64_t sz = 0;
        if (disk_ckpt_bytes_.count(key) && file_size(path, sz) && sz == expected_sz) return true;
    }
    {
        int64_t sz = 0;
        if (file_size(path, sz) && sz == expected_sz) {
            FILE* f = std::fopen(path.c_str(), "rb");
            if (f) {
                CkptFileHdr eh;
                const bool ok = std::fread(&eh, 1, sizeof eh, f) == sizeof eh &&
                                eh.magic == kCkptMagic && eh.version == kTierVersion &&
                                eh.geo_hash == geo_hash_ && eh.key == key &&
                                eh.pos_next == pos_next && eh.n_keys == (int64_t) page_keys.size() &&
                                eh.state_bytes == state_bytes;
                std::fclose(f);
                if (ok) {
                    std::lock_guard<std::mutex> lk(disk_mu_);
                    if (!disk_ckpt_bytes_.count(key)) {
                        disk_register_ckpt_locked(key, expected_sz, page_keys);
                    }
                    return true;
                }
            }
        }
    }
    CkptFileHdr h;
    h.geo_hash = geo_hash_;
    h.key = key;
    h.pos_next = pos_next;
    h.n_keys = (int64_t) page_keys.size();
    h.n_logical = (int64_t) page_keys.size() / (n_qsa_ > 0 ? n_qsa_ : 1);
    h.n_qsa = n_qsa_;
    h.state_bytes = state_bytes;
    const uint64_t sum = fnv64(&h, (int64_t) sizeof h,
                               fnv64(page_keys.data(), (int64_t) page_keys.size() * 8,
                                     state_bytes > 0 ? fnv64(state, state_bytes) : 1469598103934665603ull));
    // The body is keys then state: build one buffer so a single atomic write carries it.
    std::vector<uint8_t> body((size_t) (page_keys.size() * 8 + state_bytes));
    if (!page_keys.empty())
        std::memcpy(body.data(), page_keys.data(), (size_t) page_keys.size() * 8);
    if (state_bytes > 0 && state)
        std::memcpy(body.data() + page_keys.size() * 8, state, (size_t) state_bytes);
    if (!write_atomic(path, &h, (int64_t) sizeof h, body.data(), (int64_t) body.size(),
                      &sum, (int64_t) sizeof sum))
        return false;
    census_.disk_write_bytes += expected_sz;   // §358 (c)
    std::lock_guard<std::mutex> lk(disk_mu_);
    disk_register_ckpt_locked(key, expected_sz, page_keys);
    return true;
}

void StateIOService::disk_enforce_budget_locked() {
    const int64_t max_ckpts = std::max<int64_t>(1, cfg_.max_disk_manifests);

    // 1. First unlink any zero-ref orphan page files strictly older than the oldest kept manifest when
    //    over park_budget_bytes.  Never delete a page file with disk_page_refs_ > 0 out from under a
    //    kept manifest, and never delete freshly staged pages ahead of their incoming manifest.
    if (cfg_.park_budget_bytes > 0 && disk_bytes_held_ > cfg_.park_budget_bytes && !disk_ckpt_lru_.empty()) {
        uint64_t oldest_ckpt_seq = 0;
        {
            auto sit = disk_ckpt_seq_.find(disk_ckpt_lru_.front());
            if (sit != disk_ckpt_seq_.end()) oldest_ckpt_seq = sit->second;
        }
        std::deque<Hash64PageKey> keep;
        while (!disk_page_lru_.empty() && disk_bytes_held_ > cfg_.park_budget_bytes) {
            const Hash64PageKey k = disk_page_lru_.front();
            disk_page_lru_.pop_front();
            if (!disk_pages_.count(k)) continue;
            auto rit = disk_page_refs_.find(k);
            if (rit != disk_page_refs_.end() && rit->second > 0) {
                keep.push_back(k);
                continue;
            }
            auto psit = disk_page_seq_.find(k);
            const uint64_t pseq = (psit != disk_page_seq_.end()) ? psit->second : 0;
            if (pseq < oldest_ckpt_seq) {
                disk_unlink_page_locked(k);
            } else {
                keep.push_back(k);
            }
        }
        while (!keep.empty()) {
            disk_page_lru_.push_front(keep.back());
            keep.pop_back();
        }
    }

    // 2. Evict oldest whole manifests (+ any page files whose refcount drops to 0) until within byte
    //    budget, manifest-share cap, and max_disk_manifests cap.
    while (!disk_ckpt_lru_.empty()) {
        int64_t single_ckpt_floor = 0;
        {
            auto bit = disk_ckpt_bytes_.find(disk_ckpt_lru_.back());
            if (bit != disk_ckpt_bytes_.end()) single_ckpt_floor = bit->second;
        }
        const bool over_bytes = (cfg_.park_budget_bytes > 0 && disk_bytes_held_ > cfg_.park_budget_bytes);
        const bool over_ckpt_bytes = (cfg_.park_budget_bytes > 0 &&
            disk_ckpt_bytes_total_ > std::max<int64_t>(single_ckpt_floor, cfg_.park_budget_bytes / 2));
        const bool over_ckpt_count = ((int64_t) disk_ckpt_lru_.size() > max_ckpts);
        if (!over_bytes && !over_ckpt_bytes && !over_ckpt_count) break;

        const uint64_t old_key = disk_ckpt_lru_.front();
        disk_ckpt_lru_.pop_front();
        disk_remove_ckpt_locked(old_key, /*unlink_file=*/true, /*count_drop=*/true);
    }

    // 3. Only if no manifests remain and we are still over byte budget, evict remaining unreferenced pages.
    if (disk_ckpt_lru_.empty() && cfg_.park_budget_bytes > 0 && disk_bytes_held_ > cfg_.park_budget_bytes) {
        std::deque<Hash64PageKey> keep;
        while (!disk_page_lru_.empty() && disk_bytes_held_ > cfg_.park_budget_bytes) {
            const Hash64PageKey k = disk_page_lru_.front();
            disk_page_lru_.pop_front();
            if (!disk_pages_.count(k)) continue;
            auto rit = disk_page_refs_.find(k);
            if (rit != disk_page_refs_.end() && rit->second > 0) {
                keep.push_back(k);
                continue;
            }
            disk_unlink_page_locked(k);
        }
        while (!keep.empty()) {
            disk_page_lru_.push_front(keep.back());
            keep.pop_back();
        }
    }

    // Amortized compaction of stale entries from disk_page_lru_.
    if (disk_page_lru_.size() > disk_pages_.size() * 2 + 64) {
        std::deque<Hash64PageKey> compacted;
        for (const Hash64PageKey& k : disk_page_lru_) {
            if (disk_pages_.count(k)) compacted.push_back(k);
        }
        disk_page_lru_.swap(compacted);
    }
}

int64_t StateIOService::probe_os_avail_ram_mib() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return static_cast<int64_t>(ms.ullAvailPhys >> 20);
    }
    return -1;
#elif defined(__linux__)
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    int64_t mem_avail_kib = -1;
    int64_t mem_free_kib = -1;
    int64_t cached_kib = -1;
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long long val = 0;
        if (std::sscanf(line, "MemAvailable: %llu kB", &val) == 1) {
            mem_avail_kib = (int64_t) val;
        } else if (std::sscanf(line, "MemFree: %llu kB", &val) == 1) {
            mem_free_kib = (int64_t) val;
        } else if (std::sscanf(line, "Cached: %llu kB", &val) == 1) {
            cached_kib = (int64_t) val;
        }
    }
    std::fclose(f);
    if (mem_avail_kib >= 0) return mem_avail_kib / 1024;
    if (mem_free_kib >= 0 && cached_kib >= 0) return (mem_free_kib + cached_kib) / 1024;
    return -1;
#else
    return -1;
#endif
}

void StateIOService::maybe_recalibrate_host_budget() {
    if (!cfg_.auto_host_budget) return;
    const auto now = std::chrono::steady_clock::now();
    if (cfg_.elastic_probe_interval_ms > 0 && elastic_probe_seen_) {
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            now - last_elastic_probe_).count();
        if (elapsed_ms < cfg_.elastic_probe_interval_ms) return;
    }
    last_elastic_probe_ = now;
    elastic_probe_seen_ = true;

    const int64_t avail_mib = cfg_.avail_ram_mib_probe
        ? cfg_.avail_ram_mib_probe()
        : probe_os_avail_ram_mib();
    if (avail_mib <= 0) return;

    const int64_t cur_bytes = live_host_budget_bytes_.load(std::memory_order_relaxed);
    const int64_t cur_mib = cur_bytes >> 20;
    const int64_t held_mib = (host_.bytes_held() + ram_manifest_bytes_held()) >> 20;
    const int64_t target_mib = v2_recalibrate_auto_state_io_host_mib(
        cur_mib, held_mib, avail_mib, cfg_.total_host_ram_mib, cfg_.min_free_ram_mib);
    const int64_t new_bytes = target_mib * (1ll << 20);
    if (new_bytes == cur_bytes) return;

    live_host_budget_bytes_.store(new_bytes, std::memory_order_relaxed);
    recouple_host_budget(ram_manifest_bytes_held());
    if (new_bytes < cur_bytes) {
        // evict_oldest_ram_manifest_for_space loops internally until pinned + manifest_bytes_held_ <= host_budget
        // or manifest_lru_ is empty, flushing each evicted manifest + 100% of its pages while pinned, then unpinning.
        evict_oldest_ram_manifest_for_space(/*protect_key=*/0, /*target_free_bytes=*/0);
        recouple_host_budget(ram_manifest_bytes_held());
    }
}

void StateIOService::recouple_host_budget(int64_t manifest_bytes_held) {
    const int64_t host_budget = live_host_budget_bytes_.load(std::memory_order_relaxed);
    const int64_t pool_budget = std::max<int64_t>(0, host_budget - manifest_bytes_held);
    std::vector<HostPagePool::EvictedPage> evicted_pages;
    host_.set_budget_bytes(pool_budget, &evicted_pages);
    if (!evicted_pages.empty()) {
        if (disk_on_ && !cfg_.write_through) {
            flush_evicted_pages(evicted_pages);
        } else {
            for (auto& e : evicted_pages) std::free(e.data);
            evicted_pages.clear();
        }
    }
}

bool StateIOService::evict_oldest_ram_manifest_for_space(uint64_t protect_key, int64_t target_free_bytes) {
    const int64_t host_budget = live_host_budget_bytes_.load(std::memory_order_relaxed);
    if (host_budget <= 0) return true;
    const int64_t need = std::max<int64_t>(0, target_free_bytes);
    for (;;) {
        const int64_t host_held = host_.bytes_held();
        const int64_t unpinned = host_.unpinned_bytes_held();
        const int64_t pinned = std::max<int64_t>(0, host_held - unpinned);
        uint64_t old_key = 0;
        RamManifest old_manifest;
        std::vector<Hash64PageKey> old_pages;
        int64_t held_after = 0;
        bool popped = false;
        {
            std::lock_guard<std::mutex> lk(manifest_mu_);
            if (pinned + manifest_bytes_held_ + need <= host_budget) return true;
            if (manifest_lru_.empty()) return false;
            // Working-set victim selection: prefer evicting expired entries (age >= grace) first,
            // then live unhit (restore_hits == 0) entries, before live restore_hits > 0 entries.
            const uint64_t cold_grace = std::max<uint64_t>(16, (uint64_t) manifests_.size() * 2);
            const uint64_t hot_grace  = std::max<uint64_t>(32, (uint64_t) manifests_.size() * 4);
            auto it = manifest_lru_.end();
            int best_tier = 3;
            for (auto cand = manifest_lru_.begin(); cand != manifest_lru_.end(); ++cand) {
                if (*cand == protect_key) continue;
                auto cmit = manifests_.find(*cand);
                int tier = 0;
                if (cmit != manifests_.end()) {
                    const uint64_t age = (spill_epoch_ >= cmit->second.last_touch_epoch)
                        ? (spill_epoch_ - cmit->second.last_touch_epoch)
                        : 0;
                    const uint64_t grace = (cmit->second.restore_hits > 0) ? hot_grace : cold_grace;
                    if (age >= grace) tier = 0;
                    else if (cmit->second.restore_hits == 0) tier = 1;
                    else tier = 2;
                }
                if (tier < best_tier) {
                    best_tier = tier;
                    it = cand;
                    if (best_tier == 0) break;
                }
            }
            if (it == manifest_lru_.end()) return false;
            old_key = *it;
            manifest_lru_.erase(it);
            auto mit = manifests_.find(old_key);
            if (mit != manifests_.end()) {
                manifest_bytes_held_ -= (int64_t) (mit->second.page_keys.size() * 8 + mit->second.state.size());
                if (manifest_bytes_held_ < 0) manifest_bytes_held_ = 0;
                old_manifest = std::move(mit->second);
                manifests_.erase(mit);
                popped = true;
            }
            auto pit = ram_ckpt_pages_.find(old_key);
            if (pit != ram_ckpt_pages_.end()) {
                old_pages = std::move(pit->second);
                ram_ckpt_pages_.erase(pit);
            }
            held_after = manifest_bytes_held_;
        }
        if (popped && disk_on_ && !cfg_.write_through) {
            const int64_t before = census_.disk_write_bytes;
            if (write_manifest_file_internal(old_key, old_manifest.pos_next, old_manifest.page_keys,
                                             old_manifest.state.empty() ? nullptr : old_manifest.state.data(),
                                             (int64_t) old_manifest.state.size(),
                                             /*require_pages_on_disk=*/true) &&
                census_.disk_write_bytes > before) {
                ++census_.spills_disk;
            }
        }
        if (!old_pages.empty()) host_.unpin_pages(old_pages);
        recouple_host_budget(held_after);
        if (!popped && old_pages.empty()) return false;
    }
}

bool StateIOService::should_bypass_ram_for_new_spill(uint64_t ck_key,
                                                     const std::vector<uint64_t>& all_keys,
                                                     int64_t incoming_page_bytes,
                                                     int64_t state_bytes,
                                                     int64_t host_budget) {
    if (!disk_on_ || cfg_.write_through || host_budget <= 0) return false;
    // Lock-order law: read HostPagePool occupancy before locking manifest_mu_.
    const int64_t host_held = host_.bytes_held();
    const int64_t unpinned = host_.unpinned_bytes_held();
    const int64_t pinned = std::max<int64_t>(0, host_held - unpinned);

    std::lock_guard<std::mutex> lk(manifest_mu_);
    if (manifest_lru_.empty()) return false;
    if (manifests_.count(ck_key)) return false;
    for (const auto& kv : manifests_) {
        if (is_proper_prefix(kv.second.page_keys, all_keys)) return false;
    }
    const int64_t entry_bytes = (int64_t) all_keys.size() * 8 + state_bytes;
    const size_t max_ram = (size_t) std::max<int64_t>(1, cfg_.max_ram_manifests);
    const int64_t manifest_cap = std::max<int64_t>(entry_bytes, host_budget / 2);
    const bool would_evict =
        (manifests_.size() + 1 > max_ram) ||
        (manifest_bytes_held_ + entry_bytes > manifest_cap) ||
        (pinned + manifest_bytes_held_ + incoming_page_bytes + entry_bytes > host_budget);
    if (!would_evict) return false;
    const uint64_t front_key = manifest_lru_.front();
    auto fit = manifests_.find(front_key);
    if (fit != manifests_.end()) {
        const uint64_t age = (spill_epoch_ >= fit->second.last_touch_epoch)
            ? (spill_epoch_ - fit->second.last_touch_epoch)
            : 0;
        const uint64_t cold_grace = std::max<uint64_t>(16, (uint64_t) manifests_.size() * 2);
        const uint64_t hot_grace  = std::max<uint64_t>(32, (uint64_t) manifests_.size() * 4);
        const uint64_t grace = (fit->second.restore_hits > 0) ? hot_grace : cold_grace;
        if (age < grace) {
            ++spill_epoch_;
            return true;
        }
    }
    return false;
}

void StateIOService::remember_manifest(uint64_t key, int64_t pos_next,
                                       const std::vector<uint64_t>& page_keys,
                                       const uint8_t* state, int64_t state_bytes) {
    maybe_recalibrate_host_budget();
    const int64_t host_budget = live_host_budget_bytes_.load(std::memory_order_relaxed);
    const int64_t actual_state_bytes = (state_bytes > 0 && state) ? state_bytes : 0;
    const int64_t entry_bytes = (int64_t) page_keys.size() * (int64_t) sizeof(uint64_t) + actual_state_bytes;

    // Lock-order law: manifest_mu_ and HostPagePool::mu_ NEVER nest.
    // Pin new_pages BEFORE locking manifest_mu_ so shared pages never dip to 0 on replace/supersede/evict.
    const std::vector<Hash64PageKey> new_pages = unique_ckpt_pages(page_keys);
    host_.pin_pages(new_pages);

    struct EvictedManifest {
        uint64_t key = 0;
        RamManifest manifest;
        std::vector<Hash64PageKey> pages;
    };
    std::vector<Hash64PageKey> unpin_after_no_flush;
    std::vector<EvictedManifest> evicted;
    int64_t held_after = 0;
    {
        std::lock_guard<std::mutex> lk(manifest_mu_);
        if (host_budget > 0 && entry_bytes > host_budget) {
            auto it = manifests_.find(key);
            if (it != manifests_.end()) {
                manifest_bytes_held_ -= (int64_t) (it->second.page_keys.size() * 8 + it->second.state.size());
                if (manifest_bytes_held_ < 0) manifest_bytes_held_ = 0;
                manifests_.erase(it);
                erase_from_deque(manifest_lru_, key);
            }
            auto pit = ram_ckpt_pages_.find(key);
            if (pit != ram_ckpt_pages_.end()) {
                unpin_after_no_flush.insert(unpin_after_no_flush.end(), pit->second.begin(), pit->second.end());
                ram_ckpt_pages_.erase(pit);
            }
            if (disk_on_ && !cfg_.write_through) {
                RamManifest m;
                m.pos_next = pos_next;
                m.page_keys = page_keys;
                if (actual_state_bytes > 0) m.state.assign(state, state + actual_state_bytes);
                evicted.push_back(EvictedManifest{key, std::move(m), new_pages});
            } else {
                unpin_after_no_flush.insert(unpin_after_no_flush.end(), new_pages.begin(), new_pages.end());
            }
            held_after = manifest_bytes_held_;
        } else {
            auto it = manifests_.find(key);
            const bool is_new_entry = (it == manifests_.end());
            const size_t max_ram = (size_t) std::max<int64_t>(1, cfg_.max_ram_manifests);
            const int64_t manifest_cap = host_budget > 0
                ? std::max<int64_t>(entry_bytes, host_budget / 2)
                : 0;
            struct AncRec { uint64_t key; size_t n_keys; };
            std::vector<AncRec> ancestors;
            int64_t inherited_hits = 0;
            for (const auto& kv : manifests_) {
                if (kv.first == key) continue;
                if (is_proper_prefix(kv.second.page_keys, page_keys)) {
                    ancestors.push_back({kv.first, kv.second.page_keys.size()});
                    inherited_hits = std::max(inherited_hits, kv.second.restore_hits);
                }
            }
            // Working-Set Thrash Guard: when inserting a brand-new overflow conversation while RAM is
            // already at cap/budget and the LRU front is still within its age grace window, bypass straight
            // to disk instead of churning resident RAM manifests.  Expired entries (age >= grace) are
            // always evictable so cold zombies never lock out RAM.  Never bypass an already-RAM-resident
            // conversation advancing to its next turn (ancestors non-empty).
            bool bypass_to_disk = false;
            if (is_new_entry && ancestors.empty() && disk_on_ && !cfg_.write_through && !manifest_lru_.empty() &&
                (manifests_.size() + 1 > max_ram ||
                 (host_budget > 0 && manifest_bytes_held_ + entry_bytes > manifest_cap))) {
                const uint64_t front_key = manifest_lru_.front();
                auto fit = manifests_.find(front_key);
                if (fit != manifests_.end()) {
                    const uint64_t age = (spill_epoch_ >= fit->second.last_touch_epoch)
                        ? (spill_epoch_ - fit->second.last_touch_epoch)
                        : 0;
                    const uint64_t cold_grace = std::max<uint64_t>(16, (uint64_t) manifests_.size() * 2);
                    const uint64_t hot_grace  = std::max<uint64_t>(32, (uint64_t) manifests_.size() * 4);
                    const uint64_t grace = (fit->second.restore_hits > 0) ? hot_grace : cold_grace;
                    if (age < grace) {
                        ++spill_epoch_;
                        bypass_to_disk = true;
                    }
                }
            }
            if (bypass_to_disk) {
                RamManifest m;
                m.pos_next = pos_next;
                m.page_keys = page_keys;
                if (actual_state_bytes > 0) m.state.assign(state, state + actual_state_bytes);
                evicted.push_back(EvictedManifest{key, std::move(m), new_pages});
                held_after = manifest_bytes_held_;
            } else {
            const uint64_t cur_epoch = ++spill_epoch_;
            if (it != manifests_.end()) {
                manifest_bytes_held_ -= (int64_t) (it->second.page_keys.size() * 8 + it->second.state.size());
                if (manifest_bytes_held_ < 0) manifest_bytes_held_ = 0;
                it->second.pos_next = pos_next;
                it->second.page_keys = page_keys;
                if (actual_state_bytes > 0) it->second.state.assign(state, state + actual_state_bytes);
                else it->second.state.clear();
                it->second.seq = ++manifest_seq_;
                it->second.restore_hits = std::max(it->second.restore_hits, inherited_hits);
                it->second.last_touch_epoch = cur_epoch;
                manifest_bytes_held_ += entry_bytes;
                erase_from_deque(manifest_lru_, key);
                manifest_lru_.push_back(key);
                auto pit = ram_ckpt_pages_.find(key);
                if (pit != ram_ckpt_pages_.end()) {
                    unpin_after_no_flush.insert(unpin_after_no_flush.end(), pit->second.begin(), pit->second.end());
                }
            } else {
                RamManifest m;
                m.pos_next = pos_next;
                m.page_keys = page_keys;
                if (actual_state_bytes > 0) m.state.assign(state, state + actual_state_bytes);
                m.seq = ++manifest_seq_;
                m.restore_hits = inherited_hits;
                m.last_touch_epoch = cur_epoch;
                manifest_bytes_held_ += entry_bytes;
                manifests_.emplace(key, std::move(m));
                manifest_lru_.push_back(key);
            }
            ram_ckpt_pages_[key] = new_pages;

            // Adaptive RAM ancestor supersession: keep at most 1 immediate proper prefix ancestor,
            // dropping to 0 under >50% host budget pressure.
            const bool ram_high_pressure =
                host_budget > 0 && (host_.bytes_held() + manifest_bytes_held_) * 2 > host_budget;
            const size_t max_kept_ancestors = ram_high_pressure ? 0 : 1;
            if (ancestors.size() > max_kept_ancestors) {
                std::sort(ancestors.begin(), ancestors.end(),
                          [](const AncRec& a, const AncRec& b) { return a.n_keys < b.n_keys; });
                const size_t n_drop = ancestors.size() - max_kept_ancestors;
                for (size_t i = 0; i < n_drop; ++i) {
                    const uint64_t ak = ancestors[i].key;
                    auto ait = manifests_.find(ak);
                    if (ait != manifests_.end()) {
                        manifest_bytes_held_ -= (int64_t) (ait->second.page_keys.size() * 8 + ait->second.state.size());
                        if (manifest_bytes_held_ < 0) manifest_bytes_held_ = 0;
                        manifests_.erase(ait);
                    }
                    auto apit = ram_ckpt_pages_.find(ak);
                    if (apit != ram_ckpt_pages_.end()) {
                        unpin_after_no_flush.insert(unpin_after_no_flush.end(),
                                                    apit->second.begin(), apit->second.end());
                        ram_ckpt_pages_.erase(apit);
                    }
                    erase_from_deque(manifest_lru_, ak);
                }
            }

            while (!manifest_lru_.empty() &&
                   (manifests_.size() > max_ram ||
                    (host_budget > 0 && manifest_bytes_held_ > manifest_cap))) {
                const uint64_t old = manifest_lru_.front();
                manifest_lru_.pop_front();
                if (old == key && manifests_.size() <= 1) {
                    manifest_lru_.push_back(old);
                    break;
                }
                auto e = manifests_.find(old);
                std::vector<Hash64PageKey> old_pages;
                auto opit = ram_ckpt_pages_.find(old);
                if (opit != ram_ckpt_pages_.end()) {
                    old_pages = std::move(opit->second);
                    ram_ckpt_pages_.erase(opit);
                }
                if (e != manifests_.end()) {
                    manifest_bytes_held_ -= (int64_t) (e->second.page_keys.size() * 8 + e->second.state.size());
                    if (manifest_bytes_held_ < 0) manifest_bytes_held_ = 0;
                    evicted.push_back(EvictedManifest{old, std::move(e->second), std::move(old_pages)});
                    manifests_.erase(e);
                } else if (!old_pages.empty()) {
                    unpin_after_no_flush.insert(unpin_after_no_flush.end(), old_pages.begin(), old_pages.end());
                }
            }
            held_after = manifest_bytes_held_;
            }
        }
    }

    // Release pins for replaced / superseded manifests outside manifest_mu_.
    if (!unpin_after_no_flush.empty()) host_.unpin_pages(unpin_after_no_flush);

    // M10-A3 + v0.3.6 S1 + M19-S: flush genuinely LRU-evicted manifests (and 100% of their pages, including
    // pages_dedup_host pages) to --park disk outside manifest_mu_ while their pages are STILL pinned in
    // HostPagePool, then unpin those pages before shrinking HostPagePool.
    int64_t wrote = 0;
    for (const auto& ev : evicted) {
        if (disk_on_ && !cfg_.write_through) {
            const auto& m = ev.manifest;
            const int64_t before = census_.disk_write_bytes;
            if (write_manifest_file_internal(ev.key, m.pos_next, m.page_keys,
                                             m.state.empty() ? nullptr : m.state.data(),
                                             (int64_t) m.state.size(),
                                             /*require_pages_on_disk=*/true) &&
                census_.disk_write_bytes > before) {
                ++wrote;
            }
        }
        if (!ev.pages.empty()) host_.unpin_pages(ev.pages);
    }
    if (wrote > 0) ++census_.spills_disk;

    // v0.3.6 S1: dynamically couple HostPagePool budget so host_.bytes_held() + manifest_bytes_held_ <= host_budget_bytes.
    recouple_host_budget(held_after);
    if (host_budget > 0) {
        evict_oldest_ram_manifest_for_space(/*protect_key=*/key, /*target_free_bytes=*/0);
    }
}

bool StateIOService::read_page_file(const std::string& path, uint64_t hash, int32_t layer, uint8_t* packed) {
    const int64_t packed_bytes = host_.packed_bytes();
    int64_t sz = 0;
    if (!file_size(path, sz) || sz != (int64_t) sizeof(PageFileHdr) + packed_bytes + (int64_t) sizeof(uint64_t))
        return false;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    PageFileHdr h;
    uint64_t sum = 0;
    bool ok = std::fread(&h, 1, sizeof h, f) == sizeof h;
    if (ok) ok = std::fread(packed, 1, (size_t) packed_bytes, f) == (size_t) packed_bytes;
    if (ok) ok = std::fread(&sum, 1, sizeof sum, f) == sizeof sum;
    std::fclose(f);
    if (!ok || h.magic != kPageMagic || h.version != kTierVersion || h.geo_hash != geo_hash_ ||
        h.hash != hash || h.layer != layer || h.bytes != packed_bytes) {
        ++census_.checksum_fails;
        std::remove(path.c_str());
        return false;
    }
    const uint64_t want = fnv64(&h, (int64_t) sizeof h, fnv64(packed, packed_bytes));
    if (want != sum) {
        ++census_.checksum_fails;
        std::remove(path.c_str());
        return false;
    }
    return true;
}

bool StateIOService::read_manifest(const std::string& path, uint64_t expect_key,
                                   int64_t& pos_next, std::vector<uint64_t>& page_keys,
                                   std::vector<uint8_t>& state) {
    int64_t sz = 0;
    if (!file_size(path, sz) || sz <= (int64_t) (sizeof(CkptFileHdr) + sizeof(uint64_t))) return false;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    CkptFileHdr h;
    bool ok = std::fread(&h, 1, sizeof h, f) == sizeof h;
    if (ok && h.magic == kCkptMagic && h.version == kTierVersion && h.geo_hash == geo_hash_ &&
        h.key == expect_key && h.n_qsa == n_qsa_ && h.n_keys > 0 && h.n_logical >= 0 &&
        h.state_bytes >= 0 &&
        sz == (int64_t) (sizeof(CkptFileHdr) + (size_t) (h.n_keys * 8 + h.state_bytes) +
                         sizeof(uint64_t))) {
        page_keys.resize((size_t) h.n_keys);
        state.resize((size_t) h.state_bytes);
        ok = page_keys.empty() ||
             std::fread(page_keys.data(), 1, (size_t) page_keys.size() * 8, f) == page_keys.size() * 8;
        if (ok) ok = state.empty() ||
                    std::fread(state.data(), 1, (size_t) h.state_bytes, f) == (size_t) h.state_bytes;
        uint64_t sum = 0;
        if (ok) ok = std::fread(&sum, 1, sizeof sum, f) == sizeof sum;
        if (ok) {
            const uint64_t want = fnv64(&h, (int64_t) sizeof h,
                                        fnv64(page_keys.data(), (int64_t) page_keys.size() * 8,
                                              state.empty() ? 1469598103934665603ull
                                                            : fnv64(state.data(), (int64_t) state.size())));
            if (want != sum) ok = false;
        }
    } else {
        ok = false;
    }
    std::fclose(f);
    if (!ok) {
        ++census_.checksum_fails;
        std::remove(path.c_str());
        if (disk_on_) {
            std::lock_guard<std::mutex> lk(disk_mu_);
            if (disk_ckpt_bytes_.count(expect_key)) {
                disk_remove_ckpt_locked(expect_key, /*unlink_file=*/false, /*count_drop=*/false);
            }
        }
        return false;
    }
    pos_next = h.pos_next;
    return true;
}

bool StateIOService::page_present(const Hash64PageKey& k) {
    if (host_.has_page(k)) return true;
    if (!disk_on_) return false;
    {
        std::lock_guard<std::mutex> lk(disk_mu_);
        if (disk_pages_.count(k)) return true;
    }
    int64_t sz = 0;
    return file_size(page_file_path(k.hash, k.layer), sz);
}

bool StateIOService::lookup_prefix(const std::vector<int32_t>& tokens, int64_t upto, Restore& out,
                                   uint64_t root_seed) {
    if (!open_ || !cfg_.enabled) return false;
    const int64_t P = geo_.page_tokens, Q = n_qsa_;
    if (P <= 0 || Q <= 0) return false;
    const int64_t n = upto > (int64_t) tokens.size() ? (int64_t) tokens.size() : upto;
    const int64_t max_pages = n / P;
    if (max_pages <= 0) return false;

    // The exact chain the VRAM radix would build for these tokens.
    std::vector<uint64_t> chain;
    chain.reserve((size_t) max_pages);
    uint64_t parent = root_seed;
    for (int64_t off = 0; off + P <= n; off += P) {
        parent = PrefixRadixIndex::page_hash(parent, tokens.data() + off, P);
        chain.push_back(parent);
    }

    auto try_build_candidate = [&](int64_t k, uint64_t bkey, int64_t pos_next,
                                   const std::vector<uint64_t>& page_keys,
                                   const std::vector<uint8_t>& state,
                                   Restore& cand) -> bool {
        if (page_keys.empty() || (int64_t) page_keys.size() != k * Q) return false;
        // The manifest must name THIS token chain's pages, not a colliding key from another walk.
        for (int64_t i = 0; i < k; ++i)
            for (int64_t q = 0; q < Q; ++q)
                if (page_keys[(size_t) (i * Q + q)] != chain[(size_t) i]) return false;

        cand = Restore{};
        cand.boundary_key = bkey;
        cand.logical_pages = k;
        cand.pos_next = pos_next;
        cand.page_keys = page_keys;
        cand.state_block = state;
        // page_present takes disk_mu_ itself; taking it here too self-deadlocked every
        // disk-tier lookup whose RAM tier was empty (the g3.2 reopen hang).
        for (int64_t i = 0; i < k; ++i) {
            for (int64_t q = 0; q < Q; ++q) {
                const Hash64PageKey pk{ cand.page_keys[(size_t) (i * Q + q)], (int32_t) q };
                if (host_.has_page(pk)) { ++cand.from_host_pages; continue; }
                if (page_present(pk)) { ++cand.from_disk_pages; continue; }
                return false;
            }
        }
        return true;
    };

    auto purge_broken_ram_manifest = [&](uint64_t mk) {
        std::vector<Hash64PageKey> unpin_keys;
        int64_t held_after = 0;
        bool removed = false;
        {
            std::lock_guard<std::mutex> lk(manifest_mu_);
            auto it = manifests_.find(mk);
            if (it != manifests_.end()) {
                manifest_bytes_held_ -= (int64_t) (it->second.page_keys.size() * 8 + it->second.state.size());
                if (manifest_bytes_held_ < 0) manifest_bytes_held_ = 0;
                manifests_.erase(it);
                erase_from_deque(manifest_lru_, mk);
                removed = true;
            }
            auto pit = ram_ckpt_pages_.find(mk);
            if (pit != ram_ckpt_pages_.end()) {
                unpin_keys = std::move(pit->second);
                ram_ckpt_pages_.erase(pit);
            }
            held_after = manifest_bytes_held_;
        }
        if (!unpin_keys.empty()) host_.unpin_pages(unpin_keys);
        if (removed) recouple_host_budget(held_after);
    };

    for (int64_t k = max_pages; k >= 1; --k) {
        const uint64_t bkey = chain[(size_t) k - 1];
        int64_t pos_next = 0;
        std::vector<uint64_t> page_keys;
        std::vector<uint8_t> state;
        bool in_ram = false;
        {
            std::lock_guard<std::mutex> lk(manifest_mu_);
            auto it = manifests_.find(bkey);
            if (it != manifests_.end()) {
                pos_next = it->second.pos_next;
                page_keys = it->second.page_keys;
                state = it->second.state;
                in_ram = true;
            }
        }
        Restore cand;
        if (in_ram) {
            if (try_build_candidate(k, bkey, pos_next, page_keys, state, cand)) {
                {
                    std::lock_guard<std::mutex> lk(manifest_mu_);
                    auto it = manifests_.find(bkey);
                    if (it != manifests_.end()) {
                        ++it->second.restore_hits;
                        it->second.last_touch_epoch = spill_epoch_;
                        erase_from_deque(manifest_lru_, bkey);
                        manifest_lru_.push_back(bkey);
                    }
                }
                out = std::move(cand);
                return true;
            }
            // Broken RAM manifest (chain mismatch or missing page): purge it cleanly and fall through
            // to check --park disk for the same bkey before moving to k - 1.
            purge_broken_ram_manifest(bkey);
            page_keys.clear();
            state.clear();
            pos_next = 0;
        }
        if (disk_on_) {
            if (!read_manifest(ckpt_file_path(bkey), bkey, pos_next, page_keys, state)) continue;
            if (try_build_candidate(k, bkey, pos_next, page_keys, state, cand)) {
                out = std::move(cand);
                return true;
            }
        }
    }
    return false;
}

bool StateIOService::restore_pages(PagedKvPool& kv, const Restore& r, cudaStream_t dst_stream,
                                   std::vector<PageId>& out_pages, int64_t skip_logical) {
    out_pages.clear();
    if (!open_ || !cfg_.enabled) return false;
    const int64_t packed = host_.packed_bytes();
    if (packed <= 0 || r.page_keys.empty() || n_qsa_ <= 0) return false;
    if (skip_logical < 0) skip_logical = 0;
    if (skip_logical * n_qsa_ > (int64_t) r.page_keys.size()) return false;
    int64_t comp_off[kCompCount];
    {
        int64_t o = 0;
        for (int c = 0; c < kCompCount; ++c) { comp_off[c] = o; o += geo_.comp_stride[c]; }
    }
    std::vector<uint8_t> tmp;                                // disk reads land here, reused per page
    for (size_t i = (size_t) (skip_logical * n_qsa_); i < r.page_keys.size(); ++i) {
        const int32_t layer = (int32_t) (i % (size_t) n_qsa_);
        const PageId p = kv.alloc_page(layer);
        if (p == kNoPage) {                                  // the pool refused: unwind everything
            std::fprintf(stderr, "SIO RESTORE FAIL: branch=alloc i=%zu key=%llx layer=%d\n",
                         i, (unsigned long long) r.page_keys[i], layer);
            for (PageId q : out_pages) kv.release_page(q);
            out_pages.clear();
            return false;
        }
        const Hash64PageKey k{ r.page_keys[i], layer };
        HostPagePool::Held h;
        const uint8_t* src = nullptr;
        const bool from_host = host_.hold_page(k, h);
        if (from_host) {
            src = h.data;
        } else {
            tmp.resize((size_t) packed);
            const std::string ppath = page_file_path(k.hash, k.layer);
            const int64_t cf_before = census_.checksum_fails;
            if (!read_page_file(ppath, k.hash, k.layer, tmp.data())) {
                // Quarantine law: read_page_file already unlinked a checksum-failing artifact; drop
                // the presence entry too, so the NEXT lookup is a clean miss and the slot falls back
                // to full re-prefill instead of re-reading a hole. A plain size/ENOENT miss leaves
                // the set untouched (nothing was proven corrupt).
                if (census_.checksum_fails > cf_before) {
                    std::lock_guard<std::mutex> lk(disk_mu_);
                    disk_pages_.erase(k);
                    disk_page_seq_.erase(k);
                    auto b = disk_page_bytes_.find(k);
                    if (b != disk_page_bytes_.end()) {
                        disk_bytes_held_ -= b->second;
                        if (disk_bytes_held_ < 0) disk_bytes_held_ = 0;
                        disk_page_bytes_.erase(b);
                    }
                }
                std::fprintf(stderr, "SIO RESTORE FAIL: branch=read i=%zu key=%llx layer=%d cf_delta=%lld path=%s\n",
                             i, (unsigned long long) k.hash, k.layer,
                             (long long) (census_.checksum_fails - cf_before), ppath.c_str());
                kv.release_page(p);
                for (PageId q : out_pages) kv.release_page(q);
                out_pages.clear();
                return false;
            }
            src = tmp.data();
            census_.disk_read_bytes += packed;
        }
        bool ok = true;
        for (int c = 0; c < kCompCount && ok; ++c) {
            if (!geo_.comp_active(c)) continue;
            ok = cudaMemcpyAsync((void*) kv.comp_addr(p, c), src + comp_off[c],
                                 (size_t) geo_.comp_stride[c], cudaMemcpyHostToDevice,
                                 dst_stream) == cudaSuccess;
        }
        if (!ok) {
            std::fprintf(stderr, "SIO RESTORE FAIL: branch=memcpy i=%zu key=%llx layer=%d cuda=%s\n",
                         i, (unsigned long long) r.page_keys[i], layer, cudaGetErrorString(cudaGetLastError()));
            kv.release_page(p);
            for (PageId q : out_pages) kv.release_page(q);
            out_pages.clear();
            return false;
        }
        census_.bytes_h2d += packed;
        ++census_.pages_restored;
        out_pages.push_back(p);
    }
    // The H2D reads the host blocks AFTER the enqueue: land the stream before any block goes away
    // (the Held guards pin the RAM tier; the temp block is a local).
    if (cudaStreamSynchronize(dst_stream) != cudaSuccess) {
        std::fprintf(stderr, "SIO RESTORE FAIL: branch=sync cuda=%s\n", cudaGetErrorString(cudaGetLastError()));
        for (PageId q : out_pages) kv.release_page(q);
        out_pages.clear();
        return false;
    }
    if (r.from_disk_pages > 0 || r.from_host_pages < r.logical_pages * n_qsa_) ++census_.restores_disk;
    else ++census_.restores_host;
    return true;
}

// M9-B B3 (HG_M9B_BASIN_HYBRID_RESTORE): the read half of the hybrid restore.  restore_pages mints one VRAM
// slot per page and H2Ds into it; a boundary deeper than HG_BASINKV_SPILL_AFTER must instead land its oldest
// pages in the BasinKV host arena, where they cost the card no VRAM and no CUDA transfer at all.  This hands
// the caller the packed bytes for ONE page and nothing else - the serve main lane copies them into an arena
// slot, so the tier's bytes never travel through this object's CUDA lane and the worker never sees the arena.
bool StateIOService::fetch_packed_page(uint64_t hash, int32_t layer, uint8_t* dst, bool& from_disk) {
    from_disk = false;
    if (!open_ || !cfg_.enabled || !dst) return false;
    const int64_t packed = host_.packed_bytes();
    if (packed <= 0) return false;
    const Hash64PageKey k{ hash, layer };
    HostPagePool::Held h;
    if (host_.hold_page(k, h) && h.data) {
        std::memcpy(dst, h.data, (size_t) packed);
        ++census_.pages_restored_host_arena;
        census_.bytes_host_arena += packed;
        return true;
    }
    if (!disk_on_) return false;
    const std::string ppath = page_file_path(k.hash, k.layer);
    const int64_t cf_before = census_.checksum_fails;
    if (!read_page_file(ppath, k.hash, k.layer, dst)) {
        // Same quarantine law as restore_pages: a checksum-failing artifact was already unlinked, so drop the
        // presence entry too and let the caller fall back to re-prefill instead of re-reading a hole.
        if (census_.checksum_fails > cf_before) {
            std::lock_guard<std::mutex> lk(disk_mu_);
            disk_pages_.erase(k);
            disk_page_seq_.erase(k);
            auto b = disk_page_bytes_.find(k);
            if (b != disk_page_bytes_.end()) {
                disk_bytes_held_ -= b->second;
                if (disk_bytes_held_ < 0) disk_bytes_held_ = 0;
                disk_page_bytes_.erase(b);
            }
        }
        std::fprintf(stderr, "SIO HYBRID FETCH MISS: key=%llx layer=%d cf_delta=%lld path=%s\n",
                     (unsigned long long) k.hash, k.layer,
                     (long long) (census_.checksum_fails - cf_before), ppath.c_str());
        return false;
    }
    census_.disk_read_bytes += packed;
    ++census_.pages_restored_host_arena;
    census_.bytes_host_arena += packed;
    from_disk = true;
    return true;
}

}  // namespace hydragen
