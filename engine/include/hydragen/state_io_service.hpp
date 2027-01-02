// engine/include/hydragen/state_io_service.hpp - §352 M2-A StateIOService: the off-lane conversation-state
// tier for the v2 serve path.  Clean sheet: it touches NOTHING mutable and nothing live.  It spills
// IMMUTABLE sealed PagedKvPool pages (holding a temporary kv.claim() across the io_stream_ D2H, behind a
// cudaEventRecord taken on the compute stream, released only once the D2H event completes) into a
// content-addressed host RAM store keyed by the exact Hash64PageKey the VRAM PrefixRadixIndex uses, and -
// when --park <dir> names one - into a content-addressed disk v2 tier written by a single background worker
// thread through atomic temp-file + rename().  It also owns the checkpoint manifests (the GDN/PLE state
// block at a boundary plus the page-key list that names the boundary's pages).
//
// THE ZERO M-D2 / LIFETIME HAZARD LAW (§352): this service NEVER touches a mutable live StreamCtx buffer.
// Its inputs are (a) sealed pages, pinned by the caller's checkpoint, claimed one extra time for the
// duration of the copy, and (b) an owned host state block whose ownership transfers to the service when a
// spill succeeds.  Its outputs are fresh VRAM slots the CALLER fills via H2D and registers via
// PrefixRadixIndex::seal_page - the dedup law stays in the radix, never duplicated here.
//
// GATE LAW: everything in this file is inert when HG_STATE_IO=0: open() allocates 0 B (no ring, no
// stream, no thread), every entry point returns false, and the census prints all zeros.  The default-off
// posture is the shipped serve, byte-identical.
#pragma once

#include "hydragen/paged_kv.hpp"

#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace hydragen {

/// Content-addressed host RAM page store: key = the exact (hash, layer) the VRAM radix uses, value = one
/// packed host block laying out all five components [K|V|KS|VS|Idx] at the geometry's comp_stride offsets.
/// Inline dedup across spilled conversations: a key already held frees the incoming block and counts a
/// dedup, exactly as seal_page dedups in VRAM.  Bounded by a byte budget with LRU eviction.
class HostPagePool {
public:
    /// M10-A3: an LRU-evicted RAM page handed back to the caller OUTSIDE `mu_` so lazy NVMe write-back
    /// can flush it to `park-disk` without ever acquiring `disk_mu_` under `HostPagePool::mu_`.
    struct EvictedPage {
        Hash64PageKey key{};
        uint8_t* data = nullptr;
    };
    using EvictCallback = void (*)(void* ctx, std::vector<EvictedPage>& evicted);

    bool open(const KvPageGeometry& geo, int64_t budget_bytes, std::string& err);
    void close();                                    // frees every held block; returns the leaked-block count

    /// Register an optional callback invoked OUTSIDE `mu_` when `release_held()` triggers deferred eviction.
    void set_evict_callback(EvictCallback cb, void* ctx) { evict_cb_ = cb; evict_ctx_ = ctx; }

    /// v0.3.6 S1: dynamically update the byte budget and evict LRU pages if over budget.  When `evicted == nullptr`,
    /// evicted blocks are collected under `mu_` and passed to `evict_cb_` (or freed via std::free) OUTSIDE `mu_`
    /// so `disk_mu_` is never acquired while holding `HostPagePool::mu_`.
    void set_budget_bytes(int64_t new_budget_bytes, std::vector<EvictedPage>* evicted = nullptr);

    bool has_page(const Hash64PageKey& k) const;
    int64_t packed_bytes() const { return packed_bytes_; }

    /// Insert an OWNED malloc'd block under the key.  A key already present (or a budget the block cannot
    /// fit) frees the block here; `deduped` says the content was already held.  Evicts LRU to the budget.
    /// When `evicted != nullptr`, evicted blocks are appended there (caller owns & must std::free) instead
    /// of being freed immediately inside `mu_`.
    void put_page(const Hash64PageKey& k, uint8_t* packed, bool& deduped,
                  std::vector<EvictedPage>* evicted = nullptr);

    /// Snapshot all currently resident keys in LRU order (oldest first) for graceful shutdown flush.
    std::vector<Hash64PageKey> keys_snapshot() const;

    /// Copy the packed bytes for the key into dst (dst must hold packed_bytes()).  False on miss.
    bool copy_out(const Hash64PageKey& k, uint8_t* dst);

    /// Pin one block against LRU eviction for the duration of a caller-driven copy (an H2D queued on a
    /// CUDA stream reads the host block AFTER the call returns, so the block must outlive the enqueue).
    /// RAII: the guard releases on destruction and re-arms eviction.
    class Held {
    public:
        const uint8_t* data = nullptr;
        ~Held() { if (pool_) pool_->release_held(key_); }
    private:
        friend class HostPagePool;
        HostPagePool* pool_ = nullptr;
        Hash64PageKey key_{};
    };
    bool hold_page(const Hash64PageKey& k, Held& h);

    /// Pin/unpin pages referenced by live RamManifests so LRU eviction never removes a page
    /// out from under an active manifest.
    bool pin_page(const Hash64PageKey& k);
    void pin_pages(const std::vector<Hash64PageKey>& keys);
    void unpin_pages(const std::vector<Hash64PageKey>& keys);
    int64_t unpinned_bytes_held() const;

    int64_t pages() const;
    int64_t bytes_held() const;
    int64_t dedups() const { return dedups_; }
    int64_t evictions() const { return evictions_; }

private:
    struct Entry { uint8_t* data; uint64_t seq; int32_t pin_count = 0; };
    void evict_to_budget_locked(std::vector<EvictedPage>* out);
    void release_held(const Hash64PageKey& k);

    KvPageGeometry geo_{};
    int64_t packed_bytes_ = 0;
    int64_t budget_ = 0, held_ = 0;
    int64_t dedups_ = 0, evictions_ = 0;
    int64_t guards_ = 0;                             // >0: an external copy is reading a block; no eviction
    uint64_t seq_ = 0;
    EvictCallback evict_cb_ = nullptr;
    void* evict_ctx_ = nullptr;
    std::unordered_map<Hash64PageKey, Entry, Hash64PageKeyHash> pages_;
    std::deque<Hash64PageKey> lru_;                  // oldest first
    mutable std::mutex mu_;
    bool open_ = false;
};

/// The serve-side service: host RAM tier + optional disk v2 tier + checkpoint manifests + the dedicated
/// non-blocking copy stream and pinned bounce ring the spill D2H rides.
class StateIOService {
public:
    struct Config {
        bool enabled = false;              // HG_STATE_IO (default OFF; never auto-enabled)
        std::string park_dir;              // --park <dir>; empty = RAM tier only
        int64_t host_budget_bytes = 0;     // HG_HOST_KV_MIB (default 2048 MiB when enabled)
        int64_t park_budget_bytes = 0;     // --park-budget (disk bytes, LRU file eviction); 0 = unbounded
        int64_t park_min_tokens = 1024;    // --park-min-tokens: skip spilling boundaries below this
        bool write_through = false;        // M10-A3: false = lazy write-back (eviction + close); true = HG_PARK_WRITE_THROUGH=1
        uint64_t schedule_seed = 0;        // M12-A: 0 for identity schedule (unchanged geo_hash); non-zero for looped schedules
        int64_t max_ram_manifests = 32;    // v0.3.6 S1 / C4 P3: cap on RAM-resident checkpoint manifests
        int64_t max_disk_manifests = 64;   // v0.3.6 S2: cap on --park disk checkpoint manifests
        bool auto_host_budget = false;     // M19-S: closed-loop MemAvailable/ullAvailPhys host-RAM elasticity
        int64_t total_host_ram_mib = 0;    // M19-S: detected/configured total host RAM in MiB
        int64_t min_free_ram_mib = 8192;   // M19-S: minimum free host RAM reserve floor in MiB
        int64_t elastic_probe_interval_ms = 500; // M19-S: min interval between OS RAM probes (ms)
        std::function<int64_t()> avail_ram_mib_probe; // M19-S: optional test probe (empty = OS probe)
    };

    /// The census, printed verbatim on the serve's exit line (all zeros when enabled == false).
    struct Census {
        int64_t spills_host = 0, spills_disk = 0;
        int64_t restores_host = 0, restores_disk = 0;
        int64_t pages_spilled = 0, pages_restored = 0, pages_dedup_host = 0;
        int64_t bytes_d2h = 0, bytes_h2d = 0, disk_write_bytes = 0, disk_read_bytes = 0;
        int64_t checksum_fails = 0, leaks = 0;
        // M9-B B3 (HG_M9B_BASIN_HYBRID_RESTORE): pages that crossed between the BasinKV host arena and this
        // tier without any CUDA transfer.  Appended at the END so every shipped field keeps its position, and
        // all zero unless the hybrid levers were armed.
        int64_t pages_spilled_direct_host = 0, bytes_direct_host = 0;
        int64_t pages_restored_host_arena = 0, bytes_host_arena = 0;
        // v0.3.6 S2: manifest-coherent --park disk eviction and boot zombie/orphan sweep counters.
        int64_t drops_disk = 0;            // manifests evicted from --park disk to enforce budget/cap
        int64_t swept_disk = 0;            // incomplete/zombie manifests or unreferenced orphan page files unlinked at boot
    };

    bool open(const KvPageGeometry& geo, const Config& cfg, std::string& err);
    /// Drains the worker (every pending spill lands, every temporary claim goes back), frees the ring,
    /// destroys the stream, frees the host tier.  Idempotent.  Counts leaks into the census.
    void close();

    bool enabled() const { return cfg_.enabled; }
    bool disk_on() const { return disk_on_; }
    const Config& config() const { return cfg_; }
    const Census& census() const { return census_; }
    cudaStream_t io_stream() const { return io_stream_; }
    uint64_t geo_hash() const { return geo_hash_; }

    /// v0.3.2 U5: lightweight thread-safe live RAM-tier occupancy getters (zero I/O, zero GPU sync).
    int64_t host_pages_held() const { return (open_ && cfg_.enabled) ? host_.pages() : 0; }
    int64_t host_bytes_held() const { return (open_ && cfg_.enabled) ? host_.bytes_held() : 0; }
    int64_t host_budget_bytes() const { return (open_ && cfg_.enabled) ? live_host_budget_bytes_.load(std::memory_order_relaxed) : 0; }
    int64_t ram_manifests_held() const {
        if (!open_ || !cfg_.enabled) return 0;
        std::lock_guard<std::mutex> lk(manifest_mu_);
        return (int64_t) manifests_.size();
    }
    int64_t ram_manifest_bytes_held() const {
        if (!open_ || !cfg_.enabled) return 0;
        std::lock_guard<std::mutex> lk(manifest_mu_);
        return manifest_bytes_held_;
    }
    /// v0.3.6 S1: count of distinct active conversation chains currently held in `manifests_`
    /// (manifests that are NOT proper prefix ancestors of another deeper manifest in `manifests_`).
    int64_t ram_conversations_held() const;

    /// Hot-lane entry, called by the eviction site BEFORE it releases the checkpoint's page pins.
    /// `pages`/`keys` are the CkEntry's per-QSA-layer interleaved lists.  For every page not already
    /// held: claim it, allocate its host block, and hand the job to the worker, which waits the fork
    /// event, D2Hs the five components through the pinned ring on io_stream_, files the block (and the
    /// disk artifact), and only then releases the temporary claim back to the pool.
    /// On TRUE the service has taken OWNERSHIP of `state_block` (freed with cudaFreeHost/std::free per
    /// `state_pinned` once the manifest is built); the caller must NOT retire it.  On FALSE nothing was
    /// taken and the caller keeps its normal retire path.
    bool spill_checkpoint(PagedKvPool& kv, cudaStream_t compute_stream,
                          const std::vector<PageId>& pages, const std::vector<uint64_t>& keys,
                          int64_t logical_tokens,
                          char* state_block, int64_t state_bytes, bool state_pinned,
                          int64_t pos_next,
                          const std::vector<uint8_t*>& host_blocks = {});

    /// The read half: walk the token page chain to `upto`, find the deepest boundary with a manifest
    /// (RAM or --park disk) whose every page is present (host RAM or disk file).  Strict read-side
    /// verification (magic, version, geometry hash, length, 64-bit checksum) - any mismatch increments
    /// checksum_fails, deletes the corrupt artifact, and is a clean miss, never a crash.
    struct Restore {
        uint64_t boundary_key = 0;
        int64_t logical_pages = 0;
        int64_t pos_next = 0;
        std::vector<uint64_t> page_keys;             // interleaved per QSA layer, logical_pages * n_qsa
        std::vector<uint8_t> state_block;
        int64_t from_host_pages = 0, from_disk_pages = 0;
    };
    bool lookup_prefix(const std::vector<int32_t>& tokens, int64_t upto, Restore& out, uint64_t root_seed = 0);

    /// Mint one fresh VRAM slot per page key and queue the H2D of its packed bytes on dst_stream (from
    /// host RAM, or from a verified disk read into a temporary block).  out_pages is parallel to
    /// r.page_keys; the caller registers each with PrefixRadixIndex::seal_page.  Bails (releasing every
    /// slot it minted) if the pool refuses a page.
    /// M9-B B3: `skip_logical` leaves the oldest N logical pages unrestored - the hybrid restore takes those
    /// into the BasinKV host arena instead - and out_pages then covers the remaining
    /// (logical_pages - skip_logical) * n_qsa entries in order.  0 (the default) is the shipped call.
    bool restore_pages(PagedKvPool& kv, const Restore& r, cudaStream_t dst_stream,
                       std::vector<PageId>& out_pages, int64_t skip_logical = 0);

    /// M9-B B3 (HG_M9B_BASIN_HYBRID_RESTORE): fetch ONE page's packed bytes into a caller-owned buffer
    /// (host RAM tier first, then the verified --park artifact), WITHOUT minting a VRAM slot.  This is the
    /// read half of the hybrid restore: the serve main lane copies the bytes straight into a BasinKV host
    /// arena slot, so the page never costs the card any VRAM and the worker never touches the arena.
    /// `dst` must hold packed_bytes() bytes; `from_disk` reports which tier answered.
    bool fetch_packed_page(uint64_t hash, int32_t layer, uint8_t* dst, bool& from_disk);

    /// M9-B B3: the size of one packed page block, so a caller can allocate its own staging buffer.
    int64_t packed_bytes() const { return host_.packed_bytes(); }

    /// Disk-path helpers, public for the unit tests (they build artifacts by hand and corrupt them).
    std::string page_file_path(uint64_t hash, int32_t layer) const;
    std::string ckpt_file_path(uint64_t key) const;
    bool write_page_file(const Hash64PageKey& k, const uint8_t* packed);
    bool write_manifest_file(uint64_t key, int64_t pos_next, const std::vector<uint64_t>& page_keys,
                             const uint8_t* state, int64_t state_bytes);
    /// Block until the worker has landed every queued spill (every D2H done, every temporary claim back,
    /// every manifest filed).  The Gate 3 probe drains between spill and eviction so the tier state is
    /// deterministic at the eviction point.
    void drain();
    /// §358 (c): the worker thread NEVER touches PagedKvPool or the caller's block recycle list - the pool is
    /// not thread-safe and the main thread mutates it concurrently (the 352 Gate 4 race was process_job's
    /// kv.release_page at state_io_service.cpp:512 against main's alloc/claim/release).  process_job instead
    /// ENQUEUES the released claims and the handed-off state blocks; the MAIN thread drains them via this call
    /// at its own pool sites (serve: ck_save / ck_drop / ck_adopt / end_slot / close).  False = both empty.
    struct RetiredBlock { char* p; int64_t bytes; bool pinned; };
    bool take_retired(std::vector<PageId>& pages, std::vector<RetiredBlock>& blocks);
    /// Read + strictly verify one page file into `packed` (packed_bytes() long).  False = miss or corrupt
    /// (corrupt increments checksum_fails and unlinks the file).
    bool read_page_file(const std::string& path, uint64_t hash, int32_t layer, uint8_t* packed);
    /// Read + strictly verify one manifest.  False = miss or corrupt (same treatment).
    bool read_manifest(const std::string& path, uint64_t expect_key,
                       int64_t& pos_next, std::vector<uint64_t>& page_keys, std::vector<uint8_t>& state);

    static uint64_t fnv64(const void* p, int64_t n, uint64_t h = 1469598103934665603ULL);
    static uint64_t geometry_hash(const KvPageGeometry& g);

private:
    struct SpillJob {
        PagedKvPool* pool = nullptr;                  // outlives the service: close() drains before kv.close()
        uint64_t ck_key = 0;                          // the boundary key (deepest page key)
        std::vector<PageId> pages;                    // pages actually copied (claims held)
        std::vector<Hash64PageKey> page_keys;         // parallel
        std::vector<uint8_t*> blocks;                 // parallel destination blocks
        // M9-B B3 (HG_M9B_BASIN_HYBRID_RESTORE): pages whose bytes the MAIN THREAD already packed out of the
        // BasinKV host arena.  They need no D2H at all - the worker only files them (host tier, disk artifact,
        // manifest), which is what keeps the worker from ever touching the arena (the thread-safety law).
        std::vector<uint8_t*> host_blocks;            // owned by the job once accepted
        std::vector<Hash64PageKey> host_block_keys;   // parallel
        std::vector<Hash64PageKey> pinned_host_keys;  // temp RAM pins for deduped pages across the queue
        std::vector<Hash64PageKey> pinned_disk_keys;  // temp disk_page_refs_ pins for deduped pages
        std::vector<uint64_t> all_keys;               // the manifest's interleaved key list
        int64_t n_logical = 0, n_qsa = 0, pos_next = 0;
        char* state_block = nullptr;                  // owned once the spill is accepted
        int64_t state_bytes = 0;
        bool state_pinned = false;
        cudaEvent_t ev_fork = nullptr;                // recorded on the compute stream at spill time
    };

    void worker_main();
    bool process_job(SpillJob& job);                  // D2H through the ring, file, release claims
    void release_job_pins(SpillJob& job, bool disk_locked = false);
    void index_park_dir();                            // M10-A3: scan pre-existing park-disk/{pages,ckpt} on open()
    void flush_evicted_pages(std::vector<HostPagePool::EvictedPage>& evicted);
    void flush_ram_to_disk();                         // M10-A3: graceful close() flush of remaining RAM tier to disk
    static void on_host_evict(void* ctx, std::vector<HostPagePool::EvictedPage>& evicted);
    void disk_enforce_budget_locked();
    bool write_page_file_internal(const Hash64PageKey& k, const uint8_t* packed, bool enforce_budget);
    bool write_manifest_file_internal(uint64_t key, int64_t pos_next,
                                      const std::vector<uint64_t>& page_keys,
                                      const uint8_t* state, int64_t state_bytes,
                                      bool require_pages_on_disk);
    std::vector<Hash64PageKey> unique_ckpt_pages(const std::vector<uint64_t>& page_keys) const;
    void disk_unlink_page_locked(const Hash64PageKey& k);
    void disk_remove_ckpt_locked(uint64_t key, bool unlink_file, bool count_drop);
    void disk_register_ckpt_locked(uint64_t key, int64_t sz, const std::vector<uint64_t>& page_keys);
    void recouple_host_budget(int64_t manifest_bytes_held);
    bool evict_oldest_ram_manifest_for_space(uint64_t protect_key, int64_t target_free_bytes);
    void maybe_recalibrate_host_budget();
    static int64_t probe_os_avail_ram_mib();
    bool page_present(const Hash64PageKey& k);   // takes disk_mu_ itself: callers must NOT hold it   // RAM or disk file (no read)
    bool should_bypass_ram_for_new_spill(uint64_t ck_key, const std::vector<uint64_t>& all_keys,
                                        int64_t incoming_page_bytes, int64_t state_bytes,
                                        int64_t host_budget);
    void remember_manifest(uint64_t key, int64_t pos_next, const std::vector<uint64_t>& page_keys,
                           const uint8_t* state, int64_t state_bytes);

    struct RamManifest {
        int64_t pos_next = 0;
        std::vector<uint64_t> page_keys;
        std::vector<uint8_t> state;
        uint64_t seq = 0;
        int64_t restore_hits = 0;
        uint64_t last_touch_epoch = 0;
    };

    Config cfg_{};
    KvPageGeometry geo_{};
    uint64_t geo_hash_ = 0;
    int64_t n_qsa_ = 0;
    bool disk_on_ = false;
    HostPagePool host_;

    cudaStream_t io_stream_ = nullptr;
    uint8_t* ring_ = nullptr;                          // pinned bounce ring, allocated once at open
    int64_t ring_bytes_ = 0;

    // Disk accounting (guarded by disk_mu_): bytes held, LRU order, refcounts, and manifest ownership on disk.
    std::mutex disk_mu_;
    std::unordered_set<Hash64PageKey, Hash64PageKeyHash> disk_pages_;
    std::unordered_map<Hash64PageKey, int64_t, Hash64PageKeyHash> disk_page_bytes_;
    std::unordered_map<Hash64PageKey, int32_t, Hash64PageKeyHash> disk_page_refs_;
    std::unordered_map<Hash64PageKey, uint64_t, Hash64PageKeyHash> disk_page_seq_;
    std::unordered_map<uint64_t, int64_t> disk_ckpt_bytes_;
    std::unordered_map<uint64_t, std::vector<Hash64PageKey>> disk_ckpt_pages_;
    std::unordered_map<uint64_t, std::vector<uint64_t>> disk_ckpt_page_keys_;
    std::unordered_map<uint64_t, uint64_t> disk_ckpt_seq_;
    std::deque<Hash64PageKey> disk_page_lru_;
    std::deque<uint64_t> disk_ckpt_lru_;
    int64_t disk_bytes_held_ = 0;
    int64_t disk_ckpt_bytes_total_ = 0;
    uint64_t disk_seq_ = 0;

    // RAM manifests (guarded by manifest_mu_).
    mutable std::mutex manifest_mu_;
    std::unordered_map<uint64_t, RamManifest> manifests_;
    std::unordered_map<uint64_t, std::vector<Hash64PageKey>> ram_ckpt_pages_;
    std::deque<uint64_t> manifest_lru_;
    int64_t manifest_bytes_held_ = 0;
    uint64_t manifest_seq_ = 0;
    uint64_t spill_epoch_ = 0;

    // M19-S: runtime elastic host-RAM budget state (worker thread updates, readers use atomic load).
    std::atomic<int64_t> live_host_budget_bytes_{0};
    std::chrono::steady_clock::time_point last_elastic_probe_{};
    bool elastic_probe_seen_ = false;

    // The worker queue.
    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<SpillJob> queue_;
    bool busy_ = false;                                // a job is in process_job (guarded by q_mu_)
    std::thread worker_;
    bool stop_ = false;
    std::atomic<int64_t> outstanding_claims_{0};

    // §358 (c): resources handed off by the worker thread, drained ONLY on the main thread (take_retired;
    // close() also reaps, since it runs on the main thread while the pool outlives the service).
    std::mutex retire_mu_;
    std::vector<PageId> retired_pages_;
    std::vector<RetiredBlock> retired_blocks_;
    PagedKvPool* retire_pool_ = nullptr;      // the pool the claims belong to (set at spill enqueue)

    Census census_{};
    bool open_ = false;
};

}  // namespace hydragen
