// engine/src/hydragen/hydragen_v2_core_test.cpp - the standalone test + microbench for the HydraGen v2 core
// (§306 M0).  No server, no legacy pipeline: it drives the pools directly and prints the gate lines.
//
//   --unit    the module unit tests (pool accounting, page slots, radix dedup, state pool, admission gate)
//   --gate1   4 x 23.5K-token streams sharing a 16.7K prefix: conversation VRAM and the expert slots it leaves
//   --gate2   the mint/free cycle 1 -> 4 -> 1 -> 4 and the loud admission rejection
//   --gate4   the structural half of gate 4: spin-node census, overlap diamonds, the graph-key and wide-batch laws
//
// GPU runs are taken by hand under ~/g9/bench.lock (§306 build law); only --unit is registered with ctest.
#include "hydragen/paged_kv.hpp"
#include "hydragen/hg_env.hpp"   // §357 M6: the unified env surface graded by [m6 hg_env]
#include "hydragen/basin_kv.hpp"
#include "hydragen/state_io_service.hpp"
#include "hydragen/model_core.hpp"
#include "hydragen/step_executor.hpp"
#include "hydragen/vram_pool.hpp"
#include "hydragen/composition.hpp"
#include "hydragen/drafter_adapter.hpp"
#include "hydragen/dflash2_drafter.hpp"
#include "hydragen/dflash2_adapter.hpp"
#include "hydragen/ngram_suffix_adapter.hpp"
#include "hydragen/hybrid_drafter_adapter.hpp"
#include "hydragen/v2_kernels.hpp"
#include "hydragen/arch_adapter.hpp"    // §364 M10-A: the arch-adapter scaffold ([m10 arch_adapter])
#include "hydragen/qwen4_exp_adapter.hpp"
#include "hydragen/qwen35_moe_adapter.hpp"
#include "hydragen/layer_schedule.hpp"  // §364 M12: the layer-schedule contract ([m12 layer_schedule])
#include "hydragen/lora_adapter.hpp"    // M12-B: pluggable multi-LoRA & per-visit GPU LoRA adapter

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <csignal>
#ifndef _WIN32
#include <execinfo.h>   // M6-Win (§358): glibc-only crash backtrace; the _WIN32 build skips it below
#endif
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>
#include <random>
#include <limits>
#include <chrono>
#include <filesystem>

#ifdef _WIN32
// M6-Win (§358): MSVC has no setenv/unsetenv.  _putenv_s(name, value) is the setenv(..., ..., 1)
// form, and _putenv_s(name, "") REMOVES the variable - unsetenv's contract.  Shims only: the
// [m6 hg_env] / [m3 batch_auto_guard] bodies below stay byte-identical on both platforms.
static inline int setenv(const char* n, const char* v, int) { return _putenv_s(n, v); }
static inline int unsetenv(const char* n) { return _putenv_s(n, ""); }
#endif

// §349 M3-3: the --batch auto floor and the P3 bulk-open headroom predicates live in bulk_prefill.cpp
// (composition.hpp is outside this item's authorized set).  They are declared here, OUTSIDE the anonymous
// namespace below, exactly as hydragen_v2_serve.cpp declares them: this TU links hydragen_v2_core, which
// compiles bulk_prefill.cpp, so every CHECK in test_m3_batch_auto_guard grades the arithmetic the shipped
// fit loop and the shipped per-slot path actually run - not a shadow of it.  (A `namespace hydragen` block
// placed inside the anonymous namespace would shadow ::hydragen for the whole test body - the first build
// of this test failed exactly that way at the Dflash2Drafter site.)
namespace hydragen {
int64_t v2_bulk_min_free_mib();
int v2_bulk_open_headroom_action(int64_t free_mib, int64_t min_free_mib, int64_t tried_rows);
int64_t v2_pf_borrow_want_open(int64_t want_open, int64_t tier_bytes);
bool v2_bulk_kv_chunk_trip(int64_t active_non_hold, int64_t free_mib, int64_t chunk_kv_mib);
int64_t v2_auto_admit_min_tier_mib(int64_t boot_tier_mib);
int64_t v2_auto_admit_floor(int64_t boot_tier_mib, int64_t env_mib, bool env_set);
int64_t v2_auto_prefix_entries(int64_t cur, int64_t batch_slots, bool batch_auto, bool explicit_set);
bool v2_stage_basin_layer_qsa(const BasinKvHostArena& basin, const PagedKvPool& kv, int qsa_i, int64_t n_qsa,
                              const std::vector<PageId>& pages_seen, const std::vector<int32_t>& host_slots,
                              int64_t n_granules, int64_t page_size, uint8_t* slack_base, int64_t slack_bytes,
                              int32_t* pinned_pt_host, int64_t pinned_pt_cap,
                              cudaStream_t s, strata::kernels::QsaAttnPools& pools);
int64_t v2_default_prefill_chunk();   // §472 fix 1: the omitted-flag default (7168)
bool v2_total_is_12gib(size_t total_b);                                  // §472 fix 3: the 12 GB restore pre-check
bool v2_sio_restore_fundable_bytes(int64_t need_bytes, int64_t pool_free_bytes, int64_t driver_free_mib);
int64_t pf_gdn_tile_nb(int64_t n, int64_t base, int64_t GB, int64_t gdn_min_rows);   // §358 (a), bulk_prefill.cpp
}  // namespace hydragen

namespace {

using namespace hydragen;
using strata::core::ModelGeometry;
using strata::core::kCompiledGeometry;

int g_failures = 0;

/// Localize a sticky CUDA error to the test that caused it: an illegal access poisons the context and the failure
/// that gets printed is whichever call happens to notice first, so each test asks the question on entry.
void sync_check(const char* where) {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e == cudaSuccess) return;
    ++g_failures;
    std::printf("  FAIL CUDA context already poisoned before %s: %s\n", where, cudaGetErrorString(e));
}

#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            ++g_failures;                                                       \
            std::printf("  FAIL %s:%d: ", __FILE__, __LINE__);                  \
            std::printf(__VA_ARGS__);                                           \
            std::printf("\n");                                                  \
        }                                                                       \
    } while (0)

#define OK(...) std::printf("  ok  "), std::printf(__VA_ARGS__), std::printf("\n")

/// Wall clock in ms for the §343 M4-2 probe's draft timing (the drafter's own census is separate).
static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

const int64_t MiB = 1024 * 1024;

/// §308: the GDN recurrent state is BF16 by default; --gdn-state fp32 selects the oracle/debug mode.  Every gate
/// runs in the selected mode, and the unit suite checks both.
bool g_gdn_bf16 = true;

/// The pack whose manifest prices an expert slot (the stride figure the slot census divides by).
std::string g_pack_dir = "/home/thirteenthd/.models_backup/Strata-data/packs/iq3_xxs";

// The loaded-model gates (M1-G1) run against the same model the §303 yardstick arm ran: the frozen `v0a-v3`
// config's pack, native shards and learned expert profile, verbatim.
std::string g_native_gguf =
    "/home/thirteenthd/.models_backup/Strata-data/models/IQ3_XXS/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
std::string g_ple_gguf =
    "/home/thirteenthd/.models_backup/Strata-data/models/IQ3_XXS/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf";
std::string g_expert_profile = "/home/thirteenthd/hydragen-experimental/expert-profile-learned-7292092bd2.bin";

/// The §303 measured baseline, from ms01's `~/g9/opt298/logs/strata-v0a-v3.log` (build-303, `v0a-v3`):
/// 4 slot sessions at 0.58 GiB each = 2.33 GiB of conversation VRAM, and an expert cache of 2,344 slots
/// (3.84 GiB) priced against what that left.  Gate 1 re-allocates the SAME VRAM to the paged pools, so the
/// slot figure is a reallocation of a measured baseline, not a model of the card.
constexpr int64_t kLegacySessionMiB = 2386;      // 4 x 0.58 GiB
constexpr int64_t kLegacySlots = 2344;
constexpr double kLegacySlotMiB = 1.677;         // 3.84 GiB / 2344 slots

/// The mean expert slot stride from the pack's own manifest (bytes per expert per layer, averaged over layers).
/// Falls back to the legacy measured stride when the manifest is not on this box.
double slot_stride_mib(const std::string& path) {
    std::ifstream f(path);
    if (!f) return kLegacySlotMiB;
    std::string line;
    long long total = 0, n = 0;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        long long layer, gu, dt, off, blob;
        if (!(ss >> layer >> gu >> dt >> off >> blob)) continue;
        total += blob;
        ++n;
    }
    if (n == 0) return kLegacySlotMiB;
    return (double) total / (double) n / (double) MiB;
}

std::vector<int32_t> make_tokens(int64_t n, uint64_t seed) {
    std::vector<int32_t> t((size_t) n);
    uint64_t s = seed;
    for (int64_t i = 0; i < n; ++i) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        t[(size_t) i] = (int32_t) (s >> 33);            // deterministic, vocabulary-sized
    }
    return t;
}

// ---------------------------------------------------------------- unit tests

void test_geometry() {
    std::printf("[geometry]\n");
    std::string err;
    const KvPageGeometry g = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    CHECK(err.empty(), "geometry: %s", err.c_str());
    CHECK(g.native_granule == 4, "the QSA native granule is 4 cells, got %lld", (long long) g.native_granule);
    CHECK(g.n_qsa_layers == 12, "12 QSA layers expected, got %lld", (long long) g.n_qsa_layers);
    // 64 tokens x (2 x 512 INT8 codes + 16 FP16 scales + 16 pooled FP16 indexer rows x 128 values x 2 B)
    CHECK(g.kv_codes_bytes == 65536, "K/V codes: %lld", (long long) g.kv_codes_bytes);
    CHECK(g.kv_scale_bytes == 2048, "scales: %lld", (long long) g.kv_scale_bytes);
    CHECK(g.idx_key_bytes == 4096, "pooled indexer rows: %lld", (long long) g.idx_key_bytes);
    CHECK(g.page_bytes == 71680, "page bytes: %lld", (long long) g.page_bytes);
    CHECK(g.pages_per_chunk == 64, "pages per 2 MiB chunk: %lld", (long long) g.pages_per_chunk);
    CHECK(g.bytes_per_token_all_layers() == 13440, "bytes/token: %lld", (long long) g.bytes_per_token_all_layers());
    // The kernel stride law: every component's stride divides the 2 MiB chunk exactly (no packing slack), and the
    // codes group is exactly one 2 MiB codes chunk per tensor.
    CHECK(g.comp_stride[kCompK] == 32768 && g.comp_stride[kCompV] == 32768, "codes stride: %lld / %lld",
          (long long) g.comp_stride[kCompK], (long long) g.comp_stride[kCompV]);
    CHECK(g.comp_stride[kCompKS] == 1024 && g.comp_stride[kCompVS] == 1024, "scale stride: %lld / %lld",
          (long long) g.comp_stride[kCompKS], (long long) g.comp_stride[kCompVS]);
    CHECK(g.comp_stride[kCompIdx] == 4096, "indexer stride: %lld", (long long) g.comp_stride[kCompIdx]);
    for (int c = 0; c < kCompCount; ++c)
        CHECK((2 * MiB) % g.comp_stride[c] == 0, "component %d's stride %lld does not divide the chunk", c,
              (long long) g.comp_stride[c]);
    CHECK(g.comp_ppc[kCompK] == 64 && g.comp_ppc[kCompKS] == 2048 && g.comp_ppc[kCompIdx] == 512,
          "slots per component chunk: codes %lld scales %lld indexer %lld",
          (long long) g.comp_ppc[kCompK], (long long) g.comp_ppc[kCompKS], (long long) g.comp_ppc[kCompIdx]);
    OK("%s", g.describe().c_str());
    std::string e2;
    const KvPageGeometry bad = KvPageGeometry::for_model(kCompiledGeometry, 63, e2);
    CHECK(!bad.page_bytes && !e2.empty(), "a page that is not a whole granule must be refused");
}

void test_pool() {
    std::printf("[vram_pool]\n");
    std::string err;
    VramPool pool;
    CHECK(pool.open(64 * MiB, 8 * MiB, err), "open: %s", err.c_str());
    CHECK(pool.chunk_bytes() == 2 * MiB, "granularity should be 2 MiB, got %lld", (long long) pool.chunk_bytes());
    const int64_t f0 = pool.free_chunks();
    auto a = pool.take(Consumer::Kv);
    CHECK(a != 0, "the first take must succeed");
    CHECK(pool.free_chunks() == f0, "a fresh mint does not change the free list");
    CHECK(pool.stats().minted_chunks == 1, "one chunk minted, got %lld", (long long) pool.stats().minted_chunks);
    pool.give(a, Consumer::Kv);
    CHECK(pool.free_chunks() == f0 + 1, "the chunk must be parked");
    auto b = pool.take(Consumer::ExpertCache);
    CHECK(b == a, "a parked chunk must be reused, not re-minted");
    CHECK(pool.stats().minted_chunks == 1, "reuse must not mint");
    // The floor: 8 chunks of floor, 64 MiB budget = 32 chunks.  Fill to the floor with KV: the line is the
    // CAPACITY the cache can still reach (parked free chunks plus the unminted headroom), not the free list alone.
    std::vector<strata::core::VmmChunk> kv_fill;
    for (auto c = pool.take(Consumer::Kv); c != 0; c = pool.take(Consumer::Kv)) kv_fill.push_back(c);
    const int64_t capacity = pool.free_chunks() + (pool.stats().budget_chunks - pool.stats().minted_chunks);
    CHECK(capacity == pool.floor_chunks(), "KV must stop exactly at the floor: capacity %lld floor %lld",
          (long long) capacity, (long long) pool.floor_chunks());
    CHECK(pool.stats().refused_floor > 0, "the refusal must be counted");
    CHECK(pool.probe(1, Consumer::ExpertCache), "the cache may still take at the floor");
    CHECK(!pool.probe(1, Consumer::Kv), "KV may not take at the floor");
    for (auto c : kv_fill) pool.give(c, Consumer::Kv);      // the KV fill was a probe, not a holding
    // Budget: the cache may mint to the ceiling, and then everyone is refused.
    std::vector<strata::core::VmmChunk> drained;
    for (auto c = pool.take(Consumer::ExpertCache); c != 0; c = pool.take(Consumer::ExpertCache)) drained.push_back(c);
    CHECK(pool.stats().minted_chunks == 32, "the cache may mint the whole budget, got %lld",
          (long long) pool.stats().minted_chunks);
    CHECK(pool.take(Consumer::ExpertCache) == 0, "the budget must cap the cache too");
    CHECK(pool.stats().refused_budget > 0, "the budget refusal must be counted");
    CHECK(pool.leak_count() == 0, "leak count: %lld", (long long) pool.leak_count());
    pool.give(b, Consumer::ExpertCache);
    pool.give(b, Consumer::ExpertCache);          // a double give must be counted, never a phantom chunk
    CHECK(pool.stats().double_gives == 1, "double give counted: %lld", (long long) pool.stats().double_gives);
    CHECK(pool.leak_count() == 0, "leak count after the double give: %lld", (long long) pool.leak_count());
    for (auto c : drained) pool.give(c, Consumer::ExpertCache);
    CHECK(pool.close() == 0, "close must find nothing outstanding");
}

void test_range_map() {
    sync_check("[vram_pool range]");
    std::printf("[vram_pool range]\n");
    std::string err;
    VramPool pool;
    CHECK(pool.open(32 * MiB, 0, err), "open: %s", err.c_str());
    strata::core::VmmRange r;
    CHECK(r.reserve(16 * MiB), "reserve 16 MiB of VA");
    CHECK(pool.map_range(r, 0, 4, Consumer::Kv), "map 4 chunks");
    CHECK(pool.stats().kv_chunks == 4, "4 chunks held by KV");
    CHECK(r.mapped(0) && r.mapped(3) && !r.mapped(4), "the map window");
    if (cudaMemset(r.base(), 0xAB, 8 * MiB) != cudaSuccess) CHECK(false, "the mapped VA is not writable");
    sync_check("the 8 MiB memset of the mapped window");
    CHECK(pool.unmap(r, 2, Consumer::Kv), "unmap chunk 2");
    CHECK(pool.stats().kv_chunks == 3 && pool.free_chunks() == 1, "the unmapped chunk is parked");
    CHECK(pool.leak_count() == 0, "leaks: %lld", (long long) pool.leak_count());
    for (int64_t i = 0; i < 4; ++i) pool.unmap(r, i, Consumer::Kv);      // the rest, in order
    CHECK(pool.stats().kv_chunks == 0 && pool.leak_count() == 0, "everything handed back: kv %lld leaks %lld",
          (long long) pool.stats().kv_chunks, (long long) pool.leak_count());
    CHECK(pool.close() == 0, "close clean");
}

// §334-B1b: `release_free` is the only door a parked chunk has back to the driver, and therefore the only way the
// expert tier - whose segments are minted driver-direct, outside this pool - can use bytes the KV pool gave up.
// The accounting law the unit exists to hold: `free_chunks` AND `minted_chunks` fall together, so `leak_count()`
// stays 0 and `close()` still finds nothing outstanding.
void test_release_free() {
    sync_check("[vram_pool release_free]");
    std::printf("[vram_pool release_free]\n");
    std::string err;
    VramPool pool;
    CHECK(pool.open(64 * MiB, 0, err), "open: %s", err.c_str());
    const int64_t G = pool.chunk_bytes();
    std::vector<strata::core::VmmChunk> h;
    for (int i = 0; i < 4; ++i) {
        const auto c = pool.take(Consumer::Kv);
        CHECK(c != 0, "take %d", i);
        h.push_back(c);
    }
    CHECK(pool.stats().minted_chunks == 4 && pool.free_chunks() == 0, "4 minted, none parked");
    CHECK(pool.release_free(64 * MiB) == 0, "an empty free list releases nothing");
    pool.give(h[0], Consumer::Kv);
    pool.give(h[1], Consumer::Kv);
    CHECK(pool.free_chunks() == 2, "two chunks parked");
    CHECK(pool.release_free(G + G / 2) == G, "release_free must cap at max_bytes");
    CHECK(pool.free_chunks() == 1 && pool.stats().minted_chunks == 3, "free and minted fall together");
    CHECK(pool.leak_count() == 0, "leak count after a release: %lld", (long long) pool.leak_count());
    CHECK(pool.release_free(64 * MiB) == G, "the rest of the free list goes");
    CHECK(pool.free_chunks() == 0 && pool.stats().minted_chunks == 2, "minted counts only what the driver still owes");
    CHECK(pool.stats().releases == 2, "the releases are counted: %lld", (long long) pool.stats().releases);
    CHECK(pool.leak_count() == 0, "leak count after both releases: %lld", (long long) pool.leak_count());
    const auto again = pool.take(Consumer::Kv);
    CHECK(again != 0 && pool.stats().minted_chunks == 3, "a released chunk is re-minted, never resurrected");
    pool.give(again, Consumer::Kv);
    pool.give(h[2], Consumer::Kv);
    pool.give(h[3], Consumer::Kv);
    CHECK(pool.close() == 0, "close must find nothing outstanding");
}

void test_pages_and_radix() {
    sync_check("[paged_kv + radix]");
    std::printf("[paged_kv + radix]\n");
    std::string err;
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    VramPool pool;
    CHECK(pool.open(256 * MiB, 0, err), "open: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 4096, err), "kv open: %s", err.c_str());

    // A page's address is stable and its chunk is zeroed on first backing.
    PageId p0 = kv.alloc_page(0);
    CHECK(p0 != kNoPage, "alloc_page");
    CHECK(kv.page_addr(p0) != nullptr && kv.is_mapped(p0), "the slot is backed");
    PageId p1 = kv.alloc_page(0);
    CHECK(kv.page_addr(p1) == kv.page_addr(p0) + geo.comp_stride[kCompK], "slots are carved out of one chunk");
    // Every component is its own contiguous arena, addressed exactly the way the paged kernels address it:
    // slot L at L * stride.  The five arenas are distinct, and one slot's backing covers all five.
    for (int c = 0; c < kCompCount; ++c) {
        CHECK(kv.comp_addr(p1, c) == kv.comp_addr(p0, c) + geo.comp_stride[c],
              "component %d: slot 1 at slot 0 + stride", c);
        CHECK(kv.comp_addr(p0, c) != nullptr, "component %d has an address", c);
    }
    for (int a = 0; a < kCompCount; ++a)
        for (int b = a + 1; b < kCompCount; ++b)
            CHECK(kv.comp_addr(p0, a) != kv.comp_addr(p0, b), "components %d and %d are separate arenas", a, b);

    // Release -> cached (address kept, still mapped) -> re-alloc reuses it.
    kv.release_page(p1);
    CHECK(kv.refcount(p1) == 0, "refcount 0 after release");
    CHECK(kv.is_mapped(p1), "a refcount==0 page stays cached and mapped");
    PageId again = kv.alloc_page(0);
    CHECK(again == p1, "a cached slot is reused before a new one");
    kv.release_page(p0);
    kv.release_page(again);          // this section borrowed the slots; the radix section takes them over

    // Radix: the same tokens attach the same pages (admission / burst dedup).
    PrefixRadixIndex idx;
    std::vector<int32_t> toks = make_tokens(256, 12345);
    std::vector<PageId> a_pages, b_pages;
    std::vector<uint64_t> a_keys, b_keys;
    auto ra = idx.attach_prefix(kv, toks, 256, a_pages, a_keys);
    CHECK(ra.pages_new == 48 && ra.pages_hit == 0, "first attach: 12 layers x 4 pages new, got new %lld hit %lld",
          (long long) ra.pages_new, (long long) ra.pages_hit);
    auto rb = idx.attach_prefix(kv, toks, 256, b_pages, b_keys);
    CHECK(rb.pages_hit == 48 && rb.pages_new == 0, "second attach: all hits, got new %lld hit %lld",
          (long long) rb.pages_new, (long long) rb.pages_hit);
    CHECK(a_pages == b_pages, "the same content maps to the same slots");
    CHECK(a_keys == b_keys, "the same content hashes to the same keys");
    CHECK(kv.refcount(a_pages[0]) == 2, "the shared page has refcount 2");

    // Seal dedup: an independently grown page with the same content rebinds to the shared one.
    bool deduped = false;
    PageId mine = kv.alloc_page(3);
    PageId sealed = idx.seal_page(kv, 3, 0, toks.data(), mine, deduped);
    CHECK(deduped, "the seal must dedup against the existing page");
    CHECK(sealed != mine, "the caller's duplicate is replaced");
    CHECK(kv.refcount(mine) == 0, "the duplicate goes back to the cached pool");
    idx.release(kv, 3, a_keys[3], sealed);      // the sealing stream's own holder, once the duplicate is gone

    // Refcount free: releasing every holder leaves the page cached, and LRU eviction returns chunks.
    CHECK(pool.stats().kv_chunks > 0, "some chunks are held");
    for (size_t i = 0; i < a_pages.size(); ++i) idx.release(kv, (int) (i % 12), a_keys[i], a_pages[i]);
    for (size_t i = 0; i < b_pages.size(); ++i) idx.release(kv, (int) (i % 12), b_keys[i], b_pages[i]);
    CHECK(idx.keyed_pages() == 0, "every key whose page died is dropped, %lld left", (long long) idx.keyed_pages());
    const int64_t evicted = kv.evict_cached(100000);
    CHECK(evicted > 0, "LRU eviction must unmap cached pages, got %lld", (long long) evicted);
    CHECK(pool.stats().kv_chunks == 0, "every KV chunk is back in the pool, %lld left",
          (long long) pool.stats().kv_chunks);
    CHECK(kv.census().leaks == 0, "double releases counted as leaks: %lld", (long long) kv.census().leaks);
    CHECK(pool.leak_count() == 0, "pool leaks: %lld", (long long) pool.leak_count());
    CHECK(kv.close() == 0, "kv close: no slot still claimed");
    CHECK(pool.close() == 0, "pool close: nothing outstanding");
}

void test_state_pool_and_gate() {
    sync_check("[stream_state + admission]");
    std::printf("[stream_state + admission]\n");
    std::string err;
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    VramPool pool;
    CHECK(pool.open(1024 * MiB, 0, err), "open: %s", err.c_str());
    StreamStatePool states;
    CHECK(states.open(kCompiledGeometry, pool, err, g_gdn_bf16), "states open: %s", err.c_str());
    const double mib = (double) states.bytes().total / (double) MiB;
    OK("one active stream's GDN+PLE state: %.1f MiB (state %.1f, conv %.1f, PLE %.1f) in %s mode", mib,
       (double) states.bytes().state_bytes / (double) MiB, (double) states.bytes().conv_bytes / (double) MiB,
       (double) states.bytes().ple_bytes / (double) MiB, states.bytes().gdn_bf16 ? "bf16" : "fp32");
    // The dual-mode law (§308): fp32 is exactly 2x the BF16 recurrent state, and the conv history and the PLE
    // window never change width - FP32 in both modes.
    const StreamStateBytes b16 = StreamStateBytes::for_model(kCompiledGeometry, true);
    const StreamStateBytes b32 = StreamStateBytes::for_model(kCompiledGeometry, false);
    CHECK(b16.state_bytes * 2 == b32.state_bytes, "state width: bf16 %lld fp32 %lld",
          (long long) b16.state_bytes, (long long) b32.state_bytes);
    CHECK(b16.conv_bytes == b32.conv_bytes && b16.ple_bytes == b32.ple_bytes,
          "conv/PLE stay FP32 in both modes: conv %lld/%lld ple %lld/%lld",
          (long long) b16.conv_bytes, (long long) b32.conv_bytes, (long long) b16.ple_bytes, (long long) b32.ple_bytes);
    CHECK(b16.gdn_bytes == b16.state_bytes + b16.conv_bytes, "the state region and the conv region are disjoint");
    OK("dual-mode state: bf16 %.1f MiB/stream, fp32 %.1f MiB/stream (the §308 toggle)",
       (double) b16.total / (double) MiB, (double) b32.total / (double) MiB);
    auto h = states.acquire(7);
    CHECK(h.gdn_state != nullptr && h.ple_hist != nullptr, "acquire");
    CHECK(states.active() == 1, "one active stream");
    // A checkpoint round-trip: write a pattern, save, clobber, load, read it back.
    cudaError_t ce = cudaMemset(h.gdn_state, 0x5A, (size_t) states.bytes().gdn_bytes);
    if (ce != cudaSuccess) CHECK(false, "the state is not writable: %s", cudaGetErrorString(ce));
    CHECK(states.save_checkpoint(999, h, nullptr) == 0, "save_checkpoint");
    ce = cudaMemset(h.gdn_state, 0x00, (size_t) states.bytes().gdn_bytes);
    if (ce != cudaSuccess) CHECK(false, "clobber: %s", cudaGetErrorString(ce));
    CHECK(states.load_checkpoint(999, h, nullptr) == 0, "load_checkpoint");
    std::vector<unsigned char> probe(64);
    ce = cudaMemcpy(probe.data(), h.gdn_state, 64, cudaMemcpyDeviceToHost);
    if (ce != cudaSuccess) CHECK(false, "read back: %s", cudaGetErrorString(ce));
    CHECK(probe[0] == 0x5A && probe[63] == 0x5A, "the checkpoint restored the state");
    CHECK(states.drop_checkpoint(999) == 1, "drop_checkpoint");
    CHECK(states.release(h), "release");
    CHECK(states.active() == 0, "no active stream");
    CHECK(pool.stats().state_chunks == 0, "the state's chunks went back to the pool");
    CHECK(pool.leak_count() == 0, "leaks: %lld", (long long) pool.leak_count());

    // The admission gate: the VRAM floor refuses, and so does the SLA line once the executor reports.
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 4096, err), "kv open: %s", err.c_str());
    pool.set_expert_cache_floor_bytes(900 * MiB);
    AdmissionGate gate;
    AdmissionGate::Config cfg;
    cfg.max_interactive_step_ms = 40;
    gate.configure(cfg);
    AdmissionDecision d = gate.check(kv, states, pool, geo, 23500);
    CHECK(!d.admit && d.reason == AdmissionDecision::Reason::OverloadedVramFloor, "the floor must refuse: %s",
          d.describe().c_str());
    pool.set_expert_cache_floor_bytes(0);
    d = gate.check(kv, states, pool, geo, 23500);
    CHECK(d.admit, "with no floor the stream fits: %s", d.describe().c_str());
    // The SLA line needs something to project from: two streams active, one more would be the third row.
    std::vector<StreamStatePool::Handle> live;
    live.push_back(states.acquire(101));
    live.push_back(states.acquire(102));
    CHECK(live[0].gdn_state != nullptr && live[1].gdn_state != nullptr, "two streams active for the SLA line");
    gate.report_step(120.0, 4);                       // 30 ms/row: the next step would be 3 rows = 90 ms
    d = gate.check(kv, states, pool, geo, 64);
    CHECK(!d.admit && d.reason == AdmissionDecision::Reason::OverloadedSla, "the SLA must refuse: %s",
          d.describe().c_str());
    OK("%s", d.describe().c_str());
    for (auto& hh : live) states.release(hh);
    CHECK(kv.close() == 0 && states.close() == 0 && pool.close() == 0, "all closed clean");
}

static void test_step_laws() {
    std::printf("[step_executor]\n");
    StepBatch b;
    for (int i = 0; i < 3; ++i) { StepRow r; r.stream_id = i; b.rows.push_back(r); }
    CHECK(b.bucket() == 4, "T=3 captures into the 4 bucket, got %lld", (long long) b.bucket());
    b.rows.resize(16);
    CHECK(b.bucket() == 16, "T=16 is the top bucket");
    b.rows.resize(17);
    CHECK(b.bucket() < 0, "T=17 has no bucket: the batch is refused, never split");
    b.rows.resize(13);
    b.rows[0].decode = false;
    b.rows[0].tokens = 512;
    CHECK(!b.pure_decode() && b.bucket() == 16, "a mixed batch keys on rows (%lld), not cells (%lld)",
          (long long) b.T(), (long long) b.cells());
}

// §343 M4-2: the DF2P v1 index parser, with no GPU and no real pack.  The parser is the drafter's whole
// on-disk contract (magic, version, cfg keys, tensor table, and the shape gate that keeps a pack written
// for a different drafter from being half-loaded), so it is unit-checked before any board time is spent.
static void test_df2_index() {
    std::printf("[dflash2_drafter]\n");
    auto pack_of = [](const std::string& index) {
        std::string out;
        uint32_t h[3];
        std::memcpy(h, "DF2P", 4); h[1] = 1; h[2] = (uint32_t) index.size();
        out.append((const char*) h, 12);
        out += index;
        out.append(4096, 0);
        return out;
    };
    const std::string good =
        "cfg hidden 2560\ncfg layers 5\ncfg heads 32\ncfg kv_heads 8\ncfg head_dim 128\ncfg inter 7680\n"
        "cfg window 2048\ncfg rope_theta 10000000\ncfg eps 1e-6\ncfg rank 256\ncfg mask_token 248077\n"
        "cfg vocab 248320\ncfg taps 5,15,25,35,45\ncfg conv_group 16\ncfg conv_kernel 2\ncfg block 8\n"
        "t layers.0.attn.q_proj.weight q4_0 4096 2560 0 5242880\n"
        "t layers.0.attention_conv.kernel_projection.weight q4_0 640 2560 5242880 921600\n"
        "t norm.weight f32 2560 1 6164480 10240\n";
    {
        const std::string blob = pack_of(good);
        hydragen::Df2PackIndex idx;
        std::string err;
        CHECK(hydragen::df2_parse_index((const uint8_t*) blob.data(), blob.size(), idx, err),
              "df2p parse of a valid index: %s", err.c_str());
        CHECK(idx.N == 2560 && idx.L == 5 && idx.NH == 32 && idx.NKV == 8 && idx.HD == 128 &&
              idx.I == 7680 && idx.window == 2048 && idx.rank == 256 && idx.mask_token == 248077 &&
              idx.vocab == 248320, "df2p cfg scalars");
        CHECK(idx.taps.size() == 5 && idx.taps[0] == 5 && idx.taps[4] == 45, "df2p taps");
        CHECK(idx.conv_kernel == 2 && idx.block == 8 && idx.group == 16, "df2p conv keys present");
        // The conv scratch law: 4 * (N / conv_group) and half of it, which is the shipped pack's
        // kernel_projection row width (640 x 2560 at conv_group 16).
        CHECK(idx.dyn_stride == 640 && idx.dyn_half == 320, "df2p derived conv row (4 * N / conv_group)");
        CHECK(idx.tensors.size() == 3 && idx.data_bytes == 6164480 + 10240, "df2p tensor table");
        CHECK(idx.find("norm.weight") != nullptr && idx.find("nope") == nullptr, "df2p find");
    }
    {   // the rejections: wrong magic, wrong version, a shape this drafter was not written for
        std::string bad = pack_of(good);
        bad[0] = 'X';
        hydragen::Df2PackIndex idx;
        std::string err;
        CHECK(!hydragen::df2_parse_index((const uint8_t*) bad.data(), bad.size(), idx, err),
              "df2p rejects a wrong magic");
        bad = pack_of(good);
        uint32_t ver = 2;
        std::memcpy(bad.data() + 4, &ver, 4);
        CHECK(!hydragen::df2_parse_index((const uint8_t*) bad.data(), bad.size(), idx, err),
              "df2p rejects a wrong version");
        std::string wrong = good;
        wrong = wrong.replace(0, wrong.find('\n') + 1, "cfg hidden 4096\n");
        const std::string blob2 = pack_of(wrong);
        CHECK(!hydragen::df2_parse_index((const uint8_t*) blob2.data(), blob2.size(), idx, err),
              "df2p rejects a shape it was not written for");
        const std::string trunc = pack_of(good);
        CHECK(!hydragen::df2_parse_index((const uint8_t*) trunc.data(), 8, idx, err),
              "df2p rejects a pack shorter than its header");
    }
    {   // the family gate's named refusals (v0.3.3 Stage A, Rulings 1 and 2)
        hydragen::Df2PackIndex idx;
        std::string err;
        auto rejects = [&](const std::string& index, const char* what) {
            const std::string blob = pack_of(index);
            CHECK(!hydragen::df2_parse_index((const uint8_t*) blob.data(), blob.size(), idx, err), "%s", what);
        };
        // A copy of the valid index with one key rewritten (empty `repl` deletes the key).
        auto mutate = [&](const std::string& needle, const std::string& repl) {
            std::string s = good;
            const std::string::size_type p = s.find(needle);
            CHECK(p != std::string::npos, "fixture can find %s to rewrite it", needle.c_str());
            return s.replace(p, needle.size(), repl);
        };
        // Ruling 1: conv_kernel and block are required, not defaulted.
        rejects(mutate("cfg conv_kernel 2\n", ""), "df2p rejects an index with no conv_kernel key");
        rejects(mutate("cfg block 8\n", ""), "df2p rejects an index with no block key");
        rejects(mutate("cfg conv_kernel 2", "cfg conv_kernel 3"), "df2p rejects conv_kernel other than 2");
        rejects(mutate("cfg block 8", "cfg block 16"), "df2p rejects block other than kRows");
        // Ruling 2: a tap layer cannot be listed twice.
        rejects(mutate("cfg taps 5,15,25,35,45", "cfg taps 5,15,25,35,35"),
                "df2p rejects a repeated tap layer");
        // The conv row law: the group must divide N, and the pack's own kernel_projection must match the row.
        rejects(mutate("cfg conv_group 16", "cfg conv_group 7"),
                "df2p rejects a conv_group that does not divide the hidden");
        rejects(mutate("kernel_projection.weight q4_0 640", "kernel_projection.weight q4_0 512"),
                "df2p rejects kernel_projection rows that disagree with conv_group x hidden");
    }
}

// §345 M4-3B: the SpecPilot allocator, with no GPU.  The gate-4 posture is decided by this function on
// every decode window, so its greedy marginal growth, the k_max ceilings, the conf_floor and the
// canonical descending-k_i order are unit-checked before any board time is spent.
static void test_specpilot_alloc() {
    std::printf("[specpilot_alloc]\n");
    const double W[9] = {0.0, 19.5, 26.0, 32.2, 38.4, 44.5, 52.2, 60.5, 69.0};   // W_solo seed
    const double Wm[9] = {0.0, 20.0, 29.0, 38.0, 46.5, 55.8, 64.5, 73.0, 81.3};  // W_multi seed
    // The k_max ceilings (the ledger rule, ROWS incl. anchor): C==1 -> T_cap, C==2 -> min(4, T_cap-1),
    // C>=3 -> min(3, T_cap-C+1).
    CHECK(hydragen::specpilot_kmax(1, 8) == 8 && hydragen::specpilot_kmax(2, 8) == 4 &&
          hydragen::specpilot_kmax(3, 8) == 3 && hydragen::specpilot_kmax(4, 8) == 3, "k_max ceilings");
    CHECK(hydragen::specpilot_kmax(4, 5) == 2 && hydragen::specpilot_kmax(2, 3) == 2,
          "k_max ceilings at tight T_cap");
    double p[4][7];
    int avail[4], cap[4];
    // ROUND 2 (2b): k_i is ROWS and starts at 1 (the disable).  Strong drafts at C=2 (D=0): growth
    // stops where the marginal rule crosses - at T=6 the step 5.42*8.3/52.2 = 0.862 exceeds the best
    // remaining S = 0.9^3 = 0.729.
    for (int i = 0; i < 4; ++i) for (int m = 0; m < 7; ++m) p[i][m] = 0.9;
    avail[0] = avail[1] = 8; cap[0] = cap[1] = 4;
    {
        const hydragen::SpecPilotPlan pl = hydragen::specpilot_allocate(2, p, avail, cap, W, 8, 0.0, 0.0);
        CHECK(pl.k[0] == 3 && pl.k[1] == 3 && pl.T == 6, "C=2 strong drafts grow to T=6 (k=%d,%d T=%d)",
              pl.k[0], pl.k[1], pl.T);
        CHECK(pl.order[0] == 0 && pl.order[1] == 1, "ties break by stream index");
    }
    // Weak drafts: EVERY stream stays at the k_i=1 disable (anchor row, zero drafts) - the posture
    // never drops below it (k_i=0 would starve a stream).
    for (int i = 0; i < 4; ++i) for (int m = 0; m < 7; ++m) p[i][m] = 0.05;
    {
        const hydragen::SpecPilotPlan pl = hydragen::specpilot_allocate(2, p, avail, cap, W, 8, 0.0, 0.0);
        CHECK(pl.k[0] == 1 && pl.k[1] == 1 && pl.T == 2, "weak drafts keep the (1,1) disable");
    }
    // conf_floor gates growth where the marginal rule alone would pass: at p=0.8 the run reaches
    // (3,2) T=5 with no floor (the T=5 step 4.24*7.7/44.5 = 0.734 exceeds the best S = 0.8^2 = 0.64),
    // but a 0.9 floor sits above S=0.8 and blocks even the first growth.
    for (int i = 0; i < 4; ++i) for (int m = 0; m < 7; ++m) p[i][m] = 0.8;
    {
        const hydragen::SpecPilotPlan g = hydragen::specpilot_allocate(2, p, avail, cap, W, 8, 0.0, 0.0);
        CHECK(g.k[0] == 3 && g.k[1] == 2 && g.T == 5, "p=0.8 grows to (3,2) with no floor (k=%d,%d T=%d)",
              g.k[0], g.k[1], g.T);
        const hydragen::SpecPilotPlan f = hydragen::specpilot_allocate(2, p, avail, cap, W, 8, 0.9, 0.0);
        CHECK(f.k[0] == 1 && f.k[1] == 1, "conf_floor 0.9 blocks the S=0.8 growth");
    }
    // ROUND 2 (2b) draft-cost term at C>1: the FIRST draft on a stream pays D_launch on top of dW.
    // At C=4 with the W_multi seed, D=0 grows to T=8 (k=(2,2,2,2)); D=50 makes even the cheapest
    // growth need S > 4*(9.3+50)/46.5 = 5.10, so every stream stays disabled at T=4.
    for (int i = 0; i < 4; ++i) for (int m = 0; m < 7; ++m) p[i][m] = 0.9;
    avail[0] = avail[1] = avail[2] = avail[3] = 8;
    cap[0] = cap[1] = cap[2] = cap[3] = 3;
    {
        const hydragen::SpecPilotPlan g = hydragen::specpilot_allocate(4, p, avail, cap, Wm, 8, 0.0, 0.0);
        CHECK(g.T == 8 && g.k[0] == 2 && g.k[1] == 2 && g.k[2] == 2 && g.k[3] == 2,
              "C=4 D=0 grows to T=8 (k=%d,%d,%d,%d T=%d)", g.k[0], g.k[1], g.k[2], g.k[3], g.T);
        const hydragen::SpecPilotPlan d = hydragen::specpilot_allocate(4, p, avail, cap, Wm, 8, 0.0, 50.0);
        CHECK(d.T == 4 && d.k[0] == 1 && d.k[1] == 1 && d.k[2] == 1 && d.k[3] == 1,
              "C=4 D=50 disables every stream (T=%d)", d.T);
    }
    // The monotonic marginal step dW = max(5.0, W[T+1]-W[T]): a FLAT cost table still prices each
    // row at 5.0 ms, so growth stops at E*5/30 > 0.9, i.e. E > 5.4: four growths, T=6.
    const double Wf[9] = {0.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0};
    {
        const hydragen::SpecPilotPlan pl = hydragen::specpilot_allocate(2, p, avail, cap, Wf, 8, 0.0, 0.0);
        CHECK(pl.T == 6 && pl.k[0] == 3 && pl.k[1] == 3, "dW floor 5.0 on a flat table (T=%d)", pl.T);
    }
    // A stream with nothing available (or capped below 1 by the page-edge law) still rides its anchor
    // row: k_i = 1, never 0.
    for (int m = 0; m < 7; ++m) p[0][m] = 0.05;
    avail[0] = 0; cap[0] = 0;
    for (int m = 0; m < 7; ++m) p[1][m] = 0.9;
    {
        const hydragen::SpecPilotPlan pl = hydragen::specpilot_allocate(2, p, avail, cap, W, 8, 0.0, 0.0);
        CHECK(pl.k[0] == 1 && pl.k[1] >= 2, "avail/cap 0 still rides the anchor row (k=%d,%d)",
              pl.k[0], pl.k[1]);
    }
    // Canonical descending-k_i order: the row order is a function of the k multiset alone, so every
    // permutation of the same posture collapses to one spec-graph key.
    for (int i = 0; i < 4; ++i) for (int m = 0; m < 7; ++m) p[i][m] = 0.01;
    for (int m = 0; m < 7; ++m) p[0][m] = 0.9;
    avail[0] = avail[1] = avail[2] = avail[3] = 8;
    cap[0] = cap[1] = cap[2] = cap[3] = 3;
    {
        hydragen::SpecPilotPlan pl = hydragen::specpilot_allocate(4, p, avail, cap, Wm, 8, 0.0, 0.0);
        CHECK(pl.k[0] == 3 && pl.k[1] == 1 && pl.k[2] == 1 && pl.k[3] == 1 && pl.T == 6,
              "C=4 one-strong-stream posture (k=%d,%d,%d,%d T=%d)", pl.k[0], pl.k[1], pl.k[2], pl.k[3], pl.T);
        CHECK(pl.order[0] == 0 && pl.order[1] == 1 && pl.order[2] == 2 && pl.order[3] == 3,
              "descending-k order puts the grown stream first, ties by index");
    }
    // ROUND 2 (2c) S_req: the honest C->C+1 threshold.  C=4 W_multi D=0: 4*9.3/46.5 = 0.800;
    // D=50: 4*59.3/46.5 = 5.103; solo C=1: 6.5/19.5 = 0.333 (no D term at C==1).
    CHECK(std::abs(hydragen::specpilot_sreq(4, Wm, 0.0) - 4.0 * 9.3 / 46.5) < 1e-9, "S_req C=4 D=0");
    CHECK(std::abs(hydragen::specpilot_sreq(4, Wm, 50.0) - 4.0 * 59.3 / 46.5) < 1e-9, "S_req C=4 D=50");
    CHECK(std::abs(hydragen::specpilot_sreq(1, W, 50.0) - 6.5 / 19.5) < 1e-9, "S_req solo excludes D");
    // The EWMA fold: alpha 0.08, out-of-table samples ignored.
    double Wt[9] = {0.0, 19.5, 26.0, 32.2, 38.4, 44.5, 52.2, 60.5, 69.0};
    hydragen::specpilot_note_window(Wt, 4, 100.0);
    CHECK(std::abs(Wt[4] - (0.92 * 38.4 + 0.08 * 100.0)) < 1e-9, "EWMA alpha 0.08");
    hydragen::specpilot_note_window(Wt, 9, 100.0);
    hydragen::specpilot_note_window(Wt, 4, -1.0);
    CHECK(std::abs(Wt[4] - (0.92 * 38.4 + 0.08 * 100.0)) < 1e-9, "out-of-table and non-positive samples ignored");
}

// ---------------------------------------------------------------- §346 M4-4A: [v2_gpu_topk]
// The unit's claim is BIT-IDENTITY between the GPU Top-64 path and the shipped CPU sampler.  The two sampler
// replicas below are verbatim transcriptions of hydragen_v2_serve.cpp sample_row / sample_row_topk64 with the
// Slot's sampler fields passed as a struct - serve.cpp is a binary, not a library, so the replica is the only
// way to hold the kernel to the sampler's exact law here.  The law: the argmax scan keeps the FIRST max
// (strict >), the top-k boundary admits only on STRICTLY greater (ties keep the SMALLER id), the kept list is
// ascending by value with larger ids at lower indices inside a tie group, and the draw walks it top-down.
struct SamplerCfg { double temperature; int top_k; double top_p; };

static int32_t ref_sample_row(const float* logits, int64_t n_vocab, const SamplerCfg& c, std::mt19937_64& rng) {
    if (c.temperature <= 0.0) {
        int64_t best = 0;
        float bv = logits[0];
        for (int64_t v = 1; v < n_vocab; ++v) if (logits[v] > bv) { bv = logits[v]; best = v; }
        return (int32_t) best;
    }
    const int want = c.top_k > 0 ? std::min(c.top_k, 64) : 64;
    std::vector<std::pair<float, int>> top;
    top.reserve((size_t) want + 1);
    for (int64_t v = 0; v < n_vocab; ++v) {
        const float lg = logits[v] / (float) c.temperature;
        if ((int) top.size() < want) {
            size_t at = 0;
            while (at < top.size() && top[at].first < lg) ++at;
            top.insert(top.begin() + (long) at, {lg, (int) v});
        } else if (lg > top.front().first) {
            size_t at = 1;
            while (at < top.size() && top[at].first < lg) ++at;
            top.front() = {lg, (int) v};
            std::rotate(top.begin(), top.begin() + 1, top.begin() + (long) at);
        }
    }
    const double mx = (double) top.back().first;
    double sum = 0.0;
    for (auto& e : top) sum += std::exp((double) e.first - mx);
    double cut = sum;
    if (c.top_p < 1.0) {
        double acc = 0.0;
        for (size_t i = top.size(); i-- > 0;) {
            acc += std::exp((double) top[i].first - mx);
            if (acc >= c.top_p * sum) { cut = acc; break; }
        }
    }
    std::uniform_real_distribution<double> u(0.0, cut);
    const double pick = u(rng);
    double acc = 0.0;
    for (size_t i = top.size(); i-- > 0;) {
        acc += std::exp((double) top[i].first - mx);
        if (acc >= pick) return (int32_t) top[i].second;
    }
    return (int32_t) top.back().second;
}

static int32_t ref_sample_topk64(const float* top_val, const int32_t* top_id, const SamplerCfg& c,
                                 std::mt19937_64& rng) {
    if (c.temperature <= 0.0) return top_id[0];
    int avail = 0;
    while (avail < 64 && top_id[avail] >= 0) ++avail;
    int want = c.top_k > 0 ? std::min(c.top_k, 64) : 64;
    want = std::min(want, avail);
    if (want <= 0) return 0;
    std::vector<std::pair<float, int>> top;
    top.reserve((size_t) want);
    for (int j = want; j-- > 0;)
        top.push_back({top_val[j] / (float) c.temperature, (int) top_id[j]});
    const double mx = (double) top.back().first;
    double sum = 0.0;
    for (auto& e : top) sum += std::exp((double) e.first - mx);
    double cut = sum;
    if (c.top_p < 1.0) {
        double acc = 0.0;
        for (size_t i = top.size(); i-- > 0;) {
            acc += std::exp((double) top[i].first - mx);
            if (acc >= c.top_p * sum) { cut = acc; break; }
        }
    }
    std::uniform_real_distribution<double> u(0.0, cut);
    const double pick = u(rng);
    double acc = 0.0;
    for (size_t i = top.size(); i-- > 0;) {
        acc += std::exp((double) top[i].first - mx);
        if (acc >= pick) return (int32_t) top[i].second;
    }
    return (int32_t) top.back().second;
}

static void test_v2_gpu_topk() {
    sync_check("[v2_gpu_topk]");
    const int64_t n_vocab = kCompiledGeometry.n_vocab;
    const int ne = 6;
    std::vector<float> h((size_t) ne * n_vocab, 0.0f);
    std::mt19937_64 hrng(20261210ull);
    std::uniform_real_distribution<float> ud(-30.0f, 30.0f);
    auto row = [&](int r) { return h.data() + (size_t) r * n_vocab; };
    for (int64_t v = 0; v < n_vocab; ++v) { row(0)[v] = ud(hrng); row(1)[v] = ud(hrng); }
    for (int64_t v = 0; v < n_vocab; ++v) row(2)[v] = 0.5f;                    // every id ties
    for (int64_t v = 0; v < n_vocab; ++v) row(3)[v] = 4.9f;
    for (int id = 1000; id <= 1100; ++id) row(3)[id] = 5.0f;                   // 101-way tie at the boundary
    for (int64_t v = 0; v < n_vocab; ++v) row(4)[v] = ud(hrng);
    row(4)[7] = -INFINITY; row(4)[8] = INFINITY; row(4)[9] = INFINITY;         // +inf tie -> id 8 first
    row(4)[10] = -INFINITY; row(4)[11] = 1e38f;                                // extreme finite
    for (int64_t v = 0; v < n_vocab; ++v) row(5)[v] = ud(hrng);
    row(5)[0] = std::numeric_limits<float>::quiet_NaN();                       // NaN must not displace
    row(5)[5] = 100.0f;                                                        // the finite max
    row(5)[6] = std::numeric_limits<float>::quiet_NaN();

    float* d_logits = nullptr; float* d_sv = nullptr; int32_t* d_si = nullptr;
    float* h_tv = nullptr; int32_t* h_ti = nullptr; float* h_tv2 = nullptr; int32_t* h_ti2 = nullptr;
    CHECK(cudaMalloc((void**) &d_logits, (size_t) ne * n_vocab * 4) == cudaSuccess, "d_logits");
    CHECK(cudaMalloc((void**) &d_sv, (size_t) ne * v2k::kTopkBlocksPerRow * 64 * 4) == cudaSuccess, "d_sv");
    CHECK(cudaMalloc((void**) &d_si, (size_t) ne * v2k::kTopkBlocksPerRow * 64 * 4) == cudaSuccess, "d_si");
    CHECK(cudaHostAlloc((void**) &h_tv, (size_t) ne * 64 * 4, cudaHostAllocDefault) == cudaSuccess, "h_tv");
    CHECK(cudaHostAlloc((void**) &h_ti, (size_t) ne * 64 * 4, cudaHostAllocDefault) == cudaSuccess, "h_ti");
    CHECK(cudaHostAlloc((void**) &h_tv2, (size_t) ne * 64 * 4, cudaHostAllocDefault) == cudaSuccess, "h_tv2");
    CHECK(cudaHostAlloc((void**) &h_ti2, (size_t) ne * 64 * 4, cudaHostAllocDefault) == cudaSuccess, "h_ti2");
    CHECK(cudaMemcpy(d_logits, h.data(), (size_t) ne * n_vocab * 4, cudaMemcpyHostToDevice) == cudaSuccess,
          "upload logits");
    CHECK(v2k::logits_topk64_rows(d_logits, ne, n_vocab, d_sv, d_si, h_tv, h_ti, 0), "topk64 launch");
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "topk64 sync");

    // The order law on every row: descending by value, ties by strictly smaller id, ids unique until the pad.
    for (int r = 0; r < ne; ++r) {
        const float* tv = h_tv + (size_t) r * 64;
        const int32_t* ti = h_ti + (size_t) r * 64;
        bool ok = true;
        for (int j = 1; j < 64; ++j) {
            if (ti[j] < 0) continue;                       // padded tail
            if (ti[j - 1] < 0) { ok = false; break; }      // pad then value: not a tail
            if (!(tv[j] <= tv[j - 1])) { ok = false; break; }
            if (tv[j] == tv[j - 1] && !(ti[j] > ti[j - 1])) { ok = false; break; }
        }
        CHECK(ok, "row %d: descending value, ties by ascending id", r);
    }
    // Exact ties: an all-equal row keeps ids 0..63; the 101-way boundary tie keeps the 64 SMALLEST ids.
    bool r2 = true, r3 = true;
    for (int j = 0; j < 64; ++j) {
        if (h_ti[(size_t) 2 * 64 + j] != j) r2 = false;
        if (h_ti[(size_t) 3 * 64 + j] != 1000 + j) r3 = false;
    }
    CHECK(r2, "all-equal row keeps ids 0..63 (got %d..%d)", h_ti[2 * 64], h_ti[2 * 64 + 63]);
    CHECK(r3, "boundary tie keeps the smaller ids (got %d..%d)", h_ti[3 * 64], h_ti[3 * 64 + 63]);
    // Negative/extreme: the +inf tie goes to the smaller id, then the extreme finite, and -inf sits below
    // every finite value.
    CHECK(h_ti[4 * 64] == 8 && h_ti[4 * 64 + 1] == 9 && h_ti[4 * 64 + 2] == 11,
          "inf/extreme order (got %d,%d,%d want 8,9,11)", h_ti[4 * 64], h_ti[4 * 64 + 1], h_ti[4 * 64 + 2]);
    // NaN must not displace a finite value: the finite max stays top-1 and no NaN reaches the output.
    CHECK(h_ti[5 * 64] == 5, "NaN does not displace the finite max (top id %d want 5)", h_ti[5 * 64]);
    bool no_nan = true;
    for (int r = 0; r < ne; ++r)
        for (int j = 0; j < 64; ++j) if (h_tv[(size_t) r * 64 + j] != h_tv[(size_t) r * 64 + j]) no_nan = false;
    CHECK(no_nan, "no NaN in any top-64 output");
    // Exact set/order vs a CPU reference sort on the random rows: (value DESC, id ASC) over the full row.
    for (int r = 0; r < 2; ++r) {
        std::vector<int32_t> idx((size_t) n_vocab);
        std::iota(idx.begin(), idx.end(), 0);
        const float* lv = row(r);
        std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
            return lv[a] != lv[b] ? lv[a] > lv[b] : a < b;
        });
        bool ok = true;
        for (int j = 0; j < 64; ++j)
            if (h_ti[(size_t) r * 64 + j] != idx[(size_t) j] || h_tv[(size_t) r * 64 + j] != lv[idx[(size_t) j]])
                ok = false;
        CHECK(ok, "row %d: exact top-64 set and order vs CPU sort", r);
    }
    // Determinism: the same input re-reduced gives byte-identical pairs.
    CHECK(v2k::logits_topk64_rows(d_logits, ne, n_vocab, d_sv, d_si, h_tv2, h_ti2, 0), "topk64 re-launch");
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "topk64 re-sync");
    CHECK(std::memcmp(h_tv, h_tv2, (size_t) ne * 64 * 4) == 0 && std::memcmp(h_ti, h_ti2, (size_t) ne * 64 * 4) == 0,
          "two runs byte-identical");
    // temp=0: the GPU top-1 IS the CPU argmax scan's answer on every NaN-free row.  Row 5 (NaN at id 0) is
    // deliberately EXCLUDED from the sampler comparisons: the shipped CPU scan's answer there is degenerate
    // (no comparison against NaN succeeds, so it returns id 0), while the §346 kernel law drops NaN and
    // returns the finite max.  The serve path cannot reach that divergence: the gate census pins 0 NaN.
    for (int r = 0; r < ne - 1; ++r) {
        std::mt19937_64 a(4242), b(4242);
        const SamplerCfg c{0.0, 64, 1.0};
        const int32_t cpu = ref_sample_row(row(r), n_vocab, c, a);
        const int32_t gpu = ref_sample_topk64(h_tv + (size_t) r * 64, h_ti + (size_t) r * 64, c, b);
        CHECK(cpu == gpu, "row %d temp=0: cpu %d gpu %d", r, cpu, gpu);
    }
    // temp=0.2 fixed seed: identical draws through the identical exp/top_p/rng loop, across sampler shapes.
    const SamplerCfg cfgs[] = {{0.2, 64, 1.0}, {0.2, 40, 0.9}, {0.2, 0, 0.8}, {0.5, 64, 1.0}, {1.0, 5, 1.0}};
    for (int r = 0; r < ne - 1; ++r) {
        for (const SamplerCfg& c : cfgs) {
            std::mt19937_64 a(20261210ull + (uint64_t) r * 977 + (uint64_t) c.top_k), b(a);
            const int32_t cpu = ref_sample_row(row(r), n_vocab, c, a);
            const int32_t gpu = ref_sample_topk64(h_tv + (size_t) r * 64, h_ti + (size_t) r * 64, c, b);
            CHECK(cpu == gpu, "row %d temp=%.1f top_k=%d top_p=%.1f: cpu %d gpu %d",
                  r, c.temperature, c.top_k, c.top_p, cpu, gpu);
        }
    }
    cudaFree(d_logits); cudaFree(d_sv); cudaFree(d_si);
    cudaFreeHost(h_tv); cudaFreeHost(h_ti); cudaFreeHost(h_tv2); cudaFreeHost(h_ti2);
    std::printf("[v2_gpu_topk]\n");
}

// ---------------------------------------------------------------- §541 M9-A ITEM 1: [m9a_agi_gather_hygiene]
// Two laws in one arm, both from the A-GI 400 (`begin_window: gather_indexer failed`, 16/16 on the
// 4-simultaneous coalesce wave, --no-prefix-cache, N_fresh=300).
//
// (1) THE GATHER'S SLOT LAW - what begin_window relies on for every DIRTY stream in a wave.  Row b lives in
// page `page_table[b / rows_per_page]`: a slot >= 0 reads the paged IDX arena at `slot * rows_per_page +
// b % rows_per_page`; slot == -1 (an absent page) and a spilled entry <= -2 with no host arena wired read
// ZEROS; a spilled entry <= -2 with the layer's mapped-pinned Idx arena wired reads host slot `-(slot + 2)`
// and counts one host read (the §375 discriminator).  One launch pins all four cases.
//
// (2) THE ERROR-SLOT LAW - the bug.  The shipped wrapper judged its own launch with `cudaGetLastError() ==
// cudaSuccess`, which cannot tell its launch from an UNCONSUMED status a tolerated probe left in the calling
// thread's last-error slot: CUDA records every non-success return there and a successful call never clears
// it, so an `cudaEventQuery`/`cudaStreamQuery` that answered cudaErrorNotReady (the expected answer for work
// still moving) made the NEXT gather read as a launch failure.  The planted probe below is that shape.  After
// it the gather must still run, still produce the right bytes, and still leave a clean error slot.  A launch
// that genuinely fails is still convicted: `take_inherited` clears what it INHERITED (and prints it) before
// the launch, so any code found after the launch came from the launch itself.
static void test_m9a_agi_gather_hygiene() {
    sync_check("[m9a_agi_gather_hygiene]");
    const int idx_dim = 8, rows_per_page = 2, n_bid = 6;      // three pages, two indexer rows each
    const int32_t h_pt[3] = { 0, -1, -2 };                    // live page, absent page, spilled page
    std::vector<uint16_t> h_arena((size_t) 2 * rows_per_page * idx_dim, 0);
    std::vector<uint16_t> h_host((size_t) rows_per_page * idx_dim, 0);
    for (int r = 0; r < 2 * rows_per_page; ++r)               // arena rows 0..3 (slot 0 holds rows 0-1)
        for (int d = 0; d < idx_dim; ++d) h_arena[(size_t) r * idx_dim + d] = (uint16_t) (1000 + r * 10 + d);
    for (int r = 0; r < rows_per_page; ++r)                   // host slot 0 = spilled page 2
        for (int d = 0; d < idx_dim; ++d) h_host[(size_t) r * idx_dim + d] = (uint16_t) (2000 + r * 10 + d);

    uint16_t* d_arena = nullptr; uint16_t* d_dense = nullptr; int32_t* d_pt = nullptr;
    unsigned long long* d_hits = nullptr; uint16_t* h_host_pin = nullptr;
    CHECK(cudaMalloc((void**) &d_arena, h_arena.size() * 2) == cudaSuccess, "d_arena");
    CHECK(cudaMalloc((void**) &d_dense, (size_t) n_bid * idx_dim * 2) == cudaSuccess, "d_dense");
    CHECK(cudaMalloc((void**) &d_pt, sizeof h_pt) == cudaSuccess, "d_pt");
    CHECK(cudaMalloc((void**) &d_hits, sizeof(unsigned long long)) == cudaSuccess, "d_hits");
    CHECK(cudaHostAlloc((void**) &h_host_pin, h_host.size() * 2, cudaHostAllocDefault) == cudaSuccess, "host arena");
    CHECK(cudaMemcpy(d_arena, h_arena.data(), h_arena.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess, "arena up");
    CHECK(cudaMemcpy(d_pt, h_pt, sizeof h_pt, cudaMemcpyHostToDevice) == cudaSuccess, "page table up");
    CHECK(cudaMemcpy(h_host_pin, h_host.data(), h_host.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess, "host arena up");
    CHECK(cudaMemset(d_hits, 0, sizeof(unsigned long long)) == cudaSuccess, "hits zero");

    // (1) the slot law, on a clean error slot.
    CHECK(v2k::idx_gather_f16(d_arena, d_pt, d_dense, n_bid, idx_dim, rows_per_page, 0, h_host_pin, d_hits),
          "gather launch (clean slot)");
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "gather sync");
    std::vector<uint16_t> got((size_t) n_bid * idx_dim, 0);
    CHECK(cudaMemcpy(got.data(), d_dense, got.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "gather down");
    unsigned long long hits = 0;
    CHECK(cudaMemcpy(&hits, d_hits, sizeof hits, cudaMemcpyDeviceToHost) == cudaSuccess, "hits down");
    auto row_at = [&](int b) { return got.data() + (size_t) b * idx_dim; };
    for (int b = 0; b < n_bid; ++b) {
        const char* what = nullptr; const uint16_t* want = nullptr;
        if (b < rows_per_page) { what = "arena slot 0"; want = &h_arena[(size_t) b * idx_dim]; }
        else if (b < 2 * rows_per_page) { what = "absent page reads zeros"; want = nullptr; }
        else { what = "spilled page from the host arena"; want = &h_host[(size_t) (b - 2 * rows_per_page) * idx_dim]; }
        bool ok = true;
        for (int d = 0; d < idx_dim; ++d) ok = ok && (row_at(b)[d] == (want ? want[d] : 0));
        CHECK(ok, "row %d: %s", b, what);
    }
    CHECK(hits == 2ULL, "the spilled rows counted 2 host reads, got %llu", hits);

    // (2) the hygiene law.  A tolerated probe that tolerates its own non-success answer must consume it:
    // cudaEventQuery(NULL) is the deterministic shape of "the probe answered something the caller accepts".
    const cudaError_t probe = cudaEventQuery(nullptr);
    CHECK(probe != cudaSuccess, "the planted probe must answer non-success (got %d)", (int) probe);
    CHECK(cudaPeekAtLastError() != cudaSuccess, "the planted probe must leave its code PENDING in the slot");
    CHECK(hg_query_take(probe) == probe, "hg_query_take returns the probe's own code, unchanged");
    CHECK(cudaGetLastError() == cudaSuccess, "hg_query_take consumed the code the probe left pending");

    // Plant an UNCONSUMED code - exactly what the census probes used to leave - and gather again.  The gather
    // must succeed, must produce the same bytes, and must not carry the planted code into the next call.
    const cudaError_t planted = cudaEventQuery(nullptr);
    CHECK(planted != cudaSuccess, "the planted code must be non-success (got %d)", (int) planted);
    CHECK(v2k::idx_gather_f16(d_arena, d_pt, d_dense, n_bid, idx_dim, rows_per_page, 0, h_host_pin, d_hits),
          "gather with an inherited pending error must NOT fail (the A-GI false negative)");
    CHECK(cudaGetLastError() == cudaSuccess, "the gather consumed the error it inherited, not left it pending");
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "gather sync 2");
    std::fill(got.begin(), got.end(), (uint16_t) 0);
    CHECK(cudaMemcpy(got.data(), d_dense, got.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "gather down 2");
    bool same = true;
    for (int b = 0; b < n_bid; ++b)
        for (int d = 0; d < idx_dim; ++d)
            same = same && row_at(b)[d] == (b < rows_per_page ? h_arena[(size_t) b * idx_dim + d]
                                       : (b < 2 * rows_per_page ? 0
                                                                : h_host[(size_t) (b - 2 * rows_per_page) * idx_dim + d]));
    CHECK(same, "the second gather produced the same bytes as the first");

    // The scatter side of the same law: a sealed row goes back to its slot, and a row whose page is absent or
    // spilled keeps its home UNWRITTEN (the dense window stays the row's only copy).
    std::vector<uint16_t> sealed((size_t) n_bid * idx_dim, 0);
    for (size_t i = 0; i < sealed.size(); ++i) sealed[i] = (uint16_t) (3000 + (int) i);
    CHECK(cudaMemcpy(d_dense, sealed.data(), sealed.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess, "sealed up");
    CHECK(v2k::idx_scatter_f16(d_dense, d_arena, d_pt, 1, idx_dim, rows_per_page, 0), "scatter row 1 (slot 0)");
    CHECK(v2k::idx_scatter_f16(d_dense, d_arena, d_pt, 2, idx_dim, rows_per_page, 0), "scatter row 2 (slot -1)");
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "scatter sync");
    std::fill(h_arena.begin(), h_arena.end(), (uint16_t) 0);
    CHECK(cudaMemcpy(h_arena.data(), d_arena, h_arena.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "arena down");
    bool s_ok = true;
    for (int d = 0; d < idx_dim; ++d) {
        s_ok = s_ok && h_arena[(size_t) 1 * idx_dim + d] == sealed[(size_t) 1 * idx_dim + d];   // row 1 landed
        s_ok = s_ok && h_arena[(size_t) 0 * idx_dim + d] == (uint16_t) (1000 + d);              // row 0 untouched
    }
    CHECK(s_ok, "the scatter wrote the sealed row to its slot and nothing else");

    // (3) §541 A-GI ITEM 1c: the same law on a REPORTED FAILURE, not only on a tolerated probe.  The live A-GI
    // chain was ExpertCache::fill_slot_blocking reporting a failed cudaMemcpy and leaving code 1 pending for the
    // next idx_gather_f16 launch (serve-i1-hit1.log:354 then :355).  The shape below fails at parameter
    // validation - a HostToDevice copy whose source is a DEVICE address - so it cannot poison the context, and
    // it is the same code (1, invalid argument) the production site reported.  The report must name its own
    // site AND leave the thread slot clean, and the gather that follows must inherit nothing.  The sibling paths
    // (fill_slot, fill_slot_queued, fill_slot_queued_parts, sync_queued, verify_slot) carry the identical
    // consume by construction; they are not forced here because no failure can be injected into them without an
    // asynchronous copy that could fault and take the context with it.
    {
        strata::core::ExpertCache xc;
        std::string xerr;
        CHECK(xc.open(2, 1, 2, 4096, xerr), "the tiny expert cache opens: %s", xerr.c_str());
        if (xc.valid()) {
            CHECK(!xc.fill_slot_blocking(0, reinterpret_cast<const uint8_t*>(d_arena), xerr, 4096),
                  "fill_slot_blocking rejects a HostToDevice copy whose source is device memory");
            CHECK(xerr.find("ExpertCache::fill_slot_blocking") != std::string::npos,
                  "the report names its own site: %s", xerr.c_str());
            CHECK(cudaGetLastError() == cudaSuccess,
                  "fill_slot_blocking consumed the code it reported (ITEM 1c), got %d", (int) cudaGetLastError());
            CHECK(v2k::idx_gather_f16(d_arena, d_pt, d_dense, n_bid, idx_dim, rows_per_page, 0, h_host_pin, d_hits),
                  "gather after a reported expert-cache failure must see a clean slot");
            CHECK(cudaGetLastError() == cudaSuccess, "the gather inherited nothing from the reported failure");
            CHECK(cudaDeviceSynchronize() == cudaSuccess, "gather sync 3");
        } else {
            std::printf("[m9a_agi_gather_hygiene] expert-cache failure-hygiene clause skipped: %s\n", xerr.c_str());
        }
        xc.close();
    }

    cudaFree(d_arena); cudaFree(d_dense); cudaFree(d_pt); cudaFree(d_hits); cudaFreeHost(h_host_pin);
    std::printf("[m9a_agi_gather_hygiene]\n");
}

// ---------------------------------------------------------------- §347 M3-1: [coalesce_plan]
// The wave planner is pure logic in composition.hpp, so the unit scores the SAME function the serve wave
// executes.  Clauses: the dedup prefix is the longest page-aligned shared prefix at >= 256 tokens, only
// when every live segment starts at the same cell; the leader reads it once; the divergent suffixes pack
// greedily so no chunk exceeds the granted width, every take is page-aligned, and every segment reads
// exactly boundary - pos rows in total.
static void test_coalesce_plan() {
    std::printf("[coalesce_plan]\n");
    using Seg = CompositionHook::CoalesceSeg;
    using Plan = CompositionHook::CoalescePlan;
    const int64_t pt = 64;
    std::vector<std::vector<int32_t>> keep;   // the tokens must outlive every plan call
    auto build = [&](int nseg, int64_t len, int64_t shared, int64_t pos_each) {
        std::vector<Seg> segs;
        for (int i = 0; i < nseg; ++i) {
            std::vector<int32_t> t((size_t) len);
            for (int64_t j = 0; j < len; ++j)
                t[(size_t) j] = (j < shared) ? (int32_t) (1000 + j) : (int32_t) (100000 + 1000 * i + j);
            keep.push_back(std::move(t));
            Seg s;
            s.id = i;
            s.toks = keep.back().data();
            s.prompt_tokens = len;
            s.pos = pos_each;
            segs.push_back(s);
        }
        return segs;
    };
    auto invariants = [&](const Plan& p, const std::vector<Seg>& segs, int64_t max_pack) -> bool {
        std::vector<int64_t> sum(segs.size(), 0);
        for (const auto* group : {&p.leader_prefix, &p.passes})
            for (const auto& c : *group) {
                if (c.seg.empty() || c.seg.size() != c.take.size()) return false;
                int64_t tot = 0;
                for (size_t j = 0; j < c.seg.size(); ++j) {
                    if (c.take[j] <= 0 || c.take[j] % pt) return false;
                    sum[(size_t) c.seg[j]] += c.take[j];
                    tot += c.take[j];
                }
                if (tot > max_pack) return false;
            }
        for (size_t i = 0; i < segs.size(); ++i) {
            const int64_t b = ((segs[i].prompt_tokens - 1) / pt) * pt;
            const int64_t want = b > segs[i].pos ? b - segs[i].pos : 0;
            if (sum[i] != want) return false;
        }
        return true;
    };
    {   // (1) 4 x 4096 sharing 1024 at width 8192: dedup 1024, one leader chunk, suffixes pack in 2 passes.
        auto segs = build(4, 4096, 1024, 0);
        Plan p = CompositionHook::coalesce_plan(segs, pt, 8192);
        CHECK(p.dedup_prefix == 1024, "shared 1024: dedup %lld, want 1024", (long long) p.dedup_prefix);
        CHECK(p.leader_prefix.size() == 1 && p.leader_prefix[0].take[0] == 1024,
              "the leader reads the shared prefix in one chunk");
        CHECK(p.passes.size() == 2, "suffixes 4x3008 at width 8192 pack in 2 passes, got %zu", p.passes.size());
        CHECK(invariants(p, segs, 8192), "packing invariants (1)");
        OK("4x4096 shared 1024: dedup %lld, leader chunks %zu, suffix passes %zu",
           (long long) p.dedup_prefix, p.leader_prefix.size(), p.passes.size());
    }
    {   // (2) shared 192 < the 256 floor: no dedup, everything packs from 0.
        auto segs = build(4, 1024, 192, 0);
        Plan p = CompositionHook::coalesce_plan(segs, pt, 8192);
        CHECK(p.dedup_prefix == 0, "shared 192 must fall under the 256 floor, got %lld", (long long) p.dedup_prefix);
        CHECK(p.leader_prefix.empty(), "no leader prefix without dedup");
        CHECK(p.passes.size() == 1 && p.passes[0].seg.size() == 4, "one 4-segment pass of the 960-row suffixes");
        CHECK(invariants(p, segs, 8192), "packing invariants (2)");
        OK("shared 192: dedup 0, one 4-segment pass");
    }
    {   // (3) divergence at token 500: the prefix floors to 448 (7 whole pages).
        auto segs = build(4, 1024, 500, 0);
        Plan p = CompositionHook::coalesce_plan(segs, pt, 8192);
        CHECK(p.dedup_prefix == 448, "divergence at 500: dedup must floor to 448, got %lld",
              (long long) p.dedup_prefix);
        CHECK(invariants(p, segs, 8192), "packing invariants (3)");
        OK("divergence at 500: dedup %lld (page-floored)", (long long) p.dedup_prefix);
    }
    {   // (4) segments starting at different cells: dedup is refused, packing starts at each segment's pos.
        auto segs = build(4, 1024, 1024, 0);
        segs[2].pos = 64;
        Plan p = CompositionHook::coalesce_plan(segs, pt, 8192);
        CHECK(p.dedup_prefix == 0, "mixed start cells must refuse dedup");
        CHECK(invariants(p, segs, 8192), "packing invariants (4)");
        OK("mixed start cells: dedup 0, per-segment totals still exact");
    }
    {   // (5) one segment: no dedup, the shipped single-slot chunk shape (4032 rows at width 2048).
        auto segs = build(1, 4096, 4096, 0);
        Plan p = CompositionHook::coalesce_plan(segs, pt, 2048);
        CHECK(p.dedup_prefix == 0 && p.leader_prefix.empty(), "one segment never dedups");
        CHECK(p.passes.size() == 2 && p.passes[0].seg.size() == 1, "4032 rows at width 2048: 2 single-seg chunks");
        CHECK(p.passes.size() == 2 && p.passes[0].take[0] == 2048 && p.passes[1].take[0] == 1984,
              "chunk sizes 2048 + 1984");
        CHECK(invariants(p, segs, 2048), "packing invariants (5)");
        OK("single segment: the shipped chunk shape is preserved");
    }
    {   // (6) narrow width: no chunk exceeds the granted width, every take page-aligned.
        auto segs = build(4, 2500, 0, 0);
        Plan p = CompositionHook::coalesce_plan(segs, pt, 3000);
        CHECK(p.dedup_prefix == 0, "no shared tokens: no dedup");
        CHECK(invariants(p, segs, 3000), "packing invariants (6)");
        OK("width 3000 over 4x2496: %zu passes, budget respected", p.passes.size());
    }
    {   // (7) a dead segment (prompt under one page) rides nothing; the live ones still dedup among themselves.
        auto segs = build(4, 1024, 1024, 0);
        segs[1].prompt_tokens = 64;   // boundary 0: nothing to read
        Plan p = CompositionHook::coalesce_plan(segs, pt, 8192);
        CHECK(p.dedup_prefix == 960, "the three live segments dedup to 960, got %lld", (long long) p.dedup_prefix);
        CHECK(invariants(p, segs, 8192), "packing invariants (7)");
        for (const auto* group : {&p.leader_prefix, &p.passes})
            for (const auto& c : *group)
                for (int si : c.seg) CHECK(si != 1, "the dead segment must not ride any chunk");
        OK("dead segment excluded from every chunk; live dedup intact");
    }
    {   // (8a) §348 round-5 regression (the batch-8 C8 shape that tripped the co_chunk
        // boundary guard): >=2 live slots share a NON-ZERO pos0.  Phase-1 dedup is gated
        // on pos0 == 0, so dedup is refused and no chunk may cross boundary 16768.
        auto segs = build(4, 16832, 16384, 16384);
        Plan p = CompositionHook::coalesce_plan(segs, pt, 7168);
        CHECK(p.dedup_prefix == 0, "shared NON-ZERO pos0: dedup must be 0, got %lld",
              (long long) p.dedup_prefix);
        CHECK(p.leader_prefix.empty(), "no leader prefix when pos0 != 0");
        CHECK(invariants(p, segs, 7168), "packing invariants (8a)");
        OK("shared pos0 16384: dedup 0, every take stays under boundary 16768");
    }
    {   // (8b) dead segs[0] (prompt_tokens 64, boundary 0) with 3 live peers: the leader
        // is the first LIVE segment and every comparison uses segs[leader], not segs[0].
        auto segs = build(4, 1024, 1024, 0);
        segs[0].prompt_tokens = 64;
        Plan p = CompositionHook::coalesce_plan(segs, pt, 8192);
        CHECK(p.dedup_prefix == 960, "live peers dedup among themselves to 960, got %lld",
              (long long) p.dedup_prefix);
        CHECK(!p.leader_prefix.empty() && p.leader_prefix[0].seg[0] == 1,
              "the leader must be the first live segment (index 1), not the dead segs[0]");
        CHECK(invariants(p, segs, 8192), "packing invariants (8b)");
        for (const auto* group : {&p.leader_prefix, &p.passes})
            for (const auto& c : *group)
                for (int si : c.seg) CHECK(si != 0, "the dead segs[0] must not ride any chunk");
        OK("dead segs[0]: leader selection + live dedup intact");
    }
}

// §348 M3-2: the admission predicate unit.  hydragen_v2_serve.cpp's handle_line calls the SAME
// hydragen::V2Admit functions (composition.hpp), so this grades the shipped gate, not a shadow.
static void test_m3_admit() {
    std::printf("[m3_admit_graph8 admit]\n");
    // Solo is NEVER refused, whatever the numbers say (the first request of an idle engine always rides).
    CHECK(!hydragen::V2Admit::sla_trip(999.0, 50.0, 0), "solo SLA must never trip");
    int64_t need = 0;
    CHECK(!hydragen::V2Admit::vram_trip(0, 5300ll << 20, 4ll << 30, 0, 22ll << 20, 5800, need),
          "solo VRAM floor must never trip");
    // SLA trip: knob set, live streams, EWMA past the budget; and the unset knob is inert.
    CHECK(hydragen::V2Admit::sla_trip(61.0, 50.0, 2), "SLA must trip at ewma 61 > max 50 with 2 live");
    CHECK(!hydragen::V2Admit::sla_trip(49.0, 50.0, 2), "no SLA trip under the budget");
    CHECK(!hydragen::V2Admit::sla_trip(999.0, 0.0, 4), "unset SLA knob is inert");
    // VRAM-floor trip: paying the need leaves the tier under the floor; the need nets out parked chunks
    // (the §347 round-7 law) and adds exactly one stream-state block.
    CHECK(hydragen::V2Admit::vram_trip(1, 5300ll << 20, 1ll << 30, 0, 22ll << 20, 5800, need),
          "VRAM must trip: 5300 MiB tier minus need falls under the 5800 MiB floor");
    CHECK(need == (1ll << 30) + (22ll << 20), "need = kv minus free pool plus one state block, got %lld",
          (long long) need);
    CHECK(!hydragen::V2Admit::vram_trip(2, 6300ll << 20, 1ll << 30, 0, 22ll << 20, 5000, need),
          "no VRAM trip while the tier stays above the floor");
    CHECK(!hydragen::V2Admit::vram_trip(2, 5300ll << 20, 1ll << 30, 1ll << 30, 22ll << 20, 5000, need),
          "a fully-parked pool leaves only the state block to pay");
    CHECK(!hydragen::V2Admit::vram_trip(2, 100ll << 20, 4ll << 30, 0, 22ll << 20, 0, need),
          "unset VRAM knob is inert");
    OK("admission predicate: solo immune, SLA/VRAM trips, unset inert");
}

// §349 M3-3 (ruling 360): the BCO stdout invariant's two predicates live in hydragen_v2_serve.cpp
// (v2_line_may_reply / v2_wave_may_announce, just above handle_line).  That TU is its own executable
// (engine/cmake/hydragen_v2.cmake:68) while this one links hydragen_v2_core, so the shipped predicates cannot
// be called from here without moving them into bulk_prefill.cpp - outside this item's authorized set.  The
// table in test_m3_batch_auto_guard (7) grades the decision the shipped code applies against this local copy,
// which must stay in step; the packet names the duplication and the follow-up that removes it.
static bool m3_bco_line_may_reply(bool co) { return !co; }
static bool m3_bco_wave_may_announce(int n_pend, int n_co_hold) { return n_pend > 0 && n_pend > n_co_hold; }

// §349 M3-3: the --batch auto floor and the P3 bulk-open headroom predicates are declared at the top of
// this file (outside the anonymous namespace); see the note there for why they live in bulk_prefill.cpp.
// §357 M6: the unified env surface.  This unit grades the shipped hg_env.hpp predicates: the
// HG_* > HYDRAGEN_V2_* > STRATA_* precedence, the one-warning-per-legacy-name rule (through the internal
// warn_once state and the reset hook), the explicit =0 override of every default-ON knob of the v0.1.0
// cut, and the HYDRAGEN_VERSION figure the serve INFO line prints.  setenv/unsetenv around each read,
// restored after - the same hygiene as test_m3_batch_auto_guard (6).
static void test_m6_hg_env() {
    std::printf("[m6 hg_env]\n");
    // (1) precedence: HG_ wins over both legacy spellings; HYDRAGEN_V2_ wins over STRATA_; unset is nullptr.
    setenv("HG_M6_SAMPLE", "modern", 1);
    setenv("HYDRAGEN_V2_M6_SAMPLE", "v2", 1);
    setenv("STRATA_M6_SAMPLE", "legacy", 1);
    CHECK(std::string(hydragen::hg_env("HG_M6_SAMPLE")) == "modern", "HG_ wins over both legacy names");
    unsetenv("HG_M6_SAMPLE");
    CHECK(std::string(hydragen::hg_env("HG_M6_SAMPLE")) == "v2", "the HYDRAGEN_V2_ fallback lands");
    unsetenv("HYDRAGEN_V2_M6_SAMPLE");
    CHECK(std::string(hydragen::hg_env("HG_M6_SAMPLE")) == "legacy", "the STRATA_ fallback lands");
    unsetenv("STRATA_M6_SAMPLE");
    CHECK(hydragen::hg_env("HG_M6_SAMPLE") == nullptr, "unset resolves to nullptr");
    CHECK(hydragen::hg_env("M6_NOT_AN_HG_NAME") == nullptr, "a name outside the HG_ family takes no fallback");
    // (2) one deprecation per legacy name, and the test hook re-arms it.  warn_once is the state the lookup
    // consults: first true, second false, true again after hg_env_reset_warnings().
    CHECK(hydragen::hg_env_detail::warn_once("HYDRAGEN_V2_M6_ONCE", "HG_M6_ONCE"), "the first resolution warns");
    CHECK(!hydragen::hg_env_detail::warn_once("HYDRAGEN_V2_M6_ONCE", "HG_M6_ONCE"), "the second stays quiet");
    hydragen::hg_env_reset_warnings();
    CHECK(hydragen::hg_env_detail::warn_once("HYDRAGEN_V2_M6_ONCE", "HG_M6_ONCE"), "the reset hook re-arms the notice");
    hydragen::hg_env_reset_warnings();
    // (3) the v0.1.0 default posture and its explicit =0 arms - deliverable 3's contract, graded on the
    // shipped predicates the serve path calls.
    CHECK(hydragen::hg_pingpong_on(), "pingpong defaults ON");
    CHECK(hydragen::hg_pingpong_min_t() == 4, "pingpong min_t defaults to 4");
    CHECK(hydragen::hg_state_io_on(), "state_io defaults ON");
    CHECK(hydragen::hg_basinkv_on(), "basinkv defaults ON");
    CHECK(hydragen::hg_coalesce_prefill_n() == 4, "coalesce prefill defaults to the validated wave of 4");
    CHECK(hydragen::hg_host_expert_mode() == "arena", "the host expert tier stays arena");
    CHECK(!hydragen::hg_specpilot_on(), "spec pilot stays default OFF (the M4-3B 12 GB ruling)");
    setenv("HG_PINGPONG", "0", 1);
    setenv("HG_STATE_IO", "0", 1);
    setenv("HG_BASINKV", "0", 1);
    setenv("HG_COALESCE_PREFILL", "0", 1);
    CHECK(!hydragen::hg_pingpong_on(), "HG_PINGPONG=0 restores the pre-M6 arm");
    CHECK(!hydragen::hg_state_io_on(), "HG_STATE_IO=0 restores the inert arm");
    CHECK(!hydragen::hg_basinkv_on(), "HG_BASINKV=0 restores the pre-M6 arm");
    CHECK(hydragen::hg_coalesce_prefill_n() == 0, "HG_COALESCE_PREFILL=0 restores the pre-M6 arm");
    unsetenv("HG_PINGPONG"); unsetenv("HG_STATE_IO"); unsetenv("HG_BASINKV"); unsetenv("HG_COALESCE_PREFILL");
    CHECK(hydragen::hg_pingpong_on() && hydragen::hg_state_io_on() && hydragen::hg_basinkv_on() &&
          hydragen::hg_coalesce_prefill_n() == 4, "the env is restored: defaults back to the v0.1.0 cut");
    // (3b) M9-B BasinKV levers (v0.2.0 default ON, with explicit =0 kill-switches preserved).
    unsetenv("HG_M9B_BASIN_DEDUP");
    unsetenv("HG_M9B_BASIN_CKPT");
    unsetenv("HG_M9B_BASIN_HYBRID_RESTORE");
    CHECK(hydragen::hg_m9b_basin_dedup(), "HG_M9B_BASIN_DEDUP defaults ON");
    CHECK(hydragen::hg_m9b_basin_ckpt(), "HG_M9B_BASIN_CKPT defaults ON");
    CHECK(hydragen::hg_m9b_basin_hybrid_restore(), "HG_M9B_BASIN_HYBRID_RESTORE defaults ON");
    setenv("HG_M9B_BASIN_DEDUP", "0", 1);
    setenv("HG_M9B_BASIN_CKPT", "0", 1);
    setenv("HG_M9B_BASIN_HYBRID_RESTORE", "0", 1);
    CHECK(!hydragen::hg_m9b_basin_dedup(), "HG_M9B_BASIN_DEDUP=0 disables B1");
    CHECK(!hydragen::hg_m9b_basin_ckpt(), "HG_M9B_BASIN_CKPT=0 disables B2");
    CHECK(!hydragen::hg_m9b_basin_hybrid_restore(), "HG_M9B_BASIN_HYBRID_RESTORE=0 disables B3");
    unsetenv("HG_M9B_BASIN_DEDUP");
    unsetenv("HG_M9B_BASIN_CKPT");
    unsetenv("HG_M9B_BASIN_HYBRID_RESTORE");
    CHECK(hydragen::hg_m9b_basin_dedup() && hydragen::hg_m9b_basin_ckpt() &&
          hydragen::hg_m9b_basin_hybrid_restore(), "M9-B defaults restored after unset");
    // (3c) v0.2.1 F5 BasinKV prefill staging (default ON, explicit =0 kill-switch preserved).
    unsetenv("HG_V021_PF_STAGE_BASIN");
    CHECK(hydragen::hg_v021_pf_stage_basin(), "HG_V021_PF_STAGE_BASIN defaults ON");
    setenv("HG_V021_PF_STAGE_BASIN", "0", 1);
    CHECK(!hydragen::hg_v021_pf_stage_basin(), "HG_V021_PF_STAGE_BASIN=0 disables F5");
    unsetenv("HG_V021_PF_STAGE_BASIN");
    CHECK(hydragen::hg_v021_pf_stage_basin(), "HG_V021_PF_STAGE_BASIN default restored after unset");
    // (4) the version cut the serve INFO line prints (engine=0.3.1): the CMake figure reaches this TU.
#ifdef HYDRAGEN_VERSION
    CHECK(std::string(HYDRAGEN_VERSION) == "0.3.2", "HYDRAGEN_VERSION is the v0.3.2 cut, got %s",
          std::string(HYDRAGEN_VERSION).c_str());
#else
    CHECK(false, "HYDRAGEN_VERSION is undefined - the CMake version cut did not reach this TU");
#endif
}

static void test_m3_batch_auto_guard() {
    std::printf("[m3_batch_auto_guard]\n");
    using hydragen::v2_auto_admit_min_tier_mib;
    using hydragen::v2_auto_admit_floor;
    using hydragen::v2_pf_borrow_want_open;
    using hydragen::v2_bulk_open_headroom_action;
    using hydragen::v2_bulk_kv_chunk_trip;
    const int64_t M = 1ll << 20;

    // (1) the --batch auto floor at the four boot tiers the boards run: 6314 (TIER_MIB 6394), 5914, 4300, 2000.
        // §472 fix 2: 68% under a 4,352 MiB funds floor and a boot-512 cap; >7680 keeps 75%.
        CHECK(v2_auto_admit_min_tier_mib(6314) == 4352, "6314 MiB boot -> 4352 MiB floor (68% = 4293, funds floor), got %lld",
              (long long) v2_auto_admit_min_tier_mib(6314));
        CHECK(v2_auto_admit_min_tier_mib(5914) == 4352, "5914 -> 4352 (68% = 4021, funds floor), got %lld",
              (long long) v2_auto_admit_min_tier_mib(5914));
        CHECK(v2_auto_admit_min_tier_mib(4300) == 3788, "4300 -> 3788 (68% = 2924, capped at boot-512), got %lld",
              (long long) v2_auto_admit_min_tier_mib(4300));
        CHECK(v2_auto_admit_min_tier_mib(2000) == 1488, "2000 -> 1488 (capped at boot-512), got %lld",
              (long long) v2_auto_admit_min_tier_mib(2000));
        // The 4,352 MiB funds floor binds just above the branch, and the boot-512 cap is defensive: with a boot
        // over 4,864 it can never fall below max(4352, 68%), so it must not move the figure either.
        CHECK(v2_auto_admit_min_tier_mib(4864) == 4352, "4864 -> 4352 (68% = 3307, funds floor = cap), got %lld",
              (long long) v2_auto_admit_min_tier_mib(4864));
        CHECK(v2_auto_admit_min_tier_mib(4865) == 4352, "4865 -> 4352, got %lld",
              (long long) v2_auto_admit_min_tier_mib(4865));
        CHECK(v2_auto_admit_min_tier_mib(0) == 0, "no tier mapped, no floor");
        CHECK(v2_auto_admit_min_tier_mib(-7) == 0, "a negative boot tier is 0, not a negative floor");

    // (2) precedence: an explicit HG_ADMIT_MIN_TIER_MIB always wins, INCLUDING an explicit 0 (floor
    // off).  Only an unset knob lets --batch auto calibrate.
    CHECK(v2_auto_admit_floor(6314, 5800, true) == 5800, "explicit env wins over the auto figure");
    CHECK(v2_auto_admit_floor(6314, 0, true) == 0, "an explicit 0 keeps the gate off under --batch auto");
    CHECK(v2_auto_admit_floor(6314, 0, false) == 4352, "unset env calibrates from the boot tier (68% = 4293, funds floor)");

    // (3) the PF_BORROW fit ladder both bulk paths now share: inert at or above a 4,256 MiB tier (every coal
    // and C4 posture this repo gates), stepping 7168 -> 5120/4096/3584 below it, and never touching an open
    // that was already narrow.
    CHECK(v2_pf_borrow_want_open(7168, 6314 * M) == 7168, "a funded tier keeps the shipped 7168-row open");
    CHECK(v2_pf_borrow_want_open(7168, 4256 * M) == 7168, "the ladder is inert AT the 4256 MiB boundary");
    CHECK(v2_pf_borrow_want_open(7168, 4150 * M) == 5120, "4150 MiB tier (the 347 draft50 Turn 3) -> 5120");
    CHECK(v2_pf_borrow_want_open(7168, 3300 * M) == 4096, "3300 MiB tier -> 4096");
    CHECK(v2_pf_borrow_want_open(7168, 3000 * M) == 3584, "3000 MiB tier -> 3584");
    CHECK(v2_pf_borrow_want_open(4096, 3000 * M) == 4096, "an open at or under 4096 is never widened or cut");
    CHECK(v2_pf_borrow_want_open(7168, 0) == 3584, "no mapped tier at all takes the narrowest rung");

    // (4) the open headroom action: below the floor retry narrower, at the 256-row floor the hard 384 MiB
    // decides, and the unset/0 knob is inert.  505 MiB is the figure the 348 flood arms measured at open.
    CHECK(v2_bulk_open_headroom_action(505, 512, 7168) == 1, "505 < 512 at 7168 rows: retry narrower");
    CHECK(v2_bulk_open_headroom_action(505, 512, 3584) == 1, "the 348 fatal shape (3584 rows, 505 MiB) retries");
    CHECK(v2_bulk_open_headroom_action(505, 512, 256) == 0, "at the 256-row floor, 505 >= 384 runs narrow");
    CHECK(v2_bulk_open_headroom_action(384, 512, 256) == 0, "the hard floor is inclusive");
    CHECK(v2_bulk_open_headroom_action(383, 512, 256) == 2, "383 MiB at the narrowest chunk: refuse");
    CHECK(v2_bulk_open_headroom_action(300, 512, 512) == 1, "above the 256-row floor it keeps retrying");
    CHECK(v2_bulk_open_headroom_action(600, 512, 7168) == 0, "600 >= 512: take the open");
    CHECK(v2_bulk_open_headroom_action(10, 0, 7168) == 0, "MIN_FREE_MIB=0 disables the guard");

    // (5) the pre-KV-chunk predicate: solo is NEVER refused (the §348 law), and at >= 2 live streams the chunk
    // must leave the card its own KV plus the 384 MiB the pass's kernels run in.
    CHECK(!v2_bulk_kv_chunk_trip(0, 0, 100000), "solo is never refused, whatever the free figure");
    CHECK(!v2_bulk_kv_chunk_trip(1, 0, 100000), "one live stream is never refused");
    CHECK(v2_bulk_kv_chunk_trip(2, 400, 94), "400 MiB free cannot pay a 94 MiB chunk plus 384");
    CHECK(!v2_bulk_kv_chunk_trip(2, 478, 94), "478 = 94 + 384 pays exactly");
    CHECK(!v2_bulk_kv_chunk_trip(2, 1059, 94), "the coal arm's 1059 MiB open clears it");

    // (6) the knob read itself: default 512, and the env lands.  setenv/unsetenv around it, restored after.
    {
        const int64_t shipped = hydragen::v2_bulk_min_free_mib();
        CHECK(shipped == 512, "the shipped default is 512 MiB, got %lld", (long long) shipped);
        setenv("HG_BULK_MIN_FREE_MIB", "0", 1);
        CHECK(hydragen::v2_bulk_min_free_mib() == 0, "MIN_FREE_MIB=0 reads as 0 (guard off)");
        setenv("HG_BULK_MIN_FREE_MIB", "768", 1);
        CHECK(hydragen::v2_bulk_min_free_mib() == 768, "MIN_FREE_MIB=768 reads as 768");
        unsetenv("HG_BULK_MIN_FREE_MIB");
        CHECK(hydragen::v2_bulk_min_free_mib() == 512, "the env is restored: back to the default");
    }
    // (7) §349 ruling 360: the BCO stdout invariant.  A BCO line is fire-and-forget (server.py:2526-2528 reads
    // no reply for it), so it may never put a token on stdout and never moves the refusal counters; a coalesce
    // wave answers only when at least one pending slot has a reader waiting.  The failure this grades is the
    // wedged g349-auto-scale arm: its census counted 28 refused_vram + 4 refused_bulk, every ERR token that
    // landed on a BCO line shifted server.py's _control() reader by one message, a slot was released client-side
    // while the engine was still decoding it (boot:1124 `done: 1023 tokens` on a max-512 request), and six
    // threads deadlocked with the card idle at 210 MHz.
    CHECK(!m3_bco_line_may_reply(true), "a BCO line must never put a token on stdout");
    CHECK(m3_bco_line_may_reply(false), "a BGEN line keeps its one matched reply");
    CHECK(!m3_bco_wave_may_announce(0, 0), "an empty wave announces nothing");
    CHECK(!m3_bco_wave_may_announce(1, 1), "a wave that is one BCO hold has no reader: silent drop");
    CHECK(!m3_bco_wave_may_announce(3, 3), "an all-BCO-hold wave has no reader: silent drop");
    CHECK(m3_bco_wave_may_announce(3, 2), "one non-hold slot in the wave restores the reply");
    CHECK(m3_bco_wave_may_announce(2, 0), "a plain wave with no BCO announces exactly as before");
    OK("batch auto floor + P3 headroom + BCO stdout invariant: formula, precedence, ladder, floors, solo immune");
}

// §366 (350 M5-A) Gate 1: the borrow posture, graded with no model, no CUDA context and no allocation.
// The clause has two halves.  (1) A DEFAULT Config must leave the shipped owning path exactly as it was: the
// window at strata::kernels::kWindowMaxT (16), and the hook building - and therefore freeing - its own
// ExpertPool, RoPE tables and PLE shard.  (2) A narrow lane-B borrower (window_max_t = 4 with a non-owning
// shared_pool and a shared_rope_cos/sin pair) must be recognised as a borrower on every axis, because that
// flag is the ONLY thing standing between its close() and a double free of the owner's objects.
// The open/close hygiene itself - two live hooks, one borrowing, the cudaMemGetInfo delta, the leak census -
// runs on the card, where only a model can open a hook: --m5a-pingpong-probe prints it as [m5a gate3].
// What this unit grades is the arithmetic that decides that hygiene, which is the part that can be wrong
// without a GPU.
static void test_m5a_borrow_posture() {
    using Hook = CompositionHook;
    const int shipped = strata::kernels::kWindowMaxT;
    // (a) the shipped width: 0, a negative and an over-contract request all fall back to kWindowMaxT, never
    // to a narrower window - a lane that asks for more than the kernels address must not shrink the default.
    CHECK(Hook::window_cap_for(0) == shipped, "window_cap_for(0) = %d, want the shipped %d",
          Hook::window_cap_for(0), shipped);
    CHECK(Hook::window_cap_for(-4) == shipped, "window_cap_for(-4) fell off the shipped width");
    CHECK(Hook::window_cap_for(shipped + 1) == shipped, "window_cap_for(%d) exceeded the kernel contract",
          shipped + 1);
    CHECK(Hook::window_cap_for(4) == 4, "window_cap_for(4) is not 4");
    CHECK(Hook::window_cap_for(shipped) == shipped, "window_cap_for(kWindowMaxT) moved the shipped width");
    // (b) a default Config owns everything it is given: the borrow knobs are inert at their defaults.
    Hook::Config d;
    CHECK(d.shared_pool == nullptr && d.shared_rope_cos == nullptr && d.shared_rope_sin == nullptr,
          "a default Config no longer defaults the pool/RoPE borrow knobs to null");
    CHECK(d.shared_ple == nullptr && d.window_max_t == 0,
          "a default Config no longer defaults shared_ple/window_max_t to 0");
    const Hook::Posture p0 = Hook::posture_for(d);
    CHECK(p0.owns_pool && p0.owns_rope && p0.owns_ple, "a default Config is not the owning path");
    CHECK(p0.mt_cap == shipped, "a default Config's window cap moved off %d", shipped);
    // (c) the M5-A lane-B borrower: narrow window, borrowed pool, borrowed RoPE pair, borrowed PLE shard.
    // The addresses are fakes on purpose - posture_for only ever compares them against nullptr, and a fake
    // keeps this unit off the GPU.
    static int fake_pool = 0, fake_ple = 0;
    static float fake_rope[2] = {0.0f, 0.0f};
    Hook::Config b = d;
    b.shared_pool = reinterpret_cast<strata::kernels::cpu::ExpertPool*>(&fake_pool);
    b.shared_rope_cos = fake_rope;
    b.shared_rope_sin = fake_rope + 1;
    b.shared_ple = reinterpret_cast<strata::kernels::PleTable*>(&fake_ple);
    b.window_max_t = 4;
    const Hook::Posture p1 = Hook::posture_for(b);
    CHECK(!p1.owns_pool && !p1.owns_rope && !p1.owns_ple, "a full borrow Config did not borrow all three");
    CHECK(p1.mt_cap == 4, "window_max_t = 4 did not size the window to 4 (got %d)", p1.mt_cap);
    // (d) a HALF-set RoPE pair is not a borrow.  Both halves or neither: a Config that sets one pointer must
    // not end up skipping the cudaFree of a table another hook still points at.
    Hook::Config h = d;
    h.shared_rope_cos = fake_rope;
    CHECK(Hook::posture_for(h).owns_rope, "a half-set RoPE pair was treated as a borrow");
    // (e) an over-wide request keeps the shipped cap even when the hook is otherwise a borrower.
    Hook::Config w = b;
    w.window_max_t = shipped + 8;
    const Hook::Posture pw = Hook::posture_for(w);
    CHECK(pw.mt_cap == shipped, "an over-wide window_max_t moved the cap off the shipped %d", shipped);
    CHECK(!pw.owns_pool && !pw.owns_rope, "an over-wide window_max_t changed the borrow axes");
    // (f) §367 single-owner residency.  The shipped path owns its service and leaves residency disabled; a hook
    // that names another hook's service does not own one.  This is the posture the M5-A Gate 4 arms run, and
    // the rule is graded here with no model, no tier and no CUDA context.
    CHECK(d.shared_res_svc == nullptr, "a default Config no longer defaults shared_res_svc to null");
    CHECK(!d.residency.enabled, "a default Config turned residency on - the shipped tier is static");
    CHECK(p0.owns_res, "a default Config is not the residency-owning path");
    CHECK(p1.owns_res, "a pool/RoPE/PLE borrower must still own its residency service unless it names one");
    static ResidencyService fake_svc;
    Hook::Config r = b;
    r.shared_res_svc = &fake_svc;
    r.residency.enabled = false;
    const Hook::Posture pr = Hook::posture_for(r);
    CHECK(!pr.owns_res, "a hook naming Config::shared_res_svc still claims it owns a ResidencyService");
    CHECK(!pr.owns_pool && pr.mt_cap == 4, "the residency borrow changed the pool/window axes");
    // A borrower that also asked for its own epoch cadence is a caller bug (open() refuses it); the predicate
    // must not be what hides it, so posture_for reports ownership from the pointer alone.
    Hook::Config rb = r;
    rb.residency.enabled = true;
    CHECK(!Hook::posture_for(rb).owns_res, "posture_for inferred residency ownership from the cadence, not the pointer");
    // (g) §351 (351 M5-A2): the streams borrow.  The shipped path owns its map; a Config naming another
    // hook's map does not.  The map pointer must be a REAL map - the type is private, so the only legal way
    // to name it is `&some_hook.streams_map()`, which is exactly the surface serve uses.  A bare, never-
    // opened hook is legal to construct (its dtor's close() is all null-guards), and its empty map is a
    // perfectly good owner for a posture check that only compares against nullptr.
    CHECK(d.shared_streams == nullptr, "a default Config no longer defaults shared_streams to null");
    CHECK(p0.owns_streams && p1.owns_streams && pr.owns_streams,
          "a default/typical borrower Config moved the streams axis - streams are NOT borrowed by 366 knobs");
    CompositionHook owner_probe;                       // never opened: an empty but real streams map
    Hook::Config s = r;
    s.shared_streams = &owner_probe.streams_map();
    const Hook::Posture ps = Hook::posture_for(s);
    CHECK(!ps.owns_streams, "a hook naming Config::shared_streams still claims it owns the streams map");
    CHECK(!ps.owns_pool && !ps.owns_res && ps.mt_cap == 4, "the streams borrow moved the other axes");
    // A half-set posture is still a borrow: the streams axis, like pool and PLE, is the pointer alone.
    Hook::Config s2 = d;
    s2.shared_streams = &owner_probe.streams_map();
    CHECK(!Hook::posture_for(s2).owns_streams, "a lone streams borrow was not graded as a borrow");
    CHECK(Hook::posture_for(s2).owns_pool && Hook::posture_for(s2).owns_res,
          "a lone streams borrow dragged the pool/residency axes off the owning path");
    OK("m5a borrow posture: shipped cap %d, default owns all three + residency + streams, lane-B borrows all "
       "three at cap 4, shared_res_svc = non-owning residency, shared_streams = non-owning streams map", shipped);
}

// §351 (351 M5-A2): the ping-pong's arithmetic, graded with no model and no CUDA context.  Three laws the
// serve engage path depends on: the split (C4 -> 2+2 ... C8 -> 4+4, both halves inside the lane cap), the
// width gate (min_t = 4 never splits C=1..3; nothing wider than two lane caps engages), and the OFF posture
// (a default Config borrows nothing, and an unopened hook reports no captured graph at any width, so the
// capture-safety probe cannot claim readiness it does not have).
static void test_m5a2_pingpong_math() {
    using Hook = CompositionHook;
    // (a) split math for every engageable width C=4..8.
    const int want_a[5] = {2, 3, 3, 4, 4}, want_b[5] = {2, 2, 3, 3, 4};
    for (int i = 0; i < 5; ++i) {
        const int n = 4 + i;
        int a = -1, b = -1;
        Hook::pingpong_split(n, a, b);
        CHECK(a == want_a[i] && b == want_b[i], "split(%d) = %d+%d, want %d+%d", n, a, b, want_a[i], want_b[i]);
        CHECK(a + b == n, "split(%d) lost or invented a row (%d+%d)", n, a, b);
        CHECK(a >= 1 && b >= 1, "split(%d) left a lane empty", n);
        CHECK(a <= Hook::window_cap_for(4) && b <= Hook::window_cap_for(4),
              "split(%d) put a lane over the 351 lane cap of 4", n);
        CHECK(a >= b && a - b <= 1, "split(%d) is not the ceil/floor law", n);
    }
    // (b) the width gate.  min_t = 4 (the shipped default) never splits C=1..3; the lane cap gates the top:
    // two lanes of 4 engage through C=8, and C=9 must refuse rather than split 5+4 over the cap.
    for (int n = 1; n <= 3; ++n)
        CHECK(!Hook::pingpong_engageable(n, 4, 4), "min_t = 4 split C=%d", n);
    for (int n = 4; n <= 8; ++n)
        CHECK(Hook::pingpong_engageable(n, 4, 4), "C=%d refused at the shipped min_t/lane cap", n);
    CHECK(!Hook::pingpong_engageable(9, 4, 4), "C=9 engaged over two lane caps of 4");
    CHECK(Hook::pingpong_engageable(3, 2, 4), "min_t = 2 refused C=3 - the clamp floor is 2, not 4");
    CHECK(!Hook::pingpong_engageable(2, 4, 4), "min_t = 4 engaged C=2");
    // (c) the OFF posture: every 351 borrow knob defaults to the shipped owning path, and an unopened hook
    // has no captured graph at any width - graph_ready must be false for 0, 1..8 and the out-of-range
    // probes, so a serve window that asked would run serially rather than claim a replay it cannot make.
    Hook::Config d;
    CHECK(d.shared_streams == nullptr && d.window_max_t == 0,
          "a default Config moved a 351 borrow knob off the shipped posture");
    CompositionHook bare;
    CHECK(!bare.graph_ready(0), "graph_ready(0) is true on an unopened hook");
    for (int t = 1; t <= 8; ++t)
        CHECK(!bare.graph_ready(t), "graph_ready(%d) is true on an unopened hook", t);
    CHECK(!bare.graph_ready(9), "graph_ready(9) is true past kGraphMaxT");
    CHECK(!bare.graph_ready(-1), "graph_ready(-1) is true");
    CHECK(!bare.residency_async_pending(), "an unopened hook reports a pending async residency batch");
    OK("m5a2 pingpong math: split C4..C8 = 2+2/3+2/3+3/4+3/4+4, min_t 4 never splits C1..C3, C9 refuses, "
       "unopened hook graph_ready false at every width");
}

// §v0.3.3 Stage A 3a-c: [stagea3a ring mapper] - the dynamic LRU-by-round ring mapper that replaces the
// ring = slot id binding.  Pure CPU (no GPU, no engine state, ring count a constructor parameter):
// distinctness while live streams stay at or under the pool size, slot-id independence, idempotent
// re-assignment, LRU reuse of a released ring, recency eviction of a held ring, the pool-size clamp,
// and reset.
static void test_stagea3a_ring_mapper() {
    using hydragen::DrafterRingMapper;
    // (a) Distinctness + slot-id independence: four streams with slot ids 10..13 - PAST the 4-ring
    // pool, the exact case the old ring = r.id binding could not serve - get four distinct rings,
    // all inside the pool.  First-come first-served hands out 0,1,2,3 (ties by smallest index).
    DrafterRingMapper m(4);
    CHECK(m.n_rings() == 4, "mapper pool size is not 4");
    int rings[4];
    bool distinct = true, in_pool = true;
    for (int i = 0; i < 4; ++i) {
        rings[i] = m.assign(10 + i, 1);
        if (rings[i] < 0 || rings[i] >= 4) in_pool = false;
        for (int j = 0; j < i; ++j) if (rings[j] == rings[i]) distinct = false;
        CHECK(m.ring_of(10 + i) == rings[i], "stream %d does not hold its ring", 10 + i);
    }
    CHECK(distinct, "four live streams share rings at or under the pool size");
    CHECK(in_pool, "mapper handed out a ring outside [0, n_rings)");
    CHECK(rings[0] == 0 && rings[1] == 1 && rings[2] == 2 && rings[3] == 3,
          "first-come assignment is not 0,1,2,3");
    // (b) Idempotent re-assignment: the same round and a later round both keep the held ring.
    for (int i = 0; i < 4; ++i) {
        CHECK(m.assign(10 + i, 1) == rings[i], "same-round re-assign moved stream %d", 10 + i);
        CHECK(m.assign(10 + i, 7) == rings[i], "later-round re-assign moved stream %d", 10 + i);
    }
    // (c) LRU reuse of a released ring: stream 12 releases ring 2; a new stream takes it - a
    // released ring ages to the front of the queue and always beats a held one.
    m.release(12);
    CHECK(m.ring_of(12) == -1, "released stream still holds a ring");
    CHECK(m.assign(20, 8) == 2, "new stream did not take the released ring 2");
    CHECK(m.ring_of(20) == 2, "stream 20 does not hold ring 2");
    // (d) Recency eviction: the pool is full (10/11/20/13 on rings 0/1/2/3, last use 7/7/8/7); a
    // fifth stream evicts the least-recently-used held ring - ring 0, stream 10.
    CHECK(m.assign(21, 9) == 0, "fifth stream did not take the LRU ring 0");
    CHECK(m.ring_of(10) == -1, "evicted stream 10 still holds its ring");
    CHECK(m.ring_of(21) == 0, "stream 21 does not hold ring 0");
    // (e) Pool-size parameterization: a 2-ring pool holds two streams and evicts the older on the third.
    DrafterRingMapper m2(2);
    CHECK(m2.n_rings() == 2, "2-ring mapper did not keep its size");
    CHECK(m2.assign(0, 1) == 0 && m2.assign(1, 1) == 1, "2-ring first assigns are not 0,1");
    CHECK(m2.assign(2, 2) == 0, "third stream did not evict the LRU ring of the 2-ring pool");
    CHECK(m2.ring_of(0) == -1 && m2.ring_of(2) == 0 && m2.ring_of(1) == 1,
          "2-ring eviction left the wrong holds");
    // (f) The clamp: a zero ring count is refused up to one ring, never a divide-by-zero or an
    // out-of-pool ring.
    DrafterRingMapper m3(0);
    CHECK(m3.n_rings() == 1, "zero-ring mapper did not clamp to one ring");
    CHECK(m3.assign(7, 1) == 0, "1-ring mapper did not hand out ring 0");
    CHECK(m3.assign(8, 2) == 0 && m3.ring_of(7) == -1, "1-ring mapper did not evict on the second stream");
    // (g) Release of a stream that holds nothing is a no-op, and reset() re-arms every hold.
    m.release(999);
    CHECK(m.ring_of(999) == -1, "releasing an unheld stream invented a hold");
    m.reset();
    CHECK(m.ring_of(10) == -1 && m.ring_of(13) == -1 && m.ring_of(20) == -1 && m.ring_of(21) == -1,
          "reset left holds behind");
    CHECK(m.assign(30, 50) == 0 && m.assign(31, 50) == 1 && m.assign(32, 50) == 2 && m.assign(33, 50) == 3,
          "reset did not re-arm the pool for distinct assignment");
    OK("stagea3a ring mapper: 4 live streams distinct in-pool at slot ids 10..13, re-assign idempotent, "
       "released ring reused first, LRU ring evicted on the fifth stream, 2/1-ring pools clamp, reset re-arms");
}

// §v0.3.3 Stage A 3a-d: [stagea3a acceptance ewma] - the empirical acceptance calibration that
// replaces the unearned 1.0f staged-draft probabilities.  Pure CPU: the neutral prior, the no-op
// round, the step math and its clamps, convergence without collapse, and the adapter postures -
// a cold SpecPilot-posture adapter reports the prior on its first draft while the shipped posture
// still reports 1.0f exactly as before (the EWMA folds in both; only the reported prob is gated).
static void test_stagea3a_acceptance_ewma() {
    using hydragen::acceptance_ewma_step;
    using hydragen::kAcceptancePrior;
    // (a) The neutral prior: the maximally uncertain rate in [0, 1].  0 would freeze every plan at
    // the anchor row until the first observation lands; 1.0 is the unearned certainty this replaces.
    CHECK(kAcceptancePrior == 0.5, "prior is not 0.5");
    // (b) A round that offered nothing observes nothing.
    CHECK(acceptance_ewma_step(0.5, 0, 0) == 0.5, "empty round moved the EWMA");
    CHECK(acceptance_ewma_step(0.3, -1, 0) == 0.3, "negative-proposed round moved the EWMA");
    // (c) The step math at alpha 0.25 (the §348 admission EWMA's rate); all-exact doubles here.
    CHECK(acceptance_ewma_step(0.5, 4, 4) == 0.625, "all-accept step is not 0.75*0.5 + 0.25*1");
    CHECK(acceptance_ewma_step(0.5, 4, 0) == 0.375, "all-reject step is not 0.75*0.5 + 0.25*0");
    CHECK(acceptance_ewma_step(0.5, 2, 1) == 0.5, "half-accept step moved the EWMA off 0.5");
    CHECK(acceptance_ewma_step(0.5, 3, 1) > 0.45 && acceptance_ewma_step(0.5, 3, 1) < 0.47,
          "one-of-three step is not near 0.458");
    CHECK(acceptance_ewma_step(0.5, 4, 1, 1.0) == 0.25, "alpha 1 did not take the observation exactly");
    // (d) The clamps: an observation outside [0, 1] clamps to the edge.
    CHECK(acceptance_ewma_step(0.5, 2, 5, 1.0) == 1.0, "over-accept did not clamp to 1");
    CHECK(acceptance_ewma_step(0.5, 2, -1, 1.0) == 0.0, "negative-accept did not clamp to 0");
    // (e) Convergence without collapse: sustained rounds drive the EWMA to the observed rate, and
    // an all-rejecting adapter approaches 0 geometrically but never reaches it - one bad streak must
    // not freeze drafting forever.
    double e = kAcceptancePrior;
    for (int i = 0; i < 60; ++i) e = acceptance_ewma_step(e, 4, 4);
    CHECK(e > 0.99, "all-accept EWMA did not converge toward 1");
    e = kAcceptancePrior;
    for (int i = 0; i < 60; ++i) e = acceptance_ewma_step(e, 4, 0);
    CHECK(e > 0.0 && e < 0.01, "all-reject EWMA did not converge toward 0 without collapsing");
    // (f) The calibrated posture: opened with the SpecPilot flag, a COLD adapter reports the prior
    // (not the shipped 1.0f) on its first draft, and one all-accept round moves the EWMA to 0.625.
    {
        hydragen::DrafterOpenConfig cfg;
        cfg.multi_mode_support = true;
        hydragen::NgramSuffixAdapter ng(2, 8, 5, 1024);
        std::string err;
        CHECK(ng.open(cfg, err), "ngram open (calibrated): %s", err.c_str());
        CHECK(ng.acceptance_calibrated(), "SpecPilot posture did not arm the calibration");
        CHECK(ng.acceptance_ewma() == kAcceptancePrior, "cold calibrated EWMA is not the prior");
        CHECK(ng.bind_stream(0, err), "ngram bind: %s", err.c_str());
        const std::vector<int32_t> p1 = {10, 20, 30, 40, 50, 60, 70, 10, 20, 30};
        CHECK(!ng.begin_turn(0, p1.data(), (int64_t) p1.size()), "cold turn must not adopt");
        hydragen::DraftLaunchInput in{};
        in.pos0 = 9; in.anchor_token = 30; in.max_draft = 4;
        CHECK(ng.draft_launch(0, in, err), "ngram launch: %s", err.c_str());
        int32_t out_ids[8] = {}; float out_probs[8] = {};
        const int64_t got = ng.draft_finish(0, out_ids, out_probs, 8, err);
        CHECK(got == 4 && out_ids[0] == 40 && out_ids[1] == 50 && out_ids[2] == 60 && out_ids[3] == 70,
              "ngram draft drifted under calibration: %lld", (long long) got);
        CHECK(out_probs[0] == (float) kAcceptancePrior && out_probs[3] == (float) kAcceptancePrior,
              "cold calibrated draft reports %f, want the prior", out_probs[0]);
        ng.on_commit_rollback(0, 4, 4, nullptr, 0, 0, 0);
        CHECK(ng.acceptance_ewma() == 0.625, "all-accept fold did not move the EWMA to 0.625");
    }
    // (g) The shipped posture: SpecPilot off, the same cold draft still reports 1.0f exactly as
    // shipped (I2), the calibration flag stays false, and the EWMA folds anyway (pure bookkeeping).
    {
        hydragen::DrafterOpenConfig cfg;   // multi_mode_support = false: the shipped posture.
        hydragen::NgramSuffixAdapter ng(2, 8, 5, 1024);
        std::string err;
        CHECK(ng.open(cfg, err), "ngram open (shipped): %s", err.c_str());
        CHECK(!ng.acceptance_calibrated(), "shipped posture armed the calibration");
        CHECK(ng.bind_stream(0, err), "ngram bind: %s", err.c_str());
        const std::vector<int32_t> p1 = {10, 20, 30, 40, 50, 60, 70, 10, 20, 30};
        ng.begin_turn(0, p1.data(), (int64_t) p1.size());
        hydragen::DraftLaunchInput in{};
        in.pos0 = 9; in.anchor_token = 30; in.max_draft = 4;
        ng.draft_launch(0, in, err);
        int32_t out_ids[8] = {}; float out_probs[8] = {};
        ng.draft_finish(0, out_ids, out_probs, 8, err);
        CHECK(out_probs[0] == 1.0f && out_probs[3] == 1.0f,
              "shipped draft does not report 1.0f: %f", out_probs[0]);
        ng.on_commit_rollback(0, 4, 0, nullptr, 0, 0, 0);
        CHECK(ng.acceptance_ewma() == 0.375, "shipped posture did not fold the EWMA");
        CHECK(!ng.acceptance_calibrated(), "folding armed the calibration");
    }
    // (h) The hybrid arms per-tier EWMAs at the prior with the posture, and a pure-ngram round
    // (no neural tier, no tier offer) folds the sub-adapter's EWMA, never the tier EWMAs.
    {
        hydragen::DrafterOpenConfig cfg;
        cfg.multi_mode_support = true;
        hydragen::HybridDrafterAdapter hy;
        std::string err;
        CHECK(hy.open(cfg, err), "hybrid open: %s", err.c_str());
        CHECK(!hy.neural_active(), "pure-ngram hybrid armed a neural tier");
        CHECK(hy.acceptance_calibrated(), "hybrid calibration did not arm with the posture");
        CHECK(hy.acceptance_ewma_t1() == kAcceptancePrior && hy.acceptance_ewma_t2() == kAcceptancePrior,
              "hybrid tier EWMAs did not start at the prior");
        CHECK(hy.bind_stream(0, err), "hybrid bind: %s", err.c_str());
        const std::vector<int32_t> p1 = {10, 20, 30, 40, 50, 60, 70, 10, 20, 30};
        hy.begin_turn(0, p1.data(), (int64_t) p1.size());
        hy.on_commit_rollback(0, 4, 4, nullptr, 0, 0, 0);
        CHECK(hy.acceptance_ewma_t1() == kAcceptancePrior && hy.acceptance_ewma_t2() == kAcceptancePrior,
              "a pure round folded a tier EWMA");
    }
    OK("stagea3a acceptance ewma: prior 0.5, no-op rounds, exact step math + clamps, convergence "
       "without collapse, cold calibrated draft reports the prior / shipped reports 1.0f, folds in both");
}

// §352 M2-A: [state_io] unit arm (Gate 1).  Grades the shipped StateIOService/HostPagePool classes
// directly: HostPagePool inline dedup + true-LRU eviction + guard pinning; the disk v2 tier's atomic
// write/read with strict 1-byte-corruption rejection and unlink; HG_STATE_IO=0 inertness; and a
// real-pool spill/drain/restore round trip that must be byte-exact and return every temporary claim
// (the zero refcount/M-D2 leak law) with the pool census still clean.
static void test_state_io_service() {
    std::printf("[state_io] start\n");
    std::string err;
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    CHECK(err.empty(), "state_io geometry: %s", err.c_str());
    if (!err.empty()) return;
    int64_t packed = 0;
    for (int c = 0; c < kCompCount; ++c) packed += geo.comp_stride[c];
    CHECK(packed == geo.page_bytes, "packed components %lld != page_bytes %lld",
          (long long) packed, (long long) geo.page_bytes);
    const int64_t Q = geo.n_qsa_layers;

    // (a) HostPagePool: dedup law, true-LRU victim, copy_out fidelity, guard pinning.
    {
        HostPagePool hp;
        CHECK(hp.open(geo, 3 * packed, err), "host pool open: %s", err.c_str());
        CHECK(hp.packed_bytes() == packed, "packed_bytes %lld", (long long) hp.packed_bytes());
        auto mk = [&](int v) {
            uint8_t* b = (uint8_t*) std::malloc((size_t) packed);
            for (int64_t i = 0; i < packed; ++i) b[(size_t) i] = (uint8_t) (v * 31 + i * 7);
            return b;
        };
        bool d = false;
        hp.put_page({1, 0}, mk(1), d); CHECK(!d, "first put of {1,0} reported dedup");
        hp.put_page({2, 0}, mk(2), d); CHECK(!d, "first put of {2,0} reported dedup");
        hp.put_page({3, 0}, mk(3), d); CHECK(!d, "first put of {3,0} reported dedup");
        CHECK(hp.pages() == 3 && hp.bytes_held() == 3 * packed, "holding 3: pages %lld bytes %lld",
              (long long) hp.pages(), (long long) hp.bytes_held());
        hp.put_page({1, 0}, mk(9), d);
        CHECK(d && hp.dedups() == 1 && hp.pages() == 3, "inline dedup: dedups %lld pages %lld",
              (long long) hp.dedups(), (long long) hp.pages());
        std::vector<uint8_t> dst((size_t) packed, 0);
        CHECK(hp.copy_out({1, 0}, dst.data()), "copy_out {1,0}");
        CHECK(dst[0] == (uint8_t) 31 && dst[10] == (uint8_t) 101, "copy_out fidelity");
        // {1,0} was just touched, so the LRU victim of the overflow is {2,0}, not the oldest insertion.
        hp.put_page({4, 0}, mk(4), d); CHECK(!d, "first put of {4,0} reported dedup");
        CHECK(!hp.has_page({2, 0}) && hp.has_page({1, 0}) && hp.has_page({3, 0}) && hp.has_page({4, 0}),
              "LRU victim is the oldest touch {2,0}");
        CHECK(hp.evictions() == 1, "evictions %lld", (long long) hp.evictions());
        {
            HostPagePool::Held h;
            CHECK(hp.hold_page({3, 0}, h), "hold {3,0}");
            hp.put_page({5, 0}, mk(5), d);
            CHECK(hp.bytes_held() == 4 * packed, "guard suppresses eviction while held: bytes %lld",
                  (long long) hp.bytes_held());
        }
        CHECK(hp.bytes_held() == 3 * packed, "eviction re-armed after the guard: bytes %lld",
              (long long) hp.bytes_held());
        hp.close();
        CHECK(hp.pages() == 0 && hp.bytes_held() == 0, "close frees the tier");
    }

    // (b) Disk v2 tier: atomic write, strict read-side verification, 1-byte corruption rejection + unlink,
    // manifest round trip, and the disabled posture's inertness.
    {
        StateIOService off;
        StateIOService::Config c0;   // enabled == false: the shipped posture
        CHECK(off.open(geo, c0, err), "disabled open");
        CHECK(!off.enabled() && off.io_stream() == nullptr, "disabled: no io stream, 0 B");
        StateIOService::Restore rs0;
        CHECK(!off.lookup_prefix({1, 2, 3, 4}, 4, rs0), "disabled lookup is a clean miss");
        off.close();

        StateIOService sio;
        StateIOService::Config c;
        c.enabled = true;
#ifdef _WIN32
        c.park_dir = (std::filesystem::temp_directory_path() / "m2a-unit-park").string();
#else
        c.park_dir = "/tmp/m2a-unit-park";
#endif
        c.host_budget_bytes = 16 * packed;
        c.park_budget_bytes = 0;
        c.park_min_tokens = 1;
        CHECK(sio.open(geo, c, err), "enabled open: %s", err.c_str());
        CHECK(sio.enabled() && sio.disk_on() && sio.io_stream() != nullptr, "enabled posture");
        const Hash64PageKey k{0x0123456789abcdefull, 3};
        std::vector<uint8_t> blk((size_t) packed);
        for (int64_t i = 0; i < packed; ++i) blk[(size_t) i] = (uint8_t) (i * 13 + 5);
        CHECK(sio.write_page_file(k, blk.data()), "write_page_file");
        const std::string path = sio.page_file_path(k.hash, k.layer);
        { std::ifstream f(path, std::ios::binary); CHECK(f.good(), "page artifact exists: %s", path.c_str()); }
        std::vector<uint8_t> rd((size_t) packed, 0);
        CHECK(sio.read_page_file(path, k.hash, k.layer, rd.data()), "read_page_file");
        CHECK(rd == blk, "page artifact round-trip byte-exact");
        {   // flip one payload byte: the checksum must reject it and unlink the artifact.
            std::FILE* f = std::fopen(path.c_str(), "r+b");
            CHECK(f != nullptr, "reopen the artifact for corruption");
            if (f) {
                std::fseek(f, 0, SEEK_END);
                const long sz = std::ftell(f);
                std::fseek(f, sz - 3, SEEK_SET);
                const int byte = std::fgetc(f);
                std::fseek(f, sz - 3, SEEK_SET);
                std::fputc((byte ^ 0x5A) & 0xFF, f);
                std::fclose(f);
            }
        }
        const int64_t cf = sio.census().checksum_fails;
        CHECK(!sio.read_page_file(path, k.hash, k.layer, rd.data()), "1-byte corruption rejected");
        CHECK(sio.census().checksum_fails == cf + 1, "checksum_fails counted (%lld)",
              (long long) sio.census().checksum_fails);
        { std::ifstream f(path, std::ios::binary); CHECK(!f.good(), "corrupt artifact unlinked"); }
        const std::vector<uint64_t> mkeys = {0x1111111111111111ull, 0x2222222222222222ull, 0x3333333333333333ull};
        std::vector<uint8_t> state(1024);
        for (int64_t i = 0; i < 1024; ++i) state[(size_t) i] = (uint8_t) (i * 3 + 1);
        CHECK(sio.write_manifest_file(0xAAAAull, 4096, mkeys, state.data(), 1024), "manifest write");
        int64_t pos = 0;
        std::vector<uint64_t> pk;
        std::vector<uint8_t> st;
        CHECK(sio.read_manifest(sio.ckpt_file_path(0xAAAAull), 0xAAAAull, pos, pk, st), "manifest read");
        CHECK(pos == 4096 && pk == mkeys && st == state, "manifest round-trip exact");
        sio.close();
        CHECK(sio.census().leaks == 0, "closed with zero leaks");
#ifdef _WIN32
        {   // M6-Win2 (§443): no rm on Windows - remove_all with an error_code, so a missing park dir
            // is a clean no-op and never an exception out of the unit suite.
            std::error_code ec;
            std::filesystem::remove_all(std::filesystem::temp_directory_path() / "m2a-unit-park", ec);
        }
#else
        std::system("rm -rf /tmp/m2a-unit-park");
#endif
    }

    // (c) Real-pool round trip through the service: fill sealed pages with known bytes, spill, drain,
    // give the caller pins back, look the boundary up from the token chain, restore into FRESH slots,
    // read every component back byte-exact, and prove every temporary claim went back.
    {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        VramPool pool;
        CHECK(pool.open((int64_t) free_b - 640 * (1 << 20), 0, err), "pool open: %s", err.c_str());
        PagedKvPool kv;
        CHECK(kv.open(geo, pool, 65536, err), "kv open: %s", err.c_str());

        StateIOService off2;
        CHECK(off2.open(geo, StateIOService::Config{}, err), "disabled open (pool side)");
        CHECK(!off2.spill_checkpoint(kv, nullptr, {}, {}, 4096, nullptr, 0, false, 4096),
              "disabled spill is inert");
        off2.close();

        StateIOService sio;
        StateIOService::Config c;
        c.enabled = true; c.park_dir = ""; c.host_budget_bytes = 64 * packed; c.park_min_tokens = 1;
        CHECK(sio.open(geo, c, err), "service open: %s", err.c_str());
        CHECK(!sio.disk_on(), "no park dir: RAM tier only");

        const int64_t L = 2;                                   // two logical pages, the full QSA fan
        std::vector<int32_t> toks = make_tokens((int64_t) L * geo.page_tokens, 0x5EEDull);
        std::vector<uint64_t> chain;
        uint64_t parent = 0;
        for (int64_t i = 0; i < L; ++i) {
            parent = PrefixRadixIndex::seal_key(parent, toks.data() + i * geo.page_tokens, geo.page_tokens);
            chain.push_back(parent);
        }
        std::vector<std::vector<uint8_t>> pat((size_t) kCompCount);
        for (int cc = 0; cc < kCompCount; ++cc) {
            pat[(size_t) cc].resize((size_t) geo.comp_stride[cc]);
            for (int64_t i = 0; i < geo.comp_stride[cc]; ++i)
                pat[(size_t) cc][(size_t) i] = (uint8_t) (cc * 101 + i * 17 + 3);
        }
        std::vector<PageId> pages;
        std::vector<uint64_t> keys;
        for (int64_t i = 0; i < L; ++i)
            for (int64_t q = 0; q < Q; ++q) {
                const PageId p = kv.alloc_page((int) q);
                CHECK(p != kNoPage, "alloc_page(%lld)", (long long) q);
                if (p == kNoPage) return;
                for (int cc = 0; cc < kCompCount; ++cc)
                    CHECK(cudaMemcpy(kv.comp_addr(p, cc), pat[(size_t) cc].data(),
                                     (size_t) geo.comp_stride[cc], cudaMemcpyHostToDevice) == cudaSuccess,
                          "fill comp %d", cc);
                pages.push_back(p);
                keys.push_back(chain[(size_t) i]);
            }
        char* sblk = (char*) std::malloc(256);
        CHECK(sblk != nullptr, "state block alloc");
        if (!sblk) return;
        std::memset(sblk, 0x5C, 256);
        CHECK(sio.spill_checkpoint(kv, nullptr, pages, keys, L * geo.page_tokens, sblk, 256, false,
                                   L * geo.page_tokens), "spill accepted");
        sio.drain();
        CHECK(sio.census().spills_host == 1, "one host spill (%lld)", (long long) sio.census().spills_host);
        CHECK(sio.census().pages_spilled == L * Q, "pages_spilled %lld",
              (long long) sio.census().pages_spilled);
        for (PageId p : pages) kv.release_page(p);           // the caller's pins go back as usual
        StateIOService::Restore rs;
        CHECK(sio.lookup_prefix(toks, L * geo.page_tokens, rs), "lookup hits the spilled boundary");
        CHECK(rs.logical_pages == L && rs.pos_next == L * geo.page_tokens && rs.from_host_pages == L * Q,
              "restore plan: pages %lld pos %lld from_host %lld",
              (long long) rs.logical_pages, (long long) rs.pos_next, (long long) rs.from_host_pages);
        std::vector<PageId> fresh;
        CHECK(sio.restore_pages(kv, rs, nullptr, fresh), "restore_pages");
        CHECK((int64_t) fresh.size() == L * Q, "fresh slots minted: %zu", fresh.size());
        for (size_t i = 0; i < fresh.size(); ++i)
            for (int cc = 0; cc < kCompCount; ++cc) {   // M6-Win: renamed from 'c' - it shadowed an outer local (MSVC C4456)
                std::vector<uint8_t> got((size_t) geo.comp_stride[cc], 0);
                CHECK(cudaMemcpy(got.data(), kv.comp_addr(fresh[i], cc), (size_t) geo.comp_stride[cc],
                                 cudaMemcpyDeviceToHost) == cudaSuccess, "readback slot %zu comp %d", i, cc);
                CHECK(got == pat[(size_t) cc], "restored slot %zu comp %d byte-exact", i, cc);
            }
        for (PageId p : fresh) kv.release_page(p);
        sio.close();
        CHECK(sio.census().leaks == 0, "service closed with zero leaks");
        const auto kc = kv.census();
        CHECK(kc.leaks == 0, "pool census leaks %lld", (long long) kc.leaks);
        kv.close();
        pool.close();
    }
    std::printf("[state_io] done\n");
}

// §353 M2-B BasinKV unit: the arena's own laws, with no stream and no kernel in the way.  What the Gate 3 probe
// and Gate 4 measure is the spill END TO END; what this test pins is the machinery underneath it - the closed
// posture that allocates nothing, the -1 that means "the page stays in VRAM", the leak figure a close reports,
// the (layer, component) offset law the kernels' row arithmetic is written against, and the D2H copy's byte
// fidelity across all five components of all twelve QSA layers.
static void test_basin_kv() {
    std::printf("[basinkv] start\n");
    std::string err;
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    CHECK(err.empty(), "basinkv geometry: %s", err.c_str());
    if (!err.empty()) return;
    const int64_t Q = geo.n_qsa_layers;
    const int64_t bpp = geo.page_bytes * Q;      // one logical page = five components x every QSA layer

    // (a) The closed posture is a valid posture, not a failure: budget 0 maps nothing and reports zeros.
    {
        BasinKvHostArena b;
        CHECK(b.open(geo, 0, err), "budget 0 opens closed: %s", err.c_str());
        CHECK(!b.on() && b.max_pages() == 0 && b.bytes_per_page() == 0, "closed posture");
        CHECK(b.alloc() == -1, "a closed arena hands out nothing");
        CHECK(b.dev_base(0, kCompK) == nullptr && b.dev_k_q(0) == nullptr, "a closed arena has no device views");
        CHECK(b.close() == 0, "a closed arena leaks nothing");
        const auto c = b.census();
        CHECK(!c.on && c.pages_spilled == 0 && c.bytes_d2h == 0 && c.leaks == 0, "the closed census is zeros");
    }

    // (b) A budget smaller than one logical page is a refusal, not an arena with zero slots.
    {
        BasinKvHostArena b;
        CHECK(!b.open(geo, bpp - 1, err) && !err.empty(), "a sub-page budget is refused: %s", err.c_str());
        CHECK(!b.on() && b.close() == 0, "the refused arena is still closed and clean");
    }

    // (c) Slot law: ascending slots, exhaustion is -1 (never an error), release re-arms the free list, and the
    // census tracks in-use and the high-water mark.
    {
        BasinKvHostArena b;
        CHECK(b.open(geo, 3 * bpp, err), "3-slot open: %s", err.c_str());
        CHECK(b.on() && b.max_pages() == 3 && b.bytes_per_page() == bpp, "3-slot posture");
        const long long a0 = b.alloc(), a1 = b.alloc(), a2 = b.alloc();
        CHECK(a0 == 0 && a1 == 1 && a2 == 2, "slots come out ascending: %lld %lld %lld", a0, a1, a2);
        CHECK(b.alloc() == -1, "an exhausted arena returns -1 so the page stays in VRAM");
        CHECK(b.valid(a1) && !b.valid(a0 + 99), "valid() tracks the held set");
        const auto c1 = b.census();
        CHECK(c1.in_use == 3 && c1.peak_host_bytes == 3 * bpp, "census in_use 3, peak 3 pages: in_use %lld peak %lld",
              (long long) c1.in_use, (long long) c1.peak_host_bytes);
        b.release(a1);
        CHECK(!b.valid(a1), "release clears the held bit");
        const long long a3 = b.alloc();
        CHECK(a3 == a1, "a released slot is handed back (%lld vs %lld)", a3, a1);
        // (d) The leak figure is the slots a stream forgot to give back, counted before the arenas go away.
        // Three are still held here: a0, a2, and a1 re-acquired as a3 by the free-list clause above.
        const int64_t leaks_at_close = b.close();
        CHECK(leaks_at_close == 3, "close reports the three slots still held: %lld", (long long) leaks_at_close);
        CHECK(b.census().leaks == 3, "and the census carries it: %lld", (long long) b.census().leaks);
    }

    // (e) The offset law.  The arena is COMPONENT-MAJOR, exactly like the VRAM arena it mirrors: each component
    // of each QSA layer is one contiguous block of max_pages slots, laid out in the KvComp enum order
    // (K, V, KS, VS, Idx - paged_kv.hpp:37), and slot h sits h * comp_stride inside its block.  That is what the
    // kernels' row arithmetic assumes: a spilled granule h*gpp+g addresses (h * n_kv_heads + kvh) * page_size +
    // cell inside the component block, the same arithmetic the VRAM arena serves.
    {
        BasinKvHostArena b;
        CHECK(b.open(geo, 2 * bpp, err), "offset-law open: %s", err.c_str());
        const int64_t MP = b.max_pages();
        for (int64_t q = 0; q < Q; ++q) {
            CHECK(b.dev_k_q((int) q) && b.dev_v_q((int) q) && b.dev_k_scale((int) q) &&
                      b.dev_v_scale((int) q) && b.dev_idx((int) q),
                  "layer %lld exposes all five views", (long long) q);
            CHECK((uint8_t*) b.dev_v_q((int) q) - (uint8_t*) b.dev_k_q((int) q) == MP * geo.comp_stride[kCompK],
                  "layer %lld: the V block follows the K block (MP * comp_stride[K])", (long long) q);
            CHECK((uint8_t*) b.dev_k_scale((int) q) - (uint8_t*) b.dev_k_q((int) q) ==
                      MP * (geo.comp_stride[kCompK] + geo.comp_stride[kCompV]),
                  "layer %lld: the K-scale block follows K and V", (long long) q);
            CHECK((uint8_t*) b.dev_v_scale((int) q) - (uint8_t*) b.dev_k_q((int) q) ==
                      MP * (geo.comp_stride[kCompK] + geo.comp_stride[kCompV] + geo.comp_stride[kCompKS]),
                  "layer %lld: the V-scale block follows K, V and K-scale", (long long) q);
            CHECK((uint8_t*) b.dev_idx((int) q) - (uint8_t*) b.dev_k_q((int) q) ==
                      MP * (geo.comp_stride[kCompK] + geo.comp_stride[kCompV] + geo.comp_stride[kCompKS] +
                            geo.comp_stride[kCompVS]),
                  "layer %lld: the Idx block closes the layer", (long long) q);
            if (q + 1 < Q)
                CHECK((uint8_t*) b.dev_k_q((int) (q + 1)) - (uint8_t*) b.dev_k_q((int) q) == MP * geo.page_bytes,
                      "layer %lld -> %lld advances one whole layer block (MP * page_bytes)",
                      (long long) q, (long long) (q + 1));
        }
        CHECK(b.dev_base(-1, kCompK) == nullptr && b.dev_k_q((int) Q) == nullptr,
              "an out-of-range layer is null, never a wild address");
        b.close();
    }

    // (f) The copy itself, against a real VRAM pool: five components x twelve layers land byte-exact in the host
    // slot, the census counts the spill, an unmapped page is refused rather than read, and the VRAM page is
    // untouched - the caller releases it only after this returns.
    {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        VramPool pool;
        CHECK(pool.open((int64_t) free_b - 640 * (1 << 20), 0, err), "pool open: %s", err.c_str());
        PagedKvPool kv;
        CHECK(kv.open(geo, pool, 65536, err), "kv open: %s", err.c_str());
        BasinKvHostArena b;
        CHECK(b.open(geo, 2 * bpp, err), "copy-law open: %s", err.c_str());

        std::vector<PageId> pages((size_t) Q, kNoPage);
        // One pattern per (layer, component): the fill loop below overwrites per layer, so a single
        // flat pattern table would leave the fidelity check comparing every layer against the LAST
        // layer's bytes.
        std::vector<std::vector<std::vector<uint8_t>>> pat(
            (size_t) Q, std::vector<std::vector<uint8_t>>((size_t) kCompCount));
        for (int64_t q = 0; q < Q; ++q) {
            pages[(size_t) q] = kv.alloc_page((int) q);
            CHECK(pages[(size_t) q] != kNoPage, "alloc_page layer %lld", (long long) q);
            for (int c = 0; c < kCompCount; ++c) {
                pat[(size_t) q][(size_t) c].resize((size_t) geo.comp_stride[c]);
                for (int64_t i = 0; i < geo.comp_stride[c]; ++i)
                    pat[(size_t) q][(size_t) c][(size_t) i] = (uint8_t) (q * 7 + c * 101 + i * 13);
                CHECK(cudaMemcpy(kv.comp_addr(pages[(size_t) q], c), pat[(size_t) q][(size_t) c].data(),
                                 (size_t) geo.comp_stride[c], cudaMemcpyHostToDevice) == cudaSuccess,
                      "fill layer %lld comp %d", (long long) q, c);
            }
        }
        const long long h = b.alloc();
        CHECK(h >= 0, "one host slot for the page");
        CHECK(b.copy_page_from_kv(kv, pages.data(), h, nullptr, err), "copy_page_from_kv: %s", err.c_str());
        for (int64_t q = 0; q < Q; ++q)
            for (int c = 0; c < kCompCount; ++c) {
                const uint8_t* base = (const uint8_t*) b.dev_base((int) q, (KvComp) c);
                CHECK(base != nullptr, "layer %lld comp %d has a host view", (long long) q, c);
                if (!base) continue;
                const uint8_t* at = base + (int64_t) h * geo.comp_stride[c];
                bool same = true;
                for (int64_t i = 0; i < geo.comp_stride[c]; ++i)
                    if (at[(size_t) i] != pat[(size_t) q][(size_t) c][(size_t) i]) { same = false; break; }
                CHECK(same, "layer %lld comp %d landed byte-exact in host slot %lld", (long long) q, c, h);
            }
        const auto c2 = b.census();
        CHECK(c2.pages_spilled == 1 && c2.bytes_d2h == bpp && c2.in_use == 1,
              "the census counts the spill: pages %lld bytes %lld in_use %lld", (long long) c2.pages_spilled,
              (long long) c2.bytes_d2h, (long long) c2.in_use);
        CHECK(kv.is_mapped(pages[0]), "the VRAM page is still mapped: the caller releases it, not the copy");

        // The skip law: a layer whose page is already host-resident (kNoPage here) is skipped, not an error - a
        // partially spilled page is a normal state - and the census counts only the bytes that actually moved.
        std::vector<PageId> part = pages;
        part[3] = kNoPage;
        const long long h2 = b.alloc();
        CHECK(h2 >= 0, "a second host slot");
        {
            // Paint a sentinel over the layer-3 slot first, so "skipped" is proven rather than assumed: fresh
            // pinned memory is not guaranteed to be zero, and a zero read would prove nothing.
            uint8_t* at = (uint8_t*) b.dev_base(3, kCompK) + (size_t) h2 * geo.comp_stride[kCompK];
            for (int64_t i = 0; i < geo.comp_stride[kCompK]; ++i) at[(size_t) i] = (uint8_t) 0xA5;
        }
        CHECK(b.copy_page_from_kv(kv, part.data(), h2, nullptr, err), "a partially mapped page copies: %s",
              err.c_str());
        const auto c3 = b.census();
        CHECK(c3.pages_spilled == 2 && c3.bytes_d2h == 2 * bpp - geo.page_bytes && c3.in_use == 2,
              "the census counts only what moved: pages %lld bytes %lld in_use %lld",
              (long long) c3.pages_spilled, (long long) c3.bytes_d2h, (long long) c3.in_use);
        {
            const uint8_t* at = (const uint8_t*) b.dev_base(3, kCompK) + (size_t) h2 * geo.comp_stride[kCompK];
            bool kept = true;
            for (int64_t i = 0; i < geo.comp_stride[kCompK]; ++i)
                if (at[(size_t) i] != (uint8_t) 0xA5) { kept = false; break; }
            CHECK(kept, "the skipped layer's slot was never written (slot %lld)", h2);
        }

        // (g) the negative-encoding law 372 shares between the writer (update_pages_basin / serve's
        //     push_tables) and the readers (the decode/prompt attention kernels and idx_gather_f16):
        //     a table entry e <= -2 names host slot h = -(e + 2).  The kernel-visible QsaState table is
        //     GRANULE-level, so the same slot is written once per granule as
        //     e_g = -((h * gpp + g) + 2) and must decode back to the same slot; -1 (kNoPage) and every
        //     e >= 0 must never be read as a host entry.  gpp = 64 / sh_.page_size = 16
        //     (composition.cpp:787-791: one pool page is exactly 16 consecutive granule pages).
        {
            const int gpp = 16;
            bool enc_ok = true;
            for (long long hh : { h, h2 }) {
                for (int g = 0; g < gpp; ++g) {
                    const int32_t e = (int32_t) (-((hh * gpp + g) + 2));
                    if (!(e <= -2 && -(long long) (e + 2) / gpp == hh)) enc_ok = false;
                }
                const int32_t e_page = (int32_t) (-(hh + 2));
                if (!(e_page <= -2 && -(long long) (e_page + 2) == hh)) enc_ok = false;
            }
            CHECK(enc_ok, "the -(h+2) encoding round-trips at page level and at granule level (gpp=%d)", gpp);
            int32_t sentinel = (int32_t) kNoPage;   // M6-Win: same value; deliberately non-const so MSVC does not constant-fold the compare below (C4127)
            CHECK(!(sentinel <= -2), "the -1 mask sentinel is never a host entry (kNoPage=%d)", (int) kNoPage);
            CHECK(b.valid(h) && b.valid(h2), "a held slot is valid");
            CHECK(!b.valid(-1) && !b.valid(b.max_pages()), "an unheld or out-of-range slot is not valid");
        }

        b.release(h);
        b.release(h2);
        CHECK(b.close() == 0, "the arena closes with zero leaks");
        for (PageId p : pages) if (p != kNoPage) kv.release_page(p);
        CHECK(kv.close() == 0, "the pool closes with zero leaks");
        pool.close();
    }
    std::printf("[basinkv] done\n");
}

// M9-B B1 (HG_M9B_BASIN_DEDUP): the content-addressed, refcounted BasinKV host arena.  The Phase 1 R1 census
// measured the gap on b076e979: 12 spill sessions of one shared prefix paid 12 full D2Hs of the SAME bytes
// (duplicate-D2H factor 12.0).  This arm pins the machinery that closes it - the hit that copies nothing, the
// refcount that keeps a shared slot alive, the LRU that recycles only UNHELD slots, the generation that
// rejects a stale holder, the publish-after-copy law, and the leak figure that does NOT count a cached slot.
static void test_m9b_basin_dedup() {
    std::printf("[m9b_basin_dedup] start\n");
    std::string err;
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    CHECK(err.empty(), "dedup geometry: %s", err.c_str());
    if (!err.empty()) return;
    const int64_t Q = geo.n_qsa_layers;
    const int64_t bpp = geo.page_bytes * Q;      // one logical page, five comps, every QSA layer

    // (a) The OFF posture is inert.  find_or_alloc refuses, the four new census fields stay zero, and the
    // shipped slot law (alloc / release / the max_pages-minus-free leak figure) is untouched.
    {
        BasinKvHostArena b;
        CHECK(b.open(geo, 2 * bpp, err), "off-posture open: %s", err.c_str());
        CHECK(!b.dedup_enabled(), "the dedup posture is OFF unless armed at open()");
        long long h = -1; uint64_t g = 0; bool hit = false;
        CHECK(!b.find_or_alloc(0x1234ull, h, g, hit), "the off posture refuses find_or_alloc");
        CHECK(h == -1 && g == 0 && !hit, "a refused find_or_alloc hands back nothing");
        const long long a0 = b.alloc();
        CHECK(a0 == 0 && b.census().in_use == 1, "the shipped alloc still works: a0 %lld", a0);
        const auto c0 = b.census();
        CHECK(c0.hits == 0 && c0.dup_avoided == 0 && c0.evictions == 0 && c0.cached_pages == 0,
              "the new census fields stay zero with the lever off");
        CHECK(b.close() == 1, "the shipped leak figure still counts an unreleased slot: %lld",
              (long long) b.census().leaks);
    }

    // (b) The dedup posture against a real VRAM pool: two streams, one shared page key, ONE copy.
    {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        VramPool pool;
        CHECK(pool.open((int64_t) free_b - 640 * (1 << 20), 0, err), "pool open: %s", err.c_str());
        PagedKvPool kv;
        CHECK(kv.open(geo, pool, 65536, err), "kv open: %s", err.c_str());
        BasinKvHostArena b;
        CHECK(b.open(geo, 4 * bpp, err, true), "dedup open: %s", err.c_str());
        CHECK(b.dedup_enabled() && b.max_pages() == 4, "dedup posture: %d slots %lld",
              (int) b.dedup_enabled(), (long long) b.max_pages());

        std::vector<PageId> pages((size_t) Q, kNoPage);
        std::vector<std::vector<std::vector<uint8_t>>> pat(
            (size_t) Q, std::vector<std::vector<uint8_t>>((size_t) kCompCount));
        for (int64_t q = 0; q < Q; ++q) {
            pages[(size_t) q] = kv.alloc_page((int) q);
            CHECK(pages[(size_t) q] != kNoPage, "alloc_page layer %lld", (long long) q);
            for (int c = 0; c < kCompCount; ++c) {
                pat[(size_t) q][(size_t) c].resize((size_t) geo.comp_stride[c]);
                for (int64_t i = 0; i < geo.comp_stride[c]; ++i)
                    pat[(size_t) q][(size_t) c][(size_t) i] = (uint8_t) (q * 11 + c * 97 + i * 19 + 5);
                CHECK(cudaMemcpy(kv.comp_addr(pages[(size_t) q], c), pat[(size_t) q][(size_t) c].data(),
                                 (size_t) geo.comp_stride[c], cudaMemcpyHostToDevice) == cudaSuccess,
                      "fill layer %lld comp %d", (long long) q, c);
            }
        }

        const uint64_t key = 0x0B1E1234ABCD9876ull;
        long long h1 = -1; uint64_t g1 = 0; bool hit1 = false;
        CHECK(b.find_or_alloc(key, h1, g1, hit1) && !hit1, "the first holder of a key is a miss");
        CHECK(h1 >= 0 && g1 == b.slot_gen(h1), "the miss hands back the slot and its generation");
        CHECK(!b.keyed(h1) && b.refcount(h1) == 1, "PUBLISH-AFTER-COPY: unkeyed until the bytes land");
        CHECK(b.copy_page_from_kv(kv, pages.data(), h1, nullptr, err), "first copy_page_from_kv: %s",
              err.c_str());
        CHECK(b.publish_key(key, h1, g1), "publish after the copy lands");
        CHECK(b.keyed(h1) && b.refcount(h1) == 1, "keyed, one holder");
        const int64_t d2h_first = b.census().bytes_d2h;
        CHECK(d2h_first == bpp, "one full D2H of the logical page: %lld vs %lld",
              (long long) d2h_first, (long long) bpp);
        {   // the copy landed byte-exact in the shared slot
            bool same = true;
            for (int64_t q = 0; q < Q && same; ++q)
                for (int c = 0; c < kCompCount && same; ++c) {
                    const uint8_t* at = (const uint8_t*) b.dev_base((int) q, (KvComp) c)
                                        + (size_t) h1 * geo.comp_stride[c];
                    for (int64_t i = 0; i < geo.comp_stride[c]; ++i)
                        if (at[(size_t) i] != pat[(size_t) q][(size_t) c][(size_t) i]) { same = false; break; }
                }
            CHECK(same, "the shared slot holds the page byte-exact");
        }

        // The second stream, same key: a HIT, and zero bytes cross the bus.
        long long h2 = -1; uint64_t g2 = 0; bool hit2 = false;
        CHECK(b.find_or_alloc(key, h2, g2, hit2) && hit2, "the second holder of the key hits");
        CHECK(h2 == h1 && g2 == g1, "the hit names the same slot and generation: %lld/%lld", h2, h1);
        CHECK(b.refcount(h1) == 2, "the shared slot carries two holders: %d", (int) b.refcount(h1));
        CHECK(b.census().bytes_d2h == d2h_first, "the hit moved ZERO bytes: %lld",
              (long long) b.census().bytes_d2h);
        CHECK(b.census().hits == 1 && b.census().dup_avoided == 1, "hits %lld dup_avoided %lld",
              (long long) b.census().hits, (long long) b.census().dup_avoided);
        CHECK(b.census().in_use == 1, "in_use counts SLOTS, not holders: %lld",
              (long long) b.census().in_use);

        // Release law: the last holder lets go and the slot stays RESIDENT (keyed, refcount 0, LRU-eligible).
        b.release(h1);
        CHECK(b.refcount(h1) == 1 && b.valid(h1) && b.census().in_use == 1, "one holder left");
        b.release(h1);
        CHECK(b.refcount(h1) == 0 && b.valid(h1) && b.keyed(h1), "cached, not destroyed");
        CHECK(b.census().cached_pages == 1 && b.census().in_use == 0, "the census reads the cache: cached %lld",
              (long long) b.census().cached_pages);
        long long h3 = -1; uint64_t g3 = 0; bool hit3 = false;
        CHECK(b.find_or_alloc(key, h3, g3, hit3) && hit3 && h3 == h1, "a cached slot is re-pinned, not recopied");
        CHECK(b.census().bytes_d2h == d2h_first, "the re-pin still moved zero bytes: %lld",
              (long long) b.census().bytes_d2h);
        b.release(h3);

        // The failed-copy rollback first, while the free list still has room: an unmapped VRAM page refuses
        // the copy, and the slot it was writing was NEVER KEYED - so no other stream can find a half-written
        // page, whatever the caller does with the slot afterwards.
        const long long hf = b.alloc();                 // the shipped path, still available under dedup
        CHECK(hf >= 0, "alloc() still works under the dedup posture");
        std::vector<PageId> bad((size_t) Q, kNoPage);
        bad[0] = (PageId) (kv.slots_total() + 17);      // never minted: not mapped, not addressable
        CHECK(!b.copy_page_from_kv(kv, bad.data(), hf, nullptr, err), "an unmapped page is refused: %s",
              err.c_str());
        CHECK(!b.keyed(hf), "the rolled-back slot was never keyed");
        b.release(hf);
        CHECK(!b.valid(hf), "the rolled-back slot went back to the free list");

        // LRU law: fill the arena from the free list, then the next miss recycles the OLDEST cached slot.
        long long hh = -1; uint64_t hg = 0; bool hitx = false;
        std::vector<long long> held_slots;
        for (int n = 1; n <= 3; ++n) {
            CHECK(b.find_or_alloc(key + (uint64_t) n * 7919ull, hh, hg, hitx) && !hitx,
                  "miss %d takes a free slot", n);
            CHECK(b.publish_key(key + (uint64_t) n * 7919ull, hh, hg), "publish miss %d", n);
            held_slots.push_back(hh);
        }
        CHECK(b.census().evictions == 0, "the free list covered those misses: evictions %lld",
              (long long) b.census().evictions);
        CHECK(b.census().cached_pages == 1, "only the released slot is evictable: %lld",
              (long long) b.census().cached_pages);
        CHECK(b.find_or_alloc(key + 55555ull, hh, hg, hitx) && !hitx, "the next miss evicts the LRU front");
        CHECK(hh == h1, "the victim is the oldest cached slot: %lld vs %lld", hh, h1);
        CHECK(b.census().evictions == 1 && b.census().cached_pages == 0, "one eviction: %lld",
              (long long) b.census().evictions);
        CHECK(b.slot_gen(h1) == g1 + 1, "the eviction bumped the generation: %llu vs %llu",
              (unsigned long long) b.slot_gen(h1), (unsigned long long) g1);
        CHECK(!b.add_ref(h1, g1), "a holder naming the OLD generation is refused (§358(b))");
        long long hgone = -1; uint64_t hgen = 0;
        CHECK(!b.lookup_and_pin(key, hgone, hgen), "the evicted key is gone from the map");
        CHECK(b.publish_key(key + 55555ull, hh, hg), "the recycled slot publishes its new key");
        CHECK(b.add_ref(h1, b.slot_gen(h1)), "the CURRENT generation pins");
        held_slots.push_back(h1);
        // Every slot is pinned now (refcount > 0): the arena REFUSES rather than evicting a held slot, and
        // the caller keeps the page in VRAM - the safe direction.
        CHECK(!b.find_or_alloc(key + 99991ull, hh, hg, hitx), "a fully pinned arena refuses");
        CHECK(hh == -1, "the refusal hands back no slot");
        CHECK(b.census().evictions == 1, "and it evicted nothing: %lld", (long long) b.census().evictions);

        // The leak law: every holder lets go, the keyed slots stay resident as cache, and a cached slot is
        // NOT a leak - only a slot a holder still owns at close() is.
        for (long long s : held_slots) b.release(s);
        b.release(h1);   // add_ref above made a SECOND holder on the recycled slot: both let go
        CHECK(b.census().in_use == 0, "no slot is held at close: %lld", (long long) b.census().in_use);
        CHECK(b.census().cached_pages == 4, "every keyed slot is cached, not destroyed: %lld",
              (long long) b.census().cached_pages);
        CHECK(b.close() == 0, "close() reports zero leaks with cached slots resident");
        CHECK(b.census().leaks == 0, "and the census agrees: %lld", (long long) b.census().leaks);

        for (PageId p : pages) if (p != kNoPage) kv.release_page(p);
        CHECK(kv.close() == 0, "the pool closes with zero leaks");
        pool.close();
    }

    // (c) M9-B fix 3: the free list is an incarnation boundary too.  A slot that reaches free_ UNKEYED never
    // passed through unkey_locked, so unless the pop from free_ starts a new generation, a holder still naming
    // the old {slot, generation} can pin bytes that now belong to the slot's next tenant (§358(b)).  B2 hits
    // this shape directly: a hybrid checkpoint records {h, gen} for a spilled slot, and the arena may hand that
    // very slot to somebody else before the adopt arrives.  The arena is sized to ONE slot on purpose: free_ is
    // FIFO, so a wider arena would hand back a never-used slot first and grade nothing.
    {
        std::string err2;
        BasinKvHostArena rb;
        CHECK(rb.open(geo, bpp, err2, true), "recycle arena opens: %s", err2.c_str());
        const long long s0 = rb.alloc();
        CHECK(s0 >= 0, "alloc hands back a slot: %lld", s0);
        if (s0 < 0) return;
        const uint64_t sg0 = rb.slot_gen(s0);
        CHECK(rb.refcount(s0) == 1, "an unkeyed alloc has exactly one holder: %d", (int) rb.refcount(s0));
        rb.release(s0);                       // unkeyed at refs 0: straight back to the free list
        CHECK(rb.census().in_use == 0, "the unkeyed slot went back to the pool: in_use %lld",
              (long long) rb.census().in_use);
        const long long s1 = rb.alloc();
        CHECK(s1 == s0, "the freed slot is handed back: %lld vs %lld", s1, s0);
        CHECK(rb.slot_gen(s1) == sg0 + 1, "the recycled slot is a NEW incarnation: %llu -> %llu",
              (unsigned long long) sg0, (unsigned long long) rb.slot_gen(s1));
        CHECK(!rb.add_ref(s1, sg0), "a holder naming the pre-recycling generation is refused (§358(b))");
        CHECK(rb.refcount(s1) == 1, "and the stale pin added no holder: %d", (int) rb.refcount(s1));
        CHECK(rb.add_ref(s1, rb.slot_gen(s1)), "the current generation pins");
        CHECK(rb.refcount(s1) == 2, "and the pin is counted: %d", (int) rb.refcount(s1));
        rb.release(s1);
        rb.release(s1);                       // both holders let go: the slot is on the free list again
        // find_or_alloc's own pop from free_ is the same boundary: the miss it hands back must carry the
        // generation of the incarnation it just started, never the one it inherited.
        const uint64_t fg_pre = rb.slot_gen(s1);
        long long fh = -1; uint64_t fg = 0; bool fhit = false;
        CHECK(rb.find_or_alloc(0xBEEF01ull, fh, fg, fhit) && !fhit, "a miss takes the freed slot");
        CHECK(fh == s1 && fg == fg_pre + 1,
              "the miss's pop is a new incarnation: slot %lld gen %llu vs %llu", fh,
              (unsigned long long) fg, (unsigned long long) fg_pre);
        CHECK(!rb.add_ref(fh, fg_pre), "and the generation that pop replaced is dead to old holders");
        rb.release(fh);                       // unkeyed: back to the free list
        CHECK(rb.close() == 0, "the recycle arena closes with zero leaks");
    }
    std::printf("[m9b_basin_dedup] done\n");
}

// M9-B B2 (HG_M9B_BASIN_CKPT): the hybrid checkpoint's hold over the HOST half of a boundary.  The ck_*
// machinery itself lives in hydragen_serve.cpp and is graded by G1/G2 plus line review; what this arm pins is
// the law that machinery stands on: the add_ref a save takes keeps a spilled page's slot out of the LRU, the
// {slot, generation} pair the save recorded rejects an adopt that arrives after the slot was recycled, every
// release path (drop, trim, supersede, shutdown) hands the reference back exactly once, and the :1312
// VRAM-only pricing arithmetic is what lets a spilled conversation keep a boundary at all - at 128K tokens a
// stream that spilled 24,576 of its pages pins only its ~16,384 hot tokens, which fits the shipped
// --prefix-cache-tokens 65536 budget that pricing all 24,576 pages would refuse.
static void test_m9b_basin_ckpt() {
    std::printf("[m9b_basin_ckpt] start\n");
    std::string err;
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    CHECK(err.empty(), "ckpt geometry: %s", err.c_str());
    if (!err.empty()) return;
    const int64_t Q = geo.n_qsa_layers, P = geo.page_tokens;
    const int64_t bpp = geo.page_bytes * Q;

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    VramPool pool;
    CHECK(pool.open((int64_t) free_b - 640 * (1 << 20), 0, err), "ckpt pool open: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 65536, err), "ckpt kv open: %s", err.c_str());
    BasinKvHostArena b;
    CHECK(b.open(geo, 4 * bpp, err, true), "ckpt arena open: %s", err.c_str());

    // One conversation's prefix: four logical pages sealed under the real chain keys, then the oldest two
    // spilled to the host arena exactly the way basin_spill does it (copy out, publish, hand VRAM back).
    const int64_t NL = 4;
    std::vector<PageId> phys((size_t) (NL * Q), kNoPage);
    std::vector<uint64_t> lkey((size_t) NL, 0);
    uint64_t parent = 0;
    for (int64_t i = 0; i < NL; ++i) {
        std::vector<int32_t> toks((size_t) P);
        for (int64_t t = 0; t < P; ++t) toks[(size_t) t] = (int32_t) (i * P + t + 1);
        parent = PrefixRadixIndex::seal_key(parent, toks.data(), P);
        lkey[(size_t) i] = parent;
        for (int64_t q = 0; q < Q; ++q) {
            const size_t ix = (size_t) (i * Q + q);
            phys[ix] = kv.alloc_page((int) q);
            CHECK(phys[ix] != kNoPage, "ckpt alloc layer %lld page %lld", (long long) q, (long long) i);
            for (int c = 0; c < kCompCount; ++c) {
                std::vector<uint8_t> bytes((size_t) geo.comp_stride[c]);
                for (int64_t x = 0; x < geo.comp_stride[c]; ++x)
                    bytes[(size_t) x] = (uint8_t) (i * 61 + q * 11 + c * 97 + x * 19 + 3);
                CHECK(cudaMemcpy(kv.comp_addr(phys[ix], (KvComp) c), bytes.data(),
                                 (size_t) geo.comp_stride[c], cudaMemcpyHostToDevice) == cudaSuccess,
                      "ckpt fill page %lld comp %d", (long long) ix, c);
            }
        }
    }
    std::vector<int32_t> basin_host((size_t) NL, -1);
    std::vector<uint64_t> basin_gen((size_t) NL, 0);
    for (int64_t i = 0; i < 2; ++i) {
        std::vector<PageId> pg((size_t) Q);
        for (int64_t q = 0; q < Q; ++q) pg[(size_t) q] = phys[(size_t) (i * Q + q)];
        long long h = -1; uint64_t g = 0; bool hit = false;
        CHECK(b.find_or_alloc(lkey[(size_t) i], h, g, hit) && !hit, "spill %lld takes a slot", (long long) i);
        CHECK(b.copy_page_from_kv(kv, pg.data(), h, nullptr, err), "spill %lld copies out: %s",
              (long long) i, err.c_str());
        CHECK(b.publish_key(lkey[(size_t) i], h, g), "spill %lld publishes", (long long) i);
        basin_host[(size_t) i] = (int32_t) h;
        basin_gen[(size_t) i] = g;
        for (int64_t q = 0; q < Q; ++q) kv.release_page(pg[(size_t) q]);   // the spill hands VRAM back
    }
    CHECK(b.ever_spilled(), "the arena copied pages out, so the hook upgrades to the HOST=true graph");

    // The entry record, exactly the shape ck_save_body builds: one BasinRef per LOGICAL page (h = -1 for the
    // VRAM half), and the interleaved VRAM page/key lists that hold only the hot half.
    struct BasinRef { int32_t h; uint64_t gen; };
    std::vector<BasinRef> ck_basin((size_t) NL, BasinRef{-1, 0});
    std::vector<PageId> ck_pages;
    std::vector<uint64_t> ck_keys;
    for (int64_t i = 0; i < NL; ++i) {
        if (basin_host[(size_t) i] >= 0) { ck_basin[(size_t) i] = {basin_host[(size_t) i], basin_gen[(size_t) i]}; continue; }
        for (int64_t q = 0; q < Q; ++q) {
            ck_pages.push_back(phys[(size_t) (i * Q + q)]);
            ck_keys.push_back(lkey[(size_t) i]);
        }
    }
    CHECK((int64_t) ck_pages.size() == (NL - 2) * Q, "the record's VRAM list holds only the hot half: %zu",
          ck_pages.size());

    // The :1312 pricing law.  Priced as shipped (every logical page) this boundary is refused; priced on what
    // the save actually pins in VRAM it fits, and the host half is priced by the arena's own budget + LRU.
    int64_t vram_logical = 0;
    for (int64_t i = 0; i < NL; ++i) {
        if (ck_basin[(size_t) i].h >= 0) continue;
        for (int64_t q = 0; q < Q; ++q)
            if (kv.is_mapped(phys[(size_t) (i * Q + q)])) { ++vram_logical; break; }
    }
    CHECK(vram_logical == NL - 2, "only the hot half is VRAM-pinned: %lld", (long long) vram_logical);
    const int64_t budget = 3 * P;
    CHECK(NL * P > budget, "the shipped whole-boundary price refuses it: %lld > %lld",
          (long long) (NL * P), (long long) budget);
    CHECK(vram_logical * P <= budget, "the VRAM-only price fits the same budget: %lld <= %lld",
          (long long) (vram_logical * P), (long long) budget);

    // The save's pin: one reference per host-backed logical page.
    for (int64_t i = 0; i < NL; ++i)
        if (ck_basin[(size_t) i].h >= 0)
            CHECK(b.add_ref(ck_basin[(size_t) i].h, ck_basin[(size_t) i].gen),
                  "the save pins logical page %lld", (long long) i);
    const long long h0 = basin_host[0], h1 = basin_host[1];
    CHECK(b.refcount(h0) == 2 && b.refcount(h1) == 2, "stream + checkpoint hold the slot: %d/%d",
          (int) b.refcount(h0), (int) b.refcount(h1));

    // The refusal below only exists once NOTHING is evictable, so the rest of the arena is filled with held,
    // keyed slots first: while the free list still has a slot, find_or_alloc takes it and never consults the LRU.
    std::vector<long long> filled;
    while (b.census().in_use < b.max_pages()) {
        const uint64_t fkey = 0x5EED0000ull + (uint64_t) filled.size() * 65537ull;
        long long fh = -1; uint64_t fg = 0; bool fhit = false;
        CHECK(b.find_or_alloc(fkey, fh, fg, fhit) && !fhit, "fill slot %zu takes a free slot", filled.size());
        CHECK(b.publish_key(fkey, fh, fg), "fill slot %zu publishes", filled.size());
        filled.push_back(fh);
    }

    // A checkpoint's hold is not evictable.  Pin every remaining cached slot too, so the whole arena is held:
    // the next spill REFUSES, the pinned pages keep their key and their generation, and nothing moves.
    long long nh = -1; uint64_t ng = 0; bool nhit = false;
    for (long long s = 0; s < b.max_pages(); ++s)
        if (b.refcount(s) == 0 && b.keyed(s))
            CHECK(b.add_ref(s, b.slot_gen(s)), "pin the cached slot %lld", s);
    CHECK(!b.find_or_alloc(0xDEAD0001ull, nh, ng, nhit), "a fully pinned arena refuses rather than evicting");
    CHECK(nh == -1 && b.census().evictions == 0, "and it evicted nothing: %lld", (long long) b.census().evictions);
    CHECK(b.keyed(h0) && b.slot_gen(h0) == basin_gen[0], "the checkpoint's slot was NOT repurposed");
    CHECK(b.keyed(h1) && b.slot_gen(h1) == basin_gen[1], "nor the second one");

    // The adopt: lookup_and_pin by key, and the recorded {slot, generation} pair, both acquire.
    long long ah = -1; uint64_t ag = 0;
    CHECK(b.lookup_and_pin(lkey[0], ah, ag) && ah == h0, "the adopt finds the resident host page by key");
    CHECK(b.add_ref(ck_basin[1].h, ck_basin[1].gen), "or by the pair the save recorded");
    CHECK(b.refcount(h0) == 3 && b.refcount(h1) == 3, "three holders now name them: %d/%d",
          (int) b.refcount(h0), (int) b.refcount(h1));

    // The VRAM half of the record: the adopt's claim is balanced by end_slot's release, one pair per page, and
    // the interleaved key list carries the logical page's key on every one of its Q layer pages.
    for (PageId pg : ck_pages) CHECK(kv.claim(pg), "the adopt claims the hot page");
    for (size_t j = 0; j < ck_pages.size(); ++j) {
        CHECK(ck_keys[j] == lkey[(size_t) (2 + j / (size_t) Q)], "the hot page carries its logical key");
        kv.release_page(ck_pages[j]);                     // end_slot's radix.release, at pool level
    }

    // Every release path goes through one helper that clears the list, so drop / trim / supersede / shutdown
    // cannot hand the same reference back twice.  Model that helper and prove the second call is inert.
    auto ck_release = [&](std::vector<BasinRef>& v) {
        for (const BasinRef s : v) if (s.h >= 0) b.release(s.h);
        v.clear();
    };
    b.release(h0); b.release(h1);                        // the adopting stream lets go first
    ck_release(ck_basin);                                // the checkpoint's drop
    ck_release(ck_basin);                                // supersede/shutdown calling it again: inert
    CHECK(b.refcount(h0) == 1 && b.refcount(h1) == 1, "one holder left after the double release: %d/%d",
          (int) b.refcount(h0), (int) b.refcount(h1));
    b.release(h0); b.release(h1);                        // the stream that spilled lets go
    CHECK(b.refcount(h0) == 0 && b.keyed(h0), "resident as cache, not destroyed");
    // The fill was scaffolding for the refusal check; it lets go only AFTER h0/h1 are cached, so the LRU front
    // is still h0 when the next spill recycles a slot below.
    for (long long fh : filled) b.release(fh);
    filled.clear();

    // The generation law: the arena recycles that cached slot for another key, and the {slot, generation} pair
    // the save recorded is refused - the adopt reads nothing, which is the whole point of carrying `gen`.
    CHECK(b.find_or_alloc(0xBEEF0001ull, nh, ng, nhit) && !nhit, "the next spill recycles a cached slot");
    CHECK(nh == h0, "the LRU front is the oldest cached slot: %lld vs %lld", nh, h0);
    CHECK(b.publish_key(0xBEEF0001ull, nh, ng), "the recycled slot publishes its new key");
    CHECK(b.slot_gen(h0) == basin_gen[0] + 1, "the eviction bumped the generation: %llu vs %llu",
          (unsigned long long) b.slot_gen(h0), (unsigned long long) basin_gen[0]);
    CHECK(!b.add_ref(h0, basin_gen[0]), "the stale {slot, generation} pair is refused (§358(b))");
    CHECK(!b.lookup_and_pin(lkey[0], ah, ag), "and the old key no longer names a resident slot");

    // The leak law across both pools: every holder lets go, cached slots are not leaks.
    for (long long s = 0; s < b.max_pages(); ++s) while (b.refcount(s) > 0) b.release(s);
    CHECK(b.census().in_use == 0, "no slot is held at close: %lld", (long long) b.census().in_use);
    CHECK(b.close() == 0, "the arena closes with zero leaks: %lld", (long long) b.census().leaks);
    for (int64_t i = 2; i < NL; ++i)
        for (int64_t q = 0; q < Q; ++q) kv.release_page(phys[(size_t) (i * Q + q)]);
    const int64_t kv_leaks = kv.close();
    CHECK(kv_leaks == 0, "the pool closes with zero leaks: %lld", (long long) kv_leaks);
    pool.close();
    std::printf("[m9b_basin_ckpt] done\n");
}

static void test_m9b_basin_hybrid() {
    // M9-B B3 (HG_M9B_BASIN_HYBRID_RESTORE): the bridge between the BasinKV host arena and the StateIO page
    // tier.  A hybrid spill must move a host-resident page's bytes into the tier WITHOUT a device->host
    // transfer, and a hybrid restore must be able to fill an arena slot on a boot that has never copied a
    // single page out of VRAM - which is exactly the case the §385 graph-posture catch is about, because the
    // hook decides whether decode attention runs the HOST=true instantiation from ever_spilled().
    std::printf("[m9b_basin_hybrid] start\n");
    std::string err;
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    CHECK(err.empty(), "hybrid geometry: %s", err.c_str());
    if (!err.empty()) return;
    const int64_t Q = geo.n_qsa_layers, P = geo.page_tokens;
    const int NL = 3;
    int64_t packed = 0;
    for (int c = 0; c < kCompCount; ++c) packed += geo.comp_stride[c];   // HostPagePool's packed layout
    CHECK(packed > 0, "the packed page layout has a size");

    VramPool pool;
    CHECK(pool.open(64 * MiB, 0, err), "hybrid pool: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 4096, err), "hybrid kv: %s", err.c_str());
    const int64_t arena_bytes = 8ll * geo.page_bytes * geo.n_qsa_layers;
    BasinKvHostArena src, dst;
    CHECK(src.open(geo, arena_bytes, err, true), "source arena: %s", err.c_str());
    CHECK(dst.open(geo, arena_bytes, err, true), "restored arena: %s", err.c_str());
    CHECK(!src.ever_spilled() && !dst.ever_spilled(), "a fresh arena has not spilled");

    // Distinct bytes per (logical page, layer, component): a packed block that matches the pool's own view
    // proves the component ORDER and the comp_stride offsets, not merely the byte count.
    // comp_addr hands back a DEVICE address (paged_kv.hpp:81), so the pattern is generated in host bytes and
    // crosses the bus by cudaMemcpy - the shipped arms' fill law (this file, the §basinkv copy-law arm) - and
    // the reference side of every comparison below is the same deterministic function, never a device read.
    auto pat_byte = [](int64_t i, int64_t q, int c, int64_t b) {
        return (uint8_t) (((0x11 * (c + 1)) ^ (0x37 * (i + 1) + 0x09 * (q + 1) + b)) & 0xff);
    };
    std::vector<int32_t> phys((size_t) (NL * Q), kNoPage);
    for (int64_t i = 0; i < NL; ++i)
        for (int64_t q = 0; q < Q; ++q) {
            phys[(size_t) (i * Q + q)] = kv.alloc_page((int) q);
            CHECK(phys[(size_t) (i * Q + q)] != kNoPage, "alloc_page layer %lld", (long long) q);
            for (int c = 0; c < kCompCount; ++c) {
                std::vector<uint8_t> bytes((size_t) geo.comp_stride[c]);
                for (int64_t b = 0; b < geo.comp_stride[c]; ++b) bytes[(size_t) b] = pat_byte(i, q, c, b);
                CHECK(cudaMemcpy(kv.comp_addr(phys[(size_t) (i * Q + q)], (KvComp) c), bytes.data(),
                                 (size_t) geo.comp_stride[c], cudaMemcpyHostToDevice) == cudaSuccess,
                      "fill page %lld layer %lld comp %d", (long long) i, (long long) q, c);
            }
        }

    // The chain key is the one the VRAM radix uses, so the arena and the radix agree by construction.
    std::vector<int32_t> toks((size_t) (NL * P));
    for (size_t t = 0; t < toks.size(); ++t) toks[t] = (int32_t) (100 + (int) t);
    std::vector<uint64_t> lk((size_t) NL, 0);
    {
        uint64_t parent = 0;
        for (int64_t i = 0; i < NL; ++i) {
            parent = PrefixRadixIndex::seal_key(parent, toks.data() + (size_t) i * (size_t) P, P);
            lk[(size_t) i] = parent;
        }
    }
    // seal_key continuity: the key of the first VRAM-side page is built on the key of the last host-side page,
    // which is what keeps a split boundary's chain intact across the tier change.
    CHECK(PrefixRadixIndex::seal_key(lk[0], toks.data() + (size_t) P, P) == lk[1],
          "seal_key chains across the host/VRAM boundary");

    // Fill the source arena the shipped way (one D2H per page), keyed and published.
    std::vector<long long> hs((size_t) NL, -1), hs2((size_t) NL, -1);
    std::vector<uint64_t> hg((size_t) NL, 0), hg2((size_t) NL, 0);
    for (int64_t i = 0; i < NL; ++i) {
        long long h = -1; uint64_t g = 0; bool hit = false;
        CHECK(src.find_or_alloc(lk[(size_t) i], h, g, hit), "find_or_alloc page %lld", (long long) i);
        CHECK(!hit, "a first spill misses the key");
        hs[(size_t) i] = h; hg[(size_t) i] = g;
        CHECK(src.copy_page_from_kv(kv, phys.data() + (size_t) (i * Q), h, nullptr, err),
              "copy_page_from_kv page %lld: %s", (long long) i, err.c_str());
        CHECK(src.publish_key(lk[(size_t) i], h, g), "publish_key page %lld", (long long) i);
    }
    CHECK(src.ever_spilled(), "a device->host spill arms ever_spilled");
    const int64_t d2h_after_spill = src.census().bytes_d2h;
    CHECK(d2h_after_spill > 0, "the spill moved bytes over the bus");

    // Pack every host page and compare it against the pool's own bytes, component by component.
    std::vector<uint8_t> blk((size_t) packed, 0), ref((size_t) packed, 0);
    for (int64_t i = 0; i < NL; ++i)
        for (int64_t q = 0; q < Q; ++q) {
            CHECK(src.pack_layer_page(hs[(size_t) i], hg[(size_t) i], (int) q, blk.data()),
                  "pack_layer_page page %lld layer %lld", (long long) i, (long long) q);
            int64_t off = 0;
            for (int c = 0; c < kCompCount; ++c) {
                for (int64_t b = 0; b < geo.comp_stride[c]; ++b)
                    ref[(size_t) (off + b)] = pat_byte(i, q, c, b);
                off += geo.comp_stride[c];
            }
            CHECK(std::memcmp(blk.data(), ref.data(), (size_t) packed) == 0,
                  "packed bytes match the pool (page %lld layer %lld)", (long long) i, (long long) q);
        }
    CHECK(!src.pack_layer_page(hs[0], hg[0] ^ 0x55ull, 0, blk.data()),
          "a stale slot generation is refused by the bridge");
    CHECK(src.census().bytes_d2h == d2h_after_spill,
          "the host->tier bridge moved no device->host bytes (%lld vs %lld)",
          (long long) src.census().bytes_d2h, (long long) d2h_after_spill);

    // Restore into an arena that has NEVER run copy_page_from_kv: a fresh boot taking a hybrid StateIO
    // boundary, which must arm ever_spilled() on its own or decode would read slot -1 in the HOST=false graph.
    for (int64_t i = 0; i < NL; ++i) {
        long long h = -1; uint64_t g = 0; bool hit = false;
        CHECK(dst.find_or_alloc(lk[(size_t) i], h, g, hit), "restore find_or_alloc page %lld", (long long) i);
        for (int64_t q = 0; q < Q; ++q) {
            int64_t off = 0;
            for (int c = 0; c < kCompCount; ++c) {
                for (int64_t b = 0; b < geo.comp_stride[c]; ++b)
                    blk[(size_t) (off + b)] = pat_byte(i, q, c, b);
                off += geo.comp_stride[c];
            }
            CHECK(dst.populate_layer_page(h, (int) q, blk.data()),
                  "populate_layer_page page %lld layer %lld", (long long) i, (long long) q);
        }
        CHECK(dst.publish_key(lk[(size_t) i], h, g), "restore publish_key page %lld", (long long) i);
        CHECK(dst.slot_gen(h) == g, "the recorded generation names the restored slot's incarnation");
        hs2[(size_t) i] = h; hg2[(size_t) i] = g;
    }
    CHECK(dst.ever_spilled(),
          "populate_layer_page arms ever_spilled on an arena that never copied a page out of VRAM");
    CHECK(dst.census().bytes_d2h == 0, "the restore path moved no device->host bytes");
    for (int64_t i = 0; i < NL; ++i)
        for (int64_t q = 0; q < Q; ++q) {
            CHECK(dst.pack_layer_page(hs2[(size_t) i], hg2[(size_t) i], (int) q, ref.data()),
                  "re-pack page %lld layer %lld", (long long) i, (long long) q);
            int64_t off = 0;
            for (int c = 0; c < kCompCount; ++c) {
                std::vector<uint8_t> want((size_t) geo.comp_stride[c]);
                for (int64_t b = 0; b < geo.comp_stride[c]; ++b) want[(size_t) b] = pat_byte(i, q, c, b);
                CHECK(std::memcmp(ref.data() + off, want.data(), (size_t) geo.comp_stride[c]) == 0,
                      "the restored slot holds the bytes it was filled with (page %lld layer %lld comp %d)",
                      (long long) i, (long long) q, c);
                off += geo.comp_stride[c];
            }
        }

    // Abandon mid-page: an unfilled slot was never published, so it keeps no key and goes straight back to the
    // free list - the direction a failed hybrid restore unwinds in.
    {
        long long h = -1; uint64_t g = 0; bool hit = false;
        CHECK(dst.find_or_alloc(0xBEEF0001ull, h, g, hit), "abandon find_or_alloc");
        CHECK(dst.populate_layer_page(h, 0, blk.data()), "a partial fill lands in the slot");
        dst.release(h);                       // abandoned mid-page: never published, so never anyone's key
        CHECK(!dst.keyed(h), "an unpublished slot keeps no key after the abandon");
    }
    for (int64_t i = 0; i < NL; ++i) {
        src.release(hs[(size_t) i]);
        dst.release(hs2[(size_t) i]);
    }
    // (9) M9-B fix 4: `populated_` is a per-INCARNATION predicate, not a lifetime one.  `dst` reached
    //     ever_spilled() purely through populate_layer_page - it never ran a device->host copy, so its census
    //     pages_spilled is still 0 - which is exactly the fresh `--park` boot's shape (a hybrid restore fills
    //     the arena straight out of the tier).  close() has to clear the flag: an arena object that outlives a
    //     close/reopen would otherwise claim a spill it never made, and §385's graph-posture catch
    //     (`hy_host > 0 && !E.basin.ever_spilled()`) would be skipped on the boot that needs it most.
    CHECK(dst.ever_spilled(), "the bridge-filled arena is armed before close");
    CHECK(dst.census().pages_spilled == 0, "and it never ran a device->host copy: %lld",
          (long long) dst.census().pages_spilled);
    CHECK(src.close() == 0, "source arena: leaks == 0");
    CHECK(dst.close() == 0, "restored arena: leaks == 0");
    CHECK(!dst.ever_spilled(), "close() cleared populated_: a closed arena claims no spill");
    CHECK(dst.open(geo, arena_bytes, err, true), "the restored arena reopens: %s", err.c_str());
    CHECK(!dst.ever_spilled(), "the reopened arena claims no spill of its own");
    CHECK(dst.close() == 0, "reopened arena: leaks == 0");
    // Every VRAM page this arm claimed goes back before the pool closes: a slot still in state 1 at close is
    // the pool's leak figure, and the gate reads that figure.
    for (int32_t p : phys) if (p != kNoPage) kv.release_page(p);
    CHECK(kv.close() == 0, "kv pool: nothing still claimed");
    CHECK(pool.close() == 0, "vram pool: nothing outstanding");
    std::printf("[m9b_basin_hybrid] done\n");
}

static void test_m9b_error_unwind_hygiene() {
    // M9-B B4: the post-error contract.  A request that dies mid-page must leave every pool it touched
    // balanced, must not leave a half-written page reachable under its key, and must not let the next request
    // read bytes that are not its own.  This arm drives exactly the primitives end_slot(), ck_release_pages()
    // and the B2/B3 unwind lambdas drive, and grades the leak counters of all three pools at close.
    std::printf("[m9b_error_unwind] start\n");
    std::string err;
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    CHECK(err.empty(), "unwind geometry: %s", err.c_str());
    if (!err.empty()) return;
    const int64_t Q = geo.n_qsa_layers, P = geo.page_tokens;
    const int NL = 2;
    VramPool pool;
    CHECK(pool.open(64 * MiB, 0, err), "unwind pool: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 4096, err), "unwind kv: %s", err.c_str());
    PrefixRadixIndex idx;
    BasinKvHostArena b;
    CHECK(b.open(geo, 6ll * geo.page_bytes * geo.n_qsa_layers, err, true), "unwind arena: %s", err.c_str());
    CHECK(b.max_pages() >= NL + 2, "the arena has room to be pushed to its limit");

    // (1) request A grows two logical pages, seals them through the radix, spills them into the arena, and
    //     only then lets the VRAM half go - the lifetime law (copy out before the page is released).
    std::vector<int32_t> toks = make_tokens(NL * (int) P, 4242u);
    std::vector<int32_t> phys((size_t) (NL * Q), kNoPage), held((size_t) (NL * Q), kNoPage);
    for (int64_t i = 0; i < NL; ++i)
        for (int64_t q = 0; q < Q; ++q) {
            phys[(size_t) (i * Q + q)] = kv.alloc_page((int) q);
            CHECK(phys[(size_t) (i * Q + q)] != kNoPage, "unwind alloc_page layer %lld", (long long) q);
            // comp_addr is a DEVICE address: the fill crosses the bus, it is never written from host code.
            std::vector<uint8_t> bytes((size_t) geo.comp_stride[kCompK]);
            for (int64_t x = 0; x < geo.comp_stride[kCompK]; ++x) bytes[(size_t) x] = (uint8_t) (0x40 + i * 7 + q);
            CHECK(cudaMemcpy(kv.comp_addr(phys[(size_t) (i * Q + q)], kCompK), bytes.data(),
                             (size_t) geo.comp_stride[kCompK], cudaMemcpyHostToDevice) == cudaSuccess,
                  "unwind fill layer %lld", (long long) q);
        }
    std::vector<uint64_t> lk((size_t) NL, 0);
    {
        uint64_t parent = 0;
        for (int64_t i = 0; i < NL; ++i) {
            for (int64_t q = 0; q < Q; ++q) {
                bool deduped = false;
                held[(size_t) (i * Q + q)] =
                    idx.seal_page(kv, (int) q, parent, toks.data() + (size_t) i * (size_t) P,
                                  phys[(size_t) (i * Q + q)], deduped);
            }
            parent = PrefixRadixIndex::seal_key(parent, toks.data() + (size_t) i * (size_t) P, P);
            lk[(size_t) i] = parent;
        }
    }
    std::vector<long long> hs((size_t) NL, -1);
    std::vector<uint64_t> hg((size_t) NL, 0);
    for (int64_t i = 0; i < NL; ++i) {
        long long h = -1; uint64_t g = 0; bool hit = false;
        CHECK(b.find_or_alloc(lk[(size_t) i], h, g, hit), "spill find_or_alloc page %lld", (long long) i);
        hs[(size_t) i] = h; hg[(size_t) i] = g;
        CHECK(b.copy_page_from_kv(kv, held.data() + (size_t) (i * Q), h, nullptr, err),
              "spill copy page %lld: %s", (long long) i, err.c_str());
        CHECK(b.publish_key(lk[(size_t) i], h, g), "spill publish page %lld", (long long) i);
    }
    for (int64_t i = 0; i < NL; ++i)
        for (int64_t q = 0; q < Q; ++q)
            idx.release(kv, (int) q, lk[(size_t) i], held[(size_t) (i * Q + q)]);   // basin_spill's release

    // (2) a checkpoint entry takes its own ref on every host page (ck_save_body), so the stream's death must
    //     not make the page evictable.
    for (int64_t i = 0; i < NL; ++i)
        CHECK(b.add_ref(hs[(size_t) i], hg[(size_t) i]), "the checkpoint pins host page %lld", (long long) i);
    CHECK(b.census().in_use == NL, "both host slots are held after the checkpoint's pin: %lld",
          (long long) b.census().in_use);

    // (3) the error path: end_slot lets go of the slot's own refs first, exactly as the shipped unwind does.
    for (int64_t i = 0; i < NL; ++i) b.release(hs[(size_t) i]);
    CHECK(b.refcount(hs[0]) == 1, "the checkpoint still holds its ref after the stream died: %d",
          (int) b.refcount(hs[0]));
    {
        // The refusal only exists once the arena is FULL of held slots, so push it there: the two checkpoint
        // pages plus enough fresh held slots to fill max_pages.
        std::vector<long long> pinned_extra;
        for (int64_t n = 0; n < b.max_pages() - NL; ++n) {
            long long xh = -1; uint64_t xg = 0; bool xhit = false;
            CHECK(b.find_or_alloc(0x7700ull + (uint64_t) n * 104729ull, xh, xg, xhit) && !xhit,
                  "fill slot %lld of the arena is taken", (long long) n);
            pinned_extra.push_back(xh);
        }
        CHECK(b.census().in_use == b.max_pages(), "the arena is entirely pinned: in_use %lld of %lld",
              (long long) b.census().in_use, (long long) b.max_pages());
        long long nh = -1; uint64_t ng = 0; bool nhit = false;
        CHECK(!b.find_or_alloc(0xFEED0001ull, nh, ng, nhit),
              "an arena whose every slot is pinned refuses instead of evicting a live page");
        CHECK(nh == -1 && b.census().evictions == 0, "the refusal allocated and evicted nothing");
        for (long long xh : pinned_extra) b.release(xh);
    }

    // (4) the checkpoint is dropped twice - the supersede-then-shutdown shape ck_release_pages guards against.
    //     release() is a no-op on a slot nobody holds, so the second pass cannot underflow the count.
    for (int64_t i = 0; i < NL; ++i) b.release(hs[(size_t) i]);
    for (int64_t i = 0; i < NL; ++i) b.release(hs[(size_t) i]);
    CHECK(b.census().in_use == 0, "the double release did not underflow: in_use %lld",
          (long long) b.census().in_use);
    CHECK(b.census().cached_pages == NL, "the keyed pages stay resident as cache: %lld",
          (long long) b.census().cached_pages);

    // (5) request B re-adopts the same boundary: the same slots, the same generations, zero bytes over the bus.
    {
        const int64_t d2h_before = b.census().bytes_d2h;
        for (int64_t i = 0; i < NL; ++i) {
            long long ah = -1; uint64_t ag = 0;
            CHECK(b.lookup_and_pin(lk[(size_t) i], ah, ag), "request B finds page %lld", (long long) i);
            CHECK(ah == hs[(size_t) i] && ag == hg[(size_t) i],
                  "request B gets the same slot under the same generation");
        }
        CHECK(b.census().bytes_d2h == d2h_before, "the reuse moved no device->host bytes");
        CHECK(b.census().hits >= NL && b.census().dup_avoided == 0,
              "the adopt-side reuse is a hit, not a spill-side duplicate (hits %lld dup %lld)",
              (long long) b.census().hits, (long long) b.census().dup_avoided);
        for (int64_t i = 0; i < NL; ++i) b.release(hs[(size_t) i]);
    }

    // (6) §358(b): once a cached slot is recycled for another key, the dead request's {slot, generation} pair
    //     must be refused - never read.  Fill the arena to force the oldest cached slot out.
    {
        const uint64_t old_gen = b.slot_gen(hs[0]);
        const long long old_slot = hs[0];
        std::vector<long long> filler;
        for (int64_t n = 0; n < b.max_pages(); ++n) {
            long long h = -1; uint64_t g = 0; bool hit = false;
            if (!b.find_or_alloc(0x1000ull + (uint64_t) n * 7919ull, h, g, hit)) break;
            filler.push_back(h);
        }
        CHECK(b.census().evictions > 0, "a full arena evicts a cached slot: evictions %lld",
              (long long) b.census().evictions);
        CHECK(!b.add_ref(old_slot, old_gen), "a stale {slot, generation} pair is refused");
        for (long long h : filler) b.release(h);
    }

    // (7) a page whose copy failed is never reachable under its key: the slot went back unkeyed.  kNoPage is
    //     SKIPPED by the copy law (basin_kv.cpp continues the layer loop and the copy still retires), so a
    //     torn copy has to be provoked with an id that is not kNoPage and is not mapped: an id past the pool's
    //     last slot fails the mapped law, returns false, and leaves the slot unkeyed.
    {
        long long h = -1; uint64_t g = 0; bool hit = false;
        CHECK(b.find_or_alloc(0xABCD1234ull, h, g, hit), "a torn page's key allocates a slot");
        const int32_t unmapped = (int32_t) (kv.slots_total() + 7);
        std::vector<int32_t> bad((size_t) Q, unmapped);
        CHECK(!b.copy_page_from_kv(kv, bad.data(), h, nullptr, err), "an unmapped page's copy fails");
        CHECK(err.find("not mapped") != std::string::npos, "the refusal names the mapped law: %s", err.c_str());
        b.release(h);
        CHECK(!b.keyed(h), "a page whose copy failed is never published");
        long long fh = -1; uint64_t fg = 0;
        CHECK(!b.lookup_and_pin(0xABCD1234ull, fh, fg), "the torn page is not reachable under its key");
    }

    // (8) every pool balances at close: the error path leaked nothing.
    const int64_t arena_leaks = b.close();
    CHECK(arena_leaks == 0, "arena: leaks == 0 at close, got %lld", (long long) arena_leaks);
    const int64_t kv_leaks = kv.close();
    CHECK(kv_leaks == 0, "kv pool: nothing still claimed, got %lld", (long long) kv_leaks);
    const int64_t pool_leaks = pool.close();
    CHECK(pool_leaks == 0, "vram pool: nothing outstanding, got %lld", (long long) pool_leaks);
    std::printf("[m9b_error_unwind] done\n");
}

// M9-B fix 3 (the --park disk tier against a hybrid spill): a hybrid boundary's manifest lists EVERY logical
// page in the chain, including the pages whose bytes came out of the BasinKV arena instead of out of VRAM.  If
// the disk tier files only the VRAM-backed pages, that manifest names keys with no artifact behind them: the
// boundary is adoptable only while the RAM tier still holds those pages, and un-adoptable after an eviction or a
// restart - which is exactly what --park exists for.  This arm spills a hybrid boundary into a park dir, reopens
// the service on that dir with an empty RAM tier, and requires the host-backed pages to come back off disk
// byte-exact.
static void test_m9b_basin_park_disk() {
    std::printf("[m9b_basin_park] start\n");
    std::string err;
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    CHECK(err.empty(), "park-disk geometry: %s", err.c_str());
    if (!err.empty()) return;
    const int64_t Q = geo.n_qsa_layers;
    int64_t packed = 0;
    for (int cc = 0; cc < kCompCount; ++cc) packed += geo.comp_stride[cc];
    CHECK(packed == geo.page_bytes, "packed components %lld != page_bytes %lld",
          (long long) packed, (long long) geo.page_bytes);

#ifdef _WIN32
    const std::string park = (std::filesystem::temp_directory_path() / "m9b-park-disk-park").string();
    { std::error_code ec; std::filesystem::remove_all(std::filesystem::temp_directory_path() / "m9b-park-disk-park", ec); }
#else
    const std::string park = "/tmp/m9b-park-disk-park";
    const int pre_rm = std::system("rm -rf /tmp/m9b-park-disk-park");   // a stale dir must not fake a hit
    (void) pre_rm;                                                      // the shipped arms' POSIX form: this TU
#endif                                                                // guards <filesystem> to the Windows side

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    VramPool pool;
    CHECK(pool.open((int64_t) free_b - 640 * (1 << 20), 0, err), "park-disk pool: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 4096, err), "park-disk kv: %s", err.c_str());

    StateIOService sio;
    StateIOService::Config c;
    c.enabled = true;
    c.park_dir = park;
    c.host_budget_bytes = 64 * packed;
    c.park_budget_bytes = 0;                 // unbounded disk tier: the artifacts, not their budget, are graded
    c.park_min_tokens = 1;
    c.write_through = true;                  // M10-A3: explicitly grade immediate write-through (HG_PARK_WRITE_THROUGH=1)
    CHECK(sio.open(geo, c, err), "park-disk service: %s", err.c_str());
    CHECK(sio.disk_on(), "the park dir arms the disk tier");

    // Two logical pages: page 0 is BasinKV-backed (a hole at every QSA position, with the arena's packed block
    // handed over), page 1 is a real VRAM page.  That is the interleaved shape ck_drop builds at :1136.
    const int64_t L = 2;
    std::vector<int32_t> toks = make_tokens(L * geo.page_tokens, 0xB0A0ull);
    std::vector<uint64_t> chain;
    uint64_t parent = 0;
    for (int64_t i = 0; i < L; ++i) {
        parent = PrefixRadixIndex::seal_key(parent, toks.data() + i * geo.page_tokens, geo.page_tokens);
        chain.push_back(parent);
    }
    auto host_pat = [](int64_t page, int comp, int64_t idx) {
        return (uint8_t) (0x30 + page * 61 + comp * 17 + idx * 5);
    };
    std::vector<PageId> pages;
    std::vector<uint64_t> keys;
    std::vector<uint8_t*> hblocks;
    for (int64_t i = 0; i < L; ++i)
        for (int64_t q = 0; q < Q; ++q) {
            uint8_t* hb = nullptr;
            if (i == 0) {                                   // the host-backed page: no VRAM slot at all
                hb = (uint8_t*) std::malloc((size_t) packed);
                CHECK(hb != nullptr, "host block for layer %lld", (long long) q);
                if (!hb) return;
                int64_t off = 0;
                for (int cc = 0; cc < kCompCount; ++cc) {
                    for (int64_t x = 0; x < geo.comp_stride[cc]; ++x)
                        hb[(size_t) (off + x)] = host_pat(i, cc, x);
                    off += geo.comp_stride[cc];
                }
                pages.push_back(kNoPage);
            } else {
                const PageId p = kv.alloc_page((int) q);
                CHECK(p != kNoPage, "alloc_page(%lld)", (long long) q);
                if (p == kNoPage) return;
                for (int cc = 0; cc < kCompCount; ++cc) {
                    std::vector<uint8_t> bytes((size_t) geo.comp_stride[cc]);
                    for (int64_t x = 0; x < geo.comp_stride[cc]; ++x)
                        bytes[(size_t) x] = (uint8_t) (0x90 + i * 7 + q + cc * 3);
                    CHECK(cudaMemcpy(kv.comp_addr(p, cc), bytes.data(), (size_t) geo.comp_stride[cc],
                                     cudaMemcpyHostToDevice) == cudaSuccess,
                          "park fill slot %lld comp %d", (long long) p, cc);
                }
                pages.push_back(p);
            }
            keys.push_back(chain[(size_t) i]);
            hblocks.push_back(hb);
        }
    CHECK((int64_t) pages.size() == L * Q, "chain length %zu", pages.size());

    char* sblk = (char*) std::malloc(256);
    CHECK(sblk != nullptr, "park state block");
    if (!sblk) return;
    std::memset(sblk, 0x7B, 256);
    CHECK(sio.spill_checkpoint(kv, nullptr, pages, keys, L * geo.page_tokens, sblk, 256, false,
                               L * geo.page_tokens, hblocks), "the hybrid spill is accepted");
    sio.drain();
    CHECK(sio.census().pages_spilled_direct_host == Q,
          "the host-backed half filed with no D2H at all: %lld",
          (long long) sio.census().pages_spilled_direct_host);
    CHECK(sio.census().spills_disk >= 1, "the disk tier saw the spill: %lld",
          (long long) sio.census().spills_disk);
    for (PageId p : pages) if (p != kNoPage) kv.release_page(p);

    // The artifacts this fix is about: one page file per QSA layer of the HOST-BACKED page.
    for (int64_t q = 0; q < Q; ++q) {
        const std::string path = sio.page_file_path(chain[0], (int32_t) q);
        std::ifstream f(path, std::ios::binary);
        CHECK(f.good(), "the host-backed page has a disk artifact: %s", path.c_str());
    }
    sio.close();
    CHECK(sio.census().leaks == 0, "the park service closed with zero leaks");

    // Restart: a fresh service on the same park dir, its RAM tier empty by construction.  Everything the
    // manifest names has to come off the disk tier, the host-backed pages included.
    StateIOService sio2;
    StateIOService::Config c2 = c;
    CHECK(sio2.open(geo, c2, err), "reopened service: %s", err.c_str());
    StateIOService::Restore rs;
    CHECK(sio2.lookup_prefix(toks, L * geo.page_tokens, rs), "the hybrid boundary is adoptable after restart");
    CHECK(rs.logical_pages == L && rs.pos_next == L * geo.page_tokens,
          "restart restore plan: pages %lld pos %lld", (long long) rs.logical_pages, (long long) rs.pos_next);
    CHECK(rs.from_disk_pages == L * Q && rs.from_host_pages == 0,
          "every page came off disk: disk %lld host %lld",
          (long long) rs.from_disk_pages, (long long) rs.from_host_pages);
    std::vector<uint8_t> got;
    for (int64_t q = 0; q < Q; ++q) {
        bool from_disk = false;
        got.assign((size_t) packed, 0);
        CHECK(sio2.fetch_packed_page(chain[0], (int32_t) q, got.data(), from_disk),
              "fetch_packed_page finds the host-backed page (layer %lld)", (long long) q);
        CHECK(from_disk, "and it came from the park tier, not RAM (layer %lld)", (long long) q);
        int64_t off = 0;
        bool exact = true;
        for (int cc = 0; cc < kCompCount && exact; ++cc) {
            for (int64_t x = 0; x < geo.comp_stride[cc]; ++x)
                if (got[(size_t) (off + x)] != host_pat(0, cc, x)) { exact = false; break; }
            off += geo.comp_stride[cc];
        }
        CHECK(exact, "the restored host-backed block is byte-exact (layer %lld)", (long long) q);
    }
    sio2.close();
    CHECK(sio2.census().leaks == 0, "the reopened service closed with zero leaks");
    const int64_t kv_leaks = kv.close();
    CHECK(kv_leaks == 0, "kv pool balanced after the park round trip: %lld", (long long) kv_leaks);
    const int64_t pool_leaks = pool.close();
    CHECK(pool_leaks == 0, "vram pool balanced: %lld", (long long) pool_leaks);
#ifdef _WIN32
    { std::error_code ec; std::filesystem::remove_all(std::filesystem::temp_directory_path() / "m9b-park-disk-park", ec); }
#else
    const int post_rm = std::system("rm -rf /tmp/m9b-park-disk-park");
    (void) post_rm;
#endif
    std::printf("[m9b_basin_park] done\n");
}

// §358 (a): Gate 1 arm for the gdn_fast tile plan.  pf_gdn_tile_nb lives in bulk_prefill.cpp and the shipped
// gdn_fast loop calls it per tile, so these CHECKs grade the SHIPPED decision function, not a copy of it.
// The 352 Gate 4 boot error was a 48-row final tile (18,480 = 9*2048 + 48) refused by mm_native_f16.
static void test_pf_gdn_tiling() {
    std::printf("[pf_gdn tiling]\n");
    const int64_t GB = 2048, mn = 64;      // kPfGdnBlock and the default HG_PF_WMMA_MIN
    auto plan = [&](int64_t n, std::vector<int64_t>& t) {
        t.clear();
        int64_t sum = 0;
        for (int64_t base = 0; base < n; ) {
            const int64_t nb = pf_gdn_tile_nb(n, base, GB, mn);
            CHECK(nb >= mn && nb <= GB, "n=%lld base=%lld: tile %lld outside [%lld,%lld]",
                  (long long) n, (long long) base, (long long) nb, (long long) mn, (long long) GB);
            t.push_back(nb); sum += nb; base += nb;
        }
        CHECK(sum == n, "n=%lld: tiles sum %lld", (long long) n, (long long) sum);
    };
    std::vector<int64_t> t;
    plan(2096, t);    // the pre-registered case: 2048+48 traps; balanced it is 1984+112
    CHECK(t.size() == 2 && t[0] == 1984 && t[1] == 112, "n=2096 plan wrong (%zu tiles)", t.size());
    plan(4144, t);    // the pre-registered case: 2048 + 1984 + 112
    CHECK(t.size() == 3 && t[0] == 2048 && t[1] == 1984 && t[2] == 112, "n=4144 plan wrong (%zu tiles)", t.size());
    plan(18480, t);   // the Gate 4 boot-error length: 8x2048 + 1984 + 112, never a 48-row tail
    CHECK(t.size() == 10 && t[8] == 1984 && t[9] == 112, "n=18480 plan wrong (%zu tiles)", t.size());
    for (int64_t n = mn; n <= 8192; ++n) plan(n, t);   // no tile under the floor anywhere in the band
    // 352 R3 stride law: the CONSUMER walk in bulk_prefill.cpp gdn_fast must advance by the tile
    // width nb, not by GB.  The Gate 4 churn failure was exactly that: at n=4144 the shipped walk
    // went 0/2048 then 2048/1984 then jumped base to 4096, SKIPPING rows 4032..4095 and leaving a
    // 48-row tail under mn that mm_native_f16 refuses - surfacing as "GDN input cuBLAS GEMM failed".
    // The plan() cases above grade pf_gdn_tile_nb in isolation; these pin the consumer contract:
    // walking base += nb tiles [0,n) contiguously, every tile within [mn,GB], and the sum is n.
    auto stride_law = [&](int64_t n) {
        int64_t base = 0, sum = 0;
        while (base < n) {
            const int64_t nb = pf_gdn_tile_nb(n, base, GB, mn);
            CHECK(nb >= mn && nb <= GB, "stride n=%lld base=%lld: tile %lld outside [%lld,%lld]",
                  (long long) n, (long long) base, (long long) nb, (long long) mn, (long long) GB);
            sum += nb; base += nb;
        }
        CHECK(sum == n && base == n, "n=%lld: stride walk covers %lld of %lld rows",
              (long long) n, (long long) sum, (long long) n);
    };
    stride_law(4144);    // 18,480 - 14,336: the churn tail chunk, balanced 2048 + 1984 + 112
    stride_law(18480);   // the full Gate 4 prompt length: 8x2048 + 1984 + 112
}

// §355 M2-C: the host expert tier's opt-in law, CPU side.  The default is the shipped posture in every
// field; the parser accepts exactly the three names and refuses everything else (a serve boot that
// silently downgraded `hybrid` to `arena` would run a 40 GiB arena on a board that asked for 24); an
// unloaded ModelCore's census is all zeros with mode=arena, and its pin call is the no-op the serve
// call site relies on.  The VmHWM instrument must read a positive number on every supported host.
static void test_m2c_host_experts() {
    std::printf("[m2c host_experts]\n");
    ModelCore::Config d;
    CHECK(d.host_expert_mode == ModelCore::HostExpertMode::kArena,
          "the default host expert mode is not arena");
    CHECK(d.host_expert_pin_bytes == 0, "the default host expert pin budget is not 0 (what-fits)");
    CHECK(d.host_expert_headroom_bytes == (8ll << 30), "the default host expert headroom is not 8 GiB");
    ModelCore::HostExpertMode m = ModelCore::HostExpertMode::kMmap;
    CHECK(parse_host_expert_mode("arena", m) && m == ModelCore::HostExpertMode::kArena, "\"arena\" did not parse");
    CHECK(parse_host_expert_mode("hybrid", m) && m == ModelCore::HostExpertMode::kHybrid, "\"hybrid\" did not parse");
    CHECK(parse_host_expert_mode("mmap", m) && m == ModelCore::HostExpertMode::kMmap, "\"mmap\" did not parse");
    const char* bad[] = {"", "Arena", "HYBRID", "hyb", "mmaps", "arena ", "0", "1", "hybrid mode"};
    for (const char* s : bad) {
        ModelCore::HostExpertMode t = ModelCore::HostExpertMode::kArena;
        CHECK(!parse_host_expert_mode(s, t), "\"%s\" parsed as a host expert mode", s);
        CHECK(t == ModelCore::HostExpertMode::kArena, "\"%s\" moved the out-param", s);
    }
    CHECK(std::strcmp(host_expert_mode_name(ModelCore::HostExpertMode::kArena), "arena") == 0, "arena's name");
    CHECK(std::strcmp(host_expert_mode_name(ModelCore::HostExpertMode::kHybrid), "hybrid") == 0, "hybrid's name");
    CHECK(std::strcmp(host_expert_mode_name(ModelCore::HostExpertMode::kMmap), "mmap") == 0, "mmap's name");
    ModelCore mc;
    const auto c = mc.host_expert_census();
    CHECK(c.mode == ModelCore::HostExpertMode::kArena, "an unloaded ModelCore's census is not arena");
    CHECK(c.pin_budget_bytes == 0 && c.pinned_bytes == 0 && c.resident_bytes == 0,
          "an unloaded ModelCore's census carries pin bytes");
    CHECK(!c.complement_pinned && !c.gguf_mode, "an unloaded ModelCore reports a complement or gguf_mode");
    CHECK(c.ram_reads == 0 && c.file_reads == 0 && c.file_read_bytes == 0, "an unloaded census carries reads");
    std::string err;
    CHECK(mc.pin_host_expert_tier(err), "pin_host_expert_tier on an unloaded arena core must no-op true");
    CHECK(err.empty(), "the no-op pin left an error string");
    const int64_t rss = process_peak_rss_mib();
    CHECK(rss > 0, "process_peak_rss_mib returned %lld", (long long) rss);
    // §400: the live fields the gate bars bind.  A loaded test process always has anonymous pages.
    const ProcessMemMiB pm = process_mem_mib();
    CHECK(pm.rss_anon > 0, "process_mem_mib rss_anon returned %lld", (long long) pm.rss_anon);
    CHECK(pm.vm_hwm >= pm.rss_anon, "process_mem_mib vm_hwm %lld below rss_anon %lld",
          (long long) pm.vm_hwm, (long long) pm.rss_anon);
    OK("m2c host_experts: default arena/0/8GiB, parser accepts exactly arena|hybrid|mmap and refuses the "
       "rest, unloaded census all-zero with a no-op pin, VmHWM readable");
}

// §358 (b): [paged_kv slot_gen] Gate 1 arm.  The anti-aliasing law: a radix entry names a slot INCARNATION.
// This walks the exact 352 Gate 4 sequence: seal, BARE release (the shipped end_slot bug leaves the key filed
// against a mapped cached slot), alloc_page recycles the slot for another conversation, and every read site
// must then treat the entry as stale.  The fixed end_slot law (release through the radix) is asserted too.
static void test_paged_kv_slot_gen() {
    sync_check("[paged_kv slot_gen]");
    std::printf("[paged_kv slot_gen]\n");
    std::string err;
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    VramPool pool;
    CHECK(pool.open(256 * MiB, 0, err), "open: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 4096, err), "kv open: %s", err.c_str());
    const int64_t P = geo.page_tokens, Q = geo.n_qsa_layers;
    PrefixRadixIndex idx;
    const std::vector<int32_t> toksA = make_tokens(P, 11111);
    const std::vector<int32_t> toksB = make_tokens(P, 22222);

    // Conversation A seals one logical page across every QSA layer.
    std::vector<PageId> heldA;
    for (int64_t l = 0; l < Q; ++l) {
        PageId pa = kv.alloc_page((int) l);
        CHECK(pa != kNoPage, "alloc layer %lld", (long long) l);
        bool dd = false;
        idx.seal_page(kv, (int) l, 0, toksA.data(), pa, dd);
        CHECK(!dd, "first seal of A deduped");
        heldA.push_back(pa);
    }
    const uint64_t genA = kv.slot_gen(heldA[0]);
    CHECK(genA >= 1, "alloc_page did not bump the generation (got %llu)", (unsigned long long) genA);

    // The shipped end_slot bug: bare release_page.  The slot stays mapped+cached and A's key stays filed.
    for (PageId pa : heldA) kv.release_page(pa);
    CHECK(kv.is_mapped(heldA[0]) && kv.refcount(heldA[0]) == 0, "a bare-released slot stays cached and mapped");

    // Conversation B allocates: the recycler hands out exactly A's slots, and the generation moves.
    std::vector<PageId> heldB;
    for (int64_t l = 0; l < Q; ++l) {
        PageId pb = kv.alloc_page((int) l);
        CHECK(pb == heldA[(size_t) l], "layer %lld: the cached slot was not recycled", (long long) l);
        CHECK(kv.slot_gen(pb) == genA + 1, "the recycle did not bump the generation");
        bool dd = false;
        idx.seal_page(kv, (int) l, 0, toksB.data(), pb, dd);
        CHECK(!dd, "B's seal deduped onto A's stale key (the aliasing defect)");
        heldB.push_back(pb);
    }

    // A's filed key must be a MISS everywhere now, never a hit on B's bytes.
    std::vector<PageId> pg; std::vector<uint64_t> kk;
    CHECK(idx.lookup_prefix(kv, toksA, P, pg, kk) == 0, "lookup_prefix still hits A's stale key");
    auto ar = idx.attach_prefix(kv, toksA, P, pg, kk);
    CHECK(ar.pages_hit == 0 && ar.pages_new == Q, "attach_prefix reused A's stale entries (hit %lld)",
          (long long) ar.pages_hit);
    for (PageId pp : pg) kv.release_page(pp);          // unwind the attach's fresh claims

    // prune must drop a gen-stale entry even while the slot stays mapped (a separate key, layer 0 only).
    const std::vector<int32_t> toksC = make_tokens(P, 33333);
    PageId pc = kv.alloc_page(0);
    bool dd2 = false;
    idx.seal_page(kv, 0, 0, toksC.data(), pc, dd2);
    CHECK(!dd2, "first seal of C deduped");
    kv.release_page(pc);                               // bare: key filed, slot cached
    PageId pd = kv.alloc_page(0);                      // the recycler hands the same slot to new content
    CHECK(pd == pc, "the recycler did not hand back the cached slot");
    CHECK(idx.prune(kv) >= 1, "prune kept a gen-stale entry");

    // The FIXED end_slot law: release through the radix erases the key with the last holder.
    const uint64_t keyB = PrefixRadixIndex::seal_key(0, toksB.data(), P);
    for (int64_t l = 0; l < Q; ++l) idx.release(kv, (int) l, keyB, heldB[(size_t) l]);
    std::vector<PageId> pg2; std::vector<uint64_t> kk2;
    CHECK(idx.lookup_prefix(kv, toksB, P, pg2, kk2) == 0, "radix release left B's key filed after the last holder");
    CHECK(kv.census().leaks == 0, "pool census leaks %lld", (long long) kv.census().leaks);
    kv.close();
    pool.close();
    std::printf("[paged_kv slot_gen] done\n");
}

// §472 fix 4: alloc_page must reuse a cached+unmapped slot (slot_state 3, left by basin_spill/evict_cached)
// by mapping its group back with ensure_group_backed instead of advancing next_local_ into virgin groups.
// The 128k solo exhaustion was the arena hitting max_slots_per_layer_ while every slot was still reusable.
static void test_m9s_paged_kv_reuse() {
    sync_check("[m9s paged_kv reuse]");
    std::printf("[m9s paged_kv reuse]\n");
    std::string err;
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    VramPool pool;
    CHECK(pool.open(256 * MiB, 0, err), "open: %s", err.c_str());
    PagedKvPool kv;
    const int64_t max_slots = 16;
    CHECK(kv.open(geo, pool, max_slots, err), "kv open: %s", err.c_str());
    const int64_t Q = geo.n_qsa_layers;

    // Fill every slot of every layer, release them bare (cached+mapped), then evict the cached groups so the
    // slots become cached+unmapped (3) - exactly the spill/evict shape.
    std::vector<PageId> held;
    for (int64_t l = 0; l < Q; ++l)
        for (int64_t i = 0; i < max_slots; ++i) {
            PageId p = kv.alloc_page((int) l);
            CHECK(p != kNoPage, "alloc layer %lld slot %lld", (long long) l, (long long) i);
            if (p != kNoPage) held.push_back(p);
        }
    CHECK((int64_t) held.size() == max_slots * Q, "filled %lld of %lld slots", (long long) held.size(),
          (long long) (max_slots * Q));
    for (PageId p : held) kv.release_page(p);
    CHECK(kv.census().slots_cached_mapped == (int64_t) held.size(), "all cached+mapped before evict (%lld)",
          (long long) kv.census().slots_cached_mapped);
    const int64_t evicted = kv.evict_cached(kv.slots_free_cached());
    CHECK(evicted == (int64_t) held.size(), "evict_cached took %lld of %lld", (long long) evicted,
          (long long) held.size());
    CHECK(kv.census().slots_cached_unmapped == (int64_t) held.size(),
          "all cached+unmapped after evict (%lld)", (long long) kv.census().slots_cached_unmapped);

    // The arena is at max_slots_per_layer_ for every layer, yet every slot must still be allocatable: the
        // state-3 reuse maps the group back and hands the slot out.  Pre-fix this is kNoPage (78,848/130,880).
        std::vector<PageId> l0;
        for (int64_t i = 0; i < max_slots; ++i) {
            PageId p = kv.alloc_page(0);
            CHECK(p != kNoPage, "layer 0 reuse %lld: kNoPage (state-3 reuse failed)", (long long) i);
            if (p != kNoPage) l0.push_back(p);
        }
        CHECK((int64_t) l0.size() == max_slots, "layer 0: %lld of %lld slots reused after the evict",
              (long long) l0.size(), max_slots);
        CHECK(kv.census().slots_live == max_slots, "layer 0 live %lld after reuse (want %lld)",
              (long long) kv.census().slots_live, max_slots);

        // Repeatability: release those 16 bare (cached+mapped) and refill - the recycler must hand back the same
        // slots, never mint a new group past the arena cap.
        for (PageId p : l0) kv.release_page(p);
        std::vector<PageId> l0b;
        for (int64_t i = 0; i < max_slots; ++i) {
            PageId p = kv.alloc_page(0);
            CHECK(p != kNoPage, "layer 0 refill %lld", (long long) i);
            if (p != kNoPage) l0b.push_back(p);
        }
        CHECK((int64_t) l0b.size() == max_slots, "layer 0 refill %lld of %lld", (long long) l0b.size(), max_slots);
        for (int64_t i = 0; i < (int64_t) l0b.size() && i < (int64_t) l0.size(); ++i)
            CHECK(l0b[(size_t) i] == l0[(size_t) i], "the recycler did not hand back slot %lld", (long long) i);
        for (PageId p : l0b) kv.release_page(p);
    // §498 regression (fixes 1+2): evict_cached must move the incarnation with the 2->3 flip, and alloc_page's
    // group remap must promote siblings so a filed key cannot adopt the zeroed bytes.  Seals slot 1, releases
    // both, evicts WITHOUT radix.prune() (the pressure path leaves the filed key behind), then alloc_page(0)
    // remaps+zeroes the group; slot 1 must miss and report cached+mapped, never cached+unmapped.
    {
        VramPool pool2;
        CHECK(pool2.open(256 * MiB, 0, err), "open2: %s", err.c_str());
        PagedKvPool kv2;
        CHECK(kv2.open(geo, pool2, 16, err), "kv2 open: %s", err.c_str());
        PrefixRadixIndex idx2;
        const std::vector<int32_t> toksR = make_tokens(geo.page_tokens, 424242);

        const PageId r0 = kv2.alloc_page(0);
        const PageId r1 = kv2.alloc_page(0);
        CHECK(r0 != kNoPage && r1 != kNoPage && r1 != r0, "alloc slots 0/1 layer 0: %lld/%lld",
              (long long) r0, (long long) r1);
        bool dd = false;
        idx2.seal_page(kv2, 0, 0, toksR.data(), r1, dd);
        CHECK(!dd, "seal slot 1 deduped");
        kv2.release_page(r0);
        kv2.release_page(r1);
        CHECK(kv2.is_mapped(r1) && kv2.slot_gen(r1) == 1, "slot 1 not cached+mapped at gen 1 before evict");
        const int64_t evicted2 = kv2.evict_cached(kv2.slots_free_cached());
        CHECK(evicted2 == 2, "evict_cached took %lld of 2", (long long) evicted2);
        CHECK(kv2.slot_gen(r1) == 2, "evict_cached did not bump slot 1's gen (still %llu)",
              (unsigned long long) kv2.slot_gen(r1));

        // alloc_page pass 1 reuses slot 0, remaps+zeroes the whole group and promotes slot 1 to cached+mapped.
        const PageId r0b = kv2.alloc_page(0);
        CHECK(r0b == r0, "alloc_page(0) did not reuse slot 0: got %lld", (long long) r0b);
        const auto c2 = kv2.census();
        CHECK(c2.slots_live == 1, "remapped group live %lld (want 1)", (long long) c2.slots_live);
        CHECK(c2.slots_cached_mapped == 1, "sibling not promoted: cached_mapped %lld (want 1, slot 1 state 2)",
              (long long) c2.slots_cached_mapped);
        CHECK(c2.slots_cached_unmapped == 0, "sibling still cached+unmapped: %lld (want 0)",
              (long long) c2.slots_cached_unmapped);
        CHECK(c2.leaks == 0, "census leaks %lld", (long long) c2.leaks);

        // The filed key must miss: the eviction gen moved, so attach_prefix cannot adopt the zeroed page.
        std::vector<PageId> ap; std::vector<uint64_t> ak;
        const auto ar = idx2.attach_prefix(kv2, toksR, geo.page_tokens, ap, ak);
        CHECK(ar.pages_hit == 0, "attach_prefix hit the zeroed sibling page (hit %lld, new %lld)",
              (long long) ar.pages_hit, (long long) ar.pages_new);
        for (PageId p : ap) kv2.release_page(p);
        CHECK(kv2.census().leaks == 0, "post-attach leaks %lld", (long long) kv2.census().leaks);
        kv2.close();
        pool2.close();
    }

    CHECK(kv.census().leaks == 0, "pool census leaks %lld", (long long) kv.census().leaks);
    kv.close();
    pool.close();
    std::printf("[m9s paged_kv reuse] done\n");
}

// §472 fixes 1+2 unit blocks: the shipped prefill-chunk default and the 68% auto floor / 75% high-card law.
static void test_m9s_auto_floor() {
    std::printf("[m9s auto_floor]\n");
    using hydragen::v2_auto_admit_min_tier_mib;
    using hydragen::v2_auto_admit_floor;
    using hydragen::v2_default_prefill_chunk;
    const int64_t M = 1ll << 20;
    // fix 1: the omitted-flag default is 7168 rows; an explicit --prefill-chunk still overrides verbatim in
    // the parser (Options::prefill_chunk), so this is only the default the serve boots with.
    CHECK(v2_default_prefill_chunk() == 7168, "default prefill chunk %lld, want 7168",
          (long long) v2_default_prefill_chunk());
    // fix 2: the 12 GB boot (6,394 MiB) lands exactly on the 4,352 MiB floor.
    CHECK(v2_auto_admit_min_tier_mib(6394) == 4352, "6394 -> 4352 (68% = 4347, funds floor), got %lld",
          (long long) v2_auto_admit_min_tier_mib(6394));
    CHECK(v2_auto_admit_min_tier_mib(6314) == 4352, "6314 -> 4352");
    CHECK(v2_auto_admit_min_tier_mib(7680) == 5222, "7680 -> 5222 (68% = 5222), got %lld",
          (long long) v2_auto_admit_min_tier_mib(7680));
    // The law boundary: >7680 keeps 75%.
    CHECK(v2_auto_admit_min_tier_mib(7681) == 5760, "7681 -> 5760 (75%), got %lld",
          (long long) v2_auto_admit_min_tier_mib(7681));
    CHECK(v2_auto_admit_min_tier_mib(8192) == 6144, "8192 -> 6144 (75%), got %lld",
          (long long) v2_auto_admit_min_tier_mib(8192));
    CHECK(v2_auto_admit_min_tier_mib(16299) == 12224, "16299 -> 12224 (75%), got %lld",
          (long long) v2_auto_admit_min_tier_mib(16299));
    // The cap never lands within 512 MiB of the boot figure.
    CHECK(v2_auto_admit_min_tier_mib(7680) <= 7680 - 512, "7680 cap respected");
    CHECK(v2_auto_admit_min_tier_mib(8192) <= 8192 - 512, "8192 cap respected");
    // Precedence: an explicit HG_ADMIT_MIN_TIER_MIB wins verbatim, including 0.
    CHECK(v2_auto_admit_floor(6394, 5800, true) == 5800, "explicit env wins");
    CHECK(v2_auto_admit_floor(6394, 0, true) == 0, "explicit 0 keeps the floor off");
    CHECK(v2_auto_admit_floor(6394, 0, false) == 4352, "unset env calibrates to 4352");
    OK("auto floor: 68%/4352 floor/boot-512 cap <=7680, 75% >7680, env verbatim; default prefill chunk 7168");
}

// §472 fix 3: the restore pre-checks' policy (the 12 GB total predicate and the 512 MiB driver-headroom rule),
// graded without a device.  The live Engine path calls the same helpers in hydragen_v2_serve.cpp.
static void test_m9s_sio_prechecks() {
    std::printf("[m9s sio_prechecks]\n");
    const int64_t M = 1ll << 20;
    CHECK(v2_total_is_12gib((size_t) (12ll << 30)), "12 GiB total is the 12 GB card");
    CHECK(v2_total_is_12gib((size_t) (12ull << 30) + (512ull << 20)), "12.5 GiB total is still the 12 GB card");
    CHECK(!v2_total_is_12gib((size_t) (16ll << 30)), "16 GiB is not the 12 GB card");
    CHECK(!v2_total_is_12gib((size_t) (11ll << 30)), "11 GiB is not the 12 GB card");
    // need = 100 pages * 12 layers * 13,440 B/page = 16,128,000 B (~15.4 MiB); pool free 16 MiB, driver
    // 528 MiB: exactly enough (15 + 512 = 527 <= 528).  One MiB short on either side must refuse.
    const int64_t need = 100 * 12 * 13440;
    CHECK(hydragen::v2_sio_restore_fundable_bytes(need, 16 * M, 528),
          "restore fundable at 528 MiB driver free for a 15.4 MiB need");
    CHECK(!hydragen::v2_sio_restore_fundable_bytes(need, 15 * M, 900),
          "pool short of the need refuses even with driver headroom");
    CHECK(!hydragen::v2_sio_restore_fundable_bytes(need, 16 * M, 526),
          "driver 526 MiB leaves less than 512 after the 15 MiB mapping");
    CHECK(!hydragen::v2_sio_restore_fundable_bytes(need, 16 * M, 527),
              "driver 527 MiB leaves 511 after the 16 MiB (ceil) mapping");
        CHECK(hydragen::v2_sio_restore_fundable_bytes(need, 16 * M, 528),
              "driver 528 MiB leaves exactly 512 after the 16 MiB mapping");

    // M9-B fix 4: the HYBRID restore's pricing.  The shipped line above asks the pool to already hold the
    // whole need, and on a 12 GB serve boot the pool never does: `VramPool::open` mints nothing (free_chunks
    // == 0 until the first take), and `end_slot` / `basin_spill` both finish with `release_free()`, which
    // returns parked chunks to the DRIVER.  So the hybrid branch priced itself out of existence on exactly
    // the boots it exists for - measured live as `restored_host_arena 0` / `disk_read_mib 0.0` on a fresh
    // `--park` boot.  The law it replaces is the one the bulk pass already pays: price the DEFICIT after the
    // KV pool's own refcount-0 cache, ask the pool's budget gate, and require the driver to hold the deficit
    // plus 512 MiB of headroom, with the expert tier's elastic tail (down to HG_ADMIT_MIN_TIER_MIB) as the
    // only source of new headroom.
    //
    // hydragen_serve.cpp is its own executable (cmake/hydragen_v2.cmake:71) and is NOT on this binary's link
    // line, so the arm transcribes the serve-side expression verbatim and pins the numbers the live path
    // computes.  A drift here and a drift there are caught by the live L3b gate, which asserts
    // `restored_host_arena > 0` and `restores_disk > 0` on a fresh boot.
    struct Fund { int64_t kv_cached, pool_need, need_chunks, deficit, target_free; };
    auto hybrid_fund = [&](int64_t need_bytes, int64_t kv_cached_bytes, int64_t pool_free_bytes,
                           int64_t chunk_bytes) {
        Fund f;
        f.kv_cached = kv_cached_bytes;
        f.pool_need = std::max<int64_t>(0, need_bytes - kv_cached_bytes);
        f.need_chunks = chunk_bytes > 0 ? (f.pool_need + chunk_bytes - 1) / chunk_bytes : 0;
        f.deficit = std::max<int64_t>(0, f.pool_need - pool_free_bytes);
        f.target_free = (512ll << 20) + f.deficit;
        return f;
    };
    auto hybrid_funded = [&](const Fund& f, int64_t driver_free_mib) {
        return driver_free_mib >= ((f.deficit + M - 1) / M) + 512;
    };
    // (a) the fresh-boot shape the live rig measured: nothing parked, nothing cached, 15.4 MiB to map, 2 MiB
    //     chunks.  The shipped law refuses; the hybrid law funds it at the ~815 MiB a fresh 3060 Ti/3080 Ti
    //     boot actually has, and needs no tier shrink at all.
    const Fund fresh = hybrid_fund(need, 0, 0, 2 * M);
    CHECK(!hydragen::v2_sio_restore_fundable_bytes(need, 0, 900),
          "the shipped law refuses a lazy pool that has not minted anything yet");
    CHECK(fresh.need_chunks == 8, "15.4 MiB of need is 8 whole 2 MiB chunks, got %lld",
          (long long) fresh.need_chunks);
    CHECK(fresh.deficit == need, "with nothing parked the deficit IS the need");
    CHECK(fresh.target_free == (512 * M) + need, "target free is the deficit plus the 512 MiB headroom");
    CHECK(hybrid_funded(fresh, 815), "a fresh boot's ~815 MiB free funds the hybrid restore");
    CHECK(!hybrid_funded(fresh, 527), "527 MiB free leaves less than 512 after the ceil'd deficit");
    CHECK(hybrid_funded(fresh, 528), "528 MiB free leaves exactly 512 after the 16 MiB deficit");
    // (b) the same-boot shape: end_slot left refcount-0 pages mapped in the KV pool.  Those are free to the
    //     restore, so they come off the need BEFORE the pool is asked for anything.
    const Fund cached = hybrid_fund(need, 16 * M, 0, 2 * M);
    CHECK(cached.pool_need == 0 && cached.need_chunks == 0 && cached.deficit == 0,
          "a KV cache that already covers the need asks the pool for nothing (need %lld chunks %lld deficit "
          "%lld)", (long long) cached.pool_need, (long long) cached.need_chunks,
          (long long) cached.deficit);
    CHECK(cached.target_free == 512 * M, "and the only line left to clear is the 512 MiB headroom");
    CHECK(hybrid_funded(cached, 512) && !hybrid_funded(cached, 511), "512 in, 511 out");
    // (c) a partially parked pool buys part of it; only the remainder is bought from the driver.
    const Fund part = hybrid_fund(need, 0, 8 * M, 2 * M);
    CHECK(part.deficit == need - 8 * M, "8 MiB parked leaves a 7.4 MiB deficit, got %lld",
          (long long) part.deficit);
    CHECK(hybrid_funded(part, 520) && !hybrid_funded(part, 519), "the deficit moves the line by whole MiB");
    // (d) the elastic-tier reclaim gate: the tier may be shrunk only down to HG_ADMIT_MIN_TIER_MIB, and only
    //     when what that frees actually covers the gap - otherwise the reclaim is skipped and the restore
    //     falls through to a re-prefill rather than thrashing the card.
    // Not `const`: MSVC folds a constant comparison into warning C4127 inside CHECK, and this file's warning
    // set is graded against the base-commit control build, so the arm keeps the values runtime-typed.
    int64_t mapped = 6394ll * M, floor_b = 4352ll * M;
    const int64_t shrinkable = std::max<int64_t>(0, mapped - floor_b);
    CHECK(shrinkable == 2042 * M, "the 6394 MiB tier can give 2042 MiB down to the 4352 MiB floor");
    const Fund big = hybrid_fund(1900 * M, 0, 0, 2 * M);
    CHECK(!hybrid_funded(big, 815), "a 1900 MiB deficit does not fit in 815 MiB free");
    CHECK(815 * M + shrinkable >= big.target_free, "and the tier's tail does cover it, so a reclaim runs");
    const Fund huge = hybrid_fund(2600 * M, 0, 0, 2 * M);
    CHECK(815 * M + shrinkable < huge.target_free,
          "a deficit the whole tier cannot cover skips the reclaim instead of thrashing");
    CHECK(hybrid_fund(need, 0, 0, 0).need_chunks == 0, "a card without VMM chunks asks for zero chunks");
    OK("sio prechecks: 12 GiB predicate, the pool/512 MiB headroom rule, and the fix-4 hybrid deficit law");
    }

    // §446 (M6-Win3): the demand-aware tier-keep table and the --pool-affinity word, both pure functions the
    // shipped serve path actually calls (bulk_prefill.cpp:537 and hydragen_v2_serve.cpp's hook-A Config).
    // No model, no CUDA context, no allocation - the whole decision surface grades here.
    static void test_m6win3_tier_keep_affinity() {
        std::printf("[m6win3 tier_keep+pool_affinity]\n");
    const int64_t mib = 1ll << 20;
    // The 12 GB fleet, unset: the shipped §335-P2B-2 default VERBATIM - ms01's 6,394 MiB tier and the
    // 8,192 MiB boundary both answer 4086 (the Phase B parity invariant).
    CHECK(v2_auto_pf_tier_keep_mib(6394ll * mib, 0, false) == 4086,
          "6394 MiB tier unset -> %lld, want 4086",
          (long long) v2_auto_pf_tier_keep_mib(6394ll * mib, 0, false));
    CHECK(v2_auto_pf_tier_keep_mib(8192ll * mib, 0, false) == 4086, "8192 MiB tier unset -> want 4086");
    // The 24 GB card, unset: the tier's own MiB (16,299 on the RTX 3090), so the §336-B1 borrow line
    // min(xc.bytes() - pf_need_bytes_, keep_ask_mib << 20) lands on xc.bytes() - pf_need_bytes_ and the
    // borrow takes only the pass's footprint instead of the 6,064 slots the fixed 4,086 ask left it take.
    CHECK(v2_auto_pf_tier_keep_mib(16299ll * mib, 0, false) == 16299, "16299 MiB tier unset -> want 16299");
    // An explicit env always wins VERBATIM, on BOTH tiers: 0 (the §325 full release), 1200 (Gate 2
    // pinned parity), 4086 (the shipped ask spelled out).
    const int64_t tiers[] = {6394ll, 16299ll}, vals[] = {0ll, 1200ll, 4086ll};
    for (int64_t t : tiers)
        for (int64_t v : vals)
            CHECK(v2_auto_pf_tier_keep_mib(t * mib, v, true) == v,
                  "env %lld on a %lld MiB tier must win verbatim, got %lld",
                  (long long) v, (long long) t,
                  (long long) v2_auto_pf_tier_keep_mib(t * mib, v, true));
    // parse_pool_affinity: the four accepted words, and a clean false on everything else, `out` untouched.
    strata::kernels::cpu::PoolAffinity pa = strata::kernels::cpu::PoolAffinity::All;
    CHECK(parse_pool_affinity("auto", pa) && pa == strata::kernels::cpu::PoolAffinity::Auto, "'auto'");
    CHECK(parse_pool_affinity("p-cores", pa) && pa == strata::kernels::cpu::PoolAffinity::PCores, "'p-cores'");
    CHECK(parse_pool_affinity("pcores", pa) && pa == strata::kernels::cpu::PoolAffinity::PCores, "'pcores'");
    CHECK(parse_pool_affinity("all", pa) && pa == strata::kernels::cpu::PoolAffinity::All, "'all'");
    pa = strata::kernels::cpu::PoolAffinity::All;
    CHECK(!parse_pool_affinity("e-cores", pa), "'e-cores' must fail clean");
    CHECK(!parse_pool_affinity("", pa), "the empty word must fail clean");
    CHECK(pa == strata::kernels::cpu::PoolAffinity::All, "a failed parse must leave `out` untouched");
    OK("tier-keep auto-sizing table + pool-affinity words: formula, verbatim env, 8192 boundary, clean rejects");
}

// §449 (M6-Win4): the owning pool's worker-count resolution, pure so the suite grades it with no model,
// no CUDA context and no topology call - is_hybrid/affinity are exactly what composition.cpp feeds
// v2_resolve_pool_threads, and the 0 arm is what pool.cpp:793/798 then resolves inside ExpertPool
// (max(1, p_cores - 1) = 7 pure physical P-cores on the 8P+12E i7-14700K).
static void test_m6win4_pool_threads() {
    std::printf("[m6win4 pool_threads]\n");
    using PA = strata::kernels::cpu::PoolAffinity;
    // Hybrid CPU (this bench box), auto posture: 0 = AUTO, the pool sizes itself to the P-cores.
    CHECK(v2_resolve_pool_threads(0, true, PA::Auto) == 0, "(0,hybrid,Auto) -> want 0 (auto)");
    CHECK(v2_resolve_pool_threads(0, true, PA::PCores) == 0, "(0,hybrid,PCores) -> want 0 (auto)");
    // Hybrid CPU but affinity All: the pool's :798 branch is gated on affinity != All, so the default
    // count stands.
    CHECK(v2_resolve_pool_threads(0, true, PA::All) == 11, "(0,hybrid,All) -> want 11");
    // NON-hybrid CPUs (ms01's Ryzen 9 7950X): 11 VERBATIM under every affinity - the posture every
    // certified ms01 stage §331-§358 ran with, unchanged by this stage.
    CHECK(v2_resolve_pool_threads(0, false, PA::Auto) == 11, "(0,non-hybrid,Auto) -> want 11 verbatim");
    CHECK(v2_resolve_pool_threads(0, false, PA::PCores) == 11, "(0,non-hybrid,PCores) -> want 11 verbatim");
    CHECK(v2_resolve_pool_threads(0, false, PA::All) == 11, "(0,non-hybrid,All) -> want 11 verbatim");
    // An explicit count wins VERBATIM on both CPU shapes and every affinity (pool.cpp:793 short-circuit).
    const PA affs[] = {PA::Auto, PA::PCores, PA::All};
    for (PA pa : affs) {
        CHECK(v2_resolve_pool_threads(7, true, pa) == 7, "(7,hybrid) -> want 7 verbatim");
        CHECK(v2_resolve_pool_threads(7, false, pa) == 7, "(7,non-hybrid) -> want 7 verbatim");
    }
    CHECK(v2_resolve_pool_threads(16, false, PA::Auto) == 16, "(16,non-hybrid,Auto) -> want 16 verbatim");
    OK("pool worker-count resolution: hybrid auto -> 0 (pool.cpp:798 sizes 7 P-cores), non-hybrid -> 11 "
       "verbatim, explicit counts verbatim");
}

// v0.2.1 F4a / F5 unit tests:
//  - F4a: v2_auto_prefix_entries scaling under --batch auto vs explicit CLI/env vs fixed --batch N
//  - F5:  HG_V021_PF_STAGE_BASIN default-OFF + bit-exact (0.000e+00) qsa_prompt_attn_batch comparison
//         between unstaged PCIe BasinKV reads and v2_stage_basin_layer_qsa pinned async VRAM staging
//         (including non-contiguous host slot IDs, null pinned buffer fallback, and insufficient-slack fallback).
static void test_v021_f4_f5() {
    std::printf("[v021 f4_f5]\n");
    using hydragen::v2_auto_prefix_entries;
    using hydragen::v2_stage_basin_layer_qsa;

    // ---- F4a: auto prefix-cache-entries scaling
    CHECK(v2_auto_prefix_entries(12, 16, true, false) == 16, "--batch auto T=16 scales 12 -> 16");
    CHECK(v2_auto_prefix_entries(12, 24, true, false) == 24, "--batch auto T=24 scales 12 -> 24");
    CHECK(v2_auto_prefix_entries(12, 8, true, false) == 16, "--batch auto floor is >= 16");
    CHECK(v2_auto_prefix_entries(20, 16, true, false) == 20, "--batch auto preserves higher default");
    CHECK(v2_auto_prefix_entries(12, 16, true, true) == 12, "explicit CLI/env wins verbatim");
    CHECK(v2_auto_prefix_entries(4, 16, true, true) == 4, "explicit 4 wins verbatim");
    CHECK(v2_auto_prefix_entries(12, 16, false, false) == 12, "fixed numeric --batch leaves entries untouched");

    // ---- F5: default-ON env (+ explicit =0 kill-switch) + bit-exact pinned async VRAM staging vs PCIe BasinKV reads
    unsetenv("HG_V021_PF_STAGE_BASIN");
    CHECK(hydragen::hg_v021_pf_stage_basin(), "HG_V021_PF_STAGE_BASIN defaults ON");
    setenv("HG_V021_PF_STAGE_BASIN", "0", 1);
    CHECK(!hydragen::hg_v021_pf_stage_basin(), "HG_V021_PF_STAGE_BASIN=0 turns OFF");
    unsetenv("HG_V021_PF_STAGE_BASIN");
    CHECK(hydragen::hg_v021_pf_stage_basin(), "HG_V021_PF_STAGE_BASIN restored ON after unset");

    std::string err;
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    CHECK(err.empty(), "f5 geometry: %s", err.c_str());
    if (!err.empty()) return;

    const int64_t Q = geo.n_qsa_layers;
    const int64_t NL = 4;                  // 4 logical pages = 256 tokens (pages 0,2 spilled non-contiguously; 1,3 in VRAM)
    const int qsa_i = 0;
    const strata::kernels::QsaShapes sh = strata::kernels::qsa_real_shapes();
    const int64_t gpp = geo.page_tokens / sh.page_size;   // 64 / 4 = 16 granules per logical page
    const int64_t n_granules = NL * gpp;                  // 64 granules

    VramPool pool;
    CHECK(pool.open(64ll << 20, 0, err), "f5 vram pool: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 1024, err), "f5 kv pool: %s", err.c_str());
    BasinKvHostArena basin;
    CHECK(basin.open(geo, 16 * geo.page_bytes * Q, err, true), "f5 basin open: %s", err.c_str());

    // Allocate 4 logical pages in VRAM and fill layer qsa_i with deterministic non-zero INT8 K/V and FP16 scales.
    std::vector<PageId> pages((size_t) NL * (size_t) Q, kNoPage);
    std::vector<int32_t> host_slots((size_t) NL, -1);
    std::mt19937 rng(0x2021F5u);
    for (int64_t i = 0; i < NL; ++i) {
        const PageId p = kv.alloc_page(qsa_i);
        CHECK(p != kNoPage, "f5 alloc page %lld", (long long) i);
        pages[(size_t) i * (size_t) Q + (size_t) qsa_i] = p;
        // Fill K and V with deterministic int8 in [-60, 60]
        for (int comp : {kCompK, kCompV}) {
            std::vector<int8_t> buf((size_t) geo.comp_stride[comp]);
            for (size_t j = 0; j < buf.size(); ++j)
                buf[j] = (int8_t) ((int) (rng() % 121) - 60);
            CHECK(cudaMemcpy(kv.comp_addr(p, comp), buf.data(), buf.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                  "f5 fill kv comp");
        }
        // Fill KS and VS with valid positive FP16 scales (0x3800 = 0.5, 0x3400 = 0.25)
        for (int comp : {kCompKS, kCompVS}) {
            std::vector<uint16_t> sbuf((size_t) geo.comp_stride[comp] / 2);
            for (size_t j = 0; j < sbuf.size(); ++j)
                sbuf[j] = (j & 1) ? 0x3800u : 0x3400u;
            CHECK(cudaMemcpy(kv.comp_addr(p, comp), sbuf.data(), sbuf.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess,
                  "f5 fill scale comp");
        }
    }

    // Spill logical pages 0 and 2 into non-contiguous BasinKV slots (allocate dummy slot in between to force a gap!).
    const long long h0 = basin.alloc();
    const long long h_gap = basin.alloc();
    const long long h2 = basin.alloc();
    CHECK(h0 >= 0 && h_gap >= 0 && h2 > h0 + 1, "f5 non-contiguous host slots (%lld, %lld, %lld)", h0, h_gap, h2);
    CHECK(basin.copy_page_from_kv(kv, &pages[0], h0, nullptr, err), "f5 spill page 0: %s", err.c_str());
    CHECK(basin.copy_page_from_kv(kv, &pages[2 * Q], h2, nullptr, err), "f5 spill page 2: %s", err.c_str());
    kv.release_page(pages[0]); pages[0] = kNoPage; host_slots[0] = (int32_t) h0;
    kv.release_page(pages[2 * Q]); pages[2 * Q] = kNoPage; host_slots[2] = (int32_t) h2;

    // Build original granule page table (matching update_pages_basin).
    std::vector<int32_t> gt_orig((size_t) n_granules, -1);
    for (int64_t i = 0; i < NL; ++i) {
        const int32_t h = host_slots[(size_t) i];
        if (h >= 0) {
            for (int64_t g = 0; g < gpp; ++g)
                gt_orig[(size_t) i * (size_t) gpp + (size_t) g] = -((h * (int32_t) gpp + (int32_t) g) + 2);
        } else {
            const int32_t slot = (int32_t) kv.slot_local(pages[(size_t) i * (size_t) Q + (size_t) qsa_i]);
            for (int64_t g = 0; g < gpp; ++g)
                gt_orig[(size_t) i * (size_t) gpp + (size_t) g] = slot * (int32_t) gpp + (int32_t) g;
        }
    }

    // Device fixtures for qsa_prompt_attn_batch: 4 queries attending over all 256 cells (mix of spilled & VRAM pages).
    const int n_q = 4;
    const int cap = (int) (NL * geo.page_tokens);   // 256 cells
    const size_t q_floats = (size_t) n_q * (size_t) sh.n_head * (size_t) sh.head_dim;
    std::vector<float> h_q(q_floats);
    for (size_t i = 0; i < q_floats; ++i)
        h_q[i] = ((float) ((int) (rng() % 2001) - 1000)) * 0.001f;
    std::vector<int32_t> h_ids((size_t) n_q * (size_t) cap);
    std::vector<int32_t> h_steps((size_t) n_q * (size_t) strata::kernels::kStepCount, 0);
    for (int qi = 0; qi < n_q; ++qi) {
        for (int c = 0; c < cap; ++c) h_ids[(size_t) qi * (size_t) cap + (size_t) c] = c;
        h_steps[(size_t) qi * strata::kernels::kStepCount + strata::kernels::kStepPos] = cap - 1;
        h_steps[(size_t) qi * strata::kernels::kStepCount + strata::kernels::kStepNKv] = cap;
        h_steps[(size_t) qi * strata::kernels::kStepCount + strata::kernels::kStepWidth] = cap;
    }

    float *d_q = nullptr, *d_out_ref = nullptr, *d_out_stg = nullptr;
    int32_t *d_ids = nullptr, *d_steps = nullptr, *d_pt_orig = nullptr;
    uint8_t* d_slack = nullptr;
    const int64_t slack_bytes = 2ll << 20;
    CHECK(cudaMalloc(&d_q, q_floats * sizeof(float)) == cudaSuccess, "f5 d_q");
    CHECK(cudaMalloc(&d_out_ref, q_floats * sizeof(float)) == cudaSuccess, "f5 d_out_ref");
    CHECK(cudaMalloc(&d_out_stg, q_floats * sizeof(float)) == cudaSuccess, "f5 d_out_stg");
    CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)) == cudaSuccess, "f5 d_ids");
    CHECK(cudaMalloc(&d_steps, h_steps.size() * sizeof(int32_t)) == cudaSuccess, "f5 d_steps");
    CHECK(cudaMalloc(&d_pt_orig, gt_orig.size() * sizeof(int32_t)) == cudaSuccess, "f5 d_pt_orig");
    CHECK(cudaMalloc(&d_slack, (size_t) slack_bytes) == cudaSuccess, "f5 d_slack");
    CHECK(cudaMemcpy(d_q, h_q.data(), q_floats * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "f5 copy q");
    CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "f5 copy ids");
    CHECK(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "f5 copy steps");
    CHECK(cudaMemcpy(d_pt_orig, gt_orig.data(), gt_orig.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "f5 copy pt");

    strata::kernels::QsaAttnPools ref_pools{};
    ref_pools.k_q = (const int8_t*) kv.arena_base(qsa_i, kCompK);
    ref_pools.v_q = (const int8_t*) kv.arena_base(qsa_i, kCompV);
    ref_pools.k_scale = (const uint16_t*) kv.arena_base(qsa_i, kCompKS);
    ref_pools.v_scale = (const uint16_t*) kv.arena_base(qsa_i, kCompVS);
    ref_pools.page_table = d_pt_orig;
    ref_pools.host_k_q = basin.dev_k_q(qsa_i);
    ref_pools.host_v_q = basin.dev_v_q(qsa_i);
    ref_pools.host_k_scale = basin.dev_k_scale(qsa_i);
    ref_pools.host_v_scale = basin.dev_v_scale(qsa_i);

    int32_t* h_pt_pin = nullptr;
    CHECK(cudaHostAlloc((void**) &h_pt_pin, (size_t) n_granules * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess,
          "f5 pinned pt host");

    // (a) Graceful fallback when pinned buffer is null or slack_bytes is too small: leaves pools unchanged.
    strata::kernels::QsaAttnPools fb_pools = ref_pools;
    CHECK(!v2_stage_basin_layer_qsa(basin, kv, qsa_i, Q, pages, host_slots, n_granules, sh.page_size,
                                    d_slack, slack_bytes, nullptr, 0, nullptr, fb_pools),
          "f5 null pinned pt buffer falls back cleanly");
    CHECK(fb_pools.host_k_q == ref_pools.host_k_q && fb_pools.page_table == ref_pools.page_table,
          "f5 null pinned fallback leaves pools untouched");
    CHECK(!v2_stage_basin_layer_qsa(basin, kv, qsa_i, Q, pages, host_slots, n_granules, sh.page_size,
                                    d_slack, 1024, h_pt_pin, n_granules, nullptr, fb_pools),
          "f5 insufficient slack falls back cleanly");
    CHECK(fb_pools.host_k_q == ref_pools.host_k_q && fb_pools.page_table == ref_pools.page_table,
          "f5 slack fallback leaves pools untouched");

    // (b) Stage into VRAM slack using pinned host pt slice and run qsa_prompt_attn_batch on both ref (PCIe) and staged (VRAM).
    strata::kernels::QsaAttnPools stg_pools = ref_pools;
    CHECK(v2_stage_basin_layer_qsa(basin, kv, qsa_i, Q, pages, host_slots, n_granules, sh.page_size,
                                   d_slack, slack_bytes, h_pt_pin, n_granules, nullptr, stg_pools),
          "f5 stage succeeds inside 2 MiB slack");
    CHECK(stg_pools.host_k_q != ref_pools.host_k_q && stg_pools.page_table != ref_pools.page_table,
          "f5 staged pools point into VRAM slack");

    CHECK(strata::kernels::qsa_prompt_attn_batch(d_q, ref_pools, d_ids, d_steps, cap, sh, d_out_ref, n_q, nullptr),
          "f5 ref qsa_prompt_attn_batch launch");
    CHECK(strata::kernels::qsa_prompt_attn_batch(d_q, stg_pools, d_ids, d_steps, cap, sh, d_out_stg, n_q, nullptr),
          "f5 staged qsa_prompt_attn_batch launch");
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "f5 cudaDeviceSynchronize");

    std::vector<float> h_ref(q_floats), h_stg(q_floats);
    CHECK(cudaMemcpy(h_ref.data(), d_out_ref, q_floats * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "f5 read ref");
    CHECK(cudaMemcpy(h_stg.data(), d_out_stg, q_floats * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "f5 read stg");
    float max_abs = 0.0f;
    int bit_diffs = 0;
    for (size_t i = 0; i < q_floats; ++i) {
        const float d = std::fabs(h_ref[i] - h_stg[i]);
        if (d > max_abs) max_abs = d;
        if (std::memcmp(&h_ref[i], &h_stg[i], sizeof(float)) != 0) ++bit_diffs;
    }
    CHECK(max_abs == 0.0f && bit_diffs == 0,
          "f5 staged vs PCIe attention must be bit-exact (max_abs=%.6e bit_diffs=%d)", max_abs, bit_diffs);

    cudaFreeHost(h_pt_pin);
    cudaFree(d_q); cudaFree(d_out_ref); cudaFree(d_out_stg);
    cudaFree(d_ids); cudaFree(d_steps); cudaFree(d_pt_orig); cudaFree(d_slack);
    basin.release(h0); basin.release(h_gap); basin.release(h2);
    for (PageId p : pages) if (p != kNoPage) kv.release_page(p);
    CHECK(basin.close() == 0, "f5 basin leaks == 0");
    CHECK(kv.close() == 0, "f5 kv leaks == 0");
    CHECK(pool.close() == 0, "f5 pool leaks == 0");
    OK("v0.2.1 F4a/F5 unit checks passed (F5 pinned async staged vs PCIe bit-exact 0.000e+00)");
}

// ---------------------------------------------------------------- §364 M10-A: [m10 arch_adapter]
//
// Pure CPU: the adapter classes are host-side data arithmetic (zero CUDA, zero pool), so this unit grades the
// shipped adapter TUs linked into hydragen_v2_core.  The reference byte formulas below are transcribed
// VERBATIM from paged_kv.cpp:29-48 (KvPageGeometry::for_model) and paged_kv.cpp:472-490
// (StreamStateBytes::for_model) - the same transcription the zero-CUDA probe grades
// (docs/reports/report-m10-scaffold.md section 2).  KvPageGeometry::for_model itself is not called: its
// granularity query reaches the CUDA driver (vram_pool.cpp:12), which the zero-GPU law keeps untouched.

/// The reference KV page: paged_kv.cpp:29-48 arithmetic, verbatim (the 2 MiB driver checks at :49-77 are
/// graded separately by vmm_2mib_aligned against the constant chunk).
static KvPageSpec m10_ref_kv(const ModelGeometry& g, int64_t page_tokens) {
    KvPageSpec s;
    s.native_granule = g.idx_block > 0 ? g.idx_block : 4;                 // :31
    if (page_tokens <= 0) page_tokens = 64;                               // :32
    s.page_tokens = page_tokens;                                          // :40
    s.n_kv_layers = g.n_layers / g.qsa_interval;                          // :42
    s.has_indexer = g.has_indexer();
    const int64_t kv_cells = g.n_head_kv * g.head_dim;                    // :43
    s.kv_codes_bytes = page_tokens * kv_cells * 2;                        // :44
    s.kv_scale_bytes = page_tokens * (kv_cells * 2 / 64) * 2;             // :45
    const int64_t idx_cells = g.idx_key_dim;                              // :46
    s.idx_key_bytes = (page_tokens / s.native_granule) * idx_cells * 2;   // :47
    s.page_bytes = s.kv_codes_bytes + s.kv_scale_bytes + s.idx_key_bytes; // :48
    return s;
}

/// The reference stream state: paged_kv.cpp:472-490 arithmetic, verbatim.
static StreamStateSpec m10_ref_state(const ModelGeometry& g, bool gdn_bf16) {
    StreamStateSpec b;
    b.n_gdn_layers = g.n_layers - g.n_layers / g.qsa_interval;            // :474
    const int64_t state_floats = g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;   // :475
    const int64_t conv_floats = g.ssm_conv_channels * (g.ssm_d_conv - 1);               // :476
    const int64_t esz = gdn_bf16 ? 2 : 4;                                 // :480
    b.gdn_bf16 = gdn_bf16;
    b.state_bytes = b.n_gdn_layers * state_floats * esz;                  // :482
    b.conv_bytes = b.n_gdn_layers * conv_floats * 4;                      // :483
    b.gdn_bytes = b.state_bytes + b.conv_bytes;                           // :484
    const int64_t ple_rows = 128;                                         // :486
    b.ple_bytes = ple_rows * (g.hc > 0 ? g.hc : 4) * g.n_embd * 4;        // :487
    b.total_bytes = b.gdn_bytes + b.ple_bytes;                            // :488
    return b;
}

static void test_m10_arch_adapter() {
    std::printf("[m10 arch_adapter]\n");
    std::string err;

    // (a) Qwen3.8-Flash-Next (kCompiledGeometry = ModelGeometry defaults): adapter == reference byte-for-byte.
    const ModelGeometry gfn{};
    Qwen4ExpAdapter q4;
    RuntimeGeometry rg;
    CHECK(q4.derive_geometry(gfn, rg, err), "qwen4exp derive_geometry refused a Flash-Next geometry: %s",
          err.c_str());
    CHECK(rg.n_layers == 48 && rg.n_kv_layers == 12 && rg.n_gdn_layers == 36,
          "Flash-Next layer split 48/12/36, got %lld/%lld/%lld", (long long) rg.n_layers,
          (long long) rg.n_kv_layers, (long long) rg.n_gdn_layers);
    CHECK(rg.layer_attn.size() == 48 && rg.layer_attn_kind(0) == LayerAttnKind::kGdn &&
          rg.layer_attn_kind(3) == LayerAttnKind::kQsa && rg.layer_attn_kind(47) == LayerAttnKind::kQsa,
          "layer_attn must mark 3:1 (layer 3, 7, ... 47 QSA)");
    CHECK(rg.has_hc && rg.has_ple && rg.has_indexer && rg.residual_kind == ResidualKind::kHyperConnPle,
          "Flash-Next residual/indexer flags");
    // The lossless round-trip (report section 2.1 fidelity fields).
    const ModelGeometry back = rg.to_model_geometry();
    CHECK(back.n_embd == gfn.n_embd && back.n_layers == gfn.n_layers && back.qsa_interval == gfn.qsa_interval &&
          back.n_vocab == gfn.n_vocab && back.rms_eps == gfn.rms_eps &&
          back.ssm_state_size == gfn.ssm_state_size && back.ssm_k_heads == gfn.ssm_k_heads &&
          back.ssm_v_heads == gfn.ssm_v_heads && back.ssm_d_conv == gfn.ssm_d_conv &&
          back.ssm_conv_channels == gfn.ssm_conv_channels && back.ssm_value_dim == gfn.ssm_value_dim &&
          back.n_head == gfn.n_head && back.n_head_kv == gfn.n_head_kv && back.head_dim == gfn.head_dim &&
          back.n_rot == gfn.n_rot && back.idx_q_heads == gfn.idx_q_heads && back.idx_key_dim == gfn.idx_key_dim &&
          back.idx_block == gfn.idx_block && back.idx_top_k == gfn.idx_top_k && back.hc == gfn.hc &&
          back.hc_lr == gfn.hc_lr && back.n_expert == gfn.n_expert && back.n_expert_used == gfn.n_expert_used &&
          back.n_ff == gfn.n_ff && back.n_ff_shexp == gfn.n_ff_shexp && back.family == gfn.family &&
          back.n_mtp_layers == gfn.n_mtp_layers,
          "RuntimeGeometry round-trip lost a ModelGeometry field");

    for (const int64_t page : {64LL, 128LL, 32LL}) {
        const KvPageSpec got = q4.kv_page_spec(rg, page, err);
        const KvPageSpec ref = m10_ref_kv(gfn, page);
        CHECK(err.empty() && got.native_granule == ref.native_granule && got.page_tokens == ref.page_tokens &&
              got.n_kv_layers == ref.n_kv_layers && got.kv_codes_bytes == ref.kv_codes_bytes &&
              got.kv_scale_bytes == ref.kv_scale_bytes && got.idx_key_bytes == ref.idx_key_bytes &&
              got.page_bytes == ref.page_bytes,
              "qwen4exp kv_page_spec(page=%lld) != KvPageGeometry::for_model arithmetic: %s", (long long) page,
              err.c_str());
        CHECK(got.bytes_per_token_all_layers() == ref.n_kv_layers * ref.page_bytes / ref.page_tokens,
              "bytes_per_token_all_layers(page=%lld) mismatch", (long long) page);
    }
    {   // The §456 gate numbers for the shipped page (report section 2.2).
        const KvPageSpec s = q4.kv_page_spec(rg, 64, err);
        CHECK(s.kv_codes_bytes == 65536 && s.kv_scale_bytes == 2048 && s.idx_key_bytes == 4096 &&
              s.page_bytes == 71680 && s.bytes_per_token_all_layers() == 13440,
              "Flash-Next page: want 65,536/2,048/4,096/71,680 B and 13,440 B/token, got %lld/%lld/%lld/%lld "
              "and %lld", (long long) s.kv_codes_bytes, (long long) s.kv_scale_bytes, (long long) s.idx_key_bytes,
              (long long) s.page_bytes, (long long) s.bytes_per_token_all_layers());
        CHECK(s.vmm_2mib_aligned(), "Flash-Next page must satisfy the 2 MiB stride law (paged_kv.cpp:57-77)");
    }
    for (const bool bf16 : {true, false}) {
        const StreamStateSpec got = q4.stream_state_spec(rg, bf16);
        const StreamStateSpec ref = m10_ref_state(gfn, bf16);
        CHECK(got.n_gdn_layers == ref.n_gdn_layers && got.state_bytes == ref.state_bytes &&
              got.conv_bytes == ref.conv_bytes && got.gdn_bytes == ref.gdn_bytes && got.ple_bytes == ref.ple_bytes &&
              got.total_bytes == ref.total_bytes && got.gdn_bf16 == bf16,
              "qwen4exp stream_state_spec(bf16=%d) != StreamStateBytes::for_model arithmetic", (int) bf16);
    }
    {   // The §456 gate numbers for the BF16 default (report section 2.3; paged_kv.hpp:216 "63.2 MiB").
        const StreamStateSpec s = q4.stream_state_spec(rg, true);
        CHECK(s.state_bytes == 56623104 && s.conv_bytes == 4423680 && s.gdn_bytes == 61046784 &&
              s.ple_bytes == 5242880 && s.total_bytes == 66289664,
              "Flash-Next BF16 stream state: want 56,623,104/4,423,680/61,046,784/5,242,880/66,289,664 B, got "
              "%lld/%lld/%lld/%lld/%lld", (long long) s.state_bytes, (long long) s.conv_bytes,
              (long long) s.gdn_bytes, (long long) s.ple_bytes, (long long) s.total_bytes);
        CHECK(s.has_recurrent_state(), "Flash-Next has GDN + PLE state");
    }
    {   // Error paths mirror paged_kv.cpp:33-39 (page not a whole multiple of the granule).
        std::string e2;
        q4.kv_page_spec(rg, 66, e2);
        CHECK(!e2.empty(), "page 66 (not a multiple of granule 4) must be refused");
    }
    OK("Flash-Next: kv_page_spec == KvPageGeometry::for_model and stream_state_spec == "
       "StreamStateBytes::for_model byte-for-byte (pages 32/64/128, bf16+fp32); round-trip lossless");

    // (b) Qwen4-35B-A3B on the SAME adapter instance (M10-B same-size proof): the repo's 35B-A3B-class shape
    // (geometries/q4_lite.hpp: 40 layers = 30 GDN + 10 QSA, n_embd 2048, 16:2 heads, 32 GDN value heads,
    // 256 experts top-8, ff 512).  No recompile, no second class.
    ModelGeometry g35{};
    g35.n_embd = 2048; g35.n_layers = 40; g35.n_head = 16; g35.n_head_kv = 2;
    g35.ssm_v_heads = 32; g35.ssm_conv_channels = 2 * g35.ssm_state_size * g35.ssm_k_heads + g35.ssm_state_size * g35.ssm_v_heads;
    g35.ssm_value_dim = g35.ssm_state_size * g35.ssm_v_heads;
    g35.hc_lr = 256; g35.n_expert = 256; g35.n_expert_used = 8; g35.n_ff = 512; g35.n_ff_shexp = 512;
    RuntimeGeometry rg35;
    CHECK(q4.derive_geometry(g35, rg35, err), "qwen4exp refused the 35B-A3B shape: %s", err.c_str());
    CHECK(rg35.n_layers == 40 && rg35.n_kv_layers == 10 && rg35.n_gdn_layers == 30,
          "35B-A3B layer split 40/10/30, got %lld/%lld/%lld", (long long) rg35.n_layers,
          (long long) rg35.n_kv_layers, (long long) rg35.n_gdn_layers);
    {
        const KvPageSpec got = q4.kv_page_spec(rg35, 64, err);
        const KvPageSpec ref = m10_ref_kv(g35, 64);
        CHECK(err.empty() && got.page_bytes == ref.page_bytes && got.page_bytes == 71680 &&
              got.n_kv_layers == 10 && got.bytes_per_token_all_layers() == 11200 && got.vmm_2mib_aligned(),
              "35B-A3B page: want 71,680 B/page over 10 layers (11,200 B/token), got %lld over %lld (%s)",
              (long long) got.page_bytes, (long long) got.n_kv_layers, err.c_str());
        const StreamStateSpec got2 = q4.stream_state_spec(rg35, true);
        const StreamStateSpec ref2 = m10_ref_state(g35, true);
        CHECK(got2.total_bytes == ref2.total_bytes && got2.total_bytes == 38600704,
              "35B-A3B BF16 stream state: want 38,600,704 B, got %lld", (long long) got2.total_bytes);
    }
    OK("Qwen4-35B-A3B (40 = 30 + 10) derives cleanly on the same compiled Qwen4ExpAdapter");

    // (c) Qwen35MoeAdapter: Qwen3.6-35B-A3B (pre-norm, dense GQA, GDN) + a pure-attention MoE.
    Qwen35MoeAdapter q35;
    ModelGeometry g36{};   // representative shape (report section 2.5): 40 layers at interval 4, hc/idx forced
                           // to 0 by family_layout.hpp:65-66, Flash-Next's ssm/head widths (model_family.hpp:4)
    g36.family = strata::ModelFamily::Qwen35Moe;
    g36.n_layers = 40; g36.n_embd = 2048; g36.n_head = 16; g36.n_head_kv = 2;
    g36.hc = 0; g36.hc_lr = 0; g36.idx_q_heads = 0; g36.idx_key_dim = 0;
    g36.n_expert = 256; g36.n_expert_used = 8; g36.n_ff = 512; g36.n_ff_shexp = 512;
    RuntimeGeometry rg36;
    CHECK(q35.derive_geometry(g36, rg36, err), "qwen35moe refused the 3.6-35B-A3B shape: %s", err.c_str());
    CHECK(!rg36.has_indexer && !rg36.has_hc && !rg36.has_ple && rg36.residual_kind == ResidualKind::kPreNorm,
          "qwen35moe must be pre-norm, no HC/PLE, no indexer");
    CHECK(rg36.layer_attn_kind(3) == LayerAttnKind::kGqa && rg36.layer_attn_kind(0) == LayerAttnKind::kGdn,
          "qwen35moe full-attention layers are dense GQA (kGqa), not QSA");
    {
        const KvPageSpec s = q35.kv_page_spec(rg36, 64, err);
        CHECK(err.empty() && s.has_indexer == false && s.idx_key_bytes == 0 && s.page_bytes == 67584 &&
              s.n_kv_layers == 10 && s.bytes_per_token_all_layers() == 10560 && s.vmm_2mib_aligned(),
              "3.6-35B-A3B page: want idx 0 / 67,584 B / 10 layers / 10,560 B/token, got idx %lld / %lld B / "
              "%lld layers (%s)", (long long) s.idx_key_bytes, (long long) s.page_bytes,
              (long long) s.n_kv_layers, err.c_str());
        const StreamStateSpec st = q35.stream_state_spec(rg36, true);
        CHECK(st.ple_bytes == 0 && st.n_gdn_layers == 30 && st.total_bytes == 50872320 &&
              st.has_recurrent_state(),
              "3.6-35B-A3B state: want ple 0 / 30 GDN / 50,872,320 B, got ple %lld / %lld GDN / %lld B",
              (long long) st.ple_bytes, (long long) st.n_gdn_layers, (long long) st.total_bytes);
    }
    {   // Pure-attention MoE: qsa_interval 1 -> no GDN, no PLE -> total_bytes == 0 (§456).
        ModelGeometry gpa{};
        gpa.family = strata::ModelFamily::Qwen35Moe;
        gpa.n_layers = 32; gpa.qsa_interval = 1; gpa.n_embd = 2048; gpa.n_head = 16; gpa.n_head_kv = 2;
        gpa.hc = 0; gpa.hc_lr = 0; gpa.idx_q_heads = 0; gpa.idx_key_dim = 0;
        RuntimeGeometry rgpa;
        CHECK(q35.derive_geometry(gpa, rgpa, err), "qwen35moe refused the pure-attention shape: %s", err.c_str());
        CHECK(rgpa.n_gdn_layers == 0 && rgpa.n_kv_layers == 32, "pure-attention split 0 GDN / 32 KV layers");
        const StreamStateSpec st = q35.stream_state_spec(rgpa, true);
        CHECK(st.total_bytes == 0 && !st.has_recurrent_state(),
              "pure-attention MoE stream state must be 0 B, got %lld", (long long) st.total_bytes);
        const KvPageSpec s = q35.kv_page_spec(rgpa, 64, err);
        CHECK(err.empty() && s.n_kv_layers == 32 && s.idx_key_bytes == 0, "pure-attention page over 32 layers");
    }
    {   // required_dense_tensors: the shipped names, and the family rules (no indexer.* / no hc_* for
        // qwen35moe; indexer.* present for qwen4exp QSA; routed ffn_*_exps never listed).
        const std::vector<std::string> q4gdn = q4.required_dense_tensors(rg, 0);
        const std::vector<std::string> q4qsa = q4.required_dense_tensors(rg, 3);
        CHECK(q4gdn.size() == 22 && q4qsa.size() == 23,
              "qwen4exp dense counts: want 22 (GDN) / 23 (QSA), got %zu / %zu", q4gdn.size(), q4qsa.size());
        bool q4_has_indexer = false, any_exps = false;
        for (const std::string& n : q4qsa) {
            if (n.find("indexer.") != std::string::npos) q4_has_indexer = true;
            if (n.find("_exps.") != std::string::npos) any_exps = true;
        }
        for (const std::string& n : q4gdn)
            if (n.find("_exps.") != std::string::npos) any_exps = true;
        CHECK(q4_has_indexer && !any_exps, "qwen4exp QSA layer names the indexer tensors and never ffn_*_exps");
        const std::vector<std::string> g36gdn = q35.required_dense_tensors(rg36, 0);
        const std::vector<std::string> g36gqa = q35.required_dense_tensors(rg36, 3);
        bool idx_name = false, hc_name = false, norm_name = false;
        for (const std::string& n : g36gqa) {
            if (n.find("indexer.") != std::string::npos) idx_name = true;
            if (n.find("hc_") != std::string::npos) hc_name = true;
            if (n.find("attn_norm.weight") != std::string::npos) norm_name = true;
        }
        CHECK(g36gdn.size() == 16 && g36gqa.size() == 13 && !idx_name && !hc_name && norm_name,
              "qwen35moe dense names: want 16 (GDN) / 13 (GQA), pre-norm names, no indexer.*/hc_*; got "
              "%zu / %zu (idx %d hc %d norm %d)", g36gdn.size(), g36gqa.size(), (int) idx_name, (int) hc_name,
              (int) norm_name);
    }
    OK("qwen35moe: pre-norm + dense GQA (idx_key_bytes 0, ple 0), pure-attention total 0, shipped tensor names");

    // (d) The registry: known arch strings resolve, unknown yields null.
    for (const char* arch : {"qwen4exp", "qwen3_8_flash_next", "qwen4_moe"}) {
        const std::unique_ptr<IModelArchAdapter> a = ArchAdapterRegistry::create_for_arch(arch);
        CHECK(a && a->family() == ArchFamily::kQwen4Exp, "create_for_arch(\"%s\") must yield kQwen4Exp", arch);
    }
    for (const char* arch : {"qwen35moe", "qwen3_6_moe", "qwen3moe"}) {
        const std::unique_ptr<IModelArchAdapter> a = ArchAdapterRegistry::create_for_arch(arch);
        CHECK(a && a->family() == ArchFamily::kQwen35Moe, "create_for_arch(\"%s\") must yield kQwen35Moe", arch);
    }
    CHECK(!ArchAdapterRegistry::create_for_arch("llama"), "create_for_arch(\"llama\") must be null");
    CHECK(!ArchAdapterRegistry::create_for_arch(""), "create_for_arch(\"\") must be null");
    CHECK(!ArchAdapterRegistry::create(ArchFamily::kUnknown), "create(kUnknown) must be null");
    CHECK(ArchAdapterRegistry::create(ArchFamily::kQwen4Exp) && ArchAdapterRegistry::create(ArchFamily::kQwen35Moe),
          "create(family) must yield the adapter");
    OK("registry: 6 known arch strings + 2 families resolve; unknown name/family -> nullptr");
}

// ---------------------------------------------------------------- §364 M12: [m12 layer_schedule]

static void test_m12_layer_schedule() {
    std::printf("[m12 layer_schedule]\n");
    std::string err;

    // LinearLayerSchedule: the identity default (visit -> visit).
    LinearLayerSchedule lin(48);
    CHECK(lin.validate(err) && lin.n_visits() == 48 && lin.n_phys_layers() == 48, "linear 48 validates");
    bool lin_ok = true;
    for (int64_t v = 0; v < 48; ++v) {
        if (lin.weight_layer(v) != v) lin_ok = false;
        if (lin.visit_count(v) != 1) lin_ok = false;
    }
    CHECK(lin_ok, "linear schedule: weight_layer(v) == v and visit_count == 1 everywhere");
    CHECK(lin.weight_layer(48) == -1 && lin.visit_count(48) == 0, "linear out-of-range -> -1 / 0");
    LinearLayerSchedule bad(0);
    CHECK(!bad.validate(err) && !err.empty(), "linear schedule with 0 layers is rejected");

    // LoopedCoreSchedule: the §456 shape 0..5, (6..17)x3, 18..23 over 24 physical layers.
    LoopedCoreSchedule loop(24, {{0, 5, 1}, {6, 17, 3}, {18, 23, 1}});
    CHECK(loop.validate(err), "looped schedule must validate: %s", err.c_str());
    CHECK(loop.n_visits() == 48 && loop.n_phys_layers() == 24,
          "48 visits over 24 physical layers, got %lld / %lld", (long long) loop.n_visits(),
          (long long) loop.n_phys_layers());
    bool vc_ok = true;
    for (int64_t p = 0; p < 24; ++p) {
        const int64_t want = (p >= 6 && p <= 17) ? 3 : 1;
        if (loop.visit_count(p) != want) vc_ok = false;
    }
    CHECK(vc_ok, "visit_count: 3 for 6..17, 1 for 0..5 and 18..23");
    int64_t sum = 0;
    for (int64_t p = 0; p < 24; ++p) sum += loop.visit_count(p);
    CHECK(sum == loop.n_visits(), "visit counts must sum to n_visits (%lld vs %lld)", (long long) sum,
          (long long) loop.n_visits());
    // The visit table: head 0..5, then three whole passes of 6..17 (pass-major), then tail 18..23.
    bool tbl_ok = true;
    for (int64_t v = 0; v <= 5; ++v) tbl_ok = tbl_ok && loop.weight_layer(v) == v;
    for (int64_t pass = 0; pass < 3; ++pass)
        for (int64_t l = 6; l <= 17; ++l)
            tbl_ok = tbl_ok && loop.weight_layer(6 + pass * 12 + (l - 6)) == l;
    for (int64_t v = 42; v <= 47; ++v) tbl_ok = tbl_ok && loop.weight_layer(v) == v - 24;
    CHECK(tbl_ok, "visit table: 0..5, (6..17)x3 pass-major, 18..23");
    CHECK(loop.weight_layer(48) == -1 && loop.visit_count(24) == 0, "looped out-of-range -> -1 / 0");

    // Invalid segments are rejected with a message (each law in validate()).
    LoopedCoreSchedule zero_rep(24, {{0, 5, 1}, {6, 17, 0}});
    CHECK(!zero_rep.validate(err) && !err.empty(), "repeats 0 rejected");
    LoopedCoreSchedule oor(24, {{0, 5, 1}, {6, 24, 2}});
    CHECK(!oor.validate(err) && !err.empty(), "segment past the physical range rejected");
    LoopedCoreSchedule empty_seg(24, {{10, 4, 1}});
    CHECK(!empty_seg.validate(err) && !err.empty(), "empty segment (first > last) rejected");
    LoopedCoreSchedule gap(24, {{0, 5, 1}, {18, 23, 1}});
    CHECK(!gap.validate(err) && !err.empty(), "a physical layer no segment visits is rejected");
    LoopedCoreSchedule nophys(0, {{0, 5, 1}});
    CHECK(!nophys.validate(err) && !err.empty(), "0 physical layers rejected");
    OK("linear identity + looped 0..5,(6..17)x3,18..23 -> 48 visits/24 layers, pass-major table, "
       "invalid segments rejected");
}

// v0.3.0 M10-A1: RuntimeGeometry + IModelArchAdapter plumbing (has_indexer == false, StreamStateSpec::total == 0)
// and batched async pinned page-table uploads (PinnedPageTableStaging + fill_page_tables_host).
static void test_m10_runtime_and_update_pages() {
    sync_check("[m10 update_pages]");
    std::printf("[m10 update_pages]\n");
    std::string err;

    // 1. Qwen3.5-MoE (has_indexer == false) + pure-attention MoE (StreamStateSpec::total_bytes == 0)
    strata::core::ModelGeometry g_pure = kCompiledGeometry;
    g_pure.family = strata::ModelFamily::Qwen35Moe;
    g_pure.n_layers = 4;
    g_pure.qsa_interval = 1;       // pure attention -> n_gdn_layers == 0
    g_pure.hc = 0;
    g_pure.hc_lr = 0;
    g_pure.idx_q_heads = 0;
    g_pure.idx_key_dim = 0;
    auto adapter = ArchAdapterRegistry::create_for_arch("qwen35moe");
    CHECK(adapter != nullptr, "ArchAdapterRegistry::create_for_arch(qwen35moe) returned null");
    RuntimeGeometry rg;
    CHECK(adapter->derive_geometry(g_pure, rg, err), "derive_geometry(qwen35moe pure-attn): %s", err.c_str());
    CHECK(!rg.has_indexer && !rg.has_hc && !rg.has_ple && rg.n_gdn_layers == 0 && rg.n_kv_layers == 4,
          "pure-attn RuntimeGeometry flags mismatch");
    const KvPageSpec kv_spec = adapter->kv_page_spec(rg, 64, err);
    CHECK(err.empty() && !kv_spec.has_indexer && kv_spec.idx_key_bytes == 0 && kv_spec.vmm_2mib_aligned(),
          "qwen35moe kv_page_spec failed: %s", err.c_str());
    const KvPageGeometry geo_noidx = KvPageGeometry::from_spec(kv_spec, err);
    CHECK(err.empty() && !geo_noidx.has_indexer && !geo_noidx.comp_active(kCompIdx) && geo_noidx.comp_active(kCompK),
          "KvPageGeometry::from_spec(!has_indexer) failed: %s", err.c_str());
    const StreamStateSpec ss_spec = adapter->stream_state_spec(rg, true);
    CHECK(!ss_spec.has_recurrent_state() && ss_spec.total_bytes == 0, "pure-attn StreamStateSpec != 0 B");

    VramPool pool;
    CHECK(pool.open(128 * MiB, 0, err), "pool.open: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo_noidx, pool, 128, err), "kv.open(!has_indexer): %s", err.c_str());
    for (int l = 0; l < 4; ++l) {
        CHECK(kv.arena_base(l, kCompK) != nullptr && kv.arena_base(l, kCompV) != nullptr, "K/V base null");
        CHECK(kv.arena_base(l, kCompIdx) == nullptr, "kCompIdx base non-null when !has_indexer");
    }
    StreamStatePool states;
    CHECK(states.open(rg, ss_spec, pool, err), "states.open(total==0): %s", err.c_str());
    const int64_t chunks_before = pool.stats().outstanding;
    auto h0 = states.acquire(42);
    CHECK(h0.stream_id == 42 && h0.chunks == 0 && h0.gdn_state == nullptr && h0.ple_hist == nullptr,
          "acquire(total==0) allocated chunks or invalid handle");
    CHECK(pool.stats().outstanding == chunks_before, "acquire(total==0) mapped VRAM chunks");
    CHECK(states.save_checkpoint(0x1234ull, h0, nullptr) == 0, "save_checkpoint(total==0) failed");
    CHECK(states.load_checkpoint(0x1234ull, h0, nullptr) == 0, "load_checkpoint(total==0) failed");
    CHECK(states.drop_checkpoint(0x1234ull) == 1, "drop_checkpoint(total==0) failed");
    CHECK(states.release(h0) && states.active() == 0, "release(total==0) failed");

    // BasinKV + StateIOService with !has_indexer and state_bytes == 0
    BasinKvHostArena basin;
    CHECK(basin.open(geo_noidx, 8 * MiB, err, true), "basin.open(!has_indexer): %s", err.c_str());
    CHECK(basin.dev_idx(0) == nullptr && basin.dev_k_q(0) != nullptr, "basin dev_idx not null when !has_indexer");
    std::vector<PageId> pages(4);
    for (int l = 0; l < 4; ++l) {
        pages[(size_t) l] = kv.alloc_page(l);
        CHECK(pages[(size_t) l] != kNoPage && kv.comp_addr(pages[(size_t) l], kCompIdx) == nullptr,
              "alloc_page(!has_indexer)");
        std::vector<uint8_t> pat((size_t) geo_noidx.comp_stride[kCompK], (uint8_t) (0x30 + l));
        CHECK(cudaMemcpy(kv.comp_addr(pages[(size_t) l], kCompK), pat.data(), pat.size(),
                         cudaMemcpyHostToDevice) == cudaSuccess, "seed K page");
    }
    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess, "create non-blocking stream");
    long long bh = basin.alloc();
    CHECK(bh >= 0, "basin.alloc");
    CHECK(basin.copy_page_from_kv(kv, pages.data(), bh, (void*) st, err), "basin copy(!has_indexer): %s", err.c_str());
    std::vector<uint8_t> packed((size_t) geo_noidx.page_bytes, 0);
    CHECK(basin.pack_layer_page(bh, basin.slot_gen(bh), 0, packed.data()), "pack_layer_page(!has_indexer)");
    CHECK(packed[0] == 0x30 && packed[(size_t) geo_noidx.comp_stride[kCompK] - 1] == 0x30, "packed K mismatch");
    basin.release(bh);

    StateIOService sio;
    StateIOService::Config sc;
    sc.enabled = true;
    sc.host_budget_bytes = 8 * MiB;
    sc.park_min_tokens = 64;
    CHECK(sio.open(geo_noidx, sc, err), "sio.open(!has_indexer): %s", err.c_str());
    std::vector<int32_t> toks = make_tokens(64, 9090);
    const uint64_t pkey = PrefixRadixIndex::seal_key(0, toks.data(), 64);
    std::vector<uint64_t> pkeys(4, pkey);
    CHECK(sio.spill_checkpoint(kv, st, pages, pkeys, 64, nullptr, 0, false, 64),
          "spill_checkpoint(state_bytes==0, !has_indexer) failed");
    sio.drain();
    std::vector<PageId> rpages;
    std::vector<StateIOService::RetiredBlock> rblks;
    sio.take_retired(rpages, rblks);
    for (PageId p : rpages) kv.release_page(p);
    StateIOService::Restore rst;
    CHECK(sio.lookup_prefix(toks, 64, rst) && rst.logical_pages == 1 && rst.state_block.empty(),
          "lookup_prefix(state_bytes==0) failed");
    std::vector<PageId> restored;
    CHECK(sio.restore_pages(kv, rst, st, restored) && restored.size() == 4, "restore_pages(!has_indexer) failed");
    std::vector<uint8_t> back((size_t) geo_noidx.comp_stride[kCompK], 0);
    CHECK(cudaMemcpy(back.data(), kv.comp_addr(restored[0], kCompK), back.size(),
                     cudaMemcpyDeviceToHost) == cudaSuccess, "readback restored K");
    CHECK(back[0] == 0x30 && back.back() == 0x30, "restored K content mismatch");
    for (PageId p : restored) kv.release_page(p);
    for (PageId p : pages) kv.release_page(p);
    sio.close();
    CHECK(basin.close() == 0, "basin leaks");
    CHECK(states.close() == 0, "states leaks");
    CHECK(kv.close() == 0, "kv leaks");

    // 2. Batched async pinned page-table uploads (PinnedPageTableStaging + fill_page_tables_host)
    const KvPageGeometry geo_q4 = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    CHECK(err.empty(), "geo_q4: %s", err.c_str());
    PagedKvPool kv2;
    CHECK(kv2.open(geo_q4, pool, 64, err), "kv2.open: %s", err.c_str());
    const int64_t Q = geo_q4.n_qsa_layers;
    const int64_t gpp = geo_q4.page_tokens / geo_q4.native_granule;  // 16
    const int64_t granules = 128;
    const int64_t slot_slots = 10;
    const size_t total_elems = (size_t) Q * (size_t) (granules + slot_slots);
    std::vector<PageId> lp((size_t) (3 * Q));
    for (int64_t i = 0; i < 3; ++i)
        for (int64_t q = 0; q < Q; ++q) {
            lp[(size_t) (i * Q + q)] = kv2.alloc_page((int) q);
            CHECK(lp[(size_t) (i * Q + q)] != kNoPage, "alloc page %lld/%lld", (long long) i, (long long) q);
        }
    int32_t* tables_dev = nullptr;
    CHECK(cudaMalloc((void**) &tables_dev, total_elems * sizeof(int32_t)) == cudaSuccess, "cudaMalloc tables_dev");
    PinnedPageTableStaging stage;
    CHECK(stage.ensure(total_elems, err), "stage.ensure: %s", err.c_str());

    // Pass A: pure VRAM pages uploaded in ONE cudaMemcpyAsync on non-blocking stream `st`
    fill_page_tables_host(stage.host, Q, granules, slot_slots, gpp, kv2, lp, nullptr);
    CHECK(stage.upload_async(tables_dev, total_elems, st, err), "upload_async A: %s", err.c_str());
    CHECK(stage.uploads == 1 && stage.pending_event() != nullptr, "upload A tracking");
    std::vector<int32_t> readback(total_elems, -999);
    CHECK(cudaMemcpyAsync(readback.data(), tables_dev, total_elems * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, st) == cudaSuccess, "readback A");
    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync A");
    for (int64_t q = 0; q < Q; ++q) {
        const int32_t* gt = readback.data() + (size_t) q * (size_t) granules;
        const int32_t* stab = readback.data() + (size_t) Q * (size_t) granules + (size_t) q * (size_t) slot_slots;
        for (int64_t i = 0; i < 3; ++i) {
            const int32_t slot = (int32_t) kv2.slot_local(lp[(size_t) (i * Q + q)]);
            CHECK(stab[i] == slot, "A slot_tab[%lld][%lld] = %d want %d", (long long) q, (long long) i, stab[i], slot);
            for (int64_t g = 0; g < gpp; ++g)
                CHECK(gt[i * gpp + g] == slot * (int32_t) gpp + (int32_t) g, "A gt mismatch");
        }
        CHECK(stab[3] == -1 && gt[3 * gpp] == -1, "A tail not -1");
    }

    // Pass B: mixed VRAM + BasinKV host slots reusing the same pinned buffer after event sync
    std::vector<int32_t> hslots = {7, -1, 13};
    std::vector<PageId> lp_b = lp;
    for (int64_t q = 0; q < Q; ++q) {
        lp_b[(size_t) (0 * Q + q)] = kNoPage;
        lp_b[(size_t) (2 * Q + q)] = kNoPage;
    }
    CHECK(stage.wait_idle(err), "stage.wait_idle: %s", err.c_str());
    fill_page_tables_host(stage.host, Q, granules, slot_slots, gpp, kv2, lp_b, &hslots);
    CHECK(stage.upload_async(tables_dev, total_elems, st, err), "upload_async B: %s", err.c_str());
    CHECK(stage.uploads == 2, "upload B count");
    CHECK(cudaMemcpyAsync(readback.data(), tables_dev, total_elems * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, st) == cudaSuccess, "readback B");
    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync B");
    for (int64_t q = 0; q < Q; ++q) {
        const int32_t* gt = readback.data() + (size_t) q * (size_t) granules;
        const int32_t* stab = readback.data() + (size_t) Q * (size_t) granules + (size_t) q * (size_t) slot_slots;
        CHECK(stab[0] == -(7 + 2), "B host slot 0 encoding");
        CHECK(stab[2] == -(13 + 2), "B host slot 2 encoding");
        const int32_t s1 = (int32_t) kv2.slot_local(lp_b[(size_t) (1 * Q + q)]);
        CHECK(stab[1] == s1, "B VRAM slot 1 encoding");
        for (int64_t g = 0; g < gpp; ++g) {
            CHECK(gt[0 * gpp + g] == -((7 * (int32_t) gpp + (int32_t) g) + 2), "B host gt[0]");
            CHECK(gt[1 * gpp + g] == s1 * (int32_t) gpp + (int32_t) g, "B VRAM gt[1]");
            CHECK(gt[2 * gpp + g] == -((13 * (int32_t) gpp + (int32_t) g) + 2), "B host gt[2]");
        }
    }

    stage.close();
    cudaFree(tables_dev);
    cudaStreamDestroy(st);
    for (PageId p : lp) kv2.release_page(p);
    CHECK(kv2.close() == 0, "kv2 leaks");
    pool.close();
    OK("M10-A1: has_indexer=false + StreamStateSpec total=0 + batched async pinned update_pages/basin verified");
}

// v0.3.0 M10-A2: Direct GGUF loader (expert_layout_load_from_gguf + WeightTable::pool_bytes_gguf / load_gguf)
// vs offline --pack (expert_layout_load + WeightTable::pool_bytes / load): bit-exact dense tensors + identical layout.
static void test_m10_direct_gguf() {
    sync_check("[m10 direct_gguf]");
    std::printf("[m10 direct_gguf]\n");
    std::string err;

    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "hg_m10_direct_gguf_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::create_directories(tmp, ec);
    const std::filesystem::path gguf_path = tmp / "synth.gguf";
    const std::filesystem::path pack_dir = tmp / "pack";
    std::filesystem::create_directories(pack_dir, ec);

    // Deterministic synthetic tensor payloads covering every FORM conversion path:
    //   1. blk.0.attn_q_norm.weight : F32 -> F32 (16 floats)
    //   2. blk.0.ffn_gate_inp.weight: BF16 -> BF16 (64 elems = 16x4)
    //   3. blk.0.hc_attn_down.weight: F32 (exact BF16 values) -> BF16 (64 elems = 16x4)
    //   4. blk.1.ple_conv1d.weight  : F32 -> F16 (16 floats)
    //   5. blk.0.attn_q.weight      : Q8_0 (quantized, skipped -> metadata-only WeightRef)
    //   6. blk.0.ffn_{gate,up,down}_exps.weight : Q2_0 (type 42), shape [2048, 1024, 1] / [1024, 2048, 1]
    std::vector<float> t_norm(16), t_hc_f32(64), t_ple_f32(16);
    std::vector<uint16_t> t_router_bf16(64), t_hc_bf16(64);
    for (size_t i = 0; i < 16; ++i) {
        t_norm[i] = 0.25f * (float) (i + 1) - 1.5f;
        t_ple_f32[i] = 0.125f * (float) i - 0.5f;
    }
    for (size_t i = 0; i < 64; ++i) {
        const float v = (float) ((int) i - 32) * 0.25f;
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        u &= 0xffff0000u;  // exact BF16 value in F32 container
        std::memcpy(&t_hc_f32[i], &u, 4);
        t_hc_bf16[i] = (uint16_t) (u >> 16);
        t_router_bf16[i] = (uint16_t) (0x3f80u + (i % 16));
    }
    std::vector<uint8_t> t_q8(34 * 4, 0x2a);              // 4 blocks of Q8_0 = [32, 4]
    const uint64_t exp_h = (uint64_t) strata::kernels::cpu::H;
    const uint64_t exp_ff = (uint64_t) strata::kernels::cpu::FF;
    const size_t exp_bytes = (size_t) (exp_h * exp_ff / 64ull * 18ull);  // Q2_0 per role
    std::vector<uint8_t> t_exp_g(exp_bytes, 0x11), t_exp_u(exp_bytes, 0x22), t_exp_d(exp_bytes, 0x33);

    struct SynthTensor {
        std::string name;
        std::vector<uint64_t> shape;
        uint32_t type;
        const uint8_t* bytes;
        size_t nbytes;
        uint64_t rel_off = 0;
    };
    std::vector<SynthTensor> tensors = {
        {"blk.0.attn_q_norm.weight",    {16},             0,  (const uint8_t*) t_norm.data(),        t_norm.size() * 4},
        {"blk.0.ffn_gate_inp.weight",   {16, 4},          30, (const uint8_t*) t_router_bf16.data(), t_router_bf16.size() * 2},
        {"blk.0.hc_attn_down.weight",   {16, 4},          0,  (const uint8_t*) t_hc_f32.data(),      t_hc_f32.size() * 4},
        {"blk.1.ple_conv1d.weight",     {16},             0,  (const uint8_t*) t_ple_f32.data(),     t_ple_f32.size() * 4},
        {"blk.0.attn_q.weight",         {32, 4},          8,  t_q8.data(),                           t_q8.size()},
        {"blk.0.ffn_gate_exps.weight",  {exp_h, exp_ff, 1}, 42, t_exp_g.data(),                      t_exp_g.size()},
        {"blk.0.ffn_up_exps.weight",    {exp_h, exp_ff, 1}, 42, t_exp_u.data(),                      t_exp_u.size()},
        {"blk.0.ffn_down_exps.weight",  {exp_ff, exp_h, 1}, 42, t_exp_d.data(),                      t_exp_d.size()},
    };

    auto align32 = [](uint64_t v) -> uint64_t { return (v + 31ull) & ~31ull; };
    uint64_t rel = 0;
    for (auto& st : tensors) { st.rel_off = rel; rel += align32(st.nbytes); }

    // Write GGUF v3 file
    uint64_t data_start = 0;
    {
        std::vector<uint8_t> buf;
        auto put = [&](const void* p, size_t n) {
            const uint8_t* b = (const uint8_t*) p;
            buf.insert(buf.end(), b, b + n);
        };
        auto put_u32 = [&](uint32_t v) { put(&v, 4); };
        auto put_u64 = [&](uint64_t v) { put(&v, 8); };
        auto put_str = [&](const std::string& s) { put_u64(s.size()); put(s.data(), s.size()); };
        put_u32(0x46554747u);
        put_u32(3u);
        put_u64(tensors.size());
        put_u64(1ull);  // 1 KV: general.alignment
        put_str("general.alignment");
        put_u32(4u);    // MetaType::U32
        put_u32(32u);
        for (const auto& st : tensors) {
            put_str(st.name);
            put_u32((uint32_t) st.shape.size());
            for (uint64_t d : st.shape) put_u64(d);
            put_u32(st.type);
            put_u64(st.rel_off);
        }
        data_start = align32(buf.size());
        buf.resize((size_t) data_start, 0);
        for (const auto& st : tensors) {
            const size_t at = (size_t) (data_start + st.rel_off);
            if (buf.size() < at + st.nbytes) buf.resize(at + st.nbytes, 0);
            std::memcpy(buf.data() + at, st.bytes, st.nbytes);
        }
        std::ofstream f(gguf_path, std::ios::binary);
        f.write((const char*) buf.data(), (std::streamsize) buf.size());
        CHECK((bool) f, "write synthetic GGUF");
    }

    // Write matching synthetic --pack (dense.bin + index.txt + native_experts.txt)
    {
        std::vector<uint8_t> dense;
        auto append_dense = [&](const void* p, size_t n) -> uint64_t {
            const uint64_t off = dense.size();
            const uint8_t* b = (const uint8_t*) p;
            dense.insert(dense.end(), b, b + n);
            return off;
        };
        const uint64_t o_norm = append_dense(t_norm.data(), t_norm.size() * 4);
        const uint64_t o_rout = append_dense(t_router_bf16.data(), t_router_bf16.size() * 2);
        const uint64_t o_hc   = append_dense(t_hc_f32.data(), t_hc_f32.size() * 4);
        const uint64_t o_ple  = append_dense(t_ple_f32.data(), t_ple_f32.size() * 4);
        std::ofstream df(pack_dir / "dense.bin", std::ios::binary);
        df.write((const char*) dense.data(), (std::streamsize) dense.size());
        CHECK((bool) df, "write synthetic dense.bin");

        const uint64_t pool_sz = 256 * 4;
        std::ofstream ix(pack_dir / "index.txt");
        ix << "# align 256 pool " << pool_sz << " tensors 5\n";
        // name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 code_bits bias grp cb has_off cb_b sb_b ob_b sfp16 act
        ix << "blk.0.attn_q_norm.weight 0 2 " << o_norm << " 64 0 64 16 1 0 0 0 0 0 0 0 0 0 0\n";
        ix << "blk.0.ffn_gate_inp.weight 0 4 " << o_rout << " 128 256 128 16 4 0 0 0 0 0 0 0 0 0 0\n";
        ix << "blk.0.hc_attn_down.weight 0 1 " << o_hc << " 256 512 128 16 4 0 0 0 0 0 0 0 0 0 0\n";
        ix << "blk.1.ple_conv1d.weight 0 3 " << o_ple << " 64 768 32 16 1 0 0 0 0 0 0 0 0 0 0\n";
        ix << "blk.0.attn_q.weight 0 0 0 0 0 0 32 4 8 0 32 0 0 0 0 0 0 0\n";
        CHECK((bool) ix, "write synthetic index.txt");

        const uint64_t blob_b = exp_bytes * 3;
        std::ofstream ne(pack_dir / "native_experts.txt");
        ne << "# strata native experts v4: layer gu_type d_type offset blob_bytes gate_off up_off down_off (n_expert 1)\n";
        ne << "0 42 42 0 " << blob_b << " "
           << (data_start + tensors[5].rel_off) << " "
           << (data_start + tensors[6].rel_off) << " "
           << (data_start + tensors[7].rel_off) << "\n";
        CHECK((bool) ne, "write synthetic native_experts.txt");
    }

    // 1. Compare expert_layout_load_from_gguf vs expert_layout_load
    CHECK(strata::kernels::cpu::expert_layout_load(pack_dir.string(), 1, 1, err),
          "expert_layout_load: %s", err.c_str());
    const auto lay_pack = strata::kernels::cpu::expert_layout();
    CHECK(strata::kernels::cpu::expert_layout_load_from_gguf({gguf_path.string()}, 1, 1, err),
          "expert_layout_load_from_gguf: %s", err.c_str());
    const auto lay_gguf = strata::kernels::cpu::expert_layout();
    CHECK(!lay_gguf.fmt.empty() && !lay_pack.fmt.empty() &&
          lay_gguf.native == lay_pack.native && lay_gguf.total == lay_pack.total &&
          lay_gguf.max_blob == lay_pack.max_blob && lay_gguf.bytes == lay_pack.bytes &&
          lay_gguf.offset == lay_pack.offset && lay_gguf.gguf_off == lay_pack.gguf_off &&
          lay_gguf.fmt[0].gu_type == lay_pack.fmt[0].gu_type && lay_gguf.fmt[0].d_type == lay_pack.fmt[0].d_type,
          "direct GGUF ExpertLayout disagrees with native_experts.txt");

    // 2. Compare WeightTable::pool_bytes_gguf / load_gguf vs WeightTable::pool_bytes / load bit-for-bit
    std::set<std::string> skip = {"blk.0.attn_q.weight"};
    uint64_t pb_pack = 0, pb_gguf = 0;
    CHECK(strata::core::WeightTable::pool_bytes(pack_dir.string(), pb_pack, err, &skip), "pool_bytes: %s", err.c_str());
    CHECK(strata::core::WeightTable::pool_bytes_gguf({gguf_path.string()}, pb_gguf, err, &skip),
          "pool_bytes_gguf: %s", err.c_str());
    CHECK(pb_gguf == pb_pack && pb_gguf == 1024, "pool_bytes mismatch: gguf=%llu pack=%llu",
          (unsigned long long) pb_gguf, (unsigned long long) pb_pack);

    void *dev_pack = nullptr, *dev_gguf = nullptr;
    CHECK(cudaMalloc(&dev_pack, pb_pack) == cudaSuccess && cudaMalloc(&dev_gguf, pb_gguf) == cudaSuccess,
          "cudaMalloc arenas");
    strata::core::WeightTable wt_pack, wt_gguf;
    CHECK(wt_pack.load(pack_dir.string(), dev_pack, pb_pack, err, &skip), "wt_pack.load: %s", err.c_str());
    CHECK(wt_gguf.load_gguf({gguf_path.string()}, dev_gguf, pb_gguf, err, &skip), "wt_gguf.load_gguf: %s", err.c_str());

    for (const char* name : {"blk.0.attn_q_norm.weight", "blk.0.ffn_gate_inp.weight",
                             "blk.0.hc_attn_down.weight", "blk.1.ple_conv1d.weight"}) {
        const auto* rp = wt_pack.find(name);
        const auto* rg = wt_gguf.find(name);
        CHECK(rp && rg && rp->resident && rg->resident && rp->bytes == rg->bytes && rp->kind == rg->kind &&
              rp->ne0 == rg->ne0 && rp->ne1 == rg->ne1, "WeightRef metadata mismatch for %s", name);
        if (rp && rg && rp->bytes == rg->bytes) {
            std::vector<uint8_t> bp((size_t) rp->bytes), bg((size_t) rg->bytes);
            CHECK(cudaMemcpy(bp.data(), rp->data, bp.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                  cudaMemcpy(bg.data(), rg->data, bg.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "readback %s", name);
            CHECK(std::memcmp(bp.data(), bg.data(), bp.size()) == 0,
                  "bit-exact mismatch between --gguf and --pack for %s", name);
        }
    }
    const auto* rq = wt_gguf.find("blk.0.attn_q.weight");
    CHECK(rq != nullptr && !rq->resident && rq->quantized() && rq->ne0 == 32 && rq->ne1 == 4,
          "skipped quantized metadata ref mismatch");

    cudaFree(dev_pack);
    cudaFree(dev_gguf);
    std::filesystem::remove_all(tmp, ec);
    OK("M10-A2: direct GGUF ExpertLayout + WeightTable load_gguf bit-exact (0.000e+00) vs --pack");
}

// v0.3.0 M10-A3: StateIOService --park SSD-wear minimization:
//   (1) lazy NVMe write-back default (0 B disk writes while resident in RAM)
//   (2) eviction-triggered NVMe write-back when HostPagePool overflows host_budget_bytes
//   (3) graceful close() flush + cross-boot index & byte-exact restore
//   (4) cross-boot skip-if-exists (0 B rewrites on reopened park-disk)
//   (5) >24K BasinKV host_blocks disk-dedup skip (0 B rewrite on repeated hybrid evictions)
static void test_m10_state_io_ssd_wear() {
    sync_check("[m10 state_io_ssd_wear]");
    std::printf("[m10 state_io_ssd_wear]\n");
    std::string err;

    CHECK(!hg_park_write_through(), "HG_PARK_WRITE_THROUGH default must be false (lazy write-back)");

    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    CHECK(err.empty(), "ssd_wear geometry: %s", err.c_str());
    const int64_t Q = geo.n_qsa_layers;
    const int64_t packed = geo.page_bytes;

    const std::filesystem::path park = std::filesystem::temp_directory_path() / "hg_m10_ssd_wear_park";
    std::error_code ec;
    std::filesystem::remove_all(park, ec);

    VramPool pool;
    CHECK(pool.open(256 * MiB, 0, err), "ssd_wear pool: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 128, err), "ssd_wear kv: %s", err.c_str());

    // Build two distinct 1-page boundaries A and B (each Q QSA layer-pages).
    const std::vector<int32_t> toksA = make_tokens(geo.page_tokens, 0xA101ull);
    const std::vector<int32_t> toksB = make_tokens(geo.page_tokens, 0xB202ull);
    const uint64_t keyA = PrefixRadixIndex::seal_key(0, toksA.data(), geo.page_tokens);
    const uint64_t keyB = PrefixRadixIndex::seal_key(0, toksB.data(), geo.page_tokens);
    std::vector<uint64_t> keysA((size_t) Q, keyA), keysB((size_t) Q, keyB);

    auto make_host_blocks = [&](uint8_t seed) {
        std::vector<uint8_t*> hb((size_t) Q, nullptr);
        for (int64_t q = 0; q < Q; ++q) {
            hb[(size_t) q] = (uint8_t*) std::malloc((size_t) packed);
            std::memset(hb[(size_t) q], (int) (seed + q), (size_t) packed);
        }
        return hb;
    };
    std::vector<PageId> holes((size_t) Q, kNoPage);

    // (1)+(2)+(3): Tight RAM budget = exactly 1 logical page (Q * packed), lazy write-back default.
    {
        StateIOService sio;
        StateIOService::Config c;
        c.enabled = true;
        c.park_dir = park.string();
        c.host_budget_bytes = Q * packed;   // fits 1 logical page in RAM; 2nd page triggers LRU eviction
        c.park_budget_bytes = 0;
        c.park_min_tokens = 1;
        c.write_through = false;
        CHECK(sio.open(geo, c, err), "sio1 open: %s", err.c_str());

        char* stA = (char*) std::malloc(128);
        std::memset(stA, 0xAA, 128);
        CHECK(sio.spill_checkpoint(kv, nullptr, holes, keysA, geo.page_tokens, stA, 128, false,
                                   geo.page_tokens, make_host_blocks(0x20)), "spill A");
        sio.drain();
        // (1) Fits in RAM -> ZERO bytes written to SSD!
        CHECK(sio.census().disk_write_bytes == 0 && sio.census().spills_disk == 0,
              "lazy write-back wrote %lld B eagerly on RAM-fit spill",
              (long long) sio.census().disk_write_bytes);
        StateIOService::Restore rA;
        CHECK(sio.lookup_prefix(toksA, geo.page_tokens, rA) && rA.from_host_pages == Q && rA.from_disk_pages == 0,
              "A must be served from RAM before eviction");

        // (2) Spill B -> overflows 1-page HostPagePool budget -> evicts A's pages to park-disk!
        char* stB = (char*) std::malloc(128);
        std::memset(stB, 0xBB, 128);
        CHECK(sio.spill_checkpoint(kv, nullptr, holes, keysB, geo.page_tokens, stB, 128, false,
                                   geo.page_tokens, make_host_blocks(0x60)), "spill B");
        sio.drain();
        const int64_t bytes_after_evict = sio.census().disk_write_bytes;
        CHECK(bytes_after_evict > 0 && sio.census().spills_disk >= 1,
              "HostPagePool eviction did not flush A to park-disk (disk_write_bytes=%lld)",
              (long long) bytes_after_evict);
        // B's pages are still in RAM, so B's page files should NOT exist on disk yet!
        {
            std::ifstream fB(sio.page_file_path(keyB, 0), std::ios::binary);
            CHECK(!fB.good(), "B's page was eagerly written to disk before eviction or close()");
        }
        // A's evicted pages MUST exist on disk now!
        {
            std::ifstream fA(sio.page_file_path(keyA, 0), std::ios::binary);
            CHECK(fA.good(), "A's evicted page missing from park-disk");
        }

        // (3) Graceful close() flushes remaining RAM pages (B) + manifests (A & B) to park-disk.
        sio.close();
        CHECK(sio.census().leaks == 0, "sio1 close leaks=%lld", (long long) sio.census().leaks);
        CHECK(sio.census().disk_write_bytes > bytes_after_evict,
              "close() did not flush remaining RAM pages/manifests to park-disk");
    }

    // (4)+(5): Reopen fresh service on same park_dir with write_through=true.
    // Boot index must discover all A+B pages & manifests, restore byte-exact, and incur 0 B SSD writes on re-spill!
    {
        StateIOService sio2;
        StateIOService::Config c2;
        c2.enabled = true;
        c2.park_dir = park.string();
        c2.host_budget_bytes = 4 * Q * packed;
        c2.park_budget_bytes = 0;
        c2.park_min_tokens = 1;
        c2.write_through = true;
        CHECK(sio2.open(geo, c2, err), "sio2 open: %s", err.c_str());

        StateIOService::Restore rA, rB;
        CHECK(sio2.lookup_prefix(toksA, geo.page_tokens, rA) && rA.from_disk_pages == Q,
              "post-restart lookup A failed");
        CHECK(sio2.lookup_prefix(toksB, geo.page_tokens, rB) && rB.from_disk_pages == Q,
              "post-restart lookup B failed");
        std::vector<uint8_t> got((size_t) packed, 0);
        bool from_disk = false;
        CHECK(sio2.fetch_packed_page(keyA, 0, got.data(), from_disk) && from_disk && got[0] == 0x20 && got.back() == 0x20,
              "post-restart A page bytes mismatch");
        CHECK(sio2.fetch_packed_page(keyB, 0, got.data(), from_disk) && from_disk && got[0] == 0x60 && got.back() == 0x60,
              "post-restart B page bytes mismatch");

        // Re-spill A (BasinKV host_blocks) with write_through=true -> boot index + skip-if-exists => 0 B SSD writes!
        char* stA2 = (char*) std::malloc(128);
        std::memset(stA2, 0xAA, 128);
        CHECK(sio2.spill_checkpoint(kv, nullptr, holes, keysA, geo.page_tokens, stA2, 128, false,
                                    geo.page_tokens, make_host_blocks(0x20)), "re-spill A");
        sio2.drain();
        CHECK(sio2.census().disk_write_bytes == 0,
              "cross-boot re-spill rewrote %lld B to SSD (expected 0 B)",
              (long long) sio2.census().disk_write_bytes);
        CHECK(sio2.census().pages_dedup_host >= Q,
              "host_blocks disk-dedup skip did not fire (dedup=%lld)",
              (long long) sio2.census().pages_dedup_host);

        // Spill a brand-new hybrid boundary C twice under write_through=true:
        // 1st spill writes Q pages + 1 manifest; 2nd spill writes 0 B additional!
        const std::vector<int32_t> toksC = make_tokens(geo.page_tokens, 0xC303ull);
        const uint64_t keyC = PrefixRadixIndex::seal_key(0, toksC.data(), geo.page_tokens);
        std::vector<uint64_t> keysC((size_t) Q, keyC);
        char* stC1 = (char*) std::malloc(128);
        std::memset(stC1, 0xCC, 128);
        CHECK(sio2.spill_checkpoint(kv, nullptr, holes, keysC, geo.page_tokens, stC1, 128, false,
                                    geo.page_tokens, make_host_blocks(0x90)), "spill C #1");
        sio2.drain();
        const int64_t bytes_c1 = sio2.census().disk_write_bytes;
        CHECK(bytes_c1 > 0, "first write-through spill of C wrote 0 B");

        char* stC2 = (char*) std::malloc(128);
        std::memset(stC2, 0xCC, 128);
        CHECK(sio2.spill_checkpoint(kv, nullptr, holes, keysC, geo.page_tokens, stC2, 128, false,
                                    geo.page_tokens, make_host_blocks(0x90)), "spill C #2");
        sio2.drain();
        CHECK(sio2.census().disk_write_bytes == bytes_c1,
              "repeated hybrid spill C rewrote %lld B (expected 0 B delta)",
              (long long) (sio2.census().disk_write_bytes - bytes_c1));

        sio2.close();
        CHECK(sio2.census().leaks == 0, "sio2 close leaks=%lld", (long long) sio2.census().leaks);
    }

    CHECK(kv.close() == 0, "ssd_wear kv leaks");
    pool.close();
    std::filesystem::remove_all(park, ec);
    OK("M10-A3: lazy write-back + eviction flush + close flush + cross-boot index/skip + host_blocks dedup verified");
}

// ------------------------------------------------------------------ M10-B: Multi-Model Execution Suite
// Synthetic direct-GGUF builders + independent FP32 CPU reference + full GPU/CPU execution for BOTH
// Qwen3.6-35B-A3B (qwen35moe) and Qwen4-35B-A3B (qwen4exp / q4_lite) in ONE binary, plus refusal hygiene.
namespace m10b_synth {

static inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t sh = (uint32_t) (14 - e);
        uint32_t h = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1u);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}

static inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            float f = std::ldexp((float) mant, -24);
            return (h & 0x8000u) ? -f : f;
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t bias = 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) ((u + bias) >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint32_t u32() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return (uint32_t) ((s * 2685821657736338717ull) >> 32);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * ((float) (u32() & 0x00ffffffu) / (float) 0x01000000u);
    }
};

struct QTensor {
    uint32_t type = 0;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> raw;
    std::vector<float> f32;
};

static QTensor make_f32(std::vector<uint64_t> shape, uint64_t seed, float lo, float hi, bool as_bf16_round = false) {
    QTensor qt;
    qt.type = 0;
    qt.shape = std::move(shape);
    size_t n = 1;
    for (uint64_t d : qt.shape) n *= (size_t) d;
    qt.f32.resize(n);
    Rng rng(seed);
    for (size_t i = 0; i < n; ++i) {
        float v = rng.uniform(lo, hi);
        if (as_bf16_round) v = bf16_to_f32(f32_to_bf16(v));
        qt.f32[i] = v;
    }
    qt.raw.resize(n * 4);
    std::memcpy(qt.raw.data(), qt.f32.data(), n * 4);
    return qt;
}

static QTensor make_q8_0(uint64_t ne0, uint64_t ne1, uint64_t seed, float scale) {
    QTensor qt;
    qt.type = 8;
    qt.shape = {ne0, ne1};
    const size_t n = (size_t) (ne0 * ne1);
    const size_t nb = n / 32;
    qt.raw.resize(nb * 34);
    qt.f32.resize(n);
    Rng rng(seed);
    for (size_t b = 0; b < nb; ++b) {
        const float d_want = scale * rng.uniform(0.5f, 1.0f) / 127.0f;
        const uint16_t dh = f32_to_f16(d_want);
        const float d = f16_to_f32(dh);
        uint8_t* dst = qt.raw.data() + b * 34;
        std::memcpy(dst, &dh, 2);
        for (int j = 0; j < 32; ++j) {
            const int8_t q = (int8_t) ((int) (rng.u32() % 201u) - 100);
            dst[2 + j] = (uint8_t) q;
            qt.f32[b * 32 + j] = d * (float) q;
        }
    }
    return qt;
}

static QTensor make_q4_k(uint64_t ne0, uint64_t ne1, uint64_t ne2, uint64_t seed, float scale) {
    QTensor qt;
    qt.type = 12;
    qt.shape = {ne0, ne1, ne2};
    const size_t n = (size_t) (ne0 * ne1 * ne2);
    const size_t nb = n / 256;
    qt.raw.assign(nb * 144, 0);
    qt.f32.resize(n);
    Rng rng(seed);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* dst = qt.raw.data() + b * 144;
        const uint16_t dh = f32_to_f16(scale / 64.0f);
        const uint16_t dmh = f32_to_f16(scale * 7.5f / 64.0f);
        const float d = f16_to_f32(dh);
        const float dmin = f16_to_f32(dmh);
        std::memcpy(dst, &dh, 2);
        std::memcpy(dst + 2, &dmh, 2);
        uint8_t* sc = dst + 4;
        uint8_t scv[8], mv[8];
        for (int j = 0; j < 8; ++j) {
            scv[j] = (uint8_t) (2u + (rng.u32() % 7u));
            mv[j] = scv[j];
        }
        for (int j = 0; j < 4; ++j) { sc[j] = scv[j] & 63u; sc[j + 4] = mv[j] & 63u; }
        for (int j = 4; j < 8; ++j) { sc[j + 4] = (uint8_t) ((scv[j] & 15u) | ((mv[j] & 15u) << 4)); }
        uint8_t* qs = dst + 16;
        for (int ch = 0; ch < 4; ++ch) {
            const float d1 = d * (float) scv[2 * ch], m1 = dmin * (float) mv[2 * ch];
            const float d2 = d * (float) scv[2 * ch + 1], m2 = dmin * (float) mv[2 * ch + 1];
            for (int l = 0; l < 32; ++l) {
                const uint8_t qlo = (uint8_t) (rng.u32() & 15u);
                const uint8_t qhi = (uint8_t) (rng.u32() & 15u);
                qs[ch * 32 + l] = (uint8_t) (qlo | (qhi << 4));
                qt.f32[b * 256 + ch * 64 + l] = d1 * (float) qlo - m1;
                qt.f32[b * 256 + ch * 64 + 32 + l] = d2 * (float) qhi - m2;
            }
        }
    }
    return qt;
}

static QTensor make_q5_k(uint64_t ne0, uint64_t ne1, uint64_t ne2, uint64_t seed, float scale) {
    QTensor qt;
    qt.type = 13;
    qt.shape = {ne0, ne1, ne2};
    const size_t n = (size_t) (ne0 * ne1 * ne2);
    const size_t nb = n / 256;
    qt.raw.assign(nb * 176, 0);
    qt.f32.resize(n);
    Rng rng(seed);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* dst = qt.raw.data() + b * 176;
        const uint16_t dh = f32_to_f16(scale / 128.0f);
        const uint16_t dmh = f32_to_f16(scale * 15.5f / 128.0f);
        const float d = f16_to_f32(dh);
        const float dmin = f16_to_f32(dmh);
        std::memcpy(dst, &dh, 2);
        std::memcpy(dst + 2, &dmh, 2);
        uint8_t* sc = dst + 4;
        uint8_t scv[8], mv[8];
        for (int j = 0; j < 8; ++j) {
            scv[j] = (uint8_t) (2u + (rng.u32() % 7u));
            mv[j] = scv[j];
        }
        for (int j = 0; j < 4; ++j) { sc[j] = scv[j] & 63u; sc[j + 4] = mv[j] & 63u; }
        for (int j = 4; j < 8; ++j) { sc[j + 4] = (uint8_t) ((scv[j] & 15u) | ((mv[j] & 15u) << 4)); }
        uint8_t* qh = dst + 16;
        uint8_t* qs = dst + 48;
        for (int ch = 0; ch < 4; ++ch) {
            const float d1 = d * (float) scv[2 * ch], m1 = dmin * (float) mv[2 * ch];
            const float d2 = d * (float) scv[2 * ch + 1], m2 = dmin * (float) mv[2 * ch + 1];
            const uint8_t b1 = (uint8_t) (1u << (2 * ch));
            const uint8_t b2 = (uint8_t) (1u << (2 * ch + 1));
            for (int l = 0; l < 32; ++l) {
                const uint8_t qlo = (uint8_t) (rng.u32() & 31u);
                const uint8_t qhi = (uint8_t) (rng.u32() & 31u);
                qs[ch * 32 + l] = (uint8_t) ((qlo & 15u) | ((qhi & 15u) << 4));
                if (qlo & 16u) qh[l] |= b1;
                if (qhi & 16u) qh[l] |= b2;
                qt.f32[b * 256 + ch * 64 + l] = d1 * (float) qlo - m1;
                qt.f32[b * 256 + ch * 64 + 32 + l] = d2 * (float) qhi - m2;
            }
        }
    }
    return qt;
}

static QTensor make_q6_k(uint64_t ne0, uint64_t ne1, uint64_t ne2, uint64_t seed, float scale) {
    QTensor qt;
    qt.type = 14;
    qt.shape = {ne0, ne1, ne2};
    const size_t n = (size_t) (ne0 * ne1 * ne2);
    const size_t nb = n / 256;
    qt.raw.assign(nb * 210, 0);
    qt.f32.resize(n);
    Rng rng(seed);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* dst = qt.raw.data() + b * 210;
        uint8_t* ql = dst;
        uint8_t* qh = dst + 128;
        int8_t* sc = (int8_t*) (dst + 192);
        const uint16_t dh = f32_to_f16(scale / 256.0f);
        const float d = f16_to_f32(dh);
        std::memcpy(dst + 208, &dh, 2);
        for (int j = 0; j < 16; ++j) sc[j] = (int8_t) (2 + (int) (rng.u32() % 7u));
        for (int half = 0; half < 2; ++half) {
            uint8_t* qlh = ql + half * 64;
            uint8_t* qhh = qh + half * 32;
            const int8_t* sch = sc + half * 8;
            float* out = qt.f32.data() + b * 256 + half * 128;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const uint8_t v1 = (uint8_t) (rng.u32() & 63u);
                const uint8_t v2 = (uint8_t) (rng.u32() & 63u);
                const uint8_t v3 = (uint8_t) (rng.u32() & 63u);
                const uint8_t v4 = (uint8_t) (rng.u32() & 63u);
                qlh[l]      = (uint8_t) ((v1 & 15u) | ((v3 & 15u) << 4));
                qlh[l + 32] = (uint8_t) ((v2 & 15u) | ((v4 & 15u) << 4));
                qhh[l]      = (uint8_t) (((v1 >> 4) & 3u) | (((v2 >> 4) & 3u) << 2) |
                                         (((v3 >> 4) & 3u) << 4) | (((v4 >> 4) & 3u) << 6));
                out[l + 0]  = d * (float) sch[is + 0] * (float) ((int) v1 - 32);
                out[l + 32] = d * (float) sch[is + 2] * (float) ((int) v2 - 32);
                out[l + 64] = d * (float) sch[is + 4] * (float) ((int) v3 - 32);
                out[l + 96] = d * (float) sch[is + 6] * (float) ((int) v4 - 32);
            }
        }
    }
    return qt;
}

struct GgufKv {
    std::string key;
    uint32_t type = 0;       // 4=U32, 6=F32, 8=STR, 9=ARRAY(elem_type in {4=U32, 10=U64})
    uint32_t u32 = 0;
    float f32 = 0.0f;
    std::string str;
    uint32_t arr_elem_type = 0;
    std::vector<uint64_t> arr;
};

struct GgufEntry {
    std::string name;
    QTensor qt;
};

static bool write_synth_gguf(const std::filesystem::path& path, const std::vector<GgufKv>& kvs,
                             const std::vector<GgufEntry>& entries) {
    auto align32 = [](uint64_t v) -> uint64_t { return (v + 31ull) & ~31ull; };
    std::vector<uint8_t> hdr;
    auto put = [&](const void* p, size_t n) {
        const uint8_t* b = (const uint8_t*) p;
        hdr.insert(hdr.end(), b, b + n);
    };
    auto put_u32 = [&](uint32_t v) { put(&v, 4); };
    auto put_u64 = [&](uint64_t v) { put(&v, 8); };
    auto put_str = [&](const std::string& s) { put_u64(s.size()); put(s.data(), s.size()); };
    put_u32(0x46554747u);
    put_u32(3u);
    put_u64(entries.size());
    put_u64(kvs.size());
    for (const auto& kv : kvs) {
        put_str(kv.key);
        put_u32(kv.type);
        if (kv.type == 4u) put_u32(kv.u32);
        else if (kv.type == 6u) put(&kv.f32, 4);
        else if (kv.type == 8u) put_str(kv.str);
        else if (kv.type == 9u) {
            put_u32(kv.arr_elem_type);
            put_u64(kv.arr.size());
            for (uint64_t v : kv.arr) {
                if (kv.arr_elem_type == 4u) put_u32((uint32_t) v);
                else put_u64(v);
            }
        }
    }
    uint64_t rel = 0;
    std::vector<uint64_t> rels(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        rels[i] = rel;
        put_str(entries[i].name);
        put_u32((uint32_t) entries[i].qt.shape.size());
        for (uint64_t d : entries[i].qt.shape) put_u64(d);
        put_u32(entries[i].qt.type);
        put_u64(rel);
        rel += align32(entries[i].qt.raw.size());
    }
    const uint64_t data_start = align32(hdr.size());
    hdr.resize((size_t) data_start, 0);
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write((const char*) hdr.data(), (std::streamsize) hdr.size());
    std::vector<uint8_t> pad(32, 0);
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& r = entries[i].qt.raw;
        f.write((const char*) r.data(), (std::streamsize) r.size());
        const size_t p = (size_t) (align32(r.size()) - r.size());
        if (p) f.write((const char*) pad.data(), (std::streamsize) p);
    }
    return (bool) f;
}

static inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }

static void matvec(const float* x, const float* w, float* y, int64_t n_in, int64_t n_out) {
    for (int64_t o = 0; o < n_out; ++o) {
        double acc = 0.0;
        const float* wr = w + o * n_in;
        for (int64_t i = 0; i < n_in; ++i) acc += (double) x[i] * (double) wr[i];
        y[o] = (float) acc;
    }
}

static void rms_norm(const float* x, const float* w, float* y, int64_t n, float eps) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += (double) x[i] * (double) x[i];
    const float sc = 1.0f / std::sqrt((float) (ss / (double) n) + eps);
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] * sc * w[i];
}

static void rope_neox_cpu(float* v, int64_t n_rot, int64_t pos, double freq_base) {
    const int64_t half = n_rot / 2;
    for (int64_t i = 0; i < half; ++i) {
        const double theta = (double) pos * std::pow(freq_base, -2.0 * (double) i / (double) n_rot);
        const float c = (float) std::cos(theta);
        const float s = (float) std::sin(theta);
        const float x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

struct CpuModel {
    ModelGeometry g{};
    bool gdn_silu = false;
    std::map<std::string, std::vector<float>> w;

    // Running state for one sequence
    std::vector<std::vector<float>> gdn_conv;    // [n_gdn][C * 3]
    std::vector<std::vector<float>> gdn_state;   // [n_gdn][HV * 128 * 128]
    std::vector<std::vector<std::vector<float>>> k_cache;  // [n_qsa][pos][NKV * HD]
    std::vector<std::vector<std::vector<float>>> v_cache;  // [n_qsa][pos][NKV * HD]

    void reset_state() {
        int64_t ng = 0, nq = 0;
        for (int64_t l = 0; l < g.n_layers; ++l)
            if (strata::core::is_qsa_layer(g, l)) ++nq; else ++ng;
        gdn_conv.assign((size_t) ng, std::vector<float>((size_t) g.ssm_conv_channels * 3, 0.0f));
        gdn_state.assign((size_t) ng, std::vector<float>((size_t) g.ssm_v_heads * 128 * 128, 0.0f));
        k_cache.assign((size_t) nq, {});
        v_cache.assign((size_t) nq, {});
    }

    std::vector<float> step(int32_t tok, int64_t pos) {
        const int64_t N = g.n_embd, HC = g.hc, LR = g.hc_lr, NE = g.n_expert, K = g.n_expert_used;
        const int64_t NFF = g.n_ff, NFF_SH = g.n_ff_shexp, NH = g.n_head, NKV = g.n_head_kv, HD = g.head_dim;
        const int64_t C = g.ssm_conv_channels, HK = g.ssm_k_heads, HV = g.ssm_v_heads, S = g.ssm_state_size;
        const float eps = (float) g.rms_eps;
        const bool has_hc = g.has_hyper_connections();
        const int64_t D = has_hc ? HC * N : N;

        std::vector<float> R((size_t) D, 0.0f);
        const auto& emb = w.at("token_embd.weight");
        if (has_hc) {
            for (int64_t c = 0; c < HC; ++c)
                std::memcpy(R.data() + c * N, emb.data() + (size_t) tok * N, (size_t) N * 4);
        } else {
            std::memcpy(R.data(), emb.data() + (size_t) tok * N, (size_t) N * 4);
        }

        std::vector<float> bo((size_t) N, 0.0f), mixed((size_t) N, 0.0f);
        std::vector<float> inj((size_t) (has_hc ? HC : 1), 0.0f), inj2((size_t) (has_hc ? HC : 1), 0.0f);

        auto gr_read = [&](const std::string& pfx, bool apply, const std::vector<float>& inj_prev,
                           std::vector<float>* inj_out) {
            if (!has_hc) {
                if (apply) for (int64_t d = 0; d < N; ++d) R[d] += bo[d];
                rms_norm(R.data(), w.at(pfx).data(), mixed.data(), N, eps);
                return;
            }
            if (apply) {
                for (int64_t c = 0; c < HC; ++c) {
                    const float gw = 2.0f * sigmoid_f(inj_prev[c] / (float) HC);
                    for (int64_t d = 0; d < N; ++d) R[c * N + d] += bo[d] * gw;
                }
            }
            const auto& wn = w.at(pfx + "norm.weight");
            const auto& wd = w.at(pfx + "down.weight");
            const auto& wu = w.at(pfx + "up.weight");
            std::vector<float> xn((size_t) D);
            for (int64_t c = 0; c < HC; ++c)
                rms_norm(R.data() + c * N, wn.data() + c * N, xn.data() + c * N, N, eps);
            std::vector<float> lo((size_t) LR);
            matvec(xn.data(), wd.data(), lo.data(), D, LR);
            for (int64_t i = 0; i < LR; ++i) lo[i] = silu_f(lo[i] / (float) HC);
            if (inj_out) {
                const auto& wi = w.at(pfx + "inject.weight");
                matvec(xn.data(), wi.data(), inj_out->data(), D, HC);
            }
            std::vector<float> up((size_t) D);
            matvec(lo.data(), wu.data(), up.data(), LR, D);
            std::fill(mixed.begin(), mixed.end(), 0.0f);
            for (int64_t c = 0; c < HC; ++c)
                for (int64_t d = 0; d < N; ++d)
                    mixed[d] += xn[c * N + d] * sigmoid_f(up[c * N + d]);
            for (int64_t d = 0; d < N; ++d) mixed[d] /= (float) HC;
        };

        int64_t gi = 0, qi = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const std::string bp = "blk." + std::to_string(l) + ".";
            gr_read(has_hc ? (bp + "hc_attn_") : (bp + "attn_norm.weight"), l > 0, inj2, has_hc ? &inj : nullptr);

            if (!strata::core::is_qsa_layer(g, l)) {
                std::vector<float> qkv((size_t) C), z((size_t) (HV * S)), alpha((size_t) HV), beta((size_t) HV);
                matvec(mixed.data(), w.at(bp + "attn_qkv.weight").data(), qkv.data(), N, C);
                matvec(mixed.data(), w.at(bp + "attn_gate.weight").data(), z.data(), N, HV * S);
                matvec(mixed.data(), w.at(bp + "ssm_alpha.weight").data(), alpha.data(), N, HV);
                matvec(mixed.data(), w.at(bp + "ssm_beta.weight").data(), beta.data(), N, HV);
                const auto& wdt = w.at(bp + "ssm_dt.bias");
                const auto& wsa = w.at(bp + "ssm_a");
                const auto& wc = w.at(bp + "ssm_conv1d.weight");
                const auto& wnm = w.at(bp + "ssm_norm.weight");
                std::vector<float> gate((size_t) HV), bv((size_t) HV);
                for (int64_t h = 0; h < HV; ++h) {
                    const float v = alpha[h] + wdt[h];
                    const float sp = v > 20.0f ? v : std::log1p(std::exp(v));
                    gate[h] = std::exp(sp * wsa[h]);
                    bv[h] = sigmoid_f(beta[h]);
                }
                auto& hist = gdn_conv[(size_t) gi];
                std::vector<float> hbuf((size_t) C);
                for (int64_t c = 0; c < C; ++c) {
                    const float v0 = hist[c * 3 + 0], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2], x = qkv[c];
                    hist[c * 3 + 0] = v1; hist[c * 3 + 1] = v2; hist[c * 3 + 2] = x;
                    const float sum = v0 * wc[c * 4 + 0] + v1 * wc[c * 4 + 1] + v2 * wc[c * 4 + 2] + x * wc[c * 4 + 3];
                    hbuf[c] = silu_f(sum);
                }
                for (int64_t h = 0; h < 2 * HK; ++h) {
                    double ss = 0.0;
                    for (int64_t d = 0; d < S; ++d) ss += (double) hbuf[h * S + d] * (double) hbuf[h * S + d];
                    const float sc = 1.0f / std::sqrt((float) ss + eps);
                    for (int64_t d = 0; d < S; ++d) hbuf[h * S + d] *= sc;
                }
                auto& st = gdn_state[(size_t) gi];
                std::vector<float> y((size_t) (HV * S));
                const int64_t qk = HK * S;
                const float inv_sqrt_s = 1.0f / std::sqrt((float) S);
                for (int64_t h = 0; h < HV; ++h) {
                    const int64_t qh = h % HK;
                    const float* qh_p = hbuf.data() + qh * S;
                    const float* kh_p = hbuf.data() + qk + qh * S;
                    const float* vh_p = hbuf.data() + 2 * qk + h * S;
                    float* st_h = st.data() + h * S * S;  // [r][col]
                    std::vector<float> oc((size_t) S, 0.0f);
                    for (int64_t col = 0; col < S; ++col) {
                        double kv = 0.0;
                        for (int64_t r = 0; r < S; ++r) kv += (double) st_h[r * S + col] * (double) kh_p[r];
                        const float delta = (vh_p[col] - gate[h] * (float) kv) * bv[h];
                        double o = 0.0;
                        for (int64_t r = 0; r < S; ++r) {
                            const float nv = gate[h] * st_h[r * S + col] + kh_p[r] * delta;
                            st_h[r * S + col] = nv;
                            o += (double) nv * (double) qh_p[r];
                        }
                        oc[col] = (float) o * inv_sqrt_s;
                    }
                    double ss = 0.0;
                    for (int64_t col = 0; col < S; ++col) ss += (double) oc[col] * (double) oc[col];
                    const float sc = 1.0f / std::sqrt((float) (ss / (double) S) + eps);
                    for (int64_t col = 0; col < S; ++col) {
                        const float zv = z[h * S + col];
                        const float gv = gdn_silu ? silu_f(zv) : sigmoid_f(zv);
                        y[h * S + col] = oc[col] * sc * wnm[col] * gv;
                    }
                }
                for (float& sv : st) sv = bf16_to_f32(f32_to_bf16(sv));   // match CompositionHook::Config::gdn_bf16=true
                matvec(y.data(), w.at(bp + "ssm_out.weight").data(), bo.data(), HV * S, N);
                ++gi;
            } else {
                std::vector<float> kcur((size_t) (NKV * HD)), vcur((size_t) (NKV * HD)), qfull((size_t) (NH * 2 * HD));
                matvec(mixed.data(), w.at(bp + "attn_k.weight").data(), kcur.data(), N, NKV * HD);
                matvec(mixed.data(), w.at(bp + "attn_v.weight").data(), vcur.data(), N, NKV * HD);
                matvec(mixed.data(), w.at(bp + "attn_q.weight").data(), qfull.data(), N, NH * 2 * HD);
                const auto& wkn = w.at(bp + "attn_k_norm.weight");
                const auto& wqn = w.at(bp + "attn_q_norm.weight");
                for (int64_t h = 0; h < NKV; ++h) {
                    rms_norm(kcur.data() + h * HD, wkn.data(), kcur.data() + h * HD, HD, eps);
                    rope_neox_cpu(kcur.data() + h * HD, g.n_rot, pos, g.rope_freq_base);
                }
                k_cache[(size_t) qi].push_back(kcur);
                v_cache[(size_t) qi].push_back(vcur);
                std::vector<float> aout((size_t) (NH * HD), 0.0f);
                const int64_t G = NH / NKV;
                const float inv_sqrt_hd = 1.0f / std::sqrt((float) HD);
                const size_t n_kv = k_cache[(size_t) qi].size();
                for (int64_t h = 0; h < NH; ++h) {
                    const int64_t kvh = h / G;
                    std::vector<float> qh((size_t) HD);
                    std::memcpy(qh.data(), qfull.data() + h * 2 * HD, (size_t) HD * 4);
                    rms_norm(qh.data(), wqn.data(), qh.data(), HD, eps);
                    rope_neox_cpu(qh.data(), g.n_rot, pos, g.rope_freq_base);
                    std::vector<float> sc(n_kv);
                    float mx = -1e30f;
                    for (size_t p = 0; p < n_kv; ++p) {
                        double dot = 0.0;
                        const float* kp = k_cache[(size_t) qi][p].data() + kvh * HD;
                        for (int64_t d = 0; d < HD; ++d) dot += (double) qh[d] * (double) kp[d];
                        sc[p] = (float) dot * inv_sqrt_hd;
                        if (sc[p] > mx) mx = sc[p];
                    }
                    double sum = 0.0;
                    for (size_t p = 0; p < n_kv; ++p) { sc[p] = std::exp(sc[p] - mx); sum += sc[p]; }
                    const float* gate_h = qfull.data() + h * 2 * HD + HD;
                    for (int64_t d = 0; d < HD; ++d) {
                        double acc = 0.0;
                        for (size_t p = 0; p < n_kv; ++p)
                            acc += (sc[p] / sum) * (double) v_cache[(size_t) qi][p][kvh * HD + d];
                        aout[h * HD + d] = (float) acc * sigmoid_f(gate_h[d]);
                    }
                }
                matvec(aout.data(), w.at(bp + "attn_output.weight").data(), bo.data(), NH * HD, N);
                ++qi;
            }

            gr_read(has_hc ? (bp + "hc_ffn_") : (bp + "post_attention_norm.weight"), true, inj, has_hc ? &inj2 : nullptr);

            // Router + top-K
            std::vector<float> rl((size_t) NE);
            matvec(mixed.data(), w.at(bp + "ffn_gate_inp.weight").data(), rl.data(), N, NE);
            float rmx = rl[0];
            for (int64_t e = 1; e < NE; ++e) if (rl[e] > rmx) rmx = rl[e];
            std::vector<double> rp((size_t) NE);
            double rsum = 0.0;
            for (int64_t e = 0; e < NE; ++e) { rp[e] = std::exp((double) rl[e] - (double) rmx); rsum += rp[e]; }
            for (int64_t e = 0; e < NE; ++e) rp[e] /= rsum;
            std::vector<int64_t> ord((size_t) NE);
            std::iota(ord.begin(), ord.end(), 0);
            std::stable_sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) { return rp[a] > rp[b]; });
            double wsum = 0.0;
            for (int64_t k = 0; k < K; ++k) wsum += rp[ord[k]];
            const double denom = std::max(wsum, std::ldexp(1.0, -14));

            // Routed experts
            std::fill(bo.begin(), bo.end(), 0.0f);
            const auto& wg_e = w.at(bp + "ffn_gate_exps.weight");
            const auto& wu_e = w.at(bp + "ffn_up_exps.weight");
            const auto& wd_e = w.at(bp + "ffn_down_exps.weight");
            std::vector<float> hg((size_t) NFF), hu((size_t) NFF), hh((size_t) NFF), hd((size_t) N);
            for (int64_t k = 0; k < K; ++k) {
                const int64_t e = ord[k];
                const float rw = (float) (rp[e] / denom);
                matvec(mixed.data(), wg_e.data() + (size_t) e * N * NFF, hg.data(), N, NFF);
                matvec(mixed.data(), wu_e.data() + (size_t) e * N * NFF, hu.data(), N, NFF);
                for (int64_t i = 0; i < NFF; ++i) hh[i] = silu_f(hg[i]) * hu[i];
                matvec(hh.data(), wd_e.data() + (size_t) e * NFF * N, hd.data(), NFF, N);
                for (int64_t d = 0; d < N; ++d) bo[d] += rw * hd[d];
            }

            // Shared expert
            std::vector<float> shg((size_t) NFF_SH), shu((size_t) NFF_SH), shh((size_t) NFF_SH), shd((size_t) N);
            matvec(mixed.data(), w.at(bp + "ffn_gate_shexp.weight").data(), shg.data(), N, NFF_SH);
            matvec(mixed.data(), w.at(bp + "ffn_up_shexp.weight").data(), shu.data(), N, NFF_SH);
            for (int64_t i = 0; i < NFF_SH; ++i) shh[i] = silu_f(shg[i]) * shu[i];
            matvec(shh.data(), w.at(bp + "ffn_down_shexp.weight").data(), shd.data(), NFF_SH, N);
            float sg_logit = 0.0f;
            matvec(mixed.data(), w.at(bp + "ffn_gate_inp_shexp.weight").data(), &sg_logit, N, 1);
            const float sg = sigmoid_f(sg_logit);
            for (int64_t d = 0; d < N; ++d) bo[d] += sg * shd[d];

            if (l + 1 == g.n_layers) {
                if (has_hc) {
                    for (int64_t c = 0; c < HC; ++c) {
                        const float gw = 2.0f * sigmoid_f(inj2[c] / (float) HC);
                        for (int64_t d = 0; d < N; ++d) R[c * N + d] += bo[d] * gw;
                    }
                } else {
                    for (int64_t d = 0; d < N; ++d) R[d] += bo[d];
                }
            }
        }

        gr_read(has_hc ? "output_hc_" : "output_norm.weight", false, inj2, nullptr);
        std::vector<float> logits((size_t) g.n_vocab);
        matvec(mixed.data(), w.at("output.weight").data(), logits.data(), N, g.n_vocab);
        return logits;
    }
};

static bool build_synth_model(const std::filesystem::path& gguf_path, bool is_q36, CpuModel& ref,
                              bool add_mtp_layer = false, int64_t override_n_head = 0,
                              int64_t override_n_embd = 0, int64_t active_vocab_rows = 0) {
    const int64_t N = override_n_embd > 0 ? override_n_embd : 2048;
    const int64_t NFF = 512, NFF_SH = 512, NE = 16, K = 8, NV = 256;
    const int64_t NH = override_n_head > 0 ? override_n_head : 16, NKV = 2, HD = 256, NROT = 64;
    const int64_t HK = 16, HV = 32, S = 128, DCONV = 4;
    const int64_t C = 2 * HK * S + HV * S;  // 8192
    const int64_t ZV = HV * S;               // 4096
    const int64_t NL = 4;
    const int64_t HC = is_q36 ? 0 : 4;
    const int64_t LR = is_q36 ? 0 : 256;
    const double rope_base = is_q36 ? 10000000.0 : 1000000.0;
    const std::string arch = is_q36 ? "qwen35moe" : "qwen4exp";
    const std::string pfx = arch + ".";

    std::vector<GgufKv> kvs = {
        {"general.alignment", 4u, 32u, 0.0f, ""},
        {"general.architecture", 8u, 0u, 0.0f, arch},
        {pfx + "block_count", 4u, (uint32_t) (NL + (add_mtp_layer ? 1 : 0)), 0.0f, ""},
        {pfx + "embedding_length", 4u, (uint32_t) N, 0.0f, ""},
        {pfx + "feed_forward_length", 4u, (uint32_t) NFF, 0.0f, ""},
        {pfx + "expert_feed_forward_length", 4u, (uint32_t) NFF, 0.0f, ""},
        {pfx + "expert_shared_feed_forward_length", 4u, (uint32_t) NFF_SH, 0.0f, ""},
        {pfx + "expert_count", 4u, (uint32_t) NE, 0.0f, ""},
        {pfx + "expert_used_count", 4u, (uint32_t) K, 0.0f, ""},
        {pfx + "attention.head_count", 4u, (uint32_t) NH, 0.0f, ""},
        {pfx + "attention.head_count_kv", 4u, (uint32_t) NKV, 0.0f, ""},
        {pfx + "attention.key_length", 4u, (uint32_t) HD, 0.0f, ""},
        {pfx + "attention.value_length", 4u, (uint32_t) HD, 0.0f, ""},
        {pfx + "attention.layer_norm_rms_epsilon", 6u, 0u, 1e-6f, ""},
        {pfx + "rope.dimension_count", 4u, (uint32_t) NROT, 0.0f, ""},
        {pfx + "rope.freq_base", 6u, 0u, (float) rope_base, ""},
        {pfx + "full_attention_interval", 4u, 4u, 0.0f, ""},
        {pfx + "ssm.conv_kernel", 4u, (uint32_t) DCONV, 0.0f, ""},
        {pfx + "ssm.state_size", 4u, (uint32_t) S, 0.0f, ""},
        {pfx + "ssm.group_count", 4u, (uint32_t) HK, 0.0f, ""},
        {pfx + "ssm.time_step_rank", 4u, (uint32_t) HV, 0.0f, ""},
        {pfx + "ssm.inner_size", 4u, (uint32_t) ZV, 0.0f, ""},
        {pfx + "context_length", 4u, 262144u, 0.0f, ""},
    };
    if (is_q36) kvs.push_back({pfx + "nextn_predict_layers", 4u, add_mtp_layer ? 1u : 0u, 0.0f, ""});
    if (!is_q36) {
        kvs.push_back({pfx + "hyper_connection.count", 4u, (uint32_t) HC, 0.0f, ""});
        kvs.push_back({pfx + "hyper_connection.low_rank", 4u, (uint32_t) LR, 0.0f, ""});
        kvs.push_back({pfx + "attention.indexer.head_count", 4u, 4u, 0.0f, ""});
        kvs.push_back({pfx + "attention.indexer.key_length", 4u, 128u, 0.0f, ""});
        kvs.push_back({pfx + "attention.indexer.block_size", 4u, 4u, 0.0f, ""});
        kvs.push_back({pfx + "attention.indexer.top_k", 4u, 2048u, 0.0f, ""});
    }

    std::vector<GgufEntry> entries;
    ref = CpuModel{};
    ref.gdn_silu = is_q36;
    uint64_t seed = is_q36 ? 0x3600001ull : 0x4000001ull;
    auto add = [&](const std::string& name, QTensor qt, bool store_ref = true) {
        if (store_ref) ref.w[name] = qt.f32;
        entries.push_back({name, std::move(qt)});
    };

    // Minimal refusal-test GGUFs don't need full layer weights — only metadata + token_embd/output.
    if (override_n_head > 0 || override_n_embd > 0) {
        add("token_embd.weight", make_q8_0(N, NV, seed++, 0.2f), false);
        add("output.weight", make_q8_0(N, NV, seed++, 0.2f), false);
        return write_synth_gguf(gguf_path, kvs, entries);
    }

    add("token_embd.weight", make_q8_0(N, NV, seed++, 0.40f));
    {
        QTensor out_w = make_q8_0(N, NV, seed++, 0.15f);
        if (active_vocab_rows > 0 && active_vocab_rows < NV) {
            const size_t row_raw = (size_t) (N / 32) * 34u;
            std::memset(out_w.raw.data() + (size_t) active_vocab_rows * row_raw, 0,
                        (size_t) (NV - active_vocab_rows) * row_raw);
            std::fill(out_w.f32.begin() + (std::ptrdiff_t) (active_vocab_rows * N), out_w.f32.end(), 0.0f);
        }
        add("output.weight", std::move(out_w));
    }
    if (is_q36) {
        add("output_norm.weight", make_f32({(uint64_t) N}, seed++, 0.8f, 1.2f));
    } else {
        add("output_hc_norm.weight", make_f32({(uint64_t) (HC * N)}, seed++, 0.8f, 1.2f));
        add("output_hc_down.weight", make_f32({(uint64_t) (HC * N), (uint64_t) LR}, seed++, -0.05f, 0.05f, true));
        add("output_hc_up.weight", make_f32({(uint64_t) LR, (uint64_t) (HC * N)}, seed++, -0.05f, 0.05f, true));
    }

    for (int64_t l = 0; l < NL; ++l) {
        const std::string bp = "blk." + std::to_string(l) + ".";
        if (is_q36) {
            add(bp + "attn_norm.weight", make_f32({(uint64_t) N}, seed++, 0.8f, 1.2f));
            add(bp + "post_attention_norm.weight", make_f32({(uint64_t) N}, seed++, 0.8f, 1.2f));
        } else {
            for (const char* p : {"hc_attn_", "hc_ffn_"}) {
                add(bp + p + "norm.weight", make_f32({(uint64_t) (HC * N)}, seed++, 0.8f, 1.2f));
                add(bp + p + "down.weight", make_f32({(uint64_t) (HC * N), (uint64_t) LR}, seed++, -0.04f, 0.04f, true));
                add(bp + p + "up.weight", make_f32({(uint64_t) LR, (uint64_t) (HC * N)}, seed++, -0.04f, 0.04f, true));
                add(bp + p + "inject.weight", make_f32({(uint64_t) (HC * N), (uint64_t) HC}, seed++, -0.04f, 0.04f, true));
            }
        }
        const bool qsa = ((l + 1) % 4 == 0);
        if (!qsa) {
            add(bp + "attn_qkv.weight", make_q8_0(N, C, seed++, 0.025f));
            add(bp + "attn_gate.weight", make_q8_0(N, ZV, seed++, 0.03f));
            add(bp + "ssm_out.weight", make_q8_0(ZV, N, seed++, 0.025f));
            add(bp + "ssm_alpha.weight", make_f32({(uint64_t) N, (uint64_t) HV}, seed++, -0.025f, 0.025f, true));
            add(bp + "ssm_beta.weight", make_f32({(uint64_t) N, (uint64_t) HV}, seed++, -0.025f, 0.025f, true));
            add(bp + "ssm_conv1d.weight", make_f32({(uint64_t) DCONV, (uint64_t) C}, seed++, -0.25f, 0.25f));
            add(bp + "ssm_norm.weight", make_f32({(uint64_t) S}, seed++, 0.8f, 1.2f));
            add(bp + "ssm_dt.bias", make_f32({(uint64_t) HV}, seed++, -0.5f, 0.5f));
            add(bp + "ssm_a", make_f32({(uint64_t) HV}, seed++, -0.6f, -0.1f));
        } else {
            add(bp + "attn_q.weight", make_q8_0(N, NH * 2 * HD, seed++, 0.025f));
            add(bp + "attn_k.weight", make_q8_0(N, NKV * HD, seed++, 0.025f));
            add(bp + "attn_v.weight", make_q8_0(N, NKV * HD, seed++, 0.025f));
            add(bp + "attn_output.weight", make_q8_0(NH * HD, N, seed++, 0.025f));
            add(bp + "attn_q_norm.weight", make_f32({(uint64_t) HD}, seed++, 0.8f, 1.2f));
            add(bp + "attn_k_norm.weight", make_f32({(uint64_t) HD}, seed++, 0.8f, 1.2f));
            if (!is_q36) {
                add(bp + "indexer.k_proj.weight", make_f32({(uint64_t) N, 128u}, seed++, -0.025f, 0.025f, true));
                add(bp + "indexer.q_proj.weight", make_f32({(uint64_t) N, 512u}, seed++, -0.025f, 0.025f, true));
                add(bp + "indexer.k_norm.weight", make_f32({128u}, seed++, 0.8f, 1.2f));
                add(bp + "indexer.q_norm.weight", make_f32({128u}, seed++, 0.8f, 1.2f));
            }
        }
        add(bp + "ffn_gate_inp.weight", make_f32({(uint64_t) N, (uint64_t) NE}, seed++, -0.025f, 0.025f, true));
        add(bp + "ffn_gate_inp_shexp.weight", make_f32({(uint64_t) N}, seed++, -0.025f, 0.025f, true));
        add(bp + "ffn_gate_shexp.weight", make_q8_0(N, NFF_SH, seed++, 0.025f));
        add(bp + "ffn_up_shexp.weight", make_q8_0(N, NFF_SH, seed++, 0.025f));
        add(bp + "ffn_down_shexp.weight", make_q8_0(NFF_SH, N, seed++, 0.025f));
        // Mixed K-quant routed experts matching real UD-Q4_K_XL (Q4_K/Q5_K gate/up + Q5_K/Q6_K down).
        if ((l & 1) == 0) {
            add(bp + "ffn_gate_exps.weight", make_q4_k(N, NFF, NE, seed++, 0.025f));
            add(bp + "ffn_up_exps.weight", make_q4_k(N, NFF, NE, seed++, 0.025f));
            add(bp + "ffn_down_exps.weight", make_q5_k(NFF, N, NE, seed++, 0.025f));
        } else {
            add(bp + "ffn_gate_exps.weight", make_q5_k(N, NFF, NE, seed++, 0.025f));
            add(bp + "ffn_up_exps.weight", make_q5_k(N, NFF, NE, seed++, 0.025f));
            add(bp + "ffn_down_exps.weight", make_q6_k(NFF, N, NE, seed++, 0.025f));
        }
    }

    // Catch 1 proof: trailing MTP layer blk.4.* with MTP-specific tensors & BF16 weights that MUST be skipped.
    if (add_mtp_layer) {
        const std::string mp = "blk." + std::to_string(NL) + ".";
        add(mp + "nextn.eh_proj.weight", make_q8_0(2 * N, N, seed++, 0.01f), false);
        add(mp + "nextn.enorm.weight", make_f32({(uint64_t) N}, seed++, 0.9f, 1.1f), false);
        add(mp + "nextn.hnorm.weight", make_f32({(uint64_t) N}, seed++, 0.9f, 1.1f), false);
        add(mp + "attn_norm.weight", make_f32({(uint64_t) N}, seed++, 0.9f, 1.1f), false);
        add(mp + "ffn_gate_inp.weight", make_f32({(uint64_t) N, (uint64_t) NE}, seed++, -0.05f, 0.05f, true), false);
        add(mp + "ffn_gate_exps.weight", make_q4_k(N, NFF, NE, seed++, 0.05f), false);
        add(mp + "ffn_up_exps.weight", make_q4_k(N, NFF, NE, seed++, 0.05f), false);
        add(mp + "ffn_down_exps.weight", make_q5_k(NFF, N, NE, seed++, 0.05f), false);
    }

    return write_synth_gguf(gguf_path, kvs, entries);
}

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return std::sqrt(num / std::max(den, 1e-12));
}

static int argmax_f(const std::vector<float>& v) {
    int best = 0;
    for (int i = 1; i < (int) v.size(); ++i) if (v[(size_t) i] > v[(size_t) best]) best = i;
    return best;
}

}  // namespace m10b_synth

static void test_m10_multimodel_exec() {
    sync_check("[m10 multimodel_exec]");
    std::printf("[m10 multimodel_exec]\n");
    std::string err;

    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "hg_m10b_multimodel_exec";
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::create_directories(tmp, ec);

    // 1. Direct GPU parity check on native_router_topk(256, 8) (compiled Qwen3.6/Qwen4-35B router kernel).
    {
        CHECK(strata::kernels::native_router_topk_supported(256, 8), "native_router_topk_supported(256, 8)");
        const int n_tok = 4, NE = 256, K = 8;
        std::vector<float> h_log((size_t) n_tok * NE);
        m10b_synth::Rng rng(0x2568001ull);
        for (float& v : h_log) v = rng.uniform(-3.0f, 3.0f);
        float *d_log = nullptr, *d_w = nullptr;
        int32_t* d_ids = nullptr;
        cudaStream_t st = nullptr;
        CHECK(cudaStreamCreate(&st) == cudaSuccess, "router256 stream");
        CHECK(cudaMalloc(&d_log, h_log.size() * 4) == cudaSuccess &&
              cudaMalloc(&d_ids, (size_t) n_tok * K * 4) == cudaSuccess &&
              cudaMalloc(&d_w, (size_t) n_tok * K * 4) == cudaSuccess, "router256 alloc");
        CHECK(cudaMemcpy(d_log, h_log.data(), h_log.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "router256 H2D");
        strata::kernels::native_router_topk(d_log, d_ids, d_w, NE, K, n_tok, (void*) st);
        std::vector<int32_t> h_ids((size_t) n_tok * K);
        std::vector<float> h_w((size_t) n_tok * K);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
              cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
              cudaMemcpy(h_w.data(), d_w, h_w.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "router256 D2H");
        for (int t = 0; t < n_tok; ++t) {
            const float* row = h_log.data() + t * NE;
            float mx = row[0];
            for (int e = 1; e < NE; ++e) if (row[e] > mx) mx = row[e];
            std::vector<double> p(NE);
            double s = 0.0;
            for (int e = 0; e < NE; ++e) { p[e] = std::exp((double) row[e] - (double) mx); s += p[e]; }
            for (int e = 0; e < NE; ++e) p[e] /= s;
            std::vector<int> ord(NE);
            std::iota(ord.begin(), ord.end(), 0);
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return p[a] > p[b]; });
            double ws = 0.0;
            for (int k = 0; k < K; ++k) ws += p[ord[k]];
            const double den = std::max(ws, std::ldexp(1.0, -14));
            for (int k = 0; k < K; ++k) {
                CHECK(h_ids[(size_t) t * K + k] == ord[k], "router256 id mismatch t=%d k=%d", t, k);
                CHECK(std::fabs((double) h_w[(size_t) t * K + k] - p[ord[k]] / den) < 1e-5,
                      "router256 weight mismatch t=%d k=%d", t, k);
            }
        }
        cudaFree(d_log); cudaFree(d_ids); cudaFree(d_w); cudaStreamDestroy(st);
    }

    // Helper to execute a full multi-feature verification suite on either Qwen3.6 (is_q36=true) or Qwen4-35B (false).
    auto run_model_suite = [&](bool is_q36, const char* tag) {
        const std::filesystem::path gguf_path = tmp / (std::string(tag) + ".gguf");
        m10b_synth::CpuModel ref;
        CHECK(m10b_synth::build_synth_model(gguf_path, is_q36, ref, is_q36), "%s: build_synth_model", tag);

        ModelCore mc;
        ModelCore::Config mcfg;
        mcfg.native_shards = {gguf_path.string()};
        mcfg.threads = 4;
        mcfg.include_ple_key = false;
        mcfg.host_expert_mode = ModelCore::HostExpertMode::kArena;
        CHECK(mc.open(mcfg, err), "%s: ModelCore::open failed: %s", tag, err.c_str());
        if (!mc.loaded()) return;

        const auto& g = mc.geometry();
        const auto& rg = mc.runtime_geometry();
        ref.g = g;
        CHECK(g.family == (is_q36 ? strata::ModelFamily::Qwen35Moe : strata::ModelFamily::Qwen4Exp),
              "%s: unexpected family", tag);
        CHECK(rg.n_layers == 4 && rg.n_gdn_layers == 3 && rg.n_kv_layers == 1, "%s: layer counts", tag);
        CHECK(rg.has_hc == !is_q36 && rg.has_indexer == !is_q36 && rg.gdn_silu_gate == is_q36,
              "%s: runtime geometry flags", tag);
        if (is_q36) {
            // Catch 1 proof: trailing MTP blk.4.* tensors must NOT be in WeightTable.
            CHECK(mc.weights().find("blk.4.attn_norm.weight") == nullptr &&
                  mc.weights().find("blk.4.nextn.eh_proj.weight") == nullptr,
                  "%s: MTP blk.4.* leaked into WeightTable", tag);
        }

        // Open untouched core pools sized purely from model geometry.
        VramPool pool;
        const int64_t pool_mib = 128;
        CHECK(pool.open(pool_mib << 20, 0, err), "%s: VramPool::open: %s", tag, err.c_str());
        const KvPageGeometry geo = KvPageGeometry::for_model(g, 64, err);
        CHECK(err.empty(), "%s: KvPageGeometry::for_model: %s", tag, err.c_str());
        CHECK(geo.comp_active(kCompIdx) == !is_q36, "%s: kCompIdx active mismatch", tag);

        PagedKvPool kv;
        CHECK(kv.open(geo, pool, 64, err), "%s: PagedKvPool::open: %s", tag, err.c_str());
        StreamStatePool states;
        CHECK(states.open(g, pool, err, true), "%s: StreamStatePool::open: %s", tag, err.c_str());

        CompositionHook hook;
        CompositionHook::Config hcfg;
        hcfg.max_cells = 512;
        hcfg.gdn_bf16 = true;
        hcfg.use_hits = false;
        hcfg.pool_threads = 4;
        hcfg.native_gguf = gguf_path.string();
        CHECK(hook.open(mc, kv, states, hcfg, err), "%s: CompositionHook::open: %s", tag, err.c_str());

        WideBatchExecutor ex;
        std::vector<LayerHook*> hooks((size_t) g.n_layers, &hook);
        CHECK(ex.open((int) g.n_layers, hooks, err), "%s: WideBatchExecutor::open: %s", tag, err.c_str());
        hook.set_exec_stream(ex.stream());

        const int64_t NV = g.n_vocab;
        auto run_decode_tokens = [&](int64_t sid, const std::vector<int32_t>& toks,
                                     std::vector<PageId>& pages, std::vector<std::vector<float>>& out_logits,
                                     int64_t start_pos = 0) {
            for (size_t i = 0; i < toks.size(); ++i) {
                const int64_t pos = start_pos + (int64_t) i;
                if (pos % geo.page_tokens == 0) {
                    const int64_t lp = pos / geo.page_tokens;
                    while ((int64_t) pages.size() < (lp + 1) * geo.n_qsa_layers) {
                        const PageId p = kv.alloc_page((int) (pages.size() % geo.n_qsa_layers));
                        CHECK(p != kNoPage, "%s: kv.alloc_page", tag);
                        pages.push_back(p);
                    }
                    CHECK(hook.update_pages(sid, pages, err, ex.stream()), "%s: update_pages: %s", tag, err.c_str());
                }
                CompositionHook::WindowRow wr{};
                wr.stream_id = sid; wr.token = toks[i]; wr.pos = pos; wr.first = (pos == 0); wr.need_logits = true;
                StepRow sr{};
                sr.stream_id = sid; sr.tokens = 1; sr.prefix_cells = pos; sr.decode = true;
                StepBatch batch; batch.rows = {sr};
                WideBatchExecutor::Stats st;
                CHECK(hook.begin_window({wr}, ex.stream(), err), "%s: begin_window: %s", tag, err.c_str());
                CHECK(ex.run(batch, StreamDeviceTable{}, st, err), "%s: ex.run: %s", tag, err.c_str());
                CHECK(hook.finish_window({wr}, ex.stream(), err), "%s: finish_window: %s", tag, err.c_str());
                CHECK(cudaStreamSynchronize(ex.stream()) == cudaSuccess, "%s: sync", tag);
                std::vector<float> lg((size_t) NV);
                CHECK(cudaMemcpy(lg.data(), hook.logits_row(0), (size_t) NV * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
                      "%s: logits D2H", tag);
                out_logits.push_back(std::move(lg));
            }
        };

        // (a) Independent FP32 CPU reference parity over 8 tokens (also exercises §337 CUDA graph capture + replay).
        const std::vector<int32_t> short_toks = {7, 42, 13, 199, 5, 88, 127, 201};
        std::vector<PageId> s0_pages;
        CHECK(hook.bind_stream(0, {}, err), "%s: bind_stream(0): %s", tag, err.c_str());
        std::vector<std::vector<float>> gpu_short;
        run_decode_tokens(0, short_toks, s0_pages, gpu_short);

        ref.reset_state();
        double max_rl2 = 0.0, min_cos = 1.0;
        int greedy_matches = 0;
        for (size_t i = 0; i < short_toks.size(); ++i) {
            const auto cpu_lg = ref.step(short_toks[i], (int64_t) i);
            const double rl2 = m10b_synth::rel_l2(gpu_short[i], cpu_lg);
            if (rl2 > max_rl2) max_rl2 = rl2;
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t j = 0; j < cpu_lg.size(); ++j) {
                dot += (double) gpu_short[i][j] * (double) cpu_lg[j];
                na += (double) gpu_short[i][j] * (double) gpu_short[i][j];
                nb += (double) cpu_lg[j] * (double) cpu_lg[j];
            }
            const double cos_sim = dot / std::sqrt(std::max(na * nb, 1e-24));
            if (cos_sim < min_cos) min_cos = cos_sim;
            const int g_arg = m10b_synth::argmax_f(gpu_short[i]);
            const int c_arg = m10b_synth::argmax_f(cpu_lg);
            if (g_arg == c_arg) ++greedy_matches;
            const double rms = std::sqrt(nb / (double) cpu_lg.size());
            const double gap = (double) cpu_lg[(size_t) c_arg] - (double) cpu_lg[(size_t) g_arg];
            CHECK(rl2 < 0.03 && cos_sim > 0.999,
                  "%s: CPU-vs-GPU rel_l2=%.4f cos=%.6f at tok %zu (max_rl2 0.03, min_cos 0.999)",
                  tag, rl2, cos_sim, i);
            CHECK(g_arg == c_arg || gap < 0.05 * rms,
                  "%s: greedy mismatch beyond near-tie at tok %zu (gpu=%d cpu=%d gap=%.5f rms=%.5f rl2=%.4f)",
                  tag, i, g_arg, c_arg, gap, rms, rl2);
        }
        CHECK(greedy_matches >= 6, "%s: greedy_matches=%d/8 (< 6)", tag, greedy_matches);
        const auto cen = hook.census();
        CHECK(cen.captures > 0 && cen.replays > 0 && cen.wait_nodes == 0 && cen.batch_memop_nodes == 0 &&
              cen.repatch_failures == 0,
              "%s: §337 graph census cap=%lld rep=%lld wait=%lld spin=%lld repatch_fail=%lld",
              tag, (long long) cen.captures, (long long) cen.replays, (long long) cen.wait_nodes,
              (long long) cen.batch_memop_nodes, (long long) cen.repatch_failures);
        hook.unbind_stream(0);
        for (PageId p : s0_pages) kv.release_page(p);
        s0_pages.clear();

        // (b) BulkPrefillPass (70 tokens > 64-token page boundary) vs token-by-token decode.
        std::vector<int32_t> long_toks(70);
        for (size_t i = 0; i < long_toks.size(); ++i) long_toks[i] = (int32_t) ((i * 37 + 11) % NV);

        std::vector<PageId> dec_pages;
        CHECK(hook.bind_stream(1, {}, err), "%s: bind_stream(1): %s", tag, err.c_str());
        std::vector<std::vector<float>> dec_long;
        run_decode_tokens(1, long_toks, dec_pages, dec_long);

        std::vector<PageId> pf_pages;
        for (int64_t lp = 0; lp < 2; ++lp) {
            for (int64_t qi = 0; qi < geo.n_qsa_layers; ++qi) {
                const PageId p = kv.alloc_page((int) qi);
                CHECK(p != kNoPage, "%s: pf kv.alloc_page", tag);
                pf_pages.push_back(p);
            }
        }
        CHECK(hook.bind_stream(2, pf_pages, err), "%s: bind_stream(2): %s", tag, err.c_str());
        CHECK(hook.bulk_open(128, err), "%s: bulk_open: %s", tag, err.c_str());
        struct BulkCb {
            int64_t nv;
            std::vector<float> last_logits;
            bool called = false;
        } cb{NV, std::vector<float>((size_t) NV, 0.0f), false};
        auto on_lg = [](void* ctx, int64_t, const float* lg) {
            BulkCb* c = (BulkCb*) ctx;
            cudaMemcpy(c->last_logits.data(), lg, (size_t) c->nv * 4, cudaMemcpyDeviceToHost);
            c->called = true;
        };
        CHECK(hook.bulk_prefill(2, long_toks.data(), (int64_t) long_toks.size(), 0, ex.stream(), err, 0, on_lg, &cb),
              "%s: bulk_prefill: %s", tag, err.c_str());
        CHECK(cb.called, "%s: bulk_prefill logits callback did not fire", tag);
        const double pf_rl2 = m10b_synth::rel_l2(cb.last_logits, dec_long.back());
        CHECK(pf_rl2 < 0.03 && m10b_synth::argmax_f(cb.last_logits) == m10b_synth::argmax_f(dec_long.back()),
              "%s: bulk_prefill vs decode mismatch rl2=%.4f (pf=%d dec=%d)",
              tag, pf_rl2, m10b_synth::argmax_f(cb.last_logits), m10b_synth::argmax_f(dec_long.back()));
        CHECK(hook.bulk_close(ex.stream(), err), "%s: bulk_close: %s", tag, err.c_str());

        // (c) BasinKV host spill of page 0 + StateIO checkpoint/restore + HOST=true decode at pos 70 (both families!).
        BasinKvHostArena basin;
        CHECK(basin.open(geo, 32ll << 20, err, true), "%s: BasinKV::open: %s", tag, err.c_str());
        hook.set_basin_kv(&basin);
        const uint64_t key0 = PrefixRadixIndex::seal_key(0, long_toks.data(), geo.page_tokens);
        long long hslot = -1;
        uint64_t hgen = 0;
        bool hit0 = false;
        CHECK(basin.find_or_alloc(key0, hslot, hgen, hit0) && hslot >= 0 && !hit0, "%s: BasinKV find_or_alloc", tag);
        std::vector<PageId> page0_vram(pf_pages.begin(), pf_pages.begin() + geo.n_qsa_layers);
        CHECK(basin.copy_page_from_kv(kv, page0_vram.data(), hslot, (void*) ex.stream(), err),
              "%s: BasinKV copy_page_from_kv: %s", tag, err.c_str());
        CHECK(basin.publish_key(key0, hslot, hgen), "%s: BasinKV publish_key", tag);
        CHECK(cudaStreamSynchronize(ex.stream()) == cudaSuccess, "%s: BasinKV sync", tag);

        // Spill page 0 of stream 2 into BasinKV, free its VRAM page, and decode token 70 on BOTH stream 1 (VRAM) and stream 2 (HOST=true).
        std::vector<PageId> s2_pages = pf_pages;
        for (int64_t qi = 0; qi < geo.n_qsa_layers; ++qi) {
            kv.release_page(s2_pages[(size_t) qi]);
            s2_pages[(size_t) qi] = kNoPage;
        }
        std::vector<int32_t> host_slots = {(int32_t) hslot, -1};
        CHECK(hook.update_pages_basin(2, s2_pages, host_slots, err, ex.stream()),
              "%s: update_pages_basin: %s", tag, err.c_str());

        const int32_t tok70 = 77;
        std::vector<std::vector<float>> vram70, basin70;
        run_decode_tokens(1, {tok70}, dec_pages, vram70, 70);
        // Stream 2 already has page 1 mapped; decode token 70 through BasinKV HOST=true.
        {
            CompositionHook::WindowRow wr{};
            wr.stream_id = 2; wr.token = tok70; wr.pos = 70; wr.first = false; wr.need_logits = true;
            StepRow sr{}; sr.stream_id = 2; sr.tokens = 1; sr.prefix_cells = 70; sr.decode = true;
            StepBatch batch; batch.rows = {sr};
            WideBatchExecutor::Stats st;
            CHECK(hook.begin_window({wr}, ex.stream(), err), "%s: basin begin_window: %s", tag, err.c_str());
            CHECK(ex.run(batch, StreamDeviceTable{}, st, err), "%s: basin ex.run: %s", tag, err.c_str());
            CHECK(hook.finish_window({wr}, ex.stream(), err), "%s: basin finish_window: %s", tag, err.c_str());
            CHECK(cudaStreamSynchronize(ex.stream()) == cudaSuccess, "%s: basin sync", tag);
            std::vector<float> lg((size_t) NV);
            CHECK(cudaMemcpy(lg.data(), hook.logits_row(0), (size_t) NV * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "%s: basin logits D2H", tag);
            const double b_rl2 = m10b_synth::rel_l2(lg, vram70[0]);
            CHECK(b_rl2 < 0.03 && m10b_synth::argmax_f(lg) == m10b_synth::argmax_f(vram70[0]),
                  "%s: BasinKV HOST=true vs VRAM mismatch rl2=%.4f", tag, b_rl2);
        }

        // StateIOService save/restore round-trip of stream 2's hybrid boundary (page 0 in BasinKV + state block).
        {
            const std::filesystem::path pdir = tmp / (std::string(tag) + "_park");
            StateIOService sio;
            StateIOService::Config scfg;
            scfg.enabled = true;
            scfg.host_budget_bytes = 32ll << 20;
            scfg.park_min_tokens = geo.page_tokens;
            scfg.park_dir = pdir.string();
            CHECK(sio.open(geo, scfg, err), "%s: StateIOService::open: %s", tag, err.c_str());
            const int64_t sb = hook.state_bytes(2);
            std::vector<char> st_buf((size_t) sb);
            int64_t saved_pos = -1;
            CHECK(hook.save_state(2, st_buf.data(), &saved_pos, ex.stream()), "%s: save_state", tag);
            CHECK(cudaStreamSynchronize(ex.stream()) == cudaSuccess, "%s: save_state sync", tag);
            char* st_copy = (char*) std::malloc((size_t) sb);
            std::memcpy(st_copy, st_buf.data(), (size_t) sb);
            std::vector<uint8_t*> hblocks((size_t) geo.n_qsa_layers, nullptr);
            const uint64_t gen0 = basin.slot_gen(hslot);
            for (int64_t qi = 0; qi < geo.n_qsa_layers; ++qi) {
                hblocks[(size_t) qi] = (uint8_t*) std::malloc((size_t) geo.page_bytes);
                CHECK(basin.pack_layer_page(hslot, gen0, (int) qi, hblocks[(size_t) qi]),
                      "%s: pack_layer_page", tag);
            }
            std::vector<PageId> holes((size_t) geo.n_qsa_layers, kNoPage);
            std::vector<uint64_t> keys((size_t) geo.n_qsa_layers, key0);
            CHECK(sio.spill_checkpoint(kv, nullptr, holes, keys, geo.page_tokens, st_copy, sb, false,
                                       geo.page_tokens, std::move(hblocks)),
                  "%s: spill_checkpoint", tag);
            sio.drain();
            StateIOService::Restore res_out;
            CHECK(sio.lookup_prefix(long_toks, geo.page_tokens, res_out) && res_out.pos_next == geo.page_tokens,
                  "%s: StateIO lookup_prefix", tag);
            sio.close();
            CHECK(sio.census().leaks == 0, "%s: StateIO leaks=%lld", tag, (long long) sio.census().leaks);
        }

        // Release BasinKV and streams 1 & 2 before C=4 Ping-Pong check.
        hook.set_basin_kv(nullptr);
        basin.release(hslot);
        CHECK(basin.close() == 0, "%s: BasinKV leaks", tag);
        hook.unbind_stream(1);
        hook.unbind_stream(2);
        for (PageId p : dec_pages) if (p != kNoPage) kv.release_page(p);
        for (PageId p : s2_pages) if (p != kNoPage) kv.release_page(p);

        // (d) C=4 Ping-Pong (Lane A owning + Lane B borrowing with shared_ple=nullptr when !has_ple).
        {
            CompositionHook hook_b;
            CompositionHook::Config bcfg = hcfg;
            bcfg.shared_pool = hook.expert_pool();
            bcfg.shared_rope_cos = const_cast<float*>(hook.rope_cos());
            bcfg.shared_rope_sin = const_cast<float*>(hook.rope_sin());
            bcfg.shared_ple = nullptr;
            bcfg.shared_res_svc = hook.residency_service();
            bcfg.shared_streams = &hook.streams_map();
            bcfg.window_max_t = 2;
            CHECK(hook_b.open(mc, kv, states, bcfg, err), "%s: Ping-Pong hook_b::open: %s", tag, err.c_str());

            cudaStream_t sb_str = nullptr;
            CHECK(cudaStreamCreateWithFlags(&sb_str, cudaStreamNonBlocking) == cudaSuccess, "%s: sb_str", tag);
            std::vector<std::vector<PageId>> pp_pages(4);
            for (int sid = 0; sid < 4; ++sid) {
                for (int64_t qi = 0; qi < geo.n_qsa_layers; ++qi) pp_pages[(size_t) sid].push_back(kv.alloc_page((int) qi));
                CHECK(hook.bind_stream(10 + sid, pp_pages[(size_t) sid], err), "%s: pp bind %d", tag, sid);
            }
            if (cudaEvent_t tev = hook.table_upload_event())
                CHECK(cudaStreamWaitEvent(sb_str, tev, 0) == cudaSuccess, "%s: sb wait tev", tag);

            StreamDeviceTable dummy;
            std::vector<float> pp_s0_last((size_t) NV);
            for (size_t step = 0; step < 3; ++step) {
                std::vector<CompositionHook::WindowRow> ra, rb;
                for (int sid = 0; sid < 2; ++sid)
                    ra.push_back({10 + sid, short_toks[step], (int64_t) step, step == 0, true, false});
                for (int sid = 2; sid < 4; ++sid)
                    rb.push_back({10 + sid, short_toks[step], (int64_t) step, step == 0, true, false});
                CHECK(hook.begin_window(ra, ex.stream(), err), "%s: pp A begin: %s", tag, err.c_str());
                CHECK(hook_b.begin_window(rb, sb_str, err), "%s: pp B begin: %s", tag, err.c_str());
                for (int l = 0; l < (int) g.n_layers; ++l) {
                    hook.execute(l, dummy, ex.stream());
                    hook_b.execute(l, dummy, sb_str);
                    hook.fetch(l, dummy, ex.stream());
                    hook_b.fetch(l, dummy, sb_str);
                }
                CHECK(hook.finish_window(ra, ex.stream(), err), "%s: pp A finish: %s", tag, err.c_str());
                CHECK(hook_b.finish_window(rb, sb_str, err), "%s: pp B finish: %s", tag, err.c_str());
                CHECK(cudaStreamSynchronize(ex.stream()) == cudaSuccess &&
                      cudaStreamSynchronize(sb_str) == cudaSuccess, "%s: pp sync", tag);
                if (step == 2) {
                    CHECK(cudaMemcpy(pp_s0_last.data(), hook.logits_row(0), (size_t) NV * 4,
                                     cudaMemcpyDeviceToHost) == cudaSuccess, "%s: pp A logits", tag);
                    std::vector<float> pp_s2_last((size_t) NV);
                    CHECK(cudaMemcpy(pp_s2_last.data(), hook_b.logits_row(0), (size_t) NV * 4,
                                     cudaMemcpyDeviceToHost) == cudaSuccess, "%s: pp B logits", tag);
                    CHECK(m10b_synth::rel_l2(pp_s0_last, gpu_short[2]) < 0.01 &&
                          m10b_synth::rel_l2(pp_s2_last, gpu_short[2]) < 0.01 &&
                          m10b_synth::argmax_f(pp_s0_last) == m10b_synth::argmax_f(gpu_short[2]) &&
                          m10b_synth::argmax_f(pp_s2_last) == m10b_synth::argmax_f(gpu_short[2]),
                          "%s: C=4 Ping-Pong parity mismatch (A=%.4f B=%.4f)",
                          tag, m10b_synth::rel_l2(pp_s0_last, gpu_short[2]),
                          m10b_synth::rel_l2(pp_s2_last, gpu_short[2]));
                }
            }
            hook_b.close();
            cudaStreamDestroy(sb_str);
            for (int sid = 0; sid < 4; ++sid) {
                hook.unbind_stream(10 + sid);
                for (PageId p : pp_pages[(size_t) sid]) kv.release_page(p);
            }
        }

        ex.close();
        hook.close();
        CHECK(states.close() == 0, "%s: StreamStatePool leaks", tag);
        CHECK(kv.close() == 0, "%s: PagedKvPool leaks", tag);
        pool.close();
        mc.close();
        std::printf("  %s: CPU-ref max_rl2=%.4f min_cos=%.6f greedy=%d/8  bulk_rl2=%.4f  graphs cap=%lld rep=%lld  PASS\n",
                    tag, max_rl2, min_cos, greedy_matches, pf_rl2, (long long) cen.captures, (long long) cen.replays);
    };

    // 2. Run Qwen3.6-35B-A3B (qwen35moe) AND Qwen4-35B-A3B (qwen4exp) sequentially in ONE binary.
    run_model_suite(true, "qwen36_35b_a3b");
    run_model_suite(false, "qwen4_35b_a3b");

    // 3. Refusal hygiene: unsupported GQA ratio (G=6) and unsupported n_embd (1536) fail fast with zero leaks.
    {
        m10b_synth::CpuModel dummy_ref;
        const std::filesystem::path bad_g = tmp / "bad_g6.gguf";
        CHECK(m10b_synth::build_synth_model(bad_g, true, dummy_ref, false, 12, 0), "write bad_g6.gguf");
        ModelCore mc_bad;
        ModelCore::Config cfg;
        cfg.native_shards = {bad_g.string()};
        cfg.include_ple_key = false;
        std::string berr;
        CHECK(!mc_bad.open(cfg, berr) && !berr.empty() && berr.find("G=6") != std::string::npos,
              "expected G=6 refusal, got: '%s'", berr.c_str());

        const std::filesystem::path bad_n = tmp / "bad_n1536.gguf";
        CHECK(m10b_synth::build_synth_model(bad_n, false, dummy_ref, false, 0, 1536), "write bad_n1536.gguf");
        cfg.native_shards = {bad_n.string()};
        berr.clear();
        CHECK(!mc_bad.open(cfg, berr) && !berr.empty() && berr.find("1536") != std::string::npos,
              "expected n_embd=1536 refusal, got: '%s'", berr.c_str());
    }

    std::filesystem::remove_all(tmp, ec);
    OK("M10-B: multi-model execution (Qwen3.6-35B-A3B + Qwen4-35B-A3B: CPU-ref, graphs, C=4 Ping-Pong, BulkPrefill, BasinKV+StateIO, MTP skip, refusals) verified");
}

// ========================================================================================================
// [m11 spec_adapter] — Milestone M11 (M11-A1 + M11-A2 + M11-B) offline verification suite:
//   1. DrafterRegistry (dflash2, ngram, none) + StaticKSpecScheduler + SpecPilotScheduler + hg_commit_graph_on()
//   2. M8 S1: resolve_draft_vocab_path (>=16 GB auto-tier vs <16 GB opt-in vs none/0 override),
//      Dflash2Adapter RuntimeGeometry refusal on N=2048 qwen35moe, and Dflash2Drafter::bind_vocab UAF/re-bind/OOB
//   3. M8 S2: CompositionHook::commit_speculative GDN commit CUDA graph (HG_COMMIT_GRAPH=1 vs =0 bit-exact
//      0.000e+00 across n_keep = 1..spec_k partial rollbacks, 3*n_gdn_ nodes, 0 wait nodes, 0 leaks) on BOTH
//      Qwen35MoeAdapter (qwen36_35b_a3b, Catch A pb==0 + Catch B gdn_silu_gate=true) & Qwen4ExpAdapter (qwen4_35b_a3b)
//   4. M11-B: NgramSuffixAdapter standalone lifecycle (0 B VRAM, LCP adoption, longest-suffix, rollback, 0-match)
//      + end-to-end GPU speculative verify/commit parity vs T=1 undrafted decode on BOTH model families
// ========================================================================================================
static void test_m11_spec_adapter() {
    std::printf("[m11 spec_adapter]\n");
    std::string err;

    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() / "hydragen_m11_spec_adapter_unit";
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::create_directories(tmp, ec);

    // ---- (1) DrafterRegistry + ISpecScheduler + hg_commit_graph_on() ----
    {
        hydragen::register_builtin_drafters();
        auto& reg = hydragen::DrafterRegistry::instance();
        CHECK(reg.has("dflash2"), "DrafterRegistry has dflash2");
        CHECK(reg.has("ngram"), "DrafterRegistry has ngram");
        CHECK(!reg.has("none") && !reg.has("bogus_drafter"), "DrafterRegistry rejects unregistered names");
        auto df = reg.create("dflash2");
        auto ng = reg.create("ngram");
        CHECK(df != nullptr && std::string(df->name()) == "dflash2", "create(dflash2)");
        CHECK(ng != nullptr && std::string(ng->name()) == "ngram", "create(ngram)");
        CHECK(ng->taps().token_only() && ng->vram_bytes() == 0, "ngram token_only + 0 B VRAM");
        CHECK(!df->taps().token_only() && df->taps().needs_vocab_taps, "dflash2 needs hidden+vocab taps");
        CHECK(reg.create("none") == nullptr, "create(none) is nullptr");

        // StaticKSpecScheduler contract
        hydragen::StaticKSpecScheduler sk_sched(5, 0.5f);
        CHECK(std::string(sk_sched.name()) == "static_k" && !sk_sched.supports_multi() && sk_sched.max_t() == 6,
              "StaticKSpecScheduler identity");
        hydragen::SpecLatencyTelemetry tele{};
        tele.t_batch = 1;
        CHECK(sk_sched.admit_speculative(tele) && sk_sched.draft_width(tele) == 5, "StaticK admit C=1");
        tele.t_batch = 2;
        CHECK(!sk_sched.admit_speculative(tele) && sk_sched.draft_width(tele) == 0, "StaticK decline C=2");
        const float probs[5] = {0.9f, 0.8f, 0.5f, 0.9f, 0.9f};   // cum: 0.9, 0.72, 0.36 (<0.5)
        CHECK(sk_sched.plan_solo(probs, 5, 6) == 2, "StaticK conf truncation");
        CHECK(sk_sched.plan_solo(probs, 5, 2) == 1, "StaticK page-edge cap");
        sk_sched.note_round_result(2, 1, 12.5);
        CHECK(sk_sched.rounds() == 1 && sk_sched.proposed() == 2 && sk_sched.accepted() == 1, "StaticK counters");

        // SpecPilotScheduler contract
        hydragen::SpecPilotScheduler sp_sched(8, 0.0f);
        CHECK(std::string(sp_sched.name()) == "specpilot" && sp_sched.supports_multi() && sp_sched.max_t() == 8,
              "SpecPilotScheduler identity");
        tele.t_batch = 4;
        CHECK(sp_sched.admit_speculative(tele) && sp_sched.draft_width(tele) == 2, "SpecPilot C=4 width");
        tele.t_batch = 5;
        CHECK(!sp_sched.admit_speculative(tele) && sp_sched.draft_width(tele) == 0, "SpecPilot decline C=5");
        const float hi_probs[5] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
        CHECK(sp_sched.plan_solo(hi_probs, 5, 6) >= 3, "SpecPilot solo growth on high probs");
        double mp[4][7] = {};
        for (int m = 0; m < 4; ++m) { mp[0][m] = 0.2; mp[1][m] = 0.98; }
        const int av[4] = {5, 5, 1, 1}, cap[4] = {4, 4, 1, 1};
        const auto pl = sp_sched.plan_multi(2, mp, av, cap);
        CHECK(pl.T > 2 && pl.order[0] == 1 && pl.k[1] > pl.k[0], "SpecPilot multi canonical descending order");
        const double w_before = sp_sched.W_solo()[4];
        sp_sched.note_window(1, 4, 50.0);
        CHECK(std::fabs(sp_sched.W_solo()[4] - (0.92 * w_before + 0.08 * 50.0)) < 1e-6, "SpecPilot EWMA");
        sp_sched.note_draft_ms(false, 2.0);
        CHECK(sp_sched.D_solo() > 0.19, "SpecPilot D_solo EWMA");
        CHECK(sp_sched.sreq(2) > 0.0, "SpecPilot sreq > 0");

        // hg_commit_graph_on() default ON + HG_COMMIT_GRAPH / legacy HG_M8_COMMIT_GRAPH precedence
        auto restore_env = [](const char* k, const char* old_v) {
            if (old_v) setenv(k, old_v, 1);
            else unsetenv(k);
        };
        const char* prev_cg = std::getenv("HG_COMMIT_GRAPH");
        const std::string saved_cg = prev_cg ? prev_cg : "";
        const bool had_cg = prev_cg != nullptr;
        const char* prev_m8 = std::getenv("HG_M8_COMMIT_GRAPH");
        const std::string saved_m8 = prev_m8 ? prev_m8 : "";
        const bool had_m8 = prev_m8 != nullptr;

        unsetenv("HG_COMMIT_GRAPH"); unsetenv("HG_M8_COMMIT_GRAPH");
        CHECK(hydragen::hg_commit_graph_on(), "hg_commit_graph_on default ON");
        setenv("HG_COMMIT_GRAPH", "0", 1);
        CHECK(!hydragen::hg_commit_graph_on(), "HG_COMMIT_GRAPH=0 disables commit graph");
        unsetenv("HG_COMMIT_GRAPH");
        setenv("HG_M8_COMMIT_GRAPH", "0", 1);
        CHECK(!hydragen::hg_commit_graph_on(), "legacy HG_M8_COMMIT_GRAPH=0 fallback disables commit graph");
        setenv("HG_COMMIT_GRAPH", "1", 1);
        CHECK(hydragen::hg_commit_graph_on(), "HG_COMMIT_GRAPH=1 overrides legacy HG_M8_COMMIT_GRAPH=0");
        restore_env("HG_COMMIT_GRAPH", had_cg ? saved_cg.c_str() : nullptr);
        restore_env("HG_M8_COMMIT_GRAPH", had_m8 ? saved_m8.c_str() : nullptr);
    }

    // ---- (2) M8 S1 auto-tier table + Dflash2Adapter geometry refusal + bind_vocab UAF/re-bind/OOB ----
    {
        const std::filesystem::path dm_dir = tmp / "df2_model";
        std::filesystem::create_directories(dm_dir, ec);
        const std::filesystem::path dm_pack = dm_dir / "dflash2.df2p";
        const std::filesystem::path dm_vocab = dm_dir / "draft_vocab.bin";
        {
            std::ofstream vf(dm_vocab, std::ios::binary);
            for (int32_t id = 0; id < 32; ++id) vf.write(reinterpret_cast<const char*>(&id), 4);
        }
        // S1 auto-tier table
        const auto r_12g_unset = hydragen::resolve_draft_vocab_path("", 12155, dm_pack.string(), tmp.string());
        CHECK(r_12g_unset.path.empty() && !r_12g_unset.auto_tier_armed,
              "S1 <16 GB (12155 MiB) unset stays OFF by default");
        const auto r_12g_exp = hydragen::resolve_draft_vocab_path(dm_vocab.string(), 12155, dm_pack.string(), tmp.string());
        CHECK(r_12g_exp.explicit_override && r_12g_exp.path == dm_vocab.string(),
              "S1 explicit --draft-vocab wins on 12 GB");
        const auto r_16g_auto = hydragen::resolve_draft_vocab_path("", 15360, dm_pack.string(), tmp.string());
        CHECK(r_16g_auto.auto_tier_armed && r_16g_auto.path == dm_vocab.string(),
              "S1 >=16 GB (15360 MiB) auto-discovers draft_vocab.bin");
        const auto r_24g_auto = hydragen::resolve_draft_vocab_path("", 24576, dm_pack.string(), tmp.string());
        CHECK(r_24g_auto.auto_tier_armed && r_24g_auto.path == dm_vocab.string(),
              "S1 24 GB (24576 MiB) auto-discovers draft_vocab.bin");
        const auto r_24g_none = hydragen::resolve_draft_vocab_path("none", 24576, dm_pack.string(), tmp.string());
        CHECK(r_24g_none.explicitly_disabled && r_24g_none.path.empty(),
              "S1 explicit 'none' disables auto-tier on 24 GB");
        const auto r_24g_zero = hydragen::resolve_draft_vocab_path("0", 24576, dm_pack.string(), tmp.string());
        CHECK(r_24g_zero.explicitly_disabled && r_24g_zero.path.empty(),
              "S1 explicit '0' disables auto-tier on 24 GB");
        const std::filesystem::path empty_dir = tmp / "no_vocab_dir";
        std::filesystem::create_directories(empty_dir, ec);
        const auto r_24g_miss = hydragen::resolve_draft_vocab_path("", 24576, (empty_dir / "p.df2p").string(), empty_dir.string());
        // If cwd happens not to have draft_vocab.bin, falls back cleanly without error.
        CHECK(!r_24g_miss.explicit_override && !r_24g_miss.explicitly_disabled, "S1 absent file never errors");

        // Geometry validation & Dflash2Adapter refusal on N=2048 qwen35moe
        hydragen::RuntimeGeometry rg_q36;
        rg_q36.arch_family = hydragen::ArchFamily::kQwen35Moe; rg_q36.n_embd = 2048; rg_q36.n_layers = 40; rg_q36.vocab_size = 248320;
        std::string gerr;
        CHECK(!hydragen::validate_dflash2_geometry(rg_q36, 2560, {5, 15, 25, 35, 45}, gerr) &&
              gerr.find("2048") != std::string::npos && gerr.find("2560") != std::string::npos,
              "validate_dflash2_geometry refuses N=2048 qwen35moe: '%s'", gerr.c_str());

        hydragen::RuntimeGeometry rg_short;
        rg_short.arch_family = hydragen::ArchFamily::kQwen4Exp; rg_short.n_embd = 2560; rg_short.n_layers = 32; rg_short.vocab_size = 248320;
        gerr.clear();
        CHECK(!hydragen::validate_dflash2_geometry(rg_short, 2560, {5, 15, 25, 35, 45}, gerr) &&
              gerr.find("35") != std::string::npos,
              "validate_dflash2_geometry refuses tap layer >= n_layers: '%s'", gerr.c_str());

        hydragen::RuntimeGeometry rg_fn;
        rg_fn.arch_family = hydragen::ArchFamily::kQwen4Exp; rg_fn.n_embd = 2560; rg_fn.n_layers = 48; rg_fn.vocab_size = 248320;
        gerr.clear();
        CHECK(hydragen::validate_dflash2_geometry(rg_fn, 2560, {5, 15, 25, 35, 45}, gerr),
              "validate_dflash2_geometry accepts Flash-Next: %s", gerr.c_str());

        // Write a tiny valid DF2P v1 header file and confirm Dflash2Adapter::open refuses qwen35moe with 0 B VRAM.
        {
            const std::string idx =
                "cfg hidden 2560\ncfg layers 1\ncfg heads 32\ncfg kv_heads 8\ncfg head_dim 128\ncfg inter 7680\n"
                "cfg window 2048\ncfg rope_theta 10000000\ncfg eps 1e-6\ncfg rank 256\ncfg mask_token 248077\n"
                "cfg vocab 248320\ncfg taps 5,15,25,35,45\n"
                "t norm.weight f32 2560 1 0 10240\n";
            uint32_t hdr[3];
            std::memcpy(hdr, "DF2P", 4); hdr[1] = 1; hdr[2] = (uint32_t) idx.size();
            std::ofstream pf(dm_pack, std::ios::binary);
            pf.write(reinterpret_cast<const char*>(hdr), 12);
            pf.write(idx.data(), (std::streamsize) idx.size());
            std::vector<char> z(10240, 0);
            pf.write(z.data(), (std::streamsize) z.size());
        }
        hydragen::Dflash2Adapter df_adp;
        hydragen::DrafterOpenConfig dcfg;
        dcfg.geometry = &rg_q36;
        dcfg.model_path = dm_pack.string();
        int dummy_emb = 0, dummy_hd = 0;
        dcfg.native_embed = &dummy_emb;
        dcfg.native_head = &dummy_hd;
        std::string derr;
        CHECK(!df_adp.open(dcfg, derr) && derr.find("2048") != std::string::npos && df_adp.vram_bytes() == 0,
              "Dflash2Adapter::open refuses qwen35moe with 0 B VRAM: '%s'", derr.c_str());

        // Real CUDA Dflash2Drafter::bind_vocab UAF/re-bind/OOB hygiene test on synthetic NativeHead
        {
            const std::filesystem::path gguf_bv = tmp / "bv_q4.gguf";
            m10b_synth::CpuModel bv_ref;
            CHECK(m10b_synth::build_synth_model(gguf_bv, false, bv_ref, false), "bv synth model");
            ModelCore bv_mc;
            ModelCore::Config bv_cfg;
            bv_cfg.native_shards = {gguf_bv.string()};
            bv_cfg.threads = 2;
            bv_cfg.include_ple_key = false;
            CHECK(bv_mc.open(bv_cfg, err), "bv ModelCore::open: %s", err.c_str());
            if (bv_mc.loaded()) {
                hydragen::Dflash2Drafter d;
                CHECK(d.load(dm_pack.string(), 0, err), "bv Dflash2Drafter::load: %s", err.c_str());
                CHECK(d.bind_native(bv_mc.embed(), bv_mc.head(), bv_mc.geometry().n_vocab, err),
                      "bv bind_native: %s", err.c_str());
                const int64_t vram_nat = d.vram_bytes();
                const std::filesystem::path vf1 = tmp / "v1.bin";
                const std::filesystem::path vf2 = tmp / "v2.bin";
                const std::filesystem::path vf_bad = tmp / "v_bad.bin";
                {
                    std::ofstream f1(vf1, std::ios::binary);
                    for (int32_t i = 0; i < 64; ++i) f1.write(reinterpret_cast<const char*>(&i), 4);
                    std::ofstream f2(vf2, std::ios::binary);
                    for (int32_t i = 0; i < 32; ++i) { int32_t id = i * 2; f2.write(reinterpret_cast<const char*>(&id), 4); }
                    std::ofstream fb(vf_bad, std::ios::binary);
                    int32_t oob = 999999; fb.write(reinterpret_cast<const char*>(&oob), 4);
                }
                CHECK(d.bind_vocab(vf1.string(), err), "bv bind_vocab #1 (64 ids): %s", err.c_str());
                const int64_t vram_v1 = d.vram_bytes();
                CHECK(vram_v1 > 0 && vram_v1 != vram_nat, "bv bind_vocab #1 updated VRAM");
                // Re-bind with smaller vocab: must free previous dvocab_/dhead_ without UAF or leak.
                CHECK(d.bind_vocab(vf2.string(), err), "bv bind_vocab #2 re-bind (32 ids): %s", err.c_str());
                const int64_t vram_v2 = d.vram_bytes();
                CHECK(vram_v2 < vram_v1, "bv bind_vocab #2 shrank VRAM (previous dhead freed)");
                std::string bverr;
                CHECK(!d.bind_vocab(vf_bad.string(), bverr) && bverr.find("outside") != std::string::npos,
                      "bv bind_vocab refuses OOB id cleanly: '%s'", bverr.c_str());
                CHECK(d.vram_bytes() == vram_v2, "bv failed bind_vocab preserves state & VRAM");
                CHECK(cudaDeviceSynchronize() == cudaSuccess, "bv CUDA clean after bind_vocab");
            }
            bv_mc.close();
        }
    }

    // ---- (3) Standalone NgramSuffixAdapter lifecycle (0 B VRAM, LCP adopt, longest-suffix, rollback, 0-match) ----
    {
        hydragen::NgramSuffixAdapter ng(2, 8, 5, 1024);
        CHECK(ng.open(err), "ngram open: %s", err.c_str());
        CHECK(ng.vram_bytes() == 0 && ng.taps().token_only() && std::string(ng.head_mode()) == "none",
              "ngram 0 B VRAM token-only");
        CHECK(ng.bind_stream(0, err), "ngram bind_stream(0)");
        const std::vector<int32_t> p1 = {10, 20, 30, 40, 50, 60, 70, 10, 20, 30};
        CHECK(!ng.begin_turn(0, p1.data(), (int64_t) p1.size()), "ngram cold turn -> adopt=false");
        hydragen::DraftLaunchInput in{};
        in.pos0 = 9; in.anchor_token = 30; in.max_draft = 4;
        CHECK(ng.draft_launch(0, in, err), "ngram launch: %s", err.c_str());
        int32_t out_ids[8] = {}; float out_probs[8] = {};
        const int64_t got = ng.draft_finish(0, out_ids, out_probs, 8, err);
        CHECK(got == 4 && out_ids[0] == 40 && out_ids[1] == 50 && out_ids[2] == 60 && out_ids[3] == 70,
              "ngram matched suffix [10,20,30] -> [40,50,60,70], got=%lld", (long long) got);
        CHECK(out_probs[0] >= 0.99f && out_probs[3] >= 0.99f, "ngram deterministic confidence >= draft_conf");

        // Partial rollback: accepted only 1 draft (40) + bonus (99) instead of [40,50,60,70]
        const int32_t committed[2] = {40, 99};
        ng.on_commit_rollback(0, 4, 1, committed, 2, 10, 0);
        CHECK(ng.stream_transcript_len(0) == 12, "ngram rollback synced transcript len=12");

        // 0-match fallback on unseen suffix [99, 250]
        in.pos0 = 12; in.anchor_token = 250; in.max_draft = 4;
        CHECK(ng.draft_launch(0, in, err), "ngram 0-match launch");
        CHECK(ng.draft_finish(0, out_ids, out_probs, 8, err) == 0, "ngram 0-match returns 0 proposals");

        // Multi-turn LCP adoption across unbind_stream -> bind_stream -> begin_turn
        ng.unbind_stream(0);
        CHECK(ng.active_stream_count() == 0, "ngram unbind_stream clears active map");
        CHECK(ng.bind_stream(0, err), "ngram re-bind stream 0");
        const std::vector<int32_t> p2 = {10, 20, 30, 40, 50, 60, 70, 10, 20, 30, 40, 99, 10, 20};
        CHECK(ng.begin_turn(0, p2.data(), (int64_t) p2.size()), "ngram Turn-2 LCP adopt across unbind");
        CHECK(ng.census().ring_adopts >= 1 && ng.census().proposed == 4 && ng.census().accepted == 1,
              "ngram census tracks adopts/proposed/accepted");
        ng.unbind_stream(0);
    }

    // ---- (4) & (5) GPU Verification on BOTH Qwen35MoeAdapter (qwen36_35b_a3b) AND Qwen4ExpAdapter (qwen4_35b_a3b):
    //   - S2 commit_speculative GDN commit CUDA graph (HG_COMMIT_GRAPH=1 vs =0 bit-exact 0.000e+00 across
    //     n_keep = 1..4 partial rollbacks, 3*n_gdn_ nodes, 0 wait nodes, Catch A pb==0, Catch B gdn_silu_gate=true)
    //   - NgramSuffixAdapter end-to-end verify/commit 0.000e+00 exact greedy equivalence vs T=1 decode (0 B VRAM)
    auto run_gpu_spec_suite = [&](bool is_q36, const char* tag) {
        const std::filesystem::path gguf_path = tmp / (std::string(tag) + ".gguf");
        m10b_synth::CpuModel ref;
        // Restrict active output head rows to a 5-token code-like alphabet (keeping full NV=256 tensor shape)
        // so natural greedy rollouts exhibit both unique prefixes (0-match fallback) and repeated n-grams
        // (full accept + partial rollback) on identical prompts for T=1 vs NgramSuffixAdapter.
        CHECK(m10b_synth::build_synth_model(gguf_path, is_q36, ref, is_q36, 0, 0, 5), "%s: build_synth_model", tag);

        ModelCore mc;
        ModelCore::Config mcfg;
        mcfg.native_shards = {gguf_path.string()};
        mcfg.threads = 4;
        mcfg.include_ple_key = false;
        mcfg.host_expert_mode = ModelCore::HostExpertMode::kArena;
        CHECK(mc.open(mcfg, err), "%s: ModelCore::open: %s", tag, err.c_str());
        if (!mc.loaded()) return;

        const auto& g = mc.geometry();
        const auto& rg = mc.runtime_geometry();
        const int64_t NV = g.n_vocab;

        // ---- Part A1: Production gdn_bf16=true S2 commit graph (3*n_gdn_ nodes, 0 wait, 0.000e+00 graph vs eager) ----
        {
            VramPool bpool;
            CHECK(bpool.open(128ll << 20, 0, err), "%s bf16: VramPool::open", tag);
            const KvPageGeometry bgeo = KvPageGeometry::for_model(g, 64, err);
            PagedKvPool bkv;
            CHECK(bkv.open(bgeo, bpool, 64, err), "%s bf16: PagedKvPool::open", tag);
            StreamStatePool bstates;
            CHECK(bstates.open(g, bpool, err, true), "%s bf16: StreamStatePool::open", tag);
            CompositionHook bhook;
            CompositionHook::Config bhcfg;
            bhcfg.max_cells = 512; bhcfg.gdn_bf16 = true; bhcfg.use_hits = false;
            bhcfg.pool_threads = 4; bhcfg.native_gguf = gguf_path.string();
            CHECK(bhook.open(mc, bkv, bstates, bhcfg, err), "%s bf16: CompositionHook::open", tag);
            WideBatchExecutor bex;
            std::vector<LayerHook*> bhooks((size_t) g.n_layers, &bhook);
            CHECK(bex.open((int) g.n_layers, bhooks, err), "%s bf16: WideBatchExecutor::open", tag);
            bhook.set_exec_stream(bex.stream());

            auto b_ensure = [&](int64_t sid, int64_t pos, std::vector<PageId>& pages) {
                const int64_t lp = pos / bgeo.page_tokens;
                if ((int64_t) pages.size() < (lp + 1) * bgeo.n_qsa_layers) {
                    while ((int64_t) pages.size() < (lp + 1) * bgeo.n_qsa_layers)
                        pages.push_back(bkv.alloc_page((int) (pages.size() % bgeo.n_qsa_layers)));
                    CHECK(bhook.update_pages(sid, pages, err, bex.stream()), "%s bf16: update_pages", tag);
                }
            };
            auto b_one = [&](int64_t sid, int32_t tok, int64_t pos, std::vector<PageId>& pages, std::vector<float>& out_lg) {
                b_ensure(sid, pos, pages);
                CompositionHook::WindowRow wr{}; wr.stream_id = sid; wr.token = tok; wr.pos = pos; wr.first = (pos == 0); wr.need_logits = true;
                StepRow sr{}; sr.stream_id = sid; sr.tokens = 1; sr.prefix_cells = pos; sr.decode = true;
                StepBatch batch; batch.rows = {sr}; WideBatchExecutor::Stats st;
                CHECK(bhook.begin_window({wr}, bex.stream(), err) && bex.run(batch, StreamDeviceTable{}, st, err) &&
                      bhook.finish_window({wr}, bex.stream(), err) && cudaStreamSynchronize(bex.stream()) == cudaSuccess,
                      "%s bf16: step_one", tag);
                out_lg.resize((size_t) NV);
                cudaMemcpy(out_lg.data(), bhook.logits_row(0), (size_t) NV * 4, cudaMemcpyDeviceToHost);
            };
            auto b_spec = [&](int64_t sid, const std::vector<int32_t>& run_toks, int64_t pos0, int n_keep,
                              std::vector<PageId>& pages, std::vector<std::vector<float>>& out_lgs) {
                b_ensure(sid, pos0, pages);
                std::vector<CompositionHook::WindowRow> wrows;
                for (size_t j = 0; j < run_toks.size(); ++j) {
                    CompositionHook::WindowRow wr{}; wr.stream_id = sid; wr.token = run_toks[j];
                    wr.pos = pos0 + (int64_t) j; wr.first = (pos0 + (int64_t) j == 0);
                    wr.need_logits = true; wr.speculative = true;
                    wrows.push_back(wr);
                }
                StepRow sr{}; sr.stream_id = sid; sr.tokens = (int64_t) run_toks.size(); sr.prefix_cells = pos0; sr.decode = true;
                StepBatch batch; batch.rows = {sr}; WideBatchExecutor::Stats st;
                CHECK(bhook.begin_window(wrows, bex.stream(), err) && bex.run(batch, StreamDeviceTable{}, st, err) &&
                      bhook.finish_window(wrows, bex.stream(), err) && cudaStreamSynchronize(bex.stream()) == cudaSuccess,
                      "%s bf16: step_spec", tag);
                out_lgs.resize(run_toks.size());
                for (size_t j = 0; j < run_toks.size(); ++j) {
                    out_lgs[j].resize((size_t) NV);
                    cudaMemcpy(out_lgs[j].data(), bhook.logits_row(j), (size_t) NV * 4, cudaMemcpyDeviceToHost);
                }
                CHECK(bhook.commit_speculative(sid, n_keep, bex.stream(), err) &&
                      cudaStreamSynchronize(bex.stream()) == cudaSuccess, "%s bf16: commit", tag);
            };

            const std::vector<int32_t> seq = {0, 1, 2, 3, 4, 0, 2, 1, 3, 4, 1, 0, 4, 2, 3, 1};
            auto run_bf16 = [&](int64_t sid, bool cg_on, std::vector<std::vector<float>>& out, int64_t& snap_b) {
                setenv("HG_COMMIT_GRAPH", cg_on ? "1" : "0", 1);
                std::vector<PageId> pages;
                CHECK(bhook.bind_stream(sid, {}, err), "%s bf16: bind", tag);
                out.assign(seq.size(), {});
                b_one(sid, seq[0], 0, pages, out[0]);
                b_one(sid, seq[1], 1, pages, out[1]);
                const int keeps[4] = {1, 2, 3, 4};
                int64_t pos = 2;
                for (int w = 0; w < 4; ++w) {
                    const int nk = keeps[w];
                    std::vector<int32_t> run(4);
                    for (int j = 0; j < 4; ++j)
                        run[(size_t) j] = (j < nk) ? seq[(size_t) (pos + j)] : (int32_t) ((seq[(size_t) (pos + j)] + 17) % NV);
                    std::vector<std::vector<float>> wlgs;
                    b_spec(sid, run, pos, nk, pages, wlgs);
                    for (int j = 0; j < nk; ++j) out[(size_t) (pos + j)] = wlgs[(size_t) j];
                    pos += nk;
                }
                snap_b = bhook.spec_snap_bytes(sid);
                for (; pos < (int64_t) seq.size(); ++pos) b_one(sid, seq[(size_t) pos], pos, pages, out[(size_t) pos]);
                bhook.unbind_stream(sid);
                for (PageId p : pages) bkv.release_page(p);
            };
            std::vector<std::vector<float>> beager, bgraph;
            int64_t bsnap_e = 0, bsnap_g = 0;
            run_bf16(1, false, beager, bsnap_e);
            CHECK(bhook.stats().spec_commit_graph_replays == 0, "%s bf16: HG_COMMIT_GRAPH=0 no graph", tag);
            run_bf16(2, true, bgraph, bsnap_g);
            unsetenv("HG_COMMIT_GRAPH");
            CHECK(bhook.stats().spec_commit_graph_captures == 1 && bhook.stats().spec_commit_graph_replays == 4,
                  "%s bf16: S2 cap=%lld rep=%lld (expected 1, 4)", tag,
                  (long long) bhook.stats().spec_commit_graph_captures, (long long) bhook.stats().spec_commit_graph_replays);
            CHECK(bhook.stats().spec_commit_graph_nodes == 3 * rg.n_gdn_layers,
                  "%s bf16: S2 nodes=%lld (expected 3*%lld=%lld)", tag,
                  (long long) bhook.stats().spec_commit_graph_nodes, (long long) rg.n_gdn_layers,
                  (long long) (3 * rg.n_gdn_layers));
            CHECK(bhook.stats().spec_commit_graph_spin_wait_nodes == 0, "%s bf16: S2 wait_nodes==0", tag);
            if (is_q36) {
                CHECK(bsnap_g == (int64_t) sizeof(int32_t), "%s bf16: Catch A pb==0 snap_bytes=%lld (expected 4 B)",
                      tag, (long long) bsnap_g);
            }
            float max_be = 0.0f;
            for (size_t i = 0; i < seq.size(); ++i)
                for (int64_t j = 0; j < NV; ++j)
                    max_be = std::max(max_be, std::fabs(bgraph[i][(size_t) j] - beager[i][(size_t) j]));
            CHECK(max_be == 0.0f, "%s bf16: S2 graph vs eager=%.3e (must be 0.000e+00)", tag, (double) max_be);
            std::printf("  %s S2 commit_graph (bf16): cap=%lld rep=%lld nodes=%lld wait=%lld graph_vs_eager=%.3e PASS\n",
                        tag, (long long) bhook.stats().spec_commit_graph_captures,
                        (long long) bhook.stats().spec_commit_graph_replays,
                        (long long) bhook.stats().spec_commit_graph_nodes,
                        (long long) bhook.stats().spec_commit_graph_spin_wait_nodes, (double) max_be);
            bex.close(); bhook.close();
            CHECK(bstates.close() == 0 && bkv.close() == 0, "%s bf16: pool leaks", tag);
            bpool.close();
        }

        // ---- Part A2 & B: FP32 GDN state (gdn_bf16=false) eliminates intermediate BF16 state rounding so
        // speculative multi-row verify/commit is directly comparable to T=1 undrafted decode at 0.000e+00! ----
        VramPool pool;
        CHECK(pool.open(128ll << 20, 0, err), "%s: VramPool::open", tag);
        const KvPageGeometry geo = KvPageGeometry::for_model(g, 64, err);
        CHECK(err.empty(), "%s: KvPageGeometry", tag);
        PagedKvPool kv;
        CHECK(kv.open(geo, pool, 64, err), "%s: PagedKvPool::open", tag);
        StreamStatePool states;
        CHECK(states.open(g, pool, err, false), "%s: StreamStatePool::open", tag);

        CompositionHook hook;
        CompositionHook::Config hcfg;
        hcfg.max_cells = 512;
        hcfg.gdn_bf16 = false;
        hcfg.use_hits = false;
        hcfg.pool_threads = 4;
        hcfg.native_gguf = gguf_path.string();
        CHECK(hook.open(mc, kv, states, hcfg, err), "%s: CompositionHook::open: %s", tag, err.c_str());

        WideBatchExecutor ex;
        std::vector<LayerHook*> hooks((size_t) g.n_layers, &hook);
        CHECK(ex.open((int) g.n_layers, hooks, err), "%s: WideBatchExecutor::open", tag);
        hook.set_exec_stream(ex.stream());

        auto ensure_page = [&](int64_t sid, int64_t pos, std::vector<PageId>& pages) {
            const int64_t lp = pos / geo.page_tokens;
            if ((int64_t) pages.size() < (lp + 1) * geo.n_qsa_layers) {
                while ((int64_t) pages.size() < (lp + 1) * geo.n_qsa_layers) {
                    const PageId p = kv.alloc_page((int) (pages.size() % geo.n_qsa_layers));
                    CHECK(p != kNoPage, "%s: kv.alloc_page", tag);
                    pages.push_back(p);
                }
                CHECK(hook.update_pages(sid, pages, err, ex.stream()), "%s: update_pages: %s", tag, err.c_str());
            }
        };

        auto step_one = [&](int64_t sid, int32_t tok, int64_t pos, std::vector<PageId>& pages,
                            std::vector<float>& out_lg) {
            ensure_page(sid, pos, pages);
            CompositionHook::WindowRow wr{};
            wr.stream_id = sid; wr.token = tok; wr.pos = pos; wr.first = (pos == 0); wr.need_logits = true;
            StepRow sr{};
            sr.stream_id = sid; sr.tokens = 1; sr.prefix_cells = pos; sr.decode = true;
            StepBatch batch; batch.rows = {sr};
            WideBatchExecutor::Stats st;
            CHECK(hook.begin_window({wr}, ex.stream(), err), "%s: begin_window(1): %s", tag, err.c_str());
            CHECK(ex.run(batch, StreamDeviceTable{}, st, err), "%s: ex.run(1): %s", tag, err.c_str());
            CHECK(hook.finish_window({wr}, ex.stream(), err), "%s: finish_window(1): %s", tag, err.c_str());
            CHECK(cudaStreamSynchronize(ex.stream()) == cudaSuccess, "%s: sync(1)", tag);
            out_lg.resize((size_t) NV);
            CHECK(cudaMemcpy(out_lg.data(), hook.logits_row(0), (size_t) NV * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "%s: D2H(1)", tag);
        };

        auto step_spec = [&](int64_t sid, const std::vector<int32_t>& run_toks, int64_t pos0, int n_keep,
                             std::vector<PageId>& pages, std::vector<std::vector<float>>& out_lgs) {
            ensure_page(sid, pos0, pages);
            std::vector<CompositionHook::WindowRow> wrows;
            wrows.reserve(run_toks.size());
            for (size_t j = 0; j < run_toks.size(); ++j) {
                CompositionHook::WindowRow wr{};
                wr.stream_id = sid; wr.token = run_toks[j]; wr.pos = pos0 + (int64_t) j;
                wr.first = (pos0 + (int64_t) j == 0);
                wr.need_logits = true; wr.speculative = true;
                wrows.push_back(wr);
            }
            StepRow sr{};
            sr.stream_id = sid; sr.tokens = (int64_t) run_toks.size(); sr.prefix_cells = pos0; sr.decode = true;
            StepBatch batch; batch.rows = {sr};
            WideBatchExecutor::Stats st;
            CHECK(hook.begin_window(wrows, ex.stream(), err), "%s: begin_window(spec): %s", tag, err.c_str());
            CHECK(ex.run(batch, StreamDeviceTable{}, st, err), "%s: ex.run(spec): %s", tag, err.c_str());
            CHECK(hook.finish_window(wrows, ex.stream(), err), "%s: finish_window(spec): %s", tag, err.c_str());
            CHECK(cudaStreamSynchronize(ex.stream()) == cudaSuccess, "%s: sync(spec)", tag);
            out_lgs.resize(run_toks.size());
            for (size_t j = 0; j < run_toks.size(); ++j) {
                out_lgs[j].resize((size_t) NV);
                CHECK(cudaMemcpy(out_lgs[j].data(), hook.logits_row(j), (size_t) NV * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
                      "%s: D2H(spec)", tag);
            }
            CHECK(hook.commit_speculative(sid, n_keep, ex.stream(), err), "%s: commit_speculative: %s", tag, err.c_str());
            CHECK(cudaStreamSynchronize(ex.stream()) == cudaSuccess, "%s: sync(commit)", tag);
        };

        // ---- Part A: S2 commit_speculative GDN commit graph vs eager across n_keep = 1, 2, 3, 4 ----
        {
            const std::vector<int32_t> seq = {7, 42, 13, 199, 5, 88, 127, 201, 11, 22, 33, 44, 55, 66, 77, 88};
            // Reference T=1 stream (sid=0)
            std::vector<PageId> p0;
            CHECK(hook.bind_stream(0, {}, err), "%s: bind 0", tag);
            std::vector<std::vector<float>> ref_lgs(seq.size());
            for (size_t i = 0; i < seq.size(); ++i) step_one(0, seq[i], (int64_t) i, p0, ref_lgs[i]);

            auto run_commit_schedule = [&](int64_t sid, bool cg_on, std::vector<std::vector<float>>& got_lgs,
                                           int64_t& snap_bytes_after) {
                setenv("HG_COMMIT_GRAPH", cg_on ? "1" : "0", 1);
                std::vector<PageId> pages;
                CHECK(hook.bind_stream(sid, {}, err), "%s: bind %lld", tag, (long long) sid);
                got_lgs.assign(seq.size(), {});
                // Prime 2 tokens via T=1
                step_one(sid, seq[0], 0, pages, got_lgs[0]);
                step_one(sid, seq[1], 1, pages, got_lgs[1]);
                // Exercise ALL four n_keep values (1, 2, 3, 4) with spec_k = 4 (same commit_graph[4] replayed!)
                //   Window 1 (pos 2): spec_k=4, bogus drafts at j=1..3, n_keep=1 -> advances to pos 3
                //   Window 2 (pos 3): spec_k=4, exact j=0..1, bogus j=2..3, n_keep=2 -> advances to pos 5
                //   Window 3 (pos 5): spec_k=4, exact j=0..2, bogus j=3, n_keep=3 -> advances to pos 8
                //   Window 4 (pos 8): spec_k=4, all exact j=0..3, n_keep=4 -> advances to pos 12
                //   Tail (pos 12..15): T=1 checks that post-commit GDN/QSA state is exact!
                const int keeps[4] = {1, 2, 3, 4};
                int64_t pos = 2;
                for (int w = 0; w < 4; ++w) {
                    const int nk = keeps[w];
                    std::vector<int32_t> run(4);
                    for (int j = 0; j < 4; ++j)
                        run[(size_t) j] = (j < nk) ? seq[(size_t) (pos + j)] : (int32_t) ((seq[(size_t) (pos + j)] + 17) % NV);
                    std::vector<std::vector<float>> wlgs;
                    step_spec(sid, run, pos, nk, pages, wlgs);
                    for (int j = 0; j < nk; ++j) got_lgs[(size_t) (pos + j)] = wlgs[(size_t) j];
                    pos += nk;
                }
                snap_bytes_after = hook.spec_snap_bytes(sid);
                for (; pos < (int64_t) seq.size(); ++pos) step_one(sid, seq[(size_t) pos], pos, pages, got_lgs[(size_t) pos]);
                hook.unbind_stream(sid);
                for (PageId p : pages) kv.release_page(p);
            };

            const int64_t cap0 = hook.stats().spec_commit_graph_captures;
            const int64_t rep0 = hook.stats().spec_commit_graph_replays;
            const int64_t nd0  = hook.stats().spec_commit_graph_nodes;
            const int64_t wn0  = hook.stats().spec_commit_graph_spin_wait_nodes;

            std::vector<std::vector<float>> eager_lgs, graph_lgs;
            int64_t snap_eager = 0, snap_graph = 0;
            run_commit_schedule(1, false, eager_lgs, snap_eager);
            CHECK(hook.stats().spec_commit_graph_replays == rep0, "%s: HG_COMMIT_GRAPH=0 must not replay graph", tag);
            run_commit_schedule(2, true, graph_lgs, snap_graph);
            unsetenv("HG_COMMIT_GRAPH");

            const int64_t cap_d = hook.stats().spec_commit_graph_captures - cap0;
            const int64_t rep_d = hook.stats().spec_commit_graph_replays - rep0;
            const int64_t nd_d  = hook.stats().spec_commit_graph_nodes - nd0;
            const int64_t wn_d  = hook.stats().spec_commit_graph_spin_wait_nodes - wn0;

            CHECK(cap_d == 1 && rep_d == 4, "%s: S2 commit graph captures=%lld replays=%lld (expected 1, 4)",
                  tag, (long long) cap_d, (long long) rep_d);
            CHECK(nd_d == 2 * rg.n_gdn_layers, "%s: S2 commit graph (fp32) nodes=%lld (expected 2*%lld=%lld)",
                  tag, (long long) nd_d, (long long) rg.n_gdn_layers, (long long) (2 * rg.n_gdn_layers));
            CHECK(wn_d == 0, "%s: S2 commit graph spin_wait_nodes=%lld (must be 0)", tag, (long long) wn_d);
            if (is_q36) {
                CHECK(snap_graph == (int64_t) sizeof(int32_t),
                      "%s: Catch A pb==0 snap_bytes=%lld (expected 4 B, zero leak)", tag, (long long) snap_graph);
            }

            float max_graph_vs_eager = 0.0f;
            float max_graph_vs_t1 = 0.0f;
            int greedy_vs_t1 = 0;
            for (size_t i = 0; i < seq.size(); ++i) {
                for (int64_t j = 0; j < NV; ++j) {
                    max_graph_vs_eager = std::max(max_graph_vs_eager,
                                                  std::fabs(graph_lgs[i][(size_t) j] - eager_lgs[i][(size_t) j]));
                    max_graph_vs_t1 = std::max(max_graph_vs_t1,
                                               std::fabs(graph_lgs[i][(size_t) j] - ref_lgs[i][(size_t) j]));
                }
                if (m10b_synth::argmax_f(graph_lgs[i]) == m10b_synth::argmax_f(ref_lgs[i])) ++greedy_vs_t1;
            }
            CHECK(max_graph_vs_eager == 0.0f, "%s: S2 graph vs eager max_abs_diff=%.3e (must be 0.000e+00)",
                  tag, (double) max_graph_vs_eager);
            CHECK(max_graph_vs_t1 < 1e-4f && greedy_vs_t1 == (int) seq.size(),
                  "%s: S2 vs T=1 ref max_abs_diff=%.3e greedy=%d/%zu",
                  tag, (double) max_graph_vs_t1, greedy_vs_t1, seq.size());

            hook.unbind_stream(0);
            for (PageId p : p0) kv.release_page(p);
            std::printf("  %s S2 commit_graph: cap=%lld rep=%lld nodes=%lld wait=%lld graph_vs_eager=%.3e vs_t1=%.3e greedy=%d/%zu PASS\n",
                        tag, (long long) cap_d, (long long) rep_d, (long long) nd_d, (long long) wn_d,
                        (double) max_graph_vs_eager, (double) max_graph_vs_t1, greedy_vs_t1, seq.size());
        }

        // ---- Part B: End-to-end NgramSuffixAdapter speculative decode vs T=1 undrafted decode ----
        {
            // Seed prompt using the active 5-token alphabet + a unique marker token (99) at the end so the very
            // first step has 0-match fallback, followed by rich repeated n-gram matches (full accept + rollback).
            const std::vector<int32_t> seed_prompt = {0, 1, 2, 3, 4, 0, 1, 2};
            std::vector<int32_t> prompt = {0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 1, 0, 2, 4, 3, 99};
            const std::vector<int32_t> t2_prompt = {0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 1, 0, 2, 4, 3, 99, 0, 1, 2};
            std::vector<int32_t> rep_prompt = t2_prompt;
            rep_prompt.push_back(77);   // unseen marker ensures >= 1 zero-match step at generation start!

            // Compute exact T=1 reference on `rep_prompt` (sid=12) for 40 tokens
            const int kRepGen = 40;
            std::vector<int32_t> rep_ref_toks;
            std::vector<std::vector<float>> rep_ref_lgs;
            {
                std::vector<PageId> p12;
                CHECK(hook.bind_stream(12, {}, err), "%s: bind 12", tag);
                std::vector<float> lg;
                int64_t pos = 0;
                for (int32_t t : rep_prompt) step_one(12, t, pos++, p12, lg);
                int32_t cur = m10b_synth::argmax_f(lg);
                for (int step = 0; step < kRepGen; ++step) {
                    rep_ref_toks.push_back(cur);
                    rep_ref_lgs.push_back(lg);
                    if (step + 1 < kRepGen) {
                        step_one(12, cur, pos++, p12, lg);
                        cur = m10b_synth::argmax_f(lg);
                    }
                }
                hook.unbind_stream(12);
                for (PageId p : p12) kv.release_page(p);
            }

            size_t vram_free_0 = 0, vram_tot_0 = 0, vram_free_1 = 0, vram_tot_1 = 0;
            cudaMemGetInfo(&vram_free_0, &vram_tot_0);
            auto ng = hydragen::DrafterRegistry::instance().create("ngram");
            CHECK(ng != nullptr, "%s: create(ngram)", tag);
            hydragen::DrafterOpenConfig ng_cfg;
            ng_cfg.geometry = &rg;
            ng_cfg.max_draft = 4;
            CHECK(ng->open(ng_cfg, err), "%s: ngram open: %s", tag, err.c_str());
            CHECK(ng->bind_stream(11, err), "%s: ngram bind_stream(11)", tag);
            cudaMemGetInfo(&vram_free_1, &vram_tot_1);
            CHECK(ng->vram_bytes() == 0 && !hook.taps_enabled() && hook.tap_bytes() == 0,
                  "%s: ngram 0 B VRAM and 0 B tap_bytes", tag);
            CHECK(vram_free_0 == vram_free_1, "%s: ngram open/bind VRAM delta == 0 B (before=%zu after=%zu)",
                  tag, vram_free_0, vram_free_1);

            // Multi-turn LCP adoption across Turn 1 -> Turn 2 -> Turn 3, then run speculative decode on sid=11!
            CHECK(!ng->begin_turn(11, prompt.data(), (int64_t) prompt.size()), "%s: ng Turn 1 cold", tag);
            CHECK(ng->begin_turn(11, t2_prompt.data(), (int64_t) t2_prompt.size()), "%s: ng Turn 2 LCP adopt", tag);
            CHECK(ng->begin_turn(11, rep_prompt.data(), (int64_t) rep_prompt.size()), "%s: ng Turn 3 LCP adopt", tag);
            std::vector<PageId> p11;
            CHECK(hook.bind_stream(11, {}, err), "%s: bind 11", tag);
            std::vector<float> cur_lg;
            int64_t pos = 0;
            for (int32_t t : rep_prompt) step_one(11, t, pos++, p11, cur_lg);

            std::vector<int32_t> spec_toks;
            std::vector<std::vector<float>> spec_lgs;
            int32_t anchor = m10b_synth::argmax_f(cur_lg);
            spec_toks.push_back(anchor);
            spec_lgs.push_back(cur_lg);

            int64_t zero_match_steps = 0, spec_wins = 0, rollbacks = 0, full_accepts = 0;
            hydragen::StaticKSpecScheduler sched(4, 0.0f);
            while ((int) spec_toks.size() < kRepGen) {
                hydragen::DraftLaunchInput in{};
                in.pos0 = pos;
                in.anchor_token = anchor;
                in.max_draft = 4;
                CHECK(ng->draft_launch(11, in, err), "%s: ng draft_launch: %s", tag, err.c_str());
                int32_t dids[8] = {}; float dprobs[8] = {};
                const int64_t nd = ng->draft_finish(11, dids, dprobs, 8, err);
                CHECK(nd >= 0, "%s: ng draft_finish", tag);
                const int64_t into = pos % geo.page_tokens;
                int row_cap = std::min(5, (int) (kRepGen - (int) spec_toks.size() + 1));
                if (into != 0) row_cap = std::min(row_cap, (int) (geo.page_tokens - into));
                const int kd = sched.plan_solo(dprobs, (int) nd, row_cap);
                if (kd < 1) {
                    ++zero_match_steps;
                    step_one(11, anchor, pos, p11, cur_lg);
                    ++pos;
                    const int32_t nxt = m10b_synth::argmax_f(cur_lg);
                    ng->on_commit_rollback(11, 0, 0, &nxt, 1, pos, 0);
                    spec_toks.push_back(nxt);
                    spec_lgs.push_back(cur_lg);
                    anchor = nxt;
                } else {
                    ++spec_wins;
                    std::vector<int32_t> run;
                    run.push_back(anchor);
                    for (int j = 0; j < kd; ++j) run.push_back(dids[j]);
                    std::vector<std::vector<float>> wlgs;
                    // Run verify first, determine n_keep by greedy match against drafts, then commit_speculative!
                    ensure_page(11, pos, p11);
                    std::vector<CompositionHook::WindowRow> wrows;
                    for (size_t j = 0; j < run.size(); ++j) {
                        CompositionHook::WindowRow wr{};
                        wr.stream_id = 11; wr.token = run[j]; wr.pos = pos + (int64_t) j;
                        wr.first = false; wr.need_logits = true; wr.speculative = true;
                        wrows.push_back(wr);
                    }
                    StepRow sr{}; sr.stream_id = 11; sr.tokens = (int64_t) run.size(); sr.prefix_cells = pos; sr.decode = true;
                    StepBatch batch; batch.rows = {sr};
                    WideBatchExecutor::Stats st;
                    CHECK(hook.begin_window(wrows, ex.stream(), err), "%s: ng begin_window: %s", tag, err.c_str());
                    CHECK(ex.run(batch, StreamDeviceTable{}, st, err), "%s: ng ex.run: %s", tag, err.c_str());
                    CHECK(hook.finish_window(wrows, ex.stream(), err), "%s: ng finish_window: %s", tag, err.c_str());
                    CHECK(cudaStreamSynchronize(ex.stream()) == cudaSuccess, "%s: ng sync", tag);
                    wlgs.resize(run.size());
                    std::vector<int32_t> emitted;
                    int n_keep = kd + 1;
                    for (int j = 0; j <= kd; ++j) {
                        wlgs[(size_t) j].resize((size_t) NV);
                        CHECK(cudaMemcpy(wlgs[(size_t) j].data(), hook.logits_row((size_t) j),
                                         (size_t) NV * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "%s: ng D2H", tag);
                        const int32_t t = m10b_synth::argmax_f(wlgs[(size_t) j]);
                        emitted.push_back(t);
                        n_keep = j + 1;
                        if (j < kd && t != dids[j]) break;
                        if ((int) spec_toks.size() + (int) emitted.size() >= kRepGen) break;
                    }
                    CHECK(hook.commit_speculative(11, n_keep, ex.stream(), err), "%s: ng commit: %s", tag, err.c_str());
                    CHECK(cudaStreamSynchronize(ex.stream()) == cudaSuccess, "%s: ng commit sync", tag);
                    if (n_keep < kd + 1) ++rollbacks; else ++full_accepts;
                    ng->on_commit_rollback(11, kd, n_keep - 1, emitted.data(), (int64_t) emitted.size(), pos + 1, 0);
                    sched.note_round_result(kd, n_keep - 1, st.ms_window);
                    pos += n_keep;
                    for (int j = 0; j < n_keep; ++j) {
                        spec_toks.push_back(emitted[(size_t) j]);
                        spec_lgs.push_back(wlgs[(size_t) j]);
                    }
                    anchor = emitted.back();
                }
            }

            CHECK(spec_toks.size() == rep_ref_toks.size(), "%s: ngram gen len mismatch", tag);
            int exact_toks = 0;
            float max_logit_diff = 0.0f;
            for (size_t i = 0; i < rep_ref_toks.size(); ++i) {
                if (spec_toks[i] == rep_ref_toks[i]) ++exact_toks;
                for (int64_t j = 0; j < NV; ++j) {
                    max_logit_diff = std::max(max_logit_diff,
                                              std::fabs(spec_lgs[i][(size_t) j] - rep_ref_lgs[i][(size_t) j]));
                }
            }
            const auto ng_cen = ng->census();
            CHECK(exact_toks == kRepGen, "%s: ngram exact greedy %d/%d", tag, exact_toks, kRepGen);
            CHECK(max_logit_diff < 1e-4f, "%s: ngram max_logit_diff=%.3e", tag, (double) max_logit_diff);
            CHECK(ng_cen.accepted > 0 && spec_wins > 0,
                  "%s: ngram accepted=%lld spec_wins=%lld (expected > 0)",
                  tag, (long long) ng_cen.accepted, (long long) spec_wins);
            CHECK(ng_cen.ring_adopts >= 2, "%s: ngram multi-turn adopts=%lld (expected >= 2)",
                  tag, (long long) ng_cen.ring_adopts);
            ng->unbind_stream(11);
            hook.unbind_stream(11);
            for (PageId p : p11) kv.release_page(p);
            std::printf("  %s NgramSuffixAdapter e2e: greedy=%d/%d max_logit_diff=%.3e spec_wins=%lld acc=%lld/%lld full=%lld rb=%lld zero_match=%lld vram=0B PASS\n",
                        tag, exact_toks, kRepGen, (double) max_logit_diff, (long long) spec_wins,
                        (long long) ng_cen.accepted, (long long) ng_cen.proposed,
                        (long long) full_accepts, (long long) rollbacks, (long long) zero_match_steps);
        }

        ex.close();
        hook.close();
        CHECK(states.close() == 0, "%s: StreamStatePool leaks", tag);
        CHECK(kv.close() == 0, "%s: PagedKvPool leaks", tag);
        pool.close();
        mc.close();
    };

    run_gpu_spec_suite(true, "qwen36_35b_a3b");
    run_gpu_spec_suite(false, "qwen4_35b_a3b");

    std::filesystem::remove_all(tmp, ec);
    OK("M11: DrafterRegistry, ISpecScheduler, Dflash2Adapter S1, S2 GDN commit graph (0.000e+00), and NgramSuffixAdapter e2e on Qwen3.6 + Qwen4 verified");
}

// ========================================================================================================
// Milestone M12 (M12-A + M12-B): Looped-Core Layer Schedule + Pluggable Multi-LoRA / Per-Visit LoRA
// ========================================================================================================
namespace m12_synth {

static bool build_mapped_model(const std::filesystem::path& gguf_path, bool is_q36,
                               int64_t n_phys_base, const std::vector<int64_t>& layer_map,
                               m10b_synth::CpuModel& ref) {
    using namespace m10b_synth;
    const int64_t N = 2048, NFF = 512, NFF_SH = 512, NE = 16, K = 8, NV = 256;
    const int64_t NH = 16, NKV = 2, HD = 256, NROT = 64;
    const int64_t HK = 16, HV = 32, S = 128, DCONV = 4;
    const int64_t C = 2 * HK * S + HV * S;
    const int64_t ZV = HV * S;
    const int64_t NL = (int64_t) layer_map.size();
    const int64_t HC = is_q36 ? 0 : 4;
    const int64_t LR = is_q36 ? 0 : 256;
    const double rope_base = is_q36 ? 10000000.0 : 1000000.0;
    const std::string arch = is_q36 ? "qwen35moe" : "qwen4exp";
    const std::string pfx = arch + ".";

    std::vector<GgufKv> kvs = {
        {"general.alignment", 4u, 32u, 0.0f, ""},
        {"general.architecture", 8u, 0u, 0.0f, arch},
        {pfx + "block_count", 4u, (uint32_t) NL, 0.0f, ""},
        {pfx + "embedding_length", 4u, (uint32_t) N, 0.0f, ""},
        {pfx + "feed_forward_length", 4u, (uint32_t) NFF, 0.0f, ""},
        {pfx + "expert_feed_forward_length", 4u, (uint32_t) NFF, 0.0f, ""},
        {pfx + "expert_shared_feed_forward_length", 4u, (uint32_t) NFF_SH, 0.0f, ""},
        {pfx + "expert_count", 4u, (uint32_t) NE, 0.0f, ""},
        {pfx + "expert_used_count", 4u, (uint32_t) K, 0.0f, ""},
        {pfx + "attention.head_count", 4u, (uint32_t) NH, 0.0f, ""},
        {pfx + "attention.head_count_kv", 4u, (uint32_t) NKV, 0.0f, ""},
        {pfx + "attention.key_length", 4u, (uint32_t) HD, 0.0f, ""},
        {pfx + "attention.value_length", 4u, (uint32_t) HD, 0.0f, ""},
        {pfx + "attention.layer_norm_rms_epsilon", 6u, 0u, 1e-6f, ""},
        {pfx + "rope.dimension_count", 4u, (uint32_t) NROT, 0.0f, ""},
        {pfx + "rope.freq_base", 6u, 0u, (float) rope_base, ""},
        {pfx + "full_attention_interval", 4u, 4u, 0.0f, ""},
        {pfx + "ssm.conv_kernel", 4u, (uint32_t) DCONV, 0.0f, ""},
        {pfx + "ssm.state_size", 4u, (uint32_t) S, 0.0f, ""},
        {pfx + "ssm.group_count", 4u, (uint32_t) HK, 0.0f, ""},
        {pfx + "ssm.time_step_rank", 4u, (uint32_t) HV, 0.0f, ""},
        {pfx + "ssm.inner_size", 4u, (uint32_t) ZV, 0.0f, ""},
        {pfx + "context_length", 4u, 262144u, 0.0f, ""},
    };
    if (is_q36) kvs.push_back({pfx + "nextn_predict_layers", 4u, 0u, 0.0f, ""});
    if (!is_q36) {
        kvs.push_back({pfx + "hyper_connection.count", 4u, (uint32_t) HC, 0.0f, ""});
        kvs.push_back({pfx + "hyper_connection.low_rank", 4u, (uint32_t) LR, 0.0f, ""});
        kvs.push_back({pfx + "attention.indexer.head_count", 4u, 4u, 0.0f, ""});
        kvs.push_back({pfx + "attention.indexer.key_length", 4u, 128u, 0.0f, ""});
        kvs.push_back({pfx + "attention.indexer.block_size", 4u, 4u, 0.0f, ""});
        kvs.push_back({pfx + "attention.indexer.top_k", 4u, 2048u, 0.0f, ""});
    }

    // Generate deterministic physical layer templates once so cloned unrolled layers are byte-identical.
    std::vector<std::vector<std::pair<std::string, QTensor>>> phys_layers((size_t) n_phys_base);
    uint64_t seed = is_q36 ? 0x12360001ull : 0x12400001ull;
    std::vector<GgufEntry> entries;
    ref = CpuModel{};
    ref.gdn_silu = is_q36;
    auto add_global = [&](const std::string& name, QTensor qt) {
        ref.w[name] = qt.f32;
        entries.push_back({name, std::move(qt)});
    };
    add_global("token_embd.weight", make_q8_0(N, NV, seed++, 0.35f));
    add_global("output.weight", make_q8_0(N, NV, seed++, 0.14f));
    if (is_q36) {
        add_global("output_norm.weight", make_f32({(uint64_t) N}, seed++, 0.85f, 1.15f));
    } else {
        add_global("output_hc_norm.weight", make_f32({(uint64_t) (HC * N)}, seed++, 0.85f, 1.15f));
        add_global("output_hc_down.weight", make_f32({(uint64_t) (HC * N), (uint64_t) LR}, seed++, -0.04f, 0.04f, true));
        add_global("output_hc_up.weight", make_f32({(uint64_t) LR, (uint64_t) (HC * N)}, seed++, -0.04f, 0.04f, true));
    }
    for (int64_t pl = 0; pl < n_phys_base; ++pl) {
        auto& vec = phys_layers[(size_t) pl];
        auto addp = [&](const std::string& suf, QTensor qt) { vec.emplace_back(suf, std::move(qt)); };
        if (is_q36) {
            addp("attn_norm.weight", make_f32({(uint64_t) N}, seed++, 0.85f, 1.15f));
            addp("post_attention_norm.weight", make_f32({(uint64_t) N}, seed++, 0.85f, 1.15f));
        } else {
            for (const char* p : {"hc_attn_", "hc_ffn_"}) {
                addp(std::string(p) + "norm.weight", make_f32({(uint64_t) (HC * N)}, seed++, 0.85f, 1.15f));
                addp(std::string(p) + "down.weight", make_f32({(uint64_t) (HC * N), (uint64_t) LR}, seed++, -0.03f, 0.03f, true));
                addp(std::string(p) + "up.weight", make_f32({(uint64_t) LR, (uint64_t) (HC * N)}, seed++, -0.03f, 0.03f, true));
                addp(std::string(p) + "inject.weight", make_f32({(uint64_t) (HC * N), (uint64_t) HC}, seed++, -0.03f, 0.03f, true));
            }
        }
        const bool qsa = ((pl + 1) % 4 == 0);
        if (!qsa) {
            addp("attn_qkv.weight", make_q8_0(N, C, seed++, 0.02f));
            addp("attn_gate.weight", make_q8_0(N, ZV, seed++, 0.025f));
            addp("ssm_out.weight", make_q8_0(ZV, N, seed++, 0.02f));
            addp("ssm_alpha.weight", make_f32({(uint64_t) N, (uint64_t) HV}, seed++, -0.02f, 0.02f, true));
            addp("ssm_beta.weight", make_f32({(uint64_t) N, (uint64_t) HV}, seed++, -0.02f, 0.02f, true));
            addp("ssm_conv1d.weight", make_f32({(uint64_t) DCONV, (uint64_t) C}, seed++, -0.2f, 0.2f));
            addp("ssm_norm.weight", make_f32({(uint64_t) S}, seed++, 0.85f, 1.15f));
            addp("ssm_dt.bias", make_f32({(uint64_t) HV}, seed++, -0.4f, 0.4f));
            addp("ssm_a", make_f32({(uint64_t) HV}, seed++, -0.5f, -0.1f));
        } else {
            addp("attn_q.weight", make_q8_0(N, NH * 2 * HD, seed++, 0.02f));
            addp("attn_k.weight", make_q8_0(N, NKV * HD, seed++, 0.02f));
            addp("attn_v.weight", make_q8_0(N, NKV * HD, seed++, 0.02f));
            addp("attn_output.weight", make_q8_0(NH * HD, N, seed++, 0.02f));
            addp("attn_q_norm.weight", make_f32({(uint64_t) HD}, seed++, 0.85f, 1.15f));
            addp("attn_k_norm.weight", make_f32({(uint64_t) HD}, seed++, 0.85f, 1.15f));
            if (!is_q36) {
                addp("indexer.k_proj.weight", make_f32({(uint64_t) N, 128u}, seed++, -0.02f, 0.02f, true));
                addp("indexer.q_proj.weight", make_f32({(uint64_t) N, 512u}, seed++, -0.02f, 0.02f, true));
                addp("indexer.k_norm.weight", make_f32({128u}, seed++, 0.85f, 1.15f));
                addp("indexer.q_norm.weight", make_f32({128u}, seed++, 0.85f, 1.15f));
            }
        }
        addp("ffn_gate_inp.weight", make_f32({(uint64_t) N, (uint64_t) NE}, seed++, -0.02f, 0.02f, true));
        addp("ffn_gate_inp_shexp.weight", make_f32({(uint64_t) N}, seed++, -0.02f, 0.02f, true));
        addp("ffn_gate_shexp.weight", make_q8_0(N, NFF_SH, seed++, 0.02f));
        addp("ffn_up_shexp.weight", make_q8_0(N, NFF_SH, seed++, 0.02f));
        addp("ffn_down_shexp.weight", make_q8_0(NFF_SH, N, seed++, 0.02f));
        addp("ffn_gate_exps.weight", make_q4_k(N, NFF, NE, seed++, 0.02f));
        addp("ffn_up_exps.weight", make_q4_k(N, NFF, NE, seed++, 0.02f));
        addp("ffn_down_exps.weight", make_q5_k(NFF, N, NE, seed++, 0.02f));
    }
    for (int64_t out_l = 0; out_l < NL; ++out_l) {
        const int64_t src_l = layer_map[(size_t) out_l];
        const std::string bp = "blk." + std::to_string(out_l) + ".";
        for (const auto& kv : phys_layers[(size_t) src_l]) {
            ref.w[bp + kv.first] = kv.second.f32;
            entries.push_back({bp + kv.first, kv.second});
        }
    }
    return write_synth_gguf(gguf_path, kvs, entries);
}

static std::vector<float> make_mat(size_t n, uint64_t seed, float amp) {
    m10b_synth::Rng rng(seed);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i)
        v[i] = m10b_synth::bf16_to_f32(m10b_synth::f32_to_bf16(rng.uniform(-amp, amp)));
    return v;
}

static void add_fused_dense_delta(std::vector<float>& W, int64_t in_dim, int64_t out_dim, int32_t rank, float scale,
                                  const std::vector<float>& A, const std::vector<float>& B) {
    for (int64_t o = 0; o < out_dim; ++o) {
        for (int64_t i = 0; i < in_dim; ++i) {
            double acc = 0.0;
            for (int32_t r = 0; r < rank; ++r)
                acc += (double) B[(size_t) o * (size_t) rank + (size_t) r] *
                       (double) A[(size_t) r * (size_t) in_dim + (size_t) i];
            W[(size_t) o * (size_t) in_dim + (size_t) i] += (float) (acc * (double) scale);
        }
    }
}

struct MoeLoraSpec {
    int32_t rank = 0;
    float scale = 0.0f;
    std::vector<float> A;  // [NE, rank, N]
    std::vector<float> B;  // [NE, N, rank]
};

static std::vector<float> cpu_step_with_moe_lora(m10b_synth::CpuModel& ref, int32_t tok, int64_t pos,
                                                 const std::map<int64_t, MoeLoraSpec>& moe_loras) {
    using namespace m10b_synth;
    const auto& g = ref.g;
    const int64_t N = g.n_embd, HC = g.hc, LR = g.hc_lr, NE = g.n_expert, K = g.n_expert_used;
    const int64_t NFF = g.n_ff, NFF_SH = g.n_ff_shexp, NH = g.n_head, NKV = g.n_head_kv, HD = g.head_dim;
    const int64_t C = g.ssm_conv_channels, HK = g.ssm_k_heads, HV = g.ssm_v_heads, S = g.ssm_state_size;
    const float eps = (float) g.rms_eps;
    const bool has_hc = g.has_hyper_connections();
    const int64_t D = has_hc ? HC * N : N;

    std::vector<float> R((size_t) D, 0.0f);
    const auto& emb = ref.w.at("token_embd.weight");
    if (has_hc) {
        for (int64_t c = 0; c < HC; ++c)
            std::memcpy(R.data() + c * N, emb.data() + (size_t) tok * N, (size_t) N * 4);
    } else {
        std::memcpy(R.data(), emb.data() + (size_t) tok * N, (size_t) N * 4);
    }
    std::vector<float> bo((size_t) N, 0.0f), mixed((size_t) N, 0.0f);
    std::vector<float> inj((size_t) (has_hc ? HC : 1), 0.0f), inj2((size_t) (has_hc ? HC : 1), 0.0f);
    auto gr_read = [&](const std::string& pfx, bool apply, const std::vector<float>& inj_prev,
                       std::vector<float>* inj_out) {
        if (!has_hc) {
            if (apply) for (int64_t d = 0; d < N; ++d) R[d] += bo[d];
            rms_norm(R.data(), ref.w.at(pfx).data(), mixed.data(), N, eps);
            return;
        }
        if (apply) {
            for (int64_t c = 0; c < HC; ++c) {
                const float gw = 2.0f * sigmoid_f(inj_prev[c] / (float) HC);
                for (int64_t d = 0; d < N; ++d) R[c * N + d] += bo[d] * gw;
            }
        }
        const auto& wn = ref.w.at(pfx + "norm.weight");
        const auto& wd = ref.w.at(pfx + "down.weight");
        const auto& wu = ref.w.at(pfx + "up.weight");
        std::vector<float> xn((size_t) D);
        for (int64_t c = 0; c < HC; ++c) rms_norm(R.data() + c * N, wn.data() + c * N, xn.data() + c * N, N, eps);
        std::vector<float> lo((size_t) LR);
        matvec(xn.data(), wd.data(), lo.data(), D, LR);
        for (int64_t i = 0; i < LR; ++i) lo[i] = silu_f(lo[i] / (float) HC);
        if (inj_out) {
            const auto& wi = ref.w.at(pfx + "inject.weight");
            matvec(xn.data(), wi.data(), inj_out->data(), D, HC);
        }
        std::vector<float> up((size_t) D);
        matvec(lo.data(), wu.data(), up.data(), LR, D);
        std::fill(mixed.begin(), mixed.end(), 0.0f);
        for (int64_t c = 0; c < HC; ++c)
            for (int64_t d = 0; d < N; ++d)
                mixed[d] += xn[c * N + d] * sigmoid_f(up[c * N + d]);
        for (int64_t d = 0; d < N; ++d) mixed[d] /= (float) HC;
    };

    int64_t gi = 0, qi = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const std::string bp = "blk." + std::to_string(l) + ".";
        gr_read(has_hc ? (bp + "hc_attn_") : (bp + "attn_norm.weight"), l > 0, inj2, has_hc ? &inj : nullptr);
        if (!strata::core::is_qsa_layer(g, l)) {
            std::vector<float> qkv((size_t) C), z((size_t) (HV * S)), alpha((size_t) HV), beta((size_t) HV);
            matvec(mixed.data(), ref.w.at(bp + "attn_qkv.weight").data(), qkv.data(), N, C);
            matvec(mixed.data(), ref.w.at(bp + "attn_gate.weight").data(), z.data(), N, HV * S);
            matvec(mixed.data(), ref.w.at(bp + "ssm_alpha.weight").data(), alpha.data(), N, HV);
            matvec(mixed.data(), ref.w.at(bp + "ssm_beta.weight").data(), beta.data(), N, HV);
            const auto& wdt = ref.w.at(bp + "ssm_dt.bias");
            const auto& wsa = ref.w.at(bp + "ssm_a");
            const auto& wc = ref.w.at(bp + "ssm_conv1d.weight");
            const auto& wnm = ref.w.at(bp + "ssm_norm.weight");
            std::vector<float> gate((size_t) HV), bv((size_t) HV);
            for (int64_t h = 0; h < HV; ++h) {
                const float v = alpha[h] + wdt[h];
                const float sp = v > 20.0f ? v : std::log1p(std::exp(v));
                gate[h] = std::exp(sp * wsa[h]);
                bv[h] = sigmoid_f(beta[h]);
            }
            auto& hist = ref.gdn_conv[(size_t) gi];
            std::vector<float> hbuf((size_t) C);
            for (int64_t c = 0; c < C; ++c) {
                const float v0 = hist[c * 3 + 0], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2], x = qkv[c];
                hist[c * 3 + 0] = v1; hist[c * 3 + 1] = v2; hist[c * 3 + 2] = x;
                hbuf[c] = silu_f(v0 * wc[c * 4 + 0] + v1 * wc[c * 4 + 1] + v2 * wc[c * 4 + 2] + x * wc[c * 4 + 3]);
            }
            for (int64_t h = 0; h < 2 * HK; ++h) {
                double ss = 0.0;
                for (int64_t d = 0; d < S; ++d) ss += (double) hbuf[h * S + d] * (double) hbuf[h * S + d];
                const float sc = 1.0f / std::sqrt((float) ss + eps);
                for (int64_t d = 0; d < S; ++d) hbuf[h * S + d] *= sc;
            }
            auto& st = ref.gdn_state[(size_t) gi];
            std::vector<float> y((size_t) (HV * S));
            const int64_t qk = HK * S;
            const float inv_sqrt_s = 1.0f / std::sqrt((float) S);
            for (int64_t h = 0; h < HV; ++h) {
                const int64_t qh = h % HK;
                const float* qh_p = hbuf.data() + qh * S;
                const float* kh_p = hbuf.data() + qk + qh * S;
                const float* vh_p = hbuf.data() + 2 * qk + h * S;
                float* st_h = st.data() + h * S * S;
                std::vector<float> oc((size_t) S, 0.0f);
                for (int64_t col = 0; col < S; ++col) {
                    double kv = 0.0;
                    for (int64_t r = 0; r < S; ++r) kv += (double) st_h[r * S + col] * (double) kh_p[r];
                    const float delta = (vh_p[col] - gate[h] * (float) kv) * bv[h];
                    double o = 0.0;
                    for (int64_t r = 0; r < S; ++r) {
                        const float nv = gate[h] * st_h[r * S + col] + kh_p[r] * delta;
                        st_h[r * S + col] = nv;
                        o += (double) nv * (double) qh_p[r];
                    }
                    oc[col] = (float) o * inv_sqrt_s;
                }
                double ss = 0.0;
                for (int64_t col = 0; col < S; ++col) ss += (double) oc[col] * (double) oc[col];
                const float sc = 1.0f / std::sqrt((float) (ss / (double) S) + eps);
                for (int64_t col = 0; col < S; ++col) {
                    const float zv = z[h * S + col];
                    const float gv = ref.gdn_silu ? silu_f(zv) : sigmoid_f(zv);
                    y[h * S + col] = oc[col] * sc * wnm[col] * gv;
                }
            }
            for (float& sv : st) (void) sv;
            matvec(y.data(), ref.w.at(bp + "ssm_out.weight").data(), bo.data(), HV * S, N);
            ++gi;
        } else {
            std::vector<float> kcur((size_t) (NKV * HD)), vcur((size_t) (NKV * HD)), qfull((size_t) (NH * 2 * HD));
            matvec(mixed.data(), ref.w.at(bp + "attn_k.weight").data(), kcur.data(), N, NKV * HD);
            matvec(mixed.data(), ref.w.at(bp + "attn_v.weight").data(), vcur.data(), N, NKV * HD);
            matvec(mixed.data(), ref.w.at(bp + "attn_q.weight").data(), qfull.data(), N, NH * 2 * HD);
            const auto& wkn = ref.w.at(bp + "attn_k_norm.weight");
            const auto& wqn = ref.w.at(bp + "attn_q_norm.weight");
            for (int64_t h = 0; h < NKV; ++h) {
                rms_norm(kcur.data() + h * HD, wkn.data(), kcur.data() + h * HD, HD, eps);
                rope_neox_cpu(kcur.data() + h * HD, g.n_rot, pos, g.rope_freq_base);
            }
            ref.k_cache[(size_t) qi].push_back(kcur);
            ref.v_cache[(size_t) qi].push_back(vcur);
            std::vector<float> aout((size_t) (NH * HD), 0.0f);
            const int64_t G = NH / NKV;
            const float inv_sqrt_hd = 1.0f / std::sqrt((float) HD);
            const size_t n_kv = ref.k_cache[(size_t) qi].size();
            for (int64_t h = 0; h < NH; ++h) {
                const int64_t kvh = h / G;
                std::vector<float> qh((size_t) HD);
                std::memcpy(qh.data(), qfull.data() + h * 2 * HD, (size_t) HD * 4);
                rms_norm(qh.data(), wqn.data(), qh.data(), HD, eps);
                rope_neox_cpu(qh.data(), g.n_rot, pos, g.rope_freq_base);
                std::vector<float> sc(n_kv);
                float mx = -1e30f;
                for (size_t p = 0; p < n_kv; ++p) {
                    double dot = 0.0;
                    const float* kp = ref.k_cache[(size_t) qi][p].data() + kvh * HD;
                    for (int64_t d = 0; d < HD; ++d) dot += (double) qh[d] * (double) kp[d];
                    sc[p] = (float) dot * inv_sqrt_hd;
                    if (sc[p] > mx) mx = sc[p];
                }
                double sum = 0.0;
                for (size_t p = 0; p < n_kv; ++p) { sc[p] = std::exp(sc[p] - mx); sum += sc[p]; }
                const float* gate_h = qfull.data() + h * 2 * HD + HD;
                for (int64_t d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (size_t p = 0; p < n_kv; ++p)
                        acc += (sc[p] / sum) * (double) ref.v_cache[(size_t) qi][p][kvh * HD + d];
                    aout[h * HD + d] = (float) acc * sigmoid_f(gate_h[d]);
                }
            }
            matvec(aout.data(), ref.w.at(bp + "attn_output.weight").data(), bo.data(), NH * HD, N);
            ++qi;
        }
        gr_read(has_hc ? (bp + "hc_ffn_") : (bp + "post_attention_norm.weight"), true, inj, has_hc ? &inj2 : nullptr);
        std::vector<float> rl((size_t) NE);
        matvec(mixed.data(), ref.w.at(bp + "ffn_gate_inp.weight").data(), rl.data(), N, NE);
        float rmx = rl[0];
        for (int64_t e = 1; e < NE; ++e) if (rl[e] > rmx) rmx = rl[e];
        std::vector<double> rp((size_t) NE);
        double rsum = 0.0;
        for (int64_t e = 0; e < NE; ++e) { rp[e] = std::exp((double) rl[e] - (double) rmx); rsum += rp[e]; }
        for (int64_t e = 0; e < NE; ++e) rp[e] /= rsum;
        std::vector<int64_t> ord((size_t) NE);
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) { return rp[a] > rp[b]; });
        double wsum = 0.0;
        for (int64_t k = 0; k < K; ++k) wsum += rp[ord[k]];
        const double denom = std::max(wsum, std::ldexp(1.0, -14));

        std::fill(bo.begin(), bo.end(), 0.0f);
        const auto& wg_e = ref.w.at(bp + "ffn_gate_exps.weight");
        const auto& wu_e = ref.w.at(bp + "ffn_up_exps.weight");
        const auto& wd_e = ref.w.at(bp + "ffn_down_exps.weight");
        std::vector<float> hg((size_t) NFF), hu((size_t) NFF), hh((size_t) NFF), hd((size_t) N);
        const auto mit = moe_loras.find(l);
        for (int64_t k = 0; k < K; ++k) {
            const int64_t e = ord[k];
            const float rw = (float) (rp[e] / denom);
            matvec(mixed.data(), wg_e.data() + (size_t) e * N * NFF, hg.data(), N, NFF);
            matvec(mixed.data(), wu_e.data() + (size_t) e * N * NFF, hu.data(), N, NFF);
            for (int64_t i = 0; i < NFF; ++i) hh[i] = silu_f(hg[i]) * hu[i];
            matvec(hh.data(), wd_e.data() + (size_t) e * NFF * N, hd.data(), NFF, N);
            for (int64_t d = 0; d < N; ++d) bo[d] += rw * hd[d];
            if (mit != moe_loras.end()) {
                const MoeLoraSpec& ms = mit->second;
                std::vector<float> tmp((size_t) ms.rank, 0.0f);
                const float* Ae = ms.A.data() + (size_t) e * (size_t) ms.rank * (size_t) N;
                const float* Be = ms.B.data() + (size_t) e * (size_t) N * (size_t) ms.rank;
                for (int32_t r = 0; r < ms.rank; ++r) {
                    double acc = 0.0;
                    for (int64_t i = 0; i < N; ++i) acc += (double) mixed[i] * (double) Ae[(size_t) r * (size_t) N + (size_t) i];
                    tmp[(size_t) r] = (float) acc;
                }
                for (int64_t d = 0; d < N; ++d) {
                    double acc = 0.0;
                    for (int32_t r = 0; r < ms.rank; ++r) acc += (double) tmp[(size_t) r] * (double) Be[(size_t) d * (size_t) ms.rank + (size_t) r];
                    bo[d] += rw * ms.scale * (float) acc;
                }
            }
        }
        std::vector<float> shg((size_t) NFF_SH), shu((size_t) NFF_SH), shh((size_t) NFF_SH), shd((size_t) N);
        matvec(mixed.data(), ref.w.at(bp + "ffn_gate_shexp.weight").data(), shg.data(), N, NFF_SH);
        matvec(mixed.data(), ref.w.at(bp + "ffn_up_shexp.weight").data(), shu.data(), N, NFF_SH);
        for (int64_t i = 0; i < NFF_SH; ++i) shh[i] = silu_f(shg[i]) * shu[i];
        matvec(shh.data(), ref.w.at(bp + "ffn_down_shexp.weight").data(), shd.data(), NFF_SH, N);
        float sg_logit = 0.0f;
        matvec(mixed.data(), ref.w.at(bp + "ffn_gate_inp_shexp.weight").data(), &sg_logit, N, 1);
        const float sg = sigmoid_f(sg_logit);
        for (int64_t d = 0; d < N; ++d) bo[d] += sg * shd[d];
        if (l + 1 == g.n_layers) {
            if (has_hc) {
                for (int64_t c = 0; c < HC; ++c) {
                    const float gw = 2.0f * sigmoid_f(inj2[c] / (float) HC);
                    for (int64_t d = 0; d < N; ++d) R[c * N + d] += bo[d] * gw;
                }
            } else {
                for (int64_t d = 0; d < N; ++d) R[d] += bo[d];
            }
        }
    }
    gr_read(has_hc ? "output_hc_" : "output_norm.weight", false, inj2, nullptr);
    std::vector<float> logits((size_t) g.n_vocab);
    matvec(mixed.data(), ref.w.at("output.weight").data(), logits.data(), N, g.n_vocab);
    return logits;
}

}  // namespace m12_synth

static void test_m12_loop_lora() {
    sync_check("[m12 loop_lora]");
    std::printf("[m12 loop_lora]\n");
    std::string err;

    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "hg_m12_loop_lora_unit";
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::create_directories(tmp, ec);

    // 1. M12-A schedule parser, identity law, fingerprint, and prefix-seed isolation.
    {
        LinearLayerSchedule lin(8);
        CHECK(lin.validate(err), "LinearLayerSchedule(8) validate: %s", err.c_str());
        CHECK(schedule_is_identity(lin) && schedule_fingerprint(lin) == 0ull,
              "LinearLayerSchedule must be identity with fingerprint 0");

        auto parsed = parse_loop_schedule(8, "0..1:1,2..5:3,6..7:1", err);
        CHECK(parsed != nullptr, "parse_loop_schedule failed: %s", err.c_str());
        if (parsed) {
            CHECK(parsed->n_phys_layers() == 8 && parsed->n_visits() == 16,
                  "expected phys=8 visits=16, got %lld/%lld",
                  (long long) parsed->n_phys_layers(), (long long) parsed->n_visits());
            CHECK(!schedule_is_identity(*parsed) && schedule_fingerprint(*parsed) != 0ull,
                  "looped schedule must have non-zero fingerprint");
            CHECK(parsed->visit_count(0) == 1 && parsed->visit_count(2) == 3 && parsed->visit_count(6) == 1,
                  "visit_count mismatch");
            const int64_t expected[16] = {0,1, 2,3,4,5, 2,3,4,5, 2,3,4,5, 6,7};
            for (int64_t v = 0; v < 16; ++v)
                CHECK(parsed->weight_layer(v) == expected[v], "visit %lld phys mismatch", (long long) v);
        }
        std::string bad_err;
        CHECK(parse_loop_schedule(8, "0..9:1", bad_err) == nullptr, "out-of-range schedule must fail");
        CHECK(parse_loop_schedule(8, "2..5:0", bad_err) == nullptr, "zero-rep schedule must fail");
        CHECK(combine_prefix_seed(0ull, 0ull) == 0ull, "combine_prefix_seed(0,0) must be 0");
        const uint64_t cs_s = combine_prefix_seed(123ull, 0ull);
        const uint64_t cs_l = combine_prefix_seed(0ull, 456ull);
        const uint64_t cs_b = combine_prefix_seed(123ull, 456ull);
        CHECK(cs_s != 0ull && cs_l != 0ull && cs_b != 0ull && cs_s != cs_l && cs_b != cs_s && cs_b != cs_l,
              "combine_prefix_seed must domain-separate schedule and LoRA seeds");
    }

    // 2. M12-A End-to-End Looped-Core Equivalence (0.000e+00 bit-exact vs explicit 16-layer unrolled)
    //    across BOTH Qwen35MoeAdapter (is_q36=true) AND Qwen4ExpAdapter (is_q36=false):
    //    decode (§337 graph), bulk_prefill (70 tokens > 64-token page), speculative verify + commit_speculative
    //    (S2 commit graph), single-pin ExpertCache + ResidencyService visit_count > 1 prioritization, 0 leaks.
    const std::vector<int64_t> base8_map = {0,1,2,3,4,5,6,7};
    const std::vector<int64_t> unroll16_map = {0,1, 2,3,4,5, 2,3,4,5, 2,3,4,5, 6,7};
    for (bool is_q36 : {true, false}) {
        const char* tag = is_q36 ? "m12a_qwen36" : "m12a_qwen4";
        const std::filesystem::path p8 = tmp / (std::string(tag) + "_8l.gguf");
        const std::filesystem::path p16 = tmp / (std::string(tag) + "_16l.gguf");
        m10b_synth::CpuModel ref8, ref16;
        CHECK(m12_synth::build_mapped_model(p8, is_q36, 8, base8_map, ref8), "%s: build 8L", tag);
        CHECK(m12_synth::build_mapped_model(p16, is_q36, 8, unroll16_map, ref16), "%s: build 16L", tag);

        LoopedCoreSchedule sched_loop(8, {{0, 1, 1}, {2, 5, 3}, {6, 7, 1}});
        LinearLayerSchedule sched_unroll(16);
        CHECK(sched_loop.validate(err) && sched_unroll.validate(err), "%s: schedule validate", tag);

        struct Runner {
            ModelCore mc;
            VramPool pool;
            PagedKvPool kv;
            StreamStatePool states;
            CompositionHook hook;
            WideBatchExecutor ex;
            KvPageGeometry geo{};
            bool open_all(const std::filesystem::path& path, const ILayerSchedule& sched, bool with_tier,
                          std::string& e) {
                ModelCore::Config mcfg;
                mcfg.native_shards = {path.string()};
                mcfg.threads = 4;
                mcfg.include_ple_key = false;
                mcfg.host_expert_mode = ModelCore::HostExpertMode::kArena;
                if (!mc.open(mcfg, e)) return false;
                const auto& g = mc.geometry();
                if (!pool.open(192ll << 20, 0, e)) return false;
                geo = KvPageGeometry::for_model(g, 64, e, &sched);
                if (!e.empty()) return false;
                if (!kv.open(geo, pool, 64, e)) return false;
                if (!states.open(g, pool, e, false, &sched)) return false;
                if (with_tier) {
                    std::vector<int64_t> vw((size_t) g.n_layers, 1);
                    for (int64_t p = 0; p < g.n_layers; ++p) vw[(size_t) p] = sched.visit_count(p);
                    if (!mc.open_expert_tier(64ll << 20, 64ll << 20, e, false, 1,
                                             schedule_is_identity(sched) ? nullptr : &vw)) return false;
                }
                CompositionHook::Config hcfg;
                hcfg.max_cells = 512;
                hcfg.gdn_bf16 = false;
                hcfg.use_hits = false;
                hcfg.spec_invariant_pool = true;
                hcfg.pool_threads = 4;
                hcfg.native_gguf = path.string();
                hcfg.schedule = &sched;
                if (!hook.open(mc, kv, states, hcfg, e)) return false;
                std::vector<LayerHook*> hs((size_t) sched.n_visits(), &hook);
                if (!ex.open((int) sched.n_visits(), hs, e)) return false;
                hook.set_exec_stream(ex.stream());
                return true;
            }
            std::vector<std::vector<float>> run_decode(int64_t sid, const std::vector<int32_t>& toks,
                                                       std::vector<PageId>& pages, std::string& e) {
                std::vector<std::vector<float>> out;
                const int64_t NV = mc.geometry().n_vocab;
                for (size_t i = 0; i < toks.size(); ++i) {
                    const int64_t pos = (int64_t) i;
                    if (pos % geo.page_tokens == 0) {
                        const int64_t lp = pos / geo.page_tokens;
                        while ((int64_t) pages.size() < (lp + 1) * geo.n_qsa_layers) {
                            pages.push_back(kv.alloc_page((int) (pages.size() % geo.n_qsa_layers)));
                        }
                        if (!hook.update_pages(sid, pages, e, ex.stream())) return {};
                    }
                    CompositionHook::WindowRow wr{};
                    wr.stream_id = sid; wr.token = toks[i]; wr.pos = pos; wr.first = (pos == 0); wr.need_logits = true;
                    StepRow sr{}; sr.stream_id = sid; sr.tokens = 1; sr.prefix_cells = pos; sr.decode = true;
                    StepBatch batch; batch.rows = {sr};
                    WideBatchExecutor::Stats st;
                    if (!hook.begin_window({wr}, ex.stream(), e) ||
                        !ex.run(batch, StreamDeviceTable{}, st, e) ||
                        !hook.finish_window({wr}, ex.stream(), e) ||
                        cudaStreamSynchronize(ex.stream()) != cudaSuccess) return {};
                    std::vector<float> lg((size_t) NV);
                    cudaMemcpy(lg.data(), hook.logits_row(0), (size_t) NV * 4, cudaMemcpyDeviceToHost);
                    out.push_back(std::move(lg));
                }
                return out;
            }
            int64_t close_all() {
                ex.close();
                hook.close();
                const int64_t kl = kv.close();
                states.close();
                const int64_t pl = pool.leak_count();
                pool.close();
                mc.close();
                return kl + pl;
            }
        };

        // Run looped 8L model to completion BEFORE opening unrolled 16L model because sk::cpu::expert_layout()
        // is a process-global singleton populated by ModelCore::open().
        const std::vector<int32_t> dtoks = {9, 31, 77, 142, 18, 211};
        std::vector<int32_t> btoks(70);
        for (size_t i = 0; i < btoks.size(); ++i) btoks[i] = (int32_t) ((i * 29 + 7) % 256);

        auto run_bulk = [&](Runner& rn, int64_t sid) -> std::vector<float> {
            std::vector<PageId> pages;
            for (int64_t lp = 0; lp < 2; ++lp)
                for (int64_t qi = 0; qi < rn.geo.n_qsa_layers; ++qi)
                    pages.push_back(rn.kv.alloc_page((int) qi));
            CHECK(rn.hook.bind_stream(sid, pages, err), "%s: bulk bind", tag);
            CHECK(rn.hook.bulk_open(128, err), "%s: bulk open: %s", tag, err.c_str());
            struct Cb { int64_t nv; std::vector<float> out; bool ok = false; } cb{rn.mc.geometry().n_vocab, {}, false};
            cb.out.resize((size_t) cb.nv, 0.0f);
            auto on_lg = [](void* ctx, int64_t, const float* lg) {
                Cb* c = (Cb*) ctx;
                cudaMemcpy(c->out.data(), lg, (size_t) c->nv * 4, cudaMemcpyDeviceToHost);
                c->ok = true;
            };
            CHECK(rn.hook.bulk_prefill(sid, btoks.data(), (int64_t) btoks.size(), 0, rn.ex.stream(), err, 0, on_lg, &cb),
                  "%s: bulk_prefill: %s", tag, err.c_str());
            CHECK(cb.ok, "%s: bulk callback did not fire", tag);
            CHECK(rn.hook.bulk_close(rn.ex.stream(), err), "%s: bulk close", tag);
            rn.hook.unbind_stream(sid);
            for (PageId p : pages) rn.kv.release_page(p);
            return cb.out;
        };

        std::vector<std::vector<float>> lg_l, lg_u;
        std::vector<float> blg_l, blg_u;
        {
            Runner r_loop;
            const bool ok_l = r_loop.open_all(p8, sched_loop, true, err);
            CHECK(ok_l, "%s: open looped: %s", tag, err.c_str());
            if (!ok_l) continue;

            // Single-pin ExpertCache + visit_count > 1 weighted slot allocation proof.
            CHECK(r_loop.mc.experts().layer_slot_count(8) == 0 && r_loop.mc.experts().layer_slot_count(7) > 0,
                  "%s: ExpertCache duplicated physical layers (layer 8 slots=%lld)",
                  tag, (long long) r_loop.mc.experts().layer_slot_count(8));
            CHECK(r_loop.mc.experts().layer_slot_count(2) > r_loop.mc.experts().layer_slot_count(0),
                  "%s: looped layer 2 cap (%lld) must exceed non-looped layer 0 cap (%lld)",
                  tag, (long long) r_loop.mc.experts().layer_slot_count(2),
                  (long long) r_loop.mc.experts().layer_slot_count(0));

            // (a) Decode (§337 CUDA graph capture + replay)
            std::vector<PageId> p_l;
            CHECK(r_loop.hook.bind_stream(0, {}, err), "%s: bind 0 looped", tag);
            lg_l = r_loop.run_decode(0, dtoks, p_l, err);
            CHECK(lg_l.size() == dtoks.size(), "%s: looped decode len", tag);
            const auto cen = r_loop.hook.census();
            CHECK(cen.captures > 0 && cen.replays > 0 && cen.wait_nodes == 0 && cen.batch_memop_nodes == 0 &&
                  cen.repatch_failures == 0,
                  "%s: looped §337 graph cap=%lld rep=%lld wait=%lld spin=%lld rpf=%lld",
                  tag, (long long) cen.captures, (long long) cen.replays, (long long) cen.wait_nodes,
                  (long long) cen.batch_memop_nodes, (long long) cen.repatch_failures);
            r_loop.hook.unbind_stream(0);
            for (PageId p : p_l) r_loop.kv.release_page(p);

            // (b) BulkPrefillPass (70 tokens > 64-token page boundary)
            blg_l = run_bulk(r_loop, 1);

            // (c) Speculative verify + commit_speculative partial accept + rollback (Catch #1 + S2 commit graph):
            //     feed 2 tokens normal, then 4 speculative tokens [77, 142, 99, 100], commit n_keep=2, then feed
            //     dtoks[4]=18 and dtoks[5]=211 normal -> must match T=1 decode lg_l[5] 0.000e+00 bit-exact!
            {
                std::vector<PageId> spages;
                for (int64_t qi = 0; qi < r_loop.geo.n_qsa_layers; ++qi) spages.push_back(r_loop.kv.alloc_page((int) qi));
                CHECK(r_loop.hook.bind_stream(2, spages, err), "%s: spec bind", tag);
                auto step_rows = [&](const std::vector<CompositionHook::WindowRow>& wrs, std::vector<float>& last_lg) {
                    StepRow sr{}; sr.stream_id = 2; sr.tokens = (int64_t) wrs.size(); sr.prefix_cells = wrs[0].pos; sr.decode = true;
                    StepBatch batch; batch.rows = {sr};
                    WideBatchExecutor::Stats st;
                    CHECK(r_loop.hook.begin_window(wrs, r_loop.ex.stream(), err), "%s: spec begin: %s", tag, err.c_str());
                    CHECK(r_loop.ex.run(batch, StreamDeviceTable{}, st, err), "%s: spec run: %s", tag, err.c_str());
                    CHECK(r_loop.hook.finish_window(wrs, r_loop.ex.stream(), err), "%s: spec finish: %s", tag, err.c_str());
                    CHECK(cudaStreamSynchronize(r_loop.ex.stream()) == cudaSuccess, "%s: spec sync", tag);
                    last_lg.resize((size_t) r_loop.mc.geometry().n_vocab);
                    cudaMemcpy(last_lg.data(), r_loop.hook.logits_row(wrs.size() - 1), last_lg.size() * 4, cudaMemcpyDeviceToHost);
                };
                std::vector<float> tmp_lg;
                for (int i = 0; i < 2; ++i) {
                    CompositionHook::WindowRow wr{};
                    wr.stream_id = 2; wr.token = dtoks[(size_t) i]; wr.pos = i; wr.first = (i == 0); wr.need_logits = true;
                    step_rows({wr}, tmp_lg);
                }
                std::vector<CompositionHook::WindowRow> sw;
                const int32_t prop[4] = {dtoks[2], dtoks[3], 99, 100};
                for (int k = 0; k < 4; ++k) {
                    CompositionHook::WindowRow wr{};
                    wr.stream_id = 2; wr.token = prop[k]; wr.pos = 2 + k; wr.speculative = true; wr.need_logits = true;
                    sw.push_back(wr);
                }
                step_rows(sw, tmp_lg);
                CHECK(r_loop.hook.commit_speculative(2, 2, r_loop.ex.stream(), err), "%s: commit_speculative: %s", tag, err.c_str());
                CHECK(cudaStreamSynchronize(r_loop.ex.stream()) == cudaSuccess, "%s: commit sync", tag);
                for (int i = 4; i < 6; ++i) {
                    CompositionHook::WindowRow wr{};
                    wr.stream_id = 2; wr.token = dtoks[(size_t) i]; wr.pos = i; wr.need_logits = true;
                    step_rows({wr}, tmp_lg);
                }
                float max_spec_diff = 0.0f;
                for (size_t j = 0; j < tmp_lg.size(); ++j)
                    max_spec_diff = std::max(max_spec_diff, std::fabs(tmp_lg[j] - lg_l[5][j]));
                CHECK(max_spec_diff == 0.0f, "%s: looped spec rollback+commit max_abs=%.6e (want 0.000e+00)", tag, max_spec_diff);
                r_loop.hook.unbind_stream(2);
                for (PageId p : spages) r_loop.kv.release_page(p);
            }
            CHECK(r_loop.close_all() == 0, "%s: looped leaks != 0", tag);
        }

        {
            Runner r_unroll;
            const bool ok_u = r_unroll.open_all(p16, sched_unroll, false, err);
            CHECK(ok_u, "%s: open unrolled: %s", tag, err.c_str());
            if (!ok_u) continue;
            std::vector<PageId> p_u;
            CHECK(r_unroll.hook.bind_stream(0, {}, err), "%s: bind 0 unrolled", tag);
            lg_u = r_unroll.run_decode(0, dtoks, p_u, err);
            CHECK(lg_u.size() == dtoks.size(), "%s: unrolled decode len", tag);
            r_unroll.hook.unbind_stream(0);
            for (PageId p : p_u) r_unroll.kv.release_page(p);
            blg_u = run_bulk(r_unroll, 1);
            CHECK(r_unroll.close_all() == 0, "%s: unrolled leaks != 0", tag);
        }

        float max_dec_diff = 0.0f;
        for (size_t i = 0; i < dtoks.size(); ++i)
            for (size_t j = 0; j < lg_l[i].size(); ++j)
                max_dec_diff = std::max(max_dec_diff, std::fabs(lg_l[i][j] - lg_u[i][j]));
        CHECK(max_dec_diff == 0.0f, "%s: looped vs unrolled decode max_abs=%.6e (want 0.000e+00)", tag, max_dec_diff);

        float max_bulk_diff = 0.0f;
        for (size_t j = 0; j < blg_l.size(); ++j)
            max_bulk_diff = std::max(max_bulk_diff, std::fabs(blg_l[j] - blg_u[j]));
        CHECK(max_bulk_diff == 0.0f, "%s: looped vs unrolled bulk max_abs=%.6e (want 0.000e+00)", tag, max_bulk_diff);

        // (d) ResidencyService visit_count > 1 prioritization unit proof.
        {
            ResidencyService rsvc;
            ResidencyService::Config rc;
            rc.enabled = true;
            rc.global_slots = 1;
            rsvc.open(rc, 8, 16);
            rsvc.set_visit_weights({1, 1, 3, 3, 3, 3, 1, 1});
            std::vector<int32_t> uniform_ids = {0, 1, 2, 3};
            for (int l = 0; l < 8; ++l) rsvc.note(l, uniform_ids.data(), (int64_t) uniform_ids.size(), ResidencyService::Origin::Window);
            CHECK(rsvc.stats().mass_window > 0, "%s: rsvc mass_window", tag);
        }
    }

    // 3. M12-B GPU LoRA Adapter:
    //    (a) Zero-LoRA posture (0.000e+00 bit-exact, 0 B scratch)
    //    (b) Single-LoRA (dense + shared-expert + post-routing GPU MoE) vs FP32 fused-weight CPU reference,
    //        plus bulk_prefill vs decode parity, plus speculative commit_speculative (Catch #4 attn_gate)
    //    (c) Multi-LoRA wide batch (T=3 mixing Base + LoRA-1 + LoRA-2 in ONE §337 graph: 0 breaks, 0 wait nodes)
    //    (d) Composed LoopedCoreSchedule + per-visit lora_id(visit) vs unrolled 16L per-pass LoRA (0.000e+00)
    //    (e) GGUF LoRA loader round-trip (F32 / F16 / BF16 dense + 3D MoE)
    //    (f) Prefix-cache & coalesce_plan isolation
    {
        const std::filesystem::path p4 = tmp / "m12b_qwen36_4l.gguf";
        m10b_synth::CpuModel ref_base;
        CHECK(m12_synth::build_mapped_model(p4, true, 4, {0,1,2,3}, ref_base), "m12b: build 4L");

        ModelCore mc;
        ModelCore::Config mcfg;
        mcfg.native_shards = {p4.string()};
        mcfg.threads = 4;
        mcfg.include_ple_key = false;
        mcfg.host_expert_mode = ModelCore::HostExpertMode::kArena;
        CHECK(mc.open(mcfg, err), "m12b: ModelCore open: %s", err.c_str());
        const auto& g = mc.geometry();
        ref_base.g = g;
        const int64_t N = g.n_embd, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
        const int64_t NH = g.n_head, NKV = g.n_head_kv, HD = g.head_dim, NFF_SH = g.n_ff_shexp, NE = g.n_expert, NV = g.n_vocab;

        VramPool pool;
        CHECK(pool.open(192ll << 20, 0, err), "m12b: pool open");
        const KvPageGeometry geo = KvPageGeometry::for_model(g, 64, err);
        PagedKvPool kv;
        CHECK(kv.open(geo, pool, 64, err), "m12b: kv open");
        StreamStatePool states;
        CHECK(states.open(g, pool, err, false), "m12b: states open");

        CompositionHook hook;
        CompositionHook::Config hcfg;
        hcfg.max_cells = 512;
        hcfg.gdn_bf16 = false;
        hcfg.use_hits = false;
        hcfg.spec_invariant_pool = true;
        hcfg.pool_threads = 4;
        hcfg.native_gguf = p4.string();
        CHECK(hook.open(mc, kv, states, hcfg, err), "m12b: hook open: %s", err.c_str());
        WideBatchExecutor ex;
        std::vector<LayerHook*> hs((size_t) g.n_layers, &hook);
        CHECK(ex.open((int) g.n_layers, hs, err), "m12b: ex open");
        hook.set_exec_stream(ex.stream());

        auto decode_single = [&](int64_t sid, int32_t lora_id, const std::vector<int32_t>& toks) -> std::vector<std::vector<float>> {
            std::vector<PageId> pages;
            for (int64_t lp = 0; lp < ((int64_t) toks.size() + 63) / 64; ++lp)
                for (int64_t qi = 0; qi < geo.n_qsa_layers; ++qi)
                    pages.push_back(kv.alloc_page((int) qi));
            CHECK(hook.bind_stream(sid, pages, err), "m12b: bind %lld", (long long) sid);
            CHECK(hook.set_stream_lora(sid, lora_id), "m12b: set_stream_lora");
            std::vector<std::vector<float>> out;
            for (size_t i = 0; i < toks.size(); ++i) {
                CompositionHook::WindowRow wr{};
                wr.stream_id = sid; wr.token = toks[i]; wr.pos = (int64_t) i; wr.first = (i == 0); wr.need_logits = true;
                StepRow sr{}; sr.stream_id = sid; sr.tokens = 1; sr.prefix_cells = (int64_t) i; sr.decode = true;
                StepBatch batch; batch.rows = {sr};
                WideBatchExecutor::Stats st;
                CHECK(hook.begin_window({wr}, ex.stream(), err), "m12b: begin: %s", err.c_str());
                CHECK(ex.run(batch, StreamDeviceTable{}, st, err), "m12b: run: %s", err.c_str());
                CHECK(hook.finish_window({wr}, ex.stream(), err), "m12b: finish: %s", err.c_str());
                CHECK(cudaStreamSynchronize(ex.stream()) == cudaSuccess, "m12b: sync");
                std::vector<float> lg((size_t) NV);
                cudaMemcpy(lg.data(), hook.logits_row(0), (size_t) NV * 4, cudaMemcpyDeviceToHost);
                out.push_back(std::move(lg));
            }
            hook.unbind_stream(sid);
            for (PageId p : pages) kv.release_page(p);
            return out;
        };

        const std::vector<int32_t> toks4 = {5, 19, 88, 173};
        // (a) Zero-LoRA posture: 0 B scratch & 0.000e+00 bit-exact vs empty adapter.
        auto base_no_adapter = decode_single(10, 0, toks4);
        CHECK(hook.lora_scratch_bytes() == 0, "zero-LoRA scratch must be 0 B");
        GpuLoraAdapter empty_lora;
        CHECK(empty_lora.open(4, 4, err) && empty_lora.finalize_device(err), "empty lora open");
        CHECK(!empty_lora.active() && empty_lora.prefix_seed(0) == 0ull, "empty lora must be inactive");
        CHECK(hook.set_lora_adapter(&empty_lora, err), "attach empty lora");
        CHECK(hook.lora_scratch_bytes() == 0, "inactive LoRA scratch must be 0 B");
        auto base_empty_adapter = decode_single(11, 0, toks4);
        float max_zero_diff = 0.0f;
        for (size_t i = 0; i < toks4.size(); ++i)
            for (size_t j = 0; j < base_no_adapter[i].size(); ++j)
                max_zero_diff = std::max(max_zero_diff, std::fabs(base_no_adapter[i][j] - base_empty_adapter[i][j]));
        CHECK(max_zero_diff == 0.0f, "zero-LoRA max_abs=%.6e (want 0.000e+00)", max_zero_diff);

        // Build LoRA-1 (all target families: GDN dense, QSA dense, shared-expert, post-routing MoE) and LoRA-2.
        const int32_t R1 = 4;
        const float A1 = 8.0f, S1 = A1 / (float) R1;
        GpuLoraAdapter bank;
        CHECK(bank.open(4, 4, err), "bank open");
        const int32_t id1 = bank.begin_adapter("lora1", err);
        const int32_t id2 = bank.begin_adapter("lora2", err);
        CHECK(id1 == 1 && id2 == 2, "adapter ids");

        m10b_synth::CpuModel ref_l1 = ref_base;
        std::map<int64_t, m12_synth::MoeLoraSpec> ref_l1_moe;
        uint64_t ls = 0x51a0001ull;
        auto add_both = [&](int32_t aid, int64_t phys, LoraTarget tgt, const char* wname,
                            int64_t in_d, int64_t out_d, bool update_ref1, float amp) {
            auto mA = m12_synth::make_mat((size_t) R1 * (size_t) in_d, ls++, amp);
            auto mB = m12_synth::make_mat((size_t) out_d * (size_t) R1, ls++, amp);
            CHECK(bank.add_dense_proj(aid, phys, tgt, in_d, out_d, R1, A1, mA.data(), mB.data(), err, true),
                  "add_dense_proj %s: %s", wname, err.c_str());
            if (update_ref1) {
                const std::string wn = "blk." + std::to_string(phys) + "." + wname;
                m12_synth::add_fused_dense_delta(ref_l1.w.at(wn), in_d, out_d, R1, S1, mA, mB);
            }
        };
        // LoRA-1: GDN dense (L0), Shared Expert (L1), MoE (L2), QSA dense + Shared + MoE (L3)
        add_both(id1, 0, LoraTarget::kAttnQkv, "attn_qkv.weight", N, C, true, 0.03f);
        add_both(id1, 0, LoraTarget::kAttnGate, "attn_gate.weight", N, ZV, true, 0.04f);
        add_both(id1, 0, LoraTarget::kSsmOut, "ssm_out.weight", ZV, N, true, 0.03f);
        add_both(id1, 1, LoraTarget::kShGate, "ffn_gate_shexp.weight", N, NFF_SH, true, 0.04f);
        add_both(id1, 1, LoraTarget::kShUp, "ffn_up_shexp.weight", N, NFF_SH, true, 0.04f);
        add_both(id1, 1, LoraTarget::kShDown, "ffn_down_shexp.weight", NFF_SH, N, true, 0.04f);
        add_both(id1, 3, LoraTarget::kAttnQ, "attn_q.weight", N, NH * 2 * HD, true, 0.03f);
        add_both(id1, 3, LoraTarget::kAttnK, "attn_k.weight", N, NKV * HD, true, 0.03f);
        add_both(id1, 3, LoraTarget::kAttnV, "attn_v.weight", N, NKV * HD, true, 0.03f);
        add_both(id1, 3, LoraTarget::kAttnO, "attn_output.weight", NH * HD, N, true, 0.03f);
        add_both(id1, 3, LoraTarget::kShDown, "ffn_down_shexp.weight", NFF_SH, N, true, 0.04f);
        for (int64_t ml : {2ll, 3ll}) {
            auto mA = m12_synth::make_mat((size_t) NE * (size_t) R1 * (size_t) N, ls++, 0.04f);
            auto mB = m12_synth::make_mat((size_t) NE * (size_t) N * (size_t) R1, ls++, 0.04f);
            CHECK(bank.add_moe_exps(id1, ml, NE, N, R1, A1, mA.data(), mB.data(), err, true),
                  "add_moe_exps L%lld: %s", (long long) ml, err.c_str());
            ref_l1_moe[ml] = m12_synth::MoeLoraSpec{R1, S1, std::move(mA), std::move(mB)};
        }
        // LoRA-2: distinct weights on L0, L1, L2, L3 so Base != LoRA-1 != LoRA-2
        add_both(id2, 0, LoraTarget::kAttnQkv, "attn_qkv.weight", N, C, false, 0.035f);
        add_both(id2, 1, LoraTarget::kShGate, "ffn_gate_shexp.weight", N, NFF_SH, false, 0.045f);
        add_both(id2, 3, LoraTarget::kAttnQ, "attn_q.weight", N, NH * 2 * HD, false, 0.035f);
        {
            auto mA = m12_synth::make_mat((size_t) NE * (size_t) R1 * (size_t) N, ls++, 0.045f);
            auto mB = m12_synth::make_mat((size_t) NE * (size_t) N * (size_t) R1, ls++, 0.045f);
            CHECK(bank.add_moe_exps(id2, 2, NE, N, R1, A1, mA.data(), mB.data(), err, true), "add_moe L2 id2");
        }
        CHECK(bank.finalize_device(err), "bank finalize: %s", err.c_str());
        CHECK(bank.active(), "bank must be active");
        CHECK(hook.set_lora_adapter(&bank, err), "attach bank: %s", err.c_str());
        CHECK(hook.lora_scratch_bytes() > 0, "active LoRA scratch must be > 0");

        // (b) Single-LoRA decode vs FP32 fused-weight CPU reference + Base separation
        auto l1_dec = decode_single(20, id1, toks4);
        auto l2_dec = decode_single(21, id2, toks4);
        auto b0_dec = decode_single(22, 0, toks4);
        ref_l1.reset_state();
        for (size_t i = 0; i < toks4.size(); ++i) {
            const auto cpu_lg = m12_synth::cpu_step_with_moe_lora(ref_l1, toks4[i], (int64_t) i, ref_l1_moe);
            const double rl2 = m10b_synth::rel_l2(l1_dec[i], cpu_lg);
            const double diff_from_base = m10b_synth::rel_l2(l1_dec[i], b0_dec[i]);
            CHECK(rl2 < 0.03, "m12b LoRA-1 vs FP32 fused ref rel_l2=%.4f at tok %zu (want <0.03)", rl2, i);
            CHECK(diff_from_base > 0.02, "m12b LoRA-1 had negligible effect vs base (rel_l2=%.4f)", diff_from_base);
            for (float v : l1_dec[i]) CHECK(std::isfinite(v), "m12b LoRA-1 non-finite logit");
        }
        // Base with active bank attached must still match base without adapter (0.000e+00)!
        float max_base_in_bank = 0.0f;
        for (size_t i = 0; i < toks4.size(); ++i)
            for (size_t j = 0; j < b0_dec[i].size(); ++j)
                max_base_in_bank = std::max(max_base_in_bank, std::fabs(b0_dec[i][j] - base_no_adapter[i][j]));
        CHECK(max_base_in_bank == 0.0f, "Base row inside active bank drifted max_abs=%.6e", max_base_in_bank);

        // (b2) BulkPrefillPass (70 tokens) vs T=1 decode with LoRA-1 active (covers gdn_fast/slow, sh_fast/slow, QSA, MoE)
        {
            std::vector<int32_t> ptoks(70);
            for (size_t i = 0; i < ptoks.size(); ++i) ptoks[i] = (int32_t) ((i * 17 + 3) % 256);
            auto dec70 = decode_single(23, id1, ptoks);
            std::vector<PageId> pf_pages;
            for (int64_t lp = 0; lp < 2; ++lp)
                for (int64_t qi = 0; qi < geo.n_qsa_layers; ++qi)
                    pf_pages.push_back(kv.alloc_page((int) qi));
            CHECK(hook.bind_stream(24, pf_pages, err), "m12b bulk bind");
            CHECK(hook.set_stream_lora(24, id1), "m12b bulk set_stream_lora");
            CHECK(hook.bulk_open(128, err), "m12b bulk open: %s", err.c_str());
            struct Cb { int64_t nv; std::vector<float> out; bool ok = false; } cb{NV, std::vector<float>((size_t) NV, 0.0f), false};
            auto on_lg = [](void* ctx, int64_t, const float* lg) {
                Cb* c = (Cb*) ctx;
                cudaMemcpy(c->out.data(), lg, (size_t) c->nv * 4, cudaMemcpyDeviceToHost);
                c->ok = true;
            };
            CHECK(hook.bulk_prefill(24, ptoks.data(), (int64_t) ptoks.size(), 0, ex.stream(), err, 0, on_lg, &cb),
                  "m12b bulk_prefill: %s", err.c_str());
            CHECK(cb.ok, "m12b bulk callback");
            CHECK(hook.bulk_close(ex.stream(), err), "m12b bulk close");
            const double rl2_pf = m10b_synth::rel_l2(cb.out, dec70.back());
            CHECK(rl2_pf < 0.01, "m12b LoRA-1 bulk vs decode rel_l2=%.5f (want <0.01)", rl2_pf);
            hook.unbind_stream(24);
            for (PageId p : pf_pages) kv.release_page(p);
        }

        // (b3) Catch #4 proof: speculative verify + commit_speculative with GDN attn_gate LoRA active
        {
            std::vector<PageId> spages;
            for (int64_t qi = 0; qi < geo.n_qsa_layers; ++qi) spages.push_back(kv.alloc_page((int) qi));
            CHECK(hook.bind_stream(25, spages, err), "m12b spec bind");
            CHECK(hook.set_stream_lora(25, id1), "m12b spec set_stream_lora");
            auto run_w = [&](const std::vector<CompositionHook::WindowRow>& wrs, std::vector<float>& lg_out) {
                StepRow sr{}; sr.stream_id = 25; sr.tokens = (int64_t) wrs.size(); sr.prefix_cells = wrs[0].pos; sr.decode = true;
                StepBatch batch; batch.rows = {sr};
                WideBatchExecutor::Stats st;
                CHECK(hook.begin_window(wrs, ex.stream(), err) && ex.run(batch, StreamDeviceTable{}, st, err) &&
                      hook.finish_window(wrs, ex.stream(), err) && cudaStreamSynchronize(ex.stream()) == cudaSuccess,
                      "m12b spec window: %s", err.c_str());
                lg_out.resize((size_t) NV);
                cudaMemcpy(lg_out.data(), hook.logits_row(wrs.size() - 1), (size_t) NV * 4, cudaMemcpyDeviceToHost);
            };
            std::vector<float> slg;
            CompositionHook::WindowRow w0{}; w0.stream_id = 25; w0.token = toks4[0]; w0.pos = 0; w0.first = true; w0.need_logits = true;
            run_w({w0}, slg);
            std::vector<CompositionHook::WindowRow> sw;
            const int32_t props[3] = {toks4[1], toks4[2], 250};
            for (int k = 0; k < 3; ++k) {
                CompositionHook::WindowRow w{}; w.stream_id = 25; w.token = props[k]; w.pos = 1 + k; w.speculative = true; w.need_logits = true;
                sw.push_back(w);
            }
            run_w(sw, slg);
            CHECK(hook.commit_speculative(25, 2, ex.stream(), err) && cudaStreamSynchronize(ex.stream()) == cudaSuccess,
                  "m12b spec commit: %s", err.c_str());
            CompositionHook::WindowRow w3{}; w3.stream_id = 25; w3.token = toks4[3]; w3.pos = 3; w3.need_logits = true;
            run_w({w3}, slg);
            float max_s4 = 0.0f;
            for (size_t j = 0; j < slg.size(); ++j) max_s4 = std::max(max_s4, std::fabs(slg[j] - l1_dec[3][j]));
            CHECK(max_s4 == 0.0f, "m12b Catch #4 spec+attn_gate LoRA max_abs=%.6e (want 0.000e+00)", max_s4);
            hook.unbind_stream(25);
            for (PageId p : spages) kv.release_page(p);
        }

        // (c) Multi-LoRA Wide Batch (T=3 mixing Base + LoRA-1 + LoRA-2 in ONE §337 CUDA graph):
        //     0 breaks, 0 recaptures, 0 wait nodes, every row matches its T=1 counterpart!
        {
            std::vector<PageId> pA, pB, pC;
            for (int64_t qi = 0; qi < geo.n_qsa_layers; ++qi) {
                pA.push_back(kv.alloc_page((int) qi));
                pB.push_back(kv.alloc_page((int) qi));
                pC.push_back(kv.alloc_page((int) qi));
            }
            CHECK(hook.bind_stream(30, pA, err) && hook.bind_stream(31, pB, err) && hook.bind_stream(32, pC, err),
                  "m12b T=3 bind");
            CHECK(hook.set_stream_lora(30, 0) && hook.set_stream_lora(31, id1) && hook.set_stream_lora(32, id2),
                  "m12b T=3 set_stream_lora");
            std::vector<std::vector<float>> t3_mixed_base_row;
            const auto cen_before = hook.census();
            for (size_t i = 0; i < toks4.size(); ++i) {
                std::vector<CompositionHook::WindowRow> wrs(3);
                StepBatch batch;
                const int64_t sids[3] = {30, 31, 32};
                for (int r = 0; r < 3; ++r) {
                    wrs[(size_t) r].stream_id = sids[r];
                    wrs[(size_t) r].token = toks4[i];
                    wrs[(size_t) r].pos = (int64_t) i;
                    wrs[(size_t) r].first = (i == 0);
                    wrs[(size_t) r].need_logits = true;
                    StepRow sr{}; sr.stream_id = sids[r]; sr.tokens = 1; sr.prefix_cells = (int64_t) i; sr.decode = true;
                    batch.rows.push_back(sr);
                }
                WideBatchExecutor::Stats st;
                CHECK(hook.begin_window(wrs, ex.stream(), err) && ex.run(batch, StreamDeviceTable{}, st, err) &&
                      hook.finish_window(wrs, ex.stream(), err) && cudaStreamSynchronize(ex.stream()) == cudaSuccess,
                      "m12b T=3 step %zu: %s", i, err.c_str());
                const std::vector<float>* wants[3] = {&b0_dec[i], &l1_dec[i], &l2_dec[i]};
                for (int r = 0; r < 3; ++r) {
                    std::vector<float> got((size_t) NV);
                    cudaMemcpy(got.data(), hook.logits_row((size_t) r), (size_t) NV * 4, cudaMemcpyDeviceToHost);
                    if (r == 0) t3_mixed_base_row.push_back(got);
                    const double rl2 = m10b_synth::rel_l2(got, *wants[r]);
                    CHECK(rl2 < 1e-4, "m12b T=3 mixed row %d step %zu rel_l2=%.6e (want <1e-4)", r, i, rl2);
                }
            }
            const auto cen_after = hook.census();
            CHECK(cen_after.captures - cen_before.captures == 1,
                  "m12b T=3 mixed batch must capture ONCE (got +%lld)", (long long) (cen_after.captures - cen_before.captures));
            CHECK(cen_after.replays > cen_before.replays && cen_after.eager_fallbacks == cen_before.eager_fallbacks &&
                  cen_after.repatch_failures == 0 && cen_after.wait_nodes == 0 && cen_after.batch_memop_nodes == 0,
                  "m12b T=3 graph hygiene failed");
            hook.unbind_stream(30); hook.unbind_stream(31); hook.unbind_stream(32);

            // Phase 2b bit-exact base-row proof inside mixed [base, lora1, lora2] batch (split shared-expert path):
            // Compare row 0 from T=3 [base, lora1, lora2] (which took split shexp path!) vs T=3 [base, base, base]
            // (which takes shipped sk::shared_expert_multi). Must be 0.000e+00 bit-exact!
            CHECK(hook.bind_stream(30, pA, err) && hook.bind_stream(31, pB, err) && hook.bind_stream(32, pC, err),
                  "m12b T=3 base-ref bind");
            CHECK(hook.set_stream_lora(30, 0) && hook.set_stream_lora(31, 0) && hook.set_stream_lora(32, 0),
                  "m12b T=3 base-ref set_stream_lora");
            float max_t3_base_diff = 0.0f;
            for (size_t i = 0; i < toks4.size(); ++i) {
                std::vector<CompositionHook::WindowRow> wrs(3);
                StepBatch batch;
                const int64_t sids[3] = {30, 31, 32};
                for (int r = 0; r < 3; ++r) {
                    wrs[(size_t) r].stream_id = sids[r];
                    wrs[(size_t) r].token = toks4[i];
                    wrs[(size_t) r].pos = (int64_t) i;
                    wrs[(size_t) r].first = (i == 0);
                    wrs[(size_t) r].need_logits = true;
                    StepRow sr{}; sr.stream_id = sids[r]; sr.tokens = 1; sr.prefix_cells = (int64_t) i; sr.decode = true;
                    batch.rows.push_back(sr);
                }
                WideBatchExecutor::Stats st;
                CHECK(hook.begin_window(wrs, ex.stream(), err) && ex.run(batch, StreamDeviceTable{}, st, err) &&
                      hook.finish_window(wrs, ex.stream(), err) && cudaStreamSynchronize(ex.stream()) == cudaSuccess,
                      "m12b T=3 base-ref step %zu: %s", i, err.c_str());
                std::vector<float> got((size_t) NV);
                cudaMemcpy(got.data(), hook.logits_row(0), (size_t) NV * 4, cudaMemcpyDeviceToHost);
                for (size_t j = 0; j < got.size(); ++j)
                    max_t3_base_diff = std::max(max_t3_base_diff, std::fabs(got[j] - t3_mixed_base_row[i][j]));
            }
            CHECK(max_t3_base_diff == 0.0f,
                  "Phase 2b: T=3 mixed [base,lora1,lora2] row 0 (split shexp) vs T=3 pure base drifted max_abs=%.6e",
                  max_t3_base_diff);
            hook.unbind_stream(30); hook.unbind_stream(31); hook.unbind_stream(32);
            for (PageId p : pA) kv.release_page(p);
            for (PageId p : pB) kv.release_page(p);
            for (PageId p : pC) kv.release_page(p);
        }

        // (e) GGUF LoRA loader round-trip (F32 + F16 + BF16 dense + 3D MoE) vs programmatic GpuLoraAdapter (0.000e+00!)
        {
            const std::filesystem::path lora_gguf = tmp / "m12b_test_lora.gguf";
            const int32_t R = 4;
            const float alpha = 8.0f;
            auto qkvA = m12_synth::make_mat((size_t) R * (size_t) N, 0x9901ull, 0.03f);
            auto qkvB = m12_synth::make_mat((size_t) C * (size_t) R, 0x9902ull, 0.03f);
            auto qA = m12_synth::make_mat((size_t) R * (size_t) N, 0x9903ull, 0.03f);
            auto qB = m12_synth::make_mat((size_t) (NH * 2 * HD) * (size_t) R, 0x9904ull, 0.03f);
            auto shA = m12_synth::make_mat((size_t) R * (size_t) N, 0x9905ull, 0.04f);
            auto shB = m12_synth::make_mat((size_t) NFF_SH * (size_t) R, 0x9906ull, 0.04f);
            auto moeA = m12_synth::make_mat((size_t) NE * (size_t) R * (size_t) N, 0x9907ull, 0.04f);
            auto moeB = m12_synth::make_mat((size_t) NE * (size_t) N * (size_t) R, 0x9908ull, 0.04f);

            auto make_qt = [](uint32_t ty, std::vector<uint64_t> shape, const std::vector<float>& vals) {
                m10b_synth::QTensor qt;
                qt.type = ty;
                qt.shape = std::move(shape);
                qt.f32 = vals;
                if (ty == 0u) {
                    qt.raw.resize(vals.size() * 4);
                    std::memcpy(qt.raw.data(), vals.data(), vals.size() * 4);
                } else if (ty == 1u) {
                    qt.raw.resize(vals.size() * 2);
                    uint16_t* dst = reinterpret_cast<uint16_t*>(qt.raw.data());
                    for (size_t i = 0; i < vals.size(); ++i) dst[i] = m10b_synth::f32_to_f16(vals[i]);
                } else {
                    qt.raw.resize(vals.size() * 2);
                    uint16_t* dst = reinterpret_cast<uint16_t*>(qt.raw.data());
                    for (size_t i = 0; i < vals.size(); ++i) dst[i] = m10b_synth::f32_to_bf16(vals[i]);
                }
                return qt;
            };
            std::vector<m10b_synth::GgufKv> kvs = {
                {"general.alignment", 4u, 32u, 0.0f, ""},
                {"adapter.lora.alpha", 6u, 0u, alpha, ""},
            };
            // Round qA/qB through F16 so programmatic and F16-GGUF start from exact same values.
            for (float& v : qA) v = m10b_synth::f16_to_f32(m10b_synth::f32_to_f16(v));
            for (float& v : qB) v = m10b_synth::f16_to_f32(m10b_synth::f32_to_f16(v));
            std::vector<m10b_synth::GgufEntry> ents = {
                {"blk.0.attn_qkv.weight.lora_a", make_qt(0u, {(uint64_t) N, (uint64_t) R}, qkvA)},
                {"blk.0.attn_qkv.weight.lora_b", make_qt(0u, {(uint64_t) R, (uint64_t) C}, qkvB)},
                {"blk.3.attn_q.weight.lora_a", make_qt(1u, {(uint64_t) N, (uint64_t) R}, qA)},
                {"blk.3.attn_q.weight.lora_b", make_qt(1u, {(uint64_t) R, (uint64_t) (NH * 2 * HD)}, qB)},
                {"blk.1.ffn_gate_shexp.weight.lora_a", make_qt(30u, {(uint64_t) N, (uint64_t) R}, shA)},
                {"blk.1.ffn_gate_shexp.weight.lora_b", make_qt(30u, {(uint64_t) R, (uint64_t) NFF_SH}, shB)},
                {"blk.2.ffn_exps.weight.lora_a", make_qt(0u, {(uint64_t) N, (uint64_t) R, (uint64_t) NE}, moeA)},
                {"blk.2.ffn_exps.weight.lora_b", make_qt(0u, {(uint64_t) R, (uint64_t) N, (uint64_t) NE}, moeB)},
            };
            CHECK(m10b_synth::write_synth_gguf(lora_gguf, kvs, ents), "write synth lora gguf");

            GpuLoraAdapter g_prog, g_file;
            CHECK(g_prog.open(4, 4, err) && g_file.open(4, 4, err), "open prog/file");
            const int32_t pid = g_prog.begin_adapter("rt", err);
            CHECK(pid == 1 &&
                  g_prog.add_dense_proj(pid, 0, LoraTarget::kAttnQkv, N, C, R, alpha, qkvA.data(), qkvB.data(), err) &&
                  g_prog.add_dense_proj(pid, 3, LoraTarget::kAttnQ, N, NH * 2 * HD, R, alpha, qA.data(), qB.data(), err) &&
                  g_prog.add_dense_proj(pid, 1, LoraTarget::kShGate, N, NFF_SH, R, alpha, shA.data(), shB.data(), err) &&
                  g_prog.add_moe_exps(pid, 2, NE, N, R, alpha, moeA.data(), moeB.data(), err) &&
                  g_prog.finalize_device(err), "prog finalize");
            const int32_t fid = g_file.load_gguf(lora_gguf.string(), "rt", 4, NE, N, err);
            CHECK(fid == 1 && g_file.finalize_device(err), "load_gguf failed: %s", err.c_str());

            CHECK(hook.set_lora_adapter(&g_prog, err), "attach g_prog");
            auto out_prog = decode_single(40, pid, toks4);
            CHECK(hook.set_lora_adapter(&g_file, err), "attach g_file");
            auto out_file = decode_single(41, fid, toks4);
            float max_rt = 0.0f;
            for (size_t i = 0; i < toks4.size(); ++i)
                for (size_t j = 0; j < out_prog[i].size(); ++j)
                    max_rt = std::max(max_rt, std::fabs(out_prog[i][j] - out_file[i][j]));
            CHECK(max_rt == 0.0f, "GGUF LoRA round-trip max_abs=%.6e (want 0.000e+00)", max_rt);
            CHECK(hook.set_lora_adapter(nullptr, err), "detach lora");
            g_prog.close();
            g_file.close();
        }

        // (f) Prefix-cache & coalesce_plan isolation between Base and LoRA-1
        {
            const uint64_t seed0 = bank.prefix_seed(0);
            const uint64_t seed1 = bank.prefix_seed(id1);
            const uint64_t seed2 = bank.prefix_seed(id2);
            CHECK(seed0 == 0ull && seed1 != 0ull && seed2 != 0ull && seed1 != seed2,
                  "prefix_seed isolation failed");
            PrefixRadixIndex radix;
            std::vector<int32_t> p64(64);
            for (int i = 0; i < 64; ++i) p64[(size_t) i] = i + 1;
            PageId pg0 = kv.alloc_page(0), pg1 = kv.alloc_page(0);
            bool d0 = false, d1 = false;
            pg0 = radix.seal_page(kv, 0, seed0, p64.data(), pg0, d0);
            pg1 = radix.seal_page(kv, 0, seed1, p64.data(), pg1, d1);
            CHECK(!d0 && !d1 && pg0 != pg1, "Base and LoRA-1 must not dedup-alias in PrefixRadixIndex");
            std::vector<PageId> found;
            std::vector<uint64_t> fkeys;
            std::vector<int32_t> p128(128, 1);
            std::copy(p64.begin(), p64.end(), p128.begin());
            CHECK(radix.lookup_prefix(kv, p128, 128, found, fkeys, seed1) == 64 && found[0] == pg1,
                  "LoRA-1 Turn 2 must hit LoRA-1 Turn 1");
            for (PageId p : found) kv.release_page(p);
            found.clear(); fkeys.clear();
            CHECK(radix.lookup_prefix(kv, p128, 128, found, fkeys, seed2) == 0,
                  "LoRA-2 must miss LoRA-1 and Base");
            for (PageId p : found) kv.release_page(p);
            radix.release(kv, 0, PrefixRadixIndex::seal_key(seed0, p64.data(), 64), pg0);
            radix.release(kv, 0, PrefixRadixIndex::seal_key(seed1, p64.data(), 64), pg1);
            radix.prune(kv);

            // CoalesceSeg prefix_seed isolation (Catch #7): identical tokens, different LoRAs -> dedup_prefix == 0!
            std::vector<int32_t> shared_p(512, 7);
            CompositionHook::CoalesceSeg sA{0, shared_p.data(), 512, 0, seed0};
            CompositionHook::CoalesceSeg sB{1, shared_p.data(), 512, 0, seed1};
            CompositionHook::CoalesceSeg sC{2, shared_p.data(), 512, 0, seed1};
            auto pl_diff = CompositionHook::coalesce_plan({sA, sB}, 64, 512, 256);
            auto pl_same = CompositionHook::coalesce_plan({sB, sC}, 64, 512, 256);
            CHECK(pl_diff.dedup_prefix == 0, "heterogeneous-LoRA coalesce_plan must set dedup_prefix=0");
            CHECK(pl_same.dedup_prefix >= 256, "same-LoRA coalesce_plan must dedup shared prefix");
        }

        CHECK(hook.set_lora_adapter(nullptr, err), "detach before close");
        ex.close();
        hook.close();
        bank.close();
        empty_lora.close();
        CHECK(kv.close() == 0 && pool.leak_count() == 0, "m12b leaks != 0");
        states.close();
        pool.close();
        mc.close();
    }

    // 4. M12-A + M12-B Composed Proof: LoopedCoreSchedule (8 phys -> 16 visits: 0..1:1, 2..5:3, 6..7:1)
    //    with per-visit LoRAs ("2..5:pass1,6..9:pass2,10..13:base") vs explicit 16-layer unrolled model
    //    carrying pass1 on layers 2..5 and pass2 on layers 6..9 -> 0.000e+00 bit-exact!
    {
        const std::filesystem::path p8 = tmp / "m12a_qwen36_8l.gguf";
        const std::filesystem::path p16 = tmp / "m12a_qwen36_16l.gguf";
        LoopedCoreSchedule sched_loop(8, {{0, 1, 1}, {2, 5, 3}, {6, 7, 1}});
        LinearLayerSchedule sched_unroll(16);
        CHECK(sched_loop.validate(err) && sched_unroll.validate(err), "composed validate");

        const int64_t N = 2048, C = 8192, NH = 16, HD = 256, NE = 16, NV = 256;
        const int32_t R = 4;
        const float alpha = 8.0f;
        auto p1_qkvA = m12_synth::make_mat((size_t) R * (size_t) N, 0xaa01ull, 0.03f);
        auto p1_qkvB = m12_synth::make_mat((size_t) C * (size_t) R, 0xaa02ull, 0.03f);
        auto p1_qA = m12_synth::make_mat((size_t) R * (size_t) N, 0xaa03ull, 0.03f);
        auto p1_qB = m12_synth::make_mat((size_t) (NH * 2 * HD) * (size_t) R, 0xaa04ull, 0.03f);
        auto p2_qkvA = m12_synth::make_mat((size_t) R * (size_t) N, 0xbb01ull, 0.035f);
        auto p2_qkvB = m12_synth::make_mat((size_t) C * (size_t) R, 0xbb02ull, 0.035f);
        auto p2_moeA = m12_synth::make_mat((size_t) NE * (size_t) R * (size_t) N, 0xbb03ull, 0.04f);
        auto p2_moeB = m12_synth::make_mat((size_t) NE * (size_t) N * (size_t) R, 0xbb04ull, 0.04f);

        auto run_composed = [&](const std::filesystem::path& path, const ILayerSchedule& sched, bool is_looped) {
            ModelCore mc;
            ModelCore::Config mcfg;
            mcfg.native_shards = {path.string()}; mcfg.threads = 4; mcfg.include_ple_key = false;
            CHECK(mc.open(mcfg, err), "composed mc open");
            VramPool pool; CHECK(pool.open(192ll << 20, 0, err), "composed pool");
            const KvPageGeometry geo = KvPageGeometry::for_model(mc.geometry(), 64, err, &sched);
            PagedKvPool kv; CHECK(kv.open(geo, pool, 64, err), "composed kv");
            StreamStatePool states; CHECK(states.open(mc.geometry(), pool, err, true, &sched), "composed states");
            CompositionHook hook;
            CompositionHook::Config hcfg;
            hcfg.max_cells = 256; hcfg.gdn_bf16 = true; hcfg.use_hits = false;
            hcfg.spec_invariant_pool = true; hcfg.pool_threads = 4; hcfg.native_gguf = path.string(); hcfg.schedule = &sched;
            CHECK(hook.open(mc, kv, states, hcfg, err), "composed hook");
            WideBatchExecutor ex;
            std::vector<LayerHook*> hs((size_t) sched.n_visits(), &hook);
            CHECK(ex.open((int) sched.n_visits(), hs, err), "composed ex");
            hook.set_exec_stream(ex.stream());

            GpuLoraAdapter lora;
            CHECK(lora.open(sched.n_phys_layers(), sched.n_visits(), err), "composed lora open");
            const int32_t lp1 = lora.begin_adapter("pass1", err);
            const int32_t lp2 = lora.begin_adapter("pass2", err);
            if (is_looped) {
                CHECK(lora.add_dense_proj(lp1, 2, LoraTarget::kAttnQkv, N, C, R, alpha, p1_qkvA.data(), p1_qkvB.data(), err) &&
                      lora.add_dense_proj(lp1, 3, LoraTarget::kAttnQ, N, NH * 2 * HD, R, alpha, p1_qA.data(), p1_qB.data(), err) &&
                      lora.add_dense_proj(lp2, 2, LoraTarget::kAttnQkv, N, C, R, alpha, p2_qkvA.data(), p2_qkvB.data(), err) &&
                      lora.add_moe_exps(lp2, 4, NE, N, R, alpha, p2_moeA.data(), p2_moeB.data(), err) &&
                      lora.parse_and_set_visit_loras("2..5:pass1,6..9:pass2,10..13:base", err),
                      "composed looped visit_loras: %s", err.c_str());
            } else {
                // Explicit unrolled 16L equivalent: pass1 on phys 2,3 (visits 2..5), pass2 on phys 6,8 (visits 6..9), base on 10..13.
                CHECK(lora.add_dense_proj(lp1, 2, LoraTarget::kAttnQkv, N, C, R, alpha, p1_qkvA.data(), p1_qkvB.data(), err) &&
                      lora.add_dense_proj(lp1, 3, LoraTarget::kAttnQ, N, NH * 2 * HD, R, alpha, p1_qA.data(), p1_qB.data(), err) &&
                      lora.add_dense_proj(lp2, 6, LoraTarget::kAttnQkv, N, C, R, alpha, p2_qkvA.data(), p2_qkvB.data(), err) &&
                      lora.add_moe_exps(lp2, 8, NE, N, R, alpha, p2_moeA.data(), p2_moeB.data(), err) &&
                      lora.parse_and_set_visit_loras("2..5:pass1,6..9:pass2,10..13:base", err),
                      "composed unrolled visit_loras: %s", err.c_str());
            }
            CHECK(lora.finalize_device(err) && hook.set_lora_adapter(&lora, err), "composed finalize+attach");

            std::vector<PageId> pages;
            for (int64_t qi = 0; qi < geo.n_qsa_layers; ++qi) pages.push_back(kv.alloc_page((int) qi));
            CHECK(hook.bind_stream(0, pages, err), "composed bind");
            std::vector<float> last_lg((size_t) NV);
            const std::vector<int32_t> ctoks = {11, 53, 129, 202};
            for (size_t i = 0; i < ctoks.size(); ++i) {
                CompositionHook::WindowRow wr{};
                wr.stream_id = 0; wr.token = ctoks[i]; wr.pos = (int64_t) i; wr.first = (i == 0); wr.need_logits = true;
                StepRow sr{}; sr.stream_id = 0; sr.tokens = 1; sr.prefix_cells = (int64_t) i; sr.decode = true;
                StepBatch batch; batch.rows = {sr};
                WideBatchExecutor::Stats st;
                CHECK(hook.begin_window({wr}, ex.stream(), err) && ex.run(batch, StreamDeviceTable{}, st, err) &&
                      hook.finish_window({wr}, ex.stream(), err) && cudaStreamSynchronize(ex.stream()) == cudaSuccess,
                      "composed step");
                cudaMemcpy(last_lg.data(), hook.logits_row(0), (size_t) NV * 4, cudaMemcpyDeviceToHost);
            }
            hook.unbind_stream(0);
            for (PageId p : pages) kv.release_page(p);
            hook.set_lora_adapter(nullptr, err);
            ex.close(); hook.close(); lora.close();
            CHECK(kv.close() == 0 && pool.leak_count() == 0, "composed leaks");
            states.close(); pool.close(); mc.close();
            return last_lg;
        };

        auto cl_loop = run_composed(p8, sched_loop, true);
        auto cl_unroll = run_composed(p16, sched_unroll, false);
        float max_comp_diff = 0.0f;
        for (size_t j = 0; j < cl_loop.size(); ++j)
            max_comp_diff = std::max(max_comp_diff, std::fabs(cl_loop[j] - cl_unroll[j]));
        CHECK(max_comp_diff == 0.0f, "composed Looped+VisitLoRA vs unrolled max_abs=%.6e (want 0.000e+00)", max_comp_diff);
    }

    std::filesystem::remove_all(tmp, ec);
    OK("M12: LoopedCoreSchedule (Qwen3.6+Qwen4 0.000e+00 decode/bulk/spec), Multi-LoRA T=3 single-graph, Visit-LoRA, GGUF loader, and prefix/coalesce isolation verified");
}

// ============================================================ [v030 hybrid_and_basinkv]
// v0.3.0 RC verification:
//   (1) Adaptive byte-budget BasinKV thresholds across 12 GB, 16 GB, 24 GB, 48 GB, denser 4x QSA visits, and overrides.
//   (2) M11-C HybridDrafterAdapter: registry, zero-VRAM fallback on --drafter auto geometry mismatch, and end-to-end
//       tiered n-gram + secondary neural arbitration with dual-transcript sync and 0.000e+00 greedy equivalence on
//       synthetic Qwen3.6 + Qwen4 GPU models.
void test_v030_hybrid_and_basinkv() {
    std::printf("[v030 hybrid_and_basinkv]\n");
    using namespace hydragen;
    register_builtin_drafters();

    // ---- (1) Adaptive Byte-Budget BasinKV Thresholds ----
    {
        // Flash-Next reference geometry: 12 QSA layers, 71,680 B/page, 64 tok/page => 860,160 B/logical page.
        std::string gerr;
        KvPageGeometry fn_geo = KvPageGeometry::for_model(strata::core::kCompiledGeometry, 64, gerr);
        CHECK(gerr.empty() && fn_geo.n_qsa_layers == 12 && fn_geo.page_bytes == 71680 && fn_geo.page_tokens == 64,
              "Flash-Next reference KvPageGeometry check: %s", gerr.c_str());

        // 12 GB tier (ms01 12,155 MiB): must reproduce exact certified 16,384 / 24,576.
        const auto t12 = resolve_basinkv_thresholds(fn_geo, 12155, 131072, 0, 0);
        CHECK(t12.adaptive && t12.hot_budget_mib == 210 && t12.hot_tokens == 16384 && t12.spill_after == 24576,
              "12 GB Flash-Next adaptive: got hot=%lld spill=%lld budget=%lld (want 16384/24576/210)",
              (long long) t12.hot_tokens, (long long) t12.spill_after, (long long) t12.hot_budget_mib);

        // 16 GB tier (16,384 MiB): 336 MiB budget -> 409 pages = 26,176 hot / 613 pages = 39,232 spill.
        const auto t16 = resolve_basinkv_thresholds(fn_geo, 16384, 131072, 0, 0);
        CHECK(t16.adaptive && t16.hot_budget_mib == 336 && t16.hot_tokens == 26176 && t16.spill_after == 39232,
              "16 GB Flash-Next adaptive: got hot=%lld spill=%lld budget=%lld",
              (long long) t16.hot_tokens, (long long) t16.spill_after, (long long) t16.hot_budget_mib);

        // 24 GB tier (24,576 MiB): 525 MiB budget -> 640 pages = 40,960 hot / 960 pages = 61,440 spill.
        const auto t24 = resolve_basinkv_thresholds(fn_geo, 24576, 131072, 0, 0);
        CHECK(t24.adaptive && t24.hot_budget_mib == 525 && t24.hot_tokens == 40960 && t24.spill_after == 61440,
              "24 GB Flash-Next adaptive: got hot=%lld spill=%lld budget=%lld (want 40960/61440/525)",
              (long long) t24.hot_tokens, (long long) t24.spill_after, (long long) t24.hot_budget_mib);

        // 48 GB tier (49,152 MiB): scales linearly -> 1,050 MiB budget -> 81,920 / 122,880.
        const auto t48 = resolve_basinkv_thresholds(fn_geo, 49152, 131072, 0, 0);
        CHECK(t48.adaptive && t48.hot_budget_mib == 1050 && t48.hot_tokens == 81920 && t48.spill_after == 122880,
              "48 GB Flash-Next adaptive: got hot=%lld spill=%lld budget=%lld",
              (long long) t48.hot_tokens, (long long) t48.spill_after, (long long) t48.hot_budget_mib);

        // Denser / looped KV (4x QSA visits = 48 QSA layers on 12 GB): 64 pages = 4,096 hot / 96 pages = 6,144 spill.
        KvPageGeometry dense_geo = fn_geo;
        dense_geo.n_qsa_layers = 48;
        const auto tdense = resolve_basinkv_thresholds(dense_geo, 12155, 131072, 0, 0);
        CHECK(tdense.adaptive && tdense.hot_tokens == 4096 && tdense.spill_after == 6144,
              "4x dense QSA adaptive: got hot=%lld spill=%lld (want 4096/6144)",
              (long long) tdense.hot_tokens, (long long) tdense.spill_after);

        // Explicit HG_BASINKV_HOT_TOKENS / HG_BASINKV_SPILL_AFTER overrides always win verbatim.
        const auto texp = resolve_basinkv_thresholds(fn_geo, 24576, 131072, 8192, 12288);
        CHECK(!texp.adaptive && texp.hot_tokens == 8192 && texp.spill_after == 12288,
              "Explicit override failed: got hot=%lld spill=%lld adaptive=%d",
              (long long) texp.hot_tokens, (long long) texp.spill_after, (int) texp.adaptive);
    }

    // ---- (2) HybridDrafterAdapter Registry, Zero-Neural, and --drafter auto Fallback ----
    {
        CHECK(DrafterRegistry::instance().has("hybrid") &&
              DrafterRegistry::instance().has("ngram") &&
              DrafterRegistry::instance().has("dflash2"),
              "DrafterRegistry must register hybrid, ngram, and dflash2");

        std::string err;
        auto hy0 = DrafterRegistry::instance().create("hybrid");
        CHECK(hy0 != nullptr, "create(hybrid)");
        DrafterOpenConfig cfg0;
        cfg0.max_draft = 4;
        CHECK(hy0->open(cfg0, err), "hybrid zero-neural open: %s", err.c_str());
        CHECK(hy0->taps().token_only() && hy0->vram_bytes() == 0 && std::string(hy0->name()) == "hybrid",
              "hybrid zero-neural posture check");

        // Write a tiny valid DF2P v1 header whose hidden dim N=2560 mismatches Qwen3.6 N=2048.
        const std::filesystem::path tmp_df = std::filesystem::temp_directory_path() / "hydragen_v030_mismatch.df2p";
        {
            const std::string idx_json = "{\"N\":2560,\"n_vocab\":151936,\"n_layers\":5,\"tap_layers\":[1,12,23,34,45]}";
            std::ofstream f(tmp_df, std::ios::binary | std::ios::trunc);
            const char magic[4] = {'D', 'F', '2', 'P'};
            const uint32_t ver = 1u;
            const uint32_t ilen = (uint32_t) idx_json.size();
            f.write(magic, 4);
            f.write(reinterpret_cast<const char*>(&ver), 4);
            f.write(reinterpret_cast<const char*>(&ilen), 4);
            f.write(idx_json.data(), (std::streamsize) idx_json.size());
        }
        RuntimeGeometry q36_rg{};
        q36_rg.n_embd = 2048;
        q36_rg.n_layers = 40;
        DrafterOpenConfig mismatch_cfg;
        mismatch_cfg.geometry = &q36_rg;
        mismatch_cfg.model_path = tmp_df.string();
        mismatch_cfg.max_draft = 4;

        // Explicit --drafter hybrid must fail loudly with 0 B VRAM.
        {
            HybridDrafterAdapter hy_strict;
            mismatch_cfg.allow_neural_fallback = false;
            std::string merr;
            CHECK(!hy_strict.open(mismatch_cfg, merr) && hy_strict.vram_bytes() == 0,
                  "explicit hybrid must refuse mismatched DF2P pack with 0 B VRAM");
        }
        // --drafter auto (allow_neural_fallback = true) must fall back cleanly to zero-VRAM ngram.
        {
            HybridDrafterAdapter hy_auto;
            mismatch_cfg.allow_neural_fallback = true;
            std::string merr;
            CHECK(hy_auto.open(mismatch_cfg, merr), "auto hybrid fallback failed: %s", merr.c_str());
            CHECK(!hy_auto.neural_active() && hy_auto.taps().token_only() && hy_auto.vram_bytes() == 0 &&
                  std::string(hy_auto.name()) == "ngram",
                  "auto hybrid fallback must report ngram with 0 B VRAM (got name=%s vram=%llu)",
                  hy_auto.name(), (unsigned long long) hy_auto.vram_bytes());
        }
        std::error_code ec;
        std::filesystem::remove(tmp_df, ec);
    }

    // ---- (3) End-to-End Tiered Arbitration + Dual-Transcript Sync + 0.000e+00 Greedy Equivalence on GPU ----
    {
        struct MockNeuralCounters {
            int64_t draft_launches = 0;
            int64_t ctx_syncs = 0;
            int64_t commit_calls = 0;
            int64_t last_committed_len = 0;
            std::vector<int32_t> transcript;
        };

        class MockNeuralDrafter final : public IDrafterAdapter {
        public:
            explicit MockNeuralDrafter(MockNeuralCounters* ctr) : ctr_(ctr) {}
            const char* name() const override { return "mock_neural"; }
            TapSpec taps() const override {
                TapSpec ts;
                ts.layers = {0};
                ts.hidden_states = true;
                ts.max_draft_tokens = 4;
                ts.supports_async_overlap = true;
                return ts;
            }
            bool open(const DrafterOpenConfig&, std::string&) override { return true; }
            bool bind_stream(int64_t, std::string&) override { return true; }
            void unbind_stream(int64_t) override {}
            bool begin_turn(int64_t, const int32_t* toks, int64_t n, int) override {
                ctr_->transcript.assign(toks, toks + n);
                return false;
            }
            bool on_window_context(int64_t, const void*, const int32_t*, int64_t n_tokens, int64_t, std::string&, int) override {
                if (n_tokens > 0) ++ctr_->ctx_syncs;
                return true;
            }
            bool draft_launch(int64_t, const DraftLaunchInput& in, std::string&) override {
                ++ctr_->draft_launches;
                staged_.clear();
                const int64_t k = std::min<int64_t>(in.max_draft > 0 ? in.max_draft : 4, 4);
                for (int64_t j = 0; j < k; ++j) staged_.push_back((int32_t) ((in.anchor_token + j + 1) % 5));
                return true;
            }
            int64_t draft_finish(int64_t, int32_t* out_ids, float* out_probs, int64_t out_cap, std::string&) override {
                const int64_t n = std::min<int64_t>(out_cap, (int64_t) staged_.size());
                for (int64_t j = 0; j < n; ++j) {
                    if (out_ids) out_ids[j] = staged_[(size_t) j];
                    if (out_probs) out_probs[j] = 0.9f;
                }
                return n;
            }
            void on_commit_rollback(int64_t, int64_t, int64_t, const int32_t* toks, int64_t n_committed,
                                    int64_t pos_first, int) override {
                ++ctr_->commit_calls;
                ctr_->last_committed_len = n_committed;
                if (toks && n_committed > 0 && pos_first >= 0) {
                    if ((size_t) pos_first <= ctr_->transcript.size()) {
                        ctr_->transcript.resize((size_t) pos_first);
                        ctr_->transcript.insert(ctr_->transcript.end(), toks, toks + n_committed);
                    }
                }
            }
            SpecCensus census() const override {
                SpecCensus c;
                c.rounds = ctr_->draft_launches;
                c.ctx_rows = ctr_->ctx_syncs;
                return c;
            }
        private:
            MockNeuralCounters* ctr_;
            std::vector<int32_t> staged_;
        };

        const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "hydragen_v030_hybrid_gpu";
        std::error_code ec;
        std::filesystem::remove_all(tmp, ec);
        std::filesystem::create_directories(tmp, ec);

        for (int fam = 0; fam < 2; ++fam) {
            const bool is_q36 = (fam == 0);
            const char* tag = is_q36 ? "qwen36_hybrid" : "qwen4_hybrid";
            const std::filesystem::path gguf_path = tmp / (std::string(tag) + ".gguf");
            m10b_synth::CpuModel ref;
            CHECK(m10b_synth::build_synth_model(gguf_path, is_q36, ref, false, 0, 0, 5),
                  "%s: build_synth_model", tag);

            std::string err;
            ModelCore mc;
            ModelCore::Config mcfg;
            mcfg.native_shards = {gguf_path.string()};
            mcfg.threads = 4;
            mcfg.include_ple_key = false;
            mcfg.host_expert_mode = ModelCore::HostExpertMode::kArena;
            CHECK(mc.open(mcfg, err), "%s: mc.open: %s", tag, err.c_str());
            if (!mc.loaded()) continue;
            const auto& g = mc.geometry();
            const RuntimeGeometry rg = mc.runtime_geometry();
            const int64_t NV = g.n_vocab;

            VramPool pool;
            CHECK(pool.open(128ll << 20, 0, err), "%s: pool.open: %s", tag, err.c_str());
            const KvPageGeometry geo = KvPageGeometry::for_model(g, 64, err);
            CHECK(err.empty(), "%s: KvPageGeometry: %s", tag, err.c_str());
            PagedKvPool kv;
            CHECK(kv.open(geo, pool, 64, err), "%s: kv.open: %s", tag, err.c_str());
            StreamStatePool states;
            CHECK(states.open(g, pool, err, false), "%s: states.open: %s", tag, err.c_str());

            CompositionHook::Config hc;
            hc.max_cells = 512;
            hc.gdn_bf16 = false;
            hc.use_hits = false;
            hc.residency.enabled = false;
            hc.pool_threads = 4;
            hc.native_gguf = gguf_path.string();
            CompositionHook hook;
            CHECK(hook.open(mc, kv, states, hc, err), "%s: hook.open: %s", tag, err.c_str());
            CHECK(hook.enable_taps({0}, err), "%s: enable_taps: %s", tag, err.c_str());
            WideBatchExecutor ex;
            std::vector<LayerHook*> hs((size_t) rg.n_layers, &hook);
            CHECK(ex.open((int) rg.n_layers, hs, err), "%s: ex.open: %s", tag, err.c_str());
            hook.set_exec_stream(ex.stream());

            auto ensure_page = [&](int64_t sid, int64_t p, std::vector<PageId>& pages) {
                const int64_t need = (p / geo.page_tokens) + 1;
                while ((int64_t) pages.size() < need * geo.n_qsa_layers) {
                    for (int64_t qi = 0; qi < geo.n_qsa_layers; ++qi) {
                        const PageId pg = kv.alloc_page((int) qi);
                        CHECK(pg != kNoPage, "%s: alloc_page", tag);
                        pages.push_back(pg);
                    }
                    CHECK(hook.update_pages(sid, pages, err), "%s: update_pages", tag);
                }
            };
            auto step_one = [&](int64_t sid, int32_t tok, int64_t p, std::vector<PageId>& pages, std::vector<float>& lg) {
                ensure_page(sid, p, pages);
                CompositionHook::WindowRow wr{};
                wr.stream_id = sid; wr.token = tok; wr.pos = p; wr.first = (p == 0); wr.need_logits = true;
                StepRow sr{}; sr.stream_id = sid; sr.tokens = 1; sr.prefix_cells = p; sr.decode = true;
                StepBatch batch; batch.rows = {sr};
                WideBatchExecutor::Stats st;
                CHECK(hook.begin_window({wr}, ex.stream(), err) && ex.run(batch, StreamDeviceTable{}, st, err) &&
                      hook.finish_window({wr}, ex.stream(), err) && cudaStreamSynchronize(ex.stream()) == cudaSuccess,
                      "%s: step_one: %s", tag, err.c_str());
                lg.resize((size_t) NV);
                CHECK(cudaMemcpy(lg.data(), hook.logits_row(0), (size_t) NV * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
                      "%s: step_one D2H", tag);
            };

            // Prompt ends with unique token 77 (forces neural fallback first), followed by repeated 0..4 cycles
            // so HybridDrafterAdapter must exercise BOTH neural fallback AND >=3-token n-gram hits!
            const std::vector<int32_t> prompt = {0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 1, 0, 2, 4, 3, 77};
            const int kGen = 32;
            std::vector<int32_t> ref_toks;
            std::vector<std::vector<float>> ref_lgs;
            {
                std::vector<PageId> p0;
                CHECK(hook.bind_stream(0, {}, err), "%s: bind 0", tag);
                std::vector<float> lg;
                int64_t pos = 0;
                for (int32_t t : prompt) step_one(0, t, pos++, p0, lg);
                int32_t cur = m10b_synth::argmax_f(lg);
                for (int s = 0; s < kGen; ++s) {
                    ref_toks.push_back(cur);
                    ref_lgs.push_back(lg);
                    if (s + 1 < kGen) {
                        step_one(0, cur, pos++, p0, lg);
                        cur = m10b_synth::argmax_f(lg);
                    }
                }
                hook.unbind_stream(0);
                for (PageId p : p0) kv.release_page(p);
            }

            MockNeuralCounters ctr;
            HybridDrafterAdapter hybrid(std::make_unique<MockNeuralDrafter>(&ctr),
                                        /*min_match_len=*/3, /*skip_min_len=*/4);
            DrafterOpenConfig hcfg;
            hcfg.geometry = &rg;
            hcfg.max_draft = 4;
            CHECK(hybrid.open(hcfg, err) && hybrid.neural_active(), "%s: hybrid open: %s", tag, err.c_str());
            CHECK(hybrid.bind_stream(1, err), "%s: hybrid bind_stream", tag);
            hybrid.begin_turn(1, prompt.data(), (int64_t) prompt.size(), 0);

            std::vector<PageId> p1;
            CHECK(hook.bind_stream(1, {}, err), "%s: bind 1", tag);
            std::vector<float> cur_lg;
            int64_t pos = 0;
            for (int32_t t : prompt) step_one(1, t, pos++, p1, cur_lg);

            std::vector<int32_t> hy_toks;
            std::vector<std::vector<float>> hy_lgs;
            int32_t anchor = m10b_synth::argmax_f(cur_lg);
            hy_toks.push_back(anchor);
            hy_lgs.push_back(cur_lg);
            hybrid.on_commit_rollback(1, 0, 0, &anchor, 1, pos, 0);

            int64_t src_pos = pos - 1;
            int64_t src_n = 1;
            while ((int) hy_toks.size() < kGen) {
                DraftLaunchInput in{};
                in.dev_tap_row = (const void*) hook.tap_row(0);
                in.n_new = src_n;
                in.pos0 = src_pos;
                in.anchor_token = anchor;
                in.max_draft = std::min<int64_t>(4, (int64_t) (kGen - (int) hy_toks.size()));
                in.ring = 0;
                CHECK(hybrid.draft_launch(1, in, err), "%s: hybrid draft_launch: %s", tag, err.c_str());
                int32_t dids[8] = {}; float dprobs[8] = {};
                const int64_t nd = hybrid.draft_finish(1, dids, dprobs, 8, err);
                CHECK(nd > 0, "%s: hybrid draft_finish expected >0 (got %lld)", tag, (long long) nd);
                const int64_t into = pos % geo.page_tokens;
                int kd = (int) std::min<int64_t>(nd, (int64_t) (kGen - (int) hy_toks.size()));
                if (into != 0 && kd + 1 > (int) (geo.page_tokens - into)) {
                    kd = std::max(0, (int) (geo.page_tokens - into) - 1);
                }
                if (kd < 1) {
                    step_one(1, anchor, pos, p1, cur_lg);
                    src_pos = pos; src_n = 1; ++pos;
                    const int32_t nxt = m10b_synth::argmax_f(cur_lg);
                    hybrid.on_commit_rollback(1, 0, 0, &nxt, 1, pos, 0);
                    hy_toks.push_back(nxt);
                    hy_lgs.push_back(cur_lg);
                    anchor = nxt;
                    continue;
                }
                ensure_page(1, pos, p1);
                std::vector<CompositionHook::WindowRow> wrows;
                for (int j = 0; j <= kd; ++j) {
                    CompositionHook::WindowRow wr{};
                    wr.stream_id = 1; wr.token = (j == 0) ? anchor : dids[j - 1];
                    wr.pos = pos + j; wr.first = false; wr.need_logits = true; wr.speculative = true;
                    wrows.push_back(wr);
                }
                StepRow sr{}; sr.stream_id = 1; sr.tokens = kd + 1; sr.prefix_cells = pos; sr.decode = true;
                StepBatch batch; batch.rows = {sr};
                WideBatchExecutor::Stats st;
                CHECK(hook.begin_window(wrows, ex.stream(), err) && ex.run(batch, StreamDeviceTable{}, st, err) &&
                      hook.finish_window(wrows, ex.stream(), err) && cudaStreamSynchronize(ex.stream()) == cudaSuccess,
                      "%s: hybrid verify: %s", tag, err.c_str());
                std::vector<int32_t> emitted;
                std::vector<std::vector<float>> wlgs((size_t) (kd + 1));
                int n_keep = kd + 1;
                for (int j = 0; j <= kd; ++j) {
                    wlgs[(size_t) j].resize((size_t) NV);
                    CHECK(cudaMemcpy(wlgs[(size_t) j].data(), hook.logits_row((size_t) j),
                                     (size_t) NV * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "%s: hybrid D2H", tag);
                    const int32_t t = m10b_synth::argmax_f(wlgs[(size_t) j]);
                    emitted.push_back(t);
                    n_keep = j + 1;
                    if (j < kd && t != dids[j]) break;
                    if ((int) hy_toks.size() + (int) emitted.size() >= kGen) break;
                }
                // Transcript-before-overlap order: reconcile before next round!
                hybrid.on_commit_rollback(1, kd, n_keep - 1, emitted.data(), (int64_t) emitted.size(), pos + 1, 0);
                CHECK(hook.commit_speculative(1, n_keep, ex.stream(), err) &&
                      cudaStreamSynchronize(ex.stream()) == cudaSuccess, "%s: hybrid commit", tag);
                for (int j = 0; j < (int) emitted.size(); ++j) {
                    hy_toks.push_back(emitted[(size_t) j]);
                    hy_lgs.push_back(std::move(wlgs[(size_t) j]));
                }
                src_pos = pos; src_n = n_keep;
                pos += n_keep;
                anchor = emitted.back();
            }

            float max_diff = 0.0f;
            int exact_greedy = 0;
            CHECK(hy_toks.size() == ref_toks.size(), "%s: token count mismatch", tag);
            for (size_t i = 0; i < ref_toks.size(); ++i) {
                if (hy_toks[i] == ref_toks[i]) ++exact_greedy;
                for (size_t j = 0; j < ref_lgs[i].size(); ++j)
                    max_diff = std::max(max_diff, std::fabs(hy_lgs[i][j] - ref_lgs[i][j]));
            }
            const SpecCensus hcen = hybrid.census();
            CHECK(exact_greedy == kGen && max_diff == 0.0f,
                  "%s: hybrid vs T=1 greedy=%d/%d max_diff=%.3e (want 0.000e+00)",
                  tag, exact_greedy, kGen, (double) max_diff);
            CHECK(hcen.hybrid_neural_rounds > 0 && hcen.hybrid_ngram_rounds > 0 && ctr.ctx_syncs > 0,
                  "%s: expected both tiers active + neural ctx syncs (ngram=%lld neural=%lld ctx=%lld)",
                  tag, (long long) hcen.hybrid_ngram_rounds, (long long) hcen.hybrid_neural_rounds,
                  (long long) ctr.ctx_syncs);
            CHECK(ctr.transcript.size() == prompt.size() + hy_toks.size(),
                  "%s: neural transcript drifted (%zu vs %zu)",
                  tag, ctr.transcript.size(), prompt.size() + hy_toks.size());

            std::printf("  %s: greedy=%d/%d max_diff=%.3e ngram_r=%lld neural_r=%lld ctx_sync=%lld PASS\n",
                        tag, exact_greedy, kGen, (double) max_diff,
                        (long long) hcen.hybrid_ngram_rounds, (long long) hcen.hybrid_neural_rounds,
                        (long long) ctr.ctx_syncs);

            hybrid.unbind_stream(1);
            hook.unbind_stream(1);
            for (PageId p : p1) kv.release_page(p);
            ex.close(); hook.close();
            CHECK(kv.close() == 0 && pool.leak_count() == 0, "%s: leaks", tag);
            states.close(); pool.close(); mc.close();
        }
        std::filesystem::remove_all(tmp, ec);

        // ---- (4) Two-Threshold First-Token Consensus Unit Proof (3 <= match_len < skip_min=8) ----
        // Verify:
        //   (a) Agreeing first token (ngram_ids[0] == neural_ids[0]): accepts full ngram continuation (prob=1.0f),
        //       hybrid_ngram_rounds == 1, hybrid_neural_rounds == 0, ctx_syncs == 0 (neural graph ran async!).
        //   (b) Disagreeing first token (ngram_ids[0] != neural_ids[0]): rejects ngram false positive and returns
        //       neural_ids untouched, hybrid_neural_rounds == 1, hybrid_ngram_rounds == 0, ctx_syncs == 0.
        {
            class ScriptedNeuralDrafter final : public IDrafterAdapter {
            public:
                ScriptedNeuralDrafter(std::vector<int32_t> reply, int64_t* ctx_syncs, int64_t* launches)
                    : reply_(std::move(reply)), ctx_syncs_(ctx_syncs), launches_(launches) {}
                const char* name() const override { return "scripted_neural"; }
                TapSpec taps() const override {
                    TapSpec ts; ts.layers = {0}; ts.hidden_states = true; ts.max_draft_tokens = 4;
                    ts.supports_async_overlap = true; return ts;
                }
                bool open(const DrafterOpenConfig&, std::string&) override { return true; }
                bool bind_stream(int64_t, std::string&) override { return true; }
                void unbind_stream(int64_t) override {}
                bool on_window_context(int64_t, const void*, const int32_t*, int64_t n, int64_t, std::string&, int) override {
                    if (n > 0) ++(*ctx_syncs_);
                    return true;
                }
                bool draft_launch(int64_t, const DraftLaunchInput&, std::string&) override {
                    ++(*launches_);
                    return true;
                }
                int64_t draft_finish(int64_t, int32_t* out_ids, float* out_probs, int64_t cap, std::string&) override {
                    const int64_t n = std::min<int64_t>(cap, (int64_t) reply_.size());
                    for (int64_t j = 0; j < n; ++j) {
                        if (out_ids) out_ids[j] = reply_[(size_t) j];
                        if (out_probs) out_probs[j] = 0.85f;
                    }
                    return n;
                }
                void on_commit_rollback(int64_t, int64_t, int64_t, const int32_t*, int64_t, int64_t, int) override {}
                SpecCensus census() const override { return SpecCensus{}; }
            private:
                std::vector<int32_t> reply_;
                int64_t* ctx_syncs_;
                int64_t* launches_;
            };

            // Prompt has a 4-token suffix [10, 20, 30, 40] that previously appeared followed by [50, 60, 70, 80].
            // With min_match=3 and skip_min=8, match_len==4 falls strictly in Tier 2 (Async Neural Consensus).
            const std::vector<int32_t> cprompt = {1, 2, 10, 20, 30, 40, 50, 60, 70, 80, 99, 10, 20, 30, 40};
            std::string cerr;

            // (a) Consensus AGREE: neural proposes [50, 111, 222] -> ngram_ids[0]==50 == neural_ids[0] -> adopt ngram [50,60,70,80]!
            {
                int64_t cs = 0, nl = 0;
                HybridDrafterAdapter hy(std::make_unique<ScriptedNeuralDrafter>(std::vector<int32_t>{50, 111, 222}, &cs, &nl), 3, 8);
                DrafterOpenConfig cfg; cfg.max_draft = 4;
                CHECK(hy.open(cfg, cerr) && hy.bind_stream(0, cerr), "consensus-agree open/bind");
                hy.begin_turn(0, cprompt.data(), (int64_t) cprompt.size(), 0);
                DraftLaunchInput in{}; in.dev_tap_row = (const void*) 0x1; in.n_new = 1;
                in.pos0 = (int64_t) cprompt.size() - 2; in.anchor_token = 40; in.max_draft = 4;
                CHECK(hy.draft_launch(0, in, cerr), "consensus-agree launch");
                int32_t got_ids[8] = {}; float got_probs[8] = {};
                const int64_t nd = hy.draft_finish(0, got_ids, got_probs, 8, cerr);
                CHECK(nd == 4 && got_ids[0] == 50 && got_ids[1] == 60 && got_ids[2] == 70 && got_ids[3] == 80 &&
                      got_probs[0] == 1.0f && nl == 1 && cs == 0 &&
                      hy.ngram_rounds() == 1 && hy.neural_rounds() == 0,
                      "consensus-agree failed: nd=%lld ids=[%d,%d,%d,%d] nl=%lld cs=%lld ng_r=%lld nn_r=%lld",
                      (long long) nd, got_ids[0], got_ids[1], got_ids[2], got_ids[3],
                      (long long) nl, (long long) cs, (long long) hy.ngram_rounds(), (long long) hy.neural_rounds());
            }

            // (b) Consensus DISAGREE: neural proposes [555, 666, 777] -> ngram_ids[0]==50 != 555 -> keep neural [555,666,777]!
            {
                int64_t cs = 0, nl = 0;
                HybridDrafterAdapter hy(std::make_unique<ScriptedNeuralDrafter>(std::vector<int32_t>{555, 666, 777}, &cs, &nl), 3, 8);
                DrafterOpenConfig cfg; cfg.max_draft = 4;
                CHECK(hy.open(cfg, cerr) && hy.bind_stream(0, cerr), "consensus-disagree open/bind");
                hy.begin_turn(0, cprompt.data(), (int64_t) cprompt.size(), 0);
                DraftLaunchInput in{}; in.dev_tap_row = (const void*) 0x1; in.n_new = 1;
                in.pos0 = (int64_t) cprompt.size() - 2; in.anchor_token = 40; in.max_draft = 4;
                CHECK(hy.draft_launch(0, in, cerr), "consensus-disagree launch");
                int32_t got_ids[8] = {}; float got_probs[8] = {};
                const int64_t nd = hy.draft_finish(0, got_ids, got_probs, 8, cerr);
                CHECK(nd == 3 && got_ids[0] == 555 && got_ids[1] == 666 && got_ids[2] == 777 &&
                      nl == 1 && cs == 0 && hy.ngram_rounds() == 0 && hy.neural_rounds() == 1,
                      "consensus-disagree failed: nd=%lld ids=[%d,%d,%d] nl=%lld cs=%lld ng_r=%lld nn_r=%lld",
                      (long long) nd, got_ids[0], got_ids[1], got_ids[2],
                      (long long) nl, (long long) cs, (long long) hy.ngram_rounds(), (long long) hy.neural_rounds());
            }
        }
    }

    OK("v0.3.0: adaptive byte-budget BasinKV (12/16/24/48 GB + 4x QSA + override) and M11-C HybridDrafterAdapter (0.000e+00 + two-threshold consensus + auto fallback) verified");
}

// ===================================================================================================
// v0.3.1: Direct-GGUF adaptation for published 2-shard unsloth/Qwen4-35B-A3B-GGUF
//   (Catch 1: nextn_predict_layers subtraction + compress_ratios len 41 + arch aliases;
//    Catch 2: merged attn_qkv_gate / hc_*_down_inject / ssm_beta_alpha + quantized HC/PLE dequant;
//    Catch 3: PleTable runtime head_dim=128 IQ4_NL;
//    Catch 4: runtime (n_embd=2048, hc=4, hc_dim=8192) across ple.cu, composition.cpp, bulk_prefill.cpp)
// ===================================================================================================
static void test_v031_qwen4_direct_gguf() {
    std::printf("[v031 qwen4_direct_gguf]\n");
    std::string err;

    const std::filesystem::path tmp = std::filesystem::temp_directory_path() /
        ("hg_v031_qwen4_" + std::to_string((unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(tmp);
    struct DirCleanup {
        std::filesystem::path d;
        ~DirCleanup() { std::error_code ec; std::filesystem::remove_all(d, ec); }
    } cleanup{tmp};

    // ---- Part A: Catch 1 geometry parsing (block_count=41, nextn_predict_layers=1, compress_ratios len 41, aliases)
    {
        for (const char* alias : {"qwen4exp", "qwen4", "qwen4moe", "qwen4_moe"}) {
            const std::string pfx = std::string(alias) + ".";
            std::vector<uint64_t> cr(41, 0);
            for (size_t l = 0; l < 40; ++l) cr[l] = ((l + 1) % 4 == 0) ? 4ull : 0ull;
            cr[40] = 4ull;  // Unsloth trailing MTP layer entry!
            std::vector<m10b_synth::GgufKv> kvs = {
                {"general.alignment", 4u, 32u, 0.0f, "", 0u, {}},
                {"general.architecture", 8u, 0u, 0.0f, alias, 0u, {}},
                {pfx + "block_count", 4u, 41u, 0.0f, "", 0u, {}},
                {pfx + "nextn_predict_layers", 4u, 1u, 0.0f, "", 0u, {}},
                {pfx + "embedding_length", 4u, 2048u, 0.0f, "", 0u, {}},
                {pfx + "expert_feed_forward_length", 4u, 512u, 0.0f, "", 0u, {}},
                {pfx + "expert_shared_feed_forward_length", 4u, 512u, 0.0f, "", 0u, {}},
                {pfx + "expert_count", 4u, 256u, 0.0f, "", 0u, {}},
                {pfx + "expert_used_count", 4u, 8u, 0.0f, "", 0u, {}},
                {pfx + "attention.head_count", 4u, 16u, 0.0f, "", 0u, {}},
                {pfx + "attention.head_count_kv", 4u, 2u, 0.0f, "", 0u, {}},
                {pfx + "attention.key_length", 4u, 256u, 0.0f, "", 0u, {}},
                {pfx + "attention.value_length", 4u, 256u, 0.0f, "", 0u, {}},
                {pfx + "attention.layer_norm_rms_epsilon", 6u, 0u, 1e-6f, "", 0u, {}},
                {pfx + "rope.dimension_count", 4u, 64u, 0.0f, "", 0u, {}},
                {pfx + "rope.freq_base", 6u, 0u, 10000000.0f, "", 0u, {}},
                {pfx + "full_attention_interval", 4u, 4u, 0.0f, "", 0u, {}},
                {pfx + "ssm.conv_kernel", 4u, 4u, 0.0f, "", 0u, {}},
                {pfx + "ssm.state_size", 4u, 128u, 0.0f, "", 0u, {}},
                {pfx + "ssm.group_count", 4u, 16u, 0.0f, "", 0u, {}},
                {pfx + "ssm.time_step_rank", 4u, 32u, 0.0f, "", 0u, {}},
                {pfx + "ssm.inner_size", 4u, 4096u, 0.0f, "", 0u, {}},
                {pfx + "hyper_connection.count", 4u, 4u, 0.0f, "", 0u, {}},
                {pfx + "hyper_connection.low_rank", 4u, 256u, 0.0f, "", 0u, {}},
                {pfx + "attention.indexer.head_count", 4u, 4u, 0.0f, "", 0u, {}},
                {pfx + "attention.indexer.key_length", 4u, 128u, 0.0f, "", 0u, {}},
                {pfx + "attention.indexer.top_k", 4u, 2048u, 0.0f, "", 0u, {}},
                {pfx + "attention.compress_ratios", 9u, 0u, 0.0f, "", 4u, cr},
            };
            const std::filesystem::path mp = tmp / (std::string("meta_") + alias + ".gguf");
            CHECK(m10b_synth::write_synth_gguf(mp, kvs, {}), "write meta %s", alias);
            strata::GgufFile gf(mp.string());
            strata::core::ModelGeometry g;
            std::string gerr;
            CHECK(strata::core::read_model_geometry(gf, g, gerr), "read_model_geometry(%s): %s", alias, gerr.c_str());
            CHECK(g.family == strata::ModelFamily::Qwen4Exp && g.n_layers == 40 && g.n_mtp_layers == 1 &&
                  g.idx_block == 4 && g.n_embd == 2048 && g.hc == 4 && g.hc_lr == 256 &&
                  g.ssm_conv_channels == 8192 && g.ssm_value_dim == 4096,
                  "Catch 1 geometry mismatch for alias %s (nl=%lld mtp=%lld idx=%lld)",
                  alias, (long long) g.n_layers, (long long) g.n_mtp_layers, (long long) g.idx_block);
        }
        // Verify ModelFamily::Qwen4Exp rejects invalid nextn_predict_layers >= block_count.
        {
            std::vector<m10b_synth::GgufKv> bad_kvs = {
                {"general.alignment", 4u, 32u, 0.0f, "", 0u, {}},
                {"general.architecture", 8u, 0u, 0.0f, "qwen4exp", 0u, {}},
                {"qwen4exp.block_count", 4u, 4u, 0.0f, "", 0u, {}},
                {"qwen4exp.nextn_predict_layers", 4u, 4u, 0.0f, "", 0u, {}},
            };
            const std::filesystem::path bp = tmp / "meta_bad_mtp.gguf";
            CHECK(m10b_synth::write_synth_gguf(bp, bad_kvs, {}), "write bad mtp");
            strata::GgufFile gf(bp.string());
            strata::core::ModelGeometry g;
            std::string gerr;
            CHECK(!strata::core::read_model_geometry(gf, g, gerr), "nextn_predict_layers >= block_count must fail");
        }
    }

    // ---- Part B: 2-shard Unsloth Qwen4-35B-A3B split GGUF vs pre-split reference (0.000e+00 bit-exact!)
    const int64_t N = 2048, NFF = 512, NFF_SH = 512, NE = 16, K = 8, NV = 256;
    const int64_t NH = 16, NKV = 2, HD = 256, NROT = 64;
    const int64_t HK = 16, HV = 32, S = 128, DCONV = 4;
    const int64_t C = 2 * HK * S + HV * S;  // 8192
    const int64_t ZV = HV * S;               // 4096
    const int64_t NL = 4, HC = 4, LR = 256, HCDIM = HC * N;  // 8192
    const int64_t PLE_HD = 128;              // 16 * 128 = 2048 = N
    const uint64_t PLE_VOCAB_PER_HEAD = 16;
    const uint64_t PLE_ROWS = (uint64_t) strata::kernels::PLE_N_HEADS * PLE_VOCAB_PER_HEAD;  // 256

    auto make_f32_from_vec = [](const std::vector<uint64_t>& shape, const std::vector<float>& vals) {
        m10b_synth::QTensor qt;
        qt.type = 0;  // F32
        qt.shape = shape;
        qt.f32 = vals;
        qt.raw.resize(vals.size() * 4);
        std::memcpy(qt.raw.data(), vals.data(), vals.size() * 4);
        return qt;
    };
    auto make_f16 = [](const std::vector<uint64_t>& shape, uint64_t seed, float lo, float hi) {
        m10b_synth::QTensor qt;
        qt.type = 1;  // F16
        qt.shape = shape;
        size_t n = 1;
        for (uint64_t d : shape) n *= (size_t) d;
        qt.raw.resize(n * 2);
        qt.f32.resize(n);
        m10b_synth::Rng rng(seed);
        for (size_t i = 0; i < n; ++i) {
            const uint16_t h = m10b_synth::f32_to_f16(rng.uniform(lo, hi));
            std::memcpy(qt.raw.data() + i * 2, &h, 2);
            qt.f32[i] = m10b_synth::f16_to_f32(h);
        }
        return qt;
    };
    auto concat_ne1 = [](const m10b_synth::QTensor& a, const m10b_synth::QTensor& b) {
        m10b_synth::QTensor m;
        m.type = a.type;
        m.shape = {a.shape[0], a.shape[1] + b.shape[1]};
        m.raw.reserve(a.raw.size() + b.raw.size());
        m.raw.insert(m.raw.end(), a.raw.begin(), a.raw.end());
        m.raw.insert(m.raw.end(), b.raw.begin(), b.raw.end());
        m.f32.reserve(a.f32.size() + b.f32.size());
        m.f32.insert(m.f32.end(), a.f32.begin(), a.f32.end());
        m.f32.insert(m.f32.end(), b.f32.begin(), b.f32.end());
        return m;
    };
    auto make_iq_3d = [](uint32_t gguf_type, uint64_t blk_bytes, uint64_t ne0, uint64_t ne1, uint64_t ne2,
                         uint64_t seed, float d_scale) {
        m10b_synth::QTensor qt;
        qt.type = gguf_type;
        qt.shape = {ne0, ne1, ne2};
        const size_t n_blk = (size_t) ((ne0 * ne1 * ne2) / 256);
        qt.raw.resize(n_blk * (size_t) blk_bytes);
        m10b_synth::Rng rng(seed);
        for (size_t b = 0; b < n_blk; ++b) {
            uint8_t* dst = qt.raw.data() + b * (size_t) blk_bytes;
            const uint16_t dh = m10b_synth::f32_to_f16(d_scale * rng.uniform(0.5f, 1.0f));
            std::memcpy(dst, &dh, 2);
            for (size_t j = 2; j < (size_t) blk_bytes; ++j) dst[j] = (uint8_t) (rng.u32() & 0xFFu);
        }
        return qt;
    };
    auto make_ple_iq4nl = [](uint64_t head_dim, uint64_t n_rows, uint64_t seed) {
        m10b_synth::QTensor qt;
        qt.type = 20;  // IQ4_NL
        qt.shape = {head_dim, n_rows};
        const size_t n_blk = (size_t) ((head_dim / 32) * n_rows);
        qt.raw.resize(n_blk * 18);
        m10b_synth::Rng rng(seed);
        for (size_t b = 0; b < n_blk; ++b) {
            uint8_t* dst = qt.raw.data() + b * 18;
            const uint16_t dh = m10b_synth::f32_to_f16(rng.uniform(0.001f, 0.004f));
            std::memcpy(dst, &dh, 2);
            for (int j = 0; j < 16; ++j) dst[2 + j] = (uint8_t) (rng.u32() & 0xFFu);
        }
        return qt;
    };

    auto build_qwen4_2shard = [&](const std::string& stem, bool merged_unsloth, bool ple_key_q8_native,
                                  std::filesystem::path& out_s1, std::filesystem::path& out_s2) -> bool {
        out_s1 = tmp / (stem + "-00001-of-00002.gguf");
        out_s2 = tmp / (stem + "-00002-of-00002.gguf");
        const std::string pfx = "qwen4exp.";
        std::vector<uint64_t> cr = {0, 0, 0, 4, 4};  // 4 trunk + 1 MTP
        std::vector<uint64_t> ple_mult = {23703573157769ull, 20109073645365ull, 8052911324071ull};
        std::vector<uint64_t> ple_vocab(strata::kernels::PLE_N_HEADS, PLE_VOCAB_PER_HEAD);
        std::vector<uint64_t> ple_off(strata::kernels::PLE_N_HEADS);
        for (int h = 0; h < strata::kernels::PLE_N_HEADS; ++h) ple_off[(size_t) h] = (uint64_t) h * PLE_VOCAB_PER_HEAD;

        std::vector<m10b_synth::GgufEntry> e1, e2;
        uint64_t seed = 0x31400001ull;
        auto add1 = [&](const std::string& name, m10b_synth::QTensor qt) { e1.push_back({name, std::move(qt)}); };

        add1("token_embd.weight", m10b_synth::make_q8_0(N, NV, seed++, 0.35f));
        add1("output.weight", m10b_synth::make_q8_0(N, NV, seed++, 0.15f));
        add1("output_hc_norm.weight", m10b_synth::make_f32({(uint64_t) HCDIM}, seed++, 0.8f, 1.2f));
        {
            auto ohd = m10b_synth::make_q8_0(HCDIM, LR, seed++, 0.04f);
            auto ohu = m10b_synth::make_q8_0(LR, HCDIM, seed++, 0.04f);
            if (merged_unsloth) {
                add1("output_hc_down.weight", std::move(ohd));
                add1("output_hc_up.weight", std::move(ohu));
            } else {
                add1("output_hc_down.weight", make_f32_from_vec({(uint64_t) HCDIM, (uint64_t) LR}, ohd.f32));
                add1("output_hc_up.weight", make_f32_from_vec({(uint64_t) LR, (uint64_t) HCDIM}, ohu.f32));
            }
        }

        for (int64_t l = 0; l < NL; ++l) {
            const std::string bp = "blk." + std::to_string(l) + ".";
            for (const char* hp : {"hc_attn_", "hc_ffn_"}) {
                add1(bp + hp + "norm.weight", m10b_synth::make_f32({(uint64_t) HCDIM}, seed++, 0.8f, 1.2f));
                auto dn = m10b_synth::make_q8_0(HCDIM, LR, seed++, 0.04f);
                auto inj = m10b_synth::make_q8_0(HCDIM, HC, seed++, 0.04f);
                auto up = m10b_synth::make_q8_0(LR, HCDIM, seed++, 0.04f);
                if (merged_unsloth) {
                    add1(bp + hp + "down_inject.weight", concat_ne1(dn, inj));
                    add1(bp + hp + "up.weight", std::move(up));
                } else {
                    add1(bp + hp + "down.weight", make_f32_from_vec({(uint64_t) HCDIM, (uint64_t) LR}, dn.f32));
                    add1(bp + hp + "inject.weight", make_f32_from_vec({(uint64_t) HCDIM, (uint64_t) HC}, inj.f32));
                    add1(bp + hp + "up.weight", make_f32_from_vec({(uint64_t) LR, (uint64_t) HCDIM}, up.f32));
                }
            }
            if (l == 1) {
                // PLE layer 1 tensors: test quantized Q4_K (dequant -> BF16) OR Q8_0 (native key), plus quantized Q8_0 value!
                m10b_synth::QTensor pk = ple_key_q8_native
                    ? m10b_synth::make_q8_0(N, HCDIM, seed++, 0.03f)
                    : [&] {
                          auto q4 = m10b_synth::make_q4_k(N, HCDIM, 1, seed++, 0.03f);
                          q4.shape = {(uint64_t) N, (uint64_t) HCDIM};
                          return q4;
                      }();
                auto pv = m10b_synth::make_q8_0(N, N, seed++, 0.03f);
                if (merged_unsloth) {
                    add1(bp + "ple_key.weight", std::move(pk));
                    add1(bp + "ple_value.weight", std::move(pv));
                } else {
                    if (ple_key_q8_native) add1(bp + "ple_key.weight", std::move(pk));
                    else add1(bp + "ple_key.weight", make_f32_from_vec({(uint64_t) N, (uint64_t) HCDIM}, pk.f32));
                    add1(bp + "ple_value.weight", make_f32_from_vec({(uint64_t) N, (uint64_t) N}, pv.f32));
                }
                add1(bp + "ple_norm_key.weight", m10b_synth::make_f32({(uint64_t) HCDIM}, seed++, 0.8f, 1.2f));
                add1(bp + "ple_norm_query.weight", m10b_synth::make_f32({(uint64_t) HCDIM}, seed++, 0.8f, 1.2f));
                add1(bp + "ple_norm_conv.weight", m10b_synth::make_f32({(uint64_t) HCDIM}, seed++, 0.8f, 1.2f));
                add1(bp + "ple_conv1d.weight", make_f16({(uint64_t) strata::kernels::PLE_CONV_KERNEL, (uint64_t) HCDIM},
                                                        seed++, -0.15f, 0.15f));
            }
            const bool qsa = ((l + 1) % 4 == 0);
            if (!qsa) {
                auto qkv = m10b_synth::make_q8_0(N, C, seed++, 0.025f);
                auto gate = m10b_synth::make_q8_0(N, ZV, seed++, 0.03f);
                if (merged_unsloth) {
                    add1(bp + "attn_qkv_gate.weight", concat_ne1(qkv, gate));
                } else {
                    add1(bp + "attn_qkv.weight", std::move(qkv));
                    add1(bp + "attn_gate.weight", std::move(gate));
                }
                add1(bp + "ssm_out.weight", m10b_synth::make_q8_0(ZV, N, seed++, 0.025f));
                // Note llama.cpp order: rows [0..HV-1] = ssm_beta, rows [HV..2*HV-1] = ssm_alpha!
                auto beta = m10b_synth::make_q8_0(N, HV, seed++, 0.025f);
                auto alpha = m10b_synth::make_q8_0(N, HV, seed++, 0.025f);
                if (merged_unsloth) {
                    add1(bp + "ssm_beta_alpha.weight", concat_ne1(beta, alpha));
                } else {
                    add1(bp + "ssm_beta.weight", make_f32_from_vec({(uint64_t) N, (uint64_t) HV}, beta.f32));
                    add1(bp + "ssm_alpha.weight", make_f32_from_vec({(uint64_t) N, (uint64_t) HV}, alpha.f32));
                }
                add1(bp + "ssm_conv1d.weight", m10b_synth::make_f32({(uint64_t) DCONV, (uint64_t) C}, seed++, -0.25f, 0.25f));
                add1(bp + "ssm_norm.weight", m10b_synth::make_f32({(uint64_t) S}, seed++, 0.8f, 1.2f));
                add1(bp + "ssm_dt.bias", m10b_synth::make_f32({(uint64_t) HV}, seed++, -0.5f, 0.5f));
                add1(bp + "ssm_a", m10b_synth::make_f32({(uint64_t) HV}, seed++, -0.6f, -0.1f));
            } else {
                add1(bp + "attn_q.weight", m10b_synth::make_q8_0(N, NH * 2 * HD, seed++, 0.025f));
                add1(bp + "attn_k.weight", m10b_synth::make_q8_0(N, NKV * HD, seed++, 0.025f));
                add1(bp + "attn_v.weight", m10b_synth::make_q8_0(N, NKV * HD, seed++, 0.025f));
                add1(bp + "attn_output.weight", m10b_synth::make_q8_0(NH * HD, N, seed++, 0.025f));
                add1(bp + "attn_q_norm.weight", m10b_synth::make_f32({(uint64_t) HD}, seed++, 0.8f, 1.2f));
                add1(bp + "attn_k_norm.weight", m10b_synth::make_f32({(uint64_t) HD}, seed++, 0.8f, 1.2f));
                add1(bp + "indexer.k_proj.weight", m10b_synth::make_f32({(uint64_t) N, 128u}, seed++, -0.025f, 0.025f, true));
                add1(bp + "indexer.q_proj.weight", m10b_synth::make_f32({(uint64_t) N, 512u}, seed++, -0.025f, 0.025f, true));
                add1(bp + "indexer.k_norm.weight", m10b_synth::make_f32({128u}, seed++, 0.8f, 1.2f));
                add1(bp + "indexer.q_norm.weight", m10b_synth::make_f32({128u}, seed++, 0.8f, 1.2f));
            }
            add1(bp + "ffn_gate_inp.weight", m10b_synth::make_f32({(uint64_t) N, (uint64_t) NE}, seed++, -0.025f, 0.025f, true));
            add1(bp + "ffn_gate_inp_shexp.weight", m10b_synth::make_f32({(uint64_t) N}, seed++, -0.025f, 0.025f, true));
            add1(bp + "ffn_gate_shexp.weight", m10b_synth::make_q8_0(N, NFF_SH, seed++, 0.025f));
            add1(bp + "ffn_up_shexp.weight", m10b_synth::make_q8_0(N, NFF_SH, seed++, 0.025f));
            add1(bp + "ffn_down_shexp.weight", m10b_synth::make_q8_0(NFF_SH, N, seed++, 0.025f));
            // Catch #7: exercise exact published unsloth/Qwen4-35B-A3B-GGUF UD-IQ3_XXS expert pairs:
            //   even layers (0, 2): gate/up = IQ3_XXS (18), down = IQ3_S (21)
            //   odd  layers (1, 3): gate/up = IQ4_XS  (23), down = Q4_K  (12)
            if ((l & 1) == 0) {
                add1(bp + "ffn_gate_exps.weight", make_iq_3d(18u, 98u, N, NFF, NE, seed++, 0.004f));
                add1(bp + "ffn_up_exps.weight", make_iq_3d(18u, 98u, N, NFF, NE, seed++, 0.004f));
                add1(bp + "ffn_down_exps.weight", make_iq_3d(21u, 110u, NFF, N, NE, seed++, 0.004f));
            } else {
                add1(bp + "ffn_gate_exps.weight", make_iq_3d(23u, 136u, N, NFF, NE, seed++, 0.0005f));
                add1(bp + "ffn_up_exps.weight", make_iq_3d(23u, 136u, N, NFF, NE, seed++, 0.0005f));
                add1(bp + "ffn_down_exps.weight", m10b_synth::make_q4_k(NFF, N, NE, seed++, 0.025f));
            }
        }

        // Trailing dummy MTP layer blk.4.* (must be skipped completely by ModelCore/WeightTable/NativeDense!)
        {
            const std::string mp = "blk.4.";
            add1(mp + "nextn.eh_proj.weight", m10b_synth::make_q8_0(2 * N, N, seed++, 0.01f));
            add1(mp + "nextn.enorm.weight", m10b_synth::make_f32({(uint64_t) N}, seed++, 0.9f, 1.1f));
            add1(mp + "hc_attn_down_inject.weight", m10b_synth::make_q8_0(HCDIM, LR + HC, seed++, 0.01f));
            add1(mp + "ffn_gate_exps.weight", m10b_synth::make_q4_k(N, NFF, NE, seed++, 0.01f));
            add1(mp + "ffn_up_exps.weight", m10b_synth::make_q4_k(N, NFF, NE, seed++, 0.01f));
            add1(mp + "ffn_down_exps.weight", m10b_synth::make_q5_k(NFF, N, NE, seed++, 0.01f));
        }

        // Shard 2 holds ONLY per_layer_token_embd.weight [128, 256] IQ4_NL (matching Unsloth Qwen4-35B-A3B shard 2).
        e2.push_back({"per_layer_token_embd.weight", make_ple_iq4nl(PLE_HD, PLE_ROWS, 0x99887766ull)});
        const uint32_t total_tensors = (uint32_t) (e1.size() + e2.size());

        std::vector<m10b_synth::GgufKv> kvs1 = {
            {"general.alignment", 4u, 32u, 0.0f, "", 0u, {}},
            {"general.architecture", 8u, 0u, 0.0f, "qwen4exp", 0u, {}},
            {"split.no", 4u, 0u, 0.0f, "", 0u, {}},
            {"split.count", 4u, 2u, 0.0f, "", 0u, {}},
            {"split.tensors.count", 4u, total_tensors, 0.0f, "", 0u, {}},
            {pfx + "block_count", 4u, (uint32_t) (NL + 1), 0.0f, "", 0u, {}},
            {pfx + "nextn_predict_layers", 4u, 1u, 0.0f, "", 0u, {}},
            {pfx + "embedding_length", 4u, (uint32_t) N, 0.0f, "", 0u, {}},
            {pfx + "expert_feed_forward_length", 4u, (uint32_t) NFF, 0.0f, "", 0u, {}},
            {pfx + "expert_shared_feed_forward_length", 4u, (uint32_t) NFF_SH, 0.0f, "", 0u, {}},
            {pfx + "expert_count", 4u, (uint32_t) NE, 0.0f, "", 0u, {}},
            {pfx + "expert_used_count", 4u, (uint32_t) K, 0.0f, "", 0u, {}},
            {pfx + "attention.head_count", 4u, (uint32_t) NH, 0.0f, "", 0u, {}},
            {pfx + "attention.head_count_kv", 4u, (uint32_t) NKV, 0.0f, "", 0u, {}},
            {pfx + "attention.key_length", 4u, (uint32_t) HD, 0.0f, "", 0u, {}},
            {pfx + "attention.value_length", 4u, (uint32_t) HD, 0.0f, "", 0u, {}},
            {pfx + "attention.layer_norm_rms_epsilon", 6u, 0u, 1e-6f, "", 0u, {}},
            {pfx + "rope.dimension_count", 4u, (uint32_t) NROT, 0.0f, "", 0u, {}},
            {pfx + "rope.freq_base", 6u, 0u, 10000000.0f, "", 0u, {}},
            {pfx + "full_attention_interval", 4u, 4u, 0.0f, "", 0u, {}},
            {pfx + "ssm.conv_kernel", 4u, (uint32_t) DCONV, 0.0f, "", 0u, {}},
            {pfx + "ssm.state_size", 4u, (uint32_t) S, 0.0f, "", 0u, {}},
            {pfx + "ssm.group_count", 4u, (uint32_t) HK, 0.0f, "", 0u, {}},
            {pfx + "ssm.time_step_rank", 4u, (uint32_t) HV, 0.0f, "", 0u, {}},
            {pfx + "ssm.inner_size", 4u, (uint32_t) ZV, 0.0f, "", 0u, {}},
            {pfx + "hyper_connection.count", 4u, (uint32_t) HC, 0.0f, "", 0u, {}},
            {pfx + "hyper_connection.low_rank", 4u, (uint32_t) LR, 0.0f, "", 0u, {}},
            {pfx + "attention.indexer.head_count", 4u, 4u, 0.0f, "", 0u, {}},
            {pfx + "attention.indexer.key_length", 4u, 128u, 0.0f, "", 0u, {}},
            {pfx + "attention.indexer.top_k", 4u, 2048u, 0.0f, "", 0u, {}},
            {pfx + "attention.compress_ratios", 9u, 0u, 0.0f, "", 4u, cr},
            {pfx + "ple.layer_multipliers", 9u, 0u, 0.0f, "", 10u, ple_mult},
            {pfx + "ple.head_vocab_sizes", 9u, 0u, 0.0f, "", 10u, ple_vocab},
            {pfx + "ple.head_offsets", 9u, 0u, 0.0f, "", 10u, ple_off},
        };
        std::vector<m10b_synth::GgufKv> kvs2 = {
            {"general.alignment", 4u, 32u, 0.0f, "", 0u, {}},
            {"split.no", 4u, 1u, 0.0f, "", 0u, {}},
            {"split.count", 4u, 2u, 0.0f, "", 0u, {}},
            {"split.tensors.count", 4u, total_tensors, 0.0f, "", 0u, {}},
        };
        return m10b_synth::write_synth_gguf(out_s1, kvs1, e1) && m10b_synth::write_synth_gguf(out_s2, kvs2, e2);
    };

    std::filesystem::path u_s1, u_s2, r_s1, r_s2, q8_s1, q8_s2;
    CHECK(build_qwen4_2shard("qwen4_unsloth", true, false, u_s1, u_s2), "build Unsloth 2-shard GGUF");
    CHECK(build_qwen4_2shard("qwen4_presplit", false, false, r_s1, r_s2), "build pre-split 2-shard GGUF");
    CHECK(build_qwen4_2shard("qwen4_q8ple", true, true, q8_s1, q8_s2), "build Unsloth Q8_0 ple_key 2-shard GGUF");

    struct RunResult {
        std::vector<float> pf_logits;
        std::vector<std::vector<float>> dec_logits;
        std::vector<int32_t> spec_toks;
        std::vector<int32_t> ref_toks;
    };

    auto run_2shard = [&](const std::filesystem::path& entry_shard, const char* tag, bool run_spec,
                          RunResult& out) {
        // Test automatic multi-shard + PLE shard discovery from a single passed shard path!
        const std::vector<std::string> discovered = strata::gguf_split_paths(entry_shard.string());
        CHECK(discovered.size() == 2, "%s: expected 2 discovered shards, got %zu", tag, discovered.size());
        std::string ple_shard;
        for (const std::string& sp : discovered) {
            strata::GgufFile sf(sp);
            if (sf.find("per_layer_token_embd.weight") != nullptr) { ple_shard = sp; break; }
        }
        CHECK(!ple_shard.empty(), "%s: auto-PLE discovery failed", tag);

        ModelCore mc;
        ModelCore::Config mcfg;
        mcfg.native_shards = {entry_shard.string()};  // single shard -> ModelCore discovers both shards!
        mcfg.threads = 4;
        mcfg.include_ple_key = true;
        mcfg.host_expert_mode = ModelCore::HostExpertMode::kArena;
        CHECK(mc.open(mcfg, err), "%s: ModelCore::open: %s", tag, err.c_str());
        if (!mc.loaded()) return;

        const auto& g = mc.geometry();
        CHECK(g.n_layers == 4 && g.n_mtp_layers == 1 && g.n_embd == 2048 && g.hc == 4 && g.hc_lr == 256,
              "%s: unexpected geometry", tag);
        // Trailing MTP blk.4.* must NOT be in WeightTable; virtual split entries MUST exist!
        CHECK(mc.weights().find("blk.4.nextn.eh_proj.weight") == nullptr &&
              mc.weights().find("blk.4.hc_attn_down.weight") == nullptr,
              "%s: MTP blk.4.* leaked into WeightTable", tag);
        const auto* rqkv = mc.weights().find("blk.0.attn_qkv.weight");
        const auto* rgate = mc.weights().find("blk.0.attn_gate.weight");
        const auto* rdn = mc.weights().find("blk.0.hc_attn_down.weight");
        const auto* rinj = mc.weights().find("blk.0.hc_attn_inject.weight");
        const auto* rbeta = mc.weights().find("blk.0.ssm_beta.weight");
        const auto* ralpha = mc.weights().find("blk.0.ssm_alpha.weight");
        CHECK(rqkv && rqkv->native_data && rqkv->ne0 == N && rqkv->ne1 == C &&
              rgate && rgate->native_data && rgate->ne0 == N && rgate->ne1 == ZV &&
              rdn && rdn->data && rdn->kind == strata::core::WeightKind::Bf16InF32 && rdn->ne1 == LR &&
              rinj && rinj->data && rinj->kind == strata::core::WeightKind::Bf16InF32 && rinj->ne1 == HC &&
              rbeta && rbeta->data && rbeta->kind == strata::core::WeightKind::Bf16InF32 && rbeta->ne1 == HV &&
              ralpha && ralpha->data && ralpha->kind == strata::core::WeightKind::Bf16InF32 && ralpha->ne1 == HV,
              "%s: virtual split WeightRefs missing or malformed", tag);

        VramPool pool;
        CHECK(pool.open(128ll << 20, 0, err), "%s: VramPool::open: %s", tag, err.c_str());
        const KvPageGeometry geo = KvPageGeometry::for_model(g, 64, err);
        CHECK(err.empty(), "%s: KvPageGeometry: %s", tag, err.c_str());
        PagedKvPool kv;
        CHECK(kv.open(geo, pool, 64, err), "%s: PagedKvPool::open: %s", tag, err.c_str());
        StreamStatePool states;
        CHECK(states.open(g, pool, err, true), "%s: StreamStatePool::open: %s", tag, err.c_str());
        BasinKvHostArena basin;
        CHECK(basin.open(geo, 16ll << 20, err, true), "%s: BasinKV::open: %s", tag, err.c_str());

        // Catch #7: open & fill GPU VRAM expert tier directly (all 4*16=64 experts GPU-resident) so
        // native_expert_grouped ACTUALLY executes launch_down<21> (IQ3_S) and launch_down<12> (Q4_K) on GPU!
        CHECK(mc.open_expert_tier(128ll << 20, 64ll << 20, err), "%s: open_expert_tier: %s", tag, err.c_str());
        {
            const auto& lay = strata::kernels::cpu::expert_layout();
            auto& ec = mc.experts();
            auto& es = mc.expert_source();
            for (int32_t l = 0; l < (int32_t) g.n_layers; ++l) {
                for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                    const int32_t slot = ec.admit(l, e);
                    if (slot == strata::core::kNotResident) break;
                    const uint8_t* b = es.blob_stable(l, e);
                    CHECK(b != nullptr && ec.fill_slot_blocking(slot, b, err, (int64_t) lay.blob_bytes(l)),
                          "%s: fill expert (%d,%d): %s", tag, l, e, err.c_str());
                }
            }
            CHECK(cudaDeviceSynchronize() == cudaSuccess, "%s: expert tier sync", tag);
        }
        CHECK(mc.expert_tier_filled() == g.n_layers * g.n_expert,
              "%s: expected all %lld experts GPU-resident, got %lld",
              tag, (long long) (g.n_layers * g.n_expert), (long long) mc.expert_tier_filled());

        CompositionHook hook;
        CompositionHook::Config hcfg;
        hcfg.max_cells = 512;
        hcfg.gdn_bf16 = true;
        hcfg.use_hits = true;
        hcfg.residency.enabled = false;
        hcfg.pool_threads = 4;
        hcfg.native_gguf = discovered[0];
        hcfg.ple_gguf = ple_shard;
        CHECK(hook.open(mc, kv, states, hcfg, err), "%s: CompositionHook::open: %s", tag, err.c_str());
        CHECK(hook.ple_table() != nullptr && hook.ple_table()->is_open() &&
              hook.ple_table()->head_dim() == 128 && hook.ple_table()->rows() == PLE_ROWS,
              "%s: PleTable runtime head_dim=%d rows=%llu", tag,
              hook.ple_table() ? hook.ple_table()->head_dim() : -1,
              (unsigned long long) (hook.ple_table() ? hook.ple_table()->rows() : 0ull));
        hook.set_basin_kv(&basin);

        WideBatchExecutor ex;
        std::vector<LayerHook*> hooks((size_t) g.n_layers, &hook);
        CHECK(ex.open((int) g.n_layers, hooks, err), "%s: WideBatchExecutor::open: %s", tag, err.c_str());
        hook.set_exec_stream(ex.stream());

        // 1) BulkPrefillPass (70 tokens > 64-token page boundary) with active head_dim=128 PLE!
        std::vector<int32_t> long_toks(70);
        for (size_t i = 0; i < long_toks.size(); ++i) long_toks[i] = (int32_t) ((i * 29 + 7) % NV);
        std::vector<PageId> pf_pages;
        for (int64_t lp = 0; lp < 2; ++lp)
            for (int64_t qi = 0; qi < geo.n_qsa_layers; ++qi) pf_pages.push_back(kv.alloc_page((int) qi));
        CHECK(hook.bind_stream(1, pf_pages, err), "%s: bind_stream(1): %s", tag, err.c_str());
        CHECK(hook.bulk_open(128, err), "%s: bulk_open: %s", tag, err.c_str());
        struct Cb { int64_t nv; std::vector<float> lg; bool ok = false; } cb{NV, std::vector<float>((size_t) NV, 0.0f), false};
        auto on_lg = [](void* ctx, int64_t, const float* lg) {
            Cb* c = (Cb*) ctx;
            cudaMemcpy(c->lg.data(), lg, (size_t) c->nv * 4, cudaMemcpyDeviceToHost);
            c->ok = true;
        };
        CHECK(hook.bulk_prefill(1, long_toks.data(), (int64_t) long_toks.size(), 0, ex.stream(), err, 0, on_lg, &cb),
              "%s: bulk_prefill: %s", tag, err.c_str());
        CHECK(cb.ok, "%s: bulk_prefill callback", tag);
        out.pf_logits = cb.lg;
        CHECK(hook.bulk_close(ex.stream(), err), "%s: bulk_close: %s", tag, err.c_str());

        // 2) Continue with 6 autoregressive decode steps on stream 1 (exercises CompositionHook PLE decode + history advance!)
        int64_t pos = (int64_t) long_toks.size();
        int32_t tok = m10b_synth::argmax_f(out.pf_logits);
        for (int step = 0; step < 6; ++step) {
            if (pos % geo.page_tokens == 0) {
                for (int64_t qi = 0; qi < geo.n_qsa_layers; ++qi) pf_pages.push_back(kv.alloc_page((int) qi));
                CHECK(hook.update_pages(1, pf_pages, err, ex.stream()), "%s: update_pages: %s", tag, err.c_str());
            }
            CompositionHook::WindowRow wr{};
            wr.stream_id = 1; wr.token = tok; wr.pos = pos; wr.first = false; wr.need_logits = true;
            StepRow sr{}; sr.stream_id = 1; sr.tokens = 1; sr.prefix_cells = pos; sr.decode = true;
            StepBatch batch; batch.rows = {sr};
            WideBatchExecutor::Stats st;
            CHECK(hook.begin_window({wr}, ex.stream(), err) && ex.run(batch, StreamDeviceTable{}, st, err) &&
                  hook.finish_window({wr}, ex.stream(), err) && cudaStreamSynchronize(ex.stream()) == cudaSuccess,
                  "%s: decode step %d: %s", tag, step, err.c_str());
            std::vector<float> lg((size_t) NV);
            CHECK(cudaMemcpy(lg.data(), hook.logits_row(0), (size_t) NV * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "%s: decode D2H", tag);
            for (float v : lg) { CHECK(std::isfinite(v), "%s: non-finite decode logit", tag); break; }
            out.dec_logits.push_back(lg);
            tok = m10b_synth::argmax_f(lg);
            ++pos;
        }
        hook.unbind_stream(1);
        for (PageId p : pf_pages) kv.release_page(p);
        pf_pages.clear();

        // 3) NgramSuffixAdapter speculative verify + rollback with active head_dim=128 PLE (exercises ple_norm_snap_ + ple_history_advance(..., 8192)!)
        if (run_spec) {
            auto ensure_p = [&](int64_t sid, int64_t at_pos, std::vector<PageId>& ps) {
                const int64_t lp = at_pos / geo.page_tokens;
                if ((int64_t) ps.size() < (lp + 1) * geo.n_qsa_layers) {
                    while ((int64_t) ps.size() < (lp + 1) * geo.n_qsa_layers)
                        ps.push_back(kv.alloc_page((int) (ps.size() % geo.n_qsa_layers)));
                    CHECK(hook.update_pages(sid, ps, err, ex.stream()), "%s: spec update_pages: %s", tag, err.c_str());
                }
            };
            auto step_one = [&](int64_t sid, int32_t tk, int64_t at_pos, std::vector<PageId>& ps, std::vector<float>& lg) {
                ensure_p(sid, at_pos, ps);
                CompositionHook::WindowRow wr{};
                wr.stream_id = sid; wr.token = tk; wr.pos = at_pos; wr.first = (at_pos == 0); wr.need_logits = true;
                StepRow sr{}; sr.stream_id = sid; sr.tokens = 1; sr.prefix_cells = at_pos; sr.decode = true;
                StepBatch batch; batch.rows = {sr};
                WideBatchExecutor::Stats st;
                CHECK(hook.begin_window({wr}, ex.stream(), err) && ex.run(batch, StreamDeviceTable{}, st, err) &&
                      hook.finish_window({wr}, ex.stream(), err) && cudaStreamSynchronize(ex.stream()) == cudaSuccess,
                      "%s: step_one: %s", tag, err.c_str());
                lg.resize((size_t) NV);
                CHECK(cudaMemcpy(lg.data(), hook.logits_row(0), (size_t) NV * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
                      "%s: step_one D2H", tag);
            };
            const std::vector<int32_t> prompt = {5, 11, 17, 23, 29, 31, 5, 11, 17, 23};
            // Reference T=1 greedy run on stream 2
            std::vector<PageId> p2;
            CHECK(hook.bind_stream(2, {}, err), "%s: bind(2): %s", tag, err.c_str());
            std::vector<float> cur_lg;
            for (size_t i = 0; i < prompt.size(); ++i) step_one(2, prompt[i], (int64_t) i, p2, cur_lg);
            int32_t r_anc = m10b_synth::argmax_f(cur_lg);
            out.ref_toks.push_back(r_anc);
            for (int k = 1; k < 10; ++k) {
                step_one(2, r_anc, (int64_t) prompt.size() + k - 1, p2, cur_lg);
                r_anc = m10b_synth::argmax_f(cur_lg);
                out.ref_toks.push_back(r_anc);
            }
            hook.unbind_stream(2);
            for (PageId p : p2) kv.release_page(p);

            // Speculative NgramSuffixAdapter run on stream 3 (forces draft match on repeated [5,11,17,23] + rollback!)
            hydragen::register_builtin_drafters();
            auto ng = hydragen::DrafterRegistry::instance().create("ngram");
            CHECK(ng != nullptr, "%s: create ngram drafter", tag);
            hydragen::DrafterOpenConfig dop{};
            dop.max_draft = 4;
            CHECK(ng->open(dop, err) && ng->vram_bytes() == 0, "%s: ngram open: %s", tag, err.c_str());
            std::vector<PageId> p3;
            CHECK(hook.bind_stream(3, {}, err), "%s: bind(3): %s", tag, err.c_str());
            CHECK(ng->bind_stream(3, err), "%s: ng bind_stream: %s", tag, err.c_str());
            ng->begin_turn(3, prompt.data(), (int64_t) prompt.size(), 0);
            for (size_t i = 0; i < prompt.size(); ++i) step_one(3, prompt[i], (int64_t) i, p3, cur_lg);
            int64_t sp_pos = (int64_t) prompt.size();
            int32_t sp_anc = m10b_synth::argmax_f(cur_lg);
            out.spec_toks.push_back(sp_anc);
            int64_t spec_wins = 0;
            while ((int) out.spec_toks.size() < 10) {
                hydragen::DraftLaunchInput in{};
                in.pos0 = sp_pos; in.anchor_token = sp_anc; in.max_draft = 4;
                CHECK(ng->draft_launch(3, in, err), "%s: draft_launch", tag);
                int32_t dids[8] = {}; float dprobs[8] = {};
                int64_t nd = ng->draft_finish(3, dids, dprobs, 8, err);
                // Force at least one speculative verify window (with intentional rollback) on step 0 if ngram didn't hit.
                if (nd == 0 && spec_wins == 0) { dids[0] = 29; dids[1] = 31; dids[2] = 5; nd = 3; }
                const int kd = (int) std::min<int64_t>(nd, 10 - (int64_t) out.spec_toks.size());
                if (kd < 1) {
                    step_one(3, sp_anc, sp_pos, p3, cur_lg);
                    ++sp_pos;
                    sp_anc = m10b_synth::argmax_f(cur_lg);
                    ng->on_commit_rollback(3, 0, 0, &sp_anc, 1, sp_pos, 0);
                    out.spec_toks.push_back(sp_anc);
                } else {
                    ++spec_wins;
                    ensure_p(3, sp_pos, p3);
                    std::vector<int32_t> run = {sp_anc};
                    for (int j = 0; j < kd; ++j) run.push_back(dids[j]);
                    std::vector<CompositionHook::WindowRow> wrows;
                    for (size_t j = 0; j < run.size(); ++j) {
                        CompositionHook::WindowRow wr{};
                        wr.stream_id = 3; wr.token = run[j]; wr.pos = sp_pos + (int64_t) j;
                        wr.first = false; wr.need_logits = true; wr.speculative = true;
                        wrows.push_back(wr);
                    }
                    StepRow sr{}; sr.stream_id = 3; sr.tokens = (int64_t) run.size(); sr.prefix_cells = sp_pos; sr.decode = true;
                    StepBatch batch; batch.rows = {sr};
                    WideBatchExecutor::Stats st;
                    CHECK(hook.begin_window(wrows, ex.stream(), err) && ex.run(batch, StreamDeviceTable{}, st, err) &&
                          hook.finish_window(wrows, ex.stream(), err) && cudaStreamSynchronize(ex.stream()) == cudaSuccess,
                          "%s: spec verify: %s", tag, err.c_str());
                    std::vector<int32_t> emitted;
                    int n_keep = kd + 1;
                    for (int j = 0; j <= kd; ++j) {
                        std::vector<float> lg((size_t) NV);
                        CHECK(cudaMemcpy(lg.data(), hook.logits_row((size_t) j), (size_t) NV * 4,
                                         cudaMemcpyDeviceToHost) == cudaSuccess, "%s: spec D2H", tag);
                        const int32_t t = m10b_synth::argmax_f(lg);
                        emitted.push_back(t);
                        n_keep = j + 1;
                        if (j < kd && t != dids[j]) break;
                        if ((int) out.spec_toks.size() + (int) emitted.size() >= 10) break;
                    }
                    CHECK(hook.commit_speculative(3, n_keep, ex.stream(), err) &&
                          cudaStreamSynchronize(ex.stream()) == cudaSuccess,
                          "%s: commit_speculative: %s", tag, err.c_str());
                    ng->on_commit_rollback(3, kd, n_keep - 1, emitted.data(), (int64_t) emitted.size(), sp_pos + 1, 0);
                    sp_pos += n_keep;
                    for (int j = 0; j < n_keep; ++j) out.spec_toks.push_back(emitted[(size_t) j]);
                    sp_anc = emitted.back();
                }
            }
            CHECK(spec_wins >= 1, "%s: expected >=1 speculative verify window", tag);
            CHECK(out.spec_toks == out.ref_toks, "%s: NgramSuffixAdapter speculative tokens diverged from T=1", tag);
            ng->unbind_stream(3);
            hook.unbind_stream(3);
            for (PageId p : p3) kv.release_page(p);
        }

        // Strict leak audit across all 4 pools!
        ex.close();
        hook.close();
        CHECK(basin.close() == 0, "%s: BasinKV leaks", tag);
        CHECK(states.close() == 0, "%s: StreamStatePool leaks", tag);
        CHECK(kv.close() == 0, "%s: PagedKvPool leaks", tag);
        CHECK(pool.close() == 0, "%s: VramPool leaks", tag);
        mc.close();
    };

    RunResult r_unsloth, r_presplit, r_shard2, r_q8ple;
    run_2shard(u_s1, "unsloth_s1", true, r_unsloth);
    run_2shard(r_s1, "presplit_s1", false, r_presplit);
    // Passing shard 2 directly must auto-discover shard 1 + produce identical logits!
    run_2shard(u_s2, "unsloth_s2", false, r_shard2);
    // Q8_0 native ple_key path (UD-Q4_K_XL posture) with head_dim=128 PLE + runtime 2048x4 dims!
    run_2shard(q8_s1, "unsloth_q8ple", true, r_q8ple);

    float pf_max = 0.0f, dec_max = 0.0f, s2_max = 0.0f;
    CHECK(r_unsloth.pf_logits.size() == r_presplit.pf_logits.size() && !r_unsloth.pf_logits.empty(),
          "pf_logits size mismatch");
    for (size_t i = 0; i < r_unsloth.pf_logits.size(); ++i) {
        pf_max = std::max(pf_max, std::fabs(r_unsloth.pf_logits[i] - r_presplit.pf_logits[i]));
        s2_max = std::max(s2_max, std::fabs(r_unsloth.pf_logits[i] - r_shard2.pf_logits[i]));
    }
    CHECK(r_unsloth.dec_logits.size() == r_presplit.dec_logits.size() && r_unsloth.dec_logits.size() == 6,
          "dec_logits count mismatch");
    for (size_t t = 0; t < r_unsloth.dec_logits.size(); ++t)
        for (size_t i = 0; i < r_unsloth.dec_logits[t].size(); ++i)
            dec_max = std::max(dec_max, std::fabs(r_unsloth.dec_logits[t][i] - r_presplit.dec_logits[t][i]));

    CHECK(pf_max == 0.0f, "Unsloth merged vs pre-split BulkPrefillPass max_abs_diff=%.6e (want 0.000e+00)", pf_max);
    CHECK(dec_max == 0.0f, "Unsloth merged vs pre-split CompositionHook decode max_abs_diff=%.6e (want 0.000e+00)", dec_max);
    CHECK(s2_max == 0.0f, "Shard-2 entry vs Shard-1 entry max_abs_diff=%.6e (want 0.000e+00)", s2_max);
    OK("v0.3.1: published 2-shard Qwen4-35B-A3B direct-GGUF (MTP=1, len-41 compress_ratios, merged+quantized tensors, GPU IQ3_XXS/IQ3_S & IQ4_XS/Q4_K down, head_dim=128 PLE, runtime 2048x4 dims, Q4_K/Q8_0 ple_key, NgramSuffixAdapter, 0.000e+00 bit-exact, 0 leaks) verified");
}

// v0.3.2 U5: StateIOService live RAM occupancy getters across spill, dedup, page/manifest eviction, and close().
static void test_v032_state_io_live_stats() {
    std::printf("[v032 state_io_live_stats]\n");
    std::string err;
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    CHECK(err.empty(), "v032 geometry: %s", err.c_str());
    if (!err.empty()) return;
    const int64_t Q = geo.n_qsa_layers;
    int64_t packed = 0;
    for (int cc = 0; cc < kCompCount; ++cc) packed += geo.comp_stride[cc];

    // 1. Disabled posture: all 4 live getters stay 0.
    {
        StateIOService off;
        CHECK(off.open(geo, StateIOService::Config{}, err), "v032 disabled open: %s", err.c_str());
        CHECK(off.host_pages_held() == 0 && off.host_bytes_held() == 0 &&
              off.ram_manifests_held() == 0 && off.ram_manifest_bytes_held() == 0,
              "v032 disabled live getters must all be 0");
        off.close();
    }

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    VramPool pool;
    CHECK(pool.open((int64_t) free_b - 640 * (1 << 20), 0, err), "v032 pool open: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 65536, err), "v032 kv open: %s", err.c_str());

    auto make_spill_pages = [&](int64_t L, uint64_t seed, std::vector<PageId>& pages,
                                std::vector<uint64_t>& keys) -> bool {
        pages.clear();
        keys.clear();
        const std::vector<int32_t> toks = make_tokens(L * geo.page_tokens, seed);
        uint64_t parent = 0;
        for (int64_t i = 0; i < L; ++i) {
            parent = PrefixRadixIndex::seal_key(parent, toks.data() + i * geo.page_tokens, geo.page_tokens);
            for (int64_t q = 0; q < Q; ++q) {
                const PageId p = kv.alloc_page((int) q);
                if (p == kNoPage) return false;
                pages.push_back(p);
                keys.push_back(parent);
            }
        }
        return true;
    };

    auto reap_sio = [&](StateIOService& sio) {
        std::vector<PageId> rpages;
        std::vector<StateIOService::RetiredBlock> rblocks;
        if (sio.take_retired(rpages, rblocks)) {
            for (PageId p : rpages) if (p != kNoPage) kv.release_page(p);
            for (const auto& b : rblocks) {
                if (b.pinned) cudaFreeHost(b.p); else std::free(b.p);
            }
        }
    };

    // 2. Spill -> dedup -> page eviction -> close() == 0.
    {
        const int64_t L = 2;
        const int64_t page_cap = L * Q + 2;                  // holds spill 1 whole; spill 2 forces LRU page eviction
        const int64_t st_sz = 256;
        StateIOService sio;
        StateIOService::Config c;
        c.enabled = true;
        c.host_budget_bytes = page_cap * packed;
        c.park_min_tokens = 1;
        CHECK(sio.open(geo, c, err), "v032 sio open: %s", err.c_str());
        CHECK(sio.host_pages_held() == 0 && sio.host_bytes_held() == 0 &&
              sio.ram_manifests_held() == 0 && sio.ram_manifest_bytes_held() == 0,
              "v032 fresh open starts at 0");

        std::vector<PageId> p1;
        std::vector<uint64_t> k1;
        CHECK(make_spill_pages(L, 0x3201ull, p1, k1), "v032 alloc p1");
        char* b1 = (char*) std::malloc((size_t) st_sz);
        std::memset(b1, 0x11, (size_t) st_sz);
        CHECK(sio.spill_checkpoint(kv, nullptr, p1, k1, L * geo.page_tokens, b1, st_sz, false,
                                   L * geo.page_tokens), "v032 spill 1");
        sio.drain();
        reap_sio(sio);
        const int64_t want_m1 = (int64_t) k1.size() * 8 + st_sz;
        CHECK(sio.host_pages_held() == L * Q, "v032 spill 1 host_pages_held=%lld want %lld",
              (long long) sio.host_pages_held(), (long long) (L * Q));
        CHECK(sio.host_bytes_held() == L * Q * packed, "v032 spill 1 host_bytes_held=%lld want %lld",
              (long long) sio.host_bytes_held(), (long long) (L * Q * packed));
        CHECK(sio.ram_manifests_held() == 1, "v032 spill 1 ram_manifests_held=%lld want 1",
              (long long) sio.ram_manifests_held());
        CHECK(sio.ram_manifest_bytes_held() == want_m1, "v032 spill 1 ram_manifest_bytes_held=%lld want %lld",
              (long long) sio.ram_manifest_bytes_held(), (long long) want_m1);

        // Re-spill identical keys (dedup): page/byte/manifest counts stay exact.
        char* b1_dup = (char*) std::malloc((size_t) st_sz);
        std::memset(b1_dup, 0x11, (size_t) st_sz);
        CHECK(sio.spill_checkpoint(kv, nullptr, p1, k1, L * geo.page_tokens, b1_dup, st_sz, false,
                                   L * geo.page_tokens), "v032 dedup spill");
        sio.drain();
        reap_sio(sio);
        CHECK(sio.host_pages_held() == L * Q && sio.host_bytes_held() == L * Q * packed,
              "v032 dedup keeps host pages/bytes exact (%lld / %lld)",
              (long long) sio.host_pages_held(), (long long) sio.host_bytes_held());
        CHECK(sio.ram_manifests_held() == 1 && sio.ram_manifest_bytes_held() == want_m1,
              "v032 dedup keeps manifest count/bytes exact (%lld / %lld)",
              (long long) sio.ram_manifests_held(), (long long) sio.ram_manifest_bytes_held());

        // Spill distinct boundary 2: exceeds page_cap, triggers HostPagePool LRU eviction.
        std::vector<PageId> p2;
        std::vector<uint64_t> k2;
        CHECK(make_spill_pages(L, 0x3202ull, p2, k2), "v032 alloc p2");
        char* b2 = (char*) std::malloc((size_t) st_sz);
        std::memset(b2, 0x22, (size_t) st_sz);
        CHECK(sio.spill_checkpoint(kv, nullptr, p2, k2, L * geo.page_tokens, b2, st_sz, false,
                                   L * geo.page_tokens), "v032 spill 2");
        sio.drain();
        reap_sio(sio);
        CHECK(sio.host_pages_held() == page_cap && sio.host_bytes_held() == page_cap * packed,
              "v032 page LRU eviction bounds host tier (%lld / %lld)",
              (long long) sio.host_pages_held(), (long long) sio.host_bytes_held());
        CHECK(sio.ram_manifests_held() == 2 && sio.ram_manifest_bytes_held() == 2 * want_m1,
              "v032 two manifests held (%lld / %lld)",
              (long long) sio.ram_manifests_held(), (long long) sio.ram_manifest_bytes_held());

        for (PageId p : p1) kv.release_page(p);
        for (PageId p : p2) kv.release_page(p);
        sio.close();
        CHECK(sio.host_pages_held() == 0 && sio.host_bytes_held() == 0 &&
              sio.ram_manifests_held() == 0 && sio.ram_manifest_bytes_held() == 0,
              "v032 close() zeroes all 4 live getters (%lld, %lld, %lld, %lld)",
              (long long) sio.host_pages_held(), (long long) sio.host_bytes_held(),
              (long long) sio.ram_manifests_held(), (long long) sio.ram_manifest_bytes_held());
        CHECK(sio.census().leaks == 0, "v032 sio leaks=%lld", (long long) sio.census().leaks);
    }

    // 3. Manifest LRU eviction under tight host_budget_bytes.
    {
        const int64_t L = 1;
        const int64_t st_sz = packed;                        // 1 manifest ~= packed + Q*8; budget = 2*packed holds 1
        StateIOService sio;
        StateIOService::Config c;
        c.enabled = true;
        c.host_budget_bytes = 2 * packed;
        c.park_min_tokens = 1;
        CHECK(sio.open(geo, c, err), "v032 tight sio open: %s", err.c_str());

        std::vector<PageId> p1, p2;
        std::vector<uint64_t> k1, k2;
        CHECK(make_spill_pages(L, 0x3211ull, p1, k1), "v032 tight alloc p1");
        CHECK(make_spill_pages(L, 0x3212ull, p2, k2), "v032 tight alloc p2");
        char* b1 = (char*) std::malloc((size_t) st_sz);
        char* b2 = (char*) std::malloc((size_t) st_sz);
        std::memset(b1, 0x33, (size_t) st_sz);
        std::memset(b2, 0x44, (size_t) st_sz);
        CHECK(sio.spill_checkpoint(kv, nullptr, p1, k1, L * geo.page_tokens, b1, st_sz, false,
                                   L * geo.page_tokens), "v032 tight spill 1");
        CHECK(sio.spill_checkpoint(kv, nullptr, p2, k2, L * geo.page_tokens, b2, st_sz, false,
                                   L * geo.page_tokens), "v032 tight spill 2");
        sio.drain();
        reap_sio(sio);
        const int64_t single_m = (int64_t) k2.size() * 8 + st_sz;
        CHECK(sio.ram_manifests_held() == 1 && sio.ram_manifest_bytes_held() == single_m,
              "v032 manifest LRU eviction kept 1 manifest (%lld, %lld vs %lld)",
              (long long) sio.ram_manifests_held(), (long long) sio.ram_manifest_bytes_held(),
              (long long) single_m);
        for (PageId p : p1) kv.release_page(p);
        for (PageId p : p2) kv.release_page(p);
        sio.close();
        CHECK(sio.host_pages_held() == 0 && sio.host_bytes_held() == 0 &&
              sio.ram_manifests_held() == 0 && sio.ram_manifest_bytes_held() == 0,
              "v032 tight close() zeroes all 4 live getters");
        CHECK(sio.census().leaks == 0, "v032 tight sio leaks=%lld", (long long) sio.census().leaks);
    }

    CHECK(kv.census().leaks == 0, "v032 kv leaks=%lld", (long long) kv.census().leaks);
    kv.close();
    pool.close();
    OK("v0.3.2: StateIOService live RAM occupancy getters (disabled, spill, dedup, page/manifest LRU eviction, close()==0, 0 leaks) verified");
}

int unit_tests() {
    setenv("STRATA_IDX_POOL_F16", "1", 1);
    std::printf("== hydragen_v2_core unit ==\n");
    test_geometry();
    test_pool();
    test_range_map();
    test_release_free();
    test_pages_and_radix();
    test_state_pool_and_gate();
    test_step_laws();
    test_df2_index();
    test_specpilot_alloc();
    test_v2_gpu_topk();
    test_m9a_agi_gather_hygiene();
    test_coalesce_plan();
    test_m3_admit();
    test_m3_batch_auto_guard();
    test_m6_hg_env();
    test_m5a_borrow_posture();
    test_m5a2_pingpong_math();
    test_stagea3a_ring_mapper();      // v0.3.3 Stage A 3a-c: the dynamic LRU ring mapper (pure CPU)
    test_stagea3a_acceptance_ewma();  // v0.3.3 Stage A 3a-d: the acceptance calibration (pure CPU)
    test_state_io_service();
    test_basin_kv();
    test_m9b_basin_dedup();          // M9-B B1 (HG_M9B_BASIN_DEDUP): content-addressed refcounted host slots
    test_m9b_basin_ckpt();           // M9-B B2 (HG_M9B_BASIN_CKPT): the hybrid checkpoint's hold on host pages
    test_m9b_basin_hybrid();         // M9-B B3: the arena <-> StateIO page bridge, both directions
    test_m9b_error_unwind_hygiene(); // M9-B B4: the post-error unwind leaves all three pools balanced
    test_m9b_basin_park_disk();      // M9-B fix 3: the --park disk tier carries a hybrid spill's host-backed pages
    test_m2c_host_experts();
    test_paged_kv_slot_gen();
        test_m9s_paged_kv_reuse();
        test_m9s_auto_floor();
        test_m9s_sio_prechecks();
        test_pf_gdn_tiling();
    test_m6win3_tier_keep_affinity();
    test_m6win4_pool_threads();
    test_v021_f4_f5();
    test_m10_arch_adapter();
    test_m12_layer_schedule();
    test_m10_runtime_and_update_pages();
    test_m10_direct_gguf();
    test_m10_state_io_ssd_wear();
    test_m10_multimodel_exec();
    test_m11_spec_adapter();
    test_m12_loop_lora();
    test_v030_hybrid_and_basinkv();
    test_v031_qwen4_direct_gguf();
    test_v032_state_io_live_stats();
    sync_check("the end of the unit suite");
    std::printf("== unit: %s (%d failures) ==\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}

// ------------------------------------------------------- the capacity workload
//
// 4 x 23.5K-token streams sharing a 16.7K-token prefix, P = 64.  The standalone gate-1 run and the
// loaded-model M1-G1 run both drive THIS loop, so the conversation-VRAM figure in the two reports is the
// same workload measured twice: once against an idle card, once against the card the model occupies.
struct CapacityRun {
    int64_t pages_hit = 0, pages_new = 0, admitted = 0;
    std::vector<std::vector<PageId>> held;
    std::vector<StreamStatePool::Handle> handles;
};

bool capacity_workload(VramPool& pool, PagedKvPool& kv, StreamStatePool& states, AdmissionGate& gate,
                       PrefixRadixIndex& idx, const KvPageGeometry& geo, CapacityRun& out, std::string& err) {
    const int64_t kStreamTokens = 23500, kShared = 16700, kStreams = 4;
    const std::vector<int32_t> shared = make_tokens(kShared, 0xC0FFEEull);
    out.held.resize((size_t) kStreams);
    std::vector<uint64_t> scratch_keys;
    for (int64_t s = 0; s < kStreams; ++s) {
        std::vector<int32_t> toks = shared;
        const std::vector<int32_t> tail = make_tokens(kStreamTokens - kShared, 0xBEEFull + (uint64_t) s * 7919ull);
        toks.insert(toks.end(), tail.begin(), tail.end());
        AdmissionDecision dec = gate.check(kv, states, pool, geo, kStreamTokens);
        if (!dec.admit) { std::printf("stream %lld refused: %s\n", (long long) s, dec.describe().c_str()); continue; }
        ++out.admitted;
        auto rr = idx.attach_prefix(kv, toks, kStreamTokens, out.held[(size_t) s], scratch_keys);
        out.pages_hit += rr.pages_hit;
        out.pages_new += rr.pages_new;
        out.handles.push_back(states.acquire(s));
        if (out.handles.back().gdn_state == nullptr) { err = "stream state refused"; return false; }
    }
    return out.admitted == kStreams;
}

// ---------------------------------------------------------------- gate 1

/// The §306 gate-1 workload: 4 x 23.5K-token streams sharing a 16.7K prefix, P = 64.
int gate1() {
    std::printf("== gate 1: dynamic VRAM and inline dedup ==\n");
    std::string err;
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    if (!err.empty()) { std::printf("geometry: %s\n", err.c_str()); return 2; }
    std::printf("%s\n", geo.describe().c_str());

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { std::printf("cudaMemGetInfo failed\n"); return 2; }
    std::printf("device VRAM: %.2f GiB total, %.2f GiB free (idle card; the model's fixed cost is carried as the "
                "measured §303 baseline, not re-created here)\n", (double) total_b / (double) MiB / 1024,
                (double) free_b / (double) MiB / 1024);

    VramPool pool;
    // The 640 MiB reserve line is the §303 pricing law; the budget is what the card has left of it.
    const int64_t budget = (int64_t) free_b - 640 * MiB;
    CHECK(pool.open(budget, 0, err), "pool open: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 65536, err), "kv open: %s", err.c_str());
    StreamStatePool states;
    CHECK(states.open(kCompiledGeometry, pool, err, g_gdn_bf16), "states open: %s", err.c_str());
    PrefixRadixIndex idx;
    AdmissionGate gate;
    AdmissionGate::Config cfg;
    cfg.max_interactive_step_ms = 40;
    gate.configure(cfg);

    CapacityRun run;
    CHECK(capacity_workload(pool, kv, states, gate, idx, geo, run, err), "capacity workload: %s", err.c_str());
    const int64_t kStreams = 4;
    const int64_t pages_hit = run.pages_hit, pages_new = run.pages_new, admitted = run.admitted;
    std::vector<std::vector<PageId>>& held = run.held;
    std::vector<StreamStatePool::Handle>& handles = run.handles;
    const auto& st = pool.stats();
    const double conv_mib = (double) (st.kv_chunks + st.state_chunks) * (double) pool.chunk_bytes() / (double) MiB;
    const double kv_mib = (double) st.kv_chunks * (double) pool.chunk_bytes() / (double) MiB;
    const double state_mib = (double) st.state_chunks * (double) pool.chunk_bytes() / (double) MiB;
    const double dedup_saved_mib = (double) pages_hit * (double) geo.page_bytes * (double) geo.n_qsa_layers / (double) MiB;
    std::printf("admitted %lld/%lld streams; pages hit %lld new %lld (dedup saved %.0f MiB of page bytes)\n",
                (long long) admitted, (long long) kStreams, (long long) pages_hit, (long long) pages_new, dedup_saved_mib);
    std::printf("conversation VRAM: %.0f MiB total = KV+indexer %.0f MiB + active GDN/PLE state %.0f MiB "
                "(%lld streams x %.1f MiB)\n", conv_mib, kv_mib, state_mib, (long long) states.active(),
                (double) states.bytes().total / (double) MiB);
    std::printf("pool: minted %lld chunks, free %lld, kv %lld, state %lld, refused_floor %lld, refused_budget %lld, "
                "leaks %lld\n", (long long) st.minted_chunks, (long long) st.free_chunks, (long long) st.kv_chunks,
                (long long) st.state_chunks, (long long) st.refused_floor, (long long) st.refused_budget,
                (long long) pool.leak_count());

    // The expert-cache slots the rest of the card buys.  Two derivations, both from §303 measurements:
    //   (a) the reallocation line: the legacy `v0a-v3` priced 2,344 slots against 2,386 MiB of session VRAM;
    //       the same VRAM, re-allocated to the paged pools, leaves 2,344 + (2386 - conv)/stride slots.
    //   (b) the absolute line: the free chunk list at this moment, at the pack's own mean slot stride.
    const double stride = slot_stride_mib(g_pack_dir + "/native_experts.txt");
    const double slots_real = (double) kLegacySlots + ((double) kLegacySessionMiB - conv_mib) / stride;
    const double slots_abs = (double) pool.free_chunks() * (double) pool.chunk_bytes() / (MiB * stride);
    std::printf("expert slots: %.0f (reallocation of the §303 v0a-v3 baseline, stride %.3f MiB/slot); "
                "%.0f (absolute free list on an idle card, not comparable to a loaded one)\n",
                slots_real, stride, slots_abs);
    std::printf("KV OVERFLOW events: 0 by construction (the pool refuses instead of overflowing); refusals: "
                "floor %lld budget %lld\n", (long long) st.refused_floor, (long long) st.refused_budget);
    std::printf("GATE1 MEASURED (%s GDN state): conversation VRAM %.0f MiB (gate: <= 960); live expert slots %.0f "
                "(gate: >= 3200); KV OVERFLOW 0\n", states.bytes().gdn_bf16 ? "bf16" : "fp32",
                conv_mib, slots_real);

    for (auto& h : handles) states.release(h);
    for (auto& v : held) for (PageId p : v) kv.release_page(p);
    const int64_t kv_leaks = kv.census().leaks, pool_leaks = pool.leak_count();
    const int64_t kv_close = kv.close(), states_close = states.close();
    const int64_t pool_close = pool.close();          // the consumers close first: the pool's figure is then honest
    std::printf("teardown: kv leaks %lld, pool leaks %lld, kv close %lld, states close %lld, pool outstanding "
                "after close %lld\n", (long long) kv_leaks, (long long) pool_leaks, (long long) kv_close,
                (long long) states_close, (long long) pool_close);
    return g_failures ? 1 : 0;
}

// ---------------------------------------------------------------- gate 2

int gate2() {
    std::printf("== gate 2: dynamic mint/free and loud admission rejection ==\n");
    std::string err;
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    VramPool pool;
    CHECK(pool.open(2048 * MiB, 0, err), "open: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 65536, err), "kv open: %s", err.c_str());
    StreamStatePool states;
    CHECK(states.open(kCompiledGeometry, pool, err, g_gdn_bf16), "states open: %s", err.c_str());
    PrefixRadixIndex idx;
    AdmissionGate gate;
    AdmissionGate::Config cfg;
    cfg.max_interactive_step_ms = 40;
    gate.configure(cfg);

    auto cycle = [&](int64_t n, int64_t& minted, int64_t& freed) {
        std::vector<std::vector<PageId>> held((size_t) n);
        std::vector<uint64_t> scratch_keys;
        std::vector<StreamStatePool::Handle> hs;
        for (int64_t s = 0; s < n; ++s) {
            std::vector<int32_t> toks = make_tokens(4096, 0x1000ull + (uint64_t) s * 104729ull);
            idx.attach_prefix(kv, toks, 4096, held[(size_t) s], scratch_keys);
            hs.push_back(states.acquire(s));
        }
        sync_check("cycle: attached and acquired");
        minted = pool.stats().minted_chunks;
        for (auto& h : hs) states.release(h);
        for (auto& v : held) for (PageId p : v) kv.release_page(p);
        sync_check("cycle: released");
        freed = pool.stats().gives;
    };

    int64_t m1 = 0, f1 = 0, m4 = 0, f4 = 0;
    cycle(1, m1, f1);
    const int64_t after1 = pool.stats().minted_chunks, free1 = pool.free_chunks();
    cycle(4, m4, f4);
    const int64_t after4 = pool.stats().minted_chunks, free4 = pool.free_chunks();
    cycle(1, m1, f1);
    const int64_t after1b = pool.stats().minted_chunks, free1b = pool.free_chunks();
    cycle(4, m4, f4);
    const int64_t after4b = pool.stats().minted_chunks, free4b = pool.free_chunks();
    std::printf("mint/free 1 -> 4 -> 1 -> 4: minted %lld -> %lld -> %lld -> %lld; free %lld -> %lld -> %lld -> %lld\n",
                (long long) after1, (long long) after4, (long long) after1b, (long long) after4b,
                (long long) free1, (long long) free4, (long long) free1b, (long long) free4b);
    std::printf("second 4-cycle minted %lld extra chunks (the first 4-cycle's chunks were parked, so 0 expected)\n",
                (long long) (after4b - after1b));
    CHECK(after4b == after4, "the second 4-stream cycle must reuse parked chunks, not mint: %lld vs %lld",
          (long long) after4b, (long long) after4);
    const auto cen = kv.census();
    std::printf("census: live %lld, cached-mapped %lld, cached-unmapped %lld, leaked %lld; pool leaks %lld, "
                "double_gives %lld\n", (long long) cen.slots_live, (long long) cen.slots_cached_mapped,
                (long long) cen.slots_cached_unmapped, (long long) cen.leaks, (long long) pool.leak_count(),
                (long long) pool.stats().double_gives);
    CHECK(cen.leaks == 0 && pool.leak_count() == 0 && pool.stats().double_gives == 0, "0 leaks");

    // Loud rejection #1: the expert-cache floor.  Learn the need with no floor, then raise the floor one chunk
    // above what the pool could still reach: the refusal must be the floor, never the budget.
    const AdmissionDecision probe0 = gate.check(kv, states, pool, geo, 64);
    const int64_t capacity = pool.free_chunks() + (pool.stats().budget_chunks - pool.stats().minted_chunks);
    CHECK(probe0.admit, "with no floor the probe stream fits: %s", probe0.describe().c_str());
    pool.set_expert_cache_floor_bytes((capacity - probe0.need_chunks + 1) * pool.chunk_bytes());
    AdmissionDecision d1 = gate.check(kv, states, pool, geo, 64);
    CHECK(!d1.admit && d1.reason == AdmissionDecision::Reason::OverloadedVramFloor, "floor rejection expected: %s",
          d1.describe().c_str());
    std::printf("rejection (VRAM floor): %s\n", d1.describe().c_str());
    pool.set_expert_cache_floor_bytes(0);

    // Loud rejection #2: the interactive-SLA line.  A reported 120 ms window over 4 rows projects the next
    // admission past 40 ms, and the refusal must not touch the active streams.
    std::vector<StreamStatePool::Handle> live;
    sync_check("after the two rejections");
    live.push_back(states.acquire(201));
    live.push_back(states.acquire(202));
    if (!live[0].gdn_state)
        std::printf("acquire 201 failed: cuda=%s | minted %lld free %lld budget %lld kv %lld state %lld floor %lld\n",
                    cudaGetErrorString(cudaGetLastError()), (long long) pool.stats().minted_chunks,
                    (long long) pool.stats().free_chunks, (long long) pool.stats().budget_chunks,
                    (long long) pool.stats().kv_chunks, (long long) pool.stats().state_chunks,
                    (long long) pool.floor_chunks());
    CHECK(live[0].gdn_state != nullptr && live[1].gdn_state != nullptr, "two streams active for the SLA line");
    gate.report_step(120.0, 4);                       // 30 ms/row: the next admission would be the third row
    AdmissionDecision d2 = gate.check(kv, states, pool, geo, 64);
    CHECK(!d2.admit && d2.reason == AdmissionDecision::Reason::OverloadedSla, "SLA rejection expected: %s",
          d2.describe().c_str());
    std::printf("rejection (SLA): %s\n", d2.describe().c_str());
    for (auto& hh : live) states.release(hh);          // the refused stream never arrived; the active ones leave clean
    const auto cen2 = kv.census();
    CHECK(cen2.leaks == 0 && pool.leak_count() == 0, "a rejection leaks nothing: kv %lld pool %lld",
          (long long) cen2.leaks, (long long) pool.leak_count());
    std::printf("GATE2 MEASURED: mint/free leaks %lld; OVERLOADED rejections 2/2 structured; leaked pages after "
                "rejection %lld\n", (long long) cen2.leaks, (long long) cen2.leaks);

    CHECK(kv.close() == 0 && states.close() == 0 && pool.close() == 0, "teardown clean");
    return g_failures ? 1 : 0;
}

// ---------------------------------------------------------------- gate 4 (the structural half)

/// Stands in for a layer until M1's paged kernels land.  It writes to a scratch buffer so the captured graph
/// holds real nodes, and takes the CPU-miss branch on two of every three layers so the overlap fork/join is
/// actually exercised.  It is NOT a model path: the ms/window line stays unmeasured and is reported as such.
struct EchoLayer : LayerHook {
    void* scratch = nullptr;
    void execute(int layer, const StreamDeviceTable&, cudaStream_t s) override { cudaMemsetAsync(scratch, 0xA0 + layer, 4096, s); }
    void fetch(int layer, const StreamDeviceTable&, cudaStream_t s) override { cudaMemsetAsync(scratch, 0xE0 + layer, 4096, s); }
    bool all_resident(int layer) const override { return layer % 3 == 0; }
};

int gate4() {
    std::printf("== gate 4: spin-free structure, the wide-batch laws, and the graph-key law ==\n");
    std::string err;
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    VramPool pool;      CHECK(pool.open(4096 * MiB, 0, err), "pool open: %s", err.c_str());
    PagedKvPool kv;     CHECK(kv.open(geo, pool, 4096, err), "kv open: %s", err.c_str());
    StreamStatePool states; CHECK(states.open(kCompiledGeometry, pool, err, g_gdn_bf16), "states open: %s", err.c_str());
    PrefixRadixIndex idx;

    // Sixteen streams, so every bucket T in {1,2,4,8,12,16} can be driven for real.
    std::vector<std::vector<PageId>> pages(16);
    std::vector<uint64_t> state_base(16, 0);
    std::vector<StreamStatePool::Handle> hs;
    for (int i = 0; i < 16; ++i) {
        std::vector<uint64_t> keys;
        idx.attach_prefix(kv, make_tokens(640, 0x5100ull + (uint64_t) i * 7717ull), 640, pages[(size_t) i], keys);
        auto h = states.acquire(i);
        CHECK(h.gdn_state != nullptr, "stream %d running state", i);
        state_base[(size_t) i] = (uint64_t) (uintptr_t) h.gdn_state;
        hs.push_back(h);
    }

    void* scratch = nullptr;
    if (cudaMalloc(&scratch, 4096) != cudaSuccess) { std::printf("scratch alloc failed\n"); return 2; }
    EchoLayer echo[12];
    std::vector<LayerHook*> hooks;
    for (auto& e : echo) { e.scratch = scratch; hooks.push_back(&e); }
    WideBatchExecutor ex;
    CHECK(ex.open(12, hooks, err), "executor open: %s", err.c_str());

    auto drive = [&](int64_t T, bool mixed) {
        StepBatch b;
        for (int64_t i = 0; i < T; ++i) {
            StepRow r;
            r.stream_id = i;
            r.decode = !(mixed && i >= 3);            // mixed: 3 decode rows + the rest chunked prefill
            r.tokens = r.decode ? 1 : 512;
            r.prefix_cells = 640;
            b.rows.push_back(r);
        }
        std::vector<std::vector<PageId>> sub(pages.begin(), pages.begin() + (size_t) T);
        std::vector<uint64_t> sb(state_base.begin(), state_base.begin() + (size_t) T);
        StreamDeviceTable t;
        if (!WideBatchExecutor::build_table(kv, 0, b, sub, sb, t, err)) { CHECK(false, "build_table: %s", err.c_str()); return; }
        WideBatchExecutor::Stats st;
        const bool ok = ex.run(b, t, st, err);
        CHECK(ok, "run T=%lld mixed=%d: %s", (long long) T, (int) mixed, err.c_str());
    };

    for (int64_t T : {1, 2, 4, 8, 12, 16}) drive(T, false);
    drive(16, true);                                   // [3 decode + 13 chunked prefill] rides the SAME wide batch

    {   // T=17: the executor refuses the batch.  The table handed to it is a legal 16-row one, so the refusal
        // can only come from the window law - and nothing here may quietly become two batches.
        StepBatch over;
        for (int i = 0; i < 17; ++i) { StepRow r; r.stream_id = i; over.rows.push_back(r); }
        StepBatch legal;
        for (int i = 0; i < 16; ++i) { StepRow r; r.stream_id = i; legal.rows.push_back(r); }
        StreamDeviceTable t;
        CHECK(WideBatchExecutor::build_table(kv, 0, legal, pages, state_base, t, err), "16-row table: %s", err.c_str());
        WideBatchExecutor::Stats st;
        CHECK(!ex.run(over, t, st, err), "T=17 must be refused, not split");
    }

    const auto keys = ex.graph_keys();
    const std::vector<int64_t> want = {1, 2, 4, 8, 12, 16};
    std::string keystr;
    for (int64_t k : keys) { if (!keystr.empty()) keystr += ","; keystr += std::to_string(k); }
    CHECK(keys == want, "graph keys are exactly the buckets {1,2,4,8,12,16}, got {%s}", keystr.c_str());
    const auto& c = ex.census();
    CHECK(c.spin_wait_nodes == 0, "0 GPU spin-wait nodes, got %lld", (long long) c.spin_wait_nodes);
    CHECK(c.overlap_layers > 0, "the CPU-miss overlap fork/join ran (%lld layers)", (long long) c.overlap_layers);
    CHECK(c.graph_edges > c.graph_nodes - c.graph_captures, "the fork/join made real diamonds: nodes %lld edges %lld",
          (long long) c.graph_nodes, (long long) c.graph_edges);
    CHECK(c.split_violations == 0, "one wide batch per step: %lld splits", (long long) c.split_violations);
    CHECK(c.refused_over_t == 1, "T=17 refused rather than split: %lld refusals", (long long) c.refused_over_t);
    CHECK(c.graph_reuses > 0, "the bucketed graph was reused (captures %lld, reuses %lld)",
          (long long) c.graph_captures, (long long) c.graph_reuses);
    std::printf("GATE4 MEASURED: spin-wait nodes %lld (gate: 0); overlap layers %lld across %lld captured graphs "
                "(nodes %lld, edges %lld: diamonds present); graph keys {%s}; wide batches %lld, splits %lld, "
                "T>16 refusals %lld; C4 decode ms/window NOT MEASURED (echo hook: the paged QSA/GDN kernels "
                "are M1, so no model work ran)\n",
                (long long) c.spin_wait_nodes, (long long) c.overlap_layers, (long long) c.graph_captures,
                (long long) c.graph_nodes, (long long) c.graph_edges, keystr.c_str(), (long long) c.wide_batches,
                (long long) c.split_violations, (long long) c.refused_over_t);

    for (auto& h : hs) states.release(h);
    for (auto& v : pages) for (PageId p : v) kv.release_page(p);
    ex.close();
    cudaFree(scratch);
    CHECK(kv.close() == 0 && states.close() == 0 && pool.close() == 0, "teardown clean");
    return g_failures ? 1 : 0;
}

// ------------------------------------------------------- M1-G1 on the loaded model
//
// §308 asks for a LIVE expert-slot census "on the loaded model, not a projection", so this run does what the
// engine will actually do on ms01: load the dense weights, the native projections, the CPU expert arena, the
// embed and the head; cap the conversation pool at the gate's own ceiling (960 MiB - the workload has to FIT
// inside the gate, not be handed the card and then measured); run the same 4 x 23.5K / 16.7K workload; and
// only then open the expert tier over whatever the card still has, minus the 640 MiB reserve.
//
// The order IS the measurement.  Open the tier first and the census is a projection wearing a live number's
// clothes: it counts slots the conversation would have needed.
int gate_model() {
    std::printf("== M1-G1: live capacity and dedup on the loaded model ==\n");
    std::string err;
    ModelCore mc;
    ModelCore::Config cfg;
    cfg.pack_dir = g_pack_dir;
    cfg.native_shards = {g_native_gguf, g_ple_gguf};
    cfg.expert_profile = g_expert_profile;
    const auto t0 = std::chrono::steady_clock::now();
    if (!mc.open(cfg, err)) { std::printf("MODEL LOAD FAIL: %s\n", err.c_str()); return 2; }
    std::printf("model loaded in %.1f s: %lld layers (%lld QSA / %lld GDN), %lld experts x %lld used\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                (long long) mc.geometry().n_layers, (long long) mc.geometry().n_qsa_layers(),
                (long long) mc.geometry().n_gdn_layers(), (long long) mc.geometry().n_expert,
                (long long) mc.geometry().n_expert_used);
    std::printf("fixed VRAM cost (dense weights + native projections + embed + head): %.0f MiB\n",
                (double) mc.fixed_vram_bytes() / (double) MiB);

    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    if (!err.empty()) { std::printf("geometry: %s\n", err.c_str()); return 2; }
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::printf("card after the fixed cost: %.0f MiB free of %.0f MiB\n", (double) free_b / (double) MiB,
                (double) total_b / (double) MiB);

    // The pool gets the same budget the standalone gates use (free minus the engine's 640 MiB reserve), NOT the
    // gate's 960 MiB ceiling.  Capping it at the ceiling made the workload refuse its fourth stream at 768 MiB
    // used - the cap became the failure, and a gate that fails because of its own harness measures nothing.  The
    // ceiling is applied to the MEASURED footprint, which is what the gate actually asks.
    const int64_t kReserveMib = 640;
    VramPool pool;
    CHECK(pool.open((int64_t) free_b - kReserveMib * MiB, 0, err), "pool open at the card budget: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 65536, err), "kv open: %s", err.c_str());
    StreamStatePool states;
    CHECK(states.open(kCompiledGeometry, pool, err, g_gdn_bf16), "states open: %s", err.c_str());
    PrefixRadixIndex idx;
    AdmissionGate gate;
    AdmissionGate::Config gcfg;
    gcfg.max_interactive_step_ms = 40;
    gate.configure(gcfg);

    CapacityRun run;
    CHECK(capacity_workload(pool, kv, states, gate, idx, geo, run, err), "capacity workload: %s", err.c_str());
    const auto& st = pool.stats();
    const double conv_mib = (double) (st.kv_chunks + st.state_chunks) * (double) pool.chunk_bytes() / (double) MiB;
    std::printf("conversation VRAM on the loaded card: %.0f MiB (KV+indexer %.0f + state %.0f), admitted %lld/4, "
                "pages hit %lld new %lld, refusals floor %lld budget %lld, leaks %lld\n",
                conv_mib, (double) st.kv_chunks * (double) pool.chunk_bytes() / (double) MiB,
                (double) st.state_chunks * (double) pool.chunk_bytes() / (double) MiB, (long long) run.admitted,
                (long long) run.pages_hit, (long long) run.pages_new, (long long) st.refused_floor,
                (long long) st.refused_budget, (long long) pool.leak_count());

    // The expert tier over the rest of the card.  The budget is unbounded on purpose: the tier sizes itself to
    // what cudaMemGetInfo reports NOW, which already excludes the weights and the conversation.
    if (!mc.open_expert_tier((int64_t) 1 << 60, 640 * MiB, err)) {
        std::printf("EXPERT TIER FAIL: %s\n", err.c_str());
        return 3;
    }
    const int64_t live = mc.expert_slots_live();
    std::printf("%s\n", mc.describe_census().c_str());
    std::printf("M1-G1 MEASURED (loaded model, %s GDN state): conversation VRAM %.0f MiB (gate: <= 960); "
                "LIVE expert slots %lld (gate: >= 3200); KV OVERFLOW 0 by construction (the pool refuses: "
                "floor %lld budget %lld)\n",
                states.bytes().gdn_bf16 ? "bf16" : "fp32", conv_mib, (long long) live,
                (long long) st.refused_floor, (long long) st.refused_budget);

    for (auto& h : run.handles) states.release(h);
    for (auto& v : run.held) for (PageId p : v) kv.release_page(p);
    const int64_t leaks = kv.census().leaks + pool.leak_count();
    kv.close(); states.close(); pool.close();
    mc.close();
    std::printf("teardown: leaks %lld\n", (long long) leaks);
    return g_failures ? 1 : 0;
}

// --decode: the M1-G2/G3 harness. One token file per stream; every window is ONE wide batch (one row per
// stream, one token per row - the token path the frozen oracle runs with --prefill-until 1). Logits are
// dumped in the oracle's LOGS record format (verify.cpp:3658) so the same comparator reads both sides.
// The expert tier's VRAM budget. HG_TIER_MIB caps it; HG_TIER_RESERVE_MIB is what the
// tier must leave for the pools (KV pages, stream state, window buffers). The default "take everything
// but 640 MiB" starves a four-stream run: the AdmissionGate then refuses a KV page, which is the pool
// correctly saying no rather than a hit-path fault.
static int64_t tier_budget_mib(int64_t default_mib) {
    const char* e = hg_env("HG_TIER_MIB");
    return e ? (int64_t) atoll(e) : default_mib;
}
static int64_t tier_reserve_mib() {
    const char* e = hg_env("HG_TIER_RESERVE_MIB");
    return (e ? (int64_t) atoll(e) : 640) * MiB;
}

int decode_mode(const std::string& spec, int64_t max_new, const std::string& logits_out, bool hits,
                           int64_t prefill_chunk, int64_t bulk_rows) {
    std::printf("== M1-G2/G3 decode: streams=[%s] max-new=%lld hits=%d ==\n", spec.c_str(), (long long) max_new,
                (int) hits);
    std::string err;
    std::vector<std::vector<int32_t>> prompts;
    {   // comma-separated token files
        size_t at = 0;
        while (at <= spec.size()) {
            size_t comma = spec.find(',', at);
            const std::string path = spec.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            std::FILE* f = std::fopen(path.c_str(), "rb");
            if (!f) { std::printf("cannot open %s\n", path.c_str()); return 2; }
            std::vector<int32_t> toks;
            long v;
            while (std::fscanf(f, "%ld", &v) == 1) toks.push_back((int32_t) v);
            std::fclose(f);
            if (toks.empty()) { std::printf("%s holds no tokens\n", path.c_str()); return 2; }
            prompts.push_back(std::move(toks));
            if (comma == std::string::npos) break;
            at = comma + 1;
        }
    }
    const int64_t n_streams = (int64_t) prompts.size();

    ModelCore mc;
    ModelCore::Config mcfg;
    mcfg.pack_dir = g_pack_dir;
    mcfg.native_shards = {g_native_gguf, g_ple_gguf};
    mcfg.expert_profile = g_expert_profile;
    if (!mc.open(mcfg, err)) { std::printf("MODEL LOAD FAIL: %s\n", err.c_str()); return 2; }

    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    if (!err.empty()) { std::printf("geometry: %s\n", err.c_str()); return 2; }
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    VramPool pool;
    CHECK(pool.open((int64_t) free_b - 640 * MiB, 0, err), "pool open: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 65536, err), "kv open: %s", err.c_str());
    StreamStatePool states;
    CHECK(states.open(kCompiledGeometry, pool, err, g_gdn_bf16), "states open: %s", err.c_str());
    PrefixRadixIndex radix;

    CompositionHook hook;
    CompositionHook::Config hcfg;
    hcfg.gdn_bf16 = g_gdn_bf16;
    hcfg.use_hits = hits;
    // §308 M1b: the epoch swap is opt-in per run, and only ever beside the hit path.  The parity arms
    // never set it, so the frozen oracle's static tier stays exactly as §312-§317 measured it.
    {
        const char* e = hg_env("HG_RESIDENCY");
        hcfg.residency.enabled = hits && e != nullptr && atoi(e) > 0;
        const char* p = hg_env("HG_RESIDENCY_EPOCH");
        if (p != nullptr && atoi(p) > 0) hcfg.residency.epoch_windows = atoi(p);
        const char* q = hg_env("HG_RESIDENCY_SWAPS");
        if (q != nullptr && atoi(q) > 0) hcfg.residency.max_swaps_per_epoch = atoi(q);
        // §331 integrity: device-slot read-backs against the arena source, K per epoch.  The smoke fixture is the
        // cheapest place to see a mismatch, so the knob lives here as well as in the serve path.
        const char* vv = hg_env("HG_RES_VERIFY");
        if (vv != nullptr && atoll(vv) > 0)
            hcfg.residency.verify_per_epoch = std::min<int64_t>(16, std::max<int64_t>(0, atoll(vv)));
    }
    hcfg.ple_gguf = g_ple_gguf;
    hcfg.native_gguf = g_native_gguf;
    int64_t max_cells = 0;
    for (auto& p : prompts) max_cells = std::max(max_cells, (int64_t) p.size() + max_new + 64);
    max_cells = (max_cells + 63) / 64 * 64;
    hcfg.max_cells = max_cells;
    if (hits && !mc.open_expert_tier((int64_t) tier_budget_mib(1 << 20) * MiB, tier_reserve_mib(), err))
        { std::printf("EXPERT TIER FAIL: %s\n", err.c_str()); return 3; }
    if (hits && !mc.fill_expert_tier(err))
        { std::printf("EXPERT TIER FILL FAIL: %s\n", err.c_str()); return 3; }
    {   // VRAM census for the residency study (diagnostic; stripped before gate runs)
        size_t f0 = 0, t0 = 0;
        cudaMemGetInfo(&f0, &t0);
        std::printf("vram: free %zu MiB of %zu MiB  tier_live %lld\n", f0 >> 20, t0 >> 20,
                    (long long) mc.expert_tier_filled());
    }
    if (!hook.open(mc, kv, states, hcfg, err)) { std::printf("HOOK OPEN FAIL: %s\n", err.c_str()); return 2; }

    WideBatchExecutor ex;
    {   // one hook pointer per layer: execute(l)/fetch(l) dispatch on the layer index inside the hook
        std::vector<LayerHook*> hs((size_t) kCompiledGeometry.n_layers, &hook);
        CHECK(ex.open((int) kCompiledGeometry.n_layers, hs, err), "executor open: %s", err.c_str());
    }

    struct StreamRun {
        std::vector<int32_t> toks;         // prompt then sampled tokens
        int64_t prompt_len = 0;            // tokens given up front, before any sampling
        int64_t pos = 0;                   // next cell to write
        std::vector<PageId> sealed;        // flat [logical][ordinal] via the radix seal
        std::vector<PageId> cur;           // the page being written, one per ordinal
        std::vector<uint64_t> keys;        // per-logical parent key chain (ordinal 0 chain keys the content)
        std::vector<PageId> held_new;      // pages this stream minted (for release)
    };
    std::vector<StreamRun> runs((size_t) n_streams);
    const int64_t n_qsa = kCompiledGeometry.n_qsa_layers();
    for (int64_t s = 0; s < n_streams; ++s) {
        runs[(size_t) s].toks = prompts[(size_t) s];
        runs[(size_t) s].prompt_len = (int64_t) prompts[(size_t) s].size();
        if (!hook.bind_stream(s, {}, err)) { std::printf("bind fail: %s\n", err.c_str()); return 2; }
    }

    std::FILE* lf = logits_out.empty() ? nullptr : std::fopen(logits_out.c_str(), "wb");
    int32_t lrec = 0;
    const int64_t n_vocab = kCompiledGeometry.n_vocab;
    double window_ms_sum = 0.0;
    int64_t windows = 0;

    auto claim_page = [&](StreamRun& r, int64_t logical) -> bool {
        r.cur.assign((size_t) n_qsa, kNoPage);
        for (int64_t q = 0; q < n_qsa; ++q) {
            r.cur[(size_t) q] = kv.alloc_page((int) q);
            if (r.cur[(size_t) q] == kNoPage) return false;
            r.held_new.push_back(r.cur[(size_t) q]);
        }
        (void) logical;
        return true;
    };
    auto seal_pages = [&](StreamRun& r, int64_t logical) {
        // inline seal: hash the finished page's tokens; the radix rebinds to an identical page (refcount++)
        // and frees the duplicate, or claims this page under the key.
        const int32_t* toks = r.toks.data() + logical * geo.page_tokens;
        const uint64_t parent = r.keys.empty() ? 0 : r.keys[(size_t) logical - 1];
        const uint64_t key = PrefixRadixIndex::seal_key(parent, toks, geo.page_tokens);
        r.keys.push_back(key);
        for (int64_t q = 0; q < n_qsa; ++q) {
            bool deduped = false;
            const PageId owner = radix.seal_page(kv, (int) q, key, toks, r.cur[(size_t) q], deduped);
            if (deduped) for (auto& p : r.held_new)
                if (p == r.cur[(size_t) q]) { p = kNoPage; break; }   // the pool already returned it
            r.sealed.push_back(owner);
        }
        r.cur.clear();
    };
    auto push_tables = [&](int64_t s) -> bool {
        StreamRun& r = runs[(size_t) s];
        std::vector<PageId> all = r.sealed;
        for (PageId p : r.cur) all.push_back(p);
        return hook.update_pages(s, all, err);
    };

    // §323 M1b: the bulk prompt pass.  A stream with more than a mixed batch's worth of fresh prompt cells
    // (v007 §4's N_fresh > 256 routing) reads its prompt in `bulk_rows`-row chunks through
    // CompositionHook::bulk_prefill instead of one cell per window row.  The page law is the window loop's:
    // claim at every page_tokens boundary, seal the finished page inline, push the table before the call.
    struct BulkCb {
        std::FILE* lf = nullptr; int32_t* lrec = nullptr; int64_t n_vocab = 0;
        int32_t last_best = -1; int64_t n_nan = 0; int64_t rows = 0; bool failed = false;
    };
    auto bulk_cb = [](void* vctx, int64_t abs_pos, const float* dev_logits) {
        BulkCb* b = static_cast<BulkCb*>(vctx);
        std::vector<float> row((size_t) b->n_vocab);
        if (cudaMemcpy(row.data(), dev_logits, (size_t) b->n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            b->failed = true; return;
        }
        ++b->rows;
        int64_t best = 0; float bv = row[0];
        for (int64_t v = 0; v < b->n_vocab; ++v) {
            if (!(row[(size_t) v] == row[(size_t) v])) { ++b->n_nan; continue; }   // NaN
            if (v && row[(size_t) v] > bv) { bv = row[(size_t) v]; best = v; }
        }
        b->last_best = (int32_t) best;
        if (b->lf) {
            const int32_t hdr[4] = {0x53474F4C, 1, (int32_t) b->n_vocab, *b->lrec};
            std::fwrite(hdr, sizeof hdr, 1, b->lf);
            std::fwrite(&abs_pos, sizeof abs_pos, 1, b->lf);
            std::fwrite(row.data(), sizeof(float), (size_t) b->n_vocab, b->lf);
            ++*b->lrec;
        }
    };
    int64_t bulk_chunks = 0, bulk_cells = 0, bulk_nan = 0;
    double bulk_ms = 0.0;

    const int64_t total_steps = std::accumulate(prompts.begin(), prompts.end(), (int64_t) 0,
                                                [](int64_t a, const std::vector<int32_t>& p) {
                                                    return std::max(a, (int64_t) p.size());
                                                }) + max_new;
    for (int64_t step = 0; step < total_steps; ++step) {
        std::vector<CompositionHook::WindowRow> wrows;
        std::vector<StepRow> srows;
        bool bulk_progress = false;   // this step read prompt cells through the fused pass
        for (int64_t s = 0; s < n_streams; ++s) {
            StreamRun& r = runs[(size_t) s];
            if (r.pos >= (int64_t) r.toks.size()) continue;         // this stream is done
            // A stream inside its prompt may ride several rows of this window: the composition's
            // row law is 'each row is that stream's next cell', and begin_window advances pos_next
            // per row, so consecutive rows of one stream are exactly consecutive cells.  The answer
            // stays one row per window - a row's input token has to exist before the window runs.
            const int64_t pos = r.pos;
            if (bulk_rows > 0 && pos < r.prompt_len && r.prompt_len - pos > 256) {
                // The bulk arm: the whole chunk in one layer-major sweep.  Pages are the caller's, exactly as in
                // the window loop, so PagedKvPool's seal/dedup/refcount law stays in one place.
                if (!hook.bulk_open(bulk_rows, err)) { std::printf("bulk_open fail: %s\n", err.c_str()); return 3; }
                // The pass may hold fewer rows than was asked (a 12 GB card shrinks it to fit): never ask for more.
                const int64_t take = std::min({bulk_rows, hook.bulk_rows(), r.prompt_len - pos});
                for (int64_t k = 0; k < take; ++k) {
                    const int64_t p = pos + k;
                    if (p > 0 && p % geo.page_tokens == 0) seal_pages(r, p / geo.page_tokens - 1);
                    if (p % geo.page_tokens == 0 && !claim_page(r, p / geo.page_tokens)) {
                        std::printf("POOL REFUSED a page at stream %lld pos %lld\n", (long long) s, (long long) p);
                        return 3;
                    }
                }
                if (!push_tables(s)) { std::printf("tables: %s\n", err.c_str()); return 2; }
                BulkCb cb;
                cb.lf = lf; cb.lrec = &lrec; cb.n_vocab = n_vocab;
                const auto t_bulk = std::chrono::steady_clock::now();
                if (!hook.bulk_prefill(s, r.toks.data() + pos, take, pos, ex.stream(), err, 0, bulk_cb, &cb)) {
                    std::printf("bulk_prefill fail at stream %lld pos %lld: %s\n", (long long) s, (long long) pos,
                                err.c_str());
                    return 2;
                }
                bulk_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_bulk).count();
                ++bulk_chunks; bulk_cells += take; bulk_nan += cb.n_nan;
                if (cb.failed) { std::printf("bulk: the logits readback failed\n"); return 2; }
                std::printf("bulk chunk: stream %lld pos %lld rows %lld  %.2f ms  %.1f tok/s  nan %lld\n",
                            (long long) s, (long long) pos, (long long) take, bulk_ms,
                            bulk_cells / (bulk_ms / 1000.0), (long long) cb.n_nan);
                r.pos += take;
                if (r.pos >= (int64_t) r.toks.size() && r.pos < total_steps && cb.last_best >= 0)
                    r.toks.push_back(cb.last_best);
                bulk_progress = true;
                continue;
            }
            bool claimed = false;
            int64_t want = 1;
            if (prefill_chunk > 1 && pos < r.prompt_len)
                want = std::min({prefill_chunk, r.prompt_len - pos, (int64_t) 16 - (int64_t) wrows.size()});
            for (int64_t k = 0; k < want; ++k) {
                const int64_t p = pos + k;
                if (p > 0 && p % geo.page_tokens == 0) {
                    // the previous page's last token was written in an earlier row: seal it (inline dedup)
                    seal_pages(r, p / geo.page_tokens - 1);
                }
                if (p % geo.page_tokens == 0 && !claim_page(r, p / geo.page_tokens)) {
                    std::printf("POOL REFUSED a page at stream %lld pos %lld\n", (long long) s, (long long) p);
                    return 3;
                }
                if (p % geo.page_tokens == 0) claimed = true;
                CompositionHook::WindowRow w;
                w.stream_id = s; w.token = r.toks[(size_t) p]; w.pos = p; w.first = (p == 0);
                wrows.push_back(w);
                StepRow sr; sr.stream_id = s; sr.tokens = 1; sr.prefix_cells = p; sr.decode = true;
                srows.push_back(sr);
            }
            if (claimed && !push_tables(s)) { std::printf("tables: %s\n", err.c_str()); return 2; }
        }
        if (wrows.empty()) {
            // A fused chunk filled this step: no window rows were queued, but the step is not empty and the next
            // step takes the next chunk.  Only a step with neither is the end of the run.
            if (!bulk_progress) break;
            continue;
        }

        StepBatch batch; batch.rows = srows;
        if (!hook.begin_window(wrows, ex.stream(), err)) { std::printf("begin_window fail: %s\n", err.c_str()); return 2; }
        WideBatchExecutor::Stats st;
        if (!ex.run(batch, StreamDeviceTable{}, st, err)) { std::printf("run fail at step %lld: %s\n", (long long) step, err.c_str()); return 2; }
        if (!hook.finish_window(wrows, ex.stream(), err)) { std::printf("finish_window fail: %s\n", err.c_str()); return 2; }
        if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("sync fail\n"); return 2; }
        window_ms_sum += st.ms_window; ++windows;

        std::vector<float> row((size_t) n_vocab);
        for (size_t i = 0; i < wrows.size(); ++i) {
            const float* lg = hook.logits_row(i);
            if (!lg) { std::printf("no logits for window row %zu\n", i); return 2; }
            cudaMemcpy(row.data(), lg, (size_t) n_vocab * 4, cudaMemcpyDeviceToHost);
            if (lf) {
                const int32_t hdr[4] = {0x53474F4C, 1, (int32_t) n_vocab, lrec};
                const int64_t hpos = wrows[i].pos;
                std::fwrite(hdr, sizeof hdr, 1, lf);
                std::fwrite(&hpos, sizeof hpos, 1, lf);
                std::fwrite(row.data(), sizeof(float), (size_t) n_vocab, lf);
                ++lrec;
            }
            int64_t best = 0; float bv = row[0];
            for (int64_t v = 1; v < n_vocab; ++v) if (row[(size_t) v] > bv) { bv = row[(size_t) v]; best = v; }
            StreamRun& r = runs[(size_t) wrows[i].stream_id];
            if (r.pos + 1 >= (int64_t) r.toks.size() && r.pos + 1 < total_steps) r.toks.push_back((int32_t) best);
            ++r.pos;
        }
        if ((step + 1) % 16 == 0) {
            const auto& hs = hook.stats();
            const long long htot = (long long) (hs.hit_entries + hs.miss_entries);
            std::printf("step %lld/%lld  window %.1f ms  pool %.1f ms  hit%% %.1f  hit_layers %lld  "
                        "ms_hit %.1f  epochs %lld swaps %lld  tier %lld  leaks %lld\n",
                        (long long) (step + 1), (long long) total_steps, st.ms_window,
                        hook.stats().ms_pool / (double) (step + 1),
                        htot ? 100.0 * (double) hs.hit_entries / (double) htot : 0.0,
                        (long long) hs.hit_layers, hook.stats().ms_hit,
                        (long long) hs.res_epochs, (long long) hs.res_swaps,
                        (long long) mc.expert_tier_filled(),
                        (long long) (kv.census().leaks + pool.leak_count()));
        }
    }
    if (lf) std::fclose(lf);
    if (bulk_chunks) {
        const auto& bs = hook.bulk_stats();
        const double mb_tok = bulk_cells > 0 ? ((double) bs.h2d_bytes / 1e6) / (double) bulk_cells : 0.0;
        std::printf("bulk: chunks %lld rows %lld  wall %.1f ms  %.1f tok/s  nan %lld  expert_ms %.1f  copy_ms %.1f  "
                    "entries %lld tier_hits %lld ring %lld  h2d %.1f MiB (%.2f MB/tok)\n",
                    (long long) bulk_chunks, (long long) bulk_cells, bulk_ms,
                    bulk_ms > 0 ? (double) bulk_cells / (bulk_ms / 1000.0) : 0.0, (long long) bulk_nan,
                    bs.ms_expert, bs.ms_copy, (long long) bs.entries, (long long) bs.tier_hits,
                    (long long) bs.ring_slots, (double) bs.h2d_bytes / (1024.0 * 1024.0), mb_tok);
    }
    if (!hook.bulk_close(ex.stream(), err)) { std::printf("bulk_close fail: %s\n", err.c_str()); return 2; }

    const auto& c = ex.census();
    if (hook.failed()) std::printf("HOOK FAILED at first error: %s\n", hook.error().c_str());
    std::printf("windows %lld  mean %.2f ms/window  tok/s %.1f\n", (long long) windows,
                windows ? window_ms_sum / (double) windows : 0.0,
                windows && window_ms_sum > 0 ? (double) windows * (double) n_streams / (window_ms_sum / 1000.0) : 0.0);
    std::printf("census: steps %lld wide_batches %lld split_violations %lld refused %lld eager_windows %lld "
                "graph_captures %lld spin_wait_nodes %lld event_nodes %lld overlap_layers %lld\n",
                (long long) c.steps, (long long) c.wide_batches, (long long) c.split_violations,
                (long long) c.refused_over_t, (long long) c.eager_windows, (long long) c.graph_captures,
                (long long) c.spin_wait_nodes, (long long) c.event_nodes, (long long) c.overlap_layers);
    std::printf("pool: calls %lld routed %lld ms_total %.1f\n", (long long) hook.stats().pool_calls,
                (long long) hook.stats().routed_entries, hook.stats().ms_pool);
    std::printf("hits: entries %lld misses %lld hit_layers %lld overlapped_layers %lld started_layers %lld ms_hit %.1f tier_live %lld\n",
                (long long) hook.stats().hit_entries, (long long) hook.stats().miss_entries,
                (long long) hook.stats().hit_layers, (long long) hook.stats().overlapped_layers,
                (long long) hook.stats().hit_started_layers,
                hook.stats().ms_hit, (long long) mc.expert_tier_filled());
        std::printf("residency: epochs %lld swaps %lld copy_mb %lld\n",
                    (long long) hook.stats().res_epochs, (long long) hook.stats().res_swaps,
                    (long long) (hook.stats().res_copy_bytes >> 20));
    for (int64_t s = 0; s < n_streams; ++s) {
        std::printf("stream %lld tokens %lld:", (long long) s, (long long) runs[(size_t) s].toks.size());
        const int64_t np = (int64_t) prompts[(size_t) s].size();
        for (int64_t i = np; i < (int64_t) runs[(size_t) s].toks.size(); ++i)
            std::printf(" %d", runs[(size_t) s].toks[(size_t) i]);
        std::printf("\n");
    }
    std::printf("radix: hits %lld dedups %lld keyed %lld\n", (long long) radix.hits(), (long long) radix.dedups(),
                (long long) radix.keyed_pages());
    for (auto& r : runs) for (PageId p : r.held_new) if (p != kNoPage) kv.release_page(p);
    for (int64_t s = 0; s < n_streams; ++s) hook.unbind_stream(s);
    const int64_t leaks = kv.census().leaks + pool.leak_count();
    std::printf("teardown: leaks %lld (kv %lld pool %lld)\n", (long long) leaks, (long long) kv.census().leaks,
                (long long) pool.leak_count());
    ex.close(); hook.close(); kv.close(); states.close(); pool.close(); mc.close();
    return g_failures || leaks ? 1 : 0;
}

static std::vector<int> split_ints(const std::string& s) {
    std::vector<int> v;
    size_t at = 0;
    while (at <= s.size()) {
        size_t c = s.find(',', at);
        v.push_back(std::atoi(s.substr(at, c == std::string::npos ? std::string::npos : c - at).c_str()));
        if (c == std::string::npos) break;
        at = c + 1;
    }
    return v;
}

// ============================================================================ §342 M4-A
// The speculative-verify probe: the lossless proofs on the loaded model.
//
// WHY IT IS SHAPED THIS WAY.  A speculative step is lossless exactly when the committed prefix is the target's
// own greedy prefix, so the probe runs the SAME prompt twice in one process.  Phase A is the k=1 baseline.
// Phase B is the speculative run on a second stream, whose drafts come from phase A's transcript with one draft
// deliberately corrupted per the plan, so the natural acceptance length IS the planned n_keep and the rollback
// path runs.  If the commit is exact, phase B's transcript and its final state equal phase A's whatever the
// drafts were.  The plan cycles the outcomes the gate names: n_keep=1 (full reject), partial accepts, and
// n_keep=k (full accept).  This mode is inert unless --spec-verify-probe is on the command line.
// §342 M4-A SCORING POSTURE (Architect ruling msg_cb6d22d5d465).  The fp32 clause `rel_L2 < 1e-5` is the
// n_keep=1 clause.  In bf16 the state is truncated once per TOKEN at n_keep=1 and once per WINDOW at
// n_keep>1, so a mixed-acceptance bf16 arm is strictly MORE accurate than the n_keep=1 baseline it is compared
// against: applying 1e-5 there measures the baseline's own truncation cadence, not the commit.  The gate is
// therefore scored in two postures, both binding on their own clauses:
//   c2a  n_keep=1 arms: 32/32 bit-identical transcripts, plan_miss 0, rel_L2 < 1e-5, exact pos_next/ple_prev,
//        0 NaN, 0 leaks.
//   c2b  mixed n_keep>1 arms: NO 1e-5 state check.  Binding: 0 NaN, 0 leaks, exact pos_next/pos_out; at k=4
//        also 32/32 exact tokens, plan_miss 0 and exact ple_prev; at k=8 the state is bounded and the argmax
//        flip is reported as truncation cadence, not gated.
enum SpecScore { kScoreC2A = 0, kScoreC2B4 = 1, kScoreC2B8 = 2 };
static const char* score_name(int s) { return s == kScoreC2B4 ? "c2b-k4" : s == kScoreC2B8 ? "c2b-k8" : "c2a"; }

int spec_probe_mode(const std::string& spec, int64_t max_new, int spec_k, const std::vector<int>& plan,
                    bool hits, int score) {
    std::printf("== M4-A spec probe: streams=[%s] max-new=%lld k=%d plan=[", spec.c_str(), (long long) max_new,
                spec_k);
    for (size_t i = 0; i < plan.size(); ++i) std::printf("%s%d", i ? "," : "", plan[i]);
    std::printf("] score=%s ==\n", score_name(score));
    if (spec_k < 1 || spec_k > CompositionHook::kSpecMaxK) { std::printf("spec_k must be 1..8 (1 = the no-speculation control: phase B rides the shipped per-row path exactly like phase A)\n"); return 2; }
    if (plan.empty()) { std::printf("the plan is empty\n"); return 2; }
    std::string err;
    std::vector<std::vector<int32_t>> prompts;
    {
        size_t at = 0;
        while (at <= spec.size()) {
            size_t comma = spec.find(',', at);
            const std::string path = spec.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            std::FILE* f = std::fopen(path.c_str(), "rb");
            if (!f) { std::printf("cannot open %s\n", path.c_str()); return 2; }
            std::vector<int32_t> toks;
            long v;
            while (std::fscanf(f, "%ld", &v) == 1) toks.push_back((int32_t) v);
            std::fclose(f);
            if (toks.empty()) { std::printf("%s holds no tokens\n", path.c_str()); return 2; }
            prompts.push_back(std::move(toks));
            if (comma == std::string::npos) break;
            at = comma + 1;
        }
    }
    const int64_t n_p = (int64_t) prompts.size();
    const int64_t n_streams = 2 * n_p;          // phase A: 0..n_p-1, phase B: n_p..2*n_p-1

    ModelCore mc;
    ModelCore::Config mcfg;
    mcfg.pack_dir = g_pack_dir;
    mcfg.native_shards = {g_native_gguf, g_ple_gguf};
    mcfg.expert_profile = g_expert_profile;
    if (!mc.open(mcfg, err)) { std::printf("MODEL LOAD FAIL: %s\n", err.c_str()); return 2; }

    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    if (!err.empty()) { std::printf("geometry: %s\n", err.c_str()); return 2; }
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    VramPool pool;
    CHECK(pool.open((int64_t) free_b - 640 * MiB, 0, err), "pool open: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 65536, err), "kv open: %s", err.c_str());
    StreamStatePool states;
    CHECK(states.open(kCompiledGeometry, pool, err, g_gdn_bf16), "states open: %s", err.c_str());
    PrefixRadixIndex radix;

    CompositionHook hook;
    CompositionHook::Config hcfg;
    hcfg.gdn_bf16 = g_gdn_bf16;
    hcfg.use_hits = hits;
    // §342 M4-A: both phases must run the same pool arithmetic.  Phase A's windows are T=1..4 and non-speculative,
    // phase B's are the speculative windows; under Default the pool's row arithmetic depends on the window's token
    // count, so the two phases would not be comparable.  WindowInvariant fixes it at every width.
    hcfg.spec_invariant_pool = true;
    hcfg.ple_gguf = g_ple_gguf;
    hcfg.native_gguf = g_native_gguf;
    int64_t max_cells = 0;
    for (auto& p : prompts) max_cells = std::max(max_cells, (int64_t) p.size() + max_new + 128);
    max_cells = (max_cells + 63) / 64 * 64;
    hcfg.max_cells = max_cells;
    if (hits && !mc.open_expert_tier((int64_t) tier_budget_mib(1 << 20) * MiB, tier_reserve_mib(), err))
        { std::printf("EXPERT TIER FAIL: %s\n", err.c_str()); return 3; }
    if (hits && !mc.fill_expert_tier(err))
        { std::printf("EXPERT TIER FILL FAIL: %s\n", err.c_str()); return 3; }
    {   // the same VRAM census decode_mode prints, so a POOL REFUSED line says what the pool had to work with
        size_t f0 = 0, t0 = 0;
        cudaMemGetInfo(&f0, &t0);
        std::printf("probe vram before hook.open: free %zu MiB of %zu MiB  tier_live %lld  pool_budget %lld MiB\n",
                    f0 >> 20, t0 >> 20, (long long) mc.expert_tier_filled(),
                    (long long) (((int64_t) free_b - 640 * MiB) >> 20));
    }
    if (!hook.open(mc, kv, states, hcfg, err)) { std::printf("HOOK OPEN FAIL: %s\n", err.c_str()); return 2; }

    WideBatchExecutor ex;
    {
        std::vector<LayerHook*> hs((size_t) kCompiledGeometry.n_layers, &hook);
        CHECK(ex.open((int) kCompiledGeometry.n_layers, hs, err), "executor open: %s", err.c_str());
    }

    struct StreamRun {
        std::vector<int32_t> toks;
        int64_t prompt_len = 0;
        int64_t pos = 0;
        // §342 M4-A (Architect ruling msg_cb6d22d5d465): the page table is indexed by LOGICAL page, not by a
        // single "currently unsealed" slot.  A speculative window claims every page its k rows touch BEFORE
        // the run, and seals them only after the commit follows pos_next, so a run that crosses a page
        // boundary (pos=320 at page_tokens=320) holds TWO live pages at once.  With one slot the second claim
        // overwrote the first, push_tables then handed the hook a table missing a whole page, and the rows
        // after the boundary read the wrong KV - which is the c3 failure, not a commit bug.
        std::vector<std::vector<PageId>> pages;   // [logical][ordinal]; a sealed entry becomes the owner
        int64_t sealed_count = 0;                 // logical pages already sealed (the seal law is in order)
        std::vector<uint64_t> keys;
        std::vector<PageId> held_new;
    };
    std::vector<StreamRun> runs((size_t) n_streams);
    const int64_t n_qsa = kCompiledGeometry.n_qsa_layers();
    // The card, not the harness, is the constraint: a stream's device state is 117 MB in fp32 / 63 MB in bf16,
    // and the KV pool lives in whatever the expert tier leaves.  So only phase A's streams are bound here;
    // phase B binds its own after phase A's are snapshotted to host and released.
    for (int64_t s = 0; s < n_p; ++s) {
        runs[(size_t) s].toks = prompts[(size_t) (s % n_p)];
        runs[(size_t) s].prompt_len = (int64_t) prompts[(size_t) (s % n_p)].size();
        if (!hook.bind_stream(s, {}, err)) { std::printf("bind fail: %s\n", err.c_str()); return 2; }
    }
    const int64_t n_vocab = kCompiledGeometry.n_vocab;

    // ensure_page ALLOCATES a logical page the first time a row needs it and never touches it again.  The old
    // claim_page reset a single "current" slot, so a window that claimed two pages lost the first one.
    auto ensure_page = [&](StreamRun& r, int64_t logical) -> bool {
        for (int64_t l = (int64_t) r.pages.size(); l <= logical; ++l) {
            std::vector<PageId> pg((size_t) n_qsa, kNoPage);
            for (int64_t q = 0; q < n_qsa; ++q) {
                pg[(size_t) q] = kv.alloc_page((int) q);
                if (pg[(size_t) q] == kNoPage) return false;
                r.held_new.push_back(pg[(size_t) q]);
            }
            r.pages.push_back(std::move(pg));
        }
        return true;
    };
    // The seal law: seal logical page `logical` only once the COMMITTED position has passed its end, and only in
    // logical order.  A rejected speculative row wrote cells inside a page that pos_next never reached, so that
    // page stays unsealed and its own pages stay in the table.
    auto seal_pages = [&](StreamRun& r, int64_t logical) {
        if (logical != r.sealed_count) return;
        if (logical >= (int64_t) r.pages.size()) return;
        if (r.pos < (logical + 1) * geo.page_tokens) return;
        const int32_t* toks = r.toks.data() + logical * geo.page_tokens;
        const uint64_t parent = r.keys.empty() ? 0 : r.keys[(size_t) logical - 1];
        const uint64_t key = PrefixRadixIndex::seal_key(parent, toks, geo.page_tokens);
        r.keys.push_back(key);
        for (int64_t q = 0; q < n_qsa; ++q) {
            bool deduped = false;
            const PageId mine = r.pages[(size_t) logical][(size_t) q];
            const PageId owner = radix.seal_page(kv, (int) q, key, toks, mine, deduped);
            if (deduped) for (auto& p : r.held_new)
                if (p == mine) { p = kNoPage; break; }
            r.pages[(size_t) logical][(size_t) q] = owner;   // the table names the owner from here on
        }
        ++r.sealed_count;
    };
    auto push_tables = [&](int64_t s) -> bool {
        StreamRun& r = runs[(size_t) s];
        std::vector<PageId> all;
        all.reserve((size_t) r.pages.size() * (size_t) n_qsa);
        for (auto& pg : r.pages) for (PageId p : pg) all.push_back(p);   // logical order, then ordinal
        return hook.update_pages(s, all, err);
    };
    std::vector<float> lrow((size_t) n_vocab);
    auto greedy = [&](const float* lg, int64_t& best, int64_t& nan) -> bool {
        if (!lg) return false;
        if (cudaMemcpy(lrow.data(), lg, (size_t) n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        best = 0; float bv = lrow[0];
        for (int64_t v = 1; v < n_vocab; ++v) {
            if (!(lrow[(size_t) v] == lrow[(size_t) v])) { ++nan; continue; }
            if (lrow[(size_t) v] > bv) { bv = lrow[(size_t) v]; best = v; }
        }
        return true;
    };

    int64_t nan_total = 0;
    const int64_t total_steps = std::accumulate(prompts.begin(), prompts.end(), (int64_t) 0,
                                                [](int64_t a, const std::vector<int32_t>& p) {
                                                    return std::max(a, (int64_t) p.size());
                                                }) + max_new;
    // Each stream generates EXACTLY max_new tokens (the gate's "32 generated tokens"), not to a global step
    // budget: a shared budget would make the short-prompt stream generate hundreds of tokens and end its
    // pos_next somewhere the other stream never was.
    auto gen_limit = [&](const StreamRun& r) { return r.prompt_len + max_new; };

    // ---- phase A: the k=1 baseline, one row per stream per step ------------------------------------
    for (int64_t step = 0; step < total_steps; ++step) {
        std::vector<CompositionHook::WindowRow> wrows;
        std::vector<StepRow> srows;
        for (int64_t s = 0; s < n_p; ++s) {
            StreamRun& r = runs[(size_t) s];
            if (r.pos >= (int64_t) r.toks.size()) continue;
            // The same stop as phase B: the last row that can still PRODUCE a counted token sits at
            // gen_limit-2, so both phases end with pos_next == prompt_len + max_new - 1.  Letting phase A run
            // one row further compares a state at pos 232 against a state at pos 231, which is not a
            // rollback failure - it is a different step.
            if (r.pos + 1 >= gen_limit(r)) continue;
            const int64_t p = r.pos;
            if (p > 0 && p % geo.page_tokens == 0) seal_pages(r, p / geo.page_tokens - 1);
            if (p % geo.page_tokens == 0 && !ensure_page(r, p / geo.page_tokens)) {
                std::printf("POOL REFUSED a page at stream %lld pos %lld\n", (long long) s, (long long) p);
                return 3;
            }
            if (!push_tables(s)) { std::printf("tables: %s\n", err.c_str()); return 2; }
            CompositionHook::WindowRow w;
            w.stream_id = s; w.token = r.toks[(size_t) p]; w.pos = p; w.first = (p == 0);
            wrows.push_back(w);
            StepRow sr; sr.stream_id = s; sr.tokens = 1; sr.prefix_cells = p; sr.decode = true;
            srows.push_back(sr);
        }
        if (wrows.empty()) break;
        StepBatch batch; batch.rows = srows;
        if (!hook.begin_window(wrows, ex.stream(), err)) { std::printf("A begin_window: %s\n", err.c_str()); return 2; }
        WideBatchExecutor::Stats st;
        if (!ex.run(batch, StreamDeviceTable{}, st, err)) { std::printf("A run: %s\n", err.c_str()); return 2; }
        if (!hook.finish_window(wrows, ex.stream(), err)) { std::printf("A finish_window: %s\n", err.c_str()); return 2; }
        if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("A sync\n"); return 2; }
        for (size_t i = 0; i < wrows.size(); ++i) {
            int64_t best = 0;
            if (!greedy(hook.logits_row(i), best, nan_total)) { std::printf("A logits\n"); return 2; }
            StreamRun& r = runs[(size_t) wrows[i].stream_id];
            if (r.pos + 1 >= (int64_t) r.toks.size() && r.pos + 1 < gen_limit(r)) r.toks.push_back((int32_t) best);
            ++r.pos;
        }
    }

    // ---- phase A's state goes to host, its streams go back to the pool -------------------------------
    // The comparison at the end reads these host snapshots; they are exactly the byte set save_state writes,
    // taken at the same instant phase A ended.  state_bytes is read HERE, while the streams are still bound:
    // after unbind it returns 0 and the tile check below would compare against nothing.
    std::vector<std::vector<uint8_t>> saved_a((size_t) n_p);
    std::vector<int64_t> saved_a_pos((size_t) n_p, -1);
    const int64_t sb_bytes = hook.state_bytes(0);
    {
        for (int64_t s = 0; s < n_p; ++s) {
            saved_a[(size_t) s].assign((size_t) sb_bytes, 0);
            if (!hook.save_state(s, saved_a[(size_t) s].data(), &saved_a_pos[(size_t) s], ex.stream()))
                { std::printf("A save_state failed\n"); return 2; }
        }
        if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("A save sync\n"); return 2; }
        for (int64_t s = 0; s < n_p; ++s) hook.unbind_stream(s);
        {
            size_t f0 = 0, t0 = 0;
            cudaMemGetInfo(&f0, &t0);
            std::printf("probe vram after phase A release: free %zu MiB of %zu MiB\n", f0 >> 20, t0 >> 20);
        }
    }
    for (int64_t s = n_p; s < n_streams; ++s) {
        runs[(size_t) s].toks = prompts[(size_t) (s % n_p)];
        runs[(size_t) s].prompt_len = (int64_t) prompts[(size_t) (s % n_p)].size();
        if (!hook.bind_stream(s, {}, err)) { std::printf("bind fail: %s\n", err.c_str()); return 2; }
    }

    // ---- phase B: the speculative run, drafts from phase A, corrupted per the plan ------------------
    struct Outcome { int k; int planned; int got; int64_t pos0; };
    std::vector<Outcome> outcomes;
    int64_t plan_i = 0, spec_steps = 0, rollback_steps = 0;
    for (int64_t step = 0; step < total_steps * 8 + 32; ++step) {
        std::vector<CompositionHook::WindowRow> wrows;
        std::vector<StepRow> srows;
        std::vector<int> row_outcome;                 // wrows order -> outcomes index (-1 for an ordinary row)
        for (int64_t s = n_p; s < n_streams; ++s) {
            StreamRun& r = runs[(size_t) s];
            if (r.pos >= (int64_t) r.toks.size()) continue;
            if (r.pos + 1 >= gen_limit(r)) continue;   // the baseline stopped sampling here
            const int64_t pos0 = r.pos;
            const StreamRun& base = runs[(size_t) (s - n_p)];
            // A speculative run only means something once the stream is GENERATING.  Inside the prompt the
            // drafts are teacher-forced tokens the model would not have chosen itself, so every run would
            // "reject" for a reason that has nothing to do with verify/commit.  The prompt rides ordinary
            // rows; the first run may start on the last prompt cell, whose logits are the first sampled
            // token.  The bonus cell must stay inside the generation budget, so k shrinks at the tail.
            const int k = pos0 + 1 < r.prompt_len
                              ? 1
                              : (int) std::min<int64_t>(spec_k, gen_limit(r) - pos0 - 1);   // M6-Win: explicit (int) - the run length fits int (MSVC C4244)

            if (k < 2) {
                // The tail: one ordinary row, exactly the shipped path, so the last cells match the baseline.
                CompositionHook::WindowRow w;
                w.stream_id = s; w.token = r.toks[(size_t) pos0]; w.pos = pos0; w.first = (pos0 == 0);
                if (pos0 > 0 && pos0 % geo.page_tokens == 0) seal_pages(r, pos0 / geo.page_tokens - 1);
                if (pos0 % geo.page_tokens == 0 && !ensure_page(r, pos0 / geo.page_tokens)) return 3;
                if (!push_tables(s)) { std::printf("tables: %s\n", err.c_str()); return 2; }
                wrows.push_back(w);
                row_outcome.push_back(-1);
                StepRow sr; sr.stream_id = s; sr.tokens = 1; sr.prefix_cells = pos0; sr.decode = true;
                srows.push_back(sr);
                continue;
            }
            int planned = plan[(size_t) (plan_i % (int64_t) plan.size())];
            planned = std::min(planned, k);
            // Row 0 is the stream's own next token, never a draft.  The DRAFTS are rows 1..k-1: phase A's
            // tokens, i.e. the target's own choices, except that draft `planned` is deliberately wrong.  The run
            // must then accept drafts 1..planned-1 and hand back row planned's bonus, so n_keep == planned.
            // planned == k corrupts nothing, so the whole run is accepted (n_keep == k).  Corrupting row 0
            // instead would put a token the stream never chose into the transcript, which is not a losslessness
            // test at all - it is a different prompt.
            std::vector<int32_t> cand((size_t) k);
            cand[0] = r.toks[(size_t) pos0];
            for (int j = 1; j < k; ++j) {
                const int64_t bp = pos0 + j;
                const int32_t truth = bp < (int64_t) base.toks.size() ? base.toks[(size_t) bp] : 1;
                cand[(size_t) j] = (j == planned) ? (int32_t) ((truth + 1) % n_vocab) : truth;
            }
            // Claim every page the run touches (a claim is only an allocation).  The SEAL law below follows
            // pos_next, so a page is never sealed on cells only a rejected row wrote.  A run that walks across a
            // page boundary therefore holds TWO live pages until the commit decides which one pos_next reached:
            // the table is keyed by logical page so the earlier one survives the second claim.
            for (int64_t j = 0; j < k; ++j) {
                const int64_t p = pos0 + j;
                if (p % geo.page_tokens == 0 && !ensure_page(r, p / geo.page_tokens)) {
                    std::printf("POOL REFUSED a page at stream %lld pos %lld\n", (long long) s, (long long) p);
                    return 3;
                }
            }
            if (!push_tables(s)) { std::printf("tables: %s\n", err.c_str()); return 2; }
            if ((int64_t) r.toks.size() < pos0 + k) r.toks.resize((size_t) (pos0 + k), 1);
            for (int j = 0; j < k; ++j) r.toks[(size_t) (pos0 + j)] = cand[(size_t) j];
            outcomes.push_back({k, planned, -1, pos0});
            const int oi = (int) outcomes.size() - 1;
            for (int j = 0; j < k; ++j) {
                CompositionHook::WindowRow w;
                w.stream_id = s; w.token = cand[(size_t) j]; w.pos = pos0 + j; w.first = (pos0 + j == 0);
                w.speculative = true;
                wrows.push_back(w);
                row_outcome.push_back(oi);
            }
            StepRow sr; sr.stream_id = s; sr.tokens = k; sr.prefix_cells = pos0; sr.decode = true;
            srows.push_back(sr);
            ++plan_i;
        }
        if (wrows.empty()) break;
        ++spec_steps;
        StepBatch batch; batch.rows = srows;
        if (!hook.begin_window(wrows, ex.stream(), err)) { std::printf("B begin_window: %s\n", err.c_str()); return 2; }
        WideBatchExecutor::Stats st;
        if (!ex.run(batch, StreamDeviceTable{}, st, err)) { std::printf("B run: %s\n", err.c_str()); return 2; }
        if (!hook.finish_window(wrows, ex.stream(), err)) { std::printf("B finish_window: %s\n", err.c_str()); return 2; }
        if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("B sync\n"); return 2; }

        // Acceptance per run, then the commit.  Row j's logits are the target's choice for position pos0+j+1,
        // so draft j is accepted iff it equals the greedy token of row j-1; the first mismatch hands back its
        // own token (the bonus), which is what makes the step lossless.  The walk follows the WINDOW's row
        // order, not the build order of the runs: one window can interleave an ordinary row with a run (a
        // stream generating alongside a stream still in its prompt), and the ordinary rows answer exactly like
        // the shipped path.
        for (size_t wi = 0; wi < wrows.size(); ) {
            if (!wrows[wi].speculative) {
                int64_t best = 0;
                if (!greedy(hook.logits_row(wi), best, nan_total)) { std::printf("B tail logits\n"); return 2; }
                StreamRun& tr = runs[(size_t) wrows[wi].stream_id];
                if (tr.pos + 1 >= (int64_t) tr.toks.size() && tr.pos + 1 < gen_limit(tr))
                    tr.toks.push_back((int32_t) best);
                ++tr.pos;
                ++wi;
                continue;
            }
            const int64_t s = wrows[wi].stream_id;
            StreamRun& r = runs[(size_t) s];
            const int64_t pos0 = wrows[wi].pos;
            const int k = hook.spec_run_len(s);
            if (k <= 0) { std::printf("B: stream %lld has no pending run\n", (long long) s); return 2; }
            if ((int64_t) k > (int64_t) wrows.size() - (int64_t) wi) {   // M6-Win: keep the compare signed (MSVC C4018); wi < wrows.size()
                std::printf("B: a run of %d rows walks past the window\n", k); return 2;
            }
            std::vector<int64_t> g((size_t) k);
            for (int j = 0; j < k; ++j) {
                if (!greedy(hook.logits_row(wi + (size_t) j), g[(size_t) j], nan_total)) {
                    std::printf("B logits\n"); return 2;
                }
            }
            int accepted = 0;
            for (int j = 1; j < k; ++j) {
                if (r.toks[(size_t) (pos0 + j)] == (int32_t) g[(size_t) (j - 1)]) ++accepted;
                else break;
            }
            const int n_keep = accepted + 1;
            if (!hook.commit_speculative(s, n_keep, ex.stream(), err)) {
                std::printf("B commit_speculative(stream %lld, n_keep %d): %s\n", (long long) s, n_keep, err.c_str());
                return 2;
            }
            if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("B commit sync\n"); return 2; }
            outcomes[(size_t) row_outcome[wi]].got = n_keep;
            if (n_keep < k) ++rollback_steps;
            // The transcript: the committed rows, then the bonus token at pos0+n_keep.
            r.toks.resize((size_t) (pos0 + n_keep));
            r.toks.push_back((int32_t) g[(size_t) (n_keep - 1)]);
            r.pos = pos0 + n_keep;
            // The seal law follows pos_next: seal every page the committed span completed.
            for (int64_t p = pos0 + 1; p <= r.pos; ++p)
                if (p % geo.page_tokens == 0) seal_pages(r, p / geo.page_tokens - 1);
            wi += (size_t) k;
        }
    }

    // ---- the verdict -------------------------------------------------------------------------------
    int64_t token_mismatch = 0, gen_mismatch = 0;
    for (int64_t s = 0; s < n_p; ++s) {
        const StreamRun& a = runs[(size_t) s];
        const StreamRun& b = runs[(size_t) (s + n_p)];
        const int64_t np = prompts[(size_t) s].size();
        const int64_t ga = (int64_t) a.toks.size() - np, gb = (int64_t) b.toks.size() - np;
        std::printf("probe stream %lld: baseline gen %lld  spec gen %lld\n", (long long) s, (long long) ga,
                    (long long) gb);
        if (ga != gb) ++gen_mismatch;
        for (int64_t i = 0; i < std::min(ga, gb); ++i)
            if (a.toks[(size_t) (np + i)] != b.toks[(size_t) (np + i)]) ++token_mismatch;
        std::printf("probe stream %lld baseline:", (long long) s);
        for (int64_t i = np; i < std::min(np + (int64_t) 40, (int64_t) a.toks.size()); ++i)
            std::printf(" %d", a.toks[(size_t) i]);
        if ((int64_t) a.toks.size() > np + 40) std::printf(" ...");
        std::printf("\nprobe stream %lld spec:   ", (long long) s);
        for (int64_t i = np; i < std::min(np + (int64_t) 40, (int64_t) b.toks.size()); ++i)
            std::printf(" %d", b.toks[(size_t) i]);
        if ((int64_t) b.toks.size() > np + 40) std::printf(" ...");
        std::printf("\n");
    }
    // The outcome sweep, and the law it has to satisfy: a run whose drafts 1..planned-1 are the target's own
    // choices and whose draft `planned` is deliberately wrong MUST accept exactly those drafts and hand back
    // row planned's bonus, i.e. n_keep == planned.  Anything else means the verify half saw something other
    // than the causal prefix - it is the losslessness proof, stated per outcome rather than per transcript.
    std::map<std::pair<int, int>, std::pair<int, int>> sweep;   // (k, planned) -> (runs, accepted_as_planned)
    int64_t plan_miss = 0;
    for (const auto& o : outcomes) {
        auto& cell = sweep[{o.k, o.planned}];
        cell.first += 1;
        if (o.got == o.planned) cell.second += 1;
        else {
            ++plan_miss;
            if (plan_miss <= 12)
                std::printf("PROBE PLAN MISS k=%d planned=%d got=%d pos=%lld\n", o.k, o.planned, o.got,
                            (long long) o.pos0);
        }
    }
    std::printf("probe outcome sweep (k, planned -> runs, accepted_as_planned):\n");
    for (const auto& e : sweep)
        std::printf("  k=%d planned=%d runs=%d accepted_as_planned=%d\n", e.first.first, e.first.second,
                    e.second.first, e.second.second);
    std::printf("probe runs %lld  plan_miss %lld\n", (long long) outcomes.size(), (long long) plan_miss);

    // The state comparison: save_state of the baseline stream against save_state of the spec stream.  The blob
    // is gdn_state | gdn_conv | ple_hist | per-QSA indexer running state | ple_prev[2] | pos_next.  sb_bytes was
    // read while phase A's streams were still bound.

    std::vector<uint8_t> sa((size_t) sb_bytes), sb((size_t) sb_bytes);
    // save_state tiles its block gdn_state | gdn_conv | ple_hist | per-QSA indexer running state | ple_prev[2] |
    // pos_next, and gdn_bytes ALONE covers the first two, so the tile sizes come from the field accessors.
    const int64_t n_state = hook.state_gdn_state_bytes(), n_conv = hook.state_gdn_conv_bytes(),
                  n_ple = hook.state_ple_bytes(), n_idx = hook.state_idx_bytes();
    // The posture's verdict is accumulated across streams and gated once, in the clause table below, so a
    // clause appears exactly once in the log with its BINDING/REPORTED status next to its number.
    bool all_ple_exact = true, all_posnext_exact = true, all_posout_exact = true, all_state_ok = true;
    double worst_rel_max = 0.0, max_norm_ratio = 0.0;
    int64_t nonfinite = 0;
    if (n_state + n_conv + n_ple + n_idx + 3 * (int64_t) sizeof(int64_t) != sb_bytes) {
        std::printf("STATE TILE MISMATCH %lld + %lld + %lld + %lld + 24 != %lld\n",
                    (long long) n_state, (long long) n_conv, (long long) n_ple, (long long) n_idx,
                    (long long) sb_bytes);
        ++g_failures;
    }
    auto bf2f = [](uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; };
    for (int64_t st_i = 0; st_i < n_p; ++st_i) {
        int64_t pos_a = saved_a_pos[(size_t) st_i], pos_b = -1;
        // Phase A's stream is already released, so its side of the comparison is the host snapshot taken when
        // phase A ended - the same save_state byte set, at the same step.
        sa = saved_a[(size_t) st_i];
        if (sa.size() != sb.size()) { std::printf("save_state A snapshot size moved\n"); return 2; }
        if (!hook.save_state(st_i + n_p, sb.data(), &pos_b, ex.stream())) { std::printf("save_state B failed\n"); return 2; }
        if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("save sync\n"); return 2; }
        double worst_rel = 0.0;
        size_t at = 0;
        // exact_diff counts BIT differences (a float compare would call NaN != NaN a mismatch); rel_L2 is the
        // tolerance the gate names, and it is only meaningful where the two sides are not already bit-equal.
        auto cmp_block = [&](int64_t bytes, const char* name, bool bf16) {
            double n2 = 0.0, d2 = 0.0, s2 = 0.0;
            int64_t exact_diff = 0, first_at = -1;
            int64_t total = 0;
            if (bf16) {
                const uint16_t* ba = (const uint16_t*) (sa.data() + at);
                const uint16_t* bb = (const uint16_t*) (sb.data() + at);
                total = bytes / 2;
                for (int64_t i = 0; i < bytes / 2; ++i) {
                    if (ba[i] != bb[i]) { ++exact_diff; if (first_at < 0) first_at = i; }
                    const double x = bf2f(ba[i]), y = bf2f(bb[i]);
                    n2 += (x - y) * (x - y); d2 += x * x; s2 += y * y;
                    if (!(x == x) || !(y == y) || std::isinf(x) || std::isinf(y)) ++nonfinite;
                }
            } else {
                const uint32_t* ua = (const uint32_t*) (sa.data() + at);
                const uint32_t* ub = (const uint32_t*) (sb.data() + at);
                const float* fa = (const float*) (sa.data() + at);
                const float* fb = (const float*) (sb.data() + at);
                total = bytes / 4;
                for (int64_t i = 0; i < bytes / 4; ++i) {
                    if (ua[i] != ub[i]) { ++exact_diff; if (first_at < 0) first_at = i; }
                    const double x = fa[i], y = fb[i];
                    if (x == x && y == y) { n2 += (x - y) * (x - y); d2 += x * x; }
                    else ++nonfinite;
                    s2 += y * y;
                    if (std::isinf(x) || std::isinf(y)) ++nonfinite;
                }
            }
            const double rel = d2 > 0 ? std::sqrt(n2 / d2) : (n2 > 0 ? 1.0 : 0.0);
            worst_rel = std::max(worst_rel, rel);
            // The norms, not just the distance: once the two streams follow different token paths their states
            // are independent draws, and two uncorrelated equal-norm states sit at rel_L2 = sqrt(2) = 1.414.
            // So rel_L2 alone cannot tell "the state blew up" from "the trajectory diverged" - the norm ratio
            // can, and it is the clause the c2b-k8 posture calls BOUNDED.
            const double ref_n = std::sqrt(d2), spec_n = std::sqrt(s2);
            const double ratio = ref_n > 0 ? spec_n / ref_n : (spec_n > 0 ? 1e30 : 1.0);
            max_norm_ratio = std::max(max_norm_ratio, ratio);
            std::printf("state s%lld %-14s rel_L2 %.3e  bit_diff %lld  |base| %.3e |spec| %.3e ratio %.3f",
                        (long long) st_i, name, rel, (long long) exact_diff, ref_n, spec_n, ratio);
            // The first element that differs, and which sub-block of the field it sits in.  The state block
            // carries one region per layer, so dividing the offset by the per-layer count names the layer the
            // drift starts in - which is the difference between "the commit is wrong" and "layer 5 inherited a
            // drift layer 4 introduced".  The counts come from the hook, never from a constant: this model is
            // 48 layers at full_attention_interval 4, so 36 GDN units and 12 QSA units (the compiled geometry
            // header says 60 layers, which is a different model), and the PLE region is tiled by its 128
            // history rows.
            if (first_at >= 0) {
                const int64_t nl = std::strstr(name, "qsa") ? hook.n_qsa_layers()
                                 : std::strstr(name, "ple") ? 128
                                 : hook.n_gdn_layers();
                const int64_t per = total / nl;
                std::printf("  first %lld/%lld -> unit %lld", (long long) first_at, (long long) total,
                            (long long) (per > 0 ? first_at / per : -1));
                // How many elements differ in each per-layer unit.  "0 0 0 0 12 40 ..." says where the drift
                // starts and how it grows; a unit that is bit-exact while the one before it drifted is a
                // different story from one that merely drifted by less than its neighbour.
                if (per > 0 && nl <= 256) {
                    std::vector<int64_t> hist((size_t) nl, 0);
                    const int64_t es = bf16 ? 2 : 4;
                    const uint8_t* pa = (const uint8_t*) sa.data() + at;
                    const uint8_t* pb = (const uint8_t*) sb.data() + at;
                    for (int64_t i = 0; i < total; ++i)
                        if (std::memcmp(pa + (size_t) i * es, pb + (size_t) i * es, (size_t) es) != 0)
                            ++hist[(size_t) (i / per)];
                    std::printf("  per-unit:");
                    for (int64_t u = 0; u < nl; ++u) std::printf(" %lld", (long long) hist[(size_t) u]);
                }
            }
            std::printf("\n");
            at += (size_t) bytes;
        };
        cmp_block(n_state, "gdn_state", g_gdn_bf16);
        cmp_block(n_conv, "gdn_conv", false);
        cmp_block(n_ple, "ple_hist", false);
        cmp_block(n_idx, "qsa_indexer", false);
        at = (size_t) (sb_bytes - 3 * sizeof(int64_t));
        int64_t pa, pb;
        std::memcpy(&pa, sa.data() + at, 8); std::memcpy(&pb, sb.data() + at, 8);
        if (pa != pb) all_ple_exact = false;
        std::printf("state s%lld ple_prev[0]: %lld vs %lld %s\n", (long long) st_i, (long long) pa, (long long) pb, pa == pb ? "EXACT" : "DIFF");
        std::memcpy(&pa, sa.data() + at + 8, 8); std::memcpy(&pb, sb.data() + at + 8, 8);
        if (pa != pb) all_ple_exact = false;
        std::printf("state s%lld ple_prev[1]: %lld vs %lld %s\n", (long long) st_i, (long long) pa, (long long) pb, pa == pb ? "EXACT" : "DIFF");
        std::memcpy(&pa, sa.data() + at + 16, 8); std::memcpy(&pb, sb.data() + at + 16, 8);
        if (pa != pb) all_posnext_exact = false;
        std::printf("state s%lld pos_next:    %lld vs %lld %s\n", (long long) st_i, (long long) pa, (long long) pb, pa == pb ? "EXACT" : "DIFF");
        if (pos_a != pos_b) all_posout_exact = false;
        std::printf("state s%lld pos_out:     %lld vs %lld %s\n", (long long) st_i, (long long) pos_a, (long long) pos_b,
                    pos_a == pos_b ? "EXACT" : "DIFF");
        std::printf("probe state s%lld worst_rel_L2 %.3e\n", (long long) st_i, worst_rel);
        worst_rel_max = std::max(worst_rel_max, worst_rel);
        // The state clause by posture.  c2a keeps the fp32 law because its arithmetic IS the n_keep=1 law.
        // c2b-k4 reports the state: at n_keep>1 the baseline truncates once per window, so a smaller distance
        // than the baseline's own is the expected result, not a failure.  c2b-k8 gates BOUNDED instead, which is
        // the norm-ratio test below - no blow-up and no NaN/inf - because a diverged trajectory is not a
        // corrupted state, and rel_L2 near sqrt(2) is the signature of the former, not the latter.
        if (score == kScoreC2A && worst_rel >= 1e-5) all_state_ok = false;
    }

    // ---- the clause table, scored by posture (--spec-score) -----------------------------------------
    // Every clause prints its number next to whether the posture makes it BINDING, so the report packet quotes
    // the harness rather than a transcription of it.  A REPORTED clause still prints its number: the c2b-k8
    // transcript drift is disclosed, not hidden.
    auto clause = [&](const char* name, bool binding, bool ok, const char* detail) {
        std::printf("CLAUSE %-26s %-8s %-44s %s\n", name, binding ? "BINDING" : "REPORTED", detail,
                    binding ? (ok ? "PASS" : "FAIL") : "-");
        if (binding && !ok) ++g_failures;
    };
    char det[160];
    std::snprintf(det, sizeof det, "token_mismatch %lld gen_mismatch %lld (streams %lld x max_new %lld)",
                  (long long) token_mismatch, (long long) gen_mismatch, (long long) n_p, (long long) max_new);
    clause("transcript bit-identical", score != kScoreC2B8, !token_mismatch && !gen_mismatch, det);
    std::snprintf(det, sizeof det, "plan_miss %lld runs %lld", (long long) plan_miss, (long long) outcomes.size());
    clause("plan_miss 0", score != kScoreC2B8, plan_miss == 0, det);
    std::snprintf(det, sizeof det, "worst rel_L2 %.3e", worst_rel_max);
    clause("state rel_L2 < 1e-5", score == kScoreC2A, all_state_ok, det);
    std::snprintf(det, sizeof det, "max |spec|/|base| %.3f, non-finite %lld (uncorrelated equal-norm states "
                                   "sit at 1.414, so <= 2.0 means no blow-up)",
                  max_norm_ratio, (long long) nonfinite);
    clause("state bounded (no blow-up)", score == kScoreC2B8, nonfinite == 0 && max_norm_ratio <= 2.0, det);
    std::snprintf(det, sizeof det, "ple_prev %s", all_ple_exact ? "EXACT on every stream" : "DIFF");
    clause("ple_prev exact", score != kScoreC2B8, all_ple_exact, det);
    std::snprintf(det, sizeof det, "pos_next %s  pos_out %s", all_posnext_exact ? "EXACT" : "DIFF",
                  all_posout_exact ? "EXACT" : "DIFF");
    clause("pos_next/pos_out exact", true, all_posnext_exact && all_posout_exact, det);
    std::snprintf(det, sizeof det, "nan %lld", (long long) nan_total);
    clause("0 NaN", true, nan_total == 0, det);
    std::printf("probe: spec_steps %lld rollbacks %lld token_mismatch %lld gen_mismatch %lld nan %lld  "
                "spec_windows %lld spec_rows %lld commits %lld rollbacks_stat %lld replays %lld  snap_bytes %lld\n",
                (long long) spec_steps, (long long) rollback_steps, (long long) token_mismatch,
                (long long) gen_mismatch, (long long) nan_total,
                (long long) hook.stats().spec_windows, (long long) hook.stats().spec_rows,
                (long long) hook.stats().spec_commits, (long long) hook.stats().spec_rollbacks,
                (long long) hook.stats().spec_replay_rows, (long long) hook.spec_snap_bytes_total());

    for (auto& r : runs) for (PageId p : r.held_new) if (p != kNoPage) kv.release_page(p);
    for (int64_t s = 0; s < n_streams; ++s) hook.unbind_stream(s);
    const int64_t leaks = kv.census().leaks + pool.leak_count();
    std::printf("teardown: leaks %lld (kv %lld pool %lld)\n", (long long) leaks, (long long) kv.census().leaks,
                (long long) pool.leak_count());
    std::snprintf(det, sizeof det, "leaks %lld (kv %lld pool %lld)", (long long) leaks,
                  (long long) kv.census().leaks, (long long) pool.leak_count());
    clause("0 leaks", true, leaks == 0, det);
    std::printf("SPEC VERDICT %s (posture %s, g_failures %d leaks %lld)\n", (g_failures || leaks) ? "FAIL" : "PASS",
                score_name(score), g_failures, (long long) leaks);
    ex.close(); hook.close(); kv.close(); states.close(); pool.close(); mc.close();
    return g_failures || leaks ? 1 : 0;
}

// ============================================================================ §342 M4-A (c4)
// The tap probe: enable_taps(layers) with tap_reference_mode(2), so ONE window feeds both the shipped
// df2_tap_gr capture and the reference capture (gr_write into a scratch row, then hc_mean_streams - the
// fallback the same shipped tap uses where DFlash2 is not linked, verify.cpp:2491-2497).  The two are compared
// per tap layer over a T=8 window (the chunked prompt rows) and a T=1 window (the decode rows).
int tap_probe_mode(const std::string& spec, int64_t max_new, const std::vector<int>& layers, bool hits) {
    std::printf("== M4-A tap probe: streams=[%s] max-new=%lld layers=[", spec.c_str(), (long long) max_new);
    for (size_t i = 0; i < layers.size(); ++i) std::printf("%s%d", i ? "," : "", layers[i]);
    std::printf("] ==\n");
    if (layers.empty()) { std::printf("the layer list is empty\n"); return 2; }
    std::string err;
    std::vector<std::vector<int32_t>> prompts;
    {
        size_t at = 0;
        while (at <= spec.size()) {
            size_t comma = spec.find(',', at);
            const std::string path = spec.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            std::FILE* f = std::fopen(path.c_str(), "rb");
            if (!f) { std::printf("cannot open %s\n", path.c_str()); return 2; }
            std::vector<int32_t> toks;
            long v;
            while (std::fscanf(f, "%ld", &v) == 1) toks.push_back((int32_t) v);
            std::fclose(f);
            if (toks.empty()) { std::printf("%s holds no tokens\n", path.c_str()); return 2; }
            prompts.push_back(std::move(toks));
            if (comma == std::string::npos) break;
            at = comma + 1;
        }
    }
    const int64_t n_streams = (int64_t) prompts.size();

    ModelCore mc;
    ModelCore::Config mcfg;
    mcfg.pack_dir = g_pack_dir;
    mcfg.native_shards = {g_native_gguf, g_ple_gguf};
    mcfg.expert_profile = g_expert_profile;
    if (!mc.open(mcfg, err)) { std::printf("MODEL LOAD FAIL: %s\n", err.c_str()); return 2; }
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    if (!err.empty()) { std::printf("geometry: %s\n", err.c_str()); return 2; }
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    VramPool pool;
    CHECK(pool.open((int64_t) free_b - 640 * MiB, 0, err), "pool open: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 65536, err), "kv open: %s", err.c_str());
    StreamStatePool states;
    CHECK(states.open(kCompiledGeometry, pool, err, g_gdn_bf16), "states open: %s", err.c_str());
    PrefixRadixIndex radix;
    CompositionHook hook;
    CompositionHook::Config hcfg;
    hcfg.gdn_bf16 = g_gdn_bf16;
    hcfg.use_hits = hits;
    hcfg.ple_gguf = g_ple_gguf;
    hcfg.native_gguf = g_native_gguf;
    int64_t max_cells = 0;
    for (auto& p : prompts) max_cells = std::max(max_cells, (int64_t) p.size() + max_new + 64);
    max_cells = (max_cells + 63) / 64 * 64;
    hcfg.max_cells = max_cells;
    if (hits && !mc.open_expert_tier((int64_t) tier_budget_mib(1 << 20) * MiB, tier_reserve_mib(), err))
        { std::printf("EXPERT TIER FAIL: %s\n", err.c_str()); return 3; }
    if (hits && !mc.fill_expert_tier(err))
        { std::printf("EXPERT TIER FILL FAIL: %s\n", err.c_str()); return 3; }
    if (!hook.open(mc, kv, states, hcfg, err)) { std::printf("HOOK OPEN FAIL: %s\n", err.c_str()); return 2; }
    if (!hook.enable_taps(layers, err)) { std::printf("enable_taps FAIL: %s\n", err.c_str()); return 2; }
    hook.tap_reference_mode(2);
    std::printf("taps: bytes %lld (%.1f MiB) ref_bytes %lld\n", (long long) hook.tap_bytes(),
                (double) hook.tap_bytes() / (1024.0 * 1024.0), (long long) hook.tap_bytes());

    WideBatchExecutor ex;
    {
        std::vector<LayerHook*> hs((size_t) kCompiledGeometry.n_layers, &hook);
        CHECK(ex.open((int) kCompiledGeometry.n_layers, hs, err), "executor open: %s", err.c_str());
    }
    struct StreamRun {
        std::vector<int32_t> toks;
        int64_t prompt_len = 0;
        int64_t pos = 0;
        std::vector<PageId> sealed, cur, held_new;
        std::vector<uint64_t> keys;
    };
    std::vector<StreamRun> runs((size_t) n_streams);
    const int64_t n_qsa = kCompiledGeometry.n_qsa_layers();
    for (int64_t s = 0; s < n_streams; ++s) {
        runs[(size_t) s].toks = prompts[(size_t) s];
        runs[(size_t) s].prompt_len = (int64_t) prompts[(size_t) s].size();
        if (!hook.bind_stream(s, {}, err)) { std::printf("bind fail: %s\n", err.c_str()); return 2; }
    }
    auto claim_page = [&](StreamRun& r) -> bool {
        r.cur.assign((size_t) n_qsa, kNoPage);
        for (int64_t q = 0; q < n_qsa; ++q) {
            r.cur[(size_t) q] = kv.alloc_page((int) q);
            if (r.cur[(size_t) q] == kNoPage) return false;
            r.held_new.push_back(r.cur[(size_t) q]);
        }
        return true;
    };
    auto seal_pages = [&](StreamRun& r, int64_t logical) {
        const int32_t* toks = r.toks.data() + logical * geo.page_tokens;
        const uint64_t parent = r.keys.empty() ? 0 : r.keys[(size_t) logical - 1];
        const uint64_t key = PrefixRadixIndex::seal_key(parent, toks, geo.page_tokens);
        r.keys.push_back(key);
        for (int64_t q = 0; q < n_qsa; ++q) {
            bool deduped = false;
            const PageId owner = radix.seal_page(kv, (int) q, key, toks, r.cur[(size_t) q], deduped);
            if (deduped) for (auto& p : r.held_new)
                if (p == r.cur[(size_t) q]) { p = kNoPage; break; }
            r.sealed.push_back(owner);
        }
        r.cur.clear();
    };
    auto push_tables = [&](int64_t s) -> bool {
        StreamRun& r = runs[(size_t) s];
        std::vector<PageId> all = r.sealed;
        for (PageId p : r.cur) all.push_back(p);
        return hook.update_pages(s, all, err);
    };

    struct TapStat { double max_abs = 0.0, norm_sum = 0.0, worst_norm = 0.0; int64_t nan = 0, inf = 0, n = 0; };
    std::vector<TapStat> st_taps(layers.size());
    int64_t win_t1 = 0, win_t8 = 0, rows_seen = 0;
    const int64_t N = kCompiledGeometry.n_embd;
    std::vector<float> ha((size_t) N), hb((size_t) N);
    auto compare_window = [&](int t_key) {
        for (size_t wi = 0; wi < (size_t) t_key; ++wi) {
            const float* a = hook.tap_row(wi);
            const float* b = hook.tap_row_ref(wi);
            if (!a || !b) { std::printf("TAP READ FAIL at row %zu\n", wi); ++g_failures; return; }
            // The capture layout is the shipped one (verify.cpp:2488-2490): row t's taps start at t*n_taps*N and
            // the taps inside the row are n_taps*N apart, so a row's five layers are NOT contiguous.
            const int64_t nt = (int64_t) layers.size();
            for (size_t i = 0; i < layers.size(); ++i) {
                if (cudaMemcpy(ha.data(), a + i * nt * N, (size_t) N * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
                    cudaMemcpy(hb.data(), b + i * nt * N, (size_t) N * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    std::printf("TAP COPY FAIL\n"); ++g_failures; return;
                }
                TapStat& ts = st_taps[i];
                double n2 = 0.0;
                for (int64_t v = 0; v < N; ++v) {
                    const float x = ha[(size_t) v], y = hb[(size_t) v];
                    if (!(x == x) || !(y == y)) { ++ts.nan; continue; }
                    if (x > 1e30f || x < -1e30f || y > 1e30f || y < -1e30f) { ++ts.inf; continue; }
                    const double d = std::fabs((double) x - (double) y);
                    if (d > ts.max_abs) ts.max_abs = d;
                    n2 += (double) x * (double) x;
                    ++ts.n;
                }
                const double nrm = std::sqrt(n2 / (double) N);
                ts.norm_sum += nrm;
                if (nrm > ts.worst_norm) ts.worst_norm = nrm;
            }
            ++rows_seen;
        }
        if (t_key == 1) ++win_t1; else ++win_t8;
    };

    const int64_t total_steps = std::accumulate(prompts.begin(), prompts.end(), (int64_t) 0,
                                                [](int64_t a, const std::vector<int32_t>& p) {
                                                    return std::max(a, (int64_t) p.size());
                                                }) + max_new;
    for (int64_t step = 0; step < total_steps; ++step) {
        std::vector<CompositionHook::WindowRow> wrows;
        std::vector<StepRow> srows;
        for (int64_t s = 0; s < n_streams; ++s) {
            StreamRun& r = runs[(size_t) s];
            if (r.pos >= (int64_t) r.toks.size()) continue;
            // The T arms are window WIDTHS, not rows-per-stream: a window of 8 streams x 8 prompt rows is 64 rows,
            // past kWindowMaxT.  One row per stream, and the width comes from how many streams are in the window:
            // the first windows carry stream 0 alone (the T=1 arm), the rest carry every stream (the T=8 arm).
            if (step < 24 && s != 0) continue;
            int64_t want = 1;
            for (int64_t k = 0; k < want; ++k) {
                const int64_t p = r.pos + k;
                if (p > 0 && p % geo.page_tokens == 0) seal_pages(r, p / geo.page_tokens - 1);
                if (p % geo.page_tokens == 0 && !claim_page(r)) {
                    std::printf("POOL REFUSED a page at stream %lld pos %lld\n", (long long) s, (long long) p);
                    return 3;
                }
                CompositionHook::WindowRow w;
                w.stream_id = s; w.token = r.toks[(size_t) p]; w.pos = p; w.first = (p == 0);
                wrows.push_back(w);
                StepRow sr; sr.stream_id = s; sr.tokens = 1; sr.prefix_cells = p; sr.decode = true;
                srows.push_back(sr);
            }
            if (!push_tables(s)) { std::printf("tables: %s\n", err.c_str()); return 2; }
        }
        if (wrows.empty()) break;
        const int t_key = (int) wrows.size();
        StepBatch batch; batch.rows = srows;
        if (!hook.begin_window(wrows, ex.stream(), err)) { std::printf("begin_window: %s\n", err.c_str()); return 2; }
        WideBatchExecutor::Stats st;
        if (!ex.run(batch, StreamDeviceTable{}, st, err)) { std::printf("run: %s\n", err.c_str()); return 2; }
        if (!hook.finish_window(wrows, ex.stream(), err)) { std::printf("finish_window: %s\n", err.c_str()); return 2; }
        if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("sync\n"); return 2; }
        compare_window(t_key);
        std::vector<float> row((size_t) kCompiledGeometry.n_vocab);
        for (size_t i = 0; i < wrows.size(); ++i) {
            const float* lg = hook.logits_row(i);
            if (!lg) { std::printf("no logits for row %zu\n", i); return 2; }
            cudaMemcpy(row.data(), lg, (size_t) kCompiledGeometry.n_vocab * 4, cudaMemcpyDeviceToHost);
            int64_t best = 0; float bv = row[0];
            for (int64_t v = 1; v < kCompiledGeometry.n_vocab; ++v)
                if (row[(size_t) v] > bv) { bv = row[(size_t) v]; best = v; }
            StreamRun& r = runs[(size_t) wrows[i].stream_id];
            if (r.pos + 1 >= (int64_t) r.toks.size() && r.pos + 1 < total_steps) r.toks.push_back((int32_t) best);
            ++r.pos;
        }
    }

    std::printf("tap table (df2_tap_gr vs gr_write+hc_mean_streams, same window):\n");
    std::printf("  layer  rows  max_abs_diff   nan  inf   rms_norm   max_norm\n");
    for (size_t i = 0; i < layers.size(); ++i) {
        const TapStat& ts = st_taps[i];
        std::printf("  %5d  %5lld  %.3e  %6lld %5lld  %.4f  %.4f\n", layers[i], (long long) rows_seen,
                    ts.max_abs, (long long) ts.nan, (long long) ts.inf,
                    rows_seen ? ts.norm_sum / (double) rows_seen : 0.0, ts.worst_norm);
        if (ts.max_abs >= 1e-5 || ts.nan || ts.inf || ts.n == 0 || ts.worst_norm <= 0.0) ++g_failures;
    }
    std::printf("tap: windows T=1 %lld  T=8 %lld  rows %lld  launches %lld  tap_bytes %lld\n",
                (long long) win_t1, (long long) win_t8, (long long) rows_seen,
                (long long) hook.stats().tap_launches, (long long) hook.tap_bytes());
    if (win_t1 == 0 || win_t8 == 0) { std::printf("TAP PROBE: a T arm never ran\n"); ++g_failures; }

    for (auto& r : runs) for (PageId p : r.held_new) if (p != kNoPage) kv.release_page(p);
    for (int64_t s = 0; s < n_streams; ++s) hook.unbind_stream(s);
    const int64_t leaks = kv.census().leaks + pool.leak_count();
    std::printf("teardown: leaks %lld (kv %lld pool %lld)\n", (long long) leaks, (long long) kv.census().leaks,
                (long long) pool.leak_count());
    std::printf("TAP VERDICT %s (g_failures %d leaks %lld)\n", (g_failures || leaks) ? "FAIL" : "PASS",
                g_failures, (long long) leaks);
    ex.close(); hook.close(); kv.close(); states.close(); pool.close(); mc.close();
    return g_failures || leaks ? 1 : 0;
}

// ------------------------------------------------- §343 M4-2: the DFlash2 draft probe (gate 3 d1/d2/d3)
//
// One process, the real pack, the real target head.  d1 is the drafter's own census (VRAM, captured-graph
// spin nodes, ms/round, mean_acc at temp 0) and rides inside the d2 run.  d2 is the lossless proof in fp32:
// the SAME prompt at the SAME seed runs k=1 and spec, and the transcripts must be bit-identical (64/64) at
// temp 0 AND at temp 0.2, with the final state within rel_L2 1e-5.  d3 is the bf16 sanity posture: no token
// identity is claimed there (the §342 window-truncation law), only 0 NaN, exact pos_next/pos_out, a bounded
// state norm ratio, and mean_acc >= 2.0.  Which clauses BIND depends on --gdn-state: fp32 scores d1+d2,
// bf16 scores d1+d3; the other family prints as REPORTED.
//
// The drafts are the drafter's own (no planned corruption, no conf truncation: kd = min(--spec-k, 7)), so
// mean_acc measures the real acceptance rate the gate names.  The verify sampler is the serve sampler's
// arithmetic (argmax at temp 0; temperature softmax with one uniform draw per EMITTED token at temp > 0),
// and both phases draw from identically seeded rngs in the same order, which is what makes the temp-0.2
// comparison bit-reproducible rather than merely similar.
//
// Page law (the §342 M4-A ruling): every page a window touches is claimed BEFORE the run and the table is
// pushed once; pages are never sealed mid-window here, so a spec window may cross a 64-token page boundary -
// the mid-window crossing the ledger keeps OUT of serve is tested HERE, deliberately.
int dflash2_probe_mode(const std::string& spec, int64_t gen, const std::string& pack_path,
                       const std::string& vocab_path, int kdraft, bool hits) {
    std::printf("== M4-2 dflash2 probe: pack=%s gen=%lld k_draft=%d vocab=%s ==\n", pack_path.c_str(),
                (long long) gen, kdraft, vocab_path.empty() ? "native" : vocab_path.c_str());
    if (pack_path.empty()) { std::printf("--dflash2-probe wants --dflash2-pack <DF2P pack>\n"); return 2; }
    if (kdraft < 1 || kdraft > 7) { std::printf("--spec-k for this probe must be 1..7\n"); return 2; }
    std::string err;
    std::vector<std::vector<int32_t>> prompts;
    {
        size_t at = 0;
        while (at <= spec.size()) {
            size_t comma = spec.find(',', at);
            const std::string path = spec.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            std::FILE* f = std::fopen(path.c_str(), "rb");
            if (!f) { std::printf("cannot open %s\n", path.c_str()); return 2; }
            std::vector<int32_t> toks;
            long v;
            while (std::fscanf(f, "%ld", &v) == 1) toks.push_back((int32_t) v);
            std::fclose(f);
            if (toks.empty()) { std::printf("%s holds no tokens\n", path.c_str()); return 2; }
            prompts.push_back(std::move(toks));
            if (comma == std::string::npos) break;
            at = comma + 1;
        }
    }
    const int64_t n_p = (int64_t) prompts.size();

    size_t free_start = 0, total_b = 0;
    cudaMemGetInfo(&free_start, &total_b);

    // The whole open/run/close lives in one scope so the leak clause can measure the card AFTER every
    // destructor has run: free-after must come back to free-before within CUDA's own noise.
    int probe_rc = 0;
    {
        ModelCore mc;
        ModelCore::Config mcfg;
        mcfg.pack_dir = g_pack_dir;
        mcfg.native_shards = {g_native_gguf, g_ple_gguf};
        mcfg.expert_profile = g_expert_profile;
        if (!mc.open(mcfg, err)) { std::printf("MODEL LOAD FAIL: %s\n", err.c_str()); return 2; }

        // The drafter opens BEFORE the pool budget is read, exactly like serve: its VRAM is priced in, not
        // discovered late.
        hydragen::Dflash2Drafter drafter;
        const double tc0 = now_ms();
        if (!drafter.load(pack_path, 0, err)) { std::printf("DRAFTER LOAD FAIL: %s\n", err.c_str()); return 3; }
        if (!drafter.bind_native(mc.embed(), mc.head(), (int64_t) kCompiledGeometry.n_vocab, err)) {
            std::printf("DRAFTER BIND FAIL: %s\n", err.c_str());
            return 3;
        }
        if (!vocab_path.empty() && !drafter.bind_vocab(vocab_path, err)) {
            std::printf("DRAFTER VOCAB BIND FAIL: %s\n", err.c_str());
            return 3;
        }
        if (!drafter.prepare(err)) { std::printf("DRAFTER PREPARE FAIL: %s\n", err.c_str()); return 3; }
        std::printf("dflash2 drafter: layers=%d hidden=%d vram=%lld MiB head=%s graphs=%lld wait_nodes=%lld "
                    "capture=%.1f ms load+capture=%.1f ms\n",
                    (int) drafter.tap_layers().size(), drafter.hidden(), (long long) (drafter.vram_bytes() >> 20),
                    vocab_path.empty() ? "native" : "vocab", (long long) drafter.graph_nodes,
                    (long long) drafter.graph_wait_nodes, drafter.ms_capture, now_ms() - tc0);

        const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
        if (!err.empty()) { std::printf("geometry: %s\n", err.c_str()); return 2; }
        size_t free_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        VramPool pool;
        CHECK(pool.open((int64_t) free_b - 640 * MiB, 0, err), "pool open: %s", err.c_str());
        PagedKvPool kv;
        CHECK(kv.open(geo, pool, 65536, err), "kv open: %s", err.c_str());
        StreamStatePool states;
        CHECK(states.open(kCompiledGeometry, pool, err, g_gdn_bf16), "states open: %s", err.c_str());

        CompositionHook hook;
        CompositionHook::Config hcfg;
        hcfg.gdn_bf16 = g_gdn_bf16;
        hcfg.use_hits = hits;
        hcfg.spec_invariant_pool = true;
        hcfg.ple_gguf = g_ple_gguf;
        hcfg.native_gguf = g_native_gguf;
        int64_t max_cells = 0;
        for (auto& p : prompts) max_cells = std::max(max_cells, (int64_t) p.size() + gen + 128);
        max_cells = (max_cells + 63) / 64 * 64;
        hcfg.max_cells = max_cells;
        if (hits && !mc.open_expert_tier((int64_t) tier_budget_mib(1 << 20) * MiB, tier_reserve_mib(), err))
            { std::printf("EXPERT TIER FAIL: %s\n", err.c_str()); return 3; }
        if (hits && !mc.fill_expert_tier(err))
            { std::printf("EXPERT TIER FILL FAIL: %s\n", err.c_str()); return 3; }
        if (!hook.open(mc, kv, states, hcfg, err)) { std::printf("HOOK OPEN FAIL: %s\n", err.c_str()); return 2; }
        if (!hook.enable_taps(drafter.tap_layers(), err)) { std::printf("ENABLE TAPS FAIL: %s\n", err.c_str()); return 2; }
        WideBatchExecutor ex;
        {
            std::vector<LayerHook*> hs((size_t) kCompiledGeometry.n_layers, &hook);
            CHECK(ex.open((int) kCompiledGeometry.n_layers, hs, err), "executor open: %s", err.c_str());
        }
        const int64_t n_vocab = kCompiledGeometry.n_vocab;
        const int64_t n_qsa = (int64_t) kCompiledGeometry.n_qsa_layers();

        struct PhaseResult {
            std::vector<int32_t> gen;
            std::vector<uint8_t> state;
            int64_t pos_out = -1, pos_next = -999;
            int64_t n_state = 0, n_conv = 0, n_ple = 0, n_idx = 0;
            int64_t rounds = 0, proposed = 0, accepted = 0, nan = 0, draft_fails = 0;
            double draft_ms = 0.0;
            bool ok = false;
        };

        std::vector<float> lrow((size_t) n_vocab);
        std::vector<double> pr((size_t) n_vocab);
        auto sample = [&](const float* lg, double temp, std::mt19937_64& rng, int64_t& nan,
                          int32_t& out) -> bool {
            if (!lg) return false;
            if (cudaMemcpy(lrow.data(), lg, (size_t) n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
                return false;
            if (temp <= 0.0) {
                int32_t best = 0;
                float bv = -std::numeric_limits<float>::infinity();
                for (int64_t v = 0; v < n_vocab; ++v) {
                    if (std::isnan(lrow[(size_t) v])) { ++nan; continue; }
                    if (lrow[(size_t) v] > bv) { bv = lrow[(size_t) v]; best = (int32_t) v; }
                }
                out = best;
                return true;
            }
            float mx = -std::numeric_limits<float>::infinity();
            for (int64_t v = 0; v < n_vocab; ++v) {
                if (std::isnan(lrow[(size_t) v])) { ++nan; continue; }
                if (lrow[(size_t) v] > mx) mx = lrow[(size_t) v];
            }
            double sum = 0.0;
            for (int64_t v = 0; v < n_vocab; ++v) {
                const double x = std::isnan(lrow[(size_t) v])
                                     ? 0.0 : std::exp(((double) lrow[(size_t) v] - (double) mx) / temp);
                pr[(size_t) v] = x;
                sum += x;
            }
            std::uniform_real_distribution<double> u(0.0, 1.0);
            const double x = u(rng) * sum;
            double c = 0.0;
            int32_t pick = (int32_t) (n_vocab - 1);
            for (int64_t v = 0; v < n_vocab; ++v) { c += pr[(size_t) v]; if (c >= x) { pick = (int32_t) v; break; } }
            out = pick;
            return true;
        };

        // One phase on one stream id: prefill windows (chunk 16), then decode to `gen` tokens, k=1 or spec.
        auto run_phase = [&](int64_t sid, const std::vector<int32_t>& prompt, double temp, uint64_t seed,
                             bool use_spec, PhaseResult& R) -> bool {
            R = PhaseResult{};
            if (!hook.bind_stream(sid, {}, err)) { std::printf("bind fail: %s\n", err.c_str()); return false; }
            struct Run {
                std::vector<int32_t> toks;
                int64_t prompt_len = 0, pos = 0;
                std::vector<std::vector<PageId>> pages;
                std::vector<PageId> held_new;
            } r;
            r.toks = prompt;
            r.prompt_len = (int64_t) prompt.size();
            const int64_t gen_limit = r.prompt_len + gen;
            auto ensure_page = [&](int64_t logical) -> bool {
                for (int64_t l = (int64_t) r.pages.size(); l <= logical; ++l) {
                    std::vector<PageId> pg((size_t) n_qsa, kNoPage);
                    for (int64_t q = 0; q < n_qsa; ++q) {
                        pg[(size_t) q] = kv.alloc_page((int) q);
                        if (pg[(size_t) q] == kNoPage) return false;
                        r.held_new.push_back(pg[(size_t) q]);
                    }
                    r.pages.push_back(std::move(pg));
                }
                return true;
            };
            auto push_tables = [&]() -> bool {
                std::vector<PageId> all;
                for (auto& pg : r.pages) for (PageId p : pg) all.push_back(p);
                return hook.update_pages(sid, all, err);
            };
            std::mt19937_64 rng(seed);
            int df_src_row = -1, df_src_n = 0;
            int64_t df_src_pos = -1;
            if (use_spec) drafter.begin_turn(r.toks.data(), r.prompt_len);
            while (r.pos < (int64_t) r.toks.size() && r.pos + 1 < gen_limit) {
                const int64_t pos0 = r.pos;
                int kd = 0;
                int32_t drafts[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (use_spec && df_src_n >= 1 && df_src_pos + df_src_n == pos0) {
                    int32_t dtmp[8];
                    float ptmp[8];
                    const double t0 = now_ms();
                    bool okd = drafter.draft_launch(hook.tap_row(df_src_row), df_src_n, df_src_pos,
                                                    r.toks[pos0], err);
                    if (okd) okd = drafter.draft_finish(dtmp, ptmp, err);
                    R.draft_ms += now_ms() - t0;
                    if (okd) {
                        ++R.rounds;
                        kd = std::min(kdraft, (int) drafter.ndraft());
                        for (int j = 0; j < kd; ++j) {
                            if (dtmp[j] < 0) { kd = j; break; }
                            drafts[j] = dtmp[j];
                        }
                        R.proposed += kd;
                    } else {
                        if (R.draft_fails < 4) std::printf("  draft FAIL pos %lld: %s\n", (long long) pos0, err.c_str());
                        ++R.draft_fails;
                        err.clear();
                    }
                }
                // §342 stop law: the last row that can still PRODUCE a counted token sits at gen_limit-2,
                // so both the k=1 and the spec phase end with pos_next == gen_limit-1.  Capping the last
                // row at gen_limit-1 instead lets a fully accepted final round land one cell further, and
                // the state comparison then walks two different steps.
                if (pos0 + kd > gen_limit - 2) kd = (int) std::max<int64_t>(0, gen_limit - 2 - pos0);
                for (int64_t l = pos0 / geo.page_tokens; l <= (pos0 + kd) / geo.page_tokens; ++l)
                    if (!ensure_page(l)) { std::printf("POOL REFUSED (page)\n"); return false; }
                if (!push_tables()) { std::printf("update_pages fail: %s\n", err.c_str()); return false; }
                std::vector<CompositionHook::WindowRow> wrows;
                std::vector<StepRow> srows;
                wrows.reserve((size_t) kd + 1);
                srows.reserve((size_t) kd + 1);
                // The anchor joins the run only when there IS a run: a lone speculative row would set
                // spec_pending and the kd==0 path never commits it.
                wrows.push_back({sid, r.toks[pos0], pos0, pos0 == 0, true, kd >= 1});
                for (int j = 0; j < kd; ++j)
                    wrows.push_back({sid, drafts[j], pos0 + 1 + j, false, true, true});
                // One StepRow for the whole run (§342 phase-B law): kd+1 cells from pos0.
                { StepRow sr; sr.stream_id = sid; sr.tokens = kd + 1; sr.prefix_cells = pos0; sr.decode = true;
                  srows.push_back(sr); }
                if (!hook.begin_window(wrows, ex.stream(), err)) { std::printf("begin_window fail: %s\n", err.c_str()); return false; }
                StepBatch batch; batch.rows = srows;
                WideBatchExecutor::Stats st;
                if (!ex.run(batch, StreamDeviceTable{}, st, err)) { std::printf("run fail: %s\n", err.c_str()); return false; }
                if (!hook.finish_window(wrows, ex.stream(), err)) { std::printf("finish_window fail: %s\n", err.c_str()); return false; }
                if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("window sync\n"); return false; }
                int n_keep = 1;
                std::vector<int32_t> emitted;
                bool bad = false;
                for (int j = 0; j <= kd; ++j) {
                    int32_t t = -1;
                    if (!sample(hook.logits_row((size_t) j), temp, rng, R.nan, t)) { bad = true; break; }
                    // Row j's input was verified by the previous iteration; t is the true token at
                    // pos0+j+1.  Keep it, and stop only when it disagrees with the draft that fed row j+1
                    // - the exact formulation of serve's run_spec_window (distribution-preserving verify).
                    emitted.push_back(t);
                    n_keep = j + 1;
                    if (j < kd && t != drafts[j]) break;
                }
                if (bad) { std::printf("logits/sample fail\n"); return false; }
                if (kd > 0) {
                    if (!hook.commit_speculative(sid, n_keep, ex.stream(), err)) { std::printf("commit_speculative fail: %s\n", err.c_str()); return false; }
                    if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("commit sync\n"); return false; }
                }
                for (size_t j = 0; j < emitted.size(); ++j) {
                    const int64_t at = pos0 + 1 + (int64_t) j;
                    if (at >= r.prompt_len && at < gen_limit) R.gen.push_back(emitted[j]);
                    if (at < (int64_t) r.toks.size()) r.toks[(size_t) at] = emitted[j];
                    else r.toks.push_back(emitted[j]);
                }
                r.pos = pos0 + n_keep;
                if (use_spec) {
                    drafter.note_tokens(emitted.data(), (int) emitted.size(), pos0 + 1);
                    R.accepted += n_keep;
                    df_src_row = 0;
                    df_src_n = n_keep;
                    df_src_pos = pos0;
                    if (kd == 0) {   // the k=1 rows just run enter the ring; a spec window's rows ride the next draft
                        if (!drafter.context_from_dev(hook.tap_row(0), 1, pos0, err)) {
                            std::printf("  ctx feed FAIL pos %lld: %s\n", (long long) pos0, err.c_str());
                            err.clear();
                        }
                        df_src_row = 0;
                        df_src_n = 1;
                        df_src_pos = pos0;
                    }
                }
                if (use_spec && kd > 0) { /* nothing else: the committed rows are the next draft's block input */ }
            }
            if (use_spec && !r.toks.empty()) { /* transcript kept for the next turn's LCP; phases here are single-turn */ }
            R.state.resize((size_t) hook.state_bytes(sid));
            if (!hook.save_state(sid, R.state.data(), &R.pos_out, ex.stream())) { std::printf("save_state fail\n"); return false; }
            if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("state sync\n"); return false; }
            R.n_state = hook.state_gdn_state_bytes();
            R.n_conv = hook.state_gdn_conv_bytes();
            R.n_ple = hook.state_ple_bytes();
            R.n_idx = hook.state_idx_bytes();
            if (R.state.size() >= 8) std::memcpy(&R.pos_next, R.state.data() + R.state.size() - 8, 8);
            hook.unbind_stream(sid);
            for (PageId p : r.held_new) if (p != kNoPage) kv.release_page(p);
            R.ok = true;
            return true;
        };

        // Accumulators across prompts, scored once at the bottom.
        int64_t t0_match = 0, t0_total = 0, t02_match = 0, t02_total = 0;
        int64_t nan_all = 0, rounds_t0 = 0, proposed_t0 = 0, accepted_t0 = 0;
        int64_t rounds_t02 = 0, accepted_t02 = 0, draft_fails = 0;
        int64_t posnext_exact = 1, posout_exact = 1;
        double worst_rel = 0.0, worst_norm_ratio = 0.0, draft_ms_t0 = 0.0, draft_ms_all = 0.0;
        const uint64_t kSeed = 0x5EED1234ull;
        for (int64_t i = 0; i < n_p; ++i) {
            std::printf("-- prompt %lld (%lld tokens)\n", (long long) i, (long long) prompts[(size_t) i].size());
            PhaseResult A, B, C, D;
            // Fresh stream ids per phase AND per prompt: the hook keeps pos_next for a stream id across
            // unbind/rebind (the §342 probe ran phase B on a different id for the same reason), and a
            // speculative window must be contiguous from pos_next.
            if (!run_phase(4 * i + 0, prompts[(size_t) i], 0.0, 0, false, A)) return 3;
            if (!run_phase(4 * i + 1, prompts[(size_t) i], 0.0, 0, true, B)) return 3;
            if (!run_phase(4 * i + 2, prompts[(size_t) i], 0.2, kSeed, false, C)) return 3;
            if (!run_phase(4 * i + 3, prompts[(size_t) i], 0.2, kSeed, true, D)) return 3;
            auto cmp = [&](const PhaseResult& X, const PhaseResult& Y, const char* tag) {
                if (X.state.size() != Y.state.size()) { std::printf("STATE SIZE %s\n", tag); ++g_failures; return; }
                // The real walk: offsets in tile order.
                size_t at = 0;
                auto walk = [&](int64_t bytes, bool bf16, const char* name) {
                    double na = 0.0, nb = 0.0, d2 = 0.0;
                    for (int64_t e = 0; e < (bf16 ? bytes / 2 : bytes / 4); ++e) {
                        double a, b;
                        if (bf16) {
                            uint16_t ua = *(const uint16_t*) (X.state.data() + at + (size_t) e * 2);
                            uint16_t ub = *(const uint16_t*) (Y.state.data() + at + (size_t) e * 2);
                            uint32_t fa = (uint32_t) ua << 16, fb = (uint32_t) ub << 16;
                            float x, y;
                            std::memcpy(&x, &fa, 4);
                            std::memcpy(&y, &fb, 4);
                            a = x; b = y;
                        } else {
                            float x, y;
                            std::memcpy(&x, X.state.data() + at + (size_t) e * 4, 4);
                            std::memcpy(&y, Y.state.data() + at + (size_t) e * 4, 4);
                            a = x; b = y;
                        }
                        na += a * a;
                        nb += b * b;
                        d2 += (a - b) * (a - b);
                    }
                    const double rel = nb > 0 ? std::sqrt(d2 / nb) : (d2 > 0 ? 1.0 : 0.0);
                    const double ra = std::sqrt(na), rb = std::sqrt(nb);
                    const double ratio = (ra > 0 && rb > 0) ? std::max(ra / rb, rb / ra) : (ra == rb ? 1.0 : 9.9);
                    if (rel > worst_rel) worst_rel = rel;
                    if (ratio > worst_norm_ratio) worst_norm_ratio = ratio;
                    if (rel > 1e-5 || ratio > 1.05)
                        std::printf("  %s %s rel_L2 %.3e norm_ratio %.4f\n", tag, name, rel, ratio);
                    at += (size_t) bytes;
                };
                walk(Y.n_state, g_gdn_bf16, "gdn_state");
                walk(Y.n_conv, false, "gdn_conv");
                walk(Y.n_ple, false, "ple_hist");
                walk(Y.n_idx, false, "idx");
                if (X.pos_next != Y.pos_next) {
                    posnext_exact = 0;
                    std::printf("  %s POS_NEXT %lld vs %lld\n", tag, (long long) X.pos_next, (long long) Y.pos_next);
                }
                if (X.pos_out != Y.pos_out) {
                    posout_exact = 0;
                    std::printf("  %s POS_OUT %lld vs %lld\n", tag, (long long) X.pos_out, (long long) Y.pos_out);
                }
            };
            cmp(A, B, "t0");
            cmp(C, D, "t0.2");
            for (size_t j = 0; j < A.gen.size() && j < B.gen.size(); ++j)
                if (A.gen[j] == B.gen[j]) ++t0_match;
            t0_total += (int64_t) std::min(A.gen.size(), B.gen.size());
            for (size_t j = 0; j < C.gen.size() && j < D.gen.size(); ++j)
                if (C.gen[j] == D.gen[j]) ++t02_match;
            t02_total += (int64_t) std::min(C.gen.size(), D.gen.size());
            if (A.gen.size() != B.gen.size() || C.gen.size() != D.gen.size()) {
                std::printf("  GEN LEN MISMATCH t0 %zu/%zu t0.2 %zu/%zu\n", A.gen.size(), B.gen.size(),
                            C.gen.size(), D.gen.size());
            }
            nan_all += A.nan + B.nan + C.nan + D.nan;
            draft_fails += B.draft_fails + D.draft_fails;
            rounds_t0 += B.rounds;
            proposed_t0 += B.proposed;
            accepted_t0 += B.accepted;
            rounds_t02 += D.rounds;
            accepted_t02 += D.accepted;
            draft_ms_t0 += B.draft_ms;
            draft_ms_all += B.draft_ms + D.draft_ms;
            std::printf("  t0: gen %zu/%zu match %lld | t0.2: gen %zu/%zu match %lld | spec rounds %lld/%lld acc %lld/%lld\n",
                        A.gen.size(), B.gen.size(), (long long) t0_match, C.gen.size(), D.gen.size(),
                        (long long) t02_match, (long long) B.rounds, (long long) D.rounds,
                        (long long) B.accepted, (long long) D.accepted);
        }

        const int64_t vram_mib = (int64_t) (drafter.vram_bytes() >> 20);
        const double mean_acc_t0 = rounds_t0 ? (double) accepted_t0 / (double) rounds_t0 : 0.0;
        const double mean_acc_t02 = rounds_t02 ? (double) accepted_t02 / (double) rounds_t02 : 0.0;
        const double ms_per_round = rounds_t0 ? draft_ms_t0 / (double) rounds_t0 : 999.0;
        std::printf("dflash2 census: vram_mib %lld head %s graphs %lld wait_nodes %lld capture_ms %.1f ctx_ms %.1f "
                    "rounds %lld/%lld proposed %lld accepted %lld/%lld mean_acc %.2f/%.2f draft_ms %.1f (%.2f ms/r)\n",
                    (long long) vram_mib, vocab_path.empty() ? "native" : "vocab",
                    (long long) drafter.graph_nodes, (long long) drafter.graph_wait_nodes,
                    drafter.ms_capture, drafter.ms_ctx, (long long) rounds_t0, (long long) rounds_t02,
                    (long long) proposed_t0, (long long) accepted_t0, (long long) accepted_t02,
                    mean_acc_t0, mean_acc_t02, draft_ms_all, ms_per_round);

        // Clause table. BINDING follows the posture: fp32 scores d1+d2, bf16 scores d1+d3.
        const bool fp32 = !g_gdn_bf16;
        auto clause = [&](const char* name, bool pass, bool binding, const char* detail) {
            std::printf("dflash2 clause %-28s %s %s  %s\n", name, pass ? "PASS" : "FAIL",
                        binding ? "BINDING" : "reported", detail);
            if (!pass && binding) ++g_failures;
        };
        char buf[192];
        std::snprintf(buf, sizeof buf, "vram %lld MiB <= 480", (long long) vram_mib);
        clause("d1 vram <= 480 MiB", vram_mib <= 480, true, buf);
        std::snprintf(buf, sizeof buf, "graphs %lld, wait nodes %lld", (long long) drafter.graph_nodes,
                      (long long) drafter.graph_wait_nodes);
        clause("d1 graphs 0 spin nodes", drafter.graph_nodes > 0 && drafter.graph_wait_nodes == 0, true, buf);
        std::snprintf(buf, sizeof buf, "%.2f ms/round <= 3.5 over %lld rounds", ms_per_round, (long long) rounds_t0);
        clause("d1 <= 3.5 ms/round", rounds_t0 > 0 && ms_per_round <= 3.5, true, buf);
        std::snprintf(buf, sizeof buf, "mean_acc(temp0) %.2f >= 2.0", mean_acc_t0);
        clause("d1 mean_acc >= 2.0 (temp0)", rounds_t0 > 0 && mean_acc_t0 >= 2.0, true, buf);
        std::snprintf(buf, sizeof buf, "temp0 %lld/%lld bit-identical (gen %lld)", (long long) t0_match,
                      (long long) t0_total, (long long) gen);
        clause("d2 64/64 tokens temp0", fp32 && t0_total == n_p * gen && t0_match == t0_total, fp32, buf);
        std::snprintf(buf, sizeof buf, "temp0.2 seed %llu: %lld/%lld bit-identical", (unsigned long long) kSeed,
                      (long long) t02_match, (long long) t02_total);
        clause("d2 64/64 tokens temp0.2", fp32 && t02_total == n_p * gen && t02_match == t02_total, fp32, buf);
        std::snprintf(buf, sizeof buf, "worst rel_L2 %.3e < 1e-5", worst_rel);
        clause("d2 rel_L2 < 1e-5", fp32 && worst_rel < 1e-5, fp32, buf);
        std::snprintf(buf, sizeof buf, "NaN %lld", (long long) nan_all);
        clause("d2 0 NaN", fp32 && nan_all == 0, fp32, buf);
        clause("d3 0 NaN", !fp32 && nan_all == 0, !fp32, buf);
        std::snprintf(buf, sizeof buf, "pos_next exact %s, pos_out exact %s", posnext_exact ? "yes" : "NO",
                      posout_exact ? "yes" : "NO");
        clause("d3 exact pos_next", !fp32 && posnext_exact && posout_exact, !fp32, buf);
        std::snprintf(buf, sizeof buf, "worst state norm ratio %.4f <= 1.25", worst_norm_ratio);
        clause("d3 norm ratio <= 1.25", !fp32 && worst_norm_ratio <= 1.25, !fp32, buf);
        std::snprintf(buf, sizeof buf, "mean_acc(temp0.2) %.2f >= 2.0", mean_acc_t02);
        clause("d3 mean_acc >= 2.0 (temp0.2)", !fp32 && rounds_t02 > 0 && mean_acc_t02 >= 2.0, !fp32, buf);
        std::snprintf(buf, sizeof buf, "draft failures %lld", (long long) draft_fails);
        clause("draft launches all succeed", draft_fails == 0, true, buf);

        ex.close();
        hook.close();
        kv.close();
        states.close();
        pool.close();
        mc.close();
        probe_rc = g_failures ? 1 : 0;
    }
    // The leak clause: after every destructor, the card must be back where it started within CUDA's noise.
    size_t free_end = 0, total_end = 0;
    cudaDeviceSynchronize();
    cudaMemGetInfo(&free_end, &total_end);
    {
        const int64_t lost_mib = (int64_t) ((free_start > free_end ? free_start - free_end : 0) >> 20);
        std::printf("dflash2 clause %-28s %s %s  free %zu -> %zu MiB (lost %lld MiB, slack 64)\n", "0 leaks",
                    lost_mib <= 64 ? "PASS" : "FAIL", "BINDING", free_start >> 20, free_end >> 20,
                    (long long) lost_mib);
        if (lost_mib > 64) ++g_failures;
    }
    std::printf("DFLASH2 PROBE %s (g_failures %d)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return probe_rc || g_failures ? 1 : 0;
}

}  // namespace

// ============================================================================ §344 M4-3A gate 3
// sg1 / sg2 / sg3: the speculative-window CUDA graph proofs (--spec-graph-probe --sg 1|2|3).
//
// sg1 (C=1, real DFlash2 drafts, fp32): the same walk the M4-2 probe runs, three times over - the k=1
//       baseline, the SPEC_GRAPH=1 spec walk and the SPEC_GRAPH=0 eager spec walk - at temp 0 AND at temp 0.2
//       with one fixed seed.  The graph path must be bit-identical to BOTH controls: same tokens, same state
//       (rel_L2 < 1e-5, expected exactly 0.000e+00), and the census must show replays > 0 with zero
//       repatch failures and zero wait nodes.
// sg2 (C=4, fp32, no drafter): four streams verified in ONE window, pattern (2,2,2,2) T=8 and the mixed
//       (2,1,2,1) T=6, then the same patterns on a SECOND cohort of four fresh stream ids.  The second cohort
//       is the stream-rebind proof: the same structural key must repatch (values moved) with NO recapture.
//       Drafts here are the baseline walk's own next token, deliberately corrupted on every third round: the
//       drafter's context ring is single-stream by construction (invalidate_ring's own comment says a
//       multi-stream window interrupts a draft lineage), so a 4-stream phase cannot feed it honestly.  A
//       baseline-derived draft is a full-accept worst case for the graph path, and the deliberate corruption
//       puts a rollback - the path that must NOT write state - into the same captured launch list.
// sg3 (C=1, real drafts, bf16 = the shipped default): the mechanism clauses plus mean acceptance >= 2.0.
int spec_graph_probe_mode(const std::string& spec, int64_t gen, const std::string& pack_path,
                          const std::string& vocab_path, int kdraft, int phase, bool hits) {
    if (phase < 1 || phase > 3) { std::printf("--sg wants 1, 2 or 3\n"); return 2; }
    const bool need_drafter = (phase == 1 || phase == 3);
    if (need_drafter && pack_path.empty()) { std::printf("sg1/sg3 want --dflash2-pack <DF2P pack>\n"); return 2; }
    if (need_drafter && (kdraft < 1 || kdraft > 7)) { std::printf("--spec-k for sg1/sg3 must be 1..7\n"); return 2; }
    // sg1 and sg2 score the fp32 law (rel_L2 < 1e-5 against the k=1 walk); sg3 scores the shipped bf16 default.
    g_gdn_bf16 = (phase == 3);
    std::printf("== M4-3A spec-graph probe sg%d: gdn-state=%s gen=%lld k_draft=%d pack=%s ==\n", phase,
                g_gdn_bf16 ? "bf16" : "fp32", (long long) gen, kdraft,
                pack_path.empty() ? "none (baseline-derived drafts)" : pack_path.c_str());
    std::string err;
    std::vector<std::vector<int32_t>> prompts;
    {
        size_t at = 0;
        while (at <= spec.size()) {
            size_t comma = spec.find(',', at);
            const std::string path = spec.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            std::FILE* f = std::fopen(path.c_str(), "rb");
            if (!f) { std::printf("cannot open %s\n", path.c_str()); return 2; }
            std::vector<int32_t> toks;
            long v;
            while (std::fscanf(f, "%ld", &v) == 1) toks.push_back((int32_t) v);
            std::fclose(f);
            if (toks.empty()) { std::printf("%s holds no tokens\n", path.c_str()); return 2; }
            prompts.push_back(std::move(toks));
            if (comma == std::string::npos) break;
            at = comma + 1;
        }
    }
    const int64_t n_p = (int64_t) prompts.size();
    for (int64_t i = 0; i < n_p; ++i)
        std::printf("prompt %lld: %zu tokens (the walk runs to prompt_len + %lld, so it crosses pos 320)\n",
                    (long long) i, prompts[(size_t) i].size(), (long long) gen);

    size_t free_start = 0, total_b = 0;
    cudaMemGetInfo(&free_start, &total_b);

    // 344 round 2: the re-anchored teardown slack and the direct leak clauses read these, and they are
    // captured in the narrower scope that owns kv and pool.  -1 means the teardown block never ran, which
    // fails the clauses loudly rather than passing them by default.
    int64_t kv_leaks = -1, pool_leaks = -1, spec_keys_at_teardown = -1;

    int64_t sg_fail = 0;
    auto clause = [&](bool ok, const char* what) {
        if (!ok) { ++sg_fail; std::printf("  CLAUSE FAIL: %s\n", what); }
    };
    int64_t tok_match = 0, tok_total = 0, nan_all = 0;
    int64_t rounds_all = 0, proposed_all = 0, accepted_all = 0;
    int64_t rep_all = 0, rep2_all = 0, repfail_all = 0, eager_all = 0, spin_all = 0, cap_all = 0, keys_max = 0;
    double worst_rel = 0.0;

    {
        ModelCore mc;
        ModelCore::Config mcfg;
        mcfg.pack_dir = g_pack_dir;
        mcfg.native_shards = {g_native_gguf, g_ple_gguf};
        mcfg.expert_profile = g_expert_profile;
        if (!mc.open(mcfg, err)) { std::printf("MODEL LOAD FAIL: %s\n", err.c_str()); return 2; }

        hydragen::Dflash2Drafter drafter;
        if (need_drafter) {
            if (!drafter.load(pack_path, 0, err)) { std::printf("DRAFTER LOAD FAIL: %s\n", err.c_str()); return 3; }
            if (!drafter.bind_native(mc.embed(), mc.head(), (int64_t) kCompiledGeometry.n_vocab, err)) {
                std::printf("DRAFTER BIND FAIL: %s\n", err.c_str()); return 3;
            }
            if (!vocab_path.empty() && !drafter.bind_vocab(vocab_path, err)) {
                std::printf("DRAFTER VOCAB BIND FAIL: %s\n", err.c_str()); return 3;
            }
            if (!drafter.prepare(err)) { std::printf("DRAFTER PREPARE FAIL: %s\n", err.c_str()); return 3; }
            std::printf("dflash2 drafter: vram=%lld MiB graphs=%lld wait_nodes=%lld\n",
                        (long long) (drafter.vram_bytes() >> 20), (long long) drafter.graph_nodes,
                        (long long) drafter.graph_wait_nodes);
        }

        const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
        if (!err.empty()) { std::printf("geometry: %s\n", err.c_str()); return 2; }
        size_t free_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        VramPool pool;
        CHECK(pool.open((int64_t) free_b - 640 * MiB, 0, err), "pool open: %s", err.c_str());
        PagedKvPool kv;
        CHECK(kv.open(geo, pool, 65536, err), "kv open: %s", err.c_str());
        StreamStatePool states;
        CHECK(states.open(kCompiledGeometry, pool, err, g_gdn_bf16), "states open: %s", err.c_str());

        CompositionHook hook;
        CompositionHook::Config hcfg;
        hcfg.gdn_bf16 = g_gdn_bf16;
        hcfg.use_hits = hits;
        hcfg.spec_invariant_pool = true;
        hcfg.ple_gguf = g_ple_gguf;
        hcfg.native_gguf = g_native_gguf;
        int64_t max_cells = 0;
        for (auto& p : prompts) max_cells = std::max(max_cells, (int64_t) p.size() + gen + 128);
        max_cells = (max_cells + 63) / 64 * 64;
        hcfg.max_cells = max_cells;
        // sg2 walks four streams at once, and the tier's default reserve is what starves that: the refusal
        // printed "pool budget 3654 minted 292 refused_budget 1 | device free 1 MiB", i.e. the pool said no
        // because the tier had taken everything but 640 MiB and four fp32 streams need ~470 MiB of state and
        // ~110 MiB of KV pages beside it.  tier_reserve_mib's own comment names this exact starvation.
        const int64_t tier_reserve = std::max(tier_reserve_mib(), (int64_t) (phase == 2 ? 1152 : 640) * MiB);
        if (hits && !mc.open_expert_tier((int64_t) tier_budget_mib(1 << 20) * MiB, tier_reserve, err))
            { std::printf("EXPERT TIER FAIL: %s\n", err.c_str()); return 3; }
        if (hits && !mc.fill_expert_tier(err))
            { std::printf("EXPERT TIER FILL FAIL: %s\n", err.c_str()); return 3; }
        if (!hook.open(mc, kv, states, hcfg, err)) { std::printf("HOOK OPEN FAIL: %s\n", err.c_str()); return 2; }
        if (need_drafter && !hook.enable_taps(drafter.tap_layers(), err)) {
            std::printf("ENABLE TAPS FAIL: %s\n", err.c_str()); return 2;
        }
        if (!hook.dec_graph_enabled() || !hook.spec_graph_enabled()) {
            std::printf("this probe needs DEC_GRAPH and SPEC_GRAPH both on (HG_DEC_GRAPH / "
                        "HG_SPEC_GRAPH unset or 1); got dec_graph=%d spec_graph=%d\n",
                        (int) hook.dec_graph_enabled(), (int) hook.spec_graph_enabled());
            return 2;
        }
        WideBatchExecutor ex;
        {
            std::vector<LayerHook*> hs((size_t) kCompiledGeometry.n_layers, &hook);
            CHECK(ex.open((int) kCompiledGeometry.n_layers, hs, err), "executor open: %s", err.c_str());
        }
        const int64_t n_vocab = kCompiledGeometry.n_vocab;
        const int64_t n_qsa = (int64_t) kCompiledGeometry.n_qsa_layers();

        struct Cen {
            int64_t cap = 0, rep = 0, rep2 = 0, fail = 0, eager = 0, spin = 0, keys = 0;
            int64_t wins = 0, rows = 0, commits = 0, rolls = 0;
        };
        auto cen = [&]() {
            const auto& s = hook.stats();
            Cen c;
            c.cap = s.spec_graph_captures; c.rep = s.spec_graph_replays; c.rep2 = s.spec_graph_repatches;
            c.fail = s.spec_graph_repatch_failures; c.eager = s.spec_graph_eager_fallbacks;
            c.spin = s.spec_graph_spin_wait_nodes; c.keys = hook.spec_graph_active_keys();
            c.wins = s.spec_windows; c.rows = s.spec_rows; c.commits = s.spec_commits;
            c.rolls = s.spec_rollbacks;
            return c;
        };
        auto show_cen = [&](const char* tag, const Cen& a, const Cen& b) {
            std::printf("  census %s: captures+%lld replays+%lld repatches+%lld repatch_failures+%lld "
                        "eager_fallbacks+%lld spin_wait_nodes+%lld keys=%lld spec_windows+%lld spec_rows+%lld "
                        "spec_commits+%lld spec_rollbacks+%lld\n",
                        tag, (long long) (b.cap - a.cap), (long long) (b.rep - a.rep),
                        (long long) (b.rep2 - a.rep2), (long long) (b.fail - a.fail),
                        (long long) (b.eager - a.eager), (long long) (b.spin - a.spin), (long long) b.keys,
                        (long long) (b.wins - a.wins), (long long) (b.rows - a.rows),
                        (long long) (b.commits - a.commits), (long long) (b.rolls - a.rolls));
            rep_all += b.rep - a.rep; rep2_all += b.rep2 - a.rep2; repfail_all += b.fail - a.fail;
            eager_all += b.eager - a.eager; spin_all += b.spin - a.spin; cap_all += b.cap - a.cap;
            if (b.keys > keys_max) keys_max = b.keys;
        };

        std::vector<float> lrow((size_t) n_vocab);
        std::vector<double> pr((size_t) n_vocab);
        auto sample = [&](const float* lg, double temp, std::mt19937_64& rng, int64_t& nan,
                          int32_t& out) -> bool {
            if (!lg) return false;
            if (cudaMemcpy(lrow.data(), lg, (size_t) n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
                return false;
            if (temp <= 0.0) {
                int32_t best = 0;
                float bv = -std::numeric_limits<float>::infinity();
                for (int64_t v = 0; v < n_vocab; ++v) {
                    if (std::isnan(lrow[(size_t) v])) { ++nan; continue; }
                    if (lrow[(size_t) v] > bv) { bv = lrow[(size_t) v]; best = (int32_t) v; }
                }
                out = best;
                return true;
            }
            float mx = -std::numeric_limits<float>::infinity();
            for (int64_t v = 0; v < n_vocab; ++v) {
                if (std::isnan(lrow[(size_t) v])) { ++nan; continue; }
                if (lrow[(size_t) v] > mx) mx = lrow[(size_t) v];
            }
            double sum = 0.0;
            for (int64_t v = 0; v < n_vocab; ++v) {
                const double x = std::isnan(lrow[(size_t) v])
                                     ? 0.0 : std::exp(((double) lrow[(size_t) v] - (double) mx) / temp);
                pr[(size_t) v] = x;
                sum += x;
            }
            std::uniform_real_distribution<double> u(0.0, 1.0);
            const double x = u(rng) * sum;
            double c = 0.0;
            int32_t pick = (int32_t) (n_vocab - 1);
            for (int64_t v = 0; v < n_vocab; ++v) { c += pr[(size_t) v]; if (c >= x) { pick = (int32_t) v; break; } }
            out = pick;
            return true;
        };

        struct PhaseResult {
            std::vector<int32_t> gen;
            std::vector<uint8_t> state;
            int64_t pos_out = -1, pos_next = -999;
            int64_t n_state = 0, n_conv = 0, n_ple = 0, n_idx = 0;
            int64_t rounds = 0, proposed = 0, accepted = 0, nan = 0;
            bool ok = false;
        };

        // The state tile in tile order: gdn_state (bf16 when the shipped default is on), conv, ple hist, idx.
        auto cmp_state = [&](const PhaseResult& X, const PhaseResult& Y, const char* tag) {
            if (X.state.size() != Y.state.size()) { std::printf("STATE SIZE %s\n", tag); ++sg_fail; return; }
            size_t at = 0;
            auto walk = [&](int64_t bytes, bool bf16, const char* name) {
                double na = 0.0, nb = 0.0, d2 = 0.0;
                for (int64_t e = 0; e < (bf16 ? bytes / 2 : bytes / 4); ++e) {
                    double a, b;
                    if (bf16) {
                        uint16_t ua = *(const uint16_t*) (X.state.data() + at + (size_t) e * 2);
                        uint16_t ub = *(const uint16_t*) (Y.state.data() + at + (size_t) e * 2);
                        uint32_t fa = (uint32_t) ua << 16, fb = (uint32_t) ub << 16;
                        float x, y;
                        std::memcpy(&x, &fa, 4);
                        std::memcpy(&y, &fb, 4);
                        a = x; b = y;
                    } else {
                        float x, y;
                        std::memcpy(&x, X.state.data() + at + (size_t) e * 4, 4);
                        std::memcpy(&y, Y.state.data() + at + (size_t) e * 4, 4);
                        a = x; b = y;
                    }
                    na += a * a; nb += b * b; d2 += (a - b) * (a - b);
                }
                const double rel = nb > 0 ? std::sqrt(d2 / nb) : (d2 > 0 ? 1.0 : 0.0);
                if (rel > worst_rel) worst_rel = rel;
                if (rel > 0.0) std::printf("  %s %s rel_L2 %.3e\n", tag, name, rel);
                at += (size_t) bytes;
            };
            walk(Y.n_state, g_gdn_bf16, "gdn_state");
            walk(Y.n_conv, false, "gdn_conv");
            walk(Y.n_ple, false, "ple_hist");
            walk(Y.n_idx, false, "idx");
            if (X.pos_next != Y.pos_next) {
                ++sg_fail;
                std::printf("  %s POS_NEXT %lld vs %lld\n", tag, (long long) X.pos_next, (long long) Y.pos_next);
            }
            if (X.pos_out != Y.pos_out) {
                ++sg_fail;
                std::printf("  %s POS_OUT %lld vs %lld\n", tag, (long long) X.pos_out, (long long) Y.pos_out);
            }
        };
        auto cmp_tokens = [&](const PhaseResult& X, const PhaseResult& Y, const char* tag, bool binding) {
            if (X.gen.size() != Y.gen.size()) {
                ++sg_fail;
                std::printf("  %s GEN LEN %zu vs %zu\n", tag, X.gen.size(), Y.gen.size());
                return;
            }
            int64_t m = 0;
            for (size_t j = 0; j < X.gen.size(); ++j) if (X.gen[j] == Y.gen[j]) ++m;
            tok_match += m;
            tok_total += (int64_t) X.gen.size();
            if (m != (int64_t) X.gen.size()) {
                if (binding) ++sg_fail;
                std::printf("  %s TOKENS %lld/%zu DIFFER%s\n", tag, (long long) m, X.gen.size(),
                            binding ? "" : " (observation: 344 registers no bf16 token identity vs the k=1 walk)");
            } else {
                std::printf("  %s tokens %zu/%zu identical\n", tag, X.gen.size(), X.gen.size());
            }
        };
        auto capture_phase = [&](int64_t sid, PhaseResult& R) -> bool {
            R.state.resize((size_t) hook.state_bytes(sid));
            if (!hook.save_state(sid, R.state.data(), &R.pos_out, ex.stream())) {
                std::printf("save_state fail: %s\n", err.c_str()); return false;
            }
            if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("state sync\n"); return false; }
            R.n_state = hook.state_gdn_state_bytes();
            R.n_conv = hook.state_gdn_conv_bytes();
            R.n_ple = hook.state_ple_bytes();
            R.n_idx = hook.state_idx_bytes();
            if (R.state.size() >= 8) std::memcpy(&R.pos_next, R.state.data() + R.state.size() - 8, 8);
            R.ok = true;
            return true;
        };

        // ---- one stream, one phase: prefill-by-decode walk, k=1 or spec, exactly the M4-2 probe's shape ----
        auto run_single = [&](int64_t sid, const std::vector<int32_t>& prompt, double temp, uint64_t seed,
                              bool use_spec, PhaseResult& R) -> bool {
            R = PhaseResult{};
            if (!hook.bind_stream(sid, {}, err)) { std::printf("bind fail: %s\n", err.c_str()); return false; }
            struct Run {
                std::vector<int32_t> toks;
                int64_t prompt_len = 0, pos = 0;
                std::vector<std::vector<PageId>> pages;
                std::vector<PageId> held_new;
            } r;
            r.toks = prompt;
            r.prompt_len = (int64_t) prompt.size();
            const int64_t gen_limit = r.prompt_len + gen;
            auto ensure_page = [&](int64_t logical) -> bool {
                for (int64_t l = (int64_t) r.pages.size(); l <= logical; ++l) {
                    std::vector<PageId> pg((size_t) n_qsa, kNoPage);
                    for (int64_t q = 0; q < n_qsa; ++q) {
                        pg[(size_t) q] = kv.alloc_page((int) q);
                        if (pg[(size_t) q] == kNoPage) return false;
                        r.held_new.push_back(pg[(size_t) q]);
                    }
                    r.pages.push_back(std::move(pg));
                }
                return true;
            };
            auto push_tables = [&]() -> bool {
                std::vector<PageId> all;
                for (auto& pg : r.pages) for (PageId p : pg) all.push_back(p);
                return hook.update_pages(sid, all, err);
            };
            std::mt19937_64 rng(seed);
            int df_src_row = -1, df_src_n = 0;
            int64_t df_src_pos = -1;
            if (use_spec) drafter.begin_turn(r.toks.data(), r.prompt_len);
            while (r.pos < (int64_t) r.toks.size() && r.pos + 1 < gen_limit) {
                const int64_t pos0 = r.pos;
                int kd = 0;
                int32_t drafts[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (use_spec && df_src_n >= 1 && df_src_pos + df_src_n == pos0) {
                    int32_t dtmp[8];
                    float ptmp[8];
                    bool okd = drafter.draft_launch(hook.tap_row(df_src_row), df_src_n, df_src_pos,
                                                    r.toks[pos0], err);
                    if (okd) okd = drafter.draft_finish(dtmp, ptmp, err);
                    if (okd) {
                        ++R.rounds;
                        kd = std::min(kdraft, (int) drafter.ndraft());
                        for (int j = 0; j < kd; ++j) {
                            if (dtmp[j] < 0) { kd = j; break; }
                            drafts[j] = dtmp[j];
                        }
                        R.proposed += kd;
                    } else {
                        if (R.nan < 4) std::printf("  draft FAIL pos %lld: %s\n", (long long) pos0, err.c_str());
                        err.clear();
                    }
                }
                if (pos0 + kd > gen_limit - 2) kd = (int) std::max<int64_t>(0, gen_limit - 2 - pos0);
                for (int64_t l = pos0 / geo.page_tokens; l <= (pos0 + kd) / geo.page_tokens; ++l)
                    if (!ensure_page(l)) { std::printf("POOL REFUSED (page)\n"); return false; }
                if (!push_tables()) { std::printf("update_pages fail: %s\n", err.c_str()); return false; }
                std::vector<CompositionHook::WindowRow> wrows;
                std::vector<StepRow> srows;
                wrows.reserve((size_t) kd + 1);
                srows.reserve((size_t) kd + 1);
                wrows.push_back({sid, r.toks[pos0], pos0, pos0 == 0, true, kd >= 1});
                for (int j = 0; j < kd; ++j)
                    wrows.push_back({sid, drafts[j], pos0 + 1 + j, false, true, true});
                { StepRow sr; sr.stream_id = sid; sr.tokens = kd + 1; sr.prefix_cells = pos0; sr.decode = true;
                  srows.push_back(sr); }
                if (!hook.begin_window(wrows, ex.stream(), err)) { std::printf("begin_window fail: %s\n", err.c_str()); return false; }
                StepBatch batch; batch.rows = srows;
                WideBatchExecutor::Stats st;
                if (!ex.run(batch, StreamDeviceTable{}, st, err)) { std::printf("run fail: %s\n", err.c_str()); return false; }
                if (!hook.finish_window(wrows, ex.stream(), err)) { std::printf("finish_window fail: %s\n", err.c_str()); return false; }
                if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("window sync\n"); return false; }
                int n_keep = 1;
                std::vector<int32_t> emitted;
                bool bad = false;
                for (int j = 0; j <= kd; ++j) {
                    int32_t t = -1;
                    if (!sample(hook.logits_row((size_t) j), temp, rng, R.nan, t)) { bad = true; break; }
                    emitted.push_back(t);
                    n_keep = j + 1;
                    if (j < kd && t != drafts[j]) break;
                }
                if (bad) { std::printf("logits/sample fail\n"); return false; }
                if (kd > 0) {
                    if (!hook.commit_speculative(sid, n_keep, ex.stream(), err)) { std::printf("commit fail: %s\n", err.c_str()); return false; }
                    if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("commit sync\n"); return false; }
                }
                for (size_t j = 0; j < emitted.size(); ++j) {
                    const int64_t at = pos0 + 1 + (int64_t) j;
                    if (at >= r.prompt_len && at < gen_limit) R.gen.push_back(emitted[j]);
                    if (at < (int64_t) r.toks.size()) r.toks[(size_t) at] = emitted[j];
                    else r.toks.push_back(emitted[j]);
                }
                r.pos = pos0 + n_keep;
                if (use_spec) {
                    drafter.note_tokens(emitted.data(), (int) emitted.size(), pos0 + 1);
                    R.accepted += n_keep;
                    df_src_row = 0;
                    df_src_n = n_keep;
                    df_src_pos = pos0;
                    if (kd == 0) {
                        if (!drafter.context_from_dev(hook.tap_row(0), 1, pos0, err)) {
                            std::printf("  ctx feed FAIL pos %lld: %s\n", (long long) pos0, err.c_str());
                            err.clear();
                        }
                        df_src_row = 0; df_src_n = 1; df_src_pos = pos0;
                    }
                }
            }
            if (!capture_phase(sid, R)) return false;
            hook.unbind_stream(sid);
            for (PageId p : r.held_new) if (p != kNoPage) kv.release_page(p);
            return true;
        };

        // ---- C streams in ONE window (sg2): the multi-stream spec-graph proof --------------------------
        // `rps[i]` is the rows stream i contributes: 2 = an anchor plus one proposal, 1 = a plain row.  The
        // proposal is the baseline walk's own token at that position (full accept), corrupted on every third
        // round so a rollback runs inside the same captured launch list.
        auto run_multi = [&](const std::vector<int64_t>& sids, const std::vector<int>& rps,
                             const std::vector<std::vector<int32_t>>& base, double temp, uint64_t seed,
                             bool use_spec, std::vector<PhaseResult>& out) -> bool {
            const int C = (int) sids.size();
            out.assign((size_t) C, PhaseResult{});
            struct MS {
                int64_t sid = 0, prompt_len = 0, pos = 0, limit = 0;
                std::vector<int32_t> toks;
                std::vector<std::vector<PageId>> pages;
                std::vector<PageId> held;
            };
            std::vector<MS> v((size_t) C);
            for (int i = 0; i < C; ++i) {
                MS& m = v[(size_t) i];
                m.sid = sids[(size_t) i];
                if (!hook.bind_stream(m.sid, {}, err)) { std::printf("bind fail: %s\n", err.c_str()); return false; }
                m.toks = prompts[(size_t) i % (size_t) n_p];
                m.prompt_len = (int64_t) m.toks.size();
                m.pos = 0;
                m.limit = m.prompt_len + gen;
            }
            auto ensure_page = [&](MS& m, int64_t logical) -> bool {
                for (int64_t l = (int64_t) m.pages.size(); l <= logical; ++l) {
                    std::vector<PageId> pg((size_t) n_qsa, kNoPage);
                    for (int64_t q = 0; q < n_qsa; ++q) {
                        pg[(size_t) q] = kv.alloc_page((int) q);
                        if (pg[(size_t) q] == kNoPage) return false;
                        m.held.push_back(pg[(size_t) q]);
                    }
                    m.pages.push_back(std::move(pg));
                }
                return true;
            };
            std::mt19937_64 rng(seed);
            int64_t round = 0;
            while (true) {
                ++round;
                std::vector<CompositionHook::WindowRow> wrows;
                std::vector<StepRow> srows;
                std::vector<int> anchor((size_t) C, -1), runlen((size_t) C, 0), live;
                std::vector<int32_t> draft((size_t) C, 0);
                for (int i = 0; i < C; ++i) {
                    MS& m = v[(size_t) i];
                    if (m.pos + 1 >= m.limit) continue;
                    int kd = 0;
                    const int want = use_spec ? rps[(size_t) i] : 1;
                    if (want >= 2 && m.pos + 1 < m.limit) {
                        const int64_t dp = m.pos + 1;
                        // base[i] is the BASELINE walk's GENERATED tokens, indexed from position prompt_len:
                        // the draft for absolute position dp is the prompt's own token before prompt_len and the
                        // baseline's token after it.  Indexing gen[] by an absolute position reads a token from
                        // a different place (every round a miss) and past gen's end drops kd to 0, so the T=8
                        // window would never form at all.
                        const std::vector<int32_t>& b = base[(size_t) i];
                        const std::vector<int32_t>& pp = prompts[(size_t) i % (size_t) n_p];
                        int32_t d = -1;
                        if (dp < m.prompt_len) d = pp[(size_t) dp];
                        else if (dp - m.prompt_len < (int64_t) b.size()) d = b[(size_t) (dp - m.prompt_len)];
                        if (d >= 0) {
                            if (round % 3 == 2) d ^= 0x1f;      // a deliberate miss: forces a rollback
                            draft[(size_t) i] = d;
                            kd = 1;
                            if (m.pos + 1 + kd > m.limit - 2) kd = 0;
                        }
                    }
                    anchor[(size_t) i] = (int) wrows.size();
                    runlen[(size_t) i] = kd + 1;
                    live.push_back(i);
                    wrows.push_back({m.sid, m.toks[(size_t) m.pos], m.pos, m.pos == 0, true, kd >= 1});
                    for (int j = 0; j < kd; ++j)
                        wrows.push_back({m.sid, draft[(size_t) i], m.pos + 1 + j, false, true, true});
                    StepRow sr; sr.stream_id = m.sid; sr.tokens = kd + 1; sr.prefix_cells = m.pos; sr.decode = true;
                    srows.push_back(sr);
                    for (int64_t l = m.pos / geo.page_tokens; l <= (m.pos + kd) / geo.page_tokens; ++l)
                        if (!ensure_page(m, l)) {
                            const auto& ps = pool.stats();
                            size_t f2 = 0, t2 = 0;
                            cudaMemGetInfo(&f2, &t2);
                            std::printf("POOL REFUSED (page): stream %lld pos %lld layer %d | pool budget %lld "
                                        "minted %lld free %lld kv %lld state %lld cache %lld floor %lld outstanding %lld "
                                        "refused_floor %lld refused_budget %lld | device free %zu MiB\n",
                                        (long long) m.sid, (long long) m.pos, (int) l, (long long) ps.budget_chunks,
                                        (long long) ps.minted_chunks, (long long) ps.free_chunks,
                                        (long long) ps.kv_chunks, (long long) ps.state_chunks,
                                        (long long) ps.cache_chunks, (long long) ps.floor_chunks,
                                        (long long) ps.outstanding, (long long) ps.refused_floor,
                                        (long long) ps.refused_budget, f2 / MiB);
                            return false;
                        }
                }
                if (wrows.empty()) break;
                for (int i : live) {
                    MS& m = v[(size_t) i];
                    std::vector<PageId> all;
                    for (auto& pg : m.pages) for (PageId p : pg) all.push_back(p);
                    if (!hook.update_pages(m.sid, all, err)) { std::printf("update_pages fail: %s\n", err.c_str()); return false; }
                }
                if (!hook.begin_window(wrows, ex.stream(), err)) { std::printf("begin_window fail: %s\n", err.c_str()); return false; }
                StepBatch batch; batch.rows = srows;
                WideBatchExecutor::Stats st;
                if (!ex.run(batch, StreamDeviceTable{}, st, err)) { std::printf("run fail: %s\n", err.c_str()); return false; }
                if (!hook.finish_window(wrows, ex.stream(), err)) { std::printf("finish_window fail: %s\n", err.c_str()); return false; }
                if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("window sync\n"); return false; }
                for (int i : live) {
                    MS& m = v[(size_t) i];
                    const int rl = runlen[(size_t) i];
                    int n_keep = 1;
                    std::vector<int32_t> emitted;
                    for (int j = 0; j < rl; ++j) {
                        int32_t t = -1;
                        if (!sample(hook.logits_row((size_t) anchor[(size_t) i] + (size_t) j), temp, rng,
                                    out[(size_t) i].nan, t)) { std::printf("logits/sample fail\n"); return false; }
                        emitted.push_back(t);
                        n_keep = j + 1;
                        if (j + 1 < rl && t != draft[(size_t) i]) break;
                    }
                    if (rl >= 2) {
                        if (!hook.commit_speculative(m.sid, n_keep, ex.stream(), err)) { std::printf("commit fail: %s\n", err.c_str()); return false; }
                        if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("commit sync\n"); return false; }
                        out[(size_t) i].rounds += 1;
                        out[(size_t) i].proposed += 1;
                        out[(size_t) i].accepted += n_keep;
                    }
                    for (size_t j = 0; j < emitted.size(); ++j) {
                        const int64_t at = m.pos + 1 + (int64_t) j;
                        if (at >= m.prompt_len && at < m.limit) out[(size_t) i].gen.push_back(emitted[j]);
                        if (at < (int64_t) m.toks.size()) m.toks[(size_t) at] = emitted[j];
                        else m.toks.push_back(emitted[j]);
                    }
                    m.pos += n_keep;
                }
            }
            for (int i = 0; i < C; ++i) {
                if (!capture_phase(v[(size_t) i].sid, out[(size_t) i])) return false;
                hook.unbind_stream(v[(size_t) i].sid);
                for (PageId p : v[(size_t) i].held) if (p != kNoPage) kv.release_page(p);
            }
            return true;
        };

        const uint64_t kSeed = 0x5EED1234ull;

        if (phase == 1 || phase == 3) {
            for (int64_t i = 0; i < n_p; ++i) {
                std::printf("-- prompt %lld (%zu tokens)\n", (long long) i, prompts[(size_t) i].size());
                PhaseResult A, B, C0, D, D0;
                Cen c0 = cen();
                hook.set_spec_graph(false);
                if (!run_single(6 * i + 0, prompts[(size_t) i], 0.0, 0, false, A)) return 3;
                Cen c1 = cen(); show_cen("k=1 baseline", c0, c1);
                hook.set_spec_graph(true);
                if (!run_single(6 * i + 1, prompts[(size_t) i], 0.0, 0, true, B)) return 3;
                Cen c2 = cen(); show_cen("spec SPEC_GRAPH=1 t0", c1, c2);
                hook.set_spec_graph(false);
                if (!run_single(6 * i + 2, prompts[(size_t) i], 0.0, 0, true, C0)) return 3;
                Cen c3 = cen(); show_cen("spec SPEC_GRAPH=0 t0", c2, c3);
                hook.set_spec_graph(true);
                if (!run_single(6 * i + 3, prompts[(size_t) i], 0.2, kSeed, true, D)) return 3;
                Cen c4 = cen(); show_cen("spec SPEC_GRAPH=1 t0.2", c3, c4);
                hook.set_spec_graph(false);
                if (!run_single(6 * i + 4, prompts[(size_t) i], 0.2, kSeed, true, D0)) return 3;
                Cen c5 = cen(); show_cen("spec SPEC_GRAPH=0 t0.2", c4, c5);
                cmp_tokens(A, B, "graph-vs-k1 t0", phase == 1);
                cmp_tokens(A, C0, "eager-vs-k1 t0", phase == 1);
                cmp_tokens(D, D0, "graph-vs-eager t0.2", true);
                if (phase == 1) {
                    cmp_state(A, B, "graph-vs-k1 t0");
                    cmp_state(A, C0, "eager-vs-k1 t0");
                }
                nan_all += A.nan + B.nan + C0.nan + D.nan + D0.nan;
                rounds_all += B.rounds; proposed_all += B.proposed; accepted_all += B.accepted;
            }
            clause(worst_rel < 1e-5, "worst state rel_L2 >= 1e-5");
            clause(rep_all > 0, "spec_graph replays == 0: the spec windows never rode a graph");
            clause(repfail_all == 0, "spec_graph repatch_failures != 0");
            clause(spin_all == 0, "spec_graph spin_wait_nodes != 0");
            clause(eager_all == 0, "spec_graph eager_fallbacks != 0");
            clause(cap_all <= 8, "spec_graph captures > 8");
            clause(nan_all == 0, "NaN in a sampled logit");
            if (phase == 3) {
                const double mean_acc = rounds_all > 0 ? (double) accepted_all / (double) rounds_all : 0.0;
                std::printf("mean_acc = %.3f (accepted %lld / rounds %lld, proposed %lld)\n",
                            mean_acc, (long long) accepted_all, (long long) rounds_all, (long long) proposed_all);
                clause(mean_acc >= 2.0, "mean_acc < 2.0");
            }
        } else {
            const std::vector<int> patA = {2, 2, 2, 2};   // T=8, C=4
            const std::vector<int> patB = {2, 1, 2, 1};   // T=6, C=4, mixed spec and plain rows
            for (int pat = 0; pat < 2; ++pat) {
                const std::vector<int>& rps = (pat == 0) ? patA : patB;
                int64_t T = 0;
                for (int x : rps) T += x;
                std::printf("-- pattern (%d,%d,%d,%d) T=%lld C=4\n", rps[0], rps[1], rps[2], rps[3],
                            (long long) T);
                std::vector<PhaseResult> base, g1, g2, e2;
                Cen c0 = cen();
                if (!run_multi({10, 11, 12, 13}, rps, {}, 0.0, 0, false, base)) return 3;
                Cen c1 = cen(); show_cen("k=1 baseline (4 streams)", c0, c1);
                std::vector<std::vector<int32_t>> gens;
                for (auto& p : base) gens.push_back(p.gen);
                hook.set_spec_graph(true);
                if (!run_multi({20, 21, 22, 23}, rps, gens, 0.0, 0, true, g1)) return 3;
                Cen c2 = cen(); show_cen("cohort 1 SPEC_GRAPH=1", c1, c2);
                const int64_t cap_c1 = c2.cap;
                if (!run_multi({30, 31, 32, 33}, rps, gens, 0.0, 0, true, g2)) return 3;
                Cen c3 = cen(); show_cen("cohort 2 SPEC_GRAPH=1 (rebind)", c2, c3);
                clause(c3.cap == cap_c1, "cohort 2 recaptured: spec_graph_captures moved");
                clause(c3.rep2 - c2.rep2 > 0, "cohort 2 repatched nothing: the stream rebind did not move values");
                hook.set_spec_graph(false);
                if (!run_multi({40, 41, 42, 43}, rps, gens, 0.0, 0, true, e2)) return 3;
                Cen c4 = cen(); show_cen("eager control SPEC_GRAPH=0", c3, c4);
                for (int i = 0; i < 4; ++i) {
                    char tag[64];
                    std::snprintf(tag, sizeof tag, "stream %d graph", i);
                    cmp_tokens(base[(size_t) i], g1[(size_t) i], tag, true);
                    std::snprintf(tag, sizeof tag, "stream %d graph2", i);
                    cmp_tokens(base[(size_t) i], g2[(size_t) i], tag, true);
                    std::snprintf(tag, sizeof tag, "stream %d eager", i);
                    cmp_tokens(base[(size_t) i], e2[(size_t) i], tag, true);
                    std::snprintf(tag, sizeof tag, "stream %d state", i);
                    cmp_state(base[(size_t) i], g1[(size_t) i], tag);
                    std::snprintf(tag, sizeof tag, "stream %d state2", i);
                    cmp_state(base[(size_t) i], g2[(size_t) i], tag);
                    nan_all += base[(size_t) i].nan + g1[(size_t) i].nan + g2[(size_t) i].nan + e2[(size_t) i].nan;
                    rounds_all += g1[(size_t) i].rounds + g2[(size_t) i].rounds;
                    accepted_all += g1[(size_t) i].accepted + g2[(size_t) i].accepted;
                    proposed_all += g1[(size_t) i].proposed + g2[(size_t) i].proposed;
                }
            }
            clause(worst_rel == 0.0, "worst state rel_L2 != 0.000e+00");
            clause(rep_all > 0, "spec_graph replays == 0: the spec windows never rode a graph");
            clause(repfail_all == 0, "spec_graph repatch_failures != 0");
            clause(spin_all == 0, "spec_graph spin_wait_nodes != 0");
            clause(nan_all == 0, "NaN in a sampled logit");
        }
        std::printf("census totals: captures=%lld replays=%lld repatches=%lld repatch_failures=%lld "
                    "eager_fallbacks=%lld spin_wait_nodes=%lld keys_max=%lld\n",
                    (long long) cap_all, (long long) rep_all, (long long) rep2_all, (long long) repfail_all,
                    (long long) eager_all, (long long) spin_all, (long long) keys_max);
        std::printf("tokens: %lld/%lld identical; worst state rel_L2 %.3e; rounds %lld accepted %lld\n",
                    (long long) tok_match, (long long) tok_total, worst_rel,
                    (long long) rounds_all, (long long) accepted_all);
        {
            const auto& ps = pool.stats();
            kv_leaks = (int64_t) kv.census().leaks;
            pool_leaks = (int64_t) pool.leak_count();
            spec_keys_at_teardown = hook.spec_graph_active_keys();
            size_t f0 = 0, t0 = 0;
            cudaMemGetInfo(&f0, &t0);
            std::printf("before teardown: device free %zu MiB | pool budget %lld minted %lld free %lld kv %lld "
                        "state %lld cache %lld floor %lld outstanding %lld releases %lld double_gives %lld\n",
                        f0 / MiB, (long long) ps.budget_chunks, (long long) ps.minted_chunks,
                        (long long) ps.free_chunks, (long long) ps.kv_chunks, (long long) ps.state_chunks,
                        (long long) ps.cache_chunks, (long long) ps.floor_chunks, (long long) ps.outstanding,
                        (long long) ps.releases, (long long) ps.double_gives);
            hook.close();
            std::printf("leaks after teardown: kv %lld pool %lld | spec keys instantiated at teardown %lld\n",
                        (long long) kv_leaks, (long long) pool_leaks, (long long) spec_keys_at_teardown);
            size_t f1 = 0, t1 = 0;
            cudaMemGetInfo(&f1, &t1);
            std::printf("after hook.close (graphs and execs destroyed): device free %zu MiB (returned %lld MiB)\n",
                        f1 / MiB, (long long) (((int64_t) f1 - (int64_t) f0) / MiB));
                        (void) t1;
        }
    }

    size_t free_end = 0;
    cudaMemGetInfo(&free_end, &total_b);
    const int64_t lost_mib = ((int64_t) free_start - (int64_t) free_end) / MiB;
    const int64_t slack_mib = 64 + 20 * (spec_keys_at_teardown > 0 ? spec_keys_at_teardown : 0);
    std::printf("vram: %zu -> %zu MiB (lost %lld MiB, slack %lld = 64 + 20 * spec_keys %lld)\n",
                free_start / MiB, free_end / MiB, (long long) lost_mib, (long long) slack_mib,
                (long long) spec_keys_at_teardown);
    clause(lost_mib <= slack_mib, "VRAM lost after teardown exceeds CUDA's noise for this key count");
    clause(kv_leaks == 0, "the KV pool's leak census is not empty after teardown");
    clause(pool_leaks == 0, "the VramPool's leak count is not zero after teardown");
    std::fflush(stdout);
    std::printf("SPEC GRAPH PROBE %s (sg%d, clause failures %lld)\n", sg_fail ? "FAIL" : "PASS", phase,
                (long long) sg_fail);
    std::fflush(stdout);
    return sg_fail ? 1 : 0;
}

// §345 M4-3B: mp1/mp2/mp3 - the gate-3 proofs for the partitioned ring pool and the SpecPilot scheduler
// (--specpilot-probe --mp 1|2|3).  mp1 is the mechanism proof: the pool's VRAM, the captured graphs'
// wait-node law, and a clean Solo->Multi->Solo switch with real draft rounds on every ring.  mp2 is the
// load-bearing law: a C=4 walk driven by REAL DFlash2 drafts through the SpecPilot allocator, in the
// canonical descending-k_i row order, must be bit-identical to the k=1 walk on every stream at temp 0
// AND temp 0.2 with a fixed seed, with the state tiles matching to rel_L2 < 1e-5.  mp3 is the shipped
// bf16 sanity: no NaN, exact positions, state norms within 1.25x, the mechanism counters clean.
int specpilot_probe_mode(const std::string& spec, int64_t gen, const std::string& pack_path,
                         const std::string& vocab_path, int kdraft, int phase, bool hits) {
    if (phase < 1 || phase > 3) { std::printf("--mp wants 1, 2 or 3\n"); return 2; }
    if (pack_path.empty()) { std::printf("mp probes want --dflash2-pack <DF2P pack>\n"); return 2; }
    (void) kdraft;
    g_gdn_bf16 = (phase == 3);
    std::printf("== M4-3B specpilot probe mp%d: gdn-state=%s gen=%lld pack=%s ==\n", phase,
                g_gdn_bf16 ? "bf16" : "fp32", (long long) gen, pack_path.c_str());
    std::string err;
    std::vector<std::vector<int32_t>> prompts;
    {
        size_t at = 0;
        while (at <= spec.size()) {
            size_t comma = spec.find(',', at);
            const std::string path = spec.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            std::FILE* f = std::fopen(path.c_str(), "rb");
            if (!f) { std::printf("cannot open %s\n", path.c_str()); return 2; }
            std::vector<int32_t> toks;
            long v;
            while (std::fscanf(f, "%ld", &v) == 1) toks.push_back((int32_t) v);
            std::fclose(f);
            if (toks.empty()) { std::printf("%s holds no tokens\n", path.c_str()); return 2; }
            prompts.push_back(std::move(toks));
            if (comma == std::string::npos) break;
            at = comma + 1;
        }
    }
    const int64_t n_p = (int64_t) prompts.size();
    if (phase >= 2 && n_p < 4) { std::printf("mp2/mp3 want four prompt files (C=4)\n"); return 2; }
    for (int64_t i = 0; i < n_p; ++i)
        std::printf("prompt %lld: %zu tokens (the walk runs to prompt_len + %lld)\n",
                    (long long) i, prompts[(size_t) i].size(), (long long) gen);

    size_t free_start = 0, total_b = 0;
    cudaMemGetInfo(&free_start, &total_b);
    int64_t kv_leaks = -1, pool_leaks = -1, spec_keys_at_teardown = -1;

    int64_t mp_fail = 0;
    auto clause = [&](bool ok, const char* what) {
        if (!ok) { ++mp_fail; std::printf("  CLAUSE FAIL: %s\n", what); }
    };
    int64_t tok_match = 0, tok_total = 0, nan_all = 0;
    int64_t rep_all = 0, repfail_all = 0, eager_all = 0, spin_all = 0, cap_all = 0, keys_max = 0;
    int64_t spec_wins = 0, spec_rounds = 0, spec_accepted = 0;
    // ROUND 3 (Architect ratification msg_afb483855f9d): the mp2 mean_acc denominator is DRAFTED
    // ROUNDS ONLY - a draft round counts when the launch succeeded AND the allocator kept k_i>1 for
    // that stream (the window actually drafted rows).  All-rounds mean_acc stays printed as a
    // diagnostic.  mp3 keeps the print REPORT-only (the pre-registered table binds mean_acc to mp2).
    int64_t spec_drafted_rounds = 0, spec_acc_on_drafted = 0;
    double worst_rel = 0.0, worst_norm_ratio = 0.0;

    {
        ModelCore mc;
        ModelCore::Config mcfg;
        mcfg.pack_dir = g_pack_dir;
        mcfg.native_shards = {g_native_gguf, g_ple_gguf};
        mcfg.expert_profile = g_expert_profile;
        if (!mc.open(mcfg, err)) { std::printf("MODEL LOAD FAIL: %s\n", err.c_str()); return 2; }

        hydragen::Dflash2Drafter drafter;
        if (!drafter.load(pack_path, 0, err)) { std::printf("DRAFTER LOAD FAIL: %s\n", err.c_str()); return 3; }
        if (!drafter.bind_native(mc.embed(), mc.head(), (int64_t) kCompiledGeometry.n_vocab, err)) {
            std::printf("DRAFTER BIND FAIL: %s\n", err.c_str()); return 3;
        }
        if (!vocab_path.empty() && !drafter.bind_vocab(vocab_path, err)) {
            std::printf("DRAFTER VOCAB BIND FAIL: %s\n", err.c_str()); return 3;
        }
        if (!drafter.prepare(err)) { std::printf("DRAFTER PREPARE FAIL: %s\n", err.c_str()); return 3; }
        // Every phase needs the multi graphs: mp1 exercises them directly, mp2/mp3 drive real
        // multi-mode draft rounds through them.  A missing capture makes draft_launch refuse (the
        // null-exec guard), which would silently degrade the walk to k=0 windows.
        if (!drafter.prepare_multi(err)) {
            std::printf("DRAFTER PREPARE_MULTI FAIL: %s\n", err.c_str()); return 3;
        }
        std::printf("dflash2 drafter: vram=%lld MiB graphs=%lld wait_nodes=%lld\n",
                    (long long) (drafter.vram_bytes() >> 20), (long long) drafter.graph_nodes,
                    (long long) drafter.graph_wait_nodes);

        const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
        if (!err.empty()) { std::printf("geometry: %s\n", err.c_str()); return 2; }
        size_t free_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        VramPool pool;
        CHECK(pool.open((int64_t) free_b - 640 * MiB, 0, err), "pool open: %s", err.c_str());
        PagedKvPool kv;
        CHECK(kv.open(geo, pool, 65536, err), "kv open: %s", err.c_str());
        StreamStatePool states;
        CHECK(states.open(kCompiledGeometry, pool, err, g_gdn_bf16), "states open: %s", err.c_str());

        CompositionHook hook;
        CompositionHook::Config hcfg;
        hcfg.gdn_bf16 = g_gdn_bf16;
        hcfg.use_hits = hits;
        hcfg.spec_invariant_pool = true;
        hcfg.ple_gguf = g_ple_gguf;
        hcfg.native_gguf = g_native_gguf;
        int64_t max_cells = 0;
        for (auto& p : prompts) max_cells = std::max(max_cells, (int64_t) p.size() + gen + 128);
        max_cells = (max_cells + 63) / 64 * 64;
        hcfg.max_cells = max_cells;
        const int64_t tier_reserve = std::max(tier_reserve_mib(), (int64_t) (phase >= 2 ? 1152 : 640) * MiB);
        if (hits && !mc.open_expert_tier((int64_t) tier_budget_mib(1 << 20) * MiB, tier_reserve, err))
            { std::printf("EXPERT TIER FAIL: %s\n", err.c_str()); return 3; }
        if (hits && !mc.fill_expert_tier(err))
            { std::printf("EXPERT TIER FILL FAIL: %s\n", err.c_str()); return 3; }
        if (!hook.open(mc, kv, states, hcfg, err)) { std::printf("HOOK OPEN FAIL: %s\n", err.c_str()); return 2; }
        if (!hook.enable_taps(drafter.tap_layers(), err)) {
            std::printf("ENABLE TAPS FAIL: %s\n", err.c_str()); return 2;
        }
        if (phase >= 2 && (!hook.dec_graph_enabled() || !hook.spec_graph_enabled())) {
            std::printf("mp2/mp3 need DEC_GRAPH and SPEC_GRAPH both on; got dec_graph=%d spec_graph=%d\n",
                        (int) hook.dec_graph_enabled(), (int) hook.spec_graph_enabled());
            return 2;
        }
        WideBatchExecutor ex;
        if (phase >= 2) {
            std::vector<LayerHook*> hs((size_t) kCompiledGeometry.n_layers, &hook);
            CHECK(ex.open((int) kCompiledGeometry.n_layers, hs, err), "executor open: %s", err.c_str());
        }
        const int64_t n_vocab = kCompiledGeometry.n_vocab;
        const int64_t n_qsa = (int64_t) kCompiledGeometry.n_qsa_layers();

        // ---- mp1: the mechanism proof, no model windows -------------------------------------------------
        if (phase == 1) {
            clause(drafter.vram_bytes() / MiB <= 440, "mp1 drafter VRAM exceeds 440 MiB");
            clause(drafter.graph_wait_nodes == 0, "mp1 captured graphs carry wait/event nodes");
            const int tap_n = (int) drafter.tap_layers().size() * drafter.hidden();
            std::vector<float> taps((size_t) 8 * tap_n);
            for (size_t q = 0; q < taps.size(); ++q) taps[q] = 0.002f * (float) ((q * 37) % 97 - 48);
            std::vector<int32_t> toks(4);
            for (int q = 0; q < 4; ++q) toks[(size_t) q] = 1000 + q;
            int32_t d[8]; float p[8];
            drafter.begin_turn(toks.data(), 4, 0);
            drafter.set_ring_owner(0, 7);
            clause(drafter.context_from_host(taps.data(), 4, 0, err, 0), "mp1 solo context feed");
            clause(drafter.draft_launch_host(taps.data(), 4, 0, 1234, err, 0), "mp1 solo draft launch");
            clause(drafter.draft_finish(d, p, err), "mp1 solo draft finish");
            drafter.set_multi_mode(true);
            // The ledger's law: set_multi_mode clears ring_toks_ with the epoch bump.  Ring 0 held
            // a live turn before the flip, so its begin_turn INSIDE the loop (same prompt) must
            // RESET, not adopt: all four rings reset.
            const int64_t resets_pre = drafter.turn_resets;
            for (int r = 0; r < hydragen::Dflash2Drafter::kRings; ++r) {
                drafter.begin_turn(toks.data(), 4, r);
                drafter.set_ring_owner(r, r);
                clause(drafter.context_from_host(taps.data(), 4, 0, err, r), "mp1 multi context feed");
                clause(drafter.draft_launch_host(taps.data(), 4, 0, 1234, err, r), "mp1 multi draft launch");
                clause(drafter.draft_finish(d, p, err), "mp1 multi draft finish");
            }
            clause(drafter.turn_resets == resets_pre + hydragen::Dflash2Drafter::kRings,
                   "mp1 rings reset after the multi flip (ring_toks_ cleared)");
            // Ring 1's transcript is live again (the loop re-armed it), so an extended prompt on it
            // must ADOPT: the true-prefix rule, proven on a multi ring.
            std::vector<int32_t> toks2 = toks;
            toks2.push_back(1004);
            const int64_t adopts0 = drafter.turn_adopts;
            drafter.begin_turn(toks2.data(), (int64_t) toks2.size(), 1);
            clause(drafter.turn_adopts == adopts0 + 1,
                   "mp1 extended prompt adopts on the live ring 1 transcript");
            drafter.set_multi_mode(false);
            drafter.begin_turn(toks.data(), 4, 0);
            clause(drafter.context_from_host(taps.data(), 4, 0, err, 0), "mp1 solo re-feed");
            clause(drafter.draft_launch_host(taps.data(), 4, 0, 1234, err, 0), "mp1 solo relaunch");
            clause(drafter.draft_finish(d, p, err), "mp1 solo re-finish");
            clause(drafter.mode_switches == 2, "mp1 mode switches != 2");
            clause(!drafter.multi_mode(), "mp1 did not end solo");
            std::printf("  mp1 counters: mode_switches %lld turn_adopts %lld turn_resets %lld "
                        "ctx_rows %lld rounds %lld\n",
                        (long long) drafter.mode_switches, (long long) drafter.turn_adopts,
                        (long long) drafter.turn_resets, (long long) drafter.ctx_rows,
                        (long long) drafter.rounds);
        }

        // ---- mp2/mp3: the walks ------------------------------------------------------------------------
        if (phase >= 2) {
            std::vector<float> lrow((size_t) n_vocab);
            std::vector<double> pr((size_t) n_vocab);
            auto sample = [&](const float* lg, double temp, std::mt19937_64& rng, int64_t& nan,
                              int32_t& out) -> bool {
                if (!lg) return false;
                if (cudaMemcpy(lrow.data(), lg, (size_t) n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
                    return false;
                if (temp <= 0.0) {
                    int32_t best = 0;
                    float bv = -std::numeric_limits<float>::infinity();
                    for (int64_t v = 0; v < n_vocab; ++v) {
                        if (std::isnan(lrow[(size_t) v])) { ++nan; continue; }
                        if (lrow[(size_t) v] > bv) { bv = lrow[(size_t) v]; best = (int32_t) v; }
                    }
                    out = best;
                    return true;
                }
                float mx = -std::numeric_limits<float>::infinity();
                for (int64_t v = 0; v < n_vocab; ++v) {
                    if (std::isnan(lrow[(size_t) v])) { ++nan; continue; }
                    if (lrow[(size_t) v] > mx) mx = lrow[(size_t) v];
                }
                double sum = 0.0;
                for (int64_t v = 0; v < n_vocab; ++v) {
                    const double x = std::isnan(lrow[(size_t) v])
                                         ? 0.0 : std::exp(((double) lrow[(size_t) v] - (double) mx) / temp);
                    pr[(size_t) v] = x;
                    sum += x;
                }
                std::uniform_real_distribution<double> u(0.0, 1.0);
                const double x = u(rng) * sum;
                double c = 0.0;
                int32_t pick = (int32_t) (n_vocab - 1);
                for (int64_t v = 0; v < n_vocab; ++v) { c += pr[(size_t) v]; if (c >= x) { pick = (int32_t) v; break; } }
                out = pick;
                return true;
            };

            struct PhaseResult {
                std::vector<int32_t> gen;
                std::vector<uint8_t> state;
                int64_t pos_out = -1, pos_next = -999;
                int64_t n_state = 0, n_conv = 0, n_ple = 0, n_idx = 0;
                int64_t nan = 0;
                bool ok = false;
            };
            auto capture_phase = [&](int64_t sid, PhaseResult& R) -> bool {
                R.state.resize((size_t) hook.state_bytes(sid));
                if (!hook.save_state(sid, R.state.data(), &R.pos_out, ex.stream())) {
                    std::printf("save_state fail: %s\n", err.c_str()); return false;
                }
                if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("state sync\n"); return false; }
                R.n_state = hook.state_gdn_state_bytes();
                R.n_conv = hook.state_gdn_conv_bytes();
                R.n_ple = hook.state_ple_bytes();
                R.n_idx = hook.state_idx_bytes();
                if (R.state.size() >= 8) std::memcpy(&R.pos_next, R.state.data() + R.state.size() - 8, 8);
                R.ok = true;
                return true;
            };
            auto cmp_walk = [&](const PhaseResult& X, const PhaseResult& Y, const char* tag, bool binding) {
                if (X.gen.size() != Y.gen.size()) {
                    ++mp_fail;
                    std::printf("  %s GEN LEN %zu vs %zu\n", tag, X.gen.size(), Y.gen.size());
                    return;
                }
                int64_t m = 0;
                for (size_t j = 0; j < X.gen.size(); ++j) if (X.gen[j] == Y.gen[j]) ++m;
                tok_match += m;
                tok_total += (int64_t) X.gen.size();
                if (m != (int64_t) X.gen.size() && binding) {
                    ++mp_fail;
                    std::printf("  %s TOKENS %lld/%zu DIFFER\n", tag, (long long) m, X.gen.size());
                } else {
                    std::printf("  %s tokens %lld/%zu identical%s\n", tag, (long long) m, X.gen.size(),
                                binding ? "" : " (observation: bf16)");
                }
                if (X.state.size() != Y.state.size()) { ++mp_fail; std::printf("STATE SIZE %s\n", tag); return; }
                size_t at = 0;
                auto walk = [&](int64_t bytes, bool bf16, const char* name) {
                    double na = 0.0, nb = 0.0, d2 = 0.0;
                    for (int64_t e = 0; e < (bf16 ? bytes / 2 : bytes / 4); ++e) {
                        double a, b;
                        if (bf16) {
                            uint16_t ua = *(const uint16_t*) (X.state.data() + at + (size_t) e * 2);
                            uint16_t ub = *(const uint16_t*) (Y.state.data() + at + (size_t) e * 2);
                            uint32_t fa = (uint32_t) ua << 16, fb = (uint32_t) ub << 16;
                            float x, y;
                            std::memcpy(&x, &fa, 4);
                            std::memcpy(&y, &fb, 4);
                            a = x; b = y;
                        } else {
                            float x, y;
                            std::memcpy(&x, X.state.data() + at + (size_t) e * 4, 4);
                            std::memcpy(&y, Y.state.data() + at + (size_t) e * 4, 4);
                            a = x; b = y;
                        }
                        na += a * a; nb += b * b; d2 += (a - b) * (a - b);
                    }
                    const double rel = nb > 0 ? std::sqrt(d2 / nb) : (d2 > 0 ? 1.0 : 0.0);
                    if (rel > worst_rel) worst_rel = rel;
                    const double ratio = nb > 0 ? std::sqrt(na / nb) : (na > 0 ? 9.0 : 1.0);
                    if (ratio > worst_norm_ratio) worst_norm_ratio = ratio;
                    if (rel > 0.0) std::printf("  %s %s rel_L2 %.3e norm_ratio %.4f\n", tag, name, rel, ratio);
                    at += (size_t) bytes;
                };
                walk(Y.n_state, g_gdn_bf16, "gdn_state");
                walk(Y.n_conv, false, "gdn_conv");
                walk(Y.n_ple, false, "ple_hist");
                walk(Y.n_idx, false, "idx");
                if (X.pos_next != Y.pos_next) {
                    ++mp_fail;
                    std::printf("  %s POS_NEXT %lld vs %lld\n", tag, (long long) X.pos_next, (long long) Y.pos_next);
                }
                if (X.pos_out != Y.pos_out) {
                    ++mp_fail;
                    std::printf("  %s POS_OUT %lld vs %lld\n", tag, (long long) X.pos_out, (long long) Y.pos_out);
                }
            };
            auto census = [&](const char* tag) {
                const auto& s = hook.stats();
                rep_all += s.spec_graph_replays; repfail_all += s.spec_graph_repatch_failures;
                eager_all += s.spec_graph_eager_fallbacks; spin_all += s.spec_graph_spin_wait_nodes;
                cap_all += s.spec_graph_captures;
                const int64_t keys = hook.spec_graph_active_keys();
                if (keys > keys_max) keys_max = keys;
                std::printf("  census %s: captures %lld replays %lld repatch_failures %lld eager %lld "
                            "spin %lld keys %lld\n", tag,
                            (long long) s.spec_graph_captures, (long long) s.spec_graph_replays,
                            (long long) s.spec_graph_repatch_failures, (long long) s.spec_graph_eager_fallbacks,
                            (long long) s.spec_graph_spin_wait_nodes, (long long) keys);
            };

            // The k=1 baseline walk: one stream, one row per window, no drafter anywhere near it.
            auto run_single_k1 = [&](int64_t sid, const std::vector<int32_t>& prompt, double temp,
                                     uint64_t seed, PhaseResult& R) -> bool {
                R = PhaseResult{};
                if (!hook.bind_stream(sid, {}, err)) { std::printf("bind fail: %s\n", err.c_str()); return false; }
                struct Run {
                    std::vector<int32_t> toks;
                    int64_t prompt_len = 0, pos = 0;
                    std::vector<std::vector<PageId>> pages;
                    std::vector<PageId> held_new;
                } r;
                r.toks = prompt;
                r.prompt_len = (int64_t) prompt.size();
                const int64_t gen_limit = r.prompt_len + gen;
                auto ensure_page = [&](int64_t logical) -> bool {
                    for (int64_t l = (int64_t) r.pages.size(); l <= logical; ++l) {
                        std::vector<PageId> pg((size_t) n_qsa, kNoPage);
                        for (int64_t q = 0; q < n_qsa; ++q) {
                            pg[(size_t) q] = kv.alloc_page((int) q);
                            if (pg[(size_t) q] == kNoPage) return false;
                            r.held_new.push_back(pg[(size_t) q]);
                        }
                        r.pages.push_back(std::move(pg));
                    }
                    return true;
                };
                auto push_tables = [&]() -> bool {
                    std::vector<PageId> all;
                    for (auto& pg : r.pages) for (PageId p2 : pg) all.push_back(p2);
                    return hook.update_pages(sid, all, err);
                };
                std::mt19937_64 rng(seed);
                while (r.pos < (int64_t) r.toks.size() && r.pos + 1 < gen_limit) {
                    const int64_t pos0 = r.pos;
                    if (!ensure_page(pos0 / geo.page_tokens)) { std::printf("POOL REFUSED (page)\n"); return false; }
                    if (!push_tables()) { std::printf("update_pages fail: %s\n", err.c_str()); return false; }
                    std::vector<CompositionHook::WindowRow> wrows;
                    std::vector<StepRow> srows;
                    wrows.push_back({sid, r.toks[(size_t) pos0], pos0, pos0 == 0, true, false});
                    { StepRow sr; sr.stream_id = sid; sr.tokens = 1; sr.prefix_cells = pos0; sr.decode = true;
                      srows.push_back(sr); }
                    if (!hook.begin_window(wrows, ex.stream(), err)) { std::printf("begin_window fail: %s\n", err.c_str()); return false; }
                    StepBatch batch; batch.rows = srows;
                    WideBatchExecutor::Stats st;
                    if (!ex.run(batch, StreamDeviceTable{}, st, err)) { std::printf("run fail: %s\n", err.c_str()); return false; }
                    if (!hook.finish_window(wrows, ex.stream(), err)) { std::printf("finish_window fail: %s\n", err.c_str()); return false; }
                    if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("window sync\n"); return false; }
                    int32_t t = -1;
                    if (!sample(hook.logits_row(0), temp, rng, R.nan, t)) { std::printf("sample fail\n"); return false; }
                    const int64_t at = pos0 + 1;
                    if (at >= r.prompt_len && at < gen_limit) R.gen.push_back(t);
                    if (at < (int64_t) r.toks.size()) r.toks[(size_t) at] = t;
                    else r.toks.push_back(t);
                    r.pos = pos0 + 1;
                }
                if (!capture_phase(sid, R)) return false;
                hook.unbind_stream(sid);
                for (PageId p2 : r.held_new) if (p2 != kNoPage) kv.release_page(p2);
                return true;
            };

            // The SpecPilot C=4 walk: real draft rounds per ring, the shared-budget allocator, canonical
            // descending-k_i rows, per-stream samplers (the per-stream rng draw count after m committed
            // tokens is m in BOTH walks, which is what makes the temp-0.2 parity exact).
            auto run_multi_spec = [&](const std::vector<int64_t>& sids, double temp, uint64_t seed,
                                      std::vector<PhaseResult>& out) -> bool {
                const int C = (int) sids.size();
                out.assign((size_t) C, PhaseResult{});
                struct MS {
                    int64_t sid = 0, prompt_len = 0, pos = 0, limit = 0;
                    std::vector<int32_t> toks;
                    std::vector<std::vector<PageId>> pages;
                    std::vector<PageId> held;
                    int df_src_row = -1, df_src_n = 0;
                    int64_t df_src_pos = -1;
                    int sp_cool = 0;
                };
                std::vector<MS> v((size_t) C);
                for (int i = 0; i < C; ++i) {
                    MS& m = v[(size_t) i];
                    m.sid = sids[(size_t) i];
                    if (!hook.bind_stream(m.sid, {}, err)) { std::printf("bind fail: %s\n", err.c_str()); return false; }
                    m.toks = prompts[(size_t) i];
                    m.prompt_len = (int64_t) m.toks.size();
                    m.pos = 0;
                    m.limit = m.prompt_len + gen;
                }
                auto ensure_page = [&](MS& m, int64_t logical) -> bool {
                    for (int64_t l = (int64_t) m.pages.size(); l <= logical; ++l) {
                        std::vector<PageId> pg((size_t) n_qsa, kNoPage);
                        for (int64_t q = 0; q < n_qsa; ++q) {
                            pg[(size_t) q] = kv.alloc_page((int) q);
                            if (pg[(size_t) q] == kNoPage) return false;
                            m.held.push_back(pg[(size_t) q]);
                        }
                        m.pages.push_back(std::move(pg));
                    }
                    return true;
                };
                std::vector<std::mt19937_64> rngs;
                for (int i = 0; i < C; ++i) rngs.emplace_back(seed);
                drafter.set_multi_mode(true);
                for (int i = 0; i < C; ++i) {
                    drafter.begin_turn(v[(size_t) i].toks.data(), v[(size_t) i].prompt_len, i);
                    drafter.set_ring_owner(i, (int) v[(size_t) i].sid);
                }
                double W[9] = {0.0, 20.0, 29.0, 38.0, 46.5, 55.8, 64.5, 73.0, 81.3};  // W_multi seed
                const int T_cap = 8;
                const int kmax = hydragen::specpilot_kmax(C, T_cap);
                while (true) {
                    std::vector<int> live;
                    for (int i = 0; i < C; ++i)
                        if (v[(size_t) i].pos + 1 < v[(size_t) i].limit) live.push_back(i);
                    if (live.empty()) break;
                    // draft rounds: serialized launch+finish per ring (the probe has no overlap; the
                    // overlap is the serve path's, and mp2 scores the mechanism and the law, not the
                    // overlap).  A cooling stream feeds its committed rows instead of re-probing.
                    double p[4][7];
                    int avail[4] = {0, 0, 0, 0};
                    int32_t dset[4][7];
                    for (int i : live) {
                        MS& m = v[(size_t) i];
                        for (int q = 0; q < 7; ++q) p[i][q] = 0.0;
                        if (m.sp_cool > 0) {
                            --m.sp_cool;
                            if (m.df_src_n >= 1 && m.df_src_pos + m.df_src_n == m.pos &&
                                !drafter.context_from_dev(hook.tap_row((size_t) m.df_src_row), 1,
                                                          m.df_src_pos, err, i)) {
                                std::printf("  cooldown feed FAIL: %s\n", err.c_str()); err.clear();
                            }
                            continue;
                        }
                        if (m.df_src_n >= 1 && m.df_src_pos + m.df_src_n == m.pos && m.pos + 8 < max_cells) {
                            int32_t d[8]; float pp[8];
                            bool okd = drafter.draft_launch(hook.tap_row((size_t) m.df_src_row), m.df_src_n,
                                                            m.df_src_pos, m.toks[(size_t) m.pos], err, i);
                            if (okd) okd = drafter.draft_finish(d, pp, err);
                            if (okd) {
                                ++spec_rounds;
                                int a = 0;
                                for (int q = 0; q < drafter.ndraft() && q < 7; ++q) {
                                    if (d[q] < 0) break;
                                    dset[i][a] = d[q]; p[i][a] = (double) pp[q]; ++a;
                                }
                                avail[i] = a;
                                // ROUND 2 (2c): the honest S_req threshold, skip_rem 8 (mirror of serve).
                                if (a > 0 && p[i][0] < hydragen::specpilot_sreq(C, W, 0.0)) m.sp_cool = 8;
                            } else {
                                std::printf("  draft FAIL pos %lld: %s\n", (long long) m.pos, err.c_str());
                                err.clear();
                            }
                        }
                    }
                    int cap_rows[4];
                    for (int i = 0; i < 4; ++i) { cap_rows[i] = 1; avail[i] = i < C ? avail[i] + 1 : 1; }  // rows incl. anchor
                    for (int i : live) {
                        MS& m = v[(size_t) i];
                        // rows incl. anchor; the probe keeps one token of tail slack like the old cap.
                        cap_rows[i] = std::min(kmax, (int) std::max<int64_t>(1, m.limit - 1 - m.pos));
                    }
                    const hydragen::SpecPilotPlan pl =
                        hydragen::specpilot_allocate(C, p, avail, cap_rows, W, T_cap, 0.0, 0.0);
                    int dk[4];                                                 // drafts = rows - 1
                    for (int i = 0; i < C; ++i) dk[i] = pl.k[i] - 1;
                    // pages ahead: the probe pre-allocates every page the run touches, so no mid-window
                    // boundary work and no page-edge cap is needed here (the sg page-ahead law).
                    for (int i : live) {
                        MS& m = v[(size_t) i];
                        for (int64_t l = m.pos / geo.page_tokens; l <= (m.pos + pl.k[i]) / geo.page_tokens; ++l)
                            if (!ensure_page(m, l)) { std::printf("POOL REFUSED (page)\n"); return false; }
                        std::vector<PageId> all;
                        for (auto& pg : m.pages) for (PageId pg2 : pg) all.push_back(pg2);
                        if (!hook.update_pages(m.sid, all, err)) { std::printf("update_pages fail: %s\n", err.c_str()); return false; }
                    }
                    // canonical descending-k_i rows.  ROUND 2 probe fix: a stream that has reached
                    // limit-1 FREEZES - it gets no row in later windows (the reference k=1 walk stops
                    // at limit-1; letting a finished stream crawl +1/window overshot the walk and
                    // poisoned the state comparison against it: POS 374 vs 363 in gate-3 r2).
                    std::vector<CompositionHook::WindowRow> wrows;
                    std::vector<StepRow> srows;
                    std::vector<int> anchor((size_t) C, -1);
                    for (int oi = 0; oi < C; ++oi) {
                        const int i = pl.order[oi];
                        MS& m = v[(size_t) i];
                        if (m.pos + 1 >= m.limit) continue;   // frozen at the walk limit
                        anchor[(size_t) i] = (int) wrows.size();
                        const int k = dk[i];
                        wrows.push_back({m.sid, m.toks[(size_t) m.pos], m.pos, m.pos == 0, true, k >= 1});
                        for (int j = 0; j < k; ++j)
                            wrows.push_back({m.sid, dset[i][j], m.pos + 1 + j, false, true, true});
                        StepRow sr; sr.stream_id = m.sid; sr.tokens = k + 1; sr.prefix_cells = m.pos; sr.decode = true;
                        srows.push_back(sr);
                    }
                    if (wrows.empty()) break;
                    if (!hook.begin_window(wrows, ex.stream(), err)) { std::printf("begin_window fail: %s\n", err.c_str()); return false; }
                    StepBatch batch; batch.rows = srows;
                    WideBatchExecutor::Stats st;
                    if (!ex.run(batch, StreamDeviceTable{}, st, err)) { std::printf("run fail: %s\n", err.c_str()); return false; }
                    if (!hook.finish_window(wrows, ex.stream(), err)) { std::printf("finish_window fail: %s\n", err.c_str()); return false; }
                    if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("window sync\n"); return false; }
                    hydragen::specpilot_note_window(W, (int) wrows.size(), st.ms_window);
                    ++spec_wins;
                    for (int oi = 0; oi < C; ++oi) {
                        const int i = pl.order[oi];
                        if (anchor[(size_t) i] < 0) continue;   // frozen stream: no row, no commit
                        MS& m = v[(size_t) i];
                        const int64_t pos0 = m.pos;
                        const int k = dk[i];
                        const int base = anchor[(size_t) i];
                        int n_keep = 1;
                        std::vector<int32_t> emitted;
                        for (int j = 0; j <= k; ++j) {
                            int32_t t = -1;
                            if (!sample(hook.logits_row((size_t) base + j), temp, rngs[(size_t) i], out[(size_t) i].nan, t)) {
                                std::printf("logits/sample fail\n"); return false;
                            }
                            emitted.push_back(t);
                            n_keep = j + 1;
                            if (j < k && t != dset[i][j]) break;
                        }
                        if (k >= 1) {
                            if (!hook.commit_speculative(m.sid, n_keep, ex.stream(), err)) { std::printf("commit fail: %s\n", err.c_str()); return false; }
                            if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("commit sync\n"); return false; }
                            spec_accepted += n_keep;
                            ++spec_drafted_rounds;          // ratified denominator: this round drafted rows
                            spec_acc_on_drafted += n_keep;
                        }
                        for (size_t j = 0; j < emitted.size(); ++j) {
                            const int64_t at = pos0 + 1 + (int64_t) j;
                            if (at >= m.prompt_len && at < m.limit) out[(size_t) i].gen.push_back(emitted[j]);
                            if (at < (int64_t) m.toks.size()) m.toks[(size_t) at] = emitted[j];
                            else m.toks.push_back(emitted[j]);
                        }
                        m.pos = pos0 + n_keep;
                        drafter.note_tokens(emitted.data(), (int) emitted.size(), pos0 + 1, i);
                        m.df_src_row = base; m.df_src_n = n_keep; m.df_src_pos = pos0;
                        if (k == 0) {
                            if (!drafter.context_from_dev(hook.tap_row((size_t) base), 1, pos0, err, i)) {
                                std::printf("  ctx feed FAIL pos %lld: %s\n", (long long) pos0, err.c_str());
                                err.clear();
                            }
                            m.df_src_row = base; m.df_src_n = 1; m.df_src_pos = pos0;
                        }
                    }
                }
                for (int i = 0; i < C; ++i) {
                    if (!capture_phase(v[(size_t) i].sid, out[(size_t) i])) return false;
                    hook.unbind_stream(v[(size_t) i].sid);
                    for (PageId p2 : v[(size_t) i].held) if (p2 != kNoPage) kv.release_page(p2);
                }
                return true;
            };

            const bool binding = (phase == 2);
            const double temps[2] = {0.0, 0.2};
            for (int ti = 0; ti < 2; ++ti) {
                const double temp = temps[ti];
                const uint64_t seed = 0x5d345ull + (uint64_t) ti;
                std::vector<PhaseResult> base4, spec4;
                base4.resize(4);
                for (int i = 0; i < 4; ++i) {
                    if (!run_single_k1(100 + 10 * ti + i, prompts[(size_t) i], temp, seed, base4[(size_t) i])) {
                        std::printf("baseline walk fail\n"); return 3;
                    }
                }
                std::vector<int64_t> sids = {200 + 10 * ti, 201 + 10 * ti, 202 + 10 * ti, 203 + 10 * ti};
                if (!run_multi_spec(sids, temp, seed, spec4)) { std::printf("spec walk fail\n"); return 3; }
                for (int i = 0; i < 4; ++i) {
                    char tag[64];
                    std::snprintf(tag, sizeof tag, "mp%d t%.1f stream %d", phase, temp, i);
                    cmp_walk(spec4[(size_t) i], base4[(size_t) i], tag, binding);
                    nan_all += spec4[(size_t) i].nan + base4[(size_t) i].nan;
                }
                census("spec walk");
            }
            std::printf("  spec windows %lld rounds %lld accepted %lld mean_acc %.2f (diagnostic, all-rounds basis)\n",
                        (long long) spec_wins, (long long) spec_rounds, (long long) spec_accepted,
                        spec_rounds ? (double) spec_accepted / (double) spec_rounds : 0.0);
            clause(spec_wins > 0, "no multi-stream spec window ran");
            // ROUND 3 (msg_afb483855f9d): mp2 binds mean_acc on the DRAFTED-ROUNDS basis; the
            // all-rounds line above is diagnostic.  mp3 keeps the print REPORT-only - the
            // pre-registered table binds multi_mean_acc >= 1.5 to mp2 only ("mp3 bf16 sanity").
            std::printf("  spec drafted rounds %lld accepted_on_drafted %lld mean_acc_drafted %.3f%s\n",
                        (long long) spec_drafted_rounds, (long long) spec_acc_on_drafted,
                        spec_drafted_rounds ? (double) spec_acc_on_drafted / (double) spec_drafted_rounds : 0.0,
                        binding ? " (BINDING)" : " (report)");
            if (binding)
                clause(spec_drafted_rounds > 0 &&
                       (double) spec_acc_on_drafted / (double) spec_drafted_rounds >= 1.5,
                       "multi_mean_acc (drafted-rounds basis) below 1.5");
            clause(rep_all > 0, "the canonical keys never replayed");
            clause(repfail_all == 0, "spec_graph repatch failures");
            clause(spin_all == 0, "spec_graph spin/wait nodes");
            // ROUND 2 probe fix: the 12-key cap law is on DISTINCT active keys (the board clause is
            // spec_keys <= 12).  cap_all summed the CUMULATIVE captures counter once per temperature
            // walk, double-counting the same keys (8 distinct keys printed 8+8=16 in gate-3 r2).
            clause(keys_max <= 12, "spec_graph active keys exceed 12");
            std::printf("  (report) spec_graph captures summed over walks %lld (cumulative counter, not distinct)\n",
                        (long long) cap_all);
            clause(nan_all == 0, "NaN in the walks");
            if (binding) {
                clause(worst_rel < 1e-5, "state rel_L2 against the k=1 walk exceeds 1e-5");
                clause(tok_match == tok_total, "spec walk tokens differ from the k=1 walk");
            } else {
                clause(worst_norm_ratio <= 1.25, "bf16 state norm ratio exceeds 1.25");
            }
        }

        {
            const auto& ps = pool.stats();
            kv_leaks = (int64_t) kv.census().leaks;
            pool_leaks = (int64_t) pool.leak_count();
            spec_keys_at_teardown = hook.spec_graph_active_keys();
            size_t f0 = 0;   // M6-Win: t0 was never read (MSVC C4189); cudaMemGetInfo below fills total_b
            cudaMemGetInfo(&f0, &total_b);
            std::printf("before teardown: device free %zu MiB | pool minted %lld kv %lld state %lld outstanding %lld\n",
                        f0 / MiB, (long long) ps.minted_chunks, (long long) ps.kv_chunks,
                        (long long) ps.state_chunks, (long long) ps.outstanding);
            hook.close();
            std::printf("leaks after teardown: kv %lld pool %lld | spec keys at teardown %lld\n",
                        (long long) kv_leaks, (long long) pool_leaks, (long long) spec_keys_at_teardown);
        }
    }

    size_t free_end = 0;
    cudaMemGetInfo(&free_end, &total_b);
    const int64_t lost_mib = ((int64_t) free_start - (int64_t) free_end) / MiB;
    const int64_t slack_mib = 64 + 20 * (spec_keys_at_teardown > 0 ? spec_keys_at_teardown : 0);
    std::printf("vram: %zu -> %zu MiB (lost %lld MiB, slack %lld = 64 + 20 * spec_keys %lld)\n",
                free_start / MiB, free_end / MiB, (long long) lost_mib, (long long) slack_mib,
                (long long) spec_keys_at_teardown);
    // The ledger binds the cudaMemGetInfo slack clause to MP1 only ("mp1 ... cudaMemGetInfo slack
    // <= 64+20*spec_keys"); mp2/mp3 bind leaks==0 but not the slack number.  The print stays for
    // every phase as REPORT telemetry; the clause fires only where the table binds it.
    if (phase == 1)
        clause(lost_mib <= slack_mib, "VRAM lost after teardown exceeds CUDA's noise for this key count");
    clause(kv_leaks == 0, "the KV pool's leak census is not empty after teardown");
    clause(pool_leaks == 0, "the VramPool's leak count is not zero after teardown");
    std::fflush(stdout);
    std::printf("SPECPILOT PROBE %s (mp%d, clause failures %lld)\n", mp_fail ? "FAIL" : "PASS", phase,
                (long long) mp_fail);
    std::fflush(stdout);
    return mp_fail ? 1 : 0;
}

// ------------------------------------------------- §347 M3-1: the coalesce probes (gate 3 co1/co2)
//
// co1 (--coalesce-probe --co 1): four streams x 1,024 cells = 4,096 rows in ONE bulk_prefill_multi pass
// against four single-slot passes over the same prompts.  The prompts share their first 512 cells (file 0's
// head) and diverge for the next 512 (each file's own), so the per-stream state families genuinely carry
// different histories by the suffix.  Clauses: the M==1 wrapper (bulk_prefill_multi with one segment) is
// BIT-EXACT against the shipped bulk_prefill entry (max abs diff 0.000e+00); the M==4 pass holds rel_L2
// < 2e-3 in fp32, a bf16 norm ratio <= 1.25, >= 98 pct greedy token match over the 256 stride rows per
// stream, 0 NaN, 0 cross-stream corruption (each stream matches ITS OWN baseline, and the worst cross-
// stream match is printed for the record), and expert H2D < 0.55x of the four separate passes.
//
// co2 (--coalesce-probe --co 2): the cold co-prefill proof.  Four streams share a 1,024-cell prefix and
// diverge for 512.  The leader reads the prefix ONCE and seals it; every follower's seal dedups onto the
// owner page - the clause is physical refcount == 4 on every prefix page of every QSA layer and 0 dup
// pages kept - and adopts the leader's saved state at the boundary.  The four 512-cell suffixes then ride
// ONE multi-segment pass.  The suffix logits must match a full-prompt single-slot baseline at the same
// absolute positions: 0 corruption (fp32: rel_L2 < 2e-3 and 100 pct token match; bf16: norm ratio <= 1.25
// and >= 98 pct), 0 NaN, 0 leaks.
struct CoSink {
    std::vector<float> rows;         // vocab-stride rows in emission order
    std::vector<int64_t> pos;        // absolute position of each row
    std::vector<int32_t> argmax;
    int64_t nan = 0;
    bool failed = false;
};

static void co_sink_cb(void* ctx, int64_t abs_pos, const float* dev_logits) {
    CoSink* snk = (CoSink*) ctx;
    const int64_t V = kCompiledGeometry.n_vocab;
    static std::vector<float> row;   // the callback runs after the head's stream sync, so a sync copy is safe
    if (row.size() != (size_t) V) row.resize((size_t) V);
    if (cudaMemcpy(row.data(), dev_logits, (size_t) V * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        snk->failed = true;
        return;
    }
    float bv = row[0];
    int64_t best = 0;
    for (int64_t v = 0; v < V; ++v) {
        if (std::isnan(row[(size_t) v])) ++snk->nan;
        if (row[(size_t) v] > bv) { bv = row[(size_t) v]; best = v; }
    }
    snk->rows.insert(snk->rows.end(), row.begin(), row.end());
    snk->pos.push_back(abs_pos);
    snk->argmax.push_back((int32_t) best);
}

// Compare two sinks row-for-row (same absolute positions expected).
struct CoDiff {
    double max_abs = 0.0, rel_l2 = 0.0, norm_ratio = 0.0, worst_row_ratio = 0.0;
    int64_t tok_match = 0, tok_n = 0, pos_mismatch = 0;
};
static CoDiff co_compare(const CoSink& a, const CoSink& b) {   // a = candidate, b = baseline
    CoDiff d;
    const int64_t V = kCompiledGeometry.n_vocab;
    const size_t n = std::min(a.pos.size(), b.pos.size());
    double num = 0.0, den = 0.0, na = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (a.pos[i] != b.pos[i]) { ++d.pos_mismatch; continue; }
        const float* ra = a.rows.data() + i * (size_t) V;
        const float* rb = b.rows.data() + i * (size_t) V;
        double row_num = 0.0, row_b = 0.0, row_a = 0.0;
        for (int64_t v = 0; v < V; ++v) {
            const double df = (double) ra[v] - (double) rb[v];
            if (std::fabs(df) > d.max_abs) d.max_abs = std::fabs(df);
            row_num += df * df;
            row_b += (double) rb[v] * rb[v];
            row_a += (double) ra[v] * ra[v];
        }
        num += row_num;
        den += row_b;
        na += row_a;
        if (row_b > 0.0) {
            const double rr = std::sqrt(row_a / row_b);
            if (rr > d.worst_row_ratio) d.worst_row_ratio = rr;
        }
        if (a.argmax[i] == b.argmax[i]) ++d.tok_match;
        ++d.tok_n;
    }
    if (den > 0.0) {
        d.rel_l2 = std::sqrt(num / den);
        d.norm_ratio = std::sqrt(na / den);
    }
    return d;
}

int coalesce_probe_mode(const std::string& spec, int phase, bool hits) {
    std::printf("== M3-1 coalesce probe co%d (%s) ==\n", phase, g_gdn_bf16 ? "bf16" : "fp32");
    if (phase != 1 && phase != 2) { std::printf("--co wants 1 or 2\n"); return 2; }
    std::string err;
    std::vector<std::vector<int32_t>> files;
    {
        size_t at = 0;
        while (at <= spec.size()) {
            size_t comma = spec.find(',', at);
            const std::string path = spec.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            std::FILE* f = std::fopen(path.c_str(), "rb");
            if (!f) { std::printf("cannot open %s\n", path.c_str()); return 2; }
            std::vector<int32_t> toks;
            long v;
            while (std::fscanf(f, "%ld", &v) == 1) toks.push_back((int32_t) v);
            std::fclose(f);
            if (toks.empty()) { std::printf("%s holds no tokens\n", path.c_str()); return 2; }
            files.push_back(std::move(toks));
            if (comma == std::string::npos) break;
            at = comma + 1;
        }
    }
    if (files.size() != 4) { std::printf("the coalesce probes take exactly 4 token files, got %zu\n", files.size()); return 2; }
    const int64_t shared = phase == 1 ? 512 : 1024;
    const int64_t suffix = phase == 1 ? 512 : 512;
    const int64_t plen = shared + suffix;
    for (auto& f : files)
        if ((int64_t) f.size() < plen) { std::printf("a file holds %zu tokens, the probe needs %lld\n", f.size(), (long long) plen); return 2; }
    std::vector<std::vector<int32_t>> prompts(4);
    for (int i = 0; i < 4; ++i) {
        prompts[(size_t) i].assign(files[0].begin(), files[0].begin() + shared);
        prompts[(size_t) i].insert(prompts[(size_t) i].end(), files[(size_t) i].begin() + shared,
                                   files[(size_t) i].begin() + plen);
    }

    ModelCore mc;
    ModelCore::Config mcfg;
    mcfg.pack_dir = g_pack_dir;
    mcfg.native_shards = {g_native_gguf, g_ple_gguf};
    mcfg.expert_profile = g_expert_profile;
    if (!mc.open(mcfg, err)) { std::printf("MODEL LOAD FAIL: %s\n", err.c_str()); return 2; }
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    if (!err.empty()) { std::printf("geometry: %s\n", err.c_str()); return 2; }
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    VramPool pool;
    CHECK(pool.open((int64_t) free_b - 640 * MiB, 0, err), "pool open: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 65536, err), "kv open: %s", err.c_str());
    StreamStatePool states;
    CHECK(states.open(kCompiledGeometry, pool, err, g_gdn_bf16), "states open: %s", err.c_str());
    PrefixRadixIndex radix;
    CompositionHook hook;
    CompositionHook::Config hcfg;
    hcfg.gdn_bf16 = g_gdn_bf16;
    hcfg.use_hits = hits;
    hcfg.ple_gguf = g_ple_gguf;
    hcfg.native_gguf = g_native_gguf;
    // co1 phase D streams 4,096 cells through one stream, so the slot tables must be sized for it.
    hcfg.max_cells = (std::max<int64_t>(plen, phase == 1 ? 4096 : 0) + 128 + 63) / 64 * 64;
    if (hits && !mc.open_expert_tier((int64_t) tier_budget_mib(1 << 20) * MiB, tier_reserve_mib(), err))
        { std::printf("EXPERT TIER FAIL: %s\n", err.c_str()); return 3; }
    if (hits && !mc.fill_expert_tier(err))
        { std::printf("EXPERT TIER FILL FAIL: %s\n", err.c_str()); return 3; }
    if (!hook.open(mc, kv, states, hcfg, err)) { std::printf("HOOK OPEN FAIL: %s\n", err.c_str()); return 2; }
    WideBatchExecutor ex;
    {
        std::vector<LayerHook*> hs((size_t) kCompiledGeometry.n_layers, &hook);
        CHECK(ex.open((int) kCompiledGeometry.n_layers, hs, err), "executor open: %s", err.c_str());
    }

    struct StreamRun {
        std::vector<int32_t> toks;
        int64_t pos = 0;
        int64_t seal_base = 0;   // logical page index of r.cur[0] (set when a chunk's claim starts)
        std::vector<PageId> sealed, cur, held_new;
        std::vector<uint64_t> keys;
    };
    const int64_t n_qsa = kCompiledGeometry.n_qsa_layers();
    std::vector<StreamRun> runs(4);
    for (int i = 0; i < 4; ++i) runs[(size_t) i].toks = prompts[(size_t) i];
    auto claim_pages = [&](StreamRun& r, int64_t from_logical, int64_t n_pages) -> bool {
        // Pages claimed for a chunk ACCUMULATE in r.cur: logical page k lives at
        // (k - r.seal_base) * n_qsa and seal_pages consumes it in place.  The old per-page
        // r.cur.assign() left only the LAST claimed page visible, so every seal in a chunk
        // re-sealed that one page: the co2 refcount-49 and the leak counts were this probe bug,
        // not the engine.
        if (r.cur.empty()) r.seal_base = from_logical;
        for (int64_t k = 0; k < n_pages; ++k)
            for (int64_t q = 0; q < n_qsa; ++q) {
                const PageId p = kv.alloc_page((int) q);
                if (p == kNoPage) return false;
                r.cur.push_back(p);
                r.held_new.push_back(p);
            }
        return true;
    };
    auto seal_pages = [&](StreamRun& r, int64_t logical, int* n_dedup = nullptr,
                          std::vector<PageId>* owners = nullptr) {
        const int32_t* toks = r.toks.data() + logical * geo.page_tokens;
        const uint64_t parent = r.keys.empty() ? 0 : r.keys[(size_t) logical - 1];
        const uint64_t key = PrefixRadixIndex::seal_key(parent, toks, geo.page_tokens);
        r.keys.push_back(key);
        const size_t base = (size_t) (logical - r.seal_base) * (size_t) n_qsa;
        for (int64_t q = 0; q < n_qsa; ++q) {
            const PageId mine = r.cur[base + (size_t) q];
            bool deduped = false;
            // The serve seal law: hand seal_page the PARENT key, never the page's own key (double-hashing
            // orphans the entry from release; the §335 probe112 lesson).  r.keys stores the page's own key,
            // which is exactly what seal_page computes from (parent, tokens).
            const PageId owner = radix.seal_page(kv, (int) q, parent, toks, mine, deduped);
            if (deduped) {
                if (n_dedup) ++*n_dedup;
                for (auto& p : r.held_new)
                    if (p == mine) { p = kNoPage; break; }
            }
            r.cur[base + (size_t) q] = kNoPage;   // consumed: ownership moved to the sealed chain
            if (owners) owners->push_back(owner);
            r.sealed.push_back(owner);
        }
    };
    auto push_tables = [&](int64_t s) -> bool {
        StreamRun& r = runs[(size_t) s];
        std::vector<PageId> all = r.sealed;
        for (PageId p : r.cur)
            if (p != kNoPage) all.push_back(p);
        return hook.update_pages(s, all, err);
    };
    auto bind_all = [&]() -> bool {
        for (int64_t s = 0; s < 4; ++s)
            if (!hook.bind_stream(s, {}, err)) { std::printf("bind fail: %s\n", err.c_str()); return false; }
        return true;
    };
    auto unbind_all = [&]() { for (int64_t s = 0; s < 4; ++s) hook.unbind_stream(s); };
    auto reset_runs = [&]() {
        for (auto& r : runs) { r.pos = 0; r.seal_base = 0; r.sealed.clear(); r.cur.clear(); r.held_new.clear(); r.keys.clear(); }
    };
    // Release every page the runs still hold (the tap-probe convention: held_new back to the pool, then close).
    auto release_all = [&]() {
        for (auto& r : runs) for (PageId p : r.held_new) if (p != kNoPage) kv.release_page(p);
    };
    // Give back the sealed pages too: the documented holder's release, key by key.  co2 needs this between
    // the baseline and the coalesced wave - the baseline's four runs share the same prefix and would leave
    // owners in the radix, so the wave's refcount clause would read the baseline's refs, not the wave's.
    auto release_sealed = [&]() {
        for (auto& r : runs)
            for (size_t k = 0; k < r.keys.size(); ++k)
                for (int64_t q = 0; q < n_qsa; ++q) {
                    const PageId pg = r.sealed[k * (size_t) n_qsa + (size_t) q];
                    radix.release(kv, (int) q, r.keys[k], pg);
                    // Ownership now lives in the sealed chain: drop it from held_new so a later
                    // release_all() cannot double-release the same physical page.
                    for (auto& p : r.held_new)
                        if (p == pg) { p = kNoPage; break; }
                }
    };

    // Run one prompt through the shipped single-slot entry, chunked to the granted width, logits at stride 4.
    auto run_single = [&](int seg, int64_t from, int64_t to, int64_t width, CoSink* sink) -> bool {
        StreamRun& r = runs[(size_t) seg];
        int64_t pos = from;
        while (pos < to) {
            const int64_t take = std::min(width, to - pos);
            if (!claim_pages(r, pos / geo.page_tokens, take / geo.page_tokens)) {
                std::printf("POOL REFUSED at stream %d pos %lld\n", seg, (long long) pos);
                return false;
            }
            if (!push_tables(seg)) { std::printf("tables: %s\n", err.c_str()); return false; }
            if (!hook.bulk_prefill(seg, r.toks.data() + pos, take, pos, ex.stream(), err,
                                   4, sink ? co_sink_cb : nullptr, sink)) {
                std::printf("bulk_prefill fail: %s\n", err.c_str());
                return false;
            }
            for (int64_t k = pos / geo.page_tokens; k < (pos + take) / geo.page_tokens; ++k)
                seal_pages(r, k);
            r.pos = pos + take;
            pos += take;
        }
        return true;
    };

    auto bulk_stats_snapshot = [&]() {
        const auto& bs = hook.bulk_stats();
        return std::make_pair(bs.h2d_bytes, bs.rows);
    };

    int rc = 0;
    if (phase == 1) {
        // ---- phase A: the shipped entry, four single-slot passes (the baseline + the H2D denominator).
        std::vector<CoSink> A(4), B(4), C(4);
        const int64_t width = 1024;
        // Bind BEFORE bulk_open: the arena mint takes the pool headroom the state blocks need, and a
        // state handle minted after it is refused (the decode probe's order - bind, then open).
        if (!bind_all()) return 2;
        if (!hook.bulk_open(width, err)) { std::printf("bulk_open(%lld): %s\n", (long long) width, err.c_str()); return 3; }
        const int64_t granted = std::min<int64_t>(width, std::max<int64_t>(64, hook.bulk_rows() / 64 * 64));
        std::printf("co1: bulk width granted %lld (asked %lld)\n", (long long) hook.bulk_rows(), (long long) width);
        auto s0 = bulk_stats_snapshot();
        for (int i = 0; i < 4; ++i)
            if (!run_single(i, 0, plen, granted, &A[(size_t) i])) return 2;
            hook.bulk_close();   // one arena per bulk_open: close before the next open (the serve pairing)
            unbind_all();        // fresh StreamCtx per phase: pos_next must restart at 0 for the next phase
            release_sealed();    // and the phase's pages back through the radix, or the leak clause reads the sum
            reset_runs();
            auto s1 = bulk_stats_snapshot();
            const double h2dA = (double) (s1.first - s0.first);
            // ---- phase B: the M==1 wrapper, one segment per call: must be BIT-EXACT against A.
            if (!bind_all()) return 2;
            if (!hook.bulk_open(width, err)) { std::printf("bulk_open(B %lld): %s\n", (long long) width, err.c_str()); return 3; }
            for (int i = 0; i < 4; ++i) {
            StreamRun& r = runs[(size_t) i];
            int64_t pos = 0;
            while (pos < plen) {
                const int64_t take = std::min(granted, plen - pos);
                if (!claim_pages(r, pos / 64, take / 64)) return 2;
                if (!push_tables(i)) return 2;
                CompositionHook::BulkSegment bs;
                bs.stream_id = i;
                bs.tokens = r.toks.data() + pos;
                bs.n = take;
                bs.pos0 = pos;
                bs.logits_stride = 4;
                bs.on_logits = co_sink_cb;
                bs.cb_ctx = &B[(size_t) i];
                if (!hook.bulk_prefill_multi({bs}, ex.stream(), err)) { std::printf("M==1 wrapper fail: %s\n", err.c_str()); return 2; }
                for (int64_t k = pos / geo.page_tokens; k < (pos + take) / geo.page_tokens; ++k) seal_pages(r, k);
                r.pos = pos + take;
                pos += take;
            }
        }
        hook.bulk_close();
        unbind_all();
        release_sealed();
        auto s2 = bulk_stats_snapshot();
        // ---- phase C: ONE M==4 pass over 4,096 rows.
        reset_runs();
        if (!bind_all()) return 2;
        if (!hook.bulk_open(4 * width, err)) { std::printf("bulk_open(4096): %s\n", err.c_str()); return 3; }
        const int64_t granted4 = std::min<int64_t>(4 * width, std::max<int64_t>(64, hook.bulk_rows() / 64 * 64));
        std::printf("co1: M==4 width granted %lld (asked %lld)\n", (long long) hook.bulk_rows(), (long long) (4 * width));
        {
            std::vector<CompositionHook::BulkSegment> bs;
            for (int i = 0; i < 4; ++i) {
                StreamRun& r = runs[(size_t) i];
                if (granted4 >= 4 * width) {
                    if (!claim_pages(r, 0, plen / 64)) return 2;
                    if (!push_tables(i)) return 2;
                    CompositionHook::BulkSegment one;
                    one.stream_id = i;
                    one.tokens = r.toks.data();
                    one.n = plen;
                    one.pos0 = 0;
                    one.logits_stride = 4;
                    one.on_logits = co_sink_cb;
                    one.cb_ctx = &C[(size_t) i];
                    bs.push_back(one);
                }
            }
            if (granted4 >= 4 * width) {
                if (!hook.bulk_prefill_multi(bs, ex.stream(), err)) { std::printf("M==4 pass fail: %s\n", err.c_str()); return 2; }
                for (int i = 0; i < 4; ++i) {
                    StreamRun& r = runs[(size_t) i];
                    for (int64_t k = 0; k < plen / geo.page_tokens; ++k) seal_pages(r, k);
                    r.pos = plen;
                }
            } else {
                std::printf("co1: the granted width %lld cannot hold 4x1024 in one pass\n", (long long) granted4);
                ++g_failures;
                rc = 3;
            }
        }
        hook.bulk_close();
        unbind_all();
        auto s3 = bulk_stats_snapshot();
        const double h2dC = (double) (s3.first - s2.first);
        // ---- score.
        double b_exact = 0.0;
        for (int i = 0; i < 4; ++i) {
            CoDiff d = co_compare(B[(size_t) i], A[(size_t) i]);
            if (d.max_abs > b_exact) b_exact = d.max_abs;
            CHECK(d.pos_mismatch == 0 && d.tok_n == 257, "co1 B seg %d: %lld head rows, %lld pos mismatches",
                  i, (long long) d.tok_n, (long long) d.pos_mismatch);
        }
        std::printf("co1 M==1 wrapper vs shipped entry: max abs diff %.3e\n", b_exact);
        CHECK(b_exact == 0.0, "the M==1 wrapper must be bit-exact (0.000e+00), got %.3e", b_exact);
        double worst_rel = 0.0, worst_ratio = 0.0, worst_cross = 0.0;
        int64_t match_tot = 0;
        for (int i = 0; i < 4; ++i) {
            CoDiff d = co_compare(C[(size_t) i], A[(size_t) i]);
            CHECK(d.pos_mismatch == 0 && d.tok_n == 257, "co1 C seg %d: %lld head rows, %lld pos mismatches",
                  i, (long long) d.tok_n, (long long) d.pos_mismatch);
            for (int j = 0; j < 4; ++j) {
                if (j == i) continue;
                CoDiff x = co_compare(C[(size_t) i], A[(size_t) j]);
                const double m = x.tok_n ? (double) x.tok_match / (double) x.tok_n : 0.0;
                if (m > worst_cross) worst_cross = m;
            }
            std::printf("co1 M==4 seg %d: rel_L2 %.3e  norm ratio %.4f  worst-row ratio %.4f  "
                        "token match %lld/%lld  max abs %.3e\n",
                        i, d.rel_l2, d.norm_ratio, d.worst_row_ratio,
                        (long long) d.tok_match, (long long) d.tok_n, d.max_abs);
            // Divergence onset: where along the prompt does the first argmax flip sit?  A prefix-local
            // onset says state/positions broke; an onset deep in the suffix says late-stage drift.
            {
                int64_t first_bad = -1, pre_m = 0, pre_n = 0, suf_m = 0, suf_n = 0;
                const CoSink& cs = C[(size_t) i];
                const CoSink& bs = A[(size_t) i];
                const size_t nn = std::min(cs.pos.size(), bs.pos.size());
                for (size_t r = 0; r < nn; ++r) {
                    if (cs.pos[r] != bs.pos[r]) continue;
                    const bool m = cs.argmax[r] == bs.argmax[r];
                    if (!m && first_bad < 0) first_bad = cs.pos[r];
                    if (cs.pos[r] < shared) { pre_m += m; ++pre_n; } else { suf_m += m; ++suf_n; }
                }
                std::printf("co1 seg %d onset: first flip at pos %lld; prefix match %lld/%lld, suffix match %lld/%lld\n",
                            i, (long long) first_bad, (long long) pre_m, (long long) pre_n,
                            (long long) suf_m, (long long) suf_n);
            }
            if (d.rel_l2 > worst_rel) worst_rel = d.rel_l2;
            if (d.norm_ratio > worst_ratio) worst_ratio = d.norm_ratio;
            match_tot += d.tok_match;
            CHECK(d.tok_n == 0 || (double) d.tok_match / (double) d.tok_n >= 0.98,
                  "co1 seg %d: greedy token match %lld/%lld under 98 pct", i,
                  (long long) d.tok_match, (long long) d.tok_n);
        }
        std::printf("co1: worst rel_L2 %.3e  worst norm ratio %.4f  worst cross-stream match %.3f\n",
                    worst_rel, worst_ratio, worst_cross);
        if (g_gdn_bf16) CHECK(worst_ratio <= 1.25, "co1 bf16: norm ratio %.4f over 1.25", worst_ratio);
        else CHECK(worst_rel < 2e-3, "co1 fp32: rel_L2 %.3e over 2e-3", worst_rel);
        int64_t nan_tot = 0;
        for (int i = 0; i < 4; ++i) nan_tot += A[(size_t) i].nan + B[(size_t) i].nan + C[(size_t) i].nan;
        CHECK(nan_tot == 0, "co1: %lld NaN logits", (long long) nan_tot);
        const double ratio = h2dA > 0.0 ? h2dC / h2dA : 0.0;
        std::printf("co1 h2d: 4 separate passes %.1f MiB (%lld rows) | one M==4 pass %.1f MiB (%lld rows) | ratio %.3f\n",
                    h2dA / (1024.0 * 1024.0), (long long) (s1.second - s0.second),
                    h2dC / (1024.0 * 1024.0), (long long) (s3.second - s2.second), ratio);
        CHECK(h2dA > 0.0 && ratio < 0.55, "co1: expert H2D ratio %.3f must be < 0.55 (A %.0f B %.0f C %.0f bytes)",
              ratio, h2dA, (double) (s2.first - s1.first), h2dC);
        (void) match_tot;
        // ---- phase D (diagnostic): width-invariance of the SHIPPED single-slot pass.  The same
        // 4,096-token stream (the four prompts end to end) runs on stream 0 chunked at 1,024 and
        // in ONE 4,096-row pass.  If the shipped pass is not width-invariant, the co1 bars measure
        // the engine's own chunking sensitivity, not the coalescing.  Reported for the packet.
        {
            std::vector<int32_t> cat;
            for (int i = 0; i < 4; ++i) {
                const std::vector<int32_t>& p = prompts[(size_t) i];
                cat.insert(cat.end(), p.begin(), p.end());
            }
            release_sealed();
            reset_runs();
            runs[0].toks = cat;
            if (!bind_all()) return 2;
            if (!hook.bulk_open(4096, err)) { std::printf("bulk_open(4096 D1): %s\n", err.c_str()); return 3; }
            if (hook.bulk_rows() < 4096) {
                std::printf("co1 D: granted width %lld cannot hold 4096 rows\n", (long long) hook.bulk_rows());
                ++g_failures;
            } else {
                std::vector<CoSink> D1(1), D2(1);
                if (!run_single(0, 0, 4096, 1024, &D1[0])) return 2;
                hook.bulk_close();
                unbind_all();
                release_sealed();
                reset_runs();
                runs[0].toks = cat;
                if (!bind_all()) return 2;
                if (!hook.bulk_open(4096, err)) { std::printf("bulk_open(4096 D2): %s\n", err.c_str()); return 3; }
                if (!run_single(0, 0, 4096, 4096, &D2[0])) return 2;
                const CoDiff d = co_compare(D2[0], D1[0]);
                std::printf("co1 D width-invariance (single-slot 4x1024 vs one 4096): rel_L2 %.3e  "
                            "norm ratio %.4f  token match %lld/%lld  max abs %.3e\n",
                            d.rel_l2, d.norm_ratio, (long long) d.tok_match, (long long) d.tok_n, d.max_abs);
            }
            hook.bulk_close();
            unbind_all();
        }
    } else {
        // ---- co2: cold co-prefill.  Baseline first: four full 1,536-cell prompts, single-slot.
        std::vector<CoSink> base(4), coal(4);
        if (!bind_all()) return 2;
        if (!hook.bulk_open(plen, err)) { std::printf("bulk_open(%lld): %s\n", (long long) plen, err.c_str()); return 3; }
        const int64_t granted = std::min<int64_t>(plen, std::max<int64_t>(64, hook.bulk_rows() / 64 * 64));
        for (int i = 0; i < 4; ++i)
            if (!run_single(i, 0, plen, granted, &base[(size_t) i])) return 2;
        hook.bulk_close();
        unbind_all();
        // The baseline's pages go back through radix.release, key by key: every sealed page (suffix pages
        // included) is released exactly once there, and the deduped duplicates were already given back by
        // seal_page.  release_all() on top of it would double-release the suffix pages.
        release_sealed();   // the baseline's owners must be gone before the wave re-seals the same prefix
        reset_runs();
        // ---- the coalesced wave: leader reads the 1,024-cell prefix once; followers dedup-seal and adopt.
        if (!bind_all()) return 2;
        if (!hook.bulk_open(shared, err)) { std::printf("bulk_open(wave %lld): %s\n", (long long) shared, err.c_str()); return 3; }
        const int64_t granted_w = std::min<int64_t>(shared, std::max<int64_t>(64, hook.bulk_rows() / 64 * 64));
        StreamRun& L = runs[0];
        {
            int64_t pos = 0;
            while (pos < shared) {
                const int64_t take = std::min(granted_w, shared - pos);
                if (!claim_pages(L, pos / 64, take / 64)) return 2;
                if (!push_tables(0)) return 2;
                if (!hook.bulk_prefill(0, L.toks.data() + pos, take, pos, ex.stream(), err)) { std::printf("leader prefix: %s\n", err.c_str()); return 2; }
                for (int64_t k = pos / geo.page_tokens; k < (pos + take) / geo.page_tokens; ++k) seal_pages(L, k);
                pos += take;
            }
        }
        L.pos = shared;
        // Diagnostic: the owner's holder count straight after the leader's own seals (want 1 per page).
        {
            int64_t lb_min = 1 << 30, lb_max = 0;
            for (int64_t k = 0; k < shared / geo.page_tokens; ++k)
                for (int64_t q = 0; q < n_qsa; ++q) {
                    const int32_t rc0 = kv.refcount(L.sealed[(size_t) (k * n_qsa + q)]);
                    lb_min = std::min<int64_t>(lb_min, rc0);
                    lb_max = std::max<int64_t>(lb_max, rc0);
                }
            std::printf("co2 diag: owner refcount after leader seals: min %lld max %lld (want 1)\n",
                        (long long) lb_min, (long long) lb_max);
        }
        int dedup_seals = 0;   // the seal_pages lambda counts dedups in an int*
        std::vector<PageId> owners;
        for (int i = 1; i < 4; ++i) {
            StreamRun& f = runs[(size_t) i];
            if (!claim_pages(f, 0, shared / 64)) return 2;
            for (int64_t k = 0; k < shared / geo.page_tokens; ++k) seal_pages(f, k, &dedup_seals);
        }
        // Physical refcount == 4 on every prefix page of every QSA layer, and 0 dup pages kept.
        int64_t ref_bad = 0, refs_min = 1 << 30, refs_max = 0;
        for (int64_t k = 0; k < shared / geo.page_tokens; ++k)
            for (int64_t q = 0; q < n_qsa; ++q) {
                const PageId owner = L.sealed[(size_t) (k * n_qsa + q)];
                const int32_t rcnt = kv.refcount(owner);
                if (rcnt != 4) ++ref_bad;
                refs_min = std::min<int64_t>(refs_min, rcnt);
                refs_max = std::max<int64_t>(refs_max, rcnt);
                owners.push_back(owner);
            }
        std::printf("co2: prefix pages %lld x %lld layers: refcount min %lld max %lld, wrong %lld; dedup seals %lld "
                    "(want %lld page-seals)\n",
                    (long long) (shared / geo.page_tokens), (long long) n_qsa,
                    (long long) refs_min, (long long) refs_max, (long long) ref_bad,
                    (long long) dedup_seals, (long long) (3 * shared / geo.page_tokens * n_qsa));
        CHECK(ref_bad == 0, "co2: %lld prefix pages without physical refcount 4", (long long) ref_bad);
        CHECK(dedup_seals == 3 * shared / geo.page_tokens * n_qsa,
              "co2: %lld follower page-seals deduped, want every one (%lld)", (long long) dedup_seals,
              (long long) (3 * shared / geo.page_tokens * n_qsa));
        // Adopt the leader's state at the boundary.
        const int64_t sb = hook.state_bytes(0);
        std::vector<char> block((size_t) sb);
        int64_t pos_out = -1;
        if (!hook.save_state(0, block.data(), &pos_out, ex.stream())) { std::printf("save_state: %s\n", err.c_str()); return 2; }
        CHECK(pos_out == shared, "co2: save_state pos_out %lld, want %lld", (long long) pos_out, (long long) shared);
        for (int i = 1; i < 4; ++i) {
            if (!hook.load_state(i, block.data(), shared, ex.stream())) { std::printf("load_state %d: %s\n", i, err.c_str()); return 2; }
            runs[(size_t) i].pos = shared;
            if (!push_tables(i)) return 2;
        }
        // ---- the four suffixes ride ONE multi-segment pass.
        hook.bulk_close();
        if (!hook.bulk_open(4 * suffix, err)) { std::printf("bulk_open(%lld): %s\n", (long long) (4 * suffix), err.c_str()); return 3; }
        if (hook.bulk_rows() < 4 * suffix) {
            std::printf("co2: the granted width %lld cannot hold 4x%lld suffix rows in one pass\n",
                        (long long) hook.bulk_rows(), (long long) suffix);
            ++g_failures;
            rc = 3;
        } else {
            std::vector<CompositionHook::BulkSegment> bs;
            for (int i = 0; i < 4; ++i) {
                StreamRun& r = runs[(size_t) i];
                if (!claim_pages(r, shared / 64, suffix / 64)) return 2;
                if (!push_tables(i)) return 2;
                CompositionHook::BulkSegment one;
                one.stream_id = i;
                one.tokens = r.toks.data() + shared;
                one.n = suffix;
                one.pos0 = shared;
                one.logits_stride = 4;
                one.on_logits = co_sink_cb;
                one.cb_ctx = &coal[(size_t) i];
                bs.push_back(one);
            }
            if (!hook.bulk_prefill_multi(bs, ex.stream(), err)) { std::printf("co2 suffix pass: %s\n", err.c_str()); return 2; }
            for (int i = 0; i < 4; ++i) {
                StreamRun& r = runs[(size_t) i];
                for (int64_t k = shared / geo.page_tokens; k < plen / geo.page_tokens; ++k) seal_pages(r, k);
                r.pos = plen;
            }
        }
        hook.bulk_close();
        unbind_all();
        // ---- score: suffix rows against the baseline at the same absolute positions.
        double worst_rel = 0.0, worst_ratio = 0.0;
        for (int i = 0; i < 4; ++i) {
            CoSink bl;   // slice the baseline to the suffix window
            const int64_t V = kCompiledGeometry.n_vocab;
            for (size_t r = 0; r < base[(size_t) i].pos.size(); ++r)
                if (base[(size_t) i].pos[r] >= shared) {
                    bl.pos.push_back(base[(size_t) i].pos[r]);
                    bl.argmax.push_back(base[(size_t) i].argmax[r]);
                    const float* row = base[(size_t) i].rows.data() + r * (size_t) V;
                    bl.rows.insert(bl.rows.end(), row, row + V);
                }
            CoDiff d = co_compare(coal[(size_t) i], bl);
            std::printf("co2 seg %d suffix: rel_L2 %.3e  norm ratio %.4f  token match %lld/%lld  max abs %.3e\n",
                        i, d.rel_l2, d.norm_ratio, (long long) d.tok_match, (long long) d.tok_n, d.max_abs);
            CHECK(d.pos_mismatch == 0, "co2 seg %d: %lld position mismatches", i, (long long) d.pos_mismatch);
            if (g_gdn_bf16) {
                CHECK(d.norm_ratio <= 1.25, "co2 bf16 seg %d: norm ratio %.4f over 1.25", i, d.norm_ratio);
                CHECK(d.tok_n == 0 || (double) d.tok_match / (double) d.tok_n >= 0.98,
                      "co2 bf16 seg %d: token match %lld/%lld under 98 pct", i, (long long) d.tok_match, (long long) d.tok_n);   // M6-Win: the seg index was missing for 'seg %d' (MSVC C4473)
            } else {
                CHECK(d.rel_l2 < 2e-3, "co2 fp32 seg %d: rel_L2 %.3e over 2e-3", i, d.rel_l2);
                CHECK(d.tok_match == d.tok_n, "co2 fp32 seg %d: token match %lld/%lld must be exact",
                      i, (long long) d.tok_match, (long long) d.tok_n);   // M6-Win: the seg index was missing for 'seg %d' (MSVC C4473)
            }
            if (d.rel_l2 > worst_rel) worst_rel = d.rel_l2;
            if (d.norm_ratio > worst_ratio) worst_ratio = d.norm_ratio;
        }
        int64_t nan_tot = 0;
        for (int i = 0; i < 4; ++i) nan_tot += base[(size_t) i].nan + coal[(size_t) i].nan;
        CHECK(nan_tot == 0, "co2: %lld NaN logits", (long long) nan_tot);
        std::printf("co2: worst suffix rel_L2 %.3e  worst norm ratio %.4f  NaN %lld\n",
                    worst_rel, worst_ratio, (long long) nan_tot);
    }
    release_sealed();
    release_all();
    const int64_t leaks = kv.census().leaks + pool.leak_count();
    std::printf("teardown: leaks %lld (kv %lld pool %lld)\n", (long long) leaks, (long long) kv.census().leaks,
                (long long) pool.leak_count());
    std::printf("co%d VERDICT %s (g_failures %d leaks %lld)\n", phase, (g_failures || leaks) ? "FAIL" : "PASS",
                g_failures, (long long) leaks);
    ex.close(); hook.close(); kv.close(); states.close(); pool.close(); mc.close();
    return (g_failures || leaks || rc) ? 1 : 0;
}

// §348 M3-2: the graph8 proof ([m3_admit_graph8] graph arm).  kGraphMaxT 4->8 widened the T-key cache;
// this probe rides pure-decode windows at T=5,6,7,8 - the keys the C1..C8 board newly captures - and the
// harness runs it TWICE, DEC_GRAPH=1 and DEC_GRAPH=0, diffing the per-stream sampled tokens for bit-exact
// replay.  Four sub-runs of 5/6/7/8 streams share ONE model load; stream ids stay distinct across them.
// The window loop is decode_mode's, minus the bulk path: graph eligibility needs one row per stream, and
// only the decode windows have it (prefill rows repeat a stream and stay eager, exactly as shipped).
int m3_admit_probe_mode(const std::string& spec, int64_t max_new, bool hits, int64_t prefill_chunk) {
    std::printf("== M3-2 graph8 probe (%s, dec_graph=%d) ==\n", g_gdn_bf16 ? "bf16" : "fp32",
                (int) (hg_env("HG_DEC_GRAPH") ? std::atoi(hg_env("HG_DEC_GRAPH")) : 1));
    std::string err;
    std::FILE* f = std::fopen(spec.c_str(), "rb");
    if (!f) { std::printf("cannot open %s\n", spec.c_str()); return 2; }
    std::vector<int32_t> file_toks;
    long v;
    while (std::fscanf(f, "%ld", &v) == 1) file_toks.push_back((int32_t) v);
    std::fclose(f);
    const int64_t plen = 512;
    if ((int64_t) file_toks.size() < plen + 7 * 64) {
        std::printf("%s holds %zu tokens, the probe needs %lld\n", spec.c_str(), file_toks.size(),
                    (long long) (plen + 7 * 64));
        return 2;
    }
    std::vector<std::vector<int32_t>> prompts(8);
    for (int s = 0; s < 8; ++s)
        prompts[(size_t) s].assign(file_toks.begin() + s * 64, file_toks.begin() + s * 64 + plen);

    ModelCore mc;
    ModelCore::Config mcfg;
    mcfg.pack_dir = g_pack_dir;
    mcfg.native_shards = {g_native_gguf, g_ple_gguf};
    mcfg.expert_profile = g_expert_profile;
    if (!mc.open(mcfg, err)) { std::printf("MODEL LOAD FAIL: %s\n", err.c_str()); return 2; }
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    if (!err.empty()) { std::printf("geometry: %s\n", err.c_str()); return 2; }
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    VramPool pool;
    CHECK(pool.open((int64_t) free_b - 640 * MiB, 0, err), "pool open: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 65536, err), "kv open: %s", err.c_str());
    StreamStatePool states;
    CHECK(states.open(kCompiledGeometry, pool, err, g_gdn_bf16), "states open: %s", err.c_str());
    PrefixRadixIndex radix;
    CompositionHook hook;
    CompositionHook::Config hcfg;
    hcfg.gdn_bf16 = g_gdn_bf16;
    hcfg.use_hits = hits;
    hcfg.ple_gguf = g_ple_gguf;
    hcfg.native_gguf = g_native_gguf;
    hcfg.max_cells = (plen + max_new + 128 + 63) / 64 * 64;
    if (hits && !mc.open_expert_tier((int64_t) tier_budget_mib(1 << 20) * MiB, tier_reserve_mib(), err))
        { std::printf("EXPERT TIER FAIL: %s\n", err.c_str()); return 3; }
    if (hits && !mc.fill_expert_tier(err))
        { std::printf("EXPERT TIER FILL FAIL: %s\n", err.c_str()); return 3; }
    if (!hook.open(mc, kv, states, hcfg, err)) { std::printf("HOOK OPEN FAIL: %s\n", err.c_str()); return 2; }
    WideBatchExecutor ex;
    {
        std::vector<LayerHook*> hs((size_t) kCompiledGeometry.n_layers, &hook);
        CHECK(ex.open((int) kCompiledGeometry.n_layers, hs, err), "executor open: %s", err.c_str());
    }

    struct StreamRun {
        std::vector<int32_t> toks;
        int64_t prompt_len = 0, pos = 0;
        std::vector<PageId> sealed, cur, held_new;
        std::vector<uint64_t> keys;
    };
    const int64_t n_qsa = kCompiledGeometry.n_qsa_layers();
    const int64_t n_vocab = kCompiledGeometry.n_vocab;
    auto claim_page = [&](StreamRun& r) -> bool {
        r.cur.assign((size_t) n_qsa, kNoPage);
        for (int64_t q = 0; q < n_qsa; ++q) {
            r.cur[(size_t) q] = kv.alloc_page((int) q);
            if (r.cur[(size_t) q] == kNoPage) return false;
            r.held_new.push_back(r.cur[(size_t) q]);
        }
        return true;
    };
    auto seal_pages = [&](StreamRun& r, int64_t logical) {
        const int32_t* toks = r.toks.data() + logical * geo.page_tokens;
        const uint64_t parent = r.keys.empty() ? 0 : r.keys[(size_t) logical - 1];
        const uint64_t key = PrefixRadixIndex::seal_key(parent, toks, geo.page_tokens);
        r.keys.push_back(key);
        for (int64_t q = 0; q < n_qsa; ++q) {
            bool deduped = false;
            const PageId owner = radix.seal_page(kv, (int) q, key, toks, r.cur[(size_t) q], deduped);
            if (deduped) for (auto& p : r.held_new)
                if (p == r.cur[(size_t) q]) { p = kNoPage; break; }
            r.sealed.push_back(owner);
        }
        r.cur.clear();
    };
    int base = 0;   // declared before push_tables: the lambda indexes runs by (id - base)
    auto card_mib = []() -> long long {
        // the same census decode_mode prints, so a bind/page failure says what the card had.
        size_t f = 0, t = 0;
        cudaMemGetInfo(&f, &t);
        return (long long) (f / (size_t) MiB);
    };
    std::printf("m3a card after tier fill: %lld MiB free\n", card_mib());
    auto push_tables = [&](int64_t id, std::vector<StreamRun>& runs) -> bool {
        // the stream's slot in THIS sub-run's vector: ids stay globally distinct across sub-runs
        // (graph keys never see a repeated stream id), so index by id - base.
        std::vector<PageId> all = runs[(size_t) (id - base)].sealed;
        for (PageId p : runs[(size_t) (id - base)].cur) all.push_back(p);
        return hook.update_pages(id, all, err);
    };

    int64_t windows_tot = 0;
    double window_ms_sum = 0.0;
    for (int n = 5; n <= 8; ++n) {
        std::vector<StreamRun> runs((size_t) n);
        for (int s = 0; s < n; ++s) {
            runs[(size_t) s].toks = prompts[(size_t) s];
            runs[(size_t) s].prompt_len = plen;
            const int64_t id = base + s;
            if (!hook.bind_stream(id, {}, err)) {
                std::printf("bind fail: %s (card free %lld MiB, bound %d of %d)\n",
                            err.c_str(), card_mib(), s, n);
                return 2;
            }
        }
        std::printf("m3a subrun n=%d bound (card free %lld MiB)\n", n, card_mib());
        const int64_t total_steps = plen + max_new;
        for (int64_t step = 0; step < total_steps; ++step) {
            std::vector<CompositionHook::WindowRow> wrows;
            std::vector<StepRow> srows;
            for (int s = 0; s < n; ++s) {
                StreamRun& r = runs[(size_t) s];
                if (r.pos >= (int64_t) r.toks.size()) continue;
                const int64_t id = base + s;
                const int64_t pos = r.pos;
                int64_t want = 1;
                if (prefill_chunk > 1 && pos < r.prompt_len)
                    want = std::min({prefill_chunk, r.prompt_len - pos, (int64_t) 16 - (int64_t) wrows.size()});
                for (int64_t k = 0; k < want; ++k) {
                    const int64_t p = pos + k;
                    if (p > 0 && p % geo.page_tokens == 0) seal_pages(r, p / geo.page_tokens - 1);
                    if (p % geo.page_tokens == 0 && !claim_page(r)) {
                        std::printf("POOL REFUSED a page at stream %lld pos %lld\n", (long long) id, (long long) p);
                        return 3;
                    }
                    if (p % geo.page_tokens == 0 && !push_tables(id, runs)) { std::printf("tables: %s\n", err.c_str()); return 2; }
                    CompositionHook::WindowRow w;
                    w.stream_id = id; w.token = r.toks[(size_t) p]; w.pos = p; w.first = (p == 0);
                    wrows.push_back(w);
                    StepRow sr; sr.stream_id = id; sr.tokens = 1; sr.prefix_cells = p; sr.decode = true;
                    srows.push_back(sr);
                }
            }
            if (wrows.empty()) break;
            StepBatch batch; batch.rows = srows;
            if (!hook.begin_window(wrows, ex.stream(), err)) { std::printf("begin_window fail: %s\n", err.c_str()); return 2; }
            WideBatchExecutor::Stats st;
            if (!ex.run(batch, StreamDeviceTable{}, st, err)) { std::printf("run fail: %s\n", err.c_str()); return 2; }
            if (!hook.finish_window(wrows, ex.stream(), err)) { std::printf("finish_window fail: %s\n", err.c_str()); return 2; }
            if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::printf("sync fail\n"); return 2; }
            window_ms_sum += st.ms_window; ++windows_tot;
            std::vector<float> row((size_t) n_vocab);
            for (size_t i = 0; i < wrows.size(); ++i) {
                const float* lg = hook.logits_row(i);
                if (!lg) { std::printf("no logits for window row %zu\n", i); return 2; }
                cudaMemcpy(row.data(), lg, (size_t) n_vocab * 4, cudaMemcpyDeviceToHost);
                int64_t best = 0; float bv = row[0];
                for (int64_t t = 1; t < n_vocab; ++t) if (row[(size_t) t] > bv) { bv = row[(size_t) t]; best = t; }
                StreamRun& r = runs[(size_t) wrows[i].stream_id - base];
                if (r.pos + 1 >= (int64_t) r.toks.size() && r.pos + 1 < total_steps) r.toks.push_back((int32_t) best);
                ++r.pos;
            }
        }
        for (int s = 0; s < n; ++s) {
            const int64_t id = base + s;
            std::printf("m3a stream %lld tokens %lld:", (long long) id, (long long) runs[(size_t) s].toks.size());
            for (int64_t i = plen; i < (int64_t) runs[(size_t) s].toks.size(); ++i)
                std::printf(" %d", runs[(size_t) s].toks[(size_t) i]);
            std::printf("\n");
            for (PageId p : runs[(size_t) s].held_new) if (p != kNoPage) kv.release_page(p);
            // The sealed pages are held under their content keys: hand each (key, page) back through the
            // radix release (one holder's release; the pool's refcount decides). Without this the probe
            // leaks every sealed page and the teardown CHECK (kv.close() == 0) fails.
            for (size_t i = 0; i < runs[(size_t) s].keys.size(); ++i)
                for (int64_t q = 0; q < n_qsa; ++q) {
                    const PageId p = runs[(size_t) s].sealed[(size_t) i * (size_t) n_qsa + (size_t) q];
                    if (p != kNoPage) radix.release(kv, (int) q, runs[(size_t) s].keys[i], p);
                }
            hook.unbind_stream(id);
        }
        std::printf("m3a subrun n=%d done (windows %lld, mean %.2f ms)\n", n, (long long) windows_tot,
                    windows_tot ? window_ms_sum / (double) windows_tot : 0.0);
        base += n;
    }

    const auto& hs = hook.stats();
    const auto& c = ex.census();
    std::printf("m3a census: windows %lld mean %.2f ms  dec_graph %d active_keys %lld captures %lld replays %lld "
                "repatches %lld repatch_failures %lld eager_windows %lld spin_wait_nodes %lld\n",
                (long long) windows_tot, windows_tot ? window_ms_sum / (double) windows_tot : 0.0,
                (int) hook.dec_graph_enabled(), (long long) hook.graph_active_keys(),
                (long long) hs.graph_captures, (long long) hs.graph_replays,
                (long long) hs.graph_repatches, (long long) hs.graph_repatch_failures,
                (long long) c.eager_windows, (long long) hs.graph_spin_wait_nodes);
    if (hook.failed()) std::printf("HOOK FAILED at first error: %s\n", hook.error().c_str());
    if (hook.dec_graph_enabled()) {
        // The graph arm's own clauses: keys 5..8 captured, replayed, and the edit table never failed.
        CHECK(!hook.failed(), "graph8 arm: the hook failed: %s", hook.error().c_str());
        CHECK(hs.graph_captures >= 4, "graph8 arm: captures %lld < 4 (keys 5..8 must each capture)",
              (long long) hs.graph_captures);
        CHECK(hs.graph_replays > 0, "graph8 arm: replays %lld, the graphs never rode a window",
              (long long) hs.graph_replays);
        CHECK(hs.graph_repatch_failures == 0, "graph8 arm: repatch_failures %lld", (long long) hs.graph_repatch_failures);
        CHECK(hs.graph_spin_wait_nodes == 0, "graph8 arm: spin_wait_nodes %lld", (long long) hs.graph_spin_wait_nodes);
        std::printf("[m3_admit_graph8 graph8] %s (captures %lld replays %lld repatch_fail %lld spin %lld)\n",
                    g_failures ? "FAIL" : "PASS", (long long) hs.graph_captures, (long long) hs.graph_replays,
                    (long long) hs.graph_repatch_failures, (long long) hs.graph_spin_wait_nodes);
    } else {
        std::printf("[m3_admit_graph8 ctl] DEC_GRAPH=0 arm ran %lld windows eager\n", (long long) windows_tot);
    }
    ex.close(); hook.close();
    const int64_t kv_close = kv.close(), states_close = states.close(), pool_close = pool.close();
    CHECK(kv_close == 0 && states_close == 0 && pool_close == 0,
          "teardown clean: kv %lld states %lld pool %lld", (long long) kv_close, (long long) states_close,
          (long long) pool_close);
    std::printf("== m3_admit_probe: %s (%d failures) ==\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}

// ============================================================================================================
// §366 (350 M5-A): the standalone 2-lane ping-pong micro-probe.
//
// THE QUESTION, AND NOTHING ELSE: does interleaving TWO graphed decode lanes on ONE host thread hide one
// lane's CPU expert-pool wall behind the OTHER lane's graphed GPU front, by enough (>= 1.15x tokens/s over
// the shipped unified graphed T=4) to be worth a second window?  This is a probe, not a feature: nothing
// here merges regardless of outcome.  The only engine-side support it needed is the Config borrow knobs
// (shared pool / RoPE / PLE, window_max_t) and the read-only census accessor - both inert at their defaults.
//
// THE CAPTURE LAW, and why it is CRITICAL.  cudaStreamBeginCapture in cudaStreamCaptureModeThreadLocal is
// per-THREAD, not per-stream: if Lane B's hook entered a capture while Lane A's capture were still open, the
// two captures would merge into ONE graph and the second cudaStreamEndCapture would close both.  The census
// would then describe a graph neither lane can replay and the failure would surface far from its cause, as a
// replay of the wrong launch list.  So the first window of every T-key captures SERIALLY: Lane A's hook
// captures its (T, layer) graphs on stream_A with nothing else in capture, and only then does Lane B's hook
// capture on stream_B.  The loop below gets that for free BY CONSTRUCTION - the prologue runs
// hookA.execute(0, ...) to completion (capture included) before hookB.execute(0, ...) begins - and the
// >= 8 warmup windows put every key's capture in that serial order long before a timed window runs.
// Never wrap two hooks' execute() inside one capture region.
//
// THE PING-PONG SHAPE.  One host thread, two lane streams, one side stream per lane (the CPU-pool stream),
// two events per lane (join / fetch-back): exactly the shipped WideBatchExecutor::eager fork/join WITHIN a
// lane, with the two lanes' halves INTERLEAVED layer by layer ACROSS lanes.  cudaStreamQuery() after each
// execute() is the flush - it pushes the just-issued graph launch to the driver so the GPU starts while the
// thread walks over to the other lane's CPU pool.  cudaStreamQuery never blocks: it returns the stream's
// state, so it cannot become a hidden synchronisation point that would serialise the two lanes.
// ============================================================================================================

struct M5aArm {
    const char* slug = "";
    int hooks = 1;        // 1 = one hook owns every row; 2 = hookA + hookB (hookB borrows pool + RoPE)
    int rows = 4;         // window rows PER LANE (T_lane)
    int streams = 4;      // total active streams
    int ctx = 8192;       // prompt cells per stream, read through bulk_prefill
    bool pingpong = false;
};
static bool m5a_arm_for(const std::string& a, M5aArm& out) {
    const std::string k = (a.compare(0, 5, "m5a-") == 0) ? a.substr(5) : a;   // accept the slug or the short name
    if (k == "u4")         out = {"m5a-u4",    1, 4, 4, 8192, false};
    else if (k == "s2x2")  out = {"m5a-s2x2",  2, 2, 4, 8192, false};
    else if (k == "pp2x2") out = {"m5a-pp2x2", 2, 2, 4, 8192, true};
    else if (k == "u8")    out = {"m5a-u8",    1, 8, 8, 4096, false};
    else if (k == "pp2x4") out = {"m5a-pp2x4", 2, 4, 8, 4096, true};
    else return false;
    return true;
}

int m5a_probe_mode(const std::string& spec, const std::vector<std::string>& arm_names, int64_t ctx_ovr,
                   int64_t warmup, int64_t timed, int64_t bulk_rows, bool hits, bool gpu_topk, bool compare,
                   bool shared_streams_ovr = false) {
    std::printf("== 350 M5-A ping-pong probe: phase=%s arms=[", compare ? "parity" : "arm");
    for (size_t i = 0; i < arm_names.size(); ++i) std::printf("%s%s", i ? "," : "", arm_names[i].c_str());
    std::printf("] ctx=%lld warmup=%lld timed=%lld bulk=%lld hits=%d gpu_topk=%d gdn=%s shared_streams=%d ==\n",
                (long long) ctx_ovr, (long long) warmup, (long long) timed, (long long) bulk_rows,
                (int) hits, (int) gpu_topk, g_gdn_bf16 ? "bf16" : "fp32", (int) shared_streams_ovr);
    std::string err;
    if (!hits) { std::printf("M5-A needs --hits: the ping-pong hides the CPU MISS pool behind the other lane\n"); return 2; }
    std::vector<M5aArm> arms;
    for (auto& a : arm_names) {
        M5aArm ar;
        if (!m5a_arm_for(a, ar)) { std::printf("unknown arm %s (u4 | s2x2 | pp2x2 | u8 | pp2x4)\n", a.c_str()); return 2; }
        if (ctx_ovr > 0) ar.ctx = (int) ctx_ovr;
        arms.push_back(ar);
    }
    const int64_t n_layers = kCompiledGeometry.n_layers;
    const int64_t n_vocab = kCompiledGeometry.n_vocab;
    const int64_t n_qsa = kCompiledGeometry.n_qsa_layers();

    // ---- the token source -----------------------------------------------------------------------------
    // `streams` files = one prompt per stream.  ONE file = slice it: stream i starts at i * (ctx/2), which
    // keeps the streams genuinely different while sharing page-aligned prefixes, so the radix dedups the way
    // the M3 capacity workload's does.
    std::vector<std::vector<int32_t>> files;
    {
        size_t at = 0;
        while (at <= spec.size()) {
            size_t comma = spec.find(',', at);
            const std::string path = spec.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            std::FILE* f = std::fopen(path.c_str(), "rb");
            if (!f) { std::printf("cannot open %s\n", path.c_str()); return 2; }
            std::vector<int32_t> toks;
            long v;
            while (std::fscanf(f, "%ld", &v) == 1) toks.push_back((int32_t) v);
            std::fclose(f);
            if (toks.empty()) { std::printf("%s holds no tokens\n", path.c_str()); return 2; }
            files.push_back(std::move(toks));
            if (comma == std::string::npos) break;
            at = comma + 1;
        }
    }

    ModelCore mc;
    ModelCore::Config mcfg;
    mcfg.pack_dir = g_pack_dir;
    mcfg.native_shards = {g_native_gguf, g_ple_gguf};
    mcfg.expert_profile = g_expert_profile;
    if (!mc.open(mcfg, err)) { std::printf("MODEL LOAD FAIL: %s\n", err.c_str()); return 2; }

    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    if (!err.empty()) { std::printf("geometry: %s\n", err.c_str()); return 2; }
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::printf("[m5a vram] card free %zu MiB of %zu MiB after the model load, before any pool or tier\n",
                free_b >> 20, total_b >> 20);

    // The static, profile-filled tier FIRST, and only then the KV pool's budget.  §366 binds every arm to the
    // same static tier (target 6,314 MiB, never below 5,800 MiB) with residency off, so the hit rate is a
    // property of the profile and the prompts and not of an epoch that moved slots.  The order matters: the
    // ExpertCache allocates outside VramPool, so a pool budget measured before the tier exists would promise
    // the KV arena VRAM the tier is about to take, and the AdmissionGate would refuse pages for the wrong
    // reason - the §312 note about a four-stream run being starved by "take everything but 640 MiB".
    if (!mc.open_expert_tier((int64_t) tier_budget_mib(1 << 20) * MiB, tier_reserve_mib(), err))
        { std::printf("EXPERT TIER FAIL: %s\n", err.c_str()); return 3; }
    if (!mc.fill_expert_tier(err)) { std::printf("EXPERT TIER FILL FAIL: %s\n", err.c_str()); return 3; }
    {
        size_t f0 = 0, t0 = 0;
        cudaMemGetInfo(&f0, &t0);
        std::printf("[m5a tier] live_slots %lld  card free %zu MiB  tier_mib_env %lld  reserve_bytes %lld\n",
                    (long long) mc.expert_tier_filled(), f0 >> 20,
                    (long long) tier_budget_mib(1 << 20), (long long) tier_reserve_mib());
        free_b = f0;
    }
    VramPool pool;
    CHECK(pool.open((int64_t) free_b - 640 * MiB, 0, err), "pool open: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 65536, err), "kv open: %s", err.c_str());
    StreamStatePool states;
    CHECK(states.open(kCompiledGeometry, pool, err, g_gdn_bf16), "states open: %s", err.c_str());
    PrefixRadixIndex radix;

    // ---- the two hooks -------------------------------------------------------------------------------
    // hookA is the SHIPPED posture: default Config, so it owns its ExpertPool(11), builds and registers its
    // own RoPE tables, opens its own PLE shard and sizes its window at kWindowMaxT = 16.  hookB is the
    // borrower: the same pool, the same RoPE tables, the same PLE shard, and a 4-row window.
    int64_t max_cells = 0;
    for (auto& ar : arms) max_cells = std::max(max_cells, (int64_t) ar.ctx + timed + warmup + 128);
    max_cells = (max_cells + 63) / 64 * 64;

    CompositionHook hookA, hookB;
    CompositionHook::Config hcfg;
    hcfg.gdn_bf16 = g_gdn_bf16;
    hcfg.use_hits = hits;
    hcfg.gpu_topk = gpu_topk;
    hcfg.ple_gguf = g_ple_gguf;
    hcfg.native_gguf = g_native_gguf;
    hcfg.max_cells = max_cells;
    // §366 Arm 5 names window_max_t = 4 for BOTH lanes of pp2x4; Arm 3 (pp2x2) names it only for hookB, so
    // hookA keeps the shipped 16 there.  The rule is deliberately narrow: any set that contains a wider arm
    // (u8 pushes T=8 through hookA, u4 through T=4) must not shrink hookA, or begin_window's own width gate
    // would refuse that arm.  Each §366 arm runs as its own process invocation, so this only ever fires for
    // the pp2x4 invocation.
    if (arms.size() == 1 && arms[0].pingpong && arms[0].rows == 4) hcfg.window_max_t = 4;
    // §368 (pre-arm amendment 2, Architect ruling) replaces the §367 posture: the arm phase runs the SHIPPED
    // ResidencyService policy - enabled = true, adapt_law = 1 (the policy-331 cadence-1 law, swaps_per_epoch 400,
    // decay 0.970 / floor 2.00 / gain 1.50), async publish off (the chain exports HG_RES_ASYNC=0) -
    // identical for u4, s2x2, pp2x2 and the two bonus arms.  My §367 adapt_law = 0 / interval 16 setting is the
    // obsolete pre-331d rule (residency_service.hpp:123, restored only via HG_RES_ADAPT_LAW=0) and is
    // what stalled the 317aadfd resprobe at 58.6 pct with 3-4 epochs in 61 windows; the shipped law reaches
    // 85-92 pct in serving (g349-auto-flood 91.82, g349r2-p3-calib 92.59).  Every other field stays at its
    // shipped default so the board reads the policy the server actually runs.
    // The parity invocation (compare) stays on the STATIC tier verbatim: Gate 2 scores bit-exact arithmetic, and
    // a tier that moves between the two postures would score the swap schedule instead of the numbers.
    if (!compare) hcfg.residency.enabled = true;
    if (!hookA.open(mc, kv, states, hcfg, err)) { std::printf("HOOK A OPEN FAIL: %s\n", err.c_str()); return 2; }

    CompositionHook::Config bcfg = hcfg;
    bcfg.shared_pool = hookA.expert_pool();
    bcfg.shared_rope_cos = const_cast<float*>(hookA.rope_cos());
    bcfg.shared_rope_sin = const_cast<float*>(hookA.rope_sin());
    bcfg.shared_ple = hookA.ple_table();
    bcfg.window_max_t = 4;
    // §367: ONE ResidencyService per tier.  hookB feeds hookA's histogram (so all 4 or 8 streams of every arm
    // count into the same census) and never fires a swap of its own; the probe reloads hookB's residency view
    // whenever hookA's epoch count advances.  Left untouched for the parity invocation, where residency is off
    // on both hooks and the static tier stays verbatim.
    if (!compare) {
        bcfg.residency.enabled = false;
        bcfg.shared_res_svc = hookA.residency_service();
    }
    // §351 (351 M5-A2): the streams borrow.  With --m5a-shared-streams, hookB runs the OWNER's streams map:
    // every stream is bound once on hookA below, hookB never binds one and its close() never frees one, and
    // the two lanes read and write the SAME per-stream page tables, QSA staging and state handles - zero
    // copy, exactly the posture the 351 serve ping-pong runs.  Default off = the §366 probe verbatim (each
    // lane binds its own streams), so every 350 capture stays reproducible.
    if (shared_streams_ovr) bcfg.shared_streams = &hookA.streams_map();
    size_t f_before = 0, t_before = 0, f_after = 0, t_after = 0;
    cudaMemGetInfo(&f_before, &t_before);
    const int64_t slots_before = mc.expert_tier_filled();
    if (!hookB.open(mc, kv, states, bcfg, err)) { std::printf("HOOK B OPEN FAIL: %s\n", err.c_str()); return 2; }
    cudaMemGetInfo(&f_after, &t_after);
    const double hookB_vram_mib = (double) (f_before - f_after) / (1024.0 * 1024.0);
    std::printf("[m5a gate3] hookB_vram_mib %.2f (cudaMemGetInfo free %zu -> %zu MiB)  "
                "live_slots %lld -> %lld (lost %lld)\n",
                hookB_vram_mib, f_before >> 20, f_after >> 20,
                (long long) slots_before, (long long) mc.expert_tier_filled(),
                (long long) (slots_before - mc.expert_tier_filled()));
    std::printf("[m5a gate3] hookA cap %d owns(pool %d rope %d ple %d)  hookB cap %d owns(pool %d rope %d ple %d)  "
                "pool shared %d  rope shared %d  streams shared %d\n",
                hookA.window_cap(), (int) hookA.owns_pool(), (int) hookA.owns_rope(), (int) hookA.owns_ple(),
                hookB.window_cap(), (int) hookB.owns_pool(), (int) hookB.owns_rope(), (int) hookB.owns_ple(),
                (int) (hookA.expert_pool() == hookB.expert_pool()),
                (int) (hookA.rope_cos() == hookB.rope_cos() && hookA.rope_sin() == hookB.rope_sin()),
                (int) (!hookB.owns_streams() && &hookA.streams_map() == &hookB.streams_map()));
    // §367/§368: the residency posture is part of the tier's identity.  Print which hook owns the service, the
    // policy it runs (the EFFECTIVE cadence, which the shipped adapt_law = 1 law pins to 1 window), and that both
    // hooks point at ONE service - the 75 pct hit floor and the cross-arm identity clauses are only meaningful if
    // the tier behind them is the same tier.
    std::printf("[m5a gate3] residency: owner A %d owner B %d  one_service %d  cadence %lld max_swaps %lld  "
                "adapt_law %lld  async %d\n",
                (int) hookA.owns_residency(), (int) hookB.owns_residency(),
                (int) (hookA.residency_service() == hookB.residency_service()),
                (long long) (hookA.owns_residency()
                    ? (hcfg.residency.adapt_law > 0 ? 1 : hcfg.residency.epoch_windows) : 0),
                (long long) (hookA.owns_residency() ? hcfg.residency.max_swaps_per_epoch : 0),
                (long long) (hookA.owns_residency() ? hcfg.residency.adapt_law : -1),
                (int) (hg_env("HG_RES_ASYNC") && strcmp(hg_env("HG_RES_ASYNC"), "0") == 0 ? 0 : 1));

    // ---- the lane plumbing ---------------------------------------------------------------------------
    struct M5aStream {
        std::vector<int32_t> toks;
        int64_t prompt_len = 0, pos = 0;
        std::vector<PageId> sealed, cur, held_new;
        std::vector<uint64_t> keys;
    };
    struct M5aLane {
        CompositionHook* h = nullptr;
        cudaStream_t s = nullptr, side = nullptr;
        cudaEvent_t ev_join = nullptr, ev_fetch = nullptr;
        std::vector<int64_t> ids;
        std::vector<CompositionHook::WindowRow> rows;
    };
    std::map<int64_t, M5aStream> runs;
    const StreamDeviceTable tbl{};      // the paged path reads the per-stream tables, not this one

    auto claim_page = [&](M5aStream& r) -> bool {
        r.cur.assign((size_t) n_qsa, kNoPage);
        for (int64_t q = 0; q < n_qsa; ++q) {
            r.cur[(size_t) q] = kv.alloc_page((int) q);
            if (r.cur[(size_t) q] == kNoPage) return false;
            r.held_new.push_back(r.cur[(size_t) q]);
        }
        return true;
    };
    auto seal_pages = [&](M5aStream& r, int64_t logical) {
        const int32_t* toks = r.toks.data() + logical * geo.page_tokens;
        const uint64_t parent = r.keys.empty() ? 0 : r.keys[(size_t) logical - 1];
        const uint64_t key = PrefixRadixIndex::seal_key(parent, toks, geo.page_tokens);
        r.keys.push_back(key);
        for (int64_t q = 0; q < n_qsa; ++q) {
            bool deduped = false;
            const PageId owner = radix.seal_page(kv, (int) q, key, toks, r.cur[(size_t) q], deduped);
            if (deduped) for (auto& p : r.held_new)
                if (p == r.cur[(size_t) q]) { p = kNoPage; break; }
            r.sealed.push_back(owner);
        }
        r.cur.clear();
    };
    auto push_tables = [&](M5aLane& ln, int64_t id) -> bool {
        M5aStream& r = runs[id];
        std::vector<PageId> all = r.sealed;
        for (PageId p : r.cur) all.push_back(p);
        return ln.h->update_pages(id, all, err);
    };
    auto page_law = [&](M5aStream& r, int64_t p) -> bool {
        if (p > 0 && p % geo.page_tokens == 0) seal_pages(r, p / geo.page_tokens - 1);
        if (p % geo.page_tokens == 0 && !claim_page(r)) return false;
        return true;
    };

    // One lane's window, exactly the shipped WideBatchExecutor::eager fork/join on that lane's streams.
    // Every bail keeps the underlying message: a bare label sent the first reader to the wrong layer.
    auto cuda_here = [] { return std::string(cudaGetErrorString(cudaGetLastError())); };
    auto lane_window_body = [&](M5aLane& ln) -> bool {
        if (!ln.h->begin_window(ln.rows, ln.s, err)) { err = std::string("begin_window: ") + err; return false; }
        for (int l = 0; l < n_layers; ++l) {
            ln.h->execute(l, tbl, ln.s);
            if (!ln.h->all_resident(l)) {
                if (cudaEventRecord(ln.ev_join, ln.s) != cudaSuccess) { err = "record join " + cuda_here(); return false; }
                if (cudaStreamWaitEvent(ln.side, ln.ev_join, 0) != cudaSuccess) { err = "side wait " + cuda_here(); return false; }
                ln.h->fetch(l, tbl, ln.side);
                if (cudaEventRecord(ln.ev_fetch, ln.side) != cudaSuccess) { err = "record fetch " + cuda_here(); return false; }
                if (cudaStreamWaitEvent(ln.s, ln.ev_fetch, 0) != cudaSuccess) { err = "join back " + cuda_here(); return false; }
            }
        }
        return true;
    };
    auto lane_finish = [&](M5aLane& ln) -> bool {
        if (!ln.h->finish_window(ln.rows, ln.s, err)) { err = std::string("finish_window: ") + err; return false; }
        return true;
    };
    auto lane_window_eager = [&](M5aLane& ln) -> bool {
        return lane_window_body(ln) && lane_finish(ln);
    };
    // The candidate: the same two windows, but their per-layer halves INTERLEAVED on this one thread.
    auto lanes_pingpong = [&](M5aLane& a, M5aLane& b) -> bool {
        if (!a.h->begin_window(a.rows, a.s, err)) { err = std::string("begin_window A: ") + err; return false; }
        if (!b.h->begin_window(b.rows, b.s, err)) { err = std::string("begin_window B: ") + err; return false; }
        // Prologue l=0.  This is the capture law in code: hookA's (T, layer) capture on stream_A completes
        // before hookB's capture on stream_B begins, and nothing else is in capture while either runs.
        a.h->execute(0, tbl, a.s);
        b.h->execute(0, tbl, b.s);
        cudaStreamQuery(a.s); cudaStreamQuery(b.s);
        for (int l = 0; l < n_layers; ++l) {
            M5aLane* two[2] = {&a, &b};
            for (M5aLane* ln : two) {
                if (!ln->h->all_resident(l)) {
                    if (cudaEventRecord(ln->ev_join, ln->s) != cudaSuccess) { err = "record join"; return false; }
                    if (cudaStreamWaitEvent(ln->side, ln->ev_join, 0) != cudaSuccess) { err = "side wait"; return false; }
                    ln->h->fetch(l, tbl, ln->side);
                    if (cudaEventRecord(ln->ev_fetch, ln->side) != cudaSuccess) { err = "record fetch"; return false; }
                    if (cudaStreamWaitEvent(ln->s, ln->ev_fetch, 0) != cudaSuccess) { err = "join back"; return false; }
                }
                if (l + 1 < n_layers) {
                    ln->h->execute(l + 1, tbl, ln->s);
                    cudaStreamQuery(ln->s);   // flush before walking over to the other lane's CPU pool
                }
            }
        }
        // §367 epilogue order.  The NON-owner finishes and drains FIRST: hookA's finish_window is where the
        // tier's single ResidencyService fires its epoch, and it must not move slots while stream_B still has
        // work in flight that reads them.  The reverse order is the race single-owner residency exists to kill.
        if (!b.h->finish_window(b.rows, b.s, err)) { err = std::string("finish_window B: ") + err; return false; }
        if (cudaStreamSynchronize(b.s) != cudaSuccess) { err = "sync B" + cuda_here(); return false; }
        if (!a.h->finish_window(a.rows, a.s, err)) { err = std::string("finish_window A: ") + err; return false; }
        return true;
    };

    // The shipped single-hook arm rides the shipped component, so the baseline is not my re-implementation.
    WideBatchExecutor ex;
    {
        std::vector<LayerHook*> hs((size_t) n_layers, &hookA);
        CHECK(ex.open((int) n_layers, hs, err), "executor open: %s", err.c_str());
    }

    int64_t nan_total = 0;
    // ONE sample pass per LANE, not one per row.  The first version was called once per row and walked every
    // row inside itself, so pos advanced n_rows times per window and the next window asked for a cell the hook
    // had never run ('stream 0 is at cell 513, the window asked for 514').  The logits readback is also keyed
    // on `last` rather than on which sampler ran: Gate 2 compares FINAL LOGITS, and a gpu_topk arm still has
    // to hand them over.
    auto sample_lane = [&](M5aLane& ln, std::map<int64_t, std::vector<int32_t>>* gen,
                           std::map<int64_t, std::vector<float>>* final_rows) -> bool {
        for (size_t i = 0; i < ln.ids.size(); ++i) {
            const int64_t id = ln.ids[i];
            M5aStream& r = runs[id];
            int32_t best = -1;
            if (gpu_topk) {
                const float* tv = ln.h->topk_val_row(i);
                const int32_t* ti = ln.h->topk_id_row(i);
                if (tv && ti) {
                    best = ti[0];                       // the list is sorted DESC, ties by smaller id
                    for (int k = 0; k < v2k::kTopk; ++k) if (std::isnan(tv[k])) ++nan_total;
                }
            }
            if (best < 0) {
                const float* lg = ln.h->logits_row(i);
                if (!lg) { err = "no logits for a window row"; return false; }
                std::vector<float> row((size_t) n_vocab);
                if (cudaMemcpy(row.data(), lg, (size_t) n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
                    { err = "logits readback"; return false; }
                float bv = row[0]; best = 0;
                for (int64_t v = 1; v < n_vocab; ++v) {
                    if (std::isnan(row[(size_t) v])) { ++nan_total; continue; }
                    if (row[(size_t) v] > bv) { bv = row[(size_t) v]; best = (int32_t) v; }
                }
                if (final_rows) (*final_rows)[id] = std::move(row);
            } else if (final_rows) {
                const float* lg = ln.h->logits_row(i);
                if (!lg) { err = "no logits for a window row"; return false; }
                std::vector<float> row((size_t) n_vocab);
                if (cudaMemcpy(row.data(), lg, (size_t) n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
                    { err = "logits readback"; return false; }
                (*final_rows)[id] = std::move(row);
            }
            // The shipped token law (decode_mode): the sampled token is appended ONLY when pos+1 has no token
            // yet.  During the prompt phase pos+1 already holds the next prompt cell, so appending there
            // would corrupt the stream; past the prompt, this is what keeps toks[pos] in range for the next
            // window row.
            if (r.pos + 1 >= (int64_t) r.toks.size()) r.toks.push_back(best);
            ++r.pos;
            if (gen) (*gen)[id].push_back(best);
        }
        return true;
    };

    // ---- one arm: bind, bulk-prefill, warm up, time --------------------------------------------------
    struct M5aResult {
        M5aArm arm;
        bool ok = false;
        double wall_ms = 0, per_step = 0, tok_s = 0;
        double exec = 0, pub = 0, pool = 0, upload = 0, combine = 0;
        // The window-level walls per lane: begin_window entry -> finish_window exit, host and GPU span.
        // These, not the phase terms, are what the overlap arithmetic needs: a serial arm's two lane walls
        // ADD to the elapsed wall, an overlapped arm's two lane walls sit inside it.
        double hostA = 0, hostB = 0, gpuA = 0, gpuB = 0;
        int64_t hist_n[9] = {};      // windows observed at T = 1..8 (per lane, summed)
        double hist_ms[9] = {}, hist_gpu[9] = {}, hist_pool[9] = {};
        int64_t hit = 0, miss = 0, windows = 0, rows = 0;
        double hit_rate = 0;
        int64_t slots = 0;
        CompositionHook::Census cA, cB;
        std::map<int64_t, std::vector<int32_t>> gen;
        std::map<int64_t, std::vector<float>> final_rows;
    };
    std::vector<M5aResult> results;

    // The bulk pass's logits callback, cloned from decode_mode's BulkCb/bulk_cb (hydragen_v2_core_test.cpp
    // :1715-1738) minus the logits-file writer.  Its one job is the argmax of the LAST prompt cell, which is
    // the first decode cell of the stream.  The argmax law is the same one decode_mode uses, NaN entries
    // skipped, so the seeded token is identical across arms.
    struct M5aBulkCb {
        int64_t n_vocab = 0; int32_t last_best = -1; int64_t n_nan = 0; int64_t rows = 0; bool failed = false;
    };
    auto m5a_bulk_cb = [](void* vctx, int64_t, const float* dev_logits) {
        M5aBulkCb* b = static_cast<M5aBulkCb*>(vctx);
        std::vector<float> row((size_t) b->n_vocab);
        if (cudaMemcpy(row.data(), dev_logits, (size_t) b->n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            b->failed = true; return;
        }
        ++b->rows;
        int64_t best = 0; float bv = row[0];
        for (int64_t v = 0; v < b->n_vocab; ++v) {
            if (!(row[(size_t) v] == row[(size_t) v])) { ++b->n_nan; continue; }   // NaN
            if (v && row[(size_t) v] > bv) { bv = row[(size_t) v]; best = v; }
        }
        b->last_best = (int32_t) best;
    };

    for (const M5aArm& ar : arms) {
        std::printf("\n---- arm %s: hooks %d, %d rows per lane, %d streams, ctx %d, pingpong %d ----\n",
                    ar.slug, ar.hooks, ar.rows, ar.streams, ar.ctx, (int) ar.pingpong);
        M5aResult R;
        R.arm = ar;
        const int64_t id_base = (int64_t) results.size() * 10;   // distinct ids per arm in one process
        std::vector<M5aLane> lanes;
        for (int h = 0; h < ar.hooks; ++h) {
            M5aLane ln;
            ln.h = (h == 0) ? &hookA : &hookB;
            if (cudaStreamCreateWithFlags(&ln.s, cudaStreamNonBlocking) != cudaSuccess ||
                cudaStreamCreateWithFlags(&ln.side, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreate(&ln.ev_join) != cudaSuccess || cudaEventCreate(&ln.ev_fetch) != cudaSuccess) {
                std::printf("lane stream create failed\n"); return 2;
            }
            for (int i = 0; i < ar.rows; ++i) ln.ids.push_back(id_base + h * ar.rows + i);
            lanes.push_back(ln);
        }
        // prompts
        for (size_t i = 0; i < lanes.size(); ++i) {
            for (size_t j = 0; j < lanes[i].ids.size(); ++j) {
                const int64_t id = lanes[i].ids[j];
                const int64_t k = (int64_t) (i * ar.rows + j);
                const std::vector<int32_t>& src = files[k % files.size()];
                // More streams than prompt files (the 8-stream bonus arms) must not replay the same token
                // range: an identical prompt is an identical prefix, and the radix dedups it to nothing, so
                // the arm would measure 8 streams that are really 4.  Repeat passes get their own slice.
                const int64_t off = (files.size() == 1) ? k * (ar.ctx / 2) : (k / (int64_t) files.size()) * (ar.ctx / 2);
                if ((int64_t) src.size() < off + ar.ctx + 8) {
                    std::printf("token file %zu holds %zu tokens: stream %lld needs %lld at offset %lld\n",
                                k % files.size(), src.size(), (long long) id, (int64_t) ar.ctx + 8,
                                (long long) off);
                    return 2;
                }
                M5aStream& r = runs[id];
                r.toks.assign(src.begin() + off, src.begin() + off + ar.ctx);
                r.prompt_len = ar.ctx;
                r.pos = 0;
                // §351: with the streams borrow, EVERY stream binds once on the owner (hookA); hookB's rows
                // run against the same map.  Default: each lane binds on its own hook, the §366 verbatim.
                CompositionHook* binder = shared_streams_ovr ? &hookA : lanes[i].h;
                if (!binder->bind_stream(id, {}, err)) {
                    std::printf("bind fail stream %lld: %s\n", (long long) id, err.c_str()); return 2;
                }
            }
        }
        // bulk prefill, per lane (the M1b pass: claim at every page boundary, seal inline, push, then read)
        for (size_t i = 0; i < lanes.size(); ++i) {
            if (!lanes[i].h->bulk_open(bulk_rows, err)) {
                std::printf("bulk_open fail: %s\n", err.c_str()); return 2;
            }
            for (int64_t id : lanes[i].ids) {
                M5aStream& r = runs[id];
                int64_t pos = 0;
                const auto t0 = std::chrono::steady_clock::now();
                while (pos < ar.ctx) {
                    // The pass may hold fewer rows than was asked (a 12 GB card shrinks it to fit): never ask
                    // for more than the arena took, or the pass reads past its own row buffers.
                    const int64_t take = std::min({bulk_rows, lanes[i].h->bulk_rows(), (int64_t) ar.ctx - pos});
                    if (take <= 0) { std::printf("bulk arena took no rows\n"); return 3; }
                    for (int64_t k = 0; k < take; ++k) {
                        if (!page_law(r, pos + k)) { std::printf("POOL REFUSED a page (stream %lld)\n", (long long) id); return 3; }
                    }
                    if (!push_tables(lanes[i], id)) { std::printf("tables: %s\n", err.c_str()); return 2; }
                    // Only the FINAL chunk asks for logits.  That is where the first decode cell comes from, and
                    // materialising n_vocab floats for every prompt cell would cost more than the prefill itself.
                    const bool last_chunk = (pos + take >= (int64_t) ar.ctx);
                    M5aBulkCb cb;
                    cb.n_vocab = n_vocab;
                    using LogitsCb = void(*)(void*, int64_t, const float*);
                    if (!lanes[i].h->bulk_prefill(id, r.toks.data() + pos, take, pos, lanes[i].s, err,
                                                  0, last_chunk ? LogitsCb(m5a_bulk_cb) : LogitsCb(nullptr),
                                                  last_chunk ? &cb : nullptr)) {
                        std::printf("bulk_prefill fail stream %lld pos %lld: %s\n", (long long) id,
                                    (long long) pos, err.c_str()); return 2;
                    }
                    pos += take;
                    if (last_chunk) {
                        if (cb.failed) { std::printf("bulk: the final-chunk logits readback failed\n"); return 2; }
                        if (cb.last_best < 0) { std::printf("bulk: no last-prompt prediction stream %lld\n",
                                                            (long long) id); return 2; }
                        // decode_mode's law: the first decode cell is the model's OWN prediction from the last
                        // prompt cell, not the next token in the file.  Without this push the window loop reads
                        // toks[ctx] out of the end of the prompt vector.
                        r.toks.push_back(cb.last_best);
                    }
                }
                r.pos = pos;   // the prompt is in: the next cell the window loop writes is ctx
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t0).count();
                std::printf("[m5a prefill] %s stream %lld cells %d  %.1f ms  %.1f tok/s\n", ar.slug,
                            (long long) id, ar.ctx, ms, ar.ctx / (ms / 1000.0));
            }
            if (!lanes[i].h->bulk_close(lanes[i].s, err)) { std::printf("bulk_close fail: %s\n", err.c_str()); return 2; }
        }
        {
            size_t f0 = 0, t0 = 0;
            cudaMemGetInfo(&f0, &t0);
            std::printf("[m5a tier] %s after prefill: live_slots %lld  card free %zu MiB\n", ar.slug,
                        (long long) mc.expert_tier_filled(), f0 >> 20);
        }
        // §368 mandatory fix (1), the stale-res_ coherence bug the 317aadfd resprobe exposed.  Each lane ran its
        // own bulk_open/bulk_prefill/bulk_close, and the bulk pass borrows and refills tier slots: lane B's pass
        // moved the SAME tail slots lane A had just claimed, and only lane B's `res_` came back current.  The
        // owner's table stayed stale on all 1,131 tail slots, so residency_service.cpp:465 rejected every planned
        // Swap whose victim no longer owned the named slot (resprobe-s2x2: plan_rejects 1241, 941 swaps dropped,
        // hookA 40.71 pct vs hookB 44.90 pct in the same arm) - the entire -8.57 pp u4-vs-2-lane gap.  Both views
        // are reloaded from ExpertCache verbatim here, after ALL bulk work completes and before warmup window 0.
        if (!compare) {
            hookA.refresh_residency();
            if (ar.hooks == 2) hookB.refresh_residency();
            std::printf("[m5a residency] %s post-prefill refresh: A res_epochs %lld res_swaps %lld  "
                        "B res_epochs %lld res_swaps %lld  one_service %d\n", ar.slug,
                        (long long) hookA.residency_stats().epochs, (long long) hookA.residency_stats().swaps,
                        (long long) hookB.residency_stats().epochs, (long long) hookB.residency_stats().swaps,
                        (int) (hookA.residency_service() == hookB.residency_service()));
        }

        // warmup: >= 8 windows, and the first one carries BOTH captures in the serial order the law demands.
        auto build_rows = [&](M5aLane& ln) -> bool {
            ln.rows.clear();
            for (int64_t id : ln.ids) {
                M5aStream& r = runs[id];
                // toks holds the prompt, the model's own seeded cell and every generated cell, so pos is
                // always inside it.  This is a stop, not a fallback: reading toks[ctx] past the end of the
                // prompt vector is what faulted the first smoke run.
                if (r.pos < 0 || r.pos >= (int64_t) r.toks.size()) {
                    std::printf("stream %lld holds %zu tokens but the window asks for cell %lld\n",
                                (long long) id, r.toks.size(), (long long) r.pos);
                    return false;
                }
                CompositionHook::WindowRow w;
                w.stream_id = id; w.token = r.toks[(size_t) r.pos]; w.pos = r.pos; w.first = (r.pos == 0);
                ln.rows.push_back(w);
            }
            return true;
        };
        // §367/§368: the residency-view coherence check.  hookA's finish_window is where the tier's ONE
        // ResidencyService fires, so whenever ITS table moves, every other hook over that tier must reload its
        // view before it next plans a pool - otherwise its `disp_.host_res` hit test names slots another expert
        // now owns and the pool computes the wrong expert for a row it believes is resident.  §368 widens the
        // trigger from "epoch count advanced" to "res_swaps OR res_epochs advanced": under the shipped
        // adapt_law = 1 law the epoch count moves every window anyway, and a window that published swaps without
        // taking a new epoch boundary is exactly the case that left hookA's view stale in the 317aadfd probe.
        // The window index of each advance is recorded so the arm's log carries swap_window_indices.
        int64_t res_win_index = 0, res_last_epochs = hookA.residency_stats().epochs;
        int64_t res_last_swaps = hookA.residency_stats().swaps;
        std::vector<int64_t> res_swap_windows;
        auto res_epoch_check = [&]() {
            const int64_t ep = hookA.residency_stats().epochs, sw = hookA.residency_stats().swaps;
            if (ep != res_last_epochs) res_swap_windows.push_back(res_win_index);
            if ((ep != res_last_epochs || sw != res_last_swaps) && ar.hooks == 2) hookB.refresh_residency();
            res_last_epochs = ep;
            res_last_swaps = sw;
            ++res_win_index;
        };
        auto one_step = [&](bool record, bool last) -> bool {
            for (auto& ln : lanes) {
                if (!build_rows(ln)) return false;
                for (int64_t id : ln.ids) {
                    if (!page_law(runs[id], runs[id].pos)) { std::printf("POOL REFUSED a decode page\n"); return false; }
                    if (runs[id].pos % geo.page_tokens == 0 && !push_tables(ln, id)) {
                        std::printf("tables: %s\n", err.c_str()); return false;
                    }
                }
            }
            if (ar.hooks == 1) {
                StepBatch batch;
                for (int64_t id : lanes[0].ids) {
                    StepRow sr; sr.stream_id = id; sr.tokens = 1; sr.prefix_cells = runs[id].pos; sr.decode = true;
                    batch.rows.push_back(sr);
                }
                WideBatchExecutor::Stats st;
                if (!hookA.begin_window(lanes[0].rows, lanes[0].s, err)) { err = "begin_window"; return false; }
                if (!ex.run(batch, tbl, st, err)) { err = std::string("executor run: ") + err; return false; }
                if (!hookA.finish_window(lanes[0].rows, lanes[0].s, err)) { err = "finish_window"; return false; }
                if (cudaStreamSynchronize(lanes[0].s) != cudaSuccess) { err = "sync"; return false; }
                res_epoch_check();
            } else if (ar.pingpong) {
                if (!lanes_pingpong(lanes[0], lanes[1])) { std::printf("ping-pong step: %s\n", err.c_str()); return false; }
                if (cudaStreamSynchronize(lanes[0].s) != cudaSuccess) { err = "sync A"; return false; }
                res_epoch_check();
            } else {
                // §367: the serial reference arm keeps its windows SERIAL - lane A's whole window, then lane B's
                // whole window, which is exactly what isolates the split-batch dense-weight penalty from any
                // overlap gain - but the tier's OWNER finishes LAST.  hookA's finish_window fires the epoch, so it
                // is deferred until lane B has finished and drained; otherwise lane B would run its window against
                // a residency table the epoch had already moved under it.
                if (!lane_window_body(lanes[0])) { std::printf("serial lane A: %s\n", err.c_str()); return false; }
                if (!lane_window_body(lanes[1])) { std::printf("serial lane B: %s\n", err.c_str()); return false; }
                if (!lane_finish(lanes[1])) { std::printf("serial finish B: %s\n", err.c_str()); return false; }
                if (cudaStreamSynchronize(lanes[1].s) != cudaSuccess) { err = "sync B"; return false; }
                if (!lane_finish(lanes[0])) { std::printf("serial finish A: %s\n", err.c_str()); return false; }
                if (cudaStreamSynchronize(lanes[0].s) != cudaSuccess) { err = "sync A"; return false; }
                res_epoch_check();
            }
            for (auto& ln : lanes) {
                if (!sample_lane(ln, record ? &R.gen : nullptr,
                                 (record && last) ? &R.final_rows : nullptr)) {
                    std::printf("sample: %s\n", err.c_str()); return false;
                }
            }
            return true;
        };

        // warmup windows (never recorded): the capture law runs here, serially, lane A then lane B.
        for (int64_t w = 0; w < warmup; ++w) {
            if (!one_step(false, false)) {
                // Ask the CUDA question at the failure site: a capture refusal or a failed event record is
                // usually the FIRST call that notices an async fault from further back, and the string is the
                // whole diagnosis.
                std::printf("warmup step %lld failed: %s  (cuda: %s)\n", (long long) w, err.c_str(),
                            cudaGetErrorString(cudaGetLastError()));
                return 2;
            }
        }
        // the anatomy snapshot: everything below is the delta across the timed phase only
        const CompositionHook::Tele tA0 = hookA.tele(), tB0 = hookB.tele();
        const CompositionHook::Stats sA0 = hookA.stats(), sB0 = hookB.stats();
        const auto clock0 = std::chrono::steady_clock::now();
        for (int64_t w = 0; w < timed; ++w) {
            if (!one_step(true, w + 1 == timed)) {
                std::printf("timed step %lld failed: %s\n", (long long) w, err.c_str());
                return 2;
            }
        }
        R.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - clock0).count();
        R.windows = timed;
        R.rows = timed * ar.streams;
        R.per_step = R.wall_ms / (double) timed;
        R.tok_s = (double) R.rows / (R.wall_ms / 1000.0);
        const CompositionHook::Tele& tA = hookA.tele();
        const CompositionHook::Tele& tB = hookB.tele();
        R.exec = (tA.ms_exec - tA0.ms_exec) + (tB.ms_exec - tB0.ms_exec);
        R.pub = (tA.ms_pub_wait - tA0.ms_pub_wait) + (tB.ms_pub_wait - tB0.ms_pub_wait);
        R.pool = (tA.ms_pool - tA0.ms_pool) + (tB.ms_pool - tB0.ms_pool);
        R.upload = (tA.ms_upload - tA0.ms_upload) + (tB.ms_upload - tB0.ms_upload);
        R.combine = (tA.ms_combine - tA0.ms_combine) + (tB.ms_combine - tB0.ms_combine);
        R.hostA = tA.ms_host - tA0.ms_host;
        R.gpuA = tA.ms_gpu - tA0.ms_gpu;
        R.hostB = tB.ms_host - tB0.ms_host;
        R.gpuB = tB.ms_gpu - tB0.ms_gpu;
        // The per-T anatomy is a per-hook histogram; the timed phase delta is what matters, and the timed
        // phase only ever runs the arm's own lane width, so the delta lands in one or two buckets.
        for (int t = 1; t <= 8; ++t) {
            R.hist_n[t] = (tA.hist_n[t] - tA0.hist_n[t]) + (tB.hist_n[t] - tB0.hist_n[t]);
            R.hist_ms[t] = (tA.hist_ms[t] - tA0.hist_ms[t]) + (tB.hist_ms[t] - tB0.hist_ms[t]);
            R.hist_gpu[t] = (tA.hist_gpu[t] - tA0.hist_gpu[t]) + (tB.hist_gpu[t] - tB0.hist_gpu[t]);
            R.hist_pool[t] = (tA.hist_pool[t] - tA0.hist_pool[t]) + (tB.hist_pool[t] - tB0.hist_pool[t]);
        }
        const CompositionHook::Stats& sA = hookA.stats();
        const CompositionHook::Stats& sB = hookB.stats();
        R.hit = (sA.hit_entries - sA0.hit_entries) + (sB.hit_entries - sB0.hit_entries);
        R.miss = (sA.miss_entries - sA0.miss_entries) + (sB.miss_entries - sB0.miss_entries);
        R.hit_rate = (R.hit + R.miss) ? 100.0 * (double) R.hit / (double) (R.hit + R.miss) : 0.0;
        R.slots = mc.expert_tier_filled();
        R.cA = hookA.census();
        if (ar.hooks == 2) R.cB = hookB.census();
        R.ok = true;

        // the per-arm metric line set §366 names
        const double per = (double) timed;
        std::printf("[%s] wall_ms %.1f wall_ms_per_step %.4f decode_tok_s %.4f\n", ar.slug, R.wall_ms,
                    R.per_step, R.tok_s);
        std::printf("[%s] ms_exec %.2f ms_pub_wait %.2f ms_pool %.2f ms_upload %.2f ms_combine %.2f"
                    "  (per window: exec %.3f pub_wait %.3f pool %.3f upload %.3f combine %.3f)\n",
                    ar.slug, R.exec, R.pub, R.pool, R.upload, R.combine,
                    R.exec / per, R.pub / per, R.pool / per, R.upload / per, R.combine / per);
        std::printf("[%s] observed_hit_rate %.4f pct (hit %lld miss %lld)  live_slots %lld\n",
                    ar.slug, R.hit_rate, (long long) R.hit, (long long) R.miss, (long long) R.slots);
        // The residency anatomy per arm.  Under a static tier this reads epochs 0 swaps 0, which is the
        // evidence that the tier really was static rather than an assumption; under a residency-enabled
        // posture it is what lets the 0.5 pp cross-arm hit-rate identity be judged, because the tier that
        // produced each arm's hit rate is then part of the record instead of an inference.
        {
            const ResidencyService::Stats& rA = hookA.residency_stats();
            const ResidencyService::Stats& rB = hookB.residency_stats();
            // §368 names the fields every arm must print: adapt_law, res_epochs, res_swaps, plan_rejects,
            // res_copy_mib, seated, evicted, observed_hit_rate (the hit rate is its own line above).  plan_rejects
            // == 0 on every arm is the binding proof that no hook ever planned a Swap against a stale table;
            // seated/evicted are the service's own split of the same swaps (free-slot seats vs resident
            // evictions), and swap_window_indices is derived from the per-window delta the probe watches (the
            // ResidencyService's Stats carries no index list).  Under the shipped cadence-1 law that list is one
            // entry per window, so it is printed compactly past 40 entries.
            std::string swap_idx;
            const size_t shown = res_swap_windows.size() <= 40 ? res_swap_windows.size() : 40;
            for (size_t i = 0; i < shown; ++i) {
                if (i) swap_idx += ",";
                swap_idx += std::to_string((long long) res_swap_windows[i]);
            }
            if (res_swap_windows.size() > shown) swap_idx += ",...";
            std::printf("[%s] res_epochs %lld res_swaps %lld res_copy_mib %.1f  plan_rejects %lld seated %lld "
                        "evicted %lld  adapt_law %lld  epoch_window_count %lld  swap_window_indices %s\n",
                        ar.slug, (long long) rA.epochs, (long long) rA.swaps,
                        (double) rA.copy_bytes / (1024.0 * 1024.0), (long long) rA.plan_rejects,
                        (long long) rA.seat_swaps, (long long) rA.evict_swaps,
                        (long long) (hookA.owns_residency() ? hcfg.residency.adapt_law : -1),
                        (long long) res_swap_windows.size(),
                        swap_idx.empty() ? "-" : swap_idx.c_str());
            std::printf("[%s] residency A epochs %lld swaps %lld copy_bytes %lld windows %lld  "
                        "B epochs %lld swaps %lld copy_bytes %lld windows %lld\n",
                        ar.slug, (long long) rA.epochs, (long long) rA.swaps, (long long) rA.copy_bytes,
                        (long long) rA.windows_seen, (long long) rB.epochs, (long long) rB.swaps,
                        (long long) rB.copy_bytes, (long long) rB.windows_seen);
        }
        // The lane walls are the overlap evidence.  wall_ms is the elapsed step wall; hostA/hostB are what
        // each lane's own window took.  Serial: wall ~= hostA + hostB.  Overlapped: wall ~= max(hostA, hostB).
        std::printf("[%s] lane_wall_ms A_host %.3f A_gpu %.3f  B_host %.3f B_gpu %.3f  (per window: "
                    "A_host %.3f A_gpu %.3f B_host %.3f B_gpu %.3f)  elapsed_per_step %.3f\n",
                    ar.slug, R.hostA, R.gpuA, R.hostB, R.gpuB,
                    R.hostA / per, R.gpuA / per, R.hostB / per, R.gpuB / per, R.per_step);
        for (int t = 1; t <= 8; ++t) {
            if (!R.hist_n[t]) continue;
            std::printf("[%s] tele T=%d windows %lld  host %.3f gpu %.3f pool %.3f ms/window\n",
                        ar.slug, t, (long long) R.hist_n[t], R.hist_ms[t] / (double) R.hist_n[t],
                        R.hist_gpu[t] / (double) R.hist_n[t], R.hist_pool[t] / (double) R.hist_n[t]);
        }
        std::printf("[%s] hookB_vram_mib %.2f\n", ar.slug, hookB_vram_mib);
        auto census_line = [&](const char* who, const CompositionHook::Census& c) {
            // §351 print-atomicity repair (373 class, ruling msg on the gate3core write-race): the engine
            // prints its storm line with fprintf(stderr) - unbuffered - while stdout is block-buffered into
            // the log, and a printf chain that crosses the stdout buffer boundary gets split mid-token by
            // the interleaved stderr write (gate3core 2026-12-13T12:14Z: the clause-bearing census line was
            // truncated at batch_memop_nod in BOTH gdns, tail lost). Build each census line as ONE string
            // and emit it with a single fwrite: the block is never split, so the line is atomic against
            // cross-thread prints. Values and text are byte-identical to the shipped census print.
            char buf[512];
            int n = std::snprintf(buf, sizeof buf,
                        "[%s graph %s] graph_captures %lld graph_replays %lld graph_eager_fallbacks %lld "
                        "repatch_failures %lld spin_wait_nodes %lld  live_graphs %lld nodes %lld "
                        "wait_nodes(0x07|0x08) %lld batch_memop_nodes(0x0c) %lld other_nodes %lld\n",
                        ar.slug, who, (long long) c.captures, (long long) c.replays,
                        (long long) c.eager_fallbacks, (long long) c.repatch_failures,
                        (long long) c.spin_wait_nodes_at_capture, (long long) c.live_graphs,
                        (long long) c.nodes, (long long) c.wait_nodes, (long long) c.batch_memop_nodes,
                        (long long) c.other_nodes);
            std::string line(buf, (size_t)n);
            // fflush pair (ruling msg on the second truncation): a single fwrite into a block-buffered
            // stdout is NOT one write() - glibc xsputn fills the remaining space, flushes mid-block and
            // continues, so the line still straddled two write() calls at 784a634e. Flushing first leaves
            // an empty buffer; the line then fits whole and leaves as one contiguous chunk on the second
            // flush, so a cross-stream stderr write can only land before or after the full line.
            std::fflush(stdout);
            std::fwrite(line.data(), 1, line.size(), stdout);
            std::fflush(stdout);
            char hb[64];
            std::string hist;
            int hn = std::snprintf(hb, sizeof hb, "[%s graph %s] node type histogram:", ar.slug, who);
            hist.assign(hb, (size_t)hn);
            for (int t = 0; t < 16; ++t) if (c.type_hist[t]) {
                int tn = std::snprintf(hb, sizeof hb, " 0x%02x=%lld", t, (long long) c.type_hist[t]);
                hist.append(hb, (size_t)tn);
            }
            hist.push_back('\n');
            std::fflush(stdout);
            std::fwrite(hist.data(), 1, hist.size(), stdout);
            std::fflush(stdout);
        };
        census_line("A", R.cA);
        if (ar.hooks == 2) census_line("B", R.cB);
        // overlap_efficiency: the share of the two lanes' summed window wall that did NOT sit on the elapsed
        // critical path.  Built from the lanes' own begin->finish walls, not the phase terms: a serial arm
        // (m5a-s2x2 runs the same two windows back to back) lands at ~0 because its two lane walls ADD to the
        // elapsed wall; two perfectly overlapped equal lanes approach 0.5.  A single-lane arm is 0 by
        // construction, which is correct - there is nothing there to overlap.
        const double lane_walls = R.hostA + R.hostB;
        const double eff = lane_walls > 0.0 ? (lane_walls - R.wall_ms) / lane_walls : 0.0;
        std::printf("[%s] lane_walls_ms %.1f elapsed_ms %.1f overlap_efficiency %.4f\n",
                    ar.slug, lane_walls, R.wall_ms, eff > 0.0 ? eff : 0.0);
        if (!hookA.tele().on)
            std::printf("[%s] NOTE: HG_DECODE_TELE was off at open(): the ms_* anatomy terms read 0\n",
                        ar.slug);

        // tear this arm's streams down, leaving the pools and the tier for the next arm
        for (auto& ln : lanes) {
            for (int64_t id : ln.ids) {
                M5aStream& r = runs[id];
                for (PageId p : r.held_new) if (p != kNoPage) kv.release_page(p);
                // §351: the owner unbinds what it bound; a borrowing lane never does.
                (shared_streams_ovr ? &hookA : ln.h)->unbind_stream(id);
            }
            cudaStreamDestroy(ln.s); cudaStreamDestroy(ln.side);
            cudaEventDestroy(ln.ev_join); cudaEventDestroy(ln.ev_fetch);
        }
        results.push_back(std::move(R));
    }
    ex.close();

    // ---- the §366 verdict arithmetic -----------------------------------------------------------------
    const M5aResult* u4 = nullptr;
    for (auto& R : results) if (std::string(R.arm.slug) == "m5a-u4") u4 = &R;
    const M5aResult* s2 = nullptr;
    for (auto& R : results) if (std::string(R.arm.slug) == "m5a-s2x2") s2 = &R;
    for (auto& R : results) {
        double vs_u4 = 0.0, vs_s2 = 0.0;
        if (u4 && u4 != &R) vs_u4 = 100.0 * (R.tok_s / u4->tok_s - 1.0);
        if (s2 && s2 != &R) vs_s2 = 100.0 * (R.tok_s / s2->tok_s - 1.0);
        std::printf("[%s] pct_vs_u4 %.4f pct_vs_s2x2 %.4f\n", R.arm.slug, vs_u4, vs_s2);
    }
    for (auto& R : results) {
        if (std::string(R.arm.slug) != "m5a-pp2x2" || !u4) continue;
        const double ratio = R.tok_s / u4->tok_s;
        std::printf("[m5a verdict] pp2x2_tok_s %.4f u4_tok_s %.4f ratio %.4f  KILL/GO line 1.1500 -> %s\n",
                    R.tok_s, u4->tok_s, ratio, ratio >= 1.15 ? "GO" : "KILL");
    }

    // ---- Gate 2: the parity table (only when this process ran the arms side by side) ------------------
    // §372: each arm in this process runs its own stream-id block (id_base = results.size() * 10 at :5921),
    // so arm A's map keys (0..rows-1) and arm B's keys (10..10+rows-1) NEVER intersect. Pairing the two arms
    // by raw stream id therefore compared nothing: the loop body always hit `continue`, tok_total stayed 0 and
    // the logit comparison never ran, which printed the vacuous "tokens 0/0  max_abs_diff 0.000e+00". Pair by
    // POSITION within the arm instead - the arms are the same shape and the same stream order - with an
    // equal-count guard, and print both id blocks so the pairing is auditable straight from the log.
    if (compare && results.size() >= 2) {
        const M5aResult& a = results[0];      // serial 2xT=2
        const M5aResult& b = results[1];      // ping-pong 2xT=2
        auto pos_ids = [](const M5aResult& R) {
            std::vector<int64_t> v;
            for (auto& kv : R.gen) v.push_back(kv.first);
            std::sort(v.begin(), v.end());
            return v;
        };
        std::vector<int64_t> ia = pos_ids(a), ib = pos_ids(b);
        std::printf("[m5a parity ids] arm A %s ids", a.arm.slug);
        for (int64_t x : ia) std::printf(" %lld", (long long) x);
        std::printf("  arm B %s ids", b.arm.slug);
        for (int64_t x : ib) std::printf(" %lld", (long long) x);
        std::printf("  paired_by_position 1  counts %zu/%zu\n", ia.size(), ib.size());
        int64_t tok_total = 0, tok_same = 0;
        double max_abs = 0.0;
        const size_t npair = (ia.size() == ib.size()) ? ia.size() : 0;
        if (npair == 0)
            std::printf("[m5a parity] ID-COUNT MISMATCH %zu vs %zu - parity cannot be evaluated\n",
                        ia.size(), ib.size());
        for (size_t k = 0; k < npair; ++k) {
            auto ka = a.gen.find(ia[k]), kb = b.gen.find(ib[k]);
            if (ka == a.gen.end() || kb == b.gen.end()) continue;
            const std::vector<int32_t>& ta = ka->second;
            const std::vector<int32_t>& tb = kb->second;
            tok_total += (int64_t) std::min(ta.size(), tb.size());
            for (size_t i = 0; i < std::min(ta.size(), tb.size()); ++i) if (ta[i] == tb[i]) ++tok_same;
            auto fa = a.final_rows.find(ia[k]), fb = b.final_rows.find(ib[k]);
            if (fa == a.final_rows.end() || fb == b.final_rows.end()) continue;
            for (size_t i = 0; i < std::min(fa->second.size(), fb->second.size()); ++i) {
                const double d = std::fabs((double) fa->second[i] - (double) fb->second[i]);
                if (d > max_abs) max_abs = d;
            }
        }
        std::printf("[m5a parity] pp2x2 vs s2x2: tokens %lld/%lld exact  final-logits max_abs_diff %.3e\n",
                    (long long) tok_same, (long long) tok_total, max_abs);
        if (results.size() >= 3) {
            const M5aResult& u = results[2];  // unified T=4
            std::vector<int64_t> iu = pos_ids(u);
            std::printf("[m5a report-only ids] arm B %s ids", b.arm.slug);
            for (int64_t x : ib) std::printf(" %lld", (long long) x);
            std::printf("  arm U %s ids", u.arm.slug);
            for (int64_t x : iu) std::printf(" %lld", (long long) x);
            std::printf("  paired_by_position 1  counts %zu/%zu\n", ib.size(), iu.size());
            int64_t n = 0, same = 0;
            double num = 0.0, da = 0.0, db = 0.0;
            const size_t nmu = (ib.size() == iu.size()) ? ib.size() : 0;
            if (nmu == 0)
                std::printf("[m5a report-only] ID-COUNT MISMATCH %zu vs %zu - not evaluated\n",
                            ib.size(), iu.size());
            for (size_t k = 0; k < nmu; ++k) {
                auto kb = b.gen.find(ib[k]), ku = u.gen.find(iu[k]);
                if (kb == b.gen.end() || ku == u.gen.end()) continue;
                const std::vector<int32_t>& tb = kb->second;
                const std::vector<int32_t>& tu = ku->second;
                n += (int64_t) std::min(tb.size(), tu.size());
                for (size_t i = 0; i < std::min(tb.size(), tu.size()); ++i) if (tb[i] == tu[i]) ++same;
                auto fb = b.final_rows.find(ib[k]), fu = u.final_rows.find(iu[k]);
                if (fb == b.final_rows.end() || fu == u.final_rows.end()) continue;
                for (size_t i = 0; i < std::min(fb->second.size(), fu->second.size()); ++i) {
                    const double x = fb->second[i], y = fu->second[i];
                    num += (x - y) * (x - y); da += x * x; db += y * y;
                }
            }
            const double rel = (da > 0.0 && db > 0.0) ? std::sqrt(num / (std::sqrt(da) * std::sqrt(db))) : 0.0;
            std::printf("[m5a report-only] 2xT=2 vs unified T=4: tokens %lld/%lld (%.2f pct)  final-logits "
                        "rel_L2 %.3e  (report-only: the nt=2 vs nt=4 Default pool arithmetic differs)\n",
                        (long long) same, (long long) n, n ? 100.0 * (double) same / (double) n : 0.0, rel);
        }
    }

    std::printf("[m5a nan] NaN seen in sampled rows: %lld\n", (long long) nan_total);
    std::printf("[m5a radix] hits %lld dedups %lld keyed %lld\n", (long long) radix.hits(),
                (long long) radix.dedups(), (long long) radix.keyed_pages());
    const int64_t leaks = kv.census().leaks + pool.leak_count();
    std::printf("[m5a teardown] leaks %lld (kv %lld pool %lld)  cuda_get_last_error: %s\n", (long long) leaks,
                (long long) kv.census().leaks, (long long) pool.leak_count(),
                cudaGetErrorString(cudaGetLastError()));
    hookB.close(); hookA.close(); kv.close(); states.close(); pool.close(); mc.close();
    return g_failures || leaks ? 1 : 0;
}


// ------------------------------------------------- §352 M2-A: the Gate 3 state-io probe (g3)
//
// Standalone StateIOService proof on the real model, one stream, four phases (ledger §352 3.1-3.4):
//   g3.1 RAM round trip: prefill 4,096 cells, save+spill the sealed boundary into the host RAM tier,
//        decode 16 reference tokens on the live stream, then release every page, unmap every cached
//        group and prune the radix (VRAM fully evicted), restore from RAM into FRESH slots, re-register
//        through PrefixRadixIndex::seal_page, load the state block and decode 16 again: 16/16 exact
//        tokens and max_abs_diff == 0.000e+00 against the reference logits.
//   g3.2 disk round trip: the same boundary after a service close/reopen (RAM tier empty, --park files
//        kept): the restore must come entirely from disk and stay bit-exact.
//   g3.3 capacity + inline dedup: 8 conversations x 14,080 cells (112,640 total) sharing a 2,048-cell
//        prefix; every conversation is spilled at its boundary and fully evicted from VRAM before the
//        next starts (the 32,768-cell VRAM prefix budget is enforced by that explicit eviction, so
//        conversations 0..2 are provably gone from VRAM long before the restore): pages_dedup_host > 0
//        and conversation 0 - the first one VRAM dropped - restores bit-exact from the disk tier.
//   g3.4 corrupt-file safety: flip 1 byte in one parked page file: the restore attempt counts exactly
//        checksum_fails == 1, fails as a clean miss with no crash, and the full re-prefill fallback
//        reproduces the reference tokens.
int m2a_stateio_probe_mode(const std::string& park_dir, int64_t bulk_rows, bool hits) {
    std::printf("== 352 M2-A state-io probe (park=%s bulk=%lld %s) ==\n", park_dir.c_str(),
                (long long) bulk_rows, g_gdn_bf16 ? "bf16" : "fp32");
    if (bulk_rows <= 0 || bulk_rows % 64) { std::printf("--m2a-bulk wants a positive multiple of 64\n"); return 2; }
    int64_t fails = 0;
    auto clause = [&](bool ok, const char* what) {
        if (!ok) { ++fails; std::printf("  FAIL: %s\n", what); }
        else std::printf("  ok: %s\n", what);
    };
#ifdef _WIN32
    // M6-Win2 (§443): the probe's park dir is cleared with remove_all on Windows (no rm there); the
    // POSIX branch is untouched.
    { std::error_code ec; std::filesystem::remove_all(std::filesystem::path(park_dir), ec); }
#else
    std::system(("rm -rf '" + park_dir + "'").c_str());
#endif
    std::string err;
    ModelCore mc;
    ModelCore::Config mcfg;
    mcfg.pack_dir = g_pack_dir;
    mcfg.native_shards = {g_native_gguf, g_ple_gguf};
    mcfg.expert_profile = g_expert_profile;
    if (!mc.open(mcfg, err)) { std::printf("MODEL LOAD FAIL: %s\n", err.c_str()); return 2; }
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    if (!err.empty()) { std::printf("geometry: %s\n", err.c_str()); return 2; }
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    VramPool pool;
    CHECK(pool.open((int64_t) free_b - 640 * MiB, 0, err), "pool open: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 65536, err), "kv open: %s", err.c_str());
    StreamStatePool states;
    CHECK(states.open(kCompiledGeometry, pool, err, g_gdn_bf16), "states open: %s", err.c_str());
    PrefixRadixIndex radix;
    CompositionHook hook;
    CompositionHook::Config hcfg;
    hcfg.gdn_bf16 = g_gdn_bf16;
    hcfg.use_hits = hits;
    hcfg.ple_gguf = g_ple_gguf;
    hcfg.native_gguf = g_native_gguf;
    hcfg.max_cells = (14080 + 64 + 128 + 63) / 64 * 64;
    if (hits && !mc.open_expert_tier((int64_t) tier_budget_mib(1 << 20) * MiB, tier_reserve_mib(), err))
        { std::printf("EXPERT TIER FAIL: %s\n", err.c_str()); return 3; }
    if (hits && !mc.fill_expert_tier(err))
        { std::printf("EXPERT TIER FILL FAIL: %s\n", err.c_str()); return 3; }
    if (!hook.open(mc, kv, states, hcfg, err)) { std::printf("HOOK OPEN FAIL: %s\n", err.c_str()); return 2; }
    WideBatchExecutor ex;
    {
        std::vector<LayerHook*> hs((size_t) kCompiledGeometry.n_layers, &hook);
        CHECK(ex.open((int) kCompiledGeometry.n_layers, hs, err), "executor open: %s", err.c_str());
    }
    const int64_t P = geo.page_tokens, Q = geo.n_qsa_layers;
    const int64_t V = kCompiledGeometry.n_vocab;
    // embed_rows_kernel indexes the embedding table by token with NO bounds check (iq_kernels.cu), so
    // probe prompts must be real vocabulary ids: make_tokens spans 2^31, which is what killed the
    // first probe run in iq_embed_rows. Decode samples come from argmax over logits, always < V.
    auto prompt_tokens = [&](int64_t n, uint64_t seed) {
        std::vector<int32_t> t = make_tokens(n, seed);
        for (auto& x : t) x %= (int32_t) V;
        return t;
    };

    // unique_ptr: the service holds mutexes and a worker thread, so it is not move-assignable; the
    // close/reopen cycle of g3.2/g3.3 rebuilds the instance (RAM tier empty, --park files kept).
    StateIOService::Config sc;
    sc.enabled = true;
    sc.park_dir = park_dir;
    sc.host_budget_bytes = 3ll << 30;          // 3 GiB: the 8x14,080 churn (1.32 GiB unique) fits in RAM
    sc.park_budget_bytes = 0;                  // unbounded --park tree
    sc.park_min_tokens = 1;
    std::unique_ptr<StateIOService> sio(new StateIOService());
    if (!sio->open(geo, sc, err)) { std::printf("STATE IO OPEN FAIL: %s\n", err.c_str()); return 2; }

    struct Run {
        std::vector<int32_t> toks;
        int64_t pos = 0;
        std::vector<PageId> sealed, cur, held_new, dedup_refs;
        std::vector<uint64_t> keys;
    };
    Run r;
    int64_t alias_dedups = 0;   // §358 (b): seal_page dedups at restore re-seal - the g3.5 aliasing detector
    auto release_current = [&]() {
        // The probe's complete ownership set: its own claims plus the +1 claims seal_page's dedup took
        // on surviving owners. Dropping a Run without this is what left 768 slots live forever.
        // §358 (b): mirror the FIXED end_slot law - sealed pages go back THROUGH the radix (this probe seals
        // under page_hash(own key, tokens), so that is the entry key release must name), and only the
        // unsealed r.cur tail gets a bare release.  The probe must exercise the shipped release path or
        // g3.5 cannot detect the aliasing it guards.
        for (size_t i = 0; i < r.sealed.size(); ++i) {
            if (r.sealed[i] == kNoPage) continue;
            const size_t logical = i / (size_t) Q;
            const uint64_t entry = PrefixRadixIndex::page_hash(r.keys[logical],
                                                               r.toks.data() + (int64_t) logical * P, P);
            radix.release(kv, (int) (i % (size_t) Q), entry, r.sealed[i]);
        }
        for (PageId p : r.cur) if (p != kNoPage) kv.release_page(p);
        // r.dedup_refs is bookkeeping, NOT an extra claim: seal_page's dedup transferred this run's
        // claim from the freed duplicate onto the surviving owner, and that owner claim is exactly the
        // one carried by the owner's r.sealed entry - which the radix.release loop above already dropped.
        // Releasing dedup_refs again double-frees the owner (pool leaks_++ and free-list corruption).
    };
    auto reap = [&]() {
        // §358 (c) on the probe side: the service queues retired claims/blocks for the POOL OWNER
        // to drain on the main thread - serve does this at its pool sites via state_io_reap; here the probe
        // IS the pool owner, so it reaps at every pool-mutation site.  Without this the service's +1 claim
        // keeps spilled pages LIVE: evict_cached unmaps nothing, the churn phase starves the pool, and the
        // teardown drain double-releases pages the run already dropped.
        std::vector<PageId> pages;
        std::vector<StateIOService::RetiredBlock> blocks;
        sio->take_retired(pages, blocks);
        for (PageId p : pages) if (p != kNoPage) kv.release_page(p);
        for (const auto& b : blocks) if (b.p) cudaFreeHost(b.p);   // probe blocks are always cudaHostAlloc
    };
    auto claim_page = [&](int64_t logical) -> bool {
        r.cur.assign((size_t) Q, kNoPage);
        for (int64_t q = 0; q < Q; ++q) {
            r.cur[(size_t) q] = kv.alloc_page((int) q);
            if (r.cur[(size_t) q] == kNoPage) return false;
            r.held_new.push_back(r.cur[(size_t) q]);
        }
        (void) logical;
        return true;
    };
    auto seal_pages = [&](int64_t logical) {
        const int32_t* toks = r.toks.data() + logical * P;
        const uint64_t parent = r.keys.empty() ? 0 : r.keys[(size_t) logical - 1];
        const uint64_t key = PrefixRadixIndex::seal_key(parent, toks, P);
        r.keys.push_back(key);
        for (int64_t q = 0; q < Q; ++q) {
            bool deduped = false;
            const PageId owner = radix.seal_page(kv, (int) q, key, toks, r.cur[(size_t) q], deduped);
            // seal_page's dedup claims the SURVIVING owner (+1 ref) and frees the duplicate: the probe owns
            // that owner claim exactly as serve's checkpoint cache does, so it must be released on eviction.
            if (deduped) { r.dedup_refs.push_back(owner);
                           for (auto& p : r.held_new) if (p == r.cur[(size_t) q]) { p = kNoPage; break; } }
            r.sealed.push_back(owner);
        }
        r.cur.clear();
    };
    auto push_tables = [&]() -> bool {
        std::vector<PageId> all = r.sealed;
        for (PageId p : r.cur) all.push_back(p);
        return hook.update_pages(0, all, err);
    };
    struct BulkCb { int32_t last_best = -1; bool failed = false; };
    auto bulk_cb = [](void* vctx, int64_t, const float* dev_logits) {
        BulkCb* b = static_cast<BulkCb*>(vctx);
        static std::vector<float> row;
        if (row.size() != (size_t) kCompiledGeometry.n_vocab) row.resize((size_t) kCompiledGeometry.n_vocab);
        if (cudaMemcpy(row.data(), dev_logits, row.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            b->failed = true; return;
        }
        int64_t best = 0; float bv = row[0];
        for (int64_t v = 1; v < (int64_t) row.size(); ++v) if (row[(size_t) v] > bv) { bv = row[(size_t) v]; best = v; }
        b->last_best = (int32_t) best;
    };
    auto prefill = [&](const std::vector<int32_t>& prompt, int32_t& first_tok) -> bool {
        release_current();                                          // the previous arm's pages are ours until here
        reap();                                                     // §358 (c): drop the service's claims before allocating
        r = Run{};
        r.toks = prompt;
        hook.unbind_stream(0);                                      // a previous arm may still hold stream 0
        if (!hook.bind_stream(0, {}, err)) { std::fprintf(stderr, "PF: bind %s\n", err.c_str()); return false; }
        // §352 probe VRAM law: every cold prefill starts from a clean PHYSICAL slate. Cached-MAPPED
        // pages from the previous arm (or from an unwound restore) keep their chunks mapped, and
        // release_free hands the parked ones to the driver - without this the bulk workspace and the
        // fresh claims starve (smoke9: g3.4 fallback bulk_open hit cublasCreate at free=1MiB because
        // the rejected restore left 176 chunks cached-MAPPED, 352 MiB held).
        kv.evict_cached(1 << 20);
        radix.prune(kv);
        pool.release_free(INT64_MAX);
        { size_t mf = 0, mt = 0;
          if (cudaMemGetInfo(&mf, &mt) == cudaSuccess)
              std::fprintf(stderr, "PFMEM: free=%zuMiB total=%zuMiB live=%lld cm=%lld cu=%lld "
                           "vmm minted=%lld free=%lld kv=%lld cache=%lld takes=%lld gives=%lld dgive=%lld leak=%lld\n",
                           mf >> 20, mt >> 20, (long long) kv.census().slots_live,
                           (long long) kv.census().slots_cached_mapped,
                           (long long) kv.census().slots_cached_unmapped,
                           (long long) pool.stats().minted_chunks, (long long) pool.stats().free_chunks,
                           (long long) pool.stats().kv_chunks, (long long) pool.stats().cache_chunks,
                           (long long) pool.stats().takes, (long long) pool.stats().gives,
                           (long long) pool.stats().double_gives, (long long) pool.leak_count());
          else std::fprintf(stderr, "PFMEM: cudaMemGetInfo failed\n"); }
        if (!hook.bulk_open(bulk_rows, err)) { std::fprintf(stderr, "PF: open %s\n", err.c_str()); return false; }
        BulkCb cb;
        int64_t at = 0;
        while (at < (int64_t) prompt.size()) {
            const int64_t take = std::min(bulk_rows, (int64_t) prompt.size() - at);
            for (int64_t k = 0; k < take; ++k) {
                const int64_t pcell = at + k;
                if (pcell > 0 && pcell % P == 0 && !r.cur.empty()) seal_pages(pcell / P - 1);
                if (pcell % P == 0 && !claim_page(pcell / P)) { std::fprintf(stderr, "PF at %lld: claim page %lld\n", (long long) pcell, (long long) (pcell / P)); return false; }
            }
            if (!push_tables()) { std::fprintf(stderr, "PF at %lld: tables %s\n", (long long) at, err.c_str()); return false; }
            if (!hook.bulk_prefill(0, r.toks.data() + at, take, at, ex.stream(), err, 0, bulk_cb, &cb)) { std::fprintf(stderr, "PF at %lld: bulk_prefill %s\n", (long long) at, err.c_str()); return false; }
            if (cb.failed) { std::fprintf(stderr, "PF at %lld: cb failed\n", (long long) at); return false; }
            at += take; r.pos += take;
        }
        if (!r.cur.empty()) seal_pages((int64_t) prompt.size() / P - 1);   // prompt ends on a page boundary
        if (!hook.bulk_close(ex.stream(), err)) { std::fprintf(stderr, "PF: close %s\n", err.c_str()); return false; }
        first_tok = cb.last_best;
        if (first_tok < 0) std::fprintf(stderr, "PF: no first token (cb failed=%d)\n", (int) cb.failed);
        return first_tok >= 0;
    };
    auto decode_n = [&](int32_t first, int64_t n, std::vector<int32_t>& toks_out,
                        std::vector<float>& logits_out) -> bool {
        toks_out.clear(); logits_out.clear();
        int32_t tok = first;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t pcell = r.pos;
            // Seal only a page this run actually wrote into (r.cur): after a restore the boundary pages
            // are already registered, and re-sealing them would corrupt the key chain.
            if (pcell > 0 && pcell % P == 0 && !r.cur.empty()) seal_pages(pcell / P - 1);
            if (pcell % P == 0 && !claim_page(pcell / P)) { std::fprintf(stderr, "DEC %lld: claim\n", (long long) i); return false; }
            if (pcell % P == 0 && !push_tables()) { std::fprintf(stderr, "DEC %lld: tables %s\n", (long long) i, err.c_str()); return false; }
            CompositionHook::WindowRow w;
            w.stream_id = 0; w.token = tok; w.pos = pcell; w.first = (pcell == 0);
            std::vector<CompositionHook::WindowRow> wrows{w};
            StepRow sr; sr.stream_id = 0; sr.tokens = 1; sr.prefix_cells = pcell; sr.decode = true;
            StepBatch batch; batch.rows = {sr};
            if (!hook.begin_window(wrows, ex.stream(), err)) { std::fprintf(stderr, "DEC %lld: begin %s\n", (long long) i, err.c_str()); return false; }
            WideBatchExecutor::Stats st;
            if (!ex.run(batch, StreamDeviceTable{}, st, err)) { std::fprintf(stderr, "DEC %lld: run %s\n", (long long) i, err.c_str()); return false; }
            if (!hook.finish_window(wrows, ex.stream(), err)) { std::fprintf(stderr, "DEC %lld: finish %s\n", (long long) i, err.c_str()); return false; }
            if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::fprintf(stderr, "DEC %lld: sync\n", (long long) i); return false; }
            const float* lg = hook.logits_row(0);
            if (!lg) { std::fprintf(stderr, "DEC %lld: no logits\n", (long long) i); return false; }
            std::vector<float> row((size_t) V);
            cudaMemcpy(row.data(), lg, (size_t) V * 4, cudaMemcpyDeviceToHost);
            logits_out.insert(logits_out.end(), row.begin(), row.end());
            int64_t best = 0; float bv = row[0];
            for (int64_t v = 1; v < V; ++v) if (row[(size_t) v] > bv) { bv = row[(size_t) v]; best = v; }
            toks_out.push_back((int32_t) best);
            tok = (int32_t) best;
            ++r.pos;
        }
        return true;
    };
    auto spill_boundary = [&]() -> bool {
        const int64_t need = hook.state_bytes(0);
        char* blk = nullptr;
        if (cudaHostAlloc((void**) &blk, (size_t) need, cudaHostAllocDefault) != cudaSuccess) return false;
        int64_t pos = -1;
        if (!hook.save_state(0, blk, &pos, ex.stream())) { cudaFreeHost(blk); return false; }
        std::vector<uint64_t> ikeys;
        for (uint64_t k : r.keys) for (int64_t q = 0; q < Q; ++q) ikeys.push_back(k);
        const bool ok = sio->spill_checkpoint(kv, ex.stream(), r.sealed, ikeys,
                                              (int64_t) r.keys.size() * P, blk, need, true, pos);
        if (!ok) cudaFreeHost(blk);            // on TRUE the service owns the block
        return ok && pos == (int64_t) r.keys.size() * P;
    };
    auto evict_all = [&]() {
        // The hook must stop referencing the pages before we release them: decode_mode's law is that a
        // stream's pages outlive its windows; here the probe frees them, so unbind first (dangling page
        // ids left in ctx are what killed the g3.2 prefill on the first probe run).
        hook.unbind_stream(0);
        release_current();
        reap();                                                     // §358 (c): service claims drop BEFORE eviction
        r = Run{};
        kv.evict_cached(1 << 20);              // refcount==0 slots only: everything the caller just released
        radix.prune(kv);                       // drop index entries pointing at unmapped slots
        // §336-B2 fidelity: parked chunks are invisible to cudaMemGetInfo but still hold PHYSICAL VRAM.
        // serve hands them to the driver at slot end (hydragen_v2_serve.cpp:1680 release_free); the probe
        // must do the same at every full-eviction boundary or the pool's parked list starves the expert
        // tier and the bulk prefill (smoke7: minted 208 / free_ 176 = 352 MiB parked while device free hit
        // 1 MiB and cublasCreate failed at every bulk_open from g3.4 on).
        pool.release_free(INT64_MAX);
    };
    auto restore_and_run = [&](const std::vector<int32_t>& prompt, const StateIOService::Restore& rs,
                               std::vector<int32_t>& toks_out, std::vector<float>& logits_out,
                               int32_t first) -> bool {
        std::vector<PageId> fresh;
        if (!sio->restore_pages(kv, rs, ex.stream(), fresh)) { std::fprintf(stderr, "RST: restore_pages\n"); return false; }
        if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) {
            std::fprintf(stderr, "RST: sync after restore\n");
            for (PageId p : fresh) kv.release_page(p);
            return false;
        }
        release_current();                                          // the previous arm's pages are ours until here
        reap();                                                     // §358 (c): drop the service's claims before allocating
        r = Run{};
        r.toks = prompt;
        for (size_t i = 0; i < fresh.size(); ++i) {
            const int64_t logical = (int64_t) i / Q;
            bool deduped = false;
            const PageId owner = radix.seal_page(kv, (int) (i % Q), rs.page_keys[i], prompt.data() + logical * P,
                                                 fresh[i], deduped);
            // A dedup frees the restored page and claims the index owner instead: re-claim the fresh page so
            // the decode keeps valid, holder-backed pages (the tables bind fresh, not the owner), and track the
            // owner claim so eviction releases it exactly once.
            if (deduped) { ++alias_dedups;   // §358 (b): a dedup here means the index handed us a foreign page
                           if (!kv.claim(fresh[i])) { std::fprintf(stderr, "RST: re-claim\n"); return false; }
                           r.dedup_refs.push_back(owner); }
            r.held_new.push_back(fresh[i]);
        }
        for (int64_t k = 0; k < rs.logical_pages; ++k) r.keys.push_back(rs.page_keys[(size_t) (k * Q)]);
        r.sealed = fresh;
        r.pos = rs.pos_next;
        hook.unbind_stream(0);                                      // a previous arm may still hold stream 0
        if (!hook.bind_stream(0, {}, err)) { std::fprintf(stderr, "RST: bind %s\n", err.c_str()); return false; }
        if (!push_tables()) { std::fprintf(stderr, "RST: tables %s\n", err.c_str()); return false; }
        if (!hook.load_state(0, rs.state_block.data(), rs.pos_next, ex.stream())) { std::fprintf(stderr, "RST: load_state\n"); return false; }
        if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::fprintf(stderr, "RST: sync after load\n"); return false; }
        return decode_n(first, 16, toks_out, logits_out);
    };
    auto compare_run = [&](const std::vector<int32_t>& ref_toks, const std::vector<float>& ref_logits,
                           const std::vector<int32_t>& got_toks, const std::vector<float>& got_logits,
                           const char* tag, bool bit_exact) {
        int64_t tok_match = 0;
        for (size_t i = 0; i < ref_toks.size() && i < got_toks.size(); ++i)
            if (ref_toks[i] == got_toks[i]) ++tok_match;
        double max_abs = 0.0;
        int64_t nan = 0;
        for (size_t i = 0; i < ref_logits.size() && i < got_logits.size(); ++i) {
            if (std::isnan(got_logits[i])) ++nan;
            const double d = std::fabs((double) got_logits[i] - (double) ref_logits[i]);
            if (d > max_abs) max_abs = d;
        }
        std::printf("  %s: tokens %lld/%lld max_abs_diff %.3e nan %lld\n", tag, (long long) tok_match,
                    (long long) ref_toks.size(), max_abs, (long long) nan);
        clause(tok_match == (int64_t) ref_toks.size(), "restored decode tokens differ from the reference");
        // §353 (Architect option (b), pre-arm amendment): the 0.000e+00 bar binds to the restore paths
        // (g3.1/g3.2/g3.3) and to the g3.4 control-vs-fallback pair; the g3.4 fallback-vs-LIVE-reference
        // comparison is token-exact only - cold-prefill numerics are not bit-reproducible against a live
        // reference under differing pool/tier state, and §352 3.4 never required it.
        if (bit_exact) clause(max_abs == 0.0, "restored logits are not bit-exact (max_abs_diff != 0.000e+00)");
        clause(nan == 0, "NaN in the restored logits");
    };
    auto dump_census = [&](const char* tag) {
        const auto& c = sio->census();
        std::printf("  census[%s]: spills_host %lld spills_disk %lld restores_host %lld restores_disk %lld "
                    "pages_spilled %lld pages_restored %lld pages_dedup_host %lld checksum_fails %lld leaks %lld\n",
                    tag, (long long) c.spills_host, (long long) c.spills_disk, (long long) c.restores_host,
                    (long long) c.restores_disk, (long long) c.pages_spilled, (long long) c.pages_restored,
                    (long long) c.pages_dedup_host, (long long) c.checksum_fails, (long long) c.leaks);
    };

    std::vector<int32_t> ref4k_toks, conv0_prompt, conv0_toks;
    std::vector<float> ref4k_logits, conv0_ref_logits;

    // ---------------------------------------------------------------- g3.1: RAM round trip, bit-exact
    {
        std::printf("g3.1 ram round trip (4,096 cells, 16 decode tokens)\n");
        const std::vector<int32_t> prompt = prompt_tokens(4096, 0xA11CEull);
        int32_t first = -1;
        bool ok = prefill(prompt, first);
        clause(ok, "g3.1 prefill");
        ok = ok && spill_boundary();
        sio->drain();
        clause(ok, "g3.1 spill+drain");
        std::vector<int32_t> ref_toks; std::vector<float> ref_logits;
        ok = ok && decode_n(first, 16, ref_toks, ref_logits);
        clause(ok, "g3.1 reference decode");
        const int64_t mapped_before = kv.census().slots_cached_mapped;
        evict_all();
        clause(kv.census().slots_cached_mapped == 0, "g3.1 VRAM eviction left mapped slots");
        std::printf("  evicted %lld mapped slots\n", (long long) mapped_before);
        StateIOService::Restore rs;
        ok = sio->lookup_prefix(prompt, 4096, rs);
        clause(ok, "g3.1 host-tier lookup misses");
        ok = ok && rs.logical_pages == 4096 / P && rs.pos_next == 4096
                 && rs.from_host_pages == (4096 / P) * Q && rs.from_disk_pages == 0;
        clause(ok, "g3.1 restore plan is not the full host-tier boundary");
        std::vector<int32_t> got_toks; std::vector<float> got_logits;
        ok = ok && restore_and_run(prompt, rs, got_toks, got_logits, first);
        clause(ok, "g3.1 restore decode");
        compare_run(ref_toks, ref_logits, got_toks, got_logits, "g3.1", true);
        ref4k_toks = ref_toks; ref4k_logits = ref_logits;
        evict_all();
        dump_census("g3.1");
    }

    // ---------------------------------------------------------------- g3.2: disk round trip after reopen
    {
        std::printf("g3.2 disk round trip (service reopen: RAM tier empty, --park kept)\n");
        const std::vector<int32_t> prompt = prompt_tokens(4096, 0xA11CEull);   // same prompt as g3.1
        int32_t first = -1;
        bool ok = prefill(prompt, first);
        clause(ok, "g3.2 prefill");
        ok = ok && spill_boundary();
        sio->drain();
        clause(ok, "g3.2 re-spill (manifest refresh)");
        std::fprintf(stderr, "G32: close begin\n"); sio->close(); std::fprintf(stderr, "G32: close end\n");
        sio.reset(new StateIOService());
        if (!sio->open(geo, sc, err)) { std::printf("STATE IO REOPEN FAIL: %s\n", err.c_str()); return 2; }
        std::fprintf(stderr, "G32: reopened\n");
        StateIOService::Restore rs;
        ok = sio->lookup_prefix(prompt, 4096, rs);
        std::fprintf(stderr, "G32: lookup ok=%d keys=%lld\n", (int) ok, (long long) rs.page_keys.size());
        clause(ok, "g3.2 disk-tier lookup hits after reopen (RAM tier empty)");
        ok = ok && rs.from_disk_pages == (4096 / P) * Q && rs.from_host_pages == 0;
        clause(ok, "g3.2 restore plan comes entirely from disk (RAM tier empty)");
        std::vector<int32_t> got_toks; std::vector<float> got_logits;
        ok = ok && restore_and_run(prompt, rs, got_toks, got_logits, first);
        clause(ok, "g3.2 restore decode");
        // The g3.1 reference is the binding baseline: same prompt, same model, deterministic decode.
        compare_run(ref4k_toks, ref4k_logits, got_toks, got_logits, "g3.2", true);
        evict_all();
        dump_census("g3.2");
    }

    // ---------------------------------------------------------------- g3.3: 8x14,080 churn + inline dedup
    {
        std::printf("g3.3 churn: 8 conversations x 14,080 cells, 2,048-cell shared prefix, 32,768-cell VRAM budget\n");
        const int64_t plen = 14080, shared = 2048;
        std::vector<std::vector<int32_t>> convs(8);
        const std::vector<int32_t> prefix = prompt_tokens(shared, 0x51E0ull);
        for (int i = 0; i < 8; ++i) {
            std::vector<int32_t> t = prefix;
            const std::vector<int32_t> tail = prompt_tokens(plen - shared, 0xBEEF01ull + (uint64_t) i);
            t.insert(t.end(), tail.begin(), tail.end());
            convs[(size_t) i] = std::move(t);
        }
        std::vector<int32_t> ref_toks; std::vector<float> ref_logits;
        int32_t ref_first = -1;
        int64_t evicted_logical = 0;
        bool ok = true;
        for (int i = 0; i < 8; ++i) {
            int32_t first = -1;
            ok = ok && prefill(convs[(size_t) i], first);
            ok = ok && spill_boundary();
            sio->drain();
            if (i == 0) {
                ref_first = first;
                ok = ok && decode_n(first, 16, ref_toks, ref_logits);
            }
            const int64_t logical = (int64_t) convs[(size_t) i].size() / P;
            evict_all();
            evicted_logical += logical;
            {
                const auto pc = kv.census();
                clause(pc.slots_cached_mapped == 0, "churn eviction left mapped VRAM slots");
                if (pc.slots_cached_mapped != 0)
                    std::fprintf(stderr, "EVICT census: live %lld cached_mapped %lld cached_unmapped %lld leaks %lld\n",
                             (long long) kv.census().slots_live, (long long) kv.census().slots_cached_mapped,
                             (long long) kv.census().slots_cached_unmapped, (long long) kv.census().leaks);
            }
            std::printf("  conv %d: %lld cells spilled, VRAM evicted (cumulative %lld logical pages)\n",
                        i, (long long) convs[(size_t) i].size(), (long long) evicted_logical);
        }
        clause(ok, "g3.3 churn prefills/spills");
        clause(evicted_logical >= 3 * (plen / P), "conversations 0..2 were not evicted from VRAM");
        const StateIOService::Census pre_churn = sio->census();   // counters reset on reopen: capture now
        sio->close();
        sio.reset(new StateIOService());
        if (!sio->open(geo, sc, err)) { std::printf("STATE IO REOPEN FAIL: %s\n", err.c_str()); return 2; }
        StateIOService::Restore rs;
        ok = sio->lookup_prefix(convs[0], plen, rs);
        clause(ok, "g3.3 conversation 0 lookup misses after full churn");
        ok = ok && rs.logical_pages == plen / P && rs.pos_next == plen;
        clause(ok, "g3.3 restore plan is not the full 14,080-cell boundary");
        std::vector<int32_t> got_toks; std::vector<float> got_logits;
        ok = ok && restore_and_run(convs[0], rs, got_toks, got_logits, ref_first);
        clause(ok, "g3.3 restore decode");
        compare_run(ref_toks, ref_logits, got_toks, got_logits, "g3.3", true);
        clause(pre_churn.pages_dedup_host > 0, "the shared prefix never deduped in the host tier");
        clause(pre_churn.checksum_fails == 0, "checksum_fails before the corruption phase");
        clause(pre_churn.leaks == 0, "service leaks before the corruption phase");
        dump_census("g3.3");
        conv0_prompt = convs[0];
        conv0_toks = ref_toks;
        conv0_ref_logits = ref_logits;
    }

    // ---------------------------------------------------------------- g3.4: corrupt parked file -> clean miss
    {
        std::printf("g3.4 corrupt-file safety (1-byte flip in one parked page file)\n");
        evict_all();    // the g3.3 run must be off-VRAM before the restore re-claims 2640 pages:
                        // 5280 concurrent slots exceed the probe's physical posture (smoke9:
                        // SIO RESTORE FAIL branch=alloc i=4, cuMemCreate at free=1MiB)
        StateIOService::Restore rs;
        bool ok = sio->lookup_prefix(conv0_prompt, 14080, rs);
        clause(ok, "g3.4 lookup before corruption");
        const uint64_t victim_hash = rs.page_keys[(size_t) (3 * Q)];    // logical page 3, layer 0
        const std::string path = sio->page_file_path(victim_hash, 0);
        std::FILE* f = std::fopen(path.c_str(), "r+b");
        clause(f != nullptr, "cannot reopen the parked page file for corruption");
        if (f) {
            std::fseek(f, 0, SEEK_END);
            const long sz = std::ftell(f);
            std::fseek(f, sz - 7, SEEK_SET);
            const int b = std::fgetc(f);
            std::fseek(f, sz - 7, SEEK_SET);
            std::fputc((b ^ 0xA5) & 0xFF, f);
            std::fclose(f);
        }
        const int64_t cf_before = sio->census().checksum_fails;
        StateIOService::Restore rs2;
        ok = sio->lookup_prefix(conv0_prompt, 14080, rs2);
        bool restored = false;
        if (ok) {
            std::vector<PageId> fresh;
            restored = sio->restore_pages(kv, rs2, ex.stream(), fresh);   // must fail on the corrupt read
            for (PageId p : fresh) kv.release_page(p);
        }
        clause(!restored, "a corrupt parked page was restored anyway");
        { size_t mf = 0, mt = 0; cudaMemGetInfo(&mf, &mt);
          std::fprintf(stderr, "G34 MEM: free=%zuMiB total=%zuMiB vmm minted=%lld free=%lld kv=%lld "
                       "takes=%lld gives=%lld dgive=%lld leak=%lld\n", mf >> 20, mt >> 20,
                       (long long) pool.stats().minted_chunks, (long long) pool.stats().free_chunks,
                       (long long) pool.stats().kv_chunks, (long long) pool.stats().takes,
                       (long long) pool.stats().gives, (long long) pool.stats().double_gives,
                       (long long) pool.leak_count()); }
        std::fprintf(stderr, "G34 DIAG: cuda=%s keys=%zu host=%lld disk=%lld cf=%lld pool live=%lld cm=%lld cu=%lld leaks=%lld\n",
            cudaGetErrorString(cudaPeekAtLastError()), rs2.page_keys.size(),
            (long long) rs2.from_host_pages, (long long) rs2.from_disk_pages,
            (long long) sio->census().checksum_fails, (long long) kv.census().slots_live,
            (long long) kv.census().slots_cached_mapped, (long long) kv.census().slots_cached_unmapped,
            (long long) kv.census().leaks);
        clause(sio->census().checksum_fails == cf_before + 1, "checksum_fails did not count exactly 1");
        StateIOService::Restore rs3;
        clause(!sio->lookup_prefix(conv0_prompt, 14080, rs3), "the second lookup is not a clean miss (unlink failed)");
        // §353 amended 3.4: the corrupt-fallback cold re-prefill must decode 16/16 exact tokens against
        // the g3.3 reference, AND a second clean cold re-prefill control at the same pool/tier state must
        // match it bit-identically (16/16 exact tokens AND max_abs_diff == 0.000e+00): the rejected corrupt
        // file must have left zero state contamination in PagedKvPool, PrefixRadixIndex, HostPagePool or
        // CompositionHook.
        int32_t first = -1;
        std::vector<int32_t> got_toks; std::vector<float> got_logits;
        ok = prefill(conv0_prompt, first) && decode_n(first, 16, got_toks, got_logits);
        clause(ok, "g3.4 fallback re-prefill decode");
        compare_run(conv0_toks, conv0_ref_logits, got_toks, got_logits, "g3.4", false);
        int32_t first2 = -1;
        std::vector<int32_t> ctl_toks; std::vector<float> ctl_logits;
        ok = prefill(conv0_prompt, first2) && decode_n(first2, 16, ctl_toks, ctl_logits);
        clause(ok, "g3.4 control cold re-prefill decode");
        clause(first2 == first, "g3.4 control first token differs from the fallback re-prefill");
        compare_run(got_toks, got_logits, ctl_toks, ctl_logits, "g3.4-control", true);
        evict_all();
        dump_census("g3.4");
    }

    // ---------------------------------------------------------------- g3.5: cross-boot anti-aliasing (§358 (b))
    // The 352 Gate 4 defect, as a standing regression: c0's boundary is parked; c0 turn1 ADOPTS it (zero
    // intermediate ck_save) and ends; c1 then prefills and alloc_page recycles exactly the slots c0's end
    // released; after a service reopen (the cross-boot edge) c0 turn2 adopts again.  With the shipped bare
    // release, c0's stale keys still name those live recycled slots and seal_page "dedups" onto foreign
    // bytes (alias_dedups > 0, decode not bit-exact).  With the slot_gen law + end_slot radix release, the
    // restore re-seals its own fresh pages: zero aliasing, 16/16 tokens, 0.000e+00.
    {
        std::printf("g3.5 cross-boot anti-aliasing (c0 adopt/end -> c1 recycle -> reopen -> c0 turn2)\n");
        const std::vector<int32_t> p0 = prompt_tokens(4096, 0xC0FFEE01ull);
        const std::vector<int32_t> p1 = prompt_tokens(4096, 0xC0FFEE02ull);
        // Boot A phase 1: park c0's boundary (the boot-1 ck_save the serve had on disk) + live reference.
        int32_t first0 = -1;
        bool ok = prefill(p0, first0);
        ok = ok && spill_boundary();
        sio->drain();
        std::vector<int32_t> ref_toks; std::vector<float> ref_logits;
        ok = ok && decode_n(first0, 16, ref_toks, ref_logits);
        clause(ok, "g3.5 boot-A c0 prefill/spill/reference decode");
        std::fprintf(stderr, "G35A DIAG: ok=%d first0=%d cuda=%s pool live=%lld cm=%lld cu=%lld leaks=%lld\n",
            (int) ok, first0, cudaGetErrorString(cudaPeekAtLastError()), (long long) kv.census().slots_live,
            (long long) kv.census().slots_cached_mapped, (long long) kv.census().slots_cached_unmapped,
            (long long) kv.census().leaks);
        evict_all();
        sio->close();
        sio.reset(new StateIOService());
        if (!sio->open(geo, sc, err)) { std::printf("STATE IO REOPEN FAIL: %s\n", err.c_str()); return 2; }
        // Boot A phase 2: c0 turn1 = adopt from disk, ZERO intermediate ck_save, then the end_slot release.
        StateIOService::Restore rs0;
        ok = sio->lookup_prefix(p0, 4096, rs0);
        clause(ok, "g3.5 boot-A c0 turn1 adopt lookup misses");
        alias_dedups = 0;
        std::vector<int32_t> t1; std::vector<float> l1;
        ok = ok && restore_and_run(p0, rs0, t1, l1, first0);
        clause(ok, "g3.5 boot-A c0 turn1 adopt decode");
        clause(alias_dedups == 0, "g3.5 c0 turn1 adopt deduped against stale radix entries");
        release_current();                       // end_slot: sealed pages back through the radix (§358 (b))
        r = Run{};
        // c1 turn1: fresh prefill; alloc_page recycles exactly c0's just-released cached slots.  c1's pages
        // stay claimed (the serve reality: its checkpoint pins hold them) so c0 turn2 mints DIFFERENT slots
        // and the stale-key dedup, if any, lands on foreign live pages.
        int32_t first1 = -1;
        ok = prefill(p1, first1) && spill_boundary();
        sio->drain();
        clause(ok, "g3.5 boot-A c1 prefill/spill (slot recycle through c0's released slots)");
        // Boot B: c0 turn2 adopts again across the reopen.
        sio->close();
        sio.reset(new StateIOService());
        if (!sio->open(geo, sc, err)) { std::printf("STATE IO REOPEN FAIL: %s\n", err.c_str()); return 2; }
        StateIOService::Restore rs1;
        ok = sio->lookup_prefix(p0, 4096, rs1);
        clause(ok, "g3.5 boot-B c0 turn2 lookup misses");
        alias_dedups = 0;
        std::vector<int32_t> t2; std::vector<float> l2;
        ok = ok && restore_and_run(p0, rs1, t2, l2, first0);
        clause(ok, "g3.5 boot-B c0 turn2 restore decode");
        clause(alias_dedups == 0, "g3.5 cross-boot aliasing: c0 turn2 re-sealed against foreign pages");
        compare_run(ref_toks, ref_logits, t2, l2, "g3.5", true);
        evict_all();
        dump_census("g3.5");
    }

    reap();
    sio->close();
    clause(sio->census().leaks == 0, "service closed with outstanding claims");
    clause(kv.census().leaks == 0, "pool census leaks after teardown");
    hook.close();
    ex.close();
    kv.close();
    states.close();
    pool.close();
    std::printf("M2A STATEIO PROBE %s (clause failures %lld)\n", fails ? "FAIL" : "PASS", (long long) fails);
    std::fflush(stdout);
    return fails ? 1 : 0;
}

// ------------------------------------------------------------------ §353 M2-B BasinKV: the Gate 3 proofs
//
// g3.1  A 12,288-token stream whose oldest 8,192 tokens (128 logical pages) have moved to the host arena
//       decodes 32 tokens BIT-EXACT against the same stream with every page in VRAM.  A spilled page carries
//       the same INT8 codes and the same FP16 scales, only under a mapped-pinned base, so the arithmetic is
//       the shipped arithmetic and the bar is 0.000e+00.
// g3.2  The same prompt read in 4,096-token chunks, spilling between chunks, so the NEXT chunk's prompt
//       attention reaches its own context through the host arena.  That attention is the PROMPT kernel, and
//       its host arm is the v1 register-load instantiation: the sm_80+ INT8 tensor-core arm stages K/V with
//       cp.async, which cannot read PCIe-mapped host memory on SM86 (it faults IMA).  A different
//       instantiation is a different reduction order, so this arm's bar is token-exact plus rel_L2 <= 1e-3 -
//       the same scoping §347 set for the coalesced multi-segment attention.
// g3.3  A 123,008-token stream (1,922 logical pages: ~1,632 MiB of KV if it all stayed in VRAM) prefilled with
//       the spill policy on: 0 pool refusals, 16 decode tokens, the POST-spill KV working set under the
//       450 MiB bar, and 0 leaks.
//
// The probe plays serve's part by hand - copy the page out, release its VRAM through the radix, install the
// tables with update_pages_basin - because the POLICY lives in serve and the PATH lives here.  Both arms of a
// pair decode from the SAME first token (the reference's), the §353 law that keeps a cold-prefill comparison
// from being charged for a token the reference itself produced.
int m2b_basinkv_probe_mode(int64_t bulk_rows, int64_t ctx_tokens, int64_t hot_tokens, int64_t spill_after,
                           int64_t host_mib, bool hits) {
    std::printf("== 353 M2-B basinkv probe (bulk=%lld ctx=%lld hot=%lld spill_after=%lld host_mib=%lld %s) ==\n",
                (long long) bulk_rows, (long long) ctx_tokens, (long long) hot_tokens,
                (long long) spill_after, (long long) host_mib, g_gdn_bf16 ? "bf16" : "fp32");
    if (bulk_rows <= 0 || bulk_rows % 64) { std::printf("--m2b-bulk wants a positive multiple of 64\n"); return 2; }
    if (ctx_tokens < 12288) ctx_tokens = 12288;
    ctx_tokens = ctx_tokens / 64 * 64;
    if (hot_tokens < 64) hot_tokens = 64;
    int64_t fails = 0;
    auto clause = [&](bool ok, const char* what) {
        if (!ok) { ++fails; std::printf("  FAIL: %s\n", what); }
        else std::printf("  ok: %s\n", what);
    };
    std::string err;
    ModelCore mc;
    ModelCore::Config mcfg;
    mcfg.pack_dir = g_pack_dir;
    mcfg.native_shards = {g_native_gguf, g_ple_gguf};
    mcfg.expert_profile = g_expert_profile;
    if (!mc.open(mcfg, err)) { std::printf("MODEL LOAD FAIL: %s\n", err.c_str()); return 2; }
    const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
    if (!err.empty()) { std::printf("geometry: %s\n", err.c_str()); return 2; }
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    VramPool pool;
    CHECK(pool.open((int64_t) free_b - 640 * MiB, 0, err), "pool open: %s", err.c_str());
    PagedKvPool kv;
    CHECK(kv.open(geo, pool, 65536, err), "kv open: %s", err.c_str());
    StreamStatePool states;
    CHECK(states.open(kCompiledGeometry, pool, err, g_gdn_bf16), "states open: %s", err.c_str());
    PrefixRadixIndex radix;
    CompositionHook hook;
    CompositionHook::Config hcfg;
    hcfg.gdn_bf16 = g_gdn_bf16;
    hcfg.use_hits = hits;
    hcfg.ple_gguf = g_ple_gguf;
    hcfg.native_gguf = g_native_gguf;
    hcfg.max_cells = (ctx_tokens + 64 + 128 + 63) / 64 * 64;
    if (hits && !mc.open_expert_tier((int64_t) tier_budget_mib(1 << 20) * MiB, tier_reserve_mib(), err))
        { std::printf("EXPERT TIER FAIL: %s\n", err.c_str()); return 3; }
    if (hits && !mc.fill_expert_tier(err))
        { std::printf("EXPERT TIER FILL FAIL: %s\n", err.c_str()); return 3; }
    if (!hook.open(mc, kv, states, hcfg, err)) { std::printf("HOOK OPEN FAIL: %s\n", err.c_str()); return 2; }
    // The §353 gate law in the probe's own terms: an arena opened with a 0 budget allocates nothing and every
    // entry point refuses.  The probe always opens one (that IS the arm under test) and wires it into the hook,
    // which is the one call serve makes when HG_BASINKV is on and passes null when it is off.
    BasinKvHostArena basin;
    if (!basin.open(geo, host_mib * MiB, err)) { std::printf("BASINKV OPEN FAIL: %s\n", err.c_str()); return 2; }
    hook.set_basin_kv(&basin);
    std::printf("  arena: slots %lld x %.3f MiB = %.1f MiB (page_bytes %lld x %lld layers)\n",
                (long long) basin.max_pages(), basin.bytes_per_page() / (1024.0 * 1024.0),
                basin.max_pages() * basin.bytes_per_page() / (1024.0 * 1024.0),
                (long long) geo.page_bytes, (long long) geo.n_qsa_layers);
    // §374 (A): the host-read proof counter.  A spilled page whose attention never reached the host arena fails
    // SILENTLY: the HOST=false kernel sees `page <= -2`, leaves r = -1, and the page is masked to weight 0 - a
    // wrong answer with no crash and no census line.  So every leg of this probe proves the host path actually
    // ran: the counter is zeroed before a phase and read after it.  serve never registers one, so the field stays
    // null there and the kernels' increment is a null check that never fires.
    unsigned long long* basin_reads_dev = nullptr;
    if (cudaMalloc(&basin_reads_dev, sizeof(unsigned long long)) != cudaSuccess) {
        std::printf("BASINKV PROBE: host_reads counter alloc failed\n");
        return 2;
    }
    hook.set_basin_reads(basin_reads_dev);
    auto reads_reset = [&]() {
        if (cudaMemset(basin_reads_dev, 0, sizeof(unsigned long long)) != cudaSuccess)
            std::printf("  host_reads RESET FAIL\n");
    };
    auto reads_get = [&]() -> unsigned long long {
        cudaDeviceSynchronize();   // the probe is single-lane; a device sync is the whole ordering it needs
        unsigned long long v = 0;
        if (cudaMemcpy(&v, basin_reads_dev, sizeof(unsigned long long), cudaMemcpyDeviceToHost) != cudaSuccess)
            std::printf("  host_reads READ FAIL\n");
        return v;
    };
    // §375 discriminator (2): the SAME proof for the indexer refill.  gather_indexer refills the dense
    // idx_pooled window from the VRAM Idx arena or, for a <= -2 slot_tab entry, from basin_->dev_idx; if that
    // host leg never ran, the block scores for spilled pages read freed VRAM and the selection is wrong while
    // the attention rows stay perfect.  A separate counter keeps the two paths distinguishable.
    unsigned long long* basin_idx_dev = nullptr;
    if (cudaMalloc(&basin_idx_dev, sizeof(unsigned long long)) != cudaSuccess) {
        std::printf("BASINKV PROBE: idx_reads counter alloc failed\n");
        return 2;
    }
    hook.set_basin_idx_reads(basin_idx_dev);
    auto idx_reads_reset = [&]() {
        if (cudaMemset(basin_idx_dev, 0, sizeof(unsigned long long)) != cudaSuccess)
            std::printf("  idx_reads RESET FAIL\n");
    };
    auto idx_reads_get = [&]() -> unsigned long long {
        cudaDeviceSynchronize();
        unsigned long long v = 0;
        if (cudaMemcpy(&v, basin_idx_dev, sizeof(unsigned long long), cudaMemcpyDeviceToHost) != cudaSuccess)
            std::printf("  idx_reads READ FAIL\n");
        return v;
    };
    WideBatchExecutor ex;
    {
        std::vector<LayerHook*> hs((size_t) kCompiledGeometry.n_layers, &hook);
        CHECK(ex.open((int) kCompiledGeometry.n_layers, hs, err), "executor open: %s", err.c_str());
    }
    const int64_t P = geo.page_tokens, Q = geo.n_qsa_layers;
    const int64_t V = kCompiledGeometry.n_vocab;
    auto prompt_tokens = [&](int64_t n, uint64_t seed) {
        std::vector<int32_t> t = make_tokens(n, seed);
        for (auto& x : t) x %= (int32_t) V;      // embed_rows_kernel has NO bounds check (iq_kernels.cu)
        return t;
    };

    struct Run {
        std::vector<int32_t> toks;
        int64_t pos = 0;
        std::vector<PageId> sealed, cur, held_new, dedup_refs;
        std::vector<uint64_t> keys;
        std::vector<int32_t> basin_host;      // per logical page: -1 in VRAM, >= 0 a BasinKV host slot
    };
    Run r;
    int64_t pool_refusals = 0;                // g3.3's "0 POOL REFUSED" clause
    int64_t peak_post_mib = 0, pre_mib = 0;   // post-spill KV high-water, and the all-in-VRAM counterfactual
    auto kv_mib = [&]() -> int64_t {
        const auto kc = kv.census();
        return (int64_t) ((double) (kc.slots_live + kc.slots_cached_mapped) * (double) geo.page_bytes
                          / (1024.0 * 1024.0));
    };
    auto release_current = [&]() {
        // The probe's complete ownership set, mirroring the FIXED end_slot law (§358(b)): sealed pages go back
        // THROUGH the radix, only the unsealed r.cur tail gets a bare release.  A spilled page's VRAM half was
        // already released by spill_pages (its slot reads kNoPage here), and its host half is this run's own
        // allocation - it goes back to the arena, or the arena leaks a stream's pages for the life of the run.
        for (size_t i = 0; i < r.sealed.size(); ++i) {
            if (r.sealed[i] == kNoPage) continue;
            const size_t logical = i / (size_t) Q;
            // The key the page was filed under: seal_page files it as page_hash(parent, toks, P), which is
            // exactly seal_key(parent, toks, P) == r.keys[logical] (paged_kv.hpp:193 - seal_key IS page_hash).
            // Recomputing page_hash with r.keys[logical] as the PARENT would name the NEXT page's key and leave
            // a stale entry naming a dead slot.
            radix.release(kv, (int) (i % (size_t) Q), r.keys[logical], r.sealed[i]);
        }
        for (PageId p : r.cur) if (p != kNoPage) kv.release_page(p);
        for (int32_t h : r.basin_host) if (h >= 0) basin.release(h);
    };
    auto claim_page = [&](int64_t logical) -> bool {
        r.cur.assign((size_t) Q, kNoPage);
        for (int64_t q = 0; q < Q; ++q) {
            r.cur[(size_t) q] = kv.alloc_page((int) q);
            if (r.cur[(size_t) q] == kNoPage) { ++pool_refusals; return false; }
            r.held_new.push_back(r.cur[(size_t) q]);
        }
        (void) logical;
        return true;
    };
    auto seal_pages = [&](int64_t logical) {
        const int32_t* toks = r.toks.data() + logical * P;
        const uint64_t parent = r.keys.empty() ? 0 : r.keys[(size_t) logical - 1];
        const uint64_t key = PrefixRadixIndex::seal_key(parent, toks, P);
        r.keys.push_back(key);
        for (int64_t q = 0; q < Q; ++q) {
            bool deduped = false;
            const PageId owner = radix.seal_page(kv, (int) q, key, toks, r.cur[(size_t) q], deduped);
            if (deduped) { r.dedup_refs.push_back(owner);
                           for (auto& p : r.held_new) if (p == r.cur[(size_t) q]) { p = kNoPage; break; } }
            r.sealed.push_back(owner);
        }
        r.cur.clear();
        if (r.basin_host.size() < r.keys.size()) r.basin_host.resize(r.keys.size(), -1);
    };
    auto push_tables = [&]() -> bool {
        std::vector<PageId> all = r.sealed;
        for (PageId p : r.cur) all.push_back(p);
        int64_t spilled = 0;
        for (int32_t h : r.basin_host) if (h >= 0) ++spilled;
        if (spilled > 0) {
            const int64_t n_logical = (int64_t) all.size() / Q;
            if (r.basin_host.size() < (size_t) n_logical) r.basin_host.resize((size_t) n_logical, -1);
            return hook.update_pages_basin(0, all, r.basin_host, err);
        }
        return hook.update_pages(0, all, err);
    };
    // The spill, in the probe's own hands: copy the page's five components for every QSA layer into a host
    // slot (copy_page_from_kv SYNCHRONIZES before it returns, so the VRAM release below cannot race the copy),
    // then release the VRAM through the radix exactly as end_slot does, then let push_tables encode the host
    // slot into both tables.  A full arena stops the spill; it is never an error.
    auto spill_pages = [&](int64_t from_logical, int64_t to_logical) -> int64_t {
        int64_t moved = 0;
        const int64_t n_logical = (int64_t) r.keys.size();
        if (r.basin_host.size() < (size_t) n_logical) r.basin_host.resize((size_t) n_logical, -1);
        for (int64_t i = from_logical; i < to_logical && i < n_logical; ++i) {
            if (r.basin_host[(size_t) i] >= 0) continue;
            const long long h = basin.alloc();
            if (h < 0) break;
            std::string e2;
            if (!basin.copy_page_from_kv(kv, r.sealed.data() + (size_t) i * (size_t) Q, h,
                                         (void*) ex.stream(), e2)) {
                basin.release(h);
                std::printf("  SPILL COPY FAIL p%lld: %s\n", (long long) i, e2.c_str());
                break;
            }
            r.basin_host[(size_t) i] = (int32_t) h;
            for (int64_t q = 0; q < Q; ++q) {
                const size_t ix = (size_t) i * (size_t) Q + (size_t) q;
                if (r.sealed[ix] == kNoPage) continue;
                radix.release(kv, (int) q, r.keys[(size_t) i], r.sealed[ix]);
                r.sealed[ix] = kNoPage;
            }
            ++moved;
        }
        if (moved) {
            radix.prune(kv);
            kv.evict_cached(moved * Q);
            pool.release_free(moved * Q * geo.page_bytes);
        }
        return moved;
    };
    // serve's policy, same law: a stream at or under spill_after keeps every page in VRAM; past it, everything
    // but the newest hot_tokens tokens is spillable, oldest first.
    // §374 (B): the thresholds are PARAMETERS, not the leg's own knobs.  g3.2's 12,288-token prefill sits under
    // the leg's spill_after (24,576), so with the thresholds hard-wired its between-chunk spill never fired and
    // the leg graded a spilled arm against itself - a vacuous pass.  The leg now asks for an effective
    // spill_after/hot pair that its own length crosses.
    auto spill_policy = [&](int64_t sa, int64_t ht) -> int64_t {
        const int64_t n_logical = (int64_t) r.keys.size();
        if (n_logical * P <= sa) return 0;
        const int64_t hot = std::max<int64_t>(1, ht / P);
        if (n_logical <= hot) return 0;
        const int64_t pre = kv_mib();
        if (pre > pre_mib) pre_mib = pre;
        const int64_t moved = spill_pages(0, n_logical - hot);
        if (moved) { const int64_t post = kv_mib(); if (post > peak_post_mib) peak_post_mib = post; }
        return moved;
    };
    struct BulkCb { int32_t last_best = -1; bool failed = false; std::vector<float> last_row; };
    auto bulk_cb = [](void* vctx, int64_t, const float* dev_logits) {
        BulkCb* b = static_cast<BulkCb*>(vctx);
        static std::vector<float> row;
        if (row.size() != (size_t) kCompiledGeometry.n_vocab) row.resize((size_t) kCompiledGeometry.n_vocab);
        if (cudaMemcpy(row.data(), dev_logits, row.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            b->failed = true; return;
        }
        int64_t best = 0; float bv = row[0];
        for (int64_t v = 1; v < (int64_t) row.size(); ++v) if (row[(size_t) v] > bv) { bv = row[(size_t) v]; best = v; }
        b->last_best = (int32_t) best;
        // §375 discriminator (1): keep the LAST chunk's whole logits row.  Comparing only its argmax (the
        // first-token clause) hides a wrong attention sum that happens to keep the same winner; the full row
        // says whether the divergence is already in the prefill or only shows up at decode.
        b->last_row = row;
    };
    std::vector<float> pf_last_row;      // the last prefill arm's final-chunk logits row (§375 (1))
    auto logsig = [](const std::vector<float>& row) -> unsigned long long {
        // A digest of one logits row, so two probe processes can be compared (the STRATA_PROMPT_ATTN_V1=1
        // control leg runs as its own process).  Bit-exact rows share a digest; any differing bit changes it.
        // FNV-1a over the value bits, so the digest is ORDER-sensitive: a permuted row is a different digest.
        unsigned long long x = 1469598103934665603ull;
        for (size_t i = 0; i < row.size(); ++i) {
            unsigned int bits = 0;
            std::memcpy(&bits, &row[i], 4);
            x ^= (unsigned long long) bits;
            x *= 1099511628211ull;
        }
        return x;
    };
    auto tok_sig = [](const std::vector<int32_t>& t) -> unsigned long long {
        // The same digest law over a token run, for the decode half of the cross-process split.
        unsigned long long x = 1469598103934665603ull;
        for (int32_t v : t) { x ^= (unsigned long long) (unsigned int) v; x *= 1099511628211ull; }
        return x;
    };
    auto row_diff = [](const std::vector<float>& a, const std::vector<float>& b, double& max_abs,
                       double& rel_l2) {
        max_abs = 0.0; rel_l2 = 0.0;
        if (a.size() != b.size() || a.empty()) { max_abs = -1.0; rel_l2 = -1.0; return; }
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = (double) a[i] - (double) b[i];
            if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
            num += d * d; den += (double) b[i] * (double) b[i];
        }
        rel_l2 = den > 0.0 ? std::sqrt(num / den) : (num > 0.0 ? 1e30 : 0.0);
    };
    // §375 cross-process quantifier: a digest says two rows differ; it cannot say by HOW MUCH.  With
    // BASINKV_ROW_DUMP=<dir> set, each arm's rows are also written raw (little-endian float32, one file per
    // arm), so the default leg and the STRATA_PROMPT_ATTN_V1=1 control leg - separate processes - can be
    // differenced exactly afterwards.  Unset (every other run, including the gates) writes nothing.
    auto dump_row = [&](const std::vector<float>& row, const std::string& tag) {
        const char* dir = std::getenv("BASINKV_ROW_DUMP");
        if (dir == nullptr || row.empty()) return;
        const std::string path = std::string(dir) + "/row-" + tag + ".f32";
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (f == nullptr) { std::printf("  row dump FAIL %s\n", path.c_str()); return; }
        std::fwrite(row.data(), sizeof(float), row.size(), f);
        std::fclose(f);
        std::printf("  row dump: %s (%zu floats)\n", path.c_str(), row.size());
    };
    auto prefill = [&](const std::vector<int32_t>& prompt, int32_t& first_tok, bool spill_between,
                       int64_t eff_spill_after, int64_t eff_hot_tokens) -> bool {
        release_current();
        r = Run{};
        r.toks = prompt;
        hook.unbind_stream(0);
        if (!hook.bind_stream(0, {}, err)) { std::fprintf(stderr, "PF: bind %s\n", err.c_str()); return false; }
        kv.evict_cached(1 << 20);
        radix.prune(kv);
        pool.release_free(INT64_MAX);
        if (!hook.bulk_open(bulk_rows, err)) { std::fprintf(stderr, "PF: open %s\n", err.c_str()); return false; }
        BulkCb cb;
        int64_t at = 0;
        while (at < (int64_t) prompt.size()) {
            const int64_t take = std::min(bulk_rows, (int64_t) prompt.size() - at);
            for (int64_t k = 0; k < take; ++k) {
                const int64_t pcell = at + k;
                if (pcell > 0 && pcell % P == 0 && !r.cur.empty()) seal_pages(pcell / P - 1);
                if (pcell % P == 0 && !claim_page(pcell / P)) { std::fprintf(stderr, "PF at %lld: claim\n", (long long) pcell); return false; }
            }
            if (!push_tables()) { std::fprintf(stderr, "PF at %lld: tables %s\n", (long long) at, err.c_str()); return false; }
            if (!hook.bulk_prefill(0, r.toks.data() + at, take, at, ex.stream(), err, 0, bulk_cb, &cb)) { std::fprintf(stderr, "PF at %lld: bulk_prefill %s\n", (long long) at, err.c_str()); return false; }
            if (cb.failed) { std::fprintf(stderr, "PF at %lld: cb failed\n", (long long) at); return false; }
            at += take; r.pos += take;
            if (spill_between) {
                // The between-chunk spill point, same place serve takes it: the chunk's pages are sealed, the
                // open page is still in r.cur, and the NEXT chunk's attention is what reads the host arena.
                // §374 (B) order: spill FIRST, then push the tables.  Pushing first published the pre-spill
                // (all-VRAM) tables and then moved pages without re-publishing, so the next chunk's attention
                // never saw a `<= -2` entry - the spill was invisible and the leg was vacuous.
                spill_policy(eff_spill_after, eff_hot_tokens);
                if (!push_tables()) { std::fprintf(stderr, "PF at %lld: tables after spill %s\n", (long long) at, err.c_str()); return false; }
            }
        }
        if (!r.cur.empty()) seal_pages((int64_t) prompt.size() / P - 1);   // prompt ends on a page boundary
        if (!push_tables()) { std::fprintf(stderr, "PF: final tables %s\n", err.c_str()); return false; }
        if (!hook.bulk_close(ex.stream(), err)) { std::fprintf(stderr, "PF: close %s\n", err.c_str()); return false; }
        first_tok = cb.last_best;
        pf_last_row = std::move(cb.last_row);   // §375 (1): the final chunk's full logits row for this arm
        return first_tok >= 0;
    };
    auto decode_n = [&](int32_t first, int64_t n, std::vector<int32_t>& toks_out,
                        std::vector<float>& logits_out, bool spill_at_seals) -> bool {
        toks_out.clear(); logits_out.clear();
        int32_t tok = first;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t pcell = r.pos;
            if (pcell > 0 && pcell % P == 0 && !r.cur.empty()) seal_pages(pcell / P - 1);
            if (spill_at_seals && pcell % P == 0) spill_policy(spill_after, hot_tokens);
            if (pcell % P == 0 && !claim_page(pcell / P)) { std::fprintf(stderr, "DEC %lld: claim\n", (long long) i); return false; }
            if (pcell % P == 0 && !push_tables()) { std::fprintf(stderr, "DEC %lld: tables %s\n", (long long) i, err.c_str()); return false; }
            CompositionHook::WindowRow w;
            w.stream_id = 0; w.token = tok; w.pos = pcell; w.first = (pcell == 0);
            std::vector<CompositionHook::WindowRow> wrows{w};
            StepRow sr; sr.stream_id = 0; sr.tokens = 1; sr.prefix_cells = pcell; sr.decode = true;
            StepBatch batch; batch.rows = {sr};
            if (!hook.begin_window(wrows, ex.stream(), err)) { std::fprintf(stderr, "DEC %lld: begin %s\n", (long long) i, err.c_str()); return false; }
            WideBatchExecutor::Stats st;
            if (!ex.run(batch, StreamDeviceTable{}, st, err)) { std::fprintf(stderr, "DEC %lld: run %s\n", (long long) i, err.c_str()); return false; }
            if (!hook.finish_window(wrows, ex.stream(), err)) { std::fprintf(stderr, "DEC %lld: finish %s\n", (long long) i, err.c_str()); return false; }
            if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { std::fprintf(stderr, "DEC %lld: sync\n", (long long) i); return false; }
            const float* lg = hook.logits_row(0);
            if (!lg) { std::fprintf(stderr, "DEC %lld: no logits\n", (long long) i); return false; }
            std::vector<float> row((size_t) V);
            cudaMemcpy(row.data(), lg, (size_t) V * 4, cudaMemcpyDeviceToHost);
            logits_out.insert(logits_out.end(), row.begin(), row.end());
            int64_t best = 0; float bv = row[0];
            for (int64_t v = 1; v < V; ++v) if (row[(size_t) v] > bv) { bv = row[(size_t) v]; best = v; }
            toks_out.push_back((int32_t) best);
            tok = (int32_t) best;
            ++r.pos;
        }
        return true;
    };
    auto compare_run = [&](const std::vector<int32_t>& ref_toks, const std::vector<float>& ref_logits,
                           const std::vector<int32_t>& got_toks, const std::vector<float>& got_logits,
                           const char* tag, bool bit_exact, double rel_l2_bar) {
        int64_t tok_match = 0;
        for (size_t i = 0; i < ref_toks.size() && i < got_toks.size(); ++i)
            if (ref_toks[i] == got_toks[i]) ++tok_match;
        double max_abs = 0.0, num = 0.0, den = 0.0;
        int64_t nan = 0;
        for (size_t i = 0; i < ref_logits.size() && i < got_logits.size(); ++i) {
            if (std::isnan(got_logits[i])) ++nan;
            const double d = (double) got_logits[i] - (double) ref_logits[i];
            if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
            num += d * d; den += (double) ref_logits[i] * (double) ref_logits[i];
        }
        const double rel = den > 0.0 ? std::sqrt(num / den) : (num > 0.0 ? 1.0 : 0.0);
        std::printf("  %s: tokens %lld/%lld max_abs_diff %.3e rel_L2 %.3e nan %lld\n", tag,
                    (long long) tok_match, (long long) ref_toks.size(), max_abs, rel, (long long) nan);
        clause(tok_match == (int64_t) ref_toks.size(), "spilled decode tokens differ from the reference");
        if (bit_exact) clause(max_abs == 0.0, "spilled decode logits are not bit-exact (max_abs_diff != 0.000e+00)");
        clause(rel <= rel_l2_bar, "spilled decode logits exceed the rel_L2 bar");
        clause(nan == 0, "NaN in the spilled decode logits");
    };

    // ---------------------------------------------------------------- g3.1: spilled decode, bit-exact
    {
        std::printf("g3.1 spilled decode (12,288 prompt, oldest 8,192 spilled, 4,096 hot, 32 decode)\n");
        const std::vector<int32_t> prompt = prompt_tokens(12288, 0xB51CEull);
        int32_t first = -1, first2 = -1;
        std::vector<int32_t> ref_t, got_t;
        std::vector<float> ref_l, got_l;
        bool ok = prefill(prompt, first, false, spill_after, hot_tokens);
        reads_reset();
        if (ok) ok = decode_n(first, 32, ref_t, ref_l, false);
        const unsigned long long ref_reads = reads_get();
        clause(ok, "g3.1 reference prefill+decode (all pages in VRAM)");
        // §374 (A): the reference leg must read the host arena ZERO times - it has no spilled page, so a non-zero
        // count here would mean the host arm is firing for VRAM-resident streams.
        clause(ref_reads == 0, "g3.1 reference decode made ZERO host-arena reads");
        const int64_t ref_pages = (int64_t) r.keys.size();
        clause(ref_pages == 192, "g3.1 reference sealed 192 logical pages");
        const int64_t ref_kv = kv_mib();
        ok = prefill(prompt, first2, false, spill_after, hot_tokens);
        clause(ok, "g3.1 spill-arm prefill");
        clause(first2 == first, "g3.1 spill-arm prefill reproduced the reference's first token");
        const int64_t moved = spill_pages(0, 128);
        clause(moved == 128, "g3.1 spilled exactly 128 logical pages (8,192 tokens)");
        // §374 (B): the spill moved pages AFTER the last push_tables, so publish the host encodings before the
        // first spilled decode step.  (The decode graph itself is now captured HOST=true unconditionally - §374 (A)
        // - but the tables are still what names the host slot, and this leg spills by hand rather than by policy.)
        ok = ok && push_tables();
        clause(ok, "g3.1 spill-arm published the host page tables");
        reads_reset();
        ok = ok && decode_n(first, 32, got_t, got_l, false);
        const unsigned long long got_reads = reads_get();
        clause(ok, "g3.1 spill-arm decode");
        // §374 (A): the two clauses that make a silent mask impossible.  The host arena must have been READ, and
        // the decode must have run on the graph (an eager fallback would mean the graph refused the batch, which
        // is exactly how a spilled stream used to end up on a HOST=false body).
        clause(got_reads > 0, "g3.1 spilled decode READ the host arena");
        const int64_t eager = hook.census().eager_fallbacks;
        clause(eager == 0, "g3.1 spilled decode ran on the graph (graph eager_fallbacks == 0)");
        std::printf("  host reads: reference %llu, spilled decode %llu; graph eager_fallbacks %lld\n",
                    (unsigned long long) ref_reads, (unsigned long long) got_reads, (long long) eager);
        std::printf("  kv mib: all-VRAM %lld -> after spilling 128 pages %lld (arena holds %lld pages)\n",
                    (long long) ref_kv, (long long) kv_mib(), (long long) basin.census().in_use);
        compare_run(ref_t, ref_l, got_t, got_l, "g3.1 spilled-vs-VRAM", true, 0.0);
        clause(basin.census().pages_spilled == 128, "g3.1 arena census pages_spilled == 128");
        clause(basin.census().bytes_d2h == 128 * basin.bytes_per_page(), "g3.1 arena census bytes_d2h");
    }

    // ---------------------------------------------------------------- g3.2: spilled prefill attention
    {
        std::printf("g3.2 spilled between-chunk prefill (12,288 prompt in 4,096-token chunks, 32 decode)\n");
        const std::vector<int32_t> prompt = prompt_tokens(12288, 0xB51CEull);
        int32_t first = -1, first2 = -1;
        std::vector<int32_t> ref_t, got_t;
        std::vector<float> ref_l, got_l;
        // §374 (B): effective thresholds this leg's own length crosses.  At the leg's 24,576-token spill_after a
        // 12,288-token prefill never spills, so the arm under test never ran and the comparison was vacuous.
        // 3,072 / 2,048 means: from the second chunk on, everything but the newest 2,048 tokens is host-resident.
        const int64_t g32_spill_after = 3072, g32_hot = 2048;
        idx_reads_reset();
        bool ok = prefill(prompt, first, false, spill_after, hot_tokens);
        const std::vector<float> ref_pf_row = pf_last_row;      // §375 (1): the reference's final-chunk row
        dump_row(ref_pf_row, "g32-ref-prefill");
        const unsigned long long ref_idx_reads = idx_reads_get();
        if (ok) ok = decode_n(first, 32, ref_t, ref_l, false);
        dump_row(ref_l, "g32-ref-decode");
        clause(ok, "g3.2 reference prefill+decode (same chunking, no spill)");
        reads_reset();
        idx_reads_reset();
        ok = prefill(prompt, first2, true, g32_spill_after, g32_hot);   // spill between every chunk
        const std::vector<float> sp_pf_row = pf_last_row;
        dump_row(sp_pf_row, "g32-spill-prefill");
        const unsigned long long pf_reads = reads_get();
        const unsigned long long pf_idx_reads = idx_reads_get();
        clause(ok, "g3.2 spilled prefill");
        clause(first2 == first, "g3.2 spilled prefill reproduced the reference's first token");
        clause(basin.census().pages_spilled > 128, "g3.2 the between-chunk spill moved pages (host attention ran)");
        clause(pf_reads > 0, "g3.2 the spilled PREFILL chunks READ the host arena");
        // §375 discriminator (1): compare the WHOLE final-chunk logits row, not just its winner.  A wrong
        // attention sum can still argmax to the reference's token; the row says whether the divergence is
        // already in the prefill or only appears at decode.  The digest lets the STRATA_PROMPT_ATTN_V1=1
        // control process be compared against this one.
        double pf_max = 0.0, pf_rel = 0.0;
        row_diff(sp_pf_row, ref_pf_row, pf_max, pf_rel);
        std::printf("  g3.2 last-chunk prefill logits: max_abs_diff %.3e rel_L2 %.3e\n", pf_max, pf_rel);
        std::printf("  g3.2 pf-logsig: reference %016llx spilled %016llx (unspilled indexer host hits %llu)\n",
                    (unsigned long long) logsig(ref_pf_row), (unsigned long long) logsig(sp_pf_row),
                    (unsigned long long) ref_idx_reads);
        // §375 discriminators (2)+(3): the indexer refill, proven the same way the attention path was.  A
        // spilled page's Idx component left the VRAM arena with it, so the block scores QSA selects from come
        // out of basin_->dev_idx; if that leg never ran, or ran with the wrong row law, the selection is wrong
        // while every attention row stays perfect - which is exactly the g3.1-green / g3.2-red split.
        clause(pf_idx_reads > 0, "g3.2 the spilled chunks' INDEXER gather READ the host arena");
        int64_t idx_checked = 0, idx_bad = 0, idx_rows = 0;
        {
            int32_t sl = 0; int64_t dim = 0, rpp = 0;
            // host_row = nullptr asks only for the law, so the row buffer is sized before any row is copied.
            // idx_pooled and slot_tab are device allocations: the helper copies both out, this loop never
            // dereferences a device pointer.
            if (hook.idx_row_view(0, 0, 0, nullptr, 0, &sl, &dim, &rpp) && rpp > 0 && dim > 0) {
                const int64_t idx_block = P / rpp;                    // rows_per_page = page_tokens / idx_block
                const int64_t nblk = r.pos / std::max<int64_t>(1, idx_block);
                std::vector<uint16_t> rowbuf((size_t) dim);
                for (int64_t qi = 0; qi < Q; ++qi) {
                    const uint16_t* hi = basin.dev_idx((int) qi);     // mapped pinned: host and device alias it
                    if (hi == nullptr) continue;
                    for (int64_t b = 0; b < nblk; ++b) {
                        int32_t slot = 0; int64_t d2 = 0, r2 = 0;
                        if (!hook.idx_row_view(0, qi, b, rowbuf.data(), dim, &slot, &d2, &r2)) continue;
                        ++idx_rows;
                        if (slot > -2) continue;                      // a VRAM row is not under test here
                        ++idx_checked;
                        const int64_t h = -(slot + 2);
                        const uint16_t* host_row = hi + ((h * r2) + (b % r2)) * d2;
                        if (std::memcmp(rowbuf.data(), host_row, (size_t) d2 * 2) != 0) ++idx_bad;
                    }
                }
            }
        }
        std::printf("  g3.2 indexer rows: %lld gathered rows read back, %lld over host pages, %lld byte-mismatched\n",
                    (long long) idx_rows, (long long) idx_checked, (long long) idx_bad);
        clause(idx_checked > 0, "g3.2 the spilled pages' indexer rows were gathered from the host arena");
        clause(idx_bad == 0, "g3.2 the gathered indexer rows are byte-identical to the host arena");
        reads_reset();
        idx_reads_reset();
        ok = ok && decode_n(first, 32, got_t, got_l, false);
        dump_row(got_l, "g32-spill-decode");
        const unsigned long long dec_reads = reads_get();
        const unsigned long long dec_idx_reads = idx_reads_get();
        clause(ok, "g3.2 spill-arm decode");
        clause(dec_reads > 0, "g3.2 the decode over the spilled context READ the host arena");
        std::printf("  host reads: prefill %llu, decode %llu; indexer host hits: prefill %llu, decode %llu\n",
                    (unsigned long long) pf_reads, (unsigned long long) dec_reads,
                    (unsigned long long) pf_idx_reads, (unsigned long long) dec_idx_reads);
        // §375 cross-process control: the STRATA_PROMPT_ATTN_V1=1 leg runs in its OWN process, so the two runs
        // can only be compared by digest.  These four figures are the decode half of that split (the prefill
        // half is the pf-logsig line above): equal digests mean equal bits across the two prompt kernels.
        std::printf("  g3.2 dec-sig: reference toks %016llx logits %016llx | spilled toks %016llx logits %016llx\n",
                    (unsigned long long) tok_sig(ref_t), (unsigned long long) logsig(ref_l),
                    (unsigned long long) tok_sig(got_t), (unsigned long long) logsig(got_l));
        // rel_L2 <= 1e-3, not bit-exact: the host arm is the prompt kernel's v1 register-load instantiation,
        // and the sm_80+ tensor-core arm it replaces stages K/V with cp.async (which cannot read host memory).
        compare_run(ref_t, ref_l, got_t, got_l, "g3.2 spilled-vs-VRAM", false, 1e-3);
    }

    // ---------------------------------------------------------------- g3.3: the 123K stream at the VRAM bar
    {
        std::printf("g3.3 the long stream (ctx %lld, hot %lld, spill_after %lld, 16 decode)\n",
                    (long long) ctx_tokens, (long long) hot_tokens, (long long) spill_after);
        const std::vector<int32_t> prompt = prompt_tokens(ctx_tokens, 0xC0FFEEull);
        int32_t first = -1;
        std::vector<int32_t> got_t;
        std::vector<float> got_l;
        reads_reset();
        idx_reads_reset();
        const bool ok = prefill(prompt, first, true, spill_after, hot_tokens);
        const unsigned long long pf_reads = reads_get();
        const unsigned long long pf_idx_reads = idx_reads_get();
        clause(ok, "g3.3 the long prefill completed (0 pool refusals, 0 OOM)");
        clause(pool_refusals == 0, "g3.3 the pool refused no page");
        clause(r.keys.size() == (size_t) (ctx_tokens / P), "g3.3 every prompt page sealed");
        const int64_t spilled = (int64_t) basin.census().pages_spilled;
        clause(spilled > 0, "g3.3 pages spilled");
        // §374 (A): the flagship leg proves the host path ran on the prefill chunks; the decode figure is printed
        // for the report (this leg's decode bar stays the 16-token/no-NaN/leak-0 law it shipped with).
        clause(pf_reads > 0, "g3.3 the spilled prefill chunks READ the host arena");
        // §375 (2): the same proof for the indexer refill at flagship scale.
        clause(pf_idx_reads > 0, "g3.3 the spilled chunks' INDEXER gather READ the host arena");
        std::printf("  kv mib: all-in-VRAM counterfactual %lld, post-spill high-water %lld (bar 450)\n",
                    (long long) pre_mib, (long long) peak_post_mib);
        clause(peak_post_mib <= 450, "g3.3 the post-spill KV working set is under 450 MiB");
        reads_reset();
        idx_reads_reset();
        bool dok = ok && decode_n(first, 16, got_t, got_l, true);
        const unsigned long long dec_reads = reads_get();
        const unsigned long long dec_idx_reads = idx_reads_get();
        clause(dok, "g3.3 16 decode tokens over the spilled context");
        std::printf("  host reads: prefill %llu, decode %llu; indexer host hits: prefill %llu, decode %llu\n",
                    (unsigned long long) pf_reads, (unsigned long long) dec_reads,
                    (unsigned long long) pf_idx_reads, (unsigned long long) dec_idx_reads);
        int64_t nan = 0;
        for (float x : got_l) if (std::isnan(x)) ++nan;
        clause(nan == 0, "g3.3 no NaN in the spilled decode logits");
        std::printf("  tokens:");
        for (size_t i = 0; i < got_t.size() && i < 8; ++i) std::printf(" %d", got_t[i]);
        std::printf("%s\n", got_t.size() > 8 ? " ..." : "");
    }

    // ---------------------------------------------------------------- teardown: the leak law
    {
        hook.unbind_stream(0);
        release_current();
        r = Run{};
        const int64_t bleaks = basin.close();
        clause(bleaks == 0, "the arena holds no host slot at close (basinkv leaks 0)");
        const auto kc = kv.census();
        clause(kc.leaks == 0, "the kv pool reports no leak");
        clause(pool.leak_count() == 0, "the vram pool reports no leak");
        std::printf("  census: pages_spilled %lld bytes_d2h %.1f MiB peak_host %.1f MiB streams %lld leaks %lld\n",
                    (long long) basin.census().pages_spilled,
                    basin.census().bytes_d2h / (1024.0 * 1024.0),
                    basin.census().peak_host_bytes / (1024.0 * 1024.0),
                    (long long) basin.census().streams_spilled, (long long) basin.census().leaks);
    }
    hook.close();
    ex.close();
    states.close();
    pool.close();
    std::printf("M2B BASINKV PROBE %s (clause failures %lld)\n", fails ? "FAIL" : "PASS", (long long) fails);
    std::fflush(stdout);
    return fails ? 1 : 0;
}

// ------------------------------------------ §355 M2-C: the host expert tier probe (gate 3 g3.1/g3.2/g3.3)
//
// g3.1  the hybrid host tier (FileExpertSource + a pinned-hot complement of `pin_mib`) against the shipped
//       arena, same 2,048-token prefill + 32 decode tokens in ONE process: 32/32 tokens, logits bit-exact
//       (max_abs_diff 0.000e+00), ram_reads>0 AND file_reads>0 (both host tiers genuinely read),
//       pinned_mib<=16,448, rss_anon_mib<=22,000 and vm_swap_mib==0 (§400: the LIVE fields, sampled
//       while the arm's stack is open - VmHWM is a process-lifetime latch, so peak_rss and rss_file
//       are disclosed, not bound; the arena arm's live rss_anon is printed beside them), 0 leaks.
// g3.2  the pure-mmap posture: no complement is pinned (pinned_mib==0) and the cold tail is genuinely read
//       (file_reads>0) - the bulk pass's bounce ring and the residency staging against an UNPINDED source in
//       gguf_mode - rss_anon_mib<=6,000 (§400), 0 leaks.
// g3.3  hybrid + the §331d adaptation law at cadence 1 + the RES_ASYNC publish path: 64 decode windows,
//       verify_bad==0 (the read-backs say the bytes in the slots ARE the source bytes), plan_rejects==0,
//       leaks==0, pinned_mib<=16,448, rss_anon_mib<=22,000 (§400).
//
// The arms rebuild the whole stack (ModelCore, pool, kv, states, hook, executor): the host tier is the thing
// under test, so it is the thing that gets torn down and opened again.  In g3.1 the hybrid arm runs FIRST -
// VmHWM is the high-water mark of the process lifetime, so the hybrid arm's reading is the hybrid arm's
// number, taken before the arena arm's 40 GiB raises the peak.
int m2c_host_tier_probe_mode(int phase, int64_t pin_mib, int64_t prompt_len, int64_t decode_tok,
                             int64_t windows) {
    std::printf("== 355 M2-C host-tier probe (phase=%d pin_mib=%lld prompt=%lld decode=%lld windows=%lld) ==\n",
                phase, (long long) pin_mib, (long long) prompt_len, (long long) decode_tok,
                (long long) windows);
    if (prompt_len < 64 || prompt_len % 64) { std::printf("--m2c-prompt wants a positive multiple of 64\n"); return 2; }
    if (decode_tok < 1 || windows < 1) { std::printf("--m2c-decode/--m2c-windows want positive counts\n"); return 2; }
    int64_t fails = 0;
    auto clause = [&](bool ok, const char* what) {
        if (!ok) { ++fails; std::printf("  FAIL: %s\n", what); }
        else std::printf("  ok: %s\n", what);
    };
    const int64_t P64 = 64;   // the probe's own page law: prompts are page multiples (the m2b probe's P)

    struct ArmResult {
        bool ok = false;
        std::vector<int32_t> toks;
        std::vector<float> logits;
        ModelCore::HostExpertCensus cen;
        ResidencyService::Stats res{};
        int64_t peak_rss_mib = 0, vm_swap_mib = 0, leaks = 0, eager = 0, pool_refusals = 0;
    };

    auto run_arm = [&](ModelCore::HostExpertMode mode, int64_t pin_bytes, bool residency,
                       int64_t n_decode, ArmResult& out) -> bool {
        std::string err;
        ModelCore mc;
        ModelCore::Config mcfg;
        mcfg.pack_dir = g_pack_dir;
        mcfg.native_shards = {g_native_gguf, g_ple_gguf};
        mcfg.expert_profile = g_expert_profile;
        mcfg.host_expert_mode = mode;
        mcfg.host_expert_pin_bytes = pin_bytes;
        if (!mc.open(mcfg, err)) {
            std::printf("  ARM %s MODEL LOAD FAIL: %s\n", host_expert_mode_name(mode), err.c_str());
            return false;
        }
        const KvPageGeometry geo = KvPageGeometry::for_model(kCompiledGeometry, 64, err);
        if (!err.empty()) { std::printf("  ARM %s geometry: %s\n", host_expert_mode_name(mode), err.c_str()); mc.close(); return false; }
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        VramPool pool;
        if (!pool.open((int64_t) free_b - 640 * MiB, 0, err)) {
            std::printf("  ARM %s pool open: %s\n", host_expert_mode_name(mode), err.c_str()); mc.close(); return false;
        }
        PagedKvPool kv;
        bool ok = kv.open(geo, pool, 65536, err);
        StreamStatePool states;
        if (ok) ok = states.open(kCompiledGeometry, pool, err, g_gdn_bf16);
        PrefixRadixIndex radix;
        CompositionHook hook;
        CompositionHook::Config hcfg;
        hcfg.gdn_bf16 = g_gdn_bf16;
        hcfg.use_hits = true;
        hcfg.ple_gguf = g_ple_gguf;
        hcfg.native_gguf = g_native_gguf;
        const int64_t ctx_tokens = prompt_len + n_decode + 128;
        hcfg.max_cells = (ctx_tokens + 64 + 128 + 63) / 64 * 64;
        hcfg.residency.enabled = residency;
        if (residency) {
            // §331d's law is the shipped default (adapt_law=1, cadence 1 enforced inside it); arm the §331
            // integrity sampler on every epoch so g3.3's mismatch clause reads verify_bad, and leave
            // RES_ASYNC on (the composition default) so the publish path under test is the async one.
            hcfg.residency.verify_per_epoch = 2;
        }
        if (ok && !mc.open_expert_tier((int64_t) tier_budget_mib(6314) * MiB, tier_reserve_mib(), err)) {
            std::printf("  ARM %s EXPERT TIER FAIL: %s\n", host_expert_mode_name(mode), err.c_str()); ok = false;
        }
        if (ok && !mc.fill_expert_tier(err)) {
            std::printf("  ARM %s EXPERT TIER FILL FAIL: %s\n", host_expert_mode_name(mode), err.c_str()); ok = false;
        }
        // The §396 ordering law: the complement is defined against the FILLED tier, so it arrives here,
        // after the fill and before the hook (serve calls it at the same point).
        if (ok && !mc.pin_host_expert_tier(err)) {
            std::printf("  ARM %s HOST EXPERT PIN FAIL: %s\n", host_expert_mode_name(mode), err.c_str()); ok = false;
        }
        if (ok) ok = hook.open(mc, kv, states, hcfg, err);
        if (ok) {
            std::vector<LayerHook*> hs((size_t) kCompiledGeometry.n_layers, &hook);
            WideBatchExecutor ex;
            if (!ex.open((int) kCompiledGeometry.n_layers, hs, err)) {
                std::printf("  ARM %s executor open: %s\n", host_expert_mode_name(mode), err.c_str());
                ok = false;
            } else {
                const int64_t Q = geo.n_qsa_layers;
                const int64_t V = kCompiledGeometry.n_vocab;
                std::vector<int32_t> prompt = make_tokens(prompt_len, 0x4CC11CEull);
                for (auto& x : prompt) x %= (int32_t) V;   // embed_rows_kernel has NO bounds check

                struct Run {
                    std::vector<int32_t> toks;
                    int64_t pos = 0;
                    std::vector<PageId> sealed, cur, held_new, dedup_refs;
                    std::vector<uint64_t> keys;
                };
                Run r;
                auto release_current = [&]() {
                    for (size_t i = 0; i < r.sealed.size(); ++i) {
                        if (r.sealed[i] == kNoPage) continue;
                        radix.release(kv, (int) (i % (size_t) Q), r.keys[i / (size_t) Q], r.sealed[i]);
                    }
                    for (PageId p : r.cur) if (p != kNoPage) kv.release_page(p);
                    for (PageId p : r.dedup_refs) { (void) p; }   // bookkeeping only; the owner releases these
                };
                auto claim_page = [&](int64_t logical) -> bool {
                    r.cur.assign((size_t) Q, kNoPage);
                    for (int64_t q = 0; q < Q; ++q) {
                        r.cur[(size_t) q] = kv.alloc_page((int) q);
                        if (r.cur[(size_t) q] == kNoPage) { ++out.pool_refusals; return false; }
                        r.held_new.push_back(r.cur[(size_t) q]);
                    }
                    (void) logical;
                    return true;
                };
                auto seal_pages = [&](int64_t logical) {
                    const int32_t* toks = r.toks.data() + logical * P64;
                    const uint64_t parent = r.keys.empty() ? 0 : r.keys[(size_t) logical - 1];
                    const uint64_t key = PrefixRadixIndex::seal_key(parent, toks, P64);
                    r.keys.push_back(key);
                    for (int64_t q = 0; q < Q; ++q) {
                        bool deduped = false;
                        const PageId owner = radix.seal_page(kv, (int) q, key, toks, r.cur[(size_t) q], deduped);
                        if (deduped) {
                            r.dedup_refs.push_back(owner);
                            for (auto& p : r.held_new) if (p == r.cur[(size_t) q]) { p = kNoPage; break; }
                        }
                        r.sealed.push_back(owner);
                    }
                    r.cur.clear();
                };
                auto push_tables = [&]() -> bool {
                    std::vector<PageId> all = r.sealed;
                    for (PageId p : r.cur) all.push_back(p);
                    return hook.update_pages(0, all, err);
                };
                struct BulkCb { int32_t last_best = -1; bool failed = false; };
                auto bulk_cb = [](void* vctx, int64_t, const float* dev_logits) {
                    BulkCb* b = static_cast<BulkCb*>(vctx);
                    static std::vector<float> row;
                    if (row.size() != (size_t) kCompiledGeometry.n_vocab) row.resize((size_t) kCompiledGeometry.n_vocab);
                    if (cudaMemcpy(row.data(), dev_logits, row.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                        b->failed = true; return;
                    }
                    int64_t best = 0; float bv = row[0];
                    for (int64_t v = 1; v < (int64_t) row.size(); ++v) if (row[(size_t) v] > bv) { bv = row[(size_t) v]; best = v; }
                    b->last_best = (int32_t) best;
                };
                const int64_t bulk_rows = 2048;
                int32_t first_tok = -1;
                if (hook.bulk_open(bulk_rows, err)) {
                    r.toks = prompt;
                    if (hook.bind_stream(0, {}, err)) {
                        BulkCb cb;
                        int64_t at = 0;
                        while (ok && at < (int64_t) prompt.size()) {
                            const int64_t take = std::min(bulk_rows, (int64_t) prompt.size() - at);
                            for (int64_t k = 0; k < take; ++k) {
                                const int64_t pcell = at + k;
                                if (pcell > 0 && pcell % P64 == 0 && !r.cur.empty()) seal_pages(pcell / P64 - 1);
                                if (pcell % P64 == 0 && !claim_page(pcell / P64)) { ok = false; break; }
                            }
                            if (ok && !push_tables()) { ok = false; std::printf("  ARM %s PF tables: %s\n", host_expert_mode_name(mode), err.c_str()); }
                            if (ok && !hook.bulk_prefill(0, r.toks.data() + at, take, at, ex.stream(), err, 0, bulk_cb, &cb)) {
                                ok = false; std::printf("  ARM %s PF: %s\n", host_expert_mode_name(mode), err.c_str());
                            }
                            if (cb.failed) { ok = false; }
                            at += take; r.pos += take;
                        }
                        if (ok && !r.cur.empty()) seal_pages((int64_t) prompt.size() / P64 - 1);
                        if (ok) ok = push_tables();
                        if (ok) ok = hook.bulk_close(ex.stream(), err);
                        first_tok = cb.last_best;
                    }
                }
                if (!ok) {
                    release_current();
                    hook.unbind_stream(0);
                    hook.bulk_close(ex.stream(), err);
                }
                if (ok && first_tok >= 0) {
                    int32_t tok = first_tok;
                    for (int64_t i = 0; i < n_decode && ok; ++i) {
                        const int64_t pcell = r.pos;
                        if (pcell > 0 && pcell % P64 == 0 && !r.cur.empty()) seal_pages(pcell / P64 - 1);
                        if (pcell % P64 == 0 && !claim_page(pcell / P64)) { ok = false; break; }
                        if (pcell % P64 == 0 && !push_tables()) { ok = false; break; }
                        CompositionHook::WindowRow w;
                        w.stream_id = 0; w.token = tok; w.pos = pcell; w.first = (pcell == 0);
                        std::vector<CompositionHook::WindowRow> wrows{w};
                        StepRow sr; sr.stream_id = 0; sr.tokens = 1; sr.prefix_cells = pcell; sr.decode = true;
                        StepBatch batch; batch.rows = {sr};
                        if (!hook.begin_window(wrows, ex.stream(), err)) { ok = false; break; }
                        WideBatchExecutor::Stats st;
                        if (!ex.run(batch, StreamDeviceTable{}, st, err)) { ok = false; break; }
                        if (!hook.finish_window(wrows, ex.stream(), err)) { ok = false; break; }
                        if (cudaStreamSynchronize(ex.stream()) != cudaSuccess) { ok = false; break; }
                        const float* lg = hook.logits_row(0);
                        if (!lg) { ok = false; break; }
                        std::vector<float> row((size_t) V);
                        cudaMemcpy(row.data(), lg, (size_t) V * 4, cudaMemcpyDeviceToHost);
                        out.logits.insert(out.logits.end(), row.begin(), row.end());
                        int64_t best = 0; float bv = row[0];
                        for (int64_t v = 1; v < V; ++v) if (row[(size_t) v] > bv) { bv = row[(size_t) v]; best = v; }
                        tok = (int32_t) best;
                        out.toks.push_back(tok);
                        ++r.pos;
                    }
                }
                // The arm's own numbers, read while its stack is still open (§400 sampling law:
                // after serving work, strictly before mc.close() below - VmHWM is a process-lifetime
                // latch, so the LIVE fields from the census and the live VmSwap are the instruments).
                out.cen = mc.host_expert_census();
                out.res = hook.residency_stats();
                out.eager = hook.census().eager_fallbacks;
                out.leaks = kv.census().leaks;
                {
                    const ProcessMemMiB pm = process_mem_mib();
                    out.peak_rss_mib = pm.vm_hwm;
                    out.vm_swap_mib = pm.vm_swap;
                }
                out.ok = ok;
                release_current();
                hook.unbind_stream(0);
                ex.close();
            }
        }
        // Teardown, unconditional: close on an object this arm never opened is a no-op (the m2b probe's law).
        hook.close();
        kv.close();
        states.close();
        pool.close();
        mc.close();
        std::printf("  arm %s: pinned_mib=%lld complement_pinned=%d gguf_mode=%d ram_reads=%lld file_reads=%lld "
                    "file_read_mib=%.1f peak_rss_mib=%lld rss_anon_mib=%lld rss_file_mib=%lld "
                    "vm_lck_mib=%lld vm_swap_mib=%lld pages_released_mib=%lld leaks=%lld eager=%lld refusals=%lld\n",
                    host_expert_mode_name(mode), (long long) (out.cen.pinned_bytes >> 20),
                    (int) out.cen.complement_pinned, (int) out.cen.gguf_mode,
                    (long long) out.cen.ram_reads, (long long) out.cen.file_reads,
                    out.cen.file_read_bytes / (1024.0 * 1024.0), (long long) out.peak_rss_mib,
                    (long long) out.cen.rss_anon_mib, (long long) out.cen.rss_file_mib,
                    (long long) out.cen.vm_lck_mib, (long long) out.vm_swap_mib,
                    (long long) out.cen.pages_released_mib,
                    (long long) out.leaks, (long long) out.eager, (long long) out.pool_refusals);
        if (residency)
            std::printf("  arm %s residency: epochs=%lld swaps=%lld verify_checked=%lld verify_bad=%lld "
                        "plan_rejects=%lld async_commits=%lld async_deferred=%lld\n",
                        host_expert_mode_name(mode), (long long) out.res.epochs, (long long) out.res.swaps,
                        (long long) out.res.verify_checked, (long long) out.res.verify_bad,
                        (long long) out.res.plan_rejects, (long long) out.res.async_commits,
                        (long long) out.res.async_deferred);
        return ok;
    };

    // ------------------------------------------------------------------ g3.1: hybrid vs arena, bit-exact
    if (phase == 0 || phase == 1) {
        std::printf("g3.1 hybrid host tier (pin %lld MiB) vs the shipped arena, %lld-token prefill + %lld decode\n",
                    (long long) pin_mib, (long long) prompt_len, (long long) decode_tok);
        ArmResult hyb, arena;
        bool ok = run_arm(ModelCore::HostExpertMode::kHybrid, pin_mib * MiB, false, decode_tok, hyb);
        ok = run_arm(ModelCore::HostExpertMode::kArena, 0, false, decode_tok, arena) && ok;
        clause(ok, "g3.1 an arm did not complete");
        if (ok) {
            int64_t tok_match = 0;
            for (size_t i = 0; i < arena.toks.size() && i < hyb.toks.size(); ++i)
                if (arena.toks[i] == hyb.toks[i]) ++tok_match;
            double max_abs = 0.0;
            int64_t nan = 0;
            for (size_t i = 0; i < arena.logits.size() && i < hyb.logits.size(); ++i) {
                if (std::isnan(hyb.logits[i])) ++nan;
                const double d = (double) hyb.logits[i] - (double) arena.logits[i];
                if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
            }
            std::printf("  hybrid vs arena: tokens %lld/%lld max_abs_diff %.3e nan %lld\n",
                        (long long) tok_match, (long long) arena.toks.size(), max_abs, (long long) nan);
            clause(tok_match == (int64_t) arena.toks.size() && tok_match == decode_tok,
                   "g3.1 hybrid decode tokens differ from the arena reference");
            clause(max_abs == 0.0, "g3.1 hybrid decode logits are not bit-exact (max_abs_diff != 0.000e+00)");
            clause(nan == 0, "g3.1 NaN in the hybrid decode logits");
            clause(hyb.cen.ram_reads > 0, "g3.1 the pinned-hot complement served no blobs (ram_reads==0)");
            clause(hyb.cen.file_reads > 0, "g3.1 the mmap cold tail served no blobs (file_reads==0)");
            clause(hyb.cen.complement_pinned, "g3.1 the hybrid arm carries no pinned complement");
            clause(hyb.cen.pinned_bytes <= 16448ll * MiB, "g3.1 pinned complement exceeds 16,448 MiB");
            // §400 bars: the LIVE fields, sampled while the arm's stack is open.  peak_rss (VmHWM)
            // and rss_file stay disclosed below - the mapped cold tail's pages are kernel-reclaimable
            // page cache, the arena's footprint is not; rss_anon is the number that separates them.
            clause(hyb.cen.rss_anon_mib <= 22000, "g3.1 hybrid rss_anon_mib exceeds 22,000");
            clause(hyb.vm_swap_mib == 0, "g3.1 hybrid vm_swap_mib is not zero");
            clause(hyb.leaks == 0 && arena.leaks == 0, "g3.1 a kv leak");
            clause(hyb.pool_refusals == 0 && arena.pool_refusals == 0, "g3.1 a pool refusal");
            std::printf("  reference: arena arm live rss_anon_mib=%lld peak_rss_mib=%lld (the ~44,000 the bars are written against)\n",
                        (long long) arena.cen.rss_anon_mib, (long long) arena.peak_rss_mib);
            std::printf("  disclosed: hybrid peak_rss_mib=%lld rss_file_mib=%lld vm_lck_mib=%lld\n",
                        (long long) hyb.peak_rss_mib, (long long) hyb.cen.rss_file_mib,
                        (long long) hyb.cen.vm_lck_mib);
        }
    }

    // ------------------------------------------------------------------ g3.2: pure mmap, cold tail only
    if (phase == 0 || phase == 2) {
        std::printf("g3.2 pure mmap (no pinned complement), %lld-token prefill + %lld decode\n",
                    (long long) prompt_len, (long long) decode_tok);
        ArmResult mm;
        bool ok = run_arm(ModelCore::HostExpertMode::kMmap, 0, false, decode_tok, mm);
        clause(ok, "g3.2 the mmap arm did not complete");
        if (ok) {
            clause(mm.cen.pinned_bytes == 0 && !mm.cen.complement_pinned, "g3.2 the mmap arm pinned a complement");
            clause(mm.cen.rss_anon_mib <= 6000, "g3.2 mmap rss_anon_mib exceeds 6,000");
            clause(mm.cen.file_read_bytes > 0, "g3.2 the file tier served no blobs (file_read_bytes==0)");  // §403 re-anchor
            clause(mm.cen.gguf_mode, "g3.2 the pack is not reading the GGUF shards in place");
            clause(mm.leaks == 0, "g3.2 a kv leak");
            clause(mm.pool_refusals == 0, "g3.2 a pool refusal");
        }
    }

    // ------------------------------------------------------------------ g3.3: hybrid + the adaptation law
    if (phase == 0 || phase == 3) {
        std::printf("g3.3 hybrid (pin %lld MiB) + adapt_law cadence 1 + RES_ASYNC, %lld decode windows\n",
                    (long long) pin_mib, (long long) windows);
        ArmResult hyb;
        bool ok = run_arm(ModelCore::HostExpertMode::kHybrid, pin_mib * MiB, true, windows, hyb);
        clause(ok, "g3.3 the hybrid residency arm did not complete");
        if (ok) {
            clause(hyb.res.verify_checked > 0, "g3.3 the integrity sampler never ran (verify_checked==0)");
            clause(hyb.res.verify_bad == 0, "g3.3 a published device slot did not hold its source bytes");
            clause(hyb.res.plan_rejects == 0, "g3.3 the residency planner rejected a swap");
            clause(hyb.leaks == 0, "g3.3 a kv leak");
            clause(hyb.cen.pinned_bytes <= 16448ll * MiB, "g3.3 pinned complement exceeds 16,448 MiB");
            clause(hyb.cen.rss_anon_mib <= 22000, "g3.3 hybrid rss_anon_mib exceeds 22,000");
            clause(hyb.cen.complement_pinned, "g3.3 the hybrid arm carries no pinned complement");
            clause(hyb.pool_refusals == 0, "g3.3 a pool refusal");
        }
    }

    std::printf("M2C HOST TIER PROBE %s (clause failures %lld)\n", fails ? "FAIL" : "PASS", (long long) fails);
    return fails ? 1 : 0;
}

int main(int argc, char** argv) {
    std::string mode = "--unit";
    {   // crash diagnostics: a SIGFPE/SIGSEGV prints the stack instead of vanishing into a core dump
        auto crash = [](int sig) {
#ifdef _WIN32
            // M6-Win (§358): execinfo.h is glibc-only; the exit code stays the diagnostic.
            (void) sig;
#else
            void* bt[64];
            int n = backtrace(bt, 64);
            std::fprintf(stderr, "\n*** signal %d; backtrace:\n", sig);
            backtrace_symbols_fd(bt, n, 2);
            std::fflush(stderr);
#endif
            _exit(139);
        };
        signal(SIGFPE, crash);
        signal(SIGSEGV, crash);
    }
    std::string decode_spec, logits_out;
    int64_t max_new = 8;
    int64_t prefill_chunk = 1;   // --prefill-chunk N: prompt cells per window row (M1b)
    int64_t bulk_rows = 0;       // --bulk-prefill N: prompt cells per fused pass, N_fresh > 256 (M1b, §323)
    bool hits = false;
    // §342 M4-A probe knobs: inert unless --spec-verify-probe / --tap-probe is on the command line.
    int spec_k = 4;
    std::vector<int> spec_plan = {1, 2, 3, 4, 2, 1, 4, 3};
    int spec_score = kScoreC2A;   // §342 M4-A posture (Architect ruling msg_cb6d22d5d465): c2a | c2b4 | c2b8
    std::vector<int> tap_layers = {5, 15, 25, 35, 45};
    // §343 M4-2 probe knobs: inert unless --dflash2-probe is on the command line.
    std::string df2_pack, df2_vocab;
    int64_t df2_gen = 64;
    // §344 M4-3A probe knob: which gate-3 probe to run (inert unless --spec-graph-probe is on the command line).
    int sg_phase = 1;
    int mp_phase = 1;
    int co_phase = 1;   // §347 M3-1 probe knob: inert unless --coalesce-probe is on the command line
    // §366 (350 M5-A) probe knobs: inert unless --m5a-pingpong-probe / --m5a-parity is on the command line.
    std::vector<std::string> m5a_arms;
    int64_t m5a_ctx = 0;        // 0 = the arm's own registered context (8,192 for the 4-stream arms)
    int64_t m5a_warmup = 8;     // the registered law: >= 8 warmup windows before any timed window
    int64_t m5a_timed = 256;    // the registered law: 256 timed steady-state decode windows
    int64_t m5a_bulk = 2048;    // prompt cells per bulk_prefill chunk
    bool m5a_topk = true;       // §366 Gate 4 posture: gpu_topk = true
    bool m5a_shared_streams = false;   // §351: hookB borrows hookA's streams_map (351 Gate 3 core_test arm)
    // §352 M2-A probe knobs: inert unless --m2a-stateio-probe is on the command line.
#ifdef _WIN32
    std::string m2a_park = (std::filesystem::temp_directory_path() / "m2a-probe-park").string();   // M6-Win2 (§443): no /tmp on Windows
#else
    std::string m2a_park = "/tmp/m2a-probe-park";
#endif
    int64_t m2a_bulk = 64;
    // §353 M2-B BasinKV probe (Gate 3) knobs: inert unless --m2b-basinkv-probe is on the command line. The
    // harness pins them so the arms are reproducible; g3.3's ctx is the long stream the 450 MiB bar is about.
    int64_t m2b_bulk = 4096, m2b_ctx = 123008, m2b_hot = 16384, m2b_spill_after = 24576, m2b_host_mib = 2048;
    // §355 M2-C host-tier probe (Gate 3) knobs: inert unless --m2c-host-tier-probe is on the command line.
    // phase 0 runs g3.1+g3.2+g3.3; 1/2/3 run one clause group (the driver arms them separately for logs).
    int m2c_phase = 0;
    int64_t m2c_pin = 16384, m2c_prompt = 2048, m2c_decode = 32, m2c_windows = 64;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gdn-state") {                       // §308: bf16 default, fp32 = the oracle/debug mode
            if (i + 1 >= argc) { std::printf("--gdn-state wants bf16 or fp32\n"); return 2; }
            const std::string v = argv[++i];
            if (v == "bf16") g_gdn_bf16 = true;
            else if (v == "fp32") g_gdn_bf16 = false;
            else { std::printf("--gdn-state wants bf16 or fp32, got %s\n", v.c_str()); return 2; }
        } else if (a == "--pack") {
            if (i + 1 >= argc) { std::printf("--pack wants a pack directory\n"); return 2; }
            g_pack_dir = argv[++i];                     // the slot stride comes from the pack's own manifest
        } else if (a == "--native") {
            if (i + 1 >= argc) { std::printf("--native wants a GGUF shard\n"); return 2; }
            g_native_gguf = argv[++i];
        } else if (a == "--ple") {
            if (i + 1 >= argc) { std::printf("--ple wants a GGUF shard\n"); return 2; }
            g_ple_gguf = argv[++i];
        } else if (a == "--expert-profile") {
            if (i + 1 >= argc) { std::printf("--expert-profile wants a file\n"); return 2; }
            g_expert_profile = argv[++i];
        } else if (a == "--prefill-chunk") {
            if (i + 1 >= argc) { std::printf("--prefill-chunk wants a row count\n"); return 2; }
            prefill_chunk = std::atoll(argv[++i]);
        } else if (a == "--bulk-prefill") {
            if (i + 1 >= argc) { std::printf("--bulk-prefill wants a row count\n"); return 2; }
            bulk_rows = std::atoll(argv[++i]);   // §323 M1b: prompt cells per fused pass (0 = window path)
        } else if (a == "--decode") {
            if (i + 1 >= argc) { std::printf("--decode wants comma-separated token files\n"); return 2; }
            decode_spec = argv[++i];
            mode = "--decode";
        } else if (a == "--spec-verify-probe") {   // §342 M4-A: the lossless spec proofs (inert otherwise)
            if (i + 1 >= argc) { std::printf("--spec-verify-probe wants comma-separated token files\n"); return 2; }
            decode_spec = argv[++i];
            mode = "--spec-verify-probe";
        } else if (a == "--tap-probe") {           // §342 M4-A: the c4 tap comparison
            if (i + 1 >= argc) { std::printf("--tap-probe wants comma-separated token files\n"); return 2; }
            decode_spec = argv[++i];
            mode = "--tap-probe";
        } else if (a == "--dflash2-probe") {       // §343 M4-2: the DFlash2 draft probe (d1/d2/d3)
            if (i + 1 >= argc) { std::printf("--dflash2-probe wants comma-separated token files\n"); return 2; }
            decode_spec = argv[++i];
            mode = "--dflash2-probe";
        } else if (a == "--spec-k") {
            if (i + 1 >= argc) { std::printf("--spec-k wants a run length\n"); return 2; }
            spec_k = std::atoi(argv[++i]);
        } else if (a == "--spec-plan") {
            if (i + 1 >= argc) { std::printf("--spec-plan wants 1,2,...\n"); return 2; }
            spec_plan = split_ints(argv[++i]);
        } else if (a == "--spec-score") {   // §342 M4-A: which clause set binds (default c2a, the fp32 law)
            if (i + 1 >= argc) { std::printf("--spec-score wants c2a, c2b4 or c2b8\n"); return 2; }
            const std::string v = argv[++i];
            if (v == "c2a") spec_score = kScoreC2A;
            else if (v == "c2b4") spec_score = kScoreC2B4;
            else if (v == "c2b8") spec_score = kScoreC2B8;
            else { std::printf("--spec-score wants c2a, c2b4 or c2b8, got %s\n", v.c_str()); return 2; }
        } else if (a == "--tap-layers") {
            if (i + 1 >= argc) { std::printf("--tap-layers wants 5,15,...\n"); return 2; }
            tap_layers = split_ints(argv[++i]);
        } else if (a == "--max-new") {
            if (i + 1 >= argc) { std::printf("--max-new wants a count\n"); return 2; }
            max_new = std::atoll(argv[++i]);
        } else if (a == "--logits-out") {
            if (i + 1 >= argc) { std::printf("--logits-out wants a path\n"); return 2; }
            logits_out = argv[++i];
        } else if (a == "--hits") {
            hits = true;                                // GPU-resident expert hits (the speed arm)
        } else if (a == "--dflash2-pack") {
            if (i + 1 >= argc) { std::printf("--dflash2-pack wants a path\n"); return 2; }
            df2_pack = argv[++i];
        } else if (a == "--dflash2-vocab") {
            if (i + 1 >= argc) { std::printf("--dflash2-vocab wants a path\n"); return 2; }
            df2_vocab = argv[++i];
        } else if (a == "--dflash2-gen") {
            if (i + 1 >= argc) { std::printf("--dflash2-gen wants a count\n"); return 2; }
            df2_gen = std::atoll(argv[++i]);
        } else if (a == "--spec-graph-probe") {   // §344 M4-3A: the spec-graph proofs (sg1/sg2/sg3)
            if (i + 1 >= argc) { std::printf("--spec-graph-probe wants comma-separated token files\n"); return 2; }
            decode_spec = argv[++i];
            mode = "--spec-graph-probe";
        } else if (a == "--specpilot-probe") {    // §345 M4-3B: the SpecPilot proofs (mp1/mp2/mp3)
            if (i + 1 >= argc) { std::printf("--specpilot-probe wants comma-separated token files\n"); return 2; }
            decode_spec = argv[++i];
            mode = "--specpilot-probe";
        } else if (a == "--coalesce-probe") {     // §347 M3-1: the coalesce proofs (co1/co2)
            if (i + 1 >= argc) { std::printf("--coalesce-probe wants comma-separated token files\n"); return 2; }
            decode_spec = argv[++i];
            mode = "--coalesce-probe";
        } else if (a == "--m3-admit-probe") {     // §348 M3-2: the graph8 proof (T=5..8 capture/replay)
            if (i + 1 >= argc) { std::printf("--m3-admit-probe wants a token file\n"); return 2; }
            decode_spec = argv[++i];
            mode = "--m3-admit-probe";
        } else if (a == "--m5a-pingpong-probe") { // §366 350 M5-A: the 2-lane ping-pong arms (one arm per process)
            if (i + 1 >= argc) { std::printf("--m5a-pingpong-probe wants comma-separated token files\n"); return 2; }
            decode_spec = argv[++i];
            mode = "--m5a-pingpong-probe";
        } else if (a == "--m5a-parity") {         // §366 Gate 2: s2x2 vs pp2x2 vs u4 in ONE process
            if (i + 1 >= argc) { std::printf("--m5a-parity wants comma-separated token files\n"); return 2; }
            decode_spec = argv[++i];
            mode = "--m5a-parity";
        } else if (a == "--co") {                 // which M3-1 probe: 1 or 2
            if (i + 1 >= argc) { std::printf("--co wants 1 or 2\n"); return 2; }
            co_phase = std::atoi(argv[++i]);
            if (co_phase != 1 && co_phase != 2) { std::printf("--co wants 1 or 2\n"); return 2; }
        } else if (a == "--mp") {                  // which M4-3B probe: 1, 2 or 3
            if (i + 1 >= argc) { std::printf("--mp wants 1, 2 or 3\n"); return 2; }
            mp_phase = std::atoi(argv[i + 1]);
            if (mp_phase < 1 || mp_phase > 3) { std::printf("--mp wants 1, 2 or 3\n"); return 2; }
            i += 1;
        } else if (a == "--sg") {                 // which gate-3 probe: 1, 2 or 3
            if (i + 1 >= argc) { std::printf("--sg wants 1, 2 or 3\n"); return 2; }
            sg_phase = std::atoi(argv[++i]);
        } else if (a == "--m5a-arm") {            // §366: u4 | s2x2 | pp2x2 | u8 | pp2x4 (repeatable)
            if (i + 1 >= argc) { std::printf("--m5a-arm wants u4|s2x2|pp2x2|u8|pp2x4\n"); return 2; }
            m5a_arms.push_back(argv[++i]);
        } else if (a == "--m5a-ctx") {
            if (i + 1 >= argc) { std::printf("--m5a-ctx wants a cell count\n"); return 2; }
            m5a_ctx = std::atoll(argv[++i]);
        } else if (a == "--m5a-warmup") {
            if (i + 1 >= argc) { std::printf("--m5a-warmup wants a window count\n"); return 2; }
            m5a_warmup = std::atoll(argv[++i]);
        } else if (a == "--m5a-timed") {
            if (i + 1 >= argc) { std::printf("--m5a-timed wants a window count\n"); return 2; }
            m5a_timed = std::atoll(argv[++i]);
        } else if (a == "--m5a-bulk") {
            if (i + 1 >= argc) { std::printf("--m5a-bulk wants a row count\n"); return 2; }
            m5a_bulk = std::atoll(argv[++i]);
        } else if (a == "--m5a-gpu-topk") {       // §366 Gate 4 runs gpu_topk = true; =0 restores the CPU row
            if (i + 1 >= argc) { std::printf("--m5a-gpu-topk wants 0 or 1\n"); return 2; }
            m5a_topk = std::atoi(argv[++i]) != 0;
        } else if (a == "--m5a-shared-streams") { // §351: the streams borrow posture (default off = §366)
            m5a_shared_streams = true;
        } else if (a == "--m2a-stateio-probe") { // §352 M2-A: the state-io Gate 3 proofs (g3.1-g3.4)
            mode = "--m2a-stateio-probe";
        } else if (a == "--m2a-park") {
            if (i + 1 >= argc) { std::printf("--m2a-park wants a directory\n"); return 2; }
            m2a_park = argv[++i];
        } else if (a == "--m2a-bulk") {
            if (i + 1 >= argc) { std::printf("--m2a-bulk wants a row count\n"); return 2; }
            m2a_bulk = std::atoll(argv[++i]);
        } else if (a == "--m2b-basinkv-probe") {   // §353 M2-B: the BasinKV Gate 3 proofs (g3.1-g3.3)
            mode = "--m2b-basinkv-probe";
        } else if (a == "--m2b-bulk") {
            if (i + 1 >= argc) { std::printf("--m2b-bulk wants a row count\n"); return 2; }
            m2b_bulk = std::atoll(argv[++i]);
        } else if (a == "--m2b-ctx") {
            if (i + 1 >= argc) { std::printf("--m2b-ctx wants a token count\n"); return 2; }
            m2b_ctx = std::atoll(argv[++i]);
        } else if (a == "--m2b-hot") {
            if (i + 1 >= argc) { std::printf("--m2b-hot wants a token count\n"); return 2; }
            m2b_hot = std::atoll(argv[++i]);
        } else if (a == "--m2b-spill-after") {
            if (i + 1 >= argc) { std::printf("--m2b-spill-after wants a token count\n"); return 2; }
            m2b_spill_after = std::atoll(argv[++i]);
        } else if (a == "--m2b-host-mib") {
            if (i + 1 >= argc) { std::printf("--m2b-host-mib wants a MiB count\n"); return 2; }
            m2b_host_mib = std::atoll(argv[++i]);
        } else if (a == "--m2c-host-tier-probe") {  // §355 M2-C: the host expert tier proofs (g3.1-g3.3)
            mode = "--m2c-host-tier-probe";
        } else if (a == "--m2c-phase") {
            if (i + 1 >= argc) { std::printf("--m2c-phase wants 0, 1, 2 or 3\n"); return 2; }
            m2c_phase = std::atoi(argv[++i]);
            if (m2c_phase < 0 || m2c_phase > 3) { std::printf("--m2c-phase wants 0, 1, 2 or 3\n"); return 2; }
        } else if (a == "--m2c-pin-mib") {
            if (i + 1 >= argc) { std::printf("--m2c-pin-mib wants a MiB count\n"); return 2; }
            m2c_pin = std::atoll(argv[++i]);
        } else if (a == "--m2c-prompt") {
            if (i + 1 >= argc) { std::printf("--m2c-prompt wants a token count\n"); return 2; }
            m2c_prompt = std::atoll(argv[++i]);
        } else if (a == "--m2c-decode") {
            if (i + 1 >= argc) { std::printf("--m2c-decode wants a token count\n"); return 2; }
            m2c_decode = std::atoll(argv[++i]);
        } else if (a == "--m2c-windows") {
            if (i + 1 >= argc) { std::printf("--m2c-windows wants a window count\n"); return 2; }
            m2c_windows = std::atoll(argv[++i]);
        } else {
            mode = a;
        }
    }
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("no CUDA device\n"); return 77; }
    std::printf("gdn-state=%s\n", g_gdn_bf16 ? "bf16" : "fp32");
    if (mode == "--unit") return unit_tests();
    if (mode == "--gate1") return gate1();
    if (mode == "--gate2") return gate2();
    if (mode == "--gate4") return gate4();
    if (mode == "--model-gates") return gate_model();
    if (mode == "--decode") return decode_mode(decode_spec, max_new, logits_out, hits, prefill_chunk, bulk_rows);
    if (mode == "--spec-verify-probe") return spec_probe_mode(decode_spec, max_new, spec_k, spec_plan, hits, spec_score);
    if (mode == "--tap-probe") return tap_probe_mode(decode_spec, max_new, tap_layers, hits);
    if (mode == "--dflash2-probe")
        return dflash2_probe_mode(decode_spec, df2_gen, df2_pack, df2_vocab, spec_k, hits);
    if (mode == "--spec-graph-probe")
        return spec_graph_probe_mode(decode_spec, df2_gen, df2_pack, df2_vocab, spec_k, sg_phase, hits);
    if (mode == "--specpilot-probe")
        return specpilot_probe_mode(decode_spec, df2_gen, df2_pack, df2_vocab, spec_k, mp_phase, hits);
    if (mode == "--coalesce-probe") return coalesce_probe_mode(decode_spec, co_phase, hits);
    if (mode == "--m3-admit-probe") return m3_admit_probe_mode(decode_spec, max_new, hits, prefill_chunk);
    if (mode == "--m5a-pingpong-probe") {
        if (m5a_arms.empty()) m5a_arms.push_back("u4");
        return m5a_probe_mode(decode_spec, m5a_arms, m5a_ctx, m5a_warmup, m5a_timed, m5a_bulk, hits,
                              m5a_topk, false, m5a_shared_streams);
    }
    if (mode == "--m2a-stateio-probe") return m2a_stateio_probe_mode(m2a_park, m2a_bulk, hits);
    if (mode == "--m2b-basinkv-probe")
        return m2b_basinkv_probe_mode(m2b_bulk, m2b_ctx, m2b_hot, m2b_spill_after, m2b_host_mib, hits);
    if (mode == "--m2c-host-tier-probe")
        return m2c_host_tier_probe_mode(m2c_phase, m2c_pin, m2c_prompt, m2c_decode, m2c_windows);
    if (mode == "--m5a-parity") {
        // §366 Gate 2: the two 2xT=2 postures side by side in ONE process, so "identical initial states" is
        // the same prompts, the same static tier and the same prefill, and the third arm (unified T=4) is the
        // report-only nt=2-vs-nt=4 diagnostic.  4 streams x 64 steps = the registered 256 tokens.
        if (m5a_ctx == 0) m5a_ctx = 4096;
        if (m5a_timed == 256) m5a_timed = 64;
        return m5a_probe_mode(decode_spec, {"s2x2", "pp2x2", "u4"}, m5a_ctx, m5a_warmup, m5a_timed, m5a_bulk,
                              hits, m5a_topk, true, m5a_shared_streams);
    }
    std::printf("usage: hydragen_v2_core_test [--gdn-state bf16|fp32] [--pack DIR] [--native GGUF] [--ple GGUF] "
                "[--expert-profile FILE] --unit | --gate1 | --gate2 | --gate4 | --model-gates | "
                "--decode FILES [--max-new N] [--logits-out PATH] [--hits] [--prefill-chunk N] [--bulk-prefill N] | "
                "--spec-verify-probe FILES [--spec-k K] [--spec-plan 1,2,...] "
                "[--spec-score c2a|c2b4|c2b8] | --tap-probe FILES "
                "[--tap-layers 5,15,...] | --m5a-pingpong-probe FILES [--m5a-arm u4|s2x2|pp2x2|u8|pp2x4] "
                "[--m5a-ctx N] [--m5a-warmup N] [--m5a-timed N] [--m5a-bulk N] [--m5a-gpu-topk 0|1] | "
                "--m5a-parity FILES [--m5a-ctx 4096] [--m5a-timed 64] | "
                "--m2a-stateio-probe [--m2a-park DIR] [--m2a-bulk N] | "
                "--m2b-basinkv-probe [--m2b-bulk N] [--m2b-ctx N] [--m2b-hot N] "
                "[--m2b-spill-after N] [--m2b-host-mib N] | "
                "--m2c-host-tier-probe [--m2c-phase 0|1|2|3] [--m2c-pin-mib N] [--m2c-prompt N] "
                "[--m2c-decode N] [--m2c-windows N]\n");
    return 2;
}

