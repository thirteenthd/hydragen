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
#include "hydragen/step_executor.hpp"
#include "hydragen/vram_pool.hpp"

#include "strata/core/geometry.hpp"

#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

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

const int64_t MiB = 1024 * 1024;

/// §308: the GDN recurrent state is BF16 by default; --gdn-state fp32 selects the oracle/debug mode.  Every gate
/// runs in the selected mode, and the unit suite checks both.
bool g_gdn_bf16 = true;

/// The pack whose manifest prices an expert slot (the stride figure the slot census divides by).
std::string g_pack_dir = "/home/thirteenthd/.models_backup/Strata-data/packs/iq3_xxs";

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

int unit_tests() {
    std::printf("== hydragen_v2_core unit ==\n");
    test_geometry();
    test_pool();
    test_range_map();
    test_pages_and_radix();
    test_state_pool_and_gate();
    test_step_laws();
    sync_check("the end of the unit suite");
    std::printf("== unit: %s (%d failures) ==\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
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

    const int64_t kStreamTokens = 23500, kShared = 16700, kStreams = 4;
    const std::vector<int32_t> shared = make_tokens(kShared, 0xC0FFEEull);
    int64_t pages_hit = 0, pages_new = 0, admitted = 0;
    std::vector<std::vector<PageId>> held((size_t) kStreams);
    std::vector<uint64_t> scratch_keys;
    std::vector<StreamStatePool::Handle> handles;
    for (int64_t s = 0; s < kStreams; ++s) {
        std::vector<int32_t> toks = shared;
        const std::vector<int32_t> tail = make_tokens(kStreamTokens - kShared, 0xBEEFull + (uint64_t) s * 7919ull);
        toks.insert(toks.end(), tail.begin(), tail.end());
        AdmissionDecision d = gate.check(kv, states, pool, geo, kStreamTokens);
        if (!d.admit) { std::printf("stream %lld refused: %s\n", (long long) s, d.describe().c_str()); continue; }
        ++admitted;
        auto r = idx.attach_prefix(kv, toks, kStreamTokens, held[(size_t) s], scratch_keys);
        pages_hit += r.pages_hit;
        pages_new += r.pages_new;
        handles.push_back(states.acquire(s));
        CHECK(handles.back().gdn_state != nullptr, "stream %lld state", (long long) s);
    }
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

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "--unit";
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
    std::printf("usage: hydragen_v2_core_test [--gdn-state bf16|fp32] [--pack DIR] --unit | --gate1 | --gate2 | --gate4\n");
    return 2;
}
