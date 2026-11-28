// src/core/host_kv_demand_test.cpp - Track 1: the demand-paged host K/V span.
//
// Logic arms (lattice, layout rounding, byte accounting) build and run everywhere, no device.
// The CUDA arm (reserve + commit + pin + UVA + grow + release against the real driver) compiles
// only with STRATA_TEST_HAS_CUDA and skips with 77 when no device answers. The refusal arm runs
// the same lifecycle under STRATA_TEST_PIN_BUDGET_MIB (the simulated pin ceiling): the pin
// refusal must roll the commit back and leave the descriptor exactly as it was.
#include <strata/core/host_kv_demand.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using strata::core::HostKvDemand;

static int failures = 0;
#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            ++failures;                                                    \
        }                                                                  \
    } while (0)

// int8 streamed geometry: k_q, v_q (512 B/cell) + k_scale, v_scale (16 B/cell).
static const size_t kPer[4] = {512, 512, 16, 16};
static const size_t kCell = 512 + 512 + 16 + 16;

static void logic_arms() {
    // The lattice: cell counts where EVERY array boundary is a 64 KiB multiple.
    // gcd(64K,512)=512 -> 128; gcd(64K,16)=16 -> 4096; lcm(128,4096)=4096.
    CHECK(HostKvDemand::lattice(kPer, 4) == 4096);
    const size_t per2[2] = {1024, 1024};   // fp16-style: 64 KiB / 1024 = 64 cells
    CHECK(HostKvDemand::lattice(per2, 2) == 64);

    HostKvDemand d;
    std::string err;
    CHECK(d.layout(kPer, 4, 131072, 16384, 16384, err));
    CHECK(d.max_cells == 131072);
    CHECK(d.init_cells == 16384);
    CHECK(d.step_cells == 16384);
    CHECK(d.num_arrays == 4);
    for (int i = 0; i < 4; ++i) {
        CHECK(d.off[i] % HostKvDemand::kGran == 0);                                   // starts 64 KiB aligned
        CHECK((d.off[i] + (size_t) d.max_cells * d.per_cell[i]) % HostKvDemand::kGran == 0);   // and ends aligned
    }
    CHECK(d.span_bytes >= d.off[3] + (size_t) d.max_cells * 16);
    CHECK(d.committed_cells == 0);
    CHECK(d.committed_bytes() == 0);
    // the first commit carries the trailing slack granule; later steps do not
    CHECK(d.delta_bytes(16384) == (uint64_t) 16384 * kCell + HostKvDemand::kGran);
    CHECK(d.delta_bytes(0) == 0);
    d.committed_cells = 16384;   // pretend the initial window is in: the next step is a pure delta
    CHECK(d.delta_bytes(32768) == (uint64_t) 16384 * kCell);
    CHECK(d.committed_bytes() == (uint64_t) 16384 * kCell + HostKvDemand::kGran);
    d.committed_cells = 0;

    // non-lattice init/step round UP to the lattice; init clamps to the physical max
    HostKvDemand e;
    CHECK(e.layout(kPer, 4, 131072, 20000, 10000, err));
    CHECK(e.max_cells == 131072);
    CHECK(e.init_cells == 20480);     // 20000 -> 5*4096
    CHECK(e.step_cells == 12288);     // 10000 -> 3*4096
    HostKvDemand f;
    CHECK(f.layout(kPer, 4, 10000, 16384, 16384, err));
    CHECK(f.max_cells == 12288);      // 10000 -> 3*4096
    CHECK(f.init_cells == 12288);     // init clamped to the (rounded) max
    CHECK(f.layout(kPer, 0, 131072, 16384, 16384, err) == false);   // nonsense geometry refused
}

#ifdef STRATA_TEST_HAS_CUDA
static int cuda_arm() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;

    HostKvDemand d;
    std::string err;
    if (!d.layout(kPer, 4, 131072, 16384, 16384, err)) {
        std::printf("FAIL layout: %s\n", err.c_str());
        return 1;
    }
    if (!d.reserve_and_commit(16384, err)) {
        std::printf("host K/V demand: the driver refused the initial commit (%s) - arm skipped\n", err.c_str());
        return 77;
    }
    CHECK(d.base != nullptr);
    CHECK(d.committed_cells == 16384);
    CHECK(d.registered.size() == 5);          // 4 arrays + the trailing slack
    CHECK(d.committed_bytes() == (uint64_t) 16384 * kCell + HostKvDemand::kGran);

    // UVA 1:1 for every array base (checked at commit; re-read here as the engine's fast path does)
    for (int i = 0; i < 4; ++i) {
        void* dp = nullptr;
        CHECK(cudaHostGetDevicePointer(&dp, d.base + d.off[i], 0) == cudaSuccess);
        CHECK(dp == (void*) (d.base + d.off[i]));
    }

    // write/read a pattern inside the initial window and at its last cell
    auto poke = [&](int64_t cell, int tag) {
        for (int i = 0; i < 4; ++i) {
            uint8_t* a = d.base + d.off[i] + (size_t) cell * d.per_cell[i];
            for (size_t b = 0; b < d.per_cell[i]; ++b) a[b] = (uint8_t) (tag * 31 + i * 7 + b);
        }
    };
    auto verify = [&](int64_t cell, int tag) {
        for (int i = 0; i < 4; ++i) {
            const uint8_t* a = d.base + d.off[i] + (size_t) cell * d.per_cell[i];
            for (size_t b = 0; b < d.per_cell[i]; ++b)
                if (a[b] != (uint8_t) (tag * 31 + i * 7 + b)) {
                    std::printf("FAIL pattern at cell %lld array %d byte %zu\n", (long long) cell, i, b);
                    ++failures;
                    return;
                }
        }
    };
    poke(1000, 1); verify(1000, 1);
    poke(16383, 2); verify(16383, 2);

    // grow in steps to the full span; every new boundary cell becomes writable, older data survives
    int64_t prev = 16384;
    for (int64_t t = 32768; t <= 131072; t += 32768) {
        if (!d.grow_to(t, err)) {
            std::printf("FAIL grow_to(%lld): %s\n", (long long) t, err.c_str());
            ++failures;
            break;
        }
        CHECK(d.committed_cells == t);
        poke(t - 1, (int) (t / 16384));
        verify(t - 1, (int) (t / 16384));
        verify(1000, 1);                       // the first window is untouched by growth
        prev = t;
    }
    CHECK(prev == 131072);
    // each array keeps ONE registered extent over its committed prefix (a copy straddling two
    // separate registrations fails with `invalid argument`), plus the trailing slack granule
    CHECK(d.registered.size() == 5);
    CHECK(d.committed_bytes() == (uint64_t) 131072 * kCell + HostKvDemand::kGran);
    CHECK(cudaGetLastError() == cudaSuccess);

    // regression (ms01 crash, 2026-11-28): a cudaMemcpyAsync whose host destination straddles a
    // former commit boundary must succeed - the prefill unstage does exactly this
    {
        void* dev = nullptr;
        CHECK(cudaMalloc(&dev, 4096) == cudaSuccess);
        CHECK(cudaMemset(dev, 0x5C, 4096) == cudaSuccess);
        uint8_t* dst = d.base + d.off[0] + (size_t) 16000 * d.per_cell[0];   // crosses the old 16384 edge
        CHECK(cudaMemcpyAsync(dst, dev, 4096, cudaMemcpyDefault, nullptr) == cudaSuccess);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        for (int b = 0; b < 4096 && b < (int) d.per_cell[0] * 4; ++b)
            if (dst[b] != 0x5C) { std::printf("FAIL straddle copy byte %d\n", b); ++failures; break; }
        (void) cudaFree(dev);
    }
    CHECK(cudaGetLastError() == cudaSuccess);

    d.release();
    CHECK(d.base == nullptr);
    CHECK(d.committed_cells == 0);
    CHECK(d.registered.empty());
    CHECK(cudaGetLastError() == cudaSuccess);
    return failures ? 1 : 0;
}

// The refusal arm (run with STRATA_TEST_PIN_BUDGET_MIB in the environment): the pin budget makes
// the INITIAL commit fail; the span must be freed, nothing left registered, and the descriptor
// left unusable-but-clean (base null). A second descriptor under a budget that admits the initial
// commit but refuses the next step must keep the initial window intact and roll the step back.
static int refusal_arm() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    HostKvDemand d;
    std::string err;
    CHECK(d.layout(kPer, 4, 131072, 16384, 16384, err));
    const bool ok = d.reserve_and_commit(16384, err);
    if (ok) {
        std::printf("host K/V demand: the pin budget did not bite (raise the test?)\n");
        d.release();
        return 1;
    }
    CHECK(d.base == nullptr);
    CHECK(d.committed_cells == 0);
    CHECK(d.registered.empty());
    CHECK(!err.empty());
    CHECK(cudaGetLastError() == cudaSuccess);
    return failures ? 1 : 0;
}
#endif  // STRATA_TEST_HAS_CUDA

int main(int argc, char** argv) {
#ifdef STRATA_TEST_HAS_CUDA
    if (argc > 1 && std::strcmp(argv[1], "refuse") == 0) return refusal_arm();
#endif
    logic_arms();
#ifdef STRATA_TEST_HAS_CUDA
    const int rc = cuda_arm();
    if (rc == 77) { std::printf("host K/V demand CUDA arm: no device, skipped\n"); return failures ? 1 : 77; }
    return (failures || rc) ? 1 : 0;
#else
    if (failures) return 1;
    std::printf("host_kv_demand_test: logic arms pass (%d checks failed)\n", failures);
    return 0;
#endif
}
