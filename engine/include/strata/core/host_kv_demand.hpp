// include/strata/core/host_kv_demand.hpp - Track 1: the demand-paged host K/V span.
//
// The streamed session's authoritative K/V copy (st.host.*) was one pinned allocation of the FULL
// context: 1.55 GiB per session at 131K cells on ms01, paid at boot for every slot whether the
// conversation ever reached 2K tokens or not. This span reserves the full virtual extent once,
// commits and pins only the first `init_cells` (16K = ~0.19 GiB), and grows in `step_cells` steps
// on demand. The array base pointers are carved once and NEVER MOVE, so every CUDA graph that
// captured them stays valid across growth - the growth only fills in page tables behind the
// pointers the graph already holds.
//
// Proven on ms01 (CUDA 13.1, RTX 3080 Ti, 2026-11-28) before this shipped: mmap(PROT_NONE) +
// per-chunk mprotect + sub-range cudaHostRegister keeps UVA 1:1 (cudaHostGetDevicePointer returns
// the CPU address), and ONE pre-captured graph reading a device-resident cell index writes and
// reads back bit-exactly at cells 20000/65000/130000/131071 after those chunks were committed
// post-capture, with zero re-capture; 384 concurrent registrations and a clean unpin all returned
// cudaSuccess. Windows WDDM (RTX 3090): VirtualAlloc+cudaHostRegister gives the chunk a DIFFERENT
// device alias (d != h), which breaks the engine's host-side use of the carved pointers - so the
// first chunk's UVA check below is the gate, and a failure falls back to the static kv_host_alloc
// path (whose cudaHostAlloc memory stays 1:1 on Windows, verified the same day).
//
// Commit boundaries live on a lattice: cell counts C where every array's boundary
// off[a] + C*per_cell[a] is a 64 KiB multiple (Windows' MEM_COMMIT granularity and Linux's huge
// page size), so every chunk is legal for mprotect/VirtualAlloc and 64 KiB aligned for the pin.
//
// Header-only like the other park/pool policies: the test TU links CUDA stubs and counts the calls.
#pragma once

#include <strata/core/pin_budget.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::core {

struct HostKvDemand {
    static constexpr size_t kGran = 65536;   // 64 KiB

    int num_arrays = 0;
    size_t off[4] = {0, 0, 0, 0};          ///< array offset in the span, 64 KiB aligned
    size_t per_cell[4] = {0, 0, 0, 0};     ///< bytes per cell of each array
    int64_t max_cells = 0;                 ///< physical cells covered (max_cells rounded to the lattice)
    int64_t init_cells = 0;                ///< the initial window, lattice-aligned and clamped (layout())
    int64_t step_cells = 0;                ///< growth increment, a lattice multiple
    int64_t committed_cells = 0;           ///< cells committed AND pinned so far
    size_t slack_bytes = 0;                ///< the trailing +4*256 scratch, committed with the first chunk
    uint8_t* base = nullptr;               ///< span base; == device base (UVA 1:1 verified at commit)
    size_t span_bytes = 0;
    std::vector<std::pair<uint8_t*, size_t>> registered;   ///< exact extents handed to pin_register

    /// The lattice of legal commit boundaries, in cells: lcm over arrays of kGran/gcd(kGran, per_cell).
    static int64_t lattice(const size_t* per, int n) {
        int64_t l = 1;
        for (int i = 0; i < n; ++i) {
            const int64_t g = (int64_t) std::gcd(kGran, per[i]);
            l = std::lcm(l, kGran / g);
        }
        return l;
    }

    /// Fix the layout. `step`/`init` are the requested cells; both are rounded UP to the lattice
    /// (`init` also clamped to the physical max). Returns false on nonsense geometry.
    bool layout(const size_t* per, int n, int64_t max_cells, int64_t init, int64_t step, std::string& err) {
        if (n < 1 || n > 4 || max_cells <= 0) { err = "host K/V demand: bad geometry"; return false; }
        num_arrays = n;
        for (int i = 0; i < n; ++i) {
            if (per[i] == 0) { err = "host K/V demand: zero-size array"; return false; }
            per_cell[i] = per[i];
        }
        const int64_t L = lattice(per_cell, num_arrays);
        step_cells = std::max<int64_t>(L, (step / L + (step % L ? 1 : 0)) * L);
        max_cells = (max_cells / L + (max_cells % L ? 1 : 0)) * L;   // the physical span covers whole lattice blocks
        this->max_cells = max_cells;
        init_cells = std::min(max_cells, std::max<int64_t>(L, (init / L + (init % L ? 1 : 0)) * L));
        size_t at = 0;
        for (int i = 0; i < num_arrays; ++i) {
            off[i] = (at + kGran - 1) / kGran * kGran;
            at = off[i] + (size_t) max_cells * per_cell[i];
        }
        span_bytes = (at + kGran - 1) / kGran * kGran + kGran;   // one trailing granule: the slack, kept committed+pinned
        slack_bytes = kGran;
        return true;
    }

    size_t committed_bytes() const {
        size_t b = committed_cells > 0 ? slack_bytes : 0;
        for (int i = 0; i < num_arrays; ++i) b += (size_t) committed_cells * per_cell[i];
        return b;
    }
    /// Bytes the step from `committed_cells` to `target_cells` adds (pin + commit cost of one growth).
    uint64_t delta_bytes(int64_t target_cells) const {
        if (target_cells <= committed_cells) return 0;
        uint64_t b = committed_cells > 0 ? 0 : slack_bytes;   // slack rides the first commit
        for (int i = 0; i < num_arrays; ++i)
            b += (uint64_t) (target_cells - committed_cells) * per_cell[i];
        return b;
    }

    /// Commit + pin cells [from, to) of every array. Each array keeps ONE registered extent covering
    /// its whole committed prefix [0, to): a cudaMemcpyAsync whose destination straddles two separate
    /// cudaHostRegister extents fails with `invalid argument` (measured on ms01, CUDA 13.1), so the
    /// old prefix is unregistered and the longer prefix re-registered as one extent on every growth.
    /// On the first failure everything this call changed is rolled back and false is returned.
    bool commit_cells(int64_t from, int64_t to, std::string& err) {
        // 1) commit the new pages of every array
        int i = 0;
        for (; i < num_arrays; ++i) {
            const size_t o = off[i] + (size_t) from * per_cell[i];
            const size_t len = (size_t) (to - from) * per_cell[i];
#ifdef _WIN32
            if (VirtualAlloc(base + o, len, MEM_COMMIT, PAGE_READWRITE) == nullptr) {
                err = "host K/V demand: VirtualAlloc MEM_COMMIT failed";
                uncommit_pages(from, to, i);
                return false;
            }
#else
            if (mprotect(base + o, len, PROT_READ | PROT_WRITE) != 0) {
                err = "host K/V demand: mprotect RW failed";
                uncommit_pages(from, to, i);
                return false;
            }
#endif
        }
        // 2) re-register each array's committed prefix as a single extent
        if (registered.size() < (size_t) num_arrays)
            registered.resize((size_t) num_arrays);   // initial commit creates the slots; growth keeps the slack row
        for (int a = 0; a < num_arrays; ++a) {
            if (from > 0) (void) pin_unregister(base + off[a]);   // the old prefix extent
            const size_t len = (size_t) to * per_cell[a];
            const cudaError_t e = pin_register(base + off[a], len,
                                               cudaHostRegisterPortable | cudaHostRegisterMapped);
            void* d = nullptr;
            if (e == cudaSuccess)
                (void) cudaHostGetDevicePointer(&d, base + off[a], 0);
            if (e != cudaSuccess || d != (void*) (base + off[a])) {
                err = e != cudaSuccess
                          ? std::string("host K/V demand: cudaHostRegister refused: ") + cudaGetErrorString(e)
                          : "host K/V demand: UVA 1:1 not held for registered chunks (WDDM alias)";
                // roll every array back to the old prefix registration
                for (int b = 0; b <= a; ++b) {   // arrays past `a` were never touched: their old extent stands
                    if (b < a || (b == a && e == cudaSuccess))
                        (void) pin_unregister(base + off[b]);   // only if the new prefix actually went in
                    if (from > 0)
                        (void) pin_register(base + off[b], (size_t) from * per_cell[b],
                                            cudaHostRegisterPortable | cudaHostRegisterMapped);
                    registered[b] = {base + off[b], (size_t) from * per_cell[b]};
                }
                if (from == 0) registered.clear();
                uncommit_pages(from, to, num_arrays);
                (void) cudaGetLastError();   // a refused pin must not leave a sticky error for later calls
                return false;
            }
            registered[a] = {base + off[a], len};
        }
        committed_cells = to;
        return true;
    }

    /// Reserve the span and commit the initial window. The span is left reserved-but-empty on
    /// failure ONLY when the caller frees it (release()); commit_cells rolls back its own chunks.
    bool reserve_and_commit(int64_t init_cells, std::string& err) {
#ifdef _WIN32
        base = (uint8_t*) VirtualAlloc(nullptr, span_bytes, MEM_RESERVE, PAGE_NOACCESS);
#else
        base = (uint8_t*) mmap(nullptr, span_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) base = nullptr;
#endif
        if (base == nullptr) { err = "host K/V demand: VA reservation failed"; return false; }
        if (!commit_cells(0, init_cells, err)) {
#ifdef _WIN32
            VirtualFree(base, 0, MEM_RELEASE);
#else
            munmap(base, span_bytes);
#endif
            base = nullptr;
            return false;
        }
        // the trailing slack granule: the streamed kernels may read a little past the last array
        // (the static layout's +4*256 rode inside the pinned block), so it is committed AND pinned
        const size_t slack_off = span_bytes - kGran;
#ifdef _WIN32
        const bool ok = VirtualAlloc(base + slack_off, kGran, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#else
        const bool ok = mprotect(base + slack_off, kGran, PROT_READ | PROT_WRITE) == 0;
#endif
        bool ok2 = false;
        if (ok && pin_register(base + slack_off, kGran,
                               cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess) {
            void* d = nullptr;
            ok2 = cudaHostGetDevicePointer(&d, base + slack_off, 0) == cudaSuccess && d == (void*) (base + slack_off);
            if (ok2) registered.emplace_back(base + slack_off, kGran);
            else (void) pin_unregister(base + slack_off);
        } else ok2 = false;
        if (!ok || !ok2) {
            (void) cudaGetLastError();   // a refused slack pin must not leave a sticky error
            err = "host K/V demand: slack pin failed"; release(); return false;
        }
        return true;
    }

    /// Grow to `target_cells` (a lattice multiple <= max_cells).
    bool grow_to(int64_t target_cells, std::string& err) {
        if (target_cells <= committed_cells || target_cells > max_cells) return target_cells <= max_cells;
        return commit_cells(committed_cells, target_cells, err);
    }

    void release() {
        for (size_t i = registered.size(); i-- > 0;)
            (void) pin_unregister(registered[i].first);
        registered.clear();
        if (base != nullptr) {
#ifdef _WIN32
            VirtualFree(base, 0, MEM_RELEASE);
#else
            munmap(base, span_bytes);
#endif
            base = nullptr;
        }
        committed_cells = 0;
    }

  private:
    void uncommit_pages(int64_t from, int64_t to, int count) {   // decommit [from, to) of arrays [0, count)
        for (int a = 0; a < count; ++a) {
            uint8_t* p = base + off[a] + (size_t) from * per_cell[a];
            const size_t len = (size_t) (to - from) * per_cell[a];
#ifdef _WIN32
            (void) VirtualFree(p, len, MEM_DECOMMIT);
#else
            (void) mprotect(p, len, PROT_NONE);
            (void) madvise(p, len, MADV_DONTNEED);
#endif
        }
    }
};

}  // namespace strata::core
