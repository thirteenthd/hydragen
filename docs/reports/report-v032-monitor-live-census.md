# HydraGen v0.3.2 — Live Runtime Census & Monitor Conversation Cache Bars (`U5` + `U6`)

- **Branch:** `feat/v032-monitor-live-census` (cut from `origin/main` `v0.3.1 @ cfe76251a7ef435dcb88f0c44ab272f2b7444f8f`)
- **Phase 1 Code Pin:** `b85de664932a007110e123973bf100902fc90b32` (`10` files, `+818/-158`)
- **Production Hygiene:** ZERO `the Linux RTX 3080 Ti 12 GB test host` touches during Phase 1 (`the Linux RTX 3080 Ti 12 GB test host:8080` `hydragen.service` untouched at `v0.3.1 @ cfe76251`); local Windows `:8080` untouched; ZERO touches to legacy `generate.cpp`, `verify.cpp`, `src/qwen35/`, CUDA compute kernels, or `STRATA_VERSION` (`0.1.60`).
- **Status:** **Phase 1 COMPLETE & GATED OFFLINE ON WINDOWS — HOLD for Architect Phase 1 line-by-line review.**

---

## 1. Root Causes Fixed (`U5` + `U6`)

1. **Shutdown-only census emission (`U5`):** `hydragen_serve.cpp` previously emitted its 7 Monitor-scraped stderr census lines (`prefix cache:`, `state_io:`, `basinkv:`, `host_experts:`, `coalesce:`, `admit:`, `pingpong:`) only once at process teardown, leaving Conversation Cache counters (`parked`, `parks`, `restores`) and all M-series Monitor cards frozen at `0` during live serving and benchmarking.
2. **Missing live RAM byte accounting (`U5` + `U6`):** `ConvCacheLog.V2PREFIX` never populated `st["bytes"]` on HydraGen, so `Their memory (RAM)` stayed `0.0 / 2.0 GB` even after shutdown. Active checkpoints in `E.ckpt` hold pinned host RAM state blocks (`CkEntry::block_bytes`) prior to spilling, and `StateIOService` holds spilled packed KV pages (`host_.bytes_held()`) plus RAM manifests (`manifest_bytes_held_`).
3. **Distinct conversations vs raw boundaries (`U5` + `U6`):** The boot banner sets `cc.slots = 16` conversations (`o.prefix_cache_entries`), whereas `E.ckpt.size()` counts raw boundary checkpoints (up to `16 * 3 = 48`). Live snapshots now count distinct `CkEntry::owner` values in `E.ckpt` plus `StateIOService::ram_manifests_held()`, while still reporting raw `entries` alongside.

---

## 2. Phase 1 Implementation Summary (`b85de664`)

### U5 — Throttled Zero-Sync Live Runtime Census (C++)
- **`engine/include/hydragen/state_io_service.hpp` & `engine/src/hydragen/state_io_service.cpp`:**
  - Added 4 lightweight thread-safe `const` live occupancy getters (zero I/O, zero GPU calls, `mutable std::mutex manifest_mu_`): `host_pages_held()`, `host_bytes_held()`, `ram_manifests_held()`, `ram_manifest_bytes_held()`.
  - Updated `StateIOService::close()` to clear `manifests_`, `manifest_lru_`, and `manifest_bytes_held_ = 0` under `manifest_mu_` alongside `host_.close()` so post-close reads `0` cleanly.
- **`engine/src/hydragen/hydragen_serve.cpp`:**
  - Added `last_live_census_ms`, `live_census_dirty`, and `live_census_emits` on `Engine`, plus `HG_LIVE_CENSUS_MS` env kill-switch (default `1500` ms; `<= 0` disables periodic runtime emission while keeping unconditional shutdown census).
  - Extracted shared zero-GPU-sync `emit_runtime_census(...)` emitting all 7 exact Monitor-scraped stderr lines with every existing prefix, field name, spelling, and order preserved (`TheRenamedServeBanners.test_the_engine_writes_the_new_spelling` 100% green), appending trailing fields:
    - `hydragen serve prefix cache: ... conversations %lld ckpt_ram_bytes %lld pinned_kv_bytes %lld`
    - `hydragen serve state_io: ... host_pages_live=%lld host_bytes_live=%lld ram_manifests_live=%lld ram_manifest_bytes_live=%lld`
  - Wired dirty marking & throttled emission across `basin_spill`, `ck_drop` (dirty-only, never emits during shutdown drain), `ck_save`, `ck_adopt`, `state_io_adopt`, `end_slot(..., announce=true)` (min `1000 ms` or immediate on first completed request), refusal sites, active loop (`did_bulk` / `run_window` at `>= 1500 ms`), and idle loop (`!any`, with `state_io_reap(E)` before final settled flush).
  - Shutdown snapshots `ck_convs_at_close` and `ck_ram_bytes_at_close` via `ckpt_live_stats` right beside `ck_entries_at_close` and `ck_pins_at_close` before the shutdown `ck_drop` loop, and calls the same shared `emit_runtime_census(...)`.
- **Version Cut:** Bumped `HYDRAGEN_VERSION` `"0.3.1" -> "0.3.2"` in `engine/CMakeLists.txt`, `engine/src/hydragen/hydragen_serve.cpp`, `engine/src/hydragen/hydragen_v2_core_test.cpp`, and `README.md` (`STRATA_VERSION` stays `0.1.60`).

### U6 — Monitor Scraper, Bar Wiring & Tests (Python + JS)
- **`engine/serve/server.py`:**
  - Extended `ConvCacheLog` (`V2PREFIX_EXTRA`, `V2STATE_LIVE`, `V2STATE_IO_COUNTS`, `_recompute_v2`) while keeping `V2PREFIX` 100% backwards-compatible with legacy `v0.1.1–v0.3.1` logs.
  - Kept `pinned_kv_tokens` equal to boot budget (`65536`, preserving `test_hydragen_monitor_v022.py` contract) alongside `pinned_kv_budget_tokens` and live `pinned_kv_live_tokens`.
  - Computed `parked = vram_convs + ram_manifests_live` (with `entries` preserved separately) and `bytes = ckpt_ram_bytes + host_bytes_live + ram_manifest_bytes_live` when `state_io` is ON (or `pinned_kv_bytes + ckpt_ram_bytes` when `HG_STATE_IO=0`).
  - Updated `V2CensusLog._poll` to merge incoming cumulative census updates onto existing per-block dicts so static boot `arm` metadata (`basinkv.mode=adaptive`, `basinkv.slot_mib`, `state_io.park_min_tokens`) is preserved across live updates.
- **`engine/serve/web/app.js`:**
  - Enhanced `renderConvCache` `"Pinned KV budget"` fact row to display `${fmt(c.pinned_kv_live_tokens)} / ${fmt(c.pinned_kv_tokens)} tokens` when `pinned_kv_live_tokens != null` (preserving legacy `${fmt(c.pinned_kv_tokens)} tokens` fallback).
- **Tests:**
  - Added `[v032 state_io_live_stats]` in `engine/src/hydragen/hydragen_v2_core_test.cpp` verifying disabled posture, spill, dedup, page LRU eviction, manifest LRU eviction, `close() == 0`, and `0` leaks.
  - Added `engine/serve/test_v032_live_census.py` covering legacy compatibility, live `/metrics` population and eviction drop, `HG_STATE_IO=0` RAM+pinned byte accounting, source/version contracts, and Node DOM rendering of `cc-slots-bar`, `cc-mem-bar`, `Pinned KV budget`, `Parked / restored`, and live M-series cards.
  - Updated `engine/serve/test_v031_qwen4_gguf.py` to check `0.3.x` consistency across all 3 files (matching `test_v030_hybrid_release.py`).

---

## 3. Phase 1 Offline Verification Receipts (Windows `W1-Rel` + Local RTX 3090 + Python/Node)

### Windows `W1-Rel` Build (`C:\DevOps\HydraGen\build-v032-win-rel`)
- **Toolchain:** MSVC `19.44.35229` (VS 2022 BuildTools `17.14.41`), CUDA `nvcc 13.5.37`, CMake `4.4.3`, Ninja `1.13.2`, `sm_86`, `STRATA_ENABLE_CUDA=ON`, `STRATA_BUILD_TESTS=ON`, `STRATA_WINDOW_MAX_T=16`, `HYDRAGEN_V2_KERNELS=ON`, vendored `strata-ggml`.
- **Exit codes:** `CONFIGURE_RC=0`, `SERVE_RC=0`, `BUILD_TEST_RC=0` (`BUILD_RC=0`).
- **Touched-TU warnings:** `0` new warnings across `state_io_service.cpp`, `hydragen_serve.cpp`, and `hydragen_v2_core_test.cpp`.
- **`dumpbin /dependents`:** `0` `nvcuda.dll` and `0` `strata_engine` on both binaries.

| Binary | Size (bytes) | MD5 | SHA256 |
|---|---:|---|---|
| `hydragen_serve.exe` | `74,319,872` | `c331e566291f4a1aa582c3ab540a1d55` | `2532b5243e025ef558a6a77fb87975b937c8bf9d968fef47590ca861f3837c6a` |
| `hydragen_v2_core_test.exe` | `75,164,672` | `8ce8b7ed9b82b3e76af73d95e036c1ff` | `86ca86502aa1ecca2a0b9f60042ac691a0fbce7e1517f5bb62e65a0ffeacecb8` |

### Local RTX 3090 Unit Suite (`hydragen_v2_core_test.exe --unit`)
- **GPU:** NVIDIA GeForce RTX 3090 (`24576 MiB`, driver `621.40`), `HYDRAGEN_V2_RES_VERIFY` & `HG_RES_VERIFY` unset.
- **Result:** `UNIT_RC=0`, `== unit: PASS (0 failures) ==` (48 s).
  - `[m6 hg_env]`: `HYDRAGEN_VERSION == "0.3.2"` PASS.
  - `[v032 state_io_live_stats]`: `ok  v0.3.2: StateIOService live RAM occupancy getters (disabled, spill, dedup, page/manifest LRU eviction, close()==0, 0 leaks) verified`.

### Offline Python & Node DOM Suites (`217/217` PASS, `0` Failures, `0` Skips)
- `python -m unittest serve.test_monitor -v`: **16/16 PASS** (`rc=0`)
- `python -m unittest serve.test_hydragen_monitor_v022 -v` (incl. Node DOM): **11/11 PASS** (`rc=0`)
- `python -m unittest serve.test_v032_live_census -v` (incl. Node DOM): **5/5 PASS** (`rc=0`)
- `python -m unittest serve.test_v030_hybrid_release -v`: **6/6 PASS** (`rc=0`)
- `python -m unittest serve.test_v031_qwen4_gguf -v`: **4/4 PASS** (`rc=0`)
- `python -m unittest discover -s bench/agentic/tests -v`: **175/175 PASS** (`rc=0`)
- `node --check engine/serve/web/app.js` (Node `v22.23.2`): **PASS** (`rc=0`)

---

## 4. Phase 2 Live `the Linux RTX 3080 Ti 12 GB test host` `T=16` Certification Receipts (`ALL PASS`)

- **Host & Provenance:** `the Linux RTX 3080 Ti 12 GB test host` (`NVIDIA GeForce RTX 3080 Ti 12 GB`, read-only power clamp `260.00 W`, `gpu-management.service=active`, `boot_id=ea653ca2-4f60-4d21-9244-87ba70c4d001`, `HYDRAGEN_V2_RES_VERIFY` & `HG_RES_VERIFY` unset on every boot).
- **Frozen Canonical `T=16` Build:** `/var/tmp/hydragen-v032/build-v032-tests` built from `b40f10f5` (code pin `b85de664`, `0` code edits) while live `hydragen.service` stayed UP during compile; `.venv/bin` OFF `PATH` at configure; `STRATA_WINDOW_MAX_T:STRING=16`, `sm_86`, `STRATA_BUILD_TESTS:BOOL=ON` asserted in `CMakeCache.txt`.
- **Frozen Linux `T=16` Binary Hashes (asserted unchanged before & after every stage):**

| Binary | Size (bytes) | MD5 | SHA256 |
|---|---:|---|---|
| `hydragen_serve` | `83,461,648` | `1da41c5ef4e2fee950679e3d7c4207a7` | `7a5212e785a3dd8a4dac98f885e0510d84d903881816a27d37208b60fcca5e9d` |
| `hydragen_v2_core_test` | `84,745,208` | `6bdb70ea248e1cdef590d3fa57487492` | `c3c95c2e76ce6e581ae60e60f086d1f5cb5bac5f2a91019fabd96da1e18a07d5` |

### Stage 1 — Zero-Drift Gates (`ALL PASS`)
- **`2x hydragen_v2_core_test --unit`:** `R1=0 (58s)`, `R2=0 (60s)` — `== unit: PASS (0 failures) ==`; `[v032 state_io_live_stats]` PASS (`0` leaks) and `HYDRAGEN_VERSION == "0.3.2"` PASS on `sm_86`.
- **`Gate 1` (`tools/gate1_run.sh --base-ref cfe76251`):** `G1_RC=0`, `registered=280` (`passA=28` `102s` + `passB=236` `90s` = `192s`), exact failing set `{cuda_spill_guard, ple_parity}`.
- **`Gate 2 8/8` (`Qwen3.8-Flash-Next`):** `G2_RC=0`, **`PASS (8/8)`** — exact banked hashes `8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d` (`x_pin`, `l_pin`) and `5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae` (`x_up`, `l_up`), `r1==r2 x4`, `nan=0`, `refused=0`, `clearing=0`, `leaks=0` across all 8 boots (confirming live runtime census emission on stderr has zero impact on Gate 2 parity or census parsers).

### Stage 2 — Live Running-Process `/metrics` Verification (`ALL PASS`)
- Booted frozen `hydragen_serve` (`MD5=1da41c5ef4e2fee950679e3d7c4207a7`) via `server.py` on `:8181` against `Qwen3.8-Flash-Next` (`--batch auto`, `prefix cache: on`, isolated `--park /var/tmp/v032-park`).
- Turn 1 (`2.18 s`): `prompt_tokens=289`, `completion_tokens=16`, `cached_tokens=0` (crosses 4 × 64-token KV pages, `ck_save` files checkpoint).
- Turn 2 (`1.08 s`): `prompt_tokens=318`, `completion_tokens=16`, `cached_tokens=256` (`ck_adopt` hit).
- Queried `GET http://127.0.0.1:8181/metrics` **while `hydragen_serve` PID `4097493` remained alive and serving**:
  - `engine.version == "0.3.2"`, `hydragen.version == "0.3.2"`
  - `conversation_cache.enabled == true`, `slots == 16`, `budget_mib == 2048`
  - `conversation_cache.parked == 2` (`>= 1`), `entries == 2`
  - `conversation_cache.bytes == 132628624` (`~126.5 MiB > 0`)
  - `conversation_cache.parks == 2` (`>= 1`), `restores == 1` (`>= 1`)
  - `conversation_cache.pinned_kv_live_tokens == 320` (`>= 128`), `pinned_kv_tokens == 65536`, `pinned_kv_budget_tokens == 65536`
  - `hydragen.census.basinkv.mode == "adaptive"`, `slot_mib == 0.82` (boot `arm` metadata preserved across live refreshes)
  - Live `hydragen.census` blocks populated (`state_io.ck_async_saves=1`, `pingpong.res_refreshes=38`, `host_experts.rss_anon_mib=41542`, `admit.dec_ewma_ms=20.0`).
- Graceful `SIGTERM` shutdown: `wrapper_rc=0`, `leaks 0` across all 13 `state_io` / `basinkv` / `census` lines, binary MD5s unchanged.
