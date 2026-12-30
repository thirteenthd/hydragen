# HydraGen v0.4.5 Stage M19-S: StateIO Coherence, Tier Retention, and RAM Elasticity

- Stage: `M19-S` (Phase 1 **COMPLETE**, Phase 2 **PENDING**)
- Target: `Ledger 607`
- Base commit: `b8182948c1da6b01dea0cdf7b53377571f04de28` (`v0.4.4`)
- Branch: `feat/v045-stateio-and-tier-retention`
- Version pin: `HYDRAGEN_VERSION == "0.4.4"` (untouched during `M19-S`)
- Non-change guarantee: `engine/src/kernels/cpu/pool.cpp` and `tools/package_release.py` have zero diff vs `b8182948` (exact 14-file fence: `12 M + 2 A`).

## 1. Executive Summary

HydraGen `v0.4.5` Stage `M19-S` closes five interacting multi-turn `StateIO` and expert-tier retention bugs identified under concurrent long-context serving, adds safe Linux direct-DMA arena pinning (`HG_ARENA_PIN_GIB=0`) under verified RAM headroom, and introduces closed-loop runtime `MemAvailable`/`ullAvailPhys` elasticity for the `StateIOService` host RAM tier. Phase 1 completes all code changes, offline contract tests, unit tests, and static hygiene audits with zero local builds or server interference.

## 2. Forensic Root-Cause Analysis

1. **Bug 1A -- `ck_adopt` `take == 0` guard (`hydragen_serve.cpp`)**
   - Shallow shared-VRAM prefix hits blocked deeper `StateIO` boundaries when the adoption guard required zero live radix coverage, discarding valid host/disk checkpoints carrying longer multi-turn prefixes.
2. **Bug 1B -- `n_host == 0` `pool_free >= need` rejection (`hydragen_serve.cpp`, `bulk_prefill.cpp`)**
   - When `n_host == 0` (all restored pages target VRAM, i.e., non-hybrid restore without a BasinKV host split -- 100% of `<= 31,168`-token prompts on 12 GB GPUs and 100% of prompts on 24 GB `--kv int8` GPUs), `v2_sio_restore_fundable_bytes` hard-required `pool_free_bytes >= need`, which failed after `end_slot()` called `release_free()` even with gigabytes of free driver VRAM or cached KV.
3. **Bug 1C -- `RamManifest` vs `HostPagePool` unpinned eviction and `pages_dedup_host` disk drop (`state_io_service.{hpp,cpp}`)**
   - LRU eviction in `HostPagePool` could evict pages still referenced by live `RamManifest` entries, producing partial/zombie manifests. On disk spill, deduplicated shared prefix pages (`pages_dedup_host`) were not guaranteed to be materialized on `--park` disk before writing the evicted manifest.
4. **Bug 2 -- Unpinned idle-KV leak vs `ExpertCache` shrink (`hydragen_serve.cpp`, `bulk_prefill.cpp`)**
   - Under concurrent prefill pressure, idle slot KV remained held while `ExpertCache` shrank aggressively instead of reclaiming idle slot KV first and capping concurrent prefill chunk size on `< 15500 MiB` cards.
5. **Bug 3 -- Static boot ranking on borrow/grow refill and interleaved `plan_global` (`residency_service.{hpp,cpp}`, `model_core.{hpp,cpp}`)**
   - Refilling borrowed tail slots fell back to static boot ranking instead of live EWMA scores (`build_live_ranking`), and `plan_global` needed interleaved slot ownership awareness to refill rank-major holes with promoted hot experts.

## 3. Five Pillars and Runtime RAM Elasticity Addendum

1. **Pillar 1 -- `StateIO` coherence and RAM->disk fallthrough (`state_io_service.{hpp,cpp}`)**
   - Added `HostPagePool::pin_pages`, `unpin_pages`, and `unpinned_bytes_held` so live `RamManifest` pages are never evicted out from under active manifests.
   - Added `evict_oldest_ram_manifest_for_space` to flush an evicted manifest together with 100% of its referenced pages (including `pages_dedup_host` shared prefixes) to `--park` disk before unpinning.
   - Updated `lookup_prefix` to purge broken RAM manifests cleanly and fall through to `--park` disk for the same boundary key before stepping back.
   - Kept `<windows.h>` out of `state_io_service.hpp`.
2. **Pillar 2 -- Live-EWMA refill and M19-S env helpers (`residency_service.{hpp,cpp}`, `model_core.{hpp,cpp}`, `hg_env.hpp`)**
   - Added `ResidencyService::build_live_ranking` (scoring `adapt_law=1` with `0.70f * usage_ + 0.30f * slow_ewma_`, rank-major across layers, tie-broken by fallback prior rank).
   - Added `ModelCore::fill_expert_tier_with_ranking` and `host_expert_arena_bytes`.
   - Added `v2_compute_auto_state_io_host_mib`, `hg_state_io_host_mib_env`, `hg_concurrent_prefill_chunk_tokens`, `v2_resolve_concurrent_prefill_chunk`, `hg_state_io_min_free_ram_mib`, and `v2_recalibrate_auto_state_io_host_mib` in `hg_env.hpp` (zero CUDA includes).
3. **Pillar 3 -- Serve adoption, idle-KV reclaim, and concurrent chunk cap (`hydragen_serve.cpp`, `bulk_prefill.cpp`)**
   - Added `reclaim_idle_slot_kv_for_vram`, `state_io_adopt_resolved`, and `--state-io-host-mib` (`auto` or explicit MiB).
   - Capped `StateIO` `lookup_prefix` `upto` at `(prompt_tokens - 1) / P * P`.
   - Wired `v2_resolve_concurrent_prefill_chunk` to cap concurrent prefill chunks to `4096` on `< 15500 MiB` GPUs while leaving solo runs and `>= 15500 MiB` GPUs untouched.
   - Preserved all `7` `serve_ensure_vram_headroom(E, ` sites, `0` `HG_DECODE_STREAM_PRIO`, `HG_QASPLIT_SMIN` `"0.25"` pin, and `HYDRAGEN_VERSION == "0.4.4"`.
4. **Pillar 4 -- Runtime `MemAvailable`/`ullAvailPhys` closed-loop elasticity (`state_io_service.{hpp,cpp}`, `hg_env.hpp`, `hydragen_serve.cpp`)**
   - Explicit numeric `--state-io-host-mib` pins keep `auto_host_budget = false` (strict invariance).
   - When `auto_host_budget = true`, `maybe_recalibrate_host_budget` probes OS available RAM at most once per `500 ms` (`elastic_probe_interval_ms`), applying expansion (`held + (avail - floor)/2`, capped at `16384 MiB` below `90000 MiB` total RAM and `24576 MiB` at `>= 90000 MiB`), immediate 64-MiB-step pressure shrink (`held - (floor - avail)`, floored at `1024 MiB`), and `256 MiB` hysteresis.
   - Pressure shrink triggers coherent whole-manifest eviction to `--park` disk before unpinning.
   - Serve telemetry reports live `E.state_io.host_budget_bytes()`.
5. **Pillar 5 -- Safe Linux arena direct-DMA pin and `--state-io-host-mib auto` (`engine/tools/configure.py`, `test_v040_m19b_profiles_and_tuneup.py`)**
   - Under `balanced` and `high-speed` with `lock_mem_ok=True`, Linux emits `HG_ARENA_PIN_GIB="0"` only when `ram_mib >= shard_mib + 16384` and `HG_HOST_EXPERT_MODE` is not user-pinned.
   - `balanced` and `high-speed` inject `--state-io-host-mib auto` when absent and preserve explicit numeric overrides; `high-precision` strips `auto` while preserving numeric overrides.

## 4. Exact 14-File Fence vs `b8182948`

Wave 1 semantic lane commits:
- `feat/v045-m19s-l1-stateio` @ `d9de712a` (with `48d7ead7`, `12892216`, merged at `127165e5`): `engine/include/hydragen/state_io_service.hpp` [M], `engine/src/hydragen/state_io_service.cpp` [M]
- `feat/v045-m19s-l2-residency-and-env` @ `03a1cf0b` (with `8c95d9ff`, merged at `0f3dd8be`): `engine/include/hydragen/hg_env.hpp` [M], `engine/include/hydragen/model_core.hpp` [M], `engine/src/hydragen/model_core.cpp` [M], `engine/include/hydragen/residency_service.hpp` [M], `engine/src/hydragen/residency_service.cpp` [M], `engine/src/hydragen/bulk_prefill.cpp` [M]
- `feat/v045-m19s-l3-serve-wiring` @ `af59f9b5` (with `3057af1f`, `72fed86a`, merged at `eadda363`): `engine/src/hydragen/hydragen_serve.cpp` [M]
- `feat/v045-m19s-l4-configure-profiles` @ `6be503db` (merged at `a5a4ef8f`): `engine/tools/configure.py` [M], `engine/serve/test_v040_m19b_profiles_and_tuneup.py` [M]

Wave 2 Lane 5 (this lane):
- `engine/src/hydragen/hydragen_v2_core_test.cpp` [M]
- `engine/serve/test_v045_stateio_and_tier_retention.py` [A]
- `docs/reports/report-v045-stateio-and-tier-retention.md` [A]

Total diff vs `b8182948c1da6b01dea0cdf7b53377571f04de28`: strictly 14 files (`12 M + 2 A`). `engine/src/kernels/cpu/pool.cpp` and `tools/package_release.py` have `0` diff.

## 5. Phase 1 Offline Verification

Executed offline with zero builds, zero GPU invocations, and zero network calls:
- `engine/serve/test_v045_stateio_and_tier_retention.py`: added and verified via `unittest` and `py_compile`.
- Regression suites verified: `test_v044_rank_major_residency.py`, `test_v040_m19b_profiles_and_tuneup.py`, `test_v036_stateio_monitor.py`, `test_v042_autotune_and_park.py`, and `test_hg_env.py`.
- Static audits: exact 3-file diff vs `a5a4ef8f`, exact 14-file diff vs `b8182948`, pure ASCII across added lines and new files, balanced braces/parens in `test_v045_stateio_and_tier_retention()` and full `hydragen_v2_core_test.cpp`, zero forbidden tokens.

## 6. Pre-Registered Phase 2 Hardware Certification Matrix

| Gate | Platform / Target | Status | Acceptance Criteria |
| --- | --- | --- | --- |
| Build-Win | Windows MSVC + CUDA (`Release`, `T=16`) | PENDING Phase 2 | Clean build of serve, core_test, train_drafter |
| Build-Lin | Linux GCC + CUDA (`Release`, `T=16`) | PENDING Phase 2 | Clean build of serve, core_test, train_drafter |
| Unit-Win / Unit-Lin | `hydragen_v2_core_test --unit` + `ctest` | PENDING Phase 2 | `0` failures including `[v045 stateio_and_tier_retention]` |
| Gate 1 | `tools/gate1_run.sh --base-ref b8182948` | PENDING Phase 2 | `RC=0`, parity green |
| Gate 2 (`8/8`) | `hydragen_serve` (`ROUTE_PRIOR=0.0`) | PENDING Phase 2 | `8/8` determinism, `leaks=0`, `plan_rejects=0` |
| Live Multi-Turn A/B | `C=1..16` `StateIO` restore + tier retention | PENDING Phase 2 | Deep `StateIO` beats shallow VRAM root, zero zombie manifests, live elasticity verified |
| Linux `arena` Pin | `HG_ARENA_PIN_GIB=0` headroom check | PENDING Phase 2 | Verified direct-DMA pin on `>= shard_mib + 16384` hosts |
