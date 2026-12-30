# HydraGen v0.4.5 Stage M19-S: StateIO Coherence, Tier Retention, and RAM Elasticity

- Stage: `M19-S` (Phase 1 **COMPLETE**, Phase 2 **CERTIFIED PASS**)
- Target: `Ledger 607`
- Base commit: `b8182948c1da6b01dea0cdf7b53377571f04de28` (`v0.4.4`)
- Certified code commit: `4932b81b9f3e828c9eab2f58290ac0bef5211a8d`
- Branch: `feat/v045-stateio-and-tier-retention`
- Version pin: `HYDRAGEN_VERSION == "0.4.4"` (untouched during `M19-S`)
- Non-change guarantee: `engine/src/kernels/cpu/pool.cpp` and `tools/package_release.py` have zero diff vs `b8182948` (exact 14-file fence: `12 M + 2 A`).

## 1. Executive Summary

HydraGen `v0.4.5` Stage `M19-S` closes five interacting multi-turn `StateIO` and expert-tier retention bugs identified under concurrent long-context serving, adds safe Linux direct-DMA arena pinning (`HG_ARENA_PIN_GIB=0`) under verified RAM headroom, and introduces closed-loop runtime `MemAvailable`/`ullAvailPhys` elasticity for the `StateIOService` host RAM tier. Both Phase 1 offline verification (`35/35` suites, `429/429` tests) and Phase 2 dual-platform hardware certification (`4932b81b`: Windows + Linux `Release` `T=16` builds with `0` new warnings, `0` unit failures, `162/162` CPU CTest, `Gate 1 RC=0`, `Gate 2 8/8` bit-exact parity against Ledger 605 banks, and live `C=4` multi-turn `StateIO` restore proof) passed 100%.

## 2. Forensic Root-Cause Analysis

1. **Bug 1A -- `ck_adopt` `take == 0` guard (`hydragen_serve.cpp`)**
   - Shallow shared-VRAM prefix hits blocked deeper `StateIO` boundaries when the adoption guard required zero live radix coverage, discarding valid host/disk checkpoints carrying longer multi-turn prefixes.
2. **Bug 1B -- `n_host == 0` `pool_free >= need` rejection (`hydragen_serve.cpp`, `bulk_prefill.cpp`)**
   - When `n_host == 0` (all restored pages target VRAM, i.e., non-hybrid restore without a BasinKV host split -- 100% of `<= 31,168`-token prompts on 12 GB GPUs and 100% of prompts on 24 GB `--kv int8` GPUs), `v2_sio_restore_fundable_bytes` hard-required `pool_free_bytes >= need`, which failed after `end_slot()` called `release_free()` even with gigabytes of free driver VRAM or cached KV.
3. **Bug 1C -- `RamManifest` vs `HostPagePool` unpinned eviction and `pages_dedup_host` disk drop (`state_io_service.{hpp,cpp}`)**
   - LRU eviction in `HostPagePool` could evict pages still referenced by live `RamManifest` entries, producing partial/zombie manifests. On disk spill, deduplicated shared prefix pages (`pages_dedup_host`) were not guaranteed to be materialized on `--park` disk before writing the evicted manifest.
4. **Bug 2 -- Unpinned idle-KV leak vs `ExpertCache` shrink (`hydragen_serve.cpp`, `bulk_prefill.cpp`)**
   - Under concurrent prefill pressure, idle slot KV remained held while `ExpertCache` shrank aggressively instead of reclaiming idle slot KV first and capping concurrent prefill chunk size on `< 15500 MiB` cards.
5. **Bug 3 -- Static boot ranking on borrow/grow refill (`residency_service.{hpp,cpp}`, `model_core.{hpp,cpp}`, `bulk_prefill.cpp`)**
   - Refilling borrowed tail slots fell back to static boot ranking instead of live EWMA scores (`build_live_ranking`) while preserving the `plan_global` global size-classed `free_by_room` pool (validated by Gate 2: locking `seat_only` to per-layer boot quotas regressed `x_pin` hit rate by `-0.54 pp`; keeping `free_by_room` preserved `93.90%` / `78.34%` and `8/8` bit-exact Ledger 605 parity).

## 3. Five Pillars and Runtime RAM Elasticity Addendum

1. **Pillar 1 -- `StateIO` coherence and RAM->disk fallthrough (`state_io_service.{hpp,cpp}`)**
   - Added `HostPagePool::pin_pages`, `unpin_pages`, and `unpinned_bytes_held` so live `RamManifest` pages are never evicted out from under active manifests.
   - Added `evict_oldest_ram_manifest_for_space` to flush an evicted manifest together with 100% of its referenced pages (including `pages_dedup_host` shared prefixes) to `--park` disk before unpinning.
   - Updated `lookup_prefix` to purge broken RAM manifests cleanly and fall through to `--park` disk for the same boundary key before stepping back.
   - Kept `<windows.h>` out of `state_io_service.hpp`.
2. **Pillar 2 -- Live-EWMA refill and M19-S env helpers (`residency_service.{hpp,cpp}`, `model_core.{hpp,cpp}`, `hg_env.hpp`, `bulk_prefill.cpp`)**
   - Added `ResidencyService::build_live_ranking` (scoring `adapt_law=1` with `0.70f * usage_ + 0.30f * slow_ewma_`, rank-major across layers, tie-broken by fallback prior rank).
   - Added `ModelCore::fill_expert_tier_with_ranking` and `host_expert_arena_bytes`.
   - Added `v2_compute_auto_state_io_host_mib`, `hg_state_io_host_mib_env`, `hg_concurrent_prefill_chunk_tokens`, `v2_resolve_concurrent_prefill_chunk`, `hg_state_io_min_free_ram_mib`, and `v2_recalibrate_auto_state_io_host_mib` in `hg_env.hpp` (zero CUDA includes).
3. **Pillar 3 -- Serve adoption, idle-KV reclaim, and concurrent chunk cap (`hydragen_serve.cpp`)**
   - Added `reclaim_idle_slot_kv_for_vram`, `state_io_adopt_resolved`, and `--state-io-host-mib` (`auto` or explicit MiB).
   - Capped `StateIO` `lookup_prefix` `upto` at `(prompt_tokens - 1) / P * P` and reaped retired `StateIO` claims in `ck_adopt`.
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

- `engine/include/hydragen/hg_env.hpp` [M]
- `engine/include/hydragen/model_core.hpp` [M]
- `engine/include/hydragen/residency_service.hpp` [M]
- `engine/include/hydragen/state_io_service.hpp` [M]
- `engine/src/hydragen/bulk_prefill.cpp` [M]
- `engine/src/hydragen/hydragen_serve.cpp` [M]
- `engine/src/hydragen/hydragen_v2_core_test.cpp` [M]
- `engine/src/hydragen/model_core.cpp` [M]
- `engine/src/hydragen/residency_service.cpp` [M]
- `engine/src/hydragen/state_io_service.cpp` [M]
- `engine/tools/configure.py` [M]
- `engine/serve/test_v040_m19b_profiles_and_tuneup.py` [M]
- `engine/serve/test_v045_stateio_and_tier_retention.py` [A]
- `docs/reports/report-v045-stateio-and-tier-retention.md` [A]

Total diff vs `b8182948c1da6b01dea0cdf7b53377571f04de28`: strictly 14 files (`12 M + 2 A`). `engine/src/kernels/cpu/pool.cpp` and `tools/package_release.py` have `0` diff.

## 5. Phase 1 Offline Verification

- `35/35` current-cut offline Python test suites PASS (`429/429` tests OK, `0` failures), including `test_v045_stateio_and_tier_retention.py` (`10/10`), `test_v044_rank_major_residency.py` (`6/6`), `test_v040_m19b_profiles_and_tuneup.py` (`15/15`), `test_v040_m13_interleave.py` (`13/13`), `test_v036_stateio_monitor.py` (`5/5`), `test_v034_configure_env_doctor.py` (`53/53`), `test_hg_env.py` (`6/6`), and `test_v032_live_census` version pin (`1/1`).
- Static hygiene: pure ASCII across all added lines and new files, `0` CJK, `0` forbidden tokens, `0` CUDA headers in public `.hpp`s, `0` `<windows.h>` in `state_io_service.hpp`, exact `0` brace/paren deltas across all 10 modified C++ files.

## 6. Phase 2 Hardware Certification Matrix (Certified at `4932b81b`)

| Gate | Platform / Target | Status | Observed Receipts |
| --- | --- | --- | --- |
| Build-Win | Windows MSVC + CUDA (`Release`, `T=16`) | **PASS** | `hydragen_serve.exe`, `hydragen_v2_core_test.exe`, `hydragen_train_drafter.exe` clean (`0` new MSVC warnings) |
| Build-Lin | Linux GCC + CUDA (`Release`, `T=16`) | **PASS** | `hydragen_serve` (`9e5aa104`), `hydragen_v2_core_test` (`26a66e8c`), `hydragen_train_drafter` (`e5fd39cf`), `0` GCC warnings in M19-S production files |
| Unit-Win | `hydragen_v2_core_test.exe --unit` + `--mtp-pool-latch` | **PASS** | `0` failures (`[v045 stateio_and_tier_retention]` Parts `(a)-(d)` PASS, `leaks=0`) |
| Unit-Lin | `2x HG_RES_ASYNC=0 --unit` + `--mtp-pool-latch` + `ctest -L cpu` | **PASS** | `0` failures both runs, `--mtp-pool-latch` PASS, `162/162` CPU CTest PASS |
| Gate 1 | `tools/gate1_run.sh --base-ref b8182948` | **PASS** | `RC=0`, `282` labeled tests (`gpu=120, cpu=162`), failing set `{cuda_spill_guard, ple_parity}` exact |
| Gate 2 (`8/8`) | `hydragen_serve` (`STRATA_ROUTE_PRIOR=0.0`, Ledger 605 banks) | **PASS (`8/8`)** | `x_pin`/`l_pin`: `ce221d263f0ae78e`, `x_up`/`l_up`: `aee4757264436f52`, `nan=0`, `leaks=0`, `plan_rejects=0` |
| Stage 2.2 Live | 12 GB Linux `C=4` multi-turn `StateIO` restore + elasticity | **PASS** | `restores_host=6`, `pages_restored=24,252`, `bytes_h2d_mib=1302.6`, `pages_dedup_host=18,948`, `host_mib=3584` live elasticity, `bulk: 4096 rows` concurrent vs `7168` solo, `16` grow-backs (`4912 -> 5924 MiB`), `checksum_fails=0`, `leaks=0` |
