# HydraGen v0.4.4 Stage M19-R: Rank-Major Residency and Usage Override

- Stage: `M19-R` (Phase 1 **FROZEN**, Phase 2 **CERTIFIED PASS**)
- Base commit: `58422814c7e554a559e9b056b74b434e775b6d10` (`v0.4.3`, `Ledger 604`)
- Certified code tip: `ccba81ce27944e68a8f4aea3f6d67d7c0c4a640c` (`0` code edits after Stage 2.1 + Stage 2.2 certification)
- Branch: `feat/v044-rank-major-residency`
- Version pin: `HYDRAGEN_VERSION = "0.4.3"` (untouched during `M19-R`; bumped in `v0.4.4` release cut)
- Non-change guarantee: `engine/src/kernels/cpu/pool.cpp` and `tools/package_release.py` have zero diff vs `58422814` (exact 12-file fence: `10 M + 2 A`).

## 1. Commits and 12-File Fence

- Wave 1 Lane 1 (`8b3e81e1`, Pillar A): `engine/include/strata/core/expert_cache.hpp` [M], `engine/src/core/expert_cache.cpp` [M]
- Wave 1 Lane 2 (`eb4145d0` + `0d50b009`, Pillar B): `engine/include/hydragen/hg_env.hpp` [M], `engine/include/hydragen/model_core.hpp` [M], `engine/src/hydragen/model_core.cpp` [M]
- Wave 1 Lane 3 (`278e95ff`, Pillar C): `engine/include/hydragen/residency_service.hpp` [M], `engine/src/hydragen/residency_service.cpp` [M]
- Wave 1 Lane 4 (`44165cc9`, Pillar D): `engine/src/hydragen/composition.cpp` [M], `engine/src/hydragen/hydragen_serve.cpp` [M]
- Wave 1 merge: `ad8d3233` (`ad8d3233b0b6da28e71daffee0b658a9f5c15316`)
- Wave 2 Lane 5 (`38abe4f1` + `f453ff88`, merged at `00bbb8c0`): `engine/src/hydragen/hydragen_v2_core_test.cpp` [M], `engine/serve/test_v044_rank_major_residency.py` [A], `docs/reports/report-v044-rank-major-residency.md` [A]
- Phase 2b (`043e5932`): `hg_env_bool_words` case-insensitive boolean-word parsing in `hg_env.hpp`, `M17a(d5)` / `M17b(c.2)` unit-pin updates in `hydragen_v2_core_test.cpp`, and report hygiene polish.
- Phase 2c (`28938a70`): `if (base_ != nullptr) cudaDeviceSynchronize();` before `vmm_.reset();` in `ExpertCache::close()` (`expert_cache.cpp`) fixing WDDM `cuMemUnmap` vs async `cudaMemset` teardown race.
- Phase 2d (`ccba81ce`): `wf_want = std::min<int64_t>(want, q * sum)` cap in `ModelCore::open_expert_tier` (`model_core.cpp`) and `solo_multichunk` pre-`bulk_open` `(512 MiB + kv_need)` headroom shrink in `hydragen_serve.cpp` (`7` `serve_ensure_vram_headroom` sites preserved).

Total diff vs `58422814c7e554a559e9b056b74b434e775b6d10`: strictly 12 files (`10 M + 2 A`).

## 2. Four Architectural Pillars

1. **Pillar A -- Interleaved `ExpertCache` ownership (`expert_cache.{hpp,cpp}`)**
   - Add `set_slot_layer_owners(...)`, `has_interleaved_layer_slots()`, `layer_slots(layer)`, and internal `slot_layers_`, `layer_slots_`, and `slot_occupied_` tables.
   - Preserve `slot_layers_` across `close()` so re-open keeps ownership layout; `invalidate_residency_at_or_above(cap)` drops tail slots while parking per-layer cursors at `lower_bound(ls, cap)` so every layer retains its hot head slots.
   - `rewind_admission_cursors(...)` and `assign_slot(...)` advance past occupied slots cleanly, preventing duplicate physical slot assignment after out-of-order fills.
   - Synchronize the device before `vmm_.reset()` in `ExpertCache::close()` (`28938a70`) to prevent WDDM `cuMemUnmap` races against async `open()` memsets.

2. **Pillar B -- Full-tail usage ranking and rank-major water-filling (`hg_env.hpp`, `model_core.{hpp,cpp}`)**
   - Add `hg_rank_major_tier_on()` (default `true`), `hg_usage_override_profile_on()` (default `true`), `hg_usage_override_min_windows()` (default `64`, clamped `>= 1`), and `hg_pcie_wddm_auto_on()` (default `false`), all using case-insensitive `hg_env_bool_words`.
   - Preserve all `n_layers * n_expert` pairs in `ModelCore::seed_ranking_from_usage(...)`, ranking positive finite scores first per layer and keeping prior-rank tie-break order across the zero/non-positive tail.
   - Water-fill per-layer slot counts by marginal utility inside `open_expert_tier(...)` (capped at `wf_want = min(want, q * sum)` to preserve `VramPool` headroom on tight-VRAM GPUs) with hot-head floor first and interleaved tail ownership; `HG_RANK_MAJOR_TIER=0` restores legacy contiguous layer-major layout. Update `warmup_expert_tier_slice(...)` to iterate `layer_slots(l)` under interleaved mode.

3. **Pillar C -- `ResidencyService` `adapt_law=1` `slow_ewma_`, hole-seating, and interleaved fallback (`residency_service.{hpp,cpp}`)**
   - Under `adapt_law == 1`, use a single `Origin::Window`-only loop feeding both `usage_` and `slow_ewma_` so `Origin::Bulk` traffic cannot pollute long-horizon `slow_ewma_`.
   - Score post-shrink hole-seating candidates with `0.70f * u + 0.30f * sl` (falling back to zero when `fallback_ranking` is present and `s == 0.0f`), and update the non-global fallback path to iterate `cache.layer_slots(L)` when `has_interleaved_layer_slots()` is true.

4. **Pillar D -- Matured usage override, `pre_decode` drain, WDDM inert default, `SpecPilot` band, and `solo_multichunk` headroom (`composition.cpp`, `hydragen_serve.cpp`)**
   - Guard Windows WDDM (`dprop.tccDriver == 0`) PCIe auto-share as `wddm_inert` (`0 B staging`) unless `HG_PCIE_WDDM_AUTO` is explicitly enabled.
   - Allow matured `expert-usage.bin` (`windows >= hg_usage_override_min_windows()`) to override `--expert-profile` when `hg_usage_override_profile_on()` is true, logging `override_profile=`.
   - Drain borrowed residency (`ck_drain_res(E, "pre_decode")` + `pp_refresh_b(E)`) before first decode step, widen discrete-GPU `near_full_vram` with `(E.decode_hit_ewma >= 0.82 && E.sp_pool_ms_seen && E.sp_pool_ms_per_row_ewma < 2.2)`, and include `solo_multichunk` (`active_non_hold < 2 && need + rem > want_open`) in the pre-`bulk_open` `(512 MiB + kv_need)` shrink. All 7 `serve_ensure_vram_headroom(E, ` guards remain intact.

## 3. Certified Phase 2 Matrix (`ccba81ce27944e68a8f4aea3f6d67d7c0c4a640c`)

### Stage 2.1 -- Build, Unit, CPU, Gate 1, and Gate 2 (`100% PASS`)

| Gate | Platform / Target | Status | Certified Receipts (`ccba81ce`) |
| --- | --- | --- | --- |
| Offline Python | `30/30` current-cut suites + `v032` pin | **PASS** | `403/403` tests + `test_v032_live_census` version pin OK, `0` failures, `0` hygiene hits |
| Build-Win | Windows MSVC + CUDA (`W1-Rel`, `T=16`) | **PASS** | Clean build of `hydragen_serve.exe`, `hydragen_v2_core_test.exe`, `hydragen_train_drafter.exe` (`--help RC=0`) |
| Unit-Win | `hydragen_v2_core_test.exe --unit` | **PASS** | `0` failures; `[v044 rank_major_and_usage]` PASS; `[v043 spec_verify_and_residency]` PASS; NTFS `2,048`-page scan `5.71 ms` |
| Build-Lin | Linux GCC + CUDA (`Release`, `T=16`, fat multi-arch) | **PASS** | `hydragen_serve` (`264,026,832 B`, `md5 d70bda21189a85a28be3f7e66d80320a`), `hydragen_v2_core_test` (`267,025,584 B`, `md5 28a0f5663f4efa1f40bdb049ef4d1ca6`), `hydragen_train_drafter` (`116,763,440 B`, `md5 089fe147be760eda7da030d680dad04f`, `--help RC=0`) |
| Legacy Cache | `ctest -R expert_cache_.*_test` | **PASS** | `3/3` PASS (`expert_cache_per_layer_test`, `expert_cache_segmented_test`, `expert_cache_slot_guard_test`, `0.62 s`) |
| Unit-Lin | `2x HG_RES_ASYNC=0 --unit` + `--mtp-pool-latch` | **PASS** | `0` failures on both `--unit` runs + `--mtp-pool-latch` PASS |
| CPU Suite | `ctest -L cpu -j 8` | **PASS** | `162/162` PASS (`72.94 s`) |
| Gate 1 | `tools/gate1_run.sh --base-ref 58422814` | **PASS** | `RC=0` (`registered=282`, `passA=28` `125 s`, `passB=238` `75 s`, total `200 s`, exact `{cuda_spill_guard, ple_parity}`) |
| Gate 2 (`8/8`) | `hydragen_serve` (`STRATA_ROUTE_PRIOR=0.0`) | **PASS** | `8/8` PASS with `Ledger 605` bank re-anchor (`x_pin r1==r2 == l_pin r1==r2`: `ce221d263f0ae78eb8a3b361d610af68f185275164756e4aac7733c5e4ac474a`; `x_up r1==r2 == l_up r1==r2`: `aee4757264436f52d14f1d7dd10082f6ff8afaf69bf48786a5d5013b5f6dde30`; `n_T=128`, `nan=0`, `leaks=0`, `refused=0`, `clearing=0`, `plan_rejects=0`). Hit lift vs `v0.4.3`: `x_pin` `89.42% -> 93.90%` (`+4.48 pp`, `-35.1%` pool ms, `-70.6%` evictions), `x_up` `70.49% -> 78.34%` (`+7.85 pp`, `-35.9%` evictions). |

### Stage 2.2 -- Live 12 GB GPU Multi-Turn `16K+` + Short-Reply A/B/C/D Certification (`Qwen3.8-Flash-Next-IQ3_XXS`, `--profile balanced`)

Workload: `T1_16K_S24` (`20,320`-tok prompt -> `24`-tok JSON), `T2_MT_S24` (multi-turn `20,288`-tok prefix reuse -> `24`-tok JSON), `T3_THINK256` (`256`-tok `<think>` math+C++20), `T4_CPP256` (`256`-tok C++20 SPSC JSON).

| Arm | `T1_16K_S24` | `T2_MT_S24` | `T3_THINK256` | `T4_CPP256` | Session Hit Rate | Residency Churn | Leaks / Refused |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **A: `v0.4.3` baseline** (no usage) | HTTP 503 (`VramPool refused_budget`) | `29.5%` / `30.0 tok/s` (`reused=0`, `9.91 s`) | `31.3%` / `44.6 tok/s` | `43.4%` / `49.6 tok/s` | `36.74%` (`145,317/395,520`) | `7,319 sw / 13,095 MiB` | `0` leaks / `1` HTTP 503 |
| **B: `M19-R` `ccba81ce`** (no usage) | **HTTP 200** `36.6%` / `38.5 tok/s` | `44.6%` / `59.6 tok/s` (`reused=20,288`, `1.83 s`, **5.4x**) | `39.7%` (`+8.4 pp`) / `47.0 tok/s` | **`55.7%` (`+12.3 pp`) / `59.4 tok/s` (`+19.8%`)** | **`46.31%` (`+9.57 pp`)** | **`5,979 sw / 9,919 MiB` (`-24.3%`)** | `0 / 0`, `plan_rejects=0` |
| **C: `M19-R` `ccba81ce`** (fresh usage `windows=245`, `override_profile=1`, `4,218` waterfill slots) | **HTTP 200** `25.6%` / `33.7 tok/s` | `34.6%` / `46.1 tok/s` (`reused=20,288`, `2.09 s`) | **`46.7%` (`+15.4 pp`)** / `44.7 tok/s` | `53.6%` (`+10.2 pp`) / `57.0 tok/s` | **`46.89%` (`+10.15 pp`)** | `6,199 sw / 10,179 MiB` (`-22.3%`) | `0 / 0`, `plan_rejects=0` |
| **D: `M19-R` `ccba81ce`** (matured usage `windows=316`, `override_profile=1`, `4,160` waterfill slots) | **`87.1%` / `63.3 tok/s`** (`+11.5 pp` & `+23.4%` vs legacy tier `75.6% / 51.3`) | **`55.9%` / `77.7 tok/s`** (`reused=20,288`, `1.69 s`) | `38.8%` (`+7.5 pp`) / `47.6 tok/s` | `54.1%` (`+10.7 pp`) / `57.1 tok/s` | **`48.63%` (`+11.89 pp` vs `v0.4.3`, `+3.80 pp` vs legacy tier)** | `5,981 sw / 9,950 MiB` (`-24.0%`) | `0 / 0`, `plan_rejects=0` |
