# HydraGen v0.4.4 Release Report

- **Release target:** `v0.4.4`
- **Base commit:** `4684a629` (`4684a629c8b8a7a92ba97a6aa4d51b74ab4aaaa3`, `Ledger 605`)
- **Feature stage:** `M19-R` (Rank-Major Residency and Usage Override; baseline `58422814c7e554a559e9b056b74b434e775b6d10` / `v0.4.3` / `Ledger 604`, certified code tip `ccba81ce27944e68a8f4aea3f6d67d7c0c4a640c`, detailed report `docs/reports/report-v044-rank-major-residency.md`)
- **Models in scope:** `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B`
- **Status:** Phase 1 in progress (pre-registered report off `4684a629`); Stages 1-2 PASS at prior certified tip `ccba81ce`, Stages 3-6 PENDING Phase 2 release certification.

---

## 1. Release Scope Off Ledger 605 (`4684a629`)

`v0.4.4` builds directly on `v0.4.3` (`M19-P`) and ships Stage `M19-R`, delivering four architectural pillars across interleaved `ExpertCache` ownership, full-tail usage ranking with rank-major water-filling, `ResidencyService` `adapt_law=1` `slow_ewma_` and hole-seating fixes, and matured usage override with Windows WDDM, `pre_decode`, `SpecPilot`, and `solo_multichunk` headroom guards.

| Pillar | Scope / Env Controls | Summary |
|---|---|---|
| **Pillar A: Interleaved `ExpertCache` ownership** | `expert_cache.{hpp,cpp}` | Adds `set_slot_layer_owners(...)`, `has_interleaved_layer_slots()`, `layer_slots(layer)`, and internal `slot_layers_`, `layer_slots_`, and `slot_occupied_` tables. Preserves `slot_layers_` across `close()`; `invalidate_residency_at_or_above(cap)` retains hot head slots per layer; `rewind_admission_cursors(...)` and `assign_slot(...)` skip occupied slots cleanly. Adds `if (base_ != nullptr) cudaDeviceSynchronize();` before `vmm_.reset()` in `ExpertCache::close()` (`28938a70`) to prevent WDDM `cuMemUnmap` races against async `open()` memsets. |
| **Pillar B: Full-tail usage ranking and rank-major water-filling** | `hg_env.hpp`, `model_core.{hpp,cpp}` (`HG_RANK_MAJOR_TIER=1`, `HG_USAGE_OVERRIDE_PROFILE=1`, `HG_USAGE_OVERRIDE_MIN_WINDOWS=64`, `HG_PCIE_WDDM_AUTO=0`) | Adds the four `M19-R` environment controls using case-insensitive `hg_env_bool_words`. Preserves all `n_layers * n_expert` pairs in `ModelCore::seed_ranking_from_usage(...)` (positive finite scores first per layer, prior-rank tie-break tail). Water-fills per-layer slot counts by marginal utility inside `open_expert_tier(...)` (capped at `wf_want = min(want, q * sum)` to preserve `VramPool` headroom on tight-VRAM GPUs) with hot-head floor first and interleaved tail ownership; `HG_RANK_MAJOR_TIER=0` restores legacy contiguous layer-major layout. Updates `warmup_expert_tier_slice(...)` to iterate `layer_slots(l)` under interleaved mode. |
| **Pillar C: `ResidencyService` `adapt_law=1` `slow_ewma_`, hole-seating, and interleaved fallback** | `residency_service.{hpp,cpp}` | Under `adapt_law == 1`, uses a single `Origin::Window`-only loop feeding both `usage_` and `slow_ewma_` so `Origin::Bulk` traffic cannot pollute long-horizon `slow_ewma_`. Scores post-shrink hole-seating candidates with `0.70f * u + 0.30f * sl` (falling back to zero when `fallback_ranking` is present and `s == 0.0f`), and updates the non-global fallback path to iterate `cache.layer_slots(L)` when `has_interleaved_layer_slots()` is true. |
| **Pillar D: Matured usage override, `pre_decode` drain, WDDM inert default, `SpecPilot` band, and `solo_multichunk` headroom** | `composition.cpp`, `hydragen_serve.cpp` | Guards Windows WDDM (`dprop.tccDriver == 0`) `--pcie-frac auto` as `wddm_inert` (`0 B` staging) unless `HG_PCIE_WDDM_AUTO` is explicitly enabled. Allows matured `expert-usage.bin` (`windows >= hg_usage_override_min_windows()`) to override `--expert-profile` when `hg_usage_override_profile_on()` is true, logging `override_profile=`. Drains borrowed residency (`ck_drain_res(E, "pre_decode")` + `pp_refresh_b(E)`) before first decode step, widens discrete-GPU `near_full_vram` with `(E.decode_hit_ewma >= 0.82 && E.sp_pool_ms_seen && E.sp_pool_ms_per_row_ewma < 2.2)`, and includes `solo_multichunk` (`active_non_hold < 2 && need + rem > want_open`) in the pre-`bulk_open` `(512 MiB + kv_need)` shrink. All 7 `serve_ensure_vram_headroom(E, ` guards remain intact. |

Non-change guarantee: `engine/src/kernels/cpu/pool.cpp` and `tools/package_release.py` have zero diff.

---

## 2. Prior Certified Stage M19-R Receipts (`ccba81ce`)

Stage `M19-R` completed full dual-platform build, unit, CPU, Gate 1, Gate 2, and live 12 GB GPU 4-arm certification prior to the `v0.4.4` release cut (full details in `docs/reports/report-v044-rank-major-residency.md`):

### 2.1 Stage 2.1 -- Build, Unit, CPU, Gate 1, and Gate 2 (`100% PASS`)

| Gate | Platform / Target | Status | Certified Receipts (`ccba81ce`) |
| --- | --- | --- | --- |
| Offline Python | `30/30` current-cut suites + `v032` pin | **PASS** | `403/403` tests + `test_v032_live_census` version pin OK, `0` failures, `0` hygiene hits |
| Build-Win / Unit-Win | Windows MSVC + CUDA (`W1-Rel`, `T=16`) | **PASS** | Clean build of `hydragen_serve.exe`, `hydragen_v2_core_test.exe`, `hydragen_train_drafter.exe`; `--unit` `0` failures (`[v044 rank_major_and_usage]` PASS, `[v043 spec_verify_and_residency]` PASS, NTFS `2,048`-page scan `5.71 ms`) |
| Build-Lin / Unit-Lin | Linux GCC + CUDA (`Release`, `T=16`, fat multi-arch) | **PASS** | `hydragen_serve` (`264,026,832 B`, `md5 d70bda21189a85a28be3f7e66d80320a`), `hydragen_v2_core_test` (`267,025,584 B`, `md5 28a0f5663f4efa1f40bdb049ef4d1ca6`), `hydragen_train_drafter` (`116,763,440 B`, `md5 089fe147be760eda7da030d680dad04f`, `--help RC=0`); `2x HG_RES_ASYNC=0 --unit` `0` failures + `--mtp-pool-latch` PASS |
| Legacy Cache & CPU Suite | `ctest` | **PASS** | `expert_cache_.*_test` `3/3` PASS (`0.62 s`); `ctest -L cpu -j 8` `162/162` PASS (`72.94 s`) |
| Gate 1 | `tools/gate1_run.sh --base-ref 58422814` | **PASS** | `RC=0` (`registered=282`, `passA=28` `125 s`, `passB=238` `75 s`, total `200 s`, exact `{cuda_spill_guard, ple_parity}`) |
| Gate 2 (`8/8`) | `hydragen_serve` (`STRATA_ROUTE_PRIOR=0.0`) | **PASS** | `8/8` PASS with `Ledger 605` re-anchored banks (`x_pin`/`l_pin` `ce221d263f0ae78e`, `x_up`/`l_up` `aee4757264436f52`, `n_T=128`, `nan=0`, `leaks=0`, `refused=0`, `clearing=0`, `plan_rejects=0`). Hit lift vs `v0.4.3`: `x_pin` `89.42% -> 93.90%` (`+4.48 pp`, `-35.1%` pool ms, `-70.6%` evictions), `x_up` `70.49% -> 78.34%` (`+7.85 pp`, `-35.9%` evictions). |

### 2.2 Stage 2.2 -- Live 12 GB GPU Multi-Turn `16K+` + Short-Reply 4-Arm Certification (`Qwen3.8-Flash-Next-IQ3_XXS`, `--profile balanced`)

Workload: `T1_16K_S24` (`20,320`-tok prompt -> `24`-tok JSON), `T2_MT_S24` (multi-turn `20,288`-tok prefix reuse -> `24`-tok JSON), `T3_THINK256` (`256`-tok `<think>` math+C++20), `T4_CPP256` (`256`-tok C++20 SPSC JSON).

| Arm | `T1_16K_S24` | `T2_MT_S24` | `T3_THINK256` | `T4_CPP256` | Session Hit Rate | Residency Churn | Leaks / Refused |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **A: `v0.4.3` baseline** (no usage) | HTTP 503 (`VramPool refused_budget`) | `29.5%` / `30.0 tok/s` (`reused=0`, `9.91 s`) | `31.3%` / `44.6 tok/s` | `43.4%` / `49.6 tok/s` | `36.74%` (`145,317/395,520`) | `7,319 sw / 13,095 MiB` | `0` leaks / `1` HTTP 503 |
| **B: `M19-R` `ccba81ce`** (no usage) | **HTTP 200** `36.6%` / `38.5 tok/s` | `44.6%` / `59.6 tok/s` (`reused=20,288`, `1.83 s`, **5.4x**) | `39.7%` (`+8.4 pp`) / `47.0 tok/s` | **`55.7%` (`+12.3 pp`) / `59.4 tok/s` (`+19.8%`)** | **`46.31%` (`+9.57 pp`)** | **`5,979 sw / 9,919 MiB` (`-24.3%`)** | `0 / 0`, `plan_rejects=0` |
| **C: `M19-R` `ccba81ce`** (fresh usage `windows=245`, `override_profile=1`, `4,218` waterfill slots) | **HTTP 200** `25.6%` / `33.7 tok/s` | `34.6%` / `46.1 tok/s` (`reused=20,288`, `2.09 s`) | **`46.7%` (`+15.4 pp`)** / `44.7 tok/s` | `53.6%` (`+10.2 pp`) / `57.0 tok/s` | **`46.89%` (`+10.15 pp`)** | `6,199 sw / 10,179 MiB` (`-22.3%`) | `0 / 0`, `plan_rejects=0` |
| **D: `M19-R` `ccba81ce`** (matured usage `windows=316`, `override_profile=1`, `4,160` waterfill slots) | **`87.1%` / `63.3 tok/s`** (`+11.5 pp` & `+23.4%` vs legacy tier `75.6% / 51.3`) | **`55.9%` / `77.7 tok/s`** (`reused=20,288`, `1.69 s`) | `38.8%` (`+7.5 pp`) / `47.6 tok/s` | `54.1%` (`+10.7 pp`) / `57.1 tok/s` | **`48.63%` (`+11.89 pp` vs `v0.4.3`, `+3.80 pp` vs legacy tier)** | `5,981 sw / 9,950 MiB` (`-24.0%`) | `0 / 0`, `plan_rejects=0` |

Summary vs `v0.4.3`: `+9.57..+11.89 pp` session hit lift, `-24.3%` peak residency churn reduction, `0` HTTP 503s (vs `1` in `v0.4.3`), and `87.1%` / `63.3 tok/s` matured `16K+` short-reply.

---

## 3. Six-Stage Release Workflow Status

Per `docs/RELEASE_WORKFLOW.md`, the `v0.4.4` release tracks the full 6-stage gate sequence.

| Stage | Scope | Status | Receipts / Next Action |
| --- | --- | --- | --- |
| **Stage 1** | Version bump (`HYDRAGEN_VERSION == "0.4.4"`), release prep, docs & report | **PASS** | Phase 1 lanes off `4684a629` (`Ledger 605`); `pool.cpp` and `package_release.py` untouched. |
| **Stage 2** | Offline regression suites & repository hygiene audit | **PASS** | Prior `M19-R` offline matrix `30/30` suites (`403/403` tests + `test_v032_live_census` OK) + Phase 1 doc/installer hygiene checks. |
| **Stage 3** | Dual-platform `T=16` Release builds, unit tests, `Gate 1 --full-slow-kernel`, `Gate 2 8/8` | **PENDING Phase 2** | Execute on frozen `v0.4.4` release candidate commit. |
| **Stage 4** | Live `Qwen3.8-Flash-Next` + `40L Qwen4-35B-A3B` smokes | **PENDING Phase 2** | Execute Stage 4a and Stage 4b smokes against Phase 2 Release binaries. |
| **Stage 5** | Fat multi-arch CUDA packaging & pre-publish gates | **PENDING Phase 2** | Build with `CMAKE_CUDA_ARCHITECTURES="80-real;86-real;89-real;90-real;120-real;120-virtual"`, `-DSTRATA_WINDOW_MAX_T=16`, `-DGGML_NATIVE=OFF`, CPU-default `strata-vision`, unified `SHA256SUMS.txt`. |
| **Stage 6** | GitHub Release `v0.4.4 --latest` publication + updater dogfood | **PENDING Phase 2** | Annotated tag `v0.4.4`, `gh release create v0.4.4 --latest`, and live `./update.sh` / `.\update.ps1` verification. |

---

## 4. Pre-Registered Stage 3 & Stage 4 Certification Placeholders

### 4.1 Stage 3 -- Dual-Platform `T=16` Release Builds, Units, `Gate 1 --full-slow-kernel` & `Gate 2 8/8`
- **Windows x64 `W1-Rel` (`T=16`, MSVC + CUDA):**
  - `hydragen_serve.exe`: `TBD`
  - `hydragen_v2_core_test.exe`: `TBD`
  - `hydragen_train_drafter.exe`: `TBD` (`--help RC=TBD`)
  - CPU-default `strata-vision.exe`: `TBD`
  - `hydragen_v2_core_test.exe --unit`: `PENDING` (expect `0` failures, `HYDRAGEN_VERSION == "0.4.4"`, `[v044 rank_major_and_usage]` PASS, `[v043 spec_verify_and_residency]` PASS).
- **Linux x64 `Release` (`T=16`, GCC + CUDA):**
  - `hydragen_serve`: `TBD`
  - `hydragen_v2_core_test`: `TBD`
  - `hydragen_train_drafter`: `TBD` (`--help RC=TBD`)
  - CPU-default `strata-vision`: `TBD`
  - `2x HG_RES_ASYNC=0 --unit`: `PENDING` (expect `0` failures on both runs).
  - `--mtp-pool-latch`: `PENDING` (expect `0` failures).
  - `ctest -L cpu -j 8`: `PENDING` (expect `162/162` PASS).
  - **Full Release `Gate 1` (`tools/gate1_run.sh --full-slow-kernel --base-ref 4684a629`):** `PENDING` (expect `RC=0`, exact `{cuda_spill_guard, ple_parity}`).
  - **`Gate 2` (`8/8` parity, `STRATA_ROUTE_PRIOR=0.0` on `Ledger 605` banks):** `PENDING` (expect `8/8` PASS matching `x_pin`/`l_pin` `ce221d263f0ae78e` and `x_up`/`l_up` `aee4757264436f52`, `nan=0`, `leaks=0`, `refused=0`, `clearing=0`).

### 4.2 Stage 4 -- Live `Qwen3.8-Flash-Next` & `40L Qwen4-35B-A3B` Wrapper Smokes
- **Stage 4a (`Qwen3.8-Flash-Next-IQ3_XXS`, `--profile balanced`):**
  - `/health`: `PENDING` (expect `"status": "ok"`, `"loaded": true`, `"engine": "0.4.4"`, `"images": true`).
  - `configure.py --verify`: `PENDING`; `/metrics`: `PENDING`; `leaks`: `PENDING` (expect `0`).
- **Stage 4b (`40L Qwen4-35B-A3B-UD-IQ3_XXS`, built-in host MTP, `--kv k8v4`, `--profile balanced`):**
  - `/health`: `PENDING` (expect `"status": "ok"`, `"loaded": true`, `"engine": "0.4.4"`, `"images": false`).
  - `configure.py --verify`: `PENDING`; `/metrics`: `PENDING`; `leaks`: `PENDING` (expect `0`).
  - `mtp`: `PENDING` (expect `draft_mode=mtp backend=gguf experts=host`).
