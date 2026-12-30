# HydraGen v0.4.3 Release Report

- **Release target:** `v0.4.3`
- **Base commit:** `5a47e8c3` (`5a47e8c3f389b4aa4ddf1be442e8b940f282d577`, `Ledger 603`)
- **Feature stage:** `M19-P` (Spec-Verify and Residency Fixes; baseline `55c975c453b6f118acd87c6e4b525817dc52980c` / `v0.4.2` / `Ledger 602`, certified code commit `0795f35fe7befdfbd24f3ebad1d307e9147e0997`, detailed report `docs/reports/report-v043-spec-verify-and-residency.md`)
- **Models in scope:** `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B`
- **Status:** Stages 1-2 IN PROGRESS (pre-registered release preparation); Stages 3-6 PENDING Release Phase 2.

---

## 1. Release Scope Off Ledger 603 (`5a47e8c3`)

`v0.4.3` builds directly on `v0.4.2` (`M19-H`) and ships Stage `M19-P`, delivering four fixes across residency auto-cadence, solo speculative-verify PCIe offload, `SpecPilot` solo pricing, and hybrid CPU E-core pool recruitment, plus the Phase 2b cold-start polish (`0795f35f`).

| Item | Ledger / Commit | Summary |
|---|---|---|
| **Fix 1: Residency `auto_cadence` and steady-state hysteresis** | `Ledger 603` / `3626d668` + `0795f35f` | Gates forced `cadence = 1` on `cfg_.adapt_law > 0 && !cfg_.auto_cadence` so `--residency-epoch auto` honors `Burst 12` / `Normal 32` / `Quiet 64` cadences under default `adapt_law == 1` (preserving `cadence = 1` for Gate 2 and legacy callers when `auto_cadence == false`). Applies `steady_cap = max(16, budget / (2 * max(1, active_concurrency_)))` and `1.12f * victim + adapt_gain` hysteresis on non-transition rounds (bypassed on explicit `break_epoch()` refills). Phase 2b boots at `Burst 12` with `eff_max_swaps_ = max(768, 2 * max_swaps_per_epoch)`. |
| **Fix 2: Solo spec-verify PCIe offload, IMC guard, and `bw_cpu` calibration barrier** | `Ledger 603` / `fc4b9cb7` + `0795f35f` | Adds `bool spec_solo = false` to `compute_auto_pcie_num(...)`, switching the row gate to `spec_solo ? (window_rows > 8) : (window_rows >= 4)` while preserving `active_c >= 4`, `ext_busy`, `res_async_pending`, and `frac_max <= 0.0` guards. Adds barrier-synced `ready`/`go` atomics in `bw_cpu` calibration and empirical `ms/row` probe-off IMC contention guard (`pcie_dyn_cap_`, `pcie_ms_on_ewma_`, `pcie_ms_off_ewma_`, `pcie_win_was_probe_off_`). Phase 2b starts gently (`min(0.12, 0.5 * pcie_frac_max_)`, cap `min(0.16, pcie_frac_max_)`), probes every 4th eligible window while `pcie_off_samples_ < 2` (every 12th thereafter), and applies fast multiplicative `0.35x` backoff once `pcie_on_samples_ >= 3 && pcie_off_samples_ >= 1`. |
| **Fix 3: `near_full_vram` `SpecPilot` bypass and widened `max_dw` clamp** | `Ledger 603` / `e5973cbb` | Tightens solo bypass to `near_full_vram = E.decode_hit_ewma >= 0.93 && (!E.sp_pool_ms_seen || E.sp_pool_ms_per_row_ewma < 1.5)` for true `plan_solo` pricing on hybrid host-expert MoEs, and widens `max_dw` to `(0.08 + 1.60 * (1.0 - E.decode_hit_ewma)) * std::max(1.0, w1)` at both solo and multi recalibration sites. All 7 `serve_ensure_vram_headroom(E, ` guards remain intact. |
| **Fix 4: Hybrid CPU E-core pool recruitment (`HG_POOL_HYBRID_ECORES`)** | `Ledger 603` / `fc4b9cb7` | Adds `hg_pool_hybrid_ecores_on()` (default `true`/`1`/`auto`, opt-out via `0`/`off`/`false`/`no`) and `v2_resolve_hybrid_pool_open(...)` in `engine/include/hydragen/hg_env.hpp`. When `is_hybrid && e_cores > p_cores && explicit_threads <= 0 && affinity == Auto && !explicit_affinity_set && hybrid_ecores_on`, automatically recruits E-cores via `PoolAffinity::All` (`out_nw = 0`, `out_affinity_enum = All (2)`), while preserving `v2_resolve_pool_threads` and explicit `--pool-threads` / `HG_POOL_AFFINITY` overrides. |

Non-change guarantee: `engine/src/kernels/cpu/pool.cpp` has zero diff versus `55c975c4`.

---

## 2. Prior Certified Stage M19-P Receipts (`0795f35f`)

Stage `M19-P` completed full dual-platform build, unit, Gate 1, Gate 2, and live GPU certification prior to Release Phase 1 (full details in `docs/reports/report-v043-spec-verify-and-residency.md`):

| Gate | Platform / Target | Result | Key Metrics |
| --- | --- | --- | --- |
| Offline Python Suites | `24` campaign suites (`PYTHONPATH=engine`) | **PASS** | `24/24` suites (`299/299` tests, `0` failures), `test_v032_live_census` version pin OK, `0` hygiene hits |
| Build-Win (`W1-Rel`, `T=16`) | Windows MSVC + CUDA | **PASS** | `hydragen_serve.exe` `50,262,528 B` (`md5 677343024052c9a8c8decdb2e9b9899d`), `hydragen_v2_core_test.exe` `51,840,000 B` (`md5 af2a4f20a140e09234ea89a5b5e105df`), `hydragen_train_drafter.exe` `19,725,312 B` (`md5 e15e570fc66f533aee4c4817de352ced`, `--help RC=0`) |
| Unit-Win | `hydragen_v2_core_test.exe --unit` | **PASS** | `0` failures; `[v043 spec_verify_and_residency]` PASS; `[m6win4 pool_threads]` PASS; NTFS `2,048`-page scan `5.81 ms` |
| Build-Lin (`Release`, `T=16`) | Linux GCC + CUDA (fat multi-arch) | **PASS** | `hydragen_serve` `264,005,240 B` (`md5 b26c2647beaab23ebc3c3e0da8f832ef`), `hydragen_v2_core_test` `266,965,672 B` (`md5 c7edf32997341a07b437e4962ac533ef`), `hydragen_train_drafter` `116,767,536 B` (`md5 8af499bf597b36604f02e9d404157e71`, `--help RC=0`) |
| Unit-Lin | `2x HG_RES_ASYNC=0 --unit` + `--mtp-pool-latch` | **PASS** | `0` failures on both `--unit` runs (`[v043 spec_verify_and_residency]` PASS) and `--mtp-pool-latch` PASS |
| CPU Suite | `ctest -L cpu -j 8` | **PASS** | `162/162` passed (`72.85 s`) |
| Gate 1 | `tools/gate1_run.sh --base-ref 55c975c4` | **PASS** | `RC=0`, `registered=282` (`gpu=120`, `cpu=162`, `passA=28` `118 s`, `passB=238` `75 s`, total `193 s`), exact `{cuda_spill_guard, ple_parity}` |
| Gate 2 (8/8) | `hydragen_serve` (`md5 b26c2647`) | **PASS** | `8/8` (`x_pin`/`l_pin` `8c14097c925655ef`, `x_up`/`l_up` `5994c3dc0af604fc`), `nan=0`, `leaks=0`, `refused=0`, `clearing=0` |

### Live 12 GB Linux RTX 3060 / 12-Core Zen 3 4-Arm A/B Receipts (`STRATA_ROUTE_PRIOR=0.0`, `--profile balanced`, `0` Leaks)

Matched deterministic (`temperature=0`, `256`-token) Workload 1 (Direct C++20/JSON, `reasoning_effort=none`) and Workload 2 (`<think>` Reasoning) on `40L Qwen4-35B-A3B` (`--kv k8v4`, fresh per-arm `expert-usage.bin` and `park-disk`):

| Arm | Slots / Prefix | W1 Direct C++20/JSON | W2 `<think>` Reasoning | Residency (`ep / sw / copy_mb`) | `pcie_auto` (`active/gated`, `last`, `entries`) | Draft (`mean_acc`, `D_solo`, `rb`) | Leaks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Arm 1:** `v0.4.2` + `UD-Q4_K_XL` + `MTP` | `4,080` / `65,536` | `55.9 tok/s` (`136/261`) | `51.0 tok/s` (`120/257`) | `279 ep / 8,346 sw / 16,544 MiB` | `18/258`, `0/256`, `173` | `2.06`, `5.14 ms`, `170 rb` | `0` |
| **Arm 2 (`1834e4ff`):** `M19-P` + `UD-Q4_K_XL` + `MTP` | `4,080` / `65,536` | `50.0 tok/s` (`129/248`) | `60.2 tok/s` (`145/218`, `+18.0%`) | `12 ep / 3,692 sw / 7,391 MiB` (`-55.3%`) | `125/134`, `0/256`, `1,838` | `2.18`, `5.19 ms`, `141 rb` | `0` |
| **Arm 2 (`0795f35f` P2b):** `M19-P` + `UD-Q4_K_XL` + `MTP` | `4,080` / `65,536` | `54.9 tok/s` (`141/227`, `+9.8%` vs `1834e4ff`) | `54.1 tok/s` (`128/207`, `+6.1%` vs `v0.4.2`) | `12 ep / 3,699 sw / 7,400 MiB` (`-55.3%`) | `14/250`, `0/256`, `56` (`-97%`) | `2.14`, `5.46 ms`, `126 rb` | `0` |
| **Arm 3 (`1834e4ff`):** `M19-P` + `UD-IQ3_S` + `MTP` | `5,960` / `65,536` | `58.8 tok/s` (`137/261`, `+5.2%`) | `63.6 tok/s` (`142/229`, `+24.7%`) | `12 ep / 3,446 sw / 4,937 MiB` (`-70.2%`) | `14/241`, `0/256`, `123` | `2.22`, `5.20 ms`, `138 rb` | `0` |
| **Arm 4 (`1834e4ff`):** `M19-P` + `UD-IQ3_S` + `DFlash2` | `5,800` / `65,536` | `69.9 tok/s` (`173/292`, `+25.0%`) | `79.3 tok/s` (`185/283`, `+55.5%`) | `10 ep / 3,201 sw / 4,600 MiB` (`-72.2%`) | `13/163`, `0/256`, `173` | `3.36`, `1.83 ms`, `92 rb` | `0` |
| **Arm 4 (`0795f35f` P2b):** `M19-P` + `UD-IQ3_S` + `DFlash2` | `5,800` / `65,536` | `65.7 tok/s` (`165/314`, `+17.5%`) | `77.2 tok/s` (`184/295`, `+51.4%`) | `10 ep / 3,200 sw / 4,594 MiB` (`-72.2%`) | `6/179`, `0/256`, `18` | `3.16`, `1.35 ms`, `97 rb` | `0` |

Key takeaways: `UD-Q4_K_XL` residency churn drops `-55.3%` (`16,544 -> 7,400 MiB`) while Phase 2b collapses `pcie_auto` active windows `125 -> 14` (`1,838 -> 56` entries, `-97%`); `UD-IQ3_S + MTP` reaches `58.8 / 63.6 tok/s` (`-70.2%` churn); `UD-IQ3_S + DFlash2` reaches `65.7-69.9 / 77.2-79.3 tok/s` (`-72.2%` churn) with `0` leaks across all arms.

---

## 3. Pre-Registered Six-Stage Release Workflow Status

Per `docs/RELEASE_WORKFLOW.md`, the `v0.4.3` release executes the full 6-stage gate sequence.

| Stage | Scope | Status | Acceptance Criteria / Notes |
| --- | --- | --- | --- |
| **Stage 1** | Version bump (`HYDRAGEN_VERSION == "0.4.3"`), release prep, docs & report | **IN PROGRESS** | Lane 2 updates `README.md`, `docs/TUNING.md`, `docs/AGENT_INSTALL.md`, and pre-registers `docs/reports/report-v043-release.md`; version bump pinned by Release Lane 1 (`tools/package_release.py` untouched). |
| **Stage 2** | Offline regression suites & repository hygiene audit | **PENDING** | All offline Python suites pass (`test_hydragen_install_update_v022.py` README pins, version pin checks), `0` non-ASCII / CJK / forbidden-token hygiene hits, shell/PowerShell syntax checks clean. |
| **Stage 3** | Dual-platform `T=16` Release builds, unit tests, `Gate 1 --full-slow-kernel`, `Gate 2 8/8` | **PENDING Release Phase 2** | Windows `W1-Rel` `--unit` `0` failures; Linux `2x HG_RES_ASYNC=0 --unit` + `--mtp-pool-latch` `0` failures; `ctest -L cpu` `162/162`; `Gate 1 --full-slow-kernel` `RC=0` with exact `{cuda_spill_guard, ple_parity}`; `Gate 2` `8/8 PASS` (`nan=0`, `leaks=0`, `refused=0`, `clearing=0`). |
| **Stage 4** | Live `Qwen3.8-Flash-Next` + `40L Qwen4-35B-A3B` smokes | **PENDING Release Phase 2** | Live `server.py` smokes report `/health` `loaded=true engine=0.4.3`, `configure.py --verify RC=0`, `/v1/models`, `/metrics`, valid chat completions, and `0` leaks. |
| **Stage 5** | Fat multi-arch CUDA packaging & pre-publish gates | **PENDING Release Phase 2** | Build with `CMAKE_CUDA_ARCHITECTURES="80-real;86-real;89-real;90-real;120-real;120-virtual"`, `-DSTRATA_WINDOW_MAX_T=16`, `-DGGML_NATIVE=OFF`, CPU-default `strata-vision`, unified `SHA256SUMS.txt`, and extracted packaged Linux `Gate 2 8/8`. |
| **Stage 6** | GitHub Release `v0.4.3 --latest` publication + updater dogfood | **PENDING Release Phase 2** | Annotated tag `v0.4.3` pushed after ledger merge, `gh release create v0.4.3 --latest` with 3 assets only, and live `./update.sh` / `.\update.ps1` verification against `SHA256SUMS.txt`. |

---

## 4. Stage 3 & Stage 4 Acceptance Criteria (PENDING Release Phase 2)

- **Stage 3 (`PENDING Release Phase 2`):**
  - Windows x64 `W1-Rel` (`T=16`, MSVC + CUDA): `hydragen_serve.exe`, `hydragen_v2_core_test.exe`, `hydragen_train_drafter.exe` (`--help RC=0`), CPU-default `strata-vision.exe`, and `--unit` `0` failures (`HYDRAGEN_VERSION == "0.4.3"`, `[v043 spec_verify_and_residency]` PASS).
  - Linux x64 `Release` (`T=16`, GCC + CUDA): `hydragen_serve`, `hydragen_v2_core_test`, `hydragen_train_drafter` (`--help RC=0`), CPU-default `strata-vision`, `2x HG_RES_ASYNC=0 --unit` `0` failures, `--mtp-pool-latch` PASS, `ctest -L cpu -j 8` `162/162`, `Gate 1 --full-slow-kernel --base-ref 5a47e8c3` `RC=0` (exact `{cuda_spill_guard, ple_parity}`), and `Gate 2` `8/8 PASS`.
- **Stage 4 (`PENDING Release Phase 2`):**
  - Stage 4a (`Qwen3.8-Flash-Next-IQ3_XXS`, `--profile balanced`): `/health` reports `engine="0.4.3"`, `loaded=true`, `configure.py --verify RC=0`, `0` leaks.
  - Stage 4b (`40L Qwen4-35B-A3B-UD-IQ3_XXS`, built-in host MTP, `--kv k8v4`, `--profile balanced`): `/health` reports `engine="0.4.3"`, `loaded=true`, `configure.py --verify RC=0`, `0` leaks.
