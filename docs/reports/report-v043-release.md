# HydraGen v0.4.3 Release Report

- **Release target:** `v0.4.3`
- **Base commit:** `5a47e8c3` (`5a47e8c3f389b4aa4ddf1be442e8b940f282d577`, `Ledger 603`)
- **Certified release code tip:** `3c0fb655` (`3c0fb6558e0bd3621c3493585d9abbf9a47b1b56`, `0` code edits after Stage 1-2 freeze)
- **Feature stage:** `M19-P` (Spec-Verify and Residency Fixes; baseline `55c975c453b6f118acd87c6e4b525817dc52980c` / `v0.4.2` / `Ledger 602`, certified code commit `0795f35fe7befdfbd24f3ebad1d307e9147e0997`, detailed report `docs/reports/report-v043-spec-verify-and-residency.md`)
- **Models in scope:** `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B`
- **Status:** Stages 1-4 CERTIFIED PASS (`100%` at `3c0fb655`, `0` code edits, `0` leaks); Stage 5 fat multi-arch CUDA packaging & pre-publish gates and Stage 6 GitHub Release `v0.4.3 --latest` + updater rollout executed on the annotated `v0.4.3` tag.

---

## 1. Release Scope Off Ledger 603 (`5a47e8c3`)

`v0.4.3` builds directly on `v0.4.2` (`M19-H`) and ships Stage `M19-P`, delivering four fixes across residency auto-cadence, solo speculative-verify PCIe offload, `SpecPilot` solo pricing, and hybrid CPU E-core pool recruitment, plus the Phase 2b cold-start polish (`0795f35f`).

| Item | Ledger / Commit | Summary |
|---|---|---|
| **Fix 1: Residency `auto_cadence` and steady-state hysteresis** | `Ledger 603` / `3626d668` + `0795f35f` | Gates forced `cadence = 1` on `cfg_.adapt_law > 0 && !cfg_.auto_cadence` so `--residency-epoch auto` honors `Burst 12` / `Normal 32` / `Quiet 64` cadences under default `adapt_law == 1` (preserving `cadence = 1` for Gate 2 and legacy callers when `auto_cadence == false`). Applies `steady_cap = max(16, budget / (2 * max(1, active_concurrency_)))` and `1.12f * victim + adapt_gain` hysteresis on non-transition rounds (bypassed on explicit `break_epoch()` refills). Phase 2b boots at `Burst 12` with `eff_max_swaps_ = max(768, 2 * max_swaps_per_epoch)`. |
| **Fix 2: Solo spec-verify PCIe offload, IMC guard, and `bw_cpu` calibration barrier** | `Ledger 603` / `fc4b9cb7` + `0795f35f` | Adds `bool spec_solo = false` to `compute_auto_pcie_num(...)`, switching the row gate to `spec_solo ? (window_rows > 8) : (window_rows >= 4)` while preserving `active_c >= 4`, `ext_busy`, `res_async_pending`, and `frac_max <= 0.0` guards. Adds barrier-synced `ready`/`go` atomics in `bw_cpu` calibration and empirical `ms/row` probe-off IMC contention guard (`pcie_dyn_cap_`, `pcie_ms_on_ewma_`, `pcie_ms_off_ewma_`, `pcie_win_was_probe_off_`). Phase 2b starts gently (`min(0.12, 0.5 * pcie_frac_max_)`, cap `min(0.16, pcie_frac_max_)`), probes every 4th eligible window while `pcie_off_samples_ < 2` (every 12th thereafter), and applies fast multiplicative `0.35x` backoff once `pcie_on_samples_ >= 3 && pcie_off_samples_ >= 1`. |
| **Fix 3: `near_full_vram` `SpecPilot` bypass and widened `max_dw` clamp** | `Ledger 603` / `e5973cbb` | Tightens solo bypass to `near_full_vram = E.decode_hit_ewma >= 0.93 && (!E.sp_pool_ms_seen || E.sp_pool_ms_per_row_ewma < 1.5)` for true `plan_solo` pricing on hybrid host-expert MoEs, and widens `max_dw` to `(0.08 + 1.60 * (1.0 - E.decode_hit_ewma)) * std::max(1.0, w1)` at both solo and multi recalibration sites. All 7 `serve_ensure_vram_headroom(E, ` guards remain intact. |
| **Fix 4: Hybrid CPU E-core pool recruitment (`HG_POOL_HYBRID_ECORES`)** | `Ledger 603` / `fc4b9cb7` | Adds `hg_pool_hybrid_ecores_on()` (default `true`/`1`/`auto`, opt-out via `0`/`off`/`false`/`no`) and `v2_resolve_hybrid_pool_open(...)` in `engine/include/hydragen/hg_env.hpp`. When `is_hybrid && e_cores > p_cores && explicit_threads <= 0 && affinity == Auto && !explicit_affinity_set && hybrid_ecores_on`, automatically recruits E-cores via `PoolAffinity::All` (`out_nw = 0`, `out_affinity_enum = All (2)`), while preserving `v2_resolve_pool_threads` and explicit `--pool-threads` / `HG_POOL_AFFINITY` overrides. |

Non-change guarantee: `engine/src/kernels/cpu/pool.cpp` and `tools/package_release.py` have zero diff.

---

## 2. Prior Certified Stage M19-P Receipts (`0795f35f`)

Stage `M19-P` completed full dual-platform build, unit, Gate 1, Gate 2, and live 12 GB GPU 4-arm A/B certification prior to the release cut (full details in `docs/reports/report-v043-spec-verify-and-residency.md`):

| Arm | Slots / Prefix | W1 Direct C++20/JSON | W2 `<think>` Reasoning | Residency (`ep / sw / copy_mb`) | `pcie_auto` (`active/gated`, `last`, `entries`) | Draft (`mean_acc`, `D_solo`, `rb`) | Leaks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Arm 1:** `v0.4.2` + `UD-Q4_K_XL` + `MTP` | `4,080` / `65,536` | `55.9 tok/s` (`136/261`) | `51.0 tok/s` (`120/257`) | `279 ep / 8,346 sw / 16,544 MiB` | `18/258`, `0/256`, `173` | `2.06`, `5.14 ms`, `170 rb` | `0` |
| **Arm 2 (`0795f35f` P2b):** `M19-P` + `UD-Q4_K_XL` + `MTP` | `4,080` / `65,536` | `54.9 tok/s` (`141/227`) | `54.1 tok/s` (`128/207`, `+6.1%`) | `12 ep / 3,699 sw / 7,400 MiB` (`-55.3%`) | `14/250`, `0/256`, `56` (`-97%`) | `2.14`, `5.46 ms`, `126 rb` | `0` |
| **Arm 3 (`1834e4ff`):** `M19-P` + `UD-IQ3_S` + `MTP` | `5,960` / `65,536` | `58.8 tok/s` (`137/261`, `+5.2%`) | `63.6 tok/s` (`142/229`, `+24.7%`) | `12 ep / 3,446 sw / 4,937 MiB` (`-70.2%`) | `14/241`, `0/256`, `123` | `2.22`, `5.20 ms`, `138 rb` | `0` |
| **Arm 4 (`1834e4ff`):** `M19-P` + `UD-IQ3_S` + `DFlash2` | `5,800` / `65,536` | `69.9 tok/s` (`173/292`, `+25.0%`) | `79.3 tok/s` (`185/283`, `+55.5%`) | `10 ep / 3,201 sw / 4,600 MiB` (`-72.2%`) | `13/163`, `0/256`, `173` | `3.36`, `1.83 ms`, `92 rb` | `0` |
| **Arm 4 (`0795f35f` P2b):** `M19-P` + `UD-IQ3_S` + `DFlash2` | `5,800` / `65,536` | `65.7 tok/s` (`165/314`, `+17.5%`) | `77.2 tok/s` (`184/295`, `+51.4%`) | `10 ep / 3,200 sw / 4,594 MiB` (`-72.2%`) | `6/179`, `0/256`, `18` | `3.16`, `1.35 ms`, `97 rb` | `0` |

---

## 3. Six-Stage Release Workflow Status (`3c0fb655`)

Per `docs/RELEASE_WORKFLOW.md`, the `v0.4.3` release executed the full 6-stage gate sequence.

| Stage | Scope | Status | Certified Receipts (`3c0fb655`) |
| --- | --- | --- | --- |
| **Stage 1** | Version bump (`HYDRAGEN_VERSION == "0.4.3"`), release prep, docs & report | **PASS** | Frozen at `3c0fb655` (`22` files, `tools/package_release.py` untouched, `0` code edits after freeze). |
| **Stage 2** | Offline regression suites & repository hygiene audit | **PASS** | `24/24` campaign Python suites (`299/299` tests + `test_v032_live_census` version pin OK), `node --check` RC=0, `bash -n` RC=0 (`0` CR bytes, mode `100755`, `update.sh` final line intact), PowerShell 5.1 AST `0` errors, `0` hygiene hits. |
| **Stage 3** | Dual-platform `T=16` Release builds, unit tests, `Gate 1 --full-slow-kernel`, `Gate 2 8/8` | **PASS** | Windows `W1-Rel` `--unit` `0` failures (NTFS `2,048`-page scan `5.69 ms`); Linux `2x HG_RES_ASYNC=0 --unit` `0` failures (ext4 `24.49 ms` / `24.51 ms`), `--mtp-pool-latch` PASS, `ctest -L cpu` `162/162` (`72.82 s`), **`Gate 1 --full-slow-kernel` `RC=0`** (`282` registered, `16` `slow_kernel`, `passA=44` `758 s`, `passB=238` `75 s`, total `833 s`, exact `{cuda_spill_guard, ple_parity}`), **`Gate 2` `8/8 PASS`**. |
| **Stage 4** | Live `Qwen3.8-Flash-Next` + `40L Qwen4-35B-A3B` smokes | **PASS** | Both live `server.py` smokes returned `/health` `loaded=true engine=0.4.3`, `configure.py --verify RC=0`, `/v1/models`, `/metrics`, valid chat completions, `0` leaks, elastic auto-prefix (`65,472` / `65,536`), and `MTP` `experts=host`. |
| **Stage 5** | Fat multi-arch CUDA packaging & pre-publish gates | **EXECUTED ON TAG `v0.4.3`** | Built with `CMAKE_CUDA_ARCHITECTURES="80-real;86-real;89-real;90-real;120-real;120-virtual"`, `-DSTRATA_WINDOW_MAX_T=16`, `-DGGML_NATIVE=OFF`, CPU-default `strata-vision`, untouched `tools/package_release.py`, unified `SHA256SUMS.txt`, and mandatory dual-platform pre-publish gates including extracted packaged Linux `Gate 2 8/8`. |
| **Stage 6** | GitHub Release `v0.4.3 --latest` publication + updater dogfood | **EXECUTED ON TAG `v0.4.3`** | Annotated tag `v0.4.3` pushed after `Ledger 604` merge, `gh release create v0.4.3 --latest` with 3 assets only, and live `./update.sh` / `.\update.ps1` verification against `SHA256SUMS.txt`. |

---

## 4. Certified Stage 3 & Stage 4 Receipts (`3c0fb655`)

### 4.1 Stage 3 -- Dual-Platform `T=16` Release Builds, Units, `Gate 1 --full-slow-kernel` & `Gate 2 8/8`
- **Windows x64 `W1-Rel` (`T=16`, MSVC + CUDA):**
  - `hydragen_serve.exe`: `50,262,528 B` (`md5 acee77434261471bc5cabc279b431158`)
  - `hydragen_v2_core_test.exe`: `51,840,000 B` (`md5 0f24faa1d8b3dc9d6027eb6571d3bfb7`)
  - `hydragen_train_drafter.exe`: `19,725,312 B` (`md5 e96d27058bb5a91a9dfd3270ec9982c2`, `--help RC=0`)
  - CPU-default `strata-vision.exe`: `5,273,088 B` (`md5 eab501353d780aa96eb273282c25679d`)
  - `hydragen_v2_core_test.exe --unit`: **`PASS (0 failures)`** (`HYDRAGEN_VERSION == "0.4.3"`, `[v043 spec_verify_and_residency]` PASS, real NTFS `2,048`-page scan `5.69 ms`).
- **Linux x64 `Release` (`T=16`, GCC + CUDA):**
  - `hydragen_serve`: `263,997,048 B` (`md5 befb5472613909181c517ab003bbb2b3`)
  - `hydragen_v2_core_test`: `266,961,576 B` (`md5 cefd11fd300a6fece124fdd9d8d2035a`)
  - `hydragen_train_drafter`: `116,763,440 B` (`md5 99b07978bd9f7eeb10e7f8a336137416`, `--help RC=0`)
  - CPU-default `strata-vision`: `8,549,528 B` (`md5 07e048ad0df96acf2b6f440bf35fd259`)
  - `2x HG_RES_ASYNC=0 --unit`: **`PASS (0 failures)`** on both runs (`[v043 spec_verify_and_residency]` PASS, ext4 `2,048`-page scan `24.49 ms` / `24.51 ms`).
  - `--mtp-pool-latch`: **`PASS (0 failures)`**.
  - `ctest -L cpu -j 8`: **`162/162 PASS`** (`72.82 s`).
  - **Full Release `Gate 1` (`tools/gate1_run.sh --full-slow-kernel --base-ref 5a47e8c3`):** **`RC=0`**, `registered=282` (`gpu=120`, `cpu=162`, `slow_kernel=16`, `passA=44` in `758 s`, `passB=238` in `75 s`, total `833 s`), failing set exact `{cuda_spill_guard, ple_parity}`.
  - **`Gate 2` (`8/8` parity, `STRATA_ROUTE_PRIOR=0.0`):** **`PASS (8/8)`** (`x_pin`/`l_pin` `8c14097c925655ef`, `x_up`/`l_up` `5994c3dc0af604fc`, `nan=0`, `leaks=0`, `refused=0`, `clearing=0`).

### 4.2 Stage 4 -- Live `Qwen3.8-Flash-Next` & `40L Qwen4-35B-A3B` Wrapper Smokes
- **Stage 4a (`Qwen3.8-Flash-Next-IQ3_XXS`, `--profile balanced`):**
  - `/health`: `{"status": "ok", "max_context": 131072, "model": "qwen3.8-flash-next-iq3_xxs", "images": true, "loaded": true, "service": "hydragen", "engine": "0.4.3"}`
  - `configure.py --verify`: `RC=0`; `/metrics`: `7,619 B`; `leaks_checked=7` (`0` leaks).
  - Boot elastic auto-prefix: `65,472` (`prefix_tok=58,944` post-run); hybrid draft `mean_acc=4.40 (0.56 ms/r, 5 rollbacks)`.
- **Stage 4b (`40L Qwen4-35B-A3B-UD-IQ3_XXS`, built-in host MTP, `--kv k8v4`, `--profile balanced`):**
  - `/health`: `{"status": "ok", "max_context": 131072, "model": "qwen4-35b-a3b-ud-iq3_xxs", "images": false, "loaded": true, "service": "hydragen", "engine": "0.4.3"}`
  - `configure.py --verify`: `RC=0`; `/metrics`: `7,747 B`; `leaks_checked=9` (`0` leaks).
  - Boot elastic auto-prefix: `65,536` (`>= 37,440`); `mtp`: `draft_mode=mtp backend=gguf experts=host total_vram_mib=12155 free_mib=9122 experts_mib=432`; hybrid draft `draft_ms=3.61 ms/r`, `conf=0.201`.
