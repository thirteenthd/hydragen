# HydraGen v0.4.2 Release Report (Pre-Registered)

- **Release target:** `v0.4.2`
- **Base commit:** `1bf95b86` (`1bf95b864231c3c7c8cce708ce8f6133c9a98cd9`, `Ledger 601`)
- **Feature stage:** `M19-H` (Autotune and Park Scan Fixes; baseline `ecf649ec89dd640dd837ca2b33101fa48bcaad31` / `Ledger 600`, certified code commit `9e0a02026d8a19c7d8517f89473b30421762248e`, detailed report `docs/reports/report-v042-autotune-and-park.md`)
- **Models in scope:** `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B`
- **Status:** Stage `M19-H` CERTIFIED PASS (`100%` at `9e0a0202`, `0` leaks); Release Phase 2 Stages 3-6 pre-registered as `PENDING Release Phase 2`

---

## 1. Release Scope Off Ledger 601 (`1bf95b86`)

`v0.4.2` builds directly on `v0.4.1` (`M19-L`) and ships Stage `M19-H`, fixing five production regressions across autotuning, park directory startup, and UTF-8-BOM config handling.

| Item | Ledger / Commit | Summary |
|---|---|---|
| **Elastic `--prefix-cache-tokens auto`** | `Ledger 601` / `9e0a0202` | Added `v2_resolve_serve_auto_prefix_tokens(...)` and `refresh_auto_prefix_tokens(...)` to credit elastic expert-tier headroom at startup and slot exit. Resolves `[98,304, 131,072]` (64-token aligned) on 24 GB GPUs at `C <= 2`, honors `basin_spill_after` up to `65,536` on 12 GB `k8v4` (`>= 37,440..65,536`), holds `65,536` / `32,768` at `C == 3`, and shrinks cleanly inside `[16,384, hi_p]` under pressure, eliminating the `16,384` clamp. |
| **Active-Pool-Thread Gate (`HG_POOL_AUTO_TASKS=auto`)** | `Ledger 601` / `9e0a0202` | Added `hg_pool_auto_tasks_for_pool_threads(int64_t pool_threads)` in `engine/include/hydragen/hg_env.hpp` using `pool_->workers() + (pool_->host_works() ? 1 : 0)`. Returns `32` only when `pool_threads >= 16` and `0` below `16`; explicit numeric values remain respected. |
| **Solo `--specpilot auto`, `DraftConfAutotuner`, Crossover & `HG_MTP_MAX_STEPS`** | `Ledger 601` / `9e0a0202` | Added solo context-jump reset (`>= 2048` tokens), residency/miss-rate-scaled slope and floor, solo `sp_cool = 4` lockout disable, `DraftConfAutotuner::scheduler_cum_conf()` clamped to `[0.12, 0.25]`, high-VRAM `C=2` crossover guard (`0.85` vs `0.35`), and `hg_mtp_max_steps_cap(bool experts_in_vram)` (`2` host / `3` VRAM, explicit integer clamped `[1, 7]`). |
| **Metadata-First `StateIOService::index_park_dir()`** | `Ledger 601` / `9e0a0202` | Replaced per-page `fopen`/`fread` scanning in `pages/` with `parse_park_page_filename(...)` (`0`-`fopen` page scan + 1-page `PageFileHdr` spot-check on `uniq_pages.front()` per manifest). |
| **UTF-8-BOM-Tolerant `configure.py`** | `Ledger 601` / `9e0a0202` | Updated `read_text(...)` calls in `update_config_file`, `verify_server`, and `--check-env` doctor loading to `encoding="utf-8-sig"`. Writes remain clean BOM-free UTF-8. |

---

## 2. Prior Certified Stage M19-H Receipts (`9e0a0202`)

Stage `M19-H` completed full dual-platform build, unit, Gate 1, Gate 2, and live GPU certification prior to Release Phase 1 (full details in `docs/reports/report-v042-autotune-and-park.md`):

| Gate | Platform / Target | Result | Key Metrics |
| --- | --- | --- | --- |
| Offline Python Suites | 23 suites (`PYTHONPATH=engine`) | **PASS** | `23/23` suites (`323/323` tests, `0` failures), `py_compile` RC=0, `0` hygiene hits |
| Build-Win (`W1-Rel`, `T=16`) | Windows MSVC + CUDA | **PASS** | `hydragen_serve.exe` `50,260,992 B` (`md5 b898e6e4`), `hydragen_v2_core_test.exe` `51,823,616 B` (`md5 19f834d8`), `hydragen_train_drafter.exe` `19,725,312 B` (`md5 34b19e56`) |
| Unit-Win | `hydragen_v2_core_test.exe --unit` | **PASS** | `0` failures; `[v042 autotune_and_park]` NTFS 2,048-page `index_park_dir`: `5.86 ms` (`< 500 ms`) |
| Build-Lin (`Release`, `T=16`) | Linux GCC + CUDA | **PASS** | `hydragen_serve` `264,005,232 B` (`md5 ee635863`), `hydragen_v2_core_test` `266,939,944 B` (`md5 2f58d323`), `hydragen_train_drafter` `116,767,536 B` (`md5 5eb4170e`) |
| Unit-Lin | `2x HG_RES_ASYNC=0 --unit` + `--mtp-pool-latch` | **PASS** | `0` failures on both runs; ext4 2,048-page `index_park_dir`: `24.15 ms` / `24.61 ms` (`< 500 ms`) |
| CPU Suite | `ctest -L cpu -j 8` | **PASS** | `162/162` passed (`75.54 s`) |
| Gate 1 | `tools/gate1_run.sh --base-ref ecf649ec` | **PASS** | `RC=0`, `registered=282` (`gpu=120`, `cpu=162`, `passA=28`, `passB=238`, `192 s`), exact `{cuda_spill_guard, ple_parity}` |
| Gate 2 (8/8) | `hydragen_serve` (`md5 ee635863`) | **PASS** | `8/8` (`8c14097c925655ef` / `5994c3dc0af604fc`), `nan=0`, `leaks=0`, `refused=0`, `clearing=0` |
| Stage 2.2 Leg A | `Qwen3.8-Flash-Next-IQ3_XXS` (`--profile balanced` + `HG_POOL_AUTO_TASKS=auto`) | **PASS** | Boot `prefix=65472` (`59392` post-run), `12C` pool `auto_tasks -> 0`, Turn 2 `adopted=20160` (`prefill 435 ms`, `20x` speedup), `55.28`/`54.79 tok/s`, `drafts_offered/rounds=3.81`, `0` `sp_cool` starvation, `0` leaks |
| Stage 2.2 Leg B | `40L Qwen4-35B-A3B` built-in host MTP (`--kv k8v4`, `--profile balanced`) | **PASS** | Boot `prefix=65536` (`47168` at `2400` slots, both `>= 37440`); structured C++/JSON (`~50%` residency): `65.76 tok/s` vs `52.46 tok/s` pre-fix (`+25.4%`, `D_solo 8.46 -> 3.45 ms` `-59.2%`, `hybrid_chain_accepted=13/21`, beats `--drafter none` `65.60 tok/s`, `0` leaks); `<think>` prose: `65.87` vs `55.72 tok/s` (`+18.2%`, `0` leaks) |

---

## 3. Six-Stage Release Workflow Status (Pre-Registered)

Per `docs/RELEASE_WORKFLOW.md`, the `v0.4.2` release follows a 6-stage gate sequence.

| Stage | Scope | Status | Plan / Receipts |
|---|---|---|---|
| **Stage 1** | Version bump (`HYDRAGEN_VERSION == "0.4.2"`), release prep, docs & report | **IN PROGRESS (Release Phase 1)** | Offline no-build prep anchored to `1bf95b86` (`Ledger 601`). |
| **Stage 2** | Offline regression suites & repository hygiene audit | **IN PROGRESS (Release Phase 1)** | Installer/updater tests, `v0.4.2` autotune/park tests, pure ASCII and hygiene checks. |
| **Stage 3** | Dual-platform `T=16` Release builds, unit tests, `Gate 1 --full-slow-kernel`, `Gate 2 8/8` | **PENDING Release Phase 2** | Windows `W1-Rel` and Linux `Release` builds (`-DSTRATA_WINDOW_MAX_T=16 -DHYDRAGEN_V2_KERNELS=ON`), unit suites, `--mtp-pool-latch`, `ctest -L cpu`, `Gate 1 --full-slow-kernel`, `Gate 2 8/8`. |
| **Stage 4** | Live `Qwen3.8-Flash-Next` + `40L Qwen4-35B-A3B` smokes | **PENDING Release Phase 2** | Live `/health` (`loaded=true engine=0.4.2`), `/v1/models`, `/metrics`, and smoke completions on both models with `0` leaks. |
| **Stage 5** | Fat multi-arch CUDA packaging & pre-publish gates | **PENDING Release Phase 2** | `tools/package_release.py` with `CMAKE_CUDA_ARCHITECTURES="80-real;86-real;89-real;90-real;120-real;120-virtual"`, `-DSTRATA_WINDOW_MAX_T=16`, CPU-default `strata-vision`, `SHA256SUMS.txt`, and extracted packaged Linux `Gate 2 8/8`. |
| **Stage 6** | GitHub Release `v0.4.2 --latest` publication + updater dogfood | **PENDING Release Phase 2** | Annotated tag `v0.4.2`, `gh release create v0.4.2 --latest`, and live `./update.sh` / `.\update.ps1` dogfood verification against `SHA256SUMS.txt`. |

---

## 4. Pre-Registered Stage 3-6 Acceptance Criteria

### 4.1 Stage 3 -- Dual-Platform `T=16` Builds, Units, `Gate 1 --full-slow-kernel` & `Gate 2 8/8`
- Windows and Linux `Release` builds with `-DSTRATA_WINDOW_MAX_T=16` and `-DHYDRAGEN_V2_KERNELS=ON` succeed with zero warnings in touched TUs.
- `hydragen_v2_core_test --unit` exits `0` on both platforms; Linux `ctest -L cpu` and `--mtp-pool-latch` exit `0`.
- `Gate 1 --full-slow-kernel` exits `0` with no unexpected regressions beyond `{cuda_spill_guard, ple_parity}`.
- `Gate 2` passes `8/8` (`nan=0`, `leaks=0`, `clearing=0`).

### 4.2 Stage 4 -- Live `Qwen3.8-Flash-Next` & `40L Qwen4-35B-A3B` Smokes
- `Qwen3.8-Flash-Next`: `server.py` `/health` reports `"loaded": true` and `"engine": "0.4.2"`; `/v1/models` returns model ID and aliases; completion returns valid text with `0` leaks.
- `40L Qwen4-35B-A3B`: `server.py` `/health` reports `"loaded": true` and `"engine": "0.4.2"`; `/v1/models` returns model ID and aliases; completion returns valid text with `0` leaks; verify `--prefix-cache-tokens auto` avoids the `16,384` clamp and built-in host MTP honors `HG_MTP_MAX_STEPS`.

### 4.3 Stage 5 -- Fat Multi-Arch CUDA Packaging & Pre-Publish Gates
- Built with `CMAKE_CUDA_ARCHITECTURES="80-real;86-real;89-real;90-real;120-real;120-virtual"` and `-DSTRATA_WINDOW_MAX_T=16`.
- Packaged with `tools/package_release.py` (exit `0`), producing `hydragen-linux-cuda-x86_64.tar.gz`, `hydragen-windows-cuda-x86_64.zip`, and `SHA256SUMS.txt`.
- `BUILD_INFO.json` matches version `0.4.2`, git commit, `window_max_t: 16`, `cuda_architectures`, and binary/vision digests.
- Extracted packaged Linux binary passes `Gate 2 8/8` without any CUDA toolkit environment overrides.

### 4.4 Stage 6 -- GitHub Release `v0.4.2 --latest` & Updater Dogfood
- Annotated tag `v0.4.2` pushed after `main` merge.
- `gh release create v0.4.2 --latest` publishes only the platform archives and `SHA256SUMS.txt`.
- Live updater dogfood (`./update.sh` / `.\update.ps1`) fetches `v0.4.2`, verifies SHA-256 against `SHA256SUMS.txt`, preserves `hydragen.json` / `park-disk/` / `models/`, and passes `/health`.
