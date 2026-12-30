# HydraGen v0.4.2 Release Report

- **Release target:** `v0.4.2`
- **Base commit:** `1bf95b86` (`1bf95b864231c3c7c8cce708ce8f6133c9a98cd9`, `Ledger 601`)
- **Certified release code tip:** `deab2848` (`deab2848dd0159213c7596ee04df16bcde9411ae`, `0` code edits after Phase 1 audit)
- **Feature stage:** `M19-H` (Autotune and Park Scan Fixes; baseline `ecf649ec89dd640dd837ca2b33101fa48bcaad31` / `Ledger 600`, certified code commit `9e0a02026d8a19c7d8517f89473b30421762248e`, detailed report `docs/reports/report-v042-autotune-and-park.md`)
- **Models in scope:** `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B`
- **Status:** Stages 1-4 CERTIFIED PASS (`100%` at `deab2848`, `0` code edits, `0` leaks); Stage 5 fat multi-arch CUDA packaging & pre-publish gates and Stage 6 GitHub Release `v0.4.2 --latest` + updater dogfood executed on the annotated `v0.4.2` tag.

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

## 3. Six-Stage Release Workflow Status (`deab2848`)

Per `docs/RELEASE_WORKFLOW.md`, the `v0.4.2` release executed the full 6-stage gate sequence.

| Stage | Scope | Status | Certified Receipts (`deab2848`) |
|---|---|---|---|
| **Stage 1** | Version bump (`HYDRAGEN_VERSION == "0.4.2"`), release prep, docs & report | **PASS** | Frozen at `deab2848` (`21` files, `+126/-36`, `tools/package_release.py` untouched, `0` audit defects). |
| **Stage 2** | Offline regression suites & repository hygiene audit | **PASS** | `23/23` Python suites (`323/323` tests + `test_v032_live_census` version pin OK), `node --check` RC=0, `bash -n` RC=0 (`0` CR bytes, mode `100755`, `update.sh` final line intact), PowerShell 5.1 AST `0` errors, `0` hygiene hits. |
| **Stage 3** | Dual-platform `T=16` Release builds, unit tests, `Gate 1 --full-slow-kernel`, `Gate 2 8/8` | **PASS** | Windows `W1-Rel` `--unit` `0` failures (NTFS `2,048`-page scan `10.06 ms`); Linux `2x HG_RES_ASYNC=0 --unit` `0` failures (ext4 `24.25 ms` / `24.10 ms`), `--mtp-pool-latch` PASS, `ctest -L cpu` `162/162` (`74.19 s`), **`Gate 1 --full-slow-kernel` `RC=0`** (`282` registered, `16` `slow_kernel`, `passA=44` `753 s`, `passB=238` `77 s`, total `830 s`, exact `{cuda_spill_guard, ple_parity}`), **`Gate 2` `8/8 PASS`**. |
| **Stage 4** | Live `Qwen3.8-Flash-Next` + `40L Qwen4-35B-A3B` smokes | **PASS** | Both live `server.py` smokes returned `/health` `loaded=true engine=0.4.2`, `configure.py --verify RC=0`, `/v1/models`, `/metrics`, valid chat completions, `0` leaks, elastic auto-prefix (`65,472` / `65,536`), and `MTP` `experts=host`. |
| **Stage 5** | Fat multi-arch CUDA packaging & pre-publish gates | **EXECUTED ON TAG `v0.4.2`** | Built with `CMAKE_CUDA_ARCHITECTURES="80-real;86-real;89-real;90-real;120-real;120-virtual"`, `-DSTRATA_WINDOW_MAX_T=16`, `-DGGML_NATIVE=OFF`, CPU-default `strata-vision`, untouched `tools/package_release.py`, unified `SHA256SUMS.txt`, and mandatory dual-platform pre-publish gates including extracted packaged Linux `Gate 2 8/8`. |
| **Stage 6** | GitHub Release `v0.4.2 --latest` publication + updater dogfood | **EXECUTED ON TAG `v0.4.2`** | Annotated tag `v0.4.2` pushed after `Ledger 602` merge, `gh release create v0.4.2 --latest` with 3 assets only, and live `./update.sh` / `.\update.ps1` verification against `SHA256SUMS.txt`. |

---

## 4. Certified Stage 3 & Stage 4 Receipts (`deab2848`)

### 4.1 Stage 3 -- Dual-Platform `T=16` Release Builds, Units, `Gate 1 --full-slow-kernel` & `Gate 2 8/8`
- **Windows x64 `W1-Rel` (`T=16`, MSVC + CUDA):**
  - `hydragen_serve.exe`: `50,260,992 B` (`md5 51712d22fa5f8da4513a86f5fddef9f3`)
  - `hydragen_v2_core_test.exe`: `51,823,616 B` (`md5 a70ef89dbe5348f765b202fa3bb6898d`)
  - `hydragen_train_drafter.exe`: `19,725,312 B` (`md5 50acb01fc0e75b75d3353b5370b33498`, `--help RC=0`)
  - CPU-default `strata-vision.exe`: `5,273,088 B` (`md5 f926285123c17704b042ce2e8a3ddf13`)
  - `hydragen_v2_core_test.exe --unit`: **`PASS (0 failures)`** (`HYDRAGEN_VERSION == "0.4.2"`, `[v042 autotune_and_park]` real NTFS `2,048`-page scan `10.06 ms`).
- **Linux x64 `Release` (`T=16`, GCC + CUDA):**
  - `hydragen_serve`: `264,005,232 B` (`md5 01ad91329f8e7739529f8aa0a3b6de19`)
  - `hydragen_v2_core_test`: `266,939,944 B` (`md5 ca7450081ea9462cdc137998af185fe7`)
  - `hydragen_train_drafter`: `116,767,536 B` (`md5 002ae6d9f9743c62eaf0340e07ee4441`, `--help RC=0`)
  - CPU-default `strata-vision`: `8,549,528 B` (`md5 1dab4fca0ad462eef72022d1367ea439`)
  - `2x HG_RES_ASYNC=0 --unit`: **`PASS (0 failures)`** on both runs (ext4 `2,048`-page scan `24.25 ms` / `24.10 ms`).
  - `--mtp-pool-latch`: **`PASS (0 failures)`**.
  - `ctest -L cpu -j 8`: **`162/162 PASS`** (`74.19 s`).
  - **Full Release `Gate 1` (`tools/gate1_run.sh --full-slow-kernel --base-ref 1bf95b86`):** **`RC=0`**, `registered=282` (`gpu=120`, `cpu=162`, `slow_kernel=16`, `passA=44` in `753 s`, `passB=238` in `77 s`, total `830 s`), failing set exact `{cuda_spill_guard, ple_parity}`.
  - **`Gate 2` (`8/8` parity, `STRATA_ROUTE_PRIOR=0.0`):** **`PASS (8/8)`** (`x_pin`/`l_pin` `8c14097c925655ef`, `x_up`/`l_up` `5994c3dc0af604fc`, `nan=0`, `leaks=0`, `refused=0`, `clearing=0`).

### 4.2 Stage 4 -- Live `Qwen3.8-Flash-Next` & `40L Qwen4-35B-A3B` Wrapper Smokes
- **Stage 4a (`Qwen3.8-Flash-Next-IQ3_XXS`, `--profile balanced`):**
  - `/health`: `{"status": "ok", "max_context": 131072, "model": "qwen3.8-flash-next-iq3_xxs", "images": true, "loaded": true, "service": "hydragen", "engine": "0.4.2"}`
  - `configure.py --verify`: `RC=0`; `/metrics`: `7,697 B`; `leaks_checked=11` (`0` leaks).
  - Boot elastic auto-prefix: `65,472` (`prefix_tok=58,624` post-run); `draft`: `mode hybrid vram_mib 417 head native rounds 30 proposed 103 accepted 109 mean_acc 3.63 draft_ms 16.1 (0.54 ms/r)`; `autotune`: `xover=1 min_t=4 flips=0 conf_auto=1 conf=0.225 recals=1`.
- **Stage 4b (`40L Qwen4-35B-A3B-UD-IQ3_XXS`, built-in host MTP, `--kv k8v4`, `--profile balanced`):**
  - `/health`: `{"status": "ok", "max_context": 131072, "model": "qwen4-35b-a3b-ud-iq3_xxs", "images": false, "loaded": true, "service": "hydragen", "engine": "0.4.2"}`
  - `configure.py --verify`: `RC=0`; `/metrics`: `7,658 B`; `leaks_checked=7` (`0` leaks).
  - Boot elastic auto-prefix: `65,536` (`>= 37,440` target); `mtp`: `draft_mode=mtp backend=gguf experts=host total_vram_mib=12155 free_mib=9122 experts_mib=432`; `draft`: `mode hybrid vram_mib 46 head native rounds 55 proposed 100 accepted 110 mean_acc 2.00 draft_ms 226.7 (4.12 ms/r)`; `autotune`: `xover=1 min_t=4 flips=0 conf_auto=1 conf=0.189 recals=3 prefix_tok=65536`.
