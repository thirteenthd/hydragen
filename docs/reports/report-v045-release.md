# HydraGen v0.4.5 Release Report

- **Release target:** `v0.4.5`
- **Base commit:** `580cdb37` (`580cdb3746ff5a52f75f518ea36cfadcfdd3825e`, `Ledger 607`)
- **Certified release code tip:** `9f0deb8b` (`9f0deb8bb949edc3c9d8040968a65b6d565f17f8`, `0` code edits after Stage 1-2 freeze)
- **Feature stage:** `M19-S` (StateIO Coherence, Idle-KV Reclaim, Live-EWMA Refill, Concurrent Prefill Cap, Safe Linux Arena Pin, and Runtime Host-RAM Elasticity; baseline `b8182948c1da6b01dea0cdf7b53377571f04de28` / `v0.4.4` / `Ledger 606`, certified code tip `4932b81b9f3e828c9eab2f58290ac0bef5211a8d`, detailed report `docs/reports/report-v045-stateio-and-tier-retention.md`)
- **Models in scope:** `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B`
- **Status:** Stages 1-4 CERTIFIED PASS (`100%` at `9f0deb8b`, `0` code edits, `0` leaks); Stage 5 fat multi-arch CUDA packaging & pre-publish gates and Stage 6 GitHub Release `v0.4.5 --latest` + updater rollout executed on the annotated `v0.4.5` tag.

---

## 1. Release Scope Off Ledger 607 (`580cdb37`)

`v0.4.5` builds directly on `v0.4.4` (`M19-R`) and ships Stage `M19-S`, closing five interacting multi-turn `StateIO` and expert-tier retention regressions while adding safe Linux direct-DMA arena pinning (`HG_ARENA_PIN_GIB=0`) under verified RAM headroom and closed-loop runtime `MemAvailable`/`ullAvailPhys` `StateIO` host-RAM elasticity.

| Pillar | Scope / Env Controls | Summary |
|---|---|---|
| **Pillar 1 + Addendum: `StateIO` coherence & runtime host-RAM elasticity** | `state_io_service.{hpp,cpp}`, `hg_env.hpp`, `hydragen_serve.cpp` (`--state-io-host-mib auto`, `HG_STATE_IO_HOST_MIB`, `HG_STATE_IO_MIN_FREE_RAM_MIB=8192`) | Eliminates multi-turn `StateIO` `0`-restore cliffs: `ck_adopt()` probes deep `StateIO` checkpoints (capped at `cap * page_tokens` with `state_io_reap` parity) even when a shallow shared-VRAM prefix hit exists; `state_io_adopt_resolved()` unifies `n_host == 0` and `n_host > 0` onto the M9-B fix 4 fundability law; `HostPagePool` pins live `RamManifest` pages and `evict_oldest_ram_manifest_for_space()` flushes evicted manifests + 100% of referenced pages (including `pages_dedup_host`) to `--park` disk while pinned; `lookup_prefix()` purges broken RAM manifests and falls through to `--park` disk; runtime closed-loop `MemAvailable`/`ullAvailPhys` elasticity probes every `500 ms` on spill/manifest boundaries (expanding up to `16,384`/`24,576 MiB` with `256 MiB` hysteresis, shrinking immediately in `64 MiB` steps on pressure with coherent disk eviction; explicit numeric pins remain strictly invariant). |
| **Pillar 2: Idle-slot KV reclamation before `ExpertCache` shrink** | `hydragen_serve.cpp` | Adds `reclaim_idle_slot_kv_for_vram()` inside `serve_ensure_vram_headroom()` (evicting refcount-0 cached KV and releasing parked chunks before shrinking `ExpertCache`) and unconditionally in `end_slot()` grow-back while preserving exact 7 `serve_ensure_vram_headroom(E, ` sites and M13 source-contract pins. |
| **Pillar 3: Live-EWMA borrow-tail refill** | `residency_service.{hpp,cpp}`, `model_core.{hpp,cpp}`, `bulk_prefill.cpp` | Adds `ResidencyService::build_live_ranking()` (`0.70*usage_ + 0.30*slow_ewma_`), `ModelCore::fill_expert_tier_with_ranking()`, and `host_expert_arena_bytes()`, wired into `try_grow_expert_tier()` and both `restore_expert_tier()` branches while preserving `plan_global`'s global size-classed `free_by_room` pool (`93.90%` / `78.34%` Gate 2 hit rate). |
| **Pillar 4: Concurrent `< 15.5 GB` prefill chunk cap** | `hg_env.hpp`, `hydragen_serve.cpp` (`HG_CONCURRENT_PREFILL_CHUNK_TOKENS=auto`) | Caps `BulkPrefillPass` chunk rows to `4,096` on `< 15,500 MiB` GPUs when `active_non_hold >= 2` while leaving solo runs and `>= 15,500 MiB` GPUs untouched. |
| **Pillar 5: Safe Linux direct-DMA arena pin & `--state-io-host-mib auto`** | `engine/tools/configure.py`, `test_v040_m19b_profiles_and_tuneup.py` | Emits Linux `HG_ARENA_PIN_GIB="0"` under `balanced`/`high-speed` when `eff_lock_ok && resolved_ram >= shard_mib + 16384` and `HG_HOST_EXPERT_MODE` is not user-pinned; manages `--state-io-host-mib auto` across profiles while preserving explicit numeric overrides. |

Non-change guarantee: `engine/src/kernels/cpu/pool.cpp` and `tools/package_release.py` have zero diff.

---

## 2. Certified Stage M19-S Receipts (`4932b81b`, Ledger 607)

| Gate | Platform / Target | Status | Certified Receipts (`4932b81b`) |
| --- | --- | --- | --- |
| Offline Python | `35/35` current-cut suites | **PASS** | `429/429` tests OK (including `test_v045_stateio_and_tier_retention.py` `10/10`), `0` failures, `0` hygiene hits |
| Build-Win / Unit-Win | Windows MSVC + CUDA (`W1-Rel`, `T=16`) | **PASS** | Clean build (`0` new MSVC warnings); `--mtp-pool-latch` PASS; `--unit` `0` failures (`[v045 stateio_and_tier_retention]` Parts `(a)-(d)` PASS) |
| Build-Lin / Unit-Lin | Linux GCC + CUDA (`Release`, `T=16`) | **PASS** | Clean build (`0` GCC warnings in M19-S production files; `hydragen_serve` md5 `9e5aa10429b0493b286ff11d922fd043`); `2x HG_RES_ASYNC=0 --unit` `0` failures; `--mtp-pool-latch` PASS; `ctest -L cpu` `162/162` PASS |
| Gate 1 | `tools/gate1_run.sh --base-ref b8182948` | **PASS** | `RC=0` (`282` labeled tests, exact `{cuda_spill_guard, ple_parity}`) |
| Gate 2 (`8/8`) | `hydragen_serve` (`STRATA_ROUTE_PRIOR=0.0`, Ledger 605 banks) | **PASS (`8/8`)** | Bit-exact `8/8` (`x_pin`/`l_pin` `ce221d263f0ae78e`, `x_up`/`l_up` `aee4757264436f52`, `nan=0`, `leaks=0`, `refused=0`, `clearing=0`, `plan_rejects=0`) |
| Stage 2.2 Live | 12 GB Linux `C=4` multi-turn `StateIO` restore + elasticity | **PASS** | `restores_host=6`, `pages_restored=24,252`, `bytes_h2d_mib=1302.6`, `pages_dedup_host=18,948`, Turn-2 reuse up to `21,696/21,748` in `1.62 s` (`7.3x` faster), live elastic `host_mib=3584`, concurrent `bulk_open=4096` rows vs `7168` solo, `16` grow-backs (`4912 -> 5924 MiB`), `checksum_fails=0`, `leaks=0` |

---

## 3. Six-Stage Release Workflow Status (`9f0deb8b`)

| Stage | Scope | Status | Certified Receipts (`9f0deb8b`) |
| --- | --- | --- | --- |
| **Stage 1** | Version bump (`HYDRAGEN_VERSION == "0.4.5"`), docs & report | **PASS** | Frozen at `9f0deb8b` (`24` files, `tools/package_release.py` and `pool.cpp` untouched, `0` code edits after freeze). |
| **Stage 2** | Offline regression suites & hygiene audit | **PASS** | `35/35` current-cut Python suites (`429/429` tests + `test_v032_live_census` version pin OK), `node --check` RC=0, `bash -n` RC=0 (`0` CR bytes, mode `100755`, `update.sh` final line intact), PowerShell 5.1 AST `0` errors, `0` hygiene hits. |
| **Stage 3** | Dual-platform `T=16` Release builds, `--unit`, `Gate 1 --full-slow-kernel`, `Gate 2 8/8` | **PASS** | Windows fat multi-arch `sm_80..120` `--unit` `0` failures (NTFS `2,048`-page scan `6.29 ms`); Linux `3/3` legacy `expert_cache` CTests (`0.63 s`), `2x HG_RES_ASYNC=0 --unit` `0` failures (ext4 `2,048`-page scan `24.60 ms` / `24.49 ms`), `--mtp-pool-latch` PASS, `ctest -L cpu` `162/162` (`72.85 s`), **`Gate 1 --full-slow-kernel` `RC=0`** (`282` registered, `16` `slow_kernel`, `passA=44` `768 s`, `passB=238` `75 s`, total `843 s`, exact `{cuda_spill_guard, ple_parity}`), **`Gate 2` `8/8 PASS`** on `Ledger 605` banks. |
| **Stage 4** | Live `Qwen3.8-Flash-Next` & `40L Qwen4-35B-A3B` wrapper smokes | **PASS** | Both live `server.py` smokes returned `/health` `loaded=true engine=0.4.5`, `configure.py --verify RC=0`, `/metrics`, valid chat completions, `0` leaks, elastic auto-prefix (`65,472` / `65,536`), and `MTP` `experts=host`. |
| **Stage 5** | Fat multi-arch CUDA packaging (`sm_80..120`, `T=16`) & pre-publish gates | **EXECUTED ON TAG `v0.4.5`** | Built with `CMAKE_CUDA_ARCHITECTURES="80-real;86-real;89-real;90-real;120-real;120-virtual"`, `-DSTRATA_WINDOW_MAX_T=16`, `-DGGML_NATIVE=OFF`, CPU-default `strata-vision`, untouched `tools/package_release.py`, unified `SHA256SUMS.txt`, and mandatory dual-platform pre-publish gates including extracted packaged Linux `Gate 2 8/8`. |
| **Stage 6** | `Ledger 608` merge, tag `v0.4.5`, GitHub Release `--latest`, live updater rollout | **EXECUTED ON TAG `v0.4.5`** | Annotated tag `v0.4.5` pushed after `Ledger 608` merge, `gh release create v0.4.5 --latest` with 3 assets only, and live `./update.sh` + `./tuneup.sh --profile balanced --engine-only` verification against `SHA256SUMS.txt`. |

---

## 4. Certified Stage 3 & Stage 4 Receipts (`9f0deb8b`)

### 4.1 Stage 3 -- Dual-Platform `T=16` Release Builds, Units, `Gate 1 --full-slow-kernel` & `Gate 2 8/8`
- **Windows x64 Fat Multi-Arch (`sm_80..120`, `T=16`, `-DGGML_NATIVE=OFF`, MSVC + CUDA):**
  - `hydragen_serve.exe`: `253,521,920 B` (`md5 9cc8e08233e709907c77e8996db03380`)
  - `hydragen_v2_core_test.exe`: `255,361,536 B` (`md5 71ef9040d108e97fffd2afc30e09dd7a`)
  - `hydragen_train_drafter.exe`: `109,914,112 B` (`md5 cc83f717faf2842557a83dd63f50c79c`, `--help RC=0`)
  - CPU-default `strata-vision.exe`: `5,274,112 B` (`md5 3b6d75e4028c45c028cc5fd65eded582`)
  - `--mtp-pool-latch`: **`PASS (0 failures)`**.
  - `hydragen_v2_core_test.exe --unit`: **`PASS (0 failures)`** (`HYDRAGEN_VERSION == "0.4.5"`, `[v045 stateio_and_tier_retention]` PASS, `[v044 rank_major_and_usage]` PASS, real NTFS `2,048`-page scan `6.29 ms`).
- **Linux x64 `Release` (`T=16`, GCC + CUDA):**
  - `hydragen_serve`: `264,059,536 B` (`md5 ad7d4fce9dd40aee79cc6a381b0119f8`)
  - `hydragen_v2_core_test`: `267,123,184 B` (`md5 3e676701d7f02f5415ad32acf548ae58`)
  - `hydragen_train_drafter`: `116,771,632 B` (`md5 c17249e1e840d01533f792b012b4b1b3`, `--help RC=0`)
  - CPU-default `strata-vision`: `8,549,528 B` (`md5 87c799f61fa043214a17274ed6885c9a`)
  - Legacy `expert_cache` CTests: **`3/3 PASS`** (`0.63 s`).
  - `2x HG_RES_ASYNC=0 --unit`: **`PASS (0 failures)`** on both runs (`[v045 stateio_and_tier_retention]` PASS, ext4 `2,048`-page scan `24.60 ms` / `24.49 ms`).
  - `--mtp-pool-latch`: **`PASS (0 failures)`**.
  - `ctest -L cpu -j 8`: **`162/162 PASS`** (`72.85 s`).
  - **Full Release `Gate 1` (`tools/gate1_run.sh --full-slow-kernel --base-ref 580cdb37`):** **`RC=0`**, `registered=282` (`gpu=120`, `cpu=162`, `slow_kernel=16`, `passA=44` in `768 s`, `passB=238` in `75 s`, total `843 s`), failing set exact `{cuda_spill_guard, ple_parity}`.
  - **`Gate 2` (`8/8` parity, `STRATA_ROUTE_PRIOR=0.0` on `Ledger 605` banks):** **`PASS (8/8)`** (`x_pin`/`l_pin` `ce221d263f0ae78eb8a3b361d610af68f185275164756e4aac7733c5e4ac474a`, `x_up`/`l_up` `aee4757264436f52d14f1d7dd10082f6ff8afaf69bf48786a5d5013b5f6dde30`, `n_T=128`, `nan=0`, `leaks=0`, `refused=0`, `clearing=0`).

### 4.2 Stage 4 -- Live `Qwen3.8-Flash-Next` & `40L Qwen4-35B-A3B` Wrapper Smokes
- **Stage 4a (`Qwen3.8-Flash-Next-IQ3_XXS`, `--profile balanced`):**
  - `/health`: `{"status": "ok", "max_context": 131072, "model": "qwen3.8-flash-next-iq3_xxs", "images": true, "loaded": true, "service": "hydragen", "engine": "0.4.5"}`
  - `configure.py --verify`: `RC=0`; `/metrics`: `7,701 B`; `leaks_checked=9` (`0` leaks).
  - Boot elastic auto-prefix: `65,472` (`prefix_tok=58,048` post-run); hybrid draft `mean_acc=4.40 (0.43 ms/r, 5 rollbacks)`.
- **Stage 4b (`40L Qwen4-35B-A3B-UD-IQ3_XXS`, built-in host MTP, `--kv k8v4`, `--profile balanced`):**
  - `/health`: `{"status": "ok", "max_context": 131072, "model": "qwen4-35b-a3b-ud-iq3_xxs", "images": false, "loaded": true, "service": "hydragen", "engine": "0.4.5"}`
  - `configure.py --verify`: `RC=0`; `/metrics`: `7,737 B`; `leaks_checked=9` (`0` leaks).
  - Boot elastic auto-prefix: `65,536` (`>= 37,440`); `mtp`: `draft_mode=mtp backend=gguf experts=host total_vram_mib=12155 free_mib=9122 experts_mib=432`; hybrid draft `draft_ms=3.47 ms/r`, `conf=0.189`.
