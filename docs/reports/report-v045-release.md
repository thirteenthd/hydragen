# HydraGen v0.4.5 Release Report

- **Release target:** `v0.4.5`
- **Base commit:** `580cdb37` (`580cdb3746ff5a52f75f518ea36cfadcfdd3825e`, `Ledger 607`)
- **Feature stage:** `M19-S` (StateIO Coherence, Idle-KV Reclaim, Live-EWMA Refill, Concurrent Prefill Cap, Safe Linux Arena Pin, and Runtime Host-RAM Elasticity; baseline `b8182948c1da6b01dea0cdf7b53377571f04de28` / `v0.4.4` / `Ledger 606`, certified code tip `4932b81b9f3e828c9eab2f58290ac0bef5211a8d`, detailed report `docs/reports/report-v045-stateio-and-tier-retention.md`)
- **Models in scope:** `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B`
- **Status:** Stage 1-2 offline certification COMPLETE; Stage 3-6 dual-platform release builds, `--full-slow-kernel` Gate 1, Gate 2 `8/8`, live smokes, fat multi-arch packaging, and GitHub Release publication pending execution on this branch.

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

## 3. Six-Stage Release Workflow Status

| Stage | Scope | Status | Receipts |
| --- | --- | --- | --- |
| **Stage 1** | Version bump (`HYDRAGEN_VERSION == "0.4.5"`), docs & report | **PASS** | Exact 24-file fence (`23 M + 1 A`), `pool.cpp` and `tools/package_release.py` untouched. |
| **Stage 2** | Offline regression suites & hygiene audit | **PENDING** | 35/35 current-cut suites, `bash -n`, PowerShell 5.1 AST, `node --check`, 0 hygiene hits. |
| **Stage 3** | Dual-platform `T=16` Release builds, `--unit`, `Gate 1 --full-slow-kernel`, `Gate 2 8/8` | **PENDING** | Windows + Linux `T=16` builds, `--full-slow-kernel` Gate 1 (`282` registered), Gate 2 `8/8`. |
| **Stage 4** | Live `Qwen3.8-Flash-Next` & `40L Qwen4-35B-A3B` wrapper smokes | **PENDING** | `/health` `engine=0.4.5`, `configure.py --verify RC=0`, `/metrics`, `0` leaks. |
| **Stage 5** | Fat multi-arch CUDA packaging (`sm_80..120`, `T=16`) & pre-publish gates | **PENDING** | Linux `.tar.gz`, Windows `.zip`, unified `SHA256SUMS.txt`, extracted packaged `Gate 2 8/8`. |
| **Stage 6** | `Ledger 608` merge, tag `v0.4.5`, GitHub Release `--latest`, live updater rollout | **PENDING** | Exact 3 assets published + live updater verification. |
