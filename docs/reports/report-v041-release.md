# HydraGen v0.4.1 Release Certification Report

- **Release target:** `v0.4.1`
- **Base commit:** `770c2bd9` (`770c2bd9fa4863248a371bdb4c09216c7b339b35`, `origin/main` at `Ledger 599`)
- **Feature stage:** `M19-L` (Native `strata_dual_coda_loop_v1` Dual-Coda Loop Adapter; code tip `505a0073`, detailed report `docs/reports/report-v041-strata-loop-adapter.md`)
- **Models in scope:** `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B`
- **Status:** Stage 1/2 receipts from `M19-L` (`Ledger 599`) recorded; Phase 1 release branch docs pre-registered; Stages 3-6 PRE-REGISTERED (pending execution)

---

## 1. Release Scope Off Ledger 599 (`770c2bd9`)

`v0.4.1` builds directly on `v0.4.0` (`M13`-`M19`) and adds Stage `M19-L`: native support for `strata_dual_coda_loop_v1` dual-coda loop adapter checkpoints (`--loop-adapter`).

| Item | Ledger / Commit | Summary |
|---|---|---|
| **M19-L Native Loop Adapter** | `Ledger 599` / `770c2bd9` (code tip `505a0073`) | Native `strata_dual_coda_loop_v1` safetensors loader (CUDA-header-free public header, BF16 device weights, FP32 register accumulation, zero global mutable device scratch), host pre-folded mixer weights (`w1 = 1 + norm`, `g_sig = sigmoid(gate)`), host-transposed `mix_b_T` / `b_T`, fixed `kLoraScale = 0.25`, clamped `cd_omega` in `[0, 1]`, and sticky `</think>` (`248069`) coda modulation. |
| **Execution & Routing** | `505a0073` | Homogeneous `T=1` fast-skip bypass (bit-exact to stock unlooped `T=1`), `BulkPrefillPass` buffer planning with `pf_all_bypass` snapshot preservation, per-hook scratch for race-free Ping-Pong dual-stream execution, prefix-cache isolation across `T=1`/`T=N` and coda modes, and full `DFlash2` / built-in `MTP` compatibility. |
| **Serving & Config CLI** | `505a0073` | `--loop-adapter`, `--loop-passes 2|3`, `--loop-coda universal|compact`, `--loop-think-end-id`, `--loop-direct-t1` / `HG_LOOP_DIRECT_T1`; per-request `loop_passes` and `reasoning_effort: "none"` auto-`T=1` in `server.py` (HTTP `400` on invalid values); conditional `/health` loop fields; `configure.py --loop-adapter` / `--loop-passes` / `--loop-coda` / `--verify`. |

---

## 2. Prior Certified Stage 2.1 & 2.2 Receipts (`M19-L`, `505a0073`)

The feature stage `M19-L` passed full dual-platform build, unit, Gate 1, Gate 2, and live GPU certification prior to cutting the `v0.4.1` release branch (full matrix in `docs/reports/report-v041-strata-loop-adapter.md`):

### 2.1 Prior Stage 2.1 Dual-Platform Build, Unit Tests, Gate 1 & Gate 2
- **Windows MSVC Release (`W1-Rel`, `STRATA_WINDOW_MAX_T=16`, `sm_86`, `0` warnings in touched TUs):**
  - `hydragen_serve.exe`: `50,253,824 B`, `md5 ee4b36ee183683c7650792b66454acf5`
  - `hydragen_v2_core_test.exe`: `51,802,112 B`, `md5 9a9ea0694eaef28c08f14f5b6503432`
  - `hydragen_train_drafter.exe`: `19,725,312 B`, `md5 41e01722cdccf2084ff49999191e6a03`
  - `hydragen_v2_core_test.exe --unit`: **PASS (`0` failures)** including `[v041 strata_loop_adapter]` GPU FP32-ref parity and bit-exact bypass restore.
- **Linux GCC + NVCC Release (`STRATA_WINDOW_MAX_T=16`, `sm_86`, `0` warnings in touched TUs):**
  - `hydragen_serve`: `59,593,048 B`, `md5 ec9713fbe8fda4f1a170c68f8c8b900d`
  - `hydragen_v2_core_test`: `62,301,440 B`, `md5 bfa4f77e9a9f4a8f2a029bf95b91e686`
  - `hydragen_train_drafter`: `25,254,632 B`, `md5 b8defb445e7e09f7b4e7ff796378a814`
  - `2x HG_RES_ASYNC=0 hydragen_v2_core_test --unit`: **PASS (`0` failures)**; `--mtp-pool-latch`: **PASS (`RC=0`)**; `ctest -L cpu -j 8`: **PASS**.
  - **Gate 1 (`tools/gate1_run.sh` vs `b79533ac`):** **PASS (`RC=0`, partition `gpu^cpu=282`, wall `189 s`, failing set exact `{cuda_spill_guard, ple_parity}`)**.
  - **Gate 2 (`8/8`, `--loop-adapter` omitted):** **PASS (`8/8`)** -- `x_pin`/`l_pin` `8c14097c925655ef`, `x_up`/`l_up` `5994c3dc0af604fc`, `nan=0`, `leaks=0`, `clearing=0`, `G2_LOOP_STDERR_LINES=0`.

### 2.2 Prior Stage 2.2 Live `Qwen4-35B-A3B` + `Qwen4-35B-A3B-Loop.safetensors` Receipts
Official checkpoint metadata: `format=strata_dual_coda_loop_v1`, `core_layers=12..27`, `coda_layers=28..39`, `r_lora=128`, `r_mix=56`, `bypass_effort_off=true`, `tensor_count=289` (`140.5 MiB` on disk; `85 MiB` GPU resident at `T=2`, `117 MiB` at `T=3`).

- **Leg A (Stock `T=1` vs bypass `T=1`, `64` tok):** **PASS** (`64/64` bit-exact `33f6fd79dfb5b9eb`, `43.39` vs `42.47 tok/s`, `30,720 == 30,720` lookups, `0` leaks).
- **Leg B (`T=2` universal/compact, `T=3` universal, `DFlash2`/`MTP` hybrid):** **PASS** (`T=2 universal` `30.89 tok/s`, `dec_caps=1`; `T=2 compact` `30.71 tok/s`, distinct on chat; `T=3 universal` `24.17 tok/s`; `DFlash2` hybrid `95/133` `71.4%` at `52.49 tok/s`; built-in `MTP` hybrid `93/167` `55.7%` at `38.48 tok/s`; `0` leaks).
- **Leg C1 (`C=4` Ping-Pong, `96` tok):** **PASS** (all-bypass `96/96` bit-exact `56faaa4831774008`; mixed `[T=2, T=1, T=2, T=1]` `s0==s2` `584461ffaa2bad8b`, `s1==s3` `4843fb689344cf6e`, `pp_wins=95`, `graph_b_eager=0`, `0` leaks).
- **Leg C2 (Prefix-cache isolation, `>256` tok, 4 turns `T=1,T=1,T=2,T=2`):** **PASS** (`adopted=[0, 448, 0, 448]`, `t1_cached_eq=True`, `t2_cached_eq=True`, `0` leaks).
- **Leg C3 (Live `server.py` `/health` + HTTP 200/400 + `effort=off` auto-`T=1`):** **PASS** (`effort=none == loop_passes=1`, `loop_passes=2 != 1` on `effort=high`, `loop_passes=3` -> HTTP `400` across `/v1/chat/completions`, `/v1/responses`, `/v1/messages`).

---

## 3. Six-Stage Release Workflow Status (Pre-Registered)

Per `docs/RELEASE_WORKFLOW.md`, the `v0.4.1` release follows a 6-stage gate sequence. No builds, tags, pushes, or releases are executed during Phase 1 documentation prep.

| Stage | Scope | Status | Pre-Registered Plan / Receipts |
|---|---|---|---|
| **Stage 1** | Version bump (`HYDRAGEN_VERSION == "0.4.1"`), release prep, docs & report | **IN PROGRESS** | Phase 1 docs branch (`README.md`, `docs/TUNING.md`, `docs/AGENT_INSTALL.md`, `docs/reports/report-v041-release.md`); `tools/package_release.py` untouched. |
| **Stage 2** | Install/update pin tests & repository hygiene audit | **PENDING** | Offline Python suites (`test_hydragen_install_update_v022.py`, `test_v041_strata_loop_adapter.py`), pure ASCII / zero forbidden tokens / strict model-name hygiene check. |
| **Stage 3** | Dual-platform `T=16` Release builds, unit tests, Gate 1 & Gate 2 | **PRE-REGISTERED** | Windows & Linux `Release` builds (`-DSTRATA_WINDOW_MAX_T=16`) for `hydragen_serve`, `hydragen_v2_core_test`, `hydragen_train_drafter`, `strata-vision`; `--unit`, `--mtp-pool-latch`, `ctest -L cpu`, Gate 1, and Gate 2 (`8/8`). |
| **Stage 4** | Live `Qwen3.8-Flash-Next` + `40L Qwen4-35B-A3B` (`--loop-adapter`) smoke | **PRE-REGISTERED** | Live `/health`, `/v1/models`, and chat completion smoke on both `Qwen3.8-Flash-Next` and `40L Qwen4-35B-A3B` with `--loop-adapter`, verifying `effort=none` auto-`T=1` and `0` leaks. |
| **Stage 5** | Fat multi-arch CUDA packaging & extracted packaged Gate 2 (`8/8`) | **PRE-REGISTERED** | Untouched `tools/package_release.py` with `CMAKE_CUDA_ARCHITECTURES="80-real;86-real;89-real;90-real;120-real;120-virtual"`, `-DSTRATA_WINDOW_MAX_T=16`, CPU-default `strata-vision`, strict `SHA256SUMS.txt`, and Gate 2 (`8/8`) executed against the extracted packaged Linux binary. |
| **Stage 6** | GitHub Release `v0.4.1 --latest` & live updater dogfood | **PRE-REGISTERED** | Executed strictly after Stage 5 pre-publish gate exits `0`: `gh release create v0.4.1 --latest` with archives + `SHA256SUMS.txt`, followed by live `./update.sh` / `.\update.ps1` dogfood verification. |

---

## 4. Pre-Registered Stage 3-6 Acceptance Criteria

### 4.1 Stage 3 -- Dual-Platform `T=16` Builds, Units, Gate 1 & Gate 2
- Windows and Linux `Release` builds with `-DSTRATA_WINDOW_MAX_T=16` and `-DHYDRAGEN_V2_KERNELS=ON` succeed with zero warnings in touched TUs.
- `hydragen_v2_core_test --unit` exits `0` on both platforms; Linux `ctest -L cpu` and `--mtp-pool-latch` exit `0`.
- Gate 1 exits `0` with no unexpected regressions beyond `{cuda_spill_guard, ple_parity}`.
- Gate 2 passes `8/8` (`nan=0`, `leaks=0`, `clearing=0`).

### 4.2 Stage 4 -- Live `Qwen3.8-Flash-Next` & `40L Qwen4-35B-A3B` (`--loop-adapter`) Smoke
- `Qwen3.8-Flash-Next`: `server.py` `/health` reports `"loaded": true` and `"engine": "0.4.1"`; `/v1/models` returns model ID + aliases; completion returns valid text with `0` leaks.
- `40L Qwen4-35B-A3B` with `--loop-adapter`: `/health` reports `loop_adapter`, `loop_passes`, `loop_coda`, and `loop_direct_t1`; `reasoning_effort: "none"` auto-routes to `T=1`; `loop_passes=2` runs on reasoning requests; invalid `loop_passes` returns HTTP `400`; `0` leaks.

### 4.3 Stage 5 -- Fat Multi-Arch CUDA Packaging & Extracted Gate 2 (`8/8`)
- Built with `CMAKE_CUDA_ARCHITECTURES="80-real;86-real;89-real;90-real;120-real;120-virtual"` and `-DSTRATA_WINDOW_MAX_T=16`.
- Packaged with untouched `tools/package_release.py` (exit `0`), producing `hydragen-linux-cuda-x86_64.tar.gz`, `hydragen-windows-cuda-x86_64.zip`, and `SHA256SUMS.txt`.
- `BUILD_INFO.json` matches version `0.4.1`, git commit, `window_max_t: 16`, `cuda_architectures`, and binary/vision digests.
- Extracted packaged Linux binary passes Gate 2 (`8/8`) without any CUDA toolkit environment overrides.

### 4.4 Stage 6 -- GitHub Release `v0.4.1 --latest` & Updater Dogfood
- Annotated tag `v0.4.1` pushed after `main` merge.
- `gh release create v0.4.1 --latest` publishes only the platform archives and `SHA256SUMS.txt`.
- Live updater dogfood (`./update.sh` / `.\update.ps1`) fetches `v0.4.1`, verifies SHA-256 against `SHA256SUMS.txt`, preserves `hydragen.json` / `park-disk/` / `models/`, and passes `/health`.
