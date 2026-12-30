# HydraGen v0.4.1 Stage M19-L Report: Native Strata Dual-Coda Loop Adapter

## Release Target and Scope

- **Release target:** `v0.4.1`, Stage `M19-L` (Native `strata_dual_coda_loop_v1` Dual-Coda Loop Adapter)
- **Base commit:** `b79533ac` (Phase 1 frozen tip: `5f680cc5`; Phase 2 certified code tip: `505a0073`)
- **Version pin:** `HYDRAGEN_VERSION == "0.4.0"` preserved untouched in `engine/CMakeLists.txt` during the feature stage
- **Status:** Phase 1 audited (0 defects) and Phase 2 dual-platform + live `Qwen4-35B-A3B` GPU certification PASS (`100%`)

## Exact 12-File Fence

| Lane | Status | File |
| --- | --- | --- |
| Wave 1 Lane 1 | NEW | `engine/include/hydragen/strata_loop_adapter.hpp` |
| Wave 1 Lane 1 | NEW | `engine/src/hydragen/strata_loop_adapter.cu` |
| Wave 1 Lane 1 | MOD | `engine/cmake/hydragen_v2.cmake` |
| Wave 1 Lane 2 | MOD | `engine/include/hydragen/composition.hpp` |
| Wave 1 Lane 2 | MOD | `engine/src/hydragen/composition.cpp` |
| Wave 1 Lane 2 | MOD | `engine/src/hydragen/bulk_prefill.cpp` |
| Wave 1 Lane 3 | MOD | `engine/src/hydragen/hydragen_serve.cpp` |
| Wave 1 Lane 3 | MOD | `engine/serve/server.py` |
| Wave 1 Lane 3 | MOD | `engine/tools/configure.py` |
| Wave 2 Lane 4 | MOD | `engine/src/hydragen/hydragen_v2_core_test.cpp` |
| Wave 2 Lane 4 | NEW | `engine/serve/test_v041_strata_loop_adapter.py` |
| Wave 2 Lane 4 | NEW | `docs/reports/report-v041-strata-loop-adapter.md` |

## Mathematical and Architectural Contract

1. **Format and storage (`strata_dual_coda_loop_v1`):**
   - Public header `engine/include/hydragen/strata_loop_adapter.hpp` is 100% CUDA-header-free (`#include <cuda...>` / `<cublas...>` prohibited).
   - Loader parses safetensors header JSON, validates `format`, `core_layers`, `coda_layers` (`coda_start == core_end`), `r_lora`, `r_mix`, `bypass_effort_off`, tensor shapes, dtypes (`BF16`/`F16`/`F32`), and bounds.
   - Weights reside on device in BF16 with FP32 register accumulation inside all kernels.
   - Zero global mutable `__device__` scratch buffers or static device pointers: every mutable buffer is caller-owned and passed per call.

2. **Host pre-folds and scaling laws:**
   - Cross-pass mixer norm weights are pre-folded on host as `w1 = 1.0f + norm`.
   - Cross-pass mixer gate weights are pre-folded on host as `g_sig = sigmoid(gate)`.
   - `mix_b` and LoRA `b` matrices are host-transposed into `mix_b_T` and `b_T` for coalesced GPU reads.
   - Fixed LoRA scaling `kLoraScale = 0.25f`.
   - Per-coda-layer `meta.cd_omega` is clamped on host to `[0.0f, 1.0f]` and passed by value to the kernel.

3. **Execution and routing laws:**
   - Sticky `</think>` token ID `248069` switches coda rows to `cd_omega`-scaled modulation (`flag > 0.5f`).
   - Bypass rows (`flag < 0.0f`) receive exact `0.0f` LoRA delta and are restored from `R_m0` bit-identically.
   - `materialize_after` / `pending_before` keep residual materialization minimal across looped visits.
   - `loop_tap_pass` (`strata_loop_is_tap_visit`) selects pass `0` when `all_bypass=true`, else `num_passes - 1` for core layers.
   - `BulkPrefillPass` plans loop buffers inside `pf_plan_buffers` (`kPfPersist` state + `loop_dn` aliased into `kPfQsa`).
   - `CompositionHook` allocates loop scratch per hook so Ping-Pong dual-stream execution is race-free.
   - Fast homogeneous `T=1` skip bypasses recurrent mixer/LoRA launches when all rows in the window are bypass.
   - `slot_prefix_seed` isolates prefix-cache entries between `T=1` and `T=N` (and across coda modes / adapter digests).

4. **Serving and configure contracts:**
   - `server.py` enforces `resolve_request_loop_passes` across `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` (HTTP 400 on invalid type/value, explicit `loop_passes` wins over `effort=off` auto-T=1).
   - `StrataEngine.sampling_keys` emits `loop_passes=<N>` only when resolved; `BCO` forwards `loop_passes=<N>`.
   - `/health` reports `loop_adapter`, `loop_passes`, `loop_coda`, and `loop_direct_t1` only when active.
   - `configure.py` provides `inspect_loop_adapter_safetensors`, idempotent `--loop-adapter` / `--loop-passes` / `--loop-coda` updates (`--loop-adapter none` removes the flag), and fail-fast `--verify` validation.

## Phase 1 Offline Verification Receipts

Executed offline Python test suites on this branch (no C++/CUDA build in Phase 1):

- `python engine/serve/test_v041_strata_loop_adapter.py` (5 tests: routing matrix, wire/endpoint contracts, configure inspect/idempotency, C++/CUDA header and scratch contracts, 12-file hygiene & version pin)
- `python engine/serve/test_v040_m19b_profiles_and_tuneup.py`
- `python engine/serve/test_v040_m19a_runtime_autotuners.py`
- `python engine/serve/test_v040_m18_tap_and_trainer.py`
- `python engine/serve/test_v034_configure_env_doctor.py`
- `python engine/serve/test_bdone_draft_counters_v034.py`
- `python engine/serve/test_monitor.py`

C++ unit and GPU parity tests (`[v041 strata_loop_adapter]`, Parts a-d) are wired into `engine/src/hydragen/hydragen_v2_core_test.cpp` and await Phase 2 compilation and execution.

## Phase 2 Dual-Platform Build and Live GPU Certification Receipts (Code SHA `505a0073`)

### Phase 2 Fixups Applied Inside the 12-File Fence

1. `2226c4ee` (`composition.cpp`): fixed `g.n_embd()` -> `g.n_embd` (sole compile error on Windows MSVC and Linux GCC).
2. `6af8c378` (`strata_loop_adapter.cu`, `hydragen_serve.cpp`, `hydragen_v2_core_test.cpp`): added `require_tensor_hc_vec` accepting both 1D `[hc * n_embd]` and 2D `[hc, n_embd]` shapes (official `Qwen4-35B-A3B-Loop.safetensors` stores `mixers.<il>.gate.weight` as `BF16 [4, 2048]`), added clean thread teardown (`fail_loop`) on `--loop-adapter` boot load error, and pinned 2D `{kHc, kNEmbd}` in the unit test.
3. `d19c0c0c` (`composition.cpp`, `bulk_prefill.cpp`): guarded `prev_materialized` and `mat_after` with `!win_all_bypass_` / `!pf_all_bypass` so homogeneous `T=1` bypass preserves exact `fused_gr_read(apply=true)` across layers `11->12` and `27->28` (eliminating a 1-ULP `gr_write` tie at token 23 and achieving `100%` bit-exactness to stock unlooped `T=1`).
4. `505a0073` (`bulk_prefill.cpp`): snapshotted skipped pass-1+ GDN and QSA visit slices before `continue` when `pf_all_bypass && any_snap`, fixing bulk-prefill prefix-cache checkpointing under homogeneous `T=1` bypass.

### Stage 2.1 Dual-Platform Build, Unit Tests, Gate 1, and Gate 2 (`505a0073`)

- **Windows MSVC Release (`W1-Rel`, `STRATA_WINDOW_MAX_T=16`, `sm_86`, `0` warnings in touched TUs):**
  - `hydragen_serve.exe`: `50,253,824 B`, `md5 ee4b36ee183683c7650792b66454acf5`
  - `hydragen_v2_core_test.exe`: `51,802,112 B`, `md5 9a9ea0694eaef28c08f14f5b16503432`
  - `hydragen_train_drafter.exe`: `19,725,312 B`, `md5 41e01722cdccf2084ff49999191e6a03`
  - `hydragen_v2_core_test.exe --unit`: **PASS (`0` failures)** including `[v041 strata_loop_adapter]` GPU FP32-ref parity and bit-exact bypass restore.
- **Linux GCC + NVCC Release (`STRATA_WINDOW_MAX_T=16`, `sm_86`, `0` warnings in touched TUs):**
  - `hydragen_serve`: `59,593,048 B`, `md5 ec9713fbe8fda4f1a170c68f8c8b900d`
  - `hydragen_v2_core_test`: `62,301,440 B`, `md5 bfa4f77e9a9f4a8f2a029bf95b91e686`
  - `hydragen_train_drafter`: `25,254,632 B`, `md5 b8defb445e7e09f7b4e7ff796378a814`
  - `2x HG_RES_ASYNC=0 hydragen_v2_core_test --unit`: **PASS (`0` failures)** both runs.
  - `hydragen_v2_core_test --mtp-pool-latch`: **PASS (`RC=0`)**.
  - `ctest -L cpu -j 8`: **PASS**.
  - **Gate 1 (`tools/gate1_run.sh` vs `b79533ac`):** **PASS (`RC=0`, partition `gpu^cpu=282`, wall `189 s`, failing set exact `{cuda_spill_guard ple_parity}`)**.
  - **Gate 2 (`8/8` parity, `--loop-adapter` omitted):** **PASS (`8/8`)** -- `x_pin`/`l_pin` `8c14097c925655ef`, `x_up`/`l_up` `5994c3dc0af604fc`, `nan=0`, `leaks=0`, `clearing=0`, **`G2_LOOP_STDERR_LINES=0`**.

### Stage 2.2 Live `Qwen4-35B-A3B` + Official `Qwen4-35B-A3B-Loop.safetensors` Certification (`505a0073`)

Official checkpoint metadata verified by `configure.inspect_loop_adapter_safetensors`: `format=strata_dual_coda_loop_v1`, `core_layers=12..27`, `coda_layers=28..39`, `r_lora=128`, `r_mix=56`, `bypass_effort_off=true`, `tensor_count=289` (`140.5 MiB` on disk; resident GPU footprint `85 MiB` at `T=2`, `117 MiB` at `T=3`).

| Leg | Scenario | Certified Receipt | Status |
| --- | --- | --- | --- |
| Leg A | Stock `T=1` vs `--loop-adapter` bypass `T=1` (`64` tok) | `64/64` bit-exact (`33f6fd79dfb5b9eb`), `43.39` vs `42.47 tok/s`, `30,720 == 30,720` lookups, `0` leaks | PASS |
| Leg B | `T=2 universal` vs `stock T=1` (`think` prompt) | `244` tok (`02062cbc9a82bab0` != `76dfba864d1303b4`), crossed `</think>` (`248069`), `dec_caps=1`, `30.89 tok/s`, `0` leaks | PASS |
| Leg B | `T=2 compact` vs `T=2 universal` (`think` + `chat`) | `dec_caps=1`, `30.71 tok/s`, `248069=True`; distinct on `chat` (`206` tok `6ec7630385c5cf84` vs `210` tok `56e1caf65e60637a`, `first_diff=74`) | PASS |
| Leg B | `T=3 universal` vs `T=2 universal` (`think` prompt) | `240` tok (`4a1ee456de2936aa` != `02062cbc9a82bab0`), crossed `</think>` (`248069`), `dec_caps=1`, `24.17 tok/s`, `0` leaks | PASS |
| Leg B | `--drafter hybrid` + `DFlash2` (`T=2 universal`) | `95/133` accepted (`71.4%`), `52.49 tok/s` (`+70%` vs `T=2` no-drafter), `0` leaks | PASS |
| Leg B | `--drafter hybrid` + built-in `MTP` (`T=2 universal`) | `93/167` accepted (`55.7%`), `38.48 tok/s` (`+25%` vs `T=2` no-drafter), `0` leaks | PASS |
| Leg C1 | `C=4` Ping-Pong homogeneous all-bypass vs stock (`96` tok) | `96/96` bit-exact (`56faaa4831774008`), `pp_wins=95`, `graph_b_eager=0`, `0` leaks | PASS |
| Leg C1 | `C=4` Ping-Pong mixed `[T=2, T=1, T=2, T=1]` (`96` tok) | `s0==s2` (`584461ffaa2bad8b`), `s1==s3` (`4843fb689344cf6e`), `s0!=s1` at tok `49`, `s1[:60]==stk4[:60]`, `pp_wins=95`, `graph_b_eager=0`, `0` leaks | PASS |
| Leg C2 | Prefix-cache isolation (`>256` tok, 4 turns `T=1,T=1,T=2,T=2`) | `adopted=[0, 448, 0, 448]`, `t1_cached_eq=True`, `t2_cached_eq=True`, `0` leaks | PASS |
| Leg C3 | Live `server.py` `/health` + HTTP 200/400 + `effort=off` auto-`T=1` | `/health` loop fields verified; `effort=none` == `loop_passes=1`; `loop_passes=2` != `loop_passes=1` on `effort=high`; `loop_passes=3` -> HTTP `400` on `/v1/chat/completions`, `/v1/responses`, `/v1/messages` | PASS |
