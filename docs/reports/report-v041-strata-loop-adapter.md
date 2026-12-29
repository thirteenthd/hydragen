# HydraGen v0.4.1 Stage M19-L Phase 1 Report: Native Strata Dual-Coda Loop Adapter

## Release Target and Scope

- **Release target:** `v0.4.1`, Stage `M19-L` (Native `strata_dual_coda_loop_v1` Dual-Coda Loop Adapter)
- **Base commit:** `b79533ac` (Wave 1 integration tip: `82cec8b0`)
- **Version pin:** `HYDRAGEN_VERSION == "0.4.0"` preserved untouched in `engine/CMakeLists.txt` during the feature stage
- **Phase 1 rule:** Strict NO-BUILD / offline verification only; zero C++/CUDA compilation, CMake, Ninja, or GPU benchmark runs executed in Phase 1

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

## Pre-Registered Phase 2 Dual-Platform Build and Live GPU Certification Matrix

1. **Dual-platform build (Windows MSVC + Linux GCC):**
   - Compile `hydragen-serve` and `hydragen_v2_core_test` with zero warnings in `strata_loop_adapter.{hpp,cu}` and `test_v041_strata_loop_adapter`.
   - Run `hydragen_v2_core_test --unit` and verify `[v041 strata_loop_adapter]` Parts (a)-(d) pass including FP32 CPU reference parity (`max_abs < 1e-4f`) and bit-identical bypass row restore.

2. **Live GPU certification (`Qwen4-35B-A3B` + `Qwen4-35B-A3B-Loop.safetensors`):**
   - `T=2` default recurrent pass parity and throughput baseline.
   - `T=3` recurrent pass parity (with 3-pass adapter file).
   - `T=1` `effort=off` auto-bypass latency and exact match vs unlooped core.
   - Sticky `</think>` (`248069`) coda modulation transition verification.
   - Drafter compatibility with `DFlash2` and `MTP`.
   - `C=4` Ping-Pong concurrent mixed batch `[T=2, T=1, T=2, T=1]` stability and race freedom.
   - Prefix-cache isolation verifying zero cross-contamination between `T=1`, `T=2`, `T=3`, `universal`, and `compact` requests.
