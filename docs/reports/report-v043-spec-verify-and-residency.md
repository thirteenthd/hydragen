# HydraGen v0.4.3 Stage M19-P: Spec-Verify and Residency Fixes

- Stage: `M19-P` (Phase 1 offline code + contracts complete; Phase 2 pending)
- Base commit: `55c975c453b6f118acd87c6e4b525817dc52980c` (`v0.4.2`, `Ledger 602`)
- Branch: `feat/v043-spec-verify-and-residency`
- Version pin: `HYDRAGEN_VERSION = "0.4.2"` (untouched during `M19-P`)
- Non-change guarantee: `engine/src/kernels/cpu/pool.cpp` has zero diff vs `55c975c4`.

## 1. Wave 1 Commits (Merged at `3de88a20`)

- Lane 1 (`3626d668`, Fix 1): `engine/include/hydragen/residency_service.hpp` [M], `engine/src/hydragen/residency_service.cpp` [M]
- Lane 2 (`fc4b9cb7`, Fix 2 & Fix 4): `engine/include/hydragen/composition.hpp` [M], `engine/src/hydragen/composition.cpp` [M], `engine/include/hydragen/hg_env.hpp` [M]
- Lane 3 (`e5973cbb`, Fix 3): `engine/src/hydragen/hydragen_serve.cpp` [M]
- Wave 1 merge: `3de88a203bcfddd08331dc9cd4e9347e1347a4e6`

## 2. Four Fixes Implemented

1. **Fix 1 -- Residency `auto_cadence` and steady-state hysteresis (`residency_service.{hpp,cpp}`)**
   - Problem: When `adapt_law > 0` was armed together with `auto_cadence == true`, `epoch_window_end(...)` still forced `cadence = 1`, ignoring `eff_epoch_windows_` (12 Burst / 32 Normal / 64 Quiet) and churning slots every window. Steady-state swaps under `plan_adapt_law` also lacked relative hysteresis and a concurrency-scaled round cap.
   - Fix: Gate forced `cadence = 1` on `cfg_.adapt_law > 0 && !cfg_.auto_cadence`. Pass `transition_refill` into `plan_adapt_law(...)` so steady-state rounds (`cfg_.auto_cadence && !transition_refill`) apply `steady_cap = max(16, budget / (2 * max(1, active_concurrency_)))` and require `1.12f * victim + adapt_gain`. Explicit `break_epoch()` transition refills bypass both guards.

2. **Fix 2 -- Solo spec-verify PCIe offload, IMC guard, and calibration barrier (`composition.{hpp,cpp}`)**
   - Problem: `compute_auto_pcie_num(...)` gated off PCIe expert offload for any window with `window_rows >= 4`, excluding solo speculative verification windows (`4..8` rows). In addition, `bw_cpu` calibration started its timer before all worker threads had launched, and auto PCIe offload lacked an online on/off latency guard for memory-controller contention.
   - Fix: Add `bool spec_solo = false` to `compute_auto_pcie_num(...)`, switching the row gate to `spec_solo ? (window_rows > 8) : (window_rows >= 4)` while keeping `active_c >= 4`, `ext_busy`, `res_async_pending`, and `frac_max <= 0.0` unchanged. Add barrier-synced `ready` / `go` atomics in `bw_cpu` calibration. Add periodic probe-off windows and EWMA comparison (`pcie_dyn_cap_`, `pcie_ms_on_ewma_`, `pcie_ms_off_ewma_`, `pcie_win_was_probe_off_`) to dynamically back off or restore the PCIe share cap.

3. **Fix 3 -- `near_full_vram` SpecPilot bypass and widened `max_dw` clamp (`hydragen_serve.cpp`)**
   - Problem: Under `--specpilot auto`, the solo bypass triggered whenever `decode_hit_ewma >= 0.75`, even when CPU-pool latency per row was high, and the `max_dw` clamp (`0.06 + 0.16 * (1.0 - decode_hit_ewma)`) compressed marginal verify-row cost estimates on hybrid host-expert workloads.
   - Fix: Tighten the bypass to `near_full_vram = E.decode_hit_ewma >= 0.93 && (!E.sp_pool_ms_seen || E.sp_pool_ms_per_row_ewma < 1.5)`. Widen `max_dw` to `(0.08 + 1.60 * (1.0 - E.decode_hit_ewma)) * std::max(1.0, w1)` at both solo and multi SpecPilot recalibration sites. All 7 `serve_ensure_vram_headroom(E, ` guards remain intact.

4. **Fix 4 -- Hybrid CPU E-core pool open (`hg_env.hpp`, `composition.cpp`)**
   - Problem: On hybrid CPUs with more E-cores than P-cores, default `Auto` pool affinity kept the owning `ExpertPool` restricted to P-cores only, leaving substantial E-core compute idle during host-expert decode windows.
   - Fix: Add `hg_pool_hybrid_ecores_on()` (default `true`, opt-out via `0`/`off`/`false`/`no`) and `v2_resolve_hybrid_pool_open(...)` in `hg_env.hpp`, preserving `v2_resolve_pool_threads` and explicit `--pool-threads` / `HG_POOL_AFFINITY` overrides. When `is_hybrid && e_cores > p_cores && explicit_threads <= 0 && affinity == Auto && !explicit_affinity_set && hybrid_ecores_on`, resolve `out_nw = 0` and `out_affinity_enum = All (2)`, logging `pool_affinity_name(eff_aff)`.

## 3. Pre-Registered Phase 2 Execution Plan

### Stage 2.1 -- Dual-Platform Builds and Certification Gates
- Build `T=16` Release binaries on both the Linux 12 GB RTX 3060 / 12-core Zen 3 host and the 24 GB Windows hybrid-CPU host.
- Run `--unit` (including `[v043 spec_verify_and_residency]`), `--mtp-pool-latch`, and `ctest -L cpu`.
- Run `Gate 1` against base ref `55c975c4` and `Gate 2 (8/8)` parity suite with `nan=0`, `leaks=0`, `refused=0`.

### Stage 2.2 -- Controlled Live A/B Benchmark (12 GB Linux RTX 3060 / 12-core Zen 3 First Before `main` Merge)
- Compare `v0.4.2` baseline (`55c975c4`) against `M19-P` on `40L Qwen4-35B-A3B` (`--kv k8v4`, `--profile balanced`) across `<think>` reasoning and structured C++/JSON prompts.
- Test BOTH built-in host `MTP` AND `DFlash2` (`qwen4-35b-a3b-dflash2.strata1.q4_0-selq4.pack`).
- Record decode `tok/s`, acceptance ratio, `res_copy_bytes` and swap counts, `pcie_share` and IMC guard probe-off behavior, and verify `0` leaks.
- Follow with hybrid-CPU E-core A/B verification on the 24 GB Windows hybrid-CPU rig (`HG_POOL_HYBRID_ECORES=1` vs `0`).
