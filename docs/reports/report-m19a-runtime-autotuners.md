# HydraGen v0.4.0 M19-1: Zero-Recapture Closed-Loop Runtime Auto-Tuners (Pre-Registered Report)

Status: **Phase 1 Complete (No-Build)** - GPU build and hardware measurements are **PENDING - Phase 2**.

## Scope and 17-File Fence

Base commit: `a4adf09f` (total diff: 17 files = 15 modified + 2 added).

Modified (15):
- `engine/include/hydragen/hg_env.hpp`
- `engine/include/hydragen/drafter_adapter.hpp`
- `engine/include/hydragen/dflash2_adapter.hpp`
- `engine/include/hydragen/hybrid_drafter_adapter.hpp`
- `engine/include/hydragen/residency_service.hpp`
- `engine/include/hydragen/composition.hpp`
- `engine/include/strata/kernels/cpu/pool.hpp`
- `engine/src/hydragen/drafter_adapter.cpp`
- `engine/src/hydragen/dflash2_adapter.cpp`
- `engine/src/hydragen/hybrid_drafter_adapter.cpp`
- `engine/src/hydragen/residency_service.cpp`
- `engine/src/hydragen/composition.cpp`
- `engine/src/hydragen/hydragen_serve.cpp`
- `engine/src/kernels/cpu/pool.cpp`
- `engine/src/hydragen/hydragen_v2_core_test.cpp`

Added (2):
- `engine/serve/test_v040_m19a_runtime_autotuners.py`
- `docs/reports/report-m19a-runtime-autotuners.md`

## Six Zero-Recapture Closed-Loop Controllers

1. **Controller 1 - `SpecPilotCrossoverController`** (`drafter_adapter.hpp/.cpp`, `hydragen_serve.cpp`)
   - Dynamically selects SpecPilot vs. 2-lane ping-pong per active concurrency `C` using EWMA throughput rates (`rate_sp` vs. `rate_pp`).
   - Enforces a 16-window dwell guard and a 6% hysteresis deadband (`1.06x`) to prevent flip-flop chatter.
   - Neural 4-ring drafters cap control at `max_c = 4`; token-only drafters allow `max_c = 6`.
   - Armed by `--specpilot auto`, `HG_SPECPILOT=auto`, or `HG_PINGPONG_MIN_T=auto`. An explicit numeric `HG_PINGPONG_MIN_T` overrides auto mode.

2. **Controller 2 - `DraftConfAutotuner`** (`drafter_adapter.hpp/.cpp`, `hybrid_drafter_adapter.hpp/.cpp`, `dflash2_adapter.hpp/.cpp`)
   - 8-bin unbiased cascade-free conditional reliability curve: only positions `0..min(kd, n_accepted + 1) - 1` are observed so tokens past the first rejection are never penalized as misses.
   - Recalibrates every 16 verify windows against `p_req = clamp((w2 - w1) / w1, 0.10, 0.65)` and clamps `cur_conf` into `[0.08, 0.60]`.
   - Forwarded to `StaticKSpecScheduler::set_min_conf`, `SpecPilotScheduler::set_min_conf`, and `HybridDrafterAdapter::set_draft_conf`.

3. **Controller 3 - `ResidencyService` Phase-Change Cadence (`auto_cadence`)** (`residency_service.hpp/.cpp`, `composition.hpp/.cpp`)
   - Adjusts epoch window cadence and swap budget across three regimes without recapturing CUDA graphs:
     - **Burst** (`epoch_windows = 12`, `max_swaps >= 768`): cold start (`cad_epochs_run <= 2`) or hit-rate drop (`H_e < H_base - 0.08`) when PCIe is not externally busy.
     - **Quiet** (`epoch_windows = 64`, `max_swaps = max(64, base/2)`): two consecutive stable epochs (`|H_e - H_base| < 0.005`) or external PCIe busy.
     - **Normal**: configured `epoch_windows` and `max_swaps_per_epoch`.
   - Armed by `--residency-epoch auto`, `--residency-swaps auto`, `HG_RES_CADENCE=auto|1`, `HG_RES_EPOCH=auto`, or `HG_RES_SWAPS=auto`. `HG_RES_CADENCE=0` disables it even if CLI auto is set.

4. **Controller 4 - Dynamic Prefix Cache Budget (`v2_compute_auto_prefix_tokens`)** (`hg_env.hpp`, `hydragen_serve.cpp`)
   - Expands to `[65536, 131072]` (64-token aligned) under low concurrency (`active_c <= 2`), full expert tier (`live >= alloc`), and ample VRAM headroom (`free >= reserve + 384 MiB`).
   - Steps down to `[16384, 49152]` (64-token aligned) under high concurrency (`active_c >= 4`), shrunk expert tier (`live < alloc`), or tight VRAM (`free < reserve + 192 MiB`).
   - Holds `65536` in the mid-band. Armed by `--prefix-cache-tokens auto` or `HG_PREFIX_TOKENS=auto`.

5. **Controller 5 - QoS and Coalesce Auto-Tuning** (`hg_env.hpp`, `hydragen_serve.cpp`)
   - `v2_compute_auto_qasplit_smin(ewma_tpot_ms, sla_ms)`: linear ramp from `0.12` (at `<= 0.5 * sla`) to `0.45` (at `>= sla`). Armed by `HG_QASPLIT_SMIN=auto`.
   - `v2_compute_auto_coalesce_defer_ms(inter_arrival_ewma_ms)`: returns `0` above `120 ms`, linearly ramps `4..25 ms` across `120..30 ms`, clamps at `25 ms` below `30 ms`. Armed by `HG_COALESCE_DEFER=auto`.

6. **Controller 6 - `ExpertPool` Auto Task Scaling (`HG_POOL_AUTO_TASKS`)** (`hg_env.hpp`, `pool.hpp`, `pool.cpp`)
   - Default-ON (`128` minimum rows per task, clamped `[16, 4096]`; `"0"` or `"off"` restores legacy `3 * threads`).
   - Modifies only `phase_tasks` and `numa_plan_phase`; leaves all issue #29 synchronization code (`worker`, `publish`, `wait_parked`, `wait_done`, `epoch_`, `parked_`, `sleepers_`) untouched.
   - Preserves IEEE-754 bit-exactness because row reductions remain partitioned across the same ordered matrices with identical accumulation semantics.

## Backward-Compatibility Pins

- `HYDRAGEN_VERSION == "0.3.6"` untouched in `hydragen_serve.cpp`.
- `Gate 2 8/8` invariance preserved when auto knobs are unset (except default-ON `HG_POOL_AUTO_TASKS=128`, which is IEEE-754 bit-exact).
- Exact 7 `serve_ensure_vram_headroom(E, ` call sites preserved.
- `hg_env_f64("HG_QASPLIT_SMIN", 0.25)` preserved as the default shipped floor.
- Zero `HG_DECODE_STREAM_PRIO` references introduced.
- All public headers (`hg_env.hpp`, `drafter_adapter.hpp`, `dflash2_adapter.hpp`, `hybrid_drafter_adapter.hpp`, `residency_service.hpp`, `pool.hpp`) remain CUDA-header-free.
- `hydragen serve autotune:` exit telemetry prints only when at least one auto-tuner was active.

## Stage 2.1 - Build and Unit Verification (PENDING - Phase 2)

Target model family: `Qwen3.8-Flash-Next` (and `Qwen4-35B-A3B` compatibility check).

| Check | Command / Target | Status |
|---|---|---|
| CMake configure + build | `hydragen_v2_core_test`, `hydragen_serve` | PENDING - Phase 2 |
| CPU unit suite | `hydragen_v2_core_test --unit` (incl. `[m19a runtime_autotuners]`) | PENDING - Phase 2 |
| Gate 2 parity | Default posture (`8/8` exact) | PENDING - Phase 2 |
| Pool A/B bit-exactness | `HG_POOL_AUTO_TASKS=128` vs `HG_POOL_AUTO_TASKS=0` | PENDING - Phase 2 |

## Stage 2.2 - Live Hardware Benchmarks on `Qwen3.8-Flash-Next` (PENDING - Phase 2)

| Leg | Configuration | Primary Metrics | Status |
|---|---|---|---|
| Leg A | Baseline shipped posture (auto-tuners OFF, `HG_POOL_AUTO_TASKS=0`) | tok/s, TTFT, TPOT, VRAM, swap churn | PENDING - Phase 2 |
| Leg B | Default-ON `HG_POOL_AUTO_TASKS=128` only | Small-batch CPU pool drain ms, exactness | PENDING - Phase 2 |
| Leg C | Full M19-1 auto posture (`--specpilot auto --draft-conf auto --residency-epoch auto --prefix-cache-tokens auto` + `HG_QASPLIT_SMIN=auto` + `HG_COALESCE_DEFER=auto`) | Crossover flips, conf recalibrations, cadence burst/quiet counts, sustained tok/s | PENDING - Phase 2 |
