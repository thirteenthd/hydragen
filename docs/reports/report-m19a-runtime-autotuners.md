# HydraGen v0.4.0 M19-1: Zero-Recapture Closed-Loop Runtime Auto-Tuners (Certified Report)

Status: **Phase 2 Certified** at code commit `b94d118cc609004c5ff277c9a284ac7ad84c872a` (follow-up M19-2 structural profiles and host tuneup UX: **PENDING** next stage).

## Scope and 17-File Fence

Base commit: `a4adf09f403ccde9fb3ad06c4ac60ee7f1b058d2` (`Ledger 595`). Total diff: **17 files** (`15` modified + `2` added).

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
   - Dynamically selects SpecPilot vs. 2-lane ping-pong per active concurrency `C` using per-`C` directly-measured throughput EWMAs (`sp_rate_ewma_[c]` vs. `pp_rate_ewma_[c]`, zero cross-`C` contamination).
   - Caps controllable concurrency on `< 85%` VRAM residency (`!hi_vram`) at `max_c = 3` so `C >= 4` never leaves 2-lane ping-pong; high-VRAM (`>= 85%`) allows `max_c = 4` (neural) or `max_c = 6` (token-only).
   - Guards unprobed ping-pong entry on low multi-stream draft acceptance (`sp_acc_ewma_[c] < 0.35`) with a per-`C` prior `pp_win_prior = w1_solo_ms * (hi_vram ? (0.85 + 0.30*c) : (0.60 + 1.00*c))`.
   - Enforces exponential dwell backoff (`16 -> 32 -> 64` windows) and hysteresis (`1.08x` initial, `1.20x` after 2 flips) to eliminate flip-flop oscillation.
   - Armed by `--specpilot auto`, `HG_SPECPILOT=auto`, or `HG_PINGPONG_MIN_T=auto`. An explicit numeric `HG_PINGPONG_MIN_T` overrides auto mode.

2. **Controller 2 - `DraftConfAutotuner`** (`drafter_adapter.hpp/.cpp`, `hybrid_drafter_adapter.hpp/.cpp`, `dflash2_adapter.hpp/.cpp`, `hydragen_serve.cpp`)
   - 8-bin unbiased cascade-free conditional reliability curve: observes only positions `0..min(kd, n_accepted + 1) - 1` so tokens past the first rejection are never penalized as misses.
   - Recalibrates every 16 verify windows against exact expected-value break-even `p_req = clamp((w2 - w1) / w2, 0.10, 0.45)` using amortized multi-row `w2` across `t = 2..6`, clamping `cur_conf` into `[0.08, 0.45]`.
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
   - Unified opt-in `auto` contract (Option B): unset returns `0` (legacy `3 * threads` exact divisibility on 12/16-core hosts, `0.00%` baseline overhead); `"auto"|"1"|"on"|"true"|"yes"` returns `32`; explicit integers clamp `[16, 4096]`; `"0"|"off"` returns `0`.
   - Modifies only `phase_tasks` and `numa_plan_phase`; leaves all issue #29 synchronization code (`worker`, `publish`, `wait_parked`, `wait_done`, `epoch_`, `parked_`, `sleepers_`) untouched.
   - Preserves IEEE-754 bit-exactness across all values (`0`, `16`, `32`, `128`).

## Backward-Compatibility Pins

- `HYDRAGEN_VERSION == "0.3.6"` untouched in `hydragen_serve.cpp`.
- All 6 auto-tuners default OFF when unset, preserving `Gate 2 8/8` bit-exactness and `0` `hydragen serve autotune:` diagnostic lines.
- Exact 7 `serve_ensure_vram_headroom(E, ` call sites preserved.
- `hg_env_f64("HG_QASPLIT_SMIN", 0.25)` preserved as the default shipped floor.
- Zero `HG_DECODE_STREAM_PRIO` references introduced.
- All public headers (`hg_env.hpp`, `drafter_adapter.hpp`, `dflash2_adapter.hpp`, `hybrid_drafter_adapter.hpp`, `residency_service.hpp`, `pool.hpp`) remain CUDA-header-free.
- `df_last_probs` bounds clamped (`j < k && j < 7`), achieving `0` GCC warnings across all modified engine TUs.

## Stage 2.1 - Dual-Platform Build and Regression Certification (`b94d118c`)

Target model family: `Qwen3.8-Flash-Next` (`STRATA_ROUTE_PRIOR=0.0`).

| Check | Platform / Target | Result |
|---|---|---|
| Windows `W1-Rel` build | `hydragen_serve.exe` (`50,121,728 B`, MD5 `27fd10e01067b1abf4da4ac87f5c3a33`), `hydragen_v2_core_test.exe` (`51,644,416 B`, MD5 `e81022fa8fc9bd3093c3ba8c0c4b5b91`), `hydragen_train_drafter.exe` (`19,725,312 B`, MD5 `1af8ea9e34965ba6454ba61634c5c8a6`, `--help` `RC=0`) | **PASS** |
| Windows `--unit` | `hydragen_v2_core_test.exe --unit` (`[m19a runtime_autotuners]` OK) | **PASS (`0` failures)** |
| Linux `Release` build | `hydragen_serve` (`59,405,920 B`, MD5 `62d2839475ad2bdd5156e84d47afe7ae`), `hydragen_v2_core_test` (`62,075,504 B`, MD5 `39afdf7c75d842971d14bafd266b1e50`), `hydragen_train_drafter` (`25,254,632 B`, MD5 `ce24d8611760abb0d63cfc9458faddd8`, `--help` `RC=0`), `0` GCC warnings in M19-1 engine TUs | **PASS** |
| Linux `2x --unit` + latch | `2x HG_RES_ASYNC=0 --unit` (`0` failures each) + `--mtp-pool-latch` (`RC=0`) | **PASS** |
| Linux `Gate 2 (8/8)` | Byte-exact `8c14097c925655ef` / `5994c3dc0af604fc`, `0` autotune lines, `0` leaks | **PASS (8/8)** |
| Linux `ctest -L cpu -j 8` | `162/162` CPU tests (`RC=0`) | **PASS** |
| Linux `Gate 1` vs `a4adf09f` | `282` registered (`120` GPU + `162` CPU), failing set exact `{cuda_spill_guard, ple_parity}` (`RC=0`) | **PASS** |
| Offline Python suites | `15/15` suites (`184` tests, `0` failures) | **PASS** |

## Stage 2.2 - Live 12 GB Hardware Benchmarks on `Qwen3.8-Flash-Next-IQ3_XXS`

### Leg A / Leg B - `HG_POOL_AUTO_TASKS` 12-Core Divisibility ABBA (`HG_RES_ASYNC=0`, Greedy Exactness)

Every arm produced identical greedy output hash `d31197656c74` (`100%` IEEE-754 bit-exact at `C=1` and `C=2`, `caps=2==2`, `0` leaks). On a 12-thread single-socket CPU, `0` (`3 * 12 = 36` tasks = `3.00` chunks/thread) avoids straggler tail latency compared to non-divisible task counts (`ceil(512/32) = 16`, `ceil(1024/32) = 32`, `ceil(1024/128) = 8`), motivating the Option B opt-in default (`unset -> 0`, `auto -> 32`):

| `HG_POOL_AUTO_TASKS` | `C=1` (tok/s) | Delta vs `0` mean | `C=2` (tok/s) | `pool_ms` | Greedy Hash |
|---|---|---|---|---|---|
| `0` (run 1 / `t0_a`) | `50.35` | -- | `33.26` | `3,369.7` | `d31197656c74` |
| `0` (run 4 / `t0_b`) | `49.84` | -- | `33.39` | `3,355.1` | `d31197656c74` |
| **`0` ABBA mean (shipped default)** | **`50.10`** | **`0.00%`** | **`33.33`** | **`3,362.4`** | **`d31197656c74`** |
| `16` (`t16`) | `49.71` | `-0.78%` | `33.21` | `3,401.7` | `d31197656c74` |
| `32` (`auto` / `t32`) | `49.19` | `-1.81%` | `33.29` | `3,395.6` | `d31197656c74` |
| `128` (Phase 2 initial) | `48.58` | `-1.86%` (vs `49.50`) | `33.08` | `3,500.5` | bit-exact |

### Leg C - Unconfounded Full `M19-1` Auto vs Static `--specpilot on` (`HG_RES_ASYNC=1`, Matched `--prefix-cache-tokens` & `--pcie-frac` OFF)

Both arms ran identical 7-wave `Qwen3.8-Flash-Next-IQ3_XXS` traffic (`4x C=1` code+prose, `2x C=2` novel prose, `1x C=4` ping-pong) with matched prefix-cache saves (`26` saves) and `pcie_entries=0`:

| Arm | `C=1` (tok/s) | `C=2` (tok/s) | `C=4` (tok/s) | `pool_ms` | `hit_rate` | `mean_acc` | `pp_win` | `dec_caps` | `gb_caps / eager` | `leaks` |
|---|---|---|---|---|---|---|---|---|---|---|
| `STATIC_65K` (`--specpilot on --draft-conf 0.25 --prefix-cache-tokens 65536`) | `55.26` | `29.84` | `63.45` | `15,141.6` | `62.53%` | `2.58` | `126` | `3` | `1 / 0` | `0` |
| **`AUTO_FULL`** (all 5 opt-in M19-1 controllers ON) | **`56.18` (`+1.66%`)** | **`31.16` (`+4.42%`)** | **`67.16` (`+5.85%`)** | **`14,784.8` (`-2.36%`)** | **`62.56%`** | **`2.71`** | **`126`** | **`2`** | **`1 / 0`** | **`0`** |
| `AUTO_NOCAD` (without `auto_cadence`) | `55.59` (`+0.60%`) | `31.02` (`+3.95%`) | `65.44` (`+3.14%`) | `14,956.9` (`-1.22%`) | `62.99%` | -- | `126` | -- | `1 / 0` | `0` |

- Exit telemetry (`AUTO_FULL`): `hydragen serve autotune: xover=1 min_t=4 flips=0 conf_auto=1 conf=0.352 recals=14 cad_bursts=4 cad_quiets=2 prefix_auto=1 prefix_tok=16384 smin_auto=1 smin=0.250 defer_auto=1 defer_ms=0`
- Zero recaptures, `0` `graph_b_eager`, `0` `repatch_failures`, `0` leaks, and `AUTO_FULL` outperformed both `STATIC_65K` and `AUTO_NOCAD` across every concurrency (`C=1`, `C=2`, `C=4`).
