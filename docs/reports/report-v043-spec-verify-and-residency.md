# HydraGen v0.4.3 Stage M19-P: Spec-Verify and Residency Fixes

- Stage: `M19-P` (**CERTIFIED PASS** at `0795f35f`, `0` leaks)
- Base commit: `55c975c453b6f118acd87c6e4b525817dc52980c` (`v0.4.2`, `Ledger 602`)
- Certified code commit: `0795f35fe7befdfbd24f3ebad1d307e9147e0997` (Phase 1 frozen `1834e4ff` + 10-line Phase 2b cold-start polish `0795f35f`)
- Branch: `feat/v043-spec-verify-and-residency`
- Version pin: `HYDRAGEN_VERSION = "0.4.2"` (untouched during `M19-P`)
- Non-change guarantee: `engine/src/kernels/cpu/pool.cpp` has zero diff vs `55c975c4` (exact 9-file fence: `7 M + 2 A`).

## 1. Commits

- Wave 1 Lane 1 (`3626d668`, Fix 1): `engine/include/hydragen/residency_service.hpp` [M], `engine/src/hydragen/residency_service.cpp` [M]
- Wave 1 Lane 2 (`fc4b9cb7`, Fix 2 & Fix 4): `engine/include/hydragen/composition.hpp` [M], `engine/src/hydragen/composition.cpp` [M], `engine/include/hydragen/hg_env.hpp` [M]
- Wave 1 Lane 3 (`e5973cbb`, Fix 3): `engine/src/hydragen/hydragen_serve.cpp` [M]
- Wave 1 merge: `3de88a203bcfddd08331dc9cd4e9347e1347a4e6`
- Wave 2 Lane 4 (`1ed0c857`, merged at `1834e4ff`): `engine/src/hydragen/hydragen_v2_core_test.cpp` [M], `engine/serve/test_v043_spec_verify_and_residency.py` [A], `docs/reports/report-v043-spec-verify-and-residency.md` [A]
- Phase 2b cold-start polish (`0795f35f`): `engine/src/hydragen/residency_service.cpp` [M], `engine/src/hydragen/composition.cpp` [M]

## 2. Four Fixes Implemented

1. **Fix 1 -- Residency `auto_cadence` and steady-state hysteresis (`residency_service.{hpp,cpp}`)**
   - Gate forced `cadence = 1` on `cfg_.adapt_law > 0 && !cfg_.auto_cadence` (preserving `cadence = 1` for Gate 2 and legacy callers when `auto_cadence == false`).
   - Pass `transition_refill` into `plan_adapt_law(...)` so steady-state rounds (`cfg_.auto_cadence && !transition_refill`) apply `steady_cap = max(16, budget / (2 * max(1, active_concurrency_)))` and require `1.12f * victim + adapt_gain`. Explicit `break_epoch()` transition refills bypass both guards.
   - Phase 2b polish (`0795f35f`): initialize `eff_epoch_windows_ = 12` (`Burst`) and `eff_max_swaps_ = max(768, 2 * max_swaps_per_epoch)` in `open()` when `auto_cadence == true` so fresh cold boots adapt after 12 windows instead of waiting 32.

2. **Fix 2 -- Solo spec-verify PCIe offload, IMC guard, and calibration barrier (`composition.{hpp,cpp}`)**
   - Add `bool spec_solo = false` to `compute_auto_pcie_num(...)`, switching the row gate to `spec_solo ? (window_rows > 8) : (window_rows >= 4)` while keeping `active_c >= 4`, `ext_busy`, `res_async_pending`, and `frac_max <= 0.0` unchanged.
   - Add barrier-synced `ready` / `go` atomics in `bw_cpu` calibration so multi-threaded DRAM bandwidth is measured without thread-launch latency.
   - Add periodic probe-off windows and `ms/row` EWMA cap backoff/recovery (`pcie_dyn_cap_`, `pcie_ms_on_ewma_`, `pcie_ms_off_ewma_`, `pcie_win_was_probe_off_`).
   - Phase 2b polish (`0795f35f`): start gently (`pcie_cur_frac_ = min(0.12, 0.5 * pcie_frac_max_)`, `pcie_dyn_cap_ = min(0.16, pcie_frac_max_)`), probe every 4th eligible window while `pcie_off_samples_ < 2` (every 12th thereafter), and apply fast multiplicative `0.35x` backoff once `pcie_on_samples_ >= 3 && pcie_off_samples_ >= 1`.

3. **Fix 3 -- `near_full_vram` SpecPilot bypass and widened `max_dw` clamp (`hydragen_serve.cpp`)**
   - Tighten solo bypass to `near_full_vram = E.decode_hit_ewma >= 0.93 && (!E.sp_pool_ms_seen || E.sp_pool_ms_per_row_ewma < 1.5)`.
   - Widen `max_dw` to `(0.08 + 1.60 * (1.0 - E.decode_hit_ewma)) * std::max(1.0, w1)` at both solo and multi SpecPilot recalibration sites. All 7 `serve_ensure_vram_headroom(E, ` guards remain intact.

4. **Fix 4 -- Hybrid CPU E-core pool open (`hg_env.hpp`, `composition.cpp`)**
   - Add `hg_pool_hybrid_ecores_on()` (default `true`, opt-out via `0`/`off`/`false`/`no`) and `v2_resolve_hybrid_pool_open(...)` in `hg_env.hpp`, preserving `v2_resolve_pool_threads` and explicit `--pool-threads` / `HG_POOL_AFFINITY` overrides. When `is_hybrid && e_cores > p_cores && explicit_threads <= 0 && affinity == Auto && !explicit_affinity_set && hybrid_ecores_on`, resolve `out_nw = 0` and `out_affinity_enum = All (2)`, logging `pool_affinity_name(eff_aff)`.

## 3. Certified Stage 2.1 Receipts (`0795f35f`, `0` Leaks)

| Gate | Platform / Target | Result | Key Metrics |
| --- | --- | --- | --- |
| Offline Python Suites | `24` campaign suites (`PYTHONPATH=engine`) | **PASS** | `24/24` suites (`299/299` tests, `0` failures), `test_v032_live_census` version pin OK, `0` hygiene hits |
| Build-Win (`W1-Rel`, `T=16`) | Windows MSVC + CUDA | **PASS** | `hydragen_serve.exe` `50,262,528 B` (`md5 677343024052c9a8c8decdb2e9b9899d`), `hydragen_v2_core_test.exe` `51,840,000 B` (`md5 af2a4f20a140e09234ea89a5b5e105df`), `hydragen_train_drafter.exe` `19,725,312 B` (`md5 e15e570fc66f533aee4c4817de352ced`, `--help RC=0`) |
| Unit-Win | `hydragen_v2_core_test.exe --unit` | **PASS** | `0` failures; `[v043 spec_verify_and_residency]` PASS; `[m6win4 pool_threads]` PASS; NTFS `2,048`-page scan `5.81 ms` |
| Build-Lin (`Release`, `T=16`) | Linux GCC + CUDA (fat multi-arch) | **PASS** | `hydragen_serve` `264,005,240 B` (`md5 b26c2647beaab23ebc3c3e0da8f832ef`), `hydragen_v2_core_test` `266,965,672 B` (`md5 c7edf32997341a07b437e4962ac533ef`), `hydragen_train_drafter` `116,767,536 B` (`md5 8af499bf597b36604f02e9d404157e71`, `--help RC=0`) |
| Unit-Lin | `2x HG_RES_ASYNC=0 --unit` + `--mtp-pool-latch` | **PASS** | `0` failures on both `--unit` runs (`[v043 spec_verify_and_residency]` PASS) and `--mtp-pool-latch` PASS |
| CPU Suite | `ctest -L cpu -j 8` | **PASS** | `162/162` passed (`72.85 s`) |
| Gate 1 | `tools/gate1_run.sh --base-ref 55c975c4` | **PASS** | `RC=0`, `registered=282` (`gpu=120`, `cpu=162`, `passA=28` `118 s`, `passB=238` `75 s`, total `193 s`), exact `{cuda_spill_guard, ple_parity}` |
| Gate 2 (8/8) | `hydragen_serve` (`md5 b26c2647`) | **PASS** | `8/8` (`x_pin`/`l_pin` `8c14097c925655ef`, `x_up`/`l_up` `5994c3dc0af604fc`), `nan=0`, `leaks=0`, `refused=0`, `clearing=0` |

## 4. Certified Stage 2.2 Live 12 GB Linux RTX 3060 / 12-Core Zen 3 A/B Receipts (`STRATA_ROUTE_PRIOR=0.0`, `--profile balanced`, `0` Leaks)

Matched deterministic (`temperature=0`, `256`-token) Workload 1 (Direct C++20/JSON, `reasoning_effort=none`) and Workload 2 (`<think>` Reasoning) on `40L Qwen4-35B-A3B` (`--kv k8v4`, fresh per-arm `expert-usage.bin` and `park-disk`):

| Arm | Slots / Prefix | W1 Direct C++20/JSON | W2 `<think>` Reasoning | Residency (`ep / sw / copy_mb`) | `pcie_auto` (`active/gated`, `last`, `entries`) | Draft (`mean_acc`, `D_solo`, `rb`) | Leaks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Arm 1:** `v0.4.2` + `UD-Q4_K_XL` + `MTP` | `4,080` / `65,536` | `55.9 tok/s` (`136/261`) | `51.0 tok/s` (`120/257`) | `279 ep / 8,346 sw / 16,544 MiB` | `18/258`, `0/256`, `173` | `2.06`, `5.14 ms`, `170 rb` | `0` |
| **Arm 2 (`1834e4ff`):** `M19-P` + `UD-Q4_K_XL` + `MTP` | `4,080` / `65,536` | `50.0 tok/s` (`129/248`) | `60.2 tok/s` (`145/218`, `+18.0%`) | `12 ep / 3,692 sw / 7,391 MiB` (`-55.3%`) | `125/134`, `0/256`, `1,838` | `2.18`, `5.19 ms`, `141 rb` | `0` |
| **Arm 2 (`0795f35f` P2b):** `M19-P` + `UD-Q4_K_XL` + `MTP` | `4,080` / `65,536` | `54.9 tok/s` (`141/227`, `+9.8%` vs `1834e4ff`) | `54.1 tok/s` (`128/207`, `+6.1%` vs `v0.4.2`) | `12 ep / 3,699 sw / 7,400 MiB` (`-55.3%`) | `14/250`, `0/256`, `56` (`-97%`) | `2.14`, `5.46 ms`, `126 rb` | `0` |
| **Arm 3 (`1834e4ff`):** `M19-P` + `UD-IQ3_S` + `MTP` | `5,960` / `65,536` | `58.8 tok/s` (`137/261`, `+5.2%`) | `63.6 tok/s` (`142/229`, `+24.7%`) | `12 ep / 3,446 sw / 4,937 MiB` (`-70.2%`) | `14/241`, `0/256`, `123` | `2.22`, `5.20 ms`, `138 rb` | `0` |
| **Arm 4 (`1834e4ff`):** `M19-P` + `UD-IQ3_S` + `DFlash2` | `5,800` / `65,536` | `69.9 tok/s` (`173/292`, `+25.0%`) | `79.3 tok/s` (`185/283`, `+55.5%`) | `10 ep / 3,201 sw / 4,600 MiB` (`-72.2%`) | `13/163`, `0/256`, `173` | `3.36`, `1.83 ms`, `92 rb` | `0` |
| **Arm 4 (`0795f35f` P2b):** `M19-P` + `UD-IQ3_S` + `DFlash2` | `5,800` / `65,536` | `65.7 tok/s` (`165/314`, `+17.5%`) | `77.2 tok/s` (`184/295`, `+51.4%`) | `10 ep / 3,200 sw / 4,594 MiB` (`-72.2%`) | `6/179`, `0/256`, `18` | `3.16`, `1.35 ms`, `97 rb` | `0` |
