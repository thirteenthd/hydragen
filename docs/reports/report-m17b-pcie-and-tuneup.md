# HydraGen v0.4.0 M17-2 Report: Auto PCIe Expert Share, 3-Way Monitor Popover, 12-Probe Doctor & Tuneup

**Status:** CERTIFIED (Phase 1 + Phase 2 + Phase 2b complete at certified code tip `8a05429e`; all Phase 1 `PENDING` placeholders retired).
**Base commit:** `93223a41`
**Certified code tip:** `8a05429e8c16c615e95212cb4a77ed7e12316d20` (Phase 1 `220d591e` + Phase 2b Option A fixup `45a4c62f`)
**Version contract:** `HYDRAGEN_VERSION == "0.3.6"` (untouched).

---

## 1. Scope & Motivation

M17-2 delivers two cohesive subsystems across four parallel/staged lanes:

1. **M17-D — Automatic Closed-Loop Concurrency-Gated PCIe Expert Share & 3-Way Attribution**
   - Adds `--pcie-frac auto` (and `HG_PCIE_FRAC=auto` / `HG_PCIE_AUTO_MAX`) with boot-time PCIe vs CPU bandwidth calibration (4-copy P8->P0 GPU warmup + 8-rep timed H2D staging vs multi-threaded CPU pool read) and a closed-loop per-window controller (`CompositionHook::compute_auto_pcie_num`).
   - Hard-gates PCIe offloading to `0` under concurrency (`C >= 4`), wide windows (`T >= 4`), external PCIe contention, or in-flight async residency swaps, avoiding any regression on Ping-Pong or multi-stream batches, while tracking eligible `C <= 3, T <= 3` windows in `finish_window()` (`pcie_win_eligible_`) so `cur_frac` can wake back up from `0.0` whenever a cold-cache phase drives `pool_share_ewma > 0.55`.
   - Tracks per-stream PCIe-offloaded expert evaluations (`StreamCtx::exp_pcie`) alongside VRAM hits and total lookups, emitting the 16th `DONE` field when `pcie > 0`, `hits= lookups= offloaded=` on `BDONE`, and `hit_entries + miss_entries + pcie_entries` in `hydragen serve expert:` so all wire and stderr surfaces agree identically.
   - Replaces the inline `+% PCIe` badge in the Monitor Requests table with an accessible `sprite.svg#i-info` hover/focus/tap popover showing the exact 3-way breakdown (`VRAM hit`, `PCIe miss`, `RAM miss`).

2. **M17-E — 12-Probe Host Environment Doctor, Idempotent Tuneup Helpers & Installer Offer**
   - Expands `engine/tools/configure.py --check-env` (`ENV_DOCTOR_PROBES`) from 7 to 12 platform-aware probes:
     `btrfs_park_cow`, `linux_memlock_low`, `linux_swap_pressure`, `gpu_persistence_mode_off`, `linux_zram_swap`, `linux_session_compositor`, `windows_commit_headroom`, `linux_cpu_power_governor`, `linux_systemd_user_memlock`, `linux_nvme_apst_latency`, `windows_lock_memory_privilege`, and `windows_power_plan`.
   - Adds idempotent `tuneup.sh` (Linux, mode `100755`, pure LF, distro/ostree-aware) and `tuneup.ps1` (Windows 10/11, PowerShell 5.1, SID-preserving UAC elevation) that remediate only the warnings reported by `configure.py --check-env`.
   - Wires `--tuneup` / `--no-tuneup` (`-Tuneup` / `-NoTuneup`) and an interactive `[Y/n]` prompt (with non-TTY one-line tip fallback) at the end of `install.{sh,ps1}` and `update.{sh,ps1}`.

---

## 2. Exact 18-File Wave 1 / Wave 2 Topology

| Wave | Lane | Files | Count |
| --- | --- | --- | --- |
| Wave 1 | Lane 1 (Engine PCIe Auto-Share) | `engine/include/hydragen/hg_env.hpp`, `engine/include/hydragen/composition.hpp`, `engine/src/hydragen/composition.cpp`, `engine/src/hydragen/hydragen_serve.cpp` | 4 |
| Wave 1 | Lane 2 (Server & Monitor Popover) | `engine/serve/server.py`, `engine/serve/web/app.js`, `engine/serve/web/app.css` | 3 |
| Wave 1 | Lane 3 (Doctor, Tuneup & Installers) | `engine/tools/configure.py`, `engine/serve/test_v034_configure_env_doctor.py`, `tuneup.sh`, `tuneup.ps1`, `install.sh`, `install.ps1`, `update.sh`, `update.ps1` | 8 |
| Wave 2 | Lane 4 (Tests & Report) | `engine/src/hydragen/hydragen_v2_core_test.cpp`, `engine/serve/test_v040_m17b_pcie_and_tuneup.py`, `docs/reports/report-m17b-pcie-and-tuneup.md` | 3 |
| **Total** | | | **18** |

---

## 3. Gate 2 Bit-Exactness & Precedence Table (`hg_resolve_pcie_frac`)

Precedence order is strictly `HG_PCIE_FRAC` > CLI `--pcie-frac` > default (`kOff`).

| `HG_PCIE_FRAC` | CLI `--pcie-frac` | `HG_LEVERS` | Resolved Mode | `fixed_frac` | `cli_numeric_held_off` | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| unset | `""` | any | `kOff` | `0.0` | `false` | Default off |
| unset | `"0.5"` | unset | `kOff` | `0.0` | `true` (`0.5`) | Gate 2 safety invariant: bare numeric CLI held off |
| unset | `"0.5"` | set | `kFixed` | `0.5` | `false` | Explicit lever posture enabled |
| unset | `"auto"` | unset | `kAuto` | `0.0` | `false` | Explicit auto opt-in |
| `"auto"` | `"0.5"` or `""` | any | `kAuto` | `0.0` | `false` | Env overrides CLI |
| `"0"` / `"off"` | `"auto"` | set | `kOff` | `0.0` | `false` | Kill switch overrides CLI |
| `"0.45"` | `""` | unset | `kFixed` | `0.45` | `false` | Env fixed value |
| `"1.8"` | `""` | unset | `kFixed` | `1.0` | `false` | Clamped to `[0.0, 1.0]` |

Additional invariants:
- `hg_pcie_auto_max_frac()` reads `HG_PCIE_AUTO_MAX` (default `0.55`) and clamps to `[0.05, 0.85]`.
- Ping-pong borrower (`hook_b`) leaves `res_owner_ == false`, so auto-share stays inert with `0 B` staging.
- High-residency hosts with `whole_step_graph_ == true` keep auto-share inert (`pcie_auto_frac_max == 0.0`, `pcie_auto_last_num == 0`, `0 B` staging).

---

## 4. Boot Calibration & Closed-Loop `compute_auto_pcie_num` Controller Math

At `CompositionHook::open()`, when `pcie_auto == true`, `res_owner_ == true`, `whole_step_graph_ == false`, and at least one layer is device-addressable (`disp_.src->pcie_layer(l)`):

1. **Boot calibration**
   - Runs 4 warmup H2D staging copies + `cudaDeviceSynchronize()` to ramp idle P8 clocks to P0, then measures PCIe H2D staging bandwidth (`bw_pcie`, GB/s) across 8 timed copies into the staging buffer.
   - Measures multi-threaded CPU pool read bandwidth (`bw_cpu`, GB/s, floored at `8.0` GB/s) over sampled expert blobs.
   - Sets `frac_max = clamp(bw_pcie / (bw_cpu + bw_pcie), 0.05, hg_pcie_auto_max_frac())`.
   - Initializes `cur_frac = 0.5 * frac_max`, `pool_share_ewma = 0.45`.

2. **Closed-loop update (outside CUDA graph capture)**
   - In `begin_window()`, sets `pcie_win_eligible_ = (active_c_ < 4 && (int) rows_.size() < 4 && !ext_pcie_busy_ && !res_pend && pcie_frac_max_ > 0.0)`.
   - In `finish_window()`, whenever `pcie_auto_active_ && pcie_win_eligible_` (including when `cur_frac == 0.0`, eliminating zero-latch):
     `pool_share = clamp(last_pool_ms / max(0.1, last_win_ms), 0.0, 1.0)`
     `pool_share_ewma = 0.85 * pool_share_ewma + 0.15 * pool_share`
   - Deadband `[0.35, 0.55]`:
     - If `pool_share_ewma > 0.55`: `cur_frac = min(frac_max, cur_frac + 0.02)`
     - Else if `pool_share_ewma < 0.35`: `cur_frac = max(0.0, cur_frac - 0.02)`
     - Else: `cur_frac` unchanged.

3. **Hard contention gates (return `0` immediately)**
   - `active_c >= 4`, `window_rows >= 4`, `ext_busy == true`, `res_async_pending == true`, or `frac_max <= 0.0`.

4. **Concurrency taper & quantization**
   - `c_scale = (active_c <= 1) ? 1.0 : 0.65` (tapers `C=2..3`).
   - `eff = clamp(cur_frac * c_scale, 0.0, frac_max)`.
   - Returns `(eff > 0.002) ? clamp(llround(eff * 256.0), 1, 256) : 0`.
   - Updating `disp_.pcie_num` outside captured layer graphs yields **`0` extra CUDA graph recaptures**.

---

## 5. 3-Way Attribution Contract (`DONE` / `BDONE` / Monitor)

- **Engine wire & census format:**
  - `DONE`: emits optional 16th field when `pcie > 0`.
  - `BDONE`: supports both 7-field (SPEC-OFF) and 9-field (SPEC-ON) layouts with trailing `hits=<n> lookups=<n> offloaded=<n>` key-value tokens.
  - `hydragen serve expert:`: computes `look = hit_entries + miss_entries + pcie_entries`, matching `DONE`, `BDONE`, `serve wave hit:`, and `server.py`.
- **`server.py` parsing (`_apply_bdone` & history recording):**
  - Parses `drafts_accepted`/`drafts_offered` only when fields 7 and 8 do not contain `=`.
  - For HydraGen (`kv == "pages"`, `batch_auto`, or `hits + offloaded <= lookups` with `engine` set), `routed = lookups` and `ram = max(0, routed - hits - offloaded)`. For legacy Strata, `routed = lookups + offloaded`.
- **Monitor UI (`web/app.js` + `web/app.css`):**
  - Removes the inline `+% PCIe` badge and adds `.hit-cell` with `.hit-info-btn` (`sprite.svg#i-info`) and `.hit-popover` showing `VRAM hit`, `PCIe miss`, and `RAM miss` summing to `100.0%` via `:hover`, `:focus-within`, and `.is-open` (`openHitPopoverKey`), with `0` new `fetch()` calls.

---

## 6. 12-Probe Host Doctor & `tuneup.{sh,ps1}` Remediation Matrix

| # | Probe ID (`configure.py --check-env`) | Platform | `tuneup.{sh,ps1}` Remediation |
| --- | --- | --- | --- |
| 1 | `btrfs_park_cow` | Linux | Sets `chattr +C` (NOCOW) on Btrfs park directory |
| 2 | `linux_memlock_low` | Linux | Writes `/etc/security/limits.d/99-hydragen-memlock.conf` (`* soft/hard memlock unlimited`) |
| 3 | `linux_swap_pressure` | Linux | Writes `/etc/sysctl.d/99-hydragen.conf` (`vm.swappiness=10`) + `sysctl -w vm.swappiness=10` |
| 4 | `gpu_persistence_mode_off` | Linux/Win | Enables `nvidia-smi -pm 1` where supported |
| 5 | `linux_zram_swap` | Linux | Advisory guidance when zram competes with pinned RAM |
| 6 | `linux_session_compositor` | Linux | Advisory guidance when desktop compositor holds GPU VRAM |
| 7 | `windows_commit_headroom` | Windows | Advisory guidance when pagefile/commit headroom is tight |
| 8 | `linux_cpu_power_governor` | Linux | Sets cpufreq EPP `balance_performance` (or `performance` governor when EPP unavailable; never alters `scaling_max_freq`) |
| 9 | `linux_systemd_user_memlock` | Linux | Writes `/etc/systemd/user.conf.d/99-hydragen-memlock.conf` (`DefaultLimitMEMLOCK=infinity`) + `prlimit` |
| 10 | `linux_nvme_apst_latency` | Linux | Writes `0` to sysfs NVMe APST/pm_qos + `/etc/modprobe.d/99-hydragen-nvme.conf` (ostree-aware; never auto-reboots) |
| 11 | `windows_lock_memory_privilege` | Windows | Grants `SeLockMemoryPrivilege` to captured target user SID across UAC elevation |
| 12 | `windows_power_plan` | Windows | Switches active power scheme via `powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c` (High performance) |

Installer/updater integration (`install.{sh,ps1}`, `update.{sh,ps1}`):
- `--tuneup` / `--no-tuneup` (`-Tuneup` / `-NoTuneup`), interactive `[Y/n]` prompt when warnings exist on TTY, one-line `Tip: run ./tuneup.sh` / `.\tuneup.ps1` non-TTY fallback, `HG_UPDATER_REEXEC=1` passes `--no-tuneup`, and `update.sh` final line remains `main "$@"; exit $?`.

---

## 7. Phase 2 & Phase 2b Certification Results (Certified Tip `8a05429e`)

### Stage 2.1 — Dual-Platform Builds & Core Regression Gates (`8a05429e`)
- **Windows `W1-Rel` (`T=16`, `sm_86`, 24 GB GPU):**
  - `hydragen_serve.exe`: `50,059,776 B`, MD5 `19270c45d6521883a83bf5777795d00e`
  - `hydragen_v2_core_test.exe`: `51,203,072 B`, MD5 `a0813515c8dfc9ad42c86ab2eab30b2f`
  - `hydragen_v2_core_test.exe --unit`: **PASS (`0` failures)** including `[m17b pcie_and_tuneup]` (precedence, closed-loop gating, `(b.6)` zero-latch wake-up, and synthetic GPU parity).
- **Linux `Release` (`T=16`, `sm_86`, 12 GB GPU):**
  - `hydragen_serve`: `59,228,904 B`, MD5 `3b53c4590f6dca9ff9f7c8b2ee964aa2`
  - `hydragen_v2_core_test`: `60,985,384 B`, MD5 `ddee69893271f06298989019d6051f91`
  - `2x HG_RES_ASYNC=0 ./hydragen_v2_core_test --unit`: **PASS (`0` failures)** on both runs.
  - `./hydragen_v2_core_test --mtp-pool-latch`: **PASS (`RC=0`)**.
  - `ctest -L cpu -j 8`: **PASS (`162/162`, `RC=0`)**.
  - `Gate 1` vs `93223a41`: **PASS (`RC=0`)**, `registered=282` (`gpu=120`, `cpu=162`), failing set exact `{cuda_spill_guard ple_parity}`.
  - `Gate 2 (8/8)`: **PASS (`8/8`)**, exact banked hashes `8c14097c925655ef...` / `5994c3dc0af604fc...`, `clearing=0`, `leaks=0` (proving bare numeric CLI `--pcie-frac 0.5` remains held off).
- **Offline Python/Node suites (`13` suites):** **`170` tests (`1` skipped), `0` failures**, `node --check` + `py_compile` exit `0`, `0` hygiene hits.

### Stage 2.2 — Live 12 GB GPU (`Qwen3.8-Flash-Next IQ3_XXS`, `STRATA_ROUTE_PRIOR=0.0`) & Read-Only Host Doctor Certification

#### (a) Closed-Loop Safety Proof (`FIX 0.35` vs `OFF` vs `AUTO`) & Census Look Parity
| Mode (`HG_RES_ASYNC=1`, `C=1`, 128 tok) | `dec tok/s` | Delta | `pool_ms` | `gpu_hit_ms` | `pcie_ent` | `serve expert: look` vs `DONE` |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `HG_PCIE_FRAC=0` (control) | `50.82` | — | `1152.7` | `252.4` | `0` | `84000 == 84000` |
| `HG_PCIE_FRAC=0.35` (fixed, `220d591e`) | `49.50` | `-2.60%` | `1161.3` | `682.8 (+430.4 ms)` | `6,236` | `77764` vs `84000` (fixed in P2b) |
| `HG_PCIE_FRAC=0.35` (fixed, `8a05429e`) | `49.85` | `-1.91%` | `1135.3` | `634.6 (+382.2 ms)` | `6,216` | **`84000 == 84000`** (`sum == census` exact) |
| `--pcie-frac auto` (`HG_RES_ASYNC=0` `C=1`) | `47.33` vs `47.03` | `+0.64%` | `1162.6` vs `1171.6` | `278.2` vs `257.0` | `223` | `84000 == 84000` (`caps=1/1`, `leaks=0`) |
| `--pcie-frac auto` (`HG_RES_ASYNC=0` `C=2`) | `70.59` vs `70.34` | `+0.36%` | `1553.1` vs `1526.5` | `362.3` vs `291.4` | `414` | `BDONE` 3-way exact (`caps=1/1`, `leaks=0`) |

On this 12-core AVX2 + 12 GB PCIe 4.0 host at ~70% VRAM hit rate, forcing a static `0.35` share adds `+382..430 ms` to `gpu_hit_ms` without reducing `pool_ms`, regressing decode `-1.9%..-2.6%`. The closed-loop controller detects the equilibrium `pool_share` and steps `cur_frac` down into the deadband rather than forcing a fixed-share regression, while `pcie_win_eligible_` ensures clean wake-up on cold-cache phases.

#### (b) Live `server.py /metrics` 3-Way Attribution (`--pcie-frac auto`)
- `GET /metrics` `requests[0]`: `exp_hits=32275`, `exp_offloaded=793`, `exp_ram=21652`, `exp_lookups=54720` (`32275 + 793 + 21652 == 54720` exact), `hit_rate=0.59`, `pcie_share=0.014`, `ram_share=0.396` (`59.0% + 1.4% + 39.6% = 100.0%`).

#### (c) Phase 2b 3-Trial Interleaved `C=4 Ping-Pong` Contention Gate + Same-Boot `C=1` Recovery (`8a05429e`, `HG_RES_ASYNC=1`)
| Trial | `C=4 PP OFF` | `C=4 PP AUTO` | `C=4 Delta` | `C=1 REC OFF` | `C=1 REC AUTO` | `C=1 Delta` | `rec_pcie` | `bw_pcie` | `active/gated` | `caps` | `leaks` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 1 | `80.94` | `81.17` | `+0.28%` | `55.29` | `55.32` | `+0.05%` | `23` | `24.39 GB/s` | `17 / 187` | `3 == 3` | `0` |
| 2 | `82.34` | `82.21` | `-0.16%` | `55.55` | `55.18` | `-0.67%` | `21` | `24.49 GB/s` | `16 / 188` | `3 == 3` | `0` |
| 3 | `81.57` | `83.38` | `+2.22%` | `54.36` | `55.26` | `+1.66%` | `20` | `24.31 GB/s` | `15 / 189` | `3 == 3` | `0` |
| **Median** | **`81.57`** | **`82.21`** | **`+0.78%`** | **`55.29`** | **`55.26`** | **`-0.05%`** | **`21`** | **`24.39 GB/s`** | `16 / 188` | **`0` extra** | **`0`** |

- Boot `bw_pcie` across all 3 Phase 2b boots: `[24.39, 24.49, 24.31] GB/s` (`0.7%` spread; zero cold P8 spikes after 4-copy warmup).
- `pingpong` fired on all 93 `C=4` windows (`graph_b_captures=1`, `graph_b_replays=4464`, `graph_b_eager=0`, `graph_b_spin=0`).

#### (d) Leg C — Live Read-Only Host Doctor & `tuneup.{sh,ps1}` Dry-Run
- **Windows 11 host:** `configure.py --check-env` `RC=0` (`1` warning: `windows_power_plan`, `8` clear, `3` skipped); `tuneup.ps1 -DryRun` `RC=0` (zero mutations).
- **Linux Ubuntu host:** `configure.py --check-env` `RC=0` (`4` warnings: `linux_swap_pressure`, `linux_cpu_power_governor`, `linux_systemd_user_memlock`, `linux_nvme_apst_latency`; `8` clear, `0` skipped); `./tuneup.sh --dry-run` `RC=0` (zero mutations).

---

## 8. Defects Found & Resolved During Verification

1. **PowerShell 5.1 `ErrorActionPreference=Stop` stderr trap in `tuneup.ps1`, `install.ps1`, `update.ps1` (resolved in `86a49355`):** Wrapped `configure.py --check-env` calls with temporary `$ErrorActionPreference = "Continue"` try/finally guards so stderr warnings do not raise `NativeCommandError`.
2. **Zero-latch in `CompositionHook::finish_window()` (resolved in `45a4c62f`):** Replaced `pcie_win_was_active_` with `pcie_win_eligible_` so `pool_share_ewma_` and `cur_frac` keep updating on eligible `C <= 3, T <= 3` windows even when `cur_frac == 0.0`, enabling cold-cache wake-up (pinned by `test_m17b_pcie_and_tuneup` `(b.6)`).
3. **Cold-boot P8 calibration dip (resolved in `45a4c62f`):** Added 4 warmup H2D copies before the `bw_pcie` timer, stabilizing `bw_pcie` to `24.31-24.49 GB/s` across boots.
4. **`hydragen serve expert:` look denominator mismatch when `pcie_entries > 0` (resolved in `45a4c62f`):** Added `+ hstats.pcie_entries` to `look`, aligning `serve expert:` and `serve wave hit:` 100% with `DONE`, `BDONE`, and `server.py`.
