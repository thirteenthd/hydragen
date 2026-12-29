# HydraGen v0.4.0 M17-2 Report: Auto PCIe Expert Share, 3-Way Monitor Popover, 12-Probe Doctor & Tuneup

**Status:** Phase 1 complete (NO-BUILD code, unit tests, offline suites, and report). Phase 2 build/GPU certification is `PENDING`.
**Base commit:** `93223a41`
**Version contract:** `HYDRAGEN_VERSION == "0.3.6"` (untouched).

---

## 1. Scope & Motivation

M17-2 delivers two cohesive subsystems across four parallel/staged lanes:

1. **M17-D — Automatic Closed-Loop Concurrency-Gated PCIe Expert Share & 3-Way Attribution**
   - Adds `--pcie-frac auto` (and `HG_PCIE_FRAC=auto` / `HG_PCIE_AUTO_MAX`) with boot-time PCIe vs CPU bandwidth calibration and a closed-loop per-window controller (`CompositionHook::compute_auto_pcie_num`).
   - Hard-gates PCIe offloading to `0` under concurrency (`C >= 4`), wide windows (`T >= 4`), external PCIe contention, or in-flight async residency swaps, avoiding any regression on Ping-Pong or multi-stream batches.
   - Tracks per-stream PCIe-offloaded expert evaluations (`StreamCtx::exp_pcie`) alongside VRAM hits and total lookups, emitting the 16th `DONE` field when `pcie > 0` and `hits= lookups= offloaded=` on `BDONE`.
   - Replaces the inline `+% PCIe` badge in the Monitor Requests table with an accessible `sprite.svg#i-info` hover/focus/tap popover showing the exact 3-way breakdown (`VRAM hit`, `PCIe miss`, `RAM miss`).

2. **M17-E — 12-Probe Host Environment Doctor, Idempotent Tuneup Helpers & Installer Offer**
   - Expands `engine/tools/configure.py --check-env` to 12 platform-aware probes covering locked memory, hugepages/THP, IOMMU/ACS/BAR/PCIe link width, GPU persistence/power, and Windows privileges.
   - Adds idempotent `tuneup.sh` (Linux, mode `100755`, pure LF) and `tuneup.ps1` (Windows 10/11) that remediate only the warnings reported by `configure.py --check-env`.
   - Wires `--tuneup` / `--no-tuneup` (`-Tuneup` / `-NoTuneup`) and an interactive `[Y/n]` prompt (with non-TTY one-line tip fallback) at the end of `install.{sh,ps1}` and `update.{sh,ps1}`.

---

## 2. Exact 18-File Wave 1 / Wave 2 Topology

| Wave | Lane | Files | Count |
| --- | --- | --- | --- |
| Wave 1 | Lane 1 (Engine PCIe Auto-Share) | `engine/include/hydragen/hg_env.hpp`, `engine/include/hydragen/composition.hpp`, `engine/src/hydragen/composition.cpp`, `engine/src/hydragen/hydragen_serve.cpp` | 4 |
| Wave 1 | Lane 2 (Server & Monitor Popover) | `engine/serve/server.py`, `engine/serve/web/app.js`, `engine/serve/web/app.css` | 3 |
| Wave 1 | Lane 3 (Doctor, Tuneup & Installers) | `engine/tools/configure.py`, `engine/serve/test_v034_configure_env_doctor.py`, `tuneup.sh`, `tuneup.ps1`, `install.sh`, `install.ps1`, `update.sh`, `update.ps1` | 8 |
| Wave 2 | Lane 4 (Tests & Phase 1 Report) | `engine/src/hydragen/hydragen_v2_core_test.cpp`, `engine/serve/test_v040_m17b_pcie_and_tuneup.py`, `docs/reports/report-m17b-pcie-and-tuneup.md` | 3 |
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
   - Measures PCIe H2D staging bandwidth (`bw_pcie`, GB/s) across up to 8 timed copies into the staging buffer.
   - Measures multi-threaded CPU pool read bandwidth (`bw_cpu`, GB/s, floored at `8.0` GB/s) over sampled expert blobs.
   - Sets `frac_max = clamp(bw_pcie / (bw_cpu + bw_pcie), 0.05, hg_pcie_auto_max_frac())`.
   - Initializes `cur_frac = 0.5 * frac_max`, `pool_share_ewma = 0.45`.

2. **Closed-loop update (outside CUDA graph capture)**
   - EWMA update when `update_ewma && last_win_ms > 0`:
     `pool_share = clamp(last_pool_ms / max(0.1, last_win_ms), 0.0, 1.0)`
     `pool_share_ewma = 0.85 * pool_share_ewma + 0.15 * pool_share`
   - Deadband `[0.35, 0.55]`:
     - If `pool_share_ewma > 0.55`: `cur_frac = min(frac_max, cur_frac + 0.02)`
     - Else if `pool_share_ewma < 0.35`: `cur_frac = max(0.0, cur_frac - 0.02)`
     - Else: `cur_frac` unchanged.

3. **Hard contention gates (return `0` immediately)**
   - `active_c >= 4`
   - `window_rows >= 4`
   - `ext_busy == true`
   - `res_async_pending == true`
   - `frac_max <= 0.0`

4. **Concurrency taper & quantization**
   - `c_scale = (active_c <= 1) ? 1.0 : 0.65` (tapers `C=2..3`).
   - `eff = clamp(cur_frac * c_scale, 0.0, frac_max)`.
   - Returns `(eff > 0.002) ? clamp(llround(eff * 256.0), 1, 256) : 0`.
   - Because `pcie_num` is passed as a dynamic runtime parameter outside the captured layer graph, toggling active -> gated causes **`0` extra CUDA graph recaptures**.

---

## 5. 3-Way Attribution Contract (`DONE` / `BDONE` / Monitor)

- **Engine wire format:**
  - `DONE`: emits optional 16th field when `pcie > 0`.
  - `BDONE`: supports both 7-field (SPEC-OFF) and 9-field (SPEC-ON) layouts with trailing `hits=<n> lookups=<n> offloaded=<n>` key-value tokens.
- **`server.py` parsing (`_apply_bdone` & history recording):**
  - Parses `drafts_accepted`/`drafts_offered` only when fields 7 and 8 do not contain `=`, preventing key-value tokens from colliding with speculative counters.
  - Ignores malformed `hits=abc` integers without aborting the line.
  - **Denominator law:** for HydraGen (`kv == "pages"`, `batch_auto`, or `hits + offloaded <= lookups` with `engine` set), `lookups` already includes all routed expert evaluations (`routed = lookups`, `ram = max(0, routed - hits - offloaded)`). For legacy Strata, `routed = lookups + offloaded`.
- **Monitor UI (`web/app.js` + `web/app.css`):**
  - Removes the inline `+% PCIe` badge.
  - Renders `.hit-cell` with `.hit-info-btn` (`icon("info", "st-icon st-icon--sm")` referencing `web/sprite.svg#i-info`) and `.hit-popover`.
  - Reveals via `:hover`, `:focus-within`, and click/tap `.is-open` tracked by `openHitPopoverKey` (dismissed on outside click or `Escape`).
  - Displays `VRAM hit`, `PCIe miss`, `RAM miss` percentages summing to `100.0%` with zero new `fetch()` calls.

---

## 6. 12-Probe Host Doctor & `tuneup.{sh,ps1}` Remediation Matrix

| Probe Area | Linux (`tuneup.sh`) | Windows (`tuneup.ps1`) | Idempotency / Safety |
| --- | --- | --- | --- |
| Locked memory (`ulimit -l`) | Systemd user/limits drop-in (`memlock`) | Captures target user SID across UAC elevation for `SeLockMemoryPrivilege` | Applied only when probe warns |
| Hugepages / THP | `sysctl` / sysfs persistence drop-in | N/A | Skips when already tuned |
| Kernel / driver modules | Detects immutable `ostree` vs standard `modprobe` | N/A | Never forces unsupported module edits |
| GPU persistence / power | `nvidia-smi` persistence/power guidance | Power plan / persistence check | Advisory when read-only |
| Dry-run & check modes | `--check`, `--dry-run`, `--yes`, `--no-service-restart` | `-Check`, `-DryRun`, `-Yes`, `-NoServiceRestart` | Zero disk mutation in dry-run/check |
| Installer / updater offer | `install.sh` / `update.sh`: `--tuneup`, `--no-tuneup`, `[Y/n]` TTY prompt, non-TTY tip; `update.sh` re-exec passes `--no-tuneup` | `install.ps1` / `update.ps1`: `-Tuneup`, `-NoTuneup`, `[Y/n]` TTY prompt, non-TTY tip | Final line of `update.sh` remains `main "$@"; exit $?` |

---

## 7. Phase 2 Verification Placeholders (`PENDING — Phase 2`)

### Stage 2.1 — Dual-Platform Builds & CPU/Unit Gates (`PENDING — Phase 2`)
- Windows `W1-Rel` build + MD5: `PENDING`
- Linux `Release` build + MD5: `PENDING`
- `--unit` (including `[m17b pcie_and_tuneup]`): `PENDING`
- `--mtp-pool-latch`: `PENDING`
- `ctest -L cpu`: `PENDING`
- Gate 1: `PENDING`
- Gate 2 (`8/8` bit-exactness, bare CLI numeric `--pcie-frac 0.5` held off): `PENDING`

### Stage 2.2 — Live 12 GB GPU Certification & Host Doctor Checks (`PENDING — Phase 2`)
- `--pcie-frac auto` boot calibration (`bw_pcie`, `bw_cpu`, `frac_max`): `PENDING`
- `C=1..2` throughput & 3-way `exp_pcie` accounting (`hits + offloaded + ram == lookups`): `PENDING`
- `C=4` Ping-Pong contention gate (`pcie_num -> 0`, `0%` regression): `PENDING`
- `0` extra CUDA graph recaptures toggling active -> gated: `PENDING`
- `0` VRAM/KV leaks on close: `PENDING`
- Live `configure.py --check-env` & `tuneup.{sh,ps1} --dry-run`: `PENDING`

---

## 8. Phase 1 Offline Findings

- **Windows PowerShell 5.1 bug found in `tuneup.ps1:56` (resolved in Lane 3 commit `86a49355`):** With `$ErrorActionPreference = "Stop"` set at `tuneup.ps1:26`, invoking `$stdout = & $PyInfo.Exe @argsList 2>$null` promoted stderr warnings emitted by `configure.py --check-env` (e.g., `windows_power_plan`) into a terminating `NativeCommandError` and exited `1` before parsing stdout JSON. Resolved in Lane 3 (`86a49355`) by wrapping `configure.py --check-env` in `tuneup.ps1`, `install.ps1`, and `update.ps1` with temporary `$ErrorActionPreference = "Continue"` try/finally guards so `tuneup.ps1 -DryRun` exits `0`.
