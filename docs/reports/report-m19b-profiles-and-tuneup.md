# HydraGen v0.4.0 M19-2: 3-Level Structural Profiles and Two-Track OS Tuneup (Pre-Registered Report)

Status: **Pre-Registered - Phase 1 Complete (Stage 2.1 and Stage 2.2 PENDING - Phase 2)**.

## Scope and Exact 9-File Fence

Base commit: `ff891aff` (`0` C++/CUDA engine source edits; `HYDRAGEN_VERSION == "0.3.6"` untouched in `engine/src/hydragen/hydragen_serve.cpp`).

Total diff vs `ff891aff`: **9 files** (`7` modified + `2` added).

Modified (7):
- `engine/tools/configure.py`
- `tuneup.sh`
- `tuneup.ps1`
- `install.sh`
- `install.ps1`
- `update.sh`
- `update.ps1`

Added (2):
- `engine/serve/test_v040_m19b_profiles_and_tuneup.py`
- `docs/reports/report-m19b-profiles-and-tuneup.md`

Backward compatibility:
- Calling `configure.py` with `profile=None` (default) leaves `compute_config()`, `apply_to_config_dict()`, and `update_config_file()` unchanged: no `tuning_profile` key is written, and no `--kv`, `--gdn-state`, `--specpilot auto`, `HG_QASPLIT_SMIN`, `HG_COALESCE_DEFER`, or `HG_POOL_AUTO_TASKS` overrides are injected.

## 3-Level Structural Boundary Matrix

All profiles are normalized through `normalize_profile()` (`precision` -> `high-precision`, `balanced` -> `balanced`, `speed` -> `high-speed`; invalid values raise `ValueError`). All three profiles enforce a **lossless guarantee**: `0` routing approximation is introduced, no legacy routing-prior approximation variable is ever emitted, and non-zero `HG_ROUTE_PRIOR` is never written.

| Knob | `high-precision` | `balanced` | `high-speed` |
|---|---|---|---|
| `--kv` | `int8` | `k8v4` (`vram < 20000 MiB`), `int8` (`>= 20000 MiB`) | `q4` |
| `--gdn-state` | `bf16` | `bf16` | `bf16` |
| `--vram-reserve-mib` | `compute_vram_reserve_mib(...)` | `640` (`vram < 20000 MiB` non-display-Windows), else base | `1024` (Windows `display_active=True`), else `512` |
| `--drafter` | Preserves existing; sets `--draft-conf 0.25` if active and not `none` | `hybrid` (unless `--drafter none`) | `hybrid` (unless `--drafter none`) |
| `--spec` | Unchanged | Unchanged | `6` (unless `--drafter none`) |
| `--draft-conf` | `0.25` (when drafter active) | `auto` (unless `--drafter none`) | `auto` (unless `--drafter none`) |
| `--specpilot` | Strips `auto` | `auto` (unless `--drafter none`) | `auto` (unless `--drafter none`) |
| `--pcie-frac` | Strips `auto` | `auto` | `auto` |
| `--residency-epoch` | Strips `auto` | `auto` | `auto` |
| `--residency-swaps` | Strips `auto` | Preserved | Preserved |
| `--prefix-cache-tokens` | Strips `auto` | `auto` | `auto` |
| `HG_QASPLIT_SMIN` | Strips `auto` | `"auto"` | `"auto"` |
| `HG_COALESCE_DEFER` | Strips `auto` | `"auto"` | `"auto"` |
| `HG_POOL_AUTO_TASKS` | Strips `auto` | `"auto"` iff `cpu_threads >= 24`, else stripped | `"auto"` iff `cpu_threads >= 24`, else stripped |

### Capability Gating and Precedence

- **`lock_mem_ok` gate:**
  - Linux with `lock_mem_ok=False` (low `RLIMIT_MEMLOCK` or systemd user memlock limit `< 8 GiB`): forces `HG_HOST_EXPERT_MODE="mmap"` and removes `HG_HOST_EXPERT_PIN_MIB` across all 3 profiles so boot never fails.
  - Windows with `ram_mib >= 120000` (`128 GB` class) under `balanced` or `high-speed`: `lock_mem_ok=True` sets `HG_ARENA_PIN_GIB="0"` (direct-DMA arena); `lock_mem_ok=False` preserves standard `HG_ARENA_PIN_GIB="16"`.
  - `high-speed` direct-DMA arena activates when `ram_mib >= shard_mib + 12288` and `lock_mem_ok=True`: Windows sets `HG_ARENA_PIN_GIB="0"`, Linux removes `HG_HOST_EXPERT_MODE`, `HG_HOST_EXPERT_PIN_MIB`, and `HG_ARENA_PIN_GIB`.
- **`cpu_threads >= 24` gate:** `HG_POOL_AUTO_TASKS="auto"` is enabled only on hosts with `cpu_threads >= 24`, matching the M19-1 12-core divisibility finding.
- **Explicit operator overrides:** Explicit `--host-expert-mode` and `--specpilot` / `--no-specpilot` flags always take precedence over profile defaults. Model/runtime flags (`--pack`, `--native`, `--ple-gguf`, `--gguf`, `--expert-profile`, `--max-context`, `--batch`, `--prefill-chunk`, `--park`, `--park-budget`, `--vision`, `--lora`, `--draft-model`) are preserved without duplication.

## Two-Track `tuneup.sh` and `tuneup.ps1` Architecture

Both `tuneup.sh` (POSIX/Linux, pure LF, mode `100755`) and `tuneup.ps1` (Windows PowerShell 5.1+) strictly separate unprivileged config mutation from privileged OS kernel tuning:

1. **Track 1 (unprivileged user-space):**
   - Interactive choice `[1/2/3/S]` (`high-precision`, `balanced`, `high-speed`, skip) or CLI `--profile <level>` / `-Profile <level>` with optional `--engine-only` / `-EngineOnly`.
   - Applies the structural profile directly to `hydragen.json` via `engine/tools/configure.py --config ... --profile ...` with zero elevation.
2. **Track 2 (privileged OS tuning):**
   - Inspects host readiness via `configure.py --check-env` and builds a minimal idempotent plan for detected warnings only.
   - Interactive choice `[A/M/S]`: apply automatically (`sudo` / Administrator UAC), print manual commands (`--print-os-commands` / `-PrintOsCommands`), or skip (`--os-tuneup skip` / `-OsTuneup skip`).
   - Never mutates `hydragen.json` under `--print-os-commands` / `--os-only --os-tuneup skip`.
3. **Post-OS capability refresh:**
   - After Track 2 applies OS changes, Track 1 re-runs `configure.py --config ... --profile ...` in user-space (never inside `sudo`) so newly unlocked `lock_mem_ok` capabilities take effect immediately in `hydragen.json`.
4. **`install.{sh,ps1}` and `update.{sh,ps1}` forwarding:**
   - All four scripts validate `--profile` / `-Profile` and `--os-tuneup` / `-OsTuneup` (exiting `2` on invalid values).
   - Interactive `[Y/n]` acceptance forwards into two-track `tuneup.{sh,ps1}` without forcing `--yes` / `-Yes`, preserving both Track 1 `[1/2/3/S]` and Track 2 `[A/M/S]` prompts.
   - `update.sh` retains pure LF and final line `main "$@"; exit $?`.

## Pre-Registered Verification Plan

Target model family: `Qwen3.8-Flash-Next`.

### Stage 2.1 - Offline Contract Suites and Syntax Checks

Status: **PENDING - Phase 2**

Planned checks:
- Run all 16 offline Python contract suites with `PYTHONPATH=engine` (including `test_v040_m19b_profiles_and_tuneup.py`, `test_v040_m17b_pcie_and_tuneup.py`, `test_v034_configure_env_doctor.py`, `test_v034_installer_env_contract.py`, `test_hydragen_install_update_v022.py`, and `test_v040_m19a_runtime_autotuners.py`).
- Verify `bash -n` and pure LF on `tuneup.sh`, `install.sh`, and `update.sh`, plus PowerShell 5.1 AST parse (`0` errors) on `tuneup.ps1`, `install.ps1`, and `update.ps1`.
- Verify exact 9-file fence vs `ff891aff`, `0` C++/CUDA edits, pure ASCII on both new files, and `HYDRAGEN_VERSION == "0.3.6"`.

### Stage 2.2 - Live Read-Only Smoke and Temporary-Config 3-Profile Boot

Status: **PENDING - Phase 2**

Planned checks on `Qwen3.8-Flash-Next`:
- Read-only `tuneup.{sh,ps1} --print-os-commands` and `--check` (zero host mutation, zero elevation).
- Temporary-config boot smoke across all three profiles (`high-precision`, `balanced`, `high-speed`) verifying engine startup, `/health` readiness, and clean shutdown without touching the operator's production `hydragen.json`.
