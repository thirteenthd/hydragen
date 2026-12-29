# HydraGen v0.4.0 M19-2: 3-Level Structural Profiles and Two-Track OS Tuneup (Certified Report)

Status: **Phase 2 Certified** at code commit `5a64fc7fd2b3e7f016247eb900068d58f813b1e8` (Stage 2.1 and Stage 2.2 pre-registered as PENDING in Phase 1; completed in Phase 2).

## Scope and Exact 9-File Fence

Base commit: `ff891afff9e5c94ce7fc70a7ba4af418bcfd7e2b` (`Ledger 596`; `0` C++/CUDA engine source edits; `HYDRAGEN_VERSION == "0.3.6"` untouched in `engine/src/hydragen/hydragen_serve.cpp`; `0` git tags).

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
   - After Track 2 applies OS changes, Track 1 re-runs `configure.py --config ... --profile ...` in user-space (never inside `sudo` or `-ElevatedChild`) so newly unlocked `lock_mem_ok` capabilities take effect immediately in `hydragen.json`.
4. **`install.{sh,ps1}` and `update.{sh,ps1}` forwarding:**
   - All four scripts validate `--profile` / `-Profile` and `--os-tuneup` / `-OsTuneup` (exiting `2` on invalid values).
   - Interactive `[Y/n]` acceptance forwards into two-track `tuneup.{sh,ps1}` without forcing `--yes` / `-Yes`, preserving both Track 1 `[1/2/3/S]` and Track 2 `[A/M/S]` prompts.
   - `update.sh` retains pure LF and final line `main "$@"; exit $?`.

## Stage 2.1 - Dual-Platform Offline Suites and Syntax Certification (`5a64fc7f`)

| Check | Scope | Result |
|---|---|---|
| Offline Python contract suites | `16/16` suites (`199` tests total, incl. `test_v040_m19b_profiles_and_tuneup.py` `15/15`, `test_v040_m17b_pcie_and_tuneup.py` `8/8`, `test_v034_configure_env_doctor.py` `53/53`, `test_v034_installer_env_contract.py` `5/5`, `test_hydragen_install_update_v022.py` `10/10`, `test_v040_m19a_runtime_autotuners.py` `6/6`) | **PASS (`0` failures)** |
| Shell syntax & LF / mode | `bash -n` on `tuneup.sh` (`100755`), `install.sh`, `update.sh` (`0` CR bytes, `update.sh` final line `main "$@"; exit $?`) | **PASS** |
| PowerShell 5.1 AST | `Parser::ParseFile` on `tuneup.ps1`, `install.ps1`, `update.ps1` (`0` errors) | **PASS** |
| Fence & hygiene | Exact 9-file fence vs `ff891aff`, `0` C++/CUDA files modified, pure ASCII new files, `0` CJK / banned tokens, `HYDRAGEN_VERSION == "0.3.6"` | **PASS** |

## Stage 2.2 - Live Read-Only OS Preview and 3-Profile `Qwen3.8-Flash-Next` Boot Smoke

### Leg A - Live Read-Only Track 2 Preview (`0` Elevation, `0` Config Mutations)

- **Windows:** `tuneup.ps1 -PrintOsCommands -Config <tmp>` exited `0` with `0` UAC elevation and byte-identical `<tmp>`, printing `# Run in an elevated PowerShell terminal:` + `powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c` for the 1 detected warning (`windows_power_plan`); `-Check` exited `2` matching `warning_count=1`.
- **Linux:** `tuneup.sh --print-os-commands --config <tmp>` exited `0` with `0` `sudo` execution and byte-identical `<tmp>`, printing `# Run with sudo:` + exact commands for all 4 detected warnings (`linux_swap_pressure`, `linux_cpu_power_governor`, `linux_systemd_user_memlock`, `linux_nvme_apst_latency`); `--check` exited `2` matching `warning_count=4`.

### Leg B - Live 3-Profile Temporary-Config Boot Smoke on `12 GB` `Qwen3.8-Flash-Next-IQ3_XXS`

Generated three temporary configs from a copy of production `hydragen.json` via unprivileged `./tuneup.sh --engine-only --no-service-restart --profile <level> --config <tmp>` and booted certified `hydragen_serve` (`ff891aff`, MD5 `62d2839475ad2bdd5156e84d47afe7ae`) for a 32-token greedy smoke (`temp=0`, `seed=42`). Because the Linux host reported `systemd_user_memlock = 8 MiB < 8 GiB` (`lock_mem_ok=False`), capability gating automatically applied `HG_HOST_EXPERT_MODE="mmap"` across all 3 profiles, while `24` logical CPU threads armed `HG_POOL_AUTO_TASKS="auto"` on `balanced` and `high-speed`:

| Profile | KV Banner (`kv_format`, `bytes/tok`) | `--vram-reserve-mib` | `expert_slots` | Ignored CLI Flags | `hydragen serve autotune:` | Tokens / `rc` / Leaks |
|---|---|---|---|---|---|---|
| `high-precision` | `int8` (`13,440 B/tok`) | `1536` | `3,600` | `0` | `0` lines (default OFF) | `32` / `0` / `0` |
| `balanced` | `k8v4` (`10,560 B/tok`) | `640` | `4,128` (`+528`) | `0` | `xover=1 min_t=4 flips=0 conf_auto=1 prefix_auto=1 prefix_tok=16384 smin_auto=1 defer_auto=1` | `32` / `0` / `0` |
| `high-speed` | `q4` (`7,680 B/tok`, `--spec 6`) | `512` | `4,224` (`+624`) | `0` | `xover=1 min_t=4 flips=0 conf_auto=1 prefix_auto=1 prefix_tok=16384 smin_auto=1 defer_auto=1` | `32` / `0` / `0` |

Production services on both hosts remained untouched and healthy (`loaded: true`, `engine: 0.3.6`) with unchanged production `hydragen.json`.
