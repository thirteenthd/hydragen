# HydraGen — Autonomous AI-Agent Installation & Verification Playbook

**Target release:** `v0.4.5`.

**Audience:** AI coding agents (Claude Code, Codex, OpenCode, Cursor, Antigravity, Hermes) installing,
updating, or verifying HydraGen on a user's host, and the humans supervising them. This is a
deterministic runbook: execute the steps in order, use exactly the commands shown, and report back with
the artifacts Step 4 asks for. Do not improvise alternative install paths.

---

## Hard Guardrails (read first)

1. **Repository-root installers only.** First-time installs use `./install.sh` (Linux) /
   `.\install.ps1` (Windows); in-place updates use `./update.sh` / `.\update.ps1`. **Never** invoke the
   inherited setup scripts under `engine/` — they belong to the vendored Strata surface and are not part
   of the HydraGen install path (see [docs/UPSTREAM_DELTA.md](UPSTREAM_DELTA.md), section 4, "Setup &
   Packaging Surface"). Nothing in this playbook, and nothing a HydraGen user is pointed at, routes
   through them.
2. **Never attach `--expert-profile` to `Qwen4-35B-A3B` or `Qwen3.6-35B-A3B`.**
   `engine/data/expert-profile.bin` is a per-artifact STRP routing-heat profile cut for
   `Qwen3.8-Flash-Next` only: its header carries layer/expert counts and the engine's
   `read_expert_profile` hard-refuses a profile cut for a different artifact. The installers attach it
   only to the two Flash-Next presets; for every other model the engine learns routing at boot.
3. **Never omit `-DSTRATA_WINDOW_MAX_T=16` or `-DHYDRAGEN_V2_KERNELS=ON` on any manual CMake
   configure.** `./install.sh` and `.\install.ps1` pass both automatically; only a manual build (the
   README's "Manual Build from Source" path) must spell them out.
4. **Check existing model directories before passing `--download-models` / `-DownloadModels`.** These
   downloads are tens of GB. List the target `--model-dir` / `-ModelDir` on the host first: an existing
   Strata or HydraGen model tree is reused as-is, and the installers print the exact fetch plan without
   downloading anything in dry-run mode.

---

## Step 1 — Host Pre-Flight Probe

Hard prerequisites: an NVIDIA Ampere-or-newer GPU (`compute_cap >= 8.0`) with `>= 12288 MiB` VRAM,
Python 3.10+, CUDA Toolkit 12/13 (`nvcc`), a C++ compiler, `git`, and free NVMe space. If any
prerequisite is missing, **stop and report the exact missing prerequisite** — do not guess, and do not
work around it.

**GPU probe (Linux and Windows PowerShell):**

```text
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader
```

Require `compute_cap >= 8.0` and `memory.total >= 12288` MiB on the card HydraGen will use.

**Linux:**

```bash
awk '/MemTotal/{print int($2/1024) " MiB RAM"}' /proc/meminfo   # host RAM
df -BG <model-dir-parent>                                       # free NVMe space (see below)
git --version
python3 -c 'import sys; assert sys.version_info >= (3, 10); print(sys.version)'
nvcc --version                                                  # CUDA Toolkit 12 or 13
g++ --version 2>/dev/null || clang++ --version                  # C++ compiler
```

**Windows (PowerShell):**

```powershell
[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)   # host RAM, GiB
Get-PSDrive D | ForEach-Object { '{0:N1} GB free' -f ($_.Free / 1GB) }            # free NVMe space
git --version
py -3 -c 'import sys; assert sys.version_info >= (3, 10); print(sys.version)'
nvcc --version                                                                   # CUDA Toolkit 12 or 13
# MSVC C++ toolchain: install.ps1 activates vcvars64.bat from Visual Studio 2022 Build Tools
# (workload Microsoft.VisualStudio.Workload.VCTools) via vswhere.exe:
& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * `
    -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
```

**Windows prebuilt archive prerequisite:** `hydragen-windows-cuda-x86_64.zip` bundles `cublas64_13.dll` (and its transitive dependency `cublasLt64_13.dll`) but not the Visual C runtime or UCRT, so the target host must have the Microsoft Visual C++ Redistributable installed (measured imports on `hydragen_serve.exe`: `msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`, and the `api-ms-win-crt-{runtime,string,convert,heap,environment,stdio,filesystem,math,locale}-l1-1-0.dll` set, alongside `kernel32.dll`, `advapi32.dll`, and `cublas64_13.dll`); if it is missing, the executable fails to start with a Windows missing-DLL error rather than a HydraGen message.

**Disk planning:** ~40 GB free for the direct-GGUF `Qwen4-35B-A3B` tiers (2 shards, no pack build);
~160 GB free for the `Qwen3.8-Flash-Next` pack layout (GGUF shards + built pack + optional drafter —
see [docs/MODELS.md](MODELS.md)).

---

## Step 2 — Model Preset & Hardware Posture Selection

The four canonical presets (exact slugs the installers accept; the legacy tier aliases `IQ3_XXS` /
`IQ3_S` still resolve to the Flash-Next pair but announce the canonical preset they landed on):

**12 GB–16 GB VRAM**

- `qwen4-35b-a3b-ud-iq3_xxs` — *recommended fast start*: direct 2-shard `--gguf` from
  `unsloth/Qwen4-35B-A3B-GGUF`, zero pack build, no external tokenizer (the `qwen4` tokenizer is read
  from the GGUF). The published GGUF carries an embedded MTP (`nextn`) block; with `--drafter auto`
  (the installer default) and no DFlash2 pack under `<model-dir>/dflash2/`, the engine pairs that MTP
  block with the ngram drafter and runs the pair as `hybrid`: the `mtp` leg proposes candidate
  continuations from the model's own next block, the ngram leg covers the rest, and neither needs an
  extra download or an extra model in VRAM.
- `qwen3.8-flash-next-iq3_xxs` — 100B-class routed-expert MoE, pack layout: `hf download` of the
  published shards plus `engine/tools/iq_pack.py` to build the pack (both run automatically under
  `--download-models` / `-DownloadModels`); an optional DFlash2 `.pack` under `<model-dir>/dflash2/`
  is auto-discovered.

**24 GB+ VRAM**

- `qwen4-35b-a3b-ud-q4_k_xl` — direct 2-shard `--gguf`, higher precision than the IQ3_XXS tier.
- `qwen3.8-flash-next-iq3_s` — pack layout, 24 GB tier (recommended with 64 GB+ host RAM).

**Custom GGUF:** `--gguf <shard-1.gguf>` (Linux) / `-Gguf <shard-1.gguf>` (Windows) loads any other
GGUF directly — split shards and the embedded tokenizer are auto-discovered.

**Host RAM posture (the installer decides automatically; verify it in the dry-run, do not set it by
hand):**

- Hosts with less than 24576 MiB RAM get `HG_HOST_EXPERT_MODE: "mmap"` in `hydragen.json`'s
  `"env"` block — zero pinned RAM, and no `HG_HOST_EXPERT_PIN_MIB` is written.
- Hosts at or above 24576 MiB RAM get `HG_HOST_EXPERT_MODE: "hybrid"` (pinned-hot complement +
  mmap-cold tail) for both the 35B and 100B tiers.
- MTP drafting residency (`HG_MTP_EXPERTS_VRAM`, engine default `auto`, and the installer does not
  write this key): on cards with less than 20480 MiB of total VRAM the MTP experts stay in host RAM,
  which is what keeps drafting free on a 12 GB card. At 20480 MiB or more they move into VRAM only
  when at least 1 GiB would still be free after them. Set `1` or `0` to force either side; `auto`
  follows the card.

**Windows WDDM notes (large-RAM hosts, `>= 96–128 GB`):**

- Cap how much of the expert arena is page-locked by adding `"STRATA_ARENA_PIN_GIB": "16"` to the
  `"env"` block of `hydragen.json` (accepted values: numeric GiB cap, `0` = pin the whole arena,
  `none` = leave it unregistered, `auto`). The server passes every `"env"` entry straight into the
  engine's environment.
- When desktop apps share GPU 0, keep `--vram-reserve-mib` at or above the installer's value (1536 on
  12 GB cards, 512 on 24 GB+ cards); raise it (e.g. to 2048) in `hydragen.json` if the desktop
  competes for VRAM.
- Omit `--draft-vocab` on 12 GB GPUs: the pruned draft-vocabulary table is auto-tiered on `>= 16 GB`
  cards and opt-in on 12 GB (see [docs/TUNING.md](TUNING.md)).

**Questions:** if the model choice, `--model-dir` / `-ModelDir`, or the LAN binding (`--lan` / `-Lan`
versus the default `127.0.0.1`) was not specified, ask the user **at most one concise question**
covering those, then proceed with the defaults above.

---

## Step 3 — Dry-Run Preview, Then Install (or Update)

Always preview first. Dry-run writes nothing and builds nothing:

```bash
# Linux
./install.sh --dry-run --model qwen4-35b-a3b-ud-iq3_xxs --model-dir /data/models --download-models
```

```powershell
# Windows (PowerShell)
.\install.ps1 -DryRun -Model qwen4-35b-a3b-ud-iq3_xxs -ModelDir D:\Models -DownloadModels
```

Verify in the dry-run output before executing:

- The CMake configure line carries `-DSTRATA_WINDOW_MAX_T=16` and `-DHYDRAGEN_V2_KERNELS=ON`.
- The generated `hydragen.json` block: `exe` points at `build-release/hydragen_serve` (`.exe` on
  Windows); `--vram-reserve-mib` is `1536` (12–16 GB cards) or `512` (24 GB+ cards); the Flash-Next
  presets carry `--expert-profile` pointing at `engine/data/expert-profile.bin`, the Qwen4 presets
  carry `--gguf` and no `--expert-profile`; hosts with less than 24576 MiB RAM add
  `HG_HOST_EXPERT_MODE: "mmap"`.
- With `--download-models` / `-DownloadModels`, the printed fetch plan uses `hf download` (plus
  `engine/tools/iq_pack.py` for pack presets) and says "no pack needed" for the Qwen4 presets.

Then execute:

```bash
# Linux
./install.sh --model <preset> --model-dir <dir> [--download-models] [--lan] [--install-service] \
  [--profile balanced] [--os-tuneup print|skip|auto]
```

```powershell
# Windows (PowerShell) — install.ps1 has no service flag
.\install.ps1 -Model <preset> -ModelDir <dir> [-DownloadModels] [-Lan] `
  [-Profile balanced] [-OsTuneup print|skip|auto]
```

`--lan` / `-Lan` binds `0.0.0.0` and sets `"allowed_hosts": ["*"]`; without it the server binds
`127.0.0.1` only. `--install-service` (Linux) writes and enables the systemd user unit
`hydragen.service`.

**Optional non-interactive tuning flags (`v0.4.0`):**

- `--profile balanced` / `-Profile balanced` (or `high-precision` / `high-speed`) applies the
  unprivileged Track 1 engine structural profile to `hydragen.json` with capability gating.
- `--os-tuneup print|skip|auto` / `-OsTuneup print|skip|auto` controls Track 2 privileged OS
  remediation non-interactively:
  - `print` (recommended for headless agents without elevation) emits exact manual admin commands
    with zero elevation.
  - `skip` skips privileged OS changes and keeps `hydragen.json` safely capability-gated.
  - `auto` applies detected host remediations when elevation is available.

**In-place update** of an existing checkout (newest `v*` release tag by default; builds before
restarting any running service and never overwrites `hydragen.json`, `park-disk/`, or `models/`).
In `v0.4.5`, Stage `M19-S` ships multi-turn `StateIO` coherence (deep `StateIO` adoption beating shallow shared-VRAM roots, unified `n_host == 0` / `n_host > 0` restore fundability, `HostPagePool` page pinning, `pages_dedup_host` disk completeness, and RAM->disk fallthrough), closed-loop runtime `MemAvailable`/`ullAvailPhys` host-RAM elasticity (`--state-io-host-mib auto`), unpinned idle-slot KV reclamation before `ExpertCache` shrink and on `end_slot()` grow-back, live-EWMA borrow-tail refill, `< 15.5 GB` concurrent prefill chunk capping (`4,096` rows), and safe Linux direct-DMA arena pinning (`HG_ARENA_PIN_GIB=0`) under `ram_mib >= shard_mib + 16384`.
In `v0.4.4`, Stage `M19-R` ships rank-major water-filled interleaved `ExpertCache` (`HG_RANK_MAJOR_TIER`, default on), matured `expert-usage.bin` live profile override (`HG_USAGE_OVERRIDE_PROFILE`, `windows >= 64`), `adapt_law=1` Window-only `slow_ewma_` and `0.70*u+0.30*sl` post-shrink hole-seating fixes, Windows WDDM `--pcie-frac auto` inert default (`HG_PCIE_WDDM_AUTO`), `pre_decode` residency drain, discrete-GPU `near_full_vram` SpecPilot band, and `solo_multichunk` pre-`bulk_open` headroom guard.
In `v0.4.3`, Stage `M19-P` ships residency auto-cadence and steady-state hysteresis (`-55%` to
`-72%` PCIe swap churn), solo speculative-verify PCIe offload with an empirical `ms/row` IMC
contention guard and barrier-synced `bw_cpu` calibration, true `SpecPilot` `plan_solo` pricing on
hybrid host-expert MoEs, and automatic hybrid CPU E-core pool recruitment (`HG_POOL_HYBRID_ECORES`).
The `v0.4.2` UTF-8-BOM-tolerant `configure.py` reads (`utf-8-sig`) and metadata-first
`StateIOService::index_park_dir()` scan (`0`-`fopen` page scan + 1-page manifest spot-check) are
retained:

```bash
# Linux:  [--tag vX.Y.Z | --main] [--no-restart] [--force-rebuild] [--profile balanced] [--os-tuneup print|skip|auto]
./update.sh --tag v0.4.5

# Windows (PowerShell):  [-Tag vX.Y.Z | -Main] [-NoRestart] [-ForceRebuild] [-Profile balanced] [-OsTuneup print|skip|auto]
.\update.ps1 -Tag v0.4.5
```

---

## Step 4 — Launch & End-to-End Health Verification (Definition of Done)

Start the server in the foreground, or rely on the unit if `--install-service` was used:

```bash
# Linux
.venv/bin/python engine/serve/server.py --engine hydragen --config hydragen.json --port 8080 --api-monitor

# Windows (PowerShell)
.venv\Scripts\python.exe engine\serve\server.py --engine hydragen --config hydragen.json --port 8080 --api-monitor

# Linux, when --install-service was used
systemctl --user status hydragen.service
```

**Definition of done — all three must pass:**

1. Poll `GET http://127.0.0.1:<port>/health` until it reports `"status": "ok"` and `"loaded": true`.
   Model load can take minutes (`update.sh` polls the same gate for up to ~2 minutes after a restart).
2. `GET http://127.0.0.1:<port>/v1/models` lists the loaded model id and its aliases.
3. One smoke request succeeds (use the `id` reported by `/v1/models`):

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "<id-from-v1-models>", "messages": [{"role": "user", "content": "Reply with OK."}], "max_tokens": 16}'
```

**Report back to the user:**

- OpenAI base URL: `http://<host>:<port>/v1`
- Monitor dashboard: `http://<host>:<port>/`
- Loaded model and aliases (from `/v1/models`, or `model_name` / `aliases` in `hydragen.json`)
- Config location: `hydragen.json` at the repository root (unless `--config` / `-ConfigPath` moved it)
- Client snippet — no API key is required unless one is configured:

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="not-required"
```

Example OpenCode `opencode.json` (adjust to your client's OpenAI-compatible provider settings):

```json
{
  "provider": {
    "openai": {
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "not-required" }
    }
  }
}
```
