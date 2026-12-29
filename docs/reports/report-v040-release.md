# HydraGen v0.4.0 Release Certification Report (Pre-Registered)

- **Release target:** `v0.4.0`
- **Base commit:** `80a9b0dd` (`80a9b0dd119946d7c511bf9ae5607394a810de4d`, `feat/v040-release`)
- **Models in scope:** `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B`
- **Status:** Pre-registered (Release Phase 1 in progress; Release Phase 2 certification pending)

---

## 1. Certified Feature Milestones Included in v0.4.0

All feature milestones below were completed and notarized prior to cutting the `v0.4.0` release branch:

| Milestone | Ledger | Summary |
|---|---|---|
| **M13** | `Ledger 589` | `QaSplit` latency-budgeted prefill/decode interleaving (`HG_PREFILL_INTERLEAVE`, `HG_INTERLEAVE_CHUNK_TOKENS=auto`), decode stream priority, async `BasinKV` host spill (`HG_BASIN_ASYNC_COPY`), residency-aware auto slice width, and headroom slow-path spill reap. |
| **M14** | `Ledger 590` | Split-plane quantized paged KV cache: `K8V8` (`--kv int8`) shipped default, `--kv k8v4` and full-Hadamard `--kv q4` opt-in, `--gdn-state bf16`, lossless routing guarantee (`0` routing approximation), and split-append vs FP16-reference self-test parity. |
| **M15** | `Ledger 591` | High-VRAM (`>= 85%` residency) auto-tiered `M7-A` fast combine + pure `D3` SM-wait whole-step conditional CUDA graph (`dev_hit_plan` `T=1..16`), plus 2-stage batched multi-target dense LoRA and host-transposed `float4` MoE LoRA (`HG_LORA_FUSED`). |
| **M16** | `Ledger 592` | Intra-window `DFlash2`/`MTP` -> `ngram` tail chaining, `0 B`-VRAM cross-slot verified reply corpus ring (`HG_NGRAM_CORPUS`), and dynamic 4-ring `SpecPilot`. |
| **M17-1** | `Ledger 593` | Instant-boot background sliced `ExpertCache` warmup, atomic persisted `HGUS` v1 `expert-usage.bin` self-profiling, and concurrency expert reranking. |
| **M17-2** | `Ledger 594` | Closed-loop concurrency-gated `--pcie-frac auto`, 3-way Monitor info popover, 12-probe `configure.py --check-env` host doctor, and idempotent `tuneup.{sh,ps1}` helpers. |
| **M18** | `Ledger 595` | Async `HGTD` v1 `INT8` tap flight recorder (`--record-draft-taps`), `0 B` `cudaMalloc` `kring_[0]` zero-recapture `DF2P` hot-reload (`RELOAD_DRAFTER` / `--watch-draft-model`), and local CUDA micro-trainer (`hydragen_train_drafter`). |
| **M19-1** | `Ledger 596` | Six zero-recapture closed-loop runtime auto-tuners (`--specpilot auto`, `--draft-conf auto`, `--residency-epoch/swaps auto`, `--prefix-cache-tokens auto`, `HG_QASPLIT_SMIN=auto`, `HG_COALESCE_DEFER=auto`, `HG_POOL_AUTO_TASKS=auto`). |
| **M19-2** | `Ledger 597` | Capability-gated 3-level structural tuning profiles (`high-precision` / `balanced` / `high-speed`), capability-gated `configure.py`, and strict two-track `tuneup.{sh,ps1}` separating unprivileged Track 1 `[1/2/3/S]` engine profiles from privileged Track 2 `[A/M/S]` OS tuning. |

---

## 2. Six-Stage Release Workflow Status

Per `docs/RELEASE_WORKFLOW.md`, the `v0.4.0` release follows a 6-stage gate sequence:

| Stage | Scope | Status | Notes |
|---|---|---|---|
| **Stage 1** | Version source (`HYDRAGEN_VERSION`), release prep, docs & pre-registered report | IN PROGRESS - Release Phase 1 | Wave 1 Lane 2 updates `README.md`, `docs/TUNING.md`, `docs/AGENT_INSTALL.md`, and creates this report. |
| **Stage 2** | Install/update pin tests & repository hygiene audit | IN PROGRESS - Release Phase 1 | `test_hydragen_install_update_v022.py` (`10/10` PASS) and diff hygiene checks run per lane. |
| **Stage 3** | Dual-platform `T=16` builds (`build-release/` Linux & Windows, plus `strata-vision`) | PENDING - Release Phase 2 | Requires `-DSTRATA_WINDOW_MAX_T=16`, `-DHYDRAGEN_V2_KERNELS=ON`, `-DSTRATA_ENABLE_CUDA=ON`. |
| **Stage 4** | Gate 1 (incl. `slow_kernel`), Gate 2 (`8/8`), and live `Qwen3.8-Flash-Next` & `Qwen4-35B-A3B` smoke | PENDING - Release Phase 2 | Live dual-platform verification across both target model families. |
| **Stage 5** | Multi-arch `tools/package_release.py` archives + `SHA256SUMS.txt` & pre-publish `file://` archive smoke | PENDING - Release Phase 2 | Includes `BUILD_INFO.json`, CUDA runtime closure, `EULA.txt`, and `GLIBC_FLOOR` (Linux). |
| **Stage 6** | Tag, `gh release create v0.4.0 --latest`, and live updater dogfood | PENDING - Release Phase 2 | Executed only after Stages 3-5 pass with exit code `0`. |

---

## 3. Pre-Registered Acceptance Criteria (Phase 2)

1. Dual-platform `T=16` release builds succeed cleanly with `hydragen_serve` and `strata-vision`.
2. Gate 1 (including `slow_kernel`) passes on both Linux and Windows builds.
3. Gate 2 achieves `8/8` parity across certified checks.
4. Live serving smoke passes for both `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B` (`/health`, `/v1/models`, completion response).
5. `tools/package_release.py` exits `0` with verified `BUILD_INFO.json`, `SHA256SUMS.txt`, and self-contained import/RUNPATH closure (`$ORIGIN:$ORIGIN/lib` on Linux).
6. Pre-publish `file://` archive smoke succeeds, followed by `gh release create v0.4.0 --latest` and live `./update.sh` / `.\update.ps1` dogfood.

---

## 4. Phase 2 Certification Receipts (To Be Populated)

- Linux build SHA / binary MD5 / archive SHA256: `PENDING - Release Phase 2`
- Windows build SHA / binary MD5 / archive SHA256: `PENDING - Release Phase 2`
- `strata-vision` SHA256 (Linux / Windows): `PENDING - Release Phase 2`
- Gate 1 (incl. `slow_kernel`): `PENDING - Release Phase 2`
- Gate 2 (`8/8`): `PENDING - Release Phase 2`
- Live `Qwen3.8-Flash-Next` & `Qwen4-35B-A3B` smoke: `PENDING - Release Phase 2`
- Pre-publish `file://` archive smoke: `PENDING - Release Phase 2`
- `gh release create v0.4.0 --latest` & live updater dogfood: `PENDING - Release Phase 2`
