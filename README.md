# HydraGen

**High-concurrency MoE inference on consumer NVIDIA GPUs (12 GB–24 GB VRAM).**

HydraGen `v0.4.5` is a modular, multi-model C++/CUDA serving engine (`hydragen_serve`) built to run routed-expert MoE models (35B-100B+ total parameters, 131k-token contexts) across multiple simultaneous agentic sessions on a single desktop GPU -- Linux and Windows -- without multi-GPU clusters or datacenter VRAM. `v0.4.5` ships Stage `M19-S` StateIO coherence, tier retention, and runtime host-RAM elasticity: deep `StateIO` restore beating shallow shared-VRAM roots (`ck_adopt`), unified `n_host == 0` / `n_host > 0` restore fundability, `HostPagePool` page pinning and `pages_dedup_host` disk completeness with RAM->disk fallthrough, closed-loop runtime `MemAvailable`/`ullAvailPhys` host-RAM elasticity (`--state-io-host-mib auto`), unpinned idle-slot KV reclamation before `ExpertCache` shrink and on `end_slot()` grow-back, live-EWMA borrow-tail refill (`ResidencyService::build_live_ranking`), concurrent `< 15.5 GB` `BulkPrefillPass` chunk capping (`4,096` rows), and safe Linux direct-DMA arena pinning (`HG_ARENA_PIN_GIB=0`) under verified RAM headroom.

---

## Why HydraGen

Running a 100B-class MoE model on a 12 GB–24 GB GPU has two bottlenecks:

1. **Weights don't fit in VRAM.** Routed experts live in host RAM or on NVMe and stream into a dynamic VRAM expert cache on demand.
2. **Concurrent long-context conversations blow out both VRAM and scheduling.** Manually tuning fixed batch sizes for long contexts either leaves the GPU underutilized or crashes with OOM as sessions grow.

HydraGen solves this with a clean-sheet C++/CUDA serving core (`hydragen_serve`) built for automatic, memory-aware concurrency:

- **Automatic Concurrency Batching — Just Set Your Context Window:** With `--batch auto` enabled by default, the **only sizing parameter you need to pick is `--max-context`** (e.g., `131072`). HydraGen automatically derives safe concurrency up to 16 active slots from your GPU's available VRAM, calibrates an admission floor, guards bulk-prefill headroom (`--prefill-chunk 7168` default), coalesces arriving prefills (`HG_COALESCE_PREFILL=4`), switches into 2-lane CUDA-graphed ping-pong decode when 4+ streams run concurrently (`HG_PINGPONG=1`), and latches HTTP requests in an engine-driven FIFO queue (`engine_full`) with zero `503` refusal storms under sustained load.
- **Multi-Model Modular Adapter Architecture (`M10` + `v0.3.1` Direct-GGUF):** Plug-in `IModelArchAdapter` + `RuntimeGeometry` (`Qwen4ExpAdapter` for `Qwen3.8-Flash-Next` & published 2-shard `unsloth/Qwen4-35B-A3B-GGUF` directly via `--gguf` with zero repacking, `Qwen35MoeAdapter` for `Qwen3.6-35B-A3B`) with automatic split-shard & PLE shard discovery, merged/quantized upstream GGUF tensor loading, `qwen4` `ignore_merges` tokenizer support, batched async pinned `update_pages`, and `--park` lazy write-back SSD-wear minimization (`0 B` redundant NVMe re-writes).
- **Elastic VRAM, Paged KV & Adaptive `BasinKV` (`VramPool` + `PagedKV` + `BasinKV` + `StateIO`):** Full 131k-token contexts per stream with **adaptive byte-budget `BasinKV` spillover thresholds** (auto-scaled by GPU VRAM tier and logical KV page size, `16,384 / 24,576` on 12 GB `Flash-Next`, `40,960 / 61,440` on 24 GB), default-ON content-addressed host KV deduplication (`HG_M9B_BASIN_DEDUP=1`, `18–36×` D2H reduction, `3.99×` active-spill host RAM), hybrid VRAM+host deep checkpointing past 24K (`HG_M9B_BASIN_CKPT=1`, `99.96%` warm-turn reuse up to 126K), direct `--park` hybrid disk restore, and default-ON single-layer `BasinKV` VRAM staging during bulk prefill (`+30.6%` 64K / `+50.2%` 126K cold prefill, `+0 MiB` VRAM, bit-exact).
- **Modular Speculative Decoding (`M11` + `M11-C`):** Pluggable `IDrafterAdapter` + `ISpecScheduler` supporting `Dflash2Adapter` (`--drafter dflash2`, `S1` `--draft-vocab` `>=16 GB` auto-tier + `S2` GDN commit CUDA graph), zero-VRAM model-agnostic `NgramSuffixAdapter` (`--drafter ngram`, `0 MiB` VRAM, `+58.6%..+141.8%` on code/JSON edits up to `251.9 tok/s` on `Qwen3.6-35B-A3B`), and tiered `HybridDrafterAdapter` (`--drafter hybrid | auto` combining zero-cost CPU n-gram hits with DFlash2 fallback and automatic model-compatibility fallback).
- **Looped-Core Execution, Native Strata Loop Adapters & Pluggable Multi-LoRA (`M12` + `M19-L`):** Logical-visit vs physical-layer decoupling via `ILayerSchedule` (`--loop-schedule` / `--layer-schedule`, single-pin `ExpertCache` with visit-weighted slot budgets), native `strata_dual_coda_loop_v1` dual-coda loop adapters (`--loop-adapter`, `--loop-passes 2|3`, `--loop-coda universal|compact`, `--loop-direct-t1` / `reasoning_effort: "none"` auto-`T=1` fast-skip, zero-capture-churn sticky `</think>` modulation, Ping-Pong / DFlash2 / MTP compatibility, and `configure.py --loop-adapter`), and GPU-side `ILoraAdapter` (`--lora <name>=<gguf>`, `--visit-lora`, per-request `"lora": "<name>"`) with single-graph heterogeneous multi-LoRA replay, `0.000e+00` base-row bit-exactness, and LoRA-salted prefix-cache isolation.
- **Cross-Platform & Hybrid-CPU Aware:** Full CUDA-graph decode/verify support on both Linux and Windows, automatic P-core affinity and worker sizing on hybrid CPUs (`--pool-affinity auto`, `--threads` / `HG_POOL_THREADS`), and an opt-in hybrid pinned-hot + mmap-cold host expert tier (`HG_HOST_EXPERT_MODE=hybrid`) for memory-constrained hosts.
- **Configuration & Live Telemetry:** Clean `HG_*` environment controls, OpenAI-compatible HTTP API, live Monitor dashboard (`/`), `/metrics` JSON, `/health`, and Prometheus export.

---

## Benchmarks

> **Measured `v0.2.0` full `4K–128K` agentic board (`the Linux RTX 3080 Ti 12 GB test host`, NVIDIA GeForce RTX 3080 Ti 12 GB @ 260.00 W enforced power limit, Ryzen 9 5900X / 60 GiB RAM, Qwen3.8-Flash-Next IQ3_XXS, `bench/agentic/` closed-loop matrix, seed 1234, zero `HG_*`/`STRATA_*` env overrides, binary md5 `35381b887c1f6bc529dfbca0f0d84610`):**
> - **All 6 stages (`4k`, `8k`, `16k`, `32k`, `64k`, `128k` × `fixed`+`growth` × `C=1..16`) completed (`rc=0`, 80 matrix cell runs + 12 warm-cold, 5,078 requests):** **`0` `refusals_503` and `0` `refusals_429`** (down from **`4,392` `refusals_503`** in `v0.1.0`), **`0`** `OVERLOADED`/`cuBLAS`/livelock/abort lines across 607,740 server log lines, and **`0` empty outputs** everywhere.
> - **SLO (`P95 TTFT < 2.0 s` ≤32k / `< 8.0 s` 128k, `P95 TPOT < 50 ms`, `err < 0.1%`):** **`growth-C1` PASSES at EVERY size `4k → 128k`** (8/80 cell runs: TTFT p95 `1.88–1.91 s`, TPOT p95 `27.6–28.8 ms`, pure decode `42.2–42.8 tok/s`, vs 2 cells in `v0.1.0`).
> - **`128k` fully unlocked:** `128k` canary battery **`1.00` at every C (`5/5` through `80/80`)** (up from `0.20` prefill-abort in `v0.1.0`); `fixed-C1` TTFT p95 improved **`-20%` to `-34%`** (`32k`: `23.74 s → 15.71 s`); batch invariance **`0/64` divergent (`sim 1.000`) at `4k–64k` `C=16`**.
> - **`v0.2.1` targeted fixes (`F1`–`F5`, verified on `the Linux RTX 3080 Ti 12 GB test host` RTX 3080 Ti 12 GB @ 260 W):**
>   - **`F5` (`HG_V021_PF_STAGE_BASIN=1`, default ON):** stages each QSA layer's spilled `BasinKV` pages into idle `ST_QSA` transient VRAM slack (`+0 MiB` peak VRAM, `0`-bit diff at `64K` & `126K`, `12/12` `18K–128K` needles, `0` leaks) — lifting `64K` cold pure prefill **`+30.6%`** (`1,631.8 → 2,131.8 tok/s`), cutting `64K` warm `~2.8K`-delta TTFT **`-39.6%`** (`3.37 s → 2.04 s`), and lifting `126K` cold pure prefill **`+50.2%`** (`1,341.6 → 2,014.8 tok/s`).
>   - **`F1`/`F2`/`F3`/`F4a`:** `BGEN` warm admissions now report real `cached_tokens` (`73.14%` on `growth-16k-C4` vs `0.0%` in `v0.2.0`) and physical `prefill_tok_s` (`1,396 tok/s`); `/v1/models` exposes top-level `"context_length"` (`0%` HTTP `400` errors on `fixed-128k-C1` vs `42.9%` in `v0.2.0`); `BDONE` & `/metrics` separate pure active decode, fleet decode share, and peer `bulk_prefill` pauses; `--batch auto` auto-scales `--prefix-cache-entries` to `16`.
> - **Remaining limits (tracked for `v0.4.0` `M13`):** high-concurrency pure decode under interleaved multi-slot bulk prefills (`fixed-64k C≥4`, `growth C≥8`) requires chunk-sliced prefill/decode interleaving (`M13`).
>
> Full `v0.2.0` `4K–128K` capability curves, `v0.2.1` targeted `F1–F5` deltas, hardware fingerprint, and reproduction: [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Per-milestone engineering reports (`M9-S`, `M7-C`, `M9-A`, `M9-B`, `M9-C`, `M9-D`, `v0.2.1`) live in [docs/reports/](docs/reports/).

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the test methodology, verification commands, and links to per-milestone engineering reports (`docs/reports/`) and archived `v0.0.2` measurements (`docs/archive/`).

---

## Quick Start

### Requirements

- **GPU:** NVIDIA Ampere (`sm_80` / `sm_86`) or newer with **12 GB+ VRAM** (tested on RTX 3080 Ti 12 GB and RTX 3090 24 GB).
- **Host RAM:** **64 GB+** recommended for the default full-arena host expert tier (`HG_HOST_EXPERT_MODE=arena`); hosts with less RAM (`32–48 GB`) are auto-configured with `HG_HOST_EXPERT_MODE=hybrid` by the installer (see [docs/TUNING.md](docs/TUNING.md)).
- **Storage:** NVMe SSD (~160 GB free for GGUFs + built pack + optional drafter).
- **Toolchain:** CUDA Toolkit 12/13 (`nvcc`), Python 3.10+, and GCC/Clang (Linux) or Visual Studio 2022 Build Tools / MSVC (Windows). `cmake` and `ninja` are installed automatically inside `.venv`.
- **Windows prebuilt archive:** Requires the Microsoft Visual C++ Redistributable installed on the target host (the archive does not bundle it; measured `hydragen_serve.exe` imports are `cublas64_13.dll`, `kernel32.dll`, `advapi32.dll`, `msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`, and the `api-ms-win-crt-{runtime,string,convert,heap,environment,stdio,filesystem,math,locale}-l1-1-0.dll` set) — a missing redistributable causes the exe to fail at launch with a Windows missing-DLL error rather than a HydraGen message.

### One-Command Install & In-Place Update

**First-time install** (creates self-contained `.venv`, builds canonical `T=16` `build-release/hydragen_serve`, auto-sizes GPU VRAM / CUDA arch / host RAM, creates `logs/` & `park-disk/`, and writes `hydragen.json`):

```bash
# Linux (add --download-models to fetch weights, --lan for 0.0.0.0, --install-service for systemd)
git clone https://github.com/thirteenthd/hydragen.git && cd hydragen
./install.sh --model qwen3.8-flash-next-iq3_xxs --model-dir ./models

# Windows (PowerShell)
git clone https://github.com/thirteenthd/hydragen.git; cd hydragen
.\install.ps1 -Model qwen3.8-flash-next-iq3_xxs -ModelDir .\models
```

Model presets: `qwen3.8-flash-next-iq3_xxs`, `qwen3.8-flash-next-iq3_s` (Strata pack layout:
`--pack` / `--native` / `--ple-gguf`), and `qwen4-35b-a3b-ud-iq3_xxs`,
`qwen4-35b-a3b-ud-q4_k_xl` (published 2-shard GGUFs loaded directly with `--gguf` — no pack, no
`--ple-gguf`, no external tokenizer). The legacy tier aliases `IQ3_XXS` / `IQ3_S` still work, and
`--gguf <path>` takes any other GGUF directly.

**In-place update** (fetches latest release tag `v*` by default, or pass `--main` / `--tag vX.Y.Z`; builds `build-release/hydragen_serve` before restarting any running `hydragen.service`, never overwriting `hydragen.json`, `park-disk/`, or `models/`):

```bash
# Linux
./update.sh

# Windows (PowerShell)
.\update.ps1
```

Ready-to-customize config templates also ship in `configs/hydragen-12gb-iq3xxs.json` (Profile A, 12 GB), `configs/hydragen-24gb-iq3s.json` (Profile B, 24 GB), `configs/hydragen-12gb-qwen4-iq3xxs.json` and `configs/hydragen-24gb-qwen4.json` (the same two profiles on published Qwen4-35B-A3B GGUFs, loaded directly with `--gguf`).

### Install with an AI Agent

Prefer an agent? Paste the prompt below into Claude Code, Codex, OpenCode, Cursor, Antigravity, or
Hermes and it will install and verify HydraGen on your host, following a deterministic playbook
(pre-flight probe, preset selection, dry-run preview, health-gated launch):

```text
Read https://raw.githubusercontent.com/thirteenthd/hydragen/main/docs/AGENT_INSTALL.md and follow it
exactly to install and verify HydraGen on this host. If that URL is unreachable, use the local copy at
docs/AGENT_INSTALL.md instead. Ask at most one question if the model choice, model directory, or LAN
binding is unclear, and never use anything outside the repository-root installers.
```

The playbook is maintained in-repo as [docs/AGENT_INSTALL.md](docs/AGENT_INSTALL.md).

### Manual Build from Source

**Linux:**

```bash
git clone https://github.com/thirteenthd/hydragen.git && cd hydragen
python3 -m venv .venv
.venv/bin/pip install -U pip -r engine/requirements.txt -r engine/requirements-monitor.txt -r engine/requirements-build.txt

.venv/bin/cmake -S engine -B build-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DHYDRAGEN_V2_KERNELS=ON \
  -DSTRATA_WINDOW_MAX_T=16 \
  -DGGML_AVX=ON -DGGML_AVX2=ON \
  -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_WERROR=OFF \
  -DCMAKE_CUDA_ARCHITECTURES="86-real"   # 86-real=RTX 30, 89-real=RTX 40, 120-real=RTX 50

.venv/bin/cmake --build build-release --target hydragen_serve hydragen_v2_core_test -j "$(nproc)"
```

**Windows (x64 Native Tools / `vcvars64.bat` environment):**

```bat
git clone https://github.com/thirteenthd/hydragen.git && cd hydragen
py -3 -m venv .venv
.venv\Scripts\pip install -U pip -r engine\requirements.txt -r engine\requirements-monitor.txt -r engine\requirements-build.txt

.venv\Scripts\cmake.exe -S engine -B build-release -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_AVX=ON -DGGML_AVX2=ON ^
  -DSTRATA_ENABLE_CUDA=ON ^
  -DHYDRAGEN_V2_KERNELS=ON ^
  -DSTRATA_WINDOW_MAX_T=16 ^
  -DSTRATA_BUILD_TESTS=OFF ^
  -DSTRATA_WERROR=OFF ^
  -DCMAKE_CUDA_ARCHITECTURES=86-real

.venv\Scripts\cmake.exe --build build-release --target hydragen_serve hydragen_v2_core_test --parallel
```

Verify the engine unit suite (requires an idle GPU or ≥ 2 GiB free VRAM):

```bash
./build-release/hydragen_v2_core_test --unit
```

### 2. Fetch Model Weights & Build Pack

HydraGen shares Strata's on-disk model-pack layout (`--pack`, `--native`, `--ple-gguf`, optional `--draft-model`), so existing Strata model directories work without re-downloading. Full download and pack-build commands live in [docs/MODELS.md](docs/MODELS.md).

### 3. Configure and Serve

Create a local serving config (e.g., `hydragen-v020.json`) pointing `exe` at your built `hydragen_serve` binary:

```json
{
  "exe": "./build/hydragen_serve",
  "args": [
    "--pack", "/data/models/packs/iq3_xxs",
    "--native", "/data/models/models/IQ3_XXS/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
    "--ple-gguf", "/data/models/models/IQ3_XXS/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
    "--expert-profile", "./engine/data/expert-profile.bin",
    "--max-context", "131072",
    "--batch", "auto",
    "--prefill-chunk", "7168",
    "--vram-reserve-mib", "1536"
  ],
  "tokenizer": "/data/models/packs/iq3_xxs/tokenizer",
  "model_name": "qwen3.8-flash-next-iq3_xxs",
  "host": "127.0.0.1",
  "port": 8181,
  "gpu": 0,
  "open_browser": false
}
```

Launch the OpenAI-compatible server and live dashboard:

> **Note:** In `v0.2.0`, `--prefill-chunk 7168` and all `M9-B` `BasinKV` dedup / deep-checkpoint / hybrid-restore levers (`HG_M9B_BASIN_DEDUP`, `HG_M9B_BASIN_CKPT`, `HG_M9B_BASIN_HYBRID_RESTORE`) are enabled by default. `--vram-reserve-mib 1536` is the certified 12 GB value (`512` is the 24 GB default).

```bash
# Linux
.venv/bin/python engine/serve/server.py --engine hydragen --config hydragen-v020.json

# Windows
.venv\Scripts\python.exe engine\serve\server.py --engine hydragen --config hydragen-v020.json
```

Endpoints:
- **OpenAI-compatible API:** `http://127.0.0.1:8181/v1/chat/completions` (and `/v1/models`, `/v1/messages/count_tokens`)
- **Live Dashboard & Monitor:** `http://127.0.0.1:8181/` (five HydraGen telemetry cards + slot view)
- **Health & Metrics:** `/health`, `/metrics` (JSON), `/metrics?format=prometheus`

To enable DFlash2 speculative decoding, add `--draft dflash2 --draft-model <path> --spec 4` to `args`. To add disk-backed conversation parking under `HG_STATE_IO=1`, add `--park ./park-disk --park-budget <bytes>`. See [docs/TUNING.md](docs/TUNING.md) for all `v0.2.0` flags and `HG_*` environment variables.

---

## Documentation

| Document | Purpose |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Clean-sheet `hydragen_v2` architecture, module map, memory tiers, and Strata boundary |
| [docs/TUNING.md](docs/TUNING.md) | `v0.2.0` shipped defaults, CLI flags, `HG_*` environment reference, and hardware profiles |
| [docs/MODELS.md](docs/MODELS.md) | Supported model artifacts, GGUF/pack/drafter layout, and download commands |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Full `v0.2.0` vs `v0.1.0` `4K–128K` agentic benchmark tables, test commands, and report links |
| [docs/UPSTREAM_DELTA.md](docs/UPSTREAM_DELTA.md) | Clean boundary between HydraGen `v0.2.0` and vendored Strata components |
| [docs/reports/](docs/reports/) | Per-milestone verification packets and gate reports |
| [docs/CHANGES.md](docs/CHANGES.md) | Complete notarized engineering ledger (every experiment, gate, and decision) |
| [docs/archive/](docs/archive/) | Archived `v0.0.2` / early Strata-fork design notes, milestones, and historical benchmarks |

---

## Roadmap

- **`v0.3.0` / `v0.3.1`:** `v0.3.0` (modular `IModelArchAdapter` + Direct `--gguf`, `DFlash2` `S1`/`S2` + zero-VRAM `NgramSuffixAdapter` + two-threshold `HybridDrafterAdapter`, adaptive byte-budget `BasinKV`, `M12` looped-core schedules & GPU multi-LoRA), and `v0.3.1` (direct `--gguf` support for published 2-shard `unsloth/Qwen4-35B-A3B-GGUF` models with `nextn_predict_layers` MTP subtraction, merged `attn_qkv_gate`/`hc_*_down_inject`/`ssm_beta_alpha` & quantized dense loading, runtime `head_dim=128` `PleTable` + runtime PLE/HC dims, and `tokenizer.ggml.pre == "qwen4"` `ignore_merges=True` parity).
- **`v0.3.5`:** multimodal vision support (`V1`–`V5`) — a `--vision` arm on the serve protocol (`GENI`/`BGENI`) that reads the encoder's `SVE1` embedding file for a prompt's image pads, `M-RoPE` position advance for pictures that ride the bulk prefill pass, a conversation-cache view of picture cells so a repeated picture is adopted rather than recomputed, and a vision encoder that runs CPU-default and unconditional (`strata-vision` with no `--gpu`, holding host RAM and no CUDA context).  The encoder's picture reader is selectable between this project's tower and the upstream `mtmd` tower, and both answer the same facts on the same pictures.
- **`v0.3.6`:** `StateIOService` unified host RAM budget (`manifest_bytes + HostPagePool <= host_budget_bytes`) with linear ancestor supersession and coherent `--park` manifest-first disk eviction + boot zombie/orphan sweep (`S1`–`S2`), truthful Monitor `Conversation cache (RAM)` and `Park disk tier` telemetry cards separating active VRAM prefix state from the StateIO RAM tier (`S3`), Windows PowerShell 5.1 `py.exe -3` splatting and `New-HydraGenConfig --vision` installer fixes (`S4`), and standalone `Qwen3.8-Flash-Next` MTP `rt/` pack support in both `--drafter mtp` and `--drafter hybrid` (`ngram+mtp`, `S5`).
- **`v0.4.0`:** Six certified feature milestones (`M13`–`M19`) across serving concurrency, memory efficiency, high-VRAM speed, speculation, self-tuning, and operator ergonomics:
  - **M13:** `QaSplit` latency-budgeted prefill/decode interleaving (`HG_PREFILL_INTERLEAVE`, `HG_INTERLEAVE_CHUNK_TOKENS=auto`) and async `BasinKV` host spill (`HG_BASIN_ASYNC_COPY`).
  - **M14:** Split-plane quantized paged KV cache (`--kv int8|k8v4|q4`) with bit-exact FP16 reference parity and multi-session capacity expansion.
  - **M15:** High-VRAM (`>= 85%` residency) auto-tiered `M7-A` fast combine + `D3` whole-step conditional CUDA graph (`dev_hit_plan` `T=1..16`), plus 2-stage batched multi-target dense LoRA and host-transposed `float4` MoE LoRA (`HG_LORA_FUSED`).
  - **M16:** Intra-window `DFlash2`/`MTP` -> `ngram` tail chaining, `0 B`-VRAM cross-slot verified reply corpus ring (`HG_NGRAM_CORPUS`), and dynamic 4-ring `SpecPilot`.
  - **M17:** Instant-boot background sliced `ExpertCache` warmup + atomic persisted `HGUS` v1 `expert-usage.bin` self-profiling (`M17-1`), plus closed-loop concurrency-gated `--pcie-frac auto` with 3-way Monitor info popover, 12-probe `configure.py --check-env` host doctor, and idempotent `tuneup.{sh,ps1}` (`M17-2`).
  - **M18:** Async `HGTD` v1 `INT8` tap flight recorder (`--record-draft-taps`), `0 B` `cudaMalloc` `kring_[0]` zero-recapture `DF2P` hot-reload (`RELOAD_DRAFTER` / `--watch-draft-model`), and local CUDA micro-trainer (`hydragen_train_drafter`).
  - **M19:** Six zero-recapture closed-loop runtime auto-tuners (`--specpilot auto`, `--draft-conf auto`, `--residency-epoch/swaps auto`, `--prefix-cache-tokens auto`, `HG_QASPLIT_SMIN=auto`, `HG_COALESCE_DEFER=auto`, `HG_POOL_AUTO_TASKS=auto`) (`M19-1`), plus capability-gated 3-level structural tuning profiles (`high-precision` / `balanced` / `high-speed`) and strict two-track `tuneup.{sh,ps1}` separating unprivileged engine profiles from privileged OS tuning (`[A/M/S]`) (`M19-2`).
- **`v0.4.1`:** Native Strata dual-coda loop adapter (`M19-L`, `strata_dual_coda_loop_v1`) supporting `--loop-adapter <safetensors>`, `--loop-passes 2|3`, `--loop-coda universal|compact`, `--loop-direct-t1` / `reasoning_effort: "none"` auto-`T=1` fast-skip, zero-capture-churn sticky `</think>` modulation (`248069`), per-request `loop_passes` validation across `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`, Ping-Pong / DFlash2 / MTP compatibility, prefix-cache isolation across `T=1`/`T=N` and coda modes, and `configure.py --loop-adapter` inspection and verification.
- **`v0.4.2`:** Stage `M19-H` autotune and park-scan fixes:
  - Elastic expert-tier-aware `--prefix-cache-tokens auto` (`98,304..131,072` on 24 GB GPUs, `>= 37,440..65,536` on 12 GB `k8v4`), eliminating the `16,384` clamp.
  - Active-pool-thread gate on `HG_POOL_AUTO_TASKS=auto` (`0` below 16 pool threads, `32` at `>= 16` threads).
  - Solo `--specpilot auto` context-jump reset, residency-scaled slope, cumulative `DraftConfAutotuner` floor (`[0.12, 0.25]`), high-VRAM `C=2` crossover guard, and host-expert `HG_MTP_MAX_STEPS` cap (`2` host / `3` VRAM).
  - Metadata-first `StateIOService::index_park_dir()` (`0`-`fopen` page scan + 1-page manifest spot-check) and UTF-8-BOM-tolerant `configure.py`.
- **`v0.4.5` (current):** Stage `M19-S` StateIO coherence, tier retention, and runtime host-RAM elasticity:
  - Multi-turn `StateIO` 0-restore fix: deep `StateIO` adoption beats shallow shared-VRAM prefix hits (`ck_adopt`), unified `n_host == 0` / `n_host > 0` restore fundability, `HostPagePool` `pin_count` preventing zombie `RamManifest`s, `pages_dedup_host` disk completeness on eviction, and clean RAM->disk fallthrough.
  - Closed-loop runtime `MemAvailable`/`ullAvailPhys` `StateIO` host-RAM elasticity (`--state-io-host-mib auto`, `HG_STATE_IO_HOST_MIB`, `HG_STATE_IO_MIN_FREE_RAM_MIB`, up to 16/24 GiB with immediate pressure shrink and coherent disk eviction; explicit numeric pins remain strictly invariant).
  - Unpinned idle-slot KV reclamation (`reclaim_idle_slot_kv_for_vram`) before `ExpertCache` shrink and on unconditional `end_slot()` grow-back, live-EWMA borrow-tail refill (`build_live_ranking` + `fill_expert_tier_with_ranking`), concurrent `< 15.5 GB` `BulkPrefillPass` `4,096`-row chunk cap (`HG_CONCURRENT_PREFILL_CHUNK_TOKENS`), and safe Linux `HG_ARENA_PIN_GIB="0"` under `ram_mib >= shard_mib + 16384`.
- **`v0.4.4`:** Stage `M19-R` rank-major residency and usage override:
  - Rank-major water-filled interleaved `ExpertCache` (`HG_RANK_MAJOR_TIER`, default on) with per-layer slot ownership tables and post-close device sync before `vmm_.reset()`.
  - Matured `expert-usage.bin` live profile override (`HG_USAGE_OVERRIDE_PROFILE`, default on, `windows >= 64`) with full-tail usage ranking across all `(layer, expert)` pairs.
  - `adapt_law=1` Window-only `slow_ewma_` update loop and `0.70*u+0.30*sl` post-shrink hole-seating fixes (plus interleaved fallback traversal).
  - Windows WDDM `--pcie-frac auto` inert default (`HG_PCIE_WDDM_AUTO`, default `0`), `pre_decode` residency drain, widened discrete-GPU `near_full_vram` SpecPilot band, and `solo_multichunk` pre-`bulk_open` headroom guard.
- **`v0.4.3`:** Stage `M19-P` spec-verify and residency fixes:
  - Residency auto-cadence and steady-state hysteresis (`-55%` to `-72%` PCIe swap churn) honoring `Burst 12` / `Normal 32` / `Quiet 64` cadences with `1.12x` steady-state hysteresis and `steady_cap`.
  - Solo speculative-verify PCIe offload with empirical `ms/row` probe-off IMC contention guard (`0.35x` fast backoff) and barrier-synced `bw_cpu` calibration.
  - True `SpecPilot` `plan_solo` pricing on hybrid host-expert MoEs (`near_full_vram` guard and widened `max_dw` clamp).
  - Automatic hybrid CPU E-core pool recruitment (`HG_POOL_HYBRID_ECORES`, default `1`/`auto`).

---

## Provenance & License

HydraGen builds on low-level quantized kernels, pack loading, and serving infrastructure from **[Strata](https://github.com/Niko1221/Strata)** (MIT, Niko1221); upstream attribution and commit history are preserved in `NOTICE` and `engine/`.

- HydraGen-authored code (`engine/include/hydragen/`, `engine/src/hydragen/`, top-level tooling and docs): **Apache-2.0** (`LICENSE`).
- Strata-derived code under `engine/`: **MIT** (`engine/LICENSE`, `NOTICE`).
