# HydraGen

**High-concurrency MoE inference on consumer NVIDIA GPUs (12 GB–24 GB VRAM).**

HydraGen `v0.1.0` is a clean-sheet C++/CUDA serving engine (`hydragen_v2_serve`) built to run massive routed-expert MoE models (100B+ total parameters, 131k-token contexts) across multiple simultaneous agentic sessions on a single desktop GPU — Linux and Windows — without multi-GPU clusters or datacenter VRAM.

---

## Why HydraGen

Running a 100B-class MoE model on a 12 GB–24 GB GPU has two bottlenecks:

1. **Weights don't fit in VRAM.** Routed experts live in host RAM or on NVMe and stream into a dynamic VRAM expert cache on demand.
2. **Concurrent long-context conversations blow out both VRAM and scheduling.** Manually tuning fixed batch sizes for long contexts either leaves the GPU underutilized or crashes with OOM as sessions grow.

HydraGen solves this with a clean-sheet C++/CUDA serving core (`hydragen_v2_serve`) built for automatic, memory-aware concurrency:

- **Automatic Concurrency Batching — Just Set Your Context Window:** With `--batch auto` enabled by default, the **only sizing parameter you need to pick is `--max-context`** (e.g., `131072`). HydraGen automatically derives safe concurrency up to 16 active slots from your GPU's available VRAM, calibrates an admission floor, guards bulk-prefill headroom, coalesces arriving prefills (`HG_COALESCE_PREFILL=4`), switches into 2-lane CUDA-graphed ping-pong decode when 4+ streams run concurrently (`HG_PINGPONG=1`), and applies clean HTTP `429`/`503` backpressure when saturated — no manual batch-size tuning required.
- **Elastic VRAM & Paged KV (`VramPool` + `PagedKV` + `BasinKV`):** Full 131k-token contexts per stream with active-stream host KV spill (`HG_BASINKV=1`), automatic demand-aware prefill tier borrowing, and host/disk conversation parking (`HG_STATE_IO=1`).
- **Speculative Decoding:** Native DFlash2 drafter integration (`--draft dflash2 --draft-model <pack>`) with graphed verification.
- **Cross-Platform & Hybrid-CPU Aware:** Full CUDA-graph decode/verify support on both Linux and Windows, automatic P-core affinity and worker sizing on hybrid CPUs (`--pool-affinity auto`, `--threads` / `HG_POOL_THREADS`), and an opt-in hybrid pinned-hot + mmap-cold host expert tier (`HG_HOST_EXPERT_MODE=hybrid`) for memory-constrained hosts.
- **Configuration & Live Telemetry:** Clean `HG_*` environment controls, OpenAI-compatible HTTP API, live Monitor dashboard (`/`), `/metrics` JSON, `/health`, and Prometheus export.

---

## Benchmarks

> **Measured `v0.1.0` baseline (RTX 3080 Ti 12 GB, Qwen3.8-Flash-Next IQ3_XXS, `bench/agentic/` closed-loop matrix, seed 1234, binary `8030f9c4257dfbee466d66f5732e594c`):** the SLO (P95 TTFT < 2.0 s, P95 TPOT < 50 ms, error < 0.1%) passes at `growth-8k-C1` (18.9 tok/s, TTFT p95 1.90 s, TPOT p95 28.6 ms, 0% err) and `growth-16k-C1` (21.9 tok/s, 1.92 s, 28.2 ms, 0% err) via prefix-cache reuse; `4k–64k` canaries 100% PASS, `degeneracy.empty = 0` in every cell, `4k` C=16 batch invariance 2/64 divergent (mean similarity 0.969). Honest limits, all fixed in `v0.2.0`: sustained closed-loop C≥4 hits 503 VRAM-floor refusals (4,392 total) from the `vram_elastic` grow-back latch; 32k–128k multi-turn is blocked by a `StateIOService` restore-unwind livelock; 128k solo prefill exhausts KV at 78.8k tokens under `--vram-reserve-mib 1536`; and the default `--prefill-chunk 16` silently caps prefill at ~124 tok/s unless you pass `7168`. Full locked tables, refusal breakdown, warm/cold deltas and reproduction: [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Engine-level gate numbers (Gate 1 suite, byte-parity legs, ms01 all-ON board: PRIME 2010.4 tok/s prefill, C=4 fleet 77.6 tok/s, canary 5/5, zero refusals) are in `docs/reports/report-m6-release.md`.

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the test methodology, verification commands, and links to per-milestone engineering reports (`docs/reports/`) and archived `v0.0.2` measurements (`docs/archive/`).

---

## Quick Start (Build from Source)

> **Note:** Prebuilt `v0.1.0` release archives and updated `install.sh` / `install.ps1` installers are tracked for the `v0.1.0` release cut; the legacy root installer scripts still reference the archived `v0.0.2` binary. Use the source build below for `v0.1.0`.

### Requirements

- **GPU:** NVIDIA Ampere (`sm_80` / `sm_86`) or newer with **12 GB+ VRAM** (tested on RTX 3080 Ti 12 GB and RTX 3090 24 GB).
- **Host RAM:** **64 GB+** recommended for the default full-arena host expert tier (`HG_HOST_EXPERT_MODE=arena`); hosts with less RAM can opt into `HG_HOST_EXPERT_MODE=hybrid` with `HG_HOST_EXPERT_PIN_MIB=24576` (see [docs/TUNING.md](docs/TUNING.md)).
- **Storage:** NVMe SSD (~160 GB free for GGUFs + built pack + optional drafter).
- **Toolchain:** CUDA Toolkit 12/13 (`nvcc`), CMake, Ninja, Python 3.10+, and GCC/Clang (Linux) or Visual Studio 2022 Build Tools / MSVC (Windows).

### 1. Build `hydragen_v2_serve`

**Linux:**

```bash
git clone https://github.com/thirteenthd/hydragen.git && cd hydragen
python3 -m venv .venv
.venv/bin/pip install -U pip -r engine/requirements.txt -r engine/requirements-build.txt

cmake -S engine -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DHYDRAGEN_V2_KERNELS=ON \
  -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_WERROR=OFF \
  -DCMAKE_CUDA_ARCHITECTURES="86"   # 86=RTX 30, 89=RTX 40, 120=RTX 50

cmake --build build --target hydragen_v2_serve hydragen_v2_core_test -j "$(nproc)"
```

**Windows (x64 Native Tools / `vcvars64.bat` environment):**

```bat
git clone https://github.com/thirteenthd/hydragen.git && cd hydragen
py -3 -m venv .venv
.venv\Scripts\pip install -U pip -r engine\requirements.txt -r engine\requirements-build.txt

cmake -S engine -B build -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_AVX=ON -DGGML_AVX2=ON ^
  -DSTRATA_ENABLE_CUDA=ON ^
  -DHYDRAGEN_V2_KERNELS=ON ^
  -DSTRATA_BUILD_TESTS=OFF ^
  -DSTRATA_WERROR=OFF ^
  -DCMAKE_CUDA_ARCHITECTURES=86

cmake --build build --target hydragen_v2_serve hydragen_v2_core_test --parallel
```

Verify the engine unit suite (requires an idle GPU or ≥ 2 GiB free VRAM):

```bash
./build/hydragen_v2_core_test --unit
```

### 2. Fetch Model Weights & Build Pack

HydraGen shares Strata's on-disk model-pack layout (`--pack`, `--native`, `--ple-gguf`, optional `--draft-model`), so existing Strata model directories work without re-downloading. Full download and pack-build commands live in [docs/MODELS.md](docs/MODELS.md).

### 3. Configure and Serve

Create a local serving config (e.g., `hydragen-v010.json`) pointing `exe` at your built `hydragen_v2_serve` binary:

```json
{
  "exe": "./build/hydragen_v2_serve",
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

> **Note:** `--prefill-chunk 7168` engages the bulk-prefill pass (~2k tok/s); the `v0.1.0` default of `16` silently falls back to 16-token decode windows (~124 tok/s) — the default becomes `7168` in `v0.2.0`. `--vram-reserve-mib 1536` is the certified 12 GB value (512 is the 24 GB default).

```bash
# Linux
.venv/bin/python engine/serve/server.py --engine hydragen --config hydragen-v010.json

# Windows
.venv\Scripts\python.exe engine\serve\server.py --engine hydragen --config hydragen-v010.json
```

Endpoints:
- **OpenAI-compatible API:** `http://127.0.0.1:8181/v1/chat/completions` (and `/v1/models`, `/v1/messages/count_tokens`)
- **Live Dashboard & Monitor:** `http://127.0.0.1:8181/` (five HydraGen telemetry cards + slot view)
- **Health & Metrics:** `/health`, `/metrics` (JSON), `/metrics?format=prometheus`

To enable DFlash2 speculative decoding, add `--draft dflash2 --draft-model <path> --spec 4` to `args`. To add disk-backed conversation parking under `HG_STATE_IO=1`, add `--park ./park-disk --park-budget <bytes>`. See [docs/TUNING.md](docs/TUNING.md) for all `v0.1.0` flags and `HG_*` environment variables.

---

## Documentation

| Document | Purpose |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Clean-sheet `hydragen_v2` architecture, module map, memory tiers, and Strata boundary |
| [docs/TUNING.md](docs/TUNING.md) | `v0.1.0` shipped defaults, CLI flags, `HG_*` environment reference, and hardware profiles |
| [docs/MODELS.md](docs/MODELS.md) | Supported model artifacts, GGUF/pack/drafter layout, and download commands |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | `v0.1.0` benchmark status (pending agentic suite), test commands, and report links |
| [docs/UPSTREAM_DELTA.md](docs/UPSTREAM_DELTA.md) | Clean boundary between HydraGen `v0.1.0` and vendored Strata components |
| [docs/reports/](docs/reports/) | Per-milestone verification packets and gate reports |
| [docs/CHANGES.md](docs/CHANGES.md) | Complete notarized engineering ledger (every experiment, gate, and decision) |
| [docs/archive/](docs/archive/) | Archived `v0.0.2` / early Strata-fork design notes, milestones, and historical benchmarks |

---

## Roadmap

- **`v0.1.0` (current):** Clean-sheet `hydragen_v2_serve` engine, automatic context-driven concurrency batching (`--batch auto`, ping-pong decode, coalesced prefill, `StateIOService`, `BasinKV`), hybrid host expert tier, Windows + Linux CUDA graphs, and live Monitor telemetry.
- **`v0.2.0` (planned):** Decode and residency throughput optimizations (in-place expert hot-swap, GPU-side hit-plan building inside CUDA graphs, multi-stream prefill/decode overlap).
- **`v0.3.0` (planned):** Modular architecture adapters (`IModelArchAdapter` for additional MoE model families, pluggable drafter adapters, and modular looping / recurrent execution).

---

## Provenance & License

HydraGen builds on low-level quantized kernels, pack loading, and serving infrastructure from **[Strata](https://github.com/Niko1221/Strata)** (MIT, Niko1221); upstream attribution and commit history are preserved in `NOTICE` and `engine/`.

- HydraGen-authored code (`engine/include/hydragen/`, `engine/src/hydragen/`, top-level tooling and docs): **Apache-2.0** (`LICENSE`).
- Strata-derived code under `engine/`: **MIT** (`engine/LICENSE`, `NOTICE`).
