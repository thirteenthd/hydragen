# Upstream Delta — HydraGen `v0.1.0` vs. Strata

HydraGen started as a concurrency-focused fork of **[Strata](https://github.com/Niko1221/Strata)** (MIT, Niko1221). In `v0.1.0`, the serving engine was rewritten as a **clean-sheet C++/CUDA core** (`engine/include/hydragen/` + `engine/src/hydragen/`) that builds alongside Strata's low-level libraries without linking Strata's legacy generation/verification engine.

---

## 1. Link-Time Boundary (`engine/cmake/hydragen_v2.cmake`)

| Layer | Used by `hydragen_v2_serve`? | Notes |
|---|---|---|
| `hydragen_v2_core` (`engine/src/hydragen/*`) | **Yes (100% HydraGen)** | Clean-sheet serving loop, VRAM pool, paged KV, BasinKV, StateIOService, bulk prefill, 2-lane graphed ping-pong decode, async residency, DFlash2 drafter, hybrid CPU pool sizing, `hg_env`. |
| `strata_kernels` + `strata_kernels_cpu` | **Yes (linked)** | Low-level quantized CUDA/CPU GEMM, IQ/Q6K/MMQ, attention, GDN, PLE, and CPU expert pool primitives. |
| `strata_artifact` | **Yes (linked)** | GGUF reader, native pack loader, tokenizer utilities. |
| Keep-list `strata_core` primitives | **Yes (compiled selectively)** | VMM range primitive (`vmm.cpp`), `expert_cache`, `expert_source`, `native_dense`, `native_head`, `conversation_memory`. |
| `strata_engine` (`verify.cpp`, `layer.cpp`, `session.cpp`, `mtp.cpp`, `dflash2.cpp`) | **No (deliberately excluded)** | Zero link dependency — verified by CMake link lines and `dumpbin`/`ldd` audits. |
| `engine/serve/` (Python HTTP front end) | **Yes (extended)** | Shared OpenAI-compatible HTTP layer extended with HydraGen `v0.1.0` posture parsing, `V2CensusLog`, `/metrics` `hydragen` block, Prometheus `hydragen:` series, Monitor UI cards, `hg_env.py`, and `hydragen-v2` drafting passthrough. |

---

## 2. Major HydraGen `v0.1.0` Subsystems (Net-New vs. Upstream Strata)

- **Elastic VRAM & Paged KV (`vram_pool`, `paged_kv`, `basin_kv`):** Unified VMM pool, 131k paged KV tables, and active-stream host KV spill (`HG_BASINKV=1`).
- **Coalesced Bulk Prefill (`bulk_prefill`, `pf_ffn`, `pf_ple_batch`):** Multi-slot wave coalescing (`HG_COALESCE_PREFILL=4`), chunk-wide PLE batching, and demand-aware VRAM expert-tier borrow (`HG_PF_TIER_KEEP_MIB`).
- **2-Lane CUDA-Graphed Ping-Pong Decode (`composition`, `step_executor`, `v2_kernels`):** Direct kernel composition with runtime CUDA driver patching (`libcuda.so.1` on Linux, `nvcuda.dll` on Windows) and overlapping dual-lane decode (`HG_PINGPONG=1`).
- **Dynamic Admission (`--batch auto`):** Calibrated admission floor, 512 MiB bulk headroom guard, and explicit HTTP `429`/`503` backpressure telemetry.
- **StateIOService (`state_io_service`):** Host-tier (2,048 MiB default) and optional disk-backed (`--park`) conversation state parking and prefix-cache restore.
- **Hybrid Host Expert Tier (`model_core`):** Opt-in bounded pinned-hot + mmap-cold host expert mode (`HG_HOST_EXPERT_MODE=hybrid`, `HG_HOST_EXPERT_PIN_MIB`) for lower anonymous RAM footprint.
- **Hybrid CPU Pool Placement & Sizing (`composition`, `hydragen_v2_serve`):** Automatic P-core affinity (`--pool-affinity auto`) and pure P-core worker sizing (`--threads` / `HG_POOL_THREADS`) on hybrid CPUs while preserving uniform-CPU defaults.
- **Unified `HG_*` Surface (`hg_env.hpp`, `hg_env.py`):** Consolidated environment lookup (`HG_*` > `HYDRAGEN_V2_*` > `STRATA_*`) with one-time deprecation warnings.

---

## 3. Historical Provenance

- The earlier `v0.0.2` Strata-fork campaign (`M-C1`–`M-C10c` CoW parks and disk-tier lineage) is preserved in [archive/](archive/) and recorded chronologically in [CHANGES.md](CHANGES.md).
- Upstream Strata commit history and licensing remain intact under `engine/` and [NOTICE](../NOTICE).
