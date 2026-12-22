# HydraGen `v0.2.1` Architecture

HydraGen `v0.2.1` runs on a clean-sheet C++/CUDA serving core (`hydragen_v2_core` / `hydragen_serve`) written under `engine/include/hydragen/` and `engine/src/hydragen/`.

## 1. Clean-Sheet Boundary (`engine/cmake/hydragen_v2.cmake`)

`hydragen_serve` reuses Strata's low-level primitives — quantized CUDA/CPU kernels (`strata_kernels`, `strata_kernels_cpu`), model/pack loaders (`strata_artifact`), low-level VMM/cache/expert-source building blocks (`strata_core`, `strata_plan`), and the Python HTTP front end (`engine/serve/`) — while maintaining a strict link-time boundary:

- **`strata_engine` is never linked** into `hydragen_v2_core`, `hydragen_serve`, or `hydragen_v2_core_test`.
- The legacy generation, verification, and drafting pipeline (`layer.cpp`, `session.cpp`, `verify.cpp`, `mtp.cpp`, `dflash2.cpp`) stays completely off the HydraGen `v0.2.1` execution path.
- `hydragen_serve` communicates with `engine/serve/server.py` over the line protocol, emitting its own `INFO engine=0.2.1 ...` posture banner, `BGEN` warm-reuse accounting, pure active/fleet `BDONE` decode timing, and live census lines (`basinkv`, `pingpong`, `coalesce`, `admit`, `host_experts`, `state_io`).

## 2. System Overview

```mermaid
flowchart TD
    Client["OpenAI / HTTP Clients"] --> Server["engine/serve/server.py<br/>(API, Coalescing, Monitor UI, /metrics)"]
    Server --> ServeBin["hydragen_serve<br/>(Scheduler, --batch auto, Protocol)"]
    ServeBin --> BulkPF["bulk_prefill + pf_ffn + pf_ple_batch<br/>(Coalesced Multi-Slot Prefill)"]
    ServeBin --> StepExec["step_executor + composition<br/>(2-Lane Graphed Ping-Pong Decode)"]
    StepExec --> Draft["dflash2_drafter<br/>(Optional DFlash2 Speculative Decode)"]
    StepExec --> Residency["residency_service<br/>(Async Adaptive VRAM Expert Cache)"]
    ServeBin --> StateIO["state_io_service<br/>(Host RAM + Disk Session Parking)"]
    StepExec --> PagedKV["paged_kv + basin_kv<br/>(VRAM Paged KV + Host Spill)"]
    BulkPF --> VramPool["vram_pool<br/>(VMM Elastic VRAM & Tier Borrow)"]
    PagedKV --> VramPool
    Residency --> ModelCore["model_core<br/>(Expert Arena / Hybrid Pinned+Mmap Host Tier)"]
    ModelCore --> Storage["NVMe GGUF / Pack Files"]
```

## 3. Subsystem Map

| Component | Source Files | Responsibility |
|---|---|---|
| **Configuration & Defaults** | `include/hydragen/hg_env.hpp`, `serve/hg_env.py` | Centralized `HG_*` environment lookup and `v0.2.1` default-posture predicates across C++ and Python (including default-ON `HG_M9B_BASIN_DEDUP`, `HG_M9B_BASIN_CKPT`, `HG_M9B_BASIN_HYBRID_RESTORE`, and `HG_V021_PF_STAGE_BASIN`). |
| **Model & Host Expert Tiers** | `model_core.hpp`, `model_core.cpp` | Loads dense packs, native GGUF routed experts, PLE tables, and expert-routing profiles. Supports `arena` (default full host RAM arena) and opt-in `hybrid` (bounded pinned-hot complement + mmap-cold file tier via `HG_HOST_EXPERT_MODE=hybrid`, releasing duplicate page-cache pages post-pin). |
| **Elastic VRAM Pool** | `vram_pool.hpp`, `vram_pool.cpp` | Manages CUDA VMM ranges, VRAM reserve headroom (`--vram-reserve-mib`), and elastic borrowing between the VRAM expert cache and bulk-prefill scratch. |
| **Paged KV & BasinKV** | `paged_kv.hpp/.cpp`, `basin_kv.hpp/.cpp` | Paged KV-cache allocation per stream up to 131k context (`--max-context 131072`) plus **BasinKV** (`HG_BASINKV=1`), which spills cold KV pages of active long-context streams to content-addressed, refcounted host RAM (`HG_M9B_BASIN_DEDUP=1`, default 2,048 MiB budget, hot window 16,384 tokens, spill threshold 24,576 tokens) with generation-guarded LRU caching and hybrid VRAM+host prefix checkpointing (`HG_M9B_BASIN_CKPT=1`). |
| **Bulk Prefill** | `bulk_prefill.cpp`, `pf_ffn.cu`, `pf_ple_batch.cu` | Chunked (`--prefill-chunk 7168` default) and coalesced multi-slot prefill (`HG_COALESCE_PREFILL=4`) with chunk-wide PLE batching, demand-aware VRAM tier borrowing (`v2_auto_pf_tier_keep_mib`: keeps up to 4,086 MiB on ≤ 8 GiB expert tiers, or borrows only the exact pass footprint on 24 GB+ GPUs), and default-ON single-layer `BasinKV` H2D staging into idle `ST_QSA` VRAM slack (`HG_V021_PF_STAGE_BASIN=1`, `+0 MiB` extra VRAM, bit-exact). |
| **Unified Step Composition & Ping-Pong** | `composition.hpp/.cpp`, `step_executor.hpp/.cpp`, `v2_kernels.cu` | Direct composition of QSA, GDN, PLE, and MoE kernels with CUDA graph capture and in-place parameter patching via `libcuda.so.1` (Linux) or `nvcuda.dll` (Windows). Splits decode windows of width ≥ 4 (`HG_PINGPONG_MIN_T=4`) into two overlapping ping-pong lanes (`HG_PINGPONG=1`). |
| **CPU Expert Pool & Hybrid Affinity** | `composition.cpp` + `strata/kernels/cpu/pool.hpp` | Runs GPU-miss experts on the CPU worker pool. Automatically detects hybrid P/E-core topologies (`--pool-affinity auto`, `v2_resolve_pool_threads()`), sizing to `max(1, p_cores - 1)` P-cores on hybrid CPUs and 11 workers on uniform CPUs unless overridden by `--threads` / `HG_POOL_THREADS`. |
| **Async Residency Service** | `residency_service.hpp/.cpp` | Tracks live expert routing hotness and asynchronously swaps cold VRAM expert slots with hot experts from host memory between decode windows. |
| **StateIO & Prefix Cache** | `state_io_service.hpp/.cpp` | Saves and restores multi-turn conversation state (hybrid VRAM+BasinKV pages + GDN/recurrent state) across an in-memory host tier (2,048 MiB default when `HG_STATE_IO=1`) and optional cross-boot disk directory (`--park <dir>`), with direct `BasinKV` ↔ `StateIOService` host/disk spill and hybrid hot-VRAM + host-arena restore (`HG_M9B_BASIN_HYBRID_RESTORE=1`). |
| **DFlash2 Speculative Decoding** | `dflash2_drafter.hpp/.cpp` | Optional opt-in speculative drafter (`--draft dflash2 --draft-model <pack> --spec K`) with confidence truncation (`--draft-conf`) and graphed verification (`SPEC_GRAPH`). |
| **Serve Loop, Auto-Batching & Telemetry** | `hydragen_serve.cpp`, `engine/serve/server.py`, `engine/serve/prometheus.py`, `engine/serve/web/` | Systematic automatic concurrency batching (`--batch auto`): given only `--max-context`, dynamically manages up to 16 concurrent slots using a calibrated VRAM admission floor (`68%` / `4,352 MiB` floor on 12 GB), 512 MiB bulk-prefill headroom guard, lock-step `engine_full` FIFO queue latch in `server.py`, and HTTP `429`/`503` backpressure, while streaming posture and live census metrics (`basinkv`, `pingpong`, `coalesce`, `admit`, `host_experts`, `state_io`) to `/metrics`, Prometheus, and the Monitor web UI. |

## 4. Memory Hierarchy

1. **GPU VRAM (12 GB–24 GB):** Dense weights, active decode activations, hot paged KV cache, and dynamic VRAM expert cache (`ExpertCache`). During large prefills, `bulk_prefill` temporarily borrows only the needed tail slots from `ExpertCache` and restores them afterward.
2. **Host RAM (Pinned / Anonymous):**
   - Host expert tier: full `arena` by default, or bounded pinned-hot complement (`HG_HOST_EXPERT_PIN_MIB`) under `HG_HOST_EXPERT_MODE=hybrid`.
   - `BasinKV` host spill buffer for active long-context streams.
   - `StateIOService` host tier for parked idle conversations.
3. **NVMe Storage:** Original GGUF routed-expert shards, streamed PLE/n-gram shard, built expert pack, optional DFlash2 draft model, and optional `--park` disk tier.

## 5. Verification Boundary

- Engine unit suite: `hydragen_v2_core_test --unit` (covers `VramPool`, `PagedKV`, `BasinKV`, `StateIOService`, `hg_env` precedence/defaults, demand-aware tier-keep math, hybrid pool affinity/thread resolution, and CUDA graph contracts).
- Serve & telemetry suite: `python -m unittest discover -s serve -t . -p "test_*.py"` from `engine/`.
- Historical `v0.0.2` (Strata-fork era) architecture notes are preserved in [archive/HOW_IT_WORKS-v0.0.2.md](archive/HOW_IT_WORKS-v0.0.2.md).
