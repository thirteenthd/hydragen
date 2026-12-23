# HydraGen `v0.3.1` Architecture

HydraGen `v0.3.1` runs on a modular, multi-model C++/CUDA serving core (`hydragen_v2_core` / `hydragen_serve`) written under `engine/include/hydragen/` and `engine/src/hydragen/`.

## 1. Clean-Sheet Boundary (`engine/cmake/hydragen_v2.cmake`)

`hydragen_serve` reuses Strata's low-level primitives — quantized CUDA/CPU kernels (`strata_kernels`, `strata_kernels_cpu`), model/pack loaders (`strata_artifact`), low-level VMM/cache/expert-source building blocks (`strata_core`, `strata_plan`), and the Python HTTP front end (`engine/serve/`) — while maintaining a strict link-time boundary:

- **`strata_engine` is never linked** into `hydragen_v2_core`, `hydragen_serve`, or `hydragen_v2_core_test`.
- The legacy generation, verification, and drafting pipeline (`layer.cpp`, `session.cpp`, `verify.cpp`, `mtp.cpp`, `dflash2.cpp`) stays completely off the HydraGen `v0.3.1` execution path.
- `hydragen_serve` communicates with `engine/serve/server.py` over the line protocol, emitting its own `INFO engine=0.3.1 ...` posture banner, `BGEN` warm-reuse accounting, pure active/fleet `BDONE` decode timing, per-request `lora=<name>` routing, and live census lines (`basinkv`, `pingpong`, `coalesce`, `admit`, `host_experts`, `state_io`, `draft`, `draft2`, `lora`).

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
| **Model Architecture Adapters (`M10` + `v0.3.1`)** | `arch_adapter.hpp`, `qwen4_exp_adapter.{hpp,cpp}`, `qwen35_moe_adapter.{hpp,cpp}`, `model_core.{hpp,cpp}`, `weights.cpp`, `native_dense.cpp`, `ngram.cpp` | Pluggable `IModelArchAdapter` + `RuntimeGeometry` supporting `Qwen3.8-Flash-Next`, published 2-shard `unsloth/Qwen4-35B-A3B-GGUF` (direct `--gguf`, `nextn_predict_layers` MTP subtraction, merged `attn_qkv_gate`/`hc_*_down_inject`/`ssm_beta_alpha` splitting & quantized dense dequant, runtime `head_dim=128` `PleTable`, runtime PLE/HC dims, `qwen4` `ignore_merges` tokenizer), and `Qwen3.6-35B-A3B` on one binary, with `arena` / `hybrid` host expert tiers. |
| **Elastic VRAM Pool** | `vram_pool.hpp`, `vram_pool.cpp` | Manages CUDA VMM ranges, VRAM reserve headroom (`--vram-reserve-mib`), and elastic borrowing between the VRAM expert cache and bulk-prefill scratch. |
| **Paged KV & Adaptive BasinKV** | `paged_kv.hpp/.cpp`, `basin_kv.hpp/.cpp` | `KvPageSpec`-driven paged KV allocation up to 131k context (`--max-context 131072`) plus **BasinKV** (`HG_BASINKV=1`), with adaptive byte-budget hot/spill thresholds (`resolve_basinkv_thresholds`: `16,384 / 24,576` on 12 GB `Flash-Next`, `40,960 / 61,440` on 24 GB, auto-scaled for denser/looped KV), content-addressed refcounted host dedup (`HG_M9B_BASIN_DEDUP=1`), and hybrid VRAM+host prefix checkpointing (`HG_M9B_BASIN_CKPT=1`). |
| **Bulk Prefill** | `bulk_prefill.cpp`, `pf_ffn.cu`, `pf_ple_batch.cu` | Chunked (`--prefill-chunk 7168` default) and coalesced multi-slot prefill (`HG_COALESCE_PREFILL=4`) with chunk-wide PLE batching, demand-aware VRAM tier borrowing, `CoalesceSeg::prefix_seed` schedule/LoRA isolation, and default-ON single-layer `BasinKV` H2D staging (`HG_V021_PF_STAGE_BASIN=1`, `+0 MiB` extra VRAM, bit-exact). |
| **Unified Step Composition & Ping-Pong** | `composition.hpp/.cpp`, `step_executor.hpp/.cpp`, `v2_kernels.cu` | Direct composition of QSA/GQA, GDN, PLE, and MoE kernels with batched async pinned `update_pages`, CUDA graph capture and in-place parameter patching, `S2` GDN commit CUDA graphs (`HG_COMMIT_GRAPH=1`), and 2-lane ping-pong decode (`HG_PINGPONG=1`, `min_t=4`). |
| **CPU Expert Pool & Hybrid Affinity** | `composition.cpp` + `strata/kernels/cpu/pool.hpp` | Runs GPU-miss experts on the CPU worker pool. Automatically detects hybrid P/E-core topologies (`--pool-affinity auto`, `v2_resolve_pool_threads()`), sizing to `max(1, p_cores - 1)` P-cores on hybrid CPUs and 11 workers on uniform CPUs unless overridden by `--threads` / `HG_POOL_THREADS`. |
| **Async Residency Service** | `residency_service.hpp/.cpp` | Tracks live expert routing hotness (weighted by `ILayerSchedule::visit_count` for looped models) and asynchronously swaps cold VRAM expert slots with hot experts from host memory between decode windows. |
| **StateIO & Prefix Cache** | `state_io_service.hpp/.cpp` | Saves and restores multi-turn conversation state (hybrid VRAM+BasinKV pages + GDN/recurrent state, salted by schedule+LoRA seed) across an in-memory host tier (2,048 MiB default when `HG_STATE_IO=1`) and optional cross-boot `--park <dir>` disk tier with lazy write-back, boot index/skip-if-exists, and `host_blocks` disk-dedup SSD-wear minimization. |
| **Modular Speculative Decoding (`M11` + `M11-C`)** | `drafter_adapter.{hpp,cpp}`, `dflash2_adapter.{hpp,cpp}`, `ngram_suffix_adapter.{hpp,cpp}`, `hybrid_drafter_adapter.{hpp,cpp}` | Pluggable `IDrafterAdapter` / `DrafterRegistry` / `ISpecScheduler`: `Dflash2Adapter` (`S1` `--draft-vocab` `>=16 GB` auto-tier + `S2` GDN commit graph), zero-VRAM `NgramSuffixAdapter` (`--drafter ngram`), and tiered `HybridDrafterAdapter` (`--drafter hybrid\|auto` trying zero-cost CPU n-gram hits before DFlash2 fallback, with automatic model-compatibility fallback to `ngram`). |
| **Looped-Core & Multi-LoRA (`M12`)** | `layer_schedule.hpp`, `lora_adapter.{hpp,cpp}`, `lora_kernels.cu` | `ILayerSchedule` (`LinearLayerSchedule` + `LoopedCoreSchedule` via `--loop-schedule` / `--layer-schedule`) decoupling logical visits from single-pin physical weights, and pure-CUDA zero-cuBLAS `GpuLoraAdapter` (`--lora`, `--visit-lora`, per-request `"lora": "<name>"`) with coalesced `B_T` kernels, single-graph `§337`/`§344` heterogeneous multi-LoRA replay, and `0.000e+00` base-row bit-exactness. |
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
