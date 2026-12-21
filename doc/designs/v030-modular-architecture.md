# v0.3.0 — HydraGen Modular Adapter Architecture (`M10 → M12`)

**Status:** Approved architectural roadmap (2026-12-15), sequenced after **`v0.1.0`** (`M2-C → M5-B → M6 Release Cut → Windows Build`) and **`v0.2.0`** ([v020-throughput-roadmap.md](v020-throughput-roadmap.md): `M7-A → M9` throughput optimization).

**Goal:** Turn `hydragen_v2` from a single-architecture `qwen4exp` engine into a **clean, extensible, multi-model MoE inference platform** where new MoE model architectures, speculative decoding algorithms, and looped/LoRA execution topologies plug in as self-contained adapters — reusing 100% of HydraGen's concurrent memory, caching, and execution core (`VramPool`, `PagedKvPool`, `PrefixRadixIndex`, `StreamStatePool`, `ResidencyService`, `StateIOService`, `BasinKvHostArena`, `UnifiedScheduler`, `WideBatchExecutor`, `§337` spin-free CUDA Graphs, and 2-lane `Ping-Pong`).

**Non-Negotiable Performance Law ("Zero-Tax Modularity"):**
- Adapter dispatch happens strictly at **model load, window setup, or compile-time-specialized kernel entrypoints** — never via virtual calls inside per-token GPU kernels or inside captured CUDA graph nodes.
- Every refactor milestone must preserve **`0.000e+00` bit-exactness** and **`<= 1%` throughput delta** on the `Qwen3.8-Flash-Next` reference workload.

---

## Architecture Overview

```mermaid
flowchart TB
    Core["Architecture-Agnostic Core Runtime\n(VramPool · PagedKvPool · PrefixRadixIndex · BasinKV · StateIOService\nResidencyService · UnifiedScheduler · WideBatchExecutor · §337 Graphs · 2-Lane Ping-Pong)"]

    Arch["1. IModelArchAdapter (M10)\nRuntimeGeometry · Direct GGUF Loader\nQwen4ExpAdapter (Flash-Next, Qwen4-35B-A3B)\nQwen35MoeAdapter (Qwen3.6-35B-A3B)\nFuture: DeepSeek-MLA, GLM, Qwen3-MoE"]

    Spec["2. IDrafterAdapter + ISpecScheduler (M11)\nTapSpec · Draft/Verify Lifecycle\nDflash2Adapter · NgramSuffixAdapter\nSpecPilot / Static-k / Future: EAGLE, MTP"]

    Loop["3. ILayerSchedule + ILoraAdapter (M12)\nLogical Visit -> Physical Layer Mapping\nLinearLayerSchedule · LoopedCoreSchedule\nDense & GPU-Side MoE LoRA · Per-Loop LoRA"]

    Core <--> Arch
    Core <--> Spec
    Core <--> Loop
```

---

## Ordered Adapter Milestones (`M10 → M12`)

### 1. M10 — Flexible MoE Model Architecture Adapter (`IModelArchAdapter` + Direct GGUF Loader)

| Sub-Stage | Scope | Decisive Pass Gates |
|---|---|---|
| **M10-A — Core/Adapter Split, `RuntimeGeometry` & Direct GGUF Loader** | 1. Extract model-specific forward/prefill logic out of `CompositionHook`, `BulkPrefillPass`, and `ModelCore` behind **`IModelArchAdapter`**:<br>   • **`RuntimeGeometry`** replacing compile-time-only `kCompiledGeometry` at orchestration boundaries (keeping CUDA kernel templates specialized only on tile/head dims).<br>   • Declarative **`KvPageSpec`** (KV heads, head dim, quant mode, optional co-paged indexer) and **`StreamStateSpec`** (optional GDN/SSM/conv/PLE state footprint — `0 B` for pure-attention MoEs).<br>   • Per-layer attention/residual/MoE hooks (`QSA` vs `GQA`/`MLA`, `GDN` vs none, `HC`/`PLE` vs plain pre-norm residual, router top-K & shared expert).<br>   • **Batched async pinned `update_pages`:** replace the `24×` legacy stream-0 synchronous `cudaMemcpy` calls every 64 tokens (`composition.cpp:2308, :2364`) with `1` persistent pinned staging buffer + `cudaMemcpyAsync` on `E.ex.stream()`.<br>2. Port existing `Qwen3.8-Flash-Next` cleanly into **`Qwen4ExpAdapter`** (reference implementation).<br>3. Add a **direct GGUF loader** to `ModelCore` so single/multi-shard GGUFs load directly into `WeightTable` + `ExpertSource` without requiring offline `--pack` conversion (keeping `--pack` supported). | • `Qwen4ExpAdapter` matches `v0.2.0` `Qwen3.8-Flash-Next` **`0.000e+00` bit-exact** on Gate 2 parity.<br>• **`<= 1%` delta** on `opt298` `C1`/`C4` and `PRIME` vs `v0.2.0` baseline (zero abstraction tax), with `0` stream-0 sync `update_pages` stalls.<br>• Direct GGUF loading matches packed loading bit-for-bit across `IQ2`/`IQ3`/`IQ4`/`K-quant`/`NVFP4`. |
| **M10-B — Multi-Model Validation (`Qwen4-35B-A3B` + `Qwen3.6-35B-A3B`)** | 1. **Same-family multi-size proof (`Qwen4-35B-A3B` on `Qwen4ExpAdapter`):** Run `Qwen4-35B-A3B` (`40` layers = `30` GDN + `10` QSA, smaller `n_embd`/`n_ff`/`n_expert`) on the **exact same compiled binary** via `RuntimeGeometry` + direct GGUF (zero recompile), validating `PagedKvPool` `2 MiB` VMM alignment, `StateIO`, `BasinKV`, and `Ping-Pong`.<br>2. **Cross-family adapter proof (`Qwen3.6-35B-A3B` via `Qwen35MoeAdapter`):** Implement `Qwen35MoeAdapter` (plain pre-norm residual + dense GQA + GDN + `moe_fused_iq_q36`) with **zero edits** to `VramPool`, `PagedKvPool`, `ResidencyService`, `StateIOService`, `BasinKV`, or `UnifiedScheduler`. | • Both `Qwen4-35B-A3B` and `Qwen3.6-35B-A3B` pass greedy parity against reference (`llama.cpp`/upstream), `opt298`-class concurrent `C1`/`C4` serving with `0` spin-wait / `0` leaks, and long-context `BasinKV` spill.<br>• Zero regressions on `Qwen3.8-Flash-Next`. |

---

### 2. M11 — Modular Speculative Decoding Adapter (`IDrafterAdapter` + `ISpecScheduler`)

| Sub-Stage | Scope | Decisive Pass Gates |
|---|---|---|
| **M11-A — `IDrafterAdapter` & `ISpecScheduler` Extraction** | 1. Decouple speculative drafting/verification from `DFlash2` internals and `qwen4exp`-hardcoded taps:<br>   • **`IDrafterAdapter`:** Uniform lifecycle (`open`, `bind_stream`, `unbind_stream`, `on_prefill_taps`, `draft_launch`, `draft_finish`, `on_commit_rollback`, `census`) plus declarative **`TapSpec`** (which layers/activations the drafter consumes — empty for token-only n-gram/suffix drafters, hidden taps for DFlash2/EAGLE/MTP).<br>   • **`ISpecScheduler`:** Pluggable draft-width & admission policy (`SpecPilot`, static-`k`, confidence-gated) reading live per-`T` latency telemetry from `WideBatchExecutor`.<br>   • **Generic Verify/Commit Contract:** `IModelArchAdapter` exposes uniform multi-token verify + exact KV/state commit/rollback so any drafter works across any model adapter.<br>2. Port `Dflash2Drafter` cleanly into **`Dflash2Adapter`**, folding in **`M8` `S1`** (`--draft-vocab` pruned draft head, `+3.87%` `C=1` lift, `draft_ms 0.52 -> 0.22 ms/round`, auto-ON on `>= 16 GB` GPUs, opt-in on `12 GB`) and **`S2`** (`108`-node GDN commit CUDA graph from `exp/m8-dflash2-lane @ 0213296d`), certified under the ratified `§538` `HG_RES_ASYNC=0` deterministic parity law alongside `M11-B` (`NgramSuffixAdapter`). | • `Dflash2Adapter` (`S1` + `S2`) passes `0.000e+00` bit-exact verify/commit parity under ratified `§538` `HG_RES_ASYNC=0` (including partial rollbacks `n_keep = 1..spec_k`), delivers measured `C=1` speculative lift (`>= +3%` with `S1` + `S2`), and holds `0` `C=4` refusal regressions.<br>• `0` leaks across stream bind/unbind and multi-turn ring adoption. |
| **M11-B — Second Reference Drafter Proof (`NgramSuffixAdapter` / `MtpHeadAdapter`)** | Ship a second model-agnostic reference drafter (starting with zero-VRAM **`NgramSuffixAdapter`** for prompt/output repetition on any MoE model, plus clean hook point for future `EAGLE`/`MTP` adapters) proving a new speculative technique plugs in with **zero changes** to `hydragen_v2_serve`, `UnifiedScheduler`, or `CompositionHook`. | • `NgramSuffixAdapter` passes `0.000e+00` exact greedy equivalence on both `Qwen4ExpAdapter` and `Qwen35MoeAdapter` (code/editing prompts show measurable `C1` speedup at `0 MiB` VRAM).<br>• Drafter choice selectable cleanly via runtime flag (`--drafter dflash2\|ngram\|none`). |

---

### 3. M12 — Modular Looping & LoRA Execution Adapters (`ILayerSchedule` + `ILoraAdapter`)

| Sub-Stage | Scope | Decisive Pass Gates |
|---|---|---|
| **M12-A — `ILayerSchedule` (Native Looped-Core Execution)** | 1. Decouple **`logical_visit` (`0..n_visits-1`)** from **`physical_layer = schedule.weight_layer(visit)` (`0..n_phys_layers-1`)** across `WideBatchExecutor`, `CompositionHook`, `BulkPrefillPass`, and `ResidencyService`:<br>   • `PagedKvPool` and `StreamStatePool` index by `logical_visit` (each loop pass keeps distinct KV/recurrent state).<br>   • `ModelCore` weights and `ExpertCache`/`ResidencyService` index by `physical_layer`, weighted by `visit_count(phys_l)` so looped-core physical layers are automatically prioritized in VRAM for zero PCIe traffic across loop passes.<br>2. Ship **`LinearLayerSchedule`** (`visit → visit`, zero overhead default) and **`LoopedCoreSchedule`** (arbitrary repeat segments, e.g., `0..5, (6..17)×3, 18..23` for Inkling-2-Mini-class looped MoEs). | • `LinearLayerSchedule` preserves `0.000e+00` parity and `<= 0.5%` delta on standard models.<br>• `LoopedCoreSchedule` passes synthetic + real looped-core parity tests (`0.000e+00` against unrolled reference), proves `ExpertCache` pins looped physical layers once (zero duplicate VRAM weight storage), and keeps `0` spin-wait / `0` graph breaks. |
| **M12-B — `ILoraAdapter` (Native & Per-Loop LoRA Support)** | 1. Introduce pluggable **`ILoraAdapter`** applying additive low-rank updates (`y += scale * (x @ A^T) @ B^T`) on GPU inside the `§337` CUDA graph:<br>   • **Dense projections** (`Q/K/V/O`, GDN, shared expert) via batched GPU GEMV/GEMM (supports multi-LoRA per stream without duplicating base weights).<br>   • **Routed MoE experts** via GPU-side post-routing additive LoRA using `(x, ids_dev_)`, completely bypassing the CPU IQ3 worker pool.<br>2. Support **per-loop-visit LoRA** (`lora_id(visit)`) composing directly with `LoopedCoreSchedule` so shared looped base weights can carry distinct lightweight per-pass specializations at minimal VRAM cost. | • Single-LoRA & multi-LoRA outputs match FP32 fused-weight reference within BF16/FP16 tolerance (`rel_L2 <= 1e-3`, `0` NaN).<br>• Zero-LoRA posture stays `0.000e+00` bit-identical (`0%` overhead).<br>• Active rank-16/32 dense LoRA stays `<= 3%` decode overhead with `0` CUDA graph breaks and `0` `BasinKV`/`StateIO` leaks. |
