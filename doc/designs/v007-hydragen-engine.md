# v0.0.7 — Clean-Sheet HydraGen Concurrent Inference Engine (`hydragen_v2`)

**Status:** Draft architecture blueprint for owner review (updated 2026-12-02: **dynamic paged slot allocation + unified VMM pool + inline VRAM deduplication across KV, FP16 indexer keys, and prefix checkpoints**), following owner ruling (`§304` halt addendum `20a89bf` / `§305` `ba359aa`): abandon the Strata-era `generate.cpp`, `verify.cpp`, and legacy speculative/drafting pipeline, and build HydraGen's own clean concurrent inference pipeline from scratch, reusing only Strata's proven low-level weight, kernel, attention, MoE, and cache primitives.

---

## 1. Why a Clean Sheet (Keep vs. Abandon Boundary)

Strata's `generate.cpp` (~24K lines) and `verify.cpp` (~5K lines) were designed as a single-stream, speculative-verification-first engine with concurrency bolted on afterward: static pre-allocated `main ss` + `B × bslot_ss` sessions (~2.9 GiB locked even when idle or sharing 70%+ of their prefix), `copy_to_slot` / `copy_from_slot`, per-slot-permutation CUDA graphs (`exec_bm_`), a dual-engine `Prefill`/`Verifier` split with cache borrowing (`lend`/`refill`), and an accreted `BGEN`/`BCO`/`BYIELD` text protocol.

We draw a hard boundary:

| Category | **Abandon & Replace from Scratch** | **Reuse Only as Low-Level Primitives** |
|---|---|---|
| **Control & Serve** | `generate.cpp`, `BGEN`/`BCO`/`BYIELD` loop, `main ss` ↔ `bslot_ss` copy paths, static `--batch B` session pre-allocation | `opt298` two-leg benchmark harness & frozen `v0v3-ctrl` / `v0a-v3` numbers (external black-box yardstick only) |
| **Execution & Graphs** | `verify.cpp`, `exec_bm_` permutation graph cache, legacy P6 busy-spin host-flag loop | CUDA/CPU math kernels: MMQ/MMVQ, IQ3_XXS 11-thread CPU expert pool (`CPU_IQ_ALL_EXACT1`), QSA sparse attention + native QSA indexer + **FP16 indexer keys**, GDN recurrence (`gdn_step_norm_multi`, `gdn_conv_l2_multi`), RoPE, hyper-connections, PLE |
| **Drafting** | Legacy `--mtp`, `--coupled-draft`, `--batch-mtp`, `STRATA_PIPED_MTP`, DFlash2 drafter pipeline | *(None in M0–M3; optional dynamic C1-only MTP deferred to M4)* |
| **Weights & Memory** | Static per-slot 131K indexer / 20K KV buffers, Elastic CoW 8K KV shrinking (`v0b`), dual-engine `Prefill` cache-borrow dance for short turns | `WeightTable`, `ModelGeometry`, `NativeEmbed`, `NativeHead`, `ExpertSource` (host pinned/mmap arena), `ExpertCache` VMM mechanics, park disk v2 content-addressed chunks (`M-D2` safe), L4 Epoch Residency rule (`§292 M1`) |

---

## 2. Empirical Hardware Laws Carried Forward (§290–§303)

Every design choice in `hydragen_v2` is locked to measurements already proven on ms01 (RTX 3080 Ti 12 GB + Ryzen 9 5900X 11-thread CPU pool + Qwen3.8-Flash-Next IQ3_XXS 39.97 GiB arena):

1. **One wide batch for all active rows — never split decode `A ∥ B` (§298 C0):** Splitting 4 decode rows into 2+2 broke cross-stream union-of-misses deduplication, inflating CPU pool work `+44%` (`35.0 → 50.3 ms/step`) and losing `-20%` tok/s. All active rows run in ONE unified wide batch.
2. **Preserve intra-layer GPU-resident ∥ CPU-miss overlap (§291, §298 C0):** Inside each MoE layer, GPU-resident experts must run concurrently with CPU-pool miss experts; serializing `post(l)` behind `pool(l)` cost `+6–8%`.
3. **Never starve resident KV into `OVERFLOW` (§303 V0-v3):** Shrinking static KV to `8,192` + Strata's CoW (`v0b-v3`) cut CPU pool `-38.7%` (`26.74 → 16.38 ms`) but triggered `KV streaming: OVERFLOW` and added a linear `+0.91 ms/row/step` GPU-wait tax (`+3.67 ms` at C4), cancelling the entire pool gain. **Solution:** dynamic paged KV + inline prefix deduplication keeps **100% of active working-set KV resident in VRAM** while using **~4× less VRAM** than static per-slot allocation.
4. **Hybrid prefill boundary (`crossover_N`, §303/§304):**
   - **Short / mid-decode arrivals (`N_fresh <= crossover_N`, default `256` tokens):** Fold directly into the active unified wide-batch step (`T <= 16`) — zero `880 ms` full-model sweep, zero `lend`/`refill`, zero decode freeze.
   - **Large bursts (`N_fresh > crossover_N`, e.g., `1K–16K` fresh tokens):** Coalesce all waiting burst arrivals into **ONE** warm multi-segment layer-major pass (`pos0 >= 0`, writing directly into paged KV blocks with shared prefixes computed only once).
5. **Spin-free, indirect execution (§298 C0):** Zero `wait_flag` GPU busy-spin deadlocks; device-indirect block tables and stream-state tables keyed only by bucketed `T`.
6. **Interactive-SLA admission control & loud rejection (`M-D3d`):** Concurrency is bounded dynamically by VRAM and interactive decode-speed budgets — never by a hardcoded `B=4` or `C8` target. Before minting a new active stream, `UnifiedScheduler` checks both the `VramPool` expert-cache floor (preventing KV `OVERFLOW` or cache thrash) and the rolling interactive decode-speed floor (`max_interactive_step_ms` / `min_tok_s_per_stream`). When a new stream cannot be minted without breaching interactive decode speed or VRAM headroom, the engine **rejects cleanly and loudly** (structured `OVERLOADED` / HTTP 429 or 503, zero leaked pages, zero impact on already-active streams) — never silently degrading active streams into a crawl or returning silent 1-token HTTP-200 truncations.

---

## 3. Dynamic Slot Allocation & Inline VRAM Deduplication

Instead of static `--batch B` session pre-allocation, `hydragen_v2` separates **append-only sequence memory** from **fixed-size recurrent running state**, manages all GPU memory through one unified VMM pool, and deduplicates inline everywhere content is identical:

| State Component | Allocation Model | Inline VRAM Deduplication |
|---|---|---|
| **QSA K/V Pages** (12 QSA layers, INT8 K/V + scales) | **Dynamic `PagedKvPool`:** physical pages aligned to QSA's native block size (`P` tokens/page, e.g., `64` or `16`), allocated on demand as sequences grow and freed/cached immediately on completion. | **Content-addressed `PrefixRadixIndex`:** every sealed `P`-token page is keyed by `hash64(parent_key, tokens[0..P-1])` with atomic `refcount`. Shared system prompts, runbooks, tool schemas, and multi-turn histories map to the **single physical VRAM page** (`refcount > 1`, immutable once sealed; only the partial tail page is private). |
| **QSA FP16 Indexer Keys** (12 QSA layers) | **Co-paged 1:1 with QSA K/V pages** (`256 B/token/layer` = `128 FP16` per token per QSA layer; `128.6 MiB` at `43.9K` active tokens, kept in FP16 for zero top-K recall risk). | **Deduped inline with the exact same `PrefixRadixIndex` page!** Shared prefix blocks store one FP16 indexer entry shared by all referencing streams. |
| **GDN Recurrent + Conv State & PLE History** (36 GDN layers) | **Dynamic `StreamStatePool`:** **BF16 GDN recurrent state** (`54.0 MiB`, FP32 inner accumulation) + FP32 conv state (`4.2 MiB`) + PLE history (`5.0 MiB`) = **`63.2 MiB` (`64 MiB` chunked) per active stream** (allocated **only while a stream is actively decoding/prefilling**; runtime `--gdn-state bf16\|fp32` toggle for FP32 oracle verification). | **Branch-point checkpoints:** Radix tree branch nodes cache a single CoW GDN+PLE checkpoint (VRAM/pinned-RAM); forked streams initialize their active `StreamState` from that shared checkpoint with zero prefix recompute. |
| **Expert Cache (`ExpertCache`)** | **Unified `VramPool` (2 MiB CUDA VMM chunks):** dynamically shares physical VRAM chunks with `PagedKvPool`. Idle/deduped KV automatically becomes resident expert cache; growing KV reclaims cold cache chunks cleanly above a floor without ever starving active KV into `OVERFLOW`. | Deduplicated KV + co-paged FP16 indexer directly expand the resident expert cache. |
| **Host / Disk Spill Tier** | `HostPagePool` (pinned RAM) + park disk v2 — only used when total unique live KV exceeds GPU `VramPool` capacity (e.g., 100K+ unique tokens). | **Same content-addressed `key` across VRAM, RAM, and disk** — host/disk pages are also deduplicated inline. |

### Concrete VRAM Budget on ms01 (12 GB, `opt298` C4: 4 × 23.5K tokens, 16.7K shared prefix; §307/§308 measured geometry)
- **Strata `v0a-v3` (static 5 sessions):** `2,386 MiB` locked → **`2,344` expert slots**.
- **HydraGen `v007` (dynamic paged + inline dedup + BF16 GDN state, FP16 indexer kept):**
  - Shared `16.7K` prefix (1 copy, `refcount = 4`) + unique tails (`4 × 6.8K = 27.2K`, **100% VRAM-resident, zero KV overflow**; `43,900` active tokens × `15,744 B/tok` across 12 QSA layers): **`696 MiB`** (chunked).
  - Active GDN (BF16) + conv (FP32) + PLE running states (`4 × 64 MiB` chunked, allocated dynamically): **`256 MiB`**.
  - **Total conversation VRAM = `~952 MiB` (`<= 960 MiB` gate)** → **`+1.43 GiB` reclaimed vs `v0a-v3`** → **`>= 3,200` live expert slots at C4 (`~3,205` projected, `+861` over `v0a-v3`) with ZERO KV overflow**. Additional concurrent streams are minted dynamically only while both VRAM headroom (above the expert-cache floor) and interactive decode-speed budgets hold; beyond that line, new admissions are cleanly rejected rather than degrading active streams.

### Where Inline Dedup Fires
1. **Admission (prefix hit):** Walk `PrefixRadixIndex` in `O(N/P)` — attach all matching VRAM pages (`refcount++`) and load the nearest GDN/PLE branch checkpoint. Zero KV recompute, zero VRAM copy.
2. **Concurrent cold burst (co-prefill dedup):** When multiple requests arrive with a shared uncached prefix, compute the shared prefix **once** into shared physical pages (`refcount = K`) and branch only at the first diverging page.
3. **Page seal (decode & chunked prefill):** Whenever a stream's private tail page reaches `P` tokens and seals, check `PrefixRadixIndex` — if an identical `(parent_key, tokens)` page already exists, rebind `block_table[blk]` to the existing page and return the duplicate page to `PagedKvPool` immediately.

---

## 4. Clean-Sheet Engine Modules (`engine/src/hydragen/` → `hydragen_v2`)

New CMake library + executable target **`hydragen_v2`** in `engine/src/hydragen/`, linking only Strata's low-level model/kernel/cache static libraries (zero dependency on `generate.cpp`, `verify.cpp`, or legacy drafters). Six single-writer modules with zero global mutable statics:

```mermaid
flowchart LR
    Host["ServeHost (HTTP / Thin IPC)"] --> Sched["UnifiedScheduler"]
    Sched -->|"N_fresh <= 256 & all decode"| Exec["WideBatchExecutor (T <= 16, paged StepBatch)"]
    Sched -->|"N_fresh > 256 burst"| Bulk["BulkPrefillPass (warm multi-seg, deduped)"]
    Sched <-->|"async spill / restore"| IO["StateIOService (background thread)"]
    Exec --> Paged["PagedKvPool + PrefixRadixIndex (inline dedup) + StreamStatePool"]
    Bulk --> Paged
    IO <--> Paged
    Paged <--> VMM["Unified VramPool (2 MiB VMM chunks)"]
    Res["ResidencyService (ExpertCache + L4 Epoch async)"] <--> VMM
    Exec <--> Res
```

1. **`VramPool` (`vram_pool.hpp/.cpp`):** Unified 2 MiB CUDA VMM physical chunk allocator dynamically balancing `PagedKvPool` and `ExpertCache`.
2. **`PagedKvPool`, `PrefixRadixIndex` & `StreamStatePool` (`paged_kv.hpp/.cpp`):** Dynamic page allocation, inline content-addressed dedup for QSA K/V + FP16 indexer keys, refcounted LRU eviction (`refcount == 0` pages remain cached as prefix hits until reclaimed), and dynamic active-stream GDN/PLE allocation + branch checkpoints.
3. **`WideBatchExecutor` (`step_executor.hpp/.cpp`):** Executes `StepBatch` (`T <= 16` rows, pure decode or mixed `[decode + chunked prefill]`) in **ONE wide batch** via per-stream `block_table` + `StreamDeviceTable` indirection. Graphs keyed only by bucketed `T ∈ {1, 2, 4, 8, 12, 16}`, intra-layer GPU-resident ∥ CPU-miss overlap via CUDA events, **zero spin-wait nodes**.
4. **`BulkPrefillPass` (`bulk_prefill.hpp/.cpp`):** Thin stateless wrapper over Strata's layer-major MMQ/QSA/GDN kernels writing directly into `PagedKvPool` + `StreamStatePool` for large bursts (`N_fresh > 256`), coalescing all waiting arrivals into one weight sweep and deduplicating shared prefix segments inline.
5. **`ResidencyService` (`residency_service.hpp/.cpp`):** VMM-backed `ExpertCache` + banked **L4 Epoch Cache** async swap worker (`§292 M1`: epoch-gated restaging, pre-launch patch hook, zero between-windows fence).
6. **`StateIOService` & `UnifiedScheduler` / `ServeHost` (`state_io_service.hpp/.cpp`, `scheduler.hpp/.cpp`, `serve_main.cpp`):** Background thread for content-addressed host/disk spillover and GDN checkpoint persistence; thin ~1K-line event loop with hybrid prefill routing, native `ignore_eos`, and loud structured errors.

---

## 5. Staged Build & Verification Roadmap (`M0 → M4`)

Every milestone builds as a standalone target, passes bit-exact/greedy parity **before** any benchmark run, and is measured black-box against frozen Strata `v0v3-ctrl` (`55.2` C4 decode / `57.4` C4 fleet) and `v0a-v3` (`62.4` / `65.3`) under `opt298` LEG A + LEG B (`fill == 1.000`).

| Milestone | Scope | Decisive Pass Gates |
|---|---|---|
| **M0 — `VramPool` + `PagedKvPool` (Inline Dedup) + `StreamStatePool` + `WideBatchExecutor` (Standalone, No Server)** | New `engine/src/hydragen/` target linking low-level model/kernel/cache libs. Dynamic paged KV + FP16 indexer with `PrefixRadixIndex` inline dedup, dynamic active-stream GDN/PLE pool with VRAM/interactive-latency admission gate, unified VMM `VramPool`, and indirect paged `WideBatchExecutor` (`T <= 16`, intra-layer GPU∥CPU overlap, zero spin-wait). | **§307 DONE (`76ee77ad`):** Gate 2 (`OVERLOADED` + mint/free) PASS; Gate 4 structure (`0` spin-wait, overlap diamonds, `T<=16`) PASS; Gate 1 exposed two §4 constants (`1,168 MiB` at FP32 GDN) → §308 ruling: adopt **BF16 GDN recurrent state** (keep FP16 indexer), re-anchoring C4 VRAM to **`<= 960 MiB`** while preserving **`>= 3,200` live expert slots** and zero KV `OVERFLOW`. |
| **M1 — Paged Kernels (`M1a`) + `UnifiedScheduler` / `ResidencyService` / `BulkPrefillPass` / Serve Host (`M1b`)** | **M1a:** BF16 GDN recurrent state (`--gdn-state bf16\|fp32`), model load + `ExpertCache` + `NativeHead` in `hydragen_v2_core`, paged QSA + GDN + MoE kernels wired into `WideBatchExecutor` (`0` spin-wait, intra-layer overlap). **M1b:** Hybrid prefill (`<= 256` mixed wide-batch; `> 256` coalesced warm `pos0 >= 0` layer-major pass into `PagedKvPool`), L4 epoch async residency on `VramPool`, interactive-SLA admission rejection (HTTP 429/503), native `ignore_eos`, and thin `server.py` JSON-line IPC adapter. | **M1a (hard stop before M1b):** `<= 960 MiB` C4 VRAM + `>= 3,200` live `ExpertCache` slots + `0` KV `OVERFLOW`; dual-mode parity (Mode A `--gdn-state fp32` `120/120` `max\|dlogit\| < 1e-4` vs `build-303` oracle on C1, C4 deduped, mixed `[3 decode + 13 chunked prefill]`, page-seal dedup; Mode B default `--gdn-state bf16` `>= 98%` greedy token agreement vs Mode A); `0` spin-wait nodes + standalone C4 decode `<= 40 ms/win`. **M1b (`opt298` LEG A + LEG B `fill == 1.000`):** `canary 7/7`, `0` leaks/hangs/restarts/asserts/L4/KV-overflow; C4 decode **`>= 72 tok/s`** (`>= +15%` vs `v0a-v3`, `>= +30%` vs `v0v3-ctrl`); C4 fleet **`>= 75 tok/s`** (`>= +15%` vs `v0a-v3`, `>= +31%` vs `v0v3-ctrl`); C4 `time_in_gaps >= 0.3s` **`< 12%`**; C1 decode `>= 90%` of `v0a-v3`; overload probe rejects cleanly without degrading active decode speed. |
| **M2 — `StateIOService` (Content-Addressed Async Spill & Checkpoints)** | Background thread for content-addressed RAM/disk spillover and GDN branch-checkpoint persistence, off the GPU lane. | Park/restore lane stall drops `>= 50%`, multi-turn TTFT p95 improves, `0` cross-leaks, `0` `M-D2` errors. |
| **M3 — Dynamic Scaling Curve, Overload Rejection, Long-Context Needle & 24 GB Portability** | Measure actual scaling curve up to the interactive-SLA admission knee (LEG A + LEG B `fill == 1.000`), verify clean admission rejection past the knee, needle battery (18k–131k), and 24 GB validation with zero hardcoded concurrency caps. | `failed=0` within admitted load, clean structured rejection past the interactive-SLA knee, needle `100%`, baseline documented. |
| **M4 *(Optional)* — Dynamic C1-Only Speculation** | Load MTP draft head only when `active_streams == 1`; return its `~1.01 GiB` VMM chunks to `VramPool` when `active_streams >= 2`. | C1 solo lift without regressing C2/C4/C8 residency or throughput. |

---

## 6. Two Quick Defaults to Confirm Before M0 Dispatch

1. **Repo & CMake layout:** Place `engine/src/hydragen/` + target `hydragen_v2` inside the existing CMake tree on a fresh branch (`hydragen-v2` off `6de06021`) so it links the proven CUDA/CPU kernel libraries directly without duplicating kernel sources *(recommended)*, vs. a brand-new repository.
2. **M1 Serve front-end:** Use a clean JSON-line IPC behind a thin `server.py` adapter in M1 so tokenizer/chat-templates/`opt298` work on day 1 *(recommended)*, vs. writing a native C++ HTTP/tokenizer server in M1.
