# v0.0.7 — Clean-Sheet HydraGen Concurrent Inference Engine (`hydragen_v2`)

**Status:** Draft architecture blueprint for owner review (2026-12-02), following owner ruling (`§304` halt addendum `20a89bf` / `§305` `ba359aa`): abandon the Strata-era `generate.cpp`, `verify.cpp`, and legacy speculative/drafting pipeline, and build HydraGen's own clean concurrent inference pipeline from scratch, reusing only Strata's proven low-level weight, kernel, attention, MoE, and cache primitives.

---

## 1. Why a Clean Sheet (Keep vs. Abandon Boundary)

Strata's `generate.cpp` (~24K lines) and `verify.cpp` (~5K lines) were designed as a single-stream, speculative-verification-first engine with concurrency bolted on afterward: a separate `main ss` scratch session copied into `bslot_ss[b]` on every admission, per-slot-permutation CUDA graphs (`exec_bm_`), a dual-engine `Prefill`/`Verifier` split with cache borrowing (`lend`/`refill`), and an accreted `BGEN`/`BCO`/`BYIELD` text protocol.

We draw a hard boundary:

| Category | **Abandon & Replace from Scratch** | **Reuse Only as Low-Level Primitives** |
|---|---|---|
| **Control & Serve** | `generate.cpp`, `BGEN`/`BCO`/`BYIELD` loop, `main ss` ↔ `bslot_ss` copy paths, `copy_to_slot` / `copy_from_slot` | `opt298` two-leg benchmark harness & frozen `v0v3-ctrl` / `v0a-v3` numbers (external black-box yardstick only) |
| **Execution & Graphs** | `verify.cpp`, `exec_bm_` permutation graph cache, legacy P6 busy-spin host-flag loop | CUDA/CPU math kernels: MMQ/MMVQ, IQ3_XXS 11-thread CPU expert pool (`CPU_IQ_ALL_EXACT1`), QSA sparse attention + native QSA indexer + **FP16 indexer keys**, GDN recurrence (`gdn_step_norm_multi`, `gdn_conv_l2_multi`), RoPE, hyper-connections, PLE |
| **Drafting** | Legacy `--mtp`, `--coupled-draft`, `--batch-mtp`, `STRATA_PIPED_MTP`, DFlash2 drafter pipeline | *(None in M0–M3; optional dynamic C1-only MTP deferred to M4)* |
| **Weights & Memory** | Dual-engine `Prefill` cache-borrow dance for short turns, Elastic CoW 8K KV shrinking | `WeightTable`, `ModelGeometry`, `NativeEmbed`, `NativeHead`, `ExpertSource` (host pinned/mmap arena), `ExpertCache` + VMM, `SessionState` layout (`20,480` resident KV), `ConversationBuffer` + park disk v2 (`M-D2` `has_borrowed()` fix), L4 Epoch Residency rule (`§292 M1`) |

---

## 2. Empirical Hardware Laws Carried Forward (§290–§303)

Every design choice in `hydragen_v2` is locked to measurements already proven on ms01 (RTX 3080 Ti 12 GB + Ryzen 9 5900X 11-thread CPU pool + Qwen3.8-Flash-Next IQ3_XXS 39.97 GiB arena):

1. **One wide batch for all active rows — never split decode `A ∥ B` (§298 C0):** Splitting 4 decode rows into 2+2 broke cross-stream union-of-misses deduplication, inflating CPU pool work `+44%` (`35.0 → 50.3 ms/step`) and losing `-20%` tok/s. All active rows run in ONE unified wide batch.
2. **Preserve intra-layer GPU-resident ∥ CPU-miss overlap (§291, §298 C0):** Inside each MoE layer, GPU-resident experts must run concurrently with CPU-pool miss experts; serializing `post(l)` behind `pool(l)` cost `+6–8%`.
3. **Never shrink resident KV into `OVERFLOW` to buy expert slots (§303 V0-v3):** Dropping `--mtp`/`--coupled-draft` at full `--kv-resident 20480` (`v0a-v3`, `2,344` slots) delivered a clean `+13.0%` C4 decode (`55.2 → 62.4`) and `+13.8%` C4 fleet (`57.4 → 65.3`) with `-24.7%` CPU pool and `-1.96 ms` GPU wait. Shrinking KV to `8,192` + CoW (`v0b-v3`) cut CPU pool further (`26.74 → 16.38 ms`, `-38.7%`) but triggered `KV streaming: OVERFLOW` and added a linear `+0.91 ms/row/step` GPU-wait tax (`+3.67 ms` at C4), cancelling the entire pool gain (`62.4 vs 62.4`). **Rule:** keep full `20,480` resident KV; reclaim VRAM only from zero-overflow sources (no always-resident drafter, FP16 indexer keys, zero duplicate `main ss`).
4. **Hybrid prefill boundary (`crossover_N`, §303/§304):**
   - **Short / mid-decode arrivals (`N_fresh <= crossover_N`, default `256` tokens):** On `opt298` Turn 1 (`90–94` fresh tokens), Strata's `short_read=64` triggered a full 48-layer weight sweep (`~880 ms` each, `3.52 s` total) and froze all sibling decode streams. Folding `<= 256` fresh tokens directly into the active unified wide-batch step (`T <= 16`) eliminates both the `880 ms` sweep and the decode freeze.
   - **Large bursts (`N_fresh > crossover_N`, e.g., `1K–16K` fresh tokens):** Pushing 4×1,550 fresh tokens (`6,200` tokens) through a `T=16` token-major loop is ~3× slower than a layer-major weight sweep. Instead, coalescing all waiting burst arrivals into **ONE** warm multi-segment layer-major pass (`pos0 > 0` per slot) collapses Turns 2–4 (`24.8 s` across 12 serial sweeps) into 3 shared sweeps (`~8 s`).
5. **Spin-free, indirect execution (§298 C0):** Zero `wait_flag` GPU busy-spin deadlocks; device-indirect per-row slot tables keyed only by bucketed `T` (eliminating `exec_bm_` permutation graph explosion).
6. **Loud errors (`M-D3d`):** Every admission, memory, or kernel failure surfaces an explicit structured error (non-200 HTTP) — never a silent 1-token HTTP-200 truncation.

---

## 3. Clean-Sheet Architecture (`engine/src/hydragen/`)

New CMake library + executable target **`hydragen_v2`** in `engine/src/hydragen/`, linking only Strata's low-level model/kernel/cache static libraries (zero dependency on `generate.cpp`, `verify.cpp`, or legacy drafters). Six single-writer modules with zero global mutable statics:

```mermaid
flowchart LR
    Host["ServeHost (HTTP / Thin IPC)"] --> Sched["UnifiedScheduler"]
    Sched -->|"N_fresh <= 256 & all decode"| Exec["WideBatchExecutor (T <= 16, indirect StepBatch)"]
    Sched -->|"N_fresh > 256 burst"| Bulk["BulkPrefillPass (warm multi-seg pos0 >= 0)"]
    Sched <-->|"async park / restore"| IO["StateIOService (background thread)"]
    Exec --> Slots["SlotTable (B slots, full 20K KV + FP16 idx, zero main ss)"]
    Bulk --> Slots
    IO <--> Slots
    Exec <--> Res["ResidencyService (ExpertCache + L4 Epoch async swaps)"]
```

### 3.1 `SlotTable` (`slot_table.hpp/.cpp`)
- Owns `B` conversation slots (`0..B-1`, `B=4` on 12 GB, `B=8–16` on 24 GB) directly — **zero `main ss`**, **zero `copy_to_slot` / `copy_from_slot`**.
- Each slot holds full `20,480`-cell resident KV + GDN + PLE + **FP16 indexer keys** (`~0.48 GiB/slot` → `4 × 0.48 = 1.92 GiB`, vs Strata's `5 × 0.58 = 2.90 GiB` = **`~0.98 GiB` reclaimed with zero KV overflow**, lifting ms01 expert cache from `v0a`'s `2,344` slots to **`~2,920+` live slots at full 20K KV**).
- Publishes a compact device-side `SlotDeviceTable` (`d_gdn_state[B]`, `d_qsa_state[B]`, `d_ple_hist[B]`) read indirectly by kernels.

### 3.2 `StepBatch` & `WideBatchExecutor` (`step_executor.hpp/.cpp`)
- Single step descriptor `StepBatch` (`T <= 16`): per-row `(slot_id, token_id, pos, emit_logits_idx)`, grouped contiguously by `slot_id`.
- Executes all 48 layers in **ONE wide batch** through `SlotDeviceTable` indirection:
  - CUDA graphs (or lightweight segmented launches) keyed **only by bucketed `T ∈ {1, 2, 4, 8, 12, 16}`** — 6 graphs total instead of combinatorial `exec_bm_` slot permutations.
  - Inside each MoE layer: router top-K across all `T` rows → deduplicated miss union → GPU-resident experts on `compute_stream` overlapped with 11-thread CPU-pool misses via CUDA events (zero spin-wait, preserving intra-layer P6 GPU∥CPU overlap).
  - Pure decode (`[s0:1, s1:1, s2:1, s3:1]`) and mixed `[decode + chunked prefill]` (`[s0:1, s1:1, s2:1, s3:13]`) run through the **exact same executor**.

### 3.3 `BulkPrefillPass` (`bulk_prefill.hpp/.cpp`)
- Thin stateless wrapper calling Strata's proven layer-major MMQ/QSA/GDN kernels directly on target `SlotTable` slots (`std::vector<SlotPrefillSeg>` with per-slot `pos0 >= 0` for warm multi-turn prefix reuse).
- Invoked **only** when arriving fresh tokens exceed `crossover_N` (`> 256`), coalescing all waiting burst arrivals into **ONE** layer-major weight sweep.

### 3.4 `ResidencyService` (`residency_service.hpp/.cpp`)
- Owns `ExpertCache` (auto-sized to all VRAM remaining after `SlotTable` + reserve), `host_res` / `d_res`, and the banked **L4 Epoch Cache** async swap worker (`§292 M1`: epoch-gated restaging, pre-launch patch hook, zero between-windows fence, trace assertion = 0).

### 3.5 `StateIOService` (`state_io_service.hpp/.cpp`)
- Dedicated background I/O thread owning conversation park/restore (`ConversationBuffer` + park disk v2 with `M-D2` `has_borrowed()` safety) and prefix-match lookup over double-buffered host snapshots, keeping `130–275 ms` park/restore off the GPU execution lane.

### 3.6 `UnifiedScheduler` & `ServeHost` (`scheduler.hpp/.cpp`, `serve_main.cpp`)
- Thin (~1K-line) single-threaded event loop owning request queue, slot assignment, prefix matching, hybrid prefill routing (`<= 256` → `WideBatchExecutor`; `> 256` → coalesced `BulkPrefillPass`), sampling + native `ignore_eos`, and structured error replies.
- **Serve front-end (recommended for M1):** clean JSON-line IPC behind a thin `server.py` adapter so tokenizer, chat templates, tool-calling, and `opt298` compatibility work immediately with zero HTTP/tokenizer rewrite (native C++ HTTP optional later).

---

## 4. Staged Build & Verification Roadmap (`M0 → M4`)

Every milestone builds as a standalone target, passes bit-exact/greedy parity **before** any benchmark run, and is measured black-box against frozen Strata `v0v3-ctrl` (`55.2` C4 decode / `57.4` C4 fleet) and `v0a-v3` (`62.4` / `65.3`) under `opt298` LEG A + LEG B (`fill == 1.000`).

| Milestone | Scope | Decisive Pass Gates |
|---|---|---|
| **M0 — `SlotTable` + `WideBatchExecutor` Core (Standalone, No Server)** | New `engine/src/hydragen/` target linking low-level model/kernel/cache libs. `SlotTable` (`4 × 20K KV` + FP16 idx, zero `main ss`), indirect `StepBatch` (`T <= 16`), intra-layer GPU∥CPU overlap, zero spin-wait. | (1) Boots `>= 2,850` expert cache slots at 640 MiB reserve with full `20,480` KV; (2) `120/120` greedy parity (`max\|dlogit\| < 1e-4`) on C1 decode, C4 decode, and mixed `[3 decode + 13 chunked prefill]`; (3) `0` spin-wait nodes; (4) standalone C4 decode `<= 42 ms/win` (`>= 70 tok/s`, zero KV `OVERFLOW`). |
| **M1 — `UnifiedScheduler` + `ResidencyService` (Epoch) + `BulkPrefillPass` (Warm Co-Read) + Serve Host** | Wire hybrid prefill (`<= 256` mixed wide-batch; `> 256` coalesced warm `pos0 >= 0` layer-major pass), L4 epoch async residency, native `ignore_eos`, loud errors, and thin `server.py` IPC adapter. | `opt298` LEG A + LEG B (`fill == 1.000`): `canary 7/7`, `0` cross-leaks/hangs/restarts/asserts/L4/KV-overflow; C4 decode **`>= 70 tok/s`** (`>= +25%` vs `v0v3-ctrl` `55.2`); C4 fleet **`>= 75 tok/s`** (`>= +30%` vs `v0v3-ctrl` `57.4`, `>= +15%` vs `v0a-v3` `65.3`); C4 `time_in_gaps >= 0.3s` **`< 12%`** (down from `22%`). |
| **M2 — `StateIOService` (Async Off-Lane Park / Restore)** | Move conversation park/restore + disk v2 I/O onto background `StateIOService` with double-buffered host snapshots. | Park/restore lane stall drops `>= 50%`, multi-turn TTFT p95 improves, `0` cross-leaks, `0` `M-D2` errors. |
| **M3 — C1–C8 Scaling, Long-Context Needle & 24 GB Portability** | Full C1/C2/C4/C8 curves (LEG A + LEG B `fill == 1.000`), needle battery (18k–131k), and 24 GB (`B=8`) validation with zero hardcoded 12 GB constants. | `failed=0`, needle `100%`, clean scaling curve documented as new HydraGen baseline. |
| **M4 *(Optional)* — Dynamic C1-Only Speculation** | Load MTP draft head only when `active_streams == 1`; release `~1.01 GiB` back to `ExpertCache` when `active_streams >= 2`. | C1 solo lift without regressing C2/C4 residency or throughput. |

---

## 5. Two Quick Decisions to Confirm Before M0 Dispatch

1. **Repo & CMake layout:** Place `engine/src/hydragen/` + target `hydragen_v2` inside the existing CMake tree on a fresh branch (`hydragen-v2` off `6de06021`) so it links the proven CUDA/CPU kernel libraries directly without duplicating kernel sources *(recommended)*, vs. a brand-new repository.
2. **M1 Serve front-end:** Use a clean JSON-line IPC behind a thin `server.py` adapter in M1 so tokenizer/chat-templates/`opt298` work on day 1 *(recommended)*, vs. writing a native C++ HTTP/tokenizer server in M1.
