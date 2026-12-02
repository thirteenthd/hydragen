# v0.0.5 — Concurrent Layer Engine: Full Rewrite of verify.cpp + generate.cpp for Agentic Traffic

Status: owner ruling 2026-12-01 — §296 H1 halted before arms ran; `v0.0.4` (`lane_host_serve.inc`, 7,599-line serve clone over untouched `verify.cpp`) closed. This doc supersedes [v0.0.4-clean-host-pipeline.md](v004-clean-host-pipeline.md). Base for engine work: ms01 `~/hydragen-sync180` branch `c0-layer-engine` off **`epoch-292` (`73064891`)** (neither the 331-line `m2-293` graft nor `h0-294`'s `lane_host_serve.inc` is carried).

## 1. Grounding — Why Both `verify.cpp` and `generate.cpp` Must Be Rewritten

Both `generate.cpp` (24,382 lines) and `verify.cpp` (5,502 lines) — alongside `prefill.cpp` (8,987 lines) — were engineered around maximizing single-stream performance. Keeping `verify.cpp` frozen under `v0.0.4` left every structural bottleneck against agentic concurrency intact:

1. **Monolithic 48-layer GPU spin-wait graph (`verify_kernels.cu:1329`).** `wait_flag_ge_kernel` spins `while (*flag < value) strata_spin_pause();` on the GPU across all 48 layers. Designed to minimize single-stream kernel launch latency, it locks a single batch across all 48 layers, prevents GPU compute / CPU pool / PCIe copy overlap across independent microbatches, and inflates `nvidia-smi dmon sm` to 91–99% spin occupancy while memory bandwidth sits near 22%.
2. **Baked per-slot-permutation CUDA graphs (`verify.cpp:1415, 4043`).** `exec_bm_[bkey(rows, S, hbase)]` bakes raw `slots_[brow_[t]]` pointers into a separate 48-layer CUDA graph for every ordered subset of slot IDs. This forces LRU graph eviction and `drop_batch_graphs()` on slot churn, and explicitly disables optimizations (`side_proj`, `sidem`, `df_branch_`, `pdl_window`, and `STRATA_QSA_SLOTS` under streamed KV) whenever `batch_rec_` is true (`verify.cpp:1357–1404`).
3. **Dual-engine split (`Prefill` vs `Verifier`) + 2.66 GiB borrow conflict.** `Prefill` borrows **1,627 of 1,810 expert cache slots (2.66 GiB)** on the 12 GB RTX 3080 Ti for a 4,352-token chunk ring; `Verifier` caps decode at `kWindowMaxT = 8..16` inside the spinning graph; `short_read = 64` forces 90-token agentic turns to pay an ~880–1,114 ms PCIe sweep plus `lend`/`refill`; synchronous `conversation cache: parked` (130–275 ms) and slot take/give-back (40–100 ms) stall the lane thread.
4. **Static single-stream VRAM reservations.** `--batch 4` hard-locks `4 × 0.58 GiB = 2.33 GiB` in static slot sessions, plus `~1.01 GiB` for MTP draft weights (`835 MiB` draft layer + `178 MiB` draft head) that perform zero work in batch mode (`drafts accepted 0 of 0` on every C4 request), starving the expert cache to 1,810 slots (69% hit rate vs 84% at 3,836 slots per §290).
5. **Measurement methodology law (new).** `opt-293-m2on` proved that early-EOS `fill` swings (`0.47` vs `0.74`, `comp 1981` vs `3121`) manufacture ~20% apparent fleet regressions and +11 pp idle shifts even when pure-decode speed is identical (`70.7` vs `70.9 tok/s`). Every `v0.0.5` bench arm MUST run **both** a **fixed-completion-length (`ignore_eos` / fixed `max_tokens`) comparator leg** and the natural-EOS agentic wave.

## 2. Keep vs Replace Boundary (Pinned to Symbols)

- **KEEP (reused as leaf libraries):**
  - `strata::kernels::*` — CUDA attention, GDN, QSA, router, MoE, combine, commit, and sampler kernels (adding minimal indirect-descriptor adapters only where a leaf kernel currently expects a baked `SessionState*`).
  - CPU AVX2 expert pool (`expert_pool_dispatch_multi`).
  - PCIe staging primitives + `PcieModel`.
  - `ExpertCache` + VMM fixed-VA segments (`set_segment_bytes`, `VmmRange`).
  - The banked `epoch-292` (`73064891`) M1 epoch-versioned residency generations + L4 reclaim rules.
  - Legacy `generate.cpp` + `verify.cpp` remain untouched as the default parity control (`control-pre-0221` / knob-OFF).

- **REPLACE (new code in `engine/include/strata/concurrent/` and `engine/src/concurrent/`, opt-in behind `--concurrent-engine` / `STRATA_CONCURRENT_ENGINE=1`):**
  - `Verifier` (`engine/src/core/verify.cpp`) + concurrent `Prefill` usage → **`LayerEngine`**.
  - `generate.cpp`'s serve loop (and retired `lane_host_serve.inc`) → **`UnifiedScheduler` / `ConcurrentHost`**.
  - Synchronous park/restore/checkpoints on the lane → **`StateIOService`**.

## 3. Three-Component Concurrent Architecture

```text
                ┌──────────────────────────────────────────────┐
Requests ──────►│  UnifiedScheduler / ConcurrentHost           │◄── StateIOService
(BGEN / turns)  │  • Unified token budget (no read_part/win    │    (async park/restore,
                │    split, no lend/refill, no in_prompt_read) │     disk v2, checkpoints)
                └──────────────────────┬───────────────────────┘
                                       │ emits MicroBatch A & B
                                       ▼
                ┌──────────────────────────────────────────────┐
                │  LayerEngine (replaces Verifier + Prefill):  │
                │  • Indirect StepBatch (no baked slot ptrs)   │
                │  • Spin-free LayerPreMoE / LayerPostMoE      │
                │  • Two-Batch Ping-Pong Overlap (A ∥ B):      │
                │      GPU runs B while CPU+PCIe serve A       │
                │  • Mixed decode + chunked-prefill steps      │
                └──────────────────────┬───────────────────────┘
                                       │
                                       ▼
                ResidencyService (banked epoch-292 M1 + L4) + Pooled VRAM Cache
```

1. **`LayerEngine`:**
   - **Indirect `StepBatch` device descriptor:** carries `slot_ids[T]`, `pos[T]`, `seq_lens[T]`, `kv_page_tables`, `gdn_state_ptrs[slot]`, and emit/prefill mask. Graphs or layer launches are keyed **only by bucketed token count `T ∈ {1, 2, 4, 8, 16, 32, 64, 128}`** — zero per-slot-tuple graph capture and zero `drop_batch_graphs()` on slot churn.
   - **Spin-free per-layer split:** `LayerPreMoE(L, T)` (norms, GDN/QSA, router → writes mapped ping-pong buffer `buf[p]` and records CUDA event `ev_routed[p]`, zero `wait_flag_ge_kernel`) and `LayerPostMoE(L, T)` (resident VRAM experts + staged PCIe experts + combine).
   - **Two-batch ping-pong overlap (`Batch A ∥ Batch B`):** compute stream executes `PostMoE(L-1, B)` + `PreMoE(L, B)` while the 11-core CPU pool + PCIe copy stream service `A`'s Layer `L` misses; then the two microbatches swap roles. Eliminates GPU spin-wait stalls and overlaps CPU+PCIe misses with GPU compute at every layer.
   - **Unified mixed-batch step:** decode rows and chunked-prefill rows execute in the same Layer `L` pass, piggybacking decode expert loads onto prefill sweeps with zero 2.66 GiB slot borrow and zero `lend`/`refill`.

2. **`UnifiedScheduler` / `ConcurrentHost`:**
   - Implements the serve protocol (`BGEN`, `BSTOP`, `PP`, `BDONE`, etc.) behind `--concurrent-engine` / `STRATA_CONCURRENT_ENGINE=1`.
   - Applies a unified token budget per step: ready decode rows are scheduled first (protecting ITL), and remaining budget fills with chunked prefill tokens across Batch A and Batch B. Eliminates the `read_windows` vs `read_part` cliff, `lend`/`refill`, and `in_prompt_read` freezes.

3. **`StateIOService` + `ResidencyService` (banked M1):**
   - Dedicated background thread owns KV/GDN parking (130–275 ms), restore (56 ms), disk v2 spill, and checkpoints using CoW/double-buffered host snapshots so the step loop never stalls on host memory copies or disk I/O.
   - `ResidencyService` (M1 `epoch-292` generations + L4 reclaim) serves async expert cache swaps across epochs.
   - **VRAM reclamation policy:** pooled/paged KV + elastic GDN slots + batch-mode MTP offload (~1.01 GiB) → target **≥ 3,000–3,500 expert cache slots** on the 12 GB RTX 3080 Ti.

## 4. Staged Build Sequence (C0–C3) with Pre-Registered Gates & Kill Criteria

- **C0 — Spin-Free Ping-Pong Layer Spike** (standalone `LayerEngine` bench/test binary on ms01 `c0-layer-engine` off `epoch-292 73064891`, at equal **1,810-slot** cache, zero `generate.cpp` serve baggage):
  - **Gates:**
    1. Parity vs `Verifier`: greedy token match on control residency, max abs logit diff within FP-order tolerance, zero CUDA/assert errors.
    2. Zero `wait_flag_ge_kernel` on the execution path.
    3. Ping-pong overlap win: 2-microbatch `A ∥ B` (2+2 rows = 4 streams) step time `< 1.35×` 1-microbatch (2 rows) **OR** 4-stream decode tok/s `≥ +25%` vs legacy `Verifier::run_slot_rows` (4 rows) at equal 1,810 slots.
    4. Per-layer host/event orchestration overhead `< 1.5 ms` total across 48 layers (`< 0.03 ms/layer`).
  - **Kill / pivot criterion:** if ping-pong `A ∥ B` fails to beat legacy `Verifier` 4-row decode by `≥ +15%` (or step ratio `≥ 1.45×`), stop and diagnose (e.g., phase-graph capture vs eager launch, super-blocking) before C1.

- **C1 — Unified Mixed Step (Decode + Chunked Prefill):**
  - Extend `LayerEngine` buckets to `T=32..128` for mixed decode + chunked prefill without the 2.66 GiB borrow.
  - **Gate:** 90–1,000 token turns overlap active decode with ITL p95 `< 60 ms`, `idle < 15%`, and measurable expert dedup across prefill+decode rows on fixed-token waves.

- **C2 — Pooled KV/GDN + Batch VRAM Reclaim + M1 Epoch Integration:**
  - Pooled slot state + batch-mode MTP offload + M1 epoch cache (`ResidencyService`).
  - **Gate:** cache grows `1,810 → ≥ 3,000` slots on 12 GB 3080 Ti; coverage `≥ 80%`; fixed-token C4 pure decode `≥ +30%` over C0's 1,810-slot baseline; zero L4/epoch assertions.

- **C3 — Clean `ConcurrentHost` + `StateIOService` + Full Fleet Validation:**
  - ~1–2K-line serve host behind `--concurrent-engine` / `STRATA_CONCURRENT_ENGINE=1` + async park/restore.
  - **Gate:** full C1/C2/C4/C8 bench (**both** fixed-length `ignore_eos` leg and natural-EOS agentic leg), `failed=0`, 10-prompt probe match on fixed residency, zero cross-leaks, physics-grounded fleet scaling (C4 `≥ 65–85+ tok/s`, smooth TTFT/ITL under C4/C8 vs ~42 tok/s baseline).

## 5. Standing Laws

- Opt-in `--concurrent-engine` / `STRATA_CONCURRENT_ENGINE=1`; legacy `generate.cpp` + `verify.cpp` remain untouched as parity control.
- No ms01 binaries in public commits; engine commits live on ms01 feature branches referenced by hash in `docs/CHANGES.md`.
- Same-day same-binary comparators + mandatory fixed-token (`ignore_eos`) comparator leg in every bench pair.
- 3090 off-limits; ms01 bench lock (`~/g9/bench.lock`) honored on all benchmark runs.
