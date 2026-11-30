# HydraGen MP-Epoch architecture — dynamic multi-pipeline concurrency

Status: pre-registered design for campaign §290+. Campaign base: sync180 dynconc-arena 76cf24e5 (dyn-conc P2 stage C/C.5: cache-funded arena admission + reservation collateral).
Grounding: hydragen-sync180 @ dynconc-arena (3665a350 + stage-C WIP), line refs as read 2026-11-30.

## 0. What "true concurrency" means here, operationally

Not "more streams inside one lane." A system has true concurrency when, measured:

1. **Overlap ratio** — fraction of supply bytes (H2D expert/KV copies) that move while a decode window is in flight. Target > 70%. Today it is ~0 by construction: supply runs between windows (generate.cpp:14456–14486).
2. **Wire utilization during decode** ≥ 18 GB/s (from 5.9–10.2, §282; ceiling 22–24.7, §281 proves it reachable).
3. **Lane cycle time** (host chain between windows) < 10 ms (from 22.7 ms floor, §277).
4. **Fleet scaling curve** — fleet tok/s vs stream count stays ≥ 0.7× linear to 8 streams. This is the discriminator: §288/289 showed overlap inside a phase-serialized lane moves the queue, not the curve.

## 1. The wall, restated as one sentence

One host lane interleaves execute / supply / admit / dispatch because the expert cache is one in-place-mutated structure, and its only safe mutation point is "execution idle" (generate.cpp:14465: "A slot is overwritten only after its old expert stopped being planned for the GPU (step 2, between windows)").

## 2. Design laws

- **L1 — No in-place mutation of anything a window may read.** Supply writes fresh slots and publishes a new cache *generation*; it never overwrites a slot an in-flight or planned window reads.
- **L2 — Pipelines communicate by queues and epoch-stamped publications, never by shared mutable state.** The residency table is the only shared structure and it is versioned (L3).
- **L3 — The residency table is double-buffered; a window launches against one generation.** Flip = patch the generation at the pre-launch hook (generate.cpp:2232 already patches changed entries as (index, entry) pairs before launch). Kernels read the table on non-blocking streams (generate.cpp:10238) — they already indirect through it.
- **L4 — Epoch-safe reclamation.** Every slot carries the epoch of its last planning window. A slot is restageable when `epoch_now − last_plan ≥ in-flight depth + 1`. This replaces the "between windows" fence. Fork pins (§222: `slot_use > 1` = being decoded) count as live plans.
- **L5 — One staging service owns the copy engines.** All H2D/D2H (decode misses, prefill reads, adapt prefetch, park/checkpoint) are clients of one queue with priority classes and a fund floor. The copy engine is already shared and capped ad hoc (STRATA_ADAPT_ASYNC_BATCH, "the copy engine is shared with the windows").
- **L6 — The host is an event pump, not a participant.** No pipeline work runs inline in the between-window gap.

## 3. Process / stream topology per card

```
Scheduler (host thread)          control plane only: lane count, priorities, budgets
  ├─ Decode lane(s) 1..M         verifier thread + compute stream (graph replay)
  ├─ Supply pipeline             staging thread + staging stream(s) + copy engines
  ├─ Admission pipeline          BGEN / lend / relayout / refill, epoch-gated
  └─ Prefill/park pipeline       reads + park/checkpoint as staging-queue clients
GPU per card:
  compute stream(s)  ∥  staging stream(s)  ∥  admission copies
```

Lane count M is the *dynamic* knob (the "dynamic multi-pipeline" part): M=1 + continuous supply is the primary configuration on one card — the win there is pipeline parallelism (supply ∥ execute ∥ admit), not lane∥lane. M>1 earns its keep only when SM headroom exists (decode is latency-bound at 5.9 GB/s, §282, so SMs idle while the wire idles; two lanes + one staging stream fills both). The scheduler moves M on measured wire utilization and lane cycle time, under the row-cap and host-chain-cost trade.

## 4. The epoch-versioned cache

- Virtual slot addresses are permanent (VMM: ExpertCache::set_segment_bytes, #533; graphs and captured pointers hold addresses — they never move).
- Physical backing is segments; the two "regions" are the **mapped backing sets** (serving ∪ staging) under the fixed virtual space. Handover = map/unmap segments, governed by the stage-C funder + fund floor (STRATA_COW_CACHE_FUND, STRATA_COW_FUND_MIN_PCT) — the arena and the cache are already two ends of one budget in the WIP.
- A generation = (table buffer, slot→expert map, epoch stamp). Publish = patch the changed entries into the standby table (existing hook), flip the generation register pre-launch.
- Reclaim = L4 epoch rule + the existing pool-reclaim machinery, no §288-style gates beside reads.

## 5. What already exists vs what is replaced

Reuse (verified in code):
- `Verifier::set_stream` external compute stream (verify.hpp:343); two verifiers per stage already share it; commit is queued on the stage stream with **no host wait** (verify.hpp:294) — the GPU-side commit machinery exists.
- Per-stage `adapt_stream` (generate.cpp:6273 in the cur-c5 lineage) — a staging stream already exists per stage.
- Residency-table staging + pre-launch patch hook (generate.cpp:2232, 10238, 10885).
- VMM segments, shrink/grow with fixed addresses (#533); cow-arena VMM windows + budget/claim/funder (dyn-conc P2 A/B/C).
- `in_flight` tracking (generate.cpp:14020, 14386) — the epoch counter hangs on this.
- Deferred/unattached slot sessions (cow_deferred) — the admission pipeline's client model.

Replaced/deleted:
- The 4-step adapt state machine and its between-windows ticks (adapt_tick, generate.cpp:14726; the tick chain at 16362/17186/19880).
- The `a_pl_idle` stage-idle fence (generate.cpp:20468) → epoch rule.
- ADAPT_FETCH-off-under-batch rule; §288 reclaim gates beside reads.
- The monolithic between-window chain (verify → supply steps → admit → dispatch) → scheduler + queues.

## 6. Migration stages (§290+)

- **§290 — Lane telemetry + predictor offline study.** Split the 22.7 ms by phase; replay logged routing traces offline for next-window prediction hit-rate. **Kill criterion:** if predicted hit-rate can't beat what today's between-windows adapt achieves, region-swap/epoch supply is a non-starter; bank the finding.
- **§291 — Multi-lane spike (throwaway).** Two Verifier instances on two streams, disjoint slot sets, no cache sharing, one card (3080 Ti / 3060 Ti class). Proves stream concurrency, graph capture, and commit interleave hold before any epoch work. Cheap, reversible, and it prices SM contention early.
- **§292 — Epoch-versioned cache.** Generation double-buffer + patch-hook publish + L4 reclaim. Parity control from `control-pre-0221` tag; token-identical outputs required.
- **§293 — Supply pipeline live.** Staging thread ∥ windows; overlap ratio and wire gates (§0.1–0.2).
- **§294 — One staging queue.** Prefill reads, park/checkpoint as clients; delete the read-queue arms.
- **§295 — Admission off-lane.** BGEN/lend/relayout/refill epoch-gated.
- **§296 — Dynamic M + fleet validation.** Lane-count governor on; fleet curve vs §283 green + 4×100k arms; §0 acceptance measured end to end.

## 7. Risk register

- **Predictor quality is the load-bearing wall.** Epoch supply shifts the ceiling from lane cycle time to prediction hit-rate. §290 prices it first.
- **CoW/park interaction with epochs.** Forked pages pin source slots (§222); the epoch rule must treat pins as live plans or park/CoW breaks under churn (cf. the cow-m2fix SIGSEGV class).
- **Patch cost scales with swap count** (~90/round today). Bound the boundary flip by patch budget as well as swap budget.
- **VMM segment churn** is a new PCIe consumer; keep a §285-style cap arm as control.
- **SM contention at M>1** can halve per-lane rate; M is a governor knob with a measured floor, not a free win.
- **Graph pointer stability:** captured verify graphs hold slot addresses; the design keeps addresses fixed (only backing pages move) — any implementation that moves an address is rejected at review.

## 8. Standing laws honored

No ms01 binaries in public commits; parity controls from the `control-pre-0221` tag; bench on 12 GB RTX 30-series + 64 GB host RAM (ms01, bazzite.chung.lan); 3090 off-limits.
