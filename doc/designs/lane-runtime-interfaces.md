# v0.0.3 lane-runtime — the interface contract in prose (§292 W2)

Status: W2 deliverable, 2026-11-30. The header is `engine/include/strata/runtime/lane_runtime.hpp`,
the shells are `engine/src/program/lane_runtime.cpp`. Per the Architect review amendment §6.5
(v003-lane-runtime.md), this contract FREEZES before W1's M1 merges: M1's publish API lands as
`ResidencyService::publish` here, and M1+ work implements to these signatures. Companion docs:
v003-lane-runtime.md (campaign, keep/replace boundary, gates), mp-epoch-architecture.md (laws L1–L6,
topology). Line references are to the GitHub lineage as read 2026-11-30.

## 1. What the contract is for

The rewrite keeps the kernels, the captured graphs, and the doorbell protocol, and replaces the host
around them. The host's new shape is five components with queues between them and no shared mutable
state. This document states, in prose, what each component may assume about the kept machinery and
what it owes the other components. The header encodes the same statements as types.

Boundary law (v003 §2): the runtime EXPRESSES CALLS to `strata::kernels`, the Verifier graph
machinery, the flagA/flagB/flag_ protocol, the CPU pool, PCIe staging, and ExpertCache+VMM. It never
reimplements them. No CUDA call appears in the new host except through those services.

## 2. The captured graph's input contract (what LaneRunner must feed)

`Verifier::record_window` (verify.cpp) captures one window — T tokens at consecutive positions, all
layers, one graph — and `exec_bm_` caches the instantiated graph by row layout. Replay
(`run_slot_rows`, verify.hpp:256) is only correct if the host keeps these invariants:

1. **Mapped buffers are the inputs.** The graph reads host-mapped words and buffers the host writes
   without CUDA calls: `h_x_` (T × n_embd doorbell payload), `h_ids_` (T × k), `h_w_` (T × k), the
   plan slots, the seq word, and the flag words `h_flag_`, `h_flagA_`, `h_flagB_` (verify.hpp:735–741).
   The lane writes these through the kept Verifier paths only; nothing else may touch them.
2. **The doorbell protocol is served, not redesigned.** Per layer the captured graph waits
   `flagA` (the GPU plan is in place) → launches the VRAM-resident experts → waits `flagB` (the
   PCIe share's DMA copies landed) → launches the streamed experts → waits `flag_` (the CPU rows) →
   combines (§291, read from verify.cpp:2865–2874 and the pool callback). The host answers these
   waits inside the pool callback: `expert_pool_dispatch_multi` publishes the plan first (P6),
   stages the PCIe share and raises flagB ordered behind the queued copies
   (`raise_flag_b_ordered`, flag_order.hpp), then lands the CPU rows and raises flag_.
   **Servicing contract (amendment §6.1, calibrated):** the answer runs on the lane thread — no
   thread hop, no queue, no allocation — within the layer's execution budget (gpu-section ≈ 1.6
   ms/layer, §291 measured). The M2 GATE is RELATIVE: adapter delta = p99 per-event (flag-set →
   pool-response) with lane-runtime ON minus the same-binary knob-OFF control, under **+0.1 ms**,
   computed from the per-event stamps below, never cross-run. The 0.5 ms absolute is the campaign
   end-state target (M4/M5 era), to be re-derived from per-event baseline once the stamps exist.
   **Per-event stamps (contract obligation):** the adapter records per layer event
   `DoorbellStamp{window_id, layer, entry_ns, return_ns}` into a per-lane lock-free ring
   (`DoorbellStampRing`: two steady-clock reads + one ring write, never blocks, drop-counted).
   The GPU-side flag-set moment stays where it already lives — the kept balancer's per-step
   GPU-clock words (`set_pcie_balance` / `h_bal_`, verify.hpp:749) when active. The knob-OFF
   control arm must emit the same per-event stamps from the existing pool callback (an M2 bench
   obligation on the control side, so the delta is computable same-binary). The §291 per-window
   proxy (p50 0.46 / p90 0.75 / p99 0.99 / max 1.47 ms, n=1873) is a CEILING, not a baseline:
   per-window means understate per-event tails. If the per-event baseline shows servicing eating
   materially into the ~1.6 ms gpu-section budget, that is a FINDING pricing a future
   pool-dispatch optimization — it does not gate §292.
3. **P6 publish order is the graph's contract.** Plan-first publish is what makes the GPU's expert
   work overlap the CPU pool (§291: the flag-level host stall is 0.06 ms/layer). Any host that
   reorders plan publish behind the CPU work re-serializes the two devices and is rejected.
4. **The residency table is patched, never swapped under a live graph.** The captured graph reads
   the DEVICE table at a baked-in address (`VerifyHits::d_res`). The kept pre-launch hook
   (`Verifier::set_pre_launch`, verify.hpp:441) runs before every launch; the existing host uses it
   to patch changed entries as (index, entry) pairs via `strata::kernels::res_patch` on the
   verifier's own stream, ordered before the graph launch, for the main table AND every layer-split
   stage copy (generate.cpp `res_sync`, ~line 15867 in this lineage). The new host keeps exactly
   this mechanism: `ResidencyService::publish` takes the changed pairs (from
   `ExpertDispatch::res_dirty` / `res_dirty_idx`) and patches every mapped copy pre-launch
   (amendment §6.3a/b/c). Patch overflow keeps the existing full-table-upload fallback
   (`res_patch_pairs` returns −1 past the cap, 16384 pairs).
5. **Addresses never move.** VMM keeps every slot's address fixed across shrink/grow
   (`ExpertCache::set_segment_bytes`, #533); captured graphs hold those pointers. Only backing
   pages move (map/unmap segments). An implementation that relocates a slot address is rejected at
   review (mp-epoch §7).

## 3. Threading model

Per card (mp-epoch §3), one thread per pipeline, queues as the only channels:

| Thread | Component | Waits on | Never does |
|---|---|---|---|
| lane × M (M=1 primary) | LaneRunner | `try_pop` only | block on admission/supply/IO; inline pipeline work (L6) |
| staging | StagingService | its priority queues | touch lane state |
| admission | AdmissionService | request queue + staging completions | run on the lane |
| control | Scheduler | telemetry | move data |

The doorbell path is NOT a thread hop: the pool callback (`LaneRunner::pool_doorbell`) runs inside
`run_slot_rows` on the lane thread and calls `expert_pool_dispatch_multi` directly. The lane loop
is: try_pop a `ReadyWindow`; empty → idle (no fake work — the Scheduler reads the idle as demand);
else publish `WindowLaunch` (epoch stamp + planned rows), replay, publish `WindowCompletion`.
Between-window gap: nothing but the queue hand-off (L6). The kept GPU-side commit (queued on the
stage stream, no host wait, verify.hpp:294) stays as-is.

## 4. Ownership rules — L1–L6 mapped to components

- **L1 (no in-place mutation a window may read)** → ResidencyService is the cache's only writer;
  supply writes fresh slots; `supply_allowed` refuses a copy-in onto a still-planned slot.
- **L2 (queues + epoch-stamped publications, no shared mutable state)** → the `Queue<T>` types;
  `ReadyWindow`/`WindowCompletion`/`WindowLaunch` carry the generation/epoch stamps; no component
  reads another's internals.
- **L3 (double-buffered residency table; a window launches against one generation)** →
  ResidencyService owns generations; `install_publish_hook` wires `set_pre_launch` per lane; the
  host-side table (`ExpertDispatch::host_res`) is the standby copy patched before the flip.
- **L4 (epoch-safe reclaim)** → `restageable(slot, epoch_now)`: restageable when
  `epoch_now − last_plan ≥ in-flight depth + 1`; live plans include in-flight windows, fork pins
  (`slot_use > 1`), and park captures (amendment §6.4); donor `last_plan` is the MAX over all CoW
  aliases; `arena_trim_epoch_gated` gates VMM detach/trim on the same rule.
- **L5 (one staging service owns the copy engines)** → StagingService's four-class queue
  (miss-fill > prefill-read > prefetch > park) under the fund floor (STRATA_COW_CACHE_FUND /
  FUND_MIN_PCT). EXCEPTION, pinned by amendment §6.1: the per-layer flagB copies inside a window
  stay inline in the doorbell path (Verifier's copy stream + `raise_flag_b_ordered`);
  StagingService's role there is the per-window GPU/PCIe SHARE decision
  (`PcieModel`/`set_pcie_balance`), made before launch.
- **L6 (the host is an event pump)** → the lane loop above; the deleted machinery (adapt 4-step
  tick, `a_pl_idle` fence, `in_prompt_read` gating, §288 reclaim gates) has no home in this
  contract — its functions become queue clients (StagingService jobs, ResidencyService epochs).

## 5. Component contracts (the five signatures as shipped)

1. **ResidencyService** — `open(ExpertCache&)` (sole writer); `publish(vector<ResidencyPatch>, err)`
   (the M1 API: patch pairs into every mapped table copy pre-launch, flip the generation);
   `install_publish_hook(LaneRunner&)`; `restageable(slot, epoch_now) -> SlotReclaim`;
   `pin_for_park_capture/release_park_pin`; `arena_trim_epoch_gated`; `epoch_next`;
   `coverage() -> CoverageStats`; `supply_allowed`.
2. **StagingService** — `open(StagingBudget{PcieModel*, fund_floor}, ResidencyService&, err)`;
   `run()` (one worker, class priority); `submit(StagingJob{cls, layer, expert, slot, bytes,
   window_id, chunk_last})`; `queued(cls)`; `bytes_moved()`; `pop_transfer(TransferRecord&)` +
   `journal()` — the per-transfer {bytes, timestamp, class, window id} journal the §295 overlap
   gate requires (blueprint §3, W3 finding).
3. **AdmissionService** — `open(AdmissionConfig{chunk_bytes, collateral_floor}, ResidencyService&,
   StagingService&, err)`; `accept(prompt, err)`; `run()`; `ready() -> Queue<ReadyWindow>&`.
   Prefill read = a chunk sequence of `PrefillRead` staging jobs; slot alloc + KV layout +
   lend/refill + arena collateral happen on the admission thread; publish `ReadyWindow` stamped
   with the current generation.
4. **LaneRunner** — `open(m_lanes, err)`; `set_lane_verifier(lane, Verifier&, ExpertDispatch&)`
   (borrowed); `set_pcie_balance(PcieModel*)`; `run(lane)`; `stop()`; static
   `pool_doorbell(user, x_f, ids, n_tok, k, out, layer)` — the exact `PoolMultiFn` (verify.hpp:84),
   `user` = `PoolAdapter{ExpertDispatch*, window_id, DoorbellStampRing*}`; body = stamp entry (if a
   ring is set), set `d->layers`, call `expert_pool_dispatch_multi`, stamp return, nothing else.
   `doorbell_stamps(lane)` exposes the per-lane ring for telemetry drain — the per-event stamps the
   calibrated M2 gate (adapter delta p99 ON−OFF < +0.1 ms, same-binary, never cross-run) is
   computed from. The `launch_queue`/`completion_queue` ARE the per-window launch/completion
   stamps the blueprint requires (lane-tele per-interval aggregates are insufficient for the
   overlap gate).
5. **Scheduler** — `open(SchedulerBudgets{patch_budget_pairs, vmm_churn_cap_bytes, m_min, m_max},
   err)`; `run()`; `m_desired()` (placeholder: always m_min until M5).

## 6. Milestone mapping

M1 (§292) fills ResidencyService (generations, publish, L4) — library-level, both paths can use it.
M2 (§293) fills AdmissionService + the LaneRunner replay loop and wires `--lane-runtime`. M3 (§294)
turns on continuous supply: prefetch jobs during windows, epoch-gated publish, live coverage stats.
M4 (§295) moves prefill/park/miss-fill/prefetch fully under the staging queue. M5 (§296) opens the
M governor. The shells refuse with a named `err` until their milestone lands; nothing is wired into
the `strata` target yet (the opt-in arrives with M2; the default path stays byte-identical).

## 7. Contract points where W1's epoch API may not fit (flag for the Architect)

These are the places where the existing machinery and the epoch vocabulary could diverge; the
contract states the resolution W2 assumed, and W1's M1 must confirm or amend it.

1. **"Double-buffered table" vs the baked-in device pointer.** The captured graph reads `d_res` at
   a fixed address; today's mechanism patches that ONE device table in place pre-launch (all stage
   copies), and only the host table (`host_res`) is really double-buffered. If W1's generation flip
   introduces a SECOND device table plus a register the kernels select, the graphs' baked pointers
   break the pointer-stability rule (mp-epoch §7). The contract therefore defines publish as
   "patch the exact mapped copies the live graphs read, stream-ordered before launch, then flip the
   generation REGISTER (host-side bookkeeping)" — a device-side table swap is OUT unless the
   Architect re-opens L3.
2. **`ExpertDispatch::in_flight` is not the epoch's in-flight depth.** Today `in_flight` (expert_source.hpp:684)
   marks experts the adaptive tier is copying IN — a staging flag, not a plan count. L4 needs
   per-slot `last_plan` epochs and a live-plan count (in-flight windows + fork pins + park
   captures). W1 must add that accounting; reusing `in_flight` for it would conflate copy state
   with plan state. The contract keeps them separate (`SlotReclaim::live_plans`).
3. **Epoch clock source.** The contract stamps the epoch at window LAUNCH (`WindowLaunch`) and
   counts back from completions. The existing `in_flight` tracking (generate.cpp:14020/14386 in the
   sync180 lineage) is per-slot and between-window; W1 must decide whether the epoch counter lives
   in ResidencyService (as here) or hangs on that tracking — either fits, but the launch stamp must
   be taken on the lane thread inside the pre-launch hook, not after `run_slot_rows` returns, or
   L4's `in-flight depth` term miscounts the just-launched window.
4. **Patch budget vs the flip.** `res_patch_pairs` falls back to a FULL table upload past 16384
   pairs. Under epoch churn (M3) a big swap round could silently take the upload path every window.
   The contract exposes `SchedulerBudgets::patch_budget_pairs` (mp-epoch §7: bound the flip by
   patch count as well as swap count); W1's publish must report the pair count so the Scheduler can
   shed swaps, not just the tier.
5. **Coverage stats have no live source yet.** `CoverageStats` mirrors the offline route-dump
   res=1 metric (§290). W1/M3 must instrument it in the tier or derive it from the route dump; the
   §294 gate reads it live, so a stats source is a contract obligation, not a nice-to-have.

FINDING (not a §292 gate, per the calibration ruling): the kept pool mechanics' servicing tail is
already material against the layer budget — the §291 per-window proxy gives p99 0.99 ms / max
1.47 ms against a ~1.6 ms gpu-section budget, and per-event tails are likely worse. The frozen
contract does not weaken the gate; it makes the real number measurable (per-event stamps,
same-binary delta). If the per-event baseline confirms servicing eats materially into the budget,
the 0.5 ms absolute end-state target implies a future `expert_pool_dispatch_multi` optimization —
priced by the stamps, owned by the campaign, not by this contract.

## 8. Build note

`lane_runtime.cpp` compiles clean against the CUDA backend with the engine's flags
(MSVC `/W4 /utf-8 /std:c++20`, CUDA 13.5 headers, zero warnings from the new files). The HIP and
SYCL backends build the same CUDA tree through their compat layers; their builds run on ms01 CI
when the file is wired into a target (M2). No existing engine file is modified by this skeleton.
