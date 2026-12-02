# v0.0.3 — the lane-runtime rewrite: keep the kernels and graphs, replace the host

Status: pre-registered campaign §292+ (2026-11-30). Decision (owner): "squeeze nothing more out of
generate.cpp/verify.cpp for pipeline efficiency — keep the speedy parts (CUDA kernels and graphs)
and rewrite everything else on the dynamic-pipeline architecture." Campaign tree: ms01
`~/hydragen-sync180` (dynconc-arena 76cf24e5 base — the arena/funder/VMM stage-C machinery lives
there); acceptance tree = sync180 @ 1810 slots unless a milestone re-prices it. The old serve path
stays buildable and is the parity control throughout (LAW: parity controls from `control-pre-0221`).

## 1. What the measurements already decided (why this rewrite is not another scheduling arm)

- §291: the per-layer device overlap (GPU resident experts ∥ CPU pool) already exists — P6
  plan-first publish; the host's flag-level stall on the GPU is 0.06 ms/layer. Window mechanics
  are NOT the wall. Any further "reorder the serial work" arm is dead on arrival.
- §290: the wall is (a) the request path — prefill read 1217–1423 ms + admission block 358–944 ms,
  both ON the lane; (b) lane idle 32–42 % of wave span; (c) capacity — coverage 0.69 @ 37
  slots/layer, 0.84 @ 80, 0.94 @ 160 (offline replay), which prices both the pool term and the
  GPU expert section. The predictor premise is dead (kill criterion fired): supply earns its keep
  by CAPACITY and CONTINUITY, not by prediction.
- The structural cause is unchanged: one host lane interleaves execute / supply / admit / dispatch
  because the expert cache is one in-place-mutated structure whose only safe mutation point is
  "execution idle". The rewrite removes that cause instead of scheduling around it.

## 2. The keep/replace boundary (pinned to symbols)

KEEP (the speedy parts — reused as a library, byte-identical):
- `strata::kernels` — every CUDA kernel (attention/GDN, router, moe_route, combine, expert
  grouped/streamed launches, commit kernels).
- The graph machinery in `Verifier`: `record_window` (capture incl. the flagA/flagB/flag_ doorbell
  waits and stamped waits), `exec_bm_` shape-keyed graph cache, `cudaGraphUpload`/`cudaGraphLaunch`
  replay in `run_slot_rows`, the mapped-buffer input contract (h_x_, h_ids_, h_w_, plan slots,
  seq/flag words), `set_stream`, GPU-side commit with no host wait.
- The doorbell/flag protocol itself — §291 measured it tight (0.06 ms); the new host SERVES it,
  it does not redesign it.
- CPU expert pool (`expert_pool_dispatch_multi` + AVX kernels), PCIe staging primitives
  (`pcie_layer`, DMA blobs), `PcieModel`/`set_pcie_balance` (spike-291 made it batch-live).
- `ExpertCache` + VMM (`set_segment_bytes`, fixed virtual addresses, shrink/grow), cow-arena
  windows + budget/claim/funder (stage C), `in_flight` tracking.

REPLACE (the host — new source, new control flow):
- The serve loop's phase chain in generate.cpp: batch_step → supply steps → admit → dispatch,
  the 4-step `adapt_tick` state machine and its between-windows ticks, the `a_pl_idle` stage-idle
  fence, `in_prompt_read` gating (supply/adapt stop during reads), §288-style reclaim gates,
  ADAPT_FETCH-off-under-batch. These are DELETED from the new path, not patched.
- The monolithic request path: prefill read, lend/refill, arena admission, session save inline
  with the lane.

## 3. The new runtime (five components, queues between them, no shared mutable state)

```
AdmissionService ──ready-queue──► LaneRunner ──window-completions──► (emit, KV commit)
      ▲                                │                                  ▲
      │ reservations                   │ per-layer doorbell service       │ KV/slot lifecycle
      │                                ▼                                  │
ResidencyService (generations, epoch reclaim) ◄──supply-needs── StagingService (one copy-engine queue)
      ▲                                                          ▲
      └────────────── VMM segments / ExpertCache ◄───────────────┘ (prefill reads, park, miss-fill, prefetch = clients)
```

- **LaneRunner** — owns M `Verifier` instances; replays windows continuously from the ready-queue;
  its per-layer pool callback is a thin adapter over `expert_pool_dispatch_multi` + the plan
  publish (the P6 order is the graph's contract). It NEVER blocks on admission, supply, or I/O:
  if no ready rows exist it idles the lane (no fake work), and the scheduler sees that as demand.
- **ResidencyService** — the only owner of the cache. A generation = (table contents, slot→expert
  map, epoch). Publish = patch changed entries into the standby copy and flip pre-launch (the
  existing hook, verify.cpp pre-launch patch); windows launch against one generation. L4 reclaim:
  a slot is restageable when `epoch_now − last_plan ≥ in-flight depth + 1`; fork pins count as
  live plans. No in-place overwrite of anything an in-flight window may read (L1).
- **StagingService** — one queue owning the copy engines with priority classes:
  miss-fill > prefill-read > adapt-prefetch > park/checkpoint, under the fund floor
  (STRATA_COW_CACHE_FUND / FUND_MIN_PCT). Every H2D/D2D/D2H in the system is a client (L5).
  MUST emit a transfer journal — per-transfer {bytes, timestamp, client class, window id}: the
  §295 overlap gate is unmeasurable without it (W3 finding: route-dump stamps are
  stdio-flush-lagged to ~98% duty, dmon rxpci has no copy-engine attribution).
- **LaneRunner** — emits per-window launch/completion stamps (lane-tele per-interval aggregates
  are insufficient for the overlap gate).
- **AdmissionService** — prefill read (chunked, as a staging client), slot allocation, KV layout,
  lend/refill, arena reservation collateral. Publishes ready slots to the LaneRunner queue.
  This is where the measured 1.2–1.4 s + 0.4–0.9 s per request moves OFF the lane.
- **Scheduler** — budgets and the lane-count governor M (last milestone; M=1 + continuous supply
  is the primary configuration, per the mp-epoch doc §3).

## 4. Milestones and pre-registered gates (each is a bench arm on the canonical fleet shape)

- **§292 — M1 epoch-versioned cache** (library-level, in ExpertCache/Verifier/apply_pending; both
  paths can use it). Generations + patch-hook publish + L4 reclaim; the between-windows fence
  becomes the epoch rule. GATE (as run): C4 fleet within noise (±3); trace assertion "no slot
  overwritten while planned-in-flight" fires zero times; failed=0. The pre-registered
  token-identical gate was FALSIFIED as a gate (§292, six same-binary bisects): control-to-control
  is cross-boot deterministic, but any knob that moves the tier's publish boundary reorders
  residency relative to window launches and the usage→pick→residency cascade flips near-tie
  argmax — while per-launch device-table checksums (RES_SUM) equal control's at every launch and
  CHECKRES shows 0 mismatches. Ratified M1-class gate set (msg_5a1ca338bfbd answer): zero
  assertions + zero refusals + content-verified publishes + fleet-within-noise + failed=0, PLUS a
  mandatory PUB=0 leg (stamp+gate without publish deferral) byte-identical to control — the only
  leg separating epoch-rule violations from timing-policy drift; required in every M1-class arm.
  RESULT: PASS on the ratified set (epoch-292 15d0bbc7; 2546 generations, 0 L4 refusals, 0
  assertion hits; C4 38.0 vs 39.3; PUB=0 bisect byte-identical).
- **§293 — M2 admission off-lane** (first new-runtime component; the big measured win). Prefill
  read + lend/refill + arena admission run in AdmissionService; the lane replays other streams'
  windows meanwhile. Safety legs: the ratified M1-class set, PUB=0 byte-identical leg included.
  Carried obligations from M1 conformance: ResidencyService::publish RETURNS pair count +
  full-upload-fallback decision (SchedulerBudgets::patch_budget_pairs has no consumer until then,
  W1 flag 4); resolve the uint64 epoch_now vs signed slot_last_plan comparison deliberately
  (M1 guards against unsigned-wraparound restageable reads).
  GATE: lane idle (p2agg gaps ≥300 ms) < 20 % (from 32–42 %); C4 fleet ≥ +10 % vs the SAME-DAY
  same-binary control arm (43.2 lineage; §292 conformance measured control at 46.9 at the
  2026-11-30 machine state — comparator drifts, never gate cross-run); TTFT medians no worse
  than control; failed=0.
  RESULT: KILL GATE FIRED (ledger §293, 15a0959): the arm reads "0 prefill reads on the admission
  thread, 0 lane cycles" — the acceptance shape's short reads satisfy windows_ok and dispatch
  through read_windows_pl, never reaching the hook. idle 36.8–48.7 %, C4 0.812×, doorbell delta
  +0.107 ms; integrity held throughout. RATIFIED (Architect): the kill stands as written — the
  engagement zero falsifies the premise that reads block the lane on this shape; a re-arm at
  read_windows_pl would be a new hypothesis under the old gate (gate shopping). The doorbell
  delta and the C4 ratio read as ONE signal: the host restructure's own cost ≈ 0.1 ms per
  doorbell event and ≈ 1/5 of fleet throughput WITH THE MECHANISM INERT — any successor
  milestone must price that overhead first.
- **§294 — M3 continuous supply.** NOT BUILT (§293 kill fired). Original shape: adapt runs DURING windows (epoch-gated publish), no
  in_prompt_read stop, no between-windows tick. GATE: at equal capacity, coverage (route-dump
  res=1 fraction) rises ≥ 3 pp vs §290's 0.6892 and the pool term per window falls; no §288 gates.
- **§295 — M4 one staging queue.** NOT BUILT (§293 kill fired). Original shape: prefill/park/miss-fill/prefetch as clients of StagingService.
  GATE: decode-window rxpci ≥ 18 GB/s mean (from 9.9–12.6, §290 bwagg); prefill read per request
  overlaps ≥ 50 % with in-flight windows.
- **§296 — M5 dynamic M + fleet validation.** NOT BUILT (§293 kill fired). Original shape: GATE: fleet curve ≥ 0.7× linear to 8 streams
  (§0.4 discriminator); the mp-epoch doc's §0 acceptance measured end to end.
- Kill criteria: §293 fails its idle/fleet gate ⇒ off-lane admission does not pay on this engine —
  bank and stop the runtime rewrite. §294 coverage does not move ⇒ continuous supply is a
  non-starter, keep M1 epochs only for §293's safety.
  FIRED + RATIFIED 2026-12-02: §293 failed its gate, the rewrite stops, M1 epochs stay banked
  opt-in. If the windows-read-path wall (the ~700–880 ms fixed admission block per request inside
  read_windows_pl) is to be attacked, it is a NEW pre-registered milestone (§297): instrument the
  block, move it off-lane, gates on idle/fleet/TTFT, plus a host-overhead leg that must show the
  restructure's own cost under the C4 noise band BEFORE any mechanism claim is entertained; the
  kill stands after that milestone's own gate.

## 5. Laws honored

Opt-in until it wins: `--lane-runtime` (or env) selects the new host; default path stays
byte-identical. No ms01 binaries in public commits; engine commits on ms01 feature branches,
referenced by hash in the ledger. Clone law per arm (args = parent + arm knobs; env diff = paths +
knobs). One acceptance tree (sync180). 3090 off-limits. Build every backend a touched file touches
before review. Canonical restore on ms01 is NOT per-arm mandatory (owner ruling 2026-11-30 —
experimental host): restore only when the canonical serve must be up afterwards; arms may leave the
host in experiment state.

## 6. Architect review amendments (approved-with, 2026-11-30, msg_fc05a26d3e9c) — binding

1. **Doorbell servicing deadline (calibrated msg_d045ed222ae2: RELATIVE).** The kept flag protocol
   has a SERVICING contract: the LaneRunner adapter answers a doorbell within the layer's execution
   budget (gpu-section ~1.6 ms/layer), no thread hop on the doorbell path. GATE: adapter delta =
   p99 per-event (flag-set → pool-response) with lane-runtime ON **minus the same-binary knob-OFF
   control**, under **+0.1 ms** — measured with per-event stamps from W2's frozen contract, never
   cross-run. The 0.5 ms absolute is the campaign end-state target (M4/M5 era), re-derived from
   per-event baseline once the stamps exist (§291 per-window proxy p99 0.99 ms understates the true
   tail — do not treat it as baseline). If the per-event baseline shows servicing eating materially
   into the ~1.6 ms gpu-section budget, report as a FINDING: it prices a future optimization, it
   does not gate §292.
2. **M1→M2 dependency is load-bearing.** M2's win partly comes from dropping `in_prompt_read`
   gating (reads beside in-flight windows), which is only safe on epoch generations. Order fixed.
3. **Patch-flip risks policed:** (a) patch target = the exact mapped buffer the captured graph
   reads, never a host-side copy; (b) table double-buffered so generation N+1 patching never
   races a live launch, patch memcpy ordered before graph launch on the same stream; (c) the
   ver_b two-stage split patches BOTH stage copies pre-launch. The zero-hit in-flight-overwrite
   trace assertion fires in EVERY arm, not just parity.
4. **L4 CoW/park rules:** park capture (donor lookup + capture) registers as a live plan for its
   duration (else cow-m2fix anchor-lost class returns under epoch churn); donor `last_plan` = MAX
   over all CoW aliases — restageable only when every user's plans retire; arena detach/trim is
   epoch-gated — freeing VA an in-flight kernel touches is an L1 violation in VMM clothing.
5. **Worker-split amendments:** W2's interface contract FREEZES before W1's M1 merges (M1's
   publish API lands as a header in the skeleton); bench lock has a queue policy — W1 RUNS W3's
   templates (W3 never benches); W1's parity control from `control-pre-0221` per law; W3's arm
   templates encode the M2 gate numbers BEFORE M2 runs.

