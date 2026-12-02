# v0.0.4 — the clean-host pipeline: the new runtime owns the main loop

Status: direction set by owner ruling 2026-11-30 after §293: "step back and re-engineer the
pipeline so it's able to true concurrency — the bolt-on approach is not the way to get there."
This doc supersedes the bolt-on milestone chain (§293 M2 → §296 M5 as grafted milestones).
It is not a new hypothesis: every measured finding from §290–§293 carries in as a constraint.

## 1. What the bolt-on experiment actually taught

- `m2-293` (f2137153) = 1,119 lines of new runtime (`lane_runtime.hpp/.cpp`) **plus 331 lines
  grafted into generate.cpp**. The graft could only hook the sites the legacy loop exposed
  (`read_part`/`run_conc`); the acceptance shape's short reads dispatch through
  `read_windows_pl` and never passed one. Engagement zero.
- A graft inherits the host it grafts onto: every read path, every dispatch decision, the
  between-window phase order. The 32–49 % lane idle lives in the phase-serialized loop's
  structure — a wrapper cannot remove structure it must preserve.
- The graft's own price (C4 0.812x, doorbell delta +0.107 ms, mechanism inert) prices the
  WRAP, not the clean host. The clean host's overhead is unmeasured and is gate H1 below.
- What IS banked and reused: the epoch cache (epoch-292 `73064891`), the ratified M1-class
  safety legs, the frozen runtime types and the doorbell-servicing contract (W2), the
  telemetry + arm templates (W3), and the §290 localization: the wall is the request path
  (prefill read 1217–1423 ms + admission block 358–944 ms) and the between-window gaps.

## 2. Design principles (what "clean host" means)

1. **Control inversion.** `main()` of the serve path IS the Scheduler; the LaneRunner owns the
   decode loop; the legacy generate.cpp chain is never on the execution path when
   `--lane-runtime` is on. There are no hooks — components OWN their sites. The hook-miss
   failure class cannot exist in a host that is the path.
2. **Single writers.** ResidencyService is the only writer of the expert cache (epoch rules,
   M1-proven). StagingService owns every copy-engine transfer. AdmissionService owns the
   request lifecycle. Scheduler owns budgets and lane count M. LaneRunner owns window launch
   and the doorbell service. State crosses only through the frozen queue types.
3. **The lane never blocks on anything.** `Queue::try_pop` is its only wait. No supply,
   admission, or I/O call is ever on the lane thread. Idle is a Scheduler-visible demand
   signal, not a code path.
4. **The graph contract is served, not redesigned.** flagA/flagB/flag_ doorbells, stamped
   waits, mapped-buffer inputs, shape-keyed graph cache — kept byte-identical; the adapter
   adds under +0.1 ms p99 (relative gate, same-binary control).

## 3. Components (types already frozen in lane_runtime.hpp @ m2-293)

- `Epoch`, `Generation`, `ResidencyPatch`, `SlotReclaim` (last_plan MAX over CoW aliases,
  pins as live plans), `Queue<T>`, `ReadyWindow`, `WindowCompletion`, `WindowLaunch`,
  `ResidencyService` (publish returns pair count + fallback decision; patch_budget_pairs;
  in_flight_depth per call site) — REUSE as-is; they survived §292 conformance and the §293
  integrity legs (0 asserts/refusals/errors, probes byte-identical).
- `LaneRunner` — owns M `Verifier`s (capture/replay library kept), replays continuously from
  the ready-queue, serves doorbells with the pool callback as a thin adapter.
- `AdmissionService` — the request state machine: Arrived → Reading (chunked prefill as a
  StagingService client) → Lending/Relayout → Ready (published to the queue) → Running →
  Completing (emit, KV commit, park/save as staging clients).
- `StagingService` — one copy-engine queue; classes miss-fill > prefill-read > prefetch >
  park, under the fund floor; transfer journal + per-window stamps (W3) so overlap is
  measurable from day one.
- `Scheduler` — budgets, the M governor (last), and the idle-signal policy.

## 4. Build sequence (each step is a working host, not a graft)

- **H0 host-swap spike.** New host runs the fleet end-to-end with services at
  legacy-equivalent behavior (admission serialized, supply adapt-paced). Proves the inversion
  works before any concurrency claim.
- **H1 gate (host parity):** ratified safety legs + C4 within the noise band vs same-day
  same-binary control + doorbell delta under +0.1 ms. This prices the CLEAN host's overhead —
  the number the graft could not give us. H1 fail ⇒ fix the host before any service work.
- **H2 real admission:** the lifecycle above replaces the request path. Gate: lane idle
  < 20 % (from 32–49), TTFT no worse, fleet gain vs same-day control.
- **H3 continuous supply:** epoch-gated publish during windows (M1 machinery), no adapt stop
  during reads. Gate: coverage +3 pp at equal capacity.
- **H4 staging queue:** every transfer a client. Gate: decode-window rxpci ≥ 18 GB/s,
  prefill overlap ≥ 50 %.
- **H5 dynamic M + acceptance:** fleet curve ≥ 0.7× linear to 8 streams — the §288/289
  discriminator, the campaign's reason for existing.

## 5. Laws

Opt-in `--lane-runtime` until H5 wins; legacy path stays buildable as parity control
(`control-pre-0221`). No ms01 binaries in public commits. Same-day same-binary comparators
only. 3090 off-limits. Acceptance tree sync180 unless a gate re-prices it. Kill gates stay
pre-registered per step — but each step now tests a component of ONE host, not a graft
generation.
