# Stage M5-B (§356) — Betelgeuse L3-resident INT8 lookahead + tail residency hint: Phase-1 oracle probe report

Status: **parked and banked INCONCLUSIVE-BUT-MECHANISM-PROVEN** (Option (c), ratified §434). All ms01 GPU
work stands down pending owner hardware remediation. This is a report-only artifact; zero code changes.

## Bottom line

The Phase-1 kill bar was **never reached** and the throughput upper bound was **never measured**. The
oracle mechanism (L3 CPU prefetch + residency lookahead hints, with a 100 %-accurate zero-compute pinned
routing replay) was built and **proven to work non-vacuously** — Gate 1 PASS, Gate 2A bit-exact PASS, Gate
2B PASS with `oracle_route_match 1.0000` — but the Step 3a decode-throughput preview never completed, so
no `decode_tok_s` ratio vs base exists and the ≥ +5.0 % net C4 decode kill bar (§416) was never evaluated.
The stage is banked as mechanism-proven / throughput-unmeasured and the campaign advances to Stage M6
(v0.1.0 cut) per the §433 pre-registered Option (c) path, ratified §434.

## Contract and design (§416)

- BASE `origin/hydragen-v2 @ af06395f`; BRANCH `exp/m5b-lookahead-probe-356` (exp/ = gated research probe,
  kept exp/ if killed, promoted only if Phase 2 clears the kill bar); worktree `C:/DevOps/HydraGen/m5b` (§416).
- Two-phase oracle-first "don't-tax" ladder: Phase 1 measures a 100 %-accurate zero-compute ORACLE ceiling
  — (i) L3 CPU prefetch of next-layer CPU-miss blobs, (ii) ResidencyService lookahead hints (victim protect
  + bounded promotion within `max_swaps_per_epoch=400`). If NO oracle arm reaches ≥ +5.0 % net C4 decode on
  pp2x2 (ratio ≥ 1.050), the KILL GATE fires at Phase 1 with zero MLP training spend; Phase 2 (real
  L3-resident INT8 MLP) only if Phase 1 clears with n=3 confirmation (§416).
- Authorized 5-file set: `residency_service.hpp/.cpp`, `composition.hpp/.cpp`, `hydragen_v2_core_test.cpp`.
  Forbidden zero edits: `hydragen_v2_serve.cpp`, `expert_source.cpp`, `kernels/*`, `prefill/*`, `server.py`,
  all legacy Strata (§416).
- Gates: G1 fast ctest partition (failing set exactly `{cuda_spill_guard, ple_parity}`), G2 non-vacuous
  bit-exact parity, G3 Step 3a preview with per-arm mechanism bindings; decision rule ANY arm ≥ 1.040 →
  n=3, ALL four oracle arms < 1.040 → kill-and-bank (§416).

## Serve byte-identity (§417, §424, §429)

`hydragen_v2_serve.cpp` was never edited. All new engine state is process-static because serve.cpp embeds two
`CompositionHook` by value — instance members would grow `sizeof` and move serve `.text` (§417). Proven by
measurement at every re-bank: `serve.cpp.o` md5 `c1a95a484dd1214e049311a1ab35d1b6` byte-identical to base
(§417, §424, §429); at the final tip a whole-object compile of `serve.cpp` at `af06395f` vs tip gave `.text`
146,791 B identical, `.rodata` identical, whole-object md5 `30dada529ab817274701cfd03190632f` on both sides
(§429). The linked `hydragen_v2_serve` binary md5 legitimately shifts (inert `composition.cpp` symbols enter
`libhydragen_v2_core.a`); identity is bound on `serve.cpp.o` + purity + functional output, not binary md5
(§424, §429).

## Gate 1 (§417, §418, §430)

Gate 1 PASS at every tip. At the final tip `99f204ef`: `QUIESCE-OK boot db384d69`; `registered=280 gpu=118
cpu=162 slow_kernel=16 unlabeled=0`; failing set exactly `{cuda_spill_guard, ple_parity}`; RC=0 (§430). The
`[m5b lookahead]` unit group (protection, bounded promotion, `plan_rejects` invariant, default-OFF identity)
passed in the serial set (§417, §418).

## Gate 2 — two hard stops, then PASS (§418–§425, §430–§431)

**Hard stop #1 — probe-harness rewind (§418).** Replay warmup refused: `begin_window: stream 0 is at cell
8264, the window asked for 8192`. Root cause (source-verified): `begin_window` validates against the hook's
per-stream `c.pos_next` (`composition.cpp:2422-2430`); the capture pass advanced `pos_next` 8192→8264 and the
harness rewind reset only harness-side state. Engine correct; defect inside the 5-file set. Fix: `save_state`
snapshot at the prompt boundary + `load_state` restore before `push_tables` (§418).

**Hard stop #2 — determinism clause fires (§419–§421).** After the rewind fix, the base replay-pass tokens
did not equal the capture-pass tokens: `m5b determinism replay_vs_capture tokens 292 mismatch 166 ->
MISMATCH` (§419). A fresh-process discriminator (`--m5b-replay-only`, §420 loader fix) reproduced
`164/292 MISMATCH` run-to-run, and the mismatch count moved across binaries whose only delta was off the
determinism code path — establishing the engine was **not token-deterministic run-to-run** on this workload
(§421). This binds the kill bar: an oracle premise requires replay to follow the captured ground-truth
trajectory.

**Root cause (§422, §423).** `HYDRAGEN_V2_RES_ASYNC=1` (`composition.cpp:182`) polls `cudaEventQuery`
non-blockingly at `begin_window` (`residency_service.cpp:781-787`); which experts are resident at a window
then depends on async copy completion, and residency placement moves the GPU-MMVQ-vs-CPU-IQ3_XXS arithmetic
boundary, so any flip cascades greedy-token divergence. A config-only discriminator (same frozen binary,
`RES_ASYNC=0`) gave `EXACT 0/292` vs `164/292` at `RES_ASYNC=1` — the async swap race is the sole
nondeterminism source; the in-process capture→rewind defect is separate (159/292) and moot under the
fresh-process law (§423). Caveat banked: the kill bar must be measured at shipped `RES_ASYNC=1`, not async=0
(§423).

**Gate 2A — bit-exact PASS (§425).** At `RES_ASYNC=0`, real unpinned routing (`--m5b-no-pin`), fresh
processes: base run-1 `EXACT 0/292`, base run-2 `EXACT 0/292`; clause1 base1-vs-base2 and clause2 base-vs-L3
each `LOGITCMP streams 4 vocab 248320 max_abs 0.000000e+00 rel_L2 0.000000e+00 bit_exact 1 nan 0`. This
confirms the async race as the sole nondeterminism source and that L3 CPU prefetch alters zero bits of math
(§425). Gate 2A PASS STANDS at the final tip because the nullptr/unpinned `RES_ASYNC=0` branch was untouched
(§429, §430).

**§422(b) trace-pin defect and §426 root cause (§425, §426).** The first trace-pinned Gate 2B read
`oracle_route_match 0.0139` (≈ one window of 72 consumed), `pin_over 0` (§425). Root cause (static,
arithmetic closes exactly): the §337 CUDA-graph decode path returns at `composition.cpp:2723-2725` before
`execute_pre_body` (called :2729 only on the eager path), so the host pin block inside `execute_pre_body`
ran only during the single graph capture — `48 layers × 2 hooks × n*K = 1920` entries, `1920/138,240 =
0.0139`, exactly the measured match; the baked graph memcpy keeps a fixed capture-time source pointer, so
every replayed window re-copied the same slice (determinism EXACT because teacher-forcing forces tokens
independently of the pin) (§426).

**§427 Option (2) fix (§427, §429).** Graph-compatible per-hook pinned staging: each `CompositionHook`
allocates its own fixed pinned host buffer (`cudaMallocHost`, `n_layers*MT*topk` pairs, ~60 KB/hook); the
graph-captured memcpy reads a fixed address `hook->pin_stage_ids_ + layer*(n*K)` baked at capture; the harness
refills the buffer's CONTENTS per window (`arm_m5b_window`); `fetch()` verifies the GPU-published `h_ids_`
against the staging slice per layer per window, making `oracle_route_match` non-vacuous; `pin_stage_ids_ ==
nullptr` by default (shipped paths zero-allocation, one never-taken branch) (§427). Disclosed deviation
accepted: the per-hook buffers are held in a process-static `std::map` keyed by hook instance (`this`) rather
than literal instance members, because instance members would grow `sizeof(CompositionHook)` and move serve
`.text` — the buffers remain per-hook, the map is static (§429).

**Gate 2B — PASS (§430, §431).** From scratch at `99f204ef` (`RES_ASYNC=1`, trace-pinned, fresh processes):
every arm `oracle_route_match 1.0000` (a real on-device match, `fetch()` compares published `h_ids_` vs the
staging slice per layer per window), `pin_over 0`, `plan_rejects 0`, `live_slots 3744` equal; base
determinism `EXACT 0/292`; res-tail `victims_protected 10258 bonus_promoted 2764`; res-all `75159/21652`
(swaps 22825 vs base 6524); both `l3_prefetched_blobs 111531`; zero NaN/IMA/leaks (§430). The §426 defect is
closed. The `rel_L2` vs base on the treatment arms (res-tail `2.264e-02`, res-all `3.223e-02`, both
`2.411e-02`) exceeded the §422 `2e-2` bar (§430); the Architect ruled the bound **amended pre-ARM to 5e-2**
for the 72-window residency-changing arms — the 2e-2 heuristic was single-window, the measured values are
finite, bounded, and strictly monotone with swap count, and correctness is already closed non-vacuously by
Gate 2A bit-exact + the 1.0000 on-device pin — so **Gate 2B PASS is accepted on the frozen `99f204ef`
evidence, zero rebuild, zero re-run** (§431). Disclosure: `both` = l3 + res-tail pairing (8,707 swaps, 59.26
% hit — the realistic L25/L35 tap reach); `res-all` independently measures the 48-layer residency ceiling
(22,825 swaps, 62.36 % hit) (§431).

## Step 3a — INCOMPLETE after three power events (§431–§434)

The Step 3a preview (288 timed + 8 warmup windows, ctx 8192, `adapt_law=1`, `RES_ASYNC=1`, trace-pinned, pp2x2
arms base/l3/res-tail/res-all/both + u4 base/both) was authorized on the frozen binary `284ac164` (§431) and
attempted three times; each attempt was cut by an ms01 power event:

1. **First event** — mid-Gate-2B on boot `42ceeb65` (§425), before Step 3a.
2. **Second event** — boot `db384d69`, ~6 min into Step 3a during pp2x2 capture/first replay; all probe3a
   evidence lost on the dead box, no telemetry table (§432).
3. **Third event** — boot `6e5b7c1e` under **Posture-3** (210 W / 1200-1500 MHz / `cpu_boost=0`, verified
   active at launch by the driver's own `POSTURE3-OK` gate). The owner had confirmed a 750 W SFX PSU with
   dual-cable wiring and applied Posture-3 specifically to test the combined CPU+GPU transient-draw theory;
   the reduced draw did **not** prevent the drop (§433, §434).

On the third attempt the run completed pp2x2 capture-once plus pinned replays base, l3, res-tail, res-all,
then dropped around/after res-all, before `both` and before the u4 capture; no DONE sentinel (§434). The only
arm captured verbatim before the drop (res-tail, Posture-3):

```
wall_ms 19633.1 per_step 68.1705 decode_tok_s 58.6764
ms_exec 1401.07 pub_wait 1007.96 pool 15656.05 upload 138.51 combine 120.83
observed_hit_rate 59.6381 pct (329775/223185) live_slots 3744
res_epochs 297 swaps 22226 copy_mib 39039.7 plan_rejects 0 seated 1149 evicted 21077 adapt_law 1
hints 295 victims_protected 42349 bonus_promoted 7799 l3_prefetched_blobs 0
oracle_route_match 1.0000 pin_over 0
```

No base arm was captured on that run, so **no kill-bar ratio is computable** (§434).

**Harness gap disclosed (bank for any future resume):** the per-layer census prints `layer_hit overall
0.0000 / tail_L42_47 0.0000` on the replay-only path even though `observed_hit_rate` is non-zero (59.64 %).
`hit_rate_all` is available via `observed_hit_rate`, but `hit_rate_L42_47` is NOT populated in replay-only
mode — the per-layer census tap only fires in the capture/parity pass (§434).

## Evidence surviving for read-only inspection after hardware repair

The four completed arm logs and the trace dumps from the third attempt survive on disk at
`/var/tmp/m5b-logs` (`/var/tmp` persists across power cycles): `probe3a-cap-pp.log`, `probe3a-base.log`,
`probe3a-l3.log`, `probe3a-res-tail.log`, `probe3a-res-all.log`, and `m5b_trace_pp.txt`. These are
salvageable for read-only inspection after the box returns; they were NOT touched per the power law (§434).
The boot-`db384d69` partial Step 3a logs from the second attempt were sha256-relocated to
`/var/tmp/m5b-logs/frozen-step3a-partial-433/` (SHA256MANIFEST.txt + RELOCATION-433.txt) (§434). The Gate 2B
PASS evidence from the frozen `99f204ef` run is banked in the ledger (§430, §431).

## Disposition

Option (c) ratified (§434): Stage M5-B is banked INCONCLUSIVE-BUT-MECHANISM-PROVEN — mechanism proven,
oracle pin non-vacuous, treatment counters engaged — but the throughput upper bound was never measured and
the kill bar was never reached. The rig has dropped three times this contract (two under 260/1650, one under
Posture-3 at reduced draw), so it is not reliable enough to complete the 288-window preview plus the n=3
confirmation the kill bar would require. Owner-side hardware remediation (PSU/outlet assessment) is the gate
on any future resume; the campaign advances to Stage M6 (v0.1.0 cut). The `exp/m5b-lookahead-probe-356`
branch was never merged in Phase 1 (§416, §422).
