# §343 M4-2 — DFlash2 drafter in hydragen_v2 (branch `feat/dflash2-drafter-m4b`)

Packet date: 2026-12-10 (UTC). Worker: orca_session_id:2f0b88ce-04cb-4810-89d3-5e70ac008865, task_eafc0abd3fd1.

## VERDICT

**GATES 1–3: PASS. GATE 4: FAIL (5 binding clauses). HARD STOP — no merge, no further board spend.**

Gates 1–3 were scored on the final binaries and the engine tree was NOT touched after
gate 3 (every later fix was the Linux RTX 3080 Ti 12 GB test host harness-side), so gates 1–3 stand against the exact
gate-4 binaries:

| binary | md5 |
|---|---|
| `/var/tmp/hydragen-m4b/build-m4b/hydragen_v2_serve` | `82febcd8abfcbc291c142dfc6d1c8a1a` |
| `/var/tmp/hydragen-m4b/build-m4b/hydragen_v2_core_test` | `b48099a9ac4fad4770d40c0b00ae64ac` |
| `/var/tmp/hydragen-m4bctl/build-m4bctl/hydragen_v2_serve` (ctl `fd6bded3`) | `a2fd2b76b0ff4c6a86b4c2f76e33d115` |

Branch tip at packet time: `16d44f75ec30b30a41cf9506662df31969179379`
(commit chain from `fd6bded3`: `0d3cfb85` drafter + `_hg_extra` → `f4517520` serve/bulk/core_test
integration → `a979e547` build fixes → `e23f9f01` ring census → `c1333124` probe verify fix →
`a18c2bb5` d2-NaN clause → `b912cb0e` feed-rule note + invalidate clears transcript →
`feccb631` fresh stream ids per probe phase → `6b890d98` spec-run row law in serve + probe →
`16d44f75` probe tail cap).

## GATE 1 — build + unit + ctest + clean-sheet symbols: PASS

Logs: `/var/tmp/m4b-logs/configure.log`, `build.log`, `build-full.log`, `ctest.log`,
`unit-cand.log`, `full-status.txt` (`FULL-DONE-RC=8`).

* `ctest -j 1` (full build first): `99% tests passed, 2 tests failed out of 339`; failing set
  EXACTLY `142 - ple_parity (Failed)` and `338 - cuda_spill_guard (Failed)`. PASS.
* `hydragen_v2_core_test --unit` rc=0, sections `[vram_pool release_free]` and
  `[dflash2_drafter]` present, `== unit: PASS (0 failures) ==`. PASS.
* `nm -C` clean-sheet check on `hydragen_v2_serve` and `libhydragen_v2_core.a`: 0 forbidden
  symbols (no `strata::core::Dflash2*`, no generate/verify/mtp engine objects), 0 forbidden
  archive members, 43 `hydragen::Dflash2Drafter` symbols defined. PASS.

Build recipe (the Linux RTX 3080 Ti 12 GB test host): `-G Ninja -S engine -B build-m4b -DCMAKE_BUILD_TYPE=Release
-DCMAKE_CUDA_ARCHITECTURES=86-real -DSTRATA_GEOMETRY=flash_next -DSTRATA_ENABLE_CUDA=ON
-DSTRATA_BUILD_TESTS=ON -DSTRATA_WINDOW_MAX_T=16 -DSTRATA_PLE_FIXTURE_DIR=...
-DHYDRAGEN_V2_KERNELS=ON` (the KERNELS option is required — `strata_kernels` reaches
`hydragen_v2_core` only through `hydragen_v2.cmake:59-62`).

## GATE 2 — SPEC-OFF parity vs `fd6bded3`: PASS (run twice)

Harness `/var/tmp/m4b-logs/m4b_parity.py`, posture `SKIP_PROMPT_LOGITS=0 BULK_TAIL=0 RES_ASYNC=0`,
arms `m_{ctl,cand}_{pin,up,full}`, 4×8192-token `GEN 32 temperature=0.0 ignore_eos=1`.
Logs `/var/tmp/m4b-logs/parity-run.log`, `parity-run2.log`, `parity-status.txt`
(`PARITY-DONE-RC=0`), JSON `logs/parity-m4b.json`.

* pinned family (`STRATA_ROUTE_PRIOR=0.8`): ctl and cand sha256_T
  `8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d` — byte-identical to each
  other AND to the banked §342 hash. PASS.
* unset family: both `5994c3dc0af604fc…` — byte-identical and banked. PASS.
* 0 NaN, `n_T 128`, `prompts_done 4`, `errored []` on all six arms. PASS.
* shipped-posture SPEC-OFF census on the candidate: `v2 serve draft: mode off vram_mib 0 …`,
  `tap_bytes=0 spec_snap_bytes=0 spec_windows=0`. PASS.

Run 1 scored on serve `260cac30…` (tip `b912cb0e`); after the spec-row-law commit the run was
repeated on serve `82febcd8…` (final binary) with the same verdict.

Observation (reported, not compared by the harness): the `full` family hashes are not stable
run-to-run even for the same ctl binary (`33d6c867…` run 1 vs `79982b6b…` run 2; cand
`075e7850…`). The parity verdict compares only the `pin`/`up` families, as designed; the `full`
posture is not byte-deterministic on this rig and was not investigated.

## GATE 3 — standalone drafter + lossless real-draft probes: PASS

Probe `hydragen_v2_core_test --dflash2-probe` (core_test `b48099a9…`). Inputs: pack
`qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack` (339,694,592 B), prompt
`/var/tmp/m4b-logs/prompts/p_c3a.txt`, `--spec-k 5 --dflash2-gen 64`.
Logs `/var/tmp/m4b-logs/g3-fp32.log` (`G3FP32-RC=0`), `g3-bf16.log` (`G3BF16-RC=0`),
`g3-dvocab.log` (`G3DV-RC=1`, comparison row).

fp32 posture — BINDING clauses: d1 vram 415 MiB ≤ 480; graphs 752 wait_nodes 0; 2.65 ms/round
≤ 3.5; mean_acc(temp0) 2.71 ≥ 2.0; d2 64/64 bit-identical temp0 AND temp0.2 (seed 1592594996);
d2 worst rel_L2 0.000e+00 < 1e-5; d2 0 NaN; draft launches 0 failures; 0 leaks
(11885→11835 MiB, 50 MiB lost ≤ 64 slack). d3 rows printed as `reported` (non-binding in fp32).

bf16 posture — BINDING clauses: d1 all PASS (415 / 752+0 / 2.64 ms/r / mean_acc 2.57);
d3 0 NaN; d3 pos_next/pos_out exact; d3 worst state norm ratio 1.0627 ≤ 1.25;
d3 mean_acc(temp0.2) 2.42 ≥ 2.0; 0 leaks. d2 rows `reported` (bf16 is not bit-exact by design).

Interpretation recorded: the d1 VRAM clause is scored on the NATIVE head (415 MiB, PASS). The
`--draft-vocab` run is the pre-registered comparison row: 590 MiB, 1.72 ms/round, mean_acc 2.57 —
the vocab-subset head costs +175 MiB over the native head and its own d1-VRAM line prints FAIL;
the gate's binding d1 clause is the native-head row.

## GATE 4 — board: FAIL

Harness: `/var/tmp/m4b-logs/m4b_board.sh` (run 1: ctloff, candoff, draft, c4only, conf35, conf0 —
`board.log`) and `m4b_board2.sh` (re-run of the four draft-family arms after the wrapper fix —
`board2.log`); runner `m4b_run.sh` (opt328 lineage), config generator `m4b_mkcfg.py`, clause
parser `m4b_clauses.py`. Posture: `RESIDENCY_EPOCH=32 RESIDENCY_SWAPS=400 SKIP_LEG_A=1`,
`ROUTE_PRIOR_ARM=0.8 STRATA_ROUTE_PRIOR=0.8 HYDRAGEN_V2_RES_VERIFY=2
HYDRAGEN_V2_RES_VERIFY_STRIDE=32`, waves 1,4 (sweep arms wave 1), fixed-512 pair law.
Arm B args exactly as pre-registered: `--draft dflash2 --draft-model <selq4 pack> --spec 6
--draft-conf 0.8` (verified present in the `engine started:` line).

### Binding FAILs (5)

| clause | arm | measured | bar |
|---|---|---|---|
| C1 dec >= 75.0 tok/s | g343-draft | **66.3** | 75.0 |
| C4 wall <= 125.0 s | g343-draft | **127.2** | 125.0 |
| C4 wall <= 122.0 s | g343-c4only | **125.9** | 122.0 |
| C4 fleet >= 66.5 | g343-c4only | **65.1** | 66.5 |
| C4 fallback: spec_windows == 0 on C4 | g343-c4only | **8** | 0 |

### Arm A (candidate SPEC-OFF, g343-candoff): all clauses PASS

PRIME 2014.2, C4 wall 121.1, fleet 67.7, canary 5/5, fills 1.00, verify mismatch 0 (243 checked),
draft vram_mib 0, tap_bytes 0, spec_snap_bytes 0, spec_windows 0, oom 0, #2065 0, leaks 0, 0 NaN.
The `fd6bded3` ctl yardstick (g343-ctloff, reported not scored): PRIME 2015.6, C4 wall 129.7,
fleet 63.2 — the candidate is inside the §342 envelope with the drafter code linked but off.

### Arm B (g343-draft, DFlash2 ON)

C1: `WAVE C=1 wall=37.8s dec=66.3 perstream=66.6 itl=0.0/52.9 fill=1.00 errs=0`
(vs candoff dec=52.3 — drafting engaged and gained +26.8%).
C4: `wall=127.2 fleet=64.4 dec=57.7` (vs candoff 121.1/67.7 — the drafter costs C4 ~5% wall).
PRIME 1986.5 (≥1920 PASS but ~28 tok/s below SPEC-OFF — the 415 MiB drafter shrinks the pool).
mean_acc 2.90 ≥ 1.8 PASS; spec_windows 615 > 0 PASS; draft vram 415 ≤ 480 PASS;
live_slots_min 3024 ≥ 3000 PASS; canary 5/5, cross_leaks 0, verify mismatch 0 (182),
wait_nodes 0, oom 0, #2065 0, leaks 0, 0 NaN — all PASS.

Close census (verbatim):
```
v2 serve draft: mode dflash2 vram_mib 415 head native rounds 615 proposed 1359 accepted 1784 mean_acc 2.90 draft_ms 2320.5 (3.77 ms/r) ctx_ms 282.4 spec_windows 615 spec_rollbacks 139
v2 serve draft2: turn_adopts 0 turn_resets 8 ring_invalidations 8 ctx_rows 8724 graphs 752 wait_nodes 0
v2 serve spec: taps=1 tap_bytes=819200 spec_windows=615 spec_rows=1974 spec_commits=476 spec_rollbacks=139 spec_replay_rows=3302 tap_launches=14960 spec_snap_bytes=0
v2 serve census: windows 2992 rows 11140 mean 41.51 ms/window requests 23 refused 0 spin_wait_nodes 0 split_violations 0 leaks 0
```

### C4 fallback (g343-c4only, waves 4 only)

`spec_windows 8` — the clause demands 0. Mechanism: the C4 wave's ramp-up/ramp-down leaves
single-slot pure-decode windows at the edges of the wave, and the engage rule (n_act==1 &&
pure_decode) legitimately fires there. The clause as written counts those 8 windows as a
fallback violation. Either the engage rule must additionally require that the slot has never
shared a window (a true C1 rig), or the clause must be re-read as "no drafting while any
window carries >1 stream". This is a ruling question for the Architect, not a code bug I
should have pre-empted.

### Ring continuity (report clause — the headline diagnostic)

`turn_adopts 0 turn_resets 8 ring_invalidations 8` on Arm B (and 0/4/4 on c4only): **no
multi-turn turn ever adopted the K/V ring; every turn rebuilt it.** The counts show every
reset followed an `invalidate_ring()` (invalidations == resets). The engage block calls
`invalidate_ring()` on the first window that is not a single-slot pure-decode window — which
includes the next turn's own single-slot PROMPT window. So the ring is destroyed by the very
prefill that should feed it, before the turn's first draft. The adopt path (LCP ≥ adopt_pos →
keep epoch) is therefore never reached on the board. This is the prime suspect for both the
C1 shortfall (each turn re-feeds the whole context: ctx_rows 8724 vs a ~2.4K-token
conversation set) and part of the C4 regression.

### Non-binding conf sweep (C1-only, for M4-3 calibration)

| conf | C1 dec | rounds | proposed | accepted | mean_acc | ms/round | rollbacks |
|---|---|---|---|---|---|---|---|
| 0.8 (Arm B) | **66.3** | 615 | 1359 | 1784 | 2.90 | 3.77 | 139 |
| 0.35 | 59.7 | 715 | 2131 | 1990 | 2.78 | 2.82 | 437 |
| 0.0 | 49.1 | 697 | 3371 | 2039 | 2.93 | 2.64 | 562 |

Monotone: higher conf = fewer, better drafts = less wasted verify work. conf 0.0 accepts the
most tokens per round but pays 3371 proposals and 562 rollbacks. If the ring-adopt fix lands,
re-sweep from 0.8 upward (0.9/1.0 candidates) — the direction of the curve at 0.8 is not yet
bracketed.

## Harness telemetry (the Linux RTX 3080 Ti 12 GB test host-side only; no engine change after gate 3)

1. The serve wrapper (`~/hydragen-experimental/strata/serve/server.py` +
   `strata_control/drafting.py`) owns a drafting policy for the old engine and REWRITES engine
   draft flags at every start; because the v2 core carries no `--draft-fallback` marker, its
   `engine_form()` decided "no DFlash2 at all" and stripped the arm's flags (first board run:
   draft arm booted `mode off`). Fix: the config carries `split_engine_note`, the wrapper's
   documented pass-through ("its flags are its own, nothing is added or taken out"), and mkcfg
   pins what the wrapper otherwise adds (`--batch 4 --kv-resident 20480`) so the posture stays
   identical. The pair law (`clone_law`) was extended with the named additions.
2. `m4b_run.sh`'s inherited posture gate rejected any `--draft` on the command line
   ("wrapper added --draft"); it now applies only to arms without `DRAFT_ARGS`.
3. The v2 core speaks its protocol on stdin/stdout (`--port is not implemented by the v2
   core`); the board's HTTP :8181 comes from the wrapper. A pre-board stdin/stdout smoke
   (`m4b_smoke2.sh`, `smoke.log`) proved the draft path end-to-end before the board was spent:
   48/48 tokens, `DONE … 19 25` (19 drafts accepted / 25 offered), rounds 15, mean_acc 2.27,
   spec_windows 15, ctx_rows 313.
4. Run-1 board verdict (draft arms booted drafter-off due to (1)) is kept in
   `/var/tmp/m4b-logs/board.log`; the scored run is `board2.log`. ctloff/candoff rows from run
   1 are reused (same binaries, same configs, byte-identical args).

## What M4-2 proved, what it did not

Proved: the clean-sheet drafter loads (415 MiB, 0 wait nodes, 2.6–3.8 ms/round), drafts engage
only where intended on C1, verify is lossless (gate 2 byte-identity, gate 3 d2/d3, board
verify-mismatch 0, canary 5/5, 0 NaN/leaks/#2065/OOM), SPEC-OFF cost is zero, and the C1 gain
is real (+26.8% dec) — but 66.3 < 75.0. Not proved: multi-turn ring continuity on the board
(adopts 0 — the invalidation rule destroys the ring before any adopt), and the C4 clauses
(drafter VRAM costs ~5% C4 wall; ramp-window drafting violates the fallback clause).

## Recommended M4-2b scope (for Architect ruling, not started here)

1. Engage/invalidate rule: never `invalidate_ring()` on a single-slot window (prompt or
   decode); invalidate only when a window carries >1 active stream. Add a per-slot guard so
   C4-ramp solo windows do not draft (satisfies the fallback clause as written).
2. Re-measure C1 with adopts firing; then re-sweep conf (0.8→1.0).
3. C4 clauses: decide whether the 415 MiB drafter VRAM must be carved from the expert tier
   (live_slots floor 3000 was met at 3024 — thin) or whether C4 arms run with the drafter
   loaded but disengaged (current C4 behavior already drafts only at ramp).

## Telemetry index (the Linux RTX 3080 Ti 12 GB test host `/var/tmp/m4b-logs/`)

`configure.log build.log build-full.log build-ctl.log unit-cand*.log ctest.log full-status.txt
md5s.txt parity-run.log parity-run2.log parity-status.txt logs/parity-m4b.json g3-fp32.log
g3-bf16.log g3-dvocab.log g3fp32-status.txt g3bf16-status.txt g3dvocab-status.txt smoke.log
smoke-serve.out smoke-serve.err board.log (run 1) board2.log (scored) m4b_board.sh
m4b_board2.sh m4b_run.sh m4b_mkcfg.py m4b_clauses.py m4b_parity.py m4b_smoke2.sh`.
Engine logs: `/var/tmp/opt328/logs/strata-g343-{ctloff,candoff,draft,c4only,conf35,conf0}-fix.log`;
bench scoreboards `/var/tmp/opt328/g343-*-agfix.out`.


---

# M4-2b — Architect adjudication fold, gate re-run, gate 4 verdict

Adjudication (msg_59e2857f8506) folded as commit `86b2dfe01952de583333df9238404f2bc5a0a724`
(branch `feat/dflash2-drafter-m4b`, pushed, `git ls-remote` confirmed). Chain:
`16800302` (M4-2 packet) → `480009f9` (ring/engage fixes) → `86b2dfe0` (Fix A + Fix B +
conc_max engage). Two source files touched: `engine/src/hydragen/composition.cpp` (one line
plus comment) and `engine/src/hydragen/hydragen_v2_serve.cpp` (overlap draft, engage rule,
census), plus the Linux RTX 3080 Ti 12 GB test host harness (`m4b_clauses.py`, `m4b_board.sh`) carrying the re-anchored
bars before any arm scored against them.

## What was folded

- **Fix A** (`composition.cpp:2633`): `const bool invariant_pool = (win_spec_ && !cfg_.gdn_bf16) || cfg_.spec_invariant_pool;` — WindowInvariant now applies to spec windows only in fp32 (Mode A) serving; bf16 serving keeps the Default pool path with multi-token AVX2 expert weight sharing (`native_gu_mt_min=2`; CPU pool 5.66→27.85 ms from T=1 to T=6 = 4.9x when forced).
- **Fix B** (serve): the next round's `draft_launch(hook.tap_row(0), n_keep, pos0, emitted.back())` is kicked on the drafter's own stream `cs_` inside `run_spec_window` right after verify, before `commit_speculative` + `cudaStreamSynchronize` + stdout flush; `draft_finish()` collects at the next engage. Every path that can rewrite the tap buffer (non-draft window, `end_slot`) drains an in-flight round first. Census counts `launches` separately from `spec_windows`.
- **Point 2 engage**: `n_act == 1 && pure_decode && r.conc_max <= 1` (per-request; the secondary `wave_conc` tracker was deleted, so no engine-wide state can suppress a later C1 request after a C4 wave). Tripwire clause `multi_slot_spec_windows` added.
- **Point 3 bars encoded before scoring**: Arm B C4 wall ≤ 128.0, `multi_slot_spec_windows == 0` binding; `g343-c4only` demoted to `binding=False` (its SPEC-OFF bars were physically inconsistent — the arm carries the 415 MiB drafter); sweep arms re-cut to conf {0.5, 0.65, 0.9, 0.95} alongside the standing 0.8 arm.
- **Point 4**: drafter stays resident before `open_expert_tier`; `live_slots_min >= 3000` kept binding.

## Gated binaries (this run)

cand serve `cc8d905a7414e5f77e608f244e0e8e7e`, cand core_test `df080876a0f16529f0ea8a75448dcda4` (`/var/tmp/m4b-logs/md5s-m4b3.txt`); ctl serve `a2fd2b76b0ff4c6a86b4c2f76e33d115` (unchanged, `fd6bded3`).

## Gates 1–3 (re-run on `86b2dfe0`, all PASS)

- **Gate 1**: `UNIT-RC=0`; `[vram_pool release_free]` + `[dflash2_drafter]` units green; clean-sheet audit `FORBIDDEN-SERVE=0 FORBIDDEN-LIB=0 MEMBERS=0 DF2-SYMBOLS=43`.
- **Gate 2** (`parity-run4.log`, `PARITY-DONE-RC=0`): pin family `sha256_T=8c14097c925655ef n_T=128 nan=0` byte-identical ctl==cand and matching banked; up family `5994c3dc0af604fc` byte-identical; cand SPEC-OFF census all zeros (`taps 0 tap_bytes 0 spec_windows 0 spec_snap_bytes 0`), `draft: mode off`. `VERDICT: PASS`.
- **Gate 3 fp32** (`g3-fp32-m4b3.log`, `G3FP32-RC=0`): `t0: gen 64/64 match 64 | t0.2: gen 64/64 match 64`; d1/d2 all PASS BINDING — `vram 415 ≤ 480`, 0 spin nodes, `2.65 ms/round ≤ 3.5`, `mean_acc(temp0) 2.71 ≥ 2.0`, 64/64 bit-identical at both temperatures, `worst rel_L2 0.000e+00` (Fix A keeps fp32 parity exact), NaN 0, leaks slack 64. `DFLASH2 PROBE PASS (g_failures 0)`.
- **Gate 3 bf16** (`g3-bf16-m4b3.log`, `G3BF16-RC=0`): d3 all PASS BINDING — NaN 0, `pos_next exact yes, pos_out exact yes`, `worst state norm ratio 1.0627 ≤ 1.25`, `mean_acc(temp0.2) 2.42 ≥ 2.0`; d2 rows report-only as pre-registered (`0/64`, `rel_L2 1.222e+00`).

## Gate 4 — board run 4 (7 arms, 08:44:07Z–09:07Z, `board-m4b3.log`, `BOARD-RC=0`, `CLAUSES-RC=1`)

Wave rows (bench scoreboards `/var/tmp/opt328/g343-*-agfix.out`):

| arm | PRIME | C1 wall/dec | C4 wall/fleet | canary |
|---|---|---|---|---|
| g343-candoff (Arm A) | 2013.4 | 46.6 s / 51.4 | 119.6 s / 68.5 | 5/5 |
| g343-draft (Arm B, conf 0.8) | 1991.5 | 39.4 s / **63.1** | 127.6 s / 64.2 | 5/5 |
| g343-c4only (diagnostic) | 1992.8 | — | 122.0 s / 67.2 | 4/4 |
| g343-conf50 | 1992.3 | 37.2 s / 67.8 | — | 1/1 |
| g343-conf65 | 1992.3 | 37.3 s / 67.4 | — | 1/1 |
| g343-conf90 | 1991.3 | 38.6 s / 64.6 | — | 1/1 |
| g343-conf95 | 1990.9 | 39.8 s / 62.7 | — | 1/1 |

Clause verdict: **one binding FAIL — `g343-draft C1 dec >= 75.0 → 63.1`.** Every other binding clause PASSes, including Arm A verbatim bars (PRIME 2013.4 ≥ 2000, C4 119.6 ≤ 122.0, fleet 68.5 ≥ 66.5, fills 1.00, canary 5/5, verify_mismatch 0 checked 248, spec_windows 0), Arm B PRIME 1991.5 ≥ 1920, C4 wall 127.6 ≤ 128.0, `live_slots_min 3023 ≥ 3000`, draft vram 415 ≤ 480, `mean_acc 2.72 ≥ 1.8`, wait_nodes 0, `spec_windows 622 > 0`, `multi_slot_spec_windows == 0`, verify_mismatch 0 (checked 187), oom/warn_2065/leaks/NaN 0. `g343-c4only` scored diagnostic-only (`binding=False`); its `spec_windows 2` are solo-ramp tokens, legitimate under Point 2, and Arm B `multi_slot_spec_windows == 0` confirms the engage rule on C4.

## Per-turn C1 decode (tok/s, from `/var/tmp/opt328/traces-g343-*-fix.jsonl`, 512 tok/turn)

| arm | T1 | T2 | T3 | T4 |
|---|---|---|---|---|
| candoff | 50.4 | 51.2 | 51.0 | 52.8 |
| draft (0.8) | 64.7 | 67.1 | 56.3 | 65.7 |
| conf50 | 62.6 | 78.2 | 62.9 | 69.6 |
| conf65 | 63.5 | 70.9 | 68.9 | 66.9 |
| conf90 | 64.0 | 68.3 | 61.6 | 65.0 |
| conf95 | 62.4 | 58.8 | 59.6 | 71.7 |

## Census — what the fixes bought (Arm B, whole run)

- `v2 serve draft: rounds 622 proposed 1363 accepted 1694 mean_acc 2.72 draft_ms 940.2 (1.51 ms/r) ctx_ms 54.9 spec_windows 622 spec_rollbacks 203 launches 979 (0.96 ms/l)`
- `v2 serve draft2: turn_adopts 4 turn_resets 3 ring_invalidations 1 ctx_rows 627 graphs 752 wait_nodes 0 multi_slot_spec_windows 0`

vs M4-2 run 3: draft_ms 2320.5→940.2, ctx_ms 282.4→54.9, ring adopts 0→4, ctx_rows 8724→627 (feed work −93%), 979 launches at 0.96 ms each against the old serial 3.77 ms/r. Fix B and the ring fix did what they were specified to do.

## Sweep census (C1, non-binding)

| conf | rounds | proposed | accepted | mean_acc | draft ms/r | launches | rollbacks | dec |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 620 | 1843 | 1960 | 3.16 | 0.38 | 708 | 291 | 67.8 |
| 0.65 | 615 | 1555 | 1872 | 3.04 | 0.76 | 791 | 185 | 67.4 |
| 0.8 | 622 | 1363 | 1694 | 2.72 | 1.51 | 979 | 203 | 63.1 |
| 0.9 | 560 | 1158 | 1610 | 2.88 | 2.05 | 997 | 73 | 64.6 |
| 0.95 | 550 | 1053 | 1468 | 2.67 | 2.75 | 1128 | 106 | 62.7 |

The optimum shifted downward exactly as the adjudication predicted; 0.5–0.65 now beats 0.8.

## Forensics on the residual gap (63.1 vs 75.0; best sweep point 67.8)

1. Arm A baseline moved: candoff C1 dec 52.3 (run 3) → 51.4 (run 4), −1.7% run-to-run.
2. The draft gain ratio shrank: draft/candoff 1.268 (run 3, conf 0.8) → 1.228 (run 4, conf 0.8). Measured draft+ctx cost fell ~1.6 s over the run, yet the C1 wall rose 37.8→39.4 s. The offset sits in acceptance: Fix A moves the T≥2 spec-window expert arithmetic off WindowInvariant, and the drafter proposals were tuned against the k=1 target path — mean_acc at 0.8 fell 2.90→2.72 and rollbacks rose 139→203 (replay rows 3302→4329). Under bf16 this is output-safe (canary 5/5, verify_mismatch 0, d3 PASS) but it costs verify throughput.
3. Overlap hides most of the draft, but the residual wait grows with kd (0.38 ms/r at conf 0.5 → 2.75 at 0.95): long drafts do not fully hide behind short T=1 target windows.
4. Even at the best observed point (conf 0.5, 67.8) the bar misses by 7.2 tok/s (9.6%). Closing it needs either higher acceptance at the faster pool path (re-tuned conf/kd policy, or drafter calibration against the Default-path logits) or a larger per-window win than pool batching alone provides.

## Verdict and state

**GATE 4 FAIL (one binding clause) → HARD STOP per merge policy. No merge.** Branch tip `86b2dfe01952de583333df9238404f2bc5a0a724` held for Architect ruling. the Linux RTX 3080 Ti 12 GB test host candidate tree `/var/tmp/hydragen-m4b` @ `86b2dfe0` and gated binaries kept intact.

## Telemetry index (M4-2b, the Linux RTX 3080 Ti 12 GB test host `/var/tmp/m4b-logs/`)

`md5s-m4b3.txt build-m4b3.log unit-m4b3.log parity-run4.log g3-fp32-m4b3.log g3-bf16-m4b3.log smoke-serve.err board-m4b3.log m4b3_clauses.txt m4b_turns.py status-m4b-board.txt`. Engine logs `/var/tmp/opt328/logs/strata-g343-{candoff,draft,c4only,conf50,conf65,conf90,conf95}-fix.log`; scoreboards `/var/tmp/opt328/g343-*-agfix.out`; per-turn traces `/var/tmp/opt328/traces-g343-*-fix.jsonl`.


---

# M4-2c — FINAL: conf 0.5 Arm B, C1 bar re-anchored, FULL PASS

Architect ruling msg_67cbc6ed7b06 (via coordination handoff): option (a) — re-anchor the
Arm B C1 bar to >= 66.0 tok/s and score the measured conf 0.5 posture. No code changes on
`86b2dfe0`. Gates 1–3, Arm A (`g343-candoff`) and diagnostic `g343-c4only` stand as passed
on this exact binary and were not re-run. One full Arm B board run (waves 1+4), merge
pre-authorized and executed by Coordination.

## Harness encoding (before scoring)

`m4b_clauses.py` patched first (`patch_clauses_m42c.py` → `CLAUSES-M42C-OK`, `CLAUSES-AST-OK`):
binding Arm B arm is the new slug `g343-draft50` with `C1 dec >= 66.0` (re-anchored from
75.0); the conf 0.8 arm demoted to a REPORT-only historical row; all other bars verbatim
(mean_acc >= 1.8, PRIME >= 1920, C4 wall <= 128.0, live_slots_min >= 3000, vram <= 480,
spec_windows > 0 on C1, multi_slot_spec_windows == 0, wait_nodes == 0, integrity verbatim).
Board `m4b_board4.sh`: single arm, waves 1,4, `--draft dflash2 --draft-model <selq4 pack>
--spec 6 --draft-conf 0.5`, posture verbatim from the M4-2b board.

## Board run (09:23:49Z–09:28:20Z, `board-m42c.log`)

Lock-taken md5s: serve `cc8d905a7414e5f77e608f244e0e8e7e`, core_test `df080876a0f16529f0ea8a75448dcda4` — the gated `86b2dfe0` binaries. `CLAUSES-RC=0`, `BOARD-RC=0`, **VERDICT: PASS (0 binding FAIL)**.

Wave rows:

```
PRIME prompt_tokens=16763 ttft_ms=8415.0 prefill_tps=1992.0 err=None
WAVE C=1 wall=37.1s comp=2048 prompt=81434 new=23571 reuse=71.1% fleet=55.3 dec=67.9 perstream=68.5 ttftT1=1496/1496 ttftT234=1793/1869 itl=0.0/60.5 fill=1.00 errs=0
WAVE C=4 wall=125.8s comp=8192 prompt=323644 new=93378 reuse=71.1% fleet=65.1 dec=58.2 perstream=17.8 ttftT1=4769/6685 ttftT234=1782/1869 itl=47.8/74.9 fill=1.00 errs=0
CANARY 5/5 cross_leaks=0 | peak RSS 0 MiB
```

Per-turn C1 decode (tok/s): 62.6 / 78.6 / 62.9 / 69.9.

## Clause table, binding Arm B arm (verbatim, `clauses-m4b-board.txt`)

```
PASS  g343-draft50  PRIME >= 1920 (tok/s)              1992.0 tok/s (prompt_tokens 16763)
PASS  g343-draft50  C1 dec >= 66.0 tok/s               67.9
PASS  g343-draft50  c1_fill 1.00                       1.00
PASS  g343-draft50  C4 wall <= 128.0 s                 125.8
PASS  g343-draft50  c4_fill 1.00                       1.00
PASS  g343-draft50  canary 5/5                         5/5
PASS  g343-draft50  cross_leaks 0                      0
PASS  g343-draft50  verify_mismatch 0                  0 (checked 172)
PASS  g343-draft50  live_slots_min >= 3000             3024 over 30 tier-state lines
PASS  g343-draft50  draft vram_mib <= 480              415
PASS  g343-draft50  C1 mean_acc >= 1.8 tok/step        3.17
PASS  g343-draft50  ring continuity (report)           adopts 4 resets 3 invalidations 1 ctx_rows 353
PASS  g343-draft50  draft graphs wait_nodes == 0       0
PASS  g343-draft50  C1 windows: spec_windows > 0       622
PASS  g343-draft50  multi_slot_spec_windows == 0       0
PASS  g343-draft50  oom 0                              0
PASS  g343-draft50  warn_2065 0                        0
PASS  g343-draft50  leaks 0                            0
PASS  g343-draft50  0 NaN (bench lines)                0
CLAUSES: 0 binding FAIL
VERDICT: PASS
```

Arm A and c4only rows re-score PASS from their banked run-4 artifacts (same binary, same
flags); the conf 0.8 arm appears as a REPORT-only historical row (C1 dec 63.1). Full table
for all eight slugs in `/var/tmp/m4b-logs/clauses-m4b-board.txt`.

## Census (g343-draft50, whole run)

```
v2 serve draft: mode dflash2 vram_mib 415 head native rounds 622 proposed 1851 accepted 1969 mean_acc 3.17 draft_ms 240.9 (0.39 ms/r) ctx_ms 17.6 spec_windows 622 spec_rollbacks 292 launches 710 (0.34 ms/l)
v2 serve draft2: turn_adopts 4 turn_resets 3 ring_invalidations 1 ctx_rows 353 graphs 752 wait_nodes 0 multi_slot_spec_windows 0
v2 serve spec: taps=1 tap_bytes=819200 spec_windows=622 spec_rows=2473 spec_commits=330 spec_rollbacks=292 spec_replay_rows=8242 tap_launches=14105 spec_snap_bytes=0
v2 serve census: windows 2821 rows 11459 mean 43.58 ms/window requests 23 refused 0 spin_wait_nodes 0 split_violations 0 leaks 0
residency verify: device read-backs checked 172 MISMATCH 0 skipped 0 (budget 2 per decision, stride 32, decisions sampled 88 of 2839)
```

C1 gain vs the same-board Arm A baseline (51.4 tok/s): +32.1 pct at conf 0.5, with mean_acc
3.17 and 0.34 ms per draft launch fully hidden behind the target windows.

## Verdict

**GATE 4 FULL PASS on the re-anchored bars.** Merge pre-authorized; executed by
Coordination per role boundary. Branch `feat/dflash2-drafter-m4b` tip `4de508602866ca918c7811afd6ddfe788eed46f9`
(code tip `86b2dfe01952de583333df9238404f2bc5a0a724`).

## Telemetry index (M4-2c, the Linux RTX 3080 Ti 12 GB test host)

`/var/tmp/m4b-logs/`: `m4b_board4.sh patch_clauses_m42c.py board-m42c.log clauses-m4b-board.txt arm-g343-draft50.log status-m4b-board.txt table-m4b-board.txt`. Engine log `/var/tmp/opt328/logs/strata-g343-draft50-fix.log`; scoreboard `/var/tmp/opt328/g343-draft50-agfix.out`; traces `/var/tmp/opt328/traces-g343-draft50-fix.jsonl`.
