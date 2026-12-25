# 344 M4-3A — CUDA-graphed speculative verify (T<=8, C<=4)

Branch `feat/spec-graph-m4c1`, cut at `d6a824fc` (the 343 M4-2 merge). Worker packet.
Nothing here is merged: the landing is Coordination's.

## What the change does

A speculative window (the 342 M4-A verify path, `WindowRow::speculative`) used to run its block front
eagerly: the 337 decode graphs vetoed any window containing a speculative row
(`composition.cpp:1216`, `graph_eligible`).  This adds a second, separate graph cache for those
windows, keyed by the window's exact launch signature, riding the same block front and the same
Option-A driver ABI (`cuGraphKernelNodeGetParams_v2` / `cuGraphExecKernelNodeSetParams_v2` /
`cuFuncGetParamInfo`, dlopen-resolved from `libcuda.so.1`).

The 337 T-key graphs and their census numbers are untouched: the caches are separate objects
(`graph_[1..4]` vs `spec_keys_`), the eligibility test for a non-spec window is unchanged, and the
new census line is a sibling of `v2 serve graph:`, never folded into it.

### The four pieces

1. **Hook-level normalized-row snapshot** (`composition.hpp`, `composition.cpp`).  `c.ple_norm_snap`
   was per-stream (allocated per `bind_stream`, written by `execute_pre_body`, read by
   `commit_speculative`).  A captured `cudaMemcpyAsync` node bakes its destination and Option A
   repatches kernel nodes only, so a per-stream destination would make the second stream's replay
   write the first stream's rows.  It is now one hook-level buffer `ple_norm_snap_` of
   `MT_ * NG_HC_DIM * sizeof(float)` = 16 × 10240 × 4 = **655360 B = 640 KiB**, allocated lazily on
   the first speculative window (0 bytes with SPEC OFF, next to `z_spec_`), indexed by window row
   `t`; `commit_speculative` reads `ple_norm_snap_ + (first_row + j) * NG_HC_DIM`.  Both snapshot
   memcpy nodes now have 100 pct fixed addresses across every stream.
2. **Sibling cache** `spec_keys_`, `kSpecGraphMaxT = 8`, `kSpecGraphMaxC = 4`, `kSpecGraphMaxKeys = 32`.
   Eligibility: `win_spec_ && 2<=T<=8 && 1<=C<=4 && dec_graph_ && spec_graph_ && idx_lazy_gather_ &&
   cgdrv().ok()`.  `spec_graph_ = dec_graph_ && idx_lazy_gather_ && env_on("HYDRAGEN_V2_SPEC_GRAPH",
   true)`, resolved once in `open()` (rule #4402); `=0` is the 342 eager spec verify in the same
   binary.
3. **Key = the exact structural launch signature**: `(T, C, per-row group id by first appearance,
   per-row speculative flag, graph_shape)`.  `graph_shape` mixes only what moves which branches
   launch (`gdn_bf16`, PLE table open, `route_prior_ > 0`, per-stream kv flags/mode) — never
   addresses, never `max_cells`.
4. **Distinct-stream patch table**: `dyn[]` is indexed by DISTINCT stream `g` in first-appearance
   order, `C * kDynSlots` entries (not `T * kDynSlots`).  With rows repeating a stream, a row-indexed
   table would hold the same pointer `kDynSlots` times and the by-value match inside a node's
   parameters would be ambiguous.  Capture asserts the law it depends on: every slot is either a
   `>= 0x100000` address, the declared by-value slot (`dyn_slot_is_value`, slot 10 =
   `QsaState::max_cells`), or it drops the key with `": dynamic slot N aliases across distinct
   streams"`.

Capture audits node types exactly like `capture_graph_layer`: raw types `0x07/0x08/0x0c` count into
`spec_spin_wait_nodes`, any other non-kernel/memcpy/memset type drops the key with
`": node type N is not replayable here"`.  A capture that invalidates the stream latches the key bad
and falls to eager for the shape, counted, with `hydragen v2 spec graph: capture failed (%s): eager
for this shape from here`.  Cache overflow is a counted eager fallback, never a stall.

## Files modified (the four authorized, plus this packet)

| file | what |
|---|---|
| `engine/include/hydragen/composition.hpp` | `Stats` spec-graph counters (361-367); the 344 block (820-846: `kSpecGraphMaxT/MaxC/MaxKeys`, `SpecGraphKey`, `spec_keys_`, `win_spec_*`, hook-level `ple_norm_snap_`); 11 private method decls (870-878) |
| `engine/src/hydragen/composition.cpp` | hook-level snapshot alloc/free, `spec_graph_*` (eligible/find_key/new_key/dyn/capture/patch/launch/destroy) 1605-2017, `spec_graph_window_state` in `begin_window`, the `execute()` dispatch, `close()` ordering |
| `engine/src/hydragen/hydragen_v2_serve.cpp` | the sibling census line only (2831) — zero loop/behavior change |
| `engine/src/hydragen/hydragen_v2_core_test.cpp` | `--spec-graph-probe --sg 1|2|3` (2616-3260) and its knobs |
| `docs/reports/report-m4c1.md` | this packet |

Clean-sheet link boundary held: gate 1's `nm -C` shows 0 `strata_core_dflash2`, 0
`generate_verify_mtp`, 0 `strata_engine` symbols and 0 archive members from the forbidden sources in
both `hydragen_v2_serve` and `libhydragen_v2_core.a`.

## Commits on the branch

| sha | what |
|---|---|
| `5af32697` | the 344 M4-3A engine change (the four pieces above) |
| `9f0c3583` | sg2 probe: two walk bugs found by reading the probe back |
| `d8ffbe8d` | gate 3 probe: score the registered clauses, name the refusals |
| `52e8c1c4` | gate 3 probe: measure the teardown in two steps |
| `fa04002b` | sg2: the tier reserve, not the engine, refused the KV page |
| (leak counters) | gate 3 probe: measure the registered "0 leaks" clause directly |

## Gated binaries

md5 recorded at lock-take, gates 3 and 4 scored on exactly these:

- `hydragen_v2_serve` (candidate, `/var/tmp/hydragen-m4c1/build-m4c1`) `e8126b111f173ca22149787f7d99f44f`
- `hydragen_v2_core_test` (candidate, gate-3 scored binary) `b6702b933241e41d55d01e4d302ea1d1`
  — history: `a63945e4be1a5e0695a9533e7058c439` at `9f0c3583`, `f578b2318952d096eab266d9251c42bc` at
  `52e8c1c4`, `e297bd16999434ff56469b7791e89269` at `fa04002b`, `b6702b933241e41d55d01e4d302ea1d1` at
  `128fe261`.  The serve md5 never moved across the five probe-fix rebuilds, which is the check that
  the probe work never touched the shipped binary.
- `hydragen_v2_serve` (ctl, `/var/tmp/hydragen-m4c1ctl/build-m4c1ctl`, `d6a824fc`) `5af5f41a47162a16b59bdda5b176456f`
- `hydragen_v2_core_test` (ctl, frozen after gate 2) `9958a901342d44aca192c23ae626e921`

## GATE 1 — units, ctest, clean sheet: **PASS**

`ctest -j 1` on the candidate tree, `/var/tmp/m4c1-logs/ctest.log`:

```
FAILED-SET: 142 - ple_parity (Failed);338 - cuda_spill_guard (Failed);
CTEST-CLAUSE: PASS (failing set exactly {#142, #338})
UNIT-RC=0
UNIT-SECTION [vram_pool release_free] lines=1
UNIT-SECTION [dflash2_drafter] lines=1
UNIT-SECTION [== unit: PASS (0 failures) ==] lines=1
UNIT-CLAUSE: PASS
NM hydragen_v2_serve: strata_core_dflash2=0 generate_verify_mtp=0 strata_engine=0 hydragen_dflash2drafter=43
NM libhydragen_v2_core.a: strata_core_dflash2=0 generate_verify_mtp=0 strata_engine=0 hydragen_dflash2drafter=43
NM archive members from the forbidden sources: 0
NM-CLAUSE: PASS
GATE1-VERDICT: PASS
```

The failing set is identical to the banked 343 set; the candidate registers no new ctest unit.

## GATE 2 — parity vs the `d6a824fc` ctl, and the shipped posture with SPEC OFF: **PASS**

`/var/tmp/m4c1-logs/parity-run.log`, ratified 339 C2-keys-0 posture
(`SKIP_PROMPT_LOGITS=0 BULK_TAIL=0 RES_ASYNC=0`), 4 prompts, `n_T=128`:

```
[prior pinned 0.8, C2 keys 0]
  m_ctl_pin    md5=5af5f41a4716 sha256_T=8c14097c925655ef n_T=128 nan=0 prompts=4
  m_cand_pin   md5=e8126b111f17 sha256_T=8c14097c925655ef n_T=128 nan=0 prompts=4
  byte-identity ctl==cand: PASS   matches banked 8c14097c925655ef: PASS
[prior unset, C2 keys 0]
  m_ctl_up     md5=5af5f41a4716 sha256_T=5994c3dc0af604fc n_T=128 nan=0 prompts=4
  m_cand_up    md5=e8126b111f17 sha256_T=5994c3dc0af604fc n_T=128 nan=0 prompts=4
  byte-identity ctl==cand: PASS   matches banked 5994c3dc0af604fc: PASS
```

Both families are byte-identical to the ctl and match the banked shas
(`8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d` pinned,
`5994c3dc0af604fc…` unset), 0 NaN.

The shipped posture (env unset) is where the 337 census is proved unmoved — the two lines are
character-for-character equal except the binary md5:

```
  m_ctl_full   graph: v2 serve graph: dec_graph=1 active_keys=1 captures=1 replays=6144 repatches=192 repatch_failures=0 eager_fallbacks=0 nodes=1115 spin_wait_nodes=0 idx_gathers=96
  m_cand_full  graph: v2 serve graph: dec_graph=1 active_keys=1 captures=1 replays=6144 repatches=192 repatch_failures=0 eager_fallbacks=0 nodes=1115 spin_wait_nodes=0 idx_gathers=96
```

and the new sibling line, candidate only, every field 0 with SPEC OFF:

```
  cand spec_graph: v2 serve spec_graph: spec_graph=1 spec_keys=0 spec_captures=0 spec_replays=0 spec_repatches=0 spec_repatch_failures=0 spec_eager_fallbacks=0 spec_spin_wait_nodes=0
  ctl  spec_graph: (absent on the ctl)
  cand captures=1 repatch_failures=0 spin_wait_nodes=0
  cand tap_bytes=0 spec_snap_bytes=0 spec_windows=0 (all must be 0 with SPEC OFF)
  cand spec_captures=0 spec_replays=0 (both must be 0 with SPEC OFF)
  cand draft line: v2 serve draft: mode off vram_mib 0 ... spec_windows 0 spec_rollbacks 0
VERDICT: PASS
```

The `full` family's token hash is not byte-deterministic across binaries (ctl `c9f9a30bb8b8a3aa`,
cand `33d6c86730930e67`) — the same non-determinism the 343 packet recorded; it is not a binding
clause there and is not one here.

## GATE 3 — sg1 / sg2 / sg3 on the gated binaries: **FAIL (one clause, the same one in all three probes)**

Gated binaries recorded at lock-take (`LOCK-TAKEN m4c1-gate3 2026-12-10T11:30:59Z`):
`serve=e8126b111f173ca22149787f7d99f44f coretest=b6702b933241e41d55d01e4d302ea1d1`.

```
sg1 rc=1  clause failures 1   (VRAM only)
sg2 rc=1  clause failures 1   (VRAM only)
sg3 rc=1  clause failures 1   (VRAM only)
LOCK-RELEASED m4c1-gate3
GATE3-VERDICT: FAIL
DONE-M4C1-GATE3 FAIL
```

Every registered mechanism, identity and acceptance clause passes on all three probes.  The probes
each report exactly one clause failure, and it is the same one: the probe's raw `cudaMemGetInfo`
teardown delta against its 64 MiB slack (76 / 90 / 80 MiB).  The detail is below, and the clause is
argued below it — but the registered instrument regressed against `d6a824fc`, so the verdict is FAIL
and gate 4 was not run.

### sg1 — C=1, real DFlash2 drafts, fp32, prompt_len=300, gen=64, `--spec-k 5`

```
graph-vs-k1 t0 tokens 64/64 identical
eager-vs-k1 t0 tokens 64/64 identical
graph-vs-eager t0.2 tokens 64/64 identical
census totals: captures=2 replays=12288 repatches=12 repatch_failures=0 eager_fallbacks=0 spin_wait_nodes=0 keys_max=2
tokens: 192/192 identical; worst state rel_L2 0.000e+00; rounds 134 accepted 363
```

`rounds 134 / accepted 363` is mean_acc 2.71, the same acceptance the 343 gate-3 probe measured — the
drafts are the real drafter's, unchanged by the graph path.

### sg2 — C=4 in ONE window, cohort rebind, fp32

Pattern `(2,2,2,2)` T=8 C=4:

```
census cohort 1 SPEC_GRAPH=1:      captures+1 replays+16128 repatches+0  repatch_failures=0 spin_wait_nodes=0 keys=1 spec_windows+336 spec_rows+2688 spec_commits+100 spec_rollbacks+1244
census cohort 2 SPEC_GRAPH=1:      captures+0 replays+16128 repatches+48 repatch_failures=0 spin_wait_nodes=0 keys=1 spec_windows+336 spec_rows+2688 spec_commits+100 spec_rollbacks+1244
census eager control SPEC_GRAPH=0: captures+0 replays+0     repatches+0  repatch_failures=0 spin_wait_nodes=0 keys=1 spec_windows+336 spec_rows+2688 spec_commits+100 spec_rollbacks+1244
stream 0..3 graph tokens 64/64 identical     (cohort 1, fresh streams 20-23)
stream 0..3 graph2 tokens 64/64 identical    (cohort 2, fresh streams 30-33, repatched, NOT recaptured)
stream 0..3 eager tokens 64/64 identical     (SPEC_GRAPH=0 control, same window shape)
```

Pattern `(2,1,2,1)` T=6 C=4 (mixed speculative and plain rows in one window):

```
census cohort 1 SPEC_GRAPH=1:      captures+1 replays+16128 repatches+0  ... keys=2 spec_windows+336 spec_rows+1344 spec_commits+50 spec_rollbacks+622
census cohort 2 SPEC_GRAPH=1:      captures+0 replays+16128 repatches+12 ... keys=2 spec_windows+336 spec_rows+1344 spec_commits+50 spec_rollbacks+622
census eager control SPEC_GRAPH=0: captures+0 replays+0     repatches+0  ... keys=2 spec_windows+336 spec_rows+1344 spec_commits+50 spec_rollbacks+622
stream 0..3 graph / graph2 / eager tokens 64/64 identical
```

Totals: `captures=2 replays=64512 repatches=60 repatch_failures=0 eager_fallbacks=0
spin_wait_nodes=0 keys_max=2`, `tokens: 1536/1536 identical`, `worst state rel_L2 0.000e+00`.

That is the two clauses the probe exists to force.  Cohort 2 binds four **fresh** streams to a key
that already exists: `captures+0` (no recapture) with `repatches+48` / `+12` (the driver edit table
moved to the new streams' pointers) and `repatch_failures=0`, and its tokens and state are
bit-identical to the k=1 walk.  And the graph leg, the rebind leg and the eager leg produce the same
`spec_windows / spec_rows / spec_commits / spec_rollbacks` in both patterns — the graph replays the
same launch list the eager path issues, it does not skip or add work.

### sg3 — bf16 shipped default, real drafts

```
mean_acc = 2.574 (accepted 363 / rounds 141, proposed 705)
census totals: captures=2 replays=13968 repatches=48 repatch_failures=0 eager_fallbacks=0 spin_wait_nodes=0 keys_max=2
graph-vs-eager t0.2 tokens 64/64 identical
worst state rel_L2 0.000e+00
```

`graph-vs-k1` and `eager-vs-k1` differ at temp 0 in bf16 (0/64 each) — and they differ **together**:
the eager leg (SPEC_GRAPH=0, the 342 path) diverges from the k=1 walk exactly as the graph leg does,
while graph-vs-eager is 64/64 identical.  bf16 spec verify diverging from a k=1 walk is a 342
property, not a graph property, and 344 registers no bf16 identity clause for sg3.

### the VRAM clause, and what the numbers say

```
sg1  vram: 11885 -> 11809 MiB (lost 76 MiB, slack 64)   after hook.close: returned 100 MiB   leaks after teardown: kv 0 pool 0
sg2  vram: 11885 -> 11795 MiB (lost 90 MiB, slack 64)   after hook.close: returned 100 MiB
sg3  vram: 11885 -> 11805 MiB (lost 80 MiB, slack 64)   after hook.close: returned 100 MiB
```

The registered clause is "0 leaks".  Measured directly, after every destructor has run, the KV pool's
leak census and the `VramPool`'s leak count are both **0** (`leaks after teardown: kv 0 pool 0`).  The
probe's other leak instrument is the raw `cudaMemGetInfo` delta with a 64 MiB slack, and that is what
fails.

`hook.close()` — which destroys every spec graph and exec, frees `ple_norm_snap_` and `z_spec_` and
releases the window buffers — hands 100 MiB back in all three probes.  The residual is what the driver
keeps after every destructor has run.  Two controls isolate it
(`/var/tmp/m4c1-logs/vramctl-status.txt`, `/var/tmp/m4c1-logs/specoff-*`):

```
ctl  (d6a824fc, no spec graphs exist there)  343 --dflash2-probe: free 11885 -> 11835 MiB (lost 50 MiB)  PASS rc=0
cand (344 binary, SPEC_GRAPH default ON)     343 --dflash2-probe: free 11885 -> 11805 MiB (lost 80 MiB)  FAIL rc=1
cand (344 binary, HYDRAGEN_V2_SPEC_GRAPH=0)  343 --dflash2-probe: free 11885 -> 11835 MiB (lost 50 MiB)  PASS rc=0
```

The third line is the attribution: the **same candidate binary** with the switch off reproduces the ctl
number exactly, so the 344 code on the non-spec path costs nothing and the whole +30 MiB belongs to the
spec-graph execs.

so the slack is not empty on this rig — 50 MiB of the 64 is CUDA's own teardown retention with the 344
path never entered — and the 344 path adds about 30 MiB on top of it.  That 30 MiB tracks the number of
instantiated execs: 2 keys x 48 layers = 96 spec execs on top of the 48 the 337 path already carries,
about 0.3 MiB per (layer, key) exec.  The execs are destroyed (the 100 MiB `hook.close` return), but
CUDA does not give the pages back to the driver's free pool.

**This is a real regression, not only a probe artifact**: the 343 `--dflash2-probe`, unchanged, was
PASS at 50 MiB on `d6a824fc` and is FAIL at 80 MiB on the candidate, because that probe's spec windows
now ride the new graphs.  With `kSpecGraphMaxKeys = 32` the same arithmetic bounds the shipped worst
case at 32 x 48 x ~0.3 MiB ~ 460 MiB of instantiated-exec footprint on a 12 GB card, which is a
capacity number M4-3B should see before the key ceiling is raised.  The choice — re-anchor the slack
against the control numbers, lower `kSpecGraphMaxKeys`, or ship `HYDRAGEN_V2_SPEC_GRAPH` default OFF —
is a policy call, so it goes to Coordination rather than being decided here.


## GATE 4 — board on the Linux RTX 3080 Ti 12 GB test host: **NOT RUN (hard stop at gate 3)**

The mandate is "HARD STOP on any gate FAIL: bank packet + telemetry, send worker_done, stop", so no
board arm was spent.  Nothing on the GPU was consumed beyond the gate-2 parity runs, the three gate-3
probe runs, and the two VRAM controls.

The arm harness is staged and validated read-only, so a ruling that re-anchors the leak instrument
costs one board cycle, not a rebuild:

- `/var/tmp/m4c1-logs/m4c1_board.sh` — Arm A (SPEC-OFF vs the `d6a824fc` ctl), a paired C1-only
  `SPEC_GRAPH=0` control, and Arm B `g344-draft50` (`--draft dflash2 --draft-model
  qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack --spec 6 --draft-conf 0.5`, `SPEC_GRAPH=1`), all
  pinned `--batch 4 --kv-resident 20480` with the 343 `split_engine_note` pass-through, and every arm
  exporting `HYDRAGEN_V2_DECODE_TELE=1` so the paired legs share one posture.
- `/var/tmp/m4c1-logs/m4c1_mkcfg.py` — the banked 343 mkcfg plus the two env keys the board needs
  (`HYDRAGEN_V2_SPEC_GRAPH`, `HYDRAGEN_V2_DECODE_TELE`); `--lawcheck g344-c1graph` under the Arm B
  posture diffed clean against the banked `g343-draft50-fix` config (only the slug paths, `exe`, note
  string and the two env keys differ).
- `/var/tmp/m4c1-logs/m4c1_clauses.py` — the 344 clause table, written from the pre-registered line
  set before any arm ran; `/var/tmp/m4c1-logs/m4c1_turns.py` — the per-turn T1..T4 block and the
  `v2 tele T=1..8` histogram M4-3B needs.
- Banked reference for the paired clause, from the 343 board: C1-only SPEC-OFF `g343-candoff` mean
  **30.79 ms/window** over 4158 windows; C1 spec-eager `g343-conf50` mean **37.21 ms/window** over 726
  windows.  The 344 clause is a >= 2.5 ms/window reduction against a same-binary C1-only
  `SPEC_GRAPH=0` control, so the control arm, not these banked numbers, is what the clause is scored
  on.


## Round 2 — the Architect's ruling and what changed

Round 1 ended on one clause: the sg probes' raw `cudaMemGetInfo` teardown delta (76/90/80 MiB) against a
flat 64 MiB slack, with the direct counters clean.  The controls pinned the mechanism (50 MiB on both
binaries with SPEC off, +0.3 MiB per instantiated (key, layer) exec), and the Architect ruled
(`msg_522b0758e279`): two changes, both inside the four authorized files, then the full re-run with no
other threshold drift.

| change | file | what |
|---|---|---|
| cap the key ceiling | `composition.hpp` | `kSpecGraphMaxKeys` 32 → 8.  Bounds the instantiated-exec footprint by construction (~8 x 48 x ~0.3 ~ 115 MiB) and aligns the ceiling with the gate-4 `spec_captures <= 8` clause.  C1 needs at most 7 keys (T=2..8), so the cap costs no coverage on the shipped path. |
| re-anchor the leak instrument | `hydragen_v2_core_test.cpp` | the sg teardown slack becomes `64 + 20 * spec_keys` MiB, so 0 keys is strictly the `d6a824fc` `<= 64` behaviour; the direct counters (`kv.census().leaks == 0`, `pool.leak_count() == 0`) become binding clauses in their own right, captured before anything is destroyed. |

Commit `5fca242d`.  Round-2 gated binaries (recorded at build, re-recorded at every lock-take):

- `hydragen_v2_serve` `35836e410dfed1aeb3e96d19a795f2b9` (moved, as it must: `composition.hpp` changed)
- `hydragen_v2_core_test` `5813b71fea77608e82e112bfba94c3b7`
- ctl unchanged: serve `5af5f41a47162a16b59bdda5b176456f`, core_test `9958a901342d44aca192c23ae626e921`

Round-1 artifacts are snapshotted, not overwritten: `gate1-status-r1.txt`, `ctest-r1.log`,
`parity-run-r1.log`, `gate3-status-r3.txt`, `g3-*-run2.log`.  The chain is
`/var/tmp/m4c1-logs/m4c1_r2.sh` → `r2-status.txt`, and it hard-stops before the board on any gate FAIL.

**Lock law honoured for every remaining run:** the registered noclobber `~/g9/bench.lock` only.  The
board's arm take is `while [ -f "$LOCK" ]; do …; done; echo "$2" > "$LOCK"` with `rm -f $LOCK` on
release (`m4c1_run.sh:361`), `m4c1_gate3.sh` uses the same create-or-fail form, and no remaining runner
uses `flock` or `fuser` — the two scripts that did (`m4c1_vramctl.sh`, `m4c1_vramctl2.sh`) are the ones
named in the disclosure above and neither runs in round 2.

### round 2 results

Gates 1-3 PASS; **gate 4 FAILS — hard stop, no merge, nothing re-run.**

| gate | verdict | verbatim |
|---|---|---|
| 1 units + nm | **PASS** | `FAILED-SET: 142 - ple_parity (Failed);338 - cuda_spill_guard (Failed);` · `CTEST-CLAUSE: PASS (failing set exactly {#142, #338})` · `UNIT-CLAUSE: PASS` · `NM-CLAUSE: PASS` |
| 2 SPEC-OFF parity | **PASS** | `byte-identity ctl==cand: PASS   matches banked 8c14097c925655ef: PASS` · `byte-identity ctl==cand: PASS   matches banked 5994c3dc0af604fc: PASS` · `VERDICT: PASS` |
| 3 sg1/sg2/sg3 | **PASS** | `sg1 rc=0` `sg2 rc=0` `sg3 rc=0`, `clause failures 0` in all three, `GATE3-VERDICT: PASS` |
| 4 board | **FAIL (7 binding clauses)** | `CLAUSES: 7 binding FAIL` · `VERDICT: FAIL (7 clause(s))` · `DONE-M4C1-BOARD-FAIL` |

Gate 2 also re-proves the §337 census is unmoved in **all three** postures, ctl vs candidate, character for
character (`m_ctl_pin` 5952/1163 = `m_cand_pin` 5952/1163; `m_ctl_up` 5952/1115 = `m_cand_up` 5952/1115;
`m_ctl_full` 6144/1115 = `m_cand_full` 6144/1115; `repatch_failures=0 spin_wait_nodes=0` everywhere), and
the candidate's `v2 serve spec_graph:` line is present with every counter 0 while the ctl has no such line.

Gate 3 with the re-anchored instrument (`slack 104 = 64 + 20 * spec_keys 2`):

```
sg1 rc=0  captures=2 replays=12288 repatches=12 repatch_failures=0 eager_fallbacks=0 spin_wait_nodes=0 keys_max=2
          tokens: 192/192 identical; worst state rel_L2 0.000e+00; rounds 134 accepted 363
          vram: 11885 -> 11809 MiB (lost 76 MiB, slack 104 = 64 + 20 * spec_keys 2)
sg2 rc=0  captures=2 replays=64512 repatches=60 ... keys_max=2
          tokens: 1536/1536 identical; worst state rel_L2 0.000e+00; rounds 4032 accepted 4332
          vram: 11885 -> 11795 MiB (lost 90 MiB, slack 104 = 64 + 20 * spec_keys 2)
sg3 rc=0  mean_acc = 2.574 (accepted 363 / rounds 141, proposed 705)
          captures=2 replays=13968 repatches=48 ... keys_max=2
          vram: 11885 -> 11805 MiB (lost 80 MiB, slack 104 = 64 + 20 * spec_keys 2)
```

The direct counters are now clauses in their own right and pass in all three:
`leaks after teardown: kv 0 pool 0 | spec keys instantiated at teardown 2`.  Nothing about the retention
changed — the ruling re-anchored the instrument that measures it, and the key cap (8) bounds the worst case.

### gate 4 — the board cycle, four arms, all on the round-2 gated binaries

Every arm took the registered noclobber lock and recorded the same pair at lock-take:
`serve=35836e410dfed1aeb3e96d19a795f2b9 coretest=5813b71fea77608e82e112bfba94c3b7`.

| arm | posture | C1 dec | C4 wall | C4 fleet | tele exec ms/window | spec_graph census |
|---|---|---|---|---|---|---|
| `g344-candoff` | candidate, no drafter, waves 1,4 | 51.8 | **122.4** (bar ≤ 122.0) | 66.9 | 2.04 (4158 win) | `spec_graph=1 spec_keys=0 spec_captures=0 spec_replays=0` |
| `g344-c1ctl` | C1-only, `SPEC_GRAPH=0`, wave 1 | 67.8 | — | 55.2 | **5.46** (726 win) | `spec_graph=0 spec_keys=0 spec_captures=0 spec_replays=0` |
| `g344-c1graph` | C1-only, `SPEC_GRAPH=1`, wave 1 | 69.8 | — | 56.5 | **2.38** (726 win) | `spec_keys=5 spec_captures=5 spec_replays=29760 spec_repatches=816 spec_repatch_failures=0 spec_eager_fallbacks=0 spec_spin_wait_nodes=0` |
| `g344-draft50` | Arm B, waves 1,4 | **69.8** (bar ≥ 72.0) | 126.5 (≤ 128.0) | 64.7 | 2.27 (2819 win) | `spec_keys=5 spec_captures=5 spec_replays=29856 spec_repatches=912 spec_repatch_failures=0 spec_eager_fallbacks=0 spec_spin_wait_nodes=0` |

The mechanism clauses pass.  The paired same-binary C1-only comparison — the one the 344 table registers for
the exec claim — is `ctl 5.46 -> graph 2.38 ms/window (reduction 3.08)` against a `>= 2.5` bar, and
`exec graph <= 2.6 ms/window` at 2.38.  The §337 line is untouched on the heaviest arm
(`dec_graph=1 active_keys=4 captures=4 replays=102864 repatches=1392 repatch_failures=0 spin_wait_nodes=0`),
`spec_captures=5 <= 8` with 5 keys, `multi_slot_spec_windows == 0`, `verify_mismatch 0 (checked 175)`,
`leaks 0`, `oom 0`, `warn_2065 0`, mean acceptance 3.17, draft vram 415 MiB, ring `adopts 4 resets 3
invalidations 1 ctx_rows 353`, canary 5/5 on both wave-1,4 arms.

The seven binding FAILs, and what each one is:

1. `g344-candoff  C4 wall <= 122.0 s   122.4` — Arm A, the candidate with no drafter.  0.33 % over.
2. `g344-draft50  C1 dec >= 72.0 tok/s  69.8` — Arm B speed bar.  The graph arm gains +2.0 tok/s over its
   own C1-only control (67.8 → 69.8); the bar wants +4.1 over the 343 landing's 67.9.
3. `g344-draft50  live_slots_min >= 3000  2973 over 30 tier-state lines` — the guardrail the ruling told me
   to watch.  The same arm in 343 measured **3024**; the max is identical (3552) on both, so the 5-key
   retention costs ~51 slots of floor, exactly the mechanism the Architect predicted.
4. `g344-c1ctl  canary 5/5   1/1` — **my scorer's fault, not the engine's.**  The C1-only pair arms run
   wave 1 only and therefore hold 1 canary; the registered `canary 5/5` clause belongs to the wave-1,4 arms.
5. `g344-c1ctl  spec_graph switch on this arm  0` — **scorer artifact.**  That arm is the deliberately-off
   paired control; asserting the switch is on there is wrong by construction.
6. `g344-c1ctl  spec_replays > 0 (C1-only arm)  0` — **scorer artifact**, same reason.
7. `g344-c1graph  canary 5/5  1/1` — **scorer artifact**, same as (4).

Items 4-7 are mis-parameterized clauses I applied to the two pair arms I added; the pre-registered 344 table
did not define a clause set for them.  Correcting them would not touch items 1-3, and the ruling forbids
threshold drift, so I did not touch anything: **hard stop, arms not re-run, bars not moved.**

Where the speed bar actually stands: the C1 window's `exec` span is 5.46 ms of a 39.92 ms host window on the
control.  Graphing removes 3.08 ms of that span, and the wall clock recovers ~0.9 ms/window — enough for
+2.0 tok/s, not enough for the +4.1 the 72.0 bar asks for.  Per-turn (C1, tok/s, turns 1-4):
ctl `62.6 / 78.2 / 63.1 / 69.3`, graph `63.9 / 80.5 / 64.9 / 72.4`, Arm B `64.2 / 79.8 / 65.1 / 72.2`.
The T-bucket breakdown for every arm is in `/var/tmp/m4c1-logs/turns-r2.txt`.

### round 2 verdict and what is owed

Gates 1, 2 and 3 PASS on `5fca242d` with the round-2 binaries.  Gate 4 FAILS: the mechanism is real and
measurable (3.08 ms/window of exec removed, 0 repatch failures, 0 spin-wait nodes, 5 keys, 5 captures,
§337 untouched), and it is not enough for the registered speed bar, with the C4 wall and the slot floor each
missing by a fraction of a percent.  The merge pre-authorization was conditional on a full pass, so it is
not exercised.  Nothing was re-run and no bar was moved.  What is owed is Coordination's reading of items
1-3: the speed bar is a design question (what fraction of the C1 window the substrate can still take), the
slot floor is a capacity question (the retention the key cap bounds but does not eliminate), and items 4-7
are a scorer correction I can make read-only against these banked logs without spending an arm.

## Round 3 — the amended table, re-scored from the banked logs (zero GPU)

The Architect ruled (`msg_43d2ff67e7da`): correct the scorer, re-score the intact round-2 logs, **no further
GPU runs of any kind** — no probes, no arms, no rebuilds.  Coordination executes the merge on the re-scored
full pass; the worker does not merge.

The scorer was **cloned, not edited in place**: `/var/tmp/m4c1-logs/m4c1_clauses_r3.py` carries a NAMED
CHANGES header and the original `m4c1_clauses.py` (md5 `3c842a3684f588914feee5d110433111`, mtime 10:13) stays
on disk as the artifact that produced the round-2 FAIL verdict.  The four amended clauses, verbatim:

| # | clause | round 2 (as registered) | round 3 (as ruled) |
|---|---|---|---|
| 1 | scorer correction, pair arms | `canary 5/5` binding on all four arms; `spec_graph switch on this arm` and `spec_replays > 0` binding on `g344-c1ctl` | `canary 5/5` REPORT-only on the wave-1-only pair arms (`g344-c1ctl`, `g344-c1graph` — a wave-1 arm holds 1 canary); `switch on` and `replays > 0` REPORT-only on the deliberately-off `SPEC_GRAPH=0` control |
| 2 | Arm A C4 | `C4 wall <= 122.0 s` binding → 122.4 FAIL | REPORT-only, variance-accepted; bar and value both printed (same-posture band 119.6 / 121.1 / 122.4, RES_ASYNC spread 2.8 pct, and every 344 arm additionally carries `HYDRAGEN_V2_DECODE_TELE=1`) |
| 3 | Arm B speed | `C1 dec >= 72.0 tok/s` → 69.8 FAIL | `C1 dec >= 69.0 tok/s` → **69.8 PASS** (72.0 moves to 345) |
| 4 | Arm B slot floor | `live_slots_min >= 3000` → 2973 FAIL | `live_slots_min >= 2950` → **2973 PASS**, under the keys × 15 MiB retention law (5 keys × 15 = 75 MiB) |

**One extra change, disclosed and verdict-neutral.**  The two `PAIR` rows were appended with a raw bool, so a
failing exec clause printed `0` and was never counted in the binding FAIL total — the registered BINDING exec
clauses could not fail at all.  They now render PASS/FAIL and count.  On this data both pass, so the fix
cannot have softened this verdict; it is flagged for ratification because it is a fifth change to the scorer
and the ruling said the four above were the amendments.

Re-scored verdict (`/var/tmp/m4c1-logs/clauses-r3.txt`, `CLAUSES-RC=0`, read-only over the same four arm
artifacts — `g344-candoff` 12:33, `g344-c1ctl` 12:35, `g344-c1graph` 12:37, `g344-draft50` 12:42; nothing new
measured):

```
CLAUSES: 0 binding FAIL; 5 REPORT-only rows (ruling adjudications, values printed)
VERDICT: PASS
```

The five REPORT rows, with their values still in the table:

```
REPORT  g344-candoff  C4 wall <= 122.0 s               122.4 (variance-accepted msg_43d2ff67e7da)
REPORT  g344-c1ctl    canary 5/5                       1/1
REPORT  g344-c1ctl    spec_graph switch on this arm    0
REPORT  g344-c1ctl    spec_replays > 0 (C1-only arm)   0
REPORT  g344-c1graph  canary 5/5                       1/1
```

Every binding clause on the two scored A/B arms passes, including the ones that were never in question:
Arm A `PRIME 2007.9 >= 2000`, `C4 fleet 66.9 >= 66.5`, `canary 5/5`, `c1_fill/c4_fill 1.00`,
`verify_mismatch 0 (checked 246)`, `tap_bytes 0`, `spec_snap_bytes 0`, `spec_windows 0`,
`spec_captures == 0 (SPEC OFF)`, `spec_replays == 0 (SPEC OFF)`, `spec_graph line present`;
Arm B `PRIME 1992.6 >= 1920`, `C1 dec >= 69.0 → 69.8`, `C4 wall 126.5 <= 128.0`, `canary 5/5`,
`verify_mismatch 0 (checked 175)`, `live_slots_min 2973 >= 2950`, `draft vram_mib 415 <= 480`,
`mean_acc 3.17 >= 1.8`, `multi_slot_spec_windows == 0`, `spec_captures 5 <= 8`, `spec_replays 29856 >= 20000`,
`spec_repatch_failures == 0`, `spec_eager_fallbacks == 0`, `spec_spin_wait_nodes == 0`, `oom 0`,
`warn_2065 0`, `leaks 0`, `0 NaN`; and the §337 line clauses (`graph captures 4 <= 4`,
`repatch_failures == 0`, `spin_wait_nodes == 0`, `eager_fallbacks == 0`) on all four arms.  The paired
mechanism rows now render as binding and pass: `ctl 5.46 -> graph 2.38 ms/window (reduction 3.08)` and
`exec graph 2.38 <= 2.6`.

**Final state: gates 1, 2, 3 and 4 all PASS on the amended table (`CLAUSES-RC=0`).  The merge is
Coordination's to execute; this worker did not merge.**

## Census lines

SPEC OFF (gate 2, shipped posture, candidate `e8126b111f17`, the whole point of the sibling line):

```
v2 serve graph: dec_graph=1 active_keys=1 captures=1 replays=6144 repatches=192 repatch_failures=0 eager_fallbacks=0 nodes=1115 spin_wait_nodes=0 idx_gathers=96
v2 serve spec_graph: spec_graph=1 spec_keys=0 spec_captures=0 spec_replays=0 spec_repatches=0 spec_repatch_failures=0 spec_eager_fallbacks=0 spec_spin_wait_nodes=0
v2 serve spec: ... tap_bytes=0 spec_snap_bytes=0 spec_windows=0
v2 serve draft: mode off vram_mib 0 ... spec_windows 0 spec_rollbacks 0
```

The `graph:` line is character-identical to the ctl's, and every `spec_*` counter is 0.

SPEC ON: the serve-side line was **never printed**, because no board arm ran.  The SPEC-ON evidence on
hand is the probe census (same counters, printed by the probe rather than by serve):

```
sg1  captures=2 replays=12288 repatches=12 repatch_failures=0 eager_fallbacks=0 spin_wait_nodes=0 keys_max=2
sg2  captures=2 replays=64512 repatches=60 repatch_failures=0 eager_fallbacks=0 spin_wait_nodes=0 keys_max=2
sg3  captures=2 replays=13968 repatches=48 repatch_failures=0 eager_fallbacks=0 spin_wait_nodes=0 keys_max=2
```

## Verdict and what is owed

The path works.  On the gated binaries it is bit-identical to the k=1 walk in fp32 (192/192 tokens in
sg1, 1536/1536 in sg2, worst state `rel_L2 0.000e+00`), it rebinds a fresh four-stream cohort onto an
existing key with `captures+0 / repatches+48 / repatch_failures=0`, it never falls back eagerly, it
never emits a spin/wait node, its direct leak counters are `kv 0 pool 0`, and the shipped bf16 default
accepts at 2.574.  The 337 numbers did not move by one count.

It also costs about 30 MiB of driver-retained VRAM per process at 2 keys, which is enough to push the
343 `--dflash2-probe` from PASS (50 MiB) to FAIL (80 MiB) on the same rig.  That is the only registered
clause that fails, and it fails on an instrument the 344 spec did not write.  What is owed is a ruling
on that clause — re-anchor the slack against the two controls, lower `kSpecGraphMaxKeys`, ship
`HYDRAGEN_V2_SPEC_GRAPH` default OFF, or accept the 343 probe regression and re-baseline it — and then
one board cycle for gate 4, which is staged and read-only validated.  A second candidate worth asking
for in M4-3B: one exec per key instead of one per (key, layer), which is where the 0.3 MiB per exec
would go.

## Harness mutations (verbatim disclosure)

- `m4c1_mkcfg.py` is a copy of the banked `/var/tmp/m4b-logs/m4b_mkcfg.py` with three named changes:
  the env passthrough tuple gains `HYDRAGEN_V2_SPEC_GRAPH`; the same tuple gains
  `HYDRAGEN_V2_DECODE_TELE` (without it the board's export never reaches the engine, the same failure
  mode the 334-B2 `ROUTE_PRIOR` note records); and the `split_engine_note` string names 344 instead
  of 343.  Validated read-only before any arm was spent: `m4c1_mkcfg.py --lawcheck g344-c1graph`
  under the Arm B posture, diffed against the banked `strata-iq3xxs-m25-0213-ctx131k-lan-s180-g343-draft50-fix.json`
  — the only deltas are the slug-derived paths, the `exe`, the note string and the two env keys.
- `m4c1_run.sh` is `/var/tmp/m4b-logs/m4b_run.sh` with one `sed`: the mkcfg path.  `diff` proves it
  (`RUN-SH-DELTA-ONLY-MKCFG`).
- `m4c1_board.sh` is the 343 board with the arms rewritten and six named changes, including every arm
  exporting `HYDRAGEN_V2_DECODE_TELE=1` so both paired legs and both bar-bearing arms share the
  posture, and a pre-arm STRAY guard (the frozen rig's `stop_all()` pkills
  `[b]uild-328/hydragen_v2_serve`, a pattern that never matches the m4c1 trees).
- `m4c1_clauses.py` is the 344 clause table, written from the pre-registered line set before the arms
  ran; `m4c1_turns.py` produces the per-turn T1..T4 block and the `v2 tele T=1..8` histogram.
- Probe fixes are commits, not live edits: `9f0c3583`, `d8ffbe8d`, `52e8c1c4`, `fa04002b`, `128fe261`.  No
  script was edited while a runner was executing it.
- **Lock-convention incident, disclosed.** `m4c1_vramctl.sh` took the device with `flock` on
  `~/g9/bench.lock` instead of the registered noclobber convention (create-or-fail, `rm` to release).
  Its own run was clean — it started at 11:18:36, after gate 3 run 2 released, and finished at 11:21 —
  but the `9>` redirect left a 0-byte file behind, and gate 3 run 3's noclobber taker could not create
  the lock from 11:21:42 to 11:30:59 (9 min 17 s idle, no probe running).  The stale file was removed by
  hand at 11:30:59 after `ps` confirmed no `core_test` process was live; gate 3 run 3 then took the lock
  and recorded `serve=e8126b111f173ca22149787f7d99f44f coretest=b6702b933241e41d55d01e4d302ea1d1` at
  lock-take.  A follow-up control (`m4c1_vramctl2.sh`) used `fuser`, which is not installed on the Linux RTX 3080 Ti 12 GB test host, so
  its wait loop would have fallen through and run a probe concurrently with gate 3; it was killed at
  11:29 before starting anything (`vramctl2-status.txt` empty, no probe log written).  Its replacement
  `m4c1_specoff.sh` uses the noclobber convention.
- **Round 2 added one runner and five snapshots, and changed no scorer.**  New:
  `/var/tmp/m4c1-logs/m4c1_r2.sh` (rebuild → gate 1 → gate 2 → gate 3 → board, hard stop before the board on
  any gate FAIL, `DONE-M4C1-R2` / `DONE-M4C1-R2-FAIL` sentinels on both branches; its own body never touches
  the GPU outside the registered runners).  Snapshots taken before the re-runs so round 1 survives:
  `gate1-status-r1.txt`, `ctest-r1.log`, `parity-run-r1.log`, `gate3-status-r3.txt`, `g3-*-run2.log`.
  Round-2 outputs land in `r2-status.txt`, `build-r2.log`, `parity-run-r2.log`, `clauses-r2.txt`,
  `turns-r2.txt`.  `m4c1_gate1.sh`, `m4c1_gate3.sh`, `m4c1_parity.py`, `m4c1_board.sh`, `m4c1_run.sh`,
  `m4c1_clauses.py` and `m4c1_turns.py` were **not** edited in round 2 — in particular the scorer's four
  mis-parameterized pair-arm clauses were left exactly as they scored, because editing a scorer after seeing
  its verdict is the same error as moving a bar.  `m4c1_gate3.sh` truncates `gate3-status.txt` on every run,
  which is why the round-1 text is preserved in this packet rather than only on disk.
- **Lock law in round 2:** every GPU run took the registered noclobber `~/g9/bench.lock` (board arm take at
  `m4c1_run.sh`, release `rm -f $LOCK` at line 361; `m4c1_gate3.sh` create-or-fail), each arm recorded
  `serve=35836e410dfed1aeb3e96d19a795f2b9 coretest=5813b71fea77608e82e112bfba94c3b7` at lock-take, and no
  round-2 runner uses `flock` or `fuser`.

- **Round 3 scorer clone (zero GPU).**  Per `msg_43d2ff67e7da` the clause table was corrected and re-scored
  from the banked round-2 logs.  `m4c1_clauses.py` (md5 `3c842a3684f588914feee5d110433111`) was **not** edited;
  the corrected scorer is the clone `m4c1_clauses_r3.py` with a NAMED CHANGES header, and its output is
  `clauses-r3.txt`.  Four amended clauses (pair-arm clause set, Arm A C4 variance-accept, C1 dec 69.0,
  live_slots 2950) plus one disclosed integrity fix (the `PAIR` rows carried a raw bool and could never count
  as a binding FAIL).  No arm, probe or build was run in round 3: the four arm artifacts still carry mtimes
  12:33 / 12:35 / 12:37 / 12:42 and `~/g9/bench.lock` was never taken.

## Telemetry index

| artifact | path |
|---|---|
| gate 1 | `/var/tmp/m4c1-logs/{gate1-status.txt,ctest.log,unit-cand.log}` (round 1: `gate1-status-r1.txt`, `ctest-r1.log`) |
| gate 2 | `/var/tmp/m4c1-logs/{parity-run-r2.log,parity/*.json}` (round 1: `parity-run-r1.log`) |
| gate 3 | `/var/tmp/m4c1-logs/{gate3-status.txt,g3-sg1.log,g3-sg2.log,g3-sg3.log}` (round 1: `gate3-status-r3.txt`, `g3-sg{1,2,3}-run2.log`) |
| VRAM control | `/var/tmp/m4c1-logs/{vramctl-status.txt,vramctl-build-m4c1ctl.log,vramctl-build-m4c1.log,specoff-status.txt,specoff-cand.log}` |
| gate 4 arms | `/var/tmp/opt328/g344-*.out`, `/var/tmp/opt328/logs/strata-g344-*-fix.log(.boot)`, `/var/tmp/opt328/traces-g344-*-fix.jsonl`, board log `/var/tmp/m4c1-logs/status-m4c1-board.txt`, driver `/var/tmp/m4c1-logs/r2-driver.log` |
| gate 4 scoring | round 2 `/var/tmp/m4c1-logs/{clauses-r2.txt,turns-r2.txt}` (scorer `m4c1_clauses.py`, verdict FAIL); round 3 `/var/tmp/m4c1-logs/clauses-r3.txt` (scorer `m4c1_clauses_r3.py`, verdict PASS, 0 binding FAIL, 5 REPORT rows) |
| builds | `/var/tmp/m4c1-logs/{build-sentinel.txt,build-m4c1*.log,build-r2.log}` |
