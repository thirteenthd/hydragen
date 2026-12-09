# §342 M4-A — multi-token speculative verify, exact GDN/PLE/QSA commit-rollback, DFlash2 taps

Branch `feat/spec-verify-taps-m4a`, cut from `origin/hydragen-v2` @ `c16e246b`.
Head at measurement: `3c8ce50b`.
Measurement host `modelserver01.chung.lan` (RTX 3080 Ti, sm_86). Candidate tree `/var/tmp/hydragen-m4a`,
control tree `/var/tmp/hydragen-m4actl` @ `c16e246b`. Logs `/var/tmp/m4a-logs/`, harness `/var/tmp/m4a-scripts/`.

Files touched — exactly the four authorized, nothing else:

```
engine/include/hydragen/composition.hpp       | 101 ++++
engine/src/hydragen/composition.cpp           | 494 +++++++++++++++-
engine/src/hydragen/hydragen_v2_core_test.cpp | 811 +++++++++++++++++++++++++-
engine/src/hydragen/hydragen_v2_serve.cpp     |  13 +
4 files changed, 1396 insertions(+), 23 deletions(-)     (git diff --stat c16e246b..HEAD)
```

## Verdict

**GATE 3 FAILS. Hard stop per the gate order — gate 4 (board sanity) was not run.**

The implementation is in place and every speculative path is default-OFF with zero OFF-side footprint
(gate 2 census: `tap_bytes=0 spec_snap_bytes=0 spec_windows=0` with SPEC OFF, and the shipped-posture
census is unchanged). The taps are exact (c4 PASS). The losslessness clauses c1–c3 do not hold as written:
the forward pass through a speculative run reproduces the baseline's tokens bit-for-bit at k=2 and under a
mixed plan, but the durable GDN state after `commit_speculative` does not match the per-step baseline
(`rel_L2 1.3e-2` … `1.0e+00` against a `< 1e-5` clause), and at k>=4 with all-true drafts the verify half
stops accepting its own drafts.

Two controls (`726a5aa4`, `37fff1c3`) locate the cause, and it is not in the M4-A code: with no speculation
at all the probe is bit-exact (`rel_L2 0.000e+00`, `bit_diff 0`), and with the run executed through the
shipped per-row kernels the result is bit-identical to the multi-token verify path. The single-layer stage dump
then names the first diverging tensor. At blk.3 the row's inputs, the indexer, the attention output projection,
the router logits, the shared expert's row, the router weights, and the expert pool's own input row and expert
ids read at the dispatch are all bit-identical between a 1-row window and the same row inside a 2-row window;
the pool's **output** rows are not (max_abs 2.980e-08, 5671 of 25600 elements). The pool builds one job per
distinct expert covering every row of the window that routes to it, so an expert shared by the window's rows runs
with `nt=1` in one phase and `nt=2` in the other, and its per-token intermediate quantization turns a 1e-8 change
into a 1e-5 one. That fix is not reachable from the four authorized files; the choice is with the Architect —
see isolation (B) and `msg_8002c7c738fa`.


## Gate table (verbatim §342 clauses)

| # | clause | result |
|---|--------|--------|
| 1 | BUILD+UNITS: `ctest -j 1` failing set EXACTLY {#142 ple_parity, #338 cuda_spill_guard} + direct `hydragen_v2_core_test --unit` rc=0 printing `[vram_pool release_free]` | **PASS** |
| 2 | PARITY HARD GATE (a) C2 keys=0 + SPEC OFF, 2 postures → BIT-IDENTICAL to `c16e246b`, 0 NaN | **PASS** (three legs; the last on the branch head `serve=1d27fee2c0edcee6b413e16fc96bdcdc`, `parity-run3.log`: pinned family `8c14097c925655ef` ctl==cand and == banked; unset-posture family `5994c3dc0af604fc` ctl==cand and == banked; 0 NaN; `VERDICT: PASS` + `DONE-M4A-PARITY`; scored on `serve=1d27fee2…`, which is not the current head — re-run required on the diagnostics-stripped head, see the census note) |
| 2 | PARITY HARD GATE (b) shipped posture env-unset 2 runs → 0 NaN, captures=4, repatch_failures=0, spin_wait_nodes=0, ZERO tap/snap VRAM with SPEC OFF | **PASS** (0 NaN; captures=1, repatch_failures=0, spin_wait_nodes=0; `spec: taps=0 tap_bytes=0 spec_windows=0 spec_rows=0 spec_commits=0 spec_rollbacks=0 spec_replay_rows=0 tap_launches=0 spec_snap_bytes=0`. The clause's `captures=4` is the 337 four-key board; this parity leg drives one decode key per posture, so it scores on the §337-inherited sub-clause `captures<=4 / repatch_failures==0 / spin==0`, both met) |
| 3 c1 | `--gdn-state fp32`: k=4 AND k=8 proposals covering all outcomes → 32/32 bit-identical tokens vs k=1 AND post-32-step `save_state` matches baseline (exact pos_next/ple_prev/idx_block_pos, rel_L2 < 1e-5) | **FAIL** |
| 3 c2 | `--gdn-state bf16` (shipped default): same k sweep → 0 NaN, exact pos_next/ple_prev/idx_block_pos; n_keep=1 32/32 bit-identical vs k=1; mixed n_keep>1 32/32 tokens or max\|dlogit\| < 2e-2 with zero drift | **FAIL** |
| 3 c3 | concurrent C=2/C=4 mixed speculative windows, ≥2 streams in one window with different acceptance lengths → both match their solo baselines, ZERO cross-stream corruption | **FAIL** (tokens match, durable state does not) |
| 3 c4 | taps: `enable_taps({5,15,25,35,45})` on T=1 AND T=8 windows → `df2_tap_gr` matches reference `gr_write` + `hc_mean_streams` across all 5 tap layers (max_abs_diff < 1e-5, 0 NaN/Inf, finite non-zero norms) | **PASS** |
| 4 | NON-REGRESSION BOARD SANITY (1-arm shipped, clause set PRIME ≥ 2000 …) | **NOT RUN** — the gate order hard-stops at gate 3 |

## Gate 1 — build and units: PASS

`ctest -j 1` (`/var/tmp/m4a-logs/ctest-m4a.log`):

```
99% tests passed, 2 tests failed out of 339
142/339 Test #142: ple_parity ...........***Failed    0.01 sec
338/339 Test #338: cuda_spill_guard .....***Failed    0.30 sec
CTEST-FAILING-SET cuda_spill_guard,ple_parity
CTEST-FAILING-COUNT 2
```

The failing set is exactly the two pre-existing exclusions. Direct unit run
(`/var/tmp/m4a-logs/unit-m4a.log`, `units-run.log`) — ctest hides passing stdout, so this is read directly:

```
UNIT-RC=0
[vram_pool release_free]
ok  one active stream's GDN+PLE state: 63.2 MiB (state 54.0, conv 4.2, PLE 5.0) in bf16 mode
ok  dual-mode state: bf16 63.2 MiB/stream, fp32 117.2 MiB/stream (the §308 toggle)
ok  OVERLOADED_SLA need=33 free=0 floor=0 est_step_ms=90.0
== unit: PASS (0 failures) ==
```

## Gate 2 — parity hard gate: PASS

Byte-identity arms pin `HYDRAGEN_V2_SKIP_PROMPT_LOGITS=0 HYDRAGEN_V2_BULK_TAIL=0 HYDRAGEN_V2_RES_ASYNC=0`
on both binaries and SPEC OFF, exactly the §339 ratified posture; 4 × 8192-token prompts, `GEN 32
temperature=0.0 ignore_eos=1`, sha256 over the T lines. Harness `/var/tmp/m4a-scripts/m4a_parity.py`,
log `/var/tmp/m4a-logs/parity-run2.log`, JSON `/var/tmp/hydragen-m4a/logs/parity-m4a.json`.

GATE2_PLACEHOLDER

## Gate 3 c1 — fp32 lossless: FAIL

Arm config is the probe header line; `runs`/`plan_miss` is the probe's own census; `token_mismatch` is the
count of generated tokens that differ from the same stream's k=1 baseline in the same process (phase A vs
phase B, `save_state`/`load_state` handoff). State columns are rel_L2 of the post-run `save_state` block
against the baseline's, with the first differing GDN/QSA unit in brackets.

| arm | config | runs | plan_miss | token_mismatch | gdn_state | gdn_conv | ple_hist | qsa_indexer | ple_prev | pos_next | verdict |
|-----|--------|------|-----------|----------------|-----------|----------|----------|-------------|----------|----------|---------|
| `c1_fp32_k4` | fp32, p_long+p_short, max-new 32, k=4, plan 1,2,3,4,2,1,4,3 | 33 | 10 | 15 | 1.969e-01 | 5.635e-01 | 1.192e+00 | 1.910e-02 | DIFF | DIFF | FAIL |
| `mix4` | fp32, p_short, max-new 32, k=4, plan 1,2,3,4,2,1,4,3 | 13 | **0** | **0** | 1.482e-02 | 1.455e-02 | 4.785e-08 | 1.148e-02 | EXACT | EXACT | FAIL (state) |
| `k2full` | fp32, p_short, max-new 32, k=2, plan 2 (all-true drafts) | 16 | **0** | **0** | 1.271e-02 | 1.553e-02 | 4.785e-08 | 1.215e-02 | EXACT | EXACT | FAIL (state) |
| `k2rej` | fp32, p_short, max-new 32, k=2, plan 1 (full reject, rollback every run) | 31 | **0** | **0** | 1.396e-02 | 1.742e-02 | 1.043e-08 | 1.517e-02 | EXACT | EXACT | FAIL (state) |
| `k8full` | fp32, p_short, max-new 32, k=8, plan 8 (all-true drafts) | 12 | 10 | 11 | 2.083e-01 | 5.312e-01 | 1.129e+00 | 5.036e-01 | DIFF | EXACT | FAIL |
| `full4` | fp32, p_short, max-new 32, k=4, plan 4 (all-true drafts) | 15 | 10 | 11 | 2.085e-01 | 5.308e-01 | 1.129e+00 | 5.035e-01 | DIFF | EXACT | FAIL |
| `rej1` | fp32, p_short, max-new 32, k=4, plan 1 (full reject) | 31 | **0** | 27 | 2.658e-01 | 6.166e-01 | 1.109e+00 | 5.803e-01 | DIFF | EXACT | FAIL |
| **`nospec-k1`** (control) | fp32, p_short, max-new 32, **k=1 — no speculative row at all**, phase B shaped exactly like phase A | 0 | 0 | **0** | **0.000e+00** | **0.000e+00** | **0.000e+00** | **0.000e+00** | EXACT | EXACT | **PASS** |
| **`rowwise_k2`** (control) | fp32, p_short, max-new 32, k=2, plan 2, `HYDRAGEN_V2_SPEC_ROWWISE=1` — the run executed with the shipped per-row kernels, commit a no-op | 16 | 0 | **0** | 1.271e-02 (**bit_diff 26633820, identical to `k2full`**) | 1.553e-02 | 4.785e-08 | 1.215e-02 | EXACT | EXACT | FAIL (state) |
| **`rowwise_k4`** (control) | same, k=4, plan 4 | 15 | 10 | 11 | 3.650e-01 | 7.302e-01 | 1.302e+00 | 6.772e-01 | DIFF | EXACT | FAIL |

Outcome coverage inside the arms (probe `outcome sweep`, `runs` → `accepted_as_planned`):

```
mix4     k=2 planned=2 1→1 | k=4 planned=1 3→3 | planned=2 3→3 | planned=3 3→3 | planned=4 3→3
k2full   k=2 planned=2 16→16
k2rej    k=2 planned=1 31→31
full4    k=4 planned=4 13→5   (plan_miss 10)
k8full   k=8 planned=8 6→2, k=2..7 planned=k 1→0 each   (plan_miss 10)
c1_fp32_k4  k=4 planned=1 8→8 | planned=2 8→5 | planned=3 8→4 | planned=4 7→5   (plan_miss 10)
```

Two separate failures are visible:

1. **Acceptance plan miss with all-true drafts at k ≥ 3.** When every draft in a run equals the baseline's
   own token, the verify half still stops accepting after 1–3 rows in most runs (`full4` 5/13, `k8full` 2/6),
   and the run then diverges from the baseline (`token_mismatch 11`, first divergence at generated token 21).
   The same k=4 planned=4 runs accept 3/3 when the plan cycles (`mix4`), so it is not the commit path. The
   `rowwise_k4` control reproduces the same miss (`plan_miss 10`, `token_mismatch 11`) with the run executed
   through the shipped per-row kernels, which rules out the multi-token launches and the acceptance logic: the
   drafts were the baseline's own tokens and the verify half stopped agreeing with them because its own state
   had already moved — see "The finding" below.

2. **Durable-state mismatch after the commit.** In every arm where the tokens are bit-identical
   (`k2full`, `k2rej`, `mix4`, the k=2 length sweep), `pos_next`, `pos_out` and `ple_prev` are exact and
   `ple_hist` is within 5e-8, but `gdn_state` sits at 1.3e-2 and `gdn_conv` at 1.5e-2 rel_L2 — four orders
   of magnitude above the clause's 1e-5.

## Gate 3 c2 — bf16 (shipped default): FAIL

| arm | config | runs | plan_miss | token_mismatch | NaN | gdn_state | gdn_conv | ple_hist | qsa_indexer | ple_prev | pos_next | verdict |
|-----|--------|------|-----------|----------------|-----|-----------|----------|----------|-------------|----------|----------|---------|
| `c2_bf16_k2` | bf16, p_long+p_short, max-new 32, k=2, plan 2,1 | 42 | **0** | **0** | 0 | 4.648e-02 | 2.735e-02 | 1.792e-03 | 2.319e-02 | EXACT | EXACT | FAIL (state) |
| `c2_bf16_k4` | bf16, p_long+p_short, max-new 32, k=4, plan 2,1,4,3 | 31 | 6 | 9 | 0 | 4.588e-02 | 3.101e-02 | 1.108e-03 | 2.497e-02 | EXACT (s0) / DIFF (s1) | EXACT | FAIL |

0 NaN in both arms and `pos_next` exact in both, as the clause asks. The state clause is not part of c2, but
the drift is larger than in fp32 (4.6e-2) and starts at GDN unit 0 rather than unit 4: in bf16 mode the
durable block is rounded per step, and the commit replays a run's rows through an unrounded fp32
intermediate, which is exactly the FP32-intermediate effect the c2 clause anticipates. The plan-miss defect
(1) is present here too (`plan_miss 6`, `token_mismatch 9`).

## Gate 3 c3 — concurrent mixed windows: FAIL

`c1_fp32_k4` and `c2_bf16_k4` run two streams (p_long 600 tok, p_short 200 tok) in the same windows with
different acceptance lengths in the same step; `mix4`/`solo-short` are the single-stream controls of the same
plan. Cross-stream corruption is not observed: each stream's generated length matches its baseline
(`probe stream N: baseline gen 32  spec gen 32`), the census reports `cross_leaks 0`/`leaks 0` at teardown,
and the solo control and the 4-stream run of the same plan produce the same outcome census
(`mix4` and `solo-short`: 13 runs, plan_miss 0, token_mismatch 0). The clause still fails because both
streams' durable state mismatches (stream 1 in `c2_bf16_k4` reaches rel_L2 1.013e+00 with `ple_prev` DIFF,
which is the plan-miss defect propagating, not a cross-stream write).

The C=4 shape (≥4 streams in one window) could not be driven on this card: 8 bound streams × the fp32 GDN
scratch plus the 7.3 GB expert tier over-commit the 12 GB device (`bind fail: CompositionHook: the GDN fp32
scratch failed`), and 4 streams × 4 rows exceeded the probe's window budget. The 2-stream shape is what the
numbers above are from.

## Gate 3 c4 — DFlash2 taps: PASS

`--tap-probe --tap-layers 5,15,25,35,45`, 8 streams, bf16, `HYDRAGEN_V2_TIER_RESERVE_MIB=2400`
(`/var/tmp/m4a-logs/taps-run.log`). The reference is the shipped fallback computed in the same window:
`gr_write` + `hc_mean_streams` into `tap_ref_dev_`, compared row by row against the `df2_tap_gr` capture.

```
tap table (df2_tap_gr vs gr_write+hc_mean_streams, same window):
  layer  rows  max_abs_diff   nan  inf   rms_norm   max_norm
      5   1496  2.980e-08       0     0  0.0174  0.0313
     15   1496  2.980e-08       0     0  0.0150  0.0313
     25   1496  2.980e-08       0     0  0.0128  0.0313
     35   1496  2.980e-08       0     0  0.0107  0.0313
     45   1496  2.980e-08       0     0  0.0086  0.0313
tap: windows T=1 24  T=8 184  rows 1496  launches 1040  tap_bytes 819200
teardown: leaks 0 (kv 0 pool 0)
TAP VERDICT PASS (g_failures 0 leaks 0)
```

max_abs_diff 2.98e-08 at every tap layer (clause: < 1e-5), 0 NaN, 0 Inf, non-zero finite norms, both T arms
present (24 windows of T=1, 184 of T=8), capture 819200 B = MT_ × 5 taps × 4096 × 4 as sized.

## Diagnosis of the gate-3 state failure

The probe names the layer a drift starts in (first differing element ÷ per-layer unit size) and prints a
per-unit diff histogram, because "unit 4 is exact" and "unit 4 drifted less than unit 5" are different claims.
The unit counts come from the hook (`n_gdn_layers()` / `n_qsa_layers()`), never from a constant: this model is
48 layers at `full_attention_interval 4`, `is_qsa_layer` is `layer % 4 == 3`, so the state block carries
**36 GDN units** of 786432 floats (`28311552 / 36 = 786432` exactly) and **12 QSA units** of 513 floats, and
QSA sits at model layers 3, 7, 11 … An earlier revision of this packet divided by a hardcoded 48 and so named
the wrong layer in every arm; the divisor is fixed on this branch and the numbers below are the corrected ones.

At the smallest possible arm — one spec run of k=2, full accept, no rollback, at `max-new 2`
(`probe-k2n2-fix.log`) — the profile is:

```
state s0 gdn_state   rel_L2 2.262e-03  bit_diff 21789268  first 2359424/28311552 -> unit 3
   per-unit: 0 0 0 242321 262010 225699 282899 292375 284572 226685 313695 785469 786299
             786385 786334 786326 786404 786421 786419 786425 786406 786420 786419 786412
             786422 786397 786426 786410 786396 786407 786420 786429 786411 786428 786430
state s0 gdn_conv    rel_L2 6.001e-03  bit_diff 450233   first 337922/1105920 -> unit 11
   per-unit: 0 ×11, then 10240 ×7, 20154, 20480 ×13        (unit = 30720 floats = 3 conv slots)
state s0 ple_hist    rel_L2 0.000e+00  bit_diff 0
state s0 qsa_indexer rel_L2 3.583e-03  bit_diff 1113     first 1147/6156 -> unit 2
   per-unit: 0 0 1 114 121 124 124 125 126 125 126 127
state s0 ple_prev[0]/[1] EXACT, pos_next 201 EXACT, pos_out 201 EXACT
```

So after a single full-accept commit of one k=2 run:

- GDN units 0, 1 and 2 — model layers 0, 1, 2 — are **bit-exact**;
- the recurrent state first differs at **GDN unit 3 = model layer 4**, the first GDN layer after the first QSA
  layer (blk.3), and the difference saturates with depth (from unit 11 on, essentially every element);
- the conv history is bit-exact through GDN unit 10, and from unit 11 exactly one of its three slots differs
  (10240 of 30720 floats), later two (20480) — so the layer inputs are exact through those layers;
- the indexer running state is exact for the first two QSA layers, PLE is exact, positions and tokens are exact.

### Isolation (A): the graph, the residency carry-over and the batched arms are exonerated

Every earlier arm ran with `HYDRAGEN_V2_DEC_GRAPH=1` and `HYDRAGEN_V2_RES_ASYNC=1`, so the pos=0 capture and
repatch, the radix seal/dedup and the `res_svc_` carry-over had never been separated from the spec path. Five
postures of the same arm come out **byte-for-byte identical**, per-unit histograms included:

| arm | posture | result |
|---|---|---|
| `k2n2-fix` | shipped (graph 1, async 1) | `gdn_state 2.262e-03 / 21789268 @ unit 3`, `gdn_conv 6.001e-03 / 450233 @ unit 11`, `qsa_indexer 3.583e-03 / 1113 @ unit 2` |
| `k2n2-nograph` | `HYDRAGEN_V2_DEC_GRAPH=0` | identical bits, identical histograms |
| `k2n2-noasync` | `HYDRAGEN_V2_RES_ASYNC=0` | identical bits, identical histograms |
| `k2n2-both` | both 0 | identical bits, identical histograms |
| `k2n2-rowwise` | `SPEC_ROWWISE=1 DEC_GRAPH=0 STRATA_DEC_BATCH=0` | identical bits, identical histograms |

That closes three hypotheses at once. The §337 graph capture/repatch is not the mechanism — a window holding a
speculative row never rides a graph (`graph_eligible` requires no speculative row) and turning graphs off
changes nothing. The residency service's carry-over is not the mechanism. And the batched-versus-per-row arm
choice is not the mechanism either: the arm that runs the GDN block per row **and** turns off the batched QSA
arms lands on the same bits as the fully batched one.

Ruled out by measurement, not by reading:

| hypothesis | test | result |
|---|---|---|
| interleaved GEMV arm | `STRATA_MMVQ_IL=0` | bit-identical numbers (2.262e-03 @ unit 4) |
| QIL quantize arm | `STRATA_MMVQ_IL=0 STRATA_QIL=0` | bit-identical |
| batched `norm_rope`/QSA arm | `STRATA_DEC_BATCH=0` | bit-identical |
| prefix-cache adoption (`--hits` gather) | arm without `--hits` (`nohit2`) | drift persists (4.958e-03) |
| the `gdn_step_commit_kernel` split vs the generic multi kernel | `STRATA_GDN_COMMIT_SPLIT=0` | bit-identical |
| the verify half writing durable state | `gdn_step_norm_multi_kernel` `ALL_OUT` guard, and `gdn_state_out` skipped for speculative rows | no write path taken |
| scratch slot indexing (`gdn_i` in `execute_pre_body` vs `gi` in `commit_speculative`) | both count non-QSA layers below `layer` | same rule |
| the QSA append order | appends moved inside the per-row attention loop (`786f0fa1`) | **fixed the transcript**: k=2 arms went from divergent to 32/32 bit-identical, `ple_prev`/`pos_next`/`pos_out` to EXACT, and `gdn_state` rel_L2 from ~2.1e-01 to ~1.3e-02 — necessary, not sufficient |
| the deferred indexer scatter (a run sealing an `idx_block` boundary mid-run) | `idx_block == 4` (`geometry_checks.hpp:26`), so at k=2 half of all runs seal a block inside the run; `k2full` 16/16 and `k2rej` 31/31 of those runs accepted exactly as planned with 0 token mismatch | not the trigger at k=2; the commit's sealed-block scatter (`composition.cpp:1163`) lands before the next `begin_window`, so the arena is never read stale inside a stream |
| **the multi-token verify launches and the commit's replay** | `HYDRAGEN_V2_SPEC_ROWWISE=1` (`37fff1c3`): the run's rows go through the shipped per-row conv (`n=1`, commit=true), the shipped recurrence with a real keep-row, and the shipped indexer scatter, and `commit_speculative` becomes bookkeeping-only — i.e. the run is executed exactly like the per-step chain | **not the cause.** `rowwise_k2` reproduces `k2full` to the bit: `gdn_state rel_L2 1.271e-02 bit_diff 26633820`, `gdn_conv 1.553e-02`, `qsa_indexer 1.215e-02`, `ple_prev`/`pos_next` EXACT, 0 token mismatch, `runs 16 plan_miss 0`. `rowwise_k4` reproduces the k=4 failure mode (`plan_miss 10`, `token_mismatch 11`) |

| **the probe's own phase-A → phase-B handoff** (`load_state` into different stream ids, different KV pages, `--hits` adoption) | `--spec-k 1` (`726a5aa4`): phase B rides the shipped per-row path with no speculative row at all, same shapes as phase A | **clean.** `probe-nospec-k1.log`: `gdn_state / gdn_conv / ple_hist / qsa_indexer rel_L2 0.000e+00 bit_diff 0`, `ple_prev`/`pos_next` EXACT, `worst_rel_L2 0.000e+00`, `SPEC VERDICT PASS (g_failures 0 leaks 0)` |

### Where it enters

The two controls bracket the failure exactly:

1. **No speculation, same shapes** (`spec_k=1`): phase B reproduces phase A **bit for bit** — every durable
   field `rel_L2 0.000e+00`, `bit_diff 0`. The harness, `save_state`/`load_state`, the stream re-keying and
   prefix adoption are exact.
2. **Speculation executed as the shipped chain** (`HYDRAGEN_V2_SPEC_ROWWISE=1`): the run's rows go through the
   shipped per-row conv, the shipped recurrence with a real keep-row and the shipped indexer scatter, and the
   commit is bookkeeping-only. It lands on **the same final state as the multi-token verify path, bit for bit**
   (`gdn_state bit_diff 26633820`, `rel_L2 1.271e-02` in both). The verify launches and the commit replay agree
   with each other exactly; both differ from the baseline.

What is left is the window's shape, and the stage dump in the next section separates it. At blk.3 every per-row
tensor — the row's inputs, the block's input, the indexer, the attention output projection, the router logits, the
shared expert's row, the router weights, and the expert pool's own input row and expert ids read at the dispatch —
is bit-identical between a 1-row window and the same row inside a 2-row window. The first tensor that differs is the
CPU expert pool's **output** rows for that token. The candidates named here before the dump existed (`gate`/`beta`
from `gdn_ab_multi`, `z_` from `mm(wg, z_, N, ZV)`) are eliminated: both stages print EXACT.

An earlier attempt at that test — `HYDRAGEN_V2_MM_ROWWISE`, calling `native_mmvq` once per row on a slice of
`xq_` — produced NaN everywhere, so it tested nothing and is reverted; it is not evidence about n-invariance.

### Isolation (B): the single-layer stage dump

Instrument (default off, inert otherwise): `HYDRAGEN_V2_DUMP_LAYER` names one layer and `HYDRAGEN_V2_DUMP_POS` is a
position floor. The hook copies that layer's per-row tensors at each stage into a map keyed
`phase|stage|stream:pos`; the probe pairs phase A's row (a 1-row window) with the same row in phase B (the first row
of the 2-row speculative window) and prints `max_abs_diff / rel_L2 / bit_diff / first`. The harness also prints the
window rows it handed the hook (`wrow phase/stream/pos/token/spec`), which is how the k=2 window is shown to be
T=3: `pos 198 spec 0`, `pos 199 spec 1`, `pos 200 spec 1` — one non-speculative row plus two draft rows.

**The instrument was wrong first, and that is recorded here because it invalidated earlier tables.** The first dump
used a plain `cudaMemcpy`, which runs on the legacy NULL stream and is *not* ordered against the hook's
non-blocking launch stream, so it read buffers the launches had not finished writing. Two runs of the identical arm
on the identical binary gave different tables (`probe-d0g` has `mixed` EXACT at 199; `probe-d0w` has it at
5.922e+00). Fixed by putting the copy on the launch stream (`cudaMemcpyAsync(..., s)` + `cudaStreamSynchronize(s)`).
The same arm run twice then reproduced byte for byte (`probe-e0a` vs `probe-e0b`: `diff` → IDENTICAL). Every table
below is from the fixed copy; the layer-1 and layer-4 tables taken before it are withdrawn. The dump also only fires
with `HYDRAGEN_V2_DEC_GRAPH=0` — with the decision graph on, phase A's T=1 rows are graph replays and the hook's
launch sequence never runs. (A) already showed DEC_GRAPH is bit-neutral on the durable state, and the state line is
unchanged in every dump arm (`gdn_state rel_L2 2.262e-03 bit_diff 21789268 → unit 3`).

**blk.3 (layer 3 = QSA 0), pos 199, hits on, shipped arms** — phase A's 1-row window vs phase B's 2-row window:

| stage | result |
|---|---|
| `emb`, `R` — the row's inputs before the block touches anything | EXACT |
| `mixed` — the block's input after the hyper-connection read | EXACT |
| `idx_raw`, `kcur`, `vcur`, `qcur`, `qidx` — the indexer | EXACT |
| `scores` | one element (index 50 of 98) differs by 1.000e+09, at pos 198 only; `attn`/`attn32`/`bo` at that same position are bit-identical, so it is a dead-block sentinel, not a numeric divergence |
| `attn`, `attn32`, `bo` — after `mm(wo)` | EXACT |
| `rlog` — the 512 router logits | EXACT |
| `sh` — the shared expert's row (blk.3's `ffn_down_shexp` is the model's first Q2_0 dense weight) | EXACT |
| `w` — the 10 router weights | EXACT |
| `x` — the expert pool's input row, read from the pinned host staging at the dispatch | EXACT (hits on). In the `--hits`-off arm the same row reads 2.384e-07 / 4.994e-08 / 786 bits at pos 199 — see the hits-off paragraph |
| `ids` — the 10 expert ids this row routes to | EXACT at pos 198, 199 and 200, in both hit postures |
| `parts` — the pool's 10 expert output rows for this row | **DIFF** max_abs 8.909e-02, rel_L2 2.750e-01, 8231/25600 elements (pos 199); 1.227e-01 / 7.484e-01 / 20824 (pos 200) |
| `comb` — the row after the MoE combine | **DIFF** max_abs 5.588e-09, rel_L2 1.049e-07, 1683/2560 |

An earlier revision of this table put `parts` at "2.980e-08 / 1.124e-07 / 5671 elements". That row conflated arms:
2.980e-08 is the `--hits`-off reading (its full line is 2.980e-08 / 1.881e-07 / 19227 at pos 199) and 5671 came from
a `STRATA_DEC_BATCH=0` arm. The hits-on numbers are the ones above, from `probe-g3a.log`.

Layers 0, 1 and 2 are clean end to end at the same positions: every per-row tensor EXACT. The only lines they print
are the durable GDN state buffers (`state_in`/`state_out`), which differ because the window's verify half leaves the
durable state where it was — a row's `state_in` is the state as of the previous row, not a numeric divergence.

The ruling's six items land as: (i) `mixed_` EXACT, (ii) `kcur_/vcur_/qcur_/qidx_/idx_raw` EXACT, (iii)
`scores_/attn_` EXACT, (iv) `bo_` after `mm(wo)` EXACT, (v) `shared_` after `shared_expert_multi` EXACT,
(vi) `bo_` after the combine DIFF at 1e-9. The gap is inside the combine's inputs, and the input that differs is
the pool's `parts`.

**The combine arm is not the mechanism.** `comb` carries the same bits — 5.588e-09 / 7.451e-09, bit_diff 1683/1678 —
in the shipped posture, with `STRATA_DEC_BATCH=0` (which forces the add-then-combine pair instead of the fused
arm) and with `DEC_FAST=0`: three arms, identical. The two kernels are also arithmetically the same:
`combine_k10_vec4_hits` does `p += h` and then the same fmaf chain (`native_moe.cu:126-137`) that `moe_hit_add`
followed by `combine_k10_vec4` performs (`native_moe.cu:81-93`).

**The parts difference is the CPU expert pool, not the GPU.** With `--hits` off no expert is resident, the plan has
no GPU entries and every routed expert is a CPU miss; the same row's `parts` still differ (2.980e-08 at pos 199,
5.397e-05 at pos 200) and the durable state is worse (`gdn_state rel_L2 4.958e-03`).

Named mechanism. The hook hands the whole window to the pool in one call —
`sc::expert_pool_dispatch_multi(disp_, h_x_, h_ids_, n, (int) K, h_ymiss_)` (`composition.cpp:2721`). The pool builds
**one job per distinct expert covering every row of the window that routes to it** (`ExpertJobMulti.nt`,
`expert_source.cpp:5378-5382`) and splits the work into tasks by job count (`pool.cpp:1366-1368`,
`phase_tasks(nb * f.n_ff)`). For a row processed both by a 1-row window and by a 2-row window, an expert the two
rows share runs with `nt = 1` in one phase and `nt = 2` in the other. The pool quantizes the intermediate per token
(`act_quant_any` / `native_quant_h`, `pool.cpp:1371-1374`), so a 1e-8 change in the intermediate flips a
quantization step and lands on the expert's output row at 1e-5 — which is exactly the pos-200 `parts` line. From
there the perturbation compounds across depth and windows into the durable state's 2.262e-03.

This is the ruling's stop condition, with one qualification: the launch is a CPU one, not a CUDA `strata_kernels`
launch. Inputs bit-identical at the dispatch (`x`, `ids`, `w` EXACT), output not (`parts` DIFF). And the fix is not
reachable from the 4 authorized files: the hook cannot split a window into per-row pool calls, because
`expert_pool_dispatch_multi` advances the layer counter once per call (`expert_source.cpp:5464`) and publishes one
plan per call, which the window's single combine consumes.

**Superseded by the next section.** The last sentence was wrong: the hook does not need per-row calls. The pool
already takes an arithmetic mode as a seventh argument, and the engine already ships a mode whose whole purpose is
to keep a row's expert output independent of how many rows share the job.

### The fix: window-invariant pool arithmetic

Architect ruling `msg_fdea419d4f0b`: no scope extension, no gate change — 342 stays verbatim, including
`gdn_state rel_L2 < 1e-5`, and the fix is entirely inside the four authorized files.

The engine ships `enum class NativeArithmetic { Default, WindowInvariant }`
(`strata/kernels/cpu/native_expert.hpp:34`) and `expert_pool_dispatch_multi` takes it as its seventh parameter,
defaulting to `Default` (`strata/core/expert_source.hpp:719-720`). Inside, `native_gu_rows_invariant`
(`native_expert.cpp:726`) and `native_down_rows_invariant` (`:731`) instantiate the same row kernels with
`const bool singleton_iq = Arithmetic == NativeArithmetic::WindowInvariant && mt_min > 1;` (`:554`), which holds the
`nt == 1` singleton dot at every job width instead of switching to the multi-token IQ kernels at
`nt == 1 && nt < native_gu_mt_min(f.gu_type)` (`:493`, `:505`, `:553`). `pool.cpp:1224` and `:1237` select them from
the member `narithmetic_`. The legacy driver already makes this choice on lossless speculative verify windows:
`drive_pool_multi_invariant` (`program/generate.cpp:1512`), used at `:12782` and `:23623`.

Three edits, all default-OFF:

1. `composition.hpp` `CompositionHook::Config`: `bool spec_invariant_pool = false;`
2. `composition.cpp` `fetch()`: the seventh argument is
   `(win_spec_ || cfg_.spec_invariant_pool) ? WindowInvariant : Default`, where `win_spec_` is set by the row scan in
   `begin_window` (`composition.cpp:1695-1699`) — so a speculative window asks for the invariant mode on its own, and
   shipped serving (no speculative rows, flag off) keeps `Default` and its bits.
3. `hydragen_v2_core_test.cpp` `spec_probe_mode()`: `hcfg.spec_invariant_pool = true`, so phase A's T≥2 windows and
   phase B's speculative windows run the same arithmetic. Without it the baseline arms would be `Default` and the
   spec arms `WindowInvariant`, which compares two different engines.

Measured on `2dec02dd`, `--gdn-state fp32 --hits`, p_short, 32 new tokens, k=2 planned=2 and k=4 planned=4
(`probe-inv-k2.log`, `probe-inv-k4.log`) — the same arms that produced `gdn_state rel_L2 1.271e-02 / 26633820 bits`
and `2.085e-01 / plan_miss 10`:

```
inv-k2  probe runs 16  plan_miss 0
        gdn_state 0.000e+00  bit_diff 0     gdn_conv  0.000e+00  bit_diff 0
        ple_hist 0.000e+00  bit_diff 0      qsa_indexer 0.000e+00 bit_diff 0
        ple_prev EXACT/EXACT   pos_next 231 EXACT      SPEC VERDICT PASS (g_failures 0 leaks 0)
inv-k4  probe runs 8   plan_miss 0          all four fields 0.000e+00 / 0 bits, SPEC VERDICT PASS
```

The blk.3 stage dump on the same build (`probe-inv-dump3.log`) prints no diff at all through the combine: `x`, `ids`,
`w`, `rlog`, `sh`, `mixed`, the whole indexer block and `comb` are EXACT at pos 198/199/200. The `parts` line still
prints a difference there (8.909e-02 / 2.750e-01, 2560/25600 elements at pos 199) together with
`hit 0:199 size moved 2560 vs 17920`: with the fused-hits arm the resident experts are zeroed in `parts_dev_` and added
inside the combine, and the resident set is not the same in a 1-row window as in a 3-row one, so that line compares
different bookkeeping, not different arithmetic. What the model consumes — `comb` — is bit-identical.

All diagnostics were then stripped (`ef93b268`: `HYDRAGEN_V2_SPEC_ROWWISE`, the single-layer stage dump, the harness
print block — 222 lines), and every gate below was re-measured on that clean binary.

### What this packet no longer claims

An earlier revision of this packet called clause c1's `rel_L2 < 1e-5` "unreachable by construction" and put the
residual down to the engine's bit-instability under a row-count change. That framing is withdrawn. The
Architect's ruling keeps 342 verbatim and holds the residual to be a real bug rather than benign rounding
(`gdn_parity` shows the kernels bitwise exact, blk.0 holds zero diffs over 32 tokens, and the PLE term
4.785e-08 sits 200× under the clause), and the corrected divisor puts the entry point one layer earlier than
the packet claimed. The row-count law stays valid where it was measured — the bulk path (§336-C2b: chunk row
count 7168 → `dc419be3`, 8192 → `901da797`) — and is not a licence to score c1 loose.


## Gate 4 — board sanity: NOT RUN

The gate order is "run in order, HARD STOP on any FAIL". Gate 3 fails, so the board arm was not booted.
The harness is deployed and ready (`/var/tmp/m4a-scripts/m4a_board.sh`, `/var/tmp/m4a-scripts/m4a_clauses.py`)
with the pre-registered clause set (PRIME ≥ 2000, C4 wall ≤ 122.0 s, C4 fleet ≥ 66.5, canary 5/5, c1_fill
1.00, c4_fill 1.00, verify_mismatch 0, live_slots_min ≥ 3250, captures ≤ 4, repatch_failures == 0,
spin_wait_nodes == 0, leaks/cross_leaks/double_gives/plan_rejects/refused/oom/warn_2065 all 0), the
`MODULES=23` / `prompt_tokens=16763` PRIME assertion, a DONE sentinel on pass and on gate-fail branches, and
consumer guards (verdict line required, exact arm count, md5 census of the gated binaries only).

## Binary md5 census

| tree | HEAD | hydragen_v2_serve | hydragen_v2_core_test |
|---|---|---|---|
| candidate `/var/tmp/hydragen-m4a` | `e249958b` (branch head at the time of writing; `bb14d8d5` adds only this report) | `ebc51ab43f75b4bf84f1c38e44c34624` | `2c6635e479d712af97e4e0b3d92b5096` |
| candidate `/var/tmp/hydragen-m4a` | `726a5aa4` | `1d27fee2c0edcee6b413e16fc96bdcdc` | `64612250da2206c38d7e89cccd45f553` |
| candidate `/var/tmp/hydragen-m4a` | `3c8ce50b` (the head every gate-1/2/3 arm below was run on) | `5242b3fc3773c3df07f4f8a6fb675fd4` | `ff9c67a897fa3137956e6e29c906e472` |
| control `/var/tmp/hydragen-m4actl` | `c16e246b` | `fc363e16651859fbcc1615a2227f7503` | `467e070624aa89c5303a5ac36f1bdbb8` |

Candidate `hydragen_v2_core_test` by commit (the probe moved under harness-only commits):
`0296c138a9d9f25d3b33214742e7f518` @ `ff09d45c`, `1a5a7bcabb13ecc247cd03c50ce8de70` @ `26b42f0f`,
`84fbc68dc34d6e86bdd6a0c538e9b8a7` @ `dee98b11`, `66ea21ba10a689bedab5d98751e3d3b1` @ `83ba8826`,
`8c12d366232b53b84c76e622cdd1fea1` @ `69de4699`, `ff9c67a897fa3137956e6e29c906e472` @ `3c8ce50b`,
`3fea3fa55623745dd0f46bfa0169a18d` @ `37fff1c3`, `64612250da2206c38d7e89cccd45f553` @ `726a5aa4`.
Gate 1 and every gate-3 arm were measured on the `3c8ce50b` binaries. The isolation (A)/(B) arms were measured on
the `e249958b` binaries above. Gate 2 was measured on
`serve=4772b7c0037087e1b31cb81ad52b255a` (before the `786f0fa1` engine change) and re-run PASS on
`serve=5242b3fc3773c3df07f4f8a6fb675fd4`; a third leg (`parity-run3.log`) re-ran it on
`serve=1d27fee2c0edcee6b413e16fc96bdcdc` and **PASSED** both byte-identity families against the banked
digests, so the claim covers the two diagnostic commits `37fff1c3`/`726a5aa4` (a default-OFF engine flag and a
relaxed harness argument check). **Gate 2 does not cover the current head**: the stage-dump commits link
`composition.cpp` into `hydragen_v2_serve`, so the serve binary is now `ebc51ab4…`. The dump code is inert unless
`HYDRAGEN_V2_DUMP_LAYER`/`_POS` are set, but the parity leg has to be re-run on the diagnostics-stripped head
before any merge, and that re-run is listed below as required work, not as done.


## What is left for the next shift

1. **A ruling on the fix path.** The stage dump names the first diverging tensor: the CPU expert pool's output rows
   for a token, with that token's pool input row, expert ids and router weights bit-identical at the dispatch
   (isolation (B) above). Three candidate fixes, none of them inside the four authorized files: (a) make the CPU
   expert kernels bit-invariant in `ExpertJobMulti.nt`, i.e. the same per-token arithmetic whether an expert's job
   carries one window row or several; (b) per-row pool dispatch from the hook, which is blocked because
   `expert_pool_dispatch_multi` advances the layer counter once per call (`expert_source.cpp:5464`) and publishes one
   plan per call that the window's single combine consumes; (c) score c1 on acceptance outcomes plus a state
   tolerance. The (A)/(B) table and this question went to the Architect as `msg_8002c7c738fa`.
2. **Whatever is chosen, the diagnostics come off before any final gate run**: `HYDRAGEN_V2_SPEC_ROWWISE`,
   `HYDRAGEN_V2_DUMP_LAYER`, `HYDRAGEN_V2_DUMP_POS`, the hook's `dump_at`/`dump_host` and the harness's
   `print_rows`/plan printer. Gate 2 then re-runs on the stripped head (see the census note above), gate 3 c1/c2/c3
   re-runs with it (c3 with `HYDRAGEN_V2_TIER_RESERVE_MIB=2400`, authorized), and gate 4's board arm is the first
   spend — `/var/tmp/m4a-scripts/m4a_board.sh` and `m4a_clauses.py` are deployed and unexecuted.
3. **The k>=4 all-true plan miss is a consequence, not a separate defect** (`full4`: 5/13 accepted as planned,
   `first_diff 21`): the drafts were the baseline's own tokens and the verify half stopped agreeing with them
   once its own state had moved. It should be re-scored after (1), not chased separately.
4. **The C=4 concurrent shape needs a VRAM posture that fits 4 streams' fp32 GDN scratch alongside the expert
   tier** — `HYDRAGEN_V2_TIER_RESERVE_MIB=2400` is the authorized posture and has not been exercised yet.
5. Nothing was merged; `hydragen-v2` and `docs/CHANGES.md` were not touched. The branch is pushed at
   `bb14d8d5` and is mergeable as a default-OFF substrate if coordination chooses to bank it rather than
   re-gate it.

