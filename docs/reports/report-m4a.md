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
census is unchanged). The taps are exact (c4 PASS). The losslessness clauses c1–c3 do not hold: the
forward pass through a speculative run reproduces the baseline's tokens bit-for-bit at k=2 and under a
mixed plan, but the durable GDN state after `commit_speculative` does not match the per-step baseline,
and at k>=4 with all-true drafts the verify half stops accepting its own drafts.

## Gate table (verbatim §342 clauses)

| # | clause | result |
|---|--------|--------|
| 1 | BUILD+UNITS: `ctest -j 1` failing set EXACTLY {#142 ple_parity, #338 cuda_spill_guard} + direct `hydragen_v2_core_test --unit` rc=0 printing `[vram_pool release_free]` | **PASS** |
| 2 | PARITY HARD GATE (a) C2 keys=0 + SPEC OFF, 2 postures → BIT-IDENTICAL to `c16e246b`, 0 NaN | **PASS** |
| 2 | PARITY HARD GATE (b) shipped posture env-unset 2 runs → 0 NaN, captures=4, repatch_failures=0, spin_wait_nodes=0, ZERO tap/snap VRAM with SPEC OFF | **PASS** |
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
   The same k=4 planned=4 runs accept 3/3 when the plan cycles (`mix4`), so the trigger is the run's draft
   content and length, not the commit path.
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

The probe was extended to name the layer a drift starts in (first differing element ÷ per-layer unit size)
and to print a per-unit diff histogram, because "unit 4 is exact" and "unit 4 drifted less than unit 5" are
different claims. At the smallest possible arm — one spec run of k=2, full accept, no rollback, at
`max-new 2` (`probe-k2n2.log`, `probe-k2n2b.log`) — the profile is:

```
state s0 gdn_state   rel_L2 2.262e-03  bit_diff 21789268  first 2359424/28311552 -> unit 4
   per-unit: 0 0 0 0 181389 190820 188798 169023 211013 218728 ... 589109 589721 ... (units 15+ ~ all elements)
state s0 gdn_conv    rel_L2 6.001e-03  bit_diff 450233   first 337922/1105920 -> unit 14
   per-unit: 0 ×14, 2560, 7680 ×7, 10170, 15104, 15360 ... (one slot differs at 15-21, two at 22+)
state s0 ple_hist    rel_L2 0.000e+00  bit_diff 0
state s0 qsa_indexer rel_L2 3.583e-03  bit_diff 1113     first 1147/6156 -> unit 2
   per-unit: 0 0 1 114 121 124 124 125 126 125 126 127
state s0 ple_prev[0]/[1] EXACT, pos_next 201 EXACT, pos_out 201 EXACT
```

48 GDN units and 12 QSA units at this geometry (`is_qsa_layer`: `layer % 5 == 4`, so QSA sits at model layers
4, 9, 14 …). GDN unit 4 is model layer 5 — the first GDN layer after the first QSA layer. So after a single
full-accept commit:

- the first four GDN layers' recurrent state is **bit-exact**;
- every GDN layer from the one after the first QSA layer onward differs, and the difference saturates with
  depth;
- the conv history is bit-exact through unit 13, so the per-layer scratch the commit replays from
  (`qkv_L_`, and with it the layer inputs) is exact through those layers;
- the indexer running state is exact for the first two QSA layers, PLE is exact, positions are exact,
  and the tokens are bit-identical.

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

The two failures in the c1 table are one divergence seen twice. The verify half's forward pass through a run
is not bit-identical to the shipped per-step chain; the difference compounds across steps, and whether it
stays inside the clause or flips a token depends on how many multi-token steps the arm runs. At k=2 it stays
under the token threshold for all 32 tokens (`k2full`, `k2rej`: 0 token mismatch, plan_miss 0) while the
state already sits at 1.3e-2; at k=4 and k=8 with every draft true it crosses the token threshold around
generated token 21 (`full4`, `k8full`: first_diff 21, plan_miss 10) and the state goes to 2.1e-01. The plan
"miss" is therefore not an acceptance-logic bug: the drafts were the baseline's own tokens, and the verify
half stopped agreeing with the baseline because its own state had already moved.

What is left standing: the difference is introduced at the state write-back of the first GDN layer that
follows a QSA layer, with that layer's inputs and base state exact. That points inside the GDN/QSA kernel
pair (the multi-token conv/recurrence and the QSA attention for rows that share a slot), which is outside
the four authorized files — a scope deviation, so it stops here rather than being patched around.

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
| candidate `/var/tmp/hydragen-m4a` | `3c8ce50b` | `5242b3fc3773c3df07f4f8a6fb675fd4` | `ff9c67a897fa3137956e6e29c906e472` |
| control `/var/tmp/hydragen-m4actl` | `c16e246b` | `fc363e16651859fbcc1615a2227f7503` | `467e070624aa89c5303a5ac36f1bdbb8` |

Candidate `hydragen_v2_core_test` by commit (the probe moved under harness-only commits):
`0296c138a9d9f25d3b33214742e7f518` @ `ff09d45c`, `1a5a7bcabb13ecc247cd03c50ce8de70` @ `26b42f0f`,
`84fbc68dc34d6e86bdd6a0c538e9b8a7` @ `dee98b11`, `66ea21ba10a689bedab5d98751e3d3b1` @ `83ba8826`,
`8c12d366232b53b84c76e622cdd1fea1` @ `69de4699`, `ff9c67a897fa3137956e6e29c906e472` @ `3c8ce50b`.
Gate 1 and the earlier gate-2 pass were measured on `serve=4772b7c0037087e1b31cb81ad52b255a`
(the serve binary before the `786f0fa1` engine change); the gate-2 re-run above is on the final head.

## What is left for the next shift

1. The acceptance plan miss at k ≥ 3 with all-true drafts — the verify half stops accepting drafts that the
   baseline itself produced. This is the blocking defect: it breaks c1/c2/c3 on the token clause as well as
   the state clause, and it is visible without any state comparison (`full4`: 5/13 accepted as planned).
2. The post-commit GDN recurrent-state mismatch (rel_L2 1.3e-2 at k=2 where tokens are bit-identical),
   localized to the state write-back of the first GDN layer after a QSA layer. Resolving it needs kernel-side
   instrumentation in `engine/src/kernels/cuda/` (verify_kernels.cu / the QSA attention pair), which is
   outside the four authorized files.
3. Gate 4 board sanity, and the C=4 concurrent shape (needs a VRAM posture that fits 4+ streams' fp32 GDN
   scratch alongside the expert tier, e.g. bf16 state or a smaller tier).
4. Nothing was merged; `hydragen-v2` and `docs/CHANGES.md` were not touched.
