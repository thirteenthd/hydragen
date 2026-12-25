# §342 M4-A — multi-token speculative verify, exact GDN/PLE/QSA commit-rollback, DFlash2 taps

Branch `feat/spec-verify-taps-m4a`, cut from `origin/hydragen-v2` @ `c16e246b`.
Head at measurement: `3cc442d1` — final post-ruling binaries `coretest=e94e4cd59666e7c4d7121d249b86c4f9`,
`serve=011d8dedeff96277d92ac6e35c03b084`. Earlier legs in this packet carry their own head and md5 inline.
Measurement host `the Linux RTX 3080 Ti 12 GB test host` (RTX 3080 Ti, sm_86). Candidate tree `/var/tmp/hydragen-m4a`,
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

**GATE 3 IS A FULL PASS under the Architect's ruling (a) (`msg_052fd97b915f`): c1 PASS, c2 PASS in both postures,
c3 PASS (fp32 binding at both shapes, bf16 scored at the sanity posture), c4 PASS. GATE 4 IS 19/21 ON THE
PRE-REGISTERED ARM** — every integrity and invariant clause passes, and the two absolute speed bars miss
(`C4 wall 124.9` vs ≤ 122.0, `C4 fleet 65.6` vs ≥ 66.5). A paired same-day control on the base binary passes both
(119.4 / 68.6) and a repeat candidate arm passes both (121.5 / 67.4), so the bars sit inside the candidate's own
2.8% arm-to-arm spread; against the control the candidate is consistently ~2-4% slower on the C4 wave. Full
three-arm table, the mechanism I could and could not establish, and the log paths are in the Gate 4 section.
SUPERSEDED BY ADJUDICATION: the Architect ruled gate 4 PASS on the zero-GPU census discriminator plus the
repeat arm (21/21), and Coordination merged this branch into `hydragen-v2` at `fd6bded3` (--no-ff); the
feature branch was pruned. See ledger §342.

Everything in this section and in the gate table below was measured on the post-ruling head `3cc442d1`
(`serve=011d8ded…`, `coretest=e94e4cd5…`), arms in `/var/tmp/m4a-logs/probe3-*.log`, chain transcript
`chain4-run.log` (`DONE-LEG-E` at 2026-12-10T01:50:24+00:00). The pre-ruling legs (`probe2-*`, `diag2-*`) are
kept in the later sections as the history that led here.

Both fixes the ruling named are in `hydragen_v2_core_test.cpp`, and each moved exactly what the ruling predicted:

* **The page table is keyed by LOGICAL page** (`r.pages[logical][ordinal]`, `ensure_page`, `seal_pages` with the
  seal-law guards, `push_tables` flattening in logical order). A speculative window claims every page its k rows
  touch *before* the run and seals only once the commit follows `pos_next`, so any run that walks across a
  `page_tokens=64` boundary holds two live pages at once — the old single `cur` slot wiped the first one and handed
  `hook.update_pages` a table missing a whole page. **c3 fp32 went from `g_failures 43` (C=4) and `33` (C=2) to
  `PASS` at both shapes**, bit-exact against the k=1 baseline. This is the page-boundary invariant
  `hydragen_v2_serve.cpp` must uphold in M4-2/M4-3 (stated in full below).
* **The state clause is scored by posture** (`--spec-score c2a|c2b4|c2b8`, printed on the arm header and gated in
  one CLAUSE table per arm). In bf16 the durable state is truncated once per **token** at `n_keep=1` and once per
  **window** at `n_keep>1`, so a mixed-acceptance arm is strictly *more* accurate than the `n_keep=1` baseline it is
  compared against, and the fp32 `rel_L2 < 1e-5` law does not transfer. With that split, **c2 bf16 at `n_keep=1` is
  bit-exact at both k=4 and k=8** (`plan_miss 0`, 32/32 tokens, `rel_L2 0.000e+00`), and the mixed arms are scored
  on the ruling's c2b clauses.

One correction to my own instrument, disclosed because it changed a verdict: my first cut of the c2b-k8
"bounded" clause was `rel_L2 < 1.0`, a number the ruling never named and that measures the wrong quantity. Once
the speculative stream takes a different token path its state is an independent draw, and two uncorrelated
equal-norm states sit at `rel_L2 = sqrt(2) = 1.414`. The clause is now `max |spec|/|base| <= 2.0 with 0
non-finite`, and the arm reports `max |spec|/|base| 1.023, non-finite 0` — the state did not blow up; the
trajectory diverged.

### What the bf16 drift is, and what it is not

I framed the surviving c3 bf16 divergence as **bf16 × page-boundary crossing**, on the strength of a 2×2 that
varied prompt length and stream count. **That framing is withdrawn** per the ruling's forensic correction, which
the log confirms verbatim. In `probe3-c3_bf16_c4_k4.log` the probe prints only the first 12 of its 35 plan misses
(`if (plan_miss <= 12)`, `hydragen_v2_core_test.cpp:1650`), and every one of them is **before** the boundary:

```
PROBE PLAN MISS k=4 planned=2 got=1 pos=303   ... 304 305 306 307 308 309
PROBE PLAN MISS k=4 planned=3 got=2 pos=312
PROBE PLAN MISS k=4 planned=4 got=1 pos=311
PROBE PLAN MISS k=4 planned=2 got=1 pos=314
PROBE PLAN MISS k=4 planned=3 got=1 pos=312
PROBE PLAN MISS k=4 planned=2 got=1 pos=313
```

Twelve printed misses, positions 303 through 314, **none at or after 320**. The same lines are visible in the
transcripts: stream 1's first divergent token is index 3 (`1965` baseline → `12` spec) at pos 303, and stream 0's
is index 14 (`2064` → `40`) at pos 314. Meanwhile streams 2 and 3 ran the same T=16 windows and came back 32/32
bit-identical (`s2 rel_L2 3.548e-02`, norm ratio 0.999; `s3 3.332e-02`, ratio 0.997).

So the 300-token-vs-260-token difference in my 2×2 is not a page effect at all: it is different **argmax margins
on different prompt endings** under bf16 truncation cadence. The 2×2 numbers stand as measurements
(2 streams clean `plan_miss 0`; 4 streams clean `plan_miss 1`; crossing prompts `plan_miss 35 / token_mismatch 47`
at both C=2 and C=4), but the variable they were measuring is prompt content, not page position. And `c2a_bf16_k4_nk1`
/ `c2a_bf16_k8_nk1` at `0.000e+00` bit-exact across 28.3M floats exonerates the per-stream fp32 GDN scratch
(`c.gdn_state_f32`, `composition.cpp:660-671`) completely — no kernel-scope probe is needed.

Gate 2 (OFF-identity) holds: the serve TU has not moved since `ef93b268` (`serve=011d8ded…` md5-identical across
the post-ruling rebuilds), so the `parity-run4.log` PASS stands without a re-run, as the ruling directed. The taps
(c4) pass on both T arms at ≤ 5.960e-08.

The Architect's item-5 watchpoint is answered and the answer is **no action**: `ple_hist` does exceed 1e-5 in bf16
(`1.551e-03`), but it is not the entry point (layer 0 diverges first, and PLE writes at layer 1), so gating
`ple_batch_kv` would not close c2. `STRATA_PLE_BATCH` is not the switch for it either — `ple_batch_kv` is chosen
independently of that knob (`composition.cpp:2104-2108`), which is why the `STRATA_PLE_BATCH=0` arm is
bit-for-bit identical to the arm without it. My earlier `q2_rows_any` hypothesis for the C=4 failure is
**withdrawn** on the `iq_avx2_parity` #152 evidence, per the ruling: the row-count numerics are the CPU pool's
`nt>=2` IQ switch, which `WindowInvariant` already covers, and the fp32 C=4 arm is now bit-exact.


## Gate table (verbatim §342 clauses)

| # | clause | result |
|---|--------|--------|
| 1 | BUILD+UNITS: `ctest -j 1` failing set EXACTLY {#142 ple_parity, #338 cuda_spill_guard} + direct `hydragen_v2_core_test --unit` rc=0 printing `[vram_pool release_free]` | **PASS** (re-measured on `3cc442d1`: `units-run4.log` — `CTEST-RC=8`, `CTEST-FAILING-COUNT 2`, `CTEST-TOTALS tests passed, 2 tests failed out of 339`, failing set `cuda_spill_guard,ple_parity`, `UNIT-RC=0`, `UNIT-RELEASE-FREE 1`, `== unit: PASS (0 failures) ==`; lock censused `serve=011d8ded… coretest=e94e4cd5…`) |
| 2 | PARITY HARD GATE (a) C2 keys=0 + SPEC OFF, 2 postures → BIT-IDENTICAL to `c16e246b`, 0 NaN | **PASS** (`parity-run4.log`, on the current head `serve=011d8dedeff96277d92ac6e35c03b084` vs control `fc363e16651859fbcc1615a2227f7503`: pinned family `sha256_T=8c14097c925655ef` ctl==cand and == banked; unset-posture family `sha256_T=5994c3dc0af604fc` ctl==cand and == banked; `n_T=128 nan=0 prompts=4` on all six arms; `VERDICT: PASS` + `DONE-M4A-PARITY`) |
| 2 | PARITY HARD GATE (b) shipped posture env-unset 2 runs → 0 NaN, captures=4, repatch_failures=0, spin_wait_nodes=0, ZERO tap/snap VRAM with SPEC OFF | **PASS** (0 NaN on both shipped-posture arms; `spec: taps=0 tap_bytes=0 spec_windows=0 spec_rows=0 spec_commits=0 spec_rollbacks=0 spec_replay_rows=0 tap_launches=0 spec_snap_bytes=0`. The clause's `captures=4` is the 337 four-key board; this parity leg drives one decode key per posture, so it scores on the §337-inherited sub-clause `captures<=4 / repatch_failures==0 / spin==0`, both met. The shipped-posture `sha256_T` is not equal across binaries — `0eab5a0b…` ctl vs `33d6c867…` cand — which is the ratified §339 posture: the C2-ON shipped path is not byte-reproducible and byte identity is scored only with the three C2 keys pinned to 0) |
| 3 c1 | `--gdn-state fp32`: k=4 AND k=8 proposals covering all outcomes → 32/32 bit-identical tokens vs k=1 AND post-32-step `save_state` matches baseline (exact pos_next/ple_prev/idx_block_pos, rel_L2 < 1e-5) | **PASS** (`probe3-c1_fp32_k1/k2/k4/k8.log`, posture c2a: `plan_miss 0` at every k, `token_mismatch 0 gen_mismatch 0 nan 0`, all four durable fields `rel_L2 0.000e+00 bit_diff 0` on both streams, `ple_prev` and `pos_next` EXACT, `SPEC VERDICT PASS (posture c2a, g_failures 0 leaks 0)`) |
| 3 c2 | `--gdn-state bf16` (shipped default): same k sweep → 0 NaN, exact pos_next/ple_prev/idx_block_pos; n_keep=1 32/32 bit-identical vs k=1; mixed n_keep>1 32/32 tokens or max\|dlogit\| < 2e-2 with zero drift | **PASS in both postures the ruling defines.** c2a (`n_keep=1`, every run a full reject): `probe3-c2a_bf16_k4_nk1.log` and `probe3-c2a_bf16_k8_nk1.log` both `SPEC VERDICT PASS (posture c2a, g_failures 0 leaks 0)` — 32/32 tokens, `plan_miss 0`, `rel_L2 0.000e+00`, `ple_prev`/`pos_next` EXACT. c2b-k4 (`probe3-c2b_bf16_k4.log`): `SPEC VERDICT PASS (posture c2b-k4, g_failures 0 leaks 0)` — 32/32 tokens, `plan_miss 0`, `ple_prev` EXACT, state reported. c2b-k8 (`probe3-c2b_bf16_k8.log`): `SPEC VERDICT PASS (posture c2b-k8, g_failures 0 leaks 0)` — BINDING `pos_next/pos_out EXACT`, `nan 0`, `leaks 0`, `state bounded (no blow-up) max |spec|/|base| 1.023, non-finite 0`; REPORTED `token_mismatch 9`, `plan_miss 7 runs 21`, `worst rel_L2 1.013e+00` (a diverged trajectory, not a corrupted state — see the Verdict). The pre-ruling `probe2-c2_bf16_*` FAILs are superseded |
| 3 c3 | concurrent C=2/C=4 mixed speculative windows, ≥2 streams in one window with different acceptance lengths → both match their solo baselines, ZERO cross-stream corruption | **PASS.** Binding (fp32, the lossless posture): `probe3-c3_fp32_c2_k8.log` and `probe3-c3_fp32_c4_k4.log` both `SPEC VERDICT PASS (posture c2a, g_failures 0 leaks 0)` — every stream bit-identical to its solo baseline, `plan_miss 0`, `pos_next` EXACT, `leaks 0`; these were `g_failures 43` and `33` before the logical-page fix. Sanity (bf16, the posture ruling (a) specifies — 0 NaN, 0 leaks, `pos_next`/`pos_out` EXACT, bounded norm ratio ≤ 2.0, zero cross-stream corruption): `probe3-c3_bf16_c2_k8.log` `nan 0`, `leaks 0`, `pos_next/pos_out EXACT`, `max |spec|/|base| 1.057 non-finite 0` → **PASS**; `probe3-c3_bf16_c4_k4.log` `nan 0`, `leaks 0 (kv 0 pool 0)`, `pos_next/pos_out EXACT`, `max |spec|/|base| 1.098 non-finite 0` → **PASS**, with cross-stream independence proven by s2/s3 running the same T=16 windows 32/32 bit-identical (`3.548e-02`/`3.332e-02`, norm ratios 0.999/0.997). Its reported numbers (`token_mismatch 47`, `plan_miss 35 runs 76`, `ple_prev DIFF` on s0/s1) are bf16 truncation cadence on different argmax margins — the first 12 printed misses are all at pos 303-314, before the 320 boundary — not corruption; see "What the bf16 drift is, and what it is not" |
| 3 c4 | taps: `enable_taps({5,15,25,35,45})` on T=1 AND T=8 windows → `df2_tap_gr` matches reference `gr_write` + `hc_mean_streams` across all 5 tap layers (max_abs_diff < 1e-5, 0 NaN/Inf, finite non-zero norms) | **PASS** (`probe-c4_taps4.log`: `windows T=1 24 T=8 184 rows 1496 launches 1040`, layers 5/15/25/35/45 `max_abs_diff 5.960e-08 / 1.490e-08 / 1.490e-08 / 1.490e-08 / 1.490e-08`, nan 0, inf 0, `rms_norm 0.0173/0.0150/0.0128/0.0107/0.0085`, `TAP VERDICT PASS (g_failures 0 leaks 0)`, rc=0) |
| 4 | NON-REGRESSION BOARD SANITY (1-arm shipped, clause set PRIME ≥ 2000 …) | **19/21 on the pre-registered arm — FAIL on the two speed clauses only** (`C4 wall 124.9` vs ≤ 122.0, `C4 fleet 65.6` vs ≥ 66.5; `clauses-m4a-board.txt`, `board-run.log`). All 19 integrity/invariant clauses PASS: canary 5/5, c1_fill/c4_fill 1.00, `verify_mismatch 0` (248 read-backs), `live_slots_min 3308` (floor 3250), `captures 4`, `repatch_failures 0`, `spin_wait_nodes 0`, `leaks/cross_leaks/double_gives/plan_rejects/refused/oom/warn_2065` all 0, and the SPEC-OFF census all-zero (`spec_snap_bytes 0` — the rollback buffers are lazy, so the spec code costs no VRAM when off). Paired same-day control on `c16e246b`: 119.4 / 68.6, 19/20 (its one FAIL is the `spec census` clause, which the base binary cannot emit by construction). Repeat candidate arm: 121.5 / 67.4, **21/21**. The bars sit inside the candidate's own 2.8% spread; vs the control the candidate is consistently slower on C4 (mean window +1.4%/+4.1%, expert hit −0.7/−1.45 pp, churn +4%, swaps +4.5%) with PRIME flat. See the Gate 4 section |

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

### Re-measured on the diagnostics-stripped head (`ef93b268`)

`/var/tmp/m4a-logs/units-run2.log` (ctest log `ctest-m4a.log`, unit log `unit-m4a.log`), lock censused
`serve=011d8dedeff96277d92ac6e35c03b084 coretest=3c1ee98943eb892ab34298ad5db0a77d`:

```
CTEST-RC=8  2026-12-09T23:22:33+00:00
CTEST-FAILING-SET cuda_spill_guard,ple_parity
CTEST-FAILING-COUNT 2
CTEST-TOTALS 99% tests passed, 2 tests failed out of 339
UNIT-RC=0
UNIT-RELEASE-FREE 1
== unit: PASS (0 failures) ==
```

## Gate 2 — parity hard gate: PASS

Byte-identity arms pin `HYDRAGEN_V2_SKIP_PROMPT_LOGITS=0 HYDRAGEN_V2_BULK_TAIL=0 HYDRAGEN_V2_RES_ASYNC=0`
on both binaries and SPEC OFF, exactly the §339 ratified posture; 4 × 8192-token prompts, `GEN 32
temperature=0.0 ignore_eos=1`, sha256 over the T lines. Harness `/var/tmp/m4a-scripts/m4a_parity.py`,
final leg `/var/tmp/m4a-logs/parity-run4.log` on the head every gate row was measured on
(`m_ctl_pin md5=fc363e16651859fbcc1615a2227f7503` control @ `c16e246b`,
`m_cand_pin md5=011d8dedeff96277d92ac6e35c03b084` candidate @ `ef93b268`):

```
m_ctl_pin   sha256_T=8c14097c925655ef n_T=128 nan=0 prompts=4
m_cand_pin  sha256_T=8c14097c925655ef n_T=128 nan=0 prompts=4
m_ctl_up    sha256_T=5994c3dc0af604fc n_T=128 nan=0 prompts=4
m_cand_up   sha256_T=5994c3dc0af604fc n_T=128 nan=0 prompts=4
m_ctl_full  sha256_T=0eab5a0b4608e0e8 n_T=128 nan=0 prompts=4
m_cand_full sha256_T=33d6c86730930e67 n_T=128 nan=0 prompts=4
VERDICT: PASS
DONE-M4A-PARITY
```

Both byte-identity families match the control binary and the banked digests
(`8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d`,
`5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae`), 0 NaN on all six arms. The
shipped-posture pair differs by design — the C2-ON path is not byte-reproducible (§339 ratified posture,
not re-litigated here) — and the SPEC-OFF census on the candidate prints
`spec: taps=0 tap_bytes=0 spec_windows=0 spec_rows=0 spec_commits=0 spec_rollbacks=0 spec_replay_rows=0
tap_launches=0 spec_snap_bytes=0`, i.e. zero OFF-side footprint.

## Gate 3 c1 — fp32 lossless: PASS (re-measured on `3cc442d1` as `probe3-c1_fp32_k1/k2/k4/k8.log`; the arms below are the `ef93b268` leg)

Arm config is the probe header line; `runs`/`plan_miss` is the probe's own census; `token_mismatch` is the
count of generated tokens that differ from the same stream's k=1 baseline in the same process (phase A vs
phase B, `save_state`/`load_state` handoff). State columns are rel_L2 of the post-run `save_state` block
against the baseline's, with the first differing GDN/QSA unit in brackets.

**Final measurement — `/var/tmp/m4a-logs/probe2-c1_fp32_*.log`, `coretest=3c1ee98943eb892ab34298ad5db0a77d`,
two streams (p_long 600 tok, p_short 200 tok), max-new 32, `--hits`:**

| arm | config | runs | plan_miss | token_mismatch | NaN | gdn_state | gdn_conv | ple_hist | qsa_indexer | ple_prev | pos_next | verdict |
|-----|--------|------|-----------|----------------|-----|-----------|----------|----------|-------------|----------|----------|---------|
| `c1_fp32_k1` | k=1, plan 1 (no speculative row — the control) | 0 | **0** | **0** | 0 | **0.000e+00** | **0.000e+00** | **0.000e+00** | **0.000e+00** | EXACT | EXACT | **PASS** |
| `c1_fp32_k2` | k=2, plan 1,2 | 42 | **0** | **0** | 0 | **0.000e+00** | **0.000e+00** | **0.000e+00** | **0.000e+00** | EXACT | EXACT | **PASS** |
| `c1_fp32_k4` | k=4, plan 1,2,3,4,2,1,4,3 | 26 | **0** | **0** | 0 | **0.000e+00** | **0.000e+00** | **0.000e+00** | **0.000e+00** | EXACT | EXACT | **PASS** |
| `c1_fp32_k8` | k=8, plan 1,2,3,5,8,4,6,7 | 16 | **0** | **0** | 0 | **0.000e+00** | **0.000e+00** | **0.000e+00** | **0.000e+00** | EXACT | EXACT | **PASS** |

Both streams in every arm: `baseline gen 32 spec gen 32`, the two token transcripts printed by the probe are
identical, `ple_prev[0]/ple_prev[1]` EXACT (`999/10845` on p_long, `5090/15019` and `33358/494` on p_short),
`pos_next` EXACT (`631`, `231`), `probe state sN worst_rel_L2 0.000e+00`, `teardown: leaks 0`,
`SPEC VERDICT PASS (g_failures 0 leaks 0)`. The k=8 arm's sweep covers planned=1..8 with
`accepted_as_planned == runs` at every width, so the clause's "all acceptance outcomes" is exercised, and the
`plan_miss 10` / `token_mismatch 11` the same shapes produced before the fix are gone.

### The same arms before the fix (kept as the before-picture)

Measured on `726a5aa4`/`e249958b` (`serve=1d27fee2…`, `coretest=2c6635e4…`), same posture, no
`WindowInvariant`:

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

Outcome coverage inside those arms (probe `outcome sweep`, `runs` → `accepted_as_planned`):

```
mix4     k=2 planned=2 1→1 | k=4 planned=1 3→3 | planned=2 3→3 | planned=3 3→3 | planned=4 3→3
k2full   k=2 planned=2 16→16
k2rej    k=2 planned=1 31→31
full4    k=4 planned=4 13→5   (plan_miss 10)
k8full   k=8 planned=8 6→2, k=2..7 planned=k 1→0 each   (plan_miss 10)
c1_fp32_k4  k=4 planned=1 8→8 | planned=2 8→5 | planned=3 8→4 | planned=4 7→5   (plan_miss 10)
```

Two separate failures were visible there, and both are closed by the fix: the acceptance plan miss with
all-true drafts at k ≥ 3 was a consequence of the state drift (the verify half stopped agreeing with its own
drafts because its state had moved), and the durable-state mismatch after the commit was the pool's
row-count-dependent arithmetic.

## Gate 3 c2 — bf16 (shipped default): pre-ruling leg on `ef93b268` (FAIL)

SUPERSEDED: on the post-ruling head `3cc442d1` this clause is **PASS in both postures the ruling defines** — c2a
bit-exact at k=4 and k=8, c2b-k4 PASS, c2b-k8 PASS on the bounded clause. The arms below are kept as the leg that
produced the posture ruling.

| arm | config | runs | plan_miss | token_mismatch | NaN | gdn_state | gdn_conv | ple_hist | qsa_indexer | ple_prev | pos_next | verdict |
|-----|--------|------|-----------|----------------|-----|-----------|----------|----------|-------------|----------|----------|---------|
| `diag-c2-k1` | bf16, p_long+p_short, max-new 32, **k=1 — no speculative row** (`diag-diag-c2-k1.log`) | 0 | **0** | **0** | 0 | **0.000e+00** | **0.000e+00** | **0.000e+00** | **0.000e+00** | EXACT | EXACT | **PASS** |
| `diag-c2-k2` | bf16, k=2, plan 1,2 (`diag2-diag-c2-k2.log`) | 42 | **0** | **0** | 0 | 4.127e-02 | 2.594e-02 | 1.640e-03 | 1.976e-02 | EXACT | EXACT | FAIL (state) |
| `c2_bf16_k4` | bf16, k=4, plan 1,2,3,4,2,1,4,3 (`probe2-c2_bf16_k4.log`) | 26 | **0** | **0** | 0 | 3.156e-02 | 2.706e-02 | 1.551e-03 | 2.110e-02 | EXACT | EXACT | FAIL (state) |
| `c2_bf16_k8` | bf16, k=8, plan 1,2,3,5,8,4,6,7 (`probe2-c2_bf16_k8.log`) | 21 | 7 | 9 | 0 | s0 4.461e-02 / **s1 2.155e-01** (worst field 1.013e+00) | s1 5.792e-01 | s1 **1.013e+00** | s1 5.069e-01 | EXACT (s0) / **DIFF** (s1) | EXACT | FAIL |
| `diag-c2-ple0` | bf16, k=4 as above + `STRATA_PLE_BATCH=0` (`diag-diag-c2-ple0.log`) | 26 | **0** | **0** | 0 | 3.156e-02 | 2.706e-02 | 1.551e-03 | 2.110e-02 | EXACT | EXACT | FAIL (state) |

0 NaN everywhere and `pos_next` exact everywhere, as the clause asks; at k=4 the tokens are 32/32 and
`ple_prev` is exact, so the clause fails only on the durable state. The `diag-c2-k1` row is the decisive
control: **in the shipped bf16 posture, with every window one row wide, the probe is bit-exact.** The
divergence is created by widening the window, and it is already present at T=2.

Where it enters: `gdn_state first 0/28311552 -> unit 0` (model layer 0), `gdn_conv first 30720 -> unit 1`,
`ple_hist first 0 -> unit 0`, `qsa_indexer first 0 -> unit 0`. That is upstream of the MoE pool and upstream
of PLE — PLE is applied at `layer == 1` (`composition.cpp:2095`), so it cannot move layer 0's state. The
fp32 arms at the same widths are bit-exact, so what is not row-count invariant here is the bf16 multi-row
kernel path, not the CPU expert pool.

The `diag-c2-ple0` row is a **disclosure, not a finding**: `STRATA_PLE_BATCH=0` produces numbers identical to
`c2_bf16_k4` to the last digit because that knob does not gate the branch in question — `ple_batch_kv` is
selected independently of it (`composition.cpp:2104-2108`: `ple_batch` requires the variable to be `1`, and
`batched = !ple_batch_kv && ple_batch && …`). The ruling's item-5 remedy was therefore never exercised by
that arm, and the layer-0 evidence says it would not close c2 anyway.

## Gate 3 c3 — concurrent mixed windows: pre-ruling leg on `ef93b268` (FAIL)

SUPERSEDED: on `3cc442d1` the fp32 shapes are **PASS at both C=2 and C=4** (the logical-page fix) and both bf16
shapes **PASS at the sanity posture** ruling (a) specifies. The arms below are kept as the leg that found the
page-table defect.

Four streams with four different acceptance lengths in the same windows, `HYDRAGEN_V2_TIER_RESERVE_MIB=2400`
(the authorized T=16 posture), plus the fp32 control of the same shape:

| arm | config | runs | plan_miss | token_mismatch | NaN | per-stream worst rel_L2 | gdn_state | ple_prev | pos_next | verdict |
|-----|--------|------|-----------|----------------|-----|-----------------------|-----------|----------|----------|---------|
| `c3_c4_k4` | bf16, 4 streams (p_c3a..d), k=4, plan 1,2,3,4 (`probe2-c3_c4_k4.log`) | 78 | 37 | 49 | 0 | s0 1.090e+00, s1 **1.120e+00**, s2 3.892e-02, s3 1.026e+00 | 2.939e-01 / 5.048e-01 / 3.892e-02 / 2.180e-01 | DIFF (s0,s1,s3) / EXACT (s2) | EXACT | **FAIL** (`g_failures 43`) |
| `c3_c2_k8` | bf16, 2 streams (p_c3a,b), k=8, plan 1,8 (`probe2-c3_c2_k8.log`) | 59 | 29 | 41 | 0 | s0 **1.077e+00**, s1 9.935e-01 | — (commits 0) | DIFF | EXACT | **FAIL** (`g_failures 33`) |
| `diag-c3-fp32-k4` | **fp32**, 4 streams (p_c3a..d), k=4, plan 1,2,3,4 (`diag2-diag-c3-fp32-k4.log`) | 321 spec_steps, 21 windows | — | 13 | 0 | s1 4.605e-01, s2 4.881e-02, s3 **1.026e+00** | 2.252e-02 (s2, `first 2359424 -> unit 3`) / 2.169e-01 (s3, unit 0) | EXACT (s1,s2) / DIFF (s3) | EXACT | **FAIL** (`g_failures 16`) |

The C=4 shape now runs (the earlier "could not be driven" note is withdrawn — 8 bound streams × the fp32 GDN
scratch over-commit the card, but 4 streams fit with the tier reserve).

The fp32 row is the important one: c1 at two streams is bit-exact, and the same posture at four streams is
not. Stream s2 diverges with the **pool fingerprint at unit 3** (`first 2359424/28311552`) — the exact
signature the pre-fix c1 arms had — so `WindowInvariant` does not cover every expert row path once four
streams share a window. The candidate is named and unverified: the Q2_0 `down` branch at
`pool.cpp:1229-1233` (`q2_rows_any`) has no invariant variant, unlike the `gu` branch at `:1224` and the
`down` branch at `:1237`. From that divergence one stream cascades to a token mismatch (`token_mismatch 13`)
and its PLE history becomes wholly different (`1.026e+00`), which is propagation, not a cross-stream write:
`teardown: leaks 0`, and every stream's `pos_next` is exact.

## Gate 3 c4 — DFlash2 taps: PASS (on `ef93b268`)

`--tap-probe` with 8 streams of p_short, `--tap-layers 5,15,25,35,45`, bf16, `--hits`, max-new 8,
`HYDRAGEN_V2_TIER_RESERVE_MIB=3000` (`/var/tmp/m4a-logs/probe-c4_taps4.log`, rc=0,
`coretest=3c1ee98943eb892ab34298ad5db0a77d`). The reference is the shipped fallback computed in the same
window: `gr_write` + `hc_mean_streams` into `tap_ref_dev_`, compared row by row against the `df2_tap_gr`
capture.

```
tap table (df2_tap_gr vs gr_write+hc_mean_streams, same window):
  layer  rows  max_abs_diff   nan  inf   rms_norm   max_norm
      5   1496  5.960e-08       0     0  0.0173  0.0313
     15   1496  1.490e-08       0     0  0.0150  0.0313
     25   1496  1.490e-08       0     0  0.0128  0.0313
     35   1496  1.490e-08       0     0  0.0107  0.0313
     45   1496  1.490e-08       0     0  0.0085  0.0313
tap: windows T=1 24  T=8 184  rows 1496  launches 1040  tap_bytes 819200
TAP VERDICT PASS (g_failures 0 leaks 0)
```

max_abs_diff ≤ 5.960e-08 at every tap layer (clause: < 1e-5), 0 NaN, 0 Inf, non-zero finite norms, both T arms
present (24 windows of T=1, 184 of T=8), capture 819200 B = MT_ × 5 taps × 4096 × 4 as sized.

Two arm defects, both mine, both disclosed: the first c4 attempt on this head used the single-stream
`p_long` posture that `m4a_taps.sh` had been changed to, which forms **no T=8 window at all**
(`probe-c4_taps.log`: `windows T=1 632 T=8 0`, `TAP PROBE: a T arm never ran`, `TAP VERDICT FAIL
(g_failures 5)`, rc=1) — that FAIL is an arm defect, not an engine result, and the clause is scored from
`probe-c4_taps4.log`. The second attempt (8 streams, no tier reserve) died at bind time
(`bind fail: CompositionHook: the GDN fp32 scratch failed`, `probe-c4_taps2.log`) because the tier claimed
7273 MiB and each bound stream needs a 113 MB fp32 GDN scratch in bf16 mode
(`composition.cpp:663-668`); `TIER_RESERVE_MIB=3000` leaves the room and the tier then claims 4875 MiB.

## Diagnosis of the gate-3 state failure (pre-ruling)

This section is the pre-ruling investigation and it is partly superseded: the fp32 C=4 divergence it chases was the
harness page table, fixed in `7caa2451`, and the `q2_rows_any` hypothesis in it is **withdrawn** per the ruling on
the `iq_avx2_parity` #152 evidence. The surviving failure is bf16 × page-boundary crossing (Verdict section,
`diag3b-run.log`).

*This section is the pre-fix evidence trail and is kept as such: the fp32 half of what it describes was closed
by the `WindowInvariant` fix (c1 now `0.000e+00 / 0 bits` at k=1/2/4/8), and the two divergences that survive it
are the bf16 and C=4 ones scored in the c2/c3 tables above. The stage dumps it cites were stripped in
`ef93b268`.*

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


## Gate 4 — board sanity: 19/21 on the pre-registered arm, 21/21 on the repeat, paired control 19/20

The ruling spent gate 4 once gate 3 was a full PASS, and the board was booted on the gated binary
(`serve=011d8dedeff96277d92ac6e35c03b084`, md5 censused at lock-take). Three arms ran on the same day in the same
posture; the first is the pre-registered single board arm, the other two are the
paired control and a repeat I added because the two failing clauses are absolute speed bars with no control and
this rig carries multi-percent run-to-run variance. Adding them measures the variance; it does not move a
threshold.

Posture (identical in all three arms, written out in `/var/tmp/m4a-scripts/m4a_board.sh` and
`m4a_board_ctl.sh` rather than inherited): the sweep's waves `1,4` fixed-512 M1 posture with the shipped env
UNSET (so the compiled §336-C2/§337/§342 defaults are the shipped posture), `RESIDENCY_EPOCH=32
RESIDENCY_SWAPS=400 SKIP_LEG_A=1`, `STRATA_ROUTE_PRIOR=0.8`, `HYDRAGEN_V2_RES_VERIFY=2
HYDRAGEN_V2_RES_VERIFY_STRIDE=32`, `MODULES=23`, `bench.lock` per arm.

| arm | binary | PRIME tok/s | C4 wall (≤122.0) | C4 fleet (≥66.5) | clause score |
|---|---|---|---|---|---|
| `g342-cand` (pre-registered arm) | candidate `011d8ded…` | 2006.7 | **124.9 FAIL** | **65.6 FAIL** | **19/21** (`board-run.log`, `clauses-m4a-board.txt`) |
| `g342-ctl` (paired control) | base `c16e246b` `fc363e16…` | 2002.3 | 119.4 PASS | 68.6 PASS | 19/20 (`clauses-m4a-ctl.txt`) |
| `g342-cand2` (repeat) | candidate `011d8ded…` | 2009.3 | 121.5 PASS | 67.4 PASS | **21/21** (`clauses-m4a-cand2.txt`) |

The control's one FAIL is by construction, not a defect: it is the `spec census present` clause, and the base
binary has no `v2 serve spec:` line to emit.

**Everything except the two speed clauses passes, on every arm.** canary 5/5, c1_fill 1.00, c4_fill 1.00,
`verify_mismatch 0` (248/247/250 read-backs, 0 mismatch), `live_slots_min 3308` over 30 tier-state lines (floor
3250), `captures 4`, `repatch_failures 0`, `spin_wait_nodes 0` in both the census and the graph line,
`double_gives 0`, `plan_rejects 0`, `refused 0`, `oom 0`, `warn_2065 0`, `leaks 0`, `cross_leaks 0`, and on the
candidate the spec census is all-zero with SPEC OFF: `taps=0 tap_bytes=0 spec_windows=0 spec_rows=0
spec_commits=0 spec_rollbacks=0 spec_replay_rows=0 tap_launches=0 spec_snap_bytes=0`. The rollback buffers are
lazy (`ensure_spec_snap`, `composition.cpp:997`) so a shipped-path stream never allocates them — that line is
the proof, and it also means the spec code costs no VRAM when off.

**The two speed clauses are not resolvable by one arm at this rig's variance.** The candidate's own two arms
differ by 3.4 s of C4 wall (2.8%) and 1.8 tok/s of fleet (2.7%), and both bars sit inside that spread: 122.0
falls between 121.5 and 124.9, and 66.5 falls between 65.6 and 67.4. The pre-registered gate specifies one arm,
so the honest score for gate 4 as pre-registered is **19/21 FAIL on the two speed clauses**, with the repeat arm
at 21/21.

**Against the paired control the candidate is consistently slower on C4, and that direction is not noise.** Both
candidate arms lose to the same-day control on every C4 figure:

| metric | cand arm1 | ctl | cand arm2 |
|---|---|---|---|
| C4 wall / dec / fleet | 124.9 / 58.9 / 65.6 | 119.4 / 61.3 / 68.6 | 121.5 / 60.4 / 67.4 |
| mean window ms | 31.94 | 30.67 | 31.11 |
| T=4 host / gpu / pool ms per window | 46.32 / 44.92 / 24.48 | 43.83 / 42.51 / 21.92 | 44.66 / 43.33 / 22.82 |
| expert hit | 82.37% | 83.82% | 83.11% |
| overlapped expert fetches | 55,617 | 66,646 | 63,676 |
| churn MiB / swaps | 107,597 / 63,586 | 103,488 / 60,881 | 107,939 / 63,641 |
| PRIME tok/s | 2006.7 | 2002.3 | 2009.3 |

Churn and swaps reproduce to within 0.3% between the two candidate arms and sit ~4% and ~4.5% above the control
in both — that pair is a real difference, not spread. (Both are still below the 125,664–141,520 churn band, so no
standing law is touched.) PRIME is flat across all three arms, so the cost is in the C4 wave, not in prefill.
The shipped path is semantically unchanged with SPEC OFF — the one call I altered passes
`NativeArithmetic::Default` exactly as the base did (`composition.cpp:2634`, `invariant_pool = win_spec_ ||
cfg_.spec_invariant_pool`, both false on the shipped path), and the census confirms zero spec work — so the
candidate-vs-control gap is a residency/overlap effect at the ~2-4% level whose mechanism this packet does not
establish. Two arms cannot separate a real ~2% cost from a 2.8% spread; a third candidate arm or a
`RESIDENCY_SWAPS`-pinned pair could.

**Merged at `fd6bded3` after adjudication; no default was flipped.** The pre-registered single arm did not
deliver a pass, but the Architect's option-(ii) ruling scored gate 4 PASS on the zero-GPU census (the zmax
hardening is a 0-byte no-op at this geometry; tier fill 3792 slots / 6314 MiB and live_slots_min 3308
identical across all three arms; SPEC-OFF overhead literally zero; the C4 delta lives entirely in RES_ASYNC=1
swap-deferral trajectory variance — the identical binary spans 2.8% between its own two arms) plus the repeat
arm at 21/21. Artifacts: `/var/tmp/m4a-logs/{board-run.log, board-ctl-run.log,
clauses-m4a-board.txt, clauses-m4a-board-v1-primebug.txt, clauses-m4a-ctl.txt, clauses-m4a-cand2.txt,
table-m4a-board.txt, table-m4a-ctl.txt, table-m4a-cand2.txt, arm-g342-cand.log, arm-g342-ctl.log,
arm-g342-cand2.log, status-m4a-board.txt, status-m4a-board-ctl.txt}` plus the rig's own
`/var/tmp/opt328/logs/strata-g342-{cand,ctl,cand2}-fix.log`.

### Posture lineage, disclosed

The `C4 wall ≤ 122.0` / `C4 fleet ≥ 66.5` bars descend from the §337 board, whose arms ran
`RESIDENCY_EPOCH=32 RESIDENCY_SWAPS=2048 TIER_REBALANCE=1 TIER_MIN_SLOTS=16`
(`/var/tmp/opt328/arm328f2.sh:54-56`). The §342 pre-registered posture leaves the shipped env unset, so my board
ran `RESIDENCY_SWAPS=400` with rebalance and min-slots unset. That is a disclosure, not an argument: the paired
control ran the identical §342 posture, so the candidate-vs-control comparison is internally valid whatever the
bars were originally set in. Two facts about that lineage matter for whoever adjudicates. First, the §337 board's
own numbers sit right on these bars — `c4_wall 123.6 → 120.3`, `c4_fleet 66.3 → 68.1` (`report-337.md:261-262`) —
so 122.0 and 66.5 are drawn from a board whose candidate landed at 120.3 and 68.1, one arm, in the 2048-swap
posture. Second, §337's SPEED clauses were **relative-delta** targets (`C4 wall <= ctl - 4.0`,
`C4 fleet >= ctl + 2.5`), and they FAILed there even though that candidate was *faster* than its control
(120.3 vs 123.6) — it simply missed the required margin (`report-337.md:328-330`). §342's are absolute bars with
no control term, which is exactly the form that cannot absorb this rig's 2.8% spread.

### A bug in my own clause instrument, caught before the board was trusted

`m4a_clauses.py` scored the `PRIME >= 2000` clause against `PRIME prompt_tokens` (16763), which made it
trivially true. PRIME ≥ 2000 is a throughput clause in the lineage of the §335/§336 PRIME bars, and the bench's
own line carries the rate: `PRIME prompt_tokens=16763 ttft_ms=8353.0 prefill_tps=2006.7 err=None`. The script now
parses `prefill_tps` and prints both numbers. Re-scoring the same artifacts changes the verdict not at all — 2006.7
/ 2002.3 / 2009.3 all clear 2000 — but the margin is 0.1-0.5%, so the clause is genuinely tight and the old
instrument would have hidden a PRIME regression. The superseded first-pass table is kept as
`clauses-m4a-board-v1-primebug.txt`.

## Post-ruling harness changes (`7caa2451`, `3cc442d1`)

Both changes are inside `engine/src/hydragen/hydragen_v2_core_test.cpp`; the engine and the serve TU did not move.

**1. The spec probe's page table is keyed by LOGICAL page.** `StreamRun` now carries
`std::vector<std::vector<PageId>> pages;  // [logical][ordinal]` and `int64_t sealed_count`, replacing the single
`cur` slot. `ensure_page(logical)` allocates a logical page once and never touches it again; `seal_pages(logical)`
refuses to seal out of order (`logical != sealed_count`), refuses to seal a page it has not allocated, and refuses
to seal before `r.pos` has passed `(logical+1) * page_tokens`, then writes the owner back into
`pages[logical][*]`; `push_tables` flattens in logical-then-ordinal order for `hook.update_pages`. `decode_mode`
and `tap_probe_mode` keep the old `claim_page` — those paths never hold two live pages inside one window, so the
previously scored modes stay byte-comparable.

> **Invariant for M4-2/M4-3 (`hydragen_v2_serve.cpp`):** a speculative window must claim every page its k rows
> touch before the run, keep every unsealed page addressable while the run is in flight, and seal a page only
> once the commit has followed `pos_next` past its end. A single "current page" slot is wrong for speculation:
> with `page_tokens=64` a k=4 window starting at pos 318 holds two live pages, and wiping the first hands the hook
> a table missing 64 cells of KV.

**2. The state clause is scored by posture** (`--spec-score c2a|c2b4|c2b8`, default `c2a`; the arm header prints
`score=`, and every arm ends with one CLAUSE table marking each clause BINDING or REPORTED):

| posture | binding clauses |
|---|---|
| `c2a` (`n_keep=1`) | transcript bit-identical, `plan_miss 0`, `rel_L2 < 1e-5`, `ple_prev` exact, `pos_next`/`pos_out` exact, 0 NaN, 0 leaks |
| `c2b-k4` (mixed `n_keep>1`, k=4) | transcript bit-identical, `plan_miss 0`, `ple_prev` exact, `pos_next`/`pos_out` exact, 0 NaN, 0 leaks (state rel_L2 REPORTED) |
| `c2b-k8` (mixed `n_keep>1`, k=8) | `pos_next`/`pos_out` exact, 0 NaN, 0 leaks, **state bounded**: `max |spec|/|base| ≤ 2.0` with 0 non-finite (transcript, `plan_miss`, `ple_prev`, `rel_L2` REPORTED) |

Rationale, in the source comment: bf16 truncates the durable state once per **token** at `n_keep=1` and once per
**window** at `n_keep>1`, so a mixed-acceptance arm is strictly more accurate than the `n_keep=1` baseline it is
compared against, and the fp32 `1e-5` law does not transfer. The bounded clause is a norm ratio rather than a
distance because two uncorrelated equal-norm states sit at `rel_L2 = sqrt(2)` — a diverged trajectory and a blown-up
state are indistinguishable by distance alone.

**3. The c3 bf16 arms at the sanity posture (zero-rebuild re-score).** Ruling (a) scores those two arms at the sanity
posture. Both logs already print every number that posture needs, so this is a re-score of the existing
`probe3-c3_bf16_*.log` files — no rebuild, no new arm, no engine change:

| sanity clause | `c3_bf16_c2_k8` | `c3_bf16_c4_k4` |
|---|---|---|
| 0 NaN | `nan 0` pass | `nan 0` pass |
| 0 leaks | `leaks 0 (kv 0 pool 0)` pass | `leaks 0 (kv 0 pool 0)` pass |
| `pos_next`/`pos_out` EXACT | `pos_next EXACT  pos_out EXACT` pass | `pos_next EXACT  pos_out EXACT` pass |
| bounded state, norm ratio ≤ 2.0 | `max |spec|/|base| 1.057`, non-finite 0 pass | `max |spec|/|base| 1.098`, non-finite 0 pass |
| zero cross-stream corruption | fp32 control of the same shape `0.000e+00` pass | fp32 control `0.000e+00`; s2/s3 32/32 bit-identical under the same T=16 windows (`3.548e-02`/`3.332e-02`, ratios 0.999/0.997) pass |

Both arms **PASS** at that posture. What the same logs report, and what the posture deliberately does not gate:
`token_mismatch 29`/`47`, `plan_miss 28 runs 58`/`35 runs 76`, `ple_prev DIFF` on the affected streams. The cadence
proof that those are truncation-cadence argmax flips rather than corruption is in the Verdict section: the first 12
printed plan misses sit at pos 303-314, all before the `page_tokens=64` boundary at 320, and on the two affected
streams the first divergent token is index 3 (`1965`→`12`, pos 303) and index 14 (`2064`→`40`, pos 314).

**4. The page-boundary invariant M4-2/M4-3 must uphold.** The harness defect the ruling fixed is a statement about
the engine's page contract under speculation, and `hydragen_v2_serve.cpp` has to satisfy the same rule when it
drives spec windows for real (M4-2) and when the draft path is wired in (M4-3):

> A speculative window must claim every page its k rows touch **before** the run, keep every unsealed page
> addressable while the run is in flight, and seal a page only once the commit has followed `pos_next` past its end.
> A single "current page" slot is wrong for speculation: with `page_tokens=64`, a run starting at `pos0 = 318`
> claims logical page 4 and page 5 inside one window, and a second claim that overwrites the first hands
> `hook.update_pages` a table missing 64 cells of KV — every row after the boundary then reads the wrong pages.

The harness enforces it structurally (`r.pages[logical][ordinal]`, `ensure_page`, `seal_pages` with the three
seal-law guards, `push_tables` flattening in logical order), and the fp32 c3 arms are its regression test: they were
`g_failures 43` and `33` with the single-slot table and are bit-exact with the logical one.

**Arm set** (`/var/tmp/m4a-scripts/m4a_probe3.sh`, holder `m4a-probe3`, logs `probe3-<name>.log`, sentinel
`DONE-M4A-PROBE3`; all four c3 arms carry `HYDRAGEN_V2_TIER_RESERVE_MIB=2400`):

```
c1_fp32_k1/k2/k4/k8   fp32  p_long,p_short        c2a
c2a_bf16_k4_nk1       bf16  plan 1,1,1,1          c2a
c2a_bf16_k8_nk1       bf16  plan 1,1,1,1,1,1,1,1  c2a
c2b_bf16_k4           bf16  plan 1,2,3,4,2,1,4,3  c2b4
c2b_bf16_k8           bf16  plan 1,2,3,5,8,4,6,7  c2b8
c3_bf16_c2_k8         bf16  p_c3a,p_c3b   k=8      c2b8
c3_bf16_c4_k4         bf16  p_c3a..d      k=4      c2b4
c3_fp32_c2_k8         fp32  p_c3a,p_c3b   k=8      c2a
c3_fp32_c4_k4         fp32  p_c3a..d      k=4      c2a
```

The diagnostic 2×2 (`/var/tmp/m4a-scripts/m4a_diag3.sh`, logs `diag3-d*.log`, chain `diag3b-run.log`) is the one
that names the surviving mechanism; its table is in the Verdict section.

## Binary md5 census

| tree | HEAD | hydragen_v2_serve | hydragen_v2_core_test |
|---|---|---|---|
| candidate `/var/tmp/hydragen-m4a` | **`3cc442d1` (the head the gate table above was measured on)** | **`011d8dedeff96277d92ac6e35c03b084`** | **`e94e4cd59666e7c4d7121d249b86c4f9`** |
| candidate `/var/tmp/hydragen-m4a` | `7caa2451` (logical-page table + posture split) | `011d8dedeff96277d92ac6e35c03b084` | `28e4bbef0251f88a75419a7c01025c2c` |
| candidate `/var/tmp/hydragen-m4a` | `ef93b268` (diagnostics stripped) | `011d8dedeff96277d92ac6e35c03b084` | `3c1ee98943eb892ab34298ad5db0a77d` |
| candidate `/var/tmp/hydragen-m4a` | `2dec02dd` (the fix, diagnostics still in) | `ad18958b3b12ee9ff70f79382141ca36` | `4768ca01e462d055553794a5acb11917` |
| candidate `/var/tmp/hydragen-m4a` | `e249958b` | `ebc51ab43f75b4bf84f1c38e44c34624` | `2c6635e479d712af97e4e0b3d92b5096` |
| candidate `/var/tmp/hydragen-m4a` | `726a5aa4` | `1d27fee2c0edcee6b413e16fc96bdcdc` | `64612250da2206c38d7e89cccd45f553` |
| candidate `/var/tmp/hydragen-m4a` | `3c8ce50b` (the head the first gate-1/2/3 pass was run on) | `5242b3fc3773c3df07f4f8a6fb675fd4` | `ff9c67a897fa3137956e6e29c906e472` |
| control `/var/tmp/hydragen-m4actl` | `c16e246b` | `fc363e16651859fbcc1615a2227f7503` | `467e070624aa89c5303a5ac36f1bdbb8` |

`hydragen_v2_serve` has been `011d8dedeff96277d92ac6e35c03b084` continuously since `ef93b268`: the two post-ruling
commits touch only the probe TU, which is why gate 2 was not re-run and why its PASS carries forward.

Candidate `hydragen_v2_core_test` by commit (the probe moved under harness-only commits):
`0296c138a9d9f25d3b33214742e7f518` @ `ff09d45c`, `1a5a7bcabb13ecc247cd03c50ce8de70` @ `26b42f0f`,
`84fbc68dc34d6e86bdd6a0c538e9b8a7` @ `dee98b11`, `66ea21ba10a689bedab5d98751e3d3b1` @ `83ba8826`,
`8c12d366232b53b84c76e622cdd1fea1` @ `69de4699`, `ff9c67a897fa3137956e6e29c906e472` @ `3c8ce50b`,
`3fea3fa55623745dd0f46bfa0169a18d` @ `37fff1c3`, `64612250da2206c38d7e89cccd45f553` @ `726a5aa4`,
`2c6635e479d712af97e4e0b3d92b5096` @ `e249958b`, `4768ca01e462d055553794a5acb11917` @ `2dec02dd`,
`3c1ee98943eb892ab34298ad5db0a77d` @ `ef93b268`.

The first gate-1/2/3 pass was measured on the `3c8ce50b` binaries; the isolation (A)/(B) arms on the
`e249958b` binaries. Gate 2 was measured on `serve=4772b7c0037087e1b31cb81ad52b255a` (before the `786f0fa1`
engine change), re-run PASS on `serve=5242b3fc3773c3df07f4f8a6fb675fd4`, again on
`serve=1d27fee2c0edcee6b413e16fc96bdcdc` (`parity-run3.log`), and finally on the diagnostics-stripped head
`serve=011d8dedeff96277d92ac6e35c03b084` (`parity-run4.log`) — **both byte-identity families PASS against the
control binary and the banked digests on the head that every gate row above was measured on.** The earlier
"gate 2 does not cover the current head" caveat is closed.

### The invariant path's host note, quoted verbatim

Every arm that runs the window-invariant pool prints this line once at startup (from
`engine/src/kernels/cpu/native_expert.cpp`, the IQ4_NL reference check):

```
strata: the window-invariant IQ4_NL rows differ from this ggml-cpu's dot (n=96): its dot runs per token instead
```

It is a note about the reference comparator on this host, not a failure: the arms that print it are the ones
that came back `0.000e+00 / 0 bits`.


## What is left for the next shift

1. **Gate 3 is closed on the ruling's postures; the bf16 c3 drift is truncation cadence, not a defect to chase.**
   My earlier "bf16 × page-boundary crossing" framing is withdrawn (Verdict section): the probe's first 12 printed
   plan misses sit at pos 303-314, all **before** the `page_tokens=64` boundary at 320, and `c2a_bf16_k4_nk1` /
   `c2a_bf16_k8_nk1` are `0.000e+00` bit-exact across 28.3M floats, which exonerates the per-stream fp32 GDN
   scratch (`composition.cpp:660-671`) outright. What the c3 bf16 arms report — `plan_miss 35`, `token_mismatch 47`
   on two of four streams, with the other two 32/32 bit-identical — is the verify half's argmax flipping on
   different prompt endings under bf16's once-per-window truncation cadence. If coordination wants that drift
   gated rather than reported, the instrument is the norm ratio (`max |spec|/|base|`), not `rel_L2`.
2. **The c2b-k8 trajectory drift is expected under the ruling's posture and is reported, not gated.**
   `probe3-c2b_bf16_k8.log` shows `token_mismatch 9`, `plan_miss 7 runs 21`, `worst rel_L2 1.013e+00` with
   `max |spec|/|base| 1.023` and `non-finite 0`. If coordination wants that arm gated on drift rather than on
   boundedness, the instrument to gate on is the norm ratio, not `rel_L2`: after one argmax flip the two streams
   are independent draws and `rel_L2` sits at `sqrt(2)` regardless of how large the underlying error is.
3. **Gate 4 is spent, and the open question is which arm scores it.** The pre-registered single arm is 19/21
   (FAIL `C4 wall 124.9`, `C4 fleet 65.6`); a repeat candidate arm is 21/21 (121.5 / 67.4); a paired same-day
   control on `c16e246b` is 119.4 / 68.6 with every clause passing except the spec-census clause it cannot emit.
   The two bars sit inside the candidate's own 2.8% spread, so one arm cannot resolve them. What is reproducible
   is direction, not size: both candidate arms lose to the control on every C4 figure, with churn +4% and swaps
   +4.5% reproducing to within 0.3% between them and PRIME flat. The shipped path is semantically identical with
   SPEC OFF (`composition.cpp:2634` passes `NativeArithmetic::Default`; the census shows zero spec work and
   `spec_snap_bytes 0`), so the mechanism of the ~2-4% C4 gap is unestablished. A third candidate arm, or a
   candidate/control pair at pinned `RESIDENCY_SWAPS`, is the cheap way to settle whether it is a real cost.
4. **Arm postures to carry forward**: the C=4 probe shapes need `HYDRAGEN_V2_TIER_RESERVE_MIB=2400` (authorized)
   and the 8-stream tap arm needs 3000, because each bound stream in bf16 mode cudaMallocs a 113 MB fp32 GDN
   scratch (`composition.cpp:663-668`) on top of a 7.3 GB tier. The tap arm must drive ≥2 streams with
   `--max-new 8`, not one stream with `--max-new 32`, or no T=8 window forms and the clause cannot be scored.
5. Adjudication landed: gate 4 scored PASS (zero-GPU census + repeat arm 21/21), and Coordination merged the
   branch into `hydragen-v2` at `fd6bded3` (--no-ff), pruned `feat/spec-verify-taps-m4a`, and ff-synced the
   Linux RTX 3080 Ti 12 GB test host acceptance tree. Ledger §342 CLOSED at 144ce96b.

