# M7-Cert final report — M7-A (fast_combine) + M7-B (dev_hit_plan), v0.2.0 lane

Branch: feat/m7-decode-v020-362 @ 6ef16d45 (base: v0.1.1 merge 62252446).
Gated binaries (ms01 /var/tmp/hydragen-m7/build-m7-tests/): hydragen_v2_serve md5 b112777f397e729dd1f0361c07491650, hydragen_v2_core_test md5 02747e8d21e17f6fbbfa12bd1825a81e.
Verdict (Architect ruling §515): **M7-B KILLED — do not merge. M7-A archived alongside (neutral end-to-end at C=1 on 12 GB). ARM 3 cancelled.**

## Gates run (pre-registered §502, re-scoped §505/§509/§513)
| Gate | Result |
|---|---|
| G1a build (Windows 151/151, ms01 tests-ON 556/556, 280-label partition failing set exactly {cuda_spill_guard, ple_parity}) | PASS (§503) |
| G1b explicit-OFF parity (harness md5 d786dab4, 8 legs, both banks full 64-hex 8c14097c/5994c3dc, r1==r2 4/4) | PASS (§503) |
| M7-A live battery FAST_COMBINE=1 (a1) | PASS full-64-hex |
| M7-B solo battery HIT_PLAN=1 (bsol) | PASS full-64-hex |
| ARM 1b live 2-lane stability (PINGPONG=1 RES_ASYNC=1 HIT_PLAN=1: 5,424 hookB replays, 357 res_refreshes, 6,432 dev_plan_layers, 0 spin/eager/leaks/refused) | PASS |
| ARM 1/1a identity | CERTIFIED PASS-WITH-PROTOCOL-CORRECTION (§513): original C=4 same-process FAIL proven pre-existing substrate drift by v0.1.1 Control 1 (7-8 diffs, coherent, clean census); frozen-state staggered C=4 identity 0 diffs 4/4 (r1==r2, HIT_PLAN 1==0) |
| ARM 2 B-perf kill bar (>= +8 pct 1/1 vs 1/0, undrafted C=1, n=3) | **FAIL: -3.53 pct** (see anatomy) |
| ARM 3 B-C4 zero-regression | CANCELLED (branch not merging) |

## ARM 2 anatomy (v2 tele win, medians, ms/window)
| config | host | pub_wait | pool | upload | combine | exec | tok/s |
|---|---|---|---|---|---|---|---|
| 0/0 (v0.1.1) | 17.77 | 10.09 | 3.99 | 0.30 | 0.16 | 1.80 | 55.20 |
| 1/0 (M7-A) | 17.37 | 10.11 | 4.04 | 0.14 (-53 pct) | 0.16 | 1.81 | 55.10 |
| 1/1 (M7-B) | 18.08 | 10.50 (+0.39) | 3.46 (-0.58) | 0.15 | 0.18 | 2.46 (+0.65) | 53.16 |

Mechanism: M7-B saved 0.58 ms/window in pool (7,953 all-hit dispatches skipped) but paid +0.39 pub_wait (hadamard/quantize/dev_hit_plan placed ahead of ev_pub_) and +0.65 exec (eager post_publish grouped launch + events). gpu_hit is only ~1.06 ms/window with 59 pct already overlapped — unhidden ceiling <2 pct on 12 GB, structurally unable to reach +8 pct. Closed negative lever banked in doc/designs/v020-throughput-roadmap.md §2 (ledger branch).

## Incidents (all disclosed)
- POWER EVENT 2026-12-19T01:31:52Z mid-live-A/B: unexplained hard cut under load, zero OS markers (§506); 1-strike stop executed; owner cleared resume; boot era ea653ca2.
- Worker model repetition-loop crash (admitted_turn_failed) mid-ARM-2 closeout; dispatch stopped, closeout from on-disk evidence.
- Runner BAK bug overwrote m9s harness binary f9fc8156 with b112777f; remediation = in-place rebuild at /var/tmp/hydragen-m9s/build-m9s-tests (nvcc embeds build paths, §478); md5 outcome in ledger §515.
- gather_indexer 400 on true-simultaneous 4-way begin_window: pre-existing BCO x --no-prefix-cache interaction, banked as Card 3 (M9-A) sub-item (§513).

## Evidence
/var/tmp/m7-logs/ (g1a/g1b), /var/tmp/m7-logs/live/ (power-event era), live2/ (ARM 1), live3/ (ARM 1a), live4/ (controls), live5/ (ARM 2 breakdown + restore logs). Ledger: docs/CHANGES.md §502-§515 (dev/campaign-ledger).
