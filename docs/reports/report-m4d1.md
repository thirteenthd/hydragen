# §346 M4-4A — GPU Top-64/argmax sampling + PCIE_FRAC calibration sweep (worker packet)

Worker: Orca task_56cd91313b2c, dispatch ctx_9eeb6a4d9376, session 9d578d5b-afee-46f4-8e98-a696be07be35.
Base: hydragen-v2 @ dac26d31. Branch: feat/gpu-topk-pcie-m4d1 (pushed tips only; gated binaries built on ms01 from the pushed tip).
Pre-registration: af4252f2 (counter 298, on dev/v0.0.3-pipeline-rewrite; NOT an ancestor of this branch — coordination's merge step must carry it).

## 1. What shipped (engine diff, 6 authorized files)

- `engine/include/hydragen/v2_kernels.hpp` + `engine/src/hydragen/v2_kernels.cu`: `v2k::logits_topk64_rows` — 2-stage deterministic Top-64 per logits row (stage 1: grid (ne, 32) x 256 threads, register-staged chunks, 64 block-argmax rounds, owner kills the winner; stage 2: one block per row merges 32x64=2048 candidates and writes straight into mapped pinned host memory — no explicit D2H). Order law: value DESC, ties by strictly SMALLER id (matches serve.cpp `sample_row` strict `>` scans). NaN is dropped at load and never displaces a finite value; exhausted chunks pad (-INFINITY, -1).
- `engine/include/hydragen/composition.hpp` + `composition.cpp`: `Config::gpu_topk` defaults FALSE (the core_test arms stay byte-identical); serve arms it ON. `finish_window` ON-path launches the kernel over `head_logits_` in emit order and SKIPS the ne x 993 KB D2D into `c.logits`; `topk_val_row`/`topk_id_row` resolve through the same `emit_` list as `logits_row`. Scratch (256 KiB) and pinned (8 KiB) allocations are gated on `gpu_topk_` so the OFF arm moves no allocation and no launch.
- `engine/src/hydragen/hydragen_v2_serve.cpp`: `hc.gpu_topk = env_bool("HYDRAGEN_V2_GPU_TOPK", true)` (shipped default ON — legal only under the §344 SPEC_GRAPH precedent because Gate 2 proves byte-identity at ON; `HYDRAGEN_V2_GPU_TOPK=0` cleanly reverts to the full-row D2D + CPU `sample_row` path). New `sample_row_topk64` (temp<=0 -> top_id[0]; else reverses the descending 64 into the ascending list `sample_row` builds and runs the identical exp(lg-mx)/top_p/rng loop). All three read sites converted: decode `run_window`, solo-spec `run_spec_window`, multi-spec `run_spec_window_multi`. `E.ms_logits_sum`/`E.logits_rows` at ON measure the real post-sync topk-read + sample time (no D2H inside the timer).
- `engine/src/hydragen/hydragen_v2_core_test.cpp`: new `[v2_gpu_topk]` unit — verbatim transcriptions `ref_sample_row`/`ref_sample_topk64` (serve.cpp is a binary, not a library), order-law CHECKs, all-equal row keeps ids 0..63, 101-way boundary tie keeps the 64 smallest ids, +/-inf and extreme-finite ordering, NaN does not displace the finite max, exact set/order vs CPU sort on random rows, two-run byte-identity, fixed-seed bit-identity draws across 5 sampler shapes.

## 2. Commit chain (branch tips, all pushed)

| commit | what |
|---|---|
| 48bd4ff4 | 346 M4-4A engine change, 6 files +536/-23 |
| c18aa839 | fix free_window chained-nullptr type error (float* = int32_t* rejected by gcc; found by the ms01 cand build) |
| c71505b5 | unit [v2_gpu_topk] sampler bit-identity loops skip the NaN row (see Gate 1 round 1) |

## 3. ms01 layout + binaries (md5s)

- cand tree /var/tmp/hydragen-m4d1 @ c71505b5 (built from pushed tip; build logs build-m4d1-build.log / -build2 / -build3)
- ctl tree /var/tmp/hydragen-m4d1ctl @ dac26d31 FROZEN (built once, never rebuilt)
- harness + logs /var/tmp/m4d1-logs; board output /var/tmp/opt346

| binary | md5 |
|---|---|
| cand hydragen_v2_serve | ae9a34dc82168a8a39eb0cd5da903a69 |
| cand hydragen_v2_core_test (c71505b5) | 9d02253705250ac2bb6c4bebf0da50be |
| ctl hydragen_v2_serve | 39765e4f370dd8e3cccb4e7f961e75bf |
| ctl hydragen_v2_core_test | d3b85cb7d2f16209e7a795a8d7f91134 |

## 4. Harness inventory + mutations (verbatim disclosure)

Clones from the §345 chain, each header listing its NAMED CHANGES; diffs verified at deploy (m4d1_clone_build.py output banked):
- m4d1_build.sh (cand+ctl, noclobber lock, DONE-M4D1-BUILD on both branches)
- m4d1_gate1.sh, m4d1_parity.py, m4d1_board.sh, m4d1_sweep.sh, m4d1_run.sh, m4d1_mkcfg.py, table-m4d1.py, m4d1_clauses.py
- m4d1_build2.sh — follow-up after the composition.cpp type error: rebuilds ONLY cand, re-md5s all four binaries; ctl untouched.
- m4d1_build3.sh — incremental cand rebuild after the unit NaN-row fix; sentinel DONE-M4D1-BUILD3.
- m4d1_gate1_r2.sh — Gate 1 round 2 as a NEW script (round 1's script never edited). NAMED CHANGES: (1) FAILED-SET regex fixed to the m4c2 pattern `\(Failed\)` — round 1 used `\ (Failed\)`, whose unbalanced escaping made grep exit 2 and banked an empty FAILED-SET (the real set was {142,164,338}); (2) artifacts re-slugged -r2; (3) sentinel DONE-M4D1-GATE1-R2.
- m4d1_clauses.py amendments BEFORE its first scoring run (allowed; frozen after): (a) deduped a garbled c4_fill/c1_fill block; (b) tele-T regex `n (\d+)` -> `n=(\d+)` (real format `v2 tele T=%d n=%lld`); (c) `rb_ms = rb_rows = rb_per = None` init (missing read-back line crashed the clause instead of reporting it). Smoke-validated read-only against the banked §345 logs (m4d1_clauses_smoke.py, D=/var/tmp/opt328, slugs g345-candoff/g345-specpilot): every regex parses; values reproduce the banked §345 record (read-back 1727.2 ms over 10246 rows, C1 65.9, C4 130.9, live_slots_min 2900, draft vram 417). Frozen at that state.
- m4d1_parity.py amendment BEFORE its first run (allowed; never run before): the POP cleanup tuple was
  missing HYDRAGEN_V2_GPU_TOPK although the script's own header claimed it (named change 2) — added,
  py_compile re-verified. Behaviour was already safe (every cand arm sets the switch explicitly and the
  launcher env is clean), but the script must match its disclosure.
- Local scratch only: my own v1 board/sweep drafts were `rm -f`'d before writing v2 (no live runner touched).
- bench.lock: strict registered noclobber ~/g9/bench.lock at every GPU run (build/build2/build3/parity/board/sweep); Gate 1 ctest/unit/nm runs without the lock, exactly as the §345 m4c2_gate1.sh template did (no lock code in the template — precedent followed, disclosed).

## 5. Gate 1

Round 1 (DONE-M4D1-GATE1 FAIL, banked gate1-status.txt + ctest.log + unit-cand.log):
- ctest: 3 failed of 339 = {142 ple_parity, 164 hydragen_v2_core_unit, 338 cuda_spill_guard} — the clause regex bug above banked FAILED-SET empty; the real set is above.
- unit: rc=1, 6 failures, ALL in [v2_gpu_topk] sampler-comparison CHECKs on row 5 (the NaN row): `cpu 0 gpu 5`. Root cause: the shipped CPU argmax scan is degenerate when logits[0] is NaN (no `>` comparison against NaN succeeds, so it returns id 0), while the §346 kernel law (pre-registered: "NaN must not displace finite values") drops NaN and returns the finite max. Every structural CHECK passed (order law on all rows, tie laws, inf/extreme, NaN-top-1=5, no-NaN-in-output, exact set/order vs CPU sort, two-run byte-identity). The divergence is unreachable on the serve path: the gate census pins 0 NaN, and the kernel's NaN law is the pre-registered one.
- nm clean-sheet: PASS (strata_core_dflash2=0, generate/verify/mtp=0, strata_engine=0, hydragen_dflash2drafter=47, forbidden archive members=0).

Round 2 (c71505b5, DONE-M4D1-GATE1-R2 PASS at 2026-12-10T20:51:48Z, banked gate1-status-r2.txt + ctest-r2.log + unit-cand-r2.log):
- ctest -j1: 2 failed of 339, FAILED-SET exactly `142 - ple_parity (Failed);338 - cuda_spill_guard (Failed);` — CTEST-CLAUSE PASS.
- unit: rc=0, sections [vram_pool release_free], [dflash2_drafter], [specpilot_alloc], [v2_gpu_topk] all present, `== unit: PASS (0 failures) ==` — UNIT-CLAUSE PASS.
- nm clean-sheet on hydragen_v2_serve and libhydragen_v2_core.a: strata::core::Dflash2=0, strata::(generate|verify|mtp)::=0, strata_engine|StrataEngine=0, hydragen::Dflash2Drafter=47, forbidden archive members=0 — NM-CLAUSE PASS.
- GATE1-VERDICT: PASS.

## 6. Gate 2 (byte-identity, both TOPK modes)

Pre-run amendment (disclosed): the clone crashed at import with `dict(PIN, C2OFF, ...)` (two positional args); fixed to `dict(PIN, **C2OFF, ...)` on lines 30-31 before any arm ran (no lock taken, no GPU touched at crash time). py_compile re-verified.

## 7. Gate 3 Arm A (g346-candoff)

PENDING.

## 8. Gate 3 Arm B (g346-draft50)

PENDING.

## 9. PCIE_FRAC calibration sweep (report-only)

PENDING.

## 10. Verdict summary

PENDING.
