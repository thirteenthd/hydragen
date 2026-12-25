# §346 M4-4A — GPU Top-64/argmax sampling + PCIE_FRAC calibration sweep (worker packet)

Worker: Orca task_56cd91313b2c, dispatch ctx_9eeb6a4d9376, session 9d578d5b-afee-46f4-8e98-a696be07be35.
Base: hydragen-v2 @ dac26d31. Branch: feat/gpu-topk-pcie-m4d1 (pushed tips only; gated binaries built on the Linux RTX 3080 Ti 12 GB test host from the pushed tip).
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
| c18aa839 | fix free_window chained-nullptr type error (float* = int32_t* rejected by gcc; found by the Linux RTX 3080 Ti 12 GB test host cand build) |
| c71505b5 | unit [v2_gpu_topk] sampler bit-identity loops skip the NaN row (see Gate 1 round 1) |

## 3. the Linux RTX 3080 Ti 12 GB test host layout + binaries (md5s)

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

Verdict (DONE-M4D1-PARITY, VERDICT: PASS, banked parity-driver.log; 9 arms, bench.lock held by m4d1-parity, cand md5 ae9a34dc throughout):
- pin family (C2 keys 0, PIN): m_ctl_pin == m_cand0_pin == m_cand1_pin == `8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d` (the §344/§345 banked pin sha), n_T=128, 0 NaN; identical censuses across the three (graph replays 5952 nodes 1163 repatches 192 failures 0; expert hit 163109/182400 identical; census windows 140 rows 380 leaks 0).
- up family (C2 keys 0, unset): m_ctl_up == m_cand0_up == m_cand1_up == `5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae` (the banked up sha), 0 NaN; expert hit 128581/182400 identical across the three.
- GPU_TOPK=1 (m_cand1 arms) is byte-identical to GPU_TOPK=0 (m_cand0) and to the ctl in both families — the default-ON justification holds.
- shipped posture (C2 keys ON, env unset): m_ctl_full `c9f9a30bb8b8a3aa`, m_cand_full `3ed1fef76760fe91` — both values are the §345-banked non-deterministic C2-ON pair (RES_ASYNC=1 timing; §345 close-out banked the same two hashes across ctl and cand, swapped). No new hash value; identity not demanded in this posture by the §339 ruling, and the pre-registered Gate 2 clause covers the pin/up families.
- report-only m_cand_pc020 (HYDRAGEN_V2_PCIE_FRAC=0.20): ran clean, 0 NaN, sha ea72944e64deef8c — staged transport engaged (pcie entries 957 groups 957 in the census).
- SPEC-OFF engagement censuses on cand: tap_bytes 0, spec_snap_bytes 0, spec_windows 0, specpilot off, draft mode off vram_mib 0 — all zeros as required.
- cand GPU_TOPK banner present (`346 M4-4A - GPU_TOPK 1`), ctl banner absent (pre-346 binary).

## 7. Gate 3 board round 1 (g346-candoff / g346-draft50) — POISONED by harness bug, no verdict recorded

The first board run (21:00:59Z) completed both arms in ~0s of board wait time. Root cause (my m4d1_board.sh clone): arm() omitted `local i=0` (present in the sweep clone, dropped in the board clone), and on a fresh OUT dir the `$STATUS` file did not exist when the before-counts were captured, so `grep -ac` printed nothing and the wait condition `[ "" -le "" ]` raised "integer expected" and evaluated false — the wait loop was skipped. The runner detaches itself (`exec setsid --fork bash "$0"`), so the board believed arm A had finished, released the lock, and launched arm B while arm A's runner was still live. The two runners then interleaved: each `stop_all` pkills every serve/server.py, so arm B killed arm A's engine mid-LEG-B and arm A's runner later booted its own engine into arm B's port window; two engines contended for 8181 and RAM and the Linux RTX 3080 Ti 12 GB test host thrashed (sshd banner stalls) for ~15 minutes.

Recovery (21:16-21:19Z): ssh returned, all m4d1 runners/engines/rigs killed (bracket-guarded pkill patterns — the first unguarded attempt self-killed the ssh session, disclosed), bench.lock cleared, memavail back to 59 GiB, no stray processes. Round-1 artifacts under /var/tmp/opt346 (g346-candoff*, g346-draft50*) are preserved on disk, unmeasured and unjudged — no scored arm verdict was recorded, so the never-re-run law is not engaged.

Fixes (disclosed verbatim):
- m4d1_board2.sh generated from m4d1_board.sh by m4d1_board2_build.py (asserted substitutions, diff banked): (1) new slugs g346b-candoff / g346b-draft50 (slug-never-reused law); (2) `local i=0` in arm(); (3) before-counts and in-loop counts guarded with `${v:-0}`; (4) `mkdir -p /var/tmp/opt346; touch $STATUS` at board start; (5) sentinels DONE-M4D1-BOARD2 / DONE-M4D1-BOARD2-FAIL.
- m4d1_sweep.sh patched in place by m4d1_sweep_fix.py (same count guards + touch; the script had never been executed, so in-place edit touches no live runner; its slugs g346-fr015/020/025 were never consumed).

## 8. Gate 3 Arm A (g346b-candoff) — ALL CLAUSES PASS

Board2 ran 21:19:16Z-21:28:16Z under bench.lock (lock-take md5s serve=ae9a34dc82168a8a39eb0cd5da903a69 coretest=9d02253705250ac2bb6c4bebf0da50be — identical to the Gate 1 R2 binaries). wave-fix rc=0, fills 1.00, canary 5/5.
Key clause values (full table clauses-m4d1-board2.txt):
- logits read-back TOTAL 16.0 ms over 10246 rows (0.00 ms/row) — bar ≤150 ms. The §345 same-shape baseline was 1727.2 ms over 10246 rows: a 108x cut on the measured instrument (the pre-registered 1940x is the per-row byte ratio 993 KB -> 512 B).
- PRIME 2004.0 (bar ≥2000); C1 dec 56.3 (bar ≥51.5); C4 wall 119.7 (bar ≤122.0); C4 fleet 68.4 (bar ≥66.5).
- Integrity: cross_leaks 0, verify_mismatch 0 (checked 209), leaks 0, oom 0, warn_2065 0, 0 NaN, spin 0; SPEC-OFF censuses all 0; graph captures 4 repatch_failures 0 spin_wait_nodes 0 eager_fallbacks 0.
- live_slots_min (report) 3308; GPU_TOPK banner = 1; pcie entries 0 groups 0 (PCIE_FRAC unset = OFF, as scored).

## 9. Gate 3 Arm B (g346b-draft50) — 1 binding FAIL (C4 wall)

Same binary, same session, `--draft dflash2 --draft-model .../qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack --spec 6 --draft-conf 0.5`, GPU_TOPK=1, SPECPILOT=0, PCIE_FRAC unset.
- PASS: PRIME 1987.0 (≥1920); C1 dec 70.7 (≥70.0 — first bar clearance in the campaign; §344 flat-conf was 69.8); live_slots_min 2972 (≥2950); draft vram_mib 417 (≤440); spec_keys 5 captures 5 (≤11); spec_repatch_failures 0; spec_spin_wait_nodes 0; graph captures 4 repatch_failures 0 spin_wait_nodes 0 eager_fallbacks 0; canary 5/5; c1_fill/c4_fill 1.00; verify_mismatch 0 (checked 173); cross_leaks 0; leaks 0; oom 0; warn_2065 0; 0 NaN; multi_spec_win 0 (SPECPILOT off); ring continuity report adopts 4 resets 3 invalidations 1; spec_replays 30720; logits read-back (report) 13.0 ms over 8290 rows.
- **FAIL: C4 wall 127.2 vs bar ≤127.0** — a 0.2 s (0.17%) miss. Context for adjudication (not a re-run request): the documented RES_ASYNC=1 C4 run-to-run spread is 2.8 pct (~3.6 s at this wall), and the §345/M4-3A draft-posture C4 walls banked 127.6-137.9. The never-re-run law stands: this is the recorded verdict.
- C4 fleet 64.4 (report-only on this arm); T=1..6 breakdown in the clause table (T4 n=2098 host 47.42 gpu 46.67 pool 25.73).

Scorer amendment (disclosed, per the scorer law): the frozen m4d1_clauses.py had the round-1 slugs baked in, so the board's own scorer pass scored the empty g346-* artifacts (42 None-FAILs, DONE-M4D1-BOARD2-FAIL sentinel). The verdict above comes from the read-only clone m4d1_clauses2.py — diff is slug strings only (3 lines, banked) — re-scoring the banked g346b logs; output clauses-m4d1-board2.txt. Table regenerated for g346b slugs (table-m4d1-board2.txt, report-only).

## 10. PCIE_FRAC calibration sweep — NOT RUN (hard stop)

Arm B's binding FAIL engages the pre-registered MERGE POLICY hard stop; the sequence halts before the sweep. Slugs g346-fr015/020/025 and g346-bonus remain unconsumed; the sweep harness (m4d1_sweep.sh, count-guard-fixed) is staged and ready if the Architect authorizes the table despite the Arm B miss.

## 11. Verdict summary

- Gate 1: PASS (round 2; failing ctest set exactly {#142,#338}, unit rc=0 with [v2_gpu_topk], NM clean).
- Gate 2: PASS (byte-identity at GPU_TOPK 0 AND 1 in both pre-registered families, matching the banked §344/§345 shas; shipped-posture pair is the known non-deterministic C2-ON pair).
- Gate 3 Arm A: ALL PASS (read-back 16.0 ms vs ≤150 bar; C4 119.7 vs ≤122.0).
- Gate 3 Arm B: FAIL on one binding clause (C4 wall 127.2 vs ≤127.0); every other clause PASS, including the C1 ≥70.0 bar at 70.7.
- MERGE POLICY: ANY scored FAIL -> HARD STOP, no merge. The worker did not merge; feat/gpu-topk-pcie-m4d1 (tip c71505b5) and all evidence are banked for Architect adjudication. The sweep and bonus arm were not run.
- Standing note for coordination: the §346 pre-registration commit af4252f2 lives on dev/v0.0.3-pipeline-rewrite and is NOT an ancestor of the feature branch; any future merge step must carry it.

## 12. HOLD STATE (coordinator disposition, 2026-12-10, task_4ce0bdd1ab9f)

Coordinator ruling recorded: hard stop held — no sweep, no bonus, no re-run, no clause edit. The board2 packet was independently re-read by the coordinator (g346b artifacts, clause files, board1 poisoning disclosure, kv-resident pins — all consistent; the 8192 draft50 pin matches §344's draft50 exactly, so comparability holds). Boarded to the Architect: (1) variance-accept the 0.2 s C4 near-miss per the §344 precedent (coordinator's lean, zero re-run); (2) authorize the staged PCIE_FRAC sweep + conditional bonus on the same md5-pinned binaries.
Correction to section 11's ancestry note, per the coordinator: af4252f2 on dev is by design — the ledger lives on dev/v0.0.3-pipeline-rewrite and hydragen-v2 merges never carry it; it stays out of the merge diff.

Preservation verified on the Linux RTX 3080 Ti 12 GB test host at 21:38Z (hold-dispatch probe): cand tree /var/tmp/hydragen-m4d1 @ c71505b5, ctl tree /var/tmp/hydragen-m4d1ctl @ dac26d31; md5s re-hashed and match build-md5.txt exactly (cand serve ae9a34dc82168a8a39eb0cd5da903a69, cand core_test 9d02253705250ac2bb6c4bebf0da50be, ctl serve 39765e4f370dd8e3cccb4e7f961e75bf, ctl core_test d3b85cb7d2f16209e7a795a8d7f91134); staged sweep harness m4d1_sweep.sh present with slugs g346-fr015/020/025 + g346-bonus unconsumed (0 artifacts); board1 poisoned g346-candoff/g346-draft50 artifacts preserved unjudged (13 files); scorer lineage intact (frozen m4d1_clauses.py + read-only clone m4d1_clauses2.py + clauses-m4d1-board2.txt + table-m4d1-board2.txt); bench.lock free; zero live m4d1/engine/rig processes; disk 11 G free.

## 13. PCIE_FRAC calibration sweep (AUTHORIZED by Architect ruling msg_3cbe842107bc via coordinator handoff msg_11112640a47a; REPORT-ONLY)

Run 2026-12-10T21:50:34Z-22:04:05Z via m4d1_sweep.sh (staged unchanged), slugs g346-fr015/020/025, same candidate binary md5-pinned at every lock-take (serve ae9a34dc82168a8a39eb0cd5da903a69, coretest 9d02253705250ac2bb6c4bebf0da50be), GPU_TOPK=1, DECODE_TELE=1, SPEC-OFF, waves 1,4, fixed-512 leg only. DONE-M4D1-SWEEP at 22:04:05Z, TABLE-RC=0 x3. Harness note (disclosed): the DONE token echoes to sweep-driver.log, not the status file, so the status-file watcher never fired; completion was read from the driver log.

| metric | FRAC=0.0 (g346b-candoff) | 0.15 | 0.20 | 0.25 |
|---|---|---|---|---|
| PRIME tps | 2004.0 | 1999.3 | 2012.4 | 2011.1 |
| C1 dec | 56.3 | 51.9 | 52.2 | 52.4 |
| C4 wall | 119.7 | 120.5 | 119.7 | 121.0 |
| C4 fleet | 68.4 | 68.0 | 68.4 | 67.7 |
| T=1 host/gpu/pool ms/win | 17.02/17.24/3.39 | 18.57/18.54/5.21 | 18.47/18.45/5.11 | 18.38/18.36/5.00 |
| T=4 host/gpu/pool ms/win | 44.66/43.92/22.84 | 45.00/44.20/23.08 | 44.62/43.85/22.73 | 45.38/44.61/23.46 |
| T=6 | n/a | n/a | n/a | n/a |
| win pub_wait/upload ms | 14.31/0.27 | 14.13/0.27 | 14.18/0.26 | 14.18/0.27 |
| pcie entries/groups | 0/0 | 65050/63969 | 93109/91069 | 161939/158126 |
| live_slots_min | 3308 | 3286 | 3286 | 3286 |
| canary | 5/5 | 5/5 | 5/5 | 5/5 |
| verify_mismatch | 0 (209) | 0 (243) | 0 (250) | 0 (240) |
| NaN (bench lines) | 0 | 0 | 0 | 0 |

T=6 note: the engine emits tele-T lines only for observed window token counts; the SPEC-OFF waves 1,4 posture produced T=1 and T=4 windows only (0 T=6 lines in all three logs). pub_wait/upload are per-window aggregates (v2 tele win), not per-T fields.

Bonus-arm condition evaluation (vs FRAC=0.0 row: C4 wall 119.7, C1 dec 56.3, 0 defects): fr015 C4 120.5 worse / C1 51.9 worse; fr020 C4 119.7 TIE-not-beat / C1 52.2 worse; fr025 C4 121.0 worse / C1 52.4 worse. NO frac beats FRAC=0.0 on C4 wall or C1 dec -> NO bonus arm run.

Calibration reading (report-only, for the owner's default ruling): staged PCIe transport engages cleanly and scales ~linearly with frac (65K/93K/162K entries), with zero defects at every frac, but it is net-negative on C1 decode (56.3 -> 51.9-52.4, ~7 pct) and flat-to-worse on C4 wall (within the documented 2.8 pct RES_ASYNC spread at fr020, worse at 0.15/0.25); the cost localizes to T=1 host/pool latency (pool 3.39 -> 5.0-5.2 ms/win). PRIME and live_slots_min are essentially flat (3308 -> 3286). This is consistent with the §329 bank ruling that synchronous PCIe share is net-negative at this posture.
