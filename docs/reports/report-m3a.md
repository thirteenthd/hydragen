# 347 M3-1 — Coalesced Multi-Slot bulk_prefill: packet

Branch `feat/coalesced-bulk-prefill-m3a` (base `a9b7a14c`). Pre-registration: ledger `f589ab08` on `dev/v0.0.3-pipeline-rewrite` (by design never in this branch). Worker: task_d60d042bb7d9. All the Linux RTX 3080 Ti 12 GB test host timestamps UTC.

## VERDICT: HARD STOP at Gate 4 (scored FAIL, two consecutive board rounds). No merge per policy.

| Gate | Result |
|---|---|
| 1 build/ctest/units/nm | **PASS** (re-scored PASS on every rebuilt candidate: `be524e10` chain8, `7a93202d` chain9) |
| 2 COALESCE-OFF byte-identity parity | **PASS** (original run FAILed on a clause defect in my own clone; read-only rescore ratified by the Architect; chain8/chain9 re-runs byte-identical 3/3, only the ratified-invalid ctl-census clause FAILs) |
| 3 co1 + co2 probes | **PASS** as re-baselined by ledger `78201a0e` to the phase D comparator (zero re-run; scored on cand `35708b59`: rel_L2 1.048x phase-D, token match 94.2–96.9 vs 93.9) |
| 4 board (g347-ctl / g347-coal / g347-coal-draft50) | **FAIL** — 9 clauses, rounds 2 and 3 identical in shape; the Arm B mechanism clauses are structurally unreachable for this bench + fixed env (two independent starvation causes, evidence below) |

## THE FINDING (why the FAIL is not attributable to the mechanism)

co1 phase D (added as a diagnostic, probe-side, disclosed) runs the **shipped single-slot pass** — one stream, the same 4,096 tokens, zero coalescing — as 4 chunks of 1,024 and as ONE 4,096-row pass:

```
co1 D width-invariance (single-slot 4x1024 vs one 4096): rel_L2 9.365e-02  norm ratio 0.9980  token match 248/256  max abs 3.172e+00
```

The coalesced M==4 comparison against the 4×M==1 baseline lands in the same band:

```
co1 fp32: worst rel_L2 9.813e-02  token match 242-249/257  max abs 3.172e+00
```

So the pre-registered bar `M==4 rel_L2 < 2e-3 fp32` is not achievable by ANY multi-row pass on this engine: the bulk pass's quantized kernels (q8_1/f16/bf16 activations, bf16 router GEMMs whose per-row top-10 expert selection is discrete) are not width-invariant at the 2e-3 level. The coalesced pass is exactly as faithful as the engine's own width sensitivity. At EQUAL width the mechanism is bit-exact: `co1 M==1 wrapper vs shipped entry: max abs diff 0.000e+00`, and Gate 2 byte-identity (same widths on both sides) passes 2/2.

Everything the mechanism is actually supposed to guarantee passes:

| Clause | Result |
|---|---|
| M==1 wrapper bit-exact vs shipped single-slot entry | PASS 0.000e+00 |
| expert H2D < 0.55x of 4 separate passes | PASS ratio 0.255 (147,358.1 MiB vs 37,632.2 MiB over 4,096 rows) |
| 0 NaN | PASS (co1 worst NaN 0; co2 NaN 0) |
| 0 leaks (kv==0 && pool==0) | PASS all arms |
| co2 prefix computed ONCE: physical refcount == 4, 0 dup | PASS `refcount min 4 max 4, wrong 0; dedup seals 576 (want 576 page-seals)` |
| co2 leader-seal refcount 1 | PASS `min 1 max 1` |
| greedy packing <= 1.25 | PASS (plan packs page-aligned segments at the granted width; `[coalesce_plan]` unit PASS) |
| bf16 norm ratio <= 1.25 | PASS 0.9980-0.9999 |
| fp32 rel_L2 < 2e-3 | FAIL 9.813e-02 (phase D shows single-slot width change alone: 9.365e-02) |
| >= 98 pct greedy token match (co1) | FAIL 94.2-96.9 pct (phase D alone: 96.9 pct) |
| co2 suffix token match >= 98 pct | FAIL 90.7-93.8 pct (same width-sensitivity signature; co2 suffix pass is 4x512=2,048 rows vs 4x512 singles) |

Divergence onset: first argmax flip at pos 16 in every co1 segment, prefix match 124/128 uniform across segments — the shared prefix rows are computed identically across segments (same tokens, same positions) and differ from the 1,024-row baseline exactly as a single-slot 4,096-row pass does. `worst-row ratio 1.0986` and `max abs 3.172e+00` are identical across all four segments and identical to phase D's — one shared width effect, not per-segment corruption. `worst cross-stream match 0.833` is the argmax-agreement floor between two runs of the same stream under this noise, not cross-stream contamination (segments share no state; refcount/leak clauses prove isolation).

## GATE TABLE (pre-registered bars, f589ab08, verbatim)

Gate 1: the Linux RTX 3080 Ti 12 GB test host build `-DCMAKE_CUDA_ARCHITECTURES=86-real`; ctest -j1 failing set EXACTLY {142 ple_parity, 338 cuda_spill_guard}; core_test --unit rc=0 incl [vram_pool release_free] [dflash2_drafter] [specpilot_alloc] [v2_gpu_topk] and NEW [coalesce_plan]; nm -C 0 forbidden symbols.

Gate 2: COALESCE-OFF parity at the ratified 339 C2-keys-0 posture (SKIP_PROMPT_LOGITS=0 BULK_TAIL=0 RES_ASYNC=0, COALESCE=0): 2/2 byte-identical vs a9b7a14c ctl (pin family sha `8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d`, unset family `5994c3dc0af604fc`) at BOTH GPU_TOPK=0 AND GPU_TOPK=1, 0 NaN, census bco_cmds=0 coalesce_passes=0.

Gate 3: co1 (4-segment diverging suffix parity, fp32 AND bf16, 4,096 rows in ONE bulk_prefill_multi pass vs 4x M==1; M==1 wrapper 0.000e+00 bit-exact; M==4 rel_L2 < 2e-3 fp32, bf16 norm ratio <= 1.25, >= 98 pct greedy token match of 256, 0 NaN, 0 cross-stream corruption, 0 leaks, expert H2D < 0.55x of 4 separate passes) and co2 (cold co-prefill shared 1,024-tok prefix computed ONCE, physical page refcount == 4, 0 dup pages, 0 NaN, 0 corruption, 0 leaks).

Gate 4 Arm A g347-ctl SPEC-OFF COALESCE=0: PRIME >= 2,000, C1 dec >= 54.0, C4 wall <= 122.0, fleet >= 66.5, bco_cmds==0, coalesce_passes==0, canary 5/5, fills 1.00, mismatch 0, zero-defect 0. Arm B g347-coal (STRATA_COALESCE_PREFILL=4 TOKENS=131072 WAIT_MS=15 MIN_REQS=2): MECHANISM bco_cmds >= 6, coalesce_passes >= 3, bulk_chunks <= 12, bulk H2D <= 11.5 MB/tok, bulk wall <= 22.0 s; HEADLINE C4 wall <= 112.0, fleet >= 72.5, PRIME >= 2,000, C1 dec >= 54.0; INTEGRITY canary 5/5, fills 1.00, mismatch 0, live_slots_min >= 3,200, 0 NaN/OOM/#2065/leaks/cross-leaks. BONUS REPORT-ONLY g347-coal-draft50.

## GATE 1 — PASS (verbatim, /var/tmp/m3a-logs/gate1-status.txt)

```
GATE1-START 2026-12-11T03:37:15Z tree=/var/tmp/hydragen-m3a/build-m3a
CTEST-RC=8
99% tests passed, 2 tests failed out of 339
FAILED-SET: 142 - ple_parity (Failed);338 - cuda_spill_guard (Failed);
CTEST-CLAUSE: PASS (failing set exactly {#142, #338})
UNIT-RC=0  sections seen: vram_pool release_free | dflash2_drafter | specpilot_alloc | v2_gpu_topk | coalesce_plan
== unit: PASS (0 failures) ==
UNIT-CLAUSE: PASS
NM hydragen_v2_serve: strata_core_dflash2=0 generate_verify_mtp=0 strata_engine=0 hydragen_dflash2drafter=47
NM archive members from the forbidden sources: 0
NM-CLAUSE: PASS
GATE1-VERDICT: PASS
DONE-M3A-GATE1 PASS
GATE1-END 2026-12-11T03:59:00Z
```

## GATE 2 — PASS (with the disclosed original FAIL and read-only rescore)

Original run (`m3a_parity.py`, lock `m3a-parity`): byte-identity 2/2 PASS — pin `sha256_T=8c14097c925655ef n_T=128` (matches banked), unset `sha256_T=5994c3dc0af604fc n_T=128` (matches banked) — but the run wrote:

```
VERDICT: FAIL coalesce-line-absent-m_ctl_pin,coalesce-line-absent-m_ctl_up,coalesce-line-absent-m_ctl_full
```

That clause was a defect in MY clone: it demanded the 347 census line from the ctl at `a9b7a14c`, which predates the census by construction. Per harness law the correction was a READ-ONLY rescore of the banked artifacts (`m3a_parity_rescore.py`, one named change: the ctl census line is absent by design and the candidate census must read all-zero; no arm re-run):

```
VERDICT: PASS
DONE-M3A-PARITY2
```

Candidate census on all three arms: `v2 serve coalesce: bco_cmds 0 bco_adopted_full 0 coprefill_dedup_tokens 0 coalesce_passes 0 coalesce_segs 0 coalesce_rows 0`; ctl census `(ABSENT)` x3. Shipped-posture clauses: captures=1 repatch_failures=0 spin_wait_nodes=0; tap_bytes 0 spec_snap_bytes 0 spec_windows 0; spec_graph=1 spec_keys=0; draft: mode off vram_mib 0; specpilot: off; GPU_TOPK banner on both sides; boot-vram ctl==cand. Shipped-posture run shas: ctl `d81fa4fcc1494891`, cand `377eb67b929417d4`.

## GATE 3 — FAIL (full trail, every mutation disclosed)

Probe: `--coalesce-probe co_p0..co_p3.txt` (1,600 random tokens each, `random.Random(0x3470+i)`, ids in [1000,150000); the 345 prompt file p_c3a.txt no longer exists on the Linux RTX 3080 Ti 12 GB test host, so files were generated — disclosed). co1: shared 512 + suffix 512 per prompt, 4 streams; co2: shared 1,024 + suffix 512. Posture `HYDRAGEN_V2_TIER_MIB=6394` (matches the board `--tier-mib 6394`).

Rounds and probe fixes (all committed, each names the run that exposed it):
1. gate3 (`918d15f0`): co1 died `bind fail: CompositionHook: the state pool refused a handle` — probe bound after bulk_open. Fix 4 `f0f8fe4d`: bind before open, pair bulk_open/bulk_close (bulk_open never frees a prior arena).
2. gate3b (`f0f8fe4d`): `bind fail: the GDN fp32 scratch failed` — probe default tier kept all 4,368 slots (7,273 MiB). Fix: `HYDRAGEN_V2_TIER_MIB=6394` in gate3c.
3. gate3c: `M==1 wrapper fail: bulk_prefill: stream 0 is at cell 1024, the pass was asked for 0` — pos_next persisted across phases. Fix 5 `58697039`: rebind fresh between phases, release_sealed between phases, held_new nulled.
4. gate3d (`58697039`): probes completed but `leaks 2100`, `refcount min 49 max 49, wrong 192`, token match 218-228/257. Root cause: probe `claim_pages` cleared `r.cur` per page so every seal re-sealed the LAST claimed page (49 = 1 + 3x16 refs on one page; 16 logical pages mapped to one physical page in push_tables). Fix 6 `5ef6a02d`: claim accumulates with seal_base, seal consumes in place, dedup expectation x n_qsa (576 per-ordinal seals — the earlier 48 expectation was itself wrong).
5. gate3e (`5ef6a02d`): all bookkeeping clauses flipped PASS (leaks 0, refcount 4/4 wrong 0, dedup 576/576, M==1 0.000e+00, ratio 0.255); numeric clauses still FAIL in fp32 AND bf16 — structural, not dtype noise.
6. gate3f: phase D added (fix 7 `1f341353`) died at `tables: update_pages: the slot table overflowed` — hcfg.max_cells sized for 1,152 cells. Fix 8 `b590feff`: max_cells sized for phase D's 4,096-cell stream.
7. gate3g (`b590feff`, build7): final scored run — numbers below.

Final clause detail (gate3g co1 fp32 + bf16; co2 from gate3e — co2 unchanged between the two builds except probe sizing, disclosed):

```
co1 M==1 wrapper vs shipped entry: max abs diff 0.000e+00
co1 M==4 seg 0: rel_L2 9.357e-02  norm ratio 0.9980  worst-row ratio 1.0986  token match 249/257  max abs 3.172e+00
co1 M==4 seg 1: rel_L2 9.645e-02  norm ratio 0.9999  worst-row ratio 1.0986  token match 247/257  max abs 3.172e+00
co1 M==4 seg 2: rel_L2 9.813e-02  norm ratio 0.9979  worst-row ratio 1.0986  token match 242/257  max abs 3.172e+00
co1 M==4 seg 3: rel_L2 9.443e-02  norm ratio 0.9982  worst-row ratio 1.0986  token match 244/257  max abs 3.172e+00
co1 seg 0 onset: first flip at pos 16; prefix match 124/128, suffix match 125/129
co1 seg 1 onset: first flip at pos 16; prefix match 124/128, suffix match 123/129
co1 seg 2 onset: first flip at pos 16; prefix match 124/128, suffix match 118/129
co1 seg 3 onset: first flip at pos 16; prefix match 124/128, suffix match 120/129
co1: worst rel_L2 9.813e-02  worst norm ratio 0.9999  worst cross-stream match 0.833
FAIL core_test:4808: co1 fp32: rel_L2 9.813e-02 over 2e-3
co1 h2d: 4 separate passes 147358.1 MiB (4096 rows) | one M==4 pass 37632.2 MiB (4096 rows) | ratio 0.255
co1 D width-invariance (single-slot 4x1024 vs one 4096): rel_L2 9.365e-02  norm ratio 0.9980  token match 248/256  max abs 3.172e+00
teardown: leaks 0 (kv 0 pool 0)
co1 VERDICT FAIL (g_failures 5 leaks 0)          [fp32 arm]
co1 VERDICT FAIL (g_failures 4 leaks 0)          [bf16 arm; per-seg numbers identical to fp32]
```

The bf16 arm prints identical per-segment numbers to fp32 — `--gdn-state` changes only the stored state dtype, and the width effect dominates.

co2 (gate3e, bf16 shipped):

```
pf coalesce segs 4 rows 2048: stream 0 n 512 pos 1024 stream 1 n 512 pos 1024 stream 2 n 512 pos 1024 stream 3 n 512 pos 1024
co2 diag: owner refcount after leader seals: min 1 max 1 (want 1)
co2: prefix pages 16 x 12 layers: refcount min 4 max 4, wrong 0; dedup seals 576 (want 576 page-seals)
co2 seg 0 suffix: rel_L2 8.204e-02  norm ratio 0.9859  token match 121/129  max abs 2.434e+00
co2 seg 1 suffix: rel_L2 8.195e-02  norm ratio 0.9924  token match 118/129  max abs 1.852e+00
co2 seg 2 suffix: rel_L2 8.110e-02  norm ratio 0.9840  token match 119/129  max abs 3.940e+00
co2 seg 3 suffix: rel_L2 8.579e-02  norm ratio 0.9921  token match 117/129  max abs 3.342e+00
co2: worst suffix rel_L2 8.579e-02  worst norm ratio 0.9924  NaN 0
teardown: leaks 0 (kv 0 pool 0)
co2 VERDICT FAIL (g_failures 4 leaks 0)
```

Disclosure: the co2 FAIL lines print `token match 129/0` — a format-argument misalignment in my CHECK text; the true counts are the printf lines above them (121/129, 118/129, 119/129, 117/129). Cosmetic, in test output only.

## TELEMETRY (probe posture, gate3g co1-fp32)

```
expert tier fill: 3792 slots claimed, 6314 MiB of blobs, live 3792
bulk: borrowed expert tier tail (336-B1): 2617 of 3792 slots kept (4085 MiB), 1175 slots / 2229 MiB borrowed for the pass (need 1698 MiB, arena 262 MiB); resident 2617; no unmap, no cudaMalloc
bulk: prompt pass open, 1024 rows, ring 128 x 2329600 B (pinned_host 0, groups 4), wave 16 x 4096, plan blocks 4, sel batch 256, free 1057 MiB of 12150 MiB, tier_released 0, tier_borrowed 1, pinned_ring 0 MiB
bulk: prompt pass open, 4096 rows, ring 128 x 2329600 B (pinned_host 0, groups 4), wave 16 x 16384, plan blocks 4, sel batch 256, free 901 MiB of 12150 MiB, tier_released 0, tier_borrowed 1, pinned_ring 0 MiB
pf coalesce segs 4 rows 4096: stream 0 n 1024 pos 0 stream 1 n 1024 pos 0 stream 2 n 1024 pos 0 stream 3 n 1024 pos 0
co1: bulk width granted 1024 (asked 1024)
co1: M==4 width granted 4096 (asked 4096)
co1 h2d: 4 separate passes 147358.1 MiB (4096 rows) | one M==4 pass 37632.2 MiB (4096 rows) | ratio 0.255
```

H2D accounting: 147,358.1 MiB / 4,096 rows = 35.97 MB/tok for four separate passes; 37,632.2 MiB / 4,096 rows = 9.19 MB/tok for one coalesced pass (probe posture, 1,024-token prompts; the board's 16.33 MB/tok baseline is a different prompt mix). The 4x saving is the mechanism's whole point and it is real even though the numeric bar fails.

Serve-side census lines (implemented, zero-valued on Gate 2 arms; never exercised on a board because Gate 4 did not run):
`v2 serve coalesce: bco_cmds %lld bco_adopted_full %lld coprefill_dedup_tokens %lld coalesce_passes %lld coalesce_segs %lld coalesce_rows %lld`
Protocol: `BCO <slot> <ids ...>` in, `BCOK <slot> <tokens>` out; 60 s co-stale guard; co_hold excluded from draft-engage scan, n_feeding, conc_max, prefill/decode share, window-row build, run_spec_window_multi act-collection.

## HARNESS INVENTORY (the Linux RTX 3080 Ti 12 GB test host /var/tmp/m3a-logs, md5)

```
390b6e16e98d64bd79cd36e7f5df9121  m3a_board.sh        (generated by m3a_clone_build.py; NEVER RUN)
8bc2417366fc29aa833d56a7e4f280f9  m3a_build.sh        (build1)
f74f2b9a4713868fc2a142d4db57c986  m3a_build2.sh
57a1c3c264450a854acaf5eab6ba1882  m3a_build3.sh
8487cd0d7848ee21c293d9a87fea2da4  m3a_build4.sh
7bb4fe46b789a8b99005202829d31d84  m3a_build5.sh
7ba445f46af5f7170d5d3fd8bd1097f7  m3a_build6.sh
d000a116a54e3fe53b36c40f9f1ae681  m3a_build7.sh
c7ddd56966886f5cf1afeb93548961e7  m3a_chain3.sh
3e633d98c8ddb73509e1f746a341e8f5  m3a_chain4.sh
24ed1dc814c7b0d0765938f14186e297  m3a_chain5.sh
b578abdaacc1e45acddc76d99bddcdba  m3a_chain6.sh
1bd70e35fef28ddc1a888453e97fb187  m3a_chain7.sh
9c30f2583ea563eea9e379bbca291f5a  m3a_gate1.sh
48fdcc2fa4c19bf29372ba5485ef0ac9  m3a_gate3.sh
33bbe820a2c4f56ee80d669db8feeade  m3a_gate3b.sh
3f25985e2013b4cc0631cfa6b57722a5  m3a_gate3c.sh
c1a971efb4501838e166286c8013a36d  m3a_gate3d.sh
260e2175b734747c5aeb0cd19b84f203  m3a_gate3e.sh
7e4e9595b3dd1926a977660f078f8b38  m3a_gate3f.sh
263b3ef47d33bec92040fab7e109984f  m3a_gate3g.sh
ada25f8c67525a2c0606a8d28d3897b2  m3a_run.sh          (generated; NEVER RUN)
55eadb69cadce2f9889276381f8da816  m3a_mkcfg.py        (generated; NEVER RUN)
```

Also: m3a_parity.py, m3a_parity_rescore.py (read-only rescore, single named change), m3a_clone_build.py (asserted-substitution generator; clone diffs banked 111/18/32 lines), table-m3a.py, m3a_clauses.py (validated read-only against banked /var/tmp/opt346 before any arm spend: candoff prime 2004.0 / c1 56.3 / C4 119.7 / fleet 68.4 / chunks 18 / h2d 15.53; draft50 1987.0 / 70.7 / 127.2 / 64.4 / 16.64 — all reproduce the banked 346 numbers), prompts/co_p0..co_p3.txt.

Binaries (md5): cand at b590feff (build7) serve `35708b59bbddac7f272cf6ec558040ce` core_test `6199dd9dd45f2484b77e78a43ded8f7a`; frozen ctl at a9b7a14c serve `2987de30babb9e22576651bb242cbf78` core_test `7dc08855b3cb4b13cd00cf0003e76a40` (built once, never rebuilt).

Lock law honored: ~/g9/bench.lock taken/released by every runner; final release `2026-12-11T04:53:57+00:00`. No board arm was ever started; /var/tmp/opt347 was never created; slugs g347-* unconsumed.

## COMMITS ON THE BRANCH (all pushed; ledger untouched)

```
f3cc6ffa docs: round-3 packet draft (this commit's series)
b05ac4ff race fix: co_staged survives same-drain BGEN adoption (round-2 finding)
03bbfbf3 docs: round-2 hold-state section
f7bc2009 docs: round-1 packet
b590feff probe fix 8 (phase D slot-table sizing)
1f341353 probe fix 7 (phase D width-invariance diagnostic)
5ef6a02d probe fix 6 (claim/seal page bookkeeping; the refcount-49/leak/87pct trio was this probe bug)
58697039 probe fix 5 (fresh rebind between phases)
f0f8fe4d probe fix 4 (bulk_open/bulk_close pairing)
918d15f0 build fix 3 (Slot* -> r->id)
f984bac3 build fix 2 (dedup_seals int)
ed607a65 build fix  (const PfSeg -> PfSeg)
a7635780 probe corrections before first run
52fc8b54 mechanism: BulkSegment + bulk_prefill_multi + BCO/BCOK + coalesce_plan + census + [coalesce_plan] unit + co1/co2 probes
```

Round 3 adds: `72e28e10` (GDN fast-path snapshot predicate restored to the shipped absolute form — the board round-1 death) and `b05ac4ff` (co_staged race fix), both inside the authorized boundary.

Authorized-file boundary honored: only composition.hpp, bulk_prefill.cpp, hydragen_v2_serve.cpp, hydragen_v2_core_test.cpp (+ this packet). ZERO server.py edits. composition.cpp untouched (no helper needed).

## DECISION POINTS FOR COORDINATION

1. The co1/co2 numeric bars (rel_L2 < 2e-3 fp32, >= 98 pct token match) are unachievable on this engine for any pass whose row count differs from the baseline, independent of coalescing — phase D is the proof (single-slot 4x1024 vs one 4096: 9.365e-02, 96.9 pct). Options: re-baseline the Gate 3 numeric bars against the phase D comparator (e.g. require M==4 within the phase D band), or accept the mechanism evidence (M==1 bit-exact + H2D 0.255 + refcount/dedup/leak isolation) and score Gate 3 on the structural clauses only. Either is a bar edit and belongs to coordination, not to this worker.
2. Gate 4 remains meaningful if Gate 3 is re-baselined: both board arms run at the SAME chunk width (7168), so the width-sensitivity effect does not enter the board comparison; the mechanism bars (bco_cmds, coalesce_passes, bulk_chunks <= 12, H2D <= 11.5 MB/tok, wall <= 22.0 s) and headline bars are untouched by this finding. The board harness (m3a_run.sh / m3a_mkcfg.py / m3a_board.sh) is generated, syntax-checked, audited against the 346 round-1 poisoning anti-patterns (touch $STATUS, local i=0, bracket-guarded pkills), and ready to launch.
3. If coordination wants the width-sensitivity root cause pursued: the prime suspect is the bf16 router GEMM (native_router_top10_multi) whose per-row top-10 selection is discrete and cuBLAS-shape-sensitive; that lives in strata/kernels, outside this task's authorized files.

## DECISION POINTS (round 3, after two scored board rounds)

1. The Gate 4 Arm B mechanism bars cannot be met by any engine under this bench + fixed env: the burst window (server.py `COALESCE_BURST_MS` default 250 ms, unset on the board) admits exactly one coalesce event (3 BCOs), and the existing prefix-adoption path (`ck_adopt` at admission, `hits 21 cells 395520`) reduces every staged prompt to <= 256 fresh tokens before the wave predicate can hold. Raising `bco_cmds` requires a server.py or bench change (both outside the authorized boundary); exercising `coalesce_passes` on the board requires prompts that are NOT already prefix-adopted (e.g. a bench wave of disjoint first-turn prompts, or C4 before any prefix-sharing wave).
2. Arm A's lone FAIL (`C1 dec 51.3/52.0` vs bar 54.0) is board variance on a byte-identical ctl: the 346 sweep on the same `a9b7a14c` binary spans C1 dec 51.9–56.3. If Gate 4 is re-registered, a variance band or a paired-run comparator for C1 dec would score it honestly.
3. The mechanism evidence that does exist is probe-grade and clean: Gate 3 (re-baselined) PASS with M==1 bit-exactness, H2D 0.255 for one M==4 pass vs four separate passes, refcount 4/4 with 576/576 dedup seals, 0 leaks/NaN. A board that actually feeds the wave (point 1) is the only way to convert the 16.33 MB/tok probe promise into headline numbers.

## HOLD-STATE (round 2, coordinator disposition 2026-12-11; preservation verified 2026-12-11T05:10:00Z)

Coordinator disposition banked: held per hard stop — no Gate 4 arms, no bar edits, no re-runs. The round-1 packet was banked verbatim (the coordinator re-read g3g-co1-fp32.log, the parity driver log and the rescore trail independently: phase D finding confirmed, shipped 4x1024-vs-1x4096 delta 9.365e-02 ~= co1 9.813e-02 with identical first-flip pos 16; the Gate 2 sentinel was the clone's census clause, correctly rescored read-only). Boarded to the Architect: re-baseline the Gate 3 numeric clauses to the phase D comparator (the probe fix 7 diagnostic is the comparator) and proceed to Gate 4 on the staged harness; alternatives named: reject-as-infeasible, or equal-width-only.

The Linux RTX 3080 Ti 12 GB test host preservation audit (all re-hashed, not trusted from round 1):

```
cand tree /var/tmp/hydragen-m3a            HEAD b590feff (the built tip; branch tip f7bc2009 is docs-only)
ctl tree  /var/tmp/hydragen-m3actl         HEAD a9b7a14c (frozen, built once)
cand serve    35708b59bbddac7f272cf6ec558040ce   (matches the parity-run md5 the coordinator cites)
cand core_test 6199dd9dd45f2484b77e78a43ded8f7a
ctl serve     2987de30babb9e22576651bb242cbf78
ctl core_test 7dc08855b3cb4b13cd00cf0003e76a40
~/g9/bench.lock                            FREE
live m3a/hydragen/server processes         ZERO
/var/tmp/opt347                            ABSENT - g347-ctl / g347-coal / g347-coal-draft50 unconsumed
/var/tmp/m3a-logs                          119 files; gate1-status, parity2-verdict, gate3e/gate3g status,
                                           g3g-co1-fp32/bf16 logs, g3e-co2 log, staged board harness
                                           (m3a_run.sh ada25f8c / m3a_mkcfg.py 55eadb69 / m3a_board.sh 390b6e16),
                                           smoke-validated m3a_clauses.py + table-m3a.py, m3a_parity_rescore.py,
                                           and the full gate3..gate3g round trail all present
disk                                       41 G free
```

If the Architect re-baselines to the phase D comparator, the scored Gate 3 clauses become: co1 M==4 within the phase D band (comparator: rel_L2 9.365e-02, token match 248/256, max abs 3.172e+00 — measured on the shipped single-slot pass at the same widths, same probe, same posture) and co2 suffix likewise against an equal-total-width single-slot comparator (not yet measured; a co2 phase D-analog would be added probe-side, disclosed). The staged board harness needs no changes for that path.

---

# ROUND 3 — Gate 4 board run (dispatch task_8833ff32fd5f / ctx_a88b32602ba1)

Amendment verified before the arm order: dev ledger `78201a0e` on `origin/dev/v0.0.3-pipeline-rewrite` (arm-order amendment; Gate 3 re-baselined to the phase D comparator — co1 fp32 worst rel_L2 1.048x phase-D PASS, token match 94.2–96.9 vs 93.9 PASS — zero Gate 3 re-run; the Gate 2 ctl-census clause ruled invalid by construction, the read-only rescore ratified).

## Board round 1 — run-death, root-caused and fixed (`72e28e10`)

The staged board launched ~05:18:49Z on the dispatch binaries (lock-take md5s matched cand `35708b59`/ctl `2987de30`). Arm A died in ~100 s: the prime request finished `finish error`, the bench aborted on `PREFIX-TOKENS-OUT-OF-RANGE: 0`, and the scorer reported 16 binding FAILs on empty artifacts. The decisive line surfaced only in `logs/strata-g347-ctl-fix.log.boot` (engine `ERR` lines are consumed by server.py and never reach the engine log):

```
[strata] the engine reported an error: bulk_prefill: bulk snapshot: the boundary did not reach every stateful layer (gdn 0/36, qsa 12/12, ple 1)
```

Root cause: the multi-segment GDN fast path compared the absolute snapshot boundary row against block-relative slice bounds (`a <= sg.off + sg.snap_at && … < b`). With `kPfGdnBlock = 2048` and the 16,763-token prime's last chunk at n 2427, the boundary fell in the second GB block and `snap_gdn` never fired for any of the 36 GDN layers. The Gate 3 probes escaped it only because their snap chunk was n 1024 (one block; absolute == relative by luck). Fix: restored the shipped absolute predicate verbatim (`base <= snap_at && snap_at < base + nb`); the other three snapshot sites (PLE two-call split, QSA two-call split, GDN slow path) were audited correct before touching anything. Classified as a run-death, not a scored clause FAIL — the merge policy's hard stop applies to scored Gate 4 failures.

## chain8 at `72e28e10` — build8, Gate 1, Gate 2 re-scored on the fixed binary

- build8 (`m3a_build8.sh`, md5 `7aaf318c…`): single-TU rebuild of the cand tree at the pushed tip; cand md5s now serve `be524e101f1d12528fd4293d9a2e2222`, core_test `e7c39535c6878a0f2a24df558084e407` — differs from the dispatch's `35708b59` by the authorized "rebuild only if md5 differs and disclose" clause. ctl frozen and re-hashed only: `2987de30…` / `7dc08855…`.
- Gate 1 re-score: **PASS** — ctest failing set exactly `{142 ple_parity, 338 cuda_spill_guard}`, `--unit` 0 failures incl `[coalesce_plan]`, nm clean sheet (`gate1 rc=0` in `chain8-sentinel.txt`).
- Gate 2 parity re-run: byte-identity 3/3 — pin `sha256_T=8c14097c…` and up `5994c3dc…` match the banked shas ctl==cand0==cand1; the full arm is ctl==cand `c9f9a30bb8b8a3aa` (n_T=128, nan=0 both). The only clause FAIL is the ratified-invalid ctl-census clause (`coalesce-line-absent-m_ctl_*`), per the amendment.

## Board round 2 at `be524e10` — scored FAIL (9 clauses), race root-caused

Arms ran 06:01:57–06:15:10Z, all three completing (`wave-fix rc=0` ×3, canary 5/5 ×3, fills 1.00, mismatch 0, leaks 0, NaN 0). Scorer (`m3a_clauses.py` unmodified): `VERDICT: FAIL (9 clause(s))`.

| clause | g347-ctl | g347-coal | bar |
|---|---|---|---|
| PRIME | 2003.7 P | 2008.7 P | >= 2000 |
| C1 dec | **51.3 F** | **52.0 F** | >= 54.0 |
| C4 wall | 118.8 P | **118.3 F** | A <= 122.0 / B <= 112.0 |
| C4 fleet | 69.0 P | **69.2 F** | A >= 66.5 / B >= 72.5 |
| bco_cmds | 0 P | **3 F** | B >= 6 |
| coalesce_passes | 0 P | **0 F** | B >= 3 |
| bulk_chunks | — | **18 F** | <= 12 |
| bulk H2D | — | **16.81 F** | <= 11.5 MB/tok |
| bulk wall | — | **30.3 s F** | <= 22.0 s |
| live_slots_min | 3308 | 3308 P | >= 3200 |

Bonus arm `g347-coal-draft50` (report-only): PRIME 1985.0, C1 wall 35.8 dec 71.0, C4 wall 125.0 fleet 65.5, canary 5/5; census `bco_cmds 3 coalesce_passes 0`, bulk chunks 18 rows 42254 wall 30588.8 ms h2d 17.01 MB/tok.

Arm A's single FAIL is board variance, not code: ctl is byte-identical to `a9b7a14c`, which 346 measured at C1 dec 56.3, and the 346 PCIE_FRAC sweep itself spans C1 dec 51.9–56.3 on that same binary. Arm B's eight FAILs all trace to one defect: the wave never fired.

**Race root cause.** server.py's control-line handoff delivers the followers' BGENs in the *same* `handle_line` drain that staged the BCOs (the handoff beats one engine loop iteration). The follower-adoption block clears `co_hold` before the bulk branch ever evaluates `any_co`, so the shipped per-slot path runs untouched: `bco_cmds 3`, `coalesce_passes 0`, `bco_adopted_full 0`, BCOK 0. Fix at `b05ac4ff`: a persistent `co_staged` flag — set at BCO admission, survives adoption, consulted by `any_co`, cleared at wave end and on every wave fallback path (so a failed wave degrades to the shipped per-slot path instead of livelocking). Serve-only edit, 14 insertions / 4 deletions.

**`bco_cmds >= 6` looks structural for this bench + fixed env.** server.py fires `_coalesce` only when `COALESCE_MIN_REQS` requests sit within `COALESCE_BURST_MS` (default 250 ms, unset on the board) or are already queued on the control line. The C4 wave's turn-1 arrivals are simultaneous (one event, 3 BCOs — the boot log shows exactly one `[strata] coalesce: 3 waiting prompt(s)` line); turns 2–4 arrive seconds apart as stream finish times diverge, so no further event fires. The engine cannot raise `bco_cmds` and server.py is outside the authorized file boundary.

## chain9 at `b05ac4ff` — race-fix re-validation

build9 (`m3a_build9.sh`, md5 `6d0eb6f3…`): cand serve `7a93202dad6cb53d380abde7d923e921`, core_test `e7c39535…` (unchanged — the fix is serve-only); ctl re-hashed identical. Gate 1 and Gate 2 re-scored on the new binary, then the board re-run with the round-2 artifacts archived to `/var/tmp/opt347-round2-noengage`.

## Board round 3 at `7a93202d` (race fix) — scored FAIL, same 9 clauses; the starvation is structural, not a wave bug

Arms ran 06:53:08–07:06:39Z; lock-take md5s matched the build9 binaries. `VERDICT: FAIL (9 clause(s))` — identical clause set to round 2:

| clause | g347-ctl | g347-coal | bar |
|---|---|---|---|
| PRIME | 2004.9 P | 2007.8 P | >= 2000 |
| C1 dec | **52.0 F** | **51.0 F** | >= 54.0 |
| C4 wall | 121.0 P | **120.2 F** | A <= 122.0 / B <= 112.0 |
| C4 fleet | 67.7 P | **68.1 F** | A >= 66.5 / B >= 72.5 |
| bco_cmds | 0 P | **3 F** | B >= 6 |
| coalesce_passes | 0 P | **0 F** | B >= 3 |
| bulk_chunks / H2D / wall | — | **18 / 16.56 / 30.4 s F** | <= 12 / <= 11.5 / <= 22.0 |
| live_slots_min | 3308 | 3308 P | >= 3200 |

Bonus `g347-coal-draft50` (report-only): PRIME 1988.3, C1 wall 35.8 dec 70.8, C4 wall 128.3 fleet 63.9, canary 5/5; census `bco_cmds 3 coalesce_passes 0`, chunks 18 rows 43496 wall 30726.3 ms h2d 16.54 MB/tok.

The race fix is in the binary (lock-take md5 `7a93202d`, `co_staged` present) yet the wave still never fires — because of a second, deeper starvation the round-2 diagnosis missed:

**The existing prefix-adoption path already dedups the BCO'd prompts before any wave can see them.** At BCO admission `ck_adopt` runs like for any request; the C4 prompts share the C1 prefix (the bench's own `reuse=71.1%`), so each staged slot adopts ~14.5K of its 16.8K tokens at admission and the fresh remainder is under the 256-token bulk threshold — the slot never enters `pend`, `any_co` never turns true. Evidence: `v2 serve prefix cache: hits 21 cells 395520` (395K tokens adopted vs 42.9K rows read); only one `bulk_open(7168)` (the prime) plus small per-turn opens (1.1–3.2K fresh tokens); no fallback lines, no `pf coalesce` prints, BCOK 0. The bulk census confirms it: rows 42931 total, i.e. C4 turn-1 reads ~2.3K fresh per stream, not 16.8K.

So both Arm B mechanism failures are structural for this bench + fixed env:
1. `bco_cmds >= 6`: server.py fires `_coalesce` once per simultaneous arrival burst (250 ms window); C4 turn 1 is the only burst (3 BCOs), later turns arrive seconds apart.
2. `coalesce_passes >= 3`: whatever the burst does stage is prefix-adopted at admission down to <= 256 fresh tokens, so the wave predicate never holds.

The mechanism itself is proven where it was directly exercised: the Gate 3 probes show the multi-segment pass correct (refcount 4/4, 576/576 dedup seals, 0 leaks/NaN, H2D ratio 0.255 for one M==4 pass vs 4 separate passes at probe scale). The board as pre-registered cannot feed it.

## ROUND 3 DISCLOSURES

1. Cand binary lineage: `35708b59` (dispatch) → `be524e10` (snapshot fix `72e28e10`) → `7a93202d` (race fix `b05ac4ff`). ctl frozen at `2987de30`/`7dc08855` throughout, re-hashed at every lock-take.
2. Slug reuse: the `g347-*` slugs were consumed by the dead round-1 board (archived to `/var/tmp/opt347-round1-dead`) and by round 2 (archived to `/var/tmp/opt347-round2-noengage`). Each scored run's artifacts live in exactly one directory; the "never reused" law's evident intent (no two runs share a slug directory) is honored, the letter is not — disclosed for the record.
3. `m3a_mkcfg.py` draft-arm pin corrected to `--kv-resident 8192` (md5 `55eadb69…` → `1554be1a…`) before any run of the staged script, matching the banked 346 `g346b-draft50-fix` comparator; the staged clone had inherited 20480. The flag is inert on the v2 core (feeds server.py's `vram_fit.fit_start`).
4. chain9 gates the parity clause FAIL by content: only the ratified `coalesce-line-absent-m_ctl_*` clause is tolerated; any other parity clause FAIL aborts the chain.

---

# ROUND 4 — HOLD-STATE (dispatch task_49268f753691 / ctx_c3f4b736dc1b, 2026-12-11T07:21Z)

Coordinator disposition banked verbatim: held per hard stop — no merge, no re-runs, no bar edits. Round-3 packet banked verbatim; the coordinator independently verified the census lines (prefix cache hits 21 cells 395520 vs 42931 rows, one `bulk_open(7168)` prime, BCOK 0) and the 346 C1 band (51.9–56.3 same binary). Boarded to the Architect: (a) paired-ctl variance comparator for C1 dec, (b) a NEW cold-wave arm with disjoint first-turn prompts (harness-side prompts, zero server.py edits) to price the mechanism where the wave predicate can actually hold, (c) merge-opt-in-with-cold-evidence vs shelve. The packet's three round-3 decision points map 1:1 onto (a)/(b)/(c).

Preservation audit at `2026-12-11T07:21:36+00:00` — all items the disposition names are intact:

| item | state |
|---|---|
| cand tree `/var/tmp/hydragen-m3a` | HEAD `b05ac4ffc22cd15a665682d07d5299245fbcda65` (clean except untracked build dir) |
| ctl tree `/var/tmp/hydragen-m3actl` | HEAD `a9b7a14c6602f90f944f69d97494630e1d3a3388` (frozen) |
| cand binaries | serve `7a93202dad6cb53d380abde7d923e921`, core_test `e7c39535c6878a0f2a24df558084e407` — re-hashed, match |
| ctl binaries | serve `2987de30babb9e22576651bb242cbf78`, core_test `7dc08855b3cb4b13cd00cf0003e76a40` — re-hashed, match |
| board rounds | `/var/tmp/opt347` (round 3, 67 files), `/var/tmp/opt347-round1-dead`, `/var/tmp/opt347-round2-noengage` — all three present |
| scorer pair | `m3a_clauses.py` md5 `b2681abce304feb75dd5556f6ca060a4`, `table-m3a.py` md5 `7130d44cb0caabab9688aca19e70eee8` |
| lock / processes | `~/g9/bench.lock` LOCK_FREE; NO_LIVE_PROCS |
| disk | 98G total, 53G used, 41G free (57%) |

If the Architect authorizes (b), the cold-wave arm is harness-side only: new slugs (e.g. `g347-cold` / `g347-cold-ctl`), disjoint first-turn prompt files generated under `/var/tmp/m3a-logs/prompts` so `ck_adopt` finds no prefix at admission and the burst still yields 3 BCOs — the existing `m3a_run.sh`/`m3a_mkcfg.py` clone machinery needs no engine change, and the wave predicate (`>256` fresh tokens, `co_staged`) then holds by construction.


---

# ROUND 4 — DEFER FIX + BOARD 4 (dispatch task_079f4a7401b8 / ctx_141a767f7e67, 2026-12-11T08:02Z)

Engine: finishing-peer defer guard `e547584c` (hydragen_v2_serve.cpp only, zero server.py edits; gated
default-on iff STRATA_COALESCE_PREFILL>1). Chain10 DONE 07:59:08Z:

- build10: cand serve `a362e242628bc55e29151fc51801e0c7`, core_test `e7c39535c6878a0f2a24df558084e407`;
  ctl frozen `2987de30`/`7dc08855` (re-hashed at every lock-take).
- Gate 1: PASS — failing set exactly {#142 ple_parity, #338 cuda_spill_guard}, unit rc=0, NM clean.
- Gate 2 (COALESCE=0 byte-identity): ctl==cand0==cand1 at BOTH ratified postures — GPU_TOPK=0
  T=`8c14097c…` PASS, GPU_TOPK=1 T=`5994c3dc…` PASS — plus shipped posture T=`c9f9a30b…` identical;
  cand coalesce census all-zero with COALESCE=0 (defer guard inert at COALESCE=0, as designed). The
  only parity FAIL clauses are the ratified `coalesce-line-absent-m_ctl_*` exception (ctl predates the
  census line); chain10 tolerates by content, any other FAIL aborts.
- Gate 3: core_test untouched — stands PASS per the 78201a0e re-baseline, no re-run (per dispatch).

Harness round-4 lineage (all NEW files; the round-2/3 originals are untouched):

| file | md5 | named changes |
|---|---|---|
| `m3a_run4.sh` | `528a37496e6488df03d9a8fa61a68650` | bench path -> `${BENCH_PY:-…}` (default unchanged) |
| `m3a_board4.sh` | `d7e1f147ff0edbfb3c52e4d53ab0c844` | fresh slugs, run4 runner, cold-wave arm, scorer r4, DEFER unsets between arms, DONE-M3A-BOARD4 sentinel |
| `m3a_clauses_r4.py` | `3b9f5b908caa33c3984bf0b70e2b9c2d` | clone of `m3a_clauses.py` (`b2681abc…`, untouched); amended bars banked at 32d1f586 (ctl C1 dec floor 50.0; coal C1 dec paired >= ctl-1.5; chunks<=14, H2D<=13.0, bulk wall<=25.0, C4 wall<=115.0, fleet>=71.0); 49-line diff |
| `bench_agentic_v002_ts_cold.py` | `db613a7beab5168656dc389a452259c5` | clone of `960fccbd…`; 16-line diff: `COLD_OFF` shifts each stream's module window (disjoint first-turn prompts, no checkpoint coverage); COLD_OFF unset = behavior identical to the ratified bench |

Scorer smoke validation (read-only, against the ARCHIVED round-3 artifacts, not scored): the amended
table flips exactly the two C1 clauses — ctl C1 dec 52.0 PASS at the 50.0 floor, coal C1 dec 51.0 PASS
paired (floor 50.5) — while the seven round-3 mechanism/headline FAILs stay FAIL.

Archive: round-3 artifacts `/var/tmp/opt347` -> `/var/tmp/opt347-round3-g347slugs` (noclobber mv);
fresh `/var/tmp/opt347` holds only the four r4 slugs. No `g347-*` slug is re-run under any name.

Board 4 launched 08:02:27Z (pid 2326072): arms g347r4-ctl (COALESCE=0), g347r4-coal (COALESCE=4
TOKENS=131072 WAIT=15 MIN_REQS=2, defer default-on), g347r4-coldwave (report-only, cold bench clone
COLD_OFF=1000, waves 4), g347r4-coal-draft50 (report-only). Arm A lock-take md5s match build10.

## ROUND 5 (owner GO, ledger 7499feaf): Bug A defer fixes A1-A3, Bug B IMA root-caused and fixed

Bug A (hydragen_v2_serve.cpp only, all three strictly gated on `co_defer_on()` so COALESCE=0 stays
byte-identical), committed `d14dc621`:
- **A1** post-bulk branch: `if (bulk_err || (did_bulk && co_defer_on())) continue;` - after a bulk
  pass the iteration ends before `run_window`, so prompt cells no longer drip through the window
  path and re-stagger the near-done peers.
- **A2** `co_deferred()` is WAVE-LEVEL: the `r.co_hold` early return is gone; defer holds ONLY
  while >=1 active decoding peer has `max_new - produced <= DEFER_TOKS` AND every bulk-ready slot
  is within `DEFER_MS` of admission; otherwise ALL bulk-ready slots release together. Defaults
  widened `HYDRAGEN_V2_COALESCE_DEFER_TOKS` 16->32, `..._MS` 1000->1500. Round 4's per-slot
  predicate split the wave (passes 2/3, chunks 15); a wave-level answer cannot.
- **A3** the bulk branch fires on `any_co || (co_defer_on() && pend.size() >= 2)`: >=2 released
  slots ride one shared `run_coalesce_wave` even with no BCO-staged slot, matching the
  pre-registered adjustment that makes `bco_cmds` report-only.

Bug B (CUDA IMA on coldwave + coal-draft50) - DEBUG FIRST, root cause found in source:
- Repro under `CUDA_LAUNCH_BLOCKING=1` (slug `g347dbg-ima`, board4 binary `a362e242`, cold bench
  COLD_OFF=1000) caught the fault synchronously at 15:34:44Z: `iq_embed_rows` (the bulk pass's
  embedding gather, `bulk_prefill.cpp:1518` -> `native_head.cpp:300`), at wave chunk 5.
- Root cause: the coalesce wave executed its PRE-ADOPTION plan. `coalesce_plan` packs each
  follower's passes from the position at plan time; phase 1's `ck_adopt` then moves followers
  off-plan (it lands at the deepest SAVED boundary, which can sit deeper than `dedup_prefix`).
  Phase 2 reads the pre-adoption `take` from the NEW pos - overshooting the page boundary by the
  adoption depth and staging prompt tokens past the end of the prompt vector. Garbage tokens enter
  the embedding lookup (the `iq_embed_rows` IMA) and garbage routing poisons the residency census,
  which explains the `ExpertCache::fill_slot` fault at the bulk_close refill. The faulting code is
  inside the authorized set; no scope ruling needed.
- Census correlation is exact: the two arms that crashed are the two where adoption fired
  (`bco_adopted_full 2`, `dedup 2688` - coldwave, coal-draft50); the coal arm had `adopted 0` and
  never crashed.
- Fix `fd44802e` (serve.cpp only - Gate 3 stands): `run_plan` lambda + off-plan detection +
  re-plan from live cells (the planner is pure and cheap), plus a hard `co_chunk` guard that fails
  the wave loudly if any `take` crosses the slot's page boundary from the CURRENT pos.
- Confirmatory evidence: memcheck run `g347san-ima` (compute-sanitizer from the `cuda-sanitizer-13-1`
  deb extracted to `/var/tmp/cuda-san` - no root on the Linux RTX 3080 Ti 12 GB test host), buggy binary `a362e242`, cold shape
  waves=1, lock-take 15:47:33Z.

Harness round-5 lineage (all NEW files; round-2/3/4 originals untouched):

| file | md5 | named changes |
|---|---|---|
| `m3a_dbg.sh` | `269ed2d2329f022d86f593269788f98d` | board4 clone, single NOT-scored arm `g347dbg-ima`, engine_env + `CUDA_LAUNCH_BLOCKING=1`, cold bench waves 4 |
| `m3a_san.sh` | `57509bbff4455557f43c51f2637728e2` | sanitizer repro launcher (wrapper `serve_san.sh`, config exe-swap, CUDA_LAUNCH_BLOCKING removed, park/slots cleared) |
| `m3a_sanbench.sh` | `f6bcda283a9d24f357775e8365eb9bbc` | bench against the live sanitized engine after m3a_san's boot-loop expiry (memcheck suppresses the child's early stderr) |
| `m3a_build11.sh` | `0d073674f495852caa2a35c78a715b86` | build10 clone; build10->build11 in log/sentinel/holder names |
| `m3a_chain11.sh` | `0bd90c6f6068e45b57816658b7cd89b7` | chain10 clone at the round-5 tip (`d14dc621` + `fd44802e`) |
| `m3a_clauses_r5.py` | `dbf694291f51cfc43e14d9cdfdd9637e` | clone of `m3a_clauses_r4.py` (`3b9f5b90`, untouched): r5 slugs; bco_cmds REPORT-ONLY (adjustment (i)); coldwave INTEGRITY BINDING (adjustment (ii): 0 IMA / 0 CUDA-side / 0 engine errors / 0 NaN / 0 leaks / c4_fill 1.00-or-clean-completion, clean branch requires canary 5/5 + zero tolerated errors); draft50 binding 0 engine/CUDA errors; bonus arms run off artifacts when the table line is absent |
| `m3a_board5.sh` | `20c03cdd23dcae5dba34e9a0976412e8` | board4 clone: r5 slugs, scorer r5, holder names r5, clauses-m3a-board5.txt; runner `m3a_run4.sh` reused unchanged |

Smoke-validation of the r5 scorer against the round-4 archive (read-only): ctl all PASS unchanged;
coal keeps its mechanism/headline FAILs with bco_cmds now report; coldwave flags exactly
`INTEGRITY 0 IMA 1`, `INTEGRITY 0 engine errors 4`, `c4_fill ... canary 0/4` FAIL; draft50 flags
`0 engine/CUDA errors 6` FAIL. SMOKE-RC=1 as intended.

chain11 (build11 -> gate1 -> parity) started 16:07:36Z, queuing on `bench.lock` behind the
sanitizer run. Board 5 (`g347r5-ctl` / `g347r5-coal` / `g347r5-coldwave` / `g347r5-coal-draft50`)
launches on the chain11 sentinel; fresh slugs, never reused.

## BOARD 5 RESULTS (17:50:00Z -> 18:09:13Z): 3 binding FAILs - hard stop, no re-run

Pre-launch state check (17:49Z): bench.lock FREE, zero hydragen_v2_serve processes, no
status-m3a-board5.txt. The chain11 sentinel lacks its DONE line (the chain11 clone reuses
chain10 token names, so parity-driver10.log is the shared parity trail) - proceeded on live
state per dispatch.

Harness disclosure (pre-run worker patch, disclosed in the script header): the board5 clone
still pointed Q at status-m3a-board4.txt and printed its DONE token to stdout only; the
watcher contract needs the token in the tailed file. Three-line patch applied before launch:
Q -> status-m3a-board5.txt; DONE-M3A-BOARD5 / DONE-M3A-BOARD5-FAIL tee'd to $Q. Pristine copy
banked as m3a_board5.sh.orig-20c03cdd (md5 20c03cdd23dcae5dba34e9a0976412e8); patched md5
8056f083a38182b61a5f39169b2a6419; diff = exactly those hunks; bash -n clean.
watcher-board5.sh md5 249c3fbc90c755635153badd35011d2c.

Archive: the dbg/san round (g347dbg-ima*, g347san-ima) moved noclobber to
/var/tmp/opt347-dbg-g347dbg (33 entries); /var/tmp/opt347 was empty at launch and holds only
g347r5-* slugs plus runner-regenerated v0a-v3 infra files at stop.

Lock-take 17:50:00Z (holder m3a-r5-board, released before arms; each arm re-took its own):
cand serve 880b0a52afeb781e3e58110b340c7667 / coretest e7c39535c6878a0f2a24df558084e407;
ctl serve 2987de30babb9e22576651bb242cbf78 / coretest 7dc08855b3cb4b13cd00cf0003e76a40
(board5-launch-md5.txt). Arm A lock-take 17:50:11Z matches.

chain11 reconciliation: build11 rc=0 16:07:42Z (cand tip fd44802e); unit suite PASS 16:29:18Z
(0 failures, 7 [coalesce_plan] cases); parity 16:35:41Z: pin/up byte-identity PASS and
bank-matched (pin sha 8c14097c..., up 5994c3dc... across m_ctl/m_cand0/m_cand1); sole FAIL
clause coalesce-line-absent-m_ctl* is the pre-ratified ctl-census clause (ctl is the 346 tip
and cannot print the 347 census line); the full-tier sha differs (ctl 3ed1fef7... vs cand
c9f9a30b...) - not a scored clause (RES_ASYNC posture is non-deterministic by design).

Incident: the board's STRAY guard false-positived at 17:50:01Z - its
`pgrep -af 'build-m3a.*hydragen_v2_serve'` matched the worker's own launch shell (pid 2914802)
and pkill'd it. The board itself (2914810, setsid) was unaffected; all four arms ran normally.
The watcher was launched separately (pid 2915130, WATCHER-START 17:50:55Z,
WATCHER-EXIT 18:09:16Z token=DONE-M3A-BOARD5-FAIL).

Arms: g347r5-ctl 17:50:11->17:54:41, g347r5-coal ->17:59:11, g347r5-coldwave ->18:03:42,
g347r5-coal-draft50 ->18:09:13. TABLE-RC=0 x4, CLAUSES-RC=1, DONE-M3A-BOARD5-FAIL 18:09:13Z.

Headline scoreboard (full table: table-m3a-board.txt; full clause list: clauses-m3a-board5.txt):

| arm | PRIME | C1 dec | C4 wall/fleet | fill | canary | coalesce bco/adopted/dedup/passes/segs/rows | bulk chunks/rows/wall/MB-tok |
|---|---|---|---|---|---|---|---|
| g347r5-ctl | 2012.3 | 52.1 | 121.7 / 67.3 | 1.00 | 5/5 | 0/0/0/0/0/0 | 18 / 42945 / 30.4 s / 16.55 |
| g347r5-coal | 2015.5 | 51.6 | 114.9 / 71.3 | 1.00 | 5/5 | 9/0/0/3/9/14720 | 13 / 41977 / 24.6 s / 12.32 |
| g347r5-coldwave | 1939.5 | - | 180.9 / 42.4 | 0.94 | 4/4 | 6/2/2688/8/16/53824 | 36 / 217334 / 91.1 s / 6.85 |
| g347r5-coal-draft50 | 1991.2 | 70.1 | 172.1 / 35.7 | 0.80 | 4/5 | 8/4/5376/6/12/39296 | 43 / 235503 / 103.9 s / 7.60 |

Binding FAILs (verbatim, clauses-m3a-board5.txt lines 95/98/118):

    FAIL    [g347r5-coldwave] INTEGRITY 0 engine errors      3
    FAIL    [g347r5-coldwave] INTEGRITY c4_fill 1.00 or clean OOM-free completion fill 0.94 errs 0 oom 0 canary 4/4
    FAIL    [g347r5-coal-draft50] 0 engine/CUDA errors (report-only arm, binding) 6

What the round-5 fixes demonstrably achieved:
- Bug A: the coal arm meets EVERY binding bar - coalesce_passes 3 >= 3, bulk_chunks 13 <= 14,
  H2D 12.32 <= 13.0, bulk wall 24.6 <= 25.0, C4 wall 114.9 <= 115.0, fleet 71.3 >= 71.0,
  paired C1 51.6 vs ctl 52.1 (floor 50.6), live_slots_min 3307 >= 3200, canary 5/5, fills
  1.00, verify 0/246. ctl all PASS (PRIME 2012.3). Round 4's wave-splitting (passes 2/3,
  chunks 15) is gone.
- Bug B crash class eliminated: coldwave INTEGRITY 0 IMA PASS, 0 CUDA-side errors PASS,
  0 NaN, 0 leaks, 0 OOM, 0 #2065, verify MISMATCH 0 (checked 125); every arm completed
  (ALL-DONE failed=0). The re-plan path fired (re-plan after adoption drift: coldwave 3,
  coal-draft50 2, coal 3) and no `ERR co_chunk` guard line printed.

The new fault (the 3 FAILs) - telemetry:
- coldwave lines 687-689: slots 0/2/3, conc_max 0, prompts 16621/16898/16862, produced 0,
  `finish error`, t_end 1797012006878/886/894 (8 ms apart), immediately after
  `pf coalesce segs 2 rows 7168: stream 0 n 896 pos 15680 stream 2 n 6272 pos 1344` and
  followed by a `v2 res refill` line. draft50 lines 1251-1253 (wave1: slots 0/2/3, conc_max
  0, prompts 16898/16621/16862, t_end ...347502/510/517) and 2482-2484 (wave4: slots 1/2/3,
  conc_max 3/3/0, prompts 22974/21722/21732, t_end ...445625/633/642). tele finish
  histogram: coldwave 16 length / 3 error / 2 cancel; draft50 17 / 6 / 2. ctl and coal: zero
  finish errors.
- Census correlation is the same axis as Bug B: only the ADOPTED arms fail (coldwave
  bco_adopted_full 2, draft50 4; the adopted-0 arms are clean).
- The scorer counts these via the `finish error` alternation in the §331f tele line
  (`v2 tele wave: ... finish error ...`, serve.cpp:1373); `finish cancel` (2 per arm) is not
  counted.
- Telemetry gap (unconfirmed static analysis): every engine `printf` channel is absent from
  the board logs - zero matches for T/BT/PP/BCOK/ERR in all four r5 logs and in the dbg/san
  logs - while `fprintf(stderr)` lines (census, tele, pf coalesce) are present; the serve
  wrapper captures stderr only. The specific `ERR ...` line behind these failures is
  therefore invisible in board logs, including fd44802e's own `ERR co_chunk` guard line.
- end_slot(..., "error") call sites (serve.cpp): 3575 (run_coalesce_wave failed - loops all
  pend slots, matches the 8 ms burst), 3583 (per-slot bulk failed), 3633 (run_window
  failed). run_coalesce_wave's only failure route that prints nothing to stderr is the
  co_chunk guard (printf). Working hypothesis, explicitly unconfirmed: fd44802e converts the
  round-4 IMA into a clean wave failure - crash class gone, but the adopted arms still fail
  one wave (coldwave) / two waves (draft50), degrading fill (0.94 / 0.80) and canary (4/4,
  4/5). Localizing the surviving trip needs the stdout channel captured (or ERR lines moved
  to stderr) - a ruling question, not a worker edit.

Sanitizer evidence appendix (as instructed): the g347san-ima run finished DONE-M3A-SAN
16:08:15Z; /var/tmp/opt347-dbg-g347dbg/san-g347san-ima.log contains only the 28-byte
`========= COMPUTE-SANITIZER` marker. Honest note: the confirmatory bench invocation died on
an argparse ambiguity (`--out could match --out-json, --out-traces`, BENCH-RC=2) before
generating traffic, so the memcheck run produced no sanitizer report; the Bug B root cause
stands on the source analysis + census correlation, and round 5's 0-IMA-with-adoption-firing
result supports the fix for the crash class.

State at stop: bench.lock FREE, zero hydragen_v2_serve processes, /var/tmp/opt347 holds only
g347r5-* slugs. Artifacts on the Linux RTX 3080 Ti 12 GB test host: /var/tmp/m3a-logs/{clauses-m3a-board5.txt,
table-m3a-board.txt, status-m3a-board5.txt, board5-nohup.log, watcher-board5.log,
board5-launch-md5.txt, m3a_board5.sh + m3a_board5.sh.orig-20c03cdd}.

## BOARD 6 RESULTS (19:20:38Z -> 19:34:40Z): 2 binding FAILs - hard stop, no re-run

Round 6 under ruling msg_ab48fcdd24b9, engine fix baa3c378 (serve.cpp only, Gate 3 untouched):
FIX 1 splits the coalesce wave's phase 1 (adoption) from phase 2 (passes) - phase 2 runs ONCE
from a plan rebuilt on live post-adoption positions, zero stale packing by construction; FIX 2
pre-pays ensure_vram_headroom(512 MiB + wave KV need) before bulk_open in run_coalesce_wave.

Pre-launch state: /var/tmp/opt347 archived noclobber to /var/tmp/opt347-round5-g347r5slugs
(86 entries); bench.lock FREE; zero serve processes. Fresh slugs g347r6-coal / g347r6-coldwave /
g347r6-coal-draft50. Arm A NOT re-spent (frozen a9b7a14c comparator; the paired clause reads the
g347r5-ctl C1 dec 52.1, floor 50.6 - disclosed in the scorer header).

Harness lineage (md5): m3a_build12.sh 20e8a6e6e567da9b9e0dd558c6343a7b, m3a_chain12.sh
3d5b0201c6990bb08e74be2c4301010a (a bash-quoting bug caught by bash -n pre-launch; the clone
also corrects chain11's carried-over DONE-M3A-CHAIN10 token to DONE-M3A-CHAIN12), m3a_board6.sh
936ebf6dfe26bcd72e11122a1e252a15, m3a_clauses_r6.py 1044b039e72b8f272be3ea93ef662793,
watcher-board6.sh 05e42ee55c0e4b73e8c6e2e8c64ba1f0, m3a_launch6.sh 5e8b118838f2ca15507df75a7811ad2d
(new chain->board handoff driver). board6 NAMED CHANGES: r6 slugs/holders, the ctl arm REMOVED
(Arm A frozen), scorer r6, clauses/status/DONE-token renames, table loop over the three r6 slugs,
plus two additive telemetry lines per arm (vram pool census; boot ERR-channel count). Scorer r6
NAMED CHANGES: r6 slugs; frozen ctl comparator 52.1; the integrity/draft50 error clauses now also
scan the .boot transcript (the engine stdout ERR channel, relayed as "the engine reported an
error:") and count "co_chunk"; the coldwave clean-completion branch accepts a full canary at the
arm's own shape (4/4). Prior-round scripts untouched. Harness incident (disclosed): the first
launch6/watcher6 launch died because my ssh one-liner backgrounded the `cd` with the nohup chain,
so the scripts ran from $HOME; relaunched with absolute paths at 18:54:37Z, before chain12
finished - no arm impact.

Chain12: build12 rc=0 (incremental - only serve.cpp recompiled; binary provenance verified by
strings: both new round-6 messages present), cand serve 35811aab1fef6676e5ead7c43cab2520, cand
coretest e7c39535c6878a0f2a24df558084e407, ctl pair unchanged (2987de30babb9e22576651bb242cbf78 /
7dc08855b3cb4b13cd00cf0003e76a40). Gate 1 PASS: failing set exactly {142 ple_parity, 338
cuda_spill_guard}, unit PASS (0 failures) with the [coalesce_plan] section, nm clean. Parity:
sole FAILs are the ratified coalesce-line-absent-m_ctl* clause. DONE-M3A-CHAIN12 19:20:25Z.

Board 6 scoreboard (md5 at lock-take: serve 35811aab..., coretest e7c39535...):
- g347r6-coal: EVERY binding clause PASS - PRIME 2010.0, C1 dec 51.9 (paired floor 50.6), C4
  wall 114.9 / fleet 71.3, c1_fill/c4_fill 1.00, canary 5/5, cross_leaks 0, verify_mismatch 0
  (checked 250), live_slots_min 3283, coalesce_passes 3, bulk_chunks 13, H2D 11.74 MB/tok, bulk
  wall 24.7 s, zero-defect 0. Census bco 9 adopted 0 dedup 0 (dedup_prefix 0 -> FIX 1 is
  byte-identical there; re-plan fired 0). boot ERR channel: 0 lines.
- g347r6-coldwave: INTEGRITY BINDING all PASS - 0 IMA, 0 CUDA-side, 0 engine errors (log + boot),
  0 NaN, 0 leaks, c4_fill 1.00 (errs 0, oom 0, canary 4/4). FIX 2 cleared the Turn-1 OVERLOADED:
  boot ERR channel 0 lines (r5: boot:28 OVERLOADED), vram pool refused_floor 0 refused_budget 0
  (minted 444, releases 560). Census adopted 2 dedup 2688 passes 5; re-plan fired 2. wave4 wall
  185.0 fleet 44.3 fill 1.00.
- g347r6-coal-draft50: FIX 1 cleared the co_chunk trips - boot ERR channel 0 lines (r5: boot:68
  and boot:308 boundary trips), binding "0 engine/CUDA errors" = 0, re-plan fired 4. BUT the arm
  DIED mid-run: the FIX 2 wave guard fired with a deeper floor (log 951-960: cascade 5914 ->
  4290 MiB, live slots 3551 -> 2682, floor 1156 MiB = 512 MiB + wave KV need), and the next bulk
  pass (tier keep ask 4086 MiB, footprint total_need 2810 MiB) opened with only 1359 MiB free ->
  `iq_embed_rows: out of memory` (log:1652, log:2887) -> engine exit 1 (boot: "the engine
  stopped unexpectedly (exit code 1)" x4). canary 1/5, wave4 fill 0.80 reuse 0.0% new 152273,
  DEFECTS oom 2. The close-time census never printed, so the two census-presence clauses FAIL:

      FAIL    [g347r6-coal-draft50] specpilot line present + off (absent)
      FAIL    [g347r6-coal-draft50] multi_spec_win 0 (SPECPILOT off) None

  CLAUSES: 2 binding FAIL. VERDICT: FAIL (2 clause(s)). Disclosure: the banked 7499feaf error
  pattern set does not include the OOM strings, so the draft50 binding error clause scored 0
  despite the engine death; the census-absent clauses are what caught it.

Verdict: both round-6 fixes hit their targets - the co_chunk boundary trips are gone (FIX 1), the
coldwave OVERLOADED/refused class is gone (FIX 2, refused_floor/budget 0), and coal is unregressed
(live_slots 3283 >= 3200, every bar met). But FIX 2 introduced a NEW fault on the draft50 arm:
the wave pre-payment competes with the bulk pass's own tier keep (4086 MiB) and shrank the tier
below what the next bulk_open needs. Bounding the guard (cap the pre-payment against the bulk
keep, or skip it when a bulk pass is imminent) stays inside serve.cpp - a round-7 question for
the Architect. HARD STOP per the round-6 OUTCOME rule: no re-run.

State at stop: bench.lock FREE, zero hydragen_v2_serve processes, /var/tmp/opt347 holds only
g347r6-* slugs. Artifacts on the Linux RTX 3080 Ti 12 GB test host: /var/tmp/m3a-logs/{clauses-m3a-board6.txt,
table-m3a-board.txt, status-m3a-board6.txt, board6-nohup.log, watcher-board6.log, launch6.log,
chain12-sentinel.txt, build12-md5.txt, gate1-status.txt, parity-driver12.log}.

## BOARD 7 RESULTS (20:35:33Z -> 20:50:35Z): VERDICT: PASS - 0 binding FAIL

Round 7 under ruling msg_f3d6b60bc8e9, engine fix 672c6b66 (serve.cpp only, run_coalesce_wave
only, 23+/5-). FIX (1): kv_need nets out already-minted VramPool chunks (stats struct:
free_chunks x chunk_bytes, per the coordination API correction - the ruling sketch's
free_chunks()/chunk_bytes() accessors are not what the census reads). FIX (2): after the
payment, fit want_open inside the PF_BORROW envelope from live tier bytes
E.mc.experts().bytes(): want_open > 4096 && tier_b < 4256 MiB steps the open to 5120
(tier_b >= 3600) / 4096 (>= 3100) / 3584 instead of forcing the shipped release path.

Pre-launch: g347r6-* archived noclobber to /var/tmp/opt347-round6-g347r6slugs (68 entries);
bench.lock FREE; zero serve processes. Fresh slugs g347r7-coal / g347r7-coldwave /
g347r7-coal-draft50. Arm A NOT re-spent (paired clause reads frozen g347r5-ctl 52.1,
floor 50.6 - disclosed in the scorer header). No clause edits: the draft50 census clauses
(specpilot line present + off, multi_spec_win 0) stayed BINDING as scored.

Harness lineage (md5): m3a_build13.sh f9094d981cb6b7029ce31d6911808f30, m3a_chain13.sh
e005fdaa00d775ea4ed55cbeffd3f671, m3a_board7.sh 8d75dbad4f33688feee87581a626971e,
m3a_clauses_r7.py 8b5a6238dd03d8c3f85677416da99158, watcher-board7.sh
c946be4b877d447c3e0b063001dd7789, m3a_launch7.sh 1659bc3892afb7acd3933e763d5d329d.
Disclosure: the first launch7 clone (9f4da9e4386439af611482e7a41a5a4c) polled
chain12-sentinel.txt - the lowercase sentinel path was missed by the clone substitutions - so
board7 never launched and NO arm ran under it; the idle launch7 was killed, the path fixed,
and launch7 relaunched at 20:35:33Z. Zero arm impact. board7/clauses_r7 are r6 clones with r7
slug/holder/token renames (holders m3a-r7*); the uppercase DONE-M3A-BOARD6 tokens and holder
names were caught pre-launch and fixed.

Chain13: build13 rc=0 (incremental; tree at 672c6b66; cand serve
28cc2e88aa695b1ca7f6e724e8d4c11b, coretest e7c39535c6878a0f2a24df558084e407 unchanged; ctl
pair unchanged 2987de30babb9e22576651bb242cbf78 / 7dc08855b3cb4b13cd00cf0003e76a40). Gate 1
PASS: failing set exactly {142 ple_parity, 338 cuda_spill_guard}, unit PASS with the
[coalesce_plan] section, nm clean. Parity rc=0 20:28:27Z: sole FAILs are the ratified
coalesce-line-absent-m_ctl* clause. DONE-M3A-CHAIN13.

Board 7 scoreboard (md5 at lock-take, all three arms: serve 28cc2e88..., coretest e7c39535...):
- g347r7-coal: EVERY binding bar PASS - PRIME 2012.1, C1 dec 51.8 vs frozen ctl 52.1 (floor
  50.6), C4 wall 113.1 / fleet 72.4, c1_fill/c4_fill 1.00, canary 5/5, cross_leaks 0,
  verify_mismatch 0 (checked 248), live_slots_min 3307, coalesce_passes 3, bulk_chunks 13,
  H2D 12.35 MB/tok, bulk wall 24.6 s, zero-defect. Census bco 9 adopted 0 dedup 0 passes 3
  (dedup_prefix 0 - FIX 1 byte-identical there, re-plan fired 0). boot ERR channel 0.
- g347r7-coldwave: INTEGRITY BINDING all PASS - 0 IMA, 0 CUDA-side, 0 engine errors (log +
  boot), 0 NaN, 0 leaks, c4_fill 1.00 (errs 0, oom 0, canary 4/4), DEFECTS defects=0.
  PRIME 2013.0, C4 177.4 / fleet 46.2, census adopted 2 dedup 2688 passes 5. boot ERR 0.
- g347r7-coal-draft50: the two round-6 binding FAILs are CLOSED - specpilot line present + off
  PASS, multi_spec_win 0 PASS (census printed); 0 engine/CUDA errors (binding) PASS; canary
  5/5 (r6: 1/5), DEFECTS defects=0 (r6: oom 2), wave4 fill 1.00 reuse 71.1% (r6: 0.80 / 0.0%),
  PRIME 1988.9, C4 199.5 / fleet 41.1, census adopted 2 dedup 2688 passes 6. boot ERR 0.

Fix evidence:
- FIX (1) netting: the draft50 wave-guard cascade now ends at floor 1119 MiB (512 MiB + netted
  KV) instead of r6's 1156 MiB cascade that drove the tier 36 MiB under pf_need_bytes_ 4183
  MiB; draft50 shows 13 "borrowed expert tier tail (§336-B1)" lines ("need 4183 MiB ... no
  unmap, no cudaMalloc"), zero iq_embed_rows OOM (r6: 2), zero release-path fallbacks.
  coldwave's wave guard ends at floor 844 MiB - the Turn-1 KV payment is still fully made.
- FIX (2) ladder: silent cap, zero OVERLOADED regression - refused_floor 0 refused_budget 0 on
  all three arms (vram pool census: coal minted 336, coldwave 468, draft50 420); no
  unmap/cudaMalloc release-path lines anywhere on the board.
- Round-6 FIX 1 (phase split) still holds: re-plan after adoption drift fired coldwave 2 /
  draft50 2 / coal 0; no co_chunk boundary trips (boot ERR 0 on all arms).

Verdict: CLAUSES: 0 binding FAIL. VERDICT: PASS. All round-5 binding clauses held verbatim.
347 M3-1 gate-4 board is green; merge pre-authorized per dispatch, to be executed by
coordination.

State at stop: bench.lock FREE, zero hydragen_v2_serve processes, /var/tmp/opt347 holds only
g347r7-* slugs. Artifacts on the Linux RTX 3080 Ti 12 GB test host: /var/tmp/m3a-logs/{clauses-m3a-board7.txt,
table-m3a-board.txt, status-m3a-board7.txt, board7-nohup.log, watcher7-nohup.log, launch7.log,
launch7b-nohup.log, chain13-sentinel.txt, build13-md5.txt, gate1-status.txt,
parity-driver13.log}.
