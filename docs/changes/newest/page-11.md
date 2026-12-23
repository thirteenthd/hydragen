# HydraGen Change Log — Newest First (Page 11 of 12)

> Entries on this page: **25** (`§376 → §352`)

[Jump to latest (§591)](page-01.md#entry-591) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-10.md) · **Page 11 of 12** · [Next ›](page-12.md) · [Last »](page-12.md)

---

<!-- entry:start id=entry-376 label=§376 -->
<a id="entry-376"></a>
## 376. 350 M5-A n=3 COMPLETE: GO on both binding bars, zero clauses not PASS - packet boarded to Architect for final GO-to-M5-A2 vs KILL-and-bank ruling

Pairs 2-3 session (lock m5a-pairs 09:43:09Z -> 09:53:07Z, boot id aad5bb3d unchanged at every boundary, R1 quiesce rc=0 before all 8 launches, same-binary md5 at each arm, byte-identity guard enforced core_test fa1cba6181b120da37f1e69ffc1fed32 == pair 1 bytes, post-chain runners=0 watchers=0, sentinel DONE-M5A-PAIRS, n=3 scorer rc=0). Harness: m5a_score.py eb01574e5362cfb6877133560737b09f (375 amendment), m5a_pairs.sh 639f94f0a8faf94db76e6065d42fffc8 (new driver, Gate 1/2/3 legs omitted per chain-resume economy - those gates PASSed on these exact bytes in the 374 session, tree unmoved; rc-assertion idiom carried), m5a_chain.sh e0b5d326908900882fa99ff3bac1febc. Pre-arm validation reproduced pair 1 exactly incl pool_adj_ratio 1.196201 (Architect worked value).
BINDING n=3 (coordination re-derived every ratio from raw decode_tok_s / wall_ms lines in the arm logs): raw pp2x2/u4 = [1.227237, 1.209791, 1.189003] median 1.209791; pool_adj_ratio = [1.196201, 1.193808, 1.189004] median 1.193808; ALL >= 1.15 on every pair AND median, both bars. Per-pair hard bindings all PASS (hit >= 55.0, plan_rejects 0, adapt_law 1 identical, live_slots 3744 equal, cadence 289/288, |hit(pp2x2)-hit(s2x2)| 0.0 pp). GATE4: 0 clauses not PASS.
VARIANCE SETTLED BY MEASUREMENT (the reason pairs 2-3 were ordered): the six 2-lane arms are deterministic (hit 59.7184, res_swaps 16112, copy 26978.9 MiB, evicted 14963 identical across all); u4 is the moving arm (56.3251 / 56.9541 / 57.5277, range 1.2026 pp; 58.0556 in preview). The retired 2.0 pp identity clause would have failed ALL THREE pairs on u4-side drift alone while pool_adj_ratio sits 1.189-1.196 throughout. ms_pool/win is arm-independent within noise (u4 50.95-52.30, s2x2 49.96-51.25, pp2x2 50.30-51.13); its u4-minus-pp2x2 delta swings +1.995 to -0.174 - no systematic u4 pool tailwind. The 375 re-spec is vindicated: the GO survives the anti-confounder rail on all three pairs.
BONUS CAPACITY FACTS (report-only, verbatim in report): ctx 4096 x 8 refused at prefill (stream 1 / stream 3); ctx 2048 x 8 also refused (stream 4 / stream 6) after prefill reached 1183.6 / 1356.9 tok/s per stream. Eight concurrent streams do not fit the KV pool on this 12 GB card at either context with the tier profile-filled at 6,314 MiB; halving context moved the refusal later but did not remove it. M5-A2 serve design must size streams against KV pool, not just tier.
PACKET: branch exp/m5a-pingpong-probe-350 tip c3886d07b1b03782fba78f31d477d95a1e720379 (parent 9083af3b, docs-only +152, docs/reports/report-m5a.md md5 8b2bd46a2d94d93b0ea6248e19ad9056); scored bytes unchanged (all arms 9083af3b / fa1cba61). Artifacts: g4p2-u4 a44761736a7913d0b09ca7413242806d, g4p2-s2x2 45e8499c4ae8475519b77f31f15f5c18, g4p2-pp2x2 42c77f3c577ef36183702a3d22e8d4ff, g4p3-u4 5810dffe84fdd7e726f63fc042924ddb, g4p3-s2x2 3e170cd50ed0969aa27528ee31e6fc7d, g4p3-pp2x2 e7a823681612b91d4ac836add2513ec2, g4b2048-u8 c914a1a71ef4f5be179f62aeb4749d9b, g4b2048-pp2x4 24d7c8700f77a16dd717491b39da0cae, pairs-status 4b3a497605377687e1017530b2fafe41, sentinel a8a3ad365d2a7010abd24f9267294f3e, driver log 66b193d81e14902241fb26e7c52439fc. Gate 1-3 captures unchanged from 374 (same bytes, same PASS). Nothing merged per 350 law; worker held. counter 334.

<!-- entry:end -->

---

<!-- entry:start id=entry-375 label=§375 -->
<a id="entry-375"></a>
## 375. 350: Architect verdict rulings banked PRE-ARM (pairs 2-3 ordered; Gate 4 identity clause re-specified with binding pool-adjusted speedup; bonus ctx 2048 x 8 pair) - PAIRS GO

RULING 2 (pair-count): Option (a) APPROVED - run pairs 2 and 3 under R1 with the patched m5a_chain.sh rc-assertion fix (harness md5 disclosed before arming). Pair 1 stands as recorded; pairs 2-3 complete the pre-registered n=3 paired set. (Coordination correction to the ruling text: pair 1 ran on core_test fa1cba6181b120da37f1e69ffc1fed32 from 9083af3b, NOT ff72ca65 which was superseded at the probe fix; pairs 2-3 must run on the identical fa1cba61 bytes.) Scorer prints per-pair ratios (pp2x2/u4, pp2x2/s2x2), per-pair spreads, per-pair ms_pool / ms_pub_wait, and per-pair pool-adjusted ratio.
RULING 1 (binding identity clause): final GO verdict HELD until pairs 2-3 land. Pre-registered adjudication amendment, VERBATIM clause replacement for Gate 4 cross-arm identity + kill/GO across n=3 pairs:
  * HARD BINDING on every arm of every pair: plan_rejects == 0, adapt_law == 1, live_slots equal, cadence identity equal, observed_hit_rate >= 55.0 pct, and |hit(pp2x2) - hit(s2x2)| <= 0.5 pp.
  * |hit(2-lane) - hit(u4)| becomes REPORT-ONLY (printed per pair alongside ms_pool delta), replaced as the anti-confounder rail by the binding pool-adjusted speedup check: per pair, u4_pool_adj_ms = u4_wall_ms - max(0.0, u4_ms_pool_per_win - pp2x2_ms_pool_per_win); pool_adj_ratio = u4_pool_adj_ms / pp2x2_wall_ms.
  * BINDING GO BAR (n=3 pairs): raw pp2x2_tok_s / u4_tok_s >= 1.15 on median AND on all 3 pairs, AND pool_adj_ratio >= 1.15 on median AND on all 3 pairs. (Mathematically prevents any u4 hit-rate tailwind from creating a false GO.)
Rationale banked: u4 drifted 58.0556 -> 56.3251 (-1.73 pp) on identical bytes with live_slots/cadence/plan_rejects proving zero posture mismatch; subtracting the entire 1.995 ms/win ms_pool advantage from u4 (78.894 -> 76.899 ms, matching pv-u4 76.902) still yields pool_adj_ratio 1.1962 for pair 1 (+19.62 pct > +15.0).
RULING 3 (bonus): bank the ctx 4096 x 8 POOL REFUSED result verbatim in report-m5a.md as a 12 GB capacity fact, AND run one report-only ctx 2048 x 8 pair (u8 vs pp2x4, n=1, non-binding) after pairs 2-3 for the 2xT=4 vs T=8 M5-A2 design data point.
PRE-ARM SCORER VALIDATION (coordination requirement): the amended scorer must reproduce pair 1's numbers read-only on the existing g4 logs INCLUDING pool_adj_ratio = 1.1962 for pair 1 (the Architect's worked value) before pairs 2-3 launch. No auto-merge into hydragen-v2 either way. Board the completed n=3 Gate 1-4 packet + docs/reports/report-m5a.md on verdict for the final M5-A GO -> M5-A2 launch decision. counter 333.

<!-- entry:end -->

---

<!-- entry:start id=entry-374 label=§374 -->
<a id="entry-374"></a>
## 374. 350 chain r2 COMPLETE: Gate 1-3 PASS (Gate 2 first real 256/256 parity), kill gate GO 1.2272x, ONE binding clause FAIL (u4-vs-2-lane hit identity 3.3933 pp > 2.0 pp), pair-count shortfall disclosed

Chain r2 (lock m5a-chain 08:47:44Z -> 09:18:11Z, boot id aad5bb3d unchanged at every boundary, quiesce rc=0 before every launch, clamp 260.00 W, post-chain runners=0 watchers=0). Posture: tree 9083af3bfaff94be54e075c82317aa5c8262edbb, core_test fa1cba6181b120da37f1e69ffc1fed32, serve e16476727d545a160e0b63d8c4c4bb66 (unchanged across the probe fix), scorer 0a2151c2abb5934f30d05799555d33b9 (lineage bea42f6a -> 2bb2d9b5 floor 55.0 -> 3d091290 group=0 -> 0a2151c2 denominator), chain driver c463a173, prompts 41f5a733.
GATE 1 PASS 09:09:25Z (failing set exactly {#142 ple_parity, #338 cuda_spill_guard}, unit rc=0, nm clean, engage clauses 1/1). GATE 2 PASS 09:12:37Z, FIRST REAL TOKEN COMPARISON EVER MADE BY THIS PROBE, both tiers: [m5a parity ids] arm A m5a-s2x2 ids 0 1 2 3 arm B m5a-pp2x2 ids 10 11 12 13 paired_by_position 1 counts 4/4; tokens 256/256 exact; final-logits max_abs_diff 0.000e+00; NaN 0; denominator assertions PASS tokens_compared 256 + streams_compared 4/4. g2-bf16.log 727aa69aa7d2b343b214e77b06ba2062, g2-fp32.log 1b4a78c3fb93af05bfafcb216d7cd130. Report-only nt2-vs-nt4 diagnostic: bf16 67/256 (26.17 pct) rel_L2 9.591e-01; fp32 52/256 (20.31 pct) rel_L2 9.529e-01.
GATE 3 PASS: 0 clauses not PASS across all arms/both logs (spin 0, batch_memop 0, eager_fallbacks 0, repatch_failures 0, hookB_vram_mib 20.0, lost 0 slots, leaks 0).
GATE 4 scored 09:16:44Z (ctx 8192, 32+256 windows, shipped law owner A 1 owner B 0 one_service 1 cadence 1 max_swaps 384 adapt_law 1 async 0): u4 50.7009 tok/s hit 56.3251; s2x2 46.6501 hit 59.7184; pp2x2 62.2220 hit 59.7184; plan_rejects 0 all arms; live_slots 3744 all; cadence 289/288 all. PASS: hit floor 55.0, plan_rejects, adapt_law identity, |pp2x2-s2x2| 0.0 pp, live_slots, cadence. FAIL (binding): |hit(2-lane) - hit(u4)| <= 2.0 pp at 3.3933 pp. KILL GATE: GO, pp2x2/u4 = 1.2272 (+22.72 pct vs u4, +33.38 pct vs s2x2). Coordination verified decode_tok_s lines directly from the three logs and the ratio arithmetic. g4-u4.log 2e7e32d4e382a9b55cf97187e6bfa108, g4-s2x2.log 372e7f6f85bfaf3c07afd4b985f187dd, g4-pp2x2.log 31a09dc078e1e63bbcfa347a116fd247, chain-status f82e80299f8670194dcf8e1a204cf950, sentinel a6ed6b50dbd1a30f46f030549a7436fc (DONE-M5A-CHAIN).
VARIANCE FACTS on the FAIL (no ruling): the two 2-lane arms are identical to 4 decimals and s2x2 reproduces the preview value 59.7184 byte-identically; u4 moved 58.0556 (preview) -> 56.3251 (scored) on identical bytes, widening the spread 1.6628 -> 3.3933 pp. The drift is on the u4 arm's trajectory, not the 2-lane side. Tier/residency mismatch is directly EXCLUDED by the PASSing identity clauses (live_slots equal, cadence identity, plan_rejects 0, adapt_law identity).
PAIR-COUNT SHORTFALL (disclosed by worker, coordination confirmed): 366 pre-registered 3 PAIRED clean-process invocations of u4/s2x2/pp2x2; the chain ran ONE set (single g4-u4/s2x2/pp2x2 logs). The scored GO and the FAIL both rest on a single pair. Bonus report-only arms at ctx 4096 x 8 streams both rc=3 capacity refusal (POOL REFUSED a page at prefill; g4-u8 5292d98a, g4-pp2x4 440c3995), no throughput printed.
HARNESS GAP (disclosed): m5a_chain.sh:126-127 appends the gate4 scorer table without asserting its exit code, so the binding FAIL did not abort the chain; nothing binding ran after it (both later arms report-only, both refused). Worker offered an rc-assertion patch; coordination GOed harness-only patch with md5 disclosure, NO re-arm pending the Architect ruling on: (1) disposition of the binding identity FAIL given the u4-variance evidence, (2) whether the pre-registered 3-pair requirement must be satisfied (pairs 2-3 would also directly measure u4 run-to-run spread), (3) bonus-arm capacity refusal disposition (report-only). No merge either way per 350 law; GO-to-M5-A2 vs KILL-and-bank is the Architect's call. counter 332.

<!-- entry:end -->

---

<!-- entry:start id=entry-373 label=§373 -->
<a id="entry-373"></a>
## 373. 350: Architect CONCURS with 372 rulings (no halt) + denominator assertion made binding for Gate 2 scoring

Architect ruling on the 372 board: position-within-arm pairing with equal-count guard + id-block print + scorer group=0 are strictly implementation repairs restoring the pre-registered Gate 2 clause, NOT a clause change; chain proceeds. ADDED BINDING SCORER REQUIREMENT (relayed msg_a10a477d8b4a): m5a_score.py must assert the Gate 2 denominator explicitly - tokens_compared == 256 AND streams_compared == 4 on each of fp32 and bf16 - so a 0/0 vacuous match is structurally impossible. Pre-arm validation: the new assertion must FAIL-LOUD when re-run read-only over the old vacuous logs g2-bf16.log a5f929f586ee92b6c547cea35814ff8c / g2-fp32.log e7e532fb7fcf6fed48e7ce8643e8a9ef. Scorer lineage: bea42f6a -> 2bb2d9b5 (371 floor) -> next md5 (group=0 + denominator), disclosed at launch. Chain proceeds: Gate 1 re-verify on fixed core_test bytes, then Gates 2-4, packet boarded on verdict. counter 331.

<!-- entry:end -->

---

<!-- entry:start id=entry-372 label=§372 -->
<a id="entry-372"></a>
## 372. 350 chain HARD STOP at Gate 2: parity block was VACUOUS (disjoint stream-id keys) + scorer grab() crash - fix ruling + restart-at-Gate-1

CHAIN SESSION (lock m5a-chain 08:08:26Z -> 08:33:06Z, boot id unchanged, clamp 260.00 W, box clean at stop, NOTHING consumed from Gate 4 pair counts): Gate 1 re-PASS on banked 370 bytes (failing set exactly {142,338}, unit rc=0, NM clean, ENGAGE both lines) at 08:30:05Z; Gate 2 bf16 + fp32 probe processes rc=0 at 08:31:36Z / 08:33:06Z; scorer then FAILed clause 1 and crashed -> DONE-M5A-CHAIN-FAIL gate2.

DEFECT 1 (probe, MATERIAL DISCLOSURE): the Gate 2 parity block has never compared a single token in any 350 run. hydragen_v2_core_test.cpp:5921 assigns each arm in one process a distinct stream-id block (id_base = results.size() * 10: s2x2 streams 0-3, pp2x2 10-13, u4 20-23); the verdict block :6297-6312 iterates a.gen and looks up b.gen by RAW stream id -> disjoint key sets -> every lookup continues -> printed tokens 0/0 and max_abs_diff 0.000e+00 is VACUOUS, not parity evidence. Coordination verified this directly at 61470ad8 (id_base line + the b.gen.find(kvpair.first) continue shape). The report-only 2xT=2 vs unified T=4 block has the same defect. NO prior banked verdict rests on the vacuous evidence (first Gate 2 run in 350; chain stopped before scoring anything else).

DEFECT 2 (harness): m5a_score.py:116 grab() default group=1 on a capture-group-free regex -> IndexError -> rc=1 -> hard stop. The FAIL clause above it (tokens 0/0) was the real signal.

RULING (coordination; clause text UNTOUCHED - implementation repair, same adopted class as the scorer line-anchor fix): (1) probe fix GO - pair parity arms by POSITION within arm with equal-count guard, print both id blocks auditable, same fix in the report-only block; the pre-registered clause always demanded exact 256/256 + 0.000e+00 and the probe was not implementing it. (2) scorer fix GO - group=0 one line, md5 disclosed. (3) RESTART AT GATE 1: probe fix changes core_test bytes -> prior Gate 1 PASS void for new bytes (same rule as the 368 r3 re-verify); full chain fresh with new md5s disclosed at launch. Architect notified with ~25 min halt window before Gate 2 scoring; no halt received as of this bank.

Artifacts: g2-bf16.log a5f929f586ee92b6c547cea35814ff8c, g2-fp32.log e7e532fb7fcf6fed48e7ce8643e8a9ef, chain-status 140bdfcc02f31810816e681b56cea396, sentinel 0c71e7e7deebb226b2579eec20e0ffcd; scorer pre-fix 2bb2d9b593b3c9fcd820b5ae9d039158 (itself the 371-mandated floor delta from bea42f6a), preview_check 2c613c6f85d84dbbdcb0aef9159a2df7 (same floor delta, report-only). counter 330.

<!-- entry:end -->

---

<!-- entry:start id=entry-371 label=§371 -->
<a id="entry-371"></a>
## 371. 350 posture preview FAIL on hit floor only -> Option (ii): floor re-anchored to >= 55.0 pct (verbatim), ARM GO issued

PREVIEW (non-gated, Architect-authorized, exact Gate 4 posture on ff72ca65 / e1647672, tree 61470ad8, lock holder m5a-preview released 07:57:05Z, R1 + boot-id clean): COND2 plan_rejects 0 both arms PASS; COND3 |hit(s2x2)-hit(u4)| = 1.6628 pp <= 2.0 PASS (the ctx-512 3.1 pp drift did NOT bite at 288 windows); COND1 hit floor FAIL - u4 58.0556, s2x2 59.7184 vs 75.0. Worker stopped before Gate 2 per decision rule; nothing consumed from pair counts. Posture identity held: owner A 1 owner B 0 one_service 1 cadence 1 max_swaps 384 adapt_law 1 async 0; res_epochs 289 firing all 288 timed windows; evicted == law pairs (14471 u4 / 14963 s2x2); capped 0 empty_slots 0; residency cost 0.75 ms/epoch; live_slots 3744, card free 387 MiB after prefill, hookB_vram 20.00, leaks 0, NaN 0. Preview throughput (report-only): u4 52.0144, s2x2 45.8964 tok/s (split penalty -11.8 pct real at scored scale; pp2x2 not previewed). Artifacts verified at my side: pv-u4.log 89c0680c8560e0aa958912e53abcbef8, pv-s2x2.log e68611dcfce64ec5cec06b649e5f1866, preview-check.txt 9f3a5394d1240b12738b7aedd612b172, preview-status.txt 46370451984a1ef18150f220bdac7e87, sentinel 075303a3e03c2b35c4cf05f86d11b0c1, driver 7212a513bcdefbef12269834b08980ff; NEW harness m5a_preview.sh 31a724669857e2de05e41c43ba976cb7, m5a_preview_check.py 873f82999ce233d5376279e86133ee37.

RULING (Architect): Option (ii) - pre-arm re-anchor of the Gate 4 hit-rate sanity floor to the measured capacity band >= 55.0 pct, all mechanism + identity clauses stay binding. Rationale: preview proves residency working at full capacity (live lift +21.5 pp over the 36.6 pct static profile on 3,744 slots); a binding 55.0 floor still guards against a silently dead residency table while honestly reflecting 12 GB VRAM capacity on fresh diverse C4 decode. CORRECTION to coordination caution (b): 128 GB system RAM eliminates host page-cache eviction on cold misses only - the 3,744-slot GPU tier ceiling is bounded by 12 GB VRAM, and the 85-92 pct serving band comes from multi-turn/prefix-similar serving traffic, not host RAM. Option (i) (report-only) and (iii) (workload change) not taken.

VERBATIM AMENDMENT TO SECTION 368 GATE 4 SANITY CLAUSES: "Binding residency & hit-rate sanity clauses (amended pre-arm from preview baseline u4=58.0556 pct / s2x2=59.7184 pct at 3,744 slots on 4x8,192 C4 fresh decode): plan_rejects == 0 on EVERY arm (u4, s2x2, pp2x2, u8, pp2x4); adapt_law == 1 and identical across all arms, live_slots equal across u4, s2x2, pp2x2, epoch cadence identity (res_epochs + epoch_window_count) equal across u4, s2x2, pp2x2; observed_hit_rate >= 55.0 pct on each of u4, s2x2, and pp2x2 (proves live residency lift over the 36.6 pct static profile on 3,744 slots); cross-arm hit-rate identity |hit(pp2x2) - hit(s2x2)| <= 0.5 pp AND |hit(2-lane) - hit(u4)| <= 2.0 pp; every arm prints full residency anatomy (adapt_law, res_epochs, res_swaps, plan_rejects, res_copy_mib, seated, evicted, observed_hit_rate). All other Gate 1-4 clauses (including Gate 2 static-tier exact 256/256 & 0.000e+00 parity, Gate 3 hygiene, binding Gate 4 kill/GO bar pp2x2_tok_s >= 1.15 * u4_tok_s, bonus report-only u8/pp2x4, R1 quiesce, and no auto-merge) stand unchanged."

ARM GO ISSUED to worker for the full gated Gate 2-4 chain on the banked 370 artifacts (tree 61470ad8, core_test ff72ca6554d87f325a00a01c8bb8920d, serve e16476727d545a160e0b63d8c4c4bb66, chain c463a173, score bea42f6a, gate1 987a3661 + gate1_run a164d73e, quiesce 3529a0fa, prompts 41f5a733; Gate 1 r3 PASS captures df907dd4 / d181c8f9 / 766c8fcd). Scorer must carry the 55.0 floor verbatim. counter 329.

<!-- entry:end -->

---

<!-- entry:start id=entry-370 label=§370 -->
<a id="entry-370"></a>
## 370. 350 fix-stage BANKED: 61470ad8 shipped-law + coherence fix, Gate 1 r3 PASS, resprobe plan_rejects 0 everywhere, posture preview GO issued

CODE (verified at my side): 61470ad8b56843ffe436e043abc4ffef76838854 (parent 317aadfd) on exp/m5a-pingpong-probe-350, ONE file hydragen_v2_core_test.cpp +65/-41 - exactly the file 368 names; 367 single-owner mechanism untouched, still graded by [m5a borrow posture]. Arm phase now arms shipped ResidencyService policy (enabled, adapt_law = 1 cadence-1 policy-331, swaps_per_epoch 400, shipped decay/floor/gain); interval-16/adapt_law = 0 block removed; no RES_ADAPT_LAW/_CADENCE/_SWAPS overrides anywhere; posture line prints EFFECTIVE cadence. Coherence: both hooks refresh_residency() after all bulk prefill (printed post-prefill line), hookB refreshes whenever hookA res_swaps OR res_epochs advanced (not only epoch boundary); anatomy print carries all 368 named fields.

BANKED BINARIES (rig tree at 61470ad8, build-m5a): serve e16476727d545a160e0b63d8c4c4bb66 (unchanged), core_test ff72ca6554d87f325a00a01c8bb8920d (was 0cb4bd44).

GATE 1 RE-VERIFY r3 PASS (07:23:15Z -> 07:44:52Z, bench.lock holder m5a-gate1, R1 quiesce, boot-id breaker): CTEST-RC=8 FAILED-SET exactly {142 ple_parity, 338 cuda_spill_guard}; UNIT-RC=0 with [m5a borrow posture]; NM clean both binaries + archive; ENGAGE incl [366 borrow posture] + [367 residency] lines=1. Captures: gate1-status.txt df907dd44ff03a2f5b9f0aaf5f7b8f55, ctest.log d181c8f9181df5002be3c6c89c7455c4, unit-cand.log 766c8fcd86d0cdbe221cbf778c80dc99 (byte-identical to prior unit run - deterministic), gate1-run-md5.txt ed8f3698a0015a28644b807a90f4a5a1, cand-sha.txt 8864d2e0b4d0831055093712d91d6628.

RESPROBE r2 (non-gated, ctx 512, 61 windows, ff72ca65): posture identical all arms (owner A 1 owner B 0 one_service 1 cadence 1 max_swaps 384 adapt_law 1 async 0); PLAN_REJECTS 0 ON EVERY ARM (was 1241 on 2-lane arms at 317aadfd) - 368 fix proven. u4 hit 63.3333 (swaps 5699), s2x2 = pp2x2 hit 66.4297 (swaps 6034, byte-identical residency anatomy between same-shape arms, spread 0.0000 pp exact); cadence identity 61/60 all arms; leaks 0, no POOL REFUSED, no CUDA error. Fixture-scale throughput orientation: pp2x2 68.0894 vs u4 56.8976 tok/s ratio 1.1967 (above the 1.15 bar at fixture scale); ms_pub_wait u4 688.4 vs pp2x2 117.63. Flagged not assumed: 75.0 pct floor unmet at ctx 512 (63.33-66.43) and |2-lane - u4| = 3.0964 pp > 2.0 pp clause, direction FLIPPED (2-lane now ABOVE u4) = trajectory drift not stale table; judged at scored ctx 8192 posture. Captures: resprobe-u4 f7db6a12ceac9a6cafd2bc55bc7ce1b3, s2x2 f2b575c50505affe36155ec0db3910b4, pp2x2 250cf0e3572bc06bc6d6b76f171c34a3, score 6bfb182eb6d4f1423df61d2129ee93f3, md5-list dd971eab38169551e20ebda9c0520bc5, sentinel 4566f3892436f337a9b04b3a95c29864.

HARNESS MD5 DELTAS (verified): score 71359f61 -> bea42f6aa43789b045289bbffbc99668 (368 clause grading, cadence identity keyed on res_epochs + epoch_window_count since index list caps at 40 under cadence 1); resprobe 6402d7e7 -> 0625931d428c1b2627caad4ded93e446; chain 239752db -> c463a173d99c09458ff267c4729197d5 (wording only, RES_ASYNC=0 export unchanged, Gate 2/3 env verbatim). Unchanged: gate1 987a3661, gate1_run a164d73e, quiesce 3529a0fa, build1 064d674f, prompts 41f5a733.

NEXT (Architect-approved msg_523003ce2905, dispatched msg_5ffc59f3d3b1): non-gated POSTURE PREVIEW - u4 + s2x2 at exact Gate 4 posture (4x8,192 c4, 32+256, shipped law) on ff72ca65 under lock+R1. Decision rule: both >= 75.0 pct + plan_rejects 0 + |s2x2-u4| <= 2.0 pp -> worker proceeds straight into the full gated Gate 2-4 chain without round-trip (this bank IS the ARM GO precondition); any miss -> stop before Gate 2, raw anatomy boarded for pre-arm ruling. Box clean 07:44:52Z: lock free, runners 0, ramwatch 4071, boot id unchanged. counter 328.

<!-- entry:end -->

---

<!-- entry:start id=entry-369 label=§369 -->
<a id="entry-369"></a>
## 369. Gate 1 ctest wall-time: two-pass harness practice APPROVED (Architect) + test-family-collapse named cleanup item

MEASURED MOTIVE (live 350 Gate 1 r3, started 07:23:15Z): ctest -j 1 serial over 339 registered tests costs 20+ min wall; GPU families dominate - gemm_w16_parity 126 s, prefill_fused_iq_test x16 variants at 76-100 s each (~20 min), pool_determinism 69 s; the remaining ~300 tests are mostly sub-second CPU-only.

APPROVED STANDARD HARNESS PRACTICE (opportunistic for any further 350 Gate 1 re-verify; standard for the next campaign; the in-flight serial r3 completes untouched): two passes replace one serial pass. Pass A runs the explicit GPU-touching regex (-R <gpu_regex> -j 1) under R1 quiesce; Pass B runs the complement (-E <gpu_regex> -j 8). Scorer MUST assert partition completeness (count(Pass A) + count(Pass B) == total_registered, disjoint) and evaluate the frozen failing-set clause ({142 ple_parity, 338 cuda_spill_guard} by test number/name) across both logs combined. The regex list and harness md5 are banked verbatim before arming; a GPU test missed into Pass B fails loud and gets PROMOTED to Pass A, never silently retried. RESOURCE_LOCK via set_tests_properties in engine/CMakeLists.txt rejected for now (upstream-lineage code, outside probe scopes); blind -j N over GPU tests rejected (VRAM-contention false-fail risk on 12 GB cards - what the -j 1 law protects).

NAMED CLEANUP ITEM (confirmed, out of probe scope; target a future test-infra milestone): collapse the parameterized ctest families (prefill_fused_iq_test x16, native_expert_parity format matrix) into loop-over-variant binaries - each variant process currently re-pays model-load setup; ~half the suite wall time. CAUTION for the executing milestone: collapsing variants shifts numeric ctest indices, so bank a test-name mapping alongside the {142, 338} index reference to keep Gate 1 comparability unbroken.

REJECTED (for the record): tiering Gate 1 into a fast subset per re-stage - never; the identical full-registered-set property is what makes Gate 1 comparable across artifacts. Deletion stays off the table (bank-don't-delete law; frozen failing-set clause text). counter 327.

<!-- entry:end -->

---

<!-- entry:start id=entry-368 label=§368 -->
<a id="entry-368"></a>
## 368. 350 Gate 4 pre-arm AMENDMENT 2 (Architect): stale-res_ coherence bug root-caused (option (a) framing SUPERSEDED) + shipped adapt_law = 1 ruling

SUPERSESSION: the 367-era census-shape explanation for the u4-vs-2-lane hit gap (worker-framed, coordination-endorsed) is FALSE. ResidencyService::note() is 100 pct additive and batch-split invariant (residency_service.hpp:190-212), and all_resident(l) is never true on a 15.2 pct tier. TRUE CAUSE, Architect-verified in resprobe-s2x2.log + residency_service.cpp:465 and coordination-verified at my side (log lines 308/312 hookA hit 40.71 pct vs hookB 44.90 pct; line 323 plan_rejects 1241 seated 1131; cpp:465 rejects any swap whose cache.slot_of(layer, victim) != planned slot): hookB's bulk_prefill/bulk_close for streams 2,3 borrowed and refilled the same 1,131 tail slots AFTER hookA (expert tier fill: 1131 slots claimed), updating only hookB.res_; hookA.res_ stayed stale on all 1,131 tail slots, so hookA.epoch_window_end dropped 941 planned swaps (plan_rejects 1241 vs 0 on u4) - the whole -8.57 pp handicap. Even WITH the handicap resprobe pp2x2 cut ms_pub_wait 920.4 -> 152.4 ms (-83.4 pct), beat s2x2 by +34.9 pct and u4 by +8.36 pct at ctx 512 (report-only, not Gate 4 posture).

MANDATORY FIX (hydragen_v2_core_test.cpp): (1) after ALL bulk_prefill/bulk_close completes and before warmup window 0, call hookA.refresh_residency() AND hookB.refresh_residency() so both views match ExpertCache verbatim; (2) after hookA.finish_window(stream_A) syncs, call hookB.refresh_residency() whenever hookA stats res_swaps or res_epochs advanced; (3) plan_rejects == 0 on every arm becomes a BINDING clause.

ADAPT_LAW RULING: use the SHIPPED ResidencyService default (enabled = true, adapt_law = 1 cadence-1 policy-331, swaps_per_epoch = 400, decay 0.970 floor 2.00 gain 1.50, HYDRAGEN_V2_RES_ASYNC = 0) on ALL Gate 4 arms. adapt_law = 0 (interval 16) is the obsolete pre-331d rule (residency_service.hpp:123; restored only via HYDRAGEN_V2_RES_ADAPT_LAW=0) and explains resprobe stalling at 58.6 pct with 3-4 epochs in 61 windows; shipped law reaches 85-92 pct in serving (g349-auto-flood 91.82, g349r2-p3-calib 92.59).

VERBATIM AMENDMENT 2 TO SECTION 367 GATE 4 (replaces posture + sanity clauses; all else unchanged): "Gate 4 (Decisive Throughput Kill Gate - Paired Same-Binary on ms01 under R1, pre-arm amendment 2): Workload posture: 4 active streams prefilled to 8,192 tokens each via bulk_prefill, gdn_bf16 = true, use_hits = true, gpu_topk = true, profile-initialized expert tier (>= 5,800 MiB, target 6,314 MiB / ~3,744-3,792 slots) with SHIPPED live single-owner ResidencyService ON (enabled = true, adapt_law = 1, swaps_per_epoch = 400, shipped default decay/floor/gain, HYDRAGEN_V2_RES_ASYNC = 0) identical across all arms. In 2-lane arms: after all prefill/bulk_close completes and before warmup window 0, both hookA.refresh_residency() and hookB.refresh_residency() are called so both views match ExpertCache verbatim; hookB sets residency.enabled = false and shared_res_svc = hookA.residency_service() so hookB.fetch() forwards note() into hookA's single service; each window finishes and syncs stream_B before hookA.finish_window(stream_A), and calls hookB.refresh_residency() after stream_A syncs whenever hookA's res_swaps or res_epochs advanced. Warmup = 32 windows + 256 timed steady-state decode windows (1,024 generated tokens). Bonus report-only arms u8 and pp2x4 use the same shipped live single-owner residency posture (8 streams at 4,096 context, 32 warmup + 256 timed windows). Binding residency & hit-rate sanity clauses: plan_rejects == 0 on EVERY arm (u4, s2x2, pp2x2, u8, pp2x4) - proves zero stale-res_ coherence defects; observed_hit_rate >= 75.0 pct on each of u4, s2x2, and pp2x2; cross-arm hit-rate identity: |hit(pp2x2) - hit(s2x2)| <= 0.5 pp (binding; expected 0.0000 pp exact) AND |hit(2-lane) - hit(u4)| <= 2.0 pp (binding; allows small 288-step nt=2 vs nt=4 Default-pool trajectory drift while blocking any tier/residency mismatch); every arm prints full residency anatomy: adapt_law, res_epochs, res_swaps, plan_rejects, res_copy_mib, seated, evicted, observed_hit_rate. Gate 2 stays verbatim on the static tier (no hit-rate floor; exact 256/256 token and 0.000e+00 logit parity in both fp32 and bf16). All other Gate 1-4 clauses (including binding pp2x2_tok_s >= 1.15 * u4_tok_s kill/GO criterion, R1 quiesce, and no auto-merge) stand unchanged."

Stage at this point: 317aadfd residency wiring (Gate 1 re-verify PASS, gate1-status d8eedc6b, binaries serve e1647672 / core_test 0cb4bd44 - SUPERSEDED by the fix re-stage), harness chain 239752db score 71359f61 gate1 987a3661 resprobe 6402d7e7 gate1_run a164d73e. Worker FIX GO issued: post-prefill refresh + per-epoch refresh + adapt_law = 1 + resprobe quick check plan_rejects == 0 + Gate 1 re-verify + new md5s; ARM GO follows my bank. counter 326.

<!-- entry:end -->

---

<!-- entry:start id=entry-367 label=§367 -->
<a id="entry-367"></a>
## 367. 350 Gate 4 AMENDMENT (Architect, pre-arm, verbatim): option (a) residency-ON scoped to Gate 4 + single-owner residency coherence requirement

Worker-flagged, coordination-verified conflict: Gate 4's residency.interval = 0 static tier and the binding observed_hit_rate >= 75.0 pct clause are mutually exclusive on this rig. Coordination greps of /var/tmp/m5a-logs: static 6,314 MiB / 3,744-slot tier hit rates 36.6390 pct (c4 corpus ctx 4,096, pool 62.478 ms of 84.5 ms window) and 22.7173 pct (repo fixtures, pool 87.492 ms of 113.8 ms); 3,744 of 24,576 expert-layer slots = 15.2 pct coverage. Section 366 premise numbers derive from the residency-ON posture (res83 epoch 16 x 1024 ~88.5 pct; report-337 ctl pool 14.08 pub_wait 12.03). Option (a) APPROVED by the Architect, scoped to Gate 4 ONLY; Gate 2 stays verbatim on the static tier (no hit-rate floor; exact 256/256 token and 0.000e+00 logit parity in both fp32 and bf16).

COORDINATION SOURCE CHECK on e157abdc (confirms the coherence requirement): each CompositionHook owns a private res_ vector (composition.hpp:893, assigned composition.cpp:286) and a private ResidencyService res_svc_ (note() at :3231, epoch_window_end / _async at :3562-3571). Two hooks running live residency independently would race model_->experts() and leave hookB.res_ pointing at overwritten slots; HYDRAGEN_V2_RES_ASYNC=1 would let hookA's copy stream overwrite slots while stream_B reads them.

SINGLE-OWNER RESIDENCY REQUIREMENT (same 3 authorized code files, ~20 lines): (1) Config::shared_res_svc default nullptr = inert for shipped callers, plus hookA.residency_service() getter and hookB.refresh_residency() (reloads hookB.res_ from model_->experts().slot_of(l, e), sets res_dirty_ = true). (2) s2x2 / pp2x2 / pp2x4: hookA owns residency (interval = 16, max_swaps = 1024); hookB residency.interval = 0 (never fires swaps) with shared_res_svc = hookA.residency_service() so hookB.fetch() notes into hookA's single histogram - all 4 or 8 streams feed the exact same ResidencyService across u4, s2x2, pp2x2. (3) HYDRAGEN_V2_RES_ASYNC = 0 across ALL Gate 4 arms; in 2-lane arms finish+sync stream_B before hookA.finish_window(stream_A), then after stream_A syncs on any window where hookA.stats().res_epochs advanced, call hookB.refresh_residency(). (4) Re-run Gate 1 (ctest, nm, new unit check for shared_res_svc / refresh_residency non-owning posture) and re-bank binary md5s before ARM GO.

VERBATIM AMENDMENT TO SECTION 366 GATE 4 (replaces the Gate 4 posture + sanity clauses; all other Gate 4 clauses stand unchanged): "Gate 4 (Decisive Throughput Kill Gate - Paired Same-Binary on ms01 under R1, amended pre-arm): Workload posture: 4 active streams prefilled to 8,192 tokens each via bulk_prefill, gdn_bf16 = true, use_hits = true, gpu_topk = true, profile-initialized expert tier (>= 5,800 MiB, target 6,314 MiB / ~3,744-3,792 slots) with live single-owner ResidencyService ON (interval = 16 windows, max_swaps = 1024, HYDRAGEN_V2_RES_ASYNC = 0) identical across all arms (in 2-lane arms hookB forwards note() to hookA's ResidencyService, never fires swaps, syncs stream_B before hookA.finish_window(), and calls hookB.refresh_residency() after any epoch advance). Warmup = 32 windows (2 full residency epochs before timing starts) + 256 timed steady-state decode windows (1,024 generated tokens). Bonus report-only arms u8 and pp2x4 use the same live single-owner residency posture (interval = 16, max_swaps = 1024, HYDRAGEN_V2_RES_ASYNC = 0, 32 warmup + 256 timed windows, 8 streams at 4,096 context). Binding residency & hit-rate sanity clauses: observed_hit_rate >= 75.0 pct on each of u4, s2x2, and pp2x2, with cross-arm spread <= 0.5 pp across u4, s2x2, and pp2x2. Every arm must print per-arm residency anatomy: res_epochs, res_swaps, res_copy_mib, swap_window_indices, and observed_hit_rate, verifying cross-arm epoch cadence identity directly from logs. All other Gate 4 clauses (3 paired clean-process invocations under R1 for u4/s2x2/pp2x2, 2 bonus report-only invocations for u8/pp2x4, binding >= +15.0 pct kill/GO criterion pp2x2_tok_s >= 1.15 * u4_tok_s, Gate 1-3 clauses, no auto-merge) stand unchanged."

Worker stage state at this point: branch e157abdc (7 commits, only the 3 authorized code files, +1031/-22), staged serve 9d2e7170fe1832ede1dccc3799cdac67 / core_test bec1325f8bc63ae7ec2797ee006bdcaf (SUPERSEDED by the residency re-stage), harness m5a_quiesce.sh 3529a0fa (one-line clone of e24bf31b), chain 13c4484d, score 98c16946 (read-only validated on 349 logs), smoke clean (hookB_vram_mib 20.00, 0 slots lost, spin 0, batch_memop 0, eager 0, repatch 0). No gated arm has run. counter 325.

<!-- entry:end -->

---

<!-- entry:start id=entry-366 label=§366 -->
<a id="entry-366"></a>
## 366. 350 M5-A PRE-ARM: M3 CERTIFIED at b8ffec2b; owner authorizes standalone 2-lane ping-pong micro-probe; verbatim gate table banked BEFORE any GPU arm

M3 CERTIFIED (M3-1/M3-2/M3-3) at hydragen-v2 TIP b8ffec2b per owner directive (Item 1 e473). Owner authorizes Stage M5-A (350): gated standalone 2-lane graphed GPU Front || CPU Pool ping-pong micro-probe. Architect mandate adopted verbatim; coordination verifies premises, banks this block, cuts the branch, dispatches.

COORDINATION VERIFICATION on b8ffec2b (all premises confirmed by direct read): CompositionHook::Config at composition.hpp:60-89 (pool_threads=11 at :86); pool_ constructed composition.cpp:256, deleted :681; rope tables cudaMalloc :393-394, build+copy :398-401, sk::rope_table_set :402, freed :678-679; window cap from sk::kWindowMaxT at :285; execute :2399; post_publish :2961; fetch pub_wait cudaEventSynchronize(ev_pub_) :3092; sc::expert_pool_dispatch_multi :3142; g_expert_profile = /home/thirteenthd/hydragen-experimental/expert-profile-learned-7292092bd2.bin at hydragen_v2_core_test.cpp:104.

BRANCH: exp/m5a-pingpong-probe-350 cut at hydragen-v2 b8ffec2b and pushed. exp/ prefix per owner rule: stays archived if the kill gate fires; NO auto-merge into hydragen-v2 regardless of PASS/KILL - Gate 1-4 results board to Architect first for GO-to-M5-A2 vs KILL-and-bank ruling. STRICT SCOPE: standalone micro-probe ONLY; ZERO edits to hydragen_v2_serve.cpp or server.py. AUTHORIZED FILE SET (4): engine/include/hydragen/composition.hpp, engine/src/hydragen/composition.cpp, engine/src/hydragen/hydragen_v2_core_test.cpp, docs/reports/report-m5a.md.

WORKER LAW: hermes agent (local qwen3.8-flash-next-iq3_s xhigh from host config), top-level worktree (parentWorktreeId null), semantic branch name, never bazzite/opencode2. Rig hygiene = 349 R1 law + b8ffec2b debt: R1 quiesce gate before EVERY binary launch (0 hydragen_v2_* procs, nvidia-smi memory.used <= 512 MiB, utilization.gpu <= 5 pct, MemAvailable >= 40 GiB, 5 s settle), 1-strike circuit breaker, 260 W + 1650 MHz clamp untouched, and ZERO orphaned watch_restarts()/background watchers survive arm exit (365 debt: break the watcher when the leg bench exits).

SOURCE-VERIFIED PREMISES (Architect, verbatim): unified graphed T=4 runs ~42.4-44.7 ms/window (pub_wait ~14.7 ms GPU front while 11 CPU threads sit idle + pool ~21.1 ms CPU misses while GPU sits idle ~18 ms); measured T=2 (g349-auto-scale tele) ~26.6 ms/window with pool 10.59 ms (2 x 10.59 = 21.18 = zero CPU split penalty). Interleaving Lane A fetch(l) (CPU misses) with Lane B execute(l) (graphed GPU front) on ONE host thread hides one full half of the serial critical path with zero mutexes, zero extra CPU threads, zero spin-wait nodes.

IMPLEMENTATION SPEC (verbatim): (1) Minimal INERT Config additions, default 0/nullptr = 100% byte-identical for existing callers: shared_pool (ExpertPool*, non-null = borrow without constructing/deleting pool_, add expert_pool() getter); shared_rope_cos/shared_rope_sin (both non-null = borrow, skip cudaMalloc/cudaFree and rope_table_set, add rope_cos()/rope_sin() getters); window_max_t (when > 0 and <= sk::kWindowMaxT, size MT_ and hit-path/sink buffers to it; default 0 keeps kWindowMaxT=16 verbatim); optional shared_ple (or clean read-only mmap reuse, 0 VRAM either way); read-only census accessors for graph captures, replays, eager fallbacks, repatch failures, spin-wait node count (cudaGraphGetNodes, CU_GRAPH_NODE_TYPE_BATCH_MEM_OP == 0x0c == 0). (2) Probe mode --m5a-pingpong-probe in hydragen_v2_core_test.cpp: single ModelCore (real profile-filled tier, target 6,314 MiB / ~3,792 slots or max fitting >= 5,800 MiB, identical across arms; residency.interval = 0 static tier during timed decode), single PagedKvPool, single StreamStatePool; hookA owns ExpertPool(11) + RoPE, hookB borrows shared_pool + shared_rope with window_max_t = 4 (measure exact cudaMemGetInfo delta across hookB.open()); two non-blocking stream pairs (stream_A, side_A, ev_join_A, ev_fetch_A) and (stream_B, side_B, ev_join_B, ev_fetch_B). WARMUP CAPTURE LAW (CRITICAL): warmup window 0 captures hookA graph_[T_lane] serially on stream_A FIRST, then hookB serially on stream_B SECOND; NEVER overlap cudaStreamBeginCapture across streams; >= 8 warmup windows before timing. Single-thread steady-state ping-pong layer loop (L = 48): begin_window(rowsA, stream_A); begin_window(rowsB, stream_B); prologue l=0 execute both + cudaStreamQuery; for l = 0..L-1: Lane A fetch via cudaEventRecord(ev_join_A, stream_A) -> cudaStreamWaitEvent(side_A, ev_join_A, 0) -> hookA.fetch(l, tblA, side_A) -> cudaEventRecord(ev_fetch_A, side_A) -> cudaStreamWaitEvent(stream_A, ev_fetch_A, 0); if l+1 < L hookA.execute(l+1, tblA, stream_A) + cudaStreamQuery (flush GPU command buffer immediately before entering Lane B CPU pool); Lane B fetch symmetric; if l+1 < L hookB.execute(l+1, tblB, stream_B) + cudaStreamQuery; epilogue finish_window both, sync, sample argmax/gpu_topk, advance rows.

PRE-REGISTERED GATE TABLE (verbatim, binding): GATE 1 (Build, Units, Clean-Sheet): ctest failing set EXACTLY {#142, #338}, all other unit tests PASS; new unit test verifying default Config leaves shipped MT_=16/owning path unchanged AND window_max_t + non-owning shared_pool/shared_rope open/close hygiene; nm -C on hydragen_v2_core_test and hydragen_v2_serve: 0 forbidden legacy symbols (generate.cpp, verify.cpp, dflash2.cpp, mtp.cpp, strata_engine). GATE 2 (Bit-Exact Parity, HARD GATE): 4 realistic streams prefilled via bulk_prefill to >= 4,096 cells each (exercising QSA top-k indexer, paged KV, GDN, PLE, GPU hits), use_hits = true, static profile-filled tier, 64 decode steps (256 tokens total); run BOTH gdn_bf16 = false (fp32) AND gdn_bf16 = true (shipped bf16); BINDING: Ping-Pong 2xT=2 vs Serial 2xT=2 (identical initial states and static tier) MUST produce 256/256 exact token match AND max_abs_diff == 0.000e+00 on final-step logits across all 4 streams in BOTH fp32 and bf16; report-only diagnostic: token match rate and rel_L2 of 2xT=2 vs Unified T=4 (expected small nt=2 vs nt=4 Default pool float delta; 0 NaN/Inf). GATE 3 (Structure & VRAM Hygiene): spin_wait_nodes == 0 across all captured graphs on both hooks (0x0c check); graph_eager_fallbacks == 0 and repatch_failures == 0 during steady-state decode (post-warmup); extra VRAM delta of hookB.open() (window_max_t=4, shared_pool, shared_rope) <= 30 MiB (0 lost expert cache slots vs single-hook baseline); 0 CUDA errors, 0 NaN/Inf, 0 KV page leaks, 0 stream state leaks. GATE 4 (Decisive Throughput Kill Gate, paired same-binary on ms01 under R1): workload 4 active streams prefilled to 8,192 tokens each via bulk_prefill, gdn_bf16 = true, use_hits = true, gpu_topk = true, static profile-filled tier (>= 5,800 MiB, target 6,314 MiB / ~3,792 slots; binding sanity observed_hit_rate >= 75.0 pct and identical across all 3 arms within 0.5 pp); 8 warmup + 256 timed steady-state decode windows (1,024 generated tokens); 3 separate clean process invocations under R1 (same binary, same prompts, same tier): Arm 1 u4 baseline shipped unified graphed T=4 (1 hook, 4 streams); Arm 2 s2x2 reference serial graphed 2xT=2 (hookA full window then hookB full window - isolates pure split-batch dense-weight penalty from overlap gain); Arm 3 pp2x2 candidate 2-lane graphed ping-pong 2xT=2 (hookA || hookB layer-by-layer). 2 bonus report-only invocations under R1 (non-binding, 8 streams at 4,096 context, 256 timed windows): Arm 4 u8 unified graphed T=8; Arm 5 pp2x4 2-lane ping-pong 2xT=4 (window_max_t = 4 both lanes). Print per arm: wall_ms_per_step, decode_tok_s, pct_vs_u4, pct_vs_s2x2, ms_exec, ms_pub_wait, ms_pool, ms_upload, ms_combine, observed_hit_rate, live_slots, hookB_vram_mib, graph_captures, graph_replays, graph_eager_fallbacks, spin_wait_nodes, overlap_efficiency. BINDING KILL/GO: GO (advance to M5-A2 serve integration) iff Gates 1-3 PASS AND pp2x2_tok_s >= 1.15 * u4_tok_s (>= +15.0 pct net decode tok/s over unified T=4). KILL & BANK: pp2x2_tok_s < 1.15 * u4_tok_s -> stop cleanly, bank full report-m5a.md anatomy (u4 vs s2x2 vs pp2x2 + u8 vs pp2x4) and ledger closure on dev, keep exp/m5a-pingpong-probe-350 intact, board results to Architect for pivot ruling.

Hard-stop and board on ANY Gate 1-3 failure or Gate 4 verdict; no auto-merge. New scratch namespaces: /var/tmp/hydragen-m5a (+build), /var/tmp/m5a-logs; slugs m5a-* (never reuse 349 slugs). counter 324.

<!-- entry:end -->

---

<!-- entry:start id=entry-365 label=§365 -->
<a id="entry-365"></a>
## 365. 349 post-merge addendum: packet tip 91bdc145 cherry-picked to hydragen-v2 (b8ffec2b); orphan-watchdog hygiene finding banked

PACKET TIP CORRECTION: the final packet tip is 91bdc14519fa255e0f5d71f1c8515275415f7731 (section 7 item 7 added after the merge-window fetch), not 84bd88b9. Coordination merge a946b239 carried the origin tip 84bd88b9; 91bdc145 (docs-only, report-m3c.md +10) was cherry-picked onto hydragen-v2 as b8ffec2b, pushed, and ms01 ~/hydragen-sync180 ff-synced to b8ffec2b. hydragen-v2 TIP is now b8ffec2b.

HYGIENE FINDING (post-chain probe, no scored result affected, no re-run): m3c_run.sh watch_restarts() launches its restart watcher as a background subshell (while :; do sleep 10; done) that breaks only when engine started: exceeds 1, so a HEALTHY arm leaves it orphaned to PID 1 after the runner exits - found pid 613670 alive post-chain from the 4B arm (runner ALL-DONE failed=0 at 01:46:07Z). Earlier survivors were absorbed by board1 ARM STRAY-RUNNER-KILLED. It cannot corrupt a completed arm (only adds RESTART-FAIL lines) but it dirties the no-live-runner precondition that the swap driver and arm() contract rely on. Killed 02:00Z; box clean (runners 0, zero hydragen_v2_ procs, lock absent, ramwatch 4071 alive, boot id unchanged). Named fix if ever armed: break the watcher when the leg bench exits, not only on restart. Banked as harness debt for the next campaign using this rig.

counter 323.

<!-- entry:end -->

---

<!-- entry:start id=entry-364 label=§364 -->
<a id="entry-364"></a>
## 364. 349 M3-3 CLOSED: FULL PASS Gates 1-4 on the rebuilt binaries under R1; merged to hydragen-v2 at a946b239

FULL R1 RE-GATE 2026-12-13T00:35:58Z -> 01:46:34Z, DONE-M3C-CHAIN, zero power-offs, breaker never tripped, boot id aad5bb3d unchanged, zero timeout lines fired. Swap driver m3c_swap_r2.sh bdce9dea73841f64e0c9eb539a977c16 (preconditions + .pre-r3 rotation + staged md5 equality); chain driver m3c_chain_r2.sh b595c6b8098e643876080f408067f0f6 = e96ede49 with two hunks (Gate 1 RUN not stand; chain clause calls via s3b_r3).

GATE 1 C++ PASS 00:36:18-01:07:40Z on cand serve d2cc5fb4 / core_test 753519f2: ctest failing set exactly {142,338}; [m3_batch_auto_guard] with section (7), [coalesce_plan], [m3_admit_graph8 admit]; nm clean; 503TEST + AUTO503 14 units; graph8 bit-exact (captures 4 replays 104448 repatch_fail 0 spin 0). gate1-status.txt 26d63b31c67dac0cca14ef2e10f365bf.
GATE 2 PASS 8/8 01:08:11-01:18:14Z: pinned sha256 8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d and 5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae byte-identical; refused 0 all 8 legs; refused_bulk 0 on 4 candidate legs. parity-m3c.out 998f41607bc147a5cb6000767b22df27.
GATE 3 PASS 01:25:48Z (g349r3-p3-calib/q429): clauses-m3c-board2.txt 8d19c6a05fee019fb1c1b70c17cd07c2, 52 lines 0 failing. fill_200 1.0 on the STRICT branch (6/6 exact at 512, 0 guard lines - the S3 carve-out was NOT needed); 42+42 structured 503 Retry-After 1 overloaded, 24 structured 429 admission_full, refused_bulk 42, 0 OOM, starts 1, 0 leaks/400/conn-errors, walls 120.5/127.6 s.
GATE 4 board1 PASS 01:42:23Z: clauses-m3c-board1.txt 598f6afd4a06d8f3398e6f8fa2dfd745, 86 lines 0 failing. 4C g349r2-coal: wall 115.7 <= 116.0, fleet 70.8 >= 70.5, dec 75.2, PRIME 2010.9 >= 2000 (ttft 8336.0, prompt 16763), coalesce_passes 3, live_slots_min 3311, canary 5/5, fills 1.00, verify MISMATCH 0, census all-zero - the 117.2/69.9 near-miss cleared on re-measure, recorded as variance-consistent, not a measured fix effect. 4A g349r2-auto-scale: waves C1,2,4,6,8 ALL fill 1.00 errs 0; THE C=8 WEDGE IS GONE (same posture that deadlocked pre-fix now completes); 35 census refusals (refused_vram 29 + refused_bulk 6) with ZERO stdout ERR (grep -ac = 0) and ZERO co_chunk stderr fallbacks - silent-skip invariant engaged, reader never desynced; auto-floor 4735 >= 4352; s3b reads census-structured-refusals 35 and passes on the strict branch; sequence-first predicate condition did NOT recur, no predicate change written.
GATE 4 board3 PASS 01:46:34Z, FIRST-EVER 4B g349-auto-flood: clauses-m3c-board3.txt 358f802901a347d11e6a69cb4b305441, 97 lines 0 failing. --batch auto slots=16 FLOOD_C=12: 6x200 fill 1.0 strict, 66 structured 503, refused_bulk 66, census requests 74 refused 66 leaks 0, 0 OOM, starts 1, wall 126.6 s. Chain final clauses-m3c-chain-final.txt 358f8029 (coordination-verified md5sum), m3c-chain-status.txt cc360c765dad5c904ae15b793e8e54af.

MERGED: --no-ff into hydragen-v2 at a946b239 (exactly the 5 authorized files, +2228/-44: report-m3c.md 1723, server.py 84, bulk_prefill.cpp 105, core_test.cpp 119, serve.cpp 241), pushed to origin; origin branch feat/m3-batch-auto-bulk-guard-349 pruned (local branch held by worker worktree m3c, pruned at worker release); ms01 ~/hydragen-sync180 ff-synced to a946b239. Merge message carries disclosures (i) server.py ignore_eos fix, (ii) BCO stdout-protocol desync fix, (iii) S3 #606 clone scorers (unused on final arms), (iv) R1 quiesce gate + power forensics context, (v) timeout harness, (vi) 4C variance-consistent near-miss. M3-3 scoreboard returned to the Architect for M3 certification. counter 322.

<!-- entry:end -->

---

<!-- entry:start id=entry-363 label=§363 -->
<a id="entry-363"></a>
## 363. 349 BCO stdout-invariant fix landed + rebuilt + staged; full md5 chain banked; ARM GO for the R1 re-gate

FIX (hydragen_v2_serve.cpp + hydragen_v2_core_test.cpp only, commit e3fa4e6d, branch tip f55db3c3): two pure predicates above handle_line - v2_line_may_reply(co) = !co and v2_wave_may_announce(n_pend, n_co_hold) = n_pend > 0 and n_pend > n_co_hold. Seven handle_line stdout emissions gated on the first: BADM slot-out-of-range (:1526), BADM slot-busy (:1552), ERR OVERLOADED interactive sla (:1573), ERR OVERLOADED vram floor (:1589), ERR prompt exceeds context (:1631), ERR bind: (:1638), ERR tables: in ck_adopt (:1650); each still returns true with the slot released, and refused/refused_sla/refused_vram move only when a reply is allowed. ERR OVERLOADED no free slot (:1559) deliberately NOT gated (non-batch else branch where rq.co cannot be true). co_chunk gained bool announce; its four emissions mirror to stderr with prefix v2 coalesce (unsolicited reply suppressed, ruling 360) when no reader waits, so memory-safety faults stay visible without entering the paired stdout channel. run_coalesce_wave computes n_co_hold + announce; call sites :2290/:2332 pass it. ensure_vram_headroom / bulk_prefill.cpp byte-unchanged.

UNIT GUARD: test_m3_batch_auto_guard section (7), 7 CHECKs (BCO never replies; BGEN keeps reply; empty/one-BCO-hold/all-BCO-hold waves silent; one non-hold restores reply; plain wave unchanged). Predicates duplicated as file-local statics in the test TU (serve.cpp is its own executable per engine/cmake/hydragen_v2.cmake:68; test links hydragen_v2_core; moving them to bulk_prefill.cpp would be out of the authorized set) - named follow-up: hoist into hydragen_v2_core and delete copies. [m3_batch_auto_guard] ok; full --unit FULL-UNIT-RC=0, 31 lines 0 FAIL.

MD5 CHAIN (coordination-verified by md5sum on ms01): cand serve 53e6280e -> d2cc5fb4aced9a18b5feea7c14eb5b2b; cand core_test d2d499b0 -> 753519f256ddc3c8ad6e0f7000ba1600; ctl serve 97f8e669 and ctl core_test 8c3f4b5c UNCHANGED (untouched ctl tree). Engagement strings: new literal 4x in serve, BCO stdout invariant 1x in core_test (coordination counts). server.py still c68d2c5c both trees; test_batch_auto_349.py b3d7e716 unchanged, AUTO503TEST-RC=0 Ran 14 tests OK (testauto349-r3.log ends OK). Build byte-clone m3c_build1.sh f828fa53 unchanged; BUILD-OK cand 00:13:09Z ctl 00:13:11Z; grep -c error: = 0.

TIMEOUT HARNESS (staged, budgets = worker arithmetic from banked arms, coordination-approved as disclosed): m3c_run.sh 84b1debf -> 531fd35396cd553434bf09ecb58dfd5b, three hunks: BENCH_TIMEOUT_S (default 1200) wraps bench legs, PAYLOAD_TIMEOUT_S (default 3600) wraps payload, timeout -k 60; rc 124 writes named BENCH-TIMEOUT/PAYLOAD-TIMEOUT line and isolates the arm FAILED=1 ARMFAIL=1 so a killed leg can never score as a wave. Per-arm budgets: 900 s coal + floods, 1800 s 5-wave scale arm, 3600 s flood payload.

STAGED ARM SET (/var/tmp/m3c-logs/r1/, all coordination-verified; live paths untouched at 84b1debf/4814ddc1/fefa0f93/2dcb3650 still calling s3): m3c_run.sh 531fd353; m3c_board1.sh 80c7b177e47b9bd5a98564b65b65047d (slugs g349r2-coal + g349r2-auto-scale, timeouts 900/1800, scorer s3b_r3); m3c_board2.sh 4909e856cda6b6d8b616d65afc65d549 (g349r3-p3-*, 900, s3b_r3); m3c_board3.sh 58736ad48a14f1e1fcac68f8ef00dbdc (g349-auto-flood, 3600, s3b_r3); m3c_clauses_s3b.py d4606fa7; slug-only m3c_clauses_s3b_r3.py af46ca950226f119a5cae72ec3ddba1c (350 lines, exactly 3 slug lines moved, clause/bar/helper/threshold untouched) via asserting cloner clone349_s3b_r3.py b4bd421d (asserts d4606fa7 source + slug-onlyness); clone349_s3b.py 9e910c33. Packet 5l-2 + section 6 rewrite at f55db3c3.

ARM GO ISSUED: swap staged set, rotate predecessors, run Gate 1 C++ (updated [m3_batch_auto_guard] + [m3_admit_graph8 admit] probe) -> Gate 2 8/8 -> Gate 3 g349r3-p3-calib/g349r3-p3-q429 -> Gate 4 g349r2-coal/g349r2-auto-scale/g349-auto-flood, all under R1 + 1-strike breaker + ramwatch, scored under s3b_r3. Sequence-first ruling stands: if g349r2-auto-scale still shows fill < 1.0 with errs == 0 and census refusals > 0, hard-stop and board raw bench wave output for a read-only rescore ruling, zero extra GPU. counter 321.

<!-- entry:end -->

---

<!-- entry:start id=entry-362 label=§362 -->
<a id="entry-362"></a>
## 362. 349 Architect rules sequence-first on the C6 predicate; worker corrections to 359/360 numbers banked

SEQUENCE-FIRST RULING (Architect): no predicate bar change now. Keep s3b (d4606fa7) unchanged and run the 360 BCO-fix rebuild + full R1 re-gate (Gate 1 -> Gate 2 -> Gate 3 g349r3-p3-calib/q429 -> Gate 4 g349r2-coal / g349r2-auto-scale / g349-auto-flood). With the BCO stdout-desync fixed, refusals land cleanly on the real BGEN before streaming starts, so s3b may clear wave-C6/C8 outright as designed. ONLY IF g349r2-auto-scale on the fixed binary still logs fill < 1.0 with errs == 0 and census refused_vram + refused_bulk > 0 (confirming how the rig bench tallies refusals in-stream), hard-stop and board the raw bench wave output for a read-only rescore ruling with zero extra GPU spend.

WORKER CORRECTIONS TO COORDINATION NUMBERS (accepted, pinned before the wedge ruling leans on them): (1) guard lines in strata-g349-auto-scale-fix.log are 44, not 45 (grep -c v2 vram guard = 44, v2 vram guard (336-A) = 44, shrank expert tier = 44; grow-back 16 matches; boot log carries 0 guard lines; snapshot 436ffc0a prints 44). (2) LOCATION FIX to 360: hydragen_v2_serve.cpp:665 is a COMMENT (above the HYDRAGEN_V2_VRAM_GUARD env reader), not the guard body; CompositionHook::ensure_vram_headroom is DEFINED at engine/src/hydragen/bulk_prefill.cpp:711, DECLARED at engine/include/hydragen/composition.hpp:184, and only CALLED from hydragen_v2_serve.cpp at :1606, :2165, :3821 - the shrink arithmetic and tier-floor comparison live in the bulk_prefill.cpp body. This affects only the superseded clamp-hypothesis geography; the ORDERED 360 fix (BCO stdout invariant in handle_line :1523-1635 + co_chunk pend rule) is in hydragen_v2_serve.cpp as ruled. Both files are in the authorized 349 set. Packet 5l at 2b05ff82 carries s3b d4606fa7 staged-not-armed and the zero-GPU rescore 8596be87 (still 4 failing, bench errs counter blind to in-stream refusals). counter 320.

<!-- entry:end -->

---

<!-- entry:start id=entry-361 label=§361 -->
<a id="entry-361"></a>
## 361. 349 s3b staged + read-only rescore: census fix alone does NOT clear wave-C6 (errs==0 on bench side); predicate question boarded

S3B STAGED (not armed): m3c_clauses_s3b.py md5 d4606fa77fe3e2bd0e0f03e08e7748c1 built from ratified s3 e0ca3742 by printed cloner clone349_s3b.py md5 9e910c3329e0ccfbb679e897688c0306 (asserts source md5 before writing), 337 -> 350 lines, one edit region (source lines 234-238): grepc(L, ERR OVERLOADED) 1 -> 0, refusal count read from v2 serve admit: census refused_vram + refused_bulk; excuse predicate, status-shape/503-429 mapping, common_integrity, S3 scope all untouched. py_compile OK. Both staged in /var/tmp/m3c-logs/r1/; board scorer paths NOT swapped (board1 :210, board3 :157 still call s3). Timing note from worker: the live chain had already self-stopped at 23:41:44Z before any staging, so the mid-run edit rule was never at risk.

READ-ONLY RESCORE (zero GPU, banked gate4 outputs): clauses-m3c-gate4-s3b-rescore.txt md5 8596be873c07720ec9702d5a9219bc5b, 86 lines, STILL 4 FAILING. wave-C6 now reads census-structured-refusals 32 (28+4) and still FAILs: the ratified excuse branch requires bench errs > 0, and the rig bench STREAMING path receives an admit refusal as a SHORT COMPLETION, not an error, so its errs counter never sees the 32 census refusals. s3b fixes the evidence SOURCE, not the counter that gates the excuse. Clearing C6 needs a second named change to the excuse PREDICATE (e.g. excuse a fill shortfall when census refusals >= number of short streams) - a BAR change, not an evidence-source fix; worker correctly declined to write it unruled. s3b cannot reach wave-C8 (no WAVE line - that is the wedge, ruled at 360). 4C near-misses unaffected by s3b.

BOARDED TO ARCHITECT: the C6 predicate question, with the sequencing observation that the 360 BCO fix may itself change how refusals surface on the re-run (post-fix, admission evaluates the real BGEN and emits its single matched reply, so the bench may see structured errors and errs > 0, letting the ratified s3b excuse fire as-designed). Recommendation: re-run gate4a on the rebuilt binary FIRST (already in the 360 sequence as g349r2-auto-scale); only if C6 still shows fill < 1.0 with errs == 0 and census refusals > 0 does the predicate bar change bind. Deeper bar framing: fill 1.00 at C6/C8 vs designed VRAM-floor refusals under the 16-slot auto posture on a 12 GB card may be a genuine design tension - the pre-registered bar predates seeing the auto posture refuse 28 vram-floor requests at C6. counter 319.

<!-- entry:end -->

---

<!-- entry:start id=entry-360 label=§360 -->
<a id="entry-360"></a>
## 360. 349 RULING: wedge = BCO stdout-protocol desync (336-A shrink hypothesis SUPERSEDED); fix ordered; re-gate sequence set

ARCHITECT CORRECTION ADOPTED: the 359 static shrink/grow-oscillation hypothesis (mine, marked unconfirmed) is DISPROVED by raw logs - the engine sat idle waiting for stdin 26 min at 0 pct / 210 MHz and exited clean (census printed, leaks 0); an oscillation would spin GPU/CPU. REAL CAUSE, coordination-verified on ms01: BCO/BGEN stdout-protocol desync. hydragen_v2_serve.cpp:1568-1594 - the 348 admission gates (sla_trip, vram_trip) print ERR OVERLOADED to stdout and ++refused on ANY request line including rq.co==true (BCO), which server.py sends fire-and-forget expecting ZERO stdout reply (server.py:2526-2528: _coalesce staging immediately before the BGEN send). The unsolicited ERR shifts server.py _control() reply stream by 1: server.py mistakes BCO's ERR for BGEN's refusal, releases slot_A while the engine decodes slot_A, two requests collide on one slot (verified: boot:1124 done: 1023 tokens in 62 s on a max 512 request), and 6 server.py threads deadlock forever on sq[slot]/self.ctl (boot:1128-1134). boot:796-797 shows the coalesce waiting-prompt line immediately followed by the OVERLOADED vram floor tier=4647 min=4735 refusal for a BCO.

ORDERED FIX (hydragen_v2_serve.cpp + hydragen_v2_core_test.cpp, authorized files): (1) PROTOCOL INVARIANT - rq.co==true (BCO) MUST NEVER emit ERR or BADM on stdout nor increment refused/refused_sla/refused_vram; in handle_line (:1523-1635), when rq.co is true and any refusal triggers (slot out-of-range/busy, sla_trip, vram_trip, prompt > context), silently skip staging (return true, zero stdout); the waiting follower's real BGEN later evaluates the admission gate normally and emits its single matched reply. (2) run_coalesce_wave / co_chunk: emit std::printf ERR OVERLOADED only if at least one slot in pend is non-co_hold (a live BGEN waiting on _control()); all-co_hold pend drops silently. (3) Add [m3_batch_auto_guard] check verifying BCO-never-emits-stdout-refusal. (4) DO NOT clamp 336-A ensure_vram_headroom - innocent; clamping would starve card-free headroom below 512 MiB.

RULING 2 APPROVED: re-measure 4C on the rebuilt binary as g349r2-coal under R1 (~5 min, inside the banked 2.8 pct variance band). RULING 3 APPROVED: arm the ratified s3b census clone (refused_vram + refused_bulk from v2 serve admit: census, md5 chain disclosed) for ALL Gate 4 arms; per-arm bench runner timeout APPROVED (e.g. 900 s, md5 disclosed); operator SIGTERM of wedged pid 18836 RATIFIED.

RE-GATE SEQUENCE UNDER R1 (single-binary cleanliness): rebuild on the serve.cpp BCO fix -> Gate 1 C++ (updated [m3_batch_auto_guard] + [m3_admit_graph8]) + py_compile/test_batch_auto_349 -> Gate 2 (8/8 parity) -> Gate 3 (g349r3-p3-calib / g349r3-p3-q429 under s3b, ~7 min single-binary proof) -> Gate 4 (g349r2-coal, g349r2-auto-scale, g349-auto-flood under s3b). Pre-authorized --no-ff merge into hydragen-v2, branch prune, ms01 ff-sync, ledger closure fire automatically on FULL PASS, carrying the BCO desync fix + S3 #606 disclosure + R1 quiesce disclosure + server.py ignore_eos fix verbatim. Banked before arming per law. counter 318.

<!-- entry:end -->

---

<!-- entry:start id=entry-359 label=§359 -->
<a id="entry-359"></a>
## 359. 349 Gate 4 HARD STOP: C=8 wedge under --batch auto (guard shrinks below auto floor), 4C near-misses, C6 census technicality; rulings boarded

GATE 4 LIVE 22:59:09Z -> HARD STOP 23:41:44Z (DONE-M3C-GATE4-FAIL gate4-board1). clauses-m3c-board1.txt f533740cc766ccd4f50c55b1eae49e7e, 86 clause lines, 4 failing. No power-off, breaker clean, four scored binaries byte-identical throughout, both server.py c68d2c5c. 4B g349-auto-flood NEVER armed (slug unspent, S3 carve-out untested at 16-slot auto posture). g349-coal and g349-auto-scale SPENT. Packet 5j/5k at 4aa42408.

FAIL A - WAVE-C8 ENGINE WEDGE (defect in the feature 349 adds): no WAVE line; engine wrote nothing 26 min 47 s with two requests in flight at 0.0 tok/s (reading the prompt 18,492 / 20,825 tokens, 1653/1640 s so far), GPU 11393 MiB at 0 pct 34.24 W SM 210 MHz idle, conc_max never reached 8. Host not the limit (engine RSS 45,192,948 kB ~45.2 GB, MemAvailable 15,958,108 kB ~16 GB, iq_embed_rows OOM 0). COORDINATION VERIFIED: 45 vram-guard lines, tier path 6316 -> 6254/6206/5914/5526 and 4596 -> 4572 with 16 §336-B2 grow-back interleaves (4572 -> 6314, refilled 933); boot banner batch=auto slots=16 auto_admit_min_tier_mib=4735 while the guard shrank to 4572 MiB - SHRINK GOES BELOW THE AUTO ADMISSION FLOOR. ROOT-CAUSE CANDIDATE (static, unconfirmed): CompositionHook::ensure_vram_headroom (hydragen_v2_serve.cpp:665, authorized 349 file) shrinks without respecting the auto floor; shrink/grow-back oscillation invalidates residency under 16-slot auto concurrency. Snapshot wedge-g349-auto-scale.txt 436ffc0aa89cb9f95c1ca3a2b31684b2 (tele=54 guard=44 growback=16). Worker SIGTERM'd wedged bench pid 18836 at 23:40:59Z (no runner timeout exists) - coordination calls this correct operator action. Worker ordering defect disclosed: duplicate DONE-M3C-BOARD1-FAIL appended 23:42:14Z after driver already read board1's own token - harmless, nothing scored on it.

FAIL B - 4C g349-coal near-misses: PRIME prefill_tps 2020.0 PASS, coalesce_passes 3, live_slots_min 3290, canary 5/5, fills 1.00/1.00, verify MISMATCH 0/247, all censuses 0, OOM/leaks/restarts 0; but C4-wall 117.2 s vs bar 116.0 and C4-fleet 69.9 vs bar 70.5 (dec 74.1 vs 72.0 PASS). 348 reference read 114.4/71.6/76.1. Not called variance by worker; coordination recommends one re-measure with fresh slug before any bar question.

FAIL C - wave-C6: fill 0.90 errs 0 wall 100.3 s; census requests 54 refused 44, admit refused_vram 28 + refused_bulk 4 (coordination-verified). Clause FAILs on the ratified log-absence technicality exactly as pre-disclosed; s3b census clone is the ratified close.

PASS SIDE (recorded so the eventual scoreboard is complete): 4A engagement proven - boot banner batch=auto -> slots=16 auto_admit_min_tier_mib=4735 (boot_tier 6314), geometry batch_slots=16 expert_slots=3792 expert_cache_mib=6314 tier_mib=6394, auto-floor 4735 over the 4352 bar; C1/C2/C4 fill 1.00 errs 0. 4C PASSes everything else listed above.

THREE RULINGS BOARDED TO ARCHITECT: (1) wedge: fix-in-349 floor-clamp candidate (numbered postures byte-identical; C++ change forces Gate 1 C++ + graph8 + Gate 2 re-score per re-gate law) vs bank --batch auto as known-limited (coordination advises against); (2) 4C near-miss: re-measure once with g349r2-coal before bar question; (3) C6: land ratified s3b census clone before gate4a re-run, which must follow the wedge fix so C8 cannot wedge again. Also asked whether a bench timeout should be added as a harness change. Worker frozen. counter 317.

<!-- entry:end -->

---

<!-- entry:start id=entry-358 label=§358 -->
<a id="entry-358"></a>
## 358. 349 Architect ratifies census-based gate4a errs-excuse clone fix and S3 v2 lineage; landing plan under the live run

RATIFIED (Architect): apply the 1-line clone-scorer fix so gate4a wave-C6/C8 read structured refusals from the authoritative v2 serve admit: census (refused_vram + refused_bulk) instead of grepping ERR OVERLOADED in the engine log (that text goes to stdout/server.py, never engine stderr). Not a bar move: every non-200 error must still be accounted for by structured refusals, with 0 OOM, 0 restarts, 0 HTTP 400, 0 leaks; S3 stays strictly scoped to closed-loop flood arms only. S3 v2 lineage ratified (clone e0ca3742 / rescore 360dfa16, 0 failing). Pre-authorized merge sequence stands verbatim on Gate 4 FULL PASS.

LANDING PLAN (coordination, safety under the LIVE Gate 4 chain started 22:59:09Z): the census fix lands as a NEW clone m3c_clauses_s3b.py built from e0ca3742, one hunk (gate4a wave-C6/C8 errs-excuse via census), own md5 chain disclosed and banked on dev before any use; banked originals (be5ed239, e0ca3742) untouched. Board scorer paths are NOT swapped while the chain runs (bash reads scripts incrementally; mid-run edits are forbidden). If the live run passes gate4a wave clauses as-written (errs 0), s3b stays a banked harness improvement for future campaigns. If a wave clause FAILs on the log-absence technicality with census carrying the refusals, the chain hard-stops, s3b is banked and armed into the board paths, and the affected gate4a arm re-runs with fresh slugs under R1.

counter 316.

<!-- entry:end -->

---

<!-- entry:start id=entry-357 label=§357 -->
<a id="entry-357"></a>
## 357. 349 S3 clone v2 supersedes 356 md5s (tele cross-check implemented); gate4a C6/C8 scope clarified, defect boarded

WORKER SELF-CORRECTION (disclosed, adopted): clone v2 m3c_clauses_s3.py md5 e0ca37424b349f2bcc2b2ab34f3f8a09 (from armed be5ed239, 251 -> 338 lines, still exactly four hunks; only removed lines are the two strict fill emits). The tele cross-check is now IMPLEMENTED not merely described: a short HTTP 200 with completion_tokens N and prompt_tokens P is excused only when ALL FOUR hold - .boot guard line present; its done: N tokens (length, cancel=False) line within the next 3 boot lines with N under max_tokens; paired-N multiset exactly equals the short-row multiset (1-to-1, no unused guard, no unexcused short row); engine log carries prompt P produced N+2 finish cancel for that same request. Keying written into the clone header. Rescore v2 clauses-m3c-board2-s3.txt md5 360dfa16922aec026364fec55c5de168, 52 clause lines, 0 failing, RC=0; calib fill line reads PASS with tele matched per short row [True]. SUPERSEDED: 4cc766a5 (clone v1) and 604728d0 (rescore v1) from 356 - both verified replaced on disk by coordination md5sum. Gate 3 closure under S3 stands on v2.

SCOPE CLARIFICATION (worker, correct): the S3 fill carve-out reaches ONLY the three closed-loop synthetic random-word flood arms named in the fe3260b7 letter (g349r2-p3-calib, g349r2-p3-q429, g349-auto-flood). The gate4a wave-C6/C8 clauses are rig-bench wave clauses reading fill/errs from the bench .out and stay byte-identical in the clone. My 356-adjacent sentence conflating them is corrected here.

SEPARATE SCORER DEFECT (boarded to Architect, not applied): gate4a wave-C6/C8 excuses errs by counting ERR OVERLOADED in the engine log, and that text never reaches the engine log (grep -c OVERLOADED = 0 in both r2 arm logs). Proposed one-line defect fix, clone with own md5 chain, census-based: count refusals from refused_bulk + refused_vram instead of the log grep; not a bar move - the clause still requires every err to be a structured refusal, it reads the authoritative census instead of a location where the text provably never appears (same class as the ratified O/ vs O/logs/ path fix). Decision: Gate 4 launched as armed with the clause byte-identical; if C6/C8 shows errs > 0 with fill under 1.00 the clause FAILs on the technicality, worker hard-stops and boards with census numbers; if the Architect ratifies the census fix first it lands as a separate clone before the affected arm re-runs.

GATE 4 LIVE: m3c_gate4_r1.sh started 22:59:09Z under R1 (pre-gate4 quiesce clear procs=0 gpu_used=9MiB gpu_util=0pct host_avail_kb=61971384 settling 20s), ramwatch already running pid 4071, boot id unchanged, slugs g349-coal / g349-auto-scale / g349-auto-flood. counter 315.

<!-- entry:end -->

---

<!-- entry:start id=entry-356 label=§356 -->
<a id="entry-356"></a>
## 356. 349 S3 clone rescore closes Gate 3; Gate 4 harness armed; md5 chain banked; ARM GO

S3 EXECUTED (zero GPU): flood 1-field edit m3c_flood.py e449fdb47cd5782b7a4a631a9da78011 -> 6edc8fa63be5967aa5a923cb09f5874e (choices[0].finish_reason on HTTP 200 only, finish_reason_unparsed fallback, no clause reads it). S3 clone scorer m3c_clauses_s3.py built from armed be5ed239, md5 4cc766a593b695f395c769600d09812d, 251 -> 321 lines, exactly four hunks (header lineage, one helper block, gate3 fill emit, gate4b fill emit); strict expression s["fill_200"] == 1.0 appears ZERO times in the clone (verified by coordination grep); every other clause line byte-identical. Carve-out implementation (adopted from worker log-artifact facts, written into the file for audit): the #606 guard line lives ONLY in the .boot log (arm_paths fourth element); boot log has no request id so the 1-to-1 match is positional-plus-arithmetic - guard line adjacent to its done: N tokens (length, cancel=False) line within 3 boot lines, multiset of paired N equals multiset of short completion_tokens exactly, unpaired guard excuses nothing, boot warmup done: 1 tokens never pairs; every non-#606 200 still exact at max_tokens. finish_reason records length on a guard cut so it is diagnosis-only, never the discriminator.

RESCORE OUTPUT: /var/tmp/m3c-logs/clauses-m3c-board2-s3.txt md5 604728d035aa2c49a749c4ef786dfb03, 52 clause lines, 0 FAILING, RC=0. gate3-calib fill-200 PASS via carve-out (5 of 6 exact at 512; short [346]; guard lines 1 paired 1-to-1 as [346]; unpaired 0); gate3-q429 fill-200 PASS 6 of 6 exact. Banked originals untouched (m3c_clauses.py still be5ed239, prior clause outputs unchanged). GATE 3 CLOSED under S3.

HARNESS PATH EDITS (disclosed, posture/slug/threshold/clause text untouched): m3c_board1.sh cca60a2d -> 4814ddc1b812033713b4231adc34da48 (line 210 only) and m3c_board3.sh ca5932e7 -> 2dcb3650f55bb49800c83906bae925d0 (line 157 only) - both boards re-score banked board2 artifacts internally and would hard-stop Gate 4 on the clause S3 already closed, so their scorer path now points at the clone. Gate 4 driver m3c_gate4_r1.sh md5 b6c0879ca7529531adc056a42d56cea5 = m3c_chain_r1.sh lines 59-75 verbatim, R1 quiesce at pre-gate4/pre-board3/every arm(), ramwatch ensured, boot-id breaker unchanged, QUIESCE_SETTLE_S=20.

PROCESS NOTE: worker announced launching Gate 4 on receipt of the ruling GO, before coordination bank of the S3 chain; coordination probe found NO live runner, NO lock, GPU idle, so bank-then-arm was restored without lost work: all md5s above verified by coordination hands on ms01, this section banked, then explicit ARM GO issued. Deviation recorded, no GPU spend occurred before the bank.

PRE-REGISTERED WATCH (worker pre-emptive disclosure, no action): gate4a wave-C6/C8 clause falls back to counting ERR OVERLOADED in the engine log when errs > 0, and that text never reaches the engine log (grep -c OVERLOADED = 0 in both r2 arm logs; refusals observable only in HTTP body, finish error tele, census refused_bulk). If C6/C8 shows errs > 0 with fill under 1.00 the clause FAILs on the log-absence technicality despite the census carrying the refusals; worker will hard-stop and board with census numbers, no unilateral clause change. Ruling owed only if it binds.

Pre-arm state verified by coordination: boot id aad5bb3d unchanged, no lock, zero engines, GPU 9 MiB 0 pct, four scored binaries byte-identical (53e6280e/d2d499b0/97f8e669/8c3f4b5c), server.py c68d2c5c both trees. ARM GO for Gate 4 with g349-coal, g349-auto-scale, g349-auto-flood issued. counter 314.

<!-- entry:end -->

---

<!-- entry:start id=entry-355 label=§355 -->
<a id="entry-355"></a>
## 355. 349 Gate 3 re-run banked: ignore_eos fix proven; #606 repeat-guard FAIL; S3 named-change ruling (verbatim)

GATE 3 RE-RUN (g349r2-p3-calib/q429, 22:15:37-22:22:55Z under R1, both arm gates clean, boot id unchanged, zero power-offs): the 353 ignore_eos fix is PROVEN - run-1 defect shape (503-of-512 with produced 505 finish cancel) gone from both arms; q429 fill_200 1.0 with 6/6 at exactly 512 (coordination counted done: 512 lines). ONE binding FAIL: gate3-calib fill_200 0.8333 - admitted request prompt 19474 HTTP 200 with 346/512, boot log names the shipped #606 repetition guard verbatim (repeated one token <|im_start|> 64 times in a row: ended as length, repeat_stop_tokens in strata-model.json, #606), then done: 346 tokens (length, cancel=False); engine tele produced 348 finish cancel (wrapper close). Not capacity (336-A lines identical to run 1, cleared path), not the 349 refusal path (all 42 refusals produced 0 finish error). Rarity: 1/6 calib, 0/6 q429, 0 in run-1 g349-p3 arms, 0 in 348 r6 arms - payload-conditional degeneration. Clause table 52 lines 1 failing; all capacity/structure clauses PASS both arms (0 OOM, starts 1, 0 leaks/400/NaN/IMA, 42 structured 503 Retry-After 1 overloaded, 24 429 admission_full, census refused_bulk 42 refused_sla 0 refused_vram 0, walls 117.2/126.6 s). Packet 5i at a3c1768f, bank-hash record fe75fca9.

S3 RULING (Architect, msg card): Option (b) APPROVED - named-change clone scorer S3, zero-GPU rescore of banked g349r2-p3-* outputs, extending verbatim to Gate 4 g349-auto-flood; Option (c) repeat_stop_tokens=0 REJECTED (shipped #606 guard stays active in measuring arms); Option (a) not taken. VERBATIM S3 CLAUSE TEXT: (1) On closed-loop synthetic random-word flood arms (g349r2-p3-calib, g349r2-p3-q429, and Gate 4 g349-auto-flood), an HTTP 200 response with completion_tokens < max_tokens satisfies the fill_200 clause IF AND ONLY IF the arm's .log.boot carries a shipped #606 repetition-guard termination line (repeat_stop_tokens in strata-model.json, #606) matched 1-to-1 to that request's exact done: N tokens (length, cancel=False) line; every non-#606 HTTP 200 must still satisfy completion_tokens == max_tokens (100 pct exact). (2) Every capacity, integrity, OOM (0), restart (starts == 1), leak (0), HTTP 400 (0), 503/429 mapping, and refused_bulk/refused_vram census clause stays 100 pct strict and unmoved. Banked originals stay untouched with full md5 chain disclosed (S1/S2 clone precedent).

EXECUTION ORDER: (1) 1-field m3c_flood.py edit APPROVED before Gate 4 - parse choices[0].finish_reason from non-streaming HTTP 200 responses, md5 disclosed; (2) zero-GPU S3 clone rescore of banked g349r2-p3-calib/q429; (3) on S3 FULL PASS close Gate 3 and proceed immediately to Gate 4 under R1 (g349-auto-scale, g349-auto-flood, g349-coal); (4) on Gate 4 FULL PASS execute pre-authorized --no-ff merge into hydragen-v2, prune branch local+origin, ff-sync ms01 ~/hydragen-sync180, close ledger carrying S3 #606 disclosure + R1 quiesce disclosure + server.py ignore_eos fix verbatim, release worker, report M3-3 scoreboard for M3 certification. Coordination bank-then-arm confirmation precedes the merge. counter 313.

<!-- entry:end -->

---

<!-- entry:start id=entry-354 label=§354 -->
<a id="entry-354"></a>
## 354. 349 ignore_eos fix landed and banked: Gate 3 re-arm GO (g349r2 slugs)

Fix commit 62b520c9 on feat/m3-batch-auto-bulk-guard-349 (engine/serve/server.py only, 20+/3-): helper ignore_eos_on(sampling) at :1045 with the exact truthiness of the 348 forward, read once per request in generate_batched and Service._run; three gated sites - stop_ids break (was :6603, now :6620), EOS return (was :2426, now :2440), solo-requeue (was :2624, now :2638). Absent/False/0 keeps shipped shape byte-identical. Disclosed scope limit: EOS_IDS at :2672 (slot-phase requeue bookkeeping) untouched per ruling naming three sites. server.py md5 e520d44bb86087d0d8f1648f67e4fc23 -> c68d2c5c553e97bd5fb53c5dad88606e (tree + rig clone both verified by coordination md5sum).

Tests: test_batch_auto_349.py 7e93cc06ecc287ea96ac6216aa49c48e -> b3d7e716509dfab311bcb65b4cca39c7, 9 -> 14 units, both directions proven against a mock engine decoding past the end-of-turn id (ignore_eos True/1 runs to max_tokens finish length fill 1.0; absent/False/0 terminates finish stop at the stop id as shipped) plus helper truthiness table; ms01 live venv AUTO503TEST-RC=0 OK (testauto349-r2.log). Zero GPU spent on fix+tests.

GATES STAND, verified by coordination md5sum on the scored binaries: cand serve 53e6280e03c011b65c5f9a08b4fcd4b2 + cand core_test d2d499b06d5f9a2dd436d3b656111d2c (build-g349), ctl serve 97f8e66980b29d2ce0a01042702bc49e + ctl core_test 8c3f4b5c666070b8d499429d60373af5 (build-m3cctl) - all four byte-unchanged, so Gate 1 C++ (16:23:38Z) and Gate 2 (8/8, 21:10-21:28 run) stand without re-run; Gate 1 server.py parts re-run per ruling 353 point 3.

HARNESS ARMED (ratified path fix then slug-only, coordination-verified md5sums): m3c_clauses.py b857dae3 -> 6d22ec43 (O/logs/ path fix) -> be5ed23956a1342b49e773d890444e6a (slug-only one line :94, bars untouched); m3c_board2.sh 998d0f28 -> fefa0f938d6822059dd5298507d51021 (slug-only 5 lines, posture args byte-unchanged: BATCH8, TIER_MIB=6394, SERVER_EXTRA=--max-queue 0, PREFIX_CACHE_TOKENS=0 q429). Fresh slugs g349r2-p3-calib / g349r2-p3-q429. R1 set unchanged (quiesce e24bf31b, chain_r1 e96ede49, gate1 68dfa128, parity2 58e76e3f, board1 cca60a2d, board3 ca5932e7). Packet 5h at 49b7f027. RESUME GO: Gate 3 board2 only under R1; on PASS proceed to Gate 4 (g349-auto-scale, g349-auto-flood, g349-coal); 1-strike breaker live. counter 312.

<!-- entry:end -->

---

<!-- entry:start id=entry-353 label=§353 -->
<a id="entry-353"></a>
## 353. 349 Gate 3 hard stop: R1 clean, Gate 2 PASS, P3 class dead; short-fill diagnosed as server.py ignore_eos gap; fix ruling

ARMED RUN 21:10:11Z-21:28:28Z under R1: ten quiesce gates crossed (pre-gate2, 8 parity legs, pre-gate3, 2 board2 arms), zero power-offs, boot id unchanged (aad5bb3d), breaker never tripped - R1 vindicated at the exact boundaries that killed two prior chains. GATE 2 PASS 8/8 (byte-identity 8c14097c.../5994c3dc..., refused 0 all legs, refused_bulk 0 on 4 candidate legs, comparator legs SKIP field per pre-arm). GATE 3 board2 DONE-M3C-BOARD2-FAIL on ONE binding clause: gate3-calib fill_200 0.8333 (5/6). Everything else PASS both arms: 0 iq_embed_rows OOM, starts 1, 0 leaks/400/5xx-other/conn-errors, 42 structured 503 (Retry-After 1, overloaded) with census refused_bulk 42 both arms, 24 structured 429 admission_full on q429. The P3 acceptance goal - kill the ungated closed-loop-flood OOM class - ACHIEVED (r7 reference: 0x200 with 6 engine deaths).

DIAGNOSIS CORRECTED (Architect, verified by coordination at code level): the short-fill is NOT the 336-A tier-shrink path (my board and the worker's log-narrowing were wrong on mechanism - the guard shrink at log L2762 ran at end-of-prefill before token 1, after which the decode ran clean 503 tok at 55.3/s 91 pct hit; .boot:158 done: 503 tokens (stop, cancel=False)). Root cause: server.py:6603 `if t in self.stop_ids: finish=stop; break` plus EOS_IDS checks at :2426/:2624 - 60c97a99 forwarded ignore_eos=1 to the C++ engine (which decoded to 505) but server.py's Python token loop still terminated on the stop token at 503, set finish=stop, gen.close() -> engine tele produced 505 finish cancel. A 3-line §348 forwarding-gap bug, not a capacity-edge defect.

RULING (ordered, engine/serve/server.py ONLY - authorized file, zero C++ edits): (1) gate the stop_ids break at :6603 and the two EOS_IDS checks at :2426/:2624 on not ignore_eos (sampling.get), leaving absent/false ignore_eos 100 pct byte-identical; (2) extend test_batch_auto_349.py: ignore_eos=True mid-stream stop token does NOT terminate (fill to max_tokens), absent/false still terminates finish=stop; (3) re-run py_compile + test_batch_auto_349.py; C++ binaries untouched (cand 53e6280e/d2d499b0, ctl 97f8e669/8c3f4b5c) so Gate 1 C++ and Gate 2 STAND without re-run; (4) re-run Gate 3 under R1 with fresh slugs g349r2-p3-calib / g349r2-p3-q429, strict clauses untouched, zero bar moves; on PASS proceed immediately to Gate 4 (g349-auto-scale, g349-auto-flood, g349-coal) under R1; pre-authorized --no-ff merge fires on FULL PASS.

RATIFIED DISCLOSURES: (i) refused_bulk census scoring on Gate 3 (OVERLOADED text never reaches engine logs; refusal observable via HTTP body + finish-error tele + census field); (ii) m3c_clauses.py O/logs/ path fix b857dae3 -> 6d22ec43 (phantom gate2 parity-json FAILs; zero-GPU rescore 52 lines 1 failing = gate3-calib fill-200 only). Gate scoreboard packets 0b5b64ec, ad4b77e2. counter 311.

<!-- entry:end -->

---

<!-- entry:start id=entry-352 label=§352 -->
<a id="entry-352"></a>
## 352. 349 R1 md5 correction (worker self-disclosed, supersedes the chain-driver md5 in 351)

m3c_chain_r1.sh staged FINAL md5 is e96ede49ab2b88fca75424c6f8417420, not 777df65f8c16bb279116b2dda5db91cf banked in 351; progression for the record: 4327f262315182ee5e3f702711245730 (prepared draft, proposed thresholds) -> 777df65f8c16bb279116b2dda5db91cf (spec-aligned) -> e96ede49ab2b88fca75424c6f8417420 (final, settle-20 export). All other 351 md5s unchanged and confirmed: quiesce e24bf31b, gate1 68dfa128, parity2 58e76e3f, board1 cca60a2d, board2 998d0f28, board3 ca5932e7, crashcap 3eb07241. Alignment verified point by point: used<=512 MiB AND util<=5 pct (GPU_FREE_MIN_MIB draft gone), MemAvailable >= 41943040 kB exact, per-leg quiesce in parity2 leg loop with leg-loop break on gate failure, QUIESCE_SETTLE_S=20 exported by chain, ramwatch auto-ensure, boot-id breaker RC=3. Live armed harness re-checked byte-unchanged pre-arm. Packet 5f at 169eacbc. ARM GO re-issued against this final chain. counter 310.

<!-- entry:end -->

---

[Jump to latest (§591)](page-01.md#entry-591) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-10.md) · **Page 11 of 12** · [Next ›](page-12.md) · [Last »](page-12.md)
