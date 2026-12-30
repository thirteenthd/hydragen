# HydraGen Change Log — Oldest First (Chronological) (Page 9 of 13)

> Entries on this page: **25** (`§498 → §522`)

[Jump to latest (§599)](../newest/page-01.md#entry-599) · [Switch to Newest first](../newest/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-08.md) · **Page 9 of 13** · [Next ›](page-10.md) · [Last »](page-13.md)

---

<!-- entry:start id=entry-498 label=§498 -->
<a id="entry-498"></a>
## §498 — ARCHITECT HOLDS v0.1.1 MERGE

real silent KV-corruption bug in Fix 4 caught in line-by-line review; surgical 2-file fix + regression test + minimal re-gate ordered; board otherwise ACCEPTED; Card 5 DROPPED

Bug (coord premise-verified verbatim at 581bdeec): alloc_page pass 1 (paged_kv.cpp:247-248) reuses slot_state==3 via ensure_group_backed (remaps+ZEROS the whole group) bumping ++slot_gen_[id] for the ALLOCATED slot only; evict_cached (:326) flips 2->3 with NO ++slot_gen_. Chain: convs A,B sealed in E.radix gen=1 same group G, released, pressure reclaim prunes BEFORE evict_cached (all 5 call sites hydragen_v2_serve.cpp:887/1613/1952/2252/2440) so radix keeps {id,gen:1}; evict unmaps G, slots->3 gen unchanged; Fix 4 pass 1 remaps G zeroing all bytes; sibling slot 1 now is_mapped()==TRUE with slot_gen(1)==1 -> A.attach_prefix pool.claim(1) silently adopts ALL-ZERO KV as valid prefix hit. Secondary: siblings left at state 3 while group_mapped==1 misreport census slots_cached_mapped/unmapped and later evict_cached under-counts (only checks state==2). FIX (both files already in §365 authorized set): (1) evict_cached bumps ++slot_gen_[id] on 2->3; (2) alloc_page pass 1 after ensure_group_backed when want_state==3 promotes sibling state-3 slots to state 2 (no free_cached_ change - both counted), then allocate id as today; (3) regression test in test_m9s_paged_kv_reuse: alloc slots 0+1 same group, seal slot 1 in radix, release both, evict_cached WITHOUT radix.prune, alloc_page(0); assert slot_gen(1) bumped, attach_prefix pages_hit==0, siblings report cached_mapped not unmapped, leaks==0. MINIMAL RE-GATE (no full board re-burn): fix commit on lane above 581bdeec, Windows W1-Rel zero-warning + ms01 tests-ON rebuild, bank new md5, then ONLY G1 (--unit incl new test) + G2 (explicit-OFF full-64-hex parity) + ~3-4 min live smoke G3.1 (engine=0.1.1 + chunk 7168 + 4k C1 TTFT<=2500) + G3.2 68k single-leg; report addendum with new md5 + PASS lines; Architect GO then merge/tag/ff-sync/prune/M7-rebase. ACCEPTED: Fix 1-3, version bump, all G1-G4 board evidence, G3.3 60s-window variation, ms01 relay-push, v0a-v3 obsolete control. CARD 5 (exp/prefix-332-trim-unit) DROPPED as moot (G3.4 0.0 pct refusals, 0 latches) unless G3.3/G3.4 serve logs show nonzero pressure_flushes - confirm in addendum. Counter 347.

<!-- entry:end -->

---

<!-- entry:start id=entry-499 label=§499 -->
<a id="entry-499"></a>
## §499 — §498 FIX LANDED (4f87526e) + G1 PASS, but G2 PARITY FAILS on the fix build; coord PROVENANCE finding refutes the worker's corrupted-bank theory; Architect ruling requested; smoke unrun

Fix worker ctx_57f2f750c181 landed the §498 surgical fix (4f87526e: evict_cached ++slot_gen_ on 2->3; alloc_page pass-1 sibling promotion 3->2 post-ensure_group_backed, free_cached_ untouched; regression test in test_m9s_paged_kv_reuse asserting gen bump + pages_hit==0 + census + leaks==0) - implementation coord-verified byte-faithful to the Architect spec; W1-Rel zero new warnings; ms01 rebuild md5s f9fc81560afe7aa9523dd5e92fc89cf8 serve / 650882777ad71b5148644e444f94df1a core_test banked in MD5S.txt (was b983e664/6db39877). G1 PASS (g1-unit-498.log rc 0, 0 FAIL, new test included). G2 HARD STOP: new binary reproduces ITSELF (r1==r2 all 4 legs, n_T 128, 0 errors/NaN, posture PASS) but NOT the banks: pinned 6e8412523ab9839d52b20abef82507733d387ec4f026a7fda3fca0ac5e61c1de / unset 31fe9f295726bce8e51af47fa042f45b5c59957323fa3d381bce7d1dc90ab559 vs banks 8c14097c/5994c3dc; token diff prompt 1 exact, prompts 2-4 from index 33, 63/128 lines. Worker theory 'banks encode the stale-gen corruption' REFUTED BY COORD: banks established §336-B1 flip f5554ec8 (2026-12-08, 'env-unset == 36dfb22a-at-arm-3 8c14097c pinned / 5994c3dc unset') - v0.1.0-lineage family predating Fix 4; every merged tip since reproduced them INCLUDING b983e664 (fix-4 ON) per §480. Therefore the §498 fix moves G2 output on a path where pre-fix behavior was v0.1.0-clean; re-banking would mask the regression class G2 exists to catch. Post-fix census (evidence-g2-498-fail/l_pin-r1.err): prefix cache hits 0 saves 12 evicts 0 pressure_flushes 0; pre-fix g365-parity.out (older script) emits no prefix line so pre-fix hits unrecorded. Both hunks conditional on evict_cached/state-3; pinned leg has state_io OFF, so evict_cached ran in G2 (conv-cache churn, kv_slots_held 6156) and the gen bump moved the stream; exact mechanism (what adoption the bump invalidated vs promotion-hunk allocation-order change) unresolved - ruled by Architect (ask: investigate via 581bdeec rebuild + current-script parity ~15 min, vs re-bank; coord recommends investigate). Disclosed: robust driver re-banked constants-only (.pre498 backup; a62a628e superseded); pressure_flushes 0 across g33/g34/g2 legs CONFIRMS Card 5 stays dropped. Lane tip 76aa4757 (addendum with G1 PASS + G2 FAIL packet). Worker HOLD, no smoke, no merge. Counter 348.

<!-- entry:end -->

---

<!-- entry:start id=entry-500 label=§500 -->
<a id="entry-500"></a>
## §500 — G2 FAIL ROOT-CAUSED BY ARCHITECT + COORD-VERIFIED

HARNESS CONFIG DRIFT, not the §498 fix; banks stand; conditional merge GO pre-authorized; execution handed to bot:Tester

Architect root cause (msg_ca87233d0ce8), coord-verified verbatim on ms01: the §498 fix NEVER EXECUTED in G2 (x_pin-r1.err vram pool line: gives 128 = 4 prompts x 32 StreamState chunks, releases 0, evict_cached 0 calls, pass-1 want_state==3 0 calls). What changed between §480 G2 PASS (17:41-17:49Z) and §498 G2 FAIL (22:15Z) is /var/tmp/opt365/g365_parity.py:29 re-pointed at 17:53:34.5Z (mtime verified) from certified ARMJSON /var/tmp/opt328/strata-iq3xxs-m25-0213-ctx131k-lan-s180-v2-331f-fix.json (lineage g353_parity.py:14 + g357b_parity.py:29; --residency-epoch 32 --residency-swaps 400; §480 leg hit 163109 89.42 pct swaps 13875) to /var/tmp/opt365/strata-iq3xxs-m25-0213-ctx131k-lan-s180-g365-board.json (--residency-epoch 8 --residency-swaps 2048; fail-leg log verbatim 'L4 epoch swap every 8 windows' + 'swaps_per_epoch 2048'; hit 163827 89.82 pct swaps 14038) - different expert-residency churn after prompt 1 window 32 -> prompts 2-4 diverge deterministically from token index 33. g365_parity.py md5 at drift 711134cb2837ce1fc028cbe16e112222. RULING: DO NOT re-bank (8c14097c/5994c3dc stand); restore ARMJSON to opt328; re-run G2 on ALREADY-BUILT f9fc8156 (zero rebuild); smoke G3.1 + G3.2-68k on f9fc8156; Card 5 DROPPED banked (pressure_flushes 0 across g33/g34/g2 legs). CONDITIONAL PRE-AUTHORIZED GO (no extra review round-trip) iff strict zero-fail: (a) no engine/build edits beyond 4f87526e (W1-Rel zero-new verified by fix worker: 13 pre-existing hydragen-TU warnings before/after), (b) G2 on f9fc8156 with restored opt328 ARMJSON matches BOTH banks FULL 64 hex + r1==r2 all 4 arms, (c) G3.1+68k smoke PASS, (d) final addendum docs-only on the lane - THEN Coordination executes immediately: --no-ff merge into main -> annotated tag v0.1.1 -> ms01 ff-sync -> bundle+prune feat/v020-stability-m9s-365 -> rebase feat/m7-decode-v020-362 (4e00dafc) onto the merge commit, and M7-Cert pre-registration arm table to Architect before arming. Any clause fail = hard stop back to Architect. Execution handed to bot:Tester (§494 breaker stands for live ms01 runs). HARNESS LAW BANKED: parity harness ARMJSON is part of the certified measurement identity - any re-point is a harness mutation requiring before/after md5 + lineage check; the 17:53Z re-point was made by a board session for arm configs and silently changed the G2 measurement identity. Counter 349.

<!-- entry:end -->

---

<!-- entry:start id=entry-501 label=§501 -->
<a id="entry-501"></a>
## §501 — v0.1.1 SHIPPED

Tester strict zero-fail on f9fc8156 (G2 banks full-64-hex r1==r2 all 4 arms, G3.1 p95 2392.9 ms, 68k FOUND 48.6 s); --no-ff merge 62252446 + annotated tag v0.1.1 + ms01 ff-sync + lane bundle+prune + M7 rebase to 6ef16d45

Tester §500 follow-up all-PASS clause table (19 rows): ARMJSON restore (md5 711134cb -> d786dab4, .predrift backup, line-29-only diff); G2 x_pin/x_up/l_pin/l_up all r1==r2 + banks 8c14097c/5994c3dc FULL 64 hex on f9fc8156; 8 legs clean (n_T 128, prompts 4, nan 0); VERDICT: PASS rc 0 (g2-parity-500.out); G3.1 boot chunk:7168 + engine=0.1.1 verbatim, 1 cell 4096/C1, p50=p95=2392.9 ms <= 2500, ok 1/1 0 errors; G3.2 68k rc=0 48.6 s FOUND 68,296 tok; no-rebuild md5 verified per ARM line; ceremony+rig-safety all arms; addendum f47e1044 docs-only (92 insertions, report only) pushed (origin tip verified, 26,302 B). §498 addendum causality reading SUPERSEDED (harness drift, not the fix). Card 5 DROPPED recorded. COORD EXECUTED PRE-AUTHORIZED CHAIN (§500 GO, conditions a-d verified): merge-window law first (merge-base d12098f8; full diff main..lane = 6 files all §365-authorized: report 375+/0-, CMakeLists exactly the §476 one-line bump, bulk_prefill 28/5, core_test 207/25, hydragen_v2_serve 172/60, paged_kv 30/11; forbidden set none; 4f87526e..f47e1044 = report only); --no-ff merge -> main @ 62252446 pushed; annotated tag v0.1.1 at 62252446 (message carries gated md5s f9fc8156/65088277 + full gate summary) pushed; ms01 ~/hydragen-sync180 ff-synced via github remote (git describe = v0.1.1); lane bundle-then-delete: 43 MB bundle at C:/DevOps/HydraGen-archive/501-prune/lane-v020-stability-m9s-365-501.bundle (--branches=feat full-history; range-spec bundle quirked 'empty' twice despite rev-list 8 - wrapper arg issue, content verified: f47e1044 is ancestor of m7 tip 6ef16d45 inside the bundle); origin + local branch feat/v020-stability-m9s-365 deleted, m9s worktree removed; feat/m7-decode-v020-362 rebased --onto 62252446 (5 commits, clean) 4e00dafc -> 6ef16d45, force-with-lease pushed. Origin now 8 branches + v0.1.1 tag. exp/prefix-332-trim-unit left in place (Card 5 dropped but branch not deleted - no ruling to delete). M7-Cert pre-registration arm table sent to Architect before arming (per §500). COUNTER-CHAIN HOUSEKEEPING: §501 was briefly mis-committed to local main (2481b6bb) when a checkout aborted mid-chain; discarded via reset --hard 62252446 BEFORE any push - origin main never saw it; re-banked here on dev/campaign-ledger. Counter 350.

<!-- entry:end -->

---

<!-- entry:start id=entry-502 label=§502 -->
<a id="entry-502"></a>
## §502 — M7-Cert PRE-REGISTRATION TABLE BANKED + Architect APPROVED with 3 locked clarifications; ARM M7-G1a + M7-G1b dispatched

BASE feat/m7-decode-v020-362 @ 6ef16d45 (rebased onto v0.1.1 62252446); baseline = v0.1.1 binary f9fc8156 + §497/§500 board numbers. GATES (bars verbatim from §482 CARD 1, Architect-approved msg_cd53205bf072):
ARM M7-G1a BUILD (no live-GPU A/B): ms01 Linux tests-ON build of 6ef16d45 (new md5s banked MD5S.txt §M7); Windows W1-Rel zero hydragen-TU warnings; hydragen_v2_core_test --unit rc 0; full-partition failing set stays EXACTLY {cuda_spill_guard, ple_parity}.
ARM M7-G1b EXPLICIT-OFF PARITY: explicit HG_M7A_FAST_COMBINE=0 HG_DEV_HIT_PLAN=0, restored opt328 ARMJSON harness (g365_parity.py md5 d786dab4, .predrift law), 4 legs x_pin/x_up/l_pin/l_up: banks 8c14097c.../5994c3dc... FULL 64 hex, r1==r2 all arms, n_T 128, 0 NaN, posture census clean.
ARM M7-A LIVE A/B (FAST_COMBINE, same binary): FAST_COMBINE=1 vs 0 (HIT_PLAN=0 fixed): exact 64-hex sha256_T match 1==0==banks on opt328 battery PLUS multi-T T=1..8 exact 0.000e+00 check; 0 eager_fallbacks / 0 spin_wait_nodes / 0 repatch_failures / 0 leaks both legs; T=1 decode tok/s delta REPORTED (no bar).
ARM M7-B GATE 2 (HIT_PLAN=1 vs 0, FAST_COMBINE=1): (i) solo parity 64-hex banks match + T=1..8 0.000e+00; (ii) 2-lane HG_PINGPONG=1 HG_RES_ASYNC=1 at C>=4 (hookB executes at T>=4): 0.000e+00 token identity 1 vs 0, hookA/hookB res_dev_ coherent, 0 spin_wait_nodes, 0 eager_fallbacks, 0 leaks; (iii) KILL BAR: undrafted C=1 decode (ignore_eos=1, >=256 tokens, n=3 repeats) HIT_PLAN=1 vs 0 both FAST_COMBINE=1, plus 0/0 reference for total M7 lift; >= +8 pct T=1 decode on 12 GB; full breakdown reported (decode_tok_s, ms/window, gpu_hit ms, pool ms, overlapped/hit_layers, replays); if parity+coherence+C4 clean but lift < +8 pct, HARD STOP to Architect for ruling before any default flip; (iv) C4 zero-regression: fixed-4k-C4 + growth-8k-C4 closed-loop (r=1 warmup=10 min_steady_requests=40) vs v0.1.1 board (0.0 pct refusals, dec/fleet within noise band, 0 leaks).
FLAG LAW LOCKED (Architect verified 6ef16d45:engine/include/hydragen/hg_env.hpp:141,146): HG_M7A_FAST_COMBINE is ALREADY default-ON (true) on the lane; HG_DEV_HIT_PLAN default-OFF (false). NO extra commit to flip FAST_COMBINE off - explicit env HG_M7A_FAST_COMBINE=0 HG_DEV_HIT_PLAN=0 in G1b all legs + M7-A control leg. Only HIT_PLAN flips default-ON after Gate 2 PASS on Architect sign-off (#4402).
RIG LAW: ceremony per launch (bench.lock, quiesce load<5+GPU idle, boot-id 046119cf-12b5-4912-9f93-91eb5e55cd34 verbatim, clamp 260.00 W never -pl/-lgc, md5 at ARM line), single runner, robust driver, per-leg filenames, control=self, 1-strike breaker -> bot:Tester. ARMJSON-identity law (§500) applies to every parity arm.
SEQUENCING: G1a+G1b now (build+parity); results to Architect BEFORE arming live A/B timing (M7-A/M7-B need quiet-GPU window). Counter 351.

<!-- entry:end -->

---

<!-- entry:start id=entry-503 label=§503 -->
<a id="entry-503"></a>
## §503 — M7-Cert ARM M7-G1a + M7-G1b STRICT PASS on 6ef16d45 (worker ctx_57ee8bb6f8f1); M7 binary banked b112777f/02747e8d; live A/B awaiting Architect + quiet-GPU window

G1a: Windows W1-Rel build OK (build-m7-rel.cmd md5 49eec3173cfe3d35742526c414ba12e2, 151/151 rc0); ms01 fresh tree /var/tmp/hydragen-m7 @ 6ef16d45 tests-ON (151/151 then 556/556 rc0); md5s banked MD5S.txt §M7: hydragen_v2_serve b112777f397e729dd1f0361c07491650 + hydragen_v2_core_test 02747e8d21e17f6fbbfa12bd1825a81e; --unit rc 0 0 failures with [m7a combine_guard]/[m7b dev_hit_plan]/[m7b integration_invariants] ok; full 280-label partition failing set EXACTLY {cuda_spill_guard, ple_parity}. WARNING-BASELINE CORRECTION: the '13 pre-existing hydragen-TU warnings' figure does NOT reproduce on either tree - both the certified m9s clean build and the m7 build measure 240 nvcc #177-D warnings across 16 TUs, IDENTICAL sets, and diff 4e00dafc..6ef16d45 vs those TUs is empty, so zero-new holds under the identical-set criterion (the 13 figure likely counted MSVC-only warnings in the fix worker's report; recorded not hidden).
G1b: banked harness g365_parity.py md5 d786dab4 UNMODIFIED (deviation accepted: harness hardcodes HOLDER=g365-parity, not task's g365-parity-m7 - worker correctly refused to edit away from the md5 gate); M7 binary staged at the harness-hardcoded exe path /var/tmp/hydragen-m9s/build-m9s-tests/hydragen_v2_serve with per-leg md5 b112777f proof, f9fc8156 RESTORED md5-verified post-run (coord re-verified on host). HG_M7A_FAST_COMBINE=0 HG_DEV_HIT_PLAN=0 proven in all 8 legs via 'hydragen v2 composition: 452 M7 switches - M7A_FAST_COMBINE 0 DEV_HIT_PLAN 0' lines (g1b-flagproof.txt). ALL FOUR ARMS x_pin/x_up/l_pin/l_up r1==r2, banks 8c14097c.../5994c3dc... FULL 64 hex, n_T 128 prompts 4 nan 0 errored [], VERDICT: PASS rc 0. Census clean all legs (refused 0 spin 0 split 0 leaks 0, repatch_failures 0 eager_fallbacks 0). Expert line on pin legs reproduces certified lineage exactly (hit 163109 89.42 pct swaps 13875) - confirms ARMJSON lineage restore held. Evidence /var/tmp/m7-logs/ (g2-parity-m7.out/.rc=0, logs-m7/ 16 files, parity-m6b.json, g1a-unit.out, g1a-full.out, g1b-flagproof.txt, g1b-ceremony.txt, build logs). Coord verified host-side: md5s, evidence, flagproof, host clean (lock free, no strays, m9s binary f9fc8156), m7 worktree clean at 6ef16d45, zero source edits.
NEXT: results sent to Architect per §502 sequencing; live A/B (M7-A/M7-B) arms await his GO + quiet-GPU window on ms01. Counter 352.

<!-- entry:end -->

---

<!-- entry:start id=entry-504 label=§504 -->
<a id="entry-504"></a>
## §504 — POWER EVENT ms01 2026-12-19T01

31:52Z mid-M7-live-A/B: 1-strike HARD STOP executed; M7-A battery (FAST_COMBINE=1) + M7-B solo (HIT_PLAN=1) certified PASS full-64-hex before event; clamp ceiling 1650 MISSING post-boot (max.sm 2100); re-arm blocked pending owner clamp restore + Architect ruling

Live A/B worker ctx_dcbd260139cf (spec m7cert_live_ab_spec.md, frozen binary b112777f zero rebuild) hard-stopped correctly on boot-id mismatch mid multi-T stage. COORD HOST-VERIFIED: boot 01:31:52Z, live boot-id ea653ca2-4f60-4d21-9244-87ba70c4d001, boot-id.txt re-pinned 01:32:35Z by worker (md5 disclosure owed - carried as open item); host clean (lock free, zero procs, port 8181 closed); harness exe restored f9fc8156 md5-verified; M7 binary b112777f preserved /var/tmp/hydragen-m7/build-m7-tests/; driver dpkg 595.112.07-0ubuntu0.26.04.1 == /proc/driver/nvidia/version (no mismatch); no readable Xid/MCE markers (consistent with prior Dec deaths; standing pattern = owner power button). CLAMP DEVIATION CLAIM RETRACTED (coord field misread, Architect caught it): nvidia-smi clocks.max.sm reports the card hardware max capability, NOT the lgc lock state. journalctl -u gpu-management.service at boot 01:31:59Z verbatim: 'Power limit for GPU 00000000:0B:00.0 was set to 260.00 W from 400.00 W.' + 'Locked GPU clocks to [210, 1650] MHz' + CPU balance_power on 24 CPUs - clamp survived the reboot cleanly, coord re-verified the journal lines directly, no owner-side clamp intervention needed. Coord did NOT run -pl/-lgc (rig law held). CERTIFIED PRE-EVENT (per-leg md5 b112777f, banks full 64 hex): M7-A battery FAST_COMBINE=1/HIT_PLAN=0 PASS + M7-B solo battery FAST_COMBINE=1/HIT_PLAN=1 PASS. NOT RUN: T=1..8 multi-T identity (BGEN probe unstable/slow at T=8 pre-reboot - method ruling asked: core_test m7a/m7b suites vs redesigned probe), B-2lane coherence, B-perf kill bar, B-C4 zero-regression. g365_clamp.sh:8 PIN_BOOT still 046119cf (md5 b34982a48ee29341ad1ff7dbaa08e7b5) - breaker exits 3 until re-pinned; re-pin needs Architect approval, before/after md5 disclosure. Architect boarded (3 asks: re-arm sequence w/ clamp restore first, PIN_BOOT re-pin approval, multi-T method). Worker dispatch ended after escalation; reply bounced dispatch_inactive - record settled here (precedent §496). OWNER-SIDE OPEN: confirm power cause (PSU/outlet if repeat) - clamp restore NOT needed (see retraction). Power law stands: another death = stop for owner PSU/outlet. RE-RUN HARNESS INVENTORY on ms01 /var/tmp/opt365/ (worker-built, unverified until re-arm; md5 banked): g365_py_driver_m7.py dbc4dff42e0f87923005a553fd19682f (50,708 B patched B-C4 driver), m7_multit_probe.py 572b9fd74208ca94cbb53ba9dda63d37 (the unstable-at-T=8 BGEN probe), m7_2lane_probe.py daae0a5fe0a514a2bb8b8897cccf5529, m7_slot_probe.py da105ef6cf842cee812240e36dd0f667, b2lane_check.py 863fd4b9aef958c11fc2e8a8b4dd836f, perf_check.py b72c0506f53c225765bda5577df6fe09, arm config strata-...-g365-g34-m7.json cd92fbb4f02c682c38e0826c83a571b4. Re-use requires Architect approval + md5 re-verification at arm time. Counter 353.

<!-- entry:end -->

---

<!-- entry:start id=entry-505 label=§505 -->
<a id="entry-505"></a>
## §505 — Architect power-event rulings banked

clamp intact (see §504 retraction); resume gated ONLY on owner ack of the 01:31:52Z event; PIN_BOOT re-pin approved; m7_multit_probe RETIRED, remaining M7 arms re-scoped

(1) RE-ARM SEQUENCE: honor 1-strike law - HOLD GPU arms until owner acknowledges the 2026-12-19T01:31:52Z power event; then proceed on boot ea653ca2 with ZERO rebuild; do NOT re-run certified M7-A a1 (FAST_COMBINE=1) or M7-B solo bsol (HIT_PLAN=1) - both proven full-64-hex banks with dev_plan_layers=5952 dev_plan_all_hit_skips=2695.
(2) PIN_BOOT RE-PIN APPROVED (post owner-ack): /var/tmp/opt365/g365_clamp.sh:8 046119cf... -> ea653ca2-4f60-4d21-9244-87ba70c4d001, before/after md5 disclosed (before b34982a48ee29341ad1ff7dbaa08e7b5).
(3) MULTI-T METHOD: m7_multit_probe.py (572b9fd7) RETIRED COMPLETELY (~50 min burned, 16+ launches, BADM 0 1 errors pre-reboot). Kernel/graph bit-exactness T=1..8 ALREADY proven by core_test --unit suites ([m7a combine_guard]/[m7b dev_hit_plan]/[m7b integration_invariants] in G1a); solo end-to-end 64-hex identity ALREADY proven by a1+bsol. Remaining M7-B (ii) becomes ONE standard HTTP test via server.py: C=4 concurrent greedy temperature=0 seed=42 with HG_PINGPONG=1 HG_RES_ASYNC=1, HIT_PLAN=1 vs 0: exact token identity, graph_b_replays>0, res_refreshes>0, dev_plan_active=1, 0 spin/eager/leaks. Then ONLY B-perf (undrafted C=1 ignore_eos=1 >=256 tokens n=3, shipped RES_ASYNC=1 BULK_TAIL=1, configs 1/1 vs 1/0 vs 0/0, full gpu_hit/pool/overlapped/ms-per-window breakdown, kill bar >= +8 pct vs 1/0, hard-stop with breakdown if short) and B-C4 (fixed-4k-C4 + growth-8k-C4 closed-loop via run_suite.py under robust driver). No custom raw-BGEN scripts, no T=8 stress storm.
Counter 354.

<!-- entry:end -->

---

<!-- entry:start id=entry-506 label=§506 -->
<a id="entry-506"></a>
## §506 — POWER EVENT FORENSICS

UNEXPLAINED hard cut under load - owner did NOT touch the box; journal mid-stream death, zero software markers; GPU arms HOLD pending owner hardware check

Owner states the 2026-12-19T01:31:52Z reboot was NOT them. Journal forensics (coord, boot -1 = 046119cf): last entry 01:27:00Z 'Started session-1126.scope' (worker ssh session establishing, multi-T BGEN probe stage under GPU+CPU load) then SILENCE mid-stream; no shutdown/reboot/panic/MCE/thermal/watchdog/NVIDIA-Xid entries anywhere in boot -1; cold kernel boot 01:31:53Z (gap 4m53s = PSU protection trip + recovery or AC interruption). The only kernel fault trace in boot -1 (Dec 18 19:31:13Z exc_page_fault) is the OOM killer of the KNOWN starvation episode (bash invoked oom-killer, systemd-resolved/journald memory-pressure flushes - the two orphaned 16 GB-tier serves), unrelated to the death. Pattern matches the standing Dec law: hard cuts, no MCE/Xid markers. Rig: 5900X + 3080 Ti FTW3 on 750 W SFX PSU - multi-T T=8 probe = simultaneous GPU+CPU transient spike, classic degraded-PSU OCP trip scenario. POWER LAW ESCALATION TRIGGERED: 'another death = stop for owner PSU/outlet' - GPU arms HOLD beyond owner-ack; §505 resume gate now = owner hardware clearance (outlet/PDU/UPS line, PSU health/RMA, BIOS restore-on-AC state; apt-mark hold STILL unset owner-side). Architect boarded. Counter 355.

<!-- entry:end -->

---

<!-- entry:start id=entry-507 label=§507 -->
<a id="entry-507"></a>
## §507 — OWNER CLEARED RESUME despite unexplained hard cut; PIN_BOOT re-pinned with disclosure; remaining M7-Cert arms dispatched ctx_1a68517334d7

Owner directive 'Go ahead and try again' = explicit clearance to resume GPU arms after §506 forensics (stop executed and boarded; owner accepts the PSU risk with eyes open - if the box dies AGAIN mid-run the worker has IMMEDIATE-STOP instructions, no relaunch). HARNESS MUTATION DISCLOSED (coord-executed, §505 pre-approval): /var/tmp/opt365/g365_clamp.sh:8 PIN_BOOT 046119cf... -> ea653ca2-4f60-4d21-9244-87ba70c4d001; md5 before b34982a48ee29341ad1ff7dbaa08e7b5 (backup g365_clamp.sh.pre506.bak) after 098d7c14600e2e752ab3db00374b9352; breaker re-run exit 0 'CLAMP launch: OK'. Host re-verified pre-dispatch: boot still ea653ca2 (no second death since 01:31:52Z), lock free, zero procs. DISPATCH ctx_1a68517334d7 (task_5e3bf6d397f9, structworker_f03ad15e, m7 worktree, spec m7cert_remaining_spec.md): frozen b112777f zero rebuild; a1+bsol NOT re-run; m7_multit_probe RETIRED; ARM 1 = single server.py HTTP C=4 greedy temp=0 seed=42 HG_PINGPONG=1 HG_RES_ASYNC=1 FAST_COMBINE=1, HIT_PLAN 1 vs 0: exact token identity + hookB proof (graph_b_captures/replays>0, res_refreshes>0, dev_plan_active=1) + 0 spin/eager/leaks; ARM 2 = B-perf kill bar (undrafted C=1 ignore_eos=1 >=256 tok n=3, RES_ASYNC=1 BULK_TAIL=1, configs 1/1 vs 1/0 vs 0/0, full breakdown, >= +8 pct vs 1/0, hard-stop if short); ARM 3 = B-C4 fixed-4k-C4 + growth-8k-C4 via run_suite.py robust driver vs v0.1.1 board. Worker-built harness files b2lane_check.py 863fd4b9 / perf_check.py b72c0506 / g34-m7 config cd92fbb4 allowed after md5 re-verify + read. HOLD at clause table for Architect sign-off; no flip/commits/merge. Counter 356.

<!-- entry:end -->

---

<!-- entry:start id=entry-508 label=§508 -->
<a id="entry-508"></a>
## §508 — M7-Cert ARM 1 GATE 2 FAIL

FAST_COMBINE=1 x pingpong control leg (HIT_PLAN=0) unstable - intermittent empty completions + non-self-identical; HIT_PLAN=1 deterministic; ARM 2/3 unrun; Architect ruling asked

Worker ctx_1a68517334d7 executed ARM 1 (server.py HTTP C=4 greedy temp=0 seed=42 max_new=128, PINGPONG=1 RES_ASYNC=1 FAST_COMBINE=1, HIT_PLAN 1 vs 0) on frozen b112777f with full ceremony (boot ea653ca2, clamp 260 W, per-launch md5, lock/quiesce/port-clean, m9s restored f9fc8156 md5-verified). Clause table 5 PASS / 1 FAIL: identity byte-identical across legs FAIL (4/4 slots differ: r1s0 195v94, r1s1 49v145, r1s2 197v0, r1s3 127v116 chars). Determinism matrix (NEW disclosed probes m7_c1_identity.py/diag_leg.sh/cmp_arm1.py, separate processes): HIT_PLAN=1 leg byte-identical across runs (deterministic, dev_plan_active=1 layers=6432 all_hit_skips=1702); HIT_PLAN=0 leg NOT self-identical - 3 diffs incl INTERMITTENT EMPTY COMPLETIONS (ct=128 content="") - control-leg instability. Census clean both legs (hookB ran: replays 5424 res_refreshes 357/356, 0 spin/eager/leaks/refused, repatch_failures 0) - not resource pressure. COORD READING: defect lives in FAST_COMBINE=1 x pingpong/2-lane path when HIT_PLAN=0; single-stream parity battery a1 could not expose it (graph_b never runs there); empty-128-token completions smell like res-buffer/KV race under RES_ASYNC=1 + fast combine on graph B. Inversion noted: HIT_PLAN=1 is the STABLE leg. ARM 2 kill bar + ARM 3 C4 NOT RUN (meaningless pre-resolution). 1-strike hard stop correct; HOLD stands (no flip/commits/merge). M7-Cert live tally: a1+bsol certified, ARM 1 FAIL, 3 unrun. Asks to Architect: (a) static review vs targeted bisect arms (FAST_COMBINE=1 PINGPONG=1 RES_ASYNC=0; FAST_COMBINE=0 PINGPONG=1 RES_ASYNC=1) ~10 min to localize; (b) concurrency clause addition to M7-A certification pre-arm; (c) lane status call. Evidence /var/tmp/m7-logs/live2/ (arm1-report.md, arm1-leg{-A,A2,-B,B2}-*.json, arm1-clauses.txt, diag-ceremony.txt). Host clean, lock free. Counter 357.

<!-- entry:end -->

---

<!-- entry:start id=entry-509 label=§509 -->
<a id="entry-509"></a>
## §509 — Architect ruling on ARM 1 FAIL

NO engine bug - probe artifact (Qwen3.8 thinking tokens truncated at max_tokens=128, probe discarded reasoning_content) + known RES_ASYNC=1/arrival-jitter swap drift (§431 class); ARM 1b already PASSED by legA/legA2; GO ARM 1a deterministic identity -> ARM 2 -> ARM 3, dispatched ctx_046fc20311d1

Ruling grounded in live2 artifacts + static audit of 6ef16d45:composition.cpp (all 457 diff lines): hookB owns private hit_out_/plan_dev_/res_dev_/slot_off_dev_/all_hit_flag_dev_; begin_window forces res_dirty_=true every window when dev_hit_plan_ ON; at n=2 v0.1.0 already ran fused_hits, M7-A only adds all_hit_combine on hookB-private hit_out_ - no shared-state race exists. Expert-line drift across legs (hit 165020/164569/164773, fused_t1_layers 288/384/288) = async cudaEventQuery window flip + HTTP arrival jitter, the known ~1e-3 FP class that flips near-tie think tokens. COORD SPOT-CHECK: saved artifacts show finish_reason=length at ct=128 with zero reasoning_content/think tags in probe output (consistent with probe discarding them); the exact 7-vs-121 token split is the Architect's read of live responses, not re-verifiable from saved JSON - mechanism consistent with observable shape. RULINGS: (a) no bisect, no rebuild; ARM 1b (stability/coherence under PINGPONG+RES_ASYNC) PASSED via legA/legA2 (5424 replays, 357 res_refreshes, 6432 dev_plan_layers, 0 spin/eager/leaks); ARM 1a = deterministic 2-lane identity with PINGPONG=1 RES_ASYNC=0 --residency-swaps 0 + thinking suppression (enable_thinking=false proven by pre-flight, else compare content+reasoning concatenated), bar 0 diffs 4/4 slots + r1==r2. (b) M7-A concurrency clause NOT needed. (c) GO finish on frozen b112777f: 1a then 2 (kill bar) then 3 (B-C4), HOLD at final table for sign-off. DISPATCH: follow-up reopened same worker (ctx_046fc20311d1 followUpOf ctx_1a68517334d7, terminal structworker_f03ad15e, spec m7cert_finish_spec.md). Counter 358.

<!-- entry:end -->

---

<!-- entry:start id=entry-510 label=§510 -->
<a id="entry-510"></a>
## §510 — M7-Cert ARM 1a FAIL

C=4 batched decode nondeterministic run-to-run on b112777f even with RES_ASYNC=0 + swaps=0 + spec=0 + adapt-async=0 + thinking suppressed; C=1 byte-deterministic; ARM 2/3 frozen pending new-to-M7 control + synchronized-dispatch discriminator

Worker ctx_046fc20311d1 (follow-up of ctx_1a68517334d7, terminal structworker_f03ad15e) ran ARM 1a with full ceremony; clause table 6 PASS / 4 FAIL. Knobs all proven in force (RES_ASYNC=0, --residency-swaps 0, FAST_COMBINE=1, PINGPONG=1, thinking suppression preflight content_len=325 finish=stop reasoning_len=0). FAILURES: cross-leg identity 13 diffs (r1s1 269v277 etc); self-reproduction r1==r2 FAILS within BOTH legs (hit1 3/4 slots, hit0 4/4). DIAGNOSTICS (NEW, disclosed): C=1 control r1==r2 BYTE-IDENTICAL (340/340 chars, pt 482, ct 56) -> engine deterministic at C=1; C=4 with --spec 0 AND --adapt-async 0 STILL r1!=r2 all 4 slots (336v353, 259v267, 285v291, 262v260) -> not spec/adaptive; prompt_tokens identical across rounds/legs (482/318/263/228) -> inputs match, divergence is C>1 batched generation. COORD ANALYSIS: no certified gate ever required C=4 byte self-reproduction (G2 banks C=1 sequential; G3.4/flood measured refusals/throughput) so pre-existence on v0.1.1 is live hypothesis; two discriminators asked of Architect: (1) same C=4 probe on f9fc8156 (~5 min) - if also r1!=r2, M7 exonerated, substrate property; (2) barrier-synchronized simultaneous dispatch C=4 - if r1==r2 then, nondeterminism = arrival-timing batch composition (batch-shape-dependent FP, §431 class via different trigger) and ARM 1a bar was mis-specified; if still fails, genuine engine nondeterminism at C>1 (atomics/reduction order over batch rows) and M7-Cert halts for engine investigation. ARM 2/3 stay FROZEN (coord position: kill-bar numbers from a nondeterministic batched path are uninterpretable). 1-strike stop correct; zero rebuild/edits; m9s f9fc8156 + M7 b112777f both md5-intact; host clean, lock free. Evidence /var/tmp/m7-logs/live3/ (arm1a-report.md, arm1a-leg{-A,B}-hit*.json, arm1a-clauses.txt, diag-c1-hit1.json, diag-c4-spec0-adapt0-hit1.json). Counter 359.

<!-- entry:end -->

---

<!-- entry:start id=entry-511 label=§511 -->
<a id="entry-511"></a>
## §511 — Architect forensic catch on ARM 1a harness + two control arms approved and dispatched ctx_97ffa2d9f62a

ARM 1a r1!=r2 explained by same-process cold/warm state, adapt_law seating despite swaps 0, and batch-shape jitter

Architect forensics from live3/serve-legA-hit1.log: (1) '--residency-swaps 0' did NOT stop seating - 'swaps_per_epoch 0 | adapt_law 1 (cadence 1)' seated 3,549 experts (6,635 MiB) mid-run; (2) r1 and r2 ran in the SAME server process (requests 11, prefix cache hits 5 cells 1984) - r1 cold vs r2 warm, stateful comparison cannot be byte-identical; (3) arrival jitter shifted batch shapes (legA 54 pingpong windows rows 108/108 vs legB 46/92/92) flipping NativeArithmetic::Default (native_gu_mt_min=2, composition.cpp:3692) between T=1/T=2 GEMM paths - the known v0.1.0 batch-invariance property (Tester measured 2/64 at C=16). COORD FLAG VERIFICATION (static, m7 tree): hydragen_v2_serve.cpp:244 '--no-residency' and :291 '--no-prefix-cache' are the real CLI flags (prefix-cache-tokens 0 is NOT the knob); residency_service.hpp:122 HG_RES_ADAPT_LAW=0 restores pre-flip epoch rule. APPROVED PLAN (zero rebuild, ARM 2/3 stay queued): CONTROL 1 = exact live3 C=4 probe on v0.1.1 f9fc8156 (~5 min, pre-existence check, numbers only); CONTROL 2 = clean discriminator on b112777f: FRESH process per run (R1/R2 hit1, R3/R4 hit0), --no-residency --no-prefix-cache with per-run proof swaps 0 / seated 0 / prefix hits 0, barrier-synchronized simultaneous dispatch of 4 EQUAL-LENGTH ~300-token prompts (enable_thinking=false temp=0 seed=42 max_new=128), identical pingpong windows + rows_a/rows_b across runs REQUIRED else discriminator dirty; bars R1==R2, R3==R4, R1==R3 cross-leg byte-identical + graph_b_replays>0 + dev_plan_active=1 + 0 spin/eager/leaks. Decision rule: all bars met OR Control 1 shows same drift on v0.1.1 with coherent outputs + clean census -> Architect releases ARM 2/3; Control 2 still nondeterministic under full freeze -> HARD STOP engine-level investigation. DISPATCH ctx_97ffa2d9f62a (follow-up of ctx_046fc20311d1, same terminal structworker_f03ad15e, spec m7cert_controls_spec.md, evidence /var/tmp/m7-logs/live4/). Counter 360.

<!-- entry:end -->

---

<!-- entry:start id=entry-512 label=§512 -->
<a id="entry-512"></a>
## §512 — Controls verdict

C=4 same-process drift PRE-EXISTING on v0.1.1 (M7 exonerated); staggered+frozen-state identity 0 diffs 4/4 on M7; NEW DEFECT gather_indexer 400 on true-simultaneous 4x begin_window; ARM 2/3 release asked

ctx_97ffa2d9f62a ran both §511 controls clean (zero rebuild/edits, ceremony full, evidence live4/ incl NEW disclosed c1_runner.sh/m7_c1_control1.py/m7_c2_probe.py/c2_runner.sh/c2_diag.py + arm-controls-report.md). CONTROL 1 (f9fc8156, exact live3 probe): legA 7 diffs legB 8 diffs r1!=r2 all slots - SAME as ARM 1a, all outputs coherent finish=stop, census clean (0 refused/spin/leaks/split_violations), composition owner 0 cadence 0 max_swaps 0 -> pre-existing substrate batch-shape sensitivity (§431 class via batch composition), NOT an M7 regression. CONTROL 2 (b112777f, fresh process per run, --no-residency --no-prefix-cache with swaps/seated/prefix-hits 0 proven): TRUE-SIMULTANEOUS barrier dispatch (4x300 equal-length, both urllib-fresh and pre-primed http.client mechanisms) 400'd 16/16 - engine 'begin_window: gather_indexer failed'; batch still processed (windows 50/rows 50, requests 9, dec_graph replays 2400, dev_plan_layers 2400 active=1, 0 spin/eager/leaks, idx_gathers 36). NEW DEFECT: engine cannot serve 4-true-simultaneous begin_window (gather_indexer race) - errored not diverged, so NOT the hard-stop nondeterminism clause; did not fire in G3.4/flood (closed-loop arrivals stagger naturally). STAGGERED concurrent path under frozen state: identity 0 diffs 4/4 deterministic, HIT_PLAN=1 == HIT_PLAN=0 -> ARM 1a identity bar effectively MET under corrected protocol (fresh process + frozen residency/prefix + staggered C=4); only the simultaneity requirement failed and it surfaced the gather_indexer limitation. ASKS to Architect: (1) release ARM 2/3 per decision-rule OR (Control 1 met); (2) gather_indexer: v0.1.1 pre-existence control and/or new card (coord position: real but low-exposure, card + control not v0.2.0 gate); (3) ARM 1a final record as PASS-with-protocol-correction (coord recommends). Host clean: m9s f9fc8156 restored md5-verified, lock free, zero procs, port closed, GPU 9 MiB/0 pct, host_avail 61.9 GB. Counter 361.

<!-- entry:end -->

---

<!-- entry:start id=entry-513 label=§513 -->
<a id="entry-513"></a>
## §513 — Architect rulings

ARM 1/1a CERTIFIED PASS-WITH-PROTOCOL-CORRECTION; gather_indexer 400 banked as Card 3 (M9-A) sub-item with v0.1.1 repro folded into M9-A pre-code audit; ARM 2/3 RELEASED - dispatched ctx_7c3463e53512

(1) ARM 1 FINAL RECORD certified: Control 1 proved C=4 same-process/HTTP-jitter drift pre-existing on v0.1.1 (7-8 diffs, coherent, clean census) exonerating M7; Control 2 staggered C=4 under frozen residency+prefix exact 0 diffs 4/4 (r1==r2 and HIT_PLAN 1==0); ARM 1b live PINGPONG+RES_ASYNC+HIT_PLAN=1 stability (5,424 replays, 357 res_refreshes, 6,432 dev_plan_layers, 1,702 all_hit_skips, 0 spin/eager/leaks/refused); a1/bsol 64-hex bank matches stand. (2) gather_indexer 400: NOT a M7-Cert blocker, no standalone ms01 time - fired identically both legs, M7 touched zero gather_indexer/v2_kernels.cu/run_coalesce_wave lines, ruled pre-existing BCO (N_fresh=300>256) x --no-prefix-cache interaction (likely stale CUDA error or uninitialized slot_tab/idx_pooled after simultaneous 4-way run_coalesce_wave); tracked sub-item inside Card 3 (M9-A owns §389 BCO/bulk_prefill + hydragen_serve.cpp), v0.1.1 pre-existence repro folded into M9-A pre-code audit. (3) ARM 2 (B-perf kill bar: undrafted C=1 ignore_eos=1 >=256 tok n=3 shipped RES_ASYNC=1 BULK_TAIL=1, 1/1 vs 1/0 vs 0/0, full breakdown incl dev_plan_all_hit_skips, >= +8 pct vs 1/0, escalate-with-breakdown if short) + ARM 3 (B-C4 fixed-4k + growth-8k closed-loop vs v0.1.1 board 0.0 pct refusals, noise-band dec/fleet, 0 leaks/spin/eager) IMMEDIATE GO on frozen b112777f zero rebuild; HOLD at final clause table + B-perf breakdown for Architect sign-off before HIT_PLAN default-ON flip or merge. DISPATCH ctx_7c3463e53512 (follow-up of ctx_97ffa2d9f62a, same terminal structworker_f03ad15e, spec m7cert_final_arms_spec.md, evidence /var/tmp/m7-logs/live5/). Pre-dispatch probe: backend http=200 t=0.001s. M7-Cert live tally entering final arms: G1a+G1b PASS, a1+bsol PASS, ARM 1/1a/1b CERTIFIED, ARM 2+3 running. Counter 362.

<!-- entry:end -->

---

<!-- entry:start id=entry-514 label=§514 -->
<a id="entry-514"></a>
## §514 — M7-Cert ARM 2

KILL BAR MISSED - HIT_PLAN=1 is -3.53 pct at C=1 decode (bar >= +8 pct); FAST_COMBINE neutral; ARM 3 frozen pending Architect M7-B ruling; INCIDENT: worker model repetition-loop crash + runner BAK bug destroyed m9s f9fc8156 binary, md5-verified rebuild in flight

ARM 2 complete on frozen b112777f (full ceremony, evidence live5/arm2-breakdown.txt + arm2-c1-rep{1,2,3}.json/.out): undrafted C=1 decode ignore_eos=1 384 out-tokens n=3 shipped RES_ASYNC=1 BULK_TAIL=1. 1/1 (FAST_COMBINE=1 HIT_PLAN=1): 52.8563/53.1648/53.1595 tok/s median 53.16, 16.70-16.83 ms/window. 1/0: 54.4551/55.1031/55.7185 median 55.10, 16.06-16.27. 0/0: 55.4382/53.9365/55.2033 median 55.20. VERDICT: 1/1 = -3.53 pct vs 1/0 -> kill bar (>= +8 pct) MISSED; HIT_PLAN is a NET LOSS at C=1 decode on 12 GB; FAST_COMBINE alone neutral (0/0 ~= 1/0 within spread). Census clean all 9 runs (0 refused/spin_wait/leaks). ARM 3 (B-C4) NOT RUN - pre-registered decision point. Worker chain died mid-closeout: admitted_turn_failed (repetition-loop stop on the worker's model backend, not rig-side); coord stopped dispatch (state=stopped) and closed out from on-disk evidence. INCIDENT: worker runner BAK bug - m9s harness binary /var/tmp/hydragen-m9s/build-m9s-tests/hydragen_v2_serve OVERWRITTEN with b112777f (BAK missing so runner backed up M7 over the m9s path); f9fc8156 lost from that path; no other state damage (lock free, zero procs, GPU idle 36.57 W, M7 binary + all evidence intact). REMEDIATION (coord, host maintenance not measurement): rebuild from ~/hydragen-sync180 describe=v0.1.1 into build-restore514 (Release, TESTS=OFF), md5-compared to f9fc81560afe7aa9523dd5e92fc89cf8 at /var/tmp/m7-logs/live5/restore514-md5.txt; md5-exact match = identity restored no re-bank; mismatch = hard stop + re-bank ruling per measurement-identity law. ASKS to Architect: (a) M7-B ruling (drop for v0.2.0 / re-scope to C>=4 / investigate -3.5 pct source); (b) M7-A keep default-ON (neutral+certified) or hold; (c) ARM 3 frozen pending (a)? HOLD stands: no HIT_PLAN flip, no merge. Counter 363.

<!-- entry:end -->

---

<!-- entry:start id=entry-515 label=§515 -->
<a id="entry-515"></a>
## §515 — Architect KILL ruling M7-B

not merged; branch archived exp/m7b-dev-hit-plan (b77c7f78) + feat/m7-decode-v020-362 pruned (bundle kept); M7-A archived alongside (neutral); ARM 3 CANCELLED; negative levers banked roadmap §2; in-place f9fc8156 rebuild at original path per §478 path-embedding tip; next = Card 1.5 M7-C offline

RULING (msg_2700497be207): (a) M7-B KILL - tele win anatomy: 1/1 saved pool -0.58 ms/win (7,953 all-hit dispatches) but paid pub_wait +0.39 (hadamard/quantize/dev_hit_plan ahead of ev_pub_) + exec +0.65 (eager post_publish grouped launch); gpu_hit ~1.06 ms/win 59 pct overlapped -> unhidden ceiling <2 pct on 12 GB, structurally cannot reach +8 pct. (b) M7-A no standalone merge cycle (bit-exact, upload 0.30->0.14, end-to-end neutral 55.10 vs 55.20) - fold ~45-line helper into M8 later if 24 GB case. (c) ARM 3 CANCELLED (no GPU burn on non-merging branch). EXECUTED BY COORD: final report commit on m7 lane (docs/reports/report-m7cert-v020.md, full gate table + anatomy + incidents) -> branch renamed feat/m7-decode-v020-362 -> exp/m7b-dev-hit-plan @ b77c7f78 pushed; origin feat branch deleted AFTER bundle C:/DevOps/HydraGen-archive/515-prune/m7-lane-515.bundle; m7 worktree now on exp branch. Roadmap §2 gained 2 Closed Negative Lever entries (M7-B eager-post_publish dev_hit_plan on 12 GB; M7-A standalone merge v0.2.0). BINARY RESTORE per Architect tip (§478: nvcc embeds absolute build paths - ~/hydragen-sync180/build-restore514b rebuild cannot reproduce f9fc8156; that build killed): in-place make at /var/tmp/hydragen-m9s/build-m9s-tests (tree f47e1044 = docs-only delta from 4f87526e, engine identical; original CMakeCache intact) RESULT: EXACT MATCH - ninja relink at the original path reproduced hydragen_v2_serve f9fc81560afe7aa9523dd5e92fc89cf8 byte-for-byte; core_test 650882777ad71b5148644e444f94df1a was never clobbered (only the serve binary was overwritten). Harness identity RESTORED, no re-bank. PITFALL BANKED: build-m9s-tests generator is NINJA - plain 'make' there silently says 'Nothing to be done' (matches the file, no rule), and cmake-regen does not add Makefile targets; use .venv-build/bin/ninja. Wasted dirs build-restore514{,b} left in ~/hydragen-sync180 (harmless). NEXT STAGE (IMMEDIATE per Architect): Card 1.5 Stage M7-C (server.py engine_full FIFO queue latch + hydragen_v2_serve -> hydragen_serve V2 scrub) per §487, 100 pct offline, then M8 (DFlash2 +20-35 pct C=1) -> M9-A -> M9-B. No scope-check owed (owner requested nothing beyond §487). M7-Cert CLOSED: G1a/G1b/a1/bsol/ARM1-1a-1b certified, ARM2 kill-bar FAIL -> branch archived unmerged. v0.1.1 remains shipped truth. Counter 364.

<!-- entry:end -->

---

<!-- entry:start id=entry-516 label=§516 -->
<a id="entry-516"></a>
## §516 — STAGE M7-C DISPATCHED (Card 1.5 §487)

ctx_b8289d202e98 / task_2083e9b20b25 on new worktree C:/DevOps/HydraGen/m7c branch feat/m7c-queue-v020-365 @ 62252446 (v0.1.1); §478 path-embedding tip CONFIRMED empirically

DISPATCH (per Architect IMMEDIATE in msg_2700497be207): worker on frozen v0.1.1 base, spec m7c_spec.md = §487 contract verbatim scope: Deliverable A server.py engine_full FIFO queue latch (OVERLOADED+active_slots>0 latches, FIFO on slot_cv, BDONE wakes head, 503/429 fail-fast preserved, --max-queue 0 strict); Deliverable B hydragen_v2_serve.cpp -> hydragen_serve.cpp git mv + cmake target + banners + drafting.py:896-901 dual-match + server.py scraper backward-compat. Bars: full Python serve+terminal suites green incl 6 named unit proofs (a)-(f); Linux tests-ON W1-Rel zero-warning build of hydragen_serve with zero strata_engine deps (build-only on ms01, NO GPU arms this dispatch); clause-table closeout. Authorized-file whitelist + FORBIDDEN list (kernels/prefill/composition/bulk_prefill/bench/CHANGES.md) in spec; commits on lane branch only, HOLD on merges. PATH-EMBEDDING CONFIRMED: wasted build-restore514b (same source v0.1.1, different path) produced hydragen_v2_serve b9aa3c94bcd4cd5c6b9db96b1bacb5e1 != f9fc8156 - exactly the §478 nvcc absolute-path embedding the Architect predicted; only the original-path ninja relink reproduces the certified md5 byte-exactly. M7-Cert fully closed: G1a/G1b/a1/bsol/ARM1-1a-1b certified, ARM2 kill-bar FAIL -> exp/m7b-dev-hit-plan archived unmerged, ARM3 cancelled, m9s harness identity restored f9fc8156+65088277. Counter 365.

<!-- entry:end -->

---

<!-- entry:start id=entry-517 label=§517 -->
<a id="entry-517"></a>
## §517 — M7-C DISPATCH CRASH-LOOP ROOT-CAUSED

host hermes config drift model.default -> upstage/solar-mini-4-5:free provider nous (not logged in) = admitted_turn_failed on every NEW worker session; coord fixed to local-server qwen3.8-flash-next-iq3_s @ 127.0.0.1:8080; retry-3 ctx_ccade40f999a / task_11f85e8428ce healthy

TWO dispatches (ctx_b8289d202e98, ctx_1279f9236abf) died identically on first turn with assistant text 'Hermes is not logged into Nous Portal' -> admitted_turn_failed; worktree clean at 62252446 both times (zero work lost). ROOT CAUSE: model block in C:/Users/thirt/AppData/Local/hermes/config.yaml pointed at provider nous / model upstage/solar-mini-4-5:free / base_url inference-api.nousresearch.com - even the 20261218-163944 'good' backup carries it, so drift predates that save; existing sessions (coord included) keep spawn-time model and never noticed, only NEW worker sessions resolve model.default and crash. providers.local-server block was intact throughout. FIX (coord, disclosed): backup config.yaml.pre-driftfix-20261219, then hermes config set model.default=qwen3.8-flash-next-iq3_s, model.provider=local-server, model.base_url=http://127.0.0.1:8080/v1 (set of model.provider auto-cleared the nous base_url/api_mode route). RETRY-3 dispatched on same worktree m7c (feat/m7c-queue-v020-365 @ 62252446): ctx_ccade40f999a / task_11f85e8428ce - worker-read shows normal reasoning output, no portal error. LAW BANKED: before EVERY hermes worker-start, probe model.default/provider/base_url for drift (CONFIG DRIFT BITTEN 2026-12-11 recurrence, new failure signature = 'not logged into Nous Portal' + admitted_turn_failed on first turn); a fresh worker-start beats steering a session whose provider is dead. Counter 366.

<!-- entry:end -->

---

<!-- entry:start id=entry-518 label=§518 -->
<a id="entry-518"></a>
## §518 — M7-C IMPLEMENTATION COMPLETE (Card 1.5 §487, offline bars)

ctx_ccade40f999a worker_done ALL PASS on feat/m7c-queue-v020-365 tip de11d7d6 (chain 62252446 -> 3c24a2ba engine impl -> 47fbbe68 seq-number ticket -> de11d7d6 docs); live ms01 C=8 burst bar OPEN pending Architect ARM GO

DELIVERABLES: engine_full FIFO queue latch in engine/serve/server.py (OVERLOADED+active_slots>0 releases+latches, FIFO on slot_cv with sequence-numbered tickets, BDONE wakes head only, 503/429 fail-fast preserved, --max-queue 0 strict) + hydragen_v2_serve.cpp -> hydragen_serve.cpp git mv + cmake target + banners + drafting.py dual-match + server.py scraper backward-compat. NEW engine/serve/test_engine_queue_latch.py six named proofs (a)-(f) all PASS.
CLAUSE TABLE (worker, coord-verified where independent): A1-A6 PASS; A7 serve suite parity (control 1540 run/4F/6E vs branch 1550/4F/6E, zero new failures); A8 terminal suites parity via pytest 9.1.1 (base 9F/2920P/90S/27E vs branch 9F/2923P/90S/27E, 36 named FAILED/ERROR entries IDENTICAL sets, +3 passes = new rename tests; 28 errors = cp314 numpy under 3.12, pre-existing); B1-B6 PASS (TU diff banner-only: 1 differing line of 5303 vs base blob + 3 banner subs; dual-match proven on real binaries all 4 name/banner combos); C1 tests-ON 150/150 md5 04482a700793edb6a85c1f02424059ec; C2 W1-Rel rc=0 md5 e6d98545520678465ef4c9354ddb53ed with 10 -Wmisleading-indentation warnings at 283-323 PRE-EXISTENCE PROVEN by base-TU rebuild (same 10 at same lines; STRATA_WERROR=ON fails base identically per §440); C3 zero strata_engine deps (identical link line, nm 0 symbols, ldd clean); C4 §478 path-embedding noted, TU blob md5 5280518137d159d445474b718d2fb147 identical across commits.
COORD VERIFICATION: origin tip de11d7d6 confirmed by ls-remote; diff 62252446..de11d7d6 = 13 files +805/-83, ZERO touches to composition/bulk_prefill/v2_kernels/CHANGES.md; md5s match coord's independent ms01 reads; worker's C2 pre-existence proof SUPERSEDES coord's brace-and-rebuild suggestion (base control rebuild = correct method).
OPEN: §487 live bar - ms01 C=8 closed-loop burst 0 pct 503 + --max-queue 0 keeps fail-fast rejection (GPU arm, offline dispatch excluded it: unverified not failed). Also noted by worker: composition.cpp:356 'hydragen v2 pool:' banner + comment-only old-name refs in 6 files outside authorized set (candidates for a later docs/comment sweep, NOT this lane).
NEXT: Architect asked for ARM GO on the live C=8 burst arm (follow-up on ctx_ccade40f999a, same context) + merge disposition after that bar. Counter 367.

<!-- entry:end -->

---

<!-- entry:start id=entry-519 label=§519 -->
<a id="entry-519"></a>
## §519 — ARCHITECT RULING M7-C

line-by-line review of all 13 files 867 diff lines CLEAN; IMMEDIATE ARM GO live C=8 burst (2 legs) dispatched as follow-up ctx_ca4498c151b9 on ctx_ccade40f999a; PRE-AUTHORIZED CONDITIONAL MERGE GO on both-legs-PASS; residue folded into M8/M9-A, no sweep commit in M7-C

REVIEW: server.py latch internals (_full_gate/_full_join/_full_take_slot/_full_leave/_slot_back/_pick_turn stale-latch recovery/_latch_behind_full/_release_refused_slot/give_way+_coalesce guards/apply_queue_policy/finally cleanup) verified sound; rename+dual-compat spotless, strictly in authorized scope. NON-BLOCKING NOTE banked for later (do NOT edit now, would invalidate de11d7d6 hashes): server.py:2604 'alone = not any(self.slot_busy) and self.waiting == 0' lets a new arrival take solo GEN while full_q still holds a waiter - 'and not self.full_q' would make the transition FIFO-strict; harmless under load, minor follow-up.
LIVE ARMS (spec m7c_live_spec.txt, evidence /var/tmp/m7-logs/live6/): LEG 1 default latch ON --max-queue unset --batch auto zero HG_* overrides, C=8 closed-loop burst 12 GB: 0.0 pct 503, hydragen serve banner, 0 OOM/leaks/null rows, latch-fired + queue counters verbatim. LEG 2 --max-queue 0 strict fail-fast: 429/503 structured rejection, 0 OOM/null rows, engine alive + sanity request after flood. Frozen binary 04482a70 md5-verified before/after each leg, ZERO rebuild/edits, full rig ceremony (boot ea653ca2, clamp untouched, bench.lock, quiesce, single runner, clean teardown), IMMEDIATE-STOP on power cut.
MERGE LAW (pre-authorized, coord-executed): BOTH legs STRICT ZERO-FAIL on 04482a70 + zero code edits beyond de11d7d6 + docs-only report addendum -> GO to --no-ff merge feat/m7c-queue-v020-365 into main, ff-sync ms01, bundle+prune branch, update Cards 2-4 (M8/M9-A/M9-B) to reference hydragen_serve.cpp, then M8 pre-registration arm table to Architect. Either leg FAIL/hang/error = HARD STOP + escalate.
RESIDUE DISPOSITION: composition.cpp:356 'hydragen v2 pool:' banner + comment-only old-name refs in 6 files fold into M8 (composition.cpp already in its authorized set) + M9-A (bulk_prefill.cpp, hydragen_serve.cpp); NO separate sweep commit in M7-C (keeps de11d7d6 verified hashes clean). Counter 368.

<!-- entry:end -->

---

<!-- entry:start id=entry-520 label=§520 -->
<a id="entry-520"></a>
## §520 — M7-C PREMISE CONFLICT (crossed wires, coord-caused)

coord's pre-ruling wake 'path (1)' led worker to commit 5b733e71 (formatting-only split of the 10 -Wmisleading-indentation one-liners, hydragen_serve.cpp only, +30/-10) AFTER the ARM GO froze de11d7d6/04482a70; live arms HOLD-ordered, Architect asked to re-approve (A) vs revert (B) vs separate-dir rebuild (C)

SEQUENCE: coord wake msg_fd3943ec0bc8 (written before Architect msg_6034a705589b landed) offered brace-the-warnings path; worker took it post-ARM-GO: 5b733e71 pushed (verified by coord: single commit de11d7d6..5b733e71, one TU, 30+/10-, banners/ERR OVERLOADED unchanged per worker), ms01 rebuild of build-w1rel+build-tests running under bench.lock -> frozen-md5 premise of ARM GO + merge pre-auth broken as written. COORD ACTIONS: HOLD sent to ctx_ca4498c151b9 (msg_13510604510d): finish rebuild, report new md5s + warnings count + diff summary, park, no serve launches until GO names exact md5; conflict boarded to Architect (msg_3ce1bd317b41) with options A/B/C, coord recommendation A (formatting-only, authorized TU, cheap re-verify). WORKER ALSO CORRECTED COORD: base terminal-suite control had NOT died - it completed (/tmp/m7c/ctl-terminal-pytest.log; coord's pgrep/tasklist check missed a finished run); parity stands: base 9F/2920P/90S/27E vs branch 9F/2923P/90S/27E, 36 named FAILED/ERROR identical sets. PITFALL BANKED: (1) a wake written before a ruling lands can pre-authorize a path the ruling later forbids - when a ruling arrives while a wake is in flight, immediately board the conflict rather than letting the worker discover the contradiction; (2) 'no process found' != 'run died' - check for the finished artifact/log before ordering a relaunch. Counter 369.

<!-- entry:end -->

---

<!-- entry:start id=entry-521 label=§521 -->
<a id="entry-521"></a>
## §521 — OPTION A APPROVED

live arms + merge pre-auth re-pinned to 5b733e71; coord rebuild verification: split-line TU (md5 88e2dccbd80592ef791496a7083a0eca) compiles to BYTE-IDENTICAL binaries 04482a70/e6d98545 with ZERO misleading-indentation warnings (build-tests-2.log, build-w1rel-2.log 09:01) = strongest zero-behavior-change proof; live GO issued to ctx_ca4498c151b9

RULING (msg_120dfdb36869): Architect verified all 10 hunks in de11d7d6..5b733e71 are strictly newline splits of 'if (!take(...)) return false; o.* = ...; i += 1;' - zero AST/behavior change. Pins: live C=8 legs on 5b733e71's rebuilt ms01 binary; fresh md5s + 0-warning count into docs-only report addendum; NO Python suite re-run needed (zero Python files changed after de11d7d6). Merge pre-auth re-pinned verbatim to 5b733e71: zero further code edits, both legs STRICT ZERO-FAIL, docs-only addendum -> --no-ff merge to main, ms01 ff-sync, bundle+prune branch, Cards 2-4 re-point to hydragen_serve.cpp, then M8 pre-registration table to Architect.
COORD VERIFICATION (independent of worker): ms01 source carries split lines; 09:01 rebuild logs show 0 misleading-indentation warnings; rebuilt binaries md5-identical to the pre-split frozen pair (build-tests 04482a700793edb6a85c1f02424059ec, build-w1rel e6d98545520678465ef4c9354ddb53ed) - Release objects insensitive to newline-only TU edits (no debug info/__LINE__ in this TU), so the ARM GO's frozen-md5 premise is satisfied LITERALLY, and identity is itself the zero-behavior-change proof. GO sent msg (m7c_go2): legs 1+2 per live spec, evidence /var/tmp/m7-logs/live6/, md5-verify before/after each leg, docs-only addendum, ONE worker_done, HARD STOP on any FAIL/power cut. Counter 370.

<!-- entry:end -->

---

<!-- entry:start id=entry-522 label=§522 -->
<a id="entry-522"></a>
## §522 — M7-C CLOSED

live ms01 C=8 burst bar BOTH LEGS PASS (leg1 0.00 pct 503 88/88 ok; leg2 --max-queue 0: 202/224 429 admission_full, 0 pct 503; leg2b flood+sanity: engine alive, 2/2 probes 200 'Mars'/'still here'); MERGE CHAIN EXECUTED per pre-auth: main 62252446 -> 664e667f --no-ff, ms01 ~/hydragen-sync180 ff-synced via bundle relay, branch bundled+pruned, Cards 2-4 re-pointed to hydragen_serve.cpp (9 refs)

LIVE ARMS (ctx_ca4498c151b9, evidence /var/tmp/m7-logs/live6/, binary 04482a70 md5-verified before/after each leg, boot ea653ca2, clamp read-only, lock released 10:19:44Z, rig idle): LEG 1 latch ON --max-queue unset: 0.00 pct 503, banner 'hydragen serve: ... posture batch_auto=0' live 0 old-name lines, 0 OOM (word-boundary grep), 0 leaks (GPU back to 9 MiB, host 61.9 GB), 0 null rows, engine alive RSS 51.31 GB (expert tier warming), census in_flight 0..8 serving [4]. LEG 2 --max-queue 0: 90.18 pct structured 429 {code: admission_full}, 0 pct 503, 0 OOM/null. LEG 2b 300 s flood: 87.95 pct 429, engine alive post-flood, sanity 200 x2.
LATCH-NOT-FIRED FINDING (disclosed, NOT a bar failure): engine_full latch fired 0 times in all live legs - with --max-queue unset the SERVER queue absorbs C=8 overflow so the engine never emits ERR OVERLOADED; 503-storm bar met as absolute (0 pct under sustained C=8 + flood); latch branch proven by unit tests only (7 tests). Live proof of the engine-driven branch would need an engine-side refusal (interactive-SLA guard / VRAM floor) via HG_*/flag override the card forbade. Worker deferred the supplemental-arm question to Architect.
DISCLOSED DEVIATIONS (worker): frozen g34-m7 arm config carries parallel=4 -> server translates to --batch 4 (banner batch_auto=0), config unchanged; HG_M7A_FAST_COMBINE/HG_DEV_HIT_PLAN pins dropped for legs (shipped defaults per card); tree synced by git archive de11d7d6 while binary built from 5b733e71 TU - VALID because de11d7d6..5b733e71 touches only hydragen_serve.cpp (C++) and W1-Rel proved byte-identical binaries; Python identical across de11d7d6/5b733e71/9e105ece.
MERGE CHAIN (coord, per msg_120dfdb36869 pre-auth): --no-ff merge feat/m7c-queue-v020-365 (tip d913698b) into main = 664e667f pushed; ms01 ~/hydragen-sync180 ff-synced to 664e667f via bundle relay (no GitHub creds on ms01; bundle v0.1.1..main scp'd, fetch relay/main, merge --ff-only); branch bundled C:/DevOps/HydraGen-archive/522-prune/m7c-lane-522.bundle then deleted from origin + local; worktrees m7c + main-merge removed; roadmap Cards 2-4 hydragen_v2_serve.cpp -> hydragen_serve.cpp (9 refs, byte-level, M7-C card title left historical). m9s certified binary tree untouched. Counter 371.

<!-- entry:end -->

---

[Jump to latest (§599)](../newest/page-01.md#entry-599) · [Switch to Newest first](../newest/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-08.md) · **Page 9 of 13** · [Next ›](page-10.md) · [Last »](page-13.md)
