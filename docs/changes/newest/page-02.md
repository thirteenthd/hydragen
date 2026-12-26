# HydraGen Change Log — Newest First (Page 2 of 12)

> Entries on this page: **25** (`§561 → §537`)

[Jump to latest (§586)](page-01.md#entry-586) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-01.md) · **Page 2 of 12** · [Next ›](page-03.md) · [Last »](page-12.md)

---

<!-- entry:start id=entry-561 label=§561 -->
<a id="entry-561"></a>
## §561 — M9-B FIX 5 LIVE PROOF (FIRST B3 HYBRID DISK RESTORES!) + FFRESH HARNESS BUG ROOT-CAUSED -> STEP 2 HARNESS-FIXED RE-RUN DISPATCHED (Fix 5 tip 3153bc0b,

frozen binary eaafbcfaf9c1acc3b305c81335196fa4, report addendum P12 pushed 4efb027d, worker ctx_16641b486799 released, replacement launching via task-338): FIX 5 ALREADY GATED & WORKING LIVE: Windows W1-Rel RC=0 zero owned warnings + --unit PASS; Windows terminal-suite parity 36/36 NEW=[] GONE=[] (m9b_term_head.log vs m9b_term_ctrl2.log); ms01 T=16 G1 PASS exact {cuda_spill_guard ple_parity} RC=0 unit rep-diff 0; toggle-OFF G2 PASS 8/8 banks 8c14097c/5994c3dc; AND f126k PROVED LIVE B3 HYBRID DISK RESTORE (restores_disk=3, restored_host_arena=5,328, pages_restored=9,216 = 364.2 MiB off --park disk into BasinKvHostArena + hot VRAM, 0 leaks, 0 errors; f126k.eng.log:1020,1023,1805 prefix state_io hit from_host 0 from_disk 6096/6096/5376 + line 1026 elastic reclaim guard fired safely). FFRESH 224-PAGE MISS ROOT-CAUSED 100 PCT TO HARNESS BUG (ZERO ENGINE BUG): m9b3_board.py:149-152 passed top-level payload[enable_thinking]=False + reasoning_budget_tokens=64, but serve/server.py:6073-6076 ignores top-level enable_thinking and reads chat_template_kwargs.enable_thinking / reasoning_effort=none! So every leg ran thinking-ON with a 2-pass +66-token thinking loop (f65k 65068 -> 65134), baking 64 ephemeral <think> tokens into page 1,016 (65024..65087) of the deepest spilled manifest (65088/65152); Turn 2 OpenAI history dropped thinking tokens so page 1,016 diverged and lookup_prefix fell back to k=224 (14,336 < SPILL_AFTER=24,576 -> shipped-fundable pool_free=0). Also explains P11.3 wall-time caveat (Pass 1 re-prefilled, Pass 2 hit). DISPATCHED HARNESS-ONLY FIX (ZERO ENGINE EDITS, REUSING ALREADY-G1/G2-CERTIFIED eaafbcfa): fix post() to pass chat_template_kwargs={enable_thinking:False}, reasoning_effort=none, reasoning_budget_tokens=0; l3a Turn 1 max_tokens=16 so deepest spilled manifest is pre-<think> prompt boundary (65,024 / 126,016); ffresh runs 126K first against empty E.ckpt -> m9b3_chain2.sh (l3fix/l3par/pair/l2cpin/c16fix) -> conditional Step 3 default-ON flip & post-flip re-gate (keeping HG_M9B_* names) -> HOLD for coord --no-ff merge to main. Counter 410.

<!-- entry:end -->

---

<!-- entry:start id=entry-560 label=§560 -->
<a id="entry-560"></a>
## §560 — M9-B OPTION A STEP 2 HARD STOP -> HALL-OF-FAME ROOT CAUSE PROVEN -> FIX 5 DISPATCHED (fix 4 commit 14790008 + report c461ccb6; binary b7375ff6 G1 PASS

+ toggle-OFF G2 8/8 PASS + L3a warm reuse 99.85/99.94/99.96 pct; hard stop on ffresh restored_host_arena=0; Fix 5 dispatched msg_8170b27d21dc; Architect status heads-up sent): ROOT CAUSE PROVEN 100 PCT FROM DISK ARTIFACTS + LOGS: (1) All 26 manifests in park-l3/ckpt/*.bin verified missing=0 page files on disk (including 76f8f58f65469732.bin pos=65088 nl=1017 and 0df8960d54dea157.bin pos=126080 nl=1970). (2) ffresh.eng.log:15 logs total VRAM = 12,155 MiB (free 1190 MiB of 12155 MiB) on ms01 RTX 3080 Ti (133 MiB below 12ull << 30 = 12,288 MiB). Pre-existing bulk_prefill.cpp:381 v2_total_is_12gib(total_b) checks total_b >= (12ull << 30) && total_b < (13ull << 30) and therefore returned FALSE on ms01! (3) That made hydragen_serve.cpp:1799 too_deep=false -> n_host=0 -> COMPLETELY BYPASSED Fix 4 and fell into un-traced line 1818 v2_sio_restore_fundable (pool_free==0 -> silent return false), leaving ffresh with 0 disk reads and 0 Fix-4 trace lines despite free_mib=1,492 MiB at boot! FIX 5 (hydragen_serve.cpp ONLY, ZERO bulk_prefill.cpp edits): change :1810 from if(too_deep) to if (hy_restore && E.basin_spill_after > 0 && rs.logical_pages * P > E.basin_spill_after) (matching basin_spill:872 band law on any card size; shipped !hy_restore path byte-unchanged) + add prefix_trace() on remaining 4 returns (:1782,:1784,:1785,:1818) so no state_io_adopt return is ever silent. Re-gate G1/G2 -> complete Option A Step 2 (l3fix+l3par+pair2+l2cpin+c16fix+Win terminal parity) -> conditional Step 3 default-ON flip (keeping HG_M9B_* names per owner decision) & post-flip re-gate -> HOLD for coord merge. Counter 409.

<!-- entry:end -->

---

<!-- entry:start id=entry-559 label=§559 -->
<a id="entry-559"></a>
## §559 — M9-B OPTION A APPROVED + DISPATCHED WITH ARCHITECT L3a ELASTIC-HEADROOM CATCH (Architect msg_79d7afe3f323; handoff msg_9be962521fa1 to live worker ctx

_c135cbae1db2 on worktree m9b): L1 (B1 18.2x-35.8x D2H, 3.99x peak host), L2 (B2 ckpt_refused->0, 99.96 pct 126K reuse, 52x follow-up speedup), and L4 (B0 board PRIME -0.45 pct, 12/12 needles, 5/5+20/20 canary, f40692b7 exact) ALL ACCEPTED. STEP 1 FIX 4 (hydragen_serve.cpp, basin_kv.cpp, hydragen_v2_core_test.cpp ONLY; ZERO bulk_prefill.cpp edits): (1) B3 hybrid n_host>0 fundability in hydragen_serve.cpp:1808-1815 (n_host==0 untouched): price pool_need = max(0, need - kv_cached), require E.pool.probe(need_chunks, Consumer::Kv), compute deficit_bytes = max(0, pool_need - pool_free) and target_free = 512 MiB + deficit_bytes; Architect L3a elastic-headroom catch: when dfree < target_free && vram_guard() (post-end_slot try_grow_expert_tier puts dfree in [512,640) MiB), check shrinkable ExpertCache bytes above admit_min_tier_mib floor and reclaim via ck_drain_res + ensure_vram_headroom(target_free) + pp_refresh_b before re-checking dfree >= deficit_mib + 512, plus prefix_trace() reject log; (2) populated_ = false in BasinKvHostArena::close() (basin_kv.cpp); (3) unit tests for reopened arena populated_ reset + 0-parked-chunk lazy-VramPool hybrid fundability. STEP 2 VERIFICATION ON NEW FROZEN T=16 BINARY: G1 + toggle-OFF G2 8/8; (a) L3a same-boot eviction->hybrid restore + L3b fresh-boot --park hybrid restore (restored_host_arena>0, >95 pct reuse, §385 ever_spilled() with 0 prior spills, C=1 HG_RES_ASYNC=0 --residency-swaps 0 --residency-break-swaps -1 cold==restored 0 diff); (b) fast C=1 >24K 2-req OFF-vs-B1 parity pair (dup_avoided>0 hit attention parity) + L2c 65K/126K pinned-residency cold==warm 0 diff; (c) guarded C=16 stretch smoke (0 OOM/leaks); (d) Windows terminal-suite parity 36/36 vs b076e979. CONDITIONAL STEP 3 (STRICT ZERO-FAIL OF ALL STEP 2 ONLY; ANY MISS = IMMEDIATE HOLD): flip HG_M9B_BASIN_DEDUP, HG_M9B_BASIN_CKPT, HG_M9B_BASIN_HYBRID_RESTORE default-ON in hg_env.hpp (=0 kill-switches preserved), run W1-Rel zero-new-warnings + ms01 T=16 build + G1 + default-ON G2 8/8 + report addendum, push and HOLD for coord independent verification + pre-authorized --no-ff merge to main -> ms01 ff-sync -> bundle+prune -> Stage M9-C pre-reg. Counter 408.

<!-- entry:end -->

---

<!-- entry:start id=entry-558 label=§558 -->
<a id="entry-558"></a>
## §558 — M9-B PHASE 3 BREAKDOWN TABLE COMPLETE + EXACT B3 RESTORE-VETO ROOT CAUSE FOUND + BOARDED (origin/feat/m9b-basinkv-v020-374 @ 1b1f1925 report-only comm

it, zero engine diffs vs 56d26831; 24 stage boots on single frozen binary hydragen_serve md5 3cb057c4194aacfb389f7dc8beed768f, md5_before==md5_after every boot, boot-id ea653ca2 held, 0 leaks all 3 pools, 0 clearing/A-GI/#481/SIO-RESTORE-FAIL/cublasCreate/spin/split on ALL 24 boots; Architect boarded msg_72fda99e8c2f): L1 B1 SOLO PASS: bytes_d2h_mib 35.8x (32.5K) / 18.2x (65K) / 22.9x (126K) / 29.8x (3-width); peak_host 3.99x / 2.99x (OFF arena-capped) / 1.46x (OFF saturated 2047.5/2048); exact pages_spilled(OFF)-pages_spilled(B1)==dup_avoided==hits. L2 B2 SOLO + B1+B2 DECISIVE PASS: basin_ckpt_refused 102/140/366/491 -> 0 on all 4 L2 boots; 126K warm follow-up adoption 17.06 pct -> 99.96 pct (1,971 pg / 126,144 cells); 126K follow-up wall 136.4 s -> 2.6 s (52x speedup); C=1 32.5K warm==cold exact (91281669d3cb), 65K/126K showed predicted residency_break(0) swap drift (worker ran L2-L4 before msg_c1e13e8cd5ee arrived; fast C=1 >24K OFF-vs-B1 pair + --residency-swaps 0 check queued). L4 COMBINED B1+B2+B3 ON B0 BOARD PASS: PRIME 1,972.8/1,962.6/1,962.9 vs B0 1,971.8 (-0.05 to -0.47 pct), TTFT 8,497/8,541/8,540 vs 8,501 ms, C=4 sustained 67.62/69.89/75.59 (spread 7.97 inside B0 8.86), needles 12/12, 128K canary 5/5 + 20/20 tiny QAs, refused 0/0/0/0, non-empty thinking-off HG_RES_ASYNC=0 anchor f40692b77ee78676 EXACT across OFF/B1/B1+B2+B3 (C=16 stretch omitted, disclosed). L3 B3 HYBRID SPILL+RESTORE: spill side WORKED (spilled_direct_host 29,520/54,528/74,376 = 2.0-5.1 GiB, disk_write 3.3-7.4 GiB, 28 manifests + 42,192 page files = 4.7 GiB on --park disk); restore side NEVER engaged (restored_host_arena=0, restores_disk=0, disk_read_mib=0.0 including fresh boot l3b-fresh). EXACT ROOT CAUSE (coord source audit): hydragen_serve.cpp:1813 calls bulk_prefill.cpp:384-388 v2_sio_restore_fundable_bytes(need, pool_free_bytes, driver_free_mib) which requires if (pool_free_bytes < need_bytes) return false — but pool_free_bytes (ps.free_chunks*chunk_bytes) is 0 on EVERY fresh boot (lazy mint) AND 0 after HG_VRAM_ELASTIC=1 end_slot / basin_spill release_free() hands parked chunks back to the CUDA driver! So 0 < 210 MiB unconditionally vetoes state_io_adopt BEFORE restore_pages/fetch_packed_page ever runs. Fixable cleanly inside hydragen_serve.cpp:1808-1815 (zero bulk_prefill.cpp edits) by checking deficit = max(0, need - pool_free_bytes) against VramPool budget + driver_free_mib >= deficit_mib + 512. Boarded Architect Option A (coord lean: fix B3 fundability in hydragen_serve.cpp + fold populated_=false + verify L3/C=1-B1-pair/Win-terminal-parity -> flip B1+B2+B3 default-ON) vs Option B (ship B1+B2 default-ON now, hold/drop B3). Counter 407.

<!-- entry:end -->

---

<!-- entry:start id=entry-557 label=§557 -->
<a id="entry-557"></a>
## §557 — M9-B STAGE L1 ACCEPTED + PARITY GRADING LAW RATIFIED + RELAYED TO WORKER (Architect msg_f9afb77d15f6; handoff msg_c1e13e8cd5ee to live worker ctx_c135

cbae1db2 on frozen 3cb057c4194aacfb389f7dc8beed768f @ 56d26831): STAGE L1 B1 SOLO TRAFFIC/CAPACITY KILL BAR ACCEPTED DECISIVE PASS (18.2x-35.8x D2H, 3.99x active-spill peak host RAM at 32.5K C=4 / arena-cap-bounded 2.99x at 65K C=4, exact identity pages_spilled(OFF)-pages_spilled(B1)==dup_avoided, 0 leaks all 3 pools on all 11 boots); C=4 greedy parity drift accepted as pre-existing substrate behavior (§512/§532 Substrate Finding (a)). RATIFIED PARITY & C=4 GRADING LAW (L1c/L2c/L3b): (1) Token-exact parity graded strictly at C=1 + HG_RES_ASYNC=0 (thinking-off, non-empty max_tokens=96): (a) short cross-boot anchor f40692b77ee78676 PASS (OFF==B1); (b) fast (~10 min) C=1 HG_RES_ASYNC=0 >24K OFF vs B1 ON parity pair (B2=0, B3=0): 2-request shared-prefix sequence per fresh boot ([Req1: P_32.5K+suffix_A, Req2: P_32.5K+suffix_B]) proving miss/populate spill parity on Req1 AND find_or_alloc dedup-HIT attention parity (hits>0, dup_avoided>0) through qsa_basin on Req2 (no 70-min C=4 L1c re-burn); (c) L2c cold vs B2 warm-adopt & L3b cold vs B3 fresh-boot --park hybrid restore at C=1 HG_RES_ASYNC=0, with pre-emptive residency-swap confounder rule (hydragen_serve.cpp:148,:4558): if cold bulk_prefill residency_break(0) swaps (up to 384) cause GPU-vs-CPU expert-placement FP drift (§538) vs warm/restored, pin --residency-swaps 0 --residency-break-swaps -1 on both parity legs (NEVER --no-residency) so swaps==0 identical seating. (2) C=4 concurrent waves graded on BasinKV traffic/capacity/census determinism, 0 leaks/errors/refusals, and structural quality (12/12 needles + non-empty coherent replies). Sequence: L2 -> L3 -> fast C=1 >24K OFF-vs-B1 pair -> L4 on frozen 3cb057c4 -> HOLD at final breakdown table. Counter 406.

<!-- entry:end -->

---

<!-- entry:start id=entry-556 label=§556 -->
<a id="entry-556"></a>
## §556 — M9-B PHASE 3 STAGE L1 COMPLETE

B1 MASSIVE WIN + C=4 GREEDY PARITY ATTRIBUTION BOARDED (frozen binary 3cb057c4194aacfb389f7dc8beed768f @ 56d26831, md5 pinned on all 11 boots, 0 engine edits, 0 leaks all 3 pools, 0 clearing/A-GI/#481/SIO/cublas/spin/split; Architect boarded msg_03765896af23): B1 SOLO (HG_M9B_BASIN_DEDUP=1) KILL BAR CLEARED: 32.5K C=4 OFF 9,106 pg / 7,469.8 MiB D2H / 831.0 MiB peak -> B1 254 pg / 208.4 MiB / 208.4 MiB (hits=dup_avoided=8,852; 35.8x D2H, 3.99x peak host; 9106-254=8852 exact); 65K C=4 (L1a) OFF 13,889 pg / 11,393.3 MiB D2H / 1,872.0 MiB peak -> B1 762 pg / 625.1 MiB / 625.1 MiB (hits=dup_avoided=13,127; 18.2x D2H, 2.99x peak host — 4x625=2500 capped at 2048 MiB arena on OFF; 13889-762=13127 exact); 126K C=4 (L1b) OFF 39,272 pg / 32,215.3 MiB / 2,047.5 MiB saturated -> B1 1,715 pg / 1,406.8 MiB (hits=dup_avoided=36,184; 22.9x D2H); 32.5K+65K+126K (L1c) OFF 51,050 pg / 41,877.0 MiB -> B1 1,715 pg / 1,406.8 MiB (hits=dup_avoided=47,578; 29.8x D2H). L1c C=4 GREEDY PARITY FAIL ATTRIBUTED TO SUBSTRATE (5 control boots on frozen binary): C=4 32.5K OFF vs OFF (HG_RES_ASYNC=0, temp=0, thinking-off) gives 4 distinct all_reply_sha across 2 boots x 2 reps (6/8 streams differ even within one boot; same with --adapt-async 0 and B1 ON) due to concurrent C=4 arrival/window-shape scheduling (§532 Substrate Finding (a)). Short C=1 cross-boot HG_RES_ASYNC=0 anchors EXACT OFF==B1: Phase-1 seed ecf23bde (disclosed NULL-CONTENT x4) AND verified non-empty thinking-off max_tokens=96 anchor f40692b77ee78676; C=1 126K within-boot reproduces identically; BasinKV traffic 100 pct deterministic across 3 OFF boots. Boarded Architect for parity-grading ratification (token-exact on C=1 HG_RES_ASYNC=0; C=4 on traffic/census/leaks/12-needle structural). Worker continuing cleanly into Stage L2 on frozen binary while awaiting ruling. Counter 405.

<!-- entry:end -->

---

<!-- entry:start id=entry-555 label=§555 -->
<a id="entry-555"></a>
## §555 — M9-B PHASE 2 LINE-BY-LINE REVIEW PASSED ZERO BLOCKERS + PHASE 3 LIVE ARMS GO DISPATCHED (Architect msg_9f39db33be65; handoff msg_f9981935784f to live

worker ctx_c135cbae1db2 on single frozen binary hydragen_serve md5 3cb057c4194aacfb389f7dc8beed768f @ 56d26831): AUDIT VERDICT: all 7 authorized engine files audited line-by-line b076e979..56d26831, ZERO blocking defects; all 5 coord pre-review catches + all 3 pre-code invariants (B1 publish-after-copy/skip D2H/tombstone LRU/inert double-release; B2 :1312 VRAM-only budget/chain walk/unwind/r.basin_spilled before push_tables; B3 ever_spilled()=pages_spilled||populated_ §385 graph posture + direct host spill/restore; B4 kNoPage+unwind) verified sound. TWO NON-BLOCKING NOTES BANKED FOR POST-A/B FLIP/MERGE CHAIN (DO NOT UNFREEZE 3cb057c4194aacfb389f7dc8beed768f NOW): (1) reset populated_ = false in BasinKvHostArena::close() (basin_kv.cpp:277); (2) record Windows terminal-suite failure-set parity (36/36 vs b076e979 control, alongside serve-suite parity) before final merge. PHASE 3 LIVE ARMS SPEC (Stages L1-L4, md5_before==md5_after==3cb057c4194aacfb389f7dc8beed768f every leg, HG_RES_ASYNC=0 parity / shipped async=1 perf, 0 clearing/A-GI/watchdog/SIO-FAIL/cublasCreate/leaks all 3 pools, HOLD at breakdown table): L1 B1 solo (concurrent C=4 active-spill 64K >=3x peak_host_kv_mib+bytes_d2h_mib vs OFF, 126K D2H, async=0 parity vs ecf23bde & OFF); L2 B2 solo + B1+B2 (32.5K/65K/126K warm resume, basin_ckpt_refused==0, >95 pct reuse vs 0 pct, async=0 warm-vs-cold parity); L3 B1+B2+B3+STATE_IO+--park (direct host spill spilled_direct_host>0 -> hybrid restore restored_host_arena>0 >95 pct reuse + FRESH-BOOT --park restore proving §385 ever_spilled() with pages_spilled==0 + async=0 parity); L4 combined winners full B0 comparison (PRIME 3-boot median, C1/C4 TTFT, opt298 C4 x3 with §548 rep-spread law, 12/12 18K-128K needles, 128K C=1 canary 5/5 + 20/20 tiny QAs, guarded C=16 stretch leg, async=0 B0 parity). Counter 404.

<!-- entry:end -->

---

<!-- entry:start id=entry-554 label=§554 -->
<a id="entry-554"></a>
## §554 — M9-B PHASE 2 COMPLETE + COORD PRE-REVIEW AUDIT FIX 3 GATED + BOARDED FOR ARCHITECT REVIEW (origin/feat/m9b-basinkv-v020-374 @ 7d86d299, gated engine t

ip 56d26831, worker ctx_c135cbae1db2 holding; Architect boarded msg_26f3d998dcdb): COMMITS (strictly locked 7 engine files + report, ZERO forbidden touches): 652d4e4d M9-B B1-B3 (HG_M9B_BASIN_DEDUP/CKPT/HYBRID_RESTORE default OFF, kept 1 cohesive engine commit + 50-hunk file:line map per coord ruling msg_e7758f0120ff); 262f33fc B4 post-error unwind audit + test_m9b_error_unwind_hygiene; b6c46073 fix 1 (unit test device-ptr + kNoPage copy test); d2ad5ba2 fix 2 (REAL prod bug caught by G1: BasinKvHostArena::release double-release on refs_==0 cached slot made inert preventing negative in_use/phantom free); 56d26831 fix 3 (5 REAL defects caught by coord line-by-line pre-review audit: (1) hydragen_serve.cpp:2017 ck_adopt early exit if(cells<=0 && !state_io_on) -> && !hybrid unblocking solo B2 with STATE_IO=0; (2) hydragen_serve.cpp:4845 E.basin.open(..., E.basin_dedup || basin_ckpt_on()) unblocking solo B2 add_ref while keyed spill dedup stays gated on E.basin_dedup + basin_kv.cpp:124,:199 ++slot_gen_[h] on every free_ pop per §358(b); (3) state_io_service.cpp:583-587 process_job --park disk_on_ loop now writes job.host_block_keys too, proven by new test_m9b_basin_park_disk arm; (4) hydragen_serve.cpp:1127-1136 ck_drop §358(d) deepest guard now ranks by ck_depth logical_pages*Q instead of VRAM-only keys.size() so 24K cannot veto 126K hybrid spill; (5) state_io_service.cpp:385-421 rem_hb shadow frees tail host_blocks on mid-loop malloc failure); f64b8219/7d86d299 reports. BATCH-END GATES ON 56d26831 STRICT ZERO-FAIL: Windows W1-Rel targeted RC=0, per-TU warning multiset IDENTICAL vs b076e979 control (45 vs 45, 0 new warnings); serve-suite parity on d2ad5ba2 (1550 tests, identical 10 failing names, 0 serve/*.py changes in fix 3); ms01 T=16 build-m9b2-tests WINDOW_MAX_T=16 asserted, CMakeCache deltas path-only, MD5S appended (serve md5 3cb057c4194aacfb389f7dc8beed768f, core_test md5 96414a1a4ad769016467aa0c163ecd91); G1 PASS exact {cuda_spill_guard ple_parity} RC=0 unit r1=r2=0 rep-diff 0 (all 5 new M9-B unit arms PASS); G2 toggle-OFF 8/8 exact vs 8c14097c/5994c3dc r1==r2 x4 0 refused/leaks/spin_wait/split all lever censuses 0. Rig clean (lock free, 0 procs, port 8181 free). HOLDING for Architect line-by-line review + Phase 3 live arms GO on single frozen binary 3cb057c4194aacfb389f7dc8beed768f (Stages L1-L4 -> HOLD at breakdown table). Counter 403.

<!-- entry:end -->

---

<!-- entry:start id=entry-553 label=§553 -->
<a id="entry-553"></a>
## §553 — M9-B PHASE 1 ACCEPTED + PHASE 2 DISPATCHED + OWNER ROADMAP ADDITION STAGE M9-C (Architect msg_6ac6cb8d4e06; Phase 2 worker ctx_c135cbae1db2 / task_72d

f4e317813 on feat/m9b-basinkv-v020-374 @ f96d6bdc worktree m9b): PHASE 1 ACCEPTED verbatim (H0 361bc1e2/567f0daf WINDOW_MAX_T=16, G1/G2 PASS, B0 PRIME 1971.8 / C1 TTFT 1784 / C4 TTFT 5414 / C4 rep spread 8.86 = 11.6 pct / parity seed ecf23bde, R2 NOT-REPRODUCED, R3 CLEAN 5/5+20/20). B1 DENOMINATOR CONFIRMED: >=3x active-spill host RAM bar grades BasinKvHostArena active-spill peak_host_kv_mib (C=4 concurrently holding active 64K shared prefix across spill band) + bytes_d2h_mib, NOT whole-process VmRSS (~45.1 GiB mmap expert pack). PHASE 2 SPEC INVARIANTS LOCKED (authorized set unchanged: basin_kv/state_io_service/hg_env/hydragen_serve/hydragen_v2_core_test/report; zero touches bulk_prefill/paged_kv/vram_pool/kernels/prefill/CMakeLists/server.py; 1 commit/item B1-B4 default-OFF HG_M9B_*): (i) B1 HG_M9B_BASIN_DEDUP: key by r.keys[i], skip copy_page_from_kv on hit (++dup_avoided, 0 D2H), LRU evict refcount==0 bumping ++slot_gen_, publish key ONLY after copy_page_from_kv succeeds; (ii) CRITICAL §385 GRAPH-POSTURE CATCH (Architect): B3 direct StateIO->BasinKV population MUST mark BasinKvHostArena::ever_spilled() true even on a fresh boot with 0 copy_page_from_kv calls, AND B2 ck_adopt / B3 state_io_adopt MUST set r.basin_spilled = n_host_adopted (>0) BEFORE push_tables(E, r) runs; (iii) COORD B2 ck_adopt WALK CATCH: spilled pages were released from E.radix so E.radix.lookup_prefix can return 0 -> B2 ck_adopt probes E.ckpt via token-chain seal_key up to cap; (iv) :1312 VRAM-only prefix-cache budget law + slot_gen_ checks + clean unpin across ck_drop/ck_trim/supersede/end_slot/shutdown (leaks==0 all 3 pools); batch-end Windows W1-Rel + suite parity vs b076e979 + ms01 T=16 G1 + toggle-OFF G2 -> HOLD line-by-line review. OWNER ROADMAP ADDITION BANKED IN doc/designs/v020-throughput-roadmap.md (2026-12-20, zero code work until M9-B closes): v0.2.1 pulled into v0.2.0 as Stage M9-C immediately after M9-B and BEFORE cutting v0.2.0 — Whole-Step Conditional CUDA Graph (IF (n_misses > 0)) + cuStreamWaitValue32 Decode Fast Path (all 48 layers in 1 graph via M7-B 1-warp build_dev_hit_plan_cuda + CUDA 12.4+ cudaGraphConditionalTypeIf; ~47 pct all-hit layers ~1 us skip 0 host syncs; miss layers mapped-pinned doorbell + cuStreamWaitValue32 0 SM occupancy preserving HG_PINGPONG on Linux; bounded solo fallback on Windows WDDM if CAN_USE_STREAM_MEM_OPS_V1==0; eliminates 10.09 ms/tok 48x cudaEventSynchronize wall at 0 extra VRAM). Counter 402.

<!-- entry:end -->

---

<!-- entry:start id=entry-552 label=§552 -->
<a id="entry-552"></a>
## §552 — M9-B PHASE 1 COMPLETE + BOARDED FOR PHASE 2 GO (worker ctx_865f39c0396f succeeded+released; lane feat/m9b-basinkv-v020-374 @ f96d6bdc verified on orig

in, docs/reports/report-m9b-basinkv.md only, zero engine diffs vs main b076e979; Architect boarded msg_00b8c83a952f): H0+GATES (ms01 boot pin ea653ca2-4f60-4d21-9244-87ba70c4d001, bench.lock released): /var/tmp/hydragen-m9b/build-m9b-tests tree b361cc06 identical to 222c9bee, WINDOW_MAX_T=16 asserted, CMakeCache diff vs m9acorr 18/72 lines ALL path relocations only, serve md5 361bc1e207a967c35ff017d74ec7424d / core_test md5 567f0daf5a6efa6fc397c780cfdb34a8 appended to /var/tmp/m9b-logs/live1/MD5S.txt; G1 PASS exact set {cuda_spill_guard ple_parity} RC=0 unit r1=r2=0 rep-diff 0; G2 PASS 8/8 banks 8c14097c/5994c3dc r1==r2 x4 0 refused/leaks/spin_wait/split_violations. B0 ON b076e979 (shipped async=1 perf; async=0 parity): PRIME 3-boot median 1971.8 tok/s (1966.4/1971.8/1974.7) TTFT 8501 ms; C1 TTFT p50 1784 ms (wall 26.85 s); C4 TTFT p50 5414 ms (wall 67.81 s); needles 12/12; canary 5/5 cross_leaks=0; VRAM peak 11,643 MiB; C4 sustained 3 reps 67.72/75.96/76.58 -> rep spread 8.86 tok/s (11.6 pct, §548 law); NEW B0 PARITY BANK SEED (z0==z0b async=0 byte-identical) ecf23bde38df9086eb6d3f1d4b098ecec6a4044272bb226ae762936d1efb564f. R1/R4 CENSUS: BasinKvHostArena has ZERO content keying and ZERO hit/dup counters; shared-prefix C=4 (12 spill sessions/boot) at 32.5K/65K/126K spilled 3,029/9,120/20,561 pages (2.48/7.48/16.87 GiB D2H, peak host KV 207.5/623.4/1,406.0 MiB), basin_ckpt_refused=29/88/184 (starts immediately >24,576), 0 request refusals, duplicate-D2H factor 12.0x; warm-turn reuse at 32.5K/65K/126K = 0 pct (ck_save :1434 refusal + 12 GB >24K pre-check :1626-1627); host VmRSS ~45.1 GiB (host expert arena dominated) -> B1 >=3x bar clarified to grade BasinKV active-spill host KV + D2H bytes. R2 VERDICT: NOT-REPRODUCED at 32.5K/65K/126K (Stage-2 posture, 0 SIO RESTORE FAIL/branch=alloc/cublasCreate/OOM/#481, 1 transient bulk-headroom admission queued per §487) -> bulk_prefill.cpp stays OUT, B3 = direct BasinKV<->StateIO spill + hybrid restore + guards. R3 VERDICT: CLEAN (5/5 128K canaries + 20/20 tiny QAs thinking-off max_tokens=96, 0 errors/watchdogs/leaks) -> paged_kv/vram_pool stay OUT, B4 = end_slot(error)/unwind audit + unit guard. HOLDING on Architect Phase 2 GO (default-OFF HG_M9B_* B1-B4, exact :1312 VRAM-only prefix budget law, single batch-end W1-Rel + ms01 T=16 + G1 + toggle-OFF G2). Counter 401.

<!-- entry:end -->

---

<!-- entry:start id=entry-551 label=§551 -->
<a id="entry-551"></a>
## §551 — M9-B PRE-REG APPROVED + PHASE 1 DISPATCHED (Architect msg_80fa3715a00b; lane feat/m9b-basinkv-v020-374 @ b076e979 worktree m9b; worker ctx_865f39c0396

f / task_2126d22cfddb): RULINGS - Scope Flag A bulk_prefill.cpp KEEP OUT: §472 fix 3 verified at hydragen_serve.cpp:1622-1652,1744,2267-2274,2351,2907 already closes the SIO-restore unwind + cublasCreate retry livelock from serve side; R2 live repro at 32K/64K/128K decides - NOT-reproduced (expected) means B3 = direct BasinKV<->StateIO spill + hybrid restore (hot HG_BASINKV_HOT_TOKENS to VRAM, older pages direct to arena, lifting the 12 GB >24K restore wall) + guards only. Scope Flag B KEEP OUT: evict_cached/VramPool::release_free live in engine/{include,src}/hydragen/{paged_kv,vram_pool} (NOT core) and §472 fix 4 + §498 already landed+tested them; R3 clean -> B4 audit + regression guard. CRITICAL B2 DESIGN CATCH (Architect source-verified at hydragen_serve.cpp:1323): ck_save_body refuses when logical*page_tokens > --prefix-cache-tokens (65536 certified) - removing the basin_spilled refusal alone still refuses 96K-128K streams; DESIGN LAW: price ONLY VRAM-pinned pages against prefix-cache budget/ck_trim (128K spilled stream ~16K hot VRAM tokens), host pages priced by BasinKvHostArena host_budget_bytes + LRU; ck_drop/ck_trim must cleanly unpin host slots with slot_gen_ anti-aliasing never leak. AUTHORIZED SET LOCKED: basin_kv.hpp/.cpp, state_io_service.hpp/.cpp, hg_env.hpp, hydragen_serve.cpp, hydragen_v2_core_test.cpp, docs/reports/report-m9b-basinkv.md. Phase 1 spec carries: H0 /var/tmp/hydragen-m9b/build-m9b-tests canonical flags T=16, G1/G2, B0 on b076e979 (prior baselines superseded) incl C4 rep-spread recording + NEW async=0 parity bank seed (2-boot byte-identical hard gate), R1 basin_ckpt_refused census + what BasinKvHostArena (basin_kv.hpp:42) already does, R2 livelock repro attempt, R3 128K canary 5/5 + 4 post-error QA canaries, R4 C4x64K host-RAM baseline + warm reuse %. HOLD at Phase 1 package for Phase 2 GO. Counter 400.

<!-- entry:end -->

---

<!-- entry:start id=entry-550 label=§550 -->
<a id="entry-550"></a>
## §550 — M9-A FULLY CLOSED (merge-chain worker ctx_bf6f84243bca succeeded+released; Architect notified msg_40b41d9d8246) + M9-B PRE-REG BOARDED msg_ec157a4604d

a: source survey on b076e979 before drafting (M9-A lesson applied): basin_kv.hpp/.cpp + state_io_service.hpp/.cpp exist BasinKvHostArena at basin_kv.hpp:42 (v0.1.x partial pool - Phase 1 must census what already works); card line refs v0.1.0-era shifted - basin_spilled>0 ck refusal now hydragen_serve.cpp:812, basin_ckpt_refused bump :1434, spill bookkeeping :509-514/:879-894/:1940. SCOPE FLAG A: item 3 cublasCreate site is bulk_prefill.cpp:1512 (M9-A-forbidden file) AND hydragen_serve.cpp:2351 already carries §472 fix 3 (non-headroom bulk_open failure not retried into loop) - v0.1.0 livelock evidence (26,389 SIO RESTORE FAIL branch=alloc, 26,385 cublasCreate at 0 MiB) predates it, so Phase 1 R2 must attempt live repro on b076e979 BEFORE arming item 3; if no repro item 3 shrinks to audit+unit guards+direct-spill half. SCOPE FLAG B: evict_cached + VramPool::release_free live in strata core - pre-name files or restrict items 3/4 to call sites (ITEM 1c precedent). hydragen_v2_core_test.cpp:8035 already has SIO RESTORE FAIL branch=alloc unit scenario. PRE-REG SHAPE: baseline B0 re-measured on b076e979 (all prior B0 numbers superseded by M9-A correctness merge); Phase 1 H0 /var/tmp/hydragen-m9b/build-m9b-tests + G1/G2 + B0 + R1 basin_ckpt_refused census + R2 livelock repro + R3 128K canary 5/5 + post-error canaries + R4 C4x64K host-RAM baseline; Phase 2 B1-B4 default-OFF HG_M9B_* one-commit-per-item + batch gates + HOLD line-by-line; live arms card kill bars verbatim (bit-exact parity async=0, >=3x RAM savings, >95 pct warm reuse, 0 livelock, 128K canary 5/5, C16 stretch guarded); authorized set basin_kv/state_io_service/hydragen_serve/hg_env/core_test/report, open question on bulk_prefill.cpp + VramPool files. Counter 399.

<!-- entry:end -->

---

<!-- entry:start id=entry-549 label=§549 -->
<a id="entry-549"></a>
## §549 — M9-A CORRECTNESS-ONLY MERGE LANDED, COORD-VERIFIED FROM ORIGIN (merge-chain worker ctx_bf6f84243bca succeeded, released)

**main 664e667f -> b076e9790936b353930c0c480be6eb35409dd1b5** (--no-ff merge of feat/m9a-correctness-v020-373 tip 222c9bee = 8 cherry-picked correctness commits D0 0d2d0595, D7 5237ee81, A-GI c51e629b+34ad7ee5+d1c7ae78, ITEM 1c bc4103ab+2424c3ad+9bd88794 + report 144782cf/222c9bee with archived-levers note). COORD VERIFICATION: git diff 664e667f..origin/main engine-side banned-symbol scan = ZERO hits (HG_M9A_PF_CHUNK/GDN_FUSE/TTFT_OPT, gdn_wab, bulk_close_buffers_only, tier_restore_deferred, df_taps_cap, f32_to_f16_bf16_bulk, v2_ckpt_block_fits, test_m9a_ckpt_free_reuse, ck_bulk_end_pending); 10 files +1007/-41; origin lane branch gone, exp/m9a-prefill-levers @ 94f18e55 kept; bundle C:/DevOps/HydraGen-archive/548-prune/m9a-lane-548.bundle 43,254,989 B on disk; m9a worktree removed, m9a-corr kept on main. Re-gates strict zero-fail on 222c9bee: W1-Rel rc=0; ms01 T=16 canonical build WINDOW_MAX_T=16 asserted serve md5 03eb36fa07b97457642df07bee22fff8; G1 exact set {cuda_spill_guard ple_parity} RC=0 unit r1=r2=0 rep-diff 0; G2 8/8 banks 8c14097c/5994c3dc PASS. ms01 hydragen-sync180 ff-synced to b076e979. INCIDENT disclosed and clean: first chain launch fetched range bundle with HEAD refspec (range bundles do not carry HEAD) -> tree stayed 664e667f and ninja began building main bytes; killed, wiped build dir, added fetch + tip-equality asserts (expected 222c9bee), re-ran; ALL reported gate results from corrected run only, no GPU leg on wrong bytes. main now carries D0 UAF fix + A-GI producer fix + hg_query_take sweep + ExpertCache six-site consume = shipped-defect fixes live. NEXT: M9-B (Card 4) pre-registration table to Architect. Counter 398.

<!-- entry:end -->

---

<!-- entry:start id=entry-548 label=§548 -->
<a id="entry-548"></a>
## §548 — M9-A CLOSEOUT RULING EXECUTING (Architect msg_8e50e5f264b8)

ship CORRECTNESS-ONLY set to main, zero dead lever code on main; full lane archived exp/m9a-prefill-levers @ 94f18e55 (coord pushed); four perf levers banked as Closed Negatives in roadmap §2 (A-P1 PF_CHUNK_OPT wash +0.3 s 2K cost confirming §336-B1 pf_fring dominance even at 2K; A-P1 STRETCH=8192 regression PRIME 1973.9->1808.8 -8.4 pct TTFT +9.1 pct; A-P2.3 GDN_FUSE +0.28 pct under bar; A-P3 TTFT_OPT -0.05 pct wash, deferred-checkpoint variant caught pre-ship §542) + C=4 MEASUREMENT LAW (combination claims must exceed control rep-to-rep spread, 78.20-85.99 = 7.8 pct here). MERGE CHAIN dispatched ctx_bf6f84243bca / task_b67fe5f03c0e (worktree m9a-corr, branch feat/m9a-correctness-v020-373 from 664e667f): cherry-picks 0d2d0595 D0, 5237ee81 D7, c51e629b+34ad7ee5+d1c7ae78 A-GI, bc4103ab+2424c3ad+9bd88794 ITEM 1c, report final state + archived-levers note; SKIP 87df851a/d4ebac49/2f67ea1c/b893bcea/16ce7518; HARD diff gate zero HG_M9A_* symbols (p.gdn_wab, bulk_close_buffers_only, tier_restore_deferred, df_taps_cap, f32_to_f16_bf16_bulk, v2_ckpt_block_fits, test_m9a_ckpt_free_reuse, ck_bulk_end_pending); re-gate x4 strict zero-fail (W1-Rel, ms01 T=16 canonical build /var/tmp/hydragen-m9a-corr/build-m9acorr-tests md5s append-only, G1 exact set, G2 8/8 banks r1==r2); PRE-AUTHORIZED on zero-fail: --no-ff merge main + push + ff-sync ms01 + bundle C:/DevOps/HydraGen-archive/548-prune/m9a-lane-548.bundle + prune feat/m9a-prefill-v020-373 origin+local + m9a worktree. NEXT after merge lands: M9-B (Card 4 BasinKV E2E dedup + >24K checkpointing/StateIOService restore) pre-registration table; owner-banked sequencing: v0.2.1 (CUDA Graph Conditional IF(n_misses>0) + cuStreamWaitValue32) ahead of v0.3.0. Counter 397.

<!-- entry:end -->

---

<!-- entry:start id=entry-547 label=§547 -->
<a id="entry-547"></a>
## §547 — M9-A LIVE BOARD COMPLETE ZERO PERF WINNERS, escalation msg_515290007da7 (frozen afb2e7254ed5126701498120a84f5fef @ 9bd88794 md5 stable all 15 legs; la

ne tip 94f18e55 docs-only 187-line Phase-3 report coord-verified; rig idle): PERF1 shipped-async: q0 8492.0 ms/1973.9 tps PRIME; q1a PF_CHUNK_OPT 8481.0/1976.5 wash +0.3 s 2K-standalone cost; q1b STRETCH=8192 9267.0/1808.8 MEASURED REGRESSION TTFT +9.1 pct prefill -8.4 pct needles 12/12; q2 GDN_FUSE 8469.0/1979.4 = -0.27 pct TTFT +0.28 pct tps under +0.5 bar; q3 TTFT_OPT 8488.0/1974.8 -0.05 pct WASH warm turn2 7570 tok 1.7 s flood conc8 errs [] C4 82.60/80.42/75.97 VRAM 11715. PARITY1 async=0 greedy 4x8192 MAXNEW=32: seven legs ALL identical sha ecf23bde38df9086eb6d3f1d4b098ecec6a4044272bb226ae762936d1efb564f, z1a/z1b/z2/z3 vs z0 PASS, self-repro z0==z0b z1b==z1bb PASS, WARM-TURN ADOPTION z0 vs z3 PASS turn2 sha 7ef6bfbb72940a2e83df364d12130e69574665c1203c3bcfa091d9873203fef6 = A-P3 corruption scenario byte-matches baseline. COMBO1 C4 medians: w0 control 81.59 (spread 78.20-85.99), w1 GDN+TTFT 78.27, w2 all-three 85.87 - all inside control rep spread, no combination claim supportable; 128K BasinKV every boot needles to 123,083 tok. SAFETY all-zero on 15 legs incl clearing+400 lines residency=ON; amended A-GI clause met, probe-leg breadcrumb disclosed literally. COORD LEAN boarded: (1) ship correctness set D0+D7+A-GI producer fix+hg_query_take sweep+ITEM 1c six-site consume+unit arms (fix shipped defects, measured neutral); (2) close 4 perf levers default-OFF + bank C4 rep-spread law (combination claims must exceed control rep-to-rep spread, 7.8 pct here); (3) follow-up entry w/ line-level correction (refills :158/:255, shrinks :662/:663, failures :354/:756 tier-live-0 hit 43.55-49.33 pct, 0 shrinks in G2 legs) + unconfirmed static: bulk_prefill :951/:996/:1065 return false on fill failure, tier_borrowed_ cleared only at :1006 success path -> failed refill leaves it set; (4) worker harness self-fixes disclosed (stale server.py wrapper held port 8181 lost 726 s -> pre-boot port-free check; mid-board combo1+w0 = harness not engine). Worker holding, nothing merged. Counter 396.

<!-- entry:end -->

---

<!-- entry:start id=entry-546 label=§546 -->
<a id="entry-546"></a>
## §546 — AMENDED A-GI CLAUSE RATIFIED, ITEM 1d SKIPPED, FULL LIVE BOARD GO (Architect msg_4b042c80b955, relayed msg_1f3f2d31757d)

frozen binary afb2e7254ed5126701498120a84f5fef @ 9bd88794 unchanged. AMENDED ACCEPTANCE: 8/8 HTTP 200 + gather_indexer_failed=0 + stale=0; ZERO 'v2k ... clearing an error' lines on every shipped residency=ON leg (assert 0 across ALL perf/parity legs); on --no-residency post-shrink probe leg clearing lines strictly attributable to the named bulk_close post-shrink follow-up defect are logged and permitted never masked. THIRD BREADCRUMB folded into roadmap follow-up: first post-shrink bulk_close failure -> next gather inherits pre=1 (third producer unlocatable statically, instrumentation skipped) + tier_borrowed_ stays set after fill_expert_tier returns false. BOARD: A-P1 (a) PF_CHUNK_OPT=1 2K-standalone + 8K/16K PRIME same-shape; (b) + STRETCH=8192 PRIME + 12/12 needles + 2-boot self-repro + quality sanity; A-P2.3 GDN_FUSE=1 PRIME+8K same-shape; A-P3 TTFT_OPT=1 C1/C4 TTFT + warm multi-turn adoption + 0 leaks + parity; combined winners -> C4 sustained + 128K BasinKV + flood guards; HG_RES_ASYNC=0 parity legs / async=1 perf legs; HOLD at breakdown table. Worker had tried to pre-start the board before the ruling (msg_3fa6484fd4c8) - corrected to hold (msg_ddc1a15aa3ae), now GO. Counter 395.

<!-- entry:end -->

---

<!-- entry:start id=entry-545 label=§545 -->
<a id="entry-545"></a>
## §545 — ITEM 1c LANDED+GATED, A-GI CLAUSE STILL FAILS ONE LINE - clause-satisfaction vs ITEM 1d ruling boarded msg_5a1332d51592 (worker held msg_94e5caed78a9,

board stopped pre-perf, rig clean): ITEM 1c = bc4103ab consume at all six ExpertCache failure sites (fill_slot, fill_slot_blocking, fill_slot_queued, fill_slot_queued_parts, sync_queued, verify_slot; success paths untouched) + 2424c3ad/9bd88794 unit-clause corrections (worker self-disclosed: first clause asserted fill_slot rejects bogus cudaStream_t (void*)1 but cudaMemcpyAsync ACCEPTED it and enqueued; replacement injects HostToDevice copy with device-address source -> code 1 matching production; no failure injected into async siblings because any async fault could poison the context). Gates on ITEM 1c binary afb2e7254ed5126701498120a84f5fef @ 9bd88794: G1 PASS exact set RC=0 unit rep-diff 0; G2 8/8 banks r1==r2; W1-Rel BUILD OK exe md5 2f2c930b (LAW NOTED: Windows exe md5 moves across rebuilds of identical sources - W1-Rel is compile/link check not byte identity). A-GI frozen ITEM 1c: 8/8 200 gather_indexer_failed=0 stale=0 400 GONE; one clearing line per leg persists (serve-i1-hit1.log:355, serve-i2-hit0.log:355). NARROWING: two bulk_close failures per leg, clearing count tracks gather-after-failure not failure count; consume proven in isolation; model_core.cpp:346 returns before cudaDeviceSynchronize :353; all ExpertCache paths consume; a THIRD producer re-sets thread code between failure and next gather, unlocatable statically - ITEM 1d = hg_query_take instrumentation pass over post-failure path. COORD LEAN: amended satisfaction (purpose was anti-masking; wrapper prints never masks, gather never convicted, 8/8 200, stale=0, surviving line = breadcrumb on named follow-up path never hit by shipped posture - 'shrank expert tier' 2/leg A-GI vs 0/8 G2 legs), fold third-producer hunt into follow-up lane with forensics (2 refills OK pre-shrink 1175 slots/100 ms; every post-shrink bulk_close fails at first fill 2.3 ms tier-live-again 0; wave census finish error while client 200). If approved: freeze afb2e725 @ 9bd88794, relaunch from perf1. Counter 394.

<!-- entry:end -->

---

<!-- entry:start id=entry-544 label=§544 -->
<a id="entry-544"></a>
## §544 — ITEM 1c APPROVED ALL FOUR POINTS (Architect msg_233b68388cb3, GO relayed msg_fb0b5ffb649c)

(1) authorized set EXPANDED to engine/src/core/expert_cache.cpp strictly for error-consume hygiene: (void) cudaGetLastError() after formatting err in fill_slot_blocking :947-950 + same consume in siblings fill_slot/fill_slot_queued/fill_slot_queued_parts/sync_queued/verify_slot :900-1034 + regression check in test_m9a_agi_gather_hygiene; strata_core not kernels/prefill so slow_kernel skip valid; re-run G1 + toggle-OFF G2 + W1-Rel on ITEM 1c binary. (2) A-GI re-run on ITEM 1c: 8/8 200 + gather_indexer_failed=0 + 0 clearing lines. (3) SINGLE frozen ITEM 1c binary for ALL perf/parity legs (md5 appended MD5S.txt). (4) NAMED FOLLOW-UP banked in roadmap: --no-residency bulk_close failure - fill_expert_tier OK 2/2 before vram_guard shrink 3792->3597 (serve-i1-hit1.log:156,253) then fill_slot_blocking invalid-argument on EVERY bulk_close after shrink (:352,:450) decode hit 46-52 pct; suspect shrink_segments vs off_[]/mapped_bytes_/layer_lo_ boundary interaction on --no-residency restore path after VMM shrink; shipped residency=ON never hits it. Sequence: ITEM 1c -> re-gate -> A-GI re-verify -> full board (A-P1 2K-standalone+PRIME+STRETCH window-shape, A-P2.3, A-P3 TTFT+warm adoption check, combined -> C4+128K+flood) -> HOLD at breakdown. Counter 393.

<!-- entry:end -->

---

<!-- entry:start id=entry-543 label=§543 -->
<a id="entry-543"></a>
## §543 — M9-A LIVE BOARD PAUSED AT A-GI CLAUSE FAIL (worker ctx_b98cdefa2837 stopped correctly, zero perf legs burned; ITEM 1c ruling boarded msg_3793d85b4eca,

worker held msg_0445e5e25ff0): A-P3 fix commit 16ce7518 landed (ck_bulk_end_pending removed, end_slot tier_restore flush, hydragen_serve.cpp only), T=16 rebuild md5 4580e4db8c808d9980c41b8732043061 appended, G2 toggle-OFF re-verified 8/8 banks r1==r2, W1-Rel build running. A-GI 400 GONE: 8/8 slots HTTP 200 gather_indexer_failed=0 instrument stale=0. BUT zero-clearing-lines clause fails: one pair per leg verbatim serve-i1-hit1.log:354-355 'bulk_close failed: ModelCore::fill_expert_tier: ExpertCache::fill_slot_blocking: invalid argument' + 'v2k idx_gather_f16: clearing an error this launch did not cause: pre=1' (same at serve-i2-hit0.log:354-355). SECOND PRODUCER: expert_cache.cpp:945-950 fill_slot_blocking cudaMemcpy failure path formats cudaGetErrorString and returns false WITHOUT consuming thread last-error -> next launch inherits code 1 (missing consume readable in source; whether cudaMemcpy returned own vs earlier async error UNCONFIRMED - sync calls report pending async errors, no wrapper printed before). DISCRIMINATOR: pair ONLY in A-GI probe posture (--no-residency --no-prefix-cache --residency-swaps 0 --batch 4); all 8 G2 legs residency-on bulk_close failed=0 clearing=0; shipped-path defect predates M9-A. WORKER PROPOSAL ITEM 1c: one-line consume in failure path (same law as ITEM 1b print-never-mask) + audit fill_slot_queued/siblings + unit arm; REQUIRES authorized-set expansion into engine/src/core/expert_cache.cpp (strata core). COORD LEAN: land on lane, re-run A-GI leg on ITEM 1c md5, ALL perf/parity legs on single ITEM 1c frozen binary (never mix binaries in one board); plus asked whether underlying bulk_close failure under --no-residency posture gets named follow-up entry (consume != tier refill success). Worker self-fixes disclosed: system python3 lacks regex -> live venv; cmd quoting lost first W1-Rel launch. Rig idle lock free. Counter 392.

<!-- entry:end -->

---

<!-- entry:start id=entry-542 label=§542 -->
<a id="entry-542"></a>
## §542 — M9-A PHASE 2 LINE-BY-LINE REVIEW (all 1,203 engine diff lines, msg_1108b1f9968e)

A-GI APPROVED option (a) no scope expansion - review verified 34ad7ee5 found the TRUE upstream producer inside authorized set: composition.cpp:3654 fetch() calls cudaEventElapsedTime on un-waited ev_hit_b_ -> cudaErrorInvalidValue across overlapped layers leaving code 1 pending in thread-local slot; hg_query_take wraps every tolerated probe across composition/bulk_prefill/hydragen_serve; v2k take_inherited PRINTS inherited errors to stderr (no masking), launch_ok still convicts real failures; follow-up producer hunt ONLY if 'v2k ... clearing an error this launch did not cause' appears in live arm logs. A-P2.3 APPROVED clean (f32_to_f16_bf16_bulk, reusable p.gdn_wab freed in bulk_free_buffers, stacked 2*HV gemm_bf16). A-P1 approved no-code-change DESIGN NOTE: bulk_prefill.cpp:506-519 raises pf_fused_min_rows_ inside bulk_open(max_rows) so min_rows=3072 engages only when whole pass max_rows<3072 (standalone <3K prompts); 8K/16K PRIME remainder still pf_fring; no pf_plan_buffers mid-pass rewrite now; live arms must measure BOTH 2K standalone AND 8K/16K PRIME + HG_M9A_PF_CHUNK_STRETCH=8192 (window-shape grading). A-P3 CRITICAL BUG CAUGHT BY REVIEW: silent multi-turn checkpoint corruption - ck_bulk_end_pending defers ck_save(E,r,'bulk-end') from :2694 (r.pos==boundary) to :4333 AFTER run_window executes cell boundary + Token-1 flush, so ck_save_body snapshots MUTATED state at pos_next=boundary+1 filed under the boundary key -> warm turns restore wrong state and re-feed the token; plus under shipped HG_STATE_IO=1 the :2694 save is ALREADY async (:1369-1375). REQUIRED: remove Slot::ck_bulk_end_pending entirely, keep ck_save at :2694; keep verified-clean parts (a) ckpt_free reuse (b) cached pinned df_host_taps (c) bulk_close_buffers_only + deferred tier_restore. MINOR: flush E.tier_restore_deferred in end_slot() when no active slots remain (cancel/short-next-prompt leak), 3 lines. PRE-AUTHORIZED SEQUENCE relayed msg_d2e4fd8bf637: fix commit (hydragen_serve.cpp only) -> rebuild serve T=16 + Windows W1-Rel check (core_test untouched, G1 not re-run) -> toggle-OFF G2 re-verify -> freeze -> live board (A-GI 200-verification + zero clearing-lines stderr; A-P1 2K-standalone + PRIME same-shape + stretch window-shape; A-P2.3 PRIME+8K same-shape; A-P3 C1/C4 TTFT + warm multi-turn adoption check + 0 leaks; combined winners -> C4 sustained + 128K + flood guards) -> HOLD at breakdown table. Counter 391.

<!-- entry:end -->

---

<!-- entry:start id=entry-541 label=§541 -->
<a id="entry-541"></a>
## §541 — M9-A PHASE 2 OFFLINE IMPL COMPLETE, HOLD BOARD msg_5a3fafac3cd7 (worker ctx_feb6cfc1598c held not released; lane @ be866542 report, engine tip b893bce

a, 8 commits over 4a58c749, 9 files +934/-62 all authorized-set, coord-verified from origin): A-GI ROOT CAUSE = STALE THREAD-LOCAL CUDA ERROR (Architect's diagnostic exactly right): instrument printed pre=1(invalid-argument) post=1 stale=1 on all four streams with a WELL-FORMED gather - not a launch failure; after tolerated probes consumed their own status the 4-simultaneous probe returned HTTP 200 all four slots gather_indexer_failed=0. OPEN QUESTION boarded: fix consumes stale error at observation site; TRUE upstream producer unnamed in step_executor.cpp/residency_service.cpp OUTSIDE authorized set - coord lean (a) accept consumption fix as hygiene if review agrees no masking (gather proven well-formed, post-state 200s proven) + named follow-up lane for producer hunt; (b) expand set now. Commits: c51e629b instrument, 34ad7ee5 fix, d1c7ae78 unit-arm (test_m9a_agi_gather_hygiene), 87df851a A-P1 HG_M9A_PF_CHUNK_OPT, d4ebac49 A-P2.3 HG_M9A_GDN_FUSE, 2f67ea1c A-P3 HG_M9A_TTFT_OPT, b893bcea A-P3 safety net; all perf levers default OFF in hg_env.hpp. GATES GREEN on final tip: build-m9a2-tests T=16 md5s appended, G1 exact failing set {cuda_spill_guard, ple_parity} RC=0 both new unit arms green rep-diff 0, toggle-OFF G2 8/8 r1==r2 both banks, Windows NEW=[] GONE=[] both suites. HELD perf arms: A-P1 same-shape + stretch, A-P2.3 same-shape, A-P3 TTFT lever-on. Counter 390.

<!-- entry:end -->

---

<!-- entry:start id=entry-540 label=§540 -->
<a id="entry-540"></a>
## §540 — M9-A PHASE 2 GO (Architect msg_b76b69635eab) + DISPATCHED ctx_feb6cfc1598c / task_a71306e832fa (worktree m9a @ ce1c899f)

offline impl batch 4 items one commit each, perf toggles default OFF HG_M9A_*: (1) A-GI correctness always-ON + unit test with CRITICAL diagnostic guidance verbatim: v2k::idx_gather_f16 (v2_kernels.cu:212-218) returns cudaGetLastError()==cudaSuccess but a valid ~75-block 1D launch cannot fail launch-time on a live stream unless cudaGetLastError() was ALREADY non-zero (cudaMemcpyAsync cudaSuccess does NOT clear prior thread-local CUDA error) - instrument cudaPeekAtLastError() BEFORE + cudaGetLastError() AFTER launch with (stream_id, qi, pos, n_bid, rows_per_page, c.slot_slots, pt, arena, dense, host_idx); one targeted ms01 instrumented repro run PRE-AUTHORIZED inside Phase 2; fix TRUE upstream source, no blind clear masking. (2) A-P1 HG_M9A_PF_CHUNK_OPT per-chunk pf_fring crossover (bulk_prefill.cpp:496-535,2111) + optional PF_BORROW stretch ~8192 (stretch window-shape grading, crossover same-shape). (3) A-P2.3 HG_M9A_GDN_FUSE single-pass f32->f16+bf16 cast + stacked [wa;wb] GEMM (bulk_prefill.cpp:2406-2413, ~11.25 MiB/36 layers). (4) A-P3 HG_M9A_TTFT_OPT ckpt_free reuse :2594 + cached pinned df_host_taps :2414/2616/3061/3371 + deferred bulk-end ck_save :2608 + PF_BORROW tail refill past Token-1 flush, target -150..-250 ms C1 TTFT ckpt-restart-proven. BATCH-END: ONE Windows suite parity pass + ONE ms01 T=16 build (build-m9a2-tests, §528 flags) + G1 + toggle-OFF G2, then HOLD for line-by-line review; no perf arms until review GO. Authorized set strict engine/{include,src}/hydragen/ + report only. Counter 389.

<!-- entry:end -->

---

<!-- entry:start id=entry-539 label=§539 -->
<a id="entry-539"></a>
## §539 — M9-A PHASE 1 COMPLETE (worker_done ctx_c2dfb934bd2e, released; report ce1c899f docs-only 259 lines on lane, verified vs 5237ee81)

H0 = 5237ee81 (Commit 1) serve fb97e7229f57539b0a5521de2b92c183 sha256 66f4d973... core_test f317c245; WINDOW_MAX_T=16 verified, CMakeCache diff vs m9s = path/python/toolchain deltas + m9s-side GGML_AVX/AVX2 (m8 trees also lacked them, banks still reproduced); G1 PASS failing set exactly {cuda_spill_guard, ple_parity} RC=0 unit rep-diff 0; G2 8/8 token-identical r1==r2 vs both banks VERDICT PASS. B0 PASS: PRIME 2012.6/2010.8/1973.6 (median 2010.8), TTFT p50 C1 1482 ms C4 4132 ms, needles 12/12 at 6394 MiB, sustained C4 refused_bulk/vram/leaks 0, vram peak 11643, remainder probes 7168-row + remainder pass verbatim. SUBSTRATE (c) PROVEN: HG_RES_ASYNC=0 boots byte-identical 9cd50a70a2b147c1cc46006b9f629a2050cbeac5b09fe18eac8e8ecc11d0f57a vs 3/3 async drift hashes. A-GI REPRODUCED 16/16 on 5237ee81 (D0 did NOT fix it): 4 barrier slots x 4 probes HTTP 400 'begin_window: gather_indexer failed', preflight 200s prove 4-simultaneous dispatch is trigger, clean post-burst censuses weigh against stale-CUDA-error and FOR non-sticky launch-time rejection on race-dependent slot_tab/idx_pooled state after coalesce wave (static analysis unconfirmed; root cause needs engine instrumentation). §389 RESOLVED-BY-V0.1.1: refused_bulk 0/5 two boot censuses, zero bulk_open failure lines (v2_bulk_open_recover_once) - §389 coding item SKIPPED per pre-ruling

CLOSEOUT: roadmap substrate block gained (c) + grading law; M8 report provenance addendum pushed to exp/m8-dflash2-lane @ 0213296d (S1 3/6 drift explained, M8 stays closed). Phase 1 package boarded for Phase 2 GO. Phase 2 scope now = A-GI fix (instrumented root-cause first), A-P1, A-P2.3, A-P3 (§389 dropped resolved, P2.1/P2.2 dropped HIP-only, e684 guards only). Counter 388.

<!-- entry:end -->

---

<!-- entry:start id=entry-538 label=§538 -->
<a id="entry-538"></a>
## §538 — SUBSTRATE FINDING (c) + GRADING LAW RATIFIED (Architect msg_658376ab6c31, conditional on HG_RES_ASYNC=0 2-boot control byte-identity; relayed to worke

r msg_e661d4982014): (c) = 'Under shipped HG_RES_ASYNC=1, background residency-swap completion timing varies across boots, shifting which experts execute on GPU CUDA vs CPU AVX2 (different FP accumulation order) and flipping near-tie greedy argmax over >=192-token horizons (3/3 distinct hashes on clean H0 fb97e722). This also retro-explains M8 --draft-vocab's 3/6 hash drift (update M8 S1 exp/ provenance note; do not re-open M8).' GRADING LAW for M9-A + all future pre-registrations: deterministic parity/self-repro legs pin HG_RES_ASYNC=0; performance/serving legs (PRIME, 8K/remainder, TTFT, C=4, flood, 128K BasinKV) keep shipped async=1; 12/12 needle bar = structural pass/fail (needle FOUND per prompt) not byte-identical text under async=1. On control PASS: bank (c) in report + roadmap, B0 PASS, Stages 4-5 straight through, ONE worker_done with full Phase 1 package for Phase 2 GO. Control drifts -> --no-residency fallback -> root-cause hard stop. Counter 387.

<!-- entry:end -->

---

<!-- entry:start id=entry-537 label=§537 -->
<a id="entry-537"></a>
## §537 — M9-A CASE B CONFIRMED

identical-posture greedy regate STILL drifts (env {} both boots, binary fb97e722 md5 stable, 4-prompt temp-0 max_new-192 C1, fresh boot per rep, procs_after 0): g1 dd5a2de0 128 lines vs g2 e0387512 153 lines CONTENT-level (LaTeX blocks vs code fences, heading/order deltas, 25-line length delta); plus earlier no-lever boot ab3a973d = THREE no-lever boots THREE distinct shas. Engine censuses clean every boot (windows 1454/1503, refused/leaks/spin_wait/split_violations 0). Worker escalated instead of running the pre-ruled control (msg_7a690c57563b) - corrected msg_03085fa0b18d: HG_RES_ASYNC=0 2-boot control NOW, --no-residency fallback only if that moves, root-cause stop only if THAT drifts. Architect boarded msg_fa04f31407a0 with proposed Substrate Finding (c) wording: async residency swap makes expert GPU/CPU placement boot-varying -> FP accumulation order changes -> near-tie greedy argmax flips at >=192-token horizons; ALL cross-boot grading (self-repro, parity-vs-B0, needle text) pins HG_RES_ASYNC=0; perf/PRIME/C4 legs keep shipped async=1; 12/12 needle bar re-read as structural pass/fail per prompt under async. RETRO-EXPLAINS M8 --draft-vocab 3/6 nondeterminism; M8 B0 6/6 was fixture luck at max_tokens 128. Evidence /var/tmp/m9a-logs/live1/logs/g1.greedy.txt g2.greedy.txt regate.json g1/g2.eng.log. Counter 386.

<!-- entry:end -->

---

[Jump to latest (§586)](page-01.md#entry-586) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-01.md) · **Page 2 of 12** · [Next ›](page-03.md) · [Last »](page-12.md)
