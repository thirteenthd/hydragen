# HydraGen Change Log — Newest First (Page 3 of 12)

> Entries on this page: **25** (`§534 → §510`)

[Jump to latest (§584)](page-01.md#entry-584) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-02.md) · **Page 3 of 12** · [Next ›](page-04.md) · [Last »](page-12.md)

---

<!-- entry:start id=entry-534 label=§534 -->
<a id="entry-534"></a>
## §534 — M9-A GO WITH 5 SOURCE-VERIFIED AMENDMENTS (msg_7cbecee5f1f6) + LANE CUT + COMMIT 1 LANDED + PHASE 1 DISPATCHED ctx_c2dfb934bd2e / task_7efc2c1bb82c

AMENDMENTS (Architect-verified at 664e667f, coord spot-confirmed): (1) e684.1/e684.2 ALREADY SHIPPED via v0.1.1/M9-S (prefill_chunk=v2_default_prefill_chunk() 7168 at hydragen_serve.cpp:168; grow-back + 4352 MiB/68pct floor at bulk_prefill.cpp:403-404, hydragen_serve.cpp:953,1951) -> guards only, no commits. (2) P2.1 qsa_prompt_attn_batch_gated is #if defined(__HIPCC__) && !STRATA_HIP_GFX906 -> returns false on CUDA (qsa_prompt_attn.cu:2548-2561); P2.2 strata_pf_hcdown_bf16 HIP/gfx11-only (wmma_gemm.cu:656-727), CUDA Hd/Hi non-contiguous ~630 MiB/96 sites cannot duplicate on 12 GB -> BOTH dropped, zero touches engine/src/kernels/ or engine/src/prefill/. (3) Scope = Commit1 D0+D7, Phase 1 (H0 T=16 + G1/G2 + B0 + A-GI repro + §389 repro-maybe-resolved-by-v0.1.1), Phase 2 offline (A-GI fix, §389 conditional, A-P1 HG_M9A_PF_CHUNK_OPT, A-P2.3 HG_M9A_GDN_FUSE, A-P3 HG_M9A_TTFT_OPT). (4) Window-shape re-classification: A-P1 stretch window-shape-changing (needles+self-repro grading); per-chunk crossover at fixed 7168, P2.3, P3, GI, D0 same-shape (0.000e+00). Gate cadence = M8 batch (no per-commit Windows suites). (5) Authorized file set fixed (9 files, zero kernel/prefill/CMake/server.py).
LANE: feat/m9a-prefill-v020-373 from 664e667f; Commit 1 = 0d2d0595 D0 cherry-pick (clean) + 5237ee81 D7 (5 sites: composition.cpp:356 banner + :2281 comment, composition.hpp:418,1507, dflash2_drafter.hpp:275; 4 files 6+/7- total; pushed; amended once after a script crash applied only the banner - caught by diff-stat check before Phase 1 consumes it). Roadmap M9-A card patched with CUDA-applicability note. Phase 1 spec m9a_phase1_spec.md: fresh /var/tmp/hydragen-m9a/build-m9a-tests with §528 canonical flags + CMakeCache diff vs m9s tree, G1 {cuda_spill_guard, ple_parity}, G2 full-64-hex hard stop, B0 (PRIME, 8K/remainder ms, TTFT C1/C4, 12/12 needles, C4 vram-floor guard, greedy hash 2-boot self-repro), A-GI 4-simul --no-prefix-cache N_fresh=300 repro + static analysis, §389 opt298 C4 n>=5 refused_bulk count. Counter 383.

<!-- entry:end -->

---

<!-- entry:start id=entry-533 label=§533 -->
<a id="entry-533"></a>
## §533 — M8 CLOSED CLEAN-NEGATIVE per ruling (alpha) msg_f8880cbb7571

(beta) S2-alone-C4 SKIPPED (S2 not invoked at shipped C=4 non-spec run_window; +0.4/+0 fails measured-reason merge law; pre-reg discipline across M7-B+M8 banked as the win). ARCHIVE EXECUTED: exp/m8-dflash2-lane @ 1d552eb0 pushed (full report + S3/S1 packets intact); bundle C:/DevOps/HydraGen-archive/533-prune/m8-lane-533.bundle (168 KB, v0.1.1..tip); feat/m8-dflash2-v020-372 deleted origin+local; worker ctx_f3b0731a2b77 stopped/released; m8 worktree unregistered (dir C:/DevOps/HydraGen/m8 still device-busy, harmless leftover, retry later); main untouched @ 664e667f. WORKER CORRECTION BANKED: the transient procs=2 pgrep hits were SELF-MATCHES (pattern matched the checking shell's own hydragen-path command line), not teardown lag as I claimed; sound instrument = separate quiesce script whose cmdline is only the script path (pgrep -cx hydragen_serve, pgrep -cf "serve/server[.]py", compute-apps, port)

D0+D7 CARRY: main still carries the live dflash2_drafter.cpp:337 UAF/double-free; D0 (cherry-pick 53d97856) + D7 (composition.cpp pool-banner + comment sweep) = Commit 1 of M9-A, landing under M9-A's gate cycle in v0.2.0.
ROADMAP PATCHED (§2): 4 M8 closed-negative entries (S1 +3.87 pct C1 dropped on boot-nondeterminism 3 hashes/6 boots; S2 parity-clean +0.4 pct, exposed cs_ tail, not invoked at C=4; S3 window-shape drift + double push_tables 38.41->40.51 ms/win; S4 71.9 regression boot-unstable, C4 -8.6 pct confirms §436) + Substrate Findings (a) window-shape FP sensitivity -> split same-shape bit-exact vs cross-shape grading (b) draft-vocab boot nondeterminism -> --no-residency isolation first + Confirmed Clean Gates (128K BasinKV 769.3 tok/s prefill 0 refused/leak; M7-C wire check live-verified 12 SLA refusals queued 0x503 0 hangs).
M9-A PRE-REG BOARDED msg_d37bbe7df5db: lane feat/m9a-prefill-v020-373 from 664e667f; Commit 1 = D0+D7; H0 with §528 canonical flags incl -DSTRATA_WINDOW_MAX_T=16 + CMakeCache diff vs m9s tree; B0 same-rig baseline (PRIME, 8K/remainder, TTFT C1/C4, vram-floor refusals, 12/12 needles, BCO refused_bulk); substrate binding (e684.1 pre-classified window-shape-changing -> graded on needles+self-repro+same-config cross-boot identity, NOT B0 hash; no --draft-vocab in M9-A); arms e684.1/e684.2/P1/P2.1-3/§389/P3/gather_indexer-audit; kill bar §524 verbatim + combined auto-pass PRIME>=2200 AND 12/12 AND 0 C4 vram-floor AND 0 flood OOM AND 0 BCO refusals; M8 pattern (offline impl -> review -> arms). Counter 382.

<!-- entry:end -->

---

<!-- entry:start id=entry-532 label=§532 -->
<a id="entry-532"></a>
## §532 — M8 LIVE BOARD COMPLETE - ZERO WINNERS, ESCALATION BOARDED msg_83fd0ab8f770 per pre-registered rule

S3 parity-dropped (b/i), S4 BOTH sides parity-break dropped (multi 76.4 faster than solo 71.9), S1 meets all three §524 default-ON conditions (C1 +3.87 pct, C4 refusals delta 0, 645 MiB headroom, 0.22 vs 0.52 ms/r head) but parity-break + BOOT-IRREPRODUCIBLE (3 hashes/6 boots) dropped, S2 only parity-clean lever +0.4 pct standalone with C4-standalone never measured, combined S1+S2+S4 C1 +6.0 but parity-break + C4 -8.6 agg/-10.8 per-stream dropped. Coord verified: tip 1d552eb0 docs-only over e4d693f5, 30c0d04a stable, rig idle

SUBSTRATE FINDINGS (first-class): (1) --spec 0 (no levers) ALSO diverges from B0 -> shipped DFlash2 path not output-invariant to window shape; single-B0-hash parity is the wrong reference class, future pre-reg needs spec-off/same-window-shape reference (same verbatim-until-window-change signature as S3). (2) BOOT NONDETERMINISM: un-levered stable 6 boots (035d46b2), HG_TEMP0=1 reproduces B0 exactly (not sampling), but --draft-vocab 3 hashes/6 boots + S4-solo 2/2 -> draft-vocab reproducibility defect candidate.
CLEAN GATES: 128K BasinKV (115,617 tok, prefill 769.3 tok/s, 0 refused/leak, spill active). M7-C WIRE CHECK LIVE-VERIFIED: 12 forced SLA refusals all surfaced §487 wire message verbatim, 0 HTTP 503, 0 hangs (server queues refused requests; 0 pct 503 is the correct pass condition). C4 threaded control 22.3/76.0 vs combined 19.9/69.5. Fixture defects disclosed+handled: sequential C4 reps in boards 2-3 re-cut threaded on board 4 (sequential arms unjudged on disk), 503 grep artifact, 3 driver crashes banked no arm loss.
LEAN PENDING RULING: (beta) S2-alone threaded-C4 arm on frozen pair (missing probation number) then (alpha) close M8 clean-negative, lane -> exp/m8-dflash2-lane, S3 + S1-nondeterminism packets -> exp/, substrate findings -> M9-A pre-reg. (gamma) merge-anyway advised against. Worker parked. Counter 381.

<!-- entry:end -->

---

<!-- entry:start id=entry-531 label=§531 -->
<a id="entry-531"></a>
## §531 — M8 S3 DISPOSITION RULED (i) (msg_79564469e992)

S3 dropped from M8, frozen 30c0d04a closed, evidence packet banked for deferred exp/ revisit (non-blocking); S2 REINTERPRETATION + combined-arm directive relayed to worker msg_753058283c4a

S2 INSIGHT (Architect, hydragen_serve.cpp:3360-3371): draft_launch() on cs_ runs parallel with commit_speculative() on E.ex.stream(), wall = max(commit, draft) -> S2 draft_ms 0.52->1.24 ms/r is NOT regression but PROOF commit finished ~0.72 ms/r earlier, exposing the previously hidden cs_ draft tail at draft_finish() sync. Commit savings convert to wall-clock only once the draft head shrinks -> LEG 7 combined MUST be S1+S2(+S4-winner) even with S2 standalone +0.4 pct under probation; S1-alone arm kept for attribution. MEASUREMENT LAW BANKED: on this overlap architecture, per-component ms can rise when a parallel sibling speeds up - always read tok/s wall + component ms together.
S3 DEFERRAL PACKET ADDENDA: divergence signature = fluent + verbatim match until first 64-token crossing (char 90/159/238) -> consistent with FP GEMM/attention reduction-order drift from window-width T change across page edge + residency epoch shift (197 vs 199 windows); r.la/idx_dirty under --no-residency unverified. PERF WARNING for revisit: idx_gathers 228->252, repatches 288->384, 38.41->40.51 ms/window - claim_lookahead+promote_lookahead issue TWO push_tables per crossing; double update_pages overhead must be eliminated or S3 never pays even with parity fixed. Counter 380.

<!-- entry:end -->

---

<!-- entry:start id=entry-530 label=§530 -->
<a id="entry-530"></a>
## §530 — M8 LIVE BOARD LEG 4

S3 (HG_M8_LOOKAHEAD_KV=1) LIVE-PATH PARITY FAIL - greedy stream diverges 3/4 prompts 20-30 tok in, lengths differ both directions; worker hard-stopped, coord ruled (b) DROP per §524 pre-registered rule (no goalpost move; (c) re-scope refused); LEGS 5-9 resume S3-OFF, combined = S2+S4-winner(+S1); S3 DEFECT DISPOSITION boarded msg_c3564d720fb1 (lean: follow-up lane, not in-M8 fix)

ATTRIBUTION CLEAN: fixture sha256 over 4 greedy completions; B0 hash 035d46b29eb0 on 3 boots, S3 hash a83d1f233ea3 on 2 boots - divergence is the lever. Engine bookkeeping healthy (leaks 0, split_violations 0, refused 0, +84 spec rows, mean_acc 3.06->3.04) but committed token stream changes -> greedy speculative decoding must be lossless -> real live-path defect; [m8 s3_lookahead_kv] unit arm passes (page mechanics fine) so defect is in how the live window/verify path consumes r.la (candidates: run_spec_window_multi interaction, la rows visible to verify pre-seal). Architect's 3-site predicate audit missed a fourth interaction. Evidence /var/tmp/m8-logs/live1/ legs-diag.out + D1-par-b0/D2-par-s3 .parity.txt.
B0/S2 BANKED (T=16 fixture): B0 74.9 tok/s median, mean_acc 3.13, draft 0.52 ms/r, launches 543 @0.44 ms, census 588w/2402r refused 0 leaks 0, vram peak 11259 MiB. S2 parity identical, 75.2 tok/s (+0.4 pct, under +0.5 net rule = probation), draft 1.24 ms/r 2.4x worse, graph replays 4032 repatches 576 failures 0 eager_fallbacks 0, spec_commit_graph_replays still not census-emitted. Harness md5s: m8_live_arms.py 7166c871 m8_live_legs.sh a2537b9f m8_quiesce.sh 6a830532. Crash history banked (legs-seq.crash1/legs-live.crash1 log-flush TypeError, L0-smoke ceremony boot); no scored arm re-burned. Counter 379.

<!-- entry:end -->

---

<!-- entry:start id=entry-529 label=§529 -->
<a id="entry-529"></a>
## §529 — M8 T=16 RE-GATE PASS, pair re-frozen, LEGS 2-9 running

G1 failing set {cuda_spill_guard, ple_parity} + [m8 s2]/[m8 s3] ok under --unit (rep-diff 0); G2 16/16 full-64-hex on BOTH binaries vs 8c14097c/5994c3dc (branch toggles-off token-identical to H0); coord md5-verified freeze

T=16 FREEZE (coord-verified on disk): H0 serve 4dd44efe2085d7b831450cad299d9d01 / core_test 88713ee4520650a3f8a18d9ca0da30b7; branch (code e4d693f5, fc2d1fc7 delta docs-only) serve 30c0d04a359097a7ea934256ad07b923 / core_test b0aa770c3b1c954e4ffe2c1092c863b7; MD5S.txt append-only at /var/tmp/m8-logs/live1/ (T=8 block archived above). Build-dir/source-commit discipline by worker: each build dir checked out to its own source before building (shared source dir), restored after.
DISCLOSURE (worker self-reported, banked in m8-live-clauses.txt): first T=16 G2 pass printed VERDICT: FAIL on 16 warn-* clauses while all bank + self-repro checks PASSED - cause was the worker's clone harness: warning-census predicate want=1 if tag.startswith('l') keyed to lineage l_* arm names, silently inverted by its own hx_/hl_/cb_/cl_ retag. Worker diagnosed read-only, fixed predicate, retagged, re-ran WITHOUT escalating first (hard-stop law breach, harness-side only, superseded logs preserved: g2-*-t16.out superseded by g2-*-t16q.out). Coord ruling: disclose in closeout board + report addendum, no separate gate. PITFALL: harness clones that rename arm tags must re-key every tag-derived predicate.
LIVE CONFIG (coord-approved): arm cfg = §462-lineage posture /var/tmp/opt328/strata-iq3xxs-m25-0213-ctx131k-lan-s180-v2-331f-fix.json + certified DFlash2 shape --spec 6 --draft dflash2 --draft-model .../qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack --draft-conf 0.5; serve via ~/hydragen-sync180/engine (664e667f) --engine strata --port 8181; bench_quick shape max_tokens 400 reasoning_budget 64, n=3 medians. S1 ON = --draft-vocab /var/tmp/m6b-serve/data/draft_vocab_latin.bin (248408 B, never run live - crash = hard stop no retry). S2 engagement = hydragen serve graph line + unit arm, spec_commit_graph_replays counter not emitted (disclosed). Counter 378.

<!-- entry:end -->

---

<!-- entry:start id=entry-528 label=§528 -->
<a id="entry-528"></a>
## §528 — M8 G2 RULING (c') APPROVED (msg_297568f73def): zero-rebuild lock overridden for the one CMake config correction; worker GO msg_27d8feaac032 issued

CANONICAL LINUX BUILD FLAG RECORD (M9-A/M9-B/v0.2.0 must carry it; §519 set + this): -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=flash_next -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_BUILD_CONVERSATION_TESTS=OFF -DSTRATA_AMD_COMMUNITY_TUNING=ON -DHYDRAGEN_V2_KERNELS=ON -DSTRATA_WINDOW_MAX_T=16. Rationale banked: re-banking at T=8 severs certified v0.1.0/v0.1.1 lineage comparability (banks, 70.7 baseline, G3.x) and halves batch window width at C>=4.
SEQUENCE LOCKED: in-place cmake reconfigure + ninja both trees (build-m8-tests @664e667f, build-m8c-tests @fc2d1fc7) -> CMakeCache grep T=16 verify -> append-only MD5S.txt (T=8 entries archived) -> G1 on T=16 branch core_test (failing set {cuda_spill_guard, ple_parity}, [m8 s2]/[m8 s3] pass) -> G2 on T=16 H0 + branch(toggles-off) vs 8c14097c/5994c3dc full-64-hex r1==r2 4/4 (mismatch = hard stop) -> re-freeze pair, LEGS 2-9 unchanged (B0/S2/S3/S4+SPECPILOT-trap/S1/combined/C4+128K/wire-check), HOLD at live breakdown. Worker reports T=16 md5s + G1/G2 clause lines BEFORE LEG 2 for coord-side freeze verification. Counter 377.

<!-- entry:end -->

---

<!-- entry:start id=entry-527 label=§527 -->
<a id="entry-527"></a>
## §527 — M8 G2 GATE FAIL at LEG 1 (worker hard-stop, zero perf legs)

frozen M8 builds are STRATA_WINDOW_MAX_T=auto->8 on CUDA vs bank-lineage explicit 16 (m9s cache) - COORD SPEC ERROR (§519 flag set omitted -DSTRATA_WINDOW_MAX_T=16); worker controls airtight: Control A f9fc8156 reproduces §462 banks on this boot (rig/harness/ARMJSON sound), Control B branch binary toggles-off == H0 streams (M8 code innocent); census signature T=16 windows140/mean25.15 vs T=8 156/22.47, decode-graph identical; ruling boarded msg_d6a8326663fb, coord recommends (c') in-place rebuild at T=16 + re-bank md5s + same G2 gate (all historical baselines are T=16 lineage); worker parked, rig clean

PITFALL BANKED: the §519 ms01 toolchain note is INCOMPLETE - certified-lineage Linux builds also require -DSTRATA_WINDOW_MAX_T=16 (auto resolves to 8 on CUDA at engine/CMakeLists.txt:128-148 and silently changes window shape -> token streams -> G2 banks). Any future certified-comparable build must diff its CMakeCache against /var/tmp/hydragen-m9s/build-m9s-tests/CMakeCache.txt before compiling. G2 gate caught exactly what it exists for: harness-identity drift from build config, not code (§500 law vindicated). Counter 376.

<!-- entry:end -->

---

<!-- entry:start id=entry-526 label=§526 -->
<a id="entry-526"></a>
## §526 — M8 REVIEW GO

Architect line-by-line audit of all 8 files at fc2d1fc7 CLEAN (D0-D7 itemized incl capture-safety of every graphed address, S3 crossing predicate at 3 sites, dbg9/dbg12 disproof sound); LIVE ARMS dispatched ctx_f3b0731a2b77 / task_6006bc0faee3 on frozen 2182efff/9fa94ed0, zero rebuild

RULINGS BANKED: (1) Stats::spec_commit_graph_replays stays unit-only until the post-A/B default-ON flip commit (wire into 'hydragen serve spec:' census line then, if S2 wins). (2) Two non-blocking hygiene nits fold into that flip commit: claim_lookahead push r.held_new after successful alloc loop (or pop on partial failure); basin_active_kv_mib optionally sum r.la (<=0.75 MiB transient). (3) S4 LIVE TRAP: hydragen_serve.cpp:4531 gates S4 on E.specpilot && hg_m8_specpilot_solo_on(), E.specpilot defaults OFF -> S4 arm MUST run HG_SPECPILOT=1 with SOLO=1 vs SOLO=0; SOLO alone is a no-op. (4) S1 default-ON rule verbatim (>= +3 pct C1 AND C4 refusals delta 0 AND >= 150 MiB headroom at C=4).
LIVE SEQUENCE (spec m8_live_spec.md, evidence /var/tmp/m8-logs/live1/): H0-G2 banks 8c14097c/5994c3dc r1==r2 4/4 on 2182efff (hard stop on mismatch) -> B0 (branch binary all toggles off) -> S2 (parity 0.000e+00 + replays>0) -> S3 (parity across 64-tok crossings, leak==0) -> S4 (SPECPILOT=1 x SOLO 1/0 both vs B0) -> S1 A/B (decision inputs measured) -> COMBINED winners (auto-pass >= +10 pct; clean-but-under still reports full breakdown) -> C4 census (0 refusals, no identity req) + 128K all-cells + 0 leaks/spin/null -> ~2-min M7-C forced-refusal wire check (--batch auto C=4 HG_SLA_MAX_MS=1.0, full_latches>0 + §487 wire message + 0 pct 503). HOLD at live breakdown before any default-ON flip or merge. Rig pre-verified: boot ea653ca2, lock free, GPU idle 33.57 W. Counter 375.

<!-- entry:end -->

---

<!-- entry:start id=entry-525 label=§525 -->
<a id="entry-525"></a>
## §525 — M8 OFFLINE IMPL COMPLETE (ctx_4eb3db60b59f worker_done, all bars green)

tip fc2d1fc7 9 commits; D0 S1 UAF fix standalone coord-verified; S2 PRE-REGISTERED ASYNC n_keep SHAPE DISPROVEN by measurement (dbg9 same-stream memcpyAsync ahead of cudaGraphLaunch unordered vs graph nodes; dbg12 captured H2D memcpy node lands after step kernel reads *keep_dev) -> S2 = kernel-pass-only graph + shipped sync upload, memcmp-0 vs eager all 36 rollback widths; HOLD package boarded msg_b83f7cd966d0

CHAIN: 53d97856 D0 (stray cudaFree(dv) removed, free via ~Dflash2Drafter only) -> 00eb9e47 S2/S3/S4 default-off HG_M8_* levers + D7 residue sweep ('hydragen v2 pool:' -> 'hydragen pool:' + composition.hpp/dflash2_drafter.hpp comments) -> 13fb9d6b D6 unit arms -> 51a17557 compile repair / 41263080 determinism control + graph node census + s3 dedup-path holder-release law / 2c949360 C4389 warning back to control parity -> b7014a4c S2 ordering finding -> e4d693f5 S4 trim (re-seed T=1..6 banked post-§346 table only, T=7/8 shipped verbatim) -> fc2d1fc7 report.
BARS: Windows serve+terminal suites x3 vs 664e667f control, failure sets identical (serve 10/10, terminal 36/36, NEW=[] GONE=[]); G1 ms01 failing set == {cuda_spill_guard, ple_parity}; toggle-off identity stripped diff 0, 0/0 noise floors. ms01 BUILD-ONLY banks coord-verified on disk: H0 664e667f build-m8-tests serve md5 2182efffe64bb8e453d9399ba8387011; branch build-m8c-tests serve md5 9fa94ed044d9fdfd5a1650664afd18b9 sha256 95bf714b80184253bcaf... Zero GPU ran. filesModified all 8 inside authorized set.
LOOSE END: Stats::spec_commit_graph_replays has no consumer (proposal: wire into serve census line in live dispatch, or unit-only until M9-A - Architect asked). Follow-up ctx_a7c9130f1004 auto-continuation running on the same terminal.
NEXT: Architect line-by-line review GO -> live-arms dispatch (frozen fc2d1fc7, B0 + S2/S3/S4 arms + S1 A/B on SHA256-pinned exe with toggles + forced-refusal smoke leg, ceremony §523). Counter 374.

<!-- entry:end -->

---

<!-- entry:start id=entry-524 label=§524 -->
<a id="entry-524"></a>
## §524 — M8 GATE APPROVED + EXECUTION STARTED

pre-reg table GO with 3 locked refinements; S1 use-after-free coord-confirmed at 664e667f; worktree m8 + feat/m8-dflash2-v020-372 @ 664e667f; offline-impl dispatch ctx_4eb3db60b59f / task_23e74078ec4b

REFINEMENTS LOCKED VERBATIM (msg_27b83ed5f5b6): (1) authorized set += engine/src/hydragen/hydragen_v2_core_test.cpp ([m8 s2_commit_graph]/[m8 s3_lookahead_kv] unit tests) + engine/include/hydragen/hg_env.hpp (HG_M8_COMMIT_GRAPH / HG_M8_LOOKAHEAD_KV / HG_M8_SPECPILOT_SOLO toggles, default OFF, ONE binary measures B0/S2/S3/S4/S1); Architect-verified 664e667f anchors composition.cpp:1302, hydragen_serve.cpp:560/3122/3214/3269/3569/4021/4365, dflash2_drafter.cpp:320-352. (2) CRITICAL LIVE BUG: dflash2_drafter.cpp:337 cudaFree(dv) BEFORE dvocab_=dv at :338 = use-after-free in sk::df2_topk at :473 + double-free in close() ~:138 - COORD INDEPENDENTLY CONFIRMED via git show 664e667f; fix mandated standalone BEFORE any S1 A/B (free dv only on error unwind or close()). (3) kill-bar refined: combined M8 auto-pass >= +10 pct vs B0 (stretch >= +16 pct / 82 tok/s); clean-but-<+10 pct = escalate with ms/cycle/draft_ms/commit_ms/mean_acc breakdown, do NOT silently drop a clean win; per-sub-item drop on parity fail OR >1 pct C1 regression OR <+0.5% net with no correctness gain; S1 default-ON rule confirmed verbatim. HOLD at final clause tables + breakdown for Architect line-by-line review before ANY merge to main.
DISPATCH 1 (offline impl, spec m8_impl_spec.md): D0 S1 cudaFree fix (standalone commit); D1 hg_env toggles; D2 S2 graphed commit_speculative (108-node GDN graph per spec_k, mapped-pinned n_keep, skip rollback when n_keep==spec_k); D3 S3 lookahead KV page (preserve seal_page slot_gen §352, basin_spill, end_slot leak==0); D4 S4 sp_W_solo re-seed (table banked); D5 S1 --draft-vocab exposure no default flip; D6 unit tests bit-exact 0.000e+00 across n_keep=1..spec_k + 64-tok page boundaries; D7 residue sweep composition.cpp 'hydragen v2 pool:' -> 'hydragen pool:' + composition.hpp/dflash2_drafter.hpp comments (bulk_prefill/core_test/v2_kernels comments deferred M9-A). BARS: Windows suites failure-set parity vs 664e667f control; ms01 BUILD-ONLY H0 at 664e667f (/var/tmp/hydragen-m8/build-m8-tests) + branch build (build-m8c-tests), md5s banked, G1 failing set == {cuda_spill_guard, ple_parity}; toggle-off identity proof vs H0 binary; report-m8-dflash2.md. NO GPU arms this dispatch. Counter 373.

<!-- entry:end -->

---

<!-- entry:start id=entry-523 label=§523 -->
<a id="entry-523"></a>
## §523 — LATCH DISPOSITION RULED (a) accept unit-test + live results for M7-C closeout at 664e667f; (b) forced-refusal smoke leg folded into M8 arm table non-gating (--batch auto C=4 HG_SLA_MAX_MS=1.0 -> full_latches>0 + §487 wire message + 0 pct 503); M8 PRE-REGISTRATION TABLE DRAFTED + boarded for gate approval (msg_a5b85dc755e7)

M8 PRE-REG (pre-registered before any arm; nothing dispatches until Architect GO): H0 harness identity = build hydragen_serve + core_test at 664e667f in NEW /var/tmp/hydragen-m8/build-m8-tests (Ninja, §519 toolchain), bank new md5s (§478 new path), G1 failing set == {cuda_spill_guard, ple_parity}, G2 banks 8c14097c/5994c3dc r1==r2 4/4 - any miss = hard stop. B0 baseline arm mandatory before any lift claim: C=1 DFlash2 closed-loop shipped defaults, frozen ~/g9 DFlash2 C1 config, n=3 medians, boot ea653ca2; §1 70.7/~3.1/~44.8 = context only, lifts measured vs B0. ARMS: S2 graphed commit_speculative (0.000e+00 parity across n_keep=1..spec_k rollbacks, 0 spin-wait); S3 lookahead KV page (parity across 64-tok boundaries, seal_page slot_gen §352 preserved, basin_spill intact, end_slot leak==0); S4 solo SPECPILOT re-seed (table banked verbatim, no rejected-tail regression); S1 --draft-vocab A/B with pre-registered decision rule (default-ON iff C1 lift >= +3 pct AND C4 refusals delta==0 AND VRAM headroom >= 150 MiB at C=4; else opt-in). KILL BAR percentage-based: merge needs C1 median >= +16 pct vs B0; sub-item regressing > 2 pct with no parity gain dropped, remainder ships. REGRESSION GATES every arm: 0 C4 refusals (no census-identity requirement - §512 nondeterminism), 128K BasinKV all-cells 0 pct refusals, 0 leaks/spin-wait/null. RESIDUE: composition.cpp 'hydragen v2 pool:' -> 'hydragen pool:' + comment refs in composition.cpp/.hpp + dflash2_drafter.hpp inside M8 scope; bulk_prefill.cpp + hydragen_v2_core_test.cpp + v2_kernels.cu comment refs proposed for M9-A. AUTHORIZED: composition.cpp, hydragen_serve.cpp, dflash2_drafter.cpp + headers, tests, report-m8-dflash2.md. FORBIDDEN: server.py latch internals, bulk_prefill.cpp, bench harness. Branch feat/m8-dflash2-v020-372 from 664e667f on GO. Counter 372.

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

<!-- entry:start id=entry-521 label=§521 -->
<a id="entry-521"></a>
## §521 — OPTION A APPROVED

live arms + merge pre-auth re-pinned to 5b733e71; coord rebuild verification: split-line TU (md5 88e2dccbd80592ef791496a7083a0eca) compiles to BYTE-IDENTICAL binaries 04482a70/e6d98545 with ZERO misleading-indentation warnings (build-tests-2.log, build-w1rel-2.log 09:01) = strongest zero-behavior-change proof; live GO issued to ctx_ca4498c151b9

RULING (msg_120dfdb36869): Architect verified all 10 hunks in de11d7d6..5b733e71 are strictly newline splits of 'if (!take(...)) return false; o.* = ...; i += 1;' - zero AST/behavior change. Pins: live C=8 legs on 5b733e71's rebuilt ms01 binary; fresh md5s + 0-warning count into docs-only report addendum; NO Python suite re-run needed (zero Python files changed after de11d7d6). Merge pre-auth re-pinned verbatim to 5b733e71: zero further code edits, both legs STRICT ZERO-FAIL, docs-only addendum -> --no-ff merge to main, ms01 ff-sync, bundle+prune branch, Cards 2-4 re-point to hydragen_serve.cpp, then M8 pre-registration table to Architect.
COORD VERIFICATION (independent of worker): ms01 source carries split lines; 09:01 rebuild logs show 0 misleading-indentation warnings; rebuilt binaries md5-identical to the pre-split frozen pair (build-tests 04482a700793edb6a85c1f02424059ec, build-w1rel e6d98545520678465ef4c9354ddb53ed) - Release objects insensitive to newline-only TU edits (no debug info/__LINE__ in this TU), so the ARM GO's frozen-md5 premise is satisfied LITERALLY, and identity is itself the zero-behavior-change proof. GO sent msg (m7c_go2): legs 1+2 per live spec, evidence /var/tmp/m7-logs/live6/, md5-verify before/after each leg, docs-only addendum, ONE worker_done, HARD STOP on any FAIL/power cut. Counter 370.

<!-- entry:end -->

---

<!-- entry:start id=entry-520 label=§520 -->
<a id="entry-520"></a>
## §520 — M7-C PREMISE CONFLICT (crossed wires, coord-caused)

coord's pre-ruling wake 'path (1)' led worker to commit 5b733e71 (formatting-only split of the 10 -Wmisleading-indentation one-liners, hydragen_serve.cpp only, +30/-10) AFTER the ARM GO froze de11d7d6/04482a70; live arms HOLD-ordered, Architect asked to re-approve (A) vs revert (B) vs separate-dir rebuild (C)

SEQUENCE: coord wake msg_fd3943ec0bc8 (written before Architect msg_6034a705589b landed) offered brace-the-warnings path; worker took it post-ARM-GO: 5b733e71 pushed (verified by coord: single commit de11d7d6..5b733e71, one TU, 30+/10-, banners/ERR OVERLOADED unchanged per worker), ms01 rebuild of build-w1rel+build-tests running under bench.lock -> frozen-md5 premise of ARM GO + merge pre-auth broken as written. COORD ACTIONS: HOLD sent to ctx_ca4498c151b9 (msg_13510604510d): finish rebuild, report new md5s + warnings count + diff summary, park, no serve launches until GO names exact md5; conflict boarded to Architect (msg_3ce1bd317b41) with options A/B/C, coord recommendation A (formatting-only, authorized TU, cheap re-verify). WORKER ALSO CORRECTED COORD: base terminal-suite control had NOT died - it completed (/tmp/m7c/ctl-terminal-pytest.log; coord's pgrep/tasklist check missed a finished run); parity stands: base 9F/2920P/90S/27E vs branch 9F/2923P/90S/27E, 36 named FAILED/ERROR identical sets. PITFALL BANKED: (1) a wake written before a ruling lands can pre-authorize a path the ruling later forbids - when a ruling arrives while a wake is in flight, immediately board the conflict rather than letting the worker discover the contradiction; (2) 'no process found' != 'run died' - check for the finished artifact/log before ordering a relaunch. Counter 369.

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

<!-- entry:start id=entry-517 label=§517 -->
<a id="entry-517"></a>
## §517 — M7-C DISPATCH CRASH-LOOP ROOT-CAUSED

host hermes config drift model.default -> upstage/solar-mini-4-5:free provider nous (not logged in) = admitted_turn_failed on every NEW worker session; coord fixed to local-server qwen3.8-flash-next-iq3_s @ 127.0.0.1:8080; retry-3 ctx_ccade40f999a / task_11f85e8428ce healthy

TWO dispatches (ctx_b8289d202e98, ctx_1279f9236abf) died identically on first turn with assistant text 'Hermes is not logged into Nous Portal' -> admitted_turn_failed; worktree clean at 62252446 both times (zero work lost). ROOT CAUSE: model block in C:/Users/thirt/AppData/Local/hermes/config.yaml pointed at provider nous / model upstage/solar-mini-4-5:free / base_url inference-api.nousresearch.com - even the 20261218-163944 'good' backup carries it, so drift predates that save; existing sessions (coord included) keep spawn-time model and never noticed, only NEW worker sessions resolve model.default and crash. providers.local-server block was intact throughout. FIX (coord, disclosed): backup config.yaml.pre-driftfix-20261219, then hermes config set model.default=qwen3.8-flash-next-iq3_s, model.provider=local-server, model.base_url=http://127.0.0.1:8080/v1 (set of model.provider auto-cleared the nous base_url/api_mode route). RETRY-3 dispatched on same worktree m7c (feat/m7c-queue-v020-365 @ 62252446): ctx_ccade40f999a / task_11f85e8428ce - worker-read shows normal reasoning output, no portal error. LAW BANKED: before EVERY hermes worker-start, probe model.default/provider/base_url for drift (CONFIG DRIFT BITTEN 2026-12-11 recurrence, new failure signature = 'not logged into Nous Portal' + admitted_turn_failed on first turn); a fresh worker-start beats steering a session whose provider is dead. Counter 366.

<!-- entry:end -->

---

<!-- entry:start id=entry-516 label=§516 -->
<a id="entry-516"></a>
## §516 — STAGE M7-C DISPATCHED (Card 1.5 §487)

ctx_b8289d202e98 / task_2083e9b20b25 on new worktree C:/DevOps/HydraGen/m7c branch feat/m7c-queue-v020-365 @ 62252446 (v0.1.1); §478 path-embedding tip CONFIRMED empirically

DISPATCH (per Architect IMMEDIATE in msg_2700497be207): worker on frozen v0.1.1 base, spec m7c_spec.md = §487 contract verbatim scope: Deliverable A server.py engine_full FIFO queue latch (OVERLOADED+active_slots>0 latches, FIFO on slot_cv, BDONE wakes head, 503/429 fail-fast preserved, --max-queue 0 strict); Deliverable B hydragen_v2_serve.cpp -> hydragen_serve.cpp git mv + cmake target + banners + drafting.py:896-901 dual-match + server.py scraper backward-compat. Bars: full Python serve+terminal suites green incl 6 named unit proofs (a)-(f); Linux tests-ON W1-Rel zero-warning build of hydragen_serve with zero strata_engine deps (build-only on ms01, NO GPU arms this dispatch); clause-table closeout. Authorized-file whitelist + FORBIDDEN list (kernels/prefill/composition/bulk_prefill/bench/CHANGES.md) in spec; commits on lane branch only, HOLD on merges. PATH-EMBEDDING CONFIRMED: wasted build-restore514b (same source v0.1.1, different path) produced hydragen_v2_serve b9aa3c94bcd4cd5c6b9db96b1bacb5e1 != f9fc8156 - exactly the §478 nvcc absolute-path embedding the Architect predicted; only the original-path ninja relink reproduces the certified md5 byte-exactly. M7-Cert fully closed: G1a/G1b/a1/bsol/ARM1-1a-1b certified, ARM2 kill-bar FAIL -> exp/m7b-dev-hit-plan archived unmerged, ARM3 cancelled, m9s harness identity restored f9fc8156+65088277. Counter 365.

<!-- entry:end -->

---

<!-- entry:start id=entry-515 label=§515 -->
<a id="entry-515"></a>
## §515 — Architect KILL ruling M7-B

not merged; branch archived exp/m7b-dev-hit-plan (b77c7f78) + feat/m7-decode-v020-362 pruned (bundle kept); M7-A archived alongside (neutral); ARM 3 CANCELLED; negative levers banked roadmap §2; in-place f9fc8156 rebuild at original path per §478 path-embedding tip; next = Card 1.5 M7-C offline

RULING (msg_2700497be207): (a) M7-B KILL - tele win anatomy: 1/1 saved pool -0.58 ms/win (7,953 all-hit dispatches) but paid pub_wait +0.39 (hadamard/quantize/dev_hit_plan ahead of ev_pub_) + exec +0.65 (eager post_publish grouped launch); gpu_hit ~1.06 ms/win 59 pct overlapped -> unhidden ceiling <2 pct on 12 GB, structurally cannot reach +8 pct. (b) M7-A no standalone merge cycle (bit-exact, upload 0.30->0.14, end-to-end neutral 55.10 vs 55.20) - fold ~45-line helper into M8 later if 24 GB case. (c) ARM 3 CANCELLED (no GPU burn on non-merging branch). EXECUTED BY COORD: final report commit on m7 lane (docs/reports/report-m7cert-v020.md, full gate table + anatomy + incidents) -> branch renamed feat/m7-decode-v020-362 -> exp/m7b-dev-hit-plan @ b77c7f78 pushed; origin feat branch deleted AFTER bundle C:/DevOps/HydraGen-archive/515-prune/m7-lane-515.bundle; m7 worktree now on exp branch. Roadmap §2 gained 2 Closed Negative Lever entries (M7-B eager-post_publish dev_hit_plan on 12 GB; M7-A standalone merge v0.2.0). BINARY RESTORE per Architect tip (§478: nvcc embeds absolute build paths - ~/hydragen-sync180/build-restore514b rebuild cannot reproduce f9fc8156; that build killed): in-place make at /var/tmp/hydragen-m9s/build-m9s-tests (tree f47e1044 = docs-only delta from 4f87526e, engine identical; original CMakeCache intact) RESULT: EXACT MATCH - ninja relink at the original path reproduced hydragen_v2_serve f9fc81560afe7aa9523dd5e92fc89cf8 byte-for-byte; core_test 650882777ad71b5148644e444f94df1a was never clobbered (only the serve binary was overwritten). Harness identity RESTORED, no re-bank. PITFALL BANKED: build-m9s-tests generator is NINJA - plain 'make' there silently says 'Nothing to be done' (matches the file, no rule), and cmake-regen does not add Makefile targets; use .venv-build/bin/ninja. Wasted dirs build-restore514{,b} left in ~/hydragen-sync180 (harmless). NEXT STAGE (IMMEDIATE per Architect): Card 1.5 Stage M7-C (server.py engine_full FIFO queue latch + hydragen_v2_serve -> hydragen_serve V2 scrub) per §487, 100 pct offline, then M8 (DFlash2 +20-35 pct C=1) -> M9-A -> M9-B. No scope-check owed (owner requested nothing beyond §487). M7-Cert CLOSED: G1a/G1b/a1/bsol/ARM1-1a-1b certified, ARM2 kill-bar FAIL -> branch archived unmerged. v0.1.1 remains shipped truth. Counter 364.

<!-- entry:end -->

---

<!-- entry:start id=entry-514 label=§514 -->
<a id="entry-514"></a>
## §514 — M7-Cert ARM 2

KILL BAR MISSED - HIT_PLAN=1 is -3.53 pct at C=1 decode (bar >= +8 pct); FAST_COMBINE neutral; ARM 3 frozen pending Architect M7-B ruling; INCIDENT: worker model repetition-loop crash + runner BAK bug destroyed m9s f9fc8156 binary, md5-verified rebuild in flight

ARM 2 complete on frozen b112777f (full ceremony, evidence live5/arm2-breakdown.txt + arm2-c1-rep{1,2,3}.json/.out): undrafted C=1 decode ignore_eos=1 384 out-tokens n=3 shipped RES_ASYNC=1 BULK_TAIL=1. 1/1 (FAST_COMBINE=1 HIT_PLAN=1): 52.8563/53.1648/53.1595 tok/s median 53.16, 16.70-16.83 ms/window. 1/0: 54.4551/55.1031/55.7185 median 55.10, 16.06-16.27. 0/0: 55.4382/53.9365/55.2033 median 55.20. VERDICT: 1/1 = -3.53 pct vs 1/0 -> kill bar (>= +8 pct) MISSED; HIT_PLAN is a NET LOSS at C=1 decode on 12 GB; FAST_COMBINE alone neutral (0/0 ~= 1/0 within spread). Census clean all 9 runs (0 refused/spin_wait/leaks). ARM 3 (B-C4) NOT RUN - pre-registered decision point. Worker chain died mid-closeout: admitted_turn_failed (repetition-loop stop on the worker's model backend, not rig-side); coord stopped dispatch (state=stopped) and closed out from on-disk evidence. INCIDENT: worker runner BAK bug - m9s harness binary /var/tmp/hydragen-m9s/build-m9s-tests/hydragen_v2_serve OVERWRITTEN with b112777f (BAK missing so runner backed up M7 over the m9s path); f9fc8156 lost from that path; no other state damage (lock free, zero procs, GPU idle 36.57 W, M7 binary + all evidence intact). REMEDIATION (coord, host maintenance not measurement): rebuild from ~/hydragen-sync180 describe=v0.1.1 into build-restore514 (Release, TESTS=OFF), md5-compared to f9fc81560afe7aa9523dd5e92fc89cf8 at /var/tmp/m7-logs/live5/restore514-md5.txt; md5-exact match = identity restored no re-bank; mismatch = hard stop + re-bank ruling per measurement-identity law. ASKS to Architect: (a) M7-B ruling (drop for v0.2.0 / re-scope to C>=4 / investigate -3.5 pct source); (b) M7-A keep default-ON (neutral+certified) or hold; (c) ARM 3 frozen pending (a)? HOLD stands: no HIT_PLAN flip, no merge. Counter 363.

<!-- entry:end -->

---

<!-- entry:start id=entry-513 label=§513 -->
<a id="entry-513"></a>
## §513 — Architect rulings

ARM 1/1a CERTIFIED PASS-WITH-PROTOCOL-CORRECTION; gather_indexer 400 banked as Card 3 (M9-A) sub-item with v0.1.1 repro folded into M9-A pre-code audit; ARM 2/3 RELEASED - dispatched ctx_7c3463e53512

(1) ARM 1 FINAL RECORD certified: Control 1 proved C=4 same-process/HTTP-jitter drift pre-existing on v0.1.1 (7-8 diffs, coherent, clean census) exonerating M7; Control 2 staggered C=4 under frozen residency+prefix exact 0 diffs 4/4 (r1==r2 and HIT_PLAN 1==0); ARM 1b live PINGPONG+RES_ASYNC+HIT_PLAN=1 stability (5,424 replays, 357 res_refreshes, 6,432 dev_plan_layers, 1,702 all_hit_skips, 0 spin/eager/leaks/refused); a1/bsol 64-hex bank matches stand. (2) gather_indexer 400: NOT a M7-Cert blocker, no standalone ms01 time - fired identically both legs, M7 touched zero gather_indexer/v2_kernels.cu/run_coalesce_wave lines, ruled pre-existing BCO (N_fresh=300>256) x --no-prefix-cache interaction (likely stale CUDA error or uninitialized slot_tab/idx_pooled after simultaneous 4-way run_coalesce_wave); tracked sub-item inside Card 3 (M9-A owns §389 BCO/bulk_prefill + hydragen_serve.cpp), v0.1.1 pre-existence repro folded into M9-A pre-code audit. (3) ARM 2 (B-perf kill bar: undrafted C=1 ignore_eos=1 >=256 tok n=3 shipped RES_ASYNC=1 BULK_TAIL=1, 1/1 vs 1/0 vs 0/0, full breakdown incl dev_plan_all_hit_skips, >= +8 pct vs 1/0, escalate-with-breakdown if short) + ARM 3 (B-C4 fixed-4k + growth-8k closed-loop vs v0.1.1 board 0.0 pct refusals, noise-band dec/fleet, 0 leaks/spin/eager) IMMEDIATE GO on frozen b112777f zero rebuild; HOLD at final clause table + B-perf breakdown for Architect sign-off before HIT_PLAN default-ON flip or merge. DISPATCH ctx_7c3463e53512 (follow-up of ctx_97ffa2d9f62a, same terminal structworker_f03ad15e, spec m7cert_final_arms_spec.md, evidence /var/tmp/m7-logs/live5/). Pre-dispatch probe: backend http=200 t=0.001s. M7-Cert live tally entering final arms: G1a+G1b PASS, a1+bsol PASS, ARM 1/1a/1b CERTIFIED, ARM 2+3 running. Counter 362.

<!-- entry:end -->

---

<!-- entry:start id=entry-512 label=§512 -->
<a id="entry-512"></a>
## §512 — Controls verdict

C=4 same-process drift PRE-EXISTING on v0.1.1 (M7 exonerated); staggered+frozen-state identity 0 diffs 4/4 on M7; NEW DEFECT gather_indexer 400 on true-simultaneous 4x begin_window; ARM 2/3 release asked

ctx_97ffa2d9f62a ran both §511 controls clean (zero rebuild/edits, ceremony full, evidence live4/ incl NEW disclosed c1_runner.sh/m7_c1_control1.py/m7_c2_probe.py/c2_runner.sh/c2_diag.py + arm-controls-report.md). CONTROL 1 (f9fc8156, exact live3 probe): legA 7 diffs legB 8 diffs r1!=r2 all slots - SAME as ARM 1a, all outputs coherent finish=stop, census clean (0 refused/spin/leaks/split_violations), composition owner 0 cadence 0 max_swaps 0 -> pre-existing substrate batch-shape sensitivity (§431 class via batch composition), NOT an M7 regression. CONTROL 2 (b112777f, fresh process per run, --no-residency --no-prefix-cache with swaps/seated/prefix-hits 0 proven): TRUE-SIMULTANEOUS barrier dispatch (4x300 equal-length, both urllib-fresh and pre-primed http.client mechanisms) 400'd 16/16 - engine 'begin_window: gather_indexer failed'; batch still processed (windows 50/rows 50, requests 9, dec_graph replays 2400, dev_plan_layers 2400 active=1, 0 spin/eager/leaks, idx_gathers 36). NEW DEFECT: engine cannot serve 4-true-simultaneous begin_window (gather_indexer race) - errored not diverged, so NOT the hard-stop nondeterminism clause; did not fire in G3.4/flood (closed-loop arrivals stagger naturally). STAGGERED concurrent path under frozen state: identity 0 diffs 4/4 deterministic, HIT_PLAN=1 == HIT_PLAN=0 -> ARM 1a identity bar effectively MET under corrected protocol (fresh process + frozen residency/prefix + staggered C=4); only the simultaneity requirement failed and it surfaced the gather_indexer limitation. ASKS to Architect: (1) release ARM 2/3 per decision-rule OR (Control 1 met); (2) gather_indexer: v0.1.1 pre-existence control and/or new card (coord position: real but low-exposure, card + control not v0.2.0 gate); (3) ARM 1a final record as PASS-with-protocol-correction (coord recommends). Host clean: m9s f9fc8156 restored md5-verified, lock free, zero procs, port closed, GPU 9 MiB/0 pct, host_avail 61.9 GB. Counter 361.

<!-- entry:end -->

---

<!-- entry:start id=entry-511 label=§511 -->
<a id="entry-511"></a>
## §511 — Architect forensic catch on ARM 1a harness + two control arms approved and dispatched ctx_97ffa2d9f62a

ARM 1a r1!=r2 explained by same-process cold/warm state, adapt_law seating despite swaps 0, and batch-shape jitter

Architect forensics from live3/serve-legA-hit1.log: (1) '--residency-swaps 0' did NOT stop seating - 'swaps_per_epoch 0 | adapt_law 1 (cadence 1)' seated 3,549 experts (6,635 MiB) mid-run; (2) r1 and r2 ran in the SAME server process (requests 11, prefix cache hits 5 cells 1984) - r1 cold vs r2 warm, stateful comparison cannot be byte-identical; (3) arrival jitter shifted batch shapes (legA 54 pingpong windows rows 108/108 vs legB 46/92/92) flipping NativeArithmetic::Default (native_gu_mt_min=2, composition.cpp:3692) between T=1/T=2 GEMM paths - the known v0.1.0 batch-invariance property (Tester measured 2/64 at C=16). COORD FLAG VERIFICATION (static, m7 tree): hydragen_v2_serve.cpp:244 '--no-residency' and :291 '--no-prefix-cache' are the real CLI flags (prefix-cache-tokens 0 is NOT the knob); residency_service.hpp:122 HG_RES_ADAPT_LAW=0 restores pre-flip epoch rule. APPROVED PLAN (zero rebuild, ARM 2/3 stay queued): CONTROL 1 = exact live3 C=4 probe on v0.1.1 f9fc8156 (~5 min, pre-existence check, numbers only); CONTROL 2 = clean discriminator on b112777f: FRESH process per run (R1/R2 hit1, R3/R4 hit0), --no-residency --no-prefix-cache with per-run proof swaps 0 / seated 0 / prefix hits 0, barrier-synchronized simultaneous dispatch of 4 EQUAL-LENGTH ~300-token prompts (enable_thinking=false temp=0 seed=42 max_new=128), identical pingpong windows + rows_a/rows_b across runs REQUIRED else discriminator dirty; bars R1==R2, R3==R4, R1==R3 cross-leg byte-identical + graph_b_replays>0 + dev_plan_active=1 + 0 spin/eager/leaks. Decision rule: all bars met OR Control 1 shows same drift on v0.1.1 with coherent outputs + clean census -> Architect releases ARM 2/3; Control 2 still nondeterministic under full freeze -> HARD STOP engine-level investigation. DISPATCH ctx_97ffa2d9f62a (follow-up of ctx_046fc20311d1, same terminal structworker_f03ad15e, spec m7cert_controls_spec.md, evidence /var/tmp/m7-logs/live4/). Counter 360.

<!-- entry:end -->

---

<!-- entry:start id=entry-510 label=§510 -->
<a id="entry-510"></a>
## §510 — M7-Cert ARM 1a FAIL

C=4 batched decode nondeterministic run-to-run on b112777f even with RES_ASYNC=0 + swaps=0 + spec=0 + adapt-async=0 + thinking suppressed; C=1 byte-deterministic; ARM 2/3 frozen pending new-to-M7 control + synchronized-dispatch discriminator

Worker ctx_046fc20311d1 (follow-up of ctx_1a68517334d7, terminal structworker_f03ad15e) ran ARM 1a with full ceremony; clause table 6 PASS / 4 FAIL. Knobs all proven in force (RES_ASYNC=0, --residency-swaps 0, FAST_COMBINE=1, PINGPONG=1, thinking suppression preflight content_len=325 finish=stop reasoning_len=0). FAILURES: cross-leg identity 13 diffs (r1s1 269v277 etc); self-reproduction r1==r2 FAILS within BOTH legs (hit1 3/4 slots, hit0 4/4). DIAGNOSTICS (NEW, disclosed): C=1 control r1==r2 BYTE-IDENTICAL (340/340 chars, pt 482, ct 56) -> engine deterministic at C=1; C=4 with --spec 0 AND --adapt-async 0 STILL r1!=r2 all 4 slots (336v353, 259v267, 285v291, 262v260) -> not spec/adaptive; prompt_tokens identical across rounds/legs (482/318/263/228) -> inputs match, divergence is C>1 batched generation. COORD ANALYSIS: no certified gate ever required C=4 byte self-reproduction (G2 banks C=1 sequential; G3.4/flood measured refusals/throughput) so pre-existence on v0.1.1 is live hypothesis; two discriminators asked of Architect: (1) same C=4 probe on f9fc8156 (~5 min) - if also r1!=r2, M7 exonerated, substrate property; (2) barrier-synchronized simultaneous dispatch C=4 - if r1==r2 then, nondeterminism = arrival-timing batch composition (batch-shape-dependent FP, §431 class via different trigger) and ARM 1a bar was mis-specified; if still fails, genuine engine nondeterminism at C>1 (atomics/reduction order over batch rows) and M7-Cert halts for engine investigation. ARM 2/3 stay FROZEN (coord position: kill-bar numbers from a nondeterministic batched path are uninterpretable). 1-strike stop correct; zero rebuild/edits; m9s f9fc8156 + M7 b112777f both md5-intact; host clean, lock free. Evidence /var/tmp/m7-logs/live3/ (arm1a-report.md, arm1a-leg{-A,B}-hit*.json, arm1a-clauses.txt, diag-c1-hit1.json, diag-c4-spec0-adapt0-hit1.json). Counter 359.

<!-- entry:end -->

---

[Jump to latest (§584)](page-01.md#entry-584) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-02.md) · **Page 3 of 12** · [Next ›](page-04.md) · [Last »](page-12.md)
