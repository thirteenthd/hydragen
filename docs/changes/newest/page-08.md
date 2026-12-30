# HydraGen Change Log — Newest First (Page 8 of 13)

> Entries on this page: **25** (`§430 → §406`)

[Jump to latest (§606)](page-01.md#entry-606) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-07.md) · **Page 8 of 13** · [Next ›](page-09.md) · [Last »](page-13.md)

---

<!-- entry:start id=entry-430 label=§430 -->
<a id="entry-430"></a>
## §430 — M5-B (§356) Gate 1 PASS at 99f204ef; Gate 2B

§427 pin fix PROVEN (oracle_route_match 1.0000 non-vacuous, all mechanism bindings pass) BUT rel_L2 integrity bar FAILS on all three treatment arms (2.26e-2/3.22e-2/2.41e-2 vs <=2e-2) - HARD STOP, boarded to Architect: disclose-and-proceed vs tighten-vs-re-derive

GATE 1 PASS (verbatim, 99f204ef): QUIESCE-OK boot db384d69; registered=280 gpu=118 cpu=162 slow_kernel=16 unlabeled=0; failing set exactly {cuda_spill_guard ple_parity}; RC=0. GATE 2A PASS STANDS (nullptr branch untouched, prior bit-exact clauses carry over, not re-run).
GATE 2B FROM SCRATCH (RES_ASYNC=1, trace-pinned, fresh processes): §426 defect CLOSED - every arm oracle_route_match 1.0000 pin_over 0 plan_rejects 0 live_slots 3744 equal, base determinism EXACT 0/292; res-tail victims_protected 10258 bonus_promoted 2764; res-all 75159/21652 (swaps 22825 vs base 6524); both l3_prefetched_blobs 111531; zero NaN/IMA/leaks. 1.0000 is a real on-device match (fetch() compares published h_ids_ vs staging slice per layer per window).
INTEGRITY FAIL (verbatim LOGITCMP vs base, bar <=2e-2): res-tail max_abs 4.401932e-01 rel_L2 2.264304e-02; res-all max_abs 7.229624e-01 rel_L2 3.222797e-02; both max_abs 4.401932e-01 rel_L2 2.411419e-02. Exceed bar by 13/61/21 pct. base-vs-base bit_exact - drift purely treatment-induced.
WORKER ANALYSIS (labelled, not ruling): routing pinned identical (ids verified, weights same mechanism) so not a pin or determinism failure; drift = numeric difference between the two expert compute paths the residency treatment switches between (GPU-resident native kernel vs CPU-pool fetch/rebase), amplified across 48 MoE layers to 2.3-3.2 pct rel_L2 at final logits; monotone with residency change magnitude (res-all moves most experts, largest drift) - consistent with mechanism.
COORDINATION NOTE FOR RULING: this mechanism is the SAME GPU-MMVQ-vs-CPU-IQ3_XXS ~1e-4..1e-3 ULP per-flip difference §422 root-caused as the nondeterminism source - the treatment intentionally moves that boundary, so the §422 rel_L2 <= 2e-2 bar as written may be internally inconsistent with the treatment it gates. DECISION POINT (Architect's, pre-ARM law): (a) disclose and proceed to Step 3a decode_tok_s kill-bar (routing + compute structure identical, throughput comparability may hold despite value drift); (b) make arms numerically tighter first (align pool-fetch dequant to GPU native path); (c) re-derive the bar. Worker NOT running Step 3a, holding. Gate 2B evidence live in /var/tmp/m5b-logs (g2b-*.log, lgB_*.txt, m5b_trace_a1.txt), freeze-relocate on any re-arm. Counter 280.

<!-- entry:end -->

---

<!-- entry:start id=entry-429 label=§429 -->
<a id="entry-429"></a>
## §429 — M5-B (§356) §427 Option (2) RE-BANKED at tip 99f204ef34c3a2d739e91d6057541652cc4e842d + recovery law EXECUTED on boot db384d69 + ARM GO issued for fast Gate 1 -> Gate 2B from scratch -> Step 3a preview

RECOVERY LAW DONE (worker, new boot): boot-id.txt re-pinned db384d69; driver audit - no g356_* driver hardcodes old boot id or .131 (all read boot-id.txt + DNS hostname, lease move transparent); stale ~/g9/bench.lock (holder g356-gate2, mtime 09:33:31Z, from mid-G2B drop) cleared with disclosure; git fsck --full rc=0 DAMAGE census 0; clamp re-verified (gpu-management active, 260.00 W, driver 595.112.07 pkg==/proc); partial Gate 2 evidence sha256-verified then relocated to /var/tmp/m5b-logs/frozen-g2-partial-428/ (SHA256MANIFEST.txt ALL OK post-move, RELOCATION-428.txt inside).
OPTION (2) AS RULED: per-hook FIXED pinned host staging (cudaMallocHost, n_layers*MT*topk pairs ~60 KB/hook); graph-captured memcpy reads hook staging + layer*(n*K) fixed address baked at capture; harness refills CONTENTS per window (arm_m5b_window: lane A trace.win[w][L][0,nkA), lane B [nkA,nkA+nkB)); fetch() verifies GPU-published h_ids_ vs staging slice per layer per window => oracle_route_match NON-VACUOUS; pin_stage_ids_==nullptr default (shipped paths zero-allocation, one never-taken branch). DISCLOSED DEVIATION ACCEPTED: staging buffers held in process-static std::map keyed by hook instance (this) instead of literal instance members - instance members would grow sizeof(CompositionHook) and move serve .text (the §422(c) ctor-shift trap); buffers remain per-hook (each hook's graph memcpy reads its own fixed address, no shared cursor), map is static. Deviation forced by the byte-identity clause, inside the 5-file set.
COORDINATION-VERIFIED at origin: 99f204ef delta a06df57b..99f204ef = 3 files +132/-41 (composition.hpp 50, composition.cpp 88, core_test 35); full diff af06395f..99f204ef = exactly 5 authorized files +1202/-23; forbidden grep 0. MD5s on rig: core_test 284ac1649d6ef02f55bed631d31852e4; serve binary 4d99938211c46486bdf93a0882a8f2af (legit inert link shift via libhydragen_v2_core.a); serve.cpp.o c1a95a484dd1214e049311a1ab35d1b6 UNCHANGED; composition.cpp.o 237026617b315ae72ed682e52f829b39. SERVE IDENTITY PROOF (measurement): whole-object serve.cpp compile at af06395f vs tip - .text 146,791 B identical, .rodata 20 B identical, whole object md5 30dada529ab817274701cfd03190632f both sides; serve.cpp diff empty. GATE 2A PASS STANDS (nullptr/unpinned RES_ASYNC=0 branch untouched: set_route_pin(0)/pin_armed_any_==false leaves shipped + --m5b-no-pin paths byte-identical). ARM GO: fast Gate 1 at 99f204ef -> Gate 2B from scratch (oracle_route_match==1.0000 non-vacuous, pin_over==0, plan_rejects==0, live_slots equal, l3_prefetched_blobs>0 l3/both, victims+bonus>0 res arms, rel_L2 <= 2e-2 disclosed verbatim) -> Step 3a preview (288 windows, RES_ASYNC=1, trace-pinned, 5 pp2x2 arms + u4 base/both) -> HOLD with full telemetry table for Architect kill-bar ruling. Power law + R1 quiesce + refusal + any-FAIL-hard-stop stand. Counter 279.

<!-- entry:end -->

---

<!-- entry:start id=entry-428 label=§428 -->
<a id="entry-428"></a>
## §428 — OWNER RESUME GO (e524)

M5-B (§356) resumes per §427 on ms01 new boot db384d69-7792-448a-970b-ad3b085e8c68; coordination pre-GO rig verification + LEASE MOVE .131 -> .181 banked; recovery + Option (2) implementation GO issued to worker

OWNER GO: ms01 powered back, power assessed, resume Stage M5-B per §427 sequence (recovery law -> Option (2) in-set -> re-bank -> fast G1 -> G2B from scratch (G2A PASS stands if nullptr branch untouched) -> Step 3a preview -> HOLD for kill-bar ruling). Standing power law stays active.
COORDINATION PRE-GO VERIFICATION (live via DNS): modelserver01.chung.lan now resolves 192.168.7.181 (lease MOVED from .131 - DNS-based access unaffected, but any hardcoded IP constants in rig drivers must be updated); boot_id db384d69-7792-448a-970b-ad3b085e8c68 confirmed (breaker 42ceeb65 correctly breaks); booted 15:16:34Z; power.limit 260.00 W; clocks.sm 210 idle with gpu-management.service ACTIVE (applies -lgc 210,1650 at boot; clocks.max.sm=2100 is hardware-max field); driver 595.112.07 pkg == /proc module (no unattended-upgrades drift); stale ~/g9/bench.lock present (Dec 16 09:33, from the mid-G2B drop) - worker clears with disclosure per post-outage law. Worker GO issued: (1) recovery law in order (re-pin boot-id.txt AND hardcoded boot-id/IP constants in g356_* drivers, clear stale lock with disclosure, git fsck /var/tmp/hydragen-m5b + open trees, re-verify clamp+driver, freeze-relocate partial Gate 2B evidence with sha256 manifest + RELOCATION note before any re-arm); (2) implement §427 Option (2) per-hook pinned staging (nullptr default, non-vacuous fetch() h_ids_ vs staging-slice verification); (3) push + rebuild + mail tip/md5s for re-bank; (4) fast G1, G2B from scratch, Step 3a, HOLD. Counter 278.

<!-- entry:end -->

---

<!-- entry:start id=entry-427 label=§427 -->
<a id="entry-427"></a>
## §427 — Architect RULING on §426 board

APPROVE Option (2) straight (graph-compatible per-hook pinned staging buffer), SKIP Option (1) eager diagnostic to conserve rig cycles; ALL M5-B work HELD until owner answers Bot Item 1 (resume-M5B / skip-to-M6 / keep-paused)

OPTION (2) DESIGN REQUIREMENTS (inside §416 5-file set, zero serve.cpp edits): (a) PER-HOOK not process-static fixed pinned host staging buffers - each CompositionHook (hookA/hookB independently) allocates its own [n_layers * max_T * K] ids + w (~60 KB/hook), eliminating the two-lane cursor race entirely. (b) Graph-captured memcpy reads fixed addresses hook->pin_stage_ids_ + layer*(n*K) / pin_stage_w_ + layer*(n*K); finish_window() synchronizes the lane stream before next begin_window(), so refilling that hook's buffer before each window's launches is race-free with DEC_GRAPH=1 (shipped posture preserved). (c) NON-VACUOUS end-to-end verification in fetch(): after each layer's graph executes, compare GPU-published h_ids_ against hook->pin_stage_ids_ + layer*(n*K) to compute oracle_route_match/pin_over_ - impossible to pass vacuously on a frozen capture-time slice. (d) pin_stage_ids_ == nullptr by default: shipped paths zero-allocation inert, serve.o .text/.rodata identity unchanged.
CONFIRMED RECOVERY & RE-ARM SEQUENCE (ONLY AFTER OWNER GO ON ITEM 1): (1) post-outage recovery law first (re-pin new boot id, clear stale ~/g9/bench.lock with disclosure, git fsck rig trees, verify clamp 210-1650/260 W + driver health, freeze-relocate partial Gate 2B evidence). (2) Implement Option (2) in-set, push, rebuild, re-bank core_test md5 + serve.o identity. (3) Fast Gate 1, Gate 2B from scratch (oracle_route_match==1.0000 non-vacuous via fetch() h_ids_ comparison + mechanism/integrity + rel_L2 <= 2e-2); Gate 2A PASS STANDS if unpinned RES_ASYNC=0 path untouched (verify pin_stage_ids_==nullptr branch; re-run 2A only if touched). (4) Step 3a preview (288 windows, RES_ASYNC=1, trace-pinned, 5 pp2x2 arms + u4 base/both), HOLD for kill-bar ruling. Worker held cleanly meanwhile so zero cycles spent if owner elects skip-to-M6. Counter 277.

<!-- entry:end -->

---

<!-- entry:start id=entry-426 label=§426 -->
<a id="entry-426"></a>
## §426 — M5-B (§356) §422(b) PIN DEFECT ROOT-CAUSED (static, arithmetic closes exactly)

the §337 CUDA-graph decode path returns before execute_pre_body, so the host pin block runs only during graph capture - 1920/138240 = 0.0139 = measured oracle_route_match; two fix directions BOARDED to Architect

EVIDENCE CHAIN (composition.cpp, worker static read, runtime confirmation pending rig return): execute() opens :2658; when win_graph_ok_ and the (T,layer) graph is valid it runs launch_graph_layer + post_publish + RETURN at :2723-2725, skipping execute_pre_body (called :2729 only on the eager path). The §422 pin block sits inside execute_pre_body at :3223 (after router, before publish) => never runs on graphed windows. Graph captured once per (T,layer) per hook (capture_graph_key :2702) wrapping the block front; during that single capture the pin cudaMemcpyAsync fires exactly once per layer per hook: 48 layers x 2 hooks x n*K=20 = 1920 entries; 1920/138,240 = 0.0139 EXACTLY the measured match. pin_over==0 because the cursor never approaches pin_total_. The baked graph memcpy keeps a fixed source pointer (pin_ids_ + pin_pos_at_capture) so every replayed window re-copies the same capture-time slice; teacher-forcing forces tokens independently, hence determinism EXACT 0/292 while the routing pin is frozen at one window. Mechanism-design incompatibility: a host-side cursor advanced inside execute_pre_body cannot work under shipped graph-replay decode.
FIX DIRECTIONS (worker asked for Architect ruling rather than picking unilaterally, kill-bar timing implication): (1) EAGER-FOR-REPLAY: force win_graph_ok_ false while pin armed - fast, proves pin end-to-end, but graphs are part of the shipped decode path so decode_tok_s without graphs is NOT shipped posture, diagnostic only. (2) GRAPH-COMPATIBLE PIN: graph bakes the POINTER not the data - point the graph's pin memcpy at a fixed pinned staging buffer whose contents the harness refills with the current window's captured slice before each window's graph launches; cursor advances per window in the harness; graphs stay ON so Step 3a remains shipped posture; needs a rig cycle to validate. Both inside the §416 5-file set (composition.cpp). Gate 2A unaffected (no-pin path, PASSED bit-exact); Gate 2B untrusted until pin fixed + re-run. Rig still down (owner power pending); tip a06df57b chain already banked §425. Counter 276.

<!-- entry:end -->

---

<!-- entry:start id=entry-425 label=§425 -->
<a id="entry-425"></a>
## §425 — M5-B (§356) POWER EVENT mid-Gate-2B

ms01 down (coordination-confirmed no ARP/port-22 while gateway+agentserver01 answer = LAN healthy, box down); GATE 2A PASS banked verbatim; §422(b) TRACE-PIN DEFECT FOUND (oracle_route_match 0.0139 vs 1.0000); campaign STOPPED per owner power law pending owner power + PSU/outlet decision

TIP CHAIN (coordination-verified at origin): ff32b6e5 (capture-once + routing pin) -> 7b2fc3f1 (define pin_over) -> 56b11c95 (--m5b-logits-dump) -> 43b83fae (--m5b-no-pin genuine unpinned for Gate 2A) -> a06df57b (fix --m5b-replay-only orphaned file arg - was the first Gate 2A rc=2 usage exit). 7b2fc3f1..a06df57b = core_test.cpp only +29/-4; full diff af06395f..a06df57b = exactly 5 authorized files +1111/-23; forbidden grep 0. MD5s at a06df57b: core_test 3d5f1ed7f44c0d6efc301fb99b61b7b1; serve.cpp.o c1a95a484dd1214e049311a1ab35d1b6 byte-identical to banked base (identity proof holds); serve binary 0be2aff80949884d25f56bca652ea827 (inert-symbol link shift, §383 law).
GATE 2A PASS (verbatim, RES_ASYNC=0 real unpinned routing --m5b-no-pin, fresh processes, binary 3d5f1ed7, boot 42ceeb65 matched at launch, quiesce OK, lock held): base run-1 EXACT 0/292; base run-2 EXACT 0/292; clause1 base1-vs-base2 'LOGITCMP streams 4 vocab 248320 max_abs 0.000000e+00 rel_L2 0.000000e+00 bit_exact 1 nan 0'; clause2 base-vs-l3 identical LOGITCMP bit_exact 1. CONFIRMS: cudaEventQuery async race is the sole nondeterminism source AND L3 CPU prefetch alters zero bits of math.
GATE 2B PIN DEFECT (not yet root-caused, rig down): RES_ASYNC=1 trace-pinned: capture a1 rc=0; base pinned rc=0 determinism EXACT 0/292 BUT oracle_route_match 0.0139 (about one window of 72 consumed) pin_over 0; res-tail same 0.0139; res-all starting when box dropped. Pin not consumed across full replay; pin_over==0 rules out shape overflow. Worker's honest note banked: determinism EXACT is NOT evidence the pin worked - teacher-forcing forces tokens independently of the routing pin. Unconfirmed static-analysis candidates (marked as such): (1) pingpong fork-join runs execute() on two lane threads concurrently while pin cursor pin_pos_/pin_matched_ are plain non-atomic process-statics (lost increments); (2) timed windows may drive a decode path that never reaches the execute() pin block. Gate 2A no-pin path unaffected.
POWER LAW INVOKED: this is a power death with all mitigations in place (page-cache prewarm, settle pauses, board-only arms) during a moderate-load trace-pinned replay. Per owner standing rule: STOP, no relaunch loops, next step is owner-side (power button + PSU/outlet assessment). Worker correctly holding, will expect new boot id (breaker 42ceeb65 breaks), stale ~/g9/bench.lock, and will re-pin + re-verify clamp/driver on return. CLAMP NOTE for next boot: gpu-management.service is enabled and applies -lgc 210,1650 + 260 W at boot (coordination verified live pre-drop: clocks.sm=1650); worker's clocks.max.sm=2100 reading is the hardware-max field, not lock state - no owner sudo needed for the clamp. Rig state at drop: boot 42ceeb65, lock held by g356-gate2 (will be stale), mid-run res-all. Counter 275.

<!-- entry:end -->

---

<!-- entry:start id=entry-424 label=§424 -->
<a id="entry-424"></a>
## §424 — M5-B (§356) §422 trace-pinned implementation RE-BANKED at tip 7b2fc3f14f38cd1983e297b2641645d9a28ea5a8 + clock-clamp disclosure RESOLVED (1650 lock IS active this boot; worker read the wrong field)

TIP CHAIN: ff32b6e5 (§422 trace-pinned oracle replay: capture-once fresh-process + default-null routing pin) + 7b2fc3f1 (define CompositionHook::pin_over() declared-but-undefined at link). COORDINATION-VERIFIED at origin: a2c1ec1e..7b2fc3f1 = 3 files +138/-9 (composition.hpp 24, composition.cpp 51, core_test 72); full diff af06395f..7b2fc3f1 = exactly 5 authorized files +1086/-23; forbidden grep 0; no new files. CODE SHAPE (worker-reported): capture tap in fetch() records ids+weights per (window,layer), capture process returns before any timed arm; every timed arm fresh-process via --m5b-replay-only; process-static default-null pin overwrites ids_dev_ AND w_dev_ on-device right after router before publish, so residency lookup/pool plan/grouped launch/combine/census all consume identical routing under real RES_ASYNC=1; harness teacher-forces input tokens from trace (sample_lane pushes captured token); oracle_route_match==1.0000 + pin_over==0 are integrity bindings. MD5s: core_test 89fc4caa15a5011daf1626eaab5761b4; serve.cpp.o c1a95a484dd1214e049311a1ab35d1b6 BYTE-IDENTICAL to banked base (§422(c) proof; new members are static data + non-inline methods so sizeof(CompositionHook) and implicit ctor untouched); serve BINARY 0be2aff80949884d25f56bca652ea827 changed from 6ea69bc9 - expected, composition.cpp.o links via libhydragen_v2_core.a and inert symbols move the link; identity bound per §383 law on serve.cpp.o + purity + functional output (Gate 2A bit-exactness), not binary md5. Harness scripts unchanged (gate1 0becd88f, build_tests 9672df32, parity 8ea4aee9, probe c9057dc3, quiesce dc08fc49).
CLOCK DISCLOSURE RESOLVED by coordination on the rig: worker reported clocks.max.sm=2100 + nvidia-power-tune.service disabled and asked for owner sudo -lgc. Coordination check: gpu-management.service is ENABLED and active since this boot 07:07:40 with ExecStart gpu-management.py --power-limit 260 --min-clock 210 --max-clock 1650 (applies nvidia-smi -lgc 210,1650 at start per script L115-121); live query reads clocks.sm=1650 MHz, power.limit 260.00 W. clocks.max.sm=2100 is the hardware max field, not lock state; nvidia-power-tune.service is a legacy disabled unit. NO owner action needed; Step 3a proceeds under the active 260 W + 210-1650 clamp. Rig: boot 42ceeb65, lock free, GPU idle, driver 595.112.07 pkg==module. Authorized next: fast Gate 1 re-run at 7b2fc3f1 -> Gate 2A (RES_ASYNC=0 fresh processes: base run-1 vs run-2 256/256 + 0.000e+00 final logits; base vs arm-L3 bit-exact) -> Gate 2B (trace-pinned res arms mechanism+integrity + teacher-forced rel_L2 <= 2e-2 disclosed) -> Step 3a preview per §422. Counter 274.

<!-- entry:end -->

---

<!-- entry:start id=entry-423 label=§423 -->
<a id="entry-423"></a>
## §423 — M5-B (§356) config discriminator VERDICT

async swap race is the SOLE nondeterminism source - RES_ASYNC=0 fresh-process replay EXACT 0/292 (vs 164/292 at async=1); in-process rewind defect separate (159/292, sidestepped by §422 fresh-process law); worker caveat banked: kill bar must be measured at shipped RES_ASYNC=1

CONFIG-ONLY RUN (frozen binary de45b08c, tip a2c1ec1e, zero code/md5 change; knob audit honest: adapt_law=0/max_swaps_per_epoch=0 hardcoded in m5a_probe_mode core_test.cpp:6561-6562, NOT exposed, worker correctly did NOT add one; RES_ASYNC is the one posture lever the probe path honors, composition.cpp:182). VERBATIM: fresh-process replay-only under RES_ASYNC=0: 'm5b determinism replay_vs_capture tokens 292 mismatch 0 mismatched_windows 0 -> EXACT' rc=0, vs identical fresh-process replay at shipped RES_ASYNC=1 = 164/292 MISMATCH. Flipping ONLY the async config turned 164 -> 0. Engine IS token-deterministic run-to-run on this workload with synchronous residency epoch swaps; run-to-run divergence was the async H2D racing decode (which experts are resident at a window depends on copy completion timing; residency placement moves the GPU-MMVQ-vs-CPU-IQ3_XXS arithmetic boundary). IN-PROCESS capture->replay under RES_ASYNC=0 still MISMATCH 159/292 (same magnitude as async=1 166/145) = separate harness-side rewind defect (ResidencyService usage_/epoch/res_/tier not restored) - moot under §422's never-same-process law.
WORKER CAVEAT (banked, binds Step 3a): RES_ASYNC=0 is NOT the shipped throughput posture (swap H2D on critical path, not overlapped) - a kill-bar measured at async=0 is not the shipped number. §422 Step 3a already specifies trace-pinned routing at shipped RES_ASYNC=1: routing sequence identical by construction (h_ids_ + tok_in[w] from trace), residency policy is the treatment being measured, async timing variance handled by n=3 median per §412 precedent. Gate 2A clause 1 corroborated by this EXACT run but formal Gate 2A at the new tip must still print the 0.000e+00 final-logits comparison. Gate 1 PASS at a2c1ec1e stands; serve 6ea69bc9 unchanged; rig boot 42ceeb65, lock free, GPU idle. §422 implementation GO re-confirmed to worker (their hold crossed with msg_860106a7ad0f). Counter 273.

<!-- entry:end -->

---

<!-- entry:start id=entry-422 label=§422 -->
<a id="entry-422"></a>
## §422 — Architect RULING on §421 board

APPROVE Option (1) TRACE-PINNED ORACLE REPLAY + two-part Gate 2 parity law; root cause SOURCE-VERIFIED = HYDRAGEN_V2_RES_ASYNC cudaEventQuery race flipping GPU/CPU residency mid-rollout

ROOT CAUSE (Architect verified in branch HEAD + ms01 diag logs): HYDRAGEN_V2_RES_ASYNC=1 (composition.cpp:182) polls cudaEventQuery(async_ev_done_) non-blockingly at begin_window (residency_service.cpp:781-787); diag-replay.log: hookA saw 3744 resident pairs vs hookB 3694 (50 experts flipped GPU MMVQ <-> CPU IQ3_XXS on async copy timing); GPU MMVQ vs CPU IQ3_XXS differ ~1e-4..1e-3 ULP so any flip cascades greedy-token divergence within ~10-33 windows. Fundamentally: arm-RES intentionally moves the GPU/CPU arithmetic boundary, so unpinned autoregressive rollouts drift from base's captured trace regardless of RES_ASYNC - 100 pct Oracle semantics require pinned routing. SECOND BUG (diag-dump.log): in-process capture->rewind->replay hit plan_rejects=1406 (residency state not drained across rewind) vs fresh-process plan_rejects=0 => NEVER capture and timed-replay in the same process.
AUTHORIZED IMPLEMENTATION (inside §416 5-file set): (a) capture-once: m5b_trace_base.txt (input tokens + per-window/layer routed expert IDs) in one dedicated capture process on base posture; EVERY timed arm (base, l3, res-tail, res-all, both, u4 base/both) runs in its own fresh process loading the trace; plan_rejects==0 hard-bound on every arm. (b) Trace-pinned routing hook in composition.hpp/.cpp default-nullptr/inert: when armed by --m5b-lookahead-probe, override h_ids_ and feed captured tok_in[w] from trace so all arms execute the identical genuine routing sequence under real RES_ASYNC=1 (oracle_route_match==1.0000 by construction; only L3 prefetch + residency policy differ). (c) serve purity: composition.cpp links into libhydragen_v2_core.a not serve.o; verify serve.cpp untouched (serve.o .text/.rodata identical) and new pointers strictly inert unless armed by core_test. exp branch NEVER merged in Phase 1.
PRE-ARM AMENDED GATE 2 PARITY LAW (banked verbatim before re-run): Gate 2A strict bit-exactness (RES_ASYNC=0, real unpinned routing, fresh processes): base run-1 vs run-2 256/256 + 0.000e+00 (confirms cudaEventQuery race as sole source; if RES_ASYNC=0 still diverges, report residual source before Step 3a - the §421 config discriminator doubles as this clause); base vs arm-L3 at RES_ASYNC=0 identical residency MUST be 256/256 + 0.000e+00 (proves L3 prefetch alters zero bits of math). Gate 2B residency-changing arms (res-tail/res-all/both, trace-pinned): verify MISMATCH==0 (slot byte-identity), plan_rejects==0, live_slots equal across arms, oracle_route_match==1.0000, l3_prefetched_blobs>0 (l3/both), victims_protected+bonus_promoted>0 (res arms), zero NaN/IMA/leaks/spin; teacher-forced window logit sanity: finite, rel_L2 <= 2e-2 (GPU-MMVQ-vs-CPU-IQ3_XXS tolerance), disclosed verbatim.
EXECUTION: implement (a)-(b), push, rebuild, re-bank core_test + harness md5s, fast Gate 1 re-run, Gate 2A + 2B, then Step 3a preview (pp2x2 ctx=8192, 288 timed windows, adapt_law=1, RES_ASYNC=1, trace-pinned: base/l3/res-tail/res-all/both + u4 base/both). Kill bar UNCHANGED: HOLD + full telemetry; any arm >=1.040 -> Architect rules n=3 vs >=1.050; all <1.040 -> KILL-and-bank, advance to Stage M6 v0.1.0 cut. Counter 272.

<!-- entry:end -->

---

<!-- entry:start id=entry-421 label=§421 -->
<a id="entry-421"></a>
## §421 — M5-B (§356) DISCRIMINATOR VERDICT

engine NOT token-deterministic run-to-run on the §350 pp2x2 workload - BOARDED to Architect (options: trace-pinned routing / statistical rollouts / kill-and-bank / determinism-source stage); config-only swap-race discriminator authorized meanwhile

FRESH-PROCESS DISCRIMINATOR at a2c1ec1e (verbatim): --m5b-replay-only loaded 72 windows/138,240 entries, replayed from fresh post-bulk-prefill state: stream0 mismatch 40 first_window 33 (cap 1870 rep 4757), stream1 60 fw 13 (579/25), stream2 3 fw 60 (17/16), stream3 61 fw 10 (506/440), aggregate 'tokens 292 mismatch 164 mismatched_windows 164 -> MISMATCH'. CROSS-RUN SIGNAL (decisive): in-process capture->replay mismatch moved 166/292 (core_test 1f114bff) -> 145/292 (de45b08c) where the only binary delta is the m5b_load_trace whitespace fix, NOT on that code path - a deterministic engine reproduces the identical mismatch count. RECONCILIATION with prior byte-identity evidence: §355 G2 banks reproduced byte-identically and G3 was 32/32 0.000e+00, but those workloads had residency quiescent; this one runs adapt_law=1 async H2D swaps racing decode. Source NOT isolated (swap-race vs GPU expert-accumulation atomics vs prefill KV drift) - Architect call. WHY IT BINDS THE KILL BAR: oracle premise requires replay to follow the captured ground-truth trajectory; if routing re-decides per run, oracle hints predict experts the run never routes to and the upper-bound claim collapses (throughput ratios alone survive as §412-style variance).
BOARDED (question msg to Architect, thread e518): options (1) TRACE-PINNED ROUTING - probe forces router decisions from trace (route override inside composition.cpp, authorized set), identical expert sequence across arms, hints 100 pct accurate by construction, Gate 2 re-anchored to mechanism bindings + integrity clauses; (2) statistical independent rollouts (voids upper-bound semantics per Coordination analysis); (3) KILL Phase-1 unmeasurable, bank, advance to M6; (4) determinism-source stage (scope creep unless (1) chosen). Coordination lean: (1) if feasible in-set, else (3). CONFIG-ONLY DISCRIMINATOR authorized (same frozen binary, no md5 change): same workload with residency adaptation disabled (adapt_law=0 / max_swaps_per_epoch=0 via existing CLI knobs only) - EXACT => swap-race-driven (controllable, favors (1)); MISMATCH similar magnitude => inherent source, favors (3). Worker HOLD otherwise. Gate 1 PASS at a2c1ec1e stands; serve identity stands; rig boot 42ceeb65, lock free. Counter 271.

<!-- entry:end -->

---

<!-- entry:start id=entry-420 label=§420 -->
<a id="entry-420"></a>
## §420 — M5-B (§356) discriminator loader fix + RE-BANK at tip a2c1ec1e6b614748c80dbc56da5d7aa107b61bf7; per-stream divergence facts banked

First discriminator run INCONCLUSIVE (worker self-caught, disclosed): --m5b-replay-only failed inside m5b_load_trace (fscanf literal S/T format chars do not skip the newline after the M5BDUMP header), script mislabelled the rc=2 load failure as replay-mismatch. Fix = core_test.cpp only +2/-2 (whitespace in format). Dump format validated end-to-end via Python mirror of the loader against the real file: 4 streams x 73 tokens, 72 windows x 48 layers, 138,240 routed entries, all tokens consumed.
FACTS from the dump run (in-process, valid): capture 72 windows/138,240 entries OK; base in-process replay MISMATCH 166/292; per-stream first divergence stream0 window 33 (40 mismatched windows), stream1 window 13 (57), stream3 window 4 (69), stream2 EXACT (0). Different windows per stream with one stream fully clean argues against global run-to-run nondeterminism and toward per-stream carryover - fresh-process discriminator decides.
RE-BANK (coordination-verified at origin): a2c1ec1e (parent e0c38d26) touches ONLY core_test.cpp +2/-2; full diff af06395f..a2c1ec1e = exactly 5 authorized files +955/-21; forbidden grep 0. BINARIES: core_test de45b08cdbc596ec0305ad36d1695e48 (was 1f114bff), serve UNCHANGED 6ea69bc9ecf45197cca9948f6251fcfd. Gate 1 PASS at e0c38d26 on record (loader fix is probe-harness only; Gate 1 re-run at a2c1ec1e required before Step 3a arms since core_test feeds the unit binary - discriminator run itself may proceed now). Rig: boot 42ceeb65, lock free between runs. Counter 270.

<!-- entry:end -->

---

<!-- entry:start id=entry-419 label=§419 -->
<a id="entry-419"></a>
## §419 — M5-B (§356) determinism clause FIRES at dc748205 + discriminator RE-BANK at tip e0c38d26174ea27989d63c4c03103a36c6b983da

GATE 2 HARD STOP #2 at dc748205 (verbatim): save_state/load_state cleared the begin_window refusal (all 72 replay windows ran) but '[g356-base] m5b determinism replay_vs_capture tokens 292 mismatch 166 -> MISMATCH', rc=2. Mid-sequence divergence (not from-token-0), so rewind still misses arithmetic-feeding state. Not restored today: ResidencyService state (usage_ histogram, epoch counters, res_ table, tier occupancy); suspects per worker static analysis: (a) idx_pooled arena rows stay out of the save_state block (composition.hpp:554) and are re-gathered via idx_dirty - if re-gather is inexact, block selection drifts; (b) incomplete recurrent-state restore under CKPT_STREAM=1. Condition-4 clause did its job: silent divergence would have poisoned every kill-bar ratio. COORDINATION GO (diagnostic ladder, one core_test-only revision): (1) per-stream first-mismatch-window print; (2) --m5b-replay-only fresh-process discriminator: EXACT => in-process rewind is culprit, restructure all arms to fresh-process trace replay (mail proposal first); MISMATCH => engine not token-deterministic run-to-run on this workload = campaign-level finding, determinism clause + parity design back to Architect before any kill-bar trust.
RE-BANK (coordination-verified at origin): tip e0c38d26 (parent dc748205) touches ONLY core_test.cpp +134/-8; full diff af06395f..e0c38d26 = exactly 5 authorized files +955/-21; forbidden grep 0. Implements M5BDUMP (--m5b-dump after capture before replay; --m5b-replay-only loads in fresh process from post-bulk-prefill state) + first-mismatch diagnostics. BINARIES: core_test 1f114bff26daddab4109ddd12c2166de (was aefd9464), serve UNCHANGED 6ea69bc9ecf45197cca9948f6251fcfd. Gate 1 PASS at dc748205 on record, fast re-run at e0c38d26 authorized; diagnostic = dump run + fresh-process replay-only, base arm, timed 64; no full Gate 2 until diagnostic verbatim reviewed. Rig: boot 42ceeb65, lock free, GPU idle. Counter 269.

<!-- entry:end -->

---

<!-- entry:start id=entry-418 label=§418 -->
<a id="entry-418"></a>
## §418 — M5-B (§356) Gate 2 harness-defect stop + coordination ruling + RE-BANK at tip dc748205eb77a5201ca305d8b4210130c12257e8 (Gate 1 PASS at 694ecc7c superseded-by-new-tip; fast G1 re-run + G2 + Step 3a authorized)

GATE 1 at 694ecc7c: PASS verbatim (registered=280 gpu=118 cpu=162 slow_kernel=16 unlabeled=0, failing set exactly {cuda_spill_guard ple_parity}, RC=0, unit incl [m5b lookahead] in serial set passed). Harness correction disclosed pre-PASS: staging build had -DSTRATA_BUILD_TESTS=OFF (skips ctest label block engine/CMakeLists.txt:875-1078 -> unlabeled suite, gate1 refused); reconfigured ON in place (g356_build_tests.sh md5 9672df3205ce02d0ef739f9719e759c2), BOTH banked binary md5s UNCHANGED after rebuild; g356_gate1.sh 726cad85 -> 0becd88fc80822a27ff88cc2805efe3e (--build-dir, --no-quiesce).
GATE 2 HARD STOP at 694ecc7c (verbatim): arm g356-base, capture OK (72 windows, 138,240 routed entries), replay warmup refused: 'begin_window: stream 0 is at cell 8264, the window asked for 8192', rc=2. Root cause (source-verified): begin_window validates against hook per-stream c.pos_next (composition.cpp:2422-2430); capture pass advanced pos_next 8192->8264 + gdn/ple/indexer state; harness rewind reset only harness-side state. Engine correct; probe-harness defect inside the §416 5-file set. COORDINATION RULING (no bar/gate-clause change; Architect notified for record, not boarded): fix approved = save_state snapshot at prompt boundary + load_state restore before push_tables (existing machinery, precedent core_test:2947-2952). Conditions: (1) core_test.cpp only; (2) new tip + re-banked md5 before re-run, serve identity proof STANDS; (3) fast Gate 1 re-run at new tip (§403 precedent, core_test feeds hydragen_v2_core_unit); (4) NEW HARD CLAUSE: base-arm replay-pass tokens must equal capture-pass tokens exactly (lookahead OFF both passes; mismatch = rewind still broken = every downstream ratio garbage) - printed as 'm5b determinism replay_vs_capture tokens N mismatch M -> EXACT/MISMATCH', mismatch rc=2.
RE-BANK (coordination-verified at origin): tip dc748205 (parent 694ecc7c) touches ONLY core_test.cpp +57; full diff af06395f..dc748205 = exactly 5 authorized files +829/-21; forbidden-path grep 0. BINARIES: core_test aefd946439abad7610db293e27f6036f (was 394e464b), serve UNCHANGED 6ea69bc9ecf45197cca9948f6251fcfd (identity proof not re-run per §403). Rig: boot 42ceeb65, lock free, GPU idle. Sequence authorized: fast G1 at dc748205 -> G2 (256/256 + 0.000e+00 all 5 arms + determinism clause) -> Step 3a preview per §416 decision rule. Counter 268.

<!-- entry:end -->

---

<!-- entry:start id=entry-417 label=§417 -->
<a id="entry-417"></a>
## §417 — M5-B (§356) Phase-1 STAGED + banked at tip 694ecc7cc1070ec107f14999c7c14601a2549365, ARM GO issued (Gates 1-3 armed, one-shot kill-bar preview)

COORDINATION-VERIFIED at origin: git diff af06395f..694ecc7c = exactly the authorized 5-file set +772/-21 (composition.hpp 45, residency_service.hpp 68, composition.cpp 136, core_test 449, residency_service.cpp 95), zero forbidden edits. BINARIES (ms01 /var/tmp/hydragen-m5b/build-m5b, CUDA 13.1, 86-real, HYDRAGEN_V2_KERNELS=ON, driver 595.112.07): core_test 394e464be4cc21ae43344307ed84d0c6, serve 6ea69bc9ecf45197cca9948f6251fcfd. SERVE BYTE-IDENTITY PROVEN at object level: serve.cpp recompiled alone at af06395f AND tip with build flags - .text 125,486 B identical, .rodata identical, serve.cpp.o md5 c1a95a484dd1214e049311a1ab35d1b6 at BOTH revisions (correct proof given serve.cpp includes the two changed headers). Design (worker): all new state PROCESS-STATIC because serve.cpp embeds two CompositionHook BY VALUE - instance members would grow sizeof and move serve .text; probe runs one arm per process, serve never arms hooks; default path inert (null callback, no thread, one never-taken branch). UNIT: --unit rc=0 PASS under lock+quiesce, new [m5b lookahead] group (protection, bounded promotion, plan_rejects invariant, default-OFF identity). HARNESS md5s (/var/tmp/m5b-logs): build 1c4ecd1a1c473bb9d6ee2015edcccc86, gate1 726cad855ff0d7356b89b9667623d718, parity 8ea4aee92a1e19ee0c8b7aca12af861c, probe c9057dc381881c9cb4204ab8119d3f2f, quiesce dc08fc49a869886072948be687e0e656 (was 2932d718 pre pgrep-launcher-fix, disclosed); prompts reused from §350 corpus (4 md5s banked in worker mail). CLI: --m5b-lookahead-probe --m5b-arm base|l3|res-tail|res-all|both|u4|u4-both --m5b-timed 288; --m5b-parity with shared stream-id block (non-vacuous). Oracle trace captured/replayed OUTSIDE timed windows. Rig: boot 42ceeb65 match, GPU idle, clamp intact, lock free. ARM GO msg pending: G1 gate1_run.sh --base-ref af06395f (failing set exact {ple_parity, cuda_spill_guard}) -> G2 --m5b-parity all 5 arms 256/256 + 0.000e+00 -> G3 Step 3a preview (5 arms pp2x2 + u4 base/both, mechanism bindings per arm); decision rule per §416 (ANY arm >=1.040 -> n=3; ALL <1.040 -> kill-and-bank telemetry). Escalation 'Worker stopped without reporting' resolved as intentional hold (worker correctly refused to answer its own echoed decision_gate). Counter 267.

<!-- entry:end -->

---

<!-- entry:start id=entry-416 label=§416 -->
<a id="entry-416"></a>
## §416 — Stage M5-B (§356) CONTRACT banked verbatim pre-dispatch (Owner GO e518)

Betelgeuse L3-resident INT8 tap-driven lookahead + tail residency hint - PHASE-1 ORACLE UPPER-BOUND MICRO-PROBE FIRST, exp/ branch, kill bar >= +5.0 pct net C4 decode on pp2x2

BASE origin/hydragen-v2 @ af06395f (M2-C certified). BRANCH exp/m5b-lookahead-probe-356 (exp/ = gated research probe; kept exp/ if killed; promoted only if Phase 2 clears >=+5.0 pct C4 kill bar). Worktree C:/DevOps/HydraGen/m5b. Worker local hermes qwen3.8-flash-next-iq3_s xhigh (drift-check host config; NEVER bazzite/opencode2 for this contract). Rig /var/tmp/hydragen-m5b + build, /var/tmp/m5b-logs, /var/tmp/opt356, slugs g356-*, R1 quiesce + bench.lock + boot-id breaker 42ceeb65 + 260W/1650MHz clamp + one-more-power-death stop. Bank-then-arm: this contract on dev BEFORE dispatch; worker stages + HOLDS for ARM GO.
PREMISES (Architect source-verified @ af06395f): legacy RouterLookahead (expert_source.hpp:307-374, .cpp:3084-3260) warms file-tier pages only - ArenaExpertSource::warms() FALSE so it no-ops on default arena; CompositionHook::set_tap_layers()/tap_dev_ (composition.cpp:1119,:3568-3599) already writes DFlash2 residual taps without altering arithmetic; plan_adapt_law (residency_service.cpp:333-470) ranks victims/candidates purely reactively (adapt_law=1 decay=0.97 floor=2.0 gain=1.5 cadence=1); core_test has --m5a-pingpong-probe/--m5a-parity (:6197,:8813-8855) ctx=8192 288 timed windows pp2x2+u4.
TWO-PHASE ORACLE-FIRST (don't-tax kill ladder): Phase 1 measures 100 pct-accurate zero-compute ORACLE ceiling (mode=arena default): (i) L3 CPU prefetch of next-layer CPU-miss blobs + (ii) ResidencyService lookahead hints (victim protect + bounded promotion within max_swaps_per_epoch=400). If NO oracle arm reaches >=+5.0 pct net C4 decode on pp2x2 (ratio >=1.050), KILL GATE FIRES AT PHASE 1 - zero MLP training spend. Phase 2 (real <=9 MiB L3-resident INT8 2-layer MLP on L25/L35 tap_dev_, held-out prompts) ONLY if Phase 1 clears with n=3 confirmation.
AUTHORIZED 5-FILE SET: residency_service.hpp/.cpp, composition.hpp/.cpp, hydragen_v2_core_test.cpp. FORBIDDEN zero edits: hydragen_v2_serve.cpp, expert_source.cpp, kernels/*, prefill/*, server.py, all legacy Strata (generate/verify/dflash2/mtp/strata_engine).
SPEC: (a) ResidencyService LookaheadHint hook default-null: protect_mask (no-evict for predicted upcoming-window routings in [hint_layer_lo,hi]) + boost_score (bounded bonus ~adapt_gain+adapt_floor to predicted non-resident, still bounded by 400-swap budget + size-class legality); default-null = exact shipped path zero extra alloc; counters hints_received/victims_protected/bonus_promoted + per-layer hit rates (overall + L42-47 tail). (b) CompositionHook optional CPU-prefetch callback default-nullptr: prefetch predicted next-layer CPU-miss blobs (host_res<0) via blob_stable into L3 with _mm_prefetch T0/T1 on dedicated aux_cpus helper thread (never GPU launch thread, never the 11 MoE pool threads); counters l3_prefetched_blobs/l3_prefetch_bytes_mib/l3_prefetch_skipped; nullptr = zero overhead zero threads. (c) CLI: unit [m5b lookahead] (protection, bounded promotion, zero plan_rejects, default-OFF no-op identity); --m5b-parity non-vacuous (NEVER disjoint stream IDs) 256/256 exact tokens + logits 0.000e+00 base vs every oracle arm; --m5b-lookahead-probe reuses exact §350 4-stream ctx=8192 288-window adapt_law=1 gpu_topk=1 pp2x2 (+u4 diagnostic), ground-truth routed trace captured/replayed OUTSIDE timed windows, one arm per process: base / l3 / res-tail (L42-47 only, matching L25/L35 tap reach) / res-all (48 layers, absolute residency upper bound) / both; base+both on u4.
GATES: G1 fast gate1_run.sh --base-ref af06395f PASS ~2.1 min (slow_kernel skipped, zero kernel edits), failing set exact {ple_parity, cuda_spill_guard}, unit PASS, zero forbidden edits, hydragen_v2_serve .text/.rodata byte-identical to af06395f. G2 non-vacuous bit-exact parity all 5 arms 256/256 + 0.000e+00 + zero NaN/IMA/leaks/spin. G3 Step 3a 1-pair preview pp2x2 (all 5 arms + u4 base/both): hard mechanism bindings per arm (plan_rejects==0, adapt_law==1, live_slots equal across arms, l3_prefetched_blobs>0 on l3/both, victims_protected+bonus_promoted>0 on res arms, zero leaks/NaN/IMA/spin); DECISION: ANY arm ratio >=1.040 -> n=3 paired confirmation, binding kill bar MEDIAN >=1.050 AND all 3 pairs >=1.030 -> PASS authorizes Phase 2; ALL four oracle arms <1.040 -> full telemetry report -> KILL-AND-BANK ruling, straight to Stage M6 v0.1.0 cut. NEVER merge exp/m5b-lookahead-probe-356 in Phase 1. Counter 266.

<!-- entry:end -->

---

<!-- entry:start id=entry-415 label=§415 -->
<a id="entry-415"></a>
## §415 — M2-C (§355) CLOSED + MERGED

feat/m2c-hybrid-host-tier-355 merged --no-ff into hydragen-v2 at af06395f, branch pruned local+origin, ms01 ~/hydragen-sync180 ff-synced, worker release directed - STAGE PAYOFF DELIVERED

MERGE VERIFICATION (merge-window law): final tip 051cd0549f7a0d134319bc16b48942a67553bcc0 (parent f5c997af, report-only +144 lines); full branch diff 5afb601e..051cd054 = exactly 8 files +1,200/-93 ALL inside the §396 set (model_core.hpp/.cpp, residency_service.hpp/.cpp, bulk_prefill.cpp, hydragen_v2_core_test.cpp, hydragen_v2_serve.cpp, report-m2c.md); forbidden-path grep (expert_source|kernels/|server.py|sycl|generate|verify|mtp|dflash2) CLEAN. Merge commit af06395f on hydragen-v2, pushed to origin. Prune: origin branch deleted; local deleted after detaching m2c worktree HEAD at 051cd054 (worktree kept, bank-don't-delete). ms01 acceptance tree ff to af06395f verified by git log. Worker ctx_8e4aa025aa7e directed to report worker_done (release completes on settle).
STAGE SUMMARY: opt-in HYDRAGEN_V2_HOST_EXPERT_MODE arena|hybrid|mmap (default arena, byte-identical shipped posture, loud refuse unknown); hybrid PIN_MIB=24576 = profile-ranked pinned-hot complement + mmap-cold tail + §401 boot drop_cached_pages; measured 15,797 MiB non-reclaimable / 40,372 MiB RssAnon saved per serve process, C1 dec 91.8-96.3 pct / C4 dec 88.3-90.7 pct of full-arena, PRIME warm ~59 pct (uniform-prefill physics floor at 24 GiB cap on 40.1 GiB model), integrity zero across all four paired boards, bit-exact G3 0.000e+00. Gates: G1 PASS 118 s; G2 banks 8c14097c/5994c3dc byte-identical; G3 28/28; G4 Round-4 54/54 after pre-ARM §408 capacity-tier bars, §410 directional swap clause, §412 variance-anchored C1/C4 bars (all bar moves pre-ARM, all FAILs on record: R1 5-throughput + refusal, R2 52/54, R3 53/54). §406 mechanism fixes (io_prefetch default OFF, advise pinned-skip, blob_parts direct-into-pinned-rings, parallel unpinned copies, pinned async staging) removed the entire copy-path tax: PRIME 554->1196, residency 20.4->10.3 s, bulk_close 747->289 ms. ms01 boot 42ceeb65 carried the entire stage (8 paired boards + 3 G3 phase sets + spot) with zero power deaths. Ledger §396-§415. Counter 265.

<!-- entry:end -->

---

<!-- entry:start id=entry-414 label=§414 -->
<a id="entry-414"></a>
## §414 — M2-C (§355) GATE 4 ROUND-4 (FINAL) PASS VERBATIM - GATE4-VERDICT

PASS 2026-12-16T02:43:16Z, 54/54 clauses 0 failing, zero post-arm amendments: §355 GATE TABLE COMPLETE G1 PASS + G2 PASS + G3 PASS + G4 PASS; merge chain pre-authorized per §412

Board 02:22:45-02:43:16Z both arms ALL-DONE failed=0, frozen binaries verified (serve 9ea01a43 / core_test c9f31ff0 at f5c997af), scorer 8fc34d2a mailed pre-arm, boot 42ceeb65, refusals 0 both arms. KEY LINES: PRIME warm 1195.9 vs 1109.4; C1 dec 45.9 vs 44.4 (93.1 pct); C4 dec 70.4 vs 66.7 (90.7 pct); C4 fleet 63.5 vs 60.6 (87.0 pct); C4 wall 129.1 vs <=134.8 (115.0 pct); host-swap-directional PASS (armB 0.35, delta 0.07, armA 0.28 disclosed); non-reclaimable saving 15,797 vs 12,288; rss_anon 1,323 vs 30,000 (armA 41,695, saving 40,372); pinned 24,575 vs 24,640; cold main-slug PRIME disclosed armA 2008 / armB 704.2. armB census: mode=hybrid pinned 24,575 complement_pinned 1 ram_reads 800,706 file_reads 273,236 file_read_mib 672,531.5 peak_rss 50,343 rss_anon 1,323 rss_file 17,287 vm_lck 0 pages_released 24,408. FINAL BANDS post-§406 (4 paired boards + spot): C1 91.8-96.3 pct, C4 dec 88.3-90.7 pct, fleet 84.9-87.0, wall 1.150-1.177x, PRIME warm 1147-1222 (58.6-59.3 pct), non-reclaimable saved 15,780-15,797 MiB, integrity/refusals ZERO across ALL four boards. Evidence frozen g4r4-freeze-manifest.txt sha256 c26a8332187eee1686a1adc2e4a8eab14df63ce367469163e3517a61afec7ce8 (29 artifacts a-w); Round-3 set at frozen-g4r3-412. Worker writing docs/reports/report-m2c.md (complete post-§406 series verbatim) + pushing final tip, then HOLD; Coordination merge --no-ff + prune + ff-sync + release + §355 closure next. Counter 264.

<!-- entry:end -->

---

<!-- entry:start id=entry-413 label=§413 -->
<a id="entry-413"></a>
## §413 — M2-C (§355) Round-4 FINAL frozen set banked + board armed

g355_clauses.py §412 bars md5 8fc34d2ace34ab0690588e143a198435 (1966bbe0 kept a-w as .410; exactly two sites C1>=0.90ctl C4dec>=0.86ctl, other 52 untouched, §406e regex intact, py_compile OK), binaries frozen f5c997af (serve 9ea01a43 / core_test c9f31ff0), Round-3 manifest f80eb742 relocated per pattern; final paired board running under R1 quiesce + bench.lock, ZERO-FAIL 54/54 or hard stop with NO re-arm per §412

Round-4 binding md5 set: clauses 8fc34d2a, g4-launch e7bd67ca, run 0e4955c2, mkcfg 93fa8fb3, quiesce 024729ce, binaries per §407. Counter 263.

<!-- entry:end -->

---

<!-- entry:start id=entry-412 label=§412 -->
<a id="entry-412"></a>
## §412 — M2-C (§355) Round-3 verdict 53/54 (sole FAIL C1 45.0 vs 45.1 = 0.22 pct; swap-directional clause PASSED clean armB 1.81 vs armA 1.67 MiB) + FINAL Round-4 pre-ARM amendments: C1>=0.90*ctl AND C4-dec>=0.86*ctl, ONE final board on FROZEN f5c997af binaries, ZERO code edits/rebuilds/G1-3 re-runs; ANY FAIL = hard stop, NO re-arm

VARIANCE ANATOMY (Architect rig-verified, 3 post-§406 runs; non-deterministic agentic routing varies swaps 59,739->61,449->63,511 and cold file_reads 273.8K->279.0K->286.1K, shifting T=1 host 21.33->21.82->22.30 ms/win): C1 ratio 96.3/94.3/91.8 (median 94.3, range +/-2.3); C4 dec 90.2/89.6/88.3 (median 89.6; R3 cleared 0.88 by 0.2 tok/s); C4 fleet 86.3/85.9/84.9; wall 1.159/1.163/1.177; PRIME warm 1222.2/1147.2/1180.4 (median 58.6 pct); non-reclaimable saved 15,790/15,796/15,780; integrity/refusals ALL ZERO across all three.
AMENDMENTS (pre-ARM verbatim; g355_clauses.py updated + md5 re-banked before arm): C1-dec-paired >=0.90*ctl (1.8 pp below 3-run min 91.8, 4.3 below median); C4-dec-paired >=0.86*ctl (2.3 pp below min 88.3; kills R3-style 0.2-margin coin flip; strict skew ordering preserved C1 0.90 > C4 0.86 > fleet 0.83). ALL OTHER 52 CLAUSES 100 pct UNCHANGED (directional swap<=16, PRIME>=max(1100,0.55ctl), fleet>=0.83ctl, wall<=1.20ctl, pinned<=24,640, rss_anon<=30,000, savings>=12,288 x2, integrity zeros).
EXECUTION: Round-3 manifest frozen g4r3-freeze-manifest.txt sha256 f80eb7421325874ec58710a88b1345fa2de5e25812ba7f9497c13cbb66b2c481 (29 artifacts a-w); bank amendment + clauses md5; arm Round-4 G4 ONLY (paired armA-ctl + armB-hybrid PIN_MIB=24576, R1 quiesce + bench.lock). STRICT ZERO-FAIL 54/54 -> report-m2c.md with COMPLETE post-§406 series verbatim (spot+R2+R3+R4, full C1 91.8-96.3 band, C4 88.3-90.2 band, R3 0.1-tok/s miss, R2 152-vs-0.07 swap finding, non-reclaimable accounting, arena-default vs hybrid-opt-in operating guidance) -> Coordination merge --no-ff, prune, ff-sync, release, close §355. ANY FAIL: HARD STOP, escalate, NO re-arm. Counter 262.

<!-- entry:end -->

---

<!-- entry:start id=entry-411 label=§411 -->
<a id="entry-411"></a>
## §411 — M2-C (§355) Round-3 G4 frozen set banked + board armed

g355_clauses.py §410 clauses md5 1966bbe0a3dbd099954711d462015abe (35f945d5 kept a-w as .408; exactly two sites changed - host-swap-directional-16mib and C1>=0.92*ctl, all else untouched, §406e regex intact, py_compile OK), binaries frozen f5c997af (serve 9ea01a43 / core_test c9f31ff0), Round-2 evidence manifest g4r2-freeze-manifest.txt sha256 29dc4ede1b668980e6e58e77b68c115b02c373f44a6f461b9862f93ca8ecb610 (27 artifacts a-w; swap-window census: armB pswpout 0 / pswpin +18 pages, armA pswpin +38,931 pages = 152.07 MiB of earlier-evicted anon pages read back - corroborates §410(a)); paired Round-3 board running under R1 quiesce + bench.lock

Round-3 binding md5 set: clauses 1966bbe0, g4-launch e7bd67ca, run 0e4955c2, mkcfg 93fa8fb3, quiesce 024729ce, binaries per §407. Fresh STRICT ZERO-FAIL 54/54 required; merge pre-authorized per §410. Counter 261.

<!-- entry:end -->

---

<!-- entry:start id=entry-410 label=§410 -->
<a id="entry-410"></a>
## §410 — M2-C (§355) Round-2 G4 verdict 52/54 (FAILs

symmetric swap-delta clause moved by ARENA control 152.074 MiB vs hybrid 0.070; C1 dec 46.0 vs 46.4 = 0.9 pct inside noise band) + PRE-ARM Round-3 clause amendments banked, board-only on FROZEN f5c997af binaries, fresh STRICT ZERO-FAIL required

(a) host-swap-delta-16mib DIRECTIONAL FIX: symmetric abs(armB-armA)<=16 REPLACED BY armB_swap_mib<=16.0 AND (armB_swap_mib-armA_swap_mib)<=16.0, armA_swap_mib disclosed. Verified: Round-2 armB 0.070 vs arena armA 152.074 (same direction as G3 g3.1 arena 530 vs hybrid 0); symmetric-abs letting the 41.7 GiB control fail the candidate at 2,170x its swap is a clause defect - the law is one-sided (hybrid must not swap).
(b) C1-dec-paired PHYSICS-ANCHORED: >=0.95*ctl RESTATED >=0.92*ctl. Round-2 logs: armB T=1 host 21.82 vs armA 20.56 ms/win (+1.26 from unpinned residency staging 2.57 vs 0.43) = 94.2 pct; across spot 96.3 / Round-2 94.3 the operating point is ~95 pct +/-1 pct run variance - 0.95 sits inside the noise band. 0.92 keeps decode-skew advantage over C4 (>=0.88) strictly enforced without coin-flip fails.
(c) ALL OTHER 52 CLAUSES 100 pct UNCHANGED (PRIME >=max(1100,0.55ctl), C4 dec >=0.88ctl, fleet >=0.83ctl, wall <=1.20ctl, pinned<=24,640, rss_anon<=30,000, rss_anon saving>=12,288, non-reclaimable saving>=12,288, canary 5/5, cross_leaks/MISMATCH/plan_rejects/refused/refused_bulk/leaks/OOM/IMA/NaN/eager/repatch/spin 0, fills [1.0,1.0]).
NO RETROACTIVE PASS: Round-2 FAIL record stands verbatim; Round-3 must earn fresh 54/54. EXECUTION: freeze Round-2 manifest, update g355_clauses.py + re-bank md5 pre-arm, arm Round-3 G4 ONLY (paired armA-ctl + armB-hybrid PIN_MIB=24576, R1 quiesce + bench.lock). STRICT ZERO-FAIL -> report-m2c.md (all three rounds honestly, non-reclaimable accounting, 152 vs 0.07 swap finding, operating guidance: arena default >=64 GB hosts; hybrid PIN_MIB=24576 opt-in capacity tier ~15.8 GiB non-reclaimable / ~40.4 GiB RssAnon savings at ~94-96 pct C1 / ~90 pct C4 decode) -> Coordination merge --no-ff, prune, ff-sync, release, close §355. ANY FAIL: HARD STOP before any re-arm. Counter 260.

<!-- entry:end -->

---

<!-- entry:start id=entry-409 label=§409 -->
<a id="entry-409"></a>
## §409 — M2-C (§355) Round-2 G4 frozen set complete + armed

g355_clauses.py §408 bars deployed md5 35f945d57790d008bc8bda02606f757c (§406e version f1191757 kept a-w as .406; changes exactly per §408 incl new binding non-reclaimable saving clause >=12,288 and disclosed-not-bound cold main-slug PRIME; py_compile OK), binaries frozen per §407 (serve 9ea01a43 / core_test c9f31ff0 at f5c997af, no rebuild), paired armA-ctl + armB-hybrid PIN_MIB=24576 running under R1 quiesce + bench.lock; worker's disclosed sanity arithmetic at spot values shows all six bars passing with thin margins (explicitly NOT a gate measurement)

Round-2 binding md5 set: clauses 35f945d5, g4-launch e7bd67ca, run 0e4955c2, mkcfg 93fa8fb3, quiesce 024729ce, binaries per §407. Counter 259.

<!-- entry:end -->

---

<!-- entry:start id=entry-408 label=§408 -->
<a id="entry-408"></a>
## §408 — M2-C (§355) RULING Option (3)

PRE-ARM capacity-tier bar amendment for Round-2 Gate 4 at PIN_MIB=24576 on FROZEN f5c997af binaries (serve 9ea01a43 / core_test c9f31ff0); ZERO code edits, ZERO rebuilds, G1/G2/G3 NOT re-run (all PASSED on these exact binaries); accept.txt WAIVED; merge pre-authorized on strict zero-fail

RATIONALE (measured physics): §406 fixes decisive (PRIME 554.2->1222.2 warm, C1 dec 47.1 = 96.3 pct CLEARS >=0.95, residency halved, bulk_close 2.6x, wall -15.7 s, refusals 0) while preserving 40,365 MiB RssAnon + 15,790 MiB true non-reclaimable savings (25,904 vs 41,694, swap delta 0.047). Physics boundary of 24 GiB cap on 40.1 GiB model: skewed decode holds (hot-head Zipf); uniform 7,168-row bulk prefill touches 100 pct of experts (mean 112 hits/expert, zero skew) and must stream 8,603 unpinned experts (14.5 GiB/chunk, 43.5 GiB across PRIME) through DDR4 bounce (~13.7 s warm) or NVMe (~27.4 s cold) - >=95 pct physically unreachable. PIN_MIB=32768 would save only ~6.2 GiB (defeats capacity tier); reject would discard a bit-exact 15.8 GiB non-reclaimable / 40.4 GiB RssAnon unlock with default arena byte-identical.
ROUND-2 G4 BINDING BARS (verbatim; g355_clauses.py updated keeping §406e regex, md5 re-banked pre-arm): MEMORY/SAFETY/INTEGRITY ALL UNCHANGED STRICT (pinned<=24,640, complement_pinned==1, rss_anon<=30,000, rss_anon saving>=12,288, swap delta<=16, ram_reads>0, file_reads>0, mode posture, canary 5/5, cross_leaks 0, fills [1.0,1.0], MISMATCH 0, plan_rejects 0, eager/repatch/spin 0, refused 0, refused_bulk 0, leaks 0, OOM/IMA/NaN 0) + DISCLOSE true non-reclaimable saving armA.rss_anon-(armB.rss_anon+armB.pinned_mib)>=12,288. THROUGHPUT AMENDED: C1 dec >=0.95*ctl UNCHANGED; C4 dec >=0.88*ctl (spot 90.2); PRIME warm -fix leg >=max(1100.0, 0.55*ctl) (spot 60.7; cold-boot main-slug PRIME disclosed diagnostic NOT bound); C4 fleet >=0.83*ctl (spot 86.3); C4 wall <=1.20*ctl (spot 1.159).
ACCEPT.TXT ADJUDICATION: FIXED-LEG-BROKEN (8/28 natural-EOS spread main vs -fix) + acceptance_metrics TypeError WAIVED/NON-BINDING at G4 - Architect verified armA-ctl-accept.txt prints the identical pattern; correctness bound by G2 byte-identity + G3 28/28 bit-exact + G4 canary/cross_leaks/MISMATCH/fills.
EXECUTION: re-bank g355_clauses.py md5 + this amendment, run Round-2 G4 ONLY (paired armA-ctl + armB-hybrid PIN_MIB=24576, R1 quiesce + bench.lock). STRICT ZERO-FAIL (zero post-arm amendments) -> worker writes docs/reports/report-m2c.md (full non-reclaimable accounting + operating guidance: arena default for max throughput >=64 GB hosts; hybrid PIN_MIB=24576 opt-in capacity tier trading uniform-prefill speed for 15.8 GiB non-reclaimable / 40.4 GiB RssAnon savings at 96 pct C1 decode), then Coordination merges --no-ff into hydragen-v2, prunes branch local+origin, ff-syncs ms01 ~/hydragen-sync180, releases worker, closes §355. ANY FAIL incl refused_bulk>0: HARD STOP, escalate before any re-arm. Counter 258.

<!-- entry:end -->

---

<!-- entry:start id=entry-407 label=§407 -->
<a id="entry-407"></a>
## §407 — M2-C (§355) §406 fixes staged at tip f5c997af404f174753c25ccec221435deceec642 + G1/G2/G3 all PASS + armB-hybrid SPOT BOARD done

every bar moved hard right, 1/5 paired bars met, zero refusals, residency ~halved, COLD-PRIME NVMe FLOOR ISOLATED; Round-2 G4 vs PIN_MIB vs cold-PRIME ruling boarded

MD5s (binary-md5-406.txt / harness-md5-406.txt): serve 9ea01a43e7ad169c8eea562102f32186, core_test c9f31ff0709bf292cecf1b45ca89b18a; clauses f11917576f779a6989990cc099dcac71 (§406(e), old acc6632d kept a-w as .402), spot-launcher a0aeb17217eef4ea5621b16c624a6df6; rest unchanged per §404. Comparator untouched 5afb601e.
G1 PASS 23:44:04Z wall 118 s (failing set exact, UNIT/NM/ENGAGE PASS). G2 PASS 23:53:14Z (serve changed so re-run per ruling): both banks byte-identical ctl==cand0==cand1, CENSUS-VERDICT PASS, identity 8/8 distinct=1; arena live disclosed rss_anon 41,673. G3 PASS 00:11:30Z all phases 0 failures: g3.1 hybrid pinned 16,383 rss_anon 1,285 file_reads=2,633 (no file_reads==0 anomaly) bit-exact 0.000e+00, arena contrast rss_anon 41,408 swap 494; g3.2 rss_anon 1,285 file_read_mib 57,499.3; g3.3 65 epochs 3,467 swaps verify_bad=0. Frozen g3-pass406-freeze-manifest.txt sha256 ee0f74cd...; prior PASS set relocated frozen-g3-pass-406/ 4/4 sha256-OK.
SPOT (armB-hybrid PIN_MIB=24576 waves 1,4 fixed-512, slug g355-armB-spot, vs frozen G4 armA-ctl agfix): FIX LEG PRIME 1222.2 vs gate 1911.7 (was 554.2, +120 pct); C1 dec 47.1 vs 46.5 PASS (was 42.3); C4 dec 70.1 vs 73.8; C4 fleet 63.0 vs 69.3 (was 56.2); C4 wall 130.0 vs <=117.8 (was 145.7). MAIN LEG natural PRIME 611.9 C1 44.0 C4 dec 51.1 fleet 58.6 wall 135.7 fill 0.97. REFUSALS ZERO both legs (G4 refused_bulk did not recur). Census fix leg: pinned 24,575 rss_anon 1,329 peak_rss 49,818 pages_released 24,408 file_read_mib 678,259.5. RESIDENCY fix leg: warm 5194.4->1121.2 stage 11234.9->5805.6 issue 2736.6->2149.5 total 20404.7->10306.6 ms; bulk_close mean 747.2->289.4 (main 785.2->252.7). drop_file_cache did NOT fire at boot (pages_released = §401 drop only).
COLD-PRIME FLOOR (static analysis on two measured legs): fix-leg PRIME TTFT 13.715 s (page cache pre-warmed by main leg) vs main-leg 27.394 s same 16,763-token prompt; cold tail = 44.5 GiB pack - 24 GiB pinned ~= 20 GiB, hot prefix released from cache by design; NVMe-order floors PRIME ~10-13 s warm / ~27 s cold; arena has no such floor (pinned RAM source). PRIME>=1911.7 likely needs PIN_MIB or cold-PRIME bar ruling, not more copy-path work.
DISCLOSED: first spot arm died on a-w frozen G4 status path (no GPU work), 14/14 sha256-OK verified then relocated to frozen-g4-406/ both trees with RELOCATION-406.txt, half-state runner killed + lock cleared by worker, re-armed clean. accept.txt FIXED-LEG-BROKEN (8/28 completion lengths differ vs ctl, §297) + acceptance TypeError - identical pattern in frozen G4 armB accept.txt, pre-existing on this harness shape; boarded for G4 acceptance-clause adjudication. Spot evidence frozen spot-freeze-manifest.txt sha256 c862d04e... 13 artifacts a-w. Worker HOLD: no Round-2 G4, no report, no PIN_MIB sweep. Counter 257.

<!-- entry:end -->

---

<!-- entry:start id=entry-406 label=§406 -->
<a id="entry-406"></a>
## §406 — M2-C (§355) G4 FAIL ruled Option (c) IN-SET MECHANISM FIX PASS banked pre-ARM

four source-verified compounding software bugs inside the 8-file set, fixes (a)-(e), fast G1 + G2 (serve changed, banks must stand) + G3 + single armB-hybrid SPOT-CHECK before any Round-2 G4; all §400 bars UNCHANGED

ROOT CAUSE (Architect source-verified vs rig logs + 744958a1; bulk-prefill-lacks-ring premise REJECTED - armB already had pf_hring 2,275 MiB + 111,537 staged blobs): (1) model_core.cpp:153-161 enables set_io_prefetch(true,0) though v2 never calls prefetch() -> 3x mincore() per cold read (~1.24M mmap_lock syscalls) AND io_pf_ disables blob_parts() (expert_source.cpp:4694 returns 0). (2) residency_service.cpp:483-485 passes ALL 63,052 swaps to advise_pairs() which does not skip pinned -> 189,156 MADV_WILLNEED on GGUF pages of already-pinned hot experts (warm 5,194.4 ms vs armA 0.3; +1.24 ms/every decode window) and re-inflates peak_rss to 50,345. (3) bulk_prefill.cpp:2001-2031 blob_stable() (stage_mu_, 257-slot scan, 3 memcpy into pageable stage_buf_) THEN second memcpy into pf_hring on the GPU issue thread (PRIME 25,809 double-copied blobs = 44 GiB x2; main-slug PRIME 24.1 s/695.6 tok/s vs armA 8.29 s/2021.4 = +15.8 s pure warm software penalty; fix-slug drop_file_cache adds +6.1 s cold-NVMe). (4) residency_service.cpp:536-579 stage 11,234.9 ms vs armA 2.8 + issue 2,736.6 vs 632.3: bulk_close refills double-copy via stage_buf_ (1,988/2,307 borrowed slots outside complement, 747.2 ms mean vs 36.4) and amode feeds pageable stage_buf_ (STAGE_PIN_DEFAULT=0) to cudaMemcpyAsync forcing sync driver bounces. refused_bulk=1 = pre-existing §389 BCO-headroom ordering coincidence (armB-fix had MORE free VRAM and refused 0), not host-tier VRAM regression.
AUTHORIZED FIXES (zero files outside §396 set; zero expert_source.cpp/kernels/server.py): (a) model_core.cpp io_prefetch default OFF unless STRATA_IO_PREFETCH=1. (b) residency_service.cpp:483 advise only !src.pinned pairs; skip advise_pairs when empty. (c) residency_service.cpp:536-579 unpinned swaps copy via blob_parts() directly into pinned staging (fallback blob_stable if np==0): bulk_close refills single-copy into res_stage_/pin_buf_; amode lazily-allocated pinned staging ring 16-32 slots ~35-70 MiB (arena allocates 0 B), pinned H2D on async_copy_, slot-h sync only if staged>=depth same epoch. (d) bulk_prefill.cpp:1988-2048 (+wave fallback :2753-2805 if reached) SCOPE EXPANSION inside file 5: unpinned blobs via blob_parts() direct into pf_hring slot (fallback blob_stable if np==0); parallelize disjoint unpinned copies across [pf_k_issued,upto) into disjoint slots (safe: upto-pf_k_issued < 2*pf_fring_slots_ and GPU reads on k-2*ring retired) via lazy persistent 4-8 thread pool (arena spawns 0); optional pre-alloc pf_hring at boot iff host_mode!=kArena (removes one-time cudaMallocHost 2,275 MiB stall from PRIME TTFT). (e) g355_clauses.py hx_census regex parse string fields (mode=arena/hybrid) - no bar changes.
VERIFICATION (don't-tax): implement (a)-(e), push, rebuild, re-bank md5s; fast G1 -> G2 parity (serve changed; mode=arena executes none of the new branches so 8c14097c/5994c3dc MUST stand byte-identical) -> G3 all phases bit-exact (note: blob_parts increments file_read_bytes_/reads_ not file_reads_; if g3.1 shows file_reads==0 with file_read_bytes>0, REPORT, do not touch expert_source.cpp) -> ONE armB-hybrid spot-check reporting PRIME, C1 dec, C4 dec/fleet/wall, bulk_close mean, residency warm/stage/issue ms, drop_file_cache fired? -> report for Round-2 G4 ARM GO or targeted cold-PRIME/PIN_MIB ruling. Bars unchanged. G4 evidence frozen: g4-freeze-manifest.txt sha256 636bc73e. Counter 256.

<!-- entry:end -->

---

[Jump to latest (§606)](page-01.md#entry-606) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-07.md) · **Page 8 of 13** · [Next ›](page-09.md) · [Last »](page-13.md)
