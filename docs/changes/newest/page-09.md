# HydraGen Change Log — Newest First (Page 9 of 13)

> Entries on this page: **25** (`§399 → §375`)

[Jump to latest (§600)](page-01.md#entry-600) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-08.md) · **Page 9 of 13** · [Next ›](page-10.md) · [Last »](page-13.md)

---

<!-- entry:start id=entry-399 label=§399 -->
<a id="entry-399"></a>
## §399 — M2-C (§355) Gate 2 CLOSED PASS

scorer amended per §398 (new md5 3d0bd14d07e9b19232838b17a0ed560d), frozen-log re-score RESCORE-RC=0 CENSUS-VERDICT PASS with integrity chain; G3+G4 ARM GO issued

FREEZE CHAIN: /var/tmp/m2c-logs/g2-freeze-manifest.txt sha256 491b5907f35b3ac0b246f265e55cb5eb16283023961436fc226d52562725e2da (boot 42ceeb65, tip 13c63410, ctl 5afb601e, old scorer 4aa68b53, parity driver 75a7afd8); all 12 frozen artifacts re-verified sha256sum -c OK before re-score; manifest + arm logs chmod a-w throughout.
AMEND (scorer-only, header note N5 banks §398): hot_tok/spill_after dropped from basinkv zero-want (on=0 + dynamic/leak counters strictly 0 kept); ck_save_ms masked in state_io identity; state_io zero checks on all 8 arms incl bytes_d2h_mib/bytes_h2d_mib/disk_write_mib/disk_read_mib.
RE-SCORE (read-only, scorer sourced at run time, md5 inside record): /var/tmp/m2c-logs/rescore-355.txt md5 6210064721366cbd9f673e2c8079fae0, RESCORE-RC=0, CENSUS-VERDICT PASS: pingpong/state-io/basinkv identity 8 arms distinct=1 each; host_experts exactly one mode=arena all-zero-tier line on 4 CAND arms, none on CTL; refused/leaks/spin 0. peak_rss_mib 42948 on arena CAND (unbound at G2; anchors the ~44 GiB arena figure armB's <=31,000 saving clause is measured against). Zero GPU, no re-arm.
GATE 2 VERDICT: PASS (parity byte-identity §398 + census PASS this entry). G3 (--m2c-host-tier-probe g3.1/g3.2/g3.3 via g355_gate3_core.sh b91d61d440c2ad6e0a58b4b4fbfb19f1) + G4 (opt298 paired armA-ctl vs armB-hybrid PIN_MIB=24576 via g355_g4_launch.sh e7bd67cad2c042e06254dc410dda44d8 + frozen g355 harness) ARM GO under R1 quiesce + bench.lock sequential, report each verbatim as it closes, refusal = hard stop per §387 precedent. Counter 249.

<!-- entry:end -->

---

<!-- entry:start id=entry-398 label=§398 -->
<a id="entry-398"></a>
## §398 — M2-C (§355) Gate 2

PARITY PASS verbatim (pinned 8c14097c925655ef + unset 5994c3dc0af604fc byte-identical ctl==cand0==cand1 vs fresh 5afb601e comparator; host_experts one mode=arena all-zero line on CAND absent on CTL; refused/leaks/spin 0); worker's census scorer two premise defects ruled SCORER-DEFECT CORRECTION per §393 precedent (Architect, pre-re-score): read-only re-score of frozen logs, zero GPU, no G2 re-arm

(A) basinkv zero-want dict over-bound config defaults hot_tok=16384/spill_after=24576 which hydragen_v2_serve.cpp prints even at on=0 (certified §353 cand log /var/tmp/m2b-logs/logs/m_cand0_pin.err prints identically); §372 verbatim binds only on=0 pages_spilled=0 leaks=0 - all PASS every arm. Fix: drop the two config defaults, keep on=0 + all dynamic/leak counters strictly 0.
(B) state_io whole-line identity impossible by construction: line carries live-measured ck_save_ms even at on=0, varies per boot (this arm 33.5-22.6; §353 logs 31.6 cand vs 32.7 ctl). Fix: mask ck_save_ms, strictly assert on=0 + every state_io counter field == 0 across all 8 arms (all 0 measured).
SEQUENCE (binding): amend g355_parity_check.py scorer-only, mail new md5 + sha256 freeze manifest of the frozen G2 logs, Coordination banks, read-only re-score confirms rc=0, then ARM GO G3 (--m2c-host-tier-probe g3.1/g3.2/g3.3) and G4 (opt298 paired armA-ctl vs armB-hybrid PIN_MIB=24576) under R1 quiesce + bench.lock. Parity binding evidence already proved verbatim; production clean throughout; boot 42ceeb65. Counter 248.

<!-- entry:end -->

---

<!-- entry:start id=entry-397 label=§397 -->
<a id="entry-397"></a>
## §397 — M2-C (§355) staged set banked pre-ARM

tip 13c63410 (6 files +678/-21, all inside the authorized 8, bulk_prefill.cpp NOT touched - bounce-ring guard unneeded), Gate 1 PASS fast-path 133 s, 13 driver md5s frozen, ARM GO G2->G3->G4 issued

TIP: 13c6341078ad048b4072fd56ae10006775b1b982 on feat/m2c-hybrid-host-tier-355 (761d066b SPEC 1-2 polymorphic host expert tier; 13c63410 SPEC 2 conformance: exit census prints exactly the §396 field list, boot posture line only on opt-in so shipped arena boot stays line-for-line the comparator's). Verified by Coordination at origin: 6 files (model_core.hpp/.cpp, residency_service.hpp/.cpp, hydragen_v2_serve.cpp, hydragen_v2_core_test.cpp), zero expert_source.cpp/kernels/prefill/server/sycl. Rig /var/tmp/hydragen-m2c at tip, build-m2c green 706/706 (CUDA ON 86-real nvcc 13.1 HYDRAGEN_V2_KERNELS=ON flash_next WINDOW_MAX_T=16 MMQ OFF), boot-id 42ceeb65 pinned + asserted by every driver.
GATE 1 PASS (tools/gate1_run.sh --base-ref 5afb601e): rc=0 fast path 133 s, partition gpu^cpu 280=118/162, failing set exactly {cuda_spill_guard, ple_parity}, hydragen_v2_core_unit PASS incl [m2c host_experts], nm clean 0 forbidden symbols both binaries + archive, 355 engage literals present in both.
DRIVERS (md5s in /var/tmp/m2c-logs, bash -n/py_compile clean, DONE on every branch, tip from banked-tip.txt): g355_build.sh e50a1e112596e0e346234eee0b7633ee; g355_gate1.sh 51a7f274defe6a163529f07d492b4d00; g355_gate3_core.sh b91d61d440c2ad6e0a58b4b4fbfb19f1; g355_buildctl.sh 192fe1fbf918dfc01cbe029b577f991e (comparator BUILT AT 5afb601e Option 2, purity host_experts-strings==0); g355_quiesce.sh 024729ce92d570b7b219e5c29b4c3a64; g355_parity.py 75a7afd806d326ef3e11a6b675b63f66; g355_parity_check.py 4aa68b539b9a21ddcaa09cf00db5e31b; g355_run.sh 0e4955c229656ddc9712f7e098dbf04f; g355_mkcfg.py 93fa8fb3adc404eee84f45bf1c2f2f60; g355_clauses.py 047b3aeb9170c508fa98b3690e59351f; g355_g2_launch.sh 8749c2b38807e257e89f5ccf16928588; g355_g4_launch.sh e7bd67cad2c042e06254dc410dda44d8; mk355.py f462500d6623c6041a7a9dbc3ace4987 (auditable splice, each named change fires exactly once or aborts).
DISCLOSURES BANKED: (1) gate1_run.sh committed without exec bit, invoked via bash. (2) 353 runner clone's pkill backstop renamed from 349-era pattern for real. (3) POSTURE FINDING: canonical run-config drifted after §353 (residency-epoch 32->8, residency-swaps 400->2048); PINGPONG/COALESCE/RES_VERIFY/GPU_TOPK reached §353 engines via launcher-exported env; g4 launcher exports the same block, armB dry-run config byte-equivalent to g353r9b-ctl except the two host-tier keys + per-slug paths - ctl/bk comparability preserved. (4) G2 census scorer converts §353 CTL-absence premises for state_io/basinkv to identity clauses (5afb601e comparator ships those censuses); host_experts stays CTL-absent = purity. (5) census line = exact §396 field list; boot posture line opt-in only. (6) G3 bars pinned_mib<=16448 / peak_rss_mib<=26000 are §396's own.
ARM GO issued: G2 (buildctl comparator at 5afb601e then parity: pinned 8c14097c925655ef + unset 5994c3dc0af604fc byte-identical ctl==cand0==cand1, CAND one mode=arena census line, CTL none) -> G3 core probe g3.1/g3.2/g3.3 -> G4 opt298 paired board armA-ctl arena vs armB-hybrid PIN_MIB=24576, all under R1 quiesce + bench.lock sequentially, g355-* slugs, power law stands. Counter 247.

<!-- entry:end -->

---

<!-- entry:start id=entry-396 label=§396 -->
<a id="entry-396"></a>
## §396 — Stage M2-C (§355) PRE-REGISTRATION CONTRACT banked verbatim (Owner GO e512 via Architect, pre-ARM)

Betelgeuse profile-ranked hybrid pinned-hot + mmap-cold host expert tier; branch feat/m2c-hybrid-host-tier-355 from hydragen-v2 @ 5afb601e; 8-file authorized set, ZERO expert_source.cpp/kernels/prefill/server.py/sycl; opt-in HYDRAGEN_V2_HOST_EXPERT_MODE arena|hybrid|mmap default arena; Gates 1-4 with strict zero-fail merge pre-authorization

BRANCH/WORKER: feat/m2c-hybrid-host-tier-355 cut from origin/hydragen-v2 @ 5afb601e (T1 certified tip; Gate 1 now uses tools/gate1_run.sh). Top-level Orca worker (parentWorktreeId null, hermes local qwen3.8-flash-next-iq3_s xhigh, never bazzite/opencode2), worktree C:/DevOps/HydraGen/m2c, rig dirs /var/tmp/hydragen-m2c + /var/tmp/m2c-logs + /var/tmp/opt355. Bank-then-arm + R1 quiesce + ~/g9/bench.lock + settle rails + Option 2 comparator identity anchor apply.
AUTHORIZED SET (8 max): model_core.hpp/.cpp, residency_service.hpp/.cpp, bulk_prefill.cpp (only if bounce-ring/blob_stable guard needed for !src.pinned() on FileExpertSource in gguf_mode), hydragen_v2_serve.cpp, hydragen_v2_core_test.cpp, docs/reports/report-m2c.md. HARD STOP + board Architect for scope ruling if a genuine FileExpertSource bug surfaces (engine/src/core/expert_source.cpp is ZERO-edit); zero edits to engine/src/kernels/*, engine/src/prefill/*, engine/serve/server.py, engine/sycl/*.
PREMISES (source-verified on 5afb601e by Architect): FileExpertSource (expert_source.hpp:745-815, .cpp:3574) already implements MADV_RANDOM read-only mmap (experts.bin AND in-place GGUF shards via set_gguf(); ms01 iq3_xxs packs use gguf_mode) + profile-ranked bounded pinned-hot complement pin_cache_complement(...headroom_bytes, budget_bytes, &ranked_) + telemetry (resident_bytes, complement_pinned, ram_reads, file_reads, file_read_bytes, gguf_mode). ResidencyService (:131,:485,:537,:543,:573) already calls only virtual ExpertSource methods and stages !src.pinned() through pinned staging before cudaMemcpyAsync. bulk_prefill.cpp (:2001,:2013,:2727-:2798) already routes unpinned blobs through lazy pinned bounce ring pf_pinring_/h_run. composition.cpp:301 disp_.src already ExpertSource*. ONLY ModelCore (model_core.hpp:56,:96) + ResidencyService signatures (residency_service.hpp:236,:247,:292) hardcode ArenaExpertSource.
SPEC: (1) polymorphic ExpertSource& in ModelCore + ResidencyService::epoch_window_end/epoch_window_end_async/verify_recheckpoint; enum HostExpertMode {kArena,kHybrid,kMmap} default kArena = 100 pct shipped; host_expert_pin_bytes=0 (0=kResidentWhatFits), host_expert_headroom_bytes=8 GiB; unique_ptr arena_src_/file_src_ + ExpertSource* src_; open(): kArena unchanged, kHybrid/kMmap open FileExpertSource (set_gguf(cfg.native_shards[0]), open(pack_dir,...) = 0 B anonymous pinned RAM at open); pin_host_expert_tier(err) immediately after fill_expert_tier() (cache.fills()==cache.resident() required by pin_cache_complement at expert_source.cpp:3583): kArena/kMmap no-op, kHybrid calls pin_cache_complement(cache_,err,true,{},-1,headroom,pin_bytes>0?pin_bytes:kResidentWhatFits,ranked_.empty()?nullptr:&ranked_); HostExpertCensus accessor. (2) serve env knobs default OFF: HYDRAGEN_V2_HOST_EXPERT_MODE arena|hybrid|mmap (unknown value = loud boot reject), _PIN_MIB (0=auto), _HEADROOM_MIB (8192); boot posture line + unconditional exit census line v2 serve host_experts: mode= pin_budget_mib= pinned_mib= complement_pinned= gguf_mode= ram_reads= file_reads= file_read_mib= peak_rss_mib= (VmHWM from /proc/self/status). (3) core_test unit [m2c host_experts] + Gate 3 probe --m2c-host-tier-probe on IQ3_XXS 40 GiB pack tier 6314: g3.1 hybrid 16,384 MiB vs arena 32/32 tokens max_abs_diff==0.000e+00 ram_reads>0 file_reads>0 pinned_mib<=16,448 peak_rss_mib<=26,000 (vs ~44,000 arena) 0 leaks 0 mismatch; g3.2 pure mmap pinned_mib==0 file_reads>0 (exercises bounce ring + unpinned staging in gguf_mode) 0 leaks; g3.3 64 decode windows hybrid 16,384 MiB adapt_law=1 RES_ASYNC=1 mismatch==0 plan_rejects==0 leaks==0 pinned_mib<=16,448.
GATES: G1 fast diff-triggered tools/gate1_run.sh --base-ref 5afb601e (~2.1 min; M2-C touches no kernels/prefill): rc=0, partition green, failing set exact {ple_parity, cuda_spill_guard}, hydragen_v2_core_unit incl [m2c host_experts] PASS, nm clean 0 legacy symbols both binaries + libhydragen_v2_core.a. G2 shipped-OFF byte-identity parity vs comparator BUILT AT 5afb601e (Option 2 functional+purity anchor, 355-strings==0): unset candidate pinned 8c14097c925655ef + unset 5994c3dc0af604fc byte-identical ctl==cand0==cand1; CAND carries one mode=arena census line, CTL none. G3 core probe g3.1/g3.2/g3.3 zero clause failures. G4 opt298 paired board armA-ctl arena (full 40 GiB pinned) vs armB-hybrid PIN_MIB=24576 (24 GiB cap, strictly inside <=32 GiB Windows WDDM pin envelope, ~9.7 GiB cold tail in mmap so both tiers genuinely exercised); posture IQ3_XXS TIER_MIB=6394 PINGPONG=1 COALESCE=1 STATE_IO=0 BASINKV=0 waves 1,4 (same as §351/§353). armB binding clauses: mode=hybrid complement_pinned=1 pinned_mib<=24,640 ram_reads>0 file_reads>0; peak_rss_mib<=31,000 (>=12 GiB saved vs ~44 GiB arena) host swap delta<=16 MiB; integrity canary 5/5 cross_leaks 0 verify_mismatch 0 leaks 0 eager_fallbacks 0 repatch_failures 0 spin_wait_nodes 0 refused 0 fill 1.00; throughput >=95 pct of ctl per v007 design doc: PRIME>=0.95*ctl and >=1,900 tok/s, C1 dec>=0.95*ctl, C4 dec>=0.95*ctl, C4 fleet>=0.95*ctl, C4 wall<=1.05*ctl.
MERGE PRE-AUTH: strict zero-FAIL Gates 1-4 -> --no-ff merge into hydragen-v2 with report-m2c.md, prune branch, ff-sync ms01 ~/hydragen-sync180, bank closure ledger, release worker. Any gate failure or scope need -> HARD STOP + board Architect. Counter 246.

<!-- entry:end -->

---

<!-- entry:start id=entry-395 label=§395 -->
<a id="entry-395"></a>
## §395 — T1 (§354) CLOSED AND MERGED into hydragen-v2 at 5afb601e

live G3 PASS rc=0 wall 126 s vs 180 s bar; full gate table green; default Gate 1 now 126 s vs 1,052 s baseline (8.3x); branch pruned, ms01 ff-synced

G3 LIVE ARM (driver 25d5e31de316bae292ae35ae9fb3d264, 17:43:51Z-17:46:19Z, holder t1-g3): gate1 rc=0 wall=126s vs bar 180. Diff-trigger both ways inside the arm: vs 32c61511 6 files trigger none fast path; vs 32c61511^1 19 files trigger ON on both qsa kernels. selected passA=28 (44 serial - 16 slow_kernel) passB=236; failing names exactly {cuda_spill_guard ple_parity} via ctest -N; hydragen_v2_core_unit Passed 0.34 s in serial Pass A; slow_kernel=OFF/ON tokens driver-asserted; zero orphans (survivor scan + pgrep census), lock released, boot 42ceeb65, no power event. Label times: passA gpu 44.07 sec*proc/28; passB parallel 361.23/236 (cpu 256.07/162 + gpu 105.16/74) wall 73 s at -j 8.
LOG-CONTINUITY NOTE (worker-disclosed): G3 reused default log names gate1-passA/B.log; G2-era bytes preserved as sha256s in g2-freeze-manifest.txt + rescore-g2.out record; G3-era snapshots g3-passA.log 88d078f4cd965f7ca655f5633b955783, g3-passB.log 0d33f92a445407e5b6dd39359a9a452f, g23.status.final 3ac025ab10576a59eeb60a439578213c.
FINAL GATE TABLE: G1 PASS (22/22 core objects byte-identical, 4 section md5s equal, 3 whole-artifact md5s equal, no rebuild after runner fix); G2 PASS wall 843 s vs 850 s (read-only re-score RESCORE_RC=0, live rc=1 record left unedited with :237 disclosure); G3 PASS wall 126 s vs 180 s; diff-trigger PASS both directions.
MERGE (Coordination, pre-authorized §393): --no-ff merge of origin/chore/test-infra-fold-354 tip 0548a727289958cc89e363543fb5f4fd87bd2679 into hydragen-v2 at 32c61511 -> MERGE COMMIT 5afb601e592c31250f4e1896a09fac367903263a, pushed 32c61511..5afb601e. 6 files +1014/-57 (engine/CMakeLists.txt, cmake/backends/cuda.cmake, native_expert_parity.cpp, tests/cuda/prefill_fused_iq_test.cpp, tools/gate1_run.sh, docs/reports/report-t1.md) - inside the authorized 10, zero production engine/kernel/server edits. Remote branch chore/test-infra-fold-354 pruned. ms01 ~/hydragen-sync180 ff-synced to 5afb601e.
PAYOFF: standardized tools/gate1_run.sh diff-triggered Gate 1 = 126 s default (was 1,052 s full-serial, 8.3x), full-slow path 843 s when production kernels change, partition invariants enforced pre-flight, zero-orphan teardown per §365. Worker ctx_89b54c10435a released after worker_done. Counter 245.

<!-- entry:end -->

---

<!-- entry:start id=entry-394 label=§394 -->
<a id="entry-394"></a>
## §394 — T1 (§354) Option A executed

:237 fix pushed at tip b41d08a2, G2 RE-SCORED PASS read-only with frozen-log integrity anchors (RESCORE_RC=0, wall 843 s vs 850 s), G3 dry-runs green both directions — G2 CLOSED PASS, live G3 ARM GO issued

FIX: tools/gate1_run.sh:237 $CPU_TESTS -> $PARALLEL_TESTS + 3 comment lines; zero CMake/C++ changes, no rebuild (runner is outside the compiled closure, G1 purity stands as banked). New tip b41d08a2444c1ac39a253c641627da9066419be6 pushed; ms01 tree + banked-tip.txt re-pointed; gate1_run.sh blob md5 b7d32323dfd3642d793e2a2f7101cca2 (worktree copy identical).
RE-SCORE (record /var/tmp/t1-logs/rescore-g2.out md5 e3e64017dd8d6c13b30a4416d9bd50fc, 17:41:25-26Z): sources the helper/audit/verdict blocks extracted from the fixed runner at run time (no retyped logic, cannot drift from live-arm code). Integrity: FROZEN-OK sha256 match vs g2-freeze-manifest.txt for g23.status 21434ae2..., gate1-passA.log 9b0803e1..., gate1-passB.log e8a18b25... before AND after. Verdict verbatim: GATE1 PASS partition gpu^cpu=280, failing set exactly {cuda_spill_guard ple_parity}, wall passA=746s passB=88s total=834s, LEFTOVER_OK=1, RESCORE_RC=0. GPU 9 MiB / 0 pct throughout, no lock, g23.status untouched. G2 VERDICT: PASS wall=843 s vs 850 s bar (live rc=1 at 17:26:44Z disclosed as the :237 typo; corrected scorer resolves clean).
G3 PRE-CHECKS (dry, rc=0 both): vs 32c61511 6 files trigger none passA -L serial -LE slow_kernel -j 1 slow_kernel=OFF; vs 32c61511^1 19 files trigger fires on both qsa kernels passA -L serial -j 1 slow_kernel=ON; partition lines identical in both. G3 driver 25d5e31de316bae292ae35ae9fb3d264 unchanged (references runner by path, asserts banked-tip.txt = b41d08a2). G2 driver 971068e3a40f9e6d9a17a221a7601db7 unchanged if full-slow re-run ever wanted.
NEXT: live G3 arm (bar <=180 s, live rc=0, exact failing set, core_unit PASS, zero orphans) under R1 quiesce + bench.lock holder t1-g3. On strict zero-fail: pre-authorized --no-ff merge into hydragen-v2, prune branch, ff-sync ms01, ledger close, worker release. Worker will land report-t1.md as a docs-only commit after the verdict (tip moves once more; arm evidence binds to b41d08a2). Counter 244.

<!-- entry:end -->

---

<!-- entry:start id=entry-393 label=§393 -->
<a id="entry-393"></a>
## §393 — T1 (§354) G2 arm

wall PASS 843 s vs 850 s with runner-side false FAIL; Architect ruling Option A banked pre-ARM: one-line EXPECTED_SEL fix, read-only re-score of banked G2 logs, live G3 arm on fixed runner, merge pre-authorized on G3 strict zero-fail

G2 ARM (driver 971068e3a40f9e6d9a17a221a7601db7, 17:12:21Z-17:26:44Z, holder t1-g2): wall=843s vs bar 850 rc=1. Suite clean: pass A 43/44, pass B 235/236, failing names exactly {cuda_spill_guard, ple_parity}; invariants green (280=118 gpu XOR 162 cpu, 44 serial XOR 236 parallel, 0 overlap/unlabeled); hydragen_v2_core_unit PASS in pass A serial axis; skips all SKIP_RETURN_CODE 77; zero orphans; lock released; boot 42ceeb65, no power event. Timing (ctest Label Time Summary): pass A 746 s (slow_kernel 699.66 sec*proc/16; folded prefill_fused_iq_test_formats 239.31 s vs 229.8 s for the six replaced entries - fold bought ~nothing in wall, --edge added a little); pass B 88 s (pool_determinism 72.1 s floor); runner 834 s + 9 s overhead. Pre-arm projections held within ~10 s.
FALSE FAIL ROOT CAUSE (worker-diagnosed, Architect source-verified at tools/gate1_run.sh:237): EXPECTED_SEL filtered KNOWN_FAIL against $SELECTED + $CPU_TESTS; ple_parity carries gpu;parallel, fell out, comm reported it unexpected. Fix: $CPU_TESTS -> $PARALLEL_TESTS (union of both passes' selections = what filtered-to-the-selected-set means). G3 as staged would hit the identical false FAIL.
RULING (Option A, binding): one-line fix at :237, ZERO CMake/C++ changes (G1 purity stands); re-bank tip + gate1_run.sh md5 + this ruling; re-score banked G2 logs READ-ONLY with fixed logic (zero GPU load, don't-tax), verify rc=0, record G2 PASS wall=843 s disclosing live rc=1 came from the :237 typo; then ARM GO G3 LIVE on fixed runner under R1 quiesce + bench.lock: live rc=0, wall <= 180 s, exact failing set {cuda_spill_guard, ple_parity}, hydragen_v2_core_unit PASS, diff-trigger ON dry-run verified, zero orphans. On G3 strict zero-fail: pre-authorized --no-ff merge chore/test-infra-fold-354 into hydragen-v2 with report-t1.md, prune branch, ff-sync ms01, close ledger, release worker. Counter 243.

<!-- entry:end -->

---

<!-- entry:start id=entry-392 label=§392 -->
<a id="entry-392"></a>
## §392 — T1 (§354) re-staged set BANKED pre-ARM

tip c42b06f2, G1 purity re-verified unchanged, schedule-axis partition 44 serial XOR 236 parallel, 7-way parity sharding, two pre-bank implementation bugs disclosed; G2 850 s bar disclosed reachable-not-assured (worst case ~990 s) BEFORE the arm

TIP c42b06f2056ecca21c0d9b3264bb7097dda0d39e pushed; ms01 /var/tmp/hydragen-t1 pinned via banked-tip.txt, read+asserted by both arm drivers. G1 re-verify (t1_stage3.sh b3caafd138d7f0c17dc7e4baf8751498): serve .text 769e36cad28709d1fb0bb8680cef3009 / .rodata 83cac75b9231a1b7fe618bc5d910fd05, core_test .text 5b776262c97234dd80c01481f6f69e01 / .rodata 845745acf0dd4c69bdeb15b004c589b5, whole f766e4587f214da98dc1148429241bfb / 566593257a4676267f13cfb1075cfced, libhydragen_v2_core.a 51375b2f42f4e01d7d32c2f3b53f6cc4, 22/22 objects byte-identical to 32c61511 baseline manifest.
CENSUS at tip (ctest -N): 280 registered = gpu 118 XOR cpu 162 (0 unlabeled, intersection 0), slow_kernel 16, hydragen_v2 1; SCHEDULE axis 44 serial XOR 236 parallel (0 unscheduled). Pass A = 44 full / 28 fast; Pass B 236 at -j 8. Serial count below the ruling's ~50 because the ruling counted the §389 rig (six format-pair entries now folded to one; 13 HIP entries unregistered in CUDA configure). Invariants printed + hard-failed by gate1_run.sh pre-flight; parallel list derived from registered list so no test escapes partition.
SHARDING per §391: 61 pairs -> 7 sweeps (base 9 TIMEOUT 1080; v31 8+8+8 TIMEOUT 1440 ea; new 10+10+8 TIMEOUT 3000/3000/2400) + 2 standalone mode entries; each sweep timeout = sum of replaced per-pair allowances, no pair lost budget.
BUGS FOUND+FIXED PRE-BANK (worker-disclosed): (1) CMake sweep chunker read if(_sp_left GREATER _chunk) - bare macro param unsubstituted inside if(), comparison always false, all 24 v31 pairs in one TIMEOUT-4320 entry; now ${_chunk}, probe confirms 7 sweeps. (2) gate1_run.sh REPO=$(git rev-parse --show-toplevel || cd .. && pwd): A || B && C groups (A||B)&&C so fallback pwd always ran, REPO two lines, every git -C failed, diff-trigger silently reported none on a diff touching qsa kernels = would have skipped slow_kernel exactly when needed; hardened so an unresolvable diff is a hard GATE1 FAIL. Both dry-run cases now measure correctly (6 files trigger none; 19 files vs 32c61511^1 trigger fires on both qsa kernels).
DRIVERS STAGED not armed: t1_g2_full.sh 971068e3a40f9e6d9a17a221a7601db7 (bar 850 s per §391), t1_g3_fast.sh 25d5e31de316bae292ae35ae9fb3d264 (bar 180 s verbatim), committed gate1_run.sh blob ee6298d0b5f73e961d8705b5c264da11, full list /var/tmp/t1-logs/md5-drivers.txt.
PROJECTIONS (§389 per-test times, not T1 measurements): G3 130-150 s (Pass A 45.0 + Pass B 70-90, floor set by pool_determinism 68.9 s) inside 180 bar, above the 85-110 target. G2 770-850 s expected (Pass A 700-760 after <=341.1 s --no-timing credit), worst case ~990 s if the timing share inside the six folded format entries is small - 850 s bar REACHABLE NOT ASSURED, disclosed pre-ARM per pre-registration law. Rig idle, boot 42ceeb65, no lock, no GPU run since §389. Counter 242.

<!-- entry:end -->

---

<!-- entry:start id=entry-391 label=§391 -->
<a id="entry-391"></a>
## §391 — T1 (§354) PRE-ARM amendment per Architect ruling on the three boarded items

G2 full bar restated 480->850 s; G3 fast bar KEPT 180 s with Pass A/B partition law clarified + native_expert_parity sharded; label law honest-documented. Banked pre-ARM, nothing measured under any bar yet

STATE AT BOARDING: tip 8d813721b2b5102b3a6aab17cc0fa49a540ded86, 6 files inside the authorized 10, G1 purity PASS (serve .text 769e36cad28709d1fb0bb8680cef3009 .rodata 83cac75b9231a1b7fe618bc5d910fd05; core_test .text 5b776262c97234dd80c01481f6f69e01 .rodata 845745acf0dd4c69bdeb15b004c589b5; 22/22 archive members byte-identical), census 276 = 118 gpu XOR 158 cpu, 0 unlabeled, 16 slow_kernel, coverage unchanged (61 pairs / 6 format groups / 10 variant postures). Staged t1_g2_full.sh 6a564c3ebe2d3c95aeae9cb4c505a1ad, t1_g3_fast.sh 25d5e31de316bae292ae35ae9fb3d264. Baseline arithmetic from §389 logs: 1052 s = passA 1013.1 + passB 39.5; slow families 851.5 s serial.
RULING 1 (G2 wall bar): APPROVE option (a) - restate --full-slow-kernel wall <= 480 s to <= 850 s PRE-ARM (strictly below 1052 s baseline, zero coverage dropped, no -j 2 slow_kernel contention). With Ruling 2, G2 expected well under 750 s.
RULING 2 (G3): KEEP <= 180 s verbatim; RECLASSIFY ~75 tiny synthetic CUDA parity tests into parallel Pass B -j 8. CLARIFIED PARTITION LAW (document in engine/CMakeLists.txt + report-t1.md): Pass A serial-exclusive = cudaMemGetInfo callers (incl conversation_copy_streams_test, expert_cache_segmented_test), real-model loaders, large-VRAM allocators, hydragen_v2_core_unit, slow_kernel (~50 tests, ~45 s non-slow); Pass B parallel = pure-CPU (pool_determinism, ple_reader_stress, quant_parity) PLUS tiny synthetic CUDA parity tests with zero cudaMemGetInfo and small VRAM footprints proven -j 8 safe across §350-§353. Partition invariant count(A)+count(B)==total, intersection 0 unchanged. SHARDING: 61 native_expert_parity pairs into 6-8 balanced sweeps (~8-10 pairs, ~25-30 s each) so -j 8 wall ~30-35 s; G3 projected 85-110 s.
RULING 3 (native_expert_parity label): keep in Pass B under the clarified law (zero cudaMemGetInfo, tiny synthetic allocations, contention-free in Pass B across §350-§353); document honestly in CMakeLists + report-t1.md that it calls cudaMalloc/cudaMemcpy and is Pass B because -j 8-safe, NOT because CUDA-free.
PROCESS: worker updates label lists + sharding strictly within the same 6 files, re-verifies G1 purity (0 production diff), re-banks tip + driver md5s + this amendment, then Coordination issues ARM GO for G2 and G3 under R1 quiesce + ~/g9/bench.lock. Counter 241.

<!-- entry:end -->

---

<!-- entry:start id=entry-390 label=§390 -->
<a id="entry-390"></a>
## §390 — T1 (§354 milestone) PRE-REGISTRATION CONTRACT banked per owner GO via Architect

Test-Infra Cleanup, Parameterized-Test Folding & Native CTest Labels on chore/test-infra-fold-354 from hydragen-v2 @ 32c61511; M2-B certified

M2-B CERTIFIED at 32c61511 (§389). Remote branch feat/m2b-basinkv-353 pruned per owner branch-hygiene rule. doc/designs/v007-hydragen-engine.md (30957c8e) carries M2-B certified + T1 in flight + owner v0.1.0 / M6 HG_* consolidation plan.
BRANCH/WORKER: chore/test-infra-fold-354 cut from origin/hydragen-v2 @ 32c61511. Top-level Orca worker (parentWorktreeId null, hermes local qwen3.8-flash-next-iq3_s xhigh, never bazzite/opencode2), worktree C:/DevOps/HydraGen/t1, rig dirs /var/tmp/hydragen-t1 + /var/tmp/t1-logs. Bank-then-arm + R1 quiesce + ~/g9/bench.lock + settle rails apply.
AUTHORIZED FILE SET (10 max, ZERO production engine/kernel/server.py edits): engine/CMakeLists.txt; engine/cmake/backends/{cpu,cuda,quant}.cmake; engine/cmake/strata_gpu_engine.cmake; engine/cmake/hydragen_v2.cmake; engine/src/kernels/native_expert_parity.cpp (standalone, not linked into libhydragen_v2_core.a or hydragen_v2_serve); engine/tests/cuda/prefill_fused_iq_test.cpp (optional, only if needed for multi-only/clean folding); tools/gate1_run.sh (NEW standardized Gate 1 runner); docs/reports/report-t1.md (NEW). HARD BOUNDARY: zero edits to engine/src/hydragen/*, engine/src/prefill/moe_fused_iq.cu or any production kernel, engine/serve/server.py, engine/sycl/*.
SPEC 1 CTEST LABELS: audit all 339 add_test(); 100 pct tagged gpu XOR cpu (zero unlabeled, empty intersection); any test touching CUDA/cuBLAS/cudaMemGetInfo incl #137 conversation_copy_streams_test + #78 expert_cache_segmented_test MUST be gpu; pure-CPU serial-Pass-A traps (pool_determinism 69.7 s, ple_reader_stress 33.7 s, quant_parity 14.2 s, native_expert_parity*, native_arithmetic_parity* etc) MUST be cpu for parallel Pass B -j 8; the 5 pure low-level slow CUDA kernel families (verified none link libhydragen_v2_core.a) get gpu;slow_kernel: prefill_fused_iq_test*, prefill_fused_q36_test*, gemm_w16_parity, native_i8_parity, pf_wmma_parity; hydragen_v2_core_test suites get gpu;hydragen_v2 or cpu;hydragen_v2.
SPEC 2 FOLDING (zero coverage loss, zero production static-const edits): native_expert_parity 63 ctests -> grouped multi-pair sweeps via extended --synthetic comma-separated/multi-pair + --synthetic-hadamard (groups v31/new/hadamard + edge refuses_q6_K/q5_1_min/bf16_embd), every pair still executes, fail loud per-pair. prefill_fused_iq_test* (16 ctests 581.5 s) + prefill_fused_q36_test (62.3 s): moe_fused_iq.cu caches STRATA_PF_FUSED_* in static const locals and is NOT edited; add --no-timing to the Part-2 micro-benchmark ctest entries (prefill_fused_iq_test, _f16, _nt256, _nvfp4, prefill_fused_q36_test), keep --timing as explicit flag; fold disjoint format-pair ctests (q50, q8d, q8gu, q6k, kq, tq, q2n) where static-const flags target disjoint pairs; keep mutually exclusive kernel-variant switches (default, nt256, f16, ws, sm75, tqh, kqbits, hostblobs, nvfp4) SEPARATE - static-const dispatch never violated; every format pair + mode still covered, verified in report-t1.md. native_arithmetic_parity_* (8) + iq_multi_parity_* (4) stay separate (static-const env, Pass B ~15 s).
SPEC 3 tools/gate1_run.sh: CLI --build-dir <dir> [--base-ref <ref>] [--full-slow-kernel] [--no-quiesce]. Diff-trigger law (owner 2026-12-14): git diff --name-only base..HEAD; include slow_kernel (ctest -L gpu -j 1) ONLY if --full-slow-kernel OR any production file under engine/src/kernels/ or engine/src/prefill/ changed (excluding standalone test/parity sources matching _(test|parity)[^/]*\.(cpp|cu)$); else fast Pass A ctest -L gpu -LE slow_kernel -j 1; always Pass B ctest -L cpu -j 8. Partition invariant: count(-L gpu)+count(-L cpu)==count(all) and intersection empty (hard FAIL on unlabeled/dual). Map ALL failing names against ctest -N (never indexes, never pre-filtering) and assert exact failing-name set == {ple_parity, cuda_spill_guard} filtered to selected set. Enforce R1 quiesce pre-check + process-group/trap teardown: zero background processes survive exit (incl watch_restarts() per §365 debt); if ms01 ~/g9/opt298 carries the orphan bug, log/fix cleanly as disclosed rig hygiene.
GATES (no opt298 board - zero production changes): G1 PURITY: git diff --name-only 32c61511..HEAD strictly inside the 10-file set; hydragen_v2_serve .text/.rodata (objcopy --dump-section + md5) and libhydragen_v2_core.a object .text/.rodata byte-identical to 32c61511 baseline. G2 FULL COVERAGE (--full-slow-kernel): under R1 quiesce + bench.lock, gate1_run.sh --full-slow-kernel rc=0; partition invariant PASS; every folded pair/format/variant executes PASS (pair-count table before vs after in report-t1.md); failing-name set exactly {ple_parity, cuda_spill_guard}; full wall <= 480 s (baseline 1,052 s). G3 DEFAULT FAST: gate1_run.sh --base-ref 32c61511 selects fast path (slow_kernel skipped, zero production kernel/prefill files changed) rc=0; fast wall <= 180 s; failing-name set exact; hydragen_v2_core_test suites rc=0; zero orphaned processes after exit; dry-run verify that touching a production file under engine/src/kernels/ or engine/src/prefill/ flips the diff-trigger ON.
MERGE PRE-AUTH: strict zero-FAIL G1-G3 -> --no-ff merge chore/test-infra-fold-354 into hydragen-v2 with report-t1.md, prune branch, ff-sync ms01 ~/hydragen-sync180, bank closure ledger on dev, release worker. Any gate failure or scope need -> HARD STOP, board Architect.

<!-- entry:end -->

---

<!-- entry:start id=entry-389 label=§389 -->
<a id="entry-389"></a>
## §389 — 353 M2-B BasinKV CLOSED AND MERGED into hydragen-v2 at 32c61511

Round-4 board-only re-arm STRICT ZERO-FAIL 61/61 zero refusals, tie-breaker clean; follow-up debt banked

BOARD-ONLY RE-ARM (r17_board.sh e0d5dd4e387a2b974ca6b960d38358e6, B10 standing-record asserts + B11 tie-breaker + B12 naming; generator mk_r17.py e47694aadb16e93d7f14c5f6c639db8d) armed 12:52:30Z closed 13:14:38Z: BOARD rc=0 DONE-M2B-BOARD scorer-crash=0 clause-fails=0; tiebreak-scan arm=ctl refusal-lines=0 overloaded-lines=0 zero-token=0 and arm=bk same zeros. Standing gates re-asserted not re-run (gate1=1 gate3core=1 buildctl=1 parity=1 parity-byteidentity=2) per §388 don't-tax order.
CLAUSE HIGHLIGHTS verbatim: canary 5/5 both arms; verify-mismatch 0 both; C4-dec-paired bk 80.4 vs bar 76.5; C4-fleet-paired 75.3 vs 72.6; C4-wall-paired 108.8 vs 113.1; armA-needle peak_vram_kv_mib=210 vs 450 (pre_kv 852 disclosed), pages_spilled=10330 streams_spilled=11 bytes_d2h_mib=8473.8 peak_host_kv_mib=1367.5 ckpt_refused=91, expert_slots=3792 at tier 6394, graph captures=2 active_keys=1 = one-time HOST=true upgrade fired exactly once, repatch_failures=0 spin_wait_nodes=0.
DISCLOSED DEFECT (verdict unaffected): r17 driver sentinel read DONE-M2B-R17-BOARD-FAIL rc-0 because frozen g353_board.sh:165 appends DONE tokens across attempts (tee -a) and the PASS branch grepped the whole file - first PASS path ever exercised. Authoritative per-run records: clauses-g353-board.txt 7eafb3d2ccabd25cd68fce275fdac602 (61/0, mtime 13:14:38Z), table 213ba5ae9dd4d96a09279d4086db8899, BOARD rc=0, clause-fails=0, last-line DONE-M2B-BOARD. No re-arm spent on a cosmetic sentinel (don't-tax). Fix banked not armed: B13 r17_board.sh.b13 eb8c56e43d69443245c148fe73ade91a, mk_r17b.py d0d7eede4fa6402966ef23da4c5e52dc.
MERGE (Coordination, pre-authorized by §388): --no-ff merge of origin/feat/m2b-basinkv-353 tip 0437846be4b98101399bc8d7ff20ace22521263c into hydragen-v2 at 3a5abea0 -> MERGE COMMIT 32c615110cac9168deb2b0104323ade6595b8d43, pushed 3a5abea0..32c61511. 13 files +1856/-53, exactly the authorized file set + report-m2b.md. HYDRAGEN_V2_BASINKV default OFF; unset/pinned byte-identity proven third time at 8c14097c925655ef / 5994c3dc0af604fc.
FOLLOW-UP DEBT (non-blocking, per §388): §349 P3 bulk-headroom check vs §336-A v2 vram_guard ORDERING on 3-way BCO coalescing - at wave-4 turn-4 r16, ctl's vram_guard shrank the tier 3x (6274->5320, free back to 589 MiB) before the coalesce while bk shrank only 2x and hit P3 (free=227 < need=436) zeroing one stream; asymmetry is ordering/timing, not a BasinKV property. Price before any future C4+coalescing gate work.
CLOSURE STATE: pair 8be1b241cfaf836df8dcff147029a896 / 4d5e27439cd0172383d4c7f427bd3762 (parked md5-tagged); comparator anchor 0a8c134f/54bf7a39 tree 3a5abea0 (parked); harness AGG a463fa05 15/15; evidence archive-r17-board-pass-20261215T132359Z 63/63; ms01 boot 42ceeb65 throughout Round-4, no power death with mitigations (settle-60 + partial prewarm) in force. Campaign counter 239.

<!-- entry:end -->

---

<!-- entry:start id=entry-388 label=§388 -->
<a id="entry-388"></a>
## §388 — 353 Architect ruling on the Round-4 board FAIL

Option A approved - ONE board-only re-arm on unchanged pair 8be1b241/4d5e2743, all 61 clauses + AGG a463fa05 verbatim, pre-registered tie-breaker converts any repeat refusal to Option C; canary clause NOT carved; merge pre-authorized on 61/61

SOURCE/LOG VERIFICATION (Architect, archive-r16-board-fail): boot free_mib 1487 bk vs 1491 ctl (4 MiB UVA page-table delta for the 2048 MiB arena); Option D inert on armB-bk confirmed (spills 0, captures=3==active_keys, nodes 4156==ctl, eager_fallbacks 0, wall 108.4 faster, perstream 23.1 vs 22.5). Wave-4 turn 4 mechanism detail: ctl's v2 vram_guard shrank the tier THREE times (6274->5982->5690->5320 MiB, restoring card free to 589 MiB) before the 3-seg coalesce (rows 5952); bk shrank only twice (6270->5978->5622) and hit the §349 P3 bulk-headroom check (free=227 < need=436) on the 3rd stream -> refused_bulk=1, c4_a0 zeroed. P3-vs-vram_guard ORDERING on 3-way BCO coalescing is the named suspect for the asymmetry.
RULING (binding): (A) board-only re-arm. Gates 1, 3 core, buildctl, Gate 2 parity ALL STAND on the exact unchanged pair - re-assert binary md5s at lock-take, do NOT re-run them (don't-tax). Re-arm Gate 4 ONLY under R1 quiesce, settle rails, noclobber lock, 61 clauses + AGG a463fa05 100 pct verbatim. TIE-BREAKER (pre-registered): if refused_bulk > 0 or ANY zero-token completion on EITHER armB arm during the re-arm -> HARD STOP, reclassify as Option C: a pre-existing §349 P3 vs §336-A vram_guard ordering defect on 3-way BCO coalescing, to be fixed before closure. If 61/61 with zero refusals -> proceed straight to the pre-authorized --no-ff merge of feat/m2b-basinkv-353 into hydragen-v2, and note the turn-4 P3-vs-vram_guard ordering observation in the closure ledger as NON-BLOCKING follow-up debt.
CANARY POSITION: clause stays verbatim 5/5 - normal C=4 serving at batch_slots=4 must complete with zero refusals; a refused stream at C4 is legitimately a FAIL, no carve-out of structured refusals in the scorer.

<!-- entry:end -->

---

<!-- entry:start id=entry-387-2 label=§387 -->
<a id="entry-387-2"></a>
## §387 — 353 Round-4 board 58/61 with a NEW single-event failure

one bulk-headroom refusal zeroed one wave-4 stream on the bk arm, truncating the C4 fleet/dec numerators and killing one canary; wall PASSED, needle all green; refusal is pre-existing §349 admission control, basin inert on that arm

ROUND-4 GATES ALL GREEN first (verbatim): GATE1 PASS 11:52:04Z (same two known flakers), GATE3CORE 0 clauses=0 11:56:35Z, BUILDCTL no-op C10 banked-match 1/1 11:57:38Z (no drift branch needed), PARITY 12:07:12Z pinned trio all 8c14097c925655ef and unset trio all 5994c3dc0af604fc byte-identical ctl==cand0==cand1 (third reproduction) on pair 8be1b241/4d5e2743 at 0437846b.
BOARD 12:08:05-12:30:13Z: DONE-M2B-BOARD-FAIL clause-fails=3 scorer-crash=0. FAIL armB-bk canary CANARY 4/5 (gate 5/5); FAIL C4-dec-paired 75.5 vs >= 0.97*78.3=76.0; FAIL C4-fleet-paired 70.8 vs >= 73.5-1.5=72.0. C4-wall PASSED bk 108.4 vs ctl 111.5. Needle arm all green: peak_vram_kv_mib=210, 12/12, 128K FOUND 123,082 tokens, expert_slots 3792.
SINGLE ROOT EVENT (worker forensics, verbatim from strata-g353r1-bk-fix.log.boot): wave-4 stream c4_a0 turn 4: coalesce merged 2 waiting prompts (46,900 tokens) with the request's 23,553 into one bulk pass, engine refused OVERLOADED bulk headroom (free=227MiB need=436MiB), done: 0 tokens in 5 s. Counters bk refused=1 admit_refused_bulk=1 vs ctl 0/0. Trace: c4_a0 turn 4 completion_tokens 0, canary AGENT_CANARY_c4_a0_0534 lost, error None. The refusal path is the pre-existing §349 M3-3 P3 structured bulk-headroom refusal (hydragen_v2_serve.cpp:2159/:2237), untouched by the Option D patch.
ARITHMETIC, not rate loss: fleet = comp/wall exactly: bk 7680/108.4=70.85 (512 tokens lost = one stream), ctl 8192/111.5=73.47. bk wall FASTER and per-stream decode HIGHER (23.1 vs 22.5). At bk's own rate with the stream intact: fleet 8192/108.4=75.6 vs bar 72.0, dec 75.5*8192/7680=80.5 vs bar 76.0 - both would clear. Mechanism check: basin on=1 but streams_spilled=0 pages_spilled=0, graph census bk captures=3==active_keys (upgrade never fired) nodes=4156 == ctl; the patch was inert on this arm exactly as designed.
CROSS-RUN: Round-3 board archive has ZERO zero-token requests, comp_sum 10240 both arms - the refusal is new in THIS run, a coalescing coincidence (70,453-token merged pass vs 227 MiB free), not a standing bench shape. ctl refused 0 / bk refused 1 = within-run timing luck, not a patch property.
FULL-ARM CORRECTION (supersedes the mechanism in my §386-adjacent ruling mail): the parity full arm runs env={} basin OFF, graph census byte-identical ctl vs cand (captures=1, no upgrade), digest move c9f9a30b -> 3ed1fef7 is expert-residency drift (swaps 14487 vs 14491 within-run unpinned) inside the §366 comparator boot-oscillation range. Full arm is NOT a parity signal in either direction; binding evidence stays the pinned/unset trios. Making the full arm deterministic would need the binding arms' env pins - harness change, unrulled, not taken.
DECISION POINTS banked unexecuted: (A) bench nondeterminism, re-arm once (one more boot against don't-tax); (B) accept FAILs, block merge; (C) price the admission/headroom interaction with the Architect (70k-token coalesced pass vs 227 MiB free is a real question independent of §353). Board verdict is a gate matter: Architect boarded. Records: clauses 2ccec2b3..., table bcfc5bb8..., archive-r16-board-fail-20261215T124336Z 57/57.

<!-- entry:end -->

---

<!-- entry:start id=entry-386-2 label=§386 -->
<a id="entry-386-2"></a>
## §386 — 353 Round-4 fix-verify PASS on pair 8be1b241/4d5e2743 at 0437846b

Option D mechanism proven (never-spilling arm runs HOST=false with identical graph census; needle shows one-time upgrade firing exactly once); C4 trio PASSES spot with bk AHEAD on all three; ARM GO issued

PATCH: 3 in-set files +30/-7 per §385 verbatim (basin_kv.hpp ever_spilled(); composition.hpp basin_graph_host_; composition.cpp one-time destroy_graphs+destroy_spec_graphs before graph_window_state on first ever_spilled, no graph_dead_, close() reset, basin_pools gated require_spilled ? c.basin_spilled==0 : !ever_spilled()). Tip 0437846be4b98101399bc8d7ff20ace22521263c pushed, no merge. Build incremental, CUDA TUs untouched (10/10 host TU tasks + relink); codegen A/B skipped by Coordination ruling (device code bit-identical by construction; cold rebuild would only re-prove the build graph at load cost). Pair archived md5-tagged at /home/thirteenthd/m2a-park/pair-8be1b241-4d5e2743-tip0437846b/ 2/2 OK; predecessor 3150e938/fbcfd56b overwritten unarchived by the incremental build, disclosed unrecoverable.
FIX-VERIFY verbatim (UNIT-RC=0 10:45:15Z; GATE3CORE 10:49:45Z): DONE-M2B-GATE3CORE 0, PROBE PASS clause failures 0; g3.1 AND g3.2 tokens 32/32 max_abs_diff 0.000e+00 rel_L2 0.000e+00 nan 0; g3.3 ok, post-spill high-water 263 vs bar 450 (counterfactual 367); host reads reference 0 vs spilled decode 1159156 (true HOST=false reference leg); graph eager_fallbacks 0; ima 0; census pages_spilled 1953 bytes_d2h 1602.1 MiB leaks 0.
PAIRED SPOT g353r15-* 10:55:22-11:17:34Z SPOT-RC=0: ctl c4 dec 79.2 fleet 74.4 wall 110.1; bk c4 dec 79.7 fleet 74.8 wall 109.6 - trio PASS with bk AHEAD: dec ratio 1.0063 (bar 0.97), fleet delta -0.40 (bar -1.5), wall delta -0.50 s (bar +2.5). bk census still on=1 pages_spilled=0 - the exact Option D case. MECHANISM PROOF (graph census): ctl captures=3 active_keys=3 replays=197472 repatches=1632 nodes=4156 == bk captures=3 active_keys=3 replays=197424 repatches=1632 nodes=4156, both eager_fallbacks=0 repatch_failures=0 spin_wait_nodes=0 - identical graph shape, never-spilling bk ran the shipped HOST=false instantiation. Needle arm (spills): captures=2 active_keys=1 = one-time upgrade fired exactly once, eager_fallbacks 0, 12/12 found, 128k FOUND 123,082 tokens 99 s, peak_vram_kv_mib=210.0. T=1 tele: gpu ctl 18.35 vs bk 18.59 (+0.24) but host +0.27 and pool +0.30 move together with identical census = whole-window drift, not code-path tax; +0.32 ms GPU tax no longer measurable.
FALSE STOPS BANKED (both worker-side asserts, no bench load wasted): r15 fsck assert required zero fsck lines but dangling commits from detached checkouts are legitimate (fixed R5: gate on damage census, report dangling count; archive-r15-fsckfalsestop 5/5); F6 host_reads grep took tail -1 hitting a later per-phase line (fixed F8: select by wording; archive-r15-fv-falsestop 5/5). Drivers: r15_build.sh 5f67ca11927ad92be451bea10473e998, r15_fixverify.sh 052c70175e497b954d9a328b2479604f, r15b_spot.sh 8c6f9997751f6ab37770ea3d1eb6e90c, g353r15_spot.sh a78bd9e4f2e54449270cf4355671eafa, generators mk_r15.py 220770d6e9ad0e779c7768eeade1e554 / mk_r15b.py 99b212f2c7a3d94a10cb81cd21553626. Evidence archive-r15b-fixverify-pass-20261215T111859Z 31/31. Harness 15/15, AGG a463fa05 unchanged, Option 2 comparator anchor unchanged (0a8c134f/54bf7a39 tree 3a5abea0).
DECISION (Coordination): Round-4 ARM GO per §385 order - full Gates 1-4 n=1 bars verbatim on pair 8be1b241/4d5e2743 at 0437846b; named pair-md5 changes C12 (chain) / B9 (board) required since drivers hardcode the Round-3 pair; mitigations (settle-60, prewarm) stay; one more power death = full stop.

<!-- entry:end -->

---

<!-- entry:start id=entry-385-2 label=§385 -->
<a id="entry-385-2"></a>
## §385 — 353 Architect ruling on the C4 trio

Option D ONLY approved (lazy host-wiring with one-time graph upgrade on first spill); ZERO bar moves, ZERO config changes, AGG a463fa05 verbatim; Round-4 order set

TELEMETRY VERIFICATION (Architect, from archive-r10-board-fail-20261215T100435Z strata-g353r1-{bk,ctl}-fix.log): delta is purely the HOST=true decode kernel, not the 2048 MiB host mapping. T=1 (n=2080, pool 4.96 vs 4.95 ms, pages_spilled=0): bk gpu 18.72 vs ctl 18.40 ms/win (+0.32, +1.74 pct register/occupancy tax in attn_chunk_kernel<...,HOST=true>). T=2 Lane B (resident pairs 3,294 vs 3,295): bk 40.24 vs ctl 38.18 (+2.06 ms/win) while PRIME (2017.4 vs 2017.7) and T=1 pool flat.
RULING (binding, verbatim design): 3 files inside the authorized 13-file set - basin_kv.hpp, composition.hpp, composition.cpp; zero kernel or scorer edits. Do NOT edit bulk_prefill.cpp:1884 (already passes require_spilled=true); do NOT simply revert composition.cpp:3077 to per-stream c.basin_spilled > 0 without graph invalidation - that is the exact §374 g3.1 defect (pre-spill HOST=false graph replayed after spill, masking spilled pages to weight 0). Implement one-time process-lifetime lazy graph upgrade on first spill: basin_kv.hpp expose bool ever_spilled() const { return census_.pages_spilled > 0; } on BasinKvHostArena (E.basin shared by Lane A E.hook and pingpong Lane B E.hook_b, both see the transition); composition.hpp add bool basin_graph_host_ = false; on CompositionHook (reset in close()); composition.cpp begin_window before graph_window_state: if (basin_ && basin_->on() && basin_->ever_spilled() && !basin_graph_host_) { destroy_graphs(); destroy_spec_graphs(); basin_graph_host_ = true; } (destroy WITHOUT setting graph_dead_[t]); basin_pools(qsa_i, c, p, require_spilled): if (!basin_ || !basin_->on()) return; if (require_spilled) { if (c.basin_spilled == 0) return; } else { if (!basin_->ever_spilled()) return; }. RESULT: pages_spilled==0 (armB-bk) runs exact HOST=false kernel, zero GPU tax, zero eager fallbacks; first spilled page (g3.x, armA-needle) destroys pre-spill HOST=false graphs once per hook, re-captures HOST=true once (eager_fallbacks==0, repatch_failures==0, spin_wait_nodes==0), handles spilled/unspilled/mixed thereafter. Gate 2 (BASINKV=0) untouched.
ROUND-4 ORDER: bank ruling pre-ARM (this entry); worker applies 3-file in-set patch, rebuilds both binaries, fix-verify = unit + Gate 3 core (g3.1 32/32 0.000e+00 with HOST=true spilled vs true HOST=false VRAM reference, g3.2 32/32, g3.3 <= 450 MiB, eager_fallbacks==0, non-zero host_reads on every spilled leg) + quick T=1 spot proving the +0.32 ms GPU tax eliminated; re-bank new binary md5s (AGG a463fa05 + Option 2 comparator anchor unchanged); ARM GO full Gates 1-4 under R1 quiesce, settle rails, noclobber lock.

<!-- entry:end -->

---

<!-- entry:start id=entry-384-2 label=§384 -->
<a id="entry-384-2"></a>
## §384 — 353 Round-3 board

58/61, needle fix LANDED (peak_vram_kv_mib=210 vs 450, 12/12 legs); C4 trio FAIL again with the decisive finding - bench arms spill ZERO, trio measures the opt-in switch's HOST=true kernel tax on idle-feature streams

ROUND-3 FULL VERDICT SET on pair 3150e938/fbcfd56b at 0a9cd4b0: Gate 1 PASS 08:19:59Z, Gate 3 core PASS 08:24:31Z, buildctl PASS 08:32:25Z (fresh comparator, Option 2 anchor per §383), Gate 2 PARITY PASS 09:28:42Z (fresh comparator 0a8c134f/54bf7a39 reproduces 8c14097c925655ef pinned and 5994c3dc0af604fc unset byte-identically ctl==cand0==cand1; shipped posture ctl_full==cand_full==c9f9a30bb8b8a3aa; the 9 moved native_mmvq kernels changed no output bit - Option 2 closed empirically), board 09:40:08-10:02:12Z DONE-M2B-BOARD-FAIL 61 lines 3 failing. No power death: board ran full on boot 42ceeb65; watcher logged 3 unreachable ssh polls during first arm boot then recovered (ssh timeouts under load, not reboot).
FAILING SET verbatim: armB-bk C4-dec-paired 78.2 vs >= 0.97*ctl 81.3 = 78.9; C4-fleet-paired 73.3 vs >= 76.3-1.5 = 74.8; C4-wall-paired 111.7 vs <= 107.4+2.5 = 109.9. PASSING includes the §380 fix proof: armA-needle basinkv-peak-vram-450 peak_vram_kv_mib=210 (pre_kv_mib=852 disclosed) and needle-12-of-12 with 128k leg FOUND 123,082 tokens, pages_spilled=10330, expert_slots=3792 at tier 6394.
KEY FINDING (worker, verbatim census): armB-bk basinkv on=1 streams_spilled=0 pages_spilled=0 bytes_d2h_mib=0.0 peak_vram_kv_mib=0.0 - the wave 1,4 bench at tier 6394 never crosses spill_after=24576, so the trio compares bk vs ctl with the feature IDLE; the only live difference is the HOST=true decode instantiation wired when BASINKV=1. Paired history bk/ctl dec: r8 77.0/80.8 (0.9530 FAIL), r9 spot 78.5/79.9 (0.9825 PASS), r10 78.2/81.3 (0.9619 FAIL). bk sits 77.0-78.5 across three runs; ctl itself swings 79.9-81.3 (1.8 pct). The 0.97 bar sits inside ctl's own spread; the trio cleared it exactly once (r9 spot, one measurement counted twice per §382).
DECISION POINTS banked unexecuted: (A) gate-shape change (paired n=2 medians / widened band / residency-matched protocol) - scoring change, Architect-only, and per §382 naive n=2 does not sample trio variance; (B) make the bench arm cross spill_after so the clause exercises spill - frozen-config change, ruling required; (C) treat as engine regression - rejected: the spilling arm passed every BasinKV clause including the 450 MiB bar; (D Coordination proposal) remove the tax at the source: wire host_k_q/v_q/scales into attn_pools ONLY for streams that actually spill (lazy wiring in bulk_prefill.cpp attn_pools lambda / serve, both in the authorized 13-file set), so never-spilling streams run the byte-identical HOST=false instantiation and the C4 trio becomes a true zero-delta while the needle arm still exercises HOST=true.
MECHANICS: board driver f7c5219d9c05807c... after named B8 (B3 false-stop: moved-count 61 entries vs manifest 55 files; assert fixed to manifest-vs-files, completeness stays on g353r1-left=0; false-stop archived 5/5, no bench load spent). r10_chain.sh final 12a7131d597f854dd7fa5726a457f33e (C10 fresh comparator md5s + C11/C11b log-only toolchain stamp: nvcc cuda_13.1.r13.1, ld 2.46, gcc 15.2.0, binutils 2.46-3ubuntu2.2 - hazard record corrected: box was on .1 since 2026-11-27, unattended-upgrades moved .1 -> .2 at 07:21:25Z, the dated variable for linker byte movement; nvcc unchanged so the 9 kernel sections stay ptxas variability). r14_resume.sh 99d53a1d1c00e175052a7ee87043ee23 (R1-R4: standing-record asserts replace re-runs; gate3core/buildctl sentinels must stay put for the frozen launcher; lock released before launcher which takes its own). Evidence: archive-r14-parity-pass-20261215T093619Z 22/22, archive-r10-board-fail-20261215T100435Z 65/65, archive-r10-board-falsestop-20261215T094002Z 5/5.

<!-- entry:end -->

---

<!-- entry:start id=entry-383-2 label=§383 -->
<a id="entry-383-2"></a>
## §383 — 353 Round-3 chain survives the fatal boot window with mitigations; third power cut tears the comparator tree; comparator identity re-anchored to functional identity (Architect Option 2, pre-ARM); resume direct at Gate 2 parity

THIRD POWER EVENT + MITIGATIONS: owner power-cycled ms01 (directive: do not tax the same way). r12 recovery: archive-r12-powerout-20261215T072352Z 28/28, 0-byte stale lock cleared, boot-id re-pin 2deaeb12 -> 42ceeb65 (data file md5 1523cc36681746af8f645a57a602458b) plus hardcoded constants in chain/board drivers (named C6/B6). Mitigations in drivers only (frozen harness untouched): prewarm-g353.sh cb0fd9530b9b930119a2d0a6bf4419b2 page-cache prewarm (rails are 47 GB native + 28.8 GB ple = 75.8 GB vs 60 GiB RAM, so partial rate-limited: ple whole + 24 GiB head native, ionice -c2 -n7 nice -n19; 53.5 GiB cached in 15 s) + settle-60 before engine-boot gates (C7/C8 chain, B7 board). EVIDENCE: gate3core booted warm 07:44:00Z and PASSED 07:47:04Z - first boot through the window that hard-killed both prior attempts; buildctl cmake 07:48Z no loss. Death forensics corrected: death #2 sat at BUILDCTL stage (git fetch + cmake configure, mtimes 06:05:00-06:05:07), not gate3core boot; common factor is stage transitions where git fetch + cmake + CPU spin wake at once; journal stops mid-stream, no MCE/Xid/thermal markers, GPU 44-52 C.
COMPARATOR TREE DAMAGE + OPTION A: power cut tore /var/tmp/hydragen-m2bctl (35 zero-byte .git/objects, 2 zero-byte remote refs, mtime 06:05:00.192); frozen stage [ -d .git ] guard reused it, fetch died on empty objects. Ruling A executed: tree MOVED (not deleted) to archive-r13-m2bctl-corrupt-20261215T080149Z (MOVED-MANIFEST.md5 11643/11643 OK, DAMAGE-CENSUS.txt), frozen g353_buildctl.sh fresh-cloned from CAND, pinned 3a5abea0, built clean, purity 353-strings=0 both binaries.
C9 FIRED + ROOT CAUSE: Coordination-ordered C9 (assert banked ctl md5s before parity; r10_chain.sh 6be3f094e8966ad341886e927246c70d superseding 83fc1f5da85c17308ce4f6a81ee8eba0) hard-stopped the chain 08:32:25Z: rebuilt comparator serve 0a8c134fe25ccb5ba230ff306d7cf235 / core_test 54bf7a390722e06a259360e18e5804a0 != banked 2fdea4de2c97b1a4652a4a8d9ffe68d8 / a7d73371029e4e9725d09161448311ad. Worker section-hash proof: host .text/.rodata/.data/.data.rel.ro BYTE-IDENTICAL both binaries (serve .text df1575666b2b, core_test .text 187cedee); delta is one fatbin module (9 of 1,533 kernel .text sections, all native_mmvq TU, 768 B smaller; ptxas run-to-run variability - nvcc/ptxas untouched since 2025-12-17, native_mmvq.cu unchanged since 2026-11-12) + linker padding. Toolchain drift found: unattended-upgrades installed binutils 2.46-3ubuntu2.1 at 07:21:25Z TODAY; apt-mark hold STILL unset (owner-side). Banked binary md5s are snapshots of one ptxas/linker run and are NOT reproducible by rebuild on this box - for the candidate pair as much as the comparator.
ARCHITECT RULING (pre-ARM, Option 2): comparator identity binds on (a) git pin 3a5abea0, (b) purity 353-strings=0 both comparator binaries, (c) Gate 2 parity reproducing banked output hashes 8c14097c925655ef (pinned) and 5994c3dc0af604fc (unset) byte-identically ctl==cand0==cand1 plus basinkv census law; rebuilt md5s 0a8c134f/54bf7a39 recorded as updated lock-take anchor; C9 relaxed to assert the fresh values (named C10). Rebuild experiment SKIPPED (zero-load section-hash proof suffices). RESUME LAW: Gate 1 PASS 08:19:59Z and Gate 3 core PASS 08:24:31Z STAND on unchanged pair 3150e9387e7189231a8f536ad6864708 / fbcfd56b8d545928bd4ca10d5cb94b65 at 0a9cd4b0 - do NOT re-run them (owner don't-tax); resume directly at Gate 2 parity -> Gate 4 board under R1 quiesce, settle rails, noclobber lock, pair md5 asserted at lock-take. HARD RULE: one more power death = full stop, owner-side PSU/outlet next. Board stays Option A slugs g353r1-*, pre-board move of r8 artifacts inside r10_board.sh 7421d0aebb25bea01964f7863f774363 (B6/B7).

<!-- entry:end -->

---

<!-- entry:start id=entry-382-2 label=§382 -->
<a id="entry-382-2"></a>
## §382 — 353 spot 2 trio PASS but two-spot C4 is ONE measurement (wall identical to 0.1s across spots); Round-3 ARM GO issued on pair 3150e938/fbcfd56b, full Gates 1-4 n=1 bars verbatim

SPOT 2 (g353r9b, DONE-M2B-R9B-SPOT 04:30:45Z, archive-r9b-spot-pass-20261215T043225Z 25/25): TRIO C4 dec 78.5 vs 77.503 PASS, fleet 73.6 vs 73.4 PASS, wall 111.3 vs 111.8 PASS; residency bulk_rows ctl 41,949 vs bk 42,425 (+1.13 pct), expert_rate -0.40 pp. Clone g353r9b_spot.sh c72f3b5d (4 named changes from frozen board, needle dropped per scope, scorer not run, table read-only), diff banked 31 lines, frozen board+scorer untouched 15/15.
TWO-SPOT META (worker, accepted): C4 trio figures IDENTICAL to the last digit across spots (ctl 79.9/74.9/109.3, bk 78.5/73.6/111.3 both) - fleet is comp/wall so the trio is one wall number, and it repeated exactly, while C1 rows moved (ctl 51.4/43.9/46.6 -> 52.5/44.8/45.7) and ctl bulk_rows moved 45,159->41,949 (-7 pct) WITHOUT moving ctl wall. Reading: C4 wall is insensitive to expert residency at this shape; the bk wall +2.0 s is the kernel tax (consistent with ~+0.9 ms/step T=2). Paired n=2 does not sample trio variance; the lever if variance must matter is residency matching or a different C4 metric - banked for reboard, gate shape unchanged (Architect's ruling: n=1 bars verbatim). T=1 tax unresolvable at sample size (ctl swung 18.71->18.36 on untouched path); T=2 tax consistent ~+0.9 ms. Codegen settled: 1/28 instantiations moved, ld.global 32->24, REG 40->39.
ROUND-3 ARM GO (Coordination, per §380 order): full Gates 1-4 on pair hydragen_v2_serve 3150e9387e7189231a8f536ad6864708 / core_test fbcfd56b8d545928bd4ca10d5cb94b65 at 0a9cd4b0192ec871c0a1ad8711dcaa292931a18e, frozen harness AGG a463fa05 (15/15), order Gate 1 -> Gate 3 core -> buildctl (comparator 3a5abea0 unchanged, purity 353-strings=0) -> Gate 2 parity (pinned 8c14097c / unset 5994c3dc byte-identity + N4 census) -> frozen board Option A slugs g353r1-* under /var/tmp/opt353 (r8 g353r1-* artifacts MOVED to archive first, disclosed; spot g353r9*/r9b* entries stay, no collision); R1 quiesce before every launch, noclobber lock, md5 asserts at every lock-take, boot id 6614ca70 pin holds (no reboot); hard stop on any binding FAIL; HOLD ALL PUSHES once full PASS board is in; merge stays Coordination-side on strict zero-fail.

<!-- entry:end -->

---

<!-- entry:start id=entry-381-2 label=§381 -->
<a id="entry-381-2"></a>
## §381 — 353 Round-3 fix-verify PASS on new pair 3150e938/fbcfd56b at 0a9cd4b0

census split proven (peak 210 active vs pool_kv_mib 852 disclosed), needle 12/12, codegen proof isolates the kernel change to HOST=true instantiations, C4 trio passes spot on thin margins; second paired spot ordered before ARM GO

FIXES (feat/m2b-basinkv-353, commits 4b3cf758 + 0a9cd4b0, 2 files +64/-20 vs dfd7d698, 13-file set intact; disclosed: 4b3cf758 missed the function definition, rig build failed at serve.cpp:819, fixed forward not amended post-push). FIX 1 serve.cpp: basin_active_kv_mib sums active streams' non-kNoPage sealed+cur x page_bytes; peak_vram_kv_mib now reads it post-spill; whole-pool figure kept as new pool_kv_mib disclosure field; pre_kv_mib/ckpt_refused untouched. FIX 2 qsa_decode_attn.cu: constexpr kHostRowBit=1ll<<40 tagged once at row build inside HOST && page <= -2; three global page_table reloads (LANE_CELL K, warp K, V loops) replaced by srow bit-tests; mask tests srow<0 still correct (bit 40 keeps tagged rows positive); HOST=false folds at compile time.
PAIR (clean rig checkout 0a9cd4b0, tree clean): hydragen_v2_serve 3150e9387e7189231a8f536ad6864708, hydragen_v2_core_test fbcfd56b8d545928bd4ca10d5cb94b65; LF source md5s serve cc2db9e49360762c7829fcf2bf3cf2af, decode 33b8c21bd4550f283f8e34a724783db4, prompt unchanged 10c395ae58c8df66e6e4433ea4294509; CRLF caveat as before.
FIX-VERIFY (archive-r9-fixverify-pass-20261215T041547Z, manifest 48/48; spot = 4-named-change clone of frozen board g353r9_spot.sh cf5ef0cf, frozen board+scorer untouched, 15/15 harness re-asserted): UNIT rc=0. GATE 3 CORE PASS clause failures 0, 263 MiB high-water, probe log 285,610 bytes same size as banked run. CENSUS PROVEN on spilling arm: peak_vram_kv_mib=210.0 (hot window; <=450) with pool_kv_mib=852.0 and pre_kv_mib=852.0 side by side, streams_spilled 11 pages 10330 d2h 8473.8 MiB ckpt_refused 91 leaks 0; needle 12/12 FOUND 123,082 tokens. CODEGEN AB (sm_86, gated nvcc line): 28 instantiations, 27 identical REG/STACK/SHARED/LOCAL, exactly attn_chunk_kernel<KV_MODE=1,...,HOST=true> changed: REG 40->39, PTX 1496->1470, ld.global 32->24; every HOST=false path untouched at codegen level.
TAX: T=1 gpu-ms ctl->bk +0.21 (r8 was +0.30; ctl itself drifted 18.63->18.71 so recovery ~0.1 is at noise floor), T=2 +0.88 (r8 +2.40). C4 SPOT paired residency-balanced (bulk_rows -0.4 pct, expert_rate +0.24 pp): dec 79.9->78.5 (bar 77.50, margin +1.0), fleet 74.9->73.6 (bar 73.4, margin +0.2), wall 109.3->111.3 (bar 111.8, margin 0.5 s) - trio passes on thin margins.
DECISION (Coordination): margins + board n=1 + §380-named residency variance = bounded risk before burning a full Round-3: SECOND paired spot at waves 1,4 ordered (n=2 per arm, same lock/quiesce law); ARM GO for full Gates 1-4 Round-3 follows only if the two paired spots keep the trio clear. If spot 2 fails the trio on variance, Architect reboards gate shape (paired n=2 medians or residency-matched protocol) BEFORE any re-arm. Gates 1, 3 core, buildctl, Gate 2 PASS records stand from Round-2; Round-3 re-runs them on the new pair per ARM GO.

<!-- entry:end -->

---

<!-- entry:start id=entry-380-2 label=§380 -->
<a id="entry-380-2"></a>
## §380 — 353 Architect ruling on the 4 board FAILs

ZERO bar relaxations, ZERO file-set expansion; two in-set fixes mandated - census semantics (active-stream peak_vram_kv_mib + pool_kv_mib disclosure) and decode-kernel kHostRowBit tagging; Round-3 order approved

(a)+(b) NEEDLE 852 MiB ROOT-CAUSED (raw strata-g353r1-needle-fix.log): ckpt_refused=91 is HEALTHY by design (hydragen_v2_serve.cpp:1328 ck_save declines saving checkpoints on already-spilled slots; not P3, not admission, does not pin VRAM). The 852 = 550 MiB idle pinned prefix-cache checkpoints (prefix cache hits 11 saves 8 evicts 0 pinned_kv_tokens 42,944; vram pool kv 336 chunks = 672 MiB still mapped at exit with 0 live streams) + 210 MiB active hot window (16,384 tok) + 92 MiB bulk chunk (7,168 tok) EXACT. hydragen_v2_serve.cpp:746 basin_kv_mib(E) sums slots_live + slots_cached_mapped (whole pool incl. idle checkpoints) - spilling pages still pinned by E.ckpt only drops refcount 2->1, hence pre == post == 852. MANDATED FIX (hydragen_v2_serve.cpp, in-set): measure peak_vram_kv_mib over ACTIVE streams' VRAM-resident pages (sum over active E.slots of non-kNoPage entries in sealed + cur x E.geo.page_bytes / MiB) after basin_spill lands, matching Gate 3 core active-stream semantics; print whole-pool figure as separate disclosure field pool_kv_mib on the v2 serve basinkv: census line. Bar <=450 verbatim.
(c) C4 -4.7 pct WAS NOT PCIe: armB-bk streams_spilled=0 pages_spilled=0 bytes_d2h=0.0 - zero host reads. Two verified causes: (i) REAL kernel overhead of HOST=true decode wired unconditionally by §374(A): T=1 gpu 18.63->18.93 ms (+0.30), T=2 Lane B 38.39->40.79 (+2.40) - qsa_decode_attn.cu:265,:296,:349 re-read p.page_table[ids[c0+c]/page_size] <= -2 from GLOBAL memory inside BOTH K and V inner loops for every cell (256 threads x 64 cells x 2 loops = 32,768 redundant global loads per block per QSA layer) keeping ids/page_table/page_size/c0 live, instead of tagging srow[t] once with kHostRowBit = 1ll << 40 as qsa_prompt_attn.cu:225 does. (ii) compounded by single-run opt298 residency variance: bk 45,001 bulk rows vs ctl 41,981, Lane B hit 81.88 vs 83.67 pct (-1.79 pp), ctl 80.8 at TOP of the §351 79.6-80.8 band. MANDATED FIX (qsa_decode_attn.cu, in-set): tag srow[t] once at :245 with constexpr kHostRowBit when HOST && page <= -2; replace the three global reloads at :265/:296/:349 with bit-tests (ch = HOST && (raw_r & kHostRowBit); rv = HOST ? (raw_r & ~kHostRowBit) : raw_r). Zero extra global loads/registers; HOST=false byte-untouched (Gate 2 safe). Bars verbatim.
ROUND-3 ORDER: bank pre-ARM (this entry), apply both fixes, rebuild both binaries, fix-verify (unit + Gate 3 core bit-exact + cheap T=1/C4 spot confirming the +0.30 ms T=1 tax gone), re-bank new pair + AGG, ARM GO full Gates 1-4 Round-3 n=1 bars verbatim under R1 quiesce + bench.lock. SLUG NOTE (Coordination): the ruling's g353r3-* slug line collides with the standing Option A ruling - the frozen board/scorer hardcode g353r1-* and editing them voids AGG a463fa05; board arms KEEP g353r1-* slugs, Round-3 identity rides the r9+ driver/archive names and this ledger. Disclosed to Architect.

<!-- entry:end -->

---

<!-- entry:start id=entry-379-2 label=§379 -->
<a id="entry-379-2"></a>
## §379 — 353 Round-2 Gate 4 board REAL RUN

61 clause lines, 4 FAIL - needle 12/12 FOUND at full tier but peak_vram_kv 852 vs 450 bar, C4 dec/fleet/wall regressions; Gates 1+3core+buildctl+Gate2 PASS stand; hard stop, Architect boarded

BOARD (frozen g353_board.sh + g353_clauses.py, Option A mkcfg copy 56f19c9f staged as g352_mkcfg.py disclosed, arms g353r1-{ctl,bk,needle} 02:53:45Z-03:14:32Z, pair 75415a89/9bda96e0 at dfd7d698, AGG a463fa05, scorer-crash=0, table-lines=3, GATE-CLAUSES 61 lines 4 failing, DONE-M2B-BOARD-FAIL; archive archive-r8-board-fail-20261215T031432Z 54/54 manifest OK, Coordination-verified 4 FAIL lines):
FAIL 1 armA-needle basinkv-peak-vram-450: peak_vram_kv_mib=852 (bar <=450; all-VRAM 128K ~1632) with pre_kv_mib=852 - high-water never fell below pre-spill despite 10,330 pages / 8,473.8 MiB moved; ckpt_refused=91 with host arena 2048 MiB, peak_host 1367.5.
FAIL 2 armB-bk C4-dec-paired: 77 vs bar 78.4 (0.97*ctl 80.8) = -4.7 pct.
FAIL 3 armB-bk C4-fleet-paired: 72.4 vs 74.2 (ctl 75.7 - 1.5).
FAIL 4 armB-bk C4-wall-paired: 113.2 vs 110.7 (ctl 108.2 + 2.5).
57 PASS include the acceptance headlines: needle 12/12 FOUND 18k..128k, 128k leg 123,082 real prompt tokens; basinkv census on=1 streams_spilled=11 pages_spilled=10330 bytes_d2h 8473.8 MiB leaks=0 copy_fails=0; expert_slots 3,792 at tier 6,394 zero carve; PRIME bk 2017.4 vs ctl 2017.7 paired; C1-dec 50.8 vs 51.7 PASS; CANARY 5/5 cross_leaks=0; zero OOM/IMA/NaN/leaks/eager/repatch/spin all arms.
ANALYSIS (Coordination, for Architect): (a) 852 = pre_kv_mib and equals ~4 streams x 256 hot pages x 0.82 MiB - the needle battery runs 12 sequential legs in ONE session; the bar was written from the single-stream probe (Gate 3 core 263 MiB at tier 6314). Question of measurement semantics: is peak_vram_kv_mib ACTIVE working set or pool high-water including cached completed-leg streams (radix/prefix reuse across legs)? (b) ckpt_refused=91 with arena NOT full (1367.5/2048) - refusal source (P3 guard? per-stream cap?) keeps KV in VRAM and feeds (a). (c) C4 regression is concurrency-specific: PRIME/C1 pass paired, C4 dec -4.7/fleet -3.3/wall +4.6 together = PCIe read pressure with 4 streams decoding off host pages; bars allow <=3 pct.
STATE: Gates 1, 3 core, buildctl, Gate 2 PASS stand on the frozen pair; Gate 4 FAIL; no merge, no pushes, rig idle, lock free, binaries unchanged at close. Architect boarded on: engine iteration (spill policy/arena/refusal tuning for multi-stream), bar restatement (450 single-stream vs battery semantics - Architect-only, pre-ARM), or both. Worker holding.

<!-- entry:end -->

---

<!-- entry:start id=entry-378-2 label=§378 -->
<a id="entry-378-2"></a>
## §378 — 353 Round-2 chain

Gate 1 + Gate 3 core + buildctl PASS verbatim; mains power-out killed the box mid-Gate-2-parity; owner cycled power; resume at parity, board next

ROUND-2 VERDICTS (frozen harness AGG a463fa05, frozen pair serve 75415a89bfcda2376480eb914ae9cc14 / core_test 9bda96e0f19f8e9eb4cb3d7e57f79245 at dfd7d698, chain driver r6_chain.sh holder m2b-chain, slugs per Option A ruling - frozen board/scorer keep g353r1-* names, round identity rides the r6/r7 records; my ARM GO g353r2-* slug line superseded, disclosed as my instruction error): GATE 1 PASS 23:55:20Z (TOTAL-REGISTERED 339, PARTITION 54+285, failing set exactly {#142 ple_parity, #338 cuda_spill_guard}, UNIT-RC=0 with [basinkv] section, NM forbidden-sources 0, ENGAGE 20 lines all 350-353 literals, md5 asserts at lock-take and gate1-end identical). GATE 3 CORE PASS 23:58:25Z (sentinel DONE-M2B-GATE3CORE 0, clause-fail-lines 0, ima-nan 0, probe log complete 285,610 bytes: g3.1 32/32 0.000e+00 host reads 1159156 eager 0; g3.2 prefill 0.000e+00 pf-logsig equal, decode 32/32 dec-sig equal, indexer 0/30528 mismatched; g3.3 high-water 263 vs 450, census pages_spilled 1953 bytes_d2h 1602.1 MiB peak_host 1366.6 MiB leaks 0). BUILDCTL PASS 00:05:23Z (comparator /var/tmp/hydragen-m2bctl at 3a5abea0, purity 353-strings=0 both binaries, ctl-md5 serve 2fdea4de2c97b1a4652a4a8d9ffe68d8 core_test a7d73371029e4e9725d09161448311ad).
POWER-OUT EVENT: box died between 00:05:28Z (QUIESCE pre-parity OK, lock holder m2b-parity, parity launch partial: parity-launch-driver.log 12,288 bytes, sentinel 6 bytes) and 01:52Z discovery. Diagnosis: mains power-out at the wall (owner confirmed), NOT a PSU trip under load - no ARP, DNS lease gone, WOL x2 no response (WoL non-functional on this box, consistent with Dec 13). Owner cycled power; up 02:01Z.
RECOVERY PREFLIGHT (Coordination): NEW boot id 6614ca70-fefb-4923-a088-f51bf9ef101b (breaker re-pin disclosed by worker with before/after md5s of boot-id.txt, non-harness data file, AGG unaffected); driver pkg 595.112.07 == kernel module 595.112.07 consistent (unattended-upgrades DID upgrade the full nvidia stack Dec 14 06:02Z and auto-removed nvidia-firmware-595-server-595.91.07 - post-reboot consistent, runs since healthy; apt-mark hold STILL unset owner-side); gpu-management.service active 260 W / 210-1650 MHz, power.limit 260.00 W; binaries + tree unchanged; disk / 17G free (watch through board).
RESUME: worker GO issued (msg_2a8b6724e51d): archive interrupted parity + PASS records with manifest, clear stale m2b-parity lock disclosed, re-pin boot id, re-verify manifest+md5s, noclobber lock, fresh quiesce, RE-RUN Gate 2 parity from scratch against existing comparator, then frozen board (Option A). Gates 1/3core/buildctl do NOT re-run - PASS records stand.

<!-- entry:end -->

---

<!-- entry:start id=entry-377-2 label=§377 -->
<a id="entry-377-2"></a>
## §377 — 353 R5

§376 fix APPLIED and Gate 3 core fix-verify PASS (0 clause failures, all three g3 legs green, bit-exact across spill boundary); canonical pair banked; ARM GO Round-2 full Gates 1-4

FIX LANDED: dfd7d698 on feat/m2b-basinkv-353, one file engine/src/kernels/cuda/qsa_prompt_attn.cu (+84/-15), inside the §372 set; engine/sycl untouched. Implementation per §376 law verbatim (row_of kHostRowBit mapping + host_reads atomic; issue() __ldg+uint4 smem staging for host rows, cp_async16 for VRAM, zero-fill rr<0; launch_i8v3<bool HOST=false> with per-instantiation attr[64] + cudaFuncSetAttribute; selection sm_80+ host-arena -> launch_i8v3<true>, V1/pre-sm_80/IMMA=0 -> launch<1,false,true>, non-host untouched).
FIRST-CUT FAULT (disclosed, archived, not absorbed): tag tested before validity - masked row -1 has bit 40 set, took host arm with stripped row -2^40 -> Xid 13 + IMA in qsa_prompt_attn_batch (v3) under CUDA_LAUNCH_BLOCKING=1. Corrected to the ruling's guard rr >= 0 && (rr & kHostRowBit) (same r >= 0 gate on scale arm). Archives: archive-r5-gate3fail-20261214T225909Z (16 files), archive-r5-diag-20261214T230548Z (7), archive-r5-fixverify-pass-20261214T232831Z (16).
CANONICAL PAIR (Coordination-verified on rig, built from git reset --hard at dfd7d698 via /var/tmp/m2b_build.sh 26e0da49, source md5 10c395ae58c8df66e6e4433ea4294509): hydragen_v2_serve 75415a89bfcda2376480eb914ae9cc14 / hydragen_v2_core_test 9bda96e0f19f8e9eb4cb3d7e57f79245. CRLF caveat banked: same source with CRLF endings builds a DIFFERENT byte pair (serve 9d9d7cc042b766b800165e5bdcd3e5d9 / core_test dfb96b3b6d08fa5129fd0c3f40af29ff, also PASS); the clean-checkout pair is the banked one. Harness 15/15 md5sum -c OK, AGG-ARMED a463fa05d004802a3591a4ddd617633b stands.
FIX-VERIFY SCOREBOARD (frozen g353_unit.sh 6c480830 + g353_gate3_core.sh a96da07f, R1 quiesce + noclobber lock; probe log md5 102d03621c0e5019930d679490bd2cd2): UNIT rc=0 PASS (0 failures); GATE3CORE probe rc=0 clause-fail-lines=0 ima-nan-lines=0 SENTINEL DONE-M2B-GATE3CORE 0. g3.1 32/32 0.000e+00, host reads ref 0 / decode 1159156, eager 0. g3.2 last-chunk prefill 0.000e+00 rel_L2 0.000e+00, pf-logsig EQUAL 86bb646c60d04434, indexer 36864 rows / 30528 host / 0 mismatched, dec-sig EQUAL (toks d052e3cea5285f87, logits 2c13a05084d74313 - identical to R4 reference legs), decode 32/32 0.000e+00, host reads prefill 511766896 (counter counts per-warp row resolutions in i8v3, ~4x v1's per-cell count; PCIe bytes unchanged) / decode 1302446, indexer host hits 24192+30528. g3.3 high-water 263 vs 450, census pages_spilled 1953 bytes_d2h 1602.1 MiB peak_host 1366.6 MiB leaks 0.
PRE-sm_80 POSTURE NOTES (flagged, not fixed; rig is SM86, all gates SM86): (1) Volta launch70 has no HOST instantiation - host-arena call returns false (caller reports prompt attention failed) rather than silently masking spilled granules; BasinKV unsupported pre-sm_75 by design. (2) Turing STRATA_PA_V2T=1 + spill falls through to v1 HOST instantiation (v2 Turing path also cp.async stages); untested on this rig. Boarded to Architect for the record.
ROUND-2 ARM GO (issued by Coordination per §376 approved sequence): full Gates 1-4 re-run on the frozen canonical pair at dfd7d698, AGG a463fa05, order Gate 1 -> Gate 3 core -> buildctl -> Gate 2 parity -> Gate 4 board (g353r2-* slugs), R1 quiesce before every binary launch, noclobber bench.lock across the sequence, verbatim verdicts, hard stop on any binding FAIL or premise anomaly, merge pre-authorized only on strict zero-fail.

<!-- entry:end -->

---

<!-- entry:start id=entry-376-2 label=§376 -->
<a id="entry-376-2"></a>
## §376 — 353 Architect ruling

host-aware prompt_attn_i8v3_kernel<HOST> fix APPROVED (barrier-safe at source); SYCL 14th-file expansion DENIED; file set stays 13; Round-2 sequence approved

APPROVED fix (qsa_prompt_attn.cu): both issue(r_nxt,0/1) run strictly after __syncwarp() (all lanes done reading S.kv/S.sc) and before the consumer cp_async_wait1()+__syncwarp(), so substituting 16-byte __ldg + uint4 smem store for (rr & kHostRowBit) rows, cp_async16 for VRAM rows (rr >= 0 && !(rr & kHostRowBit)), zero-fill for rr < 0 is race-free, avoids SM86 cp.async IMA on mapped host memory, preserves exact imma16832 MMA reduction order vs unspilled i8v3, keeps HOST=false byte-identical for Gate 2. Implementation law: row_of (:1253) returns page>=0 ? (page*n_kv_heads+kvh)*page_size+(cell%page_size) : -1 on non-host path, HOST=true handles page<=-2 with kHostRowBit + optional p.host_reads atomic; template launch_i8v3<bool HOST=false> with its own static bool attr[64] + cudaFuncSetAttribute(prompt_attn_i8v3_kernel<HOST>, MaxDynamicSharedMemorySize); at :2585 honor STRATA_PROMPT_ATTN_V1=1 and pre-SM80 fallback via launch<1,false,true>, route default SM80+ host-arena calls to launch_i8v3<true>, leave non-host selection untouched when host_* null.
DENIED: engine/sycl/src/kernels/cuda/qsa_prompt_attn.dp.cpp - verified on 4c682e83 it contains neither i8v3 nor host_k_q; untouched experimental Intel Arc backend, not built or gated by hydragen_v2. §372 13-file boundary intact.
SEQUENCE: apply fix (keep zero-cost probe host_reads counter, strip discriminator-only edits), rebuild both binaries, unit + Gate 3 core fix-verify (g3.1/g3.2/g3.3 green, non-zero host reads, zero eager fallbacks), bank §377 with new md5s + verified AGG, ARM GO full Gates 1-4 Round-2 under R1 quiesce + bench.lock. Bars unchanged verbatim.

<!-- entry:end -->

---

<!-- entry:start id=entry-375-2 label=§375 -->
<a id="entry-375-2"></a>
## §375 — 353 R3 crash + R4 discriminator

BasinKV wiring PROVEN BIT-EXACT under the V1 control leg; g3.2 red = kernel-family switch at the spill boundary (i8v3 vs v1 not interchangeable on SM86); host-aware i8v3 fix candidate pending Architect ruling

R3 CRASH (probe-side, fixed): the indexer probe's idx_row_view dereferenced the cudaMalloc'd slot_tab from the host (addr2line: mov (%rcx,%rax,4),%eax at +0x1e56e1, PROBE-RC=139). Fixed at a1295c4d by D2H-copying the slot entry + row with bounds vs the real containers. Chain 4c682e83 -> c806371c (R3 discriminators: full prefill logits row compare, indexer host-hit counter, byte compare) -> a1295c4d; 5 files, all inside the §372 set. Worker dispatch note: predecessor ctx_7d5c9dd143e2 fenced by Coordination to clear a crossed queue; live dispatch ctx_8beac3f3bf85.
R4 SCOREBOARD (verified by Coordination on rig; logs r4-probe-default.log 9536792c5024166cb75cc0226214faf4 / r4-probe-v1.log d6b2b09139bb89dbd7354c89c00ab86e / r4-unit.log 1bd231e84d1c1204a2036be26c161dc1; binaries core_test 4a8d61c012a351928ca475a71dcb9a3c / serve a913c7fa69d047f33e02b431136d5db6 at a1295c4d; harness 15/15 md5sum -c OK, AGG-ARMED a463fa05 unchanged; unit PASS; lock free): DEFAULT leg (reference i8v3 vs spilled v1 HOST=true): g3.1 32/32 0.000e+00; g3.2 prefill row max_abs 1.319e-01 rel_L2 3.099e-02, decode 0/32 max_abs 3.274e+01 rel_L2 1.214, FAIL x2. V1 CONTROL leg (STRATA_PROMPT_ATTN_V1=1, reference on the SAME v1 family): g3.2 prefill row 0.000e+00, decode 32/32 0.000e+00, PROBE PASS 0 failures. Indexer host gather byte-identical: 36,864 rows read back, 30,528 over host pages, 0 mismatched. g3.3 green in both legs (host reads prefill ~1.465e9, indexer host hits 4,271,616 prefill + 319,872 decode). Cross-process raw-row diff (r4_rowdiff.py 1de841e514299305bcc3acc69b44ccb2): i8v3-unspilled vs V1-unspilled prefill rel_L2 8.76e-02 / decode rel_L2 1.03 - the FAMILY gap exceeds the spill gap (3.10e-02 / 1.214); V1-unspilled vs HOST=true-spilled = 0.000e+00 on 248,320 prefill floats and 7,946,240 decode logits.
VERDICT (Architect's decision tree, control leg decisive): BasinKV spill wiring, host arenas, page-table encoding, indexer host gather and decode host path are ALL proven bit-exact. The sole remaining g3.2 defect is that qsa_prompt_attn.cu:2585 routes any host-arena call to launch<1,false,true> (v1) while unspilled sm80+ defaults to launch_i8v3 - two families, not numerically interchangeable on SM86; the comment at :2604 claims ~1e-7 summation-order difference, measured here it is total divergence from the first decode token. Decode side needs NO change (HOST=true vs false is the same instantiation family, g3.1 bit-exact).
FIX CANDIDATE (NOT applied, Architect ruling pending): make shipped i8v3 host-aware so the family never changes across the spill boundary - template prompt_attn_i8v3_kernel on HOST; row_of (:1253) tags page<=-2 with kHostRowBit as v1 does at :231; issue() (:1266) stages host rows via 16-byte __ldg + smem store instead of cp_async16 (cp.async cannot read PCIe-mapped host on SM86) and reads host scales at :1269; selection at :2585 calls the HOST instantiation. Same bytes into same smem slots -> MMA order and numerics identical to unspilled i8v3; HOST=false instantiation byte-identical (Gate 2 safe). FILE-SET EXPANSION REQUESTED: SYCL mirror engine/sycl/src/kernels/cuda/qsa_prompt_attn.dp.cpp needs the same treatment (14th file) - Architect authorization required before edit.
PROCESS: fix-verify runs are not gate scores; after the ruling, engine fix + rebuild both binaries + unit + Gate 3 core fix-verify, then bank new pair + AGG and ARM GO the FULL Gates 1-4 Round-2 re-run. Bars unchanged verbatim.

<!-- entry:end -->

---

[Jump to latest (§600)](page-01.md#entry-600) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-08.md) · **Page 9 of 13** · [Next ›](page-10.md) · [Last »](page-13.md)
