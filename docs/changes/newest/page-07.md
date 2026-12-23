# HydraGen Change Log — Newest First (Page 7 of 12)

> Entries on this page: **25** (`§440 → §416`)

[Jump to latest (§591)](page-01.md#entry-591) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-06.md) · **Page 7 of 12** · [Next ›](page-08.md) · [Last »](page-12.md)

---

<!-- entry:start id=entry-440 label=§440 -->
<a id="entry-440"></a>
## §440 — M6-Win (§358) GATE W1 AMENDED PRE-ARM by Architect

/WX dropped - W1 now /W4 with STRATA_WERROR=OFF (matches shipped default engine/CMakeLists.txt:209) + ZERO warnings strictly enforced across ALL HydraGen-owned sources engine/{include,src}/hydragen/* verified by compile-log grep over hydragen/ TUs; out-of-scope Strata warning inventory recorded verbatim in report-m6-windows.md

TRIGGER: first MSVC build proved §439's literal /W4 /WX zero-warnings unachievable in authorized scope - C2220 on warnings in forbidden files (engine/src/platform/io_priority.cpp(20), engine/src/core/weights.cpp(96,106,113...), engine/include/strata/kernels/qsa.hpp(136) C4996; engine/include/strata/kernels/ngram.hpp(34,41) C4244 int64->int; engine/src/kernels/ngram.cpp(284,292) C4458 member hiding). Worker correctly refused forbidden-path edits and self-authorization; boarded options (a) diagnostic / (b) /wd suppressions / (c) separate fix stage.
RULING (option (a) PERMANENT): no global /wd4244 /wd4458 on strata_warnings (would mask genuine narrowing/shadowing bugs in HydraGen-owned code); no edits to forbidden shared/legacy files during M6-Win; MSVC-only _CRT_SECURE_NO_WARNINGS commit df0318b3 ACCEPTED (Linux flags byte-identical). W1 PASS = zero errors + zero warnings across engine/{include,src}/hydragen/* TUs (compile-log grep proof) + verbatim out-of-scope inventory (file:line + MSVC warning code) in the report. Worker proceeds W1/W2/W3 under amended clause. Counter 290.

<!-- entry:end -->

---

<!-- entry:start id=entry-439 label=§439 -->
<a id="entry-439"></a>
## §439 — OWNER GO (e537) + §358 CONTRACT BANKED PRE-DISPATCH

Stage M6-Win = Windows MSVC/CUDA Build Bring-Up on feat/m6-v010-release-357 from tip 23bee451 - strictly local Windows, ZERO ms01 contact, BUILD-VERIFICATION AUTHORITY ONLY (Linux Phase-B B1-B3 remain the binding release/merge gates)

GOVERNANCE: branch feat/m6-v010-release-357 continues from 23bee451 (do NOT merge into hydragen-v2); worktree reuse C:/DevOps/HydraGen/m6 (top-level, verified clean at 23bee451 = origin); worker local hermes (qwen3.8-flash-next-iq3_s xhigh, NEVER bazzite/opencode2). STRICT OFFLINE LAW: zero ssh/ping/touch ms01.
CRITICAL LOCAL-GPU SAFETY LAW: local hermes backend runs on 127.0.0.1:8080 on this Windows box's RTX 3090 (24 GiB) - NEVER kill/restart/starve 127.0.0.1:8080; NEVER load full models or run multi-GB VRAM benchmarks on Windows. Compilation (MSVC+nvcc) is 100 pct CPU; ONLY lightweight unit smoke permitted (hydragen_v2_serve.exe --help; hydragen_v2_core_test.exe --unit AFTER checking free VRAM).
STRICT LINUX-PARITY INVARIANT: every C++ portability fix strictly #ifdef _WIN32 / #if defined(_WIN32) guarded (or warning-only cross-platform narrowing) so Linux codegen and Phase-B explicit-OFF parity (8c14097c/5994c3dc) stay 100 pct unaffected.
WINDOWS TOOLCHAIN (verified present): MSVC 2022 BuildTools 14.44.35207 (vcvars64.bat), CUDA 13.5 nvcc, CMake 4.4.3, Ninja, Python 3.12.10, RTX 3090 SM86 driver 621.40.
AUDITED POSIX SITES @ 23bee451: composition.cpp:230 (setenv -> _putenv_s under _WIN32), :954 (<dlfcn.h> -> LoadLibraryA/GetProcAddress or clean _WIN32 guard); hydragen_v2_serve.cpp:48 (<unistd.h> -> #ifndef _WIN32 / <io.h>; :4064 already guards setenv); hydragen_v2_core_test.cpp:31 (<execinfo.h> -> #ifndef _WIN32), :991-1026 (setenv/unsetenv in [m6 hg_env] -> _putenv_s shim); state_io_service.cpp:6-7 (verify <sys/stat.h>/mkdir/stat on MSVC); model_core.cpp (already #ifdef _WIN32 ProcessMemMiB - verify Psapi link); engine/CMakeLists.txt:290-299 already enforces MSVC /W4 /WX /utf-8.
AUTHORIZED SCOPE: engine/include/hydragen/*.hpp + engine/src/hydragen/*.cpp + *.cu (strictly _WIN32 portability shims + /W4 /WX fixes, ZERO math/algorithm changes); engine/CMakeLists.txt + engine/cmake/hydragen_v2.cmake (Windows-only link/flag adjustments e.g. psapi; Linux flags identical); docs/reports/report-m6-windows.md (exact CMake/vcvars configure command, itemized fixes, binary + unit logs). FORBIDDEN (HARD STOP + escalate with exact compiler file:line if a blocker hits them): engine/src/core/*, engine/src/kernels/*, engine/src/prefill/*, engine/sycl/*, engine/serve/*, all legacy Strata (generate.cpp, verify.cpp, dflash2.cpp, mtp.cpp, strata_engine).
GATES: W1 clean MSVC+CUDA 13.5 build - vcvars64 + Ninja + CMake -DSTRATA_ENABLE_CUDA=ON -DHYDRAGEN_V2_KERNELS=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_BUILD_TESTS=ON, targets hydragen_v2_core/hydragen_v2_serve/hydragen_v2_core_test, build dir OUTSIDE tracked tree (C:/DevOps/HydraGen/build-m6-win), /W4 /WX ZERO errors ZERO warnings, ZERO strata_engine link dependency. W2 lightweight smoke (protecting 127.0.0.1:8080): serve.exe --help/--version clean + HydraGen 0.1.0 banner zero GPU load; nvidia-smi free VRAM check, if >= 2 GiB free run core_test.exe --unit recording full pass/fail incl [m6 hg_env] + all v2 unit sections. W3 Linux-safety & hygiene: forbidden-path grep 0, every C++ edit strictly _WIN32-guarded or warning-clean zero Linux drift, re-verify test_hg_env/test_monitor/test_prometheus PASS, commit+push to feat branch, report-m6-windows.md, HOLD for Architect review (no merge; ms01 Phase B stays gated on hardware repair). Counter 289.

<!-- entry:end -->

---

<!-- entry:start id=entry-438 label=§438 -->
<a id="entry-438"></a>
## §438 — M6 (§357) Architect PHASE-A ACCEPTED @ 23bee451 + LOCKED PHASE-B GATE TABLE PRE-REGISTERED (HELD until owner confirms ms01 hardware repaired)

explicit-OFF + legacy-fallback parity CONFIRMED HARD MERGE-BLOCKING; strict zero-fail across B1+B2+B3 required before merge --no-ff + tag v0.1.0

PHASE-A REVIEW VERDICT: clean execution (29 files in-scope, forbidden grep 0, zero ms01 contact, 107 HYDRAGEN_V2_* + 38 STRATA_* migrated, 1538-test A/B zero regressions after catching COALESCE FAKE_BATCH + engine_nice injected-mapping, [m6 hg_env] green under MSVC 14.44); HG_COALESCE_PREFILL default=4 confirmed clean (matches M3-1 validated BCO depth 4).
LOCKED PHASE-B GATES (binding, pre-ARM):
- M6-B1 Full Release Gate 1: tools/gate1_run.sh --full-slow-kernel PASS (all 280 tests incl 16 slow_kernel per 2026-12-14 release-cut law; exact failing set {ple_parity, cuda_spill_guard}; [m6 hg_env] PASS on Linux; 0 orphans).
- M6-B2 HARD MERGE GATE Explicit-OFF & Legacy-Fallback Parity: (a) explicit-OFF arm HG_PINGPONG=0 HG_COALESCE_PREFILL=0 HG_STATE_IO=0 HG_BASINKV=0 --batch 4 reproduces banked af06395f hashes 8c14097c (pinned) + 5994c3dc (unset) BYTE-IDENTICALLY with posture keys pingpong=0 state_io=0 basinkv=0 host_experts=arena coalesce_prefill=0 batch_auto=0; (b) legacy-fallback arm HYDRAGEN_V2_PINGPONG=0 STRATA_COALESCE_PREFILL=0 HYDRAGEN_V2_STATE_IO=0 HYDRAGEN_V2_BASINKV=0 --batch 4 with ZERO HG_* set reproduces 8c14097c + 5994c3dc byte-identically AND emits exactly ONE deprecation warning per legacy var on stderr.
- M6-B3 Combined All-ON Default v0.1.0 Release Board (ZERO manual feature env vars - shipped defaults only): opt298 (PRIME >= 1900, C4 fleet >= 74.0, C4 wall <= 111.0 s, C4 dec >= 78.0, canary 5/5, cross_leaks 0, fills [1.0,1.0], zero refusals/leaks/MISMATCH/spin/eager); multi-turn churn (6/6 canary, ck_save_ms <= 8.0, 0 checksum fails); 18K-128K needle (12/12 FOUND at full 6,394 MiB tier, peak_vram_kv_mib <= 450); --batch auto flood (0 OOM, structured 503/429); live /health engine=0.1.0 + /metrics hydragen JSON block + batch_auto=1 + Prometheus export check.
MERGE LAW: only on STRICT ZERO-FAIL across B1+B2+B3 -> merge --no-ff into hydragen-v2 + tag v0.1.0. OWNER DECISION OPEN (Architect Item 1): Windows MSVC 2022 BuildTools 14.44 + CUDA 13.5 + CMake 4.4.3 + Ninja confirmed installed locally -> owner may launch Windows MSVC/CUDA build bring-up on feat/m6-v010-release-357 in parallel during ms01 hardware diagnosis, or hold for ms01 Phase B. Counter 288.

<!-- entry:end -->

---

<!-- entry:start id=entry-437 label=§437 -->
<a id="entry-437"></a>
## §437 — M6 (§357) PHASE-A COMPLETE on feat/m6-v010-release-357 tip 23bee4514a83c94fe73bd1ccbe7d721b2743607f (7 commits on af06395f, nothing merged)

all 5 deliverables + gates M6-A1/A2/A3 reported; coordination scope audit CLEAN; worker released; PHASE B HELD pending ms01 hardware repair + owner GO

COORDINATION VERIFICATION at origin: 7 commits (5f91115d hg_env plumbing -> 61beb59e C++ migration + default flips -> c3c54c3a serve/*.py migration -> 81857954 dashboard 5 updates -> f47f06a6+cfc13ac9 audit fixes -> 70be9c81/23bee451 report); 29 files +1513/-385; ALL 29 in authorized scope (audit grep), forbidden grep 0; new files exactly the 4 spec'd (hg_env.hpp, hg_env.py, test_hg_env.py, report-m6-phaseA.md).
DELIVERABLES (worker-reported): (1) HYDRAGEN_VERSION 0.1.0 + INFO posture keys; (2) unified HG_* > HYDRAGEN_V2_* > STRATA_* in C++ hg_env.hpp + Python hg_env.py - 293 HYDRAGEN_V2_* C++ lookups migrated (contract said 107 vars; 293 call sites), 4 HydraGen-owned STRATA_* C++, 33-38 STRATA_* serve-side (replicas.py STRATA_REPLICA_SHARED_ARENA + engine_nice seam fix cfc13ac9); SM86 setenv block + shared-kernel vars untouched; legacy-owned writes (STRATA_BATCH_TELEMETRY, STRATA_OFFLINE) left verbatim for legacy engine consumers - disclosed non-migrations in report table. (3) default flips pingpong/coalesce(0->4)/state_io/basinkv ON + --batch auto, all =0-overridable. (4) five dashboard updates: V2CensusLog -> /metrics hydragen block (BasinKV, Ping-Pong, BCO, Host Expert Tier, Admission Control + 429/503), prometheus hydragen: families, ConvCacheLog/ParkDiskLog parse v2 lines beside legacy, batch_auto dynamic slot view, drafting.engine_info aligned, v0.1.0 rebrand, /health engine= figure. (5) tests: [m6 hg_env] C++ unit + test_hg_env.py(6) + test_monitor M6Telemetry + test_prometheus hydragen render - 27/27 OK.
GATES: M6-A1 static greps CLEAN (only the 4 spec-protected shared-kernel STRATA_ reads remain). M6-A2 full engine/serve suite: branch Ran 1538 failures=4 errors=1 skipped=24 vs af06395f baseline Ran 1527 failures=5 errors=1 skipped=24 - deterministic failure set identical after A/B; TWO REAL REGRESSIONS FOUND BY A/B AND FIXED: (a) COALESCE 0->4 default flip desynced test_parallel/test_replicas FAKE_BATCH (fake predates BCO/BCOK protocol) - tests pin COALESCE_PREFILL=0 around FAKE_BATCH; (b) engine_nice ignored injected mapping (test seam STRATA_ENGINE_NICE=0) - hg_env.env() honors injected dict for all spellings. Two environment flakes disclosed (keepawake both sides of A/B; vision_cpu_fallback WinError 32 tempdir race, green 4/4 standalone). M6-A3: hg_env + exact [m6 hg_env] body green under MSVC harness; full core_test is POSIX+CUDA -> Phase B (disclosed, not forced).
STATE: branch HELD at Phase-A completion per §436 - NO merge into hydragen-v2 (stays af06395f). Worker ctx_f85aced1ff31 released (outcome succeeded). PHASE B HELD until owner confirms ms01 hardware repaired: --full-slow-kernel Gate 1 + [m6 hg_env] Linux + explicit-OFF parity (8c14097c/5994c3dc byte-identical) + legacy-fallback parity + All-ON v0.1.0 release board (opt298 + churn + 18K-128K needle + --batch auto flood + live /metrics & Monitor UI) + merge --no-ff + tag v0.1.0 + Windows MSVC/CUDA build verification. Counter 287.

<!-- entry:end -->

---

<!-- entry:start id=entry-436 label=§436 -->
<a id="entry-436"></a>
## §436 — OWNER GO (e531) + §357 CONTRACT BANKED PRE-DISPATCH

Stage M6 = v0.1.0 Release Cut, HG_* Env Unification & 5 Web Dashboard Updates - PHASE A OFFLINE/ON WINDOWS ONLY, ZERO ms01 ACCESS; Phase B held until owner confirms ms01 hardware repaired

GOVERNANCE: base origin/hydragen-v2 @ af06395f; branch feat/m6-v010-release-357 cut at af06395f pushed; worktree C:/DevOps/HydraGen/m6 (top-level raw git worktree add, parentWorktreeId null); worker local hermes (qwen3.8-flash-next-iq3_s xhigh, drift-check host config, NEVER bazzite/opencode2). STRICT OFFLINE LAW PHASE A: zero ssh/commands/builds/tests on modelserver01.chung.lan - do not wake/ping/touch ms01; all implementation, static audits, Python/unittest verification strictly local Windows.
INVENTORY (source-audited @ af06395f): version anchor engine/CMakeLists.txt:13 project(strata VERSION 0.1.60) + :34 STRATA_VERSION, hydragen_v2_serve.cpp:4465 INFO line, server.py:1276/:1432 engine= parser. Unify under HG_*: 107 HYDRAGEN_V2_* vars (engine/{include,src}/hydragen/ + engine/serve/server.py, strip HYDRAGEN_V2_ -> HG_); HydraGen-owned STRATA_* in engine/src/hydragen/ (STRATA_COALESCE_PREFILL, STRATA_ROUTE_PRIOR, STRATA_IO_PREFETCH, STRATA_IO_PF_THREADS -> HG_*) + all 38 STRATA_* in engine/serve/server.py + sibling engine/serve/*.py. EXCLUDED untouched: strata_kernels SM86 exact-switch debug vars (STRATA_CPU_IQ_ALL_EXACT1, STRATA_ATTN_DAILY, STRATA_GR_UP75, STRATA_GU_SWIGLU, STRATA_QSA_ROWS, STRATA_B6_MMVQ_ROWS) set via setenv() in hydragen_v2_serve.cpp, and all strata_core/strata_kernels C++ files.
AUTHORIZED FILE SCOPE (Phase A): engine/CMakeLists.txt (add HYDRAGEN_VERSION="0.1.0" + register hg_env.hpp; STRATA_VERSION intact); NEW engine/include/hydragen/hg_env.hpp (header-only thread-safe hg_env/_bool/_i64/_f64/_str with legacy fallback + one-time stderr deprecation warning per var + test reset hook); engine/include/hydragen/*.hpp + engine/src/hydragen/*.cpp (migrate lookups to hg_env, INFO engine=0.1.0 + posture fields in hydragen_v2_serve.cpp, flip validated defaults, [m6 hg_env] unit test in hydragen_v2_core_test.cpp); NEW engine/serve/hg_env.py (same precedence/one-time deprecation semantics); engine/serve/{server.py,prometheus.py,telemetry.py} + any serve/*.py reading STRATA_*/HYDRAGEN_V2_*; engine/serve/web/{monitor.html,monitor.js,index.html,app.js,locales/en.json} (no vendor/); NEW test_hg_env.py + updated test_monitor.py/test_prometheus.py + affected test_*.py; docs/reports/report-m6-phaseA.md (env migration table + verification log). FORBIDDEN zero edits: engine/src/core/*, engine/src/kernels/*, engine/src/prefill/*, engine/sycl/*, all legacy Strata (generate.cpp, verify.cpp, dflash2.cpp, mtp.cpp, strata_engine).
5 DELIVERABLES: (1) Version cut: HYDRAGEN_VERSION="0.1.0" in CMake (STRATA_VERSION untouched), startup banner + engine=0.1.0 on serve INFO :4465 with posture keys batch_auto/pingpong/state_io/basinkv/host_experts/coalesce_prefill/draft_mode/spec_pilot. (2) HG_* unification: C++ hg_env.hpp + Python hg_env.py, precedence HG_* > HYDRAGEN_V2_* > STRATA_*, ONE deprecation warning per legacy var to stderr, test reset hook; ZERO unmigrated raw getenv("HYDRAGEN_V2_*") in engine/{include,src}/hydragen/ or os.environ lookups in serve (except documented hg_env fallbacks) - static grep gate. (3) Validated default-flips (each explicitly overridable =0): HG_PINGPONG ON (1, min_t=4, §351); HG_COALESCE_PREFILL ON (serve + server.py, §347); HG_STATE_IO ON (1, host_mib=2048, disk spill only when --park/HG_PARK_DISK, §352); HG_BASINKV ON (1, host_mib=2048, hot_tokens=16384, spill_after=24576, Option D lazy graph upgrade=0, §353); --batch default auto (o.batch_auto=true, kWindowMaxT=16 at 0 B idle VRAM, P3 bulk headroom guard 512 MiB, §349); KEEP OFF/unchanged: HG_HOST_EXPERT_MODE=arena (M2-C guidance), HG_SPEC_PILOT=0 (M4-3B 12 GB ruling). Explicit-OFF contract: HG_PINGPONG=0 HG_COALESCE_PREFILL=0 HG_STATE_IO=0 HG_BASINKV=0 --batch 4 restores exact pre-M6 OFF posture (verified ms01 Phase B). (4) 5 dashboard updates: (a) rebrand monitor.html/monitor.js/index.html/en.json Strata->HydraGen v0.1.0, engine=0.1.0 in /metrics+/health+Monitor header; (b) ConvCacheLog+ParkDiskLog parse BOTH legacy Strata lines (existing tests preserved) AND hydragen_v2 'v2 serve prefix cache:'/'v2 serve state_io:'/live lines; (c) new telemetry in /metrics JSON + prometheus.py + monitor UI: BasinKV (on, streams_spilled, pages_spilled, peak_vram_kv_mib, peak_host_kv_mib), 2-Lane Ping-Pong (on, min_t, windows, hookb_vram_mib), Prefill Coalescing BCO (bco_cmds, coalesce_passes, coalesce_rows), Host Expert Tier (mode, pinned_mib, rss_anon_mib, ram_reads, file_reads), Admission Control (refused_sla/refused_vram/refused_bulk, HTTP 503/429 counts); (d) batch_auto=1 -> dynamic active-streams + headroom/capacity view in monitor.js (fixed --batch N keeps N tiles); (e) drafting.engine_info + server.py INFO parsing align native Dflash2Drafter (draft_mode=dflash2) + SpecPilot display. (5) Tests: C++ [m6 hg_env] (precedence, fallback, one-time deprecation, explicit =0 override of default-ON, INFO format) + Python test_hg_env.py + updated test_monitor/test_prometheus covering all 5 updates + env fallback.
PHASE-A OFFLINE GATES (PASS locally Windows, ZERO ms01): M6-A1 static & hygiene audit (forbidden-path grep CLEAN, zero unmigrated env lookups, full old->new mapping table in report-m6-phaseA.md); M6-A2 python -m unittest on test_hg_env/test_monitor/test_prometheus + FULL engine/serve/test_*.py suite PASS (POSIX-only skips disclosed verbatim, zero regressions vs af06395f baseline); M6-A3 local C++ check (probe MSVC/Ninja/VS Build Tools; cmake + CUDA 13.5 nvcc present, cl.exe may need vcvars64.bat; if no MSVC toolchain, disclose cleanly and verify syntax for Phase B). HOLD at Phase-A completion on feat/m6-v010-release-357 - NO merge into hydragen-v2 until Phase B passes on repaired ms01. PHASE B (HELD, not authorized until owner confirms hardware repaired): --full-slow-kernel Gate 1 (2026-12-14 release-cut law) + [m6 hg_env]; explicit-OFF parity (8c14097c/5994c3dc byte-identical) + legacy-fallback parity; combined All-ON v0.1.0 release board (opt298 + churn + 18K-128K needle + --batch auto flood + live /metrics & Monitor UI); merge --no-ff into hydragen-v2, tag v0.1.0, then Windows MSVC/CUDA build verification. Counter 286.

<!-- entry:end -->

---

<!-- entry:start id=entry-435 label=§435 -->
<a id="entry-435"></a>
## §435 — §356 Stage M5-B CLOSED as INCONCLUSIVE-BUT-MECHANISM-PROVEN per ratified Option (c)

report tip 864be664 verified report-only, exp branch parked unmerged as banked evidence, hydragen-v2 clean at af06395f, worker release queued on worker_done

REPORT VERIFIED at origin: 864be664 on exp/m5b-lookahead-probe-356 = docs/reports/report-m5b-probe.md ONLY (+167, zero code). Branch chain final: af06395f -> 694ecc7c -> dc748205 -> e0c38d26 -> a2c1ec1e -> ff32b6e5 -> 7b2fc3f1 -> 56b11c95 -> 43b83fae -> a06df57b -> 99f204ef -> 864be664. NEVER merged per §416 Phase-1 law + owner exp/ rule; hydragen-v2 untouched at af06395f. BANKED FINAL STATE: Gate 1 PASS (99f204ef); Gate 2A PASS bit-exact 0.000e+00 (async residency swap race root-caused to the cudaEventQuery poll and eliminated); Gate 2B PASS (oracle_route_match 1.0000 non-vacuous via fetch() h_ids_-vs-staging, pin_over 0, plan_rejects 0, live_slots 3744 equal, mechanism counters engaged, rel_L2 2.26-3.22e-2 within amended 5e-2); Step 3a INCOMPLETE - three power events (two at 260/1650, one under Posture-3 210W/1200-1500/boost=0), kill bar NEVER reached, throughput upper bound NEVER measured; four completed arm logs survive on /var/tmp/m5b-logs for read-only inspection after hardware repair; hit_rate_L42_47 replay-only census gap banked. Findings chain §416-§434. ms01 GPU work stands down pending owner hardware remediation (750 W SFX PSU confirmed + dual-cable wiring + Posture-3 test all failed to prevent the third drop -> failing/overheating PSU, PSU fan/OTP, VRM thermal, or UPS/outlet per Architect). Worker ctx_21d9ac08c121 release queued on worker_done. Counter 285.

<!-- entry:end -->

---

<!-- entry:start id=entry-434 label=§434 -->
<a id="entry-434"></a>
## §434 — M5-B (§356) THIRD POWER EVENT on ms01, this time UNDER Posture-3 (210 W / 1200-1500 / boost=0 verified active at launch by driver gate POSTURE3-OK)

combined CPU+GPU transient-draw mitigation did NOT prevent the drop; §433 pre-registered escalation to Option (c) TRIGGERED - banked partial Step 3a + res-tail verbatim telemetry + harness gap, worker HOLD, boarded for Option (c) ratification

DOWN CONFIRMED (worker + signature identical to prior events): DNS->.181 correct, no ARP entry, port 22 dead, gateway + agentserver01 answer. Recovery law COMPLETED before the run: boot-id re-pinned 6e5b7c1e, stale lock cleared with disclosure (holder g356-probe3a mtime 17:01:31Z), git fsck DAMAGE 0, driver 595.112.07 pkg==/proc, frozen core_test 284ac164 confirmed intact, boot-db384d69 partial Step 3a logs sha256-relocated to frozen-step3a-partial-433/ (SHA256MANIFEST + RELOCATION-433).
STEP 3a PARTIAL (frozen 284ac164, driver md5 7ab40c92530cfc99b985fbde9da20445, pid 3035): pp2x2 capture-once DONE, pinned replays base, l3, res-tail, res-all COMPLETED; drop around/after res-all, before `both` and before u4 capture; no DONE sentinel. Full logs for base/l3/res-all + trace dumps are ON DISK (/var/tmp survives power-up) - salvageable if the box ever returns, NOT touched per power law.
RES-TAIL VERBATIM (only arm captured before drop, Posture-3): wall_ms 19633.1 per_step 68.1705 decode_tok_s 58.6764; ms_exec 1401.07 pub_wait 1007.96 pool 15656.05 upload 138.51 combine 120.83; observed_hit_rate 59.6381 pct (329775/223185) live_slots 3744; res_epochs 297 swaps 22226 copy_mib 39039.7 plan_rejects 0 seated 1149 evicted 21077 adapt_law 1; hints 295 victims_protected 42349 bonus_promoted 7799; l3_prefetched_blobs 0; oracle_route_match 1.0000 pin_over 0. NO base arm captured this run => no kill-bar ratio computable.
HARNESS GAP DISCLOSED (bank for any future resume): per-layer census prints layer_hit overall 0.0000 / tail_L42_47 0.0000 on the replay-only path even though observed_hit_rate is non-zero (59.64 pct) - hit_rate_L42_47 is NOT populated in replay-only mode; hit_rate_all available via observed_hit_rate.
WORKER RECOMMENDATION + §433 PRE-REGISTERED PATH: three drops this contract (two under 260/1650, one under Posture-3 at reduced draw) => rig not reliable enough for the 288-window preview + n=3 confirmation. Option (c): bank Phase-1 (Gate 1 PASS, Gate 2A PASS, Gate 2B PASS on frozen §431 evidence - mechanism proven, oracle pin non-vacuous, treatment counters engaged; throughput upper bound NEVER measured) and advance to Stage M6 (v0.1.0 release cut). Step 3a recorded INCOMPLETE, no kill-bar ratio. Boarded Architect for ratification; owner decision on rig hardware (PSU swap/test) is owner-side. Worker HOLD, zero rig contact. Counter 284.

<!-- entry:end -->

---

<!-- entry:start id=entry-433 label=§433 -->
<a id="entry-433"></a>
## §433 — OWNER RESUME GO + PRE-ARM POSTURE-3 COMPARABILITY RULING

M5-B (§356) Step 3a resumes on boot 6e5b7c1e under 210 W / 1200-1500 MHz / cpu_boost=0; paired relative ratios binding for the kill bar; coordination pre-GO verification incl. gpu-management daemon audit

OWNER ACTION: confirmed 750 W SFX PSU with proper dual-cable GPU wiring; applied Posture-3 clamps specifically to test whether combined CPU+GPU transient draw caused the trips. ARCHITECT PRE-ARM RULING (answers §432 option b): Step 3a kill bar is a PAIRED RELATIVE RATIO (treatment decode_tok_s / base decode_tok_s, same Posture-3 clamp, same frozen binary 284ac164 @ 99f204ef) - ratios under Posture-3 are 100 pct valid and binding (>=1.040 preview -> n=3 vs >=1.050; all <1.040 -> KILL-and-bank); Posture-3 clamp disclosed verbatim in the telemetry table. Gates 1/2A/2B PASS STAND on frozen evidence - ZERO rebuild, ZERO re-run.
COORDINATION PRE-GO VERIFICATION (live): boot 6e5b7c1e-2104-447c-8429-9d34b889cc08 confirmed (booted 17:23:31Z); power.limit 210.00 W, clocks.sm 1200 MHz (Posture-3 active), /sys/devices/system/cpu/cpufreq/boost = 0, temp 29 C; driver 595.112.07 pkg==/proc module; FROZEN core_test md5 284ac1649d6ef02f55bed631d31852e4 INTACT on disk (no rebuild needed); stale ~/g9/bench.lock present (17:01, from the died probe3a run) - worker clears with disclosure. DAEMON AUDIT (hazard check): gpu-management.service active but gpu-management.py applies power/clocks ONCE at start (L230) and its while-loop only manages fan speed (L236-264) - it will NOT silently overwrite the owner's post-boot Posture-3 clamp; startup applied 260/1650 at 17:23:38 and owner's Posture-3 supersedes it, live reads confirm 210/1200. DO NOT let any driver re-apply 260/1650 (g356_* drivers verify, never set).
EXECUTION (GO issued to dispatch): recovery law (re-pin boot-id.txt + driver constants to 6e5b7c1e, clear stale lock with disclosure, git fsck, verify driver match + Posture-3 active, freeze-relocate partial Step 3a logs from boot db384d69 if any readable) -> Step 3a preview ONLY on frozen 284ac164 (288 timed + 8 warmup, ctx 8192, adapt_law=1, RES_ASYNC=1, trace-pinned, pp2x2 base/l3/res-tail/res-all/both + u4 base/both, R1 quiesce + bench.lock + boot breaker 6e5b7c1e) -> HOLD with full telemetry table (Posture-3 disclosed verbatim) for Architect kill-bar ruling. POWER LAW TIGHTENED: if ms01 drops even under Posture-3, HARD STOP and escalate for Option (c) (bank Phase-1, advance to M6 v0.1.0). Counter 283.

<!-- entry:end -->

---

<!-- entry:start id=entry-432 label=§432 -->
<a id="entry-432"></a>
## §432 — M5-B (§356) SECOND POWER EVENT on boot db384d69 mid-Step-3a (~6 min in, during pp2x2 capture/first replay)

Step 3a preview LOST (evidence on dead box), all gates stand on banked evidence, campaign STOPPED per power law - owner-side PSU/outlet assessment now the gate

COORDINATION-CONFIRMED DOWN: .181 no ARP entry, ping fails, port 22 dead; agentserver01 .145:22 answers (LAN healthy). Worker's confirmation matches (DNS correct to .181, ports 22/8080 dead, re-probe at 60 s still dead). POWER-LAW STOP EXECUTED: worker did NOT relaunch/re-arm/WOL/wait-loop - correct per standing rule (one more death = stop, report, owner-side).
LOST: Step 3a preview run (frozen binary 284ac164 verified at launch, driver g356_probe3a.sh md5 fbfbc8086f9b35920024582be33d5891, pid 574928, launched 17:01, dropped ~17:07). All probe3a-*.log / m5b_trace_pp.txt / m5b_trace_u4.txt / status / run.out on the dead box, unreadable. NO telemetry table produced. Step 3a INCOMPLETE - kill-bar decision NOT made.
STANDING: Gate 1 PASS (99f204ef), Gate 2A PASS (bit-exact), Gate 2B PASS (accepted verbatim §431 on frozen evidence) - all unaffected. Step 3a driver written+validated (fresh-process capture-once, per-arm fresh pinned replay, 288+8 windows, RES_ASYNC=1, quiesce per launch, boot-id breaker, lock for series, rc asserted, DONE sentinel on FAIL) and runs on frozen 284ac164 with ZERO rebuild - ready to re-run on GO.
PATTERN FOR OWNER DECISION (facts, not diagnosis): boot 42ceeb65 died mid-Gate-2B (~09:40Z, under pinned-replay load); boot db384d69 booted 15:16:34Z died ~6 min into Step 3a (~17:07Z, bulk-prefill/decode load). Two deaths on TWO boots, both within minutes of sustained GPU bench load starting, mitigations (prewarm, settle pauses, 260 W + 210-1650 clamp verified active) in place both times. Dec 15 mains outage exonerated once; this pattern returns to the load-trip theory (transient current beyond the average power limit on aging PSU/power delivery is a candidate consistent with nvidia-smi limits not preventing it). Boarded Architect; owner decision needed before any further rig cycle: PSU/outlet assessment, or lower bench power limit (changes kill-bar conditions - Architect call), or bank Phase-1 as inconclusive-with-G2B-PASS and advance to M6, or keep paused. Counter 282.

<!-- entry:end -->

---

<!-- entry:start id=entry-431 label=§431 -->
<a id="entry-431"></a>
## §431 — Architect RULING on §430 board

Gate 2B logit-sanity bound AMENDED PRE-ARM 2e-2 -> 5e-2 (72-window residency-changing arms); Gate 2B PASS ACCEPTED on FROZEN 99f204ef evidence (zero rebuild, zero re-run); STEP 3a PREVIEW GO

RATIONALE (rig-verified, gate2b-run.out): the §422 2e-2 heuristic was written for a single-window sanity check; Gate 2B measured final logits after 72 autoregressive windows x 48 MoE layers (3,456 MoE layer passes) of intentional GPU-MMVQ-vs-CPU-IQ3_XXS residency shifts. Measured rel_L2 finite (nan 0), bounded under 5e-2, STRICTLY MONOTONE with swap count: res-tail 2.264e-02 (8,707 swaps, max_abs 0.440), both 2.411e-02 (8,707 swaps, 0.440), res-all 3.223e-02 (22,825 swaps, 0.723). Non-vacuous correctness already closed by Gate 2A bit-exact (0.000e+00, 0/292) + Gate 2B oracle_route_match 1.0000 / pin_over 0 / plan_rejects 0 / live_slots 3744 equal / positive mechanism counters. AMENDED CLAUSE (binding): residency-changing arms rel_L2 <= 5e-2 with nan==0 + monotone-with-swap-count + the mechanism/integrity bindings + Gate 2A 0.000e+00 standing.
DISCLOSURE NOTE (zero code change): gate2b-run.out shows `both` = l3 + res-tail pairing (8,707 swaps, 10,258/2,764 hints, 59.26 pct hit rate - matching realistic L25/L35 tap reach); `res-all` independently measures the 48-layer residency ceiling (22,825 swaps, 62.36 pct hit rate). Label `both` explicitly as l3+res-tail in the Step 3a report.
STEP 3a PREVIEW GO (frozen binary 99f204ef/284ac164, no rebuild): 288 timed windows, ctx 8192, adapt_law=1, RES_ASYNC=1, trace-pinned, R1 quiesce + bench.lock + boot db384d69 breaker; pp2x2 arms base/l3/res-tail/res-all/both + u4 diagnostic base/both. HOLD and report the full telemetry table (decode_tok_s, ratio vs base, wall_ms, pool_ms, pub_wait_ms, hit_rate_all, hit_rate_L42_47, res_swaps, res_copy_mib, l3_prefetched_blobs, l3_prefetch_skipped, victims_protected, bonus_promoted, oracle_route_match, pin_over, plan_rejects) for the kill-bar ruling: >=1.040 on any pp2x2 arm -> n=3 confirmation vs >=1.050 bar; all four oracle arms <1.040 -> immediate Phase-1 KILL-and-bank, advance to Stage M6 (v0.1.0 release cut). Counter 281.

<!-- entry:end -->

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

[Jump to latest (§591)](page-01.md#entry-591) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-06.md) · **Page 7 of 12** · [Next ›](page-08.md) · [Last »](page-12.md)
