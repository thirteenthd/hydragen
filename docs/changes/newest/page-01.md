# HydraGen Change Log — Newest First (Page 1 of 12)

> Entries on this page: **25** (`#291 → §564`)

[Jump to latest (#291)](page-01.md#entry-291) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
« First · ‹ Prev · **Page 1 of 12** · [Next ›](page-02.md) · [Last »](page-12.md)

---

<!-- entry:start id=entry-291 label=#291 -->
<a id="entry-291"></a>
## C:\Users\thirt\AppData\Roaming\orca\chat-scratch\6ee0a2860a72ac6cb9ba27ad5ce6acb7\ledger_588.md

<!-- entry:end -->

---

<!-- entry:start id=entry-290 label=#290 -->
<a id="entry-290"></a>
## C:\Users\thirt\AppData\Roaming\orca\chat-scratch\6ee0a2860a72ac6cb9ba27ad5ce6acb7\entry_587.md

<!-- entry:end -->

---

<!-- entry:start id=entry-586 label=§586 -->
<a id="entry-586"></a>
## §586 — 2026-12-23, v0.3.0 Stage M10-A Phase 2 live ms01 T=16 verification COMPLETE — ALL 5 STAGES PASS, HOLD for Architect merge GO

Executed full 5-stage live verification on ms01 (boot-id ea653ca2-4f60-4d21-9244-87ba70c4d001, 260.00 W read-only clamp intact, hydragen.service stopped & left stopped per owner ruling, RES_VERIFY unset) on frozen canonical T=16 binary from origin/feat/m10a-arch-runtime-v030 @ 78799b35 (code tip ed53edd3; hydragen_serve MD5 fe5659839bd45363934649aaaca4e599, hydragen_v2_core_test MD5 78850e0ffb3e1e889ce88e2f9cb7c5b8, STRATA_WINDOW_MAX_T:STRING=16 asserted). (1) G1 PASS (RC=0, 280 tests, slow_kernel INCLUDED, exact failing set {cuda_spill_guard, ple_parity}), 2x --unit PASS (r1=r2=0, rep-diff 0, all [m10 *]/[m12 *]/[m9b_basin_park]/[v021 f4_f5] green on sm_86), G2 8/8 PASS (exact 8c14097c/5994c3dc banks, r1==r2 x4, 0 leaks/refusals). (2) Zero-tax perf gate vs v0.2.2 (00746f0b, MD5 bd49253f) PASS: PRIME 16,763-tok 2204.00 -> 2202.30 tok/s (-0.08%), TTFT 7605.8 -> 7611.7 ms (+0.08%), C=1 raw decode 46.97 -> 47.39 dec_tps (+0.89%) / 43.55 -> 43.87 wall_tps (+0.73%), C=4 fleet 65.95 -> 66.50 tok/s (+0.83%), READY 24.02 -> 22.01 s (-2.01 s). (3) Live Direct-GGUF (--gguf ONLY, zero --pack, zero --ple-gguf, zero exported tokenizer dir) vs --pack under HG_RES_ASYNC=0: PASS 3/3 byte-identical greedy SHA256s (79bb7870, 54a5bbf4, 40f83b7c), auto-discovered shard 2 + embedded GGUF tokenizer/chat_template, READY 24.01 s vs 22.02 s, 0 leaks. (4) Live --park lazy write-back & cross-boot 0 B rewrite: Boot 1 wrote 0 live .bin files across spill + RAM warm restore (cached=2944, exact sha 3098d1bc7e1db58f) and flushed 553 files (101.0 MiB, spills_disk=1, leaks=0) on graceful shutdown; Boot 2 index_park_dir() restored 3-way byte-identical (cached=2944, sha 3098d1bc7e1db58f, restores_disk=1) and shut down after re-eviction with new_files=0, modified_files=0, disk_write_mib=0.0, leaks=0. Report updated on origin/feat/m10a-arch-runtime-v030; /var/tmp/bench.lock free; HOLDING for Architect --no-ff merge GO to main ahead of Stage M10-B. Counter 435.

<!-- entry:end -->

---

<!-- entry:start id=entry-585 label=§585 -->
<a id="entry-585"></a>
## §585 — 2026-12-23, v0.3.0 Stage M10-A Phase 1 offline implementation & Windows W1-Rel/Python gates GREEN — HOLD for Architect line-by-line review

Cut feat/m10a-arch-runtime-v030 from v0.2.2 (00746f0b) in four clean commits (c4b75616 M10-A-Scaffold rebase + v030 roadmap sync; f93648cd M10-A1 IModelArchAdapter/RuntimeGeometry plumbing removing all kCompiledGeometry from hydragen_serve.cpp, honoring has_indexer=false and StreamStateSpec::total=0 across PagedKvPool/BasinKvHostArena/StreamStatePool/StateIOService/CompositionHook/BulkPrefillPass, and replacing 24x stream-0 sync cudaMemcpy calls in update_pages/update_pages_basin with a single contiguous tables_dev block + persistent pinned staging + single cudaMemcpyAsync on E.ex.stream() with event handoff to ping-pong lane B; cca80882 M10-A2 direct GGUF loader via --gguf / optional --pack with expert_layout_load_from_gguf + WeightTable::{pool_bytes_gguf,load_gguf} + server.py embedded GGUF tokenizer & chat_template fallback; ed53edd3 M10-A3 StateIOService --park SSD-wear minimization with lazy NVMe write-back default + lock-order-safe HostPagePool eviction flush + graceful close() flush + cross-boot park-disk index/skip-if-exists + >24K BasinKV host_blocks disk-dedup skip + opt-in HG_PARK_WRITE_THROUGH=1). Verified 100% offline on Windows (zero ms01 touches, local :8080 untouched): W1-Rel build RC=0 (0 new warnings, 0 nvcuda.dll/strata_engine static deps, hydragen_serve.exe MD5 589B081515F147B162769E0DF6AAFCF1, hydragen_v2_core_test.exe MD5 C8EDE18EF32189CECC80CA57936413D2), local RTX 3090 --unit RC=0 PASS (0 failures across [m10 arch_adapter], [m12 layer_schedule], [m10 update_pages], [m10 direct_gguf] 0.000e+00, [m10 state_io_ssd_wear], [m9b_basin_park], [v021 f4_f5]), Python test_m10_direct_gguf.py 4/4, v022+abort 24/24, bench/agentic 175/175, engine/serve discovery 1,526+ passed with zero regressions. Report banked at docs/reports/report-m10a-arch-runtime.md; pushed origin/feat/m10a-arch-runtime-v030 and HOLDING for Architect review before Phase 2 on ms01. Counter 434.

<!-- entry:end -->

---

<!-- entry:start id=entry-584 label=§584 -->
<a id="entry-584"></a>
## §584 — HYDRAGEN v0.2.2 RELEASED, TAGGED, AND DEPLOYED LIVE ON ms01:8080 VIA ./update.sh DOGFOOD (Architect Phase 2 GO msg_e0bf04a5fd38 + U4 msg_0423dac46d9d)

Landed pre-gate update.sh main() self-update guard (a820089e) and owner U4 dynamic utilized-only slot tiles in Monitor Concurrency States (09376173: app.js renderConcurrency hides idle slots & idle Queue tile, fixes inSlotsCount==0 fallback bug, collapses idle grid with is-idle-compact; app.css explicit [hidden] display:none !important guard; Node.js DOM tests PASS; full engine/serve 1,574 run = 1,525 pass / 39 skip / exact 4+6 baseline NEW=[] GONE=[], 0 regressions). Gated ms01 canonical T=16 (/var/tmp/hydragen-v022-gate @ a820089e, STRATA_WINDOW_MAX_T:STRING=16, CUDA 13.1 sm_86-real, 260.00 W clamp read-only, boot-id ea653ca2): hydragen_serve md5 b824df0a3f32aa21f5aff9c447ab5cf3 / sha256 06ceec0af9ec8f063ca133c45a7904bd3b318ce3fb36dc824a595ac61a4d16b9, hydragen_v2_core_test md5 af59514bafb66b9827d53082ccdef993 / sha256 d73bec50688f08cf67443e38322b58a7b2d7fe01afd16f0ef4d63396caf65f0a; G1 RC=0 exact {cuda_spill_guard, ple_parity}; 2x --unit RC=0 rep-diff 0; default-ON G2 8/8 exact vs 8c14097c/5994c3dc with engine=0.2.2 and 0 leaks; /var/tmp/hydragen-v022-gate removed (df / 47% / 50G free). --no-ff merged to origin/main @ 00746f0b310acfc5651836a4fdb0f747df663961; annotated tag v0.2.2 (tag obj 5955d74a816a763721a4f0ae0ac02d3f49622e01) pushed; bundle C:/DevOps/HydraGen-archive/584-prune/v022-release-584.bundle (42,782 B); feat/v022-monitor-ui-fixes & v022 worktree pruned; ms01 ~/hydragen-sync180 fast-forwarded to v0.2.2. Dogfooded live ./update.sh --force-rebuild on ms01 /home/thirteenthd/hydragen while hydragen.service stayed active on :8080: preserved STRATA_WINDOW_MAX_T:STRING=16, compiled 148/148 into build-release/hydragen_serve (md5 bd49253fa9222b541acda8a0834aa1c0, sha256 e2bae9ffdd9fb15fa918125971522982ef7f18fe4d440edab9465d2f8fd334aa), atomically restarted hydragen.service, passed /health loaded=true engine=0.2.2, left hydragen.json untouched (1797974087 1252), and second ./update.sh short-circuited "HydraGen is already up to date at v0.2.2 (00746f0b)". Live verification PASS on both 127.0.0.1:8080 and 192.168.7.224:8080: /proc/2470784/environ clean ([]), GPU idle 10,745/12,288 MiB @ 36.70 W (260.00 W clamp), bench.lock FREE, /health engine=0.2.2 loaded=true max_context=131072, /metrics park_disk enabled=true/hydragen=true/budget_mib=16384/dir=/home/thirteenthd/hydragen/park-disk & conversation_cache enabled=true/hydragen=true/slots=16/budget_mib=2048/pinned_kv_tokens=65536 & hydragen.census.pingpong on=1/min_t=4/hookb_vram_mib=20.0, / HTML req-head on all 5 HydraGen cards (0 st-card__head) + U4 CSS/JS live, and 2-turn streaming smoke test Turn-2 cached_tokens=1152/1177 (97.9% reuse, requests_reused=1, exact recall HG-V022-LIVE-8080). Counter 433.

<!-- entry:end -->

---

<!-- entry:start id=entry-583 label=§583 -->
<a id="entry-583"></a>
## §583 — v0.2.2 PHASE 1b COMPLETE & GATED OFFLINE ON WINDOWS (U1 sharded-pages fix + I1-I3 install/update/configs/README; ZERO ms01 touch; HOLD FOR FINAL REVIEW)

Completed Phase 1b on origin/feat/v022-monitor-ui-fixes (code+scripts+configs+tests 46395304b3ee67726cd508388e4ac859c3a0f32e 13 files +1554/-674, report 456b5cf6f390f60d155b3a2a85d3a12f2275c066; total vs v0.2.1 f1be6b88: 20 files +2279/-749): (1) U1 fixup in server.py ParkDiskLog._scan_dir descends 1 level into StateIOService 2-hex sharded pages/<hh>/*.bin subdirs (follow_symlinks=False) while keeping flat ckpt/*.bin & flat pages/*.bin supported, verified by sharded assertions in test_hydragen_monitor_v022.py; (2) I1 replaced legacy v0.0.2 install.{sh,ps1} with clean T=16 Release builders (self-contained .venv cmake+ninja, auto GPU VRAM/compute_cap/RAM sizing across Profiles A/B/C, --model-dir/--model/--download-models/--host/--port/--lan/--config/--overwrite-config/--install-service/--dry-run, zero banned v0.0.2 tokens, pure LF + git 100755 on .sh); (3) I2 added executable update.{sh,ps1} (latest v* semantic tag default, --main/--tag/--force-rebuild/--no-restart/--dry-run, dirty tracked-file safety abort, up-to-date short-circuit, preserves STRATA_WINDOW_MAX_T=16 & CMAKE_CUDA_ARCHITECTURES from CMakeCache.txt, builds before restarting active hydragen.service and polls /health loaded=true); (4) I3 removed legacy v0.0.2 configs/ files, added configs/hydragen-12gb-iq3xxs.json & configs/hydragen-24gb-iq3s.json, confirmed no stale root setup.sh exists, updated README.md Quick Start (install/update + manual Linux/Windows -DSTRATA_WINDOW_MAX_T=16 -DGGML_AVX=ON -DGGML_AVX2=ON), and added test_hydragen_install_update_v022.py (10 tests: LF/.gitattributes, zero banned tokens, configs JSON, bash -n, PowerShell AST 0 errors, --dry-run/-DryRun Profiles A/B/C + update). Gates: Windows W1-Rel incremental ninja no-op (BUILD_RC=0, identical MD5s 5465DEDCF001AFE1CA6883650FBA98F4 / 44648930A06D475F571DE48B1049C7F0, --unit UNIT_RC=0, :8080 PID 8656 untouched); Python targeted suite 47/47 PASS (RC=0, 12.35s); full discovery 1,573 run (1,524 pass, 39 skip, 4 fail, 6 err) exact parity vs v0.2.1 (NEW=[] GONE=[], 0 regressions). ZERO ms01 touches. Holding for final Architect sign-off before Phase 2. Counter 432.

<!-- entry:end -->

---

<!-- entry:start id=entry-582 label=§582 -->
<a id="entry-582"></a>
## §582 — v0.2.2 PHASE 1 OFFLINE IMPL COMPLETE & GATED ON WINDOWS (U1-U3 Monitor UI & /metrics fixes, ZERO ms01 touch; HOLD FOR ARCHITECT REVIEW)

Implemented v0.2.2 U1-U3 + version bump (0.2.1->0.2.2) on origin/feat/v022-monitor-ui-fixes (cut from origin/main @ v0.2.1 f1be6b88, worktree C:/DevOps/HydraGen/v022; code+tests 164409f75d2745e3a6bfa4c96c98ded22e14cc18 9 files +659/-89, report b53e12deeacfaa75dffbb78f3da1b4eca4cdcede docs/reports/report-v022-monitor-ui.md): (1) U1 ParkDiskLog matches state_io arm & enforces on==1 and disk==1 on V2STATE, extracts --park (with HG_PARK_DISK env fallback) & --park-budget (bytes//1MiB) from engine.spawn, runs 3.0s TTL-cached scan of <dir>/{ckpt,pages} .bin files into entries/chunks/chunk_bytes/bytes (preserving monotonic spills/restores), and renderParkDisk shows HydraGen --park/docs/TUNING.md copy while preserving legacy Strata STRATA_PARK_DISK/docs/DETAILS.md copy; (2) U2 ConvCacheLog parses prefix cache: on/off boot line (entries/pinned_kv_tokens) & state_io arm host_mib, conversation_cache_view activates enabled=True / slots=16 / budget_mib=2048 at boot (or derived KV MiB when state_io=0), and renderConvCache renders HydraGen copy & Pinned KV budget while preserving legacy Strata conversation_cache_mib path; (3) U3 replaced undefined st-card__head with req-head + cc-card across all 5 HydraGen cards in web/index.html, seeded census.pingpong at boot from ping-pong ON line in V2CensusLog, and defaulted missing armed counters to 0 (?? 0) in renderHydraGen; (4) HYDRAGEN_VERSION bumped 0.2.1->0.2.2 (CMakeLists.txt, hydragen_serve.cpp, hydragen_v2_core_test.cpp; STRATA_VERSION untouched), README/TUNING updated, and test_hydragen_monitor_v022.py added (10 tests incl. Node.js --check & DOM render). Windows W1-Rel (build-v022-win-rel, MSVC 14.44, CUDA 13.5): CONFIGURE_RC=0, BUILD_RC=0 (150/150), 0 warnings in hydragen_serve.cpp, 0 new warnings in hydragen_v2_core_test.cpp, dumpbin 0 nvcuda / 0 strata_engine, hydragen_serve.exe md5 5465DEDCF001AFE1CA6883650FBA98F4, hydragen_v2_core_test.exe md5 44648930A06D475F571DE48B1049C7F0, --unit UNIT_RC=0 (HYDRAGEN_VERSION==0.2.2 PASS, :8080 PID 8656 untouched). Python engine/serve: targeted 37/37 PASS (RC=0); full discovery 1,563 run (1,514 pass, 39 skip, 4 fail, 6 err) exact parity vs main @ v0.2.1 (NEW=[] GONE=[], 0 regressions). ZERO ms01 touches. Holding for Architect line-by-line review. Counter 431.

<!-- entry:end -->

---

<!-- entry:start id=entry-581 label=§581 -->
<a id="entry-581"></a>
## §581 — v0.3.0 M10-A ROADMAP ADDITION BANKED ON dev/campaign-ledger (Architect handoff msg_9ad7de661a0c, docs-only)

Banked StateIOService --park SSD-wear minimization (engine/src/hydragen/state_io_service.cpp) into doc/designs/v030-modular-architecture.md under M10-A alongside RuntimeGeometry and batched async pinned update_pages: (1) >24K BasinKV host_blocks disk-dedup skip (lines 394-402, 586) matching VRAM line 407 disk_on_ && disk_pages_.count(k); (2) cross-boot park-disk boot index on open() & skip-if-exists with header/checksum sanity in write_page_file (line 640) so immutable <hash>_L<layer>.bin blobs are never overwritten across restarts; (3) lazy write-back default on HostPagePool 2 GiB RAM eviction + graceful StateIOService::close() flush on SIGTERM/SIGINT with opt-in HG_PARK_WRITE_THROUGH=1 for crash-first operators (0 B SSD TBW on transient VRAM->RAM->VRAM evictions). Zero touches to ms01 :8080 production or main @ v0.2.1. Counter 430.

<!-- entry:end -->

---

<!-- entry:start id=entry-580 label=§580 -->
<a id="entry-580"></a>
## §580 — HYDRAGEN v0.2.1 PRODUCTION SERVICE DEPLOYED & VERIFIED ON ms01 (:8080, hydragen.service; Architect handoff msg_13f1601e76b4)

Reclaimed /var/tmp campaign clutter on ms01 (bench.lock free, 0 bench/serve procs, removed 47 disposable /var/tmp/hydragen-*, m*-serve, m*-logs, strata-fresh*, v02* trees; /home backups & bench artifacts untouched) dropping / from 91% (8.9G free) to 47% (50G free / 98G). Deployed clean /home/thirteenthd/hydragen checkout at exact tag v0.2.1 (f1be6b8806bef03fc1be790f006dcaf6df94f685), self-contained Python 3.14.4 .venv (requirements + requirements-monitor + requirements-build), and canonical T=16 Release binary /home/thirteenthd/hydragen/build-release/hydragen_serve (STRATA_WINDOW_MAX_T:STRING=16 asserted, CUDA 13.1 sm_86, AVX2, md5 2693e90215b02801998fcb69ff3e1b40, sha256 9e776236d09951f7b8e16da08134641f95f737c22ef60b4d001ea9ac6b9c4ebf). Installed Profile A /home/thirteenthd/hydragen/hydragen.json (0.0.0.0:8080, --max-context 131072, --batch auto, --vram-reserve-mib 1536, --prefill-chunk 7168, --park /home/thirteenthd/hydragen/park-disk, --park-budget 17179869184, aliases qwen3.8-flash-next/hydragen/default, CUDA_MODULE_LOADING=LAZY) and updated ~/.config/systemd/user/hydragen.service (UnsetEnvironment=HYDRAGEN_V2_RES_VERIFY HG_RES_VERIFY STRATA_URL, <=350 W power-limit pre-check preserved, --api-monitor, Alias=strata.service). Enabled & started hydragen.service (active in 20.0s; hydragen-exp.service remains disabled; /proc/1888476/environ clean of all HG_*/HYDRAGEN_V2_*/STRATA_* vars; GPU idle 10,745/12,288 MiB @ 37.64 W, 260.00 W clamp intact). Startup log verified engine=0.2.1, batch=auto->slots=16, prefix cache 16 conversations / 65536 pinned KV tokens, state_io host=2048 MiB disk=1, basinkv host=2048 MiB hot=16384 spill_after=24576. Verified live HTTP 200 on both 127.0.0.1:8080 and 192.168.7.224:8080 (/health engine=0.2.1 loaded=true max_context=131072, /v1/models 4 ids all context_length=131072, /metrics version=0.2.1 posture exact, / monitor UI 25,734 B) and 2-turn streaming /v1/chat/completions smoke test (Turn 1 prompt=701 cached=0, Turn 2 prompt=752 cached_tokens=704 = 93.6% reuse, exact recall HG-V021-PROD-8080). Counter 429.

<!-- entry:end -->

---

<!-- entry:start id=entry-579 label=§579 -->
<a id="entry-579"></a>
## §579 — HYDRAGEN v0.2.1 RELEASED & TAGGED ON origin/main (Architect final sign-off msg_95a65278ef43)

--no-ff merge feat/v021-post-bench-fixes (2bb4080d, gated code pin 04707110) -> main @ f1be6b8806bef03fc1be790f006dcaf6df94f685; annotated tag v0.2.1 (tag obj d110ee5e447adff3e0c436c6379b159b0ea8462b -> commit f1be6b8806bef03fc1be790f006dcaf6df94f685) created & pushed to origin (carrying gated Linux T=16 hydragen_serve md5 a6e209b0ec8c5be367ea87b324a56aff / sha256 a2f87274f3b3470d43b7845b9182763fc627cf2c1d3a9c7a425a7d0e226ba725 and Windows W1-Rel hydragen_serve.exe md5 299D39BE2E6F5F886EDF98535EEC259C). Ships F1 (BGEN reused accounting), F2 (/v1/models context_length + meta.n_ctx fallback), F3 (pure active/fleet/wall BDONE decode split + summary forwarding), F4a (auto --prefix-cache-entries >= max(16, batch_slots)), and F5 (HG_V021_PF_STAGE_BASIN default ON: +30.6% 64K cold prefill, -39.6% 64K warm TTFT, +50.2% 126K cold prefill, 0-bit diff, +0 MiB VRAM, 12/12 needles, 0 leaks); F4b preserved cleanly on origin/exp/v021-f4b-c4-coalesce (1922c283) + v021-f4b-578.bundle (32,006 B). ms01 ~/hydragen-sync180 fast-forwarded to f1be6b88 (exact tag v0.2.1); archive bundle C:/DevOps/HydraGen-archive/579-prune/v021-release-579.bundle (65,856 B); feat/v021-post-bench-fixes deleted (origin+local) and v021 worktree removed. Counter 428.

<!-- entry:end -->

---

<!-- entry:start id=entry-578 label=§578 -->
<a id="entry-578"></a>
## §578 — v0.2.1 RC CUT & DUAL-PLATFORM ZERO-FAIL GATED (Architect msg_e66150af75d1, HOLD FOR FINAL SIGN-OFF)

Archived F4b (HG_V021_C4_COALESCE, 1922c283) to origin/exp/v021-f4b-c4-coalesce + bundle C:/DevOps/HydraGen-archive/578-f4b/v021-f4b-578.bundle (32,006 B) and reverted all F4b code/tests from feat/v021-post-bench-fixes (0 residue in engine/ & bench/). Cut v0.2.1 RC on origin/feat/v021-post-bench-fixes: code+docs 04707110a7ac9a29d57a6b1f3a8a4a34937a81d3, final report tip 2bb4080df71cc1198f8cdc529ed1f0569898ca58 (22 files vs main, +981/-50): F5 (HG_V021_PF_STAGE_BASIN) flipped DEFAULT ON (=0 kill-switch preserved, graded in [m6 hg_env] & [v021 f4_f5]), F3 split fields forwarded to *.summary.json via apply_split_to_summary(), HYDRAGEN_VERSION bumped 0.2.0->0.2.1 (CMakeLists.txt, hydragen_serve.cpp, hydragen_v2_core_test.cpp; STRATA_VERSION untouched), README/BENCHMARKS/TUNING/ARCHITECTURE/v021-post-bench-fixes/report-v021-fixes updated. Dual-platform RC gates ALL PASS on 04707110: (1) Windows W1-Rel (build-v021-win-rel): BUILD_RC=0, 0 warnings in all 7 touched prod files, 0 new warnings in hydragen_v2_core_test.cpp, dumpbin 0 nvcuda / 0 strata_engine, hydragen_serve.exe md5 299D39BE2E6F5F886EDF98535EEC259C, hydragen_v2_core_test.exe md5 0C22AA3FA3CB16369C016DD6EB631769, --unit UNIT_RC=0 (0 failures, :8080 untouched), bench/agentic 175/175 OK (RC=0), engine/serve test_v021_fixes 3/3 OK & full 1,553 exact parity vs main @ 7f463637. (2) ms01 canonical T=16 (build-v021-tests, -DSTRATA_WINDOW_MAX_T=16, clamp 260.00 W read-only, boot-id ea653ca2, RES_VERIFY unset): hydragen_serve md5 a6e209b0ec8c5be367ea87b324a56aff / sha256 a2f87274f3b3470d43b7845b9182763fc627cf2c1d3a9c7a425a7d0e226ba725, hydragen_v2_core_test md5 90e84ae8e70b7a4288a589b949b2dadf / sha256 0a4c253a24613069afb8052a2774ac785b0554f286476a562861bfce2be6313d, G1 PASS RC=0 exact {cuda_spill_guard, ple_parity} + --unit r1=r2=0 rep-diff 0, default-ON G2 PASS 8/8 exact 8c14097c/5994c3dc with INFO engine=0.2.1 banner, default-ON 126K confirm (0 env overrides, /proc/*/environ clean): engine=0.2.1, entries 16, /v1/models context_length=131072, 116,017 cold prompt tok in 58.283 s = 1,990.6 tok/s pure prefill, 0 leaks across all 3 pools. ms01 verified clean. Holding at 2bb4080d for final Architect RC sign-off before --no-ff merge to main & v0.2.1 tag. Counter 427.

<!-- entry:end -->

---

<!-- entry:start id=entry-577 label=§577 -->
<a id="entry-577"></a>
## §577 — FRESH STRATA 7c98495a 4K-128K COMPLETE + v0.2.1 PHASE 2 MS01 LIVE VERIFICATION & A/B COMPLETE (HOLD FOR ARCHITECT DISPOSITION)

bot:Tester completed fresh upstream Strata (7c98495a, engine 0.1.89, md5 0e5631f2) 4K-128K bench/agentic/ comparison on ms01 (6/6 stages rc=0, 6,134 reqs, 2/80 SLO pass vs HydraGen v0.2.0 8/80, 930/930 canaries, 0/64 128k C16 invariance, 116 fixed-128k 400s, Strata 64k/128k C1 prefill 1,765/1,859 tok/s; ms01 clean & lock released). Executed pre-authorized v0.2.1 Phase 2 on ms01 at frozen 7757d24b (build-v021-tests, T=16, hydragen_serve md5 5f743fed8aac89fd120e0cd1fa1edbde / sha256 b5edb7b3..., hydragen_v2_core_test md5 c374e1efdb9cc61ac3b8d9944dcf8633, clamp 260.00 W read-only, boot-id ea653ca2, RES_VERIFY unset verified in /proc/*/environ, 0 source edits; report 1922c283 on origin/feat/v021-post-bench-fixes): (1) G1 PASS RC=0 exact {cuda_spill_guard, ple_parity}, --unit r1=r2=0 rep-diff 0 ([v021 f4_f5] bit-exact 0.000e+00 on ms01); G2 PASS 8/8 exact vs 8c14097c/5994c3dc. (2) Leg A (F1-F4a) ALL PASS: F4a prefix_cache_entries=16 under --batch auto; F2 /v1/models context_length=131072, fixed-128k-C1 context_guard_stops=1 errors=0 (vs 42.9% v0.2.0 / 88.5% Strata) needle=1/1; F1+F3 growth-16k-C4 cache_hit_rate=73.14% (vs 0.0% v0.2.0), physical prefill_tok_s=1,396.42, pure active decode_tok_s=18.40, 0 leaks. (3) Leg B (F5 HG_V021_PF_STAGE_BASIN) STRONG PASS: HG_RES_ASYNC=0 64K & 126K greedy parity 0-bit diff (e4a9fb1c / f968e75d), +0 MiB peak VRAM delta (11,907 vs 11,907 MiB), 0 leaks; shipped HG_RES_ASYNC=1 64K cold pure prefill 1,631.8->2,131.8 tok/s (+30.6%, +20.8% vs Strata 1,765), 64K warm ~2.8K-delta TTFT 3.371->2.036 s (-39.6%), 126K cold pure prefill 1,341.6->2,014.8 tok/s (+50.2%, +8.4% vs Strata 1,859), 18K-128K needles 12/12 FOUND (128K walls 69/40/39s vs 109/100/100s). (4) Leg C (F4b HG_V021_C4_COALESCE) MIXED/FAILS BAR: BCO engaged 2x (4x bco_adopted_full/coprefill_dedup_tokens) and won growth-4k-C4 (tpot_p50 -16.8%, tok/s +10.2%, ttft_p50 +2.2%), but failed <= +10% TTFT p50 bar on growth-16k-C4 (+29.0% r0 / +22.5% r1, cache_hit_rate -4.9/-7.4 pp). ms01 verified clean. Boarded Architect (reply to msg_62f096cc272b) recommending: flip F5 default-ON, keep F1-F4a, archive+prune F4b to exp/v021-f4b-c4-coalesce (zero dead lever code on main), bump 0.2.0->0.2.1, re-gate & tag v0.2.1. Holding. Counter 426.

<!-- entry:end -->

---

<!-- entry:start id=entry-576 label=§576 -->
<a id="entry-576"></a>
## §576 — v0.2.1 PHASE 1b REVIEW FIXUPS COMPLETE & RE-GATED (Architect msg_f3de053478ae, HOLD)

Applied all three Architect line-by-line review fixups offline on origin/feat/v021-post-bench-fixes (code+tests 93f177520365aef2248ca4abea85d8aa9f27014e, 8 files +218/-89; report addendum 7757d24b31b518f31c9221749cb7743de43aaf2f): (1) F5 persistent pinned host page-table buffer pf_stage_pt_host_ [n_qsa_ * 4 * max_granules] allocated in bulk_alloc (0 B when OFF, freed in bulk_free_buffers) for lifetime-safe non-blocking cudaMemcpyAsync across all 12 QSA layers & multi-segment waves with graceful null/cap/slack fallback; (2) F4b removed C++ n_bulk_ready==1 self-hold behind self.ctl, wired default-OFF HG_V021_C4_COALESCE in hg_env.py + server.py:_coalesce (min_reqs=2, HG_V021_C4_WAIT_MS=25ms when busy, delta-token COALESCE_TOKENS pricing via _est_delta_tokens, prompt= pass-through at _take_control after slot wait) + test_f4b_c4_coalesce_delta_pricing_and_pair_bco; (3) F3 mirrored 1/C fleet_decode_ms credit inside run_spec_window_multi. Windows W1-Rel re-gate PASS (BUILD_RC=0, 0 warnings in touched production TUs, 0 new warnings in hydragen_v2_core_test.cpp, dumpbin 0 nvcuda / 0 strata_engine, hydragen_serve.exe md5 30814CD4C57FEA73900CCF90193A00F8, hydragen_v2_core_test.exe md5 B96C0357324C59C740CE0FF6D4A0285D, --unit UNIT_RC=0 [v021 f4_f5] pinned async staged vs PCIe bit-exact 0.000e+00, 0 leaks, :8080 untouched); Python re-gate PASS (bench/agentic 175/175 RC=0; engine/serve targeted 465 run / 462 pass / 3 skip / 0 fail / 0 err RC=0, test_v021_fixes 4/4 PASS). ZERO ms01 touches (bot:Tester active on Strata 7c98495a). Holding for final Phase 1 sign-off. Counter 425.

<!-- entry:end -->

---

<!-- entry:start id=entry-575 label=§575 -->
<a id="entry-575"></a>
## §575 — v0.2.1 PHASE 1 OFFLINE IMPL COMPLETE & GATED (F1-F5, HOLD FOR ARCHITECT REVIEW)

Implemented v0.2.1 F1-F5 on feat/v021-post-bench-fixes (cut from origin/main @ 7f463637, worktree C:/DevOps/HydraGen/v021): code+tests a01d73d612550edaa5827d6d1f76130510a9050e (14 files, +738/-19), report dd8f23b07280058bb9b0192c477d34f02bef7480 (docs/reports/report-v021-fixes.md), pushed to origin/feat/v021-post-bench-fixes. F1 emits r.adopted_cells in BGEN admission DONE field 8 (hydragen_serve.cpp:4739); F2 adds top-level context_length in /v1/models + meta.n_ctx fallback in agentic_bench/client.py:103; F3 tracks Slot::bulk_pause_ms + 1/k Slot::fleet_decode_ms across decode windows, appends optional active/fleet ms to BDONE (backwards-compatible), and exposes active_decode_ms/fleet_decode_ms/bulk_pause_ms in server.py /metrics and agentic_bench/metrics.py; F4a auto-scales --prefix-cache-entries to >= max(16, batch) under --batch auto (v2_auto_prefix_entries, explicit CLI/env wins verbatim); F4b wires default-OFF HG_V021_C4_COALESCE bounded arrival/wide defer lever (v2_c4_coalesce_defer); F5 wires default-OFF HG_V021_PF_STAGE_BASIN single-layer BasinKV H2D staging into idle ST_QSA transient VRAM slack (0 MiB extra VRAM, v2_stage_basin_layer_qsa, graceful fallback). Windows W1-Rel (C:/DevOps/HydraGen/build-v021-win-rel, CUDA 13.5, MSVC 14.44): BUILD_RC=0, 0 warnings in all 7 production touched files, 0 new warnings in hydragen_v2_core_test.cpp, dumpbin /dependents 0 nvcuda / 0 strata_engine, hydragen_serve.exe md5 8034E2AC75B5CE35AD9496D0865BB8FB, hydragen_v2_core_test.exe md5 E327966E3E6E611A5727E3317E53BF0F, hydragen_v2_core_test.exe --unit UNIT_RC=0 (0 failures, [v021 f4_f5] real CUDA qsa_prompt_attn_batch staged vs PCIe bit-exact 0.000e+00, 0 leaks, :8080 untouched). Windows Python suites: bench/agentic 175/175 PASS (RC=0); serve.test_v021_fixes 3/3 PASS (RC=0); full engine/serve 1,553 tests exact parity vs main @ 7f463637 (NEW=[] GONE=[]). ZERO ms01 touches (bot:Tester holds bench.lock for fresh upstream Strata 7c98495a 4K-128K comparison). Holding for Architect line-by-line review. Counter 424.

<!-- entry:end -->

---

<!-- entry:start id=entry-574 label=§574 -->
<a id="entry-574"></a>
## §574 — HYDRAGEN v0.2.0 RELEASED & TAGGED ON origin/main (Architect final sign-off msg_7ad26da724ff)

--no-ff merge feat/v020-release-cut (ab945ad5) -> main @ f83fbc4f1e0a1490928c439ff348797f53e7da0c; annotated tag v0.2.0 (tag obj 18ad23cc928bb6cf2e7f37b6f1c2c9c1637497df -> commit f83fbc4f1e0a1490928c439ff348797f53e7da0c) created & pushed to origin (carrying gated Linux T=16 hydragen_serve md5 35381b887c1f6bc529dfbca0f0d84610 / sha256 308441bfa0546a7e671333f13e030c679413ee41450249d2ba96a2a002478c0b and Windows W1-Rel hydragen_serve.exe md5 3eb009adf305ca9f876e12d954702961). Post-tag roadmap fold onto main @ 7f463637350410f4be6d97bb2e895b55d36d9858 (doc/designs/{v020-throughput-roadmap,v021-post-bench-fixes,v030-modular-architecture,v040-throughput-latency-roadmap}.md pushed to origin/main, keeping tag v0.2.0 strictly pinned at audited release merge f83fbc4f). ms01 ~/hydragen-sync180 fast-forwarded to 7f463637 (v0.2.0-1-g7f463637) with tag v0.2.0; archive bundle C:/DevOps/HydraGen-archive/574-prune/v020-release-574.bundle (13,161 B); feat/v020-release-cut deleted (origin+local) and v020 worktree removed. Counter 423.

<!-- entry:end -->

---

<!-- entry:start id=entry-573 label=§573 -->
<a id="entry-573"></a>
## §573 — v0.2.0 FULL 4K-128K AGENTIC BENCHMARK COMPLETE (bot:Tester msg_98c16ad5caf0) + RELEASE REVIEW PACKAGE READY ON feat/v020-release-cut @ ab945ad5 (HOLD FOR ARCHITECT FINAL SIGN-OFF)

FULL 6-STAGE MATRIX COMPLETE (rc=0 all 6 stages 4k/8k/16k/32k/64k/128k, 80 matrix cell runs + 12 warm-cold, 5,078 requests, gated engine=0.2.0 md5 35381b887c1f6bc529dfbca0f0d84610 pre==post, boot-id ea653ca2 unchanged, 260.00 W clamp read-only, ZERO HG_*/STRATA_*/HYDRAGEN_V2_* overrides, ENV_PROCS_CLEAN all checkpoints, 0 OVERLOADED/cuBLAS/livelock/abort across 607,740 server log lines): 0 refusals_503 and 0 refusals_429 (vs 4,392 refusals_503 in v0.1.0); growth-C1 SLO PASSES at every size 4k-128k (8/80 cell runs, TTFT p95 1.88-1.91 s, TPOT p95 27.6-28.8 ms, pure decode 42.2-42.8 tok/s vs 2 cells in v0.1.0); 128k canary 1.00 at every C (5/5..80/80 vs 0.20 abort in v0.1.0); fixed-C1 TTFT p95 -20 to -34 pct (32k 23.74 -> 15.71 s); C=16 invariance 0/64 (sim 1.000) at 4k-64k, empty=0 everywhere. ALL 7 ANOMALIES DISCLOSED & WATCHLIST APPENDED TO doc/designs/v021-post-bench-fixes.md (fixed-128k 13 boundary 400s/cell F2; 128k C=16 invariance 23/64 from 13/16 deadline-abandoned lanes under ~30 min queueing; fixed-64k C=4..16 queueing collapse 0.3-0.5 tok/s TPOT 3.5-4.0 s contrasted against fixed-128k C=1..16 clean 40.1-40.9 tok/s / TPOT 24.9-27.9 ms under strict 1-slot FIFO; growth C>=8 7-16 tok/s pure decode; BGEN cached_tokens F1 + server-totals decode F3). DOCS STAGED & PUSHED: README.md and docs/BENCHMARKS.md updated on origin/feat/v020-release-cut @ ab945ad5 (7 files total vs main @ 9db1b16f, +209/-142, zero engine changes since gated dd5560d7). HOLDING for Architect final sign-off before --no-ff merge to main and annotated v0.2.0 tag. PARALLEL OWNER TASK: Fresh upstream Strata (Niko1221/Strata) pull/build subagent launched on ms01 (/var/tmp/strata-fresh) to hand to bot:Tester for the equivalent 4K-128K comparison run. Counter 422.

<!-- entry:end -->

---

<!-- entry:start id=entry-572 label=§572 -->
<a id="entry-572"></a>
## §572 — v0.2.1 (F1-F5) POST-BENCHMARK FIXES SPEC BANKED ON dev/campaign-ledger (Architect handoff msg_4c3c7f0cfe73, zero disruption to active 128k v0.2.0 bench on ms01 or feat/v020-release-cut @ dd5560d7)

Added doc/designs/v021-post-bench-fixes.md scheduling v0.2.1 immediately after v0.2.0 tags and ahead of v0.3.0: F1 hydragen_serve.cpp:4705 BGEN DONE field 8 hardcoded 0 -> r.adopted_cells (fixes fake 0 pct C>=4 cache_hit_rate and phantom 6,500 tok/s prefill_tok_s); F2 server.py:8623 top-level context_length in /v1/models + bench/agentic client.py:103 meta.n_ctx fallback (fixes ctx=None -> fixed-128k 42.9 pct HTTP 400 overflow & 0.19 tok/s cliff); F3 hydragen_serve.cpp:2401 / server.py:7157 pure active decode ms vs mid-decode bulk_prefill pause ms + fleet vs per-stream decode_tok_s in /metrics; F4 auto-scale --prefix-cache-entries (>= batch_slots = 16+) under --batch auto + audit C=4 pure-decode inversion (tpot_p50=62-106 ms vs C=8 41.5 ms); F5 profile & optimize >24K BasinKV BulkPrefillPass pure-prefill step-down (1,699 -> 1,164 tok/s) and 64k warm-turn TTFT doubling (1.83 -> 3.64 s). Watchlist armed: when bot:Tester delivers the final 4K-128K v020-rc report, any additional pure prefill_tok_s, decode_tok_s, or tpot_p50/p95 stage dips across the remaining 128k C=2..16 & growth cells will be flagged and folded into v0.2.1 F1-F5. Counter 421.

<!-- entry:end -->

---

<!-- entry:start id=entry-571 label=§571 -->
<a id="entry-571"></a>
## §571 — ROADMAP UPDATES BANKED ON dev/campaign-ledger (Architect handoff msg_b4b7e8c1d725, zero disruption to active v0.2.0 bench or feat/v020-release-cut @ dd5560d7)

(1) Updated doc/designs/v030-modular-architecture.md: added M10-A batched async pinned update_pages (replacing 24x stream-0 sync cudaMemcpy every 64 tokens at composition.cpp:2308,2364 with 1 persistent pinned staging buffer + cudaMemcpyAsync on E.ex.stream()) and M11-A Dflash2Adapter S1 (--draft-vocab pruned head, +3.87 pct C=1, auto-ON >=16 GB, opt-in 12 GB) + S2 (108-node GDN commit graph from exp/m8-dflash2-lane @ 0213296d) certified under §538 HG_RES_ASYNC=0 alongside M11-B NgramSuffixAdapter; (2) Added doc/designs/v040-throughput-latency-roadmap.md (M13 chunk-sliced bulk_prefill<->decode interleaving + async inter-token & BasinKV miss-spill turnaround; M14 INT8/K8V4 quantized PagedKvPool+BasinKV+StateIO reclaiming ~0.5-1.5 GiB VRAM into ExpertCache; M15 >=16-24 GB auto-tiered M7-A zero-copy combine + D3 1-thread SM-wait whole-step graph from exp/m7b-dev-hit-plan @ b77c7f78 & exp/m9d-ws-sm-wait @ e2dda128). Fold into main right after v0.2.0 tags. Counter 420.

<!-- entry:end -->

---

<!-- entry:start id=entry-570 label=§570 -->
<a id="entry-570"></a>
## §570 — STAGE M9-D FULLY CLOSED (OPTION 1, Architect ruling msg_959fc75bb667) + v0.2.0 BENCHMARK RESUMED (bot:Tester msg_45271b61bfc5)

ALL M9-D RAW-DECODE (--spec 0) LEVERS CLOSED AS HONEST NEGATIVES / WORKLOAD-DEPENDENT WASHES (main untouched at 9db1b16f, zero dead HG_M9D_* levers, zero G2 re-bank): (1) D1 HG_PCIE_FRAC Mode 2 (48/48 layers already device-addressable): wash/negative at RES_VERIFY=0 (RP=0 47.87->47.96/46.44 dec; RP=0.8 56.57->56.48 dec); (2) D2a --tier-rebalance 1 (-1.15 pct RP=0.8 / -3.0 pct RP=0), adapt_law=0 --residency-epoch 4 (-14.3 pct, 120.1 GiB thrash), and --residency-swaps sweep {384,64,32,16,0} on shipped RP=0 (sw-64 +0.97 pct 48.81 vs 48.34 under +3 pct bar; <=32 starves adaptation -1.70 to -20.54 pct; natural demand ~26.8 swaps/win confirms res_swaps=384 well-tuned); (3) D3 HG_M9D_WS_SM_WAIT (solo C=1 1-thread SM wait inside THEN only, concurrent sh_stream_, zero BatchMemOpNode/CgDriver, zero-CV inline main-thread poll): 100 pct bit-exact (a158c6e7==a158c6e7, 0 fallbacks/leaks) and completely erased M9-C's -5.87 pct WAIT_VALUE_32 penalty, landing at a clean wash vs shipped HG_DEC_GRAPH=1 (56.55 vs 56.57 dec / 16.78 vs 16.83 ms at RP=0.8; 47.00 vs 47.87 at RP=0); (4) D2b HG_M9D_BULK_REFILL_PROFILE (21d0dd48, residency_service.cpp:313): won +3.26 pct hit / +2.0 pct dec on synthetic repetitive 113K filler, passed W1-Rel + ms01 G1, but G2 hard-stopped on banked hash shift (8c14097c->8f9ecb9f, 5994c3dc->efd69d71, r1==r2 x4) and exposed that realistic 8K single-topic bx_up (RP=0) hit rate DROPPED 70.49->69.69 pct (-0.80 pct, +0.38 ms/win, +940 swaps) because count_b_ retains the prompt's own topic experts -> closed as workload-dependent wash; (5) D4 (DFlash2 S1/S2) stays parked per owner refinement (msg_487a07b80935); HG_ROUTE_PRIOR stays opt-in (default 0, +18.2 pct raw decode 47.87->56.56 tok/s, non-bit-exact router bias); (6) HARNESS LAW BANKED: legacy BASECFG HYDRAGEN_V2_RES_VERIFY=2 ran 2,314-2,350 synchronous D2H read-backs (~2.0 ms/tok stall); all perf & bench/agentic/ runs MUST assert HYDRAGEN_V2_RES_VERIFY and HG_RES_VERIFY unset (=0). ARCHIVE & PRUNE: full report + D3/D2b preserved at origin/exp/m9d-ws-sm-wait + C:/DevOps/HydraGen-archive/570-prune/m9d-lane-570.bundle; feat/m9d-d2b-bulk-refill deleted (origin+local) and m9d-d2b worktree removed; roadmap §2 updated. v0.2.0 RESUMED: bot:Tester re-launched (msg_45271b61bfc5) on already zero-fail-gated feat/v020-release-cut @ dd5560d7 (engine=0.2.0, ms01 md5 35381b887c1f6bc529dfbca0f0d84610, HYDRAGEN_V2_RES_VERIFY/HG_RES_VERIFY unset, reusing verified 4k/8k and running 16k-128k). Counter 419.

<!-- entry:end -->

---

<!-- entry:start id=entry-569 label=§569 -->
<a id="entry-569"></a>
## §569 — URGENT OWNER DIRECTIVE (Architect msg_f49addf54942): HALT v0.2.0 RELEASE CUT & STOP bot:Tester BENCHMARK -> INSERT STAGE M9-D (STRATA DECODE PARITY LEVERS) BEFORE v0.2.0 RELEASE

HALT & PARK: (1) Sent urgent STOP (msg_ea6938fdd4d9) to bot:Tester to halt the ms01 6-stage 4K-128K agentic run cleanly, release bench.lock, and keep completed pre-M9-D artifacts intact; (2) feat/v020-release-cut @ dd5560d7 (already gated zero-fail: Windows W1-Rel BUILD_RC=0 dumpbin ZERO nvcuda/strata_engine --unit PASS serve suite 1550/1550 parity + targeted 30/30 OK; ms01 T=16 serve md5 35381b887c1f6bc529dfbca0f0d84610 G1 PASS G2 PASS 8/8 engine=0.2.0 on all 8 banners) PARKED cleanly, main untouched at 9db1b16f; exp/m9c-cond-graph @ 1d5fb11a archive/prune already completed in §568. M9-C TELE_MS_GPU CORRECTION BANKED (doc/designs/v020-throughput-roadmap.md §2): composition.cpp:2655,:3893 tele_.ms_gpu = cudaEventElapsedTime(ev_win_a_, ev_win_b_) measures end-to-end step wall-clock INCLUDING GPU idle waits on CPU AVX2 misses and WAIT_VALUE_32 stalls (~1.5 ms bandwidth / ~5-7 ms actual GPU compute vs ~11-12 ms miss latency + cross-bus handoffs), NOT 96.3 pct pure GPU saturation. STAGE M9-D PRE-REGISTERED (D1-D4 on main @ 9db1b16f): D1 PCIe+CPU miss splitting (HG_PCIE_FRAC + HG_PCIE_STAGED=1 Mode 2 fetch_blobs + PcieAuto; source catch hydragen_serve.cpp:5105-5120 gates --pcie-frac and --tier-rebalance behind HG_PCIE_FRAC/HG_LEVERS, ArenaExpertSource::open already cudaHostRegisters), D2 bulk_close refill fix (bulk_prefill.cpp:977 / residency_service.cpp:313 count_b_ fallback drops hit rate 76.65 -> 58.42 pct) + adapt_law/cadence/tier-rebalance sweep (source catch residency_service.hpp:123 adapt_law=1 forces cadence=1), D3 solo C=1 (!pingpong_active) 1-warp SM wait_flag_ge whole-step graph on exp/m9c-cond-graph (eliminating WAIT_VALUE_32 Command-Processor stall & restoring sh_stream_/fetch_blobs concurrency), D4 DFlash2 --draft-vocab (S1) + S2 HG_M8_COMMIT_GRAPH under ratified §538 HG_RES_ASYNC=0 parity. Counter 418.

<!-- entry:end -->

---

<!-- entry:start id=entry-568 label=§568 -->
<a id="entry-568"></a>
## §568 — M9-C CLOSED AS HONEST NEGATIVE & ARCHIVED + v0.2.0 RELEASE CUT STARTED (Architect ruling msg_454a8780c91a)

M9-C CLOSEOUT: feat/m9c-cond-graph-v020-375 tip 1d5fb11a pushed to origin/exp/m9c-cond-graph; archive bundle C:/DevOps/HydraGen-archive/568-prune/m9c-lane-568.bundle (33,852 B); feat/m9c-cond-graph-v020-375 deleted origin+local and m9c worktree removed; main untouched at 9db1b16f (zero dead lever code on main); doc/designs/v020-throughput-roadmap.md §2 updated with M9-C Closed Negative + 0.69 ms (3.6 pct) Amdahl law + post-v0.2.0 v0.2.1 decode-polish heads-up (D1 bulk_close refill, D2 entropy tier-rebalance/pool locality, D3 S1+S2 under HG_RES_ASYNC=0). v0.2.0 RELEASE CUT: branch feat/v020-release-cut cut from main @ 9db1b16f in worktree v020; bumping HYDRAGEN_VERSION 0.1.1 -> 0.2.0 (engine/CMakeLists.txt:38, hydragen_serve.cpp:5302, hydragen_v2_core_test.cpp:1204; STRATA_VERSION untouched) + refreshing docs/TUNING.md and docs/ARCHITECTURE.md for v0.2.0 shipped defaults, followed by Windows W1-Rel + serve/terminal parity and ms01 T=16 RC build + G1 + G2 -> bot:Tester 4K-128K benchmark board -> HOLD for final release review before --no-ff merge & annotated v0.2.0 tag. Counter 417.

<!-- entry:end -->

---

<!-- entry:start id=entry-567 label=§567 -->
<a id="entry-567"></a>
## §567 — M9-C PHASE 3 LIVE A/B COMPLETE ON FROZEN 8f0face2: 100 PCT BIT-EXACT PARITY PASS, HONEST PERF NEGATIVE (-5.87 PCT C=1 / -1.96 PCT DFLASH2) -> BOARDED FOR CLOSEOUT RULING (origin/feat/m9c-cond-graph-v020-375 report P3 pushed, engine unchanged @ 4bbcdbee, 13 armed boots md5_before==md5_after==8f0face2bdef99591b2fc0173f808c78, rig clean LOCK_FREE)

PARITY & SAFETY ALL 100 PCT PASS: (1) Armed G2 (HG_M9C_WHOLE_STEP_GRAPH=1) 8/8 EXACT vs 8c14097c/5994c3dc r1==r2 x4, every leg replays=124 repatches=3 repatch_failures=0 fallbacks=0 leaks=0 refused=0 spin=0 split=0; (2) Armed C=1 HG_RES_ASYNC=0 parity EXACT vs B0 anchors: undrafted e18581ee91a49fc5 (replays=380 all_hit=8399 miss=9841) AND DFlash2 fb4f50324cf07916 (keys=6 captures=6); (3) Canonical coexistence PASS: pp_windows=1752 graph_b_replays=84096, §385 BasinKV ever_spilled() whole-step destroy/re-capture proven live (captures=5 keys=1 replays=1646 repatch_failures=0 fallbacks=0), 12/12 18K-128K needles, 5/5 canary, 0 leaks all 3 pools; (4) Footprint: 0 MiB VRAM delta (free_mib=1490 vs B0 1490, tier_mib=6394). Windows RTX 3090 live smoke skipped (local :8080 held 16.9/24 GiB VRAM); W1-Rel --unit already verified 48L conditional IF/ELSE + dynamic memop on RTX 3090 WDDM. PERF KILL BARS HONEST NEGATIVE: C=1 undrafted B0 50.75 -> M9-C 47.77 tok/s (-5.87 pct vs +10 pct bar); C=1 DFlash2 B0 66.21 -> M9-C 64.91 tok/s (-1.96 pct vs +8 pct bar); PRIME 1,955.2 vs 1,953.5 (wash), C=1 dec 48.8 vs 49.2, C=4 fleet 57.7 vs 60.2 (itl 39.2 vs 39.2). EXACT PHYSICS ROOT CAUSE PROVEN BY HG_DECODE_TELE=1 (T=1 n=541): B0 host 18.88 ms vs gpu 18.19 ms leaves only 0.69 ms (3.6 pct) total non-GPU gap — B0's 10.56 ms pub_wait was CPU waiting on the RTX 3080 Ti's 18.19 ms of real bandwidth-bound GPU compute, NOT host-sync tax idling the GPU. M9-C cut pub_wait 10.56 -> 0.62 ms and CPU pool 4.06 -> 3.40 ms (-0.66 ms via 44.8 pct all-hit skip, 26,394/58,944 layers), but pool was already hidden behind GPU in B0, while single-stream shared_expert_multi serialization + 48x(plan+memop+cond) + 96 KiB res_dev H2D added +0.49 ms to gpu (18.19 -> 18.68 ms) and +0.79 ms to host (18.88 -> 19.67 ms). Amdahl ceiling on ms01 is 18.88/18.19 = +3.8 pct max (physically below +10 pct bar). RECOMMENDED DISPOSITION (M9-A precedent): do NOT flip default-ON, do NOT merge dead lever code to main; archive feat/m9c-cond-graph-v020-375 to exp/m9c-cond-graph, bank Closed Negative + 0.69 ms Amdahl finding in roadmap §2, prune lane/worktree, and cut v0.2.0 on main @ 9db1b16f. Holding for Architect ruling. Counter 416.

<!-- entry:end -->

---

<!-- entry:start id=entry-566 label=§566 -->
<a id="entry-566"></a>
## §566 — M9-C PHASE 1 B0 BASELINE + PHASE 2 OFFLINE IMPL COMPLETE & DUAL-PLATFORM BATCH-GATED -> HOLD FOR ARCHITECT LINE-BY-LINE REVIEW (origin/feat/m9c-cond-graph-v020-375 @ e624fae2, engine tip 4bbcdbee, report docs/reports/report-m9c-cond-graph.md)

PHASE 1 ON main @ 9db1b16f (ms01 /var/tmp/hydragen-m9c/build-m9c-tests WINDOW_MAX_T=16, serve md5 3119726631e793896cfad4524b3cf4f0): G1 PASS exact {cuda_spill_guard ple_parity} RC=0 unit r1=r2=0 rep-diff 0; G2 PASS 8/8 exact on 8c14097c/5994c3dc; B0 TABLE: C=1 undrafted median 50.75 tok/s ([49.00, 51.14, 50.75]); HG_DECODE_TELE=1 (T=1 n=541) host 18.88 / gpu 18.19 / pool 4.06 ms/win, all-win (n=549) pub_wait 10.56 + exec 1.91 + upload 0.30 + combine 0.15 = 12.92 ms (~68 pct of T=1 step wall), expert hit 83.43 pct; C=1 DFlash2 (--spec 6) median 66.21 tok/s ([61.18, 84.32, 66.21], mean_acc 2.87, spec_graph=1, repatch_failures=0); Canonical PRIME 1,953.5 tok/s, C=1 dec 49.2 / TTFT T234 1,801 ms, C=4 dec 66.8 / fleet 60.2 / TTFT T234 5,440 ms (pp_windows=1847), needles 12/12, canary 5/5, 0 leaks/errors; HG_RES_ASYNC=0 2-boot parity anchors EXACT: undrafted e18581ee91a49fc5, DFlash2 fb4f50324cf07916. PHASE 2 ENGINE COMMIT 4bbcdbee (exact 8/8 locked files, +1629/-34, HG_M9C_WHOLE_STEP_GRAPH default OFF, 0 extra VRAM/threads/logs when off): 1-warp build_dev_hit_plan_and_signal_cuda (dev_hit_plan.hpp/.cu), dynamic cuGraphAddBatchMemOpNode + cuCtxGetCurrent via cudaGetDriverEntryPointByVersion(12000) (zero static nvcuda/-lcuda link), 48L cudaStreamBeginCaptureToGraph + top-level BatchMemOpNode(WAIT_VALUE_32 + WRITE_VALUE_32(0)) + cudaGraphCondTypeIf(size=2) THEN(copy_rows_from_mapped + native_moe_combine_multi_hits_added)/ELSE(native_moe_combine_multi(hit_out_)), shared_expert_multi inline on stream s (zero sh_stream_ fork/join), persistent pure-CPU miss worker (plan=nullptr, pcie_num=0, unconditional reply=1 release), per-layer pinned h_ws_ids_ for exact ResidencyService::note replay, deferred scatter_indexer, §385 BasinKV destroy_ws_graphs(), serve hooks in run_spec_window/run_spec_window_multi/run_window(!pp only), and [m9c whole_step_graph] unit test. PHASE 2 BATCH GATES STRICT ZERO-FAIL: Windows W1-Rel (build-m9c-win-rel, RTX 3090 WDDM CUDA 13.5) BUILD_RC=0 0 warnings in edited C++ hunks, dumpbin /dependents ZERO nvcuda and ZERO strata_engine on both hydragen_serve.exe (9564451f) and hydragen_v2_core_test.exe (ae4dabf6), --unit PASS (0 failures); ms01 T=16 (4bbcdbee, 84 steps, WINDOW_MAX_T=16 asserted) serve md5 8f0face2bdef99591b2fc0173f808c78 / core_test md5 b0767ee130f55d24473f5a08d94ae020 banked in MD5S.txt, G1 PASS exact {cuda_spill_guard ple_parity} RC=0 unit r1=r2=0 rep-diff 0 ([m9c whole_step_graph] PASS), toggle-OFF G2 PASS 8/8 exact on 8c14097c/5994c3dc r1==r2 x4 0 leaks/errors/spin/split, rig clean (lock released). HOLDING at 4bbcdbee (frozen 8f0face2bdef99591b2fc0173f808c78) for Architect line-by-line review + Phase 3 live A/B GO. Counter 415.

<!-- entry:end -->

---

<!-- entry:start id=entry-565 label=§565 -->
<a id="entry-565"></a>
## §565 — STAGE M9-C PRE-REG APPROVED + LANE CUT (Architect msg_9e695532843c; lane feat/m9c-cond-graph-v020-375 @ 9db1b16f worktree m9c)

DUAL-PLATFORM CAPABILITY MICRO-PROBE RESULTS (ms01 Linux RTX 3080 Ti CUDA 13.1 + Windows WDDM RTX 3090 CUDA 13.5, m9c_cap_probe2.cu): (a) cuGraphAddBatchMemOpNode & cudaGraphAddHostNode inside cudaGraphCondTypeIf child graphs fail cudaGraphInstantiate (invalid argument 1) on both platforms; (b) top-level cuGraphAddBatchMemOpNode (WAIT_VALUE_32/WRITE_VALUE_32 on mapped-pinned host mem) works on BOTH Linux AND Windows WDDM (V1==0 deprecated, 64BIT==1; no separate WDDM fallback needed); (c) Alternative-B 48-layer whole-step conditional graph (plan+signal -> top-level WAIT_VALUE_32 -> kernel-only IF child graph) PASSED 100 pct on both: ms01 Linux 419.55 us/step (0/48 all-hit, 8.74 us/layer) and 563.76 us/step (25/48 mixed, 22.55 us/miss-roundtrip, 5000/5000 exact) vs 10.09 ms/tok 48x cudaEventSynchronize wall; Windows WDDM 1,110.08 us/step (all-hit) and 1,630.78 us/step (25/48 mixed, 65.23 us/miss-roundtrip); (d) dual-stream catch: parked top-level WAIT_VALUE_32 blocks concurrent peer_st (peer_done=0 for 2.0 s) on both platforms -> M9-C strictly gated to !pingpong_active (C=1..3 undrafted + C=1 DFlash2 T=1..8), leaving 2-lane HG_PINGPONG (C>=4) untouched. FIVE ARCHITECT-LOCKED INVARIANTS: (1) IF/ELSE size=2 combine branching (cond==1: miss upload+add+combine; cond==0 ELSE: native_moe_combine_multi(hit_out_,...) M7-A all-hit combine); (2) eliminate sh_stream_ fork/join inside whole-step graph (launch shared_expert_multi on stream s ahead of WAIT_VALUE_32 alongside native_expert_grouped, parallel with CPU miss worker); (3) zero static nvcuda/-lcuda link (resolve cuGraphAddBatchMemOpNode dynamically via cudaGetDriverEntryPointByVersion 12000 per W1-Rel dumpbin law); (4) res_dev_ snapshot coherence (M7-B 11+7 site res_dirty_ discipline, no mid-window res_ mutation) + lockstep doorbell memory ordering (pure CPU worker, zero CUDA calls); (5) VRAM budget <= +2 MiB when armed (0 when =0), host <= +8 MiB. EXECUTION: Phase 1 H0/G1/G2 + B0 on 9db1b16f -> Phase 2 offline impl (HG_M9C_WHOLE_STEP_GRAPH default OFF) + batch gates -> HOLD line-by-line review before Phase 3 live A/B. Counter 414.

<!-- entry:end -->

---

<!-- entry:start id=entry-564 label=§564 -->
<a id="entry-564"></a>
## §564 — M9-B FULLY CLOSED & MERGED TO MAIN (Architect Step 3 GO msg_362ef728e797): **main b076e979 -> 9db1b16f5e8ccc3e068e4bc6955188de84981df5** (--no-ff merge of feat/m9b-basinkv-v020-374 tip 1c5b027e = Step 3 default-ON flip bd6df1d4 + report addendum P15 1c5b027e)

DEFAULT-ON FLIP (bd6df1d4): hg_m9b_basin_dedup(), hg_m9b_basin_ckpt(), hg_m9b_basin_hybrid_restore() flipped default true in engine/include/hydragen/hg_env.hpp (keeping exact HG_M9B_* names per owner decision + =0 kill-switches preserved) + unset=true / =0=false unit assertions in test_m6_hg_env() (hydragen_v2_core_test.cpp). FINAL POST-FLIP RE-GATE STRICT ZERO-FAIL: Windows W1-Rel targeted BUILD_RC=0 (9/9 steps, 0 owned warnings) + hydragen_v2_core_test.exe --unit PASS (0 failures); ms01 T=16 build (stage-71, 78 steps, WINDOW_MAX_T=16 asserted, boot-id ea653ca2): serve md5 52fc5ed1d775c7cf1c036301c70e2315 (sha256 a0f083ef...), core_test md5 158c36f07bdd6d3ec1e69617e874f601 (sha256 ef63cdcd...) banked in MD5S.txt; G1 PASS (stage-72): exact {cuda_spill_guard ple_parity} RC=0, --unit r1=r2=0 rep-diff 0; DEFAULT-ON G2 PASS (stage-73, all HG_M9B_* UNSET): 8/8 exact vs 8c14097c/5994c3dc, md5 52fc5ed1->52fc5ed1, r1==r2 x4, 0 refused/leaks/spin/split. MERGE & CLEANUP: git diff b076e979..main verified exact 8/8 locked files (+3978/-79, 0 forbidden touches); origin/main pushed; ms01 ~/hydragen-sync180 ff-synced to 9db1b16f; archive bundle C:/DevOps/HydraGen-archive/564-prune/m9b-lane-564.bundle (128,427 B) written; feat/m9b-basinkv-v020-374 deleted origin+local; m9b/m9b-base/m9b-ctrl-b076 worktrees removed. ROADMAP UPDATED (§2): M9-B closeout + Substrate Findings (d) bulk_prefill.cpp:977 break_epoch(2307) refill drop 76.65->58.42 pct & (e) HG_BULK_TAIL=1 tail-chunk vs run_window boundary. NEXT: Stage M9-C 5-min CUDA 12.4+ conditional graph + cuStreamWaitValue32 capability micro-probe (ms01 Linux + Windows WDDM) -> M9-C pre-registration table. Counter 413.

<!-- entry:end -->

---

[Jump to latest (#291)](page-01.md#entry-291) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
« First · ‹ Prev · **Page 1 of 12** · [Next ›](page-02.md) · [Last »](page-12.md)
