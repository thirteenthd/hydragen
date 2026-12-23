# HydraGen Change Log — Newest First (Page 6 of 12)

> Entries on this page: **25** (`§461 → §437`)

[Jump to latest (#290)](page-01.md#entry-290) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-05.md) · **Page 6 of 12** · [Next ›](page-07.md) · [Last »](page-12.md)

---

<!-- entry:start id=entry-461 label=§461 -->
<a id="entry-461"></a>
## §461 — OWNER GO (Item 1 event e600)

Stage M6 Phase B (§357-B, v0.1.0 RELEASE CUT) LAUNCHED on REBUILT ms01 against frozen feat/m6-v010-release-357 @ fe0012dc. ms01 PRE-FLIGHT (Architect read-only 2026-12-17 16:45Z): IP 192.168.7.224 (DHCP moved from .181 - always resolve via DNS), boot id PIN 046119cf-12b5-4912-9f93-91eb5e55cd34 (up 16:44:32Z, SecureBoot disabled), RTX 3080 Ti 12,288 MiB idle 35C, driver 595.112.07 pkg==/proc, gpu-management.service ACTIVE (260.00 W, [210,1650] MHz lock, +0 V/F, balance_power EPP 24 CPUs), 59 GiB RAM, ~/hydragen-sync180 intact at af06395f, / 90 pct full (11G free) from closed-stage /var/tmp trees, stale Dec-16 ~/g9/bench.lock

AUTHORIZED PRE-FLIGHT HOUSEKEEPING (e600): (1) clear stale bench.lock with disclosure; (2) prune superseded closed-stage /var/tmp build dirs (bp76, hydragen-m3b*, hydragen-m3c*, hydragen-m4d1*, hydragen-m5a*, hydragen-m2a, hydragen-m2b, hydragen-t1; PRESERVE /var/tmp/opt* + log archives unless more space needed) to >= 25 GiB free before building; (3) fresh exclusive paths /var/tmp/hydragen-m6b, /var/tmp/m6b-logs, /var/tmp/opt357b, slugs g357b-*, boot-id breaker pinned 046119cf.
CONTRACT: branch feat/m6-v010-release-357 @ fe0012dc (worktree m6 clean); m7 (4e00dafc) + m10 (8f9269c4) untouched. BANK-THEN-ARM: build Linux Release on ms01 from fe0012dc (clean comparator from af06395f if needed), stage harness, bank binary+harness MD5s, HOLD for Coordination ARM GO before GPU gates. R1 quiesce before EVERY launch, ~/g9/bench.lock, clamp untouched 260W/210-1650, boot-id breaker 046119cf, DONE sentinel on PASS AND FAIL, any-FAIL hard stop + archive before retry. STANDING POWER LAW: one hard power-off under load = IMMEDIATE STOP (no WOL/relaunch loops) + board Architect. Local worker on local hermes (never bazzite/opencode2).
LOCKED §438 GATES (STRICT ZERO-FAIL ACROSS ALL THREE): M6-B1 tools/gate1_run.sh --full-slow-kernel PASS (all registered ctests incl 16 slow_kernel per 2026-12-14 release-cut law; exact failing set {ple_parity, cuda_spill_guard}; [m6 hg_env] + [m6win3 tier_keep+pool_affinity] + [m6win4 pool_threads] PASS on Linux; 0 orphans). M6-B2 HARD MERGE GATE: (a) Explicit-OFF arm HG_PINGPONG=0 HG_COALESCE_PREFILL=0 HG_STATE_IO=0 HG_BASINKV=0 --batch 4 reproduces banked af06395f stdout hashes 8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d (pinned) + 5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae (unset) BYTE-IDENTICALLY with posture keys pingpong=0 state_io=0 basinkv=0 host_experts=arena coalesce_prefill=0 batch_auto=0; (b) Legacy-fallback arm HYDRAGEN_V2_PINGPONG=0 STRATA_COALESCE_PREFILL=0 HYDRAGEN_V2_STATE_IO=0 HYDRAGEN_V2_BASINKV=0 --batch 4 with ZERO HG_* set reproduces BOTH hashes BYTE-IDENTICALLY AND emits exactly ONE deprecation warning per legacy var on stderr. (§447 ruling: additive 'hydragen v2 pool:' startup stderr line outside stdout hash stream, stays as-is.) M6-B3 Combined All-ON default v0.1.0 release board (ZERO manual feature env vars): opt298 PRIME >= 1900, C4 fleet >= 74.0, C4 wall <= 111.0 s, C4 dec >= 78.0, canary 5/5, cross_leaks 0, fills [1.0,1.0], zero refusals/leaks/MISMATCH/spin/eager; multi-turn churn 6/6 canary + ck_save_ms <= 8.0 + 0 checksum fails; 18K-128K BasinKV needle 12/12 FOUND at full 6,394 MiB tier + peak_vram_kv_mib <= 450; --batch auto flood 0 OOM + structured 503/429; live /health engine=0.1.0 + /metrics hydragen JSON block + batch_auto=1 + Prometheus export check.
MERGE & TAG PRE-AUTHORIZATION (STRICT ZERO-FAIL ONLY, zero code delta over fe0012dc, report/docs commit only): (1) commit docs/reports/report-m6-release.md on feat/m6-v010-release-357; (2) merge --no-ff into hydragen-v2 + push; (3) annotated tag v0.1.0 on merge commit + push; (4) ff-sync ms01 ~/hydragen-sync180 to hydragen-v2; (5) prune feat/m6-v010-release-357 local+origin, bank ledger closure, release worker, report closure to Architect. Merge/tag executed by COORDINATION per role boundary after verifying zero code delta. ANY gate failure / code fix needed / power event: HARD STOP, archive verbatim, NO merge/tag, board Architect immediately. Counter 311.

<!-- entry:end -->

---

<!-- entry:start id=entry-460 label=§460 -->
<a id="entry-460"></a>
## §460 — M10-A-Scaffold (§364, 8f9269c4) ACCEPTED by Architect + LIVE RTX 3090 --unit PASS on BOTH lane builds beside idle Strata

8080 (zero disruption, loaded=true): all three v-lanes clean and verified; HOLD for owner direction on Items 4 and 5, no new worker dispatch until owner rules

LIVE --unit RESULTS: (1) build-m10-win-rel core_test @ 8f9269c4 PASS 0 failures incl [m10 arch_adapter] (Flash-Next byte-exact vs KvPageGeometry/StreamStateBytes, Qwen4-35B-A3B 40=30+10, qwen35moe idx=0/ple=0, pure-attention total=0, registry) + [m12 layer_schedule] (linear + looped 48 visits/24). (2) build-m7-win-rel core_test @ 4e00dafc PASS 0 failures incl [m7a combine_guard], [m7b dev_hit_plan] (1-warp CUDA kernel == host ref + graph capture 0 wait nodes), [m7b integration_invariants] - the --unit half of the §363 live trio is now DONE.
LANE STATE: v0.1.0-rc feat/m6-v010-release-357 @ fe0012dc (frozen, awaiting ms01 Phase-B M6-B1/B2/B3); v0.2.0 feat/m7-decode-v020-362 @ 4e00dafc (OPEN live gates: HG_DEV_HIT_PLAN=1 vs 0 bit-exact parity 0.000e+00 + perf benchmark; M7-A serve A/B also open - both need quiet-GPU window vs :8080 auto-reload, owner-side); v0.3.0 feat/m10-arch-adapter-v030-364 @ 8f9269c4 (scaffold certified, integration stages future). hydragen-v2 = af06395f untouched. Counter 310.

<!-- entry:end -->

---

<!-- entry:start id=entry-459 label=§459 -->
<a id="entry-459"></a>
## §459 — M10-A-Scaffold (§364) WORKER COMPLETE at feat/m10-arch-adapter-v030-364 tip 8f9269c4 (4 commits on fe0012dc)

W1-Rel + zero-CUDA probe + W2-Audit ALL PASS, pushed, worker released; HANDOFF to Architect review; §363 live GPU gates now UNBLOCKED for Architect

COORDINATION VERIFICATION at origin: 02a23aa6 (pre-code report: full ModelGeometry field map geometry.hpp:23-68, KvPageGeometry::for_model + StreamStateBytes::for_model byte formulas quoted paged_kv.cpp:29-79/472-490) -> 7371ae3b (IModelArchAdapter + RuntimeGeometry + KvPageSpec/StreamStateSpec + Qwen4Exp/Qwen35Moe adapters + M11 drafter_adapter.hpp + M12 layer_schedule.hpp + registry + [m10 arch_adapter]/[m12 layer_schedule] units) -> eabab623 (registry TU fix + vmm_2mib_aligned indexer-component skip) -> 8f9269c4 (verification packet). 10 files +1616/-1 = EXACTLY the authorized set; forbidden grep 0. FROZEN CONFIRMED: feat/m6-v010-release-357 = fe0012dc, feat/m7-decode-v020-362 = 4e00dafc, hydragen-v2 = af06395f.
W1-Rel PASS: build-m10-win-rel 152/152 edges, 0 errors, 0 warnings across HydraGen-owned sources (total 433 out-of-scope = §440 inventory), dumpbin zero strata_engine/nvcuda. ARTIFACTS: hydragen_v2_serve.exe 54,377,984 B SHA256 724c0e0441415a1e48ff221026594660ea2a9e03df40ae8b9f4581bf845e5af8; hydragen_v2_core_test.exe 54,779,904 B SHA256 091e60f5f7bd181143788886d0657d0738fe3f4b1f7869a472cb59e8b43a9e25.
ZERO-CUDA PROBE PASS 0 failures: Flash-Next KvPageSpec/StreamStateSpec byte-for-byte vs paged_kv.cpp:29-48/472-490 (71,680 B page, 13,440 B/token, 66,289,664 B BF16 state); Qwen4-35B-A3B 40=30+10 on same compiled class; qwen35moe idx_key_bytes 0 / ple 0 / pure-attention total 0; registry nullptr on unknown; looped schedule 48 visits/24 phys.
DEVIATIONS BANKED (report §7): registry definitions in qwen4_exp_adapter.cpp (no arch_adapter.cpp TU in authorized set; header-inline failed MSVC include-order); vmm_2mib_aligned grades indexer component only when has_indexer (shipped for_model always checks kCompIdx since pool is qwen4exp-only; 0-byte stride would refuse every qwen35moe page); task text cited m7 tip 587544f5 - actual 4e00dafc per §457 (worker read live state, correct); Qwen3.6-35B-A3B probe shape representative (repo publishes no constants), structural assertions only. Counter 309.

<!-- entry:end -->

---

<!-- entry:start id=entry-458 label=§458 -->
<a id="entry-458"></a>
## §458 — M7-B integration (§363, 4e00dafc) ACCEPTED by Architect on OFFLINE gates

SHA256-pinned exes verified, m6 frozen at fe0012dc, report audit clean - deviation 1 res_dev_ widening at composition.cpp:701 APPROVED (zero VRAM change when HG_DEV_HIT_PLAN=0), device-side cnt[0]==0 guards + publish==nullptr + 11-site res_dirty_ audit accepted. LIVE gates HELD until §364 closes: Architect defers live RTX 3090 --unit + HG_DEV_HIT_PLAN=1 vs 0 bit-exact parity (0.000e+00) + perf benchmark so the active §364 Hermes worker on :8080 is never interrupted

STATE: feat/m7-decode-v020-362 @ 4e00dafc offline-certified; OPEN live gates (Architect, after §364 + quiet GPU): --unit incl [m7b integration_invariants], Gate 2 parity 1-vs-0 at 0.000e+00, perf. §364 worker ctx_8ffc74035b02 running on m10 worktree. Frozen refs unchanged. Counter 308.

<!-- entry:end -->

---

<!-- entry:start id=entry-457 label=§457 -->
<a id="entry-457"></a>
## §457 — M7-B Full CUDA-Graph Integration (§363) WORKER COMPLETE at feat/m7-decode-v020-362 tip 4e00dafc (3 commits on 587544f5)

W1-Rel + W2-Audit + zero-CUDA probe ALL PASS, pushed, worker released; HANDOFF to Architect live --unit + Gate 2 bit-exact parity (HG_DEV_HIT_PLAN=1 vs 0, 0.000e+00) + perf benchmark on quiet GPU; §364 dispatch unblocked and launched

COORDINATION VERIFICATION at origin: 332a804a (device hit-plan inside DEC_GRAPH/SPEC_GRAPH behind HG_DEV_HIT_PLAN default OFF: plan kernel + hadamard/quantize in execute_pre_body, eager grouped launch in post_publish, fetch() publish-suppression + all-hit pool-skip, res_dev_ gate widened to knob, begin_window mirror force for forbidden-file tier sites, graph_shape dev-plan mix, dev_plan_layers/dev_plan_all_hit_skips census, [m7b integration_invariants] unit) -> 9342de86 (plan fixture sized to shipped h_plan_ extent d2_off + 2*64 per composition.cpp:445) -> 4e00dafc (report-m7b-integration.md). 5 files +638/-23, inside the 6-file authorized set (dev_hit_plan.hpp not needed); forbidden grep 0. FROZEN CONFIRMED: feat/m6-v010-release-357 = fe0012dc, hydragen-v2 = af06395f, m6 worktree clean.
PRE-CODE VERIFICATIONS ALL QUOTED with one contract-premise correction (deviation 1, accepted): composition.cpp:616-617 at base is the window-buffer chain and the res_dev_ alloc at 670-673 is gated on route_prior_ ONLY not hits_on - gate widened per the architecture ensure-allocated mandate (widened site 701). native_expert_grouped has NO host-side cnt[0]==0 early-exit: kernels retire on device-side *n_groups guards (iq_kernels.cu 1951/1982/2218/2247/2861 quoted) - zero-group safety is device-side, equivalent. publish==nullptr clean (expert_source.cpp:5202 null-check, kind[] walk skips resident rows). slot_offsets() element type uint64_t (expert_cache.hpp:102). res_dirty_ audit table: 11 sites + 7 forbidden bulk_prefill sites covered by window-front force.
W1-Rel PASS: clean Release+AVX2 151/151, 0 errors, 0 hydragen-TU source warnings, dumpbin zero strata_engine/nvcuda. ARTIFACTS: hydragen_v2_serve.exe 54,401,536 B SHA256 266cadcef2fe0409ee6f3790740f67be5973d6ec44bfc9b1893626e278405608; hydragen_v2_core_test.exe 54,772,736 B SHA256 67d52ce32efd6c39ee42e966eec1edb0b021d2663ea3c86c83671c0c19001f52 in build-m7-win-rel. OPEN GATES (Architect, quiet GPU): live --unit incl [m7b integration_invariants]; Gate 2 bit-exact parity HG_DEV_HIT_PLAN=1 vs 0 at 0.000e+00; perf benchmark. Counter 307.

<!-- entry:end -->

---

<!-- entry:start id=entry-456 label=§456 -->
<a id="entry-456"></a>
## §456 — OWNER GO (Item 1 event e577

'Start offline scaffolding for v0.3.0 modular architecture (M10 IModelArchAdapter) on a separate branch while ms01 is down') + §364 CONTRACT BANKED PRE-DISPATCH: Stage M10-A-Scaffold (v0.3.0 IModelArchAdapter + RuntimeGeometry + M11/M12 contracts) on NEW branch feat/m10-arch-adapter-v030-364 cut from frozen feat/m6-v010-release-357 @ fe0012dc (offline, zero ms01, zero :8080 touch); SERIALIZATION NOTE: §363 (ctx_6b7715eb582f) running on local Hermes :8080 - §364 dispatches cleanly after §363 closes, or immediately if :8080 idle; local Hermes workers never contend

ISOLATION MANDATE: feat/m6-v010-release-357 @ fe0012dc (m6 worktree, build-m6-win-rel) FROZEN as v0.1.0-rc; feat/m7-decode-v020-362 (m7, build-m7-win-rel) completely separate for v0.2.0. New branch feat/m10-arch-adapter-v030-364 from fe0012dc pushed upstream; top-level worktree C:/DevOps/HydraGen/m10; fresh build dir C:/DevOps/HydraGen/build-m10-win-rel. ZERO merges into hydragen-v2, feat/m6-v010-release-357, or feat/m7-decode-v020-362.
SAFETY LAWS: OFFLINE zero-ms01; LOCAL-GPU/STRATA-:8080 untouched, worker MUST NOT launch serve against a model or run CUDA --unit (worker runs pure-CPU zero-CUDA probe on new adapter/schedule classes instead); ZERO-TAX MODULARITY LAW (doc/designs/v030-modular-architecture.md): adapter dispatch ONLY at model-load & window-setup boundaries, NEVER inside GPU kernels or captured CUDA graph nodes; ZERO changes to composition.cpp, bulk_prefill.cpp, hydragen_v2_serve.cpp, or any CUDA/SYCL kernel this scaffold stage.
AUTHORIZED FILE SET (ONLY 10): engine/include/hydragen/arch_adapter.hpp (NEW); qwen4_exp_adapter.hpp (NEW); engine/src/hydragen/qwen4_exp_adapter.cpp (NEW); qwen35_moe_adapter.hpp (NEW); engine/src/hydragen/qwen35_moe_adapter.cpp (NEW); drafter_adapter.hpp (NEW, M11 interface header only); layer_schedule.hpp (NEW, M12 ILayerSchedule + LinearLayerSchedule + LoopedCoreSchedule header-only); engine/cmake/hydragen_v2.cmake; engine/src/hydragen/hydragen_v2_core_test.cpp; docs/reports/report-m10-scaffold.md (NEW). FORBIDDEN: composition.*, bulk_prefill.*, hydragen_v2_serve.cpp, model_core.*, paged_kv.*, vram_pool.*, state_io.*, basin_kv.*, all engine/src/kernels/**, server.py, drafting.py.
DELIVERABLE 1 arch_adapter.hpp: ArchFamily (kQwen4Exp, kQwen35Moe, kUnknown); LayerAttnKind (kGdn, kQsa, kGqa); ResidualKind (kHyperConnPle, kPreNorm). RuntimeGeometry architecture-agnostic runtime struct with from_model_geometry(const strata::core::ModelGeometry&) + to_model_geometry() carrying arch_family, residual_kind, n_layers, n_kv_layers, n_gdn_layers, n_embd, n_ff, n_ff_shared, n_head, n_head_kv, head_dim, n_expert, n_expert_used, vocab_size, has_ple, has_hc, has_indexer, idx_block, idx_dim, gdn_state_floats_per_layer, gdn_conv_floats_per_layer, ple_bytes, std::vector<LayerAttnKind> layer_attn (helper layer_attn_kind(int l)). CHECK actual strata::core::ModelGeometry fields in engine/include/strata/core/geometry.hpp BEFORE coding - every field maps 1:1 with zero false assumptions. KvPageSpec: n_kv_layers, page_tokens, native_granule, has_indexer, kv_codes_bytes, kv_scale_bytes, idx_key_bytes, page_bytes, bytes_per_token_all_layers(), vmm_2mib_aligned() - matches KvPageGeometry::for_model byte-for-byte on Qwen3.8-Flash-Next. StreamStateSpec: n_gdn_layers, gdn_bf16, state_bytes, conv_bytes, gdn_bytes, ple_bytes, total_bytes, has_recurrent_state() - matches StreamStateBytes::for_model byte-for-byte on Qwen3.8-Flash-Next AND total_bytes==0 for pure-attention MoEs. IModelArchAdapter: family(), name(), matches_gguf_arch(const std::string&), derive_geometry(const strata::core::ModelGeometry&, RuntimeGeometry&, std::string& err), kv_page_spec(const RuntimeGeometry&, int64_t page_tokens, std::string& err), stream_state_spec(const RuntimeGeometry&, bool gdn_bf16), required_dense_tensors(const RuntimeGeometry&, int layer), supports_direct_gguf(). ArchAdapterRegistry: static create_for_arch(const std::string& general_arch) + create(ArchFamily) -> std::unique_ptr<IModelArchAdapter> (null on unknown).
DELIVERABLE 2 Qwen4ExpAdapter: matches 'qwen4exp'/'qwen3_8_flash_next'/'qwen4_moe'; derives RuntimeGeometry/KvPageSpec/StreamStateSpec matching KvPageGeometry::for_model + StreamStateBytes::for_model BYTE-FOR-BYTE on Qwen3.8-Flash-Next (48 layers = 36 GDN + 12 QSA) AND cleanly supporting Qwen4-35B-A3B (40 layers = 30 GDN + 10 QSA, smaller n_embd/n_ff/n_expert) via RuntimeGeometry without recompile.
DELIVERABLE 3 Qwen35MoeAdapter: matches 'qwen35moe'/'qwen3_6_moe'/'qwen3moe'; plain pre-norm residual (kPreNorm, has_hc=false, has_ple=false), dense GQA (has_indexer=false, idx_key_bytes==0), GDN recurrent layers (or 0 for pure-attention MoEs -> StreamStateSpec::total_bytes==0), Qwen3.5/3.6 per-layer required tensor names.
DELIVERABLE 4 drafter_adapter.hpp (M11 header-only contract): struct TapSpec, class IDrafterAdapter, class ISpecScheduler per doc/designs/v030-modular-architecture.md §2 (zero implementation coupling yet).
DELIVERABLE 5 layer_schedule.hpp (M12 header-only): class ILayerSchedule, LinearLayerSchedule (visit->visit), LoopedCoreSchedule (arbitrary repeat segments e.g. 0..5, (6..17)x3, 18..23 with n_visits(), n_phys_layers(), weight_layer(visit), visit_count(phys_layer), validate(err)).
DELIVERABLE 6: register qwen4_exp_adapter.cpp + qwen35_moe_adapter.cpp in engine/cmake/hydragen_v2.cmake.
DELIVERABLE 7 unit tests ([m10 arch_adapter] + [m12 layer_schedule]) + zero-CUDA pure-CPU probe proving: Qwen4ExpAdapter kv_page_spec == KvPageGeometry::for_model AND stream_state_spec == StreamStateBytes::for_model BYTE-FOR-BYTE on Qwen3.8-Flash-Next; valid Qwen4-35B-A3B (40=30+10) derivation; Qwen35MoeAdapter Qwen3.6-35B-A3B (has_indexer=false, idx_key_bytes==0, ple_bytes==0) AND pure-attention MoE (n_gdn_layers==0, total_bytes==0); ArchAdapterRegistry resolves known names + nullptr on unknown; LinearLayerSchedule + LoopedCoreSchedule (0..5,(6..17)x3,18..23 -> 48 visits over 24 phys layers, visit_count(6..17)==3, visit_count(0..5,18..23)==1) all invariants + invalid segment rejection.
GATES (offline, zero GPU): W1-Rel clean Release+AVX2 build in C:/DevOps/HydraGen/build-m10-win-rel (same §452 recipe) targets hydragen_v2_serve + hydragen_v2_core_test: 0 errors, 0 warnings across engine/src/hydragen/ TUs, zero strata_engine/nvcuda static deps (dumpbin). W2-Audit: feat/m6-v010-release-357 (fe0012dc) + feat/m7-decode-v020-362 untouched; zero forbidden files; zero-CUDA probe PASS 0 failures; report-m10-scaffold.md records ModelGeometry field mapping + probe output. Push origin/feat/m10-arch-adapter-v030-364, worker released cleanly, hand off HEAD SHA + build-m10-win-rel SHA256s to Architect. Counter 306.

<!-- entry:end -->

---

<!-- entry:start id=entry-455 label=§455 -->
<a id="entry-455"></a>
## §455 — PROCEED (v0.2.0 scaffolding while ms01 rebuilds) + §363 CONTRACT BANKED PRE-DISPATCH

Stage M7-B Full CUDA-Graph Integration on feat/m7-decode-v020-362 (base 587544f5, worktree C:/DevOps/HydraGen/m7, build dir C:/DevOps/HydraGen/build-m7-win-rel; offline, zero ms01, zero :8080 touch)

BRANCH & SAFETY LAWS UNCHANGED: feat/m6-v010-release-357 @ fe0012dc + worktree m6 + build-m6-win-rel stay 100 pct FROZEN. ZERO ms01 commands; ZERO Strata :8080 disruption; worker NEVER launches serve against a model or runs CUDA --unit. OPT-IN DEFAULT-OFF LAW: HG_DEV_HIT_PLAN MUST remain default 0 (OFF) in hg_env.hpp until live bit-exact Gate 2 parity (0.000e+00) proven on GPU; with =0 runtime behavior/VRAM/graph captures MUST be 100 pct unchanged from 587544f5.
AUTHORIZED FILE SET (ONLY 6): composition.hpp; composition.cpp; hydragen_v2_serve.cpp; hydragen_v2_core_test.cpp; dev_hit_plan.hpp (only if minor signature/struct helper needed); docs/reports/report-m7b-integration.md (NEW). FORBIDDEN: all engine/src/kernels/**, bulk_prefill.cpp, expert_source.*, vram_pool.*, paged_kv.*, state_io.*, basin_kv.*, server.py, drafting.py.
ARCHITECTURE FOR HG_DEV_HIT_PLAN=1 (D2). Active per layer: dev_plan_active = dev_hit_plan_ && hits_on && (sink_.pcie_mode == 0) && res_dev_ != nullptr && slot_off_dev_ != nullptr (PCIe offload pcie_mode != 0 or !hits_on falls through cleanly to shipped CPU-plan path).
(1) res_dev_/slot_off_dev_ COHERENCE LAW (CRITICAL for HG_RES_ASYNC=1 + 2-lane HG_PINGPONG=1 + PF_BORROW): open() when dev_hit_plan_ && hits_on ensures res_dev_ + h_res_dev_ allocated (verify composition.cpp:616-617 allocates whenever hits_on even when route_prior_==0.0f), uploads initial res_ (res_dirty_=true), allocates/uploads slot_off_dev_ (xc.slot_offsets(), size xc.slots(), element type vs expert_cache.hpp). Hook B (borrower in 2-lane ping-pong) either borrows res_dev_/slot_off_dev_ or keeps its own synced mirror - audit EVERY res_ write site (open, commit_async, drain_async, refresh_residency_mirror, borrow_expert_tail, bulk_close, epoch_window_end*) and guarantee res_dirty_=true on EVERY mutation. begin_window() composition.cpp:2598: if (route_prior_ > 0.0f && res_dirty_ && res_dev_) -> if ((route_prior_ > 0.0f || dev_hit_plan_) && res_dirty_ && res_dev_). graph_shape() composition.cpp:1460+: mix dev_plan_active into the shape hash so dev-plan graphs never collide with non-dev-plan graphs.
(2) execute_pre_body(layer,n,s) CAPTURED inside §337 DEC_GRAPH + §344 SPEC_GRAPH (ZERO wait nodes, ZERO cudaEventRecord inside capture): right AFTER native_router_top10 (+ optional route_prior_top10) + the 3 D2H copies (h_ids_, h_w_, h_x_): if dev_plan_active - (i) if (f.had_gu && had_gu_any_) sk::hadamard_rows(mixed_, nat_xr_win_, n, N, f.had_block, had_sx_, s); (ii) sk::quantize_q8_1_rows(xsrc, n, N, nat_xq_win_, (void*)s); (iii) hydragen::build_dev_hit_plan_cuda(ids_dev_, res_dev_ + (size_t)layer*(size_t)NE, (uint64_t)(uintptr_t)disp_.cache_base, slot_off_dev_, n, (int)K, (int)NE, sink_.cap, plan_dev_, ptr_off_, all_hit_flag_dev_, s). execute_pre_body stays 100 pct pure stream-ordered kernels/memcpys -> captures cleanly in BOTH graphs with 0 wait nodes.
(3) post_publish(layer,s) EAGER right after graph replay BEFORE fetch() cudaEventSynchronize(ev_pub_): cudaEventRecord(ev_pub_,s) FIRST (§334 law: event outside graph); fork shared expert on sh_stream_ as usual; immediately after ev_pub_ record (still on s, before fetch waits): if dev_plan_active - record ev_hit_a_ on s, launch sk::native_expert_grouped(L, gp, gs, cnt, dst, tok, sink_.cap, sink_.cap, nat_xq_win_, hit_scratch_, hit_out_, (void*)s, 0) reading ALREADY-BUILT plan_dev_ (when cnt[0]==0 native_expert_grouped exits with zero work - VERIFY in iq_kernels.cu/native_expert_grouped BEFORE coding, document line in report), record ev_hit_b_ on s, issue (void)cudaEventQuery(ev_hit_b_) to flush WDDM command queue so GPU hits run concurrently while host wakes.
(4) fetch(layer,table,s) after cudaEventSynchronize(ev_pub_): when dev_plan_active - SKIP hadamard_rows + quantize_q8_1_rows (already in execute_pre_body); count n_hit_rows from res_ vs h_ids_ (same 10-line loop at :3542, zero extra cost); pub_entries_ = n_hit_rows (plan_dev_ built on-device from exact same res_ mirror). ALL-HIT BYPASS (n_hit_rows == n*K): SKIP expert_pool_dispatch_multi COMPLETELY (zero CPU pool wakeup/thread barrier), increment st_.dev_plan_all_hit_skips; keep residency/hit stats accurate (st_.hits += n_hit_rows, st_.lookups += n*K, res_svc_->note(...) - verify where res_svc_/hit counters update so 'v2 serve expert:' and 'residency pass:' stay 100 pct accurate). PARTIAL/ZERO-HIT (n_hit_rows < n*K): save/restore sink_.publish (disp_.plan->publish = nullptr or 1-line guard inside publish_hit_plan 'if (h.dev_plan_active_layer_) return;') so the pool STILL skips resident experts via host_res and runs ONLY CPU misses while NEVER overwriting plan_dev_ or re-launching native_expert_grouped - VERIFY in expert_source.cpp that publish==nullptr still yields clean skip-resident/run-misses behavior, document exact lines BEFORE coding. Combine tail reuses M7-A block verbatim: n_hit_rows==n*K -> native_moe_combine_multi(hit_out_) direct; 0<n_hit_rows<n*K -> copy_rows_from_mapped + fused_hits (native_moe_combine_multi_hits_added) on ALREADY-BUILT plan_dev_; n_hit_rows==0 -> plain copy_from_mapped + native_moe_combine_multi(parts_dev_). Print dev_plan_layers + dev_plan_all_hit_skips on 'v2 serve m7:' exit census.
(5) Unit tests: [m7b integration_invariants] - dev_plan_active gating matrix (dev_hit_plan 0/1 x hits_on 0/1 x pcie_mode 0/1/2); native_expert_grouped cnt[0]==0 zero-group safety (documented + tested in [m7b dev_hit_plan]); res_dirty_ coherence checklist documented in report covering every res_ mutation site across Hook A AND Hook B.
GATES (offline, zero GPU): W1-Rel clean Release+AVX2 build in build-m7-win-rel targets hydragen_v2_serve + hydragen_v2_core_test: 0 errors, 0 warnings across engine/src/hydragen/ TUs, zero strata_engine/nvcuda static deps (dumpbin). W2-Audit: m6 branch + worktree untouched at fe0012dc; native_expert_grouped cnt[0]==0 safety + expert_source.cpp publish callback + Hook A/B res_dirty_ audit quoted verbatim with line numbers in report-m7b-integration.md; zero-CUDA pure-CPU probe PASS. Push origin/feat/m7-decode-v020-362, worker released cleanly, hand off HEAD SHA + build-m7-win-rel SHA256s to Architect. Counter 305.

<!-- entry:end -->

---

<!-- entry:start id=entry-454 label=§454 -->
<a id="entry-454"></a>
## §454 — M7-A + M7-B-Scaffold (§362) ACCEPTED by Architect at feat/m7-decode-v020-362 @ 587544f5

live RTX 3090 --unit PASS 0 failures incl [m7a combine_guard] + [m7b dev_hit_plan] (1-warp kernel byte-exact vs host reference across 0/partial/100 pct, shared experts, T=1..8; CUDA graph capture/replay 0 wait nodes); live M7-A serve A/B DEFERRED (Hermes gateway auto-reloaded Strata :8080; Architect's :8088 serve stopped immediately, :8080 verified healthy loaded=true); Architect advancing to Stage M7-B full integration (§363) offline via separate handoff

STATE: feat/m7-decode-v020-362 @ 587544f5 scaffold certified on GPU; M7-A A/B bit-exactness gate (HG_M7A_FAST_COMBINE=1 vs 0, 0.000e+00) still OPEN - must run before any v0.2.0 merge decision, needs a quiet-GPU window (same :8080 auto-reload friction as the M6-Win2 pause; owner-side window decision). Frozen refs unchanged (m6 @ fe0012dc, hydragen-v2 @ af06395f). Awaiting §363 contract handoff for ledger banking before any dispatch. Counter 304.

<!-- entry:end -->

---

<!-- entry:start id=entry-453 label=§453 -->
<a id="entry-453"></a>
## §453 — M7-A + M7-B-Scaffold (§362) WORKER COMPLETE at feat/m7-decode-v020-362 tip 587544f5 (2 commits on fe0012dc)

W1-Rel + W2-Audit + indexing proof + zero-CUDA probe ALL PASS, pushed, worker released; HANDOFF to Architect live --unit ([m7b] GPU + graph capture) + M7-A A/B (HG_M7A_FAST_COMBINE=1 vs 0, 0.000e+00 gate); frozen refs verified intact

COORDINATION VERIFICATION at origin: 05985696 (all-hit combine + relaxed fused_hits guard behind HG_M7A_FAST_COMBINE default ON + dev_hit_plan kernel scaffold behind HG_DEV_HIT_PLAN default OFF) -> 587544f5 (report-m7-scaffold.md packet); 9 files +823/-4 = EXACTLY the authorized set; forbidden grep 0. FROZEN CONFIRMED: feat/m6-v010-release-357 = fe0012dc1c1fa34a97f7a2a6c7b5294fb2dcf649, hydragen-v2 = af06395fc57d9bfe885b3282606c7000f7ceb1e8, m6 worktree clean at fe0012dc.
INDEXING PROOF PASS (quoted in report): expert_source.cpp:5132-5133 dst=entry i; iq_kernels.cu:2226 out[ent_dst[e]*n_embd]; native_moe.cu:113/118/132 row tk*KU+expert, KU=10 at :35 - all-hit arm feeds hit_out_ straight to native_moe_combine_multi.
W1-Rel PASS: clean Release+AVX2 build build-m7-win-rel 151/151 (dev_hit_plan.cu added edge), 0 errors, 0 hydragen-TU source warnings, dumpbin zero strata_engine/nvcuda. ARTIFACTS: hydragen_v2_serve.exe 54,379,520 B SHA256 91a1c72860056d4c7ea9d1a7cf8e749d6da88ffbfad31dfdb9c0773dfc236a38; hydragen_v2_core_test.exe 54,765,056 B SHA256 152a3911a620a3cef9f606f61ea6d3ca1dd31c74904d062f97d27ccbebaa1bec.
W2-Audit PASS + zero-CUDA pure-CPU probe PASS 0 failures. DEVIATIONS BANKED: real kernel path is engine/src/kernels/cuda/native_moe.cu (contract cited engine/src/kernels/native_moe.cu - same file, read-not-edit respected); CUDA 13.5 lacks cudaGraphNodeTypeWaitClass so the [m7b] capture clause grades WaitEvent/ExtSemaphoreWait/Conditional node types instead. Counter 303.

<!-- entry:end -->

---

<!-- entry:start id=entry-452 label=§452 -->
<a id="entry-452"></a>
## §452 — OWNER GO ('Start scaffolding... I'm rebuilding ms01') + §362 CONTRACT BANKED PRE-DISPATCH

Stage M7-A + M7-B-Scaffold on NEW branch feat/m7-decode-v020-362 cut from feat/m6-v010-release-357 @ fe0012dc (offline, zero ms01, zero :8080 touch; owner is REBUILDING ms01 hardware)

ISOLATION MANDATE: feat/m6-v010-release-357 @ fe0012dc + worktree C:/DevOps/HydraGen/m6 + build dir C:/DevOps/HydraGen/build-m6-win-rel FROZEN 100 pct untouched as v0.1.0-rc for ms01 Phase-B Linux certification. New branch feat/m7-decode-v020-362 from fe0012dc pushed upstream; top-level worktree C:/DevOps/HydraGen/m7; fresh build dir C:/DevOps/HydraGen/build-m7-win-rel. ZERO merges into hydragen-v2 (af06395f) or feat/m6-v010-release-357 (fe0012dc).
SAFETY LAWS: OFFLINE zero-ms01 (owner rebuilding); LOCAL-GPU/STRATA-:8080 untouched, worker MUST NOT launch serve against a model or run CUDA --unit (Architect owns live --unit + M7-A benchmark on handoff); ZERO-TAX/BIT-EXACT LAW (doc/designs/v020-throughput-roadmap.md): M7-A must be 0.000e+00 bit-exact, guarded HG_M7A_FAST_COMBINE default ON on the m7 branch (=0 restores exact v0.1.0 path for A/B); M7-B device hit-plan kernel/scaffold stays behind HG_DEV_HIT_PLAN default 0/OFF this stage until execute_pre_body graph integration + ms01 parity.
AUTHORIZED FILE SET (ONLY 9): engine/include/hydragen/hg_env.hpp; engine/include/hydragen/dev_hit_plan.hpp (NEW); engine/src/hydragen/dev_hit_plan.cu (NEW); engine/cmake/hydragen_v2.cmake; engine/include/hydragen/composition.hpp; engine/src/hydragen/composition.cpp; engine/src/hydragen/hydragen_v2_serve.cpp; engine/src/hydragen/hydragen_v2_core_test.cpp; docs/reports/report-m7-scaffold.md (NEW). FORBIDDEN: all engine/src/kernels/** (incl native_moe.cu, pool.cpp), bulk_prefill.cpp, expert_source.*, vram_pool.*, paged_kv.*, state_io.*, basin_kv.*, server.py, drafting.py.
DELIVERABLE 1 M7-A (Undrafted Decode Quick-Win, D1, roadmap §1): hg_env.hpp inline bool hg_m7a_fast_combine_on() = hg_env_bool('HG_M7A_FAST_COMBINE', true), latched once in CompositionHook::open() (m7a_fast_combine_). composition.cpp:3597 relax fused_hits guard n>1&&n<=8 -> (m7a_fast_combine_ ? n>=1 : n>1) && n<=8 (native_moe.cu:182 supports n_tok>=1). CRITICAL SOURCE-VERIFIED ALL-HIT COMBINE FIX (native_moe.cu:125-137 combine_k10_vec4_hits computes parts+hits so CANNOT skip copy_rows_from_mapped and still call native_moe_combine_multi_hits_added on stale parts_dev_): when m7a_fast_combine_ && hits_on && dec_fast_ && pub_entries_==(int64_t)n*K && dec_batch_c && n>=1 && n<=8 && sk::native_moe_combine_enabled() (100 pct GPU-hit layer, ALL n*K rows already in hit_out_): SKIP copy_rows_from_mapped AND SKIP moe_hit_add (zero mapped PCIe copy, zero parts_dev_ traffic); wait ev_sh_join_ as usual; call sk::native_moe_combine_multi(hit_out_, w_dev_, shared_, bo_, N, K, (int)n, (void*)s) directly on hit_out_; alignment/support verified (hit_out_ 256B-aligned device alloc, n>=1, k==10, shared_!=nullptr, (N&3)==0); if !all_hit_combine fall through to fused_hits/shipped path verbatim. VERIFY hit_out_ row indexing matches native_moe_combine_multi: native_expert_grouped writes hit_out_ via dst[] (composition.cpp:3408, native_moe.cu:126 combine_k10_vec4_hits reads hits4[expert*n4+c4]) so hit_out_ stores hit rows at row_idx*N, row_idx=tok*K+slot - VERIFY in composition.cpp/expert_source.cpp BEFORE coding and document exact verification in report-m7-scaffold.md. New Stats counters all_hit_combine_layers + fused_t1_combine_layers printed on v2 serve expert:/graph: census or dedicated v2 serve m7: line ONLY when non-zero so existing regexes never break.
DELIVERABLE 2 M7-B-Scaffold (D2, default OFF HG_DEV_HIT_PLAN=0): hg_env.hpp hg_dev_hit_plan_on()=hg_env_bool('HG_DEV_HIT_PLAN',false). NEW dev_hit_plan.hpp/.cu appended to _hg_extra in engine/cmake/hydragen_v2.cmake: struct DevHitPlanParams + build_dev_hit_plan_cuda(...) taking ids_dev (n_tok*K), res_layer_dev (n_expert, >=0 resident slot index / <0 kNotResident), cache_base_addr=(uint64_t)(uintptr_t)xc.device_slot(0), slot_off_dev (element type matching xc.slot_offsets() - CHECK expert_cache.hpp), n_tok, K, n_expert, cap, plan_dev, ptr_off, all_hit_flag_dev (1 if n_entries==n_tok*K else 0), stream. SINGLE 1-warp (32-thread) deterministic device kernel, 0 spin-waits, 100 pct CUDA-graph capturable, building EXACT plan_dev_ layout consumed by publish_hit_plan/native_expert_grouped (composition.cpp:3402-3409): cnt[0]=n_groups cnt[1]=n_entries cnt[2]=0 cnt[3]=0; gs[0..n_groups] CSR group offsets gs[0]=0 gs[n_groups]=n_entries; dst[0..n_entries-1]=tok*K+slot_in_tok (exact hit_out_ row), tok[0..n_entries-1]=0..n_tok-1; gp[0..n_groups-1]=cache_base_addr+slot_off_dev[res_slot] at (unsigned long long*)(plan_dev+ptr_off). Deterministic grouping = first-appearance order of resident expert_id across r=0..n_tok*K-1 appending all matching (tok,slot) occurrences; zero dynamic memory, zero atomics (single warp/thread), T=1..8 K=10 (n*K<=80). Pure-CPU reference build_host_hit_plan_ref(...) in dev_hit_plan.hpp producing byte-identical plan for unit tests. CompositionHook: latch dev_hit_plan_ at open(), allocate/upload slot_off_dev_ (mirror xc.slot_offsets()) + all_hit_flag_dev_ ONLY when enabled (zero VRAM/behavior change when OFF); log 'v2 serve m7: fast_combine=%d dev_hit_plan=%d all_hit_layers=%lld fused_t1_layers=%lld' on exit.
UNIT TESTS (core_test): [m7a combine_guard] pure logic (n=1..8 fused_hits + all_hit_combine eligibility + HG_M7A_FAST_COMBINE=0 fallback); [m7b dev_hit_plan] CUDA vs build_host_hit_plan_ref: (i) T=1 0 pct hit (ii) T=1 partial (iii) T=1 100 pct (all_hit_flag==1) (iv) T=4 duplicate experts shared across tokens (CSR gs/gp/dst/tok byte-for-byte) (v) T=8 max width 80 entries (vi) CUDA graph capture+replay 0 capture errors + identical output. Worker runs zero-CUDA pure-CPU probe on build_host_hit_plan_ref + [m7a combine_guard] logic ONLY (NOT --unit per local-GPU law; Architect runs live --unit incl [m7b] GPU + graph capture on RTX 3090).
GATES (offline, zero GPU): W1-Rel clean Release+AVX2 build in C:/DevOps/HydraGen/build-m7-win-rel (same recipe as §449) targets hydragen_v2_serve + hydragen_v2_core_test: 0 errors, 0 warnings across engine/src/hydragen/ TUs, zero strata_engine/nvcuda static deps (dumpbin). W2-Audit: feat/m6-v010-release-357 + worktree m6 untouched at fe0012dc; zero forbidden files; hit_out_ indexing proof documented in report-m7-scaffold.md; pure-CPU probe PASS. Push origin/feat/m7-decode-v020-362, worker released cleanly, hand off HEAD SHA + build-m7-win-rel exe SHA256s to Architect for live --unit ([m7b] GPU + graph capture) + M7-A A/B benchmark. Counter 302.

<!-- entry:end -->

---

<!-- entry:start id=entry-451 label=§451 -->
<a id="entry-451"></a>
## §451 — M6-Win4 (§361) LIVE RTX 3090 VERIFICATION PASS (Architect, SHA256-pinned exes 276949fb..b227 / 362bc5fc..1dbd; Strata

8080 restored loaded=true): 7-P-core auto pool sizing CERTIFIED verbatim in boot log; feat/m6-v010-release-357 @ fe0012dc stays v0.1.0-rc; holding for owner decision on Item 1

LIVE --unit: PASS 0 failures incl [m6win4 pool_threads] ok, clean stderr. BOOT LOG VERIFIED VERBATIM all three runs: 'hydragen v2 pool: workers=7 affinity=auto hybrid=1 (p=8 e=12)'; pool latency 0.124 ms/call (11 workers) -> 0.111-0.113 ms/call (7 pure P-cores).
TIER-1 SCOREBOARD (RTX 3090 24 GiB, i7-14700K, Qwen3.8-Flash-Next-IQ3_S): All-ON 7P auto tier 18454 MiB/9456 slots --vram-reserve-mib 640: PRIME 1417.7 tok/s (5558 ms), C=1 41.1, C=4 hit 1 refused_bulk under tight 578 MiB WDDM headroom (state_io spilled 4 entries/407.7 MiB cleanly 0 leaks 0 checksum_fails). All-ON + DFlash2 --spec 6 --draft-conf 0.50 (8784 slots, reserve 1280): PRIME 1460.1 (5397 ms), C=1 55.8 tok/s wall 6.07 s (rollbacks 100/126 -> 38/102, replay rows 2431 -> 884 -64 pct; SPEC_GRAPH 5/4896 0 fail; 1 refused_bulk C=4). All-ON + DFlash2 --spec 6 --draft-conf 0.35 (--tier-mib 16384 reserve 1536, 8352 slots): PRIME 1483.3 (5312 ms), C=1 52.7 wall 6.37 s, C=4 fleet 57.5 agg_dec 62.6 avg_ttft 5235 ms canary 4/4 refused 0 leaks 0 pingpong 1/218 DEC_GRAPH 3/13632 SPEC_GRAPH 5/5520 0 fail.
ARCHITECT RECOMMENDED WINDOWS 24 GB POSTURE: --tier-mib 16384 --vram-reserve-mib 1536 --draft dflash2 --spec 6 --draft-conf 0.50 (zero C=4 refusals + peak 55.8 tok/s C=1). Cumulative Windows-path gain vs 13cf4f4a: C=1 28.7 -> 55.8 tok/s (+94 pct). Producer: Architect (measured on this box). Counter 301.

<!-- entry:end -->

---

<!-- entry:start id=entry-450 label=§450 -->
<a id="entry-450"></a>
## §450 — M6-Win4 (§361) WORKER COMPLETE at feat/m6-v010-release-357 tip fe0012dc (2 commits on 69204c61)

W1-Rel + W2-Parity-Audit PASS, pushed, worker released; HANDOFF to Architect live --unit + Tier-1 re-bench (must verify workers=7 affinity=auto hybrid=1 (p=8 e=12) startup log on i7-14700K); zero ms01, zero GPU load by worker

COORDINATION VERIFICATION at origin: 9eea55cb (v2_resolve_pool_threads helper composition.hpp:79 + composition.cpp:98-103; Config::pool_threads default 11->0; owns_pool_ via detect_cpu_topology; --threads N parse + CLI>env HG_POOL_THREADS>auto; test_m6win4_pool_threads in core_test) -> fe0012dc (report sections 20-24); 5 files +270/-3 = EXACTLY the authorized set; forbidden grep 0; pool.cpp unedited with :793/:798 branch semantics quoted verbatim in the audit.
W1-Rel PASS: clean Release+AVX2 rebuild build-m6-win-rel 150/150, 0 hydragen-TU warnings/errors, 433 out-of-scope (= §440 inventory), dumpbin zero strata_engine/nvcuda. ARTIFACTS: hydragen_v2_serve.exe 54,372,864 B SHA256 276949fb1d382e1c17dfe070c8b7a7dac5a40e8f86822ee6f608af8e5136b227; hydragen_v2_core_test.exe 54,725,632 B SHA256 362bc5fcd5a0020fa58cd25a3a796bdc1b9975bcd50394d2fd750068176a1dbd.
W2-Parity-Audit PASS: non-hybrid chain resolves 11 verbatim (helper table probe-graded); zero-GPU verbatim-extraction MSVC probe (enum+decl+def+CHECK macros+full test body, plain /W4) PASS 0 failures.
DEVIATIONS BANKED (report §24): HG_POOL_THREADS non-positive warns + falls back to auto; --threads >INT_MAX clean parse error; --threads stays in takes_value() per --pool-affinity precedent; no live startup log yet (worker never launched serve per safety law - Architect verifies workers=7 at re-bench). Counter 300.

<!-- entry:end -->

---

<!-- entry:start id=entry-449 label=§449 -->
<a id="entry-449"></a>
## §449 — OWNER GO (chat approval 'Let's do tier 1') + §361 CONTRACT BANKED PRE-DISPATCH

Stage M6-Win4 = Hybrid Auto Pool-Worker Count (7 P-Cores) + --threads / HG_POOL_THREADS wiring on feat/m6-v010-release-357 @ 69204c61 (offline, zero ms01; worker builds + unit tests only, Architect owns live --unit + Tier-1 re-bench)

CONTEXT (M6-Win3 live log audit): pool logged workers=11 affinity=auto hybrid=1 (p=8 e=12) on i7-14700K because composition.hpp:155 hardcodes pool_threads=11, hitting pool.cpp:793 'if (n_workers > 0) return n_workers;' BEFORE pool.cpp:798 'if (topo_.is_hybrid && affinity_ != All) return max(1, p_cores-1);' - 4 workers spilled onto SMT siblings/E-cores. --threads sits in takes_value() (hydragen_v2_serve.cpp:195) as an ignored flag, not wired to hc.pool_threads.
GOVERNANCE: branch feat/m6-v010-release-357 @ 69204c61 (worktree C:/DevOps/HydraGen/m6 clean = origin verified); ZERO merges into hydragen-v2 (stays af06395f). SAFETY LAWS: OFFLINE zero-ms01; LOCAL-GPU/STRATA-:8080 untouched, worker MUST NOT launch serve against a model or run GPU --unit (Architect owns live --unit + Tier-1 re-bench: 7 pure P-core workers + auto full-VRAM tier --vram-reserve-mib 512 + --spec 6 --draft-conf 0.50/0.35); 100 pct NON-HYBRID LINUX PARITY: on !topo.is_hybrid (ms01) default pool_threads MUST still resolve 11 verbatim (identical to every certified ms01 stage §331-§358).
AUTHORIZED FILE SET (ONLY 5): engine/include/hydragen/composition.hpp; engine/src/hydragen/composition.cpp; engine/src/hydragen/hydragen_v2_serve.cpp; engine/src/hydragen/hydragen_v2_core_test.cpp; docs/reports/report-m6-windows.md. FORBIDDEN: production CUDA/SYCL kernels, pool.cpp, bulk_prefill.cpp, expert_source.*, vram_pool.*, paged_kv.*, state_io.*, basin_kv.*, server.py, drafting.py.
REQUIRED CHANGES: (a) pure helper int v2_resolve_pool_threads(int explicit_threads, bool is_hybrid, sk::cpu::PoolAffinity affinity, int default_non_hybrid = 11): explicit>0 -> verbatim; else is_hybrid && affinity != All -> 0 (ExpertPool then hits pool.cpp:798 -> max(1, p_cores-1) = 7 pure physical P-cores on 8P+12E); else -> 11. CompositionHook::Config::pool_threads default 11 -> 0 (auto); any caller setting >0 keeps exact count verbatim. In composition.cpp owns_pool_ construction: detect topo (detect_cpu_topology(true, cfg_.pool_affinity)), nw = v2_resolve_pool_threads(cfg_.pool_threads, topo.is_hybrid, cfg_.pool_affinity), new sk::cpu::ExpertPool(nw, pin=true, host_works=true, cfg_.pool_affinity); keep startup log printing pool_->workers() (i7-14700K default must log workers=7 affinity=auto hybrid=1 (p=8 e=12)). (b) hydragen_v2_serve.cpp: Options gets int threads = 0; parse --threads N (positive integer >= 1, clean parse error otherwise); precedence hc.pool_threads = CLI --threads (>0) > env HG_POOL_THREADS (hg_env_i64('HG_POOL_THREADS', 0), warn+ignore if <=0 when explicitly set non-empty) > default 0 (auto). (c) core_test unit tests [m6win4 pool_threads]: (0,true,Auto)==0; (0,true,PCores)==0; (0,true,All)==11; (0,false,Auto/PCores/All)==11; (7,any)==7; (16,false,Auto)==16. (d) report-m6-windows.md M6-Win4 packet.
GATES (worker local, offline, ZERO GPU load): W1-Rel clean Release+AVX2 build in build-m6-win-rel (same recipe as §446/§447) targets hydragen_v2_serve + hydragen_v2_core_test: 0 errors, 0 warnings across engine/src/hydragen/ TUs (log grep), zero strata_engine/nvcuda static deps (dumpbin). W2-Parity-Audit: non-hybrid CPUs still resolve 11 verbatim; zero forbidden files touched; pure-helper zero-CUDA probe if desired. Push to origin, worker released cleanly, hand off HEAD SHA + exe SHA256s in build-m6-win-rel to Architect for live Tier-1 RTX 3090 re-benchmark. Counter 299.

<!-- entry:end -->

---

<!-- entry:start id=entry-448 label=§448 -->
<a id="entry-448"></a>
## §448 — M6-Win3 (§360) LIVE RTX 3090 VERIFICATION PASS (Architect, SHA256-pinned exes 39ef9cdb..a5cd / 959795b7..6551; Strata

8080 restored loaded=true): tier-keep auto-sizing + P-core affinity CERTIFIED; feat/m6-v010-release-357 @ 69204c61 now v0.1.0-rc; §447 stderr parity QUESTION RESOLVED by Architect ruling; holding for owner decision on Item 1

LIVE --unit: PASS 0 failures incl [m6win3 tier_keep+pool_affinity] ok, clean stderr.
ARM 1 ALL-ON NO DRAFTER: pool log workers=11 affinity=auto hybrid=1 (p=8 e=12); tier keep ask 16299 MiB (auto); PRIME borrow 2083/8352 slots (6269 warm kept, tier hits 6269 vs 2288, refill 118.0 ms vs 630.4 ms); 768-row borrow 303-317 slots refill 1.8-1.9 ms vs 497 ms (265x); PRIME 1371.9 tok/s (5744 vs 6733 ms); C=1 42.0 tok/s (+11.7 pct vs e5e90501, +46.3 pct vs 13cf4f4a); C=4 fleet 59.4 agg_dec 64.8 (+10.0 pct vs e5e90501, +48.6 pct vs 13cf4f4a) wall 17.24 s avg_ttft 4968 ms (-21 pct vs Strata 6309); residency host total 464.6 ms (was 1400.8, 3x); DEC_GRAPH 4/26736 0 fail; pingpong capture_serial 1/220; canary 1/1+4/4 leaks 0 refusals 0.
ARM 2 ALL-ON + NATIVE DFLASH2 (zero workarounds): PRIME 1488.1 tok/s (+24.9 pct); C=1 51.4 tok/s (wall 6.35 s ttft 1371 vs 2536 ms); C=4 fleet 59.0 (+28.8 pct vs e5e90501, +63.9 pct vs 13cf4f4a) agg_dec 64.8 (+26.1/+63.2 - ZERO C=4 penalty from enabling DFlash2) wall 17.35 s avg_ttft 5164 ms (-44.1 pct vs 9235); 768-row refill 2.0-3.1 ms vs 507; residency host total 446.2 ms vs 3349.7 (7.5x); DEC_GRAPH 4/13248 SPEC_GRAPH 3/6048 pingpong 1/214 0 failures; canary 1/1+4/4 leaks 0.
ARCHITECT RULING (§447 parity question): M6-B2 parity hashes ONLY stdout generated outputs (m_cand*_*.out); diagnostic stderr (m_cand*_*.err) already carries additive startup lines from M2-A/M2-B/M2-C/M6 without affecting stdout hashes. The hydragen v2 pool startup stderr line STAYS - zero Phase-B M6-B2 impact.
MEANING: cumulative Windows-path gain vs 13cf4f4a pre-M6-Win2: C=4 fleet +63.9 pct with DFlash2, TTFT -44 pct, residency host 7.5x. Branch certified as v0.1.0-rc pending: (a) owner Item 1 decision, (b) ms01 repair -> M6-B1/B2/B3 Linux merge gates -> merge + tag v0.1.0. Producer: Architect (measured on this box). Counter 298.

<!-- entry:end -->

---

<!-- entry:start id=entry-447 label=§447 -->
<a id="entry-447"></a>
## §447 — M6-Win3 (§360) WORKER COMPLETE at feat/m6-v010-release-357 tip 69204c61 (2 commits on e5e90501)

W1-Rel + W2-Parity-Audit PASS, pushed, worker released; HANDOFF to Architect live RTX 3090 --unit + re-benchmark; zero ms01, zero GPU load by worker (correctly did NOT run --unit - main() cudaSetDevice(0)s before unit_tests)

COORDINATION VERIFICATION at origin: bccd6bf8 (v2_auto_pf_tier_keep_mib + hg_env at bulk_prefill:537 + keep_slots step-down guard :594 + Config.pool_affinity=Auto -> 4-arg ExpertPool composition.cpp:329 + startup log + serve --pool-affinity CLI>env>auto + test_m6win3_tier_keep_affinity in --unit) -> 69204c61 (report sections 14-19); 6 files +325/-6 = EXACTLY the authorized set; forbidden grep 0; hydragen-v2 untouched.
W1-Rel PASS: clean Release+AVX2 rebuild build-m6-win-rel 150/150, 0 hydragen-TU warnings/errors, 433 out-of-scope (= §440 inventory), dumpbin zero strata_engine/nvcuda. ARTIFACTS: hydragen_v2_serve.exe 54,372,352 B SHA256 39ef9cdb5c9fb6d98cf12b75c4dbf6e446196605467780c96966df4633a9a5cd; hydragen_v2_core_test.exe 54,724,096 B SHA256 959795b72b55aa2fb260659b18c3b617e74c54bda52a5f5f86773e32a5e26551.
W2-Parity-Audit PASS: 12 GB unset -> 4086 byte-identical; env 0/1200/4086 verbatim both tiers; pool.cpp UNTOUCHED with Auto==All non-hybrid branch proven at pool.cpp:337/517/798; zero forbidden files. Borrow-math walkthrough in report: 6,064 -> ~360 (768-row) / ~2,200 (7,168-row) slots, ~7,876 MiB warm slots kept; step-down guard proven no-op under today's geometry. Pure helpers additionally verified by zero-CUDA verbatim-extraction MSVC probe PASS 0 failures.
DEVIATIONS BANKED (report §19): HG_PF_TIER_KEEP_MIB='' now reads unset per §446 rule; bad HG_POOL_AFFINITY warns + falls back to auto while CLI errors cleanly; NEW pool startup log line is additive stderr on LINUX TOO - flagged to Architect as a Phase-B parity question (M6-B2 byte-parity comparators vs banked 8c14097c/5994c3dc must confirm startup stderr additions are outside the compared stream, or the log line needs a Linux-side check before B2). Counter 297.

<!-- entry:end -->

---

<!-- entry:start id=entry-446 label=§446 -->
<a id="entry-446"></a>
## §446 — OWNER GO (e559) + §360 CONTRACT BANKED PRE-DISPATCH

Stage M6-Win3 = 24 GB+ Demand-Aware Tier-Keep Auto-Sizing + Hybrid P-Core Pool Affinity on feat/m6-v010-release-357 @ e5e90501 (offline, zero ms01; worker builds + unit tests only, Architect runs live RTX 3090 --unit + re-benchmark)

CONTEXT (Architect live M6-Win2 re-benchmark @ e5e90501 on 24 GB RTX 3090 + i7-14700K 8P+12E): (1) bulk_prefill.cpp:537 hardcodes default HG_PF_TIER_KEEP_MIB=4086 (tuned for 12 GB ms01 6,394 MiB tier); on 24 GB (16,299 MiB tier) bulk_prefill borrows 12,213 MiB (6,064 slots!) paying 497-630 ms refill even for a 768-row chunk needing 709 MiB (1,594 MiB free), and discards ~7,876 MiB warm expert slots on 7,168-row PRIME chunks (need 4,337 MiB). (2) composition.cpp:307 constructs new sk::cpu::ExpertPool(cfg.pool_threads) with default PoolAffinity::All although strata/kernels/cpu/pool.hpp:199-200 already supports PoolAffinity (All/Auto/PCores) with built-in hybrid topology detection (pool.cpp:337,517,798: non-hybrid CPUs e.g. ms01 Ryzen - Auto/PCores/All 100 pct identical; hybrid i7-14700K - Auto/PCores restrict workers to p_cores-1 physical P-cores, eliminating E-core straggler barriers).
GOVERNANCE: branch feat/m6-v010-release-357 @ e5e90501 (worktree C:/DevOps/HydraGen/m6 clean = origin verified); ZERO merges into hydragen-v2 (stays af06395f). SAFETY LAWS NON-NEGOTIABLE: OFFLINE zero-ms01; LOCAL-GPU/STRATA-:8080 untouched, worker MUST NOT launch serve against a model or run GPU tests (Architect owns live --unit + re-bench); 12 GB / NON-HYBRID LINUX PARITY INVARIANT (CRITICAL FOR PHASE B): on 12 GB cards (tier_bytes <= 8192 MiB, ms01 6,394 MiB) unset HG_PF_TIER_KEEP_MIB MUST still resolve 4086 MiB byte-identically; explicit HG_PF_TIER_KEEP_MIB (or legacy HYDRAGEN_V2_/STRATA_ alias via hg_env) ALWAYS wins verbatim (0, 1200, 4086 - preserves Gate 2 pinned parity 1200 and full-release 0); on non-hybrid CPUs (!topo.is_hybrid, ms01 Ryzen 9 7950X) PoolAffinity::Auto takes the exact same branch as All (pool.cpp:337,517).
AUTHORIZED FILE SET (ONLY 6): engine/include/hydragen/composition.hpp; engine/src/hydragen/composition.cpp; engine/src/hydragen/bulk_prefill.cpp; engine/src/hydragen/hydragen_v2_serve.cpp; engine/src/hydragen/hydragen_v2_core_test.cpp; docs/reports/report-m6-windows.md. FORBIDDEN: all production CUDA/SYCL kernels, engine/src/kernels/cpu/pool.cpp (its PoolAffinity support is USED not edited), expert_source.*, vram_pool.*, paged_kv.*, state_io.*, basin_kv.*, server.py, drafting.py.
REQUIRED CHANGES: (a) v2_auto_pf_tier_keep_mib(tier_bytes, env_mib, env_set) pure helper: env_set -> env_mib verbatim; else tier_bytes > (8192ll<<20) -> tier_bytes>>20 (pf_borrow_ path min(xc.bytes()-pf_need_bytes_, keep_ask_mib<<20) then keeps xc.bytes()-pf_need_bytes_ = borrow ONLY exact pass footprint; §329 release path naturally clamps keep_bytes to room = free+tier-pf_need-512 MiB rounded to segments); else -> 4086 verbatim. At bulk_prefill.cpp:537 use hg_env('HG_PF_TIER_KEEP_MIB') (legacy fallback + one-time deprecation warning consistent) and compute keep_ask_mib = helper(tier_bytes, keep_raw?atoll:0, keep_raw!=nullptr&&keep_raw[0]!='\0'), tier_bytes = (model_&&model_->experts().valid())?model_->experts().bytes():0; log auto vs env. ALSO :571 tier_borrowed path: when xc.bytes()-pf_need_bytes_ leaves keep_slots < xc.slots(), borrow_expert_tail(keep_slots) borrows only xc.slots()-keep_slots (~360 slots for 768-row, ~2,200 for 7,168-row, vs 6,064); verify slots_within + borrow_expert_tail handle keep_slots near xc.slots() without off-by-one refusal (if avail = xc.bytes()-xc.slot_offset(keep_slots) < pf_need_bytes_ from slot rounding, step keep_slots down 1 at a time until avail >= pf_need_bytes_, never spuriously falling to VMM release path). (b) PoolAffinity wiring: CompositionHook::Config gets sk::cpu::PoolAffinity pool_affinity = Auto + parse_pool_affinity helper ('auto', 'p-cores'/'pcores', 'all'); composition.cpp:307 passes cfg_.pool_affinity to new sk::cpu::ExpertPool(cfg.pool_threads, pin=true, host_works=true, cfg_.pool_affinity) when owns_pool_, one startup log line 'hydragen v2 pool: workers=%d affinity=%s hybrid=%d (p=%d e=%d)'; hydragen_v2_serve.cpp adds --pool-affinity to takes_value()/parse_args() (auto|p-cores|pcores|all, clean error on unknown), precedence CLI > env HG_POOL_AFFINITY (hg_env_str) > default auto; pass o.pool_affinity into owning hook A Config (hook B borrows pool_). (c) core_test --unit tests: v2_auto_pf_tier_keep_mib 6394 unset->4086, 8192 unset->4086, 16299 unset->16299, env_set=true 0/1200/4086 on both tiers -> verbatim; parse_pool_affinity 4 valid strings succeed + invalid fails clean. (d) report-m6-windows.md M6-Win3 packet.
GATES (worker local, offline, ZERO GPU load): W1-Rel clean MSVC 14.44 + CUDA 13.5 Release+AVX2 build in build-m6-win-rel (-G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_AVX=ON -DGGML_AVX2=ON -DSTRATA_WERROR=OFF -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=86) targets hydragen_v2_serve + hydragen_v2_core_test: 0 errors, 0 warnings across engine/src/hydragen/ TUs (log grep), zero strata_engine (dumpbin). W2-Parity-Audit diff audit: (i) 12 GB tier-keep 100 pct unchanged (4086), (ii) explicit HG_PF_TIER_KEEP_MIB overrides always win verbatim, (iii) non-hybrid CPU pool topology 100 pct unchanged, (iv) zero forbidden files touched. Push to origin, worker released cleanly, hand off commit SHA + exe SHA256s in build-m6-win-rel to Architect for live RTX 3090 --unit + apples-to-apples re-benchmark. Counter 296.

<!-- entry:end -->

---

<!-- entry:start id=entry-445 label=§445 -->
<a id="entry-445"></a>
## §445 — M6-Win2 (§359) LIVE RTX 3090 VERIFICATION PASS (Architect ran on this Windows box, SHA256-pinned Release+AVX2 exes 6da87316..1dce / 2b9b0cda..88e3)

CUDA graphs + DFlash2 passthrough CERTIFIED on feat/m6-v010-release-357 @ e5e90501; Strata :8080 restored loaded=true; holding for owner decision on Item 1, no new worker dispatch until owner rules

PRE-RESULT: hydragen_v2_core_test.exe --unit live PASS 0 failures zero rm stderr (earlier pause: Hermes gateway pid 27296 auto-reloads Strata on :8080 immediately after POST /unload; resolved by owner-side quiet window; Strata verified healthy throughout).
ARM 1 ALL-ON NO DRAFTER: DEC_GRAPH captures=4 replays=26496 repatches=480 repatch_failures=0 eager_fallbacks=0 spin_wait_nodes=0; pingpong capture_serial=1/227 (was 228/228 serial) graph_b_captures=1 graph_b_replays=10896 eager=0; mean 33.15 ms/window vs 58.53 eager baseline (-43.4 pct); C=1 37.6 tok/s (was 28.7, +31.0 pct); C=4 fleet 53.9 (+31.8 pct) agg_dec 58.9 (+35.1 pct) avg_ttft 5069 ms (20 pct faster than Strata 0.1.67 6309 ms); canary 1/1 + 4/4 leaks 0 refusals 0; drafting_note='Drafting: off' (server.py sync live-verified).
ARM 2 ALL-ON + NATIVE DFLASH2 (ZERO split_engine_note workaround): launched --draft dflash2 --draft-model ... --draft-vocab ... --spec 4 with ZERO --draft-fallback injection (drafting.py FORM_HYDRAGEN live-verified); /metrics draft_mode=dflash2 drafting=dflash2 drafting_note='Drafting: DFlash2'; DEC_GRAPH captures=3 replays=13152; SPEC_GRAPH captures=3 replays=5760 repatches=108 repatch_failures=0 eager_fallbacks=0; pingpong capture_serial=1/219 graph_b_replays=10512; DF2 mean_acc=2.39 (0.11 ms/round); C=1 51.0 tok/s (was 48.0); C=4 fleet 45.8 (+27.2 pct) agg_dec 51.4 (+29.5 pct) per-stream 21.5 (+65.4 pct); canary 1/1 + 4/4 leaks 0.
MEANING: §359 goals fully proven - nvcuda.dll CgDriver delivers non-serial captures on WDDM (the 6 guard flips + LoadLibrary path work), DFlash2 launches natively through drafting.py with no legacy stripping/injection, drafting_note never stale. Windows build path is release-relevant for v0.1.0 packaging (post-tag hand-off per §357 item 6); Linux M6-B1/B2/B3 remain the binding merge gates, still HELD on ms01 hardware repair. Producer: Architect (measured on this box, not read from worker logs). Counter 295.

<!-- entry:end -->

---

<!-- entry:start id=entry-444 label=§444 -->
<a id="entry-444"></a>
## §444 — M6-Win2 (§359) WORKER COMPLETE at feat/m6-v010-release-357 tip e5e90501779b7f475867be70afec44087ab975ff (3 commits on 13cf4f4a)

W1-Rel/W2-Py/W3 ALL PASS, pushed, worker released; HANDOFF to Architect live RTX 3090 re-benchmark (DEC_GRAPH captures>0, SPEC_GRAPH captures>0, pingpong non-serial, native DFlash2 launch); zero ms01, zero GPU load by worker per safety law

COORDINATION VERIFICATION at origin: c00e3bce (nvcuda.dll CgDriver + 6 guard flips + drafting.py FORM_HYDRAGEN passthrough + server.py drafting_note sync + core_test _WIN32 park dirs + 6 tests) -> 1cd0d47d (C4456 k->di warning-only rename per §440 law) -> e5e90501 (report packet); 7 files +344/-14 = the 6 authorized + engine/serve/test_drafting_retry.py + engine/tests/terminal/test_drafting.py (authorized Python test homes); forbidden grep 0.
W1-Rel PASS: clean Release+AVX2 configure (vcvars64, wiped dir): cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_AVX=ON -DGGML_AVX2=ON -DSTRATA_WERROR=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_ENABLE_CUDA=ON -DHYDRAGEN_V2_KERNELS=ON -DCMAKE_CUDA_ARCHITECTURES=86; clean rebuild 150/150, hydragen-TU warnings 0 errors 0, total warning C 433 (same as §440 Debug inventory), dumpbin zero strata deps, no nvcuda import (runtime LoadLibrary only). ARTIFACTS (for Architect): build-m6-win-rel/hydragen_v2_serve.exe 54,369,792 B SHA256 6da87316579cabcf2c384623d79099233fda0fbecd7a7c7a70a51bdb9a701dce; hydragen_v2_core_test.exe 54,720,512 B SHA256 2b9b0cda759bb892a4799650458782f9a9e47939acfc932ab8ff0852770188e3; marker scan static-only: b'hydragen v2 serve' 10x (first offset 4150744), drafting.engine_form(exe) == 'hydragen-v2'.
W2-Py PASS: TheHydraGenV2EnginePassesItsOwnFlags 4/4 (dflash2 flags preserved incl --draft-conf, no --draft-fallback injected, legacy binary still FORM_NONE); TheEngineDraftModeClearsStaleNotes 2/2; full serve suite branch Ran 1540 failures=4 errors=6 skipped=39 vs 13cf4f4a control 1538/4/6/39 identical failure sets (6-vs-1 errors and 39-vs-24 skips are this-box environment, identical at control; Linux ref 1538/4/1/24); Phase-A trio 6/13/8 OK.
W3 PASS: outer gate #if defined(__linux__)||defined(_WIN32) keeps Linux inner branch token-identical; 6 guard flips short-circuit to same false on Linux; k->di values-identical; <filesystem> + park-dir sites inside #ifdef _WIN32 with byte-identical POSIX #else.
DEVIATIONS BANKED: (1) -DCUDA_ARCHITECTURES=86 not honored by repo (engine/cmake/backends/cuda.cmake:19 reads CMAKE_CUDA_ARCHITECTURES default 120) - used CMAKE_CUDA_ARCHITECTURES=86. (2) STRATA_BUILD_TESTS=OFF still BUILDS core_test (add_executable outside registration guard, hydragen_v2.cmake:76-79; only ctest label registration skipped) - both gate targets produced under OFF, no pre-choice mail needed, --unit runs directly against the exe. (3) STRATA_ENABLE_CUDA=ON + HYDRAGEN_V2_KERNELS=ON kept from M6-Win. (4) one C4456 in newly-compiled spec-capture block fixed warning-only (1cd0d47d); first clean build showed exactly one, final 0. (5) two extra rm sites in core_test beyond :1355/:1399 (probe park cleanup :7169, probe default park dir :8785) got the same _WIN32 guard - same defect class, probe-only, zero Linux delta. (6) first build attempt no-oped on cmd //c quoting; all numbers from .bat re-runs. (7) Release out-of-scope warning total 433 = §440 Debug count.
NEXT: Architect runs the live Windows engine swap + --unit + apples-to-apples re-benchmark on the SHA256-pinned exes. Counter 294.

<!-- entry:end -->

---

<!-- entry:start id=entry-443 label=§443 -->
<a id="entry-443"></a>
## §443 — OWNER GO (e547) + §359 CONTRACT BANKED PRE-DISPATCH

Stage M6-Win2 = Windows nvcuda.dll CUDA Graphs + drafting.py DFlash2 Passthrough on feat/m6-v010-release-357 @ 13cf4f4a (offline, zero ms01; worker builds + Python tests only, Architect runs the live RTX 3090 re-benchmark after Coordination confirms the pushed commit)

CONTEXT (Architect live benchmark @ 13cf4f4a on Windows 11 RTX 3090): Release+AVX2 hydragen_v2_serve.exe booted 8-14 s at 20.8-21.5 GiB (-1.6 to -2.3 GiB vs Strata 0.1.67); core_test --unit PASSED 0 failures <5 s; canary 1/1 + 4/4 + 0 leaks + 0 refusals. TWO BUGS EXPOSED: (1) composition.cpp:957-983 cgdrv() loads only Linux libcuda.so.1 via dlopen/dlsym + 6 #if !defined(__linux__) guards (:1382,:1502,:1674,:1805,:1929,:2074) hard-disable DEC_GRAPH/SPEC_GRAPH/dual-lane PINGPONG on Windows (captures=0 replays=0, capture_serial=228/228, mean 58.53 ms/window WDDM eager overhead); (2) strata_control/drafting.py:897-929,1561 _read_form/engine_form scan for legacy b'--draft-fallback', return FORM_NONE on hydragen_v2_serve and silently strip --draft dflash2 --draft-model before launch; server.py:1535-1536 leaves stale drafting_note ('Drafting: MTP (DFlash2 didn't fit)') even when draft_mode=dflash2.
GOVERNANCE: branch feat/m6-v010-release-357 @ 13cf4f4a (worktree C:/DevOps/HydraGen/m6 clean, = origin verified); ZERO merges into hydragen-v2 (stays af06395f). SAFETY LAWS NON-NEGOTIABLE: OFFLINE zero-ms01; LOCAL-GPU/STRATA-:8080 - DO NOT unload/stop/restart/touch Strata on 127.0.0.1:8080 (local Hermes depends on it), worker MUST NOT launch hydragen_v2_serve.exe against a model or run GPU tests - after Coordination confirms pushed commit + Release build + Python tests, ARCHITECT runs the local Windows engine swap + --unit + apples-to-apples re-benchmark; LINUX-PARITY INVARIANT - under #if defined(__linux__) composition.cpp and hydragen_v2_core_test.cpp MUST emit identical Linux behavior/tokens (zero Phase-B parity delta).
AUTHORIZED FILE SET (ONLY 6 + Python test files under engine/serve/tests/ or engine/strata_control/tests/): composition.cpp; hydragen_v2_core_test.cpp; engine/strata_control/drafting.py; engine/serve/server.py; docs/reports/report-m6-windows.md; relevant drafting.py/server.py Python unit tests. FORBIDDEN: all production CUDA/SYCL kernels, hydragen_v2_serve.cpp, bulk_prefill.cpp, expert_source.*, vram_pool.*, paged_kv.*, state_io.*, basin_kv.*.
REQUIRED CHANGES: (a) composition.cpp CgDriver on Windows: #if defined(__linux__)||defined(_WIN32); Linux branch verbatim; #elif defined(_WIN32) with <windows.h> (guarded WIN32_LEAN_AND_MEAN+NOMINMAX) + <cuda.h> + CUDAAPI on the 3 fn-ptr typedefs (cuGraphKernelNodeGetParams_v2, cuGraphExecKernelNodeSetParams_v2, cuFuncGetParamInfo) + LoadLibraryA('nvcuda.dll') + GetProcAddress; flip the 6 guards to #if !defined(__linux__) && !defined(_WIN32); fix any /W4 warnings in newly-compiled Windows graph blocks with zero Linux change. (b) drafting.py: recognize HydraGen v2 binaries (e.g. _MARK_HYDRAGEN = b'hydragen v2 serve' in _read_form -> HydraGen-aware form / FORM_FILE + clean apply() passthrough): NEVER strip --draft dflash2/--draft-model/--draft-vocab/--spec/--draft-conf, NEVER inject legacy --draft-fallback none (not accepted as valued flag by hydragen_v2_serve); legacy strata-engine behavior 100 pct unchanged. (c) server.py:1535-1536: when info draft_mode is not None, sync info['drafting_note'] from draft_mode (DFlash2 / off) so stale launcher notes never leak to /metrics. (d) core_test.cpp:1355,:1399 _WIN32-guarded std::filesystem::temp_directory_path()/'m2a-unit-park' + remove_all so --unit emits zero 'rm is not recognized' on Windows. (e) report-m6-windows.md: document Release+AVX2 configure flags (-DCMAKE_BUILD_TYPE=Release -DGGML_AVX=ON -DGGML_AVX2=ON) + append M6-Win2 verification packet.
GATES (worker local, offline, ZERO GPU load): W1-Rel clean MSVC 14.44 + CUDA 13.5 Release+AVX2 build in C:/DevOps/HydraGen/build-m6-win-rel (-G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_AVX=ON -DGGML_AVX2=ON -DSTRATA_WERROR=OFF -DSTRATA_BUILD_TESTS=OFF -DCUDA_ARCHITECTURES=86) targeting hydragen_v2_serve + hydragen_v2_core_test: 0 errors, 0 warnings across engine/src/hydragen/ TUs (log grep), zero strata_engine (dumpbin). W2-Py new unit tests: (i) drafting.apply() preserves --draft dflash2 --draft-model --draft-vocab --spec 4 without --draft-fallback on fake binary containing b'hydragen v2 serve'; (ii) legacy strata-engine without --draft-fallback still FORM_NONE; (iii) server.py clears stale drafting_note when INFO draft_mode=dflash2 or none; run serve + strata_control drafting suites, zero regressions vs M6 Phase-A baseline. W3-Linux-Parity: diff audit every C++ change strictly _WIN32-guarded or warning-clean zero Linux semantic delta. Then push to origin, worker released cleanly, report commit SHA + exact exe paths + SHA256s in build-m6-win-rel + W1-Rel/W2-Py/W3 results so Architect runs the live re-benchmark (DEC_GRAPH captures>0, SPEC_GRAPH captures>0, pingpong non-serial, native drafting.py DFlash2 launch). Counter 293.

<!-- entry:end -->

---

<!-- entry:start id=entry-442 label=§442 -->
<a id="entry-442"></a>
## §442 — M6-Win (§358) CLOSED

Architect ACCEPTS stage COMPLETE on feat/m6-v010-release-357 @ 13cf4f4a; W2 ruled PASS-with-disclosure; Windows unit smoke folds into M6-B1 on ms01; worker released; feat branch stays unmerged; stand by for OWNER GO on Phase B (B1-B3) once ms01 hardware repaired

ARCHITECT RULINGS (on §441 review board): (1) W2 banner sub-gate ACCEPTED as PASS-with-disclosure - worker 100 pct right to refuse --version under the Linux-parity invariant; verified serve.exe loads all Windows/CUDA DLLs, enters main, parses args, exits clean rc=2 'ERR --pack and --native are required'; cross-platform --version DEFERRED to v0.2.0. (2) Windows core_test --unit smoke: primary unit/suite certification FOLDED into M6-B1 on ms01 (authoritative Linux release gate); Windows --unit recorded as OPTIONAL idle-GPU smoke on this box only when 127.0.0.1:8080 is not holding ~23 GiB - never disrupt the local backend to chase a unit test.
FINAL GATE STATE: W1 PASS per §440 (150/150 edges, zero errors, zero warnings across engine/{include,src}/hydragen/* TUs, 433 out-of-scope legacy warnings verbatim in report §3, zero strata_engine by build-graph + dumpbin); W2 PASS-with-disclosure (launchability verified, VRAM guardrail respected); W3 PASS (13 files +400/-80 authorized, forbidden grep 0, strictly _WIN32-guarded or warning-only incl two C4473 printf fixes in core_test, Python 6/13/8 OK).
STATE AFTER CLOSE: feat/m6-v010-release-357 unmerged at 13cf4f4a (hydragen-v2 untouched at af06395f); worker chain ctx_49bb6a99fad3 -> ctx_3daced16948d -> ctx_93d4bcc02cc2 released (all succeeded; Orca auto-continuations of the same terminal, no foreign dispatch); build tree C:/DevOps/HydraGen/build-m6-win retained (untracked) for reuse; worktree m6 retained. Phase B (M6-B1/B2/B3 per §438) HELD until owner confirms ms01 hardware repaired. Counter 292.

<!-- entry:end -->

---

<!-- entry:start id=entry-441 label=§441 -->
<a id="entry-441"></a>
## §441 — M6-Win (§358) FINAL PACKET at feat/m6-v010-release-357 tip 13cf4f4a (4 commits on 23bee451)

W1 PASS per §440, W2 PARTIAL with two disclosures, W3 GREEN; coordination origin verification CLEAN; HOLD for Architect review; zero ms01 contact throughout

COORDINATION VERIFICATION: 4 commits (df0318b3 _WIN32 shims -> 0df10fa2 /W4 warning-clean pass -> 319b3003 last three sites -> 13cf4f4a report); 13 files +400/-80 ALL in authorized scope (engine/CMakeLists.txt if(MSVC)-gated + engine/{include,src}/hydragen/* + report); forbidden grep 0.
W1 (amended §440): clean rebuild 150/150 edges zero errors; hydragen_v2_core.lib + hydragen_v2_serve.exe + hydragen_v2_core_test.exe built in C:/DevOps/HydraGen/build-m6-win; zero-warning proof grep over hydragen/ TUs = 0 (errors 0; total warning C = 433 all out-of-scope); out-of-scope inventory verbatim in report §3 (46 unique sites: expert.hpp C4244/C4324, pool.hpp C4324, ngram C4244/C4458, fused_gr.cu/i8_expert.cuh/verify_kernels.cu/expert_source.cpp C4127, six .cu C4244, C4100 x2, ple.cu C4189, tq_avx2.cpp C4068 (unicode comment), iq_kernels.cu C4459, sampler.cu C4702 + C4211 nvcc-stub class 243 occ/162 lines); ZERO strata_engine dependency (no reference in build statements, lib not produced, dumpbin /dependents = cublas64_13/KERNEL32/ADVAPI32/MSVCP140D/VCRUNTIME*/ucrtbased only).
W2 PARTIAL: (a) hydragen_v2_serve.exe has NO --help/--version (unknown flags -> o.ignored; 0.1.0 banner prints only after model open = after GPU load); verbatim './hydragen_v2_serve.exe --version' -> 'ERR --pack and --native are required' exit 2; adding the flag would change Linux-visible behavior (parity invariant) so DISCLOSED not patched - banner sub-gate unsatisfiable as written, Architect ruling owed. (b) core_test --unit SKIPPED: nvidia-smi memory.free 1188 MiB < 2 GiB gate (hermes backend holds ~23 GiB) - LOCAL-GPU SAFETY LAW honored, nothing evicted; hydragen_v2_core_unit ctest label registered for a later idle-backend run.
W3 GREEN: every C++ edit _WIN32-guarded or warning-only identical values; CMake if(MSVC)-gated; Python 3.12.10 suites test_hg_env 6 OK, test_monitor 13 OK, test_prometheus 8 OK.
DEVIATIONS BANKED: serve --help/--version absent (see W2a); unit smoke VRAM-gated; build type Debug (project default, same as M6-A3 harness); 278 ctest labels registered (pack arena-load + iq_parity not registered on this box); two latent printf argument bugs in core_test fixed under C4473 (test-only output text); vcvars64 benign vswhere line from bash-spawned cmd. Worker ctx_49bb6a99fad3 HOLD for Architect review; no merge, no tag; ms01 Phase B stays gated on hardware repair. Counter 291.

<!-- entry:end -->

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

[Jump to latest (#290)](page-01.md#entry-290) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-05.md) · **Page 6 of 12** · [Next ›](page-07.md) · [Last »](page-12.md)
