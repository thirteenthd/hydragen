# HydraGen Change Log — Newest First (Page 1 of 13)

> Entries on this page: **25** (`§598 → §574`)

[Jump to latest (§598)](page-01.md#entry-598) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
« First · ‹ Prev · **Page 1 of 13** · [Next ›](page-02.md) · [Last »](page-13.md)

---

<!-- entry:start id=entry-598 label=§598 -->
<a id="entry-598"></a>
## §598 — 2026-12-23, HYDRAGEN v0.3.0 RELEASED, TAGGED & DEPLOYED LIVE ON ms01:8080: M10->M12 modular adapters + M11-C two-threshold HybridDrafterAdapter + Adaptive BasinKV merged (d3aa7da3), tagged v0.3.0, and upgraded via ./update.sh (Architect handoff msg_bf054d3898b8)

Completed Stage M11-C Phase 2b surgical two-threshold consensus fixup (1b80c16b6f9c9df9c7e6d6916306ff6e222ef494: Tier 1 fast-skip at match_len >= HG_HYBRID_NGRAM_SKIP_MIN=8, Tier 2 async neural first-token consensus for 3 <= match_len < 8, Tier 3 pure neural; docs receipt commit 9a22d822f7fc1d706784695504501ed2a498ce70, 0 code bytes changed), re-gated on Windows W1-Rel (hydragen_serve.exe MD5 F37CBBA6AE350AA8E2BC2051DDBA03F4 / SHA256 D7AE3E35D70E29FB16F8C1770B017DEE2F46C9874D3257BBDED2A39BA5C69793, hydragen_v2_core_test.exe MD5 DC5328D273B7C5DB480EAB4E1ECDC27E, BUILD_RC=0, 0 warnings, dumpbin nvcuda.dll=0 & strata_engine=0, RTX 3090 --unit UNIT_RC=0) and certified on ONE frozen ms01 T=16 binary (hydragen_serve MD5 84dd9adbeaa264fec03dea6b5827a884 / SHA256 9e2d1e33df004cde27d584ff309e1698234048ffa43af4ee2b3d47dc2a104a5f, hydragen_v2_core_test MD5 fc04a1174aa26220b4cc3b077c2e1cd2, STRATA_WINDOW_MAX_T=16, RES_VERIFY unset): Stage 1 PASS (2x --unit R1=R2=0, Gate 1 G1_RC=0 280 tests exact {cuda_spill_guard, ple_parity}, Gate 2 8/8 exact banks 8c14097c/5994c3dc, basinkv 16384/24576 mode=adaptive); Stage 2A PASS 3/3 (json_refactor & mixed_edit_prose byte-exact vs none at +66.9%/+71.0%, S2 novel_prose HG_COMMIT_GRAPH=0==1 byte-exact 9aff2c2c with 77 replays); Stage 2B PASS (Qwen3.8-Flash-Next --spec 6: json_refactor hybrid 105.6 tok/s +99.2% vs none / +15.0% vs dflash2 91.8; cpp_lru_cache hybrid 88.5 tok/s +68.9% vs none / +80.2% vs ngram 49.1 / -0.8% vs dflash2 89.2; novel_prose hybrid 46.4 tok/s +0.4% vs dflash2 46.2 with false-positive ngram hijacks slashed 97.0% 134->4; C=4 4/4 HTTP 200, 0 leaks); Stage 3 PASS (--drafter auto -> hybrid on Flash-Next 16384/24576, -> ngram 0 MiB 197.8 tok/s on Qwen3.6 20800/31168, and graceful 0 MiB ngram fallback on mismatched DF2P pack 159.4 tok/s). Stage 4: merged feat/v030-hybrid-release --no-ff onto origin/main @ d3aa7da3e986c3290641f316a11c91e4edbfa2ff, created & pushed annotated tag v0.3.0, fast-forwarded ms01 ~/hydragen-sync180 to v0.3.0, removed /var/tmp/hydragen-v030 & temp logs, archived C:/DevOps/HydraGen-archive/598-prune/v030-release-598.bundle (34,938 B, verify OK), and pruned v030 worktree + feat/v030-hybrid-release. Stage 5: dogfooded ./update.sh in /home/thirteenthd/hydragen on ms01 (00746f0b -> v0.3.0 d3aa7da3, STRATA_WINDOW_MAX_T=16, build-release/hydragen_serve MD5 b9025112924ef8dfd72cdfb1cc536d7b / SHA256 9c3e5c1111813e12b42e35bb5dd4744b2205f3b2724b40f6baaba7ccd80701e5) and verified live production :8080: hydragen.service active & enabled, /health 200 OK, /v1/models context_length=131072, /metrics engine=0.3.0 / hydragen.version=0.3.0 / park_disk.enabled=true / conversation_cache.enabled=true / basinkv mode=adaptive (hot_tok=16384, spill_after=24576), live chat completion 200 OK (1.104 s), 0 journal errors, RES_VERIFY unset in both PIDs, bench.lock FREE, 260.00 W clamp intact, df / 47% (50G free). HydraGen v0.3.0 RELEASE COMPLETE. Counter 446.

<!-- entry:end -->

---

<!-- entry:start id=entry-597 label=§597 -->
<a id="entry-597"></a>
## §597 — 2026-12-23, v0.3.0 RC PHASE 1 COMPLETE & GATED OFFLINE ON WINDOWS: M11-C HybridDrafterAdapter (--drafter hybrid|auto) + Adaptive Byte-Budget BasinKV + HYDRAGEN_VERSION 0.3.0 cut pushed on feat/v030-hybrid-release — HOLD for Architect RC review

Completed final v0.3.0 pre-release & RC stage Phase 1 offline as 3 clean stacked commits on origin/feat/v030-hybrid-release (cut from post-M12 main @ 55d30d40, ZERO ms01 touches): Commit 1 81c5cfc5 (M11-C: CUDA-header-free tiered HybridDrafterAdapter composing NgramSuffixAdapter + optional Dflash2Adapter, NgramSuffixAdapter::last_match_len, transcript-before-overlap fix in run_spec_window & run_spec_window_multi, --drafter hybrid|auto with graceful 0 B VRAM fallback on geometry mismatch, drafting.py & server.py wiring; 10 files +473/-16); Commit 2 5b259035 (Adaptive Byte-Budget BasinKV: pure resolve_basinkv_thresholds scaled by VRAM tier 12/16/24+ GB & logical KV page size with exact 16,384/24,576 on 12 GB Flash-Next and mode=adaptive|explicit logging; 2 files +70/-4); Commit 3 (HYDRAGEN_VERSION 0.2.2 -> 0.3.0 cut with STRATA_VERSION 0.1.60 untouched, updated README/ARCHITECTURE/TUNING/BENCHMARKS/v030-modular-architecture, [v030 hybrid_and_basinkv] C++ unit suite, engine/serve/test_v030_hybrid_release.py, docs/reports/report-v030-release.md). Untouched core & legacy diff vs 55d30d40 (composition.cpp, bulk_prefill.cpp, step_executor.cpp, generate.cpp, verify.cpp, q36_*) = 0 lines. Windows W1-Rel (C:/DevOps/HydraGen/build-v030-win-rel, MSVC 19.44.35229.0, CUDA 13.5.37, sm_86): BUILD_RC=0, 0 warnings in all touched production TUs, dumpbin nvcuda.dll=0 & strata_engine=0, hydragen_serve.exe MD5 9AE109FA7FC601E8790F6B6B09386C48, hydragen_v2_core_test.exe MD5 D2B4FF554796046564763DF76C4AE23F. Local RTX 3090 --unit: UNIT_RC=0 (0 failures) proving HYDRAGEN_VERSION=="0.3.0", adaptive BasinKV exact across 12/16/24/48 GB + 4x QSA + explicit overrides, --drafter auto 0 B VRAM fallback on mismatched DF2P pack, and HybridDrafterAdapter 0.000e+00 greedy 32/32 on both Qwen3.6 (ngram_r=6 neural_r=9 ctx_sync=6) and Qwen4 (ngram_r=5 neural_r=7 ctx_sync=5) with 0 leaks. Python suites: 47/47 targeted engine/serve (test_v030_hybrid_release.py 6/6) + 175/175 bench/agentic/tests PASS. Holding on origin/feat/v030-hybrid-release for Architect RC line-by-line review before Phase 2 live ms01 T=16 gate + v0.3.0 tag + ./update.sh production redeploy (msg_7c75f01d49f1). Counter 445.

<!-- entry:end -->

---

<!-- entry:start id=entry-596 label=§596 -->
<a id="entry-596"></a>
## §596 — 2026-12-23, MILESTONE M12 COMPLETE: Stage M12 merged --no-ff to main (55d30d40), lane pruned, and final v0.3.0 RC stage (M11-C HybridDrafter + Adaptive BasinKV + v0.3.0 cut) kicked off (Architect handoff msg_7c75f01d49f1)

Merged origin/feat/m12-loop-lora-v030 (efa0016572a1f8a2fc147db30c74de7d875b17f1, code pin 4c9d08876b8af869bfe04ea1b266f4e2da090084, Linux T=16 hydragen_serve MD5 44827a183aef1356e323731f6d15cf06, Win W1-Rel MD5 400e451fcc3e6b04eaa08487bc9ebed3) --no-ff onto main @ 55d30d40e3e99d37191a8b8a3126f32f9f76f256 and pushed origin/main (no release tag yet — v0.3.0 tags after the final M11-C + Adaptive BasinKV RC stage). Fast-forwarded ms01 ~/hydragen-sync180 to 55d30d40 and removed /var/tmp/hydragen-m12 + /var/tmp/m12*logs* (df / 47% / 50G free; Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf 22G retained; hydragen.service inactive & untouched at v0.2.2 00746f0b). Archived feat/m12-loop-lora-v030 to C:/DevOps/HydraGen-archive/596-prune/m12-loop-lora-596.bundle (64,251 B, git bundle verify OK) and pruned m12 worktree + local/origin branch. Banked single-launch fused A+B & QKV-batched Multi-LoRA kernels into doc/designs/v040-throughput-latency-roadmap.md (M15). Cut feat/v030-hybrid-release from 55d30d40 in worktree C:/DevOps/HydraGen/v030 for final v0.3.0 RC Phase 1 offline implementation (M11-C HybridDrafterAdapter --drafter hybrid|auto, Adaptive Byte-Budget BasinKV thresholds, HYDRAGEN_VERSION 0.3.0 bump & docs, ZERO ms01 touches during Phase 1). Counter 444.

<!-- entry:end -->

---

<!-- entry:start id=entry-595 label=§595 -->
<a id="entry-595"></a>
## §595 — 2026-12-23, MILESTONE M12 PHASE 2B CERTIFIED ON ms01 T=16: 100% bit-exact base row (incl. shexp), Gate 1/2/Stage 2/3.1/3.3/3.4 PASS, Stage 3.2 Ampere launch-floor characterized (4c9d0887, HOLD for merge GO)

Completed Stage M12 Phase 2 + Phase 2b surgical fixup (4c9d08876b8af869bfe04ea1b266f4e2da090084, report appended on origin/feat/m12-loop-lora-v030; includes Phase 1b hygiene 9196ce76, server.py lora=<name> + BCO forwarding 5106fb78, and Phase 2b split shared-expert bit-exactness + transposed coalesced B_T & vectorized k_lora_a/k_lora_b 4c9d0887). Windows W1-Rel re-gate (4c9d0887): BUILD_RC=0, 0 new warnings, dumpbin nvcuda.dll=0 & strata_engine=0, hydragen_serve.exe MD5 400e451fcc3e6b04eaa08487bc9ebed3, hydragen_v2_core_test.exe MD5 77092298a1ee2b352380d3442df261a9, RTX 3090 --unit UNIT_RC=0 (0 failures, incl. T=3 mixed [base,lora1,lora2] split-shexp 0.000e+00 base-row check), test_m12_loop_lora.py 5/5 OK. Live ms01 T=16 certification on ONE frozen canonical binary (/var/tmp/hydragen-m12/build-m12-tests, STRATA_WINDOW_MAX_T=16 asserted, boot_id ea653ca2-4f60-4d21-9244-87ba70c4d001, 260.00 W clamp intact, RES_VERIFY unset on every boot, hydragen_serve MD5 44827a183aef1356e323731f6d15cf06, hydragen_v2_core_test MD5 46c38093aaa62d189c69875c1ba6d13f, md5_before==md5_after): Stage 1 PASS (2x --unit R1=R2=0; Gate 1 G1_RC=0 280 tests exact {cuda_spill_guard, ple_parity}; Gate 2 8/8 exact banks 8c14097c/5994c3dc; Phase 2 zero-tax C=1 50.3 tok/s +1.02% & C=4 Ping-Pong 66.31 fleet_tps, 0 B LoRA scratch); Stage 2 PASS (M12-A --loop-schedule 0..15:1,16..19:2,20..39:1 on Qwen3.6-35B-A3B: phys=40 visits=44, 4401 visit-weighted slots, HG_RES_ASYNC=0 exact 76f07eace55bef14..., C=4 Ping-Pong 4/4 HTTP 200, 0 leaks); Stage 3.1 PASS 100% BIT-EXACT (HG_RES_ASYNC=0 fresh boots with full 250-pair incl. ffn_*_shexp: no_lora == base == omit 136de37e840670341c328d5c17b01bf69d84de3a0e74e034b518e44e30240263; lora1 cc16e370... & lora2 6b0c2669... finite & distinct); Stage 3.2 characterized on fast 100.2 tok/s (9.98 ms/tok) Qwen3.6 (130-pair Attn+GDN: base 99.1 vs lora1 93.8 = +5.35% / +0.57 ms/tok = 2.19 us/launch Ampere inter-kernel graph floor across 260 launches, 0 graph breaks; 250-pair full-dense incl. 120 eager shexp: base 97.7 vs lora1 88.9 = +9.01% / +1.01 ms/tok, 0 repatch failures/spin-wait nodes; <3% already on 20 ms/tok models or 40-pair attention LoRA, single-launch fused A+B / QKV-batched LoRA noted for v0.4.0); Stage 3.3 PASS (C=4 mixed [base,lora1,lora2,lora1] Ping-Pong 4/4 HTTP 200, prefix-cache isolation T2a lora1 HIT 1344 vs T2b lora2 0 & T2c base 0, 0 leaks); Stage 3.4 PASS (composed --loop-schedule + --visit-lora visit_overrides=8, 0 graph breaks, 0 leaks). ms01 clean & lock-free. Holding on origin/feat/m12-loop-lora-v030 for Architect Phase 2b sign-off and --no-ff merge GO (msg_75ce8353a5fd). Counter 443.

<!-- entry:end -->

---

<!-- entry:start id=entry-594 label=§594 -->
<a id="entry-594"></a>
## §594 — 2026-12-23, MILESTONE M12 PHASE 1 COMPLETE & GATED OFFLINE ON WINDOWS: M12-A (ILayerSchedule) + M12-B (ILoraAdapter / GpuLoraAdapter) pushed on feat/m12-loop-lora-v030 (d1a78e71) — HOLD for Architect line-by-line review

Completed Milestone M12 (M12-A ILayerSchedule + M12-B pluggable multi-LoRA & per-visit GPU LoRA) Phase 1 offline as 3 clean stacked commits on origin/feat/m12-loop-lora-v030 (cut from post-M11 main @ 0bff5e3a, ZERO ms01 touches): Commit 1 ea76182d (M12-A: ILayerSchedule LinearSchedule + LoopedCoreSchedule, --layer-schedule / HG_LAYER_SCHEDULE, single-pin ExpertCache + visit_count weighted slots/ResidencyService, logical-visit KV/GDN/PLE indexing, Catch #1 QSA rollback visit map, Catch #2 kTeleMaxLayers=256 + dynamic pf_stage_slots, schedule-salted PrefixRadixIndex/StateIO/CoalesceSeg; 13 files +570/-178); Commit 2 eabc2699 (M12-B: CUDA-header-free ILoraAdapter/GpuLoraAdapter, GGUF F32/F16/BF16 loader, pure CUDA zero-cuBLAS/zero-sync lora_kernels.cu, --lora/--visit-lora/HG_VISIT_LORA/lora=<name>, Catch #3 fixed-address win_lora_ids_dev_ single-graph §337/§344 mixed-LoRA replay, Catch #4 kAttnGate LoRA before z_spec_, Catch #5 dedicated sh_stream_ lora_sh_tmp_dev_/p.lora_sh_tmp, Catch #6 hook_b ping-pong LoRA wiring, post-routing GPU MoE LoRA, Catch #7 CoalesceSeg::prefix_seed isolation, 0 B scratch when OFF; 8 files +1574/-17); Commit 3 d1a78e71 ([m12 loop_lora] GPU/CPU unit suite, engine/serve/test_m12_loop_lora.py, docs/reports/report-m12-loop-lora.md; 3 files +1337/-1). Legacy & untouched core diff (generate.cpp, verify.cpp, q36_engine.cu, q36_kernels.cuh, vram_pool.*, basin_kv.*, step_executor.*) = 0 lines. Windows W1-Rel (C:/DevOps/HydraGen/build-m12-win-rel, MSVC 14.44.35207, CUDA 13.5, sm_86): BUILD_RC=0, 0 new warnings in M12 production TUs, dumpbin nvcuda.dll=0 & strata_engine=0, hydragen_serve.exe MD5 7137a75a6cbf6b67b2d0c36e9f8d8ff7 / SHA256 763f0b59883f4a989fe89c11ae9cb2884e90a4efc327ae9dad9829459f82917b, hydragen_v2_core_test.exe MD5 5a8233c8735d8bf62cc4cf33a25b53e8 / SHA256 cece634989023541da8d78350ccbcc4b76c04c695711d248b4a17f3f68c73855. Local RTX 3090 --unit: UNIT_RC=0 (0 failures) proving 0.000e+00 LoopedCoreSchedule vs explicit 16L unrolled on Qwen3.6 + Qwen4 (decode §337 graph, bulk_prefill 70 tok, spec verify + S2 rollback), single-pin ExpertCache + visit_count weighted slots, single-LoRA vs FP32 CPU ref, Multi-LoRA T=3 single-graph (captures=+1, 0 eager fallbacks, 0 wait nodes), Catch #4 0.000e+00, GGUF loader F32/F16/BF16 round-trip 0.000e+00, prefix/coalesce isolation, and composed LoopedCore + Visit-LoRA 0.000e+00 with 0 leaks. Python suites: M10-M12 + v0.2.1 contract suite 14/14 PASS, bench/agentic/tests 175/175 PASS, zero M12 regressions. Holding on feat/m12-loop-lora-v030 @ d1a78e71 for Architect line-by-line review + Phase 2 ms01 T=16 GO (msg_38aa7432f8ab). Counter 442.

<!-- entry:end -->

---

<!-- entry:start id=entry-593 label=§593 -->
<a id="entry-593"></a>
## §593 — 2026-12-23, MILESTONE M11 COMPLETE: Stage M11 merged --no-ff to main (0bff5e3a), lane pruned, and Milestone M12 (M12-A + M12-B) kicked off (Architect handoff msg_38aa7432f8ab)

Merged origin/feat/m11-spec-adapter-v030 (1d72d800a318ffea91eb5749d9b1f5c29dcf2bba, code pin fa7ee185b19b6363a9914c3d80dcb1ac4a8f1091, Linux T=16 hydragen_serve MD5 2aacd6d230ec0f9dcec029290530d47d, Win W1-Rel MD5 161806BB6B8A7D281B8367A186F41382) --no-ff onto main @ 0bff5e3a95bc04daa41df4eed0a83dd9cf3bf904 and pushed origin/main (no release tag yet — v0.3.0 tags after M12). Fast-forwarded ms01 ~/hydragen-sync180 to 0bff5e3a and removed /var/tmp/hydragen-m11 (df / 47% / 50G free; /home/thirteenthd/.models_backup/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf 22,853,663,008 B retained; hydragen.service inactive & untouched at v0.2.2 00746f0b). Archived feat/m11-spec-adapter-v030 to C:/DevOps/HydraGen-archive/593-prune/m11-spec-adapter-593.bundle (52,416 B, git bundle verify OK) and pruned m11 worktree + local/origin branch. Milestone M11 (IDrafterAdapter, ISpecScheduler, Dflash2Adapter S1+S2, zero-VRAM NgramSuffixAdapter +58.6%..+141.8% up to 251.90 dec_tps on real Qwen3.6-35B-A3B with 0 MiB VRAM & 3/3 byte-exact parity) is COMPLETE. Cut feat/m12-loop-lora-v030 from 0bff5e3a (worktree C:/DevOps/HydraGen/m12) for Milestone M12 (M12-A ILayerSchedule + M12-B ILoraAdapter) Phase 1 offline implementation. Counter 441.

<!-- entry:end -->

---

<!-- entry:start id=entry-592 label=§592 -->
<a id="entry-592"></a>
## §592 — 2026-12-23, v0.3.0 Stage M11 (M11-A + M11-B) Phase 2 live ms01 T=16 Stages 1-3 FULL PASS — HOLD for Architect merge GO

Executed Stage M11 Phase 2 live verification on ms01 (boot-id ea653ca2-4f60-4d21-9244-87ba70c4d001, 260.00 W read-only clamp intact, hydragen.service inactive & untouched at v0.2.2 00746f0b, RES_VERIFY unset in /proc/*/environ on every boot, /var/tmp/bench.lock free on exit) on ONE frozen canonical T=16 binary (/var/tmp/hydragen-m11/build-m11-tests, STRATA_WINDOW_MAX_T:STRING=16 asserted, hydragen_serve MD5 2aacd6d230ec0f9dcec029290530d47d / SHA256 74062ce7..., hydragen_v2_core_test MD5 30c2b3282defab37ac5cd8477d4fe262; 1-line GCC 15.2 #include <cstring> fix in dflash2_adapter.cpp committed on origin/feat/m11-spec-adapter-v030 and re-gated on Windows W1-Rel BUILD_RC=0 / 0 warnings / UNIT_RC=0 / hydragen_serve.exe MD5 161806BB6B8A7D281B8367A186F41382). (1) Stage 1 PASS: Gate 1 G1_RC=0 (280 tests, slow_kernel=16, unlabeled=0, exact {cuda_spill_guard, ple_parity}); 2x --unit R1=R2=0 DIFF_LINES=0 ([m11 spec_adapter] 0.000e+00 on sm_86); Gate 2 8/8 SPEC-OFF PASS exact 8c14097c/5994c3dc banks, tap_bytes=0, 0 leaks/refusals. (2) Stage 2 Live Dflash2Adapter (M11-A) on Qwen3.8-Flash-Next PASS: 12 GB S1 tier rule verified (unset -> head=native 417 MiB; explicit --draft-vocab -> head=vocab 592 MiB); §538 S2 deterministic parity HG_RES_ASYNC=0 3/3 byte-exact (88e9ca6d/cd8b3c1c/74d6109b, spec_commit_graph_replays 94 vs 0, wait_nodes=0, 0 leaks); C=1 3-rep median dec_tps Arm A none 49.79 -> Arm B S1=0/S2=0 74.12 (+48.9%, mean_acc=4.39) -> Arm C S1=1/S2=1 71.83 (+44.3%, mean_acc=4.23, empirically confirming S1 opt-in on 12 GB GPUs where +175 MiB trims hot expert slots); C=4 coexistence 4/4 HTTP 200, 0 refusals/leaks. (3) Stage 3 Live Zero-VRAM NgramSuffixAdapter (M11-B, --drafter ngram --spec 6, vram=0 MiB, tap_bytes=0, draft_ms=0.00 ms/r) PASS on BOTH models: Qwen3.8-Flash-Next code_refactor 50.42->79.97 dec_tps (+58.6%), json_update 51.72->95.71 (+85.1%), mean_acc=5.18, S2 replays=227, turn_adopts=10, C=4 4/4 HTTP 200, 3/3 byte-exact parity (code 54865c28, json 6e772563, residency-pinned prose_nomatch 68e7721f with 23 rollbacks & 23 S2 replays); real published Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf (Direct --gguf) code_refactor 100.57->203.75 dec_tps (+102.6%), json_update 104.18->251.90 (+141.8%), mean_acc=5.18, S2 replays=227 (30-GDN SiLU live), turn_adopts=10 (t2=252.06 tok/s), C=4 4/4 HTTP 200, 3/3 byte-exact parity (code 54865c28, json 6e772563, residency-pinned prose_nomatch b30f668e with 17 rollbacks & 17 S2 replays), 0 leaks across all pools. Report appended and pushed on origin/feat/m11-spec-adapter-v030; holding for Architect final --no-ff merge GO to main ahead of Milestone M12. Counter 440.

<!-- entry:end -->

---

<!-- entry:start id=entry-591 label=§591 -->
<a id="entry-591"></a>
## §591 — 2026-12-23, v0.3.0 Stage M11 (M11-A + M11-B) Phase 1 offline implementation & Windows W1-Rel/RTX 3090/Python gates GREEN — HOLD for Architect line-by-line review

Implemented Stage M11 (M11-A1 + M11-A2 + M11-B) offline on origin/feat/m11-spec-adapter-v030 (cut from post-M10-B main @ f02a3c2c, worktree C:/DevOps/HydraGen/m11) as 3 clean stacked engine commits + Commit 4 verification/report: (1) 42d004b8 M11-A1: Catch A ensure_spec_snap guard on keep_dev (pb==0 0-leak on Qwen3.6), Catch B g.rms_eps + gdn_silu_gate + g.hc_dim() + tap_scratch_ hc>=1, M8 S2 GDN commit CUDA graph (hg_commit_graph_on() default ON + legacy HG_M8_COMMIT_GRAPH fallback, synchronous keep_dev upload per b7014a4c, 3*n_gdn_ nodes in bf16 / 2*n_gdn_ in fp32, 0 wait nodes, dbg11 error clear), and CUDA-free IDrafterAdapter / DrafterRegistry / ISpecScheduler (StaticKSpecScheduler + SpecPilotScheduler) refactoring hydragen_serve.cpp (--drafter/--draft alias, 0 B tap_bytes for token_only()); (2) d4a903ed M11-A2: Dflash2Adapter with pre-VRAM RuntimeGeometry validation (0 B VRAM refusal on N=2048 qwen35moe), Dflash2Drafter::bind_vocab re-bind/OOB/error-unwind hardening, and M8 S1 --draft-vocab auto-tier policy (resolve_draft_vocab_path: >=16 GB auto-discover, <16 GB opt-in, explicit none/0 override); (3) 43ca09c1 M11-B: zero-VRAM model-agnostic NgramSuffixAdapter (--drafter ngram, per-stream sliding transcript, O(LCP) multi-turn adoption across unbind/bind, longest-suffix 8..2 + LZ77 periodic extension, exact rollback, 0-match fallback) with 0 lines touched in composition.cpp/bulk_prefill.cpp/step_executor.cpp/hydragen_serve.cpp. Core-untouched 0 B diff verified across all 8 core modules & legacy pipeline files. Windows W1-Rel (build-m11-win-rel, MSVC 14.44, CUDA 13.5, T=16): BUILD_RC=0, 0 new warnings, dumpbin 0 nvcuda.dll / 0 strata_engine, hydragen_serve.exe MD5 1AE0D8EF6582B884DD4C0C30BEE05B6C, hydragen_v2_core_test.exe MD5 419A17D45801E933F689CE76698B25D3. Local RTX 3090 --unit UNIT_RC=0 (0 failures; [m11 spec_adapter] PASS across both qwen36_35b_a3b and qwen4_35b_a3b: S2 bf16 9 nodes / 0 wait / 0.000e+00 graph vs eager / Catch A 4 B, S2 fp32 0.000e+00 vs T=1 16/16 greedy, NgramSuffixAdapter e2e 40/40 greedy & 0.000e+00 max_logit_diff with 25/45 & 14/70 accepted, full+rollback+0-match, 0 B VRAM delta, 0 leaks). Windows Python suites: test_m11_spec_adapter 3/3 OK, targeted serve 45/45 OK, bench/agentic 175/175 OK, full engine/serve 1,579 tests exact parity vs main (NEW=[] GONE=[]). ZERO ms01 touches, local :8080 untouched. Report pushed at docs/reports/report-m11-spec-adapter.md; holding for Architect line-by-line review before Phase 2 live ms01 T=16 verification. Counter 439.

<!-- entry:end -->

---

<!-- entry:start id=entry-590 label=§590 -->
<a id="entry-590"></a>
## §590 — 2026-12-23, MILESTONE M10 COMPLETE: Stage M10-B merged --no-ff to main (f02a3c2c), lane pruned, and Stage M11 (M11-A + M11-B) kicked off (Architect handoff msg_0d45e8823f25)

Merged origin/feat/m10b-multimodel-v030 (08e74796acf2ed833ab695aafd9ce2b7e998744b, gated code pin c50ef7b411a156e8caac346299bbf473bfdb097a, Linux T=16 hydragen_serve MD5 78e7baafdcb65e064b4022de41e987e6, Win W1-Rel MD5 FA45E95FDAAE7F7CE2ECB6A22B08D48D) --no-ff onto main @ f02a3c2cd2863059d19665c6db614b89c10e01b6 and pushed origin/main (no release tag yet — v0.3.0 tags after M11 + M12). Fast-forwarded ms01 ~/hydragen-sync180 to f02a3c2c and removed /var/tmp/hydragen-m10b (df / 47% / 50G free; /home/thirteenthd/.models_backup/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf 22,853,663,008 B retained; hydragen.service inactive & untouched at v0.2.2 00746f0b). Archived feat/m10b-multimodel-v030 to C:/DevOps/HydraGen-archive/590-prune/m10b-multimodel-590.bundle (51,360 B, git bundle verify OK) and pruned m10b worktree + local/origin branch. Milestone M10 (M10-A + M10-B: IModelArchAdapter, RuntimeGeometry, Direct GGUF, StateIOService SSD-wear minimization, Qwen4-35B-A3B & real published Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf 5/5 byte-exact llama.cpp parity & 98.16 tok/s C=1 / 157.12 tok/s C=4 / 37.6K BasinKV) is COMPLETE. Cut feat/m11-spec-adapter-v030 from f02a3c2c (worktree C:/DevOps/HydraGen/m11) for Stage M11 (M11-A + M11-B) Phase 1 offline implementation. Counter 438.

<!-- entry:end -->

---

<!-- entry:start id=entry-292 label=#292 -->
<a id="entry-292"></a>
## C:\Users\thirt\AppData\Roaming\orca\chat-scratch\6ee0a2860a72ac6cb9ba27ad5ce6acb7\ledger_589.md

<!-- entry:end -->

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

[Jump to latest (§598)](page-01.md#entry-598) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
« First · ‹ Prev · **Page 1 of 13** · [Next ›](page-02.md) · [Last »](page-13.md)
