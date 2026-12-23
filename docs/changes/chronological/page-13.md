# HydraGen Change Log — Oldest First (Chronological) (Page 13 of 13)

> Entries on this page: **1** (`§598 → §598`)

[Jump to latest (§598)](../newest/page-01.md#entry-598) · [Switch to Newest first](../newest/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-12.md) · **Page 13 of 13** · Next › · Last »

---

<!-- entry:start id=entry-598 label=§598 -->
<a id="entry-598"></a>
## §598 — 2026-12-23, HYDRAGEN v0.3.0 RELEASED, TAGGED & DEPLOYED LIVE ON ms01:8080: M10->M12 modular adapters + M11-C two-threshold HybridDrafterAdapter + Adaptive BasinKV merged (d3aa7da3), tagged v0.3.0, and upgraded via ./update.sh (Architect handoff msg_bf054d3898b8)

Completed Stage M11-C Phase 2b surgical two-threshold consensus fixup (1b80c16b6f9c9df9c7e6d6916306ff6e222ef494: Tier 1 fast-skip at match_len >= HG_HYBRID_NGRAM_SKIP_MIN=8, Tier 2 async neural first-token consensus for 3 <= match_len < 8, Tier 3 pure neural; docs receipt commit 9a22d822f7fc1d706784695504501ed2a498ce70, 0 code bytes changed), re-gated on Windows W1-Rel (hydragen_serve.exe MD5 F37CBBA6AE350AA8E2BC2051DDBA03F4 / SHA256 D7AE3E35D70E29FB16F8C1770B017DEE2F46C9874D3257BBDED2A39BA5C69793, hydragen_v2_core_test.exe MD5 DC5328D273B7C5DB480EAB4E1ECDC27E, BUILD_RC=0, 0 warnings, dumpbin nvcuda.dll=0 & strata_engine=0, RTX 3090 --unit UNIT_RC=0) and certified on ONE frozen ms01 T=16 binary (hydragen_serve MD5 84dd9adbeaa264fec03dea6b5827a884 / SHA256 9e2d1e33df004cde27d584ff309e1698234048ffa43af4ee2b3d47dc2a104a5f, hydragen_v2_core_test MD5 fc04a1174aa26220b4cc3b077c2e1cd2, STRATA_WINDOW_MAX_T=16, RES_VERIFY unset): Stage 1 PASS (2x --unit R1=R2=0, Gate 1 G1_RC=0 280 tests exact {cuda_spill_guard, ple_parity}, Gate 2 8/8 exact banks 8c14097c/5994c3dc, basinkv 16384/24576 mode=adaptive); Stage 2A PASS 3/3 (json_refactor & mixed_edit_prose byte-exact vs none at +66.9%/+71.0%, S2 novel_prose HG_COMMIT_GRAPH=0==1 byte-exact 9aff2c2c with 77 replays); Stage 2B PASS (Qwen3.8-Flash-Next --spec 6: json_refactor hybrid 105.6 tok/s +99.2% vs none / +15.0% vs dflash2 91.8; cpp_lru_cache hybrid 88.5 tok/s +68.9% vs none / +80.2% vs ngram 49.1 / -0.8% vs dflash2 89.2; novel_prose hybrid 46.4 tok/s +0.4% vs dflash2 46.2 with false-positive ngram hijacks slashed 97.0% 134->4; C=4 4/4 HTTP 200, 0 leaks); Stage 3 PASS (--drafter auto -> hybrid on Flash-Next 16384/24576, -> ngram 0 MiB 197.8 tok/s on Qwen3.6 20800/31168, and graceful 0 MiB ngram fallback on mismatched DF2P pack 159.4 tok/s). Stage 4: merged feat/v030-hybrid-release --no-ff onto origin/main @ d3aa7da3e986c3290641f316a11c91e4edbfa2ff, created & pushed annotated tag v0.3.0, fast-forwarded ms01 ~/hydragen-sync180 to v0.3.0, removed /var/tmp/hydragen-v030 & temp logs, archived C:/DevOps/HydraGen-archive/598-prune/v030-release-598.bundle (34,938 B, verify OK), and pruned v030 worktree + feat/v030-hybrid-release. Stage 5: dogfooded ./update.sh in /home/thirteenthd/hydragen on ms01 (00746f0b -> v0.3.0 d3aa7da3, STRATA_WINDOW_MAX_T=16, build-release/hydragen_serve MD5 b9025112924ef8dfd72cdfb1cc536d7b / SHA256 9c3e5c1111813e12b42e35bb5dd4744b2205f3b2724b40f6baaba7ccd80701e5) and verified live production :8080: hydragen.service active & enabled, /health 200 OK, /v1/models context_length=131072, /metrics engine=0.3.0 / hydragen.version=0.3.0 / park_disk.enabled=true / conversation_cache.enabled=true / basinkv mode=adaptive (hot_tok=16384, spill_after=24576), live chat completion 200 OK (1.104 s), 0 journal errors, RES_VERIFY unset in both PIDs, bench.lock FREE, 260.00 W clamp intact, df / 47% (50G free). HydraGen v0.3.0 RELEASE COMPLETE. Counter 446.

<!-- entry:end -->

---

[Jump to latest (§598)](../newest/page-01.md#entry-598) · [Switch to Newest first](../newest/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-12.md) · **Page 13 of 13** · Next › · Last »
