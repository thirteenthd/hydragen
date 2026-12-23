# HydraGen v0.3.0 — Stage M11 (`M11-A + M11-B`) Speculative Decoding Adapters & Schedulers Report

**Branch:** `feat/m11-spec-adapter-v030` (cut from post-M10-B `main @ f02a3c2cd2863059d19665c6db614b89c10e01b6`)
**Design spec:** `doc/designs/v030-modular-architecture.md` §2 (Stage M11-A + M11-B)
**Phase 1 Status:** COMPLETE & GATED OFFLINE ON WINDOWS (`W1-Rel` + RTX 3090 `--unit` + Python suites) — **HOLDING FOR ARCHITECT LINE-BY-LINE REVIEW** (ZERO `ms01` GPU/build touches during Phase 1)

---

## 1. Stacked Commit Map & Boundary Proofs

| # | Commit | Summary | Key Files |
|---|---|---|---|
| 1 | `42d004b8` | **M11-A1**: Multi-model spec verify/commit fixes (Catches A & B), M8 `S2` GDN commit CUDA graph (`HG_COMMIT_GRAPH` default ON + `HG_M8_COMMIT_GRAPH` fallback), and `IDrafterAdapter` / `DrafterRegistry` / `ISpecScheduler` (`StaticKSpecScheduler` + `SpecPilotScheduler`) core extraction | `hg_env.hpp`, `composition.{hpp,cpp}`, `drafter_adapter.{hpp,cpp}`, `dflash2_drafter.hpp`, `hydragen_serve.cpp`, `hydragen_v2.cmake` |
| 2 | `d4a903ed` | **M11-A2**: `Dflash2Adapter` with `RuntimeGeometry` pre-VRAM validation + M8 `D0`/`S1` `bind_vocab` hardening (clean re-bind, OOB refusal, error unwind) and `--draft-vocab` auto-tier policy (`>= 16 GB` auto-discover, `< 16 GB` opt-in, `"none"`/`"0"` override) | `dflash2_drafter.{hpp,cpp}`, `dflash2_adapter.{hpp,cpp}`, `drafter_adapter.cpp`, `hydragen_v2.cmake` |
| 3 | `43ca09c1` | **M11-B**: Zero-VRAM model-agnostic `NgramSuffixAdapter` (`--drafter ngram` / `--draft ngram`) | `ngram_suffix_adapter.{hpp,cpp}`, `drafter_adapter.cpp`, `hydragen_v2.cmake`, `engine/strata_control/drafting.py` |
| 4 | *(this commit)* | **M11 Phase 1 Verification**: `[m11 spec_adapter]` GPU/CPU unit suite, `test_m11_spec_adapter.py`, and Phase 1 report | `hydragen_v2_core_test.cpp`, `engine/serve/test_m11_spec_adapter.py`, `docs/reports/report-m11-spec-adapter.md` |

### Hard Architectural Law Proofs
- **Core-untouched (`0` bytes diff vs `main @ f02a3c2c`):** `vram_pool.*`, `paged_kv.*`, `residency_service.*`, `state_io_service.*`, `basin_kv.*`, `step_executor.*`, `generate.cpp`, `verify.cpp`, `q36_engine.cu`, `q36_kernels.cuh`.
- **M11-B Plug-In Boundary Proof (`git show --stat 43ca09c1`):** **`0` lines modified** in `composition.cpp`, `bulk_prefill.cpp`, `step_executor.cpp`, and `hydragen_serve.cpp`. Adding `NgramSuffixAdapter` touched only its own header/source (`ngram_suffix_adapter.{hpp,cpp}`), registry line in `drafter_adapter.cpp`, `hydragen_v2.cmake`, and Python `drafting.py` flag recognition.
- **CUDA-header-free contract:** `drafter_adapter.hpp`, `dflash2_adapter.hpp`, and `ngram_suffix_adapter.hpp` include zero CUDA headers; device pointers cross `IDrafterAdapter` strictly as opaque `const void*` / `void*`.
- **Zero-tax SPEC-OFF & Token-Only law:** When `--drafter`/`--draft` is unset or `none`, `E.drafter == nullptr`, `E.spec_sched == nullptr`, `enable_taps` is never called (`0 B` VRAM/RAM). When `drafter->taps().token_only()` is true (`NgramSuffixAdapter`), `enable_taps` and bulk-prefill host tap staging are bypassed (`tap_bytes == 0`, `vram_bytes == 0`).

---

## 2. Key Technical Highlights & Catches Resolved

1. **Catch A (`CompositionHook::ensure_spec_snap`, `composition.cpp:1271`):** Guarded on `if (c.keep_dev) return true;` instead of `if (c.ple_hist_snap) return true;`, and allocated `c.ple_hist_snap` only when `pb > 0`. On `Qwen35MoeAdapter` (`pb == 0`), `c.spec_snap_bytes` stays constant at `4 B` across repeated speculative windows with `0` leaks and a stable `c.keep_dev` address for `S2` commit graphs.
2. **Catch B (`CompositionHook::commit_speculative`, `execute_pre_body`, `enable_taps`):**
   - Replaced hardcoded `1e-6f` with `(float) g.rms_eps` and passed `model_->runtime_geometry().gdn_silu_gate` into `sk::gdn_step_norm_multi` (inside the shared `run_gdn_commit_pass` lambda used by both eager and `S2` graphed commit).
   - Replaced hardcoded `sk::NG_HC_DIM` at `commit_speculative` (`ple_history_advance`) and `execute_pre_body` (`ple_norm_snap_` copy) with `g.hc_dim()`.
   - Sized `tap_scratch_` in `enable_taps` with `(g.hc > 0 ? g.hc : 1) * g.n_embd * sizeof(float)`.
3. **M8 `S2` GDN Commit CUDA Graph (`hg_commit_graph_on()`, default ON):**
   - Pre-resolves `gdn_norm_w_[0..n_gdn_-1]` and (when `g.has_indexer()`) `qsa_knorm_w_[0..n_qsa_-1]` in `CompositionHook::open()`.
   - Preserves `b7014a4c`'s synchronous `cudaMemcpy(c.keep_dev, &n_keep, sizeof(int32_t), cudaMemcpyHostToDevice)` ahead of `cudaGraphLaunch(c.commit_graph[c.spec_k], s)` and clears sticky runtime errors (`(void) cudaGetLastError()`) after capture.
   - Captures `3 * n_gdn_` kernel nodes in production `gdn_bf16=true` mode (`108` on 36-GDN `Flash-Next`, `90` on 30-GDN `35B-A3B`, `9` on 3-GDN synthetic suite; `2 * n_gdn_` in `gdn_bf16=false`), `0` wait/spin nodes, destroyed cleanly in `free_spec_snap`.
   - `HG_COMMIT_GRAPH=0` (and legacy `HG_M8_COMMIT_GRAPH=0` when `HG_COMMIT_GRAPH` is unset) cleanly restores the eager commit loop.
4. **M8 `D0`/`S1` `Dflash2Adapter` & `--draft-vocab` Auto-Tier Policy:**
   - Pre-VRAM DF2P v1 header probe (`12 B + index_len`) validates `RuntimeGeometry` (`rg.n_embd == idx.N`, all `tap_layers < rg.n_layers`) before any VRAM allocation (`0 B` allocated on incompatible targets such as `N=2048` `qwen35moe`).
   - `Dflash2Drafter::bind_vocab` retains `native_head_w_` / `native_n_vocab_`, bounds-checks every token ID `< native_n_vocab_`, allocates replacement buffers before freeing old `dvocab_`/`dhead_`/`logits_`, and unwinds cleanly on error with accurate `vram_` tracking.
   - `resolve_draft_vocab_path(...)`: explicit `--draft-vocab` / `HG_DRAFT_VOCAB` always wins (`"none"` / `"0"` disables auto-tier even on `>= 16 GB`); when unset, `>= 15360 MiB` (`>= 16 GB`) auto-discovers `draft_vocab.bin` with graceful fallback to native head if absent/out-of-range, while `< 15360 MiB` (`12 GB`) stays OFF (opt-in) to preserve `ExpertCache` VRAM slots.
5. **M11-B `NgramSuffixAdapter`:**
   - Deterministic longest-suffix (`n_max=8..n_min=2`), most-recent occurrence search over per-stream sliding token transcripts (capped at `16,384` tokens), with LZ77 periodic extension, `1.0f` deterministic confidence scores, O(LCP) multi-turn adoption (both active-stream and across `unbind_stream` -> `bind_stream`), exact rollback truncation in `on_commit_rollback`, and clean `0`-proposal fallback on non-matching steps.

---

## 3. Phase 1 Offline Verification Receipts (Windows `W1-Rel` + RTX 3090 + Python)

### 3.1 Windows `W1-Rel` Build & Binary Hygiene
- **Build dir:** `C:\DevOps\HydraGen\build-m11-win-rel` (MSVC `14.44.35207`, CUDA `13.5`, Ninja, Release, `-DSTRATA_ENABLE_CUDA=ON -DHYDRAGEN_V2_KERNELS=ON -DSTRATA_BUILD_TESTS=ON -DSTRATA_WINDOW_MAX_T=16 -DCMAKE_CUDA_ARCHITECTURES=86-real -DGGML_AVX=ON -DGGML_AVX2=ON`)
- **Result:** `BUILD_RC=0`
- **Compiler warnings in owned/touched files:** **`0` new warnings** (`0` in `composition.cpp`, `drafter_adapter.*`, `dflash2_drafter.*`, `dflash2_adapter.*`, `ngram_suffix_adapter.*`, `hydragen_serve.cpp`; `0` new in `hydragen_v2_core_test.cpp`).
- **`dumpbin /dependents`:** PASS (`nvcuda.dll = 0`, `strata_engine = 0`) on both binaries.
- **Frozen Windows Binaries:**
  - `hydragen_serve.exe`: MD5 `1AE0D8EF6582B884DD4C0C30BEE05B6C`, SHA256 `B2C2DCAF28BE2962606ABDE5CEB48D0DAB5FB2E35DF7DAAAD6670B437D05BC2C`
  - `hydragen_v2_core_test.exe`: MD5 `419A17D45801E933F689CE76698B25D3`, SHA256 `0C671A02AABB4BC24F25602BE4D5013ACDDB5F891D0984524EFC0A546EF585B5`
- **Rig hygiene:** Local Windows `:8080` untouched; zero `ms01` touches.

### 3.2 Local RTX 3090 `hydragen_v2_core_test.exe --unit` (`UNIT_RC=0`, `0` failures)
```text
[m11 spec_adapter]
  qwen36_35b_a3b S2 commit_graph (bf16): cap=1 rep=4 nodes=9 wait=0 graph_vs_eager=0.000e+00 PASS
  qwen36_35b_a3b S2 commit_graph: cap=1 rep=4 nodes=6 wait=0 graph_vs_eager=0.000e+00 vs_t1=0.000e+00 greedy=16/16 PASS
  qwen36_35b_a3b NgramSuffixAdapter e2e: greedy=40/40 max_logit_diff=0.000e+00 spec_wins=12 acc=25/45 full=5 rb=7 zero_match=2 vram=0B PASS
  qwen4_35b_a3b S2 commit_graph (bf16): cap=1 rep=4 nodes=9 wait=0 graph_vs_eager=0.000e+00 PASS
  qwen4_35b_a3b S2 commit_graph: cap=1 rep=4 nodes=6 wait=0 graph_vs_eager=0.000e+00 vs_t1=0.000e+00 greedy=16/16 PASS
  qwen4_35b_a3b NgramSuffixAdapter e2e: greedy=40/40 max_logit_diff=0.000e+00 spec_wins=18 acc=14/70 full=1 rb=17 zero_match=7 vram=0B PASS
  ok  M11: DrafterRegistry, ISpecScheduler, Dflash2Adapter S1, S2 GDN commit graph (0.000e+00), and NgramSuffixAdapter e2e on Qwen3.6 + Qwen4 verified
== unit: PASS (0 failures) ==
```
*Note on `gdn_bf16=true` vs `gdn_bf16=false`:* In production `gdn_bf16=true` mode, `S2` commit graph captures `3 * n_gdn_` nodes (including `cvt_f32_to_bf16` in `gdn_state_out`) and matches the eager commit loop at **`0.000e+00`** across all `n_keep = 1..4` partial rollbacks; in `gdn_bf16=false` mode (no intermediate per-step BF16 state rounding between `T=1` and `T=4`), `S2` commit graph matches both eager AND `T=1` undrafted decode at **`0.000e+00`** (`16/16` greedy), and `NgramSuffixAdapter` matches `T=1` undrafted decode at **`0.000e+00`** (`40/40` greedy) on both `Qwen35MoeAdapter` (`qwen36_35b_a3b`) and `Qwen4ExpAdapter` (`qwen4_35b_a3b`) with `0 B` VRAM delta and `0` leaks.

### 3.3 Windows Python Suites
- `engine/serve/test_m11_spec_adapter.py`: **3/3 OK** (`--drafter`/`--draft` `ngram`/`dflash2`/`none` passthrough, `engine_info`, `INFO draft_mode=ngram` override).
- Targeted serve suites (`test_prometheus`, `test_hydragen_monitor_v022`, `test_m10_direct_gguf`, `test_hg_env`, `test_abort_sync`, `test_drafting_retry`, `test_draft_layer`): **45/45 OK** (`32/32 + 13/13`).
- `bench/agentic` (`unittest discover -s bench/agentic/tests`): **175/175 OK**.
- Full `engine/serve` discovery: **1,579 tests** (+3 new vs `main @ f02a3c2c` 1,576), exact parity **`NEW=[] GONE=[]`** (0 regressions).

---

## 4. Phase 2 Plan (Pending Architect Review GO)
Upon Architect line-by-line review GO:
1. Build canonical `ms01` `T=16` binary (`/var/tmp/hydragen-m11/build-m11-tests`, `-DSTRATA_WINDOW_MAX_T=16` asserted, `260.00 W` read-only clamp, `RES_VERIFY` unset), run Gate 1 (`280` tests, exact `{cuda_spill_guard, ple_parity}`), `2x --unit`, and Gate 2 `8/8` (`Qwen3.8-Flash-Next` default-ON SPEC-OFF `0.000e+00` zero-drift).
2. Live `Dflash2Adapter` `S1 + S2` verification on `Qwen3.8-Flash-Next` (`HG_RES_ASYNC=0` parity + `C=1` `S1` explicit `--draft-vocab` + `S2` `HG_COMMIT_GRAPH=1` lift & `spec_commit_graph_replays > 0`, `0` leaks/wait-nodes).
3. Live `NgramSuffixAdapter` (`--drafter ngram`, `0 B` VRAM, `tap_bytes == 0`) `HG_RES_ASYNC=0` exact greedy parity + repetitive code/edit `C=1` speedup on BOTH `Qwen3.8-Flash-Next` AND real published `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`.
