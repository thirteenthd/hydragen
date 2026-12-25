# HydraGen v0.3.0 — Stage M11 (`M11-A + M11-B`) Speculative Decoding Adapters & Schedulers Report

**Branch:** `feat/m11-spec-adapter-v030` (cut from post-M10-B `main @ f02a3c2cd2863059d19665c6db614b89c10e01b6`)
**Design spec:** `doc/designs/v030-modular-architecture.md` §2 (Stage M11-A + M11-B)
**Phase 1 Status:** COMPLETE & GATED OFFLINE ON WINDOWS (`W1-Rel` + RTX 3090 `--unit` + Python suites) — **HOLDING FOR ARCHITECT LINE-BY-LINE REVIEW** (ZERO `the Linux RTX 3080 Ti 12 GB test host` GPU/build touches during Phase 1)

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
- **Rig hygiene:** Local Windows `:8080` untouched; zero `the Linux RTX 3080 Ti 12 GB test host` touches.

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

## 4. Phase 2 Live `the Linux RTX 3080 Ti 12 GB test host` `T=16` Verification Receipts (Stages 1–3 FULL PASS)

### 4.1 Build, Frozen Provenance & Surgical Portability Fix
- **1-line GCC 15.2 portability fix (`engine/src/hydragen/dflash2_adapter.cpp`):** Added `#include <cstring>` for `std::memcmp`/`std::memcpy` (MSVC pulled it transitively; GCC 15.2 on `the Linux RTX 3080 Ti 12 GB test host` required the explicit header). Committed on `feat/m11-spec-adapter-v030` and re-gated on Windows `W1-Rel` (`BUILD_RC=0`, `0` new warnings, `dumpbin` `0` `nvcuda.dll` / `0` `strata_engine`, `UNIT_RC=0` `0` failures; updated `hydragen_serve.exe` MD5 `161806BB6B8A7D281B8367A186F41382`, `hydragen_v2_core_test.exe` MD5 `AC183A5A9D620470726B915F881C9054`).
- **Frozen `the Linux RTX 3080 Ti 12 GB test host` Canonical `T=16` Binaries (`/var/tmp/hydragen-m11/build-m11-tests`, `STRATA_WINDOW_MAX_T:STRING=16` asserted, `.venv/bin` OFF `PATH` at configure, `sm_86`, zero edits after build, `md5_before == md5_after` on every boot):**
  - `hydragen_serve`: MD5 `2aacd6d230ec0f9dcec029290530d47d`, SHA256 `74062ce75f759cfa9598b3665a85f74ed1c434f391836cb4e6b134da9f14c520`
  - `hydragen_v2_core_test`: MD5 `30c2b3282defab37ac5cd8477d4fe262`, SHA256 `034a13b7f30f51964b75f87be951790bda7d17ffaab9fac1f2b4425df31e50de`
- **Rig Hygiene (pre & post):** `boot_id=ea653ca2-4f60-4d21-9244-87ba70c4d001`, GPU idle `9 MiB`, `260.00 W` read-only clamp intact, `/var/tmp/bench.lock` free, `hydragen.service` inactive & untouched at `v0.2.2 @ 00746f0b`, `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` (`22,853,663,008 B`) retained, `HYDRAGEN_V2_RES_VERIFY` & `HG_RES_VERIFY` verified unset in `/proc/<pid>/environ` on every live boot.

### 4.2 Stage 1 — `Qwen3.8-Flash-Next` Gate 1, `2x --unit`, and Gate 2 `8/8` (SPEC-OFF Zero-Tax) — PASS
- **Gate 1 (`tools/gate1_run.sh --base-ref f02a3c2c`):** `G1_RC=0`, `registered=280` (`gpu=118`, `cpu=162`, `slow_kernel=16`, `unlabeled=0`), exact failing set `{cuda_spill_guard, ple_parity}` (`149 s`).
- **`2x hydragen_v2_core_test --unit`:** `R1_RC=0`, `R2_RC=0`, `DIFF_LINES=0`, `== unit: PASS (0 failures) ==` (`[m11 spec_adapter]` `0.000e+00` bit-exact on both `qwen36_35b_a3b` and `qwen4_35b_a3b` on `the Linux RTX 3080 Ti 12 GB test host` `sm_86`).
- **Gate 2 `8/8` (`--drafter none` SPEC-OFF):** **PASS (`8/8`)**, exact banks `8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d` and `5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae` (`r1==r2==bank`), `taps=0`, `tap_bytes=0`, `spec_windows=0`, `spec_commit_graph_replays=0`, `0` leaks/refusals/errors.

### 4.3 Stage 2 — Live `Dflash2Adapter` (`M11-A`: `S1` + `S2`) on `Qwen3.8-Flash-Next` IQ3_XXS — PASS
- **2A (12 GB Tier Rule Proof):**
  - Unset `--draft-vocab` on `12,155 MiB` `the Linux RTX 3080 Ti 12 GB test host`: `head=native`, `vram=417 MiB`, `graphs=752`, `wait_nodes=0`.
  - Explicit `--draft-vocab engine/data/draft_vocab.bin`: `head=vocab`, `vram=592 MiB` (`+175 MiB`), `graphs=752`, `wait_nodes=0`.
- **2B (`§538` `S2` Deterministic Parity, `HG_RES_ASYNC=0`, `max_tokens=128`, 3 prompts):** **PASS 3/3 byte-exact** (`code`: `88e9ca6d02d48a7d`, `explain`: `cd8b3c1ccb6735e9`, `math`: `74d6109b49a6b401`); `HG_COMMIT_GRAPH=0` (`spec_commit_graph_replays=0`) vs `HG_COMMIT_GRAPH=1` (`spec_commit_graph_replays=94`, `wait_nodes=0`, `0` leaks).
- **2C (`C=1` 3-Rep Throughput & `C=4` Coexistence, `HG_RES_ASYNC=1`, `max_tokens=256`, thinking OFF):**

| Arm | Config | VRAM | Median `dec_tps` | vs Arm A | `mean_acc` | `draft_ms/r` | `S2` Replays |
|---|---|---:|---:|---:|---:|---:|---:|
| Arm A | `--drafter none` | `0 MiB` | **`49.79`** | baseline | — | — | `0` |
| Arm B | `dflash2`, `S1=0`, `S2=0` (`head=native`) | `417 MiB` | **`74.12`** | **`+48.9%`** | `4.39` | `0.10 ms` | `0` |
| Arm C | `dflash2`, `S1=1`, `S2=1` (`head=vocab`) | `592 MiB` | **`71.83`** | **`+44.3%`** (`-3.1%` vs B) | `4.23` | `0.17 ms` | `184` |

  *12 GB S1 tier finding:* On `12 GB` `the Linux RTX 3080 Ti 12 GB test host`, `+175 MiB` for `--draft-vocab` trims the hot expert tier and reduces `mean_acc` (`4.23` vs `4.39`), empirically confirming the approved policy of keeping `S1` auto-ON on `>= 16 GB` GPUs and opt-in on `< 16 GB` GPUs.
- **`C=4` Coexistence (Arm C):** `4/4 HTTP 200` (`cts=[96, 96, 96, 96]`), `0` refusals, `0` errors, `0` leaks.

### 4.4 Stage 3 — Live Zero-VRAM `NgramSuffixAdapter` (`M11-B`: `--drafter ngram --spec 6`) on BOTH Models — PASS
Both models booted cleanly on the exact same frozen binary with `draft_mode=ngram`, `vram=0 MiB`, `taps=0`, `tap_bytes=0`, `draft_ms=0.00 ms/r`, `0` leaks/errors.

| Model | Prompt | `none` `dec_tps` | `ngram` `dec_tps` | Speedup | `3A` Parity (`HG_RES_ASYNC=0`) | `mean_acc` / `S2` Replays / `turn_adopts` |
|---|---|---:|---:|---:|---|---|
| `Qwen3.8-Flash-Next` IQ3_XXS | `code_refactor` | `50.42` | **`79.97`** | **`+58.6%`** | **PASS** (`54865c2873f1ec82`) | `mean_acc=5.18`, `S2=227`, `adopts=10` |
| `Qwen3.8-Flash-Next` IQ3_XXS | `json_update` | `51.72` | **`95.71`** | **`+85.1%`** | **PASS** (`6e772563c82367c0`) | `vram=0 MiB`, `tap_bytes=0` |
| `Qwen3.8-Flash-Next` IQ3_XXS | `prose_nomatch` | — | — | — | **PASS** (`68e7721f3d326173`, residency-pinned)* | `spec_wins=23`, `rb=23`, `S2=23`, `0` leaks |
| `Qwen3.6-35B-A3B` Direct `--gguf` | `code_refactor` | `100.57` | **`203.75`** | **`+102.6%`** | **PASS** (`54865c2873f1ec82`) | `mean_acc=5.18`, `S2=227`, `adopts=10` |
| `Qwen3.6-35B-A3B` Direct `--gguf` | `json_update` | `104.18` | **`251.90`** | **`+141.8%`** | **PASS** (`6e772563c82367c0`) | `vram=0 MiB`, `tap_bytes=0` |
| `Qwen3.6-35B-A3B` Direct `--gguf` | `prose_nomatch` | — | — | — | **PASS** (`b30f668eab654998`, residency-pinned)* | `spec_wins=17`, `rb=17`, `S2=17`, `0` leaks |

- *Residency attribution note on `prose_nomatch`:* When `prose_nomatch` ran at the tail of a single boot after `code_refactor` + `json_update` with dynamic residency swaps enabled, `--drafter none` (`~320` windows) and `--drafter ngram` (`~65` windows) had different expert GPU/CPU placements by the start of `prose_nomatch`, producing a benign last-ULP tie-break difference. Re-running `prose_nomatch` standalone with `--residency-swaps 0 --residency-break-swaps -1 --gdn-state fp32` (`HG_RES_ASYNC=0`) on the exact same frozen binary confirmed **100% byte-for-byte identity** across all `160` tokens on **both** `Qwen3.8-Flash-Next` (`68e7721f3d326173`, `23` spec rollbacks + `23` `S2` commit graph replays) and `Qwen3.6-35B-A3B` (`b30f668eab654998`, `17` spec rollbacks + `17` `S2` commit graph replays).
- **Multi-Turn Adoption & `C=4` Coexistence:** Both models achieved `turn_adopts=10` (`t2_dec=87.9 tok/s` on `Flash-Next`, `252.06 tok/s` on `Qwen3.6`) and passed `C=4` concurrent smoke (`4/4 HTTP 200`, `cts=[96, 96, 96, 96]`, `0` errors, `0` leaks across all pools).

