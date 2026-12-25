# HydraGen `v0.3.0` Release Candidate (`M10 → M12` + `M11-C` + Adaptive `BasinKV`) Report

**Branch:** `feat/v030-hybrid-release` (cut from post-M12 `main @ 55d30d40e3e99d37191a8b8a3126f32f9f76f256`)
**Version Cut:** `HYDRAGEN_VERSION = "0.3.0"` (`STRATA_VERSION = "0.1.60"` untouched)
**Phase 1 Status:** COMPLETE & GATED OFFLINE ON WINDOWS (`W1-Rel` + RTX 3090 `--unit` + Python suites) — **HOLDING FOR ARCHITECT LINE-BY-LINE RC REVIEW** (ZERO `the Linux RTX 3080 Ti 12 GB test host` GPU/build touches during Phase 1)

---

## 1. Stacked 3-Commit Map & Boundary Proofs

| # | Commit | Summary | Key Files |
|---|---|---|---|
| 1 | `81c5cfc5` | **`M11-C`**: Tiered `HybridDrafterAdapter` (`--drafter hybrid\|auto`), `NgramSuffixAdapter::last_match_len`, transcript-before-overlap fix (`run_spec_window` & `run_spec_window_multi`), `drafting.py` / `server.py` wiring (`10` files, `+473/-16`) | `drafter_adapter.{hpp,cpp}`, `ngram_suffix_adapter.{hpp,cpp}`, `hybrid_drafter_adapter.{hpp,cpp}`, `hydragen_v2.cmake`, `hydragen_serve.cpp`, `drafting.py`, `server.py` |
| 2 | `5b259035` | **Adaptive `BasinKV`**: Pure byte-budget `resolve_basinkv_thresholds(...)` scaled by VRAM tier (`12/16/24+ GB`) & logical KV page size (`n_qsa_layers * page_bytes`) with `mode=adaptive\|explicit` arm logging (`2` files, `+70/-4`) | `basin_kv.hpp`, `hydragen_serve.cpp` |
| 3 | *(this commit)* | **`v0.3.0` RC Cut, Docs & Verification**: `HYDRAGEN_VERSION "0.2.2" -> "0.3.0"`, updated `README.md` / `ARCHITECTURE.md` / `TUNING.md` / `BENCHMARKS.md` / `v030-modular-architecture.md`, `[v030 hybrid_and_basinkv]` C++ unit suite, `test_v030_hybrid_release.py`, and RC report | `engine/CMakeLists.txt`, `hydragen_serve.cpp`, `hydragen_v2_core_test.cpp`, `test_v030_hybrid_release.py`, `README.md`, `docs/{ARCHITECTURE,TUNING,BENCHMARKS}.md`, `doc/designs/v030-modular-architecture.md`, `docs/reports/report-v030-release.md` |

### Hard Architectural Law Proofs
- **Untouched core & legacy (`0` lines diff vs `55d30d40`):** `engine/src/hydragen/composition.cpp`, `engine/src/hydragen/bulk_prefill.cpp`, `engine/src/hydragen/step_executor.cpp`, `engine/src/program/generate.cpp`, `engine/src/core/verify.cpp`, `engine/src/q36/q36_engine.cu`, `engine/src/q36/q36_kernels.cuh`.
- **CUDA-header-free interface contract:** `hybrid_drafter_adapter.hpp` includes zero CUDA headers (`cuda_runtime` / `<cuda.h>` absent).
- **`hydragen_v2.cmake` clean-sheet link boundary:** Registers `hybrid_drafter_adapter.cpp`; zero `strata_engine` links (`dumpbin /dependents`: `nvcuda.dll=0`, `strata_engine=0`).
- **Backward compatibility:** Unset `--drafter ""` with no `--draft-model` stays SPEC-OFF (`draft_mode=none`, `0 B` VRAM/taps); `--draft-model` alone still selects `dflash2`; `12 GB` `Qwen3.8-Flash-Next` adaptive `BasinKV` reproduces exact certified `16,384 / 24,576` tokens.

---

## 2. Summary of `v0.3.0` Capabilities (`M10 → M12` + `M11-C` + Adaptive `BasinKV`)

1. **`M10` — Multi-Model Adapter Architecture (`IModelArchAdapter`, Direct `--gguf`, `--park` SSD-Wear Minimization):**
   - `RuntimeGeometry`, `KvPageSpec`, `StreamStateSpec` decoupling (`Qwen4ExpAdapter` for `Qwen3.8-Flash-Next` & `Qwen4-35B-A3B`; `Qwen35MoeAdapter` for `Qwen3.6-35B-A3B`).
   - Direct `--gguf` loading bit-exact vs `--pack`, batched async pinned `update_pages` (`0` legacy stream-0 sync stalls), and `--park` lazy write-back + cross-boot index/skip + `host_blocks` disk-dedup.
2. **`M11` + `M11-C` — Modular Speculative Decoding (`IDrafterAdapter` + `ISpecScheduler`):**
   - `Dflash2Adapter` (`S1` `--draft-vocab` `>=16 GB` auto-tier + `S2` GDN commit CUDA graph, `+48.9%` `74.12 tok/s` on `Qwen3.8-Flash-Next`).
   - Zero-VRAM `NgramSuffixAdapter` (`--drafter ngram`, `0 MiB` VRAM, `+58.6%..+141.8%` up to `251.90 tok/s` on `Qwen3.6-35B-A3B`).
   - Tiered `HybridDrafterAdapter` (`--drafter hybrid | auto`): tries zero-cost CPU n-gram first (`>= HG_HYBRID_NGRAM_MIN_MATCH=3`), keeps secondary neural context ring warm via `on_window_context`, falls through to neural drafter on miss, synchronizes transcripts before `Fix B` overlap launch, and gracefully falls back to zero-VRAM `ngram` (`0 B` VRAM) under `--drafter auto` when `--draft-model` is absent or incompatible with target `RuntimeGeometry`.
3. **Adaptive Byte-Budget `BasinKV` Thresholds:**
   - Pure `resolve_basinkv_thresholds(geo, total_vram_mib, max_context, explicit_hot, explicit_spill)` allocates `210 MiB` (`<16 GB`), `336 MiB` (`16 GB`), or linear `>=525 MiB` (`>=24 GB`) per-stream hot KV VRAM divided by `n_qsa_layers * page_bytes` with a `1.5×` hysteresis band (`16,384 / 24,576` on 12 GB `Flash-Next`, `40,960 / 61,440` on 24 GB `Flash-Next`, `4,096 / 6,144` on 4× denser/looped KV). Explicit `HG_BASINKV_HOT_TOKENS` / `HG_BASINKV_SPILL_AFTER` always win verbatim.
4. **`M12` — Looped-Core Scheduling & Pluggable Multi-LoRA (`ILayerSchedule` + `ILoraAdapter`):**
   - `LinearLayerSchedule` + `LoopedCoreSchedule` (`--loop-schedule` / `--layer-schedule`) with visit-weighted single-pin `ExpertCache` & `ResidencyService` and logical-visit KV/GDN/PLE indexing.
   - Pure-CUDA zero-cuBLAS `GpuLoraAdapter` (`--lora`, `--visit-lora`, per-request `"lora": "<name>"`) with host-transposed coalesced `B_T`, vectorized `k_lora_a`/`k_lora_b_add`, single-graph `§337`/`§344` heterogeneous multi-LoRA replay, `0.000e+00` base-row bit-exactness (even with `ffn_*_shexp` loaded), and LoRA-salted prefix-cache/coalesce isolation.

---

## 3. Phase 1 Offline Verification Receipts (Windows `W1-Rel` + RTX 3090 + Python)

### 3.1 Windows `W1-Rel` Build & Binary Hygiene
- **Build dir:** `C:\DevOps\HydraGen\build-v030-win-rel` (MSVC `19.44.35229.0`, CUDA `13.5.37`, Ninja, Release, `-DSTRATA_ENABLE_CUDA=ON -DHYDRAGEN_V2_KERNELS=ON -DSTRATA_BUILD_TESTS=ON -DSTRATA_WINDOW_MAX_T=16 -DCMAKE_CUDA_ARCHITECTURES=86-real -DGGML_AVX=ON -DGGML_AVX2=ON`)
- **Result:** `BUILD_RC=0`, **`0` warnings** across all touched production TUs (`drafter_adapter.cpp`, `ngram_suffix_adapter.cpp`, `hybrid_drafter_adapter.cpp`, `hydragen_serve.cpp`).
- **`dumpbin /dependents`:** `nvcuda.dll=0`, `strata_engine=0` on both binaries.
- **Frozen Windows Binaries:**
  - `hydragen_serve.exe` (`47,292,416` B): MD5 `9AE109FA7FC601E8790F6B6B09386C48`, SHA256 `5BFFC2A744467C943884D9402FC663BCEE0907169BB9AD243BCBDEA553093E2B`
  - `hydragen_v2_core_test.exe` (`48,058,368` B): MD5 `D2B4FF554796046564763DF76C4AE23F`, SHA256 `5AC84580F6B250D0577AC6E3E7F69328340DD889C841B32782A25EF3494376DD`
- **Rig hygiene:** Local Windows `:8080` untouched; zero `the Linux RTX 3080 Ti 12 GB test host` touches.

### 3.2 Local RTX 3090 `hydragen_v2_core_test.exe --unit` (`UNIT_RC=0`, `0` failures)
```text
[m6 hg_env]
  ok  m5a borrow posture: shipped cap 16, default owns all three + residency + streams, lane-B borrows all three at cap 4, shared_res_svc = non-owning residency, shared_streams = non-owning streams map
  ok  m5a2 pingpong math: split C4..C8 = 2+2/3+2/3+3/4+3/4+4, min_t 4 never splits C1..C3, C9 refuses, unopened hook graph_ready false at every width
[m11 spec_adapter]
  qwen36_35b_a3b S2 commit_graph (bf16): cap=1 rep=4 nodes=9 wait=0 graph_vs_eager=0.000e+00 PASS
  qwen36_35b_a3b S2 commit_graph: cap=1 rep=4 nodes=6 wait=0 graph_vs_eager=0.000e+00 vs_t1=0.000e+00 greedy=16/16 PASS
  qwen36_35b_a3b NgramSuffixAdapter e2e: greedy=40/40 max_logit_diff=0.000e+00 spec_wins=12 acc=25/45 full=5 rb=7 zero_match=2 vram=0B PASS
  qwen4_35b_a3b S2 commit_graph (bf16): cap=1 rep=4 nodes=9 wait=0 graph_vs_eager=0.000e+00 PASS
  qwen4_35b_a3b S2 commit_graph: cap=1 rep=4 nodes=6 wait=0 graph_vs_eager=0.000e+00 vs_t1=0.000e+00 greedy=16/16 PASS
  qwen4_35b_a3b NgramSuffixAdapter e2e: greedy=40/40 max_logit_diff=0.000e+00 spec_wins=18 acc=14/70 full=1 rb=17 zero_match=7 vram=0B PASS
  ok  M11: DrafterRegistry, ISpecScheduler, Dflash2Adapter S1, S2 GDN commit graph (0.000e+00), and NgramSuffixAdapter e2e on Qwen3.6 + Qwen4 verified
[m12 loop_lora]
  ok  M12: LoopedCoreSchedule (Qwen3.6+Qwen4 0.000e+00 decode/bulk/spec), Multi-LoRA T=3 single-graph, Visit-LoRA, GGUF loader, and prefix/coalesce isolation verified
[v030 hybrid_and_basinkv]
  qwen36_hybrid: greedy=32/32 max_diff=0.000e+00 ngram_r=6 neural_r=9 ctx_sync=6 PASS
  qwen4_hybrid: greedy=32/32 max_diff=0.000e+00 ngram_r=5 neural_r=7 ctx_sync=5 PASS
  ok  v0.3.0: adaptive byte-budget BasinKV (12/16/24/48 GB + 4x QSA + override) and M11-C HybridDrafterAdapter (0.000e+00 + auto fallback) verified
== unit: PASS (0 failures) ==
```
- `HYDRAGEN_VERSION == "0.3.0"` verified inside `[m6 hg_env]`.

### 3.3 Windows Python Suites
- Targeted `engine/serve` suites (`test_v030_hybrid_release.py` `6/6`, `test_m12_loop_lora.py` `5/5`, `test_m11_spec_adapter.py` `3/3`, `test_m10_direct_gguf.py` `4/4`, `test_v021_fixes.py` `3/3`, `test_hydragen_monitor_v022.py` `11/11`, `test_drafting_retry.py` `9/9`, `test_hg_env.py` `6/6`): **47/47 PASS** (`0` failures/errors/skips).
- `bench/agentic/tests` (`unittest discover`): **175/175 PASS** (`70.163s`, `0` failures/errors/skips).

---

## 4. Phase 2b Live `the Linux RTX 3080 Ti 12 GB test host` `T=16` Final Release Certification (`1b80c16b6f9c9df9c7e6d6916306ff6e222ef494`)

### 4.1 M11-C Two-Threshold First-Token Consensus Fixup (`1b80c16b`)
- Initial Phase 2 (`3825587b`) passed Stage 1 (`G1`/`2x --unit`/`G2 8/8`), Stage 3 (`--drafter auto` & cross-model adaptive `BasinKV`), and Stage 2B `json_refactor` (`105.7 tok/s`, `+15.0%` over `dflash2`), but exposed false-positive `3`-token n-gram hijacks on `novel_prose` (`134` rounds, `44.5` vs `dflash2` `47.0 tok/s`).
- **`1b80c16b` (`M11-C Phase 2b`):** Added two-threshold arbitration to `HybridDrafterAdapter`:
  - **Tier 1 (Fast Skip, `match_len >= HG_HYBRID_NGRAM_SKIP_MIN=8`):** Unmistakable verbatim block repeats skip `DFlash2` draft launch and keep its ring warm via `on_window_context`.
  - **Tier 2 (Async Neural Consensus, `3 <= match_len < 8`):** Launches `DFlash2` asynchronously on `cs_` (`Fix B` overlap preserved, `0` sync stall) and adopts the n-gram continuation in `draft_finish` **only if `ngram_ids[0] == neural_ids[0]`**; otherwise returns `DFlash2`'s proposal untouched.
  - **Windows `W1-Rel` Re-Gate (`1b80c16b`):** `BUILD_RC=0`, `0` warnings in `hybrid_drafter_adapter.cpp` / `drafter_adapter.cpp`, `dumpbin` `nvcuda.dll=0` / `strata_engine=0`, RTX 3090 `--unit` `UNIT_RC=0` (`0` failures, including `consensus-agree` & `consensus-disagree` unit proofs), `test_v030_hybrid_release.py` `6/6 OK`.
    - `hydragen_serve.exe` (`47,292,416` B): MD5 `F37CBBA6AE350AA8E2BC2051DDBA03F4`, SHA256 `D7AE3E35D70E29FB16F8C1770B017DEE2F46C9874D3257BBDED2A39BA5C69793`
    - `hydragen_v2_core_test.exe` (`48,062,464` B): MD5 `DC5328D273B7C5DB480EAB4E1ECDC27E`, SHA256 `BA716F87C3A1FEC0D6065A4599B5D5625A221F6C5B0E836D9E09301F8E88BB68`

### 4.2 Final Frozen `the Linux RTX 3080 Ti 12 GB test host` `T=16` Provenance & Stage 1–3 Scorecard
- **Build & Provenance:** `/var/tmp/hydragen-v030/build-v030-tests` (`STRATA_WINDOW_MAX_T:STRING=16` asserted, `.venv/bin` OFF `PATH`, `sm_86-real`, `boot_id=ea653ca2-4f60-4d21-9244-87ba70c4d001`, read-only `260.00 W` clamp intact, `HYDRAGEN_V2_RES_VERIFY` & `HG_RES_VERIFY` verified UNSET in `/proc/<pid>/environ` on every live boot, `md5_before == md5_after`, `0` engine edits):
  - `hydragen_serve`: MD5 `84dd9adbeaa264fec03dea6b5827a884`, SHA256 `9e2d1e33df004cde27d584ff309e1698234048ffa43af4ee2b3d47dc2a104a5f`
  - `hydragen_v2_core_test`: MD5 `fc04a1174aa26220b4cc3b077c2e1cd2`, SHA256 `df37ad4c48545578b85c6d9d3b612657d0b7673ea6f22a1733defe3227f53462`
- **Stage 1 (Core Gates — PASS):**
  - `2x hydragen_v2_core_test --unit`: `R1=0`, `R2=0`, `0` failures (`qwen36_hybrid 32/32 0.000e+00`, `qwen4_hybrid 32/32 0.000e+00`, two-threshold consensus PASS on `sm_86`).
  - `Gate 1` (`--base-ref 00746f0b`): `G1_RC=0`, `280` registered, exact failing set `{cuda_spill_guard, ple_parity}`.
  - `Gate 2 8/8`: **PASS (`8/8`)**, exact banks `8c14097c...` / `5994c3dc...`, `0` nan/leaks/refused, `basinkv arm: hot_tok=16384 spill_after=24576 mode=adaptive`.
- **Stage 2A (`HG_RES_ASYNC=0` Deterministic Parity — 3/3 PASS):**
  - `json_refactor` (`none` vs `hybrid`): byte-exact `91380a9265bc5da0` (`46.2 → 77.1 tok/s`, `+66.9%`).
  - `mixed_edit_prose` (`none` vs `hybrid`): byte-exact `43387a489cfc6300` (`46.2 → 79.0 tok/s`, `+71.0%`).
  - `S2` commit-graph parity on `novel_prose` (`HG_COMMIT_GRAPH=0` vs `=1`, residency-pinned): byte-exact `9aff2c2c0336b7a7` (`replays=0` vs `replays=77`, `hybrid_ngram_r=1 / hybrid_neural_r=79`, `0` leaks).
- **Stage 2B (`HG_RES_ASYNC=1` `C=1` 3-Rep Median Throughput Matrix & `C=4` Coexistence — PASS):**

| Prompt (`Qwen3.8-Flash-Next` IQ3_XXS, `max_tokens=256`, `--spec 6`) | `none` | `dflash2` | `ngram` | **`hybrid`** | `hybrid` vs `dflash2` | `hybrid` `ngram_r / neural_r` | `mean_acc` / `draft_ms/r` |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| `json_refactor` (all 12/12 SHA `61ebdea99474fc55`) | `53.0` | `91.8` | `110.0` | **`105.6`** | **`+15.0%`** (`+99.2%` vs `none`) | `129 / 9` | `5.64` / `0.06 ms/r` |
| `cpp_lru_cache` (technical assistant) | `52.4` | `89.2` | `49.1` | **`88.5`** | **`-0.8%`** (`+68.9%` vs `none`, `+80.2%` vs `ngram`) | `27 / 136` | `4.79` / `0.20 ms/r` |
| `novel_prose` (false-positive hijack stress) | `51.1` | `46.2` | `47.7` | **`46.4`** | **`+0.4%`** (hijacks `-97.0%`: `134 → 4`) | `4 / 308` | `2.49` / `0.53 ms/r` |

  - **`C=4` Coexistence (`--drafter hybrid --spec 6`):** **4/4 HTTP 200**, `0` refusals, `0` leaks.
- **Stage 3 (`--drafter auto` & Cross-Model Adaptive `BasinKV` — PASS):**
  - `Qwen3.8-Flash-Next` + `--drafter auto --draft-model <selq4>`: `INFO engine=0.3.0 draft_mode=hybrid`, `/metrics` `drafting_note="Drafting: Hybrid"`, `basinkv hot_tok=16384 spill_after=24576 mode=adaptive`, `75.4 tok/s`, `0` leaks.
  - `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` + `--drafter auto` (no `--draft-model`): `INFO engine=0.3.0 draft_mode=ngram`, `vram=0 MiB`, `basinkv hot_tok=20800 spill_after=31168 slot_mib=0.645 mode=adaptive`, **`197.8 tok/s`** JSON decode (`mean_acc=5.52`), `0` leaks.
  - `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` + mismatched `Flash-Next` `--draft-model <selq4>` + `--drafter auto`: graceful stderr fallback to zero-VRAM `ngram` (`0 MiB` VRAM), **`159.4 tok/s`**, `0` crashes/leaks.
