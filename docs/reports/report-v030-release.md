# HydraGen `v0.3.0` Release Candidate (`M10 → M12` + `M11-C` + Adaptive `BasinKV`) Report

**Branch:** `feat/v030-hybrid-release` (cut from post-M12 `main @ 55d30d40e3e99d37191a8b8a3126f32f9f76f256`)
**Version Cut:** `HYDRAGEN_VERSION = "0.3.0"` (`STRATA_VERSION = "0.1.60"` untouched)
**Phase 1 Status:** COMPLETE & GATED OFFLINE ON WINDOWS (`W1-Rel` + RTX 3090 `--unit` + Python suites) — **HOLDING FOR ARCHITECT LINE-BY-LINE RC REVIEW** (ZERO `ms01` GPU/build touches during Phase 1)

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
- **Rig hygiene:** Local Windows `:8080` untouched; zero `ms01` touches.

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
