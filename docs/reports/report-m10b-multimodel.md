# HydraGen v0.3.0 — Stage M10-B Multi-Model Execution Report (`M10-B1` + `M10-B2`)

- **Branch:** `feat/m10b-multimodel-v030` (cut from `origin/main @ 6fc4060b60d32f2eddbb9cb833ccebac1888ee0a` after `M10-A` `--no-ff` merge)
- **Status:** Phase 1 Offline + Phase 2 Live `the Linux RTX 3080 Ti 12 GB test host` `T=16` Verification (Stages 1–4 across `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`, and real published `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`) **COMPLETE — FULL PASS (HOLD for Architect final `--no-ff` merge GO)**
- **Zero-Disruption Compliance:** ZERO `the Linux RTX 3080 Ti 12 GB test host` GPU/build/service touches during Phase 1 (`hydragen.service` stopped & untouched at `v0.2.2 @ 00746f0b`); local Windows `:8080` untouched.

---

## 1. Architectural Invariants & Core-Untouched Proof

### 1.1 Core Pool / Cache / Scheduler Modules Untouched (`0` lines modified)
Verified via `git diff origin/main -- ...` (0 bytes diff):
1. `engine/include/hydragen/vram_pool.hpp`, `engine/src/hydragen/vram_pool.cpp` — **0 changes**
2. `engine/include/hydragen/paged_kv.hpp`, `engine/src/hydragen/paged_kv.cpp` (including `PrefixRadixIndex` + `StreamStatePool`) — **0 changes**
3. `engine/include/hydragen/residency_service.hpp`, `engine/src/hydragen/residency_service.cpp` — **0 changes**
4. `engine/include/hydragen/state_io_service.hpp`, `engine/src/hydragen/state_io_service.cpp` — **0 changes**
5. `engine/include/hydragen/basin_kv.hpp`, `engine/src/hydragen/basin_kv.cpp` — **0 changes**
6. `engine/include/hydragen/step_executor.hpp`, `engine/src/hydragen/step_executor.cpp` — **0 changes**

### 1.2 Clean-Sheet & Zero-Tax Laws
- **Legacy pipeline untouched & unlinked:** `0` edits to `generate.cpp`, `verify.cpp`, `q36_engine.cu`, `q36_kernels.cuh`; `0` `strata_engine` static link dependencies (`build.ninja` verified); `0` `nvcuda.dll` static imports (`dumpbin /dependents` verified).
- **Zero virtual dispatch on hot GPU paths:** `IModelArchAdapter::derive_geometry()` and `validate_kernel_support()` run strictly once at `ModelCore::open()`. All decode/prefill GPU kernels and captured `§337` CUDA graph nodes dispatch on plain POD fields (`RuntimeGeometry` / `ModelGeometry`) and compile-time templates.
- **Zero-drift Flash-Next preservation:** All shipped `Qwen3.8-Flash-Next` specializations (`G=12`, `K=10`, `N=2560, HC=4, LR=320`, `SILU=false`, `DENSE=false`) keep their exact pre-existing device kernels and arithmetic untouched. Legacy `strata::check_engine_architecture` / `strata::geometry_unsupported` remain untouched so existing `G1` `model_family_test` / `gguf_geometry_test` assertions pass unmodified.

---

## 2. Implementation Summary

### 2.1 Commit 1 — `M10-B1`: Multi-Family `ModelCore::open()` + Kernel Specializations
- **Geometry & Adapter Validation (`geometry.hpp`, `family_layout.hpp`, `arch_adapter.hpp`, `qwen4_exp_adapter.{hpp,cpp}`, `qwen35_moe_adapter.{hpp,cpp}`, `model_core.cpp`):**
  - Added `ModelGeometry::rope_freq_base`, `RuntimeGeometry::rope_freq_base`, `RuntimeGeometry::gdn_silu_gate` (`false` for `qwen4exp`, `true` for `qwen35moe`), and `IModelArchAdapter::validate_kernel_support(rg, err)`.
  - Added `strata::core::read_model_geometry()` accepting valid `qwen4exp` (preserving `rms_eps`, `n_rot`, `rope_freq_base`, `compress_ratios`) and `qwen35moe` (subtracting `nextn_predict_layers` from `block_count`, setting `idx_block=0, idx_top_k=0`) without pinning to `kCompiledGeometry`, plus `token_embd.weight` `shape[1]` fallback when `tokenizer.ggml.tokens` is omitted.
  - Updated `ModelCore::open()` to resolve geometry -> adapter `derive_geometry()` -> `validate_kernel_support()`, pass trunk `g_.n_layers` to `WeightTable` / `NativeDense` for Catch 1 trailing MTP block skip (`blk.<l>.*` for `l >= g_.n_layers`), pass `skip_arch_guard=true` to `NativeDense`/`NativeHead`/`NativeEmbed`, and gate `blk.1.ple_key.weight` on `rg_.has_ple`.
- **MTP Block Skip (`weights.{hpp,cpp}`, `native_dense.{hpp,cpp}`, `native_head.{hpp,cpp}`):**
  - `WeightTable::pool_bytes_gguf` / `load_gguf` accept `int64_t n_layers = -1` and exclude `blk.<l>.*` when `l >= n_layers` (Catch 1).
  - `NativeDense::served_names` accepts `int64_t layer_hi = -1`; `NativeDense::load` / `NativeHead::load` / `NativeEmbed::load` accept `bool skip_arch_guard = false`.
- **CPU Expert Pool Multi-Shape Stride Fixes (`cpu/pool.cpp`, `core/expert_source.cpp`):**
  - `cpu/pool.cpp:1371`: replaced literal `FF` with `(int) f.n_ff` in `act_quant_any` for Q2_0 down.
  - `core/expert_source.cpp::expert_pool_dispatch_multi`: replaced hardcoded `H` (`2560`) row stride on `x_f` and `out` with `row_w = (native && n_embd > 0) ? lay.fmt[layer].n_embd : H` (real bug caught by the synthetic FP32 CPU reference test; byte-identical `2560` on Flash-Next, fixes row `1..K-1` striding on `N=2048` models).
- **Zero-Drift CUDA Kernel Specializations:**
  - `native_moe.cu`: templated `combine_k10_vec4<K_>` and `combine_k10_vec4_hits<K_>` for `K_=10` (Flash-Next untouched) and `K_=8` (`35B-A3B`).
  - `verify_kernels.{hpp,cu}` & `pf_ffn.{hpp,cu}`: templated `gdn_step_norm_multi_kernel<..., bool SILU = false>` and `gdn_out_norm_f16_kernel<bool SILU = false>` (`SILU=false`: `sigmoid(z)` for `qwen4exp`; `SILU=true`: `SiLU(z)` for `qwen35moe`).
  - `native_ple_postops.{hpp,cu}`: templated postops kernels on `<N_, H_>` for `<2560, 4>` (default, untouched) and `<2048, 4>`.
  - `fused_gr.{hpp,cu}`: added `n_embd, hc, hc_lr` (default `0` -> Flash-Next) to `FusedGrArgs`; left `<2560, 4, 320>` 100% untouched; added `gr_alt` instantiation for `<2048, 4, 256>`.
  - `qsa_decode_attn.cu`: kept `G=12, DENSE=false` untouched; added `attn_chunk_multi_g_kernel<GG, KV_MODE, HOST, DENSE>` + `attn_merge_multi_g_kernel<GG>` for `G=8` (sparse + dense) and `G=12` (dense). `DENSE=true` (`ids==nullptr`) reads `n_ids = step[kStepNKv]` and loops over bounded `n_chunks` splits (`<= 32` -> O(1) ~8.5 MiB scratch up to 262K context, BasinKV `HOST=true`, CUDA-Graph capturable).
  - `qsa_prompt_attn.cu`: templated `prompt_attn_kernel<KV_MODE, PF, HOST, GG=G, DENSE=false>` for `G=8` and/or `DENSE` (`ids==nullptr`) through INT8/FP16 tensor-core `mma16816` with BasinKV `HOST=true`.

### 2.2 Commit 2 — `M10-B2`: `CompositionHook` + `BulkPrefillPass` + `hydragen_serve.cpp` Multi-Model Wiring
- **All 5 `qwen35moe` Pre-Code Catches Implemented:**
  - **Catch 1 (MTP skip):** `blk.40.*` skipped at `ModelCore::open()` via trunk `g_.n_layers`; `nextn_predict_layers` subtracted.
  - **Catch 2 (Indexer guard):** `idx_pool_f16` check, `st.idx_*` allocations (`0 B`), `gather_indexer`/`scatter_indexer`, `idx_snap` in `begin_window`/`commit_speculative`, `dyn_for::max_cells` (`0` when `!has_indexer` so `max_cells` never collides with `N=2048` in `§337` graph edit tables), `want_qsa_snap`, and `qsa_step_fill` all cleanly guarded on `g.has_indexer()`.
  - **Catch 3 (Plain pre-norm `hc=0`, zero PLE, `output_norm`):** `HC_BUF = has_hc ? HC : 1`, direct `gather_dev` into `R_` without broadcast, `add_inplace(R, bo)` + `native_qsa_rms_norm_weighted(R, attn_norm / post_attention_norm / output_norm)` across `CompositionHook` and `BulkPrefillPass`, `shared_ple = E.rg.has_ple ? E.hook.ple_table() : nullptr` for `C=4` Ping-Pong, and direct-GGUF last-shard PLE auto-assign gated on `per_layer_token_embd.weight` existence.
  - **Catch 4 (Dense causal GQA `kGqa`):** `cap_ = has_idx ? ... : 2048`, `ids = nullptr` passed to `qsa_decode_attn_batch` and `qsa_prompt_attn_batch` over untouched `PagedKvPool` + `BasinKV` (`HOST=true`) + `F5` staged prefill.
  - **Catch 5 (Mixed quant formats & `gdn_silu`):** `Q8_0` dense/embed/head + `F32` norms/router/shexp_gate/ssm_* (`WeightTable::load_gguf` promotes `ssm_alpha/beta`, `ffn_gate_inp`, `ffn_gate_inp_shexp` to BF16 and keeps norms/conv/a/dt F32) + mixed `Q4_K`/`Q5_K`/`Q6_K` routed experts routed through `fused_q36::experts_native_ext` in `BulkPrefillPass` and `ExpertPool` in decode; `gdn_silu_gate` plumbed into both `gdn_step_norm_multi` and `v2ffn::gdn_out_norm_f16`; `g.rms_eps` and `g.rope_freq_base` plumbed through decode and prefill; multi-size router dispatch (`512/10` -> `native_router_top10*`, `256/8` -> `native_router_topk`, general -> `router_top10`).

---

## 3. Phase 1 Offline Gate Receipts (Windows `W1-Rel` + Local RTX 3090)

### 3.1 Windows `W1-Rel` Build & Binary Hygiene
- **Build dir:** `C:\DevOps\HydraGen\build-m10b-win-rel` (MSVC `14.44.35207`, CUDA `13.5`, Ninja, Release, `-DSTRATA_WINDOW_MAX_T=16 -DCMAKE_CUDA_ARCHITECTURES=86`)
- **`BUILD_RC=0`** (0 warnings in `hydragen_serve.cpp`, `bulk_prefill.cpp`, `model_core.cpp`, `qwen4_exp_adapter.cpp`, `qwen35_moe_adapter.cpp`, `composition.cpp`; 0 new warnings introduced in modified TUs)
- **`hydragen_serve.exe`:** `73,952,768` bytes | MD5 `F376CC99459BCB95AC8DC5DC3153D942` | SHA256 `1CC200CD543AD3372BF4E5E0CF89F26EED67E9B0142139A98E9C24C5555B2545`
- **`hydragen_v2_core_test.exe`:** `74,544,640` bytes | MD5 `2111F8A8D31D7E6FC8DE4A1F37298EEF` | SHA256 `C150EE8ACE0D3D88644819E9395FD7CEC034B42B12AEB49C1AD7D0FDEB354EE0`
- **`dumpbin /dependents`:** **0** `nvcuda.dll` in both executables; **0** `strata_engine` static link dependencies in `build.ninja`.

### 3.2 Local RTX 3090 Unit Suite (`hydragen_v2_core_test.exe --unit`)
- **`UNIT_RC=0` — `== unit: PASS (0 failures) ==`**
- **`[m10 multimodel_exec]` verbatim scorecard:**
  - `native_router_topk(256, 8)` direct GPU vs CPU reference parity: **PASS**
  - **`qwen36_35b_a3b` (synthetic `Qwen3.6-35B-A3B` / `qwen35moe`, 4 trunk layers `3 GDN + 1 dense GQA` + trailing MTP `blk.4.*`, mixed `Q4_K`/`Q5_K`/`Q6_K`, `Q8_0` dense/embed/head, `rope_freq_base=1e7`, `gdn_silu=true`, `hc=0`, `idx=0`):**
    - Independent FP32 CPU reference: **`max_rl2 = 0.0205`**, **`min_cos = 0.999791`**, `greedy = 7/8` (single near-tie within `< 0.05 * rms`)
    - `BulkPrefillPass` (70 tokens crossing 64-tok page boundary, `fused_q36` + dense GQA `qsa_prompt_attn_batch`) vs decode: **`bulk_rl2 = 0.0110`**, exact greedy match
    - `§337` CUDA Graph capture & replay: **`cap = 1`, `rep = 32`**, `0` wait nodes, `0` spin-wait (`0x0c`) nodes, `0` repatch failures
    - `C=4` Ping-Pong (Lane A owning + Lane B borrowing with `shared_ple=nullptr`): **PASS** (`rel_l2 < 0.01`, exact greedy)
    - `BasinKV` `HOST=true` dense GQA decode + `StateIOService` hybrid checkpoint/restore: **PASS** (`rel_l2 < 0.03`, exact greedy, `0` leaks)
    - MTP `blk.4.*` skip verified absent from `WeightTable`
  - **`qwen4_35b_a3b` (synthetic `Qwen4-35B-A3B` / `q4_lite` / `qwen4exp`, 4 layers `3 GDN + 1 sparse QSA`, `N=2048, HC=4, LR=256, G=8`, mixed `Q4_K`/`Q5_K`/`Q6_K`, `rope_freq_base=1e6`, `gdn_silu=false`):**
    - Independent FP32 CPU reference: **`max_rl2 = 0.0081`**, **`min_cos = 0.999967`**, **`greedy = 8/8`**
    - `BulkPrefillPass` (70 tokens) vs decode: **`bulk_rl2 = 0.0105`**, exact greedy match
    - `§337` CUDA Graph capture & replay: **`cap = 1`, `rep = 32`**, `0` wait/spin/repatch failures
    - `C=4` Ping-Pong + `BasinKV` `HOST=true` + `StateIOService`: **PASS** (`0` leaks)
  - **Refusal hygiene:** Unsupported `G=6` (`qwen35moe`) and `n_embd=1536` (`qwen4exp`) fail fast in `ModelCore::open()` with descriptive error and `0` leaks.
  - **Pool leaks across all models & tests:** **0** (`VramPool`, `PagedKvPool`, `StreamStatePool`, `BasinKvHostArena`, `StateIOService`).

### 3.3 Offline Python Regression Suites
- `engine/serve/test_m10_direct_gguf.py`: **4/4 PASS** (`0` fail, `0` error)
- `bench/agentic/tests`: **175/175 PASS** (`0` fail, `0` error)
- `engine/serve/test_abort_sync.py`: **3/3 PASS** (full `engine/serve` discovery unchanged from `main`; zero Python files touched in `M10-B`).

---

## 4. Phase 2 Live `the Linux RTX 3080 Ti 12 GB test host` `T=16` Verification Receipts (Stages 1–4 — FULL PASS)

### 4.1 Rig Provenance & Single Frozen Binary Pins (`c50ef7b4`)
- **Host / GPU / Boot ID:** `the Linux RTX 3080 Ti 12 GB test host` (RTX 3080 Ti 12 GB `sm_86`, CUDA `13.1.115`, GCC `15.2.0`), `boot_id=ea653ca2-4f60-4d21-9244-87ba70c4d001` (unchanged across entire Phase 2).
- **Power Clamp (read-only):** `260.00 W` / `enforced=260.00 W`, `gpu-management.service=active` (zero `-pl` / `-lgc` calls).
- **Production Service:** `<workspace>/hydragen` untouched at `v0.2.2 @ 00746f0b`, `hydragen.service=inactive`.
- **Env & Build Hygiene:** `STRATA_WINDOW_MAX_T:STRING=16` asserted in `CMakeCache.txt`; `HYDRAGEN_V2_RES_VERIFY` and `HG_RES_VERIFY` explicitly unset on every boot; `/var/tmp/bench.lock` held and released cleanly (`LOCK_FREE`, `0` GPU processes at close).
- **Surgical Phase 2 Fix (`c50ef7b4`, 1 file `hydragen_serve.cpp` `+11/-3`):** Stage 3A caught `bc.shared_ple` passing an unopened `PleTable*` to `hook_b` when booting a `qwen4exp` model without a PLE shard under default-ON `Ping-Pong`, plus an early-exit `return 3;` before `E.state_io.close()`. Fixed by guarding `bc.shared_ple = (E.hook.ple_table() && E.hook.ple_table()->is_open()) ? E.hook.ple_table() : nullptr;` and adding `fail_pp` clean teardown.
  - **Windows `W1-Rel` (`c50ef7b4`):** `hydragen_serve.exe` `BUILD_RC=0`, `0` warnings, `0` `nvcuda.dll`, `0` `strata_engine`, MD5 `FA45E95FDAAE7F7CE2ECB6A22B08D48D`, SHA256 `289F37D2EBF8E4D19D9E056C1F012D924FB2A95BD950F5D1A5491498C5FDD3AB`.
  - **Linux `the Linux RTX 3080 Ti 12 GB test host` `T=16` (`c50ef7b4`, canonical frozen binary):**
    - `hydragen_serve`: MD5 **`78e7baafdcb65e064b4022de41e987e6`**, SHA256 **`9d7cb394cd6a0a67ba078ac33c8757080ddfbc0586a109b2e010b5c4cb42909b`** (`0` warnings in `hydragen_serve.cpp`; asserted `md5_before == md5_after` around every Stage 3, Gate 2, and Stage 4A re-anchor boot).
    - `hydragen_v2_core_test` (unchanged between `63d4299e` and `c50ef7b4`): MD5 **`7a1d18ac4cda2e3db867c83b0e9859b5`**, SHA256 `0e8f5c4fbaa759787322189c579560c40729e4904c418f586913d9f98e8d7cdc`.
    - Pre-fix `63d4299e` `hydragen_serve` (Stage 1 G2, Stage 2 perf, Stage 4 full 4A/4B/4C): MD5 `80429bd6be49b9d19c3820e796f6326a`.

### 4.2 Stage 1 — Gate 1 + `2x --unit` + Gate 2 `8/8` (`Qwen3.8-Flash-Next`)
- **Gate 1 (`tools/gate1_run.sh --base-ref 6fc4060b`):** **`G1_RC=0` (`GATE1 PASS`)**, `registered=280` (`gpu=118`, `cpu=162`, `slow_kernel=16` auto-triggered via modified kernel files, `unlabeled=0`, `passA=668s`, `passB=90s`), exact failing set `{cuda_spill_guard, ple_parity}`. Verified `prefill_fused_q36_test` (`34.52s`), `prefill_fused_q36_test_hostblobs` (`1.72s`), and `hydragen_v2_core_unit` (`9.46s`) all **Passed**.
- **`2x hydragen_v2_core_test --unit`:** `r1 == r2 == 0`, **`RAW_DIFF_LINES=0`**, **`NORM_DIFF_LINES=0`**:
  - `qwen36_35b_a3b`: `CPU-ref max_rl2=0.0205 min_cos=0.999791 greedy=7/8 bulk_rl2=0.0113 graphs cap=1 rep=32 PASS`
  - `qwen4_35b_a3b`: `CPU-ref max_rl2=0.0081 min_cos=0.999967 greedy=8/8 bulk_rl2=0.0104 graphs cap=1 rep=32 PASS`
- **Gate 2 `8/8` (`Qwen3.8-Flash-Next`, default-ON, verified on `63d4299e` AND re-anchored on `c50ef7b4` MD5 `78e7baaf`):** **`G2-VERDICT: PASS (8/8)`**, exact full 64-hex banks (`0.000e+00` zero-drift):
  - `x_pin-r1/r2`, `l_pin-r1/r2`: `8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d`
  - `x_up-r1/r2`, `l_up-r1/r2`: `5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae`
  - All 8 arms: `nan=0`, `leaks=0`, `refused=0`, `clearing=0`, `spin_wait_nodes=0`, `repatch_failures=0`, `md5_before == md5_after`.

### 4.3 Stage 2 — `Qwen3.8-Flash-Next` Zero-Tax Performance (`<= 1%` vs `M10-A` `6fc4060b`)
| Metric (3-rep median) | `M10-A` (`6fc4060b`) | `M10-B` (`63d4299e`) | Delta | Verdict |
|---|---:|---:|---:|---|
| `READY` wall (`s`) | 22.01 | 22.01 | `0.00 s` | PASS |
| `PRIME` (`16,763` tok) `prefill_tps` | 2,202.30 | 2,197.90 | **`-0.20%`** | PASS (`<= 1%`) |
| `PRIME` (`16,763` tok) `ttft_ms` | 7,611.70 | 7,626.70 | **`+0.20%`** | PASS (`<= 1%`) |
| `C=1` raw decode `dec_tps` | 47.39 | 47.65 | **`+0.55%`** | PASS |
| `C=1` raw decode `wall_tps` | 43.87 | 44.10 | **`+0.52%`** | PASS |
| `C=4` concurrent `fleet_tps` | 66.50 | 66.34 | **`-0.24%`** | PASS (`<= 1%`) |
| `C=4` `med_stream_dec_tps` | 18.79 | 18.79 | **`+0.00%`** | PASS |

- `graph: active_keys=3 captures=3 replays=76032 repatch_failures=0 eager_fallbacks=0 spin_wait_nodes=0` · `census: refused=0 split_violations=0 leaks=0`.

### 4.4 Stage 3 — Live Full-Topology `Qwen4-35B-A3B` (`40 = 30 GDN + 10 QSA`, `256` Experts Top-8, `c50ef7b4` MD5 `78e7baaf`)
- **Stage 3A (Direct `--gguf`, `Ping-Pong ON`, live `ExpertCache`):**
  - `READY in 10.01 s` (`bc.shared_ple=nullptr`, `expert_cache_mib=7830`, dynamic `ResidencyService` warm-up `hit=139,489 / look=238,080 = 58.59%`, `plan_rejects=0`).
  - `C=1` greedy x2: exact self-repro (`exact=True`, `ct=32`, `wall=2.069s / 1.170s`).
  - `C=4` concurrent `Ping-Pong`: `4/4` HTTP 200 (`cts=[32, 32, 32, 32]`, `wall=5.057s`, `graph_b_captures=1`, `graph_b_replays=40`, `graph_b_spin=0`, `graph_b_repatch_fail=0`).
  - `>24K` `BasinKV` spill (`pt=27,739`, `ct=16`, `wall=7.871s`): `pages_spilled=177`, `bytes_d2h_mib=121.0`, `ckpt_refused=0`, `leaks=0`.
  - Exit census: `repatch_failures=0`, `spin_wait_nodes=0`, `split_violations=0`, `leaks=0` across all pools.
- **Stage 3B (`use_hits=1` GPU `ExpertCache` vs `use_hits=0` `--no-hits` CPU `ExpertPool` @ `(2048, 512, top-8)`):**
  - `s3b-hits`: `hit=73,573 / look=146,880 (50.09%)`, `35.08 ms/window`, `leaks=0`.
  - `s3b-nohits`: `hit=0 / look=0 (0.00%)`, `75.28 ms/window`, `leaks=0`.
  - **Result:** **`EXACT_TIDS=True`**, **`EXACT_TLINES=True`**, `16/16` identical token IDs (`[98, 1, 255, 443, 218, 329, 193, 171, 281, 126, 452, 210, 471, 144, 367, 496]`) at **2.15x** speedup on GPU hits!
- Temporary `synth_q4lite_40L_256E.gguf` deleted immediately after Stage 3 (`/` back to `49G` free / `48%`).

### 4.5 Stage 4 — Live Real Published `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` (`qwen35moe`, Direct `--gguf` Only)
- **Artifact:** `<workspace>/.models_backup/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` (`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`, rev `5bc3e238d916f48a861bac2f8a1990a0e9b7e98d`, `22,853,663,008 B`, `41 - 1 = 40` trunk layers, `blk.40.*` MTP skipped, embedded GGUF tokenizer `248,320` vocab + `8,057`-char chat template, zero `--pack`).
- **Stage 4A — Reference Parity vs `<workspace>/llama.cpp/build/bin/llama-completion` (CPU `-t 11 --temp 0 --top-k 1 -s 0 -n 64`, identical Jinja-rendered prompts, verified on `63d4299e` AND re-anchored on `c50ef7b4` MD5 `78e7baaf`):**
  - **5/5 EXACT BYTE-FOR-BYTE & TOKEN-FOR-TOKEN MATCH (`186/186` prompt tokens exact, `152/152` generated tokens exact, `543/543` chars exact):**

| Prompt | Prompt Toks (`HG == LL`) | `EXACT_STR` | `char_lcp` | `tok_lcp` | Verbatim Completion (identical on HydraGen & `llama.cpp`) |
|---|---:|---|---:|---:|---|
| `factual` | `30 == 30` | **True** | `69/69` | `15/15` | `The capital of France is Paris, and the Seine River flows through it.` |
| `math` | `33 == 33` | **True** | `228/228` | `64/64` | `To compute the value of $37 \times 48 + 19$, we will follow the order of operations (PEMDAS/BODMAS), which requires performing multiplication before addition.\n\n### Step 1: Compute $37 \times 48$\n\nWe can break this down using the` |
| `code` | `32 == 32` | **True** | `231/231` | `64/64` | ```` ```python\ndef is_prime(n):\n    """\n    Returns True if n is a prime number, False otherwise.\n    \n    A prime number is a natural number greater than 1 that has no positive\n    divisors other than 1 and itself.\n    """\n    if n < 2 ```` |
| `reasoning` | `44 == 44` | **True** | `5/5` | `2/2` | ` Yes.` |
| `multiturn` | `47 == 47` | **True** | `10/10` | `7/7` | `AMBER-7429` |

- **Stage 4B — `C=1` & `C=4` Concurrent Serving (`Ping-Pong`, `shared_ple=nullptr`) & Throughput Census:**
  - `READY`: **`10.01 s`**
  - `PRIME` (`14,738` tok, 3-rep median): **`2,633.9 tok/s`** (`ttft = 5,595.4 ms`; reps `2,630.9 / 2,633.9 / 2,635.1`)
  - `C=1` raw decode (`128` tok, `ignore_eos=true`, 3-rep median): **`98.16 dec_tps`** / **`92.35 wall_tps`** (`~8.3x` CPU `llama.cpp` `11.8 tok/s`)
  - `C=4` concurrent (`Ping-Pong`, `4x128` tok, 2-rep median): **`157.12 fleet_tps`** / **`46.99 med_stream_dec_tps`** (`graph_b_captures=1`, `graph_b_replays=9,040`, `graph_b_spin=0`, `graph_b_repatch_fail=0`)
  - Dynamic `ExpertCache` (`7,973 MiB` VRAM tier, zero `--expert-profile`): warmed dynamically to **`85.92%` overall hit rate** (`490,205 / 570,560`, `plan_rejects=0`).
- **Stage 4C — `37.6K` `BasinKV` Spill + Needle (`NEEDLE-M10B-Q36-9184` ~tok 500) + Warm Follow-Up (`B1`+`B2`+`F5` + Dense GQA `HOST=true`):**
  - **6/6 `FOUND=True` (`NEEDLE-M10B-Q36-9184` exact):**
    - Turn 1 cold (`pt=37,641`, `cached=0`): **`FOUND=True`**, `wall=27.208s`
    - Turn 2 warm (`pt=37,638`, **`cached=35,840`**): **`FOUND=True`**, **`wall=3.303s` (`8.2x` speedup)**
    - `C=4` shared-prefix wave (`pt=37,646–37,649`, **`cached=35,840` on all 4**): **`4/4 FOUND=True`**, `wall=13.571s`
  - `BasinKV` exit census: `streams_spilled=1`, `pages_spilled=332`, `bytes_d2h_mib=214.0`, `peak_vram_kv_mib=165.0`, `peak_host_kv_mib=214.0`, `hits=140`, `dup_avoided=140`, `ckpt_refused=0`, `copy_fails=0`, `leaks=0`.
  - Overall exit census: `graph replays=35,880 repatch_failures=0 eager_fallbacks=0 spin_wait_nodes=0`, `state_io checksum_fails=0 leaks=0`, `census refused=0 split_violations=0 leaks=0`.

