# HydraGen v0.3.0 — Stage M10-B Multi-Model Execution Report (`M10-B1` + `M10-B2`)

- **Branch:** `feat/m10b-multimodel-v030` (cut from `origin/main @ 6fc4060b60d32f2eddbb9cb833ccebac1888ee0a` after `M10-A` `--no-ff` merge)
- **Status:** Phase 1 Offline Implementation + Windows `W1-Rel` + Local RTX 3090 `--unit` + Python Gates **COMPLETE (HOLD for Architect line-by-line review before Phase 2 live `ms01` T=16 verification)**
- **Zero-Disruption Compliance:** ZERO `ms01` GPU/build/service touches during Phase 1 (`hydragen.service` stopped & untouched at `v0.2.2 @ 00746f0b`); local Windows `:8080` untouched.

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

## 4. Phase 2 Plan (Pending Architect Review GO — Not Yet Started)
Once Architect approves this Phase 1 diff line-by-line:
1. Build ONE canonical Linux `T=16` binary on `ms01` (`/var/tmp/hydragen-m10b/build-m10b-tests`, `-DSTRATA_WINDOW_MAX_T=16` asserted per `§528`, read-only `260.00 W` clamp & boot-id verified).
2. Run Gate 1 (`ctest`, exact `{cuda_spill_guard, ple_parity}` + `hydragen_v2_core_test --unit` r1=r2=0 rep-diff 0 including `[m10 multimodel_exec]`).
3. Run Gate 2 (`Qwen3.8-Flash-Next` default-ON `8/8` exact vs `8c14097c`/`5994c3dc` proving `0.000e+00` zero-drift + `<= 1%` perf delta).
4. Run live `Qwen3.6-35B-A3B` Direct GGUF end-to-end smoke + parity + `C=4` Ping-Pong + `BasinKV` + `StateIO` verification on `ms01` (if real `Qwen3.6-35B-A3B` GGUF is present on `ms01` or via canonical smoke).
