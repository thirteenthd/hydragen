# HydraGen v0.4.0 Stage 3 (M15) Report: High-VRAM Fastpaths & Fused Multi-Target LoRA

## Status

- **Phase 1 (Static Integration & Contract Verification):** Complete on branch `feat/v040-m15-l3-integration-and-tests`.
- **Phase 2 (GPU Build, Unit Suite & Benchmarks):** `PENDING PHASE 2 GPU RUN` -- no C++/CUDA compilation or GPU execution has been run in Phase 1.
- **Engine Version:** `HYDRAGEN_VERSION` remains `"0.3.6"` (no version bump or tag cut).

## Campaign Scope (14-File Fence)

### Wave 1 (Already Merged at `7cd9dd15`)
- **Lane 1 (`M15-B` Fused Multi-Target & Vectorized MoE LoRA):**
  - `engine/include/hydragen/lora_adapter.hpp`
  - `engine/src/hydragen/lora_adapter.cpp`
  - `engine/src/hydragen/lora_kernels.cu`
- **Lane 2 (`M15-A` `dev_hit_plan` `T=16` & Auto-Tiering Env Law):**
  - `engine/cmake/hydragen_v2.cmake`
  - `engine/include/hydragen/hg_env.hpp`
  - `engine/include/hydragen/dev_hit_plan.hpp`
  - `engine/src/hydragen/dev_hit_plan.cu`

### Wave 2 (Lane 3 Integration, Tests & Report)
- `engine/include/hydragen/composition.hpp`
- `engine/src/hydragen/composition.cpp`
- `engine/src/hydragen/bulk_prefill.cpp`
- `engine/src/hydragen/hydragen_serve.cpp`
- `engine/src/hydragen/hydragen_v2_core_test.cpp`
- `engine/serve/test_v040_m15_highvram_lora.py`
- `docs/reports/report-m15-highvram-and-lora.md`

---

## M15-A: High-VRAM Auto-Tiering, M7-A Fast Combine & Pure D3 SM-Wait Conditional Graph

### 1. Residency Auto-Tiering Law (`v2_resolve_high_vram_fastpath`)
- Default (`"auto"` / unset): enabled iff `total_routed_experts > 0 && vram_expert_slots * 100 >= 85 * total_routed_experts`.
- Explicit overrides via `HG_M7A_FAST_COMBINE`, `HG_WS_SM_WAIT` (with legacy `HG_M9D_WS_SM_WAIT` fallback), and `HG_LORA_FUSED`.
- On `< 85%` residency hosts (e.g. 12 GB Flash-Next at `4032/24576 = 16.4%`): both `m7a_fast_combine_` and `ws_sm_wait_` resolve `false`, allocating **0 B** of extra whole-step buffers and printing **zero** extra boot stderr lines.

### 2. M7-A Fast MoE Combine
- Pure eligibility predicates `m7a_fused_hits_eligible(...)` and `m7a_all_hit_combine_eligible(...)` exposed in `composition.hpp` and unit-tested directly.
- When enabled, relaxes `fused_hits` floor from `n > 1` to `n >= 1` (up to `T = 16`) and skips `copy_rows_from_mapped` completely on all-hit layer-windows (`pub_entries == n * K`), feeding `hit_out_` directly into `sk::native_moe_combine_multi`.

### 3. Pure D3 (`ws_sm_wait_`) Whole-Step Conditional CUDA Graph
- **Zero retired M9-C dead code:** no background `ws_worker_` thread, no mutex/condition_variable, no `cuGraphAddBatchMemOpNode` / `WAIT_VALUE_32` driver symbols.
- Supports solo `C == 1` (`!pp`) decode and speculative verify windows with `n <= min(MT_, 16)` backed by `kDevHitPlanMaxEntries = 160`.
- Per-visit layout:
  1. `Segment A`: `execute_pre_body(l, s, h_ws_ids_ + l * MT_ * K)` -> fork shared expert onto `sh_stream_` -> `build_dev_hit_plan_and_signal_cuda` (`reply_dev = nullptr`) -> `quantize_q8_1_rows` -> `native_expert_grouped` -> join `sh_stream_`.
  2. `cudaGraphCondTypeIf(size=2)` directly depending on `seg_a_deps` (zero top-level wait node):
     - `THEN` (miss branch): `ws_wait_and_reset_cuda` -> `copy_rows_from_mapped` -> combine.
     - `ELSE` (all-hit branch): direct `native_moe_combine_multi(hit_out_)` with zero wait nodes.
  3. `Segment B`: optional MoE LoRA `add_inplace`, optional `df2_tap_gr`, and last-visit residual fold + `ws_signal_done_cuda(d_ws_doorbell_ + V)`.

### 4. Five Mandatory Multi-Model / Looped / LoRA Invariants
1. **Looped schedule (`M12-A`):** Uses `V = n_visits_` and `phys = visit_phys_[l]` everywhere (`h_ws_doorbell_` / `h_ws_reply_` sized `n_visits_ + 1`, `h_ws_ids_` sized `n_visits_ * MT_ * K`, `res_dev_` remains physical).
2. **Shared-expert width (`M10-B`):** Uses `NFF_EXP = g.n_ff` for routed `exp_L` and `NFF_SH = g.n_ff_shexp` for `shared_expert_multi` and split shared-expert LoRA.
3. **Non-HC & non-indexer (`Qwen3.6-35B-A3B`):** Last-visit residual branches on `!g.has_hyper_connections()`, taps fall back cleanly when `!g.has_hyper_connections()`, and deferred `scatter_indexer` is guarded by `if (g.has_indexer() && sh_.idx_block > 0)`.
4. **LoRA inside D3 graph (`M12-B`):** Mixes `(lora_ && lora_->active())` into `ws_shape` and `ws_sig`, captures device-predicated split shared-expert LoRA on `sh_stream_`, and adds `moe_lora_out_dev_` in `Segment B` before taps and last-visit residual.
5. **Zero-alloc `hook_b`:** `CompositionHook::Config::allow_whole_step_graph = true`, overridden to `false` on ping-pong lane B (`E.hook_b`) so lane B allocates 0 B of whole-step buffers even on 24 GB+ GPUs.

---

## M15-B: Fused Multi-Target A+B LoRA & Host-Transposed Vec4 MoE LoRA

- **Batched dense LoRA call sites:**
  - GDN (`composition.cpp`): batches `{kAttnQkv, kAttnGate}` into one `lora_k::dense_multi_add_f32` launch when active (zero-LoRA path keeps exact original `mm` launch order).
  - QSA (`composition.cpp`): batches `{kAttnK, kAttnV, kAttnQ}` into one `lora_k::dense_multi_add_f32` launch ahead of `norm_rope(kcur_)` when active.
  - Shared Expert (`composition.cpp` `post_publish`, `ws_capture_key`, and `bulk_prefill.cpp`): batches `{kShGate, kShUp}` into one `lora_k::dense_multi_add_f32` launch on `sh_stream_`.
- **Static launch-count analysis (40-layer, 250-pair dense LoRA):**
  - Unfused 2-stage `A` + `B` launches: `250 * 2 = 500` launches/token.
  - Fused multi-target single-launch `A+B` (`k_lora_fused_ab`): `160` launches/token (`3.125x` launch reduction, static analysis).
- **MoE LoRA:** Host-transposes `B` -> `B_T_all` `[n_expert, rank, n_embd]` at load time in `GpuLoraAdapter::add_moe_exps` so `k_lora_moe_b_vec4_f32` reads with coalesced 128-byte warp transactions.

---

## Phase 2 Verification Placeholders (`PENDING PHASE 2 GPU RUN`)

| Gate | Target | Status |
|---|---|---|
| CMake + Ninja + CUDA build | Linux / Windows x64 | PENDING PHASE 2 GPU RUN |
| `hydragen_v2_core_test --unit` (`[m15 high_vram_and_fused_lora]`) | CPU + CUDA + 48V/16V D3 + LoRA | PENDING PHASE 2 GPU RUN |
| 12 GB Flash-Next default-OFF regression | 0 B extra VRAM, byte-identical stderr | PENDING PHASE 2 GPU RUN |
| 24 GB+ high-VRAM `M7-A` + `D3` `tok/s` A/B | Forced/auto ON vs OFF | PENDING PHASE 2 GPU RUN |
| `HG_LORA_FUSED=1` vs `0` latency & max abs diff | `< 1e-4f`, `0.000e+00` base rows | PENDING PHASE 2 GPU RUN |
