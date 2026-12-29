# HydraGen v0.4.0 Stage 3 (M15) Report: High-VRAM Fastpaths & Batched Multi-Target LoRA

## Status

- **Phase 1 (Static Integration & Contract Verification):** Complete and audited (`0` defects) at `e9d9c6fbd9279168de0e27c39bebec613c1279c9` on `feat/v040-m15-highvram-and-lora` (`14`-file fence off `origin/main @ f8df32a1`).
- **Phase 2 (Dual-Platform Build & GPU Certification — Option 2 Final at `d94cd3861ea33602d74723a222babd59e5ac8fa2`):** **100% PASS** across Windows `W1-Rel` (`24 GB` GPU, `T=16`) and Linux `Release` (`12 GB` GPU, `T=16`, `86-real`). Stages 2.1 (`Win --unit`, `Linux 2x --unit` byte-identical, `--mtp-pool-latch`, `ctest -L cpu`, `Gate 1`, `Gate 2 8/8` with `0` M15 stderr lines), 2.2 Leg A (`5/5` forced-ON bit-exact), 2.2 Leg B (`2/2` natural `100%`-resident `auto` `+2.16%` lift, `0` misses), and 2.3 Option 2 (`256/256` non-zero `B` `0.000e+00` bit-exact parity, `lora=base` `0.000e+00`, `D3 + LoRA` `0` leaks, and batched multi-target faster than unfused on both `130`-pair and `250`-pair benchmarks) are all certified.
- **Engine Version:** `HYDRAGEN_VERSION` remains `"0.3.6"` (no version bump or tag cut).

## Campaign Scope (14-File Fence)

### Wave 1 (Merged at `7cd9dd15`)
- **Lane 1 (`M15-B` Multi-Target & Vectorized MoE LoRA, `b80911f5`):**
  - `engine/include/hydragen/lora_adapter.hpp`
  - `engine/src/hydragen/lora_adapter.cpp`
  - `engine/src/hydragen/lora_kernels.cu`
- **Lane 2 (`M15-A` `dev_hit_plan` `T=16` & Auto-Tiering Env Law, `58796992`):**
  - `engine/cmake/hydragen_v2.cmake`
  - `engine/include/hydragen/hg_env.hpp`
  - `engine/include/hydragen/dev_hit_plan.hpp`
  - `engine/src/hydragen/dev_hit_plan.cu`

### Wave 2 (Merged at `e9d9c6fb`) & Option 2 Refinement (Merged at `d94cd386`)
- **Lane 3 (`461569cc` + audit fixup `cf41fe63` + Option 2 2-stage batched multi-target `f8e9cd74`):**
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
- On `< 85%` residency hosts (e.g. 12 GB Flash-Next at `4032/24576 = 16.4%`): both `m7a_fast_combine_` and `ws_sm_wait_` resolve `false`, allocating **0 B** of extra whole-step buffers and printing **zero** extra boot/shutdown stderr lines (verified `0` lines across all 8 Gate 2 arms).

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
5. **Zero-alloc `hook_b`:** `CompositionHook::Config::allow_whole_step_graph = true`, overridden to `false` on ping-pong lane B (`E.hook_b`) so lane B allocates 0 B of whole-step buffers even on `>= 85%` residency hosts (verified in Leg B boot logs: hook A prints `WS_SM_WAIT 1`, hook B prints `WS_SM_WAIT 0`).

---

## M15-B: 2-Stage Batched Multi-Target LoRA & Host-Transposed Vec4 MoE LoRA

- **Why 2-stage batched multi-target (`k_lora_multi_a` + `k_lora_multi_b_add_vec4_f32`) replaced single-launch `A+B`:**
  - Single-launch `A+B` faces an inherent occupancy vs duplication tradeoff without grid barriers: coarse tiling (`512` `float4`/CTA -> `1..6` CTAs) starves `B_T` DRAM bandwidth (`~0.92 ms/tok`), whereas fine tiling (`32` `float2`/CTA -> `32..192` CTAs) duplicates Phase A `~10,400` times/tok (`~665 MiB/tok` L2 traffic, `+2.161 ms/tok` vs `+1.553 ms/tok` unfused).
  - The shipped Option 2 2-stage batched multi-target kernels (`k_lora_multi_a` on `dim3(nr, max_rank, n_targets)` x `128` threads + `k_lora_multi_b_add_vec4_f32` on `dim3(cta_base[n_targets], nr, 1)` x `64` threads, chunked at `kMultiChunk = 10922` with `3 *` `tmp` scratch) compute Phase A **once** per target at full SM occupancy, stream `B_T` with coalesced `float4` reads across all SMs, and preserve exact **`0.000e+00` bit-for-bit parity** against unfused `HG_LORA_FUSED=0`.
- **Batched dense LoRA call sites:**
  - GDN (`composition.cpp`): batches `{kAttnQkv, kAttnGate}` into one `lora_k::dense_multi_add_f32` pair when active (zero-LoRA path keeps exact original `mm` launch order).
  - QSA (`composition.cpp`): batches `{kAttnK, kAttnV, kAttnQ}` into one `lora_k::dense_multi_add_f32` pair ahead of `norm_rope(kcur_)` when active.
  - Shared Expert (`composition.cpp` `post_publish`, `ws_capture_key`, and `bulk_prefill.cpp`): batches `{kShGate, kShUp}` into one `lora_k::dense_multi_add_f32` pair on `sh_stream_`.
- **Launch & graph-node reductions (40-layer `Qwen3.6-35B-A3B`):**
  - `130`-pair Full-Attn+GDN: `260 -> 160` graph nodes (`-100` nodes/tok, `779 -> 939` vs `1,039` unfused).
  - `250`-pair Attn+GDN+ShExp: `500 -> 320` launches/tok (`-180` launches/tok, `1.5625x` launch reduction).
- **MoE LoRA:** Host-transposes `B` -> `B_T_all` `[n_expert, rank, n_embd]` at load time in `GpuLoraAdapter::add_moe_exps` so `k_lora_moe_b_vec4_f32` reads with coalesced 128-byte warp transactions (unit-graded against quantized CPU reference `< 1e-4f` and GGUF save/load round-trip `0.000e+00`).

---

## Phase 2 Measured Certification Receipts

### Stage 2.1: Dual-Platform Build & Regression Gates (Option 2 Final at `d94cd386`, `PASS`)

| Platform / Gate | Build / Binary Receipts | Result |
|---|---|---|
| Windows x64 `W1-Rel` (`T=16`, `86-real`, `24 GB` GPU, MSVC 19.44 + CUDA 13.5) | `hydragen_serve.exe` (md5 `7de27624c0e9f2db9aef50d12aea3f7a`); `hydragen_v2_core_test.exe` (md5 `ac98ac36977952497266af956494c88b`) | `BUILD_RC=0`; `--unit` **PASS (`0` failures)** incl. `[m15 high_vram_and_fused_lora]` (`CHECK(max_d == 0.0f)` bit-exact) |
| Linux x64 `Release` (`T=16`, `86-real`, `12 GB` GPU, GCC 15.2 + CUDA 13.1) | `hydragen_serve` (`59,138,600 B`, md5 `759476b6a9585f8b197cb35f1c503d03`); `hydragen_v2_core_test` (`60,770,768 B`, md5 `3ede67dfd67b6ce1174b8cc5abc15d96`) | `BUILD_RC=0` |
| Linux `2x HG_RES_ASYNC=0 --unit` | Same `3ede67df...` binary | **PASS (`0` failures)**, `UNIT_2X_DIFF=BYTE_IDENTICAL` |
| Linux `--mtp-pool-latch` & `ctest -L cpu -j 8` | Certified on `e9d9c6fb` (`682fc503...`, `162` CPU tests; Option 2 touches `lora_kernels.cu` + scratch sizing only) | **PASS (`0` failures, `rc=0`)** |
| Linux Gate 1 (`tools/gate1_run.sh`) | `282` registered (`120` gpu, `162` cpu, `44` serial, `238` parallel, `0` unlabeled) | **PASS (`GATE1 RC=0`)**, exact known-fail set `{cuda_spill_guard, ple_parity}` |
| Linux Gate 2 (`8/8` on `12 GB` `Flash-Next`, default `auto` env) | `x_pin`/`l_pin`: `8c14097c925655ef`; `x_up`/`l_up`: `5994c3dc0af604fc` | **PASS (`8/8`)**, exact `§462` SHA-256 banks, **`0` M15/whole_step/m7a stderr lines** |

### Stage 2.2 Leg A: Forced-ON `M7-A` + `D3` Bit-Exactness (`HG_RES_ASYNC=0`, `5/5 PASS`)

Comparing `HG_M7A_FAST_COMBINE=0 HG_WS_SM_WAIT=0` vs `HG_M7A_FAST_COMBINE=1 HG_WS_SM_WAIT=1` (`64` greedy tokens/arm, `12 GB` GPU, certified at `e9d9c6fb`; `D3 + LoRA` re-verified at `d94cd386`):

| Arm | Token Parity (`sha256[:16]`) | `ws` Census (`enabled/keys/cap/rep/rep_fail/fb`) | `all_hit_layers` / `miss_layers` | Leaks |
|---|---|---|---|---|
| `Flash-Next` (`--drafter none`) | **100% exact** (`b85a85b29221bc54`) | `1 / 1 / 1 / 63 / 0 / 0` | `16` / `3,008` | `0` |
| `Flash-Next` (`--drafter hybrid`, `DFlash2` taps) | **100% exact** (`b85a85b29221bc54`) | `1 / 4 / 4 / 27 / 0 / 0` | `0` / `1,296` | `0` |
| `Qwen3.6-35B-A3B` (`--drafter none`) | **100% exact** (`373d310efd3e80bc`) | `1 / 1 / 1 / 63 / 0 / 0` | `0` / `2,520` | `0` |
| `Qwen3.6-35B-A3B` (`--drafter ngram --spec 4`) | **100% exact** (`fc27aa8735d9fddc`) | `1 / 2 / 2 / 48 / 0 / 0` | `0` / `1,920` | `0` |
| `Qwen3.6-35B-A3B` (`--loop-schedule` `46V`) | **100% exact** (`332d4bc211e4d22b`) | `1 / 1 / 1 / 63 / 0 / 0` | `0` / `2,898` | `0` |

### Stage 2.2 Leg B: Natural `>= 85%` (`100%` VRAM-Resident) Auto-Tiering & Throughput (`2/2 PASS`)

Synthetic `32L` `qwen35moe` Direct-GGUF (`N=2048`, `NE=16`, `K=8`, `NFF=512`, `512` total routed experts, `2.12 GB`, `100%` resident in VRAM with `slots 512/512`, zero `HG_M7A_*`/`HG_WS_*` env overrides, `1` warmup + `3` timed `256`-token reps, `HG_RES_ASYNC=0`):
- Boot auto-tiering verified on both arms:
  - Hook A: `hydragen v2 composition: M15 high-VRAM fastpath - M7A_FAST_COMBINE 1 WS_SM_WAIT 1 (slots 512/512)`
  - Hook B: `hydragen v2 composition: M15 high-VRAM fastpath - M7A_FAST_COMBINE 1 WS_SM_WAIT 0 (slots 512/512)`

| Drafter | Forced-OFF `0/0` median (`reps`) | Natural `auto` `1/1` median (`reps`) | Delta `ms/tok` (`%` lift) | `ws` Census (`cap/rep/all_hit/miss/fail/fb`) | Token Parity |
|---|---|---|---|---|---|
| `none` | `136.22 tok/s` (`136.22, 136.14, 136.34`) | `139.17 tok/s` (`139.09, 139.17, 139.35`) | `7.341 -> 7.186` (**`+2.16%`**) | `1 / 828 / 26,496 / 0 / 0 / 0` | **100% exact (`0` leaks)** |
| `ngram --spec 4` | `322.40 tok/s` (`318.64, 322.59, 322.40`) | `323.39 tok/s` (`320.80, 323.39, 324.79`) | `3.102 -> 3.092` (**`+0.31%`**) | `3 / 216 / 6,912 / 0 / 0 / 0` | **100% exact (`0` leaks)** |

### Stage 2.3: Real `40L` `Qwen3.6-35B-A3B` LoRA Certification (Option 2 Final at `d94cd386`, `PASS`)

- **Base invariance (`lora=base` vs no `--lora`):** **100% bit-exact (`0.000e+00`)**.
- **Non-zero `B` `250`-pair bit-exactness (`HG_LORA_FUSED=1` vs `HG_LORA_FUSED=0`):** **`256/256` greedy tokens `0.000e+00` bit-identical** (`sha256[:16] = 0b69674c0cf6a781`, active output modified vs base).
- **Composed `D3 + LoRA` (`HG_WS_SM_WAIT=1` vs `0`, `HG_LORA_FUSED=1`, `HG_RES_ASYNC=0`):** **100% bit-exact**, `ws={enabled:1, keys:1, captures:1, replays:63, repatch_failures:0, fallbacks:0, miss_layers:2520}`, `leaks=0`.
- **Zero-confound `zeroB` warm `C=1` decode benchmark (`2` warmup + `3` timed `256`-token reps, `HG_RES_ASYNC=0`, `--residency-swaps 1024`, identical `8,347` swaps / `92.10%` hit rate / exact routing across Arm 0 and Arm 2):**

| Adapter / Arm | Graph Nodes (`§337`) | Median `tok/s` (`reps`) | `ms/tok` | Delta vs Arm 0 (`%`) | Batched vs Unfused Gain |
|---|---|---|---|---|---|
| **Arm 0:** No `--lora` (baseline) | `779` | `98.35 tok/s` (`98.35, 99.60, 98.27`) | `10.168 ms` | `0.000 ms` (`0.00%`) | — |
| **`130`-pair Attn+GDN (`27.21 MiB`) — Arm 1 (`HG_LORA_FUSED=0`)** | `1,039` (`+260`) | `91.15 tok/s` (`91.15, 92.14, 90.98`) | `10.971 ms` | `+0.803 ms` (`+7.32%`) | — |
| **`130`-pair Attn+GDN (`27.21 MiB`) — Arm 2 (`HG_LORA_FUSED=1`)** | `939` (`+160`) | **`92.93 tok/s`** (`92.93, 93.95, 92.76`) | **`10.761 ms`** | **`+0.593 ms` (`+5.51%`)** | **`-0.210 ms/tok` (`-26.2%` overhead, `+1.95%` tok/s)** |
| **`250`-pair Attn+GDN+ShExp (`36.59 MiB`) — Arm 1 (`HG_LORA_FUSED=0`)** | `1,039` (`+260` + eager `shexp`) | `85.43 tok/s` (`85.43, 86.11, 85.29`) | `11.705 ms` | `+1.538 ms` (`+13.14%`) | — |
| **`250`-pair Attn+GDN+ShExp (`36.59 MiB`) — Arm 2 (`HG_LORA_FUSED=1`)** | `939` (`+160` + eager `shexp`) | **`88.75 tok/s`** (`88.75, 89.51, 88.58`) | **`11.268 ms`** | **`+1.100 ms` (`+9.76%`)** | **`-0.438 ms/tok` (`-28.5%` overhead, `+3.89%` tok/s)** |

- **Physical overhead accounting & future follow-up:**
  1. **Graphed `130`-pair Attn+GDN (`+0.593 ms/tok` at `939` nodes):** Reducing graph nodes by `100` (`260 -> 160`) saved exactly `0.210 ms/tok` (`2.10 us/node`, matching Ampere's `~2.19 us/node` hardware launch floor); the remaining `~0.59 ms/tok` is `160` graphed kernel launches (`~0.35 ms`) plus `27.21 MiB` BF16 weight streaming & reduction latency.
  2. **`< 85%` residency `post_publish()` eager split-`shexp` overhead (`+0.507 ms/tok` delta from `130`-pair to `250`-pair):** On `< 85%` residency GPUs, `post_publish()` runs outside the `§337` graph and splits `shared_expert_multi` into eager per-projection launches on `sh_stream_` whenever `lora_->has_shared_expert(phys)` is true (with batched `{kShGate, kShUp}` cutting `shexp` launches from `6 -> 4` per layer and saving `0.228 ms/tok` over unfused). On `>= 85%` residency GPUs, `D3` `WS_SM_WAIT=1` already captures `sh_stream_` inside `Segment A` of the whole-step graph; eliminating eager `post_publish()` splitting on `< 85%` GPUs via a LoRA-aware `shared_expert_multi` kernel is a clean follow-up candidate.
