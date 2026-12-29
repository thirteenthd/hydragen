# HydraGen v0.4.0 Stage 3 (M15) Report: High-VRAM Fastpaths & Fused Multi-Target LoRA

## Status

- **Phase 1 (Static Integration & Contract Verification):** Complete and audited (`0` defects) at `e9d9c6fbd9279168de0e27c39bebec613c1279c9` on `feat/v040-m15-highvram-and-lora` (`14`-file fence off `origin/main @ f8df32a1`).
- **Phase 2 (Dual-Platform Build & GPU Certification at `e9d9c6fb`):** Executed across Windows `W1-Rel` (`24 GB` GPU, `T=16`) and Linux `Release` (`12 GB` GPU, `T=16`, `86-real`). Stages 2.1, 2.2 Leg A (`5/5`), and 2.2 Leg B (`2/2`) passed completely; Stage 2.3 base invariance (`0.000e+00`) and composed `D3 + LoRA` passed, while the `250`-pair full-dense LoRA steady-state overhead measured above the `<= 2.0%` target (`+13.02%` fused vs `+14.25%` unfused in the `98.46 tok/s` warm regime, root-caused below for Architect disposition).
- **Engine Version:** `HYDRAGEN_VERSION` remains `"0.3.6"` (no version bump or tag cut).

## Campaign Scope (14-File Fence)

### Wave 1 (Merged at `7cd9dd15`)
- **Lane 1 (`M15-B` Fused Multi-Target & Vectorized MoE LoRA, `b80911f5`):**
  - `engine/include/hydragen/lora_adapter.hpp`
  - `engine/src/hydragen/lora_adapter.cpp`
  - `engine/src/hydragen/lora_kernels.cu`
- **Lane 2 (`M15-A` `dev_hit_plan` `T=16` & Auto-Tiering Env Law, `58796992`):**
  - `engine/cmake/hydragen_v2.cmake`
  - `engine/include/hydragen/hg_env.hpp`
  - `engine/include/hydragen/dev_hit_plan.hpp`
  - `engine/src/hydragen/dev_hit_plan.cu`

### Wave 2 (Merged at `e9d9c6fb`)
- **Lane 3 (`461569cc` + audit fixup `cf41fe63`):**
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

## M15-B: Fused Multi-Target A+B LoRA & Host-Transposed Vec4 MoE LoRA

- **Batched dense LoRA call sites:**
  - GDN (`composition.cpp`): batches `{kAttnQkv, kAttnGate}` into one `lora_k::dense_multi_add_f32` launch when active (zero-LoRA path keeps exact original `mm` launch order).
  - QSA (`composition.cpp`): batches `{kAttnK, kAttnV, kAttnQ}` into one `lora_k::dense_multi_add_f32` launch ahead of `norm_rope(kcur_)` when active.
  - Shared Expert (`composition.cpp` `post_publish`, `ws_capture_key`, and `bulk_prefill.cpp`): batches `{kShGate, kShUp}` into one `lora_k::dense_multi_add_f32` launch on `sh_stream_`.
- **Static launch-count analysis (40-layer, 250-pair dense LoRA):**
  - Unfused 2-stage `A` + `B` launches: `250 * 2 = 500` launches/token.
  - Fused multi-target single-launch `A+B` (`k_lora_fused_ab`): `160` launches/token (`3.125x` launch reduction).
- **MoE LoRA:** Host-transposes `B` -> `B_T_all` `[n_expert, rank, n_embd]` at load time in `GpuLoraAdapter::add_moe_exps` so `k_lora_moe_b_vec4_f32` reads with coalesced 128-byte warp transactions.

---

## Phase 2 Measured Certification Receipts (Frozen `e9d9c6fb`)

### Stage 2.1: Dual-Platform Build & Regression Gates (`PASS`)

| Platform / Gate | Build / Binary Receipts | Result |
|---|---|---|
| Windows x64 `W1-Rel` (`T=16`, `86-real`, `24 GB` GPU, MSVC 19.44 + CUDA 13.5) | `hydragen_serve.exe` (`50,004,992 B`, md5 `f96c2d20aeddb4217a0e9fdaf9729e7e`); `hydragen_v2_core_test.exe` (`51,079,680 B`, md5 `d7dee210e68abd7f4069ac74bc92a43c`) | `BUILD_RC=0` (160/160); `--unit` **PASS (`0` failures)** incl. `[m15 high_vram_and_fused_lora]` |
| Linux x64 `Release` (`T=16`, `86-real`, `12 GB` GPU, GCC 15.2 + CUDA 13.1) | `hydragen_serve` (`59,133,488 B`, md5 `ba9590082962d8b861e29fed00111642`); `hydragen_v2_core_test` (`60,769,752 B`, md5 `682fc50332ff14201ec05fe5e0add337`) | `BUILD_RC=0` (716/716) |
| Linux `2x HG_RES_ASYNC=0 --unit` | Same `682fc503...` binary | **PASS (`0` failures)**, `UNIT_2X_DIFF=BYTE_IDENTICAL` |
| Linux `--mtp-pool-latch` | Same `682fc503...` binary | **PASS (`0` failures)** |
| Linux `ctest -L cpu -j 8` (quiesced) | `162` CPU tests | **PASS (`rc=0`)** |
| Linux Gate 1 (`tools/gate1_run.sh`) | `282` registered (`120` gpu, `162` cpu, `44` serial, `238` parallel, `0` unlabeled) | **PASS (`GATE1 RC=0`)**, exact known-fail set `{cuda_spill_guard, ple_parity}` |
| Linux Gate 2 (`8/8` on `12 GB` `Flash-Next`, default `auto` env) | `x_pin`/`l_pin`: `8c14097c925655ef`; `x_up`/`l_up`: `5994c3dc0af604fc` | **PASS (`8/8`)**, exact `§462` SHA-256 banks, **`0` M15/whole_step/m7a stderr lines** |

### Stage 2.2 Leg A: Forced-ON `M7-A` + `D3` Bit-Exactness (`HG_RES_ASYNC=0`, `5/5 PASS`)

Comparing `HG_M7A_FAST_COMBINE=0 HG_WS_SM_WAIT=0` vs `HG_M7A_FAST_COMBINE=1 HG_WS_SM_WAIT=1` (`64` greedy tokens/arm, `12 GB` GPU):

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

### Stage 2.3: Real `40L` `Qwen3.6-35B-A3B` `250`-Pair Full-Dense LoRA (`rank=16`, BF16, `36.59 MiB` VRAM)

- **Base invariance (`lora=base` vs no `--lora`):** **100% bit-exact (`0.000e+00`)** across both cold and warmed runs.
- **Composed `D3 + LoRA` (`HG_WS_SM_WAIT=1` vs `0`, `HG_LORA_FUSED=1`, `HG_RES_ASYNC=0`):** **100% bit-exact**, `ws={captures:1, replays:63, repatch_failures:0, fallbacks:0}`, `leaks=0`.
- **Steady-state warm `C=1` decode benchmark (`2` warmup + `3` timed `256`-token reps, `HG_RES_ASYNC=0`, `--residency-swaps 1024`, `91.55–92.10%` expert hit rate):**

| Arm | Median `tok/s` (`reps`) | `ms/tok` | Delta vs Arm 0 | Overhead `%` |
|---|---|---|---|---|
| Arm 0: No `--lora` | `98.46 tok/s` (`98.46, 99.56, 98.21`) | `10.156 ms` | baseline | `0.00%` |
| Arm 1: `--lora` active, `HG_LORA_FUSED=0` (`500` launches/tok) | `84.43 tok/s` (`85.69, 84.36, 84.43`) | `11.844 ms` | `+1.688 ms` | `+14.25%` |
| Arm 2: `--lora` active, `HG_LORA_FUSED=1` (`160` launches/tok) | `85.64 tok/s` (`84.89, 85.64, 85.90`) | `11.677 ms` | `+1.521 ms` | `+13.02%` (`-0.167 ms` vs Arm 1) |

- **Cold `0`-slot-resident control (`--residency-swaps 0`, zero swap confound):** Arm 0 `43.85 tok/s` (`22.805 ms`), Arm 1 `42.31 tok/s` (`23.635 ms`, `+0.830 ms` / `+3.53%`), Arm 2 `42.15 tok/s` (`23.725 ms`, `+0.920 ms` / `+3.89%`).
- **Fused vs unfused greedy token parity:** Exact match through token `80/256` (cold) and `34/256` (warm), after which FP32 associative rounding (`< 1e-5f` between 8-warp `warp_reduce_sum` and 128-thread `block_reduce_sum_128`) flips a near-tie greedy argmax deterministically across all reps.
- **Root-cause analysis of Stage 2.3 overhead (`+13.02%` vs `<= 2.0%` target):**
  1. **Residency-swap confound in the warm `12 GB` run:** Random `[-0.02, 0.02]` BF16 LoRA weights shifted the generated token trajectory, adding `+520` residency swaps (`8,867` vs `8,347`, `+954.5 MiB` H2D copies) and `+111.1 ms` CPU pool time on the 47%-resident `12 GB` card (`~0.6–0.7 ms/tok` of the `1.521 ms/tok` delta).
  2. **Pure kernel overhead (`~0.85–0.92 ms/tok` even with zero swap confound):** Inside `§337` CUDA graphs, `k_lora_fused_ab` with `kFusedOut4PerCta = 512` (`2,048` floats/CTA) launches only **`1` CTA** for `out_dim <= 2048` (`SsmOut`, `AttnO`, `ShGate`, `ShUp`, `ShDown`, `K`, `V`), **`2` CTAs** for `4096` (`Gate`), and **`4` CTAs** for `8192` (`QKV`, `Q`) on an 80-SM GPU (`1.25–7.5%` SM occupancy), starving L2/DRAM bandwidth when streaming `36.59 MiB` of LoRA weights (`0.042 ms` theoretical floor at full bandwidth). Smaller CTA tiling (`kFusedOut4PerCta = 64` or `32`) or split-K / high-occupancy multi-target dispatch is the targeted Phase 2b lever if Architect opts to chase the `<= 2.0%` bar before landing.
