# HydraGen v0.4.4 Stage M19-R: Rank-Major Residency and Usage Override

- Stage: `M19-R` (Phase 1 **FROZEN**, Phase 2 **PENDING**)
- Base commit: `58422814c7e554a559e9b056b74b434e775b6d10` (`v0.4.3`, `Ledger 604`)
- Branch: `feat/v044-rank-major-residency`
- Version pin: `HYDRAGEN_VERSION = "0.4.3"` (untouched during Phase 1)
- Non-change guarantee: `engine/src/kernels/cpu/pool.cpp` and `tools/package_release.py` have zero diff vs `58422814` (exact 12-file fence: `10 M + 2 A`).

## 1. Wave 1 Commits and 12-File Fence

- Wave 1 Lane 1 (`8b3e81e1`, Pillar A): `engine/include/strata/core/expert_cache.hpp` [M], `engine/src/core/expert_cache.cpp` [M]
- Wave 1 Lane 2 (`eb4145d0` + `0d50b009`, Pillar B): `engine/include/hydragen/hg_env.hpp` [M], `engine/include/hydragen/model_core.hpp` [M], `engine/src/hydragen/model_core.cpp` [M]
- Wave 1 Lane 3 (`278e95ff`, Pillar C): `engine/include/hydragen/residency_service.hpp` [M], `engine/src/hydragen/residency_service.cpp` [M]
- Wave 1 Lane 4 (`44165cc9`, Pillar D): `engine/src/hydragen/composition.cpp` [M], `engine/src/hydragen/hydragen_serve.cpp` [M]
- Wave 1 merge: `ad8d3233` (`ad8d3233b0b6da28e71daffee0b658a9f5c15316`)
- Wave 2 Lane 5 (`38abe4f1 + f453ff88`, merged at `00bbb8c0`): `engine/src/hydragen/hydragen_v2_core_test.cpp` [M], `engine/serve/test_v044_rank_major_residency.py` [A], `docs/reports/report-v044-rank-major-residency.md` [A]

Total diff vs `58422814c7e554a559e9b056b74b434e775b6d10`: strictly 12 files (`10 M + 2 A`).

## 2. Four Architectural Pillars

1. **Pillar A -- Interleaved `ExpertCache` ownership (`expert_cache.{hpp,cpp}`)**
   - Add `set_slot_layer_owners(...)`, `has_interleaved_layer_slots()`, `layer_slots(layer)`, and internal `slot_layers_`, `layer_slots_`, and `slot_occupied_` tables.
   - Preserve `slot_layers_` across `close()` so re-open keeps ownership layout; `invalidate_residency_at_or_above(cap)` drops tail slots while parking per-layer cursors at `lower_bound(ls, cap)` so every layer retains its hot head slots.
   - `rewind_admission_cursors(...)` and `assign_slot(...)` advance past occupied slots cleanly, preventing duplicate physical slot assignment after out-of-order fills.

2. **Pillar B -- Full-tail usage ranking and rank-major water-filling (`hg_env.hpp`, `model_core.{hpp,cpp}`)**
   - Add `hg_rank_major_tier_on()` (default `true`), `hg_usage_override_profile_on()` (default `true`), `hg_usage_override_min_windows()` (default `64`, clamped `>= 1`), and `hg_pcie_wddm_auto_on()` (default `false`).
   - Preserve all `n_layers * n_expert` pairs in `ModelCore::seed_ranking_from_usage(...)`, ranking positive finite scores first per layer and keeping prior-rank tie-break order across the zero/non-positive tail.
   - Water-fill per-layer slot counts by marginal utility inside `open_expert_tier(...)` with hot-head floor first and interleaved tail ownership; `HG_RANK_MAJOR_TIER=0` restores legacy contiguous layer-major layout. Update `warmup_expert_tier_slice(...)` to iterate `layer_slots(l)` under interleaved mode.

3. **Pillar C -- `ResidencyService` `adapt_law=1` `slow_ewma_`, hole-seating, and interleaved fallback (`residency_service.{hpp,cpp}`)**
   - Under `adapt_law == 1`, use a single `Origin::Window`-only loop feeding both `usage_` and `slow_ewma_` so `Origin::Bulk` traffic cannot pollute long-horizon `slow_ewma_`.
   - Score post-shrink hole-seating candidates with `0.70f * u + 0.30f * sl` (falling back to zero when `fallback_ranking` is present and `s == 0.0f`), and update the non-global fallback path to iterate `cache.layer_slots(L)` when `has_interleaved_layer_slots()` is true.

4. **Pillar D -- Matured usage override, `pre_decode` drain, WDDM inert default, and `SpecPilot` band (`composition.cpp`, `hydragen_serve.cpp`)**
   - Guard Windows WDDM (`dprop.tccDriver == 0`) PCIe auto-share as `wddm_inert` (`0 B staging`) unless `HG_PCIE_WDDM_AUTO` is explicitly enabled.
   - Allow matured `expert-usage.bin` (`windows >= hg_usage_override_min_windows()`) to override `--expert-profile` when `hg_usage_override_profile_on()` is true, logging `override_profile=`.
   - Drain borrowed residency (`ck_drain_res(E, "pre_decode")` + `pp_refresh_b(E)`) before first decode step, and widen discrete-GPU `near_full_vram` with `(E.decode_hit_ewma >= 0.82 && E.sp_pool_ms_seen && E.sp_pool_ms_per_row_ewma < 2.2)`. All 7 `serve_ensure_vram_headroom(E, ` guards remain intact.

## 3. Pre-Registered Phase 2 Certification Matrix

### Stage 2.1 -- Build, Unit, CPU, Gate 1, and Gate 2 (`PENDING Phase 2`)

| Gate | Platform / Target | Status | Planned Verification |
| --- | --- | --- | --- |
| Build-Win | Windows MSVC + CUDA | PENDING Phase 2 | Clean build of `hydragen_serve`, `hydragen_v2_core_test`, `hydragen_train_drafter` |
| Unit-Win | `hydragen_v2_core_test.exe --unit` | PENDING Phase 2 | `0` failures; `[v044 rank_major_and_usage]` PASS; `[v043 spec_verify_and_residency]` PASS |
| Build-Lin | Linux GCC + CUDA | PENDING Phase 2 | Clean build of `hydragen_serve`, `hydragen_v2_core_test`, `hydragen_train_drafter` |
| Unit-Lin | `hydragen_v2_core_test --unit` | PENDING Phase 2 | `0` failures; `[v044 rank_major_and_usage]` PASS |
| CPU Suite | `ctest -L cpu` | PENDING Phase 2 | Full CPU regression suite pass |
| Gate 1 | `tools/gate1_run.sh --base-ref 58422814` | PENDING Phase 2 | Full Gate 1 parity and spill checks |
| Gate 2 | `hydragen_serve` | PENDING Phase 2 | `8/8` checks, `0` NaN, `0` leaks, `0` refused |

### Stage 2.2 -- Live Multi-Turn Hit-Rate and Short-Reply Certification (`PENDING Phase 2`)

| Arm | Model | Workload | Status | Primary Metrics |
| --- | --- | --- | --- | --- |
| Baseline | `Qwen3.8-Flash-Next` | `16K+` chunked-prefill multi-turn + short-reply | PENDING Phase 2 | Hit rate, tok/s, TTFT, `0` leaks |
| M19-R | `Qwen3.8-Flash-Next` | `16K+` chunked-prefill multi-turn + short-reply | PENDING Phase 2 | Hit rate delta, tail survival after borrow, `override_profile=1`, `0` leaks |
| Baseline | `40L Qwen4-35B-A3B` | `16K+` chunked-prefill multi-turn + short-reply | PENDING Phase 2 | Hit rate, tok/s, TTFT, `0` leaks |
| M19-R | `40L Qwen4-35B-A3B` | `16K+` chunked-prefill multi-turn + short-reply | PENDING Phase 2 | Hit rate delta, tail survival after borrow, `wddm_inert` on Windows, `0` leaks |
