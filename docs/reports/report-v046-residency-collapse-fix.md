# HydraGen Stage M19-X Engineering Report: Expert-Cache Residency Collapse Fix

- Target ledger: `Ledger 609`
- Phase 1 base commit (`origin/main`): `9215cb40dfde986d4bd706800af25d3b030a6610`
- Version pin: `HYDRAGEN_VERSION == "0.4.5"` (unchanged; 0 tags and 0 release cuts in Phase 1)
- Branch fence: 9 files strictly (`7 M + 2 A`)

## 1. Root-Cause Analysis

Under sustained multi-turn traffic and concurrent serving (`C >= 2`), the expert cache residency table could suffer progressive occupancy collapse and abrupt decode TPOT spikes due to six compounding defects:

1. **Slot double-ownership ghost residents (`ExpertCache`).** `assign_slot()` and `replace()` updated `residency_` without maintaining an inverse `slot_owner_` map. Overwriting a slot owned by another `(layer, expert)` or replacing with an already-resident expert could leave stale residency entries pointing to the same physical slot and desynchronize `resident()` from true unique occupancy.
2. **Hole blindness (`cache.resident() < live_slots`).** `ResidencyService::epoch_window_end()` tested `cache.resident() < live_slots` instead of counting unique live slot IDs present in `res`. When ghost residents inflated `resident()`, empty live slots went undetected and unfilled; furthermore, `plan_adapt_law()` / `plan_twoscale_law()` could double-schedule an expert already chosen by `plan_global(..., seat_only=true)`.
3. **Un-drained async swaps across tier moves (`bulk_prefill.cpp`).** `bulk_open()`, `ensure_vram_headroom()`, and `borrow_expert_tail()` could shrink or borrow tail segments while an async residency copy batch was still pending, risking stale slot publication onto reclaimed slots.
4. **Over-aggressive `transition_refill` on zero-hole decode wakeups.** `break_epoch()` forced `transition_refill = true` even when `hole_count == 0`, bypassing `1.12x` hysteresis, bypassing `steady_cap`, and disabling async swap overlap (`amode = false`) during ordinary decode wakeups.
5. **Unbounded `slow_ewma_` drowning out fresh prompts.** In sustained decode traffic, `slow_ewma_` accumulated indefinitely across thousands of windows, overpowering fresh prompt-side `Origin::Bulk` routing mass at turn transitions while stale `count_b_` entries were never cleared on `bulk_open()`.
6. **64-window quiet-cadence adaptation lag.** Under `auto_cadence = true`, once the service entered quiet cadence (`eff_epoch_windows == 64`), an acute miss spike had to wait up to 64 decode windows before re-evaluating residency.

## 2. Four Architectural Pillars & Invariants

### Pillar 1: Bijective Slot Ownership, True Hole Counting & Safe Tier Moves
- Added `slot_owner_` (`[slots_] -> layer * n_expert_ + expert` or `-1`) in `engine/include/strata/core/expert_cache.hpp` and `engine/src/core/expert_cache.cpp`, maintained across `open()`, `open_sized()`, `close()`, `set_slot_layer_owners()`, `admit()`, `assign_slot()`, `replace()`, `clear_residency()`, and `invalidate_residency_at_or_above()`.
- Replaced `cache.resident() < live_slots` with explicit `live_used` / `live_occ` / `hole_count` / `has_holes` computation from `res` in `engine/src/hydragen/residency_service.cpp`.
- Added `already_planned` filtering in `plan_adapt_law()` and `plan_twoscale_law()` so experts queued by `plan_global(..., seat_only=true)` cannot be double-scheduled in the same epoch.
- Drained pending async swaps (`res_svc_.drain_async(xc, res_, err)`) before tier shrink/borrow in `bulk_open()`, `ensure_vram_headroom()`, and `borrow_expert_tail()` in `engine/src/hydragen/bulk_prefill.cpp`.

### Pillar 2: `sync_hole_refill` Gating
- Narrowed synchronous transition handling to `const bool sync_hole_refill = transition_refill && has_holes;`.
- When `sync_hole_refill` is true, `seat_budget = std::max(budget, hole_count)` seats all empty live holes without running unthrottled evictions (`if (!sync_hole_refill)`).
- On zero-hole `break_epoch(0)` wakeups, `sync_hole_refill` is false: `1.12x` hysteresis, `steady_cap`, and async copy overlap (`amode`) remain active.

### Pillar 3: Bounded `slow_ewma_`, Bulk Reset & Turn-1 Invariance
- Added `ResidencyService::reset_bulk_counts()` and invoked it on `bulk_open()` entry/reuse so stale prompt mass cannot leak across turns.
- Bounded `slow_ewma_` per layer to `<= 8.0f` at epoch boundaries and during `build_live_ranking()` scaling.
- Applied a normalized `16.0f * (count_b / max_b_l)` prompt transition bonus only when `had_prior_windows` (`st_.windows_seen > 0`) is true.
- **Gate 2 Turn-1 invariance:** on Turn 1 (`windows_seen == 0`), `build_live_ranking()` returns `false` and `prompt_count_bonus` is strictly `0.0f`, preserving `0`-diff Turn-1 behavior against baseline.

### Pillar 4: Acute 3-Window `-10 pp` Miss-Spike Wakeup
- Added `spike_hits_`, `spike_lookups_`, and `spike_wins_` tracking in `ResidencyService`.
- When `!ext_pcie_busy && !cad_ext_pcie_busy_ && cad_h_base_ > 0.0 && spike_wins_ >= 3 && h_recent < cad_h_base_ - 0.10`, `force_epoch_` fires immediately without waiting for the 64-window quiet cadence.
- Extended the `res_break_swaps` wakeup in `engine/src/hydragen/hydragen_serve.cpp` across all 3 token-emission sites to fire at `r.produced == 4` when `E.o.res_cadence_auto` is enabled.

## 3. Exact 9-File Fence (`7 M + 2 A`)

Modified (`7 M`):
- `engine/include/hydragen/residency_service.hpp`
- `engine/include/strata/core/expert_cache.hpp`
- `engine/src/core/expert_cache.cpp`
- `engine/src/hydragen/bulk_prefill.cpp`
- `engine/src/hydragen/hydragen_serve.cpp`
- `engine/src/hydragen/residency_service.cpp`
- `engine/src/hydragen/hydragen_v2_core_test.cpp`

Added (`2 A`):
- `engine/serve/test_v046_residency_collapse_fix.py`
- `docs/reports/report-v046-residency-collapse-fix.md`

Untouched guards verified:
- `HYDRAGEN_VERSION == "0.4.5"` in both `engine/src/hydragen/hydragen_serve.cpp` and `engine/CMakeLists.txt`
- `engine/CMakeLists.txt`
- `engine/src/kernels/cpu/pool.cpp`
- `tools/package_release.py`
- `serve_ensure_vram_headroom(E, ` call-site count remains `7`
- `0` CUDA header includes in `residency_service.hpp` and `expert_cache.hpp`

## 4. Phase 1 Offline Verification & Test Additions

- Added `test_v046_residency_collapse_fix()` in `engine/src/hydragen/hydragen_v2_core_test.cpp` covering:
  - Part (a): `ExpertCache` `slot_owner_` 1:1 bijection torture test across `admit`, cross-layer `assign_slot`, in-place move `assign_slot`, duplicate-target `replace`, non-resident `replace` no-op, `invalidate_residency_at_or_above` + `rewind_admission_cursors`, and `clear_residency`.
  - Part (b): `ResidencyService` partial hole refill (`budget = 768 > holes`, `evict_swaps == 0`, `seat_swaps == holes`, `plan_rejects == 0`) and zero-hole `break_epoch(0)` preserving `1.12x` hysteresis under `auto_cadence = true`.
  - Part (c): Turn-1 invariance (`windows_seen == 0`), 2,000-window `slow_ewma_ <= 8.0f` bounding check, `reset_bulk_counts()`, and fresh-prompt `count_b_` ranking/refill priority over bounded historical `slow_ewma_`.
  - Part (d): 3-window `-10 pp` acute miss-spike wakeup under `auto_cadence = true` (stable `0.88` negative, `ext_pcie_busy` suppression, and `!ext_pcie_busy` `0.50` positive wakeup).
- Added offline contract suite `engine/serve/test_v046_residency_collapse_fix.py` covering all 4 pillars, unit registration, untouched guards, and ASCII/host-agnostic hygiene.
- No CMake/Ninja/MSBuild/NVCC/compiler/GPU commands were run in Phase 1.

## 5. Pre-Registered Phase 2 Certification Matrix

The following checks are deferred to Phase 2 (dual-platform build & GPU verification):
1. Dual-platform builds (Linux CUDA + Windows MSVC/CUDA) with zero warnings in modified translation units.
2. `hydragen_v2_core_test --unit` including `[v046 residency_collapse_fix]` PASS.
3. `ctest -L cpu` PASS.
4. `Gate 1 --base-ref 9215cb40` PASS.
5. `Gate 2 8/8` parity on `Ledger 605` banks (`0` diff on Turn 1).
6. Live 12 GB sustained-traffic `C=1..16` validation confirming no residency collapse, bounded multi-turn cache hit rate, and elimination of `C >= 2` TPOT spikes.
