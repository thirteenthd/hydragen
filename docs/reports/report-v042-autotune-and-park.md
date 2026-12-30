# HydraGen v0.4.2 Stage M19-H: Autotune and Park Scan Fixes

- Stage: `M19-H` (Phase 1 offline implementation and contract suite)
- Baseline commit: `ecf649ec`
- Wave 1 merged tip: `0d968aa8abff3ee5334e82f8903bd2341172c146`
- Branch: `thirteenthd/v042-m19h-l5`
- Version pin: `HYDRAGEN_VERSION = "0.4.1"` (unchanged during M19-H Phase 1)
- Phase 2 status: `PENDING Phase 2` (no build, GPU run, or push executed in Phase 1)

## 1. Five Production Regressions Fixed

1. **Elastic `--prefix-cache-tokens auto` sizing**
   - Problem: At serve startup and slot exit, `v2_compute_auto_prefix_tokens(...)` sized the prefix cache from raw free KV bytes without crediting the elastic expert tier headroom, clamping high-VRAM and 12 GB `k8v4` configurations down to `16384`.
   - Fix: Added `v2_resolve_serve_auto_prefix_tokens(...)` in `engine/include/hydragen/hg_env.hpp` and wired `refresh_auto_prefix_tokens(...)` in `engine/src/hydragen/hydragen_serve.cpp` (startup and `end_slot`). On 24 GB GPUs (`total_vram_mib >= 20000`) at `C <= 2` with healthy expert slots it resolves into `[98304, 131072]` (64-token aligned); on 12 GB `k8v4` it honors `basin_spill_after` up to `65536`; at `C == 3` it holds steady floors (`65536` / `32768`); and under pressure (`C >= 4` or `live_expert_slots < (alloc * 3) / 4`) it shrinks cleanly inside `[16384, hi_p]`.

2. **Active-pool-thread gate for `HG_POOL_AUTO_TASKS=auto`**
   - Problem: Enabling `HG_POOL_AUTO_TASKS=auto` unconditionally returned `min_rows = 32` even on smaller CPU thread pools (`< 16` active threads), adding task-splitting overhead where it hurt decode latency.
   - Fix: Added `hg_pool_auto_tasks_for_pool_threads(int64_t pool_threads)` in `engine/include/hydragen/hg_env.hpp` and called it from `CompositionHook::open(...)` in `engine/src/hydragen/composition.cpp` using `pool_->workers() + (pool_->host_works() ? 1 : 0)`. Values `"auto"`, `"1"`, `"on"`, `"true"`, `"yes"` return `32` only when `pool_threads >= 16` and `0` below `16`, while explicit numeric values remain respected and `hg_pool_auto_tasks_min_rows()` stays unchanged.

3. **Solo `--specpilot auto`, cumulative confidence floor, high-VRAM crossover probe, and MTP step cap**
   - Problem:
     - `SpecPilotScheduler` carried stale short-prompt `W_solo_` measurements across large context jumps (`>= 2048` tokens), lacked a residency/miss-rate-scaled solo slope and floor, and could collapse solo drafts to `0..1` after a jump.
     - `DraftConfAutotuner` fed per-step confidence directly into cumulative scheduler thresholds without mapping it to a bounded cumulative floor.
     - `SpecPilotCrossoverController` used the fixed `0.35` acceptance guard even on high-VRAM / high-hit runs, preventing `C=2` Ping-Pong probes when `0.35 <= acc < 0.85`.
     - `MtpAdapter::draft_launch(...)` did not cap steps when experts were host-resident (`!Vram`), risking extra host-expert draft cost.
   - Fix:
     - Added `set_solo_miss_rate`, `eff_solo_slope`, `eff_solo_dw_floor`, `note_solo_context_pos`, and backward propagation in `SpecPilotScheduler` (`engine/include/hydragen/drafter_adapter.hpp`).
     - Added `DraftConfAutotuner::scheduler_cum_conf()` mapping enabled `cur_conf_` into `[0.12f, 0.25f]` (`clamp(0.06f + 0.42f * cur_conf_, 0.12f, 0.25f)`).
     - Added `SpecPilotCrossoverController::set_high_vram(bool)` and raised the unprobed acceptance guard from `0.35` to `0.85` when `high_vram_` is true (`engine/src/hydragen/drafter_adapter.cpp`).
     - Added `hg_mtp_max_steps_cap(bool experts_in_vram)` (`2` host, `3` VRAM, clamped `[1, 7]`) in `hg_env.hpp` and wired it in `engine/src/hydragen/mtp_adapter.cpp` (`!unit_no_kernels`).
     - Wired `update_decode_hit_ewma(...)` (skipping prefill windows in `run_window`), solo context-pos notifications, and `scheduler_cum_conf()` in `engine/src/hydragen/hydragen_serve.cpp`.

4. **Metadata-first `StateIOService::index_park_dir()`**
   - Problem: Reopening a populated `--park` directory performed an `fopen`/`fread` of every page file header under `pages/`, causing slow startup scans on large park trees.
   - Fix: Added `parse_park_page_filename(...)` in `engine/src/hydragen/state_io_service.cpp`. The `pages_root` loop now validates size and `<2-hex>/<16-hex>_L<layer>.bin` syntax with zero `fopen` calls. The `ckpt_root` loop retains manifest validation, checks all unique referenced page keys against the scanned set, and performs a single 1-page `PageFileHdr` spot-check on `uniq_pages.front()` before keeping a manifest.

5. **`configure.py` UTF-8-BOM (`utf-8-sig`) tolerance**
   - Problem: Reading a `hydragen.json` written with a UTF-8 BOM triggered `JSONDecodeError` in `update_config_file`, `verify_server`, and `--check-env` doctor loading.
   - Fix: Updated those three `read_text(...)` sites in `engine/tools/configure.py` to `encoding="utf-8-sig"`. Writes remain clean BOM-free UTF-8.

## 2. Exact 11-File Fence (9 M + 2 A vs `ecf649ec`)

### Wave 1 (8 M, merged at `0d968aa8`)
- Lane 1 (`24e177c0`):
  - `engine/include/hydragen/hg_env.hpp` [M]
  - `engine/src/hydragen/composition.cpp` [M]
- Lane 2 (`62088530`):
  - `engine/include/hydragen/drafter_adapter.hpp` [M]
  - `engine/src/hydragen/drafter_adapter.cpp` [M]
  - `engine/src/hydragen/mtp_adapter.cpp` [M]
- Lane 3 (`0ae3540b` + fixup `77a7cd1d`, merged tip `0d968aa8`):
  - `engine/src/hydragen/hydragen_serve.cpp` [M]
- Lane 4 (`646d92d1`):
  - `engine/src/hydragen/state_io_service.cpp` [M]
  - `engine/tools/configure.py` [M]

### Wave 2 (1 M + 2 A, Lane 5)
- `engine/src/hydragen/hydragen_v2_core_test.cpp` [M]
- `engine/serve/test_v042_autotune_and_park.py` [A]
- `docs/reports/report-v042-autotune-and-park.md` [A]

### Explicit Non-Changes
- `engine/src/kernels/cpu/pool.cpp`: untouched (zero diff vs `ecf649ec`).
- `HYDRAGEN_VERSION`: remains `"0.4.1"`.

## 3. Phase 1 Offline Verification

- C++ unit coverage added in `test_v042_autotune_and_park()` (compile and execute in Phase 2):
  - Part (a): `v2_resolve_serve_auto_prefix_tokens(...)` for 24 GB `C=1/2`, 12 GB `k8v4` `C=1`, `C=3`, and pressure bands (`C=4` and low live slots).
  - Part (b): `hg_pool_auto_tasks_for_pool_threads(...)` matrix across unset/`"0"`/`"off"`/`"auto"`/`"1"`/`"on"`/`"32"`/`"128"` and `8, 12, 16, 32` threads, plus `hg_pool_auto_tasks_min_rows()` regression check.
  - Part (c): `SpecPilotScheduler` context-jump back-propagation and solo draft count (`>= 3`), `DraftConfAutotuner::scheduler_cum_conf()` clamps and disabled passthrough, `SpecPilotCrossoverController` `high_vram=true` vs `false` `C=2` probe at `acc=0.50`, and `hg_mtp_max_steps_cap(...)` bounds/clamps.
  - Part (d): `StateIOService::index_park_dir()` coherent reopen (`swept_disk == 0`), orphan + malformed filename + corrupt first-page-magic sweep (`swept_disk >= 3` while coherent manifest survives), and 2,048-page metadata scan timing (`< 500 ms`).
- Python offline contract suite:
  - `engine/serve/test_v042_autotune_and_park.py` plus all 16 existing offline serve suites (`PYTHONPATH=engine`).
  - Status: verified locally in Phase 1 (pure CPU / offline unittest; zero build or GPU commands run).

## 4. Phase 2 Pre-Registered Verification Matrix (`PENDING Phase 2`)

| Gate | Target | Command / Check | Status |
| --- | --- | --- | --- |
| Build-Win | Windows MSVC + CUDA | Configure and build `hydragen-serve` + `hydragen_v2_core_test` | PENDING Phase 2 |
| Build-Lin | Linux GCC + CUDA | Configure and build `hydragen-serve` + `hydragen_v2_core_test` | PENDING Phase 2 |
| Unit | `hydragen_v2_core_test --unit` | Verify `test_v042_autotune_and_park` Parts (a)-(d) including `< 500 ms` 2,048-page scan | PENDING Phase 2 |
| Gate 1 | Solo autotune & prefix sizing | `--prefix-cache-tokens auto`, `--specpilot auto`, `HG_POOL_AUTO_TASKS=auto` on 24 GB and 12 GB GPUs | PENDING Phase 2 |
| Gate 2 | Live concurrency & park reopen | `C=2..4` crossover probe (`high_vram=true`), MTP cap with host vs VRAM experts, and warm `--park` reopen | PENDING Phase 2 |
