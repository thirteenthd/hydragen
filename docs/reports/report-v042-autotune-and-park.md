# HydraGen v0.4.2 Stage M19-H: Autotune and Park Scan Fixes

- Stage: `M19-H` (Phase 1 + Phase 2 dual-platform & live GPU certified)
- Baseline commit: `ecf649ec89dd640dd837ca2b33101fa48bcaad31` (`Ledger 600`)
- Certified code commit: `9e0a02026d8a19c7d8517f89473b30421762248e`
- Branch: `feat/v042-autotune-and-park-hotfix`
- Version pin: `HYDRAGEN_VERSION = "0.4.1"` (unchanged during M19-H; bumped in `feat/v042-release`)
- Phase 2 status: **PASS (100% GREEN across Windows MSVC + Linux GCC, Gate 1, Gate 2 8/8, and live GPU Legs A & B)**

## 1. Five Production Regressions Fixed

1. **Elastic `--prefix-cache-tokens auto` sizing**
   - Problem: At serve startup and slot exit, `v2_compute_auto_prefix_tokens(...)` sized the prefix cache from raw free KV bytes without crediting the elastic expert tier headroom, clamping high-VRAM and 12 GB `k8v4` configurations down to `16384`.
   - Fix: Added `v2_resolve_serve_auto_prefix_tokens(...)` in `engine/include/hydragen/hg_env.hpp` and wired `refresh_auto_prefix_tokens(...)` in `engine/src/hydragen/hydragen_serve.cpp` (startup before the prefix banner and `end_slot`). On 24 GB GPUs (`total_vram_mib >= 20000`) at `C <= 2` with healthy expert slots it resolves into `[98304, 131072]` (64-token aligned); on 12 GB `k8v4` it honors `basin_spill_after` up to `65536`; at `C == 3` it holds steady floors (`65536` / `32768`); and under pressure (`C >= 4` or `live_expert_slots < (alloc * 3) / 4`) it shrinks cleanly inside `[16384, hi_p]`.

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
     - Wired `update_decode_hit_ewma(E, fold_ewma)` (skipping prefill windows in `run_window`), solo context-pos notifications, solo `sp_cool = 4` lockout disable and high-hit `StaticK` cumulative truncation under `--specpilot auto`, and `scheduler_cum_conf()` in `engine/src/hydragen/hydragen_serve.cpp`.

4. **Metadata-first `StateIOService::index_park_dir()`**
   - Problem: Reopening a populated `--park` directory performed an `fopen`/`fread` of every page file header under `pages/`, causing slow startup scans on large park trees.
   - Fix: Added `parse_park_page_filename(...)` in `engine/src/hydragen/state_io_service.cpp`. The `pages_root` loop validates size and `<2-hex>/<16-hex>_L<layer>.bin` syntax with zero `fopen` calls. The `ckpt_root` loop retains manifest validation, checks all unique referenced page keys against the scanned set, and performs a single 1-page `PageFileHdr` spot-check on `uniq_pages.front()` before keeping a manifest.

5. **`configure.py` UTF-8-BOM (`utf-8-sig`) tolerance**
   - Problem: Reading a `hydragen.json` written with a UTF-8 BOM triggered `JSONDecodeError` in `update_config_file`, `verify_server`, and `--check-env` doctor loading.
   - Fix: Updated those three `read_text(...)` sites in `engine/tools/configure.py` to `encoding="utf-8-sig"`. Writes remain clean BOM-free UTF-8.

## 2. Exact 11-File Fence (9 M + 2 A vs `ecf649ec`)

### Wave 1 (8 M, merged at `0d968aa8`)
- Lane 1 (`24e177c0`): `engine/include/hydragen/hg_env.hpp` [M], `engine/src/hydragen/composition.cpp` [M]
- Lane 2 (`62088530`): `engine/include/hydragen/drafter_adapter.hpp` [M], `engine/src/hydragen/drafter_adapter.cpp` [M], `engine/src/hydragen/mtp_adapter.cpp` [M]
- Lane 3 (`0ae3540b` + fixup `77a7cd1d`): `engine/src/hydragen/hydragen_serve.cpp` [M]
- Lane 4 (`646d92d1`): `engine/src/hydragen/state_io_service.cpp` [M], `engine/tools/configure.py` [M]

### Wave 2 (1 M + 2 A, Lane 5 `1e56d474` + `f82635fa` + Phase 2b `9e0a0202`)
- `engine/src/hydragen/hydragen_v2_core_test.cpp` [M]
- `engine/serve/test_v042_autotune_and_park.py` [A]
- `docs/reports/report-v042-autotune-and-park.md` [A]

### Explicit Non-Changes
- `engine/src/kernels/cpu/pool.cpp`: untouched (zero diff vs `ecf649ec`).
- `HYDRAGEN_VERSION`: remains `"0.4.1"`.

## 3. Phase 1 & Phase 2 Verification Receipts (`9e0a0202`)

| Gate | Platform / Target | Result | Key Metrics |
| --- | --- | --- | --- |
| Offline Python Suites | 23 suites (`PYTHONPATH=engine`) | **PASS** | `23/23` suites (`323/323` tests, `0` failures), `py_compile` RC=0, `0` hygiene hits |
| Build-Win (`W1-Rel`, `T=16`) | Windows MSVC + CUDA | **PASS** | `hydragen_serve.exe` `50,260,992 B` (`md5 b898e6e4`), `hydragen_v2_core_test.exe` `51,823,616 B` (`md5 19f834d8`), `hydragen_train_drafter.exe` `19,725,312 B` (`md5 34b19e56`) |
| Unit-Win | `hydragen_v2_core_test.exe --unit` | **PASS** | `0` failures; `[v042 autotune_and_park]` NTFS 2,048-page `index_park_dir`: **`5.86 ms`** (`< 500 ms`) |
| Build-Lin (`Release`, `T=16`) | Linux GCC + CUDA | **PASS** | `hydragen_serve` `264,005,232 B` (`md5 ee635863`), `hydragen_v2_core_test` `266,939,944 B` (`md5 2f58d323`), `hydragen_train_drafter` `116,767,536 B` (`md5 5eb4170e`) |
| Unit-Lin | `2x HG_RES_ASYNC=0 --unit` + `--mtp-pool-latch` | **PASS** | `0` failures on both runs; ext4 2,048-page `index_park_dir`: **`24.15 ms` / `24.61 ms`** (`< 500 ms`) |
| CPU Suite | `ctest -L cpu -j 8` | **PASS** | `162/162` passed (`75.54 s`) |
| Gate 1 | `tools/gate1_run.sh --base-ref ecf649ec` | **PASS** | `RC=0`, `registered=282` (`gpu=120`, `cpu=162`, `passA=28`, `passB=238`, `192 s`), exact `{cuda_spill_guard, ple_parity}` |
| Gate 2 (8/8) | `hydragen_serve` (`md5 ee635863`) | **PASS** | `8/8` (`8c14097c925655ef` / `5994c3dc0af604fc`), `nan=0`, `leaks=0`, `refused=0`, `clearing=0` |
| Stage 2.2 Leg A | `Qwen3.8-Flash-Next-IQ3_XXS` (`--profile balanced` + `HG_POOL_AUTO_TASKS=auto`) | **PASS** | Boot `prefix=65472` (`59392` post-run), `12C` pool `auto_tasks -> 0`, Turn 2 `adopted=20160` (`prefill 435 ms`, `20x` speedup), `55.28`/`54.79 tok/s`, `drafts_offered/rounds=3.81`, `0` `sp_cool` starvation, `0` leaks |
| Stage 2.2 Leg B | `40L Qwen4-35B-A3B` built-in host MTP (`--kv k8v4`, `--profile balanced`) | **PASS** | Boot `prefix=65536` (`47168` at `2400` slots, both `>= 37440`); structured C++/JSON (`~50%` residency): **`65.76 tok/s`** vs `52.46 tok/s` pre-fix (`+25.4%`, `D_solo 8.46 -> 3.45 ms` `-59.2%`, `hybrid_chain_accepted=13/21`, beats `--drafter none` `65.60 tok/s`, `0` leaks); `<think>` prose: `65.87` vs `55.72 tok/s` (`+18.2%`, `0` leaks) |
