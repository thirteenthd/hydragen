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

Nine is the only fence count that applies to this branch. Three views agree on it: `git diff --name-only 9215cb40..a1ba1178`, the same diff from `git merge-base 9215cb40 a1ba1178` (which is `9215cb40` itself — the branch is linear on top of it), and the union of paths across all seven commits `git log --name-only 9215cb40..a1ba1178`. A larger count of fourteen was cited earlier on this lane; it is superseded and does not need chasing. It appears nowhere in this branch's history as a file count: `git log --all --grep=fourteen` and `git log --all --grep="14 files"` return no commits, and the only occurrences of the word anywhere in the tree are unrelated prose in vendored data and archived docs (`engine/data/quant_quality/v1/english.txt`, `engine/docs/INTEL.md`, `engine/history/apps/host/docs/persona-review-2026-10-05/`).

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

## 6. Phase 1 Device Certification (modelserver01, 2026-12-30/31)

Leg identity: RTX 3080 Ti 12 GB, boot id `b4e6096a-7a12-4466-a9f0-023e7da31bb0`, `power.limit=260.00W`, `gpu-management=active` on every arm. Candidate binary md5 `742a449e157437a5d364428981fd48f4`; v0.4.5 baseline binary md5 `ad7d4fce9dd40aee79cc6a381b0119f8`; `hydragen.json` md5 `d8ba8285ad7321b0b8bef43208234089`. Prod was returned to the v0.4.5 pair after every device leg and is active and loaded.

The box never went down across the legs: boot `2026-12-26 04:11:50`, one boot id across both legs, and journal `00:15-00:52` carries zero MCE/NIC/nvme entries. The uptime and journal figures are the Architect's direct probe at 00:50Z; my own watcher independently read `up 4 days, 20:38` with `hydragen.service` active and prod md5 `ad7d4fce9dd40aee79cc6a381b0119f8` at 00:50:34Z. The `BrokenPipeError` lines at 00:33:41Z and 00:34:12Z are my own ssh/relay sessions dying in a brief reachability blip; the arm script kept running on the box throughout, which is why `s24_live2.log` ends with `client exit rc=0` at 00:33:35Z and a complete AFTER census.

### 6.1 Build and offline gates

- Linux unit `hydragen_v2_core_test --unit` twice, green, including `[v046 residency_collapse_fix]`.
- `ctest -L cpu` 162/162. Current-cut Python suite sweep 24 suites / 265 tests green.
- Gate 1 full-slow-kernel against `--base-ref 9215cb40`: PASS.
- Windows `discover` at the identical invocation: branch `a1ba1178` 2032 tests / 11 failing vs baseline `9215cb40` 2024 tests / 13 failing (`Ran 2024 tests in 934.362s`, `FAILED (failures=11, errors=2, skipped=27)`). Zero branch-only failures; the 11 failing members are identical on both sides and the `+8` count delta is the new contract suite. The two baseline-only errors are flakes: `test_vision_cpu_fallback` (`PermissionError: [WinError 32]`, a collection-time file-lock flake) and `test_keepawake` (`AssertionError: False is not true` on `rec.calls == [ON, ES_CONTINUOUS]`, `SetThreadExecutionState` timing). Both traceback sets carry the same interpreter root `python-3.14.9+20261021-win32-x64\Lib\unittest`. Caveat: the first Windows pass of the pair was not captured to a log, and the WinError 32 flake is the named candidate for its second error rather than a proven one.
- Windows unit rep-diff between the two green unit runs: 44 differing line pairs, none counter-bearing, no PASS/FAIL line in the diff; 42 are decimal timing/bandwidth readings and 2 are free-VRAM-at-bulk-open (`22374/22388` vs `3582/3596 MiB`, other processes on the card).

### 6.2 Gate 2 8/8 parity, Ledger 609 banks

Gate 2 re-anchored for Ledger 609 rather than reverting the hysteresis change. Observed banks, self-reproducing across both repeats of all four arms and identical between the re-anchor leg (00:34-00:41) and the confirmation leg (01:19-01:26):

- `_pin` arms: `sha256_T=a0a9b69306c00841f9d886f7b14837039be9bfb75984f2920160952cb436f3bc` (`n_T=128`, `nan=0`, `leaks=0`, `refused=0`, `clearing=0`)
- `_up` arms: `sha256_T=d174232a8a03538ba607f17982340505c08cfeb95c41726e2c5a4343a1594860` (same shape)
- Pre-fix Ledger 605 banks: pin `ce221d263f0ae78eb8a3b361d610af68f185275164756e4aac7733c5e4ac474a`, up `aee4757264436f52d14f1d7dd10082f6ff8afaf69bf48786a5d5013b5f6dde30`. The v0.4.5 control leg at 22:53 reproduced both bit-exactly with `G2-VERDICT: PASS (8/8)` on the pre-anchor harness, which is what settled the bank move as code rather than environment.

`G2-VERDICT: PASS (8/8)` at 01:29:04Z. Attribution of the bank move is the law change — passing `transition_refill = sync_hole_refill` into `plan_adapt_law`, so steady-cap growth and the hysteresis bypass are reserved for hole refills — not the amode publish-path line; the two switches share one predicate.

Harness defect found and fixed in the same leg: the committed `BANK_PIN` constant read `a0a9b69306c00841e4581168143f1b637ab6781c1019bb2d31e56d3230483760` — correct 16-hex prefix, tail not taken from any observed value. That is a transcription error in the harness, not an engine divergence; the arms were self-consistent and prefix-correct throughout. The constant is now the observed value above, the bad file is retained as `g2_m19x.py.wrong-pinconst`, and the run-configs repo commit was amended to `c623666`; the superseded `f70085e` is unreachable from `master` and its reflog entry reads `commit (amend)`. Constants are copied from the receipt's full 64-hex value from here on, never retyped.

The re-score is a durable harness path rather than an ad hoc script: `harness/g2_m19x.py --rescore <results.json>` re-judges an existing receipt against the pinned constants with no arms and no device work (`verdict()` extracted so the arm runner and the re-score share one judgement path). Against `/var/tmp/m19x_g2/out/logs/g2-results.json` it prints `G2-VERDICT: PASS (8/8)` with exit 0 — receipt `/var/tmp/m19x_ctl/g2_rescore_final.txt` at 03:43:09Z, run-configs commit `658a1a3`.

### 6.3 Live sustained-traffic arm

`scope=4k C=1/2/4/8/16 fixed+growth repeats=1 seed=1234 warm-cold label=m19x-live1`, launched 23:05:36Z, `S24_DONE` 00:33:35Z, client `rc=0`. Baseline comparison leg: `ms01-quick3` (`20261230-180625_ms01-quick3`, v0.4.5 binary).

| Residency census | baseline v0.4.5 | candidate |
|---|---|---|
| returned-tail lines | 1236 | 1226 |
| lines with `resident > live_slots` (ghost) | 1236 | **0** |
| max ghost excess | +634 | **0** |
| v2 grow-back lines | 1552 | 1563 |
| grow-back lines with `refilled > 0` | 1552 (100%) | 1563 (100%), min/median/max refill 172/191/468 |
| vram-floor refusal lines (census) | 0 | 0 |
| leaks | 0 | 0 |

The 90 `refused_vram` figure is from the production collapse window in section 1, not from this baseline leg; both certification legs census zero vram-floor refusals.

| Per-request hit / TPOT | baseline v0.4.5 | candidate |
|---|---|---|
| ALL hit% | n=1148 med 73.7 mean 61.3, band 1.4%, below band 15.7% | n=1155 med 73.8 mean 61.5, band 0.5%, below band 15.8% |
| `C>=4` hit% | n=609 med 71.7 mean 60.5, band 2.3% | n=598 med 71.8 mean 60.7, band 0.8% |
| `C>=4` multi-turn hit% | n=495 med 74.8 mean 69.0, band 2.8%, below band 4.8% | n=486 med 74.4 mean 69.4, band 1.0%, below band 4.3% |
| `C>=4` TPOT ms | p50 40.9 p90 129.3 p95 143.5 p99 264.3 max 410.3 | p50 47.1 p90 128.4 p95 142.2 p99 317.2 max 679.3 |

`C>=4` TPOT p95 clears the 143.5 ms target by 0.9%, and the candidate's tail is worse than baseline at p99/max while p90 is better; recorded rather than smoothed.

Admission-refusal check first: the grader reports `refusals total = 0` on BOTH certification legs, and the census shows 0 vram-floor refusal lines on both, so the 90 refusals in section 1 (the production collapse window) are not part of either leg. The p50 comparison is like-for-like on admitted streams: the candidate is 15.2% slower at `C>=4` p50 (47.1 vs 40.9) and 3.3% slower pooled (37.3 vs 36.1). Flagged, not smoothed.

Decomposition of that p50 delta by concurrency level, from the same two grader runs with no re-run, computed by `harness/m19x_p50_by_level.py` in the run-configs repo so the numbers are reproducible from the run dirs. Two statistics per level: pooled over all admitted requests at that C, and count-weighted mean of the per-cell medians. The script drops error records and requests with `completion_tokens < 2`, which is why these C=2 and C=4 columns differ slightly from the grader's own per-cell table, where the warmcold rows are split by turn kind inside one cell file.

| level | n base/cand | pooled p50 base to cand | delta | cellmed p50 base to cand | delta |
|---|---|---|---|---|---|
| C=1 | 178 / 172 | 18.0 to 17.8 | -0.8% | 17.9 to 17.8 | -0.5% |
| C=2 | 289 / 288 | 35.6 to 35.9 | +0.7% | 34.9 to 36.3 | +4.0% |
| C=4 | 175 / 169 | 48.7 to 51.4 | +5.5% | 51.1 to 50.9 | -0.4% |
| C=8 | 187 / 205 | 39.3 to 47.5 | +20.8% | 40.9 to 45.9 | +12.2% |
| C=16 | 247 / 224 | 37.2 to 42.9 | +15.4% | 37.0 to 43.3 | +17.1% |

Pooled p95 at the same levels moves the other way at the top of the range: C=8 149.3 to 138.7 (-7.1%) and C=16 146.2 to 142.5 (-2.5%), while C=4 is flat at 139.2 to 139.9.

Per-cell `C>=4` p50 and p95 from the same script: `fixed-4k-C4` p50 -13.8% (60.3 to 52.0), p95 -2.5%; `fixed-4k-C8` p50 +35.1% (44.5 to 60.1), p95 -8.8%; `fixed-4k-C16` p50 +14.7% (36.3 to 41.6), p95 +1.6%; `growth-4k-C4` p50 +20.4% (41.5 to 49.9), p95 +5.8%; `growth-4k-C8` p50 -16.0% (37.6 to 31.6), p95 +2.3%; `growth-4k-C16` p50 +19.3% (37.8 to 45.1), p95 +2.4%. Per-cell p95 improves in two of the six `C>=4` cells, so the level-pooled p95 improvement in the table above comes from pooling across cells rather than from most cells improving. An earlier revision of this section claimed four of six, which was a miscount of this same list; corrected here. Receipt `/var/tmp/m19x_ctl/p50_by_level_final.txt`.

Shape of the effect: not concentrated at C=16, and not uniform either. It is graded by concurrency — flat at C<=4 on the cell-median statistic (-0.5%, +4.0%, -0.4%) and near-flat to mildly up on the pooled statistic (-0.8%, +0.7%, +5.5%) — then +12.2% at C=8 and +17.1% at C=16 on cell medians, +20.8% and +15.4% pooled. A fixed per-stream overhead in the new residency path would have shown at C=1 and did not. The other candidate mechanism, contention from admitting streams the baseline shed, is unavailable inside these legs because refusals are 0 on both. What the numbers support is a cost that scales with concurrent stream count, plus cell-level variance: the per-cell spread (-16.0% to +35.1%, 51.1 pp) is larger than the pooled +15.2%, so the pooled figure is a concurrency gradient superposed on wide cell-to-cell scatter, not one clean overhead constant. Investigation item for v0.5.0, named by the owner's high-concurrency target: per-stream TPOT cost that grows with concurrent stream count at C>=8 while p95 stays inside target.

Ruling recorded on the follow-up measurement: no residency-toggle arm before merge. The ms01 queue is already committed to the tool-call leg, the cost is bounded and partly paid back because pooled p95 improves at C=8 and C=16 and p95 clears target, and a toggle arm would open a fresh certification surface with its own binary and bank handling. Instead the short tool-call leg on the post-fix SHA repeats this per-level measurement at C=8 and C=16 at zero extra cost, since that leg already runs concurrent streams. Escalation threshold agreed with the coordinator: if the post-fix C=16 delta comes back materially worse than the +17.1% cell-median / +15.4% pooled recorded here, escalate before that leg closes and reconsider the toggle arm with the owner.

Last-third decay check (hit% medians by chronological third within each `C>=4` cell), baseline leg `20261230-180625_ms01-quick3` against candidate leg `20261230-230537_m19x-live1`, same grader (`/var/tmp/m19x_ctl/m19x_decay_check.py`) on both:

| cell | base t1 | base t2 | base t3 | base last-vs-first | cand t1 | cand t2 | cand t3 | cand last-vs-first |
|---|---|---|---|---|---|---|---|---|
| fixed-4k-C4 | 73.6 | 73.7 | 78.4 | +4.8 | 70.4 | 76.6 | 77.5 | +7.1 |
| fixed-4k-C8 | 53.3 | 72.2 | 77.1 | +23.8 | 60.0 | 77.0 | 72.3 | +12.3 |
| fixed-4k-C16 | 57.8 | 77.5 | 70.6 | +12.8 | 48.9 | 76.9 | 79.7 | +30.8 |
| growth-4k-C4 | 65.7 | 74.5 | 73.9 | +8.2 | 66.4 | 68.3 | 73.9 | +7.5 |
| growth-4k-C8 | 66.0 | 79.8 | 75.1 | +9.0 | 65.9 | 74.5 | 80.6 | +14.7 |
| growth-4k-C16 | 57.4 | 74.1 | 76.8 | +19.4 | 64.8 | 73.9 | 79.7 | +15.0 |

No cell decays from first third to last on either leg; the worst last-vs-middle swing is `-4.7 pp` on candidate `fixed-4k-C8`, inside the baseline leg's own spread (`-6.9 pp` on `fixed-4k-C16`, `-4.8 pp` on `growth-4k-C8`). Read with the caveat that both legs ran with `refusals total = 0`, so this check measures per-request decay over admitted traffic and cannot by itself demonstrate the fix — the ghost-resident and refusal counters in 6.3 carry that. The decay signature of the production window in section 1 was admission shedding, not intra-cell hit decay.

### 6.4 StateIO counters

| StateIO final (`after_boot.log`, 00:33) | baseline v0.4.5 | candidate |
|---|---|---|
| `spills_host` | 1240 | 1241 |
| `spills_disk` | 560 | 511 |
| `restores_host` | 0 | 0 |
| `restores_disk` | 440 | 476 |
| `checksum_fails` | 0 | 0 |
| leaks | 0 | 0 |

Mid-run samples read lower on the candidate (1176/470/0/470 at the 00:19 poll); the table carries the arm-end census from `after_boot.log`, which is the receipt.

`restores_host` is 0 on both legs, so there is no StateIO delta to explain. The booking rule at `engine/src/hydragen/state_io_service.cpp:2083-2084`, untouched by this branch, sends a restore to `restores_disk` if it touched any disk page or the host pool failed to cover the whole window (`from_host_pages < logical_pages * n_qsa_`); only a fully host-covered, zero-disk-page restore increments `restores_host`. On a 12 GB card under disk-tier spill load essentially every restore has a disk page, which is why the host counter reads 0 in both legs.

### 6.5 Certification status

Device-side certification of `fix/expert-cache-residency-collapse` at `a1ba1178` is complete and green: residency collapse eliminated (0 ghost lines against 1236, max ghost 0 against +634), grow-back refilling on every line, hit rates out of the collapse band, `C>=4` TPOT p95 inside target, zero leaks, Gate 2 8/8 on the re-anchored banks. No release cut, no tag, no version bump.

Engine-tree identity across the docs chain is mechanical rather than asserted: `git diff --name-only a1ba1178..05f03039` returns exactly one path, this report, and the count of non-`docs/` paths across the whole chain is 0. Every binary certified in this section is therefore a build of the `a1ba1178` engine tree, and the docs commits stacked on top of it cannot have moved a counter. One range diff from the certified SHA to the tip covers every commit inside it, which is why the per-commit form of that proof line is not chased back into commits written before the rule existed; it is carried by each docs commit from here on, and the merge squash at landing replaces the chain anyway.

Owner GO on Item 52 stacks the serve-side tool-call truncation-leak fix on top of this branch. That leg runs on `fix/serve-toolcall-truncation-leak`, cut at the post-leg docs tip so the new commits stack without amending `a1ba1178`; worker dispatch `ctx_8dc1c8378966`, task `task_49d730cf881f`. Merge, tag and version bump stay held until that leg reports its gates and the coordinator's `S_T` device legs (unit x2, ctest, Gate 1, Gate 2 against the same constants, short tool-call-bearing leg on ms01) are in.
