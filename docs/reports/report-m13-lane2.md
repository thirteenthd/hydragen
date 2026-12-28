# v0.4.0 M13 Phase 1 — Lane 2 Report Packet

## Branch and SHAs
- Branch: `feat/v040-m13-l2-interleave-qasplit`
- Base SHA: `fbbaf1767eb5963bd6cb394f31fe4dc630dd1591` (verified ancestor; campaign tip after v0.3.6 merge and Lane 1 merge)
- Code tip SHA (before this report commit): `93c24064` (exact full SHA and post-report remote tip reported in `worker_done` from `git ls-remote origin refs/heads/feat/v040-m13-l2-interleave-qasplit`)
- Campaign branch: untouched (no merge, no push, no rebase, no tags)

## Build Status
**No C++ or CUDA was compiled on this Windows host (owner hold).** All C++ changes and the `[m13 qasplit_interleave]` unit arm are **compile-PENDING for Phase 2** on the Linux certification rig. Zero `build-*` directories were created.

## Per-Item Commit List
1. `341eb2f1` — `m13(lane2): the QaSplit time-share law and the interleave slice width, plus the [m13 qasplit_interleave] CPU arm` (already banked)
2. `82f5d6cb` — `m13(lane2): the interleave yield mark, its window-side guards, and the Engine QaSplit state` (already banked)
3. `c076fd2a` — `m13(lane2): interleave tick, SRPT wave sort, and sliced bulk pass`
   - Boot-time read of `HG_PREFILL_INTERLEAVE` (default `false`), `HG_QASPLIT_SMIN` (default `0.25`), and `HG_INTERLEAVE_CHUNK_TOKENS` (default `1536`) into `Engine::il_*`.
   - `run_bulk_prefill_slot(Engine& E, Slot& r, int64_t slice_cap_tok = 0)`: single-chunk slice cap (`eff_chunk`), `if (il_slice) break;`, `bulk_done` gating for `ck_save(E, r, "bulk-end")` and `sync_drafter_mrope(E, r)`, plus `E.il_slices` / `E.il_slice_rows` accounting.
   - `run_coalesce_wave(Engine& E, std::vector<Slot*>& pend, int64_t slice_cap_tok = 0)`: single `co_chunk` slice cap and deferred clearing of `co_staged` until `r->pos >= b`.
   - Main-loop SRPT sort (ascending `prompt_tokens - pos`, tie-break by `id`), `v2_qasplit_should_decode` decision, decode-tick `bulk_yielded` marking, `v2_interleave_slice_tokens` width cap, `0.85` EWMA updates and `il_bulk_last` alternation guard, return-to-top `continue` after a sliced bulk tick, and `E.il_on`-gated close-line summary.
4. `ee39411b` — `m13(lane2): reuse df_host_taps across slices and gate ready on final slice`
   - Reuses an existing `r.df_host_taps` across slices of the same turn instead of issuing a second `cudaHostAlloc`.
   - Defers `cudaHostAlloc` in multi-slice mode until `pos + take + tail > cap_first`.
   - Sets `r.df_taps_ready = true` (or frees an unused buffer) only when `bulk_done` is true.
   - Confirmed `end_slot` frees `r.df_host_taps` once and resets `Slot{}` on cancel/error (zero duplicate frees, zero host-pinned leaks).
5. `f5574696` — `m13(lane2): event-gated deferred BasinKV spill reap under HG_BASINKV_ASYNC_SPILL`
   - Dedicated `least_prio` non-blocking stream `E.basin_spill_stream_` (default OFF; stays null and zero allocations when `HG_BASINKV_ASYNC_SPILL=0`), reusable `cudaEventDisableTiming` pool `E.basin_ev_free_`, and `PendingBasinSpill` batch queue `E.pending_basin_spills`.
   - `basin_spill`: source barrier (`ev_src` on `E.ex.stream()`, plus `ev_src0` on `(cudaStream_t) 0` when `!E.ex.decode_prio_active()`), `copy_page_from_kv_async` per `!hit` page, `ev_done` recorded once on `E.basin_spill_stream_`, and mandatory GPU-side completion waits on (a) `E.ex.stream()`, (b) `(cudaStream_t) 0` when `!E.ex.decode_prio_active()`, and (c) `E.pp_stream_b_` when non-null. Uses `E.ex.decode_prio_active()` and never re-reads `HG_DECODE_STREAM_PRIO`.
   - `reap_basin_spills(Engine& E, bool wait)`: reproduces `publish_key` -> `radix.release` -> `radix.prune` -> `kv.evict_cached` -> `pool.release_free`, recycles `ev_done`, `ev_src`, and `ev_src0`.
   - Non-blocking reap sites (`wait=false`): top of `basin_spill`, top of `state_io_reap` (before `if (!E.state_io_on) return;`), and top of `run_window`.
   - Blocking reap sites (`wait=true`): `reclaim_kv_on_pressure` (before stage-1 eviction), `end_slot` (when `r.basin_spilled > 0 && !E.pending_basin_spills.empty()`, before releasing host slots back to the arena), `fail_pp` boot-error cleanup, and engine shutdown before `E.basin.close()` / `E.kv.close()`. Stream and pooled events are destroyed during teardown.
   - Synchronous path untouched when `HG_BASINKV_ASYNC_SPILL=0`.
6. `93c24064` — `m13(lane2): add Phase 1 source contract tests for interleave and async BasinKV reap`
   - Added `engine/serve/test_v040_m13_interleave.py` (9 contract tests) verifying default-OFF posture, no `HG_DECODE_STREAM_PRIO` re-read, pure-law prototypes/unit hook, `bulk_yielded` guards, SRPT/QaSplit/EWMA wiring, multi-slice `df_host_taps` lifetime, multi-stream ordering guards, reap call sites, and zero CJK characters.

## Parameter Order Note (`341eb2f1`)
The resume status note mentioned a reversed parameter order for `v2_qasplit_should_decode` and `v2_interleave_slice_tokens`. Inspecting `341eb2f1` directly in `engine/src/hydragen/bulk_prefill.cpp`, `hydragen_serve.cpp`, and `hydragen_v2_core_test.cpp` confirmed that `341eb2f1` actually matches the spec card's exact signatures:
- `double v2_qasplit_target_share(int n_decoders, int n_prefillers, double s_min)`
- `bool v2_qasplit_should_decode(int n_decoders, int n_prefillers, double ewma_decode_ms, double ewma_prefill_ms, double s_min, bool just_ran_bulk)`
- `int64_t v2_interleave_slice_tokens(int64_t prefill_chunk, int64_t env_slice_tokens, int64_t page_tokens, int n_decoders)`

No signature change was needed.

## Verification Results (Windows, Python Only)
### Python Unit Tests
Command from `engine/`:
```
py -3.12 -m unittest serve.test_v033_stageb_hybrid_mtp serve.test_hydragen_monitor_v022 serve.test_v032_live_census serve.test_monitor serve.test_monitor_concurrency_v034 serve.test_serve_robustness serve.test_v035_monitor_solo_and_ostree serve.test_v033_configure_and_prebuilt serve.test_v036_stateio_monitor serve.test_v033_package_release serve.test_v040_m13_interleave
```
Result:
```
Ran 171 tests in 130.253s

OK
```
Delta vs coordinator baseline (`Ran 162 tests in 99.354s` / `OK`): `+9` tests from `serve.test_v040_m13_interleave.TestM13Lane2Contracts`:
- `test_all_new_levers_default_off_or_shipped_default`
- `test_basin_async_spill_ordering_and_reap_sites`
- `test_bulk_yielded_guards_and_reset`
- `test_interleave_tick_uses_pure_laws_and_srpt`
- `test_multi_slice_tap_reuse_and_final_slice_gate`
- `test_no_unwanted_cjk_in_changed_sources`
- `test_pure_laws_present_and_prototyped`
- `test_qasplit_pure_law_behavior_mirror`
- `test_serve_never_rereads_decode_stream_prio_env`

`py -3.12 -m py_compile engine/serve/test_v040_m13_interleave.py` exited with code `0`.

### Hygiene Scans (`fbbaf1767eb5963bd6cb394f31fe4dc630dd1591..93c24064`)
- `git diff --name-only fbbaf1767eb5963bd6cb394f31fe4dc630dd1591..93c24064`:
  - `engine/serve/test_v040_m13_interleave.py`
  - `engine/src/hydragen/bulk_prefill.cpp`
  - `engine/src/hydragen/hydragen_serve.cpp`
  - `engine/src/hydragen/hydragen_v2_core_test.cpp`
  - (plus `docs/reports/report-m13-lane2.md` in the report commit)
- UTF-8 CJK grep scan (`LC_ALL=C.UTF-8 ... | grep -P "(*UTF)[\x{3400}-\x{9fff}]"`):
  - `GREP_CJK_DIFF_RC=1` (0 hits, valid UTF-8 regex)
  - `GREP_CJK_MSG_RC=1` (0 hits, valid UTF-8 regex)
- Python CJK + forbidden-token scan (against all 6 tokens from `FORBIDDEN_TOKENS` and `FORBIDDEN`):
  - `CJK_HITS=0 rc=0`
  - `FORBIDDEN_HITS=[] rc=0`
  - `PY_HYGIENE_RC=0`
- Zero-compile C++ delimiter balance check (`()`, `[]`, `{}` with comment/string lexing):
  - `BALANCED engine/src/hydragen/hydragen_serve.cpp`
  - `BALANCED engine/src/hydragen/bulk_prefill.cpp`
  - `BALANCED engine/src/hydragen/hydragen_v2_core_test.cpp`

## Leftovers and Phase 2 Items
- **Compile & runtime certification (Phase 2, Linux rig):** Build `hydragen_serve` and `hydragen_v2_core_test`, run `[m13 qasplit_interleave]`, and measure `HG_PREFILL_INTERLEAVE=1` / `HG_BASINKV_ASYNC_SPILL=1` under mixed prefill + decode concurrency.
- **Coalesced shared-prefix dedup across multiple slices:** `CompositionHook::coalesce_plan` gates `dedup_prefix` on `pos0 == 0` (off-limits header). In `run_coalesce_wave` under `il_slice`, if `plan.dedup_prefix > 0`, the leader runs its first slice, saves `co-dedup`, and matching followers adopt that prefix immediately so they advance in lockstep without re-reading it; remaining shared prefix beyond slice 1 runs as phase-2 `passes` on subsequent ticks.
- **Error-slot picker in `run_window` (`run_spec_window_multi` failure path):** Left untouched (outside the five accounting loops specified for `bulk_yielded`); if `run_spec_window_multi` fails while a slot is yielded, that error-reporting fallback could still pick a yielded slot.
- **No default flips:** `HG_PREFILL_INTERLEAVE`, `HG_QASPLIT_SMIN`, `HG_INTERLEAVE_CHUNK_TOKENS`, and `HG_BASINKV_ASYNC_SPILL` all remain default-OFF / shipped-default for Phase 1.

## Lane 2b addendum — Architect Phase 1 audit fixups (off `f1251953`)

The line-by-line audit of frozen Phase 1 (`f2b377ed..579994b7`) endorsed the architecture and raised three real
catches plus one polish item. All four are landed here, in the same three source files the audit named.

| Catch | Fix | Where |
|---|---|---|
| 1 (critical) — CPU `pack_layer_page` vs in-flight `HG_BASINKV_ASYNC_SPILL=1` D2H | `if (!E.pending_basin_spills.empty()) reap_basin_spills(E, true);` inside `ck_drop`'s `hyb_spill` else-branch, before `packed_bytes()` / `pack_layer_page` | `hydragen_serve.cpp` |
| 2 (functional) — `HG_PF_SM_RESERVE` and `v2_pf_sm_reserve_cap_rows` never wired | prototype in the `namespace hydragen` block; `Engine::pf_sm_reserve` / `Engine::device_sms`; boot read of `HG_PF_SM_RESERVE` (default 0) with `cudaDevAttrMultiProcessorCount` queried **only** when the lever is set (query failure resets the lever and clears the error); new `count_decoding_slots()` helper; `eff_chunk` made non-const and capped at both wave entries | `hydragen_serve.cpp` |
| 3 (portability) — CPU dereference of `b.dev_base` in the M13 byte compare | `b.host_base()` for both the sync and async slot pointers | `hydragen_v2_core_test.cpp` |
| polish — spec-window error picker could blame a yielded slot | `if (!s.active \|\| s.co_hold \|\| s.bulk_yielded) continue;` | `hydragen_serve.cpp` |

This closes the "Error-slot picker" leftover above.

- Delta over the lane tip: 3 files, `+81 / -5` (`hydragen_serve.cpp +39/-3`, `hydragen_v2_core_test.cpp +4/-2`,
  `test_v040_m13_interleave.py +38/-0`). Commits `79cce1a4`, `79260791`, `66692435`.
- New contract arm `test_lane2b_audit_fixups_wired` pins the reap-before-pack ordering, the SM-reserve
  read/prototype/two-call-site wiring with the attribute query behind the lever guard, the `host_base` compare,
  and the picker skip.
- Gate on the L2b tip: **172/172** Python tests OK (171 + the new arm), CJK diff scan `rc=1` (0 hits), CJK
  commit-message scan `rc=1` (0 hits), forbidden-token hits `0`.
- Still compile-PENDING on Windows: no C++/CUDA was built here. The first compile is M13 Phase 2 Stage 2.1 on the
  Linux rig.
- One finding deliberately **not** changed in this lane (out of fence, pre-v0.4.0 code): `hydragen_v2_core_test.cpp`
  has four other CPU dereferences of `b.dev_base(...)` at lines 2609, 2633, 2643 and 2762 — the same WDDM/non-UVA
  hazard in v0.3.x-era BasinKV arms. They pass under Linux UVA. Flagged for adjudication, not silently widened.

## Lane 2c addendum — Phase 2 adjudication: shipped defaults flipped, residency-aware slice width

Phase 2 ran the four levers on a host-streaming MoE (512 routed experts per layer, `top-8`, an expert tier that
holds 4,032 of 24,576 routed expert slots on a 12 GB card) with 2 and 4 active decoders plus cold 16K and 32K
arrivals, and on a sequential `C=1` greedy replay boot. Two facts came back and both are now law in the source.

**1. Slice width is a residency question, not a constant.** The prefill census in the A/B table prices the PCIe
traffic per prefill token directly:

| Arm | Levers | bulk chunks | prefill tok/s | H2D MiB | MB / prefill token |
|---|---|---|---|---|---|
| 0 | all four OFF | 24 | 2,309.4 | 951,132 | 7.61 |
| 1/2/4 | interleave at 1,536 (+prio, +async spill) | 48-54 | 1,370-1,494 | 1.90-2.13 M | 14.46-16.30 |
| 3 | interleave at 1,536 + `HG_PF_SM_RESERVE=16` | 70 | 1,076.7 | 2.31 M | 21.09 |

Slicing at 1,536 tokens **doubled** the PCIe H2D bytes per prefill token (+114%), and the SM-reserve cap tripled
the chunk count on top of that (+177%). The mechanism is coupon collection: `1,536 x 8 = 12,288` token-expert
draws per layer against 512 experts cover `1 - (511/512)^12288 ~= 100%` of the routed set, so every slice pays the
whole cold-expert sweep again instead of amortising it across a chunk. On this class of model the fine slice is
strictly worse than the chunk; on a dense model, or a MoE whose routed experts are essentially all resident, the
fine slice costs pure compute and is the right width. `HG_PF_SM_RESERVE` therefore stays OFF by default.

`bulk_prefill.cpp` now carries the resolution law next to the width law:

```cpp
int64_t v2_resolve_interleave_slice_tokens(int64_t env_slice_tokens, bool env_set, int64_t prefill_chunk,
                                           int64_t vram_expert_slots, int64_t total_routed_experts);
```

An explicit operator width wins. Otherwise a dense model (no routed experts) or a MoE with
`vram_expert_slots * 100 >= total_routed_experts * 85` gets the 1,536-token sub-chunk, and a host-streaming MoE
gets the whole `prefill_chunk` — decode windows between chunks, `0%` H2D amplification. `serve()` calls it once at
boot, after the expert tier is open, from `E.mc.expert_slots_live()` and
`runtime_geometry().n_layers * n_expert`; `HG_INTERLEAVE_CHUNK_TOKENS` unset, empty, `auto`, or `<= 0` all mean
"resolve it", which is why the boot no longer passes `1536` as the parse default — that constant would have been
indistinguishable from an operator override.

**2. An in-flight async spill makes the card look tighter than it is.** The sequential greedy replay was
byte-reproducible across `HG_BASINKV_ASYNC_SPILL=0` and `=1` in one run and diverged in a later one with the same
levers and `interleave slices=0`. The difference was 52.5 MiB of deferred KV pages still held by
`pending_basin_spills` at the moment a VRAM headroom question was asked (`peak_vram_kv_mib 263.0` vs `210.0`):
the elastic tier read that figure, shrank the expert cache from 3,829 slots to 3,746, and the VRAM-hit versus
host-copy reduction order of every later layer moved with it. `serve_ensure_vram_headroom()` now sits in front of
every headroom probe in `hydragen_serve.cpp` (7 call sites, and the hook itself is no longer reachable from the
request path): if a spill batch is pending **and** the card really is under the ask, the batch is reaped first.
When VRAM is ample the path is exactly the shipped zero-sync one.

**Shipped posture after this lane:**

| Lever | Before | Now | Opt-out |
|---|---|---|---|
| `HG_PREFILL_INTERLEAVE` | OFF | **ON** | `=0` |
| `HG_DECODE_STREAM_PRIO` | OFF | **ON** (both tiers) | `=0` |
| `HG_BASINKV_ASYNC_SPILL` | OFF | **ON** | `=0` |
| `HG_INTERLEAVE_CHUNK_TOKENS` | `1536` | **`auto`** (residency law) | any positive integer |
| `HG_QASPLIT_SMIN` | `0.25` | `0.25` | — |
| `HG_PF_SM_RESERVE` | `0` | **`0`** (OFF) | positive integer |

`hg_env_bool` treats any *set* value whose first character is not `0` as ON, so every `=0` opt-out above still
works after the flip; the contract arm pins the flipped parse defaults and keeps the assertion that `serve` never
re-reads `HG_DECODE_STREAM_PRIO`.

**WDDM cleanup closed:** the four v0.3.x-era BasinKV arms flagged above (`hydragen_v2_core_test.cpp` 2609, 2633,
2643, 2762) now read `b.host_base(...)`. The two remaining `dev_base` uses in that file are null checks, which are
legal on any driver. A new contract arm fails if a CPU-side cast of `b.dev_base(` reappears.

**Contract arms added to `engine/serve/test_v040_m13_interleave.py`:** `test_shipped_lever_defaults` (replaces the
Phase 1 default-OFF arm), `test_residency_aware_slice_law_wired`,
`test_vram_headroom_slow_path_reaps_pending_spills`,
`test_basin_unit_never_dereferences_a_device_view_on_the_cpu`; the CJK scan now also covers `composition.cpp` and
`step_executor.cpp`. 13/13 arms pass on the Windows worktree.

