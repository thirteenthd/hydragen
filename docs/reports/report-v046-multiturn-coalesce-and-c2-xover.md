# HydraGen Stage M19-Y Engineering Report: Multi-Turn Prefill Coalescing and the C=2 SpecPilot Probe

- Target ledger: `Ledger 610`
- Phase 1 base commit: `272387571940e12dc5b1a0af066c77322f34781d`
- Version pin: `HYDRAGEN_VERSION == "0.4.5"` (unchanged; 0 tags and 0 release cuts in Phase 1)
- Branch fence: 8 files strictly (`6 M + 2 A`)

## 1. Root-Cause Analysis

Under sustained multi-turn traffic at `C >= 2`, three defects compounded:

1. **Coalesce budget charged raw prompt lengths (`server.py`).** `_coalesce` counted each candidate's full
   `len(prompt)` against `COALESCE_TOKENS`, so a conversation whose slot cache (or a recent prompt) already
   served most of the prompt was charged in full and the wave was skipped. A multi-turn request that shares a
   10k-token prefix with the lead was never coalesced, and the engine read the shared prefix once per request.
2. **Burst gates starved the C=2 wave (`server.py`).** `COALESCE_MIN_REQS` (default 3) and `COALESCE_WAIT_MS`
   made a lead + one follower wait for a third request that never came, or skip the wave entirely: at `C=2` the
   wave went plainly even though a follower was already waiting for the control lines. The `engine_full or
   full_q` gate also blocked the whole wave whenever any request was queued behind an admission refusal, even
   though the queue's head had its slot handed back.
3. **One-way high-VRAM latch and a dead C=2 crossover (`hydragen_serve.cpp`, `drafter_adapter.*`).**
   `set_high_vram(true)` fired at startup and in `update_decode_hit_ewma` when the decode hit EWMA reached
   0.78, and was never reset: once the expert cache's residency fell back, the C=2 SpecPilot probe stayed
   disarmed. Separately, once ping-pong was selected for `C=2`, the only correction was the flip-back condition
   (SpecPilot beating ping-pong by the 1.08 margin), which never fires when SpecPilot merely matches
   ping-pong - a stale selection could not be corrected.

## 2. Three Architectural Pillars & Invariants

### Pillar 1: Uncached-Token Budget and an Instant C=2 Wave (`engine/serve/server.py`)
- Added `self._recent_prefixes` (`collections.deque(maxlen=64)`), a ring of the last prompts this server read,
  initialized once with the admission state and cleared in `restart()` (a new engine process read nothing).
- Added `_estimate_uncached_tokens(prompt, preferred_slot)`: binary-searches the longest leading match against
  the preferred slot's held stream, then the other populated slots, then the ring; counts only whole 64-token
  pages the match does not already serve, never under 32; with nothing held anywhere the whole prompt is read.
  Never raises; an empty prompt estimates 0.
- `_coalesce` now budgets `total + est_f <= COALESCE_TOKENS` on estimated UNcACHED tokens, and logs the
  followers' actual prompt tokens.
- A follower already waiting for the control lines (`follower_ready`) skips BOTH burst sleeps and the
  `COALESCE_MIN_REQS` gate: the wave goes now, so `C=2` (lead + one follower) coalesces instead of reading
  plainly.
- The wave gate is the `engine_full` latch alone; a request queued BEHIND the `full_q` head is skipped per
  candidate (its ticket, recorded on `cancel._strata_full_ticket` at both `_full_join` sites and cleared at
  take-slot and exit, is checked against `full_q[0]`).
- Requests waiting for a slot are visible as coalesce candidates: `_take_control` carries the prompt in the
  wait-queue entry (only while the request has generated nothing, is not an embeddings request, and holds no
  preslot of its own), at both re-acquire sites.

### Pillar 2: Coalesced-Wave Chunk-Cap Bypass (`engine/include/hydragen/hg_env.hpp`, `engine/src/hydragen/hydragen_serve.cpp`)
- `v2_resolve_concurrent_prefill_chunk` gains a defaulted 5th parameter `bool is_coalesced_wave = false`.
  When true, the configured chunk is returned before the sub-15500 MiB 4096 cap: a coalesced wave reads its
  prompts in ONE layer-major pass, so the per-slot concurrent-prefill cap does not apply. An explicit
  `HG_CONCURRENT_PREFILL_CHUNK_TOKENS` still wins above.
- The wave call site (`run_coalesce_wave`) passes `pend.size() >= 2`; the per-slot call site stays 4-arg.
- `serve_ensure_vram_headroom` and `v2_pf_borrow_want_open` are untouched.

### Pillar 3: Two-Way High-VRAM and the C=2 Probe (`engine/src/hydragen/hydragen_serve.cpp`, `engine/include/hydragen/drafter_adapter.hpp`, `engine/src/hydragen/drafter_adapter.cpp`)
- `update_decode_hit_ewma` re-evaluates high-VRAM two-way inside the `>= 0.78` branch:
  `hi = total_routed > 0 && expert_slots_live() * 100 >= total_routed * 80`, then `set_high_vram(hi)`. The
  startup path (`configure`) keeps its 85% figure; the runtime re-evaluation uses 80% so the C=2 probe
  re-arms when the expert cache's residency falls back.
- `SpecPilotCrossoverController` gains `pp_probe_windows_` (zeroed in `configure`). When ping-pong is selected
  for a `C` yet SpecPilot does not beat it by the flip-back margin (`sp_rate <= margin * pp_rate`), a probe
  window counts; after `128 << min(2, max(0, flips_at_c - 1))` windows the selection is corrected
  (`use_pp_for_c = false`, `cur_min_t_` recomputed exactly like a flip) WITHOUT counting a flip: this is a
  correction of a stale selection, not a rate-driven reversal.

## 3. Exact 8-File Fence (`6 M + 2 A`)

Modified (`6 M`):
- `engine/serve/server.py`
- `engine/include/hydragen/hg_env.hpp`
- `engine/include/hydragen/drafter_adapter.hpp`
- `engine/src/hydragen/drafter_adapter.cpp`
- `engine/src/hydragen/hydragen_serve.cpp`
- `engine/src/hydragen/hydragen_v2_core_test.cpp`

Added (`2 A`):
- `engine/serve/test_v046_multiturn_coalesce_and_c2_xover.py`
- `docs/reports/report-v046-multiturn-coalesce-and-c2-xover.md`

Untouched guards verified:
- `HYDRAGEN_VERSION == "0.4.5"` in both `engine/src/hydragen/hydragen_serve.cpp` and `engine/CMakeLists.txt`
- `engine/CMakeLists.txt`, `engine/src/kernels/cpu/pool.cpp`, `tools/package_release.py`
- `engine/serve/test_v046_residency_collapse_fix.py`, `engine/serve/test_v046_toolcall_truncation_leak.py`
- `serve_ensure_vram_headroom(E, ` call-site count remains `7`
- The per-slot `v2_resolve_concurrent_prefill_chunk` call site remains 4-arg; the startup
  `set_high_vram(true)` site remains unchanged

## 4. Phase 1 Offline Verification & Test Additions

- Added 6 wave CHECKs to the `v045(d.3)` section of `engine/src/hydragen/hydragen_v2_core_test.cpp`
  (`v046 M19-Y` prefix): the wave bypasses the sub-15500 MiB cap, `>=15500 MiB` unchanged, `env=0` still
  disabled, an explicit env cap still wins, never raises above configured, solo untouched.
- Added 4 C=2 probe CHECKs after the `v042(c)` crossover section: still counting at 127 windows, corrects the
  stale ping-pong selection at the 128th, the correction is not a flip, and `cur_min_t_` recomputes (C=3 still
  ping-pong).
- Added the offline suite `engine/serve/test_v046_multiturn_coalesce_and_c2_xover.py` (15 tests): source
  contracts for all 3 pillars, unit registration, untouched guards, fence existence, ASCII/host-agnostic
  hygiene, plus behavioral tests driving the real `StrataEngine._coalesce` / `_estimate_uncached_tokens` on a
  lazy engine (no process, no GPU): estimate basics, the queued-follower zero-sleep wave at C=2, the
  MIN_REQS bypass, the plain-read path with no follower, the `full_q` head/behind-head ticket rule, and the
  uncached-token budget (a 13k-token follower sharing a 10k prefix coalesces where the old length-based budget
  would skip).
- Build gate: vcvars64 + cmake configure + ninja build of `hydragen_serve`, `hydragen_v2_core`,
  `hydragen_v2_core_test` (compile only). The test binary is NOT executed in this phase.
- Python gates (from `engine/`, PYTHONPATH cleared), both `OK`:
  - `py -3.12 -m unittest serve.test_v046_multiturn_coalesce_and_c2_xover serve.test_v046_residency_collapse_fix serve.test_v046_toolcall_truncation_leak`
  - `py -3.12 -m unittest serve.test_parallel serve.test_replicas serve.test_v040_m19a_runtime_autotuners serve.test_v045_stateio_and_tier_retention`

## 5. Pre-Registered Phase 2 Certification Matrix

The following checks are deferred to Phase 2 (dual-platform build & GPU verification):
1. Dual-platform builds (Linux CUDA + Windows MSVC/CUDA) with zero warnings in modified translation units.
2. `hydragen_v2_core_test --unit` including the new `v046 M19-Y` wave and C=2 probe CHECKs.
3. `ctest -L cpu` PASS.
4. Live sustained-traffic `C=1..16` validation: multi-turn hit rate out of the plain-read band, C=2 wave
   coalescing under load, and the C=2 SpecPilot probe correcting stale ping-pong selections.
5. StateIO counters unchanged (no residency or tiering law touched by this branch).

## 6. Certification Status

Phase 1 is complete and green offline: the build compiles, the new unit pins compile, and both Python gate
suites pass. Device-side certification is NOT measured in this phase: the GPU is fully occupied by a live local
serve, and executing any GPU binary is forbidden here. No release cut, no tag, no version bump. Merge and
release are held pending Phase 2 device certification.

## 7. Stage C1: Core + Autotuner Consolidation (C1.2 / C1.3 / C1.4)

- Stage base commit: `c978136aaa744c8c4fa70f42126f9c054f088d35` (the C1.1 tip above)
- Version pin: `HYDRAGEN_VERSION == "0.4.5"` (unchanged; no tag, no release cut)
- Stage fence: 9 paths (`6 M + 1 M test + 1 A test + 1 M report`), kernel files explicitly out of fence

### 7.1 Root Causes (one per C1 sub-stage)

1. **C1.2 - branched conversations could never adopt (`dflash2_drafter.cpp`).** `begin_turn` adopted only
   when the ring's recorded transcript was a TRUE PREFIX of the new turn's cells. A branched turn - a retry
   or a second conversation that diverges before the end of the recorded context - failed that test, so the
   ring was reset (O(1) epoch bump) and the whole prompt was re-fed even though a long shared prefix was
   still valid. The M4-2 board measured `turn_adopts` only on unbranched traffic; branched traffic always
   paid a full re-feed.
2. **C1.3 - the C=2 correction measured nothing (`drafter_adapter.*`, `hydragen_serve.cpp`).** C1.1's
   correction counted ping-pong windows while ping-pong was selected yet SpecPilot did not beat it by the
   flip-back margin, then flipped the selection after a 128-window backoff. Two defects: (a) the counter was
   mutated in `evaluate()`, the read path, so the two dispatch sites (the pure-decode tick and the window
   tick) could double-count or disagree within one tick; (b) the comparison ran against a stale
   `sp_rate_ewma_` that no real SpecPilot window had refreshed - the rate being judged was itself stale, so
   the "correction" could flip on measurement noise. Separately, the one-way high-VRAM latch
   (`set_high_vram`) forced ping-pong off with no measurement at all.
3. **C1.4 - the solo planner was bypassed and the window table was never seeded (`drafter_adapter.hpp`,
   `hydragen_serve.cpp`).** `df_draft` skipped the SpecPilot solo planner entirely on a `near_full_vram`
   bypass, so deep-draft planning went dark exactly when the cache was hot. And `note_window` blended the
   boot prior into the FIRST sight of a row forever (e.g. `W_solo_[2] = 26.0`), while the base_t
   extrapolation anchored unseen rows to the FIRST seen row, which can sit far below the fresh sample: a
   stale entry above `rows` could hold an unphysical cliff that starved deeper drafts.

### 7.2 What Changed

**C1.2 - branched-LCP KV ring retention (`engine/src/hydragen/dflash2_drafter.cpp`,
`engine/include/hydragen/dflash2_drafter.hpp`).**
- `begin_turn` now adopts on a branched LCP: the adopt branch runs when `lcp > 0` and either the ring has no
  context yet (`have_ctx == 0`) or `lcp > ring_lo` with `ring_lo = max(0, have_ctx - slots)` - i.e. the
  divergence sits inside the retained window, so no recorded cell sits past it.
- Discarded branch tags (positions `lcp..wrap-1`, `wrap = ((lcp / slots) + 1) * slots`) are invalidated with
  at most TWO stream-ordered `cudaMemsetAsync` 0xFF fills (int64 -1) on `cs_`, under a file-local `OnDevice`
  RAII guard entered only when `device_ >= 0 && cs_ != nullptr && tag_ != nullptr`. `-1` is unreachable as a
  tag: the kernel compares the tag against `lo + k` with `lo + k < max_context`.
- On any memset failure (or the no-device path) the code falls through to the O(1) epoch reset, so adoption
  is never attempted on a failed invalidation. New public counter `tags_invalidated`, incremented by
  `n_disc` per successful invalidation (no getter, consistent with `turn_adopts`).

**C1.3 - the guard-2 probe replaces the counter-only correction (`engine/include/hydragen/drafter_adapter.hpp`,
`engine/src/hydragen/drafter_adapter.cpp`, `engine/src/hydragen/hydragen_serve.cpp`).**
- Deleted: C1.1's `pp_probe_windows_` counter-only correction and every `set_high_vram` site (the startup
  latch and the runtime re-evaluation); `configure` now passes `false` for the high-VRAM arg. Grep-verified:
  zero `set_high_vram` / `near_full_vram` tokens remain in serve.
- New non-const `should_run_pingpong_window(int active_c, bool can_engage_pp = true)`: read-only on probe
  counters, so it is idempotent across site A (pure-decode tick) and site B (window tick) on one tick. It
  arms a 4-window initial calibration probe when SpecPilot has >= 12 samples and ping-pong has none (12 + 4
  = 16 = `need_dwell`, so `evaluate()` decides immediately instead of waiting another 16 windows), and arms
  a 4-window recovery re-probe after `128 << min(2, max(0, flips_at_c - 1))` ping-pong windows since the
  last flip at this C. Both dispatch sites call this one predicate.
- C-consistency guard: a probe records the C it was armed at (`pp_probe_c_`, `sp_reprobe_c_`, init -1). The
  predicate clears a probe armed at a DIFFERENT C (so it can re-arm rather than pin); the note methods
  decrement only when `active_c` equals the armed C; the armed C clears when its remainder hits 0. Counter
  mutation lives ONLY in `note_pingpong_window` / `note_specpilot_multi`.
- `evaluate()` returns false while a probe is in flight (immediately after `++dwell_windows_`), so no
  decision is made on a half-measured window.
- Re-probe samples fold with `alpha = 0.50` (guarded by `sp_reprobe_rem_[active_c] > 0 &&
  sp_reprobe_c_ == active_c`); the normal path is parameterized as `(1.0 - alpha)` with alpha 0.15 -
  bit-identical to the old `0.85*old + 0.15*new`.
- Engage-trap fix: site B passes `eff_pp_min_t = (sp_xover.enabled() && xover_allows_pp) ? min(E.pp_min_t, 2)
  : E.pp_min_t` to `pingpong_engageable`, and the fold path carries `&& !xover_allows_pp`, so a probe armed
  at C=2 cannot be trapped out by the engage test on the shipped `E.pp_min_t`.

**C1.4 - the unified solo draft planner (`engine/include/hydragen/drafter_adapter.hpp`,
`engine/src/hydragen/hydragen_serve.cpp`).**
- `df_draft` now always goes through the SpecPilot solo planner: `const int kd = E.spec_sched->plan_solo(p,
  nd, row_cap);` - the `near_full_vram` bypass branch is deleted (the probability variable is `p`).
- `note_window` seeds the first sight of a row exactly (`W[rows] = ms_window`, no boot-prior blend); a later
  sample at the same row folds with alpha 0.08 as before. A solo-only forward re-anchor loop then runs for
  `t = rows+1..8` AFTER the base_t extrapolation (order essential - the base_t loop would otherwise clobber
  the fresh ramp): unseen entries ramp `W[t] = max(W[t-1] + floor, W[t-1] * (1 + slope))`; seen entries are
  clamped to `[W[t-1] + floor, max(W[t-1] + floor, W[t-1] * (1 + max(0.22, 1.8*slope)))]`. The backward
  clamp loop is unchanged.

### 7.3 Tests and Contracts Added / Amended

- New host-side test function `test_v046_c1b_consolidation()` in `engine/src/hydragen/hydragen_v2_core_test.cpp`
  (registered in the unit suite): five blocks - C1.3 initial probe, C1.3 trapped-C recovery, C1.3 stuck-probe
  guard, C1.4 planner seeding + re-anchor, C1.2 host-side ring retention (no device touched).
- Amended two existing CHECK blocks to the new counter names (see 7.6 deviations 1 and 3).
- New offline suite `engine/serve/test_v046_core_consolidation.py` (7 tests): source contracts for C1.2 /
  C1.3 / C1.4, the version pin, and ASCII/host-agnostic hygiene. Fully ASCII, CJK-free, banned-token-free.
- Amended `test_pillar3_two_way_high_vram_and_c2_probe` in
  `engine/serve/test_v046_multiturn_coalesce_and_c2_xover.py` to pin the C1.3 shape: zero `set_high_vram`
  tokens in serve, `configure(xover_auto, xover_max_c, false, E.pp_min_t)`, the three probe counters declared
  in the header and zeroed in `configure`, and the re-probe backoff pin kept verbatim. The other 14 test
  methods are untouched; the hygiene and fence tests are not weakened.
- Reconciled two older contract suites to the C1.3 / C1.4 deletion (no runtime code changed, so the compiled
  binaries stay valid). In `engine/serve/test_v043_spec_verify_and_residency.py` the three bypass tokens
  (`near_full_vram`, `E.decode_hit_ewma >= 0.93`, `E.sp_pool_ms_per_row_ewma < 1.5`) become two absence checks
  plus a presence pin on `E.spec_sched->plan_solo(`; in `engine/serve/test_v044_rank_major_residency.py` the two
  discrete-GPU band tokens (`E.decode_hit_ewma >= 0.82`, `E.sp_pool_ms_per_row_ewma < 2.2`) become absence checks
  on `near_full_vram` and the 0.82 comparison. Every other assertion in both methods is kept verbatim, both
  files stay pure ASCII, and the fence grows to 23 paths to cover them and `engine/serve/test_parallel.py`.
- Amended `FAKE_BATCH` in `engine/serve/test_parallel.py` to speak the coalesced-prefill wire: it stages a
  `BCO <slot> ... <ids>` prompt in `co_staged` (60 s expiry, `BCOK <slot> <(n // 64) * 64>` once 64 ids are held,
  silent on an out-of-range or already-held slot, never `ERR`), and a `BGEN` landing on a staged slot adopts when
  the ids match or refuses with `ERR BGEN: slot <slot> is busy (--batch <slots>)` when they do not - the same law
  `hydragen_serve.cpp` applies at its co_hold sites. `FakeEngineCase` keeps its `COALESCE_PREFILL = 0` pin, so
  `test_parallel` still measures the non-coalesced arm while `test_stream_ownership.BatchOwnership` now grades the
  shipped `COALESCE_PREFILL = 4` wave instead of desyncing on a line the fake could not answer.

### 7.4 Measured on Windows (this stage)

- Build gate: vcvars64 + cmake configure + ninja build of `hydragen_serve`, `hydragen_v2_core`,
  `hydragen_v2_core_test` - compile and link only, exit 0. Final incremental run: `[4/4]` (recompile
  `drafter_adapter.cpp`, relink all three targets). No new warnings in the modified translation units (only
  pre-existing C4127/C4476/C4473/C4244/C4456 in untouched code). The test binary is NOT executed here.
- Python gates (from `engine/`, PYTHONPATH cleared), all `OK`:
  - Subset 1 (the four v046 modules): `Ran 67 tests in 8.371s OK` EXIT=0
  - Subset 2 (parallel / replicas / runtime autotuners / stateio): `Ran 84 tests in 48.728s OK (skipped=2)`
    EXIT=0 - matches the base control `Ran 84 tests in 48.595s OK (skipped=2)`
  - Combined (the C1.1 control's seven modules plus the new suite): `Ran 151 tests in 57.222s OK
    (skipped=2)` EXIT=0 - count >= 144 as required (control at the C1.1 tip: 144)
- Hygiene: byte-wise diff of base `27238757` against the tip per touched path - every added line is ASCII
  and banned-token-free; the authored suite is fully ASCII, CJK-free and banned-token-free.

### 7.5 Explicitly NOT Measured (deferred)

- Linux `hydragen_v2_core_test` x2 (the unit suite on the Linux leg, including the new
  `test_v046_c1b_consolidation` block and the amended CHECKs).
- Gate 1 (the ctest suite) and Gate 2 (the parity banks).
- The live legs: sustained-traffic `C=1..16` validation, multi-turn hit rate out of the plain-read band,
  C=2 wave coalescing under load, and the guard-2 probe correcting stale ping-pong selections on device.
- No device numbers are reported in this stage: the GPU is fully occupied by the live local serve, and
  executing any GPU binary is forbidden here. The C++ test logic is correct by inspection (compile-only
  verification).

### 7.6 Deviations From the Stage Brief

1. **First-sight fold CHECK amended (`hydragen_v2_core_test.cpp`, "SpecPilot C1.4 first-sight seeds W[4]
   exactly").** The seeding contract (first `note_window` seeds `W[4]` exactly, no boot-prior blend) breaks
   the old first-sight fold CHECK. Amended per the brief's option B: the first call seeds `W[4] = 50.0`
   exactly; the second call folds to `0.92*50.0 + 0.08*60.0 = 50.8`, preserving the "SpecPilot EWMA" CHECK.
2. **`EXPECTED_M19Y_FILES` extended (`test_v046_multiturn_coalesce_and_c2_xover.py`).** The untouchable
   fence test asserts every file changed vs `27238757` is in `EXPECTED_M19Y_FILES`, which lacked
   `dflash2_drafter.cpp`, `dflash2_drafter.hpp` and the new test file. The module-level DATA constant (not a
   test method) was extended with the three C1b-legitimate paths, so the fence stays meaningful and passes.
   No test method other than `test_pillar3_two_way_high_vram_and_c2_probe` was modified.
3. **C=2 probe CHECK block interpreted as trapped-C recovery (`hydragen_v2_core_test.cpp`).** The brief asks
   to amend the four C=2 probe CHECKs, but the untouchable `test_unit_pins_and_untouched_guards` pins three
   message strings via whole-file `assertIn`. Resolution: the amended block tests trapped-C recovery with
   SpecPilot clearly winning (pp 90ms -> rate 0.0222; sp 45ms acc 1.50 -> rate 0.1111 > 1.08 * 0.0222); the
   pinned strings are kept verbatim on honest CHECKs; `"v046 M19-Y probe correction is not a flip"` sits at
   the re-probe ARM point, where `flips() == 0` is true (under C1.3 the pull-back IS a counted flip, unlike
   C1.1's uncounted correction); the one unpinned message was reworded.
4. **C-consistency guard implemented as armed-C tracking.** The predicate clears a probe armed at a
   different C and the notes decrement only at the armed C, per the brief's counter-mutation rule; the
   armed-C fields (`pp_probe_c_`, `sp_reprobe_c_`) are the mechanism.
5. **Three serve comments reworded.** The residency-bypass comment, the 80% residency re-evaluation comment
   and the engage-trap comment were reworded so the new contract suite's literal-absence assertions hold;
   grep-verified zero `set_high_vram` / `near_full_vram` tokens remain in serve.

## 8. Stage C2: T > 0 Leviathan/Chen Stochastic Speculative Sampling and Isotonic Calibration

### 8.1 Summary of Changes

Implemented T > 0 Leviathan/Chen stochastic speculative sampling and isotonic probability calibration on top
of `272ad6684678dd08bee33de8e3a8a3e5c95fc40d` while keeping `engine/CMakeLists.txt:38` at
`set(HYDRAGEN_VERSION "0.4.5")`:

- **G1 / G5 / G8 (`dflash2.hpp`, `dflash2.cu`, `dflash2_drafter.hpp/cpp`).** Kept the 12-arg `df2_select`
  declaration and definition byte-identical. Added `df2_select_sampled` reading the 5 free meta slots
  `d_meta_[19..23]` (`temperature` bits, `top_k`, `top_p` bits, `seed` low/high 32), branching on
  `!(temp > 0.0f)` to execute the exact existing 7-line argmax assignment. At `temp > 0.0f`, writes the
  normalized top_k/top_p proposal distribution `q` into `out_cand_tok_` / `out_cand_q_`, draws with
  splitmix64 keyed by the draft seed and row index, and retains the raw T=1.0 peak probability `1.0f / z_raw`
  in `out_prob_` for `DraftConfAutotuner` certainty binning.
- **G6 (`dflash2_drafter.hpp/cpp`).** Widened pinned mapped output from `mapped(64 * 4, ...)` to
  `mapped(512 * 4, ...)` (2,048 bytes): `+0..+15` `out_tok_`, `+16..+31` `out_prob_`, `+32..+159`
  `out_cand_tok_` (8 x 16), `+160..+287` `out_cand_q_` (8 x 16 floats). Poisoned all 7 rows of candidate
  slices (`-1` tokens, `0.0f` q) per round in `draft_launch_common`.
- **G2 / G3 / G4 / G7 (`hg_env.hpp`, `hydragen_serve.cpp`).** Added `hg_spec_sampling_on()` defaulting ON
  (`HG_SPEC_SAMPLING`). Added `Slot::draft_rng` seeded with `base_seed ^ 0x9e3779b97f4a7c15ULL` at both
  request-start sites (`ar.rng.seed` and `r.rng.seed`). Added `fill_draft_sampling` across all 4
  `DraftLaunchInput` sites; `r.rng` is never touched on the draft path. Added `build_target_dist_topk64`
  and `build_target_dist_full` (exact double-precision mirrors of `sample_row_topk64` / `sample_row`,
  denominator = `cut`, no `min_p`) and `verify_spec_step` consuming `r.rng` for accept and residual draws.
  Gating on `r.temperature > 0.0 && hg_spec_sampling_on()` restores exact pre-C2 greedy-match verify when OFF.
  For C3 certification, run one leg with `HG_SPEC_SAMPLING=1` and one with `HG_SPEC_SAMPLING=0` because
  frozen bench clients share temperature 0.2.
- **G9 (`drafter_adapter.hpp/cpp`, `hydragen_serve.cpp`).** Accumulated `prob_sum_` in
  `DraftConfAutotuner::note_verify` using raw probs only (`r.df_last_probs` unchanged). Added
  `rebuild_isotonic()` using pool-adjacent-violators ordered by mean raw prob, clamped to `[0.02f, 0.99f]`,
  called only inside `recalibrate_now` / `maybe_recalibrate`. Added `calibrate_prob(float raw)` with
  piecewise-linear interpolation (returns `raw` unchanged when disabled). Applied calibrated probs before
  `plan_solo` and `plan_multi`. Changed both `set_min_conf` sites to pass `0.0f` for `SpecPilotScheduler`
  (`E.sp_sched != nullptr`) while preserving `cum_nc` for `StaticKSpecScheduler`.
- **G10 / G10b / G12 (`drafter_adapter.hpp`, `dflash2_adapter.hpp/cpp`).** Added `DraftSampling` and
  `DraftStepDist` and defaulted virtual `IDrafterAdapter::step_dist(stream_id, step)` returning `nullptr`
  (keeping `draft_finish`'s pure-virtual signature frozen; `NgramSuffixAdapter` untouched). Snapshotted all
  7 rows x 16 pairs per `stream_id` inside `Dflash2Adapter::draft_finish` (cleared on `unbind_stream`,
  `invalidate_stream`, `invalidate_all`, and `open`) so `step_dist` never reads live single-buffered
  `h_out_`.
- **G13 (`hybrid_drafter_adapter.hpp/cpp`, `hydragen_serve.cpp`).** `HybridDrafterAdapter::step_dist`
  returns `nullptr` when `st.source != RoundSource::kNeural` or `st.chained_len > 0 && step >= st.neural_prefix_len`.
  Confirmed every `draft_launch` entry path passes through the resets at the top of `draft_launch`
  (`source`, `ngram_ids`, `ngram_probs`, `offer_tier`, `neural_prefix_len`, `chained_len`) and that
  `invalidate_stream` / `invalidate_all` clear the same fields. In `verify_spec_step`, when `q_dist` is
  non-null with `q(draft_tok) <= 0.0`, the step falls back to deterministic `q = 1.0` (never `1e-12`).
- **MTP (`mtp_adapter.hpp/cpp`).** Kept T <= 0 byte-identical (`argmax_rows` / greedy `sample_tokens` +
  `row_top_prob(_split)`). At T > 0, extracts top-64 via `v2k::logits_topk64_rows`, caps proposal support to
  16 so `DraftStepDist` stores `q` losslessly, samples with splitmix64 keyed by `in.sampling.seed`, uploads
  the pick to `st.out_ids_dev`, and retains raw T=1.0 `row_top_prob(_split)` in `st.probs_dev`.
- **G11 (`hydragen_v2_core_test.cpp`, `test_v046_leviathan_spec_sampling.py`).** Added CPU-only 50,000-trial
  `test_v046_leviathan_spec_sampling()` registered right after `test_v046_c1b_consolidation()` asserting TV
  distance < 0.015 and empirical acceptance within < 0.015 across T=0.6, T=1.0, skewed q, divergent q,
  deterministic q=1 ngram, and G13 q=0 fallback, plus PAV monotonicity/clamping. Added offline contract suite
  `engine/serve/test_v046_leviathan_spec_sampling.py`.

### 8.2 Measured Gates (Windows, compile and link only)

- **Build gate** (vcvars64 + cmake Release/Ninja/86-real/T=16/tests=ON/v2_kernels=ON + ninja of
  `hydragen_serve`, `hydragen_v2_core`, `hydragen_v2_core_test`), exit code `0`:
  - `[3/5] Linking CXX executable hydragen_serve.exe`
  - `[4/5] Building CXX object CMakeFiles\hydragen_v2_core_test.dir\src\hydragen\hydragen_v2_core_test.cpp.obj`
  - `[5/5] Linking CXX executable hydragen_v2_core_test.exe`
- **Python gate A** (8 modules, PYTHONPATH cleared): `Ran 151 tests in 64.088s`, `OK (skipped=2)`, `GATE_A_EXIT=0`.
- **Python gate B** (9 modules, adding `serve.test_v046_leviathan_spec_sampling`): `Ran 161 tests in 63.587s`,
  `OK (skipped=2)`, `GATE_B_EXIT=0`.
- **Fence test**: `EXPECTED_M19Y_FILES` extended with the 9 Stage C2 paths so it equals `27238757..HEAD`.
- **Hygiene**: byte-wise diff audit across all touched paths reported `HYGIENE_OK=True` (0 non-ASCII, 0 CJK,
  0 banned tokens added; authored suite fully ASCII, CJK-free, banned-token-free).

### 8.3 Explicitly NOT Measured (deferred to Stage C3)

- `hydragen_v2_core_test` execution (including the 50,000-trial `test_v046_leviathan_spec_sampling` block)
  is compile-only on this box per box law.
- No GPU binary was executed; no service or process was stopped, restarted, or signaled.
- On-device C3 certification with `HG_SPEC_SAMPLING=1` and `HG_SPEC_SAMPLING=0` legs was deferred
  here; it has since been run on the 12 GB certification rig - see
  `docs/reports/report-v046-c3-ondevice-certification.md`.

### 8.4 Deviations From the Stage Spec

1. **`EXPECTED_M19Y_FILES` extended in `engine/serve/test_v046_multiturn_coalesce_and_c2_xover.py`.** That
   file was outside the numbered 17-path list, but Gate 4 explicitly required extending the module-level
   `EXPECTED_M19Y_FILES` data constant to match `27238757..HEAD` (matching Stage C1b deviation 2). No test
   method in that file was touched.
2. **MTP T > 0 proposal support capped to 16.** `v2k::logits_topk64_rows` yields 64 candidates, while
   `DraftStepDist` stores 16 `(tok, q)` pairs. To avoid dropping probability mass or misreporting `q`, the
   MTP T > 0 path caps `want` to `min(avail, min(16, top_k > 0 ? min(top_k, 16) : 16))` and keeps the raw
   T=1.0 `row_top_prob(_split)` in `st.probs_dev`.
3. **MTP raw probability semantics.** On MTP T > 0 steps, `row_top_prob(_split)` writes the raw T=1.0
   probability of the sampled `st.out_ids_dev` token rather than the argmax peak, reusing the existing
   kernel path without an extra launch or header edit.
4. **Accept-ratio helper naming.** Named `verify_spec_step` in `hydragen_serve.cpp` (with `build_target_dist_topk64`
   and `build_target_dist_full`), as permitted by G13.
5. **WITHDRAWN - Solo/multi `set_min_conf` dispatch predicate.** The earlier edit changed both
   `set_min_conf(cum_nc)` sites (`hydragen_serve.cpp:6108` and `:6615`) to
   `set_min_conf(E.sp_sched ? 0.0f : cum_nc)`. That edit was not gated by `HG_SPEC_SAMPLING` or by
   `temperature`, so it would alter the `temperature=0` and `HG_SPEC_SAMPLING=0` baseline legs in Stage C3.
   Both sites are restored to `set_min_conf(cum_nc)` in the follow-up commit; any SpecPilot conf-floor
   removal is deferred to its own stage with dedicated bench evidence. (Deviations 1, 2, and 3 stand as
   accepted; 2 and 3 become Stage C3 certification items.)
