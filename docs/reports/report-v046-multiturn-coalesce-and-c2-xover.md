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
