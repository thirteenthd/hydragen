# HydraGen v0.4.0 M16 Report: SpecPilot Dynamic Rings, Corpus Ring, and Neural-Tail Chaining

## Status

- **Phase 1 (Static Integration & Offline Contract Verification):** COMPLETE (NO-BUILD phase; C++/CUDA compilation and GPU runs deferred to Phase 2).
- **Phase 2 (Dual-Platform Build & GPU Benchmark Certification):** PENDING.
- **Engine Version Constant:** `HYDRAGEN_VERSION == "0.3.6"` (unchanged).
- **Default Posture:** `HG_SPECPILOT` remains default `false` (`0`); `HG_HYBRID_LOOKUP_CHAIN` and `HG_NGRAM_CORPUS` default ON and honor explicit `=0` opt-outs.

## Campaign 11-File Fence

### Wave 1 - Lane 1 (Adapters, Corpus Ring, Tail Chaining, SpecPilot Scheduler)
1. `engine/include/hydragen/hg_env.hpp`
2. `engine/include/hydragen/drafter_adapter.hpp`
3. `engine/include/hydragen/ngram_suffix_adapter.hpp`
4. `engine/src/hydragen/ngram_suffix_adapter.cpp`
5. `engine/include/hydragen/hybrid_drafter_adapter.hpp`
6. `engine/src/hydragen/hybrid_drafter_adapter.cpp`
7. `engine/src/hydragen/dflash2_adapter.cpp`

### Wave 1 - Lane 2 (Serve SpecPilot Integration & Dynamic 4-Ring Ownership)
8. `engine/src/hydragen/hydragen_serve.cpp`

### Wave 2 - Lane 3 (Unit Tests, Offline Contract Suite, Phase 1 Report)
9. `engine/src/hydragen/hydragen_v2_core_test.cpp`
10. `engine/serve/test_v040_m16_specpilot_chain.py`
11. `docs/reports/report-m16-specpilot-and-chaining.md`

## Pre-Flight Bug Catches and Fixes

1. **Catch 1 - Raw slot ID passed to `on_commit_rollback` in multi-stream mode:**
   In `hydragen_serve.cpp` (`run_spec_window_multi`), rollback previously passed raw slot IDs rather than the dynamic ring index. Fixed by introducing `sp_claim_ring(Engine&, Slot&)` and forwarding the resolved `ring` handle consistently across multi-stream feeds, launches, and rollbacks.
2. **Catch 2 - `df_begin` adoption counter, ring owner, mapper capacity, and `draft_conf` forwarding:**
   `df_begin` now gates `sp_ring_adopts` on `E.specpilot && E.sp_multi` and calls `set_ring_owner(ring, r.id)` unconditionally under `E.specpilot`. `E.sp_rings.configure` falls back to `(int) E.slots.size()` when `max_rings <= 0`, and `dcfg.draft_conf = o.draft_conf` is forwarded during drafter open.
3. **Catch 3 - `Dflash2Adapter` stream/all invalidation ignoring dynamic ring ownership:**
   In `dflash2_adapter.cpp`, `invalidate_stream` now scans `0 .. Dflash2Drafter::kRings - 1` matching `ring_state(r).owner_slot_id == (int) stream_id` when `multi_mode()` is active, and `invalidate_all` invalidates all rings in multi mode instead of ring 0 only.
4. **Catch 4 - Cooldown context feed pointer/length, `C=1` zero-streak cooldown, and census:**
   Cooldown and miss-cooldown `on_window_context` calls in `hydragen_serve.cpp` now pass `r.toks.data() + r.df_src_pos` and `r.df_src_n` (instead of `nullptr, 1`), `r.sp_zero_streak` triggers solo cooldown after consecutive zero-accept rounds, `on_verified_tokens` feeds non-speculative windows into the corpus ring, and `draft2:` logs all 5 M16 counters (`hybrid_chain_rounds`, `hybrid_chain_proposed`, `hybrid_chain_accepted`, `ngram_corpus_hits`, `ngram_corpus_tokens`).
5. **Catch 5 - CUDA-free header law & backward-compatible SpecPilot signatures:**
   `drafter_adapter.hpp`, `ngram_suffix_adapter.hpp`, and `hybrid_drafter_adapter.hpp` remain 100% CUDA-header-free. The 8-arg and 9-arg `specpilot_allocate` overloads and 3-arg `specpilot_sreq` remain bit-identical to `dW_floor == 5.0`.

## Architecture Summary

### M16-A: Intra-Window `DFlash2/MTP -> ngram` Tail Chaining
- `HybridDrafterAdapter::maybe_chain_neural_tail` computes the confident neural prefix `k_neural` using cumulative probabilities against `chain_conf_` (`max(cfg.draft_conf, hg_hybrid_chain_conf())`, default `0.35`).
- If `1 <= k_neural < target_cap`, `NgramSuffixAdapter::extend_tail` performs a strictly read-only lookup (private transcript first, then verified corpus ring) to splice suffix continuations over low-confidence tail slots.
- On chain miss, original neural IDs and probabilities pass through bit-exactly.
- In `on_commit_rollback`, credit is split cleanly between the neural prefix (`n_prop`, `n_acc`) and the chained tail (`c_prop`, `c_acc`). The chain EWMA (initial prior `0.75f`) is updated only when verification actually reaches the chained tail (`accepted >= neural_prefix_len`), preventing unfair penalization on early neural-prefix rejections.
- Controlled via `HG_HYBRID_LOOKUP_CHAIN` (default `1`), `HG_HYBRID_CHAIN_MIN_MATCH` (default `3`), and `HG_HYBRID_CHAIN_CONF` (default `0.35`).

### M16-B: 0 B-VRAM Cross-Slot Verified Reply Corpus Ring
- `NgramSuffixAdapter` maintains a bounded host-only token ring (`corpus_tokens_`, default cap `65536` via `HG_NGRAM_CORPUS_TOKENS`, toggle `HG_NGRAM_CORPUS` default `1`) requiring `0` bytes of VRAM.
- Only verified tokens enter the ring via `on_commit_rollback` and `on_verified_tokens`; unverified prompt tokens (`begin_turn` / `on_prefill_taps`) and rejected drafts never enter.
- Disjoint streams or non-contiguous position jumps insert a `-1` boundary sentinel; suffix matching and continuation extraction never cross a `-1` seam.
- Secondary lookup triggers only on private-transcript miss with minimum match length `>= 3`, reporting `ngram_corpus_hits` and `ngram_corpus_tokens`.

### M16-C: Dynamic 4-Ring SpecPilot, `C=1` Cooldown, and Unvisited `W[T]` Cliff Fix
- `DrafterRingMapper` maps arbitrary active slot IDs (`0..15`) onto the 4-ring DFlash2 multi-mode pool via LRU-by-round eviction, returning `evicted` and `fresh` flags so serve resets stale slot state cleanly.
- `SpecPilotScheduler` tracks `seen_solo_[9]` and `seen_multi_[9]`, re-projecting unvisited `W[t]` entries linearly from the lowest observed `base_t` with floor `specpilot_dw_floor(w_base) = clamp(0.10 * w_base, 0.5, 5.0)` (returning `5.0` when `w_base <= 0.0`), eliminating `+20 ms` unvisited cliffs on fast GPUs while preserving legacy 8-arg/9-arg/3-arg defaults.
- Solo SpecPilot mirrors multi-mode cooldown using `sp_zero_streak` and `sp_cool`.

## Phase 1 Verification Summary

- Core unit test `[m16 chain_corpus_specpilot]` added and registered in `engine/src/hydragen/hydragen_v2_core_test.cpp` (pure CPU, 0 GPU allocations; compilation and execution pending Phase 2).
- Offline contract suite `engine/serve/test_v040_m16_specpilot_chain.py` added and executed alongside the 7 existing offline Python suites.

## Phase 2 Certification Placeholders

### Stage 2.1 - Dual-Platform Build & Structural Gates (PENDING)
| Gate | Linux | Windows | Notes |
| --- | --- | --- | --- |
| Clean build (`hydragen_v2_core_test`, `hydragen_serve`) | PENDING | PENDING | CMake/Ninja/CUDA |
| `--unit` (incl. `[m16 chain_corpus_specpilot]`) | PENDING | PENDING | Pure CPU + unit suite |
| `ctest -L cpu` | PENDING | PENDING | Full CPU label |
| Gate 1 | PENDING | PENDING | Pending Phase 2 run |
| Gate 2 (`8/8`) | PENDING | PENDING | Pending Phase 2 run |

### Stage 2.2 - GPU Correctness & Performance Matrix (PENDING)
| Metric | Target | Result |
| --- | --- | --- |
| `C=1..4` logit bit-exactness | `0.000e+00` | PENDING |
| `novel_prose` parity / floor | `>= 99%` | PENDING |
| `C=2..3` fleet throughput lift (high slot IDs) | `>= +15%` | PENDING |
| `C=4` exclusive Ping-Pong regression | `0%` | PENDING |
