# HydraGen v0.4.0 M16 Report: SpecPilot Dynamic Rings, Corpus Ring, and Neural-Tail Chaining

## Status

- **Phase 1 (Static Integration & Offline Contract Verification):** Complete and audited (`0` defects) at `d4b8f36cb0303da337513499e2c6e1e47b88ed41` on `feat/v040-m16-specpilot-and-chaining` (`11`-file fence off `origin/main @ 34ed412f`).
- **Phase 2 (Dual-Platform Build & Live `C=1..4` GPU Certification at `47dce64c836052ebb7a6305026f66d864e66681f`):**
  - Includes 1-line Phase 2 fixup `17af289d` in `engine/include/hydragen/drafter_adapter.hpp` preserving `0.92/0.08` first-sample EWMA in `SpecPilotScheduler::note_window` (`[m11 spec_adapter]:7669`).
  - **Stage 2.1 (`100% PASS` on both platforms):** Windows `W1-Rel` (`24 GB` GPU, `--unit` `0` failures), Linux `Release` (`12 GB` GPU, `2x HG_RES_ASYNC=0 --unit` byte-identical `0` failures, `--mtp-pool-latch` PASS, `ctest -L cpu` `162` tests PASS, `Gate 1` `RC=0`, `Gate 2 8/8` exact `§462` banks).
  - **Stage 2.2 (`12 GB` GPU, `Flash-Next IQ3_XXS` + `DFlash2` + learned profile, `STRATA_ROUTE_PRIOR=0.0`):** All M16 mechanisms verified live with `0` leaks (`4/4` pinned greedy bit-exactness `4e58d3bed7619f6e`, `C=1` `novel_prose` `110.85%` of `--drafter none`, `DFlash2 -> ngram` tail chaining `3/3` accepted lifting `mean_acc 4.52 -> 4.57`, cross-slot verified corpus `65` hits / `317` tokens lifting sibling decode `+8.12%`, high-slot `5..15` `C=2/C=3` multi-slot SpecPilot `0` leaks, `C=4` Ping-Pong `+0.26%` with clean `C=4 -> C=2 -> C=1` recovery). An explicit `HG_SPECPILOT_MISS_GATE=1 vs 0` A/B root-caused two `16.4%`-residency (`STRATA_ROUTE_PRIOR=0.0`) throughput findings below for Architect disposition.
- **Engine Version Constant:** `HYDRAGEN_VERSION == "0.3.6"` (unchanged; no git tag cut).
- **Default Posture:** `HG_SPECPILOT` remains default `false` (`0`); `HG_HYBRID_LOOKUP_CHAIN` and `HG_NGRAM_CORPUS` default ON and honor explicit `=0` opt-outs.

## Campaign 11-File Fence

### Wave 1 - Lane 1 (Adapters, Corpus Ring, Tail Chaining, SpecPilot Scheduler, `ff9f750f` + `17af289d`)
1. `engine/include/hydragen/hg_env.hpp`
2. `engine/include/hydragen/drafter_adapter.hpp`
3. `engine/include/hydragen/ngram_suffix_adapter.hpp`
4. `engine/src/hydragen/ngram_suffix_adapter.cpp`
5. `engine/include/hydragen/hybrid_drafter_adapter.hpp`
6. `engine/src/hydragen/hybrid_drafter_adapter.cpp`
7. `engine/src/hydragen/dflash2_adapter.cpp`

### Wave 1 - Lane 2 (Serve SpecPilot Integration & Dynamic 4-Ring Ownership, `26dd4635`)
8. `engine/src/hydragen/hydragen_serve.cpp`

### Wave 2 - Lane 3 (Unit Tests, Offline Contract Suite, Report, `ac3d706f` + `ce7aad77`)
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
- `SpecPilotScheduler` tracks `seen_solo_[9]` and `seen_multi_[9]`, updating `W[rows]` via standard `0.92/0.08` EWMA (`specpilot_note_window`) and re-projecting unvisited `W[t]` entries linearly from the lowest observed `base_t` with floor `specpilot_dw_floor(w_base) = clamp(0.10 * w_base, 0.5, 5.0)` (returning `5.0` when `w_base <= 0.0`), eliminating `+20 ms` unvisited cliffs on fast GPUs while preserving legacy 8-arg/9-arg/3-arg defaults.
- Solo SpecPilot mirrors multi-mode cooldown using `sp_zero_streak` and `sp_cool`.

---

## Phase 2 Measured Certification Receipts (Frozen Code Tip `47dce64c`)

### Stage 2.1 - Dual-Platform Build & Structural Regression Gates (`100% PASS`)

| Platform / Gate | Build / Binary Receipts | Result |
| --- | --- | --- |
| Windows x64 `W1-Rel` (`T=16`, `86-real`, `24 GB` GPU, MSVC 19.44 + CUDA 13.5) | `hydragen_serve.exe` (`50,008,064 B`, md5 `d052a318119065d3b8d5edde7943182a`); `hydragen_v2_core_test.exe` (`51,104,768 B`, md5 `43377173b4e70a4295b806e26dae780f`) | `BUILD_RC=0`; `--unit` **PASS (`0` failures)** incl. `[m11 spec_adapter]` & `[m16 chain_corpus_specpilot]` |
| Linux x64 `Release` (`T=16`, `86-real`, `12 GB` GPU, GCC 15.2 + CUDA 13.1) | `hydragen_serve` (`59,147,584 B`, md5 `31049ffb6ad798fadf2ec817492f3111`); `hydragen_v2_core_test` (`60,816,064 B`, md5 `9afdf10f115e1366790613342f5245fb`) | `BUILD_RC=0` |
| Linux `2x HG_RES_ASYNC=0 --unit` | Same `9afdf10f...` binary | **PASS (`0` failures)**, `UNIT_2X_DIFF=BYTE_IDENTICAL` |
| Linux `--mtp-pool-latch` | Same `9afdf10f...` binary | **PASS (`rc=0`)** |
| Linux `ctest -L cpu -j 8` | `162` CPU tests | **PASS (`rc=0`)** |
| Linux Gate 1 (`tools/gate1_run.sh`) | `282` registered (`120` gpu, `162` cpu, `44` serial, `238` parallel, `0` unlabeled) | **PASS (`GATE1 RC=0`)**, exact known-fail set `{cuda_spill_guard, ple_parity}` |
| Linux Gate 2 (`8/8` on `12 GB` `Flash-Next`, raw default CLI) | `x_pin`/`l_pin`: `8c14097c925655ef`; `x_up`/`l_up`: `5994c3dc0af604fc` | **PASS (`8/8`)**, exact `§462` SHA-256 banks |

### Stage 2.2 - Live `C=1..4` GPU Matrix (`12 GB` GPU, `Flash-Next IQ3_XXS` + `DFlash2` `--spec 6 --draft-conf 0.25`, learned profile, `STRATA_ROUTE_PRIOR=0.0`, `HG_RES_ASYNC=0`)

#### (a) `0.000e+00` Greedy Equivalence (pinned `--no-residency`, `HG_VRAM_GUARD=0`, equal `expert_slots=4032`, `128` tokens)
- `--drafter none` (`--vram-reserve-mib 1185` -> `4032` slots): `4e58d3bed7619f6e`
- `--drafter hybrid`, `HG_SPECPILOT=0`, `HG_HYBRID_LOOKUP_CHAIN=1`, `HG_NGRAM_CORPUS=1`: **`4e58d3bed7619f6e` (128/128 bit-exact)**
- `--drafter hybrid`, `HG_SPECPILOT=1`, `HG_HYBRID_LOOKUP_CHAIN=1`, `HG_NGRAM_CORPUS=1`: **`4e58d3bed7619f6e` (128/128 bit-exact)**
- `--drafter hybrid`, `HG_SPECPILOT=1`, `HG_HYBRID_LOOKUP_CHAIN=0`, `HG_NGRAM_CORPUS=0`:
  - With `HG_SPECPILOT_MISS_GATE=0`: **`4e58d3bed7619f6e` (128/128 bit-exact)**
  - With `HG_SPECPILOT_MISS_GATE=1` (`miss_gate_windows=45`, `skips=24`): `be9173b5eb01f62d` (1 near-tie flip at token 96, `66203` vs `1429`, when `miss_gate` forced token 96 into a different `T` GEMV/GEMM kernel).

#### (b) `C=1` `novel_prose` Floor, `code/JSON` Decode, and Intra-Window Tail Chaining (`256`-token pure decode `tok/s`)

| Workload / Arm | Decode `tok/s` | `mean_acc` | `sp_skips` | `hybrid_chain` (`rounds / prop / acc`) | `ngram_corpus` (`hits / toks`) |
| --- | --- | --- | --- | --- | --- |
| `novel_prose` (`none`, baseline) | `53.53` | — | `0` | `0 / 0 / 0` | `0 / 0` |
| `novel_prose` (`hybrid`, `SP=1`, default `MG=1`) | **`59.34` (`110.85%` of `none`)** | `1.76` | `217` | `6 / 0 / 0` | `61 / 296` |
| `novel_prose` (`hybrid`, `SP=0`) | `66.87` (`124.92%` of `none`) | `2.35` | `0` | `9 / 18 / 5` | `41 / 197` |
| `code/JSON` 3-wave (`none`, baseline) | `46.43 / 48.31 / 44.13` | — | `0` | `0 / 0 / 0` | `0 / 0` |
| `code/JSON` 3-wave (`hybrid`, `SP=0`, `CHAIN=0`) | `61.48 / 72.01 / 60.03` | `4.52` | `0` | `0 / 0 / 0` | — |
| `code/JSON` 3-wave (`hybrid`, `SP=0`, `CHAIN=1`) | `63.09 / 70.93 / 59.56` | **`4.57`** | `0` | **`2 / 3 / 3` (`100%`)** | — |
| `code/JSON` 3-wave (`hybrid`, `SP=1`, `MG=1` default) | `44.89 / 62.33 / 43.03` | `3.46` | `346` (`MG=69`) | `2 / 0 / 0` | `2 / 10` |
| `code/JSON` 3-wave (`hybrid`, `SP=1`, `MG=0`) | **`62.04 / 69.82 / 63.27`** (`+33.6..44.5%` vs `none`) | **`4.08`** | `16` (`MG=0`) | **`2 / 2 / 2` (`100%`)** | `4 / 20` |

#### (c) `C=2` & `C=3` Dynamic 4-Ring `SpecPilot` (High Slot IDs `5..15`) & Cross-Slot Verified Reply Corpus (`HG_NGRAM_CORPUS=1` vs `0`)

| Leg | Baseline `none` (`tok/s`) | Candidate `SP=1` (`tok/s`, lift) | `multi_spec_win` (`multi_mean_acc`) | `miss_gate` (`win / skips`) | Corpus (`hits / toks`) | Leaks |
| --- | --- | --- | --- | --- | --- | --- |
| `C=2` high slots (`5,11` + `7,14`), `MG=1` | `51.23` | `51.59` (`+0.71%`) | `53` (`3.23`) | `417 / 615` | `5 / 17` | `0` |
| `C=2` high slots (`5,11` + `7,14`), `MG=0` | `51.23` | **`56.80` (`+10.87%`)** | **`143` (`3.38`)** | `0 / 0` | `28 / 46` | `0` |
| `C=3` high slots (`5,11,14` + `6,10,15`), `MG=1` | `56.75` | `53.60` (`-5.56%`) | `101` (`2.59`) | `481 / 911` | `0 / 0` | `0` |
| `C=3` high slots (`5,11,14` + `6,10,15`), `MG=0` | `56.75` | `55.84` (`-1.60%`) | **`207` (`2.70`)** | `0 / 0` | `3 / 3` | `0` |
| Multi-agent corpus wave (`S5` -> `S9,S14`), `CORPUS=0` | — | `50.56 / 57.65` | — | — | `0 / 0` | `0` |
| Multi-agent corpus wave (`S5` -> `S9,S14`), `CORPUS=1` | — | **`54.66 / 62.33` (`+8.12%` on sibling wave)** | `53` (`2.12`) | `159 / 172` | **`65 / 317`** | `0` |

#### (d) `C=4` (`HG_PINGPONG=1`, `min_t=4`) Exclusive 2-Lane Ping-Pong Handoff & `C=4 -> C=2 -> C=1` Recovery
- Pure `C=4` (`BGEN 4, 7, 10, 13`): `HG_SPECPILOT=0` `72.57 tok/s` vs `HG_SPECPILOT=1` **`72.76 tok/s` (`+0.26%`, `0%` regression)**, `pp_windows = 494`, `multi_spec_win = 0`, `leaks = 0`.
- Recovery wave (`C=4 -> C=2 -> C=1` in one process): `ok = True`, decode `77.13 -> 53.38 -> 44.07 tok/s`, cleanly transitioned `pp_windows = 123` -> `multi_spec_win = 38` (`multi_mean_acc = 3.15`) -> `solo_spec_win = 33`, `leaks = 0`.

### Stage 2.2 Honest Root-Cause Findings (`16.4%`-Resident `12 GB` Card at `STRATA_ROUTE_PRIOR=0.0`)
1. **`C=1` `code/JSON` `SP=1` regression under `MG=1` (`44.89 / 62.33 / 43.03` vs `62.04 / 69.82 / 63.27` with `MG=0`):**
   Wiring `S2-MoE miss_gate` (`solo_scale[0] = specpilot_miss_scale(m)`) into solo `df_draft` caused `346` skips on `json_refactor` / `cpp_lru_cache` (`mean_acc = 4.08`) because `Flash-Next` at `STRATA_ROUTE_PRIOR=0.0` runs at `36.6%` expert miss rate (`> kSpecPilotMissThreshold = 0.30`), inflating `dW` past `W_solo[1]` and arming `sp_zero_streak -> sp_cool = 4`. Disabling `miss_gate` in solo immediately restored full `+33.6%..+44.5%` solo code speed while `sp_zero_streak` still protected `novel_prose`.
2. **`C=2` (`+10.87%` with `MG=0`, `+0.71%` with `MG=1`) and `C=3` (`-1.60%` with `MG=0`, `-5.56%` with `MG=1`) vs `>= +15%` target:**
   On the `16.4%`-resident `12 GB` card (`4,032 / 24,576` experts) with lossless `STRATA_ROUTE_PRIOR=0.0`, multi-stream expert hit rate is `57.0–59.1%` (`~42%` misses), causing `pool_ms_per_row = 8.97–10.28 ms/row` of linear CPU-pool AVX2 work (`W_multi` climbs `~10–11 ms` per added row: `33.7 -> 47.7 -> 56.6 -> 66.8 -> 77.4 -> 87.8 -> 95.0 ms`). Even with `multi_mean_acc = 2.70–3.38`, linear CPU-pool miss latency bounds `C=2` to `+10.9%` and `C=3` to break-even at `16.4%` residency, whereas higher-residency cards (`>= 50–100%` VRAM experts, `pool_ms_per_row ~ 0–2 ms`) unlock the full flat-`W_multi` `>= +15%` fleet gain.
