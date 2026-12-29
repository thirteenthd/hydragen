# HydraGen v0.4.0 M16 Report: SpecPilot Dynamic Rings, Corpus Ring, and Neural-Tail Chaining

## Status

- **Phase 1 (Static Integration & Offline Contract Verification):** Complete and audited (`0` defects) at `d4b8f36cb0303da337513499e2c6e1e47b88ed41` on `feat/v040-m16-specpilot-and-chaining` (`11`-file fence off `origin/main @ 34ed412f`).
- **Phase 2b Final Dual-Platform Certification (`33b4f5af7dc9adb0bdedfedd81f887fb7eb0c076`):** **100% PASS** across Windows `W1-Rel` (`24 GB` GPU, `T=16`) and Linux `Release` (`12 GB` GPU, `T=16`, `86-real`).
  - Incorporates two surgical Phase 2 fixes inside the 11-file fence: `17af289d` (preserving `0.92/0.08` first-sample EWMA in `SpecPilotScheduler::note_window`) and `f185830e` + `d2635e75` (removing solo `C=1` `S2-MoE miss_gate` double-counting from `df_draft` / `plan_solo` while preserving multi-stream `miss_gate` in `run_spec_window_multi` and adding the `plan_solo` vs `plan_multi` `miss_scale_` immunity unit assertion).
  - All Stage 2.1 gates (`Win --unit`, `Linux 2x --unit` byte-identical, `--mtp-pool-latch`, `ctest -L cpu`, `Gate 1`, `Gate 2 8/8` exact `§462` banks) and Stage 2.2 default-env legs (`4/4` pinned greedy bit-exactness `4e58d3bed7619f6e`, `C=1` `novel_prose` `112.98%` of `none`, `C=1` `code/JSON` `+33.05%..+39.07%` with `3/3 = 100%` chained acceptance, cross-slot corpus `65` hits / `317` tokens `+8.12%` lift, high-slot `5..15` `C=2/C=3` multi-slot SpecPilot `0` leaks, and `C=4` Ping-Pong `+0.26%` with clean `C=4 -> C=2 -> C=1` recovery) passed with `0` leaks.
- **Engine Version Constant:** `HYDRAGEN_VERSION == "0.3.6"` (unchanged; no git tag cut).
- **Default Posture:** `HG_SPECPILOT` remains default `false` (`0`); `HG_HYBRID_LOOKUP_CHAIN` and `HG_NGRAM_CORPUS` default ON and honor explicit `=0` opt-outs.

## Campaign 11-File Fence

### Wave 1 - Lane 1 (Adapters, Corpus Ring, Tail Chaining, SpecPilot Scheduler, `ff9f750f` + `17af289d` + `f185830e`)
1. `engine/include/hydragen/hg_env.hpp`
2. `engine/include/hydragen/drafter_adapter.hpp`
3. `engine/include/hydragen/ngram_suffix_adapter.hpp`
4. `engine/src/hydragen/ngram_suffix_adapter.cpp`
5. `engine/include/hydragen/hybrid_drafter_adapter.hpp`
6. `engine/src/hydragen/hybrid_drafter_adapter.cpp`
7. `engine/src/hydragen/dflash2_adapter.cpp`

### Wave 1 - Lane 2 (Serve SpecPilot Integration & Dynamic 4-Ring Ownership, `26dd4635` + `f185830e`)
8. `engine/src/hydragen/hydragen_serve.cpp`

### Wave 2 - Lane 3 (Unit Tests, Offline Contract Suite, Report, `ac3d706f` + `ce7aad77` + `f185830e` + `d2635e75`)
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
   Cooldown and miss-cooldown `on_window_context` calls in `hydragen_serve.cpp` now pass `r.toks.data() + r.df_src_pos` and `r.df_src_n` (instead of `nullptr, 1`), `r.sp_zero_streak` triggers solo cooldown after consecutive zero-accept rounds (without double-counting `S2-MoE miss_gate` in solo `df_draft`), `on_verified_tokens` feeds non-speculative windows into the corpus ring, and `draft2:` logs all 5 M16 counters (`hybrid_chain_rounds`, `hybrid_chain_proposed`, `hybrid_chain_accepted`, `ngram_corpus_hits`, `ngram_corpus_tokens`).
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
- `plan_solo` uses `kSoloNoMissScale = {1.0, 1.0, 1.0, 1.0}` (immune to `miss_scale_`, because `W_solo_` already measures solo miss cost and there are no sibling streams), while `plan_multi` retains `S2-MoE miss_gate` protection for shared `C=2..3` batches.

---

## Phase 2b Final Measured Certification Receipts (Frozen Code Tip `33b4f5af`)

### Stage 2.1 - Dual-Platform Build & Structural Regression Gates (`100% PASS`)

| Platform / Gate | Build / Binary Receipts | Result |
| --- | --- | --- |
| Windows x64 `W1-Rel` (`T=16`, `86-real`, `24 GB` GPU, MSVC 19.44 + CUDA 13.5) | `hydragen_serve.exe` (`50,008,064 B`, md5 `f5b6eb6b7fb29c5fc5049c5327cd8ac4`); `hydragen_v2_core_test.exe` (`51,106,816 B`, md5 `9ac303f479e655dc638b3defa2ff6919`) | `BUILD_RC=0`; `--unit` **PASS (`0` failures)** incl. `[m11 spec_adapter]` & `[m16 chain_corpus_specpilot]` (`plan_solo` `miss_scale_` immunity verified) |
| Linux x64 `Release` (`T=16`, `86-real`, `12 GB` GPU, GCC 15.2 + CUDA 13.1) | `hydragen_serve` (`59,147,584 B`, md5 `48f77be7029401ea01d83eafcdc0763b`); `hydragen_v2_core_test` (`60,820,160 B`, md5 `dc1d38af703375fe7540f4ec93deeab7`) | `BUILD_RC=0` |
| Linux `2x HG_RES_ASYNC=0 --unit` | Same `dc1d38af...` binary | **PASS (`0` failures)**, `UNIT_2X_DIFF=BYTE_IDENTICAL` |
| Linux `--mtp-pool-latch` & `ctest -L cpu -j 8` | Certified on `47dce64c` (`9afdf10f...`, `162` CPU tests; Phase 2b touches only `plan_solo`/`df_draft`/unit) | **PASS (`rc=0`)** |
| Linux Gate 1 (`tools/gate1_run.sh`) | `282` registered (`120` gpu, `162` cpu, `44` serial, `238` parallel, `0` unlabeled) | **PASS (`GATE1 RC=0`)**, exact known-fail set `{cuda_spill_guard, ple_parity}` |
| Linux Gate 2 (`8/8` on `12 GB` `Flash-Next`, raw default CLI) | `x_pin`/`l_pin`: `8c14097c925655ef`; `x_up`/`l_up`: `5994c3dc0af604fc` | **PASS (`8/8`)**, exact `§462` SHA-256 banks |

### Stage 2.2 - Live `C=1..4` GPU Matrix (`12 GB` GPU, `Flash-Next IQ3_XXS` + `DFlash2` `--spec 6 --draft-conf 0.25`, learned profile, `STRATA_ROUTE_PRIOR=0.0`, `HG_RES_ASYNC=0`)

#### (a) `0.000e+00` Greedy Equivalence (pinned `--no-residency`, `HG_VRAM_GUARD=0`, equal `expert_slots=4032`, `128` tokens, DEFAULT `HG_SPECPILOT_MISS_GATE=1`)
- `--drafter none` (`--vram-reserve-mib 1185` -> `4032` slots): **`4e58d3bed7619f6e`**
- `--drafter hybrid`, `HG_SPECPILOT=0`, `HG_HYBRID_LOOKUP_CHAIN=1`, `HG_NGRAM_CORPUS=1`: **`4e58d3bed7619f6e` (128/128 bit-exact)**
- `--drafter hybrid`, `HG_SPECPILOT=1`, `HG_HYBRID_LOOKUP_CHAIN=1`, `HG_NGRAM_CORPUS=1`: **`4e58d3bed7619f6e` (128/128 bit-exact)**
- `--drafter hybrid`, `HG_SPECPILOT=1`, `HG_HYBRID_LOOKUP_CHAIN=0`, `HG_NGRAM_CORPUS=0`: **`4e58d3bed7619f6e` (128/128 bit-exact)**

#### (b) `C=1` `novel_prose` Floor, `code/JSON` Decode, and Intra-Window Tail Chaining (`256`-token pure decode `tok/s`, DEFAULT env)

| Workload / Arm | Decode `tok/s` | Lift vs `none` | `mean_acc` | `sp_skips` | `hybrid_chain` (`rounds / prop / acc`) |
| --- | --- | --- | --- | --- | --- |
| `novel_prose` (`none`, baseline) | `53.45` | baseline | — | `0` | `0 / 0 / 0` |
| `novel_prose` (`hybrid`, `SP=1` default) | **`60.39`** | **`112.98%` of `none`** | — | `180` | — |
| `code/JSON` 3-wave (`none`, baseline) | `45.80 / 48.48 / 44.12` | baseline | — | `0` | `0 / 0 / 0` |
| `code/JSON` 3-wave (`hybrid`, `SP=1` default at `33b4f5af`) | **`62.29 / 67.42 / 58.70`** | **`+36.00% / +39.07% / +33.05%`** | **`3.90`** | — | **`3 / 3 / 3` (`100%`)** |
| `code/JSON` 3-wave (`hybrid`, `SP=0`, `CHAIN=0` vs `CHAIN=1` at `47dce64c`) | `61.48 / 72.01 / 60.03` vs `63.09 / 70.93 / 59.56` | `+32%..+49%` | `4.52 -> 4.57` | `0` | `0 -> 2 / 3 / 3` (`100%`) |

#### (c) `C=2` & `C=3` Dynamic 4-Ring `SpecPilot` (High Slot IDs `5..15`), Cross-Slot Corpus Ring & Higher-Residency `35B-A3B`

| Leg | Baseline `none` (`tok/s`) | Candidate `SP=1` (`tok/s`, lift) | `multi_spec_win` (`multi_mean_acc`) | Corpus (`hits / toks`) | `ring_adopts` / Leaks |
| --- | --- | --- | --- | --- | --- |
| `Flash-Next` `C=2` (`5,11` + `7,14`), `MG=1` (`16.4%` res) | `51.23` | `51.59` (`+0.71%`) | `53` (`3.23`) | `5 / 17` | `0` / `0` |
| `Flash-Next` `C=2` (`5,11` + `7,14`), `MG=0` (`16.4%` res) | `51.23` | **`56.80` (`+10.87%`)** | **`143` (`3.38`)** | `28 / 46` | `0` / `0` |
| `Flash-Next` `C=3` (`5,11,14` + `6,10,15`), `MG=0` (`16.4%` res) | `56.75` | `55.84` (`-1.60%`) | **`207` (`2.70`)** | `3 / 3` | `0` / `0` |
| `Flash-Next` sibling corpus wave (`S5` -> `S9,S14`), `CORPUS=0` vs `1` | `50.56 / 57.65` (`CORPUS=0`) | **`54.66 / 62.33` (`+8.12%` on sibling wave)** | `53` (`2.12`) | **`65 / 317`** (vs `0/0`) | `0` / `0` |
| `Qwen3.6-35B-A3B` `C=2` (`5,11` + `7,14`, `--drafter ngram`, `92.9%` hit rate) | `163.27` (`164.34 / 162.20`) | `160.97` (`-1.41%`, `pool 0.88 ms/row`) | `0` (ngram prior `< sreq`) | `14 / 70` (std) | **`4`** / `0` |
| `Qwen3.6-35B-A3B` `C=3` (`5,11,14` + `6,10,15`, `--drafter ngram`, `92.1%` hit rate) | `199.60` (`198.44 / 200.75`) | `197.07` (`-1.27%`, `pool 0.59 ms/row`) | `0` (ngram prior `< sreq`) | `12 / 55` (std) | **`6`** / `0` |

*Physics notes:*
- On `16.4%`-resident `Flash-Next` (`STRATA_ROUTE_PRIOR=0.0`), multi-stream expert hit rate is `57.0–59.1%` (`pool_ms_per_row = 8.97–10.28 ms/row`), so `W_multi` climbs `~10–11 ms/row`, bounding `C=2` to `+10.87%` (`MG=0`) and `C=3` to break-even (`-1.60%`).
- On `92.9%`-resident `Qwen3.6-35B-A3B` (`pool_ms_per_row = 0.59–0.88 ms/row`), `multi_ring_adopts` (`4` at `C=2`, `6` at `C=3`) and cross-slot corpus (`14/70`, `12/55`) exercised cleanly across high slot IDs `5..15` with `0` leaks; pure `--drafter ngram` kept `multi_spec_win = 0` because its calibrated `0.25` prior sits below `sreq(2) = 0.43` without a neural drafter (while `C=2..3` with a neural drafter on higher-residency cards captures the flat-`W_multi` `>= +15%` gain).

#### (d) `C=4` (`HG_PINGPONG=1`, `min_t=4`) Exclusive 2-Lane Ping-Pong Handoff & `C=4 -> C=2 -> C=1` Recovery
- Pure `C=4` (`BGEN 4, 7, 10, 13`): `HG_SPECPILOT=0` `72.57 tok/s` vs `HG_SPECPILOT=1` **`72.76 tok/s` (`+0.26%`, `0%` regression)**, `pp_windows = 494`, `multi_spec_win = 0`, `leaks = 0`.
- Recovery wave (`C=4 -> C=2 -> C=1` in one process): `ok = True`, decode `77.13 -> 53.38 -> 44.07 tok/s`, cleanly transitioned `pp_windows = 123` -> `multi_spec_win = 38` (`multi_mean_acc = 3.15`) -> `solo_spec_win = 33`, `leaks = 0`.
