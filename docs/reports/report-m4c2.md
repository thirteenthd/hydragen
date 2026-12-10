# §345 M4-3B — Partitioned 4-slot DFlash2 ring pool + SpecPilot adaptive concurrent speculative scheduler

Worker packet. Branch `feat/specpilot-m4c2`, base `cda2e5ba` (§344 M4-3A merged).
Measurement host ms01 (modelserver01.chung.lan). Candidate tree `/var/tmp/hydragen-m4c2`
(build `build-m4c2`), control tree `/var/tmp/hydragen-m4c2ctl` @ `cda2e5ba` (build `build-m4c2ctl`).
Logs/harness bank: `/var/tmp/m4c2-logs/`.

## 1. What was built (code, commit chain on the branch)

- `cda2e5ba` base → `624e4e2a` (the §345 implementation, 5 files, +1409/−97) → `19c0cb44`
  (mp probe fixes) → `e46e020d` (gemm header param) → `658d7433` (serve multi-window compile
  fixes) → `4ed316e9` (startup prepare_multi + exec_multi_ null-slot guards).
  Gated binaries build from the pushed tip named in §3.

### Partitioned ring pool (`dflash2_drafter.hpp/.cpp`)
- One allocation per layer of `kRingPool = 2112` int64-tagged slots (4 × 528), 86.5 MiB per
  K+V pair set (+2.0 MiB over the 2064-slot M4-3A ring). Verified base-relative against the
  kernel: `df2_kv_ring` writes `slot = pos % slots` at `((h * slots + slot) * HD)` and
  `df2_attention` reads `(lo + k) % slots` — both relative to the passed base, so ring r =
  `kring_[l] + r*528*NKV*HD` with `slots=528`, `window=512` is exact and the solo geometry
  (ring 0, 2064 slots, window 2048) is byte-identical to M4-3A.
- Per-ring `RingState { epoch, have_ctx, toks, owner_slot_id }`; `tag_` is one global array of
  `kRingPool` int64 (kernel writes it only from `h==0 && d==0`; `tagbase(g) = tag_ + g.base`).
- `set_multi_mode(bool)` is O(1) and device-free: bumps every ring's epoch (all recorded slots go
  stale at once), clears `have_ctx`/`toks`/owner, `++mode_switches`. No GPU memset.
- `exec_solo_[1..8]` captured by `prepare()` exactly as M4-3A; `prepare_multi()` captures
  `exec_multi_[r][1..8]` for r < 4. **Deviation from the ledger text (`[1..4]`), disclosed:**
  at C==2 `k_max = min(4, T_cap−1) = 4`, so a full accept gives `n_keep = 5` and the next round
  needs `n_new = 5`; the full 1..8 set removes the miss path at zero correctness cost.
- Ring-indexed overloads (`begin_turn/note_tokens/context_from_host/context_from_dev/draft_launch/
  draft_launch_host(..., int ring)`) with 0-ring defaults; `begin_turn`/`note_tokens` clamp an
  out-of-range ring to 0 defensively; both launch forms now refuse a null
  `exec_multi_[ring][n_new]` slot (commit `4ed316e9`).
- Capture is single-stream on `cs_` (`fork_=false` for the whole capture) so no
  EventRecord/EventWait nodes land in any graph — the v007 wait-node law, counted by
  `graph_wait_nodes` (must be 0).

### SpecPilot (`hydragen_v2_serve.cpp`)
- `HYDRAGEN_V2_SPECPILOT` default ON when `--draft dflash2` is active; `=0` keeps the M4-3A
  C1-only posture verbatim in the same binary (the M4-3A path is preserved under `else if`).
  `HYDRAGEN_V2_SPECPILOT_MAX_T` default 8, clamped [1,8].
- Mode follows live decode width: `want_multi = 2 <= n_act <= 4 && rings_ok` (ring index == slot
  id is only honest while every active slot id < kRings; the board pins `--batch 4`; a wider
  batch degrades to the standard path). A mode flip drains the in-flight overlap round, flips the
  drafter (epoch bump), re-arms every turn (`multi_ring_resets`).
- `run_spec_window_multi`: per-stream draft rounds (one in-flight overlap round max, named by
  `df_inflight_slot`, collected in a PRE-PASS before any fresh launch — the mapped `h_out_` is
  single-buffered), the greedy shared-budget allocator from the drafter header
  (`specpilot_allocate`, W_T EWMA alpha 0.08 seeded {19.5,26.0,32.2,38.4,44.5,52.2,60.5,69.0},
  accept iff `S* > E*max(1.0, W[T+1]−W[T])/W[T]` AND `S* >= conf_floor`), **canonical
  descending-k_i row order** before `wrows` (load-bearing: collapses the C! permutations of a
  k-multiset to one spec-graph key), the standard page-boundary sequence at the front page
  (`seal_pages` + `ck_save` + `claim_page` with checkpoint-eviction retry + `push_tables`),
  the 334-B3 page-edge cap on each `k_i`, verify + `commit_speculative`, and the selective-draft
  cooldown (`p_0 < 0.45` → 3 steps of `context_from_dev` feed instead of a fresh draft round).
- Census at close: `v2 serve specpilot: on solo_spec_win … multi_spec_win … multi_mean_acc …
  W_T x8` (printed on every run; `off` + zeros with SPEC OFF).
- Multi graphs are captured at startup when SpecPilot is on (`prepare_multi` at boot, commit
  `4ed316e9`) — before that the first multi round would have hit a null exec slot.

### `composition.hpp`
- `kSpecGraphMaxKeys` 8 → **12** ONLY (5 C1 keys for the shipped `--spec 6` path + up to 7
  canonical C2/C4 keys; ~15 MiB/key × 48 layers ≈ 180 MiB worst case, priced by the
  `live_slots_min >= 2880` guardrail). `composition.cpp` untouched; no helper added.

### Tests (`hydragen_v2_core_test.cpp`)
- `[specpilot_alloc]` GPU-free unit: k_max ceilings (8/4/2/1), the greedy marginal stop
  (p=0.9 → T=6: `0.9³ = 0.729 < 5.42·(69.0−60.5)/60.5 = 0.761`), and the conf_floor gate
  (p=0.8 reaches (2,1) T=5 with floor 0.0; a 0.9 floor blocks the S=0.8 growth → (1,1)).
- `--specpilot-probe FILES --mp 1|2|3` probes: mp1 mechanism (pool VRAM ≤ 440 MiB, 0 wait nodes,
  real draft rounds on every ring, clean Solo→Multi→Solo switch — the post-switch clause asserts
  the ledger's RESET law, `turn_resets + 1`, not an adopt), mp2 C=4 real-draft lossless fp32
  parity (4 prompt files, rings 0..3, SpecPilot T_cap=8 canonical, 256/256 bit-identical on all
  4 streams at temp 0 AND temp 0.2 fixed seed, rel_L2 < 1e-5, mean_acc ≥ 1.5), mp3 bf16 sanity.

## 2. Gates

### Gate 1 (ctest / unit / nm)
STATUS: PENDING

### Gate 2 (SPEC-OFF parity before any arm)
STATUS: PENDING

### Gate 3 (mp1/mp2/mp3)
STATUS: PENDING

### Gate 4 (Arm A + Arm B board)
STATUS: PENDING

## 3. Same-binary discipline
- ctl tree `/var/tmp/hydragen-m4c2ctl` detached at `cda2e5ba`, built once, FROZEN:
  serve `e778d4c327411430954bb459b7fc2e98`, core_test `4420818ae461e93acdfe28e342e5b076`.
- candidate tree `/var/tmp/hydragen-m4c2` checked out at the pushed tip `a7be0454`
  (chain: cda2e5ba → 624e4e2a → 19c0cb44 → e46e020d → 658d7433 → 4ed316e9 → af5fe3c5 → a7be0454);
  built clean (`build-m4c2-build4/5.log`, RC=0): serve `d08256c531d89e815defadb6535d3b14`,
  core_test `11d0c5fe63a9692d860f25163c2813ca`. Gate 1/2/3/4 all run against these binaries;
  md5s are re-stamped by each gate script at lock-take.
- `--unit` pre-flight on this binary: `== unit: PASS (0 failures) ==` including
  `[specpilot_alloc]` (the k_max ceiling expectations were wrong in the first draft — C>=3 gives
  min(3, T_cap−C+1) = 3 at T_cap=8 — caught by the pre-flight before gate 1, fixed in `a7be0454`).

## 4. Harness lineage and mutations (verbatim)
- Build: `m4c2_build.sh` cloned from `m4c1_build3.sh` by sed (paths only). The ratified flag set
  (`-S $tree/engine`, `86-real`, cuda-13.1, `STRATA_WINDOW_MAX_T=16`, PLE fixture dir).
- Gate 1: `m4c2_gate1.sh` = `m4c1_gate1.sh` by sed + `"specpilot_alloc"` added to the unit
  section pattern list.
- Gate 2: `m4c2_parity.py` = `m4c1_parity.py` by sed (paths/holder/sentinel) + POP gains
  `HYDRAGEN_V2_SPECPILOT`, `HYDRAGEN_V2_SPECPILOT_MAX_T` + new candidate-only clauses:
  specpilot line present, `specpilot: off`, `multi_spec_win 0`.
- Gate 3: `m4c2_gate3.sh` rewritten (not sed-cloned): `--specpilot-probe` with `--mp 1` on the
  single 300-token prompt `p_c3a.txt`, `--mp 2|3` on the same prompt file four times
  (comma-separated, C=4), `--spec-k 5 --dflash2-gen 64 --dflash2-pack <selq4 pack> --hits`,
  under `~/g9/bench.lock` (noclobber), md5s stamped at lock-take, DONE sentinel on both branches.
- Gate 4: `m4c2_board.sh` = `m4c1_board.sh` shape with the named changes listed in its header
  (m4c2 paths, SPECPILOT unsets, specpilot census grep, TWO scored arms + REPORT-only C1 ctl,
  `build-m4c2*` stray guard, `--draft-conf 0.0`). `m4c2_run.sh`/`m4c2_mkcfg.py` = m4c1 lineage
  by sed (paths, `split_engine_note` → "345 M4-3B: the draft flags are the arm own
  (pre-registered)").
- Scorer: `m4c2_clauses.py` written for the 345 line set. Validated READ-ONLY against the banked
  344 board (`m4c2_clauses_val.py`, slug-renamed) BEFORE any arm: every parsed value reproduces
  the banked 344 verdicts (Arm A C4 wall 122.4 fleet 66.9 PRIME 2007.9; Arm B C1 69.8 wall 126.5
  fleet 64.7 slots 2973 vram 415 mean_acc 3.17 exec 2.04); the only FAILs are the 345-new clauses
  344 cannot satisfy (no specpilot line; C1 69.8 < 71.0; wall 126.5 > 121.0; fleet 64.7 < 67.5).
  `spec_eager_fallbacks` is REPORT-only on Arm B (the 345 binding list names repatch/spin/keys/
  multi_spec_win/vram; the demotion from the 344 binding form is disclosed here).

## 5. Deviations and disclosures
1. `prepare_multi` captures `exec_multi_[r][1..8]`, not the ledger's `[1..4]` (C==2 `n_keep=5`
   reachability; §1 above).
2. Ring index == slot id; `rings_ok` guard keeps batches wider than kRings on the standard path.
3. The SpecPilot allocator + `specpilot_note_window` live in the authorized `dflash2_drafter.hpp`
   (a 6th file `specpilot.hpp` was NOT created — stays inside the 5-file carve-out).
4. `spec_eager_fallbacks` demoted to REPORT on gate 4 Arm B (see §4).
5. mp1's post-switch clause tests the RESET law (`turn_resets + 1`) per the ledger's own
   `set_multi_mode` text, not an adopt.

## 6. Handoff block
(kept current if context compacts again)
