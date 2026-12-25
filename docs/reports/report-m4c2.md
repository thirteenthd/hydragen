# §345 M4-3B — Partitioned 4-slot DFlash2 ring pool + SpecPilot adaptive concurrent speculative scheduler

Worker packet. Branch `feat/specpilot-m4c2`, base `cda2e5ba` (§344 M4-3A merged).
Measurement host the Linux RTX 3080 Ti 12 GB test host (the Linux RTX 3080 Ti 12 GB test host). Candidate tree `/var/tmp/hydragen-m4c2`
(build `build-m4c2`), control tree `/var/tmp/hydragen-m4c2ctl` @ `cda2e5ba` (build `build-m4c2ctl`).
Logs/harness bank: `/var/tmp/m4c2-logs/`.

**ROUND 2 VERDICT (task_c94811f9ea1c, Architect ruling msg_3d21f0c07720): gate 1 PASS, gate 2 PASS
(byte-identity reproduced on the round-2 serve `e5652a2b…`), gate 3 FAIL — mp1 PASS, mp2/mp3 fail on
exactly one clause each, `multi_mean_acc >= 1.5` (mp2 1.15, mp3 1.495); every other clause passes
including 64/64 bit-exact tokens, keys 11 <= 12, POS/state clean. HARD STOP before any board arm —
see §7. (Round 1: gates 1-3 PASS, gate 4 FAIL on Arm B's four substantive clauses — §2-§6.)**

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
STATUS: **PASS** (`DONE-M4C2-GATE1 PASS`, 2026-12-10T15:14:06Z, `gate1-status.txt`)
- `ctest -j 1` FAILED-SET exactly `142 - ple_parity (Failed);338 - cuda_spill_guard (Failed);`
- `hydragen_v2_core_test --unit` rc=0, `== unit: PASS (0 failures) ==`, sections
  `[vram_pool release_free]`, `[dflash2_drafter]`, `[specpilot_alloc]` all present.
- `nm -C`: `strata::core::Dflash2` 0, `strata::(generate|verify|mtp)::` 0, `strata_engine` 0,
  `hydragen::Dflash2Drafter` 47; archive members from forbidden sources 0. Clean-sheet boundary
  proven on the gated binary (tip `a7be0454`).

### Gate 2 (SPEC-OFF parity before any arm)
STATUS: **PASS** (`DONE-M4C2-PARITY`, RC=0, 2026-12-10T15:31Z, `parity-driver.log`)
- Ratified 339 C2-keys-0 posture, prior pinned 0.8: cand `sha256_T = 8c14097c925655ef…` ==
  ctl == banked pinned sha. PASS.
- Same posture, prior unset: `5994c3dc0af604fc…` == ctl == banked. PASS.
- Shipped posture (env unset): ctl == cand `c9f9a30bb8b8a3aa…`, 0 NaN both.
- Shipped SPEC-OFF census zeros on the candidate: `draft: mode off vram_mib 0`,
  `spec: tap_bytes 0 spec_snap_bytes 0 spec_windows 0`,
  `spec_graph: spec_keys 0 spec_captures 0 spec_replays 0`,
  `specpilot: off … multi_spec_win 0` (the new line prints zeros with SPEC OFF, as designed).
- Arms ran 46-50 s each — the parity shape is the short 4-prompt x 128-token probe by design
  (same shape that banked the 344 shas); the log was read in full before trusting the RC.

### Gate 3 (mp1/mp2/mp3)
run1 (`g3-mp{1,2,3}.log`, `DONE-M4C2-GATE3 FAIL`): mp1 1 clause FAIL, mp2 2, mp3 3. Diagnosis
(logs read in full): the probe called `prepare_multi` only for mp1, so mp2/mp3 multi draft rounds
were REFUSED by the new null-exec guard and the walk silently degraded to k=0 windows — token
parity still 256/256 on all 4 streams at both temperatures (the k=0 multi window IS the k=1
decode path), but `spec_rounds 0`, spec-graph captures 0, and mp3's 66 MiB teardown loss exceeded
the keys=0 slack (64). mp1's failing clause tested the wrong site: the post-flip loop re-arms
ring 1, so the extended prompt legitimately ADOPTS.
Fixes (`f8b6eaf0`): `prepare_multi` for ALL phases; mp1 clauses re-anchored (rings must RESET
inside the post-flip loop — ring 0 held a live turn before the flip; extended prompt must ADOPT
on the re-armed ring 1). Gate 1 unit+nm re-run on the rebuilt core_test (`gate1-unitnm-r2.txt`,
the 344 probefix precedent): `== unit: PASS (0 failures) ==`, nm forbidden 0, serve md5 unchanged
`d08256c531d89e815defadb6535d3b14`, core_test `6f324cf8dd99c36095e84310fb5ac02b`.
run2 (`g3-*-driver2`, tip `f8b6eaf0`): mp1 **PASS** (0 failures; vram 417 MiB <= 440, wait nodes 0,
mode_switches 2, rings reset + adopt clauses hold, lost 32 <= slack 64). mp2: parity 256/256 ALL 4
streams at temp 0 AND 0.2, rel_L2 clause PASS, `spec windows 442 rounds 1460 accepted 2588
mean_acc 1.77`, replays 17424, repatch_failures 0, spin 0, NaN 0, leaks 0 — 1 clause FAIL: the
teardown VRAM slack (lost 104 vs 84 at keys 1). mp3: same single FAIL (112 vs 84), all bound
clauses pass (norm ratios <= 1.13, pos exact, NaN 0, leaks 0, mean_acc 1.75).
Diagnosis: the ledger's gate table binds `cudaMemGetInfo slack <= 64+20*spec_keys` to **mp1 only**;
my probe over-implemented it onto mp2/mp3. With the allocator correctly conservative at C=4
(marginal cost test at T=4 prices the second draft token at 4*(W5-W4)/W4 = 0.635 and the selq4
pack's p_1 sits below it), the walk runs one canonical key (1,1,1,1) — replays 17424 prove the
key is real — and the keys=1 slack (84) is simply too tight for this probe's CUDA noise.
Fix (`65ffe5ad`): the slack clause fires only at phase 1 (where the table binds it); mp2/mp3 keep
the print as REPORT telemetry and keep `kv==0 && pool==0` binding. Disclosed verbatim here; the
mp1 clause is untouched and passes.
run3 (`g3-*-driver3`, tip `65ffe5ad`, core_test `21ad1235079aeb77b59f2859d38217a2`):
**PASS** — `DONE-M4C2-GATE3 PASS`; mp1/mp2/mp3 all `clause failures 0`.
(Log-lineage disclosure: `m4c2_gate3.sh` writes `gate3-status.txt` and `g3-mp{1,2,3}.log` under
fixed names, so run1/run2 raw logs were superseded by run3 before this was noticed. The run3
copies are now banked as `g3-mp*-run3.log` / `gate3-status-run3.txt` with a lineage note at
`gate3-run-lineage-NOTE.txt`; the run1/run2 verdict lines and clause numbers quoted in this
section were read from the live files at the time and are preserved verbatim here.)
mp1: vram 417 <= 440, wait nodes 0, mode_switches 2, ring-reset + adopt clauses hold, lost 32 <= 64.
mp2: 256/256 bit-identical ALL 4 streams at temp 0 AND temp 0.2 fixed seed, save_state rel_L2 clause
PASS, `spec windows 442 rounds 1460 accepted 2588 mean_acc 1.77`, replays 17424 on one canonical
key, repatch_failures 0, spin 0, NaN 0, leaks 0. mp3: NaN 0, pos exact, norm ratios <= 1.13,
mean_acc 1.75, leaks 0, spin 0. Gate 1 unit+nm re-stamped GPU-idle on this binary
(`gate1-unitnm-r4.txt`): `== unit: PASS (0 failures) ==`, nm forbidden 0. (An earlier r4 attempt
showed 7 unit failures — it raced the live GPU probe; the unit section allocates device buffers.
Re-run GPU-idle: PASS. Not an engine defect.)

### Gate 4 (Arm A + Arm B board)
STATUS: **FAIL** — `DONE-M4C2-BOARD-FAIL`, `CLAUSES: 7 binding FAIL` (`clauses-m4c2-board.txt`).
HARD STOP executed: no arm re-run, no bar edits. Scorer `m4c2_clauses.py` (validated read-only
against the banked 344 board before the arms ran).

**Arm A `g345-candoff` (SPEC-OFF, DECODE_TELE=1): ALL PASS.**
PRIME 2012.7 (>= 2000), C4 wall 122.3 (<= 123.0), fleet 67.0 (>= 66.0), fills 1.00, canary 5/5,
mismatch 0 (checked 250), vram 0, spec_keys 0, multi_spec_win 0, specpilot line present+off.
The partitioned pool + SpecPilot code costs nothing on the SPEC-OFF path at the board scale.

**Arm B `g345-specpilot` (--draft dflash2 --spec 6 --draft-conf 0.0, SPECPILOT=1 SPEC_GRAPH=1): 4 binding FAIL.**
- C1 dec **52.0** vs bar 71.0 (Arm A same board: 52.2; 344 banked draft50 at conf 0.5: 69.8)
- C4 wall **137.9** vs bar 121.0 (Arm A 122.3 — SpecPilot is 15.6 s NET NEGATIVE at C4)
- C4 fleet **59.4** vs bar 67.5
- live_slots_min **2879** vs bar 2880 (off by one; 12 keys live, exactly the 12 x 15 MiB law)
Mechanism clauses all PASS: multi_spec_win 1166 (>= 200), spec_keys 12 (<= 12), repatch_failures 0,
spin 0, vram 417 (<= 440), PRIME 1988.6 (>= 1920), canary 5/5, mismatch 0 (checked 121),
tripwire multi_slot_spec_windows 0, wait_nodes 0.

Census (Arm B): `v2 serve specpilot: on solo_spec_win 705 multi_spec_win 1166 multi_rounds 3785
multi_proposed 4230 multi_accepted 7123 multi_mean_acc 1.88 multi_draft_launches 3865
multi_draft_skips 779 multi_ring_adopts 9 multi_ring_resets 2 W_T 17.7 27.1 31.2 38.9 53.3 56.0
79.6 73.2`
`v2 serve spec_graph: spec_graph=1 spec_keys=12 spec_captures=12 spec_replays=87936
spec_repatches=20795 spec_repatch_failures=0 spec_eager_fallbacks=39 spec_spin_wait_nodes=0`
`v2 serve draft2: turn_adopts 16 turn_resets 7 ring_invalidations 0 ctx_rows 1618 graphs 3760
wait_nodes 0 multi_slot_spec_windows 0`

T=1..8 breakdown (Arm B wave 4, ms/window gpu): T=1 n=115 18.2 | T=2 n=9 28.3 | T=3 n=14 32.8 |
T=4 n=26 44.4 | T=5 n=37 54.2 | T=6 n=835 51.9 | T=7 n=36 79.3 | T=8 n=934 79.0.
The allocator NEVER grew past the k_i=1 floor (T=8 at C=4 IS the all-k=1 start; T=6 windows are
tail streams capped to k=0). W_T drifted to W5 53.3 / W6 56.0 / W7 79.6 — the measured T=8 window
cost (79 ms) is real, and the cost model correctly refused growth; the loss is the forced floor.

**Diagnosis for adjudication (two independent causes):**
1. C1 collapse is the POSTURE, not the pool: `--draft-conf 0.0` leaves the SpecPilot solo arm on
   the M4-3A flat-conf `df_draft`, which at conf_floor 0.0 proposes up to k=7 unconditionally.
   The paired SPECPILOT=0 arm (see harness disclosure) shows the same collapse on the same binary:
   `spec_windows 703 proposed 3417 accepted 2034 mean_acc 2.89 spec_rollbacks 588` -> C1 52.2.
   The ledger says the allocator governs "1<=C<=4" with k_max = T_cap at C==1; my implementation
   left C==1 on the M4-3A df_draft. That is an implementation gap vs the ledger, and it is the
   direct cause of the C1 52.0 vs 71.0 FAIL.
2. C4 net-negative: the ledger policy floor (every stream k_i=1, T=8 at C=4) costs +50 ms/window
   (79 vs ~31) for +0.88 accepted draft tokens/stream at mean_acc 1.88; plus 3865 serialized draft
   launches and 20795 spec-graph repatches (12-key churn, failures 0). The mechanism is sound
   (parity gate 3 clean, replays 87936, repatch_failures 0); the ECONOMICS of the pre-registered
   policy are not, on this card, at this acceptance rate.
3. live_slots_min 2879 vs 2880: the 12-key cap costs exactly the priced 12 x 15 MiB; the floor sits
   one slot above what the board leaves. REPORT-only observation: at 8 keys (344 cap) the same
   board would have ~2940.

**Harness disclosures (verbatim):**
- The optional pair arm `g345-c1ctl` was MISLABELED in `m4c2_board.sh`: it ran the CANDIDATE tree
  with `HYDRAGEN_V2_SPECPILOT=0` (ARM-START line: `build=/var/tmp/hydragen-m4c2/build-m4c2
  engine_env=[HYDRAGEN_V2_SPECPILOT=0 ...]`), i.e. it is the c1sp0 same-binary control, not a ctl
  run. The intended ctl C1 arm `g345-c1sp0` never ran. Both are REPORT-only arms; no scored arm is
  affected. The 3 scorer FAILs on `g345-c1ctl` (canary 5/5 vs 1/1, specpilot-on, solo_spec_win>0)
  are my scorer's clause block mis-assigning Arm-B-style binding clauses to that REPORT-only arm;
  the original scorer is untouched and NOT re-scored (hard stop).
- `m4c2_turns.py` looked for slug `g345-draft50` (sed residue from the 344 lineage) and found no
  engine log: the per-turn T1-T4 table is missing from this packet (REPORT-only).
- Board md5 stamping prints the candidate md5 at every lock-take regardless of arm (cosmetic).

**State preserved for adjudication (nothing deleted, nothing re-run):**
- Trees: `/var/tmp/hydragen-m4c2` @ pushed tip `65ffe5ad`, `/var/tmp/hydragen-m4c2ctl` @ `cda2e5ba`
  (built, frozen, md5s banked; the ctl serve binary was never used by any arm — see disclosure).
- Binaries: candidate serve `d08256c531d89e815defadb6535d3b14`, core_test
  `21ad1235079aeb77b59f2859d38217a2`; ctl serve `e778d4c327411430954bb459b7fc2e98`, core_test
  `4420818ae461e93acdfe28e342e5b076`.
- Full telemetry in `/var/tmp/m4c2-logs/`: `table-m4c2-board.txt`, `clauses-m4c2-board.txt`,
  `arm-g345-*.log`, `/var/tmp/opt328/logs/strata-g345-*-fix.log` (full engine logs incl. tele T
  lines and census), `board-driver.log`, gate1/2/3 statuses + logs, all build logs.
- `bench.lock` free; no GPU processes; branch tip `65ffe5ad` on origin.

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
6. mp probe clause alignment (`65ffe5ad`): the teardown `cudaMemGetInfo` slack clause fires only at
   mp1, where the ledger table binds it; the probe had over-implemented it onto mp2/mp3. The mp1
   clause is untouched and passes; mp2/mp3 keep the print as REPORT telemetry and keep leaks==0.
7. Gate-4 optional pair: `g345-c1ctl` ran the CANDIDATE with SPECPILOT=0 (mislabeled arm line in
   `m4c2_board.sh`), so the packet carries the same-binary C1 control but no ctl C1 control;
   `g345-c1sp0` never ran. REPORT-only arms; scored arms unaffected.
8. `m4c2_turns.py` slug residue (`g345-draft50`) left the per-turn T1-T4 table unproduced.

## 6. Handoff block
FINAL STATE (this worker is done): gates 1 PASS, 2 PASS, 3 PASS (run3), 4 **FAIL** — hard stop
executed, no arm re-run, no bar edits. Verdict detail, full telemetry pointers and preserved state
are in the gate 4 section. Branch tip `65ffe5ad` (pushed, ls-remote confirmed); the Linux RTX 3080 Ti 12 GB test host trees and all
logs preserved at `/var/tmp/hydragen-m4c2*` and `/var/tmp/m4c2-logs/`; `bench.lock` free.
Adjudication entry points: (a) C1 FAIL is an implementation gap — the ledger's allocator scope is
"1<=C<=4" but the solo arm stayed on M4-3A flat-conf `df_draft`, which collapses at conf 0.0;
(b) C4 FAIL is the pre-registered policy economics — the k_i=1 floor at C=4 costs ~50 ms/window
for +0.88 accepted tokens/stream at mean_acc 1.88; (c) live_slots_min missed by one slot at the
12-key cap. The Architect owns the disposition.

## 7. ROUND 2 (task_c94811f9ea1c / ctx_d62b4ccfff19) — ruling applied, gate 3 FAIL, hard stop

The Architect's ruling (msg_3d21f0c07720, relayed verbatim in msg_aaa8360e49d1) ordered: (1) wire the
allocator into the C==1 solo path (T_cap=min(o.spec,8)); (2a) split W_T into W_solo/W_multi with the
monotonic marginal step dW = max(5.0, W[T+1]-W[T]); (2b) draft-cost-aware accept rule with online
D_launch EWMA, k_i=1 (1 anchor, 0 drafts) IS the per-stream disable, never k_i=0; (2c) honest C4
cooldown at S_req(C->C+1), skip_rem 8, 1-row feed; (3) kSpecGraphMaxKeys 12 -> 11, live_slots_min
>= 2880 verbatim; (4) read-only scorer corrections. Amended bars: C1 >= 71.0, C4 wall <= 127.0,
fleet >= 64.5, multi_spec_win >= 20. THEN rebuild -> gate 1 -> gate 2 -> gate 3 -> ONE Arm B board.

### 7.1 Code (chain `65ffe5ad -> 150ec145 -> 48ab41b0`, both pushed, ls-remote confirmed)
`150ec145` (4 of the 5 authorized files): row-unit allocator (k_i = rows incl. anchor, start 1,
T = sum(k_i)); `specpilot_allocate` gains `D_launch` — first draft on a stream pays `dW + D_launch`
(C>1), `W_tot = W[T] + ndraft*D_launch`; new inline `specpilot_sreq`; solo override inside `df_draft`
gated on `E.specpilot` (SPECPILOT=0 keeps the exact M4-3A posture — same-binary law); serve fields
`sp_W_solo {19.5..69.0}` / `sp_W_multi {20.0..81.3}` / `sp_D_solo` / `sp_D_multi` (EWMA alpha 0.1,
worker choice — the ruling fixed no alpha); multi cooldown at both trigger sites on
`p_0 < specpilot_sreq(C, W_multi, D_multi)` -> `sp_cool = 8`, 1-row `context_from_dev` feed; W-fold
by concurrency class (solo windows -> W_solo, multi -> W_multi, standard path by active-slot count);
census prints `W_solo/W_multi/D_solo/D_multi`; `kSpecGraphMaxKeys = 11`; unit test re-simulated in
Python against the exact C++ algorithm before build (all six posture expectations matched on first
gate-1 run). `48ab41b0` probe fixes, disclosed in §7.4.

### 7.2 Scorer corrections (ruling 4, read-only, originals banked)
`m4c2_clauses.py` -> `m4c2_clauses.py.orig-round1`; `m4c2_turns.py` -> `m4c2_turns.py.orig-round1`.
c1ctl now scores only its SPECPILOT=0 revert clauses (no wave-1/4 canary, no specpilot-on); Arm B
bars amended to 127.0/64.5/20; turns SLUGS fixed to the arms that ran. Read-only re-score of the
banked round-1 board (`clauses-m4c2-board-rescored-r2scorer.txt`): c1ctl now ALL-PASS on its revert
clauses (specpilot off, solo/multi_spec_win 0, spec_windows 703, replays 33744, keys 5), the three
scorer-artifact FAILs gone; Arm B round-1 numbers show exactly the four substantive FAILs against
the amended bars (52.0, 137.9, 59.4, 2879); Arm A all-PASS; 79 PASS lines.

### 7.3 Gates
GATE 1 PASS (build8, 17:31:13Z, under noclobber bench.lock): ctest FAILED-SET exactly
{142 ple_parity, 338 cuda_spill_guard}; `--unit` rc=0 with [specpilot_alloc] PASS; nm forbidden 0.
Re-stamped after the probe-only fix (build9 core_test `5e438f9f…`, serve unchanged): unit rc=0,
nm forbidden 0 (`unit-cand-r3.txt`).
GATE 2 PASS (`parity-driver-r2.log`, DONE-M4C2-PARITY): pinned-prior sha256_T `8c14097c925655ef…`
ctl==cand==banked; unset-prior `5994c3dc0af604fc…` ctl==cand==banked; shipped-posture SPEC-OFF
census zeros on the round-2 candidate (spec_windows 0, spec_graph keys 0, draft mode off, specpilot
off, 0 NaN). Round-2 candidate serve md5 `e5652a2b4bf97046cabe3835267fc11e` — unchanged through
build9, so the Arm A STANDS byte-identity condition is met. (Shipped-posture sha differs ctl
`c4e44fba…` vs cand `0eab5a0b…` — that path is not byte-reproducible per the §339 ruling, read for
NaN/census only; round 1's match there was incidental.)
GATE 3 r2 FAIL (17:42Z, `g3-mp{1,2,3}-r2.log` banked): mp1 PASS; mp2 13 failures, mp3 15. Diagnosis:
two probe bugs, not engine bugs — (i) a stream that reached limit-1 kept crawling +1/window while
other streams were still live, so the spec walk ended at POS 374 vs the reference walk's 363 and the
state rel_L2 / bf16 norm-ratio comparisons ran at different positions; (ii) the 12-key clause summed
the CUMULATIVE captures counter once per temperature walk (8 distinct keys printed 8+8=16).
Token parity itself held 64/64 everywhere.

### 7.4 Probe fixes (`48ab41b0`, disclosed per the round-1 run1/run2 precedent)
(i) a stream at limit-1 now FREEZES (no row in later windows; the reference walk stops at limit-1);
(ii) the 12-key clause binds on DISTINCT active keys (`keys_max <= 12`, the board's spec_keys <= 12
law), captures-sum kept as a report print. No pre-registered bar or clause threshold was changed.

### 7.5 GATE 3 r3 FAIL (core_test `5e438f9f…`, `g3-mp{1,2,3}-r3.log` + `gate3-status-r3.txt` banked)
mp1 PASS (0 failures; lost 32 <= slack 64, keys 0, leaks 0). mp2 FAIL 1: tokens 64/64 identical all
8 walks, POS/state clauses now clean, keys 11 <= 12, replays 12624, repatch_failures 0, spin 0,
NaN 0, leaks 0 — sole FAIL `multi_mean_acc below 1.5` (windows 584 rounds 930 accepted 1070 -> 1.15).
mp3 FAIL 1: norm ratios <= 1.25 clean, bf16 token observations as expected — sole FAIL the same
clause (windows 581 rounds 901 accepted 1347 -> 1.495). GATE3-VERDICT: FAIL, DONE-M4C2-GATE3 FAIL.

### 7.6 Diagnosis — the mean_acc clause vs the ruling's own economics
Under the ruling's 2a/2b posture the C=4 first-growth threshold is
S* > E*(dW + D_launch)/W_tot = 4*(max(5.0, W5-W4) + D)/W4. With the W_multi seed that is 0.80; as
the EWMA folds measured probe windows (plain T=4 rows run ~15-20 ms on this box) W4 falls toward
~18-20 while dW stays floored at 5.0, pushing the threshold to ~1.0+ — above any attainable S.
Growth therefore converts rarely at C=4: draft rounds still accrue (the launch happens before the
cooldown verdict, exactly as in the serve), accepted stays low, mean_acc = accepted/rounds lands at
1.15-1.50. This is the posture the ruling itself legislated for the board when it dropped
multi_spec_win 200 -> 20 (C4 mostly disabled) — but the probe's pre-registered mean_acc >= 1.5
clause was anchored on the round-1 forced-k=1-floor posture where every window grew. The two are
in tension; re-anchoring or re-defining that clause (e.g. mean_acc over windows that actually
grew, or a lowered floor) is the Architect's call, not the worker's. No clause was edited.

### 7.7 Preserved state (hard stop, nothing consumed)
No gate-4 arm ran in round 2; no bar or clause edited after any verdict. Trees: cand
`/var/tmp/hydragen-m4c2` @ `48ab41b0`, ctl frozen @ `cda2e5ba` (md5s `e778d4c3…`/`4420818a…`).
Binaries: serve `e5652a2b…` (gate-2 gated), core_test `5e438f9f…`. Harness: `m4c2_board_r2.sh`
(Arm-B-only driver, ready, unused), scorers patched with `.orig-round1` lineage, round-1
table/clauses banked as `*.orig-round1`. Logs: `gate1-r2-wrapper.txt`, `gate1-status.txt`,
`parity-driver-r2.log`, `gate3-status-r2.txt`/`-r3.txt`, `g3-mp{1,2,3}-r2.log`/`-r3.log`,
`clauses-m4c2-board-rescored-r2scorer.txt`, `build-m4c2-build{8,9}.log`, `build8-md5.txt`,
`unit-cand-r3.txt`. `bench.lock` free; no serve processes. Branch pushed: tip `48ab41b0`.

### 7.8 ROUND 2 handoff block
FINAL STATE (this worker is done): gate 1 PASS, gate 2 PASS, gate 3 FAIL on one pre-registered
probe clause (`multi_mean_acc >= 1.5`) at mp2/mp3, hard stop executed before any board arm. The
ruling's mechanism is demonstrably live and clean (solo wiring in, W split, sreq cooldown, keys 11,
bit-exact tokens, zero leaks/repatch-failures/spin). Adjudication entry point: the mean_acc clause
vs the ruling's own mostly-disabled-C4 economics (§7.6) — options the Architect may weigh: re-anchor
the probe clause, define mean_acc over grown windows only, or direct a posture change (e.g. seed
W_multi closer to measured so early windows grow before the fold). No board telemetry exists for
round 2 because no arm ran.

## 8. ROUND 3 (task_5bc0032133be / ctx_2b6c80ba464e) — ratified probe corrections, then ONE Arm B

Architect ratification `msg_afb483855f9d` (banked in ledger 345), relayed verbatim by the coordinator:
test-file-only changes to `hydragen_v2_core_test.cpp` — (1) mp3: remove the binding `multi_mean_acc`
check, keep the print REPORT-only (the pre-registered table binds mean_acc to mp2 only; "mp3 bf16
sanity"); (2) mp2: `multi_mean_acc` denominator to DRAFTED ROUNDS ONLY —
`accepted_on_drafted_rounds / drafted_rounds_with_k_gt_1 >= 1.5` binding (a round counts as drafted
when the launch succeeded AND the allocator kept k_i>1 for that stream), all-rounds mean_acc kept
printed as diagnostic. THEN: rebuild core_test ONLY (serve `e5652a2b` stays byte-identical, md5
re-recorded at lock-take), `--unit` quick confirm, Gate 3, and if PASS exactly ONE Gate 4 Arm B
`g345-specpilot` board under the amended table. Gate 2 and Arm A STAND AS PASSED — not re-run.
c1ctl re-scores read-only from its banked round-1 logs.

### 8.1 Code (`d186ec93`, test file only, pushed)
Counters `spec_drafted_rounds` / `spec_acc_on_drafted` incremented exactly at the commit site where
`dk[i] >= 1` (k_i>1 rows actually drafted); the mp2 clause binds the drafted-rounds ratio >= 1.5;
mp3 prints it REPORT-only via the existing `binding = (phase == 2)` gate. The all-rounds line stays
printed, tagged diagnostic. No serve/header change: serve md5 stays `e5652a2b4bf97046cabe3835267fc11e`
through build10 (core_test `58f57e7a346a86a4a1ab5792a38a5acb`). `--unit` rc=0, 0 failures
(`unit-cand-r4.txt`).

### 8.2 Gate 3 r4 PASS (core_test `58f57e7a…`, lock-take 18:19:41Z, `g3-mp{1,2,3}-r4.log` banked)
mp1 PASS (0 failures). mp2 PASS (0 failures): tokens 64/64 identical all 8 walks, keys 11, and the
ratified clause measures `mean_acc_drafted = 1526/645 = 2.366 >= 1.5` BINDING (all-rounds
diagnostic 1.42: windows 519 rounds 1075). mp3 PASS (0 failures): drafted-rounds 2.217 printed
REPORT-only, norm ratios clean, leaks 0. `DONE-M4C2-GATE3 PASS`.

### 8.3 Gate 4 Arm B g345-specpilot board (ONE arm, lock-take 18:28:15Z, serve md5 at lock-take
`e5652a2b4bf97046cabe3835267fc11e` = the gate-2 gated binary, core_test `58f57e7a…`)
VERDICT: FAIL — 3 binding clauses, 80 PASS lines (`clauses-m4c2-board-r2board.txt`,
`table-m4c2-board-r2board.txt`, `turns-m4c2-r2board.txt`, `status-m4c2-board-r2.txt` all banked):
- FAIL C1 dec >= 71.0 -> **65.9** (round 1: 52.0; Arm A: 52.2)
- FAIL C4 wall <= 127.0 -> **130.9** (round 1: 137.9; Arm A: 122.3)
- FAIL C4 fleet >= 64.5 -> **62.6** (round 1: 59.4; Arm A: 67.0)
- PASS multi_spec_win >= 20 -> 276; PASS live_slots_min >= 2880 -> 2900 (keys 11 fixed the
  one-slot miss); all integrity/VRAM/repatch/spin/canary clauses PASS; c1ctl re-scored read-only
  from its banked round-1 logs under the ratified scorer (all revert clauses PASS).

### 8.4 Telemetry (ruling-required, verbatim from the banked logs)
specpilot census: `v2 serve specpilot: on solo_spec_win 886 multi_spec_win 276 multi_rounds 360
multi_proposed 566 multi_accepted 893 multi_mean_acc 2.48 multi_draft_launches 1282
multi_draft_skips 6256 multi_ring_adopts 9 multi_ring_resets 2`
W_solo (T=1..8): 19.4 21.0 28.4 35.0 43.2 57.3 60.5 69.0 (seed 19.5 26.0 32.2 38.4 44.5 52.2 60.5 69.0)
W_multi (T=1..8): 20.0 30.1 38.8 41.7 60.0 65.0 80.8 91.9 (seed 20.0 29.0 38.0 46.5 55.8 64.5 73.0 81.3)
D_launch_ms: D_solo 0.24, D_multi 2.51.
spec_graph census: `spec_graph=1 spec_keys=11 spec_captures=11 spec_replays=52512 spec_repatches=6000
spec_repatch_failures=0 spec_eager_fallbacks=68 spec_spin_wait_nodes=0`.
serve spec counters: spec_windows 1162 spec_rows 3345 spec_commits 906 spec_rollbacks 340
spec_replay_rows 6825 tap_launches 14435.
T=1..8 per-window-row (n, host ms/window, gpu, pool): T=1 42/27.68/19.29/5.85, T=2 541/24.65/23.88/9.32,
T=3 132/30.76/29.63/13.08, T=4 1795/46.02/44.65/24.41, T=5 91/53.61/52.09/29.44, T=6 200/65.48/64.17/37.98,
T=7 18/86.86/83.07/52.53, T=8 20/97.41/95.05/60.26 (T=10/15/16 are prefill/bulk rows).
Arm A comparison rows: T=1 2064/18.49, T=4 2007/44.81; last tele win exec 2.47 ms (Arm A 2.00).
Per-turn C1 (g345-specpilot): turn 1 62.1, turn 2 67.6, turn 3 66.8, turn 4 67.2 tok/s
(Arm A: 50.2/53.0/52.5/53.5). C4 per-turn dec min/median/max 14.2/17.0/21.3 (Arm A 16.2/18.1/24.5).

### 8.5 Diagnosis (no re-run, no bar edit — hard stop)
Every mechanism the ruling ordered is live and measurably better: C1 solo spec gained +26% steady
turns over Arm A (67.2 vs 53.5 at turn 4; the 65.9 mean is dragged by turn-1 warmup 62.1), C4
speculation is selective (276 windows, mean_acc 2.48, 6256 cooldown skips vs 1282 launches),
keys 11 restored live_slots_min (2900). But all three substantive bars still miss, and the deltas
say the cost side is the binding constraint: C4 wall is 8.6 s ABOVE Arm A's spec-off 122.3
(130.9 vs 127.0 bar), i.e. even selective C4 speculation nets negative on this box at C=4 — the
T=4 window host cost rose 44.81 -> 46.02 ms and exec 2.00 -> 2.47 ms/window, while accepted tokens
(893 over 16 requests) cannot repay it. C1 at 65.9 is 5.1 under 71.0: solo W_solo folded DOWN at
T=2..5 (21.0/28.4/35.0/43.2 vs seeds), so the allocator grew depth where measured marginal cost
said stop, yet the ceiling is the verify+draft cost itself, not the policy. The gap between the
ruling's amended bars and the measured posture is now small and fully instrumented; the
disposition (further bar amendment, a cost-side substrate change, or closing 345 at the round-3
numbers) is the Architect's call.

### 8.6 Preserved state + handoff
Hard stop executed: no arm re-run, no bar/clause edit after the verdict. Trees: cand
`/var/tmp/hydragen-m4c2` @ `d186ec93` (branch tip incl. this packet), ctl frozen `cda2e5ba`.
Gated binaries: serve `e5652a2b4bf97046cabe3835267fc11e` (byte-identical since gate 2, md5 re-proven
at both lock-takes), core_test `58f57e7a346a86a4a1ab5792a38a5acb`. Round-3 board artifacts banked:
`status-m4c2-board-r2.txt`, `clauses-m4c2-board-r2board.txt`, `table-m4c2-board-r2board.txt`,
`turns-m4c2-r2board.txt`, `board-r2-driver.log`, `g3-mp{1,2,3}-r4.log`, `gate3-status-r4.txt`,
`unit-cand-r4.txt`, `build-m4c2-build10.log`. `bench.lock` free; no serve processes. Chain:
`... 48ab41b0 -> d186ec93 -> (this packet)`. FINAL STATE: this worker is done; the Architect owns
the disposition of the three remaining clause gaps (C1 -5.1, C4 wall +3.9, C4 fleet -1.9).

## 9. CLOSE-OUT (task_2401e7fe5189 / ctx_d6df92585c10) — disposition (c): negative scheduler result, substrate merges SPECPILOT default OFF

Architect disposition `msg_dc51837582ec` (banked in ledger 345): 345 closes as a documented negative
scheduler result; the substrate (partitioned 4-slot ring pool, canonical descending-k_i spec-graph
keying, kSpecGraphMaxKeys 11, census) merges with SPECPILOT default OFF.

### 9.1 The flip
`a36be80b` (pushed): ONE-LINE default change in `hydragen_v2_serve.cpp` —
`env_bool("HYDRAGEN_V2_SPECPILOT", true)` -> `false`, so `--draft dflash2 --draft-conf 0.5` defaults
to the proven 69.8 M4-3A posture; `SPECPILOT=1` stays available for M4-4. Default-value change only,
no logic touched (adjacent comments updated to match).

### 9.2 Rebuild + confirmations (ZERO gate 3 / gate 4 re-runs — no mp probes, no board arm)
build11 rebuilt serve ONLY: flipped serve md5 `d672c11933bfaec8db387981fa5144e5`; core_test unchanged
`58f57e7a346a86a4a1ab5792a38a5acb` (`build11-md5.txt`). `core_test --unit` rc=0 with [specpilot_alloc]
PASS (`unit-cand-closeout.txt`). Gate 2 SPEC-OFF byte-identity parity on the FLIPPED binary under
noclobber bench.lock (`parity-driver-closeout.log`, lock-taken/released m4c2-parity,
DONE-M4C2-PARITY): pinned-prior sha256_T `8c14097c925655ef…` ctl==cand==banked PASS; unset-prior
`5994c3dc0af604fc…` ctl==cand==banked PASS; nan=0 all runs; cand shipped-posture census line
`v2 serve specpilot: off solo_spec_win 0 multi_spec_win 0 multi_rounds 0 ... multi_draft_skips 0`
(specpilot off, multi_spec_win 0, all zeros). Shipped-posture token shas differ ctl `3ed1fef7…` vs
cand `c9f9a30b…` — that path is not byte-reproducible per the §339 ruling, read for NaN/census only.

### 9.3 Final §345 state
Branch `feat/specpilot-m4c2` tip `a36be80b`, chain from `cda2e5ba`. Coordination executes the
pre-authorized `--no-ff` merge; this worker does not merge. All round-1/2/3 gate and board artifacts
remain banked in `/var/tmp/m4c2-logs/` with `.orig-round1` lineage. The negative result stands as
measured: selective C4 speculation (multi_spec_win 276, mean_acc 2.48) still cost +8.6 s C4 wall vs
the spec-off posture (130.9 vs 122.3), and solo-spec C1 reached 65.9 vs the 71.0 bar while beating
the spec-off arm's 52.2 — the scheduler improved both arms but not past the bars on this box.
