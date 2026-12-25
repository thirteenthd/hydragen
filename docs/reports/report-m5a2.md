# 351 M5-A2 — two-lane graphed ping-pong decode in serve: final packet

Branch `feat/m5a2-pingpong-serve-351`, chain `d0b52fdd` (implementation) → `2879fc56` (§379 fix) →
`784a634e` + `d8b6e4f0` (print-atomicity repairs, probe-side only). Scored binaries identical across
every Gate 4 arm of all three rounds: `hydragen_v2_serve` md5 `e4903460168377e19e1ad83699ba93c4`,
`hydragen_v2_core_test` md5 `9c52d4629c8a843be975560ea791dbf9`. Ledger anchors §377–§386
(dev `v0.0.3-pipeline-rewrite`). Rig: `the Linux RTX 3080 Ti 12 GB test host`, RTX 3080 Ti 12 GB, 24-core 5900X,
260 W + 1650 MHz clamp held for every arm, R1 quiesce + boot-id breaker (`aad5bb3d-71bb-45de-ba0b-69bd61707492`)
before every engine launch.

Verdict summary: Gate 1 PASS, Gate 2 PASS, Gate 3 PASS (units + live-serve smoke), Gate 4 Round 1
FAIL 3/76, Round 2 FAIL 3/79, Round 3 (FINAL, pre-registered §384) **PASS 126 clause lines, 0
failing**, n=3 paired-delta medians.

## 1. What shipped

- `HYDRAGEN_V2_PINGPONG` (default **0**) and `HYDRAGEN_V2_PINGPONG_MIN_T` (default 4, clamped ≥ 2):
  two-lane graphed ping-pong decode in `hydragen_v2_serve.cpp`. A decode window of width T ≥ MIN_T
  is split into two half-width lanes that alternate publication: lane A rides the primary decode
  graph, lane B rides a second captured CUDA graph (census `graph_b_captures / graph_b_replays /
  graph_b_eager / graph_b_repatch_fail / graph_b_spin`), with a publication handoff between lanes.
- Zero-copy `shared_streams` borrow on `CompositionHook` (`composition.hpp` / `composition.cpp`,
  `d0b52fdd`): the hook borrows the serve-side stream map instead of owning a parallel one; lane B's
  bulk pass rides the borrowed streams. This borrow is what surfaced the §379 defect (§5).
- `E.hook_b` allocates **0 B when OFF** — measured, not assumed: every Gate 2 leg carries
  `hookb_vram_mib 0.0`; ON arms measure 20.0 MiB.
- Census line on every serve exit:
  `v2 serve pingpong: on=%d min_t=%d windows=%lld capture_serial=%lld rows_a=%lld rows_b=%lld
  hookb_vram_mib=%.1f graph_b_captures=%lld graph_b_replays=%lld graph_b_eager=%lld
  graph_b_repatch_fail=%lld graph_b_spin=%lld res_refreshes=%lld`.
- Authorized file set (§379, six files): `composition.hpp`, `composition.cpp`,
  `hydragen_v2_serve.cpp`, `hydragen_v2_core_test.cpp`, `bulk_prefill.cpp` (strictly the 2-line
  §379 fix), this report. Zero `server.py` or legacy-path edits; `git diff` shows exactly 2 lines in
  `bulk_prefill.cpp`.

## 2. Design law, measured

Opt-in law (#4402 lineage): default OFF must be byte-identical to the shipped path. Gate 2 proved it
against the frozen comparator tree `b8ffec2b` (`hydragen_v2_core_test` md5
`b7298b8e5cece1070e936fb95f435702`), 8 legs, verdict PASS
(`parity-launch-driver.log` md5 `996c8ec552fc1c2e6ac426228f2b3b81`):

- pinned family (`m_ctl_pin` / `m_cand0_pin` / `m_cand1_pin`): all three
  `sha256_T 8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d` — equal to the banked
  campaign hash — at both `HYDRAGEN_V2_GPU_TOPK=0` and `=1`;
- unset family: all three `5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae`;
- `n_T=128`, `nan=0`, `errored=[]` on every leg; comparator
  `9b197dfac3a027991cd588cd7525847a`;
- census clause: every candidate arm carries exactly one `v2 serve pingpong:` line with
  `on=0 windows=0 hookb_vram_mib=0.0`; comparator arms carry none (they predate the census by
  construction); refused 0, leaks 0.

The serve binary has been byte-identical (`e4903460…`) since `2879fc56`; the two print-atomicity
commits touch probe sites only, and the board harness re-asserts the serve md5 at every lock-take
(N4) as positive proof, not assumption.

## 3. Performance scoreboard — Round 3 (final, §384)

Six fresh paired clean-process arms `g351r3-p{1,2,3}-{ctl,pp}`, identical postures
(`HYDRAGEN_V2_GPU_TOPK=1`, coalesce env `PREFILL=4 TOKENS=131072 WAIT_MS=15 MIN_REQS=2`, waves
1,4; pp arms add `HYDRAGEN_V2_PINGPONG=1`), each pp immediately after its own ctl in-session.
Readings (ctl | pp):

| pair | PRIME | C1 dec | C4 dec | C4 fleet | C4 wall s |
|---|---|---|---|---|---|
| p1 | 2018.2 \| 2011.9 | 52.2 \| 52.3 | 75.8 \| 80.3 | 71.3 \| 75.3 | 115.0 \| 108.8 |
| p2 | 2010.4 \| 2014.3 | 52.0 \| 51.7 | 76.3 \| 80.0 | 71.7 \| 75.0 | 114.3 \| 109.2 |
| p3 | 2013.8 \| 2013.9 | 52.0 \| 52.1 | 76.2 \| 80.2 | 71.6 \| 75.1 | 114.3 \| 109.0 |

Binding paired-delta bars (§384 medians + all-pairs floors), all PASS:

| bar | per-pair | median | gate |
|---|---|---|---|
| C4 dec ratio pp/ctl | 1.0594 / 1.0485 / 1.0525 | **1.0525** | ≥ 1.05, and strictly positive on all 3 |
| C4 fleet delta | +4.0 / +3.3 / +3.5 | **+3.5** | ≥ +3.0, all pairs ≥ +2.0 |
| C4 wall delta s | −6.2 / −5.1 / −5.3 | **−5.3** | ≤ −4.5, all pairs ≤ −3.0 |
| PRIME ratio | 0.9969 / 1.0019 / 1.0000 | 1.0000 | ≥ 0.985 |
| C1 dec delta | +0.1 / −0.3 / +0.1 | +0.1 | ≥ −1.5 |

Integrity, all six arms: canary 5/5, cross_leaks 0, fills 1.00, residency verify MISMATCH 0,
plan_rejects 0, leaks 0, NaN 0, IMA 0, OOM 0, boot errors 0, starts 1, admit census all-zero. ctl
arms `on=0 windows=0`; pp arms `on=1` windows 1978/1973/1973, `hookb_vram_mib 20.0`,
`graph_b_spin 0`, `graph_b_repatch_fail 0`, `graph_b_eager 0`, `capture_serial 1` (the designed
capture-safety path), replays ≈ 94.7–94.9 K per arm.

Gate 4 Arms C and D STAND verbatim from Round 2 on the same bytes (§384 scope economy):

- **Arm C** `g351r2-pp-scale` (engine log `e33bd18938c9cdf90fff6708daaf444d`): every §378 clause
  PASS — all five waves fill 1.00, cross_leaks 0, mismatch 0, census engagement fields on=1 windows
  2941, `graph_b_captures 2` (multiple distinct lane-B split widths), spin/repatch_fail 0. Per-wave
  C4 decode vs the banked g349 auto-scale reference: C4 78.6 vs 76.1, C6 63.7 vs 72.2, **C8 63.4 vs
  50.5**; §382 physics note: +22.6 pct at C8 (50.5 → 61.9) measured on the Round-1 scale arm.
  Report-only admit census at C8: `refused_vram 31` (§6).
- **Arm D** `g351r2-pp-draft` (engine log `348d5b33546949e461bf555ae7bd3e17`): draft census
  `spec_windows 674 rounds 674`, pingpong `on=1 windows 1976`, canary 5/5, all integrity PASS;
  C1 69.5 / C4 76.9 report-only (draft posture, §377).

v007 absolute targets, REPORT-only per the §384 re-anchor, stated without smoothing: pp fleet median
**75.1 clears 75.0**; pp wall median **109.0 clears 109.5 s**; pp C4 dec median **80.2 does NOT
clear 85.0**.

## 4. Gate history, no smoothing

- **Gate 1** (§369 two-pass ctest, §379 re-gate): PASS — partition complete (Pass A GPU regex +
  Pass B complement = 339 registered), failing set exactly {142 `ple_parity`, 338
  `cuda_spill_guard`} — the frozen campaign set.
- **Gate 2**: PASS as §2.
- **Gate 3**: core_test units PASS; live-serve smoke PASS 0 FAIL — census
  `on=1 min_t=4 windows=1969 capture_serial=1 rows_a=3938 rows_b=3938 hookb_vram_mib=20.0
  graph_b_captures=1 graph_b_replays=94512 graph_b_eager=0 graph_b_repatch_fail=0 graph_b_spin=0
  res_refreshes=6025` (`clauses-g351-smoke.txt` md5 `3e9998ffe68454ce66a7109c164b857d`; launcher
  `g351_smoke.sh` `0faafe90317ca8dc851193ac89360963`, arm body verbatim-extracted from the banked
  board).
- **Gate 4 Round 1** (§377 board, slugs `g351-*`, `clauses-g351-board.txt` md5
  `06283fa4fcf68b26a49d94c1858e4705`): **FAIL 3/76.**
  1. `armB-pp C4-dec-paired`: pp C4 dec 80.6 vs `max(85.0, 1.12×ctl 73.9) = 85.00` — a genuine
     numeric miss (short 4.4). Same arm's fleet 75.5 was the campaign's first ≥ 75.0 and cleared its
     bar; wall 108.5, PRIME 2016.5, C1 51.5 all PASS.
  2. `armC-scale engaged-at-T6`: scorer-proxy defect, not an engine defect — the split law runs an
     engaged C6 window as 3+3 lanes, so a `v2 tele T=6` line cannot exist by construction (T=6 lines
     0, T=3 lines 18); engagement itself was clean at windows 2941.
  3. `armD-draft solo-spec-win`: `solo_spec_win` is a SpecPilot-only census field, structurally 0
     with specpilot off, while the draft census proved the draft ran (`rounds 640 spec_windows 640
     accepted 1957 mean_acc 3.06`).
- **§382 pre-registered Round 2** (r2 scorer clone, re-anchored bars, slugs `g351r2-*`,
  `clauses-g351r2-board.txt` md5 `38e5f69d6ef1ce078accf8f094bf3878`): **FAIL 3/79**, all three on
  Arm B paired bars: dec 79.6 vs `max(79, 1.07×75.3) = 80.57`; fleet 74.5 vs `max(75, 74.3)` —
  paired term PASS, absolute floor 75.0 failed; wall 109.9 vs `min(109.5, 110.6)` — paired term
  PASS, absolute floor 109.5 failed. Arms C and D passed every clause: the §382 clause repairs were
  vindicated. Cross-round spread on identical bytes: ctl C4 dec 73.9 → 75.3, pp dec 80.6 → 79.6;
  pp fleet straddles 75.0 (75.5 / 74.5), pp wall straddles 109.5 (108.5 / 109.9) — the absolute
  floors sit inside the measured ±1.5 noise band.
- **Physics basis for the re-anchor (§382, set before arms):** Arm B measured 83.03 pct expert
  residency (ctl 82.50); at that hit rate the decode floor is 2× dense-weight GPU bandwidth
  (~30–34 ms), which prices out at roughly +9 pct C4 dec / −9 s wall / +6 tok/s fleet — the 85.0 dec
  bar had been set before serving hit rates were known (the §350 probe ran at 58 pct hit, pool
  50.5 ms).
- **§384 FINAL Round 3**: n=3 fresh paired arms, paired-delta median bars, absolute floors demoted
  to report-only, KILL-and-bank on any binding FAIL, no Round 4. Result: zero-fail PASS (§3).
  Records: `clauses-g351r3-board.txt` md5 `0b75363e3cfd47e1adc22f3bbce2197a`.

## 5. Engine fix and disclosures riding on the branch

- **§379 engine fix** (`2879fc56`, 2 lines, `bulk_prefill.cpp:1496-1497`):
  `bulk_prefill_multi_range` resolved streams through the raw owned `streams_` member, so a
  streams-borrowing hook consulted its own empty map and lane B's bulk pass died at
  `the stream is not bound` (gate3core bf16 rc=2). Fix routes through `sm()`. Authorized as file 6
  with the law that no other line in that file may change; the diff shows exactly 2 lines.
- **Print-atomicity repairs** (probe-side, `hydragen_v2_core_test.cpp` only): the census printf
  chain crossed the stdout buffer boundary and was split mid-token by the engine's unbuffered
  stderr storm print, truncating clause-bearing census fields in both gdns. `784a634e` (single
  `fwrite`) was mechanically insufficient — glibc `xsputn` splits a large `fwrite` into
  fill/flush/continue; `d8b6e4f0` (fflush pair around the write) leaves the line alone in an empty
  buffer so it leaves as one contiguous write. Census lines intact in both gdns at `d8b6e4f0`;
  census text and values byte-identical throughout.
- **Harness lineage**: banked board harness §380 (18 files, dev `da729aaf45e4c4cf4e3c301081433eb2a9710e8e`,
  counter 338); r2 scorer/driver clone banked §383 (counter 341) after a read-only proof of 79 lines
  0 failing on Round-1 logs with movement confined to the three amended clause blocks; r3 n=3
  scorer/driver banked §385 (dev `08f215e47399`) after two read-only proofs — arithmetic
  reproduction of the banked R1/R2 paired deltas (fleet +5.9/−9.2/1.0907 and +3.7/−5.7/1.0571) and
  the n-guard firing at n=2 (`PAIRED BARS MISSING`, rc=1, no median bars printed — the §374
  under-powered-set trap). Verdict banked §386 (dev `266dd71ebb21`, counter 344).

## 6. Limits and follow-ups

- **C4 dec 85.0 (v007) not met on this card**: pp median 80.2. At the measured 83 pct serving hit
  rate the 2× dense-weight bandwidth floor (~30–34 ms) explains the residual; the lever is hit rate
  or expert transport cost, not more ping-pong width.
- **Serve concurrency bounded at 4 on 12 GB**: the Arm C admit census at C8 shows
  `refused_sla 0 refused_vram 31` — KV-pool admission refusals, a capacity follow-up (8-stream KV
  footprint), not a decode-path defect. C6/C8 waves still engage decode via the split law.
- **ctl run-to-run variance band banked** (§384): five clean ctl arms gave C4 dec
  73.9 / 75.3 / 75.8 / 76.3 / 76.2 (spread 2.4); pp 80.6 / 79.6 / 80.3 / 80.0 / 80.2 (spread 1.0).
  Absolute single-run floors inside that band are not scoreable; paired-delta medians are the
  scored form going forward.
- **Not measured, marked as such**: bf16 window-truncation vs k=1 state distance (never scored —
  campaign law); stability beyond the bench window (no soak arm); multi-capture lane-B behavior
  (`graph_b_captures ≥ 2`) is evidenced only on the scale arm — paired arms each capture once
  (`graph_b_captures 1`, `capture_serial 1`).

## 7. Record index (the Linux RTX 3080 Ti 12 GB test host `/var/tmp/opt351` + `/var/tmp/m5a2-logs`)

Round 1 engine logs: ctl `3cdb6745881c30fb39c5141bab652859`, pp `4156fda59df5823b89435257ba899c83`,
pp-scale `d2bc7cb7206e5f1776f3198e093da141`, pp-draft `07211b6a5fc05c998f68ed6dc921bb44`; bench outs
`78d364678f8c3ccf06443e7da91aab05`, `f37b53d5218556a30587d7600db3d47a`, `2d5baf68fb0ac6e8b3138b6eae1e5cee`,
`3969e511b2efca4ca48d93446fa2fa7d`; clauses `06283fa4fcf68b26a49d94c1858e4705`, table
`c5228a31a9ba18626b74861c7e25de13`, status `dd507faeae928ca9ca9bfc9e2d2ebbd2`, driver
`4fabdf39d1ffa9a1bd123f37852fd03c`.

Round 2 engine logs: ctl `cdfcb98fae490dee0a5d16b9aff1a15f`, pp `7682037b9875a909806e8299cb8f6db7`,
pp-scale `e33bd18938c9cdf90fff6708daaf444d`, pp-draft `348d5b33546949e461bf555ae7bd3e17`; bench outs
`8ef62cb105bb8bc5ca59ed73c0b5476a`, `bbd351f20455817e02a0c5bfd40a2386`, `538cb0f208b5c5422f6736de63d4b8bc`,
`88b1f6c508e550e1e52b4d697d515288`; clauses `38e5f69d6ef1ce078accf8f094bf3878`, table
`6e9c97bef08b7fccc5089833c38b41bc`, status `33994317cd3b70b70cbc9f50eb6ad59b`, driver
`3aea5317659c4e00d0a814b543c4274a`.

Round 3 engine logs: p1-ctl `27fbc41947a28914c76b29144cc66857`, p1-pp `7f0c70c56a81788495da0da9a1213966`,
p2-ctl `08715e71c8540ebbf2faf2694b1bee13`, p2-pp `114b11ec6c97087eedd3e9ef8b6cf5b3`,
p3-ctl `7b838e913bb65cedaeb6b4b8e63d2e1f`, p3-pp `32b70e525deaafa47d2c9352be96e0d8`; boot logs
`fffe88a45c42de28f8a89f82506a29f1`, `248a854beaa46f43cb46e270e098ba45`, `5a4e405db4845c2bc5112e301c70f14b`,
`6f5cc941dc36723499e3585808d8cbff`, `616b0387c098e655b1babc96e621b766`, `78da7d1aa799125ef7f0819a457f40e8`;
bench outs `09e8c5b617e9ef54e85905ae1fa73cf2`, `d0de70e7ecec0e947e70025a54103733`,
`9d157673bd85b423f5d7d4128dd676de`, `b715b5d471b8ed0830d99fc4ee1b1704`, `25444aae850141b551d3849a5ebc8e0d`,
`3e27aae3e5431e4abfaf060cdf6bde70`; clauses `0b75363e3cfd47e1adc22f3bbce2197a`, table
`b9c71161624062381011ea8f95df7980`, status `3f074dd2a6d818ecef19a1db2e55c31a`, driver
`f3785047c86bc43dd4c77b9976986076`.

Harness md5 sets: §380 (18 files, banked FROZEN), §383 (r2: `g351r2_clauses.py`
`b023607afbae09ff2b5ff2469abbd953`, `g351r2_board.sh` `2de466455e071bab0650efee3a7ac243`), §385
(r3: `g351r3_clauses.py` `beb32498bf9a9b905e8d0b4a27977bb7`, `g351r3_board.sh`
`3a40bfcd8e13db181c505057fdeb45c2`, validation copy `g351r3_clauses_r12val.py`
`aba7b5df15ec91b06fb6bcacd93bb88b`).
