# §336-C2d — single-pass tail absorption: mechanism proven, gate (c) re-specified and passed, board says NO MERGE on 14 of 70 clauses

Branch `feat/tail-and-async-res-336c2`, tip `7d6d263b` (engine tip `2ff0b109`; the two commits after it are
docs-only). Control `dc5b2a0e` = `origin/hydragen-v2`. Board run 2026-12-09T10:51:09Z → 11:05:12Z on
the Linux RTX 3080 Ti 12 GB test host (RTX 3060 Ti, 12 GiB).

## 0. Verdict

The mechanism does what it was built to do, and it is safe. The board still says **NO MERGE**: 14 of 70
clauses fail, all of them host-latency or absolute-throughput thresholds, none of them a correctness or
mechanism clause.

```
FAILS c2-all=7  FAILS c2-noasync=7  FAILS shared/parity/units=0  TOTAL=14 / 70 clauses
VERDICT: NO MERGE.
```

What passed is the part that was in question: single pass over `take + tail` inside one chunk (chunks 18,
not 34), every stateful layer sliced (`gdn 36/36 qsa 12/12 ple 1` on all 15 snapshot censuses), the blob
stream back at shipped scale, `pcie_entries == 0` on all three arms with the rig's CLI still carrying
`--pcie-frac 0.5`, parity (a)/(a2)/(b)/(d) byte-exact, canary 5/5 on all three arms, `verify_mismatch 0`,
`live_slots_min` 3364/3338/3338 against a 3250 floor, elasticity intact, PRIME 2011.2 tok/s against a
2000 floor and 1774.6 for the control.

What failed is speed at concurrency and per-step host latency. The candidate beats the control on every C4
aggregate — wall 124.3 vs 128.2 s, decode 59.1 vs 57.5 tok/s, fleet 65.9 vs 63.9, gap share 13.67 vs
14.55 pct — and still misses all four absolute thresholds. It loses all three host-latency clauses by
sub-millisecond margins (T=1 +0.38 ms, T=4 +0.51 ms, T16 +6.26 ms).

Merge pre-authorization is **not** met: it required `c2-all` to clear everything including T=1 host < ctl
and T=4 host < ctl. `c2-all` fails both, and so does `c2-noasync`. The pre-authorized fallback ("c2-all
misses ONLY T=4 via RES_ASYNC while c2-noasync clears the board") also does not describe this result —
`c2-noasync` fails T=1, T=4 and four SPEED clauses too.

## 1. Gate (c), as re-specified by the Architect ruling (option 3)

Exact byte identity of the mid-chunk checkpoint against the shipped `save_state` is not achievable together
with a single pass. The control probe that proves it: same binary, same 16,763-token prompt, same boundary
16,704, all three §336-C2 switches OFF, only the chunk width varied.

| arm | chunk | digest at boundary 16,704 | bulk census |
|---|---|---|---|
| W1 | 7168 | `dc419be314455d68` | `chunks 3 rows 16704 wall 7117.4 ms (2346.9 tok/s) ring 69273 h2d 116385.9 MiB (7.31 MB/tok)` |
| W2 | 8192 | `901da79784ccd679` | `chunks 3 rows 16704 wall 7843.6 ms (2129.6 tok/s) ring 70065 h2d 117545.0 MiB (7.38 MB/tok)` |
| W3 | 16704 | — | `iq_embed_rows: out of memory` (`total_need 7792 MiB` vs `free 1477 MiB`) |

The shipped path files different bytes at the same boundary when only `--prefill-chunk` moves, and it also
runs ~10 pct slower at 8192. Absorbing the tail makes the boundary chunk 2,426 rows instead of 2,368, which
is the same class of change. Binding clause per the ruling: the candidate block must sit inside the shipped
engine's own chunk-width spread, family by family, with every structural field still bit-exact.

`relL2_336c2.py` computes it from the three `.bin` files (A = shipped 7168, B = single-pass candidate,
W2 = shipped 8192), all 66,314,312 B:

| family | rel_L2(A,B) | rel_L2(A,W2) | ratio | inside envelope |
|---|---|---|---|---|
| ple_hist | 0.000421894 | 0.000465585 | 0.906 | yes |
| gdn_conv (worst of 36) | 0.0601571 | 0.0756276 | 0.795 | yes |
| idx_state (worst of 12) | 0.0602346 | 0.0647893 | 0.930 | yes |
| gdn_state (worst of 36, layer 23) | 0.0670667 | 0.0736935 | 0.910 | yes |

Structural fields: byte size equal on all three, `tail_equal True` (the 24-byte block tail `ple_prev[2]` +
`pos_next`), `idx_block_pos_equal True` 12/12, nonfinite 0/0/0. `gdn_state` at layer 0 is
0.000135537 against 0.00178235 — 13.2x tighter, not the 31x quoted in the ruling's write-up; direction and
clause unaffected, and this table is the one banked. `GATE-C-ENVELOPE PASS` at 10:33:09Z and again at
10:51:09Z.

## 2. Parity hard gates — all PASS (10 arms, 10:41:35Z)

Arm binaries were census-checked: only `a9e64636bde3…` (ctl) and `c301b9980745…` (candidate) appear.

```
(a) OFF-identity pinned   cand 8c14097c925655ef == ctl 8c14097c925655ef   nan=0 prompts 4/4
(a) OFF-identity unset    cand 5994c3dc0af604fc == ctl 5994c3dc0af604fc   nan=0 prompts 4/4
(a2) banked family pinned ctl 8c14097c925655ef == banked 8c14097c925655ef
(a2) banked family unset  ctl 5994c3dc0af604fc == banked 5994c3dc0af604fc
(b) SKIP_LOGITS-only pin  cand 8c14097c925655ef == ctl                      nan=0
(b) SKIP_LOGITS-only unset cand 5994c3dc0af604fc == ctl                     nan=0
(d) s_full_pin  nan=0 prompts 5/5 sha256_T=93ebe5f5107aa149
(d) s_full_up   nan=0 prompts 5/5 sha256_T=e2691f61ca52c02f
(d) s_na_pin    nan=0 prompts 5/5 sha256_T=a95c2b9731a20de5
(d) s_na_up     nan=0 prompts 5/5 sha256_T=6f5519e111931d96
PARITY-OVERALL PASS
```

`5994c3dc0af604fc` had been unstable run-to-run in earlier runs (run 4 filed `17806ed47297d39e`); with the
ctl arm at `HYDRAGEN_V2_PCIE_FRAC=0` it now reproduces the banked family exactly, so that open question is
closed.

## 3. The 14 failing clauses, verbatim

```
MECHANISM c2-all: T16_host < ctl                                       FAIL  cand 162.99 ms ctl 156.73 ms
MECHANISM c2-all: T=1 host < ctl (merge pre-auth clause)               FAIL  cand 19.89 ms ctl 19.51 ms (delta 0.38)
MECHANISM c2-all: T=4 host < ctl (merge pre-auth clause)               FAIL  cand 46.18 ms ctl 45.67 ms (delta 0.51)
MECHANISM c2-noasync: PRIME tail_win <= 120 ms                        FAIL  cand tail_win=137.3 ms (ctl 737.9 ms)
MECHANISM c2-noasync: T=1 host < ctl (merge pre-auth clause)           FAIL  cand 19.60 ms ctl 19.51 ms (delta 0.09)
MECHANISM c2-noasync: T=4 host < ctl (merge pre-auth clause)           FAIL  cand 47.18 ms ctl 45.67 ms (delta 1.51)
SPEED c2-all: C4 wall <= 122.0 s                                      FAIL  cand 124.3 s ctl 128.2 s
SPEED c2-all: C4 dec >= 62.0                                          FAIL  cand 59.1 ctl 57.5
SPEED c2-all: C4 fleet >= 66.5                                        FAIL  cand 65.9 ctl 63.9
SPEED c2-all: g4_perreq <= 12.0%                                      FAIL  cand 13.67 pct ctl 14.55 pct
SPEED c2-noasync: C4 wall <= 122.0 s                                  FAIL  cand 127.6 s ctl 128.2 s
SPEED c2-noasync: C4 dec >= 62.0                                      FAIL  cand 57.7 ctl 57.5
SPEED c2-noasync: C4 fleet >= 66.5                                    FAIL  cand 64.2 ctl 63.9
SPEED c2-noasync: g4_perreq <= 12.0%                                  FAIL  cand 13.84 pct ctl 14.55 pct
```

Every mechanism, integrity, parity and units clause passes on both candidate arms except the five listed
above for `c2-noasync` (`tail_win`) and the three host clauses.

## 4. Census lines proving single pass (verbatim, from the arm logs)

```
c2ctl       v2 serve bulk: chunks 18 rows 43392 wall 30502.7 ms (1422.6 tok/s) entries 20828160 ring 390296 h2d 656528.1 MiB (15.87 MB/tok)
c2-all      v2 serve bulk: chunks 18 rows 42194 wall 30243.6 ms (1395.1 tok/s) entries 20253120 ring 402218 h2d 676816.9 MiB (16.82 MB/tok)
c2-noasync  v2 serve bulk: chunks 18 rows 43096 wall 30387.4 ms (1418.2 tok/s) entries 20686080 ring 402556 h2d 677219.8 MiB (16.48 MB/tok)
```

Board-total chunks 18 on all three arms — the two-range build filed 34. Blob stream is back at shipped
scale: 16.82 and 16.48 MB/tok against the control's 15.87 (+6.0 pct and +3.8 pct, inside the 1.10x clause),
against 28.45 MB/tok for the two-range build. Snapshot census fires 15 times per candidate arm with every
stateful layer sliced:

```
c2-all      pf snapshot single-pass: rows 2426 boundary 2368 slices gdn 36/36 qsa 12/12 ple 1
c2-all      pf snapshot single-pass: rows 1668 boundary 1664 slices gdn 36/36 qsa 12/12 ple 1
            ... 12 more ...
c2-all      pf snapshot single-pass: rows 1000 boundary 960 slices gdn 36/36 qsa 12/12 ple 1
c2-noasync  pf snapshot single-pass: rows 999  boundary 960 slices gdn 36/36 qsa 12/12 ple 1
```

Expert census tails, including the async census and the PCIe clause:

```
c2ctl       ... copy 107661.1 MiB counts window 240 bulk 0 (rank window) | pcie entries 0 groups 0
c2-all      ... copy 110473.7 MiB counts window 240 bulk 0 (rank window) async 4046/715 | pcie entries 0 groups 0
c2-noasync  ... copy 110288.8 MiB counts window 240 bulk 0 (rank window) async 0/0 | pcie entries 0 groups 0
```

The rig's arm line still carries `--pcie-frac 0.5`; both candidate arms print the hold-off and file zero
PCIe entries, which is the §336-C2 hold-off fix working on the production posture:

```
hydragen v2 serve: --pcie-frac 0.500 is HELD OFF by the §329 bank ruling (net-negative in §328f);
set HYDRAGEN_V2_PCIE_FRAC=f with f > 0, or HYDRAGEN_V2_LEVERS=1, to arm
```

Switch banners per arm (the control shows no 336-C2 line, as it must not):

```
c2ctl       hydragen v2 composition: 336-C1 switches - DEC_FAST 1 HIT_TIMING 0 PCIE_STAGED 1 CKPT_STREAM 1 (0 = the 10e9ab46 path)
c2-all      ... 336-C2 switches - SKIP_PROMPT_LOGITS 1 BULK_TAIL 1 RES_ASYNC 1 (0 = the dc5b2a0e path)
c2-noasync  ... 336-C2 switches - SKIP_PROMPT_LOGITS 1 BULK_TAIL 1 RES_ASYNC 0 (0 = the dc5b2a0e path)
```

Pool and checkpoint timers, and the elasticity census (identical shape on all three arms):

```
c2ctl       v2 tele ckpt: saves 1778 ms 9.6 | loads 62 ms 2.6
c2-all      v2 tele ckpt: saves 1469 ms 7.9 | loads 61 ms 2.6
c2-noasync  v2 tele ckpt: saves 1457 ms 7.9 | loads 61 ms 2.6
all three   v2 serve vram pool: chunk 2.00 MiB budget 3206 minted 362 free 26 kv 336 state 0 cache 0 takes 1072 gives 736
            double_gives 0 refused_floor 0 refused_budget 0 releases 102
all three   vram elastic (§336-B2): VRAM_ELASTIC 1 (at slot end with <=1 active stream, parked KV chunks go to the driver
            and the expert tier grows back toward full; 512+128 MiB hysteresis)   [releases=102 grow_n=2]
```

## 5. PRIME breakdown, the clause BULK_TAIL exists for

```
c2ctl       tok=16763 bulk_tok=16704 tail_tok=59 | open=111.9 chunks=8094.4 ck_save=93.6 close=112.9 tail_win=737.9 head_emit=0.3 total=9057.3
c2-all      tok=16763 bulk_tok=16762 tail_tok=1  | open=47.5  chunks=8033.4 ck_save=62.9 close=116.7 tail_win=108.6 head_emit=0.6 total=8306.8
c2-noasync  tok=16763 bulk_tok=16762 tail_tok=1  | open=43.6  chunks=8027.3 ck_save=63.1 close=108.0 tail_win=137.3 head_emit=0.3 total=8316.4
```

`tail_tok` 59 → 1 and `tail_win` 737.9 ms → 108.6 ms with `RES_ASYNC` on, 137.3 ms with it off. The
`<= 120 ms` clause is therefore satisfied only in the presence of `RES_ASYNC`; the async publish path, not
the bulk absorption itself, is what removes the last ~30 ms. PRIME throughput 1774.6 → 2011.2 tok/s
(+13.3 pct), `prime_ttft` 9446 → 8335 ms.

## 6. Paired scoreboard

```
field                c2ctl         c2-all     c2-noasync
prime_tps           1774.6         2011.2         2009.0
prime_ttft          9446.0         8335.0         8344.0
c1_dec                47.9           48.7           48.2
c1_fleet              41.2           42.0           41.6
c1_wall               49.7           48.8           49.2
c4_dec                57.5           59.1           57.7
c4_fleet              63.9           65.9           64.2
c4_wall              128.2          124.3          127.6
g4_perreq            14.55          13.67          13.84
g4_gap_ms            68242          62695          65178
expert_rate          83.43           83.5          83.07
churn_mib         107661.0       110473.0       110288.0
swaps                63674          65246          64963
epochs                4189           4176           4178
bulk_tps            1422.6         1395.1         1418.2
bulk_rows            43392          42194          43096
bulk_wall          30502.7        30243.6        30387.4
windows               4171           4158           4160
mean_win             33.22          32.64          33.03
slots                 3792           3792           3792
canary                 5/5            5/5            5/5
c1_fill / c4_fill     1.00           1.00           1.00
leaks cross_leaks spin refused plan_rejects verify_mismatch warn_2065   0 on every arm
T1_n                  2065           2063           2067
T1_host              19.51          19.89           19.60
T1_gpu               19.88          19.45           19.87
T4_n                  1979           2004           2006
T4_host              45.67          46.18           47.18
T4_gpu               45.27          44.85           46.71
T16_n                   67             43             43
T16_host            156.73         162.99         155.47
T16_gpu             163.53         154.44         157.31
async_commits         None           4046              0
async_deferred        None            715              0
drain_n                  0              0              0
live_slots_min        3338           3364           3338
lay_med               84.7           85.2           84.9
lay_max               98.0           98.0           97.9
```

## 7. What the arms separate

`T16_n` 67 → 43 on **both** candidate arms, so the indexer-window win belongs to `SKIP_PROMPT_LOGITS`, not
to `RES_ASYNC`. `RES_ASYNC` itself is worth: `tail_win` 137.3 → 108.6 ms, `T4_host` 47.18 → 46.18 ms
(−1.0 ms), and it costs `T1_host` +0.29 ms and `T16_host` +7.52 ms. That single lever is the difference
between `c2-noasync` passing `T16_host < ctl` (155.47 vs 156.73) and `c2-all` failing it (162.99).

The T=1 and T=4 host losses are not attributable to `RES_ASYNC` alone: with `RES_ASYNC=0` the T=1 delta is
+0.09 ms and the T=4 delta is +1.51 ms. `BULK_TAIL` leaves a small residue on the decode path that the
strict `< ctl` clause turns into a FAIL.

## 8. Canary clause, graded honestly rather than by counter

`canary 5/5` is binding, and all three arms file `5/5` with `cross_leaks 0`. What the counter means, from
`~/g9/bench_agentic_v002_ts.py:689`: `own_canary_t4` counts, over the five agents' **turn-4** replies, how
many still contain that agent's own `XXX-1234` code word — a long-context recall ratio. The contamination
signal is the separate `cross_leaks`, which counts another agent's code word appearing in your text; it is 0
on every arm of this board and 0 in every arm ever logged on this rig, including the §334-era arms that
filed 4/5. `board336c2.sh:35` exports `TEXT_CAPTURE=1`, so a miss would have landed with its reply text in
`traces-<slug>-fix.jsonl` for inspection. No waiver was needed or sought.

## 9. Units

```
UNITS ctest 337/339 with failing set exactly {#142 ple_parity, #338 cuda_spill_guard}   PASS (clause)
UNITS direct hydragen_v2_core_test --unit rc=0, [vram_pool release_free] present        PASS
```

## 10. Build provenance

The chain md5-gates the build dirs rather than rebuilding, and the tip build was then run to close the
loop (`logs/build-tip-7d6d263b.log`, 11:06:50Z, after the board; the binaries it produced are byte-identical
to the ones the board ran, so the board ran the tip's engine):

```
[c2-build] src md5 ch=4c957b225654ad4107a25cca3aa73c84 cc=fb89c4eb28b4e82d5b7917d7417bad63
           sv=b7d422b4265911013405fbec16ea3fe8 bp=f5c6ab284510cd15121f9b59d59db071 rs=55a5899d845caf725f491dc87be2d298 head=no-git
[c2-build] TARGETS-RC=0 serve=c301b99807458178f334f392dede1ed3 coretest=629b70c80babcbbe4b5995700c035b9f
[c2-build] FULL-RC=0    serve=c301b99807458178f334f392dede1ed3 coretest=629b70c80babcbbe4b5995700c035b9f
```

`bp=f5c6ab284510cd15121f9b59d59db071` is the engine md5 the ruling required unchanged, and
`git diff --name-only 2ff0b109..7d6d263b` moves only `docs/reports/report-336c2.md` and
`docs/reports/design-336c2-padded-tail.md`. Control tree `/var/tmp/hydragen-336c2ctl` at `dc5b2a0e`, serve
`a9e64636bde3a54fe58df64d3be5f23a`, coretest `b0857366ed35f67fad873585d8a2ad3c`.

## 11. Harness mutations, disclosed

Templates under `/var/tmp/hydragen-336c1` were read, never edited. New copies in this tree:

1. `chain336c2d.sh` — new chain: md5-gate the gated pair instead of rebuilding, rel_L2 envelope leg, parity
   leg with three new guards (no `PARITY-OVERALL` line → stop; arm count != 10 → stop; arm md5 census
   outside the gated pair → stop), a guarded parity **reuse** path (reuses only when the on-disk arms ran
   exactly these two binaries and the JSON is newer than the binary), 3-arm board, amended gate table.
2. `gate336c2b.py` — clause (c) replaced: exact SHA-256 equality of the two checkpoint blocks became the
   rel_L2 envelope per the ruling (`rel_L2(A,B) <= rel_L2(A,W2)` per family plus exact size / `ple_prev` /
   `pos_next` / `idx_block_pos` and 0 NaN/Inf).
3. `relL2_336c2.py` — new, computes the envelope from the three `.bin` files.
4. `bundle336c2d.py` — new, pulls the raw census lines reproduced in §4-§5.
5. `p336c2_parity.py` — instrument defect fixed, see §12.

## 12. Instrument defects found on this run

* `p336c2_parity.py::main()` had **no arms path at all**: the `--verdict-only` branch returns early and the
  arms loop below it was never restored by the refactor. A plain invocation printed nothing and exited 0.
  The first launch logged `PARITY-RC=0` three seconds in with an empty log, and the chain would have graded
  parity against the stale 07:52 JSON produced by the superseded two-range binary
  `b5b689c46e8dfc5ff6f106c43f7268f9`. Fixed by restoring the arms loop (JSON rewritten after each arm); the
  run was killed four minutes into the board and restarted behind a real parity leg.
* The new md5 census guard itself misfired at 10:41:35Z: the arm lines print 12-character md5s and the
  guard compared 32, so a PASSing parity run hard-stopped the chain. Fixed to compare the same 12
  characters; parity was then reused under the guard instead of re-run, and the board started at 10:51:09Z.
* `mkreport336c2b.py` emits a 3.7 MB dump (three ~1.18 MB per-arm lines). Not committed; this packet is
  assembled from `gate-336c2b.txt`, `evidence-336c2d.txt` and `paired-336c2d.txt` instead.

## 13. What a next attempt would need

* The three host clauses are the binding problem, not the mechanism. `RES_ASYNC` is the only lever that
  clears `tail_win <= 120` (108.6 vs 137.3 ms) and the only reason `T16_host` regresses (+7.5 ms). A
  `RES_ASYNC` publish path that does not sit in the T16 host critical path would clear `T16_host` while
  keeping `tail_win`.
* The four C4 absolute thresholds are missed by 2.3 s of wall, 2.9 tok/s of decode, 0.6 of fleet and 1.67
  pct of gap share, while every one of those metrics improves against the control. Either the thresholds
  move or the C4 path needs a separate win; the levers on this branch are not enough on their own.
* `BULK_TAIL`'s +0.09 ms T=1 residue with `RES_ASYNC=0` is the smallest remaining host cost. It is inside
  run-to-run spread on this rig, which the strict `< ctl` clause does not acknowledge.
* Option 1 (padded tail inside one chunk) is analysed and rejected by the ruling; the masking table stays
  in `design-336c2-padded-tail.md` as the record of the row-op analysis and of the chunk-width cost
  measurement (8192 at 2129.6 tok/s vs 7168 at 2346.9 tok/s for the same 16,704 rows).
