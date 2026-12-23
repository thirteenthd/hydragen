# HydraGen Change Log — Newest First (Page 13 of 13)

> Entries on this page: **1** (`§331m → §331m`)

[Jump to latest (§598)](page-01.md#entry-598) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-12.md) · **Page 13 of 13** · Next › · Last »

---

<!-- entry:start id=entry-331m label=§331m -->
<a id="entry-331m"></a>
## §331m — the combined LEG B baseline pair on the merged `hydragen-v2` bytes: keep OFF vs keep armed at 4086 MiB, and the C4 8.2 anomaly does not close

Pre-registration for this section is §331 on `dev/v0.0.3-pipeline-rewrite` @ `42c2426` (counter 282). This addendum is the phase-2 board the §331 merge step called for. The dispatch said one board; the coordinator amended it in flight (`msg_d21ee062cd7e`) to a two-arm pair because the warm-tier keep law turns out to be env-gated and default OFF, and each shape answers a different question the ruling demands.

**Bytes.** Fresh ms01 tree `/var/tmp/hydragen-331m`, cloned from `hydragen-sync180` at `hydragen-v2` = `eeb83496f73844c4e52e96dbf72955edd8b54279` = merge(`618d7948` keep-refill, `d6f89258` prefill-329 keep law with arm (b) coalescing stripped) on top of `df0e7fc1` decode-bank. So refill (`fde78057`), the 330 phase counters (`e35845c1`), the RES_VERIFY checksum (`ccf463f7`), the warm-tier keep primitives (`d6f89258`) and the decode bank are all in the binary by construction. `cmake -G Ninja -S engine -B build-331m` with the standard flag line (`-DCMAKE_CUDA_ARCHITECTURES=86-real`, `STRATA_WINDOW_MAX_T=16`); the cache differs from the §330c control build `build-329a` in exactly one key, `STRATA_PLE_FIXTURE_DIR`. 702/702 targets, `BUILD-RC=0`. md5 serve `b3e5e3402686e677cf590f16b1d10b12`, core_test `62638aebfd78e4b9b0d28868b94e5558`. No `libstrata_engine.a` exists in the build and `ldd` on the serve binary is clean.

**Units on the merged bytes.** `ctest -j 4`: `99% tests passed, 3 tests failed out of 339` — `cuda_spill_guard gr_upmix_parity ple_parity`. The `-j 1` rerun of the failing set: `33% tests passed, 2 tests failed out of 3` → `142 - ple_parity`, `338 - cuda_spill_guard`. **337/339, control-identical.** `103 gr_upmix_parity` is the same `-j 4` VRAM-contention flake already seen in the §331 phase-1 run: every parity line through `T=8192` is bitwise exact (`max |diff| 0.00e+00`) and it dies at `T=32768` with `FAIL: cudaMalloc: out of memory`; alone at `-j 1` it passes. `78 expert_cache_segmented_test` passed.

**Arms.** Both LEG B fixed-512 (`FIXED_MAX_TOKENS=512 ignore_eos=1`), waves 1,4, `MODULES=23 GAP=25`, `RESIDENCY_EPOCH=32 RESIDENCY_SWAPS=2048`, `TEXT_CAPTURE=1`, `HYDRAGEN_V2_RES_VERIFY=2`, `HYDRAGEN_V2_RES_ASYNC/_RING/_RING_BOUND` actively unset (the branch has no async path — grep for `async_epoch|publish_staged|worker_main|ring_bound` over `engine/src/hydragen/` and `engine/include/hydragen/` returns 0). Same binary, same fixture, sequential lock holders `res-331mk0` (00:46:12→01:04:42Z) and `res-331mk4086` (01:04:42→01:22:42Z), `ALL-DONE failed=0` on both, lock released, canonical serve left down. Geometry on both: `expert_slots=3792 expert_cache_mib=6314 tier_mib=6394 reserve_mib=1536` — the default reserve already equals the 1536 Track B set explicitly, so the arms differ **only** by the keep ask.

**Harness mutation, disclosed verbatim.** One line added in my own runner `/var/tmp/opt331/boards331m.sh`: `if [ -n "$3" ]; then export HYDRAGEN_V2_PF_TIER_KEEP_MIB=$3; else unset HYDRAGEN_V2_PF_TIER_KEEP_MIB; fi`, plus `unset HYDRAGEN_V2_TIER_RESERVE_MIB`. `opt328_mkcfg.py` was not touched (its env passthrough covers only `HYDRAGEN_V2_DECODE_TELE`, `HYDRAGEN_V2_TRACE` and the three `HYDRAGEN_V2_RES_*` keys), so the keep value reaches the engine through the runner's inherited environment — exactly how Track B armed it at `/var/tmp/opt329b/wave329b.sh:28` (`HYDRAGEN_V2_PF_TIER_KEEP_MIB=4086 HYDRAGEN_V2_TIER_RESERVE_MIB=1536`), which is the config lineage of the 8.2 figure. The arm config jsons confirm the applied env: `HYDRAGEN_V2_RES_VERIFY: "1"`→`"2"` present on both arms, no async keys.

### Gate table (the §331 frozen gates, verbatim clauses)

| clause | gate | keep OFF | keep 4086 | verdict |
|---|---|---|---|---|
| expert-cache VRAM hit rate at C1 on waves 1+4 | >= 85% (control 58.6-59.2%) | 59.52% | 56.41% | both FAIL |
| residency swap churn over waves 1+4 | <= 127,645 MiB copy | 261,851.2 MiB | 209,237.4 MiB | both FAIL (keep-ON -20.1%) |
| C1 decode | >= 54.45 tok/s | 32.1 | 31.6 | both FAIL |
| C4 T=4 mean | <= 45 ms | 74.92 ms/window host | 78.25 ms/window host | both FAIL |
| C4 decode | >= 72 tok/s | 19.6 | 21.7 | both FAIL |
| C4 fleet | >= 75 tok/s | 22.2 | 25.1 | both FAIL |
| per-request `time_in_gaps` (user-perceived, BINDING) | < 12% | 43.12% | 35.45% | both FAIL |
| wall-level `time_in_gaps` (informational) | — | 10.92% ALL / 0.00% w4 | 11.05% ALL / 0.00% w4 | informational |
| PRIME prefill | >= 1,900 tps | 1109.5 | 1177.4 | both FAIL |

### Invariants

| invariant | gate | keep OFF | keep 4086 | verdict |
|---|---|---|---|---|
| canary | 5/5 | 5/5 | **4/5** | keep-ON FAILS the count (see below) |
| `HYDRAGEN_V2_RES_VERIFY` slot checksum | 0 mismatches | 284 checked, 0 MISMATCH, 40 skipped | 318 checked, 0 MISMATCH, 2 skipped | PASS both (co-mandatory, ruling 3) |
| fill | 1.000 | 1.00 | 1.00 | PASS |
| runner `failed` | 0 | 0 | 0 | PASS |
| cross_leaks | 0 | 0 | 0 | PASS |
| leaks (census) | 0 | 0 | 0 | PASS |
| #2065 signature | 0 | 0 | 0 | PASS |
| spin_wait_nodes | 0 | 0 | 0 | PASS |
| refused / split_violations / batch-admission-failed / OVERLOADED | 0 | 0 | 0 | PASS |
| live slots | >= 3,200 | 3792 | 3792 | PASS |
| VRAM | <= 960 MiB C4 headroom | tier 6314 MiB geometry unchanged; dmon max `fb` 11,637 MiB | same geometry; dmon max `fb` 11,723 MiB | as §330c |
| `STRATA_WINDOW_MAX_T` | 16 | 16 | 16 | PASS |
| zero `strata_engine` link | — | no such lib in build-331m, `ldd` clean | same binary | PASS |
| `build-303`, `~/g9/opt298/` read-only | — | 0 files newer than 2026-12-04 on both | same | PASS |

### Verbatim bench and engine lines

keep OFF (`v2-331m-keep0`):
```
PRIME prompt_tokens=16763 ttft_ms=15109.0 prefill_tps=1109.5 err=None
WAVE C=1 wall=78.0s comp=2048 prompt=81488 new=23597 reuse=71.0% fleet=26.3 dec=32.1 perstream=32.1 ttftT1=2108/2108 ttftT234=3829/4664 itl=28.6/59.5 fill=1.00 errs=0
WAVE C=4 wall=368.9s comp=8192 prompt=328457 new=96003 reuse=70.8% fleet=22.2 dec=19.6 perstream=7.8 ttftT1=41743/57343 ttftT234=18089/37051 itl=77.7/152.1 fill=1.00 errs=0
CANARY 5/5 cross_leaks=0 | peak RSS 0 MiB
v2 serve census: windows 4165 rows 10942 mean 51.27 ms/window requests 23 refused 0 spin_wait_nodes 0 split_violations 0 leaks 0
v2 serve expert: hit 3125832 look 5252160 rate 59.52% hit_layers 187961 started 187960 overlapped 13619 | pool 134009.4 ms over 525216 calls (0.255 ms/call) gpu_hit 16419.8 ms | residency epochs 162 swaps 159415 copy 261851.2 MiB counts window 104638 bulk 116 (rank window) | pcie entries 0 groups 0
residency pass: epochs 162 swaps 159415 copy_mb 261851 | host ms decide 53.5 warm 0.0 stage 18024.6 issue 752.1 sync 186.0 total 19016.3 | per-epoch 117.38 ms (cadence 32 windows)
residency verify: device read-backs checked 284 MISMATCH 0 skipped 40 (budget 2 per epoch)
v2 tele T=1 n=2052 host 30.38 gpu 30.50 pool 13.50 ms/window
v2 tele T=4 n=1930 host 74.92 gpu 74.88 pool 48.28 ms/window
bulk: released expert tier (6316 MiB -> 0 MiB, 0 slots kept) in 234.4 ms; card free 465 -> 5893 MiB  (keep ask 0 MiB, pass need 3810 MiB, room 0 MiB)
bulk: restored expert tier: 3314/3792 live slots (5378 MiB), 2898 resident in 470.4 ms (grow 139.0 + refill 331.4); card free 5893 -> 513 MiB
  wave ALL n=20 gap_ms=479534 span_s=1176.0 time_in_gaps_per_request=40.78% wall_span_s=469.8 time_in_gaps_wall=10.92% requests_with_a_gap=15
  wave 4  n=16 gap_ms=479534 span_s=1112.1 time_in_gaps_per_request=43.12% wall_span_s=354.6 time_in_gaps_wall=0.00% requests_with_a_gap=15
```

keep 4086 (`v2-331m-keep4086`):
```
PRIME prompt_tokens=16763 ttft_ms=14237.0 prefill_tps=1177.4 err=None
WAVE C=1 wall=76.5s comp=2048 prompt=81474 new=23607 reuse=71.0% fleet=26.8 dec=31.6 perstream=31.6 ttftT1=2108/2108 ttftT234=3208/3559 itl=28.1/54.5 fill=1.00 errs=0
WAVE C=4 wall=326.6s comp=8192 prompt=326428 new=95064 reuse=70.9% fleet=25.1 dec=21.7 perstream=8.5 ttftT1=39903/54819 ttftT234=6374/21628 itl=79.5/150.4 fill=1.00 errs=0
CANARY 4/5 cross_leaks=0 | peak RSS 0 MiB
v2 serve census: windows 4179 rows 11015 mean 53.32 ms/window requests 23 refused 0 spin_wait_nodes 0 split_violations 0 leaks 0
v2 serve expert: hit 2982262 look 5287200 rate 56.41% hit_layers 188713 started 188712 overlapped 10794 | pool 142983.3 ms over 528720 calls (0.270 ms/call) gpu_hit 16112.1 ms | residency epochs 160 swaps 125320 copy 209237.4 MiB counts window 87358 bulk 27 (rank window) | pcie entries 0 groups 0
residency pass: epochs 160 swaps 125320 copy_mb 209237 | host ms decide 54.3 warm 0.0 stage 14386.3 issue 616.0 sync 156.6 total 15213.1 | per-epoch 95.08 ms (cadence 32 windows)
residency verify: device read-backs checked 318 MISMATCH 0 skipped 2 (budget 2 per epoch)
v2 tele T=1 n=2052 host 30.88 gpu 30.87 pool 13.81 ms/window
v2 tele T=4 n=1900 host 78.25 gpu 78.07 pool 51.41 ms/window
bulk: released expert tier (5380 MiB -> 3666 MiB, 2407 slots kept) in 75.3 ms; card free 513 -> 2227 MiB  (keep ask 4086 MiB, pass need 1714 MiB, room 3666 MiB)
bulk: restored expert tier: 3314/3792 live slots (5378 MiB), 2911 resident in 164.6 ms (grow 44.0 + refill 120.6); card free 2227 -> 513 MiB
  wave ALL n=20 gap_ms=365918 span_s=1096.9 time_in_gaps_per_request=33.36% wall_span_s=426.0 time_in_gaps_wall=11.05% requests_with_a_gap=15
  wave 4  n=16 gap_ms=365918 span_s=1032.1 time_in_gaps_per_request=35.45% wall_span_s=314.1 time_in_gaps_wall=0.00% requests_with_a_gap=15
```

**Keep behavior at serve shape (the `d6f8925` law, first serve-shape measurement).** With the ask armed, the release keeps a warm leading slice instead of dropping the tier to zero: 20 release events, slots kept ranging 792-2617 (mode 2617), release 75.3 ms against 234-294 ms when everything is dropped, and the restore costs 164.6 ms (grow 44.0 + refill 120.6) against 470.4 ms (grow 139.0 + refill 331.4) with keep off. The full tier transition at serve shape therefore goes from ~705 ms to ~240 ms, the serve-shape analogue of the §329e core_test transition 454 → 63 ms. The refill half is non-zero on the keep arm, which is the `fde78057` fix doing its job: the kept slice stays resident (2911 resident) and only the regrown range is refilled.

**Mechanism deltas keep OFF → keep 4086.** window mean 51.27 → 53.32 ms, hit rate 59.52% → 56.41% (down 3.1 points), pool 0.255 → 0.270 ms/call, swaps 159,415 → 125,320, copy 261,851.2 → 209,237.4 MiB, epoch pass 117.38 → 95.08 ms/epoch, `bulk` swap counts 116 → 27, T=1 host 30.38 → 30.88 ms, T=4 host 74.92 → 78.25 ms, C4 wall 368.9 → 326.6 s (-11.5%), C4 fleet 22.2 → 25.1 (+13.1%), C4 dec 19.6 → 21.7 (+10.7%), C4 first-token p50/p95 18089/37051 → 6374/21628 ms, per-request gaps 43.12% → 35.45%, PRIME 1109.5 → 1177.4 (+6.1%), C1 dec 32.1 → 31.6 (down, within run spread).

**Anomaly verdict (dispatch item 5).** The C4 8.2 anomaly does **not** close with refill present. keep-ON C4 `perstream` here is **8.5** against the arm (b) serve keep-without-refill **8.2** (`v2-329b-coal400`: `dec=21.7 perstream=8.2`, keep ask 4086 MiB, 2617 slots kept) — a 3.7% difference, inside the same-rig wave-4 spread. And keep-OFF on the same binary gives `perstream=7.8`. So at serve shape the C4 per-stream figure sits at 7.8-8.5 tok/s whether the keep is armed and whether the refill is correct; the 8.2 was never a refill defect showing up as a decode rate. The refill defect is visible where it actually lives — the tier transition (refill 120.6 ms with keep vs 331.4 ms without, and the §329i core_test pair 25.7 / 24.4 tok/s on the single-fixture shape) — and the §329i core_test numbers do not transfer to serve C4. What keep-ON does buy at serve shape is C4 wall -11.5%, fleet +13.1%, first-token latency 2.8× better and per-request gaps -7.7 points, at the cost of a 3.1-point hit-rate loss and a slightly worse window mean.

**Canary 4/5 on the keep arm, and why it is not an integrity signal.** The miss is `c1_a0` turn 4: the response is coherent (`uniq_word_ratio` 0.679, only 2 repeated trigrams, no template-token loop) but it writes the agent id `c1_a0` where the canary token `AGENT_CANARY_c1_a0_d8aa` belongs, and the same agent also skipped the token at turns 1 and 3 on that arm. `cross_leaks 0`, `leak_detail []`, and 318 device-slot read-backs with 0 mismatches. Per §331 ruling 3 the canary is failure-informative and the checksum is load-bearing; the checksum is clean. Worth noting in the other direction: the keep arm's C4 turn-4 outputs are markedly less degenerate than the keep-off arm's (`uniq_word_ratio` 0.679/0.308/0.188/0.085/0.207 vs 0.273/0.144/0.151/0.165/0.144, with keep-off showing 88-repetition template-token loops on `c4_a0`), which is consistent with the keep arm's better C4 latency rather than with a weight-integrity difference.

**Comparators named.** §330c control (keep off, pre-merge bytes): C1 33.7, PRIME 1107.7, hit 59.23%, copy 251,271.7 MiB, window 52.18 ms, canary 5/5 — this board's keep-OFF arm reproduces it within run spread (C1 32.1, PRIME 1109.5, hit 59.52%, copy 261,851.2 MiB, window 51.27 ms), so the merge itself moved nothing at keep off. §328d banked: C1 35.3, C4 19.2, fleet 23.1, epochs 159 swaps 146,022 copy 240,341.3 MiB. §329e core_test keep: transition 454 → 63 ms, C4 turn -9.8%.

**§331 precondition statement.** Measured by this pair: all seven §331 throughput/churn gate clauses on merged bytes in both keep shapes, plus every listed invariant, plus the keep law's serve-shape behavior and the 8.2 anomaly verdict. **Not** measured here, and still open before any §331 arm can be judged: the pinned residency diff itself — `--expert-profile` warm start at serve shape (the boards load the learned profile but the §331 method's claim is about the frozen v0a-v3 warm-start + `--adapt-every 1 --adapt-decay 0.97` incremental-swap regime, which v2 does not implement), exponential decay vs raw histogram ranking, the swap budget / churn control lever, and global vs per-layer slot policy. Track B's arm (b) coalescing is stripped and unmeasured. Nothing in this addendum is an arm result; it is the baseline the arms will be scored against, and on this baseline every §331 throughput clause FAILs.

**Extraction sources.** The structured close tables (`v2 serve census:`, `v2 serve expert:`, `residency pass:`, `residency verify:`) and `v2 tele` lines in `/var/tmp/opt328/logs/strata-v2-331m-{keep0,keep4086}-fix.log`; the bench driver's own close lines in `/var/tmp/opt328/v2-331m-{keep0,keep4086}-agfix.out`; the canary json `/var/tmp/opt328/v2-331m-{keep0,keep4086}-agfix.json`; the trace jsonl through `/var/tmp/opt329a/gaps330.py` (both `time_in_gaps` forms) and `/var/tmp/opt329a/texts330.py`; the arm config jsons for the env actually applied; `dmon-*.log` for the `fb` column. Harvest: `/var/tmp/opt331/harvest-331m.txt`, runner status `/var/tmp/opt331/status-331m-boards.txt`, units `/var/tmp/opt331/status-331m-units.txt`. The `epoch cache:` banner was read only as the engagement check, never as a measurement source.

<!-- entry:end -->

---

[Jump to latest (§598)](page-01.md#entry-598) · [Switch to Oldest first](../chronological/page-01.md) · [Interactive Viewer](../index.html) · [Index](../../CHANGES.md)  
[« First](page-01.md) · [‹ Prev](page-12.md) · **Page 13 of 13** · Next › · Last »
