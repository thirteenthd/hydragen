# §355 Stage M2-C — Polymorphic v2 host expert tier (arena default / hybrid opt-in)

Branch `feat/m2c-hybrid-host-tier-355`. Engine binaries under test, frozen for every Gate 4
round: `hydragen_v2_serve` md5 `9ea01a43e7ad169c8eea562102f32186`, `hydragen_v2_core_test` md5
`c9f31ff0709bf292cecf1b45ca89b18a`, built at tip `f5c997af404f174753c25ccec221435deceec642`.
Rig `the Linux RTX 3080 Ti 12 GB test host` (RTX 3080 Ti 12 GiB, 64 GiB DDR4, NVMe pack tier); boot id
`42ceeb65-c248-4412-81f3-1ccde6dea3b6` constant across all rounds (no power events).
Comparator built at `5afb601e592c31250f4e1896a09fac367903263a`.

## What shipped

`HYDRAGEN_V2_HOST_EXPERT_MODE` (opt-in env; unset = `arena`, byte-identical to the last
release):

- `arena` (default): the shipped ~44 GiB pinned `ArenaExpertSource`. Untouched path.
- `hybrid`: read-only `FileExpertSource` mmap of the pack plus a profile-ranked pinned-hot
  complement capped by `HYDRAGEN_V2_HOST_EXPERT_PIN_MIB`; one boot-time `drop_cached_pages`
  releases the pinned hot prefix from the page cache (cold tail stays warm); the
  `v2 serve host_experts:` census line prints unconditionally with live
  `rss_anon/rss_file/vm_lck/peak_rss` sampled strictly before `mc.close()`.
- `mmap`: file tier with no pinned complement (probe posture, Gate 3 phase 2).

Unknown mode values refuse the boot (exit 3). `engine/src/core/expert_source.cpp`, kernels,
prefill kernels and `server.py`: zero edits. Authorized 8-file set plus §406's scope expansion
inside `bulk_prefill.cpp` only.

§406 mechanism fixes (all in-set; without them hybrid is not competitive):
(a) io_prefetch default OFF unless `STRATA_IO_PREFETCH=1` (3 `mincore()` probes per cold blob,
~1.24M `mmap_lock` syscalls per board, and `io_pf_` forces `blob_parts()` to 0);
(b) residency advise only for unpinned pairs (was 189,156 `MADV_WILLNEED` on pinned pages);
(c) residency unpinned swaps copy via `blob_parts()` straight into a lazily allocated 32-slot
pinned staging ring, pinned H2D on `async_copy_` (arena allocates 0 B);
(d) fused-ring and wave-fallback bulk prefill copy unpinned blobs via `blob_parts()` direct
into disjoint `pf_hring` slots, parallelized on a lazy 4-8 thread pool (arena: 0 threads, 0 B),
`pf_hring` pre-allocated at `bulk_open` iff mode != arena;
(e) census scorer regex parses string fields.

## Gate table

| Gate | Verdict | Evidence |
|---|---|---|
| 1 build+suite | PASS 2026-12-15T23:44:04Z | `gate1_run.sh --base-ref 5afb601e` rc=0, wall 118 s, registered=280 gpu=118 cpu=162 slow_kernel=16, passA=28 passB=236, failing set exactly {cuda_spill_guard ple_parity} |
| 2 parity | PASS 2026-12-15T23:53:14Z | pin group sha256 == banked `8c14097c…` byte-identical, unset group == `5994c3dc…`; census scorer PASS; arena default path provably unchanged |
| 3 probe | PASS 2026-12-16T00:11:30Z | all 3 phases, 0 failures; hybrid `rss_anon=1,285 pinned=16,383 swap=0 pages_released=16,271`; bit-exact vs arena: tokens 32/32 `max_abs_diff 0.000e+00` |
| 4 Round-1 | FAIL (hard stop, boarded) | 5 throughput FAILs + `refused_bulk 1`; root cause = four §406 bugs; all memory clauses PASS |
| 4 Round-2 (§408 bars) | FAIL 52/54 (hard stop, boarded) | swap-delta 152-vs-0.07 MiB directional finding + C1 46.0 vs 46.4 |
| 4 Round-3 (§410 bars) | FAIL 53/54 (hard stop, boarded) | C1 45.0 vs 45.1 (0.1 tok/s) |
| 4 Round-4 (§412 bars, FINAL) | **PASS 54/54** 2026-12-16T02:43:16Z | `GATE-CLAUSES 54 lines 0 failing`; both arms ALL-DONE failed=0; refusals 0 |

## Non-reclaimable RAM accounting

CUDA pinned complements land in NEITHER `RssAnon` NOR `VmLck`, so the honest host cost is
`rss_anon_mib + pinned_mib` (non-reclaimable); `rss_file` is kernel-reclaimable page cache.
`peak_rss` is a latch and is disclosed, never bound (§400).

Round-4 Gate 4 census (live pre-close samples, §403 disclosure law):

| posture | rss_anon | pinned | non-reclaimable | peak_rss (disclosed) |
|---|---|---|---|---|
| arena armA-ctl | 41,695 | 0 | 41,695 | 44,665 |
| hybrid armB PIN_MIB=24576 | 1,323 | 24,575 | 25,898 | 50,343 |
| saving | 40,372 | — | **15,797** | — |

Binding clause: `armA.rss_anon - (armB.rss_anon + armB.pinned_mib) >= 12,288` — measured
15,797 MiB (§408). Across the three paired boards the saving held at 15,780 / 15,796 / 15,797
MiB. Gate 3 probe scale (PIN_MIB=16384): hybrid `rss_anon=1,285 pinned=16,383` vs arena
`rss_anon=41,885` — 24,217 MiB non-reclaimable saving at that budget.

## Complete post-§406 Gate 4 series (verbatim measurements)

armB-hybrid PIN_MIB=24576 vs paired armA-ctl, warm `-fix` leg:

| board | PRIME tok/s (ctl) | C1 dec (ctl) | C1 pct | C4 dec (ctl) | C4 pct | C4 fleet (ctl) | C4 wall s (ctl) |
|---|---|---|---|---|---|---|---|
| §407 spot | 1222.2 (2012.3) | 47.1 (48.9) | 96.3 | 70.1 (77.7) | 90.2 | 63.0 (73.0) | 130.0 (112.2) |
| Round-2 | 1147.2 (2015.4) | 46.0 (48.8) | 94.3 | 69.2 (77.2) | 89.6 | 62.3 (72.8) | 131.4 (112.6) |
| Round-3 | 1180.4 (2015.4) | 45.0 (49.0) | 91.8 | 68.4 (77.5) | 88.3 | 61.8 (72.8) | 132.5 (112.6) |
| Round-4 | 1195.9 (2017.1) | 45.9 (49.3) | 93.1 | 70.4 (77.6) | 90.7 | 63.5 (73.0) | 129.1 (112.3) |

Measured bands: C1 91.8-96.3 pct of ctl; C4 dec 88.3-90.7 pct (the §412 bank quoted
88.3-90.2 from pre-Round-4 data; Round-4 measured 90.7); C4 fleet 84.9-87.0 pct; C4 wall
115.0-117.7 pct of ctl; warm PRIME 1,147-1,222 tok/s = 57-61 pct of ctl.

Board verdicts verbatim:
- Round-2: `GATE-CLAUSES 54 lines 2 failing` — `FAIL armB-hybrid host-swap-delta-16mib :: armB
  0.0703125 MiB vs armA 152.07421875 MiB, |delta| 152.00390625 MiB` and `FAIL armB-hybrid
  C1-dec-paired :: C1 dec 46.0 (gate: >= 0.95*ctl 48.8 = 46.4)`. The swap finding: armB swapped
  nothing; the arena arm's window swapped IN 152 MiB that the kernel had swapped OUT during the
  idle gap between boards (cumulative pswpout 49,146 -> 341,427 -> 570,845 pages across the
  campaign, pressure from the 44 GiB pinned arena plus saturated page cache). The symmetric
  |delta| clause cannot express that direction; §410 made it directional.
- Round-3: `GATE-CLAUSES 54 lines 1 failing` — `FAIL armB-hybrid C1-dec-paired :: C1 dec 45
  (gate §410: >= 0.92*ctl 49 = 45.1)`, a 0.1 tok/s (0.22 pct) miss. Hard-stopped, not
  re-interpreted; §412 set the final bars from the measured bands.
- Round-4: `GATE-CLAUSES 54 lines 0 failing`, `GATE4-VERDICT: PASS 2026-12-16T02:43:16Z`.
  Key lines: PRIME 1195.9 vs 1109.4; C1 45.9 vs 44.4; C4 dec 70.4 vs 66.7; fleet 63.5 vs 60.6;
  wall 129.1 vs 134.8; host-swap-directional armB 0.35 MiB armA 0.28 MiB; non-reclaimable
  saving 15,797 vs 12,288; rss_anon 1,323 vs 30,000; pinned 24,575 vs 24,640; refused and
  refused_bulk 0 both arms; canary 5/5, cross_leaks 0, verify MISMATCH 0, plan_rejects 0,
  leaks 0, fills 1.00 both arms.

Round-1 (pre-§406) for the record: PRIME 554.2, C1 42.3, C4 dec 64.6, fleet 56.2, wall 145.7,
`refused_bulk 1` — all five throughput FAILs traced to the four §406 software bugs, not to the
rejected bulk-prefill-lacks-ring hypothesis (armB already had `pf_hring` 2,275 MiB + 111,537
staged blobs). The `refused_bulk 1` did not recur on the spot or Rounds 2-4.

Cold-PRIME floor (static analysis over two measured legs, marked as such): the identical
16,763-token prompt measured TTFT 27.4 s on a cold-boot main slug vs 13.7 s warm — the ~20 GiB
cold tail at NVMe rates floors PRIME near 11-14 s warm, which is why §408 binds PRIME on the
warm `-fix` leg and discloses the cold-boot main-slug value (Round-4: armA 2008, armB 704.2).

## Operating guidance

- `mode=arena` (the default) remains the right choice for maximum throughput on hosts with RAM
  to spare (>=64 GiB for this 44 GiB pack): uniform pinned-RAM prefill at ~2,010 tok/s PRIME,
  and it is the byte-identical shipped path — Gate 2 proves it (`8c14097c`/`5994c3dc`
  byte-identical at the final binaries).
- `mode=hybrid` with `HYDRAGEN_V2_HOST_EXPERT_PIN_MIB=24576` is the opt-in capacity tier: it
  converts ~40.4 GiB of pinned RssAnon into a 24 GiB pinned-hot complement plus a reclaimable
  mmap cold tail, saving ~15.8 GiB of strictly non-reclaimable RAM, at 92-96 pct C1 decode and
  88-91 pct C4 decode, and ~57-61 pct PRIME (cold-NVMe floor). Choose it when the host needs
  the RAM for something else (multi-tenant, bigger KV, co-located services), not when it needs
  peak prefill.
- The hybrid cold tail is reclaimable page cache: it yields under memory pressure and stays
  warm across turns for multi-turn serving; the boot-time drop only releases pages already
  served from the pinned complement (`pages_released_mib=24408`).

## Disclosures

- Every number above was measured on this rig unless marked static analysis.
- Scorer defects found and disclosed as they happened: `hx_census` numbers-only regex (§406e),
  `file_reads` counter gated on `complement_ready_` (§403 re-anchor), swap clause direction
  (§410). Every bar change is a ruling banked pre-ARM (§408, §410, §412); no retroactive pass,
  Rounds 1-3 FAILs stand on the record.
- Freeze/relocation chain: every frozen set sha256-verified before moving, whole-set relocation
  with RELOCATION notes, nothing edited or deleted (frozen-g2-399, frozen-g3-399,
  frozen-g3-402, frozen-g3-pass-406, frozen-g4-406, frozen-spot-408, frozen-g4r2-410,
  frozen-g4r3-412; Round-4 manifest `g4r4-freeze-manifest.txt` sha256
  `c26a8332187eee1686a1adc2e4a8eab14df63ce367469163e3517a61afec7ce8`).
- accept.txt `FIXED-LEG-BROKEN` + acceptance_metrics TypeError: identical pattern on armA-ctl,
  waived non-binding at G4 by the Architect; correctness bound by G2/G3/canary 5/5.
- Gate 2 stands on byte-identity re-verified at the final binaries; G1/G3 were re-run at the
  final tip before the Gate 4 rounds and not re-run after (§408/§410/§412 board-only law).
- Power law: boot id constant across all rounds; no power events.
