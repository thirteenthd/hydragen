# M9-B BasinKV / State-IO — Phase 1 report (baseline + repro census)

Lane `feat/m9b-basinkv-v020-374` @ `b076e9790936b353930c0c480be6eb35409dd1b5` (main tip; the M9-A
correctness chain). Rig `the Linux RTX 3080 Ti 12 GB test host` (RTX 3080 Ti 12 GB). Phase scope: H0 build, G1/G2
gates, B0 baseline table, and the R1–R4 repro/measure census that decides what B1–B4 must actually
add. **No engine code was written in this phase.** All log artifacts live on the Linux RTX 3080 Ti 12 GB test host under
`/var/tmp/m9b-logs/live1/` (MD5S.txt append-only; per-stage logs `stage-N-*.log`; per-boot
`logs/<boot>.eng.log` / `.boot.log`; board banks `logs/board-<plan>.json`; G2 bank
`logs/parity-m9b-t16q.json`).

## 0. Ceremony (as executed)

- `bench.lock` holder `m9b-phase1`, taken by the phase master (`m9b_master.sh`, one detached
  single-process driver) and held across the whole phase; every stage re-checks the boot-id pin
  `ea653ca2-4f60-4d21-9244-87ba70c4d001` before running, and every quiesce/clamp gate re-checks it.
- Clamp proof read-only via `/var/tmp/opt365/g365_clamp.sh` before every boot (banked
  `logs/clamp-*.txt`); `nvidia-smi -pl/-lgc` never invoked by this campaign.
- Census only via `/var/tmp/m9b-logs/live1/m9b_census.sh` (`pgrep -cx hydragen_serve`,
  `pgrep -cf 'serve/server[.]py'` — no self-match).
- Teardown per boot via the `m9a2_stop.sh`-pattern clone `m9b_stop.sh` (copied into the m9b log dir
  per the dispatch); pre-boot port-8181-free check inside the board (fail-fast names the cause).
- All harness python under `~/hydragen-live-venv/bin/python` (regex module law).
- Harness clones carry complete NAMED-CHANGES headers (m9b_quiesce.sh, m9b_stop.sh, m9b_build.sh,
  m9b_stage1_g1.sh, m9b_g2.py, m9b_board.py). Disclosed fixes vs the cloned lineage are in §8.

## 1. H0 build (STEP 1)

Fresh tree `/var/tmp/hydragen-m9b` from the Windows worktree bundle (`m9b-lane.bundle`, prerequisite
`664e667f`), fetched into `~/hydragen-sync180` then cloned at the exact tip.

- tip `b076e9790936b353930c0c480be6eb35409dd1b5`, tree `b361cc067a82d7e0281c64a8c7d7350709ed341b`
  — byte-identical tree to the M9-A correctness lane tip `222c9bee` (verified on both hosts:
  `git rev-parse '222c9bee^{tree}'` == `git rev-parse 'b076e979^{tree}'` == the Linux RTX 3080 Ti 12 GB test host tree).
- configure: the dispatch flag record verbatim (cmake from
  `~/hydragen-experimental/.venv-build/lib/python3.14/site-packages/cmake/data/bin/cmake`, nvcc
  `/usr/local/cuda-13.1/bin/nvcc`, the ten `-D` flags) plus the two banked toolchain pins the
  canonical lineage always carried (`-DCMAKE_CUDA_COMPILER=…nvcc`, `-DCMAKE_CUDA_ARCHITECTURES=86-real`)
  — disclosed so the CMakeCache diff against the certified tree stays clean.
- `STRATA_WINDOW_MAX_T:STRING=16` asserted in CMakeCache (§527 breaker armed).
- CMakeCache diff vs `/var/tmp/hydragen-m9a-corr/build-m9acorr-tests/CMakeCache.txt`: 72-line file,
  **18 changed lines, all path relocations** (`hydragen-m9a-corr` -> `hydragen-m9b`); zero option
  deltas (`ALL-DELTAS-PATH-RELOCATIONS-ONLY`). Banked at
  `cmakecache-diff-build-m9b-tests-vs-m9acorr.txt`.
- full `ninja` clean. MD5S.txt (new file, append-only, tag `M9B b076e979`):
  - `hydragen_serve` md5 `361bc1e207a967c35ff017d74ec7424d` sha256 `5ffbed99d24415f438b2b44498c85725b497fd7e0e126254415d6d4fd13657dc`
  - `hydragen_v2_core_test` md5 `567f0daf5a6efa6fc397c780cfdb34a8` sha256 `6e5e78aea3834d57a2a892275d14a13cb1153b8375a96ff71ff034931dd6befb`
- Disclosed: these hashes differ from the m9acorr binaries (`03eb36fa…` / `58e8d0d2…`) despite the
  identical source tree — the build-dir path is embedded in the binaries. Output equivalence is what
  the gates prove, and G2 pins it against the §462 banks (§2.2).

## 2. Gates (STEP 2)

### 2.1 G1 — verbatim

```
GATE1 labels: registered=280 gpu=118 cpu=162 slow_kernel=16 gpu_and_cpu=0 unlabeled=0
GATE1 schedule: serial=44 parallel=236 serial_and_parallel=0 unscheduled=0
GATE1 diff: 10 file(s) changed vs 664e667f; production trigger: none
GATE1 pass A: ctest -L serial -LE slow_kernel -j 1 (fast path: no production kernel/prefill change since 664e667f)
GATE1 pass B: ctest -L parallel -j 8
GATE1 failing names: cuda_spill_guard ple_parity 
GATE1 wall: passA=44s passB=90s total=134s
GATE1 PASS: partition gpu^cpu=280, failing set exactly {cuda_spill_guard ple_parity }
GATE1 RC=0
```

`hydragen_v2_core_test --unit` twice with all `HG_`/`HYDRAGEN_V2_`/`STRATA_` names unset:
`unit rc r1=0 r2=0`, `unit rep-diff 0 OK`, `== unit: PASS (0 failures) ==` x2; the
`[m9a_agi_gather_hygiene]` arm ran (it is on main via the M9-A chain).

### 2.2 G2 — verbatim

8/8 legs on `hydragen_serve` md5 `361bc1e207a967c35ff017d74ec7424d` (md5 identical before and after
every leg), `VERDICT: PASS`, `DONE-M9B-G2`, master `STAGE-3-OK` at 2026-12-20T11:20:49Z. Bank file
`logs/parity-m9b-t16q.json`.

| leg | sha256_T | n_T | prompts | nan | verdict |
|---|---|---|---|---|---|
| bx_pin-r1 / bx_pin-r2 | `8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d` | 128 | 4/4 | 0 | r1==r2 PASS, bank PASS |
| bx_up-r1 / bx_up-r2 | `5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae` | 128 | 4/4 | 0 | r1==r2 PASS, bank PASS |
| bl_pin-r1 / bl_pin-r2 | `8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d` | 128 | 4/4 | 0 | r1==r2 PASS, bank PASS |
| bl_up-r1 / bl_up-r2 | `5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae` | 128 | 4/4 | 0 | r1==r2 PASS, bank PASS |

Per-leg posture line (all 8): `hydragen serve: HydraGen engine=0.1.1 posture batch_auto=0
pingpong=0 state_io=0 basinkv=0 host_experts=arena coalesce_prefill=0 draft_mode=none spec_pilot=0`.
Per-leg census clauses: `coalesce bco_cmds 0`, `pingpong on=0`, `state_io on=0`, `basinkv on=0`
(all zero on every leg); engine census `refused 0 spin_wait_nodes 0 split_violations 0 leaks 0` on
every leg. Deprecation-warn map matched the banked per-arm expectation on every leg (four legacy
spellings warn=1 on `bl_*` and 0 on `bx_*`; the three C2 names 1; `STRATA_ROUTE_PRIOR` 1 on `_pin`
0 on `_up`; only other name `STRATA_PF_FUSED` at 1, from the arm config env).

## 3. B0 baseline table (STEP 3)

Shipped posture (`HG_RES_ASYNC=1` default, opt328 arm config args/env verbatim), binary md5
`361bc1e207a967c35ff017d74ec7424d` stable across all legs, clamp proof + quiesce before every boot,
`VERDICT: PASS` / `DONE-M9B-BOARD-B0PERF` at 2026-12-20T11:46:01Z. Bank `logs/board-b0perf.json`.

| boot | PRIME 16,763 tok prefill | PRIME TTFT | bench C=1 wall | TTFT p50 C1 | bench C=4 wall | TTFT p50 C4 | census refused/sla/vram/bulk | leaks/spin/split |
|---|---|---|---|---|---|---|---|---|
| p0 | 1966.4 tok/s | 8525 ms | 27.44 s | 1787 ms | 67.81 s | 5421 ms | 0/0/0/0 | 0/0/0 |
| p0b | 1971.8 | 8501 | 25.19 | 1784 | 67.30 | 5411 | 0/0/0/0 | 0/0/0 |
| p0c | 1974.7 | 8489 | 26.85 | 1782 | 68.39 | 5414 | 0/0/0/0 | 0/0/0 |
| median | **1971.8** | **8501** | 26.85 | 1784 | 67.81 | 5414 | — | — |

- Needles (p0): **12/12** structural (18k/32k/64k/128k x depths 10/50/90, grading law: needle FOUND
  per prompt under shipped async=1).
- Bench canary (p0): `CANARY 5/5 cross_leaks=0`.
- C=4 sustained aggregate tok/s, 3 reps on p0: 67.72 / 75.96 / 76.58 — **rep spread 8.86 tok/s
  (11.6 pct)**, recorded explicitly per the §548 law; the shipped async posture is a timing lottery
  and single-rep C4 numbers are not comparable across boots.
- VRAM peak (p0 sampler, 2 s cadence): **11,643 MiB**.
- Prefix census: hits 47 / 21 / 21, saves 201 / 101 / 106.
- Disclosed baseline drift vs the M9-A B0 table (same box, same arm config): PRIME median 1971.8 vs
  2010.8 (-1.9 pct) and TTFT p50 C1 1782-1787 vs 1340-1515 ms. The M9-A table ran on the
  `5237ee81` tree (main+D0+D7); this lane's tree `b076e979` carries D0 + the ITEM 1c test commits
  and NOT the D7 banner sweep — `git diff 5237ee81 b076e979` shows production deltas in
  `composition.cpp`, `v2_kernels.cu`, `hydragen_serve.cpp`. Not chased (perf legs, async=1, and the
  C4 rep spread above already shows +-12 pct run-to-run); recorded so B1-B4 deltas are measured
  against THIS table, not the M9-A one.

Parity leg (grading law: `HG_RES_ASYNC=0`, G2 fixture 4 x 8,192-token equal prompts, greedy,
max_new 32): boots `z0` and `z0b` byte-identical —

```
self-reproduction z0==z0b: PASS
NEW-B0-PARITY-BANK ecf23bde38df9086eb6d3f1d4b098ecec6a4044272bb226ae762936d1efb564f
```

This sha256 (over the four greedy replies, `logs/z0.greedy.txt` / `z0b.greedy.txt`) is the NEW B0
parity bank seed for this lane. `VERDICT: PASS` / `DONE-M9B-BOARD-B0PARITY` at 11:53:54Z.

## 4. R1 — BasinKV today: what the shipped arena actually does (STEP 4, item 2)

Static evidence from `b076e979` (file:line):

- `HG_BASINKV` **defaults ON** on this branch (`hg_env.hpp:128`:
  `hg_basinkv_on() { return hg_env_bool("HG_BASINKV", true); }`); the shipped arm is
  `host_mib=2048 hot_tok=16384 spill_after=24576` (`hydragen_serve.cpp:4447-4465`).
- The arena is a **fixed pool of host slots, one slot per logical page per stream**
  (`basin_kv.hpp:42-120`): `alloc()` pops a free slot and returns -1 when the pool is empty;
  `release()` returns it; `held_` is a per-slot refcount byte, not a content key. There is **no
  page-key/content parameter anywhere in the API** — `copy_page_from_kv(kv, pages, h, s, err)`
  copies that stream's VRAM page into that stream's slot. Two streams holding identical pages get
  two host copies. **Content-addressed refcounted sharing is NOT shipped.**
- The census (`basin_kv.hpp:44-56`, printed at exit by `hydragen_serve.cpp:5048-5060`) exposes
  `on host_budget_bytes max_pages streams_spilled pages_spilled bytes_d2h in_use peak_host_bytes
  peak_kv_chunks chunk_bytes leaks` — **no hit counter and no duplicate-D2H counter exist**, so the
  dispatch's "record hit/duplicate-D2H counts if the census exposes them" resolves to: the census
  does not expose them. The duplicate-D2H quantity is nevertheless derivable for the shared-prefix
  fixture: 4 streams x the same page set => `pages_spilled` counts each copy, and the ideal
  shared-arena figure is (pages per stream), so the duplicate factor is measurable from
  `pages_spilled / (per-stream pages)`.
- Spill band law (`hydragen_serve.cpp:862-894`): pages outside the newest `HOT_TOKENS=16,384` move
  only once the stream is past `SPILL_AFTER=24,576` (or the card is under 768 MiB free); arena-full
  stops spilling and pages stay in VRAM (safe direction).
- `ck_save` refuses to pin a spilled slot: `hydragen_serve.cpp:1434`
  `if (E.basin_on && r.basin_spilled > 0) ++E.basin_ckpt_refused;` — **counted only**, no per-event
  log line; the count surfaces in the exit census (`basin_ckpt_refused`, `hydragen_serve.cpp:5060`).
  This is why R1 runs one boot per prompt width: the census prices each width separately.

Census results (one boot per width so each exit census prices its width; C=4 concurrent streams over
ONE shared prefix of exactly `plen` tokens, two turns each, then a C=1 warm-follow-up probe;
`VERDICT: PASS` / `DONE-M9B-BOARD-R1` at 2026-12-20T12:24:35Z; bank `logs/board-r1.json`):

| boot | plen (tok) | streams_spilled | pages_spilled | bytes_d2h (MiB) | peak_host_kv (MiB) | ckpt_refused | copy_fails | arena capacity | request refuseds |
|---|---|---|---|---|---|---|---|---|---|
| r1a | 32,500 | 12 | 3,029 | 2,484.7 | 207.5 | **29** | 0 | 2,496 slots / 2,046 MiB | 0/0/0/0 |
| r1b | 65,000 | 12 | 9,120 | 7,481.2 | 623.4 | **88** | 0 | same | 0/0/0/0 |
| r1c | 126,000 | 12 | 20,561 | 16,866.4 | 1,406.0 | **184** | 0 | same | 0/0/0/0 |

Arm banner on every boot: `hydragen serve basinkv arm: on=1 host_mib=2048 hot_tok=16384
spill_after=24576 host_slots=2496 slot_mib=0.820`.

Findings:

1. **Where refusals start: any stream longer than `SPILL_AFTER=24,576`.** `basin_ckpt_refused` is
   already 29 at 32.5K and grows with width (88 at 65K, 184 at 126K — roughly 2.4 / 7.3 / 15.3 per
   spill session). These are `ck_save` refusals to pin a checkpoint for a spilled slot
   (`hydragen_serve.cpp:1434`), counted silently; there is no request-level refusal anywhere in the
   census (`refused 0 spin_wait_nodes 0 split_violations 0 leaks 0` on all three boots, even at
   126K C=4 — the engine admits and BasinKV absorbs).
2. **The arena never saturates in these legs**: peak host use is 207.5 / 623.4 / 1,406.0 MiB against
   a 2,046 MiB pool — peak ≈ one stream's spill at a time (252 / 760 / 1,713 pages), because host
   pages are released as the conversation rolls; `slots_live=0 leaks=0` at every exit.
3. **Duplicate-D2H factor = 12.0 at every width.** 12 spill sessions carried the SAME prefix, and
   `pages_spilled` is exactly 12 x the per-stream page count (3,029/252, 9,120/760, 20,561/1,713 —
   decode pages account for the small excess). The census exposes no hit/duplicate counter (see the
   static block above), but the duplicate quantity is directly derivable: at 126K the engine moved
   16.9 GiB D2H for 1.4 GiB of unique content. Content-addressed refcounted sharing (B1) has a
   ~4x concurrent / ~12x cumulative reduction available on this fixture — comfortably above the
   >=3x savings bar, IF the sharing is added; it is not shipped.
4. **Warm-turn prefix reuse at 64K-128K is ZERO**: the C=1 warm probe re-prefills the whole prompt
   at every width (turn1 vs turn2 wall: 5.9/5.9 s at 32.5K, 24.9/24.8 s at 65K, 67.5/67.5 s at
   126K; `prompt_tokens` 126,052 -> 126,070 with no adoption). Mechanism is visible in the shipped
   code: the slot spilled (width > 24,576), so `ck_save` refused the boundary checkpoint (:1434),
   so `state_io_adopt` has no saved state to look up; and even if one existed, the 12 GB pre-check
   at `:1626-1627` refuses a VRAM-only restore of a boundary larger than `SPILL_AFTER` and names
   "the hybrid BasinKV restore (M9-B)" as the owner of that case. The C=4 turn-2 legs show the same
   (wall2 ~= wall1 at every width). Prefix census stays at hits 11 / cells 236,544 / saves 3 —
   template-level hits only.
5. Host RSS baseline (serve process VmRSS, 2 s sampler): ~45.1 GiB at every width (45,128 /
   45,142 / 45,057 MiB) — dominated by the host expert arena tier; BasinKV host KV (peak 0.2-1.4
   GiB) is a small slice, and it is the slice B1 dedup targets.
6. Disclosed: the warm-probe replies at 126K came back with empty `content` (12 completion tokens,
   reasoning budget consumed) — `turn1_sha == turn2_sha == e3b0c442…` (sha of empty string). The
   adoption measurement stands on wall-time and prompt-token accounting, which are unaffected.

## 5. R2 — v0.1.0 Stage-2 SIO livelock repro attempt (STEP 4, item 3)

Static evidence: §472 fix 3 is on this branch and pre-empts the livelock class at three levels
(`hydragen_serve.cpp`):

1. one `state_io_adopt` attempt per request (`:1613`, guard `:1744`);
2. the 12 GB pre-checks inside `state_io_adopt` (`:1622-1627`): a boundary larger than
   `HG_BASINKV_SPILL_AFTER` on a 12 GB card is **not attempted** ("the hybrid BasinKV restore that
   owns that case is M9-B"), and a restore the parked pool cannot fund while leaving >= 512 MiB
   driver headroom falls through to re-prefill (`v2_sio_restore_fundable`, `:1596-1602`);
3. non-headroom `bulk_open` failure (the `cublasCreate failed` class, `bulk_prefill.cpp:1512`)
   reclaims the driver-visible pool and retries the open **once**, then refuses structurally instead
   of dripping through the window path (`:2350-2358` per-slot, `:2906-2914` coalesce;
   `v2_bulk_open_recover_once` `:2267-2274`).

Legs attempted (boot `r2a`, `HG_STATE_IO=1` explicit + `--batch auto`, shipped BasinKV; posture line
verbatim: `hydragen serve: HydraGen engine=0.1.1 posture batch_auto=1 pingpong=1 state_io=1
basinkv=1 host_experts=arena coalesce_prefill=4 draft_mode=none spec_pilot=0`; three widths, each:
one `plen`-token turn, then 3 concurrent 32,500-token churn requests to pressure the page pool, then
the warm follow-up turn whose pages would have to be restored; `VERDICT: PASS` /
`DONE-M9B-BOARD-R2` at 2026-12-20T12:55:01Z, bank `logs/board-r2.json`):

| width | turn1 | churn x3 | warm turn2 | SIO RESTORE FAIL | branch=alloc | cublasCreate | "retrying once" | OOM | #481 watchdog |
|---|---|---|---|---|---|---|---|---|---|
| 32,500 | ok | ok | ok | 0 | 0 | 0 | 0 | 0 | 0 |
| 65,000 | ok | ok | ok | 0 | 0 | 0 | 0 | 0 | 0 |
| 126,000 | 67.5 s, 126,062 tok | 3x ok, 32,560 tok | 67.6 s, 126,076 tok | 0 | 0 | 0 | 0 | 0 | 0 |

(The failure-string counters are cumulative greps over the whole-boot engine log, so the zeros cover
all three widths. Disclosed board bug: `r["sio"]` was overwritten per width, so the bank keeps only
the 126K dict; the 32.5K/65K legs demonstrably ran — request census 58, and the board proceeded
through both into canary128 without any post error.)

**Verdict: NOT-REPRODUCED.** Zero `SIO RESTORE FAIL`, zero `branch=alloc`, zero `cublasCreate`, zero
bulk-open `retrying once`, zero OOM, zero `#481` silent-engine watchdog lines, zero `clearing an
error`, zero A-GI 400s across the whole boot. The only refusal in the census (`refused 1`,
`refused_bulk 1`) is one transient bulk-headroom admission during the 126K churn, absorbed by the
server queue — boot log line 116 verbatim:

```
[strata] parallel: the engine refused admission (OVERLOADED bulk headroom (free=452MiB need=475MiB)); the request queues for the next slot it frees (§487 M7-C)
```

BasinKV census on this boot: `streams_spilled=37 pages_spilled=27426 bytes_d2h_mib=22497.9
peak_host_kv_mib=1405.2 ckpt_refused=266 copy_fails=0 slots_live=0 leaks=0`.

Why it does not reproduce is visible in the shipped code (the three-level gate listed above): at
every tested width the boundary exceeds `SPILL_AFTER=24,576`, so the 12 GB pre-check at
`hydragen_serve.cpp:1626-1627` declines the VRAM-only adopt before any restore can fail, and the
warm turn re-prefills instead (turn2 wall == turn1 wall at 126K). The v0.1.0 failure sequence needs
an attempted restore that then hits `alloc_page` exhaustion — the shipped posture never attempts it
at these widths on this card. **B3 therefore shrinks to: direct-spill restore + hybrid restore for
boundaries > `SPILL_AFTER` + the guards that keep the restore path from ever dripping into the
window path at an exhausted card.** The warm-restore path itself (the thing R2 was trying to
reproduce a failure *in*) is currently dead code at 32K-128K on 12 GB — see R1 finding 4.

## 6. R3 — 128K post-error isolation (STEP 4, item 4)

Boot `z1`, shipped posture (`batch_auto=0 pingpong=1 state_io=1 basinkv=1 coalesce_prefill=4`),
binary md5 `361bc1e207a967c35ff017d74ec7424d` before and after. Five sequential 128K C=1 needle
canaries, each immediately followed by four tiny QA canaries (arithmetic/capital/word recall):

```
canary128 ok=5/5 qa=20/20
VERDICT: PASS
DONE-M9B-BOARD-R3
```

| canary | word | found | 128K ask wall | tiny-QA |
|---|---|---|---|---|
| 0 | amber | True | 216.6 s | 4/4 ("4", "Paris", "21", "7") |
| 1 | falcon | True | 199.4 s | 4/4 |
| 2 | quartz | True | 199.5 s | 4/4 |
| 3 | willow | True | 199.6 s | 4/4 |
| 4 | copper | True | 199.8 s | 4/4 |

Whole-boot counters: `refused 0 spin_wait_nodes 0 split_violations 0 leaks 0`; zero
`SIO RESTORE FAIL` / `branch=alloc` / `cublasCreate` / `out of memory` / `clearing an error` /
A-GI 400 / `#481` watchdog lines. **R3: CLEAN on `b076e979` — B4 shrinks to audit + regression
guard.**

Disclosed artifact (first attempt): the same canary128 leg on boot `r2a` scored `qa=0/20` because
the tiny QAs ran with `max_tokens 16` against the 64-token reasoning budget, so every reply was
swallowed to empty content; the needle part was 5/5 found there too. The corrected leg (thinking
suppressed, `max_tokens 96`, the needle_bench `ask()` law) is the table above. The `r2a` numbers
stand for the needle/isolation counters, which were zero either way.

## 7. R4 — active-spill host-RAM baseline + warm-turn prefix reuse (STEP 4, item 1)

Baseline for the >=3x savings bar, from the R1 legs (same boots; the 65,000-token boot `r1b` is the
C4 x 64K shared-prefix active-spill fixture):

| quantity (boot r1b, 65K C4 shared prefix) | value |
|---|---|
| serve host RSS (VmRSS, 2 s sampler, peak) | **45,142 MiB** |
| BasinKV host bytes (arena peak) | **623.4 MiB** |
| BasinKV cumulative D2H | 7,481.2 MiB (9,120 pages x 0.8205 MiB) |
| unique content of that D2H | 760 pages = 623.4 MiB (12 spill sessions of one prefix) |
| duplicate factor (pages_spilled / per-stream pages) | **12.0** |
| VRAM KV peak | 210.0 MiB on all three R1 boots — the spill band pins VRAM KV to the hot band at any width (the batch-auto churn boot `r2a` reached 845.0 MiB) |

Warm-turn prefix reuse at 64K-128K (C=1 probe: same conversation, follow-up turn; adoption census
lines + wall time):

| width | turn1 wall | turn2 wall | reuse |
|---|---|---|---|
| 32,500 | 5.9 s | 5.9 s | 0 pct |
| 65,000 | 24.9 s | 24.8 s | 0 pct |
| 126,000 | 67.5 s | 67.5 s | 0 pct |

Prefix census on those boots stays at template-level hits (hits 11 / cells 236,544 / saves 3); no
page-boundary adoption line appears at any width. The savings bar for B1 is therefore anchored at:
dedup the 12x duplicate D2H traffic (>=3x required, 12x available on this fixture), and the reuse
bar for B2/B3 is anchored at 0 pct -> any nonzero adoption is measurable against this table.

## 8. Harness disclosures

- `m9b_build.sh` first attempt died at configure ("unable to find a build program corresponding to
  Ninja") because the clone dropped the venv-build `PATH` export the banked lineage carries; fixed,
  re-run, stage idempotent (tree reused at the exact tip, partial-cache guard added).
- `m9b_stage1_g1.sh` first attempt died at "gate1_run: ctest not found"; same missing PATH export;
  fixed the same way. Both fixes are PATH-only; no gate semantics changed.
- `m9b_board.py` (N6): the cloned `m9a2_perf.py` checked `split_violations` in its hard-fail list
  but never parsed it, so that clause could never fire. The clone parses it (plus
  `basin_ckpt_refused` / `basin_copy_fail`) from the census line.
- Refusal counters are hard-fail clauses on the B0 legs but record-only on the R1/R2 census legs
  (the census exists to find where refusals start); R2 repro counters are record-only by design.
- `m9b_board.py` (N7, R3 re-leg): tiny QAs thinking-off with `max_tokens 96` (see §6 disclosure);
  plan `r3` added for the corrected re-leg, driven by one-shot wrapper `m9b_r3.sh` (lock holder
  `m9b-r3`, boot-pin check, `M9B_LOCK_HELD=1` export — the wrapper's first attempt died because the
  board saw the wrapper's lock and queued, and a second because the plan arg is positional).
- `m9b_board.py` sio() bug (disclosed in §5): `r["sio"]` overwritten per width; counters unaffected
  (whole-boot cumulative greps).

## 9. What is ALREADY shipped vs what B1–B4 must add

ALREADY SHIPPED on `b076e979` (all measured or cited above):

- BasinKV host arena, ON by default (`hg_env.hpp:128`), 2,048 MiB / 2,496 slots, spill band
  `hot_tok=16384 spill_after=24576`, per-page synchronous D2H copy-out before VRAM release
  (`basin_kv.hpp`, `hydragen_serve.cpp:862-894`), census at exit (`:5048-5060`).
- The spill band absorbs 126K C=4 without a single request-level refusal (R1c: refused 0, leaks 0,
  copy_fails 0) — the capacity story on 12 GB already works at the KV level.
- §472 fix 3 livelock closure: one adopt attempt per request (`:1613`, `:1744`), 12 GB boundary
  pre-check that declines VRAM-only restores above `SPILL_AFTER` (`:1622-1627`), fundability check
  (`:1596-1602`), single-retry bulk_open recovery with driver-visible-pool reclaim (`:2267-2274`,
  `:2350-2358`, `:2906-2914`). R2: the v0.1.0 Stage-2 failure sequence does not reproduce at
  32K/64K/128K warm restores.
- `ck_save` checkpoint machinery with the §333-B unlink-not-destroy boundary law (`:1427-1434`) —
  but it REFUSES spilled slots, which is the load-bearing gap.
- Post-error isolation at 128K C=1 is clean (R3): 5/5 needle canaries, tiny QAs correct, zero
  error/watchdog/A-GI lines.

WHAT B1–B4 MUST ACTUALLY ADD (the shipped code does not do it):

- **B1 (content-addressed refcounted host sharing):** the arena has no content key anywhere in its
  API and no hit/duplicate counters in its census; 12 identical spill sessions of one shared prefix
  produced 12 full host copies and 12x the D2H traffic (R1 finding 3). The >=3x savings bar is
  reachable on this fixture (measured duplicate factor 12.0 cumulative, 4.0 concurrent), but the
  mechanism — page-content keying, refcounted host slots shared across streams, and hit/duplicate
  counters in the census — does not exist yet.
- **B2 (checkpoint policy for spilled slots):** warm-turn prefix reuse at 64K-128K is ZERO because
  `ck_save` refuses any spilled slot (`:1434`), so no boundary state exists to adopt (R1 finding 4).
  B2 must make the spilled-slot boundary saveable/adoptable (or move the refusal to a policy that
  keeps the boundary priceable), not just count refusals.
- **B3 (hybrid restore):** the restore path is currently dead at boundaries > `SPILL_AFTER` on 12 GB
  (`:1626-1627` names "the hybrid BasinKV restore (M9-B)" as its owner). B3 is direct-spill restore
  (restore pages straight into the BasinKV host band instead of VRAM) + the guards; the livelock
  fix itself is already shipped and verified (R2), so B3 is NOT a bugfix re-run.
- **B4 (post-error isolation):** CLEAN on `b076e979` (R3) — B4 shrinks to audit + a regression
  guard, as the dispatch anticipated.

## 10. Verdicts

- H0 build: PASS (tree-identical to the certified M9-A correctness lane; CMakeCache deltas are
  path relocations only).
- G1: PASS verbatim (failing set exactly {cuda_spill_guard, ple_parity}, RC=0; unit r1=r2=0,
  rep-diff 0). G2: PASS 8/8, both banks exact, r1==r2 x4.
- B0: PASS; parity bank seed `ecf23bde38df9086eb6d3f1d4b098ecec6a4044272bb226ae762936d1efb564f`
  (two `HG_RES_ASYNC=0` boots byte-identical).
- R1: refusals start at any width > 24,576 (ckpt_refused 29/88/184); no request-level refusals;
  duplicate-D2H factor 12.0; warm-turn reuse 0 pct at 64K-128K.
- R2: NOT-REPRODUCED (all failure strings zero at 32K/64K/128K warm restores, Stage-2 posture).
- R3: CLEAN (5/5 needle canaries at 128K C=1, 20/20 tiny QAs immediately after, zero error or
  watchdog lines; B4 shrinks to audit + regression guard).
- R4: host RSS baseline ~45.1 GiB (expert-tier dominated); BasinKV host KV peak 0.2-1.4 GiB;
  prefix-adoption census at 64K-128K: zero adoption (see R1 finding 4).
- HOLD: no Phase 2 code, no levers, nothing armed.

---

# Phase 2 report — B1–B4: content-addressed arena, hybrid checkpoints, hybrid restore, unwind guard

Lane `feat/m9b-basinkv-v020-374`. Gate tip `d2ad5ba2210d600979fe646992f703d752412304`; rig
`the Linux RTX 3080 Ti 12 GB test host` (RTX 3080 Ti 12 GB), boot-id pin `ea653ca2-4f60-4d21-9244-87ba70c4d001`
matched at every stage. Four items, all default-off, all gated offline (G1 `--unit`, G2 toggle-OFF).
No live arm was run in this phase; the phase HOLDs at the review package.

## P1. Commits on the lane

| commit | title |
|---|---|
| `652d4e4d` | [Engine] M9-B B1-B3: content-addressed BasinKV arena, hybrid checkpoints, hybrid StateIO restore (HG_M9B_* levers, default OFF) |
| `262f33fc` | [Engine] M9-B B4: post-error unwind audit + regression guard (test_m9b_error_unwind_hygiene) |
| `b6c46073` | [Engine] M9-B fix: the Phase-2 unit arms dereferenced device addresses and mis-set four arena expectations |
| `d2ad5ba2` | [Engine] M9-B fix 2: a double release of a dedup BasinKV slot is inert, not a phantom free |

Commit-granularity ruling (coordinator, `msg_e7758f0120ff`): keep the two-commit shape, do not
synthesise unbuilt intermediate states for B1–B3, and put a complete per-item file:line map in this
report. The B3-titled commit was therefore **reworded, not split**: `git reset --hard 30cee13b` +
`git commit --amend` + `git cherry-pick m9b-phase2-presplit`, with the tree hash unchanged on both
sides — `git rev-parse HEAD^{tree}` = `0ad2c317720103a7bddf35ec00bdc3e97507ed83`, and
`git diff --stat m9b-phase2-presplit HEAD` empty. The pre-reword commit survives locally as the tag
`m9b-phase2-presplit`.

## P2. Authorized file set

`git diff --stat b076e979..HEAD` (both fix commits included) touches exactly seven files:

```
engine/include/hydragen/basin_kv.hpp           |  99 ++-
engine/include/hydragen/hg_env.hpp             |  17 +
engine/include/hydragen/state_io_service.hpp   |  26 +-
engine/src/hydragen/basin_kv.cpp               | 178 ++++-
engine/src/hydragen/hydragen_serve.cpp         | 418 ++++++++---
engine/src/hydragen/hydragen_v2_core_test.cpp  | 684 ++++++++++++++++++
engine/src/hydragen/state_io_service.cpp       |  99 ++-
7 engine files changed, 1521 insertions(+), 71 deletions(-)
(the same range also carries the 395-line Phase-1 report, `docs/reports/report-m9b-basinkv.md`)
```

`state_io_service.cpp` is LF in the object store; every other file here is CRLF. Fix 1 touches only
`hydragen_v2_core_test.cpp`; fix 2 touches `basin_kv.cpp` and the test file. No new files, nothing
outside the set.

## P3. Per-item file:line map (for line-by-line review)

Hunk ids are `git diff f96d6bdc..HEAD` hunk order per file; `n=` is the hunk's line count. The
classification is generated mechanically from each hunk's added symbols, not by hand.

```
HUNK MAP (50 hunks)
engine/include/hydragen/hg_env.hpp             h#0  n=22   B1+B2+B3   @@ -132,4 +132,21 @@ inline bool hg_basinkv_on() { return hg_env_bool(
engine/include/hydragen/basin_kv.hpp           h#0  n=7    NONE       @@ -33,6 +33,7 @@
engine/include/hydragen/basin_kv.hpp           h#1  n=20   B1         @@ -53,10 +54,19 @@ public:
engine/include/hydragen/basin_kv.hpp           h#2  n=87   B1+B3      @@ -69,14 +79,86 @@ public:
engine/include/hydragen/basin_kv.hpp           h#3  n=13   B1+B3      @@ -97,8 +179,13 @@ public:
engine/include/hydragen/basin_kv.hpp           h#4  n=17   B1         @@ -107,6 +194,16 @@ private:
engine/include/hydragen/state_io_service.hpp   h#0  n=11   B2+B3      @@ -109,6 +109,11 @@ public:
engine/include/hydragen/state_io_service.hpp   h#1  n=9    B3         @@ -135,7 +140,8 @@ public:
engine/include/hydragen/state_io_service.hpp   h#2  n=22   B2+B3      @@ -155,8 +161,21 @@ public:
engine/include/hydragen/state_io_service.hpp   h#3  n=12   B3         @@ -192,6 +211,11 @@ private:
engine/src/hydragen/basin_kv.cpp               h#0  n=11   B1         @@ -14,9 +14,10 @@ namespace {
engine/src/hydragen/basin_kv.cpp               h#1  n=17   B1         @@ -60,6 +61,17 @@ bool BasinKvHostArena::open(const KvPageGeometry& g
engine/src/hydragen/basin_kv.cpp               h#2  n=26   B1         @@ -69,12 +81,25 @@ bool BasinKvHostArena::open(const KvPageGeometry& 
engine/src/hydragen/basin_kv.cpp               h#3  n=7    B1         @@ -90,6 +115,7 @@ long long BasinKvHostArena::alloc() {
engine/src/hydragen/basin_kv.cpp               h#4  n=162  B1+B2+B3   @@ -97,11 +123,161 @@ long long BasinKvHostArena::alloc() {
engine/src/hydragen/state_io_service.cpp       h#0  n=36   B3         @@ -340,13 +340,31 @@ bool StateIOService::spill_checkpoint(PagedKvPoo
engine/src/hydragen/state_io_service.cpp       h#1  n=18   B3         @@ -363,8 +381,16 @@ bool StateIOService::spill_checkpoint(PagedKvPool
engine/src/hydragen/state_io_service.cpp       h#2  n=11   B3         @@ -374,10 +400,7 @@ bool StateIOService::spill_checkpoint(PagedKvPool
engine/src/hydragen/state_io_service.cpp       h#3  n=18   B3         @@ -388,13 +411,15 @@ bool StateIOService::spill_checkpoint(PagedKvPoo
engine/src/hydragen/state_io_service.cpp       h#4  n=20   B3         @@ -402,18 +427,12 @@ bool StateIOService::spill_checkpoint(PagedKvPoo
engine/src/hydragen/state_io_service.cpp       h#5  n=11   B3         @@ -423,10 +442,7 @@ bool StateIOService::spill_checkpoint(PagedKvPool
engine/src/hydragen/state_io_service.cpp       h#6  n=17   B1+B3      @@ -529,6 +545,17 @@ bool StateIOService::process_job(SpillJob& job) {
engine/src/hydragen/state_io_service.cpp       h#7  n=8    B3         @@ -541,6 +568,8 @@ bool StateIOService::process_job(SpillJob& job) {
engine/src/hydragen/state_io_service.cpp       h#8  n=22   B3         @@ -849,18 +878,20 @@ bool StateIOService::lookup_prefix(const std::ve
engine/src/hydragen/state_io_service.cpp       h#9  n=45   B2+B3      @@ -931,4 +962,44 @@ bool StateIOService::restore_pages(PagedKvPool& k
engine/src/hydragen/hydragen_serve.cpp         h#0  n=15   B2         @@ -610,6 +610,15 @@ struct Engine {
engine/src/hydragen/hydragen_serve.cpp         h#1  n=9    B1         @@ -645,6 +654,9 @@ struct Engine {
engine/src/hydragen/hydragen_serve.cpp         h#2  n=40   B1         @@ -881,14 +893,33 @@ int64_t basin_spill(Engine& E, Slot& r) {
engine/src/hydragen/hydragen_serve.cpp         h#3  n=23   B2         @@ -986,10 +1017,23 @@ void ck_unpin(Engine& E, PageId pg) {
engine/src/hydragen/hydragen_serve.cpp         h#4  n=21   B2+B3      @@ -1058,7 +1102,20 @@ void ck_drop(Engine& E, uint64_t key, bool spil
engine/src/hydragen/hydragen_serve.cpp         h#5  n=65   B2+B3      @@ -1072,11 +1129,60 @@ void ck_drop(Engine& E, uint64_t key, bool spi
engine/src/hydragen/hydragen_serve.cpp         h#6  n=27   B2+B3      @@ -1309,7 +1415,26 @@ void ck_save_body(Engine& E, Slot& r, const cha
engine/src/hydragen/hydragen_serve.cpp         h#7  n=26   B1+B2+B3   @@ -1389,7 +1514,25 @@ void ck_save_body(Engine& E, Slot& r, const cha
engine/src/hydragen/hydragen_serve.cpp         h#8  n=9    B2         @@ -1397,6 +1540,9 @@ void ck_save_body(Engine& E, Slot& r, const char
engine/src/hydragen/hydragen_serve.cpp         h#9  n=12   B2         @@ -1431,7 +1577,11 @@ void ck_save(Engine& E, Slot& r, const char* si
engine/src/hydragen/hydragen_serve.cpp         h#10 n=43   B2+B3      @@ -1623,11 +1773,39 @@ bool state_io_adopt(Engine& E, Slot& r) {
engine/src/hydragen/hydragen_serve.cpp         h#11 n=25   B2+B3      @@ -1635,17 +1813,22 @@ bool state_io_adopt(Engine& E, Slot& r) {
engine/src/hydragen/hydragen_serve.cpp         h#12 n=80   B1+B2+B3   @@ -1656,16 +1839,76 @@ bool state_io_adopt(Engine& E, Slot& r) {
engine/src/hydragen/hydragen_serve.cpp         h#13 n=22   B3         @@ -1673,12 +1916,22 @@ bool state_io_adopt(Engine& E, Slot& r) {
engine/src/hydragen/hydragen_serve.cpp         h#14 n=58   B1+B2+B3   @@ -1693,11 +1946,58 @@ bool state_io_adopt(Engine& E, Slot& r) {
engine/src/hydragen/hydragen_serve.cpp         h#15 n=28   B2         @@ -1727,6 +2027,28 @@ bool ck_adopt(Engine& E, Slot& r) {
engine/src/hydragen/hydragen_serve.cpp         h#16 n=66   B2+B3      @@ -1780,18 +2102,62 @@ bool ck_adopt(Engine& E, Slot& r) {
engine/src/hydragen/hydragen_serve.cpp         h#17 n=10   B2         @@ -1807,7 +2173,9 @@ bool ck_adopt(Engine& E, Slot& r) {
engine/src/hydragen/hydragen_serve.cpp         h#18 n=9    B1         @@ -4454,7 +4822,8 @@ int main(int argc, char** argv) {
engine/src/hydragen/hydragen_serve.cpp         h#19 n=9    B3         @@ -5022,7 +5391,8 @@ int main(int argc, char** argv) {
engine/src/hydragen/hydragen_serve.cpp         h#20 n=14   B2+B3      @@ -5034,7 +5404,13 @@ int main(int argc, char** argv) {
engine/src/hydragen/hydragen_serve.cpp         h#21 n=9    B1         @@ -5049,7 +5425,8 @@ int main(int argc, char** argv) {
engine/src/hydragen/hydragen_serve.cpp         h#22 n=13   B1         @@ -5058,7 +5435,11 @@ int main(int argc, char** argv) {
engine/src/hydragen/hydragen_v2_core_test.cpp  h#0  n=686  B1+B2+B3+B4 @@ -1849,6 +1849,686 @@ static void test_basin_kv() {
engine/src/hydragen/hydragen_v2_core_test.cpp  h#1  n=11   B1+B2+B3+B4 @@ -2281,6 +2961,10 @@ int unit_tests() {
TOTAL HUNKS 50
```

**B1 — `HG_M9B_BASIN_DEDUP` (content-addressed, refcounted host slots).**
- `hg_env.hpp:142` the lever (default false).
- `basin_kv.hpp` h#1 (census fields `dup_avoided`/`evictions`/`cached_pages` at :61-63), h#2
  (`open(..., bool dedup)` at :67-68; the key/refcount/generation API :117-159 — `find_or_alloc`,
  `publish_key`, `add_ref`, `lookup_and_pin`, `slot_gen`, `refcount`, `keyed`), h#3 (private helpers
  :179-191), h#4 (the arrays :194-209).
- `basin_kv.cpp` h#0 (include), h#1-2 (`open` sizing + zeroing), h#3 (`alloc`), h#4 (`release`
  :124-141, `find_or_alloc`, `publish_key`, `add_ref`, `lookup_and_pin`, `unkey_locked`, `lru_push`
  /`lru_erase`, the eviction walk, the dedup-aware `close()` leak count).
- `hydragen_serve.cpp` h#1 (Engine census mirror), h#2 (`basin_spill` :893-925 — keyed spill,
  publish-after-copy, a hit is a refcount++ with no D2H), h#18/h#21/h#22 (env wiring + census line).
- Arm: `hydragen_v2_core_test.cpp:1857` `test_m9b_basin_dedup()`, registered at :2964.

**B2 — `HG_M9B_BASIN_CKPT` (a checkpoint's hold on host pages).**
- `hg_env.hpp:146` the lever.
- `hydragen_serve.cpp` h#0 (`CkEntry::{BasinRef{h,gen}, logical_pages, logical_keys, basin_slots}`
  at :610-619), h#3 (`ck_release_pages`, idempotent, :1017-1039), h#4-5 (`ck_drop` :1102-1189 — the
  hybrid chain rebuild with `kNoPage` holes), h#6-8 (`ck_save_body` :1415-1543 — VRAM-only budget
  pricing, arena pinning through `add_ref(slot_gen)` with the counted refusal `basin_ckpt_refused`
  and full unwind), h#9 (`ck_save` :1577-1587 — the gate that used to refuse any spilled slot),
  h#15-17 (`ck_adopt` :2027-2181 — chain-key walk catch, `ck_adopt_hybrid` with generation-checked
  refs and `E.kv.claim`).
- `state_io_service.hpp` h#0/h#2 (the fields the save prices against).
- Arm: `:2031` `test_m9b_basin_ckpt()`, registered at :2965.

**B3 — `HG_M9B_BASIN_HYBRID_RESTORE` (the §472 fix-3 bridge, deferred to M9-B).**
- `hg_env.hpp:150` the lever.
- `basin_kv.hpp` h#2 (`pack_layer_page` / `populate_layer_page` plus the layout comment), h#3
  (`populated_`, `ever_spilled()` at :85); `basin_kv.cpp` h#4 (both implementations — five components
  memcpy'd in `KvComp` order at `comp_stride`, generation-checked, refusing a stale `{slot, gen}`).
- `state_io_service.hpp` h#1/h#3 + `state_io_service.cpp` h#0-#5 (`spill_checkpoint(..., host_blocks)`
  with explicit ownership, hole collection, `drop_all` on every rejection), h#6-7 (`process_job`
  filing host blocks with no D2H launched, `pages_spilled_direct_host`/`bytes_direct_host`), h#8
  (`fetch_packed_page`/`packed_bytes`: host tier first, verified `--park` artifact second, mints no
  slot and launches no CUDA work), h#9 (`restore_pages(..., skip_logical)`).
- `hydragen_serve.cpp` h#10-#14 (`state_io_adopt` :1773-2004 — `hyb_spill`, `too_deep`, the hot/host
  split, byte-identical fundability when `n_host == 0`, `restore_pages(..., n_host)`, the host-half
  loop `fetch_packed_page` → `lookup_and_pin` hit else `find_or_alloc` + `populate_layer_page` +
  `publish_key`, `give_back_fresh`/`give_back_host`), h#19-20 (main wiring). §358(c) is respected:
  arena bytes are packed on the MAIN thread; the StateIO worker only files blocks.
- Arm: `:2207` `test_m9b_basin_hybrid()`, registered at :2966.

**B4 — post-error unwind audit + regression guard (no lever; test plus two audit fixes).**
- Arm: `:2369` `test_m9b_error_unwind_hygiene()` (eight clauses: seal/spill, the checkpoint's ref, the
  full-arena refusal, the double drop, re-adopt with zero bytes over the bus, the §358(b) stale-pair
  refusal, the failed-copy publish law, and the three pools balancing at close), registered at :2967.
- Audit fixes carried in the B3/B4 commits: `hydragen_serve.cpp:1845,1872,1877,1891,1910,1919`
  (`give_back_fresh` on every `state_io_adopt` failure path — a fresh page claimed then refused was
  the leak) and `state_io_service.cpp:360,403,415,418,422,430,435,445` (`drop_all(job)` on every
  `spill_checkpoint` rejection, including the `stop_` race that used to keep `outstanding_claims_`).

## P4. Windows build and parity (control = base commit in a second worktree)

- Control worktree `C:/DevOps/HydraGen/m9b-base` @ `b076e979`, same W1-Rel configure recipe
  (`CMAKE_CUDA_ARCHITECTURES=86-real`, `/W4`, `STRATA_WERROR=OFF`).
- A full W1-Rel build stops on the SAME two foreign targets on both trees — `flag_order_test.cu(31):
  identifier "__ATOMIC_SEQ_CST" is undefined` / `"__atomic_load_n" is undefined` and
  `gemm_w16_parity.cu(101): identifier "setenv" is undefined`. Pre-existing, proven by the control.
  The targeted lane build (`hydragen_v2_core_test`, `hydragen_serve`) is `RC=0` on HEAD (pass 8, after
  both fixes).
- Warning-set parity: normalising `file(line): warning Cxxxx` to `file(L)` multisets over the control
  targeted build vs the HEAD targeted build gives **WARNING-SETS-IDENTICAL** (12 warnings in the test
  TU, all outside the four arms; zero warnings in the arm line ranges 1857-2530).
- Serve-suite parity (`py -3.12`, 1550 tests, both trees): HEAD `Ran 1550 tests in 737.317s`,
  `FAILED (failures=4, errors=6, skipped=39)`, `SUITE_RC=1`; base `Ran 1550 tests in 733.569s`, the
  same counts, `SUITE_RC=1`. Sorted `^(FAIL|ERROR):` name lists are 10 each and `comm` is empty in
  both directions — parity claimed, not green.
- MSVC handoff packet: `C:/DevOps/HydraGen/build-m9b2-win-rel/hydragen_serve.exe` 54,402,560 bytes
  sha256 `326e7a85106755dfe3f3c926e0b1a148c0339609307053718088f9741c627589`;
  `hydragen_v2_core_test.exe` 54,797,824 bytes sha256
  `40fb132fc66df8a364b26206e64cfb1b2d8ccd70006a7573f085b1d4482fb088`. `dumpbin /dependents` on both:
  `cublas64_13.dll` plus the CRT api-sets only — zero `strata_engine` import, zero `nvcuda`.

## P5. the Linux RTX 3080 Ti 12 GB test host T=16 build record (STEP 1)

Bundle relay `m9b2-lane.bundle` → `~/hydragen-sync180` → tree `/var/tmp/hydragen-m9b`, with the
object-exact tip asserted at every stage (`SYNC180-TIP-MISMATCH` / `TREE-TIP-MISMATCH` are hard stops).
Build dir `build-m9b2-tests` (the Phase-1 `build-m9b-tests` stays bankable); canonical §528 configure
verbatim including `-DSTRATA_WINDOW_MAX_T=16`, asserted as `STRATA_WINDOW_MAX_T:STRING=16`.

| tip | ninja | hydragen_serve md5 / sha256 | hydragen_v2_core_test md5 / sha256 |
|---|---|---|---|
| `262f33fc` | 706 steps | `39851fd9ebf1ff15f995aab46a8a802f` / `e953073b14a59156112eafe271b2ba7433139fb2921b3997c1b1619ad7b86e3a` | `b8db81876f90e2570ca5122ae0a7b26f` / `55b19099a6c34b9c6085549222afab18cfb228b03f06d9fb4225c6e25fa5eb02` |
| `b6c46073` | 76 steps | unchanged from the row above (fix 1 is test-only) | `12ba978dd5ec5bf09689bd63dceddfd0` / `4e1d40bddd91dd98964ecfdedbe3eaaa1e861737ed2d81bc95d155f0f39bf29c` |
| `d2ad5ba2` | 74 steps | `568aa3a845dbb2867ba579326e16b43b` / `4ec3732092741b1c6119cbd02550ee562efa4f9542b7a03d0a6312bbd4711ccb` | `90c0ffaf68cca086333317e09b42f2f8` / `96492da111eedcf3dbce846a363572637aee1db679b10aca7b7b613c723bfb2d` |

All appended to `/var/tmp/m9b-logs/live1/MD5S.txt` under tag `M9B2`. CMakeCache delta vs
`build-m9b-tests`: 45 lines, 10 changed, all build-dir path relocations.

## P6. GATE G1 — first attempt FAILED, and what it took to pass

**Disclosure, first.** The Phase-2 G1 run reuses the Phase-1 output names in `/var/tmp/m9b-logs/live1`
(`gate1-m9b2.out`, `gate1-passA.log`, `gate1-passB.log`). `gate1-passA.log` and `gate1-passB.log` in
that directory are Phase-2 artifacts: the Phase-1 pass-A/pass-B logs that lived there were overwritten
by the first Phase-2 G1 attempt at 2026-12-20T16:05Z. Phase 1's G1 verdict survives verbatim in
`stage-2-g1.log` and in §10 above; those two Phase-1 log files are gone.

**Attempt 1 (tip `262f33fc`) — FAIL, hard stop, escalated verbatim (`msg_b92b74cff19d`):**

```
GATE1 failing names: cuda_spill_guard hydragen_v2_core_unit ple_parity
GATE1 FAIL: failing tests outside the known set:
GATE1 wall: passA=43s passB=90s total=133s
GATE1 RC=1
24/28 Test #164: hydragen_v2_core_unit ............***Failed    0.35 sec
93% tests passed, 2 tests failed out of 28
```

`LastTest.log` kept 121 bytes, so the CHECK text came from a single `--unit` run under the coordinator
GO (`msg_cc5dab4b028f`): `UNIT_RC=139`, `*** signal 11`, and `addr2line -f -C -i` on the lane binary
resolves the faulting frame `+0xcc006` to `(anonymous namespace)::test_m9b_basin_hybrid()`.

Root cause 1 (the crash): `PagedKvPool::comp_addr` returns a DEVICE address (`paged_kv.hpp:81`) and the
new arms wrote and read it straight from host code (`:2226`, `:2272`, `:2293`, `:2312`, `:2367`). The
shipped arms never do that — they fill with `cudaMemcpy(..., cudaMemcpyHostToDevice)` (`:1907`,
`:2067`) and read back only from pinned host. Fix 1 routes every VRAM fill through `cudaMemcpy` and
compares against a deterministic host-side pattern function.

Four more defects were found by audit while fixing that one, and a second diagnostic run (at
`b6c46073`) showed them verbatim — no signal, `test_m9b_basin_ckpt` and `test_m9b_basin_hybrid` clean,
13 failures in the two arms that grade the holder law:

```
FAIL hydragen_v2_core_test.cpp:2009: no slot is held at close: 1
FAIL hydragen_v2_core_test.cpp:2010: every keyed slot is cached, not destroyed: 3
FAIL hydragen_v2_core_test.cpp:2012: close() reports zero leaks with cached slots resident
FAIL hydragen_v2_core_test.cpp:2013: and the census agrees: 1
FAIL hydragen_v2_core_test.cpp:2466: the double release did not underflow: in_use -2
FAIL hydragen_v2_core_test.cpp:2476: request B finds page 0
FAIL hydragen_v2_core_test.cpp:2477: request B gets the same slot under the same generation
FAIL hydragen_v2_core_test.cpp:2481: the adopt-side reuse is a hit, not a spill-side duplicate (hits 0 dup 0)
FAIL hydragen_v2_core_test.cpp:2498: a full arena evicts a cached slot: evictions 0
FAIL hydragen_v2_core_test.cpp:2500: a stale {slot, generation} pair is refused
FAIL hydragen_v2_core_test.cpp:2523: arena: leaks == 0 at close, got 1
== unit: FAIL (13 failures) ==
```

Root cause 2 (real, in `basin_kv.cpp`): `release()` guarded on `held_ != 0`, but a dedup slot at
`refs_ == 0` keeps `held_ == 1` on purpose — that is what "resident as cache, evictable" means. A
second let-go fell through into the unconditional tail: the slot went to the free list while still
keyed and in the LRU, and `census.in_use` went negative (measured -2). Fix 2 makes a second release of
a dedup slot inert, which is `PagedKvPool::release_page`'s law for a page released twice ("counted,
never a phantom free"). The non-dedup branch — the shipped default — is untouched.

Root causes 3-6 (arm-side): clause (7) graded `copy_page_from_kv` as failing on `kNoPage`, but the copy
law SKIPS `kNoPage` and returns true — a torn copy is now provoked with an out-of-range page id and the
refusal's message is graded too; clause (5) expected `dup_avoided` on the adopt path, which counts
`hits` only; the "fully pinned arena refuses" clauses in B2 and B4 ran while the free list still had
slots, so there was nothing to refuse; and B3 never handed its VRAM pages back before `kv.close()` and
reused the source arena's slot ids against the destination arena.

**Attempt 2 (tip `d2ad5ba2`) — PASS:**

```
GATE1 labels: registered=280 gpu=118 cpu=162 slow_kernel=16 gpu_and_cpu=0 unlabeled=0
GATE1 schedule: serial=44 parallel=236 serial_and_parallel=0 unscheduled=0
GATE1 diff: 16 file(s) changed vs 664e667f; production trigger: none
GATE1 selected: passA=28 passB=236
GATE1 failing names: cuda_spill_guard ple_parity
GATE1 wall: passA=43s passB=75s total=118s
GATE1 PASS: partition gpu^cpu=280, failing set exactly {cuda_spill_guard ple_parity }
GATE1 RC=0
unit rc r1=0 r2=0 ; unit rep-diff 0 OK ; == unit: PASS (0 failures) == (x2)
```

All four new arms run inside `--unit` and pass: `[m9b_basin_dedup]`, `[m9b_basin_ckpt]`,
`[m9b_basin_hybrid]`, `[m9b_error_unwind]`.

## P7. GATE G2 — toggle-OFF parity (8 legs, tip `d2ad5ba2`)

`m9b2_g2.py` (clone of the Phase-1 harness; NAMED CHANGES: `CAND` → `build-m9b2-tests`, `HOLDER` →
`m9b2-g2`, bank `logs/parity-m9b2-t16q.json`, and the unset tuple extended with the three `HG_M9B_*`
names so a toggle-OFF leg cannot inherit a Phase-2 lever). Every leg: md5 before and after identical
(`568aa3a845dbb2867ba579326e16b43b`), read-only clamp proof, quiesce clear, boot-id match.

| leg | sha256_T | n_T | prompts | nan | refused | leaks | spin | split | lever census |
|---|---|---|---|---|---|---|---|---|---|
| bx_pin-r1/r2 | `8c14097c…5d8e5d` EXACT | 128 | 4/4 | 0 | 0 | 0 | 0 | 0 | all zero |
| bx_up-r1/r2 | `5994c3dc…53eae` EXACT | 128 | 4/4 | 0 | 0 | 0 | 0 | 0 | all zero |
| bl_pin-r1/r2 | `8c14097c…5d8e5d` EXACT | 128 | 4/4 | 0 | 0 | 0 | 0 | 0 | all zero |
| bl_up-r1/r2 | `5994c3dc…53eae` EXACT | 128 | 4/4 | 0 | 0 | 0 | 0 | 0 | all zero |

Both banks match the Phase-1 references byte-for-byte
(`8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d`,
`5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae`), `r1 == r2` on all four arms, the
posture line identical on every leg (`batch_auto=0 pingpong=0 state_io=0 basinkv=0`), and
`VERDICT: PASS`. Rig left clean: `bench.lock` free, 0 engine procs, port 8181 free, clamp untouched.

## P8. Harness-side changes on the Linux RTX 3080 Ti 12 GB test host (staged files, not engine code)

- `m9b2_build.sh` (new): bundle relay into the existing lane tree (fetch + checkout, not a fresh
  clone), `M9B_TIP` supplied by the caller, configure into `build-m9b2-tests`, CMakeCache diff vs
  `build-m9b-tests`, md5/sha256 append. Ceremony (lock, boot pin, quiesce, read-only clamp) unchanged.
- `m9b2_stage2_g1.sh`, `m9b2_diag.sh`, `m9b2_g2.py`, `m9b2_wrap_g1.sh` (new wrapper), and the lane
  bundles `m9b2/m9b3/m9b4-lane.bundle`.
- Disclosed fixes vs the Phase-1 harness shape: (a) the build/G1 stages took `bench.lock` and left it
  held on every early exit, so the next stage died on `LOCK-BUSY` — the wrapper now releases on all
  exit paths; (b) the stage scripts hard-coded the previous tip, now parameterised by `M9B_TIP`;
  (c) `m9b_stop.sh`'s release list extended with the Phase-2 holders `m9b-phase2`/`m9b2-g2` (the
  Phase-1 copy kept as `m9b_stop.sh.phase1`); (d) every GPU-touching command runs from a staged FILE,
  because an inline ssh command line naming the engine binary makes `m9b_quiesce.sh`'s
  `pgrep -f "[h]ydragen_v2_"` match the ssh command itself and wait forever.

## P9. Not claimed

- No live arm was run: `HG_M9B_BASIN_DEDUP`, `HG_M9B_BASIN_CKPT` and `HG_M9B_BASIN_HYBRID_RESTORE`
  have never been switched on under load. G1/G2 prove only that the default path is unchanged and that
  the arms pass with every lever unset.
- The B3 end-to-end restore (manifest with `kNoPage` holes → arena bridge → worker files without CUDA
  → `fetch_packed_page` → `populate_layer_page`) is proven only by the unit arm's own bridge, not by a
  serve-side hybrid adoption under load.
- The duplicate-D2H win B1 is meant to deliver (12.0 cumulative / 4.0 concurrent, §R1) is not
  re-measured here; that is the first live-arm question, not an offline one.
- HOLD: nothing armed, no live arms, no merge until the review package is accepted.

---

## §P3 M9-B Phase 2, fix 3 — the coordinator pre-review audit

A line-by-line pre-review of `d2ad5ba2` (the coordinator, before this lane boarded the Architect) caught five
real defects, all of them inside the locked authorized set. They are fixed in one commit, `56d26831`, and every
one of them is inert with the `HG_M9B_*` levers unset, so the shipped path stays byte-identical. None of the
five was visible to the gates that had passed: G2 is toggle-OFF only, and the unit arms had never armed B2
alone, never handed `spill_checkpoint` a `--park` hybrid `host_blocks` vector, never ranked a hybrid entry
against a shallower sibling, never recycled an unkeyed host slot, and never failed a `std::malloc`.

### §P3.1 Shape of the fix commit

| item | value |
|---|---|
| audited tip | `d2ad5ba2210d600979fe646992f703d752412304` |
| fix 3 commit | `56d26831630d664d999785b625d494092d13d262` |
| `basin_kv.cpp` | +13 / -3 |
| `hydragen_serve.cpp` | +23 / -4 |
| `state_io_service.cpp` | +21 / -0 |
| `hydragen_v2_core_test.cpp` | +202 / -0 |
| authorized set | unchanged — `git diff --name-only d2ad5ba2..HEAD` is 4 engine files plus this report; no `serve/*.py`, no CLI surface |

### §P3.2 The five defects, and the fix at each site

**(1) `ck_adopt` closed the B2 path it exists for** — `hydragen_serve.cpp:2004`.
The guard read `if (cells <= 0 && !E.state_io_on) return false;`, and it sits BEFORE the B2 hybrid chain walk
that starts at `:2035`. When page 0 of a stream had been spilled into the BasinKV host arena, the VRAM radix
index has nothing to match, so `E.radix.lookup_prefix` returns `cells == 0` — which is exactly the shape the
chain walk was written for. B2 alone with `HG_STATE_IO=0` therefore missed every time. The guard now reads
`if (cells <= 0 && !E.state_io_on && !hybrid) return false;`. `hybrid` is `E.basin_on && basin_ckpt_on()`
(declared at `:2000`), so with B2 off — the shipped posture — the line is character-for-character the shipped
behaviour.

**(2) B2 alone was 100% refused, and a recycled host slot kept its old generation** —
`hydragen_serve.cpp:4826`, `basin_kv.cpp:118`, `basin_kv.cpp:197`.
`main()` opened the arena with `E.basin.open(E.geo, bhost_bytes, E.err, E.basin_dedup)`, so `HG_M9B_BASIN_CKPT=1`
running without `HG_M9B_BASIN_DEDUP=1` left `dedup_ == false` — and `BasinKvHostArena::add_ref` opens with
`if (!on_ || !dedup_ || ...) return false;`. Every save-side pin at `hydragen_serve.cpp:1525` and every adopt-side
pin at `:1978` refused unconditionally, so a B2-only arm produced `basin_ckpt_refused` on every hybrid
checkpoint. The arena now opens in refcount mode when **either** lever is armed:
`E.basin.open(E.geo, bhost_bytes, E.err, E.basin_dedup || basin_ckpt_on())`. Keyed spill dedup — B1's observable
behaviour — stays gated on `E.basin_dedup` at every call site (`:901`, `:1867`, `:1876`, `:1888`), so the two
levers remain independently toggleable, and with both unset the argument is still `false`.
Separately, §358 (b): a slot that reaches `free_` **unkeyed** never passed through `unkey_locked`, so its
generation survived into the next incarnation. A holder still naming `{h, old_gen}` could then pin bytes that
belong to the slot's next tenant. Both `free_` pops — `alloc()` and `find_or_alloc()` — now do
`++slot_gen_[(size_t) h]`, the same law `PagedKvPool::alloc_page` enforces. The shipped (non-dedup) posture
never reads `slot_gen_`, and `find_or_alloc` returns before its pop when `dedup_` is false, so the bump is
unreachable there.

**(3) The `--park` disk tier dropped every hybrid host page** — `state_io_service.cpp:559`.
Inside `process_job`, `if (disk_on_)` filed page artifacts only for `job.page_keys` (the VRAM-backed pages),
while `write_manifest_file(... job.all_keys ...)` at `:584` listed the whole chain, host-backed pages included.
Every hybrid `--park` manifest therefore named keys with no artifact behind them: the boundary was adoptable
only while the RAM tier still held those pages, and un-adoptable after an eviction or a restart — which is the
whole point of `--park`. The host-backed keys now get the same `host_.hold_page` + `write_page_file` treatment
as the VRAM-backed ones and count into `wrote`. The worker reads them from the RAM tier rather than from the
arena blocks directly, which keeps it off the arena (§358 (c)) and makes the RAM tier the single authority when
a block was deduped away.

**(4) The §358 (d) deepest-of-owner guard mis-ranked hybrid entries** — `hydragen_serve.cpp:1122`.
The guard compared `it->second.keys.size()`. For a hybrid entry `keys` holds only the VRAM-backed pages — about
256·Q for a 126K stream whose spine was spilled — while its logical depth is 1,968·Q. A shallower unspilled 24K
entry (384·Q) therefore outranked it and vetoed the spill of the deeper boundary (`deepest = false`). A
`ck_depth` helper now ranks on `logical_pages * max(1, n_qsa)` when a hybrid record exists and falls back to
`keys.size()` when it does not, so every shipped (non-hybrid) entry keeps exactly the shipped figure.

**(5) `spill_checkpoint` stranded the `host_blocks` tail on a mid-loop `malloc` failure** —
`state_io_service.cpp:401`.
When `std::malloc` failed at position `i`, `drop_all(job)` freed only the entries the job had already adopted
(`host_blocks[0..i-1]`); the caller's tail `[i..end-1]` was leaked, because the header contract says this
function owns the vector from the first line to the last. A caller-side shadow `rem_hb` now mirrors the vector,
each entry is nulled the moment the job adopts it, and `free_rest()` runs on the `malloc`-failure return and
again after the loop — the latter also covers a block handed in for a position that turns out to be VRAM-backed,
which the loop never consumes.

### §P3.3 Coverage added for defects 2 and 3

* `test_m9b_basin_dedup` clause (c) (`hydragen_v2_core_test.cpp:2020-2060`): `alloc → release → alloc` on a
  **one-slot** arena bumps `slot_gen_`, a stale `add_ref(h, old_gen)` is refused and adds no holder, the current
  generation pins and is counted, and `find_or_alloc`'s own pop from `free_` is graded as the same boundary (the
  miss carries the generation of the incarnation it started). The arena is one slot on purpose: `free_` is FIFO,
  so a wider arena hands back a never-used slot first and the clause grades nothing — that mistake cost one G1
  attempt, recorded in §P3.6.
* `test_m9b_basin_park_disk` (new arm, `:2569-2735`, registered in `unit_tests()`): a two-logical-page hybrid
  spill — page 0 is BasinKV-backed (`kNoPage` at every QSA position, packed block handed over), page 1 is real
  VRAM — into a park dir. The arm requires `pages_spilled_direct_host == Q`, then asserts that a page file
  exists on disk for **every QSA layer of the host-backed page**, then reopens `StateIOService` on the same park
  dir with an empty RAM tier and requires `lookup_prefix` to adopt the boundary (`from_disk_pages == L*Q`,
  `from_host_pages == 0`) and `fetch_packed_page` to return each host-backed block from the park tier
  byte-exact against the pattern it was filled with. Both services and both pools close with zero leaks.

### §P3.4 Windows W1-Rel (targeted) and warning-set parity

The two foreign MSVC object failures (`flag_order_test.cu`, `gemm_w16_parity.cu`) are pre-existing — the
`b076e979` control build stops on the same two targets — so the lane keeps the targeted recipe
`--target hydragen_v2_core_test hydragen_serve`.

| pass | tip | scope | result |
|---|---|---|---|
| 9 | `908ce4cb` (fix 3, first form) | full targeted, 7/7 steps | `TARGETS_RC=0`, both exes linked |
| 10 | `d87602c4` (fix 3 + the `<filesystem>` repair) | test TU + link, 2/2 | `TARGETS_RC=0` |
| 11 | `56d26831` (fix 3 final) | test TU + link, 2/2 | `TARGETS_RC=0` |

Warning parity against the `b076e979` control worktree, attributed per TU (ninja `Building ... <file>.cpp.o`
sections, normalised to `(TU, emitting file, Cxxxx)`):

| TU set | control `b076e979` | fix 3 | diff |
|---|---|---|---|
| `hydragen_v2_core_test.cpp` | 29 | 29 (pass 10 and pass 11) | empty both directions |
| all other TUs | 16 | 16 (pass 9) | empty both directions |
| total | 45 | 45 | `WARNING-SETS-IDENTICAL` |

Zero warnings fall inside the new code ranges (`2016-2060`, `2569-2735`). `dumpbin /dependents` on both exes
still shows no `strata_engine` import and no `nvcuda` import (`m9b_dumpdeps.log`, hit count 0).

The Python serve suite was **not** re-run this round, per dispatch: parity was proved at `d2ad5ba2`
(HEAD `Ran 1550 tests in 737.317s`, `FAILED (failures=4, errors=6, skipped=39)`; control `Ran 1550 tests in
733.569s`, same counts; the ten failing names identical in both directions) and `git diff --name-only
d2ad5ba2..HEAD` touches no `serve/*.py` and no CLI surface.

### §P3.5 The unit binary as the cheap loop, and the first two failures

The first fix-3 form did not compile on Linux:

```
/var/tmp/hydragen-m9b/engine/src/hydragen/hydragen_v2_core_test.cpp:2595:44: error:
  ‘remove_all’ is not a member of ‘std::filesystem’
```

`hydragen_v2_core_test.cpp` guards `#include <filesystem>` to the `_WIN32` side (M6-Win: "the Linux token stream
is untouched"), and my new arm called `std::filesystem::remove_all` unguarded. Repaired to the shipped arms'
form: `std::filesystem` under `_WIN32`, `std::system("rm -rf ...")` with the result voided on POSIX. Amending
that repair into the fix-3 commit rewrote the lane tip, which the Linux RTX 3080 Ti 12 GB test host relay refused as a non-fast-forward
(disclosed as a harness delta in §P3.5.1).

After that, G1 failed on the unit binary (§P3.6). The failure was reproduced offline on the Windows build box in
seconds — `build-m9b2-win-rel/hydragen_v2_core_test.exe --unit` runs the same arms GATE1 grades, with no
`bench.lock` and no rig boarding:

```
  FAIL ...hydragen_v2_core_test.cpp:2039: the freed slot is handed straight back: 1 vs 0
  FAIL ...hydragen_v2_core_test.cpp:2041: the recycled slot is a NEW incarnation: 2 -> 2
  FAIL ...hydragen_v2_core_test.cpp:2042: a holder naming the pre-recycling generation is refused (§358 (b))
  FAIL ...hydragen_v2_core_test.cpp:2044: and the pin is counted: 3
  FAIL ...hydragen_v2_core_test.cpp:2054: the miss's pop is a new incarnation: slot 0 gen 3 vs 2
  FAIL ...hydragen_v2_core_test.cpp:2057: the recycle arena closes with zero leaks
== unit: FAIL (6 failures) ==
```

All six are my clause, not the production fix: `BasinKvHostArena::free_` is FIFO, so in a two-slot arena the
slot released by `release(s0)` is **not** the one the next `alloc()` returns — slot 1, never used, came out
first, and every downstream expectation about "the recycled slot" was then graded against a fresh slot. The
clause now opens the arena at exactly one page. With that, the Windows unit binary reports
`== unit: PASS (0 failures) ==` (`UNIT_RC=0`), including the new park-disk arm.

### §P3.5.1 Harness deltas this round

* `m9b2_build.sh` ran unchanged; the amend repair was done by hand in the relay repo:
  `git -C ~/hydragen-sync180 fetch /var/tmp/m9b-logs/live1/m9b2-lane.bundle refs/heads/feat/m9b-basinkv-v020-374`
  then `git update-ref refs/heads/feat/m9b-basinkv-v020-374 FETCH_HEAD`. Safe because the relay's HEAD is on
  `main` and the lane tree (`/var/tmp/hydragen-m9b`) is detached; the stage's own exact-tip assert then held
  again. The superseded bundle is banked as `m9b2-lane.bundle.at-d2ad5ba2` / `.at-908ce4cb`.
* Stage logs this round: `stage-10` (compile FAIL), `stage-11` (relay tip mismatch, HARD STOP), `stage-12`
  (build OK at `d87602c4`), `stage-13` (G1 FAIL), `stage-14` (build OK at `56d26831`), `stage-15` (G1 PASS),
  `stage-16` (G2 PASS).

### §P3.6 the Linux RTX 3080 Ti 12 GB test host T=16 build record and the two gates

Build (`/var/tmp/hydragen-m9b/build-m9b2-tests`, canonical §528 flag record verbatim,
`-DSTRATA_WINDOW_MAX_T=16` asserted in the CMakeCache):

| tip | tree | ninja | `STRATA_WINDOW_MAX_T` | CMakeCache delta vs `build-m9b-tests` |
|---|---|---|---|---|
| `d87602c4` | `660c6a404021f03c629207f4b0babb2795dce802` | `BUILD-OK full ninja (72 steps)` | `STRING=16` OK | `lines=45 changed=10` (unchanged classification) |
| `56d26831` | `a84a18634f76c08d9d0c1d7a5bda29d55ad70dc1` | `BUILD-OK full ninja (72 steps)` | `STRING=16` OK | `lines=45 changed=10` |

`MD5S.txt` rows appended (tag `M9B2`):

```
M9B2 d87602c4 hydragen_serve 2026-12-20T18:00:29Z      md5 3cb057c4194aacfb389f7dc8beed768f
                                                       sha 64b9492900f446ef65f91ec423aff47875e6437cd2235fc18e2d30e07ab41aff
M9B2 d87602c4 hydragen_v2_core_test 2026-12-20T18:00:29Z md5 09bd6be656171812d715e257a113057e
                                                       sha 5831881a9666594f26665d9954b71e89f6a7d8b248fd6f431525ec004d95b0f0
M9B2 56d26831 hydragen_serve 2026-12-20T18:10:57Z      md5 3cb057c4194aacfb389f7dc8beed768f   (unchanged: fix 3's last edit is test-only)
                                                       sha 64b9492900f446ef65f91ec423aff47875e6437cd2235fc18e2d30e07ab41aff
M9B2 56d26831 hydragen_v2_core_test 2026-12-20T18:10:57Z md5 96414a1a4ad769016467aa0c163ecd91
                                                       sha 83929e7a2e9b193cf407485c91272d01de7aa3dc141e085948383c56272e88b5
```

**G1 at `d87602c4` — FAIL, HARD STOP** (`stage-13-m9b2-g1.log`, verbatim):

```
  GATE1 failing names: cuda_spill_guard hydragen_v2_core_unit ple_parity
  GATE1 FAIL: failing tests outside the known set:
  GATE1 wall: passA=43s passB=76s total=119s
  GATE1 RC=1
[m9b2-s2] GATE1-FAIL - HARD STOP
[m9b2-wrap] stage-rc=1
[m9b2-wrap] lock-released
```

**G1 at `56d26831` — PASS** (`stage-15-m9b2-g1.log`, verbatim):

```
  GATE1 labels: registered=280 gpu=118 cpu=162 slow_kernel=16 gpu_and_cpu=0 unlabeled=0
  GATE1 schedule: serial=44 parallel=236 serial_and_parallel=0 unscheduled=0
  GATE1 diff: 16 file(s) changed vs 664e667f; production trigger: none
  GATE1 selected: passA=28 passB=236
  GATE1 failing names: cuda_spill_guard ple_parity
  GATE1 wall: passA=43s passB=75s total=118s
  GATE1 PASS: partition gpu^cpu=280, failing set exactly {cuda_spill_guard ple_parity }
  GATE1 RC=0
[m9b2-s2] unit rep-diff 0 OK
[m9b2-s2] unit rc r1=0 r2=0
[m9b2-s2] STAGE2-OK 2026-12-20T18:14:54Z
```

Both `--unit` reps print `[m9b_basin_dedup] done`, `[m9b_basin_ckpt] done`, `[m9b_basin_hybrid] done`,
`[m9b_error_unwind] done` and `== unit: PASS (0 failures) ==`.

**G2 toggle-OFF at `56d26831` — PASS** (`stage-16-m9b2-g2.log`, banks graded by content hash, not by binary
md5):

| leg | serve md5 | `sha256_T` | n_T | prompts | nan | refused | leaks | spin_wait | split | secs |
|---|---|---|---|---|---|---|---|---|---|---|
| `bx_pin-r1` | `3cb057c4…` | EXACT | 128 | 4/4 | 0 | 0 | 0 | 0 | 0 | 47 |
| `bx_pin-r2` | `3cb057c4…` | EXACT | 128 | 4/4 | 0 | 0 | 0 | 0 | 0 | 46 |
| `bx_up-r1` | `3cb057c4…` | EXACT | 128 | 4/4 | 0 | 0 | 0 | 0 | 0 | 49 |
| `bx_up-r2` | `3cb057c4…` | EXACT | 128 | 4/4 | 0 | 0 | 0 | 0 | 0 | 50 |
| `bl_pin-r1` | `3cb057c4…` | EXACT | 128 | 4/4 | 0 | 0 | 0 | 0 | 0 | 48 |
| `bl_pin-r2` | `3cb057c4…` | EXACT | 128 | 4/4 | 0 | 0 | 0 | 0 | 0 | 47 |
| `bl_up-r1` | `3cb057c4…` | EXACT | 128 | 4/4 | 0 | 0 | 0 | 0 | 0 | 51 |
| `bl_up-r2` | `3cb057c4…` | EXACT | 128 | 4/4 | 0 | 0 | 0 | 0 | 0 | 48 |

Every `*pin*` leg matches `8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d` and every `*up*`
leg matches `5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae` — the same two Phase-1 banks.
`PAIR … r1==r2: True` for all four pairs. Posture line on every leg:
`posture batch_auto=0 pingpong=0 state_io=0 basinkv=0 host_experts=arena coalesce_prefill=0`. The mechanism
census lines read `on=0` with every counter zero, including the fields this lane appended
(`hits`, `dup_avoided`, `evictions`, `cached_pages`, `spilled_direct_host`, `restored_host_arena`).
`VERDICT: PASS`.

### §P3.7 Rig state after the gates

`bench.lock` FREE, `serve_procs=0`, port 8181 free, GPU `9 MiB, 0 %, 36.76 W`. The clamp was never touched:
every leg's own proof line reads `power.limit=260.00W gpu-management=active` against boot id
`ea653ca2-4f60-4d21-9244-87ba70c4d001`, which still matches `/proc/sys/kernel/random/boot_id`.

### §P3.8 What fix 3 does not prove

* The five fixes are graded offline and by toggle-OFF parity. No live serve arm has ever run with B2 or B3
  armed: G2 is toggle-OFF by design, so `basin_ckpt_refused` going to zero in production, the hybrid manifest
  adoption inside a running server, and the §358 (d) ranking change at a real 126K-vs-24K census are all still
  unmeasured. The new park-disk arm is the first end-to-end exercise of a hybrid manifest with `kNoPage` holes,
  and it exercises `StateIOService`, not `hydragen_serve`.
* Defect 5's leak repair has no leak census behind it — no valgrind, no allocation counter. It is a
  reachability argument over the exit paths of `spill_checkpoint`, stated as such.
* Defect 4's `ck_depth` helper is graded by the equality of its fallback branch for every shipped entry, not by
  a live hybrid census.
* `CompositionHook::update_pages_basin` and the kernels' `HOST=true` instantiation accepting the
  restore-into-arena direction remain unread on the kernel side (carried from Phase 2).

**HOLD.** The lane is at `56d26831` on `feat/m9b-basinkv-v020-374`; no live arm has been boarded.


---

# M9-B Phase 3 — live A/B on the Linux RTX 3080 Ti 12 GB test host, frozen binary

Stage logs on the Linux RTX 3080 Ti 12 GB test host: `stage-17/18-m9b3-smoke*.log`, `stage-19-m9b3-l1.log`, `stage-20…24-m9b3-ctrl-{a,b,c,d,e}.log`,
`stage-25-m9b3-l2.log`, `stage-27-m9b3-l3.log` (void park evidence), `stage-28-m9b3-l3b.log`,
`stage-29-m9b3-l4.log`. Banks: `logs/board-{smoke,l1,ctrl-a,ctrl-b,ctrl-c,ctrl-d,ctrl-e,l2,l3,l3-attempt1-nopark,l4}.json`.
Every number below is read out of those banks by `m9b3_md.py`; none is transcribed by hand.

## P0. The frozen-binary law, and what Phase 3 touched

| Item | Value |
|---|---|
| Binary | `/var/tmp/hydragen-m9b/build-m9b2-tests/hydragen_serve` |
| Tree | `56d26831630d664d999785b625d494092d13d262` (the Linux RTX 3080 Ti 12 GB test host tree hash `a84a18634f76c08d9d0c1d7a5bda29d55ad70dc1`) |
| Expected MD5 | `3cb057c4194aacfb389f7dc8beed768f` |
| MD5 asserted | before **and** after every boot: `3cb057c4->3cb057c4` on all 24 stage boots (26 with the two smoke boots) |
| Engine edits / rebuilds in Phase 3 | **0 / 0** — `git diff 56d26831..HEAD -- engine/` is empty |
| Boot-id pin | `ea653ca2-4f60-4d21-9244-87ba70c4d001`, asserted by the wrapper (`exit 9`) and by the board (`exit 4`) before every boot |
| Clamp proof | read-only `bash /var/tmp/opt365/g365_clamp.sh <label>` per boot: `power.limit 260.00 W`, `gpu-management.service` active. **Never** `nvidia-smi -pl` / `-lgc` |
| Clock band | this driver exposes idle `Graphics/SM 210 MHz` and `Max Clocks SM 2100 MHz`; `clocks.min.sm` is not a queryable field (`g365_clamp.sh` header), so the `[210, 1650]` band is proven by sampling under load instead: `q0` sampled `[1650, 1650]` MHz, live readouts during L1 ran 204.60–257.88 W at 1395–1650 MHz, never above the 260 W limit |
| Census | only via the staged `m9b_census.sh` form (`pgrep -cx hydragen_serve`, `pgrep -cf 'serve/server[.]py'`) |
| Teardown | `m9b_stop.sh` (recognises holder `m9b-p3`); `bench.lock` taken by `m9b3_wrap.sh` with an EXIT trap, released on every exit path including the two stage failures |
| Grading posture | `HG_RES_ASYNC=0` on every parity / self-reproduction leg; shipped `HG_RES_ASYNC=1` on every perf / serving / needle / canary leg |

Every GPU-touching command ran from a staged file on the Linux RTX 3080 Ti 12 GB test host: an inline ssh command line naming `hydragen_v2_*`
self-matches `m9b_quiesce.sh`'s `pgrep -f "[h]ydragen_v2_"` and waits forever.

## P1. Two disclosures about the parity bank, up front

1. **The Phase-1 B0 parity bank seed `ecf23bde38df9086eb6d3f1d4b098ecec6a4044272bb226ae762936d1efb564f is the SHA-256 of four `NULL-CONTENT` sentinel strings, not of four generated replies.** `sha256("\n".join(["NULL-CONTENT"]*4))` reproduces it exactly. Phase 1's B0 legs ran `max_new 32` against a 64-token reasoning budget, so every reply came back empty and `m9b_board.py:305` substituted the sentinel. It is still a working determinism anchor — it reproduces EXACTLY on the frozen binary on all four Phase-3 boots that ran that shape (`l1a-off`, `l1c-off`, `l1c-b1`, `qpar`) — but it carries no content, so it must never be the only parity anchor.
2. **Phase 3 therefore grades a second, non-empty anchor**: the same 4×8192 shape with thinking disabled (`enable_think=false`) and `max_tokens 96`, with a hard clause that fails the boot if any reply comes back empty. Under the shipped async posture it is `4c40123c21edf3c6…`; under `HG_RES_ASYNC=0` it is `f40692b77ee78676…`. The two differ because the async posture changes the decode numerics. **Within one posture the anchor is byte-exact across boots and across lever settings** — `l1c-off` (levers off), `l1c-b1` (B1) and `qpar` (B1+B2+B3) all give `f40692b77ee78676` with `empty=0`. That is the positive parity result for the levers.

## P2. The fixture property that decides how C=4 may be graded

`agi/m9a_agi_probe.py:make_equal_prompts(tok, 1, plen)` is seeded, so the 32,500 / 65,000 / 126,000-token prefixes are **nested** — the character LCP of the 32.5K and 65K prompts is the whole 32.5K prompt (130,129 of 130,238 chars), and of 65K/126K the whole 65K prompt. Legs of increasing width inside one boot therefore share prefix state, and a "cold" leg that is not first in its boot is not cold. Cross-boot comparisons are the clean ones; within-boot width ladders are not independent. This is why the L2/L3 tables below read the first leg of each boot as the cold reference.

## P3. Stage L1 — B1 solo (content dedup), the kill bar

Board `stage-19-m9b3-l1.log`, `VERDICT: FAIL nt-parity-l1c-off,nt-parity-l1c-b1` (`stage-rc=2`). The kill bar is met; the parity clause is discussed in P4.

| boot | levers | RES_ASYNC | secs | md5 b/a | pages_spilled | bytes_d2h MiB | peak_host MiB | hits | dup_avoided | ckpt_refused | leaks | vram_peak MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `l1a-off` | off | 1 (shipped) | 739 | 3cb057c4->3cb057c4 | 13,889 | 11,393.3 | 1,872.0 | 0 | 0 | 140 | 0 | 12,003 |
| `l1a-b1` | B1 | 1 (shipped) | 692 | 3cb057c4->3cb057c4 | 762 | 625.1 | 625.1 | 13,127 | 13,127 | 143 | 0 | 11,759 |
| `l1b-off` | off | 1 (shipped) | 1,765 | 3cb057c4->3cb057c4 | 39,272 | 32,215.3 | 2,047.5 | 0 | 0 | 366 | 0 | 11,751 |
| `l1b-b1` | B1 | 1 (shipped) | 1,749 | 3cb057c4->3cb057c4 | 1,715 | 1,406.8 | 1,406.8 | 36,184 | 36,184 | 349 | 0 | 11,755 |
| `l1c-off` | off | 0 | 2,164 | 3cb057c4->3cb057c4 | 51,050 | 41,877.0 | 2,047.5 | 0 | 0 | 491 | 0 | 12,059 |
| `l1c-b1` | B1 | 0 | 2,161 | 3cb057c4->3cb057c4 | 1,715 | 1,406.8 | 1,406.8 | 47,578 | 47,578 | 472 | 0 | 12,059 |

### Kill bar (`>= 3×` active-spill host-RAM savings, `leaks == 0`)

| Shape | OFF pages | B1 pages | ratio | OFF bytes_d2h MiB | B1 bytes_d2h MiB | ratio | OFF peak_host MiB | B1 peak_host MiB | ratio |
|---|---|---|---|---|---|---|---|---|---|
| 32.5K C=4 (control boots) | 9,106 | 254 | 35.8× | 7,469.8 | 208.4 | 35.8× | 831.0 | 208.4 | 3.99× |
| 65K C=4 (L1a) | 13,889 | 762 | 18.2× | 11,393.3 | 625.1 | 18.2× | 1,872.0 | 625.1 | 2.99× |
| 126K C=4 + warm turn (L1b) | 39,272 | 1,715 | 22.9× | 32,215.3 | 1,406.8 | 22.9× | 2,047.5 | 1,406.8 | 1.46× |
| 32.5K+65K+126K one boot (L1c) | 51,050 | 1,715 | 29.8× | 41,877.0 | 1,406.8 | 29.8× | 2,047.5 | 1,406.8 | 1.46× |

`bytes_d2h_mib` clears the bar by 18–36× at every width. `peak_host_kv_mib` clears it at 32.5K (3.99×), misses by one percent at 65K (2.99×), and reads 1.46× at 126K only because the OFF leg is pinned against the arena ceiling — `peak_host_kv_mib 2047.5` against `host_mib=2048` on both `l1b-off` and `l1c-off`, i.e. the OFF demand is truncated by the arena, so `bytes_d2h_mib` is the uncapped measure there. Both readings are reported; the Architect has not ruled on which is authoritative.

Internal consistency on the engine's own counters: `dup_avoided == hits` on every B1 boot, and `pages_spilled(OFF) − pages_spilled(B1) == dup_avoided` exactly (13,889 − 762 = 13,127; 9,106 − 254 = 8,852; 39,272 − 1,715 = 37,557 vs 36,184 hits — the 126K gap is the warm-turn leg, which re-prefills a conversation the OFF path had already spilled). B1 removes exactly the traffic it claims to avoid.

## P4. The C=4 parity failure, and the attribution control

Two separate things were inside that FAIL:

1. **A grading flaw in the board.** The `NT-PARITY` clause compared the thinking-off anchor of `l1c-off`/`l1c-b1` (`HG_RES_ASYNC=0`, `f40692b77ee78676`) against `l1a-off`, which ran the shipped posture (`4c40123c21edf3c6`). Different postures are not a parity pair. Fixed: parity groups now key on the posture actually booted (the board had also been mislabelling the posture because it read `env` where the boot record stores `env_extra`).
2. **A rig property, not a lever effect.** The C=4 shared-prefix wave is not token-reproducible on this rig at all.

Attribution controls, all on the frozen binary, levers explicitly set per boot, `temperature 0.0`, thinking off, `max_tokens 96`, `HG_RES_ASYNC=0` unless noted:

| Control | Posture | Result |
|---|---|---|
| `ctrl-a` / `ctrl-off1`: the same C=4 32.5K shape twice in one boot | levers OFF | reps disagree on 6 of 8 stream replies; `all_reply_sha` `b88ec4edd57fd636` vs `7e4b8faa1700b178` |
| `ctrl-b` / `ctrl-off2`: same, second boot | levers OFF | 6 of 8 differ again; `30d698844faab86e` vs `b2e5530d0dd7c3d1`. **Four OFF runs, four distinct `all_reply_sha`** |
| `ctrl-c` / `ctrl-b1`: same shape twice, B1 ON | B1 | B1's own two reps disagree with each other: `5076b68156ddd8ca` vs `8943687509001d27` |
| `ctrl-d` / `ctrl-sync-adapt`: same, `--adapt-async 0` appended to a copy of the arm config (diagnostic, never shipped) | levers OFF | still two distinct shas: `bf975cf10b7bc551` vs `57cbd7be90ee3e69` |
| `ctrl-e` / `ctrl-warm-off`: C=1 sequential 126K conversation, twice in one boot | levers OFF, shipped posture | **turn-1 and turn-2 SHA IDENTICAL between the reps** (`0f4583a46b28` / `562d34d33fe8`) |
| same C=1 shape, different boot (`l1b-off`) | levers OFF, shipped posture | different (`c8e9cfadcc2e` / `91281669d3cb`) |
| BasinKV exit census across the three OFF 32.5K control boots | levers OFF | **bit-identical**: `pages_spilled 9106`, `bytes_d2h_mib 7469.8`, `peak_host_kv_mib 831.0`, `ckpt_refused 102`, `leaks 0` |

Reading: the spill / eviction / traffic machinery is deterministic to the decimal across boots, while the generated token stream at C=4 is not reproducible even with every M9-B lever off and `HG_RES_ASYNC=0`. C=1 long-context legs reproduce exactly **within** a boot and not **across** boots. Short C=1 greedy anchors reproduce across boots and across lever postures. The shipped arm runs `--spec 4` with `--adapt-every 1 --adapt-swaps 400 --adapt-async 1`, so the MoE expert tier is re-seated on an async wall-clock cadence and at C=4 the batch composition itself moves run to run; either is enough to flip a near-tie argmax. Pinning `--adapt-async 0` did not restore reproducibility, so the async cadence alone is not the cause. **Mechanism not established — this is a measured property of the rig, not a diagnosed one.**

Consequence for grading, proposed for the Architect's ruling: token identity is graded on the C=1 anchors (cross-boot, exact) and on within-boot C=1 self-reproduction; C=4 legs are graded on census/traffic/capacity determinism, the zero-defect set, and the 12/12 needle-structural check. An OFF-vs-B1 SHA difference at C=4 is not evidence about B1 on this rig.

## P5. Stage L2 — B2 solo, then B1+B2 (checkpoint budget + warm resume)

`stage-25-m9b3-l2.log`, `VERDICT: PASS`, `stage-rc=0`.

| boot | levers | RES_ASYNC | secs | md5 b/a | pages_spilled | bytes_d2h MiB | peak_host MiB | hits | ckpt_refused | leaks |
|---|---|---|---|---|---|---|---|---|---|---|
| `l2a-b2` | B2 | 1 (shipped) | 148 | 3cb057c4->3cb057c4 | 1,773 | 1,454.4 | 1,454.4 | 0 | **0** | 0 |
| `l2b-b12` | B1+B2 | 1 (shipped) | 166 | 3cb057c4->3cb057c4 | 1,713 | 1,405.2 | 1,405.2 | 60 | **0** | 0 |
| `l2c-warm` | B1+B2 | 0 | 143 | 3cb057c4->3cb057c4 | 1,713 | 1,405.2 | 1,405.2 | 60 | **0** | 0 |
| `l2c-cold` | B1+B2 | 0 | 112 | 3cb057c4->3cb057c4 | 1,714 | 1,406.0 | 1,406.0 | 70 | **0** | 0 |

Warm-conversation legs (C=1, thinking off, `max_tokens 96`; `t1` = cold prefill of the conversation, `t2` = the follow-up turn on the same boot):

| boot | levers | plen | t1 s | t2 s | follow-up adoption |
|---|---|---|---|---|---|
| `l1b-off` | OFF | 126,000 | 136.5 | 136.2 | (no trace on this boot) |
| `ctrl-warm-off` | OFF | 126,000 | 144.4 / 136.4 | 136.0 / 136.2 | 336 pages / 21,504 cells = **17.06 %**, radix 336, ckpt entries 3 |
| `l2a-b2` | B2 | 32.5K / 65K / 126K | 16.7 / 20.7 / 49.8 | 2.6 / 2.3 / 2.6 | 1,971 pages / 126,144 cells = **99.96 %**, ckpt entries 12, pins 7,020 |
| `l2b-b12` | B1+B2 | 32.5K / 65K / 126K | 16.8 / 20.7 / 49.8 | 2.6 / 2.2 / 2.6 | 1,971 pages / 126,144 cells = **99.97 %** |
| `l2c-warm` | B1+B2 | 32.5K / 65K / 126K | 16.8 / 20.7 / 49.9 | 2.6 / 2.3 / 2.6 | 1,971 pages / 126,144 cells = **99.96 %** |
| `l2c-cold` | B1+B2 | 32.5K / 65K / 126K | 16.3 / 23.1 / 46.6 | — | 1,971 pages / 126,144 cells = **99.96 %** on a boot that never saw the conversation |

| Measure | OFF baseline | B2 / B1+B2 armed |
|---|---|---|
| `basin_ckpt_refused` | 102 (32.5K), 140 (65K), 366 (126K), 491 (three widths) | **0 on all four L2 boots** |
| Warm follow-up adoption at 126K | 336 pages / 21,504 cells = 17.06 % | 1,971 pages / 126,144 cells = 99.96 % |
| Warm follow-up wall at 126K | 136.2–136.4 s | **2.6 s** (52×) |
| Cold prefill wall at 126K | 136.5–144.4 s | 46.6–49.9 s |
| `basin_leaks`, `sio_leaks`, `sio_checksum_fails`, `SIO RESTORE FAIL` | 0 | 0 |

`ckpt_refused` going to zero is the fix-3 decoupling working live: with `HG_M9B_BASIN_CKPT` armed the checkpoint budget is priced on VRAM-backed pages only and the arena-backed pages are pinned by reference instead of refused, so every boundary that Phase 1 measured as refused (29 / 88 / 184 at any width above 24,576) is now saved, and the saved boundaries are what the follow-up turn adopts.

Warm-vs-cold SHA: the 32.5K conversation reproduces byte-identically across the warm and cold boots (`91281669d3cb`); the 65K and 126K conversations do not (`dc2497b185bd` vs `c034a981b3d8`, `dc1046f490ce` vs `37b2c4accfbc`) — the same cross-boot C=1 noise documented in P4, not a restore defect: the cold boot's adoption counters show 1,971 pages / 126,144 cells adopted, i.e. the state did come back.

## P6. Stage L3 — B3 hybrid spill and restore

**The spill side fires and the restore side does not. As measured, B3 is currently pure cost.**

Attempt 1 (`stage-27-m9b3-l3.log`, bank kept as `logs/board-l3-attempt1-nopark.json`) is **void as park evidence**: the board set `STRATA_PARK_DISK` but never passed `--park`, and `hydragen_serve.cpp:330` claims the disk tier only when `--park` is on the command line, so `state_io disk=0` and no manifest was ever written. That is a harness defect, now enforced by a hard clause (`%s-park-cli-not-armed`). Attempt 2 (`stage-28-m9b3-l3b.log`) re-ran the same five boots with the disk tier armed; `VERDICT: PASS` means no hard clause failed, not that the restore path engaged.

| boot | levers | md5 b/a | `disk` | `spilled_direct_host` | `bytes_direct_host` MiB | `spills_disk` | `disk_write` MiB | `restored_host_arena` | `restores_disk` | `pages_restored` | `disk_read` MiB | leaks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `l3a-32k` | B1+B2+B3 | 3cb057c4->3cb057c4 | 1 | 29,520 | 2,018.0 | 20 | 3,338.4 | **0** | **0** | 0 | **0.0** | 0 |
| `l3a-65k` | B1+B2+B3 | 3cb057c4->3cb057c4 | 1 | 54,528 | 3,727.5 | 32 | 6,097.0 | **0** | **0** | 0 | **0.0** | 0 |
| `l3a-126k` | B1+B2+B3 | 3cb057c4->3cb057c4 | 1 | 74,376 | 5,084.3 | 32 | 7,445.1 | **0** | **0** | 0 | **0.0** | 0 |
| `l3b-fresh` (fresh boot, same populated park dir) | B1+B2+B3 | 3cb057c4->3cb057c4 | 1 | 0 | 0.0 | 0 | 0.0 | **0** | **0** | 0 | **0.0** | 0 |
| `l3c-cold` | B1+B2+B3 | 3cb057c4->3cb057c4 | 1 | 0 | 0.0 | 0 | 0.0 | **0** | **0** | 0 | **0.0** | 0 |

The park dir after those boots holds 28 manifest files under `ckpt/` (up to 66.5 MB each) and 42,192 per-layer page artifacts under `pages/xx/`, 4.7 GiB total. The fresh boot pointed at that directory read **zero bytes back**, and its first request logged `prefix miss: … walk_cap 1970 walked 0 present 0 entries 0`.

Within the same boot the host-arena restore never fires either: `restored_host_arena 0` on all three `l3a` boots while `spilled_direct_host` moved 2.0–5.1 GiB into the arena. The follow-up turns that did hit (`l3a-32k` 99.85 %, `l3a-65k` 99.94 %) adopted from the **radix** tier (`radix_pages 510` / `508`), not from the hybrid spill — and the nested-prefix property of P2 means those hits are partly the churn conversations' own prefixes.

Static reading, **unconfirmed static analysis**, consistent with the counters: `state_io_adopt` is reached — `hydragen_serve.cpp:2080` calls it on the `take == 0` path and the trace confirms the miss path ran — and `StateIOService::lookup_prefix` (`state_io_service.cpp:833`) does read manifests off disk on a fresh boot (`:863`). The candidate is then dropped by the presence loop at `:884-893`, which requires **every** page of the boundary chain to be present in the host tier or on disk. The chain keys match (`seal_key` is literally `page_hash`, `paged_kv.hpp:193`), so the rejection is presence, not keying: the disk artifacts on these boots number about `pages_spilled` (the VRAM-backed half), while `spilled_direct_host` (74,376 pages on `l3a-126k`) has no matching disk artifacts, and a fresh boot starts with an empty host tier. That is the same shape as defect 5 in the Phase-2 audit, which fix 3 was meant to close; the live rig says it is still open.

## P7. Stage L4 — combined posture (B1+B2+B3) on the B0 board shape

`stage-29-m9b3-l4.log`, `VERDICT: PASS`, `stage-rc=0`. Graded against the Phase-1 B0 baseline (same rig, same boot-id, binary `361bc1e2…`, `VERDICT: PASS` at 2026-12-20T11:46:01Z).

| Measure | Phase-1 B0 baseline | Phase 3 `q0` | Phase 3 `q0b` | Phase 3 `q0c` |
|---|---|---|---|---|
| PRIME prefill tok/s | 1,971.8 | **1,972.8** (+0.05 %) | 1,962.6 (−0.47 %) | 1,962.9 (−0.45 %) |
| PRIME TTFT ms | 8,501 | **8,497** | 8,541 | 8,540 |
| C=4 sustained agg tok/s, 3 reps | 67.72 / 75.96 / 76.58 | 67.62 / 69.89 / 75.59 | — | — |
| C=4 rep-to-rep spread | 8.86 (11.6 %) | 7.97 (11.8 %) | — | — |
| Needles 12/12 structural | 12/12 | **12/12** (18k/32k/64k/128k × depth 10/50/90, all found) | — | — |
| 128K canary | 5/5, `cross_leaks=0` | — | **5/5 needles, 20/20 tiny QAs** | — |
| VRAM peak MiB | 11,643 | 11,643 | — | 11,845 |
| refused alloc / sla / vram / bulk | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| `basin_leaks`, `sio_leaks`, spin, split, `#481`, `SIO RESTORE FAIL`, `cublasCreate`, `clearing an error`, A-GI 400 | 0 | **all 0** | all 0 | all 0 |
| thinking-on anchor | `ecf23bde…` | `ecf23bde…` EXACT | — | — |
| thinking-off anchor (`HG_RES_ASYNC=0`) | — | — | — | `f40692b77ee78676`, `empty=0` |

The combined posture costs 0.05–0.47 % of PRIME prefill throughput and stays inside the B0 C=4 spread band, with needles, canaries and the zero-defect set clean. What it buys: `basin_hits`/`dup_avoided` 1,771 (`q0`) and 4,068 (`q0b`) pages of duplicate spill avoided, `basin_ckpt_refused` 0, and `bytes_d2h_mib` 4,058.1 / 3,500.3 MiB where the equivalent OFF-path traffic at these widths runs 11–42 GiB (P3). It also costs 95,976 / 60,012 direct-host spills that are never read back (P6).

## P8. Harness defects found and fixed during Phase 3 (all disclosed; none is an engine change)

1. `spc4` / `warmturn` / `coldturn` / `l3a` records were stored under a single key per boot, so a boot running several legs of the same kind kept only the last one. Records are now keyed `<plen>-r<rep>`. This is what made the L1c 32.5K/65K per-stream detail unrecoverable on the first L1 pass.
2. `stop_all()` polled `pgrep -fc '[h]ydragen'`, which self-matches the harness interpreter path (`<workspace>/hydragen-live-venv/bin/python`), so every boot paid a fixed dead wait (6 s + 30×4 s) and `stop_all()` returned `False`. Replaced with the ceremony's own census form.
3. The parity blocks read `b["env"]` while the boot record stores the environment under `env_extra`, so every `C4-PARITY` line mislabelled the posture as `async=1`. Both sites now read `env_extra`.
4. Per-leg reuse rows were taken from the boot-accumulated trace list, so every leg in a boot printed the last leg's adoption rows. And `leg_key()` is a stateful repeat counter: calling it twice in one leg burned two counters and the second call's key did not exist, which crashed L3 attempt 1 mid-boot with `KeyError: '32500-r3'`.
5. `STRATA_PARK_DISK` without `--park` leaves the StateIO disk tier off (`hydragen_serve.cpp:330`), which silently voided L3 attempt 1. Now passed per-entry and enforced by a hard clause.

## P9. Phase-3 verdict

| Gate | Result |
|---|---|
| Frozen binary, zero edits, zero rebuilds | **PASS** — 24 stage boots, `md5_before == md5_after == 3cb057c4…` on every one |
| Ceremony (lock, boot-id, clamp, census, teardown) | **PASS** — lock released on every exit path; rig verified `LOCK_FREE`, 0 serve procs, port 8181 free after every stage |
| Zero-defect set on every boot | **PASS** — `leaks`, `spin_wait_nodes`, `split_violations`, `basin_leaks`, `sio_leaks`, `sio_checksum_fails`, `basin_copy_fails`, `SIO RESTORE FAIL`, `cublasCreate`, `clearing an error`, A-GI 400, `#481` all 0 on all 24 boots |
| L1 kill bar (B1, ≥3× active-spill host RAM) | **PASS** on `bytes_d2h_mib` (18.2–35.8×); `peak_host_kv_mib` 3.99× / 2.99× / arena-capped 1.46× |
| L1 C=4 token parity | board verdict **FAIL**, and not attributable to B1 — see P4. Escalated before any further stage ran; re-graded by the Architect ruling in P10: C=4 is not a token-exact fixture, and the C=1 pair there is token-identical OFF vs B1 |
| L2 (B2 checkpoint + warm resume) | **PASS** — `ckpt_refused` 102–491 → 0, warm reuse 17.06 % → 99.96 %, follow-up wall 136.4 s → 2.6 s |
| L3 (B3 hybrid spill + restore) | **FAIL as a feature** — spill side fires (29,520–74,376 direct-host pages, 7.4 GiB of disk artifacts), restore side never engages (`restored_host_arena 0`, `restores_disk 0`, `disk_read_mib 0.0`) |
| L4 (combined posture on the B0 shape) | **PASS** — PRIME −0.05 % to −0.47 %, C=4 spread inside the B0 band, needles 12/12, canary 5/5 + 20/20 QA, zero-defect set clean |

Recommended posture for the default-ON decision, on these numbers: **B1 + B2 armed, B3 held off.** B1 and B2 are measured wins at every width with zero defects and under half a percent of prefill cost; B3's spill path currently writes 2–7.4 GiB per boot that the engine never reads back, and its restore path is not reachable in the live serve path.

## P10. Architect ruling `msg_c1e13e8cd5ee`: ratified parity law + the required C=1 >24K OFF-vs-B1 pair

The ruling arrived after the L1 escalation and is honoured here. It ratifies the parity grading law proposed in P4: **token-exact parity is graded strictly at C=1 with `HG_RES_ASYNC=0`** (thinking off, non-empty completions, `max_tokens=96`); **C=4 waves are graded on BasinKV traffic/capacity/census determinism** (`pages_spilled(OFF) − pages_spilled(B1) == dup_avoided`, the ≥3× bar), zero leaks/errors/refusals, and structural quality (12/12 needles, non-empty coherent replies). It also forbids re-burning the 70-minute C=4 L1c boots, which this lane did not do.

Rule (2) required a fast C=1 >24K OFF-vs-B1 parity **pair** on fresh boots (`B2=0`, `B3=0`): two sequential single-stream requests over the same >24K prefix with different suffixes — Req 1 exercises the miss + populate (spill) path, Req 2 exercises the `find_or_alloc` dedup **HIT** path reading a shared `BasinKvHostArena` slot through `qsa_basin`. Rule (3) required pinning `--residency-swaps 0 --residency-break-swaps -1` on **both** legs so cold `bulk_prefill` cannot trigger `residency_break(0)` swaps that the warm/dedup-hit request skips (never `--no-residency`).

`stage-31-m9b3-pair.log`, `VERDICT: PASS`, `stage-rc=0`, 64 s per boot, both boots with `args_add = ["--residency-swaps", "0", "--residency-break-swaps", "-1"]` recorded in the bank, `HG_RES_ASYNC=0`, thinking off, `max_tokens 96`, prefix 32,500 tokens:

| boot | levers | Req 1 (cold populate) | Req 2 (dedup HIT) | `hits` | `dup_avoided` | `pages_spilled` | `bytes_d2h` MiB | `peak_host` MiB | `ckpt_refused` | leaks |
|---|---|---|---|---|---|---|---|---|---|---|
| `pair-off` | all off | 21.8 s, 32,568 tok, 96 completion, sha `73178b3960fa9594` | 12.4 s, 32,565 tok, 69 completion, sha `eb23571fdc628048` | 0 | 0 | 1,010 | 828.5 | 207.5 | 11 | 0 |
| `pair-b1` | B1 only | 22.0 s, 32,568 tok, 96 completion, sha `73178b3960fa9594` | 12.4 s, 32,565 tok, 69 completion, sha `eb23571fdc628048` | **757** | **757** | 253 | 207.5 | 207.5 | 11 | 0 |

**`PAIR-PARITY req1_sha pair-b1 vs pair-off -> IDENTICAL (73178b3960fa9594)`**
**`PAIR-PARITY req2_sha pair-b1 vs pair-off -> IDENTICAL (eb23571fdc628048)`**

Both completions non-empty (96 and 69 tokens), zero errors, zero leaks, and the B1 boot shows the HIT path actually taken: `hits 757 == dup_avoided 757`, with `pages_spilled` 1,010 → 253 and `bytes_d2h_mib` 828.5 → 207.5 (4.0× each) for byte-identical output. Req 2's adoption row reads `kind hit, adopted_pages 336, adopted_cells 21504, radix_pages 336, ckpt_entries 3, ck_pins 4032, reuse_pct 66.03`.

This is the token-exact result the ruling asked for, and it retroactively grades the L1c C=4 divergence correctly: under the ratified law the L1c C=4 SHA differences are **not** a parity failure, and the board's `nt-parity-*` hard clause that fired on them has been corrected to compare only same-posture anchors.

Hypothesis worth one later leg, labelled as unconfirmed: with residency pinned, this C=1 32.5K pair reproduced byte-identically across two fresh boots, whereas the unpinned C=1 126K pair in P4 (`ctrl-warm-off` vs `l1b-off`) did not. The residency-swap confounder the ruling pre-empted is therefore a candidate cause of the earlier cross-boot C=1 divergence, but a 126K pinned pair has not been run, so it is not established.

---

## P11. Phase 4 — fix 4 (B3 hybrid restore fundability) and the Option-A Step 2 re-gate

### P11.0 What fix 4 changed, and the measurement that motivated it

Phase 3 §P6 graded L3 as "spill fires, restore never does": on the frozen binary
`3cb057c4194aacfb389f7dc8beed768f` the spill side ran (`spilled_direct_host` 32544 / 54528 / 77400 on
the 32.5K / 65K / 126K legs, ~4.7 GiB of park artifacts on disk) while every restore counter stayed
zero on every leg, including a fresh boot pointed at the populated park dir
(`restored_host_arena 0`, `restores_disk 0`, `pages_restored 0`, `disk_read_mib 0.0`).

Read from the frozen tree, the hybrid branch of `state_io_adopt` priced itself with
`v2_sio_restore_fundable_bytes(need, pool_free_bytes, driver_free_mib)`, which requires
`pool_free_bytes >= need_bytes`. On a 12 GB serve boot that is false by construction: `VramPool::open`
mints nothing (`free_chunks == 0` until the first take), and `end_slot` and `basin_spill` both finish
with `release_free()`, which hands parked chunks back to the driver. The branch therefore refused
before `cudaMemGetInfo` was ever consulted, on exactly the boots it exists for.

Fix 4 (commit `14790008c48ce48ce033d5d4ba4b5423858e0966`, `[Engine] M9-B fix 4: price the hybrid
StateIO restore on the deficit, and make the arena's populated_ per-incarnation`) is three files and
nothing else — `engine/src/hydragen/hydragen_serve.cpp` 90/5, `engine/src/hydragen/basin_kv.cpp` 5/0,
`engine/src/hydragen/hydragen_v2_core_test.cpp` 85/1. No `bulk_prefill.cpp`, no `paged_kv.cpp`, no
`CMakeLists.txt`, no harness edits in the engine tree.

- `hydragen_serve.cpp`, hybrid branch only (`n_host > 0`); the `n_host == 0` path keeps the shipped
  `v2_sio_restore_fundable(E, rs)` call byte-unchanged. The new law is the one the bulk pass already
  pays: `need = n_vram * Q * page_bytes`; `kv_cached = E.kv.slots_free_cached() * page_bytes` comes off
  first; `need_chunks = ceil((need - kv_cached) / chunk_bytes)` goes through
  `E.pool.probe(need_chunks, Consumer::Kv)`; `deficit = max(0, pool_need - pool_free)` and
  `target_free = 512 MiB + deficit` are checked against `cudaMemGetInfo`. Only when the driver is short
  **and** `vram_guard()` allows it **and** the expert tier's elastic tail above
  `HG_ADMIT_MIN_TIER_MIB` actually covers the gap does the bounded reclaim run
  (`ck_drain_res(E, "sio-hybrid-restore")` → `ensure_vram_headroom(target_free)` → `pp_refresh_b`), so
  a boot that already has the room shrinks nothing and an uncoverable deficit falls through to a
  re-prefill instead of thrashing the card. The final line is untouchable:
  `dfree_mib >= ceil(deficit_bytes / MiB) + 512`, else refuse.
- `prefix_trace()` now names the cause on every `state_io_adopt` early return — `lookup`, `too_deep`,
  `pool-probe`, `tier-floor`, `hybrid-fund`, `restore_pages` — so a refusal is never silent. This is
  what turned the Phase-3 L3 finding from a counter reading into a located return.
- `basin_kv.cpp`: `close()` clears `populated_`. It is a per-incarnation predicate feeding
  `ever_spilled()`, and §385's graph-posture catch (`hy_host > 0 && !E.basin.ever_spilled()`) would be
  skipped on a reopened arena that still claimed a spill it never made — which is the fresh `--park`
  boot's shape exactly.
- `hydragen_v2_core_test.cpp`: `test_m9b_basin_hybrid()` arm (9) grades `populated_` across
  close/reopen on an arena that reached `ever_spilled()` only through `populate_layer_page` (census
  `pages_spilled` still 0); `test_m9s_sio_prechecks()` gains the deficit law — the shipped line
  refusing a lazy pool, `need_chunks == 8` for 15.4 MiB of 2 MiB chunks, `deficit == need` with nothing
  parked, a KV-cache-covered request asking the pool for nothing, the 512 MiB headroom boundary at 512
  in / 511 out, and the elastic-tier reclaim gate (6394 MiB tier, 4352 MiB floor, 2042 MiB shrinkable;
  a deficit the whole tier cannot cover skips the reclaim). `hydragen_serve.cpp` is its own executable
  (`cmake/hydragen_v2.cmake:71`) and is not on the test binary's link line, so that arm **transcribes**
  the serve expression rather than linking it; drift is caught by the live L3b gate asserting
  `restored_host_arena > 0` and `restores_disk > 0`.

Offline gate: Windows W1-Rel configure `build-m9b2-win-rel`, targets `hydragen_v2_core_test` +
`hydragen_serve`, `TARGETS_RC=0`; `--unit` → `== unit: PASS (0 failures) ==`, `UNIT_RC=0`; no new
warnings in the three touched TUs (the `C4476` set at test `:1204-1225` is pre-existing).

### P11.1 The new frozen binary and the pre-live gates

The Linux RTX 3080 Ti 12 GB test host rebuild of `build-m9b2-tests` at `14790008` (`stage-32-m9b3-build.log`): sync180 lane tip == tree
tip == `14790008c48ce48ce033d5d4ba4b5423858e0966`, `tree=6ffd0220ee7f6198aa60a4a19204ecddaf2d96a9`,
`WINDOW-MAX-T OK STRATA_WINDOW_MAX_T:STRING=16`, `cmakecache diff lines=45 changed=10`, `BUILD-OK full
ninja (75 steps)`.

| artifact | md5 |
|---|---|
| `hydragen_serve` (new pin for every Step-2 leg) | `b7375ff6781a59ce59433f40596c823c` |
| `hydragen_v2_core_test` | `888ebbffe0bb19fb4c61eb233b2c7132` |

Both banked in `/var/tmp/m9b-logs/live1/MD5S.txt`. The Phase-3 pin `3cb057c4194aacfb389f7dc8beed768f`
is retired; every Step-2 boot asserts `md5_before == md5_after == b7375ff6…` and the board hard-stops
if the on-disk binary is not the pinned one.

| gate | result |
|---|---|
| G1 (`stage-33-m9b3-g1.log`) | `GATE1 rc=0`, `GATE1 PASS: partition gpu^cpu=280, failing set exactly {cuda_spill_guard ple_parity }`, wall passA=43s passB=76s total=119s, `unit rep-diff 0 OK`, both reps `== unit: PASS (0 failures) ==` with the new arms present |
| G2 toggle-OFF (`stage-34-m9b3-g2.log`) | `VERDICT: PASS`, 8 legs, `md5 b7375ff6…` before and after every leg, `r1==r2` on all four pairs |

### P11.2 Gate-placement disclosure (board correction, not an engine change)

The first Step-2 boarding of the L3 plan (`stage-35-m9b3-l3fix.log`) hard-stopped on its own first
boot: `HARD-STOP after boot f32k ["f32k-hybrid-restore-never-fired(restored_host_arena=0)"]`,
`VERDICT: FAIL`, `stage-rc=2`, stage not continued. That clause was placed by my board, not by the
gate: the Option-A Step 2 wording asserts `restored_host_arena > 0` and `restores_disk > 0` **on L3b**
and grades **`> 95%` warm reuse on both L3a and L3b**. The engine log for that boot shows the clause
was unreachable rather than unmet:

```
prefix miss: slot 0 prompt 32568 radix_pages 0
prefix sio-refuse lookup: slot 0 prompt 32568 disk 1
prefix hit: slot 0 prompt 32634 radix_pages 0 adopted_pages 509 adopted_cells 32576 entries 3 pinned_pages 3804
```

Turn 2 (prompt 32634 = the 32,568-token prefix plus the turn-1 answer plus the second question) hit the
checkpoint tier at **99.66 pct** reuse (`adopted_pages 508`, `ckpt_entries 9`, `ck_pins 9936`): the five
32.5K churn entries did not cross `ck_trim`'s budget with 9 hybrid entries live, so the target entry
was never evicted and no hybrid restore was ever attempted. No `sio-refuse pool-probe`, `tier-floor`,
`hybrid-fund` or `headroom-short` line appears anywhere in that log — the adopt path stopped at
`lookup_prefix` on the cold first request, which is the expected shape. The spill side did run
(`spilled_direct_host 24228`, `disk_write_mib 3281.7`, `spills_disk 18`; `park-l3` holds 9 ckpt
manifests at ~66 MB each plus 255 page shards).

The board was corrected to the gate's wording — L3a legs carry `require_reuse=95`, the fresh-boot L3b
leg carries `require_restore` + `require_disk_restore` + `require_reuse=95` — and every L3 boot now runs
`C=1` with `HG_RES_ASYNC=0` and `--residency-swaps 0 --residency-break-swaps -1` pinned, per ruling
`msg_c1e13e8cd5ee` rule (3). A new `l3par` plan runs the identical stored conversation cold (no
`--park`, pure re-prefill) against warm (populated `--park`, restore path) and hard-stops on any token
diff. The eviction arithmetic for the L3a churn is **not** re-derived: the gate does not require an
in-boot eviction, and forcing one would change the fixture rather than measure the fix.

### P11.3 Step 2 clause (a) result: the L3b restore gate still fails, and fix 4 is not what fails it

Board `l3fix` (`stage-36-m9b3-l3fix2.log`), all four boots on `b7375ff6781a59ce59433f40596c823c` with
`md5_before == md5_after` asserted per boot, `C=1`, `HG_RES_ASYNC=0`,
`--residency-swaps 0 --residency-break-swaps -1` pinned on every boot, `HG_PREFIX_TRACE=1`,
`HG_M9B_BASIN_DEDUP/CKPT/HYBRID_RESTORE = 1/1/1`, `--park /var/tmp/m9b-logs/live1/park-l3`:

| boot | secs | basin spilled / D2H MiB / peak host MiB | hits == dup | ckpt_refused | leaks | StateIO spill side | StateIO restore side | warm reuse (best row) |
|---|---|---|---|---|---|---|---|---|
| `f32k` | 182 | 1011 / 829.3 / 620.2 | 1008 == 1008 | 0 | 0 | `spills_host 8`, `spills_disk 18`, `pages_spilled 18384`, `spilled_direct_host 24228` (1656.2 MiB), `disk_write_mib 3281.7` | `restores_host 0`, `restores_disk 0`, `pages_restored 0`, `restored_host_arena 0`, `disk_read_mib 0.0` | **99.85 pct** |
| `f65k` | 191 | 1517 / 1244.4 / 831.0 | 1012 == 1012 | 0 | 0 | `11 / 25 / 29856 / 44736` (3058.1 MiB), `disk_write_mib 5052.3` | all zero | **99.94 pct** |
| `f126k` | 295 | 2470 / 2026.2 / 1612.7 | 1965 == 1965 | 0 | 0 | `11 / 25 / 44316 / 67608` (4621.6 MiB), `disk_write_mib 6479.5` | all zero | **99.96 pct** |
| `ffresh` (fresh boot, populated park dir) | 108 | 1714 / 1406.0 / 1406.0 | 9 == 9 | 0 | 0 | **all zero** (`spills_host 0`, `spills_disk 0`, `pages_spilled 0`, `spilled_direct_host 0`) | **all zero** | 99.96 pct (trace rows) |

Zero-defect set on all four boots: `clearing_error_lines 0`, `agi_400_lines 0`, `#481 watchdog 0`,
`SIO RESTORE FAIL 0`, `cublasCreate 0`, `spin_wait_nodes 0`, `split_violations 0`,
`leaks 0` across `PagedKvPool` / `BasinKvHostArena` / `StateIOService`, `checksum_fails 0`.

Clause outcome against the Option-A Step 2 (a) wording:

- `> 95%` warm reuse on L3a: **PASS** at 32.5K / 65K / 126K (99.85 / 99.94 / 99.96).
- `restored_host_arena > 0` and `restores_disk > 0` on L3b: **FAIL**. The fresh boot pointed at the
  populated park dir still reports every StateIO restore counter at zero, and every StateIO **spill**
  counter at zero too — that boot wrote nothing and read nothing.
- `0` `SIO RESTORE FAIL` / `cublasCreate` / livelock / leaks / checksum fails: **PASS**.

The board hard-stopped after `ffresh` (`VERDICT: FAIL`, `stage-rc=2`), the Step-2 chain
(`l3par → pair → l2cpin → c16fix`) detected the non-zero predecessor rc and aborted before its first
boot, and nothing further ran on the Linux RTX 3080 Ti 12 GB test host.

**What the new traces prove.** Fix 4's whole point was the fundability branch, and none of its refusal
paths fired: `logs/ffresh.eng.log` contains **no** `prefix sio-refuse pool-probe`, `tier-floor`,
`hybrid-fund` or `headroom-short` line. The failure is upstream of the code fix 4 rewrote.

**Located, from the park artifacts themselves.** `park-l3/ckpt` holds 26 manifests; parsing the
`CkptFileHdr` (`state_io_service.cpp:37`, 72 bytes) gives `page_tokens = 64` (pos_next 32576 = 509×64)
and this depth census:

```
pos_next 14336 x3   21504 x1   28672 x1   32512 x2   32576 x6   32640 x9
pos_next 65088 x1   65152 x1   126080 x1  126144 x1        (n_qsa 12, state_bytes 66314312 each)
```

The `state_io_adopt` cap law is `cap = (r.prompt_tokens - 1) / page_tokens` and it refuses any manifest
deeper than `cap` (`hydragen_serve.cpp:1784`). For the fresh boot's 65K request
(`prompt 65124`, trace `walk_cap 1017`) the manifest at `pos_next 65152` carries `n_logical = 1018`,
so `1018 > 1017` refuses it; the same arithmetic refuses the 126K pair (`1971 > 1970`). The requests
whose prompt is deep enough to satisfy the cap (`65190`, `126190`) never reach `state_io_adopt` at all,
because the call site only asks StateIO when the VRAM radix and the B2 chain walk both came up empty
(`take == 0`, `hydragen_serve.cpp:2163`) and those requests report a `prefix hit` from the in-boot
tiers.

**Instrumentation gap that must be closed before this is diagnosable to a line.** Three returns in
`state_io_adopt` still have no `prefix_trace()` line — `:1782` (`Q <= 0 || P <= 0 || logical_pages <=
0`), `:1784` (`rs.logical_pages > cap`, the one the arithmetic above points at) and `:1785`
(`rs.pos_next != rs.logical_pages * P`). Fix 4 instrumented `lookup`, `too_deep`, `pool-probe`,
`tier-floor`, `hybrid-fund` and `restore_pages` but not these three, which is why the fresh boot prints
`prefix miss` twice and then nothing. Pinning which of the three fires needs three added trace lines and
one `ffresh` re-run (~4 minutes) — an engine edit plus rebuild, which the Step-2 HARD STOP forbids me
to make without clearance.

**Wall-time caveat, recorded rather than smoothed.** The `prefix hit` line's `adopted_cells` is
`take * page_tokens` (`hydragen_serve.cpp:2170-2174`), i.e. a real adoption count, but the fresh-boot
walls (`l3b 65000 35.4 s`, `l3b 126000 46.8 s`) and the same-boot warm walls (`f65k t2 34.8 s`,
`f126k t2 77.8 s`) are full-prefill-shaped, while `f32k t2` is 2.8 s. With `--residency-swaps 0` the
whole boot is slower than the Phase-3 L2 legs were (`f65k t1 35.8 s` vs L2 `warmturn 65000 t1 20.7 s`),
so the reuse percentage and the wall time are not telling the same story at 65K and above. I am not
grading reuse on wall time, and I am not claiming the adoption is free.

### P11.4 Step 2 clauses that did not run

Because the chain aborted on the clause-(a) failure, the following Option-A Step 2 clauses are **not
measured** on `b7375ff6…`: (a) cold-vs-restored C=1 token parity (`l3par`), (b) the `OFF` vs `B1`
2-request shared-prefix pair and the pinned `L2c` check, (c) the `C=16` guarded stretch smoke. The
`OFF`-vs-`B1` pair result in §P10 was produced on the retired `3cb057c4…` binary and is not re-graded
here. Clause (d), the Windows terminal-suite parity against the `b076e979` control, is offline work and
is reported separately when both runs land. §P12 reports it.

---

## P12. Phase 4 addendum P12 — fix 5 landed and gated; the L3b restore gate still fails, and the cause moved one level up

Run window 2026-12-21T04:21:49Z (preflight census) → 05:09:31Z (post-diagnostic census) on the Linux RTX 3080 Ti 12 GB test host, boot-id
`ea653ca2-4f60-4d21-9244-87ba70c4d001` asserted before every stage and boot, one frozen binary throughout:
tip `3153bc0b6813cd70ae71b78bc9f0da56b1474476`, `hydragen_serve` md5 `eaafbcfaf9c1acc3b305c81335196fa4` /
sha256 `0b8f73013bfb415407cfa9aec1435e2df5c424d4e49adaad06cd862d4df10491`, `hydragen_v2_core_test` md5
`888ebbffe0bb19fb4c61eb233b2c7132`. No engine file was edited in this addendum — the only repo file changed
is this report; the two changes made on the Linux RTX 3080 Ti 12 GB test host are harness files under `/var/tmp/m9b-logs/live1`.

### P12.0 What fix 5 changed

`3153bc0b` — one file, `engine/src/hydragen/hydragen_serve.cpp`, +49/−5. The hybrid split is now entered on
`hy_restore && E.basin_spill_after > 0 && rs.logical_pages * P > E.basin_spill_after` instead of the
`v2_card_12gib()` gate that never opened on this card (`cudaMemGetInfo` reports 12,155 MiB against the
12,288 MiB window at `bulk_prefill.cpp:380`), and the four previously silent returns in `state_io_adopt`
now name themselves with `need_mib`, `pool_free_mib`, `driver_free_mib`, `card_12gib`.

### P12.1 Step 2 clause scoreboard on this binary

| Clause | Result |
|---|---|
| toggle-OFF `G2`, 8 legs, banks `8c14097c…` / `5994c3dc…` | **PASS** (`stage-54-m9b3-g2.log`) |
| (a) L3a reuse > 95 % **and** L3b `restored_host_arena > 0`, `restores_disk > 0`, reuse > 95 % | **FAIL** (`stage-49-m9b3-l3fix.log`, `stage-rc=2`) |
| (b) cold-vs-restored C=1 token parity (`l3par`) | not run — chain stopped |
| (c) `OFF` vs `B1` 2-request pair (`pair`), pinned `L2c` (`l2cpin`), `C=16` smoke (`c16fix`) | not run — chain stopped |
| (d) Windows terminal-suite parity vs the `b076e979` control | **PASS**, 36/36, `NEW=[] GONE=[]` |
| Step 3 default-ON flip + post-flip re-gate | **not started** (HARD STOP) |

### P12.2 Pre-live gates on the fix-5 tip

Windows `W1-Rel` targeted build (`m9b_fix5_targets2.log`, 2026-12-20 20:44): RC=0, zero warnings in owned
files; `hydragen_v2_core_test.exe --unit` → `unit: PASS (0 failures)`.

Windows terminal suite, head vs control — re-derived here from the two logs rather than relayed:
`m9b_term_head.log` (250,507 B, 2026-12-20 19:51, 1878.12 s) and `m9b_term_ctrl2.log` (250,520 B,
2026-12-20 20:52, 1722.51 s) end with the identical line:

    9 failed, 2923 passed, 90 skipped, 2 warnings, 27 errors, 438 subtests passed

The `FAILED`/`ERROR` name sets are 36 entries each and set-equal: `NEW = []`, `GONE = []`.

The Linux RTX 3080 Ti 12 GB test host G1 (`stage-48-m9b3-g1.log`): `GATE1 PASS: partition gpu^cpu=280, failing set exactly
{cuda_spill_guard ple_parity}`, `GATE1 RC=0`, `--unit` r1 = r2 = 0, rep-diff 0.

### P12.3 Toggle-OFF G2 on the fix-5 binary — PASS

`stage-54-m9b3-g2.log`, holder `m9b-phase2`, 2026-12-21T04:22:15Z → 04:29:16Z. All eight legs ran on md5
`eaafbcfaf9c1` before exec and after teardown. `bx_pin`/`bl_pin` →
`8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d` PASS; `bx_up`/`bl_up` →
`5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae` PASS; self-reproduction r1==r2 PASS ×4;
posture PASS ×8; `n_T=128`, `nan=0`, `prompts=4`.

    VERDICT: PASS
    DONE-M9B-G2
    [m9b2-wrap] 2026-12-21T04:29:16Z stage-rc=0
    [m9b2-wrap] 2026-12-21T04:29:16Z lock-released

The default-off byte-identity claim is therefore graded against the binary that was then measured, not
against a retired one.

### P12.4 Step 2 clause (a): the gate still fails, and fix 5 is measurably not a no-op

`m9b3_chain2.sh` ran `l3fix` as `stage-49-m9b3-l3fix.log` (2026-12-21T04:30:58Z → 04:43:18Z). Per-boot
`state_io` census lines, verbatim (`rha` = `restored_host_arena`, `sdh` = `spilled_direct_host`):

    f32k  state_io on=1 disk=1 spills_host=8  spills_disk=18 restores_host=1 restores_disk=0 pages_spilled=18384 pages_restored=3072 checksum=0 leaks=0 sdh=24204 sdh_mib=1654.6 rha=12   rha_mib=0.8
    f65k  state_io on=1 disk=1 spills_host=11 spills_disk=25 restores_host=0 restores_disk=0 pages_spilled=29856 pages_restored=0    checksum=0 leaks=0 sdh=44736 sdh_mib=3058.1 rha=0    rha_mib=0.0
    f126k state_io on=1 disk=1 spills_host=12 spills_disk=25 restores_host=0 restores_disk=3 pages_spilled=45072 pages_restored=9216 checksum=0 leaks=0 sdh=68328 sdh_mib=4670.9 rha=5328 rha_mib=364.2
    ffresh state_io on=1 disk=1 spills_host=0 spills_disk=0 restores_host=0 restores_disk=0 pages_spilled=0 pages_restored=0 checksum=0 leaks=0 sdh=0 sdh_mib=0.0 rha=0 rha_mib=0.0

This is the first time in the campaign that any restore counter is non-zero: on the fix-4 binary every boot
reported `restores_disk=0`, `restored_host_arena=0`, `pages_restored=0` (§P11.3). The `f126k` boot restored
9,216 pages / 364.2 MiB through the host arena and read 3 manifests off disk. Fix 5's band trigger works
when the boundary the lookup hands back is deep enough.

The graded boot is still the failure, unchanged in outcome:

    HARD-STOP after boot ffresh ["ffresh-hybrid-restore-never-fired(restored_host_arena=0)", "ffresh-disk-restore-never-fired(restores_disk=0)", "ffresh-disk-read-zero(disk_read_mib=0.0)", "ffresh-pages-restored-zero(pages_restored=0)"] - stage not continued
    VERDICT: FAIL ffresh-hybrid-restore-never-fired(restored_host_arena=0),ffresh-disk-restore-never-fired(restores_disk=0),ffresh-disk-read-zero(disk_read_mib=0.0),ffresh-pages-restored-zero(pages_restored=0)
    [m9b3-wrap] 2026-12-21T04:43:18Z stage-rc=2
    [m9b3-chain2] 2026-12-21T04:43:18Z CHAIN-STOP after l3fix (rc=2)

The reuse half of clause (a) passed: best `reuse_pct` per L3a shape 99.85 (32,500), 99.94 (65,000), 99.96
(126,000), and no reuse clause appears in the HARD-STOP list. Zero-defect set held on all four boots:
`checksum=0 leaks=0`, `refused=0/0/0/0`, `spin=0 split=0`, no `SIO RESTORE FAIL`, no `cublasCreate`,
`leaks=0` across `PagedKvPool` / `BasinKvHostArena` / `StateIOService`.

### P12.5 The fresh-boot refusal is now named — fix 5's instrumentation did its job

`logs/ffresh.eng.log`, the six runtime prefix lines of that boot:

    62:prefix miss: slot 0 prompt 65124 radix_pages 0 walk_cap 1017 walked 0 present 0 pos_mismatch 0 entries 0 pinned_pages 0
    63:prefix sio-refuse shipped-fundable: slot 0 prompt 65124 logical_pages 224 need_mib 184 pool_free_mib 0 driver_free_mib 1200 card_12gib 0
    64:prefix miss: slot 0 prompt 65124 radix_pages 0 walk_cap 1017 walked 0 present 0 pos_mismatch 0 entries 0 pinned_pages 0
    617:prefix hit: slot 0 prompt 65190 radix_pages 0 adopted_pages 1018 adopted_cells 65152 entries 3 pinned_pages 3192
    619:prefix hit: slot 0 prompt 126124 radix_pages 0 adopted_pages 1008 adopted_cells 64512 entries 3 pinned_pages 3192
    1119:prefix hit: slot 0 prompt 126190 radix_pages 0 adopted_pages 1971 adopted_cells 126144 entries 6 pinned_pages 7068

The refusal is `shipped-fundable`, and the boundary it priced is `logical_pages 224`. The arithmetic closes:
224 × 64 = 14,336 tokens against `HG_BASINKV_SPILL_AFTER = 24576` (`hydragen serve basinkv arm: …
spill_after=24576`), so fix 5's new band condition `rs.logical_pages * P > E.basin_spill_after` is **false**
for the boundary the lookup returned, `n_host` stays 0, the hybrid path is never entered, and the shipped
VRAM-only pre-check (`v2_sio_restore_fundable`, `hydragen_serve.cpp:1756`) decides on `pool_free_mib 0` — a
fresh boot has an empty parked pool, so it refuses. `need_mib 184` is 224 pages × the 0.820 MiB slot the arm
prints at boot. The three later `prefix hit` lines are in-boot adoptions from the tier this boot itself
filled, not disk restores: the boot's exit census is `spills_disk=0 … disk_read_mib=0.0
restored_host_arena=0`, and its park dir census is unchanged
(`before={"files": 42195…}` → `after={"files": 42195…}`).

The question is no longer "why is the hybrid branch not entered". It is "why did `lookup_prefix` hand back a
224-page boundary when a 1,017-page boundary for the same conversation is sitting in the park dir".

### P12.6 Park-dir forensics (read-only; three staged scripts, no engine file touched)

`m9b3_parkaudit.py`, `m9b3_manifest_probe.py`, `m9b3_chaincheck.py` in `/var/tmp/m9b-logs/live1` parse
`CkptFileHdr` (`state_io_service.cpp:37`, 72 B) and the page-file naming law (`page_file_path`,
`state_io_service.cpp:330`). The retained park holds 27 manifests, 42,168 page files, 4,593.6 MiB.

1. **The deep manifest is there and complete.** `76f8f58f65469732.bin`, `pos_next 65088`, `n_logical 1017`,
   `n_keys 12204`: `missing_pages=0/12204`. All 27 manifests report `missing_pages=0`.
2. **`chain_ok`'s per-layer test is not the blocker.** Every manifest carries identical page keys across the
   12 QSA layers (`per_layer_keys_identical=yes`, `bad_pages=0` in all 27), so the
   `page_keys[i*Q+q] == chain[i]` loop (`state_io_service.cpp:870-874`) has nothing to reject on key shape.
3. **The 65K conversation's chain has only three boundaries filed.** Grouping by `chain[0]` and testing
   prefix-consistency: the 65K/126K family (`chain[0]=bf45216239e5ca83`) holds `14336 (224 pages)`,
   `65088 (1017)`, `65152 (1018)`, `126080 (1970)`, `126144 (1971)`, plus a set of `32512/32576/32640`
   manifests that **diverge from the 65K chain at page 508 (token 32,512)** — they belong to the churn wave,
   which shares the fixture's first 32,512 tokens. Between 225 and 1,016 pages on the 65K chain there is
   **nothing filed at all**.
4. **The token law explains the depth.** Measured prompt sizes: turn-1 shape 65,068 tokens
   (`turn1_prompt_tokens` in `logs/board-l3fix.json`, confirmed by `l3t1` below), the 3-message conversation
   65,124. `lookup_prefix` caps its walk at `max_pages = n / P` (`state_io_service.cpp:838`), so a
   65,068-token request can never probe past k=1016, and the 1,017/1,018-page manifests — filed by the
   **turn-2** request, whose prompt is 65,124 — are out of its range. For the 65,124-token request k=1017 is
   in range, the manifest exists, and its pages are all present; the boot still returned 224.

### P12.7 Diagnostic boot `d-t1` (harness-side `l3diag` plan, `stage-55-m9b3-l3diag.log`)

To separate "the deep manifest is unfoundable" from "the 3-message conversation path misses it", one leg and
one plan were added to the Linux RTX 3080 Ti 12 GB test host board (`m9b3_board.py`, staged harness file; `m9b3_board.py.pre-l3diag`
kept): a fresh boot on the **retained** park dir that posts only the fixture's first message — the exact
turn-1 shape. Not graded; the census is the answer.

     l3t1 65000 s 35.8 prompt_tokens 65068 …
     62:prefix miss: slot 0 prompt 65068 radix_pages 0 walk_cap 1016 walked 0 present 0 pos_mismatch 0 entries 0 pinned_pages 0
     63:prefix sio-refuse shipped-fundable: slot 0 prompt 65068 logical_pages 224 need_mib 184 pool_free_mib 0 driver_free_mib 1200 card_12gib 0
     BOOT-OK d-t1 secs 62 … sio {"sio_spills_disk": 0, "sio_restores_disk": 0, "sio_spilled_direct_host": 0, "sio_restored_host_arena": 0, "sio_checksum_fails": 0, "sio_leaks": 0}

For this shape the answer is fully explained by the cap: k=1017 is out of range, the deepest filed boundary
on the chain is 224, and 224 is below the band. It does not discriminate the 65,124-token case.

### P12.8 What is located, and the one link that is still not measured

Located, by measurement:

- fix 5's band trigger fires (`f126k`: `restores_disk=3`, `restored_host_arena=5328`, `pages_restored=9216`);
- the fresh-boot refusal is the shipped VRAM-only pre-check, priced on a 224-page boundary that is below
  `basin_spill_after`, with `pool_free_mib 0`;
- the park dir holds the deep manifest with every page file present, so this is not a lost-page, checksum
  or eviction problem (`checksum_fails=0` everywhere);
- a turn-1-shaped request cannot reach the deep boundary at all (`max_pages` cap), and in this fixture
  family the deep boundaries were filed only by the turn-2 shape.

Not measured, and not claimed: whether the fresh 65,124-token request's own page-hash chain actually reaches
`chain[1016] == 76f8f58f65469732` or diverges somewhere between page 224 and page 1016. The park artifacts
cannot discriminate, because nothing is filed on that chain between 225 and 1,016 pages (the prefix cache
keeps three boundaries per conversation — `prefix cache: on (12 conversations, 3 boundaries each, 65536
pinned KV tokens…)`), so the walk falls to 224 in both worlds. Pinning it needs one `prefix_trace()` line
inside `lookup_prefix` printing `k` and `bkey` per probe (an engine edit plus rebuild), or a park fixture
that holds an intermediate boundary on the same chain.

Three candidate next moves, for the coordinator to rule on — none taken here:

1. Instrument `lookup_prefix` (`state_io_service.cpp:850-897`) with a per-probe trace and re-run one
   ~4-minute fresh boot; that names the exact probe that rejects the 1,017-page manifest.
2. Re-gate with a fresh-boot shape whose `max_pages` reaches the filed deep boundary — the current `l3b`
   turn-1 half is 56 tokens short of 1,017 pages, and the refusal is logged on that lookup.
3. Rule on the shipped pre-check itself: on a fresh boot the parked pool is always empty
   (`pool_free_mib 0`), so `v2_sio_restore_fundable` refuses every disk-tier restore regardless of the
   hybrid posture. That is a policy question about the lever-off path, not about fix 5.

### P12.9 Rig state

Step 3 (the `HG_M9B_*` default-ON flip and its post-flip re-gate) was **not started**, per the HARD STOP.
Verified clean at 2026-12-21T05:09:31Z: `CENSUS … label=post-l3diag serve=0 serverpy=0`, `~/g9/bench.lock`
absent (`LOCK_FREE`), nothing listening on 8181, GPU `0 %, 9 MiB, 260.00 W`, boot-id still
`ea653ca2-4f60-4d21-9244-87ba70c4d001`, serve md5 still `eaafbcfaf9c1acc3b305c81335196fa4`. The park dir
`/var/tmp/m9b-logs/live1/park-l3` (42,195 files, 4,593.6 MiB) is retained as the evidence set behind §P12.6.

---

## P13. Phase 4 addendum P13 — the board was asking for thinking-off in a key the engine never reads; with that fixed the L3b disk restore fires at 1,969 pages, and two new questions open

Frozen binary throughout: `eaafbcfaf9c1acc3b305c81335196fa4` (fix-5 tip `3153bc0b`), re-asserted by
`m9b3_wrap.sh`'s EXE-MD5 pre-flight on every stage in this addendum. Boot pin
`ea653ca2-4f60-4d21-9244-87ba70c4d001`, clamp 260.00 W / `[210, 1650] MHz`, unchanged. **No engine code was
changed in Phase 4** — every edit below is in the staged the Linux RTX 3080 Ti 12 GB test host harness file.

### P13.1 The key law: `enable_thinking` at the top level is not a key the engine reads

`serve/frontend.py:567 openai_to_messages` builds the template kwargs from exactly three request fields —
`reasoning_effort`, `reasoning.effort`, and `chat_template_kwargs` — and never consults a top-level
`enable_thinking`. The board's `post()` had been sending `"enable_thinking": False` at the top level of the
payload, plus `"reasoning_budget_tokens": 64`. Both were silently accepted; neither was read as intended.
Thinking stayed ON on every `no_think=True` leg, and the 64-token budget was read (`Service.reasoning_budget`
takes `reasoning_budget_tokens` first) and applied.

Proof at the frontend, no GPU and no boot:

     OLD payload template kwargs: {}
     NEW payload template kwargs: {'enable_thinking': False}

The old payload is the first line: an empty kwargs dict, i.e. the template's default, which for this model is
thinking ON. The new payload — `chat_template_kwargs: {"enable_thinking": false}` plus
`reasoning_effort: "none"` (which `effort_kwargs` maps to `{"enable_thinking": False}`) plus
`reasoning_budget_tokens: 0` (`Service.reasoning_budget` returns `None` at `<= 0`, so a configured budget
cannot re-open a thinking block) — is the second.

The token arithmetic this was hiding, side by side on the same fixture:

| leg | pre-fix (thinking ON) | post-fix (thinking OFF) |
|---|---|---|
| 65K turn-1 prompt | 65,068 | 65,028 |
| 65K turn-2 prompt | 65,134 (**+66**) | 65,070 (**+42**) |
| 126K turn-1 prompt | — | 126,028 |
| 126K turn-2 prompt | — | 126,070 |

The +66 was the thinking block, and the 40-token gap in the *prompt* itself is the think opener the template
adds to the generation prompt. Either one breaks the page-hash chain a restore lookup walks, which is exactly
the `logical_pages 224` pricing in `ffresh.eng.log:63` (§P12.6) and the `walked 0 present 0` in §P12.7.

### P13.2 The gate that has failed five fixes now fires

`deep2` (`stage-57-m9b3-deep2.log`) — one writer boot at 126K into a wiped `--park`, then a fresh boot against
that retained park. Warm follow-up, same boot:

     l3a 126000 t1 74.5 t2 1.0 reuse [{"kind": "miss", "prompt": 126070, … "walked": 0, "present": 0, "reuse_pct": 0.0},
       {"kind": "state_io_hit", "prompt": 126070, "adopted_pages": 1969, "adopted_cells": 126016, "reuse_pct": 99.96, "from_host": 17743, "from_disk": 5885}]

Fresh boot, `E.ckpt` empty at request #1 — the clause Option-A Step 2 exists to prove:

     l3b 126000 s 11.5 … {"kind": "state_io_hit", "prompt": 126070, "adopted_pages": 1969, "adopted_cells": 126016,
                          "reuse_pct": 99.96, "from_host": 0, "from_disk": 23628}
     BOOT-OK hfresh secs 70 basin {"basin_pages_spilled": 0, …} sio {"sio_spills_disk": 0, "sio_restores_disk": 1,
                          "sio_spilled_direct_host": 0, "sio_restored_host_arena": 20556, "sio_checksum_fails": 0, "sio_leaks": 0}
        state_io on=1 disk=1 spills_host=0 spills_disk=0 restores_host=0 restores_disk=1 pages_spilled=0
                   pages_restored=3072 checksum=0 leaks=0 sdh=0 sdh_mib=0.0 rha=20556 rha_mib=1405.2
     VERDICT: PASS

`adopted_pages 1969` / `adopted_cells 126016` is the clean pre-think prompt boundary — 126,016 = 1,969 × 64 —
the depth §P12.8 named as unreachable. It is reached because the request's own chain now hashes to the chain
the manifest was filed under. `pages_spilled=0` on that boot satisfies GO Step 2 (2) verbatim ("pages_spilled
== 0 (0 prior `copy_page_from_kv`)"): §385 `ever_spilled()` is met by the park's `populated_`, not by a
same-boot spill. `from_host 0` with `from_disk 23628` says the pages came off disk straight into
`BasinKvHostArena`, which is the B3 hybrid path fix 5 was written for.

`deep3` (`stage-61-m9b3-deep3.log`) repeats it with both chains in the park and every boot pinned
`HG_RES_ASYNC=0`:

     l3b 126000 s 11.6 … state_io_hit adopted_pages 1969 adopted_cells 126016 reuse 99.96 from_host 0 from_disk 23628
     l3b  65000 s  1.0 … state_io_hit adopted_pages 1016 adopted_cells  65024 reuse 99.93 from_host 0 from_disk 12192
     BOOT-OK ifresh … sio {"sio_spills_disk": 0, "sio_restores_disk": 2, "sio_spilled_direct_host": 0, "sio_restored_host_arena": 20556, …}
     VERDICT: PASS

65,024 = 1,016 × 64 at the 65K depth, and a 65,070-token prompt served in **1.0 s**. The 126K restored answer
sha is `6e4e7930e4c45921…` in `deep2` and `6e4e7930e4c45921…` again in `deep3` — the restore path is
reproducible across boots.

### P13.3 Two reuse misses, and the tier rule that causes them

The graded `l3fix` and `l3fix2` stages hard-stopped on the warm-reuse bar:

     stage-49  HARD-STOP after boot f32k  ["f32k-warm-reuse-below-bar(best=88.03 pct, bar 95.0)"]
     stage-56  HARD-STOP after boot g65k  ["g65k-warm-reuse-below-bar(best=44.06 pct, bar 95.0)"]

Both misses are the same shape, and the engine source names the rule. `ck_adopt` walks the prompt's own
page-chain down from `cap` and takes the deepest record `E.ckpt` holds (`hydragen_serve.cpp:2177-2193`, the
fix-3 walk). The off-lane tier is consulted **only if that walk found nothing at all**:

     if (take == 0) { … if (E.state_io_on && !r.sio_adopt_attempted) { … return state_io_adopt(E, r); } }
                                                                  // hydragen_serve.cpp:2204-2211

So one shallow record anywhere on the chain short-circuits the disk tier. In both failing boots the walk
stopped at **448 pages = 28,672 tokens** — a record belonging to the churn wave, which shares the fixture's
first 32,512 tokens with the target chain (§P12.6 item 3 already located that divergence point). The churn
legs in `g65k` ran at prompt 32,520 even though the leg asked for 65,000: `churn_prompt_tokens` is
`[32520] × 5` at every depth, so the fixture caps the churn width at ~32.5K. At 126K in `deep2` the walk found
`walked 0 present 0` — nothing at any depth — fell through to `state_io_adopt`, and reuse was 99.96.

The bar is therefore satisfiable at 126K and not at 32K/65K **with this fixture**, because at the shorter
depths the churn's shallow record survives on the shared prefix. That is a fixture/tier interaction, not a
regression: the same clause under the same harness passed at 126K in two independent boots.

### P13.4 `require_reuse` was never measuring the follow-up

Disclosed because it changes how §P11/§P12's "95% warm reuse" reads. The clause takes the max over *every*
trace row recorded in the boot, and the churn legs contribute their own rows. In the pre-fix run the 126K
boot's own turn-2 row was:

     l3a 126000 … reuse [{"kind": "hit", "prompt": 126124, "adopted_pages": 508, "adopted_cells": 32512, "reuse_pct": 25.78, …}]

25.78 pct — and the boot still passed, because churn-vs-churn rows (32,520-token prompts adopting 508 pages,
99.9 pct) carry the max. **[Superseded by §P14.1 — this attribution is wrong.]** The row that carried the max
was a reasoning-close **retry** at prompt 126190 / 126,144 cells / 99.96 pct; the churn wave runs before the
trace window opens, so churn rows never entered `l3a_reuse` at all. The same holds at 65K, whose first row was
a 0.0 miss. The post-fix 126K numbers in §P13.2 are the first time the bar was met by the follow-up request
itself.

### P13.5 The remaining Option-A stages, on the corrected posture

All three pass on the frozen binary with the corrected request shape (`stage-58` / `stage-59` / `stage-60`,
`m9b3_chain3.sh`, each rc=0):

- `pair` — `pair-off` (lev off) and `pair-b1` both BOOT-OK, `VERDICT: PASS`.
- `l2cpin` — `VERDICT: PASS`, with cold-vs-warm token-exact at all three depths:
  `L2C-PARITY plen 32500 cold b326a052f3c310f5 vs warm b326a052f3c310f5 -> IDENTICAL`,
  `plen 65000 cold 474a1e110db24e3f vs warm 474a1e110db24e3f -> IDENTICAL`,
  `plen 126000 cold 474a1e110db24e3f vs warm 474a1e110db24e3f -> IDENTICAL`.
- `c16fix` — `c16 wall 66.7 errs 0 ok 16`, `needles=12/12`, `ttft_ms=8215.0 prefill_tps=2040.6`,
  `vram_peak=11879`, `basin_pages_spilled 4947 / bytes_d2h 4058.1 MiB / sio_spilled_direct_host 95976`,
  `oom_lines 0`, `VERDICT: PASS`.

### P13.6 The open question: is the restored answer the same answer?

`deep3` pins every boot at `HG_RES_ASYNC=0` and still reports, for the same conversation:

     i65k  warm turn-2 sha 37b2c4accfbc6da9   vs   ifresh l3b 65000  sha d575a3a0a0f7d03d   DIFFER
     i126k warm turn-2 sha 8cebae1d9349c676   vs   ifresh l3b 126000 sha 6e4e7930e4c45921   DIFFER

That comparison is **not** clean, and the harness says why: `i126k`'s warm leg adopted 448 pages (§P13.3)
while `ifresh` adopted 1,969 off disk, so the two shas compare two different adoption depths. The pre-fix
run's one `MATCH` (`ffresh l3b 65000 sha 562d34d33fe85823 == warm`) is not evidence either way — in that run
the restore never fired, so both sides were full re-prefills.

`deep5` (`stage-62-m9b3-deep5.log`) tried to isolate it — `kfull` posts the conversation on a fresh boot with
the park wiped and `E.ckpt` empty (nothing adoptable anywhere, a full re-prefill, the reference answer),
`kwrite` writes the chain's manifests to disk, `krest` posts the same conversation on a fresh boot against that
park. **The reference leg is void**: `kfull`'s engine exited before serving anything —

     l3b 126000 s 0.0 sha 61e933d71851dddf trace []
     err: <urlopen error [Errno 111] Connection refused]        # census: requests 0, basinkv pages_spilled 0

— so the stage's `L3-PARITY plen 126000 kfull krest -> DIVERGENCE (61e933d71851dddf 6e4e7930e4c45921)` compares
an answer against an error string. It is not an exactness result and is recorded here only so the verdict is
not misread. `krest` itself behaved: `state_io_hit adopted_pages 1969 … from_disk 23628`, sha `6e4e7930…`.

`deep6` (`stage-63-m9b3-deep6.log`) isolates the question inside **one** boot, where async, fixture, prompt and
depth are fixed by construction: the identical 126,070-token request posted twice on one fresh boot.

     62:prefix miss: slot 0 prompt 126070 radix_pages 0 walk_cap 1969 walked 0 present 0 … entries 0 pinned_pages 0
     63:prefix state_io hit: slot 0 prompt 126070 adopted_pages 1969 adopted_cells 126016 from_host 0 from_disk 23628
     66:prefix miss: slot 0 prompt 126070 radix_pages 0 walk_cap 1969 walked 0 present 0 … entries 0 pinned_pages 0
     67:prefix state_io hit: slot 0 prompt 126070 adopted_pages 1969 adopted_cells 126016 from_host 0 from_disk 23628
     l3b 126000 s 11.4 sha 6e4e7930e4c45921        l3b 126000 s 1.1 sha 6e4e7930e4c45921
     sio {"sio_restores_disk": 2, "sio_restored_host_arena": 20556, "sio_checksum_fails": 0, "sio_leaks": 0}
     VERDICT: PASS

**The disk restore is bit-stable.** The same sha comes back twice in one boot and, across the whole addendum,
five times in four separate boots (`deep2 hfresh`, `deep3 ifresh`, `deep5 krest`, `deep6` ×2), at 11.4 s then
1.1 s. What is *not* measured is the comparison `deep3` appeared to make: a request that re-prefills pages
448…1,016 versus one that restores them. The restore path is deterministic; whether restored pages are
numerically equivalent to recomputed pages is still open, and it needs the cold reference leg to actually
serve — a 126K full re-prefill with nothing adoptable did not survive its own boot on this card.

### P13.7 Harness changes on the Linux RTX 3080 Ti 12 GB test host

All in the staged file `/var/tmp/m9b-logs/live1/m9b3_board.py`; the pre-fix version is kept as
`m9b3_board.py.bak-m9bstep2`. Board md5 `a0349daa28954d6c293d846f0af66f02` → `005cabe821ce3c5979006e17b174ceff`;
`python3 -m py_compile` clean at each upload; the engine binary md5 is unchanged and re-pinned by the wrapper
on every stage.

1. `post()` — thinking-off now goes through the keys the engine reads (`chat_template_kwargs.enable_thinking`,
   `reasoning_effort: "none"`, `reasoning_budget_tokens: 0`). `reasoning_budget_tokens: 64` is kept **only** on
   thinking-ON legs, so the P1-SHAPE bank anchor posture (`no_think=False`) is byte-unchanged.
2. `l3a` Turn 1 `max_tokens` is now a leg field (`l3a:<plen>:<maxtok>:<nothink>:<t1tok>`, default 16) so the
   stage log shows which posture a boot ran. At 16 the answer never opens a new page (65,068 % 64 = 44 and
   65,068 + 16 < 65,088 pre-fix; measured 65,028 / 126,028 post-fix), so the deepest manifest the boot can
   save — and therefore the deepest one §358(d) spills — is the clean prompt boundary, 1,016 / 1,969 pages.
3. `ffresh` and both `l3par` boots run **126K first**: on a fresh boot `E.ckpt` starts empty and
   `sio pages_spilled` stays 0, so the deep restore can only come off the park disk.
4. New hard clause `require_no_spill` grades `sio_pages_spilled == 0` on the fresh-boot leg (the `sio_`
   counter, not `basin_pages_spilled`, which legitimately moves), and the `L3-RESTORE` evidence line now
   prints `pages_spilled=`.
5. Diagnostic plans `l3fix2`, `l3a96`, `deep2`, `deep3`, `deep5`, `deep6` added, and `m9b3_chain3.sh` added to
   run the three remaining Option-A stages without stopping at the first failure. No graded plan's clauses were
   relaxed: `l3fix` still carries `require_reuse=95.0` on all four boots, and it still hard-stops.

### P13.8 Step 3 was not executed, and the two rulings it needs

Step 3 (the `HG_M9B_*` default-ON flip in `hg_env.hpp` and its post-flip re-gate) was **not started**: the
Option-A Step-2 suite is not strict zero-fail — `l3fix` hard-stopped at 32K (88.03) and `l3fix2` at 65K
(44.06). The clauses that decide the lever's value all pass; the two that fail are reuse bars at the shorter
depths, and §P13.3 locates the cause in the tier rule plus this fixture's shared churn prefix.

Two rulings for the coordinator, neither taken here:

1. **The reuse bar's shape.** Either grade reuse on the follow-up row only (which at 126K is 99.96 and at
   65K/32K is 44.06/88.03 for the §P13.3 reason), or re-shape the churn so it cannot leave a record on the
   target chain (distinct fixture prefixes per group, or a churn width that actually reaches the leg's depth —
   `make_equal_prompts` currently caps it at ~32.5K). Relaxing the bar to 44 pct would be the wrong fix: it
   would grade the churn. **[§P14.1: the old passes were carried by a reasoning-close RETRY row, not by churn
   rows — the churn wave runs before the graded trace window opens.]**
2. **Restore exactness.** `deep6` shows the restore path is bit-stable (same sha twice in one boot, five
   observations across four boots), so the `deep3` warm-vs-fresh sha gap is an adoption-**depth** difference,
   not restore instability. The open half is whether restored pages equal recomputed pages: `deep5`'s cold
   reference leg never served, and a 126K full re-prefill with nothing adoptable did not survive its own boot
   on this 12 GiB card. If the coordinator wants that number, the leg needs a depth the card can prefill cold
   (65K) rather than 126K.

### P13.9 Rig state

Verified clean at 2026-12-21T07:01:44Z: `CENSUS … serve=0 serverpy=0`, `~/g9/bench.lock` absent
(`LOCK_FREE`), nothing listening on 8181, GPU `0 %, 9 MiB, 260.00 W` with SM clock at the locked 210 MHz
floor, boot-id still `ea653ca2-4f60-4d21-9244-87ba70c4d001`, serve md5 still
`eaafbcfaf9c1acc3b305c81335196fa4`. The park dir `/var/tmp/m9b-logs/live1/park-l3` now holds 35,848 files /
2.8 GiB — the `deep6` evidence set, which is what makes the 1,969-page fresh-boot restore re-runnable without a
writer boot. The prior attempt's cited artifacts were archived to `logs/attempt-p12-thinking-on/` (23 files)
**before** any of them were overwritten, and the pre-fix board is at `m9b3_board.py.bak-m9bstep2`.

---

## P14. Phase 4 addendum P14 — the coordinator's two gates: gate 1 PASSES, gate 2 diverges at both depths, Step 3 stays withheld

Frozen binary unchanged throughout: `eaafbcfaf9c1acc3b305c81335196fa4`, re-pinned by the wrapper on stages
64-66. Boot pin `ea653ca2-4f60-4d21-9244-87ba70c4d001`, clamp 260.00 W / `[210, 1650]`. **Still no engine code
change in Phase 4** — every edit is in the staged the Linux RTX 3080 Ti 12 GB test host harness.

### P14.1 Correction: §P13.4's attribution of the old passes was wrong

The archived pre-fix rows say something different from what §P13.4 claimed. Every row in `l3a_reuse` belongs to
the follow-up family — the churn wave runs before `mark2 = trace_mark(r)`, so churn rows never enter the window
at all — and each boot recorded a **pair** of attempts, the second exactly 66 tokens longer than the first:

     f32k    prompt  32624 cells  32512 pct 99.66   then prompt  32690 cells  32640 pct 99.85
     f65k    prompt  65124 cells      0 pct  0.00   then prompt  65190 cells  65152 pct 99.94
     f126k   prompt 126124 cells  32512 pct 25.78   then prompt 126190 cells 126144 pct 99.96

The +66 is the thinking block: with thinking ON, `reasoning_close_retry` re-posted the request with the block
appended, and that prompt extended turn 1's own checkpoint chain, so the retry adopted the whole chain
(1,018 / 1,971 pages). At 65K and 126K the boot's pass is carried entirely by that **retry** row — the
first-attempt row is 0.00 and 25.78. At 32K the first attempt cleared the bar on its own. So §P13.4's
underlying point survives — a boot-max grading hid the first-attempt follow-up row — and the ruling's
follow-up-row-only grading is still the right remedy, but the mechanism named there (churn-vs-churn rows) is
superseded by this one.

### P14.2 Gate 1 — PASS (`stage-64-m9b3-gate1.log`, plan `gate1`, rc=0)

Churn conversations now carry distinct headers (`UNRELATED-CHURN-<k>: `), which removes the shallow sibling
`make_equal_prompts` used to plant on the target's own page chain. The ckpt walk now reports `walked 0
present 0` and the off-lane tier answers, graded strictly on the follow-up row (the row whose `prompt` equals
that leg's `turn2_prompt_tokens`), per leg:

     FOLLOWUP-REUSE  65000-r1 prompt  65070 kind state_io_hit cells  65024 pct 99.93 from_host 11635 from_disk   557
     FOLLOWUP-REUSE 126000-r1 prompt 126070 kind state_io_hit cells 126016 pct 99.96 from_host 11635 from_disk 11993

Both clear the 95.0 bar. A new clause `followup-not-state-io-hit` hard-fails if that row was served by a
surviving RAM record instead of the hybrid restore, so the bar cannot be met without the restore actually
engaging. Boot counters clean: `basin_leaks 0`, `sio_leaks 0`, `sio_checksum_fails 0`,
`basin_ckpt_refused 0`, `oom_lines 0`, `VERDICT: PASS`.

### P14.3 Gate 2 — FAIL, divergence at BOTH depths (`stage-65-m9b3-gate2.log`, plan `gate2`, rc=2)

Two boots, same stored conversation, C=1, `HG_RES_ASYNC=0`, residency pinned, thinking off, `max_tokens=96`.
`p-cold` carries **no `--park`**, so the disk tier is unarmed and nothing is adoptable anywhere; `p-warm` is a
fresh boot on the park gate 1 wrote.

     p-cold  requests 2   park_cli False   l3b 126000 s 74.7 prompt 126070 completion 5 sha b326a052f3c310f5
                                          l3b  65000 s 32.6 prompt  65070 completion 6 sha 37b2c4accfbc6da9
             (trace rows all kind=miss, ckpt_entries 0 — a genuine full re-prefill at both depths)
     p-warm  requests 2   park_cli True    state_io_hit 1969 pages / 126016 cells / 99.96 pct / from_disk 23628
                                          state_io_hit 1016 pages /  65024 cells / 99.93 pct / from_disk 12192
             LEG-REUSE 126000 pct 99.96   LEG-REUSE 65000 pct 99.93
             pages_spilled=0  restores_disk=2  restored_host_arena=20556  disk_read_mib=1825.2
             checksum_fails=0  leaks=0  basin_ckpt_refused=0

     L3-PARITY plen 126000 p-cold p-warm -> DIVERGENCE (b326a052f3c310f5 6e4e7930e4c45921)
     L3-PARITY plen  65000 p-cold p-warm -> DIVERGENCE (37b2c4accfbc6da9 d575a3a0a0f7d03d)
     VERDICT: FAIL l3-parity-divergence-126000,l3-parity-divergence-65000

The new `require_served` clause passed on both boots — `requests 2`, no `err`, no `empty`, non-zero
`prompt_tokens` and `completion` on every leg — so unlike §P13.6's `deep5` this is a comparison of two real
answers, not an answer against an error string.

### P14.4 What the divergence actually is (`stage-66-m9b3-gate2t.log`, plan `gate2t`)

Same two postures at 65K with the answer text recorded:

     t-cold  prompt 65070 completion 6 sha 37b2c4accfbc6da9   "Expert cache window residency policy"
     t-warm  prompt 65070 completion 5 sha d575a3a0a0f7d03d   "Expert cache residency policy"

The restored path drops the word **window**. It is deterministic, not noise: the same two shas come back in
`gate2` and `gate2t`, and the restore-side sha equals gate 1's same-boot restore at 65K
(`conv-l3-65000.json turn2_sha = d575a3a0…`). At 126K there are **three** distinct answers for one prompt:

| KV source | adopted_cells | sha |
|---|---|---|
| cold re-prefill, no park | 0 | `b326a052f3c310f5` |
| same-boot hybrid restore, `from_host 11635 + from_disk 11993` | 126016 | `92e34ca5f1113bf6` |
| fresh-boot restore, `from_host 0 + from_disk 23628` | 126016 | `6e4e7930e4c45921` |

So the answer depends on which tier supplied the pages, and on whether they were supplied at all. Restored KV
is not numerically equivalent to recomputed KV, and host-arena pages are not equivalent to disk pages.

### P14.5 Harness changes on the Linux RTX 3080 Ti 12 GB test host

Board md5 `005cabe821ce3c5979006e17b174ceff` → `129c4d8ab7eba9c6bcf081cc2caa4725` (intermediate
`6e52486d2ca5aa9fa1e9f078dc691289` after the churn and grading edits). `py_compile` clean at each upload; the
engine binary md5 unchanged.

1. `l3a` churn gets distinct `UNRELATED-CHURN-<k>: ` headers.
2. New clause `require_followup_reuse` — per leg, only the row whose `prompt` equals that leg's
   `turn2_prompt_tokens`; plus `followup-not-state-io-hit` and `followup-row-missing`.
3. New clause `require_leg_reuse` — the same bar applied per `l3b` leg instead of as a boot max.
4. New clause `require_served` — fails a boot that served zero requests, or a leg with `err`, `empty`,
   zero `prompt_tokens` or zero `completion`. This is what makes §P14.3 trustworthy and what would have
   caught `deep5`'s void leg.
5. `l3b` now records the answer text (diagnostic only, never graded).
6. Plans `gate1`, `gate2`, `gate2t`; driver `m9b3_chain4.sh` (first-fail stop, because gate 2 consumes gate
   1's fixtures and park).

No bar was lowered: the 95.0 clause is now applied more strictly than the `require_reuse` it supplements.
`park-l3` was wiped by `gate1`'s `n65k` and rewritten with the distinct-churn chains (3.7 GiB now) — the
`deep6` park is gone, its evidence lives in the archived logs and board JSONs, and gate 2's fresh-boot restore
runs against the gate-1 park.

### P14.6 Step 3 remains withheld, and what the ruling needs next

The ruling's condition was strict zero-fail on both gates. Gate 1 passes; gate 2 diverges at both depths, so
**Step 3 (the `HG_M9B_*` default-ON flip) was not started** and no engine file was touched.

The capacity claim the lever exists for is now demonstrated on the corrected posture: 99.93 / 99.96 pct
follow-up reuse served by the hybrid restore, off disk, with `pages_spilled == 0`, `restores_disk > 0`,
`restored_host_arena > 0`, and zero leaks or checksum failures. What blocks the flip is exactness, and it is
an engine question, not a harness one: the spill path's page representation is not reproducing what
re-prefill computes, and the three-way split in §P14.4 says the host-arena and park-disk encodings disagree
with each other as well.

### P14.7 Rig state

Verified clean at 2026-12-21T07:46:48Z: `CENSUS … serve=0 serverpy=0`, `~/g9/bench.lock` absent, nothing
listening on 8181, GPU `0 %, 9 MiB, 260.00 W` with SM clock at the locked 210 MHz floor, boot-id
`ea653ca2-4f60-4d21-9244-87ba70c4d001`, serve md5 `eaafbcfaf9c1acc3b305c81335196fa4`. Gate-1 and gate-2
evidence archived on the Linux RTX 3080 Ti 12 GB test host at `logs/attempt-gate2-divergence/` (11 files).

---

## Addendum P15 — Stages 68–70 `0.00000`-Logit Exactness Proof, Step 3 Default-ON Flip (`bd6df1d4`), and Final Post-Flip Re-Gate PASS

### P15.1 Root cause of the P14 `gate2` divergence: two pre-existing substrate confounders, zero M9-B defects

Three zero-engine-edit diagnostics (`stage-68-m9b3-diag-tail.log`, `stage-69-m9b3-diag-b3ex.log`, `stage-70-m9b3-diag-nores.log`) ran on the identical frozen `3153bc0b` binary (`eaafbcfaf9c1acc3b305c81335196fa4`) with `HG_LOGIT_TOPK=5` and `HG_RES_ASYNC=0`, proving that `P14.6`'s hypothesis of an M9-B page-encoding discrepancy was false and isolating two pre-existing substrate confounders:

1. **Confounder 1 (`bulk_prefill.cpp:977`):** `bulk_close()` invokes `res_svc_.break_epoch(borrowed = 2307)` when returning the borrowed expert-tier tail, overriding `--residency-swaps 0` and refilling 2,307 slots from the running `bulk` histogram rather than the learned profile. On `65K` cold prefill, this dropped decode expert hit rate from **`76.65%` → `58.42%`** (`~4,600` expert evaluations shifted GPU CUDA → CPU AVX2, `§538` FP order drift), while fresh-boot `--park` restore never ran `bulk_prefill` and stayed at **`76.65%`** (`0` swaps).
2. **Confounder 2 (`composition.cpp:213` / `hydragen_serve.cpp:2812`):** `HG_BULK_TAIL=1` executes the 45 tail prompt tokens `[65024..65068]` inside `bulk_prefill` (capturing mid-chunk `bulk-tail-snap`), whereas adoption executes `[65024..65069]` in `run_window`. Even pure in-memory `B2` with zero `StateIO` shifted logit 0 by `-0.62` under `HG_BULK_TAIL=1` (`21.31356` vs `20.69152` in `stage-68` `diag-tail1-65k`).

Controlling both confounders proves **`0.00000` top-5 logit bit-exactness** across B2 and B3 on frozen `eaafbcfaf9c1acc3b305c81335196fa4`:

| Arm | Stage | Depth | Expert hits / looks | Top-5 logits (`HG_LOGIT_TOPK=5`) | Reply SHA-256 (16) | Delta |
|---|---|---:|---|---|---|---|
| Cold (`HG_BULK_TAIL=0`) | `stage-68` | 65K | `58.42%` (post-bulk) | `71764=21.21368 71376=18.60832 7976=18.08703 56227=17.42744 760=16.79152` | `b326a052f3c310f5` | ref |
| `B2 ck_adopt` (`760` host + `256` VRAM) | `stage-68` | 65K | `58.42%` (same boot) | `71764=21.21368 71376=18.60832 7976=18.08703 56227=17.42744 760=16.79152` | `b326a052f3c310f5` | **`0.00000`** |
| Cold (`HG_BULK_TAIL=0`) | `stage-68` | 126K | `59.70%` (post-bulk) | `71764=18.62873 71376=16.70937 760=15.94533 7976=15.87447 56227=15.52551` | `92e34ca5f1113bf6` | ref |
| `B2 ck_adopt` (`1,713` host + `256` VRAM) | `stage-68` | 126K | `59.70%` (same boot) | `71764=18.62873 71376=16.70937 760=15.94533 7976=15.87447 56227=15.52551` | `92e34ca5f1113bf6` | **`0.00000`** |
| Cold (`HG_BULK_TAIL=0`, `--no-residency`, 0 shrinks) | `stage-70` | 65K | **`19,499 / 25,440` (`76.65%`)** | `71764=21.58755 71376=18.67390 7976=18.00894 760=17.00913 56227=16.74786` | `37b2c4accfbc6da9` | ref |
| `B3` fresh-boot `--park` disk restore (`pages_spilled=0`, `rha=9,120`, `disk_read=833.4 MiB`) | `stage-69` | 65K | **`19,499 / 25,440` (`76.65%`)** | `71764=21.58755 71376=18.67390 7976=18.00894 760=17.00913 56227=16.74786` | `37b2c4accfbc6da9` | **`0.00000`** |

### P15.2 Step 3 Default-ON Flip (`bd6df1d4`) and Final Post-Flip Re-Gate

Per Architect ruling `msg_362ef728e797`, commit `bd6df1d48323eea7e4775e7f49d5bc3845149052` flipped `hg_m9b_basin_dedup()`, `hg_m9b_basin_ckpt()`, and `hg_m9b_basin_hybrid_restore()` to default `true` in `engine/include/hydragen/hg_env.hpp` (preserving the exact `HG_M9B_*` env names and `=0` kill-switches) and added unset=`true` / `=0`=`false` unit assertions in `test_m6_hg_env()` (`engine/src/hydragen/hydragen_v2_core_test.cpp`).

All mandatory post-flip gates passed strictly zero-fail on `bd6df1d4`:

- **Windows `W1-Rel` targeted build (`m9b_step3_w1rel.log`):** `BUILD_RC=0` (9/9 ninja steps, `0` warnings in owned files), `hydragen_v2_core_test.exe --unit` → `== unit: PASS (0 failures) ==`, `UNIT_RC=0`.
- **`the Linux RTX 3080 Ti 12 GB test host` canonical `T=16` build (`stage-71-step3-build.log`, boot-id `ea653ca2-4f60-4d21-9244-87ba70c4d001`):** `STRATA_WINDOW_MAX_T:STRING=16` asserted, 78 ninja steps, final `main`-candidate hashes banked in `/var/tmp/m9b-logs/live1/MD5S.txt`:
  - `hydragen_serve`: md5 `52fc5ed1d775c7cf1c036301c70e2315`, sha256 `a0f083efcff8387fb8c2d79b6ea9e4751c7b3296dd9a497974cbe9c6f448bd00`
  - `hydragen_v2_core_test`: md5 `158c36f07bdd6d3ec1e69617e874f601`, sha256 `ef63cdcdaadbb3e4969e72be9f4ef02725e5107a6cdc5c4e50ff9a55ebb8f31b`
- **`the Linux RTX 3080 Ti 12 GB test host` `G1` (`stage-72-step3-g1.log`):** `GATE1 PASS: partition gpu^cpu=280, failing set exactly {cuda_spill_guard ple_parity}`, `GATE1 RC=0`; `--unit` `r1=0 r2=0`, `rep-diff 0`, all 5 M9-B unit arms + `[m6 hg_env]` default-ON / `=0` checks PASS.
- **`the Linux RTX 3080 Ti 12 GB test host` default-ON `G2` (`stage-73-step3-g2.log`, all `HG_M9B_*` UNSET):** `VERDICT: PASS`, 8/8 legs exact vs banked `8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d` and `5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae`, `md5=52fc5ed1d775 -> 52fc5ed1d775`, `r1==r2` ×4, `0` refused/leaks/spin/split.
- **Authorized file set (`b076e979..HEAD`):** strictly the 7 locked engine files (`basin_kv.hpp/.cpp`, `hg_env.hpp`, `state_io_service.hpp/.cpp`, `hydragen_serve.cpp`, `hydragen_v2_core_test.cpp`) plus `docs/reports/report-m9b-basinkv.md`; zero forbidden touches. Ready for `--no-ff` merge onto `main`.
