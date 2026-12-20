# M9-B BasinKV / State-IO — Phase 1 report (baseline + repro census)

Lane `feat/m9b-basinkv-v020-374` @ `b076e9790936b353930c0c480be6eb35409dd1b5` (main tip; the M9-A
correctness chain). Rig `modelserver01.chung.lan` (RTX 3080 Ti 12 GB). Phase scope: H0 build, G1/G2
gates, B0 baseline table, and the R1–R4 repro/measure census that decides what B1–B4 must actually
add. **No engine code was written in this phase.** All log artifacts live on ms01 under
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
  `git rev-parse '222c9bee^{tree}'` == `git rev-parse 'b076e979^{tree}'` == the ms01 tree).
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
