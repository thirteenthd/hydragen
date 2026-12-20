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

---

# Phase 2 report — B1–B4: content-addressed arena, hybrid checkpoints, hybrid restore, unwind guard

Lane `feat/m9b-basinkv-v020-374`. Gate tip `d2ad5ba2210d600979fe646992f703d752412304`; rig
`modelserver01.chung.lan` (RTX 3080 Ti 12 GB), boot-id pin `ea653ca2-4f60-4d21-9244-87ba70c4d001`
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

## P5. ms01 T=16 build record (STEP 1)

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

## P8. Harness-side changes on ms01 (staged files, not engine code)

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
that repair into the fix-3 commit rewrote the lane tip, which the ms01 relay refused as a non-fast-forward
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

### §P3.6 ms01 T=16 build record and the two gates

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
