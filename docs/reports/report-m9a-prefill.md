# M9-A Phase 1 — H0 build, gates, B0 baseline, A-GI + §389 repros (the Linux RTX 3080 Ti 12 GB test host, 2026-12-19/20)

Lane `feat/m9a-prefill-v020-373` @ `5237ee81` (Commit 1 = D0 UAF cherry-pick `0d2d0595` +
D7 banner/comment sweep). Dispatch ctx_c2dfb934bd2e / task_7efc2c1bb82c, per Architect GO
msg_7cbecee5f1f6 (§534). No engine code was edited in this dispatch; this report is the
only committed artifact. All measurements below were produced by this worker on the Linux RTX 3080 Ti 12 GB test host in
this dispatch; findings from reading code are marked as unconfirmed static analysis.

## Rig and ceremony

- Host the Linux RTX 3080 Ti 12 GB test host (the Linux RTX 3080 Ti 12 GB test host), RTX 3080 Ti 12 GB, boot id
  `ea653ca2-4f60-4d21-9244-87ba70c4d001` (matches `/var/tmp/m2b-logs/boot-id.txt`; re-checked
  at master start and by `g365_clamp.sh` before every serve leg — power.limit 260.00 W,
  gpu-management active, read-only, never `-pl`/`-lgc`).
- `~/g9/bench.lock` holder `m9a-phase1` for the whole sequence (master wrapper; every stage
  honors `M9A_LOCK_HELD` and never re-takes or releases it).
- Quiesce via separate script `/var/tmp/m9a-logs/live1/m9a_quiesce.sh` (clone of banked
  `m8_quiesce.sh`; bare-path `[h]ydragen` patterns per the §533 self-match law).
- md5 pinned before/after every serve leg; every boot logs `md5_before`/`md5_after`.
- Evidence root: `/var/tmp/m9a-logs/live1/` (MD5S.txt append-only, STATUS.txt + STATUS2.txt,
  stage logs, per-leg engine/boot logs, clamp outputs, cfg JSONs, bank JSONs).

## STEP 1 — H0 build (identity)

Tree: bundle relay from the Windows lane clone (`git bundle` 664e667f..5237ee81, prerequisite
664e667f present in `~/hydragen-sync180`) → `git fetch` into sync180 → fresh clone
`/var/tmp/hydragen-m9a` @ `5237ee810043eb98892a63a2ffe08d57b980f37b` (tip verified in-driver).

Configure (canonical §528 set, verbatim, plus the banked toolchain pins):

```
cmake -S engine -B build-m9a-tests -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON
  -DSTRATA_GEOMETRY=flash_next -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_SPLIT=OFF
  -DSTRATA_BUILD_CONVERSATION_TESTS=OFF -DSTRATA_AMD_COMMUNITY_TUNING=ON
  -DHYDRAGEN_V2_KERNELS=ON -DSTRATA_WINDOW_MAX_T=16
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=86-real
```

- `STRATA_WINDOW_MAX_T:STRING=16` verified from CMakeCache before any build (§527 breaker):
  `[m9a-s0] WINDOW-MAX-T OK: STRATA_WINDOW_MAX_T:STRING=16`.
- Full `ninja` (all 706 targets) OK in ~5 min.
- H0 identity (MD5S.txt, append-only):
  - `hydragen_serve` md5 `fb97e7229f57539b0a5521de2b92c183`
    sha256 `66f4d973b6c3bafb0282ba11801cba40014f44b9cd01e09bef0852dd781c9da9`
  - `hydragen_v2_core_test` md5 `f317c245f576c59eed685dcf7c4cd65d`
    sha256 `8ed9232caa2c6f23c358a6b3d52126d6ea8ea09fe7e4e9ac759aef7534663805`

CMakeCache diff vs `/var/tmp/hydragen-m9s/build-m9s-tests/CMakeCache.txt` (135 lines,
`cmakecache-diff-vs-m9s.txt`) — every delta classified:

1. Path entries (build dir, source dir, ggml/strata dirs, PLE fixture dir, pkgRedirects) —
   expected, different tree.
2. `CMAKE_CUDA_COMPILER` / `CMAKE_MAKE_PROGRAM` type change (`UNINITIALIZED` → `STRING`/
   `FILEPATH`) — same values; m9s was configured with the toolchain on PATH, m9a passed
   `-D` explicitly.
3. `_Python3_*` entries — m9a configure ran under `.venv-build` python, m9s under system
   python3.14.
4. **`GGML_AVX`/`GGML_AVX2`: m9s ON, m9a OFF.** Not a m9a anomaly: the two trees that froze
   the G2 banks (`build-m8-tests`, `build-m8c-tests`) both carry `GGML_AVX=OFF GGML_AVX2=OFF
   GGML_NATIVE=ON`, identical to m9a. The m9s tree (v0.1.1 M9-S era) was configured with the
   AVX extensions enabled — a pre-existing m9s-side divergence, disclosed here. H0 matches
   the bank lineage, and G2 below proves token identity.

## STEP 2 — gates

### G1 (ctest partition + unit suite)

`tools/gate1_run.sh --build-dir /var/tmp/hydragen-m9a/build-m9a-tests --base-ref 664e667f`:

```
GATE1 selected: passA=28 passB=236
GATE1 failing names: cuda_spill_guard ple_parity
GATE1 wall: passA=43s passB=89s total=132s
GATE1 PASS: partition gpu^cpu=280, failing set exactly {cuda_spill_guard ple_parity }
GATE1 RC=0
```

Unit suite (`hydragen_v2_core_test --unit`, all `HG_`/`HYDRAGEN_V2_`/`STRATA_` unset, twice):
`== unit: PASS (0 failures) ==` both runs, rc=0/0, rep-diff 0. The `[m8 s2]/[m8 s3]` arm
lines from the M8 close3 invocation are not present on this lane: those unit arms lived on
`feat/m8-dflash2-v020-372`, which closed clean-negative and was archived to
`exp/m8-dflash2-lane` (§533) without merging — H0 is main+D0+D7 and does not carry them.

### G2 (parity vs frozen banks) on H0

Harness `m9a_g2_h0.py` = sed-clone of banked `m8_g2_h0_t16.py` (machinery byte-kept; named
changes: CAND→m9a binary, OUT→m9a-logs, holder `m9a-live-g2`, bank json
`parity-m9a-h0-t16q.json`, quiesce→`m9a_quiesce.sh`, lock honors `M9A_LOCK_HELD`, arm tags
`tx_/tl_`→`gx_/gl_`). The §529 tag-predicate pitfall was audited: the banked (N7) fix keys
`want` on the enclosing arm-tag loop variable, which the `gx_/gl_` rename does not affect
(one transient edit in the clone briefly keyed it on `r["tag"]` (which carries the `-r1`
suffix) and was reverted before any run; no G2 leg ran with the broken predicate).

All 8 legs (4 arms × r1/r2) on md5 `fb97e7229f57` (before==after on every leg), `n_T=128`,
`nan=0`, `prompts=4`, posture clauses PASS 8/8, warn-census clauses PASS, VERDICT: PASS:

```
gx_pin r1/r2 sha256_T = 8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d  bank PASS, r1==r2 PASS
gx_up  r1/r2 sha256_T = 5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae  bank PASS, r1==r2 PASS
gl_pin r1/r2 sha256_T = 8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d  bank PASS, r1==r2 PASS
gl_up  r1/r2 sha256_T = 5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae  bank PASS, r1==r2 PASS
```

D0+D7 are output-invariant against the v0.1.1 frozen banks, as expected for a UAF fix on an
unused-in-this-posture drafter path and a banner/comment sweep.

## STEP 3 — B0 baseline (H0 binary, shipped defaults, §462-lineage posture)

Posture: opt328 arm config args verbatim (`--prefill auto:16384 --spec 4 --spec-min-p 0.45
--max-context 131072 --kv int8 --vram-reserve-mib 1536 --kv-resident 20480 --batch 4
--tier-mib 6394 --prefill-chunk 7168` — shipped 6,394 MiB tier), no env levers on b1/b3.
All numbers below from this dispatch on md5 `fb97e7229f57` (before==after every boot).

| Leg | b1 | b2 | b3 |
|---|---|---|---|
| PRIME prefill (16,763 tok) | 2012.6 tok/s (ttft 8329 ms) | 2010.8 tok/s (8337 ms) | 1973.6 tok/s (8494 ms) |
| bench C=1 wall / TTFT p50 | 27.53 s / 1482 ms | 27.53 s / 1515 ms | 27.16 s / 1340 ms |
| bench C=4 wall / TTFT p50 | 66.25 s / 4105 ms | 68.21 s / 4132 ms | 67.09 s / 4154 ms |
| needles 18K-128K (12 legs) | 12/12 | - | - |
| sustained C=4 census | refused 0, refused_vram 0, refused_bulk 0, leaks 0 | refused 0, refused_bulk 0, leaks 0 | refused 0, refused_bulk 0, leaks 0 |
| vram peak | 11643 MiB | - | - |

n=3 PRIME medians: 2010.8 tok/s; TTFT p50 C=1 median 1482 ms, C=4 median 4132 ms.
PRIME spread 1973.6-2012.6 across boots banked as B0 variance (coord ruling).

Remainder-chunk probes (b2, `HG_TELE=1` diagnostic boot): equal-length prompts
7,168 / 8,448 / 8,960 / 9,472 tokens -> remainder 0 / 1,280 / 1,792 / 2,304. The shipped
7,168-row chunk is visible verbatim in the pass-open lines (`bulk: prompt pass open,
7168 rows ... wave 16 x 16384`) followed by the remainder pass (`627 rows ... wave 16 x
2508` on the 7,795-token fixture leg); per-chunk prime-breakdown lines banked in
`stage-3-b0.log`.

Greedy self-repro (4-prompt fixture, temperature 0.0, max_new 192, C1):
- First scoring attempt FAILed comparing b1 vs b2 — confounded: b2 carried `HG_TELE=1`.
  Coord ruling (msg_db7725728ece): re-gate on identical posture.
- Identical-posture regate (boots g1/g2, env {}): STILL DRIFT — g1
  `dd5a2de07b4c35c953d9b795382c75d5f2144124d9846cfcb7f5c224da48d28e` (128 lines) vs g2
  `e0387512a6e10d038c5e68ead47b55e1ff2f9409caeb201db1e36f5667a13324` (153 lines); content-level
  divergence (LaTeX vs code-fence blocks, item ordering, +25 lines). Three no-lever boots,
  three distinct shas (b1 `ab3a973d…`, g1, g2). Escalated per branch (4).
- Architect pre-ruling branch (B) control (msg_f3dba0582039): boots ra1/ra2 with
  `HG_RES_ASYNC=0`, everything else identical: **byte-identical** — both
  `9cd50a70a2b147c1cc46006b9f629a2050cbeac5b09fe18eac8e8ecc11d0f57a`, md5 stable,
  procs_after 0, censuses clean. Control PASS ratifies Substrate Finding (c) (§538,
  Architect msg_658376ab6c31), ratified wording: "Under shipped HG_RES_ASYNC=1, background
  residency-swap completion timing varies across boots, shifting which experts execute on
  GPU CUDA vs CPU AVX2 (different FP accumulation order) and flipping near-tie greedy argmax
  over >=192-token horizons (3/3 distinct hashes on clean H0 fb97e722). This also
  retro-explains M8 --draft-vocab's 3/6 hash drift (update M8 S1 exp/ provenance note; do
  not re-open M8)." The M8 S1 provenance note was updated accordingly (exp/m8-dflash2-lane
  `0213296d`, §539 addendum to report-m8-dflash2.md); M8 is not re-opened. Grading law
  (§538), applied throughout this report: deterministic parity/self-repro legs pin
  `HG_RES_ASYNC=0`; performance/serving legs (PRIME, 8K/remainder, TTFT, C=4) keep shipped
  `HG_RES_ASYNC=1` as measured above; the 12/12 needle bar is scored as structural
  pass/fail (needle FOUND per prompt), not byte-identical text, under async=1.
  B0 PASS with this finding banked.
- `HG_TELE=1` drift (b1 vs b2) disclosed as a diagnostic finding: the telemetry hot-loop
  timing work shifts wall-clock against the async-residency thread, same mechanism class.

B0 VERDICT: PASS (per Architect pre-ruling msg_f3dba0582039 decision tree branch B-first).

## STEP 4 — A-GI (§513 gather_indexer HTTP-400) repro + static analysis

REPRODUCED 16/16 on H0 `5237ee81` (= 664e667f + D0 + D7). Four probes (fresh boot each;
`HG_DEV_HIT_PLAN=1` r1/r2, `=0` r3/r4), §513 wire shape: 4 pre-primed sockets released by
one `threading.Barrier(4)`, equal-length 300-token prompts (> 256 dedup threshold),
`--no-prefix-cache --no-residency --residency-swaps 0`, temp 0 seed 42, max_new 128.
Every one of the 4 slots in every probe returned HTTP 400, body verbatim:

```
{"error": {"type": "invalid_request_error", "message": "begin_window: begin_window: gather_indexer failed"}}
```

(the doubled prefix is server.py's own `begin_window: ` prepended to the engine's
`begin_window: gather_indexer failed`). Preflight single requests returned 200 on every
boot, so the trigger is the 4-simultaneous dispatch, not the request shape alone.
D0 (dflash2 bind_vocab UAF fix) did NOT fix A-GI: it still fires 16/16.

Evidence-side discriminators (measured):
- Engine stderr carries NO `gather_indexer`/`begin_window`/CUDA-error lines — the failure
  is visible only in the HTTP body (composition `begin_window` returns false with `err`;
  the serve loop does not print it).
- Post-burst censuses are clean on all four boots (`refused 0 spin_wait_nodes 0
  split_violations 0 leaks 0`, `refused_bulk 0`) and shutdown is normal — the CUDA context
  is NOT poisoned. This weighs against the stale-CUDA-error candidate (a sticky IMA would
  fail every subsequent CUDA call) and for a per-call launch-time rejection.
- Slot latencies 2.8-5.7 s before the 400: requests enter the window machinery and fail
  at the lazy-gather step, not at admission.

Static analysis (UNCONFIRMED — from reading code at `5237ee81`, no fix code):
- Failure site: `composition.cpp` `begin_window()` lazy-gather block — for each dirty
  stream in the window it calls `gather_indexer()` per QSA layer; any false return aborts
  with `err = "gather_indexer failed"`. `gather_indexer` reads `c.slot_tab[qsa_i]`
  (device slot table), the `kCompIdx` arena, and `c.qsa[qsa_i].idx_pooled`, then
  `v2k::idx_gather_f16(...)` returns `cudaGetLastError() == cudaSuccess`
  (`v2_kernels.cu:212`).
- With a clean post-failure census, the plausible mechanism is a non-sticky launch error
  (e.g. `cudaErrorInvalidValue`): grid/args computed from inconsistent per-stream gather
  state — `pos`/`n_bid` vs `slot_tab` entries for pages that the 4-way coalesce wave
  adopted/sealed but whose indexer rows were not scattered for the follower, or
  `slot_tab` not yet pushed for the adopted pages (push-tables-on-claim law). The
  coalesce path calls `invalidate_indexer` after the pass (`hydragen_serve.cpp:2786`) and
  the radix adoption path marks `idx_dirty` when adopted pages differ from `pages_seen`
  (`composition.cpp:2286-2288`); the next `begin_window` then gathers over a range whose
  table state is race-dependent when four equal-length fresh prompts coalesce at once.
- The historical gather fault family (rows_per_page granule-vs-pool-page mismatch,
  `composition.cpp:2670-2674` comment) is fixed and would have produced a sticky IMA —
  inconsistent with the clean censuses, so it is not this shape.
- Root cause NOT pinned: pinning it needs engine-side instrumentation (printing the
  failing layer/slot/n_bid at the gather site), which is out of scope for this dispatch
  (no fix code, no engine edits).

## STEP 5 — §389 refused_bulk census

opt298 C4 shape (`WAVES=4 MODULES=23 GAP=10`, `bench_agentic_v002_ts.py`) x 5 runs on H0
md5 `fb97e7229f57`, shipped posture (`HG_RES_ASYNC=1` default), 2 boots (runs 1-3 boot a,
runs 4-5 boot b), md5 stable across both boots, all bench rc=0. Shutdown censuses
(`refused_bulk` is per-boot cumulative; per-run attribution inside a boot is not
census-visible):

```
BOOT-CENSUS s389-a refused_bulk 0 sla 0 vram 0 leaks 0
BOOT-CENSUS s389-b refused_bulk 0 sla 0 vram 0 leaks 0
refused_bulk TOTAL across runs: 0
```

No `OVERLOADED bulk headroom` or `bulk_open(...) failed/retry failed` lines in either boot
log. VERDICT: **0/5 -> §389 RESOLVED-BY-V0.1.1** (`v2_bulk_open_recover_once`, §472 fix 3,
present at lane tip `hydragen_serve.cpp:2270`).

## Disclosures

- Crash history (no scored leg lost): stage-3 first attempt hard-stopped at the remainder
  probes — `strata_tokenizer.py` needs `regex`, absent from system python3; the driver was
  re-cut to run under `~/hydragen-live-venv/bin/python` and the crashed bank preserved as
  `logs/b0-crash1.json` (its b1 leg numbers cross-check the re-run). The same first attempt
  leaked the b2 serve (exception path had no teardown); a `stop_all()` safety net was added
  to both drivers' `finally` and the orphan was killed manually before resume.
- Census/admit lines print in the engine's shutdown path (`hydragen_serve.cpp:4970/5097`),
  so harvest runs after teardown; per-run attribution of `refused_bulk` inside a boot is not
  census-visible (per-boot cumulative is reported instead).
- `procs_after` gate false positive: `pgrep -fc '[h]ydragen'` matched the driver's own venv
  interpreter path (`hydragen-live-venv`) — the §533 self-match class; fixed to
  `pgrep -cx hydragen_serve` + `[s]erve/server.py` (banked per coord ruling).
- Regate attempt 1 crashed on a driver bug (`_englog` key), 5 min, no scored leg lost; the
  `finally: stop_all()` net kept the rig idle (verified 0 procs before resume).
- The A-GI probe clone carries one functional patch (N1): the barrier-dispatch worker records
  the raw response body (≤2000 chars) on non-200 so the §513 400 bodies are banked verbatim.
- `HG_TELE=1` is set only on the b2 diagnostic boot (remainder-chunk prime-breakdown); §336-C1
  records the telemetry as diagnostic-only. b1/b3 carry no env levers.

## Evidence index (the Linux RTX 3080 Ti 12 GB test host `/var/tmp/m9a-logs/live1/`)

- `MD5S.txt` (append-only), `H0-MD5.txt`, `cmake-configure.log`, `ninja-build.log`,
  `cmakecache-diff-vs-m9s.txt`
- `gate1.out`, `gate1-passA.log`, `gate1-passB.log`, `unit-r1.out`, `unit-r2.out`
- `logs/parity-m9a-h0-t16q.json`, `logs/g*-*.out`, `logs/clamp-*.txt`
- `logs/b0.json` (+ `b0-crash1.json`), `logs/b{1,2,3}.eng.log`, `logs/bench-b*.txt`,
  `logs/ag-b*.json`, `logs/needles-b1.json`, `logs/b2.greedy.txt`, `logs/b1.greedy.txt`
- `agi/probe-*.json`, `agi/probe-*.probeout`, `agi/serve-*.log`, `agi/ceremony.txt`
- `logs/389.json`, `logs/s389-*.eng.log`, `logs/bench-389-*.txt`
- `logs/regate.json`, `logs/regate2.json`, `logs/{g1,g2,ra1,ra2}.greedy.txt`,
  `logs/{g1,g2,ra1,ra2}.eng.log`
- `STATUS.txt` (stages 0-2 + crash), `STATUS2.txt` (resume stages 3-5, crash),
  `STATUS3.txt` (regate attempt 1 crash), `STATUS4.txt` (regate DRIFT),
  `STATUS5.txt` (regate2 + stages 4-5, ALL-STAGES-OK), `stage-*.log`

---

# Phase 2 — A-GI root cause and fix, three prefill levers, batch-end gates (2026-12-20)

Lane `feat/m9a-prefill-v020-373`, base `5237ee81` (this report's Phase 1 commit `ce1c899f`, D7 banner
`4a58c749`), final tip `b893bcea`. Dispatch ctx_feb6cfc1598c / task_a71306e832fa under Architect GO
msg_b76b69635eab (§541). Four items, one commit each; every perf lever is default OFF and declared in
`engine/include/hydragen/hg_env.hpp`, never at the call site. No merges, no default flips, no live A/B
perf arms in this dispatch: the levers are landed and gated, not measured. No perf number is claimed
anywhere below.

## Commit chain

| commit | item | files (+/−) |
|---|---|---|
| `c51e629b` | 1a A-GI instrument | composition.hpp, composition.cpp, v2_kernels.cu (+43/−7) |
| `34ad7ee5` | 1b A-GI fix + unit arm | composition.hpp/.cpp, bulk_prefill.cpp, hydragen_serve.cpp, v2_kernels.cu, hydragen_v2_core_test.cpp (+204/−30) |
| `d1c7ae78` | 1b unit-arm correction | hydragen_v2_core_test.cpp (+3/−4) |
| `87df851a` | 2 A-P1 `HG_M9A_PF_CHUNK_OPT` | hg_env.hpp, bulk_prefill.cpp, hydragen_serve.cpp (+43/−4) |
| `d4ebac49` | 3 A-P2.3 `HG_M9A_GDN_FUSE` | composition.hpp, hg_env.hpp, v2_kernels.hpp/.cu, bulk_prefill.cpp (+87/−5) |
| `2f67ea1c` | 4 A-P3 `HG_M9A_TTFT_OPT` | composition.hpp/.cpp, hg_env.hpp, bulk_prefill.cpp, hydragen_serve.cpp, hydragen_v2_core_test.cpp (+301/−19) |
| `b893bcea` | 4 safety net (deferred restore before a new bulk open) | hydragen_serve.cpp (+16) |

## ITEM 1 — A-GI: the 400 is a stale CUDA error, not a failed launch

Instrumented repro (pre-authorized leg, instrument-only build `c51e629b`, `build-m9a2-tests`, serve md5
`3b0a0a9712b18473f81282201633e4be`, legs `i1-hit1`/`i2-hit0`, 2026-12-20T02:17:03Z→02:18:15Z): both
legs returned 4/4 slots HTTP 400 with the body banked verbatim in Phase 1
(`{"error": {"type": "invalid_request_error", "message": "begin_window: begin_window: gather_indexer failed"}}`),
and the instrument fired on every stream. The line, from `agi/serve-i1-hit1.log:353` (that file carries
two boots, boundaries at lines 30 and 704; this is the first):

```
v2k idx_gather_f16: pre=1(invalid argument) post=1(invalid argument) stale=1 n_bid=64 idx_dim=128
  rows_per_page=16 arena=0x40a000000 page_table=0x7bc4b79fc600 dense=0x7bc3e4c00000 host_arena=(nil)
  stream=0x63352ee87e90
gather_indexer: FAILED stream=0 qsa_i=0 pos=256 n_bid=64 rows_per_page=16 slot_slots=2050 idx_dim=128
  pt=0x7bc4b79fc600 arena=0x40a000000 dense=0x7bc3e4c00000 host_idx=(nil) stream=0x63352ee87e90
```

`pre == post` is the finding: the code was already pending in the calling thread's last-error slot when
the wrapper entered, and the launch itself is well-formed — 64–77 blocks × 128 threads, live arena,
page table and dense pointers, `host_arena` null as shipped. Streams 1–3 repeat it at `n_bid=77
pos=311` (lines 451/546/641), and `serve-i2-hit0.log` mirrors the whole pattern with its own pointers.

Source. CUDA records every non-success return in the calling thread's last-error slot and a successful
call never clears it, so the next `cudaGetLastError() == cudaSuccess` test convicts whatever launch
follows. The producer named by the instrument's posture is `composition.cpp` `fetch()`'s hit-span
census: on the shipped fast path `hit_wait = hit_timing_ || !dec_fast_` is false, so
`cudaEventElapsedTime` is read without waiting and answers `cudaErrorInvalidValue` while the grouped
launch is still moving; the `== cudaSuccess` test walks past the answer and leaves the code in the
slot. The census agrees with the mechanism — `overlapped 811` of `hit 19550` layers on the A-GI boot.
Which exact line produced the code is inferred, not printed by the instrument: unconfirmed as to the
line, confirmed as to the class (a tolerated probe that never consumed its own status).

Fix (`34ad7ee5`). `hg_query_take` (`composition.hpp`) consumes a tolerated probe's own code and returns
the probe's answer unchanged; it is applied to every census/telemetry probe in `composition.cpp`
(telemetry close, `begin_window` span, capture-invalidated probes, hit census), `bulk_prefill.cpp`
(stage spans) and `hydragen_serve.cpp` (the three ping-pong per-layer flushes). In `v2_kernels.cu` the
wrappers call `take_inherited()` before a launch and judge only what appears after it. That is not a
blind clear: an inherited code is printed with its string and the wrapper that inherited it, and a
sticky context error printed there still fails every later sync loudly. `gather_indexer` also gained a
defaulted `stream_id` so a fault inside a coalesce wave names its segment.

Post-fix legs on `34ad7ee5` (serve md5 `590c2213474f2bb15e8380b2c1cffa8e`, 02:28:16Z / 02:28:53Z): all
four slots `status=200` (`ct=20/12/7/1`), `gather_indexer_failed=0` in all six serve logs,
`PROBE-DONE i2-hit0 rc=0`. The second boot of the same log carries exactly one new-format line
(`:1027`): `v2k idx_gather_f16: clearing an error this launch did not cause: pre=1(invalid argument)
stream=0x60a0fee8ccf0 (a tolerated probe upstream never consumed its status - §541 A-GI)` — a producer
is still upstream; the gather is no longer convicted by it.

Unit arm `test_m9a_agi_gather_hygiene` (registered in `unit_tests()`): the gather slot law (arena slot,
absent page reads zeros, spilled page from the mapped-pinned host arena, 2 host reads counted), a
planted unconsumed probe (the gather must succeed, bytes identical, error slot clean), and the scatter
round-trip writing only the sealed row's slot.

Still open, outside this dispatch's authorized file set, untouched: `residency_service.cpp:773`
(`commit_async`'s tolerated `cudaEventQuery`) and `step_executor.cpp:237/256`
(`cudaEventElapsedTime(...) == cudaSuccess` on the telemetry span) are the same tolerated-probe shape.
With `--no-residency` on the A-GI posture, `step_executor` is the likelier remaining producer of the
one inherited code at `:1027`. Unconfirmed static analysis.

## ITEM 2 — A-P1 `HG_M9A_PF_CHUNK_OPT` (default OFF)

Two separate knobs, deliberately not one. `HG_M9A_PF_CHUNK_MIN_ROWS` (3072) raises the per-chunk
fused-ring floor at `bulk_prefill.cpp:496` only when the lever is on, and prints
`pf chunk opt (§541 A-P1): fused-ring floor raised to N rows` so an arm proves its own engagement.
The sign is a posture question, not a settled fact: §334-C1 measured the ring arm at +48.0% (1,024
rows), +9.9% (2,048), a wash (3,072) and −3.3% (4,096) against the routed wave, and §336-B1 promoted
1,024 because the zero-copy tail borrow made the ring look dominant at every width.
`HG_M9A_PF_CHUNK_STRETCH` (0) raises the chunk cap through `v2_chunk_cap_rows(E)`, which replaces
`E.o.prefill_chunk` at both `want_open` sites and both `max_chunk` sites; it reuses the shipped
headroom arithmetic (bounded by the fit ladder's `E.hook.bulk_rows()` and the per-chunk VRAM guard)
rather than inventing an admission rule. Grading law stays as pre-registered: the floor raise at a
fixed 7,168 chunk is same-shape (0.000e+00 vs B0); the stretch changes the window shape and is graded
only by 12/12 needles + self-repro across ≥2 boots + quality sanity. Neither arm was run here.

## ITEM 3 — A-P2.3 `HG_M9A_GDN_FUSE` (default OFF)

One cast and one gate GEMM where the shipped fast arm does two casts and two GEMMs
(`bulk_prefill.cpp:2413`): `v2k::f32_to_f16_bf16_bulk` writes the f16 and bf16 images of the tile in
one pass, and `wa`/`wb` are stacked into one `p.gdn_wab` image for a single
`gemm_bf16(p.xbf, p.gdn_wab, p.ab, nb, 2*HV, N, 2*HV)`. The stacked buffer is one per pass, reused
across the 36 GDN layers, allocated only when the lever is on and freed in `bulk_free_buffers`.

Cast identity is by construction, and the construction is checkable: the shipped `to_f16_kernel` and
`to_bf16_kernel` (`src/kernels/cuda/elementwise.cu:62-70`) call `f16_from_f32` / `bf16_from_f32`, and
the fused kernel calls the same two functions from the same headers. Both converters are integer-only
(memcpy the bits, integer arithmetic — `f16_bits.hpp:37`, `bf16_bits.hpp:37`), so the fast-math flag
difference between TUs cannot move them: `cmake/hydragen_v2.cmake:49` lands `--use_fast_math` on
`pf_ple_batch.cu` alone, while `strata_kernels` carries it, and `v2_kernels.cu` does not. No strata
kernel was edited; the headers are only included.

Not claimed: end-to-end bit identity. cuBLAS may choose a different kernel for `n = 2*HV` than for
`n = HV`; the same-shape 0.000e+00 grading is a perf arm and this dispatch does not run perf arms.

## ITEM 4 — A-P3 `HG_M9A_TTFT_OPT` (default OFF)

Three admission costs moved off the time-to-first-token span, all gated on one knob.

1. The BULK_TAIL snapshot block is taken from `E.ckpt_free` back-to-front instead of a fresh
   `cudaHostAlloc` per chunk, using the same fit law `ck_save_body` already applies
   (`hydragen_serve.cpp:1327-1331`), extracted as `v2_ckpt_block_fits` in `composition.hpp` so the
   rule is one line and unit-gradable: pinned and capacity ≥ need. A `std::malloc` fallback block from
   `ck_save_body` is refused because the bulk pass DMAs the snapshot out of the block.
2. The pinned prompt-tap buffer (`df_host_taps`) is cached on the slot (`df_taps_cap`) and re-armed
   across turns instead of freed and re-allocated; the three mid-request releases route through
   `v2_df_taps_release`, and `end_slot` keeps the single real free, so the exit census's `leaks` term
   still has exactly one live pointer per slot.
3. The bulk-end `ck_save` and the expert tier's grow+refill move to the first row that emits a token.
   `bulk_close` is split — `bulk_close_buffers_only()` then `bulk_finish_tier_restore()` — neither
   shipped half changed, and `tier_released()` makes the finish idempotent. The deferral is offered
   only for a pass that opened the tier for one prompt (`!any_co && pend.size() == 1`), because a
   second pass opening against a still-released tier would mis-price its release (§336-B1 counter law);
   `b893bcea` adds the matching safety net that pays any owed restore before a new bulk open. The
   §351 refresh point (c) (`pp_refresh_b`) moves with the restore.

The span this targets is the one the engine already measures: `pr_close` → `pr_t_close` → `pr_tail`
(`hydragen_serve.cpp:462-501`), and the cost sitting inside it is the
`bulk: restored expert tier: … (grow X + refill Y)` line. The target was −150..−250 ms C1 TTFT; no
number is claimed here because no arm with the lever on was run.

Unit arm `test_m9a_ckpt_free_reuse`: the fit law (pinned and capacity ≥ need; a `std::malloc` fallback
block refused), the checkpoint artifact's exactness when the carrying block is bigger than the state,
and the restart itself — a checkpoint that fails its checksum is refused, not adopted.

Known limitation, static reading: the deferred half runs at the first row that prints a token, which is
inside the `solo || !admission_done` print block; a batched row that does not print defers it further.
That is a perf question for the arm, not a correctness fault — no decode path refuses on a released
tier (`tier_released()` is read only by telemetry, the print, and the idempotency guard), and the flag
self-heals at the next emitting row or the next bulk open.

## Batch-end gates (final tip `b893bcea`)

The Linux RTX 3080 Ti 12 GB test host T=16 build `/var/tmp/hydragen-m9a/build-m9a2-tests`, canonical §528 flags, boot
`ea653ca2-4f60-4d21-9244-87ba70c4d001`, bench.lock holder `m9a2`/`m9a2-gates`, quiesce and read-only
clamp proof per the banked ceremony. `tree tip b893bcea7178c1c7aac3e402eb82d103c93caefb dirty=0`,
`WINDOW-MAX-T OK: STRATA_WINDOW_MAX_T:STRING=16`, `cmakecache diff lines=122`,
`BUILD-OK full ninja (72 steps)`. md5s appended to `MD5S.txt` under tag `M9A2 b893bcea
2026-12-20T03:53:46Z`: `hydragen_serve` md5 `0200c07fe985772600e0e3971021e6c9` / sha256
`457de63aaceba020259f07145ea9dfa7e34439e9b692d14cf9f89337fed5cdeb`; `hydragen_v2_core_test` md5
`46924bcca3cf13ba851e7053ce62a028` / sha256 `a8b1f394da570bec58c8dbe64e41929020a0120182d3f507acdf4f14081d1899`.

G1 (`gate1b.out`, `stage-1-g1.log`):

```
GATE1 labels: registered=280 gpu=118 cpu=162 slow_kernel=16 gpu_and_cpu=0 unlabeled=0
GATE1 schedule: serial=44 parallel=236 serial_and_parallel=0 unscheduled=0
GATE1 diff: 11 file(s) changed vs 664e667f; production trigger: none
GATE1 selected: passA=28 passB=236
GATE1 failing names: cuda_spill_guard ple_parity
GATE1 wall: passA=43s passB=76s total=119s
GATE1 PASS: partition gpu^cpu=280, failing set exactly {cuda_spill_guard ple_parity }
GATE1 RC=0
  == unit: PASS (0 failures) ==      (run 1)
  == unit: PASS (0 failures) ==      (run 2)
[m9a2-s1] unit rep-diff 0 OK   [m9a2-s1] unit rc r1=0 r2=0
arms: [m9a_agi_gather_hygiene]  [m9a_ckpt_free_reuse]
```

G2 toggle-OFF parity (`m9a2_g2.py`, `stage-2-g2.log`, bank `logs/parity-m9a2-t16q.json`; arm tags
`mx_*`/`ml_*` so the H0 logs stay untouched; `POP` extended with the five `HG_M9A_*` names so a parity
leg cannot inherit a Phase-2 lever). All 8 legs ran on md5 `0200c07fe985772600e0e3971021e6c9` before
and after exec, `n_T=128`, `prompts_done=4`, `nan=0`:

| arm | r1 sha256(T) | r2 sha256(T) | self-repro | bank |
|---|---|---|---|---|
| `mx_pin` | `8c14097c…` | `8c14097c…` | PASS | `8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d` PASS |
| `mx_up` | `5994c3dc…` | `5994c3dc…` | PASS | `5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae` PASS |
| `ml_pin` | `8c14097c…` | `8c14097c…` | PASS | `8c14097c…` PASS |
| `ml_up` | `5994c3dc…` | `5994c3dc…` | PASS | `5994c3dc…` PASS |

`VERDICT: PASS`, `DONE-M9A2-G2`, `STAGE-2-g2 rc=0`, `ALL-GATES-OK 2026-12-20T04:03:33Z`. Parity legs
ran with `HG_RES_ASYNC=0` per the grading law; no perf leg was run.

Windows suite parity vs the `664e667f` control (`C:/DevOps/HydraGen/m8-base`, detached HEAD; lane
`C:/DevOps/HydraGen/m9a`), contract interpreter `py -3.12` 3.12.10, `pytest 9.1.1`, `textual 8.2.8`,
each run redirected to its own log with the exit code recorded inside the log (no truncating pipe), and
the sorted `^(FAILED|ERROR)` name lists diffed mechanically:

| suite | tip `b893bcea` | control `664e667f` | NEW | GONE |
|---|---|---|---|---|
| serve (`unittest discover -s serve`) | Ran 1550, failures=4, errors=6, skipped=39, 753.15 s | Ran 1550, failures=4, errors=6, skipped=39, 720.37 s | [] | [] |
| terminal (`pytest tests/terminal`) | 9 failed, 2923 passed, 90 skipped, 27 errors, 438 subtests, 1728.65 s | 9 failed, 2923 passed, 90 skipped, 27 errors, 438 subtests, 1676.34 s | [] | [] |

Failure-name sets are identical on both suites (serve 10 names, terminal 36 names). The tip's terminal
run additionally printed 2 warnings; warnings are not in the failure set and the name diff is empty.

## Disclosures (Phase 2)

- The first STEP 0 re-run was a silent no-op: `git fetch <bundle> HEAD:refs/heads/<branch>` into a tree
  that has that branch checked out prints `fatal: refusing to fetch into branch …` and the script
  carried on, reporting `BUILD-OK full ninja (4 steps)` while re-pinning the previous build's md5s.
  `m9a2_build.sh` now fast-forwards (`fetch "$BR"` + `merge --ff-only FETCH_HEAD`, exit 6 on failure)
  and breaks on `TREE-TIP-MISMATCH`. Every build quoted above was re-run under the fixed script.
- The gather-hygiene arm failed on its first the Linux RTX 3080 Ti 12 GB test host run (`d4ebac49`, core_test md5
  `2071c26e482b7447aae3c6e07020a898`, 03:00:38Z) on exactly one clause, and the bug was in the arm: it
  planted `cudaEventQuery(nullptr)` and then asserted `cudaGetLastError() == cudaSuccess`, but that
  call consumes and returns the code — the clause contradicted the law the arm grades. Corrected in
  `d1c7ae78`; green since.
- `agi/serve-i1-hit1.log` mixes two boots (boundaries at lines 30 and 704). The old-format
  `pre=… post=… stale=1` + `gather_indexer: FAILED` lines at 353/451/546/641 belong to the
  instrument-only run; the new-format line at 1027 belongs to the fixed run. The serve log prints no
  binary md5, so the probe JSON (`bin_md5 590c2213474f2bb15e8380b2c1cffa8e`) and the runner's
  `PROBE-DONE … rc=0` are the provenance for the post-fix legs.
- `AGI2-MD5.txt` pins the `34ad7ee5` serve md5; the gate build's md5 is `0200c07f…`. Any further A-GI
  leg must re-pin before it runs.
- ITEM 4's deferral is graded only by the toggle-OFF legs (lever off, byte-identical) and the unit arm.
  No leg ran with `HG_M9A_TTFT_OPT=1`, so its TTFT claim is a target, not a result.

## Evidence index (Phase 2 additions, the Linux RTX 3080 Ti 12 GB test host `/var/tmp/m9a-logs/live1/`)

- `m9a2_build.sh`, `m9a2_stage1_g1.sh`, `m9a2_gates.sh`, `m9a2_g2.py`, `m9a2_unit.sh`,
  `m9a2_agi_runner.sh`, `m9a2_agi_probe.py`, `m9a-agit.bundle`
- `m9a2-step0{,b,c,d,e,f}.out`, `m9a2-agi.out`, `m9a2-agi-fix.out`, `m9a2-unit.out`,
  `unit-m9a2.out`, `m9a2-gates.out`, `m9a2-gates2.out`, `STATUS2.txt`, `stage-1-g1.log`,
  `stage-2-g2.log`, `gate1b.out`, `gate1-passA.log`, `gate1-passB.log`, `unit2-r1.out`, `unit2-r2.out`
- `MD5S.txt` tags `M9A2 2f67ea1c 2026-12-20T03:21:21Z` and `M9A2 b893bcea 2026-12-20T03:53:46Z`,
  `AGI2-MD5.txt`, `agi/ceremony2.txt`, `agi/probe-i{1,2}-hit{1,0}.json`, `agi/serve-i{1,2}-hit*.log`
- `logs/parity-m9a2-t16q.json`
- Windows parity logs (this workstation, `AppData/Local/hermes/cache/scratch/win-parity/`):
  `run_parity.sh`, `tip-serve.log`, `tip-term.log`, `ctrl-serve.log`, `ctrl-term.log`,
  `tip-DONE`, `ctrl-DONE`, `ALL-DONE`

---

# Phase 3 — ITEM 1c, re-gate, and the live perf/parity board on one frozen binary

Scope (GO `msg_fb0b5ffb649c`, Architect approval `msg_233b68388cb3`, A-GI clause ruling
`msg_4b042c80b955`): land ITEM 1c, re-run the gate trio, re-run A-GI, then run every remaining M9-A
perf/parity leg on ONE frozen ITEM 1c binary, and hold at the live breakdown table. No default-ON flip,
no merge. Engine tip throughout: `9bd88794`.

## Frozen binary (one binary for the whole board)

`hydragen_serve` md5 `afb2e7254ed5126701498120a84f5fef`, sha256
`f1fa43c74f351e0916b4cc8f410564d945443be884365c4f002b8cb1f9bcfd59`, the Linux RTX 3080 Ti 12 GB test host T=16 build
`/var/tmp/hydragen-m9a/build-m9a2-tests`, tree `9bd88794` dirty=0, `MD5S.txt` tag
`M9A2 2424c3ad hydragen_serve 2026-12-20T06:33:52Z`. The `9bd88794` test correction rebuilt only
`hydragen_v2_core_test`, so the graded serve bytes are identical at `2424c3ad` and `9bd88794`.
Every one of the 15 board legs below records `md5_before == md5_after == afb2e7254ed5`.

## ITEM 1c (`bc4103ab`, compile fix `2424c3ad`, test correction `9bd88794`)

Every `ExpertCache` path that reports a CUDA failure now consumes the code it reported: `(void)
cudaGetLastError();` placed after the `cudaGetErrorString(e)` formatting in `fill_slot`,
`fill_slot_blocking`, `fill_slot_queued`, `fill_slot_queued_parts`, `sync_queued`, `verify_slot`.
Nothing was added on any success path. The regression clause sits inside
`test_m9a_agi_gather_hygiene`: a tiny cache forces a `fill_slot_blocking` failure with a HostToDevice
copy whose source is a device address, the report must name its own site, `cudaGetLastError()` must then
read `cudaSuccess`, and the following `idx_gather_f16` must see a clean slot.

Two of my own defects, disclosed as harness fixes and not engine findings (coordinator ruling): the
clause first named `ExpertCache` without its `strata::core` namespace (`2424c3ad`), and it then tried to
force a failure on the asynchronous `fill_slot` with a bogus `cudaStream_t` — `cudaMemcpyAsync` accepts
`(void*)(size_t)1` and enqueues the copy, so the assertion failed and `hydragen_v2_core_unit` entered the
G1 failing set (`9bd88794` drops that clause; only the synchronous path is forced, because an injected
async fault could poison the CUDA context).

## Re-gate on the frozen binary

- G1: `GATE1 PASS: partition gpu^cpu=280, failing set exactly {cuda_spill_guard ple_parity}`, `RC=0`,
  unit `PASS (0 failures)` with `unit rc r1=0 r2=0` and `rep-diff 0 OK`; `[m9a_agi_gather_hygiene]`
  present in the CTest list.
- G2 (toggle-OFF, `HG_RES_ASYNC=0` grading): 8/8 legs, `self-reproduction r1==r2: PASS` ×4, banks exact
  (`ml_pin` `8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d`, `ml_up`
  `5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae`), `n_T=128 nan=0 prompts=4`,
  `VERDICT: PASS`.
- W1-Rel (`hydragen_serve.exe`, MSVC Release, re-run on the ITEM 1c tip because `expert_cache.cpp` is
  strata_core): `BUILD OK`, `WINBUILD-RC=0`, `serve.exe` md5 `2f2c930b70a8997c722556ea4f85c2a0`,
  `hydragen_v2_core_test.exe` md5 `d539ae947335b4e9b6b096ad5f9dd51c`. This is a compile/link check only:
  the configure mirrors `build-m9s-rel.cmd` with no `STRATA_WINDOW_MAX_T` pin, and the exe md5s move
  across rebuilds of identical sources (PE link stamps), so they are not graded identity.

## A-GI re-run and the ratified clause

On the frozen binary: 8/8 slots `status=200`, `gather_indexer_failed=0`, `stale=0`, and the §513 HTTP-400
is gone. The literal "0 clearing lines" clause is NOT met on the `--no-residency` probe posture: each
probe leg emits exactly 1 `v2k idx_gather_f16: clearing an error this launch did not cause` line. The
counts narrow it: each probe leg has TWO `bulk_close failed` events (`serve-i1-hit1.log:354`, `:756`) but
only ONE clearing line, because only the first failure is followed by a gather launch — the second is
followed by wave telemetry. The consume is proven in isolation by the unit clause, so the residual code 1
is re-set further along the post-failure path; the exact re-setter is not located, and that part stays
unconfirmed static analysis. The Architect ruled (`msg_4b042c80b955`) that the clause is amended: the
breadcrumb is permitted only on the `--no-residency` post-shrink probe leg, and the shipped residency=ON
posture must show ZERO clearing lines on every perf/parity leg. That assertion is enforced in the board
harness and holds: `clearing_error_lines=0` and `agi_400_lines=0` on all 15 legs.

## Live board — perf1 (shipped posture, `HG_RES_ASYNC=1`)

PRIME is one 16,763-token prompt; standalone rows are `http_s` at `max_tokens=1` (2,100 / 8,244 /
16,436 prompt tokens). Posture was proved per arm from its own boot banner
`hydragen m9a levers: ...`.

| leg | levers on | PRIME TTFT ms | PRIME prefill tps | 2K / 8K / 16K s | needles | refused / leaks |
|---|---|---|---|---|---|---|
| q0 | none (shipped) | 8492.0 | 1973.9 | 1.8 / 2.7 / 4.7 | — | 0 / 0 |
| q1a | `PF_CHUNK_OPT=1` | 8481.0 | 1976.5 | 2.1 / 2.7 / 4.7 | — | 0 / 0 |
| q1b | `PF_CHUNK_OPT=1 STRETCH=8192` | 9267.0 | 1808.8 | 2.1 / 2.7 / 5.2 | 12/12 | 0 / 0 |
| q2 | `GDN_FUSE=1` | 8469.0 | 1979.4 | 1.8 / 2.7 / 4.7 | — | 0 / 0 |
| q3 | `TTFT_OPT=1` | 8488.0 | 1974.8 | — | — | 0 / 0 |

q3 warm multi-turn: turn1 7,552 tokens in 5.0 s, turn2 7,570 tokens in 1.7 s (prefix adoption engaged),
flood at conc 8 with `errs=[]`, C=4 sustained agg tok/s 82.60 / 80.42 / 75.97, VRAM peak 11,715 MiB.

## Live board — parity1 (`HG_RES_ASYNC=0`, greedy 4 × 8,192 tokens, `MAXNEW=32`)

| leg | levers on | greedy sha256 (first 16) | verdict |
|---|---|---|---|
| z0 | none | `ecf23bde38df9086` | baseline |
| z0b | none (2nd boot) | `ecf23bde38df9086` | self-repro z0==z0b PASS |
| z1a | `PF_CHUNK_OPT=1` | `ecf23bde38df9086` | parity vs z0 PASS |
| z1b | `PF_CHUNK_OPT=1 STRETCH=8192` | `ecf23bde38df9086` | parity vs z0 PASS |
| z1bb | same as z1b (2nd boot) | `ecf23bde38df9086` | self-repro z1b==z1bb PASS |
| z2 | `GDN_FUSE=1` | `ecf23bde38df9086` | parity vs z0 PASS |
| z3 | `TTFT_OPT=1` | `ecf23bde38df9086` | parity vs z0 PASS |

Full baseline sha256 `ecf23bde38df9086eb6d3f1d4b098ecec6a4044272bb226ae762936d1efb564f`. Warm-turn
adoption z0 vs z3 PASS (turn2 sha `7ef6bfbb72940a2e83df364d12130e69574665c1203c3bcfa091d9873203fef6`
identical) — this is the A-P3 checkpoint-corruption scenario (a >7,168-token prompt followed by a warm
follow-up turn) and it now matches the baseline byte-for-byte with `TTFT_OPT=1`.

## Live board — combo1 (combined winners, shipped posture)

No lever won on speed, so "winners" here means the levers that are at worst neutral and clear every
safety bar. w0 is the shipped-posture control, added because q0 ran no C=4 leg and the combo numbers
otherwise have nothing to be compared against.

| leg | levers on | C=4 sustained agg tok/s (3 reps) | median | needles | flood errs | VRAM peak MiB | refused / leaks |
|---|---|---|---|---|---|---|---|
| w0 | none | 78.20 / 85.99 / 81.59 | 81.59 | — | [] | 11,643 | 0 / 0 |
| w1 | `GDN_FUSE=1 TTFT_OPT=1` | 77.43 / 78.27 / 80.75 | 78.27 | 12/12 | [] | 11,645 | 0 / 0 |
| w2 | all three | 85.87 / 86.36 / 81.25 | 85.87 | — | [] | 11,643 | 0 / 0 |

The 128K guard is engaged in every boot: `hydragen serve basinkv: on=1 host_mib=2048 hot_tok=16384
spill_after=24576`, and the needle suite reaches 123,083-token prompts at 50% and 90% depth (12/12 found
on q1b and w1).

## Board verdict

- `perf1` `VERDICT: PASS` rc=0, `parity1` `VERDICT: PASS` rc=0, `combo1` `VERDICT: PASS` rc=0.
- No M9-A lever is a measured win at these shapes on this rig. `PF_CHUNK_OPT` alone is a wash on PRIME
  (−0.13% TTFT) and costs +0.3 s on the 2K standalone; `STRETCH=8192` is a measured regression
  (PRIME +9.1% TTFT, −8.4% prefill tps; 16K standalone +0.5 s ≈ +11%); `GDN_FUSE` is −0.27% TTFT /
  +0.28% tps on PRIME and identical on standalone; `TTFT_OPT` is −0.05% TTFT with warm-turn adoption
  engaged. C=4 sustained medians (w0 81.59, w1 78.27, w2 85.87) sit inside the rep-to-rep spread of the
  control alone (78.20–85.99), so no combination claim is supportable.
- Safety bars are clean everywhere: `refused/refused_bulk/refused_vram/refused_sla = 0`, `leaks 0`,
  `spin_wait_nodes 0`, `split_violations 0`, `clearing_error_lines 0`, `agi_400_lines 0`,
  `procs_after 0`, md5 pinned before and after every leg.
- Per the flag law in `engine/AGENTS.md` ("change a default only where you measured it faster"), nothing
  on this board qualifies for a default-ON flip. All five levers stay default OFF in
  `engine/include/hydragen/hg_env.hpp`. HOLD: no merge, no default change.

## Follow-up entry (banked by the coordinator, verbatim)

> underlying --no-residency bulk_close failure with your forensic trigger - fill_expert_tier succeeded 2/2
> BEFORE vram_guard shrank tier 3792->3597 (serve-i1-hit1.log:156,:253) then failed with
> fill_slot_blocking: invalid argument on EVERY bulk_close AFTER the shrink (:352,:450), decode hit rate
> dropping to 46-52 pct; suspect ExpertCache::shrink_segments vs off_[]/mapped_bytes_/layer_lo_ boundary
> interaction when restore_expert_tier takes the --no-residency model_->fill_expert_tier path after VMM
> shrink.

Line numbers in that entry cite an older copy of the log. In the fresh `9bd88794`-era legs the successful
refills are at `serve-i1-hit1.log:158` and `:255` (1,175 slots in 100.6 / 100.0 ms, `tier live again: 1`),
the guard shrinks at `:662`/`:663` (`6316 -> 6250 MiB, 3792/3760 live slots`, then
`6250 -> 5942 MiB, 3760/3597 live slots`), and the failures at `:354` and `:756` (`v2 tele bulk_close:
2.2-2.3 ms (tier live again: 0)`), with decode hit rate falling to 43.55–49.33%. The same two shrinks
appear in both probe legs and ZERO times across all eight G2 legs, which is why the failure is
probe-posture-only.

Third breadcrumb detail (folded in per the ruling, confirmed by reading `bulk_prefill.cpp`): the
`bulk_close` refill sites at `:951`, `:996` and `:1065` do `if (!model_->fill_expert_tier(err)) return
false;` and only reach `tier_borrowed_ = false;` at `:1006` on the success path, so a failed refill returns
with `tier_borrowed_` still set while the tier is not live. That is consistent with the observed
`ensure_vram_headroom` no-op and the skipped scratch free on the post-failure path. This is a code reading,
not a runtime measurement.

## Disclosures (Phase 3)

- The A-GI zero-clearing-lines clause is not met literally as written on the `--no-residency` probe
  posture (1 line per leg); the amended clause ratified in `msg_4b042c80b955` is what the board enforces,
  and it is met (0 on all 15 residency=ON legs). The re-setter of the residual code 1 is not located.
- Harness defect, mine: the first board launch of `perf1` died because a `server.py` wrapper left behind by
  the earlier interrupted run kept port 8181 bound; the boot-wait loop then burned its full 600 s before
  failing the leg (726 s lost). Fixed by adding a pre-boot port-free check that fails fast and names the
  cause, and by extending `m9a2_stop.sh` to kill stale `server.py` wrappers and report port state. The
  failed artifact is kept as `logs/board-perf1-q0-portfail.json`, not deleted.
- The `combo1` plan and the w0 control were added by me during the board (the GO named a combined-winners
  stage but no shipped-posture C=4 control; without it the combo C=4 numbers are ungradeable).
- Windows `W1-Rel` exe md5s are not stable across rebuilds of identical sources, so that leg is a
  compile/link check only.
- No engine file was edited after `9bd88794`; the board ran on the frozen bytes and the tree stayed
  dirty=0.

## Evidence index (Phase 3 additions, the Linux RTX 3080 Ti 12 GB test host `/var/tmp/m9a-logs/live1/`)

- `m9a2_board2.sh` / `m9a2-board2.out` / `m9a2-board3.out`, `STATUS5.txt`
  (`STAGE g1/g2/agi` earlier, `STAGE perf1 rc=0`, `STAGE parity1 rc=0`, `BOARD2-OK`)
- `m9a2_board3.sh` / `m9a2-board4.out`, `STATUS6.txt` (`STAGE combo1 rc=0`, `BOARD3-OK`)
- `stage-1-g1c.log`, `stage-2-g2c.log`, `stage-agi3.log`, `stage-perf1.log`, `stage-parity1.log`,
  `stage-combo1.log`
- `logs/board-perf1.json`, `logs/board-parity1.json`, `logs/board-combo1.json`,
  `logs/board-perf1-q0-portfail.json`, `logs/needles-q1b.txt`, `logs/needles-w1.txt`,
  `logs/{q0,q1a,q1b,q2,q3,z0,z0b,z1a,z1b,z1bb,z2,z3,w0,w1,w2}.{eng,boot}.log`,
  `logs/ag-*.json`, `logs/traces-*.jsonl`, `logs/clamp-*.txt`
- `m9a2_perf.py` (md5 `8a9c19144d80f9d6a9131b0e7b3e7635` with the port fast-fail), `m9a2_stop.sh`
- `agi/serve-i1-hit1.log`, `agi/serve-i2-hit0.log` (frozen-binary probe legs, `bulk_close_failed=2
  clearing=1 stale=0 gather_indexer_failed=0`)


---

## Archive note — correctness-only merge (2026-12-20)

This branch (feat/m9a-correctness-v020-373) carries only the M9-A correctness items: D0 (dflash2 bind_vocab UAF), D7 (banner/comment refs), A-GI instrument + fix + unit arm (ITEM 1a/1b), and ITEM 1c (ExpertCache reported-failure consume + test corrections). The A-P1 (HG_M9A_PF_CHUNK_OPT / HG_M9A_PF_CHUNK_STRETCH), A-P2.3 (HG_M9A_GDN_FUSE) and A-P3 (HG_M9A_TTFT_OPT) lever code and arms are archived on exp/m9a-prefill-levers @ 94f18e55, not merged. The Phase 2/3 lever descriptions and perf-board numbers above were measured on the lane binary; none of that lever code exists on this branch.
