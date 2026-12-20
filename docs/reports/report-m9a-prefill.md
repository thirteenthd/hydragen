# M9-A Phase 1 — H0 build, gates, B0 baseline, A-GI + §389 repros (ms01, 2026-12-19/20)

Lane `feat/m9a-prefill-v020-373` @ `5237ee81` (Commit 1 = D0 UAF cherry-pick `0d2d0595` +
D7 banner/comment sweep). Dispatch ctx_c2dfb934bd2e / task_7efc2c1bb82c, per Architect GO
msg_7cbecee5f1f6 (§534). No engine code was edited in this dispatch; this report is the
only committed artifact. All measurements below were produced by this worker on ms01 in
this dispatch; findings from reading code are marked as unconfirmed static analysis.

## Rig and ceremony

- Host ms01 (modelserver01.chung.lan), RTX 3080 Ti 12 GB, boot id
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

## Evidence index (ms01 `/var/tmp/m9a-logs/live1/`)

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
