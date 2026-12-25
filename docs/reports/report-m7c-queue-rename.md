# M7-C (Card 1.5) - the engine_full FIFO latch and the hydragen_serve rename

Branch `feat/m7c-queue-v020-365` @ 5b733e71 (chain 62252446 -> 3c24a2ba -> 47fbbe68 -> de11d7d6 -> 5b733e71), base 62252446 (v0.1.1).
Authority: §487 (the Card 1.5 contract) and the Architect's ruling to advance offline. This dispatch was 100%
offline: no GPU serve arm was started anywhere, and the Linux RTX 3080 Ti 12 GB test host work was build-only under `<bench-output-dir>/g9/bench.lock`
(taken 06:41Z, released 07:20Z; taken again 08:55Z, released 09:01Z for the W1-Rel re-verify; boot pin
ea653ca2-4f60-4d21-9244-87ba70c4d001 confirmed before any of it). The §487 live the Linux RTX 3080 Ti 12 GB test host bar was run afterwards in a
separate dispatch under the Architect's ARM GO, on the frozen tip `de11d7d6` - see "Live the Linux RTX 3080 Ti 12 GB test host C=8 burst addendum".

## Clause table

| # | Clause | Verdict | Evidence |
|---|--------|---------|----------|
| A1 | OVERLOADED with active_slots>0: release the slot, latch, queue FIFO on slot_cv | PASS | `serve/test_engine_queue_latch.py::test_a_...`; the refusal handler is the `except EngineOverloaded` arm of the batch admission in `server.py` |
| A2 | FIFO order preserved | PASS | `::test_b_...` - admissions TAGC, TAGD, TAGE in arrival order; one refusal latches, three arrivals take queue places |
| A3 | a slot returning wakes the head waiter only | PASS | `::test_c_...` - one BDONE admits exactly one, in order |
| A4 | active_slots==0 still answers 503 + Retry-After | PASS | `::test_d_...` - the §348 M3-2 answer stands |
| A5 | --max-queue N overflow is a 429 | PASS | `::test_e_...` |
| A6 | --max-queue 0 is strict fail-fast (latch off) | PASS | `::test_f_max_queue_zero_answers_the_fourth_arrival_with_429`, `::test_f_max_queue_zero_never_queues_behind_a_full_engine` |
| A7 | full serve suite, Windows, like-for-like against the base | PASS | control at 62252446: `Ran 1540`, failures=4 errors=6 skipped=39. Branch at 47fbbe68: `Ran 1550`, failures=4 errors=6 skipped=39. The ten named tests are identical (`diff` of the two name lists is empty): ten new tests, zero new failures |
| A8 | terminal suites, Windows | PASS at parity | base 9 failed / 2920 passed / 90 skipped / 27 errors / 438 subtests in 28:28; branch 9 failed / 2923 passed / 90 skipped / 27 errors / 438 subtests in 27:50; the 36 named FAILED/ERROR entries are identical sets. See "How the terminal leg had to be run" |
| B1 | TU renamed `hydragen_v2_serve.cpp` -> `hydragen_serve.cpp`, CMake target with it | PASS | `git mv` (recorded as `R`), `cmake/hydragen_v2.cmake:68-73`; the ninja target list shows `hydragen_serve`, and `hydragen_v2_serve` appears in no `build.ninja` |
| B2 | banners `hydragen v2 serve` -> `hydragen serve` | PASS | 0 old spellings left in the TU; 34 `hydragen serve ` strings in the built binary, 0 old |
| B3 | the TU diff carries no behaviour change | PASS | at 3c24a2ba: base blob + the three banner substitutions == the new file except line 1 (the header comment) - 1 differing line out of 5303. At 5b733e71 the only further change is ten shipped option-parser one-liners split onto their own lines (30 insertions / 10 deletions, no braces, no reordering). `ERR OVERLOADED` emitters unchanged at 19; the rebuilt binary is byte-identical to the pre-split one |
| B4 | drafting.py matches BOTH spellings | PASS on real binaries | new name/new banner, new name/old banner, old name/new banner, old name/old banner all resolve to `hydragen-v2` |
| B5 | server.py scrapers keep `(?:hydragen |v2 )serve` | PASS | `ConvCacheLog.V2PREFIX`, `V2STATE`, `V2CensusLog.LINE` widened; `serve/test_monitor.py::TheRenamedServeBanners` feeds both spellings and gets the same census cards |
| B6 | live docs only | PASS | 18 references updated across README/ARCHITECTURE/TUNING/UPSTREAM_DELTA; `docs/CHANGES.md` untouched (the ledger is the coordinator's) |
| C1 | Linux tests-ON build | PASS | `/var/tmp/hydragen-m7c/build-tests`: 150/150 targets, `hydragen_serve` md5 `04482a700793edb6a85c1f02424059ec`, `hydragen_v2_core_test` md5 `1db38c89f4d4632a00e5cda82067bd56` |
| C2 | Linux W1-Rel build, zero warnings | PASS | `build-w1rel` (Release, `STRATA_WERROR=OFF` per §440): rc=0, md5 `e6d98545520678465ef4c9354ddb53ed`, 0 errors, **0 warnings naming `hydragen_serve.cpp`** (was 10 `-Wmisleading-indentation` at lines 283-323 of the shipped option parser - the same 10 the base TU at 62252446 emits, so the rename added none; they are pre-existing v0.1.1 code). Split at 5b733e71 and rebuilt: warnings naming the TU 0, errors 0, and the binary md5 is **unchanged**, i.e. the emitted code is byte-identical |
| C3 | zero strata_engine link deps | PASS | the ninja link line of `hydragen_serve` is identical to the base `hydragen_v2_serve` link line (`hydragen_v2_core strata_kernels_cpu ggml-cpu strata_kernels strata_core strata_pf_own ggml-base strata_quant` + CUDA); `libstrata_engine.a` is not produced in either tree; `nm -C` finds 0 `strata::engine` symbols; `ldd` shows only CUDA/system |
| C4 | md5 of the new build | `04482a700793edb6a85c1f02424059ec` (tests-ON), `e6d98545520678465ef4c9354ddb53ed` (W1-Rel) | §478: nvcc embeds the build path, so these belong to `/var/tmp/hydragen-m7c`. The TU blob md5 is `5280518137d159d445474b718d2fb147` at 3c24a2ba/47fbbe68/de11d7d6 and `88e2dccbd80592ef791496a7083a0eca` at 5b733e71; the binaries built from both are byte-identical, which is the strongest available evidence that the ten-line split changed no code |

## What the latch does

`hydragen_serve.cpp` refuses an admission with `ERR OVERLOADED ...` for reasons the server cannot see from its own
slot table - the interactive-SLA guard (`HG_SLA_MAX_MS`) and the VRAM floor (`HG_ADMIT_MIN_TIER_MIB`). Before this
card the server answered 503 and every refused arrival hammered the engine again at once. With other slots still
running, that refusal is a *when*, not a *no*:

1. the claimed slot goes straight back (`_release_refused_slot`) - nothing was read, so no BDONE is owed;
2. the engine latches full (`engine_full`) and the request takes its place in `full_q` (`_full_join`);
3. every arrival that comes while the latch is up joins the line instead of sending a BGEN the engine just
   refused;
4. a slot coming back - its BDONE, or any other slot return: the ten `slot_cv.notify_all()` sites now call
   `_slot_back()` first - falls the latch, and `_full_gate` lets exactly one through, the head of the line;
5. the head's own claim re-latches for whoever is behind it, so one freed slot admits exactly one new request;
6. a latch with nothing running any more is stale and falls at the next pick, so a queue can never wait on an
   idle engine;
7. `restart()` drops the latch: a new engine process has said nothing, and the line keeps its order into it.

Fail-fast paths are untouched. A refusal with no slot active is still the 503 + Retry-After of §348 M3-2.
`--max-queue` overflow is still the HTTP 429. `--max-queue 0` turns the latch off entirely
(`apply_queue_policy`), which is the strict fail-fast the flood arms measure. cancel, `--queue-timeout`
(`QueueWaitExpired` -> 429) and the QUEUE_BEAT_S keepalive keep the behaviour they had, because the latch waits
inside the same free-slot loop that already implements them. The solo path (the GEN reader's `ERR` branch) keeps
its shipped 503: there is no slot to hand back there and the request itself is what the engine refused.

## How the terminal leg had to be run

`tests/terminal/test_net_guard.py` asserts at import time that the `conftest.py` network guard is installed, so
the terminal tests abort under plain `unittest` (`AssertionError: the network guard of conftest.py is not
installed`). They run under pytest, which is what `conftest.py` is written for. The contract interpreter
(`py -3.12`, the one `docs/reports/report-m6-windows.md` §7 names) had neither pytest nor textual, so
`pytest==9.1.1` and `textual==8.2.8` - both already pinned in `requirements-dev.txt` - were installed for this
leg. 14 terminal modules import textual; without it they cannot be collected at all.

Both legs were run twice, branch and a base worktree at 62252446, same interpreter, same flags
(`pytest tests/terminal -q --continue-on-collection-errors`), and the named FAILED/ERROR sets diff empty.
28 of those entries trace to `ModuleNotFoundError: No module named 'numpy._core._multiarray_umath'`: the numpy
on this box is a cp314 build and cannot be imported by 3.12. That is an environment fact, identical on both
trees, not a result of this change. The serve suite was left on `unittest` discovery
(`-s serve -t . -p "test_*.py"`) exactly as `report-m6-windows.md` §10 measures it, with a pre-change control run
on 62252446 so the comparison is like-for-like.

## W1-Rel zero-warning addendum (5b733e71)

The first W1-Rel pass reported 10 warnings, all `-Wmisleading-indentation`, at `hydragen_serve.cpp:283-323`:
the `--tier-rebalance`, `--tier-min-slots`, `--residency-break-swaps`, `--prefix-cache-entries`,
`--prefix-cache-tokens`, `--prefix-cache-depth`, `--reserve`, `--park`, `--park-budget` and `--park-min-tokens`
arms each put `if (!take(...)) return false;` and the assignment it does *not* guard on one line. They are
v0.1.1 code: the base TU at 62252446 emits the same 10 warnings at the same lines, and with `STRATA_WERROR=ON`
the base fails with the same 10 errors, so the rename introduced none.

The bar asks for a zero-warning build, so the ten were split onto their own lines - no braces, no reordering,
no behaviour. Re-verified on the Linux RTX 3080 Ti 12 GB test host under the bench lock: `build-w1rel` rc=0, 0 errors, 0 warnings naming
`hydragen_serve.cpp`; `build-tests` rc=0, 0 warnings naming the TU; both binaries keep 34 `hydragen serve `
strings and 0 old ones, 0 `strata::engine` symbols, 0 `libstrata_engine.a`, 0 strata-named shared deps.
The binary md5s are unchanged from the pre-split build (`e6d98545520678465ef4c9354ddb53ed`,
`04482a700793edb6a85c1f02424059ec`) - the compiler emitted identical code, which is the cleanest available
proof that the split was cosmetic.

## Live the Linux RTX 3080 Ti 12 GB test host C=8 burst addendum (frozen `de11d7d6`, evidence `/var/tmp/m7-logs/live6/`)

Rig: `the Linux RTX 3080 Ti 12 GB test host`, RTX 3080 Ti 12 GB, boot id `ea653ca2-4f60-4d21-9244-87ba70c4d001` re-verified
before every leg against `/var/tmp/m2b-logs/boot-id.txt`; `~/g9/bench.lock` taken 09:35:51Z, released 10:19:44Z;
clamp captured read-only (`power.limit=260.00W`, `gpu-management=active`, never `-pl`/`-lgc`); the certified
quiesce gate run before and after every engine launch; one runner; dmesg power-guard one-strike, never tripped.
Binary `/var/tmp/hydragen-m7c/build-tests/hydragen_serve` md5 `04482a700793edb6a85c1f02424059ec`, verified before
AND after each leg - identical every time. The tree was synced to the frozen tip with `git archive de11d7d6`:
`serve/server.py` md5 `9da1ec567adf39e0a047c7a8a0a2a3bd`, `hydragen_serve.cpp` md5
`5280518137d159d445474b718d2fb147`. No rebuild, no edit. One identity nuance, stated plainly: the binary under test
was built from the `5b733e71` TU (the ten one-line splits), while the synced tree carries the `de11d7d6` TU; the
W1-Rel re-verify already proved those two TUs emit byte-identical binaries (same md5 `04482a70...`), so the arm
ran the code the card froze.

Arm: the frozen `g34-m7` certified config with `exe` swapped to the branch binary and the arm's experiment pins
(`HG_M7A_FAST_COMBINE`, `HG_DEV_HIT_PLAN`) dropped, so the engine ran shipped defaults. `server.py` translates the
config's `parallel=4` into `--batch 4`, so the engine banner reads `posture batch_auto=0` with `batch_slots=4`;
the card's "--batch auto" was therefore not applied as an engine flag - disclosed rather than silently changed.
Client: `bench/agentic/run_suite.py --engine hydragen --sizes 4096 --C 8 --styles closed --modes fixed --repeats 1
--no-canaries --no-invariance --seed 20269` (closed-loop, fixed prompts, greedy, sustained concurrency 8).

**LEG 1 - latch ON, `--max-queue` unset.** 88 rows, all `ok`: **0.00 pct HTTP 503**, 0 pct 429, 0 timeouts,
`NULL_STATUS=0`, `EMPTY_OK=0`, 0 OOM hits (word-boundary grep; a naive `oom` substring grep hits the word "room"
in two banner notes and is disclosed here so nobody re-counts it as a fault). Engine alive at end (pid 157444;
RSS 44.79 GB at boot to 51.31 GB at end as the host expert tier warms; GPU back to 9 MiB and host_avail back to
61.9 GB after teardown - no leak). Banner in stderr: `hydragen serve: HydraGen engine=0.1.1 posture batch_auto=0
pingpong=1 state_io=1 basinkv=1 host_experts=arena coalesce_prefill=4 draft_mode=none spec_pilot=0`, with 0
old-name banner lines. Census from `/v1/status` (40 samples): `concurrency.serving=4`, `activity.in_flight` peak
**8** (C=8 held end to end), last sample `requests=89 in_flight=4`. **The `engine_full` latch did NOT fire**: 0
latch lines in the serve log, 0 `ERR OVERLOADED` lines in the engine log. Mechanism, from the shipped code path:
with `--max-queue` unset the server queues the four arrivals beyond its four batch slots itself, so the engine is
never offered more work than it has slots for and never refuses. The 503 storm is gone because the queue absorbs
it - which is the bar's intent - but the engine-driven latch branch is not reachable by load alone on this rig,
and is proven only by `serve/test_engine_queue_latch.py` (7 tests).

**LEG 2 - strict fail-fast, `--max-queue 0`.** 224 rows: 22 `ok` + **202 `error:429` (90.18 pct)**, 0 pct 503, 0
timeouts, `NULL_STATUS=0`, `EMPTY_OK=0`, 0 OOM. Rejection body verbatim:
`{"error": {"type": "rate_limit_error", "code": "admission_full", "message": "the inference admission limit is full; retry later"}}`.
Census (8 samples): `serving=4`, `in_flight` peak 4 - the overflow never reached the engine. Latch: 0 lines, as
designed, because `--max-queue 0` turns it off.

**LEG 2b - `--max-queue 0`, 300 s flood window then an explicit sanity request.** 224 rows: 27 `ok` + 197
`error:429`, 0 pct 503, 0 null/empty rows. Engine alive right after the flood (pid 162610) and served two sanity
requests at `http=200`, contents `Mars` and `still here`. Teardown `procs=0 port8181=0`, md5 re-verified.

Rename parity visible in the live logs: the certified m9s arm log carries 14 `hydragen v2 serve: note, ...` lines;
each live6 leg carries exactly 14 `hydragen serve: note, ...` lines - same emitters, new prefix. The phrase
`v2 core` survives inside those note bodies; it is not the serve banner prefix and is out of this lane's scrub.

Clause table on the box: `/var/tmp/m7-logs/live6/m7c-live-clauses.txt`, generated from the artifacts by
`/var/tmp/m7c-clauses.py`. Artifacts: `ceremony.txt`, `clamp.txt`, `serve-leg{1,2,2b}.boot`,
`engine-leg{1,2,2b}.log`, `status-leg*.jsonl`, `bench-leg*.out`, `sanity-leg2b.json`,
`results/20261219-*_m7c-leg{1,2,2b}/cells/*`, harness `/var/tmp/m7c-live-b.sh` and `/var/tmp/m7c-live-leg2b.sh`.

## Files

engine/serve/server.py; engine/serve/test_engine_queue_latch.py (new); engine/serve/test_monitor.py;
engine/src/hydragen/hydragen_serve.cpp (renamed from hydragen_v2_serve.cpp); engine/cmake/hydragen_v2.cmake;
engine/CMakeLists.txt (two comment lines); engine/strata_control/drafting.py;
engine/tests/terminal/test_drafting.py; README.md; docs/ARCHITECTURE.md; docs/TUNING.md;
docs/UPSTREAM_DELTA.md. `serve/test_parallel.py` was authorized and needed no change.

## Left for the ledger

- The §487 live the Linux RTX 3080 Ti 12 GB test host C=8 closed-loop burst bar is now RUN (see the live addendum). LEG 1: 88/88 rows `ok`,
  **0.00 pct HTTP 503**, 0 OOM, 0 null/empty rows, engine alive at end. LEG 2 (`--max-queue 0`): 202/224
  structured HTTP 429 rejections with `code: admission_full`, 0 pct 503, engine alive and serving two sanity
  requests after the flood. **The `engine_full` latch did not fire in any live leg**: with `--max-queue` unset the
  server's own queue absorbs the C=8 overflow (in_flight peaked at 8 against 4 batch slots), so the engine never
  emits `ERR OVERLOADED` and the latch branch is exercised only by `serve/test_engine_queue_latch.py`. Two things
  this arm did NOT measure, stated so the ledger does not over-claim: no pre-latch baseline binary was launched, so
  "the 503 storm disappears" is shown as an absolute (0 pct 503 under flood), not as a before/after delta; and the
  measured p95 TTFB at C=8 was 59.1 s with the bench's own `slo_pass=false` (its SLO thresholds are not tuned to a
  12 GB rig), so no p95 TTFB improvement is claimed here.
- `composition.cpp:356` still prints `hydragen v2 pool: workers=...`. It is a different banner, in a file this
  lane may not touch, and `docs/TUNING.md` documents it accurately as shipped. The live arms surfaced a second
  survivor of the same kind: the engine's own option notes print `hydragen serve: note, --prefill is not
  implemented by the v2 core` (14 such lines per leg, 14 in the certified m9s log too - same emitters, new prefix).
  The phrase `v2 core` sits in the note body, not the banner prefix, so it is outside this scrub; both are
  candidates for the later comment/banner sweep, not for this lane.
- Comment-only references to the old TU name remain in `hydragen/composition.hpp`, `dflash2_drafter.hpp`,
  `bulk_prefill.cpp`, `composition.cpp`, `hydragen_v2_core_test.cpp` and `v2_kernels.cu`. All are outside the
  authorized set; none is functional.
- Line endings: the TU's git blob is LF at base and at the tip, the Windows working tree is CRLF and stayed CRLF
  (5302 CRLF pairs, 0 lone LF, 0 double CR). The Linux RTX 3080 Ti 12 GB test host tree received the LF blob through `git archive`.
