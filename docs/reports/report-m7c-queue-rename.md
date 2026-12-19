# M7-C (Card 1.5) - the engine_full FIFO latch and the hydragen_serve rename

Branch `feat/m7c-queue-v020-365` @ 47fbbe68 (chain 62252446 -> 3c24a2ba -> 47fbbe68), base 62252446 (v0.1.1).
Authority: §487 (the Card 1.5 contract) and the Architect's ruling to advance offline. This dispatch was 100%
offline: no GPU serve arm was started anywhere, and the ms01 work was build-only under `~/g9/bench.lock`
(taken 06:41Z, released 07:20Z, boot pin ea653ca2-4f60-4d21-9244-87ba70c4d001 confirmed before any of it).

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
| B3 | the TU diff is banner-only | PASS | base blob + the three banner substitutions == the new file except line 1 (the header comment): 1 differing line out of 5303; `ERR OVERLOADED` emitters unchanged at 19 |
| B4 | drafting.py matches BOTH spellings | PASS on real binaries | new name/new banner, new name/old banner, old name/new banner, old name/old banner all resolve to `hydragen-v2` |
| B5 | server.py scrapers keep `(?:hydragen |v2 )serve` | PASS | `ConvCacheLog.V2PREFIX`, `V2STATE`, `V2CensusLog.LINE` widened; `serve/test_monitor.py::TheRenamedServeBanners` feeds both spellings and gets the same census cards |
| B6 | live docs only | PASS | 18 references updated across README/ARCHITECTURE/TUNING/UPSTREAM_DELTA; `docs/CHANGES.md` untouched (the ledger is the coordinator's) |
| C1 | Linux tests-ON build | PASS | `/var/tmp/hydragen-m7c/build-tests`: 150/150 targets, `hydragen_serve` md5 `04482a700793edb6a85c1f02424059ec`, `hydragen_v2_core_test` md5 `1db38c89f4d4632a00e5cda82067bd56` |
| C2 | Linux W1-Rel build | PASS, with a disclosed pre-existing warning set | `build-w1rel` (Release, `STRATA_WERROR=OFF` per §440): rc=0, md5 `e6d98545520678465ef4c9354ddb53ed`, 0 errors, 10 warnings - all `-Wmisleading-indentation` at lines 283-323, the shipped option parser. The base TU at 62252446 produces the same 10 warnings at the same lines, and with `STRATA_WERROR=ON` the base fails with the same 10 errors, so the rename adds no warning |
| C3 | zero strata_engine link deps | PASS | the ninja link line of `hydragen_serve` is identical to the base `hydragen_v2_serve` link line (`hydragen_v2_core strata_kernels_cpu ggml-cpu strata_kernels strata_core strata_pf_own ggml-base strata_quant` + CUDA); `libstrata_engine.a` is not produced in either tree; `nm -C` finds 0 `strata::engine` symbols; `ldd` shows only CUDA/system |
| C4 | md5 of the new build | `04482a700793edb6a85c1f02424059ec` (tests-ON), `e6d98545520678465ef4c9354ddb53ed` (W1-Rel) | §478: nvcc embeds the build path, so these belong to `/var/tmp/hydragen-m7c`. The TU blob md5 `5280518137d159d445474b718d2fb147` is identical at 3c24a2ba and 47fbbe68, so both binaries were built from the final tip's source |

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

## Files

engine/serve/server.py; engine/serve/test_engine_queue_latch.py (new); engine/serve/test_monitor.py;
engine/src/hydragen/hydragen_serve.cpp (renamed from hydragen_v2_serve.cpp); engine/cmake/hydragen_v2.cmake;
engine/CMakeLists.txt (two comment lines); engine/strata_control/drafting.py;
engine/tests/terminal/test_drafting.py; README.md; docs/ARCHITECTURE.md; docs/TUNING.md;
docs/UPSTREAM_DELTA.md. `serve/test_parallel.py` was authorized and needed no change.

## Left for the ledger

- The §487 live ms01 C=8 closed-loop burst bar - the 503-storm disappearing and the p95 TTFB claim - needs a GPU
  serve arm and was not run. It is unverified, not failed.
- `composition.cpp:356` still prints `hydragen v2 pool: workers=...`. It is a different banner, in a file this
  lane may not touch, and `docs/TUNING.md` documents it accurately as shipped.
- Comment-only references to the old TU name remain in `hydragen/composition.hpp`, `dflash2_drafter.hpp`,
  `bulk_prefill.cpp`, `composition.cpp`, `hydragen_v2_core_test.cpp` and `v2_kernels.cu`. All are outside the
  authorized set; none is functional.
- Line endings: the TU's git blob is LF at base and at the tip, the Windows working tree is CRLF and stayed CRLF
  (5302 CRLF pairs, 0 lone LF, 0 double CR). The ms01 tree received the LF blob through `git archive`.
