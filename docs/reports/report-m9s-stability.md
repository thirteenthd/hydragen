# M9-S (§365) v0.1.1 Stability Validation — G1–G4 Board

Branch `feat/v020-stability-m9s-365`, tip `1990dbe1` (merge-base `d12098f8`, PR #7 canary-hang watchdog carried);
measurement rig `modelserver01.chung.lan`, tree `/var/tmp/hydragen-m9s`, gated build
`/var/tmp/hydragen-m9s/build-m9s-tests`, logs `/var/tmp/m9s-logs` + `/var/tmp/opt365`. Boot id
`046119cf-12b5-4912-9f93-91eb5e55cd34` — unchanged since dispatch (uptime since Dec 17 16:44, NO reboot, NO power
event), pinned verbatim with dashes and re-verified before and after every arm. Engine **v0.1.1**: gated
`hydragen_v2_serve` md5 `b983e664a3921bc616d30ed2259aca91`, `hydragen_v2_core_test` md5
`6db39877055cd3aaff304c04a0b3981e` — both re-verified at every arm's pre-flight, **no rebuild** at any point.
Rig: RTX 3080 Ti 12 GB, Qwen3.8-Flash-Next IQ3_XXS, power clamp **260.00 W** (current == requested; `nvidia-smi
-pl`/`-lgc` NEVER used), `nvidia-smi` gpu-management active, driver 595.112.07 == dpkg
595.112.07-0ubuntu0.26.04.1. Zero `HG_*` environment overrides on any arm. Control = `self` on every arm.

**Verdict: STRICT ZERO-FAIL across the full M9-S board.** All gates G1, G2, waves 1+4, needle fix-leg 12/12,
G3.1, G3.2 (68k repro), G3.3, G3.4 and G4-flood PASS. This packet records the three remaining arms executed this
session (G3.3, G3.4, G4-flood) under the Architect's §494 ruling, carries the certified arms verbatim, and banks the
harness findings. **HOLD** — no merge, no tag, no ff-sync, no prune (the v0.1.1 tag chain per §476/§480 requires
Architect review + the merge-window law first).

## 1. Scope and rulings

The board was pre-registered verbatim before arming in §472 (OWNER GO e726) and re-confirmed in §480. The §494
Architect ruling (msg_c52d70a3a209) retired the `g365_run.sh` detached shell-runner chain after three sessions of
collisions/orphans and a wedged box (§492, §493), and assigned the remaining board to ONE foreground single-process
Python driver with a process-group lifetime lock, strict sequential arms, per-arm ceremony/quiesce/lock, and a
1-strike infra breaker that reassigns live ms01 validation to `bot:Tester`.

§495 recorded ms01 self-recovering without reboot (reclaim storm cleared, boot-id unchanged, ceremony green) and
dispatched the Python-driver worker `ctx_a6b7f3e156aa`. §496 recorded that worker's results: **G3.1 PASS** and
**G3.2 68k repro PASS**, then the **1-strike breaker fired** — the worker's 600 s tool call closed the ssh/stdout
pipe at 20:20:44Z, the driver raised `BrokenPipeError` in `log()` before writing its verdict, and its finally-teardown
SIGTERM'd serve mid-payload, leaving G3.3 at 3/4 cells INCOMPLETE (the engine was innocent: census 84 requests,
0 refused/leaks/spin/split, zero livelock/cublasCreate/OOM). Per §494 the remaining scope — **growth-32k-C2 re-run +
growth-32k-C4, G3.4 closed-loop, G4-flood** — was reassigned to `bot:Tester` with the robust driver
`g365_py_driver.robust.py` (md5 `a62a628e667772b0540a181564ad27db`) and the certified-arms list. **This packet is
that reassignment's outcome.**

Certified arms — G1, G2, waves 1+4, needle fix-leg 12/12, G3.1, G3.2 68k repro — **STAND and were NOT re-run**
(§494/§496: do not re-burn ms01). They are carried verbatim in §2. The three new arms are in §3.

## 2. Certified arms — carried verbatim (not re-run this session)

| Gate | Result | Certified evidence (verbatim) |
| --- | --- | --- |
| G1 | PASS | Re-run GREEN on post-bump binary `b983e664` (§480); banner `engine=0.1.1`; banked hash full 64 hex. |
| G2 | PASS | Re-run GREEN on post-bump binary `b983e664` (§480); full-64-hex; banked hash full 64 hex. |
| Waves 1+4 | PASS | Fixed C=4 leg meets G4 bars (§484): PRIME prefill_tps **2003.5** (>= 1911.7), fleet **78.5** (>= 74.0), dec **84.1** (>= 78.0), canary **5/5**, refused_bulk **0**. |
| Needle fix-leg | PASS 12/12 | §488: 128k **FOUND 123,082 tok 100 s**, `NEEDLE-RC=0`, `ALL-DONE failed=0` at 18:53:33Z. |
| G3.1 | PASS | §496, verdicts file: boot clauses verbatim — `prompt chunk: 7168 cells (<=256: window rows per stream; >256: N_fresh > 256 routed to BulkPrefillPass up to 7168 rows)` and `hydragen v2 serve: HydraGen engine=0.1.1 posture batch_auto=0 pingpong=1 state_io=1 basinkv=1 host_experts=arena coalesce_prefill=4 draft_mode=none spec_pilot=0`; cold 4k C=1 **p50 1899.0 ms / p95 2419.2 ms <= 2500 ms**, ok 2/2, 0 refusals. |
| G3.2 (68k natural repro) | PASS | §496, verdicts file: `68k depth 50%: FOUND (68,296 prompt tokens, 48 s)`, rc=0, timed_out=False, elapsed 48.6 s. The §488 one-time 68k stall did NOT reproduce a second time. |

## 3. New arms this session (Tester, robust driver `a62a628e`)

Each arm was launched as ONE detached single-process driver invocation (`--arm <name>`), ceremony + quiesce +
bench.lock + assert-clean + boot + pre-flight (chat-probe 200 + live engine PID + md5 `b983e664`) + payload +
score-from-existing-artifacts + killpg teardown + lock release, all self-contained. Arms were run strictly
sequentially (one at a time); the host was re-censused clean between arms. The robust driver self-logs to
`/var/tmp/m9s-logs/g365_py.out`, writes its checkpoint and verdicts on every exit branch, and guards `log()` against
`BrokenPipeError`/`SIGPIPE` — it survived end-to-end with no pipe-death.

### 3.1 G3.3 — 32k fixed+growth multi-turn at C=2 and C=4 (PASS)

Payload: `run_suite.py --config g365_bench_g33.json` (32768 tokens; C=2,4; fixed+growth; closed; r=1; warmup=4;
min_steady_requests=20; min_steady_s=60). Payload rc=0, report.md 4245 bytes, 4 cell summaries.

| Cell | requests | ok | errors | refusals_503 |
| --- | --- | --- | --- | --- |
| fixed-32k-C2 | 6 | 6 | 0 | 0 |
| fixed-32k-C4 | 6 | 6 | 0 | 0 |
| growth-32k-C2 | 21 | 21 | 0 | 0 |
| growth-32k-C4 | 24 | 24 | 0 | 0 |

| Clause | Bar | Measured | Verdict |
| --- | --- | --- | --- |
| cell-plan-complete | exactly 4 expected cell summaries | 4 found | PASS |
| zero-identical-cycle-livelock | 0 identical-cycle / livelock lines in serve log | 0 | PASS |
| zero-cublasCreate-errors | 0 cublasCreate lines in serve log | 0 | PASS |
| zero-OOM | 0 OOM lines in serve log | 0 | PASS |
| requests-complete | every expected cell: requests_ok==requests, errors==0, refusals_503==0 | all cells complete | PASS |

The **growth-32k-C4 cell that caused the §496 hard-stop completed cleanly (24/24, 0 errors, 0 refusals)**, and
growth-32k-C2 completed 21/21 — the v0.1.0 StateIOService restore-unwind livelock that blocked 32k–128k multi-turn
is **not present** on v0.1.1. The prior run's 4 growth-32k-C2 errors were connection-refused from the mid-payload
teardown, not engine faults (§496); they did not recur. The fixed-32k cells re-validate clean (6/6, 6/6), matching
the certified fixed-32k-C2 6/6 and fixed-32k-C4 7/7 carry-forward (request counts vary with the 60 s steady window;
both runs had 0 errors / 0 refusals).

### 3.2 G3.4 — 4k/8k C=4 closed loop (PASS)

Payload: `run_suite.py --config g365_bench_g34.json` (4096+8192 tokens; C=4; fixed+growth; closed; r=1; warmup=10;
min_steady_requests=40; min_steady_s=60). Payload rc=0, report.md 4499 bytes, 4 cell summaries.

| Cell | requests | ok | errors | refusals_503 | refusals_503 % |
| --- | --- | --- | --- | --- | --- |
| fixed-4k-C4 | 27 | 27 | 0 | 0 | 0.0 |
| growth-4k-C4 | 30 | 30 | 0 | 0 | 0.0 |
| fixed-8k-C4 | 24 | 24 | 0 | 0 | 0.0 |
| growth-8k-C4 | 21 | 21 | 0 | 0 | 0.0 |

| Clause | Bar | Measured | Verdict |
| --- | --- | --- | --- |
| cell-plan-complete | exactly 4 expected cell summaries | 4 found | PASS |
| zero-identical-cycle-livelock | 0 identical-cycle / livelock lines | 0 | PASS |
| zero-cublasCreate-errors | 0 cublasCreate lines | 0 | PASS |
| zero-OOM | 0 OOM lines | 0 | PASS |
| requests-complete | every cell: requests_ok==requests, errors==0, refusals_503==0 | all cells complete | PASS |
| refusals_503<=10pct-per-cell | per-cell refusals_503/requests <= 10% | all cells <=10% (all 0.0%) | PASS |
| zero-permanent-vram-floor-latch | 0 fully-refused cells and 0 latch log lines | all_refused=[] latch_lines=0 | PASS |
| canary-100pct | 100% canary recall (every canary entry pass_rate==1.0) | bad=none | PASS |

Every C=4 cell ran with **zero 503 refusals** — the v0.1.0 sustained-C>=4 VRAM-floor refusal storm (4,392 refusals
at C>=4 in the locked v0.1.0 baseline) does **not** recur at C=4 on v0.1.1, and there is no permanent vram-floor
latch. Canary recall is 100%.

### 3.3 G4-flood — C=12 flood (PASS)

Payload: `g365_flood.py --url http://127.0.0.1:8181 --c 12 --rounds 6 --max-tokens 512 --timeout 1800`
(~19.5k-token prompts). Payload rc=0, flood JSON 14715 bytes. 72 requests total: **69× 200, 3× 503, 0 null,
0 429, 0 400, 0 other-5xx, 0 conn-error.** The 3× 503 were all structured (`Retry-After: 1`, `code=overloaded`)
from a single worker thread across its rounds — the engine shed load correctly under 12-way concurrency.

| Clause | Bar | Measured | Verdict |
| --- | --- | --- | --- |
| flood-json-present | non-empty flood JSON | 14715 bytes | PASS |
| n200>0 | at least one 200 | n200=69 | PASS |
| zero-null-status | 0 rows with status null/conn-error | null_rows=0 nconn_error=0 | PASS |
| 503-structured | every 503 has Retry-After=1 and code=overloaded | unstructured=0 | PASS |
| zero-other-5xx | 0 non-503 5xx responses | n5xx_other=0 | PASS |
| zero-400 | 0 HTTP 400 responses | n400=0 | PASS |
| zero-OOM | 0 OOM lines in serve log | 0 | PASS |
| engine-alive-after | chat-probe 200 + >=1 engine PID + md5 b983e664 after flood | chat=200 pids=[1158123] md5_ok=True | PASS |

**Zero null-status requests** — the §485 flood-arm contamination (30 nulls from a torn-down serve) does not recur
on a clean single-runner flood. The engine survived the flood intact (chat-probe 200, live PID, md5 unchanged).

## 4. Full board clause table

| Gate | Arm | Clauses (all PASS) | Key measured |
| --- | --- | --- | --- |
| G1 | certified | (Linux tests-ON + parity, §480) | GREEN on `b983e664`, banner engine=0.1.1 |
| G2 | certified | (full-64-hex, §480) | GREEN on `b983e664`, full 64 hex |
| Waves 1+4 | certified | PRIME / fleet / dec / canary / refused_bulk | 2003.5 / 78.5 / 84.1 / 5/5 / 0 |
| Needle | certified | 12/12 legs FOUND | 128k FOUND 123,082 tok 100 s, NEEDLE-RC=0 |
| G3.1 | certified | boot-chunk-7168, boot-engine-0.1.1, single-4k-C1-cell, cold-4k-C1-ttft<=2500ms, requests-complete | p50 1899.0 / p95 2419.2 ms, ok 2/2, 0 refusals |
| G3.2 | certified | 68k-leg-rc0, 68k-leg-found | FOUND 68,296 tok 48.6 s, rc=0 |
| **G3.3** | **new** | cell-plan-complete, zero-identical-cycle-livelock, zero-cublasCreate-errors, zero-OOM, requests-complete | 4 cells (6/6, 6/6, 21/21, 24/24), 0 livelock/cublas/OOM |
| **G3.4** | **new** | cell-plan-complete, zero-livelock, zero-cublasCreate, zero-OOM, requests-complete, refusals_503<=10pct, zero-permanent-vram-floor-latch, canary-100pct | 4 cells (27/27, 30/30, 24/24, 21/21), 0 503s, 0 latch, canary 100% |
| **G4-flood** | **new** | flood-json-present, n200>0, zero-null-status, 503-structured, zero-other-5xx, zero-400, zero-OOM, engine-alive-after | 72 req: 69×200, 3×503 structured, 0 null, 0 OOM, engine alive |

## 5. Harness findings (banked for the review verdict)

These are runner/coordination findings, NOT engine faults. Every one was contained during the campaign and none
invalidates a gate verdict.

1. **payload.out staging flaw (§486).** `g365_needle.sh` stages both the natural and the fix needle legs to the same
   output file `g365-needle-payload.out`, so the fix leg overwrote the natural leg's payload capture (the natural
   leg's CENSUS-MISSING + VS-YARDSTICK legs were lost). Per-leg output filenames are now required; the needle fix-leg
   12/12 was re-captured under distinct filenames.

2. **v0a–v3 control obsolete (§484, §488).** The legacy v0a–v3 control boot crashes with the m9s binary, so the
   runner sat in its boot-retry loop until coord killed it. Control was set to `self` on every arm. No §472/§480 bar
   is control-relative (all absolute, scored by clauses), so the control leg is an obsolete yardstick — flagged for
   the Architect's review verdict, formally skipped.

3. **Async launcher collision (§492).** The `g365_final.sh` fire-and-forget launcher scored clauses in ~5 s against
   nonexistent logs (false NO-LINE/TTFT-NA/zeros) and spawned five concurrent `g365_run.sh` racers on port 8181.
   Contained by killing the family and rebuilding as a strictly sequential launcher. Superseded entirely by the §494
   single-process Python driver.

4. **Invalid child-count assertion (§493).** `pgrep -c g365_run.sh == 1` is not a valid collision signal — one runner
   spawns subshell instances (3 present in the clean 18:25 run). The correct collision signal is concurrent
   `bench.lock` holders or interleaved slug status lines. Banked so a future runner does not false-stop on it.

5. **boot-id dash format (§492).** The §488 re-pin wrote `boot-id.txt` with `tr -d` (stripping dashes) while the
   `/proc` value carries dashes, so every ceremony `BOOTID-MISMATCH` line was a coord error, not a rig fault. The
   file now holds verbatim `/proc` content (`046119cf-12b5-4912-9f93-91eb5e55cd34`), and the driver pins it verbatim.

6. **Pipe-death vs the robust driver (§496).** The prior session's foreground single-process driver had its ssh/stdout
   pipe closed by a 600 s tool call; its unguarded `log()` raised `BrokenPipeError` before writing the verdict, and
   the finally-teardown SIGTERM'd serve mid-payload (G3.3 3/4 cells incomplete — engine innocent). The robust
   successor `g365_py_driver.robust.py` (md5 `a62a628e667772b0540a181564ad27db`) ignores `SIGPIPE`, guards `log()`
   against `BrokenPipeError`/`OSError`, self-logs to `g365_py.out`, and writes its checkpoint + verdicts on every exit
   branch. Launched detached (setsid+nohup, stdout to a per-arm run log) and polled via the checkpoint, it survived
   all three arms end-to-end with clean teardowns — the pipe-death failure mode did not recur.

## 6. Rig-safety compliance

- Boot-id `046119cf-...` pinned verbatim (with dashes) and re-verified before and after every arm; NO reboot, NO
  power event (uptime since Dec 17 16:44).
- Power clamp 260.00 W held (current == requested) throughout; `nvidia-smi -pl` / `-lgc` NEVER used; gpu-management
  active.
- Gated binary md5 `b983e664a3921bc616d30ed2259aca91` re-verified at every arm's pre-flight and after the flood;
  **no rebuild** at any point. core_test md5 `6db39877...` verified at ceremony.
- Zero `HG_*` environment overrides on any arm; control = `self` on every arm.
- Per-arm `bench.lock` acquire/release (holder `g365-py-<arm>`); quiesce gate (load < 5, GPU idle, zero serve procs)
  before every launch; assert-clean (zero serve PIDs + port 8181 closed) before every boot; killpg teardown verified
  clean after every arm; host re-censused clean between arms.
- Scored only after payload rc + non-empty artifact verification; per-leg/per-arm filenames; certified arms not
  re-run.

## 7. Verdict and HOLD

**STRICT ZERO-FAIL.** Every M9-S gate passes on v0.1.1 (gated binary `b983e664`): the StateIOService restore-unwind
livelock that blocked 32k–128k multi-turn on v0.1.0 is gone (G3.3 growth-32k-C2/C4 complete clean), the sustained-C>=4
VRAM-floor refusal storm is gone at C=4 (G3.4 zero 503s, zero permanent latch, canary 100%), and the C=12 flood sheds
load with structured 503s and zero null-status (G4-flood).

Per §476/§480 the v0.1.1 tag chain is: strict zero-fail + Architect review → merge-window law → `--no-ff` into main →
annotated tag v0.1.1 on the merge commit → ff-sync ms01 → prune `feat/v020-stability-m9s-365` → m7 rebase. **This
packet does not execute any of those steps.** HOLD until the Architect reviews and opens the merge window.

*Executed by Tester (bot:tester) under Architect ruling §494/§496 reassignment; robust driver
`g365_py_driver.robust.py` md5 `a62a628e667772b0540a181564ad27db`; arms g33/g34/g4f run 2026-12-18 20:43–21:24 UTC.*