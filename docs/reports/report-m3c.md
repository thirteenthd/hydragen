# 349 M3-3 — `--batch auto` + the P3 bulk-open headroom guard (m3c packet)

Worker: m3c (Orca task_2b7daef16ebf). Branch `feat/m3-batch-auto-bulk-guard-349`, cut at `8b2de81b`
(the 348 closure merge). Spec: the 349 PRE-ARM banked VERBATIM on dev at `69b3b5ef` (counter 307).
Everything below was produced by this worker on modelserver01 (RTX 3080 Ti 12288 MiB) unless a line
says it is a banked number from an earlier round.

## 0. Branch state (disclosed per coordination `msg_188e4e440192`)

Orca auto-created this worktree on `thirteenthd/m3c` at `8b2de81b`; the owner branch-naming rule
forbids that prefix. The worktree was moved onto the pre-registered §349 branch before any commit:
`git status -sb` reads `## feat/m3-batch-auto-bulk-guard-349...origin/feat/m3-batch-auto-bulk-guard-349`,
HEAD `9641c462`, and `git ls-remote origin` shows only `refs/heads/feat/m3-batch-auto-bulk-guard-349`
(no `thirteenthd/m3c` locally or on origin). Both 349 commits (`673b1da7`, `9641c462`) are on that
branch and pushed. Nothing was re-cut, merged, pruned or ff-synced.

## 1. What shipped (4 code files; the 5th authorized file is this packet)

`git diff --stat 8b2de81b..HEAD` — 4 files changed, 365 insertions(+), 16 deletions(-):
`engine/serve/server.py` +61/-2, `engine/src/hydragen/bulk_prefill.cpp` +105/-1,
`engine/src/hydragen/hydragen_v2_core_test.cpp` +96/-0, `engine/src/hydragen/hydragen_v2_serve.cpp`
+119/-13. Commits: `673b1da7` (the feature), `9641c462` (build fix, see §3).

### 1.1 P3 — the bulk-open free-headroom guard (`bulk_prefill.cpp`)
New free functions (declared by hand in `hydragen_v2_serve.cpp` and in the unit TU; `bulk_prefill.cpp`
defines them — `hydragen_v2_core` links `strata_pf_own`, `engine/CMakeLists.txt:634-635`):

- `v2_bulk_min_free_mib()` — `HYDRAGEN_V2_BULK_MIN_FREE_MIB`, read ONCE per `bulk_open`, default
  **512 MiB**, `0` disables. Engagement is proven by a one-time stderr banner, not by silence:
  `bulk: open headroom guard (§349 P3): HYDRAGEN_V2_BULK_MIN_FREE_MIB=<n> MiB (0 disables; the
  256-row floor holds a hard 384 MiB)`.
- `v2_bulk_open_headroom_action(free_mib, min_free_mib, tried_rows)` → 0 run / 1 narrow / 2 refuse.
  Narrowing halves the fit while `tried_rows > 256`; at 256 rows it refuses unless the open would
  still leave ≥ 384 MiB free.
- In the fit loop, **only on the `tier_released_` path** (the path that actually allocates device
  bytes): after `bulk_alloc` succeeds, `cudaMemGetInfo`; action 2 → `bulk_free_buffers()` +
  `restore_expert_tier()` + `err = "OVERLOADED bulk headroom (free=<n>MiB)"` and `return false`;
  action 1 → `tried /= 2` and retry with a logged line. The `tier_borrowed_` path is deliberately
  excluded: it allocates no device bytes, and the 43 banked borrow opens never OOMed (43 opens,
  0 deaths) while the release path landed at 505 MiB free and died 3× in `iq_embed_rows`
  (`/var/tmp/opt348/logs/strata-g348r6-ovl-calib-fix.log`, `grep -c "iq_embed_rows: out of memory"`
  = 3, each directly behind `... free 505 MiB of 12150 MiB, tier_released 1, tier_borrowed 0`).
  This keeps the coal/C4 arm (`PF_BORROW=1`, 6,314 MiB tier) byte-for-byte in its shipped shape.
- `v2_pf_borrow_want_open(want_open, tier_bytes)` — the §347 coalesce fit ladder extracted verbatim
  (inert at `want_open <= 4096` or tier ≥ 4256 MiB; else 5120 / 4096 / 3584). `run_bulk_prefill_slot`
  now calls it on the per-slot path (the named port of the `run_coalesce_wave` ladder at
  `hydragen_v2_serve.cpp:2087-2090`), and `run_coalesce_wave` calls the same function, so one
  arithmetic is graded once. Thresholds and results are unchanged.
- `v2_bulk_kv_chunk_trip(active_non_hold, free_mib, chunk_kv_mib)` — the pre-KV-chunk guard:
  `active_non_hold >= 2 && free_mib < chunk_kv_mib + 384`. A solo slot is immune.

### 1.2 P3 in serve (`hydragen_v2_serve.cpp`)
- `run_bulk_prefill_slot`: `want_open` is no longer const and passes through `v2_pf_borrow_want_open`
  with `E.mc.experts().bytes()`. On `!opened`, if the error starts with `OVERLOADED bulk headroom`
  the slot is refused **structurally**: `ERR OVERLOADED bulk headroom (free=%zuMiB need=%lldMiB)`,
  `++E.refused`, `++E.refused_bulk`, `return false` → the caller's pass-level `bulk_close` +
  `end_slot("error")` retire the pages. There is NO fall-through to the window path: the window path
  holds the same floor, so dripping the prompt through it would only move the death later. Any other
  `bulk_open` failure keeps the shipped fall-through, byte-identical.
- Before each KV chunk in the chunk loop: count `active_non_hold` (`s.active && !s.co_hold`),
  `chunk_kv_mib = (take + tail) * E.geo.bytes_per_token_all_layers() >> 20`, `cudaMemGetInfo`; on trip
  flush the checkpoint cache (`ck_drop` over `E.ckpt_lru`, clear `E.ckpt`, `++E.prefix_pressure`),
  re-check, and if it still trips refuse the same way.
- Census line gains `refused_bulk %lld` (the admit line: `refused_sla … refused_vram … dec_ewma_ms …
  refused_bulk …`).

### 1.3 `--batch auto`
- `hydragen_v2_serve.cpp`: `--batch` accepts case-insensitive `auto` → `o.batch_auto = true`,
  `o.batch = (int) strata::kernels::kWindowMaxT` (16). The numeric form is untouched. After the tier
  boot, if `batch_auto` and `HYDRAGEN_V2_ADMIT_MIN_TIER_MIB` was not explicitly set,
  `E.admit_min_tier_mib = v2_auto_admit_floor(boot_tier_mib, E.admit_min_tier_mib, env_set)` with
  `boot_tier_mib = E.mc.expert_tier_bytes() >> 20`, and the banner
  `v2 serve batch=auto -> slots=%d auto_admit_min_tier_mib=%lld (boot_tier=%lld MiB%s)`.
- Floor arithmetic (`v2_auto_admit_min_tier_mib`): `boot > 4864` → `min(boot-512, max(4352, boot*75/100))`,
  else `max(0, boot*75/100)`; `boot <= 0` → 0. `v2_auto_admit_floor` lets an explicit env value win,
  including an explicit `0`.
- `engine/serve/server.py`: `BATCH_AUTO`/`BATCH_AUTO_SLOTS`/`batch_is_auto`/`batch_asked` helpers;
  the three sites that used to `int()` the value (`StrataEngine.__init__` `asked=`,
  `parallel_slots()`, the `requested_slots` block) and `parallel_args()` route through them, so
  `--batch auto` never raises `ValueError` and never silently leaves `requested_slots` at 1.
  `parallel_slots()` answers `BATCH_AUTO_SLOTS` (16) for `auto`; `parallel_args()` adds no second
  `--batch` when the args already carry one.

### 1.4 Unit suite (`hydragen_v2_core_test.cpp`, tag `[m3_batch_auto_guard]`)
Grades the shipped arithmetic, not a copy: floor at boot 6314→4735, 5914→4435, 4300→3225, 2000→1500,
branch boundary 4864→3648 / 4865→4352, `0`→0, `-7`→0; explicit-env override precedence
(`(6314,5800,true)==5800`, `(6314,0,true)==0`, `(6314,0,false)==4735`); the PF_BORROW ladder inert at
≥ 4256 MiB and stepping below; `v2_bulk_kv_chunk_trip` solo-immune, `(2,400,94)` trips,
`(2,478,94)` pays exactly, `(2,1059,94)` clears; the knob read round-trip (`0`→0, `768`→768,
unset→512).

## 2. Trees, binaries, engagement

- Candidate tree `/var/tmp/hydragen-m3c` at the pushed tip `9641c462`; build dir `build-g349`
  (configure flags verbatim from the 348 build1, incl. `-DCMAKE_CUDA_ARCHITECTURES=86-real`,
  `-DSTRATA_WINDOW_MAX_T=16`, `-DHYDRAGEN_V2_KERNELS=ON`, `-DSTRATA_GEOMETRY=flash_next`).
- Comparator tree `/var/tmp/hydragen-m3cctl` at `8b2de81b62e253c468f2e83525f77dc073a15244` (NEW —
  348's comparator tree was `hydragen-m3bctl` at the 348 tip; 349's Gate-2 comparator is the base).
- Binary md5s (`/var/tmp/m3c-logs/build1-md5.txt`): cand `hydragen_v2_serve`
  `53e6280e03c011b65c5f9a08b4fcd4b2`, cand `hydragen_v2_core_test` `d2d499b06d5f9a2dd436d3b656111d2c`,
  ctl `hydragen_v2_serve` `97f8e66980b29d2ce0a01042702bc49e`, ctl `hydragen_v2_core_test`
  `8c3f4b5c666070b8d499429d60373af5`. `grep -c 'error:'` on the cand build log: **0**.
- Engagement (`strings -a build-g349/hydragen_v2_serve`): `OVERLOADED bulk headroom` ×5, and the
  banner literal `v2 serve batch=auto -> slots=%d auto_admit_min_tier_mib=%lld (boot_tier=%lld MiB%s)`
  present. Gate 1 re-checks all six literals as a clause (`ENGAGE-CLAUSE`).

## 3. Build-stage defect (disclosed; no gate was scored on the failed tree)

The first `build-g349` (tree at `673b1da7`) failed with 33 errors in ONE TU
(`hydragen_v2_core_test.cpp.o`): `reference to 'hydragen' is ambiguous` ×8, `'drafter' was not
declared in this scope` ×18, `'pl' was not declared in this scope` ×4, `'Dflash2Drafter' is not a
member of '{anonymous}::hydragen'`. Root cause: the §349 predicate declaration block had been placed
INSIDE the test TU's `namespace {`, creating `{anonymous}::hydragen` and shadowing `::hydragen` for
the whole test body. `hydragen_v2_serve.cpp` compiled clean in the same run. Fixed by moving the block
to file scope (`9641c462`), re-fetched and rebuilt: BUILD-OK, 0 errors. Re-gate note: the scored cand
`hydragen_v2_serve` md5 is the SAME as the failed run's (`53e6280e…`) because `9641c462` touched only
the test TU; the scored `hydragen_v2_core_test` is new (`d2d499b0…`, it did not exist before the fix).

## 4. Harness chain (md5 src → dst; sources left banked, untouched)

Cloners (in this packet's commit? no — kept on ms01/worker workspace): `clone349.py`, `clone349b.py`.
Both print the per-file replacement table and abort if a pattern is missing, so no clone can silently
diverge. All clones are LF-normalized on ms01 (CRLF law).

| clone | src md5 | dst md5 | lines | changed |
|---|---|---|---|---|
| `m3c_run.sh` (from `m3b_run.sh`) | `e717f8f3e1cce89053c60f5b68c265d1` | `84b1debfdc299b465a908cc979625a5a` | 402→412 | 30 |
| `m3c_mkcfg.py` (from `m3b_mkcfg.py`) | `574a04c0c221f7dd9f90eb04217a3b22` | `adaf9106e646b610079f7c833d8a6758` | 311→328 | 25 |
| `m3c_flood.py` (from `m3b_flood.py`) | `d00260d60bf83e96729c446acb95650a` | `e449fdb47cd5782b7a4a631a9da78011` | 117→120 | 3 |
| `m3c_payload_flood.sh` | `ca15a5d103e65bd7cc05b43c34369877` | `70de57130aae627b0a9b2bf222e2b753` | 8→11 | 7 |
| `m3c_parity2.py` (Gate 2) | `44b4c6f5373fb70ba21d2e009569cf72` | `17218586b36ba8dec39b46767ae7aa7a` | 274→282 | 20 |
| `table-m3c.py` (from `table-m3b.py`) | `353c90b161f6d381bae7ac319d4e3093` | `54b861888758a1cd62c2e6dda0f679cd` | 154→156 | 4 |
| `m3c_board1.sh` (from `m3b_board1.sh`) | `6fe3405fb5e48d123ba3bb35c8350a64` | `663776e7c259df743193707d9c36d56f` | 189→210 | 93 |
| `m3c_board2.sh` (from `m3b_board2.sh`) | `b19b3478b104c100f3952bcbe2824e15` | `76051bea096e53dda23be2747c3a9f11` | 151→166 | 81 |
| `m3c_board3.sh` (from `m3c_board2.sh`) | `76051bea096e53dda23be2747c3a9f11` | `015af58a713050a1b26812d5c20da6ea` | 166→159 | — |
| `m3c_build1.sh` (from `m3b_build1.sh`) | — | `f828fa5305cbc7ce65fdee944788330a` | 69 | — |
| `m3c_gate1.sh` (from `m3b_gate1.sh`) | `7737 B source` | `ba3f18e39d2ff20f70acf6a0bd7a44af` | 135→~147 | — |
| `test_overloaded_503.py` (from `/var/tmp/opt348`) | `691dec9d65206c2d27a9f3f329ee0efd` | `da10f69407c877729317ce5fd3eeee85` (local) / `e412b655f24489502deb92bb50720e5f` (ms01, LF-normalized) | 176 | 3 |
| `m3c_clauses.py` | NEW (the 349 clause set; the 348 scorer scored the 348 clauses) | `3adda81639e58b55cb5f7bfcb738baca` | — | — |
| `m3c_chain.sh` | NEW (sequencer, hard-stop on first FAIL) | `6ceeb7ef842f7a56122f4c2bf107f80d` | — | — |

Named changes, in short: path/slug swaps only (`/var/tmp/m3c-logs`, `/var/tmp/opt349`,
`status-349.txt`, `build-g349`, `[b]uild-g349`, `m3c_run.sh`, `table-m3c.py`, `m3c_clauses.py`,
`DONE-M3C-*`, `[m3cboard]`), plus the explicitly named additions: `BATCH_ARG` in `m3c_mkcfg.py`
(appends `--batch <value>` to the engine args; absent/empty leaves the args byte-identical to 348) and
`HYDRAGEN_V2_BULK_MIN_FREE_MIB` in its env-passthrough tuple; `SERVE_DIR=/var/tmp/m3c-serve` in
`m3c_run.sh`; the board arms (`g349-coal`, `g349-auto-scale`, `g349-p3-calib`, `g349-p3-q429`,
`g349-auto-flood`); and per-arm additive telemetry lines in the boards (batch=auto banner, the §349
guard banner, the `OVERLOADED bulk headroom` count, the `iq_embed_rows` OOM count, the engine-start
count, the bulk-open count and how many opens took `tier_released 1`). No board `arm()` body was
edited.

## 5. Posture deltas vs the 348 rig (disclosed, not hidden)

1. **Serve tree.** The 348 rig ran `/var/tmp/m3b-serve/serve/server.py` md5
   `d3a4c37f319a3439babf5da90d225a10`. The 349 rig runs `/var/tmp/m3c-serve` = a byte-copy of that
   tree with `serve/` overlaid by the candidate tree's `engine/serve` at the gated tip, so
   `serve/server.py` md5 = `e520d44bb86087d0d8f1648f67e4fc23` = the repo deliverable. This is required
   (the 349 `--batch auto` plumbing lives in `server.py` and must be what runs) and it is a real
   delta: the ms01-lineage clone and the repo file at `8b2de81b` differ by 198 diff lines — the clone
   carries ms01-only code (`STRATA_YIELD_AFTER_S`, `slot_t_free`, `_recent_reads`, a BADM-status-2
   `ValueError`) and lacks the repo's §348 r6-C `ignore_eos` forwarding. The clone tree stays banked
   at `/var/tmp/m3b-serve`, untouched.
2. **Gate 3 posture** is exactly the preamble's: `TIER_MIB=6394`, COALESCE off, admission knobs
   unset, `--batch 8`, q429 `C=12 --max-queue 0`, flood timeout 1800. The 348 r6 arms ran
   `TIER_MIB=4300`; 349 names 6394, so the arms are not comparable to r6 numbers line-for-line —
   they are compared to the r6 *clause shape*, and the r6 numbers are quoted where useful.
3. **Gate 1 carries the 348 graph8 probe unchanged** (superset, not a 349 clause) and adds the
   `[m3_batch_auto_guard]` unit requirement and the six-literal engagement clause.
4. `m3c_clauses.py` states in each line detail the interpretation it used where the banked clause
   text leaves one open (C6/C8 "200 or structured 503" scored as `errs <= engine structured
   refusals`; `live_slots_min` = min over every `N/M live slots` line).

## 6. Gates

PENDING — filled in as each gate lands (§7 defects, §8 what is left).
