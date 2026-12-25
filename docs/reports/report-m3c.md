# 349 M3-3 — `--batch auto` + the P3 bulk-open headroom guard (m3c packet)

Worker: m3c (Orca task_2b7daef16ebf). Branch `feat/m3-batch-auto-bulk-guard-349`, cut at `8b2de81b`
(the 348 closure merge). Spec: the 349 PRE-ARM banked VERBATIM on dev at `69b3b5ef` (counter 307).
Everything below was produced by this worker on the Linux RTX 3080 Ti 12 GB test host (RTX 3080 Ti 12288 MiB) unless a line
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

Cloners (in this packet's commit? no — kept on the Linux RTX 3080 Ti 12 GB test host/worker workspace): `clone349.py`, `clone349b.py`.
Both print the per-file replacement table and abort if a pattern is missing, so no clone can silently
diverge. All clones are LF-normalized on the Linux RTX 3080 Ti 12 GB test host (CRLF law).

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
| `test_overloaded_503.py` (from `/var/tmp/opt348`) | `691dec9d65206c2d27a9f3f329ee0efd` | `da10f69407c877729317ce5fd3eeee85` (local) / `e412b655f24489502deb92bb50720e5f` (the Linux RTX 3080 Ti 12 GB test host, LF-normalized) | 176 | 3 |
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
   delta: the Linux RTX 3080 Ti 12 GB test host-lineage clone and the repo file at `8b2de81b` differ by 198 diff lines — the clone
   carries the Linux RTX 3080 Ti 12 GB test host-only code (`STRATA_YIELD_AFTER_S`, `slot_t_free`, `_recent_reads`, a BADM-status-2
   `ValueError`) and lacks the repo's §348 r6-C `ignore_eos` forwarding. The clone tree stays banked
   at `/var/tmp/m3b-serve`, untouched.
2. **Gate 3 posture** is exactly the preamble's: `TIER_MIB=6394`, COALESCE off, admission knobs
   unset, `--batch 8`, q429 `C=12 --max-queue 0`, flood timeout 1800. The 348 r6 arms ran
   `TIER_MIB=4300`; 349 names 6394, so the arms are not comparable to r6 numbers line-for-line —
   they are compared to the r6 *clause shape*, and the r6 numbers are quoted where useful.
3. **Gate 1 carries the 348 graph8 probe unchanged.** Precision per coordination `msg_cb9879d2e719`:
   the banked 349 Gate-1 clause is the tag `[m3_admit_graph8 admit]`, which
   `hydragen_v2_core_test --unit` prints (scored in the unit section); the probe section scores the
   different tag `[m3_admit_graph8 graph8] PASS`. The probe is kept because it proves the graph
   admit path is untouched by 349, not because the banked clause needs it. Gate 1 additionally
   carries the `[m3_batch_auto_guard]` unit requirement and the six-literal engagement clause.
4. `m3c_clauses.py` states in each line detail the interpretation it used where the banked clause
   text leaves one open (C6/C8 "200 or structured 503" scored as `errs <= engine structured
   refusals`; `live_slots_min` = min over every `N/M live slots` line).

## 5b. Harness additions made after the Linux RTX 3080 Ti 12 GB test host outage (Gate-1 clause gap closed)

Re-reading the 349 PRE-ARM text at `69b3b5ef` in full (after coordination `msg_cb9879d2e719`
corrected one of my readings) surfaced binding clauses my harness did not yet score:

Gate 1, verbatim: *"ctest exact failing set {#142,#338}; [m3_batch_auto_guard], [coalesce_plan],
[m3_admit_graph8 admit] PASS; nm -C 0 forbidden legacy symbols; server.py py_compile + units proving
(a) --batch auto parses zero ValueError adopts INFO batch_slots=16, (b) ERR OVERLOADED bulk headroom
maps to HTTP 503 + Retry-After: 1 + code overloaded with 0 restarts, (c) existing 503 + ignore_eos
tests pass."*

Gate 2, verbatim: *"ratified posture (--batch 4, C2 keys 0, COALESCE=0, admission unset) 2/2
byte-identical (8c14097c pinned / 5994c3dc unset), refused 0, refused_bulk 0."*

What changed, complete:

1. **NEW `/var/tmp/opt349/test_batch_auto_349.py`** (not a clone) - 9 tests: `batch_is_auto`
   case-insensitivity; `batch_asked` reads `auto` as 16 and numbers unchanged (`8`->8, `4`->4,
   absent->0, dangling flag->0); `parallel_slots` never hands a non-numeric figure downstream; a fake
   engine printing `INFO context=131072 batch_slots=16` behind `--batch auto` yields
   `e.info["batch_slots"] == 16` and `e.batch == 16` with zero ValueError (clause (a)); the shipped
   numbered form still adopts what the engine reports; the bulk-headroom string
   `OVERLOADED bulk headroom (free=402MiB need=512MiB)` gives a structured 503 + `Retry-After: 1` +
   code `overloaded` on `/v1/chat/completions`, `/v1/messages` and `/v1/responses`, never a 400, and
   the Service's engine object is unchanged after two refusals; the real `StrataEngine` reader raises
   `EngineOverloaded` (not `ValueError`) and keeps the same pid across two refusals (clause (b)).
   No GPU. A Windows-only `.bat` shim wraps the fake engine so the same assertions run on a
   workstation; the scored the Linux RTX 3080 Ti 12 GB test host run takes the POSIX shebang path.
2. **`m3c_gate1.sh`** named change **N6**: runs that test under `~/hydragen-live-venv/bin/python3`
   against the repo `server.py`, logs `$L/testauto349.log`, prints `AUTO503TEST-RC`, the ok-line
   count, the test file's md5, and `AUTO503-CLAUSE: PASS|FAIL`; the verdict grep now fails on
   `AUTO503-CLAUSE: FAIL`. Header N4 reworded for the graph8 distinction above. N2 tightened: the
   UNIT-CLAUSE now asserts all three banked tags explicitly (`[m3_batch_auto_guard]`,
   `[coalesce_plan]`, `[m3_admit_graph8 admit]`) - a suite can pass while a dropped test disappears
   from it silently. In the interrupted run `coalesce_plan` and `m3_admit_graph8 admit` each carried
   `lines=1` in `unit-cand.log`, so the tightening matches what the candidate already produced.
   md5 chain `ba3f18e39d2ff20f70acf6a0bd7a44af` -> `a31a6b41be1ed43db1fef88c9a81aef9` (N6) ->
   **`9c0d3e4ccde281a5c26eb71ff395aab9`** (N2 tightening).
3. **`m3c_clauses.py`** Gate-2 block extended: for every parity leg it reads the leg's own stderr
   (`/var/tmp/m3c-logs/logs/<tag>.err`) and asserts census `refused 0`; on candidate legs it also
   asserts `v2 serve admit: refused_bulk 0`. Comparator legs (the `8b2de81b` binary, which has no
   `refused_bulk` field) are emitted as SKIP with that reason, never as a pass.
   md5 `3adda81639e58b55cb5f7bfcb738baca` -> **`b857dae39fcc7c74db4b7d78b84c7090`**.
4. **Pre-the Linux RTX 3080 Ti 12 GB test host smoke run of the new test (disclosed as NOT the scored run):** on this Windows
   workstation against the repo `engine/serve/server.py` at the pushed tip, with the repo `engine/`
   on `PYTHONPATH` and `M3C_SERVE_ROOT` pointing at it: `Ran 9 tests ... OK` (RC=0), using the Hermes
   venv interpreter (3.11, has jinja2) because the standalone 3.14 lacks jinja2. The scored run is
   the Linux RTX 3080 Ti 12 GB test host Gate-1 section under `<bench-output-dir>/hydragen-live-venv/bin/python3`. Local md5
   `7e93cc06ecc287ea96ac6216aa49c48e`; the Linux RTX 3080 Ti 12 GB test host md5 after `sed -i 's/\r$//'` is printed into
   `gate1-status.txt` by N6.
5. **Packet-integrity defect (mine, disclosed):** the appendix write in commit `650f2afc` used a
   paginated reader that returns line-numbered text, so every line of this file gained a `N|` prefix
   and Appendix A gained a second prefix layer. `650f2afc` is therefore a corrupted packet blob; this
   commit replaces the file with a clean rebuild from `a30a51cf` plus the §5/§5b/Appendix A content.
   No code, harness or gate artifact was affected - only this markdown file.

## 5c. The Linux RTX 3080 Ti 12 GB test host outage, the crash evidence, and the recovery (all lines produced by this worker)

Timeline of the crashed run (from the artifacts, which survived the power-cycle on `/var/tmp`):

| UTC | event |
|---|---|
| 15:52:50 | `m3c_chain.sh` started Gate 1 (`GATE1-START … tree=/var/tmp/hydragen-m3c/build-g349`) |
| 16:23:38 | `GATE1-VERDICT: PASS`, `DONE-M3C-GATE1 PASS`, `GATE1-END` written |
| 16:23:38.8 | `~/g9/bench.lock` created by the Gate-2 driver, holder line `m3c-parity2` |
| 16:24:03 | last line of the previous boot's journal (the GPU fan monitor), nothing after it |
| ~16:27 | box unreachable (ssh timeout); coordination confirmed no ping, 22/8181/8080 closed |
| 17:56:25 | box back up (owner power-cycle), GPU 9 MiB used, 59 GB RAM free |
| 19:18:38 | recovery sequence done, `m3c_chain.sh` relaunched with Gate 1 in full |

**Where the death actually landed (correction to the "8-bind probe" hypothesis).** The crashed run's
`gate1-status.txt` carries the complete Gate-1 clause list ending with `[m3_admit_graph8 graph8]
PASS (captures 4 replays 104448 repatch_fail 0 spin 0)`, `GRAPH8-CLAUSE: PASS (bit-exact vs
DEC_GRAPH=0, clause PASS)`, `GATE1-VERDICT: PASS`. Gate 2 then started: `parity-m3c.out` written at
16:24, `logs/m_ctl_pin.err` = 40,960 B (comparator leg ran to completion), `logs/m_cand0_pin.err` =
**0 bytes**. So the box died ~25 s after the probe finished clean, during the **first candidate-engine
boot of the Gate-2 parity legs**. On this evidence the carried probe section is cleared as the crash
mechanism; the open question is a candidate engine boot at parity posture on a 60 GB host with the
journal history below. (§5d later pins the exact instants from file mtimes — 16:24:27.06Z and
19:49:21.107Z — and clears the 349 code path; this paragraph is kept as written at the time.)

**GPU-degradation context banked for the owner hardware pass** (coordination `msg_75cbc4da9c7e`). The
crashcap's all-boot NVRM/Xid sweep found a prior GPU fault storm on this card that is **not** part of
either death but is material to a hardware verdict: Dec 11 08:12:25 an `Xid 13` (graphics exception)
storm plus `Xid 31` MMU-fault lines naming pid 2327646 `hydragen_v2_ser`, with further `Xid 31` at
08:15:34 and 15:34:43. Neither Dec 12 death window contains any `NVRM` or `Xid` line at all (no Xid 79
fell-off-bus, no Xid 62), which is why the deaths read as power removal rather than a GPU drop. Also
banked here as a harness defect, now fixed: `nvidia-smi --query-gpu` rejects `power.average_draw` on
driver 595.91.07, so the first crashcap's live-draw line errored — see §5e for the field-list fix and
the corrected capture.

**Journal evidence (previous boot is persistent).** `journalctl -b -1 -p err --since "2026-12-12
15:40" --until "2026-12-12 16:35"` → `-- No entries --`: no error-priority entry in the death window,
consistent with an instant fault rather than a slow degradation. The same boot carries the host-RAM
kill history for this class:

```
Dec 04 20:33:23 kernel: Out of memory: Killed process 3765367 (hydragen_v2_cor) total-vm:50853412kB, anon-rss:24273388kB, file-rss:70280kB, shmem-rss:8192kB
Dec 07 01:22:18 kernel: Out of memory: Killed process 2732062 (hydragen_v2_ser) total-vm:121484564kB, anon-rss:42629444kB, file-rss:67724kB, shmem-rss:1636488kB
Dec 07 05:38:08 kernel: Out of memory: Killed process 2781486 (hydragen_v2_ser) total-vm:119398268kB, anon-rss:42620180kB, file-rss:67800kB, shmem-rss:1663352kB
Dec 10 21:12:52 kernel: Out of memory: Killed process 4148609 (hydragen_v2_ser) total-vm:51504112kB, anon-rss:31247716kB, file-rss:65156kB, shmem-rss:0kB
```

No cause is inferred from these lines: the 16:24 death is **not** logged as an OOM kill. They are
banked because they show 24-43 GB anon-RSS engine processes are routine on this box, which is what
the RAM watcher below is there to measure.

**Stale lock, cleared per the noclobber rule.** Holder line verbatim: `m3c-parity2` (12 bytes, mtime
`2026-12-12 16:23:38.819780884 +0000`). It is m3c-lineage from the crashed chain (the Gate-2 parity
driver writes the bare holder name; the Gate-1 probe writes `m3c-gate1 <timestamp>`), released with
`rm -f`, never `echo FREE`.

**Same-binary law re-proved after the reboot** (identical to the pre-crash values): cand
`hydragen_v2_serve 53e6280e03c011b65c5f9a08b4fcd4b2`, cand `hydragen_v2_core_test
d2d499b06d5f9a2dd436d3b656111d2c`, comparator serve `97f8e66980b29d2ce0a01042702bc49e`, comparator
core_test `8c3f4b5c666070b8d499429d60373af5`; trees at `9641c462` (cand) and `8b2de81b` (comparator).

**New observation-only harness file.** `m3c_ramwatch.sh` (md5 `e35cc0f25939c08c5a33d8bfabaf8ede`,
the Linux RTX 3080 Ti 12 GB test host md5 identical) logs host free RAM, engine RSS/VSZ and GPU used-mem every 10 s to
`/var/tmp/m3c-logs/ramwatch.log`. It scores nothing, touches no gate script, and exists so that a
second death leaves the RAM trajectory behind. Started alongside the chain at 19:18:36Z.

**Second death and the pre-staged capture.** The full re-run (chain 19:18:38Z) reached the Gate-1
clauses through `AUTO503-CLAUSE: PASS` — the new `test_batch_auto_349.py` passed 9/9 on the Linux RTX 3080 Ti 12 GB test host under
`~/hydragen-live-venv/bin/python3` — and the box went unreachable between ~19:52 and 19:57 UTC, up
only 2 h 1 m between failures. Chain hard-stopped, nothing relaunched. The artifact pull is pre-staged
as one observation-only script, `m3c_crashcap.sh` (md5 `561a60749e9725b06815ad875318f2da`, 2,328 B,
`bash -n` clean, authored locally and not yet shippable while the box is down): it dumps pstore,
`dmesg` panic/mce/xid lines, `-b -1 -p err` over 19:10–20:10 and `-b -2 -p err` over 15:40–16:35,
the OOM-kill history, `gate1-status.txt`, `parity-m3c.out` with the byte size of every `logs/*.err`
leg, and from `ramwatch.log` the max RSS per engine process plus the samples nearest each death.

**Crashcap amended for the power hypothesis (md5 chain `561a60749e9725b06815ad875318f2da` →
`965e70b47201ccfc787c6a38830b6407`, 5,034 B, `bash -n` clean).** Per coordination
`msg_b6c856ad58ed` (owner assessment: the box powers off, a load transient tripping PSU OCP/OPP
protection, which fits two instant deaths with no journal error entries at high-H2D/high-compute
boundaries and a clean 2 h idle between them), the same one-shot capture now also carries, before any
relaunch: `nvidia-smi --query-gpu` power draw/limits (current, average, enforced, default, min, max)
plus `temperature.gpu` and `clocks_event_reasons.active`, and `nvidia-smi -q -d PERFORMANCE,POWER`
grepped for HW Power Brake / SW Power Cap / Power Readings — read at boot because this state is live,
not historical; `journalctl -b all -k` grepped for `NVRM|Xid` across every boot, plus the same grep
restricted to the final seconds of each death (Xid 79/62 before the box loss would show a GPU drop
preceding it, while no NVRM line at all supports instant power loss); the identity of the GPU fan/temp
monitor and its samples around both deaths; and PCI/PSU context readable without sudo (`lspci -nn`,
nvidia-persistenced / systemd units / `rc.local` / any `nvidia-smi -pl` configuration). The RSS block
stays: host pinned-buffer allocation adds system draw, so the two hypotheses are not exclusive. No
power limit is applied by me under any circumstance — a `-pl` cap is a posture decision above this
worker and belongs to coordination and the Architect.

**What the fan monitor already tells us from the capture taken before the second death.** The process
that wrote the last line of the first crashed boot is a `python3` fan controller logging to journald
every ~2 s: `Dec 12 16:23:39 ... GPU Temp: 54°C -> Fan Speed: 53% (target: 53%)`, `16:24:01 ...
56°C -> 56%`, `16:24:03 ... 52°C -> 53% (target: 50%)`. It carries temperature and fan duty only —
no power-draw column, so it is not a direct power trace — but it is a 2-second heartbeat right up to
the death, and 52-56 °C is nowhere near a thermal trip, which argues against overheating and with an
electrical event.

**The crashed run's Gate-1 clause list is disclosure, not a scored pass** (coordination ruling
`msg_c187717bdb99`: gates are scored as wholes and the box died mid-run). For the record it was:
`CTEST-CLAUSE: PASS (failing set exactly {#142, #338})`, `UNIT-RC=0` with `coalesce_plan`,
`m3_admit_graph8 admit` and `m3_batch_auto_guard` each `lines=1`, `NM-CLAUSE: PASS` (0 forbidden,
0 archive members), `ENGAGE-CLAUSE: PASS` (5/1/2/1/2/1 lines for the six literals), `PYCOMPILE repo:
PASS`, `PYCOMPILE clone: PASS` (both `e520d44bb86087d0d8f1648f67e4fc23`), `503TEST-RC=0` (8 tests
OK), `PROBE-RC graph=0 ctl=0`, `GRAPH8-CLAUSE: PASS`. Neither the 15:52:50Z run nor the 19:18:38Z
re-run counts as a scored pass — both were cut short by a box that died mid-run — so the scored
Gate 1 is the next run on a clean box.

## 5d. Crashcap run on boot 0 — the crash picture, banked (all lines produced by this worker)

`m3c_crashcap.sh` (the Linux RTX 3080 Ti 12 GB test host md5 `965e70b47201ccfc787c6a38830b6407`, identical to local) was run at
20:24:56Z on the fresh boot, before anything was launched. Output:
`/var/tmp/m3c-logs/crashcap-20261212T202456Z.txt`, md5 `0e64e1b5d0c3b92285683f6f5a3b3837`, 38,214 B.

**Live GPU power state at boot 0 (pre-relaunch).** P8; SW Power Cap / HW Power Brake / HW and SW
Thermal Slowdown all `Not Active`; counters `SW Power Capping 0 us`, `SW Thermal 0 us`,
`HW Thermal 0 us` — reset at boot, so they are **not** treated as exoneration. `Current Power Limit
260.00 W`, `Requested 260.00 W`, `Default 400.00 W`, Min 100, Max 450; idle draw 26.29 W average.
This independently confirms the 260 W clamp (`gpu-management.service`) was in effect. Harness defect
disclosed: `nvidia-smi --query-gpu` rejects `power.average_draw` as an invalid field on driver
595.91.07, so that line errored; the `-q -d PERFORMANCE,POWER` block supplied the readings.

**NVRM/Xid.** Across all boots the only Dec 12 kernel NVRM lines are `loading NVIDIA UNIX x86_64
Kernel Module 595.91.07` at 17:56:28 (boot −1) and 20:09:32 (boot 0). The final-seconds greps for
**both** death windows are empty: no Xid 79, no Xid 62, no GPU-drop record before either box loss.
Prior, unrelated GPU-fault history banked as context: Dec 11 08:12:25 an Xid 13 graphics-exception
storm plus Xid 31 MMU faults naming `hydragen_v2_ser` (further Xid 31 at 08:15:34, 15:34:43).

**pstore.** This worker could not read it: `ls: cannot open directory '/sys/fs/pstore/': Permission
denied` (non-root), and `systemd-pstore.service` is `inactive dead` — consistent with coordination's
finding that no panic record exists. `dmesg` of boot 0 has no panic/mce/machine-check/hardware-error
line.

**Journal.** `-b -1 -p err` over 19:10–20:10 → `-- No entries --`; `-b -2 -p err` over 15:40–16:35 →
`-- No entries --`.

**Death times pinned from file mtimes (corrects the journal floor).** Last write on boot −1 is
`logs/m_ctl_pin.err` at **19:49:21.107916504Z**. Final write chain: ramwatch last sample 19:49:19.24 →
`g8-ctl.log` 19:49:20.84 → `g8-graph-tokens.txt`/`g8-ctl-tokens.txt` 19:49:20.92 (4,658 B each) →
`gate1-status.txt` 19:49:20.93 → `m3c-chain-status.txt` 19:49:20.93 → `parity-m3c.out` 19:49:20.97 →
`bench.lock` 19:49:20.97 → `logs/m_ctl_pin.out` 19:49:21.04 → `logs/m_ctl_pin.err` 19:49:21.11. So
death 2 = **19:49:21.1Z** (the journal lost 3.5 min of tail; 19:45:50 is only its floor). Death 1 =
**16:24:27.06** (mtime of `logs/m_cand0_pin.err`, 0 B), 48 s after Gate 1's verdict at 16:23:38.

**Torn-write signature.** `gate1-status.txt` is 4,096 B with its tail NUL-filled to the end,
`m3c-chain-status.txt` 166 B with NULs, `bench.lock` was 0 bytes (holder line lost), `m3c_chain.out`
empty. The last second of page-cache data is gone — the shape of power removal, not of a panic that
flushes the journal.

**Workload delta.** Neither death reached `bulk_open`: both land within 0.2 s of the parity driver
creating a leg's engine out/err files, and both legs hold **0 bytes** of engine stderr (run 1
`m_cand0_pin.err` at 16:24:27.06; run 2 `m_ctl_pin.out`/`.err` at 19:49:21.04/21.11) — the engine
never emitted a line, so it never reached CUDA-init logging. No `OVERLOADED bulk headroom` or
halving-retry line exists in any engine log; the only 5 occurrences on the box are in
`testauto349.log`, the new unit test's own fixture text. ramwatch covers only death 2 (started
19:18:36Z): last sample 19:49:19.24Z shows `hydragen_v2_cor` pid 578421 RSS **42,837,060 kB
(40.85 GB)**, VSZ 117,382,004 kB, etime 04:32; host used 43,769 MiB of 62,168, **available 18,398
MiB**; GPU 11,579 MiB used. Max RSS seen 42,925,976 kB, flat from 19:47:28 to 19:49:19. The 40.85 GB
holder was the graph8 probe's **comparator** arm (`g8-ctl`, started 19:44:47, wrote `g8-ctl.log`
19:49:20.84). Fan correlation exists only for death 1 (50→56 °C in 22 s, fan lagging target, death
24 s later); boot −1's journal lost every fan sample after 19:45:50.

**Verdict (worker's assessment, not a posture action).** Electrical, with the 349 code path cleared.
Run 2 died booting the **comparator** binary (`m_ctl_pin`, the `8b2de81b` pre-349 serve) 0.27 s after
that same binary finished the probe ctl arm; run 1 died booting the candidate after the comparator leg
had completed. In neither death was any 349 code executing — the engine had written zero bytes. With
no NVRM/Xid and no journal err entry in either window, no pstore, and a lost page-cache tail, the
pattern is instant power removal at the exec/CUDA-init burst of an engine boot, with the heavy
posture (40.85 GB RSS, 11.58 GB GPU used) as a plausible co-factor rather than the delta. Host-RAM
pressure is not the mechanism at death 2: 18.4 GB was available and RSS had been flat for over two
minutes. **No power limit has been applied by this worker** — a `-pl` cap for the probe/parity legs is
a posture decision held by coordination and the Architect.

## 5e. R1 quiesce gate — prepared, NOT armed (coordination `msg_75cbc4da9c7e`)

`m3c_chain_r1.sh` (local md5 == the Linux RTX 3080 Ti 12 GB test host md5 `4327f262315182ee5e3f702711245730`, 5,524 B, `bash -n` OK)
is the chain driver plus an R1 **quiesce gate** at every stage boundary. The armed driver on the Linux RTX 3080 Ti 12 GB test host is
still the un-patched `m3c_chain.sh` md5 `6ceeb7ef842f7a56122f4c2bf107f80d` — nothing was installed,
nothing was launched. Arming is a one-file install once the Architect rules.

Gate semantics (harness-only; no engine posture, no clause, no bar change): after each stage and
before the next engine-bearing stage, poll until (a) `pgrep -c -f "[h]ydragen_v2_"` is 0, (b)
`nvidia-smi --query-gpu=memory.free` ≥ **10,240 MiB** of 12,288, and (c) `free -m` available ≥
**40,000 MiB** of 62,168; then sleep a **settle time of 20 s**; then exec the next stage. Poll
interval 10 s, **max wait 300 s**, and a timeout is a hard-stop
(`DONE-M3C-CHAIN-FAIL quiesce-<stage>`), never a launch-anyway. Threshold rationale is written into
the file header: the engine boots idle at ~9 MiB used with `reserve_mib=1536`, and at death 2 host
available was 18,398 MiB with 40.85 GB RSS still resident, so the floors force the previous stage's
GPU tier and RSS to be reclaimed before the next exec.

Functional proof on the idle box (`m3c_quiesce_test.sh` md5 `26e4b9fcde337e5e1483660c711db811`,
extracts and calls `quiesce()` only — launches nothing): clear path
`QUIESCE dryrun: clear procs=0 gpu_free=12142MiB host_avail=60526MiB after 0s; settling 3s` →
`QUIESCE dryrun: OK`, `DRYRUN-RC=0`; unreachable-floor path
`QUIESCE dryrun-tight: TIMEOUT after 15s … (floors gpu>=10240MiB host>=999999MiB)` → `DRYRUN2-RC=1`.
Both branches verified. The gate sits at chain stage boundaries only; per-leg quiesce inside
`m3c_parity2.py` (8 sequential engine boots in one driver) is the same one-liner and is **offered, not
applied**, because that file is a banked byte-clone with a disclosed md5 chain.

**crashcap field-list fix (the disclosed harness defect).** `m3c_crashcap.sh` md5
`965e70b47201ccfc787c6a38830b6407` → **`3eb07241dcb007441631a138ed43f25d`**: driver 595.91.07 rejects
`power.average_draw` as an invalid property, which failed the whole `--query-gpu` line in capture
`0e64e1b5…`; the query now uses `power.draw` + `power.draw.instant` with a minimal-field fallback.
Re-run on the still-idle box: `crashcap-20261212T204757Z.txt` md5 `55c79039ade574c30f906e644b5ac721`,
38,542 B. Live line now reads: `RTX 3080 Ti, 26.49 W, 26.45 W, 260.00 W, 400.00 W, 100.00 W, 450.00 W,
29 C, clocks_event_reasons.active 0x…0001 (GPU Idle), SM 210 MHz / max 2100 MHz, mem 405 MHz`.
Forensic gap noted for the hardware pass: `clocks.max.sm` reports the hardware max 2100 MHz at idle,
so the service's `--max-clock 1650` ceiling is **not** observable from that field — only the
`--min-clock 210` floor is (idle SM = 210 MHz).

## 5f. R1 ruling implemented — quiesce wrapper built, staged, NOT armed (bank-then-arm)

Architect ruling (relayed by coordination `msg_e08e958e7a39`): **R1 approved**, **R2 (`-pl` cap)
rejected** — the 260 W + 1650 MHz baseline clamp stays exactly as shipped and this worker touches no
power setting; **strict 1-strike circuit breaker** — one power-off under R1 hard-stops all GPU arms and
holds for the owner hardware/PSU pass, no retries; **Gate 1 STANDS** — it PASSed in full at
`16:23:38Z` on the unchanged binaries (md5s re-proved after both reboots) and the crash landed 48 s
after the verdict, so it is **not** re-run and the chain **resumes at Gate 2 parity** under R1.

> Correction to §5c: the sentence there that "the scored Gate 1 is the next run on a clean box" is
> superseded by this ruling. The scored Gate 1 **is** the `15:52:50Z → 16:23:38Z` run on the unchanged
> binaries; the `19:18:38Z` re-run remains disclosure only and is not needed for the bar.

**R1 spec verbatim as implemented** (harness-only, zero engine/bar changes), between EVERY engine/probe
invocation: (a) wait until zero `hydragen_v2_*` processes remain; (b) poll `nvidia-smi` until
`memory.used <= 512 MiB` **and** `utilization.gpu <= 5 pct`; (c) verify host `MemAvailable >= 40 GiB`;
(d) sleep **5 s** to let VRAM/P-state settle before execing the next binary. `ramwatch.sh` stays active
throughout. One implementation only: `/var/tmp/m3c-logs/m3c_quiesce.sh`, called by the chain driver at
stage boundaries, by the parity driver per leg, by every board `arm()`, and by the Gate-1 probe between
its two arms. Worker additions beyond the spec, both named and overridable: `QUIESCE_MAX_WAIT_S=300`
(timeout returns 1 → caller hard-stops, never launches anyway), `QUIESCE_POLL_S=10`, and a **boot-id
breaker** — if `/var/tmp/m3c-logs/boot-id.txt` differs from the live boot id the gate returns 3, so a
re-armed chain cannot walk past a reboot.

**Wrapper diff = before → after md5s** (local md5 == the Linux RTX 3080 Ti 12 GB test host md5 for every file; CRLF strip caused no
drift):

| file | before (armed, still live) | after (staged, not armed) |
|---|---|---|
| `m3c_quiesce.sh` | — (new) | `e24bf31b6f4a116d2d95f6c4c927f4b0` |
| `m3c_chain.sh` → `m3c_chain_r1.sh` | `6ceeb7ef842f7a56122f4c2bf107f80d` | `e96ede49ab2b88fca75424c6f8417420` |
| `m3c_gate1.sh` | `9c0d3e4ccde281a5c26eb71ff395aab9` | `68dfa128d31b813cca1f675d81de3ced` |
| `m3c_parity2.py` | `17218586b36ba8dec39b46767ae7aa7a` | `58e76e3f16f7fffeac40055f016b4065` |
| `m3c_board1.sh` | `663776e7c259df743193707d9c36d56f` | `cca60a2d566998d3e1ce144e64cf2ab5` |
| `m3c_board2.sh` | `76051bea096e53dda23be2747c3a9f11` | `998d0f282f9b913ecf499b0a67e24694` |
| `m3c_board3.sh` | `015af58a713050a1b26812d5c20da6ea` | `ca5932e74599db3d22e81009288ac151` |

Named changes per file: chain → resume at Gate 2 with a `GATE1: [STANDS …]` record line, gate at
`pre-gate2 / pre-gate3 / pre-gate4 / pre-board3`, ramwatch auto-ensure, boot-id printed at start.
parity → `quiesce()` helper delegating to the gate script + a gate call before every leg exec, failure
breaks the leg loop (missing legs make the verdict FAIL, never a silent skip). boards → gate call
immediately after `ARM lock-taken`, before the engine exec; failure prints `ARM QUIESCE-FAIL` and exits
1. gate1 → the r2 ad-hoc `24 × 5 s until memory.used < 500` loop replaced by the shared gate at both
probe arms (carried safety patch; Gate 1 is not re-run under this ruling).

**Threshold alignment to the ruling letter** (coordination `msg_166c28b3ea79`): the gate's GPU condition
is `memory.used <= 512 MiB` **AND** `utilization.gpu <= 5 pct` — the earlier prepared draft's
`GPU_FREE_MIN_MIB=10240` is gone, and the utilization check is present. The host floor is
`MemAvailable >= 41943040 kB` = **40960 MiB = 40 GiB exact** (the earlier `40000` is gone). The per-leg
parity-driver patch is applied as ORDERED, not merely offered: `quiesce()` before every leg exec, with
the byte-clone lineage and md5 chain intact. Settle time: the gate ships the ruling letter's **5 s**
minimum; coordination said "your `QUIESCE_SETTLE_S=20` exceeds the 5 s minimum — keep it", so the chain
driver exports `QUIESCE_SETTLE_S=20` and the gate default stays 5. Proven:
`QUIESCE dryrun-settle20: clear procs=0 gpu_used=9MiB gpu_util=0pct host_avail_kb=61954044 after 0s;
settling 20s` → `RC=0`.
Chain-driver md5 progression, all disclosed: `4327f262315182ee5e3f702711245730` (prepared draft with my
proposed thresholds, superseded) → `777df65f8c16bb279116b2dda5db91cf` (spec-aligned, superseded by the
settle export) → **`e96ede49ab2b88fca75424c6f8417420`** (final, staged).

**Bank-then-arm respected.** All seven files are staged in `/var/tmp/m3c-logs/r1/` and the **live armed
harness is byte-unchanged** (re-checked after staging: `6ceeb7ef / 9c0d3e4c / 17218586 / 663776e7 /
76051bea / 015af58a`). Nothing was launched. Arming is a `mv` of the staged files into place, done only
after coordination banks these md5s on dev.

**Gate proven on the live idle box** (launches nothing): clear path
`QUIESCE dryrun-clear: clear procs=0 gpu_used=9MiB gpu_util=0pct host_avail_kb=61952676 after 0s;
settling 5s` → `OK`, `GATE-RC=0`; breaker path with a faked prior boot id
`BREAKER dryrun-breaker: boot-id changed prev=00000000-dead-beef-… now=aad5bb3d-71bb-45de-… - the box
rebooted mid-chain; 1-strike breaker, no GPU arm may proceed` → `BREAKER-RC=3`, boot id then restored to
`aad5bb3d-71bb-45de-ba0b-69bd61707492`. The per-leg Python call path is compile-verified under
`<bench-output-dir>/hydragen-live-venv/bin/python3` (`PYCOMPILE-OK-the Linux RTX 3080 Ti 12 GB test host`) and delegates to the proven gate script; the
call itself has not been exercised because that would boot an engine before the bank.

Merge note: the ruling restates the pre-authorized `--no-ff` merge. Nothing has been merged, pruned or
ff-synced by this worker; the merge will be executed only after all four gates PASS and after
coordination's go-ahead in the bank-then-arm sequence.

## 5g. R1 armed — Gate 2 PASS, Gate 3 one binding FAIL, chain hard-stopped

**Armed at `21:10:11Z`** after the bank (`81b6968f`, counter 309): the seven staged files were `mv`'d
into place and the armed md5s re-read on the Linux RTX 3080 Ti 12 GB test host equal the banked chain exactly (`e24bf31b / e96ede49 /
68dfa128 / 58e76e3f / cca60a2d / 998d0f28 / ca5932e7`). Run-2 artifacts rotated, not deleted
(`m3c-chain-status.txt.run2`, `parity-m3c.out.run2`). Same-binary md5s re-printed at launch
(`53e6280e / d2d499b0 / 97f8e669 / 8c3f4b5c`).

**R1 held.** Ten quiesce gates were crossed — `pre-gate2`, all eight parity legs, `pre-gate3`, and both
board-2 `arm()` gates — and the box survived every engine-boot boundary that killed the two earlier
runs. No power-off, no reboot: boot id unchanged (`aad5bb3d-71bb-45de-ba0b-69bd61707492`), post-run
state GPU 9 MiB / 0 % / 35.10 W, `bench.lock` free, zero `hydragen_v2_` processes, ramwatch still live
(pid 4071). The 1-strike breaker was never armed.

**Gate 2 = PASS** (`VERDICT: PASS`, 8/8 legs): byte-identity `ctl==cand0==cand1` on both pinned
families — `8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d` and `5994c3dc0af604fc` —
census `refused 0` on all 8 legs, admit `refused_bulk 0` on the 4 candidate legs (comparator legs SKIP:
that field does not exist at `8b2de81b`).

**Gate 3 — the P3 OOM class is gone, but one clause FAILs.** Both arms at `TIER_MIB=6394`, `--batch 8`,
COALESCE-prefill unset (census `coalesce_passes 0`, identical to the 348 r6 reference arms), admission
knobs unset:

| arm | 200 | 503 | 429 | 400 | 5xx-other | conn-err | OOM | starts | leaks | refused_bulk |
|---|---|---|---|---|---|---|---|---|---|---|
| `g349-p3-calib` C=8 | 6 | 42 (all `Retry-After: 1` + `code overloaded`) | 0 | 0 | 0 | 0 | **0** | 1 | 0 | 42 |
| `g349-p3-q429` C=12 `--max-queue 0` | 6 (fill 1.0) | 42 (all structured) | 24 (all `code admission_full`) | 0 | 0 | 0 | **0** | 1 | 0 | 42 |

Reference: the same flood on the pre-349 binary at r7 produced `0x200` with six engine deaths; at r6
(TIER_MIB=4300) it produced fill 1.0 with 13/5 admitted requests. The candidate's headroom banner is
present in both arms (`bulk: open headroom guard (§349 P3): HYDRAGEN_V2_BULK_MIN_FREE_MIB=512 MiB`),
`tier-released-opens 0`, `bulk-open-lines 48/49`.

**Binding FAIL — `gate3-calib fill-200`: fill_200 0.8333 (5/6).** One admitted request (round 3,
seed 1003, `prompt_tokens 19481`) returned HTTP 200 with `completion_tokens 503` of `max_tokens 512`.
Engine tele: `v2 tele wave: slot 0 conc_max 1 … prompt 19481 produced 505 finish cancel`. The line
immediately before it is the shipped capacity guard: `v2 vram guard (§336-A): shrank expert tier
(6314 MiB -> 6034 MiB, 3791/3650 live slots); card free 233 -> 513 MiB (floor 512 MiB)` — the card fell
to 233 MiB free and the tier shrink dropped 1,141 live slots while that decode was in flight. This is
**not** the §349 refusal path: all 42 §349 refusals are `produced 0 finish error`, this one is
`finish cancel`. Root cause is NOT established (tier-shrink slot eviction vs a server-side cancel); no
code was changed and nothing was re-armed.

Disclosures around that FAIL: `finish cancel` is pre-existing shipped behaviour at this posture (348
r5 coal 2, r6 calib 4, r6 q429 5 cancels), but in those arms every admitted request still filled
(`fill_200 1.0`). And the §349 `ERR OVERLOADED bulk headroom` text never reaches the engine log
(`grep -c OVERLOADED` = 0 in both arm logs) — the refusal is observable only in the HTTP body, the
`finish error` tele lines and the `refused_bulk` census field, so the board's own
`bulk-headroom-refusals 0` metric is misleading; the scorer reads the census field instead (PASS).

**Mechanism correlation (banked logs, zero GPU spend).** `g349-p3-calib` logged **4** `v2 vram guard
(§336-A)` tier-shrink lines — card free fell to 351 MiB once and 233 MiB three times (6316→6154 and
6314→6034 MiB, 3792/3714 and 3791/3650 live slots) — and has 2 `finish cancel` lines, one of them the
admitted request that produced 505. `g349-p3-q429` (`--max-queue 0`, `PREFIX_CACHE_TOKENS=0`) logged
**0** guard lines and filled 6/6; its only cancel is a `produced 3` slot. The identical benign cancel
(`hit 1256 look 1440 produced 3`) appears in both arms. The arm that never entered the 233 MiB-free band
filled every admitted request; the arm that entered it lost one decode 9 tokens short.

**Static site named (unconfirmed static analysis, reading only, no measurement).** The guard that fired is
`CompositionHook::ensure_vram_headroom()` at `engine/src/hydragen/bulk_prefill.cpp:711`, documented as
running "at admission and before every window". When free bytes fall under the floor it calls
`xc.shrink_segments(keep_segs, err)` (which waits for the device), then
`xc.invalidate_residency_at_or_above(live)` plus `res_[r] = kNotResident` for every `r >= live` and
`res_svc_.invalidate_at_or_above(live)` (lines 731-736). Because it runs before every window, it can fire
between the decode windows of an already-admitted request and retire the tier slots that request's
residency points into — the mechanism candidate for the 505-token `finish cancel`. What actually converts
that eviction into a `cancel` rather than an `error` was not established from reading, and no experiment
was run on it.

**Harness defect of mine, fixed and staged, not armed:** `m3c_clauses.py` looked for `parity-m3c.json`
in `O/` while `m3c_parity2.py` writes it under `O/logs/`, which produced two phantom `gate2 parity-json`
FAILs in the live clause table. `b857dae39fcc7c74db4b7d78b84c7090` → `6d22ec43a6a2537396a32cbafa3f9cd2`,
staged at `/var/tmp/m3c-logs/r1/m3c_clauses.py`; the live scorer is unchanged at `b857dae3…`. A
**zero-GPU rescore** of the banked Gate 2 + Gate 3 outputs with the fixed scorer
(`/var/tmp/m3c-logs/clauses-m3c-rescore1.txt`) gives **52 lines, 1 failing**, and the only failure is
`gate3-calib fill-200`.

**Bar question filed, not decided:** the Gate 3 letter binds "every request HTTP 200 (`fill_200 == 1.0`)
OR structured HTTP 503 … OR (q429) HTTP 429". The scorer reads `fill_200 == 1.0` as binding on the
admitted set, so 5/6 FAILs and the chain hard-stopped per protocol. If the intended reading is
per-request (each request is either a 200 or a structured 503/429), calib satisfies it and the
short-fill becomes a separate defect to rule on. Either way the mid-decode short-fill at the 12 GB
capacity edge is real and needs a ruling: fix inside 349 (protect admitted decodes from tier-shrink
eviction, or convert the truncation into a structured refusal) or bank it as a known limit.

Chain state: `DONE-M3C-CHAIN-FAIL gate3-board2 2026-12-12T21:28:28Z`. Nothing re-armed, no GPU spend
after the stop, nothing merged, pruned or ff-synced.

## 5h. The ruling landed: the short-fill was a `server.py` `ignore_eos` gap — fixed, tested, md5s banked

Coordination's GO ruling (`msg_b6d3d92f232d`, dev ledger entry 353 at `8870ce81c8e48c7119457ae7edc958b9609181f4`,
counter 311) corrected the mechanism against me: the short-fill is **not** the §336-A tier-shrink path my §5g
log-correlation pointed at (the guard fired at end-of-prefill and decode then ran clean; the boot log line reads
`done: 503 tokens (stop, cancel=False)`). The verified root cause is in `engine/serve/server.py`: `60c97a99`
forwards an OpenAI-body `ignore_eos=1` to the C++ engine, but server.py's own token loop still broke on the stop
token at `:6603`, set `finish = "stop"`, and `gen.close()` produced the engine's `produced 505 finish cancel` tele.
My §5g static-site paragraph stays as a disclosure of what I read, explicitly marked unconfirmed and superseded.

**The ordered fix (server.py only, zero C++ edits), landed at `62b520c9`:**
- one helper `ignore_eos_on(sampling)` at `:1045` carrying the exact truthiness of the §348 forward in
  `sampling_keys` (present and truthy only: `True`/`1`/`7` yes; `None`/`False`/`0`/strings/containers no);
- read once per request in `StrataEngine.generate_batched` (`:2335`) and in `Service._run` (`:6395`, after the
  sampler merge, like the reasoning budget);
- three gated checks: the `stop_ids` break (was `:6603`) now `if not ignore_eos and t in self.stop_ids:`, the
  EOS return in `generate_batched` (was `:2426`) now `... or (not ignore_eos and out and out[-1] in EOS_IDS)`,
  and the solo-requeue guard (was `:2624`) now `... and (ignore_eos or not (out and out[-1] in EOS_IDS))`.
- **Absent or false/0 `ignore_eos` keeps the shipped path byte-for-byte**: each condition keeps its original
  shape, the new branch is additive, and the helper returns False for a missing key or a `None` sampling object
  (rule #4402: unset predicate inert).
- **Disclosed scope limit:** `EOS_IDS` also appears at `:2672` (`phase == "slot"` requeue bookkeeping). The ruling
  names three sites; `:2672` is untouched, minimal-diff, zero bar moves.

**Test extension (ordered, both directions)** — `/var/tmp/opt349/test_batch_auto_349.py`, md5
`7e93cc06ecc287ea96ac6216aa49c48e` → **`b3d7e716509dfab311bcb65b4cca39c7`** (local == the Linux RTX 3080 Ti 12 GB test host after CRLF strip), 9 → 14
units, new class `IgnoreEosStopToken` driving the real `Service` + `serve()` over HTTP against a mock engine that
keeps decoding past the end-of-turn id (the shape of the calib arm: engine 505, wrapper 503):
- `ignore_eos=True` and `ignore_eos=1`: runs past a mid-stream stop token to `max_tokens` (20/20, `finish=length`,
  fill 1.0);
- absent, `False`, `0`: still terminates on the stop token (`finish=stop`, 11 of 20, the stop id kept in the reply
  exactly as shipped);
- helper truthiness table against the §348 forward.
Local run `Ran 14 tests ... OK`; the Linux RTX 3080 Ti 12 GB test host run with `<bench-output-dir>/hydragen-live-venv/bin/python3` → `AUTO503TEST-RC=0`,
`Ran 14 tests in 2.173s`, `OK` (`/var/tmp/m3c-logs/testauto349-r2.log`). Zero GPU.

**md5 chain and tree state (the Linux RTX 3080 Ti 12 GB test host, re-read after the change):**
- `engine/serve/server.py` `e520d44bb86087d0d8f1648f67e4fc23` → **`c68d2c5c553e97bd5fb53c5dad88606e`** (20 insertions,
  3 deletions); both `/var/tmp/hydragen-m3c/engine/serve/server.py` and the rig clone
  `/var/tmp/m3c-serve/serve/server.py` now read `c68d2c5c…`, `py_compile` PASS on both.
- The candidate tree's HEAD stays `9641c462` (the built C++ tip); `engine/serve/server.py` is checked out at the
  pushed tip `62b520c9` — a disclosed file-vs-HEAD state, no C++ source moved.
- **All four scored binaries re-proved byte-unchanged**: cand serve `53e6280e03c011b65c5f9a08b4fcd4b2`, cand
  core_test `d2d499b06d5f9a2dd436d3b656111d2c`, ctl serve `97f8e66980b29d2ce0a01042702bc49e`, ctl core_test
  `8c3f4b5c666070b8d499429d60373af5`. Per the ruling, Gate 1 C++ and Gate 2 STAND without re-run.

**Harness arming ordered by the same ruling (done, md5s re-read on the Linux RTX 3080 Ti 12 GB test host):**
- ratified scorer fix armed: `m3c_clauses.py` `b857dae39fcc7c74db4b7d78b84c7090` → `6d22ec43a6a2537396a32cbafa3f9cd2`
  (the `logs/parity-m3c.json` path fix), then a **slug-only** edit for the fresh arms →
  **`be5ed23956a1342b49e773d890444e6a`** (one line, `:94`; clauses, thresholds and bars untouched).
- `m3c_board2.sh` **slug-only** edit `998d0f282f9b913ecf499b0a67e24694` → **`fefa0f938d6822059dd5298507d51021`**
  (5 lines: 9, 10, 158, 159, 161). Posture arguments are byte-unchanged: `$BATCH8`, `TIER_MIB=6394`,
  `$FLOODK`/`$FLOODK12`, `SERVER_EXTRA="--max-queue 0"`, `PREFIX_CACHE_TOKENS=0` on the q429 arm.
- Fresh slugs now armed in the harness: **`g349r2-p3-calib`**, **`g349r2-p3-q429`** (`g349-p3-calib` and
  `g349-p3-q429` are spent and never reused).
- The rest of the armed R1 set is unchanged: `m3c_quiesce.sh e24bf31b…`, `m3c_chain_r1.sh e96ede49…`,
  `m3c_gate1.sh 68dfa128…`, `m3c_parity2.py 58e76e3f…`, `m3c_board1.sh cca60a2d…`, `m3c_board3.sh ca5932e7…`.
  `bash -n` on the three shell drivers and `py_compile` on the scorer: `SYNTAX-OK`.

State at this commit: the Linux RTX 3080 Ti 12 GB test host idle on boot 0 (`aad5bb3d-71bb-45de-ba0b-69bd61707492`), lock free, zero engines,
ramwatch pid 4071 live, boot-id breaker still armed. Nothing re-armed or launched: the Gate 3 re-run waits for
coordination's bank of these md5s (bank-then-arm).

## 5i. Gate 3 re-run under R1 with the fix (`g349r2-p3-*`): the 503-of-512 class is closed, one shipped repeat-guard cut remains — hard-stopped, Gate 4 not armed

RESUME GO banked at dev `9c6d0823`, ledger 354 / counter 312 (`msg_4fff21119afa`, hash corrected in
`msg_b1b93a6bf374`): board2 only under R1 with the fresh slugs, proceed to Gate 4 on PASS, hard-stop and board
on any binding FAIL. Armed at **22:15:37Z** on the same
md5 set coordination verified by hand (board2 `fefa0f93…`, scorer `be5ed239…`, quiesce `e24bf31b…`, chain
`e96ede49…`, server.py `c68d2c5c…` in both trees, binaries `53e6280e`/`d2d499b0`/`97f8e669`/`8c3f4b5c`).
Run-1 board2 artifacts were rotated to `.run1`, not deleted. `QUIESCE_SETTLE_S=20` exported at launch so the
boundaries match the run already verified. Both `arm()` gates crossed (`clear procs=0 gpu_used=9MiB
gpu_util=0pct host_avail_kb=61976508 / 61962744 after 0s; settling 20s` → `OK`), boot id unchanged, breaker
never tripped, zero power-offs. Sentinel `DONE-M3C-BOARD2-FAIL` at 22:22:55Z.

**The `ignore_eos` fix is proven against the exact defect it targeted.** Run 1 (pre-fix) calib: five replies
at 512 and one at **503** with engine tele `produced 505 finish cancel` and boot `done: 503 tokens (stop,
cancel=False)`. Run 2 (post-fix) calib: five replies at **exactly 512** (`finish length`), and the 503-of-512
shape is gone from both arms. q429 is now `fill_200 1.0` with 6/6 at 512.

**The remaining Gate 3 FAIL is a different, shipped mechanism.** Calib's sixth admitted request (prompt 19474)
came back HTTP 200 with **346** of 512 tokens. The boot log names the cause verbatim:

    [strata] the reply repeated one token ('<|im_start|>') 64 times in a row: ended as "length"
             (repeat_stop_tokens in strata-<model>.json; 0 turns this off. If a new request with a short
             prompt does the same, restart the server and report it (#606))
    [strata] done: 346 tokens in 15 s (54.5 tok/s) (length, cancel=False), expert cache 89.5% hit

with engine tele `v2 tele wave: slot 0 conc_max 1 hit 149537 look 167040 rate 89.52% prompt 19474 produced 348
finish cancel t_end 1797113849945` — the wrapper's shipped #606 repeat guard (`server.py:6632`,
`self.repeat_stop_tokens`, default 64) ended a degenerate repetition in a random 20K-word payload, the engine
kept decoding to 348, and the wrapper's close propagated as the cancel tele. This is the wrapper stopping on
purpose, not a capacity edge and not the §349 refusal path (all 42 refusals are `finish error`, `produced 0`).

Counts (both arms, from `clauses-m3c-board2.txt` and the flood JSONs):

| arm | 200 | 503 | 429 | 400 | 5xx-other | conn-err | OOM | starts | leaks | refused_bulk | fill_200 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `g349r2-p3-calib` C=8 | 6 (five at 512, one at 346) | 42 structured | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 42 | **0.8333** |
| `g349r2-p3-q429` C=12 `--max-queue 0` | 6 (all 512) | 42 structured | 24 `admission_full` | 0 | 0 | 0 | 0 | 1 | 0 | 42 | 1.0 |

29 Gate 3 clause lines, **1 failing** (`gate3-calib fill-200`); every capacity/structure clause PASSes on both
arms: 0 `iq_embed_rows` OOM, starts 1, 0 IMA/NaN/leaks/boot-errors, status shape exact, all 42 503s carry
`Retry-After: 1` + `code overloaded`, all 24 429s carry `code admission_full`, census `refused_bulk 42` with
`refused_sla 0 refused_vram 0`, headroom banner present, `tier-released-opens 0`, `bulk-open-lines 48/49`.

**Rarity, so the ruling can weigh it:** the guard fired **1 of 6** admitted requests on calib and **0 of 6** on
q429; **0** in the run-1 arms (`g349-p3-*`) and **0** in the 348 r6 reference arms (`g348r6-ovl-calib`,
`g348r6-ovl-q429`) — the payload draws differ per arm (min prompt 19474 vs 19446), so this is payload-conditional
degeneration, not a posture or capacity property. The §336-A guard lines are unchanged from run 1 (4 lines,
card free 351/233 → 513) and the decode ran clean after them, consistent with the ruling's clearance of that path.

**Filed for the ruling, not decided by me** — `fill_200 == 1.0` is binding on the admitted set, and the only
thing between Gate 3 and PASS is a shipped repeat-guard cut on random flood payload. Three ways to close it,
all above my pay grade: (a) bank as a known limit and accept 0.8333 with the #606 line as the named cause;
(b) scorer clause: allow fill < 1.0 only when a #606 guard line names the request, capacity clauses unmoved;
(c) set `repeat_stop_tokens: 0` in the flood-arm rig config — a posture change on the bench that I will not
apply unilaterally, and it removes the shipped guard's coverage from the very arm that measures the flood.

**Harness observation (disclosed, not fixed):** `m3c_flood.py` rows carry `finish: None` — the flood does not
record `finish_reason` from the non-streaming response body, so classifying a short fill needs the wrapper's
boot log. A one-field addition (`finish_reason` into the row) would make future fill clause failures
self-explanatory; it changes no clause and no bar, so it waits for a ruling.

State: **hard-stopped, Gate 4 not armed.** the Linux RTX 3080 Ti 12 GB test host idle on boot 0 (`aad5bb3d…` unchanged), lock free, zero
engines, GPU 9 MiB / 0 % / 35.26 W, ramwatch pid 4071 live, breaker not tripped. Nothing merged, pruned or
ff-synced.

## 5j. S3 named-change clone scorer, the `finish_reason` field, and the zero-GPU rescore that closed Gate 3

The S3 ruling landed at dev `fe3260b7` (ledger 355, counter 313): option (b) approved, option (c)
`repeat_stop_tokens: 0` rejected — the shipped #606 guard stays active in measuring arms.

Two harness changes, both armed before Gate 4 as ordered:

1. `m3c_flood.py` one-field edit (`e449fdb47cd5782b7a4a631a9da78011 → 6edc8fa63be5967aa5a923cb09f5874e`,
   local md5 == the Linux RTX 3080 Ti 12 GB test host md5 after CRLF strip): inside the HTTP-200 branch,
   `rec["finish_reason"] = (out.get("choices") or [{}])[0].get("finish_reason")`, with an
   `except` that sets `finish_reason_unparsed` instead of raising. Diagnostic only — no clause and no
   bar reads the field, and the summary block is untouched. The field cannot itself carry the
   carve-out, because the #606 guard ends the reply as `length`.
2. `m3c_clauses_s3.py`, a clone built from the armed `m3c_clauses.py` `be5ed23956a1342b49e773d890444e6a`
   by a printed cloner (`clone349_s3.py`) that asserts the source md5 before writing. The banked
   original is untouched (S1/S2 precedent). v1 `4cc766a593b695f395c769600d09812d` (251 → 321 lines)
   was what coordination banked at ledger 356 / counter 314. v2
   `e0ca37424b349f2bcc2b2ab34f3f8a09` (251 → 338 lines) adds the engine-tele cross-check that
   coordination adopted in `msg_bf3b791c5d05` and is the file that is armed. Both diffs are exactly
   four hunks — header lineage, helper block, the gate3 fill emit, the gate4b fill emit — and the only
   lines removed from the armed original are the two strict `fill_200` emits, so "every other clause
   byte-identical" is checkable, not asserted.

The keying, written into the clone header as coordination asked: a short HTTP 200 with
`completion_tokens = N < max_tokens` and `prompt_tokens = P` is excused only when all four hold —
the arm's `.log.boot` carries a #606 guard line; that guard line's `done: N tokens … (length,
cancel=False)` line is within the next 3 boot lines with `N < max_tokens`; the multiset of paired N
equals the multiset of short `completion_tokens` exactly (1-to-1, no unused guard line, no unexcused
short row); and the engine log carries `prompt P produced N+2 finish cancel` for that same request.
Adjacency is mandatory because each boot log holds 49 `done:` lines, including pre-flood
`done: 1 tokens … (length)` and many `done: 0 tokens … (error)` lines.

Zero-GPU rescore of the banked `g349r2-p3-calib` / `g349r2-p3-q429` outputs:
`/var/tmp/m3c-logs/clauses-m3c-board2-s3.txt`, v1 md5 `604728d035aa2c49a749c4ef786dfb03`, v2 md5
`360dfa16922aec026364fec55c5de168` — 54 lines, 52 clause lines, **0 failing**, RC=0. calib
`fill-200` now PASSes through the carve-out (short 200s `[346]`, guard lines 1, paired `[346]`,
unpaired 0, tele `[True]`); q429 PASSes with 6 of 6 exact and 0 guard lines. **Gate 3 is closed.**

Board scorer paths were swapped to the clone so the Gate 4 flood clause is scored with the S3 text:
`m3c_board1.sh 4814ddc1b812033713b4231adc34da48` (line 210, from `cca60a2d…`) and
`m3c_board3.sh 2dcb3650f55bb49800c83906bae925d0` (line 157, from `ca5932e7…`), one line each plus a
named-change comment. The Gate 4 driver is a new file, `m3c_gate4_r1.sh`
`b6c0879ca7529531adc056a42d56cea5`, the chain driver's Gate 4 block verbatim with two named
differences: Gates 1–3 are not re-spent, and the final clause run uses the S3 clone.

## 5k. Gate 4 under R1 — armed, 4C scored, 4A wedged at C=8, hard-stopped; 4B never armed

Armed `22:59:09Z` on boot `aad5bb3d-71bb-45de-ba0b-69bd61707492` (unchanged), lock free, zero
engines, ramwatch pid 4071, four scored binaries byte-identical to the banked set
(`53e6280e… / d2d499b0… / 97f8e669… / 8c3f4b5c…`), both `server.py` `c68d2c5c…`. Quiesce gates
`pre-gate4`, `arm-m3c-r1coal`, `arm-m3c-r1autoscale` all cleared (`gpu_used=9MiB gpu_util=0pct
host_avail_kb≈61.97e6 after 0s; settling 20s → OK`). No power-off, no breaker trip.

**4C `g349-coal` (waves 1,4; `--batch 8` shipped default) `22:59:52Z → 23:04:52Z`, 300 s.**
PASS: PRIME `prefill_tps 2020.0` (bar ≥ 2000), `coalesce_passes 3`, `live_slots_min 3290` over 33
tier lines (bar ≥ 3200), `CANARY 5/5 cross_leaks=0`, wave fills `[1.0, 1.0]`, residency verify
`MISMATCH 0` (247 read-backs), census `refused 0`, admit `refused_sla 0 refused_vram 0 refused_bulk 0`,
`spin_wait_nodes 0`, `split_violations 0`, `plan_rejects 0`, leaks 0, OOM 0, `engine started: 1`,
`tier-released-opens 0`, `bulk-open-lines 10`.
**FAIL: `C4-wall` 117.2 s against the ≤ 116.0 bar, and `C4-fleet` 69.9 against the ≥ 70.5 bar.**
The 348 reference arm read `wall=114.4s fleet=71.6 dec=76.1`; this arm reads `wall=117.2s
fleet=69.9 dec=74.1` — 2.8 s slower and 1.7 tok/s lower, with `dec` still above its bar. Whether that
is run-to-run variance or a real non-regression miss is a ruling question, not mine to wave through.

**4A `g349-auto-scale` (`PARALLEL_ARM=16 BATCH_ARG=auto`, waves 1,2,4,6,8) `23:05:13Z → 23:41:44Z`.**
The `--batch auto` engagement is proven exactly as designed: boot banner
`v2 serve batch=auto -> slots=16 auto_admit_min_tier_mib=4735 (boot_tier=6314 MiB)`, geometry
`batch_slots=16 expert_slots=3792 expert_cache_mib=6314 tier_mib=6394`, auto-floor 4735 ≥ 4352.
C1 `fill=1.00 errs=0`, C2 `fill=1.00 errs=0`, C4 `fill=1.00 errs=0` (`wall=118.2s fleet=69.3
dec=77.7`). C6 `fill=0.90 errs=0` (`wall=100.3s comp=4609 fleet=46.0 dec=53.1`) → **FAIL**. C8 has
**no WAVE line** → **FAIL**, for the reason below.
Engine-side census for the arm: `windows 8899 rows 24928 requests 54 refused 44 leaks 0`, admit
`refused_sla 0 refused_vram 28 dec_ewma_ms 26.36 refused_bulk 4`, residency verify 531 read-backs
`MISMATCH 0`, OOM 0, `engine started: 1`, `tier-released-opens 0`, `bulk-open-lines 29`. The §349
headroom banner is present. Note that the census `refused 44` (the shipped pool counter) and the
admit counters `refused_vram 28 + refused_bulk 4` are not reconciled by me — I report both, I do not
claim the mapping.

**The C=8 wedge (the headline finding).** From `23:14:14Z` the engine wrote nothing to its log for
26 min 47 s while the bench kept two requests in flight. The boot log's own progress timers read
`reading the prompt: 18,492 tokens, 1653 s so far` and `reading the prompt: 20,825 tokens, 1640 s so
far`, each paired with `answering: 1 of max 512 tokens, 0.0 tok/s`. During that window the GPU held
`11393 MiB` used at **0 % utilization, 34.24 W, SM clock 210 MHz** — idle clock, no work. The arm
logged **44** `v2 vram guard (§336-A)` shrink lines (tier path stepping down through 4888 → 4596 →
4572 MiB, i.e. **below the auto-calibrated admission floor 4735**) interleaved with `v2 vram
grow-back (§336-B2)` lines growing 4572 → 6314 MiB and refilling 933 blobs; the C=8 wave teles top
out at `conc_max 7`, so the wave never reached 8 concurrent streams. Host side: engine RSS
45,192,948 kB, `MemAvailable 15,958,108 kB` — not an OOM condition, and `iq_embed_rows: out of
memory` count is 0. Snapshot: `/var/tmp/m3c-logs/wedge-g349-auto-scale.txt`
`436ffc0aa89cb9f95c1ca3a2b31684b2` (78 lines).

**Worker action, disclosed.** The runner has no bench timeout and board1's wait loop allows 240 × 30 s,
so the arm could have sat for two hours. At `23:40:59Z` I sent `SIGTERM` to the bench process
(pid 18836) only. The runner's teardown then stopped the engine, which printed its census at
`23:41:01Z`; board1 completed its own table and scorer pass at `23:41:44Z` and wrote its own
`DONE-M3C-BOARD1-FAIL`; the driver wrote `DONE-M3C-GATE4-FAIL gate4-board1 2026-12-12T23:41:44Z` and
stopped. Box state after: GPU `9 MiB, 0 %, 34.50 W`, `MemAvailable 61,982,848 kB`, lock absent, zero
runners. My `kill 17382` (board1) returned `No such process` — board1 had already exited.
**Ordering defect of mine, disclosed:** at `23:42:14Z` I appended a `HARD-STOP-WORKER` marker plus a
second `DONE-M3C-BOARD1-FAIL` token to `status-m3c-board1.txt`, not knowing board1 had emitted its own
30 s earlier. The driver had already read board1's own token, so nothing was scored on my line, but
the file now ends with a duplicate FAIL token and a worker marker.

**Clause file:** `/var/tmp/m3c-logs/clauses-m3c-board1.txt` `f533740cc766ccd4f50c55b1eae49e7e`,
86 clause lines, **4 failing**: `gate4a wave-C6`, `gate4a wave-C8`, `gate4c C4-wall`,
`gate4c C4-fleet`. Driver status `m3c-gate4-status.txt` `596933cd85032884108ea8ad40fc08fb`;
board1 status `status-m3c-board1.txt` `638a0909fbefd898a5248100e4a99a66`; arm outputs
`g349-coal-agfix.out 9684511b78e23d6362467f0ed8a4a538`,
`g349-auto-scale-agfix.out b20a0048b3ee0cf185538ece003c0549`; engine logs
`strata-g349-coal-fix.log deb95115478fd46495d5d32473865665`,
`strata-g349-auto-scale-fix.log a8ddb8645d9619516f3a52f243aa485e`.

**4B `g349-auto-flood` was never armed** — the driver stopped at board1, so that slug is unspent and
the S3 carve-out is still untested under the 16-slot `--batch auto` posture.

On the C6 FAIL, both readings are on the table and neither is mine to pick: the clause as written
needs `fill == 1.00` with `errs == 0`, and the pre-disclosed log-absence technicality (the clause's
`engine-structured-refusals 0` comes from grepping `OVERLOADED bulk headroom` in the engine log,
which never carries that text) means the census-based reading would instead see 4 `refused_bulk` +
28 `refused_vram`. The bench's streaming path receives an admit refusal as an in-stream error, which
is why `errs` stays 0 while `fill` drops to 0.90.

## 5l. The s3b census clone — built, staged, NOT armed; and what it does not fix

Coordination ratified a separate named change (ledger 358, dev `5fc-next`): the gate4a wave-C6/C8
structured-refusal count should come from the engine's `v2 serve admit:` census instead of grepping
`ERR OVERLOADED` in the engine log. Built as ordered from the ratified S3 clone, staged, not swapped:

* cloner `clone349_s3b.py` `9e910c3329e0ccfbb679e897688c0306` — asserts the source md5
  `e0ca37424b349f2bcc2b2ab34f3f8a09` before writing, prints before/after md5s and line counts;
* output `m3c_clauses_s3b.py` **`d4606fa77fe3e2bd0e0f03e08e7748c1`**, 337 → 350 lines, **one edit
  region** at source lines 234–238: the code grep `grepc(L, "ERR OVERLOADED")` goes 1 → 0 and the
  count becomes `refused_vram + refused_bulk` read from the census. `diff` prints two hunk headers
  only because the `ok =` line and the `emit(` line are byte-identical in both files. The excuse
  predicate, the status-shape and 503/429 mapping clauses, and `common_integrity` (0 OOM / restarts /
  400 / leaks) are untouched; S3 scope unchanged. `py_compile` OK on the Linux RTX 3080 Ti 12 GB test host.
* both files sit in `/var/tmp/m3c-logs/r1/`. Board scorer paths were **not** swapped:
  `m3c_board1.sh:210` and `m3c_board3.sh:157` still call `m3c_clauses_s3.py`.

**Read-only zero-GPU rescore of the banked Gate 4 outputs under s3b:**
`/var/tmp/m3c-logs/clauses-m3c-gate4-s3b-rescore.txt` `8596be873c07720ec9702d5a9219bc5b`, 86 clause
lines, **still 4 failing**. The C6 line now reads `census-structured-refusals 32 (refused_vram 28 +
refused_bulk 4, read from the v2 serve admit: census per s3b)` and **still FAILs**, because the excuse
branch requires bench `errs > 0` and the bench reported `errs 0` for that wave: the rig bench's
streaming path receives an admit refusal as a short completion, not as an error, so its `errs` counter
never sees the 32 refusals the census counts. s3b fixes the evidence source, not the counter that
gates the excuse. Making C6 pass on a census-vs-fill-shortfall comparison would be a change to the
excuse predicate — a bar change — and was not written. s3b also cannot reach wave-C8 at all: there is
no WAVE line to score there, that clause is the wedge.

Two facts pinned for the wedge ruling. First, the guard census in the arm log
(`strata-g349-auto-scale-fix.log`): **44** `v2 vram guard (§336-A)` lines, which equal **44**
`shrank expert tier` lines, interleaved with **16** `v2 vram grow-back (§336-B2)` lines; tier steps
start at 6316/6314 MiB and reach 4572 MiB, below the auto-calibrated admission floor 4735; the boot
log carries **0** guard lines. Second, the fix location: `CompositionHook::ensure_vram_headroom` is
**defined** at `engine/src/hydragen/bulk_prefill.cpp:711` and declared at
`engine/include/hydragen/composition.hpp:184`; `hydragen_v2_serve.cpp` only *calls* it, at `:1606`,
`:2165` and `:3821`, and `hydragen_v2_serve.cpp:665` is the comment above the `vram_guard()`
env-switch reader (`HYDRAGEN_V2_VRAM_GUARD`). Both `.cpp` files are inside the authorized 349 set, so
a floor-clamp candidate has a home either way, but the shrink arithmetic is in `bulk_prefill.cpp`.

State at the freeze: no slugs burned beyond `g349-coal` and `g349-auto-scale`, `g349-auto-flood`
unspent, no posture change, no scorer swap, nothing merged, pruned or ff-synced. Box idle on boot
`aad5bb3d-71bb-45de-ba0b-69bd61707492`, GPU `9 MiB / 0 %`, `bench.lock` absent, zero runners, ramwatch
pid 4071 live.

## 5m. Ruling 360: the wedge is a BCO stdout-protocol desync — fix implemented, both trees rebuilt, re-gate set staged (stage only, no GPU arms)

Coordination `msg_e3376b8913d6` names this work packet 5m; it continues the s3b finding in 5l above.

Coordination ruling 360 (`msg_0f36bd31055b`, ledger 360, counter 318) supersedes the §336-A
shrink/grow reading above: the C=8 wedge is a **stdout protocol desync**. `hydragen_v2_serve.cpp:1568-1594`
printed `ERR OVERLOADED` for *any* request line, including one with `rq.co == true`. A BCO line is
fire-and-forget and expects **zero** stdout reply (`engine/serve/server.py:2526-2528`). The unsolicited
`ERR` shifted the follower's `_control()` reader by one message, `slot_A` was released client-side while
the engine was still decoding it, two requests collided (`boot:1124 done: 1023 tokens` on a max-512
request) and six threads deadlocked. Ruling item 4: `ensure_vram_headroom` (§336-A) is innocent and was
**not touched** — `bulk_prefill.cpp` is byte-unchanged in this commit.

**The invariant, as implemented** (`e3fa4e6d`, `hydragen_v2_serve.cpp` + `hydragen_v2_core_test.cpp` only):

* two pure predicates directly above `handle_line`: `v2_line_may_reply(bool co)` → `!co`, and
  `v2_wave_may_announce(int n_pend, int n_co_hold)` → `n_pend > 0 && n_pend > n_co_hold`. They are pure so
  the unit guard can grade the whole decision table without an engine;
* seven `handle_line` stdout emissions gated on `v2_line_may_reply(rq.co)` — `BADM slot-out-of-range`
  (was `:1526`), `BADM slot-busy` (`:1552`), `ERR OVERLOADED interactive sla` (`:1573`), `ERR OVERLOADED
  vram floor` (`:1589`), `ERR prompt … exceeds the context` (`:1631`), `ERR bind:` (`:1638`) and the
  `ERR tables:` in the `ck_adopt` path (`:1650`). Each still returns `true` with the slot released; the
  refusal counters move **only** when a reply is allowed, so a BCO line can never inflate
  `refused/refused_sla/refused_vram`. The follower `BGEN` line evaluates the same gate normally and owns
  the single matched reply;
* `ERR OVERLOADED no free slot` (`:1559`) is deliberately **not** gated: it lives in the non-batch `else`
  branch, where `rq.co` cannot be true;
* `co_chunk` gained a `bool announce` parameter; its four emissions (boundary drift, pool refused a KV
  page, `ERR tables:`, `ERR bulk_prefill_multi:`) fall back to **stderr** prefixed
  `v2 coalesce (unsolicited reply suppressed, ruling 360)` when no reader is waiting, so a real
  memory-safety fault stays visible without entering the paired stdout channel. `run_coalesce_wave`
  computes `n_co_hold` over `pend` and `announce` right after the `total_need <= 0` early return; both
  call sites (`:2290`, `:2332`) pass it.

**Unit guard**: `test_m3_batch_auto_guard` gained section **(7)** with 7 CHECKs (BCO never replies; BGEN
keeps its reply; empty wave silent; one-BCO-hold wave silent; all-BCO-hold wave silent; one non-hold
restores the reply; plain wave unchanged). The two predicates are **duplicated** as file-local statics in
the test TU: `hydragen_v2_serve.cpp` is its own executable (`engine/cmake/hydragen_v2.cmake:68`) while the
test links `hydragen_v2_core`, and moving them into `bulk_prefill.cpp` would be outside the authorized
file set for this ruling. **Named follow-up**: hoist both predicates into `hydragen_v2_core` and delete
the copies, so the guard grades the shipped code rather than a mirror.

**Re-gate law satisfied — the scored binaries changed.** `m3c_build1.sh` byte-unchanged
(`f828fa5305cbc7ce65fdee944788330a`), cand tip `e3fa4e6d`, ctl tip `8b2de81b`:

```
BUILD-RC: BUILD-OK cand 2026-12-13T00:13:09+00:00 / BUILD-OK ctl 00:13:11 / ALL-OK 00:13:12
grep -c 'error:' build-g349-build1.log = 0
cand serve     53e6280e03c011b65c5f9a08b4fcd4b2 -> d2cc5fb4aced9a18b5feea7c14eb5b2b
cand core_test d2d499b06d5f9a2dd436d3b656111d2c -> 753519f256ddc3c8ad6e0f7000ba1600
ctl  serve     97f8e66980b29d2ce0a01042702bc49e  (unchanged, ctl tree at 8b2de81b)
ctl  core_test 8c3f4b5c666070b8d499429d60373af5 (unchanged)
```

Engagement proof on the rebuilt candidate: `strings -a` finds the new literal
`unsolicited reply suppressed, ruling 360` **4×** in `hydragen_v2_serve`, `OVERLOADED bulk headroom`
still **5×**, and `BCO stdout invariant` **1×** in `hydragen_v2_core_test`. Zero-GPU proofs after the
rebuild: `[m3_batch_auto_guard] ok` and full `hydragen_v2_core_test --unit` `FULL-UNIT-RC=0` (31 lines,
0 FAIL); `py_compile` of the tree `server.py` OK and still `c68d2c5c553e97bd5fb53c5dad88606e` in both the
tree and `/var/tmp/m3c-serve/serve/`; `/var/tmp/opt349/test_batch_auto_349.py` (`b3d7e716…` unchanged)
`AUTO503TEST-RC=0`, `Ran 14 tests in 2.178s OK`.

**Per-arm bench timeout (ruling 2-3, staged)**: `m3c_run.sh` `84b1debfdc299b465a908cc979625a5a` →
**`531fd35396cd553434bf09ecb58dfd5b`**, three hunks. `BENCH_TIMEOUT_S` (default 1200) wraps both bench
legs and `PAYLOAD_TIMEOUT_S` (default 3600) wraps the payload script, each `timeout -k 60`; an rc of 124
writes a named `BENCH-TIMEOUT` / `PAYLOAD-TIMEOUT` status line and isolates the arm
(`FAILED=1; ARMFAIL=1`) so a killed leg can never be mistaken for a scored wave. Budgets are set per arm
by the boards: 900 s for the coal arm (waves 1,4 — healthy wall 300 s in the live run) and the two flood
arms, 1800 s for the 5-wave scale arm (waves 1,2,4,6 completed 530 s after boot before the wedge), 3600 s
for the flood payload. The wedged arm held the box for 26 min 47 s with no watchdog anywhere: the bench's
own `urlopen(req, timeout=900)` cannot fire when the engine never answers.

**Slug-only scorer variant for the re-gate slugs**: cloner `clone349_s3b_r3.py`
`b4bd421d87badccd4b68df99956299de` asserts the s3b source md5 before writing and asserts slug-onlyness
(line count unmoved, old tokens gone, the verbatim S3 clause comment untouched, `g349-auto-flood` kept) →
`m3c_clauses_s3b_r3.py` **`af46ca950226f119a5cae72ec3ddba1c`**, 350 lines, exactly **3 changed lines**
(182 gate3 pair → `g349r3-p3-calib`/`g349r3-p3-q429`, 212 gate4a → `g349r2-auto-scale`, 273 gate4c →
`g349r2-coal`). No clause, bar, helper or threshold moves.

**Staged re-gate set** — all in `/var/tmp/m3c-logs/r1/`, the Linux RTX 3080 Ti 12 GB test host md5s identical to local after the CRLF
strip, `bash -n` / `py_compile` clean; **nothing swapped into the live paths**, which still read
`m3c_run.sh 84b1debf…`, `m3c_board1.sh 4814ddc1…`, `m3c_board2.sh fefa0f93…`, `m3c_board3.sh 2dcb3650…`
and call `m3c_clauses_s3.py`:

```
m3c_run.sh            531fd35396cd553434bf09ecb58dfd5b   (timeout wrapper)
m3c_board1.sh         80c7b177e47b9bd5a98564b65b65047d   (slugs g349r2-coal / g349r2-auto-scale,
                                                          BENCH_TIMEOUT_S 900 / 1800, scorer s3b_r3)
m3c_board2.sh         4909e856cda6b6d8b616d65afc65d549   (slugs g349r3-p3-*, BENCH_TIMEOUT_S 900,
                                                          scorer s3b_r3)
m3c_board3.sh         58736ad48a14f1e1fcac68f8ef00dbdc   (slug g349-auto-flood kept,
                                                          PAYLOAD_TIMEOUT_S 3600, scorer s3b_r3)
m3c_clauses_s3b.py    d4606fa77fe3e2bd0e0f03e08e7748c1   (census hunk, r2 slugs)
m3c_clauses_s3b_r3.py af46ca950226f119a5cae72ec3ddba1c   (slug-only r3 variant)
clone349_s3b.py       9e910c3329e0ccfbb679e897688c0306
clone349_s3b_r3.py    b4bd421d87badccd4b68df99956299de
```

**Not claimed**: the fix is compiled and unit-graded, never run on a GPU. Whether the BCO invariant alone
clears the C=8 wedge, and whether `gate4a wave-C6` then passes on its `errs == 0 and fill == 1.0` branch,
are measurements the re-gate has to produce — the s3b census hunk alone does not flip C6 (§5l above).
Architect sequence-first ruling (`msg_e3376b8913d6`, banked ledger 362): **no predicate bar change, s3b
stays exactly as ratified**. Only if `g349r2-auto-scale` on the fixed binary *still* shows fill < 1.0 with
`errs == 0` and census refusals > 0 do we hard-stop and board the raw bench wave output for a read-only
rescore ruling; any predicate text change then needs an explicit GO naming it.

## 5n. ARM GO: the full R1 re-gate on the rebuilt binaries — Gate 1, 2, 3 and 4 all PASS

Coordination ARM GO `msg_095e2e4c8cc9` (bank of §5m at ledger 363, counter 321) ordered the full
re-gate under R1 and approved the per-arm timeout budgets exactly as disclosed (900 s calib/q429/coal,
1800 s auto-scale, 3600 s flood payload). Nothing below ran before that message.

**The swap (00:35:48Z).** `m3c_swap_r2.sh` (local == the Linux RTX 3080 Ti 12 GB test host `bdce9dea73841f64e0c9eb539a977c16`) aborts
before any write if the boot id moved, any `hydragen_v2_*` process or runner is live, `bench.lock` is
held, ramwatch is dead, or a staged md5 differs from the banked disclosure. It then copies every live
artifact to `.pre-r3` (bank-don't-delete; nothing deleted) and installs the staged set. Live md5s
after the swap, identical to the banked staged set: `m3c_run.sh 531fd353…`, `m3c_board1.sh 80c7b177…`,
`m3c_board2.sh 4909e856…`, `m3c_board3.sh 58736ad4…`, `m3c_clauses_s3b.py d4606fa7…`,
`m3c_clauses_s3b_r3.py af46ca95…`, plus the new chain driver. Banked originals untouched and still in
place: `m3c_clauses.py be5ed239…`, `m3c_clauses_s3.py e0ca3742…`, `m3c_gate1.sh 68dfa128…`,
`m3c_parity2.py 58e76e3f…`, `m3c_flood.py 6edc8fa6…`.

**Chain driver `m3c_chain_r2.sh` `b595c6b8098e643876080f408067f0f6`** = `m3c_chain_r1.sh e96ede49…`
with exactly two hunks: (A) Gate 1 is *run*, not stood, because the scored binaries moved — the
byte-unchanged `m3c_gate1.sh` plus the `GATE1-VERDICT != PASS` fail branch, verbatim from
`m3c_chain.sh`; (B) the two chain-level clause calls use `m3c_clauses_s3b_r3.py`. Quiesce gate,
ramwatch, 1-strike breaker, sentinels, board calls and order are unmoved. Launched detached
00:35:58Z, `DONE-M3C-CHAIN 2026-12-13T01:46:34Z`.

**Gate 1 (re-run on the rebuilt binaries) — `GATE1-VERDICT: PASS`, `00:36:18Z → 01:07:40Z`.**
`CTEST-CLAUSE: PASS (failing set exactly {#142, #338})`, `UNIT-CLAUSE: PASS` (the extended
`[m3_batch_auto_guard]` including section (7), `[coalesce_plan]`, `[m3_admit_graph8 admit]`),
`NM-CLAUSE: PASS`, `ENGAGE-CLAUSE: PASS`, `503TEST-CLAUSE: PASS`, `AUTO503-CLAUSE: PASS` (14 units),
`[m3_admit_graph8 graph8] PASS (captures 4 replays 104448 repatch_fail 0 spin 0)` with the
`DEC_GRAPH=0` comparator at 2176 eager windows and `GRAPH8-CLAUSE: PASS (bit-exact)`.
`gate1-status.txt 26d63b31c67dac0cca14ef2e10f365bf`.

**Gate 2 — `VERDICT: PASS`, 8/8 legs, `01:08:11Z → 01:18:14Z`.** Pinned `sha256_T`
`8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d` and
`5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae` byte-identical across the pinned
families; every candidate leg ran `hydragen_v2_serve d2cc5fb4aced9a18b5feea7c14eb5b2b`, every
comparator leg `97f8e66980b29d2ce0a01042702bc49e`; `refused 0` ×8 and `refused_bulk 0` ×4 candidate
legs; 0 errored, 0 NaN. `parity-m3c.out 998f41607bc147a5cb6000767b22df27`.

**Gate 3 — `DONE-M3C-BOARD2` (no FAIL) at 01:25:48Z, `clauses-m3c-board2.txt 8d19c6a05fee019fb1c1b70c17cd07c2`,
52 clause lines, 0 failing.** `g349r3-p3-calib` (C=8, 6 rounds, `TIER_MIB=6394`, `BENCH_TIMEOUT_S=900`):
`{200: 6, 503: 42}`, **`fill_200 1.0` on the strict branch** — 6 of 6 exact at `max_tokens 512`,
`short 200s []`, `#606 guard lines 0`, so the S3 carve-out was not needed this time; 42 refusals all
structured (`Retry-After: 1` 42, `code overloaded` 42), `refused_bulk 42`, `refused_vram 0`,
0 OOM, `engine-starts 1`, 0 leaks, 0 400, 0 conn errors, wall 120.5 s.
`g349r3-p3-q429` (C=12, `--max-queue 0`, `PREFIX_CACHE_TOKENS=0`): `{200: 6, 503: 42, 429: 24}`,
`fill_200 1.0`, all 24 429 `code admission_full`, `refused_bulk 42`, 0 OOM, starts 1, 0 leaks,
wall 127.6 s. Chain-level rescore with the same scorer: `clauses-m3c-chain-gate3.txt 8d19c6a0…`,
`GATE3-CLAUSES rc=0`.

**Gate 4 board1 — `DONE-M3C-BOARD1` at 01:42:23Z, `clauses-m3c-board1.txt 598f6afd4a06d8f3398e6f8fa2dfd745`,
86 clause lines, 0 failing.**

*4C `g349r2-coal`* (re-measure on the rebuilt binary, `BENCH_TIMEOUT_S=900`, `ARM-ALL-DONE after 300s`):
`WAVE C=1 wall=45.8s fill=1.00 errs=0`, `WAVE C=4 wall=115.7s fleet=70.8 dec=75.2 fill=1.00 errs=0`;
`PRIME prompt_tokens=16763 ttft_ms=8336.0 prefill_tps=2010.9 err=None`; `CANARY 5/5 cross_leaks=0`;
census `windows 4190 rows 11197 requests 23 refused 0 spin_wait_nodes 0 split_violations 0 leaks 0`;
admit `refused_sla 0 refused_vram 0 refused_bulk 0`; `coalesce_passes 3`; `live_slots_min 3311`;
`residency verify MISMATCH 0`; `plan_rejects 0`. Every 4C bar now PASSes: wall 115.7 ≤ 116.0,
fleet 70.8 ≥ 70.5, dec 75.2 ≥ 72.0, PRIME 2010.9 ≥ 2000. The two bars that failed at 117.2 / 69.9 in
§5j are gone on the rebuilt binary — one run each side, so this is consistent with run-to-run
variance, not a measured effect of the fix.

*4A `g349r2-auto-scale`* (`PARALLEL_ARM=16 BATCH_ARG=auto`, waves `1,2,4,6,8`, `BENCH_TIMEOUT_S=1800`,
`ARM-ALL-DONE after 630s`): **all five waves complete, every one `fill=1.00 errs=0`** —
C=1 45.9 s fleet 44.7, C=2 57.6 s fleet 53.4, C=4 118.7 s fleet 69.0, C=6 86.3 s fleet 53.4,
**C=8 wall=119.8s comp=7168 prompt=266520 new=152061 reuse=42.9% fleet=59.8 dec=47.9 fill=1.00 errs=0**.
Boot banner `v2 serve batch=auto -> slots=16 auto_admit_min_tier_mib=4735 (boot_tier=6314 MiB)`,
geometry `batch_slots=16 expert_slots=3792 expert_cache_mib=6314 tier_mib=6394`, auto-floor clause
4735 ≥ 4352. Census `windows 10419 rows 26651 requests 61 refused 35 spin_wait_nodes 0
split_violations 0 leaks 0`; admit `refused_sla 0 refused_vram 29 dec_ewma_ms 15.64 refused_bulk 6`;
0 OOM, `engine-starts 1`, 0 IMA, 0 NaN, 0 boot errors. The `s3b` census clause reads
`census-structured-refusals 35 (refused_vram 29 + refused_bulk 6)` on both C6 and C8 and passes on
the strict `fill 1.0 errs 0` branch — the Architect's sequence-first question (fill < 1.0 with
`errs == 0` and census refusals > 0) did **not** recur on the fixed binary, so no predicate change
was needed and none was written.

**This is the decisive confirmation of ruling 360's mechanism.** The same arm that deadlocked at
C=8 on the pre-fix binary (`§5j`: engine log frozen 26 min, two requests stuck at 0.0 tok/s, GPU
0 pct at 210 MHz) now runs C=8 to completion. During the arm the engine took 35 admission refusals
and emitted **zero** stdout refusals (`grep -ac "ERR OVERLOADED" = 0` in the arm log), the
`co_chunk` stderr fallback `unsolicited reply suppressed, ruling 360` fired **0** times (so no real
memory-safety fault occurred under the invariant), and `server.py`'s `_control()` reader never
desynced. The silent-skip path emits no log line by design, so the engagement evidence is the
combination — 35 refusals, 0 stdout emissions, 0 protocol desync, C=8 complete — not a log line.

**Gate 4 board3 — 4B `g349-auto-flood`, first arm ever, `DONE-M3C-BOARD3` at 01:46:34Z,
`clauses-m3c-board3.txt 358f802901a347d11e6a69cb4b305441`, 97 clause lines, 0 failing.**
`--batch auto` + `PARALLEL_ARM=16`, `FLOOD_C=12`, 6 rounds, `TIER_MIB=6394`, `PAYLOAD_TIMEOUT_S=3600`:
`{200: 6, 503: 66}`, **`fill_200 1.0`** with 6 of 6 exact at 512 and `short 200s []` /
`#606 guard lines 0` (carve-out not needed), 66 refusals all structured (`Retry-After: 1` 66,
`code overloaded` 66), `n400 0`, `n5xx_other 0`, `nconn_error 0`, `refused_bulk 66`,
census `requests 74 refused 66 leaks 0`, 0 OOM, `engine-starts 1`, wall 126.6 s. Same boot banner and
geometry as 4A.

**Posture through the whole re-gate.** boot id `aad5bb3d-71bb-45de-ba0b-69bd61707492` unchanged — the
1-strike breaker never tripped, zero power-offs; `m3c_ramwatch.sh` pid 4071 alive throughout; every
quiesce gate crossed (`pre-gate1`, `gate1-graph`, `gate1-ctl`, `pre-gate2`, `pre-gate3`, three arms,
`pre-gate4`, four arms); zero `BENCH-TIMEOUT` / `PAYLOAD-TIMEOUT` lines in any board status (the only
`HARD-STOP` string in `status-m3c-board1.txt` is the pre-r3 line from the 2026-12-12T23:42:14Z
hard-stop, kept by the `.pre-r3` rotation and the append-mode status file). Box after the chain:
GPU `9 MiB, 0 %, 34.88 W`, `MemAvailable 60512 MiB`, `bench.lock` ABSENT, zero runners.

**Artifact md5s (the Linux RTX 3080 Ti 12 GB test host).** `m3c-chain-status.txt cc360c765dad5c904ae15b793e8e54af`,
`clauses-m3c-chain-final.txt 358f802901a347d11e6a69cb4b305441` (97 lines, 0 failing),
`g349r2-coal-agfix.out e5e2f5d906501c7cdd3bc44faefea3c0`,
`g349r2-auto-scale-agfix.out 35c79a09a867b9abe8f5978d2880269b`,
`flood-g349r3-p3-calib.json 125f714df7544307e852f8636cccf8f6`,
`flood-g349r3-p3-q429.json 79c2ab66904928bdebdd4ccbbfb05084`,
`flood-g349-auto-flood.json 2e74ed5eda1c35a6552e9d26948700cd`,
engine logs `strata-g349r2-coal-fix.log 25abc254a668bc1c0989bdc51ea11c74`,
`strata-g349r2-auto-scale-fix.log ee7ca7d21d252a3e290081884d92de85`,
`strata-g349-auto-flood-fix.log 969a49636b9f167d442410a853574025`,
`strata-g349r3-p3-calib-fix.log 9ef14601a5c888e09b96fd906b4fa9c9`,
`strata-g349r3-p3-q429-fix.log e77ca2b37d9e29e40e8ab80216b45b85`,
`status-349.txt a59952bf92763416e3e0ef69fbb4f66f`. Scored binaries unchanged since §5m: cand
`d2cc5fb4…` / `753519f2…`, comparator `97f8e669…` / `8c3f4b5c…`.

**Not claimed.** The 4C bar movement is one run per side; the BCO invariant's runtime engagement is
inferred from the refusal/stdout/wave evidence above, not from a log line of its own; the #606 repeat
guard fired 0 times in all five re-gate arms, which supports but does not prove its
payload-conditionality hypothesis.

## 6. Gates

| gate | status | evidence |
|---|---|---|
| Gate 1 (C++, re-run on the rebuilt binaries) | **PASS** | `00:36:18Z → 01:07:40Z`, `GATE1-VERDICT: PASS` / `DONE-M3C-GATE1 PASS` on cand serve `d2cc5fb4…` + core_test `753519f2…`; ctest failing set exactly `{#142, #338}`, `[m3_batch_auto_guard]` (with the new BCO section (7)) / `[coalesce_plan]` / `[m3_admit_graph8 admit]` PASS, nm clean-sheet 0, engagement literals present, `503TEST-RC=0`, `AUTO503-CLAUSE: PASS` (14 units), `GRAPH8-CLAUSE: PASS (bit-exact, captures 4 replays 104448 repatch_fail 0 spin 0)`; `gate1-status.txt 26d63b31…` |
| Gate 2 | **PASS** | `VERDICT: PASS` 8/8 legs `01:08:11Z → 01:18:14Z` under R1 on the rebuilt binaries; pinned shas `8c14097c…` / `5994c3dc…` byte-identical; `refused 0` ×8, `refused_bulk 0` ×4 candidate legs; `parity-m3c.out 998f4160…` |
| Gate 3 | **PASS** | `g349r3-p3-calib` + `g349r3-p3-q429` under `m3c_clauses_s3b_r3.py af46ca95…`; `clauses-m3c-board2.txt 8d19c6a0…`, 52 lines, **0 failing**, `DONE-M3C-BOARD2` 01:25:48Z; both arms `fill_200 1.0` on the strict branch (0 guard lines, short 200s `[]`), 42 structured 503 each, q429 24 429 all `admission_full`, 0 OOM, starts 1, 0 leaks |
| Gate 4 | **PASS** | board1 `clauses-m3c-board1.txt 598f6afd…` 86 lines **0 failing** (`DONE-M3C-BOARD1` 01:42:23Z); board3 `clauses-m3c-board3.txt 358f8029…` 97 lines **0 failing** (`DONE-M3C-BOARD3` 01:46:34Z); chain `DONE-M3C-CHAIN 01:46:34Z`, `clauses-m3c-chain-final.txt 358f8029…` 97 lines 0 failing. 4C `g349r2-coal`: wall 115.7 ≤ 116.0, fleet 70.8 ≥ 70.5, dec 75.2 ≥ 72.0, PRIME 2010.9, coalesce_passes 3, live_slots_min 3311, canary 5/5, MISMATCH 0, refused 0, refused_bulk 0. 4A `g349r2-auto-scale`: C=1,2,4,6,8 all `fill=1.00 errs=0` (C=8 wall 119.8 s), census refused 35 = `refused_vram 29` + `refused_bulk 6`, 0 OOM, starts 1, 0 leaks. 4B `g349-auto-flood`: 6×200 `fill_200 1.0`, 66 structured 503, 0 400, 0 conn errors, 0 OOM, starts 1, 0 leaks |

## 7. Defects found in this campaign, and where each landed

1. **`server.py` broke on a mid-stream stop token despite `ignore_eos=1`** (`:6603` and its two
   siblings). Fixed at `62b520c9` (helper `ignore_eos_on`, three gated sites, `:2672` left alone as a
   named follow-up). Proven: no `finish stop` in any later arm, and Gate 3/4 `fill_200 1.0` on the
   strict branch.
2. **BCO stdout-protocol desync at C=8** — the engine answered a fire-and-forget line, shifting
   `server.py`'s `_control()` reader by one message until two requests collided and six threads
   deadlocked. Fixed at `e3fa4e6d` per ruling 360 (two pure predicates, seven gated `handle_line`
   emissions, `co_chunk`/`run_coalesce_wave` announce gate with a stderr fallback, unit section (7)).
   Proven by the 4A re-run: C=8 completes, 35 refusals with zero stdout emissions.
3. **The `gate4a` C6/C8 clause counted refusals by grepping a string that never reaches the engine
   log.** Landed as the named change `m3c_clauses_s3b.py d4606fa7…` (census `refused_vram +
   refused_bulk`), armed through the slug-only `m3c_clauses_s3b_r3.py af46ca95…`. On the fixed binary
   the census-excuse branch was never needed.
4. **No per-arm watchdog in the harness**: a wedged arm held the box indefinitely
   (`bench_agentic_v002_ts.py:517 urlopen timeout=900` cannot fire when the engine never answers).
   Fixed at `m3c_run.sh 531fd353…` (`timeout -k 60`, per-arm budgets, rc-124 names the arm and fails
   it). Never fired in the re-gate.
5. **Harness scorer path bug of mine**: `m3c_clauses.py` looked for `parity-m3c.json` in `O/` while
   the driver writes `O/logs/`. Fixed in the `b857dae3 → 6d22ec43 → be5ed239` lineage.
6. **Two the Linux RTX 3080 Ti 12 GB test host instant power-offs** during the campaign (16:24:27Z and 19:49:21Z, no NVRM/Xid, no
   journal `-p err`, no pstore). Boarded and accepted as electrical instant power removal with the
   349 code path cleared; the R1 quiesce gate (`m3c_quiesce.sh e24bf31b…`) plus ramwatch plus the
   boot-id 1-strike breaker is the adopted mitigation. R2 (`-pl` cap) REJECTED and not applied; R3
   (owner hardware pass) remains the owner's call.
7. **Harness hygiene, found after the chain (no effect on any scored result)**: `m3c_run.sh`
   `watch_restarts()` starts `while :; do sleep 10; …; done` as a background subshell that only
   breaks when `engine started:` exceeds 1, so a healthy arm orphans it (reparented to PID 1) and it
   outlives its runner. The post-chain probe found one such survivor of the 4B arm
   (`bash /var/tmp/m3c-logs/m3c_run.sh`, pid 613670, started 01:43Z, its runner printed `ALL-DONE
   failed=0` at 01:46:07Z); earlier survivors were absorbed by board1's own
   `ARM STRAY-RUNNER-KILLED` guard. It cannot corrupt a completed arm — it only ever *adds* a
   `RESTART-FAIL` line — but it does make a "no live runner" precondition read dirty. Killed at
   02:00Z; box verified clean (`runners=0`, ramwatch pid 4071 alive). The fix, if it is ever worth a
   named change, is to break the watcher when the leg's bench exits rather than only on a restart.

## 8. What is left

Nothing open on the 349 implementation: all four gates PASS on the pushed branch tip and the packet is
final. Awaiting the coordination bank of this closure and the **merge GO**, after which: `--no-ff`
merge into `hydragen-v2`, prune `feat/m3-batch-auto-bulk-guard-349` local + origin, ff-sync the Linux RTX 3080 Ti 12 GB test host
`~/hydragen-sync180`. Named follow-ups carried in §7 (the `server.py:2672` `EOS_IDS` site, hoisting
the two BCO predicates into `hydragen_v2_core` so the unit guard tests the shipped code rather than a
copy, and the #606 repeat-guard payload conditionality) are separate issues, not 349 scope.

## Appendix A. `/var/tmp/opt349/test_batch_auto_349.py` (source; local md5 b3d7e716509dfab311bcb65b4cca39c7, the Linux RTX 3080 Ti 12 GB test host identical)

The banked Gate-1 units (a) and (b), carried here so the packet is self-contained. The file
lives in `/var/tmp/opt349` on the Linux RTX 3080 Ti 12 GB test host; its md5 after CRLF strip is printed into
`gate1-status.txt` by named change N6.

```python
#!/usr/bin/env python3
"""349 M3-3 Gate-1 unit test (NEW file - not a clone; the banked Gate 1 at 69b3b5ef binds units
proving (a) `--batch auto` parses with zero ValueError and adopts INFO batch_slots=16 and (b) an
engine "ERR OVERLOADED bulk headroom (...)" becomes a structured HTTP 503 + Retry-After: 1 + code
"overloaded" with 0 restarts.  No GPU.

Scratch harness (the authorized file set is five files; test files are not one of them), run
against the repo's engine/serve/server.py at the pushed branch tip; the packet carries this source.

Run from the engine/ directory of the tree under test:
    cd /var/tmp/hydragen-m3c/engine && python3 /var/tmp/opt349/test_batch_auto_349.py -v
"""
import http.client
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import (BATCH_AUTO_SLOTS, ByteTokenizer, EngineOverloaded, MockEngine, Service,
                          StrataEngine, batch_asked, batch_is_auto, parallel_slots, serve)

ROOT = Path(os.environ.get("M3C_SERVE_ROOT", Path(__file__).resolve().parents[1]))
CTX = 131072
HEADROOM = "OVERLOADED bulk headroom (free=402MiB need=512MiB)"
APIS = (("/v1/chat/completions", "max_tokens"),
        ("/v1/messages", "max_tokens"),
        ("/v1/responses", "max_output_tokens"))


def _try_unlink(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def fake_engine_exe(src):
    """A runnable fake engine.  POSIX: the shebang script itself.  Windows: a .bat shim that runs
    the same source through the running interpreter (CreateProcess cannot exec a bare .py).  The
    Linux RTX 3080 Ti 12 GB test host run - the scored one - takes the POSIX path; the shim only lets the same assertions run
    on a Windows workstation."""
    script = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
    script.write(src)
    script.close()
    os.chmod(script.name, 0o755)
    if os.name != "nt":
        return script.name
    bat = tempfile.NamedTemporaryFile("w", suffix=".bat", delete=False)
    bat.write('@echo off\r\n"%s" "%s" %%*\r\n' % (sys.executable, script.name))
    bat.close()
    return bat.name


class BatchAutoParsing(unittest.TestCase):
    """(a) the wrapper's slot math answers `auto` the way the engine does: 16, never ValueError."""

    def test_batch_is_auto_is_case_insensitive_like_the_engine(self):
        for yes in ("auto", "AUTO", " Auto ", "aUtO"):
            self.assertTrue(batch_is_auto(yes), yes)
        for no in ("8", "0", "", None, 16, "automatic", True):
            self.assertFalse(batch_is_auto(no), repr(no))

    def test_batch_asked_reads_auto_as_16_and_numbers_unchanged(self):
        self.assertEqual(batch_asked(["--batch", "auto"]), BATCH_AUTO_SLOTS)
        self.assertEqual(batch_asked(["--batch", "AUTO"]), BATCH_AUTO_SLOTS)
        self.assertEqual(batch_asked(["--slots", "auto"]), BATCH_AUTO_SLOTS)
        self.assertEqual(batch_asked(["--batch", "8"]), 8)          # shipped path unchanged
        self.assertEqual(batch_asked(["--batch", "4"]), 4)
        self.assertEqual(batch_asked([]), 0)                        # nothing asked
        self.assertEqual(batch_asked(["--batch"]), 0)               # dangling flag, no raise

    def test_parallel_slots_never_hands_a_non_numeric_slot_figure_downstream(self):
        self.assertEqual(parallel_slots({"args": ["--batch", "auto"]}), BATCH_AUTO_SLOTS)
        self.assertEqual(parallel_slots({"args": ["--batch", "8"]}), 8)
        self.assertEqual(parallel_slots({"args": [], "parallel": 4}), 4)
        self.assertEqual(parallel_slots({"args": []}), 0)

    def test_auto_adopts_the_engine_info_batch_slots_16_with_zero_valueerror(self):
        """The engine's INFO line is the authority: asked auto, batch_slots=16 -> e.batch == 16."""
        e = self.start(["--max-context", str(CTX), "--batch", "auto"],
                       info="INFO context=%d batch_slots=16 expert_slots=3792" % CTX)
        try:
            self.assertEqual(e.info.get("batch_slots"), 16, e.info)
            self.assertEqual(e.batch, 16)
            self.assertEqual(batch_asked(e.spawn[1]), BATCH_AUTO_SLOTS)
        finally:
            self.stop(e)

    def test_the_shipped_numbered_form_still_adopts_what_the_engine_reports(self):
        e = self.start(["--max-context", str(CTX), "--batch", "8"],
                       info="INFO context=%d batch_slots=8" % CTX)
        try:
            self.assertEqual(e.info.get("batch_slots"), 8, e.info)
            self.assertEqual(e.batch, 8)
        finally:
            self.stop(e)

    def start(self, args, info):
        path = fake_engine_exe(FAKE_ENGINE % (info, CTX))
        e = StrataEngine(path, args, lazy=True)
        e.restart(tries=1)                    # spawn + block until READY (INFO lines parsed first)
        self.addCleanup(_try_unlink, path)
        return e

    def stop(self, e):
        try:
            e.close()
        except Exception:
            pass


FAKE_ENGINE = '''#!/usr/bin/env python3
import sys
print("%s", flush=True)
print("READY %d", flush=True)
for line in sys.stdin:
    if line.strip() == "QUIT":
        break
'''


class HeadroomEngine(MockEngine):
    """A mock engine that refuses like the §349 P3 guard: raise, never yield."""
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        raise EngineOverloaded(HEADROOM)
        yield 0  # pragma: no cover - keeps this a generator function


class HeadroomHttpMapping(unittest.TestCase):
    """(b) the bulk-headroom refusal is a structured 503 on every API, and never a restart."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = HeadroomEngine(tok, "ok", max_context=CTX)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, stream=False):
        body = {"input": "hi"} if path == "/v1/responses" else {
            "messages": [{"role": "user", "content": "hi"}]}
        body["stream"] = stream
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, dict(r.getheaders()), r.read()
        finally:
            c.close()

    def test_bulk_headroom_is_a_structured_503_on_every_api_never_a_400(self):
        for path, _key in APIS:
            with self.subTest(path=path):
                status, headers, raw = self.post(path)
                self.assertEqual(status, 503, raw)
                self.assertEqual(headers.get("Retry-After"), "1", headers)
                err = (json.loads(raw) or {}).get("error") or {}
                self.assertEqual(err.get("code"), "overloaded", raw)
                self.assertIn("OVERLOADED bulk headroom", err.get("message", ""), raw)

    def test_the_engine_is_never_restarted_by_a_headroom_refusal(self):
        before = self.svc.engine
        for _ in range(2):
            self.post("/v1/chat/completions")
        self.assertIs(self.svc.engine, before)          # same object: no restart path


FAKE_REFUSER = '''#!/usr/bin/env python3
import sys
print("READY %d", flush=True)
for line in sys.stdin:
    if line.startswith(("GEN", "BGEN")):
        print("ERR %s", flush=True)
    elif line.strip() == "QUIT":
        break
''' % (CTX, HEADROOM)


class HeadroomReaderChain(unittest.TestCase):
    """The real StrataEngine reader: ERR OVERLOADED bulk headroom raises EngineOverloaded (not
    ValueError) and leaves the engine process up - zero restarts across refusals."""

    def setUp(self):
        self.exe_path = fake_engine_exe(FAKE_REFUSER)
        self.e = StrataEngine(self.exe_path, ["--max-context", str(CTX), "--batch", "auto"], lazy=True)
        self.e.batch = 0                                # the plain GEN path, not generate_batched
        self.e.restart(tries=1)

    def tearDown(self):
        try:
            self.e.close()
        except Exception:
            pass
        _try_unlink(self.exe_path)

    def drive(self):
        cancel = threading.Event()
        return list(self.e.generate([1, 2, 3, 4], 8, {"temperature": 0.0}, cancel))

    def test_err_bulk_headroom_raises_the_structured_class_not_valueerror(self):
        with self.assertRaises(EngineOverloaded) as got:
            self.drive()
        self.assertIn("OVERLOADED bulk headroom", str(got.exception))

    def test_two_headroom_refusals_ride_the_same_process_zero_restarts(self):
        for _ in range(2):
            with self.assertRaises(EngineOverloaded):
                self.drive()
        self.assertTrue(self.e.alive())
        self.assertIsNotNone(self.e.proc)
        self.assertIsNone(self.e.proc.poll())           # same pid, never restarted


if __name__ == "__main__":
    unittest.main()
```
#!/usr/bin/env python3
"""349 M3-3 Gate-1 unit test (NEW file - not a clone; the banked Gate 1 at 69b3b5ef binds units
proving (a) `--batch auto` parses with zero ValueError and adopts INFO batch_slots=16 and (b) an
engine "ERR OVERLOADED bulk headroom (...)" becomes a structured HTTP 503 + Retry-After: 1 + code
"overloaded" with 0 restarts.  No GPU.

Scratch harness (the authorized file set is five files; test files are not one of them), run
against the repo's engine/serve/server.py at the pushed branch tip; the packet carries this source.

Run from the engine/ directory of the tree under test:
    cd /var/tmp/hydragen-m3c/engine && python3 /var/tmp/opt349/test_batch_auto_349.py -v
"""
import http.client
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import (BATCH_AUTO_SLOTS, ByteTokenizer, EngineOverloaded, IM_END, MockEngine, Service,
                          StrataEngine, batch_asked, batch_is_auto, ignore_eos_on, parallel_slots, serve)

ROOT = Path(os.environ.get("M3C_SERVE_ROOT", Path(__file__).resolve().parents[1]))
CTX = 131072
HEADROOM = "OVERLOADED bulk headroom (free=402MiB need=512MiB)"
APIS = (("/v1/chat/completions", "max_tokens"),
        ("/v1/messages", "max_tokens"),
        ("/v1/responses", "max_output_tokens"))


def _try_unlink(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def fake_engine_exe(src):
    """A runnable fake engine.  POSIX: the shebang script itself.  Windows: a .bat shim that runs
    the same source through the running interpreter (CreateProcess cannot exec a bare .py).  The
    Linux RTX 3080 Ti 12 GB test host run - the scored one - takes the POSIX path; the shim only lets the same assertions run
    on a Windows workstation."""
    script = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
    script.write(src)
    script.close()
    os.chmod(script.name, 0o755)
    if os.name != "nt":
        return script.name
    bat = tempfile.NamedTemporaryFile("w", suffix=".bat", delete=False)
    bat.write('@echo off\r\n"%s" "%s" %%*\r\n' % (sys.executable, script.name))
    bat.close()
    return bat.name


class BatchAutoParsing(unittest.TestCase):
    """(a) the wrapper's slot math answers `auto` the way the engine does: 16, never ValueError."""

    def test_batch_is_auto_is_case_insensitive_like_the_engine(self):
        for yes in ("auto", "AUTO", " Auto ", "aUtO"):
            self.assertTrue(batch_is_auto(yes), yes)
        for no in ("8", "0", "", None, 16, "automatic", True):
            self.assertFalse(batch_is_auto(no), repr(no))

    def test_batch_asked_reads_auto_as_16_and_numbers_unchanged(self):
        self.assertEqual(batch_asked(["--batch", "auto"]), BATCH_AUTO_SLOTS)
        self.assertEqual(batch_asked(["--batch", "AUTO"]), BATCH_AUTO_SLOTS)
        self.assertEqual(batch_asked(["--slots", "auto"]), BATCH_AUTO_SLOTS)
        self.assertEqual(batch_asked(["--batch", "8"]), 8)          # shipped path unchanged
        self.assertEqual(batch_asked(["--batch", "4"]), 4)
        self.assertEqual(batch_asked([]), 0)                        # nothing asked
        self.assertEqual(batch_asked(["--batch"]), 0)               # dangling flag, no raise

    def test_parallel_slots_never_hands_a_non_numeric_slot_figure_downstream(self):
        self.assertEqual(parallel_slots({"args": ["--batch", "auto"]}), BATCH_AUTO_SLOTS)
        self.assertEqual(parallel_slots({"args": ["--batch", "8"]}), 8)
        self.assertEqual(parallel_slots({"args": [], "parallel": 4}), 4)
        self.assertEqual(parallel_slots({"args": []}), 0)

    def test_auto_adopts_the_engine_info_batch_slots_16_with_zero_valueerror(self):
        """The engine's INFO line is the authority: asked auto, batch_slots=16 -> e.batch == 16."""
        e = self.start(["--max-context", str(CTX), "--batch", "auto"],
                       info="INFO context=%d batch_slots=16 expert_slots=3792" % CTX)
        try:
            self.assertEqual(e.info.get("batch_slots"), 16, e.info)
            self.assertEqual(e.batch, 16)
            self.assertEqual(batch_asked(e.spawn[1]), BATCH_AUTO_SLOTS)
        finally:
            self.stop(e)

    def test_the_shipped_numbered_form_still_adopts_what_the_engine_reports(self):
        e = self.start(["--max-context", str(CTX), "--batch", "8"],
                       info="INFO context=%d batch_slots=8" % CTX)
        try:
            self.assertEqual(e.info.get("batch_slots"), 8, e.info)
            self.assertEqual(e.batch, 8)
        finally:
            self.stop(e)

    def start(self, args, info):
        path = fake_engine_exe(FAKE_ENGINE % (info, CTX))
        e = StrataEngine(path, args, lazy=True)
        e.restart(tries=1)                    # spawn + block until READY (INFO lines parsed first)
        self.addCleanup(_try_unlink, path)
        return e

    def stop(self, e):
        try:
            e.close()
        except Exception:
            pass


FAKE_ENGINE = '''#!/usr/bin/env python3
import sys
print("%s", flush=True)
print("READY %d", flush=True)
for line in sys.stdin:
    if line.strip() == "QUIT":
        break
'''


class HeadroomEngine(MockEngine):
    """A mock engine that refuses like the §349 P3 guard: raise, never yield."""
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        raise EngineOverloaded(HEADROOM)
        yield 0  # pragma: no cover - keeps this a generator function


class HeadroomHttpMapping(unittest.TestCase):
    """(b) the bulk-headroom refusal is a structured 503 on every API, and never a restart."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = HeadroomEngine(tok, "ok", max_context=CTX)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, stream=False):
        body = {"input": "hi"} if path == "/v1/responses" else {
            "messages": [{"role": "user", "content": "hi"}]}
        body["stream"] = stream
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, dict(r.getheaders()), r.read()
        finally:
            c.close()

    def test_bulk_headroom_is_a_structured_503_on_every_api_never_a_400(self):
        for path, _key in APIS:
            with self.subTest(path=path):
                status, headers, raw = self.post(path)
                self.assertEqual(status, 503, raw)
                self.assertEqual(headers.get("Retry-After"), "1", headers)
                err = (json.loads(raw) or {}).get("error") or {}
                self.assertEqual(err.get("code"), "overloaded", raw)
                self.assertIn("OVERLOADED bulk headroom", err.get("message", ""), raw)

    def test_the_engine_is_never_restarted_by_a_headroom_refusal(self):
        before = self.svc.engine
        for _ in range(2):
            self.post("/v1/chat/completions")
        self.assertIs(self.svc.engine, before)          # same object: no restart path


FAKE_REFUSER = '''#!/usr/bin/env python3
import sys
print("READY %d", flush=True)
for line in sys.stdin:
    if line.startswith(("GEN", "BGEN")):
        print("ERR %s", flush=True)
    elif line.strip() == "QUIT":
        break
''' % (CTX, HEADROOM)


class HeadroomReaderChain(unittest.TestCase):
    """The real StrataEngine reader: ERR OVERLOADED bulk headroom raises EngineOverloaded (not
    ValueError) and leaves the engine process up - zero restarts across refusals."""

    def setUp(self):
        self.exe_path = fake_engine_exe(FAKE_REFUSER)
        self.e = StrataEngine(self.exe_path, ["--max-context", str(CTX), "--batch", "auto"], lazy=True)
        self.e.batch = 0                                # the plain GEN path, not generate_batched
        self.e.restart(tries=1)

    def tearDown(self):
        try:
            self.e.close()
        except Exception:
            pass
        _try_unlink(self.exe_path)

    def drive(self):
        cancel = threading.Event()
        return list(self.e.generate([1, 2, 3, 4], 8, {"temperature": 0.0}, cancel))

    def test_err_bulk_headroom_raises_the_structured_class_not_valueerror(self):
        with self.assertRaises(EngineOverloaded) as got:
            self.drive()
        self.assertIn("OVERLOADED bulk headroom", str(got.exception))

    def test_two_headroom_refusals_ride_the_same_process_zero_restarts(self):
        for _ in range(2):
            with self.assertRaises(EngineOverloaded):
                self.drive()
        self.assertTrue(self.e.alive())
        self.assertIsNotNone(self.e.proc)
        self.assertIsNone(self.e.proc.poll())           # same pid, never restarted


class StopTokenEngine(MockEngine):
    """A mock engine that keeps decoding past the end-of-turn token, exactly what the real engine did in
    g349-p3-calib: the request rode ignore_eos=1, the engine decoded to 505, and server.py's own loop cut
    the reply at 503 on the stop token.  Yields ordinary ids, the end-of-turn id at position `stop_at`,
    then more ordinary ids up to max_new."""

    def __init__(self, tokenizer, script, stop_at, max_context: int = CTX):
        super().__init__(tokenizer, script, max_context=max_context)
        self.stop_at = stop_at
        self.stop_id = tokenizer.encode(IM_END, parse_special=True)[0]

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_prompt = list(ids)
        for i in range(int(max_new)):
            yield self.stop_id if i == self.stop_at else (i + 1)


class IgnoreEosStopToken(unittest.TestCase):
    """§349 M3-3: ignore_eos has to reach server.py's own token loop, not only the C++ engine.  60c97a99
    forwarded it to the engine (which decoded past the stop token) but the wrapper still broke on the stop
    id, so a closed-loop flood request came back HTTP 200 with 503 of 512 tokens."""

    MAX_NEW, STOP_AT = 20, 10

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = StopTokenEngine(tok, "filler", cls.STOP_AT, max_context=CTX)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def ask(self, ignore_eos=...):
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": self.MAX_NEW,
                "temperature": 0.0, "stream": False}
        if ignore_eos is not ...:
            body["ignore_eos"] = ignore_eos
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def completion(self, **kw):
        status, raw = self.ask(**kw)
        self.assertEqual(status, 200, raw)
        choice = (raw.get("choices") or [{}])[0]
        return int((raw.get("usage") or {}).get("completion_tokens") or 0), choice.get("finish_reason")

    def test_ignore_eos_true_runs_past_a_mid_stream_stop_token_to_max_tokens(self):
        n, finish = self.completion(ignore_eos=True)
        self.assertEqual(n, self.MAX_NEW, "ignore_eos=True must fill to max_tokens")
        self.assertEqual(finish, "length")

    def test_ignore_eos_int_one_behaves_like_true(self):
        n, finish = self.completion(ignore_eos=1)
        self.assertEqual(n, self.MAX_NEW)
        self.assertEqual(finish, "length")

    def test_absent_ignore_eos_still_stops_on_the_stop_token(self):
        n, finish = self.completion()
        self.assertEqual(finish, "stop")
        self.assertEqual(n, self.STOP_AT + 1)      # the stop id is kept in the reply, as shipped

    def test_false_and_zero_ignore_eos_still_stop_on_the_stop_token(self):
        for value in (False, 0):
            with self.subTest(value=value):
                n, finish = self.completion(ignore_eos=value)
                self.assertEqual(finish, "stop")
                self.assertEqual(n, self.STOP_AT + 1)

    def test_the_helper_matches_the_348_forward_truthiness_exactly(self):
        for yes in (True, 1, 7):
            self.assertTrue(ignore_eos_on({"ignore_eos": yes}), repr(yes))
        for no in (None, False, 0, "x", [], {}, {"ignore_eos": 0}):
            self.assertFalse(ignore_eos_on(no if isinstance(no, dict) else {"ignore_eos": no}), repr(no))
        self.assertFalse(ignore_eos_on(None))            # a caller that passes no sampling at all


if __name__ == "__main__":
    unittest.main()
```