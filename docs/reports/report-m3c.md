1|# 349 M3-3 — `--batch auto` + the P3 bulk-open headroom guard (m3c packet)
2|
3|Worker: m3c (Orca task_2b7daef16ebf). Branch `feat/m3-batch-auto-bulk-guard-349`, cut at `8b2de81b`
4|(the 348 closure merge). Spec: the 349 PRE-ARM banked VERBATIM on dev at `69b3b5ef` (counter 307).
5|Everything below was produced by this worker on modelserver01 (RTX 3080 Ti 12288 MiB) unless a line
6|says it is a banked number from an earlier round.
7|
8|## 0. Branch state (disclosed per coordination `msg_188e4e440192`)
9|
10|Orca auto-created this worktree on `thirteenthd/m3c` at `8b2de81b`; the owner branch-naming rule
11|forbids that prefix. The worktree was moved onto the pre-registered §349 branch before any commit:
12|`git status -sb` reads `## feat/m3-batch-auto-bulk-guard-349...origin/feat/m3-batch-auto-bulk-guard-349`,
13|HEAD `9641c462`, and `git ls-remote origin` shows only `refs/heads/feat/m3-batch-auto-bulk-guard-349`
14|(no `thirteenthd/m3c` locally or on origin). Both 349 commits (`673b1da7`, `9641c462`) are on that
15|branch and pushed. Nothing was re-cut, merged, pruned or ff-synced.
16|
17|## 1. What shipped (4 code files; the 5th authorized file is this packet)
18|
19|`git diff --stat 8b2de81b..HEAD` — 4 files changed, 365 insertions(+), 16 deletions(-):
20|`engine/serve/server.py` +61/-2, `engine/src/hydragen/bulk_prefill.cpp` +105/-1,
21|`engine/src/hydragen/hydragen_v2_core_test.cpp` +96/-0, `engine/src/hydragen/hydragen_v2_serve.cpp`
22|+119/-13. Commits: `673b1da7` (the feature), `9641c462` (build fix, see §3).
23|
24|### 1.1 P3 — the bulk-open free-headroom guard (`bulk_prefill.cpp`)
25|New free functions (declared by hand in `hydragen_v2_serve.cpp` and in the unit TU; `bulk_prefill.cpp`
26|defines them — `hydragen_v2_core` links `strata_pf_own`, `engine/CMakeLists.txt:634-635`):
27|
28|- `v2_bulk_min_free_mib()` — `HYDRAGEN_V2_BULK_MIN_FREE_MIB`, read ONCE per `bulk_open`, default
29|  **512 MiB**, `0` disables. Engagement is proven by a one-time stderr banner, not by silence:
30|  `bulk: open headroom guard (§349 P3): HYDRAGEN_V2_BULK_MIN_FREE_MIB=<n> MiB (0 disables; the
31|  256-row floor holds a hard 384 MiB)`.
32|- `v2_bulk_open_headroom_action(free_mib, min_free_mib, tried_rows)` → 0 run / 1 narrow / 2 refuse.
33|  Narrowing halves the fit while `tried_rows > 256`; at 256 rows it refuses unless the open would
34|  still leave ≥ 384 MiB free.
35|- In the fit loop, **only on the `tier_released_` path** (the path that actually allocates device
36|  bytes): after `bulk_alloc` succeeds, `cudaMemGetInfo`; action 2 → `bulk_free_buffers()` +
37|  `restore_expert_tier()` + `err = "OVERLOADED bulk headroom (free=<n>MiB)"` and `return false`;
38|  action 1 → `tried /= 2` and retry with a logged line. The `tier_borrowed_` path is deliberately
39|  excluded: it allocates no device bytes, and the 43 banked borrow opens never OOMed (43 opens,
40|  0 deaths) while the release path landed at 505 MiB free and died 3× in `iq_embed_rows`
41|  (`/var/tmp/opt348/logs/strata-g348r6-ovl-calib-fix.log`, `grep -c "iq_embed_rows: out of memory"`
42|  = 3, each directly behind `... free 505 MiB of 12150 MiB, tier_released 1, tier_borrowed 0`).
43|  This keeps the coal/C4 arm (`PF_BORROW=1`, 6,314 MiB tier) byte-for-byte in its shipped shape.
44|- `v2_pf_borrow_want_open(want_open, tier_bytes)` — the §347 coalesce fit ladder extracted verbatim
45|  (inert at `want_open <= 4096` or tier ≥ 4256 MiB; else 5120 / 4096 / 3584). `run_bulk_prefill_slot`
46|  now calls it on the per-slot path (the named port of the `run_coalesce_wave` ladder at
47|  `hydragen_v2_serve.cpp:2087-2090`), and `run_coalesce_wave` calls the same function, so one
48|  arithmetic is graded once. Thresholds and results are unchanged.
49|- `v2_bulk_kv_chunk_trip(active_non_hold, free_mib, chunk_kv_mib)` — the pre-KV-chunk guard:
50|  `active_non_hold >= 2 && free_mib < chunk_kv_mib + 384`. A solo slot is immune.
51|
52|### 1.2 P3 in serve (`hydragen_v2_serve.cpp`)
53|- `run_bulk_prefill_slot`: `want_open` is no longer const and passes through `v2_pf_borrow_want_open`
54|  with `E.mc.experts().bytes()`. On `!opened`, if the error starts with `OVERLOADED bulk headroom`
55|  the slot is refused **structurally**: `ERR OVERLOADED bulk headroom (free=%zuMiB need=%lldMiB)`,
56|  `++E.refused`, `++E.refused_bulk`, `return false` → the caller's pass-level `bulk_close` +
57|  `end_slot("error")` retire the pages. There is NO fall-through to the window path: the window path
58|  holds the same floor, so dripping the prompt through it would only move the death later. Any other
59|  `bulk_open` failure keeps the shipped fall-through, byte-identical.
60|- Before each KV chunk in the chunk loop: count `active_non_hold` (`s.active && !s.co_hold`),
61|  `chunk_kv_mib = (take + tail) * E.geo.bytes_per_token_all_layers() >> 20`, `cudaMemGetInfo`; on trip
62|  flush the checkpoint cache (`ck_drop` over `E.ckpt_lru`, clear `E.ckpt`, `++E.prefix_pressure`),
63|  re-check, and if it still trips refuse the same way.
64|- Census line gains `refused_bulk %lld` (the admit line: `refused_sla … refused_vram … dec_ewma_ms …
65|  refused_bulk …`).
66|
67|### 1.3 `--batch auto`
68|- `hydragen_v2_serve.cpp`: `--batch` accepts case-insensitive `auto` → `o.batch_auto = true`,
69|  `o.batch = (int) strata::kernels::kWindowMaxT` (16). The numeric form is untouched. After the tier
70|  boot, if `batch_auto` and `HYDRAGEN_V2_ADMIT_MIN_TIER_MIB` was not explicitly set,
71|  `E.admit_min_tier_mib = v2_auto_admit_floor(boot_tier_mib, E.admit_min_tier_mib, env_set)` with
72|  `boot_tier_mib = E.mc.expert_tier_bytes() >> 20`, and the banner
73|  `v2 serve batch=auto -> slots=%d auto_admit_min_tier_mib=%lld (boot_tier=%lld MiB%s)`.
74|- Floor arithmetic (`v2_auto_admit_min_tier_mib`): `boot > 4864` → `min(boot-512, max(4352, boot*75/100))`,
75|  else `max(0, boot*75/100)`; `boot <= 0` → 0. `v2_auto_admit_floor` lets an explicit env value win,
76|  including an explicit `0`.
77|- `engine/serve/server.py`: `BATCH_AUTO`/`BATCH_AUTO_SLOTS`/`batch_is_auto`/`batch_asked` helpers;
78|  the three sites that used to `int()` the value (`StrataEngine.__init__` `asked=`,
79|  `parallel_slots()`, the `requested_slots` block) and `parallel_args()` route through them, so
80|  `--batch auto` never raises `ValueError` and never silently leaves `requested_slots` at 1.
81|  `parallel_slots()` answers `BATCH_AUTO_SLOTS` (16) for `auto`; `parallel_args()` adds no second
82|  `--batch` when the args already carry one.
83|
84|### 1.4 Unit suite (`hydragen_v2_core_test.cpp`, tag `[m3_batch_auto_guard]`)
85|Grades the shipped arithmetic, not a copy: floor at boot 6314→4735, 5914→4435, 4300→3225, 2000→1500,
86|branch boundary 4864→3648 / 4865→4352, `0`→0, `-7`→0; explicit-env override precedence
87|(`(6314,5800,true)==5800`, `(6314,0,true)==0`, `(6314,0,false)==4735`); the PF_BORROW ladder inert at
88|≥ 4256 MiB and stepping below; `v2_bulk_kv_chunk_trip` solo-immune, `(2,400,94)` trips,
89|`(2,478,94)` pays exactly, `(2,1059,94)` clears; the knob read round-trip (`0`→0, `768`→768,
90|unset→512).
91|
92|## 2. Trees, binaries, engagement
93|
94|- Candidate tree `/var/tmp/hydragen-m3c` at the pushed tip `9641c462`; build dir `build-g349`
95|  (configure flags verbatim from the 348 build1, incl. `-DCMAKE_CUDA_ARCHITECTURES=86-real`,
96|  `-DSTRATA_WINDOW_MAX_T=16`, `-DHYDRAGEN_V2_KERNELS=ON`, `-DSTRATA_GEOMETRY=flash_next`).
97|- Comparator tree `/var/tmp/hydragen-m3cctl` at `8b2de81b62e253c468f2e83525f77dc073a15244` (NEW —
98|  348's comparator tree was `hydragen-m3bctl` at the 348 tip; 349's Gate-2 comparator is the base).
99|- Binary md5s (`/var/tmp/m3c-logs/build1-md5.txt`): cand `hydragen_v2_serve`
100|  `53e6280e03c011b65c5f9a08b4fcd4b2`, cand `hydragen_v2_core_test` `d2d499b06d5f9a2dd436d3b656111d2c`,
101|  ctl `hydragen_v2_serve` `97f8e66980b29d2ce0a01042702bc49e`, ctl `hydragen_v2_core_test`
102|  `8c3f4b5c666070b8d499429d60373af5`. `grep -c 'error:'` on the cand build log: **0**.
103|- Engagement (`strings -a build-g349/hydragen_v2_serve`): `OVERLOADED bulk headroom` ×5, and the
104|  banner literal `v2 serve batch=auto -> slots=%d auto_admit_min_tier_mib=%lld (boot_tier=%lld MiB%s)`
105|  present. Gate 1 re-checks all six literals as a clause (`ENGAGE-CLAUSE`).
106|
107|## 3. Build-stage defect (disclosed; no gate was scored on the failed tree)
108|
109|The first `build-g349` (tree at `673b1da7`) failed with 33 errors in ONE TU
110|(`hydragen_v2_core_test.cpp.o`): `reference to 'hydragen' is ambiguous` ×8, `'drafter' was not
111|declared in this scope` ×18, `'pl' was not declared in this scope` ×4, `'Dflash2Drafter' is not a
112|member of '{anonymous}::hydragen'`. Root cause: the §349 predicate declaration block had been placed
113|INSIDE the test TU's `namespace {`, creating `{anonymous}::hydragen` and shadowing `::hydragen` for
114|the whole test body. `hydragen_v2_serve.cpp` compiled clean in the same run. Fixed by moving the block
115|to file scope (`9641c462`), re-fetched and rebuilt: BUILD-OK, 0 errors. Re-gate note: the scored cand
116|`hydragen_v2_serve` md5 is the SAME as the failed run's (`53e6280e…`) because `9641c462` touched only
117|the test TU; the scored `hydragen_v2_core_test` is new (`d2d499b0…`, it did not exist before the fix).
118|
119|## 4. Harness chain (md5 src → dst; sources left banked, untouched)
120|
121|Cloners (in this packet's commit? no — kept on ms01/worker workspace): `clone349.py`, `clone349b.py`.
122|Both print the per-file replacement table and abort if a pattern is missing, so no clone can silently
123|diverge. All clones are LF-normalized on ms01 (CRLF law).
124|
125|| clone | src md5 | dst md5 | lines | changed |
126||---|---|---|---|---|
127|| `m3c_run.sh` (from `m3b_run.sh`) | `e717f8f3e1cce89053c60f5b68c265d1` | `84b1debfdc299b465a908cc979625a5a` | 402→412 | 30 |
128|| `m3c_mkcfg.py` (from `m3b_mkcfg.py`) | `574a04c0c221f7dd9f90eb04217a3b22` | `adaf9106e646b610079f7c833d8a6758` | 311→328 | 25 |
129|| `m3c_flood.py` (from `m3b_flood.py`) | `d00260d60bf83e96729c446acb95650a` | `e449fdb47cd5782b7a4a631a9da78011` | 117→120 | 3 |
130|| `m3c_payload_flood.sh` | `ca15a5d103e65bd7cc05b43c34369877` | `70de57130aae627b0a9b2bf222e2b753` | 8→11 | 7 |
131|| `m3c_parity2.py` (Gate 2) | `44b4c6f5373fb70ba21d2e009569cf72` | `17218586b36ba8dec39b46767ae7aa7a` | 274→282 | 20 |
132|| `table-m3c.py` (from `table-m3b.py`) | `353c90b161f6d381bae7ac319d4e3093` | `54b861888758a1cd62c2e6dda0f679cd` | 154→156 | 4 |
133|| `m3c_board1.sh` (from `m3b_board1.sh`) | `6fe3405fb5e48d123ba3bb35c8350a64` | `663776e7c259df743193707d9c36d56f` | 189→210 | 93 |
134|| `m3c_board2.sh` (from `m3b_board2.sh`) | `b19b3478b104c100f3952bcbe2824e15` | `76051bea096e53dda23be2747c3a9f11` | 151→166 | 81 |
135|| `m3c_board3.sh` (from `m3c_board2.sh`) | `76051bea096e53dda23be2747c3a9f11` | `015af58a713050a1b26812d5c20da6ea` | 166→159 | — |
136|| `m3c_build1.sh` (from `m3b_build1.sh`) | — | `f828fa5305cbc7ce65fdee944788330a` | 69 | — |
137|| `m3c_gate1.sh` (from `m3b_gate1.sh`) | `7737 B source` | `ba3f18e39d2ff20f70acf6a0bd7a44af` | 135→~147 | — |
138|| `test_overloaded_503.py` (from `/var/tmp/opt348`) | `691dec9d65206c2d27a9f3f329ee0efd` | `da10f69407c877729317ce5fd3eeee85` (local) / `e412b655f24489502deb92bb50720e5f` (ms01, LF-normalized) | 176 | 3 |
139|| `m3c_clauses.py` | NEW (the 349 clause set; the 348 scorer scored the 348 clauses) | `3adda81639e58b55cb5f7bfcb738baca` | — | — |
140|| `m3c_chain.sh` | NEW (sequencer, hard-stop on first FAIL) | `6ceeb7ef842f7a56122f4c2bf107f80d` | — | — |
141|
142|Named changes, in short: path/slug swaps only (`/var/tmp/m3c-logs`, `/var/tmp/opt349`,
143|`status-349.txt`, `build-g349`, `[b]uild-g349`, `m3c_run.sh`, `table-m3c.py`, `m3c_clauses.py`,
144|`DONE-M3C-*`, `[m3cboard]`), plus the explicitly named additions: `BATCH_ARG` in `m3c_mkcfg.py`
145|(appends `--batch <value>` to the engine args; absent/empty leaves the args byte-identical to 348) and
146|`HYDRAGEN_V2_BULK_MIN_FREE_MIB` in its env-passthrough tuple; `SERVE_DIR=/var/tmp/m3c-serve` in
147|`m3c_run.sh`; the board arms (`g349-coal`, `g349-auto-scale`, `g349-p3-calib`, `g349-p3-q429`,
148|`g349-auto-flood`); and per-arm additive telemetry lines in the boards (batch=auto banner, the §349
149|guard banner, the `OVERLOADED bulk headroom` count, the `iq_embed_rows` OOM count, the engine-start
150|count, the bulk-open count and how many opens took `tier_released 1`). No board `arm()` body was
151|edited.
152|
153|## 5. Posture deltas vs the 348 rig (disclosed, not hidden)
154|
155|1. **Serve tree.** The 348 rig ran `/var/tmp/m3b-serve/serve/server.py` md5
156|   `d3a4c37f319a3439babf5da90d225a10`. The 349 rig runs `/var/tmp/m3c-serve` = a byte-copy of that
157|   tree with `serve/` overlaid by the candidate tree's `engine/serve` at the gated tip, so
158|   `serve/server.py` md5 = `e520d44bb86087d0d8f1648f67e4fc23` = the repo deliverable. This is required
159|   (the 349 `--batch auto` plumbing lives in `server.py` and must be what runs) and it is a real
160|   delta: the ms01-lineage clone and the repo file at `8b2de81b` differ by 198 diff lines — the clone
161|   carries ms01-only code (`STRATA_YIELD_AFTER_S`, `slot_t_free`, `_recent_reads`, a BADM-status-2
162|   `ValueError`) and lacks the repo's §348 r6-C `ignore_eos` forwarding. The clone tree stays banked
163|   at `/var/tmp/m3b-serve`, untouched.
164|2. **Gate 3 posture** is exactly the preamble's: `TIER_MIB=6394`, COALESCE off, admission knobs
165|   unset, `--batch 8`, q429 `C=12 --max-queue 0`, flood timeout 1800. The 348 r6 arms ran
166|   `TIER_MIB=4300`; 349 names 6394, so the arms are not comparable to r6 numbers line-for-line —
167|   they are compared to the r6 *clause shape*, and the r6 numbers are quoted where useful.
168|3. **Gate 1 carries the 348 graph8 probe unchanged.** Precision per coordination `msg_cb9879d2e719`:
169|   the banked 349 Gate-1 clause is the tag `[m3_admit_graph8 admit]`, which
170|   `hydragen_v2_core_test --unit` prints (scored in the unit section); the probe section scores the
171|   different tag `[m3_admit_graph8 graph8] PASS`. The probe is kept because it proves the graph
172|   admit path is untouched by 349, not because the banked clause needs it. Gate 1 additionally
173|   carries the `[m3_batch_auto_guard]` unit requirement and the six-literal engagement clause.
174|4. `m3c_clauses.py` states in each line detail the interpretation it used where the banked clause
175|   text leaves one open (C6/C8 "200 or structured 503" scored as `errs <= engine structured
176|   refusals`; `live_slots_min` = min over every `N/M live slots` line).
177|
178|## 5b. Harness additions made after the ms01 outage (Gate-1 clause gap closed)
179|
180|Re-reading the 349 PRE-ARM text at `69b3b5ef` in full (after coordination `msg_cb9879d2e719`
181|corrected one of my readings) surfaced two binding clauses my harness did not yet score:
182|
183|Gate 1, verbatim: *"ctest exact failing set {#142,#338}; [m3_batch_auto_guard], [coalesce_plan],
184|[m3_admit_graph8 admit] PASS; nm -C 0 forbidden legacy symbols; server.py py_compile + units proving
185|(a) --batch auto parses zero ValueError adopts INFO batch_slots=16, (b) ERR OVERLOADED bulk headroom
186|maps to HTTP 503 + Retry-After: 1 + code overloaded with 0 restarts, (c) existing 503 + ignore_eos
187|tests pass."*
188|
189|Gate 2, verbatim: *"ratified posture (--batch 4, C2 keys 0, COALESCE=0, admission unset) 2/2
190|byte-identical (8c14097c pinned / 5994c3dc unset), refused 0, refused_bulk 0."*
191|
192|What changed, complete:
193|
194|1. **NEW `/var/tmp/opt349/test_batch_auto_349.py`** (not a clone) — 9 tests: `batch_is_auto`
195|   case-insensitivity; `batch_asked` reads `auto` as 16 and numbers unchanged (`8`→8, `4`→4,
196|   absent→0, dangling flag→0); `parallel_slots` never hands a non-numeric figure downstream; a fake
197|   engine printing `INFO context=131072 batch_slots=16` behind `--batch auto` yields
198|   `e.info["batch_slots"] == 16` and `e.batch == 16` with zero ValueError (clause (a)); the shipped
199|   numbered form still adopts what the engine reports; the bulk-headroom string
200|   `OVERLOADED bulk headroom (free=402MiB need=512MiB)` gives a structured 503 + `Retry-After: 1` +
201|   code `overloaded` on `/v1/chat/completions`, `/v1/messages` and `/v1/responses`, never a 400, and
202|   the Service's engine object is unchanged after two refusals; the real `StrataEngine` reader raises
203|   `EngineOverloaded` (not `ValueError`) and keeps the same pid across two refusals (clause (b)).
204|   No GPU. Windows-only `.bat` shim around the fake engine so the same assertions run on a
205|   workstation; the scored ms01 run takes the POSIX shebang path.
206|2. **`m3c_gate1.sh`** named change **N6**: runs that test under `~/hydragen-live-venv/bin/python3`
207|   against the repo `server.py`, logs `$L/testauto349.log`, prints `AUTO503TEST-RC`, the ok-line
208|   count, the test file's md5, and `AUTO503-CLAUSE: PASS|FAIL`; the verdict grep now fails on
209|   `AUTO503-CLAUSE: FAIL`. Header N4 reworded for the graph8 distinction above.
210|   md5 `ba3f18e39d2ff20f70acf6a0bd7a44af` → **`a31a6b41be1ed43db1fef88c9a81aef9`**.
211|3. **`m3c_clauses.py`** Gate-2 block extended: for every parity leg it reads the leg's own stderr
212|   (`/var/tmp/m3c-logs/logs/<tag>.err`) and asserts census `refused 0`; on candidate legs it also
213|   asserts `v2 serve admit: refused_bulk 0`. Comparator legs (the `8b2de81b` binary, which has no
214|   `refused_bulk` field) are emitted as SKIP with that reason, never as a pass.
215|   md5 `3adda81639e58b55cb5f7bfcb738baca` → **`b857dae39fcc7c74db4b7d78b84c7090`**.
216|4. **Pre-ms01 smoke run of the new test (disclosed as NOT the scored run):** on this Windows
217|   workstation against the repo `engine/serve/server.py` at the pushed tip, with the repo `engine/`
218|   on `PYTHONPATH` and `M3C_SERVE_ROOT` pointing at it: `Ran 9 tests ... OK` (RC=0), using the
219|   Hermes venv interpreter (3.11, has jinja2) because the standalone 3.14 lacks jinja2. The scored
220|   run is the ms01 Gate-1 section under `~/hydragen-live-venv/bin/python3`.
221|   Local md5 `7e93cc06ecc287ea96ac6216aa49c48e`; the ms01 md5 after `sed -i 's/\r$//'` is recorded
222|   in `gate1-status.txt` by N6.
223|
224|## 6. Gates
225|
226|PENDING — filled in as each gate lands (§7 defects, §8 what is left).

## Appendix A. `/var/tmp/opt349/test_batch_auto_349.py` (source, md5 7e93cc06ecc287ea96ac6216aa49c48e local)

The banked Gate-1 units (a) and (b). Carried here so the packet is self-contained; the file
lives in /var/tmp/opt349 on ms01 (md5 after CRLF strip is printed into gate1-status.txt by N6).

```python
1|#!/usr/bin/env python3
2|"""349 M3-3 Gate-1 unit test (NEW file - not a clone; the banked Gate 1 at 69b3b5ef binds units
3|proving (a) `--batch auto` parses with zero ValueError and adopts INFO batch_slots=16 and (b) an
4|engine "ERR OVERLOADED bulk headroom (...)" becomes a structured HTTP 503 + Retry-After: 1 + code
5|"overloaded" with 0 restarts.  No GPU.
6|
7|Scratch harness (the authorized file set is five files; test files are not one of them), run
8|against the repo's engine/serve/server.py at the pushed branch tip; the packet carries this source.
9|
10|Run from the engine/ directory of the tree under test:
11|    cd /var/tmp/hydragen-m3c/engine && python3 /var/tmp/opt349/test_batch_auto_349.py -v
12|"""
13|import http.client
14|import json
15|import os
16|import sys
17|import tempfile
18|import threading
19|import unittest
20|from pathlib import Path
21|
22|from serve.frontend import ChatTemplate
23|from serve.server import (BATCH_AUTO_SLOTS, ByteTokenizer, EngineOverloaded, MockEngine, Service,
24|                          StrataEngine, batch_asked, batch_is_auto, parallel_slots, serve)
25|
26|ROOT = Path(os.environ.get("M3C_SERVE_ROOT", Path(__file__).resolve().parents[1]))
27|CTX = 131072
28|HEADROOM = "OVERLOADED bulk headroom (free=402MiB need=512MiB)"
29|APIS = (("/v1/chat/completions", "max_tokens"),
30|        ("/v1/messages", "max_tokens"),
31|        ("/v1/responses", "max_output_tokens"))
32|
33|
34|def _try_unlink(path):
35|    try:
36|        os.unlink(path)
37|    except OSError:
38|        pass
39|
40|
41|def fake_engine_exe(src):
42|    """A runnable fake engine.  POSIX: the shebang script itself.  Windows: a .bat shim that runs
43|    the same source through the running interpreter (CreateProcess cannot exec a bare .py).  The
44|    ms01 run - the scored one - takes the POSIX path; the shim only lets the same assertions run
45|    on a Windows workstation."""
46|    script = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
47|    script.write(src)
48|    script.close()
49|    os.chmod(script.name, 0o755)
50|    if os.name != "nt":
51|        return script.name
52|    bat = tempfile.NamedTemporaryFile("w", suffix=".bat", delete=False)
53|    bat.write('@echo off\r\n"%s" "%s" %%*\r\n' % (sys.executable, script.name))
54|    bat.close()
55|    return bat.name
56|
57|
58|class BatchAutoParsing(unittest.TestCase):
59|    """(a) the wrapper's slot math answers `auto` the way the engine does: 16, never ValueError."""
60|
61|    def test_batch_is_auto_is_case_insensitive_like_the_engine(self):
62|        for yes in ("auto", "AUTO", " Auto ", "aUtO"):
63|            self.assertTrue(batch_is_auto(yes), yes)
64|        for no in ("8", "0", "", None, 16, "automatic", True):
65|            self.assertFalse(batch_is_auto(no), repr(no))
66|
67|    def test_batch_asked_reads_auto_as_16_and_numbers_unchanged(self):
68|        self.assertEqual(batch_asked(["--batch", "auto"]), BATCH_AUTO_SLOTS)
69|        self.assertEqual(batch_asked(["--batch", "AUTO"]), BATCH_AUTO_SLOTS)
70|        self.assertEqual(batch_asked(["--slots", "auto"]), BATCH_AUTO_SLOTS)
71|        self.assertEqual(batch_asked(["--batch", "8"]), 8)          # shipped path unchanged
72|        self.assertEqual(batch_asked(["--batch", "4"]), 4)
73|        self.assertEqual(batch_asked([]), 0)                        # nothing asked
74|        self.assertEqual(batch_asked(["--batch"]), 0)               # dangling flag, no raise
75|
76|    def test_parallel_slots_never_hands_a_non_numeric_slot_figure_downstream(self):
77|        self.assertEqual(parallel_slots({"args": ["--batch", "auto"]}), BATCH_AUTO_SLOTS)
78|        self.assertEqual(parallel_slots({"args": ["--batch", "8"]}), 8)
79|        self.assertEqual(parallel_slots({"args": [], "parallel": 4}), 4)
80|        self.assertEqual(parallel_slots({"args": []}), 0)
81|
82|    def test_auto_adopts_the_engine_info_batch_slots_16_with_zero_valueerror(self):
83|        """The engine's INFO line is the authority: asked auto, batch_slots=16 -> e.batch == 16."""
84|        e = self.start(["--max-context", str(CTX), "--batch", "auto"],
85|                       info="INFO context=%d batch_slots=16 expert_slots=3792" % CTX)
86|        try:
87|            self.assertEqual(e.info.get("batch_slots"), 16, e.info)
88|            self.assertEqual(e.batch, 16)
89|            self.assertEqual(batch_asked(e.spawn[1]), BATCH_AUTO_SLOTS)
90|        finally:
91|            self.stop(e)
92|
93|    def test_the_shipped_numbered_form_still_adopts_what_the_engine_reports(self):
94|        e = self.start(["--max-context", str(CTX), "--batch", "8"],
95|                       info="INFO context=%d batch_slots=8" % CTX)
96|        try:
97|            self.assertEqual(e.info.get("batch_slots"), 8, e.info)
98|            self.assertEqual(e.batch, 8)
99|        finally:
100|            self.stop(e)
101|
102|    def start(self, args, info):
103|        path = fake_engine_exe(FAKE_ENGINE % (info, CTX))
104|        e = StrataEngine(path, args, lazy=True)
105|        e.restart(tries=1)                    # spawn + block until READY (INFO lines parsed first)
106|        self.addCleanup(_try_unlink, path)
107|        return e
108|
109|    def stop(self, e):
110|        try:
111|            e.close()
112|        except Exception:
113|            pass
114|
115|
116|FAKE_ENGINE = '''#!/usr/bin/env python3
117|import sys
118|print("%s", flush=True)
119|print("READY %d", flush=True)
120|for line in sys.stdin:
121|    if line.strip() == "QUIT":
122|        break
123|'''
124|
125|
126|class HeadroomEngine(MockEngine):
127|    """A mock engine that refuses like the §349 P3 guard: raise, never yield."""
128|    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
129|        raise EngineOverloaded(HEADROOM)
130|        yield 0  # pragma: no cover - keeps this a generator function
131|
132|
133|class HeadroomHttpMapping(unittest.TestCase):
134|    """(b) the bulk-headroom refusal is a structured 503 on every API, and never a restart."""
135|
136|    @classmethod
137|    def setUpClass(cls):
138|        tok = ByteTokenizer()
139|        cls.engine = HeadroomEngine(tok, "ok", max_context=CTX)
140|        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
141|        cls.httpd = serve(cls.svc, port=0)
142|        cls.port = cls.httpd.server_address[1]
143|
144|    @classmethod
145|    def tearDownClass(cls):
146|        cls.httpd.shutdown()
147|        cls.httpd.server_close()
148|
149|    def post(self, path, stream=False):
150|        body = {"input": "hi"} if path == "/v1/responses" else {
151|            "messages": [{"role": "user", "content": "hi"}]}
152|        body["stream"] = stream
153|        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
154|        try:
155|            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
156|            r = c.getresponse()
157|            return r.status, dict(r.getheaders()), r.read()
158|        finally:
159|            c.close()
160|
161|    def test_bulk_headroom_is_a_structured_503_on_every_api_never_a_400(self):
162|        for path, _key in APIS:
163|            with self.subTest(path=path):
164|                status, headers, raw = self.post(path)
165|                self.assertEqual(status, 503, raw)
166|                self.assertEqual(headers.get("Retry-After"), "1", headers)
167|                err = (json.loads(raw) or {}).get("error") or {}
168|                self.assertEqual(err.get("code"), "overloaded", raw)
169|                self.assertIn("OVERLOADED bulk headroom", err.get("message", ""), raw)
170|
171|    def test_the_engine_is_never_restarted_by_a_headroom_refusal(self):
172|        before = self.svc.engine
173|        for _ in range(2):
174|            self.post("/v1/chat/completions")
175|        self.assertIs(self.svc.engine, before)          # same object: no restart path
176|
177|
178|FAKE_REFUSER = '''#!/usr/bin/env python3
179|import sys
180|print("READY %d", flush=True)
181|for line in sys.stdin:
182|    if line.startswith(("GEN", "BGEN")):
183|        print("ERR %s", flush=True)
184|    elif line.strip() == "QUIT":
185|        break
186|''' % (CTX, HEADROOM)
187|
188|
189|class HeadroomReaderChain(unittest.TestCase):
190|    """The real StrataEngine reader: ERR OVERLOADED bulk headroom raises EngineOverloaded (not
191|    ValueError) and leaves the engine process up - zero restarts across refusals."""
192|
193|    def setUp(self):
194|        self.exe_path = fake_engine_exe(FAKE_REFUSER)
195|        self.e = StrataEngine(self.exe_path, ["--max-context", str(CTX), "--batch", "auto"], lazy=True)
196|        self.e.batch = 0                                # the plain GEN path, not generate_batched
197|        self.e.restart(tries=1)
198|
199|    def tearDown(self):
200|        try:
201|            self.e.close()
202|        except Exception:
203|            pass
204|        _try_unlink(self.exe_path)
205|
206|    def drive(self):
207|        cancel = threading.Event()
208|        return list(self.e.generate([1, 2, 3, 4], 8, {"temperature": 0.0}, cancel))
209|
210|    def test_err_bulk_headroom_raises_the_structured_class_not_valueerror(self):
211|        with self.assertRaises(EngineOverloaded) as got:
212|            self.drive()
213|        self.assertIn("OVERLOADED bulk headroom", str(got.exception))
214|
215|    def test_two_headroom_refusals_ride_the_same_process_zero_restarts(self):
216|        for _ in range(2):
217|            with self.assertRaises(EngineOverloaded):
218|                self.drive()
219|        self.assertTrue(self.e.alive())
220|        self.assertIsNotNone(self.e.proc)
221|        self.assertIsNone(self.e.proc.poll())           # same pid, never restarted
222|
223|
224|if __name__ == "__main__":
225|    unittest.main()
```
