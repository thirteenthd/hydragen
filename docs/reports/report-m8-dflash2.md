# M8 Card 2 — DFlash2 S1–S4, offline implementation (dispatch 372)

Branch `feat/m8-dflash2-v020-372` @ base `664e667f` (main tip at dispatch, §474 owner flip).
Worktrees: Windows `C:/DevOps/HydraGen/m8`, ms01 `/var/tmp/hydragen-m8`.
Architect GO msg_27b83ed5f5b6 (pre-registration §523, refinements §524). OFFLINE ONLY:
implementation + unit tests + Windows suites + ms01 BUILD-ONLY. Zero GPU serve/bench arms.
Branch code tip: `e4d693f5` (this report commit sits on top as the branch tip).
No merges, no tags, no main touches; branch pushed only.

## 1. Clause table (per deliverable)

| # | Deliverable | Status | Evidence |
|---|---|---|---|
| D0 | S1 bug fix FIRST, standalone | DONE | `53d97856` — see §2. Standalone `[Engine]` commit, first on the branch. |
| D1 | `HG_M8_COMMIT_GRAPH` / `HG_M8_LOOKAHEAD_KV` / `HG_M8_SPECPILOT_SOLO`, default OFF | DONE | `hg_env.hpp` +13 lines, `hg_env_bool` law (set-and-not-`0` = ON). All three paths gated; OFF posture keeps shipped code verbatim (§6). |
| D2 | S2 graphed commit_speculative | DONE (shape amended by evidence — see §3) | `composition.cpp`: one CUDA graph per `spec_k` (k=1..8) capturing the GDN commit launch list, replayed only for the row-0 (solo) shape; capture/instantiate/launch failure falls back to the identical eager list. `Stats::spec_commit_graph_replays` counter. Weight-lookup memos (`gdn_norm_w_`, `qsa_knorm_w_`) kill the per-step `"blk."` string builds + hash lookups. Mapped-pinned async n_keep REJECTED by measurement (§3) — shipped synchronous 4-byte upload kept. |
| D3 | S3 lookahead KV page across the 64-token edge | DONE | `hydragen_serve.cpp`: `Slot::la` + `la_edge`, `claim_lookahead` (one page per QSA group, rides `held_new`), `promote_lookahead` (seal + key through `seal_page`, §352 slot_gen law intact), adoption at the two window builders, the three page-edge caps gated by `!hg_m8_lookahead_kv_on()`, `end_slot` bare release of unadopted `la` (leak==0 graded by unit arm). Claim trigger `into + kd + 1 > page_tokens` = exactly the set of windows the shipped cap clamped. |
| D4 | S4 solo SPECPILOT re-seed | DONE | `sp_W_solo[1..6]` re-seeded to the banked post-§346 table (§4) under the lever; T=7/8 stay at the shipped seed verbatim. `sp_solo_sample_ok()` posture gate: a single-class window inside a multi-slot wave feeds NEITHER curve (skip-the-fold, `sp_W_multi` untouched). |
| D5 | S1 `--draft-vocab` exposure, no default flip | ALREADY EXPOSED + now safe | The flag exists at `664e667f`: parsed at `hydragen_serve.cpp:274` (`--draft-vocab`, legacy `--mtp-draft-vocab`), wired at `:4508-4510` to `E.draft_vocab_head` + `bind_vocab`, echoed in the draft banner (`vocab`/`native`). It was live-broken by the D0 use-after-free; D0 is what makes the exposure usable. No default flip (decision rule is a live-arm question, §524 verbatim). |
| D6 | `[m8 s2_commit_graph]` + `[m8 s3_lookahead_kv]` unit arms | DONE, PASSING on ms01 | `hydragen_v2_core_test.cpp` +363 lines. s2: per-`spec_k` capture, node/edge/arg census asserted (not printed — raw pointers broke run-to-run identity), eager arm + full-reset eager control + two graph replays, all graded `memcmp` 0 for every `n_keep=1..spec_k` (36 widths). s3: claim-lookahead, bitwise-contiguous rows across the 64-token edge, seal+adopt keying + dedup-findable, `end_slot`-law release sweep, leak==0. ms01: `ok m8 s2_commit_graph: ... all 36 rollback widths ... memcmp 0`; `ok m8 s3_lookahead_kv: ... leak == 0 at close`; full battery `== unit: PASS (0 failures) ==`. |
| D7 | residue sweep | DONE | `composition.cpp` banner `hydragen v2 pool:` → `hydragen pool:` (ungated user-visible string — disclosed); comment-only `hydragen_v2_serve.cpp` citations → `hydragen_serve.cpp` in `composition.cpp`/`composition.hpp`/`dflash2_drafter.hpp`. bulk_prefill.cpp / core_test / v2_kernels comments untouched (M9-A). Suite-side references to the old banner: 0 in `engine/serve`, 0 in `engine/tests` (10 in `bench/` — out of this dispatch's suites). |

## 2. S1 bug-fix note (D0, standalone `53d97856`)

`dflash2_drafter.cpp:337` executed `cudaFree(dv);` immediately before `dvocab_ = dv;` (:338).
The freed buffer was then read live by `sk::df2_topk(..., dvocab_, ...)` (:473) and the draft-head
matmul path, and `close()`/dtor (`if (dvocab_) cudaFree(dvocab_);`) double-freed it. Architect-flagged,
coordinator-confirmed at `664e667f` via independent `git show`. Fix: the stray free deleted; `dv` is
freed only on the error-unwind path or via `~Dflash2Drafter`. One-line semantic change, committed
standalone before any lever work, per §524 mandate.

## 3. S2 — the CUDA-graph ordering finding (drives the shipped shape)

The pre-registered S2 shape was "mapped-pinned/async n_keep + one 108-node graph per spec_k".
The kernel-pass graph is implemented and graded bit-exact, but the async n_keep write was
DISPROVEN on this stack (ms01, driver + CUDA 13.1) by a 14-cycle bit-exact diagnosis
(`/var/tmp/m8-logs/unit-m8c-dbg*.txt`):

- dbg9 A/B: a same-stream `cudaMemcpyAsync` enqueued just before `cudaGraphLaunch` does NOT order
  before the graph's kernel nodes — the step kernel read a garbage `*keep_dev` and scribbled the
  whole recurrent state (ndiff = 786432 = the full `S*h_v*S` footprint). A synchronous upload made
  the replay bit-identical to eager.
- dbg12: capturing the H2D copy as a graph memcpy node does not fix it either — node census showed
  3 nodes / 2 correct edges, the mirror value verified landed in `keepB`, yet the step kernel still
  read the stale value. The copy node completes, but not before the dependent kernel reads it.
- dbg11 law: `cudaGraphInstantiate` can leave a sticky `cudaErrorInvalidValue` even on success;
  every capture path clears it (`(void) cudaGetLastError();`) so the next launcher's `check()` sees
  only its own result. (This produced a phantom "invalid argument" during the hunt.)

Final S2 shape (commit `b7014a4c`): the shipped SYNCHRONOUS 4-byte upload runs on both paths (the
copy is not the cost; the ~108 launches are), and the graph covers the kernel pass only. The pinned
mirror member stays declared, never allocated (freed defensively). Lever OFF = shipped path
byte-identical. The ordering hazard is reported for the record: any future design that feeds graph
kernels through an async H2D mirror on this stack is unsafe as written.

Unit-arm grade (ms01, locked, `env -i`): eager arm, full-reset eager control, and TWO replays of the
same exec agree at `memcmp` 0 for all 36 rollback widths — conv history, recurrent state, kept y
rows. The earlier eager-vs-eager "control failure" (dbg13) was the control's own partial reset (it
skipped the convA/keepA re-uploads); with a full reset the kernels are deterministic.

## 4. S4 — banked `sp_W_solo` table

| T | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| shipped seed (§344-era c1graph) | 19.5 | 26.0 | 32.2 | 38.4 | 44.5 | 52.2 | 60.5 | 69.0 |
| M8 re-seed (post-§346 Top-64, lever ON) | 17.0 | 23.5 | 30.5 | 43.5 | 42.5 | 49.5 | 60.5 (unchanged) | 69.0 (unchanged) |

Source: the §523/§524 pre-registered table (task text verbatim `~17.0/23.5/30.5/43.5/42.5/49.5 ms`).
Corroboration in-repo: `docs/reports/report-m4d1.md` §13 sweep, g346b columns — T=1 gpu 17.24 ms/win
(FRAC=0.0), T=4 gpu 43.92 ms/win (FRAC=0.20) — same magnitude and shape. No post-§346 measurement
exists at T=7/8, so those seeds stay at the shipped values verbatim (trim commit `e4d693f5`); the EWMA
adapts them live. The T=5 < T=4 dip is in the banked table as given.

## 5. Bars

### Bar 1 — Windows build + suites at failure-set parity vs `664e667f` control: PASS
- Build: `build-m8-rel.cmd` (Ninja, `/W4`, `STRATA_WERROR=OFF`, full §519 flag set) → `BUILD OK`.
- Base control: worktree `C:/DevOps/HydraGen/m8-base` @ `664e667f`, same commands.
- serve suite (`py -3.12 -m unittest discover -s serve -t .`): branch `Ran 1550, failures=4,
  errors=6, skipped=39` == base. Named FAIL/ERROR set: 10 vs 10, NEW=[], GONE=[].
- terminal suite (`py -3.12 -m pytest tests/terminal -q --continue-on-collection-errors`): branch
  `9 failed, 2923 passed, 90 skipped, 27 errors, 438 subtests` == base. Named FAILED/ERROR set:
  36 vs 36, NEW=[], GONE=[].
- Runs: pass1 (tip `51a17557`), pass2 (tip `2c949360`), pass3 (FINAL tip `e4d693f5`) — all three at
  parity. pass3 (final-tip exes): serve `Ran 1550 in 722.685s, failures=4, errors=6, skipped=39`,
  named set 10/10 NEW=[] GONE=[]; terminal `9 failed, 2923 passed, 90 skipped, 27 errors,
  438 subtests in 1652.96s`, named set 36/36 NEW=[] GONE=[].
- Warning gate: full-build log 30 warnings, 13 in `hydragen_v2_core_test.cpp` — identical set to the
  `build-m9s-win.log` control (703 total, same 13 in that TU); ZERO warnings in every M8 engine TU.
  The one warning my census introduced (C4389 `gridDim.x` vs `int`) was fixed at `2c949360`, not
  suppressed. No global `/wd` anywhere.
- Clean sheet: `dumpbin /dependents` on both exes — zero `strata_engine`, zero `nvcuda` imports
  (CUDA driver via runtime `LoadLibraryA("nvcuda.dll")` only). Marker scan
  `drafting.engine_form(hydragen_serve.exe)` → `hydragen-v2` without launching.

### Bar 2 — ms01 BUILD-ONLY + G1: PASS
- Boot pin `ea653ca2-4f60-4d21-9244-87ba70c4d001` verified at every driver start (hard stop on
  mismatch). `bench.lock` taken/released by the drivers; clamp law untouched (no `-pl`/`-lgc`).
- H0 identity build @ `664e667f` in `/var/tmp/hydragen-m8/build-m8-tests`; branch build in
  `build-m8c-tests`. §519 flag set, nvcc cuda-13.1, Ninja.
- G1 (`tools/gate1_run.sh --build-dir build-m8c-tests --base-ref 664e667f`) at final tip `e4d693f5`:
  **`GATE1 PASS: partition gpu^cpu=280, failing set exactly {cuda_spill_guard ple_parity}`, RC=0.**
  passA rc=8 44s (fast path), passB rc=8 75s, total 119s. (An earlier G1 run failed wholesale
  because the driver had built only two targets in `build-m8c-tests` — missing ctest executables,
  not test failures; fixed by a full `ninja` and re-run.)
- ms01 md5 bank (H0 vs branch) in §7.

### Bar 3 — toggle-off identity: PASS
`--unit` on H0 and branch binaries, `env -i` (no `HG_M8_*` can leak), twice each, under bench.lock:
- H0 run-to-run noise floor: 0 diff lines. Branch run-to-run noise floor: 0 diff lines.
- H0 vs branch raw diff: 6 lines = exactly the two NEW arms (header + census + OK line each).
- Branch log with the two new arms stripped vs H0: **0 diff lines** — every shared-battery line,
  including the `== unit: PASS (0 failures) ==` verdict, is bit-identical.

### Bar 4 — this report: DONE.

## 6. Default-off byte-identity reasoning (per lever)

- `HG_M8_COMMIT_GRAPH` OFF: `commit_speculative` runs the shipped synchronous upload + the shipped
  eager launch list; no graph capture, no allocation (`keep_host` never allocated,
  `spec_snap_bytes` formula unchanged: `pb + ib + sizeof(int32_t)`). Memos return identical pointers
  (dense weight table immutable after `open`) — host work only, never bytes.
- `HG_M8_LOOKAHEAD_KV` OFF: `r.la` always empty (`push_tables` loop is a no-op), all three cap sites
  keep shipped arithmetic verbatim, no claim/promote/adoption site runs, `end_slot` loop is a no-op.
- `HG_M8_SPECPILOT_SOLO` OFF: no re-seed (shipped seed array untouched), `sp_solo_sample_ok()`
  returns true so both fold sites behave exactly as shipped.
- D7 banner rename is NOT lever-gated (disclosed): a user-visible stderr string changed unconditionally.
  Zero references in the serve/terminal suites; 10 in `bench/` (out of scope, M9-A territory).

## 7. Artifact banks

Windows exes (`C:/DevOps/HydraGen/build-m8-win-rel`, tip `e4d693f5`):
- `hydragen_serve.exe` 54,390,784 B md5 `e89d3301252dbc327033bb19809332e5` sha256 `c70f032da395030f2a1f7074d562404b6913bb5804deabc4cecd30b816414a49`
- `hydragen_v2_core_test.exe` 54,769,152 B md5 `aa3223c49da3c5f435d482cfea63b1ed` sha256 `32bb694e05b31ceccbd5fc58e74c0e4ce7a5bdc5530bede88030e183f672335a`

ms01 (`/var/tmp/hydragen-m8`, H0 = `build-m8-tests` @ `664e667f`, branch = `build-m8c-tests`):
- H0 `hydragen_serve` 43,073,672 B md5 `2182efffe64bb8e453d9399ba8387011` sha256 `5282b6aa60dee6a23839df7dece7f53f50fd1a6a69377f00f5f04e3b2cfe34b7`
- H0 `hydragen_v2_core_test` 43,597,768 B md5 `bc177602c6b3ad246bde93fc860cfc93` sha256 `7ab5e8ac729522c5bf3f526b65a10e0911e2a06f0f4a826160593d09227e24b6`
- branch `hydragen_serve` (tip `e4d693f5`) 43,077,824 B md5 `9fa94ed044d9fdfd5a1650664afd18b9` sha256 `95bf714b80184253bcaf6489d0ab2ed0974fbabf113bcbafe002c33562902829`
- branch `hydragen_v2_core_test` 43,626,672 B md5 `4d1c81e9ca87bf892853f5dff0cd9795` sha256 `9f21b193abf1cbed0602cbc34ad292884755e2544c3570371c65c4624b461469`
  (the S4 trim touches `hydragen_serve.cpp` only, so the branch test-exe md5 is stable from `2c949360` forward)

Blob hashes (`git hash-object`, tip `e4d693f5`; CRLF law — Windows tree vs LF rig checkout differ by blob, not by content):
- `hg_env.hpp` `b94530e652cac8807c49a1632d195d44a31be745`
- `composition.hpp` `729e3d9ec0c46b4647c7b2d32db4a5cecd0b0d53`
- `dflash2_drafter.hpp` `4326da7f52d565f04dd30c3cc5acd96062b652df`
- `composition.cpp` `ed38bcf379f6ea8601facf64ff93722bd81cbcab`
- `hydragen_serve.cpp` `2c1e50293bef7640b19dbf5190f78bf2a3ff45ad`
- `dflash2_drafter.cpp` `de03ddff2cb253e1537d5888154116fb32bacdd6`
- `hydragen_v2_core_test.cpp` `69ff92625bbc98e6f88beac874b188f20684dedf`

## 8. Files modified + commit list

7 files, +670/−45 (`git diff --stat 664e667f..e4d693f5`):
`engine/include/hydragen/{hg_env.hpp +13, composition.hpp ±21, dflash2_drafter.hpp ±2}`,
`engine/src/hydragen/{composition.cpp +136/-, hydragen_serve.cpp +177/-, dflash2_drafter.cpp ±3, hydragen_v2_core_test.cpp +363}`.
No file outside the Architect-authorized set was touched; `serve/server.py`, `bulk_prefill.cpp`,
kernels, bench harness, `docs/CHANGES.md` untouched.

Commits (oldest first):
1. `53d97856` [Engine] D0 S1 use-after-free fix
2. `00eb9e47` [Engine] S2/S3/S4 + D7 levers
3. `13fb9d6b` [Tests] D6 unit arms
4. `51a17557` [Engine] fixup: repair a lambda header mangled during patching (first compile caught it; no semantic change)
5. `41263080` [Tests] D6 fixup: eager-vs-eager control + graph census + S3 dedup-holder release
6. `b7014a4c` [Engine] S2 fixup: shipped synchronous upload (dbg9/dbg12 evidence, §3)
7. `2c949360` [Tests] D6 fixup: C4389 cleared, crash-hunt markers dropped
8. `e4d693f5` [Engine] S4 trim: re-seed T=1..6 only
9. `[Docs]` this report (tip after push; the eight commits above are the code history)

History note (disclosed): commit 5 was amended six times and force-pushed during the S2 bug hunt
(feature branch only, never merged; the branch kept exactly its purpose-tagged shape). Commits 5–7
carry test-TU diagnostics; commit 6 is the engine-side S2 shape decision.

Final-tip re-runs (after `e4d693f5`, serve-TU-only change): ms01 close3 — full ninja RC=0, md5 bank
re-taken, `GATE1 PASS ... RC=0`, identity x2 (noise 0/0, stripped diff 0) — and Windows suite pass3
(serve + terminal, both NEW=[] GONE=[]) — ALL GREEN at the final tip.

## 9. What is NOT claimed

- No live-arm measurement of any kind (offline dispatch; the S2/S3/S4 serve paths have never run in
  a live serve — the unit arms grade the kernel-level and pool-level premises only).
- The `spec_commit_graph_replays` counter has no consumer yet (live arms read it).
- S1 default-ON decision deferred per §524 rule (C1 lift >= +3 pct AND C4 refusals delta == 0 AND
  VRAM headroom >= 150 MiB at C=4) — live-arm question.
- The §346 table numbers rest on the pre-registered §523/§524 record plus in-repo corroboration
  (§4); no fresh post-§346 T-curve log was found on ms01 in the targeted hunt (~14 probes).
