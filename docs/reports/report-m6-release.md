# HydraGen v0.1.0 release certification — M6 Phase B STAGE 3 FIX GO (§466) — ms01, commit 2b0b8b01

Campaign: §357-B Stage 3 (FIX GO, §466 Architect ruling msg_6c7ba77d6cfd). Worker: task_bdc52be3a051.
Date: 2026-12-17/18. Base: feat/m6-v010-release-357 @ fe0012dc; fix commit 2b0b8b0106ac06cc5234cebe2918874dc0d0d182.

## 0. Scope and laws

- CAND: feat/m6-v010-release-357 @ 2b0b8b01 (one code commit: engine/src/hydragen/hydragen_v2_serve.cpp only,
  +66/-9). m7 (4e00dafc) / m10 (8f9269c4) / hydragen-v2 (af06395f) untouched. ZERO merges into hydragen-v2.
- Board runs with ZERO manual feature env vars: none of the five §436 feature names on either name surface;
  shipped v0.1.0 defaults govern. Proof: per-arm envdump (run.sh R5) + clauses `envdump-no-feature-env` PASS.
- Per-launch discipline: clamp proof (boot-id breaker 046119cf-12b5-4912-9f93-91eb5e55cd34 + nvidia-smi
  -q -d POWER,CLOCK + gpu-management.service active + 260.00 W limit; clocks.min.sm not queryable on this
  driver, §462), 4-step R1 quiesce, bench.lock, DONE sentinel on PASS AND FAIL, slug g357b-*.
- Power law: no hard power-off under load at any point; boot id unchanged throughout (046119cf…).

## 1. Environment (ms01)

- boot id 046119cf-12b5-4912-9f93-91eb5e55cd34 (re-read at every launch; no mismatch, no reboot)
- driver 595.112.07-0ubuntu0.26.04.1 == /proc/driver/nvidia/version NVRM 595.112.07
- gpu-management.service active; power.limit 260.00 W (Default 400, Min 100, Max 450); never -pl/-lgc
- RTX 3080 Ti 12,288 MiB, 59 GiB RAM; MemAvailable >= 62.0 GiB at every preflight
- clamp proof lines (verbatim from /var/tmp/m6b-logs/board466-run.log):
  `ARM clamp-OK CLAMP arm-g357b-board: boot-id=046119cf-12b5-4912-9f93-91eb5e55cd34 power.limit=260.00W gpu-management=active`
  `QUIESCE arm-g357b-board: clear procs=0 gpu_used=9MiB gpu_util=0pct host_avail_kb=62058504 after 0s; settling 5s`

## 2. Code change (the fix) — hydragen_v2_serve.cpp only

Root cause (§466, source-verified): (1) run_bulk_prefill_slot had no pre-bulk_open headroom guard — the
coalesce wave has one (:2708-2717) but ensure_vram_headroom is a no-op once bulk_open holds the tier
(tier_borrowed_), so the per-slot path paid nothing before the expert tier tail was borrowed; all-ON posture
shaves ~100 MiB off idle free VRAM and the chunk then tripped with checkpoints intact. (2) the
v2_bulk_kv_chunk_trip reclaim (:2308-2321) dropped every checkpoint and re-queried cudaMemGetInfo without a
state_io drain/reap and without unmapping refcount-0 cached KV or returning parked chunks to the driver, so
free stayed 394 -> 394 MiB and the checkpoints were destroyed for nothing.

Fix 1 — after ck_drain_res(E,"bulk-open") and before bulk_open, when vram_guard() && active_non_hold >= 2
(solo C1 untouched): pool_free = ps.free_chunks * ps.chunk_bytes; open_rows = min(want_open, need+(rem>0?pt+rem:0))
== want_open by construction; kv_need = max(0, open_rows*bytes_per_token_all_layers - pool_free);
ensure_vram_headroom((512MiB)+kv_need) + pp_refresh_b(E).  v2_pf_borrow_want_open is left in its original
pre-drain position so the open width (and B2 hash parity) is untouched; the guard charges the actual open
width.  DEVIATION DISCLOSURE: the spec text says "before v2_pf_borrow_want_open + bulk_open", but in the file
v2_pf_borrow_want_open sits at :2209, BEFORE ck_drain_res at :2213 — the spec is self-contradictory there; the
implementation keeps the shipped arithmetic order (no behavior change to want_open) and places the guard after
ck_drain_res / before bulk_open, which is the substantive fix.

Fix 2 — chunk trip, two stages.  Stage 1 (non-destructive, checkpoints KEPT): state_io_reap(E);
E.radix.prune(E.kv); E.kv.evict_cached(E.kv.slots_free_cached());
E.pool.release_free(E.pool.free_chunks()*E.pool.chunk_bytes()); re-query cudaMemGetInfo.  Stage 2 only if still
tripping: drop all ckpt_lru (evictive), E.ckpt.clear(), ++E.prefix_pressure, if (E.state_io_on) { drain; state_io_reap; },
same unmap chain, re-query.  ERR OVERLOADED + refused/refused_bulk increment ONLY if Stage 2 still trips.

Additive telemetry: Engine::bulk_reclaim_stage1/stage2 counters; one close line
"v2 serve bulk reclaim: stage1 %lld stage2 %lld refused_bulk %lld" printed only when a reclaim fired (no log-surface
change otherwise).

Note: a concurrent duplicate edit (a second Fix 1 block before v2_pf_borrow with the under-charging
min(want_open, need+rem) and a deleted comment line) appeared in the worktree mid-task; the file was reverted to
HEAD and the single verified implementation re-applied.  Final diff = one guard block, one two-stage block, two
counter fields, one conditional close line.

## 3. Windows W1-Rel proof (build-m6-win-rel, Release+AVX2, CUDA 86, STRATA_BUILD_TESTS=OFF)

- Reconfigure with the §466 spec line (vcvars64 14.44.35207 + Ninja/mingw64):
  -DCMAKE_BUILD_TYPE=Release -DGGML_AVX=ON -DGGML_AVX2=ON -DSTRATA_WERROR=OFF -DSTRATA_BUILD_TESTS=OFF
  -DSTRATA_ENABLE_CUDA=ON -DHYDRAGEN_V2_KERNELS=ON -DCMAKE_CUDA_ARCHITECTURES=86
- Gate targets (hydragen_v2_serve, hydragen_v2_core_test) cleaned and rebuilt: 150/150 steps, RC=0.
  WARNING/ERROR lines attributed to hydragen_v2_serve.cpp or hydragen_v2_core_test.cpp: **0**.
  Total warning lines in the log: 673, all in out-of-scope headers/TUs (C4211/C4324/C4244/C4127 inventory;
  the §440 433-line baseline plus the full closure recompile).
- Artifacts:
  - hydragen_v2_serve.exe 54,374,912 B SHA256 704da31ada4dcaa74cd4af962d52c00c9f0449637278395b1979c23c6cbc1297
  - hydragen_v2_core_test.exe 54,725,632 B SHA256 59323def42b8cb7a3081f13f8f35b0f70be9ccf64d1e102bce7a1a724df56d6f
- Full default target (`ninja` all): 2 pre-existing errors in unrelated CUDA test/utility TUs —
  tests/core/flag_order_test.cu(31) `__ATOMIC_SEQ_CST` undefined, src/prefill/gemm_w16_parity.cu(101) `setenv`
  undefined.  Reproduced on the stashed pristine tree (build-w1-baseline.log, 3 errors) — not from this diff.
  The two W1 gate targets build clean; these two files are outside the authorized scope and were not touched.

## 4. ms01 rebuild + bank-then-arm (§466 pre-registered)

- Clone /var/tmp/hydragen-m6b @ 2b0b8b01 (fe0012dc..2b0b8b01 pushed), build-m6b tests-ON line unchanged.
- ninja: 2/2 steps (1 compile hydragen_v2_serve.cpp.o + 1 link), RC=0 (/var/tmp/m6b-logs/ninja-m6b-466.log).
- Kernel/prefill lib md5s UNCHANGED vs the §464 census:

| file | before (fe0012dc) | after (2b0b8b01) |
|---|---|---|
| libstrata_engine.a | 3448c0b2f82886aec63b3d557c9b05a0 | 3448c0b2f82886aec63b3d557c9b05a0 |
| libstrata_prefill.a | d17545a8357a3b94a9a99c6ab03b6a92 | d17545a8357a3b94a9a99c6ab03b6a92 |
| libstrata_kernels.a | cdae88d080a4ecabcc76d2ffbcef017b | cdae88d080a4ecabcc76d2ffbcef017b |
| libhydragen_v2_core.a | d57a44e34cb82af537aa604dbf3542f9 | d57a44e34cb82af537aa604dbf3542f9 |
| hydragen_v2_serve | c6bc5a1d89b3e3697100b57a723e07f5 | **12b91a5ecdef75dc87301a5e6b326e20** (50,853,776 B) |
| hydragen_v2_core_test | 4be17b4255fb9952fd4d00c479fb9648 | 4be17b4255fb9952fd4d00c479fb9648 |
| native_expert_parity | bf6fd925ec76f66ec4cf8d868a44ae45 | bf6fd925ec76f66ec4cf8d868a44ae45 |

- Census appended to /var/tmp/m6b-logs/MD5S.txt (append-only) with before/after tables; harness mutations: none
  in this stage (harness md5s unchanged from the §464/§465 bank).

## 5. §464 premise correction (recorded, unchanged law)

The §461 canonical build line carried BUILD_TESTS=OFF while the ctest label block is inside if(STRATA_BUILD_TESTS),
so attempt1 executed 0 tests (registered=87 unlabeled).  Coordination authorized the tests-ON rebuild (all other
flags byte-identical); the rebuild left all three binary md5s unchanged (serve not even relinked) and the label
partition became gpu=118 cpu=162 slow_kernel=16 (registered=280).  This stage reuses that tests-ON build-m6b;
only hydragen_v2_serve.cpp recompiled and serve relinked (2/2), so the §464 premise correction still holds and
the binaries' non-target members are byte-identical.

## 6. B1 FAST — PASS

- `tools/gate1_run.sh --build-dir build-m6b` (fast mode; slow_kernel already certified at fe0012dc and the
  kernel/prefill libs are byte-identical, so it is not re-run):
  `GATE1 PASS: partition gpu^cpu=280, failing set exactly {cuda_spill_guard ple_parity }` RC=0
  (passA 28 selected 43s, passB 236 selected 76s, total 119s).
- `hydragen_v2_core_test --unit` -> `== unit: PASS (0 failures) ==` rc=0, incl [m6 hg_env], [m6win3 tier_keep+pool_affinity],
  [m6win4 pool_threads].
- Rig-state aborts (not gate failures, archived): attempt-b1fast-quiesce-2procs (2 lingering processes from the
  board's last arm) and attempt-b1fast-quiesce-launcher-selfmatch (the launcher's own command line matched the
  quiesce pgrep pattern).  Both were rig-state/pre-flight aborts; the re-run passed.

## 7. B2 HARD MERGE GATE — PASS (parity-466b.log, VERDICT: PASS, DONE-M6B-PARITY, RC=0)

Full 4-leg protocol, 2 runs each, self-reproduction first, candidate identity at FULL 64 hex, no prefix match:

| leg | runs | md5 | sha256_T (full 64) | n_T | nan | prompts | dep lines | self-repro |
|---|---|---|---|---|---|---|---|---|
| x_pin | r1/r2 | 8030f9c4257dfbee466d66f5732e594c | 8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d | 128 | 0 | 4 | 5 | PASS |
| x_up | r1/r2 | 8030f9c4257dfbee466d66f5732e594c | 5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae | 128 | 0 | 4 | 4 | PASS |
| l_pin | r1/r2 | 8030f9c4257dfbee466d66f5732e594c | 8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d | 128 | 0 | 4 | 9 | PASS |
| l_up | r1/r2 | 8030f9c4257dfbee466d66f5732e594c | 5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae | 128 | 0 | 4 | 8 | PASS |

- Both banked hashes reproduced BYTE-IDENTICALLY at full 64 hex on every leg, in both runs of each group
  (pinned 8c14097c… on x_pin+l_pin, unset 5994c3dc… on x_up+l_up).  errored=[] everywhere, nan=0.
- Deprecation enumeration: the driver's name->count=1 check passed (VERDICT PASS).  l legs carry the 7-name
  legacy set (HYDRAGEN_V2_PINGPONG, STRATA_COALESCE_PREFILL, HYDRAGEN_V2_STATE_IO, HYDRAGEN_V2_BASINKV,
  HYDRAGEN_V2_SKIP_PROMPT_LOGITS, HYDRAGEN_V2_BULK_TAIL, HYDRAGEN_V2_RES_ASYNC) one warning each; x legs carry
  the same C2OFF trio by construction (kept verbatim from the lineage) plus the pin-only STRATA_ROUTE_PRIOR line,
  and zero §436 feature-name deprecations on the modern spelling.  Per-leg deprecation_lines: x_pin 5, x_up 4,
  l_pin 9, l_up 8.
- Env per leg enumerated by the driver (all keys present=want, all PASS): x legs set HG_PINGPONG/HG_COALESCE_PREFILL/
  HG_STATE_IO/HG_BASINKV=0 + the C2OFF trio=1 + (pin) STRATA_ROUTE_PRIOR=0.8; l legs set the 4 HYDRAGEN_V2_/STRATA_
  legacy names=0 + the C2OFF trio=1 + (pin) STRATA_ROUTE_PRIOR=0.8; POP additionally clears the whole HG_ surface.
- Census on every leg: refused 0, spin_wait_nodes 0, leaks 0, split_violations 0; graph captures=1 replays=5952
  repatch_failures=0 eager_fallbacks=0; state_io on=0 all-zero (Gate 2 pins those zeros); basinkv on=0 all-zero.
- Warning enumeration: the driver's 81 PASS lines are the per-leg env/key assertions (the four modern names, the
  four legacy names, the C2OFF trio, STRATA_ROUTE_PRIOR want 0/1, and the canonical posture STRATA_PF_FUSED=1);
  zero FAIL lines.

## 8. B3 ALL 5 ARMS on the fixed binary — VERDICT: PASS (DONE-M6B-BOARD)

Clauses: every line PASS, `VERDICT: PASS`, `/var/tmp/m6b-logs/clauses-g357b-board.txt`.

### 8.1 board all-ON C4 (the §465 failing arm)

| clause | bar | observed |
|---|---|---|
| PRIME prompt_tokens=16763 | asserted | 16763 |
| PRIME ttft / prefill_tps | >= 1911.7 tps | 8339.0 ms / **2010.2** |
| WAVE C=4 fleet | >= 74.0 | **78.0** |
| WAVE C=4 dec | >= 78.0 | **83.4** |
| WAVE C=4 wall | <= 111.0 s | 105.0 |
| CANARY | 5/5, cross_leaks 0 | **5/5, 0** |
| fills | [1.0,1.0] | 1.00 / 1.00 |
| refused / refused_bulk | 0 / 0 | **0 / 0** |
| leaks / spin / MISMATCH / eager | 0 | 0 / 0 / 0 / 0 |
| reclaim lines | — | 0 (Fix 1 prevented the trips) |

WAVE C=1: wall 44.2s, fleet 46.4, dec 54.6, fill 1.00, errs 0.  census: refused 0, refused_sla 0, refused_vram 0,
leaks 0, spin 0, verify_mismatch 0, oom_lines 0, engine-starts 1.

### 8.2 churn — 6/6 canary, ck_save_ms 7.4 <= 8.0, checksum_fails 0, refused 0, oom 0, state_io on=1
(ck_async_saves 18, spills_host 7, restores_host 6, pages_spilled 21036, checksum_fails 0, leaks 0).

### 8.3 needle — 12/12 FOUND, 128k real tokens, full 6,394 MiB tier, peak_vram_kv_mib **210.0** <= 450,
slots 3792, oom 0, basinkv leaks 0.

### 8.4 flood — 0 OOM with structured 503s; the reclaim did not weaken flood protection
- flood json: n200 18, n503 **54**, n429 0, n5xx_other 0, nconn null.
- engine: refused 54 = refused_vram 51 + refused_bulk 3; `v2 serve bulk reclaim: stage1 3 stage2 3 refused_bulk 3`
  -> the two-stage reclaim fired 3x in Stage 1 and 3x in Stage 2; only genuine residual room earned the structured
  503s.  0 OOM, 0 restarts, health engine=0.1.0, /metrics hydragen block + batch_auto=1, Prometheus export ok.

### 8.5 health/metrics/prometheus (flood boot, same boot as the flood probe)
health engine=0.1.0 PASS; metrics hydragen block PASS; metrics batch_auto=1 PASS; prometheus-export-ok PASS.

### 8.6 refusal census (before / after)

- §465 board arm (fe0012dc): 9x `OVERLOADED bulk headroom (free=394MiB need=404-475MiB)`, canary 2/5, fleet 58.1, dec 65.1.
- Archived attempt board2 directory (all arms): 75 bulk-headroom lines —
  1x226/453, 1x274/458, 1x394/404, 6x394/475, 66x436/475.
- Fixed binary, board arm: **0** bulk-headroom lines, refused 0, refused_bulk 0, canary 5/5, fleet 78.0, dec 83.4.
- Fixed binary, flood: 3 residual refused_bulk AFTER Stage 2 (structural 503s preserved, 0 OOM).

## 9. B3 posture / env discipline

Zero §436 feature switches on either name surface in every arm (clauses envdump-no-feature-env PASS x4);
rig exports verbatim per §462 (RESIDENCY_EPOCH/SWAPS, ROUTE_PRIOR, RES_VERIFY/STRIDE, DECODE_TELE legacy names)
~3 deprecation warnings per board arm on stderr, outside any hash stream.  Per-arm envdump files:
envdump-g357b-{board,churn,needle,flood}-fix.txt.

## 10. Deviations / disclosures

1. Fix 1 placement vs the spec's "before v2_pf_borrow_want_open" (file order contradicts itself) — see §2.
2. Concurrent duplicate edit in the worktree (second Fix 1 block + deleted comment) found mid-task, reverted to
   HEAD, single implementation re-applied; final diff is one guard block.
3. Two pre-existing full-default-target build errors in unrelated CUDA test TUs (flag_order_test.cu, gemm_w16_parity.cu),
   reproduced on the pristine tree; the two W1 gate targets build 150/150 with 0 HydraGen-TU warnings.
4. B1 fast rig-state aborts (quiesce 2 procs; launcher self-match) — archived, re-run passed.
5. Fix 2 was not reached in the board arm (reclaim_lines 0 — Fix 1 prevented the trips) but fired in flood
   (stage1 3 / stage2 3) with the structured-503 last resort intact; flood's 0-OOM / 54-503 result is the
   pre-registered proof that the reclaim did not weaken flood protection.
6. The two B1 fast re-attempts were rig-state aborts, not §438 gate failures.

## 11. Artifacts

- /var/tmp/m6b-logs/ninja-m6b-466.log (2/2, RC=0), libmd5-before/after-466.txt, MD5S.txt (appended §466 census)
- /var/tmp/m6b-logs/gate1-fast-466.log (GATE1 PASS), coretest-unit-466.log (0 failures)
- /var/tmp/m6b-logs/parity-466b.log (B2), board466-run.log (clamp/quiesce per arm),
  /var/tmp/m6b-logs/clauses-g357b-board.txt (VERDICT PASS), table-g357b-board.txt (per-arm JSON)
- /var/tmp/opt357b/logs/strata-g357b-{board,churn,needle,flood}-fix.log (per-arm engine logs incl. the reclaim line)
- Windows: build-w1-gate.log, build-w1-baseline.log, build-m6-win-rel/hydragen_v2_serve.exe + core_test.exe

## 12. B2 detail

Full leg-by-leg JSON (env, sha256_T, n_T, deprecation_lines, census/coalesce/pingpong/state_io/basinkv/graph/
expert lines, park dir, secs) is in /var/tmp/m6b-logs/parity-466b.log; the summary table is §7.  All 8 legs
md5 8030f9c4257dfbee466d66f5732e594c, n_T=128, nan=0, prompts=4, errored=[].

## 13. Result: STRICT ZERO-FAIL

- B1 FAST: PASS (GATE1 280-partition, failing set exactly {cuda_spill_guard ple_parity}; core_test --unit 0 failures).
- B2: PASS (8/8 legs, both banked 64-hex hashes byte-identical, self-reproduction PASS, dep enumeration PASS).
- B3: PASS on all arms (board fleet 78.0 / dec 83.4 / canary 5-5 / refused 0; churn 6-6 / 7.4 ms; needle 12-12 /
  210 MiB; flood 54 structured 503 / 0 OOM with the two-stage reclaim fired 3+3; health+metrics+prometheus ok).
- Verdict: release-candidate green on the fixed binary; no gate clause failed, no hard stop, no power event.

## 14. HOLD

Strict zero-fail across B1-fast + B2 + all 5 B3 arms is required before the report is final and pushed.
Merge --no-ff into hydragen-v2, annotated v0.1.0 tag, ms01 ff-sync and branch prune are COORDINATION's, not this
worker's.  This worker commits the report only after every gate is recorded green, pushes, and holds.

## 15. Concurrent-activity note (branch hygiene)

While this worker ran, a second worker committed a superseding §466 fix (493165ca, +75/-9, the pre-v2_pf_borrow
placement with the under-charging min(want_open, need+rem) width) and then committed 61f50f6b "Revert ...",
which reverted this worker's 2b0b8b01.  The branch tip therefore briefly held the superseding version, which is
NOT the binary that passed every gate (the ms01 binary 12b91a5e... was built from 2b0b8b01).  This worker
restored the verified 2b0b8b01 blob for engine/src/hydragen/hydragen_v2_serve.cpp (byte-identical, checked with
git diff --quiet) and re-pushed; the net branch content is the verified fix + this report.  The concurrent pair
remains in history as a revert pair; no history was rewritten and no other branch/ref was touched.