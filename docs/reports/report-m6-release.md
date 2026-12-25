# M6 v0.1.0 release certification — the Linux RTX 3080 Ti 12 GB test host Stage 3 (§466 fix chain)

Worker: 5c68a580 (Henson fix-worker), dispatch ctx_02d40fba3f7d, task task_9cd76c4688aa.
Rig: the Linux RTX 3080 Ti 12 GB test host, RTX 3080 Ti, driver 595.112.07, boot-id
046119cf-12b5-4912-9f93-91eb5e55cd34 (unchanged across every launch; per-launch CLAMP
line power.limit=260.00W gpu-management=active in every arm log).
Branch: feat/m6-v010-release-357. Candidate: 493165ca760c2043ee08c881968da61ab6378230.

## 1. Commit lineage on feat/m6-v010-release-357

- fe0012dc1c1fa34a97f7a2a6c7b5294fb2dcf649 — pre-fix certified tip (Stage 1/2 base).
- 2b0b8b01 — foreign §466 implementation committed+pushed by a duplicate Coordination
  dispatch (ctx_2aa0e3a7ec44) that was racing this worker in the same worktree. Ruled
  superseded (msg_d346281b2391); its deviations: guard placed AFTER
  v2_pf_borrow_want_open and kv_need arithmetic `need + (rem > 0 ? pt + rem : 0)`.
- 61f50f6b — `git revert --no-edit 2b0b8b01` (no history rewrite, per ruling).
- a7ce4fac — first push of this worker's fix; commit message carried literal
  backslash-u escape sequences (shell quoting slip). Amended to 493165ca with real
  characters, `--force-with-lease` on the tip only (~4 min window, nothing based on
  it, the Linux RTX 3080 Ti 12 GB test host had not fetched). Disclosed to Coordination in msg_894ed1fb045f.
- 493165ca760c2043ee08c881968da61ab6378230 — [Engine] §466 FIX GO, the certified
  candidate: 75 insertions / 9 deletions, single file
  engine/src/hydragen/hydragen_v2_serve.cpp.

## 2. §466 fix (release-blocking, zero bar relaxation)

Root cause (§465 forensics, ledger §466): the all-ON posture shaves ~100 MiB off idle
free VRAM, crossing the 384+chunk_kv_mib bulk admission line by ~10 MiB. The pre-fix
board arm logged 9x `ERR OVERLOADED bulk headroom (free=394MiB need=404/475MiB)` at
C4; refused_bulk=9, canary 2/5, fleet 58.1 / dec 65.1.

Fix 1 — run_bulk_prefill_slot pays the coalesce wave's pre-bulk_open headroom
payment: when vram_guard() && active_non_hold >= 2, BEFORE the
v2_pf_borrow_want_open predicate, `ensure_vram_headroom((512ll<<20) + kv_need)` +
pp_refresh_b(E), with
`kv_need = max(0, min(want_open, need+rem) * bytes_per_token_all_layers() - pool_free)`.
Guard placement and the min() bound are the §466 wording; the §347 round-7 lesson
(fit want_open inside the PF_BORROW envelope from live tier bytes AFTER payment,
matching the coalesce block order) is why the guard precedes the predicate. Solo C1
waves untouched.

Fix 2 — the §349 chunk-trip block reclaims in two stages instead of dropping all
checkpoints unconditionally. Stage 1 non-destructive (state_io_reap; radix.prune;
kv.evict_cached(slots_free_cached); pool.release_free(free_chunks*chunk_bytes);
re-query) keeps checkpoints — parked pool chunks are invisible to cudaMemGetInfo
until release_free hands them back (vram_pool.hpp:84-92), which is why the old path
measured 394->394 MiB and destroyed the prefill cache for nothing. Stage 2 (the §358
(d) ckpt_lru flush + clear + prefix_pressure + state_io drain/reap + same unmap
chain) runs ONLY if Stage 1 still trips. `ERR OVERLOADED` + refused/refused_bulk
fire ONLY after Stage 2 — flood arm structured-503 safety preserved.

Telemetry (Coordination-accepted, msg_d346281b2391): `bulk_reclaim_stage1` /
`bulk_reclaim_stage2` counters + a gated `v2 serve bulk reclaim: stage1 %lld stage2
%lld refused_bulk %lld` close line printed only when a reclaim fired. This gives the
before/after refusal census: pre-fix board refused_bulk=9; post-fix board
refused_bulk=0 with the close line never printed (no reclaim needed — see §8).

## 3. Windows MSVC rebuild of the 1-file edit (W1-Rel, from-scratch per ruling)

build-m6-win-rel wiped (`rmdir /s /q`) then canonical §440/§444 line: vcvars64 +
`cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_AVX=ON -DGGML_AVX2=ON
-DSTRATA_WERROR=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_ENABLE_CUDA=ON
-DHYDRAGEN_V2_KERNELS=ON -DCMAKE_CUDA_ARCHITECTURES=86` + target-scoped ninja line
(report §4:41) `ninja -C build-m6-win-rel hydragen_v2_core hydragen_v2_serve
hydragen_v2_core_test`.

Result: 150/150 edges, zero FAILED; hydragen_v2_serve.cpp.obj compiled at [145/150];
zero warnings/errors in hydragen TUs; 433 `warning C` total — identical to the §440
out-of-scope inventory. serve.exe 54,374,912 B
sha256 1aada0000ceebd1d3d558969dcbe805f415795227d95ad7622d4672ade3c0d30;
core_test.exe 54,725,632 B
sha256 2cb8dd3401f5c310da33885f4d288c01cdc948fa8c69ecc024b9a0cf8d3baa06.

Harness disclosure: the first W1-Rel attempt ran a bare `ninja` (ALL = 393 targets;
GPU test exes are NOT guarded by STRATA_BUILD_TESTS — strata_gpu_engine.cmake:828
guards on STRATA_ENABLE_CUDA only) and died on setenv/__atomic_load_n in test TUs —
no release target affected; dir wiped and rebuilt with the canonical scoped line.

## 4. Stopped-worker zombie on the Linux RTX 3080 Ti 12 GB test host (invalidated verdicts)

Coordination ruling stated the duplicate dispatch "never touched the Linux RTX 3080 Ti 12 GB test host". False: at
22:47Z this worker found its chain RUNNING on the Linux RTX 3080 Ti 12 GB test host — 21:53Z rebuild of
/var/tmp/hydragen-m6b at 2b0b8b01 (serve md5 12b91a5ecdef75dc87301a5e6b326e20),
21:59-22:18Z all five B3 arms + board (`DONE-M6B-BOARD` PASS) on that deviant
binary, 22:43Z a B1-FAST+unit+parity chain that took bench.lock (holder
g357b-parity) and was looping QUIESCE-TIMEOUT. Evidence archived to
/var/tmp/m6b-logs/attempt-stopped-worker-zombie-466/ (13 files: ps snapshot with
start times, all 466 logs, binary md5s); PIDs 1167046 1168911 1168914 1739500
1739514 killed; lock released; 0 procs, GPU 0pct/9MiB verified. Those 466 verdicts
are NOT certification (wrong source; never this worker's). Escalated msg_3b5856fa4506.
MD5S.txt carries an INVALIDATED line for 12b91a5e.

## 5. the Linux RTX 3080 Ti 12 GB test host rebuild + append-only md5 re-bank (§464 build line kept)

CAND /var/tmp/hydragen-m6b checked out to 493165ca (clean), reconfigured with the
§464 line verbatim (`-DSTRATA_BUILD_TESTS=ON`, all other flags byte-identical;
cmake log prints `-- strata tests: ON - cpu, cuda`), ninja 72/72 zero FAILED
(only serve.cpp recompiled + relinked; native_* parity exes relinked on the
regenerated git-commit version stamp).

Post-fix census (MD5S.txt §466 STAGE-3 REBANK block, 23:10:24Z):
- hydragen_v2_serve 8030f9c4257dfbee466d66f5732e594c (NEW — the fix)
- hydragen_v2_core_test 4be17b4255fb9952fd4d00c479fb9648 UNCHANGED (serve.cpp not in its closure)
- native_expert_parity bf6fd925 -> 70d57b54c190be57c5553971f6b61680 (commit-stamp relink)
- libstrata_kernels.a cdae88d080a4ecabcc76d2ffbcef017b UNCHANGED == census
- libstrata_prefill.a d17545a8357a3b94a9a99c6ab03b6a92 UNCHANGED == census
- libhydragen_v2_core.a d57a44e34cb82af537aa604dbf3542f9 UNCHANGED
- libstrata_engine.a 3448c0b2f82886aec63b3d557c9b05a0 UNCHANGED

Kernel/prefill lib md5s UNCHANGED is the B1-FAST premise: the diff touches no
engine/src/kernels|prefill file, so the 16 slow_kernel tests stay certified at
fe0012dc (gate1_run.sh PROD_RE proof + neither known failure is slow_kernel-labeled).

Harness mutations disclosed (MD5S.txt): g357b_gate1.sh 46dab264 -> c8b29479 (FAST
mode `--base-ref fe0012dc` per §466), g357b_clauses.py 4f440f3f -> 3528797a
(PRIME>=1911.7, refused_bulk==0 added to zero-refusals per §466 bars). board.sh
144195b04869d96532393d2b370fd28d, run.sh acb357eb, parity.py 893f0883, clamp.sh
b34982a4 — all UNCHANGED vs banked census.

## 6. B1 FAST — PASS (23:21:19Z-23:23:48Z, bench.lock g357b-gate1)

CLAMP gate1 boot-id 046119cf 260.00W active. tools/gate1_run.sh --build-dir
build-m6b --base-ref fe0012dc:
`GATE1 labels: registered=280 gpu=118 cpu=162 slow_kernel=16 gpu_and_cpu=0 unlabeled=0`
`GATE1 schedule: serial=44 parallel=236 serial_and_parallel=0 unscheduled=0`
`GATE1 wall: passA=43s passB=76s total=119s`
`GATE1 PASS: partition gpu^cpu=280, failing set exactly {cuda_spill_guard ple_parity }`
hydragen_v2_core_test --unit rc=0, `== unit: PASS (0 failures) ==`, unit-name lines
[m6 hg_env] / [m6win3 tier_keep+pool_affinity] / [m6win4 pool_threads] all present.
0 orphans, lock released, `DONE-M6B-GATE1`.

## 7. B2 parity — PASS (23:29Z, bench.lock g357b-parity)

Full 4-leg protocol (x_pin, x_up, l_pin, l_up) x 2 runs each on the fixed binary
(md5 8030f9c4257d on every leg line). Every leg self-reproduces r1==r2, then matches
the banked hash at FULL 64-hex:
- banked 8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d: PASS (x_pin, l_pin)
- banked 5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae: PASS (x_up, l_up)
n_T=128, nan=0, prompts_done=4, errored=[] on all 8 legs. Deprecation census
name->count=1 enforced; counts x_pin=5 x_up=4 l_pin=9 l_up=8 (identical to the
pre-fix §465 census). `VERDICT: PASS` / `DONE-M6B-PARITY` / RC=0.

## 8. B3 — five arms, §438/§466 bars verbatim

Orchestrator g357b_board.sh (md5 144195b04869d96532393d2b370fd28d) on serve
8030f9c4257d / core_test 4be17b42 (md5s printed at every ARM lock-taken line);
per-arm CLAMP boot-id 046119cf 260.00W active; per-arm QUIESCE clear before every
boot. Launcher log /var/tmp/m6b-logs/board466c-launcher.log.

Board arm (00:07:56Z-00:12:56Z, all-ON posture banner pingpong=1 state_io=1
basinkv=1 coalesce=4, engine=0.1.0):
- PRIME prompt_tokens=16763 ttft 8338.0 ms prefill_tps 2010.4 (bar >= 1911.7) PASS
- WAVE C=4 wall=105.6s comp=8192 fleet=77.6 (bar >= 74.0) dec=82.9 (bar >= 78.0) PASS
- CANARY 5/5 cross_leaks=0 (pre-fix 2/5) PASS
- census windows 4176 rows 10947 requests 23 refused 0; admit refused_sla 0
  refused_vram 0 refused_bulk 0 (pre-fix refused_bulk 9) PASS
- `v2 serve bulk reclaim:` close line ABSENT: the Fix 1 pre-bulk_open payment kept
  every C4 open inside the envelope, so the §349 trip never fired and neither
  Stage 1 nor Stage 2 reclaim was needed. Checkpoints intact (prefix cache
  hits 21 evicts 10 pressure_flushes 0).
- `DONE-M6B-BOARD` (pre-fix §465: DONE-M6B-BOARD-FAIL on the same bars).

Churn arm (00:13:02Z-00:15:37Z): turn1 6/6, canary 6/6, no cross-contamination,
ck_save_ms 7.5 (bar <= 8.0), checksum_fails 0, restores_host=6 (checkpoints alive),
refused_bulk 0. `churn 6/6` PASS.

Needle arm (00:15:37Z-00:26Z): 12/12 needles FOUND, 128k real tokens (123,082),
peak_vram_kv_mib 210.0 (bar <= 450), slots 3792, full-tier 6394, basinkv
streams_spilled 11 pages_spilled 10330, leaks 0. `needle 12/12` PASS.

Flood arm (00:26Z-00:32:19Z): n200=19 n503=53 n429=0 n5xx_other=0 nconn=null;
zero-oom, zero-restarts, structured 503s present. This is the §466-mandated proof
that the two-stage reclaim did not weaken flood protection: refusals remain
structured 503s, no OOM, no 5xx-other. (Pre-fix: n200=6 n503=66; post-fix admits
more under the same flood with the same structured-refusal discipline.)

Health/metrics arm: health-engine-0.1.0 PASS, metrics-hydragen-block PASS,
metrics-batch_auto=1 PASS, prometheus-export-ok PASS.

Scorer disclosure: g357b_board.sh scores from $O=/var/tmp/m6b-logs (not opt357b);
the copy there was the old 4f440f3f615dd66b94f1db4ee21e80d9 (PRIME>=1900 bar,
mtime 21:17:36Z, zombie-era staging). The 00:32Z auto-score therefore printed the
old bar label; the board's measured PRIME 2010.4 passes both bars so the verdict
is unaffected. I re-staged the §466 scorer 3528797ae99227cf403953f4b06712b5 to
that path and re-ran it on the SAME arm logs: clauses-final-466.txt `VERDICT:
PASS`, FAIL count 0, PRIME>=1911.7 / C4-fleet>=74.0 / C4-dec>=78.0 / canary-5/5 /
zero-refusals all PASS, all five arms zero FAIL. Banked in MD5S.txt §468 block
(00:45:38Z) with the before/after serve md5 pairing (12b91a5e INVALIDATED ->
8030f9c4 certified) per Coordination msg_a17eff7b3a0d.

Chain close: ARM-ALL-DONE g357b-flood 00:32:19Z, fresh `DONE-M6B-BOARD` sentinel,
lock released, 0 orphans. Strict zero-fail achieved on the 493165ca binary.

## 9. §464 contract-premise correction (carried from Stage 2, restated for the release packet)

The §461 build line carried -DSTRATA_BUILD_TESTS=OFF, which silently drops the CTest
label block (engine/CMakeLists.txt:327) — B1 attempt 1 died on `registered=87 ...
unlabeled=0`-style census failure. §464 authorized the reconfigure to ON with all
other flags byte-identical. Before/after md5s (MD5S.txt §464 block): all three
binaries UNCHANGED (serve c6bc5a1d89b3e3697100b57a723e07f5 not even relinked);
census registered 87 -> 280 (gpu=118 cpu=162 slow_kernel=16). attempt1 archive
attempt1-gate1-labels-missing/ kept exactly as archived.

## 10. Deviations and disclosures

- B1 FAST adopted per §466 with the lib-unchanged proof above; slow_kernel remains
  certified at fe0012dc.
- Scorer fixes from §465 (wave_vals group renumber, posture regex, flood JSON group)
  are banked; clauses.py additionally carries the §466 bars (md5 above).
- rebuild466.sh: sed-generated from rebuild464.sh; first run hit `ninja: command not
  found` (venv-local ninja) — rerun with absolute path; cmake-rc/ninja-rc echo in
  the script is cosmetic-broken (`$CMAKE-RC` expands empty) — rc verified from logs
  instead (cmake `-- strata tests: ON`, ninja 72/72 zero FAILED).
- gaps330.py absent on the Linux RTX 3080 Ti 12 GB test host -> G4 gap columns N/A; clocks.min.sm unqueryable ->
  clamp proof is POWER/CLOCK + gpu-management.service + 260.00 W (per §462).
- fe0012dc absent from ~/hydragen-sync180 (Coordination's ff-sync step prerequisite).
