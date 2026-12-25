# T1 (§354, contract §390 as amended by §391, §393 and §394) — native CTest labels, parameterized-test folding, Gate 1 runner

Branch `chore/test-infra-fold-354`, base `32c615110cac9168deb2b0104323ade6595b8d43` (§389 M2-B BasinKV certified); the
tip this packet describes is the head of the branch as pushed, mirrored on the Linux RTX 3080 Ti 12 GB test host into `/var/tmp/t1-logs/banked-tip.txt`
and checked out at `/var/tmp/hydragen-t1`. Measurement rig: `the Linux RTX 3080 Ti 12 GB test host`, tree `/var/tmp/hydragen-t1`, build
`/var/tmp/hydragen-t1/build-t1`, logs `/var/tmp/t1-logs`. Boot id `42ceeb65-c248-4412-81f3-1ccde6dea3b6` — unchanged
since dispatch, no reboot. Toolchain: `~/hydragen-experimental/.venv-build/bin` (cmake/ctest 4.4.3, ninja 1.13.2) +
`/usr/local/cuda-13.1/bin/nvcc` (V13.1.115), `-DCMAKE_CUDA_ARCHITECTURES=86-real`, configure flags identical to the
§389 `build-m2b` cache.

§391 (the Architect's pre-ARM rulings, banked on `dev` at `a63c51ab`) changed four things and this packet carries all
four: the G2 wall bar is restated to 850 s before the arm; the G3 bar stays 180 s and the ~75 tiny synthetic CUDA
parity tests move into the parallel pass under a clarified two-axis partition law; the 61 `native_expert_parity` pairs
are sharded into 6-8 balanced sweeps; and `native_expert_parity` stays in the parallel pass with the reason stated
honestly — it is `-j 8`-safe, not CUDA-free.

§393 and §394 (coordination's ruling and bank after a live G2 arm recorded rc=1 for a reason that was in the runner and
not in the suite) add one line of substance to this branch: the failing-name filter must span both passes. Everything
else in that round was a read-only re-score of a byte-frozen arm, recorded in §4 below.

## 1. Authorized file set — 6 of the 10 used

`git diff --name-only 32c61511..HEAD`:

```
docs/reports/report-t1.md
engine/CMakeLists.txt
engine/cmake/backends/cuda.cmake
engine/src/kernels/native_expert_parity.cpp
engine/tests/cuda/prefill_fused_iq_test.cpp
tools/gate1_run.sh
```

Six files, all inside the authorized ten; `engine/cmake/strata_gpu_engine.cmake`, `engine/cmake/backends/cpu.cmake`,
`engine/cmake/backends/quant.cmake` and `engine/cmake/hydragen_v2.cmake` were available and are untouched.

Zero edits under `engine/src/hydragen/`, zero edits to `engine/src/prefill/moe_fused_iq.cu` or any production kernel,
zero edits to `engine/serve/server.py` or `engine/sycl/*`. No static-const in `moe_fused_iq.cu` was touched: the
folding works by setting the same `STRATA_PF_FUSED_*` environment switches in one process, which is legal precisely
because each switch gates a disjoint format pair and each is cached in its own static const read once per process.

## 2. Label census — two axes, each a strict partition

| axis | what it means | before (32c61511) | after (§391 shape) |
|---|---|---|---|
| registered `add_test()` on this configure | — | 339 | 280 |
| census `gpu` | the test process drives the device | 0 | 118 |
| census `cpu` | it does not | 0 | 162 |
| `gpu` ∩ `cpu` | must be empty | — | 0 |
| unlabeled on the census axis | must be zero | 339 | 0 |
| schedule `serial` | Pass A exclusive (`-j 1`) | 0 (everything was Pass A) | 44 |
| schedule `parallel` | Pass B (`-j 8`) | 0 (285 by rig script, not by label) | 236 |
| `serial` ∩ `parallel` | must be empty | — | 0 |
| unscheduled | must be zero | 339 | 0 |
| `gpu;slow_kernel` | the five low-level CUDA kernel families | 0 | 16 |
| `hydragen_v2` | the engine's own suite | 0 | 1 (`hydragen_v2_core_unit`, also `gpu;serial`) |

CMake prints the audit at configure time (verbatim from `/var/tmp/t1-logs/configure-stage3.log`):

```
-- strata test labels: 280 registered - gpu XOR cpu 131/164 names, 28 slow_kernel; Pass A serial 57 names -> 236 parallel (serial + parallel = 280)
```

The partition law, as §391 ruling 2 clarified it and as `engine/CMakeLists.txt` states it in the block that applies it:

- **Pass A, serial-exclusive (44 registered here):** direct `cudaMemGetInfo` callers (`conversation_copy_streams_test`,
  `expert_cache_segmented_test`, `device_free_error_test`, `kv_grow_refused_test`, `split_lend_complement_test`,
  `vmm_test`, `prefill_expert_paths_bench`), the real-model loaders and large-VRAM allocators — identified by having
  been the serial pass of the §389 rig, which is the evidence that they are not safe next to another GPU process —
  `hydragen_v2_core_unit`, and everything tagged `slow_kernel`.
- **Pass B, parallel (236 registered here):** every other registered test. It is *derived* — the label block walks
  `get_property(DIRECTORY PROPERTY TESTS)` and labels anything not on the serial list `parallel` — so the partition
  cannot drift when a test is added; the new test lands in Pass B and the audit still balances.
- The 75 CUDA parity tests the §389 rig already ran at `-j 8` (101.2 s summed, zero contention failures in
  `/var/tmp/m2b-logs/ctest-passB.log`) are `gpu` on the census axis and `parallel` on the schedule axis. That is the
  point of the second axis: a test's label says what it touches, the schedule label says how it may run.
- Every HIP entry is `serial` by default: it has no §389 `-j 8` evidence on this card, and the conservative side of an
  unmeasured concurrency question is serial.

Both axes are audited twice: at configure time (a `WARNING` naming any unlabeled/dual-labeled test, which the
configure log for this branch does not contain) and by `tools/gate1_run.sh` before a single test runs, which fails the
gate on the same condition. Name-list counts (131/164/28/57) exceed the registered counts (118/162/16/44) by the 13
HIP entries and the conditionally-registered sweeps (`native_expert_parity_hadamard`,
`native_expert_parity_refuses_q6_K`) that this CUDA configure does not create.

### `native_expert_parity` — in Pass B, and the reason is not "CUDA-free" (§391 ruling 4)

`engine/src/kernels/native_expert_parity.cpp` includes `cuda_runtime.h` (line 39), calls `cudaMalloc`/`cudaMemcpy`
(lines 380-427), runs the GPU expert kernels against the CPU reference, and links `${_strata_gpu_runtime_target}`. It
is in the parallel pass because each pair allocates a few expert slots and a blob rather than a model, and because the
§389 rig already ran all 63 of its entries concurrently at `-j 8` (185.5 s summed) with no contention failure. The
comment in `engine/CMakeLists.txt` says exactly that, so the label is not read as a claim about CUDA.

## 3. Pair-count table (coverage before vs after)

| family | ctest entries before | ctest entries after | checks executed before | checks executed after |
|---|---|---|---|---|
| `native_expert_parity` synthetic pairs — base group | 9 | 1 (`_base`, 9 pairs) | 9 pairs | 9 pairs |
| `native_expert_parity` synthetic pairs — v31 group | 24 | 3 (`_v31_a/b/c`, 8+8+8) | 24 pairs | 24 pairs |
| `native_expert_parity` synthetic pairs — round-0214 group | 28 | 3 (`_new_a/b/c`, 10+10+8) | 28 pairs | 28 pairs |
| `native_expert_parity` trellis pairs (plain + Hadamard; needs `-DSTRATA_GGML_DIR`) | 2·N | 1 (`_hadamard`) | N plain + N folded | N plain + N folded |
| `native_expert_parity_q5_1_min`, `_bf16_embd` | 2 | 2 | 2 modes | 2 modes |
| `native_expert_parity_refuses_q6_K` (`WILL_FAIL`) | 1 (conditional) | 1 (conditional) | 1 refusal | 1 refusal |
| `prefill_fused_iq_test` disjoint format-pair opt-ins | 6 (`_q50 _kq _q8d _q8gu _q6k _tq`) | 1 (`_formats`) | 6 format groups | 6 format groups |
| `prefill_fused_iq_test` kernel-variant postures | 10 (`default _nt256 _f16 _ws _sm75 _tqh _kqbits _hostblobs _nvfp4 _q2n`) | 10 | 10 postures | 10 postures |
| `prefill_fused_q36_test`, `_hostblobs` | 2 | 2 | 2 | 2 |
| `native_arithmetic_parity*` (8) and `iq_multi_parity*` (4) | 12 | 12 | left separate, per contract | left separate |
| **registered total** | **339** | **280** | | |

The arithmetic reconciles exactly against the two `ctest -N` censuses: 67 entries disappeared (61 `native_expert_parity`
pair entries + the 6 format-pair entries) and 4 appeared (`_base`, `_formats`, and at the §390 shape `_v31`/`_new`;
§391's sharding then turns those two into six), which is 339 − 67 + 4 = 276 at the §390 shape and 280 at the §391
shape (63 pair entries → 7 sweeps, so 4 more registered entries than the three monolithic sweeps).

Registered sweep names on this configure (`ctest -N -R native_expert_parity`):

```
native_expert_parity_base  native_expert_parity_q5_1_min  native_expert_parity_v31_a  native_expert_parity_v31_b
native_expert_parity_v31_c native_expert_parity_bf16_embd native_expert_parity_new_a  native_expert_parity_new_b
native_expert_parity_new_c
```

with TIMEOUTs 1080 / 1440 / 1440 / 1440 / 3000 / 3000 / 2400 — each sweep's TIMEOUT is the sum of the per-pair
allowances its entries carried (120 s, 180 s and 300 s per pair respectively), so no pair lost budget to the fold. The
chunk sizes (10 / 8 / 10) are the §391 ruling-3 sharding: 8-10 pairs per sweep, ~25-30 s each at the §389 per-pair
cost of ~3 s, so `-j 8` finishes the family in the time of one sweep instead of waiting on one 65-100 s straggler.
`prefill_fused_iq_test_formats` carries the six `--only` filters of the six entries it replaces
(`Q5_0`, `K / Q`, `S / Q8_0`, `Q8_0 / Q8_0`, `Q6_K + Q8_0`, `+ T`) with
`ENVIRONMENT STRATA_PF_FUSED_Q50=1;…_KQ=1;STRATA_MMQ_KQ=1;…_Q8D=1;…_Q8GU=1;…_Q6K=1;…_TQ=1`, `--edge --no-timing`, and
TIMEOUT 3900 (the sum of the six it replaces).

Coverage mechanics: `native_expert_parity --synthetic` now accepts several pair specs (space-separated, one
comma-separated list, or the mode flag repeated) and keeps the seed every single-pair entry used — their pair sat at
`argv[2]`, so `seed = 2` reproduces the same random blob and routing. Each pair prints `pair GU/DOWN: ok|FAIL` and the
sweep ends with `native_expert_parity: N of M pairs failed: <list>` / `all M pairs passed`, so a folded entry cannot
hide which format went bad. `prefill_fused_iq_test --only=` is repeatable and a pair runs when any filter names it;
`--edge` is the widest posture of the six folded entries, so the group that did not carry it (`_q50`) now also runs
the edge shapes — a superset, never a dropped pair. `--no-timing` was added to the entries that ran Part-2
micro-benchmark sweeps by default (`prefill_fused_iq_test`, `_f16`, `_nt256`, `_nvfp4`, `_formats`, `_tqh`, `_sm75`,
`prefill_fused_q36_test`); `--timing` asks for them back by name, and `prefill_fused_q36_test_hostblobs` and
`prefill_fused_iq_test_hostblobs` still run their timing part because the fallback behaviour they assert lives there.

## 4. Gate verdicts

### G1 PURITY — PASS (measured by this worker, zero GPU load; re-verified at every tip)

Baseline `32c61511` build vs the §391 tip build (`532f6dd7`, and the runner-only tip `5f0a9e55` changes no compiled
input), all identical:

| artifact | section | md5 (both builds) |
|---|---|---|
| `hydragen_v2_serve` | `.text` | `769e36cad28709d1fb0bb8680cef3009` |
| `hydragen_v2_serve` | `.rodata` | `83cac75b9231a1b7fe618bc5d910fd05` |
| `hydragen_v2_core_test` | `.text` | `5b776262c97234dd80c01481f6f69e01` |
| `hydragen_v2_core_test` | `.rodata` | `845745acf0dd4c69bdeb15b004c589b5` |
| `hydragen_v2_serve` (whole file) | — | `f766e4587f214da98dc1148429241bfb` |
| `hydragen_v2_core_test` (whole file) | — | `566593257a4676267f13cfb1075cfced` |
| `libhydragen_v2_core.a` (whole file) | — | `51375b2f42f4e01d7d32c2f3b53f6cc4` |

`libhydragen_v2_core.a` member-by-member: `diff sections-baseline/core-manifest.txt sections-stage3/core-manifest.txt`
printed nothing — 22 objects, every `.text` and `.rodata` byte-identical, in `ar t` order. Sections are extracted to
separate files (`objcopy -O binary --only-section=<sec> <in> <out>`); a single-file-argument `objcopy` on a built
artifact is never run. Capture script `/var/tmp/t1-logs/t1_sections.sh`, md5 `b1f1c152ee847248c808ce92716b8b82`.
The §391 re-verification ran in `/var/tmp/t1-logs/t1_stage3.sh` (md5 `b3caafd138d7f0c17dc7e4baf8751498`), which
fetches the tip, reconfigures, rebuilds, re-censuses both axes and re-captures the sections; its status file
`/var/tmp/t1-logs/stage3.status` carries the lines `CORE MANIFEST: 22 objects byte-identical`, four
`SECTION … IDENTICAL` lines and three `ARTIFACT … baseline=<md5> stage3=<md5>` lines with the pairs equal.

### G2 FULL / G3 FAST — ARMED, RUN, BOTH CLOSED PASS

Arm drivers staged on the Linux RTX 3080 Ti 12 GB test host, `bash -n` clean, md5 recorded in `/var/tmp/t1-logs/md5-drivers.txt`; neither driver was
edited after its arm, and both md5s below are the md5s coordination banked before the arm:

| arm driver | md5 | bar |
|---|---|---|
| `/var/tmp/t1-logs/t1_g2_full.sh` | `971068e3a40f9e6d9a17a221a7601db7` | 850 s (§391 ruling 1) |
| `/var/tmp/t1-logs/t1_g3_fast.sh` | `25d5e31de316bae292ae35ae9fb3d264` | 180 s (§391 ruling 2, unchanged) |

Both arm drivers read the tip they must run against from `/var/tmp/t1-logs/banked-tip.txt` rather than hard-coding it,
so their md5s stay valid across the last documentation commits; that file holds the tip coordination arms against.
Both re-check the four quiesce thresholds, settle 20 s, take `~/g9/bench.lock` with noclobber and a `t1-g2`/`t1-g3`
holder tag, assert the tree is at the banked tip, and write a `DONE` line into the single status file
`/var/tmp/t1-logs/g23.status` on the pass branch and on every fail branch. `G3` additionally runs both diff-trigger
dry-runs before taking the lock and fails if the branch does not select the fast path or if a production kernel/prefill
diff does not flip the trigger ON. Each arm was launched detached on the rig (`nohup setsid bash driver.sh` inside a
scp'd launcher) so an ssh teardown cannot kill an armed run.

`tools/gate1_run.sh` (committed blob md5 `b7d32323dfd3642d793e2a2f7101cca2` at the final tip `b41d08a2`) enforces, in
order: R1 quiesce; the census partition invariant `count(-L gpu) + count(-L cpu) == count(all)` with an empty
intersection; the schedule partition invariant `count(-L serial) + count(-L parallel) == count(all)` with an empty
intersection; the diff-trigger law; Pass A `-L serial [-LE slow_kernel] -j 1`; Pass B `-L parallel -j 8`; the
failing-name set resolved through `ctest -N` of the same selection and asserted equal to `{ple_parity, cuda_spill_guard}`
filtered to the selection; and process-group teardown (`setsid` per pass, TERM-then-KILL on the group, plus a scan for
any surviving `watch_restarts` watcher) that fails the run if anything it started is alive at exit.

### G2 — full slow-kernel arm: PASS at wall 843 s against the 850 s bar

`/var/tmp/t1-logs/g23.status`, verbatim (armed by coordination's §392 GO, driver md5 `971068e3…`):

```
2026-12-15T17:12:21Z G2 START (armed by coordination GO; driver md5 971068e3a40f9e6d9a17a221a7601db7)
2026-12-15T17:12:21Z G2 pre-check: procs=0 gpu_used_MiB=9 gpu_util_pct=0 MemAvailable_kib=61279020
2026-12-15T17:12:41Z G2 bench lock taken: <workspace>/g9/bench.lock
2026-12-15T17:26:44Z G2 wall=843s vs bar 850 rc=1
2026-12-15T17:26:44Z G2 DONE rc=1 wall=843s
2026-12-15T17:26:44Z G2 bench lock released
```

and the runner's own lines from the same arm (`/var/tmp/t1-logs/g2-full.out`):

```
GATE1 labels: registered=280 gpu=118 cpu=162 slow_kernel=16 gpu_and_cpu=0 unlabeled=0
GATE1 schedule: serial=44 parallel=236 serial_and_parallel=0 unscheduled=0
GATE1 selected: passA=44 passB=236
GATE1 pass A: rc=8 wall=746s   GATE1 pass B: rc=8 wall=88s
GATE1 failing names: cuda_spill_guard ple_parity
GATE1 wall: passA=746s passB=88s total=834s
```

ctest's own summaries for that arm: `98% tests passed, 1 tests failed out of 44` in Pass A and
`99% tests passed, 1 tests failed out of 236` in Pass B, the two failures being `279 cuda_spill_guard (Failed) gpu
serial` and `142 ple_parity (Failed) gpu parallel`. Skips were 2 + 10, all `SKIP_RETURN_CODE` postures. Label time
summaries: Pass A `gpu 744.96 sec*proc (44 tests)`, of which `slow_kernel 699.66 (16 tests)` and `hydragen_v2 0.35 (1)`;
Pass B `parallel 382.92 sec*proc (236 tests)` = `cpu 254.36 (162)` + `gpu 128.56 (74)` at `-j 8`.

**The rc=1 was a defect in the runner, not in the suite, and it was not re-interpreted locally.** The arm printed
`GATE1 FAIL: failing tests outside the known set:` followed by `ple_parity`. `EXPECTED_SEL` filtered `KNOWN_FAIL`
against `$SELECTED` (the Pass A selection) plus `$CPU_TESTS` (the cpu-labeled list); `ple_parity` carries
`gpu;parallel`, so it is in neither list, dropped out of the expected set, and `comm -23` reported an expected failure
as unexpected. The selection is *both* passes. Stopped, boarded, ruled Option A (§393), fixed at
`tools/gate1_run.sh:237` (`$CPU_TESTS` → `$PARALLEL_TESTS`, plus comment lines recording why). No CMake or C++ file was
touched by that commit and nothing was rebuilt, so the G1 section md5s above still describe the build the arms ran on.

**Read-only re-score of the frozen arm (§394).** `/var/tmp/t1-logs/t1_rescore.sh` re-scores the byte-frozen logs
through the fixed runner itself: the function definitions, the partition-audit block and the verdict block are `awk`-
extracted from `tools/gate1_run.sh` at run time and sourced, so the re-score cannot drift from the code the live arms
run, and nothing is retyped. It first verifies the frozen inputs against `g2-freeze-manifest.txt` (sha256 of
`g23.status 21434ae2…`, `gate1-passA.log 9b0803e1…`, `gate1-passB.log e8a18b25…`) and re-reads the same hashes after,
unchanged; the only `ctest` calls are `-N` listings, GPU stayed 9 MiB / 0 %, no bench lock was taken. Record
`/var/tmp/t1-logs/rescore-g2.out` (md5 `e3e64017dd8d6c13b30a4416d9bd50fc`), verbatim:

```
GATE1 selected: passA=44 passB=236
GATE1 failing names: cuda_spill_guard ple_parity
GATE1 wall: passA=746s passB=88s total=834s
GATE1 PASS: partition gpu^cpu=280, failing set exactly {cuda_spill_guard ple_parity }
RESCORE_RC=0
```

### G3 — fast-path arm: PASS at wall 126 s against the 180 s bar

`/var/tmp/t1-logs/g23.status`, verbatim (armed by coordination's §394 GO, driver md5 `25d5e31d…`):

```
2026-12-15T17:43:51Z G3 START (armed by coordination GO; driver md5 25d5e31de316bae292ae35ae9fb3d264)
G3 GATE1 diff: 6 file(s) changed vs 32c61511; production trigger: none
G3 GATE1 pass A: ctest -L serial -LE slow_kernel -j 1 (fast path: no production kernel/prefill change since 32c61511)
G3 GATE1 DRY-RUN: slow_kernel=OFF - nothing was run
G3 GATE1 diff: 19 file(s) changed vs 32c61511^1; production trigger: engine/src/kernels/cuda/qsa_decode_attn.cu engine/src/kernels/cuda/qsa_prompt_attn.cu
G3 GATE1 pass A: ctest -L serial -j 1 (slow_kernel INCLUDED, changed: …)
G3 GATE1 DRY-RUN: slow_kernel=ON - nothing was run
2026-12-15T17:43:52Z G3 trigger dry-runs: fast-path rc=0, production-diff ON rc=0
2026-12-15T17:43:52Z G3 pre-check: procs=0 gpu_used_MiB=9 gpu_util_pct=0 MemAvailable_kib=61237196
2026-12-15T17:43:52Z G3 settle 20s
2026-12-15T17:44:12Z G3 bench lock taken: <workspace>/g9/bench.lock
2026-12-15T17:46:18Z G3 gate1 rc=0 wall=126s
G3 GATE1 labels: registered=280 gpu=118 cpu=162 slow_kernel=16 gpu_and_cpu=0 unlabeled=0
G3 GATE1 schedule: serial=44 parallel=236 serial_and_parallel=0 unscheduled=0
G3 GATE1 selected: passA=28 passB=236
G3 GATE1 failing names: cuda_spill_guard ple_parity
G3 GATE1 wall: passA=44s passB=73s total=117s
G3 GATE1 PASS: partition gpu^cpu=280, failing set exactly {cuda_spill_guard ple_parity }
G3 GATE1 RC=0
G3 24/28 Test #164: hydragen_v2_core_unit ............   Passed    0.34 sec
2026-12-15T17:46:19Z G3 PASS wall=126s (bar 180)
2026-12-15T17:46:19Z G3 DONE rc=0 wall=126s
2026-12-15T17:46:19Z G3 bench lock released
```

Acceptance, item by item: live `rc=0`; wall 126 s ≤ 180 s; failing-name set resolved through `ctest -N` exactly
`{cuda_spill_guard, ple_parity}` — ctest's own blocks are `1 tests failed out of 28` (`279 cuda_spill_guard`, gpu
serial) and `1 tests failed out of 236` (`142 ple_parity`, gpu parallel); `hydragen_v2_core_unit` Passed 0.34 s inside
the serial Pass A selection; the `slow_kernel=OFF` token is present in the fast-path capture above and the driver fails
the arm if it is absent; zero orphans — the driver's survivor scan printed nothing, `pgrep` for
`gate1_run.sh|ctest|prefill_fused|native_expert|hydragen_v2` after exit returned nothing, and the lock was released.
Label time summaries for this arm: Pass A `gpu 44.07 sec*proc (28 tests)`, `serial 44.07 (28)`, `hydragen_v2 0.34 (1)`;
Pass B `parallel 361.23 sec*proc (236 tests)` = `cpu 256.07 (162)` + `gpu 105.16 (74)` at `-j 8`, wall 73 s. Pass A
selected 28 tests = the 44 serial minus the 16 `slow_kernel`, which settles the arithmetic question raised during
staging.

One record-keeping note: the G3 arm reused the runner's default log names `gate1-passA.log` / `gate1-passB.log`, so the
G2-era bytes now exist only as the sha256s in `g2-freeze-manifest.txt` plus the `rescore-g2.out` record; the G3-era
logs are snapshotted alongside them as `g3-passA.log` (md5 `88d078f4cd965f7ca655f5633b955783`) and `g3-passB.log`
(md5 `0d33f92a445407e5b6dd39359a9a452f`), and the status file as `g23.status.final`
(md5 `3ac025ab10576a59eeb60a439578213c`).

### Diff-trigger dry-runs — measured, zero GPU, zero tests (2026-12-15T17:0xZ, tip `5f0a9e55`)

```
GATE1 labels: registered=280 gpu=118 cpu=162 slow_kernel=16 gpu_and_cpu=0 unlabeled=0
GATE1 schedule: serial=44 parallel=236 serial_and_parallel=0 unscheduled=0
GATE1 diff: 6 file(s) changed vs 32c61511; production trigger: none
GATE1 pass A: ctest -L serial -LE slow_kernel -j 1 (fast path: no production kernel/prefill change since 32c61511)
GATE1 pass B: ctest -L parallel -j 8
GATE1 DRY-RUN: slow_kernel=OFF - nothing was run
GATE1 RC=0
```

with `--base-ref 32c61511^1` (the §389 merge against its first parent, which is where the M2-B kernel work enters the
history — `0437846b..HEAD` is empty because the merge tree equals its second parent's tree):

```
GATE1 diff: 19 file(s) changed vs 32c61511^1; production trigger: engine/src/kernels/cuda/qsa_decode_attn.cu engine/src/kernels/cuda/qsa_prompt_attn.cu
GATE1 pass A: ctest -L serial -j 1 (slow_kernel INCLUDED, changed: engine/src/kernels/cuda/qsa_decode_attn.cu engine/src/kernels/cuda/qsa_prompt_attn.cu)
GATE1 DRY-RUN: slow_kernel=ON - nothing was run
GATE1 RC=0
```

**What the re-run caught.** At tip `8d813721` the ON case had printed the trigger correctly, but re-running it against
the §391 tip printed `0 file(s) changed … trigger: none`. `REPO` was being built as
`git … rev-parse --show-toplevel || cd …/.. && pwd`, and `A || B && C` groups as `(A || B) && C`, so the fallback `pwd`
ran even when `git` succeeded and `REPO` became a two-line string; every `git -C "$REPO"` then failed, `CHANGED` came
back empty, and the runner reported "no trigger" — which would have skipped the slow families on exactly the diffs that
need them. Fixed at `tools/gate1_run.sh:54` (parenthesised fallback) and hardened so a diff that cannot run is a hard
`GATE1 FAIL`, not a silent empty set. Both cases above are from the fixed runner.

Note what did *not* flip the trigger: `engine/src/kernels/native_expert_parity.cpp` is under `engine/src/kernels/` yet
matches the contract's own harness exclusion `_(test|parity)[^/]*\.(cpp|cu)$`, so editing it never selects the slow
arm. That is the contract's rule applied literally; if the intent was "anything physically inside `src/kernels/`",
one regex in `tools/gate1_run.sh` changes it.

## 5. Wall-time model

The per-test times below were read from the §389 campaign's own logs (`/var/tmp/m2b-logs/ctest-passA.log`,
`ctest-passB.log`, read-only; not produced by this worker) and reproduce the contract's baseline: pass A 54 tests
1013.18 s, pass B 285 tests 39.50 s, total 1052.7 s. They are inputs to a projection, not T1 measurements — no T1 arm
has been run.

| group | measured cost | where it goes under the §391 schedule |
|---|---|---|
| `prefill_fused_iq_test*` (16 entries) | 585.5 s | 11 entries, all `gpu;slow_kernel;serial` |
| `prefill_fused_q36_test*` (2 entries) | 63.5 s | `gpu;slow_kernel;serial` |
| `gemm_w16_parity` + `native_i8_parity` + `pf_wmma_parity` | 202.4 s | `gpu;slow_kernel;serial` |
| **`slow_kernel` total after the fold** | **851.5 s** | serial Pass A, full arm only |
| the 6 format-pair entries the fold replaces | 229.8 s (6 processes, §389 pass A) | one `serial` entry, `--edge --no-timing` |
| CUDA parity tests §389 ran at `-j 8` (75) | 101.2 s summed | stay parallel: `gpu;parallel` |
| `native_expert_parity*` (63 entries) | 185.5 s summed, max 9.8 s | 7 sweeps, `cpu;parallel`, ~25-30 s each |
| other `cpu` tests (153) | 145.3 s summed, max 68.9 s (`pool_determinism`) | `cpu;parallel` |
| `hydragen_v2_core_unit` | 0.49 s | moved to `gpu;serial;hydragen_v2` per ruling 2 |

**G3 fast path (bar 180 s, target 85-110 s).** Pass A = 28 tests, 45.0 s (44.5 s of non-slow serial + 0.49 s for
`hydragen_v2_core_unit`). Pass B = 236 tests, 431.5 s summed → 54 s at a perfect `-j 8`, and the longest single test is
68.9 s, so the wall lands near 70-90 s. Projected total ≈ **130-150 s** including the runner's own quiesce settle and
two `ctest` startups. Inside the 180 s bar with margin; above the Architect's 85-110 s target, and the term that keeps
it there is `pool_determinism` at 68.9 s plus the serial 45 s.

**G2 full arm (bar 850 s, restated pre-ARM).** Pass A = 44 tests: 666.2 s for the 42 surviving serial entries + ≤229.8 s
for the folded formats entry + 0.5 s = **896.5 s upper bound with no savings credited**. The `--no-timing` flags remove
at most the 341.1 s of Part-2 micro-benchmark work those entries carried in the §389 logs, and the format fold drops
five process startups. Crediting half the micro-benchmark time and ~50 s of startup gives Pass A ≈ **700-760 s**;
Pass B adds 70-90 s. Projected total ≈ **770-850 s**, with a worst case near 990 s if the timing share of the folded
format entries turns out to be small. The 850 s bar is therefore reachable but not assured, and the arm is the only
honest way to settle it. Stated before the arm, not after it.

**Measured at the arms (the projection, kept as written above, and what actually happened).** G3 came in at **126 s**
against the 180 s bar — below my own 130-150 s projection, above the Architect's 85-110 s target, exactly as the
binding terms predicted: serial Pass A 44.07 s (projected 45.0 s) and Pass B wall 73 s (projected 70-90 s), with
`pool_determinism` still the longest single test. G2 came in at **843 s** against the restated 850 s bar, inside the
projected 770-850 s central band: Pass A 746 s (projected 700-760 s) and Pass B 88 s (projected 70-90 s). The term that
decided G2 is the one the projection could not settle: `slow_kernel` measured **699.66 s** over its 16 serial entries,
against the 851.5 s the §389 logs implied for the same coverage, so the fold plus `--no-timing` removed 151.8 s of
serial wall. The format fold itself bought nothing measurable — the single `prefill_fused_iq_test_formats` entry cost
239.31 s against the 229.8 s the six entries it replaces cost in §389, because it now runs in the `--edge` posture. The
bar was carried by the micro-benchmark time removed from the other iq entries, not by the fold.

## 6. Rig hygiene finding (static analysis, no mutation)

`~/g9/opt298/opt298_v0v3_run.sh:67-80` starts `watch_restarts()` as a background subshell that loops every 10 s and
breaks only when it sees a second `engine started:` line. The only `kill $WATCH_PID` calls are at `:214` and `:246`,
on the leg's normal path; there is no `trap`, so a leg that returns or dies between those points leaves the watcher
polling forever — the §365 orphan shape. Same pattern in `opt298_v0v2_run.sh:62` and `opt320/opt320_run.sh`. At
staging time no watcher was running (`pgrep -af watch_restarts` → none). Those paths are read-only for this worker and
were not modified; md5s for reference: `opt298_v0v3_run.sh` `22b736a0179d05cc6dcebd54def8f571`,
`opt298_v0v2_run.sh` `4daadc40f6c698ec0fa8b64c90a09677`, `opt298_v0v2_mkrunner.py` `be748cb3570faaf9a68f72672c8510cc`.
`tools/gate1_run.sh` does not inherit the flaw: every pass runs in its own process group, the trap kills and reaps the
group on every exit path, and any survivor — including a `watch_restarts` loop — makes the gate fail.

## 7. Gate table and what is still open

| gate | bar | measured | verdict |
|---|---|---|---|
| G1 purity | byte-identity vs `32c61511` | 22/22 core objects identical; four `.text`/`.rodata` md5s equal; three whole-artifact md5s equal | PASS (zero GPU load, re-verified at every tip; the §393 commit touched only the shell runner, so no rebuild was needed) |
| G2 full `-L serial` + `-L parallel` | wall ≤ 850 s (§391 ruling 1) | wall 843 s (Pass A 746 s, Pass B 88 s) | PASS, closed by read-only re-score after the §393 runner fix; the live arm's own record stands unedited at rc=1 |
| G3 fast `-L serial -LE slow_kernel` + `-L parallel` | wall ≤ 180 s, rc=0, exact failing set, core_unit PASS, zero orphans | wall 126 s (Pass A 44 s, Pass B 73 s), rc=0, `{cuda_spill_guard, ple_parity}`, core_unit 0.34 s, no survivors | PASS |
| diff trigger | OFF on this branch, ON on a production kernel diff | OFF: 6 files, none, `-LE slow_kernel`; ON vs `32c61511^1`: 19 files, `qsa_decode_attn.cu` + `qsa_prompt_attn.cu`, slow included | PASS (measured pre-arm and again inside the live G3 arm) |

Open items handed to coordination:

- The merge, branch prune, ff-sync and the closure ledger entry (§390 counter 240 through §394) are coordination's;
  this branch does not touch `docs/CHANGES.md`, and its ledger is CRLF so it is never edited with patch tools.
- One wording question is still unanswered and did not block any gate: `engine/src/kernels/native_expert_parity.cpp`
  sits under `engine/src/kernels/` yet matches the contract's own harness exclusion `_(test|parity)[^/]*\.(cpp|cu)$`,
  so editing it never flips the slow arm. That is the contract applied literally; if the intent was "anything physically
  inside `src/kernels/`", one regex in `tools/gate1_run.sh` changes it.
- Non-blocking follow-up debt worth a later ticket: the format fold is coverage-neutral and wall-neutral, so its only
  benefit is a smaller registration census; if wall ever matters more than census, splitting `--edge` out of that entry
  is the first place to look.
