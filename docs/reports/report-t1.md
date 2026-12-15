# T1 (§354, contract §390) — native CTest labels, parameterized-test folding, Gate 1 runner

Branch `chore/test-infra-fold-354`, base `32c615110cac9168deb2b0104323ade6595b8d43` (§389 M2-B BasinKV certified); the
tip this packet describes is the head of the branch as pushed, mirrored on ms01 into `/var/tmp/t1-logs/banked-tip.txt`
and checked out at `/var/tmp/hydragen-t1`. Measurement rig: `modelserver01.chung.lan`, tree `/var/tmp/hydragen-t1`, build
`/var/tmp/hydragen-t1/build-t1`, logs `/var/tmp/t1-logs`. Boot id `42ceeb65-c248-4412-81f3-1ccde6dea3b6` — unchanged
since dispatch, no reboot. Toolchain: `~/hydragen-experimental/.venv-build/bin` (cmake/ctest 4.4.3, ninja 1.13.2) +
`/usr/local/cuda-13.1/bin/nvcc` (V13.1.115), `-DCMAKE_CUDA_ARCHITECTURES=86-real`, configure flags identical to the
§389 `build-m2b` cache.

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

Zero edits under `engine/src/hydragen/`, zero edits to `engine/src/prefill/moe_fused_iq.cu` or any production kernel,
zero edits to `engine/serve/server.py` or `engine/sycl/*`. No static-const in `moe_fused_iq.cu` was touched: the
folding works by setting the same `STRATA_PF_FUSED_*` environment switches in one process, which is legal precisely
because each switch gates a disjoint format pair and each is cached in its own static const read once per process.

## 2. Label census

| | before (32c61511) | after (caaac16f) |
|---|---|---|
| registered `add_test()` on this configure | 339 | 276 |
| labeled `gpu` | 0 | 118 |
| labeled `cpu` | 0 | 158 |
| `gpu` ∩ `cpu` | — | 0 |
| unlabeled | 339 | 0 |
| `gpu;slow_kernel` | 0 | 16 |
| `hydragen_v2` | 0 | 1 (`hydragen_v2_core_unit`, also `gpu`) |

CMake prints the audit at configure time (verbatim from `/var/tmp/t1-logs/configure-stage2.log`):

```
-- strata test labels: 276 registered, every one gpu XOR cpu (131 gpu names, 160 cpu names, 28 slow_kernel)
```

The three name lists live at the end of `engine/CMakeLists.txt`; every name is applied under `if(TEST …)`, so the HIP
entries and the trellis sweeps (not registered on this CUDA configure without `-DSTRATA_GGML_DIR`) are audited too.
The configure also recomputes the partition over `get_property(DIRECTORY PROPERTY TESTS)` and prints a `WARNING` with
the offending names if a registration ever escapes the census; `tools/gate1_run.sh` turns the same condition into a
hard gate failure. Name-list counts (131/160/28) exceed the registered counts (118/158/16) by the 13 HIP entries and
the two conditionally-registered sweeps (`native_expert_parity_hadamard`, `native_expert_parity_refuses_q6_K`).

Classification rule, applied per test rather than by directory: `gpu` when the test process drives the device — its
own source calls CUDA/HIP APIs, it reaches the runtime through a linked `.cu` (e.g. `pinned_shared_test` →
`src/core/pinned.cu`), or it runs the CUDA toolkit over device code (`cuda_spill_guard`, `no_mmq_symbols`). `cpu`
otherwise. The two contract-named anchors land as required: `conversation_copy_streams_test` (#137 in the §389
indexing) and `expert_cache_segmented_test` (#78) are both `gpu`.

### Two premise conflicts, raised before the expensive arm

1. **`native_expert_parity*` is not CUDA-free.** §390 lists it among "pure-CPU tests trapped in serial Pass A", but
   `engine/src/kernels/native_expert_parity.cpp` includes `cuda_runtime.h` (line 39), calls `cudaMalloc`/`cudaMemcpy`
   (lines 380-427) and runs the GPU expert kernels against the CPU reference in the block commented "(c) the GPU".
   It also links `${_strata_gpu_runtime_target}` (`engine/CMakeLists.txt:666`). The label follows the contract's
   explicit family instruction (`cpu`, so Pass B `-j 8` runs it) because the §389 rig already ran all 63 entries in
   its parallel pass without device contention (185.5 s summed, 63 entries, `/var/tmp/m2b-logs/ctest-passB.log`).
   Labelling the family `gpu` instead would add ~185 s to the serial pass and put the fast path at ~350 s against a
   180 s bar.
2. **The 480 s full-run bar is below the measured cost of the tests it keeps.** See §5.

## 3. Pair-count table (coverage before vs after)

| family | ctest entries before | ctest entries after | checks executed before | checks executed after |
|---|---|---|---|---|
| `native_expert_parity` synthetic pairs — base group | 9 | 1 (`native_expert_parity_base`) | 9 pairs | 9 pairs |
| `native_expert_parity` synthetic pairs — v31 group | 24 | 1 (`native_expert_parity_v31`) | 24 pairs | 24 pairs |
| `native_expert_parity` synthetic pairs — round-0214 group | 28 | 1 (`native_expert_parity_new`) | 28 pairs | 28 pairs |
| `native_expert_parity` trellis pairs (plain + Hadamard; needs `-DSTRATA_GGML_DIR`) | 2·N | 1 (`native_expert_parity_hadamard`) | N plain + N folded | N plain + N folded |
| `native_expert_parity_q5_1_min`, `_bf16_embd` | 2 | 2 | 2 modes | 2 modes |
| `native_expert_parity_refuses_q6_K` (`WILL_FAIL`) | 1 (conditional) | 1 (conditional) | 1 refusal | 1 refusal |
| `prefill_fused_iq_test` disjoint format-pair opt-ins | 6 (`_q50 _kq _q8d _q8gu _q6k _tq`) | 1 (`_formats`) | 6 format groups | 6 format groups |
| `prefill_fused_iq_test` kernel-variant postures | 10 (`default _nt256 _f16 _ws _sm75 _tqh _kqbits _hostblobs _nvfp4 _q2n`) | 10 | 10 postures | 10 postures |
| `prefill_fused_q36_test`, `_hostblobs` | 2 | 2 | 2 | 2 |
| `native_arithmetic_parity*` (8) and `iq_multi_parity*` (4) | 12 | 12 | left separate, per contract | left separate |
| **registered total** | **339** | **276** | | |

On this configure the folded sweeps registered as (from `build-t1/CTestTestfile.cmake`):
`native_expert_parity_base` 9 pairs / TIMEOUT 1080, `native_expert_parity_v31` 24 pairs / 4320,
`native_expert_parity_new` 28 pairs / 8400 — 61 pairs, exactly the 61 pair entries the family registered before, and
`prefill_fused_iq_test_formats` carries the six `--only` filters of the six entries it replaces
(`Q5_0`, `K / Q`, `S / Q8_0`, `Q8_0 / Q8_0`, `Q6_K + Q8_0`, `+ T`) with
`ENVIRONMENT STRATA_PF_FUSED_Q50=1;…_KQ=1;STRATA_MMQ_KQ=1;…_Q8D=1;…_Q8GU=1;…_Q6K=1;…_TQ=1` and TIMEOUT 3900 (the
sum of the six it replaces).

Coverage mechanics: `native_expert_parity --synthetic` now accepts several pair specs (space-separated, one
comma-separated list, or the mode flag repeated) and keeps the seed every single-pair entry used — their pair sat at
`argv[2]`, so `seed = 2` reproduces the same random blob and routing. Each pair prints `pair GU/DOWN: ok|FAIL` and the
sweep ends with `native_expert_parity: N of M pairs failed: <list>` / `all M pairs passed`, so a folded entry cannot
hide which format went bad. `prefill_fused_iq_test --only=` is repeatable and a pair runs when any filter names it;
`--edge` is the widest posture of the six folded entries, so the group that did not carry it (`_q50`) now also runs
the edge shapes — a superset, never a dropped pair. `--no-timing` was added to the five entries that ran Part-2
micro-benchmark sweeps by default (`prefill_fused_iq_test`, `_f16`, `_nt256`, `_nvfp4`, `prefill_fused_q36_test`);
`--timing` asks for them back by name, and `prefill_fused_q36_test_hostblobs` still runs its timing part.

## 4. Gate verdicts

### G1 PURITY — PASS (measured by this worker, zero GPU load, 2026-12-15T16:10:52Z → 16:12Z)

Diff scope: the five files in §1, all inside the authorized set.

Section extracts (`objcopy -O binary --only-section=<sec> <in> <out>`, never a single-file-argument `objcopy` on a
built artifact), baseline `32c61511` vs tip `caaac16f`, all identical:

| artifact | section | md5 (both builds) |
|---|---|---|
| `hydragen_v2_serve` | `.text` | `769e36cad28709d1fb0bb8680cef3009` |
| `hydragen_v2_serve` | `.rodata` | `83cac75b9231a1b7fe618bc5d910fd05` |
| `hydragen_v2_core_test` | `.text` | `5b776262c97234dd80c01481f6f69e01` |
| `hydragen_v2_core_test` | `.rodata` | `845745acf0dd4c69bdeb15b004c589b5` |
| `hydragen_v2_serve` (whole file) | — | `f766e4587f214da98dc1148429241bfb` |
| `hydragen_v2_core_test` (whole file) | — | `566593257a4676267f13cfb1075cfced` |
| `libhydragen_v2_core.a` (whole file) | — | `51375b2f42f4e01d7d32c2f3b53f6cc4` |

`libhydragen_v2_core.a` member-by-member: `diff sections-baseline/core-manifest.txt sections-stage2/core-manifest.txt`
printed nothing — 22 objects, every `.text` and `.rodata` byte-identical, in `ar t` order. Capture script
`/var/tmp/t1-logs/t1_sections.sh`, md5 `b1f1c152ee847248c808ce92716b8b82`.

Re-run at the banked tip (`/var/tmp/t1-logs/t1_tip3.sh`, md5 in `md5-drivers.txt`; zero GPU; it checks out the tip,
prints the `32c61511..HEAD` scope, re-captures every section and re-runs both dry-runs): scope 6 files (all inside the
authorized 10), the same four section md5s `IDENTICAL`, `G1 core manifest: 22 objects byte-identical at the tip`, and
the three whole-artifact md5s unchanged (`f766e4587f214da98dc1148429241bfb`,
`566593257a4676267f13cfb1075cfced`, `51375b2f42f4e01d7d32c2f3b53f6cc4`).

### G2 FULL / G3 FAST — STAGED, NOT ARMED (bank-then-arm law)

Drivers staged on ms01, `bash -n` clean, md5 recorded:

| arm driver | md5 |
|---|---|
| `/var/tmp/t1-logs/t1_g2_full.sh` | `6a564c3ebe2d3c95aeae9cb4c505a1ad` |
| `/var/tmp/t1-logs/t1_g3_fast.sh` | `25d5e31de316bae292ae35ae9fb3d264` |

The supporting scripts already run (`t1_setup_baseline.sh`, `t1_stage2_build.sh`, `t1_sections.sh`, `t1_tip3.sh`) have
their md5s listed in `/var/tmp/t1-logs/md5-drivers.txt` on the rig rather than in this packet, because that file is the
one place their names and hashes are kept together and it is regenerated after every staging edit.

Both arm drivers read the tip they must run against from `/var/tmp/t1-logs/banked-tip.txt` rather than hard-coding it,
so their md5s stay valid across the last documentation commits; that file holds the tip coordination arms against.

Quiesce pre-checks at staging time (16:12Z): no `hydragen_v2_*` process, GPU 9 MiB used / 0 % util, MemAvailable
58 GiB, `~/g9/bench.lock` absent. Both drivers re-check all four thresholds, settle 20 s, re-check, take the bench
lock with noclobber and a `t1-g2`/`t1-g3` holder tag, assert the tree is at the banked tip, and write a `DONE` line
into the single status file `/var/tmp/t1-logs/g23.status` on the pass branch and on every fail branch.

`tools/gate1_run.sh` (committed blob md5 `b8870375f0cbcb8216d7369cb8105455` at tip `50f621a5`) enforces, in order:
R1 quiesce; the partition invariant `count(-L gpu) + count(-L cpu) == count(all)` with an empty intersection; the
diff-trigger law; Pass A `-L gpu [-LE slow_kernel] -j 1`; Pass B `-L cpu -j 8`; the failing-name set resolved through
`ctest -N` of the same selection and asserted equal to `{ple_parity, cuda_spill_guard}` filtered to the selection; and
process-group teardown (`setsid` per pass, TERM-then-KILL on the group, plus a scan for any surviving `watch_restarts`
watcher) that fails the run if anything it started is alive at exit.

### Diff-trigger dry-runs — measured, zero GPU, zero tests (2026-12-15T16:2xZ, `/var/tmp/t1-logs/dry-off.out`, `dry-on.out`)

```
GATE1 labels: registered=276 gpu=118 cpu=158 slow_kernel=16 gpu_and_cpu=0 unlabeled=0
GATE1 diff: 5 file(s) changed vs 32c61511; production trigger: none
GATE1 pass A: ctest -L gpu -LE slow_kernel -j 1 (fast path: no production kernel/prefill change since 32c61511)
GATE1 pass B: ctest -L cpu -j 8
GATE1 DRY-RUN: slow_kernel=OFF - nothing was run
GATE1 RC=0
```

with `--base-ref 32c61511^1` (the §389 merge against its first parent, which is where the M2-B kernel work enters the
history — `0437846b..HEAD` is empty because the merge tree equals its second parent's tree):

```
GATE1 diff: 18 file(s) changed vs 32c61511^1; production trigger: engine/src/kernels/cuda/qsa_decode_attn.cu engine/src/kernels/cuda/qsa_prompt_attn.cu
GATE1 pass A: ctest -L gpu -j 1 (slow_kernel INCLUDED, changed: engine/src/kernels/cuda/qsa_decode_attn.cu engine/src/kernels/cuda/qsa_prompt_attn.cu)
GATE1 DRY-RUN: slow_kernel=ON - nothing was run
GATE1 RC=0
```

The partition invariant line is the same in both runs: 276 registered, 118 + 158 = 276, intersection 0, unlabeled 0.
Note what did *not* flip the trigger: `engine/src/kernels/native_expert_parity.cpp` is under `engine/src/kernels/` yet
matches the contract's own harness exclusion `_(test|parity)[^/]*\.(cpp|cu)$`, so editing it never selects the slow
arm. That is the contract's rule applied literally; if the intent was "anything physically inside `src/kernels/`",
one regex in `tools/gate1_run.sh` changes it.

## 5. Wall-time model

The per-test times below were read from the §389 campaign's own logs (`/var/tmp/m2b-logs/ctest-passA.log`,
`ctest-passB.log`, read-only; not produced by this worker) and reproduce the contract's baseline: pass A 54 tests
1013.18 s, pass B 285 tests 39.50 s, total 1052.7 s.

| group | measured cost | where it goes after T1 |
|---|---|---|
| `prefill_fused_iq_test*` (16 entries) | 585.5 s | 11 entries, all `gpu;slow_kernel` |
| `prefill_fused_q36_test*` (2 entries) | 63.5 s | `gpu;slow_kernel` |
| `gemm_w16_parity` + `native_i8_parity` + `pf_wmma_parity` | 202.4 s | `gpu;slow_kernel` |
| **`slow_kernel` total after the fold** | **851.5 s** | serial Pass A only in the full arm |
| `pool_determinism` / `ple_reader_stress` / `quant_parity` (+ 3 small) | 117.1 s | moved to `cpu` → Pass B `-j 8` |
| `native_expert_parity*` (63 entries) | 185.5 s summed | folded to 5 `cpu` entries → Pass B `-j 8` |
| CUDA-source parity tests §389 ran in parallel | 101.2 s summed (75 tests) | now `gpu` → serial Pass A |

Projected fast path (G3): Pass A ≈ 145.8 s (44.6 s of the old pass A that is neither `cpu` nor `slow_kernel`, plus the
101.2 s of newly-serial CUDA parity tests); Pass B ≈ 41-65 s at `-j 8`. Total ≈ 190-210 s against a 180 s bar — close
enough that the arm decides, and the newly-serial 75 tests are the term that puts it over.

Projected full path (G2): the serial pass cannot go below the `slow_kernel` families' measured 851.5 s, and the fold
plus `--no-timing` only removes work inside them. Full Pass A = 1013.1 − 117.1 (moved to `cpu`) + 101.2 (newly serial)
= **997.2 s** before any saving. Crediting 50 % of the 341.1 s of micro-benchmark entries the `--no-timing` flags
remove, plus ~30 s of saved process startup from the format fold, lands the full arm near **800 s**; even a 70 % cut
lands near 730 s. The 480 s bar is not reachable while the full arm is `-j 1` over the slow families — it would need
those families run in parallel (two `prefill_fused_*` processes contend for the 12 GB card) or restated. This is
stated before the arm, not after it.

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

## 7. Left open

- G2 and G3 arms: staged, md5-banked, awaiting coordination's ARM GO. The 480 s full bar and the 180 s fast bar are
  at risk for the reasons in §5; the decision (restate the bar, or let the full arm run its slow families in
  parallel) belongs to coordination before the arm is burned.
- Whether `native_expert_parity*` stays `cpu` (contract's explicit family instruction, and what the §389 rig already
  did) or moves to `gpu` (the general "touches CUDA ⇒ gpu" law, contradicted by the code at
  `native_expert_parity.cpp:39,380-427`). One name-list line either way.
- The closure ledger entry (§390 counter 240) is coordination's to bank; this branch does not touch `docs/CHANGES.md`.
