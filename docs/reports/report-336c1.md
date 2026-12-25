# §336-C1 Decode Parity Core — worker report

Worker: Hermes (dace worktree), 2026-12-08/09. Branch `feat/decode-parity-336c1` off `hydragen-v2 @ 10e9ab46`.
Task `task_cd20916d85c7`, dispatch `ctx_31a7dd310cd8`.

## 1. What shipped (code)

Commits on the branch (both pushed to origin and to the Linux RTX 3080 Ti 12 GB test host gate tree):

| commit | content |
|---|---|
| `13aeb347dd1bee654c0d1380ec4cc2cb46ec85f1` | the four §336-C1 switches + the prime-breakdown diagnostic |
| `e1fd56b36f98931d086e86147b679ee9483f9300` | amendment: `HYDRAGEN_V2_PCIE_FRAC=0` is an explicit OFF |

Authorized file set honored exactly: `engine/include/hydragen/composition.hpp`,
`engine/src/hydragen/composition.cpp`, `engine/src/hydragen/hydragen_v2_serve.cpp`
(+323/-54 at 13aeb347; +2/-1 at e1fd56b3). Zero CMake edits, zero `engine/src/core/` edits,
zero `bulk_prefill.cpp` edits.

Switches (all `env_bool`, default ON, `=0` restores the `10e9ab46` bytes):

1. `HYDRAGEN_V2_SM86_PERF` — before the model opens, on sm_86 (`prop.major==8 && prop.minor==6`) and unless
   `STRATA_SM86_PERF=0`, sets the six bitwise-exact members of the shipped table
   (`STRATA_CPU_IQ_ALL_EXACT1`, `STRATA_ATTN_DAILY`, `STRATA_GR_UP75`, `STRATA_GU_SWIGLU`, `STRATA_QSA_ROWS`,
   `STRATA_B6_MMVQ_ROWS`) with non-overwriting writes (`setenv(k,"1",0)` / `_putenv_s` only when unset), then
   prints one banner line naming what it set and what it kept. `nv_defaults.cpp:39-44` is a read-only
   reference; `STRATA_ADAPT_LAG` / `STRATA_SIDE_MIXER` are deliberately excluded.
2. `HYDRAGEN_V2_DEC_FAST` — (a) drops the blocking `cudaEventSynchronize(ev_hit_b_)` in the hit path
   (`HYDRAGEN_V2_HIT_TIMING=1` asks for it back; events stay recorded so the census still reads);
   (b) replaces the host miss-zeroing loop + full `copy_from_mapped` with
   `sk::copy_rows_from_mapped(parts_dev_, y_dev, n*K, N, plan_dev_+4+(sink_.cap+1), plan_dev_+1, s)`;
   (c) folds `moe_hit_add` into `sk::native_moe_combine_multi_hits_added` when the support probe allows
   (k=10 vec4, 1 < n <= 8, `STRATA_DEC_BATCH` on), else the exact `10e9ab46` add-then-combine pair.
3. `HYDRAGEN_V2_PCIE_STAGED` — the PCIe expert share runs `pcie_mode 2`: `open()` allocates one staging
   buffer (`kPcieStagingBlobs = 16` blobs, `HYDRAGEN_V2_PCIE_CAP` overrides), `publish_hit_plan` runs
   `sk::fetch_blobs` + `sk::rebase_ptrs` stream-ordered ahead of the grouped PCIe launch. `=0` keeps
   `pcie_mode 1` (direct arena reads). The §329 hold-off on `--pcie-frac` lifts only under this switch;
   `--tier-rebalance` stays behind `HYDRAGEN_V2_LEVERS`. **SHIPPED DEFAULT `o.pcie_frac` stays 0.0.**
4. `HYDRAGEN_V2_CKPT_STREAM` — `save_state`/`load_state` take an optional `cudaStream_t` (serve passes
   `E.ex.stream()`); with it, the two device-wide `cudaDeviceSynchronize()` calls become one
   `cudaStreamSynchronize(s)` and the copies ride that stream. `=0` restores the device-wide path.
5. Diagnostic: `v2 tele prime-breakdown:` — one line per bulk-prefilled request, armed by
   `HYDRAGEN_V2_TELE` / `HYDRAGEN_V2_PF_STAGE` / `HYDRAGEN_V2_DECODE_TELE`.

Amendment e1fd56b3 (why): the campaign rig's serve line carries `--pcie-frac 0.5`, and the candidate's
hold-off no longer zeroes it when `PCIE_STAGED` is on, so an arm that wants `pcie_frac 0.0` must be able to
say so — the original `if (v > 0.0)` made `HYDRAGEN_V2_PCIE_FRAC=0` a no-op and would have armed PCIe on
arm1 and on the arm-1 parity posture.

## 2. Harness (new copies in my tree; §336-B2 scripts used read-only as templates)

`/var/tmp/hydragen-336c1/`: `build336c1.sh`, `p336c1_units.sh`, `p336c1_parity.py`, `board336c1.sh`,
`gate336c1.py`, `chain336c1.sh`, `report_paired336c1.py`.

Harness deltas vs the §336-B2 templates, disclosed verbatim:
- (a) the board's clean-env block additionally unsets the seven §336-C1 keys plus `HYDRAGEN_V2_TELE`,
  `HYDRAGEN_V2_DECODE_TELE` and the six sm_86 exact-switch keys, so nothing is inherited;
- (b) arm1 pins `HYDRAGEN_V2_PCIE_FRAC=0` (see the amendment above);
- (c) the evidence greps add the §336-C1 prints (switch banner, sm_86 table line, PCIe-share banner, §329
  hold-off line, `pcie entries/groups` census tail, prime-breakdown lines, the six-field `v2 tele windows`
  split);
- (d) `report_paired336c1.py` is a copy of `report_paired336b2.py` with `BASE = "c1ctl"`;
- (e) the parity script runs 10 arms (5 per posture) instead of 4, because §336-C1 has three identity
  clauses instead of one, and it additionally POPs the six sm_86 keys so an inherited value cannot defeat
  the non-overwriting evidence;
- (f) `DONE-CHAIN-336C1` / `DONE-CHAIN-336C1-GATEFAIL` sentinels on both branches.

Binaries (md5, recorded at build and at every lock-take):

| binary | md5 |
|---|---|
| candidate `build-c1/hydragen_v2_serve` | `82edc0446526f71a2505c278030495d9` |
| candidate `build-c1/hydragen_v2_core_test` | `6bf07113421b9bba6964ff41d36afecf` |
| ctl `build-c1ctl/hydragen_v2_serve` | `6d138db3bdae7ea86a8baf8e3b6a88a3` |
| ctl `build-c1ctl/hydragen_v2_core_test` | `629288c979ca517faee3cf16ac89a58a` |

Source md5 in the candidate tree at build time: `composition.hpp 665782b2aedab67e8044a95ffc58eb7f`,
`composition.cpp 0bd363e3df7f21480b2fc51435ffeb5c`, `hydragen_v2_serve.cpp 159ae10a17a9c87b3ac6e4babc0247a1`,
`git HEAD e1fd56b36f98931d086e86147b679ee9483f9300`. Both trees were materialized by pushing the branch tip
over ssh into `/var/tmp/hydragen-336c1-git` (bare) and cloning from it, so the built blob is the committed
blob. Build line: `-DCMAKE_CUDA_ARCHITECTURES=86-real`, CUDA 13.1, Ninja, otherwise the §336-B2 line verbatim.

## 3. Gate table

The chain ran `gate336c1.py` as written and wrote `gate-336c1.txt` (`FAILS=7 / 36`). One of those seven
was a harness bug of mine: the six-field split pattern looked for `v2 tele windows N rows R host ...` but the
engine prints `v2 tele win <windows> rows <rows> | ms/window: host ... pub_wait ... upload ... combine ... exec ...`,
so the upload clause had no data. I did not edit the live script; I made `gate336c1b.py` (via
`fix_gate336c1b.py`, two pattern fixes only, disclosed) and re-ran it over the same arm logs into
`gate-336c1b.txt`. That table is the one below: **FAILS=6 / 36**, and one of the six (UNITS) is a harness
artifact, argued in section 5.

```
UNITS 337/339 failing set exactly {#142 ple_parity, #338 cuda_spill_guard} + test_release_free passing inside #164 hydragen_v2_core_unit                                            FAIL   337/339 failing=['142:ple_parity', '338:cuda_spill_guard'] core_unit_passed=True release_free_group_seen=False  [337/339, {#142,#338}, test_release_free inside #164]
PARITY (a) OFF-identity 2/2: all four flags =0 (pcie_frac=0) byte-identical to 10e9ab46 both postures, 0 NaN                                                                        PASS   pinned 8c14097c==8c14097c, unset 5994c3dc==5994c3dc, nan=0  [2/2 byte-identical, 0 NaN]
PARITY (b) Arm-1 ON-vs-OFF 2/2: SM86_PERF=1 DEC_FAST=1 CKPT_STREAM=1 (pcie_frac=0) byte-identical to 10e9ab46 both postures                                                         PASS   pinned 8c14097c==8c14097c, unset 5994c3dc==5994c3dc, nan=0  [2/2 byte-identical, 0 NaN]
PARITY (c) staged-vs-Direct PCIe identity 2/2: PCIE_FRAC=0.50 PCIE_STAGED=1 (mode2 cap16) byte-identical to PCIE_STAGED=0 LEVERS=1 PCIE_CAP=16 (mode1 cap16), both postures, 0 NaN  PASS   pinned 0da7cce7==0da7cce7, unset beb2313a==beb2313a, nan=0  [2/2 byte-identical, 0 NaN]
INTEGRITY c1-a1: canary 5/5                                                                                                                                                         PASS   5/5  [5/5]
INTEGRITY c1-a1: c1_fill 1.00 c4_fill 1.00                                                                                                                                          PASS   1.00/1.00  [1.00/1.00]
INTEGRITY c1-a1: verify_mismatch 0                                                                                                                                                  PASS   checked 247 mismatch 0  [0]
INTEGRITY c1-a1: oom 0 warn_2065 0 leaks 0 cross_leaks 0 double_gives 0 plan_rejects 0 refused 0                                                                                    PASS   {'oom_lines': 0, 'warn_2065': 0, 'leaks': 0, 'cross_leaks': 0, 'spin': 0, 'refused': 0, 'plan_rejects': 0, 'double_gives': 0}  [all 0]
INTEGRITY c1-a1: live_slots_min >= 3,250                                                                                                                                            PASS   3364  [>=3250]
INTEGRITY c1-a1: elasticity grow-back intact (releases>0, tier grows back at C4 close)                                                                                              PASS   releases=102 grow_n=2 grown=[(3338, 3785, 3792), (3785, 3791, 3792)] pool=  [releases>0 and grow-back fires]
INTEGRITY c1-a2: canary 5/5                                                                                                                                                         PASS   5/5  [5/5]
INTEGRITY c1-a2: c1_fill 1.00 c4_fill 1.00                                                                                                                                          PASS   1.00/1.00  [1.00/1.00]
INTEGRITY c1-a2: verify_mismatch 0                                                                                                                                                  PASS   checked 252 mismatch 0  [0]
INTEGRITY c1-a2: oom 0 warn_2065 0 leaks 0 cross_leaks 0 double_gives 0 plan_rejects 0 refused 0                                                                                    PASS   {'oom_lines': 0, 'warn_2065': 0, 'leaks': 0, 'cross_leaks': 0, 'spin': 0, 'refused': 0, 'plan_rejects': 0, 'double_gives': 0}  [all 0]
INTEGRITY c1-a2: live_slots_min >= 3,250                                                                                                                                            PASS   3345  [>=3250]
INTEGRITY c1-a2: elasticity grow-back intact (releases>0, tier grows back at C4 close)                                                                                              PASS   releases=120 grow_n=2 grown=[(3319, 3768, 3792), (3768, 3791, 3792)] pool=  [releases>0 and grow-back fires]
INTEGRITY c1-a3: canary 5/5                                                                                                                                                         PASS   5/5  [5/5]
INTEGRITY c1-a3: c1_fill 1.00 c4_fill 1.00                                                                                                                                          PASS   1.00/1.00  [1.00/1.00]
INTEGRITY c1-a3: verify_mismatch 0                                                                                                                                                  PASS   checked 247 mismatch 0  [0]
INTEGRITY c1-a3: oom 0 warn_2065 0 leaks 0 cross_leaks 0 double_gives 0 plan_rejects 0 refused 0                                                                                    PASS   {'oom_lines': 0, 'warn_2065': 0, 'leaks': 0, 'cross_leaks': 0, 'spin': 0, 'refused': 0, 'plan_rejects': 0, 'double_gives': 0}  [all 0]
INTEGRITY c1-a3: live_slots_min >= 3,250                                                                                                                                            PASS   3319  [>=3250]
INTEGRITY c1-a3: elasticity grow-back intact (releases>0, tier grows back at C4 close)                                                                                              PASS   releases=120 grow_n=2 grown=[(3319, 3768, 3792), (3768, 3791, 3792)] pool=  [releases>0 and grow-back fires]
MECH Arm1 ckpt saves wall <= 800 ms (from 1,830)                                                                                                                                    FAIL   1683 ms (v2 tele ckpt: saves 1683 ms 9.1 | loads 62 ms 2.6)  [ctl 1720 ms]  [<=800 (from 1830)]
MECH T=4 mean window <= ctl - 3.0 ms                                                                                                                                                PASS   arm1 46.13 ms (n=1983) vs ctl 49.80 ms (n=1985) -> delta -3.67  [<= ctl - 3.0]
MECH C4 dec > ctl (arm1)                                                                                                                                                            PASS   arm1 57.3 vs ctl 53.9  [> ctl]
MECH C4 wall < ctl (arm1)                                                                                                                                                           PASS   arm1 128.5 s vs ctl 137.0 s  [< ctl]
SPEED c1-a1: PRIME >= 1,850 non-regression                                                                                                                                          PASS   1868.3 tok/s (ctl 1856.5)  [>=1850]
SPEED c1-a2: PRIME >= 1,850 non-regression                                                                                                                                          PASS   1869.7 tok/s (ctl 1856.5)  [>=1850]
SPEED c1-a3: PRIME >= 1,850 non-regression                                                                                                                                          PASS   1864.0 tok/s (ctl 1856.5)  [>=1850]
SPEED best PCIe arm (c1-a2): pcie_entries>0 and pcie_groups>0                                                                                                                       PASS   entries=233593 groups=224474 (a2 233593/224474, a3 421421/400558)  [>0, >0]
SPEED best PCIe arm (c1-a2): v2 tele upload controlled (no mode-1 10.87 ms/win blowup)                                                                                              PASS   upload ms/window: ctl 1.23 a1 0.27 a2 0.29 a3 0.31 (the §328f mode-1 blowup figure was 10.87)  [<=3.0 ms/win, reported verbatim]
SPEED best PCIe arm (c1-a2): C4 dec >= 65.0                                                                                                                                         FAIL   57.9 (a2 57.9, a3 55.0; ctl 53.9)  [>=65.0]
SPEED best PCIe arm (c1-a2): fleet >= 70.0                                                                                                                                          FAIL   64.7 (a2 64.7, a3 61.2; ctl 59.8)  [>=70.0]
SPEED best PCIe arm (c1-a2): wall <= 122.0 s                                                                                                                                        FAIL   126.7 s (a2 126.7, a3 134.0; ctl 137.0)  [<=122.0]
SPEED best PCIe arm (c1-a2): g4_perreq <= 12.0%                                                                                                                                     FAIL   14.19 pct (a2 14.19, a3 13.63; ctl 13.36)  [<=12.0]
ARM4 warrant: Arm3 beats Arm2 monotonically on C4 dec AND wall AND T=4 pool > GPU wait        n/a    dec 55.0>57.9 wall 134.0<126.7 pool 18.08>gpu 48.00  [optional Arm4 0.65 gate]
FAILS=6 / 36 BINDING clauses
```

The as-run table (`/var/tmp/hydragen-336c1/gate-336c1.txt`) reported the same clauses with the upload clause
failing on missing data: `FAILS=7 / 36`.

## 4. Verbatim diagnostic lines

Every line below is copied out of the arm log it names
(`/var/tmp/opt328/logs/strata-<slug>-fix.log`), unedited.

```
=== c1ctl
-- T=4 histogram line:
v2 tele T=4 n=1985 host 49.80 gpu 49.41 pool 22.71 ms/window
-- six-field split (last dump):
v2 tele win 4168 rows 11356 | ms/window: host 37.27 gpu 37.39 pool 15.14 pub_wait 12.96 upload 1.23 combine 0.20 exec 6.04 | resident pairs 3785
-- ckpt:
v2 tele ckpt: saves 1720 ms 9.3 | loads 62 ms 2.6
-- census:
v2 serve census: windows 4168 rows 11356 mean 35.85 ms/window requests 23 refused 0 spin_wait_nodes 0 split_violations 0 leaks 0
-- expert census:
v2 serve expert: hit 4545607 look 5450880 rate 83.39% hit_layers 200009 started 200007 overlapped 71786 | pool 63100.5 ms over 545088 calls (0.116 ms/call) gpu_hit 19971.7 ms | residency epochs 4186 swaps 64356 copy 108702.7 MiB counts window 240 bulk 0 (rank window) | pcie entries 0 groups 0
-- prime-breakdown (first 2 + largest tok):
=== c1-a1
-- T=4 histogram line:
v2 tele T=4 n=1983 host 46.13 gpu 45.73 pool 22.52 ms/window
-- six-field split (last dump):
v2 tele win 4166 rows 11312 | ms/window: host 34.70 gpu 34.83 pool 14.87 pub_wait 11.75 upload 0.27 combine 0.19 exec 5.96 | resident pairs 3785
-- ckpt:
v2 tele ckpt: saves 1683 ms 9.1 | loads 62 ms 2.6
-- census:
v2 serve census: windows 4166 rows 11312 mean 33.31 ms/window requests 23 refused 0 spin_wait_nodes 0 split_violations 0 leaks 0
-- expert census:
v2 serve expert: hit 4514131 look 5429760 rate 83.14% hit_layers 199913 started 199911 overlapped 60589 | pool 61951.7 ms over 542976 calls (0.114 ms/call) gpu_hit 12946.7 ms | residency epochs 4184 swaps 63721 copy 107602.3 MiB counts window 240 bulk 0 (rank window) | pcie entries 0 groups 0
-- prime-breakdown (first 2 + largest tok):
v2 tele prime-breakdown: tok=16763 bulk_tok=16704 tail_tok=59 | open=44.7 chunks=8048.9 ck_save=96.1 close=108.4 tail_win=743.5 head_emit=0.3 total=8945.7
v2 tele prime-breakdown: tok=16763 bulk_tok=16704 tail_tok=59 | open=44.7 chunks=8048.9 ck_save=96.1 close=108.4 tail_win=763.7 head_emit=0.6 total=8966.2
=== c1-a2
-- T=4 histogram line:
v2 tele T=4 n=1981 host 45.13 gpu 44.72 pool 20.84 ms/window
-- six-field split (last dump):
v2 tele win 4165 rows 11368 | ms/window: host 34.40 gpu 34.53 pool 14.10 pub_wait 12.11 upload 0.29 combine 0.19 exec 6.04 | resident pairs 3768
-- ckpt:
v2 tele ckpt: saves 1676 ms 9.1 | loads 61 ms 2.6
-- census:
v2 serve census: windows 4165 rows 11368 mean 33.01 ms/window requests 23 refused 0 spin_wait_nodes 0 split_violations 0 leaks 0
-- expert census:
v2 serve expert: hit 4552337 look 5223047 rate 87.16% hit_layers 199920 started 199918 overlapped 105856 | pool 58718.3 ms over 545664 calls (0.108 ms/call) gpu_hit 36283.0 ms | residency epochs 4183 swaps 63527 copy 107422.9 MiB counts window 240 bulk 0 (rank window) | pcie entries 233593 groups 224474
-- prime-breakdown (first 2 + largest tok):
v2 tele prime-breakdown: tok=16763 bulk_tok=16704 tail_tok=59 | open=43.7 chunks=8057.8 ck_save=95.2 close=107.9 tail_win=727.8 head_emit=0.3 total=8937.5
v2 tele prime-breakdown: tok=16763 bulk_tok=16704 tail_tok=59 | open=43.7 chunks=8057.8 ck_save=95.2 close=107.9 tail_win=750.9 head_emit=0.6 total=8960.9
=== c1-a3
-- T=4 histogram line:
v2 tele T=4 n=1976 host 48.30 gpu 48.00 pool 18.08 ms/window
-- six-field split (last dump):
v2 tele win 4176 rows 11433 | ms/window: host 36.24 gpu 36.42 pool 12.23 pub_wait 15.76 upload 0.31 combine 0.19 exec 5.96 | resident pairs 3768
-- ckpt:
v2 tele ckpt: saves 1694 ms 9.2 | loads 61 ms 2.6
-- census:
v2 serve census: windows 4176 rows 11433 mean 34.87 ms/window requests 23 refused 0 spin_wait_nodes 0 split_violations 0 leaks 0
-- expert census:
v2 serve expert: hit 4518436 look 5066419 rate 89.18% hit_layers 200448 started 200445 overlapped 179404 | pool 51075.9 ms over 548784 calls (0.093 ms/call) gpu_hit 2572.9 ms | residency epochs 4194 swaps 65142 copy 109609.5 MiB counts window 240 bulk 0 (rank window) | pcie entries 421421 groups 400558
-- prime-breakdown (first 2 + largest tok):
v2 tele prime-breakdown: tok=16763 bulk_tok=16704 tail_tok=59 | open=43.4 chunks=8049.7 ck_save=95.2 close=108.0 tail_win=764.3 head_emit=0.3 total=8965.6
v2 tele prime-breakdown: tok=16763 bulk_tok=16704 tail_tok=59 | open=43.4 chunks=8049.7 ck_save=95.2 close=108.0 tail_win=784.6 head_emit=0.6 total=8986.2
```

### Elasticity census lines (all four arms)

```
c1ctl  v2 serve vram pool: chunk 2.00 MiB budget 3206 minted 362 free 26 kv 336 state 0 cache 0 takes 1072 gives 736 double_gives 0 refused_floor 0 refused_budget 0 releases 102
c1ctl  v2 vram grow-back (336-B2): grew expert tier (6302 MiB -> 6314 MiB, 3785 -> 3791/3792 live slots, refilled 6 in 0.5 ms); card free 755 -> 743 MiB
c1-a1  v2 serve vram pool: chunk 2.00 MiB budget 3206 minted 362 free 26 kv 336 state 0 cache 0 takes 1072 gives 736 double_gives 0 refused_floor 0 refused_budget 0 releases 102
c1-a1  v2 vram grow-back (336-B2): grew expert tier (6302 MiB -> 6314 MiB, 3785 -> 3791/3792 live slots, refilled 6 in 0.5 ms); card free 755 -> 743 MiB
c1-a2  v2 serve vram pool: chunk 2.00 MiB budget 3206 minted 344 free 8 kv 336 state 0 cache 0 takes 1072 gives 736 double_gives 0 refused_floor 0 refused_budget 0 releases 120
c1-a2  v2 vram grow-back (336-B2): grew expert tier (6266 MiB -> 6314 MiB, 3768 -> 3791/3792 live slots, refilled 23 in 0.6 ms); card free 791 -> 743 MiB
c1-a3  v2 serve vram pool: chunk 2.00 MiB budget 3206 minted 344 free 8 kv 336 state 0 cache 0 takes 1072 gives 736 double_gives 0 refused_floor 0 refused_budget 0 releases 120
c1-a3  v2 vram grow-back (336-B2): grew expert tier (6266 MiB -> 6314 MiB, 3768 -> 3791/3792 live slots, refilled 23 in 0.5 ms); card free 791 -> 743 MiB
```

### Switch banners (arm c1-a1, first lines of the run)

```
hydragen v2 serve: sm_86 exact-switch table (nv_defaults.cpp:39-44) - set STRATA_CPU_IQ_ALL_EXACT1 STRATA_ATTN_DAILY STRATA_GR_UP75 STRATA_GU_SWIGLU STRATA_QSA_ROWS STRATA_B6_MMVQ_ROWS
hydragen v2 composition: 336-C1 switches - DEC_FAST 1 HIT_TIMING 0 PCIE_STAGED 1 CKPT_STREAM 1 (0 = the 10e9ab46 path)
```

### Board scoreboard (`report_paired336c1.py`, BASE = c1ctl; the ctl column is printed twice by that script)

```
field           c1ctl          c1ctl          c1-a1          c1-a2          c1-a3
prime_tps         1856.5         1856.5         1868.3         1869.7         1864.0
prime_ttft         9029.0         9029.0         8972.0         8966.0         8993.0
c1_dec           46.1           46.1           48.3           47.6           46.9
c1_fleet           39.8           39.8           41.6           41.1           40.1
c1_wall           51.5           51.5           49.3           49.8           51.0
c4_dec           53.9           53.9           57.3           57.9           55.0
c4_fleet           59.8           59.8           63.8           64.7           61.2
c4_wall          137.0          137.0          128.5          126.7          134.0
g4_perreq          13.36          13.36          14.41          14.19          13.63
g4_gap_ms          67260          67260          67913          65850          66974
expert_rate          83.39          83.39          83.14          87.16          89.18
churn_mib       108702.0       108702.0       107602.0       107422.0       109609.0
swaps           64356          64356          63721          63527          65142
epochs           4186           4186           4184           4183           4194
bulk_tps         1384.1         1384.1         1388.8         1388.5         1421.5
bulk_rows          41792          41792          41920          41856          43264
bulk_wall        30194.9        30194.9        30184.6        30143.9        30436.0
windows           4168           4168           4166           4165           4176
mean_win          35.85          35.85          33.31          33.01          34.87
slots            3792           3792           3792           3792           3792
canary            5/5            5/5            5/5            5/5            5/5
c1_fill           1.00           1.00           1.00           1.00           1.00
c4_fill           1.00           1.00           1.00           1.00           1.00
leaks               0              0              0              0              0
cross_leaks              0              0              0              0              0
spin                0              0              0              0              0
refused              0              0              0              0              0
plan_rejects              0              0              0              0              0
verify_mismatch              0              0              0              0              0
warn_2065              0              0              0              0              0
-- anatomy --
lay_n              48             48             48             48             48
lay_min           60.3           60.3           60.7           59.8           60.5
lay_med           85.1           85.1           84.8           84.9           83.9
lay_max           98.0           98.0           98.0           98.0           97.8
lay_spread           37.7           37.7           37.3           38.2           37.3
T1_n             2062           2062           2059           2056           2070
T1_host          20.33          20.33          19.35          19.58          19.91
T1_gpu          20.72          20.72          19.73          20.02          20.36
T1_pool            5.4            5.4           5.13           5.25           4.54
T4_n             1985           1985           1983           1981           1976
T4_host           49.8           49.8          46.13          45.13           48.3
T4_gpu          49.41          49.41          45.73          44.72           48.0
T4_pool          22.71          22.71          22.52          20.84          18.08
T16_n              69             69             66             69             74
T16_host         168.91         168.91          156.3         151.99         157.36
T16_gpu         174.69         174.69         162.83         157.49          163.0
T16_pool          82.11          82.11          81.67          75.71          66.23
pinring              0              0              0              0              0
stage               1              1              1              1              1
refill             62             62             58             60             60
held_off              1              1              0              0              0
-- per-layer extremes (lowest 5 / highest 5) --
c1ctl  low  38:60.3 0:67.4 22:68.1 35:68.7 34:69.5
c1ctl  high 15:98.0 16:97.1 39:95.8 40:94.7 31:94.4
c1ctl  low  38:60.3 0:67.4 22:68.1 35:68.7 34:69.5
c1ctl  high 15:98.0 16:97.1 39:95.8 40:94.7 31:94.4
c1-a1  low  38:60.7 0:67.3 22:67.3 35:68.3 34:69.5
c1-a1  high 15:98.0 16:97.0 39:95.6 31:94.6 40:94.3
c1-a2  low  38:59.8 47:68.1 0:68.3 22:68.4 34:69.0
c1-a2  high 15:98.0 16:97.2 39:95.8 31:95.1 40:94.5
c1-a3  low  38:60.5 22:66.1 34:68.2 47:68.3 0:68.9
c1-a3  high 15:97.8 16:96.7 39:94.9 31:93.5 40:92.8
-- clauses --
c1ctl  live_slots_min 3364 (borrow return line; floor 3250: PASS) | canary 5/5 | fill 1.00/1.00 | gaps_pct 13.36
c1ctl  live_slots_min 3364 (borrow return line; floor 3250: PASS) | canary 5/5 | fill 1.00/1.00 | gaps_pct 13.36
c1-a1  live_slots_min 3364 (borrow return line; floor 3250: PASS) | canary 5/5 | fill 1.00/1.00 | gaps_pct 14.41
c1-a2  live_slots_min 3345 (borrow return line; floor 3250: PASS) | canary 5/5 | fill 1.00/1.00 | gaps_pct 14.19
c1-a3  live_slots_min 3319 (borrow return line; floor 3250: PASS) | canary 5/5 | fill 1.00/1.00 | gaps_pct 13.63
```




## 5. Findings, clause by clause where they failed

**MECH ckpt saves wall <= 800 ms — FAIL, and the pre-registered cause was wrong.**
arm1 `saves 1683 ms 9.1`, ctl `saves 1720 ms 9.3`: stream-ordering the checkpoint copies bought 37 ms wall
across ~185 saves (0.2 ms/save), not the ~1,000 ms the clause assumed. The §336-B2 attribution ("1,830 ms of
ck_save is the device-wide sync draining the CPU pool's peers") does not survive the measurement: the same
line on ctl in this run is 1,720 ms, so the device-wide sync was worth well under 100 ms of it. The loads
line (`loads 62 ms 2.6`) says the H2D of the same block costs 2.6 ms, so most of the 9.1 ms per save is the
stream still holding queued decode work at the save boundary, plus the D2H itself. Reaching <= 800 ms needs a
different lever than stream ordering — move the save to a point where the stream is already drained, shrink
the block, or save less often. That is a Coordination call, not something I patched around.

**MECH T=4 / C4 / PRIME — PASS.** DEC_FAST is where the decode win is: T=4 host 49.80 -> 46.13 ms
(-3.67, clause wanted <= -3.0), gpu 49.41 -> 45.73, mean window 35.85 -> 33.31 ms, upload 1.23 -> 0.27 ms/win
(the row-copy replacing the full n*K copy plus the host memset), C4 dec 53.9 -> 57.3, C4 wall 137.0 -> 128.5 s,
PRIME 1856.5 -> 1868.3 tok/s. The census `gpu_hit` figure falls 19,971.7 -> 12,946.7 ms; that is the hit-event
measure no longer containing the blocking wait, not a lost overlap (`overlapped` counts stay the same order:
71,786 ctl vs 60,589 arm1 — reported, not interpreted).

**SPEED PCIe anchors — FAIL on all four, but the transport itself is clean.** With mode-2 staging the PCIe
share does what §329 said mode 1 could not: upload stays 0.27/0.29/0.31 ms/win against ctl 1.23 (the §328f
mode-1 blowup figure was 10.87), expert hit rate rises 83.14 -> 87.16 (frac 0.35) -> 89.18 (frac 0.50),
CPU-pool time falls 61,951.7 -> 58,718.3 -> 51,075.9 ms, T=4 pool 22.52 -> 20.84 -> 18.08 ms, T=16 pool
81.67 -> 75.71 -> 66.23 ms. Against ctl the best PCIe arm (a2) is ahead on every speed axis: C4 dec 57.9 vs
53.9, fleet 64.7 vs 59.8, wall 126.7 vs 137.0 s. It is still short of the pre-registered absolute anchors
(dec >= 65.0, fleet >= 70.0, wall <= 122.0 s, g4_perreq <= 12.0 pct), and a3 (frac 0.50) is worse than a2
(0.35) on dec/fleet/wall, so the response saturates before 0.50 and Arm4 at 0.65 is not warranted.
g4_perreq is slightly worse than ctl on every candidate arm (14.41/14.19/13.63 vs 13.36) — the same
phase-alignment caveat Coordination applied to the §336-B2 gaps figure applies here; I did not re-anchor it.

**UNITS clause — FAIL as written, on a harness artifact, not on the engine.** The clause wants
`test_release_free` passing inside #164. ctest does not echo the stdout of a passing test, so the gate's
`release_free_group_seen` marker can never be true in `units-336c1.log`. Direct evidence instead:
`/var/tmp/hydragen-336c1/build-c1/hydragen_v2_core_test --unit` exits 0 and prints the group marker once
(`/var/tmp/hydragen-336c1/logs/rf-check.out`: `[vram_pool release_free]`, no CHECK-failure lines), and ctest
reports 337/339 with the failing set exactly `['142:ple_parity', '338:cuda_spill_guard']` and
`core_unit_passed=True`. Everything the clause means is satisfied; the marker it looked for was unreachable.

**PARITY (a)/(b)/(c) — all 2/2 PASS.** OFF posture and the arm-1 ON posture (SM86_PERF + DEC_FAST +
CKPT_STREAM) are both byte-identical to 10e9ab46 in both route-prior postures, and staged (mode 2, cap 16) is
byte-identical to direct (mode 1, cap 16) in both postures. The ctl family also reproduces the banked §336-B2
families exactly, which confirms the ctl tree really is the 10e9ab46 content. One observation for the record:
with PCIe on, the family changes (pinned `0da7cce7...` vs `8c14097c...`, unset `beb2313a...` vs `5994c3dc...`).
That is expected physics rather than a defect — a PCIe hit is computed on the GPU while a CPU-tier miss is
computed by the CPU pool, and the two do not round identically — but that explanation is my reading of the
code, not something this clause tested; clause (c) only compares staged against direct, which agree.

**Prime breakdown (the diagnostic did its job).** For the 16,763-token prompt on arm1:
`open=44.7 chunks=8048.9 ck_save=96.1 close=108.4 tail_win=743.5 head_emit=0.3 total=8945.7`. The §336-B2
"~780 ms unattributed" outside the bulk chunks is now attributed: the run_window tail (~740-785 ms) plus
open/close (~150 ms). The chunks themselves run at ~2,075 tok/s. One 23,209-token request shows
`bulk_tok=960 tail_tok=41 tail_win=23124.7` — bulk prefill covered almost none of it and 23 s went through
run_window; that looks like a bigger PRIME lever than anything in this change and belongs to the next spec.

## 6. What is left

Nothing is merged and no default moved: `o.pcie_frac` is still 0.0 and the four switches default ON only
inside the candidate binary. For Coordination to rule on:

1. Land the arm-1 posture (SM86_PERF + DEC_FAST + CKPT_STREAM, `pcie_frac 0`): it is byte-identical to
   10e9ab46 and faster on every decode axis measured.
2. The ckpt clause needs re-derivation before it can be met — the cost is the save boundary, not the sync.
3. Staged PCIe (mode 2) is a real improvement over ctl and no longer carries the §328f upload blowup, but it
   misses the pre-registered absolute anchors and saturates between 0.35 and 0.50. Whether the anchors get
   re-anchored or PCIe stays held off is a Coordination decision; the switch is there either way.
4. The 23,209-token request that bulk prefill barely covered is the largest single PRIME cost visible in the
   new breakdown and is unexplained by anything in this change.

Artifacts on the Linux RTX 3080 Ti 12 GB test host: `/var/tmp/hydragen-336c1/{gate-336c1.txt, gate-336c1b.txt, gate-clauses-336c1b.txt,
evidence-336c1.txt, report-336c1-board.txt, table-336c1-board.txt, layers-336c1-board.txt,
logs/{status-336c1.txt, chain336c1.out, units-336c1.log, parity-336c1.json, rf-check.out, arm-*.log}}`.
