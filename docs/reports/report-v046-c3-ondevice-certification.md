# HydraGen Stage C3 On-Device Certification: Multiturn Prefill Coalesce + C2 Spec Pilot

- Branch: `fix/multiturn-prefill-coalesce-and-c2-specpilot`
- Tip: `9a15413b` - base: `27238757`
- Window: 2027-01-01 13:20Z - 15:52Z
- Rig: the 12 GB certification rig (cert rig) - RTX 3060 12 GB, Ryzen 5900X, quadlet deploy `localhost/hydragen:v045`, model `qwen4-35b-a3b-ud-iq3_s`
- Owner GO (e1644): run C3 verification and the arm on the cert rig, leave the prod rig's `:8080` untouched, hold the cert rig's `:8080` armed when green.

## 1. What ran where

| Leg | Box | Device touched |
| --- | --- | --- |
| C3a cert build, unit x2, `ctest -L cpu`, Gate 1 | cert rig | yes (Gate 1 quiesces the GPU) |
| C3b arm window + live Gate 3 | cert rig | yes (quadlet restart) |
| CUDA spill guard | prod rig | no - static `cuobjdump` over `.a` archives only |

The prod rig's serve was not stopped and no GPU binary was launched there. `systemctl --user is-active hydragen.service` = `active` and `pgrep -cx hydragen_serve` >= 1 were read before and after the guard pass. The only prod-rig work in this window was `cuobjdump`, `md5sum`, `grep` and `git` reads.

## 2. C3a - cert build and offline gates

Cert build: `~/c3-src` (tip) -> `~/hydragen-data/c3_cert/build-cert`, Release, multi-arch (`sm_80 sm_86 sm_89 sm_90 sm_120`).

- Candidate engine `build-cert/hydragen_serve`: 264,981,624 bytes, md5 `99d96ef1581d618788ec30796069591f`, `NEEDED libcudart.so.13 libcublas.so.13`, `RUNPATH $ORIGIN:$ORIGIN/lib`.
- Serve unit, repeated twice: `U1_RC=0 U2_RC=0 UNIT_REP_DIFF=0` (the two reports are byte-identical).
- `ctest -L cpu`: 96% passed, 6 failed of 162, 8 skipped. Failures: `native_expert_parity_base`, `native_expert_parity_q5_1_min` (SegFault), `native_expert_parity_v31_a`, `native_expert_parity_bf16_embd`, `native_expert_parity_new_a`, `native_expert_parity_new_b`. Each aborts in the harness's own staging (`quantize_q8_1_rows: invalid argument`, `iq_embed_rows: invalid argument`, `quantize_q8_1_rows: out of memory`) after printing green parity numbers (e.g. `width invariance (1 vs 3 tokens): gate/up 0, down 0 rows differ`, `q4_K gate rows, AVX2 multi-token vs ggml vec_dot: 0 of 36 token-sets differ in any bit`). Attribution check by diff: `engine/src/kernels/native_expert_parity.cpp` (the harness that defines these six tests) is not in `git diff --name-only 27238757..HEAD`, and the 6 hunks the branch makes in `hydragen_v2_core_test.cpp` contain no added line matching `native_expert_parity`, `quantize_q8_1_rows` or `iq_embed_rows`. Not reproduced on a base cert build - open item 3.
- Gate 1 (`gate1_run.sh --full-slow-kernel`): census `registered=282 gpu=120 cpu=162 slow_kernel=16 gpu_and_cpu=0 unlabeled=0`, `serial=44 parallel=238 serial_and_parallel=0 unscheduled=0`. Pass A `-L serial -j 1`: `rc=0 wall=793s`, `44/44`, skips `241 prefill_fused_iq_test_ws`, `281 cuda_spill_guard`. Pass B `-L parallel -j 8`: `rc=8 wall=75s`, `144 ple_parity (Failed)` as the known-fail law expects. Total 868 s. Verdict `GATE1 RC=1` on one clause: `GATE1 FAIL: known-failing tests that did not fail (green, or never ran): cuda_spill_guard` - that test is `***Skipped 0.03 sec` on this box, and `KNOWN_FAIL="ple_parity cuda_spill_guard"` requires a known-failer to actually fail. Open item 1.

### Spill guard (CPU-only, on the prod rig)

`engine/tools/check_cuda_spills.py --cuobjdump <cuda-toolkit>/bin/cuobjdump libstrata_{kernels,core,engine,prefill,qwen35,pf_own}.a`, run over the candidate cert tree (`~/c3-src/build-cert`) and the pre-branch base tree (`~/stageB-src/build-release`).

- Candidate log 1,372 lines md5 `51dca00098bf5437e355eefbc84be7d6`; base log 1,360 lines md5 `d65c9a18cb50545205fec19aa4b298e6`. Both exit non-zero (`rc=1`, recorded at run time).
- `LOCAL [1-9]` occurrences: 0 in both logs. No kernel in either build spills to local memory.
- `dflash2.cu.o` flagged lines: base 13, candidate 23. The 13 base lines are a strict subset of the 23 (0 base-only lines). The 10 candidate-only lines are exactly `select_sampled_kernel<(bool)0>` and `select_sampled_kernel<(bool)1>` on `sm_80 sm_86 sm_89 sm_90 sm_120` - the two C2 spec-sampling kernels this branch adds - each `STACK 128` (sm_120) or `STACK 256` (the others), `LOCAL 0`, reason `(not in ALLOWED)`.
- Why the base is red too: `ALLOWED` in `engine/tools/check_cuda_spills.py` maps kernel instance -> per-`sm_` measured `(STACK, LOCAL)` bytes, and "an sm_ that is absent allows nothing". The table carries sm_120/sm_121/sm_86/sm_75 measurements; sm_80/sm_89/sm_90 have no baseline, which the tool states directly: `no baseline for sm_80: its N violations cannot be told from new ones (baselines: sm_120, sm_75, sm_86)`. Open items 1 and 2.

## 3. C3b - arm window and live Gate 3

Arm mechanism (`c3b_arm.sh`, launched as a transient user unit with `--setenv=I_WANT_ARM=1`): back up the live quadlet, write `hydragen.container.armed` = pre-c3 quadlet plus two read-only bind mounts (`build-cert/hydragen_serve` -> `/opt/hydragen/build-release/hydragen_serve`, `c3/server.py` -> `/opt/hydragen/engine/serve/server.py`), restart the user `hydragen.service`, verify a 5-identity receipt on both sides, run the four live legs, then hold armed if every leg is green and restore the pre-c3 quadlet on any other exit.

Identity receipt (both directions green in every green pass):

| Item | pre-arm (v045 image) | armed (branch tip) |
| --- | --- | --- |
| engine | `ad7d4fce9dd40aee79cc6a381b0119f8` | `99d96ef1581d618788ec30796069591f` |
| `engine/serve/server.py` | `85ae16a2ecbaf9473274c85a7c492aa1` | `36015bcdf4a11ee99454b495d9808fcd` |
| `engine/serve/frontend.py` | `aae8afd0fe69f778018cb904299e7357` | unchanged (not in the branch diff) |
| quadlet | `1eb5fe5556335b9a046c6b298dbbc247` (726 B, pre-c3) | `9f033d2a4f39eaa0c8a2945a34623a98` |
| serve config json | `2a317f2773074b805f89b7d90ff99ae5` (1,861 B, unmoved) | unchanged |

Legs and their laws (`c3_gate3_verdict.py`, one rc):

- G1 multiturn lift - armed Turn-2 tok/s must clear a 50 tok/s floor and beat the pre-arm control.
- G2 C=2 coalesce - the armed census delta must show a wave admitted on the coalesce counter; the pre-arm control must show zero on the same counter. Counter matched by regex; the key present on this build is `coalesce.bco_cmds`.
- G3 tool-call truncation - 13 cases, no request errors, and no NEW markup-leak class versus the pre-arm corpus. Pre-existing leaks are reported, not charged to the branch.
- G4 residency bijection - over the log window opened by the armed restart, every `hydragen serve warmup: complete filled_slots=O resident=R/S` line must satisfy `max(R - O) == 0` and `R <= S`, and the engine must not print `the GPU expert cache is not fully filled`.

Passes (pre-arm control: v045 turn1 53.02 / turn2 48.87 tok/s, banked once at pass 3):

| pass | unit | posture | start | G1 turn2 tok/s | G1 turn1 tok/s | G2 `bco_cmds` | G3 | G4 `max(R-O)` | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `c3b-arm` | ON | 14:38:41Z | 49.92 -> 55.72 | 52.4 -> 59.04 | 1 vs {} | FAIL (3 leaks, no control banked yet) | no observations (rc 1) | RED, rolled back |
| 2 | `c3b-arm2` | ON | 14:56:57Z | 47.99 -> 57.23 | 52.22 -> 60.07 | 1 vs {} | FAIL (`cases=26` - append duplication) | no observations (rc 1) | RED, rolled back |
| 3 | `c3b-arm3` | ON (shipped) | 15:05:47Z | 48.87 -> 57.30 | 53.02 -> 58.90 | 1 vs {} | PASS (`NEW=[]`, armed 3 = control 3) | 0 (1 obs, slots 5839) | GREEN, held |
| 4 | `c3b-arm4` | `HG_SPEC_SAMPLING=0` | 15:19:42Z | - | - | - | - | - | aborted at the identity gate, no verdict block |
| 5 | `c3b-arm5` | `HG_SPEC_SAMPLING=0` | 15:44:52Z | 48.87 -> 58.50 | 53.02 -> 62.03 | 1 vs {} | PASS (`NEW=[]`, armed 3 = control 3) | 0 (1 obs, slots 5836) | GREEN, held |
| 6 | `c3b-arm6` | ON (shipped, repeat) | 15:50:21Z | 48.87 -> 56.78 | 53.02 -> 61.27 | 1 vs {} | PASS (`NEW=[]`, armed 2, control 3) | 0 (1 obs, slots 5872) | GREEN, held |

Pass 1 was RED for two harness defects, both fixed before pass 3:

1. G4 read the flat `logs/hydragen-serve.log` from an offset captured after the armed restart, so the warmup line sat behind the window and the leg could only report `observations=0`. The offset is now banked before the restart, and the leg records its `source` so an empty window is self-identifying.
2. G3 was graded on an absolute "zero leaks" law with no pre-arm control. The 13-case corpus was added to the pre-arm side and the law became "no NEW leak class". The three leaks reproduce identically on the untouched v045 prod build (`auto-mid-tag markup=2 content='<tool_call>\n<function=get_weather'`, `auto-24 markup=5`, `auto-18-thinking-on markup=2`), so they are not branch-attributable; membership is not deterministic across passes (pass 6 armed showed 2 of the 3).

Also fixed: the tool-call probe appends to its `--out` file, so a second pass produced 26 cases instead of 13; the window now deletes the jsonl before each run.

Disclosed near-miss: pass 4 (aborted at the identity gate) re-copied the live quadlet over the pre-c3 backup while the box was already armed, which replaced the pristine backup with the armed variant. The pre-c3 file was rebuilt from the armed quadlet by removing exactly the two bind-mount lines, matched the pinned md5 `1eb5fe5556335b9a046c6b298dbbc247` at 726 bytes, and was restored to `hydragen.container.pre-c3.bak`. The window now refuses to overwrite a backup that already matches the pre-c3 pin, and accepts a live quadlet that already equals the armed variant ("re-arm pass").

## 4. C=2 coalescing crossover (armed, shipped posture)

`c3_crossover_probe.py`: mode A fires two concurrent requests carrying the same long prefix (coalescable), mode B two concurrent requests carrying different prefixes of the same size (nothing to coalesce). Prefixes are salted per row and per mode so the serve's own prefix cache cannot answer one mode from the other; `max_tokens=64` so prefill dominates.

| target tokens | prompt tokens (shared / disjoint) | shared wall | disjoint wall | ratio | BCO admitted (shared / disjoint) |
| --- | --- | --- | --- | --- | --- |
| 2000 | 2410, 2409 / 2408, 2409 | 4.731 s | 6.511 s | 0.727 | yes / yes |
| 6000 | 7138, 7137 / 7139, 7137 | 7.288 s | 11.895 s | 0.613 | yes / yes |
| 12000 | 14637, 14636 / 14641, 14641 | 12.882 s | 23.704 s | 0.543 | yes / no |
| 20000 | 24441, 24440 / 24435, 24435 | 19.795 s | 37.223 s | 0.532 | no / no |

Correction to the first reading of this capture, from the raw jsonl: the probe deltas only one counter, `coalesce.bco_cmds`, and that counter moved on **both** modes at 2000 and 6000 - a BCO wave was admitted for the disjoint pair as well. The shared-prefix advantage at those two rungs therefore cannot be credited to coalescing. Mode A also shares a prefix *within* the pair, which is what `coprefill_dedup_tokens` measures, and the probe does not capture that counter.

What the capture does support: no crossover inside the ladder (the shared wave is faster at every rung, margin widening from 1.38x to 1.88x), and the BCO admission boundary sits between 12000 and 20000 target tokens - at 24,441 prompt tokens per request neither mode admitted a wave, consistent with the `COALESCE_TOKENS` budget on estimated uncached tokens. Attribution of the wall gap is open item 7.

## 5. Held state

The cert rig's `:8080` is armed with the branch tip and stays armed per the GO: `hydragen.service` active, live quadlet md5 `9f033d2a4f39eaa0c8a2945a34623a98`, in-container engine `99d96ef1581d618788ec30796069591f`, in-container `server.py` `36015bcdf4a11ee99454b495d9808fcd`, `HG_SPEC_SAMPLING` unset (shipped default ON), `/health` ok, `max_context=131072`.

Restore to the v045 prod shape:

```
cp -f ~/hydragen-data/c3_cert/hydragen.container.pre-c3.bak \
      ~/.config/containers/systemd/hydragen.container
systemctl --user daemon-reload && systemctl --user restart hydragen.service
md5sum ~/.config/containers/systemd/hydragen.container   # 1eb5fe5556335b9a046c6b298dbbc247
```

## 6. Open items for owner decision

1. Gate 1 law on Skipped known-failers. `cuda_spill_guard` is `***Skipped` on a cert box without the CUDA toolkit, and the verdict charges a Skipped known-failer as "did not fail", so `GATE1 RC=1` cannot clear on the cert rig as written. Options: treat Skipped as acceptable for a `KNOWN_FAIL` entry, or require the toolkit on cert boxes so the test cannot skip.
2. `select_sampled_kernel` and the spill table. The branch's two new kernels carry STACK 128 (sm_120) / 256 (sm_80/86/89/90) with LOCAL 0 and have no `ALLOWED` entry, so they fail the guard on name alone. The pre-branch build already fails the same run because the table has no sm_80/sm_89/sm_90 entries for existing dflash2 kernels. Options: add per-arch `ALLOWED` entries for the new kernels and extend coverage/baselines to sm_80/sm_89/sm_90, or narrow the cert build's arch set to the covered archs.
3. Six `native_expert_parity_*` failures on the cert build. Not attributable to the branch by diff (see section 2), not yet reproduced on a base cert build. Needs a base-tree cert build on a box with headroom; deliberately not run on the prod rig (14 GB available against a live serve, and the harness aborts with `out of memory`).
4. Posture of the held arm. The cert rig is serving the branch tip. Keep it, or restore v045 now that certification is green.
5. Prod-rig driver stack. CLOSED: the owner rebooted the box (kernel `7.0.0-56-generic`, boot id `0454a0e8-50f1-4427-a3be-dd05c698d204`, driver `595.112.07` -> `595.112.13`). Clamp re-pin, Gate 2 `8/8` and the `:8080` arm are in section 8.
6. Housekeeping. CLOSED: the 11 exited `c3-*` helper containers were removed; `podman ps -a --filter name=c3-` now returns 0 (section 9).
7. Crossover attribution. The capture in section 4 cannot separate BCO coalescing from within-pair prefill dedup, because it deltas only `coalesce.bco_cmds` and that counter moved on both modes at the two smallest rungs. A re-run needs to delta `coprefill_dedup_tokens`, `coalesce_passes`, `coalesce_segs` and `coalesce_rows` per mode, and to add a mode C (same prefix, `COALESCE_PREFILL=0`) so the dedup contribution is measurable with coalescing switched off.
8. Residency census line is deployment-conditional. The engine emits `hydragen serve warmup: complete filled_slots=... resident=.../...` only on the async-warmup path, so the live bijection leg of Gate 3 is observable only on a box running `host_experts=hybrid`. On `host_experts=arena` deployments the leg has no signal source and should be graded by the unit-test `verify_bijection` plus the engine's own fill failure path (a failed synchronous fill is a hard start error). Worth deciding whether the census line should be printed on both fill paths so the leg is portable.

## 7. Artifacts

Cert rig, under `~/hydragen-data/c3_cert`:

- windows: `c3b_arm.sh`, `c3a_gate1.sh`, logs `legs_c3b_arm{,2,3,4,5,6}.out`, `legs_c3a_gate1.out`
- probes: `probe/{c3_multiturn_probe,c3_coalesce_probe,m19x_toolcall_probe,c3_residency_check,c3_gate3_verdict,c3_crossover_probe}.py`
- leg outputs: `legs/{prearm,armed}_{c1,c2}.{json,txt}`, `legs/{prearm,armed}_toolcall.{jsonl,txt}`, `legs/armed_residency.{json,txt}`, `legs/gate3_verdict.{json,txt}`, `legs/crossover_armed.jsonl`, `legs/gate1/gate1-pass{A,B}.log`, `legs/ctest_cpu2.txt`
- quadlet: `hydragen.container.pre-c3.bak` (pristine, 726 B), `hydragen.container.armed`
- units used: `c3a-g1{b,c,d}`, `c3a-cpu2`, `c3b-arm`, `c3b-arm2`, `c3b-arm3`, `c3b-arm4`, `c3b-arm5`, `c3b-arm6`, `c3b-xover`

Prod rig (CPU-only reads): `c3_spill_guard_ms01.txt`, `c3_spill_guard_base.txt`, `d_{base,cand}.txt` under the scratch dir.

## 8. Prod-rig completion: clamp re-pin, Gate 2 `8/8`, `:8080` armed and held

Owner reboot closed item 5. Transition, measured before anything ran:

| item | pre-reboot | post-reboot |
| --- | --- | --- |
| kernel | (prior) | `7.0.0-56-generic` |
| boot id | `b4e6096a-7a12-4466-a9f0-023e7da31bb0` | `0454a0e8-50f1-4427-a3be-dd05c698d204` |
| driver | `595.112.07` (as recorded in the pre-arm clamp receipts) | `595.112.13`, and `dpkg` `nvidia-driver-595-server 595.112.13-0ubuntu0.26.04.1` matches `/sys/module/nvidia/version` |
| CUDA toolkit | 13.1 path used by the spill guard | `nvcc` reports CUDA 13.2 |
| power law | `power.limit` 260.00 W, `gpu-management.service` active | unchanged; SM clock read 1650 MHz under load, 260.00 W limit, 210 MHz idle |
| unattended-upgrades pin | absent | `51unattended-upgrades-nvidia-pin` present (96 B, 09:23Z) |

Clamp re-pin (pre-authorized): `PIN_BOOT` set to the new boot id, script md5 `b3aefc98b7761b72984db4c5059ea616` -> `31a8301d5e0ed4d6bd9d10e842387680`, pre-repin copy kept beside it as `g365_clamp.sh.pre-repin-20270101`. Only the `PIN_BOOT` line changed. The guard ran `CLAMP OK` before the window and before each of the eight Gate 2 arms.

Stop window (authorized by the ruling on item 5). Census taken before the stop: one serve process, `/metrics` `live.state=idle` with nothing queued, no other GPU holder on the box, the benchmark lock free, and the four live prod files byte-identical to the banked backup (`742a449e157437a5d364428981fd48f4` binary, `85ae16a2ecbaf9473274c85a7c492aa1` server, `9ea10b53d3b5d7d54b69986f85f613ed` frontend, `d8ba8285ad7321b0b8bef43208234089` config). After the stop: zero serve processes, 9 MiB device memory used.

Gate 2, 8/8, on the cert-built binary (`99d96ef1581d618788ec30796069591f`, asserted before and after every arm), banked pins unchanged:

| arm | reps | secs per rep | sha256 over the 128 output-token lines | bank |
| --- | --- | --- | --- | --- |
| `x_pin` (C2 on, prior 0.8) | 2 | 48.4, 48.4 | `a0a9b69306c00841f9d886f7b14837039be9bfb75984f2920160952cb436f3bc` | match |
| `x_up` (C2 on, prior 0.0) | 2 | 47.3, 47.3 | `d174232a8a03538ba607f17982340505c08cfeb95c41726e2c5a4343a1594860` | match |
| `l_pin` (C2 off, prior 0.8) | 2 | 47.9, 47.9 | `a0a9b69306c00841f9d886f7b14837039be9bfb75984f2920160952cb436f3bc` | match |
| `l_up` (C2 off, prior 0.0) | 2 | 47.6, 47.6 | `d174232a8a03538ba607f17982340505c08cfeb95c41726e2c5a4343a1594860` | match |

Every rep: `n_T=128`, `prompts_done=4`, `nan=0`, leak/spin counters all zero, `refused=0`, `clearing_lines=0`, and the posture line `batch_auto=0 pingpong=0 state_io=0 basinkv=0 host_experts=arena coalesce_prefill=0`. Verdict `G2-VERDICT: PASS (8/8)`, `G2_RC=0` at 19:58:29Z. The prior output dir was preserved, not overwritten.

Arm at 19:58:29Z, serving again at 20:00:41Z: the cert-built binary and the branch `server.py` were installed over the prod pair; the frontend and the config were left in place. Five-identity receipt read off the live process, not the file tree:

1. `/proc/<engine pid>/exe` -> prod binary path, md5 `99d96ef1581d618788ec30796069591f`
2. `/proc/<server pid>/cmdline` -> `server.py --engine hydragen --config .../hydragen.json --port 8080`, file md5 `36015bcdf4a11ee99454b495d9808fcd`
3. `engine/serve/frontend.py` md5 `9ea10b53d3b5d7d54b69986f85f613ed` (unchanged)
4. `hydragen.json` md5 `d8ba8285ad7321b0b8bef43208234089` (unchanged)
5. the systemd user unit md5 `c72609dc34b488fc2b981f26221c06b3` (untouched by this work)

Quick Gate 3 on the armed prod endpoint (`qwen3.8-flash-next-iq3_xxs`, 131072 context, `--drafter hybrid`, `--specpilot auto`, `T=0.6`):

- C=1 branched multi-turn, 1024 max tokens: Turn 1 49.40 tok/s (prompt 99), branched Turn 2 50.94 tok/s (prompt 647, `reused=64`, drafts 637/854, hit 0.590).
- C=2 shared-prefix Turn 2: census delta `{"bco_cmds": 1}` - Turn-2 coalescing admitted on the prod rig. Both sessions' Turn 2 ran 28.32 and 29.89 tok/s against Turn 1 22.92 and 24.07 tok/s; four requests in 39.7 s wall.
- 13-case tool-call truncation control: 0/13 markup leaks (the frontend carrying the fix was already live on this box).
- Residency bijection: not observable on this deployment, and the absence is a posture fact rather than a result. The engine prints the warmup census line only when async warmup is on (`hydragen_serve.cpp:8219` sets it from `hg_async_warmup_mode(has_expert_ranking, host_expert_mode == kHybrid, ...)`); this deployment runs `host_experts=arena` with `expert_slots=4109`, so the synchronous `fill_expert_tier()` path runs and a failed fill aborts start with `ERR expert tier fill`. The unit journal for this service contains zero warmup lines and zero `the GPU expert cache is not fully filled` refusals across both the pre-arm build and the armed build, so the probe saw `observations=0` on both. The law itself is graded by the unit-test bijection check (section 2, green twice with `UNIT_REP_DIFF=0`) and by the live observation on the cert rig (section 3, 5,872/5,872, `max(R-O)=0`). Raised as item 8.
- Held state at write-up: service active, one serve process, `/health` `loaded=true`, 510 MiB free, driver `595.112.13`, 260.00 W, 1650 MHz. Restore recipe if the owner wants prod back on the previous release: copy the four banked files back over the live pair and restart the user service; the backup's md5s are the four listed above.
- No pre-arm control was taken on this box, and one cannot be taken now at 510 MiB free: the prod tok/s figures above are absolute, not deltas. The A/B for the perf claims stays on the cert rig (section 3).

## 9. Cert rig: frontend bind-mount and housekeeping, still armed

- Third read-only bind-mount added to the armed quadlet: the staged `frontend.py` (`9ea10b53d3b5d7d54b69986f85f613ed`) onto the in-container serve frontend path. Quadlet md5 `9f033d2a4f39eaa0c8a2945a34623a98` -> `37665f4b6d40b2324149fe7504d1d942` (five `Volume=` lines); the pre-mount state was written once to `hydragen.container.bak-pre-c3-frontend`, gated on the armed md5 before copying, so the pristine pre-cert backup stayed untouched.
- In-container identities after the restart: binary `99d96ef1581d618788ec30796069591f`, `server.py` `36015bcdf4a11ee99454b495d9808fcd`, `frontend.py` `9ea10b53d3b5d7d54b69986f85f613ed`.
- 13-case tool-call control after the mount: 0/13 markup leaks. The same build with only the server mount leaked 3/13 (classes `auto-mid-tag`, `auto-24`, `auto-18-thinking-on`), as did the pre-arm previous release, so the mount is what closes the class on this box.
- Greedy 256-token smoke: deterministic (both turns hash equal under greedy), branched Turn 2 58.87 tok/s.
- The 11 exited `c3-*` helper containers were removed by name-filtered `podman rm`; `podman ps -a --filter name=c3-` returns 0.
- The cert rig is still armed and serving the branch tip, as ruled.

