# Stage M9-C Report — Whole-Step Conditional CUDA Graph (`IF/ELSE (n_misses > 0)`)

- **Lane:** `feat/m9c-cond-graph-v020-375` (cut from `main @ 9db1b16f5e8ccc3e068e4bc6955188de84981df5`)
- **Engine commit:** `4bbcdbee95e4bdb1cfae3df896d0eca5e8e1bdd4` (`HG_M9C_WHOLE_STEP_GRAPH` default OFF)
- **Locked authorized file set:** `engine/include/hydragen/{composition.hpp, dev_hit_plan.hpp, hg_env.hpp}`, `engine/src/hydragen/{composition.cpp, dev_hit_plan.cu, hydragen_serve.cpp, hydragen_v2_core_test.cpp}`, `engine/cmake/hydragen_v2.cmake`, `docs/reports/report-m9c-cond-graph.md` (8 engine files touched; zero touches to `kernels/`, `prefill/`, `bulk_prefill.cpp`, `paged_kv.*`, `vram_pool.*`, `basin_kv.*`, `state_io_service.*`, `serve/server.py`)
- **Primary rig (`ms01`):** RTX 3080 Ti 12 GB (`sm_86`, 260.00 W clamp, boot-id `ea653ca2-4f60-4d21-9244-87ba70c4d001`, CUDA 13.1, `STRATA_WINDOW_MAX_T=16`)
- **Secondary rig (Windows WDDM):** RTX 3090 24 GB (`sm_86`, CUDA 13.5, Driver `621.40`, MSVC 14.44 Release `W1-Rel`)

---

## P0. Dual-Platform Hardware Capability Micro-Probe

Before writing engine code, standalone CUDA 13 probes (`m9c_cap_probe.cu`, `m9c_cap_probe2.cu`, `m9c_if_else_dyn_probe.cu`, `m9c_cap_to_graph_probe.cu`) established four hardware laws across both platforms:

| Finding | `ms01` Linux RTX 3080 Ti (CUDA 13.1) | Windows WDDM RTX 3090 (CUDA 13.5) | Design Consequence |
|---|---|---|---|
| Conditional child `BatchMemOp` / `HostNode` | `cudaGraphInstantiate` returns `cudaErrorInvalidValue (1)` | `cudaGraphInstantiate` returns `cudaErrorInvalidValue (1)` | Alternative B: keep `BatchMemOpNode` at top level of `master`; `IF/ELSE` child graphs carry GPU compute/copy only |
| Top-level `cuGraphAddBatchMemOpNode` (`WAIT_VALUE_32` + `WRITE_VALUE_32`) on mapped pinned RAM | **PASS** (dynamic resolution via `cudaGetDriverEntryPointByVersion(..., 12000)`) | **PASS** (dynamic resolution, zero static `nvcuda.dll` import) | Unified Linux + Windows implementation; zero WDDM-specific fallback needed |
| 48-layer Alternative-B graph overhead (all-hit / 25-miss mixed) | **419.55 us** all-hit (`8.74 us/layer`) / **563.76 us** 25-miss (`22.55 us/roundtrip`, 5000/5000 exact) | **1,110.08 us** all-hit (`23.13 us/layer`) / **1,630.78 us** 25-miss (`65.23 us/roundtrip`) | Collapses `48 x cudaEventSynchronize(ev_pub_)` (`10.56 ms/tok`) into sub-millisecond hardware barrier |
| Concurrent `cudaStreamNonBlocking` peer stream during top-level `WAIT_VALUE_32` | **BLOCKED** (`peer_done=0` for 2.0 s) | **BLOCKED** (`peer_done=0` for 2.0 s) | Gate M9-C strictly to `!pingpong` (`C=1..3` undrafted + `C=1` DFlash2 `T=1..8`), leaving 2-lane `HG_PINGPONG` (`C>=4`) 100% untouched; inline `shared_expert_multi` on stream `s` ahead of `WAIT_VALUE_32` (zero `sh_stream_` fork/join) |

---

## P1. Phase 1 Baseline (`H0` + `G1` + `G2` + `B0` on `main @ 9db1b16f`)

### H0 Build & Baseline Gates (`stage-00-h0-master.log`, `stage-01-m9c-h0-g2.log`)
- Fresh `T=16` clone & build `/var/tmp/hydragen-m9c/build-m9c-tests` @ `9db1b16f` (706 ninja steps, `STRATA_WINDOW_MAX_T:STRING=16` asserted):
  - `hydragen_serve`: md5 `3119726631e793896cfad4524b3cf4f0`, sha256 `c0b56302f1c8a7e318894beb33789930a9a077d07a91e1a3b961c79196b60888`
  - `hydragen_v2_core_test`: md5 `8774dee3db0dc8b2c9fa8498f9c910e0`, sha256 `90b48c258553a9edc90227a054706f67f3678fdef3840493af811a217671a150`
- **G1 PASS:** `partition gpu^cpu=280`, failing set exact `{cuda_spill_guard, ple_parity}`, `RC=0`, `--unit` `r1=r2=0`, `rep-diff 0`.
- **G2 PASS:** `8/8` legs exact on `8c14097c`/`5994c3dc`, `r1==r2 x4`, zero leaks/refused/spin/split.

### B0 Baseline Table on `main @ 9db1b16f` (`stage-02-b0-baseline.log`, frozen md5 `3119726631e793896cfad4524b3cf4f0`)

| Metric | `B0` (`main @ 9db1b16f`) | Details / Notes |
|---|---|---|
| **C=1 Undrafted (`--spec 0`, 3 reps)** | **50.75 tok/s** (median) | reps `[49.00, 51.14, 50.75]`, `ct=400`, walls `[8.16, 7.82, 7.88] s` |
| **C=1 Undrafted `HG_DECODE_TELE=1` (`T=1 n=541`)** | **host 18.88 ms / gpu 18.19 ms / pool 4.06 ms** | All-win (`n=549`): `host 20.68 / gpu 19.74 / pool 4.88 / pub_wait 10.56 / upload 0.30 / combine 0.15 / exec 1.91 ms`; expert hit `83.43%` (`257,888 / 309,120`); **`pub_wait + exec + upload + combine = 12.92 ms` (`~68%` of `T=1` step wall)** |
| **C=1 DFlash2 (`--spec 6`, 3 reps)** | **66.21 tok/s** (median) | reps `[61.18, 84.32, 66.21]`, `ct=400`, `mean_acc 2.87`, `spec_windows=399`, `spec_graph=1`, `spec_repatch_failures=0`, expert hit `83.46%` |
| **Canonical `PRIME` (16,763 tok)** | **1,953.5 tok/s** | `ttft_ms = 8,581.0`, `err=None` |
| **Canonical `C=1` Wave** | **dec 49.2 tok/s / fleet 37.3** | `ttftT1 1350 ms`, `ttftT234 1801/1862 ms`, `itl 19.7/25.7 ms`, `reuse 71.5%`, `errs=0` |
| **Canonical `C=4` Wave (`pingpong=1`)** | **dec 66.8 tok/s / fleet 60.2** | `perstream 20.7`, `ttftT1 4225/5784 ms`, `ttftT234 5440/7241 ms`, `itl 39.2/56.5 ms`, `reuse 71.6%`, `pp_windows=1847`, `errs=0` |
| **18K–128K BasinKV Needles & Canary** | **12/12 FOUND**, **5/5 canary** | `cross_leaks=0`, `basinkv leaks=0 ckpt_refused=0 dup_avoided=1771`, `state_io leaks=0 checksum_fails=0` |
| **Parity Anchor (`HG_RES_ASYNC=0`, 2-boot) — Undrafted** | **`e18581ee91a49fc5`** | `EXACT=True` across 2 cold boots |
| **Parity Anchor (`HG_RES_ASYNC=0`, 2-boot) — DFlash2** | **`fb4f50324cf07916`** | `EXACT=True` across 2 cold boots |

---

## P2. Phase 2 Offline Implementation (`4bbcdbee`, `HG_M9C_WHOLE_STEP_GRAPH` Default OFF)

### Architectural Summary & Locked Invariants
1. **1-Warp Device Hit-Plan + Conditional Signal (`dev_hit_plan.hpp/.cu`):**
   - Ported deterministic 1-warp `build_dev_hit_plan_cuda` (exact `plan_dev_` layout matching `publish_hit_plan`).
   - Added `build_dev_hit_plan_and_signal_cuda(p, cond_handle, doorbell_dev, reply_dev)`: computes resident groups/entries on GPU, calls `cudaGraphSetConditional(cond_handle, has_miss)`, and either writes `*reply_dev = 1u` + `__threadfence_system()` (all-hit -> zero CPU wakeup) or `__threadfence_system()` + `*doorbell_dev = 1u` + `__threadfence_system()` (has-miss -> wakes CPU miss worker immediately ahead of GPU resident + shared experts).
2. **`IF/ELSE` (`cudaGraphCondTypeIf`, `size = 2`) Combine Branching (`composition.cpp:2855-2916`):**
   - `THEN` (`phGraph_out[0]`, `cond != 0`, has misses): `copy_rows_from_mapped` + `native_moe_combine_multi_hits_added` (or `moe_hit_add` + `native_moe_combine_multi`/`native_moe_combine` fallback).
   - `ELSE` (`phGraph_out[1]`, `cond == 0`, all-hit): skips `copy_rows_from_mapped` & `moe_hit_add`, runs `native_moe_combine_multi(hit_out_, w_dev_, shared_, bo_, N, K, n, s)`.
3. **Zero `sh_stream_` Fork/Join Inside Whole-Step Graph (`composition.cpp:2704-2706`):**
   - Launches `sk::shared_expert_multi` directly on stream `s` ahead of `BatchMemOpNode(WAIT_VALUE_32)`, alongside `native_expert_grouped` (disjoint buffers `shared_` vs `hit_out_`), both executing in parallel with the CPU miss worker while eliminating 96 event fork/join nodes per step.
4. **Zero Static Driver Link Dependency (`hydragen_v2.cmake`, `composition.cpp:1070-1155`):**
   - `CgDriver` resolves `cuGraphAddBatchMemOpNode` and `cuCtxGetCurrent` dynamically via `cudaGetDriverEntryPointByVersion(..., 12000, ...)` (with `dlopen`/`LoadLibraryA` fallback). Zero `-lcuda` / `nvcuda.lib` added to `hydragen_v2.cmake`.
5. **`res_dev_` / `slot_off_dev_` Coherence, Lockstep Doorbell Worker & Bit-Exact Stats (`composition.cpp:2348-3225`):**
   - Widens `res_dev_`/`h_res_dev_` allocation and `begin_window`/`finish_window` refresh to `(route_prior_ > 0.0f || whole_step_graph_)`; forces `res_dirty_ = true` at `begin_window` when `whole_step_graph_ && !res_.empty()` (covering any `bulk_prefill.cpp` tier restore).
   - Builds `slot_off_dev_` once in `open()` from `xc.full_slots()` / `xc.slot_offset(si)` (handles both sized and uniform tiers).
   - Persistent CV-parked CPU worker (`ws_worker_`) uses a private `ExpertDispatch ws_disp_` (`plan = nullptr`, `pcie_num = 0`, zero CUDA calls), scans `doorbell[next_l..L-1]` to jump cleanly over all-hit layers, and unconditionally releases `reply[l] = 1u` even on pool error (deadlock-free).
   - Per-layer pinned `h_ws_ids_` (`48 * MT_ * K * 4 B = 30.7 KiB`) preserves every layer's routed IDs so the main thread replays `res_svc_p_->note()` and exact hit/miss/per-stream/telemetry stats in layer order `0..L-1` after `cudaStreamSynchronize(s)`.
   - Deferred `scatter_indexer` queued on `s` right after `cudaGraphLaunch` for any QSA layer & non-speculative row sealing an `idx_block`.
   - `destroy_ws_graphs()` wired into `begin_window` on BasinKV `ever_spilled()` (`§385` Option D) and into `close()` after `ws_stop_worker()`; `invalidate_ws_sigs()` wired into `invalidate_graph_sigs()`.
   - Fixed allocation when armed: `~128 KiB` VRAM (`0.125 MiB << 2 MiB`) + `~128 KiB` pinned host (`0.125 MiB << 8 MiB`); **0 B / 0 threads / 0 log diff** when default OFF.

### File:Line Hunk Map (`git diff --numstat 9db1b16f..4bbcdbee`)

| File | +/- | Key Hunks |
|---|---|---|
| `engine/cmake/hydragen_v2.cmake` | +1 / -1 | `:37` add `dev_hit_plan.cu` to `_hg_extra` (zero driver link) |
| `engine/include/hydragen/hg_env.hpp` | +6 / -0 | `:153-158` `hg_m9c_whole_step_graph()` (default `false`) |
| `engine/include/hydragen/dev_hit_plan.hpp` | +90 / -0 | `DevHitPlanParams`, `build_dev_hit_plan_cuda`, `build_dev_hit_plan_and_signal_cuda`, `build_host_hit_plan_ref` |
| `engine/src/hydragen/dev_hit_plan.cu` | +148 / -0 | 1-warp `build_plan_warp`, `dev_hit_plan_kernel`, `dev_hit_plan_signal_kernel` (`cudaGraphSetConditional` + `__threadfence_system()` + doorbell/reply) |
| `engine/include/hydragen/composition.hpp` | +90 / -1 | `:268-276` `try_run_whole_step` API; `:695-703` `Stats` `ws_*` census; `:1322-1324` `execute_pre_body(..., ids_dst)`; `:1353-1417` `WsGraphKey` + worker/staging members |
| `engine/src/hydragen/composition.cpp` | +998 / -29 | `:241-245` `open()` env read; `:430-444` `slot_off_dev_` + `ws_disp_`; `:639-670` `alloc_window` staging; `:733-748, :822-824` `free_window`/`close`; `:1070-1155` `CgDriver` dynamic `cuGraphAddBatchMemOpNode`/`cuCtxGetCurrent`; `:1545` `invalidate_ws_sigs`; `:2348-3225` `ws_*` implementation + `try_run_whole_step`; `:3565-3566, :3601` `begin_window` `res_dev_` + `§385` `destroy_ws_graphs`; `:3815, :4300` `execute_pre_body` `ids_dst`; `:4849` `finish_window` `res_dirty_` |
| `engine/src/hydragen/hydragen_serve.cpp` | +23 / -3 | `:3712-3716` `run_spec_window`; `:4014-4016` `run_spec_window_multi`; `:4511-4515` `run_window` (`!pp` only; `run_window_pingpong` untouched); `:5736-5745` conditional `whole_step` exit census (silent when OFF) |
| `engine/src/hydragen/hydragen_v2_core_test.cpp` | +273 / -0 | `:3251-3517` `test_m9c_whole_step_graph()` (env default OFF, `dev_hit_plan` exact `T=1..8`, 48-layer conditional `IF/ELSE` + dynamic `BatchMemOpNode` + CPU worker `0/48` & `25/23`); `:3552` registered in `unit_tests()` |

### Phase 2 Batch-Gate Evidence (`4bbcdbee`, Strictly Zero-Fail on Both Platforms)

1. **Windows `W1-Rel` (`C:\DevOps\HydraGen\build-m9c-win-rel`, RTX 3090 WDDM, CUDA 13.5):**
   - `CONFIGURE OK`, `BUILD OK` (`RC=0`), **0 warnings** in edited C++ hunks.
   - `hydragen_serve.exe` md5 `9564451fa80a253147984dffd974cf41` — `dumpbin /dependents`: **ZERO `nvcuda`**, **ZERO `strata_engine`**.
   - `hydragen_v2_core_test.exe` md5 `ae4dabf65b5dd90c1bb539554e8bb29d` — `dumpbin /dependents`: **ZERO `nvcuda`**, **ZERO `strata_engine`**.
   - `hydragen_v2_core_test.exe --unit`: **`== unit: PASS (0 failures) ==`** (`UNIT_RC=0`), including:
     `ok  m9c whole_step_graph: env default OFF, dev_hit_plan exact T=1..8, 48L conditional IF/ELSE + memop PASS`.
2. **Linux `ms01` `T=16` (`/var/tmp/hydragen-m9c/build-m9c-tests`, RTX 3080 Ti, CUDA 13.1, `stage-03-p2-gates.log`):**
   - `WINDOW-MAX-T OK: STRATA_WINDOW_MAX_T:STRING=16` (before & after), `BUILD-OK (84 steps)`.
   - `hydragen_serve`: md5 `8f0face2bdef99591b2fc0173f808c78`, sha256 `3d510928fcc9408a4808adad9f5087e90929963063996157340603c4c15d140b` (`strata_engine=0`).
   - `hydragen_v2_core_test`: md5 `b0767ee130f55d24473f5a08d94ae020`, sha256 `7444d4d5e07a7cde910c421fb907dd1f92bf1eaa2ed29495883f468b81c217c7` (`strata_engine=0`).
   - **`G1 PASS`:** `partition gpu^cpu=280`, failing set exact `{cuda_spill_guard, ple_parity}`, `GATE1 RC=0` (`passA=43s passB=76s total=119s`).
   - **`--unit`:** `r1=0`, `r2=0`, `unit rep-diff 0 OK`, `[m9c whole_step_graph]` PASS, `== unit: PASS (0 failures) ==`.
   - **Toggle-OFF `G2` (`HG_M9C_WHOLE_STEP_GRAPH` unset, `stage-04-m9c-p2-g2.log`):** `VERDICT: PASS` (`8/8` legs exact on `8c14097c`/`5994c3dc`, `r1==r2 x4`, `md5_before == md5_after == 8f0face2bdef`, `0` leaks/refused/spin/split).
   - **Rig state:** clean (`bench.lock` released, `serve=0`, `serverpy=0`, boot-id unchanged).

**HOLDING at `4bbcdbee` (frozen `8f0face2bdef99591b2fc0173f808c78`) for Architect line-by-line review before running any Phase 3 `HG_M9C_WHOLE_STEP_GRAPH=1` live A/B arms.**

---

## P3. Phase 3 Live A/B Breakdown (`stage-05-p3-ab.log`, Frozen `8f0face2bdef99591b2fc0173f808c78`)

All 13 armed boots ran on single frozen binary `hydragen_serve` md5 `8f0face2bdef99591b2fc0173f808c78` (`md5_before == md5_after` asserted on every boot, `boot-id ea653ca2-4f60-4d21-9244-87ba70c4d001`, 260.00 W clamp, `bench.lock` released cleanly).

### Hard Parity & Safety Gates (`HG_M9C_WHOLE_STEP_GRAPH=1`) — ALL PASS

| Gate | Result | Details |
|---|---|---|
| **P3-1 Armed `G2` (8/8 legs)** | **PASS (`RC=0`)** | All 8 legs exact vs `8c14097c`/`5994c3dc`, `r1==r2 x4`; every leg `replays=124 repatches=3 repatch_failures=0 fallbacks=0 leaks=0 refused=0 spin_wait_nodes=0 split_violations=0` (`all_hit_layers=2695` pin / `846` up, bit-identical across reps) |
| **P3-2 Armed `C=1` Undrafted Parity (`HG_RES_ASYNC=0`)** | **EXACT vs `B0`** | `e18581ee91a49fc5 == e18581ee91a49fc5` (`keys=1 captures=1 replays=380 repatches=3 repatch_failures=0 fallbacks=0 all_hit_layers=8399 miss_layers=9841`) |
| **P3-2 Armed `C=1` DFlash2 `--spec 6` Parity (`HG_RES_ASYNC=0`)** | **EXACT vs `B0`** | `fb4f50324cf07916 == fb4f50324cf07916` (`keys=6 captures=6 repatch_failures=0 fallbacks=0 leaks=0`) |
| **P3-5 `HG_PINGPONG` + `§385` BasinKV Coexistence** | **PASS** | `pp_windows=1752`, `graph_b_replays=84096`, `ws_captures=5` (`§385` `ever_spilled()` destroy/re-capture proven live -> `keys=1`), `ws_replays=1646`, `repatch_failures=0`, `fallbacks=0`, `12/12` `18K–128K` needles FOUND, `5/5` canary, `0` leaks across all 3 pools |
| **Footprint Delta** | **0 MiB VRAM delta** | `free_mib=1490` (`B0` `1490`), `tier_mib=6394` (`B0` `6394`) — well within `<= +2 MiB` VRAM / `<= +8 MiB` host bars |
| **Windows WDDM RTX 3090 Smoke** | **Unit-verified / live skipped** | Local `:8080` held `16,928 / 24,576 MiB` VRAM on RTX 3090 so live server smoke was skipped to avoid disrupting `:8080`; `W1-Rel` `hydragen_v2_core_test.exe --unit` (`ae4dabf6`) already verified the 48-layer Alternative-B conditional graph + dynamic `BatchMemOpNode` + CPU doorbell worker on RTX 3090 WDDM (`0` failures) |

### Performance & Telemetry Comparison (`B0` OFF vs `M9-C` ON) — HONEST NEGATIVE

| Metric | `B0` (`9db1b16f`, OFF) | `M9-C` (`4bbcdbee`, ON) | Delta | Kill Bar | Verdict |
|---|---|---|---|---|---|
| **`C=1` Undrafted (`--spec 0`, 3-rep median)** | **50.75 tok/s** `[49.00, 51.14, 50.75]` | **47.77 tok/s** `[47.23, 47.77, 48.84]` | **-5.87%** | `>= +10%` | **MISS** |
| **`C=1` `HG_DECODE_TELE=1` (`T=1 n=541`)** | `host 18.88 / gpu 18.19 / pool 4.06 ms` | `host 19.67 / gpu 18.68 / pool 3.40 ms` | `host +0.79 / gpu +0.49 / pool -0.66 ms` | — | Proves GPU-bound |
| **`C=1` All-Win Telemetry (`n=549`)** | `pub_wait 10.56 / exec 1.91 / up 0.30 / cmb 0.15 ms` | `pub_wait 0.62 / exec 0.37 / up 0.01 / cmb 0.00 ms` | `pub_wait -9.94 ms` | — | Barrier removed |
| **`C=1` DFlash2 (`--spec 6`, 3-rep median)** | **66.21 tok/s** `[61.18, 84.32, 66.21]` (`mean_acc 2.87`) | **64.91 tok/s** `[59.24, 64.91, 65.42]` (`mean_acc 2.70`) | **-1.96%** | `>= +8%` | **MISS** |
| **Canonical `PRIME` (16,763 tok)** | `1,953.5 tok/s` (`8,581 ms`) | `1,955.2 tok/s` (`8,574 ms`) | `+0.09%` | neutral | PASS |
| **Canonical `C=1` Wave** | `dec 49.2 / fleet 37.3 / itl 19.7` | `dec 48.8 / fleet 37.2 / itl 19.8` | `-0.8%` | — | Wash / slight reg |
| **Canonical `C=4` Wave (`pingpong=1`)** | `dec 66.8 / fleet 60.2 / itl 39.2` | `dec 57.2 / fleet 57.7 / itl 39.2` | `-4.2%` fleet (inside §548 spread) | neutral | PASS |
| **18K–128K Needles / Canary / Leaks** | `12/12`, `5/5`, `0` | `12/12`, `5/5`, `0` | exact | exact | PASS |

### Root-Cause Analysis (Amdahl's-Law Proof from `HG_DECODE_TELE=1`)
1. **Mis-attributed `pub_wait` in the pre-M9-C hypothesis:** In shipped `B0` (`HG_DEC_GRAPH=1`), `T=1` `host = 18.88 ms` vs `gpu = 18.19 ms` — the **entire** non-GPU host gap across all 48 layers is only **`0.69 ms` (`3.6%`)**. The `10.56 ms` recorded in `pub_wait` (`cudaEventSynchronize(ev_pub_)`) was **not** host launch/sync overhead idling the GPU; it was the CPU waiting for the RTX 3080 Ti to execute `18.19 ms` of real memory-bandwidth-bound dense + expert + attention kernels.
2. **Why `M9-C` regressed `gpu` by `+0.49 ms` (`18.19 -> 18.68 ms`) and `host` by `+0.79 ms` (`18.88 -> 19.67 ms`):**
   - Although `M9-C` successfully eliminated `pub_wait` (`10.56 -> 0.62 ms`) and cut CPU `pool` time (`4.06 -> 3.40 ms`, `-0.66 ms` via skipping CPU dispatch on `44.8%` all-hit layers `26,394 / 58,944`), `pool` was already overlapped behind GPU compute in `B0`.
   - Meanwhile, inlining `shared_expert_multi` on stream `s` (mandated by the P0 `WAIT_VALUE_32` peer-stream blocking law) serialized `shared_expert_multi` behind `native_expert_grouped` (losing GPU-GPU stream overlap), and `48x` (`dev_hit_plan_signal_kernel` + `BatchMemOpNode` + `cudaGraphCondTypeIf(size=2)`) + per-window `96 KiB` `sync_res_dev` H2D added `+0.49 ms` directly to the GPU critical path.
3. **Physics Ceiling:** Even an idealized zero-overhead whole-step graph with zero `sh_stream_` serialization cannot exceed `18.88 / 18.19 = +3.8%` on `ms01` (`RTX 3080 Ti 12 GB @ 260 W`), well below the `+10%` kill bar. `C=1` decode on `ms01` is GPU VRAM-bandwidth bound (`18.19 ms`), not host-launch bound (`0.69 ms`).

### Recommended Disposition
Close **Stage `M9-C`** as an honest negative (per M9-A precedent): do **not** flip `HG_M9C_WHOLE_STEP_GRAPH` default-ON and do **not** merge dead lever code onto `main`. Archive `feat/m9c-cond-graph-v020-375` to `exp/m9c-cond-graph` (preserving the proven bit-exact Alternative-B implementation & P0/P3 findings), bank the `0.69 ms` Amdahl's-law finding in `doc/designs/v020-throughput-roadmap.md §2`, prune the feature branch/worktree, and proceed to the **`v0.2.0` release cut on `main @ 9db1b16f`**.

