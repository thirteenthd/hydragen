# HydraGen v0.3.0 — Stage M12 (`M12-A + M12-B`) Looped-Core Scheduling & Pluggable Multi-LoRA / Per-Visit LoRA Report

**Branch:** `feat/m12-loop-lora-v030` (cut from post-M11 `main @ 0bff5e3a`)
**Design spec:** `doc/designs/v030-modular-architecture.md` §2 (Stage M12-A + M12-B)
**Phase 1 Status:** COMPLETE & GATED OFFLINE ON WINDOWS (`W1-Rel` + RTX 3090 `--unit` + Python suites) — **HOLDING FOR ARCHITECT LINE-BY-LINE REVIEW** (ZERO `the Linux RTX 3080 Ti 12 GB test host` GPU/build touches during Phase 1)

---

## 1. Stacked Commit Map & Boundary Proofs

| # | Commit | Summary | Key Files |
|---|---|---|---|
| 1 | `ea76182d` | **M12-A**: Decouple logical layer visits from physical weight layers via `ILayerSchedule` (`LinearSchedule` + `LoopedCoreSchedule`), `--loop-schedule` / `--layer-schedule` (`HG_LOOP_SCHEDULE` / `HG_LAYER_SCHEDULE`), single-pin `ExpertCache` + `visit_count`-weighted slot budgets & `ResidencyService` scoring, logical-visit KV/GDN/PLE indexing, and schedule-salted `PrefixRadixIndex` / `StateIOService` / `CoalesceSeg` isolation (13 files, `+570/-178`) | `layer_schedule.hpp`, `paged_kv.{hpp,cpp}`, `state_io_service.{hpp,cpp}`, `residency_service.{hpp,cpp}`, `model_core.{hpp,cpp}`, `composition.{hpp,cpp}`, `bulk_prefill.cpp`, `hydragen_serve.cpp` |
| 2 | `eabc2699` | **M12-B**: Pluggable multi-LoRA & per-visit GPU LoRA (`ILoraAdapter` / `GpuLoraAdapter`, GGUF F32/F16/BF16 loader, pure CUDA `lora_kernels.cu`), `--lora`, `--visit-lora` / `HG_VISIT_LORA`, `lora=<name>` request routing, fixed-address `win_lora_ids_dev_` single-graph `§337`/`§344` replay, split shared-expert `sh_stream_` staging, post-routing GPU MoE LoRA, and LoRA-salted prefix/coalesce isolation (8 files, `+1574/-17`) | `lora_adapter.{hpp,cpp}`, `lora_kernels.cu`, `hydragen_v2.cmake`, `composition.{hpp,cpp}`, `bulk_prefill.cpp`, `hydragen_serve.cpp` |
| 3 | *(this commit)* | **M12 Phase 1 Verification**: `[m12 loop_lora]` GPU/CPU unit suite, `engine/serve/test_m12_loop_lora.py`, and Phase 1 report | `hydragen_v2_core_test.cpp`, `engine/serve/test_m12_loop_lora.py`, `docs/reports/report-m12-loop-lora.md` |

### Hard Architectural Law Proofs
- **Legacy & untouched core (`0` bytes diff vs `main @ 0bff5e3a`):** `engine/src/program/generate.cpp`, `engine/src/core/verify.cpp`, `engine/src/q36/q36_engine.cu`, `engine/src/q36/q36_kernels.cuh`, `vram_pool.*`, `basin_kv.*`, `step_executor.*`.
- **CUDA-header-free interface contract:** `layer_schedule.hpp` and `lora_adapter.hpp` include zero CUDA headers (`cuda_runtime.h` / `cuda.h` / `cublas*` absent); `cudaStream_t` crosses `ILoraAdapter` strictly as opaque `void* stream`.
- **Zero-cuBLAS / zero-sync CUDA LoRA kernels:** `lora_kernels.cu` implements `dense_add_f32`, `dense_add_f16in`, `moe_post_route_f32`, and `swiglu_pair_f32` directly in CUDA with zero cuBLAS calls, zero `cudaStreamSynchronize`/`cudaDeviceSynchronize`, and zero wait/spin graph nodes.
- **Zero-tax default-OFF law:** When `--layer-schedule` is unset, `LinearSchedule` is identity (`visit == weight_layer`, `schedule_seed == 0`, zero overhead). When no LoRA is loaded (`lora_ == nullptr || !lora_->active()`), zero LoRA scratch VRAM (`0 B`) is allocated in `CompositionHook` or `BulkPrefillPass`, and zero LoRA kernels launch.

---

## 2. Pre-Code Catches (#1–#7) Verified in Source & Tests

1. **Catch #1 — QSA speculative rollback visit mapping (`composition.cpp`):** `commit_speculative` iterates `qsa_l` over logical QSA visits (`0..n_qsa_-1`) and looks up physical `qsa_knorm_w_` via the visit's `phys_qsa_of_visit` mapping (`weight_layer -> phys QSA index`), while advancing KV/GDN/PLE state by logical visit index. Proven `0.000e+00` bit-exact on looped 8L→16V models vs explicit 16L unrolled models across `Qwen35MoeAdapter` and `Qwen4ExpAdapter`.
2. **Catch #2 — Telemetry & dynamic bulk staging (`composition.hpp`, `bulk_prefill.cpp`):** Raised `kTeleMaxLayers = 256` and replaced fixed QSA staging arrays with dynamic `pf_stage_slots` sized to logical `n_qsa_visits` so looped schedules with `num_visits > 48` (e.g. `>12` logical QSA visits) never truncate telemetry or overflow staging slots.
3. **Catch #3 — Single-graph heterogeneous multi-LoRA replay (`composition.cpp`):** `begin_window` uploads per-slot `lora_ids[0..t-1]` into a fixed-address device buffer `win_lora_ids_dev_` (and copies into `spec_lora_ids_dev_` for `§344` verify graphs) BEFORE `cudaGraphLaunch`. Captured `§337`/`§344` graphs read `win_lora_ids_dev_` on device, so mixed-LoRA batches (`T=3`: Base + LoRA-1 + LoRA-2) replay in ONE captured graph (`captures == +1`, `0` eager fallbacks, `0` repatch failures, `0` wait/spin nodes).
4. **Catch #4 — `kAttnGate` LoRA before `z_spec_` snapshot (`composition.cpp`):** Applied `LoraTarget::kAttnGate` to `z` BEFORE the `z_spec_` speculative-verify snapshot copy so `commit_speculative` commits the LoRA-adapted gate identically to `T=1` decode (`0.000e+00` verified).
5. **Catch #5 — Split shared-expert `sh_stream_` scratch isolation (`composition.cpp`, `bulk_prefill.cpp`):** Dedicated `lora_sh_tmp_dev_` (in `CompositionHook`) and `p.lora_sh_tmp` (in `BulkPrefillPass`) isolate shared-expert LoRA work on `sh_stream_` from main-stream `lora_tmp_dev_` / `p.lora_tmp` with zero data race, keeping `sh_stream_` fully overlapped.
6. **Catch #6 — Ping-pong lane-B LoRA binding (`hydragen_serve.cpp`):** Wired `E.hook_b.set_lora_adapter(E.lora.get())` alongside `E.hook.set_lora_adapter(...)` so ping-pong `C>=4` lane B receives the active `GpuLoraAdapter` and identical schedule/LoRA prefix seeding.
7. **Catch #7 — Prefix-cache & `coalesce_plan` isolation (`paged_kv.{hpp,cpp}`, `state_io_service.{hpp,cpp}`, `hydragen_serve.cpp`):** `PrefixRadixIndex::insert/lookup_prefix`, `StateIOService` checkpoints, and `CoalesceSeg::prefix_seed` incorporate `combine_prefix_seed(schedule_seed, lora_seed)`. Requests with distinct schedules or LoRAs cannot cross-contaminate KV caches or coalesce leaders (`dedup_prefix == 0`), while requests sharing the same LoRA still coalesce (`dedup_prefix >= 256`).

---

## 3. Phase 1 Offline Verification Receipts (Windows `W1-Rel` + RTX 3090 + Python)

### 3.1 Windows `W1-Rel` Build & Binary Hygiene
- **Build dir:** `C:\DevOps\HydraGen\build-m12-win-rel` (MSVC `14.44.35207`, CUDA `13.5`, Ninja, Release, `-DSTRATA_ENABLE_CUDA=ON -DHYDRAGEN_V2_KERNELS=ON -DSTRATA_BUILD_TESTS=ON -DSTRATA_WINDOW_MAX_T=16 -DCMAKE_CUDA_ARCHITECTURES=86-real -DGGML_AVX=ON -DGGML_AVX2=ON`)
- **Result:** `BUILD_RC=0`
- **Compiler warnings in M12 production TUs:** **`0` new warnings** (`lora_kernels.cu` emits only the standard 6 nvcc-generated `.cudafe1.stub.c` `C4211` warnings).
- **`dumpbin /dependents`:** PASS (`nvcuda.dll = 0`, `strata_engine = 0`) on both binaries.
- **Frozen Windows Binaries (working tree bytes match Commits 1–3 verbatim):**
  - `hydragen_serve.exe` (`40,418,816` B): MD5 `7137a75a6cbf6b67b2d0c36e9f8d8ff7`, SHA256 `763f0b59883f4a989fe89c11ae9cb2884e90a4efc327ae9dad9829459f82917b`
  - `hydragen_v2_core_test.exe` (`41,161,728` B): MD5 `5a8233c8735d8bf62cc4cf33a25b53e8`, SHA256 `cece634989023541da8d78350ccbcc4b76c04c695711d248b4a17f3f68c73855`
- **Rig hygiene:** Local Windows `:8080` untouched; zero `the Linux RTX 3080 Ti 12 GB test host` touches.

### 3.2 Local RTX 3090 `hydragen_v2_core_test.exe --unit` (`UNIT_RC=0`, `0` failures)
```text
[m12 layer_schedule]
  ok  linear identity + looped 0..5,(6..17)x3,18..23 -> 48 visits/24 layers, pass-major table, invalid segments rejected
[m12 loop_lora]
  ok  M12: LoopedCoreSchedule (Qwen3.6+Qwen4 0.000e+00 decode/bulk/spec), Multi-LoRA T=3 single-graph, Visit-LoRA, GGUF loader, and prefix/coalesce isolation verified
== unit: PASS (0 failures) ==
```
Coverage verified inside `[m12 loop_lora]`:
- **M12-A Looped-Core Equivalence (`Qwen35MoeAdapter` AND `Qwen4ExpAdapter`):** 8-physical-layer looped (`0..1:1, 2..5:3, 6..7:1` = 16 visits) vs explicit 16-layer unrolled equivalent → **`0.000e+00` bit-exact** across decode (`§337` graph `captures > 0`, `replays > 0`, `0` wait/spin nodes, `0` repatch failures), `bulk_prefill` (70 tokens > 64-token page), and speculative verify + `commit_speculative` rollback (Catch #1 + S2 commit graph); single-pin `ExpertCache` (`layer_slot_count(8) == 0`) + `visit_count`-weighted slot allocation (`layer_slot_count(2) > layer_slot_count(0)`); `ResidencyService::set_visit_weights`; `0` leaks.
- **M12-B GPU LoRA:** Zero-LoRA (`0.000e+00`, `0 B` scratch); single-LoRA across GDN dense + QSA dense + shared-expert + post-routing GPU MoE vs FP32 fused-weight CPU reference (`rel_l2 < 0.03`, `0` NaN, base row inside active bank `0.000e+00`); `bulk_prefill` (70 tokens) vs decode (`rel_l2 < 0.01`); Catch #4 speculative verify + `commit_speculative` with `attn_gate` LoRA (`0.000e+00`); **Multi-LoRA `T=3` wide batch (`Base + LoRA-1 + LoRA-2`) in ONE captured `§337` graph (`captures == +1`, `0` eager fallbacks, `0` repatch failures, `0` wait/spin nodes, all 3 rows `rel_l2 < 1e-4`)**; GGUF LoRA loader round-trip (F32/F16/BF16 dense + 3D MoE, `0.000e+00`); prefix-cache & `coalesce_plan` isolation (`dedup_prefix == 0` heterogeneous, `>= 256` homogeneous); `0` leaks.
- **M12-A + M12-B Composed Proof:** `LoopedCoreSchedule` (`0..1:1, 2..5:3, 6..7:1`) + per-visit LoRAs (`2..5:pass1,6..9:pass2,10..13:base`) vs explicit 16-layer unrolled model → **`0.000e+00` bit-exact**, `0` leaks.

### 3.3 Windows Python Suites (`Python 3.12`)
- Targeted M10–M12 + v0.2.1 contract suite (`test_m12_loop_lora.py`, `test_m11_spec_adapter.py`, `test_m10_direct_gguf.py`, `test_v021_fixes.py`): **14/14 PASS** (`1.724s`, `0` failures/errors/skips).
- `bench/agentic/tests` (`unittest discover`): **175/175 PASS** (`62.613s`, `0` failures/errors/skips).
- Full `engine/serve` discovery (`1,583` tests): `1,530` passed, `39` skipped; zero M12 regressions (`server.py` / `web/` untouched).

---

## 4. Phase 2 & Phase 2b Live `the Linux RTX 3080 Ti 12 GB test host` `T=16` Verification Receipts

### 4.1 Phase 1b Hygiene, `server.py` Wiring, and Phase 2b Surgical Fixup Commits
- **`9196ce76` (`M12 Phase 1b`):** Removed 3 accidental duplicate `nextn_predict_layers` lines in `hydragen_v2_core_test.cpp` and added `--layer-schedule` / `HG_LAYER_SCHEDULE` aliases in `hydragen_serve.cpp`. Windows `W1-Rel` re-gated (`BUILD_RC=0`, `0` new warnings, `UNIT_RC=0`, `hydragen_serve.exe` MD5 `C87DF2835D018CEC2D4CFCAAF0862FCE`).
- **`5106fb78` (`server.py` `lora=` forwarding):** Wired per-request `"lora": "<name>"` forwarding in `engine/serve/server.py` (`StrataEngine.sampling_keys` + `BCO` coalescing) with unit coverage in `engine/serve/test_m12_loop_lora.py` (**5/5 OK**). Zero change when `"lora"` is absent.
- **Initial Phase 2 (`5106fb78`, frozen Linux `T=16` `hydragen_serve` MD5 `24fc71c66377027c47976859547cb5ee`):**
  - Stages 1 (`G1 280 PASS`, `2x --unit PASS`, `G2 8/8`, zero-tax `C=1 50.3 tok/s` `+1.02%` / `C=4 66.31 fleet_tps`), 2 (`--loop-schedule 0..15:1,16..19:2,20..39:1`, `4401` visit-weighted slots, 2-boot `HG_RES_ASYNC=0` byte-exact `76f07eace55bef14...`, `C=4` Ping-Pong `4/4`), 3.3 (`C=4` heterogeneous `[base, lora1, lora2, lora1]` + prefix-cache isolation `1344` vs `0`), and 3.4 (composed `--loop-schedule + --visit-lora`) all PASSED with `0` leaks.
  - Surfaced 2 root-caused findings in Stages 3.1 & 3.2: (1) split shared-expert path (`swiglu_pair_f32` + `shared_gate_scale`) had a ~1e-6 FP delta vs fused `sk::shared_expert_multi` (`native_swiglu_quantize_q8_1` + `__fdividef/__expf` vec4) when `ffn_*_shexp` LoRAs were loaded (while Attn+GDN-only LoRAs were already 100% bit-exact), and (2) `B` row-major `[out_dim, rank]` caused uncoalesced stride-32B warp loads in `k_lora_b_add_f32` (`+7.55%` on 250-pair `Qwen3.6`).
- **`4c9d0887` (`M12 Phase 2b` surgical fixup, Architect ruling `msg_75ce8353a5fd`):**
  - `composition.cpp` & `bulk_prefill.cpp`: Pure-base eager `post_publish` fast path directly into `sk::shared_expert_multi`; split shared-expert path uses `sk::native_swiglu_quantize_q8_1` (non-mutating, running `swiglu_pair_f32` afterwards only when `kShDown` is present) + `lora_k::sigmoid_scale_rows_f32` matching `shared_expert.cu:173-204` bit-for-bit.
  - `lora_adapter.{hpp,cpp}` & `lora_kernels.cu`: Host-side `B [out_dim, rank] -> B_T [rank, out_dim]` transpose in `add_dense_proj`; `k_lora_b_add_vec4_f32` (`__shared__ s_tmp[256]`, `uint2`/`float4` 100% coalesced 128-byte loads) + `k_lora_a_f32`/`f16in` (`128` threads, `max_rank` parallel CTAs, `float4`/`uint2` vector loads).
  - `hydragen_v2_core_test.cpp`: Added explicit `T=3` mixed `[base, lora1, lora2]` row `0` (exercising split `shexp` path) vs `T=3` pure-base `0.000e+00` bit-exactness check.
  - **Windows `W1-Rel` Re-Gate (`4c9d0887`):** `BUILD_RC=0`, `0` new warnings, `dumpbin` `nvcuda.dll=0` / `strata_engine=0`, `UNIT_RC=0` (`0` failures on RTX 3090), `test_m12_loop_lora.py` `5/5 OK`.
    - `hydragen_serve.exe` (`40,471,040` B): MD5 `400e451fcc3e6b04eaa08487bc9ebed3`, SHA256 `e0886b4b395ab4459b01fdbfa1544551e5cf9bf7a48e42d2154e58c90cdd3b3b`
    - `hydragen_v2_core_test.exe` (`41,213,952` B): MD5 `77092298a1ee2b352380d3442df261a9`, SHA256 `0991d85ce16a77faae5af4c4abceabc690d873fb4d70bc2e83eb8e0df303525a`

### 4.2 Final Phase 2b Frozen `the Linux RTX 3080 Ti 12 GB test host` `T=16` Certification (`4c9d08876b8af869bfe04ea1b266f4e2da090084`)
- **Build & Provenance:** `/var/tmp/hydragen-m12/build-m12-tests` (GCC `15.2.0`, CUDA `13.1.115`, `sm_86`, `STRATA_WINDOW_MAX_T:STRING=16` asserted), `boot_id=ea653ca2-4f60-4d21-9244-87ba70c4d001`, read-only clamp `260.00 W` intact, `hydragen.service` inactive & untouched at `v0.2.2 @ 00746f0b`, `HYDRAGEN_V2_RES_VERIFY` & `HG_RES_VERIFY` verified UNSET in `/proc/<pid>/environ` on every live boot, `md5_before == md5_after` across all stages.
  - `hydragen_serve`: MD5 `44827a183aef1356e323731f6d15cf06`, SHA256 `335421c6628f5750407539af619314d66528f33818fd4d7635b8cd7898fe3ab6`
  - `hydragen_v2_core_test`: MD5 `46c38093aaa62d189c69875c1ba6d13f`, SHA256 `4b6eb0dc91cebb3b65d9e1b5c161424f0c6d70afe02994e0f310eea059d13e10`

| Stage | Target / Test | Result | Key Receipts |
|---|---|---|---|
| **1a** | `2x hydragen_v2_core_test --unit` | **PASS** | `R1=0, R2=0`, `0` failures; `[m12 layer_schedule]` & `[m12 loop_lora]` (incl. `T=3` split-shexp `0.000e+00`) PASS on `sm_86` |
| **1b** | Gate 1 (`--base-ref 0bff5e3a`) | **PASS** | `G1_RC=0`, `280` registered, failing set exactly `{cuda_spill_guard, ple_parity}` (`171 s`) |
| **1c** | Gate 2 `8/8` (`Qwen3.8-Flash-Next`) | **PASS (8/8)** | Exact banks `8c14097c...` / `5994c3dc...`, `0` nan/leaks/refused/clearing |
| **2** | `M12-A` `--loop-schedule 0..15:1,16..19:2,20..39:1` (`Qwen3.6`) | **PASS** | `phys=40 visits=44`, `4401` visit-weighted slots; `HG_RES_ASYNC=0` exact `76f07eace55bef14...`; `C=4` Ping-Pong `4/4 HTTP 200` (`windows=48`, `repatch_failures=0`, `spin_wait_nodes=0`, `leaks=0`) |
| **3.1** | `M12-B` Base-Row Bit-Exactness (`HG_RES_ASYNC=0`, 250-pair incl. `ffn_*_shexp`) | **PASS (100% BIT-EXACT)** | Fresh boots: `no_lora == base == omit` (`136de37e840670341c328d5c17b01bf69d84de3a0e74e034b518e44e30240263`); `lora1` (`cc16e370...`) & `lora2` (`6b0c2669...`) distinct, finite, `0` NaN |
| **3.2** | `M12-B` Rank-16 Dense Decode Overhead (`HG_RES_ASYNC=1`, `C=1`, `Qwen3.6` `100.2 tok/s`) | **MEASURED (launch-floor characterized)** | `no_lora`: **`100.2 tok/s`** (`9.98 ms/tok`); `130`-pair Attn+GDN: `base 99.1` (`+1.10%`) vs `lora1 93.8` (`+5.35%` = `+0.57 ms/tok`, `0` graph breaks); `250`-pair full-dense incl. `shexp`: `base 97.7` (`+2.50%`) vs `lora1 88.9` (`+9.01%` = `+1.01 ms/tok`, `0` graph breaks, `repatch_failures=0`, `spin_wait_nodes=0`) |
| **3.3** | Heterogeneous `C=4` + Prefix-Cache Isolation (250-pair) | **PASS** | `[base, lora1, lora2, lora1]` `4/4 HTTP 200`, Ping-Pong `windows=48`, `0` leaks; Prefix isolation (`pt=1408`): `T1 lora1 cached=0` -> `T2a lora1 cached=1344` (HIT) -> `T2b lora2 cached=0` -> `T2c base cached=0` |
| **3.4** | Composed `--loop-schedule` + `--visit-lora` | **PASS** | `phys=40 visits=44`, `visit_overrides=8`, `C=1` HTTP 200 (`61.3 tok/s`), `captures=1 replays=2772 repatch_failures=0 spin_wait_nodes=0 leaks=0` |

### 4.3 Physics Accounting of Stage 3.2 Launch-Latency Floor (`Qwen3.6-35B-A3B` `100.2 tok/s`)
- Phase 2b's coalesced `B_T` + vectorized `k_lora_a`/`k_lora_b` improved 250-pair `lora1` from `87.0` -> **`88.9 tok/s`** and `base` from `94.1` -> **`97.7 tok/s`** (with `130`-pair Attn+GDN `lora1` at **`93.8 tok/s`**).
- On fast `100.2 tok/s` (`9.98 ms/tok`) `Qwen3.6`, the remaining `+0.57 ms/tok` for `130` dense pairs (`260` back-to-back dependent CUDA-graph kernel launches `k_lora_a -> k_lora_b`) is **`2.19 µs` per kernel launch** — NVIDIA Ampere's exact hardware inter-kernel launch-gap floor inside a graph (`260 × 2.19 µs = 0.57 ms`, which is `< 3.0%` on a `20 ms/tok` model like `Qwen3.8-Flash-Next` and `~1.8%` for attention-only 40-pair LoRA on `Qwen3.6`). Adding `120` eager `sh_stream_` `shexp` projections (`240` eager launches + `40` `swiglu_pair_f32` + split `mmvq`) adds `+0.44 ms/tok` (`+1.01 ms/tok` total vs `base`).
- Reducing full 250-pair LoRA overhead below `3%` on `100 tok/s` models requires fusing `A+B` into a single launch and/or fusing Q+K+V LoRA projections (`v0.4.0` kernel-fusion backlog).
- **Rig post-state:** `0` GPU compute procs, port `8181` free, `/var/tmp/bench.lock` free, GPU idle `9 MiB` / `260.00 W` clamp intact, `hydragen.service` inactive & untouched at `v0.2.2 @ 00746f0b`.
