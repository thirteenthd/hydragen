# M7 scaffold — M7-A decode quick-win + M7-B device hit-plan kernel (§362 D1/D2, §452)

Worker packet for dispatch §452 (counter 302). Branch `feat/m7-decode-v020-362`, cut from
`feat/m6-v010-release-357 @ fe0012dc`. Worktree `C:/DevOps/HydraGen/m7`; build dir
`C:/DevOps/HydraGen/build-m7-win-rel` (NEW; `build-m6-win-rel` untouched). Offline law honored:
zero ms01 touch, zero `:8080` touch, zero serve launch, zero CUDA `--unit` — the worker's own
verification is the clean W1-Rel compile plus a zero-CUDA pure-CPU probe (§447/§450 precedent).
The Architect owns live `--unit` (incl. the new `[m7b dev_hit_plan]` GPU + graph-capture cases) and
the M7-A A/B benchmark.

## 1. What landed

**M7-A (roadmap §1 D1, `HG_M7A_FAST_COMBINE`, default ON on this branch).**
- `hg_env.hpp`: `hg_m7a_fast_combine_on()` — `hg_env_bool("HG_M7A_FAST_COMBINE", true)`; the unified
  surface (§357) keeps legacy `HYDRAGEN_V2_*`/`STRATA_*` spellings resolving.
- `composition.hpp/.cpp`: latched once in `CompositionHook::open()` into `m7a_fast_combine_`
  (rule #4402: read once, never per layer). The fused-hits guard moved into two free predicates,
  `m7a_fused_hits_eligible` / `m7a_all_hit_combine_eligible`, evaluated VERBATIM by `fetch()` so the
  `[m7a combine_guard]` unit grades the shipped code (the bulk_prefill free-function precedent).
  - Guard relax: v0.1.0's `n > 1 && n <= 8` becomes `(m7a_on ? n >= 1 : n > 1) && n <= 8`. The
    kernel side already supports the single-row window — `native_moe.cu:182` (verbatim):
    ```
    return k == KU && shared != nullptr && n_tok >= 1 && n_tok <= kVerifyMaxT && n_embd > 0 && (n_embd & 3) == 0 &&
    ```
    and `combine_k10_vec4_hits` launches `dim3(ceil(n4/128), n_tok)` (native_moe.cu:191), so
    `grid.y = 1` covers a T=1 window exactly.
  - All-hit combine: when `m7a_fast_combine_ && fused_hits && pub_entries_ == n*K` (the plan lists
    EVERY routed row), `fetch()` skips `copy_rows_from_mapped` AND `moe_hit_add` entirely — zero
    mapped PCIe copy, zero `parts_dev_` traffic — waits `ev_sh_join_` as usual, and calls
    `sk::native_moe_combine_multi(hit_out_, w_dev_, shared_, bo_, N, K, (int)n, (void*)s)` reading
    `hit_out_` as the parts directly. `native_moe_combine_multi` accepts `n_tok >= 1`
    (native_moe.cu:199 `n_tok < 1` throws) and re-probes `k == KU && shared != nullptr &&
    (n_embd & 3) == 0` plus 16B alignment of `parts | shared | output` itself
    (native_moe.cu:201-202) before taking the vec4 shape.
  - Bit-exactness argument: the shipped fused arm reads planned rows of `parts_dev_` as
    `0.0f + hit` — `copy_rows_from_mapped_kernel` ZEROES the planned rows
    (`elementwise.cu:255-256`: `if (hit) { ... d[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f); }`), and
    `combine_k10_vec4_hits` then adds `hits4` into them (native_moe.cu:126/132). The all-hit arm
    feeds the same `hits4` bytes as `parts4` into the same FMA chain, i.e. `hit * w` instead of
    `(0.0f + hit) * w`. `0.0f + x == x` for every float; the only theoretical difference is the
    `-0.0f -> +0.0f` fold, which is numerically 0.000e+00 either way. The live 0.000e+00 gate is
    the Architect's A/B (Gate 2); the worker cannot run it (GPU law).
  - `HG_M7A_FAST_COMBINE=0`: `fused_hits` keeps the v0.1.0 guard verbatim and
    `all_hit_combine` is never true — the upload/add/dispatch blocks are the shipped path byte for
    byte (the A/B control arm).
  - Census: `Stats::all_hit_combine_layers` + `Stats::fused_t1_combine_layers`, printed on a
    dedicated `v2 serve m7:` line (hydragen_v2_serve.cpp, sibling of the `v2 serve graph:` line)
    ONLY when a counter is non-zero or the dev knob is latched — existing serve-log regexes never
    see a new line at the unset posture. Format per contract:
    `v2 serve m7: fast_combine=%d dev_hit_plan=%d all_hit_layers=%lld fused_t1_layers=%lld`.

**M7-B scaffold (roadmap §2 D2, `HG_DEV_HIT_PLAN`, default OFF).**
- `hg_env.hpp`: `hg_dev_hit_plan_on()` — `hg_env_bool("HG_DEV_HIT_PLAN", false)`.
- NEW `engine/include/hydragen/dev_hit_plan.hpp` + `engine/src/hydragen/dev_hit_plan.cu`, appended
  to `_hg_extra` in `hydragen_v2.cmake:37`. `DevHitPlanParams` + `build_dev_hit_plan_cuda`: ONE
  warp (32 threads), lane-0 serial walk, zero atomics, zero spin-waits, zero dynamic memory —
  CUDA-graph capturable with zero wait nodes. Grouping order = the pool's own first-appearance
  order (`expert_source.cpp:5008-5018` builds `distinct[]` by scanning r=0..n-1 and appending
  `if (first_of[i] == i)`), entries per group in ascending r (`expert_source.cpp:5130-5135`).
  `all_hit_flag_dev` gets 1 iff `n_entries == n_tok*K`.
- `build_host_hit_plan_ref` (header, pure C++): the byte-identical host reference — the [m7b] unit
  diffs the kernel's whole plan block against it, poison-prefilled, so equality past the used
  prefix proves neither side stomped the tail.
- Plan layout, VERBATIM from the shipped consumer (`composition.cpp:3461-3465` at this commit;
  `:3402-3409` at the cut):
  ```
    int32_t* cnt = h.plan_dev_;
    int32_t* gs = h.plan_dev_ + 4;
    int32_t* dst = h.plan_dev_ + 4 + (h.sink_.cap + 1);
    int32_t* tok = dst + h.sink_.cap;
    unsigned long long* gp = (unsigned long long*) (h.plan_dev_ + h.ptr_off_);
  ```
  with `cnt[0]=groups cnt[1]=entries cnt[2]=cnt[3]=0`, `gs[0]=0 gs[n_groups]=n_entries`,
  `dst[i]=tok*K+slot_in_tok`, `tok[i]=dst[i]/K`, `gp[q]=cache_base+slot_off[res_slot]`.
- `slot_off_dev` element type: `xc.slot_offsets()` returns `const uint64_t*`
  (`expert_cache.hpp:102`) — the kernel and the mirror use `uint64_t`. A uniform tier reports null
  offsets; the mirror then synthesizes `slot * max_blob`, the same arithmetic the pool's plan
  builder applies at `expert_source.cpp:5103-5104`.
- Zero-tax posture: `dev_hit_plan_` gates the scaffold's ONLY allocations (`slot_off_dev_`,
  `all_hit_flag_dev_`, inside the `use_hits` block, freed in `close()`). Unset: zero new VRAM, zero
  behavior change, the .cu compiles and nothing calls it. No call site into `execute_pre_body`
  lands this stage — that integration + coherence guards (`HG_RES_ASYNC=1`, 2-lane
  `HG_PINGPONG=1`) is the next M7-B stage with the >= +8% T=1 gate.

## 2. hit_out_ INDEXING PROOF (the contract's mandatory pre-coding check) — PASSES

Claim: `native_expert_grouped` writes a hit row at `row_idx * N` with `row_idx = tok*K + slot`,
which is exactly the row `combine_k10_vec4_hits` (and therefore the all-hit combine) reads.

1. The pool emits `dst` as the ENTRY INDEX over the window's `n_tok*K` routed rows —
   `expert_source.cpp:5130-5135` (verbatim, the VRAM-group emit; the PCIe emit at :5145-5150 is
   the same pair):
   ```
                for (int64_t i = i0; i < n; ++i)
                    if (first_of[i] == i0) {
                        P.dst[entries] = (int32_t) i;
                        P.tok[entries] = (int32_t) (i / k);
   ```
   `i` enumerates the window's routed entries in routing order, so `i == tok*k + slot_in_tok`
   (token-major, k slots each) — and the sink's own doc says it in words,
   `expert_source.hpp:382`: `int32_t* dst = nullptr;  ///< cap: the entry's row of parts (token * k + j)`.
2. The grouped kernel writes its output at exactly that row — `iq_kernels.cu:2226` (verbatim; the
   same `ent_dst[e] * L.n_embd` indexing recurs at :2279, :2325, :2370, :2415, :2808, :3824,
   :4042 across the format variants):
   ```
            if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s * sd;
   ```
   with `out = h.hit_out_` (composition.cpp:3468-3469, the `native_expert_grouped(..., h.hit_out_, ...)`
   launch) and `ent_dst = dst` from the block above.
3. The combine reads hits at the same row — `native_moe.cu:113` builds the per-token mask from the
   plan's dst values, `if (r / KU == (int) tk) atomicOr(&hit_mask, 1 << (r % KU));`, then
   `native_moe.cu:118` offsets `hits4 += tk * KU * n4;` and :132 reads
   `hits4[int64_t(expert) * n4 + c4]` — i.e. row `tk*KU + expert`, the very `r` that `dst[e]`
   carried. `KU = strata::core::kCompiledGeometry.n_expert_used` = 10 for Flash-Next
   (native_moe.cu:35).
4. `hit_out_` is a 256B-aligned `cudaMalloc` device allocation sized `mt_cap_ * topk_ * n_embd * 4`
   bytes (composition.cpp:467 at the cut), so every row `row_idx < MT*K` this window can address
   exists; `N = n_embd = 2560` for this pack, `(N & 3) == 0`.

Therefore the all-hit arm may hand `hit_out_` to `native_moe_combine_multi` as the parts pointer:
row `t*K + j` of `hit_out_` is exactly the part for token t, routed slot j — the same rows
`combine_k10_vec4_hits` adds, in the same order the combine consumes `parts4[expert*n4 + c4]`.

## 3. Unit tests + zero-CUDA probe

- `[m7a combine_guard]` (registered in `--unit`): the eligibility truth table — M7-A ON fuses
  n=1..8 and rejects n=9/no-publish/no-DEC_FAST/no-hits/no-DEC_BATCH; OFF reproduces the v0.1.0
  guard exactly (n=1 rejected, n=2..8 fused, n=9 rejected); the all-hit arm needs knob + fused_hits
  + `pub_entries == n*K` (n*K-1 rejected), and never runs with the knob off.
- `[m7b dev_hit_plan]` (registered, NOT run by the worker — GPU law): cases (i) T=1 0 pct hit,
  (ii) T=1 partial, (iii) T=1 100 pct (`all_hit_flag == 1`), (iv) T=4 duplicate experts shared
  across tokens (explicit CSR grading: `gs={0,2,4,5}`, `dst={0,31,4,35,11}`, `tok={0,3,0,3,1}`,
  `gp = base + soff[slot]` in group order), (v) T=8 max width 80 entries (flag 1), (vi) CUDA graph
  capture + two replays: 0 capture errors, 0 wait/conditional nodes in the captured graph,
  byte-identical replay output vs the host reference. The Architect runs these on the 3090.
- Zero-CUDA probe (MSVC `cl /W4 /EHsc /std:c++17`, no CUDA, no GPU): includes the SHIPPED
  `dev_hit_plan.hpp` (the reference is header-inline) and copies the two M7-A predicates VERBATIM
  from composition.cpp. Verbatim output:

```
[m7b build_host_hit_plan_ref]
  ok  (i) T=1 0pct graded (groups=0 entries=0 flag=0)
  ok  (ii) T=1 partial graded (groups=2 entries=2 flag=0)
  ok  (iii) T=1 100pct graded (groups=10 entries=10 flag=1)
  ok  (iv) T=4 shared graded (groups=3 entries=5 flag=0)
  ok  (v) T=8 max graded (groups=16 entries=80 flag=1)
  ok  unique-row + flag-rule invariants hold (entries=29 of 80, flag=0)
[m7a combine_guard]
  ok  eligibility truth table (ON n=1..8, OFF n=2..8, coverage rule)
== m7 probe: PASS (0 failures) ==
```

## 4. W1-Rel — clean Release+AVX2 build in `C:/DevOps/HydraGen/build-m7-win-rel` — PASSES

Fresh build dir (the earlier partial dir was wiped; the gate is a clean build). Verbatim recipe
(via a .bat: `call vcvars64.bat` then):

```
"C:\DevOps\toolchains\mingw64\bin\cmake.exe" -S "C:\DevOps\HydraGen\m7\engine" -B "C:\DevOps\HydraGen\build-m7-win-rel" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_AVX=ON -DGGML_AVX2=ON -DSTRATA_WERROR=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_ENABLE_CUDA=ON -DHYDRAGEN_V2_KERNELS=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_MAKE_PROGRAM=C:/DevOps/toolchains/mingw64/bin/ninja.exe
"C:\DevOps\toolchains\mingw64\bin\ninja.exe" -C "C:\DevOps\HydraGen\build-m7-win-rel" hydragen_v2_serve hydragen_v2_core_test
```

Result: `[151/151] Linking CXX executable hydragen_v2_core_test.exe`, `=== W1-REL BUILD OK ===`.
Compile-log grep over the full build log:

- **0 errors, 0 FAILED lines.**
- **0 warnings attributed to `engine/src/hydragen/` source lines** — the grep pattern
  `engine\src\hydragen\[^ ]+\.(cpp|cu)\(\d+\)` over all `warning C` lines returns nothing;
  `dev_hit_plan.cu` included (its only warning is the nvcc-generated `cudafe1.stub.c` C4211, the
  same generated-code class the §449 report documents for every .cu TU).
- 434 out-of-scope `warning C` lines total, by code: `C4211:244, C4324:111, C4244:57, C4127:13,
  C4100:2, C4068:2, C4458:2, C4189:1, C4459:1, C4702:1`. The C4211 count is 243 (the §449 baseline,
  nvcc stub files) + 1 (the new `dev_hit_plan.cu` stub). The C4189 delta vs §449 (2 -> 1) tracks
  the `-DSTRATA_BUILD_TESTS=OFF` target set (151 targets here vs 150 there; one out-of-scope
  micro-bench TU with an unused local is not configured).

`dumpbin /dependents` (CUDA 13.5 + vcvars64 environment), both exes: `ADVAPI32.dll, KERNEL32.dll,
MSVCP140.dll, VCRUNTIME140.dll, VCRUNTIME140_1.dll, api-ms-win-crt-* (10), cublas64_13.dll` —
**zero `nvcuda.dll`, zero `strata_engine`** (identical field set to the §449 exes).

Artifacts (the hand-off hashes):

```
C:\DevOps\HydraGen\build-m7-win-rel\hydragen_v2_serve.exe      54,379,520 bytes
  SHA256 91a1c72860056d4c7ea9d1a7cf8e749d6da88ffbfad31dfdb9c0773dfc236a38
C:\DevOps\HydraGen\build-m7-win-rel\hydragen_v2_core_test.exe  54,765,056 bytes
  SHA256 152a3911a620a3cef9f606f61ea6d3ca1dd31c74904d062f97d27ccbebaa1bec
```

## 5. W2-Audit

- `git ls-remote origin`: `refs/heads/feat/m6-v010-release-357 = fe0012dc1c1fa34a97f7a2a6c7b5294fb2dcf649`
  and `refs/heads/hydragen-v2 = af06395fc57d9bfe885b3282606c7000f7ceb1e8` — both frozen refs
  unchanged.
- `git -C C:/DevOps/HydraGen/m6 status --short` -> empty; `rev-parse HEAD` ->
  `fe0012dc1c1fa34a97f7a2a6c7b5294fb2dcf649`, branch `feat/m6-v010-release-357`. The m6 worktree
  is untouched.
- `build-m6-win-rel` exes keep their §449 timestamps (Dec 17 00:32) and sizes (54,372,864 /
  54,725,632 bytes) — never written by this worker.
- `git diff --name-only fe0012dc..HEAD` (this commit):
  ```
  engine/cmake/hydragen_v2.cmake
  engine/include/hydragen/composition.hpp
  engine/include/hydragen/dev_hit_plan.hpp
  engine/include/hydragen/hg_env.hpp
  engine/src/hydragen/composition.cpp
  engine/src/hydragen/dev_hit_plan.cu
  engine/src/hydragen/hydragen_v2_core_test.cpp
  engine/src/hydragen/hydragen_v2_serve.cpp
  ```
  plus this report — 9 files, exactly the authorized set. Zero forbidden files: nothing under
  `engine/src/kernels/**`, `bulk_prefill.cpp`, `expert_source.*`, `vram_pool.*`, `paged_kv.*`,
  `state_io.*`, `basin_kv.*`, `engine/src/core/*`, `engine/src/prefill/*`, `server.py`,
  `drafting.py`.

## 6. Deviations & notes

1. Path: the contract's `engine/src/kernels/native_moe.cu` lives at
   `engine/src/kernels/cuda/native_moe.cu`; its `:125-137`/`:182` references map into that file
   (`combine_k10_vec4_hits` spans :102-144, the `n_tok >= 1` probe is :181-184).
2. CUDA 13.5 has no `cudaGraphNodeTypeWaitClass`/`cudaGraphNodeTypeBarrierNode` enum values
   (driver_types.h:3780-3813); the [m7b] graph-capture clause grades the wait classes that DO
   exist in this toolkit — `cudaGraphNodeTypeWaitEvent`, `cudaGraphNodeTypeExtSemaphoreWait`,
   `cudaGraphNodeTypeConditional` — all must be 0 in the captured graph.
3. Census placement: the contract allowed folding into the expert:/graph: line OR a dedicated
   `v2 serve m7:` line; the dedicated line was chosen so no existing line's field set moves.
4. The M7-A guard lives in two free predicates (composition.hpp/.cpp, both authorized) so the unit
   grades the shipped code — the bulk_prefill free-function precedent. `fetch()` ANDs the
   kernel-side probes (`native_moe_combine_enabled` / `native_moe_combine_hits_supported`) at the
   call site, unchanged.
5. `build_dev_hit_plan_cuda` throws `std::invalid_argument` on contract violations (null pointers,
   `n_tok*K > 80`, `n_tok*K > cap`) — host-side guards only; the kernel itself stays allocation-
   and sync-free for graph capture.
6. The scaffold allocates `slot_off_dev_`/`all_hit_flag_dev_` only inside the `use_hits` block and
   only when `HG_DEV_HIT_PLAN=1`; with hits off the knob is inert (no tier to mirror). Nothing
   reads the buffers yet — no call site lands this stage.
7. Probe source lives in the worker scratch dir (not committed), like the §447/§450 probes; its
   verbatim PASS output is above, and the shipped header it exercises is the committed one.
