# M7-B Full CUDA-Graph Integration (§363) — §455 worker packet

Branch `feat/m7-decode-v020-362`, base `587544f5` (§452 scaffold). Contract: `docs/CHANGES.md` §455
(banked at `6baffd0b`). This stage integrates the §452 device hit-plan kernel into the shipped decode
path behind `HG_DEV_HIT_PLAN` (default OFF, `hg_env.hpp:146` untouched): the HIT subset of the
per-layer plan block is built ON DEVICE inside the §337 DEC_GRAPH / §344 SPEC_GRAPH block front, the
grouped expert launch is issued eagerly in `post_publish` on the already-built `plan_dev_`, and the
CPU pool's publish callback is suppressed on that path so it can neither clobber the device plan nor
re-launch the grouped kernel; on all-hit layers the pool dispatch is skipped completely. With the
knob unset, every new branch, allocation and launch is inert and the shipped CPU-plan path runs byte
for byte.

Commits: `332a804a` [Engine] integration + unit, `9342de86` [Engine] unit fixture sizing, this [Docs]
commit. All offline: zero GPU runs, zero `--unit`, zero serve launches, zero ms01, `:8080` untouched.

## 1. Mandatory pre-code verifications (quoted verbatim BEFORE the integration was written)

### 1a. `res_dev_` allocation condition — contract premise FAILED as written; mandated behavior implemented

The contract asks to verify "composition.cpp:616-617 allocates whenever hits_on even when
route_prior_==0.0f". At the base `587544f5` that premise is FALSE. `composition.cpp:616-617` at the
base is the window-buffer `alloc()` chain, not the residency mirror:

```
616	    if (!alloc((void**) &R_, (size_t) MT_ * HC * N, 4, "R") ||
617	        !alloc((void**) &xn_, (size_t) MT_ * HC * N, 4, "xn") ||
```

The `res_dev_` allocation lives at base `:670-673` and is gated on the route prior ONLY — with
`HG_ROUTE_PRIOR` unset and hits on, NO mirror existed:

```
670	    if (route_prior_ > 0.0f && !res_.empty()) {
671	        if (!alloc((void**) &res_dev_, (size_t) g.n_layers * (size_t) g.n_expert, 4, "res_dev")) return false;
672	        if (!host_pin((void**) &h_res_dev_, res_.size() * sizeof(int32_t), "h_res_dev", err)) return false;
673	        res_dirty_ = true;
674	    }
```

The contract's architecture section mandates the behavior ("open(): when dev_hit_plan_ && hits_on,
ensure res_dev_/h_res_dev_ allocated"), so the gate was widened inside the authorized file rather
than hard-stopping on the stale line reference (deviation 1). Current `composition.cpp:701-705`:

```
701	    if ((route_prior_ > 0.0f || dev_hit_plan_) && !res_.empty()) {
702	        if (!alloc((void**) &res_dev_, (size_t) g.n_layers * (size_t) g.n_expert, 4, "res_dev")) return false;
703	        if (!host_pin((void**) &h_res_dev_, res_.size() * sizeof(int32_t), "h_res_dev", err)) return false;
704	        res_dirty_ = true;
705	    }
```

With `dev_hit_plan_` false the condition is EXACTLY the shipped one — zero VRAM change in the unset
posture. The mirror is the same 96 KiB + pinned the route prior already uses; no second mirror was
added. `slot_off_dev_`/`all_hit_flag_dev_` remain the §452 scaffold's only two extra allocations,
still gated on `dev_hit_plan_` inside the `use_hits` block (`composition.cpp:527` onward).

### 1b. `native_expert_grouped` zero-group posture (`cnt[0] == 0`)

The HOST launcher cannot early-exit on `cnt[0]` — the count lives in VRAM and reading it would cost a
sync. What was verified instead: every grouped kernel reads the count ON DEVICE and retires with
zero work when it is 0, so the eager launch on an empty plan is safe and allocation-free. Verbatim:

`iq_kernels.cu:6434` (host entry, cap guard only):
```
6434	    if (cap_groups <= 0 || cap_entries <= 0) return;
```
`native_gu_kernel`, `iq_kernels.cu:1951-1952` (ng==0 → loop never runs):
```
1951	    const int ng = *n_groups;
1952	    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
```
`native_gu_multi_kernel`, `iq_kernels.cu:1982-1983`:
```
1982	    const int ng = *n_groups;
1983	    if (blockIdx.y >= ng) return;
```
`native_down_kernel`, `iq_kernels.cu:2218-2219`:
```
2218	    const int ng = *n_groups;
2219	    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // as native_gu_kernel
```
`native_down_multi_kernel`, `iq_kernels.cu:2247-2248`:
```
2247	    const int ng = *n_groups;
2248	    if (blockIdx.y >= ng) return;
```
The one site that indexes past `grp_start[0]` — `swiglu_q8_1_entries_kernel`, `iq_kernels.cu:2861`:
```
2861	    const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
```
With `*n_groups == 0` both reads are `grp_start[0]`, so `lo == hi` and the entry loop runs zero
iterations regardless of what `grp_start[0]` holds — safe with an empty plan. (The device plan kernel
writes `gs[0] = 0` and `cnt[0] = cnt[1] = 0` for a zero-resident layer; the [m7b] unit case (i) and
the probe case (iv) both grade that shape.)

### 1c. `expert_source.cpp` publish-callback behavior with `publish == nullptr`

The pool null-checks the callback; the walk itself decides residency and issues CPU jobs from
`kind[]`, independent of the callback. Verbatim (file is `engine/src/core/expert_source.cpp`,
deviation 2):

Walk, resident expert → kind 0 and the same device-pointer arithmetic the device kernel now does
(`:5099-5104`):
```
5099	                if (slot >= 0) {
5100	                    kd = 0;
5101	                    if (d.slot_last_plan != nullptr && d.epoch_ctr != nullptr && (int64_t) slot < d.slot_last_plan_n)
5102	                        d.slot_last_plan[(int64_t) slot] = (int64_t) *d.epoch_ctr;   // §292: this window plans this slot
5103	                    ptr = (unsigned long long) (d.cache_base + (d.cache_slot_off ? (size_t) d.cache_slot_off[slot]
5104	                                                                                 : (size_t) slot * (size_t) d.cache_blob));
```
kind commit (`:5126`), plan entry fill (`:5132-5134`), the callback call (`:5201-5202`), and the CPU
job gate that only ever fires for kind −1 (`:5239`, `:5274`):
```
5126	        for (int64_t i = i0; i < n; ++i) if (first_of[i] == i0) kind[i] = kd;
5132	            P.dst[entries] = (int32_t) i;
5133	            P.tok[entries] = (int32_t) (i / k);
5134	            ++entries;
5201	    pt("publish", fetches);
5202	    if (P.publish) P.publish(P.ctx);
5239	            if (kind[i] == -1) { any_cpu = true; break; }
5274	            if (kind[i] == -1 && ...
```
So with `sink_.publish` temporarily null: resident rows are still skipped by the walk (kind 0, no CPU
job), only misses run on the CPU, `sink_.counts/dst/tok` are still filled (attribution stays exact),
and `publish_hit_plan`'s unconditional H2D of `h_plan_` into `plan_dev_` (the clobber hazard,
`composition.cpp:3575-3576`) never fires. The suppression is save/restore around the dispatch
(`composition.cpp:3717-3724`), not a permanent change, so the non-dev path is untouched.

### 1d. `expert_cache.hpp` `slot_offsets()` element type

`engine/include/strata/core/expert_cache.hpp:102` (deviation 2: the contract cited no directory; the
header lives under `strata/core/`):
```
102	    const uint64_t* slot_offsets() const { return off_.empty() ? nullptr : off_.data(); }
```
Element type `uint64_t` — matches `DevHitPlanParams::slot_off_dev` (`const uint64_t*`) and the §452
scaffold mirror, which copies `xc.full_slots()` entries or synthesizes `slot * max_blob` when a
uniform tier reports null (the same arithmetic as `:5103-5104` above). `res_` values are slot ids
below `full_slots()` — the pool's own walk indexes the same array with the same values.

### 1e. Full `res_` mutation-site audit (Hook A + Hook B) — the `res_dirty_` coherence table

Every site that can retarget `res_` (the residency mirror the device plan reads), with how the flag
is raised (line numbers at HEAD `9342de86`):

| # | site | line | sets `res_dirty_` how |
|---|------|------|---------------------|
| 1 | `open()` hits block (route-prior resolve + initial table) | composition.cpp:431 | `res_dirty_ = true` |
| 2 | `alloc_window()` mirror alloc (widened gate) | composition.cpp:704 | `res_dirty_ = true` |
| 3 | `sync_res_dev()` success | composition.cpp:825 | clears (`= false`) |
| 4 | `close()` teardown drain | composition.cpp:840 | `= true` (drain publishes) |
| 5 | `begin_window()` §455 force (NEW) | composition.cpp:2510 | `if (dev_hit_plan_ && !res_.empty()) res_dirty_ = true;` |
| 6 | `begin_window()` residency-batch publish | composition.cpp:2517 | `= true` |
| 7 | `epoch_window_end*()` (async + sync) | composition.cpp:4120-4121 | `if (route_prior_ > 0.0f \|\| dev_hit_plan_) res_dirty_ = true;` (widened) |
| 8 | `commit_residency_async()` | composition.cpp:4253 | `if (got) res_dirty_ = true` |
| 9 | `drain_residency_async()` | composition.cpp:4262 | `= true` |
| 10 | `refresh_residency()` (Hook B borrower table swap) | composition.cpp:4289 | `= true` |
| 11 | `close()` reset | composition.cpp:803 | clears (hook dead) |

Hook B (ping-pong borrower, `res_owner_ == false`): it never drains the owner's batch (site 9 guards
`res_owner_`); it swaps its table through `refresh_residency` (site 10) and each hook owns its own
`res_dev_`/`h_res_dev_` from `alloc_window`, so the borrower's mirror follows its own table.

FORBIDDEN-file sites (`bulk_prefill.cpp`, read-only audit): tier release `:657-665`, segment shrink
`:861-864`, regrow `:907-926`, refill `:952-971`, `restore_expert_tier` `:1019-1040`,
`borrow_expert_tail` `:1423-1431`, and the bulk pass's own epoch swap `:3266-3271` — all retarget
`res_` but raise `res_dirty_` only when `route_prior_ > 0.0f`, and the epoch swap never raises it at
all. Since `bulk_prefill.cpp` is forbidden to this contract, coherence is enforced at the window
front instead: site 5 FORCES the flag every window when the knob is on, and the widened sync gate in
`begin_window` (`composition.cpp:2701-2705`) re-uploads:

```
2701        if ((route_prior_ > 0.0f || dev_hit_plan_) && res_dirty_ && res_dev_ != nullptr &&
2702            !sync_res_dev(s, err)) {
2703            err = "begin_window: the residency mirror upload failed";
2704            return false;
2705        }
```

Cost with the knob on: one 96 KiB pinned upload per window. Cost with the knob off (default): zero —
the condition is the shipped one.

## 2. The integration (what landed)

Gate split into two pure free functions (graded by the unit and the probe):

- `m7b_dev_plan_hook_active(dev_hit_plan, hits_on, pcie_mode, have_res_dev, have_slot_off)` =
  `dev_hit_plan && hits_on && pcie_mode == 0 && have_res_dev && have_slot_off` — latched ONCE in
  `open()` after every allocation it reads (`composition.cpp:609-611`), with an ACTIVE banner at
  `:613`.
- `m7b_dev_plan_width_ok(entries, cap)` = `entries >= 1 && entries <= 80 && entries <= cap` — the
  kernel's 1..80-entry contract (`dev_hit_plan.hpp`) against the plan cap; evaluated per window at
  all three call sites with the same `n`, so they cannot disagree. A T=9..16 window (90..160
  entries) falls through cleanly to the shipped CPU-plan path.

Block front (`execute_pre_body`, `composition.cpp:3440-3472`): after the router and the three D2H
publish copies, when the gate is on — eager mirror sync only in the eager posture
(`!idx_lazy_gather_ && res_dirty_`, the route-prior site's exact shape, inert during capture), then
the hadamard/quantize pair (the same pair fetch() used to issue, moved here so the eager grouped
launch finds `nat_xq_win_` ready without waiting for the host), then
`hydragen::build_dev_hit_plan_cuda(dp)` with `dp.ids_dev = ids_dev_`,
`dp.res_layer_dev = res_dev_ + layer * NE`, `dp.cache_base_addr = (uint64_t)(uintptr_t)disp_.cache_base`
(the pool's own `xc.device_slot(0)`), `dp.slot_off_dev = slot_off_dev_`, `dp.plan_dev = plan_dev_`,
`dp.ptr_off = ptr_off_`, `dp.all_hit_flag_dev = all_hit_flag_dev_`, `dp.stream = s`. Three pure
stream-ordered kernels: zero wait nodes, zero event records, so they ride the DEC_GRAPH/SPEC_GRAPH
captures; a throw becomes `failed_` with the layer named. `graph_shape()` mixes `1ull` only when
`dev_plan_hook_` (`:1624`), so a dev-plan capture can never be replayed by a non-dev-plan window and,
with the knob off, the FNV hash is byte-identical to `587544f5`'s.

Eager grouped launch (`post_publish`, `composition.cpp:3544-3566`): after `ev_pub_` and the
shared-expert fork/join, still on `s` before fetch() waits — `ev_hit_a_` record,
`sk::native_expert_grouped(L, gp, gs, cnt, dst, tok, sink_.cap, sink_.cap, nat_xq_win_, hit_scratch_,
hit_out_, (void*)s, 0)` with `publish_hit_plan`'s own pointer arithmetic verbatim (`cnt = plan_dev_`,
`gs = plan_dev_ + 4`, `dst = gs + cap + 1`, `tok = dst + cap`, `gp = (unsigned long long*)(plan_dev_
+ ptr_off_)`), `ev_hit_b_` record, one `cudaEventQuery(ev_hit_b_)` WDDM flush. A zero-entry plan is
NOT skipped host-side: the kernels retire on their device-side `*n_groups` guards (§1b). The PCIe arm
cannot exist here — the hook gate requires `pcie_mode == 0`.

fetch() (`composition.cpp:3651-3730`): when the gate is on, the hadamard/quantize pair is SKIPPED
(already in-graph), the host hit count runs the shipped loop verbatim, and
`pub_entries_ = n_hit_rows`. ALL-HIT (`n_hit_rows == n*K`): the dispatch is skipped COMPLETELY,
`st_.dev_plan_all_hit_skips++` (pool_calls/ms_pool stay untouched — the pool never ran);
`st_.routed_entries` and `res_svc_p_->note(...)` still run, and the census's
`st_.hit_entries += pub_entries_ - pcie_now` / `st_.miss_entries` keep their exact shipped meaning
(`pcie_now` is 0 in this hook). PARTIAL/ZERO: `sink_.publish` is nulled around the dispatch and
restored after (§1c). The combine tail reuses the M7-A block verbatim — all-hit feeds `hit_out_`
straight to `native_moe_combine_multi`, partial runs `copy_rows_from_mapped` + `fused_hits` on the
already-built `plan_dev_`, zero-hit takes the plain path — because `pub_entries_` drives every guard.
Per-row attribution for all-hit layers is direct (`row_hit_win_[row] = K`, `:3777`), since `sink_.dst`
is stale when the pool never walked. New Stats counters `dev_plan_layers` /
`dev_plan_all_hit_skips` print on the `v2 serve m7:` exit census line (widened print condition — an
unset run's log carries no new field).

## 3. Unit tests + zero-CUDA probe

- `[m7b integration_invariants]` (registered in `--unit`, NOT run by the worker — GPU law): the hook
  gate matrix (knob x hits x pcie_mode 0/1/2 x mirror presence), the width gate (1..80, <= cap,
  T=16 refused), the zero-residency empty plan (`cnt[0]=cnt[1]=cnt[2]=cnt[3]=0`, flag 0), the
  all-hit full plan (`cnt[1] = n*K`, flag 1, `dst` a row permutation covering each routed row once).
  Its plan fixture is sized to the shipped `h_plan_` extent (`d2_off + 2*64`, composition.cpp:445) —
  the `plan_i32` prefix alone under-sizes the u64 ptr region (commit `9342de86`).
- Zero-CUDA probe (MSVC `cl /W4 /EHsc /std:c++17`, no CUDA, no GPU): includes the SHIPPED
  `dev_hit_plan.hpp` and copies the two M7-B predicates and the fetch() count loop VERBATIM.
  Verbatim output:

```
[m7b integration probe]
  ok  hook gate matrix: 24 cells, active iff knob AND hits AND pcie_mode 0 AND both mirrors
  ok  width gate: 1..80 entries AND <= cap (T=16 window falls through to the shipped path)
       (mixed residency T=6: host hits 25, plan entries 25, groups 25, flag 0)
  ok  host count == plan entries; dst == the hit rows exactly once; skip condition == flag
  ok  zero-group plan: cnt[0]=cnt[1]=cnt[2]=cnt[3]=0, flag 0 (kernels retire on *n_groups)
  ok  combine tail: fused_hits + all_hit_combine guards unchanged for pub_entries_ = n_hit_rows
== m7b integration probe: PASS (0 failures) ==
```

The mixed-residency cell is the coherence invariant the integration rests on: the host count loop and
the device plan (host reference) agree entry-for-entry over the same `res_` and ids, and the pool-skip
condition `n_hit_rows == n*K` equals `all_hit_flag == 1` — the skip can never fire on a plan that
missed a row. Probe source lives in the worker scratch dir (not committed), like the §447/§450/§452
probes.

## 4. W1-Rel — clean Release+AVX2 build (zero GPU)

Recipe (same as §452): wipe `build-m7-win-rel`, then via `vcvars64.bat`:

```
cmake -S C:/DevOps/HydraGen/m7/engine -B C:/DevOps/HydraGen/build-m7-win-rel -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DGGML_AVX=ON -DGGML_AVX2=ON -DSTRATA_WERROR=OFF ^
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_ENABLE_CUDA=ON -DHYDRAGEN_V2_KERNELS=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_MAKE_PROGRAM=C:/DevOps/toolchains/mingw64/bin/ninja.exe
ninja -C C:/DevOps/HydraGen/build-m7-win-rel hydragen_v2_serve hydragen_v2_core_test
```

Result at HEAD `9342de86`: `[151/151]`, `=== W1-REL BUILD OK ===`, `grep -c error` = 0, warnings
attributable to `engine\src\hydragen\*.(cpp|cu)` source lines = 0 (the 434 warning lines all carry
`engine\include\strata\...` header or frozen `engine\src\core`/`engine\src\kernels` paths — the same
pre-existing set §452 reported). Artifacts:

```
hydragen_v2_serve.exe      54,401,536 B  SHA256 266cadcef2fe0409ee6f3790740f67be5973d6ec44bfc9b1893626e278405608
hydragen_v2_core_test.exe  54,772,736 B  SHA256 67d52ce32efd6c39ee42e966eec1edb0b021d2663ea3c86c83671c0c19001f52
```

`dumpbin /dependents` on both: zero `strata_engine`, zero `nvcuda`, zero `cudart` imports (the CUDA
runtime is statically linked; `cublas64_13.dll` is the same cublas import §452's exes carried).

## 5. W2-Audit

- Frozen refs: `git ls-remote origin feat/m6-v010-release-357` =
  `fe0012dc1c1fa34a97f7a2a6c7b5294fb2dcf649`; `git -C C:/DevOps/HydraGen/m6 rev-parse HEAD` =
  `fe0012dc1c1fa34a97f7a2a6c7b5294fb2dcf649`, `git status --short` empty (worktree clean). The
  `build-m6-win-rel` directory was never touched; `hydragen-v2` was never merged into.
- `git diff --name-only 587544f5..HEAD` (this stage): `engine/include/hydragen/composition.hpp`,
  `engine/src/hydragen/composition.cpp`, `engine/src/hydragen/hydragen_v2_serve.cpp`,
  `engine/src/hydragen/hydragen_v2_core_test.cpp`, plus this report — 5 files, inside the authorized
  6 (`dev_hit_plan.hpp` needed no signature change). Forbidden grep over the diff: zero hits under
  `engine/src/kernels/**`, `bulk_prefill.cpp`, `expert_source.*`, `vram_pool.*`, `paged_kv.*`,
  `state_io.*`, `basin_kv.*`, `engine/src/core/*`, `engine/src/prefill/*`, `server.py`,
  `drafting.py`, `docs/CHANGES.md`, `hg_env.hpp`.
- Zero-CUDA probe: PASS verbatim above.
- Opt-in law: `hg_env.hpp` untouched; `HG_DEV_HIT_PLAN` default stays OFF. Every new allocation
  (`res_dev_` gate widening — inert when the knob is off), launch (three block-front kernels, the
  eager grouped launch) and branch (fetch arms, attribution, census, `graph_shape` mix) is gated on
  `dev_hit_plan_`/`dev_plan_hook_`.

## 6. Deviations & notes

1. **Contract premise on `res_dev_` allocation failed as written** (§1a): base `:616-617` is the
   window-buffer chain; the mirror alloc at base `:670-673` is gated on `route_prior_` ONLY, NOT on
   `hits_on`. The contract's architecture section mandates the ensure-allocated behavior, so the gate
   was widened inside the authorized file (`composition.cpp:701`) instead of hard-stopping on the
   stale reference. Quoted both sides above.
2. **Paths**: `expert_source.cpp` lives at `engine/src/core/expert_source.cpp` (a second copy at
   `engine/sycl/src/core/expert_source.cpp`, untouched); `slot_offsets()` lives at
   `engine/include/strata/core/expert_cache.hpp:102`. Same read-not-edit law as §452 deviation 1.
3. **`native_expert_grouped` has no host-side `cnt[0]==0` early-exit** — the count is in VRAM; the
   verified posture is device-side retirement (§1b, quoted). The eager launch is issued
   unconditionally when the gate is on; an empty plan costs one no-op launch.
4. **All-hit skip is host-decided**: `n_hit_rows == n*K` from the shipped host count loop, proven
   equal to the device plan's `all_hit_flag == 1` by the probe (same `res_`, same ids, pcie_mode 0).
   `all_hit_flag_dev_` itself is never read back — no D2H, no sync on the hot path.
5. **Mirror freshness without editing the forbidden file**: `begin_window` forces `res_dirty_` every
   window when the knob is on (§1e site 5) rather than patching the seven `bulk_prefill.cpp` sites;
   cost is one 96 KiB pinned upload per window, zero with the knob off.
6. **Census semantics**: `pool_calls`/`ms_pool` do NOT count all-hit-skipped layers (the pool never
   ran); `hit_entries`/`miss_entries`/`routed_entries`/residency `note()` keep their exact shipped
   meaning on every dev-plan arm. The `v2 serve m7:` line gained `dev_plan_layers`,
   `dev_plan_all_hit_skips`, `dev_plan_active` fields; its print condition widens so an unset run
   still prints no m7 line at all.
7. **Probe/unit caught a real fixture bug pre-build**: a plan buffer sized `plan_i32_` under-sizes
   the u64 `ptr` region (heap corruption under `/W4` MSVC); the shipped extent is
   `d2_off_ + 2*64` (`composition.cpp:445`). Fixed in both the unit and the probe (`9342de86`).
8. The `HG_RES_ASYNC`/`HG_PINGPONG`/`PF_BORROW` coherence claim is static (audit table §1e + probe);
   live parity under those knobs is the Architect's Gate 2 (`HG_DEV_HIT_PLAN=1` vs `0`, `0.000e+00`)
   on a quiet GPU — this worker ran zero GPU code.
