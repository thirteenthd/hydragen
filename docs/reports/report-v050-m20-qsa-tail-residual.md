# HydraGen v0.5.0 Stage 1 (M20) - QSA Pruned-Tail Value Moment Residual

- Target Ledger: `Ledger 609`
- Base Commit: `9215cb40dfde986d4bd706800af25d3b030a6610` (`v0.4.5` release cut)
- Status: Phase 1 Offline Implementation Complete (NO-BUILD; Phase 2 GPU/Live Certification Pending)
- Release Version Guard: `HYDRAGEN_VERSION == "0.4.5"` unchanged

## 1. Executive Summary

Stage 1 (`M20`) of HydraGen `v0.5.0` introduces a co-paged, 1-slot pruned-tail
value moment residual for sparse QSA decode attention. Under sparse top-K
selection at long context (`n_kv > width`), tokens in unselected sealed pages
are normally dropped (`zero-drop`), discarding diffuse tail attention mass.
`M20` summarizes each sealed 64-token page per KV head with a compact 528-byte
symmetric INT8 empirical mean key and value (`QsaHeadMoment`), kept co-resident
in GPU VRAM alongside page metadata with zero PCIe traffic during decode.

When sparse pruning is active (`width < n_kv`), the fused merge kernel
(`attn_merge_tail_kernel`) folds the unselected token count `n_rem` of each
pruned page as a single virtual attention slot via online log-sum-exp, using a
configurable prior weight `tail_beta` (default `1.0`). When no pruning occurs
(`width >= n_kv`) or the feature is disabled, the shipped baseline merge path
runs untouched for `0.000e+00` bit-exact invariance.

## 2. Mathematical Formulation and Native Stored-Plane Hadamard Basis Proof

For a sealed logical page `p` of `N_p = 64` tokens and KV head `kvh`, let the
native stored-plane key and value vectors be `(k_t, v_t)` in `R^256`. The
empirical page means are:

```text
k_mu[p, kvh]  = (1 / N_p) * sum_{t in p} k_t
v_bar[p, kvh] = (1 / N_p) * sum_{t in p} v_t
```

Each mean vector is quantized symmetrically to INT8:

```text
k_scale = max_abs(k_mu) / 127.0,   k_mu_q[d]  = clamp(rint(k_mu[d]  / k_scale), -127, 127)
v_scale = max_abs(v_bar) / 127.0,  v_bar_q[d] = clamp(rint(v_bar[d] / v_scale), -127, 127)
```

For a query `q_h` belonging to KV head `kvh`, let `s_p` be the number of
selected tokens in page `p`. If `n_rem = n_tok - s_p > 0`, the pruned residual
logit is:

```text
ell_p = (1 / sqrt(256)) * dot(q_h, k_mu_hat[p, kvh]) + log(n_rem) + log(beta)
```

where `beta = clamp(tail_beta, 0.05, 2.0)`. The pruned pages are combined by
online log-sum-exp into `(m_P, S_P, v_P)` with `log_Z_P = m_P + log(S_P)` and
`v_res = v_P / S_P`, then merged with the exact selected-token accumulator
`(M, L, acc)`:

```text
m_comb  = max(M, log_Z_P)
w_E     = exp(M - m_comb)
alpha_E = L * w_E
alpha_P = exp(log_Z_P - m_comb)
out     = (acc * w_E + alpha_P * v_res) / (alpha_E + alpha_P)
```

### Native Stored-Plane Hadamard Basis Proof

The orthonormal 256-point Fast Walsh-Hadamard Transform `H` satisfies
`H^T = H` and `H * H = I`, and it is linear:

- `fp16` (`kv_mode = 0`) and `int8` (`kv_mode = 1`): K and V are stored in the
  unrotated basis. `q`, `k_mu`, and `v_bar` are all in the native basis.
- `k8v4` (`kv_mode = 5`): K is unrotated INT8 while V is stored as `H * v_t`.
  By linearity, `(1 / N_p) * sum_t (H * v_t) = H * v_bar`. The decode attention
  kernel accumulates in the rotated V basis and applies the inverse `H` once
  at the output, so folding `v_bar` in the stored basis is exact.
- `q4` (`kv_mode = 4`): Both K and V are stored as `H * k_t` and `H * v_t`,
  and the caller rotates `q_h` to `H * q_h`. By orthogonality,
  `<H * q_h, H * k_mu> = <q_h, k_mu>`, and V accumulation stays linear in the
  rotated basis before the final inverse `H`.

Thus `qsa_compute_page_moment_kernel` and `qsa_compute_page_moment_cpu` compute
moments directly in each format's native stored plane with zero extra FWHT
passes.

## 3. Co-Paged VMM Memory Architecture

- `QsaHeadMoment` layout (`engine/include/strata/kernels/qsa_decode_attn.hpp`):
  - `int8_t k_mu_q[256]` (256 B)
  - `int8_t v_bar_q[256]` (256 B)
  - `float k_scale` (4 B), `float v_scale` (4 B)
  - `uint16_t n_tok` (2 B), `uint16_t pad0` (2 B), `uint32_t pad1` (4 B)
  - Total: `528` bytes per KV head, `alignas(16)`, enforced by `static_assert`.
  - For `n_head_kv = 2`, one page costs `1,056` bytes (`< 1.6%` of a 64-token
    `int8` page of `71,680` bytes).
- `PagedKvPool` (`paged_kv.{hpp,cpp}`):
  - Keeps `kCompCount` unchanged (`kCompK = 0, kCompV, kCompKS, kCompVS, kCompIdx, kCompCount`).
  - Reserves a lazy VMM range (`moment_range_`) indexed by
    `[slot_local][layer][kv_head]`, mapping 2 MiB physical chunks only when
    `enable_moments()` is active and a page moment is first populated.
  - Zeroes recycled moment slots on `alloc_page()` and synchronizes before
    unmapping in `close()`.
- `BasinKvHostArena` (`basin_kv.{hpp,cpp}`):
  - Optional GPU VRAM shadow moments (`enable_moments(pool, n_head_kv, err)`)
    indexed by `[h][layer][kv_head]`, preserving 0-PCIe tail residual lookup
    even when pruned pages are spilled to host RAM (`slot_tab[p] = -(h + 2)`).
  - Updated on `copy_page_from_kv_async` (D2D) and `populate_layer_page` (CPU
    moment helper + H2D).
- `StateIOService::restore_pages` (`state_io_service.cpp`):
  - Zero change to on-disk `--park` format (`geo_hash` and `packed_bytes`
    untouched).
  - When `kv.moments_enabled()`, recomputes `kv.compute_page_moment(p, stream)`
    after restoring pages from host RAM or disk.

## 4. Zero-Extra-Launch CUDA Graph Fusion

- `attn_merge_tail_kernel` replaces the separate tail pass with a single fused
  merge kernel launched inside `qsa_decode_attn_*` when `tail_residual_active(p)`
  is true. No extra kernel launch is added per QSA layer.
- `CompositionHook::DynPtrs` adds `qsa_slot_tab` as dynamic pointer slot `10`,
  bumping `kPtrSlots` from `10` to `11` and `kDynSlots` from `11` to `12`, with
  `max_cells` remaining the lone by-value slot at index `11`.
- Both primary hook (`hc`) and ping-pong borrower hook (`bc`) inherit
  `qsa_tail_residual` and `qsa_tail_beta`, preserving compatibility with
  `DEC_GRAPH=1`, `SPEC_GRAPH=1`, `D3` whole-step graphs, and 2-lane ping-pong.
- Shared scratch is bounded by `kTailMaxPages = 4096` and `red[8]`, targeting
  0 local/stack spills under `cuda_spill_guard`.

## 5. Hard Correctness Invariants

- **Invariant I1 (Bit-Exact Short-Context and Flag-Off Baseline):**
  When `width >= n_kv`, `n_kv < page_tokens`, `tail_vram_moments == nullptr`,
  or `tail_slot_tab == nullptr`, `qsa_decode_attn_*` executes the shipped
  baseline path or immediately exits at the fast path with `0.000e+00`
  difference (`memcmp == 0`).
- **Invariant I2 (Prefix-Cache Seed Isolation):**
  `slot_prefix_seed()` mixes the FNV-1a tag `"m20_qsa_tail_v1"`, the boolean
  `qsa_tail_residual` flag, and the `float` bit pattern of `qsa_tail_beta`
  whenever `has_indexer` is true and the posture deviates from the default
  (`on=true, beta=1.0f`).
- **Invariant I3 (Environment and CLI Surface):**
  `hg_env.hpp` provides `hg_qsa_tail_residual_on()` (default `true`, legacy
  `STRATA_QSA_TAIL_RESIDUAL` fallback via `hg_env`) and `hg_qsa_tail_beta()`
  (default `1.0f`, clamped to `[0.05, 2.0]`). `hydragen_serve.cpp` adds
  `--qsa-tail-residual` and `--qsa-tail-beta` to `takes_value` and
  `parse_args`, with explicit CLI flags overriding environment variables.

## 6. Exact 14-File Fence and Verification Matrix

### Phase 1 File Fence (vs `9215cb40dfde986d4bd706800af25d3b030a6610`)

Modified (12 files):
1. `engine/include/hydragen/basin_kv.hpp`
2. `engine/include/hydragen/composition.hpp`
3. `engine/include/hydragen/hg_env.hpp`
4. `engine/include/hydragen/paged_kv.hpp`
5. `engine/include/strata/kernels/qsa_decode_attn.hpp`
6. `engine/src/hydragen/basin_kv.cpp`
7. `engine/src/hydragen/composition.cpp`
8. `engine/src/hydragen/hydragen_serve.cpp`
9. `engine/src/hydragen/hydragen_v2_core_test.cpp`
10. `engine/src/hydragen/paged_kv.cpp`
11. `engine/src/hydragen/state_io_service.cpp`
12. `engine/src/kernels/cuda/qsa_decode_attn.cu`

Added (2 files):
13. `engine/serve/test_v050_m20_qsa_tail_residual.py`
14. `docs/reports/report-v050-m20-qsa-tail-residual.md`

Untouched guards: `engine/src/kernels/cpu/pool.cpp`,
`tools/package_release.py`, `engine/CMakeLists.txt`, and
`HYDRAGEN_VERSION == "0.4.5"`.

### Phase 1 Offline Verification (NO-BUILD)

- C++ unit suite (`hydragen_v2_core_test.cpp`): added
  `test_v050_m20_qsa_tail_residual()` covering:
  - Part (a): `0.000e+00` short-context and flag-off bit-exactness across
    `int8`, `k8v4`, and `q4`.
  - Part (b): CPU/GPU moment parity (`<= 1` LSB, scale diff `< 1e-6`) and
    multi-row speculative verify (`T = 4..7`, `beta in {1.0, 0.5}`) fused
    residual parity (`max_abs_err < 2e-3`).
  - Part (c): Controlled dense diffuse-tail proof (`4,096` tokens, `K_sel = 8`)
    requiring `>= 40%` L2 and cosine error reduction vs zero-drop.
  - Part (d): `StateIOService::restore_pages` moment recomputation parity
    (`< 1e-5`), `BasinKvHostArena` shadow moment parity (`< 1e-5`), zero leaks,
    and `hg_env` truth tables.
- Python contract suite: `engine/serve/test_v050_m20_qsa_tail_residual.py` plus
  existing offline suites (`test_hg_env.py`, `test_v040_m13_interleave.py`,
  `test_v040_m14_quantized_kv.py`, `test_v045_stateio_and_tier_retention.py`).
- Static hygiene: pure ASCII across all added lines, Python test, and report;
  balanced delimiters in `hydragen_v2_core_test.cpp`; `py_compile` clean;
  0 CMake/NVCC/MSVC builds executed in Phase 1.

### Pre-Registered Phase 2 Certification Matrix

- Dual-platform builds (Windows MSVC+NVCC and Linux GCC+NVCC) with
  `cuda_spill_guard` confirming 0 local/stack spills in
  `attn_merge_tail_kernel` and `qsa_compute_page_moment_kernel`.
- `hydragen_v2_core_unit` executing `[v050_m20 qsa_tail_residual]` PASS across
  parts (a)-(d).
- `ctest -L cpu` full regression green.
- `Gate 1` (4 x 23.5K shared-prefix capacity) confirming `< 1.6%` moment
  overhead and 0 leaks.
- `Gate 2 8/8` on the `605` verification banks.
- Live long-context `32K-128K` A/B quality and decode-latency receipts
  comparing `--qsa-tail-residual off` vs `--qsa-tail-residual on` (default
  `beta = 1.0`).
