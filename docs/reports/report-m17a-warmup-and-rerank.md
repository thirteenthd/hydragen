# HydraGen v0.4.0 M17-1: Instant-Boot Sliced Warmup & Two-Timescale Expert Reranking (Phase 1 Report)

> Status: **Phase 1 NO-BUILD implementation complete** (dual-platform builds and GPU validation pending Phase 2).
> `HYDRAGEN_VERSION` remains `"0.3.6"`.

## 1. Scope & Motivation

M17-1 addresses two startup and steady-state residency bottlenecks on partial-VRAM MoE deployments:

1. **M17-A — Instant-Boot Sliced Warmup & Self-Profiling (`expert-usage.bin`)**:
   - Eliminates synchronous pre-READY expert-tier fill latency on ranked, non-hybrid live boots by seating VRAM slots incrementally (`warmup_expert_tier_slice`) in round-robin layer order so the server emits `READY` immediately while warming the tier uniformly across layers.
   - Adds a self-contained, atomic `expert-usage.bin` persistence layer so unprofiled Direct-GGUF/pack deployments learn and retain hot-expert rankings across restarts without requiring offline profiling runs.
2. **M17-B — Lossless 0-Bias Concurrency-Aware Two-Timescale EWMA (`adapt_law == 2`)**:
   - Preserves the legacy `adapt_law == 1` exact comparator rule for Gate 2 profiled parity while introducing a two-timescale EWMA planner (`fast_ewma_` + `slow_ewma_`) scaled by live concurrency `C_active` for live serving and unprofiled Direct-GGUF boots.
   - Incorporates ratio + absolute hysteresis to eliminate equal-temperature swap thrash, `Origin::Bulk` slow-path seeding to warm long-horizon experts without flooding the fast window estimator, and `M12-A` visit-weight prioritization for looped physical layers.

## 2. Exact 11-File Wave 1 / Wave 2 Topology

| Wave / Lane | File | Role |
|---|---|---|
| Wave 1 / Lane 1 | `engine/include/hydragen/hg_env.hpp` | `hg_async_warmup_mode`, `hg_async_warmup_slice_slots`, `hg_expert_rerank_law` |
| Wave 1 / Lane 1 | `engine/include/hydragen/model_core.hpp` | Sliced warmup & usage-seeded ranking declarations |
| Wave 1 / Lane 1 | `engine/src/hydragen/model_core.cpp` | `seed_ranking_from_usage`, round-robin `begin_async_warmup`, `warmup_expert_tier_slice`, first-slice `verify_slot`, shrink rewind |
| Wave 1 / Lane 1 | `engine/include/hydragen/residency_service.hpp` | Two-timescale EWMA config/stats, `set_active_concurrency`, `HGUS` usage IO API |
| Wave 1 / Lane 1 | `engine/src/hydragen/residency_service.cpp` | `plan_twoscale_law`, atomic `save_usage_file` / `load_usage_file`, `export_usage_scores` / `seed_usage_scores` |
| Wave 1 / Lane 2 | `engine/include/hydragen/composition.hpp` | `set_active_concurrency`, `export_expert_usage`, `seed_expert_usage` hook plumbing |
| Wave 1 / Lane 2 | `engine/src/hydragen/composition.cpp` | Forwarding to owning `ResidencyService` and async drain stats sync |
| Wave 1 / Lane 2 | `engine/src/hydragen/hydragen_serve.cpp` | `--expert-usage`, `pump_async_warmup_slice`, `maybe_save_expert_usage`, boot/done log lines, live `C_active` feed |
| Wave 2 / Lane 3 | `engine/src/hydragen/hydragen_v2_core_test.cpp` | `[m17a warmup_and_rerank]` C++ unit suite (Parts a-d) |
| Wave 2 / Lane 3 | `engine/serve/test_v040_m17a_warmup_rerank.py` | Offline source-contract & scoped hygiene suite |
| Wave 2 / Lane 3 | `docs/reports/report-m17a-warmup-and-rerank.md` | This Phase 1 architecture & verification-placeholder report |

## 3. Gate 2 & `kHybrid` Bit-Exactness Invariants

| Posture | `has_ranking` / `has_offline_profile` | `kHybrid` | `res_async` | `route_prior` | `HG_ASYNC_WARMUP` | `hg_async_warmup_mode` | `hg_expert_rerank_law` |
|---|---|---|---|---|---|---|---|
| Live profiled (default) | `true` / `true` | `false` | `true` | `0.0` | unset / `auto` | `true` (sliced async) | `2` (two-timescale) |
| Unprofiled Direct-GGUF | `false` / `false` | `false` | any | any | unset / `1` | `false` (no ranking) | `2` (two-timescale) |
| `kHybrid` host tier | `true` / `true` | `true` | any | any | unset / `1` | `false` (sync required before complement pin) | `2` or `1` per async/prior |
| Gate 2 profiled | `true` / `true` | `false` | `false` | `0.0` or `0.8` | unset / `auto` | `false` (sync pre-READY fill) | `1` (exact legacy law) |
| Explicit kill switch | any | any | any | any | `0` / `off` | `false` | `HG_RES_ADAPT_LAW` overrides `HG_EXPERT_RERANK` |

- `HG_ASYNC_WARMUP_SLOTS` defaults to `128` and clamps strictly to `[16, 4096]`.
- `HG_EXPERT_RERANK` accepts `auto`, `twoscale`/`1`/`2`/`on`/`true`/`yes` (`2`), `legacy`/`0`/`off`/`false`/`no` (`1`), and `static`/`none` (`0`).
- `HG_RES_ADAPT_LAW` always takes precedence over `HG_EXPERT_RERANK` and clamps to `[0, 2]`.
- `kHybrid` keeps synchronous `fill_expert_tier` before `pin_host_expert_tier` because `pin_cache_complement` requires a fully filled VRAM tier.
- On `hydragen_serve`, `HG_RES_VERIFY=2` slot integrity is preserved on the first async warmup slice via `verify_slot`.

## 4. `expert-usage.bin` 48-Byte `HGUS` v1 Format & Persistence Contract

Little-endian binary layout:

| Offset | Size | Field | Description |
|---|---|---|---|
| `0` | 4 B | `magic` | ASCII `"HGUS"` |
| `4` | 4 B | `version` | `1` (`uint32_t`) |
| `8` | 4 B | `n_layers` | Physical layer count (`int32_t`) |
| `12` | 4 B | `n_expert` | Expert count per layer (`int32_t`) |
| `16` | 8 B | `fingerprint` | FNV-1a 64-bit hash of `(n_layers, n_expert, n_embd, vocab_size)` |
| `24` | 8 B | `total_windows` | Cumulative window count (`uint64_t`) |
| `32` | 8 B | `payload_fnv1a` | FNV-1a 64-bit checksum over the float32 score array |
| `40` | 8 B | `reserved` | Zero-filled header padding |
| `48` | `4 * n_layers * n_expert` B | `scores` | Row-major `[layer][expert]` finite non-negative `float32` usage scores |

Atomic persistence & safety rules:
- Writes target `<path>.tmp`, flush and verify stream state, then atomically replace `<path>` (with Windows remove+rename fallback when destination already exists). No `.tmp` file remains on success.
- Loader validates magic, version, dimensions, model fingerprint, exact payload size, FNV-1a checksum, and finiteness/non-negativity of every float before swapping output buffers.
- Fresh services with zero routed sightings return `false` from `export_usage_scores` to avoid clobbering an existing usage file with zeros.
- `seed_usage_scores` normalizes per layer (`scale = (max_l > 8.0) ? (8.0 / max_l) : 1.0`), setting `slow_ewma_ = norm_s` and `fast_ewma_ = 0.5 * norm_s` for `adapt_law == 2`.

## 5. Two-Timescale EWMA Math (`adapt_law == 2`)

At each window end with active concurrency `C = max(1, active_concurrency_)`:

- Fast half-life: `hl_fast = max(1.0, rerank_fast_half_life) * C` (default `24 * C`).
- Slow half-life: `hl_slow = max(4.0, rerank_slow_half_life) * sqrt(C)` (default `384 * sqrt(C)`).
- Decay factors: `d_fast = exp(-ln(2) / hl_fast)`, `d_slow = exp(-ln(2) / hl_slow)`.
- Combined score per `(layer, expert)` with `M12-A` visit weight `visit_w`:
  `s = visit_w * (w_fast * fast_ewma + (1 - w_fast) * slow_ewma)` with default `w_fast = 0.70`.
- Candidate eligibility: non-resident pair must satisfy `s >= rerank_cand_floor` (default `1.75`).
- Hysteresis swap condition (strictly per-layer, globally sorted by `s_cand - s_vict`):
  `s_cand >= rerank_hyst_ratio * s_vict` (default `1.15`) AND `(s_cand - s_vict) >= rerank_min_gain` (default `1.25`).
- Steady-state swap cap (non-transition windows):
  `c_div = (C <= 1) ? 6 : (4 * C)`, `steady_cap = max(4, max_swaps_per_epoch / c_div)`, `swap_cap = min(budget, steady_cap)`.
- Bulk prefill seeding: `Origin::Bulk` sightings add `rerank_bulk_slow_weight` (default `0.05`) to `slow_ewma_` only, leaving `fast_ewma_` responsive to active decode windows.
- `export_usage_scores` reports `slow_ewma_ + 0.25 * fast_ewma_` when `adapt_law == 2`.

## 6. Phase 2 Verification Placeholders

### Stage 2.1 — Dual-Platform Builds & Core Gates (`PENDING — Phase 2`)
- Windows `W1-Rel` build & binary MD5: `PENDING — Phase 2`
- Linux `Release` build & binary MD5: `PENDING — Phase 2`
- `hydragen_v2_core_test --unit` (including `[m17a warmup_and_rerank]`): `PENDING — Phase 2`
- `--mtp-pool-latch`: `PENDING — Phase 2`
- `ctest -L cpu`: `PENDING — Phase 2`
- Gate 1 & Gate 2 `8/8` parity (`clearing_lines == 0`): `PENDING — Phase 2`

### Stage 2.2 Leg A — Async Warmup Wall-Time & Parity (`PENDING — Phase 2`)
- `HG_ASYNC_WARMUP=0` vs `auto` `spawn -> READY` wall-time: `PENDING — Phase 2`
- Slice completion time & slot rate (`warmup_ms`): `PENDING — Phase 2`
- `HG_RES_VERIFY=2` checksum verification (`0` mismatch): `PENDING — Phase 2`
- Immediate-request greedy token parity: `PENDING — Phase 2`

### Stage 2.2 Leg B — Unprofiled Direct-GGUF Self-Profiling (`PENDING — Phase 2`)
- Cold Boot 1 -> `expert-usage.bin` write & checksum: `PENDING — Phase 2`
- Warm Boot 2 Turn-1 expert hit-rate delta vs Boot 1: `PENDING — Phase 2`
- Warm Boot 2 decode `tok/s` delta vs Boot 1: `PENDING — Phase 2`

### Stage 2.2 Leg C — Two-Timescale Rerank A/B Matrix (`PENDING — Phase 2`)
- `C=1` domain-shift (`adapt_law=0` vs `1` vs `2`): `PENDING — Phase 2`
- `C=4` homogeneous (`adapt_law=0` vs `1` vs `2`): `PENDING — Phase 2`
- `C=8` heterogeneous (`adapt_law=0` vs `1` vs `2`): `PENDING — Phase 2`
