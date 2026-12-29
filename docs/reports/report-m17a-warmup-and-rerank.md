# HydraGen v0.4.0 M17-1: Instant-Boot Sliced Warmup, Persisted Self-Profiling & Concurrency Expert Reranking

> Status: **Phase 2b CERTIFIED (100% PASS across Windows W1-Rel & Linux Release GPU gates)** at frozen code tip `06c84cb6cbcd47abd160f4674df105b16e09d5a2`.
> `HYDRAGEN_VERSION` remains `"0.3.6"` (no git tags cut).

## 1. Scope & Motivation

M17-1 addresses startup latency, unprofiled Direct-GGUF self-profiling, and concurrency-aware expert residency adaptation on partial-VRAM MoE deployments while preserving 100% lossless routing (`STRATA_ROUTE_PRIOR=0.0` default) and Gate 2 `8/8` bit-exactness:

1. **M17-A — Instant-Boot Sliced Warmup & Persisted Self-Profiling (`expert-usage.bin`)**:
   - Eliminates synchronous pre-READY expert-tier fill latency on ranked, non-hybrid live boots by seating VRAM slots incrementally (`warmup_expert_tier_slice`) in round-robin layer order via live-slot-bounded `ExpertCache::assign_slot`, emitting `READY` immediately while warming uniformly across layers.
   - Adds an atomic 48-byte `HGUS` v1 `expert-usage.bin` persistence layer (backed by a passive 384-window `slow_ewma_` accumulator even under `adapt_law == 1`) so unprofiled Direct-GGUF/pack deployments learn and retain hot-expert rankings across restarts with zero offline profiling.
2. **M17-B — Empirical Concurrency Reranking Matrix & `plan_global` Full-Tier Fast-Exit**:
   - Implements concurrency-aware two-timescale EWMA reranking (`adapt_law == 2`, opt-in via `HG_EXPERT_RERANK=twoscale` or `HG_RES_ADAPT_LAW=2`) alongside the exact cadence-1 comparator law (`adapt_law == 1`).
   - Adds a full-tier `plan_global` fast-exit (`free_by_room.empty()` + `cache.resident() < live_slots` guard) cutting full-tier host `decide` CPU time by `53%–84%` across both laws with zero swap behavior change.
   - Empirical 12 GB GPU A/B certification (`C=1` domain-shift, `C=4` homogeneous, `C=8` heterogeneous) resolved the pre-registered default decisively in favor of `HG_EXPERT_RERANK=auto -> adapt_law == 1` (plus passive 384-window `slow_ewma_` persistence) because `HG_RES_ASYNC=1` overlaps PCIe H2D copies behind CPU `ExpertPool` work at `sync = 0.0 ms`, making responsive cadence-1 adaptation strictly superior across all three concurrency regimes.

## 2. Exact 11-File Wave 1 / Wave 2 Topology

| Wave / Lane | File | Role |
|---|---|---|
| Wave 1 / Lane 1 | `engine/include/hydragen/hg_env.hpp` | `hg_async_warmup_mode`, `hg_async_warmup_slice_slots`, `hg_expert_rerank_law` (Option A default `auto -> 1`, `twoscale -> 2`, `static/none/0 -> 0`) |
| Wave 1 / Lane 1 | `engine/include/hydragen/model_core.hpp` | Sliced warmup & usage-seeded ranking declarations |
| Wave 1 / Lane 1 | `engine/src/hydragen/model_core.cpp` | `seed_ranking_from_usage`, round-robin `begin_async_warmup`, live-slot-bounded `assign_slot` `warmup_expert_tier_slice`, first-slice `verify_slot`, shrink rewind |
| Wave 1 / Lane 1 | `engine/include/hydragen/residency_service.hpp` | Two-timescale EWMA config/stats, `set_active_concurrency`, passive `slow_ewma_` accumulation under `adapt_law == 1`, `HGUS` usage IO API |
| Wave 1 / Lane 1 | `engine/src/hydragen/residency_service.cpp` | `plan_twoscale_law`, `plan_global` full-tier fast-exit, unprofiled `law 1` bulk+window cold seating, atomic `save_usage_file`/`load_usage_file`, `export_usage_scores`/`seed_usage_scores` |
| Wave 1 / Lane 2 | `engine/include/hydragen/composition.hpp` | `set_active_concurrency`, `export_expert_usage`, `seed_expert_usage` hook plumbing |
| Wave 1 / Lane 2 | `engine/src/hydragen/composition.cpp` | Forwarding to owning `ResidencyService` and async drain stats sync |
| Wave 1 / Lane 2 | `engine/src/hydragen/hydragen_serve.cpp` | `--expert-usage`, `pump_async_warmup_slice`, `maybe_save_expert_usage`, boot/done log lines, live `C_active` feed |
| Wave 2 / Lane 3 | `engine/src/hydragen/hydragen_v2_core_test.cpp` | `[m17a warmup_and_rerank]` C++ unit suite (Parts a-d, incl. partial VMM shrink + `assign_slot` collision guard and 200-window `law 1` `slow_ewma_` persistence) |
| Wave 2 / Lane 3 | `engine/serve/test_v040_m17a_warmup_rerank.py` | Offline source-contract & scoped hygiene suite (`7/7` OK) |
| Wave 2 / Lane 3 | `docs/reports/report-m17a-warmup-and-rerank.md` | Architecture & Phase 2/2b verification report |

## 3. Gate 2 & `kHybrid` Bit-Exactness Invariants

| Posture | `has_ranking` | `kHybrid` | `res_async` | `route_prior` | `HG_ASYNC_WARMUP` | `hg_async_warmup_mode` | `hg_expert_rerank_law` |
|---|---|---|---|---|---|---|---|
| Live profiled (default) | `true` | `false` | `true` | `0.0` | unset / `auto` | `true` (sliced async) | `1` (+ passive `slow_ewma_`) |
| Unprofiled Direct-GGUF | `false` | `false` | any | any | unset / `1` | `false` (no ranking yet) | `1` (+ passive `slow_ewma_`) |
| `kHybrid` host tier | `true` | `true` | any | any | unset / `1` | `false` (sync before complement pin) | `1` |
| Gate 2 profiled | `true` | `false` | `false` | `0.0` or `0.8` | unset / `auto` | `false` (sync pre-READY fill) | `1` (exact legacy law, `HG_STATE_IO=0`) |
| Opt-in two-timescale | any | any | any | any | any | per above | `2` (`HG_EXPERT_RERANK=twoscale` or `2`) |
| Explicit static/off | any | any | any | any | `0` / `off` | `false` | `0` (`HG_EXPERT_RERANK=static`/`0` or `HG_RES_ADAPT_LAW=0`) |

- `HG_ASYNC_WARMUP_SLOTS` defaults to `128` and clamps strictly to `[16, 4096]`.
- `HG_RES_ADAPT_LAW` always takes precedence over `HG_EXPERT_RERANK` and clamps to `[0, 2]`.
- `kHybrid` keeps synchronous `fill_expert_tier` before `pin_host_expert_tier` because `pin_cache_complement` requires a fully filled VRAM tier.
- On `hydragen_serve`, `HG_RES_VERIFY=2` slot integrity is preserved on the first async warmup slice via `verify_slot`, and live-slot-bounded `assign_slot` seating stays race-free under mid-warmup `v2 vram guard` partial VMM shrinks.

## 4. `expert-usage.bin` 48-Byte `HGUS` v1 Format & Persistence Contract

Little-endian binary layout:

| Offset | Size | Field | Description |
|---|---|---|---|
| `0` | 4 B | `magic` | ASCII `"HGUS"` |
| `4` | 4 B | `version` | `1` (`uint32_t`) |
| `8` | 4 B | `n_layers` | Physical layer count (`int32_t`) |
| `12` | 4 B | `n_expert` | Expert count per layer (`int32_t`) |
| `16` | 8 B | `fingerprint` | FNV-1a 64-bit hash of `"HGUS-v1"` + `(n_layers, n_expert, n_embd, vocab_size)` |
| `24` | 8 B | `total_windows` | Cumulative window count (`uint64_t`) |
| `32` | 8 B | `payload_fnv1a` | FNV-1a 64-bit checksum over the float32 score array |
| `40` | 8 B | `reserved` | Zero-filled header padding |
| `48` | `4 * n_layers * n_expert` B | `scores` | Row-major `[layer][expert]` finite non-negative `float32` usage scores |

- Writes atomically to `<path>.tmp`, flushes and closes the file before replacing `<path>` (with Windows remove+rename fallback).
- Rejects bad magic, unsupported version, dimension mismatch, model fingerprint mismatch, truncated/wrong size, FNV-1a mismatch, or non-finite/negative floats.
- Zero-sighting sessions return `false` from `export_usage_scores` so idle restarts never clobber a valid usage file.
- `seed_usage_scores` normalizes per layer (`scale = (max_l > 8.0) ? (8.0 / max_l) : 1.0`) and seeds `slow_ewma_ = norm_s` plus `usage_` / `fast_ewma_ = 0.5 * norm_s`.

## 5. Phase 2 / Phase 2b Certification Receipts (Frozen Code Tip `06c84cb6`)

### Stage 2.1 — Dual-Platform Builds & Core Regression Gates (`100% PASS`)

| Platform / Gate | Result | Receipt |
|---|---|---|
| Windows `W1-Rel` (`T=16`, `sm_86`) build | **PASS** | `hydragen_serve.exe` `50,051,072 B` MD5 `53f03490d6fbd74988657d830b75a424`; `hydragen_v2_core_test.exe` `51,172,352 B` MD5 `1834bca70f84253d33580996bc51f0b1` |
| Windows `hydragen_v2_core_test.exe --unit` | **PASS** | `0` failures (incl. `[m17a warmup_and_rerank]` Parts a-d, partial VMM shrink + `assign_slot`, 200-window `law 1` persistence) |
| Linux `Release` (`T=16`, `sm_86`) build | **PASS** | `hydragen_serve` `59,210,536 B` MD5 `f7e4750550c269c175bac56873b4c796`; `hydragen_v2_core_test` `60,933,016 B` MD5 `2eb736e92a511eaf70d26eccae69078e` |
| Linux `2x HG_RES_ASYNC=0 --unit` | **PASS** | `0` failures on both runs, `BYTE_IDENTICAL` diff |
| Linux `--mtp-pool-latch` | **PASS** | `RC=0` |
| Linux `ctest -L cpu -j 8` | **PASS** | `162/162` (`RC=0`) |
| Linux Gate 1 vs `d0da9c5c` | **PASS** | `GATE1 RC=0` (`282` registered: `gpu=120`, `cpu=162`, exact known failing set `{cuda_spill_guard, ple_parity}`) |
| Linux Gate 2 (`8/8`) | **PASS** | `8/8` exact banked SHA-256 (`8c14097c925655ef...` pinned, `5994c3dc0af604fc...` unpinned), `clearing=0`, `leaks=0` |
| Offline Python suites | **PASS** | `77/77` OK (`m17a` 7, `m16` 7, `m15` 8, `m14` 20, `m13` 13, `monitor` 16, `hg_env` 6), `0` CJK / `0` forbidden tokens |

### Stage 2.2 Leg A — Instant-Boot Sliced Warmup Wall-Time, Integrity & Immediate-Request Parity (`12 GB` `Flash-Next`, `4,272` slots = `7,113 MiB`)

| Arm | `spawn -> READY` | Background Warmup | Greedy Hash | `decode tok/s` | `HG_RES_VERIFY=2` | `slice_failed` / Leaks |
|---|---|---|---|---|---|---|
| `LEG_A_SYNC` (`HG_ASYNC_WARMUP=0`) | `18,866.5 ms` | Sync pre-READY (`4,272` slots) | `a324f98e527f5d4a` | `51.06` | `8/8` checked, `0 MISMATCH` | `0` / `0` |
| `LEG_A_ASYNC_BG` (`auto`, idle settle) | `17,608.2 ms` (`-1,258.3 ms`) | `4,272/4,272` in `321.2 ms` | `a324f98e527f5d4a` | `51.40` | `8/8` checked, `0 MISMATCH` | `0` / `0` |
| `P2B_LEG_A_IMM` (`auto`, 0 ms immediate) | `19,341.6 ms` | `1,280` sliced -> `4,188/4,188` in `91.0 ms` (survived mid-warmup `v2 vram guard` `4272->4188` shrink) | `a324f98e527f5d4a` | `50.43` | `8/8` checked, `0 MISMATCH` | `0` / `0` |

- Phase 2 initial testing caught `cache_.admit` handing out unmapped tail slots after a mid-warmup `v2 vram guard` shrink (`4272 -> 4266`); Phase 2b replaced `admit` with live-slot-bounded `assign_slot` seating (`[lo, min(hi, cache_.slots()))`), eliminating `slice failed` / `invalid argument` completely while keeping `decide_ms = 6.3 ms`, `plan_rejects = 0`, and bit-exact greedy parity (`a324f98e527f5d4a`).

### Stage 2.2 Leg B — Unprofiled Direct-GGUF Self-Profiling Across Restarts (`Qwen3.6-35B-A3B-UD-Q4_K_XL`, `--tier-mib 2560`, NO `--expert-profile`)

| Boot / Turn (Default `auto -> law 1 + slow_ewma_`) | VRAM Hit Rate | Wall `tok/s` | Decode `tok/s` | `p99` TPOT | Swaps | `decide` ms | `expert-usage.bin` / Warmup | Leaks |
|---|---|---|---|---|---|---|---|---|
| Cold Boot 1 Turn 1 (empty `--park`) | `45.63%` | `51.82` | `71.83` | `18.84 ms` | `2,675` | `4.4 ms` | None loaded | `0` |
| Cold Boot 1 (3 turns -> `QUIT`) | `54.06%` | — | — | — | — | — | Saved `41,008 B` (`48 + 40*256*4`, `windows=293`) | `0` |
| Warm Boot 2 Turn 1 (same `--park`, NO profile) | **`62.67%` (`+17.04 pp`)** | **`58.58` (`+13.05%`)** | **`76.81` (`+6.93%`)** | **`15.54 ms` (`-17.5%`)** | **`1,672` (`-37.5%`)** | `4.1 ms` | Loaded (`seeded_ranking=1`); async warmed `1,360/1,360` slots in `111.9 ms` | `0` |

### Stage 2.2 Leg C — Concurrency Re-Ranking A/B Matrix & `plan_global` Fast-Exit (`12 GB` `Flash-Next`, `16.4%` residency, `HG_RES_ASYNC=1`, `STRATA_ROUTE_PRIOR=0.0`)

Pre-registered 3-law baseline matrix (Phase 2, pre-fast-exit `decide` ms in parentheses) + Phase 2b fast-exit verification:

| Workload | Law | Fleet Decode `tok/s` | Wall `tok/s` | `p50` / `p99` TPOT | VRAM Hit | Swaps (`sw/w`) | Copy MiB | `decide` ms (P2 -> P2b) | Rejects / Leaks |
|---|---|---|---|---|---|---|---|---|---|
| **C=1 domain-shift** | `law 0` (`static`) | `44.19` | `37.17` | `22.07` / `35.71 ms` | `56.53%` | `7,680` (`14.66`) | `12,736` | `14.6 ms` | `0` / `0` |
| **C=1 domain-shift** | **`law 1` (`auto` default)** | **`50.43`** (`50.56` P2) | **`40.87`** | **`19.25` / `26.16 ms`** | **`67.96%`** | `15,708` (`29.98`) | `26,072` | `144.0 -> 33.7 ms` (`-76.6%`) | `0` / `0` |
| **C=1 domain-shift** | `law 2` (`twoscale`) | `47.37` (`45.93` P2) | `39.10` | `20.49` / `29.24 ms` | `63.64%` | `11,298` (`21.56`) | `18,919` | `865.6 -> 135.8 ms` (`-84.3%`) | `0` / `0` |
| **C=4 homogeneous** | `law 0` (`static`) | `294.00` | `61.26` | `48.62` / `86.73 ms` | `57.37%` | `5,992` (`21.40`) | `10,006` | `17.8 ms` | `0` / `0` |
| **C=4 homogeneous** | **`law 1` (`auto` default)** | **`317.24`** | **`63.95`** | **`46.41` / `70.20 ms`** | **`63.12%`** | `13,874` (`49.55`) | `22,881` | `147.1 ms` | `0` / `0` |
| **C=4 homogeneous** | `law 2` (`twoscale`) | `305.11` | `63.03` | `47.91` / `69.50 ms` | `61.52%` | `5,789` (`20.68`) | `9,761` | `591.6 ms` | `0` / `0` |
| **C=8 heterogeneous** | `law 0` (`static`) | `434.06` | `46.77` | `117.41` / `165.77 ms` | `38.90%` | `3,881` (`32.61`) | `6,424` | `12.1 ms` | `0` / `0` |
| **C=8 heterogeneous** | **`law 1` (`auto` default)** | **`477.57`** (`475.09` P2) | **`50.75`** | **`108.52` / `150.83 ms`** | **`47.89%`** | `8,764` (`73.65`) | `14,346` | `84.9 -> 39.9 ms` (`-53.0%`) | `0` / `0` |
| **C=8 heterogeneous** | `law 2` (`twoscale`) | `443.74` (`438.95` P2) | `48.06` | `114.28` / `159.95 ms` | `40.96%` | `4,121` (`34.63`) | `6,892` | `285.0 -> 64.9 ms` (`-77.2%`) | `0` / `0` |

**Physical Root-Cause Synthesis:**
- Across every run under `HG_RES_ASYNC=1`, `residency pass:` recorded **`sync = 0.0 ms`** because background PCIe H2D swap copies overlap completely behind CPU `ExpertPool` execution (`4.7–7.9 s` per run).
- Consequently, every percentage point of VRAM hit rate directly removes critical-path CPU compute. `adapt_law == 1` outperformed `law 0` (static) at **all three** concurrencies (`+14.4%` at `C=1`, `+7.9%` at `C=4`, `+10.0%` and `+8.99 pp` hit at `C=8`), whereas `adapt_law == 2`'s concurrency-scaled damping and steady `swap_cap` traded critical-path hit rate (`-1.60` to `-6.93 pp`) to save already-hidden background PCIe bytes (`-27%` to `-57%` `copy_mb`).
- Keeping `HG_EXPERT_RERANK=auto -> adapt_law == 1` (with passive 384-window `slow_ewma_` persistence and the `plan_global` full-tier fast-exit) captures the full throughput win across `C=1/C=4/C=8`, slashes full-tier `decide` CPU time (`-53%` to `-84%`), delivers `+17.04 pp` / `+13.05%` Turn-1 Direct-GGUF self-profiling convergence, and retains `HG_EXPERT_RERANK=twoscale` (`adapt_law == 2`) as a clean opt-in for bandwidth-constrained or synchronous hosts.
