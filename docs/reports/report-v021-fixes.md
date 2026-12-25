# HydraGen `v0.2.1` (`F1`–`F5`) — Phase 1 Offline Implementation & Gate Report

**Branch:** `feat/v021-post-bench-fixes` (cut from `origin/main @ 7f463637350410f4be6d97bb2e895b55d36d9858`, post-`v0.2.0` tag `18ad23cc`)  
**Phase 1 Status:** **COMPLETE & GATED (OFFLINE WINDOWS)** — **HOLD** for Architect line-by-line review.  
**Rig Hygiene:** **ZERO** `the Linux RTX 3080 Ti 12 GB test host` builds, probes, or GPU/CPU load during Phase 1 (`bot:Tester` holds `/var/tmp/bench.lock` for the fresh upstream Strata `4K–128K` comparison run). Local Windows `:8080` untouched.

---

## 1. Per-Item Implementation & File:Line Map (`F1`–`F5`)

| Item | Scope & Default Posture | Exact Files & Anchors | Key Invariants |
|---|---|---|---|
| **`F1`** | `BGEN (!r.solo)` cache-reuse accounting fix (**always ON**) | `engine/src/hydragen/hydragen_serve.cpp:4737-4745`<br>`engine/serve/test_v021_fixes.py:76-114` | Replaces hardcoded literal `0` in field 8 (`reused`) of the `!r.solo` admission `DONE` line with `(long long) r.adopted_cells` (matching solo `DONE` at `:2397`). Verified `StrataEngine.last` is thread-local (`server.py:1337-1349`), preserving `reused` through `_apply_bdone` and slot→solo `reused0` into `usage.prompt_tokens_details.cached_tokens` and `/metrics` `totals["reused"]`. |
| **`F2`** | `/v1/models` `context_length` compatibility (**always ON**) | `engine/serve/server.py:8655-8660`<br>`bench/agentic/agentic_bench/client.py:103-105`<br>`engine/serve/test_v021_fixes.py:117-123`<br>`bench/agentic/tests/test_client.py:260-285` | Exposes top-level `"context_length": svc.reported_ctx()` alongside `"meta": {"n_ctx": svc.reported_ctx()}` on `GET /v1/models` (inherited by all model aliases), and adds `(data[0].get("meta") or {}).get("n_ctx")` fallback in `Client.probe()`. |
| **`F3`** | Pure active decode vs mid-decode `bulk_prefill` pause & fleet share separation (**always ON, backwards-compatible protocol**) | `engine/src/hydragen/hydragen_serve.cpp:430-433, 2403-2410, 4364, 4617-4639, 5435, 5487-5493`<br>`engine/serve/server.py:2139-2148, 5359-5362, 7141-7168, 7282-7365`<br>`bench/agentic/agentic_bench/metrics.py:185-205, 387-392`<br>`engine/serve/test_v021_fixes.py:126-162`<br>`bench/agentic/tests/test_metrics.py:132-145` | `Slot` tracks `bulk_pause_ms` (charged across peer `bulk_prefill` + `bulk_close` for already-admitted slots) and `fleet_decode_ms` (`win_ms / n_dec` per decode window so summing over completed slots equals exact non-overlapping engine decode wall time). `BDONE` keeps `f[4]` as legacy wall-clock decode ms and appends optional `f[5] = active_decode_ms` and `f[6] = fleet_decode_ms` (`0 <= fleet <= active <= wall`). `server.py` keeps 5-field legacy compat, carries all three fields through `carry_leg`/`add_carry`/`request_stats`, and exposes them in `/metrics` `totals` and per-request history. `metrics.py` `totals_delta` + `prefill_decode_split` expose pure `decode_tok_s` (per-stream active), `decode_fleet_tok_s`, `decode_wall_tok_s`, and `bulk_pause_ms` with full fallback for legacy servers. |
| **`F4a`** | Auto-scale `--prefix-cache-entries` under `--batch auto` (**always ON**) | `engine/src/hydragen/bulk_prefill.cpp:414-420`<br>`engine/src/hydragen/hydragen_serve.cpp:95, 165, 302-304, 4791-4800`<br>`engine/src/hydragen/hydragen_v2_core_test.cpp:3162-3170` | Pure helper `v2_auto_prefix_entries(cur, batch_slots, batch_auto, explicit_set)` scales default `12 → max(16, batch_slots)` under `--batch auto` when neither `--prefix-cache-entries` nor `HG_PREFIX_ENTRIES` was explicitly set. Explicit CLI/env always wins verbatim; fixed numeric `--batch N` leaves `cur` untouched. |
| **`F4b`** | Bounded `C=4` arrival-coalescing & wider finishing-peer defer lever (**default OFF**: `HG_V021_C4_COALESCE`) | `engine/include/hydragen/hg_env.hpp:156-158`<br>`engine/src/hydragen/bulk_prefill.cpp:422-430`<br>`engine/src/hydragen/hydragen_serve.cpp:96-97, 3194-3220`<br>`engine/src/hydragen/hydragen_v2_core_test.cpp:3172-3188` | Default-OFF (`0`-diff vs `v0.2.0` when unset/`=0`). When armed (`HG_V021_C4_COALESCE=1`), pure predicate `v2_c4_coalesce_defer(...)` holds a lone bulk arrival (`n_bulk_ready == 1`) up to `HG_V021_C4_COALESCE_MS` (default `500 ms`) when `n_decoding >= 2` so a sibling turn can coalesce into one shared `run_coalesce_wave`, and extends finishing-peer defer up to `HG_V021_C4_DEFER_TOKS` (default `96`) bounded by `HG_COALESCE_DEFER_MS` (`1500 ms`). Never defers `C=1`, never splits a wave, strictly wall-bounded. |
| **`F5`** | Single-layer `BasinKV` H2D staging into idle `ST_QSA` transient VRAM slack during `bulk_prefill` (**default OFF**: `HG_V021_PF_STAGE_BASIN`) | `engine/include/hydragen/hg_env.hpp:160-163`<br>`engine/include/hydragen/basin_kv.hpp:170-171`<br>`engine/src/hydragen/basin_kv.cpp:305-308`<br>`engine/include/hydragen/composition.hpp:892, 1483-1487`<br>`engine/src/hydragen/composition.cpp:2292, 2345`<br>`engine/src/hydragen/bulk_prefill.cpp:34, 432-537, 560, 991-992, 1624-1640, 2750-2785`<br>`engine/src/hydragen/hydragen_v2_core_test.cpp:22, 74-77, 3190-3355` | Default-OFF (`0`-diff vs `v0.2.0` when unset/`=0`). Reuses already-allocated idle VRAM during `ST_QSA` (`arena + off[kPfQsa]` to `pf_borrow_base_ + pf_borrow_bytes_` under `PF_BORROW=1`, ~763 MiB at 7,168 rows / ~327 MiB at 3,072 rows; `p.dm` when `PF_BORROW=0`) — **0 MiB extra VRAM**. Coalesces contiguous `BasinKvHostArena` slot runs into pinned H2D `cudaMemcpyAsync` on compute stream `s`, builds a compacted remapped granule `page_table` in the same slack, and keeps `qsa_prompt_attn_batch`'s `HOST=true` kernel reading from VRAM (`912 GB/s`) instead of random PCIe gathers. **Bit-exact (`0.000e+00`)** with OFF; graceful fallback to shipped PCIe reads when `total_need > slack_bytes`. |

---

## 2. Phase 1 Offline Verification Gates (Windows `W1-Rel` + Python Suites)

### 2.1 Windows `W1-Rel` C++/CUDA Build & Unit Gate (`C:\DevOps\HydraGen\build-v021-win-rel`)
- **Toolchain:** VS2022 MSVC 14.44, CUDA 13.5, Ninja, `Release`, `CMAKE_CUDA_ARCHITECTURES=86`, `HYDRAGEN_V2_KERNELS=ON`, `GGML_AVX2=ON`.
- **Targets:** `hydragen_serve.exe` + `hydragen_v2_core_test.exe` -> **`BUILD_RC = 0`**.
- **Compiler warnings on touched files:**
  - `hydragen_serve.cpp`: **0**
  - `bulk_prefill.cpp`: **0**
  - `composition.cpp`: **0**
  - `basin_kv.cpp`: **0**
  - `hg_env.hpp`, `basin_kv.hpp`, `composition.hpp`: **0**
  - `hydragen_v2_core_test.cpp`: **0 new warnings** (13 pre-existing C4476/C4189 lines at `:1230–1251` and `:3063–3088`).
- **`dumpbin /dependents` (both executables):** **PASS** — **0** `nvcuda` imports, **0** `strata_engine` imports.
- **Artifact MD5s:**
  - `hydragen_serve.exe`: `8034E2AC75B5CE35AD9496D0865BB8FB`
  - `hydragen_v2_core_test.exe`: `E327966E3E6E611A5727E3317E53BF0F`
- **`hydragen_v2_core_test.exe --unit`** (local RTX 3090, `7395 / 24576 MiB` free, `:8080` untouched, all `HG_*`/`HYDRAGEN_V2_*`/`STRATA_*` unset):
  - **`UNIT_RC = 0`** — `== unit: PASS (0 failures) ==`
  - `[v021 f4_f5]` verbatim:
    `ok  v0.2.1 F4a/F4b/F5 unit checks passed (F5 staged vs PCIe bit-exact 0.000e+00)`
  - Verified F4a scaling table, F4b default-OFF + decision table, F5 default-OFF + real CUDA `qsa_prompt_attn_batch` **0.000e+00** (`0` bit diffs across 4 queries × 24 heads × 256 dims with mixed VRAM + non-contiguous spilled BasinKV pages) + graceful insufficient-slack fallback + `0` leaks across `BasinKvHostArena` / `PagedKvPool` / `VramPool`.

### 2.2 Windows Python Unit Suites
- **`bench/agentic`** (`python -m unittest discover -s tests -v`): **`175/175 PASS`**, `0` failures, `0` errors, `0` skipped (`RC = 0`, 62.8 s) — covers F2 `ProbeContextFallback` and F3 `prefill_decode_split` active/fleet/wall/pause separation.
- **`engine/serve` (`serve.test_v021_fixes`)**: **`3/3 PASS`**, `RC = 0` — covers F1 `BGEN` warm-admission `cached_tokens` & `/metrics` `totals["reused"]`, F2 `/v1/models` `context_length` + `meta.n_ctx` + aliases, F3 `BDONE` 5/6/7-field compat + `carry_leg`/`add_carry`/`request_stats` + `/metrics` totals.
- **`engine/serve` targeted** (`test_hg_env`, `test_monitor`, `test_prometheus`, `test_request_accounting`, `test_parallel`, `test_server`): **458/461 PASS, 3 skipped, 0 failed, 0 errors**.
- **`engine/serve` full discovery** (`python -m unittest discover -s serve`): **1,553 total** (`1,504` pass, `39` skip, exact 10 pre-existing Windows-env failures/errors reproduced identically on `main @ 7f463637` in `m9a-corr/engine`: `NEW=[] GONE=[]` parity).

---

## 3. Phase 2 Plan (`the Linux RTX 3080 Ti 12 GB test host`, Gated on Architect Review + `bot:Tester` Lock Release)

1. Build `the Linux RTX 3080 Ti 12 GB test host` `T=16` (`WINDOW_MAX_T=16` asserted), bank frozen binary MD5, run `G1` (`RC=0`, exact `{cuda_spill_guard, ple_parity}` set + 2x `--unit` rep-diff 0) and default-OFF `G2` (`8/8` exact vs `8c14097c`/`5994c3dc`).
2. **A/B `F5` (`HG_V021_PF_STAGE_BASIN=0` vs `=1`):** measure `32K/64K/128K` `C=1` pure prefill `tok/s`, `64K` `C=1` warm `3K`-turn TTFT (`1.83 s` vs `3.64 s` target), `HG_RES_ASYNC=0` parity, and `0` leaks/VRAM delta.
3. **A/B `F4b` (`HG_V021_C4_COALESCE=0` vs `=1`):** measure `growth-4k/8k/64k` `C=4` `tpot_p50` + pure active/fleet decode rates vs `C=8`.
4. **Verify `F1`–`F4a` live:** `fixed-128k-C1` (`context_length` probe `131072`, `0` HTTP 400s, warm-turn cache hit), `growth-4k-C4` (`cached_tokens > 0`, accurate `prefill_tok_s`, separated `decode_tok_s` / `decode_fleet_tok_s` / `bulk_pause_ms`), and `C=16` prefix-cache entries `= 16`.
5. Decide default-ON flip for `F4b` / `F5` strictly on measured the Linux RTX 3080 Ti 12 GB test host wins (prune any non-winner per M9-A/M9-C/M9-D honest-negative law), bump `HYDRAGEN_VERSION → "0.2.1"`, re-gate, merge `--no-ff` to `main`, and tag `v0.2.1`.

---

## 4. Phase 1b Review Fixups Addendum (Architect `msg_f3de053478ae`)

All three Architect line-by-line review fixups were applied offline on `feat/v021-post-bench-fixes` with zero `the Linux RTX 3080 Ti 12 GB test host` touches:

1. **`F5` Pinned Host Page-Table Staging (`composition.hpp:1483-1492`, `bulk_prefill.cpp:422-530, 991-996, 1635-1653, 2750-2790`, `hydragen_v2_core_test.cpp`):**
   - Removed the stack-local pageable `std::vector<int32_t> gt`.
   - Added persistent pinned host buffer `pf_stage_pt_host_` (`cudaHostAlloc` in `bulk_alloc` ONLY when `pf_stage_basin_` is ON, `0 B` when OFF; freed in `bulk_free_buffers`), sized `[n_qsa_ * 4 * max_granules]` (`~6 MiB` at `128K` context) so every `(qsa_i, seg_idx)` slice has its own disjoint pinned memory for genuinely non-blocking `cudaMemcpyAsync` across all 12 QSA layers and multi-segment waves without aliasing or pageable sync stalls (and `bulk_prefill_range` ends with `cudaStreamSynchronize(s)` at `:3581`).
   - `v2_stage_basin_layer_qsa(...)` now accepts `(pinned_pt_host, pinned_pt_cap)` and gracefully falls back to un-staged `HOST=true` if `pinned_pt_host == nullptr`, `seg_idx >= pf_stage_pt_max_segs_`, or `slack_bytes < total_need`.
   - `[v021 f4_f5]` updated to allocate a `cudaHostAlloc` pinned table buffer and grade both null-pinned fallback, insufficient-slack fallback, and bit-exact `0.000e+00` pinned async staging.
2. **`F4b` Protocol Fix (`hg_env.py:77-85`, `server.py:2468-2555, 2770-2774`, `test_v021_fixes.py:168-226`; C++ `co_deferred` restored to `v0.2.0`):**
   - Removed the C++ `n_bulk_ready == 1` self-hold from `hydragen_serve.cpp` / `bulk_prefill.cpp` / `hg_env.hpp` so `hydragen_serve` never stalls behind `server.py`'s `self.ctl` control lock.
   - Wired default-OFF `HG_V021_C4_COALESCE` in `engine/serve/hg_env.py` + `server.py:_coalesce`: pair coalescing (`min_reqs = 2`), bounded busy wait (`HG_V021_C4_WAIT_MS`, default `25` ms when `any(self.slot_busy)`), `COALESCE_TOKENS` (`16384`) priced against estimated uncached delta tokens (`_est_delta_tokens(prompt)` = `max(64, len(prompt) - longest_lcp_against_slot_held)`), and `prompt=` passed to `_take_control` after slot wait at `:2771`.
   - Added `test_f4b_c4_coalesce_delta_pricing_and_pair_bco` in `serve/test_v021_fixes.py` verifying two `32K`-history / `3K`-delta turns coalesce into `BCO + BGEN` when `HG_V021_C4_COALESCE=1`, do not when unset/`=0`, and still respect `COALESCE_TOKENS` on genuinely cold `12K+12K` prompts.
3. **`F3` Completeness in `run_spec_window_multi` (`hydragen_serve.cpp:4010-4060`):**
   - Mirrored `run_window`'s `1/C` `fleet_decode_ms` credit across `act[pl.order[0..C-1]]` inside `run_spec_window_multi`.

### Phase 1b Offline Windows Gate Results
- **`W1-Rel` (`C:\DevOps\HydraGen\build-v021-win-rel`):** `BUILD_RC = 0`, **0 warnings** in `bulk_prefill.cpp`, `hydragen_serve.cpp`, `composition.cpp`, `composition.hpp`; **0 new warnings** in `hydragen_v2_core_test.cpp`; `dumpbin /dependents` **0 `nvcuda` / 0 `strata_engine`**.
- **Fresh MD5s:** `hydragen_serve.exe` = `30814CD4C57FEA73900CCF90193A00F8`; `hydragen_v2_core_test.exe` = `B96C0357324C59C740CE0FF6D4A0285D`.
- **`hydragen_v2_core_test.exe --unit`:** **`UNIT_RC = 0`**, `== unit: PASS (0 failures) ==`, `[v021 f4_f5]` verbatim: `ok  v0.2.1 F4a/F5 unit checks passed (F5 pinned async staged vs PCIe bit-exact 0.000e+00)` (`7395 / 24576 MiB` free, `:8080` untouched).
- **Python suites:** `bench/agentic` **`175/175 PASS` (`RC = 0`)**; `engine/serve` targeted (`test_v021_fixes`, `test_hg_env`, `test_monitor`, `test_prometheus`, `test_request_accounting`, `test_parallel`, `test_server`) **`465` run, `462` passed, `0` failed, `0` errors, `3` skipped (`RC = 0`)**, `test_v021_fixes` **`4/4 PASS`**.

---

## 5. Phase 2 Live Verification & A/B Results (`the Linux RTX 3080 Ti 12 GB test host`, Frozen Binary `5f743fed`)

**Provenance (asserted before & after every stage):**
- **Tree:** `/var/tmp/hydragen-v021` @ `7757d24b31b518f31c9221749cb7743de43aaf2f` (clean, 0 source edits)
- **Build:** `build-v021-tests` (`-DSTRATA_WINDOW_MAX_T=16`, CUDA 13.1, Ninja, `Release`, `sm_86-real`)
- **`hydragen_serve`:** md5 `5f743fed8aac89fd120e0cd1fa1edbde`, sha256 `b5edb7b3d1d25d03d698a9b0bf4e0d85d73eaf47c732093ccb573366762a3c46`
- **`hydragen_v2_core_test`:** md5 `c374e1efdb9cc61ac3b8d9944dcf8633`, sha256 `4cb8ccef12095bbe1ef0705b8997724e4bc216f1645f197b0dd1c31bfa6124e0`
- **Rig:** `boot_id = ea653ca2-4f60-4d21-9244-87ba70c4d001`, clamp `260.00 W` read-only, `HYDRAGEN_V2_RES_VERIFY` & `HG_RES_VERIFY` verified unset in `/proc/<pid>/environ` on every boot, `/var/tmp/v021-phase2/`.

### 5.1 Gate 1 & Gate 2 (`F4b=0, F5=0`)
- **Gate 1:** **PASS (`RC=0`)** — `280` registered (`passA=28` 45s, `passB=236` 90s), exact failing set `{cuda_spill_guard, ple_parity}`; `hydragen_v2_core_test --unit` `r1=r2=0` (`rep-diff 0`), `[v021 f4_f5]` `F5 pinned async staged vs PCIe bit-exact 0.000e+00`.
- **Gate 2:** **PASS (`8/8` exact)** — `bx_pin/bl_pin = 8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d` (4/4), `bx_up/bl_up = 5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae` (4/4), `r1==r2 × 4`, `leaks=0`.

### 5.2 Leg A — `F1`, `F2`, `F3`, `F4a` Live Verification (`F4b=0, F5=0`)
- **`F4a`:** Boot banner confirms `prefix cache: on (16 conversations, 3 boundaries each, 65536 pinned KV tokens...)` under `--batch auto` (**PASS**).
- **`F2`:** `GET /v1/models` returns top-level `"context_length": 131072` alongside `"meta": {"n_ctx": 131072}`; `run_suite.py` probes `ctx=131072` (was `None` in `v0.2.0`). Targeted `fixed-128k-C1-closed`: `context_guard_stops=1`, **`errors=0`** (vs `42.9%` in `v0.2.0` and `88.5%` in fresh Strata), `refusals_503=0`, `needle=1/1`, `input_tokens=131036` (**PASS**).
- **`F1` + `F3`:** `growth-16k-C4-closed` (20 steady + 4 warmup): **`cache_hit_rate = 73.14%`** (`143,744 / 196,543`, vs `0.0%` in `v0.2.0`), physical `prefill_tok_s = 1,396.42` (vs phantom `~5.5k`), pure active `decode_tok_s = 18.40`, `throughput_tok_s = 22.80`, `needle = 6/6`, `errors = 0`, `refusals_503 = 0`, exit census `leaks = 0` across all 3 pools (**PASS**).

### 5.3 Leg B — `F5` Live A/B (`HG_V021_PF_STAGE_BASIN=0` vs `=1`) — **STRONG PASS**
- **Parity (`HG_RES_ASYNC=0`, `--residency-swaps 0 --residency-break-swaps -1`, `temp=0.0`, `max_tokens=96`):**
  - `64K` (`65,280` tok): `e4a9fb1cb35d3f38...` **EXACT 0-bit diff** (`56.42 s → 44.55 s`, `-21.0%`)
  - `126K` (`126,000` tok, `2,030.3 MiB` spilled): `f968e75dd5a2d9f7...` **EXACT 0-bit diff** (`125.44 s → 86.09 s`, `-31.4%`)
  - Peak GPU VRAM: `11,907 MiB` vs `11,907 MiB` (**`+0 MiB` delta**); `leaks = 0`.
- **Perf (shipped `HG_RES_ASYNC=1`, fresh boot per arm):**
  - `64K` cold pure prefill (2-rep avg): `1,631.75 → 2,131.75 tok/s` (**`+30.6%`**, bar `>= +15%` ✅; beats fresh Strata `1,765 tok/s` by `+20.8%`).
  - `64K` warm `~2.8K`-delta TTFT (2-rep avg): `3.371 s → 2.036 s` (**`-39.6%`**, bar `>= -25%` ✅).
  - `126K` cold pure prefill: `1,341.6 → 2,014.8 tok/s` (`82.15 s → 54.70 s`, **`+50.2%`**, bar `>= +15%` ✅; beats fresh Strata `1,859 tok/s` by `+8.4%`).
  - `18K–128K` needle check (`f5=1`): **`12/12 FOUND`** (`128K` 10/50/90% wall `69s/40s/39s` vs `109s/100s/100s` in `v0.2.0`), `0` leaks.

### 5.4 Leg C — `F4b` Live A/B (`HG_V021_C4_COALESCE=0` vs `=1`, `F5=0`) — **MIXED / DOES NOT CLEAR BAR**
- BCO engagement confirmed: `[strata] coalesce:` `4 → 8` (`2×`), `bco_adopted_full` `2 → 8` (`4×`), `coprefill_dedup_tokens` `3,968 → 15,872` (`4×`), `0` leaks.
- `growth-4k-C4` (2-rep avg): `tpot_p50` `122.85 → 102.16 ms` (`-16.8%`), `tok/s` `22.27 → 24.54` (`+10.2%`), `ttft_p50` `1.980 → 2.024 s` (`+2.2%`) — clears on `4k`.
- `growth-16k-C4`: `ttft_p50` regressed **`+29.0%`** r0 (`3.011 → 3.883 s`) and **`+22.5%`** r1 (`0.759 → 0.930 s`), violating the `<= +10%` TTFT p50 bar, with `cache_hit_rate` dropping `-4.9 pp` / `-7.4 pp` and `tpot_p95` rising `+4.4%` / `+59.2%`.
- **Proposed disposition:** Flip **`F5` (`HG_V021_PF_STAGE_BASIN`) DEFAULT ON**, keep **`F1` + `F2` + `F3` + `F4a`**, archive **`F4b` (`HG_V021_C4_COALESCE`)** to `exp/v021-f4b-c4-coalesce` and revert `F4b` from `feat/v021-post-bench-fixes` (zero dead lever code on `main`), bump `HYDRAGEN_VERSION → "0.2.1"`, re-gate (`W1-Rel` + `the Linux RTX 3080 Ti 12 GB test host` `G1`/default-ON `G2` + `126K` quick parity/perf confirm), merge `--no-ff` to `main`, and tag `v0.2.1`.

---

## 6. Phase 3 `v0.2.1` RC Cut (Architect `msg_e66150af75d1`)

- **Archived `F4b` (`HG_V021_C4_COALESCE`):** Pushed `1922c283` to `origin/exp/v021-f4b-c4-coalesce` + bundle `C:/DevOps/HydraGen-archive/578-f4b/v021-f4b-578.bundle` (`32,006 B`), and reverted all `F4b` symbols from `feat/v021-post-bench-fixes` (`0` `v021_c4_` / `HG_V021_C4_` matches in `engine/` and `bench/`).
- **Flipped `F5` (`HG_V021_PF_STAGE_BASIN`) DEFAULT ON:** `hg_env.hpp` default `false → true` (preserving `=0` kill-switch), graded in both `[m6 hg_env]` and `[v021 f4_f5]`.
- **Forwarded `F3` split fields to `*.summary.json`:** `apply_split_to_summary()` in `bench/agentic/agentic_bench/metrics.py` & `orchestrator.py` (with unit coverage in `bench/agentic/tests/test_metrics.py`).
- **Version bump:** `HYDRAGEN_VERSION` `"0.2.0" → "0.2.1"` in `engine/CMakeLists.txt`, `hydragen_serve.cpp`, and `hydragen_v2_core_test.cpp` (`STRATA_VERSION` untouched).
- **Docs updated:** `README.md`, `docs/BENCHMARKS.md`, `docs/TUNING.md`, `docs/ARCHITECTURE.md`, `doc/designs/v021-post-bench-fixes.md`, `docs/reports/report-v021-fixes.md`.

### 6.1 Dual-Platform `v0.2.1` RC Gate Scorecard (Pinned Code Tip `04707110a7ac9a29d57a6b1f3a8a4a34937a81d3`)

- **Windows `W1-Rel` (`C:\DevOps\HydraGen\build-v021-win-rel`, VS2022 MSVC 14.44, CUDA 13.5, `sm_86`):**
  - `BUILD_RC = 0`; **0 warnings** across all 7 touched production files; **0 new warnings** in `hydragen_v2_core_test.cpp`; `dumpbin /dependents` **0 `nvcuda` / 0 `strata_engine`**.
  - `hydragen_serve.exe` MD5: `299D39BE2E6F5F886EDF98535EEC259C`; `hydragen_v2_core_test.exe` MD5: `0C22AA3FA3CB16369C016DD6EB631769`.
  - `hydragen_v2_core_test.exe --unit`: **`UNIT_RC = 0`** (`0` failures, `[m6 hg_env]` `0.2.1` + `F5` default ON, `[v021 f4_f5]` `0.000e+00`, `:8080` untouched).
  - Python: `bench/agentic` **`175/175 OK` (`RC = 0`)**; `engine/serve` `test_v021_fixes` **`3/3 OK` (`RC = 0`)**, full discovery `1,553` tests exact parity vs `main @ 7f463637` (`NEW=[] GONE=[]`).
- **Linux `the Linux RTX 3080 Ti 12 GB test host` Canonical `T=16` (`/var/tmp/hydragen-v021/build-v021-tests`, `-DSTRATA_WINDOW_MAX_T=16`, CUDA 13.1, Ninja, `sm_86-real`):**
  - `hydragen_serve`: MD5 `a6e209b0ec8c5be367ea87b324a56aff`, SHA256 `a2f87274f3b3470d43b7845b9182763fc627cf2c1d3a9c7a425a7d0e226ba725` (`md5_before == md5_after`).
  - `hydragen_v2_core_test`: MD5 `90e84ae8e70b7a4288a589b949b2dadf`, SHA256 `0a4c253a24613069afb8052a2774ac785b0554f286476a562861bfce2be6313d`.
  - **Gate 1:** **PASS (`RC = 0`)** — `280` registered (`passA=28`, `passB=236`, 120s), exact failing set `{cuda_spill_guard, ple_parity}`; `--unit` `r1=r2=0` (`rep-diff 0`).
  - **Default-ON Gate 2 (`HG_V021_PF_STAGE_BASIN` unset):** **PASS `8/8`** exact vs `8c14097c`/`5994c3dc`, `r1==r2 × 4`, `INFO engine=0.2.1` banner verified, `0` leaks.
  - **Default-ON `126K` confirm (`0` env overrides, `/proc/*/environ` clean):** `engine=0.2.1`, `entries 16`, `/v1/models` `context_length=131072`, `116,017` cold prompt tokens in `58.283 s` = **`1,990.6 tok/s`** pure prefill (`F5` active by default), **`0` leaks** across `census` / `state_io` / `basinkv`.
  - **Rig clean:** `boot_id = ea653ca2-4f60-4d21-9244-87ba70c4d001`, clamp `260.00 W` read-only, GPU `9 MiB / 0%`, port `8181` & `/var/tmp/bench.lock` free.
