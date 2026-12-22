# HydraGen `v0.2.2` Phase 1 Report — Monitor UI & `/metrics` Scraper Fixes (`U1`–`U3`)

**Branch:** `feat/v022-monitor-ui-fixes` (cut from `origin/main` / tag `v0.2.1` @ `f1be6b8806bef03fc1be790f006dcaf6df94f685`)  
**Scope:** 100% offline Windows Phase 1 implementation & dual-suite verification (ZERO `ms01` touches; live `ms01:8080` production untouched).

---

## 1. Fixes Implemented (`U1`–`U3` + Version Cut)

### `U1` — `Park disk tier` Card & `ParkDiskLog` / `/metrics["park_disk"]`
- **`engine/serve/server.py` (`ParkDiskLog`, `park_disk_config`, `Service.metrics`):**
  - Added `V2ARM` regex matching `(?:hydragen |v2 )serve state_io arm: on=(?P<on>\d+) host_mib=(?P<host_mib>\d+) disk=(?P<disk>\d+) park_min_tokens=(?P<min_tok>\d+)`, and fixed `V2STATE` to require `on == "1" and disk == "1"` (previously checked `on == "1"` only), marking `v2 = True` and `hydragen = True`.
  - Added `park_disk_config(engine)` extracting `--park <dir>` (with `HG_PARK_DISK` env fallback) and `--park-budget <bytes>` (`budget_mib = bytes // (1 << 20)` when `> 0`, else `None`) from `engine.spawn`.
  - Added TTL-cached (`SCAN_TTL_S = 3.0`) on-disk scan of `<dir>/ckpt` (`.bin` manifest count -> `entries` + manifest bytes) and `<dir>/pages` (`.bin` blob count -> `chunks` + `chunk_bytes`), computing `bytes = max(log_bytes, ckpt_bytes + chunk_bytes)` while preserving monotonic `spills`/`restores` from `V2STATE`.
- **`engine/serve/web/app.js` (`renderParkDisk`):**
  - When `d.hydragen` is true, renders HydraGen-native copy referencing `--park` and `docs/TUNING.md` (both enabled and disabled) and omits `0.0 GB saved` legacy dedup text when `saved_mib == 0`.
  - When `d.hydragen` is false (legacy Strata), preserves exact existing `"STRATA_PARK_DISK"` / `docs/DETAILS.md` copy.

### `U2` — `Conversation cache (RAM)` Card & `ConvCacheLog` / `conversation_cache_view`
- **`engine/serve/server.py` (`ConvCacheLog`, `conversation_cache_view`, `Service.metrics`):**
  - Added `V2PREFIX_BOOT` matching `prefix cache: (on|off)` with optional `(N conversations, M boundaries each, K pinned KV tokens)` and `V2STATE_ARM` matching `(?:hydragen |v2 )serve state_io(?: arm)?: on=... host_mib=...`.
  - Updated `conversation_cache_view(info, hist, totals, parked, census=None)` so HydraGen's `prefix cache: on` immediately sets `enabled = True`, `slots = entries` (`16`), `budget_mib = host_mib` (`2048` when `state_io` is ON, or derived KV MiB from `pinned_kv_tokens` when `state_io` is OFF), `hydragen = True`, and `pinned_kv_tokens`, while keeping legacy Strata's `conversation_cache_mib` path untouched.
- **`engine/serve/web/app.js` (`renderConvCache`):**
  - Renders HydraGen-native active/off copy (`--no-prefix-cache`, `HG_STATE_IO`, `docs/TUNING.md`), displays `Pinned KV budget`, handles null `budget_mib` safely, and formats `"prefix census"` cleanly in `Last switch`. Preserves exact legacy Strata `--conversation-cache-mib` / `docs/DETAILS.md` copy when `!c.hydragen`.

### `U3` — HydraGen Card Header Layout & Boot-Time Census Defaults
- **`engine/serve/web/index.html`:**
  - Replaced undefined `class="st-card__head"` with `class="req-head"` and added `cc-card` on all five HydraGen telemetry cards (`hg-basinkv-card`, `hg-pingpong-card`, `hg-coalesce-card`, `hg-host_experts-card`, `hg-admit-card`) to match `cc-card` / `pd-card` flex spacing pixel-for-pixel.
- **`engine/serve/server.py` (`V2CensusLog`):**
  - Added `PINGPONG_BOOT` matching `351 M5-A2 ping-pong ON - min_t N, ... hookb_vram_mib M` to seed `census["pingpong"]` at boot (`windows: 0`, `capture_serial: 0`), cleanly superseded when full `pingpong:` census arrives.
- **`engine/serve/web/app.js` (`renderHydraGen`):**
  - Defaulted missing numeric counters on armed cards (`streams_spilled`, `pages_spilled`, `peak_vram_kv_mib`, `peak_host_kv_mib`, `windows`, `capture_serial`, `bco_cmds`, `refused_sla`, etc.) with `?? 0` so fresh-boot cards display `0` instead of `–`.

### Version Bump (`0.2.1 -> 0.2.2`) & Docs
- Updated `HYDRAGEN_VERSION` `"0.2.1" -> "0.2.2"` in `engine/CMakeLists.txt`, `engine/src/hydragen/hydragen_serve.cpp`, and `engine/src/hydragen/hydragen_v2_core_test.cpp` (`STRATA_VERSION` untouched at `0.1.60`).
- Updated top-level version references in `README.md` and `docs/TUNING.md`.
- Added unit test suite `engine/serve/test_hydragen_monitor_v022.py` (10 tests covering boot-only `park_disk` + TTL directory scan + `conversation_cache` + `pingpong` boot seed, `disk=0` / `V2STATE disk=0` / `prefix cache: off` / `state_io=0` branches, `HG_PARK_DISK` fallback, HTML `req-head` markup check, and live Node.js `--check` + DOM render execution of `renderConvCache`, `renderParkDisk`, and `renderHydraGen`).

---

## 2. Offline Windows Phase 1 Verification

### Windows `W1-Rel` Build & `--unit` (`C:\DevOps\HydraGen\build-v022-win-rel`)
- **Toolchain:** MSVC `14.44.35207` (`cl.exe`), CUDA `v13.5` (`nvcc.exe`), Ninja Release (`-DGGML_AVX=ON -DGGML_AVX2=ON -DSTRATA_WERROR=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_ENABLE_CUDA=ON -DHYDRAGEN_V2_KERNELS=ON -DCMAKE_CUDA_ARCHITECTURES=86`).
- **Build:** `CONFIGURE_RC=0`, `BUILD_RC=0` (150/150 steps, targets `hydragen_serve` and `hydragen_v2_core_test`).
- **Warnings in touched TUs:** `hydragen_serve.cpp`: **0**; `hydragen_v2_core_test.cpp`: **0 new** (same 13 pre-existing warnings at untouched lines 1236–3094).
- **`dumpbin /dependents`:** **0 `nvcuda.dll`**, **0 `strata_engine`** on both binaries.
- **Binaries:**
  - `hydragen_serve.exe`: MD5 `5465DEDCF001AFE1CA6883650FBA98F4` (`54,415,360` bytes)
  - `hydragen_v2_core_test.exe`: MD5 `44648930A06D475F571DE48B1049C7F0` (`54,832,128` bytes)
- **`hydragen_v2_core_test.exe --unit`:** `UNIT_RC=0`, `== unit: PASS (0 failures) ==`, `HYDRAGEN_VERSION == "0.2.2"` PASS, `[v021 f4_f5]` bit-exact `0.000e+00`, local `:8080` PID `8656` untouched.

### Python `engine/serve` Test Suite
- **Targeted monitor & fix suite (`serve.test_hydragen_monitor_v022`, `serve.test_monitor`, `serve.test_prometheus`, `serve.test_v021_fixes`):** **37/37 PASS** (`RC=0`, 9.03s; includes Node.js `--check` and DOM render tests for `web/app.js`).
- **Full `engine/serve` discovery (`python -m unittest discover -s serve -p "test_*.py"`):** **1,563 run** (`1,553` baseline + `10` new `v0.2.2` tests): `1,514` passed, `39` skipped, `4` failed, `6` errored.
  - **Baseline parity vs `main @ v0.2.1` (`m9a-corr/engine`):** All 4 failures (`test_web_load_unload` ×1, `test_yield_accounting` ×3) and all 6 errors (`test_images` missing `numpy` ×5, `test_lifeline` `procs/*.json` ×1) reproduce identically on `main @ v0.2.1` → **`NEW=[] GONE=[]`, 0 regressions**.

---

## 3. Hold Status
Phase 1 is complete and pushed to `origin/feat/v022-monitor-ui-fixes`. **HOLDING** for Architect line-by-line review before Phase 2 (`ms01` `T=16` gate, `v0.2.2` tag, and low-downtime `:8080` production rolling update).
