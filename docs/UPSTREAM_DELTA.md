# Upstream Delta — HydraGen `v0.1.0` vs. Strata

HydraGen started as a concurrency-focused fork of **[Strata](https://github.com/Niko1221/Strata)** (MIT, Niko1221). In `v0.1.0`, the serving engine was rewritten as a **clean-sheet C++/CUDA core** (`engine/include/hydragen/` + `engine/src/hydragen/`) that builds alongside Strata's low-level libraries without linking Strata's legacy generation/verification engine.

---

## 1. Link-Time Boundary (`engine/cmake/hydragen_v2.cmake`)

| Layer | Used by `hydragen_serve`? | Notes |
|---|---|---|
| `hydragen_v2_core` (`engine/src/hydragen/*`) | **Yes (100% HydraGen)** | Clean-sheet serving loop, VRAM pool, paged KV, BasinKV, StateIOService, bulk prefill, 2-lane graphed ping-pong decode, async residency, DFlash2 drafter, hybrid CPU pool sizing, `hg_env`. |
| `strata_kernels` + `strata_kernels_cpu` | **Yes (linked)** | Low-level quantized CUDA/CPU GEMM, IQ/Q6K/MMQ, attention, GDN, PLE, and CPU expert pool primitives. |
| `strata_artifact` | **Yes (linked)** | GGUF reader, native pack loader, tokenizer utilities. |
| Keep-list `strata_core` primitives | **Yes (compiled selectively)** | VMM range primitive (`vmm.cpp`), `expert_cache`, `expert_source`, `native_dense`, `native_head`, `conversation_memory`. |
| `strata_engine` (`verify.cpp`, `layer.cpp`, `session.cpp`, `mtp.cpp`, `dflash2.cpp`) | **No (deliberately excluded)** | Zero link dependency — verified by CMake link lines and `dumpbin`/`ldd` audits. |
| `engine/serve/` (Python HTTP front end) | **Yes (extended)** | Shared OpenAI-compatible HTTP layer extended with HydraGen `v0.1.0` posture parsing, `V2CensusLog`, `/metrics` `hydragen` block, Prometheus `hydragen:` series, Monitor UI cards, `hg_env.py`, and `hydragen-v2` drafting passthrough. |

---

## 2. Major HydraGen `v0.1.0` Subsystems (Net-New vs. Upstream Strata)

- **Elastic VRAM & Paged KV (`vram_pool`, `paged_kv`, `basin_kv`):** Unified VMM pool, 131k paged KV tables, and active-stream host KV spill (`HG_BASINKV=1`).
- **Coalesced Bulk Prefill (`bulk_prefill`, `pf_ffn`, `pf_ple_batch`):** Multi-slot wave coalescing (`HG_COALESCE_PREFILL=4`), chunk-wide PLE batching, and demand-aware VRAM expert-tier borrow (`HG_PF_TIER_KEEP_MIB`).
- **2-Lane CUDA-Graphed Ping-Pong Decode (`composition`, `step_executor`, `v2_kernels`):** Direct kernel composition with runtime CUDA driver patching (`libcuda.so.1` on Linux, `nvcuda.dll` on Windows) and overlapping dual-lane decode (`HG_PINGPONG=1`).
- **Automatic Concurrency Batching (`--batch auto`):** Systematic slot management driven only by `--max-context`, with a calibrated VRAM admission floor, 512 MiB bulk headroom guard, and explicit HTTP `429`/`503` backpressure telemetry.
- **StateIOService (`state_io_service`):** Host-tier (2,048 MiB default) and optional disk-backed (`--park`) conversation state parking and prefix-cache restore.
- **Hybrid Host Expert Tier (`model_core`):** Opt-in bounded pinned-hot + mmap-cold host expert mode (`HG_HOST_EXPERT_MODE=hybrid`, `HG_HOST_EXPERT_PIN_MIB`) for lower anonymous RAM footprint.
- **Hybrid CPU Pool Placement & Sizing (`composition`, `hydragen_serve`):** Automatic P-core affinity (`--pool-affinity auto`) and pure P-core worker sizing (`--threads` / `HG_POOL_THREADS`) on hybrid CPUs while preserving uniform-CPU defaults.

---

## 3. Historical Provenance

- The earlier `v0.0.2` Strata-fork campaign (`M-C1`–`M-C10c` CoW parks and disk-tier lineage) is preserved in [archive/](archive/) and recorded chronologically in [CHANGES.md](CHANGES.md).
- Upstream Strata commit history and licensing remain intact under `engine/` and [NOTICE](../NOTICE).

---

## 4. Setup & Packaging Surface — Supported vs. Inherited

**The only supported HydraGen install/update path** is the repository root:

| Surface | Role |
|---|---|
| `install.sh` / `install.ps1` | First-time install: `.venv`, canonical `T=16` `build-release/hydragen_serve`, model preset resolution, `hydragen.json`, optional systemd user unit |
| `update.sh` / `update.ps1` | In-place update to the newest `v*` tag (or `--main` / `--tag`), build-before-restart, `/health` gate |
| `configs/*.json` | Ready-to-customize runtime templates: `hydragen-12gb-iq3xxs.json`, `hydragen-24gb-iq3s.json`, `hydragen-12gb-qwen4-iq3xxs.json`, `hydragen-24gb-qwen4.json` (the Qwen4 pair loads published 2-shard GGUFs directly with `--gguf`) |
| `engine/tools/iq_pack.py` | Builds the native pack (`index.txt`, `dense.bin`, `tokenizer/`) from published GGUF shards |

**Inherited from upstream Strata and not part of that path:** `engine/setup.sh`,
`engine/SETUP.bat`, `engine/START-HERE.bat`, `engine/UPDATE.bat`, `engine/update.sh`,
`engine/setup.py`, `engine/Dockerfile`, `engine/docker/`, `engine/packaging/`, `engine/metal/`,
`engine/sycl/`, `engine/tools/test_setup_*.py`. Nothing in the HydraGen installers, shipped
configs, or `hydragen_serve` invokes them — `engine/serve/test_v033_installer_models.py` asserts
that for the files this lane owns, and model fetching goes through `hf download` +
`engine/tools/iq_pack.py` instead.

They stay in the tree on owner hold (2026-12-24), and each one is load-bearing for something:

| Kept | Load-bearing because |
|---|---|
| `engine/setup.sh`, `SETUP.bat`, `START-HERE.bat`, `UPDATE.bat`, `update.sh` | The vendored Strata product surface names them as the user-runnable setup path: `strata_cli/cli.py:195,2081`, `strata_cli/launch/cmd.py:811`, `tools/strata_mcp.py` (6 sites), `tools/strata_bench.py`, `serve/server.py`, `bench.sh`, `bin/strata.cmd`, `bin/strata.ps1`, `BENCH.bat`, `AGENTS.md`, `.github/ISSUE_TEMPLATE/bug_report.yml`, `sycl/src/program/generate.cpp`, and six vendored tests (`tests/terminal/test_packaging_pins.py`, `test_no_acquisition.py`, `test_hipblaslt_tuning.py`, `tools/test_cyrillic_paths.py`, `tools/test_setup_*.py`). They also bootstrap Python (`exec .venv/bin/python setup.py "$@"`). Removing them means removing that whole surface, which is a product decision, not a patch release. |
| `engine/setup.py` | Not only an installer — it is the model catalog/pin module imported at runtime by `tools/strata_mcp.py:558` (`MODELS`, `FAMILIES`, `CONTEXTS`), `tools/calibrate.py:121`, `tools/hf_pin_fetch.py:40` and ~10 tool tests. Deleting it degrades the shipped MCP model table. |
| `engine/packaging/` | Hash-locked wheel locks and python-build-standalone interpreter pins, asserted by `tests/terminal/test_packaging_pins.py` (including the Pillow ≥13 CVE pin). |
| `engine/docker/`, `engine/Dockerfile` | Pinned by `tests/terminal/test_docker_files.py` and `.github/workflows/docker-images.yml`. |
| `engine/sycl/` | Wired into the build: `CMakeLists.txt:26-32` (`STRATA_ENABLE_SYCL` → `add_subdirectory(sycl)`). Removing it is a CMake change, which this lane is not allowed to make. |
| `engine/metal/` | The macOS path `setup.py` hands over to (`metal/setup_mac.py`). |
| `engine/tools/test_setup_*.py` | They exercise `setup.py`'s CLI, which still exists; dropping them would only remove coverage. |
