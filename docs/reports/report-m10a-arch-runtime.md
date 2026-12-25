# HydraGen v0.3.0 Stage M10-A — Phase 1 Implementation & Offline Gate Report

- **Branch:** `feat/m10a-arch-runtime-v030` (cut from `origin/main` / tag `v0.2.2 @ 00746f0b310acfc5651836a4fdb0f747df663961`; `feat/m10-arch-adapter-v030-364 @ 8f9269c4` preserved untouched)
- **Code Tip:** `ed53edd33d2c3b27c6459bf8e0bcdf278cc7e784` (4 clean commits over `00746f0b`)
- **Phase 1 Posture:** 100% offline on Windows (`W1-Rel` + local RTX 3090 `--unit` + Python `engine/serve` & `bench/agentic` suites). **ZERO `the Linux RTX 3080 Ti 12 GB test host` touches**; `the Linux RTX 3080 Ti 12 GB test host:8080` untouched; local Windows `:8080` untouched; zero edits to legacy `generate.cpp` / `verify.cpp` (`§306` boundary preserved).
- **Status:** **HOLDING FOR ARCHITECT LINE-BY-LINE REVIEW** before Phase 2 (`the Linux RTX 3080 Ti 12 GB test host` `T=16` `G1`/`2x --unit`/`G2 8/8` + live Direct-GGUF vs `--pack` bit-exactness & SSD-wear verification).

---

## 1. Commit Stack & Per-Commit File:Line Map

### Commit 1 — `c4b75616` (`M10-A Commit 1: rebase M10-A-Scaffold onto v0.2.2 + sync v030 roadmap`)
Rebased the held `M10-A-Scaffold` series (`02a23aa6`, `7371ae3b`, `eabab623`, `8f9269c4`) cleanly onto `v0.2.2 @ 00746f0b` (preserving `test_v021_f4_f5()` alongside `test_m10_arch_adapter()` and `test_m12_layer_schedule()`) and synced `doc/designs/v030-modular-architecture.md` from `dev/campaign-ledger`.

- `engine/include/hydragen/arch_adapter.hpp` (`:1-294`)
- `engine/include/hydragen/drafter_adapter.hpp` (`:1-102`)
- `engine/include/hydragen/layer_schedule.hpp` (`:1-179`)
- `engine/include/hydragen/qwen4_exp_adapter.hpp`, `engine/src/hydragen/qwen4_exp_adapter.cpp`
- `engine/include/hydragen/qwen35_moe_adapter.hpp`, `engine/src/hydragen/qwen35_moe_adapter.cpp`
- `engine/cmake/hydragen_v2.cmake` (`:37`)
- `engine/src/hydragen/hydragen_v2_core_test.cpp` (`test_m10_arch_adapter`, `test_m12_layer_schedule`)
- `doc/designs/v030-modular-architecture.md`, `docs/reports/report-m10-scaffold.md`

### Commit 2 — `f93648cd` (`M10-A1: Plumb IModelArchAdapter/RuntimeGeometry & batched async pinned update_pages`)
Zero-tax boundary plumbing (resolved once at `ModelCore::open()`, zero per-token or CUDA-graph overhead) plus batched async pinned page-table uploads:

| File | Key Changes |
|---|---|
| `engine/include/hydragen/paged_kv.hpp`, `engine/src/hydragen/paged_kv.cpp` | Added `KvPageGeometry::has_indexer`, `comp_active(c)`, `KvPageGeometry::from_spec(const KvPageSpec&, err)`, `StreamStateBytes::from_spec(rg, spec)`, and `StreamStatePool::open(rg, spec, pool, err)`. Guarded `PagedKvPool` (`open`, `frac_ordinal`, `map_frac`, `unmap_frac`, `unmap_group_components`, `ensure_group_backed`, `comp_addr`, `arena_base`) to skip inactive `kCompIdx` (`0` VA / `0` VRAM when `has_indexer == false`). Updated `StreamStatePool` (`open`, `acquire`, `release`, `save_checkpoint`, `load_checkpoint`) to honor `total == 0` (`0` VRAM chunks) and guard `gdn_bytes`/`ple_bytes` independently. Replaced fixed `PageId hit[16]` in `PrefixRadixIndex::lookup_prefix` with `std::vector<PageId>`. |
| `engine/src/hydragen/basin_kv.cpp` | Guarded `open`, `pack_layer_page`, `populate_layer_page`, `copy_page_from_kv`, `dev_base`, and `host_base` on `geo_.comp_active(c)` so `!has_indexer` returns `nullptr` for `kCompIdx` and copies/packs only active components. |
| `engine/src/hydragen/state_io_service.cpp` | Allowed `state_bytes == 0` (`pure-attention MoE`) in `spill_checkpoint`, `write_manifest_file`, `remember_manifest`, and `read_manifest`; guarded D2H (`process_job`) and H2D (`restore_pages`) loops on `geo_.comp_active(c)`. |
| `engine/include/hydragen/model_core.hpp`, `engine/src/hydragen/model_core.cpp` | Resolved `IModelArchAdapter` via `ArchAdapterRegistry::create_for_arch` (with `ModelFamily` fallback) and derived `RuntimeGeometry rg_` once in `ModelCore::open()`; exposed `runtime_geometry()` and `adapter()`. |
| `engine/include/hydragen/composition.hpp`, `engine/src/hydragen/composition.cpp` | Added `PinnedPageTableStaging` + `fill_page_tables_host`. Replaced 24 separate `cudaMalloc`s per stream with ONE contiguous `StreamCtx::tables_dev` (`st.page_table` and `c.slot_tab[qi]` remain fixed device sub-slices, keeping CUDA graph capture/repatching untouched). Replaced 24 legacy stream-0 synchronous `cudaMemcpy` calls in `update_pages` / `update_pages_basin` with ONE persistent pinned staging buffer + ONE `cudaMemcpyAsync(..., target_stream)` + `cudaEventRecord`. Added `set_exec_stream(cudaStream_t)` and `table_upload_event()`. Drained `table_stage_` in `free_stream` before `cudaFree(c.tables_dev)` and in `idx_row_view`. Guarded `bind_stream` indexer allocations, `gather_indexer`, and `scatter_indexer` on `comp_active(kCompIdx)`. |
| `engine/src/hydragen/bulk_prefill.cpp` | Guarded `idx_scatter_batch_f16` / `scatter_indexer` on `kv_->geometry().comp_active(kCompIdx) && sh_.idx_dim > 0`. |
| `engine/src/hydragen/hydragen_serve.cpp` | Removed `using strata::core::kCompiledGeometry;` and eliminated all 10 `kCompiledGeometry` references in favor of `E.rg` and `E.mc.adapter()` (`kv_page_spec` + `stream_state_spec`). Bound `E.hook.set_exec_stream(E.ex.stream())` after `E.ex.open(...)`. Ordered ping-pong lane B (`sB`) behind `E.hook.table_upload_event()` via `cudaStreamWaitEvent(sB, tev, 0)` (zero host sync, race-free). |
| `engine/src/hydragen/hydragen_v2_core_test.cpp` | Added `test_m10_runtime_and_update_pages()` (`[m10 update_pages]`). |

### Commit 3 — `cca80882` (`M10-A2: Direct GGUF loader (--gguf / optional --pack) & embedded GGUF tokenizer fallback`)
Zero-offline-pack startup reusing existing `strata::GgufModel`, `gguf_split_paths`, `NativeDense`, `NativeEmbed`, `NativeHead`, and `ArenaExpertSource` / `FileExpertSource`:

| File | Key Changes |
|---|---|
| `engine/include/strata/kernels/cpu/expert_layout.hpp`, `engine/src/kernels/cpu/expert_layout.cpp` | Added `expert_layout_load_from_gguf(shards, n_layers, n_expert, err)` reading `blk.<l>.ffn_{gate,up,down}_exps.weight`, computing `NativeFmt`, contiguous offsets, absolute `gguf_off = data_start + tensor.offset`, and per-role shard basenames (`version = 4`, `native = true`), with an explicit refusal guard for `prism.hadamard.version` until direct Hadamard loading is added. |
| `engine/include/strata/core/weights.hpp`, `engine/src/core/weights.cpp` | Added `WeightTable::pool_bytes_gguf` and `WeightTable::load_gguf` applying exact `tools/iq_pack.py` `FORM` conversions (`F32`/`F16`/`BF16` at 256-byte alignment), skipping `per_layer_token_embd.weight` and routed experts, and emitting metadata-only `WeightRef` rows (`code_bits = 1`, `resident = false`) for quantized native projections. |
| `engine/src/core/expert_source.cpp` | Guarded `pack_dir.empty()` in `FileExpertSource::open` and `ArenaExpertSource::open` so direct-GGUF mode never probes `"/experts.bin"`. |
| `engine/src/hydragen/model_core.cpp` | Branched `ModelCore::open()` on `direct_gguf = cfg.pack_dir.empty()` (auto-expanding split shards via `gguf_split_paths`, calling `expert_layout_load_from_gguf`, GGUF `ple_key` unquantized survey, `WeightTable::pool_bytes_gguf`, and `WeightTable::load_gguf`). |
| `engine/src/hydragen/hydragen_serve.cpp` | Added `--gguf` CLI alias for `--native`, made `--pack` optional when `--gguf`/`--native` is provided, and auto-discovered split shards via `strata::gguf_split_paths(o.native_gguf)`. |
| `engine/serve/frontend.py`, `engine/serve/server.py` | Added `ChatTemplate.from_source(source)` and `load_tokenizer_and_template(...)` falling back to `strata_tokenizer.Tokenizer.from_gguf` + `gguf_reader.GGUFFile` `tokenizer.chat_template` when `tokenizer/vocab.json` is absent; recognized `--gguf` alongside `--native` in `narrate_start` and `StrataEngine`. |
| `engine/src/hydragen/hydragen_v2_core_test.cpp`, `engine/serve/test_m10_direct_gguf.py` | Added `[m10 direct_gguf]` C++ synthetic GGUF-vs-pack bit-exactness test (`0.000e+00`) and 4-case Python tokenizer/template fallback test suite. |

### Commit 4 — `ed53edd3` (`M10-A3: StateIOService --park SSD-wear minimization`)
Eliminates eager and redundant NVMe writes while preserving cross-boot durability and strict `disk_mu_ -> HostPagePool::mu_` lock ordering:

| File | Key Changes |
|---|---|
| `engine/include/hydragen/hg_env.hpp` | Added `hg_park_write_through()` (`HG_PARK_WRITE_THROUGH`, default `false`). |
| `engine/include/hydragen/state_io_service.hpp`, `engine/src/hydragen/state_io_service.cpp` | (1) Applied host/disk dedup skip to `pages[i] == kNoPage` BasinKV `host_blocks` in `spill_checkpoint()` (leaving skipped pointers in `rem_hb` for leak-free cleanup). (2) Added `index_park_dir()` in `open()` scanning `park-disk/{pages,ckpt}` (header+size validation, mtime-ordered LRU, stale `.tmp` cleanup) + skip-if-exists in `write_page_file()` and `write_manifest_file()` + fixed quarantine `disk_bytes_held_` decrement in `restore_pages` and `fetch_packed_page`. (3) Made lazy NVMe write-back the default: `process_job()` keeps spills RAM-only (`0 B` disk writes) and flushes to `park-disk` only via lock-order-safe `HostPagePool::EvictedPage` handoff outside `HostPagePool::mu_` (both on `put_page` and deferred `release_held`), on RAM manifest eviction, and in `flush_ram_to_disk()` on graceful `close()` after `worker_.join()`. `cfg.write_through = true` (`HG_PARK_WRITE_THROUGH=1`) retains immediate write-through. |
| `engine/src/hydragen/hydragen_serve.cpp` | Wired `sc.write_through = hg_park_write_through();`. |
| `engine/src/hydragen/hydragen_v2_core_test.cpp` | Set `c.write_through = true` in `test_m9b_basin_park_disk()` (grading opt-in write-through) and added `test_m10_state_io_ssd_wear()` (`[m10 state_io_ssd_wear]`) asserting all 5 SSD-wear invariants. |

---

## 2. Phase 1 Offline Verification Receipts (Windows, `ed53edd3`)

### 2.1 Windows `W1-Rel` Build & Binary Hygiene
- **Build Directory:** `C:\DevOps\HydraGen\build-m10a-win-rel` (MSVC `vcvars64`, Ninja, CUDA `13.5`, `-DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DHYDRAGEN_V2_KERNELS=ON -DSTRATA_BUILD_TESTS=ON -DSTRATA_WINDOW_MAX_T=16`)
- **Build RC:** `0`
- **Compiler Warnings in Owned/Touched TUs:** **0 new warnings** (`paged_kv`, `basin_kv`, `state_io_service`, `composition`, `bulk_prefill`, `model_core`, `hydragen_serve`, `expert_layout`, `weights`, `qwen4_exp_adapter`, `qwen35_moe_adapter` all 0 warnings; `hydragen_v2_core_test.cpp` has only the 13 pre-existing warnings).
- **`dumpbin /dependents`:** `0` `nvcuda.dll`, `0` `strata_engine` in both binaries (`cublas64_13.dll`, `KERNEL32.dll`, `ADVAPI32.dll`, CRT only).
- **Binary Hashes:**
  - `hydragen_serve.exe`: `68,658,688 B` · MD5 `589B081515F147B162769E0DF6AAFCF1` · SHA256 `3914D7C80C513217F5CFF361DD0985C909623CDEBE05354F1B61C0CD00358D2C`
  - `hydragen_v2_core_test.exe`: `69,144,576 B` · MD5 `C8EDE18EF32189CECC80CA57936413D2` · SHA256 `33BBD6BC8E7AC026BC1692852B1EFCBBD8686EC5246DAEA977B1A3AA36F020AA`

### 2.2 Local Windows RTX 3090 `--unit` Gate
- **Command:** `C:\DevOps\HydraGen\build-m10a-win-rel\hydragen_v2_core_test.exe --unit`
- **Result:** **`UNIT_RC=0`** — **`== unit: PASS (0 failures) ==`**
- **Key Suite Verdicts:**
  - `[m10 arch_adapter]`: **PASS** (Qwen4Exp byte-for-byte + round-trip, Qwen4-35B-A3B, Qwen3.5-MoE, registry)
  - `[m12 layer_schedule]`: **PASS**
  - `[m10 update_pages]`: **PASS** (`has_indexer=false` + `StreamStateSpec total=0` + batched async pinned `update_pages`/`update_pages_basin` on non-blocking `cudaStream_t`, 0 leaks)
  - `[m10 direct_gguf]`: **PASS** (synthetic GGUF `ExpertLayout` + `WeightTable::load_gguf` **bit-exact `0.000e+00`** vs `--pack`)
  - `[m10 state_io_ssd_wear]`: **PASS** (lazy write-back `0 B` RAM-fit, eviction flush, graceful `close()` flush, cross-boot index + skip-if-exists `0 B` rewrite, `>24K` `host_blocks` dedup `0 B` delta, 0 leaks)
  - `[m9b_basin_park]`: **PASS** (`HG_PARK_WRITE_THROUGH=1` write-through posture + cross-boot restore)
  - `[v021 f4_f5]`: **PASS** (`0.000e+00` bit-exact)

### 2.3 Windows Python Suites (`Python 3.12.10`)
- **`engine/serve/test_m10_direct_gguf.py`:** **4/4 PASS** (`0.064 s`, `RC=0`)
- **`test_hydragen_monitor_v022.py` + `test_hydragen_install_update_v022.py` + `test_abort_sync.py` (`PYTHONPATH=engine`):** **24/24 PASS** (`RC=0`)
- **`bench/agentic` discovery (`bench/agentic/tests`):** **175/175 PASS** (`72.2 s`, `RC=0`)
- **`engine/serve` full discovery:** `1,526+` passed (`39` skipped); zero regressions introduced by `M10-A` (only pre-existing environment/upstream items: 5 `test_images` missing `numpy` in system Python, 1 `test_lifeline` temp record, 1 `test_web_load_unload`, 3 `test_yield_accounting`).

---

## 3. Phase 2 Live Verification Receipts on `the Linux RTX 3080 Ti 12 GB test host` (`PASS` Across All 5 Stages)

- **Rig Provenance:** `the Linux RTX 3080 Ti 12 GB test host` (RTX 3080 Ti `sm_86`) · `boot_id=ea653ca2-4f60-4d21-9244-87ba70c4d001` (unchanged across all 5 stages) · power clamp `260.00 W` verified read-only (`gpu-management.service=active`, never touched `-pl`/`-lgc`) · `HYDRAGEN_V2_RES_VERIFY` / `HG_RES_VERIFY` unset on every boot · zero engine edits · `hydragen.service` stopped cleanly and left stopped per owner ruling · `/var/tmp/bench.lock` released · `/var/tmp/m10a-park-test` removed.

### 3.1 Stage 1 — Canonical `T=16` Build (`/var/tmp/hydragen-m10a/build-m10a-tests`)
- **Tree:** `origin/feat/m10a-arch-runtime-v030 @ 78799b350a5ceb4e76971150a3ed6b2606bbbdac` (code tip `ed53edd33d2c3b27c6459bf8e0bcdf278cc7e784`)
- **CMakeCache Assertions:** `CMAKE_BUILD_TYPE=Release`, `CMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, `CMAKE_CUDA_ARCHITECTURES=86-real`, `HYDRAGEN_V2_KERNELS=ON`, `STRATA_BUILD_TESTS=ON`, **`STRATA_WINDOW_MAX_T:STRING=16`**, `GGML_AVX=ON`, `GGML_AVX2=ON` (`RC=0`, `5m7s`).
- **Frozen Binary Pins (asserted identical before/after every stage):**
  - `hydragen_serve`: MD5 `fe5659839bd45363934649aaaca4e599` · SHA256 `455547cd1249c2188f648f0c69cb249199f259ece65ece949b8d6fabcd42f5ec`
  - `hydragen_v2_core_test`: MD5 `78850e0ffb3e1e889ce88e2f9cb7c5b8` · SHA256 `f1c02f21c0097d63672e5f816980b9b4bd7ae3c48deff00e4c53724291edf1cf`

### 3.2 Stage 2 — Gates `G1` + `2x --unit` + `G2 8/8`
- **Gate 1 (`tools/gate1_run.sh --base-ref 00746f0b`):** **`GATE1 PASS`** (`G1_RC=0`, `registered=280`, `gpu=118`, `cpu=162`, `slow_kernel=16` INCLUDED via `expert_layout.cpp` trigger, `passA=659s passB=90s total=749s`, failing set **exact** `{cuda_spill_guard, ple_parity}`).
- **`2x ./hydragen_v2_core_test --unit`:** `U1_RC=0`, `U2_RC=0` (`== unit: PASS (0 failures) ==`), **`UNIT_REP_DIFF=0`**. All 7 key suites verified passing on `the Linux RTX 3080 Ti 12 GB test host` `sm_86`: `[m10 arch_adapter]`, `[m12 layer_schedule]`, `[m10 update_pages]`, `[m10 direct_gguf]`, `[m10 state_io_ssd_wear]`, `[m9b_basin_park]`, `[v021 f4_f5]`.
- **Gate 2 (`8/8` full 64-hex banks):** **`G2-VERDICT: PASS (8/8)`** (`G2_DRIVER_RC=0`, `r1==r2 x4`, `0` leaks/refusals/clearing, `n_T=128`, `nan=0`):
  - `x_pin` / `l_pin`: `8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d` (exact)
  - `x_up` / `l_up`: `5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae` (exact)

### 3.3 Stage 3 — Zero-Tax Performance Gate vs `v0.2.2` (`00746f0b`, `<= 1%` Law)
Back-to-back under identical `the Linux RTX 3080 Ti 12 GB test host` shipped posture (`--max-context 131072 --batch auto --vram-reserve-mib 1536 --prefill-chunk 7168`, undrafted, `RES_VERIFY` unset, `temp=0`, `ignore_eos=true`):

| Metric (3-rep median) | `v0.2.2` (`00746f0b`, MD5 `bd49253f`) | `M10-A` (`78799b35`, MD5 `fe565983`) | Delta | Verdict |
|---|---:|---:|---:|---|
| READY wall (`s`) | 24.02 | 22.01 | -2.01 s | PASS |
| `PRIME` (`16,763` tok) `prefill_tps` | 2,204.00 | 2,202.30 | **-0.08%** | PASS (`<= 1%`) |
| `PRIME` (`16,763` tok) `ttft_ms` | 7,605.80 | 7,611.70 | **+0.08%** | PASS (`<= 1%`) |
| `C=1` raw decode `dec_tps` | 46.97 | 47.39 | **+0.89%** | PASS |
| `C=1` raw decode `wall_tps` | 43.55 | 43.87 | **+0.73%** | PASS |
| `C=4` concurrent `fleet_tps` | 65.95 | 66.50 | **+0.83%** | PASS |
| `C=4` `med_stream_dec_tps` | 18.64 | 18.79 | **+0.80%** | PASS |

### 3.4 Stage 4 — Live Direct-GGUF (`--gguf` Only) vs `--pack` Bit-Exactness (`PASS 3/3`)
Both boots on frozen `fe565983` + `server.py --engine hydragen`, `HG_RES_ASYNC=0`, `temp=0`, `max_tokens=128`, `enable_thinking=false`:
- **Control (`--pack`):** `--pack .../packs/iq3_xxs --native .../00001-of-00002.gguf --ple-gguf .../00002-of-00002.gguf` + exported `tokenizer/`. **READY: `22.02 s`**.
- **Direct GGUF (`--gguf` ONLY):** `--gguf .../00001-of-00002.gguf` only (**NO `--pack`, NO `--ple-gguf`, `--tokenizer /var/tmp/nonexistent-m10a-tokenizer-dir`**). **READY: `24.01 s` (`+1.99 s`)**. Confirmed `gguf_split_paths` auto-discovered shard 2 (`ple`), `expert_layout_load_from_gguf` + `WeightTable::load_gguf` loaded cleanly, and `server.py` loaded embedded GGUF tokenizer + `tokenizer.chat_template` end-to-end.
- **3/3 Byte-Identical Greedy Replies (`0` diffs, `0` leaks, identical `minted=92/kv=60` pool census):**
  - `p0` (`pt=34, ct=89`): `79bb787085e1616abe55c43b141856ef9c18a8073568160ab6684c2e3abb73fd` (**EXACT**)
  - `p1` (`pt=33, ct=106`): `54a5bbf46daca2cd5878f18d3e305ff221f20d5e502d199ab0fb8b3c8fa93c4d` (**EXACT**)
  - `p2` (`pt=33, ct=128`): `40f83b7cab9360f24b0173c6b13011d0a38511fd62c71a67f9557d61d4ffeca1` (**EXACT**)

### 3.5 Stage 5 — Live `--park` Lazy Write-Back & Cross-Boot `0 B` Rewrite Proof (`PASS`)
Tested with fresh `--park /var/tmp/m10a-park-test`, `HG_PARK_WRITE_THROUGH` **UNSET** (default lazy write-back), `--prefix-cache-entries 1`, `HG_PREFIX_DEPTH=1`, `HG_BASINKV_SPILL_AFTER=1024`, `HG_BASINKV_HOT_TOKENS=1024`:
- **Boot 1:**
  - `Conv1` cold (`pt=2953`, `sha=3098d1bc7e1db58f`) -> `Conv2` evicts `Conv1` into `StateIOService` RAM -> **disk live check: `bins=0, ckpts=0, pages=0` (`0 B` SSD writes!)** -> `Conv1` warm RAM restore (`cached=2944`, `sha=3098d1bc7e1db58f` exact match) -> **disk live check pre-shutdown: `bins=0, ckpts=0, pages=0`**.
  - Graceful shutdown flushed `553` files (`1` ckpt + `552` sharded pages): `spills_host=1 spills_disk=1 restores_host=1 restores_disk=0 pages_spilled=552 bytes_d2h_mib=13.1 bytes_direct_host_mib=24.6 disk_write_mib=101.0 disk_read_mib=0.0 checksum_fails=0 leaks=0`.
- **Boot 2 (Fresh Process on Same `/var/tmp/m10a-park-test`):**
  - `index_park_dir()` discovered all `553` files on boot -> `Conv1` warm disk restore (`cached=2944`, `sha=3098d1bc7e1db58f` — **3-way byte-identical: B1 cold == B1 RAM restore == B2 disk restore!**) -> `Conv2` re-evicts `Conv1` -> graceful shutdown:
  - **Disk diff post-Boot-2 vs pre-Boot-2:** **`new_files=0, modified_files=0`**.
  - Exit census: `spills_host=0 spills_disk=0 restores_host=0 restores_disk=1 pages_spilled=0 pages_restored=192 restored_host_arena=360 bytes_host_arena_mib=24.6 disk_write_mib=0.0 disk_read_mib=37.7 checksum_fails=0 leaks=0` (**exact `0.0 MiB` SSD rewrites on Boot 2!**).
- **Supplementary Default-Band Proof (`HG_BASINKV_SPILL_AFTER=24576`):** Boot 1 wrote `0` live `.bin` files and flushed `1,118` files (`202.8 MiB`, `leaks=0`) at shutdown; Boot 2 with a modified follow-up wrote only `13` new files (`1` ckpt + `12` layers for 1 new page) with **`modified_files=0`** (`540/552` pages dedup-skipped), and Boot 2 with identical prompts wrote **`new_files=0, modified_files=0, disk_write_mib=0.0`**.

---

## 4. Merge Disposition
All Phase 1 (Windows `W1-Rel` + `--unit` + Python) and Phase 2 (`the Linux RTX 3080 Ti 12 GB test host` `T=16` `G1`, `2x --unit`, `G2 8/8`, `<= 1%` zero-tax perf gate vs `v0.2.2`, live Direct-GGUF `3/3` byte-exact, live `--park` lazy write-back & cross-boot `0 B` rewrite) gates are **PASS** with `0` leaks. **HOLDING for Architect merge GO (`--no-ff` to `main`) ahead of Stage `M10-B`.**
