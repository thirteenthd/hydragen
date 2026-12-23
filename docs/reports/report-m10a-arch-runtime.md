# HydraGen v0.3.0 Stage M10-A — Phase 1 Implementation & Offline Gate Report

- **Branch:** `feat/m10a-arch-runtime-v030` (cut from `origin/main` / tag `v0.2.2 @ 00746f0b310acfc5651836a4fdb0f747df663961`; `feat/m10-arch-adapter-v030-364 @ 8f9269c4` preserved untouched)
- **Code Tip:** `ed53edd33d2c3b27c6459bf8e0bcdf278cc7e784` (4 clean commits over `00746f0b`)
- **Phase 1 Posture:** 100% offline on Windows (`W1-Rel` + local RTX 3090 `--unit` + Python `engine/serve` & `bench/agentic` suites). **ZERO `ms01` touches**; `ms01:8080` untouched; local Windows `:8080` untouched; zero edits to legacy `generate.cpp` / `verify.cpp` (`§306` boundary preserved).
- **Status:** **HOLDING FOR ARCHITECT LINE-BY-LINE REVIEW** before Phase 2 (`ms01` `T=16` `G1`/`2x --unit`/`G2 8/8` + live Direct-GGUF vs `--pack` bit-exactness & SSD-wear verification).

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

## 3. Planned Phase 2 Verification on `ms01` (Awaiting Architect Line-by-Line Review GO)
1. Stop `ms01:8080` (`systemctl --user stop hydragen.service`, per owner authorization) and verify boot-id + `260.00 W` read-only clamp.
2. Build canonical `T=16` tree on `ms01` from the approved `feat/m10a-arch-runtime-v030` commit; bank MD5/SHA256.
3. Run `G1` (`RC=0`, exact known failing set `{cuda_spill_guard, ple_parity}`) + `2x --unit` (`rep-diff 0`) + `G2 8/8` (`8c14097c`/`5994c3dc` bit-exact).
4. Live `ms01` Direct-GGUF (`--gguf` without `--pack`) vs `--pack` bit-exact parity (`0.000e+00` / identical greedy SHA + timings) and live `StateIOService --park` lazy write-back (`0 B` on transient RAM spills, cross-boot skip-if-exists `0 B` rewrite, graceful shutdown persistence).
5. Present Phase 2 receipt for Architect merge GO to `main` ahead of `M10-B` (`Qwen3.5/3.6-MoE` end-to-end serving).
