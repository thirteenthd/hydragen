# HydraGen v0.3.1 — Direct-GGUF Adaptation for Published 2-Shard `Qwen4-35B-A3B` (`Phase 1` Offline Verification Report)

- **Branch:** `feat/v031-qwen4-35b-a3b` (cut from `origin/main` `v0.3.0 @ d3aa7da3e986c3290641f316a11c91e4edbfa2ff`)
- **Code Commit:** `31b1d482cebeffb21461440c276c96fae8c0b26c` (`23` files changed, `+1753/-232`; `0` bytes changed in legacy `generate.cpp`, `verify.cpp`, `src/qwen35/`, `gguf_reader.hpp`, `model_family.hpp`, or `STRATA_VERSION 0.1.60`)
- **Production Hygiene:** **ZERO `ms01` touches** (`ms01:8080` `hydragen.service` `v0.3.0` untouched); local Windows `:8080` untouched.
- **Status:** **PHASE 1 COMPLETE & GATED OFFLINE ON WINDOWS — HOLD FOR ARCHITECT LINE-BY-LINE REVIEW.**

---

## 1. Per-Catch File & Behavior Map (`d3aa7da3..31b1d482`)

| Catch | Target Files | Exact Change & Zero-Drift Invariant |
|---|---|---|
| **Catch 1 — `Qwen4Exp` MTP Subtraction, `compress_ratios` Len 41, Aliases & Split Discovery** | `engine/include/strata/core/family_layout.hpp`, `engine/src/hydragen/qwen4_exp_adapter.cpp`, `engine/src/hydragen/model_core.cpp`, `engine/src/hydragen/hydragen_serve.cpp` | • `gguf_reader.hpp::read_geometry` and `model_family.hpp::model_family_from_arch` left **100% untouched** (`model_family_test` & `gguf_geometry_test` unmodified).<br>• Added `parse_model_family()` accepting `"qwen4exp"`, `"qwen4"`, `"qwen4moe"`, `"qwen4_moe"` as `ModelFamily::Qwen4Exp` (using actual `arch + "."` key prefix), plus `"qwen4"`/`"qwen4moe"` in `Qwen4ExpAdapter::arch_matches`.<br>• In `read_model_geometry()` (`Qwen4Exp`), reads optional `<arch>.nextn_predict_layers`, validates `0 <= mtp < block_count`, sets `g.n_mtp_layers = mtp` and `g.n_layers = block_count - mtp` (`41 -> 40` trunk layers so `ModelCore`/`WeightTable`/`NativeDense`/`ExpertSource` automatically skip `blk.40.*`).<br>• Accepts `<arch>.attention.compress_ratios` of size `g.n_layers` (`40`) OR `g.n_layers + g.n_mtp_layers` (`41`), validating trunk indices `0 .. g.n_layers - 1` against `is_qsa_layer(g, l)`.<br>• `ModelCore::open` resolves `gguf_split_paths` before reading shard-0 metadata and passes `shards[0]` to `arena_src_`/`file_src_`; `hydragen_serve.cpp` scans all discovered shards for `per_layer_token_embd.weight` when `o.ple_gguf` is empty. |
| **Catch 2 — Upstream Merged & Quantized GGUF Tensors** | `engine/src/core/weights.cpp`, `engine/src/core/native_dense.cpp` | • **(2a) `blk.<l>.attn_qkv_gate.weight` (`[n_embd, conv_dim + value_dim]`):** `NativeDense` (`served_names`, `weight_bytes_for`, `load`) and `WeightTable` (`pool_bytes_gguf`, `load_gguf`) split raw contiguous row slices into virtual `blk.<l>.attn_qkv.weight` (`[n_embd, conv_dim]`) and `blk.<l>.attn_gate.weight` (`[n_embd, value_dim]`) with **zero re-quantization and zero precision loss** (supporting both native quantized and BF16 -> Q8_0 paths, plus optional `STRATA_Q8_PACKED`).<br>• **(2b) `blk.<l>.hc_{attn,ffn}_down_inject.weight` (`[hc_dim, hc_lr + hc]`) + quantized `hc_{attn,ffn}_up.weight` + `output_hc_{down,up}.weight`:** Excluded from `NativeDense`; `WeightTable` splits `[0..hc_lr-1]` -> `down` and `[hc_lr..hc_lr+hc-1]` -> `inject` and CPU-dequantizes quantized non-skipped dense tensors (`Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, Q4_0, Q5_0, Q5_1, Q3_K, Q2_0`) via header-only `strata/artifact/dequant.hpp` -> `bf16_rne_from_f32` into `WeightKind::Bf16InF32`.<br>• **(2c) `blk.<l>.ssm_beta_alpha.weight` (`[n_embd, 2 * n_v_heads]`):** Excluded from `NativeDense`; `WeightTable` splits `[0..n_v_heads-1]` -> `ssm_beta.weight` and `[n_v_heads..2*n_v_heads-1]` -> `ssm_alpha.weight` into `WeightKind::Bf16InF32` (matching `llama.cpp/src/models/qwen4exp.cpp:304, 1446-1450`).<br>• **`blk.1.ple_key.weight` & `blk.1.ple_value.weight`:** Non-native quantized `ple_key` (e.g., `Q4_K`/`Q5_K` in `UD-IQ3_XXS`) and quantized `ple_value` (`Q8_0`/`Q4_K`/`Q5_K`) dequantize cleanly into `Bf16InF32` (`key_bf16`/`value_bf16`); `Q8_0`/`Q2_0`/`IQ4_XS` `ple_key` (e.g., `UD-Q4_K_XL` and Flash-Next) retains native `NativeDense` `key_native_data` (**0-bit drift on Flash-Next**). |
| **Catch 3 — Runtime `PleTable` `head_dim = 128` vs `160`** | `engine/include/strata/kernels/ngram.hpp`, `engine/src/kernels/ngram.cpp` | • Parameterized `PleTable::Impl` on runtime `head_dim` read from `t->shape[0]` (`32 <= head_dim <= PLE_HEAD_DIM`, `head_dim % 32 == 0`; handles `nvfp4x16` `shape[0] = head_dim*9/16`), exposed `int PleTable::head_dim() const`, computed runtime `rb = ple_row_bytes_for(fmt->id, head_dim)` (`72 B/row` for `128`-wide `IQ4_NL`), and added `ple_dequant_row_n` across `read_row`, `collect`, `gather`, `gather_batch`, `gather_raw_iq4nl`, and `check_row`.<br>• Added optional `PleConsts::eos_token_id = PLE_EOS_TOKEN_ID` read from `<arch>.ple.eos_token_id` in `CompositionHook::open`.<br>• Preserved all free-function defaults (`PLE_HEAD_DIM = 160`) untouched. |
| **Catch 4 — Runtime `(n_embd, hc, hc_dim)` in `ple.cu`, `composition.cpp`, `bulk_prefill.cpp`** | `engine/include/strata/kernels/ple.hpp`, `engine/src/kernels/cuda/ple.cu`, `engine/src/hydragen/composition.cpp`, `engine/src/hydragen/bulk_prefill.cpp` | • Added default runtime parameters `int hc_dim = NG_HC_DIM` to `ple_history_advance` (`history_advance_kernel`) and `int n_embd = NG_N_EMBD, int hc = NG_HC` to `ple_block` and `ple_block_projected`, forwarding `(n_embd, hc)` into `native_ple_postops`.<br>• Replaced all hardcoded `NG_N_EMBD` / `NG_HC_DIM` buffer stride, upload, memset, projection, and history-advance sites in `composition.cpp` (`bind_stream`, `begin_window`, `execute`, `commit_speculative`) and `bulk_prefill.cpp` (`p.ple` H2D upload, `batched`, `ple_block*`, `ple_history_advance`) with runtime `g.n_embd` (`N`) and `g.hc_dim()` (`HC * N`).<br>• Added `CompositionHook::open` validation asserting `ple_table->head_dim() * PLE_N_HEADS == g.n_embd` and `ple_consts_.offset[h] + ple_consts_.vocab[h] <= ple_table->rows()` for every head `h`. |
| **Catch 5 — `tokenizer.ggml.pre == "qwen4"` (`ignore_merges = True`) & Shard-1 Resolution** | `engine/tools/strata_tokenizer.py`, `engine/serve/server.py`, `engine/tools/test_strata_tokenizer.py`, `engine/serve/test_tool_format.py`, `engine/serve/test_v031_qwen4_gguf.py` | • `pre_tokenizer_kind("qwen4")` returns `"qwen4"`, uses `QWEN35_PATTERN`, and sets `self.ignore_merges = True` (matching upstream `llama-vocab.cpp`).<br>• `_encode_plain` performs exact `self.ids.get(mapped)` lookup before `_bpe(mapped)` when `self.ignore_merges` is True, falling back to `_bpe` on miss; `extract()` persists `"ignore_merges"` into `tokenizer.json`.<br>• Added automatic split shard-1 (`...-00001-of-MMMMM.gguf`) resolution in both `Tokenizer.from_gguf` and `server.py::_gguf_path_from_cfg` / `load_tokenizer_and_template`. |
| **Version Cut & Docs** | `engine/CMakeLists.txt`, `engine/src/hydragen/hydragen_serve.cpp`, `engine/src/hydragen/hydragen_v2_core_test.cpp`, `engine/serve/test_v030_hybrid_release.py`, `README.md`, `docs/ARCHITECTURE.md`, `docs/TUNING.md` | • Bumped `HYDRAGEN_VERSION` `"0.3.0" -> "0.3.1"` (`STRATA_VERSION 0.1.60` untouched).<br>• Updated `README.md`, `docs/ARCHITECTURE.md`, and `docs/TUNING.md` for `v0.3.1` direct 2-shard `Qwen4-35B-A3B` `--gguf` support. |

---

## 2. Phase 1 Offline Verification Receipts (Windows `W1-Rel` + Local RTX 3090 + Python)

### A. Windows `W1-Rel` Build, Warning Audit, Link Boundary & Hashes
- **Build dir:** `C:\DevOps\HydraGen\build-v031-win-rel` (`Release`, `Ninja`, `MSVC 14.44.35207`, `CUDA 13.5`, `-DSTRATA_WINDOW_MAX_T=16`, `-DCMAKE_CUDA_ARCHITECTURES=86`, `-DHYDRAGEN_V2_KERNELS=ON`, `-DSTRATA_BUILD_TESTS=ON`)
- **Configure & Build:** `CONFIGURE_RC=0`, `BUILD_RC=0` (`hydragen_serve`, `hydragen_v2_core_test`, `model_family_test`, `gguf_geometry_test`)
- **Compiler Warnings:** **0 new warnings** across all touched production TUs (`family_layout.hpp`, `qwen4_exp_adapter.cpp`, `weights.cpp`, `native_dense.cpp`, `ple.cu`, `composition.cpp`, `bulk_prefill.cpp`, `model_core.cpp`, `hydragen_serve.cpp`, and `v0.3.1` code in `hydragen_v2_core_test.cpp`).
- **Link Boundary (`dumpbin /dependents` + `build.ninja`):**
  - `hydragen_serve.exe`: **`0` `nvcuda.dll`**, **`0` `strata_engine`**
  - `hydragen_v2_core_test.exe`: **`0` `nvcuda.dll`**, **`0` `strata_engine`**
- **Certified Windows Binaries:**
  - `hydragen_serve.exe` (`74,264,576` B): MD5 `b4ef8b31048c9e7c44efdaab5a42f83d` / SHA256 `e4cee66342e937b4eaffdc74fc4765fd76d197c1dee7d46d32f4396851c73c3f`
  - `hydragen_v2_core_test.exe` (`75,098,624` B): MD5 `4ddd0e86e32edccc23f0e832847fc2e0` / SHA256 `9fa783c6fdbe86ce1932ec6990616290ba466ec696b23f55c87636efdd785815`

### B. GPU & CPU C++ Unit Suites
- **`hydragen_v2_core_test.exe --unit` (local RTX 3090, `:8080` untouched):** **`UNIT_RC=0` (`== unit: PASS (0 failures) ==`, 52s)**
  - `[m6 hg_env]`: `HYDRAGEN_VERSION == "0.3.1"` PASS.
  - `[v031 qwen4_direct_gguf]`:
    - Catch 1: all 4 aliases (`qwen4exp`, `qwen4`, `qwen4moe`, `qwen4_moe`) with `block_count=41`, `nextn_predict_layers=1`, `compress_ratios` length `41` (`cr[40] == 4`) -> `g.n_layers == 40`, `g.n_mtp_layers == 1`, `g.idx_block == 4`, plus bad-MTP refusal PASS.
    - Catch 2 + 3 + 4: 2-shard Unsloth-format split GGUF (`00001-of-00002.gguf` + `00002-of-00002.gguf`, `attn_qkv_gate` `Q8_0`, `hc_*_down_inject` `Q8_0`, `hc_*_up` `Q8_0`, `output_hc_{down,up}` `Q8_0`, `ssm_beta_alpha` `Q8_0`, `ple_key` `Q4_K` & `Q8_0` native, `ple_value` `Q8_0`, trailing dummy `blk.4.*` skipped, shard-2 `per_layer_token_embd.weight` `[128, 256]` `IQ4_NL`, custom `ple.*` constants) vs pre-split reference:
      - `BulkPrefillPass` (70 tokens > 64-token page boundary): **`0.000e+00`** max abs diff.
      - `CompositionHook` + `WideBatchExecutor` (6 autoregressive decode steps): **`0.000e+00`** max abs diff.
      - Shard-2 entry (`00002-of-00002.gguf`) vs Shard-1 entry: **`0.000e+00`** max abs diff.
      - `NgramSuffixAdapter` speculative verify & rollback (`ple_norm_snap_` + `ple_history_advance(..., 8192)`): **10/10 exact greedy match** vs `T=1`, `0 B` drafter VRAM.
      - Pool leak audit (`PagedKvPool`, `StreamStatePool`, `BasinKvHostArena`, `VramPool`): **`0` leaks across all 4 pools**.
- **`model_family_test.exe`:** **`RC=0`** (`ALL PASSED`)
- **`gguf_geometry_test.exe`:** **`RC=0`** (`gguf_geometry_test: all passed`)

### C. Python Unit Suites
- **`engine/tools/test_strata_tokenizer.py`** (Python 3.12.15 w/ `regex` + `numpy`): **`16/16 OK`** (`13` passed, `3` skipped for absent local GGUF oracle, `0` failed, `0` errors — all 5 `PreTokenizerType` incl. `test_from_gguf_refuses_an_unknown_type` and `test_qwen4_ignore_merges` PASS).
- **Targeted `engine/serve` suites** (`test_v031_qwen4_gguf` `3/3`, `test_v030_hybrid_release` `6/6`, `test_tool_format` `12/12`, `test_m10_direct_gguf` `4/4`): **`25/25 PASS`** (`0` failed, `0` errors).
- **`serve.test_images`** (with `numpy`): **`44/44 PASS`**.
- **`bench/agentic/tests`:** **`175/175 PASS`** (`0` failed, `0` errors).

---

## 3. Hold Point for Phase 2
Phase 1 is **HOLDING** on `origin/feat/v031-qwen4-35b-a3b` for Architect line-by-line review before any `ms01` build, gate, or live `Qwen4-35B-A3B` verification.
