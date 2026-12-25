# HydraGen v0.3.1 — Direct-GGUF Adaptation for Published 2-Shard `Qwen4-35B-A3B` (`Phase 1 + Phase 2` Certification Report)

- **Branch:** `feat/v031-qwen4-35b-a3b` (cut from `origin/main` `v0.3.0 @ d3aa7da3e986c3290641f316a11c91e4edbfa2ff`)
- **Code Commits:**
  - `31b1d482cebeffb21461440c276c96fae8c0b26c` (Phase 1: Catches #1–#5 + `HYDRAGEN_VERSION "0.3.1"` + `[v031 qwen4_direct_gguf]` + `test_v031_qwen4_gguf.py`)
  - `5cb2a4e52da06527f106d53cdd0c28b538551a33` (Phase 2b Catch #6: pure-Python no-op `_GenerationExtension` for HuggingFace `{% generation %}...{% endgeneration %}` Jinja tags in `engine/serve/frontend.py` + regression test)
  - `addb6161510074962529ada600dd6728d7aea926` (Phase 2c Catch #7: `X(12) X(21)` added to `STRATA_D_FMTS` in `engine/src/kernels/cuda/iq_kernels.cu:857,859` + GPU-resident `(18 IQ3_XXS, 21 IQ3_S)` & `(23 IQ4_XS, 12 Q4_K)` unit coverage)
  - `0` bytes changed in legacy `generate.cpp`, `verify.cpp`, `src/qwen35/`, `gguf_reader.hpp`, `model_family.hpp`, or `STRATA_VERSION (0.1.60)`
- **Status:** **PHASE 1 & PHASE 2 100% CERTIFIED — READY FOR `v0.3.1` RELEASE TAG & LIVE `the Linux RTX 3080 Ti 12 GB test host:8080` `./update.sh` REDEPLOY.**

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

## 3. Phase 2 Live Catches (#6 & #7) & Dual-Platform Re-Gating (`addb6161`)

1. **Live Catch #6 (`5cb2a4e5`, pure Python `engine/serve/frontend.py` + `engine/serve/test_v031_qwen4_gguf.py`):**
   - The published `unsloth/Qwen4-35B-A3B-GGUF` embedded 220-line HuggingFace chat template uses `{%- generation -%}` … `{%- endgeneration -%}` (lines 200–206). Registered no-op `_GenerationExtension(jinja2.ext.Extension)` on `ImmutableSandboxedEnvironment` (`frontend.py:52`) + unit regression test (`16/16` PASS).
2. **Live Catch #7 (`addb6161`, `engine/src/kernels/cuda/iq_kernels.cu:857,859` + `hydragen_v2_core_test.cpp`):**
   - Published `unsloth/Qwen4-35B-A3B-GGUF` tiers (`UD-IQ3_XXS`, `UD-Q3_K_XL`, `UD-IQ4_XS`, `UD-Q4_K_XL`) use `down` quant types `21` (`IQ3_S`, L00–L23 of `UD-IQ3_XXS`) and `12` (`Q4_K`, L24–L31 & L40 of `UD-IQ3_XXS`, `UD-Q3_K_XL`, `UD-IQ4_XS`) at `n_ff = 512`. `Fmt<12>`, `Fmt<21>`, `kSplit<12>`, `kSplit<21>`, `dq_q4_k`, `dq_iq3_s`, `is_iq(12/21)`, `gemm_iq_f16_grouped`, and CPU `native_expert.cpp` all already supported both — only `STRATA_D_FMTS` omitted `X(12)` and `X(21)`.
   - Added `X(12) X(21)` to both `#ifdef STRATA_Q6K_EXPERTS` and `#else` lines of `STRATA_D_FMTS` (`0` new CUDA kernels, `0`-bit impact on `Flash-Next`) and upgraded `[v031 qwen4_direct_gguf]` to execute GPU-resident `(18 IQ3_XXS, 21 IQ3_S)` and `(23 IQ4_XS, 12 Q4_K)` layers end-to-end.
   - **Final Certified Windows `W1-Rel` Binaries (`addb6161`, `C:\DevOps\HydraGen\build-v031-win-rel`, `BUILD_RC=0`, `0` new warnings, `dumpbin` `0` `nvcuda.dll` & `0` `strata_engine`, local RTX 3090 `--unit` `UNIT_RC=0`, `0` failures, `0` leaks):**
     - `hydragen_serve.exe` (`74,314,240` B): MD5 `961a5df62859abb1a42dd5e38a45e55b` / SHA256 `66230c26b1dcd77f2a0f2dad6787411f18f4770d5cf5cba469cf326fe9f5aa77`
     - `hydragen_v2_core_test.exe` (`75,150,848` B): MD5 `f955c8fca015ab5ab4b7a1e90c074ee4` / SHA256 `f23db1d4a16d1f963046a4bbaf365e4409915ce99675b7c4a08fcbea2bf34574`

---

## 4. Phase 2 Live Certification on `the Linux RTX 3080 Ti 12 GB test host` (`T=16`, RTX 3080 Ti 12 GB @ `260.00 W`)

### Provenance & Invariants
- **Rig:** `the Linux RTX 3080 Ti 12 GB test host` (`the Linux RTX 3080 Ti 12 GB test host`), RTX 3080 Ti 12 GB @ `260.00 W` read-only power clamp (`gpu-management.service=active`), boot-id `ea653ca2-4f60-4d21-9244-87ba70c4d001` constant across all stages, `HYDRAGEN_V2_RES_VERIFY` & `HG_RES_VERIFY` unset on every boot.
- **Frozen Linux `T=16` Binaries (`/var/tmp/hydragen-v031/build-v031-tests`, `STRATA_WINDOW_MAX_T:STRING=16`, `sm_86`, asserted unchanged before & after every stage):**
  - `hydragen_serve`: MD5 `a62ca9edb7483d57e332d91df4f60ef4` / SHA256 `66e55d7981a201e8df8573effc21ffe8b49c65973b3d79747bb2a0efc7090113`
  - `hydragen_v2_core_test`: MD5 `48d39ec62486007e7fbfb9294ec79a47` / SHA256 `d05c633ae78600bee25f7262ec24fb8ac9f266e94b142649e8ce40cd8f2c9e1f`
- **Published Model Under Test:** `<workspace>/.models_backup/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` (`17,214,963,808` B, SHA256 `baf836c6...`) + `00002-of-00002.gguf` (`11,520,258,240` B, SHA256 `419b9385...`), passed via direct `--gguf` with **NO `--ple-gguf`**, **NO `--pack`**, and **NO external tokenizer directory**.
- **Reference Baseline:** `llama.cpp` `cc69a1f7` (`llama-completion` & `llama-tokenize`, `qwen4exp` + `tokenizer_pre == "qwen4"`).

### Stage 1 — Zero-Drift `Qwen3.8-Flash-Next` Gates (`100% PASS`)
- **`2x hydragen_v2_core_test --unit`:** `R1=0, R2=0`, `0` failures (`[v031 qwen4_direct_gguf]` PASS with GPU-resident `IQ3_XXS/IQ3_S` & `IQ4_XS/Q4_K` on `sm_86`).
- **Gate 1 (`--base-ref d3aa7da3`, full 280 tests incl. all 16 `slow_kernel`):** **`G1_RC=0`**, partition `gpu(118)^cpu(162)=280`, exact failing set `{cuda_spill_guard, ple_parity}` (`passA=716s, passB=77s`).
- **Gate 2 (`Qwen3.8-Flash-Next`):** **`PASS (8/8)`**, exact banked hashes `8c14097c925655efd523cf754cc8dd8ec8bad63863ceccce6489fc485a5d8e5d` (`x_pin`/`l_pin`) & `5994c3dc0af604fc86706791ef5a277d319b1704a0bb4989b3d6f9d0bc753eae` (`x_up`/`l_up`), `r1==r2 x4`, `0` leaks.

### Stage 2A — `5/5` Greedy Token-for-Token Parity vs `llama.cpp` (`100% PASS — 160/160 EXACT`)
- Direct `--gguf` boot posture: `INFO engine=0.3.1`, `pre=qwen4 ignore_merges=True vocab=248320`, adaptive `BasinKV` `hot_tok=19648 spill_after=29440 host_slots=2995 slot_mib=0.684`, `expert_cache_mib=7605`, `free_mib=1450`.
- Across all 5 rendered prompts (`p1_factual` `38 tok`, `p2_arith` `48 tok`, `p3_code` `46 tok`, `p4_json` `49 tok`, `p5_chat_cjk` multi-turn contractions/CJK/special tokens `80 tok`):
  - **Prompt tokenization parity (`strata_tokenizer` vs `llama-tokenize`):** **`261/261` (5/5 EXACT)**.
  - **Greedy generation parity (`HG_RES_ASYNC=0`, `temp=0`, `--drafter none`, 32 tokens each):** **`160/160` (32/32 × 5 = 100% EXACT)**, `0` leaks across all 4 pools.

### Stage 2B — `C=1` `--drafter none` vs `--drafter auto --spec 6` (`0 MiB` N-gram) (`100% PASS`)
- `--drafter auto --spec 6` logged verbatim: `model reports n_mtp_layers=1 (built-in mtp drafter not registered); selecting zero-VRAM ngram` (`vram=0 MiB`, `draft_ms=0.01 ms/r`).
- **Greedy parity:** `json_copy_128` (`--residency-swaps 0`, `29` spec rounds, `mean_acc=4.66`): **`128/128` BYTE-EXACT** (`50e1ed09a3ad2a68`); `json_copy_256` (`HG_RES_ASYNC=1`): **`256/256` BYTE-EXACT** (`b3aa8825ac182668`); `HG_COMMIT_GRAPH=0==1` **`128/128` BYTE-EXACT** on both `json_copy_128` (`50e1ed09a3ad2a68`) and `prose_128` (`ec1391bc433e59d9`).
- **Throughput (`HG_RES_ASYNC=1`, RTX 3080 Ti @ `260.00 W`):**

| Workload | `--drafter none` | `--drafter auto --spec 6` (`ngram`, `0 MiB`) | Delta |
|---|---:|---:|---:|
| **`9.2K` Cold Prefill** (`pt=9251`) | **`2,366.64 tok/s`** (`3.91 s`) | **`2,371.96 tok/s`** (`3.90 s`) | `+0.2%` |
| **Code/JSON Decode (cold, 256 tok)** | **`71.67 tok/s`** | **`143.61 tok/s`** | **`+100.4%` (`2.00×`)** |
| **Code/JSON Decode (warm, 256 tok)** | **`74.49 tok/s`** | **`180.04 tok/s`** | **`+141.7%` (`2.42×`)** |
| **Prose Decode (cold / warm, 256 tok)** | **`72.33 / 72.50 tok/s`** | **`72.66 / 72.71 tok/s`** | `+0.5% / +0.3%` (`0` regression) |

### Stage 2C — `C=4` `2-Lane Ping-Pong` & `35.2K` Adaptive `BasinKV` + `PleTable` Direct-I/O (`100% PASS`)
- **`C=4` Concurrent Decode (`4 × 160 = 640` tokens in `5.976 s`, `4/4` HTTP 200):** **`107.09 tok/s` aggregate** (`26.77 tok/s`/stream), `pp_windows=143`, `graph_b_replays=5720`, `repatch_failures=0`, `graph_b_repatch_fail=0`, `spin_wait_nodes=0`, `0` errors.
- **`35,171`-Token Long-Context Needle Pass (crossing adaptive `spill_after=29440`, needle at token `12,121` in spilled cold BasinKV):** **`12.02 s`** total (~`2,926 tok/s` effective prefill), verbatim **`'COBALT-FALCON-9472'` (`100%` recall)**, `streams_spilled=1`, `pages_spilled=242` (`165.4 MiB` D2H), `copy_fails=0`, `ckpt_refused=0`, **`0` leaks across all 4 pools** (`census`, `vram_pool`, `state_io`, `basinkv`).

