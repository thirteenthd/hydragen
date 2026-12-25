# M10-A-Scaffold — v0.3.0 IModelArchAdapter + RuntimeGeometry + M11/M12 contracts (§364 / §456)

Date: 2026-12-17 (UTC-7). Branch `feat/m10-arch-adapter-v030-364` @ `fe0012dc` (cut from frozen
`feat/m6-v010-release-357`), worktree `C:/DevOps/HydraGen/m10`, build dir `C:/DevOps/HydraGen/build-m10-win-rel`.
Contract: `docs/CHANGES.md` §456 (banked §364, dev tip `77dd9b5b`). Design: `doc/designs/v030-modular-architecture.md`.
SAFETY LAWS honored: OFFLINE (zero the Linux RTX 3080 Ti 12 GB test host contact), zero `:8080` touch, zero serve launch, zero CUDA `--unit` run —
verification is compile + a pure-CPU zero-CUDA probe. ZERO-TAX MODULARITY LAW: adapter dispatch lives only in the
new scaffold files; nothing is wired into serve; zero changes to composition/bulk_prefill/serve/model_core/kernels.

## 1. Authorized file set (10) — status

| File | Status |
|---|---|
| `engine/include/hydragen/arch_adapter.hpp` | NEW |
| `engine/include/hydragen/qwen4_exp_adapter.hpp` | NEW |
| `engine/src/hydragen/qwen4_exp_adapter.cpp` | NEW |
| `engine/include/hydragen/qwen35_moe_adapter.hpp` | NEW |
| `engine/src/hydragen/qwen35_moe_adapter.cpp` | NEW |
| `engine/include/hydragen/drafter_adapter.hpp` | NEW (M11 interface header only) |
| `engine/include/hydragen/layer_schedule.hpp` | NEW (M12 header-only) |
| `engine/cmake/hydragen_v2.cmake` | 2 new .cpp registered (hydragen_v2_core target only) |
| `engine/src/hydragen/hydragen_v2_core_test.cpp` | `[m10 arch_adapter]` + `[m12 layer_schedule]` units |
| `docs/reports/report-m10-scaffold.md` | this report |

FORBIDDEN files: zero touched (W2-Audit grep below). READ-ONLY references used for the field map:
`engine/include/strata/core/geometry.hpp`, `engine/include/hydragen/paged_kv.hpp`,
`engine/src/hydragen/paged_kv.cpp`, `engine/include/strata/artifact/model_family.hpp`,
`engine/include/strata/core/family_layout.hpp`, `engine/include/strata/artifact/gguf_reader.hpp`,
`engine/src/hydragen/bulk_prefill.cpp`, `engine/src/hydragen/composition.cpp`, `engine/src/qwen35/q36_engine.cu`,
`engine/include/strata/core/geometries/*.hpp`.

## 2. PRE-CODE VERIFICATION — the ACTUAL field map (written before any code)

### 2.1 `strata::core::ModelGeometry` — every field as it exists (geometry.hpp:23-68)

| ModelGeometry field (line) | GGUF key | -> RuntimeGeometry field |
|---|---|---|
| `n_embd` (:24) | embedding_length | `n_embd` |
| `n_layers` (:25) | block_count (trunk) | `n_layers` |
| `qsa_interval` (:26) | full_attention_interval | `qsa_interval` (round-trip fidelity field) |
| `n_vocab` (:27) | tokenizer.ggml.tokens length | `vocab_size` (renamed per §456) |
| `rms_eps` (:28) | attention.layer_norm_rms_epsilon | `rms_eps` (fidelity field) |
| `ssm_state_size` (:31) | ssm.state_size | `ssm_state_size` (fidelity field) |
| `ssm_k_heads` (:32) | ssm.group_count | `ssm_k_heads` (fidelity field) |
| `ssm_v_heads` (:33) | ssm.time_step_rank | `ssm_v_heads` (fidelity field) |
| `ssm_d_conv` (:34) | ssm.conv_kernel | `ssm_d_conv` (fidelity field) |
| `ssm_conv_channels` (:35) | derived `2*S*K + S*V` | `ssm_conv_channels` (fidelity field) |
| `ssm_value_dim` (:36) | ssm.inner_size | `ssm_value_dim` (fidelity field) |
| `n_head` (:39) | attention.head_count | `n_head` |
| `n_head_kv` (:40) | attention.head_count_kv | `n_head_kv` |
| `head_dim` (:41) | attention.key_length | `head_dim` |
| `n_rot` (:42) | rope.dimension_count | `n_rot` (fidelity field) |
| `idx_q_heads` (:43) | attention.indexer.head_count | `idx_q_heads` (fidelity field); `has_indexer = idx_q_heads > 0` (has_indexer() :62) |
| `idx_key_dim` (:44) | attention.indexer.key_length | `idx_dim` (renamed per §456) |
| `idx_block` (:45) | attention.compress_ratios entry | `idx_block` |
| `idx_top_k` (:46) | attention.indexer.top_k | `idx_top_k` (fidelity field) |
| `hc` (:49) | hyper_connection.count | `hc` (fidelity field); `has_hc = hc > 0` (has_hyper_connections() :63); `residual_kind = has_hc ? kHyperConnPle : kPreNorm` |
| `hc_lr` (:50) | hyper_connection.low_rank | `hc_lr` (fidelity field) |
| `n_expert` (:53) | expert_count | `n_expert` |
| `n_expert_used` (:54) | expert_used_count | `n_expert_used` |
| `n_ff` (:55) | expert_feed_forward_length | `n_ff` |
| `n_ff_shexp` (:58) | shared expert FFN width | `n_ff_shared` (renamed per §456) |
| `family` (:59) | general.architecture | `arch_family` (ModelFamily::Qwen4Exp->kQwen4Exp, Qwen35Moe->kQwen35Moe, Unknown->kUnknown) |
| `n_mtp_layers` (:60) | nextn_predict_layers | `n_mtp_layers` (fidelity field) |
| `n_qsa_layers()` (:66) | derived `n_layers / qsa_interval` | `n_kv_layers` |
| `n_gdn_layers()` (:67) | derived `n_layers - n_qsa_layers()` | `n_gdn_layers` |
| `is_qsa_layer(g,l)` (:88) | `l % qsa_interval == qsa_interval-1` | `layer_attn[l]` = kQsa/kGdn (qwen4exp), kGqa/kGdn (qwen35moe), kGqa (pure-attention, `qsa_interval==1`) |

Every §456-named contract field maps to an existing ModelGeometry field or a documented derivation —
**no contract-named field is missing, no hard stop**. `vocab_size`, `n_ff_shared`, `idx_dim`, `n_kv_layers`
are §456 names for `n_vocab`, `n_ff_shexp`, `idx_key_dim`, `n_qsa_layers()`.

`gdn_state_floats_per_layer` / `gdn_conv_floats_per_layer` / `ple_bytes` are DERIVED (the same formulas the
shipped pools use, §2.3 below): `ssm_state_size*ssm_v_heads*ssm_state_size`, `ssm_conv_channels*(ssm_d_conv-1)`,
and the PLE window formula.

**Documented extension (deviation 1):** RuntimeGeometry additionally carries the raw fidelity fields
(`qsa_interval`, `ssm_state_size`, `ssm_k_heads`, `ssm_v_heads`, `ssm_d_conv`, `ssm_conv_channels`,
`ssm_value_dim`, `hc`, `hc_lr`, `idx_q_heads`, `idx_top_k`, `n_rot`, `n_mtp_layers`, `rms_eps`) so
`to_model_geometry()` is a LOSSLESS round-trip of `from_model_geometry()`. The §456 list is the required
minimum; without the fidelity fields the round-trip could not rebuild the ssm_* / hc / rope fields the
kernels assert on. `from_model_geometry` -> `to_model_geometry` equality is graded by the unit + probe.

### 2.2 `KvPageGeometry::for_model` — home + exact byte formulas (paged_kv.cpp:29-79; struct paged_kv.hpp:40-60)

Verbatim arithmetic (read-not-edit), with the values it produces on Qwen3.8-Flash-Next
(`kCompiledGeometry` = ModelGeometry defaults, geometry.hpp:24-60):

```
paged_kv.cpp:31  native_granule = g.idx_block > 0 ? g.idx_block : 4                    -> 4
paged_kv.cpp:32  page_tokens <= 0 -> 64
paged_kv.cpp:33  page_tokens % native_granule != 0 -> err
paged_kv.cpp:41  g.qsa_interval <= 0 -> err ("no QSA layers")
paged_kv.cpp:42  n_qsa_layers = g.n_layers / g.qsa_interval                            -> 48/4 = 12
paged_kv.cpp:43  kv_cells = g.n_head_kv * g.head_dim                                   -> 2*256 = 512
paged_kv.cpp:44  kv_codes_bytes = page_tokens * kv_cells * 2                           -> 64*512*2 = 65,536
paged_kv.cpp:45  kv_scale_bytes = page_tokens * (kv_cells * 2 / 64) * 2                -> 64*16*2 = 2,048
paged_kv.cpp:46  idx_cells = g.idx_key_dim                                             -> 128
paged_kv.cpp:47  idx_key_bytes = (page_tokens / native_granule) * idx_cells * 2        -> 16*128*2 = 4,096
paged_kv.cpp:48  page_bytes = kv_codes + kv_scale + idx_key                            -> 71,680
paged_kv.cpp:49-56  page_bytes > G (VMM granularity, 2 MiB) -> err                     -> 71,680 <= 2,097,152 OK
paged_kv.cpp:59-63  comp strides: K/V = page_tokens*kv_cells = 32,768; KS/VS = page_tokens*(kv_cells/64)*2 = 1,024;
                    Idx = idx_key_bytes = 4,096
paged_kv.cpp:65-77  every stride must divide G exactly                                -> 2,097,152 % {32768,1024,4096} = 0 OK
paged_kv.hpp:58  bytes_per_token_all_layers = n_qsa_layers * page_bytes / page_tokens  -> 12*71,680/64 = 13,440 B/token
```

`KvPageSpec` reproduces every line above byte-for-byte. The only difference: the reference queries
`VramPool::granularity()` (CUDA driver, vram_pool.cpp:12 -> vmm_granularity()); the spec uses the constant
`kVmmChunkBytes = 2 MiB` (strata/core/vmm.hpp:3 "chunks of the device's granularity (2 MiB)") so the check is
pure CPU. `vmm_2mib_aligned()` re-runs the paged_kv.cpp:65-77 divide law from the stored fields
(K/V stride = `kv_codes_bytes/2`, scale stride = `kv_scale_bytes/2`, idx stride = `idx_key_bytes`).
For `has_indexer == false` (qwen35moe): `idx_key_bytes = 0` (the reference always adds the indexer term because
every qwen4exp model has one; §456 requires `idx_key_bytes == 0` for dense-GQA MoEs — the spec gates on
`has_indexer`, which for qwen4exp is always true, so the Flash-Next byte-for-byte match is unaffected).

### 2.3 `StreamStateBytes::for_model` — home + exact byte formulas (paged_kv.cpp:472-490; struct paged_kv.hpp:217-229)

```
paged_kv.cpp:474  n_gdn_layers = n_layers - n_layers/qsa_interval                      -> 48-12 = 36
paged_kv.cpp:475  state_floats_per_layer = ssm_state_size*ssm_v_heads*ssm_state_size   -> 128*48*128 = 786,432
paged_kv.cpp:476  conv_floats_per_layer = ssm_conv_channels*(ssm_d_conv-1)             -> 10,240*3 = 30,720
paged_kv.cpp:477  gdn_floats_per_layer = state + conv                                  -> 817,152
paged_kv.cpp:480  esz = gdn_bf16 ? 2 : 4                                               -> 2 (bf16 default, §308)
paged_kv.cpp:482  state_bytes = n_gdn_layers*state_floats*esz                          -> 36*786,432*2 = 56,623,104
paged_kv.cpp:483  conv_bytes = n_gdn_layers*conv_floats*4  (conv stays FP32)           -> 36*30,720*4 = 4,423,680
paged_kv.cpp:484  gdn_bytes = state_bytes + conv_bytes                                 -> 61,046,784
paged_kv.cpp:486  ple_rows = 128
paged_kv.cpp:487  ple_bytes = ple_rows * (hc>0?hc:4) * n_embd * 4                      -> 128*4*2,560*4 = 5,242,880
paged_kv.cpp:488  total = gdn_bytes + ple_bytes                                        -> 66,289,664 B = 63.22 MiB
```

63.22 MiB matches the paged_kv.hpp:216 comment ("a BF16 state costs 63.2 MiB") — the derivation is grounded.

`StreamStateSpec` reproduces every line byte-for-byte on Flash-Next. One documented gate (deviation 2):
the reference's `hc > 0 ? hc : 4` fallback at :487 is unreachable for any model that actually has a PLE
(the PLE window is `hc_dim`-wide embeddings, so PLE exists exactly when `hc > 0`); the spec instead gates
`ple_bytes = has_ple ? 128*hc*n_embd*4 : 0` with `has_ple = has_hc` at derive time. On Flash-Next (`hc = 4`)
the two are identical; the gate is what makes `total_bytes == 0` possible for pure-attention MoEs, which §456
requires and the reference (written for qwen4exp only) cannot express.

### 2.4 Per-layer dense tensor names — sources

qwen4exp dense table (the shipped v2 lookups): GDN layers `attn_qkv.weight`, `attn_gate.weight`, `ssm_out.weight`,
`ssm_alpha.weight`, `ssm_beta.weight`, `ssm_conv1d.weight`, `ssm_norm.weight`, `ssm_dt.bias`, `ssm_a`
(bulk_prefill.cpp:2353-2361); QSA layers `attn_q.weight`, `attn_k.weight`, `attn_v.weight`, `attn_output.weight`,
`indexer.k_proj.weight`, `indexer.q_proj.weight`, `attn_q_norm.weight`, `attn_k_norm.weight`,
`indexer.q_norm.weight`, `indexer.k_norm.weight` (bulk_prefill.cpp:2509-2518); MoE dense `ffn_gate_inp.weight`,
`ffn_gate_inp_shexp.weight`, `ffn_gate_shexp.weight`, `ffn_up_shexp.weight`, `ffn_down_shexp.weight`
(bulk_prefill.cpp:2677, 2696-2699); gated residual `hc_attn_{norm,down,up,inject}.weight`,
`hc_ffn_{norm,down,up,inject}.weight` (bulk_prefill.cpp:1854-1858).

qwen35moe (the q36 loader + the layout table): every layer `attn_norm.weight`, `post_attention_norm.weight`
(pre-norm, family_layout.hpp:179-183, q36_engine.cu:1044-1045), the same 5 MoE-dense names
(q36_engine.cu:1064-1068), GDN layers the same 9 ssm names (q36_engine.cu:1047-1055), attention layers
`attn_q/k/v/output.weight` + `attn_q_norm/attn_k_norm.weight` with NO indexer (q36_engine.cu:1057-1062;
`idx_q_heads = idx_key_dim = 0` forced at family_layout.hpp:66). `required_dense_tensors` mirrors
`family_layout.hpp::layer_tensors` (154-218) MINUS the routed `ffn_{gate,up,down}_exps.weight` (those are
ExpertSource blobs, not dense-table entries).

### 2.5 Reference model shapes used by the probe

- Qwen3.8-Flash-Next: `kCompiledGeometry` (geometries/flash_next.hpp = ModelGeometry defaults).
- Qwen4-35B-A3B: the repo's 35B-A3B-class shape `q4_lite.hpp` — 40 layers (30 GDN + 10 QSA at interval 4),
  n_embd 2048, 16:2 heads, 32 GDN value heads, 256 experts top-8, ff 512, hc_lr 256 (synthetic target,
  header says so; matches §456's "40 = 30 + 10, smaller n_embd/n_ff/n_expert").
- Qwen3.6-35B-A3B: representative shape (the repo carries no published constants — the q36 engine reads every
  dimension from the GGUF): 40 layers at interval 4 (30 GDN + 10 dense-GQA), `hc = hc_lr = 0`,
  `idx_q_heads = idx_key_dim = 0` (forced by family_layout.hpp:65-66), Flash-Next's ssm/head widths
  (model_family.hpp:4 "same Gated-DeltaNet + gated-attention 3:1 layer pattern, the same head dims"),
  n_embd 2048 / 256 experts top-8 / ff 512 (35B-A3B class). Structural assertions only
  (has_indexer=false, idx_key_bytes==0, ple_bytes==0) — no claim about published numbers.
- Pure-attention MoE: `qsa_interval = 1` (every layer full attention -> n_gdn_layers = 0), hc = 0, no indexer.

### 2.6 Remote state at dispatch (git ls-remote, verbatim)

```
fe0012dc1c1fa34a97f7a2a6c7b5294fb2dcf649	refs/heads/feat/m10-arch-adapter-v030-364
fe0012dc1c1fa34a97f7a2a6c7b5294fb2dcf649	refs/heads/feat/m6-v010-release-357
4e00dafc1501df4ba4b5377971babed09cd1949b	refs/heads/feat/m7-decode-v020-362
af06395fc57d9bfe885b3282606c7000f7ceb1e8	refs/heads/hydragen-v2
```

W2-Audit note (deviation 3): the task text expects `feat/m7-decode-v020-362 = 587544f5`; the remote tip is
`4e00dafc` — that is the M7-B push already banked in §457 ("3 commits on 587544f5 ... pushed"), i.e. the task
text is one ledger entry stale. The branch was NOT touched by this worker (final ls-remote in §6 matches this
table). `feat/m6-v010-release-357 = fe0012dc` frozen as specified.

## 3. Deliverables — design record

Commits: `02a23aa6` (report) → `7371ae3b` (scaffold) → `eabab623` (compile fixes + probe PASS) on
`feat/m10-arch-adapter-v030-364`.

1. **arch_adapter.hpp** — `ArchFamily {kUnknown,kQwen4Exp,kQwen35Moe}`; `LayerAttnKind {kGdn,kQsa,kGqa}`;
   `ResidualKind {kPreNorm,kHyperConnPle}`; `RuntimeGeometry` with the full §456 field list,
   `layer_attn`/`layer_attn_kind(l)` (3:1 pattern from `is_qsa_layer`), and a **lossless**
   `from_model_geometry`/`to_model_geometry` round-trip (the unit compares all 27 ModelGeometry fields after a
   round-trip). `KvPageSpec` (`bytes_per_token_all_layers()` = `n_kv_layers*page_bytes/page_tokens`,
   `vmm_2mib_aligned()` grading the paged_kv.cpp:57-77 per-component stride law against the constant 2 MiB
   `VmmChunk` instead of the driver query). `StreamStateSpec` (`has_recurrent_state()`; `total_bytes==0` for
   pure-attention). `IModelArchAdapter` exactly as §456 names them. `ArchAdapterRegistry::create_for_arch/
   create` declared here, **defined in qwen4_exp_adapter.cpp** — the authorized set has no arch_adapter.cpp and
   header-inline definitions created an include-order dependency (deviation 4).
2. **Qwen4ExpAdapter** — arch strings `qwen4exp|qwen3_8_flash_next|qwen4_moe`; KvPageSpec/StreamStateSpec
   arithmetic transcribed line-for-line from paged_kv.cpp:29-48/472-490 with the source line cited at every
   term; `required_dense_tensors` = 5 MoE rows + 8 hc_* rows + 9 GDN rows (22) or +10 QSA rows incl. 4
   `indexer.*` (23), names from bulk_prefill.cpp:2353-2518/2677-2699; routed `ffn_*_exps` deliberately absent
   (ExpertSource storage, not dense rows). Qwen4-35B-A3B (q4_lite shape) derives on the same compiled class.
3. **Qwen35MoeAdapter** — arch strings `qwen35moe|qwen3_6_moe|qwen3moe`; `derive_geometry` enforces the
   family_layout.hpp:65-66 invariants (hc=hc_lr=0, idx_q_heads=idx_key_dim=0) and refuses a GGUF that carries
   them; `kPreNorm`, `has_ple=false` (PLE exists exactly when HC runs), full-attention layers are `kGqa`;
   `idx_key_bytes=0`, `ple_bytes=0`; `qsa_interval==1` -> `n_gdn_layers=0` -> `total_bytes=0`; dense names from
   family_layout.hpp:131-210 + q36_engine.cu:1044-1068 (16 GDN / 13 GQA rows, pre-norm `attn_norm.weight`
   instead of `hc_*`, no `indexer.*`).
4. **drafter_adapter.hpp** (M11, interface only) — `TapSpec` (empty `layers` == token-only drafter),
   `SpecCensus`, `IDrafterAdapter` (open / bind_stream / unbind_stream / on_prefill_taps / draft_launch /
   draft_finish / on_commit_rollback / census — device handles are opaque `void*`, zero CUDA types in the
   header), `ISpecScheduler` + `SpecLatencyTelemetry` (admission + draft width from per-T latency telemetry).
   Lifecycle names follow the design doc §2 (Dflash2Drafter's existing launch/finish/commit/census shape).
5. **layer_schedule.hpp** (M12, header-only) — `ILayerSchedule` (n_visits / n_phys_layers / weight_layer /
   visit_count / validate); `LinearLayerSchedule` identity default; `LoopedCoreSchedule` arbitrary repeat
   segments, **pass-major** within a segment (each loop pass runs contiguously so the pass-p recurrent state
   advances in one run); `validate()` rejects n_phys<=0, empty/out-of-range segments, repeats<1, and any
   physical layer no segment visits. Out-of-range queries return -1/0, never a wrong layer.
6. **hydragen_v2.cmake** — both adapter .cpp appended to the `_hg_extra` list of the hydragen core target only.
7. **hydragen_v2_core_test.cpp** — `[m10 arch_adapter]` + `[m12 layer_schedule]` registered in `unit_tests()`
   (pure CPU; the shipped `--unit` binary is NOT run per the zero-GPU law — the probe below runs the verbatim
   extraction instead).

## 4. W1-Rel — clean Release+AVX2 build in build-m10-win-rel — PASS

Recipe (§452, verbatim; vcvars64 MSVC 14.44.35207 + CUDA 13.5 nvcc + CMake 4.4.3 + Ninja 1.13.2, matching the
frozen build-m6-win-rel cache):

```
cmake -S C:/DevOps/HydraGen/m10/engine -B C:/DevOps/HydraGen/build-m10-win-rel -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_AVX=ON -DGGML_AVX2=ON -DSTRATA_WERROR=OFF -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_ENABLE_CUDA=ON -DHYDRAGEN_V2_KERNELS=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build ... --target hydragen_v2_serve hydragen_v2_core_test
```

Results (logs: scratch m10_w1rel_configure.log / m10_w1rel_build.log):

- 152/152 edges, both exes linked; `: error|fatal error` grep: **0**.
- Zero warnings across HydraGen-owned sources — the M6-Win4 gate grep verbatim:
  `grep -cE "engine[/\\](src|include)[/\\]hydragen[/\\][^ ]+ ?(\([0-9]+(,[0-9]+)?\))? ?: warning" m10_w1rel_build.log`
  -> **0** (covers the two new adapter TUs at edges [119/152] and [120/152] and the test TU at [140/152]).
- Total `warning C` lines: **433** — identical to M6-Win4's 433, all out of scope (nvcc cudafe stubs +
  strata/kernels headers + strata core/prefill sources; the §440 inventory class is unchanged).
- `dumpbin /dependents`, both exes: zero `strata_engine`, zero `nvcuda` (grep -ci -> 0/0). Dependent list is
  cublas64_13.dll + KERNEL32/ADVAPI32/MSVCP140/VCRUNTIME140(_1) + api-ms-win-crt-* — same shape as the frozen
  M6 exes.
- Artifacts (build-m10-win-rel, 2026-12-17 03:03 local):
  - `hydragen_v2_serve.exe` 54,377,984 B SHA256 `724c0e0441415a1e48ff221026594660ea2a9e03df40ae8b9f4581bf845e5af8`
  - `hydragen_v2_core_test.exe` 54,779,904 B SHA256 `091e60f5f7bd181143788886d0657d0738fe3f4b1f7869a472cb59e8b43a9e25`
- The built binaries were NOT executed (zero-GPU law); verification is the §5 probe.

## 5. Zero-CUDA pure-CPU probe — PASS (0 failures)

Method (§447/§450 verbatim-extraction precedent): `m10_probe.cpp` = the `[m10 arch_adapter]` +
`[m12 layer_schedule]` bodies extracted **unedited** from `hydragen_v2_core_test.cpp` (lines 1950-2246 at
`eabab623`) + CHECK/OK macros + main. Compiled with plain MSVC (`cl /W4 /EHsc /std:c++17`, vcvars64,
MSVC 14.44.35207) against the **shipped** headers and the **shipped** `qwen4_exp_adapter.cpp` /
`qwen35_moe_adapter.cpp` TUs compiled and linked as-is. Zero CUDA: no `cuda_runtime` include, no CUDA library
on the link line, no GPU touched, no the Linux RTX 3080 Ti 12 GB test host/:8080 contact. The reference formulas inside the bodies are the
verbatim paged_kv.cpp:29-48/472-490 transcriptions (the shipped `KvPageGeometry::for_model` is not *called* —
its `VramPool::granularity()` query reaches the CUDA driver, vram_pool.cpp:12).

Verbatim output:

```
== m10 zero-CUDA probe (verbatim extraction, plain MSVC /W4) ==
[m10 arch_adapter]
  ok  Flash-Next: kv_page_spec == KvPageGeometry::for_model and stream_state_spec == StreamStateBytes::for_model byte-for-byte (pages 32/64/128, bf16+fp32); round-trip lossless
  ok  Qwen4-35B-A3B (40 = 30 + 10) derives cleanly on the same compiled Qwen4ExpAdapter
  ok  qwen35moe: pre-norm + dense GQA (idx_key_bytes 0, ple 0), pure-attention total 0, shipped tensor names
  ok  registry: 6 known arch strings + 2 families resolve; unknown name/family -> nullptr
[m12 layer_schedule]
  ok  linear identity + looped 0..5,(6..17)x3,18..23 -> 48 visits/24 layers, pass-major table, invalid segments rejected
probe: PASS (0 failures)
```

Gate numbers asserted by the probe (all from the §2.2/§2.3 derivations, not from memory):
Flash-Next page 65,536/2,048/4,096 = 71,680 B, 13,440 B/token, 2 MiB stride law holds; BF16 stream state
56,623,104 + 4,423,680 = 61,046,784 + 5,242,880 = 66,289,664 B; Qwen4-35B-A3B 71,680 B/page over 10 layers
(11,200 B/token), 38,600,704 B state; Qwen3.6-35B-A3B idx 0 / 67,584 B / 10 layers / 10,560 B/token,
ple 0 / 30 GDN / 50,872,320 B; pure-attention total 0; looped schedule 48 visits / 24 phys,
visit_count(6..17)==3, pass-major table, 5 invalid-segment classes rejected.

Probe compile history (deviation 5, self-caught): first build failed MSVC with the header-inline registry
(include-order) and `vmm_2mib_aligned()` refusing `idx_key_bytes==0` pages; fixed in `eabab623` — the indexer
component is graded only when the family has one (the shipped for_model always grades kCompIdx because the
shipped pool is qwen4exp-only; qwen35moe has no such component to address). K/V/scale stride law unchanged.

## 6. W2-Audit

- `git ls-remote` (after all pushes): `feat/m6-v010-release-357 = fe0012dc...` frozen,
  `feat/m7-decode-v020-362 = 4e00dafc...` untouched (see deviation 3 re the task text's 587544f5).
- `git diff --name-only fe0012dc..HEAD`: exactly the 10 authorized files (report, cmake, 5 headers, 2 adapter
  .cpp, test .cpp). Forbidden-path grep (composition|bulk_prefill|hydragen_v2_serve.cpp|model_core|paged_kv|
  vram_pool|state_io|basin_kv|kernels/|server.py|drafting.py|CHANGES.md): **0** hits.
- Zero-tax posture: the adapters are linked into hydragen_v2_core but called only from the two new units and
  the registry; no shipped serve/composition/kernels path references them.
- (W1-Rel log grep + dumpbin + SHA256s appended after §4 completes.)

## 7. Deviations from the task text (all disclosed)

1. **Registry definitions live in qwen4_exp_adapter.cpp**, not header-inline: the authorized file set has no
   arch_adapter.cpp, and inline definitions at the tail of arch_adapter.hpp created an include-order
   dependency that MSVC rejected when a TU included an adapter header first. The registry is *declared* in
   arch_adapter.hpp exactly as §456 names it; hydragen_v2.cmake always links both adapter TUs into the same
   target, so no consumer can miss the symbols.
2. **`vmm_2mib_aligned()` skips the indexer component when `has_indexer == false`**: the shipped
   `KvPageGeometry::for_model` grades `kCompIdx` unconditionally (paged_kv.cpp:64-72) because the shipped pool
   is qwen4exp-only; a qwen35moe page has no indexer component (idx_key_bytes 0), and grading a 0-byte stride
   would refuse every qwen35moe page — contradicting §456's own "idx_key_bytes==0" requirement. K/V/scale
   stride grading is byte-identical to the shipped law.
3. **`feat/m7-decode-v020-362` remote tip is `4e00dafc`, not the task text's `587544f5`** (§457 banked the
   M7-B push already; task text one ledger entry stale). Branch untouched either way — §2.6 + §6 ls-remote.
4. **Qwen3.6-35B-A3B shape is representative, not published**: the repo carries no constants for it (the q36
   engine reads every dimension from the GGUF). The probe asserts structure (idx 0, ple 0, GDN split), never
   claims published numbers (§2.5).
5. **Probe extraction range is lines 1950-2246 at `eabab623`** (the two unit bodies verbatim); the shipped
   `--unit` binary was NOT run (zero-GPU law) — the probe is its pure-CPU section, compiled standalone.
