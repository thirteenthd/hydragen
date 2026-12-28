# [Engine] v0.4.0 M14 Lane 2 — the quantized KV page reaches the runtime

Branch `feat/v040-m14-l2-runtime-and-tests`, worktree `v040-m14-l2`, base commit `7d875cf0` (M14 Lane 1: the
`KvFormat` enum, the plane-layout law, the split pool fields, the split append writers and the split attention kernel
instantiations). Lane 2 wires what Lane 1 landed into the three places that actually run a page — the serve boot, the
composition hook's window path and the bulk prefill pass — fixes the inverse-Hadamard gap the K8V4 posture would have
walked into, and adds the geometry pins plus a source-text contract suite.

**This lane was not built and not run on hardware.** Phase 1 is source wiring plus the Python source-text suites.
Everything below is either a line that is in the tree (with the line number it occupies now) or an arithmetic
statement read out of the tree's own formulas, which the contract suite pins but nothing on a GPU confirmed. Nothing
here is a measurement.

## The fence, and what it cost

Seven files, five of them pre-existing:

| File | Added | Removed | What changed |
| --- | --- | --- | --- |
| `engine/include/hydragen/composition.hpp` | 9 | 0 | one new `Config` field, `KvFormat kv_format` (line 174), plus its doc comment |
| `engine/src/hydragen/composition.cpp` | 64 | 5 | posture binding, posture-mismatch refusal, split pool selection, split append dispatch, the inverse-Hadamard fix |
| `engine/src/hydragen/bulk_prefill.cpp` | 45 | 6 | the same pool selection and split append on the bulk path, the same inverse-Hadamard fix |
| `engine/src/hydragen/hydragen_serve.cpp` | 105 | 1 | `--kv` / `HG_KV_FORMAT` resolution, the boot echo, the drafter refusal, the 4-arg `kv_page_spec` call |
| `engine/src/hydragen/hydragen_v2_core_test.cpp` | 311 | 0 | the `[m14 quantized_kv]` section (4675-4982) and its registration (13013) |
| `engine/serve/test_v040_m14_quantized_kv.py` | 511 | 0 | new: 19 contract tests over the seven files above and the Lane 1 files they lean on |
| `docs/reports/report-m14-quantized-kv.md` | this file | 0 | new: this report |

The commit is the only commit on the branch; the pushed SHA is the branch tip and is carried in the lane's hand-off
message (a commit cannot contain its own SHA).

## How the posture is chosen

The format is resolved once at start-up and then travels as data, never as a re-read environment variable:

1. `Options::kv` (`hydragen_serve.cpp:224`) carries `--kv`; `--kv` is in `takes_value()` (269) and is handled in
   `parse_args` (318-324), where an unrecognised name is refused exactly like every other malformed flag value
   (exit 2). `parse_kv_format_name` (243-248) wraps the adapter's own name table (`arch_adapter.hpp:228-236`:
   `int8`/`k8v8`/`q8_0`/`q8`, `k8v4`/`hybrid`, `q4`/`q4_0`/`k4v4`), so serve adds no second dialect.
2. `resolve_kv_format` (258-266) applies the precedence `--kv` > `HG_KV_FORMAT` > the shipped INT8 page, and returns
   false with the accepted names listed for anything else.
3. The env fallback is resolved in `main()` **before** the model load (`6546-6558`, ahead of `E.mc.open` at 6559), so a
   format the boot cannot run costs no VRAM and leaves no half-open engine. A bad `HG_KV_FORMAT` exits 2. Nothing in
   serve ever assigns `E.kv_format` a second time — there is no path that quietly ends up on INT8.
4. The page is carved from the resolved format: `arch_adapter->kv_page_spec(E.rg, 64, E.kv_format, E.err)`
   (`6720`), `kv_spec.n_kv_layers = n_qsa_visits` (6722), `KvPageGeometry::from_spec` (6723). With the default posture
   this is the same page the shipped 3-arg call produced.
5. The boot always prints the posture (`6728-6734`): requested name, resolved format, `page_tokens`, `page_bytes`,
   `bytes_per_token`, `pages_per_chunk` and the four component per-chunk counts. A receipt that does not name its KV
   format is not a receipt.
6. `hc.kv_format = E.kv_format` (6871) hands the same value to the hook. `bind_stream`
   (`composition.cpp:1093-1098`) refuses a hook whose `cfg_.kv_format` disagrees with the pool it is being bound to
   (`free_stream(c)`, `return false`) — the pool geometry is the authority, and a mismatch is a wiring bug, not a
   preference.

`CompositionHook::Config::kv_format` (`composition.hpp:174`) is the only new field anywhere in this lane. No field was
added to `strata::core::QsaState`: the posture is expressed with the flags that already exist, in `bind_stream`
(`composition.cpp:1108-1114`):

| `--kv` | `st.kv_int8` | `st.kv_hybrid` | `st.kv_q4` | `st.kv_rot` | plane binds (1111-1114) |
| --- | --- | --- | --- | --- | --- |
| `int8` (default) | true | false | false | false | `k_q`/`v_q` + `k_scale`/`v_scale` |
| `k8v4` | true | true | false | false | `k_q`/`v_q` + `k_scale`/`v_scale` |
| `q4` | true | false | true | true | `k_q`/`v_q` + `k_scale`/`v_scale` |

## What runs differently, and what runs identically

Pool selection keys on `kv_->geometry().kv_format` — the pool, not the request — and does it in both lanes that build
a `QsaAttnPools`: `composition.cpp:3736-3759` (the window path) and `bulk_prefill.cpp:2736-2759` (the bulk path, and
through it `staged_attn_pools` at 3395). The split arms come first (3749-3752 / 2748-2751), and set
`p.kv_q4_split = 3` for Q4 and `= 2` for K8V4 (`QsaAttnPools::kv_q4_split`, `qsa_decode_attn.hpp:61`); `k_q4` and
`v_q4` stay unset for a split posture, because in these pages `k_q`/`v_q` *are* the quantized codes. The packed arms
(3753-3756 / 2752-2755) are unchanged and still reachable.

The append dispatch is the same shape in both paths:

| Path | Split K8V4 | Split Q4_0 | INT8 (shipped) |
| --- | --- | --- | --- |
| window (`composition.cpp:3764-3782`) | `kv_append_k8v4_split_step` 3770-3773 | `kv_append_q4_split_step` 3774-3777 | `kv_append_q8_step` 3779-3781, `&sx.host` |
| bulk (`bulk_prefill.cpp:3304-3330`) | `kv_append_k8v4_split_steps` 3314-3318 | `kv_append_q4_split_steps` 3319-3323 | `kv_append_q8_steps` 3325-3328, `&sx.host` |

Split appends pass **no host mirror**: `KvSplitHostPools` (`kv_q4.hpp:90-133`) stays the documented `nullptr` default,
because `bind_stream` binds `st.host` empty for these postures and KV streaming is refused for any `kv_mode != 0`
(`composition.cpp:3763`, `bulk_prefill.cpp:2986`). The shipped INT8 arm keeps its `&sx.host` argument untouched.
BasinKV (`composition.cpp:2825-2835`) needed no format arm at all: it spills the pool's four component planes verbatim
and moves `geo_.comp_stride` bytes per page, which is the pool's own geometry whatever the format.

**Byte identity with the shipped page.** With `--kv` unset the engine must be bit-for-bit what it was at `7d875cf0`.
The lane keeps that by construction, and the contract suite pins each of these:

- `st.kv_int8 = true` is set first in every posture, and the `kInt8` arm sets no other flag.
- Every shipped `kv_append_q8_step` / `kv_append_q8_steps` call survives as the `else` of the new arms.
- The packed pool arms stay reachable and unedited.
- `graph_shape()` (`composition.cpp:1895-1920`) gained **no** term: the KV loop is still the four flags
  (`kv_rot`, `kv_hybrid`, `kv_q4`, `kv_int8`, lines 1912-1915) plus the pre-existing `st.kv_mode` mix (1916). Adding a
  format term would move every graph key and invalidate the shipped graph caches.
- The 3-arg `kv_page_spec` bodies in both adapters are untouched, so an INT8 page is the same struct with the same
  numbers, and `KvPageGeometry::from_spec` answers the `eff_*` accessors with the shipped half-of-each-total law for it
  (`paged_kv.cpp:110`, 124-131).

## The inverse-Hadamard gap

`kv_q4.hpp:81-84` states the contract: K8V4 leaves K unrotated INT8, quantizes **rotated** V, and "the caller only
rotates the output back (`layer.cpp st.kv_rot || st.kv_hybrid`)". Both v2-core lanes rotated V for the hybrid posture
(`composition.cpp:3692`, `bulk_prefill.cpp:3301`) but applied the inverse only under `kv_rot`
(`composition.cpp:3699` region, `bulk_prefill.cpp:3298`). That is consistent for the packed K4V4 posture — where the
same flag also rotates Q — and wrong for any lane that sets `kv_hybrid` without `kv_rot`. Pre-M14 no shipped posture
did that (this lane's `bind_stream` used to set `kv_int8` alone), so no shipped receipt carries the bug; the K8V4
posture wired here would be the first to hit it.

The fix is the condition the header names, in both lanes:

- `composition.cpp:3817`: `if (st0.kv_rot || st0.kv_hybrid) sk::fwht256_inplace_cuda(attn_, ...)`
- `bulk_prefill.cpp:3444`: `if (sx0.kv_rot || sx0.kv_hybrid) sk::fwht256_inplace_cuda(p.attn, n * NH, ...)`

The stored-row rotation is the other half of the same law and is unchanged: K4V4 rotates K and V
(`composition.cpp:3688-3693`, `bulk_prefill.cpp:3298-3300`), K8V4 rotates V only (3692 / 3301-3302), INT8 rotates
nothing. Q rotation stays `kv_rot`-only (`composition.cpp:3706`, `bulk_prefill.cpp:3370`) — the attention query must be
in the same basis as the K plane, and the K plane is rotated only in the packed posture. INT8 sets neither flag and
therefore stays out of both terms, which is how it stayed byte-identical.

## Posture table and the kernel contract the split arms must satisfy

| Format | `kv_q4_split` | decode `KV_MODE` (`qsa_decode_attn.cu:1090-1094`) | prompt `KV_MODE` (`qsa_prompt_attn.cu:96`) | whole-group component (`paged_kv.cpp:132-153`) |
| --- | --- | --- | --- | --- |
| INT8 (packed) | 0 | the shipped `st.kv_q4`-keyed branches | the shipped branches | K + V |
| K8V4 (split) | 2 | 5 | 6 | K (V rides the fractional refcount: its plane is half its K plane, so 128 V slots fit one 2 MiB chunk while the group stays 64) |
| Q4_0 (split) | 3 | 4 | 5 | K + V, at a group of 128 slots |

`split_posture_complete()` (`qsa_decode_attn.cu:1098-1102`) and the prompt guard
(`qsa_prompt_attn.cu:2696-2703`, `STRATA_PA_SPLIT`) refuse an incomplete pool, so a `QsaAttnPools` with
`kv_q4_split != 0` and any of `k_q`/`v_q`/`k_scale`/`v_scale` missing cannot reach a kernel.

## The byte ledger

These are read out of the tree's formulas (`arch_adapter.hpp:289-334`, `qwen4_exp_adapter.cpp:105-181`,
`qwen35_moe_adapter.cpp`, `kv_plane_layout` at `arch_adapter.hpp:241-281`) and pinned by the C++ section
`[m14 quantized_kv]`. They are static analysis, not measurement — no page was carved, and no GPU was involved.

Qwen3.8-Flash-Next shape (12 paged layers, `kv_cells` 512, indexer rows co-paged at 4,096 B):

| Format | K codes | V codes | K scale | V scale | page | B/token | B per cell per page |
| --- | --- | --- | --- | --- | --- | --- | --- |
| INT8 | 32,768 | 32,768 | 1,024 | 1,024 | 71,680 | 13,440 | 1,056 |
| K8V4 | 32,768 | 16,384 | 1,024 | 2,048 | 56,320 | 10,560 | 816 |
| Q4_0 | 16,384 | 16,384 | 2,048 | 2,048 | 40,960 | 7,680 | 576 |

Qwen3.6-35B-A3B shape (40 layers at interval 4 → 10 paged GQA layers, no indexer, no PLE):

| Format | K codes | V codes | K scale | V scale | page | B/token |
| --- | --- | --- | --- | --- | --- | --- |
| INT8 | 32,768 | 32,768 | 1,024 | 1,024 | 67,584 | 10,560 |
| K8V4 | 32,768 | 16,384 | 1,024 | 2,048 | 52,224 | 8,160 |
| Q4_0 | 16,384 | 16,384 | 2,048 | 2,048 | 36,864 | 5,760 |

Every one of these satisfies the 2 MiB law both ways: the page fits one physical chunk and each component stride
divides the chunk exactly (`vmm_2mib_aligned()`, `arch_adapter.hpp:321-333`). A 128-token Q4_0 page is 81,920 B and
still aligns; a 66-token page is refused because it is not a multiple of the native granule.

## Refusals this lane added

1. **Unknown `--kv` name** — `parse_args` (`hydragen_serve.cpp:318-324`), exit 2, with the accepted names in the
   message. Same path every other malformed flag value takes.
2. **Unknown `HG_KV_FORMAT`** — `resolve_kv_format` called from `main()` before the model load (6550-6553), exit 2,
   same accepted list. There is no silent downgrade: nothing in serve re-assigns `E.kv_format`.
3. **Adapter with no quantized arm** — the base 4-arg `kv_page_spec` (`arch_adapter.hpp:380-384`) refuses any format
   but INT8 with a message that names the format and the adapter, and returns an **empty** spec so a caller that
   ignored `err` cannot mistake it for a carvable page. Serve exits 3 on it (6721).
4. **Quantized page on a head width the kernels are not compiled at** — `head_dim != 256` refuses K8V4 and Q4_0
   (`qwen4_exp_adapter.cpp:156-160`, `qwen35_moe_adapter.cpp:150-154`) while the INT8 door stays open (a `head_dim`
   128 INT8 page still carves at 37,888 B). `kv_plane_layout` also refuses `kv_cells` that the 64- and 32-value scale
   groups do not divide (`kv_cells` 520 is refused for K8V4 and Q4_0, stays carvable for INT8) and refuses
   `kv_cells` 0 and `page_tokens` 0.
5. **Hook asking for a format the pool was not carved as** — `bind_stream` (`composition.cpp:1093-1098`) frees the
   stream and refuses the bind.
6. **Split format together with speculative decode** — `hydragen_serve.cpp:6603-6610`, exit 3, before the drafter is
   created (6611) and inside the same `draft_req` branch, so it also refuses `--drafter auto` on an MTP model (which
   resolves to `ngram` at 6591) and any named drafter. The draft layer keeps its own dense FP16 K/V ring
   (`mtp_adapter.cpp:1911 kv_append_step` on `uint16_t` pools) and its own `QsaAttnPools` with only `k_pool`/`v_pool`
   set (`mtp_adapter.cpp:1946`), and never names a split posture. Nothing in Phase 1 measured a spec window whose
   target pages are nibbles, so the gate is deliberately conservative: INT8 (every shipped drafting receipt) takes
   none of these branches, and a split page with drafting must be refused rather than run unmeasured.
7. **KV streaming with any of these postures** — the pre-existing `kv_mode != 0` refusals
   (`composition.cpp:3763`, `bulk_prefill.cpp:2986`) now cover the split pages, which is why no host mirror is owed.

## `QsaAttnPools` / `kv_append_*` consumers outside the fence

Enumerated rather than edited, per the lane's fence. The split fields only exist in a spec the kernels read
(`kv_q4_split` appears in `composition.hpp`, `composition.cpp`, `bulk_prefill.cpp`, `hydragen_serve.cpp`,
`kv_q4.hpp`, `qsa_decode_attn.hpp`, `qsa_decode_attn.cu`, `qsa_prompt_attn.cu`); everything below keeps the packed
arm it already had, and none of it can reach a split page because none of it is fed by `CompositionHook`'s pools:

| Consumer | Site | Why it is untouched |
| --- | --- | --- |
| `engine/src/core/layer.cpp` | `qsa_attn_pools()` 1843-1844, used at 2110; appends 2061, 2072 | the llama.cpp-lineage core path: `st.kv_int8` / packed `kv_append_step` on `k_pool`/`v_pool`, driven by `QsaState` flags this lane did not extend |
| `engine/src/core/mtp.cpp` | `kv_append_q8_steps` 1147, `kv_append_q8_step` 1155, `kv_append_step` 1158, pools 1210 | the core MTP path, not the v2-core hook |
| `engine/src/core/verify.cpp` | 2008, 2016, 2020, 2029, 2037, 2040; pools 2068, 2125, 2145 | the verify/replay path, which re-derives its own INT8 pools |
| `engine/src/prefill/prefill.cpp` | `pools_of()` 1699-1700, used 5205, 8727 | the legacy staged prefill, host-pool fed |
| `engine/src/hydragen/mtp_adapter.cpp` | `kv_append_step` 1911, `QsaAttnPools` 1946 | the drafter's dense FP16 ring; the reason refusal 6 exists |
| `engine/src/kernels/cuda/qsa.cu` | `kv_append_step` 643, its own call 771 | the packed writer's definition and its self-test call |
| `engine/src/kernels/*_parity.cpp`, `engine/src/prefill/kv_host_dma_parity.cpp` | parity/bench harnesses | pinned to the postures they were written against |
| `engine/sycl/**` mirrors, `engine/metal/src/engine/stubs*.cpp` | same names, mirrored or stubbed | other backends: Lane 2 is the CUDA/v2-core path |

## Verification

### Run and passing (Python source-text suites, Windows)

Each command ran from the worktree root. The `Ran …` line is quoted without its seconds field, because that field is
the run's own wall clock and is not a stable number to hand to the next lane; the counts, the `OK` and the exit codes
are what the runs printed.

| Command | Printed result |
| --- | --- |
| `python engine/serve/test_v040_m14_quantized_kv.py` | `Ran 19 tests` / `OK`, exit 0 |
| `python engine/serve/test_v040_m13_interleave.py` | `Ran 13 tests` / `OK`, exit 0 |
| `python engine/serve/test_m10_direct_gguf.py` | `Ran 4 tests` / `OK`, exit 0 |
| `python engine/serve/test_m11_spec_adapter.py` | `Ran 3 tests` / `OK`, exit 0 |
| `python engine/serve/test_m12_loop_lora.py` | `Ran 5 tests` / `OK`, exit 0 |

44 tests, all OK. The M14 suite is the source-text contract for this lane: the name table lives in the adapter and
serve adds no dialect; `--kv` is read in `parse_args` and a bad name exits there; the precedence is flag → env →
shipped page and the resolution happens before the model load and the pool carve; the posture table maps onto the
existing flags; the hook's format must match the pool's geometry; both lanes' pool arms key on the pool geometry with
`kv_q4_split` 2/3 and leave `k_q4`/`v_q4` unset; the append dispatch names the split writers and keeps the shipped
`else`; BasinKV gained no format arm; `graph_shape()` gained no term; the inverse-Hadamard condition is
`kv_rot || kv_hybrid` in both paths while Q rotation stays `kv_rot`-only; the geometry `from_spec` law and the
adapters' refusals; and the lane's own hygiene law.

The hygiene test is deliberately **diff-scoped**: it scans the lines this lane added (`git diff -U0 7d875cf0`) plus the
two files the lane creates. It is not a whole-file scan, because the bodies of the five tracked files already name the
certified stage hosts in text every shipped receipt carries (`composition.hpp`'s CPU-fleet comment at 79-92, the core
test's pack paths), and Lane 2 neither owns nor rewrites that text. The forbidden tokens are spelled in pieces inside
the suite so the suite does not contain the strings it grades. A scratch-dir cross-check of the same rule, over the
534 added lines of the lane diff and the lane's two new files, printed `CJK_HITS=0` / `HOST_TOKEN_HITS=0` / `RC=0`.
There is no repo hygiene script to run: `git ls-files tools/` yields only `build_changes.py`, `gate1_run.sh`,
`logits_compare.py`, `package_release.py`, so none is counted.

### Not run

- No build, no CMake, no ctest, no CUDA run, no serve boot. Phase 1's rule.
- `hydragen_v2_core_test.cpp`'s `[m14 quantized_kv]` section (4675-4982, registered at 13013) is source-complete but
  **was not compiled or executed**: the ledger tables, the group law (group 64 for INT8 and K8V4, 128 for Q4_0, whole-
  group K+V / K / K+V, zero components under the group threshold) and the refusals are pins the Phase 2 build will
  actually run.
- No GPU receipt for any split posture: no append correctness check against an FP16 reference, no `qsa_decode_attn` /
  `qsa_prompt_attn` split-mode run, no graph capture of the split append, no tokens/second or VRAM measurement, no
  byte-identity diff of an INT8 boot against `7d875cf0`. Every claim about what a split page costs is static analysis
  read from the tree's formulas.

## Where the kickoff's numbers disagreed with the tree

| Kickoff said | The tree says |
| --- | --- |
| 3.6-35B-A3B K8V4 is `8,320 B/token` | `8,160 B/token`: 52,224 B/page × 10 / 64. The kickoff's figure is 1,024 B/page too high, i.e. one V-scale plane counted twice. The unit section pins the tree's number, with that disagreement written into the comment at `hydragen_v2_core_test.cpp:4873-4877`. |
| `kv_spec.n_kv_layers = n_qsa_visits` at serve 6724 | 6722 (the 4-arg `kv_page_spec` call is 6720, `from_spec` 6723) |
| the boot echo at serve 6728-6729 | the `fprintf` spans 6728-6734 and the `fflush` is 6735 |
| the resolve block at serve 6546-6555 | 6546-6558: the refusal is 6550-6553, the requested-name echo 6554-6557 |
| the `graph_shape` KV loop at 1911-1915 | 1911-1916: the four flag mixes are 1912-1915 and the **pre-existing** `mix((uint64_t) st.kv_mode)` is 1916 |
| the bulk batched append at 3303-3331 | 3304-3330 (the rotation that feeds it is 3298-3303, the `kv_append_q8_steps` else arm is 3325-3328); the bulk `attn_pools` lambda is 2736-2759 |
| the unit section ending at 4985 | the section body ends at 4982 and the closing brace at 4983; 4985 is the next section's header (`[m12 layer_schedule]`) |
| `basin_pools` verified "at 2825" | confirmed as stated (`composition.cpp:2825`), with the four plane binds at 2826-2835 |

## Left for Phase 2

- Build and run `hydragen_v2_core_test` (the `[m14 quantized_kv]` section is the geometry receipt) and the CUDA
  kernels a split posture touches: `kv_q4.cu` (the split append instantiations), `qsa_decode_attn.cu` (split modes 4
  and 5), `qsa_prompt_attn.cu` (split modes 5 and 6), plus `kv_q8.cu` to prove the INT8 writers are untouched.
- The byte-identity receipt: an INT8 serve boot at this HEAD against the same model at `7d875cf0` — same page bytes,
  same graph keys, same outputs — which is the gate the "default path stays byte-identical" rule actually wants.
- Split-posture append correctness against an FP16 reference at the certified geometries, then a same-day tokens/second
  and VRAM comparison against an INT8 run of this build for both certified shapes (Flash-Next and 3.6-35B-A3B) using
  the ledger above as the prediction.
- The drafter + quantized-KV gate (refusal 6) is a Phase 1 safety decision, not a design conclusion: either the draft
  layer gets the same split pools, or the refusal stays and the docs say speculative decode needs the INT8 page.
- The consumers listed above (`core/layer.cpp`, `core/mtp.cpp`, `core/verify.cpp`, `prefill/prefill.cpp`, the parity
  harnesses, the SYCL mirrors) each need their own decision about the split posture before it can become anything but
  the v2-core path's opt-in.
