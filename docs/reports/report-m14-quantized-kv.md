# [Engine] v0.4.0 M14 Lane 2b — the quantized KV page reaches the runtime, and the Phase 1 audit is applied

Branch `feat/v040-m14-l2b-audit-fixups`, worktree `v040-m14-l2b`, base commit `7d875cf0` (M14 Lane 1: the `KvFormat`
enum, the plane-layout law, the split pool fields, the split append writers and the split attention kernel
instantiations). Lane 2 — commit `82b61a23`, branch `feat/v040-m14-l2-runtime-and-tests` — wired what Lane 1 landed into
the three places that actually run a page: the serve boot, the composition hook's window path and the bulk prefill
pass; it fixed the inverse-Hadamard gap the K8V4 posture would have walked into, and added the geometry pins plus a
source-text contract suite. **This branch is Lane 2b**: the two fixups the Phase 1 audit asked for, applied on top of
that commit, with the contract suite and this report re-pinned to what the tree says. The audit and its two fixups are
their own section below; every other section describes the lane as it stands at this HEAD.

**Phase 1 of this lane was not built and not run on hardware.** Phase 1 is source wiring plus the Python source-text
suites, and Lane 2b changed nothing a GPU reads: it removed a start-up refusal and added a term to a host-side cache
key. Everything the Phase 1 sections below state is either a line that is in the tree (with the line number it occupies
at this HEAD) or an arithmetic statement read out of the tree's own formulas, which the contract suite pins but nothing
on a GPU confirmed. Two later sections are measurements and say what they were measured on: Stage 2.2's 12 GB
certification pass, and Stage 2.3's split-append self-test, run on a 12 GB card at `df15a7ec`. What is still not a
measurement anywhere in this file is what a split page costs: no tokens/second figure and no VRAM figure appears here.

## The fence, and what it cost

Eight files, six of them pre-existing.  The first table is the **lane's whole diff** against the lane base
`7d875cf0`, measured with `git diff --numstat 7d875cf0` at this HEAD; the second is what **this** commit adds on top of
Lane 2's `82b61a23`, measured with `git diff --numstat 82b61a23..HEAD`.

| File | Added | Removed | What changed |
| --- | --- | --- | --- |
| `engine/include/hydragen/arch_adapter.hpp` | 12 | 0 | Lane 2b only: the `kv_format_prefix_seed` helper (229-235) and its doc comment |
| `engine/include/hydragen/composition.hpp` | 9 | 0 | one new `Config` field, `KvFormat kv_format` (174), plus its doc comment |
| `engine/src/hydragen/composition.cpp` | 64 | 5 | posture binding, posture-mismatch refusal, split pool selection, split append dispatch, the inverse-Hadamard fix |
| `engine/src/hydragen/bulk_prefill.cpp` | 45 | 6 | the same pool selection and split append on the bulk path, the same inverse-Hadamard fix |
| `engine/src/hydragen/hydragen_serve.cpp` | 94 | 2 | `--kv` / `HG_KV_FORMAT` resolution, the boot echo, the 4-arg `kv_page_spec` call, the `slot_prefix_seed` format term.  Lane 2's own commit measured 105/1: the difference is the 16-line drafter gate this lane deleted (an 8-line rationale and an 8-line guard), and the two adapter citations the fixups re-pinned |
| `engine/src/hydragen/hydragen_v2_core_test.cpp` | 334 | 0 | the `[m14 quantized_kv]` section (4675-5006), its registration (13036), and Lane 2b's format-seed block (4984-5005) |
| `engine/serve/test_v040_m14_quantized_kv.py` | 559 | 0 | new: 20 contract tests over the files above and the Lane 1 files they lean on |
| `docs/reports/report-m14-quantized-kv.md` | 391 | 0 | new at Lane 2 as 276 lines; Lane 2b corrects it in place. The row is the one number in this file a file can quote without moving it: editing text inside a line already counted as added or removed leaves both counts as they are, and the figures here were re-measured after the last edit |

| File | Added | Removed | Lane 2b's fixup |
| --- | --- | --- | --- |
| `engine/include/hydragen/arch_adapter.hpp` | 12 | 0 | audit fixup 2: the format term of the prefix-cache root seed |
| `engine/src/hydragen/hydragen_serve.cpp` | 7 | 19 | audit fixup 1 deletes the drafter gate (its 8-line rationale plus the guard); audit fixup 2 folds the format term into `slot_prefix_seed`; the two re-pinned adapter citations |
| `engine/src/hydragen/hydragen_v2_core_test.cpp` | 28 | 5 | the format seed's unit pins, and five re-pinned adapter citations |
| `engine/serve/test_v040_m14_quantized_kv.py` | 62 | 14 | the refusal pins become mirror pins, plus the seed pins |
| `docs/reports/report-m14-quantized-kv.md` | 194 | 79 | this report, corrected in place: the audit section, the re-pinned citations, the re-measured disagreement table, the corrected refusal list |

`82b61a23` is the branch's first commit and this lane adds exactly one more. `git ls-remote origin
refs/heads/feat/v040-m14-l2b-audit-fixups` read `82b61a23fd2184875e8e2528d9e0de65253d79e5 refs/heads/feat/
v040-m14-l2b-audit-fixups` before this commit was filed — the lane's own base is already the remote tip, so the push
moves the branch by one commit and creates nothing new. The SHA of the new tip, the `git diff --numstat 82b61a23..HEAD`
it produces and an empty `git status --porcelain` are read out in the lane's hand-off message, because no commit can
contain its own SHA. `git status --porcelain` before the commit lists exactly the five paths of the second table and
nothing untracked anywhere in the worktree.

## How the posture is chosen

The format is resolved once at start-up and then travels as data, never as a re-read environment variable:

1. `Options::kv` (`hydragen_serve.cpp:224`) carries `--kv`; `--kv` is in `takes_value()` (269) and is handled in
   `parse_args` (318-324), where an unrecognised name is refused exactly like every other malformed flag value
   (exit 2). `parse_kv_format_name` (243-248) wraps the adapter's own name table (`arch_adapter.hpp:240-248`:
   `int8`/`k8v8`/`q8_0`/`q8`, `k8v4`/`hybrid`, `q4`/`q4_0`/`k4v4`), so serve adds no second dialect.
2. `resolve_kv_format` (258-266) applies the precedence `--kv` > `HG_KV_FORMAT` > the shipped INT8 page, and returns
   false with the accepted names listed for anything else.
3. The env fallback is resolved in `main()` **before** the model load (6550-6562, ahead of `E.mc.open` at 6563), so a
   format the boot cannot run costs no VRAM and leaves no half-open engine. A bad `HG_KV_FORMAT` exits 2 (`E.err`
   printed at 6555, `return 2` at 6556). Nothing in serve ever assigns `E.kv_format` a second time — there is no path
   that quietly ends up on INT8.
4. The page is carved from the resolved format: `arch_adapter->kv_page_spec(E.rg, 64, E.kv_format, E.err)` (6708),
   `kv_spec.n_kv_layers = n_qsa_visits` (6710), `KvPageGeometry::from_spec` (6711). With the default posture this is
   the same page the shipped 3-arg call produced.
5. The boot always prints the posture (the `fprintf` spans 6716-6722, `fflush` at 6723): requested name, resolved
   format, `page_tokens`, `page_bytes`, `bytes_per_token`, `pages_per_chunk` and the four component per-chunk counts.
   A receipt that does not name its KV format is not a receipt.
6. `hc.kv_format = E.kv_format` (6859) hands the same value to the hook. `bind_stream`
   (`composition.cpp:1093-1098`) refuses a hook whose `cfg_.kv_format` disagrees with the pool it is being bound to
   (`free_stream(c)`, `return false`) — the pool geometry is the authority, and a mismatch is a wiring bug, not a
   preference.
7. The prefix-cache root seed takes the format as a third term: `slot_prefix_seed` (1189-1194) is
   `combine_prefix_seed(combine_prefix_seed(E.schedule_seed, lora_seed), kv_format_prefix_seed(E.kv_format))` behind a
   `fseed == 0ull` short-circuit, so the shipped INT8 posture answers with exactly the seed it answered with before
   this term existed. See the audit section for why the term is needed and why the short-circuit is what keeps the
   default path byte-identical.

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

Split appends pass **no host mirror**: `KvSplitHostPools` (`kv_q4.hpp:86-96`) stays the documented `nullptr` default,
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
- The prefix-cache root seed is unchanged at the default posture: `kv_format_prefix_seed(kInt8)` is 0,
  `slot_prefix_seed` short-circuits on that value (1191-1193) and returns `combine_prefix_seed(schedule_seed,
  lora_seed)` untouched — the same 64-bit root every `Hash64PageKeys` chain and every `PrefixRadixIndex` started from.

## The inverse-Hadamard gap

`kv_q4.hpp:81-84` states the contract: K8V4 leaves K unrotated INT8, quantizes **rotated** V, and "the caller only
rotates the output back (`layer.cpp st.kv_rot || st.kv_hybrid`)". Both v2-core lanes rotated V for the hybrid posture
(`composition.cpp:3691-3692`, `bulk_prefill.cpp:3301-3302`) but applied the inverse to the attention output only under
`kv_rot`: Lane 2's diff removes `if (st0.kv_rot) sk::fwht256_inplace_cuda(attn_, …)` from `composition.cpp` and
`if (sx0.kv_rot) sk::fwht256_inplace_cuda(p.attn, …)` from `bulk_prefill.cpp`, which is what those lines read before
Lane 1's fix. That is consistent for the packed K4V4 posture — where the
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

## The Phase 1 audit, and what the tree said back

The audit of `82b61a23` asked for two fixups. Each was checked against the tree before it was applied, and one kickoff
figure did not survive that check. Everything in this section is static analysis: it names lines in the tree, and no
GPU was run to confirm any of it.

**Fixup 1 — the drafter gate refused a combination that is not a conflict, so it is deleted.** What the three drafters
Lane 2 named actually own:

| Drafter | Its KV | Where in the tree |
| --- | --- | --- |
| `ngram` (the shipped default) | no GPU KV at all: the file names no `cudaMalloc`, no `k_pool`/`v_pool`, no `kv_append_*` | `ngram_suffix_adapter.cpp` — its whole interface is token transcripts (`taps()` at 16-27, `append_at` at 62, `on_window_context` at 167) |
| `mtp` | a private 1-layer FP16 ring it allocated itself, and its own `QsaAttnPools` with only `k_pool`/`v_pool` set | `mtp_adapter.cpp:1623` and `:1627` (`cudaMalloc` of `st.k_pool`/`st.v_pool` at `kMtpKvCap * NKV * HD * 2` bytes), `:1911` (`kv_append_step` on `uint16_t*` pools), `:1946-1948` (the pools); `kv_q4_split` appears nowhere in the file |
| `dflash2` | its own per-layer FP32 rings, one pair per **pack** layer, plus its own block-drafter KV blob | `dflash2_drafter.cpp:413-414` (`dev(&kring_[l], kRingPool * idx_.NKV * idx_.HD)` and the matching `vring_`), `:434-435` (the `cudaMemset`s), `record_kv` at `:580`, freed at `:289` |

None of the three reads, writes or shares the target's `PagedKvPool`, so a nibble target page was never the draft
layer's problem. Target-side speculative work — opening the window, running the per-layer body, accepting or rolling a
draft back — runs through `CompositionHook`: `begin_window` (`composition.cpp:2837`), `execute_pre_body` (`:3320`) and
`commit_speculative` (`:1594`), which is precisely the file Lane 2 wired for `kCompKS`/`kCompVS`. So the gate comes out
rather than getting re-scoped: `--drafter ngram`, `mtp`, `dflash2` or `auto` now boots under `--kv k8v4` or `--kv q4`.
INT8 remains every shipped drafting receipt, and no measurement of a quantized page under a drafter exists — the
greedy-equivalence receipt is listed under "Left for Phase 2".

**The kickoff's drafter-KV figure does not match the tree.** Its Phase 2 note names "the dflash2 drafter's 5-layer
FP32 KV ring (5120 B/token) and FP32 hidden-state taps". There is no 5 in the tree: the ring pair is allocated once per
`idx_.L`, the drafter pack's own `layers` key (`dflash2_drafter.cpp:95`), which the pack loader caps at 8 (`:152-153`),
and each ring is `kRingPool * idx_.NKV * idx_.HD` floats — a fixed ring, not a per-token stride. The FP32 hidden-state
taps are also not the drafter's: `tap_dev_` belongs to the target's `CompositionHook` (`composition.cpp:1491`, freed at
`:917`, read at `:1522`). No drafter B/token figure is claimed by this lane.

**Fixup 2 — the prefix-cache root seed gets a KV-format domain.** Two host-side seals key on geometry, and only one of
them distinguishes formats:

| Seal | What it digests | Format term? |
| --- | --- | --- |
| `StateIOService::geometry_hash` (`state_io_service.cpp:163-170`, folded into the service's `geo_hash_` at `:344-345`) | `page_tokens`, `n_qsa_layers`, `comp_stride[]`, `comp_ppc[]`, then `cfg_.schedule_seed` when it is non-zero | **indirect only**: a k8v4 or q4 page changes those four planes, so a checkpoint carved in one format hashes apart from one carved in another. The `Config` written next to it (`state_io_service.cpp:345-348`, `state_io_service.hpp:121-131`) carries `schedule_seed` and no format field |
| `slot_prefix_seed` → the `Hash64PageKeys` root and the `PrefixRadixIndex` root (`hydragen_serve.cpp:1200`, 2614, 2993, 4335, 4627; `cs.prefix_seed` at 4711, 4909) | `combine_prefix_seed(E.schedule_seed, lora_seed)` and nothing else | **none**. `PrefixRadixIndex::seal_page` (`paged_kv.cpp:567`) keys a sealed page on `page_hash(parent, tokens, pool.geometry().page_tokens)` at `:570`, and `page_tokens` is 64 in all three postures, so the same token run yields the same radix key whatever format carved it; the `Config` next to the checkpoint (`state_io_service.cpp:345-348`, `state_io_service.hpp:121-131`) carries `schedule_seed` and no format field either |

`kv_format_prefix_seed` (`arch_adapter.hpp:229-235`, placed next to the name table) answers `0x4d31345f4b385634`
(`"M14_K8V4"`) for `kK8V4`, `0x4d31345f4b345634` (`"M14_K4V4"`) for `kQ4` and `0` for `kInt8`. `slot_prefix_seed`
(`hydragen_serve.cpp:1189-1194`) folds it in as a third term behind a `fseed == 0ull` short-circuit, so the INT8
posture returns the seed it returned before the term existed and only a quantized posture's root moves. The unit
section grades the three values and their distinctness (`hydragen_v2_core_test.cpp:4990-5005`); the contract suite
grades the fold, the short-circuit and the helper's placement (`test_prefix_cache_root_seed_is_domain_separated_by_kv_format`).
Why 0 rather than a fourth constant for INT8: the byte-identity law says an INT8 boot's page keys must be the ones
every shipped receipt already carries, and a "no term" value is the only way to add a domain without moving them.

## The byte ledger

These are read out of the tree's formulas (`arch_adapter.hpp:302-348` — `KvPageSpec`, its `eff_*` accessors and
`vmm_2mib_aligned()`, `qwen4_exp_adapter.cpp:105-181`,
`qwen35_moe_adapter.cpp`, `KvPlaneLayout` and `kv_plane_layout()` at `arch_adapter.hpp:255-297`) and pinned by the C++
section `[m14 quantized_kv]`. They are static analysis, not measurement — no page was carved, and no GPU was involved.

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
divides the chunk exactly (`vmm_2mib_aligned()`, `arch_adapter.hpp:334-347`). A 128-token Q4_0 page is 81,920 B and
still aligns; a 66-token page is refused because it is not a multiple of the native granule.

## Refusals this lane added

1. **Unknown `--kv` name** — `parse_args` (`hydragen_serve.cpp:318-324`), exit 2, with the accepted names in the
   message. Same path every other malformed flag value takes.
2. **Unknown `HG_KV_FORMAT`** — `resolve_kv_format` called from `main()` before the model load (6554-6557), exit 2,
   same accepted list. There is no silent downgrade: nothing in serve re-assigns `E.kv_format`.
3. **Adapter with no quantized arm** — the base 4-arg `kv_page_spec` (`arch_adapter.hpp:393-397`) refuses any format
   but INT8 with a message that names the format and the adapter, and returns an **empty** spec so a caller that
   ignored `err` cannot mistake it for a carvable page. Serve exits 3 on it (`hydragen_serve.cpp:6709`).
4. **Quantized page on a head width the kernels are not compiled at** — `head_dim != 256` refuses K8V4 and Q4_0
   (`qwen4_exp_adapter.cpp:156-160`, `qwen35_moe_adapter.cpp:150-154`) while the INT8 door stays open (a `head_dim`
   128 INT8 page still carves at 37,888 B). `kv_plane_layout` also refuses `kv_cells` that the 64- and 32-value scale
   groups do not divide (`kv_cells` 520 is refused for K8V4 and Q4_0, stays carvable for INT8) and refuses
   `kv_cells` 0 and `page_tokens` 0.
5. **Hook asking for a format the pool was not carved as** — `bind_stream` (`composition.cpp:1093-1098`) frees the
   stream and refuses the bind.
6. **KV streaming with any of these postures** — the pre-existing `kv_mode != 0` refusals
   (`composition.cpp:3763`, `bulk_prefill.cpp:2986`) now cover the split pages, which is why no host mirror is owed.

Lane 2 also carried a seventh refusal here — a drafter under a quantized page, `return 3` before the drafter was
created (at `82b61a23` that was `hydragen_serve.cpp:6595-6610`: its 8-line rationale at 6595-6602 and the guard at
6603-6610, inside the same `draft_req` branch, so it refused `--drafter auto` on an MTP model too). It is **gone at
this HEAD**, and the Phase 1 audit's finding is why: see "The Phase 1 audit" above. The drafter branch (6598) now names
no format at all — `E.drafter = hydragen::DrafterRegistry::instance().create(draft_req)` is the first statement it runs
(6599) — while the branch's own unknown-drafter refusal (`return 3` at 6610) and the `auto` arm's landing on zero-VRAM
ngram (6595) are unchanged. No replacement comment was left in the branch.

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
| `engine/src/hydragen/mtp_adapter.cpp` | `kv_append_step` 1911, `QsaAttnPools` 1946 | the drafter's own dense FP16 ring, which is why it pairs with a quantized target page instead of colliding with one |
| `engine/src/kernels/cuda/qsa.cu` | `kv_append_step` 643, its own call 771 | the packed writer's definition and its self-test call |
| `engine/src/kernels/*_parity.cpp`, `engine/src/prefill/kv_host_dma_parity.cpp` | parity/bench harnesses | pinned to the postures they were written against |
| `engine/sycl/**` mirrors, `engine/metal/src/engine/stubs*.cpp` | same names, mirrored or stubbed | other backends: Lane 2 is the CUDA/v2-core path |

## Verification

### Run and passing (Python source-text suites, Windows)

Each command ran from the worktree root, once after the two fixups and again with this report final. The `Ran …` line is quoted without its seconds field, because that field is
the run's own wall clock and is not a stable number to hand to the next lane; the counts, the `OK` and the exit codes
are what the runs printed.

| Command | Printed result |
| --- | --- |
| `python engine/serve/test_v040_m14_quantized_kv.py` | `Ran 20 tests` / `OK`, exit 0 |
| `python engine/serve/test_v040_m13_interleave.py` | `Ran 13 tests` / `OK`, exit 0 |
| `python engine/serve/test_m10_direct_gguf.py` | `Ran 4 tests` / `OK`, exit 0 |
| `python engine/serve/test_m11_spec_adapter.py` | `Ran 3 tests` / `OK`, exit 0 |
| `python engine/serve/test_m12_loop_lora.py` | `Ran 5 tests` / `OK`, exit 0 |

45 tests, all OK, every exit code 0. The M14 suite is the source-text contract for this lane: the name table lives in
the adapter and serve adds no dialect; `--kv` is read in `parse_args` and a bad name exits there; the precedence is flag
→ env → shipped page and the resolution happens before the model load and the pool carve; the posture table maps onto
the existing flags; the hook's format must match the pool's geometry; both lanes' pool arms key on the pool geometry
with `kv_q4_split` 2/3 and leave `k_q4`/`v_q4` unset; the append dispatch names the split writers and keeps the shipped
`else`; BasinKV gained no format arm; `graph_shape()` gained no term; the inverse-Hadamard condition is
`kv_rot || kv_hybrid` in both paths while Q rotation stays `kv_rot`-only; the geometry `from_spec` law and the
adapters' refusals; that a drafter is **not** refused under a quantized page and keeps its own private KV; that the
prefix-cache root seed carries the format term behind the `fseed == 0ull` short-circuit; and the lane's own hygiene law.

The hygiene test is deliberately **diff-scoped**: `_lane_added_lines()` walks `git diff --no-color -U0 7d875cf0` and
grades only the lines with a `+` at the start. It is not a whole-file scan, because the bodies of the files the lane
touches already name the certified stage hosts in text every shipped receipt carries (`composition.hpp`'s CPU-fleet
comment at 79-92, the core test's pack paths), and neither Lane 2 nor Lane 2b owns or rewrites that text. The forbidden
tokens are spelled in pieces inside the suite so the suite does not contain the strings it grades. Re-measured at this
HEAD, the same walk grades **ADDED_LINES 1508** across the eight files the lane diff touches (this report and the M14
suite among them) with `CJK_HITS 0`, `TOKEN_HITS 0` and exit 0; the removed side of the same diff - 13 lines, all of them
Lane 2's own edits to `bulk_prefill.cpp`, `composition.cpp` and `hydragen_serve.cpp` - carries no hit either, and neither
does the commit message this lane files under. The repo has no hygiene script to run: `git ls-files tools/` yields only
`build_changes.py`, `gate1_run.sh`, `logits_compare.py`,
`package_release.py`, so none is counted.

### Not run

- No build, no CMake, no ctest, no CUDA run, no serve boot. Phase 1's rule.
- `hydragen_v2_core_test.cpp`'s `[m14 quantized_kv]` section (4675-5006, registered at 13036) is source-complete but
  **was not compiled or executed**: the ledger tables, the group law (group 64 for INT8 and K8V4, 128 for Q4_0,
  whole-group K+V / K / K+V, zero components under the group threshold), the refusals, and Lane 2b's format-seed block
  (4984-5005, `OK(…)` at 5004) are pins the Phase 2 build will actually run.
- No GPU receipt for any split posture beyond the append self-test: at Phase 1 no append correctness check against an
  FP16 reference existed, and one now exists and has been run on the 12 GB card (Stage 2.3). Still not run: no
  `qsa_decode_attn` / `qsa_prompt_attn` split-mode run, no graph capture of the split append, no tokens/second or VRAM
  measurement, no byte-identity diff of an INT8 boot against `7d875cf0`. Every claim about what a split page costs is
  static analysis read from the tree's formulas.

## Where the kickoff's numbers disagreed with the tree

Every number in the right-hand column is measured **at this HEAD**. Two of them moved when Lane 2b was applied, because
the lane's own insertions shift line numbers: `kv_format_prefix_seed` adds 12 lines to `arch_adapter.hpp` at 225-236, so
every citation to an adapter line after 224 moved +12; `slot_prefix_seed` adds 4 net lines to `hydragen_serve.cpp` at
1187-1193 and the gate deletion removes 16 at 6595-6610, so serve's citations moved +4 from 1194 down to the drafter
branch and −12 below it. The in-tree comment citations Lane 2 pinned to the adapter — `hydragen_serve.cpp:256` and
`:6707`, and `hydragen_v2_core_test.cpp:4680`, `:4710`, `:4752`, `:4939`, `:4954` — were re-pinned with them (380-384 → 392-396,
321-334 → 333-346, 228-236 → 240-248, 265-269 → 277-281), and so was the Lane 2 text's "Serve exits 3 on it (6721)",
which is 6709 at this HEAD; they are part of this commit.

| Kickoff said | The tree says at this HEAD |
| --- | --- |
| 3.6-35B-A3B K8V4 is `8,320 B/token` | `8,160 B/token`: 52,224 B/page × 10 / 64. The kickoff's figure is 1,024 B/page too high, i.e. one V-scale plane counted twice. The unit section pins the tree's number, with that disagreement written into the comment at `hydragen_v2_core_test.cpp:4873-4877`. |
| the dflash2 drafter's "5-layer FP32 KV ring (5120 B/token)" | no 5 and no per-token stride: the rings are allocated once per `idx_.L`, the pack's own `layers` key (`dflash2_drafter.cpp:95`, capped at 8 at `:152-153`), and each is `kRingPool * idx_.NKV * idx_.HD` floats (`:413-414`). The FP32 taps are the target hook's, not the drafter's (`composition.cpp:1491`). See the audit section. |
| `kv_spec.n_kv_layers = n_qsa_visits` at serve 6724 | 6710 (the 4-arg `kv_page_spec` call is 6708, `from_spec` 6711). Lane 2 measured 6722 / 6720 / 6723 at its own HEAD. |
| the boot echo at serve 6728-6729 | the `fprintf` spans 6716-6722 and the `fflush` is 6723. Lane 2 measured 6728-6734 and 6735. |
| the resolve block at serve 6546-6555 | 6550-6562: the comment is 6550-6553, the refusal is 6554-6557 (`E.err` printed at 6555, `return 2` at 6556), the requested-name/env arm is 6558-6562, and `E.mc.open` follows at 6563. Lane 2 measured the same block at 6546-6558. |
| the `graph_shape` KV loop at 1911-1915 | 1911-1916: the four flag mixes are 1912-1915 and the **pre-existing** `mix((uint64_t) st.kv_mode)` is 1916 (`composition.cpp`, which Lane 2b did not touch, so this one did not move) |
| the bulk batched append at 3303-3331 | 3304-3330 (the rotation that feeds it is 3298-3303, the `kv_append_q8_steps` else arm is 3325-3328); the bulk `attn_pools` lambda is 2736-2759 (`bulk_prefill.cpp`, likewise untouched) |
| the unit section ending at 4985 | the section runs 4675-5006 at this HEAD: block (f) ends at 4982, Lane 2b's block (g) is 4984-5005 and `test_m14_quantized_kv()` closes at 5006; 5008 is the next section's header (`[m12 layer_schedule]`). Lane 2 measured 4982 / 4983 / 4985 |
| `basin_pools` verified "at 2825" | confirmed as stated (`composition.cpp:2825`), with the four plane binds at 2826-2835 |

### Every pin this lane re-pinned

| Pin | Was | Now | Why |
| --- | --- | --- | --- |
| suite: `KvFormat::kInt8` occurrences in serve | 3 | 2 | the gate's own `E.kv_format != KvFormat::kInt8` went with the gate (`hydragen_serve.cpp:264`, `:872` remain) |
| suite: `kv_q4_split` occurrences in serve | 1 | 0 | the only one was inside the deleted gate's message |
| suite: end of the C++ unit section | 4983 | 5006 | block (g) extends the section |
| suite: drafter-refusal test and its pins | 1 test | 2 tests | the mirror contract replaces the refusal: `test_a_drafter_runs_with_a_quantized_page_instead_of_being_refused`, `test_prefix_cache_root_seed_is_domain_separated_by_kv_format` (19 tests → 20) |
| `hydragen_serve.cpp:256`, `:6707` | `arch_adapter.hpp:380-384` | `arch_adapter.hpp:392-396` | the helper shifted the adapter by 12 lines |
| `hydragen_v2_core_test.cpp:4680` | `arch_adapter.hpp:321-334` | `arch_adapter.hpp:333-346` | same shift |
| `hydragen_v2_core_test.cpp:4710`, `:4954` | `arch_adapter.hpp:380-384` | `arch_adapter.hpp:392-396` | same shift |
| `hydragen_v2_core_test.cpp:4752` | `arch_adapter.hpp:228-236` | `arch_adapter.hpp:240-248` | same shift |
| `hydragen_v2_core_test.cpp:4939` | `arch_adapter.hpp:265-269` | `arch_adapter.hpp:277-281` | same shift |
| this report's own citations | the Lane 2 numbers | the numbers in the table above | re-measured against this HEAD, never shifted by arithmetic alone |

### Stage 2.1 first compile — two fixes, and the shift they caused

The Phase 1 freeze compiled for the first time in Stage 2.1, on both platforms, and it failed in one place only.
MSVC 19.44 + CUDA 13.5 and GCC 15.2 + CUDA 13.1 failed identically at the same two lines and nowhere else in the tree.

| Fix | Where | What and why |
| --- | --- | --- |
| the stub was hiding the base overload it grades | `hydragen_v2_core_test.cpp:4729` (`using IModelArchAdapter::kv_page_spec;`) | `M14StubAdapter`'s 3-arg override hides the base 4-arg `kv_page_spec`, so the two calls the pin makes at `:4963` and `:4970` had no candidate — MSVC `error C2660`, g++ `candidate expects 3 arguments, found 4`. A using-declaration restores the base overload; the stub's shipped 3-arg body is byte-identical |
| a carvable page left a stale refusal in `err` | `arch_adapter.hpp:266` (`err.clear();` at the top of `kv_plane_layout`) | the pin at `hydragen_v2_core_test.cpp:4948` asks that `kv_cells` 520 stays carvable for INT8 **with an empty `err`**. The INT8 arm never writes `err`, so the refusal left by the two 4-bit refusals checked just before it was still sitting there and the pin failed. The function now clears its out-param on entry; the two production callers (`qwen4_exp_adapter.cpp:162`, `qwen35_moe_adapter.cpp:156`) read `err` only on the false path, so no shipped behaviour moves |

One line added at `arch_adapter.hpp:266` moves every citation at or below it by +1: `277-281` → `278-282`,
`301-347` → `302-348`, `333-346` → `334-347`, `392-396` → `393-397` (`hydragen_serve.cpp:256`, `:6707`,
`hydragen_v2_core_test.cpp:4680`, `:4710`, `:4728`, `:4942`, `:4957`, and this report's prose). The rows above this
section keep the numbers as they were measured at their own HEAD.

## Left for Phase 2

- Build and run `hydragen_v2_core_test` (the `[m14 quantized_kv]` section is the geometry receipt) and the CUDA
  kernels a split posture touches: `kv_q4.cu` (the split append instantiations), `qsa_decode_attn.cu` (split modes 4
  and 5), `qsa_prompt_attn.cu` (split modes 5 and 6), plus `kv_q8.cu` to prove the INT8 writers are untouched.
- The byte-identity receipt: an INT8 serve boot at this HEAD against the same model at `7d875cf0` — same page bytes,
  same graph keys, same outputs, and the same `Hash64PageKeys` / prefix-cache root seeds the boot produced before the
  format term existed — which is the gate the "default path stays byte-identical" rule actually wants, and the receipt
  the `fseed == 0ull` short-circuit is owed.
- Split-posture append correctness against an FP16 reference: done for the append writers at the compiled Flash-Next
  geometry. `[m14 kv_split_planes]` ran on the 12 GB card under `HG_M14_SPLIT_SELFTEST=1` (Stage 2.3), its six graded
  legs and four comparison legs all passed, and the two worst cases this report had derived in advance came out to the
  digit. What the bullet also asked for is still open: the 3.6-35B-A3B geometry, and a same-day tokens/second and VRAM
  comparison against an INT8 run of this build for both certified shapes, using the ledger above as the prediction.
- Greedy-equivalence certification of the combination the deleted gate refused: greedy (temperature 0, one stream, no
  retries) completions from `--drafter none` versus `--drafter ngram` versus `--drafter hybrid` under `--kv k8v4` and
  under `--kv q4`, at the certified geometries, with the accepted-token streams compared byte for byte. Lane 2b proved
  from the tree that the drafters keep their own private KV and never read the target's page; only a run can prove the
  draft-and-verify loop is still equivalent when the target's pages are codes. Until that receipt exists the shipped
  drafting receipts remain INT8-only, and nothing here claims a quantized page under a drafter works.
- The consumers listed above (`core/layer.cpp`, `core/mtp.cpp`, `core/verify.cpp`, `prefill/prefill.cpp`, the parity
  harnesses, the SYCL mirrors) each need their own decision about the split posture before it can become anything but
  the v2-core path's opt-in.

## Stage 2.2 - GPU certification on the 12 GB card (2026-12-29, at `1e003a75`)

Harness (kept outside the repo, in the phase-2 run root): `m14_cert.py` boots this build's `hydragen_serve` with the
live production serve config inherited verbatim - between arms only `--kv`, `--drafter` and the binary change, and
every arm's `--park` is redirected to a scratch directory under the run root so no arm can write the production park.
`m14_matrix.sh` serialises the arms under the bench lock and aborts on the first non-zero arm; `m14_compare.py`
prints the tables below; `m14_park3.py` runs the park cycle. Pass A ran nine arms (`int8` / `k8v4` / `q4` x
prod-posture / `none` / `ngram`), pass B the three prod-posture arms with perf legs only, on the shipped gguf at the
certified geometry, 12,288 MiB card.

**Every arm booted and exited 0 (9/9 in pass A, 3/3 in each perf pass) and the needle leg recalled 4/4 planted codes
at `pt=16345` in all nine.** The geometry each boot reports:

| `--kv` | `page_bytes` | `bytes_per_token` | `pages_per_chunk` | `comp_ppc` | `hot_tok` | `spill_after` |
|---|---|---|---|---|---|---|
| `int8` | 71,680 | 13,440 | 64 | 64,64,2048,2048 | 16,384 | 24,576 |
| `k8v4` | 56,320 | 10,560 | 64 | 64,128,2048,1024 | 20,800 | 31,168 |
| `q4`   | 40,960 | 7,680 | 128 | 128,128,1024,1024 | 28,672 | 43,008 |

These are the numbers each boot printed (`cert/arm-int8-prod.json`, `cert/arm-k8v4-prod.json`,
`cert/arm-q4-prod.json`), re-read from the receipts after the first draft of this table transcribed computed sizes
instead of printed ones. `k8v4` and `q4` resolve a different `comp_ppc` from `int8` at this shape, so their page and
per-token sizes are not the 64/64 layout's. The capacity figures below come from the printed `hot_tok` and
`spill_after`, which were correct in the first draft.

At the same 2,048 MiB host tier that is +27% and +75% of per-stream working set, which is the M14 capacity claim.
Boot headroom does not move (11,461-11,531 MiB used after load in every format): the weights set it, not the KV pool.

**Greedy equivalence** (`temp=0`, 64 tokens, three fixed prompts, reply-text sha256, first 16 hex):

| arm | prompt 0 | prompt 1 | prompt 2 |
|---|---|---|---|
| `int8` prod | `dc31e2c2b436e005` | `29cb2d03ce8dda79` | `86270ae1e951c86b` |
| `int8` none | `61a03364e6e0bd35` | `29cb2d03ce8dda79` | `86270ae1e951c86b` |
| `int8` ngram | `61a03364e6e0bd35` | `29cb2d03ce8dda79` | `86270ae1e951c86b` |
| `k8v4` prod | `dc31e2c2b436e005` | `29cb2d03ce8dda79` | `1585b43f3851e62c` |
| `k8v4` none | `dc31e2c2b436e005` | `29cb2d03ce8dda79` | `1585b43f3851e62c` |
| `k8v4` ngram | `dc31e2c2b436e005` | `29cb2d03ce8dda79` | `1d5a1c63abfba66b` |
| `q4` prod | `dc31e2c2b436e005` | `29cb2d03ce8dda79` | `86270ae1e951c86b` |
| `q4` none | `dc31e2c2b436e005` | `29cb2d03ce8dda79` | `928f5f4370004275` |
| `q4` ngram | `dc31e2c2b436e005` | `29cb2d03ce8dda79` | `c6ce604896950a34` |

Prompt 1 is byte-identical in all nine arms. Prompt 2 is byte-identical across all three `int8` arms, flips between
`ngram` and `none` under `k8v4`, and is different in all three `q4` arms. Prompt 0 splits the other way: `int8` with
`none`/`ngram` answers differently from every other arm, including `int8` prod. Against the `int8` prod arm, `q4`
prod differs on 0 of 3 and `k8v4` prod on 1 of 3. So a quantized page under a drafter runs and recalls, but it is not
greedy-byte-equivalent to the undrafted stream at 4 bits on every probe.

The dumps bound where that divergence can enter. At the prompt-completion boundary of the third prompt
(`slot=0 pos=21 prompt=21 adopted=0`, one such dump per arm) the chosen id is the same in every posture, 8160, while
its logit is not: `19.38049` under `k8v4` none against `19.30410` under `k8v4` ngram, and `19.56482` under `int8` prod
against `19.51546` under `int8` none. `adopted=0` at a prompt position means verification had not acted on that step
yet, so those streams were already apart before any draft could change one. What the receipts pin down is the entry
point, not the mechanism; the remaining candidate is expert-residency state carried across the sequential legs of one
boot, because the harness runs the 16K needle leg and then the three greedy prompts against a single server and the
postures have executed different window counts by the time the third prompt starts. That candidate is unmeasured, and
the 4-bit non-equivalence conclusion stands regardless of which way it resolves.

**Logit agreement** (four dumps per arm, taken at the prompt-completion step; KL over the union of the two top-16
supports, which is a proxy - serve emits no per-token logprob lines, `--logits-out` is not implemented on the v2
path, and `HG_LOGIT_TOPK` fires only at that step, so no per-decoding-step trace exists to diff):

| pair | chosen-agree | max abs dlogit | KL max / mean |
|---|---|---|---|
| `int8` ngram vs `int8` none | 4/4 | 0.30524 | 0.01232 / 0.00430 |
| `k8v4` prod vs `int8` prod | 4/4 | 0.64607 | 0.11126 / 0.04421 |
| `k8v4` ngram vs `k8v4` none | 4/4 | 0.55511 | 0.07918 / 0.02428 |
| `q4` prod vs `int8` prod | 4/4 | 0.76896 | 0.00972 / 0.00663 |
| `q4` ngram vs `q4` none | 4/4 | 0.34309 | 0.06793 / 0.02365 |

The chosen id agrees at every dumped point in every pair, so the greedy divergence above appears later in the stream,
not at the dumped decision. That agreement is this pass's quality gate and it is accepted as such: chosen-token
agreement is 4/4 on all five pairs, the largest mean KL is 0.04421 (`k8v4` prod against `int8` prod) and `q4` prod
against `int8` prod sits at 0.00663. It is still a proxy and not a result over the whole vocabulary - full-vocabulary
KL is not obtainable on the v2 path, and this pass states none.

**Throughput** (prod posture, cold 16K prefill, medians over three perf passes, `n=3` each):

| metric | `int8` | `k8v4` | `q4` |
|---|---|---|---|
| c1 solo ttft s | not measured (see below) | 8.63 | 8.56 |
| c1 solo tok/s | not measured (see below) | 49.20 | 51.37 |
| c2 ttft max s | 18.32 | 19.05 | 18.79 |
| c2 tok/s sum | 47.58 | 45.78 | 45.57 |
| c4 ttft max s | 30.44 | 32.98 | 31.56 |
| c4 tok/s sum | 60.27 | 77.34 | 61.35 |

Throughput is flat across the three formats inside the run-to-run spread; the M14 gain at this card size is capacity
(`hot_tok` / `spill_after` above), not speed. The solo c1 leg under `int8` returned an empty completion
(`out_chars=0`, one chunk, 6.43 s wall, `prompt_tokens=16453` in the arm record) in 3/3 reps while the same leg under
`k8v4` and `q4` completed 3/3. Read from the receipts, that leg was refused rather than silently truncated: all three
`int8` perf boots print `[hydragen] the engine refused (overloaded): OVERLOADED the pool refused a KV page` at log
line 10, immediately after `reading the prompt: 14,336 of 16,413 tokens`, and the boot closes with
`done: 0 tokens in 6 s (no speed) (error, cancel=False)`. None of the six `k8v4` and `q4` perf boots prints that line.
The geometry explains which leg failed: the perf prompt is 16,413 tokens, which is 29 tokens past `int8`'s printed
`hot_tok=16,384`, and inside `k8v4`'s 20,800 and `q4`'s 28,672. The same arm's needle leg at `pt=16345` sits 39
tokens inside `int8`'s hot tier and recalled 4/4. At the printed `bytes_per_token` that stream needs 210.4 MiB of KV
under `int8`, 165.3 MiB under `k8v4` and 120.2 MiB under `q4`. So this anomaly is the capacity boundary the format
table predicts, and the quantized formats clear a request the default format refuses - the strongest live evidence of
the M14 gain in this pass. Two notes on the reporting: the harness recorded `errors: []` because it captures the
completion's own error field and not the boot's refusal line, so an empty completion here is not a clean completion,
and an earlier draft of this section claimed that boot's log carried no refusal line, which was a bad grep on my part
and the receipts contradict it.

**Gates at `1e003a75`**: `GATE1 RC=0` (pass A rc=8, pass B rc=8, and the gate's own verdict line is `failing set
exactly {cuda_spill_guard ple_parity}`), `GATE2 PASS (8/8)`. `cuda_spill_guard` is inherited, not introduced:
`origin/main`'s own `engine/src/kernels/cuda/qsa_decode_attn.cu`, compiled with the identical nvcc command line into
a scratch object, already reports `attn_chunk_multi_g_kernel` at `sm_86 STACK 64` for the THREADS=8 arms and
`STACK 96` for THREADS=12 - 15 not-allowed violations from that one TU - and that kernel appears in neither
`ALLOWED` nor `engine/tools/cuda_spill_baseline.json`. This build's object reports 27 not-allowed violations from the
same kernel because the two split postures add template arms, at the same per-instance stack sizes. Closing the
coverage gap (an `ALLOWED` entry carrying these measured numbers, or a kernel change that removes the spill) is a
separate decision from this merge.

**Windows**: release build at `1e003a75`; the unit binary ran eight legs, seven at `80 ok / PASS`, one leg at
`FAIL (1 failures)` naming `hydragen_v2_core_test.cpp:9057` (GGUF LoRA round-trip, `max_abs=1.750825e+00`) - a path
M14 does not touch, and the re-run leg passed with 0 failures. Linux static suites: 13 and 20 tests, OK, exit 0.

**Park cycle** (`m14_park3.py`: one park directory, three boots, 20,480-token contexts, four concurrent cold streams
to force a spill). The write side is measured: boots parked 14,160 and 16,848 pages (1,221.7 and 912.0 MiB written)
and the tree survived a clean shutdown at 14,164 and 16,852 files. The read side is not: across all three boots the
census reports `restores_host=0 restores_disk=0 checksum_fails=0` and no `SIO RESTORE FAIL` line, so a repeated
identical 20,480-token context never read a parked page back and the foreign-format quarantine branch at
`engine/src/hydragen/state_io_service.cpp:1727-1746` was never reached. The cross-format isolation claim still rests
on the offline `v0.3.6 stateio_budgets_and_eviction` unit test, not on this run. Root cause of the zero is in the
harness, not the engine: `m14_park3.py:81` builds the probe text before the boot at `:91`, and the sizing pass that
brings cold text to a token target needs the live tokenizer, so the probe reached the server as 121,907 tokens and was
refused (`OVERLOADED the pool refused a KV page` at line 10 of that boot's log, then `done: 0 tokens`). The probe
context was therefore never parked, and `probe_recall=0` grades a request that never ran rather than a failed restore.
The concurrent streams built after the boot were sized correctly (20,366 tokens) and are what wrote the 14,164 and
16,852 file trees. The read path is still uncertified; certifying it means fixing that ordering and re-running the
cycle, which is a harness change, not a code change.

**Not certified by this pass**: split append against an FP16 reference - at `1e003a75` no such check existed in the tree
(`kv_q4.cu` had no self-test entry and the nearest pattern was the `kv_append_step` self-test at `qsa.cu:771`), and this
12 GB pass graded none. The check was written afterwards and run on the 12 GB card at `df15a7ec`, which is Stage 2.3's
receipt rather than this section's. Also not certified here: full-vocabulary KL; the 35B shape; greedy byte-equivalence
of a drafter over a 4-bit page (measured not equivalent on prompt 2 under both `k8v4` and `q4`).

## Stage 2.3 - the split append graded against a tie-free FP16 block (measured on the 12 GB card)

This closes the one item the M14 report names against itself: the split-plane append writers had no correctness check
against an FP16 reference, at Phase 1 (above, "Not run") or on the 12 GB card (Stage 2.2, "Not certified by this
pass"). The check now exists, and it has run. The code is three increments off `7138044e` and reaches `938b31dc`: 599
added lines and no deletions, 194 in `engine/src/kernels/cuda/kv_q4.cu` and 405 in
`engine/src/hydragen/hydragen_v2_core_test.cpp`. The numbers in "What the 12 GB leg measured" are that run's printed
numbers. What this section still measures nothing about is cost: it carries no tokens/second figure and no VRAM figure.

### The four self-test arms

Each arm lives in the TU that owns the arithmetic, next to the writer it launches, and each launches exactly one
shipped wrapper over a block the test built and uploaded.

| Arm (`kv_q4.cu:503-508`) | Writer it launches | Exported entry | What the unit legs grade |
| --- | --- | --- | --- |
| `kSelfTestK8V4` | `kv_append_k8v4_split_steps` | `kv_split_selftest_k8v4` (`:631`) | the K8V4 int8 K plane and the K8V4 nibble V plane |
| `kSelfTestQ8` | `kv_append_q8_steps` (`kv_q8.cu:193`) | `kv_split_selftest_q8` (`:640`) | an INT8 page's int8 K plane and int8 V plane |
| `kSelfTestQ4Split` | `kv_append_q4_split_steps` | `kv_split_selftest_q4` (`:649`) | the K4V4 nibble K plane and nibble V plane |
| `kSelfTestQ4Packed` | `kv_append_q4_steps` | `kv_split_selftest_q4_packed` (`:658`) | the same cells in the interleaved `block_q4_0` layout, against the split nibble planes |

The runner (`kv_q4.cu:519`) uploads the caller's source block, page table and step array, launches the wrapper, copies
the planes back into caller-owned buffers and frees the device memory, returning the `cudaError` code. It quantizes,
dequantizes and compares nothing: what is graded is the launched kernel's arithmetic against the source the caller
handed in, so the reference is the block and never a host mirror of the quantizer. The `host` and `stage` pools stay
null, so what is graded is the VRAM plane a permuted page table routes to - the layout the posture ships. Every device
buffer is allocated 64 bytes past its plane and painted 0x5A before the launch (`kv_q4.cu:566-570`). The geometry is 8
logical blocks, page
size 64, 512 steps (step `i` writes cell `i`, so every row of every plane of every block is written), `kv_heads` and
`head_dim` from `qsa_real_shapes()` - the compiled geometry, which the section requires to be `head_dim` 256 at
`hydragen_v2_core_test.cpp:5104` - and the table `table[b] = (b * 3 + 5) % 8`, checked in-test to be a permutation. The
run's own printed counts confirm what that resolved to: 262,144 cells per plane leg and 1,024 rows over 8 blocks of 64
positions is `kv_heads = 2` and `head_dim = 256`, the Flash-Next entry of `core/geometry.hpp`.

The runner is `[m14 kv_split_planes]` in `hydragen_v2_core_test.cpp:5036-5413`, registered at `:13444` next to
`test_m14_quantized_kv()`. The arms are declared in that TU at `:115-132` rather than in `kv_q4.hpp`, which is shared
with the shipped append path. The two byte-identity legs at the end of the section read the interleaved layout through
`kv_q4_block_bytes()` (`kv_q4.cu:668`) and `kv_q4_packed_row_bytes(head_dim)` (`:672`) - answers from the TU that
writes the layout, so a layout change fails a pin instead of silently moving an offset.

**Provenance**: the two K4V4 arms and the split-versus-interleaved comparison arrived in this worktree as uncommitted
lines from a second session that was writing the same two files (its dispatch `ctx_c7ea810f2160` is abandoned while
its terminal was still live). They were read as foreign input, adopted, compiled, corrected in three places - what
`q4_store` actually strides by, a comment that claimed a gather launch it does not perform, and the rotation contract
of the K4V4 leg - and committed together at `938b31dc`.

### The reference block, and why it has no ties

Every value is `a * w`, built from integers only (`hydragen_v2_core_test.cpp:5084-5096`). Per 64-value group `g64 =
(step * kv_heads + h) * (head_dim / 64) + j / 64`: the unit is `w = 2^((g64 % 10) - 13)`, so `w` ranges over
`2^-13 .. 2^-4` and is constant across the group. Per 32-value Q4_0 half, with `k = j % 32`: `a = +1016` (= `8 *
127`) at `k == 0`, and `a = (-1)^k * (16k + 3 + 8 * (g64 % 3))` otherwise, so `19 <= |a| <= 515`. The V block is the
K block negated. Six properties of that law are pinned on the CPU before any device buffer exists (`:5123-5166`):

| Pin | What it buys |
| --- | --- |
| every value is exact in fp16 (`:5132`) | the source the kernel reads is the source the test wrote, bit for bit; no fp32-to-fp16 conversion sits between them |
| every 32-value half has one maximum, at `+1016w` for K and `-1016w` for V, and no two equal magnitudes (`:5137-5151`) | `q4_group`'s tie rule can never be reached, so the writer and the CPU parity mirror are forced to the same `d` (see the tie-rule disclosure below) |
| every `a` is 0 or 3 modulo 8, never 4 (`:5133`) | `x / s = a / 8` is never a `rint` midpoint, so the int8 rounding is never a tie |
| `a >= -889` (`:5134`) | every value lies inside the code grid `(q - 8) * d` = `[-889w, +1016w]`, so the Q4_0 clamp never engages (it would start at `x / d > 7.5`) |
| every value shares its 64-value group's unit (`:5135`) | the group maximum is `1016w` for the INT8 granule and each Q4_0 half holds its own `+1016w`, so both postures see the same maximum in their own granule |
| `8w` and `-127w` are exact fp16 (`:5152-5155`) | the stored scales carry no rounding term in this block, which is what lets the legs assert the clean half-step bounds |

### The bounds, derived from the format

The bounds are asserted per element as strict inequalities and printed with the worst ratio, so the run reports how much
margin a format actually has rather than whether a guessed tolerance happened to cover it. Each one is half a step of
the scale the page stores, and it is the format's own encode path that makes that the right statement.

**int8 plane** (an INT8 page's K and V planes, a K8V4 page's K plane): one fp16 scale per 64 values.
`kv_append_q8_kernel` takes `amax` over the group, stores `sbits = fp16(amax / 127)`, and then quantizes against the
stored value read back - `sf = f32_from_f16(sbits)`, `q = __float2int_rn(x / sf)`, clamped to +127 / -127
(`kv_q8.cu:54-61`). Encoding and decoding share one step, so nothing is lost between them and the error is the rounding
of `x / sf` to an integer, strictly less than half a step because `x / sf` is never a midpoint in this block:

    |x - q * sf| < sf / 2     (asserted per element, hydragen_v2_core_test.cpp:5215-5216, in units of the stored scale)

The block's group maximum is `1016w = 8 * 127 * w`, so `sf = 8w` exactly (pinned at `:5154`), `x / sf = a / 8`, and the
maximum lands on the largest code the format has, `1016 / 8 = 127`, so the clamp never engages. Every `a` is 0 or 3
modulo 8, so each element sits 0 or `3 / 8` of a step from a code and never on a `.5` midpoint.

**nibble plane** (a K4V4 page's K and V planes, a K8V4 page's V plane): one fp16 scale per 32 values. `q4_group`
computes `d = mval / -8` in fp32, picks the codes with `q = rz(x * (1 / d) + 8.5)` clamped to 0..15, and returns
`f16(d)` (`kv_q4.cu:85-92`) - the codes are chosen against the unrounded `d` while the page stores the rounded one, so
the general bound carries a second term: the rounding of `x / d`, plus the stored scale's own distance from `d`, at most
`2^-11 * |d|`, paid at `|q - 8| <= 8` codes of its size:

    |x - (q - 8) * d_stored|  <=  |d| / 2 + 8 * 2^-11 * |d|  =  0.50390625 * |d|

This block's `d` is `-127w`, exact in fp16 (pinned at `:5155`), so the second term is zero and the leg asserts the
clean half step:

    |x - (q - 8) * d| < |d| / 2     (asserted per element, hydragen_v2_core_test.cpp:5254-5255)

with the same midpoint argument as above: `x / d = -a / 127`, 127 is odd and every `|a|` is 3 modulo 8, so the closest
any element comes to a rounding midpoint is `3 / 254` of a step - four orders of magnitude above the fp32 error of the
`x * (1 / d)` product, which is at most `8 * 2^-24` - and `rz(t + 8.5)` is therefore the nearest integer to `t` at
every element of this block.

### What the 12 GB leg measured

**The run.** One 12 GB RTX 30-series card, the production serve stopped for the window under the bench lock, the card
idle. Binary `hydragen_v2_core_test` built from `df15a7ec` out of a `git archive` of the pushed tip: 60,517,920 bytes,
md5 `5bcde7f0135f9fa77a95c68c9c64f08d`, configured Release with `STRATA_ENABLE_CUDA=ON`, CUDA arch `86-real`,
`STRATA_WINDOW_MAX_T=16` and `HYDRAGEN_V2_KERNELS=ON`. The command was `HG_M14_SPLIT_SELFTEST=1 hydragen_v2_core_test
--unit`, and the whole suite answered `== unit: PASS (0 failures) ==`. `[m14 kv_split_planes]` printed eleven `ok`
lines; the numbers below are those lines' numbers, unchanged.

The reference-block pin came back clean on the card, not only on the CPU: 524,288 FP16-exact values, 8,192 tie-free
Q4_0 halves (each half checked in both its K and its V copy), int8 and Q4_0 scales exact, 262,144 cells per plane leg.

| Graded leg | cells | max \|err\| | mean \|err\| | worst \|err\| / bound | bound range over the groups touched |
| --- | --- | --- | --- | --- | --- |
| K8V4 K plane (int8, one scale per 64 values) | 262,144 | 0.1875 | 0.0362449 | 0.7500 against `sf / 2` | 0.000488281 .. 0.25 |
| K8V4 V plane (nibble, one scale per 32 values) | 262,144 | 3.875 | 0.389083 | 0.9764 against `\|d\| / 2` | 0.00775146 .. 3.96875 |
| INT8 K plane (one scale per 64 values) | 262,144 | 0.1875 | 0.0362449 | 0.7500 against `sf / 2` | 0.000488281 .. 0.25 |
| INT8 V plane (one scale per 64 values) | 262,144 | 0.1875 | 0.0362449 | 0.7500 against `sf / 2` | 0.000488281 .. 0.25 |
| K4V4 split K plane (nibble, one scale per 32 values) | 262,144 | 3.875 | 0.389083 | 0.9764 against `\|d\| / 2` | 0.00775146 .. 3.96875 |
| K4V4 split V plane (nibble, one scale per 32 values) | 262,144 | 3.875 | 0.389083 | 0.9764 against `\|d\| / 2` | 0.00775146 .. 3.96875 |

The four comparison legs, on the same block, page table and step array:

- K4V4 K through the interleaved `block_q4_0` layout versus the split nibble plane: 262,144 cells, stored scales
  identical, code bytes identical, worst decode gap 0.
- K4V4 V, the same comparison: 262,144 cells, worst decode gap 0.
- a K8V4 page's K plane versus an INT8 page's K plane: byte-identical over 1,024 rows - 262,144 code bytes and 4,096
  scale words.
- a K8V4 page's V plane versus a K4V4 split page's V plane: byte-identical over 1,024 rows - 131,072 code bytes and
  8,192 scale words.

**What the block's arithmetic predicted, before the run.** Both figures below follow from the block law alone, and the
leg was written against them. On the int8 plane (`sf = 8w`) every non-maximum coefficient is 3 modulo 8, so `a / 8`
sits exactly `3 / 8` of a code step from a code and the group maximum is a code itself with zero error: predicted worst
error `3sf / 8 = 3w`. On the nibble plane (`d = -127w`) the worst distance of `a / 127` to an integer over this block's
coefficients is `62 / 127`, reached at `a = -443`: predicted worst error `62 * |d| / 127 = 62w = 0.488189 * |d|`, which
is 0.9764 of `|d| / 2` and 0.9688 of the general form `0.50390625 * |d|`.

**Both predictions came out to the digit.** The int8 prediction `3sf / 8 = 3w` is the printed 0.1875 at the
predicted 0.7500 of the asserted `sf / 2`: the worst element sits in a group carrying the block's largest unit,
`w = 2^-4`, where `sf = 8w = 0.5` and the bound is 0.25. The nibble prediction `62 * |d| / 127 = 62w` is the printed
3.875 at the predicted 0.9764 of `|d| / 2`: the same `w = 2^-4`, where `|d| = 127w = 7.9375`, the bound is 3.96875, and
the worst element - the coefficient `a = -443` - clears the bound by `1.5w = 0.09375`. The `mean |err|` columns are new
information and nothing here predicts them: this block's law fixes worst cases, not averages, and no mean is claimed
beyond the 0.0362449 and 0.389083 the run printed.

Every group the legs touched stored an exact scale, which is what the printed bound ranges show - `sf / 2` spans exactly
`8 * 2^-13 / 2 .. 8 * 2^-4 / 2` and `|d| / 2` spans `127 * 2^-13 / 2 .. 127 * 2^-4 / 2`, with no rounding term in
either. So the general `0.50390625 * |d|` form derived above was **not exercised** by this run: the stored scale's
`8 * 2^-11 * |d|` term stayed zero because this block's scales are fp16-exact, and that form remains a derivation, not
a measurement.

Two branches of the shipped writers were built away from, and the run confirms neither was reached: no value fell
outside its code grid, so the int8 clamp at `kv_q8.cu:60` and the Q4_0 clamp at `kv_q4.cu:88` never engaged, and no
`|x|` tie occurred, so neither `q4_group`'s larger-value rule (`kv_q4.cu:83`) nor the parity mirror's first-wins rule
(`kv_q4_parity.cpp:70`) was exercised. Both are still untested paths, and a block that reached them would be a different
test.

The nibble margin is thin by construction, not by accident: the scale is fixed by the half's maximum, `|d| = amax / 8`,
so every other value lies within eight steps of the top of a 16-code grid, and a value whose ratio to that maximum
carries a 127 denominator cannot avoid landing near the middle of a step somewhere. That is why the leg asserts
`err < |d| / 2` per element and prints the ratio, instead of asserting an aggregate or a fitted epsilon; 0.9764 is the
margin the card measured, and it is the tightest of the six legs.

### What the section grades, in order

Blocks (d) to (h) of `test_m14_kv_split_planes`, all on one source block, one page table and one step array:

| Block | Legs |
| --- | --- |
| (d) `:5337-5345` | K8V4 K plane (int8) and K8V4 V plane (nibble) from `kv_append_k8v4_split_steps` |
| (e) `:5347-5361` | INT8 K plane and INT8 V plane from `kv_append_q8_steps`, into separate buffers so the cross-layout clauses below still have an untouched K8V4 plane to read |
| (f) `:5362-5380` | K4V4 K plane and V plane (both nibble) from `kv_append_q4_split_steps`. The shipped posture hands this writer ROTATED K and V (`kv_q4.hpp`'s rotation contract), so the leg grades the writer in the basis it is handed; H is orthonormal and its own inverse, so the per-element plane bound holds in the rotated basis and rotating the decoded planes back preserves the error norm |
| (g) `:5382-5402` | the same cells through the non-split `kv_append_q4_steps`: the stored scales, the code bytes and the decoded values of the interleaved `block_q4_0` blocks must match the split nibble plane's, with the worst decode gap asserted to be exactly 0 |
| (h) `:5404-5411` | the two byte-identity claims the split page's byte counts are priced on, measured on one block: a K8V4 page's K plane is an INT8 page's K plane, and a K8V4 page's V plane is a K4V4 page's V plane |

Each graded leg prints cells graded, `max |err|`, `mean |err|`, the worst `|err| / bound`, and the bound's range across
the groups it touched (`:5232`, `:5271`); the comparison legs print the cell count and the worst gap (`:5333`). That is
exactly what the eleven lines above are. The section closes with `sync_check("m14 kv_split_planes")` at `:5412`. The
arms paint every device buffer with 0x5A and allocate 64 bytes past each plane (`kv_q4.cu:566-570`): the extra 64 bytes
are padding so an overrun cannot reach another buffer, and nothing reads them back, so what actually catches a stride or
row-offset mistake is the grading - a cell the writer missed still holds 0x5A, and a 0x5A code graded against a block
built from `a * w` breaks the per-element bound, which is a reported failure rather than a plausible number. The card
reported no failure and no CUDA error.

### The tie rule the block sidesteps

Two quantizers in the tree resolve an `|x|` tie differently, and a reference block with ties would grade them as
disagreeing:

- `q4_group` (`kv_q4.cu:77-93`) resolves a tie to the **larger value**: `if (a > amax || (a == amax && v > mval))` at
  `:83`. That is deliberate - a plain `a > amax` would leave lanes with opposite signs holding different maxima and one
  32-value block with two scales.
- the CPU parity mirror `quantize_block_q4_0_host` (`kv_q4_parity.cpp:65-74`) resolves a tie to whichever maximum it
  reaches **first**: `if (amax < std::fabs(v))` at `:70` keeps the incumbent.

The block is tie-free, so both rules land on the same `d` here. The legs do not compare against the mirror's answer at
all: they compare the stored scale bits against the block's own expected bits (`8w` at `:5212`, the half's maximum over
-8 at `:5249`), so a change to either tie rule cannot move this section either way.

### How it is gated, and what it does not claim

The device legs are opt-in behind `HG_M14_SPLIT_SELFTEST=1` (`hydragen_v2_core_test.cpp:5170-5176`, via
`hydragen::hg_env_bool`): an ordinary `--unit` run grades the reference block, its tie-freeness and the bound
derivations on the CPU, prints `device legs not run (HG_M14_SPLIT_SELFTEST=1 arms them on the card being measured)`
and launches nothing - that is what the code does, read from the tree; the unarmed path has not been executed on
hardware in this lane. That keeps the `[m14 quantized_kv]` section's "Pure CPU / zero-GPU" header true of that section -
`[m14 kv_split_planes]` is a GPU section and is deliberately not folded into that claim.

The code increments carry compile evidence on both files: `ninja -C build-m14l2b-win-rel strata_kernels
hydragen_v2_core_test` rebuilt `kv_q4.cu` with nvcc and linked `hydragen_v2_core_test.exe` at each increment. The only
warnings on `kv_q4.cu` are the 8 `warning C4211` lines from `cudafe1.stub.c`, which the pristine `7138044e` version of
the same file produces under the same flags, and none lands on an added line. The receipt above is stronger than that:
it is the same tip (`df15a7ec`) built and then executed on the card with the variable set.

What the eleven lines do **not** claim: they grade append arithmetic into pages, nothing else. No serve boot was
involved in them, no attention kernel read the pages they wrote, no graph was captured, no tokens/second or VRAM number
was taken, and no full-vocabulary KL was run. A page that decodes inside half a step of its source is a necessary
condition for a split posture, not the posture's cost or its end-to-end behaviour.

### Claims this section retires, and what still is not run

Four statements in this report were true when they were written and are amended in place rather than deleted: the
Phase 1 "Not run" bullet, Stage 2.2's "Not certified by this pass" line, the "Left for Phase 2" bullet, and this
section's own first title, which said the harness was armed and compile-verified but not yet run. All four named the
same missing check - split append against an FP16 reference - and that check has now run on the 12 GB card. What is
still not run, after this section:

- the attention side: no `qsa_decode_attn` / `qsa_prompt_attn` split-mode run, so no attention kernel has read a page
  this section graded; no graph capture of the split append; no full-vocabulary KL.
- the other certified shape: the leg ran at the compiled Flash-Next geometry (`kv_heads` 2, `head_dim` 256). Stage 2.2's
  "the 35B shape" line is still open.
- the INT8 byte-identity boot against `7d875cf0`, and the drafter greedy-equivalence receipts, both still open.
- the cost side: no same-day tokens/second and VRAM comparison of a split boot against an INT8 boot of this build, which
  is what this report's byte ledger is a prediction of.
- the branches the block avoids: the int8 and Q4_0 clamps and both tie rules, none of which this block reaches.

What is closed: the arithmetic of the shipped split append writers, graded against a block whose own law is pinned
before the launch, on the card - both derived worst-case errors confirmed to the digit, and the two byte-identity
claims the split page's byte counts are priced on now measured instead of inferred.
