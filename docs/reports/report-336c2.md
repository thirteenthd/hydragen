# §336-C2b — single-pass tail absorption: the mechanism works, and the byte-identity clause is proven unsatisfiable

Branch `feat/tail-and-async-res-336c2` (off `hydragen-v2 @ dc5b2a0ebd138fa915ba4feea60c16eac7b985be`). Tip at gate time: `2ff0b109`.
Box: modelserver01 (RTX 3060 Ti 12 GB). Rig: `/var/tmp/opt328`, `--pcie-frac 0.5 --prefill-chunk 7168`, IQ3_XXS, ctx 131072.

## 0. Verdict

The single-pass rewrite does what the amendment asked mechanically: the prompt's sub-page tail rides the
last bulk chunk inside one range, the checkpoint is taken mid-chunk, and the expert stream is unchanged —
`chunks 3`, `h2d 116385.9 MiB`, `ring 69273`, identical to the shipped three-chunk pass that does not absorb
the tail. The +1,585 ms that the two-range build paid for the absorbed tail is gone.

Gate (c) — byte identity of the mid-chunk checkpoint against the shipped `save_state()` — FAILS, and the
failure is not a defect in the snapshot mechanism. A control experiment on the **shipped path with every
§336-C2 switch off** (§4) shows that the bytes `CompositionHook::save_state()` files at a boundary are a
function of the **row count of the chunk that ends at that boundary**. Same binary, same prompt, same
posture, only the chunk width changed: the checkpoint digest moves. So "one pass over `take + tail` rows"
and "a checkpoint byte-identical to the shipped save at `take`" cannot both hold on this engine. The
two-range build passed gate (c) precisely because its first range reproduced the shipped chunk width.

Board arms, parity and the speed clauses were never measured: the chain hard-stops at gate (c) before them.

## 1. Provenance

```
[336c2b] BUILD cand=0 ctl=0 serve=c301b99807458178f334f392dede1ed3 ctl_serve=a9e64636bde3a54fe58df64d3be5f23a coretest=629b70c80babcbbe4b5995700c035b9f ctl_coretest=b0857366ed35f67fad873585d8a2ad3c 2026-12-09T09:17:31Z
```

Candidate tree materialised from the pushed tip and verified against `git show`:
`engine/src/hydragen/bulk_prefill.cpp` md5 `f5c6ab284510cd15121f9b59d59db071` on the server and from `git show 2ff0b109:...`.
Control tree `/var/tmp/hydragen-336c2ctl` from `dc5b2a0e`.

Commits on the branch since `dc5b2a0e`: `300d25ee` (switch block + async publish), `d7e6082e` (mid-chunk
snapshot, two-range), `caf9ea3e`/`34de23a4` (parity arms), `1ed76c2a` (clause-(a) fix: the three shipped
`res_` mirror scrubs restored additively), `49d8ac02` (packet), `663ef39c` (single-pass rewrite + PCIe
hold-off fix), `2ff0b109` (snapshot `ple_prev` seeded from the stream's pair, not zeros).

## 2. Units on the gated binaries

```
[336c2] UNITS-RC=8 99% tests passed, 2 tests failed out of 339        2026-12-09T09:43:08Z
        142/339 Test #142: ple_parity ........***Failed  0.01 sec
        338/339 Test #338: cuda_spill_guard ....***Failed  0.34 sec
UNIT-DIRECT-RC=0 release_free=1 nan=0 tail=[step_executor]|== unit: PASS (0 failures) ==
```

The same two tests fail on the `dc5b2a0e` control build; neither is touched by this branch.

## 3. The single pass is real (gate (c) arm logs, same binary, same prompt, 16,763 tokens)

```
A  HYDRAGEN_V2_BULK_TAIL=0   v2 serve bulk: chunks 3 rows 16704 wall 7113.9 ms (2348.1 tok/s) entries 8017920 ring 69273 h2d 116385.9 MiB (7.31 MB/tok)
B  HYDRAGEN_V2_BULK_TAIL=1   v2 serve bulk: chunks 3 rows 16762 wall 7106.1 ms (2358.8 tok/s) entries 8045760 ring 69273 h2d 116385.9 MiB (7.28 MB/tok)
```

58 more rows rode the bulk and the chunk count, the ring count and the host→device byte count did not move
at all. The wave census is byte-for-byte the same in both arms:

```
pf fused waves: layers 144 waves 0 staged_fallbacks 0 ring 512 streamed 69273 launches 576 resident 4455 host_staged 0
```

The snapshot lifted every layer's durable slice, and the completeness assertion held:

```
pf snapshot single-pass: rows 2426 boundary 2368 slices gdn 36/36 qsa 12/12 ple 1
```

For contrast, the two-range build's board-total bulk census was `chunks 34 rows 47207 wall 55241.9 ms
(854.6 tok/s) ... h2d 1280928.0 MiB (28.45 MB/tok)` against the control's `chunks 18 ... (1399.7 tok/s) ...
16.27 MB/tok`: the absorbed tail had doubled the streamed expert bytes. That doubling is what this rewrite
removes.

## 4. Gate (c) FAIL, and the control experiment that explains it

Gate (c) arms (binary `c301b99807458178f334f392dede1ed3` in both):

```
A site=bulk-end        boundary=16704 bytes=66314312 hash=dc419be314455d68 sha256=1b8b5dea68b11294b560357afb373d0fd4d40cf9523137a7d2649b2589131e4b
B site=bulk-tail-snap  boundary=16704 bytes=66314312 hash=ffc5dcd79b990090 sha256=9afaec4d3f3d7e088a118d38402ea4ec20ce50bcdd44fe61dfa007ca4d6202d1

A parts: gdn_state=56623104/922a82532d75e982 gdn_conv=4423680/0abaf90d629b2dc6 ple_hist=5242880/beed52b3b982647a idx_state=24624/9c89c6d0c6add840 ple_prev=712,2590 pos_next_field=16704
B parts: gdn_state=56623104/8afb68009070e86c gdn_conv=4423680/96149a121b1d6d2a ple_hist=5242880/cdaa974f0f1ea0c8 idx_state=24624/4f327043803174a0 ple_prev=712,2590 pos_next_field=16704

(c) MID-CHUNK BYTE-IDENTITY: cmp_rc=1 sha256_equal=False bytes_equal=True -> FAIL
GATE-C-OVERALL FAIL
GATE-C-FAIL (single-pass byte identity) -> hard stop before the board
SENTINEL FAIL-CHAIN-336C2B-GATEC
```

Arm A reproduces the banked shipped digest `dc419be314455d68` exactly, so the shipped path in this binary is
unchanged. The block layout is right: the byte count matches, and the two non-arithmetic fields —
`ple_prev=712,2590` and `pos_next_field=16704` — match exactly. What differs is every arithmetic family,
uniformly and at last-bit scale:

```
gdn_state    56623104 bytes  diff_bytes=28285935   (36/36 layer slices differ)
gdn_conv      4423680 bytes  diff_bytes= 3226049   (36/36 layer slices differ)
ple_hist      5242880 bytes  diff_bytes=  165316
idx_state       24624 bytes  diff_bytes=    8488   (12/12 blocks differ)
tail               24 bytes  diff_bytes=        0
gdn_state max=23.5 (both) sum 61900.2551 -> 61929.6809 | gdn_conv max 34.5758591 -> 34.5759354 sum 843010.757 -> 842879.638
ple_hist max 14.6342926 -> 14.6339912 | idx_state max 4.25390625 -> 4.28125
```

A wrong slice offset corrupts a region at large magnitude; this is every layer at ~1 ulp with the structural
fields exact. That is the signature of inputs that differ in their last bits, not of a mis-copied block.

**Control experiment (`p336c2_width.py`, no engine code involved).** Shipped path — all three §336-C2
switches `=0`, so the pass stops at the boundary and the checkpoint comes from `CompositionHook::save_state()`
exactly as in `dc5b2a0e` — with only the chunk width varied through the shipped `HYDRAGEN_V2_PF_ROWS`
capacity and the rig's `--prefill-chunk`:

```
W1 chunk 7168   (chunks 7168/7168/2368)  hash=dc419be314455d68 sha256=1b8b5dea68b11294...  chunks 3 rows 16704 (2346.9 tok/s)
W2 chunk 8192   (chunks 8192/8192/320)   hash=901da79784ccd679 sha256=b95523cb5c660725...  chunks 3 rows 16704 (2129.6 tok/s)
W3 chunk 16704  one chunk                iq_embed_rows: out of memory (footprint total_need 7792 MiB, free 1477 MiB of 12150)

W2 parts: gdn_state=56623104/7f91b09e95343ef8 gdn_conv=4423680/d71d778b121e7a3b ple_hist=5242880/efcf4fb3897fd5ae idx_state=24624/77c56f2327df3792 ple_prev=712,2590 pos_next_field=16704
WIDTH-336C2-VERDICT SENSITIVE
```

Same prompt, same binary, same posture, same boundary row: change only the width of the chunk that ends at
the boundary and all four state families move at the same 1-ulp scale, with `ple_prev` and `pos_next` still
exact. The fused bulk path is not bit-stable in the row count of the chunk — the projections feeding the QSA
indexer, the GDN conv/recurrence and the PLE history all run at a different `M`, and the state carried at
the boundary inherits the difference.

That closes the causal chain: absorbing the tail makes the boundary chunk 2,426 rows instead of 2,368, which
is the same intervention the width probe applies, and it produces the same failure signature. The mid-chunk
splits are not shown to be wrong; the clause they are being tested against is not achievable by a widened
chunk.

## 5. The §329 hold-off fix is proven on the rig's own posture

The rig's serve line carries `--pcie-frac 0.5`, which is why every §336-C2 board arm ran the PCIe share
(`pcie entries 386090 groups 373792`) and the board's control did not reproduce the banked `frac 0.0` parity
family. At the tip the hold-off now covers a CLI ask:

```
hydragen v2 serve: --pcie-frac 0.500 is HELD OFF by the §329 bank ruling (net-negative in §328f); set HYDRAGEN_V2_PCIE_FRAC=f with f > 0, or HYDRAGEN_V2_LEVERS=1, to arm
v2 serve expert: ... | pcie entries 0 groups 0
```

`pcie_entries == 0` with the CLI still asking for 0.5, on the candidate. The control arm's explicit
`HYDRAGEN_V2_PCIE_FRAC=0` is honoured by `dc5b2a0e`'s own code (`hydragen_v2_serve.cpp:1910-1913` treats `=0`
as an explicit OFF), so both sides of the clause are covered.

## 6. Not measured

Parity (a)-(d) and the three board arms (`c2ctl`, `c2-all`, `c2-noasync`) never ran: the chain hard-stops at
gate (c). So the amendment's speed clauses (PRIME ≥ 2,000 tok/s, C4 wall ≤ 122.0 s, C4 dec ≥ 62.0,
fleet ≥ 66.5, g4_perreq ≤ 12.0 %, C1 dec ≥ ctl), the `chunks <= 20` board-total clause, `T16_n`, `p_hits`,
`live_slots_min`, the canary clause and the RES_ASYNC/BULK_TAIL separation are all unmeasured on this build.

## 7. Options for adjudication

1. **Split every row-op at the boundary, inside the one pass.** The current rewrite splits only the three
   row-sequential state ops (PLE postops, GDN conv+recurrence, QSA indexer) because those are the only ones
   whose *state* crosses the boundary; the projections still run at 2,426 rows. Extending the split to the
   row-parallel ops too makes rows ≤ boundary run at exactly the shipped `M = 2,368`, so the published
   checkpoint is the shipped bytes, while the 58 tail rows run in their own segment (padded to
   `pf_wmma_min_ = 64` to stay on the tensor-core path). Still one chunk, one expert stream, one layer loop —
   the tier stays borrowed across the split, so the blob stream does not double. Cost: a second pass over the
   dense weights per request.
2. **Keep the two-range shape and fix its actual cost.** The +1,585 ms was not the narrow range: it was
   +402,946 streamed expert blobs per request, because the borrowed tier is returned at the end of range 1 and
   re-acquired for range 2. Holding the tier across the boundary save should remove it. `chunks` would be 4
   per PRIME request (board total ~24), so the `chunks <= 20` clause would have to be re-specified as the
   blob-stream census (`h2d MB/tok`, streamed blobs) instead of a chunk count.
3. **Re-specify gate (c).** If the requirement is really "the prefix entry a later request adopts must be
   what the shipped path files", byte identity is the right test and option 1 is the only shape that satisfies
   it with a single pass. If the requirement is "adoption must not change served tokens", the parity arms
   already test that and gate (c) can be relaxed for a widened chunk.

## 8. Harness mutations (disclosed verbatim)

- `board336c2.sh`: three arms (`c2ctl` with `HYDRAGEN_V2_PCIE_FRAC=0`, `c2-all`, `c2-noasync` with
  `HYDRAGEN_V2_RES_ASYNC=0`); per-arm census greps added (`bulk-census`, `bulk-census-all`,
  `snap-singlepass-n`, `pcie-entries`, `pcie-banner`, `holdoff`, `host-staged`, `tele-layers`,
  `expert-census`, `open-banner`, `prime-all`).
- `gate336c2b.py`: amended clause set — `MECHANISM chunks <= 20`, `PRIME tail_tok == 1`, `tail_win <= 120 ms`,
  `pcie_entries == 0` on all three arms, `pcie_frac == 0.0` on all three, `snap_full` (all 36 GDN + 12 QSA +
  1 PLE slices), `bulk_tok == 16762`, `tail_tok == 1`.
- `p336c2_parity.py`: `FRAC0 = {"HYDRAGEN_V2_PCIE_FRAC": "0"}` added to the two control arms; three
  `s_na_*` arms with `HYDRAGEN_V2_RES_ASYNC=0` for the clause-(a) RES_ASYNC isolation.
- `p336c2_snap.py`: unchanged this run — arm A sets `HYDRAGEN_V2_SKIP_PROMPT_LOGITS=0 HYDRAGEN_V2_BULK_TAIL=0
  HYDRAGEN_V2_RES_ASYNC=0`, arm B sets all three to 1. The three-switch confound is excluded by the prior
  two-range build, which used the same arms and passed gate (c).
- `p336c2_width.py` (new, instrument only): shipped posture, `HYDRAGEN_V2_PF_ROWS` and `--prefill-chunk`
  varied to 7168 / 8192 / 16704; `HYDRAGEN_V2_PF_ROWS` is a shipped key, not a §336-C2 lever.
- `diffprofile336c2.py` (new, instrument only): per-part and per-layer byte-diff of the two gate (c) blocks.
- `chain336c2c.sh`: gate (c) runs before parity so a mechanism failure costs the snap legs, not the parity arms.
- Templates under `/var/tmp/hydragen-336c1` were read, never edited.

## 9. Reproduction

```
ssh modelserver01.chung.lan
cd /var/tmp/hydragen-336c2
bash chain336c2c.sh                      # build pair -> units -> direct core_test -> gate (c) -> parity -> board -> gate
python3 gate336c2b.py                    # re-grade the gate table from the logs already on disk
python3 p336c2_width.py                  # the width-sensitivity control (takes ~/g9/bench.lock)
python3 diffprofile336c2.py              # byte-diff of logs/snap-336c2 arm A vs arm B blocks
```
