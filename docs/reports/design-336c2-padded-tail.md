# §336-C2 option 1 pre-stage — padded tail segment inside one chunk, boundary rows keep the shipped `M`

Design note only. No engine code changed. Written because the width probe (`docs/reports/report-336c2.md` §4) proved that widening the boundary chunk moves the checkpoint bytes, so the single pass must stop the *row-parallel* work at the boundary too.

## Shape

One chunk, one layer loop, one expert-tier borrow. Inside each layer the body runs over two row ranges:

```
range A  rows [0, snap_at)        snap_at = 2368 = the shipped third-chunk row count  -> every GEMM at M = 2368
range B  rows [snap_at, snap_at+PAD)   PAD = ceil(tail, pf_wmma_min_) = 64 for tail = 58
         real rows = 58, pad rows = 6
```

Range A's launches take the same `M`, the same base pointers (`p.x + r0 * stride`) and the same weight tensors as the shipped third chunk, so every projection, gate, conv, recurrence, expert combine and PLE postop for rows ≤ boundary is bit-identical to the shipped run. Range B is a separate launch into disjoint buffer slices and cannot touch rows ≤ boundary. `++pf_stats_.chunks` still fires once per chunk, and the tier is borrowed once for the chunk and returned after range B — the two-range build's `+402,946 streamed blobs/request` came from returning the tier at the end of range 1 and re-acquiring it for range 2, which this shape does not do.

The durable-slice lift (`snap_gdn` / `snap_qsa` / the PLE history copy) stays where it is: at the end of range A, before range B touches any state. The completeness assertion (`gdn == n_gdn_`, `qsa == n_qsa_`, `ple == 1`) is unchanged.

## The mask, site by site

Two row counts run side by side through the layer body: `n_pad` (64) for the dense GEMMs that refuse below `pf_wmma_min_`, and `n_real` (58) for everything that touches durable state, routing, pages or logits.

| # | site | why it is dangerous under padding | mask |
|---|---|---|---|
| 1 | `mm_native_f16` / `bfmm` dense projections (`bulk_prefill.cpp:1505`, `1632`, `1900-1909`) | they refuse below `pf_wmma_min_ = 64`, which is the whole reason for padding | `M = n_pad`; pad rows' inputs zeroed once at pass open |
| 2 | shared-expert fast path (`2257`) | same `pf_wmma_min_` gate | `M = n_pad` |
| 3 | `gdn_conv_l2` (`pf_ffn.cu:400-406`) = `gdn_conv_w_kernel` **+ `gdn_conv_hist_kernel`** | the history fold reads `qkv[(T-3+k)*C + c]` — the **last three rows of the range**. A padded call folds pad rows into the durable conv history | conv part at `n_pad` (row-parallel: pads trail, and the `p0/p1/p2` window only affects rows *after* a pad, of which there are none); history fold at `n_real` |
| 4 | `gdn_rec_cols_pipe` (`pf_ffn.cu:408-413`, kernel `249-309`) | state is held in registers `s[GDN_RPG]`, read at `262`, written back at `308`, mutated once per token in `for (t = 0; t < T; ++t)` — a pad row advances the durable recurrence with garbage | `rows = n_real`. The kernel's only other `T` dependence is the `if (t + 1 < T) fetch(t + 1)` prefetch guard, so a 58-row call is bit-identical to the shipped row-at-a-time sequence |
| 5 | `gdn_out_norm_f16` (`415-419`) | launched `dim3(rows, hv)`; with the recurrence at 58 rows, `p.y` for rows 58..63 was never written | `rows = n_real`, so `p.xh` pad rows keep their zeroed value instead of uninitialised memory |
| 6 | `native_qsa_indexer_append_batch` (`2136`, `2139`, `2143`) | rotates completed 4-cell blocks at `pos_base + 4*b` and keeps the spare at zero; `n = 64` rotates a 15th block built from pad rows and moves the spare | `n = n_real`, `p0 = pos0 + snap_at` as today |
| 7 | QSA attention page writes (`1947-1948`, `pw.pre_key` / `pw.pre_value`) | a pad row writes a garbage KV cell into the open partial page | row loop over real rows only. The seal loop (`hydragen_v2_serve.cpp:1546-1560`) already counts pages from `take + tail`, so it needs no change |
| 8 | PLE postops (`1916-1955`: `ple_postops_batch` `1923`, `ple_block_projected` `1938`, `ple_history_advance` `1940`/`1955`) | advances `c.ple.hist` once per row | `ple_postops(snap_at, n_real)` |
| 9 | router + MoE (`2234-2235`: `bfmm(... router_logits ... n)`, `native_router_top10_multi(..., n, s)`) | pad rows carry garbage router logits and top-10 into experts that may not be resident — that is exactly the blob streaming this lever exists to remove | router and expert combine over `n_real`; only the dense shared-expert GEMM pads |
| 10 | head + logits (`2844-2899`) | `rows` is built over `n` (`2846`) and force-appends `n - 1` (`2848`); with a padded `n` a pad row is selected and `on_logits(cb_ctx, pos0 + pad_row, ...)` (`2899`) fires past the end of the prompt | build `rows` over `n_real` and force `n_real - 1`. The head GEMM's `M` is `HT` (the selected count), already real-row sized |
| 11 | `gdn_gates_kernel` (`pf_ffn.cu:178-188`, launcher `393-398`) | row-parallel; pad rows write garbage `gate`/`beta` | no mask needed — the recurrence at `n_real` never reads rows ≥ `n_real` |

## Pad-row hygiene

Zero the pad rows of the pass's per-row activation buffers **once at pass open** (the buffers are allocated there). Every padded GEMM then reads finite inputs and writes finite outputs into pad rows, so no NaN/Inf reaches the tensor cores and no per-layer re-zeroing is needed. The only consumers of pad-row outputs are other padded GEMMs; every durable consumer is masked to `n_real` above.

## What must be added to the kernel surface

`gdn_conv_hist_kernel` sits in `pf_ffn.cu`'s anonymous namespace and is only reachable through the fused `gdn_conv_l2`, which always folds the history at the range's own `rows`. Option 1 needs the fold decoupled: add `v2ffn::gdn_conv_hist(float* hist, const float* qkv, int64_t rows, int channels, cudaStream_t s)` as a launcher for the existing kernel, call `gdn_conv_l2(..., n_pad, ...)` and then `gdn_conv_hist(..., n_real, ...)`. The second call overwrites `hist[c*3+0..2]` with rows `n_real-3 .. n_real-1` — the same three values, read the same way, as an unpadded `n_real`-row call.

## Expected cost, and the clause it buys

Range B costs a second pass over the dense weights per layer (dequant + read at `M = 64`) — order 60-100 ms per request on the 3060 Ti — against the 735 ms tail window it removes, and it keeps `chunks` at the shipped count. The width probe also shows that simply widening the chunk is not free even ignoring correctness: chunk 8192 ran `7843.6 ms (2129.6 tok/s)` against chunk 7168's `7117.4 ms (2346.9 tok/s)` for the same 16,704 rows.

## Rule #4402

All of it stays behind `HYDRAGEN_V2_BULK_TAIL`. With `=0` the pass stops at `take`, no range B exists, no padded launch happens, and the shipped path (chunk stops at the boundary, window path takes the tail) runs byte for byte as at `dc5b2a0e`.
