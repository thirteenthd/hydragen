# §337 — decode-window CUDA graph (T=1..4, zero wait nodes) + lazy indexer gather: NO MERGE (10 / 47 clauses)

Branch `feat/dec-graph-337`, off `origin/hydragen-v2 @ 811df2e1`, tip `56581d7c`. Three files touched:
`engine/include/hydragen/composition.hpp`, `engine/src/hydragen/composition.cpp`,
`engine/src/hydragen/hydragen_v2_serve.cpp`. The ledger is not touched (Coordination owns it). Nothing was
merged; `hydragen-v2` is unchanged.

## 0. Verdict

**NO MERGE.** The mechanism does exactly what it was designed to do and every mechanism clause passes; the
speed bars are missed by 0.5 to 1.1 units, and two mechanism clauses miss by a hair.

```
FAILS g337-cand=10  FAILS g337-ctl=0  FAILS shared/parity/units=0  TOTAL=10 / 47 clauses
VERDICT: NO MERGE. failing clauses: [
  'GRAPH g337-cand: v2 tele win exec <= 2.0 ms/window',        # 2.03 vs 2.0  (ctl 5.79)
  'GRAPH g337-cand: idx_gathers <= 2000',                      # 2,280 vs 2,000 (shipped ~190,000)
  'SPEED g337-cand: T=1 host <= ctl - 1.5',                    # -0.99
  'SPEED g337-cand: C1 dec >= ctl + 3.0',                      # +2.5
  'SPEED g337-cand: T=4 host <= ctl - 2.5',                    # -1.56
  'SPEED g337-cand: T=4 GPU <= ctl - 2.0',                     # -1.62
  'SPEED g337-cand: C4 wall <= ctl - 4.0',                     # -3.3
  'SPEED g337-cand: C4 dec >= ctl + 2.5',                      # +1.4
  'SPEED g337-cand: C4 fleet >= ctl + 2.5 (target >= 68.5)',   # +1.8 (68.1)
  'SPEED g337-cand: g4_perreq <= ctl (target <= 12.5)' ]       # 14.24 vs 13.87
```

What passed: parity 6/6 byte-identity plus both banked families, units (337/339, failing set exactly
`{#142 ple_parity, #338 cuda_spill_guard}`), all 16 INTEGRITY clauses on both arms, PRIME 2011.7, and 5 of
7 GRAPH clauses — `spin_wait_nodes=0`, `active_keys=4`, `captures=4`, `replays=197,040`,
`repatch_failures=0` with `eager_fallbacks=0`.

The load-bearing number: **`v2 tele win exec` fell from 5.79 to 2.03 ms/window (-3.76) but the window wall
fell only from 34.01 to 32.73 ms host (-1.28), because `pub_wait` rose from 12.03 to 14.05 (+2.02).** The
graph removed the host launch cost inside `exec`; the window was not waiting there. See §8 and §12.

## 1. What the lever does

**(1) Lazy indexer gather.** The shipped block front calls `gather_indexer` once per QSA layer per ROW per
window (12 QSA layers x T rows, every window; ~190,000 launches over a paired board arm). The gather copies
the arena's dense indexer rows into the stream's private `idx_pooled` ring, and those rows only move when the
page tables the ring names move. `begin_window` now gathers once per QSA layer per **dirty** stream, and
dirtiness is tracked where the tables change:

- `update_pages` compares the page list against what it last saw — a mapped index that now names a different
  page, **or a list that grew** (a radix dedup appends the owner's id for a page this stream never processed,
  `hydragen_v2_serve.cpp:470`, and those rows exist only in the arena);
- `load_state` (a serialized restore) dirties;
- the serve path calls the hook's new public `invalidate_indexer(stream_id)` after a successful bulk prefill
  pass, because `bulk_prefill.cpp` writes `idx_pooled` directly (`:2129/:2168/:2171/:2208`) and that file is
  outside §337's authorized set.

**(2) Decode-window CUDA graph, T=1..4.** `execute` is split at the three D2H publish copies:
`execute_pre_body` (layer start through the copies) is the capturable half; `post_publish` (the publish
`cudaEventRecord`, then the shared expert on its own stream) stays eager. That split keeps every event record
outside a graph — an event recorded inside a capture is capture-scoped and the host
`cudaEventSynchronize` on it fails (the §334 lesson, "fetch layer 0: the publish event failed") — and keeps
the pool's wall overlapping the GPU. The split is faithful: the call sequence of the shipped `execute()` and
of `execute_pre_body` + `post_publish` is identical (compared token-by-token against
`git show 811df2e1:...composition.cpp`; the only diff is two tokens of one shared-expert argument expression
that straddles the split).

`DEC_GRAPH` is inert unless `IDX_LAZY_GATHER` is on (`dec_graph_enabled()`), because `gather_indexer`'s block
count is `pos / sh_.idx_block`, a host scalar derived per window that a capture would bake as a constant.
With the gather outside the graph, nothing inside a capture reads a per-window host scalar.

The per-layer residency-mirror upload inside the `route_prior_top10` block is gated off when the lazy gather
is on (`fcee8dec`): `begin_window` already pushed the mirror for the window, and a memcpy captured from a host
fill that only runs during capture would replay stale bytes. At `HYDRAGEN_V2_IDX_LAZY_GATHER=0` the shipped
site is unchanged.

## 2. The premise conflict, and the Option A ruling

The spec keyed the graph cache on per-stream identity and prescribed recapture on a signature miss. A smoke
run on the first implementation (`/var/tmp/hydragen-337/logs/smoke-run.log`, kept as the premise-conflict
evidence) measured the consequence: 3 streams took 3 full 48-layer captures (3,489 nodes), so `captures`
tracks stream churn and every row move costs 48 capture+instantiate calls inside a window span. Question
`msg_0e98357b89ef`; ruling `msg_0730a04c05cf` approved **Option A** — capture once per (T, layer) for the
hook's lifetime and rewrite the per-stream pointers by value at replay — as strictly superior architecture,
not as a gate rescue, with four Architect requirements and a new binding clause `repatch_failures == 0`.
Amendment banked in ledger §339 (`f8deebda`).

Mechanism as built:

- **Capture.** After `cudaStreamEndCapture`, every kernel node's parameter storage is copied and scanned for
  the per-stream values a capture bakes, matched **by value**; parameter sizes come from `cuFuncGetParamInfo`.
  The driver entry points (`cuGraphKernelNodeGetParams_v2`, `cuGraphExecKernelNodeSetParams_v2`,
  `cuFuncGetParamInfo`) are `dlopen`'d from `libcuda.so.1` and never linked, so an arm that never sets the
  switch gains no dependency.
- **The dynamic surface is 11 slots per row**: the three GDN state slices, the five QSA indexer/page-table
  pointers, the pinned host state block `&qsa.host`, the PLE history ring, and one VALUE slot —
  `QsaState::max_cells`, which `native_qsa_indexer_append` is handed as an int64 at `composition.cpp:1868`.
  Everything else in a captured argument is a fixed window buffer address or a pool arena base
  (`st.k_q = kv_->arena_base(...)` at `:672` is the same value for every stream), or a by-value model-wide
  struct (`RopeScaling`, `PleWeights` — whose device pointers come from the dense weight table, not per
  stream).
- **Assertions at capture**, per the ruling: every pointer value `>= 0x100000`, and no two dynamic fields
  share an address across rows or across fields — a shared value makes a by-value match ambiguous and a patch
  would write one row's pointer over another's. The value slot is exempt from both (it is legitimately equal
  across rows, and legitimately 0 on a GDN layer, which has no indexer), and is matched only inside a
  parameter that is exactly 8 bytes, so it can never land on a field of a wider by-value struct.
- **Replay.** `begin_window` computes `win_sig_`/`win_shape_` once. A layer compares `last_sig == win_sig_`
  FIRST, so a steady-state window issues ZERO patch calls; a moved signature patches only the nodes whose
  stored bytes actually changed. `repatches` counts the layers that patched; `repatch_failures` counts the
  layers where a parameter could not be located or patched — such a layer marks itself bad and runs eager,
  per the binding clause.
- **`unbind_stream()` clears `last_sig` only**; graphs are destroyed in `close()`. A replay cannot slip past
  that: the signature mixes in the row's `stream_id`, so even if the allocator hands a new stream the same
  addresses, the signature moved and the patch runs.
- **`graph_shape` gates only what changes WHICH BRANCHES launch** (`kv_rot`, `kv_hybrid`, `kv_q4`, `kv_int8`,
  `kv_mode` per row, plus GDN dtype, PLE open, route prior).
- A capture that invalidates the stream hard-fails the run (`cudaStreamQuery(s) ==
  cudaErrorStreamCaptureInvalidated` -> `failed_ = true`); a layer that merely falls back to eager on a
  healthy stream is benign. Capture mode is `cudaStreamCaptureModeThreadLocal`.

Three defects were caught by smoke before any board arm ran, each one a real bug:

1. `03412b7c` first Option A build: the shape hash mixed per-stream constants (`max_cells`, `n_pages`,
   `idx_pooled_rows`, rope tables), so every window whose row set moved was vetoed — smoke showed
   `replays=1152` against `eager_fallbacks=2304`. Fixed in `a7600dd0`: the shape mixes only branch selectors,
   and the one per-stream scalar that reaches a kernel by value rides the edit table as slot 10.
2. `a7600dd0`: the capture assertion rejected `max_cells == 0`, but a GDN layer has no indexer, so the value
   slot is legitimately 0 — capture refused at T=1 layer 0 (`captures=0`). Fixed in `30ce5735`: zero is legal,
   assert only that the value is not an address.
3. `56581d7c`: the lazy gather dirtied on a page index that changed identity but **not** on a list that grew.
   A radix dedup appends the owner's id for a page this stream never processed, whose rows exist only in the
   arena; the prefix compare cannot see a change at the tail. Found by reading the serve path, fixed before
   the first board arm; smoke `idx_gathers` went 36 -> 72 for 3 streams.

## 3. The parity-posture ruling (new banked fact)

The pre-registered gate says parity is scored "on 8c14097c/5994c3dc". The first parity run FAILED clause (a)
pinned. A 4-arm probe (`probe337.py`, `logs/parity-probe-337.json`, `logs/nohup-probe.log`) settled the cause,
all arms pinned `STRATA_ROUTE_PRIOR=0.8`, 4 x 8,192-token GEN prompts, `Random(334)`, `--max-new 32`:

| arm | `sha256_T` |
|---|---|
| ctl `811df2e1`, §336-C2 keys explicitly 0 | `8c14097c925655ef` — the banked family |
| candidate, §337 keys 0 + C2 keys 0 | `8c14097c925655ef` — byte-identical to ctl and family |
| ctl, **shipped** posture (C2 default-ON), run twice | `16cfd81151f4e808` then `30dd34eb3bab72bd` |
| candidate, §337 keys 0, shipped posture, run twice | `2b48b41e819b95f1` then `6f6a8c51ea1ddb3a` |

**The unchanged control is not byte-reproducible run-to-run in the shipped posture at `811df2e1`.** That
commit carries §336-C2 default-ON (banner: `336-C2 switches - SKIP_PROMPT_LOGITS 1 BULK_TAIL 1 RES_ASYNC 1`),
and §336-C2's own parity JSON already showed the C2-ON path moved the digest (its full arms were `93ebe5f5`
pinned / `e2691f61` unset, and its clause (d) was NaN-only by design because `BULK_TAIL` is not bit-stable at
the boundary cell). So a byte-identity clause is unsatisfiable in shipped posture for ANY candidate. With the
C2 keys explicitly 0 the run reproduces and lands exactly on the banked family.

Ruling `msg_6fb22ffe876e` (Coordination, disclosed: the Architect's turn errored before answering; follows the
banked `HYDRAGEN_V2_PCIE_FRAC=0`-pin precedent; banked in ledger at `55a075f7`): the (a)/(b)/(c) byte-identity
arms pin `HYDRAGEN_V2_SKIP_PROMPT_LOGITS=0 HYDRAGEN_V2_BULK_TAIL=0 HYDRAGEN_V2_RES_ASYNC=0` explicitly on BOTH
binaries, both postures; the 5-prompt full arms stay in shipped posture scored 0-NaN + census only. Gate text
and thresholds unchanged. Attempt-1 evidence preserved in `logs/parity-attempt1-c2on/` (22 files, including
the `s_ctl_pin`/`s_off_pin` `.err` pairs carrying the C2 banner lines and both digest pairs).

## 4. Build provenance and binary identity

Both trees built on the Linux RTX 3080 Ti 12 GB test host (RTX 3080 Ti 12,288 MiB, `nvcc` 13.1, `CMAKE_CUDA_ARCHITECTURES=86-real`) with one
shared flag line; candidate tree `/var/tmp/hydragen-337` at `56581d7c`, control `/var/tmp/hydragen-337ctl` at
`811df2e1`. Build-status law: `${PIPESTATUS[0]}` plus the `[N/N] Linking CXX executable` line, not `tail`'s
status.

```
[337-build] TARGETS-RC=0 serve=7ab0161fdb6e65a0c5901280bbab873c coretest=74ea3098b7a49fa06042248ee87e7e9e 2026-12-09T14:55:07Z
[337-build] LINK-LINES=12
[337-build] FULL-RC=0   serve=7ab0161fdb6e65a0c5901280bbab873c coretest=74ea3098b7a49fa06042248ee87e7e9e 2026-12-09T14:55:12Z
[337ctl-build] FULL-RC=0 serve=83491f42b8a85b1f569811d15d1e1ddd coretest=b10f90edb7a02c08983c467e04077c4a 2026-12-09T13:43:49Z
```

`hydragen_v2_serve --version` does not exist on this engine (`ERR --pack and --native are required`), so
binary identity rests on md5 plus the CMakeCache grep, both fingerprinted into `logs/status-337.txt`:
`CMAKE_BUILD_TYPE=Release`, `CMAKE_CUDA_ARCHITECTURES=86-real`,
`CMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, `STRATA_WINDOW_MAX_T=16`.

## 5. Units

```
ctest -j 1: 99% tests passed, 2 tests failed out of 339   failing set exactly Test #142 (ple_parity), Test #338 (cuda_spill_guard)
direct hydragen_v2_core_test --unit: rc=0, prints [vram_pool release_free], tail "== unit: PASS (0 failures) =="
```

## 6. Parity hard gate (before the board) — 6/6 plus both families

Ten arms, both binaries, both postures, seeded prompts, `--max-new 32`; byte-identity in the ruled C2-off
posture, 0-NaN + census for the 5-prompt shipped-posture legs.

```
PARITY (a) OFF-identity pinned (both §337 switches =0 == 811df2e1)   PASS cand=8c14097c925655ef ctl=8c14097c925655ef nan=0
PARITY (a) OFF-identity unset                                        PASS cand=5994c3dc0af604fc ctl=5994c3dc0af604fc nan=0
PARITY (a2) the 811df2e1 ctl reproduces the banked family pinned     PASS ctl=8c14097c925655ef banked=8c14097c925655ef
PARITY (a2) the 811df2e1 ctl reproduces the banked family unset      PASS ctl=5994c3dc0af604fc banked=5994c3dc0af604fc
PARITY (b) IDX_LAZY_GATHER=1 DEC_GRAPH=0 pinned                      PASS cand=8c14097c925655ef ctl=8c14097c925655ef nan=0
PARITY (b) IDX_LAZY_GATHER=1 DEC_GRAPH=0 unset                       PASS cand=5994c3dc0af604fc ctl=5994c3dc0af604fc nan=0
PARITY (c) FULL candidate BYTE-IDENTICAL pinned (graph replay token-exact)  PASS cand=8c14097c925655ef ctl=8c14097c925655ef nan=0
PARITY (c) FULL candidate BYTE-IDENTICAL unset                       PASS cand=5994c3dc0af604fc ctl=5994c3dc0af604fc nan=0
PARITY (d) s_full5_pin pinned: 0 NaN on the 5-prompt set             PASS nan=0 prompts=5 sha256_T=d26b1b128c1481de
PARITY (d) s_full5_up unset: 0 NaN on the 5-prompt set               PASS nan=0 prompts=5 sha256_T=4f35ea0f69a9cf75
```

Clause (c) is the one that matters for a graph: a replay is **token-exact** against the control in both
postures, with the graph actually running in those arms —
`dec_graph=1 active_keys=1 captures=1 replays=5952 repatches=192 repatch_failures=0 eager_fallbacks=0
spin_wait_nodes=0 idx_gathers=96`.

## 7. Graph + mechanism census (board arm, shipped posture)

```
g337-cand: v2 serve graph: dec_graph=1 active_keys=4 captures=4 replays=197040 repatches=1440
           repatch_failures=0 eager_fallbacks=0 nodes=5987 spin_wait_nodes=0 idx_gathers=2280
g337-ctl:  (no graph line; no 337 banner — the switch is the candidate's)
```

4 keys = T=1..4, one capture pass each (4 x 48 layers = 5,987 nodes), 197,040 replays over 4,159 windows,
**zero eager fallbacks**, **zero repatch failures**, 1,440 repatches = 4,159 windows patched only when the row
set moved (about one patch per 3 windows), zero wait nodes. `idx_gathers` 2,280 against the shipped ~190,000:
a 83x cut, but 280 over the pre-registered 2,000 bar.

## 8. Window anatomy — the `v2 tele win` 6-field split, and T=1 / T=4 / T=16

```
ctl   v2 tele win 4159 rows 10951 | ms/window: host 34.01 gpu 33.06 pool 14.08 pub_wait 12.03 upload 0.27 combine 0.19 exec 5.79 | resident pairs 3784
cand  v2 tele win 4159 rows 10947 | ms/window: host 32.73 gpu 31.69 pool 14.48 pub_wait 14.05 upload 0.27 combine 0.19 exec 2.03 | resident pairs 3743
```

| field | ctl | cand | delta |
|---|---|---|---|
| host | 34.01 | 32.73 | **-1.28** |
| gpu | 33.06 | 31.69 | -1.37 |
| pool | 14.08 | 14.48 | +0.40 |
| pub_wait | 12.03 | 14.05 | **+2.02** |
| upload | 0.27 | 0.27 | 0 |
| combine | 0.19 | 0.19 | 0 |
| **exec** | **5.79** | **2.03** | **-3.76** |

Per-T (host / gpu ms/window):

```
ctl   v2 tele T=1  n=2064 host 19.61 gpu 19.18 pool  5.07 ms/window
cand  v2 tele T=1  n=2065 host 18.62 gpu 18.07 pool  5.28 ms/window      host -0.99  gpu -1.11
ctl   v2 tele T=4  n=2007 host 45.81 gpu 44.51 pool 21.70 ms/window
cand  v2 tele T=4  n=2007 host 44.25 gpu 42.89 pool 22.36 ms/window      host -1.56  gpu -1.62
ctl   v2 tele T=16 n=43 host 162.41 gpu 154.49 pool 84.15 ms/window
cand  v2 tele T=16 n=43 host 161.87 gpu 153.60 pool 83.80 ms/window      host -0.54  gpu -0.89   (T=16 is not graphed)
```

Per-layer extremes are unchanged within noise: ctl low `38:62.2 34:66.1 0:68.5 22:68.7 47:68.8`, high
`15:97.9 16:97.3 39:96.4 40:94.6 31:94.4`; cand low `38:61.5 34:67.5 22:67.6 35:67.7 0:69.4`, high
`15:97.8 16:97.1 39:96.3 31:94.6 40:93.5`.

## 9. Paired scoreboard (cand vs ctl, shipped posture, `RES_VERIFY=2 STRIDE=32 ROUTE_PRIOR=0.8` pinned)

```
field            g337-ctl           cand
prime_tps          2009.8         2011.7
prime_ttft         8341.0         8333.0
c1_dec               49.4           51.9     (+2.5)
c1_fleet             42.5           44.4     (+1.9)
c1_wall              48.1           46.2     (-1.9)
c4_dec               59.5           60.9     (+1.4)
c4_fleet             66.3           68.1     (+1.8)
c4_wall             123.6          120.3     (-3.3)
g4_perreq           13.87          14.24     (+0.37, worse)
g4_gap_ms          63166          63042
expert_rate          83.76          83.28
churn_mib        106982.0       108533.0
swaps               63038          64024
epochs               4177           4177
bulk_tps           1395.0         1394.2
bulk_rows           42198          42201
bulk_wall         30249.2        30269.6
windows              4159           4159
mean_win            32.34          30.96
slots                3792           3792
canary                5/5            5/5
c1_fill / c4_fill     1.00           1.00
leaks / cross_leaks / spin / refused / plan_rejects / verify_mismatch / warn_2065   all 0 both arms
live_slots_min       3364           3335     (floor 3250: PASS both)
prime_breakdown: prime_tok 16763 (bulk 16762, tail 1), prime_tail_win 109.4 -> 105.4, prime_total 8313.3 -> 8302.6
```

## 10. The §339 gate table, verbatim, with PASS/FAIL

```
BUILD  clean (ninja FULL-RC=0, both targets, both trees)                                            PASS  cand=7ab0161f/74ea3098 ctl=83491f42/b10f90ed
UNITS  ctest 337/339 with failing set exactly {#142, #338}                                          PASS  total=339 failing=[142,338]
UNITS  direct hydragen_v2_core_test --unit rc=0 and prints [vram_pool release_free]                PASS  rc=0, marker present
PARITY (a) OFF-identity pinned (both §337 switches =0 == 811df2e1)                                 PASS  8c14097c == 8c14097c, nan=0
PARITY (a) OFF-identity unset                                                                     PASS  5994c3dc == 5994c3dc, nan=0
PARITY (a2) the 811df2e1 ctl reproduces the banked family pinned                                   PASS  8c14097c
PARITY (a2) the 811df2e1 ctl reproduces the banked family unset                                    PASS  5994c3dc
PARITY (b) IDX_LAZY_GATHER=1 DEC_GRAPH=0 pinned                                                    PASS  8c14097c == 8c14097c, nan=0
PARITY (b) IDX_LAZY_GATHER=1 DEC_GRAPH=0 unset                                                     PASS  5994c3dc == 5994c3dc, nan=0
PARITY (c) FULL candidate BYTE-IDENTICAL pinned (graph replay token-exact)                         PASS  8c14097c == 8c14097c, nan=0, graph ran
PARITY (c) FULL candidate BYTE-IDENTICAL unset                                                     PASS  5994c3dc == 5994c3dc, nan=0, graph ran
PARITY (d) s_full5_pin pinned: 0 NaN on the 5-prompt set                                           PASS  nan=0 prompts=5
PARITY (d) s_full5_up unset: 0 NaN on the 5-prompt set                                             PASS  nan=0 prompts=5
INTEGRITY g337-cand: canary 5/5                                                                    PASS  5/5
INTEGRITY g337-cand: c1_fill 1.00 and c4_fill 1.00                                                 PASS  1.00 / 1.00
INTEGRITY g337-cand: verify_mismatch 0                                                             PASS  checked=247 mismatch=0
INTEGRITY g337-cand: oom/warn_2065/leaks/cross_leaks/double_gives/plan_rejects/refused all 0       PASS  all zero
INTEGRITY g337-cand: pcie_entries == 0 (no silent PCIe posture)                                    PASS  0, hold-off banner present
INTEGRITY g337-cand: live_slots_min >= 3250                                                        PASS  3335
INTEGRITY g337-cand: elasticity grow-back intact (releases>0, tier grows back)                      PASS  releases=128 grow_n=2
INTEGRITY g337-cand: p_hits >= 21                                                                  PASS  p_hits=21 saves=185 entries=36
INTEGRITY g337-ctl: canary 5/5                                                                     PASS  5/5
INTEGRITY g337-ctl: c1_fill 1.00 and c4_fill 1.00                                                  PASS  1.00 / 1.00
INTEGRITY g337-ctl: verify_mismatch 0                                                              PASS  checked=249 mismatch=0
INTEGRITY g337-ctl: oom/warn_2065/leaks/cross_leaks/double_gives/plan_rejects/refused all 0        PASS  all zero
INTEGRITY g337-ctl: pcie_entries == 0                                                              PASS  0, hold-off banner present
INTEGRITY g337-ctl: live_slots_min >= 3250                                                         PASS  3364
INTEGRITY g337-ctl: elasticity grow-back intact                                                    PASS  releases=102 grow_n=2
INTEGRITY g337-ctl: p_hits >= 21                                                                   PASS  p_hits=21 saves=186 entries=36
GRAPH  g337-cand: 337 switch banner reports both levers ON                                         PASS  IDX_LAZY_GATHER 1 DEC_GRAPH 1
GRAPH  g337-cand: ctl prints no 337 banner                                                         PASS  absent
GRAPH  g337-cand: spin_wait_nodes == 0                                                             PASS  0 (nodes=5987)
GRAPH  g337-cand: active_keys <= 4                                                                 PASS  4
GRAPH  g337-cand: captures > 0 AND <= 40                                                           PASS  4
GRAPH  g337-cand: replays >= 180000                                                                PASS  197040, eager_fallbacks=0
GRAPH  g337-cand: repatch_failures == 0 (ruling msg_0730a04c05cf, binding)                          PASS  0 (repatches=1440)
GRAPH  g337-cand: v2 tele win exec <= 2.0 ms/window                                                FAIL  2.03 (ctl 5.79)
GRAPH  g337-cand: idx_gathers <= 2000                                                              FAIL  2280
SPEED  g337-cand: PRIME >= 2,000 tok/s                                                             PASS  2011.7 (ctl 2009.8)
SPEED  g337-cand: T=1 host <= ctl - 1.5                                                            FAIL  18.62 vs 19.61, delta -0.99
SPEED  g337-cand: C1 dec >= ctl + 3.0                                                              FAIL  51.9 vs 49.4, delta +2.5
SPEED  g337-cand: T=4 host <= ctl - 2.5                                                            FAIL  44.25 vs 45.81, delta -1.56
SPEED  g337-cand: T=4 GPU <= ctl - 2.0                                                             FAIL  42.89 vs 44.51, delta -1.62
SPEED  g337-cand: C4 wall <= ctl - 4.0                                                             FAIL  120.3 vs 123.6, delta -3.3
SPEED  g337-cand: C4 dec >= ctl + 2.5                                                              FAIL  60.9 vs 59.5, delta +1.4
SPEED  g337-cand: C4 fleet >= ctl + 2.5 (target >= 68.5)                                           FAIL  68.1 vs 66.3, delta +1.8
SPEED  g337-cand: g4_perreq <= ctl (target <= 12.5)                                                FAIL  14.24 vs 13.87
```

## 11. Disclosures and harness notes

- **Harness defect found after the first gate run, and it changed the table.** `gate337.py` and
  `report_paired337.py` extracted the census lines with `([matches] + [None])[-1]`, which returns `None`
  whenever any match exists. The first gate run therefore scored seven GRAPH clauses on `None` and reported
  15 failures. Fixed to `([None] + [matches])[-1]` (three sites in `gate337.py`, one in
  `report_paired337.py`), the gate leg re-run against the same board logs — no GPU work, no threshold
  changed — and the defective table kept as `gate-337.txt.parsebug`. The corrected table above is the one
  that counts: 10 failures, not 15. Clause text and thresholds were never touched.
- The parity posture is the ruled one (`msg_6fb22ffe876e`), not the pre-registered one; the ruling and its
  rationale are quoted in the harness header and in §3. The board arms are exactly as pre-registered
  (shipped posture, `RES_VERIFY=2 STRIDE=32 ROUTE_PRIOR=0.8` pinned), so parity was measured on the pre-C2
  path while the board was measured on the shipped C2-ON path. That asymmetry is the ruling's, and it is the
  only way a byte-identity clause can be evaluated at `811df2e1`.
- `g4_perreq` got slightly WORSE (13.87 -> 14.24) and `expert_rate` fell 83.76 -> 83.28 with `swaps` up
  63,038 -> 64,024. The graph does not touch residency policy; this is within the run-to-run band the
  comparator law sets, but it is reported, not smoothed.
- `pub_wait` rose 12.03 -> 14.05 while `exec` fell 5.79 -> 2.03. The host reaches the publish wait earlier;
  the window wall did not move by the `exec` saving.
- `idx_gathers=2280` is 190 dirty events x 12 QSA layers. The dirty rule fires on every page-list growth,
  including a page this stream filled itself, where the gather is a harmless re-copy.
- Nothing was merged; `hydragen-v2` and `docs/CHANGES.md` untouched. the Linux RTX 3080 Ti 12 GB test host trees used: `/var/tmp/hydragen-337`
  (cand), `/var/tmp/hydragen-337ctl` (ctl), `/var/tmp/hydragen-337-git` (bare mirror). No binaries or weights
  in the commit.

## 12. What a next attempt would need

1. **`exec` is not the wall.** The graph did what it promised — 5.79 -> 2.03 ms/window, 197,040 replays, zero
   eager fallbacks — and the window wall moved only 1.28 ms because `pub_wait` (+2.02) and `pool` (+0.40)
   absorbed the rest. The bars in §339 (T=1 host -1.5, T=4 host -2.5, C4 wall -4.0, C4 fleet +2.5) need
   roughly 1.5-2.5 ms/window MORE than removing host launch overhead can deliver. The binding cost at T=1/T=4
   is the publish wait and the pool fetch, not the launch path. A next attempt should target `pub_wait`
   (12.03 ms/window at ctl) or `pool` (14.08), not `exec`.
2. **The two near-miss mechanism clauses are fixable in place.** `exec` 2.03 vs 2.0 is 1.5% — the remaining
   `exec` is the eager half (publish event record, shared-expert fork/join, `fetch`). `idx_gathers` 2,280 vs
   2,000: dirty only when the appended page was adopted or deduped rather than self-filled, or gather only the
   newly sealed block range instead of the whole ring; either lands under the bar without touching the
   correctness rule that made the fix in `56581d7c` necessary.
3. **The C2-ON non-reproducibility is now a standing hazard for any byte-identity gate on this tip.** Any
   future parity clause at or after `811df2e1` must either pin the C2 keys explicitly or be scored NaN+quality
   only. If the Architect wants the shipped posture byte-tested, the family has to be re-banked for it.
4. The Option A mechanism itself needs nothing: 4 keys, 4 captures for a whole server lifetime, 1,440
   repatches with zero failures, byte-exact replay on both banked families. It is a sound base for whatever
   attacks `pub_wait` next.
