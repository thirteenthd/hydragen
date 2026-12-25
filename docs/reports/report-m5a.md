# §350 M5-A — two-lane ping-pong decode micro-probe (worker packet, n=3 paired Gate 4)

Worker: Orca dispatch `ctx_7b70d7dc6f67`.
Branch: `exp/m5a-pingpong-probe-350` (pushed tip `9083af3bfaff94be54e075c82317aa5c8262edbb`).
Rig: `the Linux RTX 3080 Ti 12 GB test host`, 1x RTX 3080 Ti 12 GB, tree `/var/tmp/hydragen-m5a`, build `/var/tmp/hydragen-m5a/build-m5a`, harness + logs `/var/tmp/m5a-logs`.
Ledger: pre-registration §366; amendments §367 (single-owner residency), §368 (stale-`res_` fix + shipped law), §371 (hit floor re-anchored to 55.0 pct), §372/§373 (Gate 2 vacuous-parity repair + denominator assertions), §374 (chain r2 result), §375 (pairs 2-3 ordered, pool-adjusted binding bar, bonus ctx 2048 x 8).

## 1. Verdict

**GO on the binding bar, n=3, with zero clauses not PASS.**

| bar (§375, binding) | pair 1 | pair 2 | pair 3 | median | verdict |
|---|---|---|---|---|---|
| raw `pp2x2_tok_s / u4_tok_s` >= 1.15 | 1.227237 | 1.209791 | 1.189003 | 1.209791 | PASS on all three and the median |
| `pool_adj_ratio` >= 1.15 | 1.196201 | 1.193808 | 1.189004 | 1.193808 | PASS on all three and the median |

`pool_adj_ratio = (u4_wall_ms_per_step - max(0, u4_ms_pool_per_win - pp2x2_ms_pool_per_win)) / pp2x2_wall_ms_per_step` — it subtracts u4's entire per-window `ms_pool` advantage from u4's wall time, so a u4 hit-rate tailwind cannot manufacture a GO. Pair 1 reproduces the Architect's worked value exactly: delta 1.99516 ms/win, u4_pool_adj_ms 76.89884, ratio 1.196201.

Every hard-binding per-arm clause PASSed on every pair: `plan_rejects == 0`, `adapt_law == 1` identical, `live_slots` equal (3,744), epoch cadence identity (289 epochs / 288 windows), `observed_hit_rate >= 55.0 pct`, `|hit(pp2x2) - hit(s2x2)| <= 0.5 pp` (0.0 pp on all three pairs). `|hit(2-lane) - hit(u4)|` is report-only per §375; measured values 3.3933 / 2.7643 / 2.1907 pp (see §6).

## 2. Posture and binaries

Gate 4 posture, identical on all nine arms: `--gdn-state bf16 --hits --m5a-gpu-topk 1 --m5a-pingpong-probe <4 prompts> --m5a-ctx 8192 --m5a-warmup 32 --m5a-timed 256 --m5a-bulk 2048`, `HYDRAGEN_V2_RES_ASYNC=0`, `HYDRAGEN_V2_TIER_MIB=6314`, `HYDRAGEN_V2_TIER_RESERVE_MIB=640`, `HYDRAGEN_V2_DECODE_TELE=1`, four 8,192-token prompts (`m5a_p0..p3`, prompts md5 `41f5a733`), fresh decode (no prefix reuse). Shipped residency law in force, read from the logs, never assumed: `owner A 1 owner B 0 one_service 1 cadence 1 max_swaps 384 adapt_law 1 async 0`. No `HYDRAGEN_V2_RES_ADAPT_LAW` / `_CADENCE` / `_SWAPS` override was exported anywhere.

| item | value |
|---|---|
| tree sha (all runs) | `9083af3bfaff94be54e075c82317aa5c8262edbb` |
| `hydragen_v2_core_test` | `fa1cba6181b120da37f1e69ffc1fed32` (byte-identity guard in the pairs driver aborts on any other md5) |
| `hydragen_v2_serve` | `e16476727d545a160e0b63d8c4c4bb66` (unchanged across the probe fix) |
| boot id (every boundary) | `aad5bb3d-71bb-45de-ba0b-69bd61707492` |
| clamp readout | 260.00 W limit, `clocks_event_reasons.active 0x0000000000000001`, 31 C idle |

Binary lineage across the probe: `cd277896`/`9d2e7170` (§367 stage) -> `0cb4bd44`/`e1647672` (`317aadfd`) -> `ff72ca65`/`e1647672` (`61470ad8`, §368) -> `fa1cba61`/`e1647672` (`9083af3b`, Gate 2 parity repair). Pair 1 and pairs 2-3 all ran on `fa1cba61`; the §375 ruling text's `ff72ca65` is stale (superseded at the probe fix) and the coordination correction stands.

## 3. Gate 1 — build hygiene (PASS, 09:09:25Z)

`CTEST-RC=8`, `FAILED-SET: 142 - ple_parity (Failed);338 - cuda_spill_guard (Failed);`, `CTEST-CLAUSE: PASS (failing set exactly {#142, #338})`, `UNIT-RC=0` with `[m5a borrow posture]`, `NM-CLAUSE: PASS` (`strata_core_dflash2=0 generate_verify_mtp=0 strata_engine=0 hydragen_dflash2drafter=47` in core_test, serve and `libhydragen_v2_core.a`; 0 forbidden archive members), `ENGAGE-CLAUSE: PASS` (`[366 M5-A borrow posture] lines=1`, `[367 residency] lines=1` in both binaries), `GATE1-VERDICT: PASS`. Captures: `gate1-status.txt 740bc47cc7df44c98ac28550d32d1be5`, `ctest.log 3a4b00b2a5df3c41e7981f1fea8c692a`, `unit-cand.log 766c8fcd86d0cdbe221cbf778c80dc99`.

## 4. Gate 2 — static-tier bit-exact parity (PASS, first real comparison this probe ever made)

The §372 defect (parity keyed on raw stream ids while each arm owns its own id block, `id_base = results.size() * 10`) meant no 350 run had ever compared a token. After the position-pairing fix, both tiers:

```
[m5a parity ids] arm A m5a-s2x2 ids 0 1 2 3  arm B m5a-pp2x2 ids 10 11 12 13  paired_by_position 1  counts 4/4
[m5a parity] pp2x2 vs s2x2: tokens 256/256 exact  final-logits max_abs_diff 0.000e+00
```

Scored per log: `256/256 exact token match` PASS, `max_abs_diff == 0.000e+00` PASS, `0 NaN/Inf` PASS, and the §373 denominator assertions `tokens_compared == 256` and `streams_compared == 4` PASS. Report-only `2xT=2 vs unified T=4`: bf16 `67/256 (26.17 pct) rel_L2 9.591e-01`, fp32 `52/256 (20.31 pct) rel_L2 9.529e-01` (the nt=2 vs nt=4 Default-pool arithmetic differs; report-only by design). Logs: `g2-bf16.log 727aa69aa7d2b343b214e77b06ba2062`, `g2-fp32.log 1b4a78c3fb93af05bfafcb216d7cd130`.

## 5. Gate 3 — structure and VRAM hygiene (PASS)

0 clauses not PASS across all three arms in both Gate 2 logs: `spin_wait_nodes 0`, `batch_memop 0`, `graph_eager_fallbacks 0`, `repatch_failures 0` per hook, `hookB_vram_mib 20.00` (<= 30), `lost 0` expert-cache slots, `leaks 0`, `cuda_get_last_error: no error`. Tier geometry identical across arms: `live_slots 3744`, card free 1,713 MiB after load, 387 MiB after prefill, `tier_mib_env 6314`, `reserve_bytes 671088640`.

## 6. Gate 4 — n=3 paired arms (ctx 8,192, 32 warmup + 256 timed, RES_ASYNC=0)

Pair 1 = the §374 session (lock `m5a-chain` 08:47:44Z -> 09:18:11Z). Pairs 2-3 = the §375 session (lock `m5a-pairs` 09:43:09Z -> 09:53:07Z), one lock session, R1 quiesce before every launch, boot-id breaker at every boundary, same-binary md5 printed at each arm, post-chain `runners=0 watchers=0`.

### pair 1

| arm | wall_ms/step | tok/s | hit pct | ms_pool/win | ms_pub_wait/win | res_swaps | res_copy_MiB | seated | evicted | plan_rejects | overlap_eff |
|---|---|---|---|---|---|---|---|---|---|---|---|
| u4 | 78.8940 | 50.7009 | 56.3251 | 52.29621 | 18.22398 | 16140 | 26767.4 | 1149 | 14991 | 0 | 0.0000 |
| s2x2 | 85.7447 | 46.6501 | 59.7184 | 49.95855 | 24.13098 | 16112 | 26978.9 | 1149 | 14963 | 0 | 0.2947 |
| pp2x2 | 64.2859 | 62.2220 | 59.7184 | 50.30105 | 2.46492 | 16112 | 26978.9 | 1149 | 14963 | 0 | 0.4589 |

ratios: pp2x2/u4 1.227237, pp2x2/s2x2 1.333802; ms_pool delta (u4-pp2x2) 1.99516 ms/win; u4_pool_adj_ms 76.89884; **pool_adj_ratio 1.196201**; report-only hit spread 3.3933 pp.

### pair 2

| arm | wall_ms/step | tok/s | hit pct | ms_pool/win | ms_pub_wait/win | res_swaps | res_copy_MiB | seated | evicted | plan_rejects | overlap_eff |
|---|---|---|---|---|---|---|---|---|---|---|---|
| u4 | 78.4759 | 50.9711 | 56.9541 | 51.93148 | 18.23047 | 16212 | 26893.5 | 1149 | 15063 | 0 | 0.0000 |
| s2x2 | 87.1373 | 45.9046 | 59.7184 | 51.24863 | 23.81242 | 16112 | 26978.9 | 1149 | 14963 | 0 | 0.2954 |
| pp2x2 | 64.8673 | 61.6644 | 59.7184 | 50.89469 | 2.37844 | 16112 | 26978.9 | 1149 | 14963 | 0 | 0.4593 |

ratios: pp2x2/u4 1.209791, pp2x2/s2x2 1.343316; ms_pool delta 1.03680 ms/win; u4_pool_adj_ms 77.43910; **pool_adj_ratio 1.193808**; report-only hit spread 2.7643 pp.

### pair 3

| arm | wall_ms/step | tok/s | hit pct | ms_pool/win | ms_pub_wait/win | res_swaps | res_copy_MiB | seated | evicted | plan_rejects | overlap_eff |
|---|---|---|---|---|---|---|---|---|---|---|---|
| u4 | 77.3414 | 51.7188 | 57.5277 | 50.95137 | 18.24211 | 15402 | 25543.9 | 1149 | 14253 | 0 | 0.0000 |
| s2x2 | 86.9560 | 46.0003 | 59.7184 | 51.06984 | 23.94648 | 16112 | 26978.9 | 1149 | 14963 | 0 | 0.2957 |
| pp2x2 | 65.0472 | 61.4938 | 59.7184 | 51.12582 | 2.34602 | 16112 | 26978.9 | 1149 | 14963 | 0 | 0.4597 |

ratios: pp2x2/u4 1.189003, pp2x2/s2x2 1.336813; ms_pool delta -0.17445 ms/win (u4 has no pool advantage here, so `max(0, .)` clamps to 0 and pool_adj equals raw); u4_pool_adj_ms 77.34140; **pool_adj_ratio 1.189004**; report-only hit spread 2.1907 pp.

### measured variance (this is what pairs 2-3 were ordered to answer)

- The two 2-lane arms are **deterministic**: `observed_hit_rate 59.7184` in all six 2-lane arms across three pairs, `res_swaps 16112`, `res_copy_mib 26978.9`, `evicted 14963` byte-identical; `|hit(pp2x2) - hit(s2x2)| = 0.0 pp` on every pair.
- The u4 arm is the noisy one: 56.3251 / 56.9541 / 57.5277 pct, a 1.2026 pp run-to-run range on identical bytes with `live_slots`, cadence, `plan_rejects` and `adapt_law` all identical. The preview's u4 value was 58.0556, so the u4 side spans ~1.73 pp across four runs.
- Consequence for the retired clause: `|hit(2-lane) - hit(u4)|` would have failed the old 2.0 pp bar on all three pairs (3.39 / 2.76 / 2.19 pp) purely from u4-side drift, while the pool-adjusted speedup is stable at 1.189-1.196 across the same three pairs. The pool-adjusted rail is the one that measures the mechanism.
- `ms_pool` per window is essentially arm-independent (u4 50.95-52.30, s2x2 49.96-51.25, pp2x2 50.30-51.13 ms/win) and its u4-minus-pp2x2 delta swings from +1.995 to -0.174 ms/win, i.e. u4's pool advantage is noise-scale, not a systematic tailwind.

### mechanism readout (report-only)

`ms_pub_wait` per window: u4 18.22-18.24, s2x2 23.81-24.13, pp2x2 2.35-2.46 ms — the ping-pong arm's publish wait collapses ~7.4x against u4 and ~10x against s2x2, which is where the throughput gain sits. `overlap_efficiency`: u4 0.0 (single lane), s2x2 0.295, pp2x2 0.459. The split penalty is real and consistent: s2x2 sits 7.99 / 9.94 / 11.06 pct BELOW u4 on tok/s in pairs 1/2/3; the gain comes specifically from the ping-pong scheduling, not from splitting the lane.

## 7. Bonus report-only arms — 12 GB capacity facts (verbatim)

ctx 4,096 x 8 streams (§366 bonus, §374 session), both arms rc=3, no throughput printed:

```
g4-u8.log     last line: POOL REFUSED a page (stream 1)
g4-pp2x4.log  last line: POOL REFUSED a page (stream 3)
```

ctx 2,048 x 8 streams (§375 ruling 3, this session), both arms rc=3, no throughput printed:

```
g4b2048-u8.log     last line: POOL REFUSED a page (stream 4)
g4b2048-pp2x4.log  last line: POOL REFUSED a page (stream 6)
```

Prefill reached 1,063-1,357 tok/s per stream before the refusal (`[m5a prefill] m5a-u8 stream 3 cells 2048 1730.3 ms 1183.6 tok/s`, `[m5a prefill] m5a-pp2x4 stream 5 cells 2048 1509.3 ms 1356.9 tok/s`). **Eight concurrent streams do not fit the KV pool on this 12 GB card at either 4,096 or 2,048 context with the tier profile-filled at 6,314 MiB** — halving the context moved the refusal from stream 1/3 to stream 4/6 but did not remove it. Any M5-A2 design point at T=8 needs a KV-budget decision (smaller tier, int8 KV, or fewer streams) before it can be measured, not after.

## 8. Artifacts (md5s)

| artifact | md5 |
|---|---|
| `g4-u4.log` / `g4-s2x2.log` / `g4-pp2x2.log` (pair 1) | `2e7e32d4e382a9b55cf97187e6bfa108` / `372e7f6f85bfaf3c07afd4b985f187dd` / `31a09dc078e1e63bbcfa347a116fd247` |
| `g4p2-u4.log` / `g4p2-s2x2.log` / `g4p2-pp2x2.log` (pair 2) | `a44761736a7913d0b09ca7413242806d` / `45e8499c4ae8475519b77f31f15f5c18` / `42c77f3c577ef36183702a3d22e8d4ff` |
| `g4p3-u4.log` / `g4p3-s2x2.log` / `g4p3-pp2x2.log` (pair 3) | `5810dffe84fdd7e726f63fc042924ddb` / `3e170cd50ed0969aa27528ee31e6fc7d` / `e7a823681612b91d4ac836add2513ec2` |
| `g4b2048-u8.log` / `g4b2048-pp2x4.log` (bonus ctx 2048 x 8) | `c914a1a71ef4f5be179f62aeb4749d9b` / `24d7c8700f77a16dd717491b39da0cae` |
| `pairs-status.txt` / `pairs-sentinel.txt` / `pairs-driver.log` | `4b3a497605377687e1017530b2fafe41` / `a8a3ad365d2a7010abd24f9267294f3e` (`DONE-M5A-PAIRS`) / `66b193d81e14902241fb26e7c52439fc` |
| `chain-status.txt` / `chain-sentinel.txt` (§374 session) | `f82e80299f8670194dcf8e1a204cf950` / `a6ed6b50dbd1a30f46f030549a7436fc` (`DONE-M5A-CHAIN`) |
| preview (non-gated, §371 baseline) `pv-u4.log` / `pv-s2x2.log` | `89c0680c8560e0aa958912e53abcbef8` / `e68611dcfce64ec5cec06b649e5f1866` |

Harness (in `/var/tmp/m5a-logs`, not tracked in the tree):

| harness | md5 |
|---|---|
| `m5a_score.py` | `eb01574e5362cfb6877133560737b09f` (lineage `bea42f6a` -> `2bb2d9b5` §371 floor -> `3d091290` group=0 -> `0a2151c2` §373 denominators -> `eb01574e` §375 per-pair + pool-adjusted bar) |
| `m5a_chain.sh` | `e0b5d326908900882fa99ff3bac1febc` (was `c463a173`; adds the Gate 4 scorer-rc assertion) |
| `m5a_pairs.sh` | `639f94f0a8faf94db76e6065d42fffc8` (pairs 2-3 + bonus + n=3 scoring, byte-identity guard on `fa1cba61`) |
| `m5a_gate1.sh` / `m5a_gate1_run.sh` / `m5a_quiesce.sh` / `m5a_build1.sh` | `987a3661ec67fe1a29cba3d8e4569a41` / `a164d73e2891b16ada1068838eb46e8d` / `3529a0faa6d8e81ba47f851d4ba531e4` / `064d674f` |
| `m5a_preview.sh` / `m5a_preview_check.py` | `31a724669857e2de05e41c43ba976cb7` / `2c613c6f85d84dbbdcb0aef9159a2df7` |

## 9. Code surface touched by this probe (4 files, all authorized)

| file | change |
|---|---|
| `engine/include/hydragen/composition.hpp` | `Config::shared_res_svc` (default `nullptr`, inert), `residency_service()` / `owns_residency()` / `refresh_residency()` accessors |
| `engine/src/hydragen/composition.cpp` | `CompositionHook::refresh_residency()` reloads `res_` from `model_->experts().slot_of(l,e)` and sets `res_dirty_`; §367 boot posture line |
| `engine/src/hydragen/hydragen_v2_core_test.cpp` | the M5-A ping-pong probe arms, §368 posture/refresh/anatomy prints, and the §372 Gate 2 parity repair (position pairing, id-block prints, equal-count guard) |
| `docs/reports/report-m5a.md` | this packet |

Engine behaviour shipped to the fleet is unchanged by the probe: the residency wiring is gated on `Config::shared_res_svc` (default `nullptr`), the probe arms arm residency inside the probe only when `compare == false`, and Gate 1's NM/ENGAGE clauses confirm no forbidden symbol crossed into either binary.

## 10. Not merged

No merge into `hydragen-v2` either way. The GO-to-M5-A2 versus KILL-and-bank call is the Architect's after this board.
