# HydraGen `v0.1.0` Benchmarks & Verification

## Locked `v0.1.0` agentic baseline (honest, measured)

### Provenance

- Engine: HydraGen `v0.1.0` — repo `bd3bc573` + suite fixes `5d0220e7` (steady-gate, PR #5) and `1dcc2917` (in-stream SSE errors counted as refusals, PR #6). Binary md5 `8030f9c4257dfbee466d66f5732e594c`.
- Rig: `ms01`, RTX 3080 Ti 12 GB, Qwen3.8-Flash-Next IQ3_XXS, server `:8181` under exclusive `bench.lock`; boot-id pin verified at launch and after.
- Certified flags only: `--prefill-chunk 7168 --vram-reserve-mib 1536 --prefix-cache-tokens 65536 --batch auto`; zero `HG_*` env overrides.
- Matrix: closed-loop, C = 1/2/4/8/16, fixed + growth workloads, seed 1234; gates warmup 20 req / steady ≥ 200 req or ≥ 300 s; repeats: 4k = 3, 8k/16k/32k = 1.
- SLO template: P95 TTFT < 2.0 s (≤ 32k; 8.0 s line at 128k), P95 TPOT < 50 ms, error rate < 0.1%.
- Runs: 4k honest `20261218-054834_v010-baseline-4k-honest`; stage 2 `20261218-084106_v010-baseline-8k-128k-honest` (crashed mid-32k; 26 cell summaries intact).

### Coverage

- **Complete:** 4k (repeats = 3), 8k (r = 1), 16k (r = 1).
- **Partial:** 32k fixed C1/C2 only.
- **Not run / blocked:** 32k growth + C≥4, 64k, 128k matrix. 32k–128k multi-turn is blocked by the `v0.1.0` SIO-restore livelock (KV-page alloc failure unwinds without `evict_cached`/`release_free` → 0 MiB free → `bulk_open` cuBLAS create fails at every chunk size; 26,385 identical cycles over 2.1 h). 128k solo is blocked by KV-pool exhaustion at 78.8k tokens. Recorded as blocked, not measured; both fixed in `v0.2.0` (M9-S).
- Stage-2 batch-invariance step never reached (runs at matrix end; crash mid-32k). 4k invariance: 2/64 divergent at C=16 (3.1%), mean similarity 0.969.

### 4k medians, C = 1..16 (capability curve, 3 repeats)

| C | tok/s | req/s | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p95 (ms) | err % | cache % | SLO |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 27.2 | 0.15 | 1.90 | 2.78 | 2.97 | 29.6 | 2.128% | 81.2% | FAIL |
| 2 | 22.6 | 0.27 | 1.92 | 3.64 | 5.74 | 130.8 | 0% | 7.9% | FAIL |
| 4 | 27.1 | 0.31 | 1.97 | 4.81 | 6.15 | 179.7 | 11.111% | 0% | FAIL |
| 8 | 33.8 | 1.67 | 4.64 | 9.85 | 10.89 | 366.0 | 85.644% | 0% | FAIL |
| 16 | 45.6 | 4.81 | 3.54 | 5.86 | 5.86 | 111.8 | 96.098% | 12.5% | FAIL |

Knee (diminishing returns): C=1. Max C meeting SLO: none (0 of 30 SLO-evaluated cells; 0 of 32 executed — the 2 warm-cold rows carry no SLO). The C=1 err 2.128% is a single non-refusal error in growth-4k-C1 repeat 2; C=1 cache 81.2% is prefix-cache reuse across the 3 repeats. Per-cell TTFT p95 at C=1: fixed 2.12–2.45 s, growth 2.66–2.81 s — the 2.0 s line is unmet even at C=1 in the honest run.

### 8k, all arms (steady values, r = 1; canary = per-cell battery verdict)

| mode | C | tok/s | TTFT p95 | TPOT p95 (ms) | err % | r503 | canary | SLO |
|---|---|---|---|---|---|---|---|---|
| fixed | 1 | 6.81 | 3.58 s | 373.2 | 0.00 | 0 | (C=1 ref: baseline 1.00) | FAIL |
| fixed | 2 | 8.11 | 6.91 s | 291.9 | 0.00 | 0 | 1.00 OK | FAIL |
| fixed | 4 | 11.44 | 11.44 s | 366.9 | 48.15 | 78 | 0.70 DEGRADED | FAIL |
| fixed | 8 | 8.79 | 12.78 s | 360.5 | 70.44 | 143 | 0.60 DEGRADED | FAIL |
| fixed | 16 | 11.38 | 8.87 s | 467.4 | 79.31 | 161 | 0.57 DEGRADED | FAIL |
| growth | 1 | 18.87 | 1.90 s | 28.6 | 0.00 | 0 | (C=1 ref: baseline 1.00) | **PASS** |
| growth | 2 | 16.31 | 3.84 s | 155.6 | 0.00 | 0 | 1.00 OK | FAIL |
| growth | 4 | 33.17 | 5.62 s | 242.6 | 74.88 | 152 | 1.00 OK | FAIL |
| growth | 8 | 40.64 | 7.86 s | 321.9 | 95.07 | 193 | 0.85 DEGRADED | FAIL |
| growth | 16 | 23.39 | 14.42 s | 319.2 | 90.59 | 183 | 1.00 OK | FAIL |

### 16k, all arms (steady values, r = 1)

| mode | C | tok/s | TTFT p95 | TPOT p95 (ms) | err % | r503 | canary | SLO |
|---|---|---|---|---|---|---|---|---|
| fixed | 1 | 4.11 | 10.08 s | 26.9 | 0.00 | 0 | (C=1 ref: baseline 1.00) | FAIL |
| fixed | 2 | 7.82 | 9.29 s | 403.7 | 10.53 | 8 | 1.00 OK | FAIL |
| fixed | 4 | 9.47 | 9.30 s | 476.2 | 62.13 | 105 | 0.65 DEGRADED | FAIL |
| fixed | 8 | 5.36 | 22.83 s | 736.6 | 67.07 | 112 | 0.45 DEGRADED | FAIL |
| fixed | 16 | 3.98 | 21.11 s | 400.4 | 71.21 | 125 | 1.00 OK | FAIL |
| growth | 1 | 21.89 | 1.92 s | 28.2 | 0.00 | 0 | (C=1 ref: baseline 1.00) | **PASS** |
| growth | 2 | 26.71 | 3.33 s | 132.0 | 0.00 | 0 | 1.00 OK | FAIL |
| growth | 4 | 30.05 | 6.89 s | 206.4 | 25.00 | 29 | 1.00 OK | FAIL |
| growth | 8 | 36.97 | 12.94 s | 202.6 | 90.69 | 185 | 1.00 OK | FAIL |
| growth | 16 | 45.54 | 8.76 s | 416.8 | 95.10 | 194 | 0.97 DEGRADED | FAIL |

Canary caveat: refused requests count as canary failures in this metric, so mid-C fixed-mode canary drops track the refusal wave. Per-cell batteries exist for C=2..16; the C=1 reference is the launch baseline (8k = 1.00, 16k = 1.00).

### 32k fixed C1/C2 (partial — matrix stopped mid-32k on the engine livelock)

| mode | C | tok/s | TTFT p95 | TPOT p95 (ms) | err % | r503 | cache % | SLO |
|---|---|---|---|---|---|---|---|---|
| fixed | 1 | 1.45 | 23.74 s | 25.2 | 0.00 | 0 | 48.8 | FAIL |
| fixed | 2 | 3.26 | 31.53 s | 812.4 | 9.09 | 2 | 3.0 | FAIL |

In-cell needle recall at 32k fixed: C1 0.83, C2 1.00.

### SLO verdict (whole honest baseline)

- **PASS: `growth-8k-C1` (18.9 tok/s, TTFT p95 1.90 s, TPOT p95 28.6 ms, 0% err) and `growth-16k-C1` (21.9 tok/s, 1.92 s, 28.2 ms, 0% err) only** — both via prefix-cache reuse.
- Everything else fails: fixed-mode C=1 misses on TTFT (cold-prefill physics: 3.58 / 10.08 / 23.74 s at 8k/16k/32k); C≥2 fails on TTFT + TPOT + err wherever measured.
- Knee = C=1; served throughput does not rise with C in useful traffic (refusals dominate C≥4).

### `refusals_503` breakdown by cell (`refusals_429` = 0 everywhere)

- 4k (sum over 3 repeats): fixed C4 452 (165/152/135), C8 544 (173/190/181), C16 563 (183/192/188); growth C4 38 (14/12/12), C8 535 (187/175/173), C16 590 (199/194/197); C1/C2 zero. Subtotal **2,722**.
- 8k (r=1): fixed C4 78, C8 143, C16 161; growth C4 152, C8 193, C16 183. Subtotal **910**.
- 16k (r=1): fixed C2 8, C4 105, C8 112, C16 125; growth C4 29, C8 185, C16 194. Subtotal **758**.
- 32k (r=1, partial): fixed C2 2. Subtotal **2**.
- **Measured-grid grand total: 4,392.** Onset: clean at C=1 (and C=2 at 8k; 16k fixed-C2 already 10.5% err); heavy from C≥4 at every size; rate grows with size. Cause: the `vram_elastic` grow-back latch (grow-back only at `active_count ≤ 1`; tier 4,616 MiB < admission floor 4,795 MiB). Fixed in `v0.2.0` M9-S Fix 2.

### Warm vs cold

- 4k C2: cold cache 3.5% / warm 3.6%; cold TTFT p50 1.92 s / warm 1.92 s — delta negligible.
- 8k C2 warm-cold (r0/r1): 18.50 / 17.98 tok/s; TTFT p95 3.74 / 3.85 s; TPOT p95 132.4 / 131.9 ms; err 0 both.
- 16k C2 warm-cold (r0/r1): 29.59 / 26.46 tok/s; TTFT p95 3.58 / 3.64 s; TPOT p95 67.7 / 124.7 ms; err 0 both.
- Reading: warm sessions track the growth-C2 matrix cells; warm-cold adds no error pressure.

### Canaries, needles, degeneracy

- Launch baseline battery: `8k=1.00, 16k=1.00, 32k=1.00, 64k=1.00, 128k=0.20`.
- **128k reclassification:** the 0.20 is NOT needle-recall collapse. The 130,880-token needle prompt never finished prefill: reading reached 78,848 of 130,880 tokens at 58 s, then `OVERLOADED the pool refused a KV page`. The tiny QA canaries immediately after answered with 2–9 token outputs (mid-bulk `basin_spill` under `--vram-reserve-mib 1536` + post-error state-cleanup defect). Fixed in `v0.2.0` M9-S Fix 4.
- 4k canaries: 100% at every C (5/5, 10/10, 20/20, 40/40, 80/80).
- In-cell needle recall: 0.20–1.00, lowest in fixed mode at C=1/2. RESOLVED as a workload artifact, not engine degradation: on tool sessions the tool-call instruction lands after the turn-0 needle ask, so an obedient model omits the code and the needle check fails.
- Degeneracy: `empty = 0` in every cell of both runs; `premature_eos` 0–59 per cell (heaviest 8k C2); `truncated` 0–14; repetition ~0.

### Known `v0.1.0` limits (all scheduled for `v0.2.0`)

1. Sustained closed-loop C≥4 hits 503 VRAM-floor refusals (25–95% per cell, 4,392 total) — `vram_elastic` grow-back latch.
2. 32k–128k multi-turn concurrency blocked by the `StateIOService` restore-unwind livelock (26,385 identical cycles over 2.1 h).
3. 128k solo prefill exhausts the KV pool at 78.8k tokens under `--vram-reserve-mib 1536`; post-error state cleanup leaves immediate follow-up requests dirty.
4. Default `--prefill-chunk 16` silently caps prefill at ~124 tok/s unless `7168` is passed.

### Reproduction

- Suite: `bench/agentic/` (see `bench/agentic/README.md` and `PORTING.md`); engine launched with the certified flags above under `bench.lock`.
- Artifacts (ms01): `~/v010-agentic-bench/20261218-054834_v010-baseline-4k-honest/` (report + capability/cells CSVs + SVGs) and `~/v010-agentic-bench/20261218-084106_v010-baseline-8k-128k-honest/` (26 cell summaries + jsonl + manifest; no final report — crashed mid-run). Superseded first run `20261218-025730_v010-baseline-4k/` must not be cited.

---

## Verification Suites Available Today

### 1. C++ Engine Unit Suite

Runs non-model unit tests covering `VramPool`, `PagedKV`, `BasinKV`, `StateIOService`, `hg_env` precedence and default predicates, demand-aware tier-keep sizing, and hybrid CPU pool affinity/thread resolution:

```bash
./build/hydragen_v2_core_test --unit
```

*(Requires an idle NVIDIA GPU or ≥ 2 GiB free VRAM for the CUDA context checks.)*

### 2. Python Serve & Telemetry Suite

From `engine/`:

```bash
# Targeted v0.1.0 telemetry, hg_env, and Prometheus checks
python -m unittest serve.test_hg_env serve.test_monitor serve.test_prometheus

# Full serve suite
python -m unittest discover -s serve -t . -p "test_*.py"
```

---

## Milestone Verification Reports & Archives

- **Per-milestone `v0.1.0` verification packets:** [docs/reports/](reports/) (including [report-m6-phaseA.md](reports/report-m6-phaseA.md), [report-m6-windows.md](reports/report-m6-windows.md), [report-m2c.md](reports/report-m2c.md), [report-m2a.md](reports/report-m2a.md), and the `M3`/`M4`/`M5` reports).
- **Full notarized experiment ledger:** [docs/CHANGES.md](CHANGES.md).
- **Historical `v0.0.2` (Strata-fork era) benchmark tables:** [docs/archive/BENCHMARKS-v0.0.2.md](archive/BENCHMARKS-v0.0.2.md) and [docs/archive/FINAL_REPORT-2026-11-12.md](archive/FINAL_REPORT-2026-11-12.md).
