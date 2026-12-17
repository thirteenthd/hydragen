# Agentic concurrency bench — build & smoke report

Date: 2026-12-17 · Branch: `thirteenthd/agentic-bench` (base `main` @ d5f968e9)
Suite: `bench/agentic/` (see `README.md` for usage and design)

## What was built

A client-side agentic concurrency test suite for HydraGen's OpenAI-compatible API. It
never touches the engine: it talks to `terminal/serve/server.py` through the public HTTP
surface only (`/v1/chat/completions` SSE, `/metrics`, `/v1/models`,
`/v1/messages/count_tokens`), exactly like the repo's existing `bench/` scripts.

Coverage of the owner-approved design:

- **Workload**: multi-turn agent sessions (3-10 turns, seeded), bimodal outputs
  (tool-call turns 20-100 tok, reasoning turns 200-1000 tok), fixed context mode padded
  to exactly P tokens with the server's own tokenizer (binary search over
  `count_tokens`; local strata pack or marked-as-estimate chars/4 fallback), growth mode
  recording the per-turn context distribution, shared byte-identical system prefix, and
  per-session needle QC (planted incident code, verbatim recall on turn 0).
- **Matrix**: sizes {4k, 8k, 16k, 32k, 64k, 128k} x C {1, 2, 4, 8, 16}; closed loop
  primary; open-loop Poisson (max sustainable RPS), burst (1->16->1), soak (1h at ~70%
  of knee), and cache warm-vs-cold as special runs. Per cell: warmup discarded (flagged
  `phase="warmup"` in JSONL), steady gate `>= 200 requests OR >= 5 min` (both
  configurable), 3 repeats, median reported.
- **Metrics**: client wall-clock TTFT/TPOT/latency around SSE, token counts and cached
  tokens from `usage`, P50/95/99, prefill/decode split from the server's `/metrics`
  totals delta (client-side estimate fallback, marked), queue/GPU/KV sampled from
  `/metrics` with graceful "unavailable (n/a)" degradation.
- **Capability checks**: known-answer canaries (needle + QA) with C=1 baseline and
  per-C degradation comparison; degeneracy detectors (repetition 6-gram, empty,
  truncation, premature EOS); batch-invariance drift (greedy + fixed seed, C=1 vs
  C=invariance_c under concurrent load, exact comparison + similarity).
- **SLO template** (all configurable): P95 TTFT < 2s at <=32k, < 8s at 128k (linear
  between anchors); P95 TPOT < 50ms; error rate < 0.1%. `--fail-on-slo-violation` for
  CI-style gating.
- **Outputs**: per-cell JSONL (one request per line, every field), per-repeat summaries,
  metrics samples, manifest, capability CSVs, dependency-free SVG charts, and a
  markdown report with pass/fail tables.

## What was run (evidence)

### Unit + integration tests — 97 tests, all passing

```
python -m unittest discover -s bench/agentic/tests        ->  Ran 97 tests ... OK
```

(no pytest/regex in this machine's system Python 3.12.10; tests are unittest-style and
run under pytest too. No GPU, no model, no network beyond 127.0.0.1.)

Coverage: config defaults/SLO interpolation/JSON round-trip; token counting + exact
padding (heuristic and exact counters, whole-prompt fixed-mode padding); workload
planning (turn ranges, bimodality, determinism, needle planting, growth); client
against the mock (streaming TTFT/TPOT/usage, cached-token simulation, non-stream
fallback, error/timeout/unreachable paths recorded as data); aggregation (percentiles
per repo convention, summaries, median-of-repeats, prefill/decode split, capability
curve, knee, SLO evaluation, sampler degradation); canaries + degeneracy detectors +
invariance comparison; report generation (CSV parses, SVGs well-formed XML, markdown
tables + unavailable notes); gate semantics (both OR-gates + duration override); and a
full-pipeline E2E against the mock server (cell run, JSONL field audit, canary battery,
invariance, open-loop, report), including degenerate-output and error-injection paths.

### Smoke run — mock server, no GPU

The real engine was **not** run: this machine's GPU is committed to other work and the
task forbids collision. Per the task's fallback ("run whatever smoke tests are
possible"), the evidence run uses the suite's built-in stdlib mock of the server
surface:

```
python bench/agentic/run_suite.py --mock --smoke --label smoke --warm-cold
```

Run `20261217-105942_smoke` (15s), mock timings tok_delay=1ms, prefill=5ms/1k:

| check | result |
|---|---|
| closed cell `fixed-4k-C1-closed` | 10 records (2 warmup + 8 steady), 0 errors, **SLO PASS** |
| throughput / TTFT p95 / TPOT p95 | 212.4 tok/s · 0.10s · 1.6ms (mock numbers) |
| realized prompt size (fixed mode) | planned 4096, engine-reported p50 **4096.5** (delta +0.5) |
| prefill/decode split | from server `/metrics` totals (`split_source: server-totals`) |
| cache hit rate | 80.0% (shared-prefix simulation), warm-vs-cold 79.6% -> 96.9% |
| canaries (needle + QA) | 5/5 pass, rate 1.00 |
| needle QC on workload turns | 2/2 planted codes recalled verbatim |
| batch-invariance (C=1 vs C=1, greedy+seed) | 0/4 divergent, mean similarity 1.000 |
| degeneracy detectors | 0 flags on clean mock; E2E test verifies they fire under injection |
| GPU/KV telemetry | mock exposes none -> report marks them "unavailable (n/a)" |

Artifacts for that run live under `bench/agentic/results/` (gitignored): manifest,
per-cell JSONL + summaries, metrics samples, `report/report.md`, `cells.csv`,
`capability.csv`, 3 SVG charts.

**All numbers above are mock numbers.** They prove the harness plumbing end to end
(tokenizing, padding, session looping, SSE timing, aggregation, SLO evaluation,
quality checks, reporting); they say nothing about the real engine's concurrency
behavior.

### Bugs found and fixed during the smoke phase

- mock prefill delay was 1000x too long (ms-per-1k treated as ms-per-token) — smoke
  cells were spending their whole window sleeping;
- invariance check only re-ran `min(invariance_c, prompts)` prompts under load, leaving
  the rest unexecuted and falsely "divergent";
- warm-vs-cold pass summaries leaked into the capability curve / SLO table as phantom
  matrix cells;
- realized-size and needle QC read only steady records, but turn-0 (the only carriers)
  always lands in warmup — both now read every record;
- `RecordStore` never assigned the `phase` flag (warmup records were unmarked);
- `_gate_monitor` documented "set stop" but only broke (contract now enforced + tested);
- `median_of_summaries` could crash on all-None keys / `rate: None` medians;
- worker seeds used process-salted `hash(tag)` — now crc32, reproducible across runs.

## What the full matrix needs

The full 6 sizes x 5 C x 2 modes x 3 repeats closed matrix (plus special runs) requires,
none of which exists on this machine:

| need | detail |
|---|---|
| a running HydraGen server | `terminal/serve/server.py --engine hydragen --config <cfg>` (owner's box, canonical preset; default port 8181, `Authorization: Bearer <api_key>`) |
| the model pack | owner's GGUF + exported tokenizer per `docs/MODELS.md` |
| GPU with headroom | canonical 12GB 3080 Ti + 64GB RAM per the preset; **a quiet machine** — no other GPU load during runs |
| tokenizer | the server's `count_tokens` endpoint is preferred (suite uses it automatically); else the strata pack + `regex` on the bench machine |
| runtime budget | dominated by 128k prefills at high C: order of many hours to a day+ on the canonical box. Shrink via `--sizes/--C/--repeats` or a custom `--config` (e.g. `min_steady_requests: 50`) |

Recommended execution order once a server is available:

1. `run_suite.py --base-url ... --sizes 4096 --C 1 16 --repeats 1` — sanity pass against
   the real engine (compare realized sizes + canary rates vs this smoke run's shape).
2. The full closed matrix (`--sizes 4096 8192 16384 32768 65536 131072 --C 1 2 4 8 16`).
3. Special runs: `--styles open burst soak`, `--warm-cold`, and the invariance
   C=1-vs-16 comparison (`capability.invariance_c: 16`).
4. Review `report/report.md`: capability curves + knee per size, SLO pass/fail,
   canary degradation vs baseline, degeneracy counts, batch-invariance drift.

SLO defaults encode the owner-approved targets; adjust via `--config` if the engine's
hardware differs from the canonical preset.