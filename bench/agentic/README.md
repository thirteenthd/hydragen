# Agentic concurrency bench (`bench/agentic/`)

The agentic AI-engine concurrency test suite for HydraGen: multi-turn agent sessions
against the server's OpenAI-compatible API, across a prompt-size x concurrency matrix,
with capability checks under load, a configurable SLO template, and a report generator.

It is **client-side only** - it never modifies the engine, and it talks to
`engine/serve/server.py` through its public HTTP API (the same API the repo's own
`bench/` scripts use: `POST /v1/chat/completions` with SSE streaming, `GET /metrics`,
`GET /v1/models`, `POST /v1/messages/count_tokens`).

Timing convention (same as `docs/BENCHMARKS.md`): **client wall clock around SSE
streaming** - first content chunk = TTFT, decode rate from piece arrival timestamps.
Engine-side timers are never quoted as client truth; they are collected separately from
`GET /metrics` for the prefill/decode split and queue/GPU/KV gauges.

## Layout

```
bench/agentic/
  run_suite.py              entry point (argparse; --mock for a GPU-free dry run)
  agentic_bench/
    config.py               workload / matrix / SLO configuration (JSON round-trip)
    workload.py             the agentic session model (3-10 turns, bimodal outputs,
                            fixed + growth context modes, shared prefix, needle QC)
    tokenizer_bridge.py     token counting with HydraGen's OWN tokenizer (server
                            count_tokens endpoint / strata_tokenizer pack), exact padding
    client.py               the HTTP/SSE client + per-request metric collection
    metrics.py              aggregation, percentiles, capability curves, knee, SLO eval,
                            server-metrics sampler (graceful degradation)
    canaries.py             known-answer canaries, degeneracy detectors, batch invariance
    orchestrator.py         closed / open / burst / soak runners, warmup + steady gates,
                            repeats, JSONL output
    report.py               per-cell CSVs + markdown summary + SVG charts + pass/fail
    mock_server.py          stdlib mock of the server surface, for dry runs and tests
  tests/                    unit tests (pytest OR `python -m unittest discover -s tests`)
  results/                  run output (gitignored): manifest, JSONL, summaries, report
```

## Quick start

```powershell
# GPU-free dry run (mock server, tiny cell) - proves the harness end to end:
python bench/agentic/run_suite.py --mock --smoke --label dryrun

# Unit tests:
python -m pytest bench/agentic/tests -q
# or without pytest:
python -m unittest discover -s bench/agentic/tests -v
```

## Full matrix against a live server

```powershell
# 1. start the engine (owner's box, canonical preset):
$env:CUDA_MODULE_LOADING = "LAZY"; $env:STRATA_ADMIT_SHORT_FIRST = "8192"
.venv\Scripts\python.exe engine\serve\server.py --engine hydragen --config hydragen-local.json

# 2. run the suite (4k..128k x C1..16, closed loop, 3 repeats, median reported):
python bench/agentic/run_suite.py --base-url http://127.0.0.1:8181 --api-key "$HG_KEY" `
    --sizes 4096 8192 16384 32768 65536 131072 --C 1 2 4 8 16 --styles closed

# optional special runs (append to --styles):
#   open   - Poisson arrival ramp, finds the max sustainable RPS per size
#   burst  - C jumps 1 -> 16 -> 1 per size (scheduling under spikes)
#   soak   - 1 h per size at the configured C (drift buckets in the report)
# --warm-cold adds the cache warm-vs-cold special run (same cell twice back to back)
```

What the full matrix needs (none of it is in this repo):

| need | why |
|---|---|
| a running HydraGen server (`engine/serve/server.py --engine hydragen --config <cfg>`) | the suite is a client; it never loads the engine |
| the owner's model pack (~40 GB `Qwen3.8-Flash-Next IQ3_XXS` GGUF + exported tokenizer) per `docs/MODELS.md` | the engine to serve |
| an NVIDIA GPU with enough VRAM+RAM for the preset (canonical: 12 GB RTX 3080 Ti + 64 GB RAM) | KV streaming, expert cache |
| `regex` + the tokenizer pack on the machine running the suite (only for client-side counting; without it the suite uses the server's `count_tokens` endpoint, which is preferred anyway) | exact fixed-size padding |
| disk for results (JSONL per cell) + a quiet machine (no other GPU load) | measurement validity |

Expected runtime for the full 6 sizes x 5 C x 2 modes x 3 repeats closed matrix on the
canonical 12 GB box: dominated by the big prompts - rough order of magnitude is many
hours to a day+ (128k prefills at C=1 are minutes each; the steady gates are >= 200
requests or >= 5 min per cell). Shrink with `--sizes`, `--C`, `--repeats`, or a custom
`--config` (e.g. `min_steady_requests: 50`).

## Workload model (owner-approved design)

- **Sessions**: each virtual client runs a multi-turn agent loop - system prompt +
  growing history + tool-call rounds. 3-10 turns per session (sampled). Outputs are
  bimodal: short tool-call turns (20-100 tokens, strict JSON shape) mixed with longer
  reasoning turns (200-1000 tokens).
- **Context modes**:
  - `fixed` - the turn-0 prompt is padded to EXACTLY P tokens (P in 4k..128k) using
    HydraGen's own tokenizer: the server's `count_tokens` endpoint (rendered +
    tokenized, no model run) when available, else the repo's `strata_tokenizer` pack,
    else a chars/4 heuristic that is explicitly marked an estimate everywhere.
  - `growth` - history grows turn-by-turn like a real agent session; the per-turn
    context-length distribution is recorded per cell.
- **Prefix sharing**: all sessions share one byte-identical system head (the
  prefix/KV-cache scenario); cache hit rate comes from `usage.prompt_tokens_details.
  cached_tokens` (the same field `bench/m25_conc8_sweep.py` uses).
- **Needle QC**: every session plants a unique incident code at a random depth and
  asks for it verbatim on turn 0 (repo needle-battery convention); per-cell needle
  accuracy is reported - an arm that answers fast but wrong is invalid.

## Test matrix

- Prompt sizes: 4k, 8k, 16k, 32k, 64k, 128k. Concurrency C: 1, 2, 4, 8, 16.
- Closed loop (fixed C, saturating) is primary; open-loop Poisson arrivals (ramp to the
  max sustainable RPS) secondary; burst (1 -> 16 -> 1), soak (1 h at ~70% of the knee),
  and cache warm-vs-cold are special runs (`--styles`, `--warm-cold`).
- Each cell: warmup discarded (flagged `phase="warmup"` in the JSONL), steady state
  runs to >= 200 requests OR >= 5 min (both configurable), repeats default 3, the
  report quotes the median across repeats.

## Metrics

Per request (JSONL): TTFT, TPOT (mean inter-token latency from stream arrivals), total
latency, input/output token counts, cached tokens, finish reason, status, needle result,
degeneracy flags.

Aggregate (per cell): total output tok/s, prefill vs decode split (from the server's
`totals.prompt_ms`/`decode_ms` delta when `/metrics` answers; client-side estimate
otherwise, marked), requests/s, P50/P95/P99 TTFT and TPOT, GPU utilization/memory,
KV-cache usage, queue depth (sampled from `GET /metrics` during the cell), cache hit
rate, error/timeout rate. Anything the server does not expose is recorded as `n/a`
("unavailable") in the report - the run never fails because a metric is missing.

Capability curves: throughput and P95 latency vs C per prompt size; the knee (last C
before marginal throughput gain < 10%) and the max C meeting SLOs are computed per size.

## Capability checks under load

- **Canaries**: needle-recall + fixed QA prompts at each size; the C=1 pass is the
  baseline, and every cell's pass rate is compared against it (drop > tolerance =
  DEGRADED in the report). **Hang watchdog**: the battery drain (and every other
  threaded drain: closed-cell workers, invariance workers, open-loop request threads)
  is bounded by ONE shared wall-clock deadline of `request_timeout_s` + 30 s - the
  client's per-read socket timeout cannot bound a livelocked engine that keeps the
  connection alive. Lanes alive at the deadline are abandoned with explicit
  `status="timeout"` rows + a `lane_timeout` anomaly marker (the summaries carry
  `workers_abandoned` / `requests_abandoned` counts), and any comparison with no
  usable data renders UNKNOWN / `n/a` - never a vacuous 0% / DEGRADED or a crash
  (ms01 v0.1.0 baseline crash hardening, 2026-12-18).
- **Degeneracy detectors**: repetition loops (word 6-gram x3), empty outputs,
  truncation (`finish_reason=length`), premature EOS (ended "stop" far below the
  turn's expectation). Counted per cell.
- **Batch-invariance drift**: greedy decoding (temperature 0) + fixed seed; the same
  prompts run alone (C=1) vs under C=16 load, compared exactly; divergence rate and
  mean similarity are reported.

## SLO template (defaults, configurable via `--config`)

- P95 TTFT < 2 s at prompts <= 32k, < 8 s at 128k (linear between the anchors)
- P95 TPOT < 50 ms
- Error/timeout rate < 0.1%

`--fail-on-slo-violation` makes the exit code 1 when any cell fails (results are still
written either way).

## Output layout

```
results/<run_id>/
  manifest.json                 config snapshot + server probe + plan
  cells/<cell>.r<N>.jsonl       one request per line (all fields above)
  cells/<cell>.r<N>.summary.json
  metrics/<cell>.r<N>.json      server-metrics samples for the cell
  canaries.json / invariance.json (written by run_suite)
  report/report.md              the summary (tables + SVG charts + pass/fail)
  report/cells.csv, capability.csv
  report/*.svg                  throughput / TTFT / TPOT vs C per size
```

## Tests

`tests/` covers: config defaults + SLO interpolation, token counting + exact padding,
workload planning (turn ranges, bimodality, determinism, padding), the client against
the mock (streaming metrics, cached tokens, error paths), aggregation + knee + SLO
evaluation + sampler degradation, canaries + degeneracy detectors + invariance,
report generation (CSV/SVG/markdown), and a full-pipeline E2E smoke run against the
mock server (including degenerate + error injection paths).

Run them with pytest (the repo's dev dependency) or plain unittest - no GPU, no model,
no network beyond 127.0.0.1.