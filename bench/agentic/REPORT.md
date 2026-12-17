# Agentic concurrency bench — build & smoke report

Date: 2026-12-17 · Branch: `feat/agentic-bench` (base `hydragen-v2` @ af06395f; round 0
was `thirteenthd/agentic-bench` @ `main` d5f968e9, PR #3 — retargeted per the owner's
decision) · Suite: `bench/agentic/` (see `README.md` for usage and design)

## What was built

A client-side agentic concurrency test suite for HydraGen's OpenAI-compatible API. It
never touches the engine: it talks to `engine/serve/server.py` through the public HTTP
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

## Review round 1 — fixes and re-evidence (2026-12-17)

The Architect's round 1 review found 7 blockers + the `engine/` path alignment item;
all are fixed on `feat/agentic-bench`, each with a unit test:

1. **wall span** — `summarize()` now spans `max(t_start + wall_s) - min(t_start)`; the
   old `max(t_start) + max(wall_s) - min(t_start)` overstated the span (under-reported
   throughput) whenever the slowest request did not start last.
2. **SSE delta timing** — TTFT/TPOT are driven by ANY model output (content OR
   `reasoning_content` OR tool calls): tool-call-only streams are no longer timed out of
   existence or flagged empty; `reasoning_content` is captured; `detect_degeneracy`
   treats tool calls / reasoning as output and never calls a tool-call answer premature.
3. **canaries under load** — the battery runs on `c` worker lanes (real concurrency, not
   a label), results MERGE per `(size, C)` instead of clobbering, and `canary_compare`
   is keyed by (size, C) in the run and the report.
4. **invariance concurrency** — the load side runs `invariance_c` lanes even with fewer
   prompts (each lane runs the full list); the report now shows `workers` and the
   measured `max_inflight`, so the reported C is what actually executed.
5. **open loop** — every request thread is joined before the JSONL writer closes (the
   writer also guards post-close writes, counted in `jsonl_dropped`); probes are labelled
   `sizing: "unsized"` in records, summary and report instead of silently ignoring size.
6. **queue depth** — sums whichever of `live.queued` / `live.waiting` the server exposes
   (v2 carries `queued` always, `waiting` only in batch mode); no more TypeError→None.
7. **`--base-url`** — defaults to None: it no longer clobbers a `--config` base_url.
8. **paths** — `STRATA_TOOLS_DIR` searches `engine/tools` first (the hydragen-v2 tree),
   `terminal/tools` kept as legacy fallback; doc/comment references updated.

Non-blocking items also addressed: `summarize()` counts 429/503 refusals separately from
crashes/timeouts (SLO table + cells.csv columns — v0.1.0 refuses under overload by
design); a context headroom guard stops session turns before a prompt would exceed the
engine's `context_length` (the fixed-128k cell fills the window on turn 0), counted as
`context_guard_stops`; ResourceWarning hygiene (`with open`) across run_suite, tests and
the strata pack loader.

### Re-evidence on the retargeted branch

```
python -m unittest discover -s bench/agentic/tests        ->  Ran 118 tests ... OK
python bench/agentic/run_suite.py --mock --smoke --label smoke-r1 --warm-cold
```

Run `20261217-132655_smoke-r1` (15s, mock numbers): closed cell 10 records (2 warmup +
8 steady), 0 errors, 0 refusals, SLO PASS; 240.2 tok/s, TTFT p95 0.099s, TPOT p95
1.6ms; realized fixed size p50 4096.5 (+0.5 vs planned); `wall_span_s` 4.87s under the
new formula; cache hit 80.0%, warm-vs-cold 78.7% -> 100%; canaries 5/5 at C=1;
invariance 0/4 divergent (workers=1, max_inflight=1 under the smoke preset);
`context_guard_stops` 0 with the guard armed at ctx=131072. 118 tests pass on the
hydragen-v2 tree (97 round-0 + 21 new, one per fix).

## What the full matrix needs

The full 6 sizes x 5 C x 2 modes x 3 repeats closed matrix (plus special runs) requires,
none of which exists on this machine:

| need | detail |
|---|---|
| a running HydraGen server | `engine/serve/server.py --engine hydragen --config <cfg>` (owner's box, canonical preset; default port 8181, `Authorization: Bearer <api_key>`) |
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

## Review round 2 — Strata adaptation + portability (2026-12-17)

Two owner items on the same branch: adapt the suite for Strata (item 9), then make it
portable to third-party engines (item 10) — plus the README add-on (the three stale
`terminal/` references became `engine/` paths).

### What Strata is, and what the adapter actually had to do

Strata is the owner's other inference engine, and a live one was running on this
machine during development (port 8080, engine 0.1.67, model
`qwen3.8-flash-next-iq3_s`, 200k native context, a 148k-token request in flight —
`/slots`). Read-only probes (no model runs; the owner's work was not disturbed)
established:

- The live server is the same `engine/serve/server.py` handler family the suite
  already targets: `/v1/status` reports `service: "strata"` (the same marker the
  in-repo server emits), `/props` and `/slots` are present, and the OpenAI surface
  (`/v1/chat/completions` SSE, `/v1/models`, `/v1/messages/count_tokens`, `/metrics`,
  `/health`) matches. Adapting to Strata is therefore NOT a second protocol — it is
  detection, launch equivalence, and metrics-shape tolerance.
- `/v1/messages/count_tokens` works (verified live), so padded prompt sizes against
  Strata are the Strata engine's own counts.
- Strata's `/metrics` maps onto the existing sampler as-is: `live.queued` (queue
  depth), `engine.max_context` + `live.prompt_tokens`/`generated` (KV usage derived),
  `hardware.gpu_util`/`gpu_mem_used`/`gpu_mem_total` (bytes → MiB), and
  `totals{prompt_ms, decode_ms, prompt_tokens, output_tokens, reused, requests}` (the
  prefill/decode split; the `drafts_*` speculative counters are carried but ignored).
  Fields Strata does not carry (`live.running`, `live.waiting`) degrade to
  "unavailable" — verified against the mock's Strata shape, not assumed.

### The engine-profile layer

`agentic_bench/engine_profiles.py` (+ `--engine {auto,hydragen,strata,openai-compatible}`,
a `engine` config field; old config files without the key default to `auto`):

- `detect()` — read-only probes of `/v1/status` (+ the `/props`, `/slots` markers):
  service family, engine version, native context, serving slots. Never raises.
- `resolve()` — the operator's choice wins; `auto` maps a strata-family server to the
  `strata` profile, anything else to `openai-compatible`.
- Launch guidance is printed at start, stored in the manifest and rendered in the
  report's new "Target engine" section.

The mock server grew a `strata=True` mode (the `/v1/status`, `/props`, `/slots` and
Strata-shaped `/metrics` verified above), so
`python run_suite.py --mock --smoke --engine strata` smokes the whole Strata path with
no Strata server or GPU anywhere near.

### Strata launch-parameter equivalence

Matrix condition → flags (sources: the `engine/docs/TERMINAL_LAUNCH.md` flags table
for Strata; `configs/strata-iq3s-m25-0213-ctx131k.json` for the in-repo side):

| Matrix condition | In-repo engine (config flag) | Strata (`strata launch` flag) |
| --- | --- | --- |
| context ≥ 128k prompts + multi-turn | `--max-context 131072` | `--context 131072` (a number of tokens is accepted; `256k` adds growth headroom — the suite's context guard reads whatever window the launch sets) |
| concurrency C = 1..16 | batch slots (`--batch`; the config uses 2) | `--parallel min(C, 8)` — **the documented maximum is 8**: C=16 runs with server-side queueing, measured (TTFT/latency + queue depth), not hidden |
| KV cache | `--kv int8` | `--kv int8` (the default; `q4_0` halves memory but changes numerics — pin it) |
| speculative decoding | `--spec 4 --mtp ... --spec-min-p 0.45` | match drafters (`--mtp`, `--drafting`, `--set spec=...`) or disable both when comparing decode rates |
| prefill | `--prefill auto:16384` | default `prefill_cap` may differ (the live server reported 8192); match with `--set prefill=<N>` for TTFT comparisons at high C |
| model / pack | `--pack ... --native ... --ple-gguf ...` | `--family`/`--model` or `--model-path` (the server-reported id names the pack: `qwen3.8-flash-next-iq3_s` → `iq3_s`) |
| headless bench host | — | `--yes --no-tui`, `--port <N>`, `--api-key-env <NAME>` |

The suite emits the recommended command for the matrix it was given (the smoke 4k/C1 →
`--context 4096 --parallel 1`; the full matrix → `--context 131072 --parallel 8` plus
the queueing note).

### Portability (item 10)

`bench/agentic/PORTING.md` is the adapter contract: the required/optional surface,
what a profile must provide (detection, token counting with the marked-estimate
fallback, the metrics field map, launch guidance), config-only targeting
(`--base-url --model --api-key --engine openai-compatible`), the worked Strata
example, and the fair-comparison rules (pinned sampling + reproducible seeds,
per-engine token truth, identical SLO template, slots-not-labels concurrency, one
timing convention, match-the-knobs). The client docstring now says what it is: one
client for every OpenAI-compatible target, no per-engine client code. One porting
caveat is written down: the client sends `chat_template_kwargs.enable_thinking=false`
on every request — the target must tolerate unknown body fields (both real stacks do).

### Evidence

- 144 tests pass (118 round-1 + 26 new: detection, resolution, launch equivalence,
  config/CLI wiring, the mock Strata surface, the sampler on the Strata metrics shape,
  the report engine section), zero ResourceWarnings under `-W error::ResourceWarning`.
- Mock smoke, Strata path (`20261217-134850_smoke-strata`, mock numbers): detected
  `service=strata`, SLO PASS, canaries 1.00, invariance 0/4, queue/KV/GPU sampled,
  `running` marked unavailable (Strata carries no such field), split from
  server-totals, launch hint + notes in manifest and report.
- Mock smoke, hydragen-path regression (`20261217-134918_smoke-r2`, mock numbers):
  SLO PASS; auto-detection degrades to `openai-compatible` against the plain mock (no
  `/v1/status`), no launch hint emitted, nothing else changed.
- NOT run: a live Strata benchmark. The engine on port 8080 was at 100% GPU
  utilization with a long-context request in flight (the owner's work); a C=1 4k probe
  would have contended with it and produced meaningless timings. What is needed: a
  quiet-GPU window, then
  `python bench/agentic/run_suite.py --base-url http://127.0.0.1:8080 --engine strata --smoke --label strata-live`
  (canaries + invariance + one SLO table, minutes), and only then the matrix.