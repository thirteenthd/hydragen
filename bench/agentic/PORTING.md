# Porting the agentic bench to another engine

The suite is a client: it never loads or modifies the engine, it only talks to the
server's public HTTP surface. This document is the adapter contract — what a target
engine must expose to be benched, and how to compare engines honestly. The Strata
profile is the worked example; the generic `openai-compatible` profile
(`--engine openai-compatible`) is what a third-party engine uses.

## 1. The surface the suite uses

| Endpoint | Required | What the suite takes from it |
| --- | --- | --- |
| `POST /v1/chat/completions` (`stream: true`, `stream_options.include_usage`) | **required** | The workload itself. SSE `data:` chunks with `choices[0].delta` — `content`, `reasoning_content` and/or `tool_calls` (any of them drives TTFT/TPOT); a final chunk carrying `finish_reason`; a chunk carrying `usage` (`prompt_tokens`, `completion_tokens`, optionally `prompt_tokens_details.cached_tokens`). Non-stream responses also work (marked as such in the records). |
| `GET /v1/models` | **required** | Model id + context window (`context_length` or `max_context`). The context headroom guard reads the window: sessions stop planning turns before a prompt would exceed it. |
| `POST /v1/messages/count_tokens` | recommended | Token counting with the engine's own tokenizer. Anthropic-shaped body `{model, messages, system?}` → `{"input_tokens": N}`. Exact, chat-template overhead included — it is what the engine will read. |
| `GET /metrics` | optional | Queue depth, KV usage, GPU gauges, prefill/decode split. The sampler digs field-by-field; every field it cannot find stays `None` and the report marks it "unavailable". A run never fails because a metric is missing. |
| `GET /health` | optional | Reachability at start. |
| `GET /v1/status` | optional | Self-description. `service: "strata"` maps to the Strata profile under `--engine auto`. |
| `GET /props`, `GET /slots` | optional | Introspection markers (the `engine/serve/server.py` family carries them). Recorded in the manifest, never required. |

Request body the client sends on every chat request: `model`, `messages`,
`max_tokens`, `temperature` (pinned to 0.0), `seed` (per request, derived from the
master seed), `stream` + `stream_options`, and — unless the server is started with
thinking enabled — `chat_template_kwargs: {"enable_thinking": false}`. **The target
must tolerate unknown body fields** (the in-repo server and the Strata product server
both do; some strict OpenAI clones 400 on unknown params — if yours does, that is the
one field to strip, in `client.py`'s `chat()`).

Auth: the client sends `Authorization: Bearer <api_key>` on every request when a key
is configured (`--api-key`, or `api_key` in the config file; for a Strata launch use
`--api-key-env`).

## 2. What an engine profile must provide

A profile (`agentic_bench/engine_profiles.py`) is small by design — detection and
guidance, not a second protocol:

1. **Detection** — `detect(client)` probes `/v1/status` (service family marker, engine
   version, native context, serving slots) plus the `/props` and `/slots` markers. A
   bare OpenAI-compatible server resolves to `openai-compatible`; nothing about a
   target can crash the run.
2. **Token counting** — the server's `count_tokens` when exposed; else the engine's
   own tokenizer pack when one exists (Strata family: `engine/tools/strata_tokenizer.py`
   + a vocab/merges pack, via `--tokenizer-dir`); else the chars/4 heuristic, which is
   **marked as an estimate everywhere it is used** (`is_estimate`, a startup warning,
   and the report never presents its numbers as engine truth).
3. **Metrics mapping** — no per-engine code is needed as long as `/metrics` exposes
   any of these (all optional, all degrade to "unavailable"):
   - `live.queued` / `live.waiting` → queue depth (either alone suffices);
   - `engine.max_context` + `live.prompt_tokens` + `live.generated` → KV-cache usage
     (derived as a percentage when the engine reports no own number);
   - `hardware.gpu_util`, `hardware.gpu_mem_used`, `hardware.gpu_mem_total` → GPU
     gauges (bytes or MiB — both are converted);
   - `live.tok_s` → live decode rate;
   - `totals{prompt_tokens, output_tokens, reused, prompt_ms, decode_ms, requests}` →
     the server-side prefill/decode split. Without `totals`, the split falls back to
     the client-side estimate (marked `client-estimate`).
4. **Launch guidance** — `resolve()` maps `--engine {auto,hydragen,strata,
openai-compatible}` to a recommended launch command plus fairness notes; they are
printed at start, stored in the manifest and rendered in the report's "Target engine"
section. The generic profile carries no launch hint: the engine's own documentation
governs.

### Worked example: Strata

- **Detection**: `/v1/status` → `service: "strata"`, engine version, native context,
  serving slots (verified against the live server, engine 0.1.67: model
  `qwen3.8-flash-next-iq3_s`, context 200000, `/props` + `/slots` present).
- **Token counting**: `/v1/messages/count_tokens` → `{"input_tokens": N}` (verified
  live; the suite's padded sizes are the engine's own counts).
- **Metrics**: the Strata `/metrics` shape maps onto the sampler as-is —
  `live.queued` ✓, `engine.max_context` + `live.prompt_tokens`/`generated` ✓ (KV
  derived), `hardware.gpu_util`/`gpu_mem_used`/`gpu_mem_total` ✓ (bytes → MiB),
  `totals{...}` ✓ (including the `drafts_offered`/`drafts_accepted` speculative
  counters, which the split ignores). Fields Strata does not carry (`live.running`,
  `live.waiting`) degrade to `None` → "unavailable" in the report.
- **Launch equivalence**: the suite emits
  `strata launch --context <largest prompt> --parallel <min(C, 8)> --kv int8 --yes --no-tui`
  when the target is Strata. `--parallel` caps at 8 (documented maximum,
  `engine/docs/TERMINAL_LAUNCH.md`): a matrix C above it runs with server-side
  queueing — measured (TTFT/latency, queue depth), never hidden. The full
  matrix-condition → flag mapping lives in REPORT.md § "Strata launch-parameter
  equivalence".

## 3. Config-only targeting (a third-party engine)

```sh
python bench/agentic/run_suite.py \
    --base-url http://host:port --model <model-id> --api-key "$KEY" \
    --engine openai-compatible --sizes 4096 --C 1 --smoke
```

That is the whole contract: base URL, model, optional key. Everything else defaults
to the owner-approved design; pin it with `--config <file>` for reproducibility (the
config JSON round-trips `BenchConfig.to_dict()`, and unknown keys are ignored, never
fatal — an old config file without `engine` simply gets `auto`).

## 4. Comparing engines honestly

- **Same requests, same sampling**: `temperature` is pinned to 0.0 and every request
  carries a `seed` derived from the master seed; both engines receive byte-identical
  request bodies (the `model` field is the only one that follows the target).
- **Deterministic seeding**: master seed → per-session derivation uses crc32 (not
  process-salted `hash()`), so reruns reproduce across machines and processes.
- **Token counts are per-engine truth**: prompt sizes are padded and counted with the
  target engine's own tokenizer (server `count_tokens` when exposed). Counts differ
  slightly across engines; the suite records engine-reported `usage` per request and
  the realized size per cell, and comparisons quote each engine's own numbers — they
  are never rescaled to a common tokenizer.
- **Same SLO template**: the SLO config (P95 TTFT anchors at 32k/128k, P95 TPOT,
  error rate) is engine-independent; keep it identical across engines — and remember
  overload behaviour differs by design (the in-repo engine refuses with 429/503 under
  overload; those are counted separately from crashes/timeouts, never mixed).
- **Concurrency equivalence is about slots, not labels**: what matters is the target's
  serving slots (Strata `--parallel` ≤ 8; the in-repo engine's batch slots). A C above
  the slot count measures queueing — the report carries the measured `workers` /
  `max_inflight` and the server's own queue depth, so a comparison is always against
  what actually executed.
- **One timing convention**: client wall clock around SSE (repo convention,
  `docs/BENCHMARKS.md` — "client-side timing only ... engine-side timers are never
  quoted"). Engine-side numbers are sampled from `/metrics` only for the prefill/decode
  split and the gauges, and are labelled with their source.
- **Match the engine knobs that move the metric you compare**: speculative decoding
  (decode tok/s), prefill cap (TTFT at high C), KV format (memory and numerics). The
  Strata notes list them; the in-repo equivalents are the flags in
  `configs/strata-iq3s-*-ctx131k.json`.

## 5. Verification checklist for a new target

1. Harness first, no GPU: `python bench/agentic/run_suite.py --mock --smoke`
   (add `--engine strata` to smoke the Strata-shaped surface).
2. Against the real engine, start with the C=1 4k smoke (`--smoke`): canaries,
   batch-invariance, one SLO table — before any matrix.
3. Read `report.md` → "Metric availability": fields marked unavailable are fine; a
   crash is not.
4. Only then scale up (`--sizes ... --C ...`), and keep the SLO template and seeds
   identical across the engines being compared.
