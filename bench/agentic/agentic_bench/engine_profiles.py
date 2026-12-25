"""engine_profiles.py - target-engine profiles: what the suite knows about the server it
is measuring, how that server identified itself, and the launch guidance that goes with it.

The suite's client speaks one protocol: the OpenAI-compatible HTTP surface (SSE chat
completions, /v1/models, /v1/messages/count_tokens, /metrics). Both serving stacks in
this repo's orbit - the in-repo engine (``engine/serve/server.py --engine hydragen``)
and the Strata product (``strata launch``) - expose that same surface, and since v0.3.4
their /v1/status reports a ``"service"`` family marker (``hydragen`` for the in-repo
engine, ``strata`` for the product server), so adapting the suite to either stack is NOT a
second protocol. The adapter work is:

  1. honest detection of what is on the other end (``detect``),
  2. per-stack launch-parameter equivalence guidance (``strata_launch_command`` +
     notes; the matrix conditions -> flags mapping lives in REPORT.md),
  3. metrics-shape tolerance: the sampler (metrics.py) digs field-by-field and every
     field it cannot find stays None -> "unavailable" in the report. Strata's /metrics
     shape maps cleanly onto it (live.queued, engine.max_context, hardware.gpu_*,
     totals{prompt_ms,decode_ms,...}); fields Strata does not carry (live.running)
     simply degrade,
  4. a generic profile for any third-party OpenAI-compatible engine - the porting
     contract is written down in bench/agentic/PORTING.md.

Profiles (``--engine``):
  auto              detect, then resolve: strata-family -> "strata", else
                    "openai-compatible" (the default)
  hydragen          the in-repo engine served by engine/serve/server.py
  strata            the Strata product server (``strata launch``)
  openai-compatible any third-party server: config-only targeting, token counting via
                    the server's count_tokens when exposed (else the marked chars/4
                    fallback), metrics degrading field-by-field
"""
from __future__ import annotations

from dataclasses import dataclass, field

PROFILES = ("auto", "hydragen", "strata", "openai-compatible")

#: The /v1/status "service" markers the server.py handler family reports (v0.3.4 C4.1):
#: "hydragen" from engine/serve/server.py --engine hydragen (and its mock), "strata" from
#: the same server --engine strata and from the Strata product server.  Either one means
#: the same protocol family; a marker outside this tuple is a third-party engine.
STRATA_FAMILY_SERVICES = ("hydragen", "strata")

#: ``strata launch --parallel N`` answers "Requests answered at the same time, 1 to 8"
#: (engine/docs/TERMINAL_LAUNCH.md, flags table). A matrix C above this is served with
#: server-side queueing - measured, never hidden (see strata_notes).
STRATA_MAX_PARALLEL = 8

#: Largest matrix prompt the launch equivalence assumes when none is given (the
#: owner-approved matrix tops out at 128k).
DEFAULT_MATRIX_MAX_TOKENS = 131072

HYDRAGEN_LAUNCH_HINT = ("python engine/serve/server.py --engine hydragen "
                        "--config <config.json>")


@dataclass
class EngineProfile:
    """What the suite resolved about its target, and the guidance that goes with it."""
    name: str                                  # hydragen | strata | openai-compatible
    family: str                                # strata | generic
    choice: str                                # the --engine value that produced this
    detected: dict = field(default_factory=dict)
    launch_hint: str = ""                      # "" = no launch guidance (generic)
    notes: list = field(default_factory=list)  # equivalence / fairness notes


def detect(client) -> dict:
    """Best-effort, read-only: what does the server say about itself?

    Beyond client.probe() (/health, /v1/models) this asks /v1/status for the service
    family marker and the engine version, and probes the llama.cpp-style introspection
    endpoints (/props, /slots) the server.py family carries. Every field is optional:
    an unreachable or bare server yields the generic profile, never an error.

    Returns {"profile": "strata"|"openai-compatible", "service": str|None,
             "engine_version": str|None, "concurrency": dict|None,
             "context_native": int|None, "props_endpoint": bool, "slots_endpoint": bool,
             "status": dict|None}
    """
    out = {"profile": "openai-compatible", "service": None, "engine_version": None,
           "concurrency": None, "context_native": None,
           "props_endpoint": False, "slots_endpoint": False, "status": None}
    status = client.get_json("/v1/status", timeout_s=10.0)
    if isinstance(status, dict):
        out["status"] = status
        out["service"] = status.get("service")
        out["engine_version"] = status.get("engine")
        out["concurrency"] = status.get("concurrency")
        ctx = status.get("context")
        if isinstance(ctx, dict):
            out["context_native"] = ctx.get("native") or ctx.get("max_positions")
        if out["service"] in STRATA_FAMILY_SERVICES:
            out["profile"] = "strata"           # the server.py handler family, whichever name it answers with
    # marker probes only - never required, and one-shot (the run start), not per cell
    out["props_endpoint"] = client.get_json("/props", timeout_s=5.0) is not None
    out["slots_endpoint"] = client.get_json("/slots", timeout_s=5.0) is not None
    return out


def resolve(engine_choice: str, detected: dict | None,
            max_prompt_tokens: int = 0, max_c: int = 0) -> EngineProfile:
    """The operator's --engine choice wins; auto maps the detection result.

    max_prompt_tokens / max_c feed the launch guidance (context window covering the
    largest prompt, parallel slots at least the largest C the docs allow)."""
    detected = detected or {}
    choice = (engine_choice or "auto").lower()
    if choice not in PROFILES:
        raise ValueError(f"unknown engine profile {engine_choice!r} (want one of {PROFILES})")
    if choice == "auto":
        choice = "strata" if detected.get("profile") == "strata" else "openai-compatible"
    if choice == "strata":
        return EngineProfile(
            name="strata", family="strata", choice=engine_choice or "auto", detected=detected,
            launch_hint=strata_launch_command(max_prompt_tokens, max_c),
            notes=strata_notes(max_c))
    if choice == "hydragen":
        return EngineProfile(
            name="hydragen", family="strata", choice=engine_choice, detected=detected,
            launch_hint=HYDRAGEN_LAUNCH_HINT,
            notes=["In-repo engine: engine/serve/server.py serves it; the suite is a client "
                   "and never loads the engine. The context guard reads context_length from "
                   "/v1/models, so the launched window decides when sessions stop planning "
                   "turns (REPORT.md, fixed-128k case)."])
    return EngineProfile(
        name="openai-compatible", family="generic", choice=engine_choice or "auto",
        detected=detected,
        notes=["Config-only targeting: --base-url, --model, --api-key. No launch hint - the "
               "engine's own launch documentation governs (PORTING.md).",
               "Token counting: /v1/messages/count_tokens when the engine exposes it, else "
               "the chars/4 heuristic, marked as an estimate everywhere it is used.",
               "Metrics degrade field-by-field: anything /metrics does not expose is "
               "reported unavailable, and the prefill/decode split falls back to the "
               "client-side estimate (marked)."])


def strata_launch_command(max_prompt_tokens: int = 0, max_c: int = 0,
                          port: int | None = None, api_key: bool = False) -> str:
    """The recommended ``strata launch`` for a matrix with these extremes.

    Equivalence rules (engine/docs/TERMINAL_LAUNCH.md flags table):
      --context  covers the largest prompt (a number of tokens is accepted; the suite's
                 context guard reads the window the server reports, so the launch value
                 is what fairness hinges on, not headroom beyond it);
      --parallel min(max_c, STRATA_MAX_PARALLEL) - the documented ceiling is 8;
      --kv int8  matches the in-repo engine config (configs/strata-iq3s-*-ctx131k.json);
      --yes --no-tui  headless, the way a bench host launches.
    Model selection is left to the operator (--family/--model or --model-path): the
    server's reported id names the pack (e.g. qwen3.8-flash-next-iq3_s -> iq3_s)."""
    ctx = max(max_prompt_tokens or DEFAULT_MATRIX_MAX_TOKENS, 4096)
    parts = ["strata launch",
             "--context", str(ctx),
             "--parallel", str(max(1, min(max_c or 1, STRATA_MAX_PARALLEL))),
             "--kv", "int8", "--yes", "--no-tui"]
    if port:
        parts += ["--port", str(port)]
    if api_key:
        parts += ["--api-key-env", "STRATA_BENCH_KEY"]
    return " ".join(parts)


def strata_notes(max_c: int = 0) -> list:
    """The fairness notes that go with a Strata target (kept next to the command so
    stdout, manifest and report all carry the same caveats)."""
    notes = []
    if max_c and max_c > STRATA_MAX_PARALLEL:
        notes.append(f"--parallel caps at {STRATA_MAX_PARALLEL} (documented maximum): matrix "
                     f"C={max_c} runs with server-side queueing - not slot-for-slot "
                     "equivalent, but the queueing is measured (TTFT/latency), not hidden.")
    notes.append("--kv int8 matches the in-repo engine config; q4_0 halves KV memory but "
                 "changes numerics - pin the format when comparing memory modes.")
    notes.append("Speculative decoding moves decode tok/s: match drafters across engines "
                 "(--mtp / --drafting / --set spec=...) or disable both when comparing "
                 "decode rates.")
    notes.append("Prefill cap: the in-repo config uses --prefill auto:16384; the Strata "
                 "engine default may differ (the running server reported prefill_cap "
                 "8192). Match with --set prefill=<N> when comparing TTFT at high C.")
    notes.append("Prompt sizes are counted with the target's own tokenizer "
                 "(/v1/messages/count_tokens); every request records the engine-reported "
                 "usage, so cross-engine comparisons quote each engine's own counts.")
    return notes
