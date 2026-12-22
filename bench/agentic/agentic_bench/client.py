"""client.py - the OpenAI-compatible server client: chat completions with SSE
streaming, measured at the client wall clock (the repo bench convention: docs/BENCHMARKS.md
- "client-side timing only ... engine-side timers are never quoted"). The same client
targets the in-repo engine, the Strata product server and any third-party engine that
speaks the surface in PORTING.md - there is no per-engine client code.

Per request the client records:
  ttft_s          first streamed delta carrying model output - content, reasoning_content
                  OR a tool call - after the request (a tool-call-only turn still gets
                  a TTFT/TPOT and is never miscounted as an empty completion)
  tpot_s          mean inter-delta latency = (last delta - first delta) / (n_tokens - 1),
                  using usage.completion_tokens when the server reports it
  wall_s          total request wall time
  prompt_tokens / completion_tokens / cached_tokens   from usage (stream_options.include_usage)
  finish_reason, status ("ok" | "error:<n>" | "timeout" | "unreachable"), content,
  reasoning_content, tool_calls

Nothing here raises on server-side failure: a benchmark run must record errors as data,
not die on them. The v0.1.0 server flushes the 200 SSE headers before the engine runs,
so an admission refusal arrives as an IN-STREAM error chunk ({"error": {...}}), not an
HTTP status: code or type "overloaded" is recorded as status "error:503" (a refusal),
any other in-stream error as "error:<code>" ("error:sse" when the chunk has no code).
"""
from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


@dataclass
class Outcome:
    status: str = "ok"
    error: str = ""
    t_start: float = 0.0
    ttft_s: float | None = None
    wall_s: float | None = None
    tpot_s: float | None = None
    max_gap_s: float | None = None
    n_deltas: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    finish_reason: str | None = None
    content: str = ""
    reasoning_content: str = ""               # thinking-model deltas (reasoning_content)
    tool_calls: list = field(default_factory=list)
    streamed: bool = True
    gaps: list = field(default_factory=list)      # inter-delta arrival gaps (s), for TPOT p95

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "gaps"}
        d["n_gaps"] = len(self.gaps)
        return d


class Client:
    """Minimal stdlib client for any OpenAI-compatible server (see PORTING.md)."""

    def __init__(self, base_url: str, api_key: str = "", model: str = "",
                 timeout_s: float = 1800.0, enable_thinking: bool = False):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.enable_thinking = enable_thinking

    # ------------------------------------------------------------------ plumbing
    def _headers(self, stream: bool = False) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = "Bearer " + self.api_key
        if stream:
            h["Accept"] = "text/event-stream"
        return h

    def get_json(self, path: str, timeout_s: float = 15.0):
        """GET a JSON endpoint; None on any failure (metrics sampling must never raise)."""
        try:
            req = urllib.request.Request(self.base_url + path, headers=self._headers())
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                return json.loads(r.read())
        except Exception:
            return None

    def probe(self) -> dict:
        """What the server says about itself at start: /health, /v1/models, context length.

        Degrades gracefully: every field is best-effort; an unreachable server yields
        {"reachable": False} and the run fails fast with a clear message.
        """
        out = {"base_url": self.base_url, "reachable": False}
        health = self.get_json("/health", timeout_s=10.0)
        out["health"] = health if health is not None else "unreachable"
        models = self.get_json("/v1/models", timeout_s=10.0)
        if isinstance(models, dict):
            data = models.get("data") or []
            if data and isinstance(data[0], dict):
                out["model_id"] = data[0].get("id")
                out["context_length"] = (data[0].get("context_length")
                                         or data[0].get("max_context")
                                         or (data[0].get("meta") or {}).get("n_ctx"))
            out["reachable"] = True
        return out

    # ------------------------------------------------------------------ chat
    def chat(self, messages: list, max_tokens: int, temperature: float = 0.0,
             seed: int | None = None, stream: bool = True, tools: list | None = None,
             extra: dict | None = None) -> Outcome:
        """One chat-completions request. Never raises for server errors: the failure comes
        back as Outcome.status so the orchestrator can record it."""
        body: dict = {"model": self.model or "default", "messages": messages,
                      "max_tokens": max_tokens, "temperature": temperature}
        if seed is not None:
            body["seed"] = seed
        if tools:
            body["tools"] = tools
        if not self.enable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if extra:
            body.update(extra)
        if stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        t0 = time.time()
        try:
            req = urllib.request.Request(self.base_url + "/v1/chat/completions",
                                         json.dumps(body).encode(), self._headers(stream))
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                if stream:
                    return self._read_sse(r, t0)
                return self._read_json(r, t0)
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            return Outcome(status=f"error:{e.code}", error=detail or str(e), t_start=t0,
                           wall_s=time.time() - t0, streamed=stream)
        except (socket.timeout, TimeoutError):
            return Outcome(status="timeout", error="request timed out", t_start=t0,
                           wall_s=time.time() - t0, streamed=stream)
        except urllib.error.URLError as e:
            return Outcome(status="unreachable", error=str(e.reason), t_start=t0,
                           wall_s=time.time() - t0, streamed=stream)
        except OSError as e:                       # connection reset mid-stream etc.
            return Outcome(status="error:os", error=str(e), t_start=t0,
                           wall_s=time.time() - t0, streamed=stream)

    # ------------------------------------------------------------------ readers
    def _read_sse(self, r, t0: float) -> Outcome:
        o = Outcome(t_start=t0, streamed=True)
        first_t = None
        pieces = []                    # (arrival, content piece) - joined into o.content
        arrivals = []                  # EVERY delta carrying model output (content OR
                                       # reasoning OR tool call): the timing series
        reasoning_parts = []
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue                          # keep-alive comments and blank lines
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)
            except Exception:
                continue
            err = d.get("error")
            if err:
                # The v0.1.0 server flushes the HTTP 200 SSE headers BEFORE calling the
                # engine, so an EngineOverloaded refusal (or any mid-stream engine
                # failure) rides the stream as an in-stream error chunk - not an HTTP
                # status (ms01 stage-1 baseline 20261218-025730_v010-baseline-4k: every
                # refusal was misread as an ok/empty completion; owner GO e684). Record
                # it as a failure: the overload refusal is a 503, the rest error:<code>.
                # Timing fields stay as measured; the server ends the stream right after
                # the chunk (data: [DONE]), so stop here.
                if isinstance(err, dict):
                    code = str(err.get("code") or "")
                    typ = str(err.get("type") or "")
                    message = str(err.get("message") or "")
                else:
                    code, typ, message = "", "", str(err)
                o.status = ("error:503" if (code == "overloaded" or typ == "overloaded")
                            else f"error:{code or 'sse'}")
                o.error = message or json.dumps(err)[:300]
                break
            if d.get("usage"):
                u = d["usage"]
                o.prompt_tokens = u.get("prompt_tokens", o.prompt_tokens)
                o.completion_tokens = u.get("completion_tokens", o.completion_tokens)
                details = u.get("prompt_tokens_details") or {}
                if "cached_tokens" in details:
                    o.cached_tokens = details["cached_tokens"]
            choices = d.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                o.finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            piece = delta.get("content")
            reasoning = delta.get("reasoning_content")
            tool_delta = delta.get("tool_calls")
            if reasoning:
                reasoning_parts.append(reasoning)
            if tool_delta:
                for tc in tool_delta:
                    fn = (tc.get("function") or {})
                    o.tool_calls.append({"name": fn.get("name"), "arguments": fn.get("arguments")})
            # Timing is driven by ANY model output. A tool-call-only delta (the agent
            # workload's short replies) and a reasoning delta are output: they must set
            # TTFT/TPOT and must not fall through to the "empty completion" path.
            if piece or reasoning or tool_delta:
                now = time.time()
                if first_t is None:
                    first_t = now
                o.n_deltas += 1
                arrivals.append(now)
                if piece:
                    pieces.append((now, piece))
        o.wall_s = time.time() - t0
        if reasoning_parts:
            o.reasoning_content = "".join(reasoning_parts)
        if first_t is not None:
            o.ttft_s = first_t - t0
            if len(arrivals) > 1:
                span = arrivals[-1] - arrivals[0]
                o.gaps = [b - a for a, b in zip(arrivals, arrivals[1:])]
                o.max_gap_s = max(o.gaps) if o.gaps else None
                ntok = o.completion_tokens or len(arrivals)
                if ntok and ntok > 1 and span > 0:
                    o.tpot_s = span / (ntok - 1)
                elif span > 0:
                    o.tpot_s = span / max(1, len(arrivals) - 1)
            o.content = "".join(p for _, p in pieces)
        else:
            # Streamed but no model output ever arrived: count it as an empty completion.
            # An in-stream error is a refusal/failure, not an empty completion: it keeps
            # finish_reason None ("?" in the histogram), never "empty".
            if o.status == "ok":
                o.finish_reason = o.finish_reason or "empty"
        return o

    def _read_json(self, r, t0: float) -> Outcome:
        d = json.loads(r.read())
        o = Outcome(t_start=t0, streamed=False, wall_s=time.time() - t0)
        u = d.get("usage") or {}
        o.prompt_tokens = u.get("prompt_tokens")
        o.completion_tokens = u.get("completion_tokens")
        details = u.get("prompt_tokens_details") or {}
        if "cached_tokens" in details:
            o.cached_tokens = details["cached_tokens"]
        choices = d.get("choices") or [{}]
        ch = choices[0]
        o.finish_reason = ch.get("finish_reason")
        msg = ch.get("message") or {}
        o.content = msg.get("content") or ""
        o.reasoning_content = msg.get("reasoning_content") or ""
        o.tool_calls = msg.get("tool_calls") or []
        if o.completion_tokens and o.completion_tokens > 1:
            o.tpot_s = o.wall_s / o.completion_tokens      # no stream: wall per token, marked
        return o