"""mock_server.py - a stdlib mock of the HydraGen OpenAI-compatible server, for dry runs
when no engine/GPU/model is available (and for the suite's own unit tests).

It implements the parts of engine/serve/server.py's surface the suite talks to:

  GET  /health                     {"status": "ok"}
  GET  /v1/models                  {"data": [{"id": ..., "context_length": ...}]}
  POST /v1/chat/completions        stream (SSE) + non-stream, usage with
                                   prompt_tokens_details.cached_tokens, finish_reason,
                                   chat_template_kwargs.enable_thinking accepted
  POST /v1/messages/count_tokens   {"input_tokens": N} - counts WITHOUT running "the model"
  GET  /metrics                    the HydraGen JSON shape (live/totals/engine/hardware/requests)

With ``strata=True`` the mock speaks the Strata product server's surface instead (the
shapes verified against the live server, engine 0.1.67):

  GET  /v1/status                  {"service": "strata", "engine": ..., "context": {...},
                                   "concurrency": {"serving": N}, "dialects": [...], ...}
  GET  /props, /slots              the llama.cpp-style introspection endpoints
  GET  /metrics                    the Strata shape: live WITHOUT running/waiting (the
                                   sampler must degrade that field, not raise), bytes-valued
                                   hardware.gpu_mem_*, totals with drafts_* counters

so ``run_suite.py --mock --smoke --engine strata`` smokes the whole Strata path with no
Strata server (and no GPU) anywhere near.

Behaviour it simulates so the harness exercises real code paths:
  * a prefill delay proportional to prompt tokens, then per-token SSE delays (TTFT/TPOT
    are real numbers, not zeros);
  * a prefix-cache simulation: cached_tokens = the longest prefix shared with a recent
    request (so shared-prefix and growth sessions show cache hits);
  * needle echo: planted codes ("incident code is INCxxxx" / "CODEX NOTE ... is TOKEN")
    come back verbatim, and the fixed QA canaries have an answer key - enough to prove the
    canary plumbing end to end. Anything else gets deterministic filler text;
  * fault injection flags for the error/degeneracy paths: --error-rate, --degenerate-rate,
    --premature-eos-rate.

The token count here is a deterministic chars/4 heuristic - a DRY RUN number, never
presented as engine truth (the real suite counts with the engine's own tokenizer).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CHARS_PER_TOKEN = 4.0

QA_ANSWER_KEY = {
    "what is 17 times 23": "391",
    "prime numbers between 90 and 110": "97, 101, 103, 107",
    "which is larger, 9/10 or 10/11": "10/11",
    "what does gtin stand for": "Global Trade Item Number",
}

FILLER_WORDS = ("kernel allocator thread segment page fault eviction window quota radix tensor "
                "expert router batch slot stream pinned cache token layer gradient weight matrix").split()


def mock_count(text: str) -> int:
    """The mock's deterministic token count (chars/4, min 1)."""
    return max(1, int(len(text or "") / CHARS_PER_TOKEN))


def _needle_in(text: str) -> str:
    """The code planted in a prompt, if any (workload needle or CODEX NOTE canary).

    Two prompt families plant codes: the workload's "incident code is INCxxxxxxx" and the
    canary battery's "CODEX NOTE: ... token for rack N is CODE." Both codes are
    alphanumeric (the canary may carry a dash, as the repo's own needles do)."""
    m = re.search(r"incident code is (INC[A-Z0-9]{5,12})", text)
    if m:
        return m.group(1)
    m = re.search(r"CODEX NOTE: the maintenance window token for rack \d+ is ([A-Z0-9][A-Z0-9-]{3,14})\.", text)
    if m:
        return m.group(1)
    return ""


def _qa_answer(text: str):
    low = text.lower()
    for q, a in QA_ANSWER_KEY.items():
        if q in low:
            return a
    return None


class MockState:
    """Shared server state: totals, recent prompts (prefix-cache sim), fault knobs."""

    def __init__(self, model: str = "mock-hydragen", context_length: int = 131072,
                 prefill_ms_per_1k: float = 25.0, tok_delay_ms: float = 5.0,
                 error_rate: float = 0.0, degenerate_rate: float = 0.0,
                 premature_eos_rate: float = 0.0, jitter_ms: float = 0.0, seed: int = 7,
                 strata: bool = False):
        self.model = model
        self.context_length = context_length
        self.strata = strata
        self.prefill_ms_per_1k = prefill_ms_per_1k
        self.tok_delay_ms = tok_delay_ms
        self.error_rate = error_rate
        self.degenerate_rate = degenerate_rate
        self.premature_eos_rate = premature_eos_rate
        self.jitter_ms = jitter_ms
        self.rnd = random.Random(seed)
        self.lock = threading.Lock()
        self.totals = {"prompt_tokens": 0, "output_tokens": 0, "requests": 0, "reused": 0,
                       "prompt_ms": 0.0, "decode_ms": 0.0, "drafts_offered": 0, "drafts_accepted": 0}
        self.recent: deque = deque(maxlen=64)        # (text, prompt_tokens) for the prefix sim
        self.inflight = 0
        self.last_prompt_tokens = 0                 # for the Strata-shaped live block
        self.started = time.time()
        self.request_log: deque = deque(maxlen=256)

    def cached_tokens_for(self, text: str) -> int:
        """Prefix-cache simulation: the longest character prefix shared with a recent prompt."""
        best = 0
        for prev, _pt in self.recent:
            n = min(len(prev), len(text))
            # cap the comparison window: prefixes longer than this are unrealistic here
            n = min(n, 300_000)
            if n <= best:
                continue
            # fast path: compare in chunks
            i = 0
            step = 4096
            while i < n:
                chunk = min(step, n - i)
                if prev[i:i + chunk] != text[i:i + chunk]:
                    break
                i += chunk
            best = max(best, i)
        return int(best / CHARS_PER_TOKEN)


class MockHandler(BaseHTTPRequestHandler):
    state: MockState            # set by start()

    def log_message(self, *args):     # quiet: the suite prints its own progress
        pass

    # ------------------------------------------------------------------ helpers
    def _authorized(self) -> bool:
        return True                     # the mock has no api key; accept anything

    def _send_json(self, code: int, obj: dict):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            return json.loads(raw)
        except Exception:
            return {}

    # ------------------------------------------------------------------ GET
    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        s = self.state
        if path in ("/health", "/api/health"):
            self._send_json(200, {"status": "ok", "engine": "mock"})
        elif path in ("/v1/models", "/models"):
            self._send_json(200, {"object": "list", "data": [
                {"id": s.model, "object": "model", "context_length": s.context_length}]})
        elif path == "/metrics":
            self._send_json(200, self._metrics())
        elif path == "/v1/status":
            if s.strata:
                self._send_json(200, self._status())
            else:
                self._send_json(404, {"error": {"message": "not found"}})
        elif path == "/props":
            if s.strata:
                self._send_json(200, {"total_slots": 1, "model_alias": s.model,
                                      "default_generation_settings": {
                                          "n_ctx": s.context_length,
                                          "params": {"n_predict": -1}}})
            else:
                self._send_json(404, {"error": {"message": "not found"}})
        elif path == "/slots":
            if s.strata:
                with s.lock:
                    busy = s.inflight > 0
                    pt = s.last_prompt_tokens if busy else 0
                self._send_json(200, [{"id": 0, "n_ctx": s.context_length,
                                       "is_processing": busy, "n_prompt_tokens": pt}])
            else:
                self._send_json(404, {"error": {"message": "not found"}})
        else:
            self._send_json(404, {"error": {"message": "not found"}})

    def _status(self) -> dict:
        """The Strata product server's self-description (shape verified against the
        live server, engine 0.1.67: service/model/context/concurrency/dialects/...)."""
        s = self.state
        with s.lock:
            busy = s.inflight > 0
            requests = s.totals["requests"]
        return {
            "service": "strata", "model": s.model, "loaded": True, "auto_load": True,
            "structured_output": {"formats": ["json_object", "json_schema"],
                                  "method": "prompt_and_validate",
                                  "constrained_decoding": False, "stream_buffered": True},
            "engine": "mock-strata", "started": int(s.started),
            "uptime_s": int(time.time() - s.started),
            "cache_max_tokens": s.context_length,
            "context": {"native": s.context_length, "max_positions": s.context_length},
            "concurrency": {"serving": 1, "requested": 1},
            "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
            "vision": {"enabled": False, "available": False, "error": None},
            "image_generation": {"enabled": False},
            "activity": {"requests": requests + (1 if busy else 0), "in_flight": 0,
                         "last_request_at": None},
            "last_timings": None, "vram": {"elastic": False}, "machine": None,
        }

    def _metrics(self) -> dict:
        s = self.state
        with s.lock:
            totals = dict(s.totals)
            inflight = s.inflight
            last_pt = s.last_prompt_tokens
        busy = inflight > 0
        if s.strata:
            # the Strata /metrics shape: live WITHOUT running/waiting (the sampler must
            # degrade those to None, not raise), bytes-valued GPU memory, totals carrying
            # the speculative-decoding counters.
            totals.setdefault("drafts_offered", 0)
            totals.setdefault("drafts_accepted", 0)
            return {
                "engine": {"model": s.model, "max_context": s.context_length,
                           "version": "mock-strata", "kv": "int8", "prefill_cap": 8192,
                           "spec": 12, "mtp_max": 4},
                "live": {"state": "generating" if busy else "idle", "queued": 0,
                         "phase": "decoding" if busy else "idle",
                         "prompt_tokens": last_pt if busy else 0,
                         "prompt_read": last_pt if busy else 0,
                         "prompt_total": last_pt if busy else 0,
                         "generated": 0, "max_tokens": 0, "elapsed_s": 0.0,
                         "tok_s": None, "tok_s_mean": None, "prefill_tok_s_mean": None,
                         "reused": 0, "tok_s_window_s": None},
                "requests": [],
                "totals": totals,
                "hardware": {"gpu_util": 42.0, "gpu_mem_used": 8 * 1024 ** 3,
                             "gpu_mem_total": 24 * 1024 ** 3, "gpu_temp": 55.0,
                             "ram_used": 16 * 1024 ** 3, "ram_total": 64 * 1024 ** 3,
                             "note": "mock GPU telemetry (fixed values, not real)"},
                "conversation_cache": {"entries": len(s.recent)},
                "time": time.time(),
            }
        return {
            "engine": {"model": s.model, "max_context": s.context_length, "engine": "mock"},
            "live": {"state": "generating" if busy else "idle", "queued": 0, "running": inflight,
                     "waiting": 0, "tok_s": None, "slots": []},
            "requests": [],
            "totals": totals,
            "hardware": {"gpu_util": None, "gpu_mem_used": None, "gpu_mem_total": None,
                         "note": "mock server exposes no GPU telemetry"},
            "conversation_cache": {"entries": len(s.recent)},
            "park_disk": {"enabled": False},
            "time": time.time(),
        }

    # ------------------------------------------------------------------ POST
    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/")
        body = self._read_body()
        if path == "/v1/chat/completions":
            self._chat(body)
        elif path == "/v1/messages/count_tokens":
            self._count_tokens(body)
        else:
            self._send_json(404, {"error": {"message": "not found"}})

    def _count_tokens(self, body: dict):
        """Rendered-and-counted, no model run - same contract as the real server."""
        s = self.state
        text = body.get("system") or ""
        for m in body.get("messages") or []:
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(b.get("text", "") for b in c if isinstance(b, dict))
            text += (c or "") + "\n"
        self._send_json(200, {"input_tokens": mock_count(text)})

    def _chat(self, body: dict):
        s = self.state
        messages = body.get("messages") or []
        max_tokens = int(body.get("max_tokens") or 256)
        stream = bool(body.get("stream"))
        text = (body.get("system") or "")
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(b.get("text", "") for b in c if isinstance(b, dict))
            text += (c or "") + "\n"

        prompt_tokens = mock_count(text)
        cached = s.cached_tokens_for(text) if prompt_tokens > 512 else 0
        needle = _needle_in(text)
        qa = _qa_answer(text)

        # fault injection decided up front (deterministic per request content for reproducibility)
        h = int(hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:8], 16)
        rnd = random.Random(h)
        error = rnd.random() < s.error_rate
        degenerate = (not error) and rnd.random() < s.degenerate_rate
        premature = (not error) and (not degenerate) and rnd.random() < s.premature_eos_rate

        # prefill phase: prefill_ms_per_1k is ms per 1000 tokens, so seconds = tokens * ms_per_1k / 1e6
        prefill_s = prompt_tokens * s.prefill_ms_per_1k / 1_000_000.0
        time.sleep(prefill_s + (rnd.random() * s.jitter_ms / 1000.0))

        with s.lock:
            s.inflight += 1
            s.last_prompt_tokens = prompt_tokens
            s.totals["prompt_tokens"] += prompt_tokens
            s.totals["reused"] += cached
            s.totals["requests"] += 1
            s.totals["prompt_ms"] += prefill_s * 1000.0
            s.recent.append((text, prompt_tokens))

        try:
            if error:
                self._send_json(500, {"error": {"message": "mock injected failure"}})
                return
            if stream:
                self._stream_completion(max_tokens, needle, qa, degenerate, premature,
                                        prompt_tokens, cached)
            else:
                self._json_completion(max_tokens, needle, qa, degenerate, premature,
                                      prompt_tokens, cached)
        finally:
            with s.lock:
                s.inflight -= 1

    # ------------------------------------------------------------------ completions
    def _pieces(self, max_tokens: int, needle: str, qa, degenerate: bool, premature: bool):
        """The token pieces this request will stream (each piece = ~1 token)."""
        rnd = random.Random(max_tokens * 31 + len(needle))
        if needle:
            head = needle + "\nConfirmed: the code is on record and unchanged.\n"
            qa_answer = None
        else:
            head = ""
            qa_answer = qa
        if qa_answer is not None:
            body_text = qa_answer + "\n"
        elif degenerate:
            loop = "the batch slot stream pinned cache token layer gradient weight matrix "
            body_text = (loop * 40)
        else:
            parts = []
            for i in range(max_tokens):
                parts.append(rnd.choice(FILLER_WORDS))
            body_text = " ".join(parts) + "\n"
        full = head + body_text
        # premature EOS: cut well short of what was asked
        if premature:
            cut = max(1, max_tokens // 20)
            full = " ".join(full.split()[:cut]) + "\n"
        # BPE-ish: split into word-ish pieces, each one token
        pieces = [w for w in re.findall(r"\S+\s*", full)]
        return pieces[:max_tokens], ("stop" if not premature else "stop")

    def _usage(self, prompt_tokens: int, cached: int, completion_tokens: int) -> dict:
        return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "prompt_tokens_details": {"cached_tokens": cached}}

    def _stream_completion(self, max_tokens, needle, qa, degenerate, premature,
                           prompt_tokens, cached):
        s = self.state
        pieces, finish = self._pieces(max_tokens, needle, qa, degenerate, premature)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        decode_s = 0.0
        for i, piece in enumerate(pieces):
            if i:
                d = s.tok_delay_ms / 1000.0
                time.sleep(d)
                decode_s += d
            chunk = {"id": "mock-1", "object": "chat.completion.chunk", "created": int(time.time()),
                     "model": s.model,
                     "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        final = {"id": "mock-1", "object": "chat.completion.chunk", "created": int(time.time()),
                 "model": s.model,
                 "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                 "usage": self._usage(prompt_tokens, cached, len(pieces))}
        self.wfile.write(b"data: " + json.dumps(final).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
        with s.lock:
            s.totals["output_tokens"] += len(pieces)
            s.totals["decode_ms"] += decode_s * 1000.0

    def _json_completion(self, max_tokens, needle, qa, degenerate, premature,
                         prompt_tokens, cached):
        s = self.state
        pieces, finish = self._pieces(max_tokens, needle, qa, degenerate, premature)
        text = "".join(pieces)
        time.sleep(len(pieces) * s.tok_delay_ms / 1000.0)
        resp = {"id": "mock-1", "object": "chat.completion", "created": int(time.time()),
                "model": s.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": finish}],
                "usage": self._usage(prompt_tokens, cached, len(pieces))}
        with s.lock:
            s.totals["output_tokens"] += len(pieces)
            s.totals["decode_ms"] += len(pieces) * s.tok_delay_ms
        self._send_json(200, resp)


def make_server(port: int = 0, **state_kwargs) -> tuple:
    """Start the mock on a background thread. Returns (handle, base_url).

    handle.stop() shuts it down; handle.state exposes totals for assertions.
    """
    state = MockState(**state_kwargs)
    handler = type("BoundMockHandler", (MockHandler,), {"state": state})
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    httpd.daemon_threads = True
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    class Handle:
        pass

    h = Handle()
    h.state = state
    h.httpd = httpd

    def stop():
        httpd.shutdown()
        httpd.server_close()

    h.stop = stop
    return h, base


def main():
    ap = argparse.ArgumentParser(description="agentic_bench mock HydraGen server")
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--model", default="mock-hydragen")
    ap.add_argument("--tok-delay-ms", type=float, default=5.0)
    ap.add_argument("--prefill-ms-per-1k", type=float, default=25.0)
    ap.add_argument("--error-rate", type=float, default=0.0)
    ap.add_argument("--degenerate-rate", type=float, default=0.0)
    ap.add_argument("--premature-eos-rate", type=float, default=0.0)
    ap.add_argument("--strata", action="store_true",
                    help="speak the Strata product server's surface (/v1/status, /props, "
                         "/slots, Strata-shaped /metrics) instead of the HydraGen one")
    a = ap.parse_args()
    h, base = make_server(port=a.port, model=a.model, tok_delay_ms=a.tok_delay_ms,
                          prefill_ms_per_1k=a.prefill_ms_per_1k, error_rate=a.error_rate,
                          degenerate_rate=a.degenerate_rate,
                          premature_eos_rate=a.premature_eos_rate, strata=a.strata)
    print(f"mock server on {base} (model {a.model}); Ctrl-C to stop", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        h.stop()


if __name__ == "__main__":
    main()