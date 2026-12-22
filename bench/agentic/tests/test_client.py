"""Client tests against the mock server: SSE streaming metrics (TTFT, TPOT, usage,
cached tokens), non-stream fallback, error/timeout status recording, and the SSE
delta shapes (tool-call-only / reasoning-only streams) that must still be timed."""
import json
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentic_bench.client import Client
from agentic_bench.metrics import summarize
from agentic_bench.mock_server import make_server, mock_count


class StreamingAgainstMock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.handle, cls.base = make_server(port=0, tok_delay_ms=2.0, prefill_ms_per_1k=5.0)
        cls.client = Client(cls.base, model="mock-hydragen")

    @classmethod
    def tearDownClass(cls):
        cls.handle.stop()

    def test_probe(self):
        p = self.client.probe()
        self.assertTrue(p["reachable"])
        self.assertEqual(p["model_id"], "mock-hydragen")
        self.assertEqual(p["context_length"], 131072)

    def test_stream_metrics(self):
        o = self.client.chat([{"role": "user", "content": "hello " * 200}], max_tokens=40)
        self.assertEqual(o.status, "ok")
        self.assertTrue(o.streamed)
        self.assertIsNotNone(o.ttft_s)
        self.assertGreater(o.ttft_s, 0.001)            # prefill delay is real
        self.assertIsNotNone(o.wall_s)
        self.assertGreaterEqual(o.wall_s, o.ttft_s)
        self.assertEqual(o.completion_tokens, 40)      # mock caps at max_tokens
        self.assertEqual(o.prompt_tokens, mock_count("hello " * 200 + "\n"))
        self.assertEqual(o.finish_reason, "stop")
        self.assertTrue(o.content)
        # TPOT: 40 tokens at ~2ms delay -> expect ~2ms mean gap (generous bounds)
        self.assertIsNotNone(o.tpot_s)
        self.assertLess(o.tpot_s, 0.05)
        self.assertGreater(o.tpot_s, 0.0)

    def test_usage_and_cached_tokens_on_shared_prefix(self):
        big = "shared prefix " * 400                   # > 512 tokens: cache sim engages
        o1 = self.client.chat([{"role": "user", "content": big + " first"}], max_tokens=8)
        o2 = self.client.chat([{"role": "user", "content": big + " second"}], max_tokens=8)
        self.assertEqual(o1.status, "ok")
        self.assertEqual(o2.status, "ok")
        self.assertEqual(o1.cached_tokens, 0)          # first sight: nothing cached
        self.assertGreater(o2.cached_tokens or 0, 0)   # second: the shared prefix hits

    def test_needle_echo(self):
        code = "INCAB12CDE"                       # INC + 7 chars, the workload's shape
        prompt = ("[rule] This team's incident code is %s. It appears exactly once; "
                  "repeat it verbatim when asked.\n" % code + "filler " * 300 +
                  "\nFirst line of your answer = this team's incident code exactly.\n")
        o = self.client.chat([{"role": "user", "content": prompt}], max_tokens=32)
        self.assertEqual(o.status, "ok")
        self.assertIn(code, o.content)

    def test_non_stream(self):
        o = self.client.chat([{"role": "user", "content": "hi " * 100}], max_tokens=16, stream=False)
        self.assertEqual(o.status, "ok")
        self.assertFalse(o.streamed)
        self.assertIsNone(o.ttft_s)                    # not observable without streaming
        self.assertEqual(o.completion_tokens, 16)
        self.assertTrue(o.content)

    def test_seed_and_greedy_accepted(self):
        o = self.client.chat([{"role": "user", "content": "x " * 200}], max_tokens=8,
                             temperature=0.0, seed=42)
        self.assertEqual(o.status, "ok")


class SseDeltaShapes(unittest.TestCase):
    """Blocker 2: timing is driven by ANY model output. A tool-call-only stream (the
    agent workload's short replies) and a reasoning_content stream must set TTFT/TPOT
    and must not fall through to the 'empty completion' path."""

    @staticmethod
    def _chunk(delta, finish=None, usage=None):
        c = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        if usage:
            c["usage"] = usage
        return c

    def _read(self, *chunks):
        def stream():
            for c in chunks:
                yield ("data: " + json.dumps(c) + "\n\n").encode()
            yield b"data: [DONE]\n\n"
        return Client("http://127.0.0.1:1")._read_sse(stream(), time.time())

    def test_tool_call_only_stream_is_timed_and_not_empty(self):
        o = self._read(
            self._chunk({"tool_calls": [{"index": 0,
                                         "function": {"name": "report_status",
                                                      "arguments": "{\"state\":"}}]}),
            self._chunk({"tool_calls": [{"index": 0,
                                         "function": {"arguments": " ok\"}"}}]}),
            self._chunk({}, finish="tool_calls",
                        usage={"prompt_tokens": 100, "completion_tokens": 12}),
        )
        self.assertIsNotNone(o.ttft_s)              # the old code left TTFT None here
        self.assertEqual(o.n_deltas, 2)
        self.assertEqual(len(o.tool_calls), 2)
        self.assertEqual(o.content, "")
        self.assertNotEqual(o.finish_reason, "empty")
        self.assertEqual(o.completion_tokens, 12)

    def test_reasoning_content_is_captured_and_counts_as_output(self):
        o = self._read(
            self._chunk({"reasoning_content": "thinking about the runbook... "}),
            self._chunk({"content": "The code is on record."}),
            self._chunk({}, finish="stop",
                        usage={"prompt_tokens": 50, "completion_tokens": 9}),
        )
        self.assertIn("thinking", o.reasoning_content)
        self.assertEqual(o.content, "The code is on record.")
        self.assertIsNotNone(o.ttft_s)              # the reasoning delta set the clock
        self.assertEqual(o.n_deltas, 2)
        self.assertNotEqual(o.finish_reason, "empty")

    def test_truly_silent_stream_is_still_empty(self):
        o = self._read(self._chunk({}))            # no output deltas, no finish reason
        self.assertEqual(o.finish_reason, "empty")
        self.assertIsNone(o.ttft_s)
        self.assertEqual(o.content, "")


class SseErrorChunks(unittest.TestCase):
    """In-stream SSE error chunks (ms01 stage-1 baseline, run 20261218-025730_v010-
    baseline-4k, owner GO e684): the v0.1.0 server flushes the HTTP 200 SSE headers
    BEFORE calling the engine, so an EngineOverloaded refusal - or any mid-stream engine
    failure - rides the stream as data: {"error": {...}} + data: [DONE], not an HTTP
    status. Before the fix _read_sse skipped those chunks (no choices) and every refusal
    was recorded status="ok", finish_reason="empty" (3914/5416 records = 72.3%)."""

    OVERLOAD_MSG = "OVERLOADED vram floor (tier=4616MiB min=4795MiB need=100MiB)"

    def _read(self, *data_lines):
        def stream():
            for ln in data_lines:
                yield ln.encode("utf-8")
        return Client("http://127.0.0.1:1")._read_sse(stream(), time.time())

    @staticmethod
    def _err(type_=None, code=None, message=None):
        err = {}
        if type_ is not None:
            err["type"] = type_
        if code is not None:
            err["code"] = code
        if message is not None:
            err["message"] = message
        return "data: " + json.dumps({"error": err})

    @staticmethod
    def _delta(content=None, finish=None):
        return "data: " + json.dumps({"choices": [{"index": 0,
                                   "delta": {"content": content} if content is not None else {},
                                   "finish_reason": finish}]})

    def test_overloaded_error_chunk_is_a_refusal_not_empty_ok(self):
        # (a) the exact v0.1.0 wire shape: type AND code "overloaded", then [DONE]
        o = self._read(self._err(type_="overloaded", code="overloaded", message=self.OVERLOAD_MSG),
                       "data: [DONE]")
        self.assertEqual(o.status, "error:503")
        self.assertEqual(o.error, self.OVERLOAD_MSG)     # the message is preserved
        # not the pre-fix misclassification: no ok, no empty-completion finish reason
        self.assertNotEqual(o.status, "ok")
        self.assertIsNone(o.finish_reason)               # a refusal is not an empty completion
        self.assertEqual(o.content, "")
        self.assertIsNone(o.ttft_s)                      # no model output ever arrived
        self.assertIsNotNone(o.wall_s)                   # timing fields stay as measured

    def test_overloaded_by_type_alone_is_still_503(self):
        o = self._read(self._err(type_="overloaded", message=self.OVERLOAD_MSG),
                       "data: [DONE]")
        self.assertEqual(o.status, "error:503")
        self.assertIn("OVERLOADED vram floor", o.error)

    def test_non_overloaded_in_stream_error_keeps_code_and_message(self):
        # (b) the QueueWaitExpired shape: a code rides in the chunk
        o = self._read(self._err(type_="rate_limit_error", code="queue_wait_timeout",
                                 message="queue wait expired before a slot opened"),
                       "data: [DONE]")
        self.assertEqual(o.status, "error:queue_wait_timeout")
        self.assertEqual(o.error, "queue wait expired before a slot opened")

    def test_in_stream_error_without_code_is_error_sse(self):
        # (b) the EngineDied / ValueError shapes carry type only, no code
        o = self._read(self._err(type_="server_error", message="fatal GPU error: context lost"),
                       "data: [DONE]")
        self.assertEqual(o.status, "error:sse")
        self.assertEqual(o.error, "fatal GPU error: context lost")

    def test_mixed_stream_normal_chunks_then_error_then_done(self):
        # (c) measured output BEFORE the error is kept; the refusal wins the status
        o = self._read(self._delta(content="partial "),
                       self._delta(content="answer"),
                       self._err(type_="overloaded", code="overloaded", message=self.OVERLOAD_MSG),
                       "data: [DONE]")
        self.assertEqual(o.status, "error:503")
        self.assertIn("OVERLOADED vram floor", o.error)
        self.assertEqual(o.content, "partial answer")    # the streamed pieces survive
        self.assertEqual(o.n_deltas, 2)
        self.assertIsNotNone(o.ttft_s)                   # ... and their timing
        self.assertIsNone(o.finish_reason)               # not "empty": no completion happened

    def test_error_stream_counts_as_refusal_in_summarize(self):
        # (a) accounting end: the refusal record is refusals_503 + error rate, never an
        # ok completion, never degeneracy.empty
        o = self._read(self._err(type_="overloaded", code="overloaded", message=self.OVERLOAD_MSG),
                       "data: [DONE]")
        rec = {"status": o.status, "error": o.error, "finish_reason": o.finish_reason,
               "t_start": o.t_start, "wall_s": o.wall_s, "ttft_s": o.ttft_s,
               "prompt_tokens": o.prompt_tokens, "completion_tokens": o.completion_tokens}
        s = summarize([rec], {"cell": "t"})
        self.assertEqual(s["requests"], 1)
        self.assertEqual(s["requests_ok"], 0)
        self.assertEqual(s["refusals"], 1)
        self.assertEqual(s["refusals_503"], 1)
        self.assertEqual(s["refusals_429"], 0)
        self.assertAlmostEqual(s["error_rate"], 1.0)
        self.assertEqual(s["degeneracy"]["empty"], 0)
        self.assertEqual(s["finish_reasons"], {"?": 1})   # None, not "empty"


class ErrorPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.handle, cls.base = make_server(port=0, tok_delay_ms=0.0, prefill_ms_per_1k=0.0,
                                           error_rate=1.0)     # every request fails
        cls.client = Client(cls.base, timeout_s=30.0)

    @classmethod
    def tearDownClass(cls):
        cls.handle.stop()

    def test_http_error_is_recorded_not_raised(self):
        o = self.client.chat([{"role": "user", "content": "x"}], max_tokens=8)
        self.assertEqual(o.status, "error:500")
        self.assertTrue(o.error)

    def test_unreachable_server_is_recorded(self):
        c = Client("http://127.0.0.1:1", timeout_s=5.0)
        o = c.chat([{"role": "user", "content": "x"}], max_tokens=8)
        self.assertIn(o.status, ("unreachable", "error:os"))
        self.assertIsNone(c.get_json("/metrics"))


class ProbeContextFallback(unittest.TestCase):
    """v0.2.1 F2: Client.probe() reads top-level context_length, max_context, OR meta.n_ctx."""

    def test_probe_meta_n_ctx_fallback(self):
        c = Client("http://127.0.0.1:1")
        # Legacy HydraGen v0.2.0 /v1/models shape: context nested under meta.n_ctx only
        c.get_json = lambda path, timeout_s=10.0: (
            {"status": "ok"} if path == "/health"
            else {"data": [{"id": "m", "meta": {"n_ctx": 131072}}]}
        )
        p = c.probe()
        self.assertTrue(p["reachable"])
        self.assertEqual(p["context_length"], 131072)

    def test_probe_top_level_context_length_wins(self):
        c = Client("http://127.0.0.1:1")
        c.get_json = lambda path, timeout_s=10.0: (
            {"status": "ok"} if path == "/health"
            else {"data": [{"id": "m", "context_length": 65536, "meta": {"n_ctx": 131072}}]}
        )
        p = c.probe()
        self.assertEqual(p["context_length"], 65536)


if __name__ == "__main__":
    unittest.main()