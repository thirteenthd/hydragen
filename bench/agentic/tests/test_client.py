"""Client tests against the mock server: SSE streaming metrics (TTFT, TPOT, usage,
cached tokens), non-stream fallback, and error/timeout status recording."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentic_bench.client import Client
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


if __name__ == "__main__":
    unittest.main()