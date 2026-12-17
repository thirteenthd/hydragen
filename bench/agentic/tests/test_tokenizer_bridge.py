"""Unit tests for the tokenizer bridge: deterministic counting, exact padding
convergence, filler determinism, and the server counter against the mock server."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentic_bench import tokenizer_bridge as tb
from agentic_bench.mock_server import make_server, mock_count


class Heuristic(unittest.TestCase):
    def test_count_is_deterministic_chars_per_token(self):
        c = tb.HeuristicCounter(4.0)
        self.assertEqual(c.count("abcd"), 1)
        self.assertEqual(c.count("abcdefgh"), 2)
        self.assertEqual(c.count(""), 1)          # min 1
        self.assertTrue(c.is_estimate)

    def test_is_marked_as_estimate(self):
        self.assertTrue(tb.HeuristicCounter().is_estimate)
        self.assertFalse(tb.ServerCountCounter("http://x").is_estimate)

    def test_strata_tools_dir_prefers_engine_over_terminal(self):
        # Item 8: the suite targets the v2 engine tree - engine/tools is searched first,
        # the legacy terminal/tools (v0.1.0) is the fallback, and the v2 path is the
        # canonical answer when neither exists.
        engine = os.path.join(tb.REPO_ROOT, "engine", "tools")
        terminal = os.path.join(tb.REPO_ROOT, "terminal", "tools")
        if os.path.isdir(engine):
            self.assertEqual(tb.STRATA_TOOLS_DIR, engine)
        elif os.path.isdir(terminal):
            self.assertEqual(tb.STRATA_TOOLS_DIR, terminal)
        else:
            self.assertEqual(tb.STRATA_TOOLS_DIR, engine)


class Filler(unittest.TestCase):
    def test_filler_is_deterministic_and_cacheable(self):
        a = tb.filler_text(42, 5000)
        b = tb.filler_text(42, 5000)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 5000)
        self.assertTrue(a.startswith("[42-00000]"))

    def test_filler_truncates(self):
        self.assertEqual(len(tb.filler_text(1, 100)), 100)


class PadToTokens(unittest.TestCase):
    """pad_to_tokens must land on the target with a monotone counter, using few probes."""

    class LinearCounter(tb.TokenCounter):
        """1 token per 4 chars - exact, monotone, like a real BPE on English-ish text."""
        is_estimate = False

        def count(self, text):
            return max(1, len(text) // 4)

    def test_pads_exactly_to_target(self):
        c = self.LinearCounter()
        base = "hello world "
        text, realized, probes = tb.pad_to_tokens(base, 1000, c, seed=3)
        self.assertGreaterEqual(realized, 1000)
        self.assertLess(realized, 1000 + 4)        # within one token of the target
        self.assertTrue(text.startswith(base))
        self.assertLess(probes, 40)

    def test_no_padding_when_base_already_long_enough(self):
        c = self.LinearCounter()
        base = "x" * 4000                          # 1000 tokens already
        text, realized, probes = tb.pad_to_tokens(base, 500, c, seed=1)
        self.assertEqual(text, base)
        self.assertEqual(realized, 1000)

    def test_target_zero_is_identity(self):
        c = self.LinearCounter()
        text, realized, probes = tb.pad_to_tokens("abc", 0, c)
        self.assertEqual(text, "abc")
        self.assertEqual(probes, 0)

    def test_padding_is_reproducible_for_same_seed(self):
        c = self.LinearCounter()
        t1, r1, _ = tb.pad_to_tokens("base ", 700, c, seed=9)
        t2, r2, _ = tb.pad_to_tokens("base ", 700, c, seed=9)
        self.assertEqual(t1, t2)
        self.assertEqual(r1, r2)


class ServerCounterAgainstMock(unittest.TestCase):
    """The server counter must talk the real endpoint contract (no model run)."""

    @classmethod
    def setUpClass(cls):
        cls.handle, cls.base = make_server(port=0, tok_delay_ms=0.0, prefill_ms_per_1k=0.0)

    @classmethod
    def tearDownClass(cls):
        cls.handle.stop()

    def test_count_messages_matches_the_mock_counter(self):
        sc = tb.ServerCountCounter(self.base)
        msgs = [{"role": "user", "content": "x" * 400}]
        n = sc.count_messages(msgs)
        self.assertEqual(n, mock_count("x" * 400 + "\n"))
        self.assertGreater(sc.probes, 0)

    def test_available(self):
        self.assertTrue(tb.ServerCountCounter(self.base).available())
        self.assertFalse(tb.ServerCountCounter("http://127.0.0.1:1").available())

    def test_messages_token_count_uses_server_path(self):
        sc = tb.ServerCountCounter(self.base)
        msgs = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
        n = tb.messages_token_count(sc, msgs, system="sys")
        self.assertIsInstance(n, int)
        self.assertGreater(n, 0)

    def test_pad_to_tokens_with_server_counter_converges(self):
        sc = tb.ServerCountCounter(self.base)
        base = "pad me "
        text, realized, probes = tb.pad_to_tokens(base, 300, sc, seed=5)
        self.assertGreaterEqual(realized, 300)
        self.assertLess(realized, 310)


if __name__ == "__main__":
    unittest.main()