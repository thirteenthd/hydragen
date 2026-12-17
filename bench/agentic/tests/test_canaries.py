"""Unit tests for the capability checks: needle canaries against the mock's echo, the
degeneracy detectors on synthetic text, and the batch-invariance comparison."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentic_bench import canaries as can
from agentic_bench import tokenizer_bridge as tb
from agentic_bench.client import Client
from agentic_bench.mock_server import make_server


class NeedleCanary(unittest.TestCase):
    def test_prompt_contains_the_code_and_question(self):
        counter = tb.HeuristicCounter(4.0)
        prompt, code, realized = can.needle_canary(4096, 123, counter)
        self.assertIn(code, prompt)
        self.assertEqual(prompt.count(code), 1)
        self.assertIn("maintenance window token", prompt)
        # sized towards the target with the counter (within the code line's worth)
        self.assertGreaterEqual(realized, 4096 - 20)
        self.assertLessEqual(realized, 4096 + 40)

    def test_check_answer_case_insensitive(self):
        self.assertTrue(can.check_canary_answer("the token is flamingo-7741.", "FLAMINGO-7741"))
        self.assertFalse(can.check_canary_answer("nope", "FLAMINGO-7741"))


class DegeneracyDetectors(unittest.TestCase):
    def test_clean_output(self):
        flags = can.detect_degeneracy("The batch slot is pinned. The cache holds the token.",
                                      "stop", 12, min_expected_tokens=8)
        self.assertEqual(flags, {"repetition": False, "empty": False, "truncated": False,
                                 "premature_eos": False})

    def test_empty_output(self):
        flags = can.detect_degeneracy("", "stop", 0)
        self.assertTrue(flags["empty"])

    def test_whitespace_only_is_empty(self):
        flags = can.detect_degeneracy("   \n ", "stop", 1)
        self.assertTrue(flags["empty"])

    def test_truncation_is_finish_reason_length(self):
        flags = can.detect_degeneracy("some words here", "length", 5)
        self.assertTrue(flags["truncated"])

    def test_repetition_loop(self):
        loop = "the quick brown fox jumps over "
        flags = can.detect_degeneracy(loop * 6, "stop", 60)
        self.assertTrue(flags["repetition"])

    def test_no_false_repetition_on_varied_text(self):
        text = "First the kernel allocates a page. Then the thread migrates. " \
               "Next the segment faults. Finally the eviction window closes. "
        flags = can.detect_degeneracy(text * 1, "stop", 30)
        self.assertFalse(flags["repetition"])

    def test_premature_eos(self):
        # asked for >= 200 tokens, ended "naturally" with 5: premature
        flags = can.detect_degeneracy("done.", "stop", 5, min_expected_tokens=200)
        self.assertTrue(flags["premature_eos"])

    def test_short_tool_call_is_not_premature(self):
        # tool turns pass min_expected_tokens=None: no premature judgment
        flags = can.detect_degeneracy("ok", "stop", 2, min_expected_tokens=None)
        self.assertFalse(flags["premature_eos"])

    def test_reasoning_only_output_is_not_empty(self):
        # a reasoning_content-only response is model output, not an empty completion
        flags = can.detect_degeneracy("", "stop", 12, min_expected_tokens=None,
                                      reasoning="let me work through the runbook step by step")
        self.assertFalse(flags["empty"])

    def test_tool_call_only_output_is_not_empty_and_not_premature(self):
        # the agent workload's short replies arrive as tool calls: not empty, and a
        # tool-call answer is complete in itself - never "premature" against a
        # reasoning turn's token budget
        flags = can.detect_degeneracy("", "tool_calls", 30, min_expected_tokens=400,
                                      tool_calls=[{"name": "report_status", "arguments": "{}"}])
        self.assertFalse(flags["empty"])
        self.assertFalse(flags["premature_eos"])

    def test_no_output_at_all_is_still_empty(self):
        flags = can.detect_degeneracy("", "stop", 0, reasoning="", tool_calls=[])
        self.assertTrue(flags["empty"])

    def test_any_degeneracy(self):
        self.assertTrue(can.any_degeneracy({"repetition": True, "empty": False,
                                            "truncated": False, "premature_eos": False}))
        self.assertFalse(can.any_degeneracy({"repetition": False, "empty": False,
                                             "truncated": False, "premature_eos": False}))


class Invariance(unittest.TestCase):
    def test_equal(self):
        r = can.compare_invariance("hello world", "hello world")
        self.assertTrue(r["equal"])
        self.assertEqual(r["similarity"], 1.0)

    def test_divergent_reports_first_diff_and_similarity(self):
        r = can.compare_invariance("hello world", "hello werld")
        self.assertFalse(r["equal"])
        self.assertEqual(r["first_diff"], 7)        # 'o' vs 'e' at index 7
        self.assertGreater(r["similarity"], 0.8)

    def test_summary(self):
        comps = [{"equal": True, "first_diff": None, "similarity": 1.0},
                 {"equal": False, "first_diff": 3, "similarity": 0.5}]
        s = can.invariance_summary(comps)
        self.assertEqual(s["prompts"], 2)
        self.assertEqual(s["divergent"], 1)
        self.assertEqual(s["divergence_rate"], 0.5)
        self.assertAlmostEqual(s["mean_similarity"], 0.75)

    def test_empty_summary(self):
        s = can.invariance_summary([])
        self.assertEqual(s["prompts"], 0)
        self.assertIsNone(s["divergence_rate"])


class CanaryAgainstMock(unittest.TestCase):
    """End-to-end canary plumbing: the mock echoes needles and knows the QA answers, so
    the battery must pass - proving prompt building, checking, and reporting wire up."""

    @classmethod
    def setUpClass(cls):
        cls.handle, cls.base = make_server(port=0, tok_delay_ms=0.0, prefill_ms_per_1k=0.0)
        cls.client = Client(cls.base)

    @classmethod
    def tearDownClass(cls):
        cls.handle.stop()

    def test_needle_round_trip(self):
        counter = tb.HeuristicCounter(4.0)
        prompt, code, _realized = can.needle_canary(2048, 99, counter)
        o = self.client.chat([{"role": "user", "content": prompt}], max_tokens=64)
        self.assertEqual(o.status, "ok")
        self.assertTrue(can.check_canary_answer(o.content, code))

    def test_qa_round_trip(self):
        for q, expected in can.QA_CANARIES:
            o = self.client.chat([{"role": "user", "content": q}], max_tokens=96)
            self.assertEqual(o.status, "ok", q)
            self.assertTrue(can.check_canary_answer(o.content, expected),
                            f"{q!r}: got {o.content!r}, want {expected!r}")


if __name__ == "__main__":
    unittest.main()