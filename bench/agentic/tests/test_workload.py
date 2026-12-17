"""Unit tests for the workload model: deterministic session plans, the 3-10 turn range,
bimodal output sizes, fixed-mode exact padding, growth-mode history growth, and the
shared prefix being byte-identical across sessions."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentic_bench import tokenizer_bridge as tb
from agentic_bench.config import BenchConfig
from agentic_bench.workload import ( filler_lines, incident_code, plan_session,
                                     session_seed, shared_system_prompt)


def make_cfg(**overrides):
    cfg = BenchConfig()
    cfg.workload.session_filler_tokens = 600      # small for tests
    for k, v in overrides.items():
        setattr(cfg.workload, k, v)
    return cfg


class Seeds(unittest.TestCase):
    def test_session_seed_is_deterministic_and_distinct(self):
        a = session_seed(1234, "cell", 0, 1)
        b = session_seed(1234, "cell", 0, 1)
        c = session_seed(1234, "cell", 1, 1)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_incident_code_shape(self):
        import random
        code = incident_code(random.Random(0))
        self.assertTrue(code.startswith("INC"))
        self.assertEqual(len(code), 10)


class SharedPrefix(unittest.TestCase):
    def test_shared_head_is_identical_across_calls(self):
        cfg = make_cfg()
        self.assertEqual(shared_system_prompt(cfg), shared_system_prompt(cfg))

    def test_shared_head_size_is_close_to_target(self):
        cfg = make_cfg(shared_prefix_tokens=2048)
        head = shared_system_prompt(cfg)
        # the heuristic target is chars = tokens*4; allow generous slack for line rounding
        self.assertGreater(len(head), 2048 * 4 * 0.9)
        self.assertLess(len(head), 2048 * 4 * 1.3)

    def test_no_shared_prefix_gives_per_session_head(self):
        cfg = make_cfg(shared_prefix=False)
        self.assertEqual(shared_system_prompt(cfg), "")


class PlanSession(unittest.TestCase):
    def test_turn_count_in_range(self):
        cfg = make_cfg()
        for i in range(20):
            plan = plan_session(cfg, "cell", 0, i, "growth", 4096)
            self.assertGreaterEqual(len(plan.turns), cfg.workload.turns_min)
            self.assertLessEqual(len(plan.turns), cfg.workload.turns_max)

    def test_bimodal_max_tokens(self):
        cfg = make_cfg()
        seen = {"tool": [], "reason": []}
        for i in range(30):
            plan = plan_session(cfg, "cell", 0, i, "growth", 4096)
            for t in plan.turns:
                seen[t.kind].append(t.max_tokens)
        self.assertTrue(seen["tool"] and seen["reason"], "both modes must appear over 30 sessions")
        for mt in seen["tool"]:
            self.assertGreaterEqual(mt, cfg.workload.tool_turn_min_tokens)
            self.assertLessEqual(mt, cfg.workload.tool_turn_max_tokens)
        for mt in seen["reason"]:
            self.assertGreaterEqual(mt, cfg.workload.reason_turn_min_tokens)
            self.assertLessEqual(mt, cfg.workload.reason_turn_max_tokens)

    def test_plan_is_reproducible(self):
        cfg = make_cfg()
        p1 = plan_session(cfg, "cell", 2, 5, "growth", 4096)
        p2 = plan_session(cfg, "cell", 2, 5, "growth", 4096)
        self.assertEqual(p1.seed, p2.seed)
        self.assertEqual(len(p1.turns), len(p2.turns))
        self.assertEqual([t.kind for t in p1.turns], [t.kind for t in p2.turns])
        self.assertEqual([t.max_tokens for t in p1.turns], [t.max_tokens for t in p2.turns])
        self.assertEqual(p1.turns[0].user_text, p2.turns[0].user_text)

    def test_needle_planted_once_and_asked(self):
        cfg = make_cfg(needle=True)
        plan = plan_session(cfg, "cell", 0, 0, "growth", 4096)
        self.assertTrue(plan.needle.startswith("INC"))
        first = plan.turns[0].user_text
        self.assertEqual(first.count(plan.needle), 1)
        self.assertIn("incident code", first)

    def test_needle_off(self):
        cfg = make_cfg(needle=False)
        plan = plan_session(cfg, "cell", 0, 0, "growth", 4096)
        self.assertEqual(plan.needle, "")
        self.assertEqual(plan.turns[0].needle, "")

    def test_messages_grow_with_history(self):
        cfg = make_cfg()
        plan = plan_session(cfg, "cell", 0, 0, "growth", 4096)
        m0 = plan.messages([])
        m1 = plan.messages([{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}])
        self.assertEqual(len(m1), len(m0) + 2)
        if plan.system:
            self.assertEqual(m0[0]["role"], "system")


class FixedModePadding(unittest.TestCase):
    class ExactCounter(tb.TokenCounter):
        is_estimate = False

        def count(self, text):
            return max(1, len(text) // 4)

    def test_fixed_mode_pads_to_target_with_exact_counter(self):
        # fixed mode pads the WHOLE prompt (system + user) to the target
        cfg = make_cfg(shared_prefix=False)
        c = self.ExactCounter()
        plan = plan_session(cfg, "cell", 0, 0, "fixed", 2000, counter=c)
        sys_n = c.count(plan.system) if plan.system else 0
        realized = sys_n + c.count(plan.turns[0].user_text)
        self.assertGreaterEqual(realized, 2000 - 16)
        self.assertLess(realized, 2000 + 16)

    def test_fixed_mode_with_shared_prefix_pads_whole_prompt(self):
        cfg = make_cfg()                          # shared prefix ON
        c = self.ExactCounter()
        plan = plan_session(cfg, "cell", 0, 0, "fixed", 3000, counter=c)
        sys_n = c.count(plan.system) if plan.system else 0
        realized = sys_n + c.count(plan.turns[0].user_text)
        self.assertGreaterEqual(realized, 3000 - 16)
        self.assertLess(realized, 3000 + 16)
        # the shared head stays byte-identical no matter the target size
        plan2 = plan_session(cfg, "cell", 1, 0, "fixed", 8000, counter=c)
        self.assertEqual(plan.system, plan2.system)

    def test_fixed_mode_requires_a_counter(self):
        cfg = make_cfg()
        with self.assertRaises(ValueError):
            plan_session(cfg, "cell", 0, 0, "fixed", 4096, counter=None)

    def test_growth_mode_does_not_pad(self):
        cfg = make_cfg()
        plan = plan_session(cfg, "cell", 0, 0, "growth", 65536)
        self.assertLess(len(plan.turns[0].user_text), 65536 * 2)   # nowhere near 64k tokens

    def test_heuristic_counter_pads_for_dry_runs(self):
        cfg = make_cfg(shared_prefix=False)
        hc = tb.HeuristicCounter(4.0)
        plan = plan_session(cfg, "cell", 0, 0, "fixed", 1000, counter=hc)
        realized = hc.count(plan.system) + hc.count(plan.turns[0].user_text)
        self.assertGreaterEqual(realized, 1000 - 8)
        self.assertLess(realized, 1000 + 8)


class FillerLines(unittest.TestCase):
    def test_shape(self):
        import random
        text = filler_lines(random.Random(1), 3, 77)
        lines = text.strip().split("\n")
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith("[77-00000]"))


if __name__ == "__main__":
    unittest.main()