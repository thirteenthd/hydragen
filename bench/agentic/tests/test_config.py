"""Unit tests for the configuration: defaults match the owner-approved design, JSON
round-trips, SLO interpolation behaves at the anchors."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentic_bench.config import (DEFAULT_CONCURRENCY, DEFAULT_PROMPT_SIZES, BenchConfig,
                                  SLOConfig, smoke_preset)


class Defaults(unittest.TestCase):
    def test_matrix_defaults(self):
        cfg = BenchConfig()
        self.assertEqual(cfg.run.prompt_sizes, [4096, 8192, 16384, 32768, 65536, 131072])
        self.assertEqual(cfg.run.concurrency, [1, 2, 4, 8, 16])
        self.assertEqual(cfg.run.repeats, 3)
        self.assertEqual(DEFAULT_PROMPT_SIZES, cfg.run.prompt_sizes)
        self.assertEqual(DEFAULT_CONCURRENCY, cfg.run.concurrency)

    def test_workload_defaults(self):
        w = BenchConfig().workload
        self.assertEqual((w.turns_min, w.turns_max), (3, 10))
        self.assertEqual((w.tool_turn_min_tokens, w.tool_turn_max_tokens), (20, 100))
        self.assertEqual((w.reason_turn_min_tokens, w.reason_turn_max_tokens), (200, 1000))
        self.assertTrue(w.shared_prefix)

    def test_steady_state_gates(self):
        r = BenchConfig().run
        self.assertEqual(r.min_steady_requests, 200)
        self.assertEqual(r.min_steady_s, 300.0)
        self.assertEqual(r.warmup_requests, 20)


class Slo(unittest.TestCase):
    def test_ttft_anchors(self):
        s = SLOConfig()
        self.assertEqual(s.ttft_p95_s(4096), 2.0)
        self.assertEqual(s.ttft_p95_s(32768), 2.0)
        self.assertEqual(s.ttft_p95_s(131072), 8.0)

    def test_ttft_between_anchors_is_monotone(self):
        s = SLOConfig()
        xs = [s.ttft_p95_s(n) for n in (32768, 49152, 65536, 98304, 131072)]
        self.assertEqual(xs, sorted(xs))
        self.assertTrue(all(2.0 <= x <= 8.0 for x in xs))

    def test_tpot_and_error_defaults(self):
        s = SLOConfig()
        self.assertEqual(s.tpot_p95_ms, 50.0)
        self.assertEqual(s.error_rate_max, 0.001)


class RoundTrip(unittest.TestCase):
    def test_json_round_trip(self):
        cfg = BenchConfig()
        cfg.run.prompt_sizes = [4096, 8192]
        cfg.run.concurrency = [1, 4]
        cfg.slo.tpot_p95_ms = 42.0
        cfg.workload.turns_max = 7
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "cfg.json")
            cfg.save(p)
            back = BenchConfig.load(p)
        self.assertEqual(back.run.prompt_sizes, [4096, 8192])
        self.assertEqual(back.run.concurrency, [1, 4])
        self.assertEqual(back.slo.tpot_p95_ms, 42.0)
        self.assertEqual(back.workload.turns_max, 7)
        # untouched defaults survive
        self.assertEqual(back.run.min_steady_requests, 200)
        self.assertEqual(back.slo.ttft_p95_s_at_128k, 8.0)

    def test_from_dict_ignores_unknown_keys(self):
        cfg = BenchConfig.from_dict({"nonsense": 1, "run": {"repeats": 2, "alsononsense": 3}})
        self.assertEqual(cfg.run.repeats, 2)

    def test_validation_rejects_bad_matrix(self):
        with self.assertRaises(ValueError):
            BenchConfig.from_dict({"run": {"prompt_sizes": []}})
        with self.assertRaises(ValueError):
            BenchConfig.from_dict({"run": {"styles": ["chaos"]}})
        with self.assertRaises(ValueError):
            BenchConfig.from_dict({"workload": {"turns_min": 5, "turns_max": 2}})


class SmokePreset(unittest.TestCase):
    def test_smoke_is_tiny(self):
        cfg = smoke_preset(BenchConfig())
        self.assertEqual(cfg.run.prompt_sizes, [4096])
        self.assertEqual(cfg.run.concurrency, [1])
        self.assertEqual(cfg.run.repeats, 1)
        self.assertLessEqual(cfg.run.min_steady_requests, 10)
        self.assertLessEqual(cfg.run.min_steady_s, 15.0)
        self.assertTrue(cfg.capability.canaries)
        self.assertTrue(cfg.capability.invariance)


class CellTag(unittest.TestCase):
    def test_cell_tag_shape(self):
        cfg = BenchConfig()
        self.assertEqual(cfg.cell_tag(4096, 2, "closed", "fixed"), "fixed-4k-C2-closed")
        self.assertEqual(cfg.cell_tag(131072, 16, "closed", "growth"), "growth-128k-C16-closed")


class BaseUrlOverride(unittest.TestCase):
    """Blocker 7: --base-url defaults to None so it can never clobber a config file's
    base_url; the flag still wins when given, and the built-in default survives when
    neither is present."""

    def _cfg_file(self, d: str) -> str:
        p = os.path.join(d, "cfg.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"base_url": "http://cfg-host:9999"}, f)
        return p

    def test_config_base_url_survives_without_cli_flag(self):
        import run_suite
        with tempfile.TemporaryDirectory() as d:
            cfg = run_suite.build_config(run_suite.build_args(["--config", self._cfg_file(d)]))
        self.assertEqual(cfg.base_url, "http://cfg-host:9999")

    def test_cli_flag_still_wins(self):
        import run_suite
        with tempfile.TemporaryDirectory() as d:
            cfg = run_suite.build_config(
                run_suite.build_args(["--config", self._cfg_file(d),
                                      "--base-url", "http://cli:1"]))
        self.assertEqual(cfg.base_url, "http://cli:1")

    def test_no_config_no_flag_keeps_default(self):
        import run_suite
        cfg = run_suite.build_config(run_suite.build_args([]))
        self.assertEqual(cfg.base_url, "http://127.0.0.1:8181")


if __name__ == "__main__":
    unittest.main()