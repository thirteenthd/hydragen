"""Unit + integration tests for the engine-profile layer (item 9: Strata adaptation;
item 10: the generic openai-compatible profile).

Covers: detection of the strata family via /v1/status, profile resolution (the
operator's --engine choice wins over auto), the Strata launch-command equivalence
(context covers the largest prompt, --parallel caps at the documented 8 with the
queueing caveat noted), the config/CLI wiring, the mock server's Strata surface, the
metrics sampler against the Strata /metrics shape (missing live.running/waiting must
degrade, bytes-valued GPU memory must convert), and the report's engine section.
"""
import json
import os
import sys
import tempfile
import time
import unittest
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_suite                                                # noqa: E402
from agentic_bench import engine_profiles as EP                 # noqa: E402
from agentic_bench import report as R                           # noqa: E402
from agentic_bench.client import Client                         # noqa: E402
from agentic_bench.config import BenchConfig                    # noqa: E402
from agentic_bench.metrics import MetricsSampler                # noqa: E402
from agentic_bench.mock_server import make_server               # noqa: E402

# A strata /metrics body in the shape verified against the live server (engine 0.1.67):
# live WITHOUT running/waiting, bytes-valued hardware.gpu_mem_*, totals with drafts_*.
STRATA_METRICS = {
    "engine": {"model": "m", "max_context": 200000, "version": "0.1.67", "kv": "int8",
               "prefill_cap": 8192, "spec": 12, "mtp_max": 4},
    "live": {"state": "reading", "queued": 3, "phase": "reading the prompt",
             "prompt_tokens": 59120, "prompt_read": 42896, "prompt_total": 59120,
             "generated": 0, "max_tokens": 140872, "elapsed_s": 21.9, "tok_s": None,
             "tok_s_mean": None, "prefill_tok_s_mean": 2244.0, "reused": 0,
             "tok_s_window_s": None},
    "requests": [],
    "totals": {"since": 0, "requests": 10, "prompt_tokens": 1000, "reused": 100,
               "output_tokens": 500, "prompt_ms": 400.0, "decode_ms": 900.0,
               "drafts_offered": 30, "drafts_accepted": 20},
    "hardware": {"gpu_util": 100, "gpu_mem_used": 18015936512, "gpu_mem_total": 25769803776,
                 "gpu_temp": 67, "ram_used": 77978931200, "ram_total": 137033506816},
    "time": 0.0,
}


class StubClient:
    """A client whose get_json answers from a fixed route table (never raises)."""

    def __init__(self, routes: dict):
        self.routes = routes

    def get_json(self, path, timeout_s=15.0):
        return self.routes.get(path)


STRATA_STATUS = {
    "service": "strata", "model": "qwen3.8-flash-next-iq3_s", "loaded": True,
    "engine": "0.1.67", "context": {"native": 200000, "max_positions": 200000},
    "concurrency": {"serving": 1, "requested": 1},
    "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
}


class Detect(unittest.TestCase):
    def test_strata_family_detected(self):
        d = EP.detect(StubClient({"/v1/status": STRATA_STATUS, "/props": {"total_slots": 1},
                                  "/slots": [{"id": 0}]}))
        self.assertEqual(d["profile"], "strata")
        self.assertEqual(d["service"], "strata")
        self.assertEqual(d["engine_version"], "0.1.67")
        self.assertEqual(d["context_native"], 200000)
        self.assertEqual(d["concurrency"], {"serving": 1, "requested": 1})
        self.assertTrue(d["props_endpoint"])
        self.assertTrue(d["slots_endpoint"])

    def test_generic_when_no_status(self):
        d = EP.detect(StubClient({}))            # every probe fails / 404s -> None
        self.assertEqual(d["profile"], "openai-compatible")
        self.assertIsNone(d["service"])
        self.assertFalse(d["props_endpoint"])
        self.assertFalse(d["slots_endpoint"])

    def test_non_strata_service_is_generic(self):
        d = EP.detect(StubClient({"/v1/status": {"service": "somebody-else"}}))
        self.assertEqual(d["profile"], "openai-compatible")

    def test_hydra_gen_marker_is_the_same_family(self):
        """v0.3.4 C4.1: engine/serve/server.py answers with "hydragen"; the suite must still see
        the same protocol family, and must record the name the server actually used."""
        self.assertEqual(EP.STRATA_FAMILY_SERVICES, ("hydragen", "strata"))
        status = dict(STRATA_STATUS, service="hydragen")
        d = EP.detect(StubClient({"/v1/status": status, "/props": {"total_slots": 1},
                                  "/slots": [{"id": 0}]}))
        self.assertEqual(d["profile"], "strata")
        self.assertEqual(d["service"], "hydragen")
        self.assertEqual(EP.resolve("auto", d).name, "strata")      # auto resolves the family, not the name
        self.assertEqual(EP.resolve("hydragen", d).name, "hydragen")

    def test_malformed_status_is_generic(self):
        d = EP.detect(StubClient({"/v1/status": "not-a-dict"}))
        self.assertEqual(d["profile"], "openai-compatible")
        self.assertIsNone(d["status"])


class Resolve(unittest.TestCase):
    def test_auto_maps_detection(self):
        p = EP.resolve("auto", {"profile": "strata"}, max_prompt_tokens=131072, max_c=16)
        self.assertEqual(p.name, "strata")
        self.assertEqual(p.family, "strata")
        p = EP.resolve("auto", {"profile": "openai-compatible"}, max_prompt_tokens=4096, max_c=1)
        self.assertEqual(p.name, "openai-compatible")
        self.assertEqual(p.launch_hint, "")

    def test_explicit_choice_wins_over_detection(self):
        p = EP.resolve("hydragen", {"profile": "strata"})
        self.assertEqual(p.name, "hydragen")
        self.assertIn("server.py", p.launch_hint)
        p = EP.resolve("strata", {"profile": "openai-compatible"})
        self.assertEqual(p.name, "strata")          # operator knows their stack
        self.assertIn("strata launch", p.launch_hint)

    def test_unknown_choice_raises(self):
        with self.assertRaises(ValueError):
            EP.resolve("vllm", {})

    def test_generic_notes_cover_the_contract(self):
        p = EP.resolve("openai-compatible", {})
        joined = " ".join(p.notes)
        self.assertIn("count_tokens", joined)
        self.assertIn("unavailable", joined)
        self.assertEqual(p.launch_hint, "")


class LaunchEquivalence(unittest.TestCase):
    def test_context_covers_largest_prompt_parallel_caps_at_8(self):
        cmd = EP.strata_launch_command(131072, 16)
        self.assertIn("--context 131072", cmd)
        self.assertIn("--parallel 8", cmd)          # documented maximum is 8
        self.assertIn("--kv int8", cmd)
        self.assertIn("--yes", cmd)
        self.assertIn("--no-tui", cmd)

    def test_parallel_follows_small_matrices(self):
        self.assertIn("--parallel 4", EP.strata_launch_command(16384, 4))
        self.assertIn("--parallel 1", EP.strata_launch_command(4096, 1))

    def test_defaults_and_floor(self):
        self.assertIn("--context 131072", EP.strata_launch_command(0, 0))   # matrix default
        self.assertIn("--context 4096", EP.strata_launch_command(64, 1))    # floor

    def test_port_and_api_key(self):
        cmd = EP.strata_launch_command(4096, 2, port=8080, api_key=True)
        self.assertIn("--port 8080", cmd)
        self.assertIn("--api-key-env", cmd)

    def test_queueing_caveat_only_above_the_cap(self):
        notes = EP.strata_notes(16)
        self.assertTrue(any("queueing" in n and "8" in n for n in notes))
        self.assertFalse(any("queueing" in n for n in EP.strata_notes(8)))
        self.assertFalse(any("queueing" in n for n in EP.strata_notes(0)))


class ConfigAndCli(unittest.TestCase):
    def test_engine_default_and_round_trip(self):
        self.assertEqual(BenchConfig().engine, "auto")
        cfg = BenchConfig()
        cfg.engine = "strata"
        again = BenchConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
        self.assertEqual(again.engine, "strata")

    def test_old_config_without_engine_key_defaults(self):
        d = BenchConfig().to_dict()
        del d["engine"]
        self.assertEqual(BenchConfig.from_dict(d).engine, "auto")

    def test_cli_flag(self):
        a = run_suite.build_args(["--engine", "strata"])
        self.assertEqual(a.engine, "strata")
        with self.assertRaises(SystemExit):
            run_suite.build_args(["--engine", "vllm"])

    def test_cli_flag_reaches_config(self):
        cfg = run_suite.build_config(run_suite.build_args(["--engine", "openai-compatible"]))
        self.assertEqual(cfg.engine, "openai-compatible")

    def test_invalid_config_engine_is_fatal(self):
        cfg = BenchConfig()
        cfg.engine = "bogus"
        a = run_suite.build_args([])
        a.config = ""
        # patch run_suite's own binding (it imported BenchConfig into its namespace)
        orig = run_suite.BenchConfig
        run_suite.BenchConfig = lambda: cfg
        try:
            with self.assertRaises(SystemExit):
                run_suite.build_config(a)
        finally:
            run_suite.BenchConfig = orig


class StrataMetricsShape(unittest.TestCase):
    """The sampler must read the Strata /metrics shape and degrade what it lacks."""

    def test_fields_on_strata_shape(self):
        F = MetricsSampler.FIELDS
        m = STRATA_METRICS
        self.assertEqual(F["queue_depth"](m), 3)            # live.queued
        self.assertIsNone(F["running"](m))                  # Strata carries no live.running
        self.assertEqual(F["gpu_util"](m), 100)             # hardware.gpu_util direct
        self.assertAlmostEqual(F["gpu_mem_used_mb"](m), 18015936512 / 1024 ** 2)
        self.assertAlmostEqual(F["gpu_mem_total_mb"](m), 25769803776 / 1024 ** 2)
        # KV usage derived: engine.max_context + live.prompt_tokens + live.generated
        kv = F["kv_usage"](m)
        self.assertAlmostEqual(kv, 100.0 * 59120 / 200000)
        self.assertIsInstance(F["totals"](m), dict)

    def test_totals_delta_prefill_decode_split(self):
        s = MetricsSampler(StubClient({}), interval_s=0.05)
        s.samples = [{"t": 0.0, "totals": STRATA_METRICS["totals"]},
                     {"t": 1.0, "totals": dict(STRATA_METRICS["totals"],
                                               requests=20, prompt_tokens=2000,
                                               output_tokens=1500, prompt_ms=800.0,
                                               decode_ms=1900.0, reused=300)}]
        delta = s.totals_delta(0.0, 1.0)
        self.assertEqual(delta["requests"], 10)
        self.assertEqual(delta["prompt_tokens"], 1000)
        self.assertEqual(delta["reused"], 200)              # 300 - 100
        from agentic_bench.metrics import prefill_decode_split
        split = prefill_decode_split(delta)
        # prompt_ms delta 400 -> 0.4s; (pt - reused) = 1000 - 200 = 800 -> 2000 tok/s
        self.assertAlmostEqual(split["prefill_tok_s"], 800 / 0.4)
        # decode_ms delta 1000 -> 1.0s; output delta 1000 -> 1000 tok/s
        self.assertAlmostEqual(split["decode_tok_s"], 1000 / 1.0)


class MockStrataSurface(unittest.TestCase):
    """The mock's strata mode must present the detected surface end to end."""

    def setUp(self):
        self.h, self.base = make_server(port=0, tok_delay_ms=0.5, prefill_ms_per_1k=1.0,
                                        strata=True)
        self.client = Client(self.base)

    def tearDown(self):
        self.h.stop()

    def test_detect_against_mock_strata(self):
        d = EP.detect(self.client)
        self.assertEqual(d["profile"], "strata")
        self.assertEqual(d["engine_version"], "mock-strata")
        self.assertEqual(d["context_native"], 131072)
        self.assertTrue(d["props_endpoint"])
        self.assertTrue(d["slots_endpoint"])

    def test_status_shape_matches_live_server(self):
        st = self.client.get_json("/v1/status")
        for key in ("service", "model", "loaded", "engine", "context", "concurrency",
                    "dialects", "activity"):
            self.assertIn(key, st)
        self.assertEqual(st["service"], "strata")
        self.assertEqual(st["context"]["native"], 131072)

    def test_hydragen_mock_has_no_strata_endpoints(self):
        h2, base2 = make_server(port=0, tok_delay_ms=0.5, prefill_ms_per_1k=1.0)
        try:
            c2 = Client(base2)
            self.assertIsNone(c2.get_json("/v1/status", timeout_s=5.0))
            self.assertEqual(EP.detect(c2)["profile"], "openai-compatible")
        finally:
            h2.stop()

    def test_sampler_polls_strata_mock_without_raising(self):
        s = MetricsSampler(self.client, interval_s=0.1)
        s.start()
        time.sleep(0.35)
        s.stop()
        self.assertGreaterEqual(len(s.samples), 1)
        row = s.samples[-1]
        self.assertEqual(row["queue_depth"], 0)          # live.queued present in strata shape
        self.assertIsNone(row["running"])                # ... and running degrades to None
        self.assertEqual(row["gpu_util"], 42.0)          # mock telemetry
        self.assertAlmostEqual(row["gpu_mem_used_mb"], 8 * 1024)   # bytes -> MiB
        summ = s.summarize()
        self.assertGreater(summ["queue_depth"]["samples"], 0)
        self.assertEqual(summ["running"]["samples"], 0)  # marked unavailable, not fatal


class ReportEngineSection(unittest.TestCase):
    def _manifest(self, engine):
        m = {"run_id": "test-run", "time": 0.0, "config": BenchConfig().to_dict(),
             "server_probe": {"base_url": "http://x", "reachable": True,
                              "model_id": "m", "context_length": 200000}}
        if engine is not None:
            m["engine"] = engine
        return m

    def test_engine_block_renders(self):
        eng = {"choice": "auto", "profile": "strata", "family": "strata",
               "detected": {"service": "strata", "engine_version": "0.1.67",
                            "concurrency": {"serving": 1}, "context_native": 200000,
                            "props_endpoint": True, "slots_endpoint": True},
               "launch_hint": EP.strata_launch_command(131072, 16),
               "notes": EP.strata_notes(16)}
        with tempfile.TemporaryDirectory() as d:
            R.generate_report(d, self._manifest(eng), [])
            with open(os.path.join(d, "report.md"), encoding="utf-8") as f:
                md = f.read()
        self.assertIn("engine profile: strata", md)
        self.assertIn("service `strata`", md)
        self.assertIn("engine 0.1.67", md)
        self.assertIn("strata launch --context 131072 --parallel 8", md)
        self.assertIn("queueing", md)

    def test_missing_engine_block_renders_gracefully(self):
        with tempfile.TemporaryDirectory() as d:
            R.generate_report(d, self._manifest(None), [])
            with open(os.path.join(d, "report.md"), encoding="utf-8") as f:
                md = f.read()
        self.assertIn("no engine block", md)


if __name__ == "__main__":
    unittest.main()
