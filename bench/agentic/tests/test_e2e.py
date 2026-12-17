"""End-to-end smoke test: the whole pipeline against the mock server - orchestrator cell
run (warmup + steady gates + JSONL), canary battery, invariance check, report generation.

This is the harness's dry-run evidence: it proves token counting, session looping, SSE
metric collection, aggregation, SLO evaluation, and reporting all wire together without
a GPU or a model. The numbers it produces are mock numbers, never engine truth.
"""
import json
import os
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentic_bench import report as report_mod
from agentic_bench.client import Client
from agentic_bench.config import BenchConfig, smoke_preset
from agentic_bench.metrics import RecordStore
from agentic_bench.mock_server import make_server
from agentic_bench.orchestrator import Orchestrator, RunPaths
from agentic_bench.tokenizer_bridge import HeuristicCounter


class GateMonitor(unittest.TestCase):
    """The steady gate is an OR: >= min_steady_requests OR >= min_steady_s ends the cell
    (the owner-approved design: "steady >= 5 min OR >= 200 requests"). Both paths must
    fire, and a duration_gate (burst/soak windows) must override both."""

    def _orch(self, d: str) -> Orchestrator:
        cfg = smoke_preset(BenchConfig())
        client = Client("http://127.0.0.1:1")        # never contacted by the gate
        return Orchestrator(cfg, client, HeuristicCounter(4.0), RunPaths(d, "gate"))

    def test_time_gate_ends_the_cell(self):
        with tempfile.TemporaryDirectory() as d:
            orch = self._orch(d)
            orch.cfg.run.min_steady_requests = 10_000_000     # unreachable
            orch.cfg.run.min_steady_s = 0.4
            stop, store = threading.Event(), RecordStore()
            t0 = time.time()
            orch._gate_monitor(stop, store, t0, 0.0)
            self.assertTrue(stop.is_set())
            self.assertLess(time.time() - t0, 5.0)            # ended by the time gate

    def test_request_gate_ends_the_cell(self):
        with tempfile.TemporaryDirectory() as d:
            orch = self._orch(d)
            orch.cfg.run.min_steady_s = 10_000.0              # unreachable
            orch.cfg.run.min_steady_requests = 5
            orch.cfg.run.warmup_requests = 2
            stop = threading.Event()
            store = RecordStore(warmup=2)
            for _ in range(7):                                # 2 warmup + 5 steady
                store.add({"t_start": time.time()})
            t0 = time.time()
            orch._gate_monitor(stop, store, t0, 0.0)
            self.assertTrue(stop.is_set())
            self.assertLess(time.time() - t0, 5.0)            # ended by the request gate

    def test_duration_gate_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            orch = self._orch(d)
            orch.cfg.run.min_steady_requests = 10_000_000
            orch.cfg.run.min_steady_s = 10_000.0
            stop, store = threading.Event(), RecordStore()
            t0 = time.time()
            orch._gate_monitor(stop, store, t0, duration_gate_s=0.3)
            self.assertTrue(stop.is_set())
            self.assertLess(time.time() - t0, 5.0)


class SmokeAgainstMock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.handle, cls.base = make_server(port=0, tok_delay_ms=1.0, prefill_ms_per_1k=2.0)
        cls.cfg = smoke_preset(BenchConfig())
        cls.cfg.base_url = cls.base
        cls.cfg.model = "mock-hydragen"
        cls.client = Client(cls.base, model="mock-hydragen", timeout_s=60.0)
        cls.paths = RunPaths(cls.tmp.name, "smoke-test")
        cls.orch = Orchestrator(cls.cfg, cls.client, HeuristicCounter(4.0), cls.paths)

    @classmethod
    def tearDownClass(cls):
        cls.handle.stop()
        cls.tmp.cleanup()

    def test_full_pipeline(self):
        # ---- manifest
        man = self.orch.write_manifest()
        self.assertTrue(man["server_probe"]["reachable"])

        # ---- one closed cell (4k, C=1, fixed): warmup + steady gates + JSONL
        summary = self.orch.run_closed_cell("fixed-4k-C1-closed", 4096, 1, "fixed", 0)
        # the steady gate is an OR (>= min_steady_requests OR >= min_steady_s): the cell may
        # legitimately end on the time gate with fewer steady records - assert it produced
        # steady data at all, and that warmup was flagged (gate semantics: GateMonitor tests)
        self.assertGreaterEqual(summary["requests"], 1)
        self.assertGreaterEqual(summary["records_total"], self.cfg.run.warmup_requests + 1)
        self.assertGreaterEqual(summary["records_warmup"], 0)
        self.assertEqual(summary["errors"], 0)
        self.assertEqual(summary["error_rate"], 0.0)
        self.assertGreater(summary["throughput_tok_s"], 0)
        self.assertIsNotNone(summary["ttft_p95_s"])
        self.assertGreater(summary["ttft_p95_s"], 0)          # mock prefill delay is real
        self.assertIsNotNone(summary["tpot_p95_ms"])
        self.assertTrue(summary["slo_pass"], summary["slo_violations"])
        # fixed mode: the engine-reported prompt sizes must cluster at the target
        realized = summary.get("realized_prompt_tokens_p50")
        self.assertIsNotNone(realized)
        self.assertGreaterEqual(realized, 4096 - 64)
        self.assertLessEqual(realized, 4096 + 256)

        # ---- the JSONL on disk matches the summary's world
        jsonl = self.paths.cell_jsonl("fixed-4k-C1-closed", 0)
        self.assertTrue(os.path.isfile(jsonl))
        rows = [json.loads(ln) for ln in open(jsonl, encoding="utf-8") if ln.strip()]
        self.assertGreaterEqual(len(rows), summary["requests_total"] if "requests_total" in summary
                                else summary["requests"])
        steady = [r for r in rows if r.get("phase") == "steady"]
        warmup = [r for r in rows if r.get("phase") == "warmup"]
        self.assertTrue(warmup, "warmup records must exist and be flagged")
        self.assertTrue(steady)
        r0 = steady[0]
        for key in ("cell", "size", "C", "mode", "repeat", "worker", "session", "turn",
                    "turn_kind", "ts", "t_start", "ttft_s", "wall_s", "tpot_s",
                    "prompt_tokens", "completion_tokens", "cached_tokens",
                    "finish_reason", "status", "planned_max_tokens", "content_head"):
            self.assertIn(key, r0, f"record missing {key}")
        self.assertEqual(r0["status"], "ok")
        self.assertEqual(r0["size"], 4096)

        # ---- needle QC on workload records (the mock echoes the planted code)
        needle_rows = [r for r in rows if r.get("needle")]
        self.assertTrue(needle_rows, "needle mode must plant codes in turn-0 prompts")
        self.assertTrue(all(r.get("needle_ok") for r in needle_rows),
                        "the mock echoes needles; a miss means the plumbing broke")
        # the summary's needle count reads every record (turn-0 prompts land in warmup)
        self.assertGreaterEqual(summary["needle"]["checked"], len(needle_rows))
        self.assertAlmostEqual(summary["needle"]["rate"], 1.0)

        # ---- per-repeat summary file on disk
        summ_path = self.paths.cell_summary("fixed-4k-C1-closed", 0)
        self.assertTrue(os.path.isfile(summ_path))
        on_disk = json.load(open(summ_path))
        self.assertEqual(on_disk["cell"], "fixed-4k-C1-closed")
        self.assertTrue(on_disk["slo_pass"])

        # ---- growth mode cell: context grows turn over turn
        g = self.orch.run_closed_cell("growth-4k-C1-closed", 4096, 1, "growth", 0)
        self.assertGreaterEqual(g["requests"], 1)
        ctx = g.get("context_tokens") or {}
        self.assertIsNotNone(ctx.get("max"))
        self.assertGreater(ctx["max"], 0)

        # ---- canary battery at C=1 passes against the mock (needle echo + QA key)
        can = self.orch.run_canary_battery([4096], c=1)
        self.assertEqual(can[4096]["pass_rate"], 1.0, can[4096]["rows"])

        # ---- invariance: C=1 vs C=1 (smoke preset) must be identical (plumbing check)
        inv = self.orch.run_invariance(4096)
        self.assertEqual(inv["divergent"], 0)
        self.assertEqual(inv["mean_similarity"], 1.0)

        # ---- open loop: a short Poisson run completes and counts
        o = self.orch.run_open_cell("open-4k", 4096, "growth", rate=5.0, window_s=1.0,
                                    min_requests=5)
        self.assertGreaterEqual(o["requests"], 5)
        self.assertEqual(o["errors"], 0)
        self.assertGreater(o["completions_per_s"], 0)

        # ---- report generation over everything collected
        extra = {"open_loop": [{"size": 4096, "mode": "growth", "max_rps": o["offered_rps"],
                                "rates": [{"rate": o["offered_rps"], "slo_pass": o["slo_pass"]}]}],
                 "canary_compare": {}}
        rep = report_mod.generate_report(os.path.join(self.paths.dir, "report"), man,
                                         self.orch.results, self.orch.canary_results,
                                         self.orch.invariance_results, extra=extra,
                                         slo=self.cfg.slo)
        self.assertTrue(os.path.isfile(rep["report_md"]))
        md = open(rep["report_md"], encoding="utf-8").read()
        self.assertIn("Capability curves", md)
        self.assertIn("PASS", md)
        self.assertIn("Canaries", md)
        self.assertIn("Batch-invariance", md)
        self.assertIn("Open loop", md)
        self.assertTrue(os.path.isfile(os.path.join(self.paths.dir, "report", "cells.csv")))
        self.assertTrue(os.path.isfile(os.path.join(self.paths.dir, "report", "capability.csv")))


class DegenerateAndErrorPaths(unittest.TestCase):
    """The detectors and error recording must fire when the server misbehaves."""

    def test_degenerate_outputs_are_flagged(self):
        with tempfile.TemporaryDirectory() as d:
            handle, base = make_server(port=0, tok_delay_ms=0.0, prefill_ms_per_1k=0.0,
                                       degenerate_rate=1.0, premature_eos_rate=0.0)
            try:
                cfg = smoke_preset(BenchConfig())
                cfg.base_url = base
                cfg.run.min_steady_requests = 4
                cfg.run.min_steady_s = 5.0
                cfg.run.warmup_requests = 1
                client = Client(base, timeout_s=60.0)
                paths = RunPaths(d, "deg")
                orch = Orchestrator(cfg, client, HeuristicCounter(4.0), paths)
                s = orch.run_closed_cell("deg-4k-C1-closed", 4096, 1, "growth", 0)
                self.assertGreater(s["degeneracy"]["repetition"], 0,
                                   "repetition loops must be detected and counted")
            finally:
                handle.stop()

    def test_error_rate_is_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            handle, base = make_server(port=0, tok_delay_ms=0.0, prefill_ms_per_1k=0.0,
                                       error_rate=0.5)
            try:
                cfg = smoke_preset(BenchConfig())
                cfg.base_url = base
                cfg.run.min_steady_requests = 6
                cfg.run.min_steady_s = 5.0
                cfg.run.warmup_requests = 2
                client = Client(base, timeout_s=60.0)
                paths = RunPaths(d, "err")
                orch = Orchestrator(cfg, client, HeuristicCounter(4.0), paths)
                s = orch.run_closed_cell("err-4k-C1-closed", 4096, 1, "growth", 0)
                self.assertGreater(s["errors"], 0)
                self.assertGreater(s["error_rate"], 0)
                self.assertFalse(s["slo_pass"])            # error rate over 0.1% fails the SLO
                rows = [json.loads(ln) for ln in
                        open(paths.cell_jsonl("err-4k-C1-closed", 0), encoding="utf-8") if ln.strip()]
                self.assertTrue(any(r["status"].startswith("error") for r in rows))
            finally:
                handle.stop()


if __name__ == "__main__":
    unittest.main()