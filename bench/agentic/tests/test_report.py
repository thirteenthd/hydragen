"""Unit tests for report generation from synthetic run data: CSVs parse, SVGs are
well-formed XML, the markdown carries the tables and pass/fail verdicts."""
import csv
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentic_bench import report as R
from agentic_bench.config import BenchConfig


def synthetic_cells():
    cells = []
    for size in (4096, 8192):
        for c_idx, c in enumerate((1, 2, 4)):
            cells.append({
                "cell": f"fixed-{size // 1024}k-C{c}-closed", "size": size, "C": c,
                "style": "closed", "mode": "fixed", "repeats": 3,
                "requests": 200, "errors": 0, "error_rate": 0.0,
                "throughput_tok_s": 40.0 * (c_idx + 1), "requests_per_s": 0.5 * (c_idx + 1),
                "prefill_tok_s": 500.0, "decode_tok_s": 40.0 * (c_idx + 1),
                "split_source": "server-totals",
                "ttft_p50_s": 0.5 + 0.3 * c_idx, "ttft_p95_s": 1.0 + 0.5 * c_idx,
                "ttft_p99_s": 1.2 + 0.6 * c_idx,
                "tpot_p50_ms": 10.0 + c_idx, "tpot_p95_ms": 20.0 + 2 * c_idx,
                "tpot_p99_ms": 25.0 + 3 * c_idx,
                "wall_p50_s": 5.0, "wall_p95_s": 9.0,
                "cache_hit_rate": 0.25 if c_idx else 0.0,
                "output_tokens": 8000, "input_tokens": 32000,
                "slo_pass": c < 4, "slo_violations": [] if c < 4 else ["P95 TTFT 2.0s >= 2.0s (size 4096)"],
                "server_metrics": {"polls": 10, "queue_depth": {"samples": 10, "p50": 0, "p95": 1, "mean": 0.4},
                                   "kv_usage": {"samples": 0}, "gpu_util": {"samples": 0}},
                "degeneracy": {"repetition": 0, "empty": 0, "truncated": 0, "premature_eos": 0},
                "finish_reasons": {"stop": 200},
                "needle": {"checked": 200, "ok": 199, "rate": 0.995},
            })
    return cells


class ReportGeneration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "report")
        self.manifest = {"run_id": "test-run", "time": 0.0, "config": BenchConfig().to_dict(),
                         "server_probe": {"base_url": "http://mock", "reachable": True,
                                          "model_id": "mock-hydragen", "context_length": 131072}}

    def tearDown(self):
        self.tmp.cleanup()

    def test_generates_all_artifacts(self):
        cells = synthetic_cells()
        res = R.generate_report(self.dir, self.manifest, cells,
                                canaries={"1": {4096: {"pass_rate": 1.0,
                                                       "rows": [{"pass": True}] * 5}}},
                                invariance={"4096": {"c": 16, "prompts": 4, "divergent": 1,
                                                     "divergence_rate": 0.25, "mean_similarity": 0.9}},
                                extra={"open_loop": [{"size": 4096, "mode": "growth", "max_rps": 1.5,
                                                      "rates": [{"rate": 0.5, "slo_pass": True},
                                                                {"rate": 0.75, "slo_pass": True},
                                                                {"rate": 1.125, "slo_pass": False}]}],
                                       "canary_compare": {4096: {"baseline_pass_rate": 1.0,
                                                                 "pass_rate": 1.0, "drop": 0.0,
                                                                 "pass": True}}},
                                slo=BenchConfig().slo)
        self.assertTrue(os.path.isfile(res["report_md"]))
        self.assertTrue(os.path.isfile(os.path.join(self.dir, "cells.csv")))
        self.assertTrue(os.path.isfile(os.path.join(self.dir, "capability.csv")))
        svgs = [f for f in res["files"] if f.endswith(".svg")]
        self.assertGreaterEqual(len(svgs), 6)          # 2 sizes x 3 charts

    def test_cells_csv_parses(self):
        R.generate_report(self.dir, self.manifest, synthetic_cells(), slo=BenchConfig().slo)
        with open(os.path.join(self.dir, "cells.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["size"], "4096")
        self.assertIn(rows[0]["slo_pass"], ("True", "False"))

    def test_capability_csv_marks_knee(self):
        R.generate_report(self.dir, self.manifest, synthetic_cells(), slo=BenchConfig().slo)
        with open(os.path.join(self.dir, "capability.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        k4096 = [r for r in rows if r["size"] == "4096"]
        self.assertEqual(len(k4096), 3)
        knees = [r for r in k4096 if r["knee"] == "1"]
        self.assertEqual(len(knees), 1)               # exactly one knee row per size

    def test_svgs_are_well_formed_xml(self):
        R.generate_report(self.dir, self.manifest, synthetic_cells(), slo=BenchConfig().slo)
        for name in os.listdir(self.dir):
            if name.endswith(".svg"):
                ET.parse(os.path.join(self.dir, name))        # raises if malformed

    def test_markdown_has_pass_fail_and_unavailable_notes(self):
        R.generate_report(self.dir, self.manifest, synthetic_cells(), slo=BenchConfig().slo)
        with open(os.path.join(self.dir, "report.md"), encoding="utf-8") as f:
            md = f.read()
        self.assertIn("SLO pass/fail", md)
        self.assertIn("PASS", md)
        self.assertIn("FAIL", md)
        # the synthetic cells expose no KV usage / GPU: the report must say so
        self.assertTrue("unavailable" in md.lower() or "n/a" in md)
        self.assertIn("KV-cache usage", md)
        self.assertIn("GPU utilization", md)

    def test_zero_request_cell_renders_not_evaluable(self):
        # The ms01 empty-data trap: a zero-request cell must render N/A (not-evaluable),
        # never a vacuous PASS, in both the capability and the SLO tables.
        cells = synthetic_cells()
        cells.append({"cell": "fixed-4k-C8-closed", "size": 4096, "C": 8, "style": "closed",
                      "mode": "fixed", "requests": 0, "slo_pass": False,
                      "slo_violations": ["zero requests recorded: SLO not evaluable on empty data"]})
        R.generate_report(self.dir, self.manifest, cells, slo=BenchConfig().slo)
        with open(os.path.join(self.dir, "report.md"), encoding="utf-8") as f:
            md = f.read()
        self.assertGreaterEqual(md.count("N/A"), 2)    # capability row + SLO-table row
        self.assertIn("SLO not evaluable on empty data", md)
        for line in md.splitlines():                    # the empty cell never claims PASS
            if "fixed-4k-C8-closed" in line:
                self.assertNotIn("PASS", line)

    def test_canary_compare_renders_size_and_c(self):
        # Blocker 3: canary_compare is keyed by (size, C) - "4096x2", "8192x16" - because
        # the battery runs under each cell's real concurrency. The table must show both.
        R.generate_report(self.dir, self.manifest, synthetic_cells(),
                          canaries={"1": {4096: {"pass_rate": 1.0, "rows": [{"pass": True}]}},
                                    "2": {4096: {"pass_rate": 0.8, "rows": [{"pass": False}]}},
                                    "16": {8192: {"pass_rate": 0.6, "rows": []}}},
                          extra={"canary_compare": {
                              "4096x2": {"baseline_pass_rate": 1.0, "pass_rate": 0.8,
                                          "drop": 0.2, "pass": False},
                              "8192x16": {"baseline_pass_rate": 1.0, "pass_rate": 0.6,
                                          "drop": 0.4, "pass": False}}},
                          slo=BenchConfig().slo)
        with open(os.path.join(self.dir, "report.md"), encoding="utf-8") as f:
            md = f.read()
        self.assertIn("DEGRADED", md)
        self.assertIn("| 4 | 2 |", md)            # size 4k at C=2
        self.assertIn("| 8 | 16 |", md)           # size 8k at C=16
        self.assertIn("### concurrency C=16", md)

    def test_no_data_chart_still_written(self):
        p = os.path.join(self.dir, "empty.svg")
        R.svg_line_chart(p, "t", "x", "y", [{"name": "a", "points": [(1, None), (2, None)]}])
        ET.parse(p)

    def test_empty_run_report(self):
        res = R.generate_report(self.dir, self.manifest, [], slo=BenchConfig().slo)
        self.assertTrue(os.path.isfile(res["report_md"]))
        with open(res["report_md"], encoding="utf-8") as f:
            md = f.read()
        self.assertIn("No closed-loop cells", md)


if __name__ == "__main__":
    unittest.main()