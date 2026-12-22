"""Unit tests for metrics aggregation: percentiles (repo convention), cell summaries,
median-of-repeats, prefill/decode split, capability knee, SLO evaluation, and the
server-metrics sampler's graceful degradation."""
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentic_bench.config import BenchConfig, SLOConfig
from agentic_bench.metrics import (MetricsSampler, RecordStore, apply_split_to_summary,
                                   capability_curve, client_side_split, evaluate_slo, find_knee,
                                   median_of_summaries, percentile, prefill_decode_split,
                                   summarize)
from agentic_bench.mock_server import make_server


class Percentile(unittest.TestCase):
    def test_repo_convention(self):
        # exact check of the convention: k = round(p/100*(n-1))
        self.assertEqual(percentile([1, 2, 3, 4], 50), 3)              # k=round(1.5)=2
        self.assertEqual(percentile([10, 20, 30, 40, 50], 50), 30)     # k=round(2)=2
        self.assertEqual(percentile([10, 20, 30, 40, 50], 95), 50)     # k=round(3.8)=4
        self.assertEqual(percentile([10, 20, 30, 40, 50], 99), 50)

    def test_empty_and_none(self):
        self.assertIsNone(percentile([], 50))
        self.assertIsNone(percentile([None, None], 50))
        # Nones dropped, sorted: [1, 5, 9], k = round(0.5 * 2) = 1 -> 5
        self.assertEqual(percentile([None, 5, None, 1, 9], 50), 5)

    def test_unsorted_input(self):
        self.assertEqual(percentile([5, 1, 3, 2, 4], 50), 3)


class Summarize(unittest.TestCase):
    def _rec(self, **kw):
        base = {"status": "ok", "ttft_s": 1.0, "tpot_s": 0.01, "wall_s": 2.0,
                "t_start": 0.0, "completion_tokens": 100, "prompt_tokens": 1000,
                "cached_tokens": 0, "finish_reason": "stop"}
        base.update(kw)
        return base

    def test_basic_aggregates(self):
        recs = [self._rec(), self._rec(), self._rec()]
        s = summarize(recs, {"cell": "x", "size": 4096, "C": 1})
        self.assertEqual(s["requests"], 3)
        self.assertEqual(s["errors"], 0)
        self.assertEqual(s["error_rate"], 0.0)
        self.assertEqual(s["output_tokens"], 300)
        self.assertGreater(s["throughput_tok_s"], 0)
        self.assertEqual(s["ttft_p95_s"], 1.0)
        self.assertEqual(s["tpot_p95_ms"], 10.0)
        self.assertEqual(s["finish_reasons"], {"stop": 3})

    def test_errors_and_cache_hit(self):
        # error/timeout records carry no usage (the server never reported it): prompt None
        recs = [self._rec(cached_tokens=500, prompt_tokens=1000),
                self._rec(status="timeout", error="t", prompt_tokens=None, cached_tokens=None),
                self._rec(status="error:500", prompt_tokens=None, cached_tokens=None)]
        s = summarize(recs, {"cell": "x"})
        self.assertEqual(s["errors"], 2)
        self.assertAlmostEqual(s["error_rate"], 2 / 3)
        self.assertAlmostEqual(s["cache_hit_rate"], 0.5)
        self.assertEqual(s["requests_ok"], 1)

    def test_needle_and_degeneracy_counts(self):
        recs = [self._rec(needle_ok=True, degeneracy={"repetition": False, "empty": False,
                                                      "truncated": False, "premature_eos": False}),
                self._rec(needle_ok=False, degeneracy={"repetition": True, "empty": False,
                                                       "truncated": False, "premature_eos": False})]
        s = summarize(recs, {"cell": "x"})
        self.assertEqual(s["needle"]["checked"], 2)
        self.assertEqual(s["needle"]["ok"], 1)
        self.assertEqual(s["degeneracy"]["repetition"], 1)

    def test_wall_span_covers_the_slowest_finish(self):
        # Blocker 1: the span is max(t_start + wall_s) - min(t_start). The slow request
        # started FIRST and the last starter was fast: the old formula
        # max(t_start) + max(wall_s) - min(t_start) = 9 + 10 - 0 = 19 overstated the span
        # (under-reporting throughput); the true span is 10 - 0 = 10.
        recs = [self._rec(t_start=0.0, wall_s=10.0, completion_tokens=100),
                self._rec(t_start=9.0, wall_s=1.0, completion_tokens=50)]
        s = summarize(recs, {"cell": "x"})
        self.assertAlmostEqual(s["wall_span_s"], 10.0)
        self.assertAlmostEqual(s["throughput_tok_s"], 150 / 10.0)

    def test_refusals_counted_separately_from_crashes(self):
        # 429/503 are the engine's designed overload answers: counted apart from
        # crashes/timeouts, while still counting toward the error rate.
        recs = [self._rec(),
                self._rec(status="error:429", prompt_tokens=None, cached_tokens=None),
                self._rec(status="error:503", prompt_tokens=None, cached_tokens=None),
                self._rec(status="timeout", prompt_tokens=None, cached_tokens=None)]
        s = summarize(recs, {"cell": "x"})
        self.assertEqual(s["errors"], 3)
        self.assertEqual(s["refusals"], 2)
        self.assertEqual(s["refusals_429"], 1)
        self.assertEqual(s["refusals_503"], 1)
        self.assertAlmostEqual(s["error_rate"], 3 / 4)


class MedianOfRepeats(unittest.TestCase):
    def test_median_numeric_keys(self):
        a = {"cell": "x", "throughput_tok_s": 100.0, "ttft_p95_s": 1.0, "note": "r0"}
        b = {"cell": "x", "throughput_tok_s": 200.0, "ttft_p95_s": 3.0, "note": "r1"}
        c = {"cell": "x", "throughput_tok_s": 300.0, "ttft_p95_s": 2.0, "note": "r2"}
        m = median_of_summaries([a, b, c])
        self.assertEqual(m["throughput_tok_s"], 200.0)
        self.assertEqual(m["ttft_p95_s"], 2.0)
        self.assertEqual(m["note"], "r0")               # non-numeric: first repeat's
        self.assertEqual(m["repeats"], 3)

    def test_single_repeat_passes_through(self):
        a = {"cell": "x", "throughput_tok_s": 5.0}
        self.assertEqual(median_of_summaries([a])["throughput_tok_s"], 5.0)

    def test_empty(self):
        self.assertEqual(median_of_summaries([]), {})


class Splits(unittest.TestCase):
    def test_server_totals_split(self):
        delta = {"prompt_tokens": 10000, "output_tokens": 500, "reused": 2000,
                 "prompt_ms": 2000.0, "decode_ms": 1000.0}
        s = prefill_decode_split(delta)
        self.assertEqual(s["source"], "server-totals")
        self.assertEqual(s["prefill_tok_s"], (10000 - 2000) / 2.0)
        self.assertEqual(s["decode_tok_s"], 500 / 1.0)

    def test_server_totals_split_pure_active_and_fleet_decode(self):
        # v0.2.1 F3: 4 concurrent slots generate 800 tokens total across 40 s wall
        # (32 s active decode + 8 s peer bulk_prefill pauses), 8 s non-overlapping fleet decode.
        delta = {"prompt_tokens": 10000, "output_tokens": 800, "reused": 6000,
                 "prompt_ms": 2000.0, "decode_ms": 40000.0,
                 "active_decode_ms": 32000.0, "fleet_decode_ms": 8000.0, "bulk_pause_ms": 8000.0}
        s = prefill_decode_split(delta)
        self.assertAlmostEqual(s["prefill_tok_s"], 2000.0)
        self.assertAlmostEqual(s["decode_tok_s"], 25.0)
        self.assertAlmostEqual(s["decode_fleet_tok_s"], 100.0)
        self.assertAlmostEqual(s["decode_wall_tok_s"], 20.0)
        self.assertAlmostEqual(s["bulk_pause_ms"], 8000.0)
        # Forwarded into *.summary.json via apply_split_to_summary
        summ = {}
        apply_split_to_summary(summ, s)
        self.assertAlmostEqual(summ["prefill_tok_s"], 2000.0)
        self.assertAlmostEqual(summ["decode_tok_s"], 25.0)
        self.assertAlmostEqual(summ["decode_fleet_tok_s"], 100.0)
        self.assertAlmostEqual(summ["decode_wall_tok_s"], 20.0)
        self.assertAlmostEqual(summ["bulk_pause_ms"], 8000.0)
        self.assertEqual(summ["reused_tokens"], 6000)
        self.assertEqual(summ["split_source"], "server-totals")

    def test_server_totals_missing_degrades(self):
        self.assertIsNone(prefill_decode_split(None))
        self.assertIsNone(prefill_decode_split({}))

    def test_client_side_split(self):
        recs = [{"status": "ok", "completion_tokens": 100, "ttft_s": 2.0, "wall_s": 6.0,
                 "prompt_tokens": 1000, "cached_tokens": 0},
                {"status": "timeout"}]
        s = client_side_split(recs)
        self.assertEqual(s["source"], "client-estimate")
        self.assertAlmostEqual(s["decode_tok_s"], 100 / 4.0)
        self.assertAlmostEqual(s["prefill_tok_s"], 1000 / 2.0)


class KneeAndSlo(unittest.TestCase):
    def _cell(self, c, tp, ttft, tpot, err=0.0):
        return {"size": 4096, "C": c, "throughput_tok_s": tp, "ttft_p95_s": ttft,
                "tpot_p95_ms": tpot, "error_rate": err}

    def test_knee_diminishing_returns(self):
        curve = {1: self._cell(1, 10, 0.5, 10), 2: self._cell(2, 18, 0.6, 11),
                 4: self._cell(4, 22, 0.9, 15), 8: self._cell(8, 23, 3.0, 40)}
        knee = find_knee(curve, SLOConfig())
        # gains: 1->2 +80%, 2->4 +22% (both pay, >= 10%); 4->8 +4.5% does not -> knee 4
        self.assertEqual(knee["knee_c"], 4)
        self.assertEqual(knee["max_slo_c"], 4)     # C=8 breaks the 2s TTFT ceiling; C=4 passes

    def test_slo_evaluation(self):
        slo = SLOConfig()
        good = self._cell(1, 10, 1.0, 20)
        ok, viol = evaluate_slo(good, slo)
        self.assertTrue(ok)
        self.assertEqual(viol, [])
        bad_ttft = self._cell(2, 10, 5.0, 20)
        ok, viol = evaluate_slo(bad_ttft, slo)
        self.assertFalse(ok)
        self.assertTrue(any("TTFT" in v for v in viol))
        bad_tpot = self._cell(2, 10, 1.0, 80)
        ok, viol = evaluate_slo(bad_tpot, slo)
        self.assertFalse(ok)
        self.assertTrue(any("TPOT" in v for v in viol))
        bad_err = self._cell(2, 10, 1.0, 20, err=0.01)
        ok, viol = evaluate_slo(bad_err, slo)
        self.assertFalse(ok)
        self.assertTrue(any("error rate" in v for v in viol))

    def test_zero_requests_not_evaluable(self):
        # The ms01 empty-data trap: a zero-request summary (the steady gate ended every
        # cell mid-warmup) must NOT be a vacuous PASS - there is no measured latency.
        ok, viol = evaluate_slo({"size": 4096, "C": 1, "requests": 0}, SLOConfig())
        self.assertFalse(ok)
        self.assertTrue(any("not evaluable" in v for v in viol))
        # a summary WITH requests keeps the ordinary verdict path
        cell = self._cell(1, 10, 1.0, 20)
        cell["requests"] = 5
        ok, _viol = evaluate_slo(cell, SLOConfig())
        self.assertTrue(ok)

    def test_128k_gets_the_looser_ceiling(self):
        slo = SLOConfig()
        cell = {"size": 131072, "C": 1, "throughput_tok_s": 1, "ttft_p95_s": 7.0,
                "tpot_p95_ms": 20, "error_rate": 0.0}
        ok, _ = evaluate_slo(cell, slo)
        self.assertTrue(ok)                        # 7s < 8s at 128k

    def test_capability_curve_groups_by_size(self):
        c1 = self._cell(1, 10, 0.5, 10)                       # size 4096
        c2 = self._cell(2, 18, 0.6, 11)
        c2["size"] = 8192
        c1["style"] = c2["style"] = "closed"
        curve = capability_curve([c1, c2])
        self.assertEqual(sorted(curve), [4096, 8192])
        self.assertIn(1, curve[4096])
        self.assertIn(2, curve[8192])
        self.assertNotIn(1, curve[8192])


class SamplerDegradation(unittest.TestCase):
    """The sampler must record what the server exposes and None what it does not."""

    def test_queue_depth_tolerates_partial_counters(self):
        # Blocker 6: v2's /metrics always carries live.queued but only batch-mode builds
        # carry live.waiting. One counter alone must still report a depth, not raise
        # TypeError (which the sampler would have swallowed into a silent None).
        qd = MetricsSampler.FIELDS["queue_depth"]
        self.assertEqual(qd({"live": {"queued": 3}}), 3)
        self.assertEqual(qd({"live": {"waiting": 2}}), 2)
        self.assertEqual(qd({"live": {"queued": 1, "waiting": 2}}), 3)
        self.assertIsNone(qd({"live": {}}))
        self.assertIsNone(qd({}))

    def test_samples_and_missing_fields(self):
        handle, base = make_server(port=0)
        try:
            from agentic_bench.client import Client
            client = Client(base)
            s = MetricsSampler(client, interval_s=0.05)
            s.start()
            time.sleep(0.3)
            s.stop()
            self.assertGreater(len(s.samples), 0)
            row = s.samples[0]
            self.assertIn("queue_depth", row)
            self.assertIn("gpu_util", row)
            self.assertIsNone(row["gpu_util"])          # mock exposes no GPU telemetry
            self.assertIsNotNone(row["queue_depth"])
            summ = s.summarize()
            self.assertEqual(summ["poll_errors"], 0)
            self.assertGreater(summ["polls"], 0)
        finally:
            handle.stop()

    def test_unreachable_server_counts_errors(self):
        from agentic_bench.client import Client
        s = MetricsSampler(Client("http://127.0.0.1:1"), interval_s=0.05)
        s.start()
        time.sleep(0.2)
        s.stop()
        self.assertEqual(len(s.samples), 0)
        self.assertGreater(s.errors, 0)
        self.assertIsNone(s.summarize()["queue_depth"]["p50"])

    def test_totals_delta(self):
        handle, base = make_server(port=0, prefill_ms_per_1k=0.0, tok_delay_ms=0.0)
        try:
            from agentic_bench.client import Client
            client = Client(base)
            s = MetricsSampler(client, interval_s=0.05)
            s.start()                        # baseline sample: totals before any request
            time.sleep(0.15)
            client.chat([{"role": "user", "content": "x" * 4000}], max_tokens=8)
            time.sleep(0.15)
            s.stop()
            delta = s.totals_delta(0, time.time() + 1)
            self.assertIsNotNone(delta)
            self.assertGreater(delta.get("prompt_tokens", 0), 0)
            self.assertGreater(delta.get("output_tokens", 0), 0)
        finally:
            handle.stop()


if __name__ == "__main__":
    unittest.main()