"""Regression tests for the ms01 v0.1.0 baseline crash (2026-12-18, stage-2 matrix at
32k): the engine livelocked mid-battery - the run_canary_battery lanes blocked in
client.chat, the join(timeout=request_timeout_s+30) expired with ZERO rows appended,
pass_rate became None (orchestrator.py), and the per-cell canary print (run_suite.py)
crashed formatting None as a float. The engine livelock itself is OUT OF SCOPE (v0.1.0
frozen, banked for v0.2.0); these tests pin the SUITE's hardening:

  1. None-safe canary print: pass_rate / baseline_pass_rate None render n/a, and a
     battery with no usable data renders UNKNOWN - never OK/DEGRADED, never TypeError;
  2. explicit canary timeout recording: a battery whose lanes miss the join deadline
     returns per-job status="timeout" rows + a battery-level anomaly marker (never
     silently empty), and the report renders n/a instead of a misleading 0 percent;
  3. the hang watchdog: a hung engine fails the battery (and the cell drain) promptly -
     ONE shared wall-clock deadline honoring request_timeout_s, clean abandonment
     (daemon threads), marked outcome.

The hang server below reproduces the livelock SHAPE: it answers the connection and
then never completes it (SSE keep-alive comments forever). The keep-alives reset the
client's per-read socket timeout, so client.chat blocks indefinitely - exactly the
condition the client timeout alone cannot bound and the wall-clock watchdog must catch.
"""
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agentic_bench.orchestrator as orch_mod
import run_suite
from agentic_bench import report as report_mod
from agentic_bench.client import Client
from agentic_bench.config import BenchConfig, smoke_preset
from agentic_bench.orchestrator import Orchestrator, RunPaths
from agentic_bench.tokenizer_bridge import HeuristicCounter


class _HangingChatHandler(BaseHTTPRequestHandler):
    """Accepts a chat completion and NEVER finishes it: SSE headers, then keep-alive
    comments until the server's stop flag is set. With `complete_first` > 0 the first
    N requests get a minimal valid completion instead (the partial-hang shape: some
    jobs land, then the engine livelocks)."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/")
        n = int(self.headers.get("Content-Length") or 0)
        if n:
            self.rfile.read(n)                       # drain the request body
        if path != "/v1/chat/completions":
            self._json(404, {"error": {"message": "not found"}})
            return
        with self.state["lock"]:
            self.state["seen"] += 1
            complete = self.state["seen"] <= self.state["complete_first"]
        if complete:
            self._minimal_completion()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            while not self.state.get("stop"):
                self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
                time.sleep(0.2)
        except OSError:
            pass                                     # the client went away: stop

    def do_GET(self):
        self._json(404, {"error": {"message": "not found"}})

    def _minimal_completion(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chunk = {"id": "hang-1", "object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": {"content": "fine"},
                              "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")

    def _json(self, code: int, obj: dict):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def make_hanging_server(port: int = 0, complete_first: int = 0):
    """Start the hanging-chat server on a background thread. Returns (handle,
    base_url); handle.stop() unwinds the handlers (and the clients blocked on their
    keep-alive streams) so the test process ends with no leaked sockets."""
    state = {"seen": 0, "complete_first": complete_first, "stop": False,
             "lock": threading.Lock()}
    handler = type("BoundHangingHandler", (_HangingChatHandler,), {"state": state})
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    httpd.daemon_threads = True
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    class Handle:
        pass

    h = Handle()
    h.state = state
    h.httpd = httpd

    def stop():
        state["stop"] = True                        # handlers exit -> connections close
        httpd.shutdown()
        httpd.server_close()
        time.sleep(0.3)                             # let the blocked clients unwind

    h.stop = stop
    return h, base


class _FastWatchdog:
    """Shrinks JOIN_SLACK_S so the watchdog tests run in ~1-2 s instead of the
    production 30 s slack (production behavior unchanged: request_timeout_s + 30)."""

    def __enter__(self):
        self._old = orch_mod.JOIN_SLACK_S
        orch_mod.JOIN_SLACK_S = 0.3
        return self

    def __exit__(self, *exc):
        orch_mod.JOIN_SLACK_S = self._old
        return False


class CanaryHangWatchdog(unittest.TestCase):
    """The battery must fail promptly with explicit timeout rows + an anomaly marker
    when the engine hangs the canary request - never block for hours, never return
    silently empty rows (the ms01 v0.1.0 baseline crash)."""

    def _hang_battery(self, complete_first: int = 0):
        handle, base = make_hanging_server(port=0, complete_first=complete_first)
        try:
            with tempfile.TemporaryDirectory() as d:
                cfg = smoke_preset(BenchConfig())
                cfg.run.request_timeout_s = 1.0
                # The client timeout is generous: the keep-alives reset it per read,
                # so it can never fire against this server (the livelock shape).
                client = Client(base, timeout_s=30.0)
                orch = Orchestrator(cfg, client, HeuristicCounter(4.0),
                                    RunPaths(d, "hang"))
                t0 = time.time()
                with _FastWatchdog():
                    res = orch.run_canary_battery([4096], c=1)
                elapsed = time.time() - t0
                return res, orch, elapsed
        finally:
            handle.stop()

    def test_hung_engine_fails_the_battery_fast_with_an_anomaly(self):
        res, orch, elapsed = self._hang_battery()
        self.assertLess(elapsed, 15.0, "the watchdog must fail the battery promptly")
        entry = res[4096]
        self.assertEqual(entry.get("anomaly"), "lane_timeout")
        self.assertEqual(entry.get("timed_out_lanes"), [0])
        rows = entry["rows"]
        # Not silently empty: one explicit timeout row per job the lane never finished
        self.assertEqual(len(rows), 5)               # needle + 4 QA canaries
        self.assertTrue(all(r["status"] == "timeout" for r in rows), rows)
        self.assertFalse(any(r["pass"] for r in rows))
        self.assertEqual(entry["pass_rate"], 0.0)
        # The anomaly survives into the persisted per-C results (canaries.json)
        self.assertEqual(orch.canary_results["1"][4096].get("anomaly"), "lane_timeout")

    def test_partial_hang_keeps_landed_rows_and_times_out_the_rest(self):
        # A hang on a LATER job: the completed row must survive, the unfinished jobs
        # must get timeout rows (no silent truncation of the battery).
        res, _orch, elapsed = self._hang_battery(complete_first=1)
        self.assertLess(elapsed, 15.0)
        entry = res[4096]
        self.assertEqual(entry.get("anomaly"), "lane_timeout")
        rows = entry["rows"]
        self.assertEqual(len(rows), 5)
        statuses = [r["status"] for r in rows]
        self.assertEqual(statuses[0], "ok")          # the landed job survives ...
        self.assertEqual(statuses.count("timeout"), 4)   # ... the rest are timeouts
        self.assertEqual(sum(1 for r in rows if r["pass"]), 0)

    def test_hung_battery_prints_without_typeerror(self):
        # The full crash chain end to end: a hanging engine -> the battery returns the
        # anomaly marker -> the comparison + the canary print render it WITHOUT the
        # TypeError the pre-fix run_suite.py raised on None / empty data.
        handle, base = make_hanging_server(port=0)
        try:
            with tempfile.TemporaryDirectory() as d:
                cfg = smoke_preset(BenchConfig())
                cfg.run.request_timeout_s = 1.0
                client = Client(base, timeout_s=30.0)
                orch = Orchestrator(cfg, client, HeuristicCounter(4.0),
                                    RunPaths(d, "print-hang"))
                baseline = {4096: {"pass_rate": 1.0, "rows": []}}   # a healthy baseline
                with _FastWatchdog():
                    cur = orch.run_canary_battery([4096], c=4)
                    cmp = orch.compare_canaries(baseline, cur)
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        run_suite.print_canary_comparison(cmp, c=4)
                out = buf.getvalue()
        finally:
            handle.stop()
        self.assertIn("UNKNOWN", out)
        self.assertIn("n/a", out)
        self.assertNotIn("DEGRADED", out)
        self.assertNotIn("TypeError", out)


class CellDrainWatchdog(unittest.TestCase):
    """A hung engine must also fail the CELL promptly: the worker drain is bounded by
    the same shared deadline, and the abandonment is recorded in the summary."""

    def test_hung_cell_ends_promptly_and_marks_abandoned_workers(self):
        handle, base = make_hanging_server(port=0)
        try:
            with tempfile.TemporaryDirectory() as d:
                cfg = smoke_preset(BenchConfig())
                cfg.run.request_timeout_s = 1.0
                cfg.run.warmup_requests = 0
                cfg.run.min_steady_requests = 10_000_000   # unreachable: the zero-warmup
                cfg.run.min_steady_s = 0.5                  # time gate ends the cell
                cfg.run.metrics_poll_s = 0.2
                client = Client(base, timeout_s=30.0)
                paths = RunPaths(d, "cell-hang")
                orch = Orchestrator(cfg, client, HeuristicCounter(4.0), paths)
                t0 = time.time()
                with _FastWatchdog():
                    s = orch.run_closed_cell("fixed-4k-C1-closed", 4096, 1, "fixed", 0)
                elapsed = time.time() - t0
                with open(paths.cell_summary("fixed-4k-C1-closed", 0),
                          encoding="utf-8") as f:
                    on_disk = json.load(f)
        finally:
            handle.stop()
        self.assertLess(elapsed, 15.0, "the cell drain must not block for hours")
        self.assertEqual(s["requests"], 0)
        self.assertEqual(s["workers_abandoned"], 1)
        self.assertEqual(on_disk["workers_abandoned"], 1)   # the marked outcome persists
        self.assertFalse(s["slo_pass"])      # zero requests: not evaluable, never PASS


class CompareAnomalyMarking(unittest.TestCase):
    """compare_canaries must not coerce missing data to 0: no data / anomaly ->
    drop=None, pass=False, anomaly marker (the print/report render UNKNOWN)."""

    def _orch(self, d: str) -> Orchestrator:
        cfg = smoke_preset(BenchConfig())
        return Orchestrator(cfg, Client("http://127.0.0.1:1"), HeuristicCounter(4.0),
                            RunPaths(d, "cmp"))

    def test_no_data_current(self):
        with tempfile.TemporaryDirectory() as d:
            orch = self._orch(d)
            cmp = orch.compare_canaries({"4096": {"pass_rate": 1.0, "rows": []}},
                                        {4096: {"pass_rate": None, "rows": []}})
        e = cmp[4096]
        self.assertIsNone(e["drop"])
        self.assertFalse(e["pass"])
        self.assertEqual(e["anomaly"], "no_canary_data")

    def test_no_data_baseline_is_not_a_vacuous_ok(self):
        # pre-fix: (None or 0) - 1.0 = -1.0 -> pass=True: a missing baseline claimed OK
        with tempfile.TemporaryDirectory() as d:
            orch = self._orch(d)
            cmp = orch.compare_canaries({"4096": {"pass_rate": None, "rows": []}},
                                        {4096: {"pass_rate": 1.0,
                                                "rows": [{"pass": True}]}})
        e = cmp[4096]
        self.assertFalse(e["pass"])
        self.assertIsNone(e["drop"])
        self.assertEqual(e["anomaly"], "no_canary_data")

    def test_lane_timeout_anomaly_propagates(self):
        # The crash shape: the current battery timed out (timeout rows -> 0.0), the
        # baseline is fine. The entry must carry the anomaly, not a coerced drop.
        with tempfile.TemporaryDirectory() as d:
            orch = self._orch(d)
            cur = {4096: {"pass_rate": 0.0,
                          "rows": [{"pass": False, "status": "timeout"}] * 5,
                          "anomaly": "lane_timeout", "timed_out_lanes": [0]}}
            cmp = orch.compare_canaries({"4096": {"pass_rate": 1.0, "rows": []}}, cur)
        e = cmp[4096]
        self.assertEqual(e["anomaly"], "lane_timeout")
        self.assertIsNone(e["drop"])
        self.assertFalse(e["pass"])

    def test_healthy_comparison_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            orch = self._orch(d)
            cmp = orch.compare_canaries({"4096": {"pass_rate": 1.0, "rows": []}},
                                        {4096: {"pass_rate": 0.8, "rows": []}})
        e = cmp[4096]
        self.assertAlmostEqual(e["drop"], 0.2)
        self.assertFalse(e["pass"])          # tolerance 0: any drop fails
        self.assertNotIn("anomaly", e)


class CanaryPrintNoneSafe(unittest.TestCase):
    """The crash surface: run_suite's canary prints formatted pass_rate /
    baseline_pass_rate as :.2f. None must render n/a and a no-data/anomalous battery
    must render UNKNOWN - never a TypeError, never OK/DEGRADED on empty data."""

    def test_the_pre_fix_formatting_crashes_on_none(self):
        # Pin the crash itself: what run_suite.py did with a None pass_rate
        with self.assertRaises(TypeError):
            f"{None:.2f}"

    def test_per_cell_print_renders_none_rates_as_na_unknown(self):
        cmp = {4096: {"baseline_pass_rate": 1.0, "pass_rate": None, "drop": None,
                      "pass": False, "anomaly": "no_canary_data"}}
        buf = io.StringIO()
        with redirect_stdout(buf):
            run_suite.print_canary_comparison(cmp, c=4)
        out = buf.getvalue()
        self.assertIn("n/a", out)
        self.assertIn("UNKNOWN", out)
        self.assertNotIn("OK", out)
        self.assertNotIn("DEGRADED", out)

    def test_per_cell_print_renders_an_anomalous_battery_as_unknown(self):
        # The live-crash shape: baseline fine, current battery timed out (timeout rows
        # -> pass_rate 0.0): the verdict must be UNKNOWN, never DEGRADED, and the
        # rate must not render as a real measurement.
        cmp = {32768: {"baseline_pass_rate": 1.0, "pass_rate": 0.0, "drop": None,
                       "pass": False, "anomaly": "lane_timeout"}}
        buf = io.StringIO()
        with redirect_stdout(buf):
            run_suite.print_canary_comparison(cmp, c=16)
        out = buf.getvalue()
        self.assertIn("UNKNOWN", out)
        self.assertIn("32k", out)
        self.assertIn("@C=16", out)
        self.assertNotIn("DEGRADED", out)

    def test_per_cell_print_healthy_unchanged(self):
        cmp = {8192: {"baseline_pass_rate": 1.0, "pass_rate": 1.0, "drop": 0.0,
                      "pass": True}}
        buf = io.StringIO()
        with redirect_stdout(buf):
            run_suite.print_canary_comparison(cmp, c=2)
        out = buf.getvalue()
        self.assertIn("OK", out)
        self.assertIn("1.00", out)
        self.assertNotIn("UNKNOWN", out)

    def test_baseline_print_renders_none_as_na_anomaly(self):
        baseline = {4096: {"pass_rate": None, "rows": []},
                    8192: {"pass_rate": 1.0, "rows": [{"pass": True}]}}
        buf = io.StringIO()
        with redirect_stdout(buf):
            run_suite.print_canary_baseline(baseline)
        out = buf.getvalue()
        self.assertIn("4k=n/a", out)
        self.assertIn("ANOMALY", out)
        self.assertIn("8k=1.00", out)

    def test_baseline_print_masks_lane_timeout_rate_as_na(self):
        # Architect re-check of PR #7: a lane_timeout battery carries explicit
        # status="timeout" rows, so its pass_rate is 0.0 (not None). The print must
        # mask that as n/a, never "0.00 ANOMALY" (consistent with
        # print_canary_comparison and report.py:_canary_pct).
        baseline = {4096: {"pass_rate": 0.0, "anomaly": "lane_timeout",
                           "timed_out_lanes": [0],
                           "rows": [{"pass": False, "status": "timeout"}] * 5},
                    8192: {"pass_rate": 1.0, "rows": [{"pass": True}]}}
        buf = io.StringIO()
        with redirect_stdout(buf):
            run_suite.print_canary_baseline(baseline)
        out = buf.getvalue()
        self.assertIn("4k=n/a ANOMALY", out)
        self.assertNotIn("0.00", out)
        self.assertIn("8k=1.00", out)


class ReportSurfacesAnomalyHonestly(unittest.TestCase):
    """report.py's `or 0` coercion was the empty-data trap: a None/anomalous battery
    must render n/a + UNKNOWN, never a misleading 0 percent."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "report")
        self.manifest = {"run_id": "test-run", "time": 0.0,
                         "config": BenchConfig().to_dict(),
                         "server_probe": {"base_url": "http://mock", "reachable": True}}

    def tearDown(self):
        self.tmp.cleanup()

    def _md(self) -> str:
        with open(os.path.join(self.dir, "report.md"), encoding="utf-8") as f:
            return f.read()

    def test_anomalous_battery_renders_na_not_zero_percent(self):
        canaries = {"1": {4096: {"pass_rate": 1.0, "rows": [{"pass": True}]}},
                    "4": {32768: {"pass_rate": 0.0,
                                  "rows": [{"pass": False, "status": "timeout"}] * 5,
                                  "anomaly": "lane_timeout",
                                  "timed_out_lanes": [0, 1, 2, 3]}}}
        extra = {"canary_compare": {
            "32768x4": {"baseline_pass_rate": 1.0, "pass_rate": 0.0,
                        "drop": None, "pass": False, "anomaly": "lane_timeout"}}}
        report_mod.generate_report(self.dir, self.manifest, [], canaries=canaries,
                                   extra=extra, slo=BenchConfig().slo)
        md = self._md()
        self.assertIn("ANOMALY", md)
        self.assertIn("lane_timeout", md)
        self.assertIn("UNKNOWN", md)
        # The timed-out battery renders n/a, never 0.0%, in both tables
        self.assertIn("| 32 | 4 | n/a | 0 | 5 |", md)              # per-C table row
        self.assertIn("| 32 | 4 | n/a | n/a | n/a | UNKNOWN |", md)  # compare row

    def test_none_pass_rate_renders_na(self):
        canaries = {"1": {4096: {"pass_rate": None, "rows": []}}}
        extra = {"canary_compare": {
            "4096x2": {"baseline_pass_rate": None, "pass_rate": None,
                       "drop": None, "pass": False, "anomaly": "no_canary_data"}}}
        report_mod.generate_report(self.dir, self.manifest, [], canaries=canaries,
                                   extra=extra, slo=BenchConfig().slo)
        md = self._md()
        self.assertIn("UNKNOWN", md)
        # The no-data battery renders n/a, never a 0 percent
        self.assertIn("| 4 | 1 | n/a | 0 | 0 |", md)
        self.assertIn("| 4 | 2 | n/a | n/a | n/a | UNKNOWN |", md)


if __name__ == "__main__":
    unittest.main()
