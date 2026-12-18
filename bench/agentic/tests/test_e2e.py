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
from agentic_bench import workload as wl
from agentic_bench.client import Client, Outcome
from agentic_bench.config import BenchConfig, smoke_preset
from agentic_bench.metrics import RecordStore, summarize
from agentic_bench.mock_server import make_server
from agentic_bench.orchestrator import Orchestrator, RunPaths
from agentic_bench.tokenizer_bridge import HeuristicCounter


class GateMonitor(unittest.TestCase):
    """The steady gate is an OR: >= min_steady_requests OR >= min_steady_s ends the cell
    (the owner-approved design: "steady >= 5 min OR >= 200 requests"). Both paths must
    fire, and a duration_gate (burst/soak windows) must override both. The TIME gate
    measures STEADY-PHASE seconds: its clock starts at the first record beyond warmup
    (steady_n == 1), and it never fires while the cell is still in warmup."""

    def _orch(self, d: str) -> Orchestrator:
        cfg = smoke_preset(BenchConfig())
        client = Client("http://127.0.0.1:1")        # never contacted by the gate
        return Orchestrator(cfg, client, HeuristicCounter(4.0), RunPaths(d, "gate"))

    def test_time_gate_ends_the_cell(self):
        with tempfile.TemporaryDirectory() as d:
            orch = self._orch(d)
            orch.cfg.run.min_steady_requests = 10_000_000     # unreachable
            orch.cfg.run.min_steady_s = 0.4
            stop, store = threading.Event(), RecordStore(warmup=2)
            for _ in range(3):                                # 2 warmup + 1 steady: the
                store.add({"t_start": time.time()})          # time clock starts here
            t0 = time.time()
            orch._gate_monitor(stop, store, t0, 0.0)
            self.assertTrue(stop.is_set())
            self.assertLess(time.time() - t0, 5.0)            # ended by the time gate

    def test_time_gate_never_fires_during_warmup(self):
        # Regression (ms01 v0.1.0 smoke): the old gate measured min_steady_s from CELL
        # start, so a slow engine tripped it mid-warmup and every cell ended with zero
        # steady records. With steady_n == 0 the time gate must wait for steady data.
        with tempfile.TemporaryDirectory() as d:
            orch = self._orch(d)
            orch.cfg.run.min_steady_requests = 10_000_000     # unreachable
            orch.cfg.run.min_steady_s = 0.3
            orch.cfg.run.warmup_requests = 2
            stop, store = threading.Event(), RecordStore(warmup=2)
            for _ in range(2):                                # warmup only: steady_n == 0
                store.add({"t_start": time.time()})
            t = threading.Thread(target=orch._gate_monitor,
                                 args=(stop, store, time.time(), 0.0), daemon=True)
            t.start()
            t.join(timeout=1.5)
            self.assertFalse(stop.is_set())                   # mid-warmup: the gate waits
            stop.set()
            t.join(timeout=2.0)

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


class SlowEngineSteadyGate(unittest.TestCase):
    """Regression for the ms01 v0.1.0 baseline defect (run 20261218-015322_v010-smoke):
    the steady TIME gate measured min_steady_s from CELL start, so on a slow engine
    (~37 s/request at 4k C=1) the default 300 s gate tripped at request ~8 - all
    warmup - and every low-C cell ended with ZERO steady records (summary requests=0,
    throughput=0, SLO=PASS on empty data).

    The cell below runs ~0.6 s/request against the mock's EXISTING latency knobs
    (prefill_ms_per_1k; no mock-server change, defaults untouched): warmup_requests=2
    so the warmup phase (~1.3 s) outlasts min_steady_s (1.0 s), and min_steady_requests
    is unreachable so only the STEADY-PHASE time gate can end the cell. Before the fix
    the cell ends at t=min_steady_s with zero steady records; after it, the clock starts
    at the first steady record and the cell accumulates steady data."""

    def test_slow_engine_still_reaches_steady_state(self):
        with tempfile.TemporaryDirectory() as d:
            handle, base = make_server(port=0, tok_delay_ms=0.0, prefill_ms_per_1k=150.0)
            try:
                cfg = smoke_preset(BenchConfig())
                cfg.base_url = base
                cfg.run.warmup_requests = 2
                cfg.run.min_steady_requests = 10_000          # unreachable: the TIME gate binds
                cfg.run.min_steady_s = 1.0                    # > warmup phase, binds in steady
                client = Client(base, timeout_s=60.0)
                paths = RunPaths(d, "slow-gate")
                orch = Orchestrator(cfg, client, HeuristicCounter(4.0), paths)
                s = orch.run_closed_cell("fixed-4k-C1-closed", 4096, 1, "fixed", 0)
                # the unfixed gate ended this cell mid-warmup with zero steady records
                self.assertGreaterEqual(s["requests"], 1,
                                        "steady records must accumulate before the gate ends the cell")
                self.assertLess(s["requests"], cfg.run.min_steady_requests)   # the TIME gate bound it
                self.assertEqual(s["records_warmup"], cfg.run.warmup_requests)
                with open(paths.cell_jsonl("fixed-4k-C1-closed", 0), encoding="utf-8") as f:
                    rows = [json.loads(ln) for ln in f if ln.strip()]
                steady = [r for r in rows if r.get("phase") == "steady"]
                self.assertTrue(steady, "the JSONL must carry steady records")
                self.assertTrue(all(r["status"] == "ok" for r in rows),
                                "a slow engine is not an erroring engine")
            finally:
                handle.stop()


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
        with open(jsonl, encoding="utf-8") as f:
            rows = [json.loads(ln) for ln in f if ln.strip()]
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
        with open(summ_path, encoding="utf-8") as f:
            on_disk = json.load(f)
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
        with open(rep["report_md"], encoding="utf-8") as f:
            md = f.read()
        self.assertIn("Capability curves", md)
        self.assertIn("PASS", md)
        self.assertIn("Canaries", md)
        self.assertIn("Batch-invariance", md)
        self.assertIn("Open loop", md)
        self.assertTrue(os.path.isfile(os.path.join(self.paths.dir, "report", "cells.csv")))
        self.assertTrue(os.path.isfile(os.path.join(self.paths.dir, "report", "capability.csv")))

    def test_canary_battery_merges_and_runs_under_load(self):
        # Blocker 3: (a) two batteries at the same C MERGE - the old code replaced the
        # whole per-c dict, so the second size erased the first; (b) the battery runs
        # UNDER C: c lanes, each executing the full battery.
        a = self.orch.run_canary_battery([4096], c=2)
        self.orch.run_canary_battery([8192], c=2)
        self.assertIn(4096, self.orch.canary_results["2"])
        self.assertIn(8192, self.orch.canary_results["2"])
        rows = a[4096]["rows"]
        self.assertEqual(len(rows), 10)                      # 2 lanes x 5 checks
        self.assertEqual(len({r["lane"] for r in rows}), 2)  # both lanes ran
        self.assertTrue(all(r["pass"] for r in rows), rows)
        self.assertEqual(a[4096]["pass_rate"], 1.0)

    def test_invariance_workers_reach_invariance_c(self):
        # Blocker 4: fewer prompts than lanes must NOT cap the workers - every lane runs
        # the full prompt list, so the reported C is what actually executes.
        cap = self.orch.cfg.capability
        old_p, old_c = cap.invariance_prompts, cap.invariance_c
        try:
            cap.invariance_prompts = 2
            cap.invariance_c = 4
            inv = self.orch.run_invariance(4096)
        finally:
            cap.invariance_prompts, cap.invariance_c = old_p, old_c
        self.assertEqual(inv["workers"], 4)          # the old code capped at the prompt count
        self.assertEqual(inv["prompts"], 8)          # 4 lanes x 2 prompts: every lane ran
        self.assertGreaterEqual(inv["max_inflight"], 1)
        self.assertEqual(inv["divergent"], 0)        # the mock is deterministic: no drift
        self.assertEqual(inv["mean_similarity"], 1.0)


class OpenLoopHygiene(unittest.TestCase):
    """Blocker 5: every launched request must land in the JSONL before the writer
    closes (the old code closed the writer under in-flight daemon threads), and the
    probes must be labelled unsized rather than silently pretending to be sized."""

    def test_open_cell_drains_and_labels_probes(self):
        with tempfile.TemporaryDirectory() as d:
            # jitter makes requests overlap the stop boundary: the race the old code lost
            handle, base = make_server(port=0, tok_delay_ms=2.0, prefill_ms_per_1k=2.0,
                                       jitter_ms=30.0)
            try:
                cfg = smoke_preset(BenchConfig())
                cfg.base_url = base
                client = Client(base, timeout_s=60.0)
                paths = RunPaths(d, "open")
                orch = Orchestrator(cfg, client, HeuristicCounter(4.0), paths)
                s = orch.run_open_cell("open-hygiene", 4096, "growth", rate=20.0,
                                       window_s=1.0, min_requests=5)
                self.assertEqual(s["errors"], 0)
                self.assertEqual(s.get("jsonl_dropped", 0), 0)   # nothing wrote into a closed file
                self.assertEqual(s["sizing"], "unsized")          # probes are labelled, not padded
                with open(paths.cell_jsonl("open-hygiene", 0), encoding="utf-8") as f:
                    rows = [json.loads(ln) for ln in f if ln.strip()]
                self.assertEqual(len(rows), s["requests"])        # the drain landed every record
                self.assertTrue(all(r.get("sizing") == "unsized" for r in rows))
            finally:
                handle.stop()


class ContextHeadroomGuard(unittest.TestCase):
    """Non-blocking fix: sessions stop planning turns before a prompt would exceed the
    engine's context length (the fixed-128k cell fills the window on turn 0)."""

    def _orch(self, d: str, limit: int) -> Orchestrator:
        cfg = smoke_preset(BenchConfig())
        orch = Orchestrator(cfg, Client("http://127.0.0.1:1"), HeuristicCounter(4.0),
                            RunPaths(d, "ctx"))
        orch.context_limit = limit
        return orch

    def test_fits_logic(self):
        with tempfile.TemporaryDirectory() as d:
            orch = self._orch(d, 1000)
            big = [{"role": "user", "content": "x" * 40_000}]     # ~10k heuristic tokens
            self.assertFalse(orch._context_fits(big))
            self.assertTrue(orch._context_fits([{"role": "user", "content": "hi"}]))
            off = self._orch(d, 0)
            self.assertTrue(off._context_fits(big))               # guard off: nothing checked

    def test_guard_stops_sessions_before_oversized_turns(self):
        with tempfile.TemporaryDirectory() as d:
            handle, base = make_server(port=0, tok_delay_ms=0.0, prefill_ms_per_1k=0.0)
            try:
                cfg = smoke_preset(BenchConfig())
                cfg.base_url = base
                cfg.run.min_steady_requests = 10_000_000
                cfg.run.min_steady_s = 0.4
                cfg.run.warmup_requests = 0
                client = Client(base, timeout_s=60.0)
                paths = RunPaths(d, "ctx-guard")
                orch = Orchestrator(cfg, client, HeuristicCounter(4.0), paths)
                orch.context_limit = 8            # every prompt (even turn 0) exceeds this
                s = orch.run_closed_cell("ctx-4k-C1-closed", 4096, 1, "growth", 0)
                self.assertEqual(s["requests"], 0)               # no oversized turn was sent
                self.assertGreater(s.get("context_guard_stops"), 0)
            finally:
                handle.stop()


class RecordDegeneracyShape(unittest.TestCase):
    """Blocker 2 at the record level: a tool-call-only or reasoning-only response is
    model output, not an empty completion."""

    def _orch(self, d: str) -> Orchestrator:
        cfg = smoke_preset(BenchConfig())
        return Orchestrator(cfg, Client("http://127.0.0.1:1"), HeuristicCounter(4.0),
                            RunPaths(d, "rec"))

    def _rec(self, orch: Orchestrator, outcome: Outcome) -> dict:
        turn = wl.TurnSpec("reason", 400, "think step by step")
        return orch._record("c", 4096, 1, "growth", 0, 0, 0, turn, outcome, time.time(), None)

    def test_tool_call_only_not_flagged_empty(self):
        with tempfile.TemporaryDirectory() as d:
            orch = self._orch(d)
            outcome = Outcome(status="ok", finish_reason="tool_calls", completion_tokens=30,
                              tool_calls=[{"name": "report_status", "arguments": "{}"}])
            deg = self._rec(orch, outcome)["degeneracy"]
            self.assertFalse(deg["empty"])
            self.assertFalse(deg["premature_eos"])   # a tool call is complete in itself

    def test_truly_empty_still_flagged(self):
        with tempfile.TemporaryDirectory() as d:
            orch = self._orch(d)
            outcome = Outcome(status="ok", finish_reason="stop", completion_tokens=0)
            deg = self._rec(orch, outcome)["degeneracy"]
            self.assertTrue(deg["empty"])


class SseRefusalAccounting(unittest.TestCase):
    """The accounting end of the in-stream-SSE-error fix (owner GO e684, ms01 stage-1
    baseline 20261218-025730_v010-baseline-4k): a refusal the engine delivers as an
    in-stream error chunk (client status "error:503") must be counted as a refusal -
    never as a normal completion, never as degeneracy.empty, never as a wrong needle
    answer - while genuine empty completions still are."""

    OVERLOAD_MSG = "OVERLOADED vram floor (tier=4616MiB min=4795MiB need=100MiB)"

    def _orch(self, d: str, client=None) -> Orchestrator:
        cfg = smoke_preset(BenchConfig())
        return Orchestrator(cfg, client or Client("http://127.0.0.1:1"),
                            HeuristicCounter(4.0), RunPaths(d, "sse-refusal"))

    def _rec(self, orch: Orchestrator, outcome: Outcome, needle: str = "") -> dict:
        turn = wl.TurnSpec("reason", 400, "think step by step", needle=needle)
        return orch._record("c", 4096, 1, "growth", 0, 0, 0, turn, outcome, time.time(), None)

    def test_workload_lane_classification_refused_vs_empty_vs_ok(self):
        with tempfile.TemporaryDirectory() as d:
            orch = self._orch(d)
            refused = self._rec(orch, Outcome(status="error:503", error=self.OVERLOAD_MSG),
                                needle="INCAB12CDE")
            empty_ok = self._rec(orch, Outcome(status="ok", finish_reason="stop",
                                               completion_tokens=0))
            good = self._rec(orch, Outcome(status="ok", finish_reason="stop",
                                           completion_tokens=500, content="INCAB12CDE"),
                             needle="INCAB12CDE")
            wrong = self._rec(orch, Outcome(status="ok", finish_reason="stop",
                                            completion_tokens=500, content="no code here"),
                              needle="INCAB12CDE")
            # a refusal carries no degeneracy flag and no needle verdict: it is neither
            # an empty completion nor a wrong answer
            self.assertEqual(refused["status"], "error:503")
            self.assertNotIn("degeneracy", refused)
            self.assertNotIn("needle", refused)
            self.assertIsNone(refused["finish_reason"])
            # a genuinely empty completion is still flagged empty
            self.assertTrue(empty_ok["degeneracy"]["empty"])
            # needle verdicts exist only for delivered responses
            self.assertTrue(good["needle_ok"])
            self.assertFalse(wrong["needle_ok"])
            s = summarize([refused, empty_ok, good, wrong], {"cell": "c"})
            self.assertEqual(s["requests"], 4)
            self.assertEqual(s["requests_ok"], 3)            # refusals are not completions
            self.assertEqual(s["refusals"], 1)
            self.assertEqual(s["refusals_503"], 1)
            self.assertAlmostEqual(s["error_rate"], 0.25)    # refusals count toward it
            self.assertEqual(s["degeneracy"]["empty"], 1)    # only the genuine empty
            self.assertEqual(s["needle"]["checked"], 2)      # the refused needle: not judged
            self.assertEqual(s["needle"]["ok"], 1)
            self.assertAlmostEqual(s["needle"]["rate"], 0.5)
            self.assertEqual(s["finish_reasons"], {"?": 1, "stop": 3})  # not "empty"

    def test_canary_lanes_record_refusals_as_refusals(self):
        # a refused canary lane is a refusal recorded on the row, not a wrong answer:
        # pre-fix the row claimed status "ok" with empty content (indistinguishable
        # from a model that answered wrong).
        msg = self.OVERLOAD_MSG

        class RefusingClient:
            def chat(self, msgs, max_tokens, **kw):
                return Outcome(status="error:503", error=msg)

        with tempfile.TemporaryDirectory() as d:
            orch = self._orch(d, client=RefusingClient())
            res = orch.run_canary_battery([4096], c=1)
            rows = res[4096]["rows"]
            self.assertEqual(len(rows), 5)                   # needle + 4 QA canaries
            self.assertTrue(all(r["status"] == "error:503" for r in rows), rows)
            self.assertFalse(any(r["pass"] for r in rows))
            self.assertEqual(res[4096]["pass_rate"], 0.0)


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
                with open(paths.cell_jsonl("err-4k-C1-closed", 0), encoding="utf-8") as f:
                    rows = [json.loads(ln) for ln in f if ln.strip()]
                self.assertTrue(any(r["status"].startswith("error") for r in rows))
            finally:
                handle.stop()


if __name__ == "__main__":
    unittest.main()