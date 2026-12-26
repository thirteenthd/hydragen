"""v0.3.4 C5: a batch slot's BDONE line carries its own speculative draft counters.

The engine prints `BDONE` with nine fields when speculation is on and with the seven fields it printed
before, byte-identical, when it is off.  The wrapper reads the two new fields into the request's own
figures, so /metrics totals, the Monitor's Speculation row and the request `timings` see the drafts of a
multi-slot run beside the ones of a solo run.  100% offline: no engine build, no GPU.

    python -m unittest serve.test_bdone_draft_counters_v034 -v
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer,
    Service,
    StrataEngine,
    serve,
)

BDONE_SPEC_OFF = r'"BDONE %d %lld %s %.1f %.1f %.1f\n"'
BDONE_SPEC_ON = r'"BDONE %d %lld %s %.1f %.1f %.1f %lld %lld\n"'


class FakeBatchEngine:
    """Batch-style engine stub: one admission DONE per request, then that request's BDONE figures."""

    def __init__(self, tok: ByteTokenizer, *, context: int = 131072):
        self.tok = tok
        self.batch = 16
        self.max_context = context
        self.info = {"engine": "0.3.4", "context": context, "draft_mode": "hybrid", "spec_pilot": 1}
        self.last = {}
        self._next_done = None
        self._bdone_lines: list[str] = []
        self._parser = object.__new__(StrataEngine)

    def alive(self) -> bool:
        return True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self._parser.last = {}
        if self._next_done:
            self._parser._parse_done(self._next_done.format(pt=len(ids)))
        out = self.tok.encode("ok") + self.tok.encode("<|im_end|>", parse_special=True)
        try:
            for t in out[:max_new]:
                yield t
        finally:
            if self._bdone_lines:
                self._parser._apply_bdone(self._bdone_lines.pop(0).split())
            self.last = dict(self._parser.last)


class BdoneDraftCounterTests(unittest.TestCase):
    def _engine(self) -> StrataEngine:
        eng = object.__new__(StrataEngine)
        eng.last = {"reused": 512, "prompt_ms": 120.0, "prompt_read": 40}
        return eng

    def test_spec_off_bdone_keeps_the_seven_field_line_quiet(self):
        eng = self._engine()
        eng._apply_bdone("BDONE 3 50 stop 8500.0 2500.0 625.0".split())
        self.assertEqual(eng.last["decode_ms"], 8500.0)
        self.assertEqual((eng.last["active_decode_ms"], eng.last["fleet_decode_ms"]), (2500.0, 625.0))
        self.assertEqual(eng.last["generated"], 50)
        self.assertIsNone(eng.last.get("drafts_accepted"))
        self.assertIsNone(eng.last.get("drafts_offered"))

    def test_spec_on_bdone_reports_the_slots_draft_counters(self):
        eng = self._engine()
        eng.last["drafts_accepted"] = 0
        eng.last["drafts_offered"] = 0
        eng._apply_bdone("BDONE 3 50 stop 8500.0 2500.0 625.0 45 68".split())
        self.assertEqual(eng.last["drafts_accepted"], 45)
        self.assertEqual(eng.last["drafts_offered"], 68)
        self.assertEqual(eng.last["generated"], 50)
        self.assertEqual((eng.last["active_decode_ms"], eng.last["fleet_decode_ms"]), (2500.0, 625.0))
        self.assertEqual(eng.last["reused"], 512)

    def test_short_and_malformed_bdone_lines_do_not_raise(self):
        for line in ("BDONE", "BDONE 3", "BDONE 3 50 stop", "BDONE 3 50 stop notanumber",
                     "BDONE 3 50 stop 8500.0 2500.0 notanumber",
                     "BDONE 3 50 stop 8500.0 2500.0 625.0 45 notanumber"):
            eng = self._engine()
            eng._apply_bdone(line.split())
            self.assertEqual(eng.last, {"reused": 512, "prompt_ms": 120.0, "prompt_read": 40}, line)

    def test_nonfinite_bdone_line_is_read_like_any_other(self):
        eng = self._engine()
        eng._apply_bdone("BDONE 3 0 nonfinite 8500.0 2500.0 625.0 45 68".split())
        self.assertEqual(eng.last["finish"], "nonfinite")
        self.assertEqual((eng.last["drafts_accepted"], eng.last["drafts_offered"]), (45, 68))

    def test_the_engine_prints_both_line_shapes(self):
        src = (Path(__file__).resolve().parents[1] / "src" / "hydragen" / "hydragen_serve.cpp").read_text(
            encoding="utf-8")
        anchor = src.index("const double fleet_decode_ms =")
        region = src[anchor:anchor + 1000]
        self.assertIn(BDONE_SPEC_ON, region)
        self.assertIn(BDONE_SPEC_OFF, region)
        self.assertIn("E.draft_on", region)
        self.assertIn("r.df_taken, (long long) r.df_offered", region)

    def test_draft_counters_accumulate_in_totals_across_two_requests(self):
        tok = ByteTokenizer()
        engine = FakeBatchEngine(tok)
        engine._next_done = "DONE 1 {pt} 500 0 length 0 0 80 10 12 0 0 0 {pt}"
        engine._bdone_lines = [
            "BDONE 0 200 stop 10000.0 4000.0 1000.0 45 68",
            "BDONE 1 200 stop 10000.0 4000.0 1000.0 12 20",
        ]
        svc = Service(engine, tok, ChatTemplate(Path(__file__).with_name("chat_template.jinja")),
                      model_name="qwen3-test")
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            for _ in range(2):
                req = urllib.request.Request(base + "/v1/chat/completions",
                                             data=json.dumps({"model": "qwen3-test", "messages": [
                                                 {"role": "user", "content": "shared prefix context " * 8}],
                                                 "max_tokens": 16}).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=10) as r:
                    self.assertEqual(r.status, 200)
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                metrics = json.loads(r.read())
            totals = metrics["totals"]
            self.assertEqual(totals["requests"], 2)
            self.assertEqual(totals["drafts_accepted"], 45 + 12)
            self.assertEqual(totals["drafts_offered"], 68 + 20)
            rows = metrics["requests"]
            self.assertEqual(sorted(row["drafts_accepted"] for row in rows), [12, 45])
            self.assertEqual(sorted(row["drafts_offered"] for row in rows), [20, 68])
            self.assertEqual(svc.last_timings["draft_n"], 20)
            self.assertEqual(svc.last_timings["draft_n_accepted"], 12)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
