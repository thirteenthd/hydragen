"""v0.2.1 regression tests for F1 (BGEN reused accounting), F2 (/v1/models context_length),
and F3 (BDONE pure active_decode_ms / fleet_decode_ms / bulk_pause_ms separation).

    python -m unittest serve.test_v021_fixes -v
"""
import json
import os
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve import hg_env
from serve.frontend import ChatTemplate
from serve.server import (
    ByteTokenizer,
    Service,
    StrataEngine,
    add_carry,
    carry_leg,
    request_stats,
    serve,
)


class FakeBatchEngine:
    """Minimal batch-style engine stub emitting BGEN admission DONE + BDONE figures."""

    def __init__(self, tok: ByteTokenizer, *, context: int = 131072):
        self.tok = tok
        self.batch = 16
        self.max_context = context
        self.info = {"engine": "0.2.0", "context": context}
        self.last = {}
        self._next_done = None
        self._next_bdone = None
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
            if self._next_bdone:
                self._parser._apply_bdone(self._next_bdone.split())
            self.last = dict(self._parser.last)


class V021FixesTest(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = FakeBatchEngine(self.tok, context=131072)
        self.svc = Service(
            self.engine,
            self.tok,
            ChatTemplate(Path(__file__).with_name("chat_template.jinja")),
            model_name="qwen3-test",
        )
        self.svc.aliases = ["qwen3-alias"]
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def _get_json(self, path: str):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return r.status, json.loads(r.read().decode())

    def _post_json(self, path: str, body: dict):
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode())

    # ---- F1: BGEN admission DONE preserves reused -> cached_tokens & totals["reused"]
    def test_f1_bgen_warm_admission_reports_cached_tokens_and_accurate_prefill_rate(self):
        # Simulate BGEN admission DONE with warm prefix reuse (field 8 = 80), 500 ms prompt_ms,
        # followed by BDONE carrying 200 generated tokens in 10000 ms wall / 4000 ms active / 1000 ms fleet.
        prompt_text = "shared prefix context " * 8
        self.engine._next_done = "DONE 1 {pt} 500 0 length 0 0 80 10 12 0 0 0 {pt}"
        self.engine._next_bdone = "BDONE 0 200 stop 10000.0 4000.0 1000.0"

        code, body = self._post_json(
            "/v1/chat/completions",
            {"model": "qwen3-test", "messages": [{"role": "user", "content": prompt_text}], "max_tokens": 16},
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["usage"]["prompt_tokens_details"]["cached_tokens"], 80)

        code, metrics = self._get_json("/metrics")
        self.assertEqual(code, 200)
        totals = metrics["totals"]
        self.assertEqual(totals["reused"], 80)
        self.assertEqual(totals["prompt_ms"], 500.0)
        # Newly prefilled tokens = prompt_tokens - reused (strictly less than total prompt_tokens)
        new_prefilled = totals["prompt_tokens"] - totals["reused"]
        self.assertGreater(new_prefilled, 0)
        self.assertLess(new_prefilled, totals["prompt_tokens"])

        # F3 totals propagated cleanly from BDONE
        self.assertEqual(totals["decode_ms"], 10000.0)
        self.assertEqual(totals["active_decode_ms"], 4000.0)
        self.assertEqual(totals["fleet_decode_ms"], 1000.0)
        self.assertEqual(totals["bulk_pause_ms"], 6000.0)

        row = metrics["requests"][0]
        self.assertEqual(row["reused"], 80)
        self.assertEqual(row["decode_ms"], 10000.0)
        self.assertEqual(row["active_decode_ms"], 4000.0)
        self.assertEqual(row["fleet_decode_ms"], 1000.0)
        self.assertEqual(row["bulk_pause_ms"], 6000.0)

    # ---- F2: /v1/models exposes top-level context_length alongside meta.n_ctx (and on aliases)
    def test_f2_v1_models_exposes_top_level_context_length(self):
        code, body = self._get_json("/v1/models")
        self.assertEqual(code, 200)
        self.assertEqual(len(body["data"]), 2)
        for entry in body["data"]:
            self.assertEqual(entry["context_length"], 131072)
            self.assertEqual(entry["meta"]["n_ctx"], 131072)

    # ---- F3: BDONE backwards compatibility (5-field legacy vs 6-field vs 7-field) + carry/stats
    def test_f3_bdone_protocol_backwards_compat_and_carry(self):
        eng = object.__new__(StrataEngine)
        eng.last = {"reused": 512, "prompt_ms": 120.0}

        # Legacy 5-field BDONE (v0.2.0 engine): active & fleet default to decode_ms, pause = 0
        eng._apply_bdone("BDONE 0 50 stop 2500.0".split())
        self.assertEqual(eng.last["reused"], 512)
        self.assertEqual(eng.last["decode_ms"], 2500.0)
        self.assertEqual(eng.last["active_decode_ms"], 2500.0)
        self.assertEqual(eng.last["fleet_decode_ms"], 2500.0)
        self.assertEqual(eng.last["bulk_pause_ms"], 0.0)

        # 6-field BDONE: active_decode_ms present, fleet defaults to active
        eng._apply_bdone("BDONE 0 50 stop 8500.0 2500.0".split())
        self.assertEqual(eng.last["active_decode_ms"], 2500.0)
        self.assertEqual(eng.last["fleet_decode_ms"], 2500.0)
        self.assertEqual(eng.last["bulk_pause_ms"], 6000.0)

        # 7-field BDONE: active + fleet both parsed, preserved across carry_leg/add_carry
        eng._apply_bdone("BDONE 0 50 cancel 8500.0 2500.0 625.0".split())
        carry = {}
        carry_leg(carry, eng.last)
        total = add_carry(carry, {"generated": 10, "decode_ms": 200.0, "prompt_ms": 5.0, "finish": "stop"})
        self.assertEqual(total["generated"], 60)
        self.assertAlmostEqual(total["decode_ms"], 8700.0)
        self.assertAlmostEqual(total["active_decode_ms"], 2700.0)
        self.assertAlmostEqual(total["fleet_decode_ms"], 825.0)
        self.assertAlmostEqual(total["bulk_pause_ms"], 6000.0)

        # request_stats sums active/fleet/pause across multi-segment continuations
        combined = request_stats([
            {"reused": 400, "prompt_ms": 100.0, "decode_ms": 5000.0, "active_decode_ms": 2000.0,
             "fleet_decode_ms": 500.0, "bulk_pause_ms": 3000.0, "generated": 40},
            {"reused": 440, "prompt_ms": 10.0, "decode_ms": 300.0, "generated": 10},
        ])
        self.assertEqual(combined["reused"], 400)
        self.assertAlmostEqual(combined["active_decode_ms"], 2300.0)
        self.assertAlmostEqual(combined["fleet_decode_ms"], 800.0)
        self.assertAlmostEqual(combined["bulk_pause_ms"], 3000.0)

    # ---- F4b: server.py:_coalesce pair coalescing & delta-token pricing behind default-OFF HG_V021_C4_COALESCE
    def test_f4b_c4_coalesce_delta_pricing_and_pair_bco(self):
        def make_eng(hist_a, hist_b, follow_prompt):
            eng = object.__new__(StrataEngine)
            eng.slot_cv = threading.Condition()
            eng.slot_order = [0, 1, 2, 3]
            eng.slot_busy = [False, False, True, False]
            eng.slot_claims = {2}
            eng.slot_held = [list(hist_a), list(hist_b), [1, 2, 3], []]
            eng.slot_used = [0.0, 0.0, 0.0, 0.0]
            eng.slot_gs = 0
            eng.arrivals = []
            eng.engine_full = False
            eng.full_q = []
            follow_cancel = threading.Event()
            eng.wait_lens = [[len(follow_prompt), time.monotonic(), True, follow_prompt, follow_cancel]]
            sent = []
            eng._send = sent.append
            return eng, follow_cancel, sent

        # Two 32K-history multi-turn prompts each adding 3,000 fresh delta tokens (total 35,768 > COALESCE_TOKENS=16384)
        hist_a = [100 + (i % 97) for i in range(32768)]
        hist_b = [200 + (i % 89) for i in range(32768)]
        lead_prompt = hist_a + [5000 + i for i in range(3000)]
        follow_prompt = hist_b + [9000 + i for i in range(3000)]
        lead_cancel = threading.Event()

        # (a) Default OFF (unset / "0"): does NOT coalesce (both min_reqs=3 and full len > 16384 block it)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HG_V021_C4_COALESCE", None)
            self.assertFalse(hg_env.v021_c4_coalesce())
            eng, fc, sent = make_eng(hist_a, hist_b, follow_prompt)
            eng._coalesce(lead_cancel, lead_prompt)
            self.assertEqual(sent, [])
            self.assertIsNone(getattr(fc, "_strata_preslot", None))

        with mock.patch.dict(os.environ, {"HG_V021_C4_COALESCE": "0"}, clear=False):
            self.assertFalse(hg_env.v021_c4_coalesce())
            eng, fc, sent = make_eng(hist_a, hist_b, follow_prompt)
            eng._coalesce(lead_cancel, lead_prompt)
            self.assertEqual(sent, [])

        # (b) Armed (HG_V021_C4_COALESCE=1): pairs the two 32K-history / 3K-delta turns into BCO + BGEN
        with mock.patch.dict(os.environ, {"HG_V021_C4_COALESCE": "1", "HG_V021_C4_WAIT_MS": "0"}, clear=False):
            self.assertTrue(hg_env.v021_c4_coalesce())
            eng, fc, sent = make_eng(hist_a, hist_b, follow_prompt)
            eng._coalesce(lead_cancel, lead_prompt)
            self.assertEqual(len(sent), 1)
            self.assertTrue(sent[0].startswith("BCO 1 "), sent[0][:32])
            self.assertEqual(getattr(fc, "_strata_preslot", None), 1)
            self.assertTrue(getattr(fc, "_strata_co", False))

        # (c) Armed on cold prompts whose uncached deltas genuinely exceed COALESCE_TOKENS (12K + 12K > 16384): no BCO
        cold_lead = [10 + i for i in range(12000)]
        cold_follow = [50000 + i for i in range(12000)]
        with mock.patch.dict(os.environ, {"HG_V021_C4_COALESCE": "1", "HG_V021_C4_WAIT_MS": "0"}, clear=False):
            eng, fc, sent = make_eng([], [], cold_follow)
            eng._coalesce(lead_cancel, cold_lead)
            self.assertEqual(sent, [])
            self.assertIsNone(getattr(fc, "_strata_preslot", None))


if __name__ == "__main__":
    unittest.main()
