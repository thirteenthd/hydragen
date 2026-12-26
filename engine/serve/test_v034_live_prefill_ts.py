"""v0.3.4 C6c: live prefill throughput - the reading slot's rate reaches /metrics.

A PP line is the engine's liveness line; its fifth field is the rate over the cells it read fresh.  Both readers
take it, and an engine that prints four fields gets the same figure derived from the tokens it actually read over
the read time it reports.  The rate rides onto the reading batch slot, the slot view reports it, and the live
status says what the server is really doing: a server whose slots only read is reading, so its Prefill card carries
a number instead of an em dash.  100% offline: the Python fake engine of test_parallel behind the real
StrataEngine and Service, no GPU, no compilation.

    python -m unittest serve.test_v034_live_prefill_ts -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve import server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, Service, StrataEngine, serve
from serve.test_parallel import FAKE_BATCH

WEB_DIR = Path(__file__).resolve().parent

# The shipped fake engine prints a five-field PP line (position, prompt tokens, ms, fresh tokens/s).  The second
# arm prints four, the way an engine older than this change does: the reader has to derive the rate from them.
FAKE_BATCH_4FIELD = FAKE_BATCH.replace('print(f"PP {q} {len(ids)} 1 1", flush=True)',
                                       'print(f"PP {q} {len(ids)} 1", flush=True)')


class LivePrefillCase(unittest.TestCase):
    def start(self, src: str):
        # FAKE_BATCH predates the BCO / BCOK protocol: pin the pre-M6 arm, as test_parallel does.
        self._coalesce = server.COALESCE_PREFILL
        server.COALESCE_PREFILL = 0
        self.addCleanup(setattr, server, "COALESCE_PREFILL", self._coalesce)
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_strata.py"
        script.write_text(src, encoding="utf-8")
        real = server.subprocess.Popen
        with mock.patch.object(server.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine = StrataEngine("strata", ["--batch", "2"])
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(WEB_DIR / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        if getattr(self, "httpd", None):
            self.httpd.shutdown()
            self.httpd.server_close()
        if getattr(self, "engine", None):
            self.engine.unload()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def busy_slot(self, slot: int):
        """One slot held by a request that is not this one, so a new request has to read into another slot."""
        with self.engine.slot_cv:
            self.engine.slot_busy[slot] = True
            self.engine.slot_claims.add(slot)
        self.addCleanup(self._clear_slot, slot)

    def _clear_slot(self, slot: int):
        with self.engine.slot_cv:
            self.engine.slot_busy[slot] = False
            self.engine.slot_claims.discard(slot)
            self.engine.slot_live[slot] = None

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return json.loads(r.read().decode())

    def chat(self, text, max_tokens=16):
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "reasoning_effort": "none"}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())

    def watch_a_read(self):
        """Start the long-prompt request and keep taking /metrics while the engine reads it."""
        out, err = {}, []

        def go():
            try:
                out["res"] = self.chat("x" * 3000)
            except Exception as ex:                       # noqa: BLE001
                err.append(ex)

        t = threading.Thread(target=go, daemon=True)
        t.start()
        seen, t0 = [], time.time()
        while time.time() - t0 < 30:
            live = self.get("/metrics")["live"]
            seen.append(live)
            if any(x["state"] == "reading" and x.get("prefill_tok_s") for x in live.get("slots") or []):
                break
        t.join(30)
        self.assertEqual(err, [])
        self.assertEqual(out["res"]["choices"][0]["message"]["content"], "ok, done.")
        return seen

    def _reading_sample(self, seen):
        for live in seen:
            for slot in live.get("slots") or []:
                if slot["state"] == "reading" and slot.get("prefill_tok_s"):
                    return live, slot
        self.fail(f"no reading slot with a prefill rate was seen: {[x.get('slots') for x in seen[-3:]]}")

    def test_five_field_pp_line_reports_the_slot_rate(self):
        """The engine's own field 5 lands on the reading slot, its slot view and the live status."""
        self.start(FAKE_BATCH)
        self.busy_slot(0)
        live, slot = self._reading_sample(self.watch_a_read())
        self.assertEqual(slot["prefill_tok_s"], 1.0, slot)          # the fake reports 1 token/s in field 5
        self.assertGreater(slot["prompt_read"], 0, slot)
        self.assertEqual(live["state"], "reading", live)
        self.assertEqual(live["prefill_tok_s_mean"], 1.0, live)

    def test_four_field_pp_line_derives_the_rate(self):
        """An engine that prints four fields: the rate is the tokens read over the read time it reports."""
        self.start(FAKE_BATCH_4FIELD)
        self.busy_slot(0)
        live, slot = self._reading_sample(self.watch_a_read())
        self.assertEqual(slot["prefill_tok_s"], slot["prompt_read"] * 1000.0, slot)   # f[3] is 1 ms, nothing reused
        self.assertEqual(live["state"], "reading", live)
        self.assertEqual(live["prefill_tok_s_mean"], slot["prompt_read"] * 1000.0, live)

    def test_the_live_state_reads_the_slots(self):
        """Decoding anywhere is generating; nothing but reading everywhere is reading; nothing is idle."""
        self.start(FAKE_BATCH)
        now = time.time()
        reading = {"slot": 0, "request_id": None, "state": "reading", "prompt_tokens": 900, "prompt_read": 640,
                   "reused": 0, "prefill_tok_s": 1250.0, "generated": 0, "started": now - 2, "first_token": None}
        decoding = {"slot": 1, "request_id": None, "state": "decoding", "prompt_tokens": 900, "prompt_read": 900,
                    "reused": 0, "prefill_tok_s": 1250.0, "generated": 7, "started": now - 2, "first_token": now - 1}
        self.engine.slot_live[0], self.engine.slot_live[1] = reading, dict(decoding)
        view = self.engine.slots_view()
        self.assertEqual(view[0]["prefill_tok_s"], 1250.0, view)
        self.assertIsNone(view[1]["prefill_tok_s"], view)           # a decoding slot reports no reading rate
        self.assertEqual(self.svc.metrics()["live"]["state"], "generating")
        self.assertEqual(self.svc.metrics()["live"]["prefill_tok_s_mean"], 1250.0)
        self.engine.slot_live[1] = None
        live = self.svc.metrics()["live"]
        self.assertEqual(live["state"], "reading", live)
        self.assertEqual(live["prefill_tok_s_mean"], 1250.0, live)
        self.assertEqual(live["parallel"], 2)
        self.engine.slot_live[0] = None
        self.assertEqual(self.svc.metrics()["live"]["state"], "idle")

    def test_the_prefill_rate_sampler_follows_the_reading_slot(self):
        """The hardware/history sampler reports the reading slot's rate, and 0.0 while nothing reads."""
        self.start(FAKE_BATCH)
        now = time.time()
        self.engine.slot_live[0] = {"slot": 0, "request_id": None, "state": "reading", "prompt_tokens": 900,
                                    "prompt_read": 400, "reused": 0, "prefill_tok_s": 800.0, "generated": 0,
                                    "started": now - 1, "first_token": None}
        self.assertEqual(self.svc._prefill_tok_s_mean(), 800.0)
        self.engine.slot_live[0] = None
        self.svc.status["busy"] = False
        self.assertEqual(self.svc._prefill_tok_s_mean(), 0.0)


if __name__ == "__main__":
    unittest.main()
