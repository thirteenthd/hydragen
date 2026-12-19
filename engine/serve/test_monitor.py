"""Request inspection through HTTP; no native model or GPU is required."""
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, EngineDied, MockEngine, Service, serve


class ReloadableEngine(MockEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.running, self.unloaded = True, False

    def alive(self):
        return self.running

    def unload(self):
        self.running, self.unloaded = False, True

    def restart(self):
        self.running, self.unloaded = True, False


class MonitorOff(unittest.TestCase):
    """#332 is opt-in: by default no prompt or answer is kept, and the monitor's endpoints do not exist."""

    def test_off_by_default(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "Hello.", max_context=4096), tok,
                      ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            req = urllib.request.Request(base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"messages": [{"role": "user", "content": "secret"}]}).encode())
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(r.status, 200)
            self.assertEqual(len(svc.api_requests), 0)
            for path in ("/api/requests", "/api-monitor"):
                with self.assertRaises(urllib.error.HTTPError) as e:
                    urllib.request.urlopen(base + path, timeout=10)
                self.assertEqual(e.exception.code, 404, path)
                e.exception.close()
        finally:
            httpd.shutdown()
            httpd.server_close()


class Monitor(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = ReloadableEngine(self.tok, "Thought.</think>\nHello <script>alert(1)</script>.", max_context=16384)
        self.svc = Service(self.engine, self.tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.svc.api_monitor = True                       # opt-in ("api_monitor": true / --api-monitor)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            raw = response.read().decode()
            return response.status, json.loads(raw) if "application/json" in response.headers.get("Content-Type", "") else raw

    def chat(self, api="openai", **kwargs):
        # Anthropic thinks only when asked (#278): "thinking" there, reasoning_effort for OpenAI
        think = {"thinking": {"type": "enabled", "budget_tokens": 1024}} if api == "anthropic" else             {"reasoning_effort": "low"}
        return self.request("/v1/messages" if api == "anthropic" else "/v1/chat/completions",
                            {"messages": [{"role": "user", "content": "Say hello."}],
                             "max_tokens": 256, **think, **kwargs})

    def latest(self):
        summary = self.request("/api/requests")[1]["requests"][0]
        return self.request("/api/requests?id=" + summary["id"])[1]

    def test_output_and_reasoning_for_both_dialects_and_stream_modes(self):
        for api in ("openai", "anthropic"):
            for stream in (False, True):
                with self.subTest(api=api, stream=stream):
                    code, reply = self.chat(api, stream=stream)
                    self.assertEqual(code, 200)
                    record = self.latest()
                    self.assertEqual(record["state"], "completed")
                    self.assertEqual(record["http_status"], 200)
                    self.assertIn("Say hello.", record["input"])
                    self.assertIn("<script>alert(1)</script>", record["output"])
                    self.assertIn("Thought.", record["reasoning"])
                    self.assertGreater(record["usage"].get("completion_tokens", record["usage"].get("output_tokens", 0)), 0)
                    self.assertGreaterEqual(record["wallclock_s"], record["first_token_s"])
                    self.assertNotIn("_clock", record)
                    if not stream:
                        self.assertEqual(json.loads(record["response"]), reply)
                    else:
                        self.assertNotIn("response", record)

    def test_error_and_engine_death_are_not_successes(self):
        # a request the server refuses is an error record: the strict mode (fit_max_tokens off) refuses a max_tokens
        # that overshoots the context, the default shortens it (serve/test_server.py MaxTokens)
        self.svc.fit_max_tokens = False
        self.assertEqual(self.chat(max_tokens=20000)[0], 400)
        self.svc.fit_max_tokens = True
        self.assertEqual(self.latest()["state"], "error")
        for api in ("openai", "anthropic"):
            for stream in (False, True):
                with self.subTest(api=api, stream=stream), mock.patch.object(self.engine, "generate", side_effect=EngineDied("stopped")):
                    self.chat(api, stream=stream)
                    record = self.latest()
                    self.assertEqual(record["state"], "error")
                    self.assertIn("stopped", record["error"]["message"])
                    self.assertEqual(record["output"], "")
                    self.assertNotIn("timings", record)

    def test_history_is_authorized_and_does_not_capture_headers(self):
        self.svc.api_key = "secret"
        auth = {"Authorization": "Bearer secret"}
        self.assertEqual(self.request("/api/requests")[0], 401)
        self.assertEqual(self.request("/api/requests?id=missing")[0], 401)
        self.assertEqual(len(self.svc.api_requests), 0)
        self.assertEqual(self.request("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}, auth)[0], 200)
        summary = self.request("/api/requests", headers=auth)[1]["requests"][0]
        self.assertNotIn("input", summary)
        self.assertNotIn("output", summary)
        self.assertEqual(self.request("/api/requests?id=" + summary["id"])[0], 401)
        detail = self.request("/api/requests?id=" + summary["id"], headers=auth)[1]
        self.assertNotIn("secret", json.dumps(detail))

    def test_capture_is_bounded_and_eviction_returns_404(self):
        huge = "x" * 262200
        first = self.svc.begin_request("/v1/chat/completions", {"messages": [{"content": huge}]})
        self.assertEqual(len(first["input"]), 262144)
        self.assertTrue(first["input_truncated"])
        for _ in range(100):
            self.svc.begin_request("/v1/chat/completions", {"messages": []})
        self.assertEqual(len(self.request("/api/requests")[1]["requests"]), 100)
        self.assertEqual(self.request("/api/requests?id=" + first["id"])[0], 404)
        # Exercise output capture without making a mock engine emit 262K tokens.
        handler = object.__new__(self.httpd.RequestHandlerClass)
        handler.record = self.svc.api_requests[-1]
        chunk = {"choices": [{"delta": {"content": huge, "reasoning_content": huge}}]}
        list(handler._capture((item for item in [chunk]), "openai"))
        for field in ("output", "reasoning"):
            self.assertEqual(len(handler.record[field]), 262144)
            self.assertTrue(handler.record[field + "_truncated"])

    def test_queue_wait_and_loading_are_attributed_separately(self):
        self.engine.unload()
        entered, release = threading.Event(), threading.Event()
        original = self.engine.restart
        def restart():
            entered.set()
            self.assertTrue(release.wait(5))
            original()
        with mock.patch.object(self.engine, "restart", side_effect=restart), ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.chat)
            self.assertTrue(entered.wait(5))
            second = pool.submit(self.chat)
            deadline = time.monotonic() + 5
            while len(self.svc.api_requests) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(len(self.svc.api_requests), 2)
            history = self.request("/api/requests")[1]
            self.assertEqual({r["state"] for r in history["requests"]}, {"queued", "loading"})
            self.assertFalse(history["loaded"])
            self.assertTrue(history["auto_load"])
            time.sleep(0.03)
            release.set()
            self.assertEqual(first.result()[0], 200)
            self.assertEqual(second.result()[0], 200)
        records = list(self.svc.api_requests)
        self.assertGreater(records[0]["load_s"], 0.02)
        self.assertGreater(records[1]["queue_s"], 0.02)
        self.assertLess(records[1]["load_s"], records[0]["load_s"])
        self.assertTrue(all(r["state"] == "completed" for r in records))

    def test_page_and_relative_assets_are_served(self):
        code, html = self.request("/api-monitor")
        self.assertEqual(code, 200)
        self.assertIn('src="/web/monitor.js"', html)
        code, script = self.request("/web/monitor.js")
        self.assertEqual(code, 200)
        self.assertIn("textContent", script)
        self.assertNotIn("innerHTML", script)
        self.assertEqual(self.request("/web/../server.py")[0], 404)


class ConversationCacheCard(unittest.TestCase):
    """#596: /metrics' "conversation_cache": the parked conversations from the engine's log lines, the budget and
    slots from its INFO line, and how much of the prompts the cache gave back."""

    PARK = ("strata serve: conversation cache: parked 5000 tokens in 12.0 ms; parked=1 bytes=104857600 evictions=0 "
            "snapshot_bytes=104857600 reused_kv_bytes=0\n")
    RESTORE = "strata serve: conversation cache: restored 4000 tokens (exact) in 30.0 ms; parked=2 bytes=209715200\n"

    def test_the_log(self):
        from serve.server import ConvCacheLog
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_text("an earlier run\n" + self.PARK, encoding="utf-8")
            start = log.stat().st_size                 # this run starts here: the earlier run's park is not counted
            c = ConvCacheLog()
            self.assertEqual(c.poll(str(log), start)["parked"], 0)
            with open(log, "a", encoding="utf-8") as f:
                f.write("strata serve: something else\n" + self.PARK + self.RESTORE + "strata serve: conversation ca")
            st = c.poll(str(log), start)
            self.assertEqual((st["parked"], st["bytes"], st["parks"], st["restores"]), (2, 209715200, 1, 1))
            self.assertEqual((st["last_event"], st["last_tokens"]), ("restored", 4000))
            with open(log, "a", encoding="utf-8") as f:   # the cut line is read once it is whole
                f.write("che: dropped 1 superseded copy of this conversation; parked=1\n")
            self.assertEqual(c.poll(str(log), start)["parked"], 1)
            self.assertEqual(c.poll(str(log), log.stat().st_size)["parked"], 0)   # the engine started again
            self.assertEqual(c.poll(None, None)["parked"], 0)

    def test_metrics(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "Thought.</think>\nHello.", max_context=4096)
        engine.info = {"conversation_cache_mib": 8192, "conversation_cache_slots": 4}
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                c = json.loads(r.read())["conversation_cache"]
            self.assertEqual((c["enabled"], c["budget_mib"], c["slots"], c["parked"], c["requests"]),
                             (True, 8192, 4, 0, 0))
            req = urllib.request.Request(base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode())
            with urllib.request.urlopen(req, timeout=10) as r:
                r.read()
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                c = json.loads(r.read())["conversation_cache"]
            self.assertEqual(c["requests"], 1)
            self.assertGreater(c["last_prompt"], 0)
            engine.info = {}
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                self.assertFalse(json.loads(r.read())["conversation_cache"]["enabled"])   # off: the reuse lines only
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_the_card_is_on_the_page(self):
        web = Path(__file__).parent / "web"
        html, js = (web / "index.html").read_text(encoding="utf-8"), (web / "app.js").read_text(encoding="utf-8")
        for el in ("cc-card", "cc-slots-text", "cc-mem-text", "cc-facts", "cc-note"):
            self.assertIn(f'id="{el}"', html)
            self.assertIn(f'"{el}"', js)


class M6Telemetry(unittest.TestCase):
    """M6 (§436) 4: the five census blocks, the v2 lines in the two cache cards, the batch_auto view and the
    v0.1.0 rebrand - parser level here, render level in test_prometheus, markup level right here."""

    CENSUS = (
        "v2 serve basinkv: on=1 host_mib=2048 hot_tok=16384 spill_after=24576 streams_spilled=3 "
        "pages_spilled=41 bytes_d2h_mib=12.5 peak_vram_kv_mib=3010 pre_kv_mib=2890 pool_kv_mib=2048 "
        "peak_host_kv_mib=1900 ckpt_refused=0 copy_fails=0 slots_live=2 leaks=0\n"
        "v2 serve pingpong: on=1 min_t=4 windows=9 capture_serial=2 hookb_vram_mib=640\n"
        "v2 serve coalesce: bco_cmds 17 bco_adopted_full 11 coprefill_dedup_tokens 4096 "
        "coalesce_passes 6 coalesce_segs 23 coalesce_rows 44\n"
        "v2 serve admit: refused_sla 2 refused_vram 1 dec_ewma_ms 41.25 refused_bulk 3\n"
        "v2 serve host_experts: mode=arena pin_budget_mib=0 pinned_mib=0 complement_pinned=0 gguf_mode=0 "
        "ram_reads=0 file_reads=9 file_read_mib=112.0 peak_rss_mib=18000 rss_anon_mib=17500 rss_file_mib=300 "
        "vm_lck_mib=0 pages_released_mib=0\n"
        "v2 serve state_io arm: on=1 host_mib=2048 disk=0 park_min_tokens=1024\n"
        "v2 serve state_io: on=1 host_mib=2048 disk=1 ck_async_saves=4 spills_host=2 spills_disk=1 "
        "restores_host=1 restores_disk=1 pages_spilled=7 disk_write_mib=12.0 disk_read_mib=6.0\n")

    def test_census_blocks(self):
        from serve.server import V2CensusLog
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "v2.log"
            log.write_text("an earlier run\n", encoding="utf-8")
            start = log.stat().st_size
            c = V2CensusLog()
            self.assertEqual(c.poll(str(log), start), {})
            with open(log, "a", encoding="utf-8") as f:
                f.write(self.CENSUS)
            st = c.poll(str(log), start)
            self.assertEqual(set(st), {"basinkv", "pingpong", "coalesce", "admit", "host_experts", "state_io"})
            self.assertEqual(st["basinkv"]["pages_spilled"], 41)          # numbers arrive typed
            self.assertEqual(st["basinkv"]["on"], 1)
            self.assertEqual(st["pingpong"]["min_t"], 4)
            self.assertEqual(st["coalesce"]["bco_cmds"], 17)              # space-separated census too
            self.assertEqual(st["admit"]["dec_ewma_ms"], 41.25)
            self.assertEqual(st["host_experts"]["mode"], "arena")         # strings stay strings
            self.assertEqual(st["state_io"]["restores_disk"], 1)          # the census line supersedes the arm line
            self.assertEqual(c.poll(str(log), log.stat().st_size), {})    # a new engine start: census starts empty

    def test_cache_cards_read_the_v2_lines_too(self):
        from serve.server import ConvCacheLog, ParkDiskLog
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "v2.log"
            log.write_text("", encoding="utf-8")
            start = 0
            with open(log, "a", encoding="utf-8") as f:
                f.write("v2 serve prefix cache: on hits 7 cells 5120 saves 9 evicts 2 entries 4 "
                        "pressure_flushes 0 pinned_kv_tokens 3000\n")
                f.write("v2 serve state_io: on=1 host_mib=2048 disk=1 ck_async_saves=4 spills_host=2 "
                        "spills_disk=1 restores_host=1 restores_disk=1 pages_spilled=7 disk_write_mib=12.0 "
                        "disk_read_mib=6.0\n")
            cc = ConvCacheLog().poll(str(log), start)
            self.assertEqual((cc["parked"], cc["parks"], cc["restores"], cc["evictions"]), (4, 9, 7, 2))
            pd = ParkDiskLog().poll(str(log), start)
            self.assertTrue(pd["enabled"])
            self.assertEqual((pd["spills"], pd["restores"]), (1, 1))      # the disk arm's counters
            self.assertGreater(pd["bytes"], 0)

    def test_the_blocks_are_on_the_pages(self):
        web = Path(__file__).parent / "web"
        html, js = (web / "index.html").read_text(encoding="utf-8"), (web / "app.js").read_text(encoding="utf-8")
        for el in ("hg-grid", "hg-basinkv-card", "hg-pingpong-card", "hg-coalesce-card", "hg-host_experts-card",
                   "hg-admit-card"):
            self.assertIn(f'id="{el}"', html)
        self.assertIn("renderHydraGen", js)
        self.assertIn("m.hydragen", js)
        mhtml, mjs = (web / "monitor.html").read_text(encoding="utf-8"), (web / "monitor.js").read_text(encoding="utf-8")
        for el in ("engine-panel", "engine-version", "engine-posture", "engine-facts"):
            self.assertIn(f'id="{el}"', mhtml)
        self.assertIn("renderEngine", mjs)
        self.assertIn("/metrics", mjs)
        self.assertIn("batch_auto", mjs)                                  # the dynamic slot view
        # 4a: the rebrand - no bare "Strata" brand left on the monitor surfaces
        self.assertIn("HydraGen API Monitor", mhtml)
        self.assertIn('class="brand">HydraGen', mhtml)
        self.assertNotIn("Strata <span>Local inference", mhtml)


class TheRenamedServeBanners(unittest.TestCase):
    """§487 M7-C (Card 1.5): the serve binary is `hydragen_serve` and its banners dropped the "v2" - "hydragen serve
    basinkv:", "hydragen serve prefix cache:", "hydragen serve state_io:".  The cards read BOTH spellings, so a log
    written by a v0.1.1 engine and one written by the renamed engine feed the same monitor."""

    OLD = M6Telemetry.CENSUS
    NEW = M6Telemetry.CENSUS.replace("v2 serve ", "hydragen serve ")

    def test_the_new_spelling_feeds_the_same_census_blocks(self):
        from serve.server import V2CensusLog
        import tempfile
        for spelling, tag in ((self.NEW, "hydragen serve"), (self.OLD, "v2 serve")):
            with self.subTest(banners=tag):
                with tempfile.TemporaryDirectory() as d:
                    log = Path(d) / "serve.log"
                    log.write_text("", encoding="utf-8")
                    log.write_text(spelling, encoding="utf-8")
                    st = V2CensusLog().poll(str(log), 0)
                    self.assertEqual(set(st), {"basinkv", "pingpong", "coalesce", "admit", "host_experts",
                                               "state_io"}, tag)
                    self.assertEqual(st["admit"]["refused_sla"], 2, tag)          # the SLA gate's counter, on the card
                    self.assertEqual(st["state_io"]["restores_disk"], 1, tag)

    def test_the_new_spelling_feeds_the_two_cache_cards(self):
        from serve.server import ConvCacheLog, ParkDiskLog
        import tempfile
        for spelling, tag in (("hydragen serve ", "hydragen serve"), ("v2 serve ", "v2 serve")):
            with self.subTest(banners=tag):
                with tempfile.TemporaryDirectory() as d:
                    log = Path(d) / "serve.log"
                    log.write_text("", encoding="utf-8")
                    with open(log, "a", encoding="utf-8") as f:
                        f.write(f"{spelling}prefix cache: on hits 7 cells 5120 saves 9 evicts 2 entries 4 "
                                "pressure_flushes 0 pinned_kv_tokens 3000\n")
                        f.write(f"{spelling}state_io: on=1 host_mib=2048 disk=1 ck_async_saves=4 spills_host=2 "
                                "spills_disk=1 restores_host=1 restores_disk=1 pages_spilled=7 disk_write_mib=12.0 "
                                "disk_read_mib=6.0\n")
                    cc = ConvCacheLog().poll(str(log), 0)
                    self.assertEqual((cc["parked"], cc["parks"], cc["restores"], cc["evictions"]), (4, 9, 7, 2), tag)
                    pd = ParkDiskLog().poll(str(log), 0)
                    self.assertTrue(pd["enabled"], tag)
                    self.assertEqual((pd["spills"], pd["restores"]), (1, 1), tag)

    def test_the_engine_writes_the_new_spelling(self):
        """static reading of the renamed TU: the lines the cards parse carry the new prefix (and the TU no longer
        carries the old one, so a scraper that dropped it would not be papering over a half-done rename)."""
        src = (Path(__file__).resolve().parents[1] / "src" / "hydragen" / "hydragen_serve.cpp").read_text(
            encoding="utf-8", errors="replace")
        for line in ('"hydragen serve basinkv: ', '"hydragen serve pingpong: ', '"hydragen serve coalesce: bco_cmds ',
                     '"hydragen serve admit: ', '"hydragen serve host_experts: ', '"hydragen serve state_io: ',
                     '"hydragen serve prefix cache: '):
            self.assertIn(line, src, line)
        self.assertNotIn('"v2 serve ', src)


if __name__ == "__main__":
    unittest.main()
