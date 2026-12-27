"""v0.3.5 Lane 5 (V4c): the Monitor's solo-slot attribution, and the truthful disk-park bar.

The solo path (#465: GEN, no batch slot claimed) had no tile in /metrics at all: a request reading a long
prompt alone showed an empty slot list, and `outside_slots` counted it as a request outside the engine (card
A1 gives it slot 0's tile, with the admission's ten keys and the same reading -> decoding flip).  The park-disk
bar reported max(the engine's cumulative disk_write_mib, the bytes scanned from the park directory), so a tier
that had swept or dropped what it wrote still showed the whole run's writes on the bar (card A2: the scan is
the bar, and the writes ride beside it as written_bytes).

Everything here is offline: a Python script speaking the engine's GEN / PP / T / DONE / ERR lines runs behind
the real StrataEngine (the harness of test_parallel.py), and the disk fixtures are temporary directories.  No
GPU, no build, no network.

    python -m unittest serve.test_v035_monitor_solo_and_ostree -v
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer,
    EngineDied,
    EngineNonFinite,
    EngineOverloaded,
    ParkDiskLog,
    QueueWaitExpired,
    Service,
    StrataEngine,
    serve,
)

# The fake engine: it reads the prompt one CH-token chunk at a time (a PP line each, --slow-read seconds apart,
# which is what puts the read under _control's half-second of quiet), then streams T lines and a DONE.  A prompt
# carrying NFSOLO ends its GEN with a non-finite DONE, OVERLOAD answers the GEN with ERR OVERLOADED, and DIE
# ends the process mid-read.  Every reply is the bytes of "ok, done." then <|im_end|> (ByteTokenizer: 257).
FAKE_SOLO = r'''import queue, sys, threading, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1]) if "--batch" in args else 0
SLOW = float(args[args.index("--slow-read") + 1]) if "--slow-read" in args else 0.0
CH, STEP = 32, 0.08
lines, stop = queue.Queue(), threading.Event()
def reader():
    for l in sys.stdin:
        l = l.strip()
        if l == "STOP":
            stop.set()
        else:
            lines.put(l)
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()
print(f"INFO engine=0.3.5 batch_slots={slots}", flush=True)
print("READY 4096 stop", flush=True)
REPLY = list(b"ok, done.") + [257]
while True:
    line = lines.get()
    if line is None or line == "QUIT":
        break
    if not line.startswith("GEN "):
        continue                      # BYIELD / BSTOP: this fake never hands a read over
    f = line.split()
    max_new = int(f[1])
    ids = [int(x) for x in f[-1].split(",")]
    pb = bytes(x & 255 for x in ids)
    aborted = False
    for q in range(CH, len(ids) - 1, CH):
        if b"DIE" in pb and q >= 2 * CH:
            sys.exit(1)               # gone mid-read: the serve side reads EOF
        if b"OVERLOAD" in pb and q >= 2 * CH:
            print("ERR OVERLOADED the interactive-SLA guard refuses this request", flush=True)
            aborted = True
            break
        if b"NFSOLO" in pb and q >= 2 * CH:
            print(f"DONE 0 {len(ids)} 5.0 0.0 nonfinite 0 0 0", flush=True)
            aborted = True
            break
        time.sleep(SLOW)
        print(f"PP {q} {len(ids)} 1 1", flush=True)
        held = []
        while True:
            try:
                l2 = lines.get_nowait()
            except queue.Empty:
                break
            if l2 is None:
                sys.exit(0)
            if l2 == "STOP":
                stop.set()
            else:
                held.append(l2)
        for l2 in held:
            lines.put(l2)
        if stop.is_set():
            aborted = True
            break
    if aborted:
        continue
    out = 0
    for t in REPLY[:max_new]:
        if stop.is_set():
            break
        print(f"T {t}", flush=True)
        out += 1
        time.sleep(STEP)
    fin = "stop" if out and REPLY[out - 1] == 257 else ("cancel" if stop.is_set() else "length")
    print(f"DONE {out} {len(ids)} 5.0 {out * STEP * 1000:.1f} {fin} 0 0 0", flush=True)
'''

# The ten keys the batch admission's tile has (server.py, the BGEN path): the solo tile must be the same shape.
TILE_KEYS = {"slot", "request_id", "state", "prompt_tokens", "prompt_read", "reused",
             "prefill_tok_s", "generated", "started", "first_token"}

LONG_PROMPT = "LONGREAD " + "a" * 400           # 12 chunks of 32 tokens: a read long enough to watch


class FakeEngineCase(unittest.TestCase):
    """The real StrataEngine over the fake engine; --slow-read spaces its PP lines past _control's half second."""

    def start(self, slots=2, slow=0.0):
        # a case may start more than one engine (subTests): the one before it goes first
        if getattr(self, "engine", None) is not None:
            self.engine.unload()
            self.engine = None
        if getattr(self, "tmp", None) is not None:
            self.tmp.cleanup()
        import serve.server as server
        # COALESCE_PREFILL is 4 by default and the BCO/BCOK protocol is not in this fake (it answers one GEN per
        # request), so the harness pins the plain arm, as test_parallel.py's does.
        self._coalesce = server.COALESCE_PREFILL
        server.COALESCE_PREFILL = 0
        self.addCleanup(setattr, server, "COALESCE_PREFILL", self._coalesce)
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_solo.py"
        script.write_text(FAKE_SOLO, encoding="utf-8")
        real = server.subprocess.Popen
        args = ["--batch", str(slots), "--slow-read", str(slow)]
        with mock.patch.object(server.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine = StrataEngine("strata", args)
        self.tok = ByteTokenizer()
        self.httpd = None

    def tearDown(self):
        if getattr(self, "httpd", None):
            self.httpd.shutdown()
            self.httpd.server_close()
        if getattr(self, "engine", None):
            self.engine.unload()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def run_leg(self, prompt, max_new=24, cancel=None):
        """The solo leg on its own consumer thread, which is what the HTTP layer is for a real request."""
        self.tokens, self.error, self.done = [], None, threading.Event()
        cancel = cancel if cancel is not None else threading.Event()
        ids = self.tok.encode(prompt)

        def go():
            try:
                for x in self.engine.generate_batched(ids, max_new, {}, cancel):
                    if x is not None:
                        self.tokens.append(x)
            except Exception as exc:  # noqa: BLE001 - the test reads the error back off self.error
                self.error = exc
            finally:
                self.done.set()

        self.ids = ids
        threading.Thread(target=go, daemon=True).start()
        return cancel

    def tile(self):
        """slot 0 as /metrics shows it, plus the tile's own first_token (the view does not print it).  A leg that
        ended between the two reads gives a consistent pair: the view with no live tile."""
        live = self.engine.slot_live[0]
        if live is None:
            return next(x for x in self.engine.slots_view() if x["slot"] == 0), None
        snapshot = dict(live)
        view = next(x for x in self.engine.slots_view() if x["slot"] == 0)
        if self.engine.slot_live[0] is not live:
            return view, None
        return view, snapshot

    def wait_for(self, fn, timeout=25.0):
        """Poll `fn` (another thread is consuming the leg) until it answers something true."""
        end = time.time() + timeout
        while time.time() < end:
            got = fn()
            if got:
                return got
            time.sleep(0.02)
        return None

    def wait_done(self, timeout=25.0) -> bool:
        return self.done.wait(timeout)


class SoloSlotTileTests(FakeEngineCase):
    """A1: the leg on the solo path (no slot claimed) is a request the Monitor can see."""

    def test_a_solo_read_gets_slot_zeros_tile_with_the_admissions_keys(self):
        self.start(slow=0.6)
        self.run_leg(LONG_PROMPT)
        got = self.wait_for(lambda: next((t for t in [self.tile()]
                                          if t[0]["state"] != "idle" and t[1] is not None), None))
        self.assertIsNotNone(got, "the solo read left no tile in the slot view")
        view, live = got
        self.assertEqual(view["state"], "reading")
        self.assertEqual(view["slot"], 0)
        self.assertEqual(set(live), TILE_KEYS)
        self.assertEqual(live["state"], "reading")
        self.assertEqual(live["prompt_tokens"], len(self.ids))
        self.assertEqual(live["generated"], 0)
        self.assertIsNone(live["first_token"])
        self.assertIsNone(self.engine.slot_live[1], "the solo leg claimed a real batch slot")

    def test_the_reading_tile_follows_the_prompt_as_it_is_read(self):
        self.start(slow=0.6)
        self.run_leg(LONG_PROMPT)
        reads = []
        end = time.time() + 25
        while time.time() < end and not self.done.is_set():
            view, live = self.tile()
            if view["state"] == "reading" and live["prompt_read"]:
                reads.append((live["prompt_read"], live["reused"], live["prefill_tok_s"]))
                break
            time.sleep(0.02)
        self.assertTrue(reads, "the tile never reported the prompt being read")
        prompt_read, reused, prefill = reads[0]
        self.assertEqual(prompt_read % 32, 0)                        # a chunk boundary (the fake reads 32 at a time)
        self.assertGreater(prompt_read, 0)
        self.assertEqual(reused, 0)
        self.assertEqual(prefill, 1.0)                               # the PP line's own rate, off the engine's field

    def test_back_to_back_pp_heartbeats_advance_prompt_read_without_idle_pause(self):
        # 50 ms between PP lines stays 10x below _control's 0.5 s on_quiet timeout, so only the PP
        # heartbeat branch can move prompt_read and set prefill_tok_s on the solo tile.
        self.start(slow=0.05)
        self.run_leg(LONG_PROMPT)
        reads = []
        rates = []
        end = time.time() + 25
        while time.time() < end and not self.done.is_set():
            view = self.engine.slots_view()[0]
            if view["state"] == "reading" and view["prompt_read"]:
                if not reads or view["prompt_read"] != reads[-1]:
                    reads.append(view["prompt_read"])
                if view["prefill_tok_s"] is not None:
                    rates.append(view["prefill_tok_s"])
            time.sleep(0.01)
        self.assertTrue(self.wait_done(), "the leg never finished")
        self.assertGreaterEqual(len(reads), 2, f"prompt_read did not advance across PP lines: {reads}")
        self.assertEqual(reads, sorted(reads), reads)
        self.assertTrue(all(r > 0 and r % 32 == 0 for r in reads), reads)
        self.assertTrue(rates and all(rate == 1.0 for rate in rates), rates)

    def test_the_tile_flips_to_decoding_once_at_the_first_token(self):
        self.start(slow=0.6)
        self.run_leg(LONG_PROMPT, max_new=24)
        states, first_tokens, generations = [], set(), []
        end = time.time() + 25
        while time.time() < end and not self.done.is_set():
            view, live = self.tile()
            states.append(view["state"])
            if live is not None:
                generations.append(live["generated"])
                if live["first_token"] is not None:
                    first_tokens.add(live["first_token"])
            time.sleep(0.02)
        self.assertTrue(self.wait_done(), "the leg never finished")
        self.assertIn("reading", states)
        self.assertIn("decoding", states)
        # one flip only: no reading after the first token, and one first_token stamp for the whole leg
        first_decoding = states.index("decoding")
        self.assertNotIn("reading", states[first_decoding:], states)
        self.assertEqual(len(first_tokens), 1, first_tokens)
        self.assertEqual(len(self.tokens), 10)                                   # "ok, done." + im_end
        self.assertGreater(max(generations), 1, generations)                     # it advances as tokens drain
        self.assertLessEqual(max(generations), len(self.tokens), generations)
        self.assertIsNone(self.engine.slot_live[0])

    def test_the_tile_is_gone_when_the_request_finishes(self):
        self.start(slow=0.0)
        self.run_leg("SHORTREAD " + "b" * 120, max_new=12)
        self.assertTrue(self.wait_done(), "the leg never finished")
        self.assertIsNone(self.error, self.error)
        self.assertEqual(len(self.tokens), 10)                       # "ok, done." + im_end
        self.assertIsNone(self.engine.slot_live[0])
        self.assertEqual(self.tile()[0]["state"], "idle")

    def test_an_error_leg_clears_the_tile(self):
        for marker, expected in (("NFSOLO", EngineNonFinite), ("OVERLOAD", EngineOverloaded), ("DIE", EngineDied)):
            with self.subTest(marker=marker):
                self.start(slow=0.0)
                self.run_leg(f"{marker} " + "c" * 120, max_new=12)
                self.assertTrue(self.wait_done(), "the leg never ended")
                self.assertIsInstance(self.error, expected, self.error)
                self.assertIsNone(self.engine.slot_live[0], f"{marker} left the tile behind")

    def test_a_queue_wait_that_expired_never_sets_the_tile(self):
        self.start(slow=0.0)
        cancel = threading.Event()
        cancel._strata_queue_deadline = time.monotonic() - 1.0      # the queue's deadline had already passed
        self.run_leg(LONG_PROMPT, max_new=12, cancel=cancel)
        self.assertTrue(self.wait_done(), "the leg never ended")
        self.assertIsInstance(self.error, QueueWaitExpired, self.error)
        self.assertIsNone(self.engine.slot_live[0])

    def test_the_leg_never_clears_a_tile_that_is_not_its_own(self):
        """The finally clears slot 0 only while it is still holding the dict it wrote: a tile that belongs to
        another request (or to the engine that replaced this one) stays exactly where it is."""
        self.start(slow=0.6)
        self.run_leg(LONG_PROMPT, max_new=24)
        got = self.wait_for(lambda: self.tile()[0]["state"] != "idle")
        self.assertTrue(got, "the solo read left no tile")
        foreign = {"slot": 0, "request_id": "other", "state": "decoding", "prompt_tokens": 7, "prompt_read": None,
                   "reused": 0, "prefill_tok_s": None, "generated": 3, "started": time.time(), "first_token": time.time()}
        self.engine.slot_live[0] = foreign
        self.assertTrue(self.wait_done(), "the leg never finished")
        self.assertIs(self.engine.slot_live[0], foreign)


class SoloMetricsTests(FakeEngineCase):
    """A1 through HTTP: the Monitor's own counters, read off /metrics while the request runs."""

    def test_a_request_running_alone_is_not_counted_outside_the_slots(self):
        self.start(slots=2, slow=0.6)
        self.svc = Service(self.engine, self.tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        finished = threading.Event()

        def chat():
            body = {"messages": [{"role": "user", "content": "MONITOR " + "a" * 300}],
                    "max_tokens": 12, "reasoning_effort": "none"}
            req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    json.loads(r.read().decode())
            finally:
                finished.set()

        threading.Thread(target=chat, daemon=True).start()
        seen = None
        end = time.time() + 40
        while time.time() < end and seen is None:
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                live = json.loads(r.read())["live"]
            if live.get("running") and any(x["state"] != "idle" for x in live["slots"]):
                seen = live
            else:
                time.sleep(0.05)
        self.assertIsNotNone(seen, "/metrics never showed the request that was running alone")
        self.assertEqual(seen["running"], 1, seen)
        self.assertEqual(seen["outside_slots"], 0,
                         "a request alone on the solo path counted as one outside the engine's slots")
        self.assertEqual(seen["slots"][0]["state"], "reading", seen["slots"])
        self.assertTrue(finished.wait(60), "the request never finished")


class ParkDiskBarTests(unittest.TestCase):
    """A2: the bar shows the bytes the park directory holds; what the engine wrote rides beside it."""

    STATE_IO_LINE = ("hydragen serve state_io: on=1 host_mib=2048 disk=1 ck_async_saves=4 spills_host=2 "
                     "spills_disk=5 restores_host=1 restores_disk=2 pages_spilled=10 disk_write_mib=12.0 "
                     "disk_read_mib=4.0\n")
    ARM_LINE = "hydragen serve state_io arm: on=1 host_mib=2048 disk=1 park_min_tokens=1024\n"

    def _poll(self, root: Path, park_dir: str | None) -> dict:
        log = root / "hydragen-serve.log"
        log.write_text(self.ARM_LINE + self.STATE_IO_LINE, encoding="utf-8")
        return ParkDiskLog().poll(str(log), 0, park_dir=park_dir, park_budget_mib=16384)

    def test_the_bar_is_the_scan_and_the_writes_are_reported_separately(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            park = root / "park-disk"
            (park / "ckpt").mkdir(parents=True)
            (park / "pages").mkdir(parents=True)
            (park / "ckpt" / "c1.bin").write_bytes(b"a" * 4096)
            (park / "pages" / "p1.bin").write_bytes(b"b" * 8192)
            pd = self._poll(root, str(park))
            self.assertTrue(pd["enabled"])
            self.assertEqual((pd["entries"], pd["chunks"]), (1, 1))
            self.assertEqual(pd["bytes"], 4096 + 8192)
            self.assertEqual(pd["written_bytes"], 12 * (1 << 20))

    def test_a_tier_that_holds_nothing_shows_nothing(self):
        """12 MiB written this run, every byte of it swept or dropped since: the bar is 0, not 12 MiB."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            park = root / "park-disk"
            (park / "ckpt").mkdir(parents=True)
            (park / "pages").mkdir(parents=True)
            pd = self._poll(root, str(park))
            self.assertTrue(pd["enabled"])
            self.assertEqual(pd["bytes"], 0)
            self.assertEqual(pd["written_bytes"], 12 * (1 << 20))

    def test_with_no_directory_to_scan_the_log_is_the_stand_in(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            missing = str(root / "park-disk")            # never created: nothing to scan
            pd = self._poll(root, missing)
            self.assertTrue(pd["enabled"])
            self.assertEqual(pd["dir"], missing)
            self.assertEqual(pd["bytes"], 12 * (1 << 20))
            self.assertEqual(pd["written_bytes"], 12 * (1 << 20))

    def test_a_new_engine_start_starts_the_tier_over(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            park = root / "park-disk"
            (park / "ckpt").mkdir(parents=True)
            (park / "ckpt" / "c1.bin").write_bytes(b"a" * 4096)
            log = root / "hydragen-serve.log"
            log.write_text(self.ARM_LINE + self.STATE_IO_LINE, encoding="utf-8")
            pd_log = ParkDiskLog()
            first = pd_log.poll(str(log), 0, park_dir=str(park))
            self.assertEqual(first["written_bytes"], 12 * (1 << 20))
            self.assertEqual(first["bytes"], 4096)
            # another engine start (its own log offset): the counters begin again, and the new engine has
            # written nothing yet
            second = pd_log.poll(str(log), log.stat().st_size, park_dir=str(park))
            self.assertEqual(second["written_bytes"], 0)
            self.assertEqual(second["bytes"], 0)


class OstreeGamingHostTests(unittest.TestCase):
    """B1: generic ostree / immutable gaming-image detection and HG_PARK_PAGECACHE_ISOLATION default."""

    @classmethod
    def setUpClass(cls):
        tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import configure as cfg_mod

        cls.cfg = cfg_mod

    def test_parse_os_release_ids_reads_id_id_like_cpe_and_variant(self):
        text = (
            'ID=fedora\n'
            'ID_LIKE="rhel fedora"\n'
            'VARIANT_ID="kinoite"\n'
            'CPE_NAME="cpe:/o:universal-blue:desktop:41"\n'
        )
        ids = self.cfg.parse_os_release_ids(text)
        for token in ("fedora", "rhel", "kinoite", "universal-blue", "desktop", "41"):
            self.assertIn(token, ids)

    def test_generic_markers_detect_ostree_gaming_hosts(self):
        self.assertTrue(self.cfg.is_ostree_gaming_host(ostree_booted=True))
        self.assertTrue(self.cfg.is_ostree_gaming_host(os_release_text="ID=fedora\nOSTREE_VERSION=41.20250101.0\n"))
        for token in ("universal-blue", "ublue", "steamos", "deck", "kinoite", "silverblue"):
            with self.subTest(token=token):
                self.assertTrue(self.cfg.is_ostree_gaming_host(distro_ids=(token,)))
        self.assertTrue(
            self.cfg.is_ostree_gaming_host(
                os_release_text='ID=fedora\nCPE_NAME="cpe:/o:ublue:gaming:41"\n'
            )
        )
        self.assertTrue(
            self.cfg.is_ostree_gaming_host(os_release_text="ID=fedora\nVARIANT_ID=deck\n")
        )
        self.assertFalse(self.cfg.is_ostree_gaming_host(distro_ids=("ubuntu", "debian")))
        self.assertFalse(self.cfg.is_ostree_gaming_host(os_release_text="ID=fedora\nID_LIKE=rhel\n"))

    def test_pagecache_isolation_defaults_on_ostree_linux_only_and_preserves_operator_override(self):
        cfg = {"env": {}, "args": []}
        self.cfg.apply_to_config_dict(
            cfg,
            model_id="qwen4-35b-a3b-ud-q4_k_xl",
            ram_mib=64 * 1024,
            platform_name="linux",
            distro_ids=("universal-blue",),
        )
        self.assertEqual(cfg["env"].get("HG_PARK_PAGECACHE_ISOLATION"), "1")

        # Operator override survives reconfigure.
        cfg_override = {"env": {"HG_PARK_PAGECACHE_ISOLATION": "0"}, "args": []}
        self.cfg.apply_to_config_dict(
            cfg_override,
            model_id="qwen4-35b-a3b-ud-q4_k_xl",
            ram_mib=64 * 1024,
            platform_name="linux",
            ostree_booted=True,
        )
        self.assertEqual(cfg_override["env"].get("HG_PARK_PAGECACHE_ISOLATION"), "0")

        # Non-ostree Linux and Windows stay unchanged.
        cfg_ubuntu = {"env": {}, "args": []}
        self.cfg.apply_to_config_dict(
            cfg_ubuntu,
            model_id="qwen4-35b-a3b-ud-q4_k_xl",
            ram_mib=64 * 1024,
            platform_name="linux",
            distro_ids=("ubuntu",),
        )
        self.assertNotIn("HG_PARK_PAGECACHE_ISOLATION", cfg_ubuntu["env"])

        cfg_win = {"env": {}, "args": []}
        self.cfg.apply_to_config_dict(
            cfg_win,
            model_id="qwen4-35b-a3b-ud-q4_k_xl",
            ram_mib=64 * 1024,
            platform_name="windows",
            distro_ids=("steamos",),
        )
        self.assertNotIn("HG_PARK_PAGECACHE_ISOLATION", cfg_win["env"])

    def test_doctor_context_injects_ostree_markers(self):
        report = self.cfg.run_env_doctor(
            platform="linux",
            ram_mib=64 * 1024,
            probes=[],
            os_release_text='ID=fedora\nOSTREE_VERSION=41.1\nVARIANT_ID=kinoite\n',
        )
        self.assertTrue(report["ostree_host"])
        self.assertIn("kinoite", report["distro_ids"])

        report_clean = self.cfg.run_env_doctor(
            platform="linux",
            ram_mib=64 * 1024,
            probes=[],
            distro_ids=("ubuntu",),
        )
        self.assertFalse(report_clean["ostree_host"])
        self.assertEqual(report_clean["distro_ids"], ["ubuntu"])


class InstallScriptOstreeTests(unittest.TestCase):
    """B2: install.sh marks a newly created empty park dir +C (non-fatal) and prints distro-aware Python hints."""

    def test_install_sh_chattr_and_distro_hints(self):
        repo_root = Path(__file__).resolve().parents[2]
        text = (repo_root / "install.sh").read_text(encoding="utf-8")
        self.assertIn('chattr +C "$PARK_DIR" 2>/dev/null || true', text)
        self.assertIn("PARK_DIR_NEW", text)
        self.assertIn("rpm-ostree install python3-pip", text)
        self.assertIn("dnf install python3 python3-pip", text)
        self.assertIn("sudo apt install python3 python3-venv python3-pip", text)


class MemlockHardLimitAndRemediationTests(unittest.TestCase):
    """B3: probe_linux_memlock_low compares min(soft, hard) when finite, preserves single-key injection,
    and names /etc/security/limits.d/memlock.conf."""

    @classmethod
    def setUpClass(cls):
        tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import configure as cfg_mod

        cls.cfg = cfg_mod

    def test_hard_limit_below_floor_warns_even_when_soft_is_high_or_unlimited(self):
        gib = 1024 * 1024 * 1024
        w1 = self.cfg.probe_linux_memlock_low(
            {},
            platform="linux",
            host_expert_mode="hybrid",
            host_pin_mib=0,
            rlimit_memlock_bytes=8 * gib,
            rlimit_memlock_hard_bytes=64 * 1024,
        )
        self.assertIsNotNone(w1)
        self.assertEqual(w1["id"], "linux_memlock_low")
        self.assertIn("hard RLIMIT_MEMLOCK", w1["summary"])
        self.assertIn("/etc/security/limits.d/memlock.conf", w1["remediation"])
        self.assertIn("* hard memlock unlimited", w1["remediation"])

        w2 = self.cfg.probe_linux_memlock_low(
            {},
            platform="linux",
            host_expert_mode="hybrid",
            host_pin_mib=0,
            rlimit_memlock_bytes=self.cfg.DOCTOR_RLIMIT_UNLIMITED,
            rlimit_memlock_hard_bytes=512 * 1024 * 1024,
        )
        self.assertIsNotNone(w2)
        self.assertEqual(w2["id"], "linux_memlock_low")

    def test_single_value_injection_remains_backward_compatible(self):
        gib = 1024 * 1024 * 1024
        # Never consults host hard limit when only rlimit_memlock_bytes is injected.
        with mock.patch.object(self.cfg, "_doctor_rlimit_memlock_hard_bytes", side_effect=AssertionError("must not read host")):
            self.assertIsNone(
                self.cfg.probe_linux_memlock_low(
                    {},
                    platform="linux",
                    host_expert_mode="hybrid",
                    host_pin_mib=0,
                    rlimit_memlock_bytes=8 * gib,
                )
            )
            w = self.cfg.probe_linux_memlock_low(
                {},
                platform="linux",
                host_expert_mode="hybrid",
                host_pin_mib=0,
                rlimit_memlock_bytes=8 * 1024 * 1024,
            )
            self.assertIsNotNone(w)
            self.assertIn("/etc/security/limits.d/memlock.conf", w["remediation"])
            self.assertIn("LimitMEMLOCK", w["remediation"])

    def test_both_unlimited_or_both_sufficient_is_clear(self):
        gib = 1024 * 1024 * 1024
        self.assertIsNone(
            self.cfg.probe_linux_memlock_low(
                {},
                platform="linux",
                host_expert_mode="hybrid",
                rlimit_memlock_bytes=self.cfg.DOCTOR_RLIMIT_UNLIMITED,
                rlimit_memlock_hard_bytes=self.cfg.DOCTOR_RLIMIT_UNLIMITED,
            )
        )
        self.assertIsNone(
            self.cfg.probe_linux_memlock_low(
                {},
                platform="linux",
                host_expert_mode="hybrid",
                rlimit_memlock_bytes=8 * gib,
                rlimit_memlock_hard_bytes=self.cfg.DOCTOR_RLIMIT_UNLIMITED,
            )
        )


class NewDoctorProbesTests(unittest.TestCase):
    """B4: zram/ram swap and desktop session compositor probes are registered, Linux-only, injectable,
    subprocess-free, clear when empty, and skip when unreadable."""

    @classmethod
    def setUpClass(cls):
        tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import configure as cfg_mod

        cls.cfg = cfg_mod

    def test_zram_swap_probe_warns_clears_skips_and_is_linux_only(self):
        w = self.cfg.probe_linux_zram_swap({}, platform="linux", swap_devices=["/dev/zram0"])
        self.assertIsNotNone(w)
        self.assertEqual(w["id"], "linux_zram_swap")
        self.assertIn("disk-backed swap", w["remediation"])
        self.assertIn("park-budget", w["remediation"])

        w_ram = self.cfg.probe_linux_zram_swap({}, platform="linux", swap_devices=["/dev/ram0"])
        self.assertIsNotNone(w_ram)
        self.assertEqual(w_ram["id"], "linux_zram_swap")

        self.assertIsNone(self.cfg.probe_linux_zram_swap({}, platform="linux", swap_devices=[]))
        self.assertIsNone(
            self.cfg.probe_linux_zram_swap({}, platform="linux", swap_devices=["/swapfile", "/dev/nvme0n1p2"])
        )
        skipped = self.cfg.probe_linux_zram_swap({}, platform="linux", swap_devices=None)
        self.assertIsInstance(skipped, str)
        self.assertIn("skipped", skipped)
        self.assertIsNone(self.cfg.probe_linux_zram_swap({}, platform="windows", swap_devices=["/dev/zram0"]))

    def test_session_compositor_probe_warns_clears_skips_and_ignores_env(self):
        for proc in ("gamescope", "Xorg", "Xwayland", "weston", "mutter", "kwin_wayland"):
            with self.subTest(proc=proc):
                w = self.cfg.probe_linux_session_compositor({}, platform="linux", session_processes=[proc])
                self.assertIsNotNone(w)
                self.assertEqual(w["id"], "linux_session_compositor")
                self.assertIn(proc, w["summary"])
                self.assertIn("advisory only", w["remediation"])

        # Empty list stays clear even when DISPLAY / WAYLAND_DISPLAY are set.
        with mock.patch.dict("os.environ", {"DISPLAY": ":0", "WAYLAND_DISPLAY": "wayland-0"}):
            self.assertIsNone(self.cfg.probe_linux_session_compositor({}, platform="linux", session_processes=[]))
        self.assertIsNone(
            self.cfg.probe_linux_session_compositor({}, platform="linux", session_processes=["bash", "python3"])
        )
        skipped = self.cfg.probe_linux_session_compositor({}, platform="linux", session_processes=None)
        self.assertIsInstance(skipped, str)
        self.assertIn("skipped", skipped)
        self.assertIsNone(
            self.cfg.probe_linux_session_compositor({}, platform="windows", session_processes=["gamescope"])
        )

    def test_session_process_scanner_reads_proc_comm_without_subprocess(self):
        with tempfile.TemporaryDirectory() as td:
            fake_proc = Path(td)
            (fake_proc / "101").mkdir()
            (fake_proc / "101" / "comm").write_text("gamescope\n", encoding="utf-8")
            (fake_proc / "202").mkdir()
            (fake_proc / "202" / "comm").write_text("bash\n", encoding="utf-8")
            (fake_proc / "303").mkdir()
            (fake_proc / "303" / "comm").write_text("kwin_wayland\n", encoding="utf-8")
            (fake_proc / "self").mkdir()
            real_path = self.cfg.Path

            def fake_path(arg):
                return fake_proc if arg == "/proc" else real_path(arg)

            with mock.patch.object(self.cfg, "Path", side_effect=fake_path):
                found = self.cfg._doctor_session_processes()
            self.assertEqual(set(found), {"gamescope", "kwin_wayland"})


class InstallerDoctorAdvisoryTests(unittest.TestCase):
    """B5: install.sh and update.sh run --check-env as non-fatal advice and skip it under --dry-run."""

    def test_install_and_update_call_check_env_non_fatally(self):
        repo_root = Path(__file__).resolve().parents[2]
        install_sh = (repo_root / "install.sh").read_text(encoding="utf-8")
        update_sh = (repo_root / "update.sh").read_text(encoding="utf-8")

        self.assertIn('--check-env --config "$CONFIG_PATH" >/dev/null || true', install_sh)
        # --dry-run exits before the advisory doctor call at the end of install.sh.
        self.assertLess(install_sh.index('if [ "$DRY_RUN" -eq 1 ]; then'), install_sh.index("--check-env"))

        self.assertIn("run_env_doctor_advisory()", update_sh)
        self.assertIn('[ "$DRY_RUN" -eq 0 ] || return 0', update_sh)
        self.assertIn('[ -z "${HG_UPDATER_REEXEC:-}" ] || return 0', update_sh)
        self.assertIn('--check-env --config "$cfg_arg" >/dev/null || true', update_sh)
        self.assertGreaterEqual(update_sh.count('run_env_doctor_advisory '), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
