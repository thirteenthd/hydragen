"""v0.3.4 C10b: single-terminator wire protocol and ERR BGEN refusal tests.

Offline fake-engine harness following serve/test_fatal_recovery.py,
serve/test_engine_queue_latch.py, and serve/test_parallel.py:
  (a) solo GEN emits ERR OVERLOADED mid-prefill with no trailing DONE -> HTTP 503,
      next GEN completes cleanly with no hang;
  (b) buggy engine emits DONE ... error on solo GEN -> HTTP 503 EngineOverloaded,
      never promoted to BGEN;
  (c) BDONE <slot> 0 error ... on an admitted batch slot -> HTTP 503 EngineOverloaded,
      slot_held[slot] cleared, next request succeeds;
  (d) ERR BGEN: no such free slot 0 (--batch 16) -> #1994 retry parks the slot and
      admits on another free slot instead of wedging.

    py -3.12 -m unittest serve.test_v034_c10_128k_protocol -v
"""
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve import server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, EngineOverloaded, Service, StrataEngine, serve

FAKE = r'''import queue, sys, threading, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1]) if "--batch" in args else 0
log = open(args[args.index("--log") + 1], "a") if "--log" in args else None
STEP, CH = 0.02, 32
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
print("INFO engine=0.3.4" + (f" batch_slots={slots}" if slots >= 2 else ""), flush=True)
print("READY 4096 stop", flush=True)
LONG = list(b"LONGREPLY")
def reply(ids):
    ids = [int(x) for x in ids]
    long_one = any(ids[i:i + len(LONG)] == LONG for i in range(len(ids)))
    R = list(b"ok, " + b"la " * 20 + b"done." if long_one else b"ok, done.") + [257]
    k = max(k for k in range(len(R)) if k == 0 or ids[-k:] == R[:k])
    return R[k:]
def note(*parts):
    if log:
        log.write(" ".join(str(p) for p in parts) + "\n")
        log.flush()
active, stopped, fired = {}, set(), set()
def window():
    for b in sorted(active):
        st = active[b]
        if st["mode"] == "bdone_err":
            print(f"BDONE {b} 0 error 1.0 1.0 1.0", flush=True)
            note("BDONE_ERR", b)
            del active[b]
            continue
        left, max_new, produced = st["left"], st["max_new"], st["produced"]
        t = left.pop(0) if left else 257
        produced += 1
        print(f"BT {b} {t}", flush=True)
        if t == 257 or produced >= max_new:
            fin = "stop" if t == 257 else "cancel" if b in stopped else "length"
            stopped.discard(b)
            print(f"BDONE {b} {produced} {fin} 1.0 1.0 1.0", flush=True)
            note("BDONE", b, fin)
            del active[b]
        else:
            st["left"], st["produced"] = left, produced
while True:
    try:
        line = lines.get(timeout=STEP if active else None)
    except queue.Empty:
        line = ""
    if line is None or line == "QUIT":
        break
    if line.startswith("BYIELD "):
        continue
    if line.startswith("BSTOP "):
        b = int(line.split()[1])
        if b in active:
            active[b]["max_new"] = 0
            stopped.add(b)
        continue
    if line.startswith(("GEN ", "BGEN ")):
        f = line.split()
        cmd = f[0]
        slot = int(f[1]) if cmd == "BGEN" else None
        max_new = int(f[2] if cmd == "BGEN" else f[1])
        ids = f[-1].split(",")
        pb = bytes(int(x) & 255 for x in ids)
        note(cmd, slot, len(ids))
        if cmd == "GEN" and b"SOLO_ERR_OVERLOADED" in pb and "solo_err" not in fired:
            fired.add("solo_err")
            print(f"PP {min(CH, len(ids))} {len(ids)} 1 1", flush=True)
            print("ERR OVERLOADED the pool refused a KV page", flush=True)
            note("SOLO_ERR")
            continue
        if cmd == "GEN" and b"SOLO_DONE_ERROR" in pb and "solo_done_err" not in fired:
            fired.add("solo_done_err")
            print(f"PP {min(CH, len(ids))} {len(ids)} 1 1", flush=True)
            print(f"DONE 0 {len(ids)} 5.0 0.0 error 0 0 0", flush=True)
            note("SOLO_DONE_ERR")
            continue
        if cmd == "BGEN" and b"BGEN_NOSLOT" in pb and "bgen_noslot" not in fired:
            fired.add("bgen_noslot")
            print("ERR BGEN: no such free slot 0 (--batch 16)", flush=True)
            note("REFUSED", slot)
            continue
        if cmd == "BGEN" and b"BATCH_BDONE_ERR" in pb and "batch_bdone_err" not in fired:
            fired.add("batch_bdone_err")
            print(f"DONE 0 {len(ids)} 5.0 0.0 length 0 0 0", flush=True)
            active[slot] = {"mode": "bdone_err", "left": [], "max_new": max_new, "produced": 0}
            print(f"BADM {slot} 1", flush=True)
            note("ADMIT_ERR", slot)
            continue
        stop.clear()
        toks = reply(ids)
        for q in range(CH, len(ids) - 1, CH):
            time.sleep(STEP / 2)
            print(f"PP {q} {len(ids)} 1 1", flush=True)
            if stop.is_set():
                break
            if active and (q // CH) % 4 == 0:
                window()
        n = 1 if slot is not None else max_new
        out = 0
        for t in toks[:n]:
            if stop.is_set():
                break
            print(f"T {t}", flush=True)
            out += 1
            time.sleep(STEP)
        fin = "stop" if out and toks[out - 1] == 257 else ("cancel" if stop.is_set() else "length")
        print(f"DONE {out} {len(ids)} 5.0 {out * STEP * 1000:.1f} {fin} 0 0 0", flush=True)
        if slot is not None:
            cont = fin == "length" and max_new > 1
            if cont:
                active[slot] = {"mode": "ok", "left": toks[1:], "max_new": max_new, "produced": 1}
            print(f"BADM {slot} {1 if cont else 0}", flush=True)
        continue
    if line:
        print("ERR unknown " + line[:20], flush=True)
        continue
    window()
'''


class WireTerminatorProtocolTests(unittest.TestCase):
    def start(self, batch=2):
        pinned = server.COALESCE_PREFILL
        server.COALESCE_PREFILL = 0
        self.addCleanup(setattr, server, "COALESCE_PREFILL", pinned)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name) / "fake_strata.py"
        script.write_text(FAKE, encoding="utf-8")
        self.log_path = Path(tmp.name) / "requests.log"
        args = ["--batch", str(batch), "--log", str(self.log_path)]
        real = server.subprocess.Popen
        with mock.patch.object(
            server.subprocess,
            "Popen",
            lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw),
        ):
            self.engine = StrataEngine("strata", args)

        def stop_engine():
            try:
                self.engine.unload()
            except Exception:
                pass

        self.addCleanup(stop_engine)
        self.svc = Service(
            self.engine, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja")
        )
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def chat(self, text, max_tokens=64):
        body = {
            "messages": [{"role": "user", "content": text}],
            "max_tokens": max_tokens,
            "reasoning_effort": "none",
        }
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return ("ok", json.loads(r.read().decode()))
        except urllib.error.HTTPError as e:
            return ("http", e.code, e.read().decode(), dict(e.headers))

    def two_at_once(self, text_b, max_tokens=64):
        out = {}

        def go(k, text):
            out[k] = self.chat(text, max_tokens=max_tokens)

        ta = threading.Thread(target=go, args=("a", "LONGREPLY please"))
        ta.start()
        time.sleep(0.15)
        tb = threading.Thread(target=go, args=("b", text_b))
        tb.start()
        ta.join(15)
        tb.join(15)
        return out

    def events(self):
        if not self.log_path.exists():
            return []
        return [line.split() for line in self.log_path.read_text(encoding="utf-8").splitlines() if line]

    def test_a_solo_err_overloaded_without_done_returns_503_and_recovers(self):
        self.start(batch=2)
        res = self.chat("SOLO_ERR_OVERLOADED prompt", max_tokens=32)
        self.assertEqual(res[0], "http", res)
        self.assertEqual(res[1], 503, res)
        self.assertIn("overloaded", res[2].lower(), res)
        self.assertTrue(self.engine.alive())
        nxt = self.chat("clean follow-up", max_tokens=32)
        self.assertEqual(nxt[0], "ok", nxt)
        self.assertEqual(nxt[1]["choices"][0]["message"]["content"], "ok, done.")
        ev = self.events()
        self.assertIn(["SOLO_ERR"], ev, ev)
        self.assertFalse(any(row[0] == "BGEN" for row in ev), ev)

    def test_b_solo_done_error_raises_overloaded_and_is_never_promoted(self):
        self.start(batch=2)
        res = self.chat("SOLO_DONE_ERROR prompt", max_tokens=32)
        self.assertEqual(res[0], "http", res)
        self.assertEqual(res[1], 503, res)
        self.assertIn("overloaded", res[2].lower(), res)
        self.assertTrue(self.engine.alive())
        ev = self.events()
        self.assertIn(["SOLO_DONE_ERR"], ev, ev)
        self.assertFalse(any(row[0] == "BGEN" for row in ev), ev)
        nxt = self.chat("after solo done error", max_tokens=32)
        self.assertEqual(nxt[0], "ok", nxt)
        self.assertEqual(nxt[1]["choices"][0]["message"]["content"], "ok, done.")

    def test_b_direct_solo_done_error_raises_engine_overloaded(self):
        self.start(batch=2)
        toks = ByteTokenizer().encode("SOLO_DONE_ERROR prompt")
        with self.assertRaises(EngineOverloaded):
            list(self.engine.generate_batched(toks, 16, {}, threading.Event()))
        self.assertTrue(self.engine.alive())
        self.assertFalse(any(row[0] == "BGEN" for row in self.events()), self.events())

    def test_c_batch_bdone_error_returns_503_clears_slot_held_and_recovers(self):
        self.start(batch=2)
        out = self.two_at_once("BATCH_BDONE_ERR prompt")
        self.assertEqual(out["a"][0], "ok", out["a"])
        self.assertEqual(out["b"][0], "http", out["b"])
        self.assertEqual(out["b"][1], 503, out["b"])
        self.assertIn("overloaded", out["b"][2].lower(), out["b"])
        ev = self.events()
        admit_err = [row for row in ev if row[0] == "ADMIT_ERR"]
        self.assertEqual(len(admit_err), 1, ev)
        err_slot = int(admit_err[0][1])
        self.assertIn(["BDONE_ERR", str(err_slot)], ev, ev)
        self.assertEqual(self.engine.slot_held[err_slot], [])
        self.assertTrue(self.engine.alive())
        nxt = self.chat("after batch error", max_tokens=32)
        self.assertEqual(nxt[0], "ok", nxt)
        self.assertEqual(nxt[1]["choices"][0]["message"]["content"], "ok, done.")

    def test_d_err_bgen_no_such_free_slot_parks_and_retries_other_slot(self):
        self.start(batch=3)
        self.engine.SLOT_PARK_S = 0.2
        out = self.two_at_once("BGEN_NOSLOT prompt")
        self.assertEqual(out["a"][0], "ok", out["a"])
        self.assertEqual(out["b"][0], "ok", out["b"])
        self.assertEqual(out["b"][1]["choices"][0]["message"]["content"], "ok, done.")
        ev = self.events()
        refused = [row for row in ev if row[0] == "REFUSED"]
        self.assertEqual(len(refused), 1, ev)
        refused_slot = int(refused[0][1])
        bgens = [row for row in ev if row[0] == "BGEN"]
        self.assertTrue(any(int(row[1]) != refused_slot for row in bgens), ev)
        time.sleep(0.35)
        self.assertEqual(self.engine.slot_busy, [False, False, False])


if __name__ == "__main__":
    unittest.main()
