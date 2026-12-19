"""§487 M7-C (Card 1.5): the engine_full FIFO queue latch in serve/server.py.

The engine's own admission gate (hydragen_serve.cpp: the interactive-SLA and VRAM-floor gates) can refuse a BGEN
with `ERR OVERLOADED ...` although the server saw a batch slot free. Before this card the server answered 503 and
every refused arrival hammered the engine again at once. With other slots still running the refusal is a *when*,
not a *no*: the server hands the slot back, latches `engine_full`, and queues the arrivals FIFO on `slot_cv`, so
each slot the engine gives back (its BDONE) opens the gate for exactly one more request - the one that asked first.

The six proofs the card names:
  (a) an OVERLOADED refusal with slots running latches and queues instead of answering 503,
  (b) the queue hands the next slot to the first waiter, not the last,
  (c) a slot returning opens the gate for one waiter (no thundering herd),
  (d) a refusal with nothing active is still a 503 (fail-fast preserved),
  (e) arrivals past --max-queue are still 429,
  (f) --max-queue 0 keeps the strict fail-fast (no latch, and no queue at the HTTP gate either).

A fake engine (a Python script speaking GEN / BGEN / BT / BDONE / BADM / BSTOP, and refusing BGEN with
ERR OVERLOADED the way the SLA gate does) runs behind the real StrataEngine and Service, so this is graded without
a GPU. The engine's log records every line it accepted, which is what proves the order and the one-at-a-time.

    python -m unittest serve.test_engine_queue_latch -v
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

from serve.frontend import ChatTemplate
from serve import server
from serve.server import ByteTokenizer, Service, StrataEngine, apply_queue_policy, serve

ROOT = Path(__file__).resolve().parents[1]

# The fake engine: one token every STEP seconds per active slot; GEN (solo) streams T lines; BGEN reads the prompt
# (PP lines, one T line, DONE) and answers BADM, then continues in the slot. --refuse-active K refuses a BGEN with
# ERR OVERLOADED while K or more slots are decoding in the engine (the interactive-SLA gate's shape: it counts its
# own rows, not the server's slot table); --refuse-bgen refuses every BGEN. Every line it accepts is logged with
# the request's TAG, so the test can read the order the engine actually saw them in.
FAKE = r'''import queue, sys, threading, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
log = open(args[args.index("--log") + 1], "a")
refuse_at = int(args[args.index("--refuse-active") + 1]) if "--refuse-active" in args else None
refuse_all = "--refuse-bgen" in args
STEP, CH = 0.02, 32
TAGS = [b"TAGA", b"TAGB", b"TAGC", b"TAGD", b"TAGE", b"TAGF"]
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
print("INFO engine=0.1.39" + (f" batch_slots={slots}" if slots >= 2 else ""), flush=True)
print("READY 4096 stop", flush=True)
LONG = list(b"LONGREPLY")
def continued(ids):
    ids = [int(x) for x in ids]
    long_one = any(ids[i:i + len(LONG)] == LONG for i in range(len(ids)))
    R = list(b"ok, " + b"la " * 60 + b"done." if long_one else b"ok, done.") + [257]
    return R, max(k for k in range(len(R)) if k == 0 or ids[-k:] == R[:k])
def reply(ids):
    R, k = continued(ids)
    return R[k:]
def tag(ids):
    pb = bytes(int(x) & 255 for x in ids)
    for t in TAGS:
        if t in pb:
            return t.decode()
    return "?"
def note(*parts):
    log.write(" ".join(str(p) for p in parts) + "\n"); log.flush()
active, stopped = {}, set()
def window():        # one batch window: every active slot one token
    for b in sorted(active):
        left, max_new, produced, tg = active[b]
        t = left.pop(0) if left else 257
        produced += 1
        print(f"BT {b} {t}", flush=True)
        if t == 257 or produced >= max_new:
            fin = "stop" if t == 257 else "cancel" if b in stopped else "length"
            stopped.discard(b)
            print(f"BDONE {b} {produced} {fin} 1.0", flush=True)
            note("BDONE", b, tg)
            del active[b]
        else:
            active[b] = [left, max_new, produced, tg]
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
            active[b][1] = 0
            stopped.add(b)
        continue
    if line.startswith(("GEN ", "BGEN ")):
        f = line.split()
        slot = int(f[1]) if f[0] == "BGEN" else None
        max_new = int(f[2] if f[0] == "BGEN" else f[1])
        ids = f[-1].split(",")
        note(f[0], slot, tag(ids), len(active))
        if slot is not None and (refuse_all or (refuse_at is not None and len(active) >= refuse_at)):
            print("ERR OVERLOADED interactive sla (ewma=900.0ms max=500.0ms active=%d)" % len(active), flush=True)
            note("OVERLOAD", slot, tag(ids), len(active))
            continue
        stop.clear()
        toks = reply(ids)
        for q in range(CH, len(ids) - 1, CH):     # the prompt read: a PP line a chunk
            time.sleep(STEP / 2)
            print(f"PP {q} {len(ids)} 1 1", flush=True)
            if stop.is_set():
                break
            if active and (q // CH) % 4 == 0:     # the slots decode between the chunks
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
                active[slot] = [toks[1:], max_new, 1, tag(ids)]
            print(f"BADM {slot} {1 if cont else 0}", flush=True)
        continue
    if line:
        print("ERR unknown " + line[:20], flush=True)
        continue
    window()
'''


class EngineFullLatch(unittest.TestCase):
    """The real StrataEngine + Service over HTTP, the refusing fake engine behind them."""

    def start(self, batch=3, extra=(), max_queue=None):
        # the shipped COALESCE_PREFILL default (4) speaks BCO/BCOK, which this fake does not: pin it off, as the
        # parallel harness does, so every request's admission is one BGEN line.
        pinned = server.COALESCE_PREFILL
        server.COALESCE_PREFILL = 0
        self.addCleanup(setattr, server, "COALESCE_PREFILL", pinned)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name) / "fake_strata.py"
        script.write_text(FAKE, encoding="utf-8")
        self.log_path = Path(tmp.name) / "requests.log"
        args = ["--batch", str(batch), "--log", str(self.log_path)] + list(extra)
        real = server.subprocess.Popen
        with mock.patch.object(server.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine = StrataEngine("strata", args)

        def stop_engine():
            try:
                self.engine.unload()
            except Exception:                                   # a refused/quit engine is already gone
                pass

        self.addCleanup(stop_engine)
        self.tok = ByteTokenizer()
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        self.svc.max_queue = max_queue
        apply_queue_policy(self.svc)          # exactly what main() does with --max-queue
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def chat(self, text, max_tokens=64):
        """-> ("ok", reply) or ("http", code, body, headers)."""
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
                "reasoning_effort": "none"}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return ("ok", json.loads(r.read().decode()))
        except urllib.error.HTTPError as e:
            return ("http", e.code, e.read().decode(), dict(e.headers))

    def send(self, key, text, max_tokens=64, delay=0.0):
        out = {}

        def go():
            if delay:
                time.sleep(delay)
            out[key] = self.chat(text, max_tokens)

        t = threading.Thread(target=go)
        t.start()
        return out, t

    def events(self, kind=None):
        """the lines the fake engine accepted, in the order it accepted them."""
        rows = []
        try:
            for line in self.log_path.read_text(encoding="utf-8").splitlines():
                p = line.split()
                if p and (kind is None or p[0] == kind):
                    rows.append(p)
        except FileNotFoundError:
            pass
        return rows

    def digest(self, kind=None, keep=40):
        """a bounded summary of the engine's log for an assertion message (the full list is what a stuck
        request writes by the megabyte, and the report has to be readable)."""
        rows = self.events(kind)
        shown = " | ".join(" ".join(r) for r in rows[:keep])
        return f"{len(rows)} engine lines: {shown}" + (" ..." if len(rows) > keep else "")

    def wait_for(self, what, n=1, timeout=15.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if len(self.events(what)) >= n:
                return True
            time.sleep(0.02)
        return False

    # ---- (a) the refusal with slots running latches and queues instead of answering 503 -----------------------
    def test_a_overloaded_with_slots_running_latches_and_queues_the_request(self):
        self.start(batch=3, extra=["--refuse-active", "2"])
        a1, t1 = self.send("a1", "TAGA LONGREPLY", 40)
        a2, t2 = self.send("a2", "TAGB LONGREPLY", 40)
        self.assertTrue(self.wait_for("BGEN", 2), self.digest())      # both decoding in the engine's slots
        b, t3 = self.send("b", "TAGC", 12)                            # a slot looks free: the gate refuses it
        t1.join(30); t2.join(30); t3.join(30)
        self.assertEqual(a1["a1"][0], "ok", a1)
        self.assertEqual(a2["a2"][0], "ok", a2)
        log = self.events()
        refused = [r for r in log if r[0] == "OVERLOAD" and r[2] == "TAGC"]
        self.assertEqual(len(refused), 1, self.digest())                        # the engine did say OVERLOADED
        self.assertEqual(b["b"][0], "ok", b)                          # ... and the request was still answered
        after = [r for r in log if r[0] == "BGEN" and r[2] == "TAGC"]
        self.assertEqual(len(after), 2, self.digest())                          # refused once, then admitted on its turn
        self.assertGreaterEqual(self.engine.full_latches, 1)          # the latch is what held it, not a retry
        self.assertFalse(self.engine.engine_full)                     # ... and it cleared when the work drained

    # ---- (b) the queue hands the next slot to the first waiter, not the last ----------------------------------
    def test_b_the_next_slot_goes_to_the_first_waiter_in_line(self):
        self.start(batch=3, extra=["--refuse-active", "2"])
        a1, t1 = self.send("a1", "TAGA LONGREPLY", 40)
        a2, t2 = self.send("a2", "TAGB LONGREPLY", 70)
        self.assertTrue(self.wait_for("BGEN", 2), self.digest())
        rest = []
        for k, text in (("c", "TAGC"), ("d", "TAGD"), ("e", "TAGE")):
            out, t = self.send(k, text, 12, delay=0.0)
            rest.append((k, out, t))
            time.sleep(0.15)                                          # arrival order: C, then D, then E
        for _, _, t in rest:
            t.join(30)
        t1.join(30); t2.join(30)
        log = self.events()
        # a BGEN the engine refused is not an admission: the admission is the BGEN it did not refuse
        admitted = [r[2] for i, r in enumerate(log)
                    if r[0] == "BGEN" and r[2] in ("TAGC", "TAGD", "TAGE")
                    and not (i + 1 < len(log) and log[i + 1][0] == "OVERLOAD" and log[i + 1][2] == r[2])]
        self.assertEqual(admitted, ["TAGC", "TAGD", "TAGE"], self.digest())
        self.assertEqual(self.engine.full_latches, 1, self.digest())   # one refusal latched; the rest queued
        for k, out, _ in rest:
            self.assertEqual(out[k][0], "ok", out)                    # all three were answered, none refused

    # ---- (c) a slot returning opens the gate for one waiter, not for the whole queue --------------------------
    def test_c_a_slot_returning_wakes_the_head_of_the_queue_only(self):
        self.start(batch=3, extra=["--refuse-active", "2"])
        a1, t1 = self.send("a1", "TAGA LONGREPLY", 40)                # ends first: its BDONE opens the gate
        a2, t2 = self.send("a2", "TAGB LONGREPLY", 90)                # keeps the engine at one active slot
        self.assertTrue(self.wait_for("BGEN", 2), self.digest())
        c, t3 = self.send("c", "TAGC", 12)
        time.sleep(0.15)
        d, t4 = self.send("d", "TAGD", 12)
        time.sleep(0.15)
        e, t5 = self.send("e", "TAGE", 12)
        t1.join(30)
        # between A1's BDONE and A2's BDONE the engine may be asked for at most one new admission
        log = self.events()
        first = next(i for i, r in enumerate(log) if r[0] == "BDONE")
        second = next((i for i, r in enumerate(log[first + 1:], first + 1) if r[0] == "BDONE"), len(log))
        between = [r for r in log[first + 1:second] if r[0] == "BGEN"]
        self.assertEqual([r[2] for r in between], ["TAGC"], str(log[first:second])[:600])
        t2.join(30); t3.join(30); t4.join(30); t5.join(30)
        self.assertEqual(self.engine.full_latches, 1, "only the first arrival was refused; the rest queued")
        self.assertEqual(self.engine.full_queued, 3, self.digest())   # three queued behind that one refusal
        for out, k in ((c, "c"), (d, "d"), (e, "e")):
            self.assertEqual(out[k][0], "ok", out)

    # ---- (d) a refusal with nothing active is still a 503 -----------------------------------------------------
    def test_d_a_refusal_with_no_slot_active_is_still_a_503(self):
        self.start(batch=3, extra=["--refuse-bgen"])
        a, t1 = self.send("a", "TAGA LONGREPLY", 60)                  # solo, then promoted to a slot
        time.sleep(0.15)
        b, t2 = self.send("b", "TAGB", 12)                            # the arrival that promotes it
        t1.join(30); t2.join(30)
        self.assertEqual(a["a"][0], "http", a)
        self.assertEqual(a["a"][1], 503, a)
        self.assertIn("overloaded", a["a"][2].lower(), a)
        self.assertEqual(a["a"][3].get("Retry-After"), "1", a)
        self.assertEqual(b["b"][0], "ok", b)                          # the engine is alive and answers the next one
        self.assertEqual(self.engine.full_latches, 0, self.digest())  # nothing was active: no latch, fail-fast
        self.assertFalse(self.engine.engine_full)
        self.assertTrue(self.engine.alive())

    # ---- (e) arrivals past --max-queue are still 429 --------------------------------------------------------
    def test_e_arrivals_past_max_queue_are_429(self):
        self.start(batch=2, max_queue=1)                              # admission limit = 2 slots + 1 queued
        got = []
        for k, text in (("a", "TAGA LONGREPLY"), ("b", "TAGB LONGREPLY"),
                        ("c", "TAGC LONGREPLY"), ("d", "TAGD LONGREPLY")):
            out, t = self.send(k, text, 60)
            got.append((k, out, t))
            time.sleep(0.1)
        for _, _, t in got:
            t.join(30)
        codes = {k: (o[k][0], o[k][1] if o[k][0] == "http" else 200) for k, o, _ in got}
        refused = [k for k, v in codes.items() if v[0] == "http"]
        self.assertEqual(refused, ["d"], codes)
        self.assertEqual(codes["d"][1], 429, codes)
        body = [o[k][2] for k, o, _ in got if k == "d"][0]
        self.assertIn("admission_full", body, body)
        self.assertEqual(self.svc.http_refusals["429"], 1, self.svc.http_refusals)

    # ---- (f) --max-queue 0 keeps the strict fail-fast -------------------------------------------------------
    def test_f_max_queue_zero_never_queues_behind_a_full_engine(self):
        self.start(batch=3, max_queue=0, extra=["--refuse-active", "2"])
        self.assertFalse(self.engine.queue_latch)                     # --max-queue 0: the latch is off
        a1, t1 = self.send("a1", "TAGA LONGREPLY", 60)
        a2, t2 = self.send("a2", "TAGB LONGREPLY", 60)
        self.assertTrue(self.wait_for("BGEN", 2), self.digest())
        b, t3 = self.send("b", "TAGC", 12)                            # passes the HTTP gate (limit = 3 slots)
        t3.join(30)
        self.assertEqual(b["b"][0], "http", b)                        # refused now, not queued
        self.assertEqual(b["b"][1], 503, b)
        self.assertEqual(self.engine.full_latches, 0, self.digest())
        self.assertFalse(self.engine.engine_full)
        t1.join(30); t2.join(30)

    def test_f_max_queue_zero_answers_the_fourth_arrival_with_429(self):
        self.start(batch=1, max_queue=0)                              # one slot, no queue at all
        a, t1 = self.send("a", "TAGA LONGREPLY", 60)
        time.sleep(0.2)
        b, t2 = self.send("b", "TAGB LONGREPLY", 60)
        t2.join(30)
        self.assertEqual(b["b"][0], "http", b)
        self.assertEqual(b["b"][1], 429, b)                           # never queued: the flood arm's fail-fast
        self.assertIn("admission_full", b["b"][2], b)
        t1.join(30)
        self.assertEqual(a["a"][0], "ok", a)


if __name__ == "__main__":
    unittest.main()
