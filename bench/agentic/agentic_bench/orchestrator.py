"""orchestrator.py - spawns the client workers, runs the test matrix, writes JSONL.

Run styles (owner-approved design):
  closed  - fixed C client workers, each looping agentic sessions with think time;
            saturating. Primary style.
  open    - Poisson arrivals, unbounded workers (capped), to find the max sustainable
            RPS by ramping the arrival rate until the SLO breaks.
  burst   - C jumps 1 -> 16 -> 1 (configurable phases): scheduling under spikes.
  soak    - long run (default 1 h) at ~70% of the knee's throughput.

Per cell: warmup requests are discarded (phase="warmup" in the JSONL, excluded from the
aggregate), then the cell runs to steady state (>= min_steady_requests OR >=
min_steady_s STEADY-PHASE seconds - the time clock starts at the first record beyond
warmup, never mid-warmup). Repeats: each cell runs `repeats` times; the report quotes
the median.

Everything lands in results/<run_id>/: per-cell JSONL (one request per line), per-repeat
summaries, the server-metrics samples, canary and invariance results, and the manifest.
"""
from __future__ import annotations

import itertools
import json
import os
import random
import threading
import time

from . import canaries as can
from . import workload as wl
from .client import Client, Outcome
from .config import BenchConfig
from .metrics import (MetricsSampler, RecordStore, capability_curve, client_side_split,
                      evaluate_slo, find_knee, median_of_summaries, prefill_decode_split,
                      summarize)
from .tokenizer_bridge import messages_token_count

_seq = itertools.count(1)

# Hang watchdog (ms01 v0.1.0 baseline crash, 2026-12-18): every threaded drain -
# canary lanes, closed-cell workers, invariance workers, open-loop request threads -
# is bounded by ONE shared wall-clock deadline of request_timeout_s + JOIN_SLACK_S
# from drain start. The client's own socket timeout (one per read) cannot bound a
# livelocked engine that keeps the connection alive (SSE keep-alives reset it per
# read): this deadline does. Threads still alive at the deadline are abandoned
# (daemon threads - Python cannot kill them) and the abandonment is RECORDED
# (canary timeout rows + anomaly marker / abandoned counts in the summaries),
# never silently dropped. The old per-thread join(timeout=...) waited up to the
# full budget PER thread: hours when every lane/worker hung.
JOIN_SLACK_S = 30.0


def _join_all(threads: list, deadline: float) -> int:
    """Join every thread under ONE shared wall-clock deadline: the drain stays bounded
    even when every thread hangs. Returns the number of threads still alive at the
    deadline - the abandoned workers the caller must record, never silently drop."""
    alive = 0
    for t in threads:
        t.join(timeout=max(0.0, deadline - time.time()))
        if t.is_alive():
            alive += 1
    return alive


class RunPaths:
    """Where a run's artifacts live."""

    def __init__(self, root: str, run_id: str):
        self.root = root
        self.run_id = run_id
        self.dir = os.path.join(root, run_id)
        os.makedirs(os.path.join(self.dir, "cells"), exist_ok=True)
        os.makedirs(os.path.join(self.dir, "metrics"), exist_ok=True)

    def cell_jsonl(self, tag: str, repeat: int) -> str:
        return os.path.join(self.dir, "cells", f"{tag}.r{repeat}.jsonl")

    def cell_summary(self, tag: str, repeat: int) -> str:
        return os.path.join(self.dir, "cells", f"{tag}.r{repeat}.summary.json")

    def cell_metrics(self, tag: str, repeat: int) -> str:
        return os.path.join(self.dir, "metrics", f"{tag}.r{repeat}.json")

    def write(self, name: str, obj) -> str:
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1, default=str)
        return path


class JsonlWriter:
    """Append-only JSONL with a lock (workers add records as requests finish).

    close() is idempotent and write() after close is a guarded no-op (counted in
    `dropped`): a late in-flight worker can never crash the run with a write to a
    closed file. Callers drain their workers before closing - this is the second line
    of defense, and `dropped` stays 0 when the drain works.
    """

    def __init__(self, path: str):
        self._f = open(path, "a", encoding="utf-8")
        self._lock = threading.Lock()
        self._closed = False
        self.dropped = 0

    def write(self, obj: dict):
        line = json.dumps(obj, default=str, ensure_ascii=False)
        with self._lock:
            if self._closed:
                self.dropped += 1
                return
            self._f.write(line + "\n")
            self._f.flush()

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._f.close()


class Orchestrator:
    def __init__(self, cfg: BenchConfig, client: Client, counter=None, paths: RunPaths | None = None):
        self.cfg = cfg
        self.client = client
        self.counter = counter
        self.paths = paths
        self.results: list = []            # per-repeat cell summaries (median applied later)
        self.canary_results: dict = {}
        self.invariance_results: dict = {}
        self._stop = threading.Event()
        # Context headroom guard (run_suite sets this from the server probe): a session
        # stops planning turns once the next prompt would exceed the engine's context
        # length - the fixed-128k cell fills the whole window on turn 0, and growth
        # turns past it would only earn refusals. 0 = unknown / guard off.
        self.context_limit: int = 0
        self._ctx_guard_stops = 0
        self._ctx_guard_lock = threading.Lock()

    # ================================================================== manifest
    def write_manifest(self, extra: dict | None = None):
        probe = self.client.probe()
        man = {"run_id": self.paths.run_id, "config": self.cfg.to_dict(),
               "server_probe": probe, "time": time.time(),
               "python": __import__("sys").version.split()[0]}
        if extra:
            man.update(extra)
        self.paths.write("manifest.json", man)
        return man

    # ================================================================== one closed cell
    def run_closed_cell(self, tag: str, size: int, C: int, mode: str, repeat: int,
                        style: str = "closed", duration_gate_s: float = 0.0,
                        prefix: dict | None = None) -> dict:
        """One (size, C, mode, repeat) closed-loop cell. Returns the repeat's summary."""
        cfg = self.cfg
        jsonl_path = self.paths.cell_jsonl(tag, repeat)
        writer = JsonlWriter(jsonl_path)
        store = RecordStore(warmup=cfg.run.warmup_requests)
        sampler = MetricsSampler(self.client, cfg.run.metrics_poll_s)
        cell = {"cell": tag, "size": size, "C": C, "style": style, "mode": mode,
                "repeat": repeat, "jsonl": jsonl_path}
        t_cell0 = time.time()
        with self._ctx_guard_lock:
            guard0 = self._ctx_guard_stops
        sampler.start()
        stop = threading.Event()
        abandoned = 0
        try:
            workers = [threading.Thread(target=self._closed_worker,
                                        args=(tag, size, C, mode, w, store, writer, stop, prefix),
                                        daemon=True) for w in range(C)]
            for t in workers:
                t.start()
            self._gate_monitor(stop, store, t_cell0, duration_gate_s)
            stop.set()
            # Hang watchdog: ONE shared wall-clock deadline for the whole worker drain
            # (the old per-thread join could block the cell for C x (timeout + slack)
            # when every worker hung). Workers still alive at the deadline are
            # abandoned and counted in the summary - never silent.
            deadline = time.time() + cfg.run.request_timeout_s + JOIN_SLACK_S
            abandoned = _join_all(workers, deadline)
        finally:
            sampler.stop()
            writer.close()

        records = store.snapshot()
        steady = [r for r in records if r.get("phase") == "steady"]
        summary = summarize(steady, cell)
        summary["cell"] = tag
        summary["records_total"] = len(records)
        summary["records_warmup"] = len(records) - len(steady)
        summary["workers_abandoned"] = abandoned
        with self._ctx_guard_lock:
            summary["context_guard_stops"] = self._ctx_guard_stops - guard0
        # Workload-correctness facts (needle QC, degeneracy, realized fixed size) read EVERY
        # record, warmup included: turn-0 prompts - the only needle carriers and the only
        # realized-size samples - usually land in warmup, and a degenerate output is a
        # degenerate output whatever the phase. Perf metrics above stay steady-only.
        quality = summarize(records, cell)
        summary["needle"] = quality["needle"]
        summary["degeneracy"] = quality["degeneracy"]
        summary["finish_reasons"] = quality["finish_reasons"]
        # server-side facts (graceful: None when /metrics did not answer)
        summary["server_metrics"] = sampler.summarize()
        totals_delta = sampler.totals_delta(t_cell0, time.time())
        split = prefill_decode_split(totals_delta) or client_side_split(steady)
        summary["prefill_tok_s"] = split.get("prefill_tok_s")
        summary["decode_tok_s"] = split.get("decode_tok_s")
        summary["split_source"] = split.get("source")
        # growth-mode context distribution (fixed mode records a constant by construction)
        if mode == "growth":
            ctxs = [r.get("prompt_tokens") for r in steady if r.get("prompt_tokens")]
            summary["context_tokens"] = {"min": min(ctxs) if ctxs else None,
                                         "max": max(ctxs) if ctxs else None,
                                         "turns_recorded": len(ctxs)}
        # realized fixed-size check: what the engine actually read on turn 0 (any phase)
        if mode == "fixed":
            t0s = [r.get("prompt_tokens") for r in records
                   if r.get("turn") == 0 and r.get("prompt_tokens")]
            summary["realized_prompt_tokens_p50"] = _median_or_none(t0s)
            summary["realized_vs_planned"] = ((summary["realized_prompt_tokens_p50"] - size)
                                              if summary["realized_prompt_tokens_p50"] else None)
        passed, violations = evaluate_slo(summary, cfg.slo)
        summary["slo_pass"] = passed
        summary["slo_violations"] = violations
        self.paths.write(os.path.relpath(self.paths.cell_summary(tag, repeat), self.paths.dir), summary)
        self.paths.write(os.path.relpath(self.paths.cell_metrics(tag, repeat), self.paths.dir),
                         {"samples": sampler.samples[-200:], "summary": sampler.summarize()})
        self.results.append(summary)
        return summary

    def _gate_monitor(self, stop: threading.Event, store: RecordStore, t0: float,
                      duration_gate_s: float):
        """Set stop when the steady-state gate (or a duration gate / hard ceiling) trips.

        The steady TIME gate measures elapsed time in the STEADY phase: its clock is the
        first record beyond warmup_requests (when steady_n becomes 1), and it never fires
        while the cell is still in warmup (steady_n == 0 with warmup_requests > 0). The
        old cell-start clock ended cells mid-warmup on a slow engine (ms01 v0.1.0:
        ~37 s/request at 4k C=1 tripped the default 300 s gate at request ~8, all
        warmup -> zero steady records). The REQUEST gate (steady_n >= min_steady_requests)
        is unchanged. A zero-warmup cell (warmup_requests == 0) has no warmup phase to
        protect: before its first record it keeps the from-cell-start clock, so cells
        that can produce no records at all (e.g. every turn stopped by the context
        headroom guard) still end instead of hanging. duration_gate_s (burst phases /
        soak) deliberately bounds the WHOLE cell from t0 and overrides both steady
        gates; max_cell_s stays a from-cell-start hard ceiling."""
        cfg = self.cfg
        t_steady0 = None                       # when steady_n first reached 1 (None before)
        while not stop.is_set():
            n = len(store.records)
            steady_n = max(0, n - cfg.run.warmup_requests)
            now = time.time()
            if steady_n >= 1 and t_steady0 is None:
                t_steady0 = now
            if duration_gate_s > 0:
                if now - t0 >= duration_gate_s:
                    break
            elif steady_n >= cfg.run.min_steady_requests:
                break
            elif t_steady0 is not None:
                # the steady-phase clock: it started at the first record past warmup
                if now - t_steady0 >= cfg.run.min_steady_s:
                    break
            elif cfg.run.warmup_requests <= 0 and now - t0 >= cfg.run.min_steady_s:
                # zero-warmup cell with no records yet: nothing to warm up, keep the
                # from-cell-start clock so record-starved cells still end (no hang)
                break
            if cfg.run.max_cell_s and now - t0 >= cfg.run.max_cell_s:
                break
            stop.wait(0.25)
        stop.set()          # the gate tripped: make the "set stop" contract explicit

    def _closed_worker(self, tag, size, C, mode, wid, store, writer, stop, prefix):
        cfg = self.cfg
        # crc32, not hash(): Python's string hash is salted per process and would make
        # worker seeds unreproducible across runs.
        import zlib
        rnd = random.Random((cfg.seed * 1000003) ^ (wid * 9176 + zlib.crc32(tag.encode()) & 0xffff))
        sess_idx = 0
        while not stop.is_set():
            try:
                plan = wl.plan_session(cfg, tag, wid, sess_idx, mode, size, self.counter)
            except Exception as e:
                store.add({"status": "error:plan", "error": str(e), "cell": tag, "worker": wid,
                           "phase": "steady", "t_start": time.time()})
                return
            self._play_session(tag, size, C, mode, wid, sess_idx, plan, store, writer, stop, prefix)
            sess_idx += 1
            if stop.is_set():
                break
            lo, hi = cfg.workload.think_time_s
            if hi > 0:
                stop.wait(rnd.uniform(lo, hi))

    def _context_fits(self, msgs: list) -> bool:
        """True when the message list fits the engine's context (guard off -
        context_limit == 0 or no counter - everything fits). The count is the
        configured counter's: ServerCountCounter counts the rendered conversation
        exactly (a cheap probe that does not run the model); the local counters
        estimate. A counting failure must never stall the bench: it fits."""
        limit = self.context_limit
        if not limit or self.counter is None:
            return True
        sys_text = next((m.get("content") for m in msgs if m.get("role") == "system"), "")
        body = [m for m in msgs if m.get("role") != "system"]
        try:
            est = messages_token_count(self.counter, body, sys_text or "")
        except Exception:
            return True
        return est <= limit

    def _play_session(self, tag, size, C, mode, wid, sess_idx, plan, store, writer, stop, prefix):
        cfg = self.cfg
        rnd = random.Random(plan.seed ^ 0x5eed)
        history: list = []
        for t, turn in enumerate(plan.turns):
            if stop.is_set():
                break
            history.append({"role": "user", "content": turn.user_text})
            msgs = plan.messages(history)
            if not self._context_fits(msgs):
                # Context headroom guard: this turn's prompt would exceed the engine's
                # context length (e.g. a fixed-128k cell whose turn 0 already fills the
                # window). Stop the session's turns HERE instead of feeding the engine
                # prompts it would have to refuse.
                with self._ctx_guard_lock:
                    self._ctx_guard_stops += 1
                break
            t_start = time.time()
            outcome = self.client.chat(msgs, turn.max_tokens)
            rec = self._record(tag, size, C, mode, wid, sess_idx, t, turn, outcome, t_start, prefix)
            store.add(rec)
            writer.write(rec)
            if outcome.status != "ok":
                break                          # a failed turn ends the session; the worker starts a new one
            content = outcome.content
            if outcome.tool_calls and not content:
                content = json.dumps(outcome.tool_calls)
            if not content and outcome.reasoning_content:
                content = outcome.reasoning_content
            history.append({"role": "assistant", "content": content or "(empty)"})
            lo, hi = cfg.workload.turn_gap_s
            if hi > 0 and not stop.is_set():
                stop.wait(rnd.uniform(lo, hi))

    def _record(self, tag, size, C, mode, wid, sess_idx, t, turn, outcome: Outcome,
                t_start: float, prefix: dict | None) -> dict:
        cfg = self.cfg
        rec = {
            "run_id": self.paths.run_id, "cell": tag, "size": size, "C": C,
            "style": prefix.get("style", "closed") if prefix else "closed",
            "mode": mode, "repeat": prefix.get("repeat", 0) if prefix else 0,
            "worker": wid, "session": sess_idx, "turn": t, "turn_kind": turn.kind,
            "kind": "workload",
            "ts": t_start, "t_start": t_start,
            "ttft_s": outcome.ttft_s, "wall_s": outcome.wall_s, "tpot_s": outcome.tpot_s,
            "max_gap_s": outcome.max_gap_s,
            "prompt_tokens": outcome.prompt_tokens, "completion_tokens": outcome.completion_tokens,
            "cached_tokens": outcome.cached_tokens,
            "finish_reason": outcome.finish_reason, "status": outcome.status,
            "error": outcome.error or None,
            "planned_max_tokens": turn.max_tokens, "planned_size": size if mode == "fixed" else None,
            "content_head": (outcome.content or "")[:160],
        }
        if cfg.capability.degeneracy and outcome.status == "ok":
            min_exp = turn.max_tokens if turn.kind == "reason" else None
            rec["degeneracy"] = can.detect_degeneracy(outcome.content, outcome.finish_reason,
                                                      outcome.completion_tokens, min_exp,
                                                      reasoning=outcome.reasoning_content,
                                                      tool_calls=outcome.tool_calls)
        if turn.needle and outcome.status == "ok":
            rec["needle"] = turn.needle
            rec["needle_ok"] = turn.needle in (outcome.content or "")
        return rec

    # ================================================================== repeats + medians
    def run_cell_repeats(self, tag, size, C, mode, style="closed", duration_gate_s=0.0) -> dict:
        """Run one cell `repeats` times; store every repeat's summary; return the median."""
        per_repeat = []
        for r in range(self.cfg.run.repeats):
            s = self.run_closed_cell(tag, size, C, mode, r, style=style,
                                     duration_gate_s=duration_gate_s,
                                     prefix={"style": style, "repeat": r})
            per_repeat.append(s)
        med = median_of_summaries(per_repeat)
        med["cell"] = tag
        med["per_repeat"] = [{"repeat": i, "throughput_tok_s": s.get("throughput_tok_s"),
                              "ttft_p95_s": s.get("ttft_p95_s"), "tpot_p95_ms": s.get("tpot_p95_ms"),
                              "error_rate": s.get("error_rate"), "slo_pass": s.get("slo_pass")}
                             for i, s in enumerate(per_repeat)]
        return med

    # ================================================================== open loop
    def run_open_cell(self, tag: str, size: int, mode: str, rate: float, window_s: float,
                      min_requests: int, repeat: int = 0) -> dict:
        """One open-loop Poisson arrival run at `rate` requests/second (single-turn
        requests: the RPS question is about arrival handling, not session depth).

        The probes are SHORT, unsized prompts, labelled `sizing: "unsized"` in every
        record and in the summary: padding each arrival to the cell's size would cost
        a count probe per request at exactly the rates this style stresses, and the
        open loop answers "what arrival rate can the engine sustain", not "how does a
        padded context behave" (that is the closed matrix's job).

        Every launched request thread is tracked and JOINED before the JSONL writer
        closes - the old code closed the writer under in-flight daemon threads. The
        writer also guards writes after close (`dropped`), but the drain is what keeps
        the JSONL complete.
        """
        cfg = self.cfg
        jsonl_path = self.paths.cell_jsonl(tag, repeat)
        writer = JsonlWriter(jsonl_path)
        store = RecordStore()
        sampler = MetricsSampler(self.client, cfg.run.metrics_poll_s)
        cell = {"cell": tag, "size": size, "C": None, "style": "open", "mode": mode,
                "repeat": repeat, "jsonl": jsonl_path, "offered_rps": rate,
                "sizing": "unsized"}
        stop = threading.Event()
        inflight = {"n": 0}
        inflight_lock = threading.Lock()
        offered = {"n": 0}
        req_threads: list = []
        req_lock = threading.Lock()
        t0 = time.time()
        sampler.start()

        def one_request(i: int):
            with inflight_lock:
                if inflight["n"] >= cfg.open_loop.max_inflight:
                    return
                inflight["n"] += 1
            try:
                t_start = time.time()
                out = self.client.chat([{"role": "user",
                                         "content": f"Open-loop probe {i}: acknowledge in one word."}],
                                       max_tokens=32)
                rec = {"run_id": self.paths.run_id, "cell": tag, "size": size, "C": None,
                       "style": "open", "mode": mode, "repeat": repeat, "kind": "open",
                       "sizing": "unsized",
                       "worker": None, "session": i, "turn": 0, "turn_kind": "reason",
                       "offered_ts": t0 + (i / max(rate, 1e-9)),
                       "ts": t_start, "t_start": t_start,
                       "ttft_s": out.ttft_s, "wall_s": out.wall_s, "tpot_s": out.tpot_s,
                       "prompt_tokens": out.prompt_tokens, "completion_tokens": out.completion_tokens,
                       "cached_tokens": out.cached_tokens, "finish_reason": out.finish_reason,
                       "status": out.status, "error": out.error or None,
                       "content_head": (out.content or "")[:80]}
                store.add(rec)
                writer.write(rec)
            finally:
                with inflight_lock:
                    inflight["n"] -= 1

        def arrivals():
            rnd = random.Random(cfg.seed + repeat)
            i = 0
            next_t = t0
            while not stop.is_set():
                now = time.time()
                if now < next_t:
                    stop.wait(min(0.05, next_t - now))
                    continue
                offered["n"] += 1
                t = threading.Thread(target=one_request, args=(i,), daemon=True)
                with req_lock:
                    req_threads.append(t)
                t.start()
                i += 1
                next_t += rnd.expovariate(rate)

        at = threading.Thread(target=arrivals, daemon=True)
        at.start()
        # run until the window elapsed AND enough requests landed (or a hard 2x ceiling)
        deadline = t0 + 2.0 * window_s
        while time.time() < deadline:
            n = len(store.records)
            if time.time() - t0 >= window_s and n >= min_requests:
                break
            time.sleep(0.25)
        stop.set()
        at.join(timeout=5)
        # DRAIN: every launched request must finish before the JSONL writer closes, or
        # a late worker would write to a closed file (and the JSONL would lose records
        # the run counted). The drain is bounded by ONE shared wall-clock deadline (the
        # hang watchdog, same mechanism as the closed-cell join): a hung request is
        # daemon-threaded and is abandoned at the deadline, counted in the summary -
        # the run never blocks for hours on it.
        with req_lock:
            pending = list(req_threads)
        deadline = time.time() + cfg.run.request_timeout_s + JOIN_SLACK_S
        abandoned = _join_all(pending, deadline)
        sampler.stop()
        writer.close()

        records = store.snapshot()
        span = max(1e-9, time.time() - t0)
        ok = [r for r in records if r.get("status") == "ok"]
        refused = [r for r in records if r.get("status") in ("error:429", "error:503")]
        summary = dict(cell)
        summary.update({
            "requests": len(records), "requests_ok": len(ok),
            "errors": len(records) - len(ok),
            "refusals": len(refused),
            "refusals_429": sum(1 for r in refused if r.get("status") == "error:429"),
            "refusals_503": sum(1 for r in refused if r.get("status") == "error:503"),
            "error_rate": ((len(records) - len(ok)) / len(records)) if records else None,
            "offered": offered["n"], "completed": len(records),
            "jsonl_dropped": writer.dropped,
            "requests_abandoned": abandoned,
            "completions_per_s": len(records) / span,
            "output_tokens": sum(r.get("completion_tokens") or 0 for r in records),
            "throughput_tok_s": sum(r.get("completion_tokens") or 0 for r in records) / span,
            "ttft_p50_s": _pct([r.get("ttft_s") for r in ok], 50),
            "ttft_p95_s": _pct([r.get("ttft_s") for r in ok], 95),
            "tpot_p95_ms": (_pct([r.get("tpot_s") for r in ok], 95) or 0) * 1000
            if any(r.get("tpot_s") is not None for r in ok) else None,
            "window_s": span,
        })
        passed, violations = evaluate_slo(summary, cfg.slo)
        summary["slo_pass"] = passed
        summary["slo_violations"] = violations
        self.results.append(summary)
        return summary

    def find_max_rps(self, size: int, mode: str) -> dict:
        """Ramp the arrival rate until the SLO breaks; the max sustainable RPS is the last
        rate that passed. Returns {"max_rps": ..., "rates": [...]}"."""
        cfg = self.cfg
        rates = []
        rate = cfg.open_loop.start_rps
        best = None
        while rate < 1e6:
            tag = self.cfg.cell_tag(size, 0, "open", mode)
            s = self.run_open_cell(tag, size, mode, rate, cfg.open_loop.window_s,
                                   cfg.open_loop.min_requests, repeat=len(rates))
            rates.append({"rate": rate, "slo_pass": s["slo_pass"],
                          "error_rate": s.get("error_rate"),
                          "ttft_p95_s": s.get("ttft_p95_s"),
                          "completions_per_s": s.get("completions_per_s"),
                          "violations": s.get("slo_violations")})
            if s["slo_pass"]:
                best = rate
            else:
                break
            rate *= cfg.open_loop.ramp_factor
        return {"size": size, "mode": mode, "max_rps": best, "rates": rates,
                "sizing": "unsized"}

    # ================================================================== burst
    def run_burst(self, size: int, mode: str) -> dict:
        """C jumps through cfg.burst.phases (default 1 -> 16 -> 1), each phase for its
        duration. Per-phase summaries + the TTFT degradation of the spike phase."""
        phases = []
        for i, (c, dur) in enumerate(self.cfg.burst.phases):
            tag = f"burst-{size // 1024}k-phase{i}-C{c}"
            s = self.run_closed_cell(tag, size, int(c), mode, 0, style="burst",
                                     duration_gate_s=float(dur))
            phases.append({"phase": i, "C": int(c), "duration_s": dur, "summary": s})
        base = phases[0]["summary"].get("ttft_p95_s")
        spike = max((p["summary"].get("ttft_p95_s") or 0) for p in phases[1:-1]) if len(phases) > 2 else None
        out = {"size": size, "mode": mode, "phases": phases,
               "ttft_p95_baseline_s": base, "ttft_p95_spike_s": spike,
               "ttft_spike_ratio": (spike / base) if (spike and base) else None}
        self.results.append(out)
        return out

    # ================================================================== soak
    def run_soak(self, size: int, mode: str, c: int | None = None) -> dict:
        """Long run at the soak C (default: the fallback from config, or the capability
        curve's knee C when a curve is supplied). Latency drift is bucketed at report time."""
        cfg = self.cfg
        c = c or cfg.soak.fallback_c
        tag = f"soak-{size // 1024}k-C{c}"
        s = self.run_closed_cell(tag, size, c, mode, 0, style="soak",
                                 duration_gate_s=cfg.soak.duration_s)
        out = {"size": size, "mode": mode, "C": c, "duration_s": cfg.soak.duration_s,
               "summary": s}
        self.results.append(out)
        return out

    # ================================================================== canaries
    def run_canary_battery(self, sizes: list, c: int = 1) -> dict:
        """Known-answer prompts at each size, run UNDER concurrency `c`: `c` worker
        lanes each execute the full battery, so up to `c` canary requests are in flight
        at once (the C=1 pass is the baseline the matrix compares against).

        Results MERGE into canary_results[str(c)]: a later battery at the same c adds
        its sizes instead of clobbering the earlier ones (the old code replaced the
        whole per-c dict, so the second size at a given C erased the first).

        A battery whose lanes hit the wall-clock deadline (_canary_lanes) is marked
        with an explicit anomaly ("lane_timeout" + the timed-out lane ids) on top of
        its per-job status="timeout" rows: results and the report surface the hang
        honestly instead of a silently empty battery (pass_rate None)."""
        cfg = self.cfg
        out = {}
        for size in sizes:
            rows, timed_out = self._canary_lanes(size, c)
            entry = {"c": c, "rows": rows,
                     "pass_rate": sum(1 for r in rows if r["pass"]) / len(rows) if rows else None}
            if timed_out:
                entry["anomaly"] = "lane_timeout"
                entry["timed_out_lanes"] = timed_out
            out[size] = entry
        self.canary_results.setdefault(str(c), {}).update(out)
        return out

    def _canary_lanes(self, size: int, c: int) -> tuple:
        """The battery (needle + QA canaries) executed on max(1, c) concurrent lanes.

        Hang watchdog (ms01 v0.1.0 baseline crash, 2026-12-18): the drain is bounded by
        ONE shared wall-clock deadline (request_timeout_s + JOIN_SLACK_S from battery
        start) - the client's per-read socket timeout cannot bound it, because a
        livelocked engine that keeps the connection alive (SSE keep-alives) resets it
        per read. Lanes still inside client.chat at the deadline are abandoned (daemon
        threads) and every job they had not completed gets an explicit status="timeout"
        row, so a hung engine fails the battery promptly with marked rows instead of
        blocking the run for hours and returning silently empty rows (the old code's
        join expired with zero rows appended -> pass_rate None -> the canary print
        crashed). Returns (rows, timed_out_lanes).
        """
        cfg = self.cfg
        prompt, code, realized = can.needle_canary(size, cfg.seed + size, self.counter)
        jobs = [("needle", [{"role": "user", "content": prompt}], 64, code, size, realized)]
        for q, expected in can.QA_CANARIES:
            jobs.append(("qa", [{"role": "user", "content": q}], 96, expected, size, None))
        lanes = max(1, int(c))
        rows_by_lane: list = [[] for _ in range(lanes)]
        abandoned = [False] * lanes        # deadline passed: a late lane drops its row
        lock = threading.Lock()

        def lane(lid: int):
            for family, msgs, mt, expected, sz, realized in jobs:
                o = self.client.chat(msgs, max_tokens=mt)
                ok = o.status == "ok" and can.check_canary_answer(o.content, expected)
                row = {"family": family, "size": sz, "expected": expected, "lane": lid,
                       "status": o.status, "pass": bool(ok),
                       "content_head": (o.content or "")[:80]}
                if family == "needle":
                    row.update({"planned_tokens": sz, "realized_tokens": realized,
                                "prompt_tokens": o.prompt_tokens})
                with lock:
                    if abandoned[lid]:
                        return              # the battery already recorded a timeout row
                    rows_by_lane[lid].append(row)

        ts = [threading.Thread(target=lane, args=(lid,), daemon=True) for lid in range(lanes)]
        t_start = time.time()
        for t in ts:
            t.start()
        deadline = t_start + cfg.run.request_timeout_s + JOIN_SLACK_S
        for t in ts:
            t.join(timeout=max(0.0, deadline - time.time()))
        timed_out: list = []
        with lock:
            timed_out = [lid for lid in range(lanes)
                         if ts[lid].is_alive() and len(rows_by_lane[lid]) < len(jobs)]
            for lid in timed_out:
                abandoned[lid] = True
                done = len(rows_by_lane[lid])
                for family, _msgs, _mt, expected, sz, realized in jobs[done:]:
                    row = {"family": family, "size": sz, "expected": expected, "lane": lid,
                           "status": "timeout", "pass": False,
                           "error": (f"canary lane abandoned at the battery deadline "
                                     f"({cfg.run.request_timeout_s + JOIN_SLACK_S:.0f}s)"),
                           "content_head": ""}
                    if family == "needle":
                        row.update({"planned_tokens": sz, "realized_tokens": realized,
                                    "prompt_tokens": None})
                    rows_by_lane[lid].append(row)
        return [row for lane_rows in rows_by_lane for row in lane_rows], timed_out

    def compare_canaries(self, baseline: dict, current: dict) -> dict:
        """Canary pass-rate degradation vs the C=1 baseline (per size).

        A comparison with no usable data - either side's pass_rate is None, or either
        battery carries an anomaly marker (lane timeout: the engine never answered) -
        gets drop=None, pass=False and the anomaly marker, never a coerced 0 treated
        as a real drop (the old `or 0` silently turned "no data" into a verdict: a
        missing baseline even claimed a vacuous OK). The print/report render such an
        entry as UNKNOWN, never OK or DEGRADED."""
        out = {}
        for size_s, cur in current.items():
            size = int(size_s)
            base = baseline.get(str(size)) or baseline.get(size)
            if not base:
                continue
            tol = self.cfg.capability.canary_tolerance
            base_pr, cur_pr = base.get("pass_rate"), cur.get("pass_rate")
            anomaly = cur.get("anomaly") or base.get("anomaly")
            no_data = base_pr is None or cur_pr is None
            drop = None if (anomaly or no_data) else (base_pr - cur_pr)
            entry = {"baseline_pass_rate": base_pr, "pass_rate": cur_pr,
                     "drop": drop,
                     "pass": bool(drop is not None and drop <= tol + 1e-9)}
            if anomaly or no_data:
                entry["anomaly"] = anomaly or "no_canary_data"
            out[size] = entry
        return out

    # ================================================================== invariance
    def run_invariance(self, size: int, mode: str = "growth") -> dict:
        """Greedy + fixed seed: the same prompts alone (C=1) vs under load (C=invariance_c).
        Divergence is the finding; the check exists to see batch-invariance drift.

        The load side runs `invariance_c` worker lanes EVEN WHEN there are fewer prompts
        than lanes: every lane executes the full prompt list, so the reported C is the
        concurrency actually executed (the old code capped workers at min(invariance_c,
        prompt count) while still reporting C=invariance_c). `max_inflight` records the
        true measured peak; `prompts` counts the (lane, prompt) comparisons."""
        cfg = self.cfg
        comparisons = []
        prompts = []
        for i in range(cfg.capability.invariance_prompts):
            seed = cfg.seed + 777 + i
            q, code, _realized = can.needle_canary(size, seed, self.counter)
            prompts.append((q, code))
        # baseline: alone, greedy, fixed seed
        base_texts = []
        for q, _code in prompts:
            o = self.client.chat([{"role": "user", "content": q}], max_tokens=96,
                                 temperature=0.0, seed=cfg.seed)
            base_texts.append(o.content or "")
        # under load: every lane runs the full prompt list, so invariance_c lanes are
        # always in flight (invariance_c is the pool size / concurrency, NOT the prompt
        # count; fewer prompts than lanes saturate by replication, not by capping).
        n_workers = max(1, int(cfg.capability.invariance_c))
        loaded = [[""] * len(prompts) for _ in range(n_workers)]
        lock = threading.Lock()
        inflight = {"n": 0, "max": 0}
        inflight_lock = threading.Lock()

        def worker(wid: int):
            for i, (q, _code) in enumerate(prompts):
                with inflight_lock:
                    inflight["n"] += 1
                    inflight["max"] = max(inflight["max"], inflight["n"])
                try:
                    o = self.client.chat([{"role": "user", "content": q}], max_tokens=96,
                                         temperature=0.0, seed=cfg.seed)
                finally:
                    with inflight_lock:
                        inflight["n"] -= 1
                with lock:
                    loaded[wid][i] = o.content or ""

        ts = [threading.Thread(target=worker, args=(wid,), daemon=True)
              for wid in range(n_workers)]
        for t in ts:
            t.start()
        # Hang watchdog: ONE shared wall-clock deadline for the whole drain (as in
        # run_closed_cell); abandoned workers are counted in the result.
        deadline = time.time() + cfg.run.request_timeout_s + JOIN_SLACK_S
        abandoned = _join_all(ts, deadline)
        for wid in range(n_workers):
            for i in range(len(prompts)):
                comparisons.append(can.compare_invariance(base_texts[i], loaded[wid][i]))
        out = {"size": size, "c": cfg.capability.invariance_c, "workers": n_workers,
               "max_inflight": inflight["max"], "workers_abandoned": abandoned,
               **can.invariance_summary(comparisons)}
        self.invariance_results[str(size)] = out
        return out

    # ================================================================== cache warm vs cold
    def run_cache_warm_cold(self, size: int, C: int, mode: str = "growth") -> dict:
        """The SAME cell twice back to back (same tag -> same session seeds -> same prompts):
        pass 1 is cold (nothing cached), pass 2 warm (the engine's prefix/KV cache holds the
        sessions). The delta is the cache's worth.

        The pass summaries are persisted per cell but NOT folded into the matrix results
        (style="warmcold"): this is a special run, not a point on the capability curve."""
        tag = f"warmcold-{size // 1024}k-C{C}"
        n0 = len(self.results)
        cold = self.run_closed_cell(tag, size, C, mode, 0, style="warmcold",
                                    prefix={"style": "warmcold-cold", "repeat": 0})
        warm = self.run_closed_cell(tag, size, C, mode, 1, style="warmcold",
                                    prefix={"style": "warmcold-warm", "repeat": 1})
        del self.results[n0:]                       # the passes stay on disk, out of the matrix
        out = {"cell": tag, "style": "warmcold", "size": size, "C": C, "mode": mode,
               "cold": {"cache_hit_rate": cold.get("cache_hit_rate"),
                        "ttft_p50_s": cold.get("ttft_p50_s"),
                        "throughput_tok_s": cold.get("throughput_tok_s")},
               "warm": {"cache_hit_rate": warm.get("cache_hit_rate"),
                        "ttft_p50_s": warm.get("ttft_p50_s"),
                        "throughput_tok_s": warm.get("throughput_tok_s")}}
        self.results.append(out)
        return out


def _pct(xs, p):
    from .metrics import percentile
    return percentile(xs, p)


def _median_or_none(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2