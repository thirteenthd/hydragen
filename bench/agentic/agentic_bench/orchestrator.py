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
min_steady_s). Repeats: each cell runs `repeats` times; the report quotes the median.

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

_seq = itertools.count(1)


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
    """Append-only JSONL with a lock (workers add records as requests finish)."""

    def __init__(self, path: str):
        self._f = open(path, "a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, obj: dict):
        line = json.dumps(obj, default=str, ensure_ascii=False)
        with self._lock:
            self._f.write(line + "\n")
            self._f.flush()

    def close(self):
        with self._lock:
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
        sampler.start()
        stop = threading.Event()
        try:
            workers = [threading.Thread(target=self._closed_worker,
                                        args=(tag, size, C, mode, w, store, writer, stop, prefix),
                                        daemon=True) for w in range(C)]
            for t in workers:
                t.start()
            self._gate_monitor(stop, store, t_cell0, duration_gate_s)
            stop.set()
            for t in workers:
                t.join(timeout=cfg.run.request_timeout_s + 30)
        finally:
            sampler.stop()
            writer.close()

        records = store.snapshot()
        steady = [r for r in records if r.get("phase") == "steady"]
        summary = summarize(steady, cell)
        summary["cell"] = tag
        summary["records_total"] = len(records)
        summary["records_warmup"] = len(records) - len(steady)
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
        """Set stop when the steady-state gate (or a duration gate / hard ceiling) trips."""
        cfg = self.cfg
        while not stop.is_set():
            n = len(store.records)
            steady_n = max(0, n - cfg.run.warmup_requests)
            steady_s = time.time() - t0
            if duration_gate_s > 0:
                if steady_s >= duration_gate_s:
                    break
            elif steady_n >= cfg.run.min_steady_requests or steady_s >= cfg.run.min_steady_s:
                break
            if cfg.run.max_cell_s and time.time() - t0 >= cfg.run.max_cell_s:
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

    def _play_session(self, tag, size, C, mode, wid, sess_idx, plan, store, writer, stop, prefix):
        cfg = self.cfg
        rnd = random.Random(plan.seed ^ 0x5eed)
        history: list = []
        for t, turn in enumerate(plan.turns):
            if stop.is_set():
                break
            history.append({"role": "user", "content": turn.user_text})
            msgs = plan.messages(history)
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
                                                      outcome.completion_tokens, min_exp)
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
        requests: the RPS question is about arrival handling, not session depth)."""
        cfg = self.cfg
        jsonl_path = self.paths.cell_jsonl(tag, repeat)
        writer = JsonlWriter(jsonl_path)
        store = RecordStore()
        sampler = MetricsSampler(self.client, cfg.run.metrics_poll_s)
        cell = {"cell": tag, "size": size, "C": None, "style": "open", "mode": mode,
                "repeat": repeat, "jsonl": jsonl_path, "offered_rps": rate}
        stop = threading.Event()
        inflight = {"n": 0}
        inflight_lock = threading.Lock()
        offered = {"n": 0}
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
                threading.Thread(target=one_request, args=(i,), daemon=True).start()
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
        time.sleep(0.5)                        # let stragglers land in the JSONL
        sampler.stop()
        writer.close()

        records = store.snapshot()
        span = max(1e-9, time.time() - t0)
        ok = [r for r in records if r.get("status") == "ok"]
        summary = dict(cell)
        summary.update({
            "requests": len(records), "requests_ok": len(ok),
            "errors": len(records) - len(ok),
            "error_rate": ((len(records) - len(ok)) / len(records)) if records else None,
            "offered": offered["n"], "completed": len(records),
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
        return {"size": size, "mode": mode, "max_rps": best, "rates": rates}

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
        """Known-answer prompts at each size, run at concurrency `c` (the C=1 pass is the
        baseline the matrix compares against)."""
        cfg = self.cfg
        out = {}
        for size in sizes:
            rows = []
            prompt, code, realized = can.needle_canary(size, cfg.seed + size, self.counter)
            msgs = [{"role": "user", "content": prompt}]
            o = self.client.chat(msgs, max_tokens=64)
            ok = o.status == "ok" and can.check_canary_answer(o.content, code)
            rows.append({"family": "needle", "size": size, "expected": code,
                         "status": o.status, "pass": bool(ok),
                         "content_head": (o.content or "")[:80],
                         "planned_tokens": size, "realized_tokens": realized,
                         "prompt_tokens": o.prompt_tokens})
            for q, expected in can.QA_CANARIES:
                o = self.client.chat([{"role": "user", "content": q}], max_tokens=96)
                ok = o.status == "ok" and can.check_canary_answer(o.content, expected)
                rows.append({"family": "qa", "size": size, "question": q[:60],
                             "expected": expected, "status": o.status, "pass": bool(ok),
                             "content_head": (o.content or "")[:80]})
            out[size] = {"c": c, "rows": rows,
                         "pass_rate": sum(1 for r in rows if r["pass"]) / len(rows) if rows else None}
        self.canary_results[str(c)] = out
        return out

    def compare_canaries(self, baseline: dict, current: dict) -> dict:
        """Canary pass-rate degradation vs the C=1 baseline (per size)."""
        out = {}
        for size_s, cur in current.items():
            size = int(size_s)
            base = baseline.get(str(size)) or baseline.get(size)
            if not base:
                continue
            tol = self.cfg.capability.canary_tolerance
            drop = (base["pass_rate"] or 0) - (cur["pass_rate"] or 0)
            out[size] = {"baseline_pass_rate": base["pass_rate"], "pass_rate": cur["pass_rate"],
                         "drop": drop, "pass": drop <= tol + 1e-9}
        return out

    # ================================================================== invariance
    def run_invariance(self, size: int, mode: str = "growth") -> dict:
        """Greedy + fixed seed: the same prompts alone (C=1) vs under load (C=invariance_c).
        Divergence is the finding; the check exists to see batch-invariance drift."""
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
        # under load: the same prompts, executed by invariance_c concurrent workers
        # (invariance_c is the pool size / concurrency, NOT the prompt count)
        loaded_texts = [""] * len(prompts)
        lock = threading.Lock()
        queue = list(range(len(prompts)))
        qlock = threading.Lock()

        def worker():
            while True:
                with qlock:
                    if not queue:
                        return
                    i = queue.pop(0)
                q, _code = prompts[i]
                o = self.client.chat([{"role": "user", "content": q}], max_tokens=96,
                                     temperature=0.0, seed=cfg.seed)
                with lock:
                    loaded_texts[i] = o.content or ""

        n_workers = max(1, min(cfg.capability.invariance_c, len(prompts)))
        ts = [threading.Thread(target=worker, daemon=True) for _ in range(n_workers)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=cfg.run.request_timeout_s + 30)
        for i in range(len(prompts)):
            comparisons.append(can.compare_invariance(base_texts[i], loaded_texts[i]))
        out = {"size": size, "c": cfg.capability.invariance_c,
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