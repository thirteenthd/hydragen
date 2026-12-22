"""metrics.py - aggregation, capability curves, knee finding, SLO evaluation, and the
server-metrics sampler.

Percentile convention matches the repo's own benches (bench/m25_conc8_sweep.py `pct`):
sort, index = round(p/100 * (n-1)).

Everything degrades gracefully: a field the server does not expose (GPU telemetry on a
box without nvidia-smi, queue counters on an older engine, ...) is recorded as None and
the report marks it "unavailable" - the run never fails because a metric is missing.
"""
from __future__ import annotations

import math
import threading
import time


# ------------------------------------------------------------------ percentiles
def percentile(xs, p: float):
    """The repo convention: sorted, index round(p/100*(n-1)). None on empty."""
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    xs = sorted(xs)
    k = min(len(xs) - 1, int(round(p / 100.0 * (len(xs) - 1))))
    return xs[k]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def median(xs):
    return percentile(xs, 50)


# ------------------------------------------------------------------ request records
class RecordStore:
    """Thread-safe collector of per-request records for one cell (one repeat).

    `warmup` is the number of leading requests to flag phase="warmup" (discarded from the
    aggregate, kept in the JSONL so the warmup is auditable)."""

    def __init__(self, warmup: int = 0):
        self._lock = threading.Lock()
        self.warmup = warmup
        self.records: list = []
        self.t0 = time.time()

    def add(self, rec: dict):
        with self._lock:
            rec["_seq"] = len(self.records)
            rec["_t_rel"] = rec.get("t_start", time.time()) - self.t0
            rec["phase"] = "warmup" if rec["_seq"] < self.warmup else "steady"
            self.records.append(rec)

    def snapshot(self) -> list:
        with self._lock:
            return list(self.records)


# ------------------------------------------------------------------ aggregation
def summarize(records: list, cell: dict) -> dict:
    """Aggregate one cell's (steady-state) request records into the cell summary.

    `records` must already have warmup discarded by the caller (the phase flag is kept on
    each record for the JSONL, but summarization here is over what it is given).
    """
    ok = [r for r in records if r.get("status") == "ok"]
    errs = [r for r in records if r.get("status") not in ("ok", None)]
    # 429/503 are the engine's DESIGNED overload behaviour (v0.1.0 refuses under load
    # instead of crashing): counted separately from crashes/timeouts so the report can
    # tell "turned away on purpose" from "broke".
    refused = [r for r in records if r.get("status") in ("error:429", "error:503")]
    n = len(records)
    out_tokens = sum(r.get("completion_tokens") or 0 for r in records)
    in_tokens = sum(r.get("prompt_tokens") or 0 for r in records)
    cached = sum(r.get("cached_tokens") or 0 for r in records)
    walls = [r.get("wall_s") for r in records if r.get("wall_s") is not None]
    # Span = first start to last FINISH: max(t_start + wall_s) - min(t_start). Adding
    # max(wall_s) to max(t_start) overstates the span whenever the slowest request did
    # not start last - which under-reports throughput.
    span = (max((r.get("t_start") or 0.0) + (r.get("wall_s") or 0.0) for r in records)
            - min(r.get("t_start") or 0.0 for r in records)) if records else 0.0
    span = max(span, 1e-9)
    ttfts = [r.get("ttft_s") for r in ok if r.get("ttft_s") is not None]
    tpots = [r.get("tpot_s") for r in ok if r.get("tpot_s") is not None]
    summary = dict(cell)
    summary.update({
        "requests": n,
        "requests_ok": len(ok),
        "errors": len(errs),
        "refusals": len(refused),
        "refusals_429": sum(1 for r in refused if r.get("status") == "error:429"),
        "refusals_503": sum(1 for r in refused if r.get("status") == "error:503"),
        "error_rate": (len(errs) / n) if n else None,
        "output_tokens": out_tokens,
        "input_tokens": in_tokens,
        "cached_tokens": cached,
        "cache_hit_rate": (cached / in_tokens) if in_tokens else None,
        "throughput_tok_s": out_tokens / span,
        "requests_per_s": n / span,
        "wall_span_s": span,
        "wall_p50_s": percentile(walls, 50),
        "wall_p95_s": percentile(walls, 95),
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p95_s": percentile(ttfts, 95),
        "ttft_p99_s": percentile(ttfts, 99),
        "ttft_max_s": max(ttfts) if ttfts else None,
        "tpot_p50_ms": _ms(percentile(tpots, 50)),
        "tpot_p95_ms": _ms(percentile(tpots, 95)),
        "tpot_p99_ms": _ms(percentile(tpots, 99)),
        "max_gap_s": max((r.get("max_gap_s") or 0) for r in records) if records else None,
    })
    # finish reasons and degeneracy flags
    fr = {}
    deg = {"repetition": 0, "empty": 0, "truncated": 0, "premature_eos": 0}
    needles = needles_ok = 0
    for r in records:
        fr[r.get("finish_reason") or "?"] = fr.get(r.get("finish_reason") or "?", 0) + 1
        d = r.get("degeneracy") or {}
        for k in deg:
            if d.get(k):
                deg[k] += 1
        if r.get("needle_ok") is not None:
            needles += 1
            needles_ok += bool(r.get("needle_ok"))
    summary["finish_reasons"] = fr
    summary["degeneracy"] = deg
    summary["needle"] = {"checked": needles, "ok": needles_ok,
                         "rate": (needles_ok / needles) if needles else None}
    return summary


def _ms(x):
    return x * 1000.0 if x is not None else None


def median_of_summaries(summaries: list) -> dict:
    """Median across repeat runs: per numeric key, the median of the repeats' values."""
    if not summaries:
        return {}
    if len(summaries) == 1:
        return dict(summaries[0])
    keys = summaries[0].keys()
    out = dict(summaries[0])                    # non-numeric/string keys: take the first
    for k in keys:
        vals = [s.get(k) for s in summaries]
        nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if nums:
            out[k] = median(nums)               # partial coverage: median of what was measured
        elif k in ("finish_reasons", "degeneracy", "needle"):
            out[k] = _median_dict(vals)
    out["repeats"] = len(summaries)
    return out


def _median_dict(vals: list) -> dict:
    """Median a dict-valued key (finish_reasons / degeneracy / needle counts) across repeats."""
    keys = set()
    for v in vals:
        if isinstance(v, dict):
            keys.update(v.keys())
    out = {}
    for k in keys:
        xs = [v.get(k) for v in vals if isinstance(v, dict) and v.get(k) is not None]
        if xs:
            out[k] = median(xs)
        else:
            out[k] = None if k == "rate" else 0     # "rate" has no measurements, not zero
    return out


# ------------------------------------------------------------------ prefill/decode split
def prefill_decode_split(totals_delta: dict | None):
    """Prefill vs decode throughput from the server's own totals delta over the cell.

    HydraGen's /metrics totals carry prompt_ms / decode_ms / prompt_tokens / output_tokens /
    reused. Returns None when the server did not expose them (marked unavailable in the
    report); the caller may fall back to the client-side estimate.
    """
    if not totals_delta:
        return None
    prompt_s = (totals_delta.get("prompt_ms") or 0) / 1000.0
    decode_s = (totals_delta.get("decode_ms") or 0) / 1000.0
    active_decode_s = (totals_delta.get("active_decode_ms") or 0) / 1000.0
    fleet_decode_s = (totals_delta.get("fleet_decode_ms") or 0) / 1000.0
    pt = totals_delta.get("prompt_tokens") or 0
    ot = totals_delta.get("output_tokens") or 0
    reused = totals_delta.get("reused") or 0
    out = {"source": "server-totals"}
    out["prefill_tok_s"] = ((pt - reused) / prompt_s) if prompt_s > 0 else None
    pure_s = active_decode_s if active_decode_s > 0 else decode_s
    out["decode_tok_s"] = (ot / pure_s) if pure_s > 0 else None
    if active_decode_s > 0:
        out["decode_wall_tok_s"] = (ot / decode_s) if decode_s > 0 else None
    if fleet_decode_s > 0:
        out["decode_fleet_tok_s"] = ot / fleet_decode_s
    if totals_delta.get("bulk_pause_ms") is not None:
        out["bulk_pause_ms"] = totals_delta["bulk_pause_ms"]
    out["prompt_tokens"] = pt
    out["output_tokens"] = ot
    out["reused_tokens"] = reused
    return out


def apply_split_to_summary(summary: dict, split: dict) -> dict:
    """Copy prefill/decode split fields into a cell summary dict (serialized to *.summary.json)."""
    summary["prefill_tok_s"] = split.get("prefill_tok_s")
    summary["decode_tok_s"] = split.get("decode_tok_s")
    summary["split_source"] = split.get("source")
    for k in ("decode_fleet_tok_s", "decode_wall_tok_s", "bulk_pause_ms", "reused_tokens"):
        if split.get(k) is not None:
            summary[k] = split[k]
    return summary


def client_side_split(records: list):
    """Fallback split when /metrics is unavailable: decode = output tokens over the
    post-TTFT time; prefill approximated by TTFT itself (an upper bound on prefill time).
    Marked as an estimate."""
    dec_tok = dec_s = pre_tok = pre_s = 0.0
    for r in records:
        if r.get("status") != "ok":
            continue
        ct = r.get("completion_tokens") or 0
        ttft = r.get("ttft_s")
        wall = r.get("wall_s")
        if ct and wall is not None:
            dec_tok += ct
            dec_s += max(0.0, wall - (ttft or 0.0))
        if ttft is not None:
            pre_tok += (r.get("prompt_tokens") or 0) - (r.get("cached_tokens") or 0)
            pre_s += ttft
    return {"source": "client-estimate",
            "prefill_tok_s": (pre_tok / pre_s) if pre_s > 0 else None,
            "decode_tok_s": (dec_tok / dec_s) if dec_s > 0 else None}


# ------------------------------------------------------------------ capability curves / knee
def capability_curve(cell_summaries: list, style: str = "closed") -> dict:
    """Group closed-cell summaries by prompt size: {size: {C: summary}}."""
    curve: dict = {}
    for s in cell_summaries:
        if s.get("style") != style:
            continue
        curve.setdefault(s["size"], {})[s["C"]] = s
    return curve


def find_knee(size_summaries: dict, slo) -> dict:
    """The knee for one prompt size's C-ladder.

    Two answers, both reported:
      max_slo_c   - the largest C whose P95 TTFT/TPOT and error rate still meet the SLO;
      knee_c      - the largest C before aggregate throughput stops paying: the last C
                    whose marginal gain over the previous C is >= 10% (diminishing returns).
    """
    cs = sorted(size_summaries.keys())
    if not cs:
        return {"max_slo_c": None, "knee_c": None}
    max_slo_c = None
    for c in cs:
        passed, _viol = evaluate_slo(size_summaries[c], slo)
        if passed:
            max_slo_c = c
        else:
            break
    knee_c = None
    prev_tp = None
    for c in cs:
        tp = size_summaries[c].get("throughput_tok_s")
        if tp is None:
            continue
        if prev_tp is not None and prev_tp > 0 and (tp - prev_tp) / prev_tp < 0.10:
            break
        knee_c = c
        prev_tp = tp
    if knee_c is None and cs:
        knee_c = cs[0]
    return {"max_slo_c": max_slo_c, "knee_c": knee_c}


def evaluate_slo(summary: dict, slo) -> tuple:
    """(passed, violations[]) for one cell summary against the SLO template.

    A summary with zero requests is NOT EVALUABLE, not PASS: there is no measured
    latency to judge, and a vacuous pass on empty data hides exactly the cells a run
    must surface (ms01 v0.1.0 smoke: SLO=PASS with requests=0 after the steady gate
    ended every low-C cell mid-warmup)."""
    if summary.get("requests") == 0:
        return False, ["zero requests recorded: SLO not evaluable on empty data"]
    violations = []
    size = summary.get("size") or 0
    p95_ttft = summary.get("ttft_p95_s")
    if p95_ttft is not None:
        ceiling = slo.ttft_p95_s(size)
        if p95_ttft >= ceiling:
            violations.append(f"P95 TTFT {p95_ttft:.2f}s >= {ceiling:.2f}s (size {size})")
    p95_tpot = summary.get("tpot_p95_ms")
    if p95_tpot is not None and slo.tpot_p95_ms is not None and p95_tpot >= slo.tpot_p95_ms:
        violations.append(f"P95 TPOT {p95_tpot:.1f}ms >= {slo.tpot_p95_ms:.1f}ms")
    err = summary.get("error_rate")
    if err is not None and slo.error_rate_max is not None and err > slo.error_rate_max:
        violations.append(f"error rate {err:.4f} > {slo.error_rate_max:.4f}")
    return (not violations), violations


# ------------------------------------------------------------------ server metrics sampler
class MetricsSampler:
    """Polls GET /metrics during a cell; keeps the series for queue depth, KV usage,
    GPU utilization/memory. Every field is optional: missing ones stay None and the
    report marks them unavailable. Never raises."""

    FIELDS = {
        # queue_depth sums whichever counters the server exposes: v2's /metrics always
        # carries live.queued but only batch-mode builds carry live.waiting - one of the
        # two alone must still report a depth, not raise TypeError (-> None).
        "queue_depth": lambda m: _sum_nums(_num(_dig(m, "live", "queued")),
                                           _num(_dig(m, "live", "waiting"))),
        "running": lambda m: _num(_dig(m, "live", "running")),
        "kv_usage": lambda m: _kv_usage(m),
        "gpu_util": lambda m: _gpu_util(m),
        "gpu_mem_used_mb": lambda m: _mem_mb(_dig(m, "hardware", "gpu_mem_used"), _dig(m, "hardware", "gpus")),
        "gpu_mem_total_mb": lambda m: _mem_mb(_dig(m, "hardware", "gpu_mem_total"), _dig(m, "hardware", "gpus")),
        "live_tok_s": lambda m: _num(_dig(m, "live", "tok_s")),
        "totals": lambda m: _dig(m, "totals") if isinstance(_dig(m, "totals"), dict) else None,
    }

    def __init__(self, client, interval_s: float = 2.0):
        self.client = client
        self.interval_s = interval_s
        self.samples: list = []
        self.errors = 0
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            m = self.client.get_json("/metrics", timeout_s=max(5.0, self.interval_s * 3))
            if m is None:
                self.errors += 1
            else:
                row = {"t": time.time()}
                for name, fn in self.FIELDS.items():
                    try:
                        row[name] = fn(m)
                    except Exception:
                        row[name] = None
                self.samples.append(row)
            self._stop.wait(self.interval_s)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5.0)

    def series(self, name: str) -> list:
        return [(s["t"], s.get(name)) for s in self.samples if s.get(name) is not None]

    def summarize(self) -> dict:
        """Per-field p50/p95/mean over the samples; None when the field never appeared."""
        out = {}
        for name in self.FIELDS:
            if name == "totals":
                continue
            xs = [v for _, v in self.series(name)]
            out[name] = {"p50": percentile(xs, 50), "p95": percentile(xs, 95),
                         "mean": mean(xs), "samples": len(xs)}
        out["poll_errors"] = self.errors
        out["polls"] = len(self.samples)
        return out

    def totals_delta(self, t_start: float, t_end: float):
        """The server totals delta across the cell (for the prefill/decode split).

        Baseline = the FIRST sample (the sampler starts at the cell's start, so it is the
        pre-run state); end = the last sample at or before t_end (the last sample if none
        qualifies). Returns None when the server never exposed totals."""
        samples = [s for s in self.samples if isinstance(s.get("totals"), dict)]
        if not samples:
            return None
        lo = samples[0]["totals"]
        hi = None
        for s in samples:
            if s["t"] <= t_end:
                hi = s["totals"]
        if hi is None:
            hi = samples[-1]["totals"]
        delta = {}
        for k in ("prompt_tokens", "output_tokens", "reused", "prompt_ms", "decode_ms",
                  "active_decode_ms", "fleet_decode_ms", "bulk_pause_ms", "requests"):
            a, b = _num(lo.get(k)), _num(hi.get(k))
            if a is not None and b is not None and b >= a:
                delta[k] = b - a
        return delta or None


def _dig(m, *keys):
    cur = m
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def _num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _sum_nums(*xs):
    """Sum the non-None args; None when none are present (a server exposing only one
    queue counter still reports a depth)."""
    vals = [x for x in xs if x is not None]
    return sum(vals) if vals else None


def _kv_usage(m):
    """KV-cache usage percent: prefer the engine's own number, else derive from live state."""
    v = _dig(m, "live", "kv_usage") or _dig(m, "kv_cache_usage_perc")
    if v is not None:
        return v
    ctx = _num(_dig(m, "engine", "max_context"))
    used = _num(_dig(m, "live", "prompt_tokens"))
    gen = _num(_dig(m, "live", "generated"))
    if ctx and used is not None:
        return 100.0 * (used + (gen or 0)) / ctx
    return None


def _gpu_util(m):
    gpus = _dig(m, "hardware", "gpus")
    if isinstance(gpus, list) and gpus:
        vals = [_num(g.get("util")) for g in gpus if isinstance(g, dict)]
        vals = [v for v in vals if v is not None]
        if vals:
            return sum(vals) / len(vals)
    return _num(_dig(m, "hardware", "gpu_util"))


def _mem_mb(direct, gpus):
    v = _num(direct)
    if v is None and isinstance(gpus, list) and gpus:
        vals = [_num(g.get("mem_used")) for g in gpus if isinstance(g, dict)]
        vals = [v for v in vals if v is not None]
        v = sum(vals) if vals else None
    if v is None:
        return None
    return v / (1024 * 1024) if v > 100000 else v      # bytes -> MiB when it looks like bytes