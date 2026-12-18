"""report.py - per-cell CSVs plus a markdown summary with throughput/latency-vs-C charts
and a pass/fail table.

Charts are hand-rolled SVG (no dependencies beyond the stdlib, matching the repo's
runtime requirements); the markdown links them by relative path, so the report folder is
self-contained and readable in any browser or markdown viewer.

`generate_report` takes plain dicts/lists, so it is unit-testable without a server.
"""
from __future__ import annotations

import csv
import json
import os
import time

from .metrics import capability_curve, find_knee


# ------------------------------------------------------------------ SVG charts
def svg_line_chart(path: str, title: str, xlabel: str, ylabel: str,
                   series: list, width: int = 680, height: int = 380):
    """One or more polyline series. series = [{"name": str, "points": [(x, y), ...]}].

    x is plotted on a log2 scale when all x >= 1 (concurrency ladders), else linear.
    Missing (None) y values break the line. Writes the .svg file; returns the path.
    """
    pts_all = [(x, y) for s in series for x, y in s["points"] if y is not None]
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if not pts_all:
        with open(path, "w", encoding="utf-8") as f:
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
                    f'<text x="10" y="20" font-family="sans-serif" font-size="13">no data: {title}</text></svg>')
        return path
    ml, mr, mt, mb = 64, 16, 34, 44
    pw, ph = width - ml - mr, height - mt - mb
    xs = [x for x, _ in pts_all]
    ys = [y for _, y in pts_all]
    log_x = all(x >= 1 for x in xs) and len(set(xs)) > 1
    def tx(x):
        if log_x:
            import math
            lo, hi = math.log2(min(xs)), math.log2(max(xs))
            if hi == lo:
                return ml + pw / 2
            return ml + (math.log2(x) - lo) / (hi - lo) * pw
        lo, hi = min(xs), max(xs)
        return ml + (0.5 * pw if hi == lo else (x - lo) / (hi - lo) * pw)
    ylo, yhi = 0.0, max(ys) * 1.1 or 1.0
    def ty(y):
        return mt + ph - (y - ylo) / (yhi - ylo) * ph
    colors = ["#2f81f7", "#d29922", "#2ea043", "#f85149", "#a371f7"]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="sans-serif">',
           f'<rect width="{width}" height="{height}" fill="white"/>',
           f'<text x="{ml}" y="20" font-size="14" font-weight="bold">{_esc(title)}</text>']
    # gridlines + y labels
    for i in range(5):
        gy = mt + ph * i / 4
        val = yhi - (yhi - ylo) * i / 4
        out.append(f'<line x1="{ml}" y1="{gy:.1f}" x2="{ml + pw}" y2="{gy:.1f}" stroke="#eaeaea"/>')
        out.append(f'<text x="{ml - 6}" y="{gy + 4:.1f}" font-size="10" text-anchor="end">{_fmt(val)}</text>')
    # x labels (unique sorted xs)
    for x in sorted(set(xs)):
        out.append(f'<text x="{tx(x):.1f}" y="{mt + ph + 16}" font-size="10" text-anchor="middle">{_esc(str(x))}</text>')
    out.append(f'<text x="{ml + pw / 2:.0f}" y="{height - 8}" font-size="11" text-anchor="middle">{_esc(xlabel)}</text>')
    out.append(f'<text x="14" y="{mt + ph / 2:.0f}" font-size="11" text-anchor="middle" '
               f'transform="rotate(-90 14 {mt + ph / 2:.0f})">{_esc(ylabel)}</text>')
    for si, s in enumerate(series):
        color = colors[si % len(colors)]
        seg = []
        segs = []
        for x, y in sorted(s["points"], key=lambda p: p[0]):
            if y is None:
                if seg:
                    segs.append(seg)
                    seg = []
                continue
            seg.append((tx(x), ty(y), x, y))
        if seg:
            segs.append(seg)
        for seg in segs:
            if len(seg) > 1:
                d = "M" + " L".join(f"{px:.1f},{py:.1f}" for px, py, _, _ in seg)
                out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"/>')
            for px, py, xv, yv in seg:
                out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3" fill="{color}">'
                           f'<title>x={_esc(str(xv))} y={_fmt(yv)}</title></circle>')
        if len(series) > 1:
            lx, ly = ml + 8, mt + 14 + si * 16
            out.append(f'<rect x="{lx}" y="{ly - 8}" width="10" height="10" fill="{color}"/>')
            out.append(f'<text x="{lx + 14}" y="{ly + 1}" font-size="11">{_esc(s["name"])}</text>')
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    return path


def _esc(s: str) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _fmt(v: float) -> str:
    if v is None:
        return "-"
    if abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


# ------------------------------------------------------------------ CSVs
def write_cells_csv(path: str, cells: list):
    """One row per cell (median across repeats)."""
    cols = ["cell", "size", "C", "style", "mode", "repeats", "requests", "errors", "error_rate",
            "refusals", "refusals_429", "refusals_503",
            "throughput_tok_s", "requests_per_s", "prefill_tok_s", "decode_tok_s", "split_source",
            "ttft_p50_s", "ttft_p95_s", "ttft_p99_s", "tpot_p50_ms", "tpot_p95_ms", "tpot_p99_ms",
            "wall_p50_s", "wall_p95_s", "cache_hit_rate", "output_tokens", "input_tokens",
            "slo_pass", "slo_violations"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for c in cells:
            row = {k: c.get(k) for k in cols}
            row["slo_violations"] = "; ".join(c.get("slo_violations") or [])
            w.writerow(row)
    return path


def write_capability_csv(path: str, curve: dict, slo):
    """Per-size C-ladder: C vs throughput / P95s / SLO, with the knee row appended."""
    cols = ["size", "C", "throughput_tok_s", "requests_per_s", "ttft_p50_s", "ttft_p95_s",
            "ttft_p99_s", "tpot_p50_ms", "tpot_p95_ms", "error_rate", "cache_hit_rate",
            "slo_pass", "knee", "max_slo_c"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for size in sorted(curve):
            knee = find_knee(curve[size], slo)
            for C in sorted(curve[size]):
                s = curve[size][C]
                w.writerow({"size": size, "C": C,
                            "throughput_tok_s": s.get("throughput_tok_s"),
                            "requests_per_s": s.get("requests_per_s"),
                            "ttft_p50_s": s.get("ttft_p50_s"), "ttft_p95_s": s.get("ttft_p95_s"),
                            "ttft_p99_s": s.get("ttft_p99_s"),
                            "tpot_p50_ms": s.get("tpot_p50_ms"), "tpot_p95_ms": s.get("tpot_p95_ms"),
                            "error_rate": s.get("error_rate"), "cache_hit_rate": s.get("cache_hit_rate"),
                            "slo_pass": s.get("slo_pass"),
                            "knee": int(knee["knee_c"] == C), "max_slo_c": knee["max_slo_c"]})
    return path


# ------------------------------------------------------------------ markdown
def _md_table(header: list, rows: list) -> str:
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def _f(v, nd=2, suffix=""):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{nd}f}{suffix}"
    return f"{v}{suffix}"


def _canary_pct(rate, anomaly=False) -> str:
    """A canary pass rate as a percent; **n/a** when the rate is None or the entry
    carries an anomaly marker. A timed-out battery is not a capability measurement:
    rendering its 0% would invite misreading (the old `or 0` coercion was the ms01
    v0.1.0 empty-data trap); the honest rows live in canaries.json."""
    if anomaly or rate is None:
        return "n/a"
    return _f(rate * 100, 1, "%")


def _canary_verdict(v: dict) -> str:
    """OK / DEGRADED / UNKNOWN for a canary comparison entry: UNKNOWN when the
    measurement carries no usable data (an anomaly marker, or a None rate on either
    side) - a hung or empty battery is never rendered OK or DEGRADED."""
    if (v.get("anomaly") or v.get("pass_rate") is None
            or v.get("baseline_pass_rate") is None):
        return "UNKNOWN"
    return "OK" if v.get("pass") else "DEGRADED"


def _slo_verdict(summary: dict) -> str:
    """The verdict a cell renders: PASS/FAIL from its stored evaluation. A zero-request
    cell is NOT EVALUABLE (the evaluate_slo guard: no measured latency to judge) - it
    renders N/A, never a vacuous PASS (the ms01 empty-data trap)."""
    if summary.get("requests") == 0:
        return "N/A"
    return "PASS" if summary.get("slo_pass") else "FAIL"


def generate_report(out_dir: str, manifest: dict, cells: list, canaries: dict | None = None,
                    invariance: dict | None = None, extra: dict | None = None,
                    slo=None) -> dict:
    """Write the report folder; returns {"report_md": path, "files": [...]}.

    cells: median summaries (orchestrator results with style in closed/open/burst/soak),
    canaries: {c: {size: {...}}} from run_canary_battery,
    invariance: {size: {...}} from run_invariance,
    extra: {"open_loop": [...], "burst": [...], "soak": [...], "warm_cold": [...],
            "canary_compare": {...}, "unavailable": [...]}
    """
    os.makedirs(out_dir, exist_ok=True)
    files = []
    cfg = manifest.get("config", {})
    closed = [c for c in cells if c.get("style") == "closed"]
    curve = capability_curve(closed)

    files.append(write_cells_csv(os.path.join(out_dir, "cells.csv"), cells))
    if curve:
        files.append(write_capability_csv(os.path.join(out_dir, "capability.csv"), curve, slo))

    # charts: one throughput + one TTFT + one TPOT chart per prompt size (C on x)
    chart_refs = []
    for size in sorted(curve):
        ladder = curve[size]
        cs = sorted(ladder)
        for key, fname, ylabel in (("throughput_tok_s", "throughput", "output tok/s"),
                                   ("ttft_p95_s", "ttft_p95", "P95 TTFT (s)"),
                                   ("tpot_p95_ms", "tpot_p95", "P95 TPOT (ms)")):
            series = [{"name": f"{size // 1024}k", "points": [(c, ladder[c].get(key)) for c in cs]}]
            p = svg_line_chart(os.path.join(out_dir, f"{fname}_{size // 1024}k.svg"),
                               f"{ylabel} vs concurrency C ({size // 1024}k prompts)",
                               "C", ylabel, series)
            chart_refs.append((size, fname, os.path.basename(p), ylabel))
            files.append(p)

    # ---------------- markdown
    md = []
    md.append(f"# HydraGen agentic concurrency bench - run {manifest.get('run_id', '?')}")
    md.append("")
    md.append(f"- generated: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(manifest.get('time', time.time())))}")
    probe = manifest.get("server_probe", {})
    md.append(f"- server: {probe.get('base_url', '?')} (reachable: {probe.get('reachable')})")
    md.append(f"- model: {probe.get('model_id') or cfg.get('model') or '?'}"
              + (f", context {probe.get('context_length')}" if probe.get("context_length") else ""))
    eng = manifest.get("engine") or {}
    if eng:
        md.append(f"- engine profile: {eng.get('profile')} (family {eng.get('family')}, "
                  f"--engine {eng.get('choice')})")
    run = cfg.get("run", {})
    md.append(f"- matrix: sizes {run.get('prompt_sizes')} x C {run.get('concurrency')}, "
              f"styles {run.get('styles')}, repeats {run.get('repeats')}")
    md.append(f"- gates: warmup {run.get('warmup_requests')} req, steady >= {run.get('min_steady_requests')} "
              f"req or >= {run.get('min_steady_s')} s")
    md.append("")

    # ---------------- target engine + launch equivalence
    md.append("## Target engine")
    md.append("")
    if eng:
        det = eng.get("detected") or {}
        if det.get("service"):
            bits = [f"service `{det['service']}`"]
            if det.get("engine_version"):
                bits.append(f"engine {det['engine_version']}")
            conc = det.get("concurrency")
            if isinstance(conc, dict) and conc.get("serving") is not None:
                bits.append(f"serving slots {conc.get('serving')}")
            if det.get("context_native"):
                bits.append(f"native context {det['context_native']}")
            md.append("- self-description: " + ", ".join(bits))
        md.append(f"- introspection endpoints: /props "
                  f"{'yes' if det.get('props_endpoint') else 'no'}, /slots "
                  f"{'yes' if det.get('slots_endpoint') else 'no'}")
        if eng.get("launch_hint"):
            md.append(f"- recommended launch: `{eng['launch_hint']}`")
        for note in eng.get("notes") or []:
            md.append(f"- {note}")
    else:
        md.append("- (manifest carries no engine block)")
    md.append("")

    # availability notes
    unavail = set()
    for c in closed:
        sm = c.get("server_metrics") or {}
        if not sm.get("polls"):
            unavail.add("server /metrics (no samples: queue depth, KV usage, GPU)")
        else:
            q = sm.get("queue_depth") or {}
            if not q.get("samples"):
                unavail.add("queue depth")
            kv = sm.get("kv_usage") or {}
            if not kv.get("samples"):
                unavail.add("KV-cache usage")
            gpu = sm.get("gpu_util") or {}
            if not gpu.get("samples"):
                unavail.add("GPU utilization/memory")
        if c.get("split_source") == "client-estimate":
            unavail.add("prefill/decode split (client estimate used)")
    md.append("## Metric availability")
    md.append("")
    if unavail:
        md.append("Marked **unavailable (n/a)** below because the server did not expose them: " +
                  "; ".join(sorted(unavail)) + ".")
    else:
        md.append("All metrics available.")
    md.append("")

    # capability tables + charts
    md.append("## Capability curves (closed loop)")
    md.append("")
    if not curve:
        md.append("No closed-loop cells in this run.")
    for size in sorted(curve):
        ladder = curve[size]
        knee = find_knee(ladder, slo) if slo else {}
        md.append(f"### {size // 1024}k-token prompts")
        md.append("")
        rows = []
        for C in sorted(ladder):
            s = ladder[C]
            rows.append([C, _f(s.get("throughput_tok_s"), 1), _f(s.get("requests_per_s"), 2),
                         _f(s.get("ttft_p50_s")), _f(s.get("ttft_p95_s")), _f(s.get("ttft_p99_s")),
                         _f(s.get("tpot_p95_ms"), 1), _f((s.get("error_rate") or 0) * 100, 3, "%"),
                         _f((s.get("cache_hit_rate") or 0) * 100, 1, "%"),
                         _slo_verdict(s)])
        md.append(_md_table(["C", "tok/s", "req/s", "TTFT p50", "TTFT p95", "TTFT p99",
                             "TPOT p95 (ms)", "err %", "cache %", "SLO"], rows))
        md.append("")
        if knee:
            md.append(f"Knee (diminishing returns): **C={knee.get('knee_c')}**; "
                      f"max C meeting SLO: **C={knee.get('max_slo_c')}**.")
            md.append("")
        for _size, _fname, base, ylabel in chart_refs:
            if _size == size:
                md.append(f"![{ylabel} vs C]({base})")
                md.append("")

    # SLO pass/fail
    md.append("## SLO pass/fail")
    md.append("")
    slo_cfg = cfg.get("slo", {})
    md.append(f"Template: P95 TTFT < {_f(slo_cfg.get('ttft_p95_s_at_32k'), 1)} s at <=32k, "
              f"< {_f(slo_cfg.get('ttft_p95_s_at_128k'), 1)} s at 128k; "
              f"P95 TPOT < {_f(slo_cfg.get('tpot_p95_ms'), 0)} ms; "
              f"error rate < {_f((slo_cfg.get('error_rate_max') or 0) * 100, 2, '%')}.")
    md.append("")
    rows = []
    for c in cells:
        if c.get("style") not in ("closed", "open"):
            continue
        rows.append([c.get("cell"), _f(c.get("ttft_p95_s")), _f(c.get("tpot_p95_ms"), 1),
                     _f((c.get("error_rate") or 0) * 100, 3, "%"),
                     _f(c.get("refusals")),
                     _slo_verdict(c),
                     "; ".join(c.get("slo_violations") or []) or "-"])
    if rows:
        md.append(_md_table(["cell", "TTFT p95 (s)", "TPOT p95 (ms)", "err %", "refusals (429/503)",
                             "result", "violations"], rows))
    else:
        md.append("No cells to evaluate.")
    md.append("")
    md.append("Refusals are the engine's designed overload answers (HTTP 429/503), counted "
              "separately from crashes/timeouts; they still count toward the error rate.")
    md.append("")

    # canaries
    if canaries:
        md.append("## Canaries (known-answer prompts)")
        md.append("")
        for c_key, per_size in sorted(canaries.items(), key=lambda kv: int(kv[0])):
            rows = []
            anomalies = []
            for size_s, res in sorted(per_size.items(), key=lambda kv: int(kv[0])):
                rows.append([int(size_s) // 1024, int(c_key),
                             _canary_pct(res.get("pass_rate"), res.get("anomaly")),
                             sum(1 for r in res.get("rows", []) if r["pass"]),
                             len(res.get("rows", []))])
                if res.get("anomaly"):
                    anomalies.append(f"{int(size_s) // 1024}k @C={c_key}: {res['anomaly']}")
            md.append(f"### concurrency C={c_key}")
            md.append("")
            md.append(_md_table(["size (k)", "C", "pass rate", "passed", "total"], rows))
            if anomalies:
                md.append("")
                md.append("**ANOMALY** " + "; ".join(anomalies) +
                          " - lanes hit the battery deadline; their rows carry "
                          "status=timeout (canaries.json). A timed-out pass rate is "
                          "not a capability measurement.")
            md.append("")
        compare = (extra or {}).get("canary_compare") or {}
        if compare:
            rows = []
            for k, v in sorted(compare.items(), key=lambda kv: str(kv[0])):
                ks = str(k)
                if "x" in ks:                       # "4096x4": size AND concurrency
                    size_s, c_s = ks.split("x", 1)
                    size_k, c_disp = int(size_s) // 1024, int(c_s)
                else:                               # legacy: size-only key
                    size_k, c_disp = int(ks) // 1024, "-"
                verdict = _canary_verdict(v)
                no_data = verdict == "UNKNOWN"
                rows.append([size_k, c_disp,
                             _canary_pct(v.get("baseline_pass_rate"), no_data),
                             _canary_pct(v.get("pass_rate"), no_data),
                             "n/a" if no_data else _f(v.get("drop"), 3),
                             verdict])
            md.append("Degradation vs the C=1 baseline, per size AND concurrency (the battery "
                      "runs under each cell's real C):")
            md.append("")
            md.append(_md_table(["size (k)", "C", "baseline %", "this cell %", "drop", "verdict"], rows))
            md.append("")

    # degeneracy
    deg_rows = []
    for c in cells:
        d = c.get("degeneracy")
        if isinstance(d, dict) and any(d.values()):
            deg_rows.append([c.get("cell"), d.get("repetition"), d.get("empty"),
                             d.get("truncated"), d.get("premature_eos")])
    md.append("## Degeneracy under load")
    md.append("")
    if deg_rows:
        md.append(_md_table(["cell", "repetition", "empty", "truncated", "premature EOS"], deg_rows))
    else:
        md.append("No repetition loops, empty outputs, truncations, or premature EOS flagged "
                  "in any cell with responses to judge.")
    md.append("")

    # invariance
    if invariance:
        md.append("## Batch-invariance drift (greedy + fixed seed, C=1 vs loaded)")
        md.append("")
        rows = [[int(k) // 1024, v.get("c"), _f(v.get("workers")), _f(v.get("max_inflight")),
                 v.get("prompts"), v.get("divergent"),
                 _f((v.get("divergence_rate") or 0) * 100, 1, "%"), _f(v.get("mean_similarity"), 3)]
                for k, v in sorted(invariance.items(), key=lambda kv: int(kv[0]))]
        md.append(_md_table(["size (k)", "load C", "workers", "max inflight", "comparisons",
                             "divergent", "divergence %", "mean similarity"], rows))
        md.append("")
        md.append("Every lane executes the full prompt list, so `workers` is the load "
                  "concurrency actually executed (`max inflight` is the measured peak); "
                  "`comparisons` = workers x prompts.")
        md.append("")

    # special runs
    extra = extra or {}
    if extra.get("open_loop"):
        md.append("## Open loop: max sustainable RPS")
        md.append("")
        rows = []
        for o in extra["open_loop"]:
            rows.append([o.get("size") // 1024, o.get("mode"),
                         _f(o.get("max_rps"), 2),
                         "; ".join(f"r={r['rate']:.2f}:{'P' if r['slo_pass'] else 'F'}" for r in o.get("rates", []))])
        md.append(_md_table(["size (k)", "mode", "max RPS", "ramp (P=pass F=fail)"], rows))
        md.append("")
        md.append("Open-loop probes are short, unsized prompts (`sizing: unsized`): the open "
                  "loop answers what arrival rate the engine sustains, not how a padded "
                  "context behaves - that is the closed matrix's job.")
        md.append("")
    if extra.get("burst"):
        md.append("## Burst (C spikes)")
        md.append("")
        for b in extra["burst"]:
            rows = [[p["phase"], p["C"], _f(p["summary"].get("ttft_p50_s")),
                     _f(p["summary"].get("ttft_p95_s")),
                     _f(p["summary"].get("throughput_tok_s"), 1)] for p in b.get("phases", [])]
            md.append(f"### {b.get('size', 0) // 1024}k prompts - spike ratio "
                      f"{_f(b.get('ttft_spike_ratio'), 2)}x")
            md.append("")
            md.append(_md_table(["phase", "C", "TTFT p50 (s)", "TTFT p95 (s)", "tok/s"], rows))
            md.append("")
    if extra.get("soak"):
        md.append("## Soak")
        md.append("")
        for s in extra["soak"]:
            sm = s.get("summary", {})
            md.append(f"- {s.get('size', 0) // 1024}k @ C={s.get('C')}: "
                      f"{_f(sm.get('wall_span_s'), 0)} s, {_f(sm.get('throughput_tok_s'), 1)} tok/s, "
                      f"TTFT p95 {_f(sm.get('ttft_p95_s'))} s, errors {sm.get('errors')}")
        md.append("")
    if extra.get("warm_cold"):
        md.append("## Cache warm vs cold")
        md.append("")
        rows = []
        for w in extra["warm_cold"]:
            rows.append([w.get("size", 0) // 1024, w.get("C"),
                         _f((w["cold"].get("cache_hit_rate") or 0) * 100, 1, "%"),
                         _f((w["warm"].get("cache_hit_rate") or 0) * 100, 1, "%"),
                         _f(w["cold"].get("ttft_p50_s")), _f(w["warm"].get("ttft_p50_s"))])
        md.append(_md_table(["size (k)", "C", "cold cache %", "warm cache %", "cold TTFT p50", "warm TTFT p50"], rows))
        md.append("")

    # growth context distribution
    growth = [c for c in closed if c.get("mode") == "growth" and c.get("context_tokens")]
    if growth:
        md.append("## Growth-mode context lengths")
        md.append("")
        rows = [[c.get("cell"), c["context_tokens"].get("min"), c["context_tokens"].get("max"),
                 c["context_tokens"].get("turns_recorded")] for c in growth]
        md.append(_md_table(["cell", "min tokens", "max tokens", "turns"], rows))
        md.append("")

    # fixed-mode realized sizes
    fixed = [c for c in closed if c.get("mode") == "fixed" and c.get("realized_prompt_tokens_p50")]
    if fixed:
        md.append("## Fixed-mode realized prompt sizes (engine-reported)")
        md.append("")
        rows = [[c.get("cell"), c.get("size"), c.get("realized_prompt_tokens_p50"),
                 c.get("realized_vs_planned")] for c in fixed]
        md.append(_md_table(["cell", "planned", "realized p50", "delta"], rows))
        md.append("")

    md.append("---")
    md.append("")
    md.append("Generated by bench/agentic (agentic_bench.report). Per-request data: "
              "results/<run_id>/cells/*.jsonl; per-repeat summaries: *.summary.json.")
    report_path = os.path.join(out_dir, "report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    files.append(report_path)
    return {"report_md": report_path, "files": files}