#!/usr/bin/env python3
"""run_suite.py - the agentic concurrency bench entry point.

Examples:
  # full matrix against a live HydraGen server (the owner's canonical preset):
  python bench/agentic/run_suite.py --base-url http://127.0.0.1:8181 \
      --api-key "$HG_KEY" --sizes 4096 8192 16384 32768 65536 131072 --C 1 2 4 8 16

  # dry run against the built-in mock server (no GPU, no model):
  python bench/agentic/run_suite.py --mock --smoke

  # unit-level evidence only:
  python -m pytest bench/agentic/tests -q        (or: python -m unittest discover -s bench/agentic/tests)

The suite never modifies the engine; it only talks to the server's public API.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from agentic_bench.client import Client                     # noqa: E402
from agentic_bench.config import BenchConfig, smoke_preset   # noqa: E402
from agentic_bench import engine_profiles                    # noqa: E402
from agentic_bench import report as report_mod                # noqa: E402
from agentic_bench.orchestrator import Orchestrator, RunPaths  # noqa: E402
from agentic_bench.tokenizer_bridge import (HeuristicCounter, ServerCountCounter,  # noqa: E402
                                            StrataTokenizerCounter)


def build_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default=None,
                    help="server base URL (overrides the config file's base_url; "
                         "no flag = whatever --config / the defaults say)")
    ap.add_argument("--api-key", default=os.environ.get("HG_API_KEY", ""))
    ap.add_argument("--model", default="", help="model id; empty = take the server's")
    ap.add_argument("--engine", default=None, choices=list(engine_profiles.PROFILES),
                    help="target engine profile (default: the config's, auto-detecting; "
                         "strata = the Strata product server, openai-compatible = any "
                         "third-party engine - see PORTING.md)")
    ap.add_argument("--config", default="", help="JSON config file (BenchConfig.to_dict shape)")
    ap.add_argument("--tokenizer-dir", default="", help="HydraGen tokenizer pack (vocab.json+merges.txt)")
    ap.add_argument("--server-count", dest="server_count", action="store_true", default=True,
                    help="count tokens with the server's own tokenizer (default; /v1/messages/count_tokens)")
    ap.add_argument("--no-server-count", dest="server_count", action="store_false",
                    help="do not use the server's counter (offline/local tokenizer or heuristic only)")
    ap.add_argument("--sizes", type=int, nargs="*", default=None, help="prompt sizes (tokens)")
    ap.add_argument("--C", type=int, nargs="*", default=None, help="concurrency levels")
    ap.add_argument("--styles", nargs="*", default=None, choices=["closed", "open", "burst", "soak"],
                    help="run styles (default: closed)")
    ap.add_argument("--modes", nargs="*", default=None, choices=["fixed", "growth"],
                    help="context modes (default: both)")
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--outdir", default=None, help="results root (default: bench/agentic/results)")
    ap.add_argument("--label", default="", help="label folded into the run id")
    ap.add_argument("--smoke", action="store_true", help="smoke preset: one 4k C=1 cell, short gates")
    ap.add_argument("--mock", action="store_true", help="start the built-in mock server and run against it")
    ap.add_argument("--mock-port", type=int, default=0)
    ap.add_argument("--no-canaries", action="store_true")
    ap.add_argument("--no-invariance", action="store_true")
    ap.add_argument("--warm-cold", action="store_true", help="also run the cache warm-vs-cold special run")
    ap.add_argument("--fail-on-slo-violation", action="store_true")
    ap.add_argument("--list", action="store_true", help="print the run plan and exit")
    return ap.parse_args(argv)


def build_config(a) -> BenchConfig:
    cfg = BenchConfig.load(a.config) if a.config else BenchConfig()
    if a.smoke:
        cfg = smoke_preset(cfg)
    if a.base_url:
        cfg.base_url = a.base_url
    if a.api_key:
        cfg.api_key = a.api_key
    if a.model:
        cfg.model = a.model
    if a.engine:
        cfg.engine = a.engine
    if cfg.engine not in engine_profiles.PROFILES:
        raise SystemExit(f"[fatal] cfg.engine={cfg.engine!r} is not one of "
                         f"{list(engine_profiles.PROFILES)}")
    if a.tokenizer_dir:
        cfg.tokenizer_dir = a.tokenizer_dir
    cfg.server_count = a.server_count and cfg.server_count
    if a.sizes:
        cfg.run.prompt_sizes = list(a.sizes)
    if a.C:
        cfg.run.concurrency = list(a.C)
    if a.styles:
        cfg.run.styles = list(a.styles)
    if a.modes:
        cfg.workload.context_modes = list(a.modes)
    if a.repeats is not None:
        cfg.run.repeats = a.repeats
    if a.seed is not None:
        cfg.seed = a.seed
    if a.no_canaries:
        cfg.capability.canaries = False
    if a.no_invariance:
        cfg.capability.invariance = False
    if a.outdir:
        cfg.run.results_dir = a.outdir
    if a.fail_on_slo_violation:
        cfg.fail_on_slo_violation = True
    return cfg


def make_counter(cfg: BenchConfig, client: Client):
    """Pick the token counter: the server's own (preferred), else the local pack, else a
    marked-as-estimate heuristic (dry runs only)."""
    if cfg.server_count:
        sc = ServerCountCounter(cfg.base_url, cfg.api_key, cfg.model)
        if sc.available():
            return sc
        print("[warn] server token counter unavailable; falling back", flush=True)
    if cfg.tokenizer_dir:
        try:
            return StrataTokenizerCounter(cfg.tokenizer_dir)
        except RuntimeError as e:
            print(f"[warn] local tokenizer unavailable ({e}); falling back", flush=True)
    print("[warn] NO engine tokenizer available: using the chars/4 heuristic. "
          "Token counts in this run are ESTIMATES, not engine truth.", flush=True)
    return HeuristicCounter()


def run_plan(cfg: BenchConfig) -> list:
    """The list of (kind, params) the matrix will execute - printed by --list."""
    plan = []
    for size in cfg.run.prompt_sizes:
        for mode in cfg.workload.context_modes:
            for c in cfg.run.concurrency:
                if "closed" in cfg.run.styles:
                    plan.append(("closed", size, c, mode))
    for size in cfg.run.prompt_sizes:
        if "open" in cfg.run.styles:
            plan.append(("open-ramp", size, None, cfg.workload.context_modes[0]))
        if "burst" in cfg.run.styles:
            plan.append(("burst", size, None, cfg.workload.context_modes[0]))
        if "soak" in cfg.run.styles:
            plan.append(("soak", size, None, cfg.workload.context_modes[0]))
    return plan


def main(argv=None) -> int:
    a = build_args(argv)
    cfg = build_config(a)
    plan = run_plan(cfg)
    if a.list:
        for kind, size, c, mode in plan:
            print(f"{kind}: size={size} C={c} mode={mode} repeats={cfg.run.repeats}")
        return 0

    mock_handle = None
    if a.mock:
        from agentic_bench.mock_server import make_server
        # fast mock timings: the smoke gates are seconds, not minutes - the mock must not
        # eat the whole window in per-token sleep (defaults suit a manual dry-run server).
        # --engine strata makes the mock speak the Strata server's surface (strata-shaped
        # /metrics, /v1/status, /props, /slots) so the Strata path smokes without one.
        mock_handle, base = make_server(port=a.mock_port, tok_delay_ms=1.0,
                                        prefill_ms_per_1k=5.0,
                                        strata=(cfg.engine == "strata"))
        cfg.base_url = base
        print(f"[mock] server on {base}" + (" (strata shape)" if cfg.engine == "strata" else ""),
              flush=True)

    client = Client(cfg.base_url, cfg.api_key, cfg.model, timeout_s=cfg.run.request_timeout_s)
    probe = client.probe()
    if not probe.get("reachable"):
        print(f"[fatal] server unreachable at {cfg.base_url}: {probe.get('health')}", flush=True)
        if mock_handle:
            mock_handle.stop()
        return 2
    if not cfg.model:
        cfg.model = probe.get("model_id") or ""
    # engine profile: detection (read-only) + the operator's choice -> launch guidance
    detected = engine_profiles.detect(client)
    profile = engine_profiles.resolve(
        cfg.engine, detected,
        max_prompt_tokens=max(cfg.run.prompt_sizes) if cfg.run.prompt_sizes else 0,
        max_c=max(cfg.run.concurrency) if cfg.run.concurrency else 0)
    counter = make_counter(cfg, client)
    det_bit = (f" service={detected.get('service')} engine={detected.get('engine_version')}"
               if detected.get("service") else "")
    print(f"[server] {cfg.base_url} model={cfg.model or '?'} ctx={probe.get('context_length')}",
          flush=True)
    print(f"[engine] profile={profile.name} family={profile.family}{det_bit}", flush=True)
    if profile.launch_hint:
        print(f"[launch] recommended: {profile.launch_hint}", flush=True)
        for n in profile.notes:
            print(f"[launch]   - {n}", flush=True)

    run_id = time.strftime("%Y%m%d-%H%M%S") + ("_" + a.label if a.label else "")
    paths = RunPaths(cfg.run.results_dir if os.path.isabs(cfg.run.results_dir)
                     else os.path.join(HERE, cfg.run.results_dir), run_id)
    orch = Orchestrator(cfg, client, counter, paths)
    # Context headroom guard: sessions stop planning turns before a prompt would exceed
    # the engine's context length (the fixed-128k cell fills the window on turn 0).
    orch.context_limit = probe.get("context_length") or 0
    orch.write_manifest({"plan": [list(p) for p in plan],
                         "engine": {"choice": cfg.engine, "profile": profile.name,
                                    "family": profile.family, "detected": detected,
                                    "launch_hint": profile.launch_hint,
                                    "notes": profile.notes}})

    t0 = time.time()
    closed_summaries, canary_baseline = [], {}
    open_results, burst_results, soak_results, warmcold_results = [], [], [], []

    try:
        # ---- canary baseline (C=1) first: the matrix compares against it
        if cfg.capability.canaries:
            canary_baseline = orch.run_canary_battery(cfg.run.prompt_sizes, c=1)
            print_canary_baseline(canary_baseline)

        # ---- the matrix
        for size in cfg.run.prompt_sizes:
            for mode in cfg.workload.context_modes:
                for c in cfg.run.concurrency:
                    if "closed" not in cfg.run.styles:
                        continue
                    tag = cfg.cell_tag(size, c, "closed", mode)
                    print(f"[cell] {tag} x{cfg.run.repeats} ...", flush=True)
                    med = orch.run_cell_repeats(tag, size, c, mode)
                    closed_summaries.append(med)
                    print(f"       tok/s={_f(med.get('throughput_tok_s'), 1)} "
                          f"ttft_p95={_f(med.get('ttft_p95_s'))}s tpot_p95={_f(med.get('tpot_p95_ms'), 1)}ms "
                          f"err={_f((med.get('error_rate') or 0) * 100, 2)}% "
                          f"SLO={'PASS' if med.get('slo_pass') else 'FAIL'}", flush=True)
                    # per-cell canary rate at this C (for the degradation comparison)
                    if cfg.capability.canaries and c != 1:
                        cur = orch.run_canary_battery([size], c=c)
                        cmp = orch.compare_canaries(canary_baseline, cur)
                        print_canary_comparison(cmp, c)
            if "open" in cfg.run.styles:
                print(f"[open] {size // 1024}k ramp ...", flush=True)
                r = orch.find_max_rps(size, cfg.workload.context_modes[0])
                open_results.append(r)
                print(f"       max sustainable RPS ~ {_f(r['max_rps'], 2)}", flush=True)
            if "burst" in cfg.run.styles:
                print(f"[burst] {size // 1024}k ...", flush=True)
                burst_results.append(orch.run_burst(size, cfg.workload.context_modes[0]))
            if "soak" in cfg.run.styles:
                print(f"[soak] {size // 1024}k ({cfg.soak.duration_s:.0f}s) ...", flush=True)
                soak_results.append(orch.run_soak(size, cfg.workload.context_modes[0]))
            if a.warm_cold:
                warmcold_results.append(orch.run_cache_warm_cold(size, 2))

        # ---- batch-invariance drift
        if cfg.capability.invariance:
            for size in cfg.run.prompt_sizes:
                inv = orch.run_invariance(size)
                print(f"[invariance] {size // 1024}k @C={inv['c']}: divergent "
                      f"{inv['divergent']}/{inv['prompts']} "
                      f"(mean similarity {_f(inv.get('mean_similarity'), 3)})", flush=True)

        # ---- canary degradation comparison vs baseline, keyed by (size, C): the
        # battery runs under each cell's REAL concurrency, so a size's pass rate at
        # C=4 and C=16 are different measurements and must not share a key.
        canary_compare = {}
        if cfg.capability.canaries and canary_baseline:
            for med in closed_summaries:
                c = med.get("C")
                if c in (None, 1):
                    continue
                cur = orch.canary_results.get(str(c), {})
                size_key = next((k for k in cur if int(k) == med["size"]), None)
                if size_key is not None:
                    entry = orch.compare_canaries(canary_baseline,
                                                  {str(size_key): cur[size_key]}).get(med["size"])
                    if entry:
                        canary_compare[f"{med['size']}x{c}"] = entry

        # ---- persist the capability-check results next to the report
        paths.write("canaries.json", orch.canary_results)
        paths.write("invariance.json", orch.invariance_results)

        # ---- report
        extra = {"open_loop": open_results, "burst": burst_results, "soak": soak_results,
                 "warm_cold": warmcold_results, "canary_compare": canary_compare}
        with open(os.path.join(paths.dir, "manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        rep = report_mod.generate_report(os.path.join(paths.dir, "report"), manifest,
                                         orch.results, orch.canary_results, orch.invariance_results,
                                         extra=extra, slo=cfg.slo)
        elapsed = time.time() - t0
        print(f"\n[done] {len(orch.results)} cell results in {elapsed:.0f}s", flush=True)
        print(f"[report] {rep['report_md']}", flush=True)

        failures = [c.get("cell") for c in orch.results
                    if c.get("style") in ("closed", "open") and not c.get("slo_pass")]
        if failures:
            print(f"[slo] cells failing SLO: {', '.join(str(x) for x in failures)}", flush=True)
        if cfg.fail_on_slo_violation and failures:
            return 1
        return 0
    finally:
        if mock_handle:
            mock_handle.stop()


def _f(v, nd=2, suffix=""):
    if v is None:
        return "n/a"
    return f"{v:.{nd}f}{suffix}" if isinstance(v, float) else str(v)


def print_canary_baseline(baseline: dict):
    """The [canaries] baseline line, None-safe: a hung/empty battery (pass_rate None
    or an anomaly marker like lane_timeout) renders n/a + ANOMALY instead of crashing
    on None (the ms01 v0.1.0 baseline crash formatted None as a float)."""
    bits = []
    for s, r in sorted(baseline.items(), key=lambda kv: int(kv[0])):
        # A hung/empty battery's rate is not a measurement: mask it n/a (a lane_timeout
        # battery carries status="timeout" rows, so its pass_rate is 0.0, not None -
        # printing 0.00 would contradict the ANOMALY marker and the other printers).
        no_data = bool(r.get("anomaly")) or r.get("pass_rate") is None
        bit = f"{s // 1024}k=" + ("n/a" if no_data else _f(r.get("pass_rate")))
        if no_data:
            bit += " ANOMALY"
        bits.append(bit)
    print(f"[canaries] baseline done: " + ", ".join(bits), flush=True)


def print_canary_comparison(cmp: dict, c: int):
    """The per-cell [canary] lines for one comparison vs the C=1 baseline, None-safe:
    a hung/empty battery (an anomaly marker or a None rate on either side) renders
    n/a + UNKNOWN - never a TypeError (the ms01 v0.1.0 crash formatted None as a
    float), never OK or DEGRADED for a battery with no usable data."""
    for k, v in cmp.items():
        no_data = (v.get("anomaly") or v.get("pass_rate") is None
                   or v.get("baseline_pass_rate") is None)
        pr = "n/a" if no_data else _f(v.get("pass_rate"))
        bpr = "n/a" if no_data else _f(v.get("baseline_pass_rate"))
        verdict = "UNKNOWN" if no_data else ("OK" if v.get("pass") else "DEGRADED")
        print(f"[canary] {k // 1024}k @C={c}: {pr} (baseline {bpr}) {verdict}", flush=True)


if __name__ == "__main__":
    sys.exit(main())