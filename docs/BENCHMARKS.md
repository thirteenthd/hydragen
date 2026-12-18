# HydraGen `v0.1.0` Benchmarks & Verification

## Current Status (`v0.1.0`)

Headline performance numbers for `v0.1.0` are **intentionally deferred** until the new multi-turn agentic concurrency benchmark suite (`bench/agentic/`) finishes review and runs end-to-end against the released `v0.1.0` engine.

### Why we are waiting for the agentic suite

Single-prompt synthetic runs hide the real regimes that matter for multi-session agent fleets:
- Bimodal output shapes (short tool calls mixed with long reasoning turns).
- Multi-turn context growth and prefix-cache reuse (warm vs. cold turns across 4k–128k prompts).
- Concurrency scaling (`C = 1, 2, 4, 8, 16`) under both closed-loop and open-loop arrival traffic, plus burst and soak stability.
- End-to-end quality gates under load (needle/QA canaries, degeneracy detection, and batch-invariance drift).

Once the `bench/agentic/` suite lands on `hydragen-v2` and completes its full matrix run on `v0.1.0`, the measured tables, latency distributions, and reproduction commands will be published directly on this page and summarized in the root [README.md](../README.md).

---

## Verification Suites Available Today

### 1. C++ Engine Unit Suite

Runs non-model unit tests covering `VramPool`, `PagedKV`, `BasinKV`, `StateIOService`, `hg_env` precedence and default predicates, demand-aware tier-keep sizing, and hybrid CPU pool affinity/thread resolution:

```bash
./build/hydragen_v2_core_test --unit
```

*(Requires an idle NVIDIA GPU or ≥ 2 GiB free VRAM for the CUDA context checks.)*

### 2. Python Serve & Telemetry Suite

From `engine/`:

```bash
# Targeted v0.1.0 telemetry, hg_env, and Prometheus checks
python -m unittest serve.test_hg_env serve.test_monitor serve.test_prometheus

# Full serve suite
python -m unittest discover -s serve -t . -p "test_*.py"
```

---

## Milestone Verification Reports & Archives

- **Per-milestone `v0.1.0` verification packets:** [docs/reports/](reports/) (including [report-m6-phaseA.md](reports/report-m6-phaseA.md), [report-m6-windows.md](reports/report-m6-windows.md), [report-m2c.md](reports/report-m2c.md), [report-m2a.md](reports/report-m2a.md), and the `M3`/`M4`/`M5` reports).
- **Full notarized experiment ledger:** [docs/CHANGES.md](CHANGES.md).
- **Historical `v0.0.2` (Strata-fork era) benchmark tables:** [docs/archive/BENCHMARKS-v0.0.2.md](archive/BENCHMARKS-v0.0.2.md) and [docs/archive/FINAL_REPORT-2026-11-12.md](archive/FINAL_REPORT-2026-11-12.md).
