"""agentic_bench - the agentic AI-engine concurrency test suite.

Workload model: multi-turn agent sessions (system prompt + growing history +
tool-call rounds) against any OpenAI-compatible engine server - the in-repo
HydraGen engine (engine/serve/server.py), the Strata product server, or a
third-party engine (the porting contract is PORTING.md) - with fixed-size and
growth context modes, a shared prefix scenario, canary/degeneracy/batch-
invariance capability checks under load, a configurable SLO template, and a
report generator.

Everything here is client-side: timing is measured at the client wall clock
around SSE streaming (first content chunk = TTFT), the convention the repo's
own benches use (bench/m25_conc8_sweep.py, docs/BENCHMARKS.md). The engine is
never modified.
"""

__version__ = "0.1.0"