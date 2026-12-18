"""config.py - the workload / matrix / SLO configuration, with the owner-approved defaults.

Every knob of the suite lives here as a plain dataclass that round-trips through JSON, so a
run can be pinned to a config file (reproducibility) and overridden per invocation. The
defaults are the design the owner approved:

  * prompt sizes 4k..128k, concurrency C in {1, 2, 4, 8, 16}, closed-loop primary,
    open-loop Poisson secondary, burst / soak / cache warm-vs-cold special runs;
  * agentic sessions: 3-10 turns, bimodal outputs (short tool calls ~20-100 tokens,
    longer reasoning turns ~200-1k), fixed and growth context modes, shared prefix;
  * per cell: warmup discarded, steady state >= 5 min or >= 200 requests, 3 repeats,
    median reported;
  * SLO template: P95 TTFT < 2 s at <=32k prompts, < 8 s at 128k (linear between the
    anchors), P95 TPOT < 50 ms, error rate < 0.1%.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any

DEFAULT_PROMPT_SIZES = [4096, 8192, 16384, 32768, 65536, 131072]
DEFAULT_CONCURRENCY = [1, 2, 4, 8, 16]
DEFAULT_REPEATS = 3


@dataclass
class WorkloadConfig:
    """The agentic session shape."""
    turns_min: int = 3                       # sessions run 3..10 turns (sampled)
    turns_max: int = 10
    tool_turn_min_tokens: int = 20           # bimodal outputs: short tool calls
    tool_turn_max_tokens: int = 100
    reason_turn_min_tokens: int = 200        # ... mixed with longer reasoning turns
    reason_turn_max_tokens: int = 1000
    tool_turn_fraction: float = 0.5          # share of turns that are tool-call rounds
    think_time_s: list = field(default_factory=lambda: [0.5, 2.0])   # gap between sessions
    turn_gap_s: list = field(default_factory=lambda: [0.0, 0.25])    # gap between turns
    shared_prefix: bool = True               # all sessions share one system head (prefix-cache scenario)
    shared_prefix_tokens: int = 2048         # target size of the shared system head
    session_filler_tokens: int = 512         # unique per-session history filler at turn 0
    needle: bool = True                      # embed a per-session incident code the model must echo
    context_modes: list = field(default_factory=lambda: ["fixed", "growth"])
    fillers_per_line: int = 14               # words per filler line (repo bench convention)

    def __post_init__(self):
        if self.turns_min < 1 or self.turns_max < self.turns_min:
            raise ValueError("turns_min/turns_max out of order")
        if not 0.0 <= self.tool_turn_fraction <= 1.0:
            raise ValueError("tool_turn_fraction must be in [0, 1]")


@dataclass
class RunConfig:
    """Matrix shape, steady-state gates, repetition, and output paths."""
    prompt_sizes: list = field(default_factory=lambda: list(DEFAULT_PROMPT_SIZES))
    concurrency: list = field(default_factory=lambda: list(DEFAULT_CONCURRENCY))
    styles: list = field(default_factory=lambda: ["closed"])   # closed | open | burst | soak
    repeats: int = DEFAULT_REPEATS
    warmup_requests: int = 20                # discarded per cell before steady state counts
    min_steady_requests: int = 200           # steady state ends at >= this many ...
    min_steady_s: float = 300.0              # ... or >= this many STEADY-PHASE seconds (clock starts at the first record beyond warmup, not cell start; either gate ends the cell)
    max_cell_s: float = 0.0                  # hard ceiling per cell (0 = no ceiling; soak sets its own)
    request_timeout_s: float = 1800.0        # per-request wall timeout (repo benches use 1800-3600)
    metrics_poll_s: float = 2.0              # GET /metrics sampling interval during a cell
    results_dir: str = "results"
    export_request_csv: bool = False         # per-cell per-request CSVs (large; off by default)

    def __post_init__(self):
        if self.repeats < 1:
            raise ValueError("repeats must be >= 1")
        for name in ("prompt_sizes", "concurrency"):
            xs = getattr(self, name)
            if not xs or any(int(x) <= 0 for x in xs):
                raise ValueError(f"{name} must be positive integers")
        bad = [s for s in self.styles if s not in ("closed", "open", "burst", "soak")]
        if bad:
            raise ValueError(f"unknown styles: {bad}")


@dataclass
class OpenLoopConfig:
    """Open-loop Poisson arrivals: find the max sustainable RPS."""
    start_rps: float = 0.5                   # first rate tried in the ramp search
    ramp_factor: float = 1.5                 # rate *= factor per step until the SLO breaks
    window_s: float = 120.0                  # each rate is offered for at least this long
    min_requests: int = 50                   # ... or this many completions
    max_inflight: int = 64                   # safety cap on simultaneous open-loop requests


@dataclass
class BurstConfig:
    """Burst: C jumps 1 -> 16 -> 1 to test scheduling under spikes."""
    phases: list = field(default_factory=lambda: [[1, 60.0], [16, 60.0], [1, 60.0]])


@dataclass
class SoakConfig:
    """Soak: ~1 h at ~70% of the knee."""
    duration_s: float = 3600.0
    knee_fraction: float = 0.7               # of the knee's aggregate throughput
    fallback_c: int = 4                      # C used when no capability curve is available
    bucket_s: float = 300.0                  # latency-drift bucket width


@dataclass
class SLOConfig:
    """The SLO template (configurable). None disables a check."""
    ttft_p95_s_at_32k: float = 2.0           # P95 TTFT < 2 s at prompts <= 32k
    ttft_p95_s_at_128k: float = 8.0          # ... < 8 s at 128k (linear between the anchors)
    tpot_p95_ms: float = 50.0                # P95 TPOT < 50 ms
    error_rate_max: float = 0.001            # error/timeout rate < 0.1%

    def ttft_p95_s(self, prompt_tokens: int) -> float:
        """The TTFT ceiling for a prompt size: 2 s up to 32k, linear to 8 s at 128k."""
        lo, hi = 32768, 131072
        if prompt_tokens <= lo:
            return self.ttft_p95_s_at_32k
        if prompt_tokens >= hi:
            return self.ttft_p95_s_at_128k
        frac = (prompt_tokens - lo) / (hi - lo)
        return self.ttft_p95_s_at_32k + frac * (self.ttft_p95_s_at_128k - self.ttft_p95_s_at_32k)


@dataclass
class CapabilityConfig:
    """Capability checks under load (not just throughput)."""
    canaries: bool = True                    # known-answer prompts at each size vs the C=1 baseline
    canary_tolerance: float = 0.0            # allowed absolute pass-rate drop vs baseline
    invariance: bool = True                  # greedy + fixed seed: C=1 vs C=16 batch-invariance drift
    invariance_c: int = 16                   # load-side concurrency: this many worker lanes run
                                             # the prompt list (replicated when prompts < lanes),
                                             # so the reported C is what actually executes
    invariance_prompts: int = 4
    degeneracy: bool = True                  # repetition loops / truncation / empty / premature EOS


@dataclass
class BenchConfig:
    """The whole suite configuration."""
    base_url: str = "http://127.0.0.1:8181"
    api_key: str = ""
    model: str = ""                          # "" = ask the server (/v1/models)
    engine: str = "auto"                     # auto | hydragen | strata | openai-compatible
                                             # (engine_profiles.py: detection + launch
                                             # equivalence guidance; auto detects)
    tokenizer_dir: str = ""                  # HydraGen tokenizer pack (engine/tools/strata_tokenizer.py)
    server_count: bool = True                # count tokens with the server's own tokenizer (count_tokens endpoint)
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)
    run: RunConfig = field(default_factory=RunConfig)
    open_loop: OpenLoopConfig = field(default_factory=OpenLoopConfig)
    burst: BurstConfig = field(default_factory=BurstConfig)
    soak: SoakConfig = field(default_factory=SoakConfig)
    slo: SLOConfig = field(default_factory=SLOConfig)
    capability: CapabilityConfig = field(default_factory=CapabilityConfig)
    seed: int = 1234                         # master seed: every session derives from (seed, cell, worker, session)
    fail_on_slo_violation: bool = False      # exit code 1 when an SLO fails (results are still written)

    # ------------------------------------------------------------- JSON round trip
    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def from_dict(cls, d: dict) -> "BenchConfig":
        cfg = cls()
        for k, v in (d or {}).items():
            if not hasattr(cfg, k):
                continue                     # unknown keys are ignored, never fatal
            cur = getattr(cfg, k)
            if dataclasses.is_dataclass(cur) and isinstance(v, dict):
                setattr(cfg, k, _merge_dataclass(cur, v))
            else:
                setattr(cfg, k, v)
        return cfg

    @classmethod
    def load(cls, path: str) -> "BenchConfig":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    # ------------------------------------------------------------- helpers
    def cell_tag(self, size: int, c: int, style: str, mode: str) -> str:
        return f"{mode}-{size // 1024}k-C{c}-{style}"


def _merge_dataclass(dc, d: dict):
    """Overlay a JSON dict onto a dataclass, REBUILDING the instance so __post_init__
    validation runs on the merged values (unknown keys ignored, never fatal)."""
    fields = {f.name: getattr(dc, f.name) for f in dataclasses.fields(dc)}
    for k, v in d.items():
        if k in fields:
            fields[k] = v
    return type(dc)(**fields)


def smoke_preset(cfg: BenchConfig) -> BenchConfig:
    """The smoke preset: one tiny cell (4k, C=1), short gates, canaries + invariance on.

    Used for harness evidence without touching the GPU for long; every gate that a full
    matrix run would respect is shrunk to seconds.
    """
    cfg.run.prompt_sizes = [4096]
    cfg.run.concurrency = [1]
    cfg.run.styles = ["closed"]
    cfg.run.repeats = 1
    cfg.run.warmup_requests = 2
    cfg.run.min_steady_requests = 8
    cfg.run.min_steady_s = 10.0
    cfg.run.metrics_poll_s = 0.5
    cfg.workload.context_modes = ["fixed"]
    cfg.capability.canaries = True
    cfg.capability.invariance = True
    cfg.capability.invariance_c = 1          # C=16 is meaningless in a 1-worker smoke; compare C=1 vs itself
    return cfg