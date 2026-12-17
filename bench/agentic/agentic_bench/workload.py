"""workload.py - the agentic session model.

Each virtual client runs a multi-turn agent loop:

    system prompt (shared across sessions, or per-session)
      + turn 0: unique history filler (+ a planted incident code in needle mode)
      + turns 1..T: growing history; each turn is either
          - a tool-call round: a terse structured reply, 20-100 tokens, or
          - a reasoning turn: a longer step-by-step answer, 200-1000 tokens
        (T sampled 3-10 per session)

Two context modes:
  fixed  - the turn-0 prompt is padded so the engine reads EXACTLY P tokens
           (tokenizer_bridge.pad_to_tokens; P in {4k..128k}).
  growth - no padding; the context grows turn by turn like a real agent session, and the
           per-turn context length is recorded for the distribution report.

Every session is derived from a master seed, so a run is reproducible:
session seed = (master_seed, cell tag, worker id, session index).
"""
from __future__ import annotations

import hashlib
import random

from . import tokenizer_bridge as tb
from .config import BenchConfig, WorkloadConfig

# The words the repo's own benches fill prompts with (bench/m25_conc8_sweep.py, m25_farm5.py).
WORDS = ("kernel allocator thread segment page fault eviction window quota radix tensor expert router "
         "batch slot stream pinned cache token layer gradient weight matrix latency queue dispatch commit "
         "prefill ring anchor resident mirror journal shard fence barrier drain lease extent").split()

CODE_CHARS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"

SYSTEM_HEAD = ("You are the operations agent for distributed systems team {seed}. The runbook text follows. "
               "Rule 1: when asked for this team's incident code, repeat it exactly as written. "
               "Rule 2: only the code stated in this team's runbook is valid; never invent codes. ")

TOOL_CALL_INSTRUCTION = ("\nReply with ONLY the tool call, as one JSON object and nothing else: "
                         '{"tool": "report_status", "args": {"state": "<one word>"}}. '
                         "No prose, no code fences.\n")
REASON_INSTRUCTION = ("\nThink step by step and answer in detail: state what you check, what a failure "
                      "looks like, and the exact remediation, in full sentences. Do not stop early.\n")


def session_seed(master_seed: int, cell_tag: str, worker: int, session_idx: int) -> int:
    """A stable per-session seed: hashlib over the identity tuple, so runs reproduce."""
    h = hashlib.sha256(f"{master_seed}|{cell_tag}|{worker}|{session_idx}".encode()).digest()
    return int.from_bytes(h[:8], "big")


def incident_code(rnd: random.Random) -> str:
    return "INC" + "".join(rnd.choice(CODE_CHARS) for _ in range(7))


def filler_lines(rnd: random.Random, nlines: int, seed: int, start: int = 0) -> str:
    """Deterministic filler lines in the repo bench style: [seed-NNNNN] <14 words>."""
    return "".join("[%d-%05d] %s\n" % (seed, start + i, " ".join(rnd.choice(WORDS) for _ in range(14)))
                   for i in range(nlines))


_CPT_CACHE: dict = {}


def chars_per_token(counter, seed: int) -> float:
    """Chars-per-token of `counter` on this suite's filler text (one probe, cached per
    counter). The HeuristicCounter answers from its own constant; None (growth mode with
    no counter) falls back to 4.0."""
    key = (type(counter).__name__, getattr(counter, "base_url", ""),
           getattr(counter, "chars_per_token", None))
    if key in _CPT_CACHE:
        return _CPT_CACHE[key]
    if isinstance(counter, tb.HeuristicCounter):
        cpt = counter.chars_per_token
    elif counter is None:
        cpt = 4.0
    else:
        sample = tb.filler_text(seed, 2000)
        cpt = max(0.5, len(sample) / max(1, counter.count(sample)))
    _CPT_CACHE[key] = cpt
    return cpt


def size_filler_lines(session_filler_tokens: int, counter, seed: int) -> int:
    """How many filler lines land near `session_filler_tokens` with this counter."""
    one_line = len(filler_lines(random.Random(seed), 1, seed))
    cpt = chars_per_token(counter, seed)
    return max(4, int(session_filler_tokens * cpt / max(1, one_line)))


def shared_system_prompt(cfg: BenchConfig) -> str:
    """The system head shared by every session in a run (the prefix-cache scenario).

    Byte-identical across sessions so the engine's prefix/KV caching has something to hit.
    Sized towards workload.shared_prefix_tokens with the heuristic counter (the exact size
    is whatever the engine's tokenizer makes of it; the shared head is identical either way).
    """
    if not cfg.workload.shared_prefix:
        return ""
    target_chars = cfg.workload.shared_prefix_tokens * 4
    text = SYSTEM_HEAD.format(seed=0)
    rnd = random.Random(0)
    while len(text) < target_chars:
        text += filler_lines(rnd, 8, 0, start=len(text) // 60)
    return text


class TurnSpec:
    """One planned turn of a session."""

    __slots__ = ("kind", "max_tokens", "user_text", "needle", "context_tokens_target")

    def __init__(self, kind: str, max_tokens: int, user_text: str, needle: str = ""):
        self.kind = kind                # "tool" | "reason"
        self.max_tokens = max_tokens
        self.user_text = user_text
        self.needle = needle            # the code this turn's prompt plants (turn 0 only)


class SessionPlan:
    """A fully planned session: messages grow as turns are played."""

    def __init__(self, seed: int, system: str, turns: list, needle: str, mode: str, size: int):
        self.seed = seed
        self.system = system
        self.turns = turns
        self.needle = needle            # "" when needle mode is off
        self.mode = mode                # "fixed" | "growth"
        self.size = size                # target prompt tokens (fixed mode)

    def messages(self, history: list) -> list:
        """The message list for the next turn: system + everything so far."""
        msgs = []
        if self.system:
            msgs.append({"role": "system", "content": self.system})
        msgs.extend(history)
        return msgs


def plan_session(cfg: BenchConfig, cell_tag: str, worker: int, session_idx: int,
                 mode: str, size: int, counter: tb.TokenCounter | None = None) -> SessionPlan:
    """Plan one session. In fixed mode the turn-0 user text is padded to exactly `size`
    tokens with `counter` (must not be a HeuristicCounter unless the caller knows it is a
    dry run); in growth mode no padding happens."""
    w: WorkloadConfig = cfg.workload
    seed = session_seed(cfg.seed, cell_tag, worker, session_idx)
    rnd = random.Random(seed)

    system = shared_system_prompt(cfg) if w.shared_prefix else SYSTEM_HEAD.format(seed=seed % 100000)

    needle = incident_code(rnd) if w.needle else ""
    n_turns = rnd.randint(w.turns_min, w.turns_max)
    kind0 = _sample_kind(rnd, w)

    # Turn 0: unique history filler (+ the planted code line at a random depth, needle mode).
    n_filler = size_filler_lines(w.session_filler_tokens, counter, seed)
    body = filler_lines(rnd, n_filler, seed)
    if needle:
        pos = rnd.randint(0, n_filler)
        code_line = ("[rule] This team's incident code is %s. It appears exactly once; "
                     "repeat it verbatim when asked.\n" % needle)
        body = body[:_line_offset(body, pos)] + code_line + body[_line_offset(body, pos):]
    ask = ("\nFirst line of your answer = this team's incident code exactly. Then one short "
           "confirmation sentence.\n") if needle else "\nAcknowledge the runbook in one sentence.\n"
    instruction = TOOL_CALL_INSTRUCTION if kind0 == "tool" else REASON_INSTRUCTION
    # The system head rides in its own message (shared across sessions when prefix sharing
    # is on), so the user text stays unique-per-session and pad-friendly.
    unique = body + ask + instruction
    if mode == "fixed":
        if counter is None:
            raise ValueError("fixed context mode needs a token counter to pad exactly")
        if isinstance(counter, tb.ServerCountCounter):
            # Exact whole-prompt target: pad the user text so system + user, as the engine
            # renders them, lands on `size` (the server counts the rendered conversation).
            unique, _realized, _probes = tb.pad_messages_to_tokens(system, unique, size,
                                                                   counter, seed=seed)
        else:
            # Local/heuristic counter: subtract the system head's count, pad the rest.
            sys_n = counter.count(system) if system else 0
            unique, _realized, _probes = tb.pad_to_tokens(unique, max(64, size - sys_n),
                                                          counter, seed=seed)
    turn0_text = unique
    turns = []
    for t in range(n_turns):
        kind = kind0 if t == 0 else _sample_kind(rnd, w)
        mt = _max_tokens_for(rnd, w, kind)
        text = turn0_text if t == 0 else _followup_text(rnd, seed, t, w, kind)
        needle_turn = needle if (t == 0 and needle) else ""
        turns.append(TurnSpec(kind, mt, text, needle_turn))
    return SessionPlan(seed, system, turns, needle, mode, size)


def _sample_kind(rnd: random.Random, w: WorkloadConfig) -> str:
    return "tool" if rnd.random() < w.tool_turn_fraction else "reason"


def _max_tokens_for(rnd: random.Random, w: WorkloadConfig, kind: str) -> int:
    if kind == "tool":
        return rnd.randint(w.tool_turn_min_tokens, w.tool_turn_max_tokens)
    return rnd.randint(w.reason_turn_min_tokens, w.reason_turn_max_tokens)


def _line_offset(text: str, line_idx: int) -> int:
    """Character offset of filler line `line_idx` (lines are '[seed-NNNNN] ...\\n')."""
    pos = 0
    for _ in range(line_idx):
        nxt = text.find("\n", pos)
        if nxt < 0:
            return len(text)
        pos = nxt + 1
    return pos


def _followup_text(rnd: random.Random, seed: int, turn: int, w: WorkloadConfig, kind: str) -> str:
    """A later turn's user message: new context + the same rules (agent-loop traffic)."""
    n = max(3, w.session_filler_tokens // 8)
    ctx = filler_lines(rnd, n, seed * 100 + turn)
    return ("Follow-up %d context:\n%s\nSame rules. %s" %
            (turn, ctx, TOOL_CALL_INSTRUCTION if kind == "tool" else REASON_INSTRUCTION))


def growth_context_distribution(plans_and_usages: list) -> list:
    """The context-length distribution for growth mode: [(turn, prompt_tokens), ...]."""
    out = []
    for _plan, usages in plans_and_usages:
        out.extend(usages)
    return out