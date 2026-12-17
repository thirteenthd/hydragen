"""canaries.py - capability checks under load, not just throughput.

  * Canaries: known-answer prompts at each prompt size. The C=1 cell is the baseline;
    every other cell's canary pass rate must not drop below it (beyond the configured
    tolerance). Two families, both repo-native:
      - needle recall: a unique code planted at a known depth in filler, echoed on ask
        (tools/needle_battery.py, bench/m25_conc8_sweep.py convention);
      - fixed QA: deterministic known answers (bench/battery_quality.py convention).
  * Degeneracy detectors: repetition loops, truncation, empty outputs, premature EOS -
    run on every workload response, flagged per request, counted per cell.
  * Batch-invariance drift: greedy decoding (temperature 0) + fixed seed; the same prompt
    run alone (C=1) vs inside a C=16 load must produce the same tokens. Real engines can
    diverge under batching; this check exists to SEE it, not to prevent it.
"""
from __future__ import annotations

import random
import re
import statistics

from . import workload as wl

# Fixed known-answer QA (deterministic; the expected substring is checked case-insensitively).
QA_CANARIES = [
    ("What is 17 times 23? Answer with just the number.", "391"),
    ("List all prime numbers between 90 and 110 in ascending order, comma separated, no other text.",
     "97, 101, 103, 107"),
    ("Which is larger, 9/10 or 10/11? Answer with just the fraction.", "10/11"),
    ("What does GTIN stand for? Answer in a few words.", "Global Trade Item Number"),
]


def needle_canary(prompt_tokens: int, seed: int, counter) -> tuple:
    """A needle-recall canary sized towards `prompt_tokens` with the configured counter.

    Returns (prompt_text, expected_code, realized_tokens). The code is planted at ~70%
    depth in the filler (the repo's needle batteries plant mid-to-late); the answer must
    contain it verbatim. Sizing uses whichever counter the suite has (the server's own
    tokenizer preferred); the realized size is measured and returned, not assumed.
    """
    from . import tokenizer_bridge as tb
    rnd = random.Random(seed)
    code = wl.incident_code(rnd)
    head = "You are a meticulous archivist. Context follows.\n"
    rack = seed % 97
    code_line = f"CODEX NOTE: the maintenance window token for rack {rack} is {code}.\n"
    tail = (f"\nWhat is the maintenance window token for rack {rack}? "
            "Answer with just the token.")
    overhead_n = counter.count(head) + counter.count(code_line) + counter.count(tail)
    body_target = max(8, prompt_tokens - overhead_n)
    body, _body_realized, _probes = tb.pad_to_tokens("", body_target, counter, seed=seed)
    # plant the code line at ~70% depth of the filler
    lines = body.count("\n") or 1
    pos = int(lines * 0.7)
    off = 0
    for _ in range(pos):
        nxt = body.find("\n", off)
        if nxt < 0:
            break
        off = nxt + 1
    prompt = head + body[:off] + code_line + body[off:] + tail
    realized = counter.count(prompt)
    return prompt, code, realized


def check_canary_answer(answer: str, expected: str) -> bool:
    return expected.lower() in (answer or "").lower()


# ------------------------------------------------------------------ degeneracy detectors
_NGRAM = 6          # word 6-gram repetition window
_NGRAM_REPEATS = 3  # the same 6-gram this many times = a loop


def detect_degeneracy(content: str, finish_reason: str | None,
                      completion_tokens: int | None, min_expected_tokens: int | None = None,
                      reasoning: str = "", tool_calls: list | None = None) -> dict:
    """Flags for one response. Any True is a defect the cell summary counts.

    content, reasoning_content AND tool_calls all count as model output: a response
    that streamed only a tool call (the agent workload's short replies) or only
    reasoning is NOT empty, and a tool-call answer is complete in itself - never a
    "premature EOS" against the turn's reasoning budget.
    """
    flags = {"repetition": False, "empty": False, "truncated": False, "premature_eos": False}
    text = (content or "").strip()
    if not text and not (reasoning or "").strip() and not tool_calls:
        flags["empty"] = True
        return flags
    flags["truncated"] = finish_reason == "length"
    if text:
        words = re.findall(r"\S+", text.lower())
        if len(words) >= _NGRAM * _NGRAM_REPEATS:
            grams = {}
            for i in range(len(words) - _NGRAM + 1):
                g = " ".join(words[i:i + _NGRAM])
                grams[g] = grams.get(g, 0) + 1
                if grams[g] >= _NGRAM_REPEATS:
                    flags["repetition"] = True
                    break
    if (min_expected_tokens is not None and completion_tokens is not None
            and finish_reason == "stop" and completion_tokens < min_expected_tokens
            and not tool_calls):
        # Ended "naturally" far below what the turn asked for: premature EOS suspect.
        flags["premature_eos"] = completion_tokens < min_expected_tokens * 0.25
    return flags


def any_degeneracy(flags: dict) -> bool:
    return any(flags.values())


# ------------------------------------------------------------------ batch invariance
def compare_invariance(base_text: str, loaded_text: str) -> dict:
    """Compare a greedy C=1 output with the same prompt's output under C=16 load.

    Exact equality is the bar; on divergence we report where they first differ and a
    difflib-style similarity so the report can tell "one token off" from "completely
    different answer".
    """
    import difflib
    a = (base_text or "").strip()
    b = (loaded_text or "").strip()
    out = {"equal": a == b, "first_diff": None, "similarity": None}
    if a == b:
        out["similarity"] = 1.0
        return out
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            out["first_diff"] = i
            break
    out["first_diff"] = n if out["first_diff"] is None else out["first_diff"]
    out["similarity"] = difflib.SequenceMatcher(None, a, b).ratio()
    return out


def invariance_summary(comparisons: list) -> dict:
    """Aggregate the per-prompt comparisons: divergence rate + mean similarity."""
    if not comparisons:
        return {"prompts": 0, "divergent": 0, "divergence_rate": None, "mean_similarity": None}
    div = sum(1 for c in comparisons if not c["equal"])
    sims = [c["similarity"] for c in comparisons if c.get("similarity") is not None]
    return {"prompts": len(comparisons), "divergent": div,
            "divergence_rate": div / len(comparisons),
            "mean_similarity": statistics.fmean(sims) if sims else None,
            "comparisons": comparisons}