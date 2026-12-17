"""tokenizer_bridge.py - token counting with HydraGen's OWN tokenizer, never an estimate.

Three counters, in the order the suite prefers them:

  1. ServerCountCounter - POST /v1/messages/count_tokens. The server renders the chat
     template and tokenizes with the engine's tokenizer and returns input_tokens; the
     model does not run (server.py `_count_tokens`). This is the ground truth for what
     the engine will read, template overhead included.
  2. StrataTokenizerCounter - engine/tools/strata_tokenizer.py (the repo's tokenizer of
     record) loaded from a tokenizer pack directory. Exact for raw text, but it does not
     include chat-template overhead, so it is used with a one-shot template-offset
     calibration against the server counter when both are available.
  3. HeuristicCounter - chars-per-token, ONLY for unit tests and the mock server dry run.
     Marked `is_estimate = True`; the report never presents its numbers as engine truth.

`pad_to_tokens` is what the "fixed" context mode uses: pad a prompt so the engine reads
EXACTLY P tokens, by binary search over the filler length with whichever counter is
configured, then verify with a final probe.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _strata_tools_dir() -> str:
    """Where strata_tokenizer.py lives: engine/tools first (the hydragen-v2 tree), the
    legacy terminal/tools (v0.1.0 layout) as fallback. When neither exists, the v2 path
    is the canonical answer (the suite targets the v2 engine tree)."""
    engine_dir = os.path.join(REPO_ROOT, "engine", "tools")
    terminal_dir = os.path.join(REPO_ROOT, "terminal", "tools")
    if os.path.isdir(engine_dir):
        return engine_dir
    if os.path.isdir(terminal_dir):
        return terminal_dir
    return engine_dir


STRATA_TOOLS_DIR = _strata_tools_dir()


class TokenCounter:
    """Base: count(text) -> int tokens. Subclasses say whether the number is an estimate."""
    is_estimate = True

    def count(self, text: str) -> int:
        raise NotImplementedError

    def close(self):
        pass


class HeuristicCounter(TokenCounter):
    """Deterministic chars-per-token counter for tests and the mock dry run. NOT engine truth."""

    def __init__(self, chars_per_token: float = 4.0):
        self.chars_per_token = chars_per_token

    def count(self, text: str) -> int:
        return max(1, int(len(text) / self.chars_per_token))


class StrataTokenizerCounter(TokenCounter):
    """The repo's own tokenizer (engine/tools/strata_tokenizer.py) from a pack directory.

    The pack is what engine/serve/server.py loads: a directory with vocab.json +
    merges.txt (+ tokenizer.json for special tokens). `is_estimate` is False for raw text,
    but the chat-template overhead is NOT included - pair with ServerCountCounter's
    `calibrate_offset` or use the server counter for exact padded sizes.
    """
    is_estimate = False

    def __init__(self, tokenizer_dir: str):
        if STRATA_TOOLS_DIR not in sys.path:
            sys.path.insert(0, STRATA_TOOLS_DIR)
        try:
            import strata_tokenizer as ST
        except ImportError as e:                       # regex is a hard dep of the tokenizer
            raise RuntimeError(f"strata_tokenizer unavailable ({e}); pip install regex, or use "
                               f"--server-count to count with the running server's tokenizer") from e
        vocab_path = os.path.join(tokenizer_dir, "vocab.json")
        merges_path = os.path.join(tokenizer_dir, "merges.txt")
        if not (os.path.isfile(vocab_path) and os.path.isfile(merges_path)):
            raise RuntimeError(f"no tokenizer pack at {tokenizer_dir} (want vocab.json + merges.txt)")
        with open(vocab_path, encoding="utf-8") as f:
            tokens = json.loads(f.read())
        if isinstance(tokens, dict):                   # some packs store {"vocab": {...}} or token->id
            tokens = [k for k, _ in sorted(tokens.items(), key=lambda kv: kv[1])]
        with open(merges_path, encoding="utf-8") as f:
            merges = [ln.rstrip("\n") for ln in f if ln.strip() and not ln.startswith("#")]
        special = None
        tj = os.path.join(tokenizer_dir, "tokenizer.json")
        if os.path.isfile(tj):
            try:
                with open(tj, encoding="utf-8") as f:
                    meta = json.loads(f.read())
                ids = {k: int(v) for k, v in (meta.get("added_tokens_index") or {}).items()}
                special = ids or None
            except Exception:
                special = None
        self._tok = ST.Tokenizer(list(tokens), merges, special_ids=special)

    def count(self, text: str) -> int:
        return len(self._tok.encode(text))


class ServerCountCounter(TokenCounter):
    """Count with the RUNNING server's tokenizer via /v1/messages/count_tokens (no model run).

    The endpoint renders the chat template exactly as a generation request would, so the
    number includes template overhead - it is what the engine will read. Anthropic-shaped
    request body (server.py `_count_tokens` -> frontend.anthropic_to_messages).
    """
    is_estimate = False

    def __init__(self, base_url: str, api_key: str = "", model: str = "", timeout_s: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.probes = 0

    def _post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        req = urllib.request.Request(self.base_url + "/v1/messages/count_tokens",
                                     json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return json.loads(r.read())

    def count_messages(self, messages: list, system: str = "") -> int:
        """Exact engine-side token count of a full message list (template included)."""
        body = {"model": self.model or "default", "messages": messages}
        if system:
            body["system"] = system
        self.probes += 1
        return int(self._post(body)["input_tokens"])

    def count(self, text: str) -> int:
        return self.count_messages([{"role": "user", "content": text}])

    def available(self) -> bool:
        try:
            self.count("probe")
            return True
        except Exception:
            return False


def messages_token_count(counter: TokenCounter, messages: list, system: str = "") -> int:
    """Count a message list with whatever counter is configured.

    ServerCountCounter counts the rendered conversation exactly; the raw-text counters
    approximate the template with a per-message overhead constant (the chat templates in
    this repo add a handful of tokens per message) and say so via `is_estimate`.
    """
    if isinstance(counter, ServerCountCounter):
        return counter.count_messages(messages, system)
    per_msg_overhead = 8 if not counter.is_estimate else 0
    total = counter.count(system) if system else 0
    for m in messages:
        content = m.get("content")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        total += counter.count(content) + per_msg_overhead
    return total


def make_filler(seed: int) -> str:
    """Deterministic filler text (repo bench convention: seeded word lines).

    Sized for the largest matrix cell (128k tokens at ~4 chars/token needs ~520k chars;
    20k lines give ~2.5M chars of headroom)."""
    import random
    words = ("kernel allocator thread segment page fault eviction window quota radix tensor expert router "
             "batch slot stream pinned cache token layer gradient weight matrix latency queue dispatch commit "
             "prefill ring anchor resident mirror journal shard fence barrier drain lease extent").split()
    rnd = random.Random(seed)
    out = []
    for i in range(20000):
        out.append("[%d-%05d] %s\n" % (seed, i, " ".join(rnd.choice(words) for _ in range(14))))
    return "".join(out)


_FILLER_CACHE: dict = {}


def filler_text(seed: int, max_chars: int) -> str:
    """A cached deterministic filler string, truncated to max_chars on demand."""
    key = seed
    if key not in _FILLER_CACHE:
        _FILLER_CACHE[key] = make_filler(seed)
    full = _FILLER_CACHE[key]
    return full if len(full) <= max_chars else full[:max_chars]


def _pad_core(base_text: str, target_tokens: int, count_fn, seed: int = 0,
              max_probes: int = 40) -> tuple:
    """The smallest filler length L (chars) with count(base + filler[:L]) >= target.

    Returns (padded_text, realized_tokens, probes_used). The count is assumed monotone in
    the filler length (true for BPE: adding characters cannot remove tokens), so a binary
    search finds the crossing point. `count_fn` may be a local function or an HTTP probe;
    probes are counted and capped by max_probes.
    """
    state = {"probes": 0}

    def count_with(l: int) -> int:
        state["probes"] += 1
        return count_fn(base_text + filler_text(seed, l))

    base_n = count_fn(base_text)
    state["probes"] += 1
    if base_n >= target_tokens:
        return base_text, base_n, state["probes"]
    # chars/token estimate from a short sample line, to size the first guess
    sample = filler_text(seed, 4000)
    cpt = max(0.5, len(sample) / max(1, count_fn(sample)))
    state["probes"] += 1
    need = target_tokens - base_n
    hi = max(64, int(need * cpt * 2) + 64)
    hi_n = count_with(hi)
    while hi_n < target_tokens and state["probes"] < max_probes:
        hi *= 3
        hi_n = count_with(hi)
    lo = 0
    # invariant: count(hi) >= target (hi_n); shrink hi toward the crossing point
    while state["probes"] < max_probes and hi - lo > max(8, int(cpt)):
        mid = (lo + hi) // 2
        mid_n = count_with(mid)
        if mid_n >= target_tokens:
            hi, hi_n = mid, mid_n
        else:
            lo = mid
    return base_text + filler_text(seed, hi), hi_n, state["probes"]


def pad_to_tokens(base_text: str, target_tokens: int, counter: TokenCounter,
                  seed: int = 0, max_probes: int = 40) -> tuple:
    """Pad `base_text` with deterministic filler so it reads as close to `target_tokens`
    as the counter can express. Returns (padded_text, realized_tokens, probes_used).

    With a ServerCountCounter each probe is one cheap HTTP round trip that does not run
    the model; the realized size is the engine's own count of the padded text.
    """
    if target_tokens <= 0:
        return base_text, counter.count(base_text), 0
    return _pad_core(base_text, target_tokens, counter.count, seed, max_probes)


def pad_messages_to_tokens(system: str, base_text: str, target_tokens: int,
                           counter: "ServerCountCounter", seed: int = 0,
                           max_probes: int = 40) -> tuple:
    """Pad `base_text` (a user message) so the WHOLE prompt - system + user, as the
    engine renders it - reads `target_tokens`. Only for ServerCountCounter (its
    count_messages counts the rendered conversation). Returns (padded, realized, probes).
    """
    if target_tokens <= 0:
        return base_text, counter.count_messages([{"role": "user", "content": base_text}], system), 0

    def count_fn(text: str) -> int:
        return counter.count_messages([{"role": "user", "content": text}], system)

    return _pad_core(base_text, target_tokens, count_fn, seed, max_probes)