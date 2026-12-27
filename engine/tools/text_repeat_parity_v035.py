#!/usr/bin/env python3
"""Measure how a repeated text prompt behaves in one live engine session.

The vision cache gate (engine/tools/vision_cache_isolation_v035.py) compares text answers before and
after picture traffic.  To read that comparison you have to know what the engine does to a repeated
text prompt with no picture anywhere in sight, which is what this probe measures: the same padded
prompt, greedy, several times, in one process, and the token match of every answer against the first.

Run it against the candidate and against the binary you are shipping from, with the same arguments and
the same environment, and compare the two sequences.  That is how the gate's text baseline was obtained:
the shipped binary answered 1/24, then 10/24, then 24/24 against its own first answer, and the candidate
reproduced the sequence exactly.

  python3 engine/tools/text_repeat_parity_v035.py --exe build-v035/hydragen_serve \
      --args "<engine start arguments, no --vision>" --gguf <native gguf> --work /tmp/text_parity \
      [--tokens 24] [--repeats 4] [--pad-tokens 704]
"""
from __future__ import annotations

import argparse
import shlex
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--exe', required=True, help='hydragen_serve to start')
    ap.add_argument('--args', required=True, help='its start arguments, verbatim (no --vision)')
    ap.add_argument('--gguf', required=True, help='native GGUF, for the tokenizer')
    ap.add_argument('--work', required=True, help='scratch directory for the engine log')
    ap.add_argument('--tokens', type=int, default=24, help='tokens to compare per request')
    ap.add_argument('--repeats', type=int, default=4, help='requests to send (the first is the baseline)')
    ap.add_argument('--pad-tokens', type=int, default=704,
                    help='filler tokens appended to the prompt; the cache adopts whole pages, so a '
                         'sub-page prompt never reports a reuse')
    args = ap.parse_args()

    from serve.server import StrataEngine
    from strata_tokenizer import Tokenizer

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    exe = Path(args.exe).resolve()

    tok = Tokenizer.from_gguf(args.gguf)
    unit = tok.encode('The quick brown fox jumps over the lazy dog. ', parse_special=False)
    if not unit:
        print('FAIL the tokenizer returned nothing for the filler sentence')
        return 1
    filler: list[int] = []
    while len(filler) < args.pad_tokens:
        filler += unit
    prompt = tok.encode('A plain sentence about the weather, no picture.', parse_special=True) + filler

    engine = StrataEngine(str(exe), shlex.split(args.args), cwd=str(REPO),
                          log=str(work / 'engine.log'), env=None)
    greedy = {'temperature': 0, 'seed': 7}
    first: list[int] | None = None
    print(f'exe={exe.name} prompt_tokens={len(prompt)} engine_info={engine.info}', flush=True)
    for i in range(args.repeats):
        got: list[int] = []
        engine.last_err = None
        for t in engine.generate(prompt, args.tokens, greedy, threading.Event(), None):
            if t is None:
                continue
            got.append(int(t))
            if len(got) >= args.tokens:
                break
        reused = int((engine.last or {}).get('reused', 0) or 0)
        if first is None:
            first = got
            print(f'req {i}: {len(got)} tokens reused={reused} (baseline)', flush=True)
        else:
            same = sum(1 for x, y in zip(first, got) if x == y)
            print(f'req {i}: {len(got)} tokens reused={reused} match_vs_first={same}/{args.tokens} '
                  f'err={engine.last_err!r}', flush=True)
    engine.unload()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
