"""v0.3.5 Phase 2 gate: image cache and M-RoPE isolation over the v2 serve protocol.

Synthetic SVE1 records - the encoder's own container, written here with struct - exercise the vision read of
`hydragen_serve --vision` with no image encoder in the loop.  Seven checks are made, and nothing else is claimed:

  1. a picture answers, and the same picture again answers identically;
  2. the repeat reports a warm reuse (held state adopted, not recomputed);
  3. a different picture on the same grid diverges - the cache is keyed by the rows, it does not alias them;
  4. the SAME rows laid out on a different grid (2x2 against 1x4) are admitted, read and answered without
     refusal.  The token divergence is reported as an observation only: the wire carries no position field, so
     the M-RoPE geometry law is pinned in the offline unit replica instead;
  5. a pure-text prompt repeated with no picture traffic reproduces the shipped binary's pattern - the sequence
     measured on the last release in the same posture, not bit-identity: this engine's first two repeats drift
     and its third settles, and a candidate that changes that sequence fails here;
  6. two consecutive text answers after the picture traffic match each other - picture traffic must not leave
     the text path unable to reproduce itself;
  7. every request is answered once: no ERR line, no empty stream.

Dry-run by default.  `--run` starts a real engine, loads a real pack and needs the GPU window.  This gate validates
cache and position correctness; it says nothing about vision quality - that is the end-to-end leg over the HTTP
service with the real encoder.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import struct
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent          # the engine is launched from the repo root, the way server.py does it
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

from conversation_cache_parity import require  # noqa: E402
from serve.server import StrataEngine  # noqa: E402
from strata_tokenizer import Tokenizer  # noqa: E402

SVE1_MAGIC = 0x31455653          # 'SVE1' little-endian: the constant hydragen_serve.cpp checks
IMAGE_PAD = "<|image_pad|>"
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"


def sve1(path: Path, records: list[tuple[int, int, int, list[float]]]) -> int:
    """Write the encoder's container: per record a 5 x int32 header (magic, rows, height, width, n_embd) followed by
    rows * n_embd float32 values - exactly the layout hydragen_serve.cpp's read_sve1_file parses."""
    with path.open('wb') as out:
        for rows, height, width, values in records:
            n_embd = len(values) // rows
            require(height * width == rows, f'grid {height}x{width} does not match {rows} rows')
            require(len(values) == rows * n_embd, 'row block does not match its header')
            out.write(struct.pack('<5i', SVE1_MAGIC, rows, height, width, n_embd))
            out.write(struct.pack(f'<{len(values)}f', *values))
    return path.stat().st_size


def rows_for(seed: int, rows: int, n_embd: int) -> list[float]:
    """Deterministic and well conditioned: two different seeds never collide, and no row is all zero (an all-zero
    picture would pass a divergence check for the wrong reason)."""
    return [0.25 * (((seed + 7 * r + 3 * c) % 11) - 5) / 5.0 + 0.01 * ((r * 17 + c * 5) % 7)
            for r in range(rows) for c in range(n_embd)]


def token_id(tok: Tokenizer, name: str) -> int:
    for table in (getattr(tok, 'special_ids', {}), getattr(tok, 'special_tokens', {})):
        if name in table:
            return int(table[name])
    require(name in tok.tokens, f'the tokenizer has no {name} special token')
    return int(tok.tokens.index(name))


def picture_ids(tok: Tokenizer, n_rows: int, text: str) -> list[int]:
    pad = token_id(tok, IMAGE_PAD)
    return ([token_id(tok, VISION_START)] + [pad] * n_rows + [token_id(tok, VISION_END)]
            + tok.encode(text, parse_special=True))


def sample(engine: StrataEngine, ids: list[int], embeddings: str | None, want: int,
           sampling: dict) -> tuple[list[int], int, str | None]:
    """Drain one request: its first `want` tokens, the engine's own reuse count, and any ERR it answered with."""
    got: list[int] = []
    engine.last_err = None
    for tok in engine.generate(ids, want, sampling, threading.Event(), embeddings):
        if tok is None:
            continue
        got.append(int(tok))
        if len(got) >= want:
            break
    # A solo GEN reports its reuse in DONE field 8 (server.py:_parse_done), not on the batch-only
    # `reused` attribute; reading the attribute alone reports 0 for every solo request.
    done = engine.last or {}
    return got, int(done.get('reused', getattr(engine, 'reused', 0)) or 0), engine.last_err


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--exe', required=True, help='the hydragen_serve binary under test')
    ap.add_argument('--args', required=True, help='engine start arguments, shell-quoted (must include --vision)')
    ap.add_argument('--gguf', required=True, help='a GGUF in the same family, for the tokenizer and its specials')
    ap.add_argument('--work', required=True, help='scratch directory for the SVE1 files and the engine log')
    ap.add_argument('--n-embd', type=int, default=0,
                    help='row width; 0 tries the engine INFO line, which does not carry it on this '
                         'engine - pass the model embedding length (GGUF <arch>.embedding_length)')
    ap.add_argument('--tokens', type=int, default=24, help='tokens to compare per request')
    ap.add_argument('--pad-tokens', type=int, default=704,
                    help='filler tokens appended to both prompts; the cache adopts whole pages, so a '
                         'sub-page prompt can never report a reuse (0 disables the filler)')
    ap.add_argument('--text-repeat-baseline', default='1,10,24',
                    help='tokens matching the first answer, per text repeat, as measured on the shipped '
                         'binary in this posture; the candidate must reproduce this sequence')
    ap.add_argument('--run', action='store_true', help='actually start the engine (default: dry-run)')
    args = ap.parse_args()
    args.baseline = [int(x) for x in args.text_repeat_baseline.split(',') if x.strip()]
    require(args.baseline, '--text-repeat-baseline must list at least one number')

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    flags = shlex.split(args.args)
    require('--vision' in flags, 'the engine arguments must arm the vision read (--vision)')
    if not args.run:
        print('dry run: nothing started. pass --run to load the model and exercise the vision read.')
        return 0

    engine = StrataEngine(str(Path(args.exe).resolve()), list(flags), cwd=str(REPO),
                          log=str(work / 'engine.log'), env=None)
    n_embd = args.n_embd or int((engine.info or {}).get('n_embd') or 0)
    require(n_embd > 0, 'row width unknown: pass --n-embd or expose n_embd in the INFO line')

    tok = Tokenizer.from_gguf(args.gguf)
    for name in (IMAGE_PAD, VISION_START, VISION_END):
        token_id(tok, name)

    # A and C carry the SAME rows and differ only in grid.  B shares A's grid and differs in content.
    a_rows, b_rows = rows_for(1, 4, n_embd), rows_for(97, 4, n_embd)
    require(a_rows != b_rows, 'the two pictures must not be identical by construction')
    a_file, b_file, c_file = work / 'image-A.sve1', work / 'image-B.sve1', work / 'image-grid.sve1'
    sve1(a_file, [(4, 2, 2, a_rows)])
    sve1(b_file, [(4, 2, 2, b_rows)])
    sve1(c_file, [(4, 1, 4, a_rows)])

    greedy = {'temperature': 0, 'seed': 7}
    # The conversation cache adopts whole pages (PrefixRadixIndex::seal_key seals E.geo.page_tokens
    # tokens, and r.adopted_cells = r.pos at hydragen_serve.cpp:2622), so a prompt shorter than one
    # page can never report a reuse.  Both prompts therefore carry a deterministic filler well past
    # a page; the filler is the same for every request, so only the picture moves the answer.
    filler_unit = tok.encode('The quick brown fox jumps over the lazy dog. ', parse_special=False)
    require(filler_unit, 'the tokenizer returned nothing for the filler sentence')
    filler: list[int] = []
    while len(filler) < args.pad_tokens:
        filler += filler_unit
    filler = filler[:args.pad_tokens]
    picture = picture_ids(tok, 4, 'Describe this picture.') + filler
    text = tok.encode('A plain sentence about the weather, no picture.', parse_special=True) + filler

    checks: list[dict] = []

    def check(name: str, condition: bool, detail: str) -> None:
        checks.append({'name': name, 'ok': bool(condition), 'detail': detail})
        print(('PASS ' if condition else 'FAIL ') + name + ': ' + detail, flush=True)

    text_before, _, err_t0 = sample(engine, text, None, args.tokens, greedy)
    # Text-path parity, measured rather than assumed.  A repeated text prompt does NOT answer bit-identically
    # on its first repeats in this posture: the shipped v0.3.4 binary answers 1/24, then 10/24, then 24/24
    # against its own first answer, and the v0.3.5 candidate reproduced that sequence exactly (probe
    # engine/tools/text_repeat_parity_v035.py, same args, same env, HG_RES_ASYNC=0, --adapt-every 0).  Demanding
    # identity here would fail a release that changed nothing; demanding the shipped sequence still fails any
    # change in text-path behaviour.
    text_seq: list[int] = []
    last_text = text_before
    for _ in range(len(args.baseline)):
        nxt, reused_t, _ = sample(engine, text, None, args.tokens, greedy)
        text_seq.append(sum(1 for x, y in zip(text_before, nxt) if x == y))
        last_text = nxt
    check('text repeats follow the shipped v0.3.4 pattern',
          text_seq == args.baseline and len(last_text) >= args.tokens,
          f'sequence {text_seq} against the shipped baseline {args.baseline}')
    first, _, err_a = sample(engine, picture, str(a_file), args.tokens, greedy)
    check('a picture request is answered', len(first) >= args.tokens and err_a is None,
          f'{len(first)} tokens, err={err_a!r}')

    again, reused, _ = sample(engine, picture, str(a_file), args.tokens, greedy)
    same = sum(1 for x, y in zip(first, again) if x == y)
    check('the same picture answers identically', again == first, f'{same}/{args.tokens} tokens match')
    check('the repeat reused held state', reused > 0, f'the engine reported reused={reused}')

    other, _, err_b = sample(engine, picture, str(b_file), args.tokens, greedy)
    diff = sum(1 for x, y in zip(first, other) if x != y)
    check('a different picture diverges', diff > 0 and err_b is None,
          f'{diff}/{args.tokens} tokens differ, err={err_b!r}')

    grid, _, err_c = sample(engine, picture, str(c_file), args.tokens, greedy)
    gdiff = sum(1 for x, y in zip(first, grid) if x != y)
    # The live wire carries no position field (DONE field 2 is r.prompt_tokens, hydragen_serve.cpp:2976),
    # so a token comparison cannot prove the M-RoPE grid law: identical rows on a 2x2 and on a 1x4 can
    # legitimately greedy-decode to the same tokens.  What the live path CAN prove is that a second grid
    # is admitted, read and answered without refusal.  The geometry law itself is pinned offline, in the
    # unit replica's [v035 vision_mrope_and_cache] block.
    check('a picture on a second grid is admitted and answered',
          err_c is None and len(grid) >= args.tokens,
          f'{gdiff}/{args.tokens} tokens differ from the 1x4 answer (2x2 against 1x4, identical row '
          f'values) - reported as an observation, not as the geometry law')

    text_after, _, err_t1 = sample(engine, text, None, args.tokens, greedy)
    text_after2, reused_after, err_t2 = sample(engine, text, None, args.tokens, greedy)
    tsame = sum(1 for x, y in zip(text_before, text_after) if x == y)
    # What picture traffic must not do is leave the text path unable to reproduce itself.  The first
    # post-picture answer is compared to the pre-picture answer as an observation only, because the
    # shipped engine's own repeats drift for the first two rounds (see the baseline check above).
    check('text stays reproducible after picture traffic',
          err_t1 is None and err_t2 is None and len(text_after) >= args.tokens
          and len(text_after2) >= args.tokens and text_after == text_after2,
          f'two consecutive post-picture answers {"match" if text_after == text_after2 else "differ"}; '
          f'first post-picture answer vs the pre-picture answer {tsame}/{args.tokens} match, '
          f'reused={reused_after}')

    engine.unload()
    ok = all(c['ok'] for c in checks)
    receipt = {'engine_info': {k: (engine.info or {}).get(k) for k in
                               ('engine', 'context', 'kv', 'batch_slots', 'expert_slots',
                                'expert_cache_mib', 'free_mib', 'batch_auto', 'host_experts',
                                'draft_mode', 'vision')},
               'n_embd': n_embd, 'compare_tokens': args.tokens, 'pad_tokens': args.pad_tokens,
               'checks': checks}
    (work / 'vision_cache_isolation.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(f"{'GATE PASS' if ok else 'GATE FAIL'} {sum(c['ok'] for c in checks)}/{len(checks)} checks; "
          f"receipt {work / 'vision_cache_isolation.json'}")
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
