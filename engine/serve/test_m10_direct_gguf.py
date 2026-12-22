"""Unit tests for v0.3.0 M10-A2 direct GGUF tokenizer & chat-template fallback in server.py."""
from __future__ import annotations

import json
import pathlib
import struct
import sys
import tempfile
import unittest

SERVE_DIR = pathlib.Path(__file__).resolve().parent
ENGINE_DIR = SERVE_DIR.parent
for p in (str(SERVE_DIR), str(ENGINE_DIR), str(ENGINE_DIR / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import server as S  # noqa: E402


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_minimal_tokenizer_gguf(path: pathlib.Path, *, chat_template: str | None = None) -> None:
    """Write a minimal GGUF v3 file carrying embedded tokenizer.ggml.* metadata (0 tensors)."""
    tokens = ["<|endoftext|>", "h", "e", "l", "o", "he", "ll", "llo", "hello"]
    merges = ["h e", "l l", "ll o", "he llo"]
    token_types = [3, 1, 1, 1, 1, 1, 1, 1, 1]

    kvs: list[bytes] = []
    # tokenizer.ggml.model = "gpt2" (type 8 = STRING)
    kvs.append(_gguf_str("tokenizer.ggml.model") + struct.pack("<I", 8) + _gguf_str("gpt2"))
    # tokenizer.ggml.pre = "qwen35"
    kvs.append(_gguf_str("tokenizer.ggml.pre") + struct.pack("<I", 8) + _gguf_str("qwen35"))
    # tokenizer.ggml.tokens = ARRAY(STRING)
    kvs.append(
        _gguf_str("tokenizer.ggml.tokens")
        + struct.pack("<IIQ", 9, 8, len(tokens))
        + b"".join(_gguf_str(t) for t in tokens)
    )
    # tokenizer.ggml.merges = ARRAY(STRING)
    kvs.append(
        _gguf_str("tokenizer.ggml.merges")
        + struct.pack("<IIQ", 9, 8, len(merges))
        + b"".join(_gguf_str(m) for m in merges)
    )
    # tokenizer.ggml.token_type = ARRAY(I32 = 5)
    kvs.append(
        _gguf_str("tokenizer.ggml.token_type")
        + struct.pack("<IIQ", 9, 5, len(token_types))
        + b"".join(struct.pack("<i", tt) for tt in token_types)
    )
    if chat_template is not None:
        kvs.append(_gguf_str("tokenizer.chat_template") + struct.pack("<I", 8) + _gguf_str(chat_template))

    header = struct.pack("<IIQQ", 0x46554747, 3, 0, len(kvs)) + b"".join(kvs)
    # Pad to 32-byte alignment
    pad = (32 - (len(header) % 32)) % 32
    path.write_bytes(header + b"\x00" * pad)


class DirectGgufTokenizerTests(unittest.TestCase):
    def test_fallback_from_cfg_gguf_flag(self):
        tpl_src = "{% for m in messages %}[{{ m.role }}]:{{ m.content }}\n{% endfor %}"
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            gguf = root / "model.gguf"
            _write_minimal_tokenizer_gguf(gguf, chat_template=tpl_src)
            missing_tok_dir = root / "no-pack-tokenizer"

            cfg = {"args": ["--gguf", str(gguf)], "cwd": str(root)}
            tok, _tcfg, tpl = S.load_tokenizer_and_template(
                missing_tok_dir, cfg, require_model_tokenizer=True
            )
            ids = tok.encode("hello")
            self.assertEqual(tok.decode(ids), "hello")
            rendered = tpl.render([{"role": "user", "content": "hi"}])
            self.assertIn("[user]:hi", rendered)

    def test_fallback_from_direct_gguf_tokenizer_arg(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            gguf = root / "direct.gguf"
            _write_minimal_tokenizer_gguf(gguf, chat_template=None)

            tok, _tcfg, tpl = S.load_tokenizer_and_template(
                gguf, None, require_model_tokenizer=True
            )
            self.assertEqual(tok.decode(tok.encode("hello")), "hello")
            self.assertTrue(len(tpl.source) > 0)

    def test_missing_both_pack_and_gguf_raises(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            with self.assertRaises(FileNotFoundError):
                S.load_tokenizer_and_template(
                    root / "missing-dir", {"args": ["--batch", "4"]}, require_model_tokenizer=True
                )

    def test_pack_vocab_takes_precedence_over_gguf(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            gguf = root / "model.gguf"
            _write_minimal_tokenizer_gguf(gguf, chat_template="GGUF_TPL")
            tok_dir = root / "tokenizer"
            tok_dir.mkdir()
            (tok_dir / "vocab.json").write_text(json.dumps({"a": 0, "b": 1, "ab": 2}), encoding="utf-8")
            (tok_dir / "merges.txt").write_text("a b", encoding="utf-8")
            (tok_dir / "token_type.json").write_text(json.dumps([1, 1, 1]), encoding="utf-8")
            (tok_dir / "chat_template.jinja").write_text("PACK_TPL", encoding="utf-8")

            tok, _tcfg, tpl = S.load_tokenizer_and_template(
                tok_dir, {"args": ["--gguf", str(gguf)]}, require_model_tokenizer=True
            )
            self.assertEqual(tok.decode(tok.encode("ab")), "ab")
            self.assertEqual(tpl.source, "PACK_TPL")


if __name__ == "__main__":
    unittest.main()
