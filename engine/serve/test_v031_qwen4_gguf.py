"""Unit tests for v0.3.1 direct 2-shard Qwen4-35B-A3B GGUF tokenizer & shard-1 resolution."""
from __future__ import annotations

import json
import pathlib
import re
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
import strata_tokenizer as ST  # noqa: E402


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_qwen4_split_gguf(shard1: pathlib.Path, shard2: pathlib.Path, *, chat_template: str) -> None:
    """Write a synthetic 2-shard Qwen4-35B-A3B GGUF pair where shard 1 holds qwen4 tokenizer metadata
    and shard 2 is a PLE/weight-only shard without tokenizer metadata."""
    # Vocab includes whole token "abc" (id 4) with no merge producing "abc", plus merge "a b" -> "ab" (id 3).
    tokens = ["<|endoftext|>", "a", "b", "ab", "abc", "c", "d"]
    merges = ["a b"]
    token_types = [3, 1, 1, 1, 1, 1, 1]

    kvs1: list[bytes] = [
        _gguf_str("general.architecture") + struct.pack("<I", 8) + _gguf_str("qwen4exp"),
        _gguf_str("split.no") + struct.pack("<II", 4, 0),
        _gguf_str("split.count") + struct.pack("<II", 4, 2),
        _gguf_str("split.tensors.count") + struct.pack("<II", 4, 0),
        _gguf_str("tokenizer.ggml.model") + struct.pack("<I", 8) + _gguf_str("gpt2"),
        _gguf_str("tokenizer.ggml.pre") + struct.pack("<I", 8) + _gguf_str("qwen4"),
        _gguf_str("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens)) + b"".join(_gguf_str(t) for t in tokens),
        _gguf_str("tokenizer.ggml.merges") + struct.pack("<IIQ", 9, 8, len(merges)) + b"".join(_gguf_str(m) for m in merges),
        _gguf_str("tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, len(token_types)) + b"".join(struct.pack("<i", tt) for tt in token_types),
        _gguf_str("tokenizer.chat_template") + struct.pack("<I", 8) + _gguf_str(chat_template),
    ]
    h1 = struct.pack("<IIQQ", 0x46554747, 3, 0, len(kvs1)) + b"".join(kvs1)
    h1 += b"\x00" * ((32 - (len(h1) % 32)) % 32)
    shard1.write_bytes(h1)

    kvs2: list[bytes] = [
        _gguf_str("split.no") + struct.pack("<II", 4, 1),
        _gguf_str("split.count") + struct.pack("<II", 4, 2),
        _gguf_str("split.tensors.count") + struct.pack("<II", 4, 0),
    ]
    h2 = struct.pack("<IIQQ", 0x46554747, 3, 0, len(kvs2)) + b"".join(kvs2)
    h2 += b"\x00" * ((32 - (len(h2) % 32)) % 32)
    shard2.write_bytes(h2)


class Qwen4DirectGgufTests(unittest.TestCase):
    def test_qwen4_2shard_via_shard1_and_shard2(self):
        tpl_src = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            s1 = root / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
            s2 = root / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
            _write_qwen4_split_gguf(s1, s2, chat_template=tpl_src)

            # 1) Passing shard 1 via --gguf
            tok1, _tcfg1, tpl1 = S.load_tokenizer_and_template(
                root / "no-pack", {"args": ["--gguf", str(s1)], "cwd": str(root)}, require_model_tokenizer=True
            )
            self.assertEqual(tok1.pre, "qwen4")
            self.assertTrue(tok1.ignore_merges)
            # ignore_merges=True hits whole token "abc" -> [4] instead of BPE ["ab", "c"] -> [3, 5]
            self.assertEqual(tok1.encode("abc"), [4])
            self.assertEqual(tok1.encode("abd"), [3, 6])
            self.assertIn("<|im_start|>user\nhi<|im_end|>", tpl1.render([{"role": "user", "content": "hi"}]))

            # 2) Passing shard 2 via --gguf auto-resolves shard 1 for tokenizer & chat template
            tok2, _tcfg2, tpl2 = S.load_tokenizer_and_template(
                root / "no-pack", {"args": ["--gguf", str(s2)], "cwd": str(root)}, require_model_tokenizer=True
            )
            self.assertEqual(tok2.pre, "qwen4")
            self.assertTrue(tok2.ignore_merges)
            self.assertEqual(tok2.encode("abc"), [4])
            self.assertEqual(tpl2.source, tpl_src)

            # 3) Direct Tokenizer.from_gguf(shard2) also auto-resolves shard 1
            tok_direct = ST.Tokenizer.from_gguf(s2)
            self.assertTrue(tok_direct.ignore_merges)
            self.assertEqual(tok_direct.encode("abc"), [4])

    def test_qwen4_extract_and_reload_pack_preserves_ignore_merges(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            s1 = root / "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
            s2 = root / "Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf"
            _write_qwen4_split_gguf(s1, s2, chat_template="TPL")

            pack_dir = root / "pack"
            cfg = ST.extract(s1, pack_dir)
            self.assertEqual(cfg["pre"], "qwen4")
            self.assertTrue(cfg["ignore_merges"])
            disk_cfg = json.loads((pack_dir / "tokenizer" / "tokenizer.json").read_text(encoding="utf-8"))
            self.assertTrue(disk_cfg["ignore_merges"])

            tok, tcfg, tpl = S.load_tokenizer_and_template(pack_dir / "tokenizer", None, require_model_tokenizer=True)
            self.assertEqual(tcfg["pre"], "qwen4")
            self.assertTrue(tok.ignore_merges)
            self.assertEqual(tok.encode("abc"), [4])
            self.assertEqual(tpl.source, "TPL")

    def test_v031_version_cut_and_strata_version_untouched(self):
        cm = (ENGINE_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
        m = re.search(r'set\(HYDRAGEN_VERSION "(0\.3\.\d+)"\)', cm)
        self.assertIsNotNone(m, "HYDRAGEN_VERSION 0.3.x missing from CMakeLists.txt")
        ver = m.group(1)
        self.assertIn("project(strata VERSION 0.1.60", cm)
        serve_cpp = (ENGINE_DIR / "src" / "hydragen" / "hydragen_serve.cpp").read_text(encoding="utf-8")
        self.assertIn(f'#define HYDRAGEN_VERSION "{ver}"', serve_cpp)
        core_test = (ENGINE_DIR / "src" / "hydragen" / "hydragen_v2_core_test.cpp").read_text(encoding="utf-8")
        self.assertIn(f'std::string(HYDRAGEN_VERSION) == "{ver}"', core_test)

    def test_qwen4_generation_jinja_tag(self):
        """v0.3.1 Catch #6: published Qwen4-35B-A3B chat_template uses {% generation %}...{% endgeneration %}."""
        tpl_src = (
            "{%- for m in messages -%}"
            "{%- if m.role == 'assistant' -%}"
            "{{- '<|im_start|>assistant\\n' -}}{%- generation -%}{{- m.content + '<|im_end|>\\n' -}}{%- endgeneration -%}"
            "{%- else -%}"
            "{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}"
            "{%- endif -%}"
            "{%- endfor -%}"
            "{%- if add_generation_prompt -%}"
            "{{- '<|im_start|>assistant\\n' -}}{%- if enable_thinking is defined and not enable_thinking -%}<think></think>{%- else -%}<think>{%- endif -%}"
            "{%- endif -%}"
        )
        tpl = S.ChatTemplate.from_source(tpl_src)
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
            {"role": "user", "content": "Next?"},
        ]
        out_off = tpl.render(msgs, add_generation_prompt=True, enable_thinking=False)
        self.assertIn("<|im_start|>assistant\nHi there<|im_end|>\n", out_off)
        self.assertTrue(out_off.endswith("<|im_start|>assistant\n<think></think>"))
        out_on = tpl.render(msgs, add_generation_prompt=True, enable_thinking=True)
        self.assertIn("<|im_start|>assistant\nHi there<|im_end|>\n", out_on)
        self.assertTrue(out_on.endswith("<|im_start|>assistant\n<think>"))


if __name__ == "__main__":
    unittest.main()
