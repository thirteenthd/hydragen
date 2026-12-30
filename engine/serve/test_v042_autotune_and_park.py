#!/usr/bin/env python3
"""Offline contract tests for HydraGen v0.4.2 Stage M19-H (autotune and park scan).

Pure ASCII, unittest-only, zero GPU/build/network dependencies.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVE_DIR = Path(__file__).resolve().parent
TOOLS_DIR = REPO_ROOT / "engine" / "tools"
for _p in (str(SERVE_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import configure  # noqa: E402

EXPECTED_M19H_FILES = {
    "engine/include/hydragen/drafter_adapter.hpp",
    "engine/include/hydragen/hg_env.hpp",
    "engine/src/hydragen/composition.cpp",
    "engine/src/hydragen/drafter_adapter.cpp",
    "engine/src/hydragen/hydragen_serve.cpp",
    "engine/src/hydragen/hydragen_v2_core_test.cpp",
    "engine/src/hydragen/mtp_adapter.cpp",
    "engine/src/hydragen/state_io_service.cpp",
    "engine/tools/configure.py",
    "engine/serve/test_v042_autotune_and_park.py",
    "docs/reports/report-v042-autotune-and-park.md",
}


class TestV042AutotuneAndPark(unittest.TestCase):
    def test_configure_utf8_bom_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "hydragen.json"
            payload = {
                "host": "127.0.0.1",
                "port": 18080,
                "exe": "hydragen-serve",
                "args": ["--model", "synthetic.gguf"],
                "env": {},
            }
            bom_bytes = json.dumps(payload, indent=2).encode("utf-8-sig")
            self.assertTrue(bom_bytes.startswith(b"\xef\xbb\xbf"))
            cfg_path.write_bytes(bom_bytes)

            proc = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "configure.py"), "--check-env", "--config", str(cfg_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            combined = (proc.stdout or "") + (proc.stderr or "")
            self.assertNotIn("JSONDecodeError", combined)
            self.assertNotIn("config unreadable", combined)

            configure.update_config_file(
                cfg_path,
                ram_mib=65536,
                vram_mib=24576,
                platform_name="windows",
            )
            raw = cfg_path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), "updated config must be BOM-free UTF-8")
            parsed = json.loads(raw.decode("utf-8"))
            self.assertIsInstance(parsed, dict)
            self.assertIn("args", parsed)

    def test_pool_cpp_untouched_and_fence(self) -> None:
        ref_check = subprocess.run(
            ["git", "rev-parse", "--verify", "ecf649ec^{commit}"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if ref_check.returncode != 0:
            self.skipTest("baseline ref ecf649ec unavailable")

        pool_diff = subprocess.run(
            ["git", "diff", "--name-only", "ecf649ec", "--", "engine/src/kernels/cpu/pool.cpp"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(pool_diff.stdout.strip(), "", "pool.cpp must remain untouched vs ecf649ec")

        branch_proc = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        branch = branch_proc.stdout.strip()
        if "m19h" in branch.lower():
            diff_proc = subprocess.run(
                ["git", "diff", "--name-only", "ecf649ec"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            changed = {ln.strip() for ln in diff_proc.stdout.splitlines() if ln.strip()}
            untracked = subprocess.run(
                ["git", "ls-files", "--others", "--exclude-standard"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            for ln in untracked.stdout.splitlines():
                if ln.strip():
                    changed.add(ln.strip())
            if changed:
                self.assertTrue(
                    changed.issubset(EXPECTED_M19H_FILES),
                    f"unexpected files outside M19-H fence: {sorted(changed - EXPECTED_M19H_FILES)}",
                )

    def test_public_headers_cuda_free(self) -> None:
        for rel in (
            "engine/include/hydragen/hg_env.hpp",
            "engine/include/hydragen/drafter_adapter.hpp",
        ):
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIsNone(
                re.search(r"#\s*include\s*<cuda", src),
                f"{rel} must not include CUDA headers",
            )

    def test_serve_invariants_and_symbols(self) -> None:
        serve_src = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        cmake_src = (REPO_ROOT / "engine/CMakeLists.txt").read_text(encoding="utf-8")

        self.assertEqual(serve_src.count("serve_ensure_vram_headroom(E, "), 7)
        self.assertEqual(serve_src.count("HG_DECODE_STREAM_PRIO"), 0)

        m_cmake = re.search(r'set\(HYDRAGEN_VERSION\s+"([^"]+)"\)', cmake_src)
        m_serve = re.search(r'#define\s+HYDRAGEN_VERSION\s+"([^"]+)"', serve_src)
        self.assertIsNotNone(m_cmake, "HYDRAGEN_VERSION missing in engine/CMakeLists.txt")
        self.assertIsNotNone(m_serve, "HYDRAGEN_VERSION fallback missing in hydragen_serve.cpp")
        self.assertEqual(m_serve.group(1), m_cmake.group(1))

        for sym in (
            "v2_resolve_serve_auto_prefix_tokens",
            "scheduler_cum_conf",
            "note_solo_context_pos",
            "set_solo_miss_rate",
            "update_decode_hit_ewma",
        ):
            self.assertIn(sym, serve_src, f"missing expected symbol {sym} in hydragen_serve.cpp")

    def test_state_io_metadata_scan_and_hygiene(self) -> None:
        io_src = (REPO_ROOT / "engine/src/hydragen/state_io_service.cpp").read_text(encoding="utf-8")
        self.assertIn("bool parse_park_page_filename(", io_src)

        pages_start = io_src.index("const fs::path pages_root =")
        ckpt_start = io_src.index("const fs::path ckpt_root =")
        sweep_start = io_src.index("for (const auto& p : sweep_tmp)")
        pages_loop = io_src[pages_start:ckpt_start]
        ckpt_loop = io_src[ckpt_start:sweep_start]

        self.assertEqual(pages_loop.count("fopen("), 0, "pages_root loop must do zero fopen calls")
        self.assertIn("PageFileHdr ph{};", ckpt_loop)
        self.assertIn("uniq_pages.front()", ckpt_loop)
        self.assertEqual(ckpt_loop.count("PageFileHdr ph{};"), 1)

        cjk_re = re.compile(r"[\u3000-\u9fff\uf900-\ufaff]")
        banned_tokens = (
            "Qwen" + "3.6",
            "HG_DECODE_" + "STREAM_PRIO",
        )
        for rel in (
            "engine/serve/test_v042_autotune_and_park.py",
            "docs/reports/report-v042-autotune-and-park.md",
        ):
            path = REPO_ROOT / rel
            self.assertTrue(path.is_file(), f"missing {rel}")
            raw = path.read_bytes()
            non_ascii = [b for b in raw if b >= 0x80]
            self.assertEqual(len(non_ascii), 0, f"{rel} contains {len(non_ascii)} non-ASCII bytes")
            text = raw.decode("ascii")
            self.assertIsNone(cjk_re.search(text), f"{rel} contains CJK characters")
            if rel.endswith(".md"):
                for tok in banned_tokens:
                    self.assertNotIn(tok, text, f"{rel} contains banned token {tok}")


if __name__ == "__main__":
    unittest.main()
