"""v0.3.0 RC contract tests: M11-C HybridDrafterAdapter, --drafter auto, Adaptive BasinKV, and v0.3.0 version cut."""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

_SERVE_DIR = Path(__file__).resolve().parent
_ENGINE_DIR = _SERVE_DIR.parent
_HYDRAGEN_INC = _ENGINE_DIR / "include" / "hydragen"
_HYDRAGEN_SRC = _ENGINE_DIR / "src" / "hydragen"

if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", text)


def _strip_cmake_comments(text: str) -> str:
    return re.sub(r"#[^\n]*", "", text)


class TestV030HybridReleaseContracts(unittest.TestCase):
    def test_hybrid_header_is_cuda_free(self) -> None:
        code = _strip_cpp_comments((_HYDRAGEN_INC / "hybrid_drafter_adapter.hpp").read_text(encoding="utf-8"))
        self.assertNotIn("cuda_runtime", code)
        self.assertNotIn("<cuda.h>", code)

    def test_cmake_registers_hybrid_without_legacy_engine(self) -> None:
        code = _strip_cmake_comments((_ENGINE_DIR / "cmake" / "hydragen_v2.cmake").read_text(encoding="utf-8"))
        self.assertIn("hybrid_drafter_adapter.cpp", code)
        self.assertIsNone(re.search(r"\bstrata_engine\b", code))

    def test_v030_version_cut_and_strata_version_untouched(self) -> None:
        cm = (_ENGINE_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
        m = re.search(r'set\(HYDRAGEN_VERSION "(0\.3\.\d+)"\)', cm)
        self.assertIsNotNone(m, "HYDRAGEN_VERSION 0.3.x missing from CMakeLists.txt")
        ver = m.group(1)
        self.assertIn("project(strata VERSION 0.1.60", cm)
        serve_cpp = (_HYDRAGEN_SRC / "hydragen_serve.cpp").read_text(encoding="utf-8")
        self.assertIn(f'#define HYDRAGEN_VERSION "{ver}"', serve_cpp)
        core_test = (_HYDRAGEN_SRC / "hydragen_v2_core_test.cpp").read_text(encoding="utf-8")
        self.assertIn(f'std::string(HYDRAGEN_VERSION) == "{ver}"', core_test)

    def test_drafting_py_recognizes_hybrid_and_auto(self) -> None:
        from unittest import mock
        from strata_control import drafting
        with mock.patch.object(drafting, "engine_form", return_value=drafting.FORM_HYDRAGEN):
            for mode in ("hybrid", "ngram", "dflash2", "auto"):
                cfg = {"args": ["--drafter", mode, "--spec", "6"], "drafting": mode}
                dec = drafting.apply(cfg, engine=Path("hydragen_serve"))
                self.assertEqual(dec.drafter, mode, f"expected drafter={mode} for --drafter {mode}")
        # engine_info() parses hybrid & auto cleanly
        self.assertEqual(drafting.engine_info(["--drafter", "hybrid", "--spec", "6"])["drafting"], "hybrid")
        self.assertEqual(drafting.engine_info(["--drafter", "auto", "--spec", "6"])["drafting"], "auto")

    def test_server_py_formats_hybrid_draft_mode(self) -> None:
        server_py = (_SERVE_DIR / "server.py").read_text(encoding="utf-8")
        self.assertIn('Drafting: Hybrid', server_py)

    def test_serve_cpp_has_auto_drafter_and_adaptive_basinkv(self) -> None:
        code = _strip_cpp_comments((_HYDRAGEN_SRC / "hydragen_serve.cpp").read_text(encoding="utf-8"))
        self.assertIn('draft_req == "auto"', code)
        self.assertIn("allow_neural_fallback", code)
        self.assertIn("resolve_basinkv_thresholds", code)
        self.assertIn("hybrid_ngram_rounds", code)
        self.assertIn("hybrid_neural_rounds", code)


if __name__ == "__main__":
    unittest.main()
