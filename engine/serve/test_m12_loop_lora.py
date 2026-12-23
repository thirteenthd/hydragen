"""M12 (M12-A + M12-B) Python tests: --loop-schedule, --lora, --visit-lora CLI & boundary contracts."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

_SERVE_DIR = Path(__file__).resolve().parent
_ENGINE_DIR = _SERVE_DIR.parent
_HYDRAGEN_INC = _ENGINE_DIR / "include" / "hydragen"
_HYDRAGEN_SRC = _ENGINE_DIR / "src" / "hydragen"


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", text)


def _strip_cmake_comments(text: str) -> str:
    return re.sub(r"#[^\n]*", "", text)


class TestM12LoopLoraContracts(unittest.TestCase):
    def test_headers_are_cuda_free(self) -> None:
        for hdr in ("layer_schedule.hpp", "lora_adapter.hpp"):
            code = _strip_cpp_comments((_HYDRAGEN_INC / hdr).read_text(encoding="utf-8"))
            self.assertNotIn("cuda_runtime", code, f"{hdr} must remain CUDA-header-free")
            self.assertNotIn("<cuda.h>", code, f"{hdr} must remain CUDA-header-free")

    def test_serve_cli_flags_and_protocol_lora_key(self) -> None:
        serve_cpp = _strip_cpp_comments((_HYDRAGEN_SRC / "hydragen_serve.cpp").read_text(encoding="utf-8"))
        for flag in ("--loop-schedule", "--layer-schedule", "--lora", "--visit-lora"):
            self.assertIn(f'"{flag}"', serve_cpp, f"missing CLI flag {flag} in hydragen_serve.cpp")
        self.assertIn('eq == "lora"', serve_cpp, "missing per-request lora=<name> protocol parser")
        self.assertIn("HG_LOOP_SCHEDULE", serve_cpp, "missing HG_LOOP_SCHEDULE env fallback")
        self.assertIn("HG_LAYER_SCHEDULE", serve_cpp, "missing HG_LAYER_SCHEDULE env fallback")
        self.assertIn("HG_VISIT_LORA", serve_cpp, "missing HG_VISIT_LORA env fallback")
        self.assertIn("E.hook_b.set_lora_adapter", serve_cpp, "missing ping-pong hook_b LoRA attachment")

    def test_server_py_forwards_lora_key(self) -> None:
        import sys
        if str(_ENGINE_DIR) not in sys.path:
            sys.path.insert(0, str(_ENGINE_DIR))
        from serve.server import StrataEngine
        self.assertEqual(StrataEngine.sampling_keys({}), "")
        self.assertIn(" lora=lora1", StrataEngine.sampling_keys({"lora": "lora1"}))
        self.assertNotIn("lora=", StrataEngine.sampling_keys({"lora": "bad name"}))
        self.assertNotIn("lora=", StrataEngine.sampling_keys({"lora": ""}))

    def test_lora_kernels_have_zero_cublas_and_zero_sync(self) -> None:
        code = _strip_cpp_comments((_HYDRAGEN_SRC / "lora_kernels.cu").read_text(encoding="utf-8"))
        self.assertNotIn("cublas", code.lower(), "lora_kernels.cu must use pure CUDA kernels (zero cuBLAS)")
        self.assertNotIn("cudaDeviceSynchronize", code)
        self.assertNotIn("cudaStreamSynchronize", code)
        self.assertNotIn("doorbell", code.lower())

    def test_cmake_registers_lora_units_without_legacy_engine(self) -> None:
        code = _strip_cmake_comments((_ENGINE_DIR / "cmake" / "hydragen_v2.cmake").read_text(encoding="utf-8"))
        self.assertIn("lora_adapter.cpp", code)
        self.assertIn("lora_kernels.cu", code)
        self.assertIsNone(re.search(r"\bstrata_engine\b", code))


if __name__ == "__main__":
    unittest.main()
