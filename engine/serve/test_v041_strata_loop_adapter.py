#!/usr/bin/env python3
"""Offline contract tests for HydraGen v0.4.1 Stage M19-L (Strata dual-coda loop adapter).

Pure ASCII, unittest-only, zero GPU/build/network dependencies.
"""
from __future__ import annotations

import json
import os
import re
import struct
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
import server  # noqa: E402


def _write_synthetic_safetensors(
    path: Path,
    *,
    fmt: str = "strata_dual_coda_loop_v1",
    core_layers: str = "2..4",
    coda_layers: str = "5..7",
    r_lora: int = 8,
    r_mix: int = 4,
    bypass_effort_off: str = "true",
    include_tensors: bool = True,
) -> Path:
    """Write a tiny synthetic safetensors file matching strata_dual_coda_loop_v1."""
    header: dict[str, object] = {
        "__metadata__": {
            "format": fmt,
            "core_layers": core_layers,
            "coda_layers": coda_layers,
            "r_lora": str(r_lora),
            "r_mix": str(r_mix),
            "bypass_effort_off": bypass_effort_off,
        }
    }
    payload = bytearray()
    if include_tensors:
        raw = b"\x00\x3c" * 3  # 3 BF16 elements (6 bytes)
        header["meta.cd_omega"] = {
            "dtype": "BF16",
            "shape": [3],
            "data_offsets": [0, len(raw)],
        }
        payload.extend(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(payload))
    return path


class TestV041StrataLoopAdapter(unittest.TestCase):
    def test_resolve_request_loop_passes_matrix(self) -> None:
        fn = server.resolve_request_loop_passes

        # Active adapter (loaded_passes=2, direct_t1=True)
        self.assertIsNone(fn({}, loop_adapter=True, loaded_passes=2, loop_direct_t1=True))
        self.assertEqual(fn({"loop_passes": 1}, loop_adapter=True, loaded_passes=2, loop_direct_t1=True), 1)
        self.assertEqual(fn({"loop_passes": 2}, loop_adapter=True, loaded_passes=2, loop_direct_t1=True), 2)
        for bad in (3, 0, -1, True, False, "2", 2.0):
            with self.assertRaises(ValueError, msg=f"bad loop_passes={bad!r}"):
                fn({"loop_passes": bad}, loop_adapter=True, loaded_passes=2, loop_direct_t1=True)

        # effort=off auto-routing signals -> T=1
        effort_off_cases = [
            ({"enable_thinking": False}, None),
            ({"chat_template_kwargs": {"enable_thinking": False}}, None),
            ({"reasoning_effort": "none"}, None),
            ({"reasoning_effort": "off"}, None),
            ({"reasoning": {"effort": "none"}}, None),
            ({"thinking": {"type": "disabled"}}, None),
            ({}, False),
        ]
        for req, th_en in effort_off_cases:
            self.assertEqual(
                fn(req, loop_adapter=True, loaded_passes=2, loop_direct_t1=True, thinking_enabled=th_en),
                1,
                msg=f"expected T=1 for req={req!r}, thinking_enabled={th_en!r}",
            )

        # Explicit loop_passes=2 wins over enable_thinking=False
        self.assertEqual(
            fn(
                {"loop_passes": 2, "enable_thinking": False},
                loop_adapter=True,
                loaded_passes=2,
                loop_direct_t1=True,
            ),
            2,
        )

        # Active adapter (loaded_passes=3, direct_t1=False)
        self.assertEqual(fn({"loop_passes": 3}, loop_adapter=True, loaded_passes=3, loop_direct_t1=False), 3)
        with self.assertRaises(ValueError):
            fn({"loop_passes": 2}, loop_adapter=True, loaded_passes=3, loop_direct_t1=False)
        self.assertIsNone(
            fn({"enable_thinking": False}, loop_adapter=True, loaded_passes=3, loop_direct_t1=False)
        )

        # Inactive adapter (loop_adapter=False)
        self.assertEqual(fn({"loop_passes": 1}, loop_adapter=False, loaded_passes=1, loop_direct_t1=False), 1)
        with self.assertRaises(ValueError):
            fn({"loop_passes": 2}, loop_adapter=False, loaded_passes=1, loop_direct_t1=False)
        self.assertIsNone(fn({}, loop_adapter=False, loaded_passes=1, loop_direct_t1=False))

    def test_server_wire_protocol_and_endpoints_contract(self) -> None:
        self.assertEqual(server.StrataEngine.sampling_keys({"_resolved_loop_passes": 1}).strip(), "loop_passes=1")
        self.assertEqual(server.StrataEngine.sampling_keys({}), "")

        src = (SERVE_DIR / "server.py").read_text(encoding="utf-8")
        # All 3 endpoints invoke resolve_request_loop_passes
        self.assertGreaterEqual(src.count("resolve_request_loop_passes("), 3)
        for route in ('"/v1/chat/completions"', '"/v1/responses"', '"/v1/messages"'):
            self.assertIn(route, src)
        # BCO forwards loop_passes=
        self.assertIn("BCO {slot}{lkey}{pkey}", src)
        self.assertIn("loop_passes={loop_p}", src)
        # /health surfaces loop_* only when loop_adapter is active
        self.assertIn('if _eng_info.get("loop_adapter")', src)
        for key in ("loop_adapter", "loop_passes", "loop_coda", "loop_direct_t1"):
            self.assertIn(f'"{key}"', src)

    def test_configure_loop_adapter_inspect_and_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            valid = _write_synthetic_safetensors(root / "valid_loop.safetensors")
            bad_fmt = _write_synthetic_safetensors(root / "bad_fmt.safetensors", fmt="wrong_v1")
            trunc = root / "trunc.safetensors"
            trunc.write_bytes(b"\x10\x00\x00\x00")

            info = configure.inspect_loop_adapter_safetensors(valid)
            self.assertEqual(info["format"], "strata_dual_coda_loop_v1")
            self.assertEqual(info["r_lora"], 8)
            self.assertEqual(info["r_mix"], 4)
            self.assertTrue(info["bypass_effort_off"])
            self.assertGreaterEqual(info["tensor_count"], 1)

            for bad_path in (root / "missing.safetensors", bad_fmt, trunc):
                with self.assertRaises(ValueError, msg=f"expected ValueError for {bad_path}"):
                    configure.inspect_loop_adapter_safetensors(bad_path)

            cfg_path = root / "hydragen.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "host": "127.0.0.1",
                        "port": 18080,
                        "exe": "hydragen-serve",
                        "args": ["--model", "synthetic.gguf"],
                        "env": {},
                    }
                ),
                encoding="utf-8",
            )
            res1 = configure.update_config_file(
                cfg_path,
                ram_mib=65536,
                vram_mib=24576,
                platform_name="windows",
                loop_adapter=str(valid),
                loop_passes=2,
                loop_coda="compact",
            )
            cfg1 = json.loads(cfg_path.read_text(encoding="utf-8"))
            args1 = cfg1["args"]
            self.assertIn("--loop-adapter", args1)
            self.assertEqual(args1[args1.index("--loop-adapter") + 1], str(valid))
            self.assertEqual(args1[args1.index("--loop-passes") + 1], "2")
            self.assertEqual(args1[args1.index("--loop-coda") + 1], "compact")
            self.assertTrue(res1.get("changed", True))

            # Second identical call is idempotent
            res2 = configure.update_config_file(
                cfg_path,
                ram_mib=65536,
                vram_mib=24576,
                platform_name="windows",
                loop_adapter=str(valid),
                loop_passes=2,
                loop_coda="compact",
            )
            self.assertFalse(res2["changed"])

            # loop_adapter="none" removes --loop-adapter
            configure.update_config_file(
                cfg_path,
                ram_mib=65536,
                vram_mib=24576,
                platform_name="windows",
                loop_adapter="none",
            )
            cfg3 = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertNotIn("--loop-adapter", cfg3["args"])

            # verify_server rejects invalid --loop-adapter immediately
            bad_cfg_path = root / "bad_hydragen.json"
            bad_cfg_path.write_text(
                json.dumps(
                    {
                        "host": "127.0.0.1",
                        "port": 18080,
                        "args": ["--loop-adapter", str(bad_fmt)],
                    }
                ),
                encoding="utf-8",
            )
            ok, msg = configure.verify_server(bad_cfg_path, timeout_sec=1.0)
            self.assertFalse(ok)
            self.assertIn("invalid --loop-adapter", msg)

    def test_cpp_cuda_header_and_scratch_contracts(self) -> None:
        hpp = (REPO_ROOT / "engine/include/hydragen/strata_loop_adapter.hpp").read_text(encoding="utf-8")
        cu = (REPO_ROOT / "engine/src/hydragen/strata_loop_adapter.cu").read_text(encoding="utf-8")
        cmake = (REPO_ROOT / "engine/cmake/hydragen_v2.cmake").read_text(encoding="utf-8")
        comp_hpp = (REPO_ROOT / "engine/include/hydragen/composition.hpp").read_text(encoding="utf-8")
        comp_cpp = (REPO_ROOT / "engine/src/hydragen/composition.cpp").read_text(encoding="utf-8")
        bulk_cpp = (REPO_ROOT / "engine/src/hydragen/bulk_prefill.cpp").read_text(encoding="utf-8")
        serve_cpp = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")

        # Pure CUDA-header-free public header
        self.assertIsNone(re.search(r"#\s*include\s*[<\"](cuda|cublas)", hpp))
        self.assertIn("kLoraScale = 0.25f", hpp)

        # No global mutable __device__ buffers or static device pointers in .cu
        self.assertNotIn("__device__ float*", cu)
        self.assertNotIn("__device__ uint16_t*", cu)
        self.assertIsNone(re.search(r"static\s+(?:float|uint16_t|void)\s*\*", cu))
        self.assertIn("v = 1.0f + v;", cu)
        self.assertIn("if (v < 0.0f) v = 0.0f;", cu)
        self.assertIn("if (v > 1.0f) v = 1.0f;", cu)
        self.assertIn("strata_loop_adapter.cu", cmake)

        # Per-hook loop scratch and Pf planning inside pf_plan_buffers
        self.assertIn("float* loop_dn_ = nullptr;", comp_hpp)
        self.assertIn("set_loop_adapter", comp_cpp)
        self.assertIn("pf_plan_buffers", comp_hpp)
        self.assertIn("kPfPersist", bulk_cpp)
        self.assertIn("kPfQsa", bulk_cpp)
        self.assertIn("loop_dn", bulk_cpp)

        # Serve-side isolation and INFO tail
        self.assertIn("slot_prefix_seed", serve_cpp)
        self.assertIn("loop_adapter_on", serve_cpp)
        self.assertIn("E.hook_b.set_loop_adapter", serve_cpp)
        self.assertIn("loop_adapter=1 loop_passes=", serve_cpp)

    def test_v041_m19l_repo_hygiene_and_version_pin(self) -> None:
        cmake_top = (REPO_ROOT / "engine/CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn('set(HYDRAGEN_VERSION "0.4.3")', cmake_top)

        fence_files = [
            "engine/include/hydragen/strata_loop_adapter.hpp",
            "engine/src/hydragen/strata_loop_adapter.cu",
            "engine/cmake/hydragen_v2.cmake",
            "engine/include/hydragen/composition.hpp",
            "engine/src/hydragen/composition.cpp",
            "engine/src/hydragen/bulk_prefill.cpp",
            "engine/src/hydragen/hydragen_serve.cpp",
            "engine/serve/server.py",
            "engine/tools/configure.py",
            "engine/src/hydragen/hydragen_v2_core_test.cpp",
            "engine/serve/test_v041_strata_loop_adapter.py",
            "docs/reports/report-v041-strata-loop-adapter.md",
        ]
        new_files = {
            "engine/include/hydragen/strata_loop_adapter.hpp",
            "engine/src/hydragen/strata_loop_adapter.cu",
            "engine/serve/test_v041_strata_loop_adapter.py",
            "docs/reports/report-v041-strata-loop-adapter.md",
        }
        forbidden_tokens = [
            "model" + "server01",
            "baz" + "zite",
            "chung." + "lan",
            "Qwen" + "3.6",
        ]
        cjk_re = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
        for rel in fence_files:
            fpath = REPO_ROOT / rel
            self.assertTrue(fpath.is_file(), f"missing fence file: {rel}")
            if rel in new_files:
                raw = fpath.read_bytes()
                non_ascii = [b for b in raw if b >= 0x80]
                self.assertEqual(len(non_ascii), 0, f"non-ASCII byte in new file {rel}")
                text = raw.decode("utf-8", errors="ignore")
                self.assertIsNone(cjk_re.search(text), f"CJK character in {rel}")
                for tok in forbidden_tokens:
                    self.assertNotIn(tok, text, f"forbidden token {tok!r} in {rel}")
            else:
                diff_raw = subprocess.check_output(
                    ["git", "diff", "-U0", "b79533ac", "--", rel],
                    cwd=str(REPO_ROOT),
                )
                added_lines = [
                    ln[1:]
                    for ln in diff_raw.splitlines()
                    if ln.startswith(b"+") and not ln.startswith(b"+++")
                ]
                for ln in added_lines:
                    non_ascii = [b for b in ln if b >= 0x80]
                    self.assertEqual(len(non_ascii), 0, f"non-ASCII byte in added line of {rel}")
                    txt = ln.decode("utf-8", errors="ignore")
                    self.assertIsNone(cjk_re.search(txt), f"CJK character in added line of {rel}")
                    for tok in forbidden_tokens:
                        self.assertNotIn(tok, txt, f"forbidden token {tok!r} in added line of {rel}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
