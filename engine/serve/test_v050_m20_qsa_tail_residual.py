"""Offline contract tests for HydraGen v0.5.0 Stage 1 (M20) QSA pruned-tail value moment residual.

Pure ASCII, unittest-only, zero GPU/build/network dependencies.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
BASE_COMMIT = "9215cb40dfde986d4bd706800af25d3b030a6610"


def _read(rel_path: str) -> str:
    return (REPO_ROOT / rel_path).read_text(encoding="utf-8")


def _read_bytes(rel_path: str) -> bytes:
    return (REPO_ROOT / rel_path).read_bytes()


class TestV050M20QsaTailResidual(unittest.TestCase):
    def test_01_hg_env_contract(self) -> None:
        src = _read("engine/include/hydragen/hg_env.hpp")
        self.assertIn("hg_qsa_tail_residual_on()", src)
        self.assertIn("hg_qsa_tail_beta()", src)
        self.assertIn('"HG_QSA_TAIL_RESIDUAL"', src)
        self.assertIn('"HG_QSA_TAIL_BETA"', src)
        self.assertNotIn("cuda_runtime", src)
        self.assertNotIn("cuda_fp16", src)

    def test_02_qsa_decode_attn_header_contract(self) -> None:
        src = _read("engine/include/strata/kernels/qsa_decode_attn.hpp")
        self.assertIn("struct alignas(16) QsaHeadMoment", src)
        self.assertIn("static_assert(sizeof(QsaHeadMoment) == 528", src)
        self.assertIn("tail_vram_moments", src)
        self.assertIn("tail_basin_moments", src)
        self.assertIn("tail_slot_tab", src)
        self.assertIn("tail_beta", src)
        self.assertIn("qsa_compute_page_moment(", src)
        self.assertIn("qsa_compute_page_moment_cpu(", src)
        self.assertNotIn("cuda_runtime", src)
        self.assertNotIn("cuda_fp16", src)

    def test_03_qsa_decode_attn_cuda_contract(self) -> None:
        src = _read("engine/src/kernels/cuda/qsa_decode_attn.cu")
        self.assertIn("qsa_compute_page_moment_kernel", src)
        self.assertIn("attn_merge_tail_kernel", src)
        self.assertIn("tail_residual_active", src)
        self.assertIn("width >= n_kv", src)

    def test_04_paged_kv_basin_kv_state_io_contract(self) -> None:
        pkv_h = _read("engine/include/hydragen/paged_kv.hpp")
        pkv_c = _read("engine/src/hydragen/paged_kv.cpp")
        bkv_h = _read("engine/include/hydragen/basin_kv.hpp")
        bkv_c = _read("engine/src/hydragen/basin_kv.cpp")
        sio_c = _read("engine/src/hydragen/state_io_service.cpp")

        self.assertNotIn("cuda_runtime", pkv_h)
        self.assertNotIn("cuda_fp16", pkv_h)
        self.assertNotIn("cuda_runtime", bkv_h)
        self.assertNotIn("cuda_fp16", bkv_h)

        self.assertIn("kCompK = 0, kCompV, kCompKS, kCompVS, kCompIdx, kCompCount", pkv_h)

        for sym in (
            "enable_moments",
            "moments_base",
            "moment_addr",
            "compute_page_moment",
            "moments_chunks_held",
        ):
            self.assertIn(sym, pkv_h)
            self.assertIn(sym, pkv_c)

        for sym in (
            "enable_moments",
            "moments_base",
            "moment_addr",
            "moments_chunks_held",
        ):
            self.assertIn(sym, bkv_h)
            self.assertIn(sym, bkv_c)

        # Ensure restore_pages recomputes moments without modifying on-disk format.
        m = re.search(r"bool StateIOService::restore_pages\b.*?\n\}", sio_c, re.DOTALL)
        self.assertIsNotNone(m, "restore_pages definition not found")
        body = m.group(0)
        self.assertIn("kv.compute_page_moment(", body)

        diff = subprocess.check_output(
            ["git", "diff", BASE_COMMIT, "--", "engine/src/hydragen/state_io_service.cpp"],
            cwd=REPO_ROOT,
            text=True,
        )
        added = [ln[1:] for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
        joined_added = "\n".join(added)
        self.assertNotIn("geo_hash", joined_added)
        self.assertNotIn("packed_bytes", joined_added)

    def test_05_composition_contract(self) -> None:
        comp_h = _read("engine/include/hydragen/composition.hpp")
        comp_c = _read("engine/src/hydragen/composition.cpp")

        self.assertIn("qsa_tail_residual", comp_h)
        self.assertIn("qsa_tail_beta", comp_h)
        self.assertIn("qsa_slot_tab", comp_h)
        self.assertIn("kPtrSlots = 11", comp_h)
        self.assertIn("kDynSlots = 12", comp_h)

        self.assertIn("qsa_slot_tab", comp_c)
        self.assertIn("tail_vram_moments", comp_c)
        self.assertIn("tail_basin_moments", comp_c)
        self.assertIn("tail_slot_tab", comp_c)

    def test_06_hydragen_serve_contract(self) -> None:
        src = _read("engine/src/hydragen/hydragen_serve.cpp")
        self.assertIn('"--qsa-tail-residual"', src)
        self.assertIn('"--qsa-tail-beta"', src)
        self.assertIn('#define HYDRAGEN_VERSION "0.4.5"', src)

        call_matches = re.findall(r"serve_ensure_vram_headroom\s*\(", src)
        # 1 definition + 7 call sites = 8 occurrences.
        self.assertEqual(len(call_matches) - 1, 7, f"expected 7 serve_ensure_vram_headroom calls, got {len(call_matches) - 1}")

        self.assertIn("compute_page_moment(", src)
        self.assertIn('"m20_qsa_tail_v1"', src)
        self.assertIn("hc.qsa_tail_residual", src)
        self.assertIn("hc.qsa_tail_beta", src)
        self.assertIn("bc.qsa_tail_residual", src)
        self.assertIn("bc.qsa_tail_beta", src)

    def test_07_cpp_unit_test_registered(self) -> None:
        src = _read("engine/src/hydragen/hydragen_v2_core_test.cpp")
        self.assertIn("static void test_v050_m20_qsa_tail_residual()", src)
        self.assertIn("test_v050_m20_qsa_tail_residual();", src)

    def test_08_report_ascii_and_hygiene(self) -> None:
        rel = "docs/reports/report-v050-m20-qsa-tail-residual.md"
        path = REPO_ROOT / rel
        self.assertTrue(path.is_file(), f"missing report: {rel}")
        raw = _read_bytes(rel)
        non_ascii = [b for b in raw if b > 0x7F]
        self.assertEqual(non_ascii, [], "report must be 100% pure ASCII")

        text = raw.decode("ascii")
        forbidden = [
            "model" + "server01",
            "baz" + "zite",
            "chung" + ".lan",
            "192." + "168.",
            "thirteen" + "thd/",
            "Qwen" + "3.6",
            "C:\\Users\\",
            "/home/",
        ]
        for tok in forbidden:
            self.assertNotIn(tok, text, f"forbidden token found in report: {tok}")

    def test_09_untouched_files_fence(self) -> None:
        for rel in ("engine/src/kernels/cpu/pool.cpp", "tools/package_release.py", "engine/CMakeLists.txt"):
            diff = subprocess.check_output(
                ["git", "diff", BASE_COMMIT, "--", rel],
                cwd=REPO_ROOT,
                text=True,
            )
            self.assertEqual(diff, "", f"file must remain untouched vs {BASE_COMMIT}: {rel}")


if __name__ == "__main__":
    unittest.main()
