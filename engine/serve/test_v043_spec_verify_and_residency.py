#!/usr/bin/env python3
"""Offline contract tests for HydraGen v0.4.3 Stage M19-P (spec-verify and residency).

Pure ASCII, unittest-only, zero GPU/build/network dependencies.
"""
from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_M19P_FILES = {
    "engine/include/hydragen/residency_service.hpp",
    "engine/src/hydragen/residency_service.cpp",
    "engine/include/hydragen/composition.hpp",
    "engine/src/hydragen/composition.cpp",
    "engine/include/hydragen/hg_env.hpp",
    "engine/src/hydragen/hydragen_serve.cpp",
    "engine/src/hydragen/hydragen_v2_core_test.cpp",
    "engine/serve/test_v043_spec_verify_and_residency.py",
    "docs/reports/report-v043-spec-verify-and-residency.md",
}


class TestV043SpecVerifyAndResidency(unittest.TestCase):
    def test_fix1_residency_contract(self) -> None:
        hdr = (REPO_ROOT / "engine/include/hydragen/residency_service.hpp").read_text(encoding="utf-8")
        cpp = (REPO_ROOT / "engine/src/hydragen/residency_service.cpp").read_text(encoding="utf-8")

        self.assertIsNone(
            re.search(r"#\s*include\s*<cuda", hdr),
            "residency_service.hpp must not include CUDA headers",
        )
        self.assertIn("bool transition_refill = false", hdr)
        self.assertIn("cfg_.adapt_law > 0 && !cfg_.auto_cadence", cpp)
        self.assertIn("transition_refill", cpp)
        self.assertIn("steady_cap", cpp)
        self.assertIn("1.12f * vict[i].first + cfg_.adapt_gain", cpp)

    def test_fix2_spec_solo_pcie_and_imc_guard_contract(self) -> None:
        hdr = (REPO_ROOT / "engine/include/hydragen/composition.hpp").read_text(encoding="utf-8")
        cpp = (REPO_ROOT / "engine/src/hydragen/composition.cpp").read_text(encoding="utf-8")

        self.assertIn("bool spec_solo = false", hdr)
        self.assertIn("spec_solo ? (window_rows > 8) : (window_rows >= 4)", cpp)
        for sym in (
            "pcie_dyn_cap_",
            "pcie_ms_on_ewma_",
            "pcie_ms_off_ewma_",
            "pcie_win_was_probe_off_",
        ):
            self.assertIn(sym, hdr, f"missing {sym} in composition.hpp")
            self.assertIn(sym, cpp, f"missing {sym} in composition.cpp")

        # Barrier-synced bw_cpu calibration.
        self.assertIn("std::atomic<int> ready{0}", cpp)
        self.assertIn("std::atomic<bool> go{false}", cpp)
        self.assertIn("ready.fetch_add(1, std::memory_order_release)", cpp)
        self.assertIn("go.store(true, std::memory_order_release)", cpp)

    def test_fix3_specpilot_near_full_vram_contract(self) -> None:
        serve_src = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        cmake_src = (REPO_ROOT / "engine/CMakeLists.txt").read_text(encoding="utf-8")

        # Stage C1.4 deleted the near_full_vram static bypass: the solo planner is now unconditional.
        self.assertNotIn("near_full_vram", serve_src)
        self.assertNotIn("E.decode_hit_ewma >= 0.93", serve_src)
        self.assertIn("E.spec_sched->plan_solo(", serve_src)
        self.assertEqual(
            serve_src.count("0.08 + 1.60 * (1.0 - E.decode_hit_ewma)"),
            2,
            "expected widened max_dw formula at both solo and multi SpecPilot sites",
        )
        self.assertEqual(serve_src.count("0.06 + 0.16"), 0, "stale max_dw formula must be removed")
        self.assertEqual(serve_src.count("serve_ensure_vram_headroom(E, "), 7)

        m_cmake = re.search(r'set\(HYDRAGEN_VERSION\s+"([^"]+)"\)', cmake_src)
        m_serve = re.search(r'#define\s+HYDRAGEN_VERSION\s+"([^"]+)"', serve_src)
        self.assertIsNotNone(m_cmake, "HYDRAGEN_VERSION missing in engine/CMakeLists.txt")
        self.assertIsNotNone(m_serve, "HYDRAGEN_VERSION fallback missing in hydragen_serve.cpp")
        self.assertEqual(m_cmake.group(1), "0.4.5", "HYDRAGEN_VERSION must be 0.4.5 for v0.4.5 release")
        self.assertEqual(m_serve.group(1), "0.4.5", "HYDRAGEN_VERSION fallback must be 0.4.5 for v0.4.5 release")

    def test_fix4_hybrid_ecores_pool_contract(self) -> None:
        hg_env = (REPO_ROOT / "engine/include/hydragen/hg_env.hpp").read_text(encoding="utf-8")
        comp_hdr = (REPO_ROOT / "engine/include/hydragen/composition.hpp").read_text(encoding="utf-8")
        comp_cpp = (REPO_ROOT / "engine/src/hydragen/composition.cpp").read_text(encoding="utf-8")

        self.assertIsNone(
            re.search(r"#\s*include\s*<cuda", hg_env),
            "hg_env.hpp must not include CUDA headers",
        )
        self.assertIn("hg_pool_hybrid_ecores_on", hg_env)
        self.assertIn("v2_resolve_hybrid_pool_open", hg_env)
        self.assertIn("v2_resolve_pool_threads", comp_hdr)
        self.assertIn("pool_affinity_name(eff_aff)", comp_cpp)
        self.assertIn("v2_resolve_hybrid_pool_open(", comp_cpp)
        self.assertIn("hg_pool_hybrid_ecores_on()", comp_cpp)

    def test_unit_registration_and_pool_untouched(self) -> None:
        test_src = (REPO_ROOT / "engine/src/hydragen/hydragen_v2_core_test.cpp").read_text(encoding="utf-8")
        self.assertIn("static void test_v043_spec_verify_and_residency()", test_src)
        self.assertIn("test_v043_spec_verify_and_residency();", test_src)

        ref_check = subprocess.run(
            ["git", "rev-parse", "--verify", "55c975c4^{commit}"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if ref_check.returncode == 0:
            pool_diff = subprocess.run(
                ["git", "diff", "--name-only", "55c975c4", "--", "engine/src/kernels/cpu/pool.cpp"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(pool_diff.stdout.strip(), "", "pool.cpp must remain untouched vs 55c975c4")

    def test_ascii_and_hygiene(self) -> None:
        cjk_re = re.compile(r"[\u3000-\u9fff\uf900-\ufaff]")
        banned_tokens = (
            "model" + "server01",
            "baz" + "zite",
            "chung" + ".lan",
            "192." + "168.",
            "/ho" + "me/",
            "C:\\" + "Users",
            "C:\\" + "DevOps",
            "Qwen" + "3.6",
            "qwen" + "3.6",
            "qwen" + "36",
        )
        for rel in (
            "engine/serve/test_v043_spec_verify_and_residency.py",
            "docs/reports/report-v043-spec-verify-and-residency.md",
        ):
            path = REPO_ROOT / rel
            self.assertTrue(path.is_file(), f"missing {rel}")
            raw = path.read_bytes()
            non_ascii = [b for b in raw if b >= 0x80]
            self.assertEqual(len(non_ascii), 0, f"{rel} contains {len(non_ascii)} non-ASCII bytes")
            text = raw.decode("ascii")
            self.assertIsNone(cjk_re.search(text), f"{rel} contains CJK characters")
            for tok in banned_tokens:
                self.assertNotIn(tok, text, f"{rel} contains banned token {tok}")


if __name__ == "__main__":
    unittest.main()
