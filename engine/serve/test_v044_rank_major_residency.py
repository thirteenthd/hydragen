#!/usr/bin/env python3
"""Offline contract tests for HydraGen v0.4.4 Stage M19-R (rank-major residency).

Pure ASCII, unittest-only, zero GPU/build/network dependencies.
"""
from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_M19R_FILES = {
    "engine/include/strata/core/expert_cache.hpp",
    "engine/src/core/expert_cache.cpp",
    "engine/include/hydragen/hg_env.hpp",
    "engine/include/hydragen/model_core.hpp",
    "engine/src/hydragen/model_core.cpp",
    "engine/include/hydragen/residency_service.hpp",
    "engine/src/hydragen/residency_service.cpp",
    "engine/src/hydragen/composition.cpp",
    "engine/src/hydragen/hydragen_serve.cpp",
    "engine/src/hydragen/hydragen_v2_core_test.cpp",
    "engine/serve/test_v044_rank_major_residency.py",
    "docs/reports/report-v044-rank-major-residency.md",
}


class TestV044RankMajorResidency(unittest.TestCase):
    def test_pillar_a_expert_cache_interleaved_contract(self) -> None:
        hdr = (REPO_ROOT / "engine/include/strata/core/expert_cache.hpp").read_text(encoding="utf-8")
        cpp = (REPO_ROOT / "engine/src/core/expert_cache.cpp").read_text(encoding="utf-8")

        for sym in (
            "set_slot_layer_owners",
            "has_interleaved_layer_slots",
            "layer_slots(",
            "slot_layers_",
            "layer_slots_",
            "slot_occupied_",
        ):
            self.assertIn(sym, hdr, f"missing {sym} in expert_cache.hpp")
        for sym in (
            "set_slot_layer_owners",
            "layer_slots(",
            "slot_layers_",
            "layer_slots_",
            "slot_occupied_",
        ):
            self.assertIn(sym, cpp, f"missing {sym} in expert_cache.cpp")

        # close() must clear layer_slots_ and slot_occupied_ while preserving slot_layers_.
        m_close = re.search(r"void\s+ExpertCache::close\(\)\s*\{(.*?)\n\}", cpp, re.S)
        self.assertIsNotNone(m_close, "ExpertCache::close() not found")
        close_body = m_close.group(1)
        self.assertIn("layer_slots_.clear();", close_body)
        self.assertIn("slot_occupied_.clear();", close_body)
        self.assertNotIn("slot_layers_.clear();", close_body)

    def test_pillar_b_hg_env_and_model_core_contract(self) -> None:
        hg_env = (REPO_ROOT / "engine/include/hydragen/hg_env.hpp").read_text(encoding="utf-8")
        mc_hdr = (REPO_ROOT / "engine/include/hydragen/model_core.hpp").read_text(encoding="utf-8")
        mc_cpp = (REPO_ROOT / "engine/src/hydragen/model_core.cpp").read_text(encoding="utf-8")

        self.assertIsNone(
            re.search(r"#\s*include\s*<cuda", hg_env),
            "hg_env.hpp must not include CUDA headers",
        )
        for fn in (
            "hg_rank_major_tier_on",
            "hg_usage_override_profile_on",
            "hg_usage_override_min_windows",
            "hg_pcie_wddm_auto_on",
        ):
            self.assertIn(fn, hg_env, f"missing {fn} in hg_env.hpp")

        self.assertIn("usage_scores_", mc_hdr)
        self.assertIn("usage_scores_", mc_cpp)
        self.assertIn("hg_rank_major_tier_on()", mc_cpp)
        self.assertIn("set_slot_layer_owners(", mc_cpp)
        self.assertIn("prior_rank", mc_cpp)
        self.assertIn("ranked_.reserve((size_t) expected);", mc_cpp)
        self.assertIn("cache_.has_interleaved_layer_slots()", mc_cpp)
        self.assertIn("cache_.layer_slots(", mc_cpp)

    def test_pillar_c_residency_service_contract(self) -> None:
        hdr = (REPO_ROOT / "engine/include/hydragen/residency_service.hpp").read_text(encoding="utf-8")
        cpp = (REPO_ROOT / "engine/src/hydragen/residency_service.cpp").read_text(encoding="utf-8")

        self.assertIsNone(
            re.search(r"#\s*include\s*<cuda", hdr),
            "residency_service.hpp must not include CUDA headers",
        )
        # Single window-only loop feeding both usage_ and slow_ewma_ under adapt_law == 1.
        self.assertIn("const bool has_slow = !slow_ewma_.empty();", hdr)
        self.assertIn("if (has_slow) slow_ewma_[idx] += 1.0f;", hdr)
        self.assertNotIn("if (cfg_.adapt_law == 1 && !slow_ewma_.empty())", hdr)

        # Two-timescale hole-seating score and interleaved non-global fallback.
        self.assertIn("const float s = 0.70f * u + 0.30f * sl;", cpp)
        self.assertIn("const bool interleaved = cache.has_interleaved_layer_slots();", cpp)
        self.assertIn("const auto& ls = cache.layer_slots(L);", cpp)

    def test_pillar_d_composition_and_serve_contract(self) -> None:
        comp_cpp = (REPO_ROOT / "engine/src/hydragen/composition.cpp").read_text(encoding="utf-8")
        serve_src = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        cmake_src = (REPO_ROOT / "engine/CMakeLists.txt").read_text(encoding="utf-8")

        # Windows WDDM tccDriver == 0 inert guard.
        self.assertIn("hg_pcie_wddm_auto_on()", comp_cpp)
        self.assertIn("dprop.tccDriver == 0", comp_cpp)
        self.assertIn("wddm_inert", comp_cpp)
        self.assertIn("0 B staging", comp_cpp)

        # Matured expert-usage.bin override.
        self.assertIn("hg_usage_override_profile_on()", serve_src)
        self.assertIn("hg_usage_override_min_windows()", serve_src)
        self.assertIn("override_profile=", serve_src)

        # pre_decode borrow-refill drain.
        self.assertIn('ck_drain_res(E, "pre_decode");', serve_src)
        self.assertIn("pp_refresh_b(E);", serve_src)

        # Discrete-GPU near_full_vram band deleted by Stage C1.3/C1.4 (the empirical crossover replaces it).
        self.assertNotIn("near_full_vram", serve_src)
        self.assertNotIn("E.decode_hit_ewma >= 0.82", serve_src)
        self.assertEqual(serve_src.count("serve_ensure_vram_headroom(E, "), 7)

        # Version pin bumped to 0.4.4 for the v0.4.4 release cut.
        m_cmake = re.search(r'set\(HYDRAGEN_VERSION\s+"([^"]+)"\)', cmake_src)
        m_serve = re.search(r'#define\s+HYDRAGEN_VERSION\s+"([^"]+)"', serve_src)
        self.assertIsNotNone(m_cmake, "HYDRAGEN_VERSION missing in engine/CMakeLists.txt")
        self.assertIsNotNone(m_serve, "HYDRAGEN_VERSION fallback missing in hydragen_serve.cpp")
        self.assertEqual(m_cmake.group(1), "0.4.5", "HYDRAGEN_VERSION must be 0.4.5 for v0.4.5 release")
        self.assertEqual(m_serve.group(1), "0.4.5", "HYDRAGEN_VERSION fallback must be 0.4.5 for v0.4.5 release")

    def test_unit_registration_and_untouched_files(self) -> None:
        test_src = (REPO_ROOT / "engine/src/hydragen/hydragen_v2_core_test.cpp").read_text(encoding="utf-8")
        self.assertIn("static void test_v044_rank_major_and_usage()", test_src)
        self.assertIn("test_v044_rank_major_and_usage();", test_src)

        base_ref = "58422814c7e554a559e9b056b74b434e775b6d10"
        ref_check = subprocess.run(
            ["git", "rev-parse", "--verify", f"{base_ref}^{{commit}}"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if ref_check.returncode == 0:
            for rel in ("engine/src/kernels/cpu/pool.cpp", "tools/package_release.py"):
                diff = subprocess.run(
                    ["git", "diff", "--name-only", base_ref, "--", rel],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(diff.stdout.strip(), "", f"{rel} must remain untouched vs {base_ref}")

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
            "engine/serve/test_v044_rank_major_residency.py",
            "docs/reports/report-v044-rank-major-residency.md",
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
