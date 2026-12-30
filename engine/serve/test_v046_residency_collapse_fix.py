#!/usr/bin/env python3
"""Offline contract tests for HydraGen Stage M19-X (expert-cache residency collapse fix).

Pure ASCII, unittest-only, zero GPU/build/network dependencies.
"""
from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_M19X_BASE = "9215cb40dfde986d4bd706800af25d3b030a6610"
EXPECTED_M19X_FILES = {
    "engine/include/hydragen/residency_service.hpp",
    "engine/include/strata/core/expert_cache.hpp",
    "engine/src/core/expert_cache.cpp",
    "engine/src/hydragen/bulk_prefill.cpp",
    "engine/src/hydragen/hydragen_serve.cpp",
    "engine/src/hydragen/residency_service.cpp",
    "engine/src/hydragen/hydragen_v2_core_test.cpp",
    "engine/serve/test_v046_residency_collapse_fix.py",
    "docs/reports/report-v046-residency-collapse-fix.md",
}


class TestV046ResidencyCollapseContracts(unittest.TestCase):
    def test_pillar1_expert_cache_slot_owner_bijection(self) -> None:
        hdr = (REPO_ROOT / "engine/include/strata/core/expert_cache.hpp").read_text(encoding="utf-8")
        cpp = (REPO_ROOT / "engine/src/core/expert_cache.cpp").read_text(encoding="utf-8")

        self.assertIn("slot_owner_", hdr)
        for fn_sym in (
            "void replace(",
            "void clear_residency(",
            "void invalidate_residency_at_or_above(",
            "bool assign_slot(",
        ):
            self.assertIn(fn_sym, hdr, f"missing {fn_sym} in expert_cache.hpp")
            start = hdr.index(fn_sym)
            snippet = hdr[start : start + 1400]
            self.assertIn("slot_owner_", snippet, f"{fn_sym} must maintain slot_owner_")

        self.assertIn("if (blob_bytes > 1) slot_owner_.assign(", cpp)
        open_sized_pos = cpp.index("bool ExpertCache::open_sized(")
        self.assertIn("slot_owner_.assign(", cpp[open_sized_pos : open_sized_pos + 1200])
        owners_pos = cpp.index("bool ExpertCache::set_slot_layer_owners(")
        self.assertIn("slot_owner_.assign(", cpp[owners_pos : owners_pos + 1800])
        admit_pos = cpp.index("int32_t ExpertCache::admit(")
        self.assertIn("slot_owner_", cpp[admit_pos : admit_pos + 1600])

    def test_pillar1_residency_holes_and_already_planned(self) -> None:
        res_hdr = (REPO_ROOT / "engine/include/hydragen/residency_service.hpp").read_text(encoding="utf-8")
        res_cpp = (REPO_ROOT / "engine/src/hydragen/residency_service.cpp").read_text(encoding="utf-8")

        self.assertEqual(res_hdr.count("already_planned"), 2)
        for sym in (
            "live_used",
            "live_occ",
            "hole_count",
            "has_holes",
            "planned_inc",
            "already_planned",
        ):
            self.assertIn(sym, res_cpp, f"missing {sym} in residency_service.cpp")

    def test_pillar1_bulk_prefill_drain_async_at_all_tier_moves(self) -> None:
        bp = (REPO_ROOT / "engine/src/hydragen/bulk_prefill.cpp").read_text(encoding="utf-8")
        self.assertGreaterEqual(bp.count("res_svc_.drain_async(xc, res_, err)"), 3)
        for fn_name in (
            "bool CompositionHook::bulk_open(",
            "bool CompositionHook::ensure_vram_headroom(",
            "bool CompositionHook::borrow_expert_tail(",
        ):
            pos = bp.index(fn_name)
            next_brace = bp.find("\n}\n", pos)
            body = bp[pos : next_brace if next_brace > pos else pos + 8000]
            self.assertIn("res_svc_.async_pending()", body, f"{fn_name} must check async_pending()")
            self.assertIn("res_svc_.drain_async(xc, res_, err)", body, f"{fn_name} must drain async swaps")

    def test_pillar2_sync_hole_refill_gating(self) -> None:
        res_cpp = (REPO_ROOT / "engine/src/hydragen/residency_service.cpp").read_text(encoding="utf-8")
        self.assertIn("const bool sync_hole_refill = transition_refill && has_holes;", res_cpp)
        self.assertEqual(
            res_cpp.count("const int64_t seat_budget = sync_hole_refill ? std::max(budget, hole_count) : budget;"),
            2,
        )
        self.assertEqual(res_cpp.count("if (!sync_hole_refill)"), 2)
        self.assertIn("const bool amode = async_copy_ != nullptr && !sync_hole_refill && pending_.empty();", res_cpp)

    def test_pillar3_slow_ewma_bound_reset_bulk_and_turn1_guard(self) -> None:
        res_hdr = (REPO_ROOT / "engine/include/hydragen/residency_service.hpp").read_text(encoding="utf-8")
        res_cpp = (REPO_ROOT / "engine/src/hydragen/residency_service.cpp").read_text(encoding="utf-8")
        bp = (REPO_ROOT / "engine/src/hydragen/bulk_prefill.cpp").read_text(encoding="utf-8")

        self.assertIn("void reset_bulk_counts()", res_hdr)
        self.assertGreaterEqual(bp.count("res_svc_.reset_bulk_counts();"), 2)
        self.assertIn("const bool had_prior_windows = (st_.windows_seen > 0);", res_cpp)
        self.assertIn("if (max_l > 8.0f)", res_cpp)
        self.assertIn("const float scale = 8.0f / max_l;", res_cpp)
        self.assertIn("16.0f * ((float) count_b_val / (float) max_b_l)", res_cpp)
        self.assertIn("had_prior_windows && has_cb", res_cpp)

    def test_pillar4_miss_spike_wakeup_and_serve_token4(self) -> None:
        res_hdr = (REPO_ROOT / "engine/include/hydragen/residency_service.hpp").read_text(encoding="utf-8")
        res_cpp = (REPO_ROOT / "engine/src/hydragen/residency_service.cpp").read_text(encoding="utf-8")
        serve = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")

        for sym in ("spike_hits_", "spike_lookups_", "spike_wins_"):
            self.assertIn(sym, res_hdr, f"missing {sym} in residency_service.hpp")
            self.assertIn(sym, res_cpp, f"missing {sym} in residency_service.cpp")
        self.assertIn("spike_wins_ >= 3", res_cpp)
        self.assertIn("h_recent < cad_h_base_ - 0.10", res_cpp)
        self.assertEqual(
            serve.count("(r.produced == 1 || (E.o.res_cadence_auto && r.produced == 4)) && E.o.res_break_swaps >= 0"),
            3,
        )

    def test_unit_registration_and_untouched_guards(self) -> None:
        test_src = (REPO_ROOT / "engine/src/hydragen/hydragen_v2_core_test.cpp").read_text(encoding="utf-8")
        serve_src = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        cmake_src = (REPO_ROOT / "engine/CMakeLists.txt").read_text(encoding="utf-8")
        res_hdr = (REPO_ROOT / "engine/include/hydragen/residency_service.hpp").read_text(encoding="utf-8")
        xc_hdr = (REPO_ROOT / "engine/include/strata/core/expert_cache.hpp").read_text(encoding="utf-8")

        self.assertIn("static void test_v046_residency_collapse_fix()", test_src)
        self.assertIn("test_v046_residency_collapse_fix();", test_src)
        self.assertIn('#define HYDRAGEN_VERSION "0.4.5"', serve_src)
        self.assertIn('set(HYDRAGEN_VERSION "0.4.5")', cmake_src)
        self.assertEqual(serve_src.count("serve_ensure_vram_headroom(E, "), 7)
        for name, text in (("residency_service.hpp", res_hdr), ("expert_cache.hpp", xc_hdr)):
            self.assertNotIn("cuda_runtime", text, f"{name} must not include cuda_runtime")
            self.assertNotIn("<cuda.h>", text, f"{name} must not include <cuda.h>")

        ref_check = subprocess.run(
            ["git", "rev-parse", "--verify", f"{EXPECTED_M19X_BASE}^{{commit}}"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if ref_check.returncode == 0:
            for rel in (
                "engine/CMakeLists.txt",
                "engine/src/kernels/cpu/pool.cpp",
                "tools/package_release.py",
            ):
                diff = subprocess.run(
                    ["git", "diff", "--name-only", EXPECTED_M19X_BASE, "--", rel],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(diff.stdout.strip(), "", f"{rel} must remain untouched vs {EXPECTED_M19X_BASE}")

    def test_ascii_and_host_agnostic_hygiene(self) -> None:
        cjk_re = re.compile(r"[\u3000-\u9fff\uf900-\ufaff]")
        banned_tokens = (
            "model" + "server01",
            "baz" + "zite",
            "chung" + ".lan",
            "192." + "168.",
            "/ho" + "me/",
            "C:\\" + "Users",
            "C:\\" + "DevOps",
            "thirteen" + "thd/",
            "Qwen" + "3.6",
            "qwen" + "3.6",
            "qwen" + "36",
        )
        for rel in (
            "engine/serve/test_v046_residency_collapse_fix.py",
            "docs/reports/report-v046-residency-collapse-fix.md",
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
