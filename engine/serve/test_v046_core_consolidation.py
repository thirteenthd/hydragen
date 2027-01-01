#!/usr/bin/env python3
"""Offline contract tests for HydraGen Stage C1b (core + autotuner consolidation).

Pure ASCII, unittest-only, zero GPU/build/network dependencies.  Source-text law style, matching how
the other test_v046_* files pin C++ behaviour from Python: read the sources, assert on text.  The
three C1 sub-stages pinned here are the guard-2 crossover probe (C1.3), the unified solo draft
planner (C1.4), and branched-LCP ring retention (C1.2).
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestV046CoreConsolidationContracts(unittest.TestCase):
    def test_c13_serve_is_pure_empirical_crossover(self) -> None:
        serve = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        # The residency levers are gone: no near_full_vram bypass, and no set_high_vram caller at all.
        self.assertNotIn("near_full_vram", serve)
        self.assertNotIn("set_high_vram(true)", serve)
        self.assertEqual(serve.count("set_high_vram"), 0)
        # The startup configure passes false in the high-vram position.
        self.assertIn("E.sp_xover.configure(xover_auto, xover_max_c, false, E.pp_min_t);", serve)

    def test_c13_both_dispatch_sites_ask_the_same_predicate(self) -> None:
        serve = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        hdr = (REPO_ROOT / "engine/include/hydragen/drafter_adapter.hpp").read_text(encoding="utf-8")
        # Both live window-dispatch sites call the per-window predicate (site A + site B, one tick).
        self.assertEqual(serve.count("should_run_pingpong_window"), 2)
        # The predicate takes a can_engage_pp argument and is read-only on the probe counters.
        self.assertIn("bool should_run_pingpong_window(int active_c, bool can_engage_pp = true);", hdr)
        # Site A's can_engage_pp carries the engageable(n_act, 2, ...) term (coordinator ruling).
        self.assertIn("CompositionHook::pingpong_engageable(n_act, 2, E.hook_b.window_cap())", serve)
        # Site B passes eff_pp_min_t (the engage-trap clamp), not E.pp_min_t, to pingpong_engageable.
        self.assertIn("const int eff_pp_min_t = (E.sp_xover.enabled() && xover_allows_pp)", serve)
        self.assertIn("CompositionHook::pingpong_engageable(n, eff_pp_min_t, E.hook_b.window_cap())", serve)
        self.assertNotIn("pingpong_engageable(n, E.pp_min_t", serve)
        # The 0-accept fold path never books a window the crossover intended for Ping-Pong.
        self.assertIn("if (!pp && !xover_allows_pp && E.sp_xover.enabled() && (int) wrows.size() >= 2) {", serve)

    def test_c13_probe_counters_declared_and_zeroed(self) -> None:
        hdr = (REPO_ROOT / "engine/include/hydragen/drafter_adapter.hpp").read_text(encoding="utf-8")
        cpp = (REPO_ROOT / "engine/src/hydragen/drafter_adapter.cpp").read_text(encoding="utf-8")
        for decl in (
            "int pp_init_probe_rem_[kMaxTrackedC + 1] = {};",
            "int sp_reprobe_rem_[kMaxTrackedC + 1] = {};",
            "int pp_since_reprobe_[kMaxTrackedC + 1] = {};",
            "int pp_probe_c_ = -1;",
            "int sp_reprobe_c_ = -1;",
        ):
            self.assertIn(decl, hdr, f"missing {decl} in drafter_adapter.hpp")
        for zeroed in (
            "pp_init_probe_rem_[c] = 0;",
            "sp_reprobe_rem_[c] = 0;",
            "pp_since_reprobe_[c] = 0;",
        ):
            self.assertIn(zeroed, cpp, f"configure() must zero {zeroed}")
        # The recovery backoff is the 128/256/512 window schedule keyed on flips at this C.
        self.assertIn("128 << std::min(2, std::max(0, flips_at_c_[active_c] - 1))", cpp)

    def test_c12_branched_lcp_ring_retention(self) -> None:
        cpp = (REPO_ROOT / "engine/src/hydragen/dflash2_drafter.cpp").read_text(encoding="utf-8")
        # The branched-LCP adopt branch: a ring_lo guard plus on-device tag invalidation.
        self.assertIn("const int64_t ring_lo = std::max<int64_t>(0, rs.have_ctx - (int64_t) g.slots);", cpp)
        self.assertIn("if (rs.have_ctx == 0 || lcp > ring_lo) {", cpp)
        self.assertIn("cudaMemsetAsync", cpp)
        self.assertIn("tags_invalidated += n_disc;", cpp)
        # Adoption no longer demands the pure unbranched append: the base equality gate is gone.
        self.assertNotIn("lcp == (int64_t) rs.toks.size()", cpp)

    def test_c14_note_window_seeds_first_sight(self) -> None:
        hdr = (REPO_ROOT / "engine/include/hydragen/drafter_adapter.hpp").read_text(encoding="utf-8")
        # The first sight of a row seeds the EWMA table with the measured window directly.
        self.assertIn("const bool was_seen = seen[rows];", hdr)
        self.assertIn("if (!was_seen) W[rows] = ms_window;", hdr)
        # The solo forward re-anchor rebuilds every entry above the fresh sample (no stale cliff).
        self.assertIn("const double hi = W[t - 1] * (1.0 + std::max(0.22, 1.8 * slope));", hdr)

    def test_unit_registration_and_version_pin(self) -> None:
        test_src = (REPO_ROOT / "engine/src/hydragen/hydragen_v2_core_test.cpp").read_text(encoding="utf-8")
        serve_src = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        cmake_src = (REPO_ROOT / "engine/CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("static void test_v046_c1b_consolidation()", test_src)
        self.assertIn("test_v046_c1b_consolidation();", test_src)
        self.assertIn('#define HYDRAGEN_VERSION "0.4.5"', serve_src)
        self.assertIn('set(HYDRAGEN_VERSION "0.4.5")', cmake_src)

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
        # The two files this stage authors: fully ASCII, no CJK, no banned tokens.
        for rel in (
            "engine/serve/test_v046_core_consolidation.py",
            "docs/reports/report-v046-multiturn-coalesce-and-c2-xover.md",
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
