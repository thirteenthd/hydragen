#!/usr/bin/env python3
"""Offline modularity and contract fence tests for HydraGen Stage C4 Phase 1.

Pure ASCII, host-agnostic, unittest-only, zero GPU/build/network dependencies.
Enforces strict disjointness between Track M (quant/model kernel extension) and
Track P (model-agnostic runtime auto-tuning principles), plus P1-P4 and Track M
symbol/behavior invariants.
"""
from __future__ import annotations

import collections
import contextlib
import io
import re
import subprocess
import threading
import time
import unittest
from pathlib import Path

from serve import server
from serve.server import StrataEngine

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_C4_BASE = "a79c00e98cb1ce510ddf82d34056fce40ff3dd37"

TRACK_M_FILES = {
    "engine/src/prefill/moe_fused_iq_down_ext.cuh",
    "engine/src/prefill/moe_fused_iq.cu",
    "engine/src/prefill/moe_fused_iq_q36.cu",
    "engine/tests/cuda/prefill_fused_iq_test.cpp",
    "engine/tests/cuda/prefill_fused_q36_test.cpp",
    "engine/tests/cuda/prefill_fused_moe_test.cpp",
    "engine/tests/cuda/prefill_fused_group_test.cpp",
}

TRACK_P_CPP_FILES = (
    "engine/include/hydragen/hg_env.hpp",
    "engine/include/hydragen/drafter_adapter.hpp",
    "engine/src/hydragen/bulk_prefill.cpp",
    "engine/include/hydragen/state_io_service.hpp",
    "engine/src/hydragen/state_io_service.cpp",
    "engine/src/hydragen/hydragen_serve.cpp",
)

TRACK_P_FILES = set(TRACK_P_CPP_FILES) | {
    "engine/serve/server.py",
    "engine/serve/test_v046_c4_modular_autotuners.py",
}

RECONCILED_CONTRACT_FILES = {
    "engine/serve/test_v040_m13_interleave.py",
    "engine/serve/test_v042_autotune_and_park.py",
    "engine/serve/test_v046_leviathan_spec_sampling.py",
    "engine/serve/test_v046_multiturn_coalesce_and_c2_xover.py",
    "engine/src/hydragen/hydragen_v2_core_test.cpp",
}

MODEL_TOKEN_PATTERN = (
    r"(?:"
    + "T_" + "IQ3_S"
    + "|" + "IQ3" + "_S"
    + "|" + "qw" + "en4"
    + "|" + "flash" + "_next"
    + ")"
)
MODEL_TOKEN_RE = re.compile(MODEL_TOKEN_PATTERN, re.IGNORECASE)

GEOM_THRESH_RE = re.compile(
    r"expert_slots_live\s*\(\s*\)\s*\*\s*100\s*>=\s*total_routed\s*\*\s*\d+",
    re.IGNORECASE,
)


def _model_token_multiset(text: str) -> collections.Counter[str]:
    counts: collections.Counter[str] = collections.Counter()
    for line in text.splitlines():
        if MODEL_TOKEN_RE.search(line):
            counts[line] += 1
    return counts


class _WaitingReq:
    def __init__(self) -> None:
        self._strata_preslot = None
        self._strata_co = False
        self._strata_full_ticket = None
        self._strata_co_lead_line = None


class TestV046C4ModularAutotuners(unittest.TestCase):
    def test_track_lists_are_disjoint(self) -> None:
        self.assertEqual(TRACK_M_FILES & TRACK_P_FILES, set())

    def test_git_diff_respects_track_fence_and_version_freeze(self) -> None:
        serve = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        cmake = (REPO_ROOT / "engine/CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn('#define HYDRAGEN_VERSION "0.4.5"', serve)
        self.assertIn('set(HYDRAGEN_VERSION "0.4.5")', cmake)

        ref_check = subprocess.run(
            ["git", "rev-parse", "--verify", f"{EXPECTED_C4_BASE}^{{commit}}"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if ref_check.returncode != 0:
            self.skipTest(f"base {EXPECTED_C4_BASE} not present")
        diff = subprocess.run(
            ["git", "diff", "--name-only", EXPECTED_C4_BASE],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        allowed = TRACK_M_FILES | TRACK_P_FILES | RECONCILED_CONTRACT_FILES
        outside = [rel for rel in diff.stdout.split() if rel not in allowed]
        self.assertEqual(outside, [], f"files outside Track M / Track P fence changed: {outside}")

    def test_track_p_cpp_has_zero_model_tokens(self) -> None:
        for rel in TRACK_P_CPP_FILES:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            hits = [
                (idx + 1, line)
                for idx, line in enumerate(text.splitlines())
                if MODEL_TOKEN_RE.search(line)
            ]
            self.assertEqual(hits, [], f"Track P file {rel} contains model-specific tokens: {hits[:5]}")

    def test_track_p_server_py_adds_no_new_model_tokens(self) -> None:
        ref_check = subprocess.run(
            ["git", "rev-parse", "--verify", f"{EXPECTED_C4_BASE}^{{commit}}"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if ref_check.returncode != 0:
            self.skipTest(f"base {EXPECTED_C4_BASE} not present")
        base_show = subprocess.run(
            ["git", "show", f"{EXPECTED_C4_BASE}:engine/serve/server.py"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        cur_text = (REPO_ROOT / "engine/serve/server.py").read_text(encoding="utf-8")
        base_hits = _model_token_multiset(base_show.stdout)
        cur_hits = _model_token_multiset(cur_text)
        added_hits = cur_hits - base_hits
        self.assertEqual(
            added_hits,
            collections.Counter(),
            f"server.py introduced new model-specific lines: {dict(added_hits)}",
        )

    def test_track_p_no_static_geometry_threshold(self) -> None:
        for rel in TRACK_P_CPP_FILES:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            m = GEOM_THRESH_RE.search(text)
            self.assertIsNone(m, f"{rel} retains static geometry threshold: {m.group(0) if m else ''}")

    def test_track_m_down_extension_present(self) -> None:
        ext = (REPO_ROOT / "engine/src/prefill/moe_fused_iq_down_ext.cuh").read_text(encoding="utf-8")
        iq = (REPO_ROOT / "engine/src/prefill/moe_fused_iq.cu").read_text(encoding="utf-8")
        q36 = (REPO_ROOT / "engine/src/prefill/moe_fused_iq_q36.cu").read_text(encoding="utf-8")
        for sym in (
            "iq3s_down_geom_ok",
            "is_iq3s_down_gu256",
            "is_iq3s_down_pair",
            "iq3s_down_env_requested",
        ):
            self.assertIn(sym, ext, f"missing {sym} in moe_fused_iq_down_ext.cuh")
        self.assertIn('#include "moe_fused_iq_down_ext.cuh"', iq)
        self.assertIn("is_iq3s_down_gu256(", iq)
        self.assertIn("is_iq3s_down_pair(", iq)
        self.assertIn("is_iq3s_down_pair(", q36)
        self.assertIn("native_supported_ext(", q36)

    def test_p1_burst_time_budget_and_ring_right_sizing(self) -> None:
        env = (REPO_ROOT / "engine/include/hydragen/hg_env.hpp").read_text(encoding="utf-8")
        bp = (REPO_ROOT / "engine/src/hydragen/bulk_prefill.cpp").read_text(encoding="utf-8")
        serve = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        self.assertIn("hg_interleave_chunk_tokens_env(", env)
        self.assertIn("v2_compute_auto_interleave_slice_tokens(", bp)
        self.assertIn("const int64_t default_min_rows = 1024;", bp)
        self.assertNotIn("const int64_t default_min_rows = borrow_mode ? 2048 : 1024;", bp)
        self.assertIn("sized_fring = ((base_fring * std::max<int64_t>(256, max_rows)) + 4095) / 4096;", bp)
        self.assertIn("bool il_env_explicit = false;", serve)
        self.assertGreaterEqual(serve.count("v2_compute_auto_interleave_slice_tokens("), 3)
        self.assertNotIn("E.mc.expert_slots_live() * 100 >= total_routed * 85", serve)

    def test_p2_calibrated_control_and_exploration(self) -> None:
        hdr = (REPO_ROOT / "engine/include/hydragen/drafter_adapter.hpp").read_text(encoding="utf-8")
        serve = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        # Architect ruling 2027-01-02: the kd=1 exploration probe must NOT sit at the top of
        # plan_solo (it capped calibrated high-confidence turns down to kd=1).  It fires only
        # after specpilot_allocate, only when the planner itself saw no value (kd == 0), only
        # while uncalibrated (draft_conf_ <= 0), and only until any solo-multi window is seen.
        self.assertNotIn(
            "if (seen_solo_[1] && !seen_solo_[2] && nd >= 1 && row_cap >= 2) return 1;", hdr)
        self.assertIn("const int kd = std::max(0, pl.k[0] - 1);", hdr)
        self.assertIn("if (kd == 0 && seen_solo_[1] && !any_solo_multi_seen() && nd >= 1 && row_cap >= 2 &&", hdr)
        self.assertIn("draft_conf_ <= 0.0f) {", hdr)
        self.assertIn("bool any_solo_multi_seen() const", hdr)
        self.assertIn("bool seen_solo(int t) const", hdr)
        self.assertEqual(serve.count("note_solo_context_pos("), 1)
        self.assertNotIn("scheduler_cum_conf()", serve)
        self.assertIn("if (E.spec_sched) E.spec_sched->set_min_conf(0.0f);", serve)
        self.assertIn("r.sp_cool = 4 << step;", serve)
        self.assertIn("E.sp_sched->any_solo_multi_seen()", serve)

    def test_p3_working_set_memory_tier_arbitration(self) -> None:
        hdr = (REPO_ROOT / "engine/include/hydragen/state_io_service.hpp").read_text(encoding="utf-8")
        cpp = (REPO_ROOT / "engine/src/hydragen/state_io_service.cpp").read_text(encoding="utf-8")
        serve = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        self.assertIn("int64_t max_ram_manifests = 32;", hdr)
        self.assertIn("int64_t restore_hits = 0;", hdr)
        self.assertIn("host_budget / 2", cpp)
        self.assertIn("max_kept_disk_ancestors = disk_high_pressure ? 0 : 1;", cpp)
        self.assertIn("max_kept_ancestors = ram_high_pressure ? 0 : 1;", cpp)
        self.assertIn("bypass_to_disk", cpp)
        self.assertIn("++it->second.restore_hits;", cpp)
        self.assertGreaterEqual(serve.count("reclaim_idle_slot_kv_for_vram(E, "), 6)
        after_handle = serve.index("for (const auto& l : lines) if (!handle_line(E, l, rng)) break;")
        snippet = serve[after_handle : after_handle + 280]
        self.assertIn("any = false;", snippet)
        self.assertIn("if (r.active) { any = true; break; }", snippet)

    def test_p4_atomic_bco_bgen_and_decode_paced_microbatching(self) -> None:
        py = (REPO_ROOT / "engine/serve/server.py").read_text(encoding="utf-8")
        serve = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        self.assertIn('self._send("\\n".join(bco_lines + [lead_line]))', py)
        self.assertIn("wait_deadline = time.monotonic() + 0.025", py)
        self.assertIn("self.slot_cv.wait(timeout=rem)", py)
        co_start = serve.index("bool co_deferred(const Engine& E, const Slot& r)")
        co_body = serve[co_start : serve.index("\n}\n", co_start)]
        self.assertNotIn("p.max_new - p.produced <= budget", co_body)
        self.assertIn("const double tick_ms =", co_body)
        self.assertIn("if (all_co_hold && (now_ms() - oldest_co_since) < 50.0)", serve)
        self.assertIn("(co_defer_on() || E.co_defer_auto || E.il_on) && pend.size() >= 2", serve)
        self.assertIn("if (bulk_err || (did_bulk && (co_defer_on() || E.co_defer_auto || il_slice_cap > 0))) continue;", serve)

    def test_phase1b_runtime_bug_fixes_and_unit_tests(self) -> None:
        bp = (REPO_ROOT / "engine/src/hydragen/bulk_prefill.cpp").read_text(encoding="utf-8")
        serve = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        sio_h = (REPO_ROOT / "engine/include/hydragen/state_io_service.hpp").read_text(encoding="utf-8")
        sio_c = (REPO_ROOT / "engine/src/hydragen/state_io_service.cpp").read_text(encoding="utf-8")
        ext = (REPO_ROOT / "engine/src/prefill/moe_fused_iq_down_ext.cuh").read_text(encoding="utf-8")
        q36 = (REPO_ROOT / "engine/src/prefill/moe_fused_iq_q36.cu").read_text(encoding="utf-8")
        q36_t = (REPO_ROOT / "engine/tests/cuda/prefill_fused_q36_test.cpp").read_text(encoding="utf-8")
        core_t = (REPO_ROOT / "engine/src/hydragen/hydragen_v2_core_test.cpp").read_text(encoding="utf-8")
        # B1: true per-row prefill and single-window decode EWMAs + cold 1024 seed.
        self.assertIn("double il_pre_ms_per_tok_ewma = 0.0;", serve)
        self.assertIn("double il_win_ms_ewma = 0.0;", serve)
        self.assertIn("int64_t bulk_rows_executed_total = 0;", serve)
        self.assertIn("E.bulk_rows_executed_total += (take + tail);", serve)
        self.assertIn("for (const auto& sg : bs) E.bulk_rows_executed_total += sg.n;", serve)
        self.assertIn("const double base_burst_ms = host_streaming ? 2200.0 : 280.0;", bp)
        self.assertIn("const int64_t cold_seed = std::min<int64_t>(chunk, host_streaming ? 2048 : 1024);", bp)
        # B2: boot and recalibrate clear both scheduler and drafter conf cutoffs when conf_tuner is enabled.
        self.assertGreaterEqual(serve.count("set_min_conf(0.0f)"), 3)
        self.assertGreaterEqual(serve.count("E.drafter->set_draft_conf(0.0f)"), 3)
        # B3: pre-put_page bypass and epoch/hit carry-forward across turns.
        self.assertIn("uint64_t spill_epoch_ = 0;", sio_h)
        self.assertIn("uint64_t last_touch_epoch = 0;", sio_h)
        self.assertIn("bool StateIOService::should_bypass_ram_for_new_spill(", sio_c)
        self.assertIn("inherited_hits = std::max(inherited_hits, kv.second.restore_hits);", sio_c)
        self.assertIn("it->second.last_touch_epoch = spill_epoch_;", sio_c)
        # B4: single-window co_deferred and E.co_defer_auto continue guard.
        self.assertIn("std::clamp(E.il_win_ms_ewma, 8.0, 35.0)", serve)
        self.assertIn("E.co_defer_auto || il_slice_cap > 0", serve)
        # B5: default-ON IQ3_S down capability and down_ok wiring + IQ3_XXS test pair.
        self.assertIn("v == nullptr || v[0] == '\\0' || v[0] != '0'", ext)
        self.assertIn("is_iq3s_down_pair(gu_type, d_type)", q36)
        self.assertIn("IQ3_XXS / IQ3_S", q36_t)
        # Behavioral C++ tests present and registered in unit_tests().
        self.assertIn("static void test_v046_c4_phase1b()", core_t)
        self.assertIn("test_v046_c4_phase1b();", core_t)

    def test_c41a_zero_need_reclaim_and_prefix_floor(self) -> None:
        env = (REPO_ROOT / "engine/include/hydragen/hg_env.hpp").read_text(encoding="utf-8")
        serve = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        core_t = (REPO_ROOT / "engine/src/hydragen/hydragen_v2_core_test.cpp").read_text(encoding="utf-8")
        self.assertIn("if (want_bytes <= 0) return 0;", serve)
        self.assertIn("v2_reclaim_kv_targets(", serve)
        self.assertIn("if (kv_need_pre > 0) reclaim_idle_slot_kv_for_vram(E, kv_need_pre);", serve)
        self.assertIn("if (kv_need > 0) reclaim_idle_slot_kv_for_vram(E, kv_need);", serve)
        self.assertNotIn("std::max<int64_t>(want_pages, free_cached)", serve)
        self.assertIn("const int64_t single_conv_floor = std::max<int64_t>(16384LL, spill_aligned);", env)
        self.assertNotIn("if (active_c <= 2 && live_expert_slots >= admit_floor_slots)", env)
        self.assertNotIn("spill_floor / 2", env)
        self.assertIn("static void test_v046_c41a_reclaim_and_prefix()", core_t)
        self.assertIn("test_v046_c41a_reclaim_and_prefix();", core_t)

    def test_c41b_stateio_expiry_and_dedup_pin(self) -> None:
        hdr = (REPO_ROOT / "engine/include/hydragen/state_io_service.hpp").read_text(encoding="utf-8")
        cpp = (REPO_ROOT / "engine/src/hydragen/state_io_service.cpp").read_text(encoding="utf-8")
        core_t = (REPO_ROOT / "engine/src/hydragen/hydragen_v2_core_test.cpp").read_text(encoding="utf-8")
        self.assertIn("bool pin_page(const Hash64PageKey& k);", hdr)
        self.assertIn("std::vector<Hash64PageKey> pinned_host_keys;", hdr)
        self.assertIn("std::vector<Hash64PageKey> pinned_disk_keys;", hdr)
        self.assertIn("void release_job_pins(SpillJob& job, bool disk_locked = false);", hdr)
        self.assertGreaterEqual(cpp.count("const uint64_t cold_grace = std::max<uint64_t>(16,"), 3)
        self.assertGreaterEqual(cpp.count("const uint64_t hot_grace  = std::max<uint64_t>(32,"), 3)
        self.assertNotIn("fit->second.restore_hits == 0 || age < hot_window", cpp)
        self.assertNotIn("if (fit != manifests_.end() && fit->second.restore_hits == 0) {", cpp)
        self.assertIn("release_job_pins(job, /*disk_locked=*/false);", cpp)
        self.assertIn("static void test_v046_c41b_stateio_expiry()", core_t)
        self.assertIn("test_v046_c41b_stateio_expiry();", core_t)

    def test_c41c_pf_fused_min_rows_and_host_streaming_slice(self) -> None:
        bp = (REPO_ROOT / "engine/src/hydragen/bulk_prefill.cpp").read_text(encoding="utf-8")
        core_t = (REPO_ROOT / "engine/src/hydragen/hydragen_v2_core_test.cpp").read_text(encoding="utf-8")
        self.assertIn("const int64_t default_min_rows = 1024;", bp)
        self.assertNotIn("const int64_t default_min_rows = borrow_mode ? 2048 : 1024;", bp)
        self.assertIn(
            "(vram_expert_slots > 0 && total_routed_experts > 0 && vram_expert_slots < total_routed_experts);",
            bp,
        )
        self.assertIn("const double base_burst_ms = host_streaming ? 2200.0 : 280.0;", bp)
        self.assertIn("const double min_burst_ms = host_streaming ? 1100.0 : 140.0;", bp)
        self.assertIn("const int64_t lo = std::min<int64_t>(chunk, std::max<int64_t>(host_streaming ? 2048 : 512, pt));", bp)
        self.assertIn("const int64_t hi = std::min<int64_t>(chunk, host_streaming ? 4096 : 2048);", bp)
        self.assertIn("static void test_v046_c41c_host_streaming_slice()", core_t)
        self.assertIn("test_v046_c41c_host_streaming_slice();", core_t)

    def test_p4_atomic_bco_bgen_single_write_behavior(self) -> None:
        old_min = server.COALESCE_MIN_REQS
        old_wait = server.COALESCE_WAIT_MS
        old_pre = server.COALESCE_PREFILL
        old_tok = server.COALESCE_TOKENS
        self.addCleanup(setattr, server, "COALESCE_MIN_REQS", old_min)
        self.addCleanup(setattr, server, "COALESCE_WAIT_MS", old_wait)
        self.addCleanup(setattr, server, "COALESCE_PREFILL", old_pre)
        self.addCleanup(setattr, server, "COALESCE_TOKENS", old_tok)
        server.COALESCE_MIN_REQS = 2
        server.COALESCE_WAIT_MS = 0
        server.COALESCE_PREFILL = 4
        server.COALESCE_TOKENS = 16384

        e = StrataEngine("missing-executable", [], lazy=True)
        e.batch = 2
        e.slot_order = [0, 1]
        e.slot_busy = [True, False]
        e.slot_held = [[], []]
        e.slot_used = [0.0, 0.0]
        e.slot_live = [None, None]
        e.slot_group = [0, 0]
        e.slot_groups = 1
        e.slot_claims = {0}
        e.slot_releasing = set()
        e.slot_cv = threading.Condition()
        e.waiting = 0
        e.wait_lens = []
        e.arrivals = collections.deque(maxlen=64)
        e._recent_prefixes = collections.deque(maxlen=64)
        e.engine_full = False
        e.full_q = collections.deque()

        sent = []
        e._send = lambda text: sent.append(text)
        lead_prompt = list(range(100))
        follower_prompt = lead_prompt + [101, 102]
        follower = _WaitingReq()
        lead = _WaitingReq()
        lead._strata_co_lead_line = "BGEN 0 128 0,1,2"
        e.wait_lens.append([len(follower_prompt), time.monotonic(), False, follower_prompt, follower])
        e.arrivals.append(time.monotonic())
        with contextlib.redirect_stdout(io.StringIO()):
            e._coalesce(lead, lead_prompt, lead_slot=0)
        self.assertEqual(len(sent), 1)
        lines = sent[0].split("\n")
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("BCO 1 "))
        self.assertEqual(lines[1], "BGEN 0 128 0,1,2")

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
        )
        for rel in (
            "engine/serve/test_v046_c4_modular_autotuners.py",
            "engine/src/prefill/moe_fused_iq_down_ext.cuh",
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
