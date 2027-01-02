#!/usr/bin/env python3
"""Offline contract tests for HydraGen Stage M19-Y (multi-turn prefill coalescing and the C=2 SpecPilot probe).

Pure ASCII, unittest-only, zero GPU/build/network dependencies.  The behavioral half drives the real
StrataEngine._coalesce / _estimate_uncached_tokens on a lazy engine (no process, no GPU) with the control
queues filled by hand, so the wave logic is exercised without an engine binary.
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
EXPECTED_M19Y_BASE = "272387571940e12dc5b1a0af066c77322f34781d"
EXPECTED_M19Y_FILES = {
    "engine/serve/server.py",
    "engine/include/hydragen/hg_env.hpp",
    "engine/include/hydragen/drafter_adapter.hpp",
    "engine/src/hydragen/drafter_adapter.cpp",
    "engine/src/hydragen/hydragen_serve.cpp",
    "engine/src/hydragen/hydragen_v2_core_test.cpp",
    "engine/serve/test_v046_multiturn_coalesce_and_c2_xover.py",
    "docs/reports/report-v046-multiturn-coalesce-and-c2-xover.md",
    # Stage C3 on-device certification receipt (cert rig, both HG_SPEC_SAMPLING legs).
    "docs/reports/report-v046-c3-ondevice-certification.md",
    # v0.4.5 Stage C1b: branched-LCP ring retention (C1.2) and its host-side contract suite.
    "engine/src/hydragen/dflash2_drafter.cpp",
    "engine/include/hydragen/dflash2_drafter.hpp",
    "engine/serve/test_v046_core_consolidation.py",
    # v0.4.6 Stage C2: T > 0 Leviathan/Chen stochastic speculative sampling + isotonic calibration.
    "engine/include/strata/kernels/dflash2.hpp",
    "engine/src/kernels/cuda/dflash2.cu",
    "engine/include/hydragen/dflash2_adapter.hpp",
    "engine/src/hydragen/dflash2_adapter.cpp",
    "engine/include/hydragen/hybrid_drafter_adapter.hpp",
    "engine/src/hydragen/hybrid_drafter_adapter.cpp",
    "engine/include/hydragen/mtp_adapter.hpp",
    "engine/src/hydragen/mtp_adapter.cpp",
    "engine/serve/test_v046_leviathan_spec_sampling.py",
    # Stage C2 follow-up: contract-pin reconciliation for the deleted near_full_vram band, and the FAKE_BATCH
    # BCO / BCOK staging arm that lets the stream-ownership suite grade the shipped coalesce wave.
    "engine/serve/test_v043_spec_verify_and_residency.py",
    "engine/serve/test_v044_rank_major_residency.py",
    "engine/serve/test_parallel.py",
    # Stage C4 Phase 1 / Phase 1b: Track M IQ3_S down extension, Track P autotuners, and reconciled pins.
    "engine/src/prefill/moe_fused_iq.cu",
    "engine/src/prefill/moe_fused_iq_down_ext.cuh",
    "engine/src/prefill/moe_fused_iq_q36.cu",
    "engine/tests/cuda/prefill_fused_q36_test.cpp",
    "engine/include/hydragen/state_io_service.hpp",
    "engine/src/hydragen/state_io_service.cpp",
    "engine/src/hydragen/bulk_prefill.cpp",
    "engine/serve/test_v046_c4_modular_autotuners.py",
    "engine/serve/test_v040_m13_interleave.py",
    "engine/serve/test_v042_autotune_and_park.py",
}


class TestV046MultiturnCoalesceContracts(unittest.TestCase):
    def test_pillar1_recent_prefix_ring_and_estimate(self) -> None:
        src = (REPO_ROOT / "engine/serve/server.py").read_text(encoding="utf-8")
        self.assertIn("self._recent_prefixes: collections.deque = collections.deque(maxlen=64)", src)
        self.assertIn("self._recent_prefixes.clear()", src)          # restart(): the new engine read nothing
        self.assertIn("def _estimate_uncached_tokens(self, prompt, preferred_slot=None):", src)
        self.assertIn("def _coalesce(self, cancel, lead_prompt, lead_slot=None):", src)
        self.assertIn("return max(32, n - (best // 64) * 64)", src)  # whole 64-token pages, never under 32
        self.assertIn("if best == 0 and not any(self.slot_held) and not self._recent_prefixes:", src)
        self.assertIn("return n", src)                                # nothing held anywhere: the whole prompt

    def test_pillar1_coalesce_bypasses_the_burst_gates(self) -> None:
        src = (REPO_ROOT / "engine/serve/server.py").read_text(encoding="utf-8")
        start = src.index("def _coalesce(")
        body = src[start:src.index("def _admit_next(", start)]   # the wave function alone
        self.assertIn("follower_ready = False", body)
        self.assertIn("if recent < COALESCE_MIN_REQS and COALESCE_WAIT_MS > 0 and not follower_ready:", body)
        self.assertIn("if recent < COALESCE_MIN_REQS and not follower_ready:", body)
        self.assertIn("if COALESCE_WAIT_MS > 0 and not follower_ready:", body)
        self.assertIn("if self.engine_full:", body)                    # the gate is the latch alone now
        self.assertNotIn("if self.engine_full or self.full_q:", body)  # a queue behind the latch no longer blocks
        self.assertIn("self._recent_prefixes.append(list(lead_prompt))", body)
        self.assertIn("est_f = self._estimate_uncached_tokens(prompt, slot)", body)
        self.assertIn("if total + est_f > COALESCE_TOKENS:", body)
        self.assertIn("total += est_f", body)
        self.assertIn("read_tokens += len(prompt)", body)
        self.assertEqual(body.count("and not follower_ready:"), 3)      # both MIN_REQS gates + the WAIT_MS sleep bypassed by a waiting follower

    def test_pillar1_full_ticket_record_and_clear(self) -> None:
        src = (REPO_ROOT / "engine/serve/server.py").read_text(encoding="utf-8")
        self.assertEqual(src.count("cancel._strata_full_ticket = full_ticket"), 2)   # both _full_join sites
        self.assertEqual(src.count("cancel._strata_full_ticket = None"), 2)          # take-slot and exit cleanup
        self.assertIn("ticket = getattr(rq, \"_strata_full_ticket\", None)", src)
        self.assertIn("if ticket is not None and ticket in self.full_q and self.full_q[0] is not ticket:", src)

    def test_pillar1_take_control_prompt_visibility(self) -> None:
        src = (REPO_ROOT / "engine/serve/server.py").read_text(encoding="utf-8")
        self.assertIn("def _take_control(self, cancel, plen: int, after_epoch: int | None = None, "
                      "new: bool = False, prompt=None):", src)
        self.assertIn("entry = [plen, time.monotonic(), new, prompt, cancel]", src)
        self.assertEqual(src.count("co_vis = (not out and not embeddings and COALESCE_PREFILL > 1"), 2)
        self.assertEqual(src.count("prompt=prompt if co_vis else None"), 2)
        self.assertIn("self._coalesce(cancel, prompt, lead_slot=slot)", src)

    def test_pillar2_wave_chunk_bypass(self) -> None:
        env = (REPO_ROOT / "engine/include/hydragen/hg_env.hpp").read_text(encoding="utf-8")
        serve = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        self.assertIn("bool is_coalesced_wave = false", env)
        self.assertIn("if (is_coalesced_wave) return configured_chunk;", env)
        self.assertEqual(serve.count("v2_resolve_concurrent_prefill_chunk("), 2)          # wave + per-slot
        self.assertEqual(serve.count("hydragen::hg_concurrent_prefill_chunk_tokens(), "
                                     "pend.size() >= 2);"), 1)                            # the wave site only
        self.assertEqual(serve.count("hydragen::hg_concurrent_prefill_chunk_tokens());"), 1)  # per-slot stays 4-arg
        self.assertEqual(serve.count("serve_ensure_vram_headroom(E, "), 7)                # untouched guard

    def test_pillar3_two_way_high_vram_and_c2_probe(self) -> None:
        serve = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        hdr = (REPO_ROOT / "engine/include/hydragen/drafter_adapter.hpp").read_text(encoding="utf-8")
        cpp = (REPO_ROOT / "engine/src/hydragen/drafter_adapter.cpp").read_text(encoding="utf-8")
        # v0.4.5 Stage C1.3: the two-way residency set is gone - the crossover is pure-empirical, so
        # serve carries no set_high_vram caller at all and configure passes false in the high-vram slot.
        self.assertEqual(serve.count("set_high_vram"), 0)
        self.assertIn("E.sp_xover.configure(xover_auto, xover_max_c, false, E.pp_min_t);", serve)
        # The guard-2 probe replaces C1.1's counter-only correction: three counters, declared and zeroed.
        self.assertIn("int pp_init_probe_rem_[kMaxTrackedC + 1] = {};", hdr)
        self.assertIn("int sp_reprobe_rem_[kMaxTrackedC + 1] = {};", hdr)
        self.assertIn("int pp_since_reprobe_[kMaxTrackedC + 1] = {};", hdr)
        self.assertIn("pp_init_probe_rem_[c] = 0;", cpp)
        self.assertIn("sp_reprobe_rem_[c] = 0;", cpp)
        self.assertIn("pp_since_reprobe_[c] = 0;", cpp)
        self.assertIn("128 << std::min(2, std::max(0, flips_at_c_[active_c] - 1))", cpp)

    def test_unit_pins_and_untouched_guards(self) -> None:
        test_src = (REPO_ROOT / "engine/src/hydragen/hydragen_v2_core_test.cpp").read_text(encoding="utf-8")
        serve_src = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        cmake_src = (REPO_ROOT / "engine/CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn('#define HYDRAGEN_VERSION "0.4.5"', serve_src)
        self.assertIn('set(HYDRAGEN_VERSION "0.4.5")', cmake_src)
        for pin in (
            "v046 M19-Y wave bypasses the <15500 MiB cap",
            "v046 M19-Y wave explicit env cap still wins",
            "v046 M19-Y C=2 probe corrects the stale ping-pong selection",
            "v046 M19-Y probe correction is not a flip",
            "v046 M19-Y probe recomputes cur_min_t_ (C=3 still ping-pong)",
        ):
            self.assertIn(pin, test_src, f"missing unit pin {pin}")

        ref_check = subprocess.run(
            ["git", "rev-parse", "--verify", f"{EXPECTED_M19Y_BASE}^{{commit}}"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if ref_check.returncode == 0:
            changed = subprocess.run(
                ["git", "diff", "--name-only", EXPECTED_M19Y_BASE],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            outside = [rel for rel in changed.stdout.split() if rel not in EXPECTED_M19Y_FILES]
            self.assertEqual(outside, [], f"files outside the M19-Y fence changed: {outside}")
            for rel in (
                "engine/CMakeLists.txt",
                "engine/src/kernels/cpu/pool.cpp",
                "tools/package_release.py",
                "engine/serve/test_v046_residency_collapse_fix.py",
                "engine/serve/test_v046_toolcall_truncation_leak.py",
            ):
                diff = subprocess.run(
                    ["git", "diff", "--name-only", EXPECTED_M19Y_BASE, "--", rel],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(diff.stdout.strip(), "", f"{rel} must remain untouched vs {EXPECTED_M19Y_BASE}")

    def test_fence_files_exist(self) -> None:
        for rel in sorted(EXPECTED_M19Y_FILES):
            self.assertTrue((REPO_ROOT / rel).is_file(), f"missing {rel}")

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
        # The two files this branch authors: fully ASCII, no CJK, no banned tokens.
        new_files = (
            "engine/serve/test_v046_multiturn_coalesce_and_c2_xover.py",
            "docs/reports/report-v046-multiturn-coalesce-and-c2-xover.md",
            "docs/reports/report-v046-c3-ondevice-certification.md",
        )
        for rel in new_files:
            path = REPO_ROOT / rel
            self.assertTrue(path.is_file(), f"missing {rel}")
            raw = path.read_bytes()
            non_ascii = [b for b in raw if b >= 0x80]
            self.assertEqual(len(non_ascii), 0, f"{rel} contains {len(non_ascii)} non-ASCII bytes")
            text = raw.decode("ascii")
            self.assertIsNone(cjk_re.search(text), f"{rel} contains CJK characters")
            for tok in banned_tokens:
                self.assertNotIn(tok, text, f"{rel} contains banned token {tok}")

        # The six files this branch edits already carry pre-existing non-ASCII (section markers) and model
        # names at the base commit; the gate is that THIS branch adds none of it: every line the diff adds
        # must be ASCII and free of banned tokens.
        ref_check = subprocess.run(
            ["git", "rev-parse", "--verify", f"{EXPECTED_M19Y_BASE}^{{commit}}"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if ref_check.returncode != 0:
            self.skipTest(f"base {EXPECTED_M19Y_BASE} not present; cannot diff")
        existing_files = sorted(EXPECTED_M19Y_FILES - set(new_files))
        for rel in existing_files:
            diff = subprocess.run(
                ["git", "diff", EXPECTED_M19Y_BASE, "--", rel],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            added = [ln for ln in diff.stdout.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
            for ln in added:
                self.assertIsNone(cjk_re.search(ln), f"{rel} adds a CJK line: {ln[:80]!r}")
                for b in ln.encode("utf-8", errors="ignore"):
                    self.assertLess(b, 0x80, f"{rel} adds a non-ASCII byte: {ln[:80]!r}")
                for tok in banned_tokens:
                    self.assertNotIn(tok, ln, f"{rel} adds banned token {tok}: {ln[:80]!r}")


class _WaitingRequest:
    """A request waiting for the control lines, as _coalesce sees it."""

    def __init__(self):
        self._strata_preslot = None
        self._strata_co = False
        self._strata_full_ticket = None


class TestV046MultiturnCoalesceBehavior(unittest.TestCase):
    def engine(self, n):
        e = StrataEngine("missing-executable", [], lazy=True)
        e.batch = n
        e.slot_order = list(range(n))
        e.slot_busy = [False] * n
        e.slot_held = [[] for _ in range(n)]
        e.slot_used = [0.0] * n
        e.slot_live = [None] * n
        e.slot_group = [0] * n
        e.slot_groups = 1
        e.slot_claims = set()
        e.slot_releasing = set()
        e.slot_cv = threading.Condition()
        e.waiting = 0
        e.wait_lens = []
        e.arrivals = collections.deque(maxlen=64)
        e._recent_prefixes = collections.deque(maxlen=64)
        e.engine_full = False
        e.full_q = collections.deque()
        return e

    def patch_coalesce(self, **kw):
        for name, value in kw.items():
            old = getattr(server, name)
            self.addCleanup(setattr, server, name, old)
            setattr(server, name, value)

    def test_estimate_uncached_tokens_basics(self):
        e = self.engine(2)
        self.assertEqual(e._estimate_uncached_tokens([]), 0)                    # empty: nothing to read
        self.assertEqual(e._estimate_uncached_tokens(list(range(100))), 100)    # nothing held anywhere
        e.slot_held[0] = list(range(64))
        self.assertEqual(e._estimate_uncached_tokens(list(range(100)), 0), 36)  # 100 - 64 held
        self.assertEqual(e._estimate_uncached_tokens(list(range(130)), 0), 66)  # 130 - 64 held
        e.slot_held[0] = list(range(63))
        self.assertEqual(e._estimate_uncached_tokens(list(range(100)), 0), 100) # 63 // 64 == 0 whole pages
        e.slot_held[0] = []
        e._recent_prefixes.append(list(range(64)))
        self.assertEqual(e._estimate_uncached_tokens(list(range(100))), 36)     # the ring serves the prefix
        self.assertEqual(e._estimate_uncached_tokens(list(range(100)), 9), 36)  # out-of-range slot ignored

    def test_queued_follower_coalesces_without_the_burst_wait(self):
        self.patch_coalesce(COALESCE_MIN_REQS=2, COALESCE_WAIT_MS=500,
                            COALESCE_PREFILL=4, COALESCE_TOKENS=16384)
        e = self.engine(2)
        sent = []
        e._send = lambda text: sent.append(text)
        lead_prompt = list(range(100))
        e.slot_busy[0] = True            # the lead holds slot 0, as the admission path does
        e.slot_claims.add(0)
        follower = _WaitingRequest()
        follower_prompt = list(range(100)) + [101, 102]
        e.wait_lens.append([len(follower_prompt), time.monotonic(), False, follower_prompt, follower])
        e.arrivals.append(time.monotonic())
        lead = _WaitingRequest()
        t0 = time.monotonic()
        with contextlib.redirect_stdout(io.StringIO()):
            e._coalesce(lead, lead_prompt, lead_slot=0)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.25)   # the 500 ms burst wait was skipped: a follower was already waiting
        self.assertEqual(len(sent), 1)
        self.assertTrue(sent[0].startswith("BCO 1 "))
        self.assertEqual(follower._strata_preslot, 1)
        self.assertTrue(follower._strata_co)
        self.assertEqual(len(e._recent_prefixes), 1)   # the lead's prompt is now a recent prefix

    def test_one_follower_beats_the_min_reqs_gate(self):
        self.patch_coalesce(COALESCE_MIN_REQS=3, COALESCE_WAIT_MS=0,
                            COALESCE_PREFILL=4, COALESCE_TOKENS=16384)
        e = self.engine(2)
        sent = []
        e._send = lambda text: sent.append(text)
        lead_prompt = list(range(100))
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        follower = _WaitingRequest()
        follower_prompt = list(range(100)) + [101, 102]
        e.wait_lens.append([len(follower_prompt), time.monotonic(), False, follower_prompt, follower])
        e.arrivals.append(time.monotonic())
        lead = _WaitingRequest()
        with contextlib.redirect_stdout(io.StringIO()):
            e._coalesce(lead, lead_prompt, lead_slot=0)
        self.assertEqual(len(sent), 1)   # recent=2 < MIN_REQS=3, yet the waiting follower made the wave go
        self.assertEqual(follower._strata_preslot, 1)

    def test_no_follower_keeps_the_plain_read(self):
        self.patch_coalesce(COALESCE_MIN_REQS=3, COALESCE_WAIT_MS=500,
                            COALESCE_PREFILL=4, COALESCE_TOKENS=16384)
        e = self.engine(2)
        sent = []
        e._send = lambda text: sent.append(text)
        lead = _WaitingRequest()
        with contextlib.redirect_stdout(io.StringIO()):
            e._coalesce(lead, list(range(100)), lead_slot=0)
        self.assertEqual(sent, [])                    # one request on this engine: a plain read, no wave
        self.assertEqual(len(e._recent_prefixes), 0)  # the wave never ran: nothing appended

    def test_full_q_head_kept_behind_head_skipped(self):
        self.patch_coalesce(COALESCE_MIN_REQS=2, COALESCE_WAIT_MS=0,
                            COALESCE_PREFILL=4, COALESCE_TOKENS=16384)
        e = self.engine(4)
        sent = []
        e._send = lambda text: sent.append(text)
        e.slot_busy[0] = True            # the lead holds slot 0
        e.slot_claims.add(0)
        head_ticket = [0.0, 100, 1]
        behind_ticket = [0.0, 100, 2]
        e.full_q.append(head_ticket)
        e.full_q.append(behind_ticket)
        # engine_full stays False: a slot came back (_slot_back) while the queue still holds tickets
        a, b, c = _WaitingRequest(), _WaitingRequest(), _WaitingRequest()
        a._strata_full_ticket = head_ticket
        b._strata_full_ticket = behind_ticket
        for rq in (a, b, c):
            prompt = list(range(100)) + [900]
            e.wait_lens.append([len(prompt), time.monotonic(), False, prompt, rq])
        e.arrivals.append(time.monotonic())
        lead = _WaitingRequest()
        with contextlib.redirect_stdout(io.StringIO()):
            e._coalesce(lead, list(range(100)), lead_slot=0)
        self.assertEqual(a._strata_preslot, 1)     # the head of the queue keeps its place
        self.assertIsNone(b._strata_preslot)       # queued BEHIND the head: skipped
        self.assertEqual(c._strata_preslot, 2)     # no ticket: unqueued, goes
        self.assertEqual(len(sent), 2)

    def test_estimate_budget_counts_uncached_tokens(self):
        self.patch_coalesce(COALESCE_MIN_REQS=2, COALESCE_WAIT_MS=0,
                            COALESCE_PREFILL=4, COALESCE_TOKENS=16384)
        e = self.engine(2)
        sent = []
        e._send = lambda text: sent.append(text)
        e.slot_busy[0] = True
        e.slot_claims.add(0)
        lead_prompt = list(range(10000))
        follower = _WaitingRequest()
        follower_prompt = lead_prompt + list(range(10000, 13000))   # 13000 tokens, 10000 shared
        e.wait_lens.append([len(follower_prompt), time.monotonic(), False, follower_prompt, follower])
        e.arrivals.append(time.monotonic())
        lead = _WaitingRequest()
        with contextlib.redirect_stdout(io.StringIO()):
            e._coalesce(lead, lead_prompt, lead_slot=0)
        # old length-based budget: 10000 + 13000 = 23000 > 16384 -> skipped.  M19-Y: the shared 10000-token
        # prefix is read once, so the follower counts 13000 - 9984 = 3016 uncached tokens: 13016 <= 16384.
        self.assertEqual(len(sent), 1)
        self.assertEqual(follower._strata_preslot, 1)


if __name__ == "__main__":
    unittest.main()
