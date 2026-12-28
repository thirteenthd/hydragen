"""Phase 1 structural and contract tests for v0.4.0 M13 Lane 2 (compile-PENDING C++ arms).

Because C++/CUDA builds are held on the Windows worktree, these checks pin the
default-OFF posture, multi-stream ordering guards, reap call sites, tap reuse
lifetime, and pure-law wiring in source form without compiling.
"""

from __future__ import annotations

import pathlib
import re
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SERVE_CPP = REPO_ROOT / "engine" / "src" / "hydragen" / "hydragen_serve.cpp"
BULK_CPP = REPO_ROOT / "engine" / "src" / "hydragen" / "bulk_prefill.cpp"
TEST_CPP = REPO_ROOT / "engine" / "src" / "hydragen" / "hydragen_v2_core_test.cpp"


def _read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8")


def _extract_function(src: str, signature_prefix: str) -> str:
    idx = src.find(signature_prefix)
    if idx < 0:
        raise AssertionError(f"missing function starting with: {signature_prefix!r}")
    brace = src.find("{", idx)
    if brace < 0:
        raise AssertionError(f"missing opening brace for: {signature_prefix!r}")
    depth = 0
    for pos in range(brace, len(src)):
        ch = src[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : pos + 1]
    raise AssertionError(f"unbalanced braces in: {signature_prefix!r}")


class TestM13Lane2Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.serve = _read(SERVE_CPP)
        cls.bulk = _read(BULK_CPP)
        cls.core_test = _read(TEST_CPP)

    def test_all_new_levers_default_off_or_shipped_default(self) -> None:
        self.assertIn('hg_env_bool("HG_PREFILL_INTERLEAVE", false)', self.serve)
        self.assertIn('hg_env_f64("HG_QASPLIT_SMIN", 0.25)', self.serve)
        self.assertIn('hg_env_i64("HG_INTERLEAVE_CHUNK_TOKENS", 1536)', self.serve)
        self.assertIn('hg_env_bool("HG_BASINKV_ASYNC_SPILL", false)', self.serve)

    def test_serve_never_rereads_decode_stream_prio_env(self) -> None:
        # Must ask E.ex.decode_prio_active(), never re-read HG_DECODE_STREAM_PRIO.
        self.assertNotIn("HG_DECODE_STREAM_PRIO", self.serve)
        self.assertIn("E.ex.decode_prio_active()", self.serve)

    def test_pure_laws_present_and_prototyped(self) -> None:
        for fn in (
            "double v2_qasplit_target_share(",
            "bool v2_qasplit_should_decode(",
            "int64_t v2_interleave_slice_tokens(",
        ):
            self.assertIn(fn, self.bulk)
            self.assertIn(fn, self.serve)
            self.assertIn(fn, self.core_test)
        self.assertIn('std::printf("[m13 qasplit_interleave]\\n");', self.core_test)
        self.assertRegex(
            self.core_test,
            r"test_m13_streams_and_basin\(\);[^\n]*\n\s*test_m13_qasplit_interleave\(\);",
        )

    def test_bulk_yielded_guards_and_reset(self) -> None:
        self.assertIn("bool bulk_yielded = false;", self.serve)
        self.assertIn("for (auto& r : E.slots) if (r.bulk_yielded) r.bulk_yielded = false;", self.serve)
        spec_multi = _extract_function(self.serve, "int run_spec_window_multi(Engine& E)")
        self.assertIn("!r.co_hold && !r.bulk_yielded", spec_multi)
        run_win = _extract_function(self.serve, "bool run_window(Engine& E)")
        # Guarded sites: 4 '!r.bulk_yielded' checks + 2 '|| r.bulk_yielded' continues.
        self.assertEqual(run_win.count("!r.bulk_yielded"), 4)
        self.assertEqual(run_win.count("|| r.bulk_yielded"), 2)
        self.assertIn("reap_basin_spills(E, false);", run_win)

    def test_interleave_tick_uses_pure_laws_and_srpt(self) -> None:
        self.assertIn("v2_qasplit_should_decode(", self.serve)
        self.assertIn("v2_interleave_slice_tokens(", self.serve)
        self.assertIn("ra != rb ? ra < rb : a->id < b->id", self.serve)
        self.assertIn("E.il_ewma_dec_ms = E.il_ewma_dec_ms * 0.85 + dw;", self.serve)
        self.assertIn("E.il_ewma_pre_ms = E.il_ewma_pre_ms * 0.85 + bw;", self.serve)
        self.assertIn("if (il_slice) break;", self.serve)

    def test_multi_slice_tap_reuse_and_final_slice_gate(self) -> None:
        bulk_slot = _extract_function(
            self.serve, "bool run_bulk_prefill_slot(Engine& E, Slot& r, int64_t slice_cap_tok"
        )
        self.assertIn("if (r.df_host_taps) {", bulk_slot)
        self.assertIn("cap.host = (float*) r.df_host_taps;", bulk_slot)
        self.assertIn("if (!cap_on && want_cap && pos + take + tail > cap_first &&", bulk_slot)
        self.assertIn("if (bulk_done && r.pos == boundary && r.pos > pr_pos0 && !r.keys.empty())", bulk_slot)
        self.assertIn("if (bulk_done) sync_drafter_mrope(E, r);", bulk_slot)
        self.assertIn("if (bulk_done) {\n        if (cap_on && r.pos > cap.first_pos)", bulk_slot)

        end_slot = _extract_function(
            self.serve, "void end_slot(Engine& E, Slot& r, const char* finish, bool announce"
        )
        self.assertEqual(end_slot.count("cudaFreeHost(r.df_host_taps)"), 1)
        self.assertIn(
            "if (r.basin_spilled > 0 && !E.pending_basin_spills.empty()) reap_basin_spills(E, true);",
            end_slot,
        )

    def test_basin_async_spill_ordering_and_reap_sites(self) -> None:
        spill = _extract_function(self.serve, "int64_t basin_spill(Engine& E, Slot& r)")
        self.assertIn("reap_basin_spills(E, false);", spill)
        self.assertIn("copy_page_from_kv_async(", spill)
        # Source barriers before D2H copy.
        self.assertIn("cudaEventRecord(batch.ev_src, E.ex.stream());", spill)
        self.assertIn("cudaStreamWaitEvent(E.basin_spill_stream_, batch.ev_src, 0);", spill)
        self.assertIn("cudaEventRecord(batch.ev_src0, (cudaStream_t) 0);", spill)
        self.assertIn("cudaStreamWaitEvent(E.basin_spill_stream_, batch.ev_src0, 0);", spill)
        # Completion barriers across all three compute streams.
        self.assertIn("cudaStreamWaitEvent(E.ex.stream(), batch.ev_done, 0);", spill)
        self.assertIn("if (!decode_prio) cudaStreamWaitEvent((cudaStream_t) 0, batch.ev_done, 0);", spill)
        self.assertIn("if (E.pp_stream_b_) cudaStreamWaitEvent(E.pp_stream_b_, batch.ev_done, 0);", spill)
        # Deferred publish and release only inside reap_basin_spills.
        self.assertIn("batch.pubs.push_back(", spill)
        self.assertIn("batch.rels.push_back(", spill)

        reap = _extract_function(self.serve, "int64_t reap_basin_spills(Engine& E, bool wait)")
        for needle in (
            "E.basin.publish_key(pub.key, pub.h, pub.gen);",
            "E.radix.release(E.kv, rel.q, rel.key, rel.page);",
            "E.radix.prune(E.kv);",
            "E.kv.evict_cached(b.moved * E.n_qsa);",
            "E.pool.release_free(b.moved * E.n_qsa * E.geo.page_bytes);",
        ):
            self.assertIn(needle, reap)
        self.assertLess(
            reap.index("E.basin.publish_key"),
            reap.index("E.radix.release"),
        )
        self.assertLess(
            reap.index("E.radix.release"),
            reap.index("E.radix.prune"),
        )
        self.assertLess(
            reap.index("E.radix.prune"),
            reap.index("E.kv.evict_cached"),
        )
        self.assertLess(
            reap.index("E.kv.evict_cached"),
            reap.index("E.pool.release_free"),
        )

        sio_reap = _extract_function(self.serve, "void state_io_reap(Engine& E)")
        self.assertIn("reap_basin_spills(E, false);", sio_reap)
        self.assertLess(
            sio_reap.index("reap_basin_spills(E, false);"),
            sio_reap.index("if (!E.state_io_on) return;"),
        )

        reclaim = _extract_function(
            self.serve, "static int reclaim_kv_on_pressure(Engine& E, Slot* active_slot, int stage)"
        )
        self.assertIn("reap_basin_spills(E, true);", reclaim)
        self.assertLess(
            reclaim.index("reap_basin_spills(E, true);"),
            reclaim.index("state_io_reap(E);"),
        )

        # Teardown drains spills before closing basin/kv and destroys stream/events.
        close_anchor = self.serve.index("state_io_reap(E);       //")
        teardown = self.serve[close_anchor:]
        self.assertLess(
            teardown.index("reap_basin_spills(E, true);   // v0.4.0 M13-C"),
            teardown.index("E.basin.close();"),
        )
        self.assertIn("cudaStreamDestroy(E.basin_spill_stream_);", teardown)
        self.assertIn("for (cudaEvent_t ev : E.basin_ev_free_) cudaEventDestroy(ev);", teardown)

    def test_qasplit_pure_law_behavior_mirror(self) -> None:
        # Sanity-check the formulas written inside bulk_prefill.cpp match the spec contract.
        target = _extract_function(
            self.bulk, "double v2_qasplit_target_share("
        )
        self.assertIn("if (n_decoders <= 0) return 0.0;", target)
        self.assertIn("if (n_prefillers <= 0) return 1.0;", target)
        self.assertIn("0.05", target)
        self.assertIn("0.95", target)

        should = _extract_function(
            self.bulk, "bool v2_qasplit_should_decode("
        )
        self.assertIn("if (n_decoders <= 0) return false;", should)
        self.assertIn("if (n_prefillers <= 0) return true;", should)
        self.assertIn("if (just_ran_bulk) return true;", should)

        slicer = _extract_function(
            self.bulk, "int64_t v2_interleave_slice_tokens("
        )
        self.assertIn("if (want < 256) want = 256;", slicer)
        self.assertIn("if (want > prefill_chunk) want = prefill_chunk;", slicer)
        self.assertIn("want = want / page_tokens * page_tokens;", slicer)

    def test_lane2b_audit_fixups_wired(self) -> None:
        # Catch 1: ck_drop must retire in-flight async spills before pack_layer_page's CPU memcpy reads the
        # arena's pinned host RAM, or a >24K checkpoint can be filed half-written.
        ck_drop = _extract_function(self.serve, "void ck_drop(Engine& E, uint64_t key, bool spill)")
        self.assertIn("if (!E.pending_basin_spills.empty()) reap_basin_spills(E, true);", ck_drop)
        self.assertLess(
            ck_drop.index("reap_basin_spills(E, true);"),
            ck_drop.index("E.basin.pack_layer_page("),
        )

        # Catch 2: HG_PF_SM_RESERVE is read with a 0 default, prototyped, and applied at BOTH prefill-wave
        # entries.  Off must cost nothing: the SM-count attribute is queried only inside the lever guard.
        self.assertIn('hg_env_i64("HG_PF_SM_RESERVE", 0)', self.serve)
        self.assertIn("int64_t v2_pf_sm_reserve_cap_rows(", self.serve)
        self.assertIn("int64_t v2_pf_sm_reserve_cap_rows(", self.bulk)
        self.assertEqual(
            self.serve.count(
                "eff_chunk = v2_pf_sm_reserve_cap_rows(eff_chunk, E.device_sms, E.pf_sm_reserve,"
                " count_decoding_slots(E));"
            ),
            2,
        )
        self.assertEqual(self.serve.count("if (E.pf_sm_reserve > 0 && E.device_sms > 0)"), 2)
        self.assertLess(
            self.serve.index('E.pf_sm_reserve = (int) hg_env_i64("HG_PF_SM_RESERVE", 0);'),
            self.serve.index("cudaDeviceGetAttribute(&E.device_sms, cudaDevAttrMultiProcessorCount, 0)"),
        )

        # Catch 3: the unit's byte-for-byte compare reads the arena's HOST view, never the device pointer.
        self.assertIn("b.host_base((int) q, (KvComp) c) + (int64_t) h_sync", self.core_test)
        self.assertIn("b.host_base((int) q, (KvComp) c) + (int64_t) h_async", self.core_test)
        self.assertNotIn("b.dev_base((int) q, (KvComp) c) + (int64_t) h_sync", self.core_test)
        self.assertNotIn("b.dev_base((int) q, (KvComp) c) + (int64_t) h_async", self.core_test)

        # Polish: a yielded prefill slot is never blamed for a multi-slot spec window failure.
        run_win = _extract_function(self.serve, "bool run_window(Engine& E)")
        self.assertIn("if (!s.active || s.co_hold || s.bulk_yielded) continue;", run_win)

    def test_no_unwanted_cjk_in_changed_sources(self) -> None:
        # Keep the scan self-contained for quick local checks.
        pat = re.compile(r"[\u3400-\u9fff]")
        for path, text in (
            (SERVE_CPP, self.serve),
            (BULK_CPP, self.bulk),
            (TEST_CPP, self.core_test),
        ):
            self.assertIsNone(pat.search(text), f"CJK character found in {path}")


if __name__ == "__main__":
    unittest.main()
