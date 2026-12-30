#!/usr/bin/env python3
"""Source-text contract tests for HydraGen v0.4.0 M16:
   - M16-A: Intra-window DFlash2/MTP -> ngram tail chaining and rollback attribution.
   - M16-B: 0 B-VRAM cross-slot verified reply corpus ring with -1 boundary sentinel.
   - M16-C: Dynamic 4-ring SpecPilot ownership, C=1 cooldown, unvisited W[T] cliff fix,
            and specpilot_dw_floor.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]

M16_FILES = (
    "engine/include/hydragen/hg_env.hpp",
    "engine/include/hydragen/drafter_adapter.hpp",
    "engine/include/hydragen/ngram_suffix_adapter.hpp",
    "engine/src/hydragen/ngram_suffix_adapter.cpp",
    "engine/include/hydragen/hybrid_drafter_adapter.hpp",
    "engine/src/hydragen/hybrid_drafter_adapter.cpp",
    "engine/src/hydragen/dflash2_adapter.cpp",
    "engine/src/hydragen/hydragen_serve.cpp",
    "engine/src/hydragen/hydragen_v2_core_test.cpp",
    "engine/serve/test_v040_m16_specpilot_chain.py",
    "docs/reports/report-m16-specpilot-and-chaining.md",
)


def read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


class TestM16SpecPilotAndChaining(unittest.TestCase):
    def test_m16_env_helpers_and_specpilot_default_off(self) -> None:
        hg = read("engine/include/hydragen/hg_env.hpp")
        for sym in (
            "hg_hybrid_lookup_chain_on",
            "hg_hybrid_chain_min_match",
            "hg_hybrid_chain_conf",
            "hg_ngram_corpus_on",
            "hg_ngram_corpus_cap",
        ):
            self.assertIn(sym, hg, f"missing M16 env helper {sym} in hg_env.hpp")
        self.assertIn('hg_env_bool("HG_HYBRID_LOOKUP_CHAIN", true)', hg)
        self.assertIn('hg_env_i64("HG_HYBRID_CHAIN_MIN_MATCH", 3)', hg)
        self.assertIn('hg_env_f64("HG_HYBRID_CHAIN_CONF", 0.35)', hg)
        self.assertIn('hg_env_bool("HG_NGRAM_CORPUS", true)', hg)
        self.assertIn('hg_env_i64("HG_NGRAM_CORPUS_TOKENS", 65536)', hg)
        self.assertIn('hg_env_bool("HG_SPECPILOT", false)', hg)

    def test_catches_1_and_2_serve_ring_ownership(self) -> None:
        serve = read("engine/src/hydragen/hydragen_serve.cpp")
        self.assertIn("int sp_claim_ring(Engine& E, Slot& r)", serve)
        self.assertGreaterEqual(serve.count("sp_claim_ring(E,"), 2,
                                "expected sp_claim_ring to be used across serve paths")
        self.assertIn("if (E.specpilot && E.sp_multi) ++E.sp_ring_adopts;", serve)
        self.assertIn("if (E.specpilot) E.drafter->set_ring_owner(ring, r.id);", serve)
        self.assertIn(
            "E.sp_rings.configure(E.drafter->taps().max_rings > 0 ? "
            "(int) E.drafter->taps().max_rings : (int) E.slots.size());",
            serve,
        )
        self.assertIn("dcfg.draft_conf = o.draft_conf;", serve)

        # In run_spec_window_multi, on_commit_rollback must pass the mapped ring, never r.id.
        multi_start = serve.index("int run_spec_window_multi(Engine& E)")
        multi_end = serve.index("bool run_window(Engine& E)", multi_start)
        multi_body = serve[multi_start:multi_end]
        rollback_lines = [ln for ln in multi_body.splitlines() if "on_commit_rollback(" in ln]
        self.assertTrue(rollback_lines, "expected on_commit_rollback in run_spec_window_multi")
        for ln in rollback_lines:
            self.assertNotIn("r.id);", ln, f"on_commit_rollback passed raw slot id: {ln}")

    def test_catch_3_dflash2_adapter_owner_scan(self) -> None:
        da = read("engine/src/hydragen/dflash2_adapter.cpp")
        inv_s_start = da.index("void Dflash2Adapter::invalidate_stream(")
        inv_a_start = da.index("void Dflash2Adapter::invalidate_all(")
        inv_s_body = da[inv_s_start:inv_a_start]
        inv_a_end = da.index("bool Dflash2Adapter::draft_launch(", inv_a_start)
        inv_a_body = da[inv_a_start:inv_a_end]

        self.assertIn("for (int r = 0; r < Dflash2Drafter::kRings; ++r)", inv_s_body)
        self.assertIn("impl_->drafter.ring_state(r).owner_slot_id == (int) stream_id", inv_s_body)
        self.assertIn("impl_->drafter.invalidate_ring(r);", inv_s_body)

        self.assertIn("if (impl_->drafter.multi_mode())", inv_a_body)
        self.assertIn("for (int r = 0; r < Dflash2Drafter::kRings; ++r)", inv_a_body)
        self.assertIn("impl_->drafter.invalidate_ring(r);", inv_a_body)

    def test_catch_4_cooldown_corpus_feed_and_draft2_census(self) -> None:
        serve = read("engine/src/hydragen/hydragen_serve.cpp")
        self.assertNotIn("nullptr, 1, r.df_src_pos, derr, ring", serve)
        self.assertIn("r.toks.data() + r.df_src_pos, r.df_src_n, r.df_src_pos, derr, ring", serve)
        self.assertIn("r.toks.data() + r.df_src_pos, r.df_src_n, r.df_src_pos, derr, 0", serve)
        self.assertIn("int sp_zero_streak = 0;", serve)
        self.assertGreaterEqual(serve.count("r.sp_zero_streak"), 4)
        self.assertIn("E.drafter->on_verified_tokens(r.id, &best, 1, fed + 1);", serve)
        for ctr in (
            "hybrid_chain_rounds",
            "hybrid_chain_proposed",
            "hybrid_chain_accepted",
            "ngram_corpus_hits",
            "ngram_corpus_tokens",
        ):
            self.assertIn(ctr, serve, f"missing draft2 census counter {ctr} in hydragen_serve.cpp")

    def test_catch_5_cuda_free_headers_and_m16_symbols(self) -> None:
        da_h = read("engine/include/hydragen/drafter_adapter.hpp")
        ng_h = read("engine/include/hydragen/ngram_suffix_adapter.hpp")
        ng_c = read("engine/src/hydragen/ngram_suffix_adapter.cpp")
        hy_h = read("engine/include/hydragen/hybrid_drafter_adapter.hpp")
        hy_c = read("engine/src/hydragen/hybrid_drafter_adapter.cpp")

        for forbidden_inc in ("cuda_runtime", "<cuda.h>", "cuda_fp16", "cuda_bf16"):
            self.assertNotIn(forbidden_inc, da_h, f"drafter_adapter.hpp must stay CUDA-free: {forbidden_inc}")
            self.assertNotIn(forbidden_inc, ng_h, f"ngram_suffix_adapter.hpp must stay CUDA-free: {forbidden_inc}")
            self.assertNotIn(forbidden_inc, hy_h, f"hybrid_drafter_adapter.hpp must stay CUDA-free: {forbidden_inc}")

        for sym in ("specpilot_dw_floor", "seen_solo_", "seen_multi_"):
            self.assertIn(sym, da_h, f"missing {sym} in drafter_adapter.hpp")
        # Legacy 8-arg / 9-arg specpilot_allocate overloads delegate with 5.0 default.
        self.assertIn("dW_scale, 5.0);", da_h)
        self.assertIn("kNoScale);", da_h)

        self.assertIn("extend_tail", ng_h)
        self.assertIn("extend_tail", ng_c)
        self.assertIn("append_corpus_verified", ng_h)
        self.assertIn("append_corpus_verified", ng_c)
        self.assertIn("maybe_chain_neural_tail", hy_h)
        self.assertIn("maybe_chain_neural_tail", hy_c)

    def test_unit_test_registered_and_version_untouched(self) -> None:
        ut = read("engine/src/hydragen/hydragen_v2_core_test.cpp")
        self.assertIn("static void test_m16_chain_corpus_specpilot()", ut)
        self.assertIn("[m16 chain_corpus_specpilot]", ut)
        self.assertIn("test_m16_chain_corpus_specpilot();", ut)
        self.assertIn('std::string(HYDRAGEN_VERSION) == "0.4.4"', ut)

    def test_m16_files_hygiene_scoped(self) -> None:
        cjk_re = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")
        forbidden_tokens = tuple("".join(p) for p in (
            ("ms", "0" + "1"), ("model", "server"), ("baz" + "zite"), ("chung", ".", "lan"),
            ("thirteen", "th" + "d"), ("Users", "/", "thirt"), ("192", ".", "168", ".", "7", "."),
            ("/var", "/", "tmp"), ("/", "home", "/"), (":", "80" + "80"), ("C", ":", "\\"),
        ))
        host_token_re = re.compile("|".join(re.escape(t) for t in forbidden_tokens), re.IGNORECASE)
        base = "34ed412f"
        diff = subprocess.check_output(
            ["git", "diff", "-U0", base, "--", *M16_FILES],
            cwd=REPO,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        added = [ln[1:] for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
        # Include new untracked M16 files when running before commit.
        for rel in ("engine/serve/test_v040_m16_specpilot_chain.py", "docs/reports/report-m16-specpilot-and-chaining.md"):
            p = REPO / rel
            if p.exists():
                added.extend(p.read_text(encoding="utf-8").splitlines())
        text = "\n".join(added)
        self.assertIsNone(cjk_re.search(text), "CJK character found in M16 added lines")
        hit = host_token_re.search(text)
        self.assertIsNone(hit, f"forbidden host/identity token found in M16 added lines: {hit.group(0) if hit else ''}")


if __name__ == "__main__":
    unittest.main()
