#!/usr/bin/env python3
"""Offline source-text contract tests for HydraGen v0.4.0 M17-1:
   - M17-A: Instant-boot sliced warmup + persisted expert-usage.bin self-profiling.
   - M17-B: Concurrency-aware two-timescale EWMA expert reranking (adapt_law == 2).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]

M17A_FILES = (
    "engine/include/hydragen/hg_env.hpp",
    "engine/include/hydragen/model_core.hpp",
    "engine/src/hydragen/model_core.cpp",
    "engine/include/hydragen/residency_service.hpp",
    "engine/src/hydragen/residency_service.cpp",
    "engine/include/hydragen/composition.hpp",
    "engine/src/hydragen/composition.cpp",
    "engine/src/hydragen/hydragen_serve.cpp",
    "engine/src/hydragen/hydragen_v2_core_test.cpp",
    "engine/serve/test_v040_m17a_warmup_rerank.py",
    "docs/reports/report-m17a-warmup-and-rerank.md",
)


def read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


class TestM17AWarmupAndRerank(unittest.TestCase):
    def test_hg_env_m17a_helpers_and_specpilot_default_off(self) -> None:
        hg = read("engine/include/hydragen/hg_env.hpp")
        for sym in (
            "hg_async_warmup_mode",
            "hg_async_warmup_slice_slots",
            "hg_expert_rerank_law",
        ):
            self.assertIn(sym, hg, f"missing M17-1 env helper {sym} in hg_env.hpp")
        self.assertIn('hg_env_i64("HG_ASYNC_WARMUP_SLOTS", 128)', hg)
        self.assertIn('hg_env("HG_ASYNC_WARMUP")', hg)
        self.assertIn('hg_env("HG_RES_ADAPT_LAW")', hg)
        self.assertIn('hg_env("HG_EXPERT_RERANK")', hg)
        self.assertIn('hg_env_bool("HG_SPECPILOT", false)', hg)

    def test_model_core_sliced_warmup_contract(self) -> None:
        mc_h = read("engine/include/hydragen/model_core.hpp")
        mc_c = read("engine/src/hydragen/model_core.cpp")
        for sym in (
            "has_expert_ranking",
            "warmup_filled_slots",
            "warmup_ms",
        ):
            self.assertIn(sym, mc_h, f"missing {sym} in model_core.hpp")
        for sym in (
            "seed_ranking_from_usage",
            "begin_async_warmup",
            "warmup_complete",
            "warmup_expert_tier_slice",
        ):
            self.assertIn(sym, mc_h, f"missing {sym} in model_core.hpp")
            self.assertIn(sym, mc_c, f"missing {sym} in model_core.cpp")
        self.assertIn("verify_slot", mc_c, "first warmup slice must preserve verify_slot check")
        self.assertIn("!warmup_verified_", mc_c)
        self.assertIn("assign_slot", mc_c, "warmup_expert_tier_slice must publish via assign_slot")

    def test_residency_service_twoscale_and_usage_io_contract(self) -> None:
        rs_h = read("engine/include/hydragen/residency_service.hpp")
        rs_c = read("engine/src/hydragen/residency_service.cpp")
        self.assertIn("set_active_concurrency", rs_h, "missing set_active_concurrency in residency_service.hpp")
        for sym in (
            "compute_usage_fingerprint",
            "save_usage_file",
            "load_usage_file",
            "export_usage_scores",
            "seed_usage_scores",
            "plan_twoscale_law",
        ):
            self.assertIn(sym, rs_h, f"missing {sym} in residency_service.hpp")
            self.assertIn(sym, rs_c, f"missing {sym} in residency_service.cpp")
        self.assertIn("hdr[0] != 'H' || hdr[1] != 'G' || hdr[2] != 'U' || hdr[3] != 'S'", rs_c,
                      "expected HGUS magic check in residency_service.cpp")
        self.assertIn("cfg_.adapt_law == 1", rs_c, "legacy adapt_law == 1 must stay intact")
        self.assertIn("cfg_.adapt_law == 2", rs_c, "two-timescale adapt_law == 2 must be wired")
        self.assertIn("free_by_room.empty()", rs_c, "plan_global must fast-exit when seat_only has no free slots")

    def test_composition_and_serve_plumbing_contract(self) -> None:
        comp_h = read("engine/include/hydragen/composition.hpp")
        comp_c = read("engine/src/hydragen/composition.cpp")
        serve = read("engine/src/hydragen/hydragen_serve.cpp")
        for sym in (
            "set_active_concurrency",
            "drain_residency_async",
            "export_expert_usage",
            "seed_expert_usage",
        ):
            self.assertIn(sym, comp_h, f"missing {sym} in composition.hpp")
            self.assertIn(sym, comp_c, f"missing {sym} in composition.cpp")
        for sym in (
            "--expert-usage",
            "pump_async_warmup_slice",
            "maybe_save_expert_usage",
            "hydragen serve warmup:",
            "hydragen serve expert-usage:",
        ):
            self.assertIn(sym, serve, f"missing {sym} in hydragen_serve.cpp")

    def test_cuda_free_headers_contract(self) -> None:
        for rel in (
            "engine/include/hydragen/hg_env.hpp",
            "engine/include/hydragen/model_core.hpp",
            "engine/include/hydragen/residency_service.hpp",
        ):
            txt = read(rel)
            for forbidden_inc in ("cuda_runtime", "<cuda.h>", "cuda_fp16", "cuda_bf16"):
                self.assertNotIn(forbidden_inc, txt, f"{rel} must stay CUDA-free: {forbidden_inc}")
        comp_h = read("engine/include/hydragen/composition.hpp")
        self.assertNotIn("cuda_fp16", comp_h)
        self.assertNotIn("cuda_bf16", comp_h)

    def test_unit_test_report_and_version_contract(self) -> None:
        ut = read("engine/src/hydragen/hydragen_v2_core_test.cpp")
        self.assertIn("static void test_m17a_warmup_and_rerank()", ut)
        self.assertIn("[m17a warmup_and_rerank]", ut)
        self.assertIn("test_m17a_warmup_and_rerank();", ut)
        self.assertIn('std::string(HYDRAGEN_VERSION) == "0.4.0"', ut)

        rep = read("docs/reports/report-m17a-warmup-and-rerank.md")
        for marker in (
            "M17-A",
            "M17-B",
            "HGUS",
            "CERTIFIED",
            "Stage 2.1",
            "Stage 2.2",
        ):
            self.assertIn(marker, rep, f"missing marker {marker} in report-m17a-warmup-and-rerank.md")

    def test_m17a_files_hygiene_scoped(self) -> None:
        cjk_re = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")
        forbidden_tokens = tuple("".join(p) for p in (
            ("ms", "0" + "1"), ("model", "server"), ("baz", "zite"), ("chung", ".", "lan"),
            ("thirteen", "th" + "d"), ("Users", "/", "thirt"), ("192", ".", "168", ".", "7", "."),
            ("/var", "/", "tmp"), ("/", "home", "/"), (":", "80" + "80"), ("C", ":", "\\"),
        ))
        host_token_re = re.compile("|".join(re.escape(t) for t in forbidden_tokens), re.IGNORECASE)
        base = "d0da9c5c"
        diff = subprocess.check_output(
            ["git", "diff", "-U0", base, "--", *M17A_FILES],
            cwd=REPO,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        added = [ln[1:] for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
        # Include new untracked M17-1 files when running before commit.
        for rel in (
            "engine/serve/test_v040_m17a_warmup_rerank.py",
            "docs/reports/report-m17a-warmup-and-rerank.md",
        ):
            p = REPO / rel
            if p.exists():
                added.extend(p.read_text(encoding="utf-8").splitlines())
        text = "\n".join(added)
        self.assertIsNone(cjk_re.search(text), "CJK character found in M17-1 added lines")
        hit = host_token_re.search(text)
        self.assertIsNone(hit, f"forbidden host/identity token found in M17-1 added lines: {hit.group(0) if hit else ''}")
        bad_word = "clear" + "ing"
        for ln in added:
            if ("fprintf(stderr" in ln or "err =" in ln) and bad_word in ln.lower():
                self.fail(f"forbidden log substring found in added stderr/error line: {ln}")


if __name__ == "__main__":
    unittest.main()
