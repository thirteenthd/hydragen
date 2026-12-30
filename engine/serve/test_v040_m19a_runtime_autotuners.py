#!/usr/bin/env python3
"""Offline unit and source-text contract tests for HydraGen v0.4.0 M19-1:
   - Controller 1: SpecPilotCrossoverController (SpecPilot <-> ping-pong).
   - Controller 2: DraftConfAutotuner + HybridDrafterAdapter::set_draft_conf.
   - Controller 3: ResidencyService phase-change cadence (auto_cadence).
   - Controller 4: v2_compute_auto_prefix_tokens.
   - Controller 5: v2_compute_auto_qasplit_smin & v2_compute_auto_coalesce_defer_ms.
   - Controller 6: ExpertPool auto task scaling (HG_POOL_AUTO_TASKS).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]

M19A_BASE_COMMIT = "a4adf09f"

M19A_FILES = (
    "engine/include/hydragen/composition.hpp",
    "engine/include/hydragen/dflash2_adapter.hpp",
    "engine/include/hydragen/drafter_adapter.hpp",
    "engine/include/hydragen/hg_env.hpp",
    "engine/include/hydragen/hybrid_drafter_adapter.hpp",
    "engine/include/hydragen/residency_service.hpp",
    "engine/include/strata/kernels/cpu/pool.hpp",
    "engine/src/hydragen/composition.cpp",
    "engine/src/hydragen/dflash2_adapter.cpp",
    "engine/src/hydragen/drafter_adapter.cpp",
    "engine/src/hydragen/hybrid_drafter_adapter.cpp",
    "engine/src/hydragen/hydragen_serve.cpp",
    "engine/src/hydragen/hydragen_v2_core_test.cpp",
    "engine/src/hydragen/residency_service.cpp",
    "engine/src/kernels/cpu/pool.cpp",
    "engine/serve/test_v040_m19a_runtime_autotuners.py",
    "docs/reports/report-m19a-runtime-autotuners.md",
)


def read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def _lane_added_lines() -> list[str]:
    diff = subprocess.check_output(
        ["git", "diff", "-U0", M19A_BASE_COMMIT, "--", *M19A_FILES],
        cwd=REPO,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    added = [ln[1:] for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    for rel in (
        "engine/serve/test_v040_m19a_runtime_autotuners.py",
        "docs/reports/report-m19a-runtime-autotuners.md",
    ):
        p = REPO / rel
        if p.exists():
            added.extend(p.read_text(encoding="utf-8").splitlines())
    return added


class TestV040M19aRuntimeAutotuners(unittest.TestCase):
    def test_public_headers_cuda_free(self) -> None:
        cuda_tokens = ("cuda_runtime", "cuda_fp16", "cuda_bf16", "<cuda.h>")
        for rel in (
            "engine/include/hydragen/hg_env.hpp",
            "engine/include/hydragen/drafter_adapter.hpp",
            "engine/include/hydragen/dflash2_adapter.hpp",
            "engine/include/hydragen/hybrid_drafter_adapter.hpp",
            "engine/include/hydragen/residency_service.hpp",
            "engine/include/strata/kernels/cpu/pool.hpp",
        ):
            src = read(rel)
            for tok in cuda_tokens:
                self.assertNotIn(tok, src, f"{rel} must not include {tok}")

    def test_m19a_env_and_controller_symbols(self) -> None:
        env_hdr = read("engine/include/hydragen/hg_env.hpp")
        for sym in (
            "hg_specpilot_crossover_auto(",
            "hg_draft_conf_auto(",
            "hg_hybrid_chain_conf_auto(",
            "hg_res_cadence_auto(",
            "hg_prefix_tokens_auto(",
            "hg_qasplit_smin_auto(",
            "hg_coalesce_defer_auto(",
            "hg_pool_auto_tasks_min_rows(",
            "v2_compute_auto_prefix_tokens(",
            "v2_compute_auto_qasplit_smin(",
            "v2_compute_auto_coalesce_defer_ms(",
        ):
            self.assertIn(sym, env_hdr, f"missing {sym} in hg_env.hpp")

        draft_hdr = read("engine/include/hydragen/drafter_adapter.hpp")
        for sym in (
            "class SpecPilotCrossoverController",
            "should_use_pingpong(",
            "note_solo_w1(",
            "note_specpilot_multi(",
            "note_pingpong_window(",
            "class DraftConfAutotuner",
            "note_verify(",
            "maybe_recalibrate(",
            "recalibrate_now(",
            "set_draft_conf(",
            "set_min_conf(",
        ):
            self.assertIn(sym, draft_hdr, f"missing {sym} in drafter_adapter.hpp")

        res_hdr = read("engine/include/hydragen/residency_service.hpp")
        for sym in (
            "auto_cadence",
            "cadence_bursts",
            "cadence_quiets",
            "effective_epoch_windows",
            "effective_max_swaps",
            "note_window_hit_stats(",
            "update_auto_cadence_epoch(",
        ):
            self.assertIn(sym, res_hdr, f"missing {sym} in residency_service.hpp")

        pool_hdr = read("engine/include/strata/kernels/cpu/pool.hpp")
        for sym in (
            "set_auto_task_min_rows(",
            "auto_task_min_rows(",
            "compute_phase_tasks_for_test(",
        ):
            self.assertIn(sym, pool_hdr, f"missing {sym} in pool.hpp")

        comp_hdr = read("engine/include/hydragen/composition.hpp")
        self.assertIn("res_auto_cadence", comp_hdr, "missing res_auto_cadence in composition.hpp")

    def test_pool_issue29_untouched(self) -> None:
        diff = subprocess.check_output(
            ["git", "diff", "-U0", M19A_BASE_COMMIT, "--", "engine/src/kernels/cpu/pool.cpp"],
            cwd=REPO,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        changed = [
            ln[1:]
            for ln in diff.splitlines()
            if (ln.startswith("+") and not ln.startswith("+++"))
            or (ln.startswith("-") and not ln.startswith("---"))
        ]
        self.assertGreater(len(changed), 0, "expected phase_tasks/numa_plan_phase diff in pool.cpp")

        hunk_headers = [ln for ln in diff.splitlines() if ln.startswith("@@")]
        self.assertGreater(len(hunk_headers), 0, "expected hunk headers in pool.cpp diff")
        for hdr in hunk_headers:
            self.assertTrue(
                "numa_plan_phase" in hdr or "phase_tasks" in hdr or "run_split" in hdr,
                f"unexpected hunk outside phase_tasks/numa_plan_phase: {hdr}",
            )

        forbidden_pool_syms = (
            "worker(",
            "publish(",
            "wait_parked(",
            "wait_done(",
            "epoch_",
            "parked_",
            "sleepers_",
        )
        for ln in changed:
            for sym in forbidden_pool_syms:
                self.assertNotIn(sym, ln, f"issue #29 symbol {sym} touched in pool.cpp: {ln}")

    def test_serve_wiring_and_backward_pins(self) -> None:
        serve = read("engine/src/hydragen/hydragen_serve.cpp")
        for tok in (
            "--specpilot",
            "--draft-conf",
            "--residency-epoch",
            "--residency-swaps",
            "--prefix-cache-tokens",
            "sp_xover",
            "conf_tuner",
            "hydragen serve autotune:",
        ):
            self.assertIn(tok, serve, f"missing {tok} in hydragen_serve.cpp")

        # M13 / Gate-2 backward-compatibility pins.
        self.assertIn('hg_env_f64("HG_QASPLIT_SMIN", 0.25)', serve)
        self.assertEqual(
            serve.count("serve_ensure_vram_headroom(E, "),
            7,
            "expected exact 7 serve_ensure_vram_headroom(E, call sites",
        )
        self.assertNotIn("HG_DECODE_STREAM_PRIO", serve)
        self.assertIn('#define HYDRAGEN_VERSION "0.4.4"', serve)

    def test_m19a_unit_registration_and_report(self) -> None:
        test_cpp = read("engine/src/hydragen/hydragen_v2_core_test.cpp")
        self.assertIn("static void test_m19a_runtime_autotuners()", test_cpp)
        self.assertIn("test_m19a_runtime_autotuners();", test_cpp)

        report = read("docs/reports/report-m19a-runtime-autotuners.md")
        for marker in (
            "M19-1",
            "SpecPilotCrossoverController",
            "DraftConfAutotuner",
            "auto_cadence",
            "v2_compute_auto_prefix_tokens",
            "v2_compute_auto_qasplit_smin",
            "HG_POOL_AUTO_TASKS",
            "PENDING",
            "Stage 2.1",
            "Stage 2.2",
            "Qwen3.8-Flash-Next",
        ):
            self.assertIn(marker, report, f"missing {marker} in M19-1 report")

        old_tag = "Qwen" + "3.6"
        self.assertNotIn(old_tag, report)
        self.assertNotIn(old_tag, read("engine/serve/test_v040_m19a_runtime_autotuners.py"))

    def test_m19a_files_hygiene_scoped(self) -> None:
        self_bytes = (REPO / "engine/serve/test_v040_m19a_runtime_autotuners.py").read_bytes()
        non_ascii = [b for b in self_bytes if b >= 128]
        self.assertEqual(non_ascii, [], "test_v040_m19a_runtime_autotuners.py must be pure ASCII")

        added = _lane_added_lines()
        self.assertGreater(len(added), 0, "expected non-empty M19-1 diff")

        cjk_re = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
        forbidden = (
            "".join(("ms", "-", "0" + "1")),
            "".join(("192.", "168.", "88.")),
            "".join(("C:\\", "Users\\")),
            "".join(("/home/", "thirt")),
            "".join(("13th", "day")),
        )
        clear_tok = "clear" + "ing"

        for ln in added:
            self.assertIsNone(cjk_re.search(ln), f"CJK character found in M19-1 line: {ln[:80]}")
            for tok in forbidden:
                self.assertNotIn(tok, ln, f"forbidden token found in M19-1 line: {tok}")
            if "stderr" in ln or "err =" in ln or "err+=" in ln:
                self.assertNotIn(clear_tok, ln.lower(), f"disallowed verb in error line: {ln[:80]}")


if __name__ == "__main__":
    unittest.main()
