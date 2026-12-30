#!/usr/bin/env python3
"""Offline unit and source-text contract tests for HydraGen v0.4.0 M18:
   - M18-A: async HGTD v1 INT8 tap flight recorder and hg_env.hpp helpers.
   - M18-B: zero-recapture DF2P hot-reload, CUDA micro-trainer, and CLI.
   - M18-C: hydragen_serve.cpp tap capture and hot-reload plumbing (default OFF).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]

M18_BASE_COMMIT = "ea0ca7c4"

M18_FILES = (
    "engine/CMakeLists.txt",
    "engine/cmake/hydragen_v2.cmake",
    "engine/include/hydragen/dflash2_adapter.hpp",
    "engine/include/hydragen/dflash2_drafter.hpp",
    "engine/include/hydragen/drafter_adapter.hpp",
    "engine/include/hydragen/drafter_trainer.hpp",
    "engine/include/hydragen/hg_env.hpp",
    "engine/include/hydragen/hybrid_drafter_adapter.hpp",
    "engine/include/hydragen/tap_recorder.hpp",
    "engine/src/hydragen/dflash2_adapter.cpp",
    "engine/src/hydragen/dflash2_drafter.cpp",
    "engine/src/hydragen/drafter_trainer.cu",
    "engine/src/hydragen/hybrid_drafter_adapter.cpp",
    "engine/src/hydragen/hydragen_serve.cpp",
    "engine/src/hydragen/hydragen_train_drafter.cpp",
    "engine/src/hydragen/hydragen_v2_core_test.cpp",
    "engine/src/hydragen/tap_recorder.cpp",
    "engine/serve/test_v040_m18_tap_and_trainer.py",
    "docs/reports/report-m18-tap-recorder-and-trainer.md",
)


def read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def _lane_added_lines() -> list[str]:
    diff = subprocess.check_output(
        ["git", "diff", "-U0", M18_BASE_COMMIT, "--", *M18_FILES],
        cwd=REPO,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    added = [ln[1:] for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    # Include new untracked M18 files when running before commit.
    for rel in (
        "engine/serve/test_v040_m18_tap_and_trainer.py",
        "docs/reports/report-m18-tap-recorder-and-trainer.md",
    ):
        p = REPO / rel
        if p.exists():
            added.extend(p.read_text(encoding="utf-8").splitlines())
    return added


class TestV040M18TapAndTrainer(unittest.TestCase):
    def test_public_headers_cuda_free(self) -> None:
        cuda_tokens = ("cuda_runtime", "cuda_fp16", "cuda_bf16", "<cuda.h>")
        for rel in (
            "engine/include/hydragen/hg_env.hpp",
            "engine/include/hydragen/tap_recorder.hpp",
            "engine/include/hydragen/drafter_adapter.hpp",
            "engine/include/hydragen/drafter_trainer.hpp",
        ):
            src = read(rel)
            for tok in cuda_tokens:
                self.assertNotIn(tok, src, f"{rel} must not include {tok}")

    def test_cmake_targets_and_manifest(self) -> None:
        v2_cmake = read("engine/cmake/hydragen_v2.cmake")
        self.assertIn("tap_recorder.cpp", v2_cmake)
        self.assertIn("drafter_trainer.cu", v2_cmake)

        cm = read("engine/CMakeLists.txt")
        self.assertIn("add_executable(hydragen_train_drafter src/hydragen/hydragen_train_drafter.cpp)", cm)
        self.assertIn("strata_utf8_manifest(hydragen_train_drafter)", cm)
        m = re.search(r"add_executable\(hydragen_train_drafter([^)]*)\)", cm)
        self.assertIsNotNone(m)
        assert m is not None
        self.assertNotIn("drafter_trainer.cu", m.group(1))
        m_link = re.search(r"target_link_libraries\(hydragen_train_drafter([^)]*)\)", cm)
        self.assertIsNotNone(m_link)
        assert m_link is not None
        self.assertIn("hydragen_v2_core", m_link.group(1))

    def test_m18a_tap_recorder_contract(self) -> None:
        hdr = read("engine/include/hydragen/tap_recorder.hpp")
        for sym in (
            "kHgtdMagic",
            "kHgtdHeaderBytes = 64",
            "hgtd_record_bytes",
            "try_enqueue_rows",
            "load_hgtd_file",
            "load_hgtd_path",
            "dequantize_hgtd_taps",
        ):
            self.assertIn(sym, hdr, f"missing {sym} in tap_recorder.hpp")

        env_hdr = read("engine/include/hydragen/hg_env.hpp")
        for fn in (
            "hg_tap_capture_dir(",
            "hg_tap_capture_budget_bytes(",
            "hg_tap_capture_shard_bytes(",
            "hg_tap_capture_stride(",
            "hg_watch_draft_model_on(",
        ):
            self.assertIn(fn, env_hdr, f"missing {fn} in hg_env.hpp")

    def test_m18b_hotreload_and_trainer_contract(self) -> None:
        for rel in (
            "engine/include/hydragen/drafter_adapter.hpp",
            "engine/include/hydragen/dflash2_drafter.hpp",
            "engine/include/hydragen/dflash2_adapter.hpp",
            "engine/include/hydragen/hybrid_drafter_adapter.hpp",
            "engine/src/hydragen/dflash2_drafter.cpp",
            "engine/src/hydragen/dflash2_adapter.cpp",
            "engine/src/hydragen/hybrid_drafter_adapter.cpp",
        ):
            self.assertIn("reload_weights", read(rel), f"missing reload_weights in {rel}")

        df2_cpp = read("engine/src/hydragen/dflash2_drafter.cpp")
        start = df2_cpp.index("bool Dflash2Drafter::reload_weights(")
        end = df2_cpp.index("bool Dflash2Drafter::copy_f32_tensor_to_host(")
        body = df2_cpp[start:end]
        self.assertNotIn("cudaGraphInstantiate", body)
        self.assertIn("++reloads;", body)

        trainer = read("engine/src/hydragen/drafter_trainer.cu")
        self.assertIn("attn_in = idx.NH * idx.HD", trainer)
        self.assertIn("step0_parity_max_abs", trainer)
        self.assertIn("df2_merge_pack_deltas", trainer)

        cli = read("engine/src/hydragen/hydragen_train_drafter.cpp")
        for tok in (
            "--base-drafter",
            "--taps",
            "--out",
            "--steps",
            "--lr",
            "--weight-decay",
            "--rank",
            "--max-vocab-sub",
            "--val-frac",
            "--seed",
            "--device",
            r'\"step0_parity_max_abs\"',
            r'\"peak_vram_mib\"',
            r'\"val_top1_final\"',
        ):
            self.assertIn(tok, cli, f"missing {tok} in hydragen_train_drafter.cpp")

    def test_m18c_serve_plumbing_and_default_off(self) -> None:
        serve = read("engine/src/hydragen/hydragen_serve.cpp")
        for tok in (
            "--record-draft-taps",
            "--tap-capture-budget",
            "--tap-capture-shard",
            "--tap-capture-stride",
            "--watch-draft-model",
            "RELOAD_DRAFTER",
            "record_verified_window_taps",
            "perform_drafter_reload",
            "poll_watch_draft_model",
        ):
            self.assertIn(tok, serve, f"missing {tok} in hydragen_serve.cpp")
        self.assertIn('#define HYDRAGEN_VERSION "0.4.1"', serve)

    def test_m18_unit_registration_and_report(self) -> None:
        test_cpp = read("engine/src/hydragen/hydragen_v2_core_test.cpp")
        self.assertIn("static void test_m18_tap_recorder_and_trainer()", test_cpp)
        self.assertIn("test_m18_tap_recorder_and_trainer();", test_cpp)
        self.assertIn('#include "hydragen/tap_recorder.hpp"', test_cpp)
        self.assertIn('#include "hydragen/drafter_trainer.hpp"', test_cpp)

        report = read("docs/reports/report-m18-tap-recorder-and-trainer.md")
        for marker in (
            "M18-A",
            "M18-B",
            "M18-C",
            "HGTD",
            "reload_weights",
            "hydragen_train_drafter",
            "PENDING",
            "Stage 2.1",
            "Stage 2.2",
            "Qwen3.8-Flash-Next",
        ):
            self.assertIn(marker, report, f"missing {marker} in M18 report")

        old_tag = "Qwen" + "3.6"
        self.assertNotIn(old_tag, report)
        self.assertNotIn(old_tag, read("engine/serve/test_v040_m18_tap_and_trainer.py"))

    def test_m18_files_hygiene_scoped(self) -> None:
        self_bytes = (REPO / "engine/serve/test_v040_m18_tap_and_trainer.py").read_bytes()
        non_ascii = [b for b in self_bytes if b >= 128]
        self.assertEqual(non_ascii, [], "test_v040_m18_tap_and_trainer.py must be pure ASCII")

        added = _lane_added_lines()
        self.assertGreater(len(added), 0, "expected non-empty M18 diff")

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
            self.assertIsNone(cjk_re.search(ln), f"CJK character found in M18 line: {ln[:80]}")
            for tok in forbidden:
                self.assertNotIn(tok, ln, f"forbidden token found in M18 line: {tok}")
            if "stderr" in ln or "err =" in ln or "err+=" in ln:
                self.assertNotIn(clear_tok, ln.lower(), f"disallowed verb in error line: {ln[:80]}")


if __name__ == "__main__":
    unittest.main()
