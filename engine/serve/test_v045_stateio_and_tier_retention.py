#!/usr/bin/env python3
"""Offline contract tests for HydraGen v0.4.5 Stage M19-S (StateIO & tier retention).

Pure ASCII, unittest-only, zero GPU/build/network dependencies.
"""
from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "engine" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import configure  # noqa: E402

EXPECTED_M19S_BASE = "b8182948c1da6b01dea0cdf7b53377571f04de28"
EXPECTED_M19S_FILES = {
    "engine/include/hydragen/hg_env.hpp",
    "engine/include/hydragen/model_core.hpp",
    "engine/include/hydragen/residency_service.hpp",
    "engine/include/hydragen/state_io_service.hpp",
    "engine/src/hydragen/bulk_prefill.cpp",
    "engine/src/hydragen/hydragen_serve.cpp",
    "engine/src/hydragen/model_core.cpp",
    "engine/src/hydragen/residency_service.cpp",
    "engine/src/hydragen/state_io_service.cpp",
    "engine/tools/configure.py",
    "engine/serve/test_v040_m19b_profiles_and_tuneup.py",
    "engine/src/hydragen/hydragen_v2_core_test.cpp",
    "engine/serve/test_v045_stateio_and_tier_retention.py",
    "docs/reports/report-v045-stateio-and-tier-retention.md",
}


def _arg_value(args: list[str], flag: str) -> str | None:
    for i, tok in enumerate(args):
        if tok == flag and i + 1 < len(args) and not str(args[i + 1]).startswith("--"):
            return str(args[i + 1])
    return None


def _base_cfg(extra_args: list[str] | None = None, extra_env: dict[str, str] | None = None) -> dict:
    args = [
        "--pack", "models/qwen3.8-flash-next/iq3_xxs",
        "--expert-profile", "engine/data/expert-profile.bin",
        "--max-context", "32768",
        "--batch", "16",
        "--prefill-chunk", "512",
        "--park", "models/park",
        "--park-budget", "17179869184",
    ]
    if extra_args:
        args.extend(extra_args)
    return {
        "model_name": "qwen3.8-flash-next-iq3_xxs",
        "args": args,
        "env": dict(extra_env or {}),
    }


def _base_cfg_35b(extra_args: list[str] | None = None, extra_env: dict[str, str] | None = None) -> dict:
    args = [
        "--gguf", "models/qwen4-35b-a3b/model.gguf",
        "--max-context", "32768",
        "--batch", "16",
        "--prefill-chunk", "512",
        "--park", "models/park",
        "--park-budget", "17179869184",
    ]
    if extra_args:
        args.extend(extra_args)
    return {
        "model_name": "qwen4-35b-a3b-ud-iq3_xxs",
        "args": args,
        "env": dict(extra_env or {}),
    }


class TestV045ConfigureProfiles(unittest.TestCase):
    def test_linux_35b_64gb_arena_pin_matrix(self) -> None:
        with mock.patch.object(configure, "gguf_total_shard_bytes", return_value=20000 * 1024 * 1024):
            for prof in ("balanced", "high-speed"):
                cfg = _base_cfg_35b()
                configure.apply_to_config_dict(
                    cfg,
                    ram_mib=65536,
                    platform_name="linux",
                    profile=prof,
                    vram_mib=12288,
                    cpu_threads=16,
                    lock_mem_ok=True,
                    vision_mode="off",
                )
                self.assertEqual(cfg["env"].get("HG_ARENA_PIN_GIB"), "0", f"{prof} must emit HG_ARENA_PIN_GIB=0")
                self.assertNotIn("HG_HOST_EXPERT_MODE", cfg["env"], f"{prof} must omit HG_HOST_EXPERT_MODE")

            cfg_prec = _base_cfg_35b()
            configure.apply_to_config_dict(
                cfg_prec,
                ram_mib=65536,
                platform_name="linux",
                profile="high-precision",
                vram_mib=12288,
                cpu_threads=16,
                lock_mem_ok=True,
                vision_mode="off",
            )
            self.assertNotIn("HG_ARENA_PIN_GIB", cfg_prec["env"])

    def test_linux_100b_62gb_headroom_gate_omits_arena_pin(self) -> None:
        # 46592 MiB shard + 16384 MiB headroom = 62976 > 62000 -> must omit HG_ARENA_PIN_GIB.
        with mock.patch.object(configure, "gguf_total_shard_bytes", return_value=46592 * 1024 * 1024):
            for prof in ("balanced", "high-speed"):
                cfg_tight = _base_cfg()
                configure.apply_to_config_dict(
                    cfg_tight,
                    ram_mib=62000,
                    platform_name="linux",
                    profile=prof,
                    vram_mib=12288,
                    cpu_threads=16,
                    lock_mem_ok=True,
                    vision_mode="off",
                )
                self.assertNotIn(
                    "HG_ARENA_PIN_GIB",
                    cfg_tight["env"],
                    f"{prof} must omit HG_ARENA_PIN_GIB when ram_mib < shard_mib + 16384",
                )

    def test_linux_lock_mem_false_and_explicit_mmap(self) -> None:
        with mock.patch.object(configure, "gguf_total_shard_bytes", return_value=20000 * 1024 * 1024):
            cfg_nolock = _base_cfg_35b()
            configure.apply_to_config_dict(
                cfg_nolock,
                ram_mib=65536,
                platform_name="linux",
                profile="balanced",
                vram_mib=12288,
                cpu_threads=16,
                lock_mem_ok=False,
                vision_mode="off",
            )
            self.assertEqual(cfg_nolock["env"].get("HG_HOST_EXPERT_MODE"), "mmap")
            self.assertNotIn("HG_ARENA_PIN_GIB", cfg_nolock["env"])

            cfg_user_mmap = _base_cfg_35b()
            configure.apply_to_config_dict(
                cfg_user_mmap,
                ram_mib=65536,
                platform_name="linux",
                profile="balanced",
                vram_mib=12288,
                cpu_threads=16,
                lock_mem_ok=True,
                host_expert_mode="mmap",
                vision_mode="off",
            )
            self.assertEqual(cfg_user_mmap["env"].get("HG_HOST_EXPERT_MODE"), "mmap")
            self.assertNotIn("HG_ARENA_PIN_GIB", cfg_user_mmap["env"])

    def test_windows_24gb_128gb_arena_pin_matrix(self) -> None:
        for prof in ("balanced", "high-speed"):
            cfg = _base_cfg()
            configure.apply_to_config_dict(
                cfg,
                ram_mib=131072,
                platform_name="windows",
                profile=prof,
                vram_mib=24576,
                cpu_threads=24,
                lock_mem_ok=True,
                vision_mode="off",
            )
            self.assertEqual(cfg["env"].get("HG_ARENA_PIN_GIB"), "0", f"{prof} must emit HG_ARENA_PIN_GIB=0")

    def test_state_io_host_mib_auto_profile_handling(self) -> None:
        for prof in ("balanced", "high-speed"):
            cfg_default = _base_cfg()
            configure.apply_to_config_dict(
                cfg_default,
                ram_mib=65536,
                platform_name="linux",
                profile=prof,
                vram_mib=12288,
                lock_mem_ok=True,
                vision_mode="off",
            )
            self.assertEqual(_arg_value(cfg_default["args"], "--state-io-host-mib"), "auto")

            cfg_num = _base_cfg(extra_args=["--state-io-host-mib", "4096"])
            configure.apply_to_config_dict(
                cfg_num,
                ram_mib=65536,
                platform_name="linux",
                profile=prof,
                vram_mib=12288,
                lock_mem_ok=True,
                vision_mode="off",
            )
            self.assertEqual(_arg_value(cfg_num["args"], "--state-io-host-mib"), "4096")

            cfg_auto = _base_cfg(extra_args=["--state-io-host-mib", "auto"])
            configure.apply_to_config_dict(
                cfg_auto,
                ram_mib=65536,
                platform_name="linux",
                profile=prof,
                vram_mib=12288,
                lock_mem_ok=True,
                vision_mode="off",
            )
            self.assertEqual(_arg_value(cfg_auto["args"], "--state-io-host-mib"), "auto")

        cfg_prec_auto = _base_cfg(extra_args=["--state-io-host-mib", "auto"])
        configure.apply_to_config_dict(
            cfg_prec_auto,
            ram_mib=65536,
            platform_name="linux",
            profile="high-precision",
            vram_mib=12288,
            lock_mem_ok=True,
            vision_mode="off",
        )
        self.assertIsNone(_arg_value(cfg_prec_auto["args"], "--state-io-host-mib"))

        cfg_prec_num = _base_cfg(extra_args=["--state-io-host-mib", "4096"])
        configure.apply_to_config_dict(
            cfg_prec_num,
            ram_mib=65536,
            platform_name="linux",
            profile="high-precision",
            vram_mib=12288,
            lock_mem_ok=True,
            vision_mode="off",
        )
        self.assertEqual(_arg_value(cfg_prec_num["args"], "--state-io-host-mib"), "4096")


class TestV045SourceContracts(unittest.TestCase):
    def test_hydragen_serve_and_cmake_pins(self) -> None:
        serve_src = (REPO_ROOT / "engine/src/hydragen/hydragen_serve.cpp").read_text(encoding="utf-8")
        cmake_src = (REPO_ROOT / "engine/CMakeLists.txt").read_text(encoding="utf-8")

        self.assertEqual(serve_src.count("serve_ensure_vram_headroom(E, "), 7)
        self.assertEqual(serve_src.count("HG_DECODE_STREAM_PRIO"), 0)
        self.assertIn('#define HYDRAGEN_VERSION "0.4.4"', serve_src)
        self.assertIn('set(HYDRAGEN_VERSION "0.4.4")', cmake_src)
        self.assertIn('hg_env_f64("HG_QASPLIT_SMIN", 0.25)', serve_src)
        for sym in (
            "--state-io-host-mib",
            "reclaim_idle_slot_kv_for_vram",
            "state_io_adopt_resolved",
            "v2_resolve_concurrent_prefill_chunk",
            "E.state_io.host_budget_bytes()",
        ):
            self.assertIn(sym, serve_src, f"missing {sym} in hydragen_serve.cpp")

    def test_headers_no_cuda_and_required_symbols(self) -> None:
        hg_env = (REPO_ROOT / "engine/include/hydragen/hg_env.hpp").read_text(encoding="utf-8")
        res_hdr = (REPO_ROOT / "engine/include/hydragen/residency_service.hpp").read_text(encoding="utf-8")
        mc_hdr = (REPO_ROOT / "engine/include/hydragen/model_core.hpp").read_text(encoding="utf-8")

        for name, text in (("hg_env.hpp", hg_env), ("residency_service.hpp", res_hdr), ("model_core.hpp", mc_hdr)):
            self.assertNotIn("cuda_runtime", text, f"{name} must not include cuda_runtime")
            self.assertNotIn("<cuda.h>", text, f"{name} must not include <cuda.h>")

        for sym in (
            "v2_compute_auto_state_io_host_mib",
            "hg_state_io_host_mib_env",
            "hg_concurrent_prefill_chunk_tokens",
            "v2_resolve_concurrent_prefill_chunk",
            "hg_state_io_min_free_ram_mib",
            "v2_recalibrate_auto_state_io_host_mib",
        ):
            self.assertIn(sym, hg_env, f"missing {sym} in hg_env.hpp")

        self.assertIn("build_live_ranking", res_hdr)
        self.assertIn("fill_expert_tier_with_ranking", mc_hdr)
        self.assertIn("host_expert_arena_bytes", mc_hdr)

    def test_state_io_service_contract_and_no_windows_h_in_header(self) -> None:
        sio_hdr = (REPO_ROOT / "engine/include/hydragen/state_io_service.hpp").read_text(encoding="utf-8")
        sio_cpp = (REPO_ROOT / "engine/src/hydragen/state_io_service.cpp").read_text(encoding="utf-8")

        self.assertIsNone(
            re.search(r"#\s*include\s*<windows\.h>", sio_hdr, re.IGNORECASE),
            "state_io_service.hpp must not include <windows.h>",
        )
        for sym in (
            "pin_pages",
            "unpin_pages",
            "auto_host_budget",
            "host_budget_bytes",
            "maybe_recalibrate_host_budget",
            "probe_os_avail_ram_mib",
            "evict_oldest_ram_manifest_for_space",
        ):
            self.assertTrue(sym in sio_hdr or sym in sio_cpp, f"missing {sym} in state_io_service")

    def test_unit_registration_and_untouched_files(self) -> None:
        test_src = (REPO_ROOT / "engine/src/hydragen/hydragen_v2_core_test.cpp").read_text(encoding="utf-8")
        self.assertIn("static void test_v045_stateio_and_tier_retention()", test_src)
        self.assertIn("test_v045_stateio_and_tier_retention();", test_src)

        ref_check = subprocess.run(
            ["git", "rev-parse", "--verify", f"{EXPECTED_M19S_BASE}^{{commit}}"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if ref_check.returncode == 0:
            for rel in ("engine/src/kernels/cpu/pool.cpp", "tools/package_release.py"):
                diff = subprocess.run(
                    ["git", "diff", "--name-only", EXPECTED_M19S_BASE, "--", rel],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(diff.stdout.strip(), "", f"{rel} must remain untouched vs {EXPECTED_M19S_BASE}")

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
            "thirteen" + "thd/",
            "Qwen" + "3.6",
            "qwen" + "3.6",
            "qwen" + "36",
        )
        for rel in (
            "engine/serve/test_v045_stateio_and_tier_retention.py",
            "docs/reports/report-v045-stateio-and-tier-retention.md",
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
