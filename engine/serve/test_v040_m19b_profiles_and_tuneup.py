#!/usr/bin/env python3
"""Offline unit and subprocess contract tests for HydraGen v0.4.0 M19-2:
   - 3-level structural tuning profiles in engine/tools/configure.py
     (high-precision, balanced, high-speed) with capability gating.
   - Two-track tuneup.sh and tuneup.ps1 (user-space engine profile vs
     privileged OS tuning).
   - install.{sh,ps1} and update.{sh,ps1} forwarding and pin contracts.
   - Exact 9-file fence, zero C++/CUDA edits, pure ASCII, and report markers.
"""

from __future__ import annotations

import copy
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO / "engine" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import configure  # noqa: E402

M19B_BASE_COMMIT = "ff891aff"

M19B_FILES = (
    "engine/tools/configure.py",
    "tuneup.sh",
    "tuneup.ps1",
    "install.sh",
    "install.ps1",
    "update.sh",
    "update.ps1",
    "engine/serve/test_v040_m19b_profiles_and_tuneup.py",
    "docs/reports/report-m19b-profiles-and-tuneup.md",
)

M19B_NEW_FILES = (
    "engine/serve/test_v040_m19b_profiles_and_tuneup.py",
    "docs/reports/report-m19b-profiles-and-tuneup.md",
)

ROUTE_PRIOR_LEGACY = "".join(("STRATA_ROUTE_", "PRIOR"))
ROUTE_PRIOR_HG = "".join(("HG_ROUTE_", "PRIOR"))


def _read_text(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def _find_bash() -> str | None:
    found = shutil.which("bash")
    if found:
        return found
    prog_files = os.environ.get("ProgramFiles", "")
    if prog_files:
        base = pathlib.Path(prog_files) / "Git"
        for candidate in (base / "bin" / "bash.exe", base / "usr" / "bin" / "bash.exe"):
            if candidate.is_file():
                return str(candidate)
    return None


def _find_powershell() -> str | None:
    return shutil.which("powershell") or shutil.which("pwsh")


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
    env = dict(extra_env or {})
    return {
        "model_name": "qwen3.8-flash-next-iq3_xxs",
        "args": args,
        "env": env,
    }


def _assert_no_route_prior_drift(tc: unittest.TestCase, cfg: dict) -> None:
    env = cfg.get("env", {})
    tc.assertNotIn(ROUTE_PRIOR_LEGACY, env)
    if ROUTE_PRIOR_HG in env:
        val = str(env[ROUTE_PRIOR_HG]).strip()
        try:
            tc.assertEqual(float(val), 0.0, f"non-zero {ROUTE_PRIOR_HG}: {val!r}")
        except ValueError:
            tc.fail(f"invalid {ROUTE_PRIOR_HG}: {val!r}")


class TestProfileNormalizationAndBackwardCompat(unittest.TestCase):
    def test_normalize_profile_aliases_and_errors(self) -> None:
        self.assertEqual(configure.normalize_profile("high-precision"), "high-precision")
        self.assertEqual(configure.normalize_profile("precision"), "high-precision")
        self.assertEqual(configure.normalize_profile("  Precision\t"), "high-precision")
        self.assertEqual(configure.normalize_profile("balanced"), "balanced")
        self.assertEqual(configure.normalize_profile("  BALANCED  "), "balanced")
        self.assertEqual(configure.normalize_profile("high-speed"), "high-speed")
        self.assertEqual(configure.normalize_profile("speed"), "high-speed")
        self.assertEqual(configure.normalize_profile("  High-Speed\n"), "high-speed")
        self.assertIsNone(configure.normalize_profile(None))
        self.assertIsNone(configure.normalize_profile(""))
        self.assertIsNone(configure.normalize_profile("   "))
        for bad in ("turbo", "ultra", "auto", "fast"):
            with self.assertRaises(ValueError):
                configure.normalize_profile(bad)

    def test_profile_none_is_backward_compatible(self) -> None:
        cfg = _base_cfg()
        before_args = list(cfg["args"])
        decision = configure.compute_config(
            model_id="qwen3.8-flash-next-iq3_xxs",
            ram_mib=65536,
            platform_name="linux",
        )
        self.assertNotIn("tuning_profile", decision)
        self.assertNotIn("HG_QASPLIT_SMIN", decision["env"])
        self.assertNotIn("HG_COALESCE_DEFER", decision["env"])
        self.assertNotIn("HG_POOL_AUTO_TASKS", decision["env"])

        configure.apply_to_config_dict(
            cfg,
            ram_mib=65536,
            platform_name="linux",
            profile=None,
            vision_mode="off",
        )
        self.assertNotIn("tuning_profile", cfg)
        self.assertEqual(cfg["args"], before_args)
        for flag in ("--kv", "--gdn-state", "--specpilot", "--draft-conf", "--pcie-frac", "--residency-epoch", "--prefix-cache-tokens"):
            self.assertNotIn(flag, cfg["args"])
        for key in ("HG_QASPLIT_SMIN", "HG_COALESCE_DEFER", "HG_POOL_AUTO_TASKS"):
            self.assertNotIn(key, cfg["env"])

        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "hydragen.json"
            raw = _base_cfg()
            p.write_text(json.dumps(raw, indent=2), encoding="utf-8")
            res = configure.update_config_file(p, ram_mib=65536, platform_name="linux", profile=None, vision_mode="off")
            self.assertNotIn("tuning_profile", res)
            disk = json.loads(p.read_text(encoding="utf-8"))
            self.assertNotIn("tuning_profile", disk)
            self.assertNotIn("--kv", disk["args"])
            self.assertNotIn("--gdn-state", disk["args"])
            self.assertNotIn("HG_QASPLIT_SMIN", disk["env"])


class TestStructuralProfileBoundaryMatrix(unittest.TestCase):
    def test_high_precision_matrix_and_strip_auto(self) -> None:
        for plat in ("linux", "windows"):
            for vram_mib in (12288, 24576):
                for display_active in (False, True):
                    cfg = _base_cfg(
                        extra_args=[
                            "--drafter", "hybrid",
                            "--specpilot", "auto",
                            "--pcie-frac", "auto",
                            "--residency-epoch", "auto",
                            "--residency-swaps", "auto",
                            "--prefix-cache-tokens", "auto",
                        ],
                        extra_env={
                            "HG_QASPLIT_SMIN": "auto",
                            "HG_COALESCE_DEFER": "auto",
                            "HG_POOL_AUTO_TASKS": "auto",
                            "HG_SPECPILOT": "auto",
                        },
                    )
                    configure.apply_to_config_dict(
                        cfg,
                        ram_mib=65536,
                        platform_name=plat,
                        profile="high-precision",
                        vram_mib=vram_mib,
                        display_active=display_active,
                        cpu_threads=32,
                        lock_mem_ok=True,
                        vision_mode="off",
                    )
                    self.assertEqual(cfg["tuning_profile"], "high-precision")
                    self.assertEqual(_arg_value(cfg["args"], "--kv"), "int8")
                    self.assertEqual(_arg_value(cfg["args"], "--gdn-state"), "bf16")
                    exp_res = str(configure.compute_vram_reserve_mib(vram_mib, display_active=display_active, platform_name=plat))
                    self.assertEqual(_arg_value(cfg["args"], "--vram-reserve-mib"), exp_res)
                    self.assertEqual(_arg_value(cfg["args"], "--drafter"), "hybrid")
                    self.assertEqual(_arg_value(cfg["args"], "--draft-conf"), "0.25")
                    for fl in ("--specpilot", "--pcie-frac", "--residency-epoch", "--residency-swaps", "--prefix-cache-tokens"):
                        self.assertIsNone(_arg_value(cfg["args"], fl), f"{fl} should be stripped in high-precision")
                    for k in ("HG_QASPLIT_SMIN", "HG_COALESCE_DEFER", "HG_POOL_AUTO_TASKS", "HG_SPECPILOT"):
                        self.assertNotIn(k, cfg["env"], f"{k} should be stripped in high-precision")
                    _assert_no_route_prior_drift(self, cfg)

    def test_high_precision_without_drafter_does_not_inject_drafter(self) -> None:
        cfg = _base_cfg()
        configure.apply_to_config_dict(
            cfg,
            ram_mib=65536,
            platform_name="linux",
            profile="high-precision",
            vram_mib=12288,
            cpu_threads=12,
            lock_mem_ok=True,
            vision_mode="off",
        )
        self.assertIsNone(_arg_value(cfg["args"], "--drafter"))
        self.assertIsNone(_arg_value(cfg["args"], "--draft-conf"))

    def test_balanced_matrix_vram_and_cpu_threads_gates(self) -> None:
        for vram_mib, expected_kv in ((12288, "k8v4"), (24576, "int8")):
            for cpu_threads, expect_pool_auto in ((12, False), (24, True), (32, True)):
                cfg = _base_cfg()
                configure.apply_to_config_dict(
                    cfg,
                    ram_mib=65536,
                    platform_name="windows",
                    profile="balanced",
                    vram_mib=vram_mib,
                    display_active=False,
                    cpu_threads=cpu_threads,
                    lock_mem_ok=True,
                    vision_mode="off",
                )
                self.assertEqual(cfg["tuning_profile"], "balanced")
                self.assertEqual(_arg_value(cfg["args"], "--kv"), expected_kv)
                self.assertEqual(_arg_value(cfg["args"], "--gdn-state"), "bf16")
                if vram_mib == 12288:
                    self.assertEqual(_arg_value(cfg["args"], "--vram-reserve-mib"), "640")
                else:
                    self.assertEqual(_arg_value(cfg["args"], "--vram-reserve-mib"), "512")
                self.assertEqual(_arg_value(cfg["args"], "--drafter"), "hybrid")
                self.assertEqual(_arg_value(cfg["args"], "--draft-conf"), "auto")
                self.assertEqual(_arg_value(cfg["args"], "--specpilot"), "auto")
                self.assertEqual(_arg_value(cfg["args"], "--pcie-frac"), "auto")
                self.assertEqual(_arg_value(cfg["args"], "--residency-epoch"), "auto")
                self.assertEqual(_arg_value(cfg["args"], "--prefix-cache-tokens"), "auto")
                self.assertEqual(cfg["env"].get("HG_QASPLIT_SMIN"), "auto")
                self.assertEqual(cfg["env"].get("HG_COALESCE_DEFER"), "auto")
                if expect_pool_auto:
                    self.assertEqual(cfg["env"].get("HG_POOL_AUTO_TASKS"), "auto")
                else:
                    self.assertNotIn("HG_POOL_AUTO_TASKS", cfg["env"])
                _assert_no_route_prior_drift(self, cfg)

    def test_balanced_respects_explicit_drafter_none(self) -> None:
        cfg = _base_cfg(extra_args=["--drafter", "none"])
        configure.apply_to_config_dict(
            cfg,
            ram_mib=65536,
            platform_name="linux",
            profile="balanced",
            vram_mib=12288,
            cpu_threads=12,
            lock_mem_ok=True,
            vision_mode="off",
        )
        self.assertEqual(_arg_value(cfg["args"], "--drafter"), "none")
        self.assertIsNone(_arg_value(cfg["args"], "--draft-conf"))
        self.assertIsNone(_arg_value(cfg["args"], "--specpilot"))
        self.assertEqual(_arg_value(cfg["args"], "--pcie-frac"), "auto")

    def test_high_speed_matrix_and_direct_dma_arena(self) -> None:
        # 100B default shard_mib=57344 -> direct-DMA arena requires ram_mib >= 69632.
        cfg_win = _base_cfg()
        configure.apply_to_config_dict(
            cfg_win,
            ram_mib=131072,
            platform_name="windows",
            profile="high-speed",
            vram_mib=24576,
            display_active=True,
            cpu_threads=24,
            lock_mem_ok=True,
            vision_mode="off",
        )
        self.assertEqual(_arg_value(cfg_win["args"], "--kv"), "q4")
        self.assertEqual(_arg_value(cfg_win["args"], "--gdn-state"), "bf16")
        self.assertEqual(_arg_value(cfg_win["args"], "--spec"), "6")
        self.assertEqual(_arg_value(cfg_win["args"], "--vram-reserve-mib"), "1024")
        self.assertEqual(cfg_win["env"].get("HG_ARENA_PIN_GIB"), "0")
        self.assertNotIn("HG_HOST_EXPERT_MODE", cfg_win["env"])
        self.assertNotIn("HG_HOST_EXPERT_PIN_MIB", cfg_win["env"])
        self.assertEqual(cfg_win["env"].get("HG_POOL_AUTO_TASKS"), "auto")
        _assert_no_route_prior_drift(self, cfg_win)

        cfg_lin = _base_cfg()
        configure.apply_to_config_dict(
            cfg_lin,
            ram_mib=131072,
            platform_name="linux",
            profile="high-speed",
            vram_mib=24576,
            display_active=False,
            cpu_threads=12,
            lock_mem_ok=True,
            vision_mode="off",
        )
        self.assertEqual(_arg_value(cfg_lin["args"], "--vram-reserve-mib"), "512")
        self.assertNotIn("HG_HOST_EXPERT_MODE", cfg_lin["env"])
        self.assertNotIn("HG_HOST_EXPERT_PIN_MIB", cfg_lin["env"])
        self.assertEqual(cfg_lin["env"].get("HG_ARENA_PIN_GIB"), "0")
        self.assertNotIn("HG_POOL_AUTO_TASKS", cfg_lin["env"])

        cfg_no_draft = _base_cfg(extra_args=["--drafter", "none"])
        configure.apply_to_config_dict(
            cfg_no_draft,
            ram_mib=32768,
            platform_name="linux",
            profile="high-speed",
            vram_mib=12288,
            display_active=False,
            cpu_threads=12,
            lock_mem_ok=True,
            vision_mode="off",
        )
        self.assertEqual(_arg_value(cfg_no_draft["args"], "--drafter"), "none")
        self.assertIsNone(_arg_value(cfg_no_draft["args"], "--spec"))
        self.assertEqual(_arg_value(cfg_no_draft["args"], "--vram-reserve-mib"), "512")

    def test_capability_gating_lock_mem_ok(self) -> None:
        for prof in ("high-precision", "balanced", "high-speed"):
            cfg_lin = _base_cfg()
            configure.apply_to_config_dict(
                cfg_lin,
                ram_mib=65536,
                platform_name="linux",
                profile=prof,
                vram_mib=12288,
                cpu_threads=24,
                lock_mem_ok=False,
                vision_mode="off",
            )
            self.assertEqual(cfg_lin["env"].get("HG_HOST_EXPERT_MODE"), "mmap")
            self.assertNotIn("HG_HOST_EXPERT_PIN_MIB", cfg_lin["env"])

        for prof in ("balanced", "high-speed"):
            cfg_ok = _base_cfg()
            configure.apply_to_config_dict(
                cfg_ok,
                ram_mib=131072,
                platform_name="windows",
                profile=prof,
                vram_mib=24576,
                cpu_threads=24,
                lock_mem_ok=True,
                vision_mode="off",
            )
            self.assertEqual(cfg_ok["env"].get("HG_ARENA_PIN_GIB"), "0")

            cfg_locked = _base_cfg()
            configure.apply_to_config_dict(
                cfg_locked,
                ram_mib=131072,
                platform_name="windows",
                profile=prof,
                vram_mib=24576,
                cpu_threads=24,
                lock_mem_ok=False,
                vision_mode="off",
            )
            self.assertEqual(cfg_locked["env"].get("HG_ARENA_PIN_GIB"), "16")

    def test_preservation_overrides_reversibility_and_idempotency(self) -> None:
        preserved_args = [
            "--pack", "models/pack-a",
            "--native", "models/native-a",
            "--ple-gguf", "models/ple.gguf",
            "--gguf", "models/model.gguf",
            "--expert-profile", "engine/data/expert-profile.bin",
            "--max-context", "65536",
            "--batch", "32",
            "--prefill-chunk", "1024",
            "--park", "models/park",
            "--park-budget", "17179869184",
            "--lora", "models/adapter.gguf",
            "--draft-model", "models/draft.gguf",
        ]
        cfg = {
            "model_name": "qwen3.8-flash-next-iq3_xxs",
            "args": list(preserved_args) + ["--vision"],
            "env": {},
        }
        configure.apply_to_config_dict(
            cfg,
            ram_mib=65536,
            platform_name="linux",
            profile="high-speed",
            vram_mib=12288,
            cpu_threads=24,
            lock_mem_ok=False,
            host_expert_mode="hybrid",
            specpilot=True,
            vision_mode="off",
        )
        # Explicit overrides win over profile defaults.
        self.assertEqual(cfg["env"].get("HG_HOST_EXPERT_MODE"), "hybrid")
        self.assertEqual(cfg["env"].get("HG_SPECPILOT"), "1")
        # All preserved flags appear exactly once.
        for fl in (
            "--pack", "--native", "--ple-gguf", "--gguf", "--expert-profile",
            "--max-context", "--batch", "--prefill-chunk", "--park",
            "--park-budget", "--lora", "--draft-model",
        ):
            self.assertEqual(cfg["args"].count(fl), 1, f"{fl} count != 1")

        # Reversibility & idempotency via update_config_file.
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "hydragen.json"
            p.write_text(json.dumps(copy.deepcopy(_base_cfg()), indent=2), encoding="utf-8")

            r1 = configure.update_config_file(
                p, ram_mib=65536, platform_name="linux", profile="high-speed",
                vram_mib=12288, cpu_threads=24, lock_mem_ok=True, vision_mode="off",
            )
            self.assertTrue(r1["changed"])

            r2 = configure.update_config_file(
                p, ram_mib=65536, platform_name="linux", profile="high-precision",
                vram_mib=12288, cpu_threads=24, lock_mem_ok=True, vision_mode="off",
            )
            self.assertTrue(r2["changed"])
            d2 = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(_arg_value(d2["args"], "--kv"), "int8")
            self.assertNotIn("HG_QASPLIT_SMIN", d2["env"])

            r3 = configure.update_config_file(
                p, ram_mib=65536, platform_name="linux", profile="balanced",
                vram_mib=12288, cpu_threads=24, lock_mem_ok=True, vision_mode="off",
            )
            self.assertTrue(r3["changed"])
            d3 = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(_arg_value(d3["args"], "--kv"), "k8v4")
            self.assertEqual(d3["tuning_profile"], "balanced")

            r4 = configure.update_config_file(
                p, ram_mib=65536, platform_name="linux", profile="balanced",
                vram_mib=12288, cpu_threads=24, lock_mem_ok=True, vision_mode="off",
            )
            self.assertFalse(r4["changed"])

    def test_configure_cli_subprocess_dry_run_and_invalid_profile(self) -> None:
        cfg_py = str(TOOLS_DIR / "configure.py")
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "hydragen.json"
            orig = json.dumps(_base_cfg(), indent=2)
            p.write_text(orig, encoding="utf-8")

            dry = subprocess.run(
                [
                    sys.executable, cfg_py,
                    "--config", str(p),
                    "--profile", "balanced",
                    "--ram-mib", "65536",
                    "--vram-mib", "12288",
                    "--cpu-threads", "24",
                    "--lock-mem-ok", "1",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(dry.returncode, 0, dry.stderr)
            self.assertEqual(p.read_text(encoding="utf-8"), orig)

            apply_res = subprocess.run(
                [
                    sys.executable, cfg_py,
                    "--config", str(p),
                    "--profile", "high-speed",
                    "--ram-mib", "131072",
                    "--vram-mib", "24576",
                    "--cpu-threads", "24",
                    "--lock-mem-ok", "1",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(apply_res.returncode, 0, apply_res.stderr)
            updated = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(updated["tuning_profile"], "high-speed")
            self.assertEqual(_arg_value(updated["args"], "--kv"), "q4")

            bad = subprocess.run(
                [sys.executable, cfg_py, "--config", str(p), "--profile", "invalid"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad.returncode, 0)


class TestTuneupAndWrapperContracts(unittest.TestCase):
    def test_tuneup_sh_two_track_offline(self) -> None:
        raw = (REPO / "tuneup.sh").read_bytes()
        self.assertEqual(raw.count(b"\r"), 0, "tuneup.sh must be pure LF")
        ls_mode = subprocess.check_output(
            ["git", "ls-files", "-s", "tuneup.sh"],
            cwd=REPO,
            text=True,
            encoding="utf-8",
        ).strip()
        self.assertTrue(ls_mode.startswith("100755 "), f"tuneup.sh mode must be 100755, got {ls_mode!r}")

        bash = _find_bash()
        if not bash:
            self.skipTest("bash not available")

        chk = subprocess.run([bash, "-n", str(REPO / "tuneup.sh")], capture_output=True, text=True)
        self.assertEqual(chk.returncode, 0, chk.stderr)

        hlp = subprocess.run([bash, str(REPO / "tuneup.sh"), "--help"], capture_output=True, text=True)
        self.assertEqual(hlp.returncode, 0, hlp.stderr)

        for bad_args in (["--profile", "foo"], ["--os-tuneup", "bar"]):
            res = subprocess.run([bash, str(REPO / "tuneup.sh"), *bad_args], capture_output=True, text=True)
            self.assertEqual(res.returncode, 2, f"expected exit 2 for {bad_args}, got {res.returncode}: {res.stderr}")

        with tempfile.TemporaryDirectory() as td:
            cfg = pathlib.Path(td) / "hydragen.json"
            cfg.write_text(json.dumps(_base_cfg(), indent=2), encoding="utf-8")

            eng = subprocess.run(
                [bash, str(REPO / "tuneup.sh"), "--profile", "balanced", "--engine-only", "--config", str(cfg)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(eng.returncode, 0, eng.stderr + eng.stdout)
            self.assertEqual(json.loads(cfg.read_text(encoding="utf-8")).get("tuning_profile"), "balanced")

            before_print = cfg.read_text(encoding="utf-8")
            prn = subprocess.run(
                [bash, str(REPO / "tuneup.sh"), "--print-os-commands", "--config", str(cfg)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(prn.returncode, 0, prn.stderr + prn.stdout)
            self.assertEqual(cfg.read_text(encoding="utf-8"), before_print)

            skp = subprocess.run(
                [bash, str(REPO / "tuneup.sh"), "--os-only", "--os-tuneup", "skip", "--config", str(cfg)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(skp.returncode, 0, skp.stderr + skp.stdout)
            self.assertEqual(cfg.read_text(encoding="utf-8"), before_print)

            env_tty = os.environ.copy()
            env_tty["HYDRAGEN_ASSUME_TTY"] = "1"
            for stdin_data, expected_prof in (("2\nM\n", "balanced"), ("3\nS\n", "high-speed")):
                cfg.write_text(json.dumps(_base_cfg(), indent=2), encoding="utf-8")
                sim = subprocess.run(
                    [bash, str(REPO / "tuneup.sh"), "--config", str(cfg)],
                    input=stdin_data.encode("ascii"),
                    capture_output=True,
                    env=env_tty,
                )
                self.assertEqual(
                    sim.returncode, 0,
                    sim.stderr.decode("utf-8", errors="replace") + sim.stdout.decode("utf-8", errors="replace"),
                )
                self.assertEqual(json.loads(cfg.read_text(encoding="utf-8")).get("tuning_profile"), expected_prof)

    def test_tuneup_ps1_two_track_offline(self) -> None:
        if os.name != "nt":
            self.skipTest("PowerShell runtime tests run on Windows")
        pwsh = _find_powershell()
        if not pwsh:
            self.skipTest("powershell not available")

        for rel in ("tuneup.ps1", "install.ps1", "update.ps1"):
            ps1_path = str(REPO / rel).replace("'", "''")
            ast_cmd = (
                f"$errors = $null; "
                f"[void][System.Management.Automation.Language.Parser]::ParseFile('{ps1_path}', [ref]$null, [ref]$errors); "
                f"if ($errors -and $errors.Count -gt 0) {{ $errors | ForEach-Object {{ Write-Error $_.ToString() }}; exit 1 }}; "
                f"Write-Output 'AST_OK'"
            )
            ast_res = subprocess.run([pwsh, "-NoProfile", "-Command", ast_cmd], capture_output=True, text=True)
            self.assertEqual(ast_res.returncode, 0, f"{rel} AST failed: {ast_res.stderr}")
            self.assertIn("AST_OK", ast_res.stdout)

        tuneup_ps1 = str(REPO / "tuneup.ps1")
        for bad_args in (["-Profile", "foo"], ["-OsTuneup", "bar"]):
            res = subprocess.run(
                [pwsh, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", tuneup_ps1, *bad_args],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 2, f"expected exit 2 for {bad_args}, got {res.returncode}: {res.stderr}")

        with tempfile.TemporaryDirectory() as td:
            cfg = pathlib.Path(td) / "hydragen.json"
            cfg.write_text(json.dumps(_base_cfg(), indent=2), encoding="utf-8")

            eng = subprocess.run(
                [
                    pwsh, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", tuneup_ps1,
                    "-Profile", "balanced", "-EngineOnly", "-Config", str(cfg),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(eng.returncode, 0, eng.stderr + eng.stdout)
            self.assertEqual(json.loads(cfg.read_text(encoding="utf-8")).get("tuning_profile"), "balanced")

            before_print = cfg.read_text(encoding="utf-8")
            prn = subprocess.run(
                [
                    pwsh, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", tuneup_ps1,
                    "-PrintOsCommands", "-Config", str(cfg),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(prn.returncode, 0, prn.stderr + prn.stdout)
            self.assertEqual(cfg.read_text(encoding="utf-8"), before_print)

            skp = subprocess.run(
                [
                    pwsh, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", tuneup_ps1,
                    "-OsOnly", "-OsTuneup", "skip", "-Config", str(cfg),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(skp.returncode, 0, skp.stderr + skp.stdout)
            self.assertEqual(cfg.read_text(encoding="utf-8"), before_print)

            env_tty = os.environ.copy()
            env_tty["HYDRAGEN_ASSUME_TTY"] = "1"
            for stdin_data, expected_prof in (("2\nM\n", "balanced"), ("3\nS\n", "high-speed")):
                cfg.write_text(json.dumps(_base_cfg(), indent=2), encoding="utf-8")
                sim = subprocess.run(
                    [
                        pwsh, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", tuneup_ps1,
                        "-Config", str(cfg),
                    ],
                    input=stdin_data,
                    capture_output=True,
                    text=True,
                    env=env_tty,
                )
                self.assertEqual(sim.returncode, 0, sim.stderr + sim.stdout)
                self.assertEqual(json.loads(cfg.read_text(encoding="utf-8")).get("tuning_profile"), expected_prof)

    def test_install_and_update_forwarding_and_pins(self) -> None:
        bash = _find_bash()
        for rel in ("install.sh", "update.sh"):
            raw = (REPO / rel).read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"{rel} must be pure LF")
            txt = raw.decode("utf-8")
            self.assertIn("--profile", txt)
            self.assertIn("--os-tuneup", txt)
            self.assertIn("[Y/n]", txt)
            # Interactive branch must NOT force --yes into tuneup.sh.
            extra_var = "TUNEUP_EXTRA" if rel == "install.sh" else "tuneup_extra"
            self.assertIn(f'"$REPO_DIR/tuneup.sh" --config "$CONFIG_PATH" ${{{extra_var}[@]+"${{{extra_var}[@]}}"}}', txt)
            if bash:
                chk = subprocess.run([bash, "-n", str(REPO / rel)], capture_output=True, text=True)
                self.assertEqual(chk.returncode, 0, f"bash -n {rel} failed: {chk.stderr}")
                for bad_args in (["--profile", "foo"], ["--os-tuneup", "bar"]):
                    res = subprocess.run([bash, str(REPO / rel), *bad_args], capture_output=True, text=True)
                    self.assertEqual(res.returncode, 2, f"{rel} {bad_args} expected exit 2, got {res.returncode}")

        upd_sh = _read_text("update.sh")
        self.assertEqual(upd_sh.splitlines()[-1], 'main "$@"; exit $?')

        pwsh = _find_powershell() if os.name == "nt" else None
        for rel in ("install.ps1", "update.ps1"):
            txt = _read_text(rel)
            self.assertIn("$Profile", txt)
            self.assertIn("$OsTuneup", txt)
            self.assertIn("[Y/n]", txt)
            # Interactive branch must NOT force -Yes into tuneup.ps1.
            cfg_var = "$ConfigPath" if rel == "install.ps1" else "$CfgPath"
            self.assertIn(f"& $tuneupScript -Config {cfg_var} @tuneupExtra", txt)
            if pwsh:
                for bad_args in (["-Profile", "foo"], ["-OsTuneup", "bar"]):
                    res = subprocess.run(
                        [pwsh, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO / rel), *bad_args],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(res.returncode, 2, f"{rel} {bad_args} expected exit 2, got {res.returncode}")


class TestFenceHygieneAndReportMarkers(unittest.TestCase):
    def test_exact_9_file_fence_and_zero_cpp_edits(self) -> None:
        self.assertEqual(len(M19B_FILES), 9, f"M19B_FILES must have length 9, got {len(M19B_FILES)}")
        for rel in M19B_FILES:
            self.assertTrue((REPO / rel).exists(), f"missing fenced file: {rel}")
            for ext in (".cpp", ".hpp", ".cu", ".c", ".h"):
                self.assertFalse(rel.endswith(ext), f"C++/CUDA edit forbidden in M19-2: {rel}")

        branch = subprocess.check_output(
            ["git", "branch", "--show-current"],
            cwd=REPO,
            text=True,
            encoding="utf-8",
        ).strip().lower()
        if "m19b" in branch:
            out = subprocess.check_output(
                ["git", "diff", "--name-only", f"{M19B_BASE_COMMIT}..HEAD"],
                cwd=REPO,
                text=True,
                encoding="utf-8",
            )
            changed = [ln.strip() for ln in out.splitlines() if ln.strip()]
            for rel in changed:
                self.assertIn(rel, M19B_FILES, f"unexpected file outside 9-file fence: {rel}")

        serve_src = _read_text("engine/src/hydragen/hydragen_serve.cpp")
        self.assertIn('#define HYDRAGEN_VERSION "0.4.4"', serve_src)

    def test_pure_ascii_no_cjk_no_banned_tokens_and_report_markers(self) -> None:
        cjk_re = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")
        banned_tokens = tuple(
            "".join(parts)
            for parts in (
                ("ms", "-01"),
                ("model", "server"),
                ("baz", "zite"),
                ("chung", ".lan"),
                ("192.", "168."),
                ("C:", "\\"),
                (":80", "80"),
                ("/ho", "me/"),
                ("/var/", "tmp"),
                ("STRATA_ROUTE_", "PRIOR"),
                ("HG_PARK_", "COW"),
                ("STRATA_IDX_", "POOL_F16"),
                ("Qwen", "3.6"),
            )
        )
        for rel in M19B_NEW_FILES:
            raw = (REPO / rel).read_bytes()
            non_ascii = [b for b in raw if b >= 0x80]
            self.assertEqual(len(non_ascii), 0, f"{rel} must be 100% pure ASCII")
            txt = raw.decode("ascii")
            self.assertIsNone(cjk_re.search(txt), f"CJK found in {rel}")
            for tok in banned_tokens:
                self.assertNotIn(tok, txt, f"banned token found in {rel}: {tok}")

        diff_out = subprocess.check_output(
            ["git", "diff", "-U0", M19B_BASE_COMMIT, "--", *M19B_FILES],
            cwd=REPO,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        added_lines = [
            ln[1:]
            for ln in diff_out.splitlines()
            if ln.startswith("+") and not ln.startswith("+++")
        ]
        for ln in added_lines:
            self.assertIsNone(cjk_re.search(ln), f"CJK found in M19-2 diff: {ln!r}")
            for tok in banned_tokens:
                self.assertNotIn(tok, ln, f"banned token found in M19-2 diff ({tok}): {ln!r}")

        report = _read_text("docs/reports/report-m19b-profiles-and-tuneup.md")
        for marker in (
            "M19-2",
            "high-precision",
            "balanced",
            "high-speed",
            "tuneup.sh",
            "tuneup.ps1",
            "Stage 2.1",
            "Stage 2.2",
            "PENDING",
            "Qwen3.8-Flash-Next",
        ):
            self.assertIn(marker, report, f"missing report marker: {marker}")


if __name__ == "__main__":
    unittest.main()
