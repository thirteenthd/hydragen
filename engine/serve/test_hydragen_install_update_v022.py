"""v0.2.2 I1-I3 install.{sh,ps1}, update.{sh,ps1}, and configs/ unit tests (100% offline).

    python -m unittest serve.test_hydragen_install_update_v022 -v
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

BANNED_V002_TOKENS = (
    "HG_PARK_COW",
    "STRATA_IDX_POOL_F16",
    "terminal/requirements.txt",
    "prebuilt-1",
    "engine/build/hydragen",
    "--conversation-cache-mib",
    "--mtp",
    "STRATA_ROUTE_PRIOR",
)


def _find_bash() -> str | None:
    if os.name == "nt":
        git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        if git_bash.is_file():
            return str(git_bash)
    return shutil.which("bash")


def _find_powershell() -> str | None:
    return shutil.which("powershell") or shutil.which("pwsh")


def _extract_json_block(text: str) -> dict:
    start = text.index("{")
    end = text.rindex("}") + 1
    return json.loads(text[start:end])


class InstallUpdateStaticAndConfigsTests(unittest.TestCase):
    """Verify LF endings, .gitattributes, zero legacy v0.0.2 tokens, and valid configs/ templates."""

    def test_shell_scripts_lf_endings_and_gitattributes(self):
        gitattr = (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8")
        self.assertIn("*.sh text eol=lf", gitattr)
        for name in ("install.sh", "update.sh"):
            raw = (REPO_ROOT / name).read_bytes()
            self.assertNotIn(b"\r", raw, f"{name} must use pure LF line endings")

    def test_zero_banned_v002_tokens(self):
        files = [
            REPO_ROOT / "install.sh",
            REPO_ROOT / "install.ps1",
            REPO_ROOT / "update.sh",
            REPO_ROOT / "update.ps1",
            REPO_ROOT / "configs" / "hydragen-12gb-iq3xxs.json",
            REPO_ROOT / "configs" / "hydragen-24gb-iq3s.json",
        ]
        for path in files:
            text = path.read_text(encoding="utf-8")
            for tok in BANNED_V002_TOKENS:
                self.assertNotIn(tok, text, f"banned v0.0.2 token {tok!r} found in {path.name}")

    def test_configs_templates_valid_and_legacy_removed(self):
        cfg_dir = REPO_ROOT / "configs"
        for legacy in (
            "strata-iq3xxs-m25-0213-ctx131k.json",
            "strata-iq3s-m25-0213-ctx131k.json",
            "launch_phase2_m11d5cn24c.sh",
        ):
            self.assertFalse((cfg_dir / legacy).exists(), f"legacy file {legacy} should be removed")

        p12 = json.loads((cfg_dir / "hydragen-12gb-iq3xxs.json").read_text(encoding="utf-8"))
        p24 = json.loads((cfg_dir / "hydragen-24gb-iq3s.json").read_text(encoding="utf-8"))
        for cfg, expected_reserve, expected_model in (
            (p12, "1536", "qwen3.8-flash-next-iq3_xxs"),
            (p24, "512", "qwen3.8-flash-next-iq3_s"),
        ):
            self.assertEqual(cfg["exe"], "./build-release/hydragen_serve")
            self.assertEqual(cfg["model_name"], expected_model)
            self.assertEqual(cfg["aliases"], ["qwen3.8-flash-next", "hydragen", "default"])
            self.assertEqual(cfg["env"].get("CUDA_MODULE_LOADING"), "LAZY")
            args = cfg["args"]
            self.assertEqual(args[args.index("--batch") + 1], "auto")
            self.assertEqual(args[args.index("--max-context") + 1], "131072")
            self.assertEqual(args[args.index("--prefill-chunk") + 1], "7168")
            self.assertEqual(args[args.index("--vram-reserve-mib") + 1], expected_reserve)
            self.assertIn("--park", args)
            self.assertIn("--park-budget", args)

    def test_readme_documents_install_update_and_t16(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("./install.sh", readme)
        self.assertIn(".\\install.ps1", readme)
        self.assertIn("./update.sh", readme)
        self.assertIn(".\\update.ps1", readme)
        self.assertIn("-DSTRATA_WINDOW_MAX_T=16", readme)
        self.assertNotIn("still reference the archived `v0.0.2` binary", readme)


class BashScriptSyntaxAndDryRunTests(unittest.TestCase):
    """Validate install.sh and update.sh with bash -n and --dry-run across Profiles A / B / C."""

    def setUp(self):
        self.bash = _find_bash()
        if not self.bash:
            self.skipTest("bash not installed")

    def test_bash_syntax_check(self):
        for name in ("install.sh", "update.sh"):
            r = subprocess.run([self.bash, "-n", str(REPO_ROOT / name)], capture_output=True, text=True, timeout=15)
            self.assertEqual(r.returncode, 0, f"{name} syntax error:\n{r.stderr}")
        upd = (REPO_ROOT / "update.sh").read_text(encoding="utf-8")
        self.assertIn("main() {", upd)
        self.assertTrue(upd.rstrip().endswith('main "$@"; exit $?'), "update.sh must end with self-update guard")

    def test_install_sh_dry_run_profiles_a_b_c_and_service(self):
        # Profile A (12 GB VRAM, 64 GB RAM) + --lan + --install-service
        env_a = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="12288", HYDRAGEN_DETECT_CC="8.6", HYDRAGEN_DETECT_RAM_MIB="65536")
        r = subprocess.run(
            [self.bash, str(REPO_ROOT / "install.sh"), "--dry-run", "--lan", "--install-service"],
            capture_output=True, text=True, env=env_a, timeout=30,
        )
        self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
        self.assertIn("-DSTRATA_WINDOW_MAX_T=16", r.stdout)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86-real", r.stdout)
        self.assertIn("UnsetEnvironment=HYDRAGEN_V2_RES_VERIFY HG_RES_VERIFY STRATA_URL", r.stdout)
        cfg_a = _extract_json_block(r.stdout.split("Systemd user unit")[0])
        self.assertEqual(cfg_a["host"], "0.0.0.0")
        self.assertEqual(cfg_a["allowed_hosts"], ["*"])
        self.assertEqual(cfg_a["args"][cfg_a["args"].index("--vram-reserve-mib") + 1], "1536")
        self.assertNotIn("HG_HOST_EXPERT_MODE", cfg_a["env"])

        # Profile B (24 GB VRAM, CC 8.9, 64 GB RAM)
        env_b = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="24576", HYDRAGEN_DETECT_CC="8.9", HYDRAGEN_DETECT_RAM_MIB="65536")
        r = subprocess.run(
            [self.bash, str(REPO_ROOT / "install.sh"), "--dry-run", "--model", "IQ3_S"],
            capture_output=True, text=True, env=env_b, timeout=30,
        )
        self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=89-real", r.stdout)
        cfg_b = _extract_json_block(r.stdout)
        self.assertEqual(cfg_b["model_name"], "qwen3.8-flash-next-iq3_s")
        self.assertEqual(cfg_b["args"][cfg_b["args"].index("--vram-reserve-mib") + 1], "512")

        # Profile C (12 GB VRAM, 32 GB RAM -> hybrid host experts, pin = 16384 MiB)
        env_c = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="12288", HYDRAGEN_DETECT_CC="12.0", HYDRAGEN_DETECT_RAM_MIB="32768")
        r = subprocess.run(
            [self.bash, str(REPO_ROOT / "install.sh"), "--dry-run"],
            capture_output=True, text=True, env=env_c, timeout=30,
        )
        self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=120-real", r.stdout)
        cfg_c = _extract_json_block(r.stdout)
        self.assertEqual(cfg_c["env"]["HG_HOST_EXPERT_MODE"], "hybrid")
        self.assertEqual(cfg_c["env"]["HG_HOST_EXPERT_PIN_MIB"], "16384")

    def test_update_sh_dry_run(self):
        # Run against a clean temporary git repo so dirty workspace files don't block the test
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            r_init = subprocess.run(
                [self.bash, "-c",
                 f'cd "{td}" && git init -q && git config user.email t@t && git config user.name t && '
                 'cp "$1" ./update.sh && chmod +x ./update.sh && git add update.sh && '
                 'git commit -q -m init && git tag v0.2.2 && '
                 'HYDRAGEN_UPDATE_SKIP_FETCH=1 ./update.sh --dry-run --tag v0.2.2',
                 "_", str(REPO_ROOT / "update.sh")],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(r_init.returncode, 0, r_init.stdout + "\n" + r_init.stderr)
            self.assertIn("Target ref:   v0.2.2", r_init.stdout)
            self.assertIn("-DSTRATA_WINDOW_MAX_T=16", r_init.stdout)


class PowerShellAstAndDryRunTests(unittest.TestCase):
    """Validate install.ps1 and update.ps1 via PowerShell Parser AST and -DryRun."""

    def setUp(self):
        self.ps = _find_powershell()
        if not self.ps:
            self.skipTest("powershell not installed")

    def test_powershell_ast_zero_parse_errors(self):
        for name in ("install.ps1", "update.ps1"):
            path = str(REPO_ROOT / name)
            cmd = (
                "$t=$null; $e=$null; "
                f"[void][System.Management.Automation.Language.Parser]::ParseFile('{path}', [ref]$t, [ref]$e); "
                "if ($e.Count -gt 0) { $e | ForEach-Object { Write-Error $_.Message }; exit 1 }; "
                "Write-Output 'AST_OK'"
            )
            r = subprocess.run([self.ps, "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=20)
            self.assertEqual(r.returncode, 0, f"{name} AST parse failed:\n{r.stdout}\n{r.stderr}")
            self.assertIn("AST_OK", r.stdout)

    def test_install_ps1_dry_run_profiles_a_b_c(self):
        # Profile A (12 GB VRAM, 64 GB RAM) + -Lan
        env_a = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="12288", HYDRAGEN_DETECT_CC="8.6", HYDRAGEN_DETECT_RAM_MIB="65536")
        r = subprocess.run(
            [self.ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO_ROOT / "install.ps1"), "-DryRun", "-Lan"],
            capture_output=True, text=True, env=env_a, timeout=30,
        )
        self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
        self.assertIn("-DSTRATA_WINDOW_MAX_T=16", r.stdout)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86-real", r.stdout)
        cfg_a = _extract_json_block(r.stdout)
        self.assertEqual(cfg_a["host"], "0.0.0.0")
        self.assertEqual(cfg_a["allowed_hosts"], ["*"])
        self.assertEqual(cfg_a["args"][cfg_a["args"].index("--vram-reserve-mib") + 1], "1536")
        self.assertNotIn("HG_HOST_EXPERT_MODE", cfg_a["env"])

        # Profile B (24 GB VRAM, CC 8.9, 64 GB RAM)
        env_b = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="24576", HYDRAGEN_DETECT_CC="8.9", HYDRAGEN_DETECT_RAM_MIB="65536")
        r = subprocess.run(
            [self.ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO_ROOT / "install.ps1"), "-DryRun", "-Model", "IQ3_S"],
            capture_output=True, text=True, env=env_b, timeout=30,
        )
        self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=89-real", r.stdout)
        cfg_b = _extract_json_block(r.stdout)
        self.assertEqual(cfg_b["model_name"], "qwen3.8-flash-next-iq3_s")
        self.assertEqual(cfg_b["args"][cfg_b["args"].index("--vram-reserve-mib") + 1], "512")

        # Profile C (12 GB VRAM, 32 GB RAM -> hybrid pin 16384 MiB)
        env_c = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="12288", HYDRAGEN_DETECT_CC="9.0", HYDRAGEN_DETECT_RAM_MIB="32768")
        r = subprocess.run(
            [self.ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO_ROOT / "install.ps1"), "-DryRun"],
            capture_output=True, text=True, env=env_c, timeout=30,
        )
        self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=90-real", r.stdout)
        cfg_c = _extract_json_block(r.stdout)
        self.assertEqual(cfg_c["env"]["HG_HOST_EXPERT_MODE"], "hybrid")
        self.assertEqual(cfg_c["env"]["HG_HOST_EXPERT_PIN_MIB"], "16384")

    def test_update_ps1_dry_run(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "update.ps1"
            shutil.copy2(REPO_ROOT / "update.ps1", dst)
            subprocess.run(["git", "init", "-q"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.email", "t@t"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.name", "t"], cwd=td, check=True)
            subprocess.run(["git", "add", "update.ps1"], cwd=td, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=td, check=True)
            subprocess.run(["git", "tag", "v0.2.2"], cwd=td, check=True)
            r = subprocess.run(
                [self.ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(dst), "-DryRun", "-SkipFetch", "-Tag", "v0.2.2"],
                capture_output=True, text=True, cwd=td, timeout=30,
            )
            self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
            self.assertIn("Target ref:   v0.2.2", r.stdout)
            self.assertIn("-DSTRATA_WINDOW_MAX_T=16", r.stdout)


if __name__ == "__main__":
    unittest.main()
