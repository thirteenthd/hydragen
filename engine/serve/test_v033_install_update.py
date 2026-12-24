"""v0.3.3 install.{sh,ps1}, update.{sh,ps1} and configs/ gate (100% offline).

    python -m unittest serve.test_v033_install_update -v

Three groups: the v0.2.2 structural checks (LF/.gitattributes, banned tokens, bash -n, PowerShell AST,
Profile A/B/C dry runs, update dry runs); the v0.3.3 model-preset checks (canonical preset names, the
legacy IQ3_XXS/IQ3_S aliases, custom --gguf passthrough, the --drafter auto --spec 6 default, and the
pack-layout vs direct-GGUF split); and the legacy-severance checks that keep the HydraGen install
path off the inherited Strata setup tree.
"""
from __future__ import annotations

import json
import os
import re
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


def _arg_value(args, flag):
    """Value following `flag` in an args list, or None."""
    if flag in args and args.index(flag) + 1 < len(args):
        return args[args.index(flag) + 1]
    return None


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


# ------------------------------------------------------------------ v0.3.3 model presets
PACK_PRESETS = {
    "qwen3.8-flash-next-iq3_xxs": "qwen3.8-flash-next",
    "qwen3.8-flash-next-iq3_s": "qwen3.8-flash-next",
    "IQ3_XXS": "qwen3.8-flash-next",
    "IQ3_S": "qwen3.8-flash-next",
}
GGUF_PRESETS = {
    "qwen4-35b-a3b-ud-iq3_xxs": "qwen4-35b-a3b",
    "qwen4-35b-a3b-ud-q4_k_xl": "qwen4-35b-a3b",
}
DETECT_ENV = {
    "HYDRAGEN_DETECT_VRAM_MIB": "12288",
    "HYDRAGEN_DETECT_CC": "8.6",
    "HYDRAGEN_DETECT_RAM_MIB": "65536",
}
# The inherited Strata setup wrappers (kept on owner hold; see docs/UPSTREAM_DELTA.md section 4).
# Invocation forms only: prose may name them as history, the HydraGen install path may not.
INHERITED_WRAPPERS = ("engine/setup.sh", "engine\\setup.sh", "./setup.sh", "START-HERE", "SETUP.bat", "UPDATE.bat")


class InstallerPresetTests(unittest.TestCase):
    """install.sh / install.ps1 resolve the shipped presets and keep the two serving modes distinct."""

    def _env(self, extra=None):
        env = dict(os.environ, **DETECT_ENV)
        if extra:
            env.update(extra)
        return env

    def _bash(self, extra):
        bash = _find_bash()
        if not bash:
            self.skipTest("bash not installed")
        return subprocess.run([bash, "install.sh"] + extra, cwd=str(REPO_ROOT), capture_output=True,
                              text=True, env=self._env(), timeout=120)

    def _ps(self, extra):
        ps = _find_powershell()
        if not ps:
            self.skipTest("powershell not installed")
        return subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass",
                               "-File", str(REPO_ROOT / "install.ps1")] + extra,
                              cwd=str(REPO_ROOT), capture_output=True, text=True, env=self._env(), timeout=120)

    def _check_cfg(self, cfg, preset, family):
        args = cfg["args"]
        exe = cfg["exe"].replace("\\", "/")
        self.assertTrue(exe.endswith("/build-release/hydragen_serve") or
                        exe.endswith("/build-release/hydragen_serve.exe"), f"{preset}: unexpected exe {exe!r}")
        self.assertEqual(cfg["aliases"], [family, "hydragen", "default"], preset)
        self.assertEqual(_arg_value(args, "--batch"), "auto", preset)
        self.assertEqual(_arg_value(args, "--max-context"), "131072", preset)
        self.assertEqual(_arg_value(args, "--prefill-chunk"), "7168", preset)
        self.assertIn("--park", args, preset)
        self.assertEqual(_arg_value(args, "--drafter"), "auto", preset)
        self.assertEqual(_arg_value(args, "--spec"), "6", preset)
        self.assertEqual(cfg["env"].get("CUDA_MODULE_LOADING"), "LAZY", preset)
        if family == "qwen3.8-flash-next":
            for flag in ("--pack", "--native", "--ple-gguf", "--expert-profile"):
                self.assertIn(flag, args, f"{preset}: pack preset must carry {flag}")
            self.assertNotIn("--gguf", args, f"{preset}: pack preset must not carry --gguf")
            self.assertIn("tokenizer", cfg, f"{preset}: pack preset must declare tokenizer")
        else:
            self.assertIn("--gguf", args, f"{preset}: direct-GGUF preset must carry --gguf")
            for flag in ("--pack", "--native", "--ple-gguf", "--expert-profile"):
                self.assertNotIn(flag, args,
                                 f"{preset}: direct-GGUF preset must not carry {flag} "
                                 f"(read_expert_profile refuses a profile cut for another artifact)")
            self.assertNotIn("tokenizer", cfg, f"{preset}: the qwen4 tokenizer is read from the GGUF")
            self.assertIn(preset, cfg["model_name"], preset)

    def test_bash_presets(self):
        for preset, family in list(PACK_PRESETS.items()) + list(GGUF_PRESETS.items()):
            r = self._bash(["--dry-run", "--model", preset, "--model-dir", "/tmp/hg-presets"])
            self.assertEqual(r.returncode, 0, f"{preset}:\n{r.stdout}\n{r.stderr}")
            self.assertIn("-DSTRATA_WINDOW_MAX_T=16", r.stdout, preset)
            self._check_cfg(_extract_json_block(r.stdout), preset, family)

    def test_powershell_presets(self):
        for preset, family in list(PACK_PRESETS.items()) + list(GGUF_PRESETS.items()):
            r = self._ps(["-DryRun", "-Model", preset, "-ModelDir", "Z:\\hg-presets"])
            self.assertEqual(r.returncode, 0, f"{preset}:\n{r.stdout}\n{r.stderr}")
            self.assertIn("-DSTRATA_WINDOW_MAX_T=16", r.stdout, preset)
            self._check_cfg(_extract_json_block(r.stdout), preset, family)

    def test_custom_gguf_passthrough(self):
        r = self._bash(["--dry-run", "--gguf", "/data/x/Custom-00001-of-00002.gguf",
                        "--model", "qwen4-35b-a3b", "--model-dir", "/tmp/hg-presets"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        cfg = _extract_json_block(r.stdout)
        self.assertEqual(_arg_value(cfg["args"], "--gguf"), "/data/x/Custom-00001-of-00002.gguf")
        self.assertNotIn("--expert-profile", cfg["args"], "a custom GGUF must not inherit the Flash-Next profile")

    def test_legacy_alias_says_what_it_resolved_to(self):
        r = self._bash(["--dry-run", "--model", "IQ3_XXS", "--model-dir", "/tmp/hg-presets"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("compatibility alias for 'qwen3.8-flash-next-iq3_xxs'", r.stderr)
        r = self._bash(["--dry-run", "--model", "qwen3.8-flash-next-iq3_xxs", "--model-dir", "/tmp/hg-presets"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("compatibility alias", r.stderr)
        r = self._ps(["-DryRun", "-Model", "IQ3_S", "-ModelDir", "Z:\\hg-presets"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("compatibility alias for 'qwen3.8-flash-next-iq3_s'", r.stdout)

    def test_unknown_preset_rejected(self):
        r = self._bash(["--dry-run", "--model", "not-a-model"])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unknown --model", r.stderr)
        r = self._ps(["-DryRun", "-Model", "not-a-model"])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unknown -Model", r.stdout + r.stderr)

    def _check_plan(self, plan, repo, pack_expected):
        self.assertRegex(plan, r"\bhf download \S*" + re.escape(repo),
                         f"plan must invoke the huggingface CLI (uvx needs the hf package word): {plan}")
        self.assertNotIn("setup.sh", plan)
        if pack_expected:
            self.assertIn("iq_pack.py", plan)
        else:
            self.assertIn("no pack needed", plan)

    def test_fetch_plan_uses_native_tools(self):
        r = self._bash(["--dry-run", "--model", "IQ3_XXS", "--model-dir", "/tmp/hg-presets", "--download-models"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self._check_plan(r.stdout.split("Model fetch plan:")[1],
                         "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", True)
        r = self._bash(["--dry-run", "--model", "qwen4-35b-a3b-ud-q4_k_xl", "--model-dir", "/tmp/hg-presets",
                        "--download-models"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self._check_plan(r.stdout.split("Model fetch plan:")[1], "unsloth/Qwen4-35B-A3B-GGUF", False)
        r = self._ps(["-DryRun", "-Model", "IQ3_XXS", "-ModelDir", "Z:\\hg-presets", "-DownloadModels"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self._check_plan(r.stdout.split("Model fetch plan:")[1],
                         "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", True)


class LegacySetupSeveranceTests(unittest.TestCase):
    """The HydraGen install path never routes a user through the inherited Strata setup tree.

    The wrappers themselves stay in the tree on owner hold (docs/UPSTREAM_DELTA.md section 4);
    what this lane owns is that nothing a HydraGen user is pointed at invokes them.
    """

    def test_no_hydragen_install_surface_invokes_them(self):
        paths = [REPO_ROOT / rel for rel in
                 ("install.sh", "install.ps1", "update.sh", "update.ps1", "README.md",
                  "docs/MODELS.md", "docs/TUNING.md", "docs/ARCHITECTURE.md")]
        paths += sorted((REPO_ROOT / "configs").glob("*.json"))
        for path in paths:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for tok in INHERITED_WRAPPERS:
                self.assertNotIn(tok, text, f"{path.relative_to(REPO_ROOT)} routes to the inherited setup surface: {tok!r}")

    def test_fetch_plan_names_the_native_tools(self):
        for rel in ("install.sh", "install.ps1"):
            text = (REPO_ROOT / rel).read_text(encoding="utf-8", errors="replace")
            self.assertIn("hf download", text.replace("\\", "/").replace('" download', " download"))
            self.assertIn("iq_pack.py", text)

    def test_the_inherited_surface_is_documented(self):
        text = (REPO_ROOT / "docs" / "UPSTREAM_DELTA.md").read_text(encoding="utf-8")
        self.assertIn("Setup & Packaging Surface", text)
        for tok in ("engine/setup.py", "engine/packaging/", "engine/setup.sh", "engine/START-HERE.bat"):
            self.assertIn(tok, text, f"UPSTREAM_DELTA.md should name {tok!r}")


class ShippedTemplateTests(unittest.TestCase):
    """configs/ templates: the drafting posture on every one, and the direct-GGUF shape on Qwen4."""

    NAMES = ("hydragen-12gb-iq3xxs.json", "hydragen-24gb-iq3s.json", "hydragen-12gb-qwen4-iq3xxs.json",
             "hydragen-24gb-qwen4.json")

    def test_all_templates_carry_drafter_posture(self):
        for name in self.NAMES:
            cfg = json.loads((REPO_ROOT / "configs" / name).read_text(encoding="utf-8"))
            args = cfg["args"]
            self.assertEqual(cfg["exe"], "./build-release/hydragen_serve", name)
            self.assertEqual(_arg_value(args, "--drafter"), "auto", name)
            self.assertEqual(_arg_value(args, "--spec"), "6", name)
            self.assertEqual(_arg_value(args, "--batch"), "auto", name)
            self.assertEqual(_arg_value(args, "--max-context"), "131072", name)
            self.assertEqual(cfg["aliases"][-2:], ["hydragen", "default"], name)

    def test_qwen4_templates_are_direct_gguf(self):
        for name, tier, reserve in (("hydragen-12gb-qwen4-iq3xxs.json", "UD-IQ3_XXS", "1536"),
                                    ("hydragen-24gb-qwen4.json", "UD-Q4_K_XL", "512")):
            cfg = json.loads((REPO_ROOT / "configs" / name).read_text(encoding="utf-8"))
            args = cfg["args"]
            gguf = _arg_value(args, "--gguf")
            self.assertIsNotNone(gguf, name)
            self.assertTrue(gguf.endswith(f"Qwen4-35B-A3B-{tier}-00001-of-00002.gguf"), f"{name}: {gguf}")
            for flag in ("--pack", "--native", "--ple-gguf", "--expert-profile"):
                self.assertNotIn(flag, args, f"{name}: qwen4 template must not carry {flag}")
            self.assertNotIn("tokenizer", cfg, name)
            self.assertEqual(cfg["aliases"], ["qwen4-35b-a3b", "hydragen", "default"], name)
            self.assertEqual(_arg_value(args, "--vram-reserve-mib"), reserve, name)

    def test_pack_templates_keep_their_artifact_profile(self):
        for name in ("hydragen-12gb-iq3xxs.json", "hydragen-24gb-iq3s.json"):
            cfg = json.loads((REPO_ROOT / "configs" / name).read_text(encoding="utf-8"))
            args = cfg["args"]
            self.assertEqual(_arg_value(args, "--expert-profile"), "./engine/data/expert-profile.bin", name)
            self.assertIn("tokenizer", cfg, name)


if __name__ == "__main__":
    unittest.main()
