"""v0.3.3 installer model-preset gate.

Companion to test_hydragen_install_update_v022.py, which keeps the v0.2.2 structural assertions
untouched. This module covers what v0.3.3 adds to the HydraGen install path: canonical preset
resolution in install.sh and install.ps1, the pack-layout vs direct-GGUF split between the
Qwen3.8-Flash-Next and Qwen4-35B-A3B families, legacy tier aliases that still resolve while naming
the canonical preset they landed on, custom --gguf passthrough, --expert-profile staying scoped to
the artifact it was cut for, the drafting default in generated configs and shipped templates, and
the severance assertion that nothing a HydraGen user is pointed at routes through the inherited
Strata setup tree (that tree stays in the repo on owner hold - docs/UPSTREAM_DELTA.md section 4).

Everything runs offline: the installers are exercised in --DryRun mode with the hardware probe
overridden, so no GPU, package install or model download happens.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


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
    # Git-Bash/MSYS rewrites POSIX-looking argument values (a --gguf of "/data/x.gguf" arrives as
    # "C:/Program Files/Git/data/x.gguf"), which would make the passthrough assertions lie.
    "MSYS_NO_PATHCONV": "1",
    "MSYS2_ARG_CONV_EXCL": "*",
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

    def test_a_foreign_family_dflash2_pack_is_never_attached(self):
        """A Flash-Next .pack sitting in <model-dir>/dflash2/ must not be picked up by a Qwen4 install.

        The Linux RTX 3080 Ti 12 GB test host has exactly this layout. Attaching the wrong trunk's pack flips --drafter auto to
        hybrid and hard-fails the DF2P geometry check at boot.
        """
        tmp = Path(tempfile.mkdtemp(prefix="hg-dflash2-"))
        # install.sh runs under Git Bash, so hand it the POSIX form of the temp dir.
        msys = re.sub(r"^([A-Za-z]):", lambda m: "/" + m.group(1).lower(), str(tmp).replace("\\", "/"))
        try:
            (tmp / "dflash2").mkdir()
            (tmp / "dflash2" / "qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack").write_bytes(b"DF2P")
            for preset in ("qwen4-35b-a3b-ud-iq3_xxs", "qwen4-35b-a3b-ud-q4_k_xl"):
                r = self._bash(["--dry-run", "--model", preset, "--model-dir", msys])
                self.assertEqual(r.returncode, 0, f"{preset}: {r.stdout}\n{r.stderr}")
                args = _extract_json_block(r.stdout)["args"]
                self.assertNotIn("--draft-model", args, f"{preset} attached a foreign-family pack")
                self.assertEqual(_arg_value(args, "--drafter"), "auto", f"{preset}: auto must stay auto")
            # Positive control: discovery still works when the pack names the right family.
            (tmp / "dflash2" / "qwen4-35b-a3b-dflash2.pack").write_bytes(b"DF2P")
            r = self._bash(["--dry-run", "--model", "qwen4-35b-a3b-ud-iq3_xxs", "--model-dir", msys])
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            args = _extract_json_block(r.stdout)["args"]
            self.assertTrue(str(_arg_value(args, "--draft-model")).endswith("qwen4-35b-a3b-dflash2.pack"), args)
            self.assertEqual(_arg_value(args, "--drafter"), "hybrid")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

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
                  "docs/AGENT_INSTALL.md", "docs/MODELS.md", "docs/TUNING.md", "docs/ARCHITECTURE.md")]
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

class AgentInstallPlaybookTests(unittest.TestCase):
    """docs/AGENT_INSTALL.md: the AI-agent runbook the README links to must exist and cover the gates.

    The severance test above already asserts the doc contains none of the INHERITED_WRAPPERS literal
    invocation forms; this test keeps the playbook honest about what it must name: the four canonical
    presets, both dry-run flag spellings, the health/model endpoints, and the per-artifact
    --expert-profile guardrail.
    """

    CANONICAL_PRESETS = ("qwen3.8-flash-next-iq3_xxs", "qwen3.8-flash-next-iq3_s",
                         "qwen4-35b-a3b-ud-iq3_xxs", "qwen4-35b-a3b-ud-q4_k_xl")

    def test_agent_install_doc_and_readme_prompt(self):
        doc_path = REPO_ROOT / "docs" / "AGENT_INSTALL.md"
        self.assertTrue(doc_path.is_file(), "docs/AGENT_INSTALL.md must exist")
        doc = doc_path.read_text(encoding="utf-8")
        for preset in self.CANONICAL_PRESETS:
            self.assertIn(preset, doc, f"AGENT_INSTALL.md must name the {preset} preset")
        for token in ("--dry-run", "-DryRun", "/health", "/v1/models", "--expert-profile"):
            self.assertIn(token, doc, f"AGENT_INSTALL.md must mention {token!r}")
        # Stage B (v0.3.3): the doc must describe the drafting posture that actually ships - the
        # hybrid pairing of the GGUF's embedded MTP block with ngram, and the residency switch -
        # and must not keep the pre-Stage-B ngram-only fallback sentence.
        for token in ("`mtp`", "`hybrid`", "HG_MTP_EXPERTS_VRAM", "20480 MiB"):
            self.assertIn(token, doc, f"AGENT_INSTALL.md must name {token!r} (Stage B drafting)")
        self.assertNotIn("zero-VRAM ngram leg", doc,
                         "AGENT_INSTALL.md still claims the pre-Stage-B ngram-only fallback")
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("docs/AGENT_INSTALL.md", readme, "README.md must link docs/AGENT_INSTALL.md")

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

    def test_templates_share_one_schema(self):
        """All four templates carry the same runtime keys; only pack templates add `tokenizer`."""
        base = None
        for name in self.NAMES:
            cfg = json.loads((REPO_ROOT / "configs" / name).read_text(encoding="utf-8"))
            keys = set(cfg) - {"args"}
            if base is None:
                base = keys - {"tokenizer"}
            self.assertEqual(keys - {"tokenizer"}, base, f"{name} drifted from the template schema")
            if "--pack" in cfg["args"]:
                self.assertIn("tokenizer", cfg, f"{name}: pack templates must name a tokenizer dir")
            else:
                self.assertNotIn("tokenizer", cfg, f"{name}: direct-GGUF templates read the embedded tokenizer")

    def test_pack_templates_keep_their_artifact_profile(self):
        for name in ("hydragen-12gb-iq3xxs.json", "hydragen-24gb-iq3s.json"):
            cfg = json.loads((REPO_ROOT / "configs" / name).read_text(encoding="utf-8"))
            args = cfg["args"]
            self.assertEqual(_arg_value(args, "--expert-profile"), "./engine/data/expert-profile.bin", name)
            self.assertIn("tokenizer", cfg, name)


if __name__ == "__main__":
    unittest.main()
