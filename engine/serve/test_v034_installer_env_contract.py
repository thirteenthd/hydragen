"""serve/test_v034_installer_env_contract.py - v0.3.4 C4.4: the installer <-> configure.py env-key contract.

What is proven offline, with no build, no install and no live service touched:

  * configure.py emits only HG_ARENA_PIN_GIB (the HydraGen name of the Windows arena pin);
  * the parse branch shipped in install.sh reads HG_ARENA_PIN_GIB first and still accepts the old
    STRATA_ARENA_PIN_GIB, in either line order, and the env map it renders carries the HydraGen name;
  * the same for the parse branch shipped in install.ps1.

Each test takes the parse branch and the env-map builder out of the shipped installer text and runs
them, unchanged, over a fixture configure.py output in both key spellings (the new one from a real
configure.py run, the old one written out here because configure.py no longer emits it).

    python -m unittest serve.test_v034_installer_env_contract
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "engine" / "tools"

from serve.test_v033_configure_and_prebuilt import _find_bash, _find_powershell, _posix_path  # noqa: E402

MODEL_100B = "qwen3.8-flash-next-iq3_xxs"
NEW_KEY = "HG_ARENA_PIN_GIB"
OLD_KEY = "STRATA_ARENA_PIN_GIB"

# A configure.py from before the rename emitted this spelling for the same knob.
LEGACY_FIXTURE = ["HG_HOST_EXPERT_MODE=hybrid", "HG_HOST_EXPERT_PIN_MIB=29327", f"{OLD_KEY}=16"]


def _configure_env_output(*args: str) -> list[str]:
    r = subprocess.run([sys.executable, str(TOOLS_DIR / "configure.py"), *args, "--format", "env"],
                       capture_output=True, text=True, check=True)
    return [line for line in r.stdout.splitlines() if line.strip()]


class ConfigurePyEmitterTests(unittest.TestCase):
    def test_configure_py_emits_only_the_hydra_gen_spelling(self):
        lines = _configure_env_output("--model", MODEL_100B, "--ram-mib", "130685", "--platform", "windows")
        self.assertIn(f"{NEW_KEY}=16", lines)
        self.assertNotIn(f"{OLD_KEY}=16", lines)
        self.assertFalse(any(OLD_KEY in line for line in lines), lines)
        # A dedicated Linux 100B host emits no host-expert line at all (C1), so an installer that
        # writes nothing is the correct outcome, not a dropped cap.
        self.assertEqual(_configure_env_output("--model", MODEL_100B, "--ram-mib", "62139", "--platform", "linux"), [])


class InstallShContractTests(unittest.TestCase):
    """Run install.sh's own parse branch and env-map builder over a fixture configure.py output."""

    @staticmethod
    def _shards():
        src = (REPO_ROOT / "install.sh").read_text(encoding="utf-8")
        arms = re.search(r'      case "\$k" in\n.*?\n      esac\n', src, re.S)
        builder = re.search(r'env_map = \{"CUDA_MODULE_LOADING": "LAZY"\}\n.*?env_map\["HG_ARENA_PIN_GIB"\] = arena_pin\n',
                            src, re.S)
        return src, arms.group(0) if arms else None, builder.group(0) if builder else None

    def test_env_map_builder_and_contract_comment(self):
        src, arms, builder = self._shards()
        self.assertIsNotNone(arms, 'install.sh: no `case "$k" in` parse branch found')
        self.assertIn(f'        {NEW_KEY}) ARENA_PIN_GIB="$v" ;;', arms)
        self.assertIn(f'        {OLD_KEY}) if [ -z "$ARENA_PIN_GIB" ]; then ARENA_PIN_GIB="$v"; fi ;;', arms)
        self.assertIsNotNone(builder, "install.sh: env-map builder does not write HG_ARENA_PIN_GIB")
        self.assertIn('env_map["HG_ARENA_PIN_GIB"] = arena_pin', builder)
        self.assertNotIn('env_map["STRATA_ARENA_PIN_GIB"]', builder)
        header = re.search(r'# -+ host policy \(configure\.py\)\n(?:#[^\n]*\n){1,12}', src)
        self.assertIsNotNone(header, "install.sh: host-policy contract comment not found")
        for key in (NEW_KEY, OLD_KEY):
            self.assertIn(key, header.group(0), key)

    def test_rendered_env_map_for_both_spellings(self):
        bash = _find_bash()
        if not bash:
            self.skipTest("no bash on PATH (Git Bash not installed)")
        _, arms, builder = self._shards()
        py = _posix_path(Path(sys.executable))

        cases = {
            "configure.py since v0.3.4": ["HG_HOST_EXPERT_MODE=hybrid", "HG_HOST_EXPERT_PIN_MIB=29327",
                                          f"{NEW_KEY}=16"],
            "configure.py before the rename": LEGACY_FIXTURE,
            "both spellings, old first": ["HG_HOST_EXPERT_MODE=hybrid", "HG_HOST_EXPERT_PIN_MIB=29327",
                                          f"{OLD_KEY}=8", f"{NEW_KEY}=16"],
            "both spellings, new first": ["HG_HOST_EXPERT_MODE=hybrid", "HG_HOST_EXPERT_PIN_MIB=29327",
                                          f"{NEW_KEY}=16", f"{OLD_KEY}=8"],
            "dedicated Linux 100B host (C1)": [],
        }
        expected = {
            "configure.py since v0.3.4": {"CUDA_MODULE_LOADING": "LAZY", "HG_HOST_EXPERT_MODE": "hybrid",
                                          "HG_HOST_EXPERT_PIN_MIB": "29327", "HG_ARENA_PIN_GIB": "16"},
            "configure.py before the rename": {"CUDA_MODULE_LOADING": "LAZY", "HG_HOST_EXPERT_MODE": "hybrid",
                                               "HG_HOST_EXPERT_PIN_MIB": "29327", "HG_ARENA_PIN_GIB": "16"},
            "both spellings, old first": {"CUDA_MODULE_LOADING": "LAZY", "HG_HOST_EXPERT_MODE": "hybrid",
                                          "HG_HOST_EXPERT_PIN_MIB": "29327", "HG_ARENA_PIN_GIB": "16"},
            "both spellings, new first": {"CUDA_MODULE_LOADING": "LAZY", "HG_HOST_EXPERT_MODE": "hybrid",
                                          "HG_HOST_EXPERT_PIN_MIB": "29327", "HG_ARENA_PIN_GIB": "16"},
            "dedicated Linux 100B host (C1)": {"CUDA_MODULE_LOADING": "LAZY"},
        }
        for name, fixture in cases.items():
            harness = "set -e\n" \
                      'EXPERT_MODE=""\nEXPERT_PIN_MIB=""\nARENA_PIN_GIB=""\n' \
                      "CFG_ENV_OUT=$'\\n" + "\\n".join(fixture) + "'\n" \
                      'while IFS="=" read -r k v; do\n' \
                      '  v="${v%$\'\\r\'}"\n' \
                      + arms.rstrip("\n") + "\n" \
                      'done <<< "$CFG_ENV_OUT"\n' \
                      'HYDRAGEN_CFG_EXPERT_MODE="$EXPERT_MODE" HYDRAGEN_CFG_EXPERT_PIN="$EXPERT_PIN_MIB" \\\n' \
                      'HYDRAGEN_CFG_ARENA_PIN_GIB="$ARENA_PIN_GIB" \\\n' \
                      f'"{py}" - <<\'PYEOF\'\n' \
                      "import json, os\n" \
                      + builder.rstrip("\n") + "\n" \
                      "print(json.dumps(env_map))\n" \
                      "PYEOF\n"
            with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False, encoding="utf-8", newline="\n") as fh:
                fh.write(harness)
                script = fh.name
            try:
                r = subprocess.run([bash, script], capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 0, f"{name}: {r.stdout}\n{r.stderr}")
                self.assertEqual(json.loads(r.stdout.strip()), expected[name], name)
            finally:
                os.unlink(script)


class InstallPs1ContractTests(unittest.TestCase):
    """Run install.ps1's own parse branch and env-map builder over a fixture configure.py output."""

    @staticmethod
    def _shards():
        src = (REPO_ROOT / "install.ps1").read_text(encoding="utf-8")
        arms = re.search(r'    foreach \(\$line in \$cfgOut\) \{\n.*?\n    \}\n', src, re.S)
        builder = re.search(r'  if \(\$ArenaPinGib\) \{\n.*?\n  \}\n', src, re.S)
        return src, arms.group(0) if arms else None, builder.group(0) if builder else None

    def test_env_map_builder_and_contract_comment(self):
        src, arms, builder = self._shards()
        self.assertIsNotNone(arms, "install.ps1: no `foreach ($line in $cfgOut)` parse branch found")
        self.assertIn(f"-match '^{NEW_KEY}=", arms)
        self.assertIn(f"-match '^{OLD_KEY}=", arms)
        self.assertIsNotNone(builder, "install.ps1: env-map builder does not write HG_ARENA_PIN_GIB")
        self.assertIn('$envMap["HG_ARENA_PIN_GIB"] = $ArenaPinGib', builder)
        self.assertNotIn('$envMap["STRATA_ARENA_PIN_GIB"]', builder)
        header = re.search(r'# -+ host policy \(configure\.py\)\n(?:#[^\n]*\n){1,12}', src)
        self.assertIsNotNone(header, "install.ps1: host-policy contract comment not found")
        for key in (NEW_KEY, OLD_KEY):
            self.assertIn(key, header.group(0), key)

    def test_rendered_env_map_for_both_spellings(self):
        ps = _find_powershell()
        if not ps:
            self.skipTest("no powershell or pwsh on PATH")
        _, arms, builder = self._shards()
        cases = {
            "configure.py since v0.3.4": ["HG_HOST_EXPERT_MODE=hybrid", "HG_HOST_EXPERT_PIN_MIB=29327",
                                          f"{NEW_KEY}=16"],
            "configure.py before the rename": LEGACY_FIXTURE,
            "both spellings, old first": ["HG_HOST_EXPERT_MODE=hybrid", "HG_HOST_EXPERT_PIN_MIB=29327",
                                          f"{OLD_KEY}=8", f"{NEW_KEY}=16"],
            "both spellings, new first": ["HG_HOST_EXPERT_MODE=hybrid", "HG_HOST_EXPERT_PIN_MIB=29327",
                                          f"{NEW_KEY}=16", f"{OLD_KEY}=8"],
            "dedicated Linux 100B host (C1)": [],
        }
        expected = {
            "configure.py since v0.3.4": {"CUDA_MODULE_LOADING": "LAZY", "HG_HOST_EXPERT_MODE": "hybrid",
                                          "HG_HOST_EXPERT_PIN_MIB": "29327", "HG_ARENA_PIN_GIB": "16"},
            "configure.py before the rename": {"CUDA_MODULE_LOADING": "LAZY", "HG_HOST_EXPERT_MODE": "hybrid",
                                               "HG_HOST_EXPERT_PIN_MIB": "29327", "HG_ARENA_PIN_GIB": "16"},
            "both spellings, old first": {"CUDA_MODULE_LOADING": "LAZY", "HG_HOST_EXPERT_MODE": "hybrid",
                                          "HG_HOST_EXPERT_PIN_MIB": "29327", "HG_ARENA_PIN_GIB": "16"},
            "both spellings, new first": {"CUDA_MODULE_LOADING": "LAZY", "HG_HOST_EXPERT_MODE": "hybrid",
                                          "HG_HOST_EXPERT_PIN_MIB": "29327", "HG_ARENA_PIN_GIB": "16"},
            "dedicated Linux 100B host (C1)": {"CUDA_MODULE_LOADING": "LAZY"},
        }
        for name, fixture in cases.items():
            lines = "$cfgOut = @(\n" + "".join(f'  "{line}"\n' for line in fixture) + ")\n" \
                + '$ExpertMode = ""\n$ExpertPinMib = ""\n$ArenaPinGib = ""\n' \
                + arms + \
                '$envMap = [ordered]@{ "CUDA_MODULE_LOADING" = "LAZY" }\n' \
                'if ($ExpertMode) {\n  $envMap["HG_HOST_EXPERT_MODE"] = $ExpertMode\n' \
                '  if ($ExpertPinMib) { $envMap["HG_HOST_EXPERT_PIN_MIB"] = $ExpertPinMib }\n}\n' \
                + builder + \
                "$envMap | ConvertTo-Json -Compress\n"
            with tempfile.NamedTemporaryFile("w", suffix=".ps1", delete=False, encoding="utf-8") as fh:
                fh.write(lines)
                script = fh.name
            try:
                r = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script],
                                   capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 0, f"{name}: {r.stdout}\n{r.stderr}")
                self.assertEqual(json.loads(r.stdout.strip()), expected[name], name)
            finally:
                os.unlink(script)


if __name__ == "__main__":
    unittest.main()
