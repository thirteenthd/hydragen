"""serve/test_v034_service_unit_alias.py - v0.3.4 C4.3: the systemd unit answers as HydraGen only.

install.sh used to end the unit it writes with "Alias=strata.service", so systemd saved a second name
for the HydraGen service (~/.config/systemd/user/strata.service -> hydragen.service).  The server now
identifies itself as HydraGen (serve/server.py --engine hydragen, /health {"service": "hydragen"}), so
the unit carries no alias, and an installed tree from before the rename has to lose the leftover: the
Alias= line in its unit file and the symlink beside it.

What is proven here, offline and with no service, no build and no live machine touched:

  * the unit install.sh renders has [Install]/WantedBy and no Alias= line at all;
  * the scrub shipped in update.sh - its own function text, run unchanged in bash against a fake unit
    directory - drops the stale line, removes only a strata.service symlink that targets
    hydragen.service, leaves every other unit and symlink alone, says nothing when there is nothing
    stale, and changes nothing under --dry-run;
  * install.sh removes the same stale symlink when it installs a unit over an older install;
  * the Windows twin in update.ps1 reports a service named "strata" instead of stripping anything
    (install.ps1/update.ps1 never created one), both with and without such a service present.

The live "systemctl --user daemon-reload" the scrub runs after a change is checked by reading its guard
(it runs only when something was stale and only when systemctl exists); it is UNRUN here - this host has
no systemd.

    python -m unittest serve.test_v034_service_unit_alias
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

from serve.test_v033_configure_and_prebuilt import _find_bash, _find_powershell, _posix_path  # noqa: E402

ALIAS_LINE = "Alias=strata.service"
STALE_UNIT = """[Unit]
Description=HydraGen Inference Server (qwen3.8-flash-next-iq3_xxs)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/hydragen
ExecStart=/opt/hydragen/.venv/bin/python /opt/hydragen/engine/serve/server.py --engine hydragen --config /opt/hydragen/hydragen.json --port 8080 --api-monitor
Restart=on-failure

[Install]
WantedBy=default.target
Alias=strata.service
"""
CLEAN_UNIT = STALE_UNIT.replace(ALIAS_LINE + "\n", "")


def _func_text(path: Path, name: str) -> str:
    """The shipped function's own text, unchanged: `name() {` through its closing brace."""
    src = path.read_text(encoding="utf-8")
    m = re.search(rf"{name}\(\) \{{\n.*?\n\}}\n", src, re.S)
    return m.group(0) if m else ""


class UnitRenderTests(unittest.TestCase):
    """install.sh's render_service_unit, run as bash runs it."""

    def test_rendered_unit_has_no_alias_line(self):
        src = (REPO_ROOT / "install.sh").read_text(encoding="utf-8")
        self.assertNotIn(ALIAS_LINE, src, "install.sh still names the old alias")
        body = _func_text(Path(REPO_ROOT / "install.sh"), "render_service_unit")
        self.assertTrue(body, "install.sh: render_service_unit() not found")
        bash = _find_bash()
        if not bash:
            self.skipTest("no bash on PATH (Git Bash not installed)")
        script = ("set -e\n"
                  'MODEL_NAME="qwen3.8-flash-next-iq3_xxs"\nREPO_DIR="/opt/hydragen"\n'
                  'CONFIG_PATH="/opt/hydragen/hydragen.json"\nPORT=8080\n'
                  + body + "\nrender_service_unit\n")
        with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False, encoding="utf-8", newline="\n") as fh:
            fh.write(script)
            path = fh.name
        try:
            r = subprocess.run([bash, path], capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            unit = r.stdout
            self.assertIn("[Install]", unit)
            self.assertIn("WantedBy=default.target", unit)
            self.assertNotIn("Alias=", unit)
            self.assertIn("--engine hydragen", unit)      # the unit starts the HydraGen server
            self.assertNotIn("--engine strata", unit)
        finally:
            os.unlink(path)

    def test_installing_a_unit_over_an_older_install_clears_the_stale_alias(self):
        src = (REPO_ROOT / "install.sh").read_text(encoding="utf-8")
        blocks = re.findall(r'if \[ "\$INSTALL_SERVICE" -eq 1 \]; then\n.*?\nfi\n', src, re.S)
        block = next((b for b in blocks if 'render_service_unit > "$UNIT_FILE"' in b), None)
        self.assertIsNotNone(block, "install.sh: the block that writes the unit was not found")
        self.assertIn('if [ -L "$UNIT_DIR/strata.service" ]; then', block)
        self.assertIn('rm -f "$UNIT_DIR/strata.service"', block)
        self.assertLess(block.index('rm -f "$UNIT_DIR/strata.service"'),
                        block.index("systemctl --user daemon-reload"),
                        "the stale alias must be gone before systemd re-reads the units")


class UpdateShScrubTests(unittest.TestCase):
    """update.sh's clear_stale_strata_alias, run unchanged against a fake unit directory."""

    @classmethod
    def setUpClass(cls):
        cls.bash = _find_bash()
        cls.func = _func_text(REPO_ROOT / "update.sh", "clear_stale_strata_alias")

    def setUp(self):
        if not self.bash:
            self.skipTest("no bash on PATH (Git Bash not installed)")
        if not self.func:
            self.fail("update.sh: clear_stale_strata_alias() not found - the C4.3 alias scrub is not shipped")
        self.home = Path(tempfile.mkdtemp())
        self.unit_dir = self.home / "systemd" / "user"
        self.unit_dir.mkdir(parents=True)
        self.env = os.environ.copy()
        self.env["XDG_CONFIG_HOME"] = _posix_path(self.home)
        self.env["HOME"] = _posix_path(self.home)

    def tearDown(self):
        for root, _dirs, files in os.walk(self.home):
            for f in files:
                try:
                    os.unlink(os.path.join(root, f))
                except OSError:
                    pass
        for root, dirs, _files in os.walk(self.home, topdown=False):
            for d in dirs:
                try:
                    os.rmdir(os.path.join(root, d))
                except OSError:
                    pass
        os.rmdir(self.home)

    def _unit(self, text: str = STALE_UNIT) -> Path:
        p = self.unit_dir / "hydragen.service"
        p.write_text(text, encoding="utf-8", newline="\n")
        return p

    def _symlink(self, name: str, target: str) -> Path:
        p = self.unit_dir / name
        try:
            os.symlink(target, str(p))
        except OSError as e:                      # symlinks need Windows developer mode / permission
            self.skipTest(f"cannot create a test symlink on this host: {e}")
        return p

    def _run(self, dry_run: int = 0) -> subprocess.CompletedProcess:
        script = ("set -u\n"
                  f"DRY_RUN={dry_run}\n"
                  + self.func + "\nclear_stale_strata_alias\necho \"exit=$?\"\n")
        return subprocess.run([self.bash, self._script(script)], capture_output=True, text=True,
                              timeout=90, env=self.env)

    def _script(self, text: str) -> str:
        with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False, encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            return fh.name

    def test_scrubs_the_stale_alias_line_and_the_alias_symlink(self):
        unit = self._unit()
        alias = self._symlink("strata.service", "hydragen.service")
        other = self.unit_dir / "other.service"           # someone else's unit, and its own alias
        other.write_text("[Unit]\nDescription=other\n", encoding="utf-8", newline="\n")
        other_alias = self._symlink("other-alias.service", "other.service")
        # ... and the call site: --reconfigure runs it, before it restarts the service.
        upd = (REPO_ROOT / "update.sh").read_text(encoding="utf-8")
        branch = re.search(r'if \[ "\$RECONFIGURE" -eq 1 \]; then\n.*?\n  echo "update\.sh: Reconfigure complete\."',
                           upd, re.S)
        self.assertIsNotNone(branch, "update.sh: the --reconfigure branch was not found")
        self.assertIn("clear_stale_strata_alias", branch.group(0))
        self.assertIn("systemctl --user daemon-reload", self.func)     # guarded: it follows the change
        self.assertIn("command -v systemctl", self.func)

        r = self._run()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("dropped the stale Alias=strata.service line", r.stdout)
        self.assertIn("removed", r.stdout)
        after = unit.read_text(encoding="utf-8")
        self.assertNotIn(ALIAS_LINE, after)
        self.assertIn("[Service]", after)                              # the rest of the unit is intact
        self.assertIn("WantedBy=default.target", after)
        self.assertFalse(os.path.lexists(str(alias)), "the strata.service alias symlink is still there")
        self.assertEqual(other.read_text(encoding="utf-8"), "[Unit]\nDescription=other\n")
        self.assertTrue(os.path.islink(str(other_alias)), "another unit's symlink must survive")
        self.assertEqual(list(self.unit_dir.glob("*.v034-tmp")), [], "a scratch file was left behind")
        # This host has no systemd, so the live daemon-reload is UNRUN; what is proven is its place in the
        # shipped function - it comes after the work and only when something was found stale.
        func = self.func
        for marker in ("dropped the stale Alias=strata.service line",
                       'rm -f "$alias_link"',
                       '[ "$stale" -eq 1 ] || return 0',
                       "systemctl --user daemon-reload"):
            self.assertIn(marker, func)
        self.assertLess(func.index('[ "$stale" -eq 1 ] || return 0'),
                        func.index("systemctl --user daemon-reload"),
                        "daemon-reload must only run when the scrub actually changed something")

    def test_leaves_a_clean_install_untouched(self):
        unit = self._unit(CLEAN_UNIT)
        before = unit.read_text(encoding="utf-8")
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "exit=0", "a clean install should say nothing")
        self.assertEqual(unit.read_text(encoding="utf-8"), before)

    def test_keeps_a_symlink_that_is_not_the_old_alias(self):
        unit = self._unit()
        alias = self._symlink("strata.service", "other.service")       # named the same, targets something else
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("points somewhere else; left alone", r.stderr)
        self.assertTrue(os.path.islink(str(alias)), "a symlink that is not the alias must survive")
        self.assertNotIn(ALIAS_LINE, unit.read_text(encoding="utf-8"),
                        "the unit's own stale Alias= line is stale whatever the symlink points at")
        self.assertFalse(os.path.lexists(str(self.unit_dir / "hydragen.service.v034-tmp")))

    def test_dry_run_changes_nothing(self):
        unit = self._unit()
        alias = self._symlink("strata.service", "hydragen.service")
        r = self._run(dry_run=1)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("dry run: would drop", r.stdout)
        self.assertIn("dry run: would remove", r.stdout)
        self.assertIn(ALIAS_LINE, unit.read_text(encoding="utf-8"))
        self.assertTrue(os.path.islink(str(alias)))
        self.assertEqual(list(self.unit_dir.glob("*.v034-tmp")), [])

    def test_no_unit_directory_is_not_an_error(self):
        shutil.rmtree(self.unit_dir)
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "exit=0")


class UpdatePs1WindowsTwinTests(unittest.TestCase):
    """update.ps1's side of C4.3: it names the case, it does not strip a Windows service."""

    def test_windows_twin_reports_the_alias_instead_of_stripping_it(self):
        src = (REPO_ROOT / "update.ps1").read_text(encoding="utf-8")
        body = re.search(r'function Show-StaleStrataServiceNote \{\n.*?\n\}\n', src, re.S)
        self.assertIsNotNone(body, "update.ps1: Show-StaleStrataServiceNote not found")
        text = body.group(0)
        self.assertIn('Get-Service -Name "strata"', text)
        for verb in ("Remove-Item", "Stop-Service", "DeleteService", "sc.exe"):
            self.assertNotIn(verb, text, f"update.ps1 must not touch services ({verb})")
        head = re.search(r'# -+ stale service alias.*?\n(?=function Show-StaleStrataServiceNote)', src, re.S)
        self.assertIsNotNone(head, "update.ps1: the Windows side of C4.3 is not documented")
        self.assertIn("no alias to strip", head.group(0))
        self.assertIn("nothing here is renamed, stopped or deleted", head.group(0))
        branch = re.search(r'if \(\$Reconfigure\) \{\n.*?\n  exit 0\n\}', src, re.S)
        self.assertIsNotNone(branch, "update.ps1: the -Reconfigure branch was not found")
        self.assertIn("Show-StaleStrataServiceNote", branch.group(0))

    def test_note_is_quiet_without_the_service_and_names_it_with_it(self):
        ps = _find_powershell()
        if not ps:
            self.skipTest("no powershell or pwsh on PATH")
        src = (REPO_ROOT / "update.ps1").read_text(encoding="utf-8")
        body = re.search(r'function Show-StaleStrataServiceNote \{\n.*?\n\}\n', src, re.S).group(0)
        stub = ('function Get-Service {\n  [CmdletBinding()]\n  param([string]$Name)\n'
                '  process {\n    if ($env:HG_TEST_HAS_STRATA_SERVICE) {\n'
                '      return [pscustomobject]@{ Name = $Name; Status = "Stopped" }\n    }\n'
                '    return $null\n  }\n}\n')
        for has_service, want_silence in ((False, True), (True, False)):
            env = os.environ.copy()
            if has_service:
                env["HG_TEST_HAS_STRATA_SERVICE"] = "1"
            else:
                env.pop("HG_TEST_HAS_STRATA_SERVICE", None)
            script = stub + body + "\nShow-StaleStrataServiceNote\nWrite-Host 'ran'\n"
            with tempfile.NamedTemporaryFile("w", suffix=".ps1", delete=False, encoding="utf-8") as fh:
                fh.write(script)
                path = fh.name
            try:
                r = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", path],
                                   capture_output=True, text=True, timeout=90, env=env)
                self.assertEqual(r.returncode, 0, f"{r.stdout}\n{r.stderr}")
                lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
                self.assertIn("ran", lines)
                if want_silence:
                    self.assertEqual(lines, ["ran"], f"a machine without such a service: {r.stdout}")
                else:
                    self.assertEqual(len(lines), 3, f"the note is exactly two lines: {r.stdout}")
                    self.assertIn("not created by install.ps1 or update.ps1", lines[0])
                    self.assertIn("nothing is renamed or removed", lines[1])
                    self.assertIn("ran", lines[2])
            finally:
                os.unlink(path)


if __name__ == "__main__":
    unittest.main()
