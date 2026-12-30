#!/usr/bin/env python3
"""Offline unit & source-text contract tests for HydraGen v0.4.0 M17-2:
   - M17-D: automatic closed-loop concurrency-gated --pcie-frac auto,
            StreamCtx::exp_pcie 3-way attribution, and Monitor popover.
   - M17-E: 12-probe configure.py --check-env doctor, idempotent
            tuneup.{sh,ps1}, and interactive [Y/n] install/update offer.
"""

from __future__ import annotations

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
SERVE_DIR = REPO / "engine" / "serve"
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

M17B_FILES = (
    "engine/include/hydragen/hg_env.hpp",
    "engine/include/hydragen/composition.hpp",
    "engine/src/hydragen/composition.cpp",
    "engine/src/hydragen/hydragen_serve.cpp",
    "engine/serve/server.py",
    "engine/serve/web/app.js",
    "engine/serve/web/app.css",
    "engine/tools/configure.py",
    "engine/serve/test_v034_configure_env_doctor.py",
    "tuneup.sh",
    "tuneup.ps1",
    "install.sh",
    "install.ps1",
    "update.sh",
    "update.ps1",
    "engine/src/hydragen/hydragen_v2_core_test.cpp",
    "engine/serve/test_v040_m17b_pcie_and_tuneup.py",
    "docs/reports/report-m17b-pcie-and-tuneup.md",
)

M17B_BASE_COMMIT = "93223a41"


def read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def _compute_3way_breakdown(eng_info: dict, last: dict) -> dict:
    """Mirror server.py Service history 3-way expert routing computation."""
    look_n = last.get("lookups") or 0
    hit_n = last.get("hits") or 0
    off_raw = last.get("offloaded")
    off_n = off_raw or 0
    is_hydragen_lookups = bool(
        eng_info.get("kv") == "pages"
        or "batch_auto" in eng_info
        or (look_n > 0 and (hit_n + off_n) <= look_n and eng_info.get("engine"))
    )
    routed = look_n if is_hydragen_lookups else (look_n + off_n)
    hit_rate = round(hit_n / look_n, 3) if look_n else None
    pcie_share = round(off_n / routed, 3) if (off_raw is not None and routed) else None
    ram_n = max(0, routed - hit_n - off_n) if routed else None
    ram_share = round(ram_n / routed, 3) if (ram_n is not None and routed) else None
    return {
        "routed": routed,
        "hit_rate": hit_rate,
        "pcie_share": pcie_share,
        "ram_share": ram_share,
        "exp_hits": last.get("hits"),
        "exp_lookups": routed if routed else last.get("lookups"),
        "exp_offloaded": off_raw,
        "exp_ram": ram_n,
    }


def _lane_added_lines() -> list[str]:
    diff = subprocess.check_output(
        ["git", "diff", "-U0", M17B_BASE_COMMIT, "--", *M17B_FILES],
        cwd=REPO,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    added = [ln[1:] for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    # Include new untracked M17-2 files when running before commit.
    for rel in (
        "engine/serve/test_v040_m17b_pcie_and_tuneup.py",
        "docs/reports/report-m17b-pcie-and-tuneup.md",
    ):
        p = REPO / rel
        if p.exists():
            added.extend(p.read_text(encoding="utf-8").splitlines())
    return added


class TestM17BPcieAndTuneup(unittest.TestCase):
    # ---------------------------------------------------------------- 1. server.py M17-D unit tests
    def test_server_apply_bdone_7field_and_9field_and_malformed(self) -> None:
        import server as srv  # type: ignore

        eng = object.__new__(srv.StrataEngine)
        eng.last = {}
        eng._apply_bdone("BDONE 2 32 stop 410.0 400.0 200.0 hits=300 lookups=500 offloaded=50".split())
        self.assertNotIn("drafts_accepted", eng.last)
        self.assertNotIn("drafts_offered", eng.last)
        self.assertEqual(eng.last.get("hits"), 300)
        self.assertEqual(eng.last.get("lookups"), 500)
        self.assertEqual(eng.last.get("offloaded"), 50)

        eng2 = object.__new__(srv.StrataEngine)
        eng2.last = {}
        eng2._apply_bdone("BDONE 2 32 stop 410.0 400.0 200.0 12 20 hits=300 lookups=500 offloaded=50".split())
        self.assertEqual(eng2.last.get("drafts_accepted"), 12)
        self.assertEqual(eng2.last.get("drafts_offered"), 20)
        self.assertEqual(eng2.last.get("hits"), 300)
        self.assertEqual(eng2.last.get("lookups"), 500)
        self.assertEqual(eng2.last.get("offloaded"), 50)

        eng3 = object.__new__(srv.StrataEngine)
        eng3.last = {}
        eng3._apply_bdone("BDONE 2 32 stop 410.0 400.0 200.0 hits=abc lookups=500 offloaded=50".split())
        self.assertNotIn("hits", eng3.last)
        self.assertEqual(eng3.last.get("lookups"), 500)
        self.assertEqual(eng3.last.get("offloaded"), 50)

    def test_server_3way_denominator_hydragen_vs_legacy(self) -> None:
        srv_txt = read("engine/serve/server.py")
        self.assertIn('eng_info.get("kv") == "pages"', srv_txt)
        self.assertIn('"ram_share": ram_share', srv_txt)
        self.assertIn('"exp_hits": last.get("hits")', srv_txt)
        self.assertIn('"exp_lookups": routed if routed else last.get("lookups")', srv_txt)
        self.assertIn('"exp_offloaded": off_raw', srv_txt)

        # HydraGen (kv="pages"): lookups already includes offloaded (500 == 300 + 50 + 150)
        hg = _compute_3way_breakdown(
            {"kv": "pages", "engine": "hydragen"},
            {"hits": 300, "lookups": 500, "offloaded": 50},
        )
        self.assertEqual(hg["routed"], 500)
        self.assertEqual(hg["exp_lookups"], 500)
        self.assertAlmostEqual(hg["hit_rate"], 0.6, places=3)
        self.assertAlmostEqual(hg["pcie_share"], 0.1, places=3)
        self.assertAlmostEqual(hg["ram_share"], 0.3, places=3)
        self.assertEqual(hg["exp_hits"] + hg["exp_offloaded"] + hg["exp_ram"], hg["exp_lookups"])

        # Legacy Strata: offloaded is outside lookups (routed = 500 + 50 = 550)
        leg = _compute_3way_breakdown(
            {},
            {"hits": 300, "lookups": 500, "offloaded": 50},
        )
        self.assertEqual(leg["routed"], 550)
        self.assertEqual(leg["exp_lookups"], 550)
        self.assertAlmostEqual(leg["hit_rate"], 0.6, places=3)
        self.assertAlmostEqual(leg["pcie_share"], round(50 / 550, 3), places=3)
        self.assertEqual(leg["exp_hits"] + leg["exp_offloaded"] + leg["exp_ram"], leg["exp_lookups"])

    # ---------------------------------------------------------------- 2. web/app.js + web/app.css DOM & contract tests
    def test_monitor_popover_js_css_contract(self) -> None:
        js = read("engine/serve/web/app.js")
        css = read("engine/serve/web/app.css")

        self.assertNotIn("% PCIe</span>", js, "inline '+...% PCIe' label must be removed from app.js")
        for sym in (
            ".hit-info-btn",
            'icon("info", "st-icon st-icon--sm")',
            "hit-popover",
            "VRAM hit",
            "PCIe miss",
            "RAM miss",
            "openHitPopoverKey",
        ):
            self.assertIn(sym, js, f"missing {sym!r} in engine/serve/web/app.js")

        # Verify zero new fetch( calls introduced in M17-2 diff for app.js.
        diff_js = subprocess.check_output(
            ["git", "diff", "-U0", M17B_BASE_COMMIT, "--", "engine/serve/web/app.js"],
            cwd=REPO,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        added_js = [ln[1:] for ln in diff_js.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
        for ln in added_js:
            self.assertNotIn("fetch(", ln, f"unexpected new fetch( call in app.js: {ln}")

        for sym in (
            ".hit-cell",
            ".hit-info-btn",
            ".hit-popover",
            ".hit-cell:hover .hit-popover",
            ".hit-cell:focus-within .hit-popover",
            ".hit-cell.is-open .hit-popover",
        ):
            self.assertIn(sym, css, f"missing {sym!r} in engine/serve/web/app.css")

        # Verify sprite.svg contains the i-info symbol.
        sprite = read("engine/serve/web/sprite.svg")
        self.assertIn('id="i-info"', sprite)

    def test_monitor_app_js_node_syntax_and_math(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available on PATH")

        app_js = str(REPO / "engine" / "serve" / "web" / "app.js")
        chk = subprocess.run([node, "--check", app_js], capture_output=True, text=True)
        self.assertEqual(chk.returncode, 0, f"node --check failed: {chk.stderr}")

        inline_script = r"""
const assert = require("assert");
function calc3way(r) {
  const lookN = Number(r.exp_lookups || 0);
  let vramPct, pciePct;
  if (lookN > 0) {
    vramPct = (100 * Number(r.exp_hits || 0)) / lookN;
    pciePct = (100 * Number(r.exp_offloaded || 0)) / lookN;
  } else {
    vramPct = Number(r.hit_rate || 0) * 100;
    pciePct = Number(r.pcie_share || 0) * 100;
  }
  const vramTxt = vramPct.toFixed(1);
  const pcieTxt = pciePct.toFixed(1);
  const ramTxt = Math.max(0, 100 - Number(vramTxt) - Number(pcieTxt)).toFixed(1);
  return { vramTxt, pcieTxt, ramTxt, sum: Number(vramTxt) + Number(pcieTxt) + Number(ramTxt) };
}
const out = calc3way({ exp_lookups: 500, exp_hits: 300, exp_offloaded: 50 });
assert.strictEqual(out.vramTxt, "60.0");
assert.strictEqual(out.pcieTxt, "10.0");
assert.strictEqual(out.ramTxt, "30.0");
assert.ok(Math.abs(out.sum - 100.0) < 1e-9);

let openHitPopoverKey = null;
function toggle(key) {
  openHitPopoverKey = (key !== null && openHitPopoverKey === key) ? null : key;
}
toggle("req-1");
assert.strictEqual(openHitPopoverKey, "req-1");
toggle("req-2");
assert.strictEqual(openHitPopoverKey, "req-2");
toggle("req-2");
assert.strictEqual(openHitPopoverKey, null);
console.log("OK");
"""
        res = subprocess.run([node, "-e", inline_script], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"inline node test failed: {res.stderr}")
        self.assertIn("OK", res.stdout)

    # ---------------------------------------------------------------- 3. tuneup.{sh,ps1} & install/update offline tests
    def test_tuneup_sh_and_ps1_contracts(self) -> None:
        tuneup_sh_bytes = (REPO / "tuneup.sh").read_bytes()
        self.assertEqual(tuneup_sh_bytes.count(b"\r"), 0, "tuneup.sh must be pure LF")

        ls_mode = subprocess.check_output(
            ["git", "ls-files", "-s", "tuneup.sh"],
            cwd=REPO,
            text=True,
            encoding="utf-8",
        ).strip()
        self.assertTrue(ls_mode.startswith("100755 "), f"tuneup.sh must be 100755, got: {ls_mode!r}")

        bash = shutil.which("bash")
        if bash:
            chk = subprocess.run([bash, "-n", str(REPO / "tuneup.sh")], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, f"bash -n tuneup.sh failed: {chk.stderr}")
            hlp = subprocess.run([bash, str(REPO / "tuneup.sh"), "--help"], capture_output=True, text=True)
            self.assertEqual(hlp.returncode, 0, f"tuneup.sh --help failed: {hlp.stderr}")
            with tempfile.TemporaryDirectory() as td:
                cfg = pathlib.Path(td) / "hydragen.json"
                cfg.write_text(json.dumps({"model": "synth"}), encoding="utf-8")
                dry = subprocess.run(
                    [bash, str(REPO / "tuneup.sh"), "--dry-run", "--config", str(cfg)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(dry.returncode, 0, f"tuneup.sh --dry-run failed: {dry.stderr}")
                self.assertEqual(json.loads(cfg.read_text(encoding="utf-8")), {"model": "synth"})

        if os.name == "nt":
            pwsh = shutil.which("powershell") or shutil.which("pwsh")
            if pwsh:
                ps1_path = str(REPO / "tuneup.ps1").replace("'", "''")
                ast_cmd = (
                    f"$errors = $null; "
                    f"[void][System.Management.Automation.Language.Parser]::ParseFile('{ps1_path}', [ref]$null, [ref]$errors); "
                    f"if ($errors -and $errors.Count -gt 0) {{ $errors | ForEach-Object {{ Write-Error $_.ToString() }}; exit 1 }}; "
                    f"Write-Output 'AST_OK'"
                )
                ast_res = subprocess.run([pwsh, "-NoProfile", "-Command", ast_cmd], capture_output=True, text=True)
                self.assertEqual(ast_res.returncode, 0, f"tuneup.ps1 AST parse failed: {ast_res.stderr}")
                self.assertIn("AST_OK", ast_res.stdout)

                with tempfile.TemporaryDirectory() as td:
                    cfg = pathlib.Path(td) / "hydragen.json"
                    cfg.write_text(json.dumps({"model": "synth"}), encoding="utf-8")
                    dry_res = subprocess.run(
                        [pwsh, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO / "tuneup.ps1"),
                         "-DryRun", "-Config", str(cfg)],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(dry_res.returncode, 0, f"tuneup.ps1 -DryRun failed: {dry_res.stderr}")
                    self.assertEqual(json.loads(cfg.read_text(encoding="utf-8")), {"model": "synth"})

    def test_install_and_update_tuneup_offer_and_no_banned_tokens(self) -> None:
        for rel in ("install.sh", "update.sh"):
            raw = (REPO / rel).read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"{rel} must be pure LF")
            txt = raw.decode("utf-8")
            self.assertIn("--tuneup", txt, f"{rel} missing --tuneup")
            self.assertIn("--no-tuneup", txt, f"{rel} missing --no-tuneup")
            self.assertIn("[Y/n]", txt, f"{rel} missing [Y/n] interactive prompt")
            self.assertIn("Tip: run ./tuneup.sh", txt, f"{rel} missing non-TTY tip fallback")

        upd_sh = read("update.sh")
        self.assertEqual(upd_sh.splitlines()[-1], 'main "$@"; exit $?')
        self.assertIn('HG_UPDATER_REEXEC=1 "$REPO_DIR/update.sh" --skip-fetch --no-restart --no-tuneup', upd_sh)

        for rel in ("install.ps1", "update.ps1"):
            txt = read(rel)
            self.assertIn("$Tuneup", txt, f"{rel} missing -Tuneup param")
            self.assertIn("$NoTuneup", txt, f"{rel} missing -NoTuneup param")
            self.assertIn("[Y/n]", txt, f"{rel} missing [Y/n] interactive prompt")
            self.assertIn("Tip: run .\\tuneup.ps1", txt, f"{rel} missing non-TTY tip fallback")

        banned_tokens = tuple("".join(parts) for parts in (
            ("HG_PARK_", "COW"),
            ("STRATA_IDX_", "POOL_F16"),
            ("terminal/", "requirements.txt"),
            ("prebuilt", "-1"),
            ("engine/build/", "hydragen"),
            ("--conversation-", "cache-mib"),
            ("--m", "tp"),
            ("STRATA_ROUTE_", "PRIOR"),
        ))
        for rel in ("tuneup.sh", "tuneup.ps1", "install.sh", "install.ps1", "update.sh", "update.ps1"):
            txt = read(rel)
            for tok in banned_tokens:
                if tok == "--m" + "tp":
                    # Word-boundary check so unrelated substrings cannot false-match.
                    self.assertIsNone(re.search(r"(?<![A-Za-z0-9_-])" + re.escape(tok) + r"(?![A-Za-z0-9_-])", txt),
                                      f"banned token found in {rel}: {tok}")
                else:
                    self.assertNotIn(tok, txt, f"banned token found in {rel}: {tok}")

    # ---------------------------------------------------------------- 4. C++ contracts & scoped 18-file hygiene
    def test_cpp_contracts_version_and_report(self) -> None:
        for rel in ("engine/include/hydragen/hg_env.hpp", "engine/include/hydragen/composition.hpp"):
            txt = read(rel)
            for forbidden_inc in ("cuda_fp16", "cuda_bf16", "<cuda.h>", "cuda_runtime_api.h"):
                self.assertNotIn(forbidden_inc, txt, f"{rel} must stay free of {forbidden_inc}")

        hg = read("engine/include/hydragen/hg_env.hpp")
        for sym in ("PcieFracMode", "PcieFracSpec", "hg_resolve_pcie_frac", "hg_pcie_auto_max_frac"):
            self.assertIn(sym, hg, f"missing {sym} in hg_env.hpp")

        ut = read("engine/src/hydragen/hydragen_v2_core_test.cpp")
        self.assertIn("static void test_m17b_pcie_and_tuneup()", ut)
        self.assertIn("[m17b pcie_and_tuneup]", ut)
        self.assertIn("test_m17b_pcie_and_tuneup();", ut)
        self.assertIn('std::string(HYDRAGEN_VERSION) == "0.4.3"', ut)

        rep_path = REPO / "docs" / "reports" / "report-m17b-pcie-and-tuneup.md"
        self.assertTrue(rep_path.exists(), "missing docs/reports/report-m17b-pcie-and-tuneup.md")
        rep = rep_path.read_text(encoding="utf-8")
        for marker in (
            "M17-D",
            "M17-E",
            "compute_auto_pcie_num",
            "hg_resolve_pcie_frac",
            "PENDING",
            "Stage 2.1",
            "Stage 2.2",
        ):
            self.assertIn(marker, rep, f"missing marker {marker!r} in report-m17b-pcie-and-tuneup.md")

    def test_m17b_files_hygiene_scoped(self) -> None:
        cjk_re = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")
        forbidden_tokens = tuple("".join(p) for p in (
            ("ms", "0" + "1"), ("model", "server"), ("baz", "zite"), ("chung", ".", "lan"),
            ("thirteen", "th" + "d"), ("Users", "/", "thirt"), ("192", ".", "168", ".", "7", "."),
            ("/var", "/", "tmp"), ("/", "home", "/"), (":", "80" + "80"), ("C", ":", "\\"),
        ))
        host_token_re = re.compile("|".join(re.escape(t) for t in forbidden_tokens), re.IGNORECASE)
        added = _lane_added_lines()
        text = "\n".join(added)
        self.assertIsNone(cjk_re.search(text), "CJK character found in M17-2 added lines")
        hit = host_token_re.search(text)
        self.assertIsNone(hit, f"forbidden host/identity token found in M17-2 added lines: {hit.group(0) if hit else ''}")
        bad_word = "clear" + "ing"
        for ln in added:
            if ("fprintf(stderr" in ln or "err =" in ln) and bad_word in ln.lower():
                self.fail(f"forbidden log substring found in added stderr/error line: {ln}")

        # Verify zero non-ASCII bytes in our new Python test file.
        py_bytes = (REPO / "engine" / "serve" / "test_v040_m17b_pcie_and_tuneup.py").read_bytes()
        non_ascii = [b for b in py_bytes if b >= 0x80]
        self.assertEqual(non_ascii, [], "non-ASCII bytes found in test_v040_m17b_pcie_and_tuneup.py")


if __name__ == "__main__":
    unittest.main()
