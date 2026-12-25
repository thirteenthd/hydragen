"""v0.3.3 Stage C tests for configure.py, --reconfigure, prebuilt path, and scrub.

    python -m unittest serve.test_v033_configure_and_prebuilt -v
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "engine" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import configure  # noqa: E402

GIB = 1024 * 1024 * 1024
MODEL_100B = "qwen3.8-flash-next-iq3_xxs"
MODEL_35B_Q4 = "qwen4-35b-a3b-ud-q4_k_xl"
MODEL_35B_Q36 = "qwen3.6-35b-a3b-q4_k_m"

# Constructed via concatenation so this test file itself stays free of scrubbed tokens.
FORBIDDEN_TOKENS = (
    "ms" + "01",
    "modelserver" + "01",
    "baz" + "zite",
    "chung" + ".lan",
    "/home/" + "thirteenthd",
    "Users/" + "thirt",
)


def _find_bash() -> str | None:
    if os.name == "nt":
        git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        if git_bash.is_file():
            return str(git_bash)
    return shutil.which("bash")


def _find_powershell() -> str | None:
    return shutil.which("powershell") or shutil.which("pwsh")


def _posix_path(p: Path) -> str:
    s = str(p).replace("\\", "/")
    if os.name == "nt" and len(s) >= 2 and s[1] == ":":
        return "/" + s[0].lower() + s[2:]
    return s


class PinningLawTests(unittest.TestCase):
    """Verify the v0.3.3 Stage C pinning law with injected RAM values."""

    def test_100b_at_61440_is_hybrid_32768(self):
        d = configure.compute_config(model_id=MODEL_100B, ram_mib=61440)
        self.assertEqual(d["tier"], "100b")
        self.assertEqual(d["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "32768"})

    def test_100b_at_measured_62139_is_hybrid_32768(self):
        d = configure.compute_config(model_id=MODEL_100B, ram_mib=62139)
        self.assertEqual(d["tier"], "100b")
        self.assertEqual(d["ram_mib"], 62139)
        self.assertEqual(d["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "32768"})

    def test_100b_at_98304_is_full_pinned_no_override(self):
        d = configure.compute_config(model_id=MODEL_100B, ram_mib=98304)
        self.assertEqual(d["tier"], "100b")
        self.assertEqual(d["env"], {})
        self.assertIsNone(d["mode"])
        self.assertIsNone(d["pin_mib"])

    def test_ram_24575_any_tier_is_mmap_with_no_pin_line(self):
        for model in (MODEL_100B, MODEL_35B_Q4, MODEL_35B_Q36, "custom-model"):
            d = configure.compute_config(model_id=model, ram_mib=24575)
            self.assertEqual(d["env"], {"HG_HOST_EXPERT_MODE": "mmap"}, model)
            self.assertNotIn("HG_HOST_EXPERT_PIN_MIB", d["env"], model)
            env_out = configure._format_output(d, "env")
            self.assertEqual(env_out, "HG_HOST_EXPERT_MODE=mmap", model)
            self.assertNotIn("HG_HOST_EXPERT_PIN_MIB", env_out, model)

    def test_ram_24576_boundary_is_hybrid_inclusive(self):
        d_100b = configure.compute_config(model_id=MODEL_100B, ram_mib=24576)
        self.assertEqual(d_100b["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "8192"})
        d_35b = configure.compute_config(model_id=MODEL_35B_Q4, ram_mib=24576)
        self.assertEqual(d_35b["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "8192"})

    def test_35b_at_49152_is_hybrid_24576(self):
        for model in (MODEL_35B_Q4, MODEL_35B_Q36):
            d = configure.compute_config(model_id=model, ram_mib=49152)
            self.assertEqual(d["tier"], "35b", model)
            self.assertEqual(d["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "24576"}, model)

    def test_tier_ceilings_and_unreadable_ram_leave_full_pinned(self):
        self.assertEqual(configure.compute_config(model_id=MODEL_35B_Q4, ram_mib=56000)["env"], {})
        self.assertEqual(configure.compute_config(model_id=MODEL_100B, ram_mib=88000)["env"], {})
        self.assertEqual(configure.compute_config(model_id=MODEL_100B, ram_mib=0)["env"], {})
        self.assertEqual(configure.compute_config(model_id=MODEL_35B_Q4, ram_mib=0)["env"], {})

    def test_custom_gguf_ge_32_gib_is_100b_tier(self):
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "Custom-Big.gguf"
            gguf.write_bytes(b"GGUF")
            real_stat = Path.stat

            def fake_stat(self_path, *args, **kwargs):
                st = real_stat(self_path, *args, **kwargs)
                if self_path == gguf:
                    return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink, st.st_uid, st.st_gid,
                                           32 * GIB, st.st_atime, st.st_mtime, st.st_ctime))
                return st

            with mock.patch.object(Path, "stat", fake_stat):
                d = configure.compute_config(model_id="custom-big", gguf_path=gguf, ram_mib=62139)
            self.assertEqual(d["tier"], "100b")
            self.assertEqual(d["gguf_total_bytes"], 32 * GIB)
            self.assertEqual(d["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "32768"})

    def test_split_gguf_small_first_shard_sums_all_shards_to_100b(self):
        with tempfile.TemporaryDirectory() as td:
            s1 = Path(td) / "CustomSplit-00001-of-00003.gguf"
            s2 = Path(td) / "CustomSplit-00002-of-00003.gguf"
            s3 = Path(td) / "CustomSplit-00003-of-00003.gguf"
            unrelated = Path(td) / "Other-00001-of-00002.gguf"
            for p in (s1, s2, s3, unrelated):
                p.write_bytes(b"x")

            # Verify real on-disk multi-shard summing skips unrelated files.
            s1.write_bytes(b"a" * 100)
            s2.write_bytes(b"b" * 200)
            s3.write_bytes(b"c" * 300)
            unrelated.write_bytes(b"z" * 999)
            self.assertEqual(configure.gguf_total_shard_bytes(s1), 600)

            # Verify first shard < 32 GiB but combined shards >= 32 GiB classifies as 100B.
            sizes = {s1: 1 * GIB, s2: 16 * GIB, s3: 16 * GIB, unrelated: 50 * GIB}
            real_stat = Path.stat

            def fake_stat(self_path, *args, **kwargs):
                st = real_stat(self_path, *args, **kwargs)
                if self_path in sizes:
                    return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink, st.st_uid, st.st_gid,
                                           sizes[self_path], st.st_atime, st.st_mtime, st.st_ctime))
                return st

            with mock.patch.object(Path, "stat", fake_stat):
                d = configure.compute_config(model_id="custom-split", gguf_path=s1, ram_mib=62139)
            self.assertEqual(d["tier"], "100b")
            self.assertEqual(d["gguf_total_bytes"], 33 * GIB)
            self.assertEqual(d["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "32768"})

    def test_mode_line_always_present_when_pin_line_present_and_valid(self):
        for model in (MODEL_100B, MODEL_35B_Q4, MODEL_35B_Q36):
            for ram in (0, 1024, 16384, 24575, 24576, 32768, 49152, 55999, 56000, 61440, 62139, 87999, 88000, 98304):
                d = configure.compute_config(model_id=model, ram_mib=ram)
                env = d["env"]
                if "HG_HOST_EXPERT_PIN_MIB" in env:
                    self.assertIn("HG_HOST_EXPERT_MODE", env, f"{model} ram={ram}")
                if "HG_HOST_EXPERT_MODE" in env:
                    self.assertIn(env["HG_HOST_EXPERT_MODE"], ("arena", "hybrid", "mmap"), f"{model} ram={ram}")

    def test_cli_outputs_and_config_rewrite_clears_stale_keys(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "hydragen.json"
            base = {
                "exe": "./build-release/hydragen_serve",
                "args": ["--max-context", "131072"],
                "model_name": MODEL_100B,
                "env": {
                    "CUDA_MODULE_LOADING": "LAZY",
                    "HG_HOST_EXPERT_MODE": "hybrid",
                    "HG_HOST_EXPERT_PIN_MIB": "16384",
                },
            }
            cfg_path.write_text(json.dumps(base, indent=2), encoding="utf-8")

            # 1) RAM=62139 -> updates pin from 16384 to 32768 while preserving CUDA_MODULE_LOADING.
            r = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "configure.py"), "--config", str(cfg_path), "--ram-mib", "62139"],
                capture_output=True, text=True, check=True,
            )
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["env"]["CUDA_MODULE_LOADING"], "LAZY")
            self.assertEqual(loaded["env"]["HG_HOST_EXPERT_MODE"], "hybrid")
            self.assertEqual(loaded["env"]["HG_HOST_EXPERT_PIN_MIB"], "32768")
            self.assertTrue(json.loads(r.stdout)["changed"])

            # 2) RAM=24575 -> switches to mmap and deletes stale pin key.
            subprocess.run(
                [sys.executable, str(TOOLS_DIR / "configure.py"), "--config", str(cfg_path), "--ram-mib", "24575"],
                capture_output=True, text=True, check=True,
            )
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["env"], {"CUDA_MODULE_LOADING": "LAZY", "HG_HOST_EXPERT_MODE": "mmap"})

            # 3) RAM=98304 -> removes both HG_HOST_EXPERT_* keys (full-pinned).
            subprocess.run(
                [sys.executable, str(TOOLS_DIR / "configure.py"), "--config", str(cfg_path), "--ram-mib", "98304"],
                capture_output=True, text=True, check=True,
            )
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["env"], {"CUDA_MODULE_LOADING": "LAZY"})


class ReconfigureAndPrebuiltTests(unittest.TestCase):
    """Exercise update.{sh,ps1} --reconfigure, install.{sh,ps1} prebuilt path, and scrub."""

    def test_update_sh_reconfigure_no_rebuild(self):
        bash = _find_bash()
        if not bash:
            self.skipTest("bash not installed")
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "hydragen.json"
            cfg_path.write_text(json.dumps({
                "exe": "./build-release/hydragen_serve",
                "args": [],
                "model_name": MODEL_100B,
                "env": {"CUDA_MODULE_LOADING": "LAZY"},
            }, indent=2), encoding="utf-8")
            env = dict(os.environ, HYDRAGEN_DETECT_RAM_MIB="62139")
            r = subprocess.run(
                [bash, str(REPO_ROOT / "update.sh"), "--reconfigure", "--config", str(cfg_path).replace("\\", "/"), "--no-restart"],
                cwd=str(REPO_ROOT), capture_output=True, text=True, env=env, timeout=30,
            )
            self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
            self.assertIn("no rebuild", r.stdout)
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg["env"]["HG_HOST_EXPERT_MODE"], "hybrid")
            self.assertEqual(cfg["env"]["HG_HOST_EXPERT_PIN_MIB"], "32768")

    def test_update_ps1_reconfigure_no_rebuild(self):
        ps = _find_powershell()
        if not ps:
            self.skipTest("powershell not installed")
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "hydragen.json"
            cfg_path.write_text(json.dumps({
                "exe": "./build-release/hydragen_serve.exe",
                "args": [],
                "model_name": MODEL_100B,
                "env": {"CUDA_MODULE_LOADING": "LAZY"},
            }, indent=2), encoding="utf-8")
            env = dict(os.environ, HYDRAGEN_DETECT_RAM_MIB="62139")
            r = subprocess.run(
                [ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO_ROOT / "update.ps1"),
                 "-Reconfigure", "-ConfigPath", str(cfg_path), "-NoRestart"],
                cwd=str(REPO_ROOT), capture_output=True, text=True, env=env, timeout=30,
            )
            self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
            self.assertIn("no rebuild", r.stdout)
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg["env"]["HG_HOST_EXPERT_MODE"], "hybrid")
            self.assertEqual(cfg["env"]["HG_HOST_EXPERT_PIN_MIB"], "32768")

    def test_install_sh_dry_run_prebuilt_and_build_from_source(self):
        bash = _find_bash()
        if not bash:
            self.skipTest("bash not installed")
        env = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="12288", HYDRAGEN_DETECT_CC="8.6", HYDRAGEN_DETECT_RAM_MIB="65536")
        r = subprocess.run([bash, str(REPO_ROOT / "install.sh"), "--dry-run"], capture_output=True, text=True, env=env, timeout=30)
        self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
        self.assertIn("asset=hydragen-linux-cuda-x86_64.tar.gz", r.stdout)
        self.assertIn("SHA256SUMS", r.stdout)
        self.assertIn("fallback=source build", r.stdout)
        r2 = subprocess.run([bash, str(REPO_ROOT / "install.sh"), "--dry-run", "--build-from-source"],
                            capture_output=True, text=True, env=env, timeout=30)
        self.assertEqual(r2.returncode, 0, r2.stdout + "\n" + r2.stderr)
        self.assertIn("skipped (--build-from-source)", r2.stdout)

    def test_install_ps1_dry_run_prebuilt_and_build_from_source(self):
        ps = _find_powershell()
        if not ps:
            self.skipTest("powershell not installed")
        env = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="12288", HYDRAGEN_DETECT_CC="8.6", HYDRAGEN_DETECT_RAM_MIB="65536")
        r = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO_ROOT / "install.ps1"), "-DryRun"],
                           capture_output=True, text=True, env=env, timeout=30)
        self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
        self.assertIn("asset=hydragen-windows-cuda-x86_64.zip", r.stdout)
        self.assertIn("SHA256SUMS", r.stdout)
        self.assertIn("fallback=source build", r.stdout)
        r2 = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO_ROOT / "install.ps1"),
                             "-DryRun", "-BuildFromSource"],
                            capture_output=True, text=True, env=env, timeout=30)
        self.assertEqual(r2.returncode, 0, r2.stdout + "\n" + r2.stderr)
        self.assertIn("skipped (-BuildFromSource)", r2.stdout)

    def test_install_ps1_prebuilt_sha256_verify_and_fallback(self):
        ps = _find_powershell()
        if not ps:
            self.skipTest("powershell not installed")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            asset = td_path / "hydragen-windows-cuda-x86_64.zip"
            with zipfile.ZipFile(asset, "w") as zf:
                zf.writestr("hydragen_serve.exe", b"FAKE_EXE")
            digest = hashlib.sha256(asset.read_bytes()).hexdigest()
            manifest = td_path / "SHA256SUMS"
            manifest.write_text(f"{digest}  hydragen-windows-cuda-x86_64.zip\n", encoding="utf-8")

            # Extract just Install-PrebuiltRelease from install.ps1 and execute it against file:// URL.
            runtime_dir = td_path / "runtime"
            script = (
                "$ErrorActionPreference = 'Stop'\n"
                f"$src = Get-Content -Raw '{REPO_ROOT / 'install.ps1'}'\n"
                "$m = [regex]::Match($src, '(?s)function Install-PrebuiltRelease \\{.*?\\n\\}')\n"
                "if (-not $m.Success) { throw 'function not found' }\n"
                "Invoke-Expression $m.Value\n"
                "$BuildFromSource = $false\n"
                "$PrebuiltAsset = 'hydragen-windows-cuda-x86_64.zip'\n"
                f"$PrebuiltUrl = '{td_path.as_uri()}'\n"
                f"$RuntimeDir = '{runtime_dir}'\n"
                "$BinPath = ''\n"
                "$UsedPrebuilt = $false\n"
                "$ok = Install-PrebuiltRelease\n"
                "Write-Output \"OK=$ok USED=$UsedPrebuilt BIN=$BinPath\"\n"
            )
            r = subprocess.run([ps, "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
            self.assertIn("OK=True USED=True", r.stdout)
            self.assertTrue((runtime_dir / "hydragen_serve.exe").is_file())

            # Tamper manifest -> must return False and fall back.
            manifest.write_text("0" * 64 + "  hydragen-windows-cuda-x86_64.zip\n", encoding="utf-8")
            r_bad = subprocess.run([ps, "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=30)
            self.assertEqual(r_bad.returncode, 0, r_bad.stdout + "\n" + r_bad.stderr)
            self.assertIn("SHA-256 mismatch", r_bad.stdout)
            self.assertIn("OK=False USED=False", r_bad.stdout)

    def test_install_sh_prebuilt_sha256_verify_and_fallback(self):
        bash = _find_bash()
        if not bash:
            self.skipTest("bash not installed")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            payload = td_path / "hydragen_serve"
            payload.write_bytes(b"FAKE_ELF")
            asset = td_path / "hydragen-linux-cuda-x86_64.tar.gz"
            with tarfile.open(asset, "w:gz") as tf:
                tf.add(payload, arcname="hydragen_serve")
            digest = hashlib.sha256(asset.read_bytes()).hexdigest()
            manifest = td_path / "SHA256SUMS"
            manifest.write_text(f"{digest}  hydragen-linux-cuda-x86_64.tar.gz\n", encoding="utf-8")

            # Extract try_install_prebuilt from install.sh and execute against file:// URL.
            runtime_dir = td_path / "runtime"
            py_exe = _posix_path(Path(sys.executable))
            sh_script = (
                "set -euo pipefail\n"
                f"eval \"$(awk '/^try_install_prebuilt\\(\\)/,/^}}/{{print}}' '{_posix_path(REPO_ROOT / 'install.sh')}')\"\n"
                "BUILD_FROM_SOURCE=0\n"
                "PREBUILT_ASSET='hydragen-linux-cuda-x86_64.tar.gz'\n"
                f"PREBUILT_URL='{td_path.as_uri()}'\n"
                f"RUNTIME_DIR='{_posix_path(runtime_dir)}'\n"
                "RUNTIME_LIB_PATH=''\n"
                "BIN=''\n"
                "USED_PREBUILT=0\n"
                f"if try_install_prebuilt '{py_exe}'; then echo \"OK=1 USED=$USED_PREBUILT BIN=$BIN\"; else echo \"OK=0 USED=$USED_PREBUILT\"; fi\n"
            )
            env = dict(os.environ)
            env.pop("MSYS_NO_PATHCONV", None)
            env.pop("MSYS2_ARG_CONV_EXCL", None)
            r = subprocess.run([bash, "-c", sh_script], capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
            self.assertIn("OK=1 USED=1", r.stdout)
            self.assertTrue((runtime_dir / "hydragen_serve").is_file())

            # Tamper manifest -> must return non-zero and fall back.
            manifest.write_text("0" * 64 + "  hydragen-linux-cuda-x86_64.tar.gz\n", encoding="utf-8")
            r_bad = subprocess.run([bash, "-c", sh_script], capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(r_bad.returncode, 0, r_bad.stdout + "\n" + r_bad.stderr)
            self.assertIn("SHA-256 mismatch", r_bad.stderr)
            self.assertIn("OK=0 USED=0", r_bad.stdout)

    def test_auto_model_selection_and_no_alias_warning(self):
        bash = _find_bash()
        if bash:
            # Low VRAM (12288) -> 35B tier; RAM=62139 >= 56000 -> full-pinned (no override).
            env_low = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="12288", HYDRAGEN_DETECT_CC="8.6", HYDRAGEN_DETECT_RAM_MIB="62139")
            for extra in ([], ["--model", "auto"]):
                r = subprocess.run([bash, str(REPO_ROOT / "install.sh"), "--dry-run"] + extra,
                                   capture_output=True, text=True, env=env_low, timeout=30)
                self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
                self.assertNotIn("compatibility alias", r.stderr)
                cfg = json.loads(r.stdout[r.stdout.index("{"):r.stdout.rindex("}") + 1])
                self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-ud-iq3_xxs")
                self.assertNotIn("HG_HOST_EXPERT_MODE", cfg["env"])
            # High VRAM (24576) -> qwen4-35b-a3b-ud-q4_k_xl (35B tier, direct GGUF).
            env_hi = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="24576", HYDRAGEN_DETECT_CC="8.9", HYDRAGEN_DETECT_RAM_MIB="62139")
            r = subprocess.run([bash, str(REPO_ROOT / "install.sh"), "--dry-run"],
                               capture_output=True, text=True, env=env_hi, timeout=30)
            self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
            self.assertNotIn("compatibility alias", r.stderr)
            cfg = json.loads(r.stdout[r.stdout.index("{"):r.stdout.rindex("}") + 1])
            self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-ud-q4_k_xl")
            self.assertNotIn("HG_HOST_EXPERT_MODE", cfg["env"])
            env_hi_48 = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="24576", HYDRAGEN_DETECT_CC="8.9", HYDRAGEN_DETECT_RAM_MIB="49152")
            r_48 = subprocess.run([bash, str(REPO_ROOT / "install.sh"), "--dry-run"],
                                  capture_output=True, text=True, env=env_hi_48, timeout=30)
            self.assertEqual(r_48.returncode, 0, r_48.stdout + "\n" + r_48.stderr)
            cfg_48 = json.loads(r_48.stdout[r_48.stdout.index("{"):r_48.stdout.rindex("}") + 1])
            self.assertEqual(cfg_48["model_name"], "qwen4-35b-a3b-ud-q4_k_xl")
            self.assertEqual(cfg_48["env"]["HG_HOST_EXPERT_MODE"], "hybrid")
            self.assertEqual(cfg_48["env"]["HG_HOST_EXPERT_PIN_MIB"], "24576")

        ps = _find_powershell()
        if ps:
            env_low = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="12288", HYDRAGEN_DETECT_CC="8.6", HYDRAGEN_DETECT_RAM_MIB="62139")
            for extra in ([], ["-Model", "auto"]):
                r = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO_ROOT / "install.ps1"), "-DryRun"] + extra,
                                   capture_output=True, text=True, env=env_low, timeout=30)
                self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
                self.assertNotIn("compatibility alias", r.stdout + r.stderr)
                cfg = json.loads(r.stdout[r.stdout.index("{"):r.stdout.rindex("}") + 1])
                self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-ud-iq3_xxs")
                self.assertNotIn("HG_HOST_EXPERT_MODE", cfg["env"])
            env_hi = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="24576", HYDRAGEN_DETECT_CC="8.9", HYDRAGEN_DETECT_RAM_MIB="62139")
            r = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO_ROOT / "install.ps1"), "-DryRun"],
                               capture_output=True, text=True, env=env_hi, timeout=30)
            self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
            self.assertNotIn("compatibility alias", r.stdout + r.stderr)
            cfg = json.loads(r.stdout[r.stdout.index("{"):r.stdout.rindex("}") + 1])
            self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-ud-q4_k_xl")
            self.assertNotIn("HG_HOST_EXPERT_MODE", cfg["env"])
            env_hi_48 = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="24576", HYDRAGEN_DETECT_CC="8.9", HYDRAGEN_DETECT_RAM_MIB="49152")
            r_48 = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO_ROOT / "install.ps1"), "-DryRun"],
                                  capture_output=True, text=True, env=env_hi_48, timeout=30)
            self.assertEqual(r_48.returncode, 0, r_48.stdout + "\n" + r_48.stderr)
            cfg_48 = json.loads(r_48.stdout[r_48.stdout.index("{"):r_48.stdout.rindex("}") + 1])
            self.assertEqual(cfg_48["model_name"], "qwen4-35b-a3b-ud-q4_k_xl")
            self.assertEqual(cfg_48["env"]["HG_HOST_EXPERT_MODE"], "hybrid")
            self.assertEqual(cfg_48["env"]["HG_HOST_EXPERT_PIN_MIB"], "24576")

    def test_owned_files_contain_zero_forbidden_tokens(self):
        owned = (
            REPO_ROOT / "engine" / "tools" / "configure.py",
            REPO_ROOT / "install.sh",
            REPO_ROOT / "install.ps1",
            REPO_ROOT / "update.sh",
            REPO_ROOT / "update.ps1",
            Path(__file__),
        )
        for path in owned:
            text = path.read_text(encoding="utf-8")
            for tok in FORBIDDEN_TOKENS:
                self.assertNotIn(tok, text, f"forbidden token {tok!r} found in {path}")

    def test_engine_anchors_match_docstring(self):
        hg_env = (REPO_ROOT / "engine" / "include" / "hydragen" / "hg_env.hpp").read_text(encoding="utf-8")
        self.assertIn('hg_env_str("HG_HOST_EXPERT_MODE", "arena")', hg_env)
        serve = (REPO_ROOT / "engine" / "src" / "hydragen" / "hydragen_serve.cpp").read_text(encoding="utf-8")
        self.assertIn('hg_env("HG_HOST_EXPERT_MODE")', serve)
        self.assertIn("ERR host_expert_mode: HG_HOST_EXPERT_MODE='%s' is not one of ", serve)
        self.assertIn("return 3;", serve)


if __name__ == "__main__":
    unittest.main()
