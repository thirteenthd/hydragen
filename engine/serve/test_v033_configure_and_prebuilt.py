"""v0.3.3 Stage C tests for configure.py, prebuilt contract, hardware rules, and scrub.

    python -m unittest serve.test_v033_configure_and_prebuilt -v
"""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "engine" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import configure  # noqa: E402

MIB = 1024 * 1024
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


def _extract_json(text: str) -> dict:
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


def _make_strp_bytes(version: int = 1, n_layers: int = 40, n_expert: int = 256,
                     want: int = 4, n_ranked: int = 2, magic: bytes = b"STRP",
                     truncate_body: bool = False) -> bytes:
    hdr = magic + struct.pack("<5I", version, n_layers, n_expert, want, n_ranked)
    body = b"\x00\x00\x01\x00" * n_ranked
    if truncate_body and body:
        body = body[:-2]
    return hdr + body


class PinningLawTests(unittest.TestCase):
    """Verify the v0.3.3 Stage C pinning law with injected RAM values."""

    def test_100b_at_61440_keeps_arena_on_dedicated_linux(self):
        # v0.3.4 C1: a Linux host in the 64 GB class with an IQ3_XXS-class 100B model gets
        # no HG_HOST_EXPERT_MODE at all, so the engine's own arena default stands.
        d = configure.compute_config(model_id=MODEL_100B, ram_mib=61440, platform_name="linux")
        self.assertEqual(d["tier"], "100b")
        self.assertEqual(d["env"], {})
        self.assertIsNone(d["mode"])
        self.assertIsNone(d["pin_mib"])
        self.assertTrue(d["dedicated_exempt"])
        # Both sides of the 58000 MiB line, same model and platform: below is still hybrid + pin.
        below = configure.compute_config(model_id=MODEL_100B, ram_mib=57999, platform_name="linux")
        self.assertFalse(below["dedicated_exempt"])
        self.assertEqual(below["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "29327"})
        at = configure.compute_config(model_id=MODEL_100B, ram_mib=58000, platform_name="linux")
        self.assertTrue(at["dedicated_exempt"])
        self.assertEqual(at["env"], {})

    def test_100b_at_measured_62139_keeps_arena_unless_cohosted(self):
        d = configure.compute_config(model_id=MODEL_100B, ram_mib=62139, platform_name="linux")
        self.assertEqual(d["tier"], "100b")
        self.assertEqual(d["ram_mib"], 62139)
        self.assertEqual(d["env"], {})
        # A co-hosted desktop (--cohosted) keeps the v0.3.3 hybrid pin at the same RAM.
        co = configure.compute_config(model_id=MODEL_100B, ram_mib=62139, platform_name="linux", cohosted=True)
        self.assertEqual(co["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "32768"})
        # IQ3_XXS-class shards (45 GiB) are exempt; a heavier quant (47 GiB) is not.
        light = configure.compute_config(model_id=MODEL_100B, ram_mib=62139, platform_name="linux",
                                         total_shard_bytes=45 * GIB)
        self.assertEqual(light["env"], {})
        heavy = configure.compute_config(model_id=MODEL_100B, ram_mib=62139, platform_name="linux",
                                         total_shard_bytes=47 * GIB)
        self.assertEqual(heavy["gguf_total_bytes"], 47 * GIB)
        self.assertEqual(heavy["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "32768"})
        # The exemption is a Linux law: the same 62139 MiB on Windows keeps hybrid + pin.
        win = configure.compute_config(model_id=MODEL_100B, ram_mib=62139, platform_name="windows")
        self.assertEqual(win["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "32768"})
        # An explicit --host-expert-mode overrides the law in both directions.
        forced = configure.compute_config(model_id=MODEL_100B, ram_mib=62139, platform_name="linux",
                                          host_expert_mode="hybrid")
        self.assertEqual(forced["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "32768"})
        self.assertEqual(configure.compute_config(model_id=MODEL_100B, ram_mib=98304, platform_name="linux",
                                                  host_expert_mode="arena")["env"], {})
        # Explicit hybrid with unreadable RAM emits the mode only (a mode without a pin is legal).
        self.assertEqual(configure.compute_host_expert_env(0, "100b", platform_name="linux",
                                                           host_expert_mode="hybrid"),
                         {"HG_HOST_EXPERT_MODE": "hybrid"})

    def test_100b_at_98304_is_full_pinned_no_override_linux(self):
        d = configure.compute_config(model_id=MODEL_100B, ram_mib=98304, platform_name="linux")
        self.assertEqual(d["tier"], "100b")
        self.assertEqual(d["env"], {})
        self.assertIsNone(d["mode"])
        self.assertIsNone(d["pin_mib"])

    def test_windows_arena_pin_gib_16_at_90000_plus(self):
        self.assertEqual(
            configure.compute_config(model_id=MODEL_100B, ram_mib=90000, platform_name="windows")["env"],
            {"HG_ARENA_PIN_GIB": "16"},
        )
        self.assertEqual(
            configure.compute_config(model_id=MODEL_100B, ram_mib=130685, platform_name="windows")["env"],
            {"HG_ARENA_PIN_GIB": "16"},
        )
        self.assertNotIn(
            "HG_ARENA_PIN_GIB",
            configure.compute_config(model_id=MODEL_100B, ram_mib=89999, platform_name="windows")["env"],
        )
        self.assertNotIn(
            "HG_ARENA_PIN_GIB",
            configure.compute_config(model_id=MODEL_100B, ram_mib=130685, platform_name="linux")["env"],
        )
        # C4.4: rewriting a config written under the old spelling leaves one key, not two.
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "hydragen.json"
            cfg_path.write_text(json.dumps({
                "exe": "./build-release/hydragen_serve",
                "args": [],
                "model_name": MODEL_100B,
                "env": {"STRATA_ARENA_PIN_GIB": "16", "HG_HOST_EXPERT_MODE": "hybrid",
                        "HG_HOST_EXPERT_PIN_MIB": "32768"},
            }, indent=2), encoding="utf-8")
            subprocess.run(
                [sys.executable, str(TOOLS_DIR / "configure.py"), "--config", str(cfg_path),
                 "--ram-mib", "130685", "--platform", "windows"],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(cfg_path.read_text(encoding="utf-8"))["env"],
                             {"HG_ARENA_PIN_GIB": "16"})

    def test_ram_24575_any_tier_is_mmap_with_no_pin_line(self):
        for model in (MODEL_100B, MODEL_35B_Q4, MODEL_35B_Q36, "custom-model"):
            d = configure.compute_config(model_id=model, ram_mib=24575, platform_name="linux")
            self.assertEqual(d["env"], {"HG_HOST_EXPERT_MODE": "mmap"}, model)
            self.assertNotIn("HG_HOST_EXPERT_PIN_MIB", d["env"], model)
            env_out = configure._format_output(d, "env")
            self.assertEqual(env_out, "HG_HOST_EXPERT_MODE=mmap", model)
            self.assertNotIn("HG_HOST_EXPERT_PIN_MIB", env_out, model)

    def test_ram_24576_boundary_is_hybrid_inclusive(self):
        d_100b = configure.compute_config(model_id=MODEL_100B, ram_mib=24576, platform_name="linux")
        self.assertEqual(d_100b["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "8192"})
        d_35b = configure.compute_config(model_id=MODEL_35B_Q4, ram_mib=24576, platform_name="linux")
        self.assertEqual(d_35b["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "8192"})

    def test_35b_at_49152_is_hybrid_24576(self):
        for model in (MODEL_35B_Q4, MODEL_35B_Q36):
            d = configure.compute_config(model_id=model, ram_mib=49152, platform_name="linux")
            self.assertEqual(d["tier"], "35b", model)
            self.assertEqual(d["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "24576"}, model)

    def test_tier_ceilings_and_unreadable_ram_leave_full_pinned(self):
        self.assertEqual(configure.compute_config(model_id=MODEL_35B_Q4, ram_mib=56000, platform_name="linux")["env"], {})
        self.assertEqual(configure.compute_config(model_id=MODEL_100B, ram_mib=88000, platform_name="linux")["env"], {})
        self.assertEqual(configure.compute_config(model_id=MODEL_100B, ram_mib=0, platform_name="linux")["env"], {})
        self.assertEqual(configure.compute_config(model_id=MODEL_35B_Q4, ram_mib=0, platform_name="linux")["env"], {})

    def test_custom_gguf_ge_32_gib_is_100b_tier(self):
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "Custom-Big.gguf"
            gguf.write_bytes(b"GGUF")
            real_stat = Path.stat
            sizes = {gguf: 60 * GIB}

            def fake_stat(self_path, *args, **kwargs):
                st = real_stat(self_path, *args, **kwargs)
                if self_path in sizes:
                    return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink, st.st_uid, st.st_gid,
                                           sizes[self_path], st.st_atime, st.st_mtime, st.st_ctime))
                return st

            with mock.patch.object(Path, "stat", fake_stat):
                d = configure.compute_config(model_id="custom-big", gguf_path=gguf, ram_mib=62139, platform_name="linux")
                # Above IQ3_XXS_MAX_TOTAL_SHARD_BYTES the hybrid pin stays even on a 64 GB Linux host.
                sizes[gguf] = 32 * GIB
                d_small = configure.compute_config(model_id="custom-big", gguf_path=gguf, ram_mib=62139,
                                                   platform_name="linux")
                d_small_low = configure.compute_config(model_id="custom-big", gguf_path=gguf, ram_mib=57999,
                                                       platform_name="linux")
            self.assertEqual(d["tier"], "100b")
            self.assertEqual(d["gguf_total_bytes"], 60 * GIB)
            self.assertFalse(d["dedicated_exempt"])
            self.assertEqual(d["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "32768"})
            # An IQ3_XXS-sized custom gguf (32 GiB, still 100B tier) is exempt at 62139 ...
            self.assertEqual(d_small["tier"], "100b")
            self.assertEqual(d_small["gguf_total_bytes"], 32 * GIB)
            self.assertEqual(d_small["env"], {})
            # ... and still gets hybrid + pin just below the 58000 MiB line.
            self.assertEqual(d_small_low["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "29327"})

    def test_split_gguf_small_first_shard_sums_all_shards_to_100b(self):
        with tempfile.TemporaryDirectory() as td:
            s1 = Path(td) / "CustomSplit-00001-of-00003.gguf"
            s2 = Path(td) / "CustomSplit-00002-of-00003.gguf"
            s3 = Path(td) / "CustomSplit-00003-of-00003.gguf"
            unrelated = Path(td) / "Other-00001-of-00002.gguf"
            s1.write_bytes(b"a" * 100)
            s2.write_bytes(b"b" * 200)
            s3.write_bytes(b"c" * 300)
            unrelated.write_bytes(b"z" * 999)
            self.assertEqual(configure.gguf_total_shard_bytes(s1), 600)

            sizes = {s1: 1 * GIB, s2: 16 * GIB, s3: 16 * GIB, unrelated: 50 * GIB}
            real_stat = Path.stat

            def fake_stat(self_path, *args, **kwargs):
                st = real_stat(self_path, *args, **kwargs)
                if self_path in sizes:
                    return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink, st.st_uid, st.st_gid,
                                           sizes[self_path], st.st_atime, st.st_mtime, st.st_ctime))
                return st

            with mock.patch.object(Path, "stat", fake_stat):
                d = configure.compute_config(model_id="custom-split", gguf_path=s1, ram_mib=57999, platform_name="linux")
                d_dedicated = configure.compute_config(model_id="custom-split", gguf_path=s1, ram_mib=62139,
                                                       platform_name="linux")
                sizes[s3] = 30 * GIB            # 47 GiB in total: no longer an IQ3_XXS-class weight set
                d_heavy = configure.compute_config(model_id="custom-split", gguf_path=s1, ram_mib=62139,
                                                   platform_name="linux")
            self.assertEqual(d["tier"], "100b")
            self.assertEqual(d["gguf_total_bytes"], 33 * GIB)
            self.assertEqual(d["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "29327"})
            # The summed size is what C1 judges: 33 GiB is exempt on a 64 GB Linux host ...
            self.assertEqual(d_dedicated["gguf_total_bytes"], 33 * GIB)
            self.assertEqual(d_dedicated["env"], {})
            # ... 47 GiB is not, even at the same RAM.
            self.assertEqual(d_heavy["gguf_total_bytes"], 47 * GIB)
            self.assertEqual(d_heavy["env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "32768"})

    def test_mode_line_always_present_when_pin_line_present_and_valid(self):
        for plat in ("linux", "windows"):
            for model in (MODEL_100B, MODEL_35B_Q4, MODEL_35B_Q36):
                for ram in (0, 1024, 16384, 24575, 24576, 32768, 49152, 55999, 56000, 61440, 62139, 87999, 88000, 98304):
                    d = configure.compute_config(model_id=model, ram_mib=ram, platform_name=plat)
                    env = d["env"]
                    if "HG_HOST_EXPERT_PIN_MIB" in env:
                        self.assertIn("HG_HOST_EXPERT_MODE", env, f"{plat} {model} ram={ram}")
                    if "HG_HOST_EXPERT_MODE" in env:
                        self.assertIn(env["HG_HOST_EXPERT_MODE"], ("arena", "hybrid", "mmap"), f"{plat} {model} ram={ram}")

    def test_cli_outputs_and_config_rewrite_clears_stale_keys(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "hydragen.json"
            base = {
                "exe": "./build-release/hydragen_serve",
                "args": ["--max-context", "131072"],
                "model_name": MODEL_100B,
                "env": {
                    "CUDA_MODULE_LOADING": "LAZY",
                    "HG_SPECPILOT": "1",
                    "HG_HOST_EXPERT_MODE": "hybrid",
                    "HG_HOST_EXPERT_PIN_MIB": "16384",
                    "HG_ARENA_PIN_GIB": "8",
                    "STRATA_ARENA_PIN_GIB": "16",
                },
            }
            cfg_path.write_text(json.dumps(base, indent=2), encoding="utf-8")

            def run(*extra):
                r = subprocess.run(
                    [sys.executable, str(TOOLS_DIR / "configure.py"), "--config", str(cfg_path),
                     "--platform", "linux", *extra],
                    capture_output=True, text=True, check=True,
                )
                return json.loads(cfg_path.read_text(encoding="utf-8"))["env"]

            def decision_of(*extra):
                return _extract_json(subprocess.run(
                    [sys.executable, str(TOOLS_DIR / "configure.py"), "--config", str(cfg_path),
                     "--platform", "linux", *extra],
                    capture_output=True, text=True, check=True,
                ).stdout)

            # Below the C1 line the v0.3.3 pin law stands, and every managed key - both
            # arena-pin spellings included - is rewritten rather than left behind.
            env = run("--ram-mib", "57999")
            self.assertEqual(env, {
                "CUDA_MODULE_LOADING": "LAZY",
                "HG_SPECPILOT": "1",
                "HG_HOST_EXPERT_MODE": "hybrid",
                "HG_HOST_EXPERT_PIN_MIB": "29327",
            })
            # On the dedicated side no managed key survives, and the operator's keys do.
            d = decision_of("--ram-mib", "62139")
            self.assertTrue(d["dedicated_exempt"])
            self.assertEqual(d["previous_env"], {"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "29327"})
            self.assertTrue(d["changed"])
            self.assertEqual(json.loads(cfg_path.read_text(encoding="utf-8"))["env"],
                             {"CUDA_MODULE_LOADING": "LAZY", "HG_SPECPILOT": "1"})
            # --cohosted puts the pin back through the same rewrite path.
            self.assertEqual(run("--ram-mib", "62139", "--cohosted")["HG_HOST_EXPERT_PIN_MIB"], "32768")
            # --no-specpilot removes the key it names; --specpilot writes it back.  Neither
            # touches an unrelated operator entry.
            self.assertEqual(run("--ram-mib", "62139", "--no-specpilot"), {"CUDA_MODULE_LOADING": "LAZY"})
            self.assertEqual(run("--ram-mib", "62139", "--specpilot"),
                             {"CUDA_MODULE_LOADING": "LAZY", "HG_SPECPILOT": "1"})
            # 16 GB class: mode without a pin line (unchanged from v0.3.3).
            self.assertEqual(run("--ram-mib", "24575"),
                             {"CUDA_MODULE_LOADING": "LAZY", "HG_SPECPILOT": "1", "HG_HOST_EXPERT_MODE": "mmap"})
            # At the tier ceiling: nothing managed remains.
            self.assertEqual(run("--ram-mib", "98304"), {"CUDA_MODULE_LOADING": "LAZY", "HG_SPECPILOT": "1"})
            # --format env of an exempt decision prints no HG_HOST_EXPERT_* line at all ...
            r_env = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "configure.py"), "--model", MODEL_100B, "--ram-mib", "62139",
                 "--platform", "linux", "--format", "env"],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(r_env.stdout.split(), [])
            # ... while the same host just below the C1 line prints mode and pin.
            r_env_low = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "configure.py"), "--model", MODEL_100B, "--ram-mib", "57999",
                 "--platform", "linux", "--format", "env"],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(r_env_low.stdout.split(),
                             ["HG_HOST_EXPERT_MODE=hybrid", "HG_HOST_EXPERT_PIN_MIB=29327"])


class HardwarePolicyAndValidationTests(unittest.TestCase):
    """Test VRAM reserve, park-budget cap, STRP validation, glibc check, draft-vocab, and --verify."""

    def test_vram_reserve_windows_display_active(self):
        self.assertEqual(configure.compute_vram_reserve_mib(24576, display_active=True, platform_name="windows"), 1536)
        self.assertEqual(configure.compute_vram_reserve_mib(24576, display_active=False, platform_name="windows"), 512)
        self.assertEqual(configure.compute_vram_reserve_mib(24576, display_active=True, platform_name="linux"), 512)
        self.assertEqual(configure.compute_vram_reserve_mib(12288, display_active=False, platform_name="windows"), 1536)

    def test_park_budget_cap_and_synthetic_default(self):
        self.assertEqual(configure.compute_park_budget_bytes(free_bytes=1 * GIB), 2 * GIB)
        self.assertEqual(configure.compute_park_budget_bytes(free_bytes=25 * GIB), 5 * GIB)
        self.assertEqual(configure.compute_park_budget_bytes(free_bytes=200 * GIB), 16 * GIB)
        # Non-MiB-aligned 20% value floors cleanly to MiB boundary.
        b = configure.compute_park_budget_bytes(free_bytes=33_333_333_333)
        self.assertEqual(b % MIB, 0)
        self.assertGreaterEqual(b, 2 * GIB)
        self.assertLessEqual(b, 16 * GIB)
        with mock.patch.dict(os.environ, {"HYDRAGEN_DETECT_VRAM_MIB": "12288"}, clear=False):
            os.environ.pop("HYDRAGEN_DETECT_DISK_FREE_BYTES", None)
            self.assertEqual(configure.compute_park_budget_bytes(), 17179869184)

    def test_strp_validation_red_and_green(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "prof.bin"
            # Red cases
            for name, data in (
                ("too_short", b"STRP\x01\x00"),
                ("bad_magic", _make_strp_bytes(magic=b"NOPE")),
                ("bad_version", _make_strp_bytes(version=2)),
                ("zero_layers", _make_strp_bytes(n_layers=0)),
                ("ranked_gt_want", _make_strp_bytes(want=2, n_ranked=4)),
                ("truncated_body", _make_strp_bytes(truncate_body=True)),
            ):
                p.write_bytes(data)
                ok, _ = configure.validate_expert_profile(p)
                self.assertFalse(ok, f"expected refusal for {name}")
            # Green case
            p.write_bytes(_make_strp_bytes())
            ok, msg = configure.validate_expert_profile(p)
            self.assertTrue(ok, msg)

            # Installer refuses invalid explicit --expert-profile / -ExpertProfile.
            p.write_bytes(_make_strp_bytes(magic=b"NOPE"))
            bash = _find_bash()
            if bash:
                r = subprocess.run(
                    [bash, str(REPO_ROOT / "install.sh"), "--dry-run", "--expert-profile", str(p).replace("\\", "/")],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("invalid --expert-profile", r.stderr)
            ps = _find_powershell()
            if ps:
                r = subprocess.run(
                    [ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO_ROOT / "install.ps1"),
                     "-DryRun", "-ExpertProfile", str(p)],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("invalid -ExpertProfile", r.stdout + r.stderr)

    def test_glibc_floor_red_and_green(self):
        ok_old, msg_old = configure.check_glibc_floor("2.39", host_text="glibc 2.35")
        self.assertFalse(ok_old)
        self.assertIn("older than required GLIBC_FLOOR", msg_old)
        ok_eq, _ = configure.check_glibc_floor("2.39", host_text="glibc 2.39")
        self.assertTrue(ok_eq)
        ok_new, _ = configure.check_glibc_floor("2.35", host_text="glibc 2.40")
        self.assertTrue(ok_new)

    def test_draft_vocab_auto_append_and_gpu_override(self):
        with tempfile.TemporaryDirectory() as td:
            md = Path(td)
            d2 = md / "dflash2"
            d2.mkdir()
            pack = d2 / "qwen4-35b-a3b-dflash2.pack"
            pack.write_bytes(b"DF2P")
            vocab = d2 / "draft_vocab.bin"
            vocab.write_bytes(b"DVOC")

            bash = _find_bash()
            if bash:
                md_posix = _posix_path(md)
                env_hi = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="24576", HYDRAGEN_DETECT_CC="8.9",
                              HYDRAGEN_DETECT_RAM_MIB="65536", HYDRAGEN_DETECT_DISK_FREE_BYTES=str(25 * GIB))
                r = subprocess.run(
                    [bash, str(REPO_ROOT / "install.sh"), "--dry-run", "--model-dir", md_posix, "--gpu", "2"],
                    capture_output=True, text=True, env=env_hi, timeout=30,
                )
                self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
                cfg = _extract_json(r.stdout)
                self.assertEqual(cfg["gpu"], 2)
                self.assertIn("--draft-vocab", cfg["args"])
                self.assertEqual(cfg["args"][cfg["args"].index("--park-budget") + 1], str(5 * GIB))

                env_lo = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="12288", HYDRAGEN_DETECT_CC="8.6",
                              HYDRAGEN_DETECT_RAM_MIB="65536")
                r_lo = subprocess.run(
                    [bash, str(REPO_ROOT / "install.sh"), "--dry-run", "--model-dir", md_posix],
                    capture_output=True, text=True, env=env_lo, timeout=30,
                )
                self.assertEqual(r_lo.returncode, 0, r_lo.stdout + "\n" + r_lo.stderr)
                cfg_lo = _extract_json(r_lo.stdout)
                self.assertNotIn("--draft-vocab", cfg_lo["args"])

            ps = _find_powershell()
            if ps:
                env_da = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="24576", HYDRAGEN_DETECT_CC="8.9",
                              HYDRAGEN_DETECT_RAM_MIB="65536", HYDRAGEN_DETECT_DISPLAY_ACTIVE="1")
                r_ps = subprocess.run(
                    [ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO_ROOT / "install.ps1"),
                     "-DryRun", "-ModelDir", str(md), "-Gpu", "1"],
                    capture_output=True, text=True, env=env_da, timeout=30,
                )
                self.assertEqual(r_ps.returncode, 0, r_ps.stdout + "\n" + r_ps.stderr)
                cfg_ps = _extract_json(r_ps.stdout)
                self.assertEqual(cfg_ps["gpu"], 1)
                self.assertEqual(cfg_ps["args"][cfg_ps["args"].index("--vram-reserve-mib") + 1], "1536")
                self.assertIn("--draft-vocab", cfg_ps["args"])

    def test_verify_flag_red_and_green(self):
        state = {"polls": 0, "ready_after": 2, "seen_max_tokens": None}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    state["polls"] += 1
                    ready = state["polls"] >= state["ready_after"]
                    body = json.dumps({"loaded": ready}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if self.path == "/v1/chat/completions":
                    n = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(n).decode("utf-8"))
                    state["seen_max_tokens"] = req.get("max_tokens")
                    body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "OK"}}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                cfg = Path(td) / "hydragen.json"
                cfg.write_text(json.dumps({"host": "0.0.0.0", "port": port, "model_name": MODEL_35B_Q4}), encoding="utf-8")
                # Red: never reaches loaded=true before timeout.
                state["polls"] = 0
                state["ready_after"] = 999
                r_red = subprocess.run(
                    [sys.executable, str(TOOLS_DIR / "configure.py"), "--verify", "--config", str(cfg), "--verify-timeout", "0.6"],
                    capture_output=True, text=True, timeout=10,
                )
                self.assertNotEqual(r_red.returncode, 0)
                self.assertIn("not ready", r_red.stderr)

                # Green: transitions false -> true and sends 16-token smoke request.
                state["polls"] = 0
                state["ready_after"] = 2
                r_ok = subprocess.run(
                    [sys.executable, str(TOOLS_DIR / "configure.py"), "--verify", "--config", str(cfg), "--verify-timeout", "5"],
                    capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(r_ok.returncode, 0, r_ok.stdout + "\n" + r_ok.stderr)
                self.assertIn("verify OK", r_ok.stdout)
                self.assertEqual(state["seen_max_tokens"], 16)
        finally:
            srv.shutdown()
            srv.server_close()

    def _start_verify_stub(self):
        seen_models: list[str] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({"loaded": True}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if self.path == "/v1/chat/completions":
                    n = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(n).decode("utf-8"))
                    seen_models.append(str(req.get("model", "")))
                    body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "OK"}}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, port, seen_models

    def _copy_configure_into_fake_repo(self, base: Path) -> tuple[Path, Path, Path]:
        fake_repo = base / "repo"
        fake_tools = fake_repo / "engine" / "tools"
        fake_tools.mkdir(parents=True)
        fake_script = fake_tools / "configure.py"
        shutil.copy2(TOOLS_DIR / "configure.py", fake_script)
        return fake_repo, fake_script, fake_repo / "hydragen.json"

    def test_verify_default_config_resolves_to_repo_root(self):
        srv, port, seen_models = self._start_verify_stub()
        try:
            with tempfile.TemporaryDirectory() as td:
                fake_repo, fake_script, default_cfg = self._copy_configure_into_fake_repo(Path(td))
                r_miss = subprocess.run(
                    [sys.executable, str(fake_script), "--verify", "--verify-timeout", "5"],
                    cwd=str(fake_repo), capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(r_miss.returncode, 2, r_miss.stdout + "\n" + r_miss.stderr)
                self.assertEqual(
                    r_miss.stderr.strip(),
                    f"configure.py: config file not found: {default_cfg}",
                )

                default_cfg.write_text(
                    json.dumps({"host": "127.0.0.1", "port": port, "model_name": "repo-default-model"}),
                    encoding="utf-8",
                )
                r_ok = subprocess.run(
                    [sys.executable, str(fake_script), "--verify", "--verify-timeout", "5"],
                    cwd=str(fake_repo), capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(r_ok.returncode, 0, r_ok.stdout + "\n" + r_ok.stderr)
                self.assertIn("verify OK", r_ok.stdout)
                self.assertIn(str(default_cfg), r_ok.stdout)
                self.assertEqual(seen_models, ["repo-default-model"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_verify_explicit_config_overrides_default(self):
        srv, port, seen_models = self._start_verify_stub()
        try:
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                fake_repo, fake_script, default_cfg = self._copy_configure_into_fake_repo(base)
                default_cfg.write_text(
                    json.dumps({"host": "127.0.0.1", "port": port, "model_name": "default-should-not-win"}),
                    encoding="utf-8",
                )
                explicit_cfg = base / "explicit.json"
                explicit_cfg.write_text(
                    json.dumps({"host": "127.0.0.1", "port": port, "model_name": "explicit-model"}),
                    encoding="utf-8",
                )
                r_ok = subprocess.run(
                    [sys.executable, str(fake_script), "--verify", "--config", str(explicit_cfg), "--verify-timeout", "5"],
                    cwd=str(fake_repo), capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(r_ok.returncode, 0, r_ok.stdout + "\n" + r_ok.stderr)
                self.assertEqual(
                    r_ok.stdout.strip(),
                    f"verify OK: http://127.0.0.1:{port} model=explicit-model choices=1",
                )
                self.assertEqual(seen_models, ["explicit-model"])

                missing_explicit = str(base / "no-such-config.json")
                r_miss = subprocess.run(
                    [sys.executable, str(fake_script), "--verify", "--config", missing_explicit, "--verify-timeout", "5"],
                    cwd=str(fake_repo), capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(r_miss.returncode, 2, r_miss.stdout + "\n" + r_miss.stderr)
                self.assertEqual(
                    r_miss.stderr.strip(),
                    f"configure.py: config file not found: {missing_explicit}",
                )
        finally:
            srv.shutdown()
            srv.server_close()

    def test_verify_default_config_ignores_cwd(self):
        srv, port, seen_models = self._start_verify_stub()
        try:
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                fake_repo, fake_script, default_cfg = self._copy_configure_into_fake_repo(base)
                other_cwd = base / "other_cwd"
                other_cwd.mkdir()
                decoy_cfg = other_cwd / "hydragen.json"
                decoy_cfg.write_text(
                    json.dumps({"host": "127.0.0.1", "port": port, "model_name": "cwd-decoy-model"}),
                    encoding="utf-8",
                )

                # With repo-root hydragen.json absent, a decoy in cwd must not be picked up.
                r_miss = subprocess.run(
                    [sys.executable, str(fake_script), "--verify", "--verify-timeout", "5"],
                    cwd=str(other_cwd), capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(r_miss.returncode, 2, r_miss.stdout + "\n" + r_miss.stderr)
                self.assertEqual(
                    r_miss.stderr.strip(),
                    f"configure.py: config file not found: {default_cfg}",
                )
                self.assertEqual(seen_models, [])

                # With repo-root hydragen.json present, cwd decoy is still ignored.
                default_cfg.write_text(
                    json.dumps({"host": "127.0.0.1", "port": port, "model_name": "repo-root-model"}),
                    encoding="utf-8",
                )
                r_ok = subprocess.run(
                    [sys.executable, str(fake_script), "--verify", "--verify-timeout", "5"],
                    cwd=str(other_cwd), capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(r_ok.returncode, 0, r_ok.stdout + "\n" + r_ok.stderr)
                self.assertIn("verify OK", r_ok.stdout)
                self.assertIn(str(default_cfg), r_ok.stdout)
                self.assertNotIn(str(decoy_cfg), r_ok.stdout)
                self.assertEqual(seen_models, ["repo-root-model"])
        finally:
            srv.shutdown()
            srv.server_close()


class ReconfigureAndPrebuiltTests(unittest.TestCase):
    """Exercise --reconfigure, model switching, prebuilt build-release/ contract, and scrub."""

    def test_reconfigure_preserves_and_switches_model(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "hydragen.json"
            initial = {
                "exe": "./build-release/hydragen_serve",
                "args": ["--pack", "/m/packs/iq3_xxs", "--max-context", "131072", "--batch", "auto",
                         "--native", "/m/models/IQ3_XXS/IQ3_XXS/Qwen3.8-00001-of-00002.gguf",
                         "--ple-gguf", "/m/models/IQ3_XXS/IQ3_XXS/Qwen3.8-00002-of-00002.gguf",
                         "--expert-profile", "/repo/engine/data/expert-profile.bin",
                         "--vram-reserve-mib", "1536", "--prefill-chunk", "7168",
                         "--park", "/repo/park-disk", "--park-budget", "17179869184"],
                "cwd": "/repo",
                "model_name": MODEL_100B,
                "tokenizer": "/m/packs/iq3_xxs/tokenizer",
                "env": {"CUDA_MODULE_LOADING": "LAZY"},
            }
            cfg_path.write_text(json.dumps(initial, indent=2), encoding="utf-8")

            # Omitted --model preserves model_name and paths while updating env.  57999 MiB sits
            # just below the v0.3.4 C1 line, so this rewrite still has a pin to refresh.
            d_keep = configure.update_config_file(cfg_path, ram_mib=57999, platform_name="linux")
            self.assertTrue(d_keep["changed"])
            c_keep = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(c_keep["model_name"], MODEL_100B)
            self.assertIn("--pack", c_keep["args"])
            self.assertIn("tokenizer", c_keep)
            self.assertEqual(c_keep["env"]["HG_HOST_EXPERT_PIN_MIB"], "29327")

            # Explicit --model switches pack -> direct GGUF and recomputes env for 35B tier.
            d_sw = configure.update_config_file(cfg_path, model_id=MODEL_35B_Q4, ram_mib=57999, platform_name="linux")
            self.assertTrue(d_sw["changed"])
            c_sw = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(c_sw["model_name"], MODEL_35B_Q4)
            self.assertIn("--gguf", c_sw["args"])
            self.assertNotIn("--pack", c_sw["args"])
            self.assertNotIn("--expert-profile", c_sw["args"])
            self.assertNotIn("tokenizer", c_sw)
            self.assertNotIn("HG_HOST_EXPERT_MODE", c_sw["env"])

            # Switching back to 100B pack restores pack args + tokenizer + 100B env.
            configure.update_config_file(cfg_path, model_id="qwen3.8-flash-next-iq3_s", ram_mib=57999, platform_name="linux")
            c_back = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(c_back["model_name"], "qwen3.8-flash-next-iq3_s")
            self.assertIn("--pack", c_back["args"])
            self.assertIn("--ple-gguf", c_back["args"])
            self.assertIn("tokenizer", c_back)
            self.assertEqual(c_back["env"]["HG_HOST_EXPERT_PIN_MIB"], "29327")

            # The same switch on a dedicated 64 GB Linux host refreshes the model and writes no
            # host-expert override at all (C1), leaving the previous pin scrubbed.
            configure.update_config_file(cfg_path, model_id=MODEL_100B, ram_mib=62139, platform_name="linux")
            c_ded = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(c_ded["model_name"], MODEL_100B)
            self.assertEqual(c_ded["env"], {"CUDA_MODULE_LOADING": "LAZY"})

    def test_install_and_update_reconfigure_no_rebuild(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "hydragen.json"
            cfg_path.write_text(json.dumps({
                "exe": "./build-release/hydragen_serve",
                "args": [],
                "model_name": MODEL_100B,
                "env": {"CUDA_MODULE_LOADING": "LAZY"},
            }, indent=2), encoding="utf-8")
            env = dict(os.environ, HYDRAGEN_DETECT_RAM_MIB="62139")

            bash = _find_bash()
            if bash:
                for script in ("update.sh", "install.sh"):
                    r = subprocess.run(
                        [bash, str(REPO_ROOT / script), "--reconfigure", "--config", str(cfg_path).replace("\\", "/")],
                        cwd=str(REPO_ROOT), capture_output=True, text=True, env=env, timeout=30,
                    )
                    self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
                    self.assertIn("no rebuild", r.stdout)
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    self.assertEqual(cfg["env"]["HG_HOST_EXPERT_MODE"], "hybrid")
                    self.assertEqual(cfg["env"]["HG_HOST_EXPERT_PIN_MIB"], "32768")

            ps = _find_powershell()
            if ps:
                for script in ("update.ps1", "install.ps1"):
                    r = subprocess.run(
                        [ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO_ROOT / script),
                         "-Reconfigure", "-ConfigPath", str(cfg_path)],
                        cwd=str(REPO_ROOT), capture_output=True, text=True, env=env, timeout=30,
                    )
                    self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
                    self.assertIn("no rebuild", r.stdout)
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    self.assertEqual(cfg["env"]["HG_HOST_EXPERT_MODE"], "hybrid")
                    self.assertEqual(cfg["env"]["HG_HOST_EXPERT_PIN_MIB"], "32768")

    def test_dry_run_release_base_url_cuda_arch_skip_and_build_release_dest(self):
        env = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="12288", HYDRAGEN_DETECT_CC="8.6",
                   HYDRAGEN_DETECT_RAM_MIB="65536", HYDRAGEN_RELEASE_BASE_URL="file:///tmp/hg-rel")
        bash = _find_bash()
        if bash:
            r = subprocess.run([bash, str(REPO_ROOT / "install.sh"), "--dry-run"],
                               capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
            self.assertIn("asset=hydragen-linux-cuda-x86_64.tar.gz", r.stdout)
            self.assertIn("dest=", r.stdout)
            self.assertIn("build-release", r.stdout)
            self.assertIn("url=file:///tmp/hg-rel/hydragen-linux-cuda-x86_64.tar.gz", r.stdout)
            self.assertIn("SHA256SUMS.txt (fallback: SHA256SUMS on 404)", r.stdout)

            r_arch = subprocess.run([bash, str(REPO_ROOT / "install.sh"), "--dry-run", "--cuda-arch", "89-real"],
                                    capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(r_arch.returncode, 0, r_arch.stdout + "\n" + r_arch.stderr)
            self.assertIn("skipped (--cuda-arch 89-real)", r_arch.stdout)

        ps = _find_powershell()
        if ps:
            r = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO_ROOT / "install.ps1"), "-DryRun"],
                               capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
            self.assertIn("asset=hydragen-windows-cuda-x86_64.zip", r.stdout)
            self.assertIn("build-release", r.stdout)
            self.assertIn("url=file:///tmp/hg-rel/hydragen-windows-cuda-x86_64.zip", r.stdout)
            self.assertIn("SHA256SUMS.txt (fallback: SHA256SUMS on 404)", r.stdout)

            r_arch = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO_ROOT / "install.ps1"),
                                     "-DryRun", "-CudaArch", "89-real"],
                                    capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(r_arch.returncode, 0, r_arch.stdout + "\n" + r_arch.stderr)
            self.assertIn("skipped (-CudaArch 89-real)", r_arch.stdout)

    def test_update_dry_run_prebuilt_first_on_tag_skipped_on_main_and_source(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            for name in ("update.sh", "update.ps1"):
                shutil.copy2(REPO_ROOT / name, td_path / name)
            subprocess.run(["git", "init", "-q"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.email", "t@t"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.name", "t"], cwd=td, check=True)
            subprocess.run(["git", "add", "update.sh", "update.ps1"], cwd=td, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=td, check=True)
            subprocess.run(["git", "tag", "v0.3.3"], cwd=td, check=True)
            subprocess.run(["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=td, check=True)

            env = dict(os.environ, HYDRAGEN_UPDATE_SKIP_FETCH="1", HYDRAGEN_RELEASE_BASE_URL="file:///tmp/hg-rel")
            bash = _find_bash()
            if bash:
                r = subprocess.run([bash, str(td_path / "update.sh"), "--dry-run", "--tag", "v0.3.3"],
                                   cwd=td, capture_output=True, text=True, env=env, timeout=30)
                self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
                self.assertIn("Prebuilt release check:", r.stdout)
                self.assertIn("SHA256SUMS.txt", r.stdout)
                r_src = subprocess.run([bash, str(td_path / "update.sh"), "--dry-run", "--tag", "v0.3.3", "--build-from-source"],
                                       cwd=td, capture_output=True, text=True, env=env, timeout=30)
                self.assertIn("skipped (kind=tag, build_from_source=1)", r_src.stdout)
                r_main = subprocess.run([bash, str(td_path / "update.sh"), "--dry-run", "--main"],
                                        cwd=td, capture_output=True, text=True, env=env, timeout=30)
                self.assertIn("skipped (kind=main", r_main.stdout)

            ps = _find_powershell()
            if ps:
                r = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(td_path / "update.ps1"),
                                    "-DryRun", "-Tag", "v0.3.3"],
                                   cwd=td, capture_output=True, text=True, env=env, timeout=30)
                self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
                self.assertIn("Prebuilt release check:", r.stdout)
                self.assertIn("SHA256SUMS.txt", r.stdout)
                r_src = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(td_path / "update.ps1"),
                                        "-DryRun", "-Tag", "v0.3.3", "-BuildFromSource"],
                                       cwd=td, capture_output=True, text=True, env=env, timeout=30)
                self.assertIn("skipped (kind=tag, build_from_source=True)", r_src.stdout)
                r_main = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(td_path / "update.ps1"),
                                         "-DryRun", "-Main"],
                                        cwd=td, capture_output=True, text=True, env=env, timeout=30)
                self.assertIn("skipped (kind=main", r_main.stdout)

    def test_install_ps1_prebuilt_layout_manifest_and_refusals(self):
        ps = _find_powershell()
        if not ps:
            self.skipTest("powershell not installed")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            asset = td_path / "hydragen-windows-cuda-x86_64.zip"
            # Nested bin/ + lib/ archive must flatten into build-release/ with DLL adjacent.
            with zipfile.ZipFile(asset, "w") as zf:
                zf.writestr("bin/hydragen_serve.exe", b"FAKE_EXE")
                zf.writestr("lib/cublas64_13.dll", b"FAKE_DLL")
                zf.writestr("BUILD_INFO.json", b"{}")
            digest = hashlib.sha256(asset.read_bytes()).hexdigest()
            m_txt = td_path / "SHA256SUMS.txt"
            m_legacy = td_path / "SHA256SUMS"
            m_txt.write_text(f"{digest}  hydragen-windows-cuda-x86_64.zip\n", encoding="utf-8")

            build_dir = td_path / "build-release"
            script = (
                "$ErrorActionPreference = 'Stop'\n"
                f"$src = Get-Content -Raw '{REPO_ROOT / 'install.ps1'}'\n"
                "$m = [regex]::Match($src, '(?s)function Install-PrebuiltRelease \\{.*?\\n\\}')\n"
                "if (-not $m.Success) { throw 'function not found' }\n"
                "Invoke-Expression $m.Value\n"
                "$BuildFromSource = $false\n"
                "$CudaArch = ''\n"
                "$PrebuiltAsset = 'hydragen-windows-cuda-x86_64.zip'\n"
                f"$PrebuiltUrl = '{td_path.as_uri()}'\n"
                f"$BuildDir = '{build_dir}'\n"
                "$BinPath = ''\n"
                "$UsedPrebuilt = $false\n"
                "$ok = Install-PrebuiltRelease\n"
                "Write-Output \"OK=$ok USED=$UsedPrebuilt BIN=$BinPath\"\n"
            )
            r = subprocess.run([ps, "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
            self.assertIn("OK=True USED=True", r.stdout)
            self.assertTrue((build_dir / "hydragen_serve.exe").is_file())
            self.assertTrue((build_dir / "cublas64_13.dll").is_file())
            self.assertFalse((td_path / "runtime").exists())

            # Red: tampered SHA256SUMS.txt MUST refuse even when valid SHA256SUMS exists.
            m_txt.write_text("0" * 64 + "  hydragen-windows-cuda-x86_64.zip\n", encoding="utf-8")
            m_legacy.write_text(f"{digest}  hydragen-windows-cuda-x86_64.zip\n", encoding="utf-8")
            r_bad = subprocess.run([ps, "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=30)
            self.assertEqual(r_bad.returncode, 0, r_bad.stdout + "\n" + r_bad.stderr)
            self.assertIn("SHA-256 mismatch", r_bad.stdout)
            self.assertIn("OK=False USED=False", r_bad.stdout)

            # Green fallback: when SHA256SUMS.txt is absent (404/FileNotFound), fall back to SHA256SUMS.
            m_txt.unlink()
            shutil.rmtree(build_dir, ignore_errors=True)
            r_fb = subprocess.run([ps, "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=30)
            self.assertEqual(r_fb.returncode, 0, r_fb.stdout + "\n" + r_fb.stderr)
            self.assertIn("OK=True USED=True", r_fb.stdout)
            self.assertTrue((build_dir / "hydragen_serve.exe").is_file())

    def test_install_sh_prebuilt_flatten_glibc_and_refusals(self):
        bash = _find_bash()
        if not bash:
            self.skipTest("bash not installed")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src = td_path / "src"
            (src / "bin").mkdir(parents=True)
            (src / "lib").mkdir(parents=True)
            (src / "bin" / "hydragen_serve").write_bytes(b"FAKE_ELF")
            (src / "lib" / "libcudart.so.13").write_bytes(b"FAKE_SO")
            (src / "GLIBC_FLOOR").write_text("2.39\n", encoding="utf-8")
            asset = td_path / "hydragen-linux-cuda-x86_64.tar.gz"
            with tarfile.open(asset, "w:gz") as tf:
                tf.add(src / "bin" / "hydragen_serve", arcname="bin/hydragen_serve")
                tf.add(src / "lib" / "libcudart.so.13", arcname="lib/libcudart.so.13")
                tf.add(src / "GLIBC_FLOOR", arcname="GLIBC_FLOOR")
            digest = hashlib.sha256(asset.read_bytes()).hexdigest()
            m_txt = td_path / "SHA256SUMS.txt"
            m_legacy = td_path / "SHA256SUMS"
            m_txt.write_text(f"{digest}  hydragen-linux-cuda-x86_64.tar.gz\n", encoding="utf-8")

            build_dir = td_path / "build-release"
            py_exe = _posix_path(Path(sys.executable))
            sh_script = (
                "set -euo pipefail\n"
                f"cd '{_posix_path(REPO_ROOT)}'\n"
                f"eval \"$(awk '/^try_install_prebuilt\\(\\)/,/^}}/{{print}}' 'install.sh')\"\n"
                "BUILD_FROM_SOURCE=0\n"
                "CUDA_ARCH_ARG=''\n"
                "PREBUILT_ASSET='hydragen-linux-cuda-x86_64.tar.gz'\n"
                f"PREBUILT_URL='{td_path.as_uri()}'\n"
                f"BUILD_DIR='{_posix_path(build_dir)}'\n"
                "BIN=''\n"
                "USED_PREBUILT=0\n"
                f"if try_install_prebuilt '{py_exe}'; then echo \"OK=1 USED=$USED_PREBUILT BIN=$BIN\"; else echo \"OK=0 USED=$USED_PREBUILT\"; fi\n"
            )
            env_base = dict(os.environ)
            env_base.pop("MSYS_NO_PATHCONV", None)
            env_base.pop("MSYS2_ARG_CONV_EXCL", None)

            # Red: older host glibc refuses prebuilt!
            env_old = dict(env_base, HYDRAGEN_DETECT_GLIBC_VERSION="2.35")
            r_old = subprocess.run([bash, "-c", sh_script], capture_output=True, text=True, env=env_old, timeout=30)
            self.assertEqual(r_old.returncode, 0, r_old.stdout + "\n" + r_old.stderr)
            self.assertIn("older than required GLIBC_FLOOR", r_old.stderr)
            self.assertIn("OK=0 USED=0", r_old.stdout)
            self.assertFalse(build_dir.exists())

            # Green: matching host glibc flattens bin/ + lib/ into build-release/.
            env_ok = dict(env_base, HYDRAGEN_DETECT_GLIBC_VERSION="2.39")
            r_ok = subprocess.run([bash, "-c", sh_script], capture_output=True, text=True, env=env_ok, timeout=30)
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout + "\n" + r_ok.stderr)
            self.assertIn("OK=1 USED=1", r_ok.stdout)
            self.assertTrue((build_dir / "hydragen_serve").is_file())
            self.assertTrue((build_dir / "libcudart.so.13").is_file())
            self.assertFalse((td_path / "runtime").exists())

            # Red: tampered SHA256SUMS.txt refuses even if valid SHA256SUMS exists.
            m_txt.write_text("0" * 64 + "  hydragen-linux-cuda-x86_64.tar.gz\n", encoding="utf-8")
            m_legacy.write_text(f"{digest}  hydragen-linux-cuda-x86_64.tar.gz\n", encoding="utf-8")
            r_bad = subprocess.run([bash, "-c", sh_script], capture_output=True, text=True, env=env_ok, timeout=30)
            self.assertEqual(r_bad.returncode, 0, r_bad.stdout + "\n" + r_bad.stderr)
            self.assertIn("SHA-256 mismatch", r_bad.stderr)
            self.assertIn("OK=0 USED=0", r_bad.stdout)

            # Green fallback: SHA256SUMS.txt missing -> falls back to SHA256SUMS.
            m_txt.unlink()
            r_fb = subprocess.run([bash, "-c", sh_script], capture_output=True, text=True, env=env_ok, timeout=30)
            self.assertEqual(r_fb.returncode, 0, r_fb.stdout + "\n" + r_fb.stderr)
            self.assertIn("OK=1 USED=1", r_fb.stdout)

    def test_update_sh_and_ps1_prebuilt_atomic_swap(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            build_dir = td_path / "build-release"
            build_dir.mkdir()
            old_bin = build_dir / "hydragen_serve"
            old_bin.write_bytes(b"OLD_ELF")

            # Bash update.sh atomic swap + rollback on tampered hash.
            bash = _find_bash()
            if bash:
                src = td_path / "src_sh"
                (src / "bin").mkdir(parents=True)
                (src / "lib").mkdir(parents=True)
                (src / "bin" / "hydragen_serve").write_bytes(b"NEW_ELF")
                (src / "lib" / "libcudart.so.13").write_bytes(b"NEW_SO")
                asset = td_path / "hydragen-linux-cuda-x86_64.tar.gz"
                with tarfile.open(asset, "w:gz") as tf:
                    tf.add(src / "bin" / "hydragen_serve", arcname="bin/hydragen_serve")
                    tf.add(src / "lib" / "libcudart.so.13", arcname="lib/libcudart.so.13")
                digest = hashlib.sha256(asset.read_bytes()).hexdigest()
                m_txt = td_path / "SHA256SUMS.txt"
                m_txt.write_text("0" * 64 + "  hydragen-linux-cuda-x86_64.tar.gz\n", encoding="utf-8")

                py_exe = _posix_path(Path(sys.executable))
                sh_script = (
                    "set -euo pipefail\n"
                    f"cd '{_posix_path(REPO_ROOT)}'\n"
                    f"eval \"$(awk '/^try_update_prebuilt\\(\\)/,/^}}/{{print}}' 'update.sh')\"\n"
                    "TARGET_KIND='tag'\n"
                    "BUILD_FROM_SOURCE=0\n"
                    "PREBUILT_ASSET='hydragen-linux-cuda-x86_64.tar.gz'\n"
                    f"EFFECTIVE_PREBUILT_URL='{td_path.as_uri()}'\n"
                    f"BUILD_DIR='{_posix_path(build_dir)}'\n"
                    f"BIN='{_posix_path(old_bin)}'\n"
                    f"if try_update_prebuilt '{py_exe}'; then echo OK=1; else echo OK=0; fi\n"
                )
                env_base = dict(os.environ)
                env_base.pop("MSYS_NO_PATHCONV", None)
                env_base.pop("MSYS2_ARG_CONV_EXCL", None)
                # Red: tampered hash keeps OLD_ELF intact.
                r_bad = subprocess.run([bash, "-c", sh_script], capture_output=True, text=True, env=env_base, timeout=30)
                self.assertIn("OK=0", r_bad.stdout)
                self.assertEqual(old_bin.read_bytes(), b"OLD_ELF")
                # Green: valid hash swaps atomically to NEW_ELF + adjacent libcudart.so.13.
                m_txt.write_text(f"{digest}  hydragen-linux-cuda-x86_64.tar.gz\n", encoding="utf-8")
                r_ok = subprocess.run([bash, "-c", sh_script], capture_output=True, text=True, env=env_base, timeout=30)
                self.assertEqual(r_ok.returncode, 0, r_ok.stdout + "\n" + r_ok.stderr)
                self.assertIn("OK=1", r_ok.stdout)
                self.assertEqual(old_bin.read_bytes(), b"NEW_ELF")
                self.assertEqual((build_dir / "libcudart.so.13").read_bytes(), b"NEW_SO")

            # PowerShell update.ps1 atomic swap.
            ps = _find_powershell()
            if ps:
                old_exe = build_dir / "hydragen_serve.exe"
                old_exe.write_bytes(b"OLD_EXE")
                zip_asset = td_path / "hydragen-windows-cuda-x86_64.zip"
                with zipfile.ZipFile(zip_asset, "w") as zf:
                    zf.writestr("hydragen_serve.exe", b"NEW_EXE")
                    zf.writestr("cublas64_13.dll", b"NEW_DLL")
                zdigest = hashlib.sha256(zip_asset.read_bytes()).hexdigest()
                (td_path / "SHA256SUMS.txt").write_text(f"{zdigest}  hydragen-windows-cuda-x86_64.zip\n", encoding="utf-8")
                ps_script = (
                    "$ErrorActionPreference = 'Stop'\n"
                    f"$src = Get-Content -Raw '{REPO_ROOT / 'update.ps1'}'\n"
                    "$m = [regex]::Match($src, '(?s)function Update-PrebuiltRelease \\{.*?\\n\\}')\n"
                    "if (-not $m.Success) { throw 'function not found' }\n"
                    "Invoke-Expression $m.Value\n"
                    "$TargetKind = 'tag'\n"
                    "$BuildFromSource = $false\n"
                    "$PrebuiltAsset = 'hydragen-windows-cuda-x86_64.zip'\n"
                    f"$EffectivePrebuiltUrl = '{td_path.as_uri()}'\n"
                    f"$BuildDir = '{build_dir}'\n"
                    f"$BinPath = '{old_exe}'\n"
                    "$ok = Update-PrebuiltRelease\n"
                    "Write-Output \"OK=$ok\"\n"
                )
                r_ps = subprocess.run([ps, "-NoProfile", "-Command", ps_script], capture_output=True, text=True, timeout=30)
                self.assertEqual(r_ps.returncode, 0, r_ps.stdout + "\n" + r_ps.stderr)
                self.assertIn("OK=True", r_ps.stdout)
                self.assertEqual(old_exe.read_bytes(), b"NEW_EXE")
                self.assertEqual((build_dir / "cublas64_13.dll").read_bytes(), b"NEW_DLL")

    def test_auto_model_selection_and_no_alias_warning(self):
        bash = _find_bash()
        if bash:
            env_low = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="12288", HYDRAGEN_DETECT_CC="8.6", HYDRAGEN_DETECT_RAM_MIB="62139")
            for extra in ([], ["--model", "auto"]):
                r = subprocess.run([bash, str(REPO_ROOT / "install.sh"), "--dry-run"] + extra,
                                   capture_output=True, text=True, env=env_low, timeout=30)
                self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
                self.assertNotIn("compatibility alias", r.stderr)
                cfg = _extract_json(r.stdout)
                self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-ud-iq3_xxs")
                self.assertNotIn("HG_HOST_EXPERT_MODE", cfg["env"])

            env_hi = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="24576", HYDRAGEN_DETECT_CC="8.9", HYDRAGEN_DETECT_RAM_MIB="62139")
            r = subprocess.run([bash, str(REPO_ROOT / "install.sh"), "--dry-run"],
                               capture_output=True, text=True, env=env_hi, timeout=30)
            self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
            self.assertNotIn("compatibility alias", r.stderr)
            cfg = _extract_json(r.stdout)
            self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-ud-q4_k_xl")
            self.assertNotIn("HG_HOST_EXPERT_MODE", cfg["env"])

            env_hi_48 = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="24576", HYDRAGEN_DETECT_CC="8.9", HYDRAGEN_DETECT_RAM_MIB="49152")
            r_48 = subprocess.run([bash, str(REPO_ROOT / "install.sh"), "--dry-run"],
                                  capture_output=True, text=True, env=env_hi_48, timeout=30)
            self.assertEqual(r_48.returncode, 0, r_48.stdout + "\n" + r_48.stderr)
            cfg_48 = _extract_json(r_48.stdout)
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
                cfg = _extract_json(r.stdout)
                self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-ud-iq3_xxs")
                self.assertNotIn("HG_HOST_EXPERT_MODE", cfg["env"])

            env_hi = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="24576", HYDRAGEN_DETECT_CC="8.9", HYDRAGEN_DETECT_RAM_MIB="62139")
            r = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO_ROOT / "install.ps1"), "-DryRun"],
                               capture_output=True, text=True, env=env_hi, timeout=30)
            self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
            self.assertNotIn("compatibility alias", r.stdout + r.stderr)
            cfg = _extract_json(r.stdout)
            self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-ud-q4_k_xl")
            self.assertNotIn("HG_HOST_EXPERT_MODE", cfg["env"])

            env_hi_48 = dict(os.environ, HYDRAGEN_DETECT_VRAM_MIB="24576", HYDRAGEN_DETECT_CC="8.9", HYDRAGEN_DETECT_RAM_MIB="49152")
            r_48 = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO_ROOT / "install.ps1"), "-DryRun"],
                                  capture_output=True, text=True, env=env_hi_48, timeout=30)
            self.assertEqual(r_48.returncode, 0, r_48.stdout + "\n" + r_48.stderr)
            cfg_48 = _extract_json(r_48.stdout)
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
            REPO_ROOT / "docs" / "TUNING.md",
            REPO_ROOT / "engine" / "serve" / "test_v034_configure_env_doctor.py",
            Path(__file__),
        )
        for path in owned:
            text = path.read_text(encoding="utf-8")
            for tok in FORBIDDEN_TOKENS:
                self.assertNotIn(tok, text, f"forbidden token {tok!r} found in {path}")

    def test_install_ps1_typed_pyargs_and_vision_args_refresh(self):
        """v0.3.6 S4: pin PowerShell 5.1 [string[]]$PyArgs splat safety and New-HydraGenConfig --vision arg."""
        ps1_text = (REPO_ROOT / "install.ps1").read_text(encoding="utf-8")
        self.assertIn("[string[]]$PyArgs = @()", ps1_text)
        self.assertIn('[string[]]$PyArgs = if ($cand -eq "py") { [string[]]@("-3") } else { [string[]]@() }', ps1_text)
        self.assertIn('$cfg["args"] = $argsList.ToArray()', ps1_text)

        ps = _find_powershell()
        if not ps:
            return

        # 1. Verify [string[]]$PyArgs splatting passes "-3" as a single argument (never split into "-", "3").
        splat_probe = (
            "$ErrorActionPreference = 'Stop'\n"
            "[string[]]$PyArgs = @()\n"
            "$cand = 'py'\n"
            "[string[]]$PyArgs = if ($cand -eq 'py') { [string[]]@('-3') } else { [string[]]@() }\n"
            "if ($PyArgs.Count -ne 1 -or $PyArgs[0] -ne '-3') { throw 'bad PyArgs: ' + ($PyArgs -join ',') }\n"
            "function Test-Splat { param([Parameter(ValueFromRemainingArguments=$true)][string[]]$Rest) "
            "  Write-Output ('ARGC=' + $Rest.Count + ' ARGV=' + ($Rest -join '|')) }\n"
            "Test-Splat @PyArgs -m venv .venv\n"
        )
        r_splat = subprocess.run([ps, "-NoProfile", "-Command", splat_probe], capture_output=True, text=True, timeout=30)
        self.assertEqual(r_splat.returncode, 0, r_splat.stdout + "\n" + r_splat.stderr)
        self.assertIn("ARGC=4 ARGV=-3|-m|venv|.venv", r_splat.stdout)

        # 2. Verify New-HydraGenConfig includes "--vision" in $cfg["args"] when Resolve-HydraGenVisionBlock succeeds.
        vision_probe = (
            "$ErrorActionPreference = 'Stop'\n"
            f"$src = Get-Content -Raw '{REPO_ROOT / 'install.ps1'}'\n"
            "$m = [regex]::Match($src, '(?s)function New-HydraGenConfig \\{.*?\\n\\}')\n"
            "if (-not $m.Success) { throw 'New-HydraGenConfig not found' }\n"
            "Invoke-Expression $m.Value\n"
            "function Resolve-HydraGenVisionBlock { return [ordered]@{ encoder = 'build-release/strata-vision.exe'; mmproj = 'm.gguf'; gpu = $false } }\n"
            "$ModelDir = 'C:\\Models'; $RepoDir = 'C:\\Repo'; $ExpertMode = ''; $ExpertPinMib = ''; $ArenaPinGib = ''\n"
            "$Mode = 'gguf'; $Pack = ''; $NativeGguf = 'C:\\Models\\m.gguf'; $PleGguf = ''; $ExpertProfile = ''\n"
            "$VramReserveMib = 512; $ParkDir = 'C:\\Repo\\park-disk'; $ParkBudgetBytes = '17179869184'\n"
            "$Drafter = 'auto'; $DraftModel = ''; $DraftVocab = ''; $Spec = 6\n"
            "$BinPath = 'C:\\Repo\\build-release\\hydragen_serve.exe'; $ModelName = 'qwen4-35b-a3b-ud-q4_k_xl'\n"
            "$Aliases = @('default'); $LogFile = 'C:\\Repo\\logs\\hydragen-serve.log'; $HostAddr = '127.0.0.1'\n"
            "$Port = 8080; $GpuIndex = 0; $Tokenizer = ''; $Lan = $false\n"
            "$cfg = New-HydraGenConfig\n"
            "($cfg | ConvertTo-Json -Depth 5) | Write-Output\n"
        )
        r_vis = subprocess.run([ps, "-NoProfile", "-Command", vision_probe], capture_output=True, text=True, timeout=30)
        self.assertEqual(r_vis.returncode, 0, r_vis.stdout + "\n" + r_vis.stderr)
        cfg = _extract_json(r_vis.stdout)
        self.assertIn("vision", cfg)
        self.assertIn("--vision", cfg["args"])

    def test_engine_anchors_match_docstring(self):
        hg_env = (REPO_ROOT / "engine" / "include" / "hydragen" / "hg_env.hpp").read_text(encoding="utf-8")
        self.assertIn('hg_env_str("HG_HOST_EXPERT_MODE", "arena")', hg_env)
        serve = (REPO_ROOT / "engine" / "src" / "hydragen" / "hydragen_serve.cpp").read_text(encoding="utf-8")
        self.assertIn('hg_env("HG_HOST_EXPERT_MODE")', serve)
        self.assertIn("ERR host_expert_mode: HG_HOST_EXPERT_MODE='%s' is not one of ", serve)
        self.assertIn("return 3;", serve)


if __name__ == "__main__":
    unittest.main()
