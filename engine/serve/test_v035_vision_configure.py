"""v0.3.5 Lane 4 tests: vision posture, narrow arena preservation, memlock probe, updater hygiene.

Covers what the lane ships in configure.py, install.sh, install.ps1, update.sh and update.ps1:
  - the "vision" block and the bare "--vision" engine arg decided from --mmproj / --vision
    (auto/cpu run the encoder on the CPU on every VRAM tier; only explicit gpu asks for VRAM);
  - a hand-set "arena" and an operator's "vision" block surviving a reconfigure;
  - the memlock doctor probe measuring the posture that actually calls mlock();
  - the banked v0.3.4 updater polish (alias scrub before the up-to-date short-circuit, the
    single guarded re-exec of the checked-out update.sh) and the --mmproj/--vision forwarding.

Offline by construction: temp directories only, injected host reads, no builds, no network.

    python -m unittest serve.test_v035_vision_configure -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "engine" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import configure  # noqa: E402

MIB = 1024 * 1024
MODEL_100B = "qwen3.8-flash-next-iq3_xxs"
MODEL_35B = "qwen4-35b-a3b-ud-q4_k_xl"


def _find_bash() -> str | None:
    if os.name == "nt":
        git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        if git_bash.is_file():
            return str(git_bash)
    return shutil.which("bash")


def _posix(p: Path) -> str:
    return p.as_posix()


class _Fixture(unittest.TestCase):
    """Temp-dir tree shaped like an installed repo: models/, build-release/, hydragen.json."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.models = self.tmp / "models"
        self.build = self.tmp / "build-release"
        self.park = self.tmp / "park-disk"
        for d in (self.models, self.build, self.park):
            d.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def make_gguf(self, name: str, directory: Path | None = None) -> Path:
        path = (directory or self.models) / name
        path.write_bytes(b"GGUF\x03" + b"\x00" * 64)
        return path

    def make_encoder(self, platform_name: str = "linux") -> Path:
        name = configure.VISION_ENCODER_NAME_WIN if platform_name == "windows" else configure.VISION_ENCODER_NAME
        path = self.build / name
        path.write_bytes(b"\x7fELF-fake-encoder")
        return path

    def make_serve(self) -> Path:
        path = self.build / "hydragen_serve"
        path.write_bytes(b"\x7fELF-fake-engine")
        return path

    def base_cfg(self, gguf: Path | None = None, env: dict | None = None,
                 args_extra: list[str] | None = None) -> dict:
        gguf = gguf or self.make_gguf("Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf")
        self.make_serve()
        cfg = {
            "host": "127.0.0.1",
            "port": 8080,
            "model_name": MODEL_35B,
            "cwd": _posix(self.tmp),
            "exe": _posix(self.build / "hydragen_serve"),
            "args": [
                "--max-context", "131072",
                "--gguf", _posix(gguf),
                "--vram-reserve-mib", "1536",
                "--prefill-chunk", "7168",
                "--park", _posix(self.park),
                "--park-budget", "17179869184",
            ],
            "env": dict(env or {}),
        }
        if args_extra:
            cfg["args"].extend(args_extra)
        return cfg

    def apply(self, cfg: dict, **kw) -> dict:
        """apply_to_config_dict with the fixture's platform default; returns the decision."""
        kw.setdefault("platform_name", "linux")
        kw.setdefault("ram_mib", 62139)
        return configure.apply_to_config_dict(cfg, **kw)

    def count_flag(self, args: list[str], flag: str) -> int:
        return sum(1 for a in args if a == flag)


class VisionPostureTests(_Fixture):
    """The lane's posture ruling: auto/cpu never touch the GPU on any VRAM tier."""

    def test_auto_default_writes_block_and_engine_arg(self):
        gguf = self.make_gguf("Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf")
        mmproj = self.make_gguf("Qwen4-35B-A3B-Q4_K_XL-mmproj-F16.gguf")
        self.make_encoder()
        cfg = self.base_cfg(gguf)
        decision = self.apply(cfg)
        block = cfg.get("vision")
        self.assertIsInstance(block, dict, "encoder + unambiguous mmproj must produce a vision block")
        self.assertEqual(block["exe"], _posix(self.build / configure.VISION_ENCODER_NAME))
        self.assertEqual(block["mmproj"], _posix(mmproj))
        self.assertEqual(block["model"], _posix(gguf))
        self.assertIs(block["gpu"], False)
        self.assertEqual(decision.get("vision"), block)
        self.assertEqual(self.count_flag(cfg["args"], configure.VISION_ARG_FLAG), 1)

    def test_gpu_is_false_on_every_vram_tier(self):
        # Owner ruling: 12 / 16 / 24 / 48 GB+ all get "gpu": false under auto and under cpu -
        # no --vram-reserve-mib bump, no elastic hand-off, 0 MiB of GPU touched.
        for vram_mib in (12288, 16384, 24576, 49152):
            for mode in (None, "auto", "cpu"):
                with self.subTest(vram_mib=vram_mib, vision_mode=mode):
                    tier_dir = self.models / f"tier{vram_mib}"
                    tier_dir.mkdir(exist_ok=True)
                    gguf = self.make_gguf("model.gguf", tier_dir)
                    self.make_gguf("model-mmproj.gguf", tier_dir)
                    self.make_encoder()
                    cfg = self.base_cfg(gguf)
                    reserve = str(configure.compute_vram_reserve_mib(vram_mib, platform_name="linux"))
                    cfg["args"][cfg["args"].index("--vram-reserve-mib") + 1] = reserve
                    self.apply(cfg, vision_mode=mode)
                    block = cfg["vision"]
                    self.assertIs(block["gpu"], False)
                    self.assertNotIn("elastic", block)
                    self.assertNotIn("elastic_mib", block)
                    self.assertNotIn("cuda_device", block)
                    # the VRAM reserve line is untouched by the vision posture
                    self.assertEqual(cfg["args"][cfg["args"].index("--vram-reserve-mib") + 1], reserve)

    def test_only_explicit_gpu_asks_for_vram(self):
        gguf = self.make_gguf("model.gguf")
        self.make_gguf("model-mmproj.gguf")
        self.make_encoder()
        cfg = self.base_cfg(gguf)
        self.apply(cfg, vision_mode="gpu")
        self.assertIs(cfg["vision"]["gpu"], True)
        self.assertEqual(self.count_flag(cfg["args"], configure.VISION_ARG_FLAG), 1)

    def test_off_removes_block_and_strips_engine_arg(self):
        gguf = self.make_gguf("model.gguf")
        self.make_gguf("model-mmproj.gguf")
        self.make_encoder()
        cfg = self.base_cfg(gguf)
        self.apply(cfg)  # auto: block + --vision
        self.assertIn("vision", cfg)
        self.apply(cfg, vision_mode="off")
        self.assertNotIn("vision", cfg)
        self.assertEqual(self.count_flag(cfg["args"], configure.VISION_ARG_FLAG), 0)

    def test_encoder_absent_means_no_block_without_explicit_mmproj(self):
        gguf = self.make_gguf("model.gguf")
        self.make_gguf("model-mmproj.gguf")
        # no make_encoder(): nothing to run the projector with
        cfg = self.base_cfg(gguf)
        self.apply(cfg)
        self.assertNotIn("vision", cfg)
        self.assertEqual(self.count_flag(cfg["args"], configure.VISION_ARG_FLAG), 0)

    def test_explicit_mmproj_without_encoder_still_declares_the_posture(self):
        # --mmproj is an operator statement; the block names where the encoder belongs.
        gguf = self.make_gguf("model.gguf")
        other = self.tmp / "vision"
        other.mkdir()
        mmproj = self.make_gguf("clip-mmproj.gguf", other)
        cfg = self.base_cfg(gguf)
        self.apply(cfg, mmproj=_posix(mmproj))
        block = cfg["vision"]
        self.assertEqual(block["mmproj"], _posix(mmproj))
        self.assertEqual(block["exe"], _posix(self.build / configure.VISION_ENCODER_NAME))
        self.assertIs(block["gpu"], False)

    def test_windows_encoder_name(self):
        gguf = self.make_gguf("model.gguf")
        self.make_gguf("model-mmproj.gguf")
        self.make_encoder("windows")
        cfg = self.base_cfg(gguf)
        self.apply(cfg, platform_name="windows")
        self.assertEqual(cfg["vision"]["exe"], _posix(self.build / configure.VISION_ENCODER_NAME_WIN))

    def test_vision_never_enters_the_env_map(self):
        # --format env / --format shell are KEY=VALUE lines from decision["env"] only; the vision
        # posture must not leak a single byte into them.  RAM chosen so the env map is non-empty.
        gguf = self.make_gguf("model.gguf")
        mmproj = self.make_gguf("model-mmproj.gguf")
        self.make_encoder()
        cfg = self.base_cfg(gguf)
        cfg["model_name"] = MODEL_100B
        p = self.tmp / "hydragen.json"
        p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        def run(argv: list[str]) -> tuple[int, str]:
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = configure.main(argv)
            return rc, out.getvalue()

        common = ["--config", str(p), "--dry-run", "--ram-mib", "57999", "--platform", "linux"]
        for fmt in ("env", "shell"):
            rc, baseline = run(common + ["--format", fmt])
            self.assertEqual(rc, 0)
            self.assertIn("HG_HOST_EXPERT_MODE=", baseline)
            for line in baseline.splitlines():
                self.assertRegex(line, r"^[A-Z0-9_]+=\S+$")
            for extra in ([], ["--vision", "gpu"], ["--vision", "cpu"], ["--vision", "off"], ["--mmproj", _posix(mmproj)]):
                rc, out = run(common + extra + ["--format", fmt])
                self.assertEqual(rc, 0)
                self.assertEqual(out, baseline, f"{fmt} output changed with {extra}")


class MmprojDiscoveryTests(_Fixture):
    """discover_mmproj: explicit wins, one is unambiguous, many are the operator's call, none is text-only."""

    def setUp(self):
        super().setUp()
        self.gguf = self.make_gguf("model.gguf")

    def test_explicit_path_is_used_as_given(self):
        other = self.tmp / "vision"
        other.mkdir()
        mmproj = self.make_gguf("clip-mmproj.gguf", other)
        found, note = configure.discover_mmproj(self.gguf, None, _posix(mmproj))
        self.assertEqual(found, _posix(mmproj))
        self.assertEqual(note, "explicit")

    def test_explicit_path_that_is_not_a_file_is_an_error(self):
        with self.assertRaises(ValueError):
            configure.discover_mmproj(self.gguf, None, _posix(self.models / "nope-mmproj.gguf"))

    def test_main_reports_missing_explicit_mmproj_and_exits_2(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = configure.main(["--mmproj", _posix(self.models / "nope-mmproj.gguf"), "--format", "env"])
        self.assertEqual(rc, 2)
        self.assertIn("mmproj file not found", err.getvalue())

    def test_single_candidate_is_unambiguous(self):
        mmproj = self.make_gguf("Qwen4-35B-A3B-Q4_K_XL-mmproj-F16.gguf")
        found, note = configure.discover_mmproj(self.gguf)
        self.assertEqual(found, _posix(mmproj))
        self.assertEqual(note, "discovered")

    def test_two_candidates_are_left_to_the_operator(self):
        self.make_gguf("a-mmproj.gguf")
        self.make_gguf("mmproj-b.gguf")
        found, note = configure.discover_mmproj(self.gguf)
        self.assertIsNone(found)
        self.assertTrue(note.startswith("ambiguous: "))
        self.assertIn("a-mmproj.gguf", note)
        self.assertIn("mmproj-b.gguf", note)

    def test_pack_layout_searches_the_pack_dir_too(self):
        pack = self.tmp / "packs" / "qwen4-35b"
        pack.mkdir(parents=True)
        mmproj = self.make_gguf("vision-mmproj.gguf", pack)
        found, note = configure.discover_mmproj(self.gguf, pack)
        self.assertEqual(found, _posix(mmproj))
        self.assertEqual(note, "discovered")

    def test_no_candidate_means_no_picture_side(self):
        found, note = configure.discover_mmproj(self.gguf)
        self.assertIsNone(found)
        self.assertEqual(note, "absent")

    def test_ambiguous_discovery_writes_no_block(self):
        self.make_gguf("a-mmproj.gguf")
        self.make_gguf("mmproj-b.gguf")
        self.make_encoder()
        cfg = self.base_cfg(self.gguf)
        self.apply(cfg)
        self.assertNotIn("vision", cfg)
        self.assertEqual(self.count_flag(cfg["args"], configure.VISION_ARG_FLAG), 0)


class ReconfigurePreservationTests(_Fixture):
    """A reconfigure keeps what the operator set by hand and recomputes what the hardware earns."""

    def test_operator_vision_block_survives_untouched(self):
        gguf = self.make_gguf("model.gguf")
        mmproj = self.make_gguf("model-mmproj.gguf")
        self.make_encoder()
        cfg = self.base_cfg(gguf)
        self.apply(cfg, vision_mode="gpu")
        # hand-tune the block the way an operator would, then reconfigure with no vision flags
        cfg["vision"]["max_tokens"] = 640
        cfg["vision"]["threads"] = 4
        hand = dict(cfg["vision"])
        args_before = list(cfg["args"])
        self.apply(cfg)
        self.assertEqual(cfg["vision"], hand)
        self.assertEqual(cfg["args"], args_before)

    def test_vision_flag_overrides_only_the_key_it_names(self):
        gguf = self.make_gguf("model.gguf")
        self.make_gguf("model-mmproj.gguf")
        self.make_encoder()
        cfg = self.base_cfg(gguf)
        self.apply(cfg, vision_mode="gpu")
        cfg["vision"]["max_tokens"] = 640
        cfg["vision"]["threads"] = 4
        mmproj_before = cfg["vision"]["mmproj"]
        self.apply(cfg, vision_mode="cpu")
        self.assertIs(cfg["vision"]["gpu"], False)
        self.assertEqual(cfg["vision"]["max_tokens"], 640)
        self.assertEqual(cfg["vision"]["threads"], 4)
        self.assertEqual(cfg["vision"]["mmproj"], mmproj_before)

    def test_mmproj_flag_overrides_only_the_projector(self):
        gguf = self.make_gguf("model.gguf")
        self.make_gguf("model-mmproj.gguf")
        self.make_encoder()
        other = self.tmp / "vision"
        other.mkdir()
        chosen = self.make_gguf("clip-mmproj.gguf", other)
        cfg = self.base_cfg(gguf)
        self.apply(cfg, vision_mode="gpu")
        self.apply(cfg, mmproj=_posix(chosen))
        self.assertEqual(cfg["vision"]["mmproj"], _posix(chosen))
        self.assertIs(cfg["vision"]["gpu"], True)

    def test_block_survives_even_when_its_files_are_not_on_disk(self):
        # A reconfigure on a machine where the model dir is not mounted must not erase the posture.
        gguf = self.make_gguf("model.gguf")
        mmproj = self.make_gguf("model-mmproj.gguf")
        self.make_encoder()
        cfg = self.base_cfg(gguf)
        self.apply(cfg, vision_mode="gpu")
        mmproj.unlink()
        self.apply(cfg, vision_mode="cpu")
        self.assertEqual(cfg["vision"]["mmproj"], _posix(mmproj))
        self.assertIs(cfg["vision"]["gpu"], False)

    def test_no_flags_on_a_text_only_config_stays_text_only(self):
        cfg = self.base_cfg(self.make_gguf("model.gguf"))  # no encoder, no mmproj
        self.apply(cfg)
        self.assertNotIn("vision", cfg)
        self.assertEqual(self.count_flag(cfg["args"], configure.VISION_ARG_FLAG), 0)

    def test_hand_set_arena_survives_reconfigure(self):
        # The RAM law here (100B at 62139 MiB, dedicated Linux) writes no mode at all, so the
        # hand-set arena is exactly the case the narrow exemption preserves.
        cfg = self.base_cfg(self.make_gguf("model.gguf"), env={"HG_HOST_EXPERT_MODE": "arena"})
        cfg["model_name"] = MODEL_100B
        self.apply(cfg, model_id=None, ram_mib=62139)
        self.assertEqual(cfg["env"].get("HG_HOST_EXPERT_MODE"), "arena")
        self.assertNotIn("HG_HOST_EXPERT_PIN_MIB", cfg["env"])

    def test_hybrid_is_recomputed_not_preserved(self):
        cfg = self.base_cfg(self.make_gguf("model.gguf"),
                            env={"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "9999"})
        cfg["model_name"] = MODEL_100B
        self.apply(cfg, ram_mib=57999)
        self.assertEqual(cfg["env"]["HG_HOST_EXPERT_MODE"], "hybrid")
        self.assertEqual(cfg["env"]["HG_HOST_EXPERT_PIN_MIB"], "29327")  # the law's pin, not the hand-set one

    def test_arena_gives_way_when_the_law_writes_a_mode(self):
        # The exemption is "the decision writes no mode": at 57999 MiB the law writes hybrid, so a
        # hand-set arena cannot survive into a boot the hardware no longer earns.
        cfg = self.base_cfg(self.make_gguf("model.gguf"), env={"HG_HOST_EXPERT_MODE": "arena"})
        cfg["model_name"] = MODEL_100B
        self.apply(cfg, ram_mib=57999)
        self.assertEqual(cfg["env"].get("HG_HOST_EXPERT_MODE"), "hybrid")

    def test_explicit_host_expert_mode_still_wins_over_hand_set_arena(self):
        cfg = self.base_cfg(self.make_gguf("model.gguf"), env={"HG_HOST_EXPERT_MODE": "arena"})
        cfg["model_name"] = MODEL_100B
        self.apply(cfg, ram_mib=62139, host_expert_mode="hybrid")
        self.assertEqual(cfg["env"].get("HG_HOST_EXPERT_MODE"), "hybrid")
        self.assertIn("HG_HOST_EXPERT_PIN_MIB", cfg["env"])

    def test_update_config_file_roundtrip_keeps_arena_and_vision(self):
        gguf = self.make_gguf("model.gguf")
        self.make_gguf("model-mmproj.gguf")
        self.make_encoder()
        cfg = self.base_cfg(gguf, env={"HG_HOST_EXPERT_MODE": "arena"})
        cfg["model_name"] = MODEL_100B
        p = self.tmp / "hydragen.json"
        p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        configure.update_config_file(p, ram_mib=62139, platform_name="linux")
        after = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(after["env"].get("HG_HOST_EXPERT_MODE"), "arena")
        self.assertIsInstance(after.get("vision"), dict)
        self.assertIs(after["vision"]["gpu"], False)
        self.assertIn("--vision", after["args"])


class MemlockProbeTests(unittest.TestCase):
    """The C9 memlock warning measures the posture that actually calls mlock()."""

    def probe(self, mode: str | None, pin_mib: int, memlock_bytes: int | None, platform: str = "linux"):
        ctx = {"platform": platform, "host_expert_mode": mode, "host_pin_mib": pin_mib}
        if memlock_bytes is not None:
            ctx["rlimit_memlock_bytes"] = memlock_bytes
        return configure.probe_linux_memlock_low({}, **ctx)

    def test_floor_is_the_pin_with_a_four_gib_minimum(self):
        self.assertEqual(configure.DOCTOR_MEMLOCK_MIN_MIB, 4096)
        self.assertFalse(hasattr(configure, "DOCTOR_MEMLOCK_MIN_BYTES"))  # the MiB law replaced it

    def test_hybrid_below_the_pin_warns(self):
        warning = self.probe("hybrid", 29327, 8 * 1024 * MIB)
        self.assertIsInstance(warning, dict)
        self.assertEqual(warning["id"], "linux_memlock_low")
        self.assertEqual(warning["severity"], "warning")
        self.assertIn(str(29327 * MIB), warning["summary"])

    def test_narrow_arena_pin_uses_the_four_gib_floor(self):
        self.assertIsInstance(self.probe("hybrid", 0, 2 * 1024 * MIB), dict)     # below 4096 MiB: fires
        self.assertIsNone(self.probe("hybrid", 0, 4096 * MIB))                  # exactly at the floor: clear

    def test_arena_host_with_the_same_low_limit_is_clear(self):
        # cudaHostAlloc pins through the /dev/nvidia0 ioctl and never asks for locked pages.
        self.assertIsNone(self.probe("arena", 24576, 8 * 1024 * MIB))

    def test_mmap_host_is_clear(self):
        self.assertIsNone(self.probe("mmap", 24576, 8 * 1024 * MIB))

    def test_unlimited_never_fires_on_any_posture(self):
        for mode in ("hybrid", "arena", "mmap", None):
            self.assertIsNone(self.probe(mode, 29327, configure.DOCTOR_RLIMIT_UNLIMITED))

    def test_windows_host_is_clear(self):
        self.assertIsNone(self.probe("hybrid", 29327, 8 * 1024 * MIB, platform="windows"))

    def test_unreadable_limit_is_a_skip_not_a_crash(self):
        # an injected unreadable read (what a missing resource module lands as) is a skip
        outcome = configure.probe_linux_memlock_low({}, platform="linux", host_expert_mode="hybrid",
                                                    host_pin_mib=29327, rlimit_memlock_bytes=None)
        self.assertIsInstance(outcome, str)
        self.assertIn("RLIMIT_MEMLOCK not readable", outcome)

    def test_doctor_report_grades_hybrid_and_arena_apart(self):
        probe = configure.probe_linux_memlock_low
        hybrid = configure.run_env_doctor(
            platform="linux", ram_mib=62139, gpu_index=0, vram_mib=24576,
            env={"HG_HOST_EXPERT_MODE": "hybrid", "HG_HOST_EXPERT_PIN_MIB": "29327"},
            probes=[probe], rlimit_memlock_bytes=8 * 1024 * MIB,
        )
        self.assertEqual([w["id"] for w in hybrid["warnings"]], ["linux_memlock_low"])
        arena = configure.run_env_doctor(
            platform="linux", ram_mib=62139, gpu_index=0, vram_mib=24576,
            env={"HG_HOST_EXPERT_MODE": "arena", "HG_ARENA_PIN_GIB": "24"},
            probes=[probe], rlimit_memlock_bytes=8 * 1024 * MIB,
        )
        self.assertEqual(arena["warnings"], [])
        self.assertEqual([c["id"] for c in arena["clear"]], ["probe_linux_memlock_low"])


class UpdaterHygieneTests(unittest.TestCase):
    """Static ordering pins on the four installers: scrub, re-exec, and the new flags."""

    @classmethod
    def setUpClass(cls):
        cls.update_sh = (REPO_ROOT / "update.sh").read_text(encoding="utf-8")
        cls.install_sh = (REPO_ROOT / "install.sh").read_text(encoding="utf-8")
        cls.install_ps1 = (REPO_ROOT / "install.ps1").read_text(encoding="utf-8")
        cls.update_ps1 = (REPO_ROOT / "update.ps1").read_text(encoding="utf-8")

    def test_alias_scrub_runs_before_the_up_to_date_short_circuit(self):
        scrub = self.update_sh.index("# C4.3: scrub before the short-circuit")
        short_circuit = self.update_sh.index('if [ "$CUR_SHA" = "$TARGET_SHA" ]')
        self.assertLess(scrub, short_circuit, "a no-op upgrade must still scrub the pre-v0.3.4 alias")

    def test_scrub_has_exactly_two_call_sites(self):
        # def + the --reconfigure path (which exits before the scrub line) + the scrub line itself:
        # the redundant post-build and dry-run duplicates are gone.
        self.assertEqual(self.update_sh.count("clear_stale_strata_alias"), 3)

    def test_reexec_is_guarded_once_and_cannot_rebuild_restart_or_refetch(self):
        guard = 'if [ "$HEAD_ADVANCED" -eq 1 ] && [ -z "${HG_UPDATER_REEXEC:-}" ] && [ -x "$REPO_DIR/update.sh" ]; then'
        guard_at = self.update_sh.index(guard)
        window = self.update_sh[guard_at:guard_at + 900]
        self.assertIn('HG_UPDATER_REEXEC=1 "$REPO_DIR/update.sh" --skip-fetch --no-restart', window)
        self.assertEqual(self.update_sh.count('HG_UPDATER_REEXEC=1 "$REPO_DIR/update.sh"'), 1)
        self.assertNotIn("--force-rebuild", window)

    def test_reexec_sits_after_the_build_and_before_the_restart_health_gate(self):
        build = self.update_sh.rindex('"${CMAKE_BUILD_CMD[@]}"')  # the real build call, not the dry-run print
        reexec = self.update_sh.index('HG_UPDATER_REEXEC=1 "$REPO_DIR/update.sh"')
        restart = self.update_sh.rindex("systemctl --user restart hydragen.service")  # the final gate
        self.assertLess(build, reexec, "re-exec must not skip the build")
        self.assertLess(reexec, restart, "re-exec must not skip the restart/health gate")

    def test_head_advance_is_captured_right_after_the_checkout(self):
        checkout = self.update_sh.index('git checkout --detach "$TARGET_REF"')
        capture = self.update_sh.index('NEW_SHA="$(git rev-parse HEAD)"')
        use = self.update_sh.index('if [ "$HEAD_ADVANCED" -eq 1 ]')
        self.assertLess(checkout, capture)
        self.assertLess(capture, use)

    def test_bash_scripts_parse(self):
        bash = _find_bash()
        if bash is None:
            self.skipTest("no bash on this host")
        for name in ("install.sh", "update.sh"):
            r = subprocess.run([bash, "-n", str(REPO_ROOT / name)], capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, f"{name}: {r.stdout}{r.stderr}")

    def test_shell_installers_forward_mmproj_and_vision(self):
        self.assertIn('RC_ARGS+=(--mmproj "$MMPROJ_ARG")', self.install_sh)
        self.assertIn('RC_ARGS+=(--vision "$VISION_ARG")', self.install_sh)
        self.assertIn('CFG_CMD+=(--mmproj "$MMPROJ_ARG")', self.update_sh)
        self.assertIn('CFG_CMD+=(--vision "$VISION_ARG")', self.update_sh)
        for text, script in ((self.install_sh, "install.sh"), (self.update_sh, "update.sh")):
            self.assertIn("--vision requires auto|cpu|gpu|off", text, script)

    def test_install_sh_config_reuses_the_configure_posture(self):
        # single source of truth: the fresh-install heredoc asks configure.py for the block
        self.assertIn("import configure as hg_configure", self.install_sh)
        self.assertIn("hg_configure.compute_vision_block", self.install_sh)
        self.assertIn("hg_configure.VISION_ARG_FLAG", self.install_sh)

    def test_powershell_installers_forward_mmproj_and_vision(self):
        for text, script in ((self.install_ps1, "install.ps1"), (self.update_ps1, "update.ps1")):
            self.assertIn('[string]$Mmproj = ""', text, script)
            self.assertIn('ValidateSet("auto", "cpu", "gpu", "off", "")', text, script)
            self.assertIn('if ($Mmproj) { $cfgArgs += @("--mmproj", $Mmproj) }' if script == "update.ps1"
                          else 'if ($Mmproj) { $rcArgs += @("--mmproj", $Mmproj) }', text, script)
        self.assertIn('if ($Vision) { $rcArgs += @("--vision", $Vision) }', self.install_ps1)
        self.assertIn('if ($Vision) { $cfgArgs += @("--vision", $Vision) }', self.update_ps1)
        # fresh install states the lane default explicitly (configure.py reserves a missing flag for
        # preserving an existing config's block)
        self.assertIn('else { $vArgs += @("--vision", "auto") }', self.install_ps1)

    def test_source_build_fallback_builds_the_encoder_in_all_four(self):
        for text, script in ((self.install_sh, "install.sh"), (self.update_sh, "update.sh"),
                             (self.install_ps1, "install.ps1"), (self.update_ps1, "update.ps1")):
            self.assertIn("engine/tools/vision".replace("/", "\\" if script.endswith(".ps1") else "/"), text, script)
            self.assertIn("strata-vision", text, script)
            self.assertIn("STRATA_VISION_CUDA=ON", text, script)
            self.assertIn("STRATA_PORTABLE=ON", text, script)
        self.assertIn("build_strata_vision", self.install_sh)
        self.assertIn("build_strata_vision", self.update_sh)
        self.assertIn("Build-StrataVision", self.install_ps1)
        self.assertIn("Build-StrataVision", self.update_ps1)


class PleSidecarShardBytesTests(_Fixture):
    """v0.3.5 Lane 5b: a sibling --ple-gguf sidecar is excluded from gguf_total_shard_bytes."""

    def _make_weighted_pair(self):
        shard1 = self.make_gguf("Custom-100B-00001-of-00002.gguf")
        shard2 = self.make_gguf("Custom-100B-00002-of-00002.gguf")
        s1_bytes = int(43.8 * 1024 * 1024 * 1024)
        s2_bytes = int(26.8 * 1024 * 1024 * 1024)
        real_stat = Path.stat
        fake_sizes = {shard1.name.lower(): s1_bytes, shard2.name.lower(): s2_bytes}

        def fake_stat(p, *args, **kwargs):
            st = real_stat(p, *args, **kwargs)
            size = fake_sizes.get(p.name.lower())
            if size is not None:
                return SimpleNamespace(st_mode=st.st_mode, st_size=size)
            return st

        return shard1, shard2, s1_bytes, s2_bytes, fake_stat

    def test_ple_gguf_sibling_is_excluded_and_stays_arena_on_64gb_linux(self):
        shard1, shard2, s1_bytes, _s2_bytes, fake_stat = self._make_weighted_pair()
        cfg = self.base_cfg(shard1, args_extra=["--ple-gguf", _posix(shard2)])
        cfg["model_name"] = "custom-100b"
        with mock.patch.object(Path, "stat", fake_stat):
            # A primary shard passed alongside itself in exclude_paths must never exclude itself.
            self.assertEqual(
                configure.gguf_total_shard_bytes(shard1, exclude_paths=[shard1, shard2]),
                s1_bytes,
            )
            decision = self.apply(cfg, ram_mib=62139, platform_name="linux", cohosted=False)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = configure.main([
                    "--gguf", _posix(shard1),
                    "--ple-gguf", _posix(shard2),
                    "--ram-mib", "62139",
                    "--platform", "linux",
                ])
        self.assertEqual(decision["gguf_total_bytes"], s1_bytes)
        self.assertEqual(decision["tier"], "100b")
        self.assertTrue(decision["dedicated_exempt"])
        self.assertNotIn("HG_HOST_EXPERT_MODE", cfg["env"])
        self.assertEqual(rc, 0)
        cli = json.loads(out.getvalue())
        self.assertEqual(cli["gguf_total_bytes"], s1_bytes)
        self.assertNotIn("HG_HOST_EXPERT_MODE", cli["env"])

    def test_without_ple_gguf_sibling_shards_still_sum_to_hybrid(self):
        shard1, _shard2, s1_bytes, s2_bytes, fake_stat = self._make_weighted_pair()
        cfg = self.base_cfg(shard1)
        cfg["model_name"] = "custom-100b"
        with mock.patch.object(Path, "stat", fake_stat):
            decision = self.apply(cfg, ram_mib=62139, platform_name="linux", cohosted=False)
        self.assertEqual(decision["gguf_total_bytes"], s1_bytes + s2_bytes)
        self.assertEqual(decision["tier"], "100b")
        self.assertFalse(decision["dedicated_exempt"])
        self.assertEqual(cfg["env"].get("HG_HOST_EXPERT_MODE"), "hybrid")


if __name__ == "__main__":
    unittest.main()
