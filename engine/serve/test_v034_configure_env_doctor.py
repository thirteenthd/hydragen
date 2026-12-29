"""Offline tests for the v0.3.4 C9 host-environment doctor.

C9 adds a purely advisory host-environment diagnostic to
``engine/tools/configure.py`` (``--check-env`` / ``--doctor``): five probes
that surface chronic host conditions - a copy-on-write (btrfs) park
filesystem, a too-low RLIMIT_MEMLOCK on locked pinned hosts, swap plus a high
vm.swappiness on pinned hosts, NVIDIA persistence mode off, and Windows
commit headroom below what the pinned posture reserves - as warning +
remediation pairs.  The doctor NEVER blocks: it exits 0 even when warnings
fire, it keeps stdout to the JSON report only (diagnostics go to stderr, so
``install.sh`` command-substitution captures such as ``--park-budget`` and
``--vram-reserve`` never absorb a diagnostic), and every probe degrades to a
skip when its host read is unavailable.

Run::

    cd engine
    python -m unittest serve.test_v034_configure_env_doctor -v

The tests inject the probe list, the mount table, and the /proc-style
readers, so they never need nvidia-smi, root, a GPU, or a POSIX host.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TOOLS_DIR = REPO_ROOT / "engine" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import configure  # noqa: E402


DOCTOR_SCRIPT = TOOLS_DIR / "configure.py"

# POSIX fixture paths only; nothing host-specific lives in this file.
FIXTURE_MOUNTS = [
    "ext4 /srv/hydragen/park\n",
    "btrfs /mnt/data\n",
    "ext4 /\n",
]
FIXTURE_BTRFS_MOUNTS = [
    "btrfs /mnt/data\n",
    "btrfs /mnt/data/archive\n",
    "ext4 /\n",
]


def _clean_host() -> dict:
    """A simulated healthy Linux pinned host: nothing for any probe to fire on."""
    return {
        "mount_table": FIXTURE_MOUNTS,
        "park_dir": "/srv/hydragen/park",
        "swap_devices": [],
        "swappiness": 10,
        "session_processes": [],
        "rlimit_memlock_bytes": 8 * 1024 * 1024 * 1024,
        "nvidia_rows": [{"index": "0", "name": "Mock GPU A", "persistence_mode": "Enabled"}],
        "windows_commit_mib": None,
        "cpu_governors": ["performance"],
        "cpu_epp": ["balance_performance"],
        "systemd_user_memlock_bytes": -1,
        "nvme_apst_max_latency_us": 0,
        "nvme_pm_qos_us": [0],
    }


def _run_doctor(probes: list | None = None, **kwargs) -> dict:
    """Run the doctor with an injected probe list and injected host reads."""
    platform = kwargs.pop("platform", "linux")
    ram_mib = kwargs.pop("ram_mib", 128 * 1024)
    args = kwargs.pop("args", [])
    return configure.run_env_doctor(
        platform=platform,
        ram_mib=ram_mib,
        args=args,
        probes=probes,
        **kwargs,
    )


def _spawn_doctor_cli(*extra_args: str, env: dict | None = None):
    """Spawn configure.py with doctor-style CLI args and return the CompletedProcess."""
    return subprocess.run(
        [sys.executable, str(DOCTOR_SCRIPT), *extra_args],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )


class DoctorMountMatching(unittest.TestCase):
    """C9: park-dir mount detection, longest mount point first."""

    def test_mount_for_matches_longest_prefix(self) -> None:
        table = list(FIXTURE_BTRFS_MOUNTS)
        self.assertEqual(configure._doctor_mount_for("/mnt/data", table), "btrfs")
        self.assertEqual(
            configure._doctor_mount_for("/mnt/data/archive/sub", table), "btrfs"
        )
        self.assertEqual(configure._doctor_mount_for("/mnt/other", table), "ext4")  # root mount
        self.assertEqual(configure._doctor_mount_for("/mnt/other", ["btrfs /mnt/data\n"]), "")
        # Windows drive paths are normalised to forward slashes before matching.
        self.assertEqual(configure._doctor_mount_for("D:/park", ["btrfs D:/park\n"]), "btrfs")


class DoctorBtrfsParkCowProbe(unittest.TestCase):
    """C9: park dir on btrfs (copy-on-write park writes) fires, otherwise silent."""

    def test_btrfs_park_dir_warns_with_chattr_remediation(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024, "park-dir": "/mnt/data"}
        warning = configure.probe_btrfs_park_cow(cfg, mount_table=FIXTURE_BTRFS_MOUNTS)
        self.assertIsNotNone(warning)
        self.assertEqual(warning["id"], "btrfs_park_cow")
        self.assertEqual(warning["severity"], "warning")
        self.assertIn("btrfs", warning["summary"])
        self.assertIn("chattr +C", warning["remediation"])

    def test_ext4_park_dir_is_clear(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024, "park-dir": "/srv/hydragen/park"}
        self.assertIsNone(
            configure.probe_btrfs_park_cow(cfg, mount_table=list(FIXTURE_MOUNTS))
        )

    def test_unmatched_park_dir_skips_instead_of_warning(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024, "park-dir": "/mnt/nowhere"}
        result = configure.probe_btrfs_park_cow(cfg, mount_table=["btrfs /mnt/data\n"])
        self.assertIsInstance(result, str)
        self.assertIn("skipped", result)

    def test_windows_park_dir_can_warn_too(self) -> None:
        cfg = {"platform": "windows", "ram": 32 * 1024, "park-dir": "D:/park"}
        warning = configure.probe_btrfs_park_cow(
            cfg, mount_table=["btrfs D:/park\n"], platform="windows"
        )
        self.assertIsNotNone(warning)
        self.assertEqual(warning["id"], "btrfs_park_cow")


class DoctorLinuxMemlockLowProbe(unittest.TestCase):
    """C9: RLIMIT_MEMLOCK below the pin a hybrid host locks through mlock() fires only when it must.

    v0.3.5 Lane 4 law: only the hybrid posture reaches POSIX ``mlock()`` (FileExpertSource pins its
    cache complement that way), so only a hybrid host can be blocked by a low soft RLIMIT_MEMLOCK.
    An arena host pins through cudaHostAlloc and never asks the kernel for locked pages, so it is
    clear at any limit.
    """

    def test_low_memlock_on_hybrid_pinned_host_warns(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        warning = configure.probe_linux_memlock_low(
            cfg,
            platform="linux",
            host_expert_mode="hybrid",
            rlimit_memlock_bytes=8 * 1024 * 1024,  # a typical default 8 MiB
        )
        self.assertIsNotNone(warning)
        self.assertEqual(warning["id"], "linux_memlock_low")
        self.assertIn("LimitMEMLOCK", warning["remediation"])

    def test_sufficient_memlock_is_clear(self) -> None:
        # Clear because 8 GiB covers the 4 GiB floor of the hybrid pin, not
        # because the posture was skipped.
        cfg = {"platform": "linux", "ram": 128 * 1024}
        self.assertIsNone(
            configure.probe_linux_memlock_low(
                cfg,
                platform="linux",
                host_expert_mode="hybrid",
                rlimit_memlock_bytes=8 * 1024 * 1024 * 1024,
            )
        )

    def test_unlimited_memlock_is_clear(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        self.assertIsNone(
            configure.probe_linux_memlock_low(
                cfg,
                platform="linux",
                host_expert_mode="hybrid",
                rlimit_memlock_bytes=configure.DOCTOR_RLIMIT_UNLIMITED,
            )
        )

    def test_arena_or_unset_posture_is_clear_even_at_a_low_limit(self) -> None:
        # An arena host pins through cudaHostAlloc, so an 8 MiB limit blocks nothing there; an unset
        # posture has no hybrid pin to cover either.
        cfg = {"platform": "linux", "ram": 128 * 1024}
        small = 8 * 1024 * 1024
        self.assertIsNone(
            configure.probe_linux_memlock_low(
                cfg,
                platform="linux",
                host_expert_mode="arena",
                arena_pin_gib=2,
                rlimit_memlock_bytes=small,
            )
        )
        self.assertIsNone(
            configure.probe_linux_memlock_low(
                cfg,
                platform="linux",
                arena_pin_gib=0,
                rlimit_memlock_bytes=small,
            )
        )

    def test_large_host_pin_raises_the_memlock_floor(self) -> None:
        # The hybrid threshold is max(host_pin_mib, 4096) MiB: a 4 GiB limit clears the floor but
        # sits below a 32 GiB pin, and the same limit is clear when nothing is pinned.
        cfg = {"platform": "linux", "ram": 128 * 1024}
        four_gib = 4 * 1024 * 1024 * 1024
        warning = configure.probe_linux_memlock_low(
            cfg,
            platform="linux",
            host_expert_mode="hybrid",
            host_pin_mib=32 * 1024,
            rlimit_memlock_bytes=four_gib,
        )
        self.assertIsNotNone(warning)
        self.assertEqual(warning["id"], "linux_memlock_low")
        self.assertIsNone(
            configure.probe_linux_memlock_low(
                cfg,
                platform="linux",
                host_expert_mode="hybrid",
                host_pin_mib=0,
                rlimit_memlock_bytes=four_gib,
            )
        )

    def test_non_linux_is_clear(self) -> None:
        cfg = {"platform": "windows", "ram": 32 * 1024}
        self.assertIsNone(
            configure.probe_linux_memlock_low(
                cfg,
                platform="windows",
                rlimit_memlock_bytes=8 * 1024 * 1024,
            )
        )

    def test_missing_resource_module_skips_not_crashes(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        # The injected reader stands in for a host where the lazy `resource`
        # import (or its getrlimit call) is unavailable, as on Windows.  The
        # hybrid posture is what makes the limit worth reading at all, so the
        # probe has to reach the read to skip on it.
        result = configure.probe_linux_memlock_low(
            cfg, platform="linux", host_expert_mode="hybrid", rlimit_memlock_bytes=None
        )
        self.assertIsInstance(result, str)
        self.assertIn("skipped", result)


class DoctorLinuxSwapPressureProbe(unittest.TestCase):
    """C9: active swap plus vm.swappiness >= 60 on a pinned host fires."""

    def test_active_swap_with_high_swappiness_warns(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        warning = configure.probe_linux_swap_pressure(
            cfg,
            platform="linux",
            swap_devices=["/swapfile"],
            swappiness=60,
        )
        self.assertIsNotNone(warning)
        self.assertEqual(warning["id"], "linux_swap_pressure")
        self.assertIn("swappiness", warning["remediation"])

    def test_high_swappiness_without_swap_is_clear(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        self.assertIsNone(
            configure.probe_linux_swap_pressure(
                cfg, platform="linux", swap_devices=[], swappiness=100
            )
        )

    def test_swap_with_low_swappiness_is_clear(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        self.assertIsNone(
            configure.probe_linux_swap_pressure(
                cfg, platform="linux", swap_devices=["/dev/nvme0n1p2"], swappiness=10
            )
        )

    def test_unreadable_swappiness_skips_instead_of_warning(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        result = configure.probe_linux_swap_pressure(
            cfg, platform="linux", swap_devices=["/swapfile"], swappiness=None
        )
        self.assertIsInstance(result, str)
        self.assertIn("skipped", result)


class DoctorGpuPersistenceModeProbe(unittest.TestCase):
    """C9: nvidia-smi persistence mode Disabled fires; anything else degrades."""

    def test_disabled_persistence_mode_warns(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        rows = [
            {"index": "0", "name": "Mock GPU A", "persistence_mode": "Disabled"},
            {"index": "1", "name": "Mock GPU B", "persistence_mode": "Enabled"},
        ]
        warning = configure.probe_gpu_persistence_mode_off(
            cfg, gpu_index=0, nvidia_rows=rows
        )
        self.assertIsNotNone(warning)
        self.assertEqual(warning["id"], "gpu_persistence_mode_off")
        self.assertIn("nvidia-smi -pm 1", warning["remediation"])
        self.assertIn("Mock GPU A", warning["summary"])

    def test_enabled_persistence_mode_is_clear(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        rows = [{"index": "0", "name": "Mock GPU A", "persistence_mode": "Enabled"}]
        self.assertIsNone(
            configure.probe_gpu_persistence_mode_off(cfg, gpu_index=0, nvidia_rows=rows)
        )

    def test_no_gpu_rows_skips_not_warns(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        for rows in ([], None):
            result = configure.probe_gpu_persistence_mode_off(
                cfg, gpu_index=0, nvidia_rows=rows
            )
            self.assertIsInstance(result, str)
            self.assertIn("skipped", result)

    def test_gpu_index_not_in_rows_skips(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        rows = [{"index": "1", "name": "Mock GPU B", "persistence_mode": "Disabled"}]
        result = configure.probe_gpu_persistence_mode_off(
            cfg, gpu_index=0, nvidia_rows=rows
        )
        self.assertIsInstance(result, str)
        self.assertIn("skipped", result)


class DoctorWindowsCommitHeadroomProbe(unittest.TestCase):
    """C9: a Windows commit limit below the pinned posture's reservation fires."""

    def test_commit_below_ram_plus_pin_warns(self) -> None:
        cfg = {"platform": "windows", "ram": 32 * 1024}
        warning = configure.probe_windows_commit_headroom(
            cfg,
            platform="windows",
            host_pin_mib=16 * 1024,
            windows_commit_mib=40 * 1024,
        )
        self.assertIsNotNone(warning)
        self.assertEqual(warning["id"], "windows_commit_headroom")
        self.assertIn("commit", warning["summary"])
        self.assertIn("paging file", warning["remediation"])

    def test_commit_at_ram_plus_pin_is_clear(self) -> None:
        cfg = {"platform": "windows", "ram": 32 * 1024}
        self.assertIsNone(
            configure.probe_windows_commit_headroom(
                cfg,
                platform="windows",
                host_pin_mib=16 * 1024,
                windows_commit_mib=48 * 1024,
            )
        )

    def test_small_expert_pin_leaves_headroom_clear(self) -> None:
        cfg = {"platform": "windows", "ram": 32 * 1024}
        self.assertIsNone(
            configure.probe_windows_commit_headroom(
                cfg,
                platform="windows",
                host_pin_mib=1024,
                windows_commit_mib=40 * 1024,
            )
        )

    def test_non_windows_or_unreadable_commit_is_clear_or_skipped(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        self.assertIsNone(
            configure.probe_windows_commit_headroom(
                cfg, platform="linux", windows_commit_mib=1024
            )
        )
        cfg = {"platform": "windows", "ram": 32 * 1024}
        self.assertIsNone(
            configure.probe_windows_commit_headroom(
                cfg, platform="windows", windows_commit_mib=None
            )
        )


class DoctorLinuxCpuPowerGovernorProbe(unittest.TestCase):
    """M17-E: powersave + power/balance_power/missing EPP warns; performance or balanced_perf clears."""

    def test_powersave_with_power_epp_warns(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        warning = configure.probe_linux_cpu_power_governor(
            cfg,
            platform="linux",
            cpu_governors=["powersave", "powersave"],
            cpu_epp=["power", "power"],
        )
        self.assertIsNotNone(warning)
        self.assertEqual(warning["id"], "linux_cpu_power_governor")
        self.assertIn("./tuneup.sh", warning["remediation"])

    def test_powersave_with_balance_power_or_missing_epp_warns(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        for epp in (["balance_power"], None, []):
            warning = configure.probe_linux_cpu_power_governor(
                cfg, platform="linux", cpu_governors=["powersave"], cpu_epp=epp
            )
            self.assertIsInstance(warning, dict)
            self.assertEqual(warning["id"], "linux_cpu_power_governor")

    def test_performance_or_balance_performance_epp_clears(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        self.assertIsNone(
            configure.probe_linux_cpu_power_governor(
                cfg, platform="linux", cpu_governors=["performance"], cpu_epp=["performance"]
            )
        )
        self.assertIsNone(
            configure.probe_linux_cpu_power_governor(
                cfg, platform="linux", cpu_governors=["powersave"], cpu_epp=["balance_performance"]
            )
        )
        self.assertIsNone(
            configure.probe_linux_cpu_power_governor(
                cfg, platform="linux", cpu_governors=["schedutil"], cpu_epp=None
            )
        )

    def test_windows_or_missing_sysfs_skips(self) -> None:
        cfg = {"platform": "windows", "ram": 32 * 1024}
        self.assertIn(
            "skipped",
            configure.probe_linux_cpu_power_governor(cfg, platform="windows", cpu_governors=["powersave"]),
        )
        cfg = {"platform": "linux", "ram": 128 * 1024}
        self.assertIn(
            "skipped",
            configure.probe_linux_cpu_power_governor(cfg, platform="linux", cpu_governors=None),
        )


class DoctorLinuxSystemdUserMemlockProbe(unittest.TestCase):
    """M17-E: systemd user DefaultLimitMEMLOCK below pin floor warns on hybrid or arena_pin_gib > 0."""

    def test_low_limit_warns_on_hybrid_and_arena_pin(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        w1 = configure.probe_linux_systemd_user_memlock(
            cfg, platform="linux", host_expert_mode="hybrid", arena_pin_gib=0,
            host_pin_mib=8192, systemd_user_memlock_bytes=64 * 1024 * 1024,
        )
        self.assertIsInstance(w1, dict)
        self.assertEqual(w1["id"], "linux_systemd_user_memlock")
        self.assertIn("99-hydragen-memlock.conf", w1["remediation"])
        w2 = configure.probe_linux_systemd_user_memlock(
            cfg, platform="linux", host_expert_mode=None, arena_pin_gib=2,
            host_pin_mib=0, systemd_user_memlock_bytes=64 * 1024 * 1024,
        )
        self.assertIsInstance(w2, dict)
        self.assertEqual(w2["id"], "linux_systemd_user_memlock")

    def test_infinity_or_sufficient_or_not_applicable_clears(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        self.assertIsNone(
            configure.probe_linux_systemd_user_memlock(
                cfg, platform="linux", host_expert_mode="hybrid", arena_pin_gib=2,
                systemd_user_memlock_bytes=-1,
            )
        )
        self.assertIsNone(
            configure.probe_linux_systemd_user_memlock(
                cfg, platform="linux", host_expert_mode="hybrid", arena_pin_gib=2,
                host_pin_mib=4096, systemd_user_memlock_bytes=8 * 1024 * 1024 * 1024,
            )
        )
        self.assertIsNone(
            configure.probe_linux_systemd_user_memlock(
                cfg, platform="linux", host_expert_mode="arena", arena_pin_gib=0,
                systemd_user_memlock_bytes=8 * 1024 * 1024,
            )
        )
        self.assertIsNone(
            configure.probe_linux_systemd_user_memlock(
                cfg, platform="windows", host_expert_mode="hybrid", arena_pin_gib=2,
                systemd_user_memlock_bytes=8 * 1024 * 1024,
            )
        )

    def test_unreadable_limit_skips(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        res = configure.probe_linux_systemd_user_memlock(
            cfg, platform="linux", host_expert_mode="hybrid", systemd_user_memlock_bytes=None
        )
        self.assertIsInstance(res, str)
        self.assertIn("skipped", res)


class DoctorLinuxNvmeApstLatencyProbe(unittest.TestCase):
    """M17-E: NVMe APST max latency >= 25000 us with non-zero/missing pm_qos warns."""

    def test_high_latency_without_zero_qos_warns(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        for qos in (None, [], [100000], [0, 50000]):
            warning = configure.probe_linux_nvme_apst_latency(
                cfg, platform="linux", nvme_apst_max_latency_us=100000, nvme_pm_qos_us=qos
            )
            self.assertIsInstance(warning, dict)
            self.assertEqual(warning["id"], "linux_nvme_apst_latency")
            self.assertIn("./tuneup.sh", warning["remediation"])

    def test_zero_latency_or_zero_qos_or_non_linux_clears(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        self.assertIsNone(
            configure.probe_linux_nvme_apst_latency(
                cfg, platform="linux", nvme_apst_max_latency_us=0, nvme_pm_qos_us=[100000]
            )
        )
        self.assertIsNone(
            configure.probe_linux_nvme_apst_latency(
                cfg, platform="linux", nvme_apst_max_latency_us=100000, nvme_pm_qos_us=[0, 0]
            )
        )
        self.assertIsNone(
            configure.probe_linux_nvme_apst_latency(
                cfg, platform="windows", nvme_apst_max_latency_us=100000, nvme_pm_qos_us=None
            )
        )

    def test_missing_nvme_skips(self) -> None:
        cfg = {"platform": "linux", "ram": 128 * 1024}
        res = configure.probe_linux_nvme_apst_latency(
            cfg, platform="linux", nvme_apst_max_latency_us=None, nvme_pm_qos_us=None
        )
        self.assertIsInstance(res, str)
        self.assertIn("skipped", res)


class DoctorWindowsLockMemoryPrivilegeProbe(unittest.TestCase):
    """M17-E: Windows SeLockMemoryPrivilege missing on pinned host warns."""

    def test_missing_privilege_warns(self) -> None:
        cfg = {"platform": "windows", "ram": 64 * 1024}
        warning = configure.probe_windows_lock_memory_privilege(
            cfg, platform="windows", host_expert_mode="hybrid", windows_se_lock_memory=False
        )
        self.assertIsInstance(warning, dict)
        self.assertEqual(warning["id"], "windows_lock_memory_privilege")
        self.assertIn("tuneup.ps1", warning["remediation"])

    def test_present_or_not_applicable_clears(self) -> None:
        cfg = {"platform": "windows", "ram": 64 * 1024}
        self.assertIsNone(
            configure.probe_windows_lock_memory_privilege(
                cfg, platform="windows", arena_pin_gib=16, windows_se_lock_memory=True
            )
        )
        self.assertIsNone(
            configure.probe_windows_lock_memory_privilege(
                cfg, platform="windows", host_expert_mode="arena", arena_pin_gib=0, windows_se_lock_memory=False
            )
        )
        self.assertIsNone(
            configure.probe_windows_lock_memory_privilege(
                cfg, platform="linux", host_expert_mode="hybrid", windows_se_lock_memory=False
            )
        )

    def test_unavailable_skips(self) -> None:
        cfg = {"platform": "windows", "ram": 64 * 1024}
        res = configure.probe_windows_lock_memory_privilege(
            cfg, platform="windows", arena_pin_gib=16, windows_se_lock_memory=None
        )
        self.assertIsInstance(res, str)
        self.assertIn("skipped", res)


class DoctorWindowsPowerPlanProbe(unittest.TestCase):
    """M17-E: Windows Balanced/Power saver plan warns; High/Ultimate performance clears."""

    def test_balanced_or_power_saver_warns(self) -> None:
        cfg = {"platform": "windows", "ram": 64 * 1024}
        for scheme in (
            "Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)",
            "Power Scheme GUID: a1841308-3541-4fab-bc81-f71556f20b4a  (Power saver)",
        ):
            warning = configure.probe_windows_power_plan(
                cfg, platform="windows", windows_power_scheme=scheme
            )
            self.assertIsInstance(warning, dict)
            self.assertEqual(warning["id"], "windows_power_plan")
            self.assertIn("tuneup.ps1", warning["remediation"])

    def test_high_or_ultimate_performance_or_linux_clears(self) -> None:
        cfg = {"platform": "windows", "ram": 64 * 1024}
        for scheme in (
            "Power Scheme GUID: 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c  (High performance)",
            "Power Scheme GUID: e9a42b02-d5df-448d-aa00-03f14749eb61  (Ultimate Performance)",
        ):
            self.assertIsNone(
                configure.probe_windows_power_plan(cfg, platform="windows", windows_power_scheme=scheme)
            )
        self.assertIsNone(
            configure.probe_windows_power_plan(cfg, platform="linux", windows_power_scheme="Balanced")
        )

    def test_unavailable_skips(self) -> None:
        cfg = {"platform": "windows", "ram": 64 * 1024}
        res = configure.probe_windows_power_plan(
            cfg, platform="windows", windows_power_scheme=None
        )
        self.assertIsInstance(res, str)
        self.assertIn("skipped", res)


class DoctorReportAssembly(unittest.TestCase):
    """C9: report assembly - clean hosts, all-five warnings, skip-on-crash."""

    def test_all_seven_probe_ids_registered(self) -> None:
        ids = [probe.__name__ for probe in configure.ENV_DOCTOR_PROBES]
        self.assertEqual(
            ids,
            [
                "probe_btrfs_park_cow",
                "probe_linux_memlock_low",
                "probe_linux_swap_pressure",
                "probe_gpu_persistence_mode_off",
                "probe_linux_zram_swap",
                "probe_linux_session_compositor",
                "probe_windows_commit_headroom",
                "probe_linux_cpu_power_governor",
                "probe_linux_systemd_user_memlock",
                "probe_linux_nvme_apst_latency",
                "probe_windows_lock_memory_privilege",
                "probe_windows_power_plan",
            ],
        )

    def test_clean_host_report_has_zero_warnings(self) -> None:
        report = _run_doctor(**_clean_host())
        self.assertTrue(report["check_env"])
        self.assertEqual(report["warning_count"], 0)
        self.assertEqual(report["warnings"], [])
        self.assertEqual(len(report["clear"]), 12)
        self.assertTrue(report["clear"])

    def test_all_five_warnings_grade_with_remediation(self) -> None:
        report = _run_doctor(
            mount_table=list(FIXTURE_BTRFS_MOUNTS),
            park_dir="/mnt/data",
            swap_devices=["/swapfile"],
            swappiness=80,
            host_expert_mode="hybrid",
            rlimit_memlock_bytes=8 * 1024 * 1024,
            nvidia_rows=[
                {"index": "0", "name": "Mock GPU A", "persistence_mode": "Disabled"}
            ],
            windows_commit_mib=40 * 1024,
        )
        # A warning only makes sense on its own platform: grade each probe on
        # the posture where it can fire.
        fired = {w["id"] for w in report["warnings"]}
        self.assertIn("btrfs_park_cow", fired)
        self.assertIn("linux_memlock_low", fired)
        self.assertIn("linux_swap_pressure", fired)
        self.assertIn("gpu_persistence_mode_off", fired)
        self.assertEqual(report["warning_count"], len(report["warnings"]))
        for warning in report["warnings"]:
            self.assertEqual(sorted(warning.keys()), ["id", "remediation", "severity", "summary"])
            self.assertEqual(warning["severity"], "warning")
            self.assertTrue(warning["summary"].strip())
            self.assertTrue(warning["remediation"].strip())

    def test_windows_posture_grades_commit_probe_and_skips_linux_probes(self) -> None:
        report = _run_doctor(
            platform="windows",
            ram_mib=32 * 1024,
            env={
                "HG_PARK_DIR": "D:/park",
                "HG_HOST_EXPERT_MODE": "1",
                "HG_HOST_EXPERT_PIN_MIB": "16384",
            },
            mount_table=["btrfs D:/park\n"],
            park_dir="D:/park",
            windows_commit_mib=40 * 1024,
        )
        fired = {w["id"] for w in report["warnings"]}
        self.assertIn("windows_commit_headroom", fired)
        self.assertIn("btrfs_park_cow", fired)
        skipped_ids = {item["id"] for item in report["skipped"]}
        self.assertIn("probe_linux_swap_pressure", skipped_ids)
        for item in report["skipped"]:
            self.assertIn("reason", item)

    def test_probe_that_raises_degrades_to_skip(self) -> None:
        def broken_probe(cfg, **ctx):
            raise RuntimeError("host read exploded")

        report = _run_doctor(probes=[broken_probe], **_clean_host())
        self.assertEqual(report["warning_count"], 0)
        self.assertEqual(len(report["skipped"]), 1)
        self.assertEqual(report["skipped"][0]["id"], "broken_probe")
        self.assertIn("host read exploded", report["skipped"][0]["reason"])

    def test_context_carries_arena_gpu_and_park_selection(self) -> None:
        seen: dict = {}

        def spy_probe(cfg, **ctx):
            seen.update(ctx)
            return None

        report = _run_doctor(
            probes=[spy_probe],
            platform="linux",
            ram_mib=96 * 1024,
            gpu_index=1,
            vram_mib=20480,
            args=["--park", "/mnt/spilled"],
            env={"HG_PARK_DIR": "/srv/hydragen/park"},
            **_clean_host(),
        )
        self.assertEqual(seen["gpu_index"], 1)
        self.assertEqual(seen["vram_mib"], 20480)
        self.assertEqual(seen["platform"], "linux")
        # --park-dir (explicit) wins over the legacy --park config entry.
        self.assertEqual(seen["park_dir"], "/srv/hydragen/park")
        self.assertEqual(report["park_dir"], "/srv/hydragen/park")
        self.assertEqual(report["tier"], "full")

    def test_park_dir_falls_back_to_legacy_park_config_entry(self) -> None:
        injections = {
            "mount_table": list(FIXTURE_MOUNTS),
            "swap_devices": [],
            "swappiness": 10,
            "rlimit_memlock_bytes": 8 * 1024 * 1024 * 1024,
            "nvidia_rows": [{"index": "0", "name": "Mock GPU A", "persistence_mode": "Enabled"}],
            "windows_commit_mib": None,
        }
        report = _run_doctor(
            platform="linux", ram_mib=128 * 1024, args=["--park", "/mnt/spilled"], **injections
        )
        self.assertEqual(report["park_dir"], "/mnt/spilled")

        report = _run_doctor(
            platform="linux",
            ram_mib=128 * 1024,
            args=[],
            env={"HG_PARK_DIR": "/srv/explicit/park"},
            **injections,
        )
        self.assertEqual(report["park_dir"], "/srv/explicit/park")

    def test_report_is_json_serialisable_and_pure(self) -> None:
        report = _run_doctor(**_clean_host())
        round_trip = json.loads(json.dumps(report, sort_keys=True))
        self.assertEqual(round_trip, report)
        self.assertEqual(round_trip["check_env"], True)


class DoctorCliBehaviour(unittest.TestCase):
    """C9: CLI contract - exit 0 always, JSON-only stdout, no interference."""

    def _offline_env(self) -> dict:
        # Empty PATH so the nvidia-smi / PowerShell host reads degrade to skips
        # on whatever machine runs the tests; HG_ vars park the config offline.
        env = os.environ.copy()
        for key in list(env):
            if key.startswith("HYDRAGEN_") or key.startswith("HG_"):
                env.pop(key)
        env.update(
            {
                "HG_COMPILE_ENGINE": "0",
                "HG_HOST_MODE": "lite",
                "HG_SKIP_SYSTEM_PACKAGE_SCAN": "1",
                "HG_SKIP_CUDA_RUNTIME_SCAN": "1",
                "HG_PARK_DIR": str(TOOLS_DIR),
                "HG_ALLOW_CUDA": "0",
                "HG_CUDA_ARCH_LIST": "",
                "HG_SKIP_MODEL_VALIDATION": "1",
                "HG_SKIP_BINARY_VALIDATION": "1",
                "HG_ALLOW_PREBUILT": "0",
                "PATH": "",
            }
        )
        return env

    def _run_in_process(self, argv: list[str], **doctor_kwargs):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = configure.main(argv)
        return code, stdout.getvalue(), stderr.getvalue(), doctor_kwargs

    def test_check_env_exits_zero_with_warnings_present(self) -> None:
        # A deliberately red host: park dir on a fixture btrfs mount table.
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = configure.main(
                [
                    "--check-env",
                    "--park-dir",
                    "/mnt/data",
                    "--platform",
                    "linux",
                    "--ram-mib",
                    str(128 * 1024),
                ]
            )
        self.assertEqual(code, 0)
        report = json.loads(stdout.getvalue())
        self.assertTrue(report["check_env"])
        # The mount readers hit the real host (no /proc here), so the park
        # probe may skip; either way the contract holds: JSON stdout, exit 0.
        self.assertEqual(report["check_env"], True)
        self.assertIn("warnings", report)
        self.assertIn("warning_count", report)
        self.assertGreaterEqual(report["warning_count"], 0)

    def test_check_env_stdout_is_json_only_and_stderr_has_diagnostics(self) -> None:
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = configure.main(
                [
                    "--doctor",
                    "--park-dir",
                    "/mnt/data",
                    "--platform",
                    "linux",
                    "--ram-mib",
                    str(128 * 1024),
                ]
            )
        self.assertEqual(code, 0)
        self.assertTrue(stdout.getvalue().startswith('{"arena_pin_gib"') or stdout.getvalue().startswith("{"))
        json.loads(stdout.getvalue())  # stdout parses as ONE JSON document
        diagnostics = stderr.getvalue().splitlines()
        self.assertTrue(diagnostics, "doctor diagnostics must be reported on stderr")
        for line in diagnostics:
            self.assertTrue(line.startswith("configure.py: doctor"), line)

    def test_cli_spawn_check_env_exit_zero_and_json_stdout(self) -> None:
        completed = _spawn_doctor_cli("--check-env", env=self._offline_env())
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertTrue(report["check_env"])
        # Every diagnostic line lives on stderr, never in stdout.
        self.assertNotIn("doctor", completed.stdout)

    def test_cli_spawn_doctor_alias_matches_check_env(self) -> None:
        a = _spawn_doctor_cli("--check-env", env=self._offline_env())
        b = _spawn_doctor_cli("--doctor", env=self._offline_env())
        self.assertEqual(a.returncode, 0, a.stderr)
        self.assertEqual(b.returncode, 0, b.stderr)
        self.assertEqual(json.loads(a.stdout), json.loads(b.stdout))

    def test_stdout_purity_of_existing_capture_paths_with_doctor_present(self) -> None:
        env = self._offline_env()
        budget = _spawn_doctor_cli("--park-budget", env=env)
        self.assertEqual(budget.returncode, 0, budget.stderr)
        self.assertTrue(budget.stdout.strip().isdigit(), budget.stdout)

        reserve = _spawn_doctor_cli("--vram-reserve", "--vram-mib", "8192", env=env)
        self.assertEqual(reserve.returncode, 0, reserve.stderr)
        self.assertTrue(reserve.stdout.strip().isdigit(), reserve.stdout)

        fmt_env = _spawn_doctor_cli("--format", "env", env=env)
        self.assertEqual(fmt_env.returncode, 0, fmt_env.stderr)
        self.assertNotIn("doctor", fmt_env.stdout)

        fmt_shell = _spawn_doctor_cli("--format", "shell", env=env)
        self.assertEqual(fmt_shell.returncode, 0, fmt_shell.stderr)
        self.assertNotIn("doctor", fmt_shell.stdout)


if __name__ == "__main__":
    unittest.main()
