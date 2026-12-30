#!/usr/bin/env python3
"""Host-RAM-aware expert-tier configurator for HydraGen (Python stdlib only).

Implements the v0.3.3 Stage C pinning law plus the v0.3.4 C1 amendment (a 64 GB
class Linux dedicated server running an IQ3_XXS-class 100B model keeps the
engine's own ``arena`` posture instead of a hybrid host-expert override),
hardware/policy helpers, STRP validation, model-switching ``--reconfigure``,
``--verify`` health + 16-token chat completion smoke check, and the v0.3.4 C9
host-environment doctor (``--check-env`` / ``--doctor``): seven advisory probes over
the host the engine boots on, each one degrading to "no warning" when the tool or
``/proc`` path it needs is absent, remediation in every warning, exit 0 always.

Engine anchors (verified in this tree):
  - ``engine/include/hydragen/hg_env.hpp:132`` defaults ``HG_HOST_EXPERT_MODE``
    to ``"arena"``.  At ``"arena"`` the ``FileExpertSource`` is never
    constructed, so ``HG_HOST_EXPERT_PIN_MIB`` is inert unless
    ``HG_HOST_EXPERT_MODE`` is explicitly written.
  - ``engine/src/hydragen/hydragen_serve.cpp:5287-5294`` reads
    ``HG_HOST_EXPERT_MODE`` unconditionally and refuses boot with exit code 3
    on any value outside ``arena|hybrid|mmap``.
  - ``engine/src/core/expert_cache.cpp:184-224`` defines the ``STRP`` v1
    expert-profile header (``4B magic + 5x uint32 LE + n_ranked * 4B``).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "hydragen.json"

MIB_BYTES = 1024 * 1024
GIB_BYTES = 1024 * 1024 * 1024
TIER_100B_MIN_SHARD_BYTES = 32 * GIB_BYTES

MMAP_CEILING_MIB = 24576
CEILING_35B_MIB = 56000
CEILING_100B_MIB = 88000

# v0.3.4 C1: a dedicated Linux server in the 64 GB class (58000 MiB measured RAM
# or more) running an IQ3_XXS-class 100B model keeps the engine's own ``arena``
# posture: the weights plus the expert cache fit alongside the host's own work, so
# a hybrid pin would only move work the engine was never short of.  A co-hosted
# desktop (a display, other services) is below this line for a reason, so it keeps
# the v0.3.3 hybrid override; --cohosted says so explicitly.
LINUX_DEDICATED_100B_MIN_RAM_MIB = 58000
# IQ3_XXS-class 100B shards on disk: 100B parameters at ~3.5 bytes-per-weight lands
# near 45 GiB (Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS is 2 shards).  Above this cap the
# quantization is heavier (IQ3_S and up), the model does not fit in a 64 GB host
# alongside anything else, and the hybrid pin stays.  0 means "weights not on disk
# at configure time": tier is decided from the model id, as it always has been.
IQ3_XXS_MAX_TOTAL_SHARD_BYTES = 46 * GIB_BYTES

PIN_HEADROOM_35B_MIB = 16384
PIN_FLOOR_35B_MIB = 8192
PIN_CAP_35B_MIB = 24576

PIN_HEADROOM_100B_MIB = 28672
PIN_FLOOR_100B_MIB = 8192
PIN_CAP_100B_MIB = 32768

WIN_ARENA_PIN_RAM_THRESHOLD_MIB = 90000
WIN_ARENA_PIN_GIB = "16"

PARK_BUDGET_MIN_BYTES = 2 * GIB_BYTES
PARK_BUDGET_MAX_BYTES = 16 * GIB_BYTES
PARK_BUDGET_DEFAULT_BYTES = 16 * GIB_BYTES  # 17179869184

VALID_HOST_EXPERT_MODES = ("arena", "hybrid", "mmap")
VALID_PROFILES: tuple[str, ...] = ("high-precision", "balanced", "high-speed")
PROFILE_ALIASES: dict[str, str] = {
    "high-precision": "high-precision",
    "precision": "high-precision",
    "balanced": "balanced",
    "high-speed": "high-speed",
    "speed": "high-speed",
}
# v0.3.4 C4.4: HG_ARENA_PIN_GIB is the HydraGen spelling of the Windows arena pin.
ARENA_PIN_GIB_ENV_KEY = "HG_ARENA_PIN_GIB"
LEGACY_ARENA_PIN_GIB_ENV_KEY = "STRATA_ARENA_PIN_GIB"
# Managed keys are scrubbed from a config on every reconfigure and rewritten from the
# decision that reconfigure just made, so a posture the hardware no longer earns cannot
# survive into the next boot.  The legacy arena-pin spelling is managed too: clearing it
# is what keeps an old entry from sitting next to the new one.  HG_SPECPILOT is
# deliberately NOT managed: configure.py writes or removes it only when --specpilot or
# --no-specpilot is on the command line, so an operator's own HG_SPECPILOT survives an
# unrelated reconfigure.
MANAGED_ENV_KEYS = (
    "HG_HOST_EXPERT_MODE",
    "HG_HOST_EXPERT_PIN_MIB",
    ARENA_PIN_GIB_ENV_KEY,
    LEGACY_ARENA_PIN_GIB_ENV_KEY,
)
SPECPILOT_ENV_KEY = "HG_SPECPILOT"

# v0.3.5 Lane 4: the picture-encoder (vision) posture.  configure.py writes the config's
# "vision" block and the bare "--vision" engine arg; engine/serve/server.py starts the encoder
# named in "exe" with "--mmproj <mmproj> --model <model>", and only a block whose "gpu" is true
# asks that encoder for GPU VRAM.  The encoder keeps the name the serve side looks up
# (engine/strata_control/vision_reader.py CPU_READER = "strata-vision"), so it is never renamed.
VALID_VISION_MODES = ("auto", "cpu", "gpu", "off")
VISION_ARG_FLAG = "--vision"
VISION_ENCODER_NAME = "strata-vision"
VISION_ENCODER_NAME_WIN = "strata-vision.exe"
_MMPROJ_GGUF_RE = re.compile(r".*mmproj.*\.gguf$", re.IGNORECASE)

_SPLIT_GGUF_RE = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d+)-of-(?P<total>\d+)\.gguf$", re.IGNORECASE)

_TIER_35B_PREFIXES = ("qwen4-35b-a3b", "qwen3.6-35b-a3b")
_TIER_100B_PREFIXES = ("qwen3.8-flash-next",)
_TIER_100B_LEGACY_ALIASES = ("iq3_xxs", "iq3_s")

# Canonical model presets (mirrors install.sh and install.ps1).
PRESETS: dict[str, dict[str, Any]] = {
    "qwen3.8-flash-next-iq3_xxs": {
        "mode": "pack",
        "tier": "IQ3_XXS",
        "gguf_base": "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS",
        "pack_sub": "iq3_xxs",
        "aliases": ["qwen3.8-flash-next", "hydragen", "default"],
        "expert_profile_rel": "engine/data/expert-profile.bin",
    },
    "qwen3.8-flash-next-iq3_s": {
        "mode": "pack",
        "tier": "IQ3_S",
        "gguf_base": "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S",
        "pack_sub": "iq3_s",
        "aliases": ["qwen3.8-flash-next", "hydragen", "default"],
        "expert_profile_rel": "engine/data/expert-profile.bin",
    },
    "qwen4-35b-a3b-ud-iq3_xxs": {
        "mode": "gguf",
        "tier": "UD-IQ3_XXS",
        "gguf_rel": "models/qwen4-35b-a3b",
        "aliases": ["qwen4-35b-a3b", "hydragen", "default"],
        "expert_profile_rel": "",
    },
    "qwen4-35b-a3b-ud-q4_k_xl": {
        "mode": "gguf",
        "tier": "UD-Q4_K_XL",
        "gguf_rel": "models/qwen4-35b-a3b",
        "aliases": ["qwen4-35b-a3b", "hydragen", "default"],
        "expert_profile_rel": "",
    },
}

PRESET_ALIASES: dict[str, str] = {
    "iq3_xxs": "qwen3.8-flash-next-iq3_xxs",
    "qwen3.8-flash-next": "qwen3.8-flash-next-iq3_xxs",
    "iq3_s": "qwen3.8-flash-next-iq3_s",
    "qwen4-35b-a3b": "qwen4-35b-a3b-ud-iq3_xxs",
    "qwen4-iq3_xxs": "qwen4-35b-a3b-ud-iq3_xxs",
    "qwen4-q4_k_xl": "qwen4-35b-a3b-ud-q4_k_xl",
}


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _current_platform(override: str | None = None) -> str:
    if override:
        return override.strip().lower()
    env_p = os.environ.get("HYDRAGEN_DETECT_PLATFORM", "").strip().lower()
    if env_p:
        return env_p
    return "windows" if os.name == "nt" else "linux"


def resolve_preset_slug(model_id: str) -> str | None:
    """Resolve a canonical preset slug or legacy alias to its canonical key."""
    norm = model_id.strip().lower()
    if norm in PRESETS:
        return norm
    return PRESET_ALIASES.get(norm)


def normalize_profile(name: str | None) -> str | None:
    """Normalize a tuning profile name or alias to its canonical value."""
    if name is None:
        return None
    norm = str(name).strip().lower()
    if not norm:
        return None
    if norm in PROFILE_ALIASES:
        return PROFILE_ALIASES[norm]
    raise ValueError(f"unknown tuning profile: {name!r} (expected high-precision|balanced|high-speed)")


def detect_lock_mem_ok(platform_name: str | None = None) -> bool:
    """Return True when the OS lock-memory capability gate allows pinned MoE host memory."""
    plat = _current_platform(platform_name)
    if plat == "windows":
        return bool(_doctor_windows_se_lock_memory())
    if plat == "linux":
        lim = _doctor_rlimit_memlock_bytes()
        sd = _doctor_systemd_user_memlock_bytes()
        if lim is None and sd is None:
            return True
        min_bytes = 8 * 1024 * MIB_BYTES

        def _lim_ok(v: int | None) -> bool:
            return v is None or v == DOCTOR_RLIMIT_UNLIMITED or v >= min_bytes

        return _lim_ok(lim) and _lim_ok(sd)
    return True


def _resolve_profile_vram_mib(cfg: dict[str, Any], vram_mib: int | None) -> int:
    """Resolve GPU VRAM in MiB for profile boundary selection."""
    if vram_mib is not None and int(vram_mib) > 0:
        return int(vram_mib)
    gpu_idx = str(int(cfg.get("gpu", 0) or 0))
    rows = _doctor_nvidia_rows()
    if rows:
        for row in rows:
            if str(row.get("index", "")).strip() == gpu_idx:
                raw_mem = row.get("memory_total_mib")
                if raw_mem is not None:
                    try:
                        parsed = int(float(str(raw_mem).strip()))
                        if parsed > 0:
                            return parsed
                    except (TypeError, ValueError):
                        pass
                break
    return 24576 if "iq3_s" in str(cfg.get("model_name") or "").lower() else 12288


def detect_ram_mib(override_mib: int | None = None) -> int:
    """Return host physical RAM in MiB, or 0 if unreadable.

    Linux reads ``MemTotal`` from ``/proc/meminfo`` (in KiB -> integer MiB via
    floor division, e.g. 62139 MiB on a 64 GB Linux host with reserved memory).
    Windows reads ``Win32_ComputerSystem.TotalPhysicalMemory`` (bytes -> MiB).
    """
    if override_mib is not None:
        return override_mib if override_mib > 0 else 0

    env_val = os.environ.get("HYDRAGEN_DETECT_RAM_MIB", "").strip()
    if env_val:
        try:
            parsed = int(env_val)
            return parsed if parsed > 0 else 0
        except ValueError:
            return 0

    if sys.platform.startswith("linux"):
        try:
            meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
            for line in meminfo.splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kb = int(parts[1])
                        return kb // 1024 if kb > 0 else 0
        except (OSError, ValueError):
            return 0
        return 0

    if os.name == "nt":
        for shell in ("powershell", "pwsh"):
            try:
                proc = subprocess.run(
                    [
                        shell,
                        "-NoProfile",
                        "-Command",
                        "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if proc.returncode == 0:
                    raw = proc.stdout.strip().splitlines()
                    if raw:
                        total_bytes = int(raw[-1].strip())
                        return total_bytes // MIB_BYTES if total_bytes > 0 else 0
            except (OSError, subprocess.SubprocessError, ValueError):
                continue
        return 0

    return 0


def compute_park_budget_bytes(
    park_dir: str | Path | None = None,
    free_bytes: int | None = None,
) -> int:
    """Compute MiB-aligned ``--park-budget`` capped at min(16 GiB, max(2 GiB, 20% free)).

    When ``HYDRAGEN_DETECT_VRAM_MIB`` is synthetic and no disk env override is
    supplied (and ``free_bytes`` is None), preserves ``17179869184`` (16 GiB) so
    dry-run profiles remain deterministic.
    """
    if free_bytes is None:
        disk_env = os.environ.get("HYDRAGEN_DETECT_DISK_FREE_BYTES", "").strip()
        if disk_env:
            try:
                free_bytes = int(disk_env)
            except ValueError:
                return PARK_BUDGET_DEFAULT_BYTES
        elif os.environ.get("HYDRAGEN_DETECT_VRAM_MIB", "").strip():
            return PARK_BUDGET_DEFAULT_BYTES
        else:
            target = Path(park_dir) if park_dir else Path.cwd()
            while not target.exists() and target != target.parent:
                target = target.parent
            try:
                free_bytes = shutil.disk_usage(target).free
            except OSError:
                return PARK_BUDGET_DEFAULT_BYTES

    if free_bytes < 0:
        return PARK_BUDGET_DEFAULT_BYTES
    raw = min(PARK_BUDGET_MAX_BYTES, max(PARK_BUDGET_MIN_BYTES, (free_bytes * 20) // 100))
    return (raw // MIB_BYTES) * MIB_BYTES


def compute_vram_reserve_mib(
    vram_mib: int,
    display_active: bool = False,
    platform_name: str | None = None,
) -> int:
    """Compute ``--vram-reserve-mib`` for GPU VRAM, display state, and platform.

    On Windows GPUs with >= 20000 MiB VRAM and ``display_active`` enabled,
    reserves 1536 MiB for the desktop compositor.
    """
    plat = _current_platform(platform_name)
    if vram_mib >= 20000:
        if plat == "windows" and display_active:
            return 1536
        return 512
    return 1536


# --- v0.3.5 Lane 5 (B1): ostree gaming / immutable image hosts ------------------------
#
# Immutable ostree gaming images (Universal Blue / SteamOS / Fedora Kinoite / Silverblue) keep the OS on a
# read-only /sysroot commit while everything the engine writes - model, logs, the park tier - sits on the
# ordinary filesystem underneath it (often btrfs; the doctor's btrfs_park_cow probe reads the same fact).
# These are also the Linux hosts most likely to serve while a gamescope or desktop compositor is on screen.
# That combination is the one HG_PARK_PAGECACHE_ISOLATION was built for (engine/include/hydragen/hg_env.hpp:191:
# Linux only, default OFF, releases a park artifact's page-cache pages once its write is flushed and synced),
# and docs/TUNING.md already names that knob as the remediation for swap pressure on a pinned host.
# configure.py detects the class from generic markers only (/run/ostree-booted, OSTREE_VERSION in
# /etc/os-release, and generic ID/ID_LIKE/CPE_NAME/VARIANT_ID tokens) and arms HG_PARK_PAGECACHE_ISOLATION=1
# on those hosts only.  The key is deliberately not a managed key, so an entry the operator wrote survives a
# reconfigure and configure.py never removes it.
OSTREE_DISTRO_IDS = ("universal-blue", "ublue", "steamos", "deck", "kinoite", "silverblue")
PARK_PAGECACHE_ISOLATION_ENV_KEY = "HG_PARK_PAGECACHE_ISOLATION"
OS_RELEASE_PATH = "/etc/os-release"
OSTREE_BOOTED_PATH = "/run/ostree-booted"
_OS_RELEASE_TOKEN_KEYS = ("ID", "ID_LIKE", "CPE_NAME", "VARIANT_ID")
_OS_RELEASE_TOKEN_SPLIT_RE = re.compile(r"[\s:/]+")


def _parse_os_release_fields(text: str | None) -> dict[str, str]:
    """Parse ``KEY=VALUE`` entries from an ``/etc/os-release`` text into uppercased keys."""
    if not text:
        return {}
    fields: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        name, sep, raw = stripped.partition("=")
        if not sep:
            continue
        fields[name.strip().upper()] = raw.strip().strip('"').strip("'")
    return fields


def parse_os_release_ids(text: str | None) -> tuple[str, ...]:
    """Lowercased tokens from ``ID``, ``ID_LIKE``, ``CPE_NAME``, and ``VARIANT_ID`` in ``/etc/os-release``.

    Tokens split on whitespace, ``:``, and ``/`` so values like ``CPE_NAME="cpe:/o:universal-blue:desktop:41"``
    keep ``universal-blue`` intact while exposing each field.  An empty or unreadable text gives ``()``.
    """
    fields = _parse_os_release_fields(text)
    if not fields:
        return ()
    tokens: list[str] = []
    for key in _OS_RELEASE_TOKEN_KEYS:
        value = fields.get(key, "")
        if not value:
            continue
        for token in _OS_RELEASE_TOKEN_SPLIT_RE.split(value):
            token = token.strip().lower()
            if token and token not in tokens:
                tokens.append(token)
    return tuple(tokens)


def os_release_has_ostree_version(text: str | None) -> bool:
    """True when an ``/etc/os-release`` text declares a non-empty ``OSTREE_VERSION`` field."""
    return bool(_parse_os_release_fields(text).get("OSTREE_VERSION"))


def detect_ostree_booted(ostree_booted: bool | None = None) -> bool:
    """True when running on a Linux host booted from ostree (``/run/ostree-booted`` exists)."""
    if ostree_booted is not None:
        return bool(ostree_booted)
    if not sys.platform.startswith("linux"):
        return False
    try:
        return Path(OSTREE_BOOTED_PATH).exists()
    except OSError:
        return False


def detect_distro_ids(text: str | None = None) -> tuple[str, ...]:
    """The running host's os-release tokens: ``()`` off Linux or when the file is unreadable.

    Injectable: pass the file's text and nothing is read from disk.
    """
    if text is None:
        if not sys.platform.startswith("linux"):
            return ()
        text = _doctor_read_text(OS_RELEASE_PATH)
    return parse_os_release_ids(text)


def is_ostree_gaming_host(
    distro_ids: list[str] | tuple[str, ...] | None = None,
    ostree_booted: bool | None = None,
    os_release_text: str | None = None,
) -> bool:
    """True when generic host markers identify an ostree gaming or immutable image."""
    any_injected = (
        distro_ids is not None
        or ostree_booted is not None
        or os_release_text is not None
    )
    if ostree_booted is True:
        return True
    if ostree_booted is None and not any_injected and detect_ostree_booted():
        return True
    raw_text = os_release_text
    if raw_text is None and not any_injected and sys.platform.startswith("linux"):
        raw_text = _doctor_read_text(OS_RELEASE_PATH)
    if raw_text is not None and os_release_has_ostree_version(raw_text):
        return True
    if distro_ids is not None:
        tokens = distro_ids
    elif raw_text is not None:
        tokens = parse_os_release_ids(raw_text)
    else:
        tokens = ()
    return any(str(token).strip().lower() in OSTREE_DISTRO_IDS for token in tokens)


def should_arm_park_pagecache_isolation(
    platform_name: str | None = None,
    distro_ids: list[str] | tuple[str, ...] | None = None,
    ostree_booted: bool | None = None,
    os_release_text: str | None = None,
) -> bool:
    """True when this host earns ``HG_PARK_PAGECACHE_ISOLATION=1``: Linux on an ostree gaming / immutable image.

    Both halves are needed.  The knob is read by the Linux engine only (hg_env.hpp), so a Windows config is
    never armed even if injected tokens name an immutable Linux image; and non-ostree Linux servers keep the
    existing default.  Passing any of ``distro_ids``, ``ostree_booted``, or ``os_release_text`` keeps the
    decision off the real host filesystem.
    """
    if _current_platform(platform_name) != "linux":
        return False
    return is_ostree_gaming_host(
        distro_ids=distro_ids,
        ostree_booted=ostree_booted,
        os_release_text=os_release_text,
    )


def validate_expert_profile(path: str | Path) -> tuple[bool, str]:
    """Validate a ``STRP`` v1 expert-profile binary header and body size.

    Mirrors ``engine/src/core/expert_cache.cpp:184-224``:
      - 4-byte magic ``STRP``
      - 5 little-endian uint32 fields: ``version, n_layers, n_expert, want, n_ranked``
      - ``version == 1``, ``n_layers > 0``, ``n_expert > 0``, ``n_ranked <= want``
      - file size >= ``24 + n_ranked * 4``
    """
    p = Path(path)
    if not p.is_file():
        return False, f"expert profile not found: {p}"
    try:
        file_size = p.stat().st_size
        with p.open("rb") as f:
            hdr = f.read(24)
    except OSError as exc:
        return False, f"cannot read expert profile {p}: {exc}"

    if len(hdr) < 24:
        return False, f"expert profile {p} is too short ({len(hdr)} bytes; need at least 24)"
    magic = hdr[:4]
    if magic != b"STRP":
        return False, f"expert profile {p} has invalid magic {magic!r} (expected b'STRP')"

    version, n_layers, n_expert, want, n_ranked = struct.unpack("<5I", hdr[4:24])
    if version != 1:
        return False, f"expert profile {p} has unsupported version {version} (expected 1)"
    if n_layers == 0 or n_expert == 0:
        return False, f"expert profile {p} has invalid geometry ({n_layers}x{n_expert})"
    if n_ranked > want:
        return False, f"expert profile {p} claims n_ranked={n_ranked} > slots={want}"
    need_bytes = 24 + n_ranked * 4
    if file_size < need_bytes:
        return False, f"expert profile {p} is truncated ({file_size} bytes; header requires {need_bytes})"
    return True, f"STRP v1 {n_layers}x{n_expert} slots={want} ranked={n_ranked}"


def parse_version_tuple(text: str) -> tuple[int, ...] | None:
    """Extract a numeric dotted version tuple (e.g. 'ldd (GNU libc) 2.39' -> (2, 39))."""
    m = re.search(r"(\d+(?:\.\d+)+)", text or "")
    if not m:
        return None
    return tuple(int(part) for part in m.group(1).split("."))


def check_glibc_floor(floor_text: str, host_text: str | None = None) -> tuple[bool, str]:
    """Compare archive ``GLIBC_FLOOR`` against host ``getconf GNU_LIBC_VERSION``."""
    req = parse_version_tuple(floor_text)
    if req is None:
        return False, f"unreadable GLIBC_FLOOR value: {floor_text!r}"
    if host_text is None:
        env_glibc = os.environ.get("HYDRAGEN_DETECT_GLIBC_VERSION", "").strip()
        if env_glibc:
            host_text = env_glibc
        else:
            try:
                proc = subprocess.run(
                    ["getconf", "GNU_LIBC_VERSION"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                host_text = proc.stdout.strip() if proc.returncode == 0 else ""
            except (OSError, subprocess.SubprocessError):
                host_text = ""
    host = parse_version_tuple(host_text)
    if host is None:
        return False, f"could not determine host glibc version (got {host_text!r})"
    # Pad shorter tuples with zeros so (2, 39) compares equal to (2, 39, 0).
    width = max(len(req), len(host))
    req_pad = req + (0,) * (width - len(req))
    host_pad = host + (0,) * (width - len(host))
    req_s = ".".join(str(x) for x in req)
    host_s = ".".join(str(x) for x in host)
    if host_pad < req_pad:
        return False, f"host glibc {host_s} is older than required GLIBC_FLOOR {req_s}"
    return True, f"host glibc {host_s} satisfies GLIBC_FLOOR {req_s}"


def gguf_total_shard_bytes(
    gguf_path: str | Path | None,
    exclude_paths: list[str | Path] | tuple[str | Path, ...] | None = None,
) -> int:
    """Return total byte size on disk for a GGUF file and all sibling split shards.

    Split GGUFs follow ``<prefix>-00001-of-0000N.gguf`` naming; every matching
    shard sharing the same prefix and total count in the same directory is
    summed so a small first shard cannot misclassify a large model.  Paths in
    ``exclude_paths`` (such as a sibling ``--ple-gguf`` sidecar) are skipped by
    lowercased basename, except the primary ``gguf_path`` itself.
    """
    if not gguf_path:
        return 0
    path = Path(gguf_path)
    primary_name = path.name.lower()
    excluded_names = {
        Path(str(p)).name.lower()
        for p in (exclude_paths or ())
        if p and str(p).strip()
    }
    match = _SPLIT_GGUF_RE.match(path.name)
    if match:
        prefix = match.group("prefix")
        total = match.group("total")
        shard_re = re.compile(
            rf"^{re.escape(prefix)}-\d+-of-{re.escape(total)}\.gguf$",
            re.IGNORECASE,
        )
        parent = path.parent
        total_bytes = 0
        found_any = False
        if parent.is_dir():
            try:
                for entry in parent.iterdir():
                    if entry.is_file() and shard_re.match(entry.name):
                        low = entry.name.lower()
                        if low != primary_name and low in excluded_names:
                            continue
                        try:
                            total_bytes += entry.stat().st_size
                            found_any = True
                        except OSError:
                            continue
            except OSError:
                pass
        if found_any:
            return total_bytes

    try:
        if path.is_file():
            return path.stat().st_size
    except OSError:
        return 0
    return 0


def classify_model_tier(
    model_id: str | None = None,
    gguf_path: str | Path | None = None,
    total_shard_bytes: int | None = None,
    ple_gguf_path: str | Path | None = None,
) -> tuple[str, int]:
    """Classify a model as ``"100b"`` or ``"35b"``, returning ``(tier, shard_bytes)``.

    Rules:
      - 35B tier: ids matching ``qwen4-35b-a3b-*`` or ``qwen3.6-35b-a3b-*``
        (including bare family names).
      - 100B tier: ids matching ``qwen3.8-flash-next-*`` (including bare
        family name and legacy ``iq3_xxs`` / ``iq3_s`` aliases), OR a custom
        ``--gguf`` whose total shard bytes on disk are >= 32 GiB.
    """
    exclude = (ple_gguf_path,) if ple_gguf_path else None
    shard_bytes = (
        int(total_shard_bytes)
        if total_shard_bytes is not None
        else gguf_total_shard_bytes(gguf_path, exclude_paths=exclude)
    )

    if shard_bytes >= TIER_100B_MIN_SHARD_BYTES:
        return "100b", shard_bytes

    norm = (model_id or "").strip().lower()
    if norm:
        if any(norm == p or norm.startswith(p + "-") for p in _TIER_100B_PREFIXES):
            return "100b", shard_bytes
        if norm in _TIER_100B_LEGACY_ALIASES:
            return "100b", shard_bytes
        if any(norm == p or norm.startswith(p + "-") for p in _TIER_35B_PREFIXES):
            return "35b", shard_bytes

    return "35b", shard_bytes


def _dedicated_linux_100b_exempt(
    ram_mib: int,
    tier: str,
    shard_bytes: int,
    plat: str,
    cohosted: bool,
) -> bool:
    """True when the v0.3.4 C1 law leaves the engine's own ``arena`` posture in place.

    All four conditions must hold: Linux, the 100B tier, RAM in the 64 GB class
    (``LINUX_DEDICATED_100B_MIN_RAM_MIB`` or above) and an IQ3_XXS-class weight set
    (``shard_bytes`` at or below ``IQ3_XXS_MAX_TOTAL_SHARD_BYTES``, or 0 when the
    weights are not on disk yet).  A co-hosted host is exempt from the exemption: it
    shares its RAM with a display and other services, which is exactly the situation
    the v0.3.3 hybrid pin was measured for.
    """
    if cohosted or plat != "linux" or tier != "100b":
        return False
    if ram_mib < LINUX_DEDICATED_100B_MIN_RAM_MIB:
        return False
    return shard_bytes == 0 or shard_bytes <= IQ3_XXS_MAX_TOTAL_SHARD_BYTES


def compute_host_expert_env(
    ram_mib: int,
    tier: str,
    platform_name: str | None = None,
    shard_bytes: int = 0,
    cohosted: bool = False,
    host_expert_mode: str | None = None,
) -> dict[str, str]:
    """Compute ``HG_HOST_EXPERT_*`` (and Windows ``HG_ARENA_PIN_GIB``) overrides.

    Returns no ``HG_HOST_EXPERT_*`` override when host RAM is unreadable (<= 0), when
    RAM is at or above the tier ceiling (full-pinned posture), or when the v0.3.4 C1
    dedicated-Linux law applies - all three leave the engine's default ``arena``
    behavior untouched.  On Windows with ``ram_mib >= 90000``, emits
    ``HG_ARENA_PIN_GIB=16``.  An explicit ``host_expert_mode`` wins over the RAM law
    and over the C1 exemption; a mode without a pin is legal (the mmap case shows the
    engine accepts it), so an explicit ``hybrid`` with unreadable RAM emits the mode
    only.
    """
    if tier not in ("35b", "100b"):
        raise ValueError(f"unsupported model tier: {tier!r}")
    if host_expert_mode is not None and host_expert_mode not in VALID_HOST_EXPERT_MODES:
        raise ValueError(f"unsupported host expert mode: {host_expert_mode!r}")

    plat = _current_platform(platform_name)
    result: dict[str, str] = {}

    if tier == "35b":
        headroom, pin_floor, pin_cap = PIN_HEADROOM_35B_MIB, PIN_FLOOR_35B_MIB, PIN_CAP_35B_MIB
    else:
        headroom, pin_floor, pin_cap = PIN_HEADROOM_100B_MIB, PIN_FLOOR_100B_MIB, PIN_CAP_100B_MIB

    if host_expert_mode is not None:
        if host_expert_mode != "arena":
            result["HG_HOST_EXPERT_MODE"] = host_expert_mode
            if host_expert_mode == "hybrid" and ram_mib > 0:
                result["HG_HOST_EXPERT_PIN_MIB"] = str(_clamp(ram_mib - headroom, pin_floor, pin_cap))
    elif ram_mib > 0:
        if ram_mib < MMAP_CEILING_MIB:
            # on a 16 GB host an 8 GiB pin floor would lock half of physical RAM.
            result["HG_HOST_EXPERT_MODE"] = "mmap"
        elif tier == "35b":
            if ram_mib < CEILING_35B_MIB:
                result["HG_HOST_EXPERT_MODE"] = "hybrid"
                result["HG_HOST_EXPERT_PIN_MIB"] = str(_clamp(ram_mib - headroom, pin_floor, pin_cap))
        elif ram_mib < CEILING_100B_MIB and not _dedicated_linux_100b_exempt(
            ram_mib, tier, shard_bytes, plat, cohosted
        ):
            result["HG_HOST_EXPERT_MODE"] = "hybrid"
            result["HG_HOST_EXPERT_PIN_MIB"] = str(_clamp(ram_mib - headroom, pin_floor, pin_cap))

    if plat == "windows" and ram_mib >= WIN_ARENA_PIN_RAM_THRESHOLD_MIB:
        result[ARENA_PIN_GIB_ENV_KEY] = WIN_ARENA_PIN_GIB

    # Invariants matching engine/src/hydragen/hydragen_serve.cpp:5287-5294.
    mode = result.get("HG_HOST_EXPERT_MODE")
    if mode is not None and mode not in VALID_HOST_EXPERT_MODES:
        raise RuntimeError(f"refusing to emit invalid HG_HOST_EXPERT_MODE={mode!r}")
    if "HG_HOST_EXPERT_PIN_MIB" in result and mode is None:
        raise RuntimeError("HG_HOST_EXPERT_PIN_MIB requires an explicit HG_HOST_EXPERT_MODE")
    return result


def _vision_encoder_name(platform_name: str | None = None) -> str:
    """Encoder file name the serve side looks for beside the engine binary."""
    return VISION_ENCODER_NAME_WIN if _current_platform(platform_name) == "windows" else VISION_ENCODER_NAME


def find_vision_encoder(exe_dir: str | Path, platform_name: str | None = None) -> str | None:
    """The picture encoder installed beside ``hydragen_serve(.exe)``, or None when absent."""
    directory = Path(exe_dir)
    names = [_vision_encoder_name(platform_name)]
    for name in names:
        candidate = directory / name
        if candidate.is_file():
            return candidate.as_posix()
    return None


def _vision_encoder_path(exe_dir: str | Path, platform_name: str | None = None) -> str:
    """Where the encoder belongs beside the engine binary, whether or not it is installed yet."""
    return (Path(exe_dir) / _vision_encoder_name(platform_name)).as_posix()


def _engine_exe_dir(cfg: dict[str, Any]) -> Path:
    """Directory the engine binary lives in: the config's ``exe`` parent, else ``<cwd>/build-release``."""
    cwd = str(cfg.get("cwd") or "").strip()
    base = Path(cwd) if cwd else Path.cwd()
    exe = str(cfg.get("exe") or "").strip()
    if exe:
        exe_path = Path(exe)
        if not exe_path.is_absolute():
            exe_path = base / exe_path
        parent = exe_path.parent
        if str(parent) not in ("", "."):
            return parent
    return base / "build-release"


def discover_mmproj(
    gguf_path: str | Path | None,
    pack_dir: str | Path | None = None,
    explicit: str | Path | None = None,
) -> tuple[str | None, str]:
    """Resolve the vision projector (mmproj) file a multimodal model serves pictures with.

    An explicit path (an operator's ``--mmproj``) is used as given, and a path that is not a file
    is an error rather than a silent fall back to the search.  Otherwise every ``*mmproj*.gguf``
    in the model GGUF directory - and, for a pack-layout model, in the pack directory - is
    collected: exactly one is unambiguous and is used, more than one is left to the operator, and
    none means the model has no picture side.
    """
    if explicit is not None and str(explicit).strip():
        path = Path(str(explicit).strip())
        if not path.is_file():
            raise ValueError(f"mmproj file not found: {path}")
        return path.as_posix(), "explicit"

    search_dirs: list[Path] = []
    for candidate in (gguf_path, pack_dir):
        if not candidate:
            continue
        path = Path(str(candidate))
        # A GGUF contributes its containing directory; a pack contributes the pack directory itself.
        directory = path if path.is_dir() else path.parent
        if directory.is_dir() and directory not in search_dirs:
            search_dirs.append(directory)

    found: list[Path] = []
    for directory in search_dirs:
        try:
            entries = sorted(directory.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.is_file() and _MMPROJ_GGUF_RE.match(entry.name):
                found.append(entry)
    if not found:
        return None, "absent"
    if len(found) > 1:
        return None, "ambiguous: " + ", ".join(entry.name for entry in found)
    return found[0].as_posix(), "discovered"


def compute_vision_block(
    cfg: dict[str, Any] | None,
    *,
    gguf_path: str | Path | None = None,
    pack_dir: str | Path | None = None,
    exe_dir: str | Path | None = None,
    mmproj: str | Path | None = None,
    vision_mode: str | None = None,
    platform_name: str | None = None,
) -> dict[str, Any] | None:
    """Decide the config's ``"vision"`` block, or None when this run serves text only.

    The posture this lane ships (owner ruling): under ``auto`` (the default) and under ``cpu`` the
    encoder runs on the CPU on every VRAM tier - ``"gpu": false``, no ``--vram-reserve-mib`` bump,
    no elastic VRAM hand-off, 0 MiB of GPU memory touched.  Only an explicit ``gpu`` asks for VRAM.
    ``off`` removes the block.  An operator's block survives a ``--reconfigure`` untouched - including
    a hand-set ``"gpu": true`` and custom ``max_tokens``/``threads`` - unless ``--vision`` or
    ``--mmproj`` explicitly overrides the key it names.
    """
    existing = cfg.get("vision") if isinstance(cfg, dict) else None
    if not isinstance(existing, dict):
        existing = None
    explicit_mmproj = str(mmproj).strip() if mmproj is not None and str(mmproj).strip() else None

    if vision_mode == "off":
        return None
    if existing is not None and vision_mode is None and explicit_mmproj is None:
        return dict(existing)

    resolved_mmproj, _note = discover_mmproj(gguf_path, pack_dir, explicit_mmproj)
    if resolved_mmproj is None and existing is not None and existing.get("mmproj"):
        resolved_mmproj = str(existing["mmproj"])
    encoder = find_vision_encoder(exe_dir, platform_name) if exe_dir is not None else None
    if resolved_mmproj is None:
        return dict(existing) if existing is not None else None
    if encoder is None and explicit_mmproj is None and existing is None:
        return None

    block = dict(existing) if existing is not None else {}
    block["exe"] = block.get("exe") or (encoder or _vision_encoder_path(exe_dir or _engine_exe_dir({}), platform_name))
    block["mmproj"] = resolved_mmproj
    if gguf_path:
        block["model"] = str(gguf_path)
    elif "model" not in block:
        block["model"] = ""
    if vision_mode is not None:
        block["gpu"] = vision_mode == "gpu"
    elif "gpu" not in block:
        block["gpu"] = False
    return block


def compute_config(
    model_id: str | None = None,
    gguf_path: str | Path | None = None,
    ram_mib: int | None = None,
    total_shard_bytes: int | None = None,
    platform_name: str | None = None,
    cohosted: bool = False,
    host_expert_mode: str | None = None,
    ple_gguf_path: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve RAM, model tier, and ``HG_HOST_EXPERT_*`` / ``HG_ARENA_PIN_GIB`` overrides."""
    resolved_ram = detect_ram_mib(ram_mib)
    tier, shard_bytes = classify_model_tier(
        model_id=model_id,
        gguf_path=gguf_path,
        total_shard_bytes=total_shard_bytes,
        ple_gguf_path=ple_gguf_path,
    )
    env_overrides = compute_host_expert_env(
        resolved_ram,
        tier,
        platform_name=platform_name,
        shard_bytes=shard_bytes,
        cohosted=cohosted,
        host_expert_mode=host_expert_mode,
    )
    mode = env_overrides.get("HG_HOST_EXPERT_MODE")
    pin_str = env_overrides.get("HG_HOST_EXPERT_PIN_MIB")
    pin_mib = int(pin_str) if pin_str is not None else None
    return {
        "ram_mib": resolved_ram,
        "tier": tier,
        "gguf_total_bytes": shard_bytes,
        "mode": mode,
        "pin_mib": pin_mib,
        "env": env_overrides,
        "dedicated_exempt": _dedicated_linux_100b_exempt(
            resolved_ram, tier, shard_bytes, _current_platform(platform_name), cohosted
        ),
    }


def _arg_value(args: list[str], flag: str) -> str | None:
    if flag in args:
        idx = args.index(flag)
        if idx + 1 < len(args):
            return str(args[idx + 1])
    return None


LOOP_ADAPTER_FORMAT = "strata_dual_coda_loop_v1"
_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024


def inspect_loop_adapter_safetensors(path: str | Path) -> dict[str, Any]:
    """Read and validate a Strata dual-coda loop adapter safetensors header."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"loop adapter file not found: {p}")
    size = p.stat().st_size
    if size < 8:
        raise ValueError(f"loop adapter file too small ({size} bytes): {p}")
    with p.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"loop adapter header length truncated: {p}")
        (hdr_len,) = struct.unpack("<Q", raw_len)
        if hdr_len == 0 or hdr_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + hdr_len > size:
            raise ValueError(f"loop adapter header length invalid ({hdr_len} bytes): {p}")
        raw_hdr = fh.read(hdr_len)
    try:
        header = json.loads(raw_hdr.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"loop adapter header is not valid UTF-8 JSON ({exc}): {p}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"loop adapter header must be a JSON object: {p}")
    meta = header.get("__metadata__")
    if not isinstance(meta, dict):
        raise ValueError(f"loop adapter missing __metadata__: {p}")
    fmt = meta.get("format")
    if fmt != LOOP_ADAPTER_FORMAT:
        raise ValueError(f"loop adapter format mismatch: expected {LOOP_ADAPTER_FORMAT!r}, got {fmt!r}")
    tensor_count = sum(1 for k in header if k != "__metadata__")
    if tensor_count <= 0:
        raise ValueError(f"loop adapter contains no tensors: {p}")

    def _parse_bool(val: Any) -> bool:
        if isinstance(val, bool):
            return val
        return str(val or "").strip().lower() in ("1", "true", "yes", "on")

    def _parse_int(key: str, default: int = 0) -> int:
        val = meta.get(key)
        if val is None or val == "":
            return default
        try:
            return int(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"loop adapter metadata {key!r} is not an integer: {val!r}") from exc

    return {
        "path": str(p),
        "format": str(fmt),
        "core_layers": meta.get("core_layers"),
        "coda_layers": meta.get("coda_layers"),
        "r_lora": _parse_int("r_lora", 0),
        "r_mix": _parse_int("r_mix", 0),
        "bypass_effort_off": _parse_bool(meta.get("bypass_effort_off")),
        "tensor_count": tensor_count,
    }


def _set_flag_value(args: list[str], flag: str, value: str) -> list[str]:
    """Set ``flag value`` in place, collapsing any duplicate occurrences of ``flag``."""
    out: list[str] = []
    replaced = False
    i = 0
    n = len(args)
    while i < n:
        tok = args[i]
        if tok == flag:
            if not replaced:
                out.append(flag)
                out.append(str(value))
                replaced = True
            if i + 1 < n and not args[i + 1].startswith("--"):
                i += 2
            else:
                i += 1
            continue
        out.append(tok)
        i += 1
    if not replaced:
        out.extend([flag, str(value)])
    return out


def _remove_flag_if_value(
    args: list[str],
    flag: str,
    target_val: str | None = None,
) -> list[str]:
    """Remove ``flag`` (and its value if present) when ``target_val`` is None or matches."""
    out: list[str] = []
    want = target_val.strip().lower() if target_val is not None else None
    i = 0
    n = len(args)
    while i < n:
        tok = args[i]
        if tok == flag:
            has_val = i + 1 < n and not args[i + 1].startswith("--")
            val = args[i + 1].strip().lower() if has_val else ""
            if want is None or (has_val and val == want):
                i += 2 if has_val else 1
                continue
        out.append(tok)
        i += 1
    return out


def _infer_model_dir(cfg: dict[str, Any], repo_dir: Path) -> Path:
    args_list = [str(a) for a in cfg.get("args", [])] if isinstance(cfg.get("args"), list) else []
    pack = _arg_value(args_list, "--pack")
    if pack:
        # <model-dir>/packs/<pack_sub>
        return Path(pack).parent.parent
    native = _arg_value(args_list, "--native")
    if native:
        # <model-dir>/models/<tier>/<tier>/<shard>
        return Path(native).parent.parent.parent.parent
    gguf = _arg_value(args_list, "--gguf")
    if gguf:
        # <model-dir>/models/<preset>/<tier>/<shard>
        parts = Path(gguf).parts
        if "models" in parts:
            idx = len(parts) - 1 - list(reversed(parts)).index("models")
            if idx > 0:
                return Path(*parts[:idx])
    return repo_dir / "models"


def _apply_model_switch(
    cfg: dict[str, Any],
    model_id: str,
    gguf_path: str | Path | None = None,
    expert_profile: str | None = None,
    model_dir: str | Path | None = None,
) -> tuple[str, str | Path | None]:
    """Rewrite model_name, aliases, model args, and tokenizer when switching models."""
    repo_dir = Path(str(cfg.get("cwd") or Path.cwd()))
    mdir = Path(model_dir) if model_dir else _infer_model_dir(cfg, repo_dir)
    args_list = [str(a) for a in cfg.get("args", [])] if isinstance(cfg.get("args"), list) else []

    # Strip old model-specific flags while preserving runtime/tuning flags.
    drop_with_val = {"--pack", "--native", "--ple-gguf", "--gguf", "--expert-profile"}
    kept: list[str] = []
    i = 0
    while i < len(args_list):
        tok = args_list[i]
        if tok in drop_with_val:
            i += 2
            continue
        kept.append(tok)
        i += 1

    preset_key = resolve_preset_slug(model_id)
    if preset_key is None and not gguf_path:
        raise ValueError(f"unknown model preset for --reconfigure --model: {model_id!r}")

    new_args: list[str] = []
    if gguf_path:
        gguf_fwd = str(gguf_path).replace("\\", "/")
        new_args += ["--gguf", gguf_fwd]
        if expert_profile:
            new_args += ["--expert-profile", str(expert_profile).replace("\\", "/")]
        cfg["model_name"] = preset_key or model_id
        if preset_key:
            cfg["aliases"] = list(PRESETS[preset_key]["aliases"])
        cfg.pop("tokenizer", None)
        eff_gguf: str | Path | None = gguf_path
        eff_model = str(cfg["model_name"])
    else:
        assert preset_key is not None
        meta = PRESETS[preset_key]
        cfg["model_name"] = preset_key
        cfg["aliases"] = list(meta["aliases"])
        if meta["mode"] == "pack":
            pack_dir = (mdir / "packs" / meta["pack_sub"]).as_posix()
            gguf_subdir = mdir / "models" / meta["tier"] / meta["tier"]
            native_p = (gguf_subdir / f"{meta['gguf_base']}-00001-of-00002.gguf").as_posix()
            ple_p = (gguf_subdir / f"{meta['gguf_base']}-00002-of-00002.gguf").as_posix()
            new_args += ["--pack", pack_dir, "--native", native_p, "--ple-gguf", ple_p]
            prof = str(expert_profile).replace("\\", "/") if expert_profile else (repo_dir / meta["expert_profile_rel"]).as_posix()
            if prof:
                new_args += ["--expert-profile", prof]
            cfg["tokenizer"] = f"{pack_dir}/tokenizer"
            eff_gguf = native_p
        else:
            native_p = (mdir / meta["gguf_rel"] / meta["tier"] / f"Qwen4-35B-A3B-{meta['tier']}-00001-of-00002.gguf").as_posix()
            new_args += ["--gguf", native_p]
            if expert_profile:
                new_args += ["--expert-profile", str(expert_profile).replace("\\", "/")]
            cfg.pop("tokenizer", None)
            eff_gguf = native_p
        eff_model = preset_key

    # Place model path flags right before --vram-reserve-mib (matching install.sh order) or at front.
    insert_at = kept.index("--vram-reserve-mib") if "--vram-reserve-mib" in kept else len(kept)
    cfg["args"] = kept[:insert_at] + new_args + kept[insert_at:]
    return eff_model, eff_gguf


def apply_to_config_dict(
    cfg: dict[str, Any],
    model_id: str | None = None,
    gguf_path: str | Path | None = None,
    ram_mib: int | None = None,
    expert_profile: str | None = None,
    model_dir: str | Path | None = None,
    gpu_index: int | None = None,
    platform_name: str | None = None,
    cohosted: bool = False,
    host_expert_mode: str | None = None,
    specpilot: bool | None = None,
    mmproj: str | None = None,
    vision_mode: str | None = None,
    distro_ids: list[str] | tuple[str, ...] | None = None,
    ostree_booted: bool | None = None,
    os_release_text: str | None = None,
    ple_gguf_path: str | Path | None = None,
    profile: str | None = None,
    vram_mib: int | None = None,
    display_active: bool = False,
    cpu_threads: int | None = None,
    lock_mem_ok: bool | None = None,
) -> dict[str, Any]:
    """Compute host-expert overrides for ``cfg`` and apply them to ``cfg['env']``.

    When ``model_id`` is explicitly provided, also switches ``model_name``,
    ``aliases``, model path ``args``, and ``tokenizer``.  When ``model_id`` is
    omitted, preserves existing ``model_name`` and paths.  Keys configure.py owns
    (``MANAGED_ENV_KEYS``) are dropped and rewritten from this decision; every other
    entry - an operator's ``HG_SPECPILOT``, ``CUDA_MODULE_LOADING``, anything else -
    is left exactly as it was.  ``specpilot`` is applied only when set: ``True``
    writes ``HG_SPECPILOT=1``, ``False`` removes it, ``None`` leaves the key alone.
    ``HG_PARK_PAGECACHE_ISOLATION`` is written as ``1`` only on a Linux config whose host is an ostree
    gaming / immutable image; it is not a managed key, so an entry the operator wrote survives and
    configure.py never removes it.  ``distro_ids``, ``ostree_booted``, and ``os_release_text`` inject
    host markers in place of reading ``/run/ostree-booted`` and ``/etc/os-release``.
    """
    canonical = normalize_profile(profile)
    if model_id is not None and model_id.strip():
        eff_model, eff_gguf = _apply_model_switch(
            cfg,
            model_id=model_id.strip(),
            gguf_path=gguf_path,
            expert_profile=expert_profile,
            model_dir=model_dir,
        )
    else:
        args_list = [str(a) for a in cfg.get("args", [])] if isinstance(cfg.get("args"), list) else []
        eff_model = str(cfg.get("model_name") or "")
        eff_gguf = gguf_path if gguf_path is not None else (_arg_value(args_list, "--gguf") or _arg_value(args_list, "--native"))

    if gpu_index is not None:
        cfg["gpu"] = int(gpu_index)

    args_list = [str(a) for a in cfg.get("args", [])] if isinstance(cfg.get("args"), list) else []
    eff_ple_gguf = (
        ple_gguf_path
        if (ple_gguf_path is not None and str(ple_gguf_path).strip())
        else (_arg_value(args_list, "--ple-gguf") or _arg_value(args_list, "--ple"))
    )

    decision = compute_config(
        model_id=eff_model,
        gguf_path=eff_gguf,
        ram_mib=ram_mib,
        platform_name=platform_name,
        cohosted=cohosted,
        host_expert_mode=host_expert_mode,
        ple_gguf_path=eff_ple_gguf,
    )

    env_map = cfg.get("env")
    if not isinstance(env_map, dict):
        env_map = {}
    else:
        env_map = dict(env_map)

    # v0.3.5 Lane 4 (narrow arena preservation): configure.py never writes "arena" - the engine's
    # own default needs no override - so an "arena" sitting in a config was hand-set by the
    # operator, and a reconfigure keeps it instead of recomputing the RAM law over it.  The
    # exemption is deliberately narrow: a hybrid or mmap posture is still recomputed from the
    # hardware, and an explicit --host-expert-mode still wins.
    hand_set_arena = str(env_map.get("HG_HOST_EXPERT_MODE", "")) == "arena"

    for key in MANAGED_ENV_KEYS:
        env_map.pop(key, None)
    env_map.update(decision["env"])
    if hand_set_arena and host_expert_mode is None and "HG_HOST_EXPERT_MODE" not in decision["env"]:
        env_map["HG_HOST_EXPERT_MODE"] = "arena"
    if canonical is None and specpilot is not None:
        if specpilot:
            env_map[SPECPILOT_ENV_KEY] = "1"
        else:
            env_map.pop(SPECPILOT_ENV_KEY, None)
    # v0.3.5 Lane 5 (B1): ostree gaming / immutable image hosts arm the park page-cache release (see the
    # block above the model presets).  An entry that is already there - the operator's own 0 or 1 - is left alone.
    if (
        should_arm_park_pagecache_isolation(
            platform_name,
            distro_ids=distro_ids,
            ostree_booted=ostree_booted,
            os_release_text=os_release_text,
        )
        and PARK_PAGECACHE_ISOLATION_ENV_KEY not in env_map
    ):
        env_map[PARK_PAGECACHE_ISOLATION_ENV_KEY] = "1"

    eff_vram = 0
    eff_threads = 0
    eff_lock_ok = False
    plat = ""
    if canonical is not None:
        plat = _current_platform(platform_name)
        eff_vram = _resolve_profile_vram_mib(cfg, vram_mib)
        eff_threads = (
            int(cpu_threads)
            if (cpu_threads is not None and int(cpu_threads) > 0)
            else (os.cpu_count() or 8)
        )
        eff_lock_ok = bool(lock_mem_ok) if lock_mem_ok is not None else detect_lock_mem_ok(plat)
        resolved_ram = int(decision["ram_mib"])
        tier = str(decision["tier"])
        shard_bytes = int(decision["gguf_total_bytes"] or 0)
        shard_mib = (shard_bytes // MIB_BYTES) if shard_bytes > 0 else (57344 if tier == "100b" else 22528)

        cfg["tuning_profile"] = canonical
        decision["tuning_profile"] = canonical
        decision["vram_mib"] = eff_vram
        decision["cpu_threads"] = eff_threads
        decision["lock_mem_ok"] = eff_lock_ok

        # B2: host expert DMA & pinning (capability-gated on eff_lock_ok).
        if host_expert_mode is None:
            if canonical == "high-precision":
                if plat == "linux" and not eff_lock_ok:
                    env_map["HG_HOST_EXPERT_MODE"] = "mmap"
                    env_map.pop("HG_HOST_EXPERT_PIN_MIB", None)
            elif canonical == "balanced":
                if plat == "windows" and resolved_ram >= 120000 and eff_lock_ok:
                    env_map[ARENA_PIN_GIB_ENV_KEY] = "0"
                    env_map.pop("HG_HOST_EXPERT_MODE", None)
                    env_map.pop("HG_HOST_EXPERT_PIN_MIB", None)
                elif plat == "linux":
                    if not eff_lock_ok:
                        env_map["HG_HOST_EXPERT_MODE"] = "mmap"
                        env_map.pop("HG_HOST_EXPERT_PIN_MIB", None)
                    elif "HG_HOST_EXPERT_MODE" not in env_map and resolved_ram >= (shard_mib + 16384):
                        env_map[ARENA_PIN_GIB_ENV_KEY] = "0"
            else:  # high-speed
                if resolved_ram >= (shard_mib + 12288) and eff_lock_ok:
                    if plat == "windows":
                        env_map[ARENA_PIN_GIB_ENV_KEY] = "0"
                        env_map.pop("HG_HOST_EXPERT_MODE", None)
                        env_map.pop("HG_HOST_EXPERT_PIN_MIB", None)
                    else:
                        env_map.pop("HG_HOST_EXPERT_MODE", None)
                        env_map.pop("HG_HOST_EXPERT_PIN_MIB", None)
                        if resolved_ram >= (shard_mib + 16384):
                            env_map[ARENA_PIN_GIB_ENV_KEY] = "0"
                        else:
                            env_map.pop(ARENA_PIN_GIB_ENV_KEY, None)
                else:
                    if plat == "windows" and resolved_ram >= 120000 and eff_lock_ok:
                        env_map[ARENA_PIN_GIB_ENV_KEY] = "0"
                        env_map.pop("HG_HOST_EXPERT_MODE", None)
                        env_map.pop("HG_HOST_EXPERT_PIN_MIB", None)
                    elif plat == "linux" and not eff_lock_ok:
                        env_map["HG_HOST_EXPERT_MODE"] = "mmap"
                        env_map.pop("HG_HOST_EXPERT_PIN_MIB", None)

        decision["env"] = {k: env_map[k] for k in MANAGED_ENV_KEYS if k in env_map}
        decision["mode"] = env_map.get("HG_HOST_EXPERT_MODE")
        pin_str = env_map.get("HG_HOST_EXPERT_PIN_MIB")
        decision["pin_mib"] = int(pin_str) if pin_str is not None else None

        # Runtime auto env keys.
        if canonical == "high-precision":
            for k in ("HG_QASPLIT_SMIN", "HG_COALESCE_DEFER", "HG_POOL_AUTO_TASKS"):
                if str(env_map.get(k, "")).strip().lower() == "auto":
                    env_map.pop(k, None)
            if specpilot is None and str(env_map.get(SPECPILOT_ENV_KEY, "")).strip().lower() == "auto":
                env_map.pop(SPECPILOT_ENV_KEY, None)
        else:  # balanced or high-speed
            env_map["HG_QASPLIT_SMIN"] = "auto"
            env_map["HG_COALESCE_DEFER"] = "auto"
            if eff_threads >= 24:
                env_map["HG_POOL_AUTO_TASKS"] = "auto"
            elif str(env_map.get("HG_POOL_AUTO_TASKS", "")).strip().lower() == "auto":
                env_map.pop("HG_POOL_AUTO_TASKS", None)
            if specpilot is None:
                env_map.pop(SPECPILOT_ENV_KEY, None)

        # Explicit --specpilot / --no-specpilot always wins over profile logic.
        if specpilot is not None:
            if specpilot:
                env_map[SPECPILOT_ENV_KEY] = "1"
            else:
                env_map.pop(SPECPILOT_ENV_KEY, None)

    cfg["env"] = env_map

    args_list = [str(a) for a in cfg.get("args", [])] if isinstance(cfg.get("args"), list) else []
    vision_block = compute_vision_block(
        cfg,
        gguf_path=eff_gguf,
        pack_dir=_arg_value(args_list, "--pack"),
        exe_dir=_engine_exe_dir(cfg),
        mmproj=mmproj,
        vision_mode=vision_mode,
        platform_name=platform_name,
    )
    if vision_block is None:
        cfg.pop("vision", None)
        if VISION_ARG_FLAG in args_list:
            cfg["args"] = [a for a in args_list if a != VISION_ARG_FLAG]
    else:
        cfg["vision"] = vision_block
        if VISION_ARG_FLAG not in args_list:
            cfg["args"] = args_list + [VISION_ARG_FLAG]
    decision["vision"] = vision_block

    if canonical is not None:
        args_list = [str(a) for a in cfg.get("args", [])] if isinstance(cfg.get("args"), list) else []
        # B1: --kv and --gdn-state
        if canonical == "high-precision":
            kv_val = "int8"
        elif canonical == "balanced":
            kv_val = "k8v4" if eff_vram < 20000 else "int8"
        else:
            kv_val = "q4"
        args_list = _set_flag_value(args_list, "--kv", kv_val)
        args_list = _set_flag_value(args_list, "--gdn-state", "bf16")

        # B3: --vram-reserve-mib
        base_res = compute_vram_reserve_mib(eff_vram, display_active=display_active, platform_name=plat)
        if canonical == "high-precision":
            res_val = str(base_res)
        elif canonical == "balanced":
            res_val = "640" if (eff_vram < 20000 and not (plat == "windows" and display_active)) else str(base_res)
        else:
            res_val = "1024" if (plat == "windows" and display_active) else "512"
        args_list = _set_flag_value(args_list, "--vram-reserve-mib", res_val)

        # B3: drafter and runtime auto CLI flags
        cur_drafter = _arg_value(args_list, "--drafter")
        drafter_explicit_none = cur_drafter is not None and cur_drafter.strip().lower() == "none"
        if canonical == "high-precision":
            if cur_drafter is not None and not drafter_explicit_none:
                args_list = _set_flag_value(args_list, "--draft-conf", "0.25")
            for fl in ("--specpilot", "--pcie-frac", "--residency-epoch", "--residency-swaps", "--prefix-cache-tokens", "--state-io-host-mib"):
                args_list = _remove_flag_if_value(args_list, fl, "auto")
        else:  # balanced or high-speed
            if not drafter_explicit_none:
                args_list = _set_flag_value(args_list, "--drafter", "hybrid")
                args_list = _set_flag_value(args_list, "--draft-conf", "auto")
                args_list = _set_flag_value(args_list, "--specpilot", "auto")
            args_list = _set_flag_value(args_list, "--pcie-frac", "auto")
            args_list = _set_flag_value(args_list, "--residency-epoch", "auto")
            args_list = _set_flag_value(args_list, "--prefix-cache-tokens", "auto")
            cur_sio_host = _arg_value(args_list, "--state-io-host-mib")
            if cur_sio_host is None or cur_sio_host.strip().lower() == "auto":
                args_list = _set_flag_value(args_list, "--state-io-host-mib", "auto")
            if canonical == "high-speed" and not drafter_explicit_none:
                args_list = _set_flag_value(args_list, "--spec", "6")
        cfg["args"] = args_list

    return decision


def update_config_file(
    config_path: str | Path,
    model_id: str | None = None,
    gguf_path: str | Path | None = None,
    ram_mib: int | None = None,
    expert_profile: str | None = None,
    model_dir: str | Path | None = None,
    gpu_index: int | None = None,
    platform_name: str | None = None,
    dry_run: bool = False,
    cohosted: bool = False,
    host_expert_mode: str | None = None,
    specpilot: bool | None = None,
    mmproj: str | None = None,
    vision_mode: str | None = None,
    distro_ids: list[str] | tuple[str, ...] | None = None,
    ostree_booted: bool | None = None,
    os_release_text: str | None = None,
    ple_gguf_path: str | Path | None = None,
    profile: str | None = None,
    vram_mib: int | None = None,
    display_active: bool = False,
    cpu_threads: int | None = None,
    lock_mem_ok: bool | None = None,
    loop_adapter: str | None = None,
    loop_passes: int | None = None,
    loop_coda: str | None = None,
) -> dict[str, Any]:
    """Rewrite ``hydragen.json`` in place with refreshed policy keys (and optional model switch)."""
    path = Path(config_path)
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} does not contain a JSON object")

    canonical_profile = normalize_profile(profile)
    before_cfg_json = json.dumps(cfg, sort_keys=True) if canonical_profile is not None else None
    before_model = cfg.get("model_name")
    before_args = list(cfg.get("args", [])) if isinstance(cfg.get("args"), list) else []
    before_env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
    before = {k: before_env[k] for k in MANAGED_ENV_KEYS if k in before_env}
    if specpilot is not None and SPECPILOT_ENV_KEY in before_env:
        before[SPECPILOT_ENV_KEY] = before_env[SPECPILOT_ENV_KEY]
    if PARK_PAGECACHE_ISOLATION_ENV_KEY in before_env:
        before[PARK_PAGECACHE_ISOLATION_ENV_KEY] = before_env[PARK_PAGECACHE_ISOLATION_ENV_KEY]

    decision = apply_to_config_dict(
        cfg,
        model_id=model_id,
        gguf_path=gguf_path,
        ram_mib=ram_mib,
        expert_profile=expert_profile,
        model_dir=model_dir,
        gpu_index=gpu_index,
        platform_name=platform_name,
        cohosted=cohosted,
        host_expert_mode=host_expert_mode,
        specpilot=specpilot,
        mmproj=mmproj,
        vision_mode=vision_mode,
        distro_ids=distro_ids,
        ostree_booted=ostree_booted,
        os_release_text=os_release_text,
        ple_gguf_path=ple_gguf_path,
        profile=canonical_profile,
        vram_mib=vram_mib,
        display_active=display_active,
        cpu_threads=cpu_threads,
        lock_mem_ok=lock_mem_ok,
    )
    after = dict(decision["env"])
    # M19-L: apply dual-coda loop adapter CLI flags cleanly and idempotently.
    if loop_adapter is not None or loop_passes is not None or loop_coda is not None:
        cfg_args = list(cfg.get("args", [])) if isinstance(cfg.get("args"), list) else []
        if loop_adapter is not None:
            la_val = str(loop_adapter).strip()
            if la_val.lower() in ("none", "off", ""):
                cfg_args = _remove_flag_if_value(cfg_args, "--loop-adapter")
            else:
                inspect_loop_adapter_safetensors(la_val)
                cfg_args = _set_flag_value(cfg_args, "--loop-adapter", la_val)
        if loop_passes is not None:
            if int(loop_passes) not in (2, 3):
                raise ValueError(f"--loop-passes must be 2 or 3 (got {loop_passes})")
            cfg_args = _set_flag_value(cfg_args, "--loop-passes", str(int(loop_passes)))
        if loop_coda is not None:
            lc_val = str(loop_coda).strip().lower()
            if lc_val not in ("universal", "compact"):
                raise ValueError(f"--loop-coda must be universal or compact (got {loop_coda!r})")
            cfg_args = _set_flag_value(cfg_args, "--loop-coda", lc_val)
        cfg["args"] = cfg_args
        decision["args"] = cfg_args
    if specpilot is not None and SPECPILOT_ENV_KEY in cfg["env"]:
        after[SPECPILOT_ENV_KEY] = cfg["env"][SPECPILOT_ENV_KEY]
    if PARK_PAGECACHE_ISOLATION_ENV_KEY in cfg["env"]:
        after[PARK_PAGECACHE_ISOLATION_ENV_KEY] = cfg["env"][PARK_PAGECACHE_ISOLATION_ENV_KEY]
    decision["config_path"] = str(path)
    decision["model_name"] = cfg.get("model_name")
    decision["previous_env"] = before
    if before_cfg_json is not None:
        decision["changed"] = json.dumps(cfg, sort_keys=True) != before_cfg_json
    else:
        decision["changed"] = (
            before != after
            or before_model != cfg.get("model_name")
            or before_args != (cfg.get("args", []) if isinstance(cfg.get("args"), list) else [])
        )
    decision["dry_run"] = dry_run

    if not dry_run:
        path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return decision


def verify_server(config_path: str | Path, timeout_sec: float = 60.0) -> tuple[bool, str]:
    """Poll ``/health`` until ``loaded: true``, then run a 16-token chat completion smoke test."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    cfg_args = [str(a) for a in cfg.get("args", [])] if isinstance(cfg.get("args"), list) else []
    la_path = _arg_value(cfg_args, "--loop-adapter")
    if la_path:
        try:
            inspect_loop_adapter_safetensors(la_path)
        except ValueError as exc:
            return False, f"verify failed: invalid --loop-adapter ({exc})"
    host = str(cfg.get("host") or "127.0.0.1")
    if host in ("0.0.0.0", "::", ""):
        host = "127.0.0.1"
    port = int(cfg.get("port") or 8080)
    model_name = str(cfg.get("model_name") or "default")
    base_url = f"http://{host}:{port}"

    deadline = time.monotonic() + max(0.5, float(timeout_sec))
    last_err = "timed out waiting for /health"
    loaded = False
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=3) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("loaded") is True:
                        loaded = True
                        break
                    last_err = f"/health returned loaded={data.get('loaded')!r}"
        except (urllib.error.URLError, OSError, ValueError) as exc:
            last_err = str(exc)
        time.sleep(min(0.5, max(0.05, deadline - time.monotonic())))

    if not loaded:
        return False, f"verify failed: {base_url}/health not ready ({last_err})"

    payload = json.dumps({
        "model": model_name,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 16,
        "temperature": 0,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=max(5.0, min(60.0, timeout_sec))) as resp:
            if resp.status != 200:
                return False, f"verify failed: /v1/chat/completions returned HTTP {resp.status}"
            body = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return False, f"verify failed: /v1/chat/completions error ({exc})"

    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return False, f"verify failed: /v1/chat/completions returned no choices: {body!r}"
    return True, f"verify OK: {base_url} model={model_name} choices={len(choices)}"


# --- v0.3.4 C9: host-environment doctor (--check-env / --doctor) ---------------
#
# Seven advisory probes over the host the engine boots on.  Advisory only: a
# warning never blocks, every probe degrades to a skip when the tool or /proc
# path it needs is absent, and the doctor path exits 0.  All human diagnostics
# go to stderr so install.sh command substitutions (--park-budget,
# --vram-reserve) keep seeing pure stdout.

DOCTOR_NVIDIA_TIMEOUT_SEC = 8.0
DOCTOR_NVIDIA_FIELDS = ("index", "name", "persistence_mode")
DOCTOR_RLIMIT_UNLIMITED = -1
# v0.3.5 Lane 4: a hybrid host pins its expert pages through POSIX mlock() in FileExpertSource, so
# the memlock floor this probe compares against is the host pin the posture writes, floored at
# 4 GiB.  An arena host pins through cudaHostAlloc over the /dev/nvidia0 ioctl and is not measured
# by this probe at all (see probe_linux_memlock_low).
DOCTOR_MEMLOCK_MIN_MIB = 4096
DOCTOR_SWAPPINESS_AT_RISK = 60
DOCTOR_SESSION_COMPOSITORS = ("gamescope", "Xorg", "Xwayland", "weston", "mutter", "kwin_wayland")
_RAM_SWAP_NAME_RE = re.compile(r"^ram\d+$")

_DOCTOR_CTX_DEFAULT = object()


def _doctor_read_text(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _doctor_mount_table() -> list[str] | None:
    """Normalized ``fstype mountpoint`` lines from /proc/self/mounts, else /proc/mounts."""
    for candidate in ("/proc/self/mounts", "/proc/mounts"):
        text = _doctor_read_text(candidate)
        if text is None:
            continue
        rows: list[str] = []
        for line in text.splitlines():
            parts = line.split()
            if len(parts) >= 3:
                rows.append(f"{parts[2]} {parts[1]}")
            elif len(parts) == 2:
                rows.append(f"{parts[0]} {parts[1]}")
        if rows:
            return rows
    return None


def _doctor_norm_path(raw: str) -> str:
    return str(raw).replace("\\", "/").rstrip("/") or "/"


def _doctor_mount_for(raw: str, mount_table: list[str]) -> str:
    """Filesystem type of the longest mount point containing ``raw`` ("" when none)."""
    target = _doctor_norm_path(raw)
    best_mount = ""
    best_fstype = ""
    for line in mount_table:
        parts = line.split()
        if len(parts) < 2:
            continue
        fstype, mount = parts[0], parts[1]
        if target == mount or mount == "/" or target.startswith(mount.rstrip("/") + "/"):
            if len(mount) > len(best_mount):
                best_mount, best_fstype = mount, fstype
    return best_fstype


def _doctor_rlimit_memlock_bytes() -> int | None:
    """Soft RLIMIT_MEMLOCK in bytes; ``import resource`` is deliberately lazy -
    the Windows installer path runs this script and has no resource module."""
    try:
        import resource

        return int(resource.getrlimit(resource.RLIMIT_MEMLOCK)[0])
    except Exception:
        return None


def _doctor_rlimit_memlock_hard_bytes() -> int | None:
    """Hard RLIMIT_MEMLOCK in bytes; lazy ``import resource`` for Windows portability."""
    try:
        import resource

        return int(resource.getrlimit(resource.RLIMIT_MEMLOCK)[1])
    except Exception:
        return None


def _doctor_swap_devices() -> list[str] | None:
    text = _doctor_read_text("/proc/swaps")
    if text is None:
        return None
    devices: list[str] = []
    for line in text.splitlines()[1:]:
        parts = line.split()
        if parts:
            devices.append(parts[0])
    return devices


def _doctor_swappiness() -> int | None:
    text = _doctor_read_text("/proc/sys/vm/swappiness")
    if text is None:
        return None
    try:
        return int(text.strip())
    except ValueError:
        return None


def _doctor_session_processes() -> list[str] | None:
    """Desktop session compositor process names read from /proc/*/comm (None when /proc is unavailable)."""
    proc_root = Path("/proc")
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return None
    found: list[str] = []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            comm = (entry / "comm").read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if comm in DOCTOR_SESSION_COMPOSITORS and comm not in found:
            found.append(comm)
    return found


def _doctor_nvidia_rows(timeout_sec: float = DOCTOR_NVIDIA_TIMEOUT_SEC) -> list[dict[str, str]] | None:
    """nvidia-smi query rows, or None when nvidia-smi is absent/fails.  Bounded timeout."""
    cmd = [
        "nvidia-smi",
        f"--query-gpu={','.join(DOCTOR_NVIDIA_FIELDS)}",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    rows: list[dict[str, str]] = []
    for line in completed.stdout.splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) != len(DOCTOR_NVIDIA_FIELDS):
            continue
        rows.append(dict(zip(DOCTOR_NVIDIA_FIELDS, values)))
    return rows


def _doctor_windows_commit_mib(timeout_sec: float = 10.0) -> int | None:
    """Windows commit limit in MiB (Win32_OperatingSystem.TotalVirtualMemorySize, KiB)."""
    command = "(Get-CimInstance Win32_OperatingSystem).TotalVirtualMemorySize"
    for shell in ("powershell", "pwsh"):
        try:
            completed = subprocess.run(
                [shell, "-NoProfile", "-Command", command],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if completed.returncode != 0:
            continue
        try:
            return int(int(completed.stdout.strip()) // 1024)
        except ValueError:
            continue
    return None


def _doctor_ctx_value(ctx: dict[str, Any], key: str, reader) -> Any:
    value = ctx.get(key, _DOCTOR_CTX_DEFAULT)
    if value is _DOCTOR_CTX_DEFAULT:
        return reader()
    return value


def probe_btrfs_park_cow(cfg: dict[str, Any], **ctx: Any) -> dict[str, str] | None | str:
    """Park dir on a btrfs mount: every park write is copy-on-write."""
    mount_table = _doctor_ctx_value(ctx, "mount_table", _doctor_mount_table)
    if not mount_table:
        return "skipped: no readable mount table"
    park_dir = str(ctx.get("park_dir") or cfg.get("park-dir") or "")
    if not park_dir:
        return "skipped: no park directory configured"
    fstype = _doctor_mount_for(park_dir, mount_table)
    if not fstype:
        return f"skipped: no mount entry for park dir {park_dir}"
    if fstype != "btrfs":
        return None
    return {
        "id": "btrfs_park_cow",
        "severity": "warning",
        "summary": f"park dir {park_dir} sits on a btrfs mount, so every park write is copy-on-write",
        "remediation": "place the park dir on a non-CoW filesystem, or run chattr +C on it before first park",
    }


def probe_linux_memlock_low(cfg: dict[str, Any], **ctx: Any) -> dict[str, str] | None | str:
    """Effective RLIMIT_MEMLOCK (min of finite soft and hard limits) below the hybrid host pin.

    The posture decides whether the limit is even in the way: a hybrid host pins its expert pages
    through ``mlock()`` in ``FileExpertSource::pin_cache_complement`` (engine/src/core/expert_source.cpp),
    so its RLIMIT_MEMLOCK has to cover the pin - the pin itself, with a 4 GiB floor for the narrow
    arenas that pin less than that.  An arena host pins through ``cudaHostAlloc``, which reaches the
    physical pages over the ``/dev/nvidia0`` ioctl and never asks the kernel for a locked-page
    allowance, so the same low limit is no problem there and the probe stays clear.  An unlimited
    limit never fires on any posture.

    Backward compatibility: injecting ``rlimit_memlock_bytes`` alone never reads the real host's hard
    limit; inject ``rlimit_memlock_hard_bytes`` as well to test a soft/hard pair.
    """
    if ctx.get("platform") != "linux":
        return None
    if ctx.get("host_expert_mode") != "hybrid":
        return None
    host_pin_mib = ctx.get("host_pin_mib") or 0
    floor_bytes = max(int(host_pin_mib), DOCTOR_MEMLOCK_MIN_MIB) * MIB_BYTES
    soft = _doctor_ctx_value(ctx, "rlimit_memlock_bytes", _doctor_rlimit_memlock_bytes)
    if soft is None:
        return "skipped: RLIMIT_MEMLOCK not readable on this host"
    if "rlimit_memlock_hard_bytes" in ctx:
        hard = ctx["rlimit_memlock_hard_bytes"]
    elif "rlimit_memlock_bytes" in ctx:
        hard = None
    else:
        hard = _doctor_rlimit_memlock_hard_bytes()
    finite_limits = [v for v in (soft, hard) if v is not None and v != DOCTOR_RLIMIT_UNLIMITED]
    if not finite_limits:
        return None
    effective = min(finite_limits)
    if effective >= floor_bytes:
        return None
    hard_binding = (
        hard is not None
        and hard != DOCTOR_RLIMIT_UNLIMITED
        and (soft == DOCTOR_RLIMIT_UNLIMITED or hard < soft)
    )
    if hard_binding:
        summary = (
            f"hard RLIMIT_MEMLOCK is {effective} bytes (soft {soft}), "
            f"below the {floor_bytes} the hybrid host pin asks for"
        )
    else:
        summary = f"soft RLIMIT_MEMLOCK is {effective} bytes, below the {floor_bytes} the hybrid host pin asks for"
    return {
        "id": "linux_memlock_low",
        "severity": "warning",
        "summary": summary,
        "remediation": (
            "set LimitMEMLOCK=infinity in the systemd service "
            "(or add '* hard memlock unlimited' and '* soft memlock unlimited' to "
            "/etc/security/limits.d/memlock.conf for rootless systemd and Podman hosts, "
            "or ulimit -l unlimited / --ulimit memlock=-1 for containers) before starting the engine"
        ),
    }


def probe_linux_swap_pressure(cfg: dict[str, Any], **ctx: Any) -> dict[str, str] | None | str:
    """Active swap plus vm.swappiness at or above the risk level on a pinned host."""
    if ctx.get("platform") != "linux":
        return "skipped: probe does not apply on windows"
    swap_devices = _doctor_ctx_value(ctx, "swap_devices", _doctor_swap_devices)
    if swap_devices is None:
        return "skipped: /proc/swaps not readable"
    if not swap_devices:
        return None
    swappiness = _doctor_ctx_value(ctx, "swappiness", _doctor_swappiness)
    if swappiness is None:
        return "skipped: /proc/sys/vm/swappiness not readable"
    if swappiness < DOCTOR_SWAPPINESS_AT_RISK:
        return None
    return {
        "id": "linux_swap_pressure",
        "severity": "warning",
        "summary": f"{len(swap_devices)} active swap device(s) with vm.swappiness={swappiness} put pinned pages at reclaim risk",
        "remediation": "lower vm.swappiness (sysctl vm.swappiness=10) or disable swap while the pinned engine serves",
    }


def probe_gpu_persistence_mode_off(cfg: dict[str, Any], **ctx: Any) -> dict[str, str] | None | str:
    """nvidia-smi reports persistence mode Disabled for the served GPU index."""
    rows = _doctor_ctx_value(ctx, "nvidia_rows", _doctor_nvidia_rows)
    if not rows:
        return "skipped: nvidia-smi unavailable or returned no GPU rows"
    gpu_index = str(ctx.get("gpu_index", 0))
    selected = None
    for row in rows:
        if str(row.get("index")) == gpu_index:
            selected = row
            break
    if selected is None:
        return f"skipped: GPU index {gpu_index} not in nvidia-smi output"
    if str(selected.get("persistence_mode", "")).strip().lower() not in ("disabled", "off"):
        return None
    return {
        "id": "gpu_persistence_mode_off",
        "severity": "warning",
        "summary": f"persistence mode is {selected.get('persistence_mode')} on GPU {gpu_index} ({selected.get('name')})",
        "remediation": "run nvidia-smi -pm 1 (or start nvidia-persistenced) so GPU state survives driver unloads between serve sessions",
    }


def probe_linux_zram_swap(cfg: dict[str, Any], **ctx: Any) -> dict[str, str] | None | str:
    """Active swap backed by a zram or ram device: spill and park pressure land back in RAM."""
    if ctx.get("platform") != "linux":
        return None
    swap_devices = _doctor_ctx_value(ctx, "swap_devices", _doctor_swap_devices)
    if swap_devices is None:
        return "skipped: /proc/swaps not readable"
    if not swap_devices:
        return None
    zram_devices: list[str] = []
    for dev in swap_devices:
        name = Path(str(dev).replace("\\", "/")).name.lower()
        if "zram" in name or _RAM_SWAP_NAME_RE.match(name) or name.startswith("ramdisk"):
            zram_devices.append(str(dev))
    if not zram_devices:
        return None
    joined = ", ".join(zram_devices)
    return {
        "id": "linux_zram_swap",
        "severity": "warning",
        "summary": f"active zram/ram swap device(s) ({joined}) keep spilled pages and park pressure in RAM",
        "remediation": (
            "back swap with a real disk-backed swap partition or swapfile (or disable zram swap while serving), "
            "and consider a larger --park-budget on disk so expert and KV spills do not land back in RAM"
        ),
    }


def probe_linux_session_compositor(cfg: dict[str, Any], **ctx: Any) -> dict[str, str] | None | str:
    """Desktop session compositor running on the same host shares VRAM with the engine (advisory)."""
    if ctx.get("platform") != "linux":
        return None
    compositors = _doctor_ctx_value(ctx, "session_processes", _doctor_session_processes)
    if compositors is None:
        return "skipped: /proc/*/comm not readable"
    matched = [str(name) for name in compositors if str(name) in DOCTOR_SESSION_COMPOSITORS]
    if not matched:
        return None
    joined = ", ".join(dict.fromkeys(matched))
    return {
        "id": "linux_session_compositor",
        "severity": "warning",
        "summary": f"desktop session compositor process(es) active ({joined}); GPU VRAM is shared with the session",
        "remediation": (
            "advisory only: reserve extra VRAM headroom with --vram-reserve-mib "
            "(or stop the desktop session while serving) if you hit VRAM pressure"
        ),
    }


def probe_windows_commit_headroom(cfg: dict[str, Any], **ctx: Any) -> dict[str, str] | None | str:
    """Windows commit limit below RAM plus the host pin the posture writes."""
    if ctx.get("platform") != "windows":
        return None
    commit_mib = _doctor_ctx_value(ctx, "windows_commit_mib", _doctor_windows_commit_mib)
    if commit_mib is None:
        return None
    ram_mib = int(cfg.get("ram") or 0)
    host_pin_mib = int(ctx.get("host_pin_mib") or 0)
    required = ram_mib + host_pin_mib
    if required <= 0 or commit_mib >= required:
        return None
    return {
        "id": "windows_commit_headroom",
        "severity": "warning",
        "summary": f"commit limit {commit_mib} MiB is below RAM {ram_mib} MiB + host pin {host_pin_mib} MiB the posture reserves",
        "remediation": "grow the paging file to at least RAM + the host pin (or lower HG_HOST_EXPERT_PIN_MIB / switch HG_HOST_EXPERT_MODE to mmap) before the commit charge peaks",
    }


def _doctor_cpu_governors() -> list[str] | None:
    """Read cpufreq scaling_governor values across CPU cores (None if unavailable)."""
    paths = sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor"))
    if not paths:
        return None
    values: list[str] = []
    for p in paths:
        try:
            text = p.read_text(encoding="utf-8", errors="replace").strip().lower()
            if text:
                values.append(text)
        except OSError:
            continue
    return values if values else None


def _doctor_cpu_epp() -> list[str] | None:
    """Read cpufreq energy_performance_preference values across CPU cores (None if unavailable)."""
    paths = sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/energy_performance_preference"))
    if not paths:
        return None
    values: list[str] = []
    for p in paths:
        try:
            text = p.read_text(encoding="utf-8", errors="replace").strip().lower()
            if text:
                values.append(text)
        except OSError:
            continue
    return values if values else None


def _parse_memlock_limit(raw: str) -> int | None:
    """Parse a systemd LimitMEMLOCK value into bytes (-1 for infinity/unlimited)."""
    val = raw.strip().lower()
    if not val:
        return None
    if val in ("infinity", "unlimited", "-1"):
        return DOCTOR_RLIMIT_UNLIMITED
    m = re.match(r"^(\d+)\s*([kmgtp]?)b?$", val)
    if not m:
        return None
    num = int(m.group(1))
    unit = m.group(2)
    mult = {"": 1, "k": 1024, "m": 1024 ** 2, "g": 1024 ** 3, "t": 1024 ** 4, "p": 1024 ** 5}[unit]
    return num * mult


def _doctor_systemd_user_memlock_bytes() -> int | None:
    """Read systemd user DefaultLimitMEMLOCK in bytes (-1 = infinity), or None if unreadable."""
    files: list[Path] = []
    base = Path("/etc/systemd/user.conf")
    if base.is_file():
        files.append(base)
    dropin_dir = Path("/etc/systemd/user.conf.d")
    if dropin_dir.is_dir():
        try:
            files.extend(sorted(dropin_dir.glob("*.conf")))
        except OSError:
            pass

    found: int | None = None
    for path in files:
        text = _doctor_read_text(str(path))
        if not text:
            continue
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith(";"):
                continue
            m = re.match(r"^DefaultLimitMEMLOCK\s*=\s*(.+)$", stripped, re.IGNORECASE)
            if m:
                parsed = _parse_memlock_limit(m.group(1))
                if parsed is not None:
                    found = parsed
    if found is not None:
        return found

    if os.environ.get("PATH"):
        try:
            completed = subprocess.run(
                ["systemctl", "--user", "show", "--property=DefaultLimitMEMLOCK", "--value"],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if completed.returncode == 0:
                return _parse_memlock_limit(completed.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            return None
    return None


def _doctor_nvme_apst_max_latency_us() -> int | None:
    """Read nvme_core default_ps_max_latency_us when at least one NVMe controller is present."""
    if not list(Path("/sys/class/nvme").glob("nvme*")):
        return None
    text = _doctor_read_text("/sys/module/nvme_core/parameters/default_ps_max_latency_us")
    if text is None:
        return None
    try:
        return int(text.strip())
    except ValueError:
        return None


def _doctor_nvme_pm_qos_us() -> list[int] | None:
    """Read per-controller NVMe pm_qos_latency_tolerance_us values (None if absent/unreadable)."""
    paths = sorted(Path("/sys/class/nvme").glob("nvme*/power/pm_qos_latency_tolerance_us"))
    if not paths:
        return None
    values: list[int] = []
    for p in paths:
        try:
            raw = p.read_text(encoding="utf-8", errors="replace").strip()
            values.append(int(raw))
        except (OSError, ValueError):
            continue
    return values if values else None


def _doctor_windows_se_lock_memory(timeout_sec: float = 4.0) -> bool | None:
    """Check whether the current Windows token holds SeLockMemoryPrivilege."""
    if os.name != "nt" or not os.environ.get("PATH"):
        return None
    try:
        completed = subprocess.run(
            ["whoami", "/priv"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return "SeLockMemoryPrivilege" in completed.stdout


def _doctor_windows_power_scheme(timeout_sec: float = 4.0) -> str | None:
    """Read the active Windows power scheme string via powercfg /getactivescheme."""
    if os.name != "nt" or not os.environ.get("PATH"):
        return None
    try:
        completed = subprocess.run(
            ["powercfg", "/getactivescheme"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    out = completed.stdout.strip()
    return out if out else None


def probe_linux_cpu_power_governor(cfg: dict[str, Any], **ctx: Any) -> dict[str, str] | None | str:
    """CPU powersave governor paired with power/balance_power EPP bottlenecks MoE ExpertPool decode."""
    if ctx.get("platform") != "linux":
        return "skipped: probe does not apply on windows"
    cpu_governors = _doctor_ctx_value(ctx, "cpu_governors", _doctor_cpu_governors)
    if not cpu_governors:
        return "skipped: cpufreq scaling_governor sysfs unavailable"
    cpu_epp = _doctor_ctx_value(ctx, "cpu_epp", _doctor_cpu_epp)
    govs = [str(g).strip().lower() for g in cpu_governors if str(g).strip()]
    epps = [str(e).strip().lower() for e in (cpu_epp or ()) if str(e).strip()]
    if any(g == "powersave" for g in govs) and (
        not epps or any(e in ("power", "balance_power") for e in epps)
    ):
        epp_desc = ", ".join(dict.fromkeys(epps)) if epps else "unreadable"
        return {
            "id": "linux_cpu_power_governor",
            "severity": "warning",
            "summary": (
                f"CPU scaling governor includes powersave with energy_performance_preference={epp_desc}; "
                "throttled CPU cores bottleneck MoE ExpertPool decode"
            ),
            "remediation": (
                "run ./tuneup.sh to set EPP to balance_performance "
                "(or governor to performance when EPP is unavailable)"
            ),
        }
    return None


def probe_linux_systemd_user_memlock(cfg: dict[str, Any], **ctx: Any) -> dict[str, str] | None | str:
    """Systemd user manager DefaultLimitMEMLOCK below the pinned memory requirement."""
    if ctx.get("platform") != "linux":
        return None
    host_expert_mode = ctx.get("host_expert_mode")
    arena_pin_gib = int(ctx.get("arena_pin_gib") or 0)
    if host_expert_mode != "hybrid" and arena_pin_gib <= 0:
        return None
    limit_bytes = _doctor_ctx_value(ctx, "systemd_user_memlock_bytes", _doctor_systemd_user_memlock_bytes)
    if limit_bytes is None:
        return "skipped: systemd user DefaultLimitMEMLOCK not readable"
    if limit_bytes == DOCTOR_RLIMIT_UNLIMITED:
        return None
    floor_bytes = max(int(ctx.get("host_pin_mib") or 0), DOCTOR_MEMLOCK_MIN_MIB) * MIB_BYTES
    if limit_bytes >= floor_bytes:
        return None
    return {
        "id": "linux_systemd_user_memlock",
        "severity": "warning",
        "summary": (
            f"systemd user DefaultLimitMEMLOCK is {limit_bytes} bytes, "
            f"below the {floor_bytes} bytes needed for pinned MoE host memory"
        ),
        "remediation": (
            "run ./tuneup.sh to install /etc/systemd/user.conf.d/99-hydragen-memlock.conf "
            "with DefaultLimitMEMLOCK=infinity"
        ),
    }


def probe_linux_nvme_apst_latency(cfg: dict[str, Any], **ctx: Any) -> dict[str, str] | None | str:
    """NVMe APST deep-sleep latency tolerance risks mid-stream PCIe drops during sustained MoE I/O."""
    if ctx.get("platform") != "linux":
        return None
    max_lat = _doctor_ctx_value(ctx, "nvme_apst_max_latency_us", _doctor_nvme_apst_max_latency_us)
    if max_lat is None:
        return "skipped: no NVMe controller or APST sysfs unavailable"
    pm_qos = _doctor_ctx_value(ctx, "nvme_pm_qos_us", _doctor_nvme_pm_qos_us)
    if max_lat >= 25000 and (not pm_qos or any(int(v) > 0 for v in pm_qos)):
        qos_desc = ", ".join(str(v) for v in pm_qos) if pm_qos else "unavailable"
        return {
            "id": "linux_nvme_apst_latency",
            "severity": "warning",
            "summary": (
                f"nvme_core default_ps_max_latency_us={max_lat} (pm_qos={qos_desc}); "
                "NVMe APST PS4 deep-sleep risks mid-stream PCIe drop under heavy park/spill I/O"
            ),
            "remediation": (
                "run ./tuneup.sh to set default_ps_max_latency_us=0 and "
                "pm_qos_latency_tolerance_us=0 persistently"
            ),
        }
    return None


def probe_windows_lock_memory_privilege(cfg: dict[str, Any], **ctx: Any) -> dict[str, str] | None | str:
    """Windows SeLockMemoryPrivilege missing on a host that pins MoE memory."""
    if ctx.get("platform") != "windows":
        return None
    host_expert_mode = ctx.get("host_expert_mode")
    arena_pin_gib = int(ctx.get("arena_pin_gib") or 0)
    if host_expert_mode != "hybrid" and arena_pin_gib <= 0:
        return None
    has_priv = _doctor_ctx_value(ctx, "windows_se_lock_memory", _doctor_windows_se_lock_memory)
    if has_priv is None:
        return "skipped: whoami /priv unavailable"
    if has_priv is False:
        return {
            "id": "windows_lock_memory_privilege",
            "severity": "warning",
            "summary": (
                "current Windows user lacks SeLockMemoryPrivilege (Lock pages in memory) "
                "needed for optimal pinned MoE host memory"
            ),
            "remediation": (
                "run .\\tuneup.ps1 to grant SeLockMemoryPrivilege (Lock pages in memory) "
                "to the current user"
            ),
        }
    return None


def probe_windows_power_plan(cfg: dict[str, Any], **ctx: Any) -> dict[str, str] | None | str:
    """Windows Balanced or Power saver plan throttles CPU frequency during MoE decode."""
    if ctx.get("platform") != "windows":
        return None
    scheme = _doctor_ctx_value(ctx, "windows_power_scheme", _doctor_windows_power_scheme)
    if not scheme:
        return "skipped: powercfg /getactivescheme unavailable"
    low = str(scheme).lower()
    if ("power saver" in low or "balanced" in low) and (
        "high performance" not in low and "ultimate performance" not in low
    ):
        return {
            "id": "windows_power_plan",
            "severity": "warning",
            "summary": (
                f"active Windows power plan ({scheme}) may throttle CPU cores during MoE decode"
            ),
            "remediation": "run .\\tuneup.ps1 to switch the active power plan to High performance",
        }
    return None


ENV_DOCTOR_PROBES = (
    probe_btrfs_park_cow,
    probe_linux_memlock_low,
    probe_linux_swap_pressure,
    probe_gpu_persistence_mode_off,
    probe_linux_zram_swap,
    probe_linux_session_compositor,
    probe_windows_commit_headroom,
    probe_linux_cpu_power_governor,
    probe_linux_systemd_user_memlock,
    probe_linux_nvme_apst_latency,
    probe_windows_lock_memory_privilege,
    probe_windows_power_plan,
)


def run_env_doctor(
    platform: str | None = None,
    ram_mib: int | None = None,
    gpu_index: int = 0,
    vram_mib: int = 0,
    park_dir: str | None = None,
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
    probes: list[Any] | None = None,
    **injected: Any,
) -> dict[str, Any]:
    """Run the C9 doctor probes and return the JSON-safe report.

    Posture comes from ``env`` (os.environ by default; the CLI overlays the
    config's env map so probes see what the engine would boot with).  Tests
    inject ``probes`` and any host read (mount_table, swap_devices, ...) to
    stay offline.  Never raises: every probe outcome lands in warnings,
    clear, or skipped.
    """
    plat = _current_platform(platform)
    resolved_ram = detect_ram_mib(ram_mib)
    posture_env = dict(os.environ if env is None else env)
    mode = posture_env.get("HG_HOST_EXPERT_MODE")
    tier = mode if mode and mode != "arena" else "full"
    host_pin_mib = 0
    try:
        host_pin_mib = int(posture_env.get("HG_HOST_EXPERT_PIN_MIB") or 0)
    except ValueError:
        pass
    arena_str = posture_env.get(ARENA_PIN_GIB_ENV_KEY) or posture_env.get("STRATA_ARENA_PIN_GIB")
    if arena_str is not None:
        try:
            arena_pin_gib = int(arena_str)
        except ValueError:
            arena_pin_gib = 0
    elif plat == "windows":
        arena_pin_gib = int(WIN_ARENA_PIN_GIB) if resolved_ram >= WIN_ARENA_PIN_RAM_THRESHOLD_MIB else 0
    else:
        arena_pin_gib = 2
    resolved_park = str(
        park_dir
        or posture_env.get("HG_PARK_DIR")
        or _arg_value([str(a) for a in (args or [])], "--park")
        or ""
    )

    cfg = {
        "platform": plat,
        "ram": resolved_ram,
        "park-dir": resolved_park,
        "args": [str(a) for a in (args or [])],
    }
    has_host_override = any(
        k in injected for k in ("distro_ids", "ostree_booted", "os_release_text")
    )
    if "os_release_text" in injected:
        os_release_text = injected["os_release_text"]
    elif not has_host_override and sys.platform.startswith("linux"):
        os_release_text = _doctor_read_text(OS_RELEASE_PATH)
    else:
        os_release_text = None
    if "ostree_booted" in injected:
        ostree_booted = injected["ostree_booted"]
    elif not has_host_override:
        ostree_booted = detect_ostree_booted()
    else:
        ostree_booted = None
    if "distro_ids" in injected:
        distro_ids_val = tuple(str(token) for token in (injected["distro_ids"] or ()))
    else:
        distro_ids_val = parse_os_release_ids(os_release_text)

    ctx: dict[str, Any] = {
        "platform": plat,
        "park_dir": resolved_park,
        "gpu_index": gpu_index,
        "vram_mib": vram_mib,
        "host_expert_mode": mode,
        "host_pin_mib": host_pin_mib,
        "arena_pin_gib": arena_pin_gib,
        # v0.3.5 Lane 5 (B1): generic ostree / os-release markers, injectable via **ctx.
        "distro_ids": distro_ids_val,
        "ostree_booted": ostree_booted,
        "os_release_text": os_release_text,
    }
    ctx.update(injected)
    distro_ids = [str(token) for token in (ctx.get("distro_ids") or ())]
    ostree_host = is_ostree_gaming_host(
        distro_ids=distro_ids_val,
        ostree_booted=ctx.get("ostree_booted"),
        os_release_text=ctx.get("os_release_text"),
    )

    warnings: list[dict[str, str]] = []
    clear: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    for probe in (probes if probes is not None else list(ENV_DOCTOR_PROBES)):
        probe_id = getattr(probe, "__name__", "probe")
        try:
            outcome = probe(cfg, **ctx)
        except Exception as exc:  # advisory: a broken host read is a skip, never a crash
            skipped.append({"id": probe_id, "reason": f"probe failed: {exc}"})
            continue
        if isinstance(outcome, dict):
            warnings.append(outcome)
        elif isinstance(outcome, str):
            skipped.append({"id": probe_id, "reason": outcome.removeprefix("skipped: ")})
        else:
            clear.append({"id": probe_id})

    return {
        "check_env": True,
        "platform": plat,
        "ram_mib": resolved_ram,
        "tier": tier,
        "park_dir": resolved_park,
        "gpu_index": gpu_index,
        "vram_mib": vram_mib,
        "host_expert_mode": mode,
        "host_pin_mib": host_pin_mib,
        "arena_pin_gib": arena_pin_gib,
        "distro_ids": distro_ids,
        "ostree_host": ostree_host,
        "warning_count": len(warnings),
        "warnings": warnings,
        "clear": clear,
        "skipped": skipped,
    }


def _format_output(decision: dict[str, Any], fmt: str) -> str:
    env_map: dict[str, str] = decision["env"]
    if fmt == "json":
        return json.dumps(decision, indent=2)
    if fmt in ("env", "shell"):
        return "\n".join(f"{k}={v}" for k, v in env_map.items())
    raise ValueError(f"unsupported format: {fmt!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute, apply, validate, or verify HydraGen configuration for host hardware and model tier.",
    )
    parser.add_argument("--model", default=None, help="Model id / preset slug (with --config, switches model and args).")
    parser.add_argument("--gguf", default=None, help="Path to a GGUF file (all split shards are summed).")
    parser.add_argument("--ple-gguf", default=None, help="Optional PLE sidecar GGUF path excluded from sibling shard totals.")
    parser.add_argument("--model-dir", default=None, help="Model directory override when switching --model.")
    parser.add_argument("--expert-profile", default=None, help="STRP expert-profile path (validated when passed).")
    parser.add_argument("--validate-expert-profile", default=None, help="Validate a STRP expert-profile file and exit.")
    parser.add_argument("--ram-mib", type=int, default=None, help="Override detected host RAM in MiB.")
    parser.add_argument("--platform", choices=("linux", "windows"), default=None, help="Override target platform.")
    parser.add_argument(
        "--cohosted",
        action="store_true",
        help="This host also runs a display or other services: never take the v0.3.4 dedicated-server exemption.",
    )
    parser.add_argument(
        "--host-expert-mode",
        choices=VALID_HOST_EXPERT_MODES,
        default=None,
        help="Write HG_HOST_EXPERT_MODE this way instead of the RAM law (arena writes no override at all).",
    )
    parser.add_argument(
        "--profile",
        type=lambda s: s.strip().lower(),
        choices=("high-precision", "precision", "balanced", "high-speed", "speed"),
        default=None,
        help="Apply 3-level structural tuning profile (high-precision|balanced|high-speed).",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help="Override detected CPU thread count (for testing / profile selection).",
    )
    parser.add_argument(
        "--lock-mem-ok",
        choices=("auto", "1", "0"),
        default="auto",
        help="Override OS lock-memory capability gate (auto|1|0).",
    )
    parser.add_argument("--specpilot", dest="specpilot", action="store_true", default=None,
                        help="With --config, write HG_SPECPILOT=1 into the config's env map.")
    parser.add_argument("--no-specpilot", dest="specpilot", action="store_false",
                        help="With --config, remove HG_SPECPILOT from the config's env map.")
    parser.add_argument("--mmproj", default=None, help=
                        "Vision projector (mmproj) GGUF path.  Omit it and configure.py searches the model GGUF "
                        "directory (and a pack-layout model's pack directory) for an unambiguous *mmproj*.gguf.")
    parser.add_argument("--vision", choices=VALID_VISION_MODES, default=None, help=
                        "Picture-encoder posture (default: auto).  auto/cpu run the encoder on the CPU on every "
                        "VRAM tier (\"gpu\": false, no VRAM reserve bump, 0 MiB of GPU memory touched); only an "
                        "explicit gpu asks the encoder for VRAM; off removes the config's vision block and the "
                        "--vision engine arg.  With --config and neither flag given, an existing vision block is "
                        "preserved untouched.")
    parser.add_argument("--gpu", type=int, default=None, help="GPU index to write when updating --config.")
    parser.add_argument("--park-budget", action="store_true", help="Print computed --park-budget in bytes and exit.")
    parser.add_argument("--park-dir", default=None, help="Directory whose free disk space bounds --park-budget.")
    parser.add_argument("--vram-reserve", action="store_true", help="Print computed --vram-reserve-mib and exit.")
    parser.add_argument("--vram-mib", type=int, default=0, help="GPU VRAM in MiB (for --vram-reserve).")
    parser.add_argument("--display-active", action="store_true", help="Whether a display is attached to the GPU.")
    parser.add_argument("--check-glibc-floor", default=None, help="Validate GLIBC_FLOOR string against host glibc.")
    parser.add_argument("--host-glibc", default=None, help="Override host glibc version string (for testing).")
    parser.add_argument("--check-env", "--doctor", dest="check_env", action="store_true",
                        help="Run the C9 host-environment doctor: seven advisory probes, JSON report on stdout, exit 0 always.")
    parser.add_argument("--config", default=None, help="Path to hydragen.json to update in place or verify.")
    parser.add_argument("--loop-adapter", default=None,
                        help="Path to Strata dual-coda loop adapter .safetensors (or 'none' to clear).")
    parser.add_argument("--loop-passes", type=int, choices=(2, 3), default=None,
                        help="Number of recurrent loop passes for --loop-adapter (2 or 3).")
    parser.add_argument("--loop-coda", choices=("universal", "compact"), default=None,
                        help="Coda adapter mode for --loop-adapter (universal or compact).")
    parser.add_argument("--verify", action="store_true", help="Poll /health loaded=true and run 16-token chat smoke test.")
    parser.add_argument("--verify-timeout", type=float, default=60.0, help="Timeout in seconds for --verify (default: 60).")
    parser.add_argument("--dry-run", action="store_true", help="Compute changes without writing --config.")
    parser.add_argument(
        "--format",
        choices=("json", "env", "shell"),
        default="json",
        help="Output format (default: json).",
    )
    args = parser.parse_args(argv)

    # An explicit --mmproj that is not a file is a packaging error the operator has to see, not a
    # silent fall back to the directory search.
    if args.mmproj is not None and str(args.mmproj).strip() and not Path(str(args.mmproj).strip()).is_file():
        print(f"configure.py: mmproj file not found: {args.mmproj}", file=sys.stderr)
        return 2

    if args.validate_expert_profile:
        ok, msg = validate_expert_profile(args.validate_expert_profile)
        print(msg, file=(sys.stdout if ok else sys.stderr))
        return 0 if ok else 1

    if args.check_glibc_floor is not None:
        ok, msg = check_glibc_floor(args.check_glibc_floor, host_text=args.host_glibc)
        print(msg, file=(sys.stdout if ok else sys.stderr))
        return 0 if ok else 1

    if args.check_env:
        cfg_args: list[str] = []
        cfg_env: dict[str, str] = {}
        cfg_path = Path(args.config) if args.config else DEFAULT_CONFIG_PATH
        if cfg_path.is_file():
            try:
                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                cfg_data = None
                print("configure.py: doctor: config unreadable, probing the host environment only", file=sys.stderr)
            if isinstance(cfg_data, dict):
                raw_args = cfg_data.get("args")
                if isinstance(raw_args, list):
                    cfg_args = [str(a) for a in raw_args]
                raw_env = cfg_data.get("env")
                if isinstance(raw_env, dict):
                    cfg_env = {str(k): str(v) for k, v in raw_env.items()}
        posture_env: dict[str, str] = dict(os.environ)
        posture_env.update(cfg_env)  # config wins: probes see what the engine would boot with
        report = run_env_doctor(
            platform=args.platform,
            ram_mib=args.ram_mib,
            gpu_index=args.gpu if args.gpu is not None else 0,
            vram_mib=args.vram_mib,
            park_dir=args.park_dir,
            args=cfg_args,
            env=posture_env,
        )
        for warning in report["warnings"]:
            print(f"configure.py: doctor: warning {warning['id']}: {warning['summary']}", file=sys.stderr)
            print(f"configure.py: doctor:   remediation: {warning['remediation']}", file=sys.stderr)
        for item in report["skipped"]:
            print(f"configure.py: doctor: skipped {item['id']}: {item['reason']}", file=sys.stderr)
        print(
            f"configure.py: doctor: {report['warning_count']} warning(s), "
            f"{len(report['clear'])} clear, {len(report['skipped'])} skipped on {report['platform']}",
            file=sys.stderr,
        )
        print(json.dumps(report, sort_keys=True))
        return 0

    if args.park_budget:
        print(compute_park_budget_bytes(park_dir=args.park_dir))
        return 0

    if args.vram_reserve:
        print(compute_vram_reserve_mib(args.vram_mib, display_active=args.display_active, platform_name=args.platform))
        return 0

    if args.verify:
        using_default_config = not args.config
        cfg_path = DEFAULT_CONFIG_PATH if using_default_config else Path(args.config)
        cfg_label = str(cfg_path) if using_default_config else args.config
        if not cfg_path.is_file():
            print(f"configure.py: config file not found: {cfg_label}", file=sys.stderr)
            return 2
        ok, msg = verify_server(cfg_path, timeout_sec=args.verify_timeout)
        if using_default_config:
            msg = f"{msg} config={cfg_label}"
        print(msg, file=(sys.stdout if ok else sys.stderr))
        return 0 if ok else 1

    if args.expert_profile:
        ok, msg = validate_expert_profile(args.expert_profile)
        if not ok:
            print(f"configure.py: {msg}", file=sys.stderr)
            return 1

    if args.config:
        cfg_path = Path(args.config)
        if not cfg_path.is_file():
            print(f"configure.py: config file not found: {cfg_path}", file=sys.stderr)
            return 2
        try:
            decision = update_config_file(
                cfg_path,
                model_id=args.model,
                gguf_path=args.gguf,
                ram_mib=args.ram_mib,
                expert_profile=args.expert_profile,
                model_dir=args.model_dir,
                gpu_index=args.gpu,
                platform_name=args.platform,
                dry_run=args.dry_run,
                cohosted=args.cohosted,
                host_expert_mode=args.host_expert_mode,
                specpilot=args.specpilot,
                mmproj=args.mmproj,
                vision_mode=args.vision,
                ple_gguf_path=args.ple_gguf,
                profile=args.profile,
                vram_mib=(args.vram_mib if args.vram_mib > 0 else None),
                display_active=args.display_active,
                cpu_threads=args.cpu_threads,
                lock_mem_ok=(None if args.lock_mem_ok == "auto" else (args.lock_mem_ok == "1")),
                loop_adapter=args.loop_adapter,
                loop_passes=args.loop_passes,
                loop_coda=args.loop_coda,
            )
        except ValueError as exc:
            print(f"configure.py: {exc}", file=sys.stderr)
            return 2
    else:
        decision = compute_config(
            model_id=args.model,
            gguf_path=args.gguf,
            ram_mib=args.ram_mib,
            platform_name=args.platform,
            cohosted=args.cohosted,
            host_expert_mode=args.host_expert_mode,
            ple_gguf_path=args.ple_gguf,
        )
        if args.vision is not None or args.mmproj is not None:
            decision["vision"] = compute_vision_block(
                None,
                gguf_path=args.gguf,
                exe_dir=Path(__file__).resolve().parents[2] / "build-release",
                mmproj=args.mmproj,
                vision_mode=args.vision,
                platform_name=args.platform,
            )

    out = _format_output(decision, args.format)
    if out:
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
