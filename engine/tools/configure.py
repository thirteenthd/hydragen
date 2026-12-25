#!/usr/bin/env python3
"""Host-RAM-aware expert-tier configurator for HydraGen (Python stdlib only).

Implements the v0.3.3 Stage C pinning law plus the v0.3.4 C1 amendment (a 64 GB
class Linux dedicated server running an IQ3_XXS-class 100B model keeps the
engine's own ``arena`` posture instead of a hybrid host-expert override),
hardware/policy helpers, STRP validation, model-switching ``--reconfigure``, and
``--verify`` health + 16-token chat completion smoke check.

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


def gguf_total_shard_bytes(gguf_path: str | Path | None) -> int:
    """Return total byte size on disk for a GGUF file and all sibling split shards.

    Split GGUFs follow ``<prefix>-00001-of-0000N.gguf`` naming; every matching
    shard sharing the same prefix and total count in the same directory is
    summed so a small first shard cannot misclassify a large model.
    """
    if not gguf_path:
        return 0
    path = Path(gguf_path)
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
) -> tuple[str, int]:
    """Classify a model as ``"100b"`` or ``"35b"``, returning ``(tier, shard_bytes)``.

    Rules:
      - 35B tier: ids matching ``qwen4-35b-a3b-*`` or ``qwen3.6-35b-a3b-*``
        (including bare family names).
      - 100B tier: ids matching ``qwen3.8-flash-next-*`` (including bare
        family name and legacy ``iq3_xxs`` / ``iq3_s`` aliases), OR a custom
        ``--gguf`` whose total shard bytes on disk are >= 32 GiB.
    """
    shard_bytes = (
        int(total_shard_bytes)
        if total_shard_bytes is not None
        else gguf_total_shard_bytes(gguf_path)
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


def compute_config(
    model_id: str | None = None,
    gguf_path: str | Path | None = None,
    ram_mib: int | None = None,
    total_shard_bytes: int | None = None,
    platform_name: str | None = None,
    cohosted: bool = False,
    host_expert_mode: str | None = None,
) -> dict[str, Any]:
    """Resolve RAM, model tier, and ``HG_HOST_EXPERT_*`` / ``HG_ARENA_PIN_GIB`` overrides."""
    resolved_ram = detect_ram_mib(ram_mib)
    tier, shard_bytes = classify_model_tier(
        model_id=model_id,
        gguf_path=gguf_path,
        total_shard_bytes=total_shard_bytes,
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
) -> dict[str, Any]:
    """Compute host-expert overrides for ``cfg`` and apply them to ``cfg['env']``.

    When ``model_id`` is explicitly provided, also switches ``model_name``,
    ``aliases``, model path ``args``, and ``tokenizer``.  When ``model_id`` is
    omitted, preserves existing ``model_name`` and paths.  Keys configure.py owns
    (``MANAGED_ENV_KEYS``) are dropped and rewritten from this decision; every other
    entry - an operator's ``HG_SPECPILOT``, ``CUDA_MODULE_LOADING``, anything else -
    is left exactly as it was.  ``specpilot`` is applied only when set: ``True``
    writes ``HG_SPECPILOT=1``, ``False`` removes it, ``None`` leaves the key alone.
    """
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

    decision = compute_config(
        model_id=eff_model,
        gguf_path=eff_gguf,
        ram_mib=ram_mib,
        platform_name=platform_name,
        cohosted=cohosted,
        host_expert_mode=host_expert_mode,
    )

    env_map = cfg.get("env")
    if not isinstance(env_map, dict):
        env_map = {}
    else:
        env_map = dict(env_map)

    for key in MANAGED_ENV_KEYS:
        env_map.pop(key, None)
    env_map.update(decision["env"])
    if specpilot is not None:
        if specpilot:
            env_map[SPECPILOT_ENV_KEY] = "1"
        else:
            env_map.pop(SPECPILOT_ENV_KEY, None)
    cfg["env"] = env_map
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
) -> dict[str, Any]:
    """Rewrite ``hydragen.json`` in place with refreshed policy keys (and optional model switch)."""
    path = Path(config_path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} does not contain a JSON object")

    before_model = cfg.get("model_name")
    before_args = list(cfg.get("args", [])) if isinstance(cfg.get("args"), list) else []
    before_env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
    before = {k: before_env[k] for k in MANAGED_ENV_KEYS if k in before_env}
    if specpilot is not None and SPECPILOT_ENV_KEY in before_env:
        before[SPECPILOT_ENV_KEY] = before_env[SPECPILOT_ENV_KEY]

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
    )
    after = dict(decision["env"])
    if specpilot is not None and SPECPILOT_ENV_KEY in cfg["env"]:
        after[SPECPILOT_ENV_KEY] = cfg["env"][SPECPILOT_ENV_KEY]
    decision["config_path"] = str(path)
    decision["model_name"] = cfg.get("model_name")
    decision["previous_env"] = before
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
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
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
    parser.add_argument("--specpilot", dest="specpilot", action="store_true", default=None,
                        help="With --config, write HG_SPECPILOT=1 into the config's env map.")
    parser.add_argument("--no-specpilot", dest="specpilot", action="store_false",
                        help="With --config, remove HG_SPECPILOT from the config's env map.")
    parser.add_argument("--gpu", type=int, default=None, help="GPU index to write when updating --config.")
    parser.add_argument("--park-budget", action="store_true", help="Print computed --park-budget in bytes and exit.")
    parser.add_argument("--park-dir", default=None, help="Directory whose free disk space bounds --park-budget.")
    parser.add_argument("--vram-reserve", action="store_true", help="Print computed --vram-reserve-mib and exit.")
    parser.add_argument("--vram-mib", type=int, default=0, help="GPU VRAM in MiB (for --vram-reserve).")
    parser.add_argument("--display-active", action="store_true", help="Whether a display is attached to the GPU.")
    parser.add_argument("--check-glibc-floor", default=None, help="Validate GLIBC_FLOOR string against host glibc.")
    parser.add_argument("--host-glibc", default=None, help="Override host glibc version string (for testing).")
    parser.add_argument("--config", default=None, help="Path to hydragen.json to update in place or verify.")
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

    if args.validate_expert_profile:
        ok, msg = validate_expert_profile(args.validate_expert_profile)
        print(msg, file=(sys.stdout if ok else sys.stderr))
        return 0 if ok else 1

    if args.check_glibc_floor is not None:
        ok, msg = check_glibc_floor(args.check_glibc_floor, host_text=args.host_glibc)
        print(msg, file=(sys.stdout if ok else sys.stderr))
        return 0 if ok else 1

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
        )

    out = _format_output(decision, args.format)
    if out:
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
