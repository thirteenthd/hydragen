#!/usr/bin/env python3
"""Host-RAM-aware expert-tier configurator for HydraGen (Python stdlib only).

Implements the v0.3.3 Stage C pinning law for ``HG_HOST_EXPERT_MODE`` and
``HG_HOST_EXPERT_PIN_MIB`` and rewrites the ``env`` section of ``hydragen.json``
in place (used directly, by ``install.{sh,ps1}``, and by
``update.{sh,ps1} --reconfigure``).

Engine anchors (verified in this tree):
  - ``engine/include/hydragen/hg_env.hpp:132`` defaults ``HG_HOST_EXPERT_MODE``
    to ``"arena"``.  At ``"arena"`` the ``FileExpertSource`` is never
    constructed, so ``HG_HOST_EXPERT_PIN_MIB`` is inert unless
    ``HG_HOST_EXPERT_MODE`` is explicitly written.
  - ``engine/src/hydragen/hydragen_serve.cpp:5287-5294`` reads
    ``HG_HOST_EXPERT_MODE`` unconditionally and refuses boot with exit code 3
    on any value outside ``arena|hybrid|mmap``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

GIB_BYTES = 1024 * 1024 * 1024
TIER_100B_MIN_SHARD_BYTES = 32 * GIB_BYTES

MMAP_CEILING_MIB = 24576
CEILING_35B_MIB = 56000
CEILING_100B_MIB = 88000

PIN_HEADROOM_35B_MIB = 16384
PIN_FLOOR_35B_MIB = 8192
PIN_CAP_35B_MIB = 24576

PIN_HEADROOM_100B_MIB = 28672
PIN_FLOOR_100B_MIB = 8192
PIN_CAP_100B_MIB = 32768

VALID_HOST_EXPERT_MODES = ("arena", "hybrid", "mmap")
MANAGED_ENV_KEYS = ("HG_HOST_EXPERT_MODE", "HG_HOST_EXPERT_PIN_MIB")

_SPLIT_GGUF_RE = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d+)-of-(?P<total>\d+)\.gguf$", re.IGNORECASE)

_TIER_35B_PREFIXES = ("qwen4-35b-a3b", "qwen3.6-35b-a3b")
_TIER_100B_PREFIXES = ("qwen3.8-flash-next",)
_TIER_100B_LEGACY_ALIASES = ("iq3_xxs", "iq3_s")


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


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
                        return total_bytes // (1024 * 1024) if total_bytes > 0 else 0
            except (OSError, subprocess.SubprocessError, ValueError):
                continue
        return 0

    return 0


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


def compute_host_expert_env(
    ram_mib: int,
    tier: str,
) -> dict[str, str]:
    """Compute ``HG_HOST_EXPERT_*`` env overrides for ``(ram_mib, tier)``.

    Returns an empty dict when host RAM is unreadable (<= 0) or at/above the
    tier ceiling (full-pinned posture, leaving the engine's default ``arena``
    behavior untouched).
    """
    if tier not in ("35b", "100b"):
        raise ValueError(f"unsupported model tier: {tier!r}")

    if ram_mib <= 0:
        return {}

    if ram_mib < MMAP_CEILING_MIB:
        # on a 16 GB host an 8 GiB pin floor would lock half of physical RAM.
        result = {"HG_HOST_EXPERT_MODE": "mmap"}
    elif tier == "35b":
        if ram_mib >= CEILING_35B_MIB:
            return {}
        pin_mib = _clamp(ram_mib - PIN_HEADROOM_35B_MIB, PIN_FLOOR_35B_MIB, PIN_CAP_35B_MIB)
        result = {
            "HG_HOST_EXPERT_MODE": "hybrid",
            "HG_HOST_EXPERT_PIN_MIB": str(pin_mib),
        }
    else:
        if ram_mib >= CEILING_100B_MIB:
            return {}
        pin_mib = _clamp(ram_mib - PIN_HEADROOM_100B_MIB, PIN_FLOOR_100B_MIB, PIN_CAP_100B_MIB)
        result = {
            "HG_HOST_EXPERT_MODE": "hybrid",
            "HG_HOST_EXPERT_PIN_MIB": str(pin_mib),
        }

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
) -> dict[str, Any]:
    """Resolve RAM, model tier, and ``HG_HOST_EXPERT_*`` overrides."""
    resolved_ram = detect_ram_mib(ram_mib)
    tier, shard_bytes = classify_model_tier(
        model_id=model_id,
        gguf_path=gguf_path,
        total_shard_bytes=total_shard_bytes,
    )
    env_overrides = compute_host_expert_env(resolved_ram, tier)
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
    }


def _arg_value(args: list[str], flag: str) -> str | None:
    if flag in args:
        idx = args.index(flag)
        if idx + 1 < len(args):
            return str(args[idx + 1])
    return None


def apply_to_config_dict(
    cfg: dict[str, Any],
    model_id: str | None = None,
    gguf_path: str | Path | None = None,
    ram_mib: int | None = None,
) -> dict[str, Any]:
    """Compute host-expert overrides for ``cfg`` and apply them to ``cfg['env']``."""
    args_list = [str(a) for a in cfg.get("args", [])] if isinstance(cfg.get("args"), list) else []
    eff_model = model_id if model_id is not None else str(cfg.get("model_name") or "")
    eff_gguf: str | Path | None = gguf_path
    if eff_gguf is None:
        eff_gguf = _arg_value(args_list, "--gguf") or _arg_value(args_list, "--native")

    decision = compute_config(model_id=eff_model, gguf_path=eff_gguf, ram_mib=ram_mib)

    env_map = cfg.get("env")
    if not isinstance(env_map, dict):
        env_map = {}
    else:
        env_map = dict(env_map)

    for key in MANAGED_ENV_KEYS:
        env_map.pop(key, None)
    env_map.update(decision["env"])
    cfg["env"] = env_map
    return decision


def update_config_file(
    config_path: str | Path,
    model_id: str | None = None,
    gguf_path: str | Path | None = None,
    ram_mib: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Rewrite ``hydragen.json`` in place with refreshed ``HG_HOST_EXPERT_*`` keys."""
    path = Path(config_path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} does not contain a JSON object")

    before_env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
    before = {k: before_env[k] for k in MANAGED_ENV_KEYS if k in before_env}

    decision = apply_to_config_dict(cfg, model_id=model_id, gguf_path=gguf_path, ram_mib=ram_mib)
    after = dict(decision["env"])
    decision["config_path"] = str(path)
    decision["previous_env"] = before
    decision["changed"] = before != after
    decision["dry_run"] = dry_run

    if not dry_run:
        path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return decision


def _format_output(decision: dict[str, Any], fmt: str) -> str:
    env_map: dict[str, str] = decision["env"]
    if fmt == "json":
        return json.dumps(decision, indent=2)
    if fmt == "env":
        return "\n".join(f"{k}={v}" for k, v in env_map.items())
    if fmt == "shell":
        lines = [f"{k}={v}" for k, v in env_map.items()]
        return "\n".join(lines)
    raise ValueError(f"unsupported format: {fmt!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute or apply HydraGen HG_HOST_EXPERT_* settings for host RAM and model tier.",
    )
    parser.add_argument("--model", default=None, help="Model id / preset slug (e.g. qwen3.8-flash-next-iq3_xxs).")
    parser.add_argument("--gguf", default=None, help="Path to a GGUF file (all split shards are summed).")
    parser.add_argument("--ram-mib", type=int, default=None, help="Override detected host RAM in MiB.")
    parser.add_argument("--config", default=None, help="Path to hydragen.json to update in place.")
    parser.add_argument("--dry-run", action="store_true", help="Compute changes without writing --config.")
    parser.add_argument(
        "--format",
        choices=("json", "env", "shell"),
        default="json",
        help="Output format (default: json).",
    )
    args = parser.parse_args(argv)

    if args.config:
        cfg_path = Path(args.config)
        if not cfg_path.is_file():
            print(f"configure.py: config file not found: {cfg_path}", file=sys.stderr)
            return 2
        decision = update_config_file(
            cfg_path,
            model_id=args.model,
            gguf_path=args.gguf,
            ram_mib=args.ram_mib,
            dry_run=args.dry_run,
        )
    else:
        decision = compute_config(
            model_id=args.model,
            gguf_path=args.gguf,
            ram_mib=args.ram_mib,
        )

    out = _format_output(decision, args.format)
    if out:
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
