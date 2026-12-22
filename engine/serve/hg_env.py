"""hg_env - the unified HydraGen environment lookup (M6, §357, deliverable 2).

ONE rule for every HydraGen knob: the operator sets HG_<NAME>; the legacy names HYDRAGEN_V2_<NAME> and
STRATA_<NAME> still resolve, in this precedence order:

    HG_<NAME>  >  HYDRAGEN_V2_<NAME>  >  STRATA_<NAME>

A legacy name that resolves prints ONE deprecation warning per variable name to stderr (the first
resolution of that name in this process) and keeps working - the v0.1.0 release cut renames the surface,
it does not break it.  reset_deprecation_warnings() is the test hook.

The semantics mirror engine/include/hydragen/hg_env.hpp exactly: env() is a drop-in for
os.environ.get (raw string or default), env_bool treats "set and not starting with '0'" as ON, and
env_int/env_float treat an empty value as unset.
"""
import os
import sys
import threading

_warn_lock = threading.Lock()
_warned = set()


def reset_deprecation_warnings():
    """Test hook: forget which legacy names have already warned."""
    with _warn_lock:
        _warned.clear()


def _warn_once(legacy: str, modern: str) -> None:
    with _warn_lock:
        first = legacy not in _warned
        if first:
            _warned.add(legacy)
    if first:
        print(f"hydragen: {legacy} is deprecated, set {modern} instead", file=sys.stderr)


def env(name: str, default=None, environ=None):
    """The raw lookup. `name` is the modern HG_* spelling; when it is unset the legacy spellings
    HYDRAGEN_V2_<rest> and STRATA_<rest> are tried in order and the first hit wins (with its one-time
    deprecation warning). Returns `default` when nothing is set. A name outside the HG_* family resolves
    to itself only - the fallback chain is derived from the HG_ prefix and nothing else. `environ` is an
    optional mapping to read instead of os.environ (replicas.py injects one for its tests)."""
    src = os.environ if environ is None else environ
    v = src.get(name)
    if v is not None:
        return v
    if isinstance(name, str) and name.startswith("HG_"):
        rest = name[3:]
        for pfx in ("HYDRAGEN_V2_", "STRATA_"):
            legacy = pfx + rest
            v = src.get(legacy)
            if v is not None:
                _warn_once(legacy, name)
                return v
    return default


def env_bool(name: str, default: bool = False) -> bool:
    """Set and not starting with '0' is ON; unset is the default (the hg_env_bool rule)."""
    v = env(name)
    return (v[0] != "0") if v else default


def env_int(name: str, default: int = 0) -> int:
    """Set and non-empty parses as int; unset or empty is the default. A non-numeric value raises
    ValueError exactly like int(os.environ.get(...)) at the migrated call sites."""
    v = env(name)
    return int(v) if v not in (None, "") else default


def env_float(name: str, default: float = 0.0) -> float:
    v = env(name)
    return float(v) if v not in (None, "") else default


def v021_c4_coalesce() -> bool:
    """v0.2.1 F4b: pair coalescing, delta-token COALESCE_TOKENS pricing, and bounded busy wait (default OFF)."""
    return env_bool("HG_V021_C4_COALESCE", False)


def v021_c4_wait_ms() -> int:
    """v0.2.1 F4b: bounded arrival-coalescing wait in ms when HG_V021_C4_COALESCE=1 and a slot is busy."""
    return max(0, env_int("HG_V021_C4_WAIT_MS", 25))
