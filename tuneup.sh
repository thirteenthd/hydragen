#!/usr/bin/env bash
# HydraGen idempotent host tuneup helper (Linux).
#
# Runs engine/tools/configure.py --check-env to inspect the host, builds a
# minimal idempotent remediation plan for ONLY the warnings detected on this
# host, and applies them after confirmation (or immediately with --yes).
#
# Usage:
#   ./tuneup.sh
#   ./tuneup.sh --check
#   ./tuneup.sh --dry-run
#   ./tuneup.sh --yes --config ./hydragen.json
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

CONFIG_PATH="$REPO_DIR/hydragen.json"
DRY_RUN=0
ASSUME_YES=0
CHECK_ONLY=0
NO_SERVICE_RESTART=0

usage() {
  cat <<'EOF'
HydraGen idempotent host tuneup helper (Linux)

Options:
  --config PATH          Path to hydragen.json (default: <repo>/hydragen.json)
  --dry-run              Print planned remediation commands without sudo or edits
  --yes, -y              Apply planned remediation without interactive [Y/n] prompt
  --check                Run configure.py --check-env, print summary, exit 0 (clean) or 2 (warnings)
  --no-service-restart   Do not restart active hydragen.service after applying changes
  -h, --help             Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --config) CONFIG_PATH="${2:?--config requires a file path}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --yes|-y) ASSUME_YES=1; shift ;;
    --check) CHECK_ONLY=1; shift ;;
    --no-service-restart) NO_SERVICE_RESTART=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "tuneup.sh: unknown argument: $1 (try --help)" >&2; exit 2 ;;
  esac
done

case "$CONFIG_PATH" in
  /*|[A-Za-z]:/*|[A-Za-z]:\\*) ;;
  *) CONFIG_PATH="$REPO_DIR/$CONFIG_PATH" ;;
esac

resolve_python() {
  if [ -x "$REPO_DIR/.venv/bin/python" ]; then
    printf '%s' "$REPO_DIR/.venv/bin/python"
    return 0
  fi
  for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys' >/dev/null 2>&1; then
      printf '%s' "$cand"
      return 0
    fi
  done
  return 1
}

PYBIN="$(resolve_python || true)"
if [ -z "$PYBIN" ]; then
  echo "tuneup.sh: python3 not found; cannot run engine/tools/configure.py" >&2
  exit 1
fi

CFG_ARG="$CONFIG_PATH"
if command -v cygpath >/dev/null 2>&1; then
  case "$PYBIN" in
    *.exe|*.EXE) CFG_ARG="$(cygpath -m "$CONFIG_PATH")" ;;
  esac
fi

DOCTOR_JSON="$("$PYBIN" "$REPO_DIR/engine/tools/configure.py" --check-env --config "$CFG_ARG" 2>/dev/null || true)"
if [ -z "$DOCTOR_JSON" ]; then
  echo "tuneup.sh: configure.py --check-env returned no JSON output" >&2
  exit 1
fi

PARSED="$("$PYBIN" - "$DOCTOR_JSON" <<'PYEOF'
import json, sys

data = json.loads(sys.argv[1])
warnings = data.get("warnings") or []
ids = [str(w.get("id", "")) for w in warnings if w.get("id")]
park_dir = str(data.get("park_dir") or "")
print(f"COUNT={len(ids)}")
print(f"PARK_DIR={park_dir}")
for wid in ids:
    print(f"WARN={wid}")
for w in warnings:
    print(f"MSG={w.get('id', '')}: {w.get('summary', '')}")
PYEOF
)"

WARN_COUNT=0
PARK_DIR=""
WARN_IDS=()
WARN_MSGS=()
while IFS= read -r line; do
  case "$line" in
    COUNT=*) WARN_COUNT="${line#COUNT=}" ;;
    PARK_DIR=*) PARK_DIR="${line#PARK_DIR=}" ;;
    WARN=*) WARN_IDS+=("${line#WARN=}") ;;
    MSG=*) WARN_MSGS+=("${line#MSG=}") ;;
  esac
done <<< "$PARSED"

if [ "$CHECK_ONLY" -eq 1 ]; then
  if [ "$WARN_COUNT" -eq 0 ]; then
    echo "tuneup.sh: host environment clean (0 warnings)."
    exit 0
  fi
  echo "tuneup.sh: $WARN_COUNT host environment warning(s) detected:"
  for msg in "${WARN_MSGS[@]}"; do
    echo "  - $msg"
  done
  exit 2
fi

if [ "$WARN_COUNT" -eq 0 ]; then
  echo "tuneup.sh: host environment clean (0 warnings); nothing to apply."
  exit 0
fi

has_warn() {
  local target="$1"
  local w
  for w in "${WARN_IDS[@]}"; do
    if [ "$w" = "$target" ]; then
      return 0
    fi
  done
  return 1
}

PLAN_CMDS=()
PLAN_NOTES=()
PRIV_SCRIPT=""
MEMLOCK_ADDED=0

append_priv() {
  if [ -n "$PRIV_SCRIPT" ]; then
    PRIV_SCRIPT="${PRIV_SCRIPT}"$'\n'"$1"
  else
    PRIV_SCRIPT="$1"
  fi
}

if has_warn "linux_swap_pressure"; then
  PLAN_CMDS+=("write /etc/sysctl.d/99-hydragen.conf (vm.swappiness=10)")
  PLAN_CMDS+=("sysctl -w vm.swappiness=10")
  append_priv 'printf "vm.swappiness=10\n" > /etc/sysctl.d/99-hydragen.conf'
  append_priv 'sysctl -w vm.swappiness=10'
fi

if has_warn "linux_memlock_low" || has_warn "linux_systemd_user_memlock"; then
  if [ "$MEMLOCK_ADDED" -eq 0 ]; then
    MEMLOCK_ADDED=1
    PLAN_CMDS+=("write /etc/security/limits.d/99-hydragen-memlock.conf (* soft/hard memlock unlimited)")
    PLAN_CMDS+=("write /etc/systemd/user.conf.d/99-hydragen-memlock.conf (DefaultLimitMEMLOCK=infinity)")
    PLAN_CMDS+=("prlimit --pid <systemd --user PID> --memlock=unlimited:unlimited (when running)")
    append_priv 'mkdir -p /etc/security/limits.d /etc/systemd/user.conf.d'
    append_priv 'printf "* soft memlock unlimited\n* hard memlock unlimited\n" > /etc/security/limits.d/99-hydragen-memlock.conf'
    append_priv 'printf "[Manager]\nDefaultLimitMEMLOCK=infinity\n" > /etc/systemd/user.conf.d/99-hydragen-memlock.conf'
    append_priv 'USER_SYSTEMD_PID="$(pgrep -u "${SUDO_UID:-$(id -u)}" -f "systemd --user" 2>/dev/null | head -n 1 || true)"; if [ -n "$USER_SYSTEMD_PID" ] && command -v prlimit >/dev/null 2>&1; then prlimit --pid "$USER_SYSTEMD_PID" --memlock=unlimited:unlimited || true; fi'
  fi
fi

if has_warn "linux_cpu_power_governor"; then
  PLAN_CMDS+=("set cpufreq energy_performance_preference=balance_performance where writable (never changing scaling_max_freq), else scaling_governor=performance when listed in scaling_available_governors")
  append_priv 'for d in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do
  [ -d "$d" ] || continue
  if [ -w "$d/energy_performance_preference" ]; then
    printf "balance_performance" > "$d/energy_performance_preference" 2>/dev/null || true
  elif [ -f "$d/scaling_available_governors" ] && [ -w "$d/scaling_governor" ]; then
    if grep -qw "performance" "$d/scaling_available_governors"; then
      printf "performance" > "$d/scaling_governor" 2>/dev/null || true
    fi
  fi
done'
fi

if has_warn "gpu_persistence_mode_off"; then
  PLAN_CMDS+=("nvidia-smi -pm 1 (and systemctl enable --now nvidia-persistenced if unit exists)")
  append_priv 'if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi -pm 1 || true; fi'
  append_priv 'if command -v systemctl >/dev/null 2>&1 && systemctl list-unit-files nvidia-persistenced.service >/dev/null 2>&1; then systemctl enable --now nvidia-persistenced || true; fi'
fi

if has_warn "btrfs_park_cow"; then
  if [ -n "$PARK_DIR" ]; then
    QUOTED_PARK_DIR="$(printf '%q' "$PARK_DIR")"
    PLAN_CMDS+=("chattr +C $QUOTED_PARK_DIR")
    PLAN_NOTES+=("note: chattr +C applies NoCOW to new park files; existing files keep their old extents.")
    append_priv "if [ -d $QUOTED_PARK_DIR ]; then chattr +C $QUOTED_PARK_DIR || true; fi"
  else
    PLAN_NOTES+=("note: btrfs_park_cow warning reported, but no park_dir was configured.")
  fi
fi

if has_warn "linux_nvme_apst_latency"; then
  PLAN_CMDS+=("write 0 to /sys/class/nvme/nvme*/power/pm_qos_latency_tolerance_us and /sys/module/nvme_core/parameters/default_ps_max_latency_us when present")
  if [ -e /run/ostree-booted ]; then
    PLAN_CMDS+=("rpm-ostree kargs --append-if-missing=nvme_core.default_ps_max_latency_us=0")
    append_priv 'if command -v rpm-ostree >/dev/null 2>&1; then rpm-ostree kargs --append-if-missing=nvme_core.default_ps_max_latency_us=0 || true; fi'
  else
    PLAN_CMDS+=("write /etc/modprobe.d/99-hydragen-nvme.conf (options nvme_core default_ps_max_latency_us=0)")
    append_priv 'mkdir -p /etc/modprobe.d; printf "options nvme_core default_ps_max_latency_us=0\n" > /etc/modprobe.d/99-hydragen-nvme.conf'
  fi
  PLAN_NOTES+=("note: persistent NVMe APST changes take full effect after your next manual reboot (tuneup.sh never auto-reboots).")
  append_priv 'for f in /sys/class/nvme/nvme*/power/pm_qos_latency_tolerance_us; do [ -w "$f" ] && printf "0" > "$f" 2>/dev/null || true; done'
  append_priv 'if [ -w /sys/module/nvme_core/parameters/default_ps_max_latency_us ]; then printf "0" > /sys/module/nvme_core/parameters/default_ps_max_latency_us 2>/dev/null || true; fi'
fi

echo "tuneup.sh: detected $WARN_COUNT warning(s):"
for msg in "${WARN_MSGS[@]}"; do
  echo "  - $msg"
done

if [ "${#PLAN_CMDS[@]}" -eq 0 ]; then
  for note in "${PLAN_NOTES[@]}"; do
    echo "tuneup.sh: $note"
  done
  echo "tuneup.sh: no automated Linux remediation commands apply to the reported warnings."
  exit 0
fi

echo ""
echo "tuneup.sh: planned remediation:"
for cmd in "${PLAN_CMDS[@]}"; do
  echo "  * $cmd"
done
for note in "${PLAN_NOTES[@]}"; do
  echo "  ($note)"
done

if [ "$DRY_RUN" -eq 1 ]; then
  echo ""
  echo "tuneup.sh: --dry-run set; no commands executed and no files modified."
  exit 0
fi

if [ "$ASSUME_YES" -eq 0 ]; then
  if [ ! -t 0 ] && [ "${HYDRAGEN_ASSUME_TTY:-0}" != "1" ]; then
    echo "tuneup.sh: non-interactive stdin without --yes; exiting without changes."
    exit 0
  fi
  printf "Apply these host tuning changes now? [Y/n] "
  REPLY=""
  read -r REPLY || true
  case "$REPLY" in
    ""|[Yy]|[Yy][Ee][Ss]) ;;
    *) echo "tuneup.sh: aborted by user; no changes applied."; exit 0 ;;
  esac
fi

if [ "$(id -u)" -eq 0 ]; then
  bash -c "$PRIV_SCRIPT"
else
  sudo bash -c "$PRIV_SCRIPT"
fi

if [ "$NO_SERVICE_RESTART" -eq 0 ] && command -v systemctl >/dev/null 2>&1; then
  if systemctl --user is-active --quiet hydragen.service 2>/dev/null; then
    echo "tuneup.sh: restarting active hydragen.service ..."
    systemctl --user restart hydragen.service
  fi
fi

echo ""
echo "tuneup.sh: post-tuneup check:"
"$PYBIN" "$REPO_DIR/engine/tools/configure.py" --check-env --config "$CFG_ARG" >/dev/null || true
