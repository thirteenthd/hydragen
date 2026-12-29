#!/usr/bin/env bash
# HydraGen two-track engine profile & host OS tuneup helper (Linux).
#
# Track 1 (unprivileged user-space):
#   Applies an engine structural profile to hydragen.json via
#   engine/tools/configure.py --config ... --profile ... (never uses sudo).
#
# Track 2 (privileged OS tuning, strictly separated):
#   Runs engine/tools/configure.py --check-env to inspect the host, builds a
#   minimal idempotent remediation plan for ONLY the warnings detected on this
#   host, and lets you apply via sudo ([A]), print manual commands ([M]), or
#   skip ([S]).
#
# Usage:
#   ./tuneup.sh
#   ./tuneup.sh --check
#   ./tuneup.sh --dry-run
#   ./tuneup.sh --profile balanced --engine-only
#   ./tuneup.sh --print-os-commands
#   ./tuneup.sh --yes --config ./hydragen.json
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

CONFIG_PATH="$REPO_DIR/hydragen.json"
DRY_RUN=0
ASSUME_YES=0
CHECK_ONLY=0
NO_SERVICE_RESTART=0
PROFILE=""
ENGINE_ONLY=0
OS_ONLY=0
OS_TUNEUP=""
PRINT_OS_COMMANDS=0

usage() {
  cat <<'EOF'
HydraGen two-track engine profile & host OS tuneup helper (Linux)

Options:
  --config PATH          Path to hydragen.json (default: <repo>/hydragen.json)
  --profile LEVEL        Track 1 engine structural profile:
                         high-precision | precision | balanced | high-speed | speed
  --engine-only          Run Track 1 only; skip Track 2 OS check/prompt/elevation
  --os-only              Skip Track 1; run Track 2 OS check/prompt/remediation only
  --os-tuneup MODE       Track 2 OS tuning mode: auto | print | skip
  --print-os-commands    Equivalent to --os-only --os-tuneup print (no elevation)
  --dry-run              Print planned changes without sudo or edits
  --yes, -y              Apply without interactive prompts
  --check                Run configure.py --check-env, print summary, exit 0 (clean) or 2 (warnings)
  --no-service-restart   Do not restart active hydragen.service after applying changes
  -h, --help             Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --config)
      if [ $# -lt 2 ]; then
        echo "tuneup.sh: --config requires a file path" >&2
        exit 2
      fi
      CONFIG_PATH="$2"
      shift 2
      ;;
    --profile)
      if [ $# -lt 2 ]; then
        echo "tuneup.sh: --profile requires a level (high-precision|precision|balanced|high-speed|speed)" >&2
        exit 2
      fi
      PROFILE="$2"
      shift 2
      ;;
    --engine-only) ENGINE_ONLY=1; shift ;;
    --os-only) OS_ONLY=1; shift ;;
    --os-tuneup)
      if [ $# -lt 2 ]; then
        echo "tuneup.sh: --os-tuneup requires a mode (auto|print|skip)" >&2
        exit 2
      fi
      OS_TUNEUP="$2"
      shift 2
      ;;
    --print-os-commands)
      PRINT_OS_COMMANDS=1
      OS_ONLY=1
      OS_TUNEUP="print"
      shift
      ;;
    --dry-run) DRY_RUN=1; shift ;;
    --yes|-y) ASSUME_YES=1; shift ;;
    --check) CHECK_ONLY=1; shift ;;
    --no-service-restart) NO_SERVICE_RESTART=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "tuneup.sh: unknown argument: $1 (try --help)" >&2; exit 2 ;;
  esac
done

if [ -n "$PROFILE" ]; then
  case "$PROFILE" in
    high-precision|precision|balanced|high-speed|speed) ;;
    *)
      echo "tuneup.sh: invalid --profile '$PROFILE' (expected: high-precision|precision|balanced|high-speed|speed)" >&2
      exit 2
      ;;
  esac
fi

if [ -n "$OS_TUNEUP" ]; then
  case "$OS_TUNEUP" in
    auto|print|skip) ;;
    *)
      echo "tuneup.sh: invalid --os-tuneup '$OS_TUNEUP' (expected: auto|print|skip)" >&2
      exit 2
      ;;
  esac
fi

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

is_interactive_tty() {
  ([ -t 0 ] && [ -t 1 ]) || [ "${HYDRAGEN_ASSUME_TTY:-0}" = "1" ]
}

read_engine_config_info() {
  HAS_ENGINE_CFG=0
  EXISTING_PROFILE=""
  if [ ! -f "$CONFIG_PATH" ]; then
    return 0
  fi
  local info
  info="$("$PYBIN" - "$CFG_ARG" <<'PYEOF' 2>/dev/null || true
import json, sys
try:
    with open(sys.argv[1], "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        has_eng = 1 if ("args" in data or "model_name" in data) else 0
        tp = data.get("tuning_profile")
        tp_s = tp.strip() if isinstance(tp, str) else ""
        print(f"HAS_ENGINE_CFG={has_eng}")
        print(f"EXISTING_PROFILE={tp_s}")
except Exception:
    pass
PYEOF
)"
  local line
  while IFS= read -r line; do
    case "$line" in
      HAS_ENGINE_CFG=*) HAS_ENGINE_CFG="${line#HAS_ENGINE_CFG=}" ;;
      EXISTING_PROFILE=*) EXISTING_PROFILE="${line#EXISTING_PROFILE=}" ;;
    esac
  done <<< "$info"
}

apply_engine_profile() {
  local target_profile="$1"
  local is_dry="${2:-0}"
  local cmd=("$PYBIN" "$REPO_DIR/engine/tools/configure.py" --config "$CFG_ARG" --profile "$target_profile")
  if [ "$is_dry" -eq 1 ]; then
    cmd+=(--dry-run)
  fi
  local out_file err_file rc=0
  out_file="$(mktemp)"
  err_file="$(mktemp)"
  if "${cmd[@]}" >"$out_file" 2>"$err_file"; then
    rc=0
  else
    rc=$?
  fi
  if [ -s "$out_file" ]; then
    cat "$out_file"
  fi
  if [ "$rc" -ne 0 ]; then
    if grep -q "unrecognized arguments:.*--profile" "$err_file" 2>/dev/null; then
      echo "tuneup.sh: note: configure.py does not yet support --profile (planned command: configure.py --config \"$CFG_ARG\" --profile \"$target_profile\"$( [ "$is_dry" -eq 1 ] && printf ' --dry-run' ))."
      rm -f "$out_file" "$err_file"
      return 0
    fi
    if [ -s "$err_file" ]; then
      cat "$err_file" >&2
    fi
    rm -f "$out_file" "$err_file"
    return "$rc"
  fi
  if [ -s "$err_file" ]; then
    cat "$err_file" >&2
  fi
  rm -f "$out_file" "$err_file"
  return 0
}

restart_user_service_if_active() {
  if [ "$NO_SERVICE_RESTART" -eq 0 ] && command -v systemctl >/dev/null 2>&1; then
    if systemctl --user is-active --quiet hydragen.service 2>/dev/null; then
      echo "tuneup.sh: restarting active hydragen.service ..."
      systemctl --user restart hydragen.service
    fi
  fi
}

print_manual_commands_block() {
  echo ""
  echo "# Run with sudo:"
  for cmd in "${MANUAL_CMDS[@]}"; do
    echo "$cmd"
  done
}

# =====================================================================
# Track 1: Engine Structural Profile (unprivileged user-space ONLY)
# =====================================================================
ACTIVE_PROFILE=""
ENGINE_CHANGED=0
read_engine_config_info

if [ "$OS_ONLY" -eq 0 ] && [ "$CHECK_ONLY" -eq 0 ] && [ "$PRINT_OS_COMMANDS" -eq 0 ]; then
  if [ "$DRY_RUN" -eq 1 ]; then
    if [ -n "$PROFILE" ] && [ -f "$CONFIG_PATH" ]; then
      echo "tuneup.sh: [Track 1 --dry-run] previewing engine structural profile '$PROFILE'..."
      apply_engine_profile "$PROFILE" 1
    fi
  else
    if [ -n "$PROFILE" ] && [ -f "$CONFIG_PATH" ]; then
      echo "tuneup.sh: [Track 1] applying engine structural profile '$PROFILE' (unprivileged)..."
      apply_engine_profile "$PROFILE" 0
      ACTIVE_PROFILE="$PROFILE"
      ENGINE_CHANGED=1
    elif is_interactive_tty && [ "$ASSUME_YES" -eq 0 ] && [ -f "$CONFIG_PATH" ]; then
      echo "Engine Structural Profile (unprivileged, edits hydragen.json only):"
      echo "  [1] High precision  (int8 KV, bf16 GDN, conservative VRAM reserve, manual runtime knobs)"
      echo "  [2] Balanced        (default: k8v4 <20GB / int8 >=20GB, runtime auto-tuners ON)"
      echo "  [3] High speed      (q4 KV, --spec 6, direct DMA when unlocked, runtime auto-tuners ON)"
      echo "  [S] Skip engine profile changes"
      printf "Choose engine profile [1/2/3/S] (default: 2): "
      ENG_REPLY=""
      read -r ENG_REPLY || true
      CHOSEN_PROFILE=""
      case "$ENG_REPLY" in
        1) CHOSEN_PROFILE="high-precision" ;;
        ""|2) CHOSEN_PROFILE="balanced" ;;
        3) CHOSEN_PROFILE="high-speed" ;;
        *) CHOSEN_PROFILE="" ;;
      esac
      if [ -n "$CHOSEN_PROFILE" ]; then
        echo "tuneup.sh: [Track 1] applying engine structural profile '$CHOSEN_PROFILE' (unprivileged)..."
        apply_engine_profile "$CHOSEN_PROFILE" 0
        ACTIVE_PROFILE="$CHOSEN_PROFILE"
        ENGINE_CHANGED=1
      else
        echo "tuneup.sh: [Track 1] skipped engine profile changes."
      fi
    elif [ "$ASSUME_YES" -eq 1 ] && [ -f "$CONFIG_PATH" ] && [ "$HAS_ENGINE_CFG" -eq 1 ]; then
      TARGET_PROFILE="${EXISTING_PROFILE:-balanced}"
      echo "tuneup.sh: [Track 1] applying engine structural profile '$TARGET_PROFILE' (unprivileged)..."
      apply_engine_profile "$TARGET_PROFILE" 0
      ACTIVE_PROFILE="$TARGET_PROFILE"
      ENGINE_CHANGED=1
    fi
  fi

  if [ "$ENGINE_ONLY" -eq 1 ]; then
    if [ "$ENGINE_CHANGED" -eq 1 ] && [ "$DRY_RUN" -eq 0 ]; then
      restart_user_service_if_active
    fi
    exit 0
  fi
fi

# =====================================================================
# Track 2: Privileged OS Kernel & Privilege Tuning (strictly separated)
# =====================================================================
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
  if [ "$ENGINE_CHANGED" -eq 1 ] && [ "$DRY_RUN" -eq 0 ]; then
    restart_user_service_if_active
  fi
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
MANUAL_CMDS=()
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
  MANUAL_CMDS+=("printf 'vm.swappiness=10\n' | sudo tee /etc/sysctl.d/99-hydragen.conf >/dev/null")
  MANUAL_CMDS+=("sudo sysctl -w vm.swappiness=10")
  append_priv 'printf "vm.swappiness=10\n" > /etc/sysctl.d/99-hydragen.conf'
  append_priv 'sysctl -w vm.swappiness=10'
fi

if has_warn "linux_memlock_low" || has_warn "linux_systemd_user_memlock"; then
  if [ "$MEMLOCK_ADDED" -eq 0 ]; then
    MEMLOCK_ADDED=1
    PLAN_CMDS+=("write /etc/security/limits.d/99-hydragen-memlock.conf (* soft/hard memlock unlimited)")
    PLAN_CMDS+=("write /etc/systemd/user.conf.d/99-hydragen-memlock.conf (DefaultLimitMEMLOCK=infinity)")
    PLAN_CMDS+=("prlimit --pid <systemd --user PID> --memlock=unlimited:unlimited (when running)")
    MANUAL_CMDS+=("sudo mkdir -p /etc/security/limits.d /etc/systemd/user.conf.d")
    MANUAL_CMDS+=("printf '* soft memlock unlimited\n* hard memlock unlimited\n' | sudo tee /etc/security/limits.d/99-hydragen-memlock.conf >/dev/null")
    MANUAL_CMDS+=("printf '[Manager]\nDefaultLimitMEMLOCK=infinity\n' | sudo tee /etc/systemd/user.conf.d/99-hydragen-memlock.conf >/dev/null")
    MANUAL_CMDS+=('USER_SYSTEMD_PID="$(pgrep -u "$(id -u)" -f "systemd --user" 2>/dev/null | head -n 1 || true)"; if [ -n "$USER_SYSTEMD_PID" ]; then sudo prlimit --pid "$USER_SYSTEMD_PID" --memlock=unlimited:unlimited; fi')
    append_priv 'mkdir -p /etc/security/limits.d /etc/systemd/user.conf.d'
    append_priv 'printf "* soft memlock unlimited\n* hard memlock unlimited\n" > /etc/security/limits.d/99-hydragen-memlock.conf'
    append_priv 'printf "[Manager]\nDefaultLimitMEMLOCK=infinity\n" > /etc/systemd/user.conf.d/99-hydragen-memlock.conf'
    append_priv 'USER_SYSTEMD_PID="$(pgrep -u "${SUDO_UID:-$(id -u)}" -f "systemd --user" 2>/dev/null | head -n 1 || true)"; if [ -n "$USER_SYSTEMD_PID" ] && command -v prlimit >/dev/null 2>&1; then prlimit --pid "$USER_SYSTEMD_PID" --memlock=unlimited:unlimited || true; fi'
  fi
fi

if has_warn "linux_cpu_power_governor"; then
  PLAN_CMDS+=("set cpufreq energy_performance_preference=balance_performance where writable (never changing scaling_max_freq), else scaling_governor=performance when listed in scaling_available_governors")
  MANUAL_CMDS+=('sudo bash -c '\''for d in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do [ -d "$d" ] || continue; if [ -w "$d/energy_performance_preference" ]; then printf "balance_performance" > "$d/energy_performance_preference" 2>/dev/null || true; elif [ -f "$d/scaling_available_governors" ] && [ -w "$d/scaling_governor" ] && grep -qw "performance" "$d/scaling_available_governors"; then printf "performance" > "$d/scaling_governor" 2>/dev/null || true; fi; done'\''')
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
  MANUAL_CMDS+=("sudo nvidia-smi -pm 1")
  MANUAL_CMDS+=("sudo systemctl enable --now nvidia-persistenced")
  append_priv 'if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi -pm 1 || true; fi'
  append_priv 'if command -v systemctl >/dev/null 2>&1 && systemctl list-unit-files nvidia-persistenced.service >/dev/null 2>&1; then systemctl enable --now nvidia-persistenced || true; fi'
fi

if has_warn "btrfs_park_cow"; then
  if [ -n "$PARK_DIR" ]; then
    QUOTED_PARK_DIR="$(printf '%q' "$PARK_DIR")"
    PLAN_CMDS+=("chattr +C $QUOTED_PARK_DIR")
    PLAN_NOTES+=("note: chattr +C applies NoCOW to new park files; existing files keep their old extents.")
    MANUAL_CMDS+=("sudo chattr +C $QUOTED_PARK_DIR")
    append_priv "if [ -d $QUOTED_PARK_DIR ]; then chattr +C $QUOTED_PARK_DIR || true; fi"
  else
    PLAN_NOTES+=("note: btrfs_park_cow warning reported, but no park_dir was configured.")
  fi
fi

if has_warn "linux_nvme_apst_latency"; then
  PLAN_CMDS+=("write 0 to /sys/class/nvme/nvme*/power/pm_qos_latency_tolerance_us and /sys/module/nvme_core/parameters/default_ps_max_latency_us when present")
  if [ -e /run/ostree-booted ]; then
    PLAN_CMDS+=("rpm-ostree kargs --append-if-missing=nvme_core.default_ps_max_latency_us=0")
    MANUAL_CMDS+=("sudo rpm-ostree kargs --append-if-missing=nvme_core.default_ps_max_latency_us=0")
    append_priv 'if command -v rpm-ostree >/dev/null 2>&1; then rpm-ostree kargs --append-if-missing=nvme_core.default_ps_max_latency_us=0 || true; fi'
  else
    PLAN_CMDS+=("write /etc/modprobe.d/99-hydragen-nvme.conf (options nvme_core default_ps_max_latency_us=0)")
    MANUAL_CMDS+=("sudo mkdir -p /etc/modprobe.d && printf 'options nvme_core default_ps_max_latency_us=0\n' | sudo tee /etc/modprobe.d/99-hydragen-nvme.conf >/dev/null")
    append_priv 'mkdir -p /etc/modprobe.d; printf "options nvme_core default_ps_max_latency_us=0\n" > /etc/modprobe.d/99-hydragen-nvme.conf'
  fi
  MANUAL_CMDS+=('sudo bash -c '\''for f in /sys/class/nvme/nvme*/power/pm_qos_latency_tolerance_us; do [ -w "$f" ] && printf "0" > "$f" 2>/dev/null || true; done'\''')
  MANUAL_CMDS+=('sudo bash -c '\''[ -w /sys/module/nvme_core/parameters/default_ps_max_latency_us ] && printf "0" > /sys/module/nvme_core/parameters/default_ps_max_latency_us 2>/dev/null || true'\''')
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
  if [ "$ENGINE_CHANGED" -eq 1 ] && [ "$DRY_RUN" -eq 0 ]; then
    restart_user_service_if_active
  fi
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
  print_manual_commands_block
  echo ""
  echo "tuneup.sh: --dry-run set; no commands executed and no files modified."
  exit 0
fi

if [ "$PRINT_OS_COMMANDS" -eq 1 ] || [ "$OS_TUNEUP" = "print" ]; then
  print_manual_commands_block
  exit 0
fi

if [ "$OS_TUNEUP" = "skip" ]; then
  echo "tuneup.sh: skipped OS tuning (hydragen.json remains safely capability-gated)."
  if [ "$ENGINE_CHANGED" -eq 1 ]; then
    restart_user_service_if_active
  fi
  exit 0
fi

if [ "$OS_TUNEUP" != "auto" ] && [ "$ASSUME_YES" -eq 0 ]; then
  if ! is_interactive_tty; then
    echo "tuneup.sh: non-interactive session without --yes or --os-tuneup; exiting without changes."
    echo "tuneup.sh: tip: run ./tuneup.sh --os-tuneup auto to apply or ./tuneup.sh --print-os-commands to preview manual sudo commands."
    exit 0
  fi
  echo ""
  echo "OS Kernel & Privilege Tuning (requires root/Administrator):"
  echo "  [A] Apply automatically now (prompts for sudo / Administrator UAC)"
  echo "  [M] Show manual commands to run yourself (no elevation)"
  echo "  [S] Skip OS tuning for now"
  printf "Choose OS tuning action [A/M/S] (default: A): "
  REPLY=""
  read -r REPLY || true
  case "$REPLY" in
    ""|[Aa]) ;;
    [Mm])
      print_manual_commands_block
      exit 0
      ;;
    *)
      echo "tuneup.sh: skipped OS tuning (hydragen.json remains safely capability-gated)."
      if [ "$ENGINE_CHANGED" -eq 1 ]; then
        restart_user_service_if_active
      fi
      exit 0
      ;;
  esac
fi

if [ "$(id -u)" -eq 0 ]; then
  bash -c "$PRIV_SCRIPT"
else
  sudo bash -c "$PRIV_SCRIPT"
fi

# Post-OS-apply capability refresh (user-space only; never inside sudo).
REFRESH_PROFILE="$ACTIVE_PROFILE"
if [ -z "$REFRESH_PROFILE" ]; then
  read_engine_config_info
  REFRESH_PROFILE="$EXISTING_PROFILE"
fi
if [ -n "$REFRESH_PROFILE" ] && [ -f "$CONFIG_PATH" ]; then
  if [ "$(id -u)" -eq 0 ]; then
    echo "tuneup.sh: skipping hydragen.json capability refresh while running as root."
  else
    echo "tuneup.sh: refreshing engine profile '$REFRESH_PROFILE' in user-space..."
    apply_engine_profile "$REFRESH_PROFILE" 0
  fi
fi

restart_user_service_if_active

echo ""
echo "tuneup.sh: post-tuneup check:"
"$PYBIN" "$REPO_DIR/engine/tools/configure.py" --check-env --config "$CFG_ARG" >/dev/null || true
