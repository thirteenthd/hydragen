#!/usr/bin/env bash
# HydraGen v0.2.2 first-time installer (Linux, NVIDIA CUDA).
#
# Builds the canonical T=16 Release binary (build-release/hydragen_serve) using a
# self-contained Python .venv (pip-installed cmake + ninja), auto-detects GPU VRAM,
# CUDA compute capability, and host RAM (docs/TUNING.md Profiles A / B / C), creates
# logs/ + park-disk/, generates hydragen.json, and optionally installs and enables
# ~/.config/systemd/user/hydragen.service.
#
# Usage:
#   ./install.sh
#   ./install.sh --model IQ3_S --model-dir /data/models --lan --install-service
#   ./install.sh --download-models --model-dir /data/models
#   ./install.sh --dry-run
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

MODEL="IQ3_XXS"
MODEL_DIR=""
DOWNLOAD_MODELS=0
CUDA_ARCH_ARG=""
HOST="127.0.0.1"
PORT="8080"
LAN=0
CONFIG_PATH=""
OVERWRITE_CONFIG=0
INSTALL_SERVICE=0
DRY_RUN=0

usage() {
  cat <<'EOF'
HydraGen installer (Linux, NVIDIA CUDA)

Options:
  --model IQ3_XXS|IQ3_S     Model quantization tier (default: IQ3_XXS)
  --model-dir DIR           Directory for model weights & packs (default: <repo>/models)
  --download-models         Run engine/setup.sh to download weights & build pack
  --cuda-arch ARCH          Override CUDA architecture (e.g. 86-real, 89-real, 120-real)
  --host ADDR               Bind host address (default: 127.0.0.1)
  --port PORT               Bind HTTP port (default: 8080)
  --lan                     Bind 0.0.0.0 and set allowed_hosts=["*"]
  --config PATH             Config JSON output path (default: <repo>/hydragen.json)
  --overwrite-config        Overwrite existing config instead of preserving user settings
  --install-service         Write & enable ~/.config/systemd/user/hydragen.service
  --dry-run                 Print planned CMake commands and config JSON without mutating disk
  -h, --help                Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="${2:?--model requires IQ3_XXS or IQ3_S}"; shift 2 ;;
    --model-dir) MODEL_DIR="${2:?--model-dir requires a directory}"; shift 2 ;;
    --download-models) DOWNLOAD_MODELS=1; shift ;;
    --cuda-arch) CUDA_ARCH_ARG="${2:?--cuda-arch requires an arch}"; shift 2 ;;
    --host) HOST="${2:?--host requires an address}"; shift 2 ;;
    --port) PORT="${2:?--port requires a port number}"; shift 2 ;;
    --lan) LAN=1; HOST="0.0.0.0"; shift ;;
    --config) CONFIG_PATH="${2:?--config requires a file path}"; shift 2 ;;
    --overwrite-config) OVERWRITE_CONFIG=1; shift ;;
    --install-service) INSTALL_SERVICE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "install.sh: unknown argument: $1 (try --help)" >&2; exit 2 ;;
  esac
done

case "$MODEL" in
  IQ3_XXS|IQ3_S) ;;
  *) echo "install.sh: --model must be IQ3_XXS or IQ3_S (got '$MODEL')" >&2; exit 2 ;;
esac
case "$PORT" in
  ''|*[!0-9]*) echo "install.sh: --port must be a positive integer (got '$PORT')" >&2; exit 2 ;;
esac

[ -n "$MODEL_DIR" ] || MODEL_DIR="$REPO_DIR/models"
case "$MODEL_DIR" in /*) ;; *) MODEL_DIR="$REPO_DIR/$MODEL_DIR" ;; esac

[ -n "$CONFIG_PATH" ] || CONFIG_PATH="$REPO_DIR/hydragen.json"
case "$CONFIG_PATH" in /*) ;; *) CONFIG_PATH="$REPO_DIR/$CONFIG_PATH" ;; esac

MODEL_LOWER="$(printf '%s' "$MODEL" | tr '[:upper:]' '[:lower:]')"
BUILD_DIR="$REPO_DIR/build-release"
BIN="$BUILD_DIR/hydragen_serve"
PARK_DIR="$REPO_DIR/park-disk"
LOG_DIR="$REPO_DIR/logs"
LOG_FILE="$LOG_DIR/hydragen-serve.log"

# ------------------------------------------------------------------ hardware auto-detection
GPU_NAME=""
VRAM_MIB="${HYDRAGEN_DETECT_VRAM_MIB:-0}"
CC="${HYDRAGEN_DETECT_CC:-}"
if [ -z "${HYDRAGEN_DETECT_VRAM_MIB:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LINE="$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits 2>/dev/null | sort -t, -k2 -rn | head -n 1 || true)"
  if [ -n "$GPU_LINE" ]; then
    GPU_NAME="$(printf '%s' "$GPU_LINE" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/,"",$1); print $1}')"
    VRAM_MIB="$(printf '%s' "$GPU_LINE" | awk -F',' '{gsub(/[^0-9]/,"",$2); print $2}')"
    CC="$(printf '%s' "$GPU_LINE" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/,"",$3); print $3}')"
  fi
fi
VRAM_MIB="${VRAM_MIB:-0}"

derive_arch() {
  case "$1" in
    8.0) echo "80-real" ;;
    8.6) echo "86-real" ;;
    8.9) echo "89-real" ;;
    9.0) echo "90-real" ;;
    12.0) echo "120-real" ;;
    *)
      if printf '%s' "$1" | grep -Eq '^(8|9|1[0-9])\.[0-9]+$'; then
        printf '%s-real\n' "$(printf '%s' "$1" | tr -d '.')"
      else
        echo "86-real"
      fi
      ;;
  esac
}

if [ -n "$CUDA_ARCH_ARG" ]; then
  ARCH="$CUDA_ARCH_ARG"
elif [ -n "${HYDRAGEN_CUDA_ARCH:-}" ]; then
  ARCH="$HYDRAGEN_CUDA_ARCH"
elif [ -n "$CC" ]; then
  ARCH="$(derive_arch "$CC")"
else
  ARCH="86-real"
fi

if [ "$VRAM_MIB" -ge 20000 ] 2>/dev/null; then
  VRAM_RESERVE_MIB=512
  PROFILE_TAG="Profile B (24 GB+ VRAM)"
else
  VRAM_RESERVE_MIB=1536
  PROFILE_TAG="Profile A (12-16 GB VRAM)"
fi

if [ -n "${HYDRAGEN_DETECT_RAM_MIB:-}" ]; then
  RAM_MIB="$HYDRAGEN_DETECT_RAM_MIB"
else
  RAM_MIB="$(awk '/MemTotal/{print int($2/1024)}' /proc/meminfo 2>/dev/null || echo 0)"
fi
RAM_MIB="${RAM_MIB:-0}"

HYBRID_HOST=0
HYBRID_PIN_MIB=0
if [ "$RAM_MIB" -gt 0 ] 2>/dev/null && [ "$RAM_MIB" -lt 56000 ] 2>/dev/null; then
  HYBRID_HOST=1
  HYBRID_PIN_MIB=$(( RAM_MIB - 16384 ))
  [ "$HYBRID_PIN_MIB" -lt 8192 ] && HYBRID_PIN_MIB=8192
  [ "$HYBRID_PIN_MIB" -gt 24576 ] && HYBRID_PIN_MIB=24576
  PROFILE_TAG="$PROFILE_TAG + Profile C (hybrid host experts, pin=${HYBRID_PIN_MIB} MiB)"
fi

echo "install.sh: Hardware sizing -> $PROFILE_TAG"
if [ -n "$GPU_NAME" ]; then
  echo "install.sh: GPU: $GPU_NAME (${VRAM_MIB} MiB VRAM, compute_cap=${CC:-unknown}) -> CUDA arch=$ARCH, --vram-reserve-mib=$VRAM_RESERVE_MIB"
else
  echo "install.sh: GPU VRAM=${VRAM_MIB} MiB, compute_cap=${CC:-default} -> CUDA arch=$ARCH, --vram-reserve-mib=$VRAM_RESERVE_MIB"
fi
echo "install.sh: Host RAM: ${RAM_MIB} MiB (hybrid_host_experts=$HYBRID_HOST)"

# ------------------------------------------------------------------ CUDA detection
find_cuda() {
  local c=""
  for cand in $(ls -d /usr/local/cuda /usr/local/cuda-* /opt/cuda 2>/dev/null | sort -V) "${CUDA_HOME:-}"; do
    if [ -n "$cand" ] && [ -x "$cand/bin/nvcc" ]; then
      c="$cand"
    fi
  done
  if [ -z "$c" ] && command -v nvcc >/dev/null 2>&1; then
    c="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)"
  fi
  printf '%s' "$c"
}

CUDA="$(find_cuda)"
NVCC_PATH="${CUDA:+$CUDA/bin/nvcc}"
[ -n "$NVCC_PATH" ] || NVCC_PATH="nvcc"

# ------------------------------------------------------------------ config JSON builder
render_config_json() {
  local pybin="$1"
  HYDRAGEN_CFG_BIN="$BIN" \
  HYDRAGEN_CFG_MODEL="$MODEL" \
  HYDRAGEN_CFG_MODEL_LOWER="$MODEL_LOWER" \
  HYDRAGEN_CFG_MODEL_DIR="$MODEL_DIR" \
  HYDRAGEN_CFG_REPO="$REPO_DIR" \
  HYDRAGEN_CFG_PARK="$PARK_DIR" \
  HYDRAGEN_CFG_LOG="$LOG_FILE" \
  HYDRAGEN_CFG_HOST="$HOST" \
  HYDRAGEN_CFG_PORT="$PORT" \
  HYDRAGEN_CFG_LAN="$LAN" \
  HYDRAGEN_CFG_RESERVE="$VRAM_RESERVE_MIB" \
  HYDRAGEN_CFG_HYBRID="$HYBRID_HOST" \
  HYDRAGEN_CFG_PIN="$HYBRID_PIN_MIB" \
  "$pybin" - <<'PYEOF'
import json, os

repo = os.environ["HYDRAGEN_CFG_REPO"]
md = os.environ["HYDRAGEN_CFG_MODEL_DIR"]
mdl = os.environ["HYDRAGEN_CFG_MODEL"]
ml = os.environ["HYDRAGEN_CFG_MODEL_LOWER"]
gguf = os.path.join(md, "models", mdl, mdl)
env_map = {"CUDA_MODULE_LOADING": "LAZY"}
if os.environ["HYDRAGEN_CFG_HYBRID"] == "1":
    env_map["HG_HOST_EXPERT_MODE"] = "hybrid"
    env_map["HG_HOST_EXPERT_PIN_MIB"] = os.environ["HYDRAGEN_CFG_PIN"]

cfg = {
    "exe": os.environ["HYDRAGEN_CFG_BIN"],
    "args": [
        "--pack", os.path.join(md, "packs", ml),
        "--native", os.path.join(gguf, f"Qwen3.8-Flash-Next-GSQ-RCO-{mdl}-00001-of-00002.gguf"),
        "--ple-gguf", os.path.join(gguf, f"Qwen3.8-Flash-Next-GSQ-RCO-{mdl}-00002-of-00002.gguf"),
        "--expert-profile", os.path.join(repo, "engine", "data", "expert-profile.bin"),
        "--max-context", "131072",
        "--batch", "auto",
        "--vram-reserve-mib", os.environ["HYDRAGEN_CFG_RESERVE"],
        "--prefill-chunk", "7168",
        "--park", os.environ["HYDRAGEN_CFG_PARK"],
        "--park-budget", "17179869184",
    ],
    "cwd": repo,
    "tokenizer": os.path.join(md, "packs", ml, "tokenizer"),
    "model_name": f"qwen3.8-flash-next-{ml}",
    "aliases": ["qwen3.8-flash-next", "hydragen", "default"],
    "log": os.environ["HYDRAGEN_CFG_LOG"],
    "host": os.environ["HYDRAGEN_CFG_HOST"],
    "port": int(os.environ["HYDRAGEN_CFG_PORT"]),
    "gpu": 0,
    "open_browser": False,
    "env": env_map,
}
if os.environ["HYDRAGEN_CFG_LAN"] == "1":
    cfg["allowed_hosts"] = ["*"]

print(json.dumps(cfg, indent=2))
PYEOF
}

render_service_unit() {
  cat <<EOF
[Unit]
Description=HydraGen Inference Server (Qwen3.8-Flash-Next $MODEL)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=$REPO_DIR
UnsetEnvironment=HYDRAGEN_V2_RES_VERIFY HG_RES_VERIFY STRATA_URL
ExecStart=$REPO_DIR/.venv/bin/python $REPO_DIR/engine/serve/server.py --engine hydragen --config $CONFIG_PATH --port $PORT --api-monitor
Restart=on-failure
RestartSec=5
TimeoutStopSec=30
LimitNOFILE=65535
LimitMEMLOCK=infinity

[Install]
WantedBy=default.target
Alias=strata.service
EOF
}

CMAKE_CONFIGURE_CMD=(
  "$REPO_DIR/.venv/bin/cmake" -S "$REPO_DIR/engine" -B "$BUILD_DIR" -G Ninja
  -DCMAKE_BUILD_TYPE=Release
  -DSTRATA_ENABLE_CUDA=ON
  -DHYDRAGEN_V2_KERNELS=ON
  -DSTRATA_WINDOW_MAX_T=16
  -DGGML_AVX=ON
  -DGGML_AVX2=ON
  -DSTRATA_BUILD_TESTS=OFF
  -DSTRATA_WERROR=OFF
  "-DCMAKE_CUDA_ARCHITECTURES=$ARCH"
  "-DCMAKE_CUDA_COMPILER=$NVCC_PATH"
  "-DCMAKE_MAKE_PROGRAM=$REPO_DIR/.venv/bin/ninja"
)
CMAKE_BUILD_CMD=(
  "$REPO_DIR/.venv/bin/cmake" --build "$BUILD_DIR" --target hydragen_serve -j "$(nproc 2>/dev/null || echo 4)"
)

# ------------------------------------------------------------------ dry-run exit
if [ "$DRY_RUN" -eq 1 ]; then
  DRY_PY=""
  for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys' >/dev/null 2>&1; then DRY_PY="$c"; break; fi
  done
  echo "=== DRY RUN (no files written, no build executed) ==="
  echo "CMake configure:"
  printf '  %q' "${CMAKE_CONFIGURE_CMD[@]}"; echo
  echo "CMake build:"
  printf '  %q' "${CMAKE_BUILD_CMD[@]}"; echo
  echo "Generated config ($CONFIG_PATH):"
  if [ -n "$DRY_PY" ]; then
    render_config_json "$DRY_PY"
  else
    echo "  (python3 not found on PATH to render preview JSON)"
  fi
  if [ "$INSTALL_SERVICE" -eq 1 ]; then
    echo "Systemd user unit (~/.config/systemd/user/hydragen.service):"
    render_service_unit
  fi
  exit 0
fi

# ------------------------------------------------------------------ toolchain checks
if [ -z "$CUDA" ]; then
  echo "install.sh: no nvcc found. Install a CUDA toolkit (https://developer.nvidia.com/cuda-downloads) or set CUDA_HOME." >&2
  exit 1
fi
echo "install.sh: CUDA toolkit: $CUDA ($("$CUDA/bin/nvcc" --version | grep -o 'release [0-9.]*' || true))"

PY=""
for c in python3 python; do
  if command -v "$c" >/dev/null 2>&1 && \
     "$c" -c 'import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "install.sh: Python 3.10+ with venv and pip is required (e.g. sudo apt install python3 python3-venv python3-pip)." >&2
  exit 1
fi

# ------------------------------------------------------------------ self-contained .venv
[ -x "$REPO_DIR/.venv/bin/python" ] || "$PY" -m venv "$REPO_DIR/.venv"
"$REPO_DIR/.venv/bin/python" -m pip -q install -U pip
echo "install.sh: Installing Python runtime, monitor, and build tools into .venv ..."
"$REPO_DIR/.venv/bin/python" -m pip -q install \
  -r "$REPO_DIR/engine/requirements.txt" \
  -r "$REPO_DIR/engine/requirements-monitor.txt" \
  -r "$REPO_DIR/engine/requirements-build.txt"

# ------------------------------------------------------------------ canonical T=16 build
echo "install.sh: Configuring and building hydragen_serve (T=16, CUDA arch=$ARCH) ..."
"${CMAKE_CONFIGURE_CMD[@]}"
"${CMAKE_BUILD_CMD[@]}"
[ -x "$BIN" ] || { echo "install.sh: build finished but $BIN is missing" >&2; exit 1; }
echo "install.sh: Engine built OK -> $BIN"

# ------------------------------------------------------------------ runtime dirs & config
mkdir -p "$LOG_DIR" "$PARK_DIR" "$MODEL_DIR"

if [ -f "$CONFIG_PATH" ] && [ "$OVERWRITE_CONFIG" -eq 0 ]; then
  echo "install.sh: Preserving existing config $CONFIG_PATH (updating exe -> $BIN; pass --overwrite-config to regenerate)"
  HYDRAGEN_CFG_PATH="$CONFIG_PATH" HYDRAGEN_CFG_BIN="$BIN" "$REPO_DIR/.venv/bin/python" - <<'PYEOF'
import json, os
p = os.environ["HYDRAGEN_CFG_PATH"]
with open(p, "r", encoding="utf-8") as f:
    cfg = json.load(f)
cfg["exe"] = os.environ["HYDRAGEN_CFG_BIN"]
with open(p, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
PYEOF
else
  render_config_json "$REPO_DIR/.venv/bin/python" > "$CONFIG_PATH"
  echo "install.sh: Wrote config -> $CONFIG_PATH"
fi

# ------------------------------------------------------------------ optional model download
if [ "$DOWNLOAD_MODELS" -eq 1 ]; then
  echo "install.sh: Downloading models ($MODEL) into $MODEL_DIR ..."
  bash "$REPO_DIR/engine/setup.sh" --model "$MODEL" --data-dir "$MODEL_DIR"
else
  PACK_PATH="$MODEL_DIR/packs/$MODEL_LOWER"
  GGUF1="$MODEL_DIR/models/$MODEL/$MODEL/Qwen3.8-Flash-Next-GSQ-RCO-$MODEL-00001-of-00002.gguf"
  if [ ! -d "$PACK_PATH" ] || [ ! -f "$GGUF1" ]; then
    echo ""
    echo "install.sh: Model weights were not found under $MODEL_DIR."
    echo "  Fetch weights & build the pack with:"
    echo "    bash engine/setup.sh --model $MODEL --data-dir \"$MODEL_DIR\""
    echo "  (Or point --pack / --native / --ple-gguf in $CONFIG_PATH at existing files.)"
  fi
fi

# ------------------------------------------------------------------ optional systemd user unit
if [ "$INSTALL_SERVICE" -eq 1 ]; then
  UNIT_DIR="$HOME/.config/systemd/user"
  UNIT_FILE="$UNIT_DIR/hydragen.service"
  mkdir -p "$UNIT_DIR"
  render_service_unit > "$UNIT_FILE"
  echo "install.sh: Wrote systemd user unit -> $UNIT_FILE"
  if command -v systemctl >/dev/null 2>&1; then
    systemctl --user daemon-reload
    systemctl --user enable --now hydragen.service
    echo "install.sh: Enabled and started hydragen.service"
  else
    echo "install.sh: systemctl not found; unit file written at $UNIT_FILE" >&2
  fi
fi

echo ""
echo "HydraGen install complete."
echo "  Binary: $BIN"
echo "  Config: $CONFIG_PATH"
echo "  Start:  .venv/bin/python engine/serve/server.py --engine hydragen --config \"$CONFIG_PATH\" --port $PORT --api-monitor"
