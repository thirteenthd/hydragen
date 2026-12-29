#!/usr/bin/env bash
# HydraGen first-time installer (Linux, NVIDIA CUDA).
#
# Builds the canonical T=16 Release binary (build-release/hydragen_serve) using a
# self-contained Python .venv (pip-installed cmake + ninja), auto-detects GPU VRAM,
# CUDA compute capability, and host RAM (docs/TUNING.md Profiles A / B / C), creates
# logs/ + park-disk/, generates hydragen.json, and optionally installs and enables
# ~/.config/systemd/user/hydragen.service.
#
# Model weights are addressed by preset slug (docs/MODELS.md).  The Qwen3.8-Flash-Next
# presets use the Strata pack layout (--pack / --native / --ple-gguf); the Qwen4-35B-A3B
# presets load the published 2-shard GGUFs directly (--gguf, v0.3.1, no pack, no
# external tokenizer).  --gguf PATH overrides a preset for any other model.
#
# Usage:
#   ./install.sh
#   ./install.sh --model qwen4-35b-a3b-ud-q4_k_xl --model-dir /data/models --lan --install-service
#   ./install.sh --model IQ3_S --download-models --model-dir /data/models     # legacy tier aliases work
#   ./install.sh --gguf /data/models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
#   ./install.sh --dry-run
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

MODEL=""
MODEL_DIR=""
DOWNLOAD_MODELS=0
GGUF_ARG=""
PACK_ARG=""
TOKENIZER_ARG=""
EXPERT_PROFILE_ARG=""
DRAFTER=""
SPEC=""
DRAFT_MODEL_ARG=""
CUDA_ARCH_ARG=""
GPU_ARG=""
RECONFIGURE=0
HOST="127.0.0.1"
PORT="8080"
LAN=0
CONFIG_PATH=""
OVERWRITE_CONFIG=0
INSTALL_SERVICE=0
BUILD_FROM_SOURCE=0
RELEASE_TAG="${HYDRAGEN_RELEASE_TAG:-}"
PREBUILT_URL="${HYDRAGEN_RELEASE_BASE_URL:-${HYDRAGEN_PREBUILT_URL:-}}"
DRY_RUN=0
TUNEUP_FLAG=""
PROFILE=""
OS_TUNEUP=""
MMPROJ_ARG=""
VISION_ARG=""

usage() {
  cat <<'EOF'
HydraGen installer (Linux, NVIDIA CUDA)

Options:
  --model SLUG                Model preset (default: auto by VRAM; <20000 MiB -> qwen4-35b-a3b-ud-iq3_xxs,
                              >=20000 MiB -> qwen4-35b-a3b-ud-q4_k_xl)
                                auto                          select preset from detected VRAM
                                qwen3.8-flash-next-iq3_xxs   pack layout, 12 GB tier
                                qwen3.8-flash-next-iq3_s     pack layout, 24 GB tier
                                qwen4-35b-a3b-ud-iq3_xxs     direct --gguf, 2 shards
                                qwen4-35b-a3b-ud-q4_k_xl     direct --gguf, 2 shards
                              Legacy tier aliases IQ3_XXS / IQ3_S map to the Qwen3.8-Flash-Next presets.
  --model-dir DIR             Directory for model weights & packs (default: <repo>/models)
  --gguf PATH                 Direct GGUF shard 1 of any model (v0.3.1): no pack, no --native
  --pack DIR                  Override the pack directory a pack-layout preset would use
  --tokenizer DIR             Override the tokenizer directory a pack-layout preset would use
  --expert-profile PATH       STRP routing-heat profile (per-artifact). Default: the preset's own
                              (engine/data/expert-profile.bin for Qwen3.8-Flash-Next, none for Qwen4)
  --download-models           Fetch the preset's weights with `hf download`, and for pack-layout
                              presets build the pack with engine/tools/iq_pack.py (no Strata setup)
  --drafter WORD              auto | hybrid | dflash2 | ngram | none   (default: auto)
  --spec N                    Speculative verify window, 1..8 (default: 6; --drafter none drops it)
  --draft-model PATH          DFlash2 .pack for the neural leg (default: auto-discovered under
                              <model-dir>/dflash2/, else the zero-VRAM n-gram leg)
  --cuda-arch ARCH            Override CUDA architecture (e.g. 86-real, 89-real, 120-real);
                              skips prebuilt download and compiles from source
  --gpu INDEX                 Select GPU index from nvidia-smi (default: highest-VRAM GPU)
  --mmproj PATH               Vision projector (mmproj) GGUF for the picture encoder.  Omit it and
                              configure.py searches the model GGUF directory (and a pack-layout
                              model's pack directory) for an unambiguous *mmproj*.gguf
  --vision MODE               auto | cpu | gpu | off   (default: auto)
                              auto/cpu run the encoder on the CPU on every VRAM tier - "gpu": false,
                              no --vram-reserve-mib bump, 0 MiB of GPU touched; only gpu asks the
                              encoder for VRAM; off removes the config's vision block
  --reconfigure               Re-run configure.py against existing config (no rebuild);
                              passing --model switches model and args
  --host ADDR                 Bind host address (default: 127.0.0.1)
  --port PORT                 Bind HTTP port (default: 8080)
  --lan                       Bind 0.0.0.0 and set allowed_hosts=["*"]
  --config PATH               Config JSON output path (default: <repo>/hydragen.json)
  --overwrite-config          Overwrite existing config instead of preserving user settings
  --install-service           Write & enable ~/.config/systemd/user/hydragen.service
  --build-from-source         Skip prebuilt release download and compile from source
  --release-tag TAG           Release tag for prebuilt asset lookup (default: v<HYDRAGEN_VERSION>)
  --prebuilt-url URL          Base URL containing prebuilt asset and SHA256SUMS.txt (supports file://;
                              also honors HYDRAGEN_RELEASE_BASE_URL / HYDRAGEN_PREBUILT_URL)
  --dry-run                   Print planned CMake commands and config JSON without mutating disk
  --tuneup                    Automatically run ./tuneup.sh --yes when host warnings are detected
  --no-tuneup                 Skip interactive ./tuneup.sh offer (print 1-line tip instead)
  --profile LEVEL             Structural profile: high-precision|precision|balanced|high-speed|speed
  --os-tuneup MODE            OS kernel tuning mode: auto|print|skip
  -h, --help                  Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="${2:?--model requires a preset slug (try --help)}"; shift 2 ;;
    --model-dir) MODEL_DIR="${2:?--model-dir requires a directory}"; shift 2 ;;
    --download-models) DOWNLOAD_MODELS=1; shift ;;
    --gguf) GGUF_ARG="${2:?--gguf requires a GGUF path}"; shift 2 ;;
    --pack) PACK_ARG="${2:?--pack requires a directory}"; shift 2 ;;
    --tokenizer) TOKENIZER_ARG="${2:?--tokenizer requires a directory}"; shift 2 ;;
    --expert-profile) EXPERT_PROFILE_ARG="${2:?--expert-profile requires a STRP profile path}"; shift 2 ;;
    --drafter) DRAFTER="${2:?--drafter requires auto|hybrid|dflash2|ngram|none}"; shift 2 ;;
    --spec) SPEC="${2:?--spec requires 1..8}"; shift 2 ;;
    --draft-model) DRAFT_MODEL_ARG="${2:?--draft-model requires a pack path}"; shift 2 ;;
    --cuda-arch) CUDA_ARCH_ARG="${2:?--cuda-arch requires an arch}"; shift 2 ;;
    --gpu) GPU_ARG="${2:?--gpu requires an integer index}"; shift 2 ;;
    --mmproj) MMPROJ_ARG="${2:?--mmproj requires a mmproj GGUF path}"; shift 2 ;;
    --vision) VISION_ARG="${2:?--vision requires auto|cpu|gpu|off}"; shift 2 ;;
    --reconfigure) RECONFIGURE=1; shift ;;
    --host) HOST="${2:?--host requires an address}"; shift 2 ;;
    --port) PORT="${2:?--port requires a port number}"; shift 2 ;;
    --lan) LAN=1; HOST="0.0.0.0"; shift ;;
    --config) CONFIG_PATH="${2:?--config requires a file path}"; shift 2 ;;
    --overwrite-config) OVERWRITE_CONFIG=1; shift ;;
    --install-service) INSTALL_SERVICE=1; shift ;;
    --build-from-source) BUILD_FROM_SOURCE=1; shift ;;
    --release-tag) RELEASE_TAG="${2:?--release-tag requires a tag}"; shift 2 ;;
    --prebuilt-url) PREBUILT_URL="${2:?--prebuilt-url requires a URL}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --tuneup) TUNEUP_FLAG="yes"; shift ;;
    --no-tuneup) TUNEUP_FLAG="no"; shift ;;
    --profile) PROFILE="${2:?--profile requires high-precision|precision|balanced|high-speed|speed}"; shift 2 ;;
    --os-tuneup) OS_TUNEUP="${2:?--os-tuneup requires auto|print|skip}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "install.sh: unknown argument: $1 (try --help)" >&2; exit 2 ;;
  esac
done

# --vision is forwarded to configure.py, which owns the posture; validating it here keeps a typo from
# reaching Python as an argparse error mid-install.
case "$VISION_ARG" in
  ""|auto|cpu|gpu|off) ;;
  *) echo "install.sh: --vision requires auto|cpu|gpu|off" >&2; exit 2 ;;
esac
case "$PROFILE" in
  ""|high-precision|precision|balanced|high-speed|speed) ;;
  *) echo "install.sh: --profile requires high-precision|precision|balanced|high-speed|speed" >&2; exit 2 ;;
esac
case "$OS_TUNEUP" in
  ""|auto|print|skip) ;;
  *) echo "install.sh: --os-tuneup requires auto|print|skip" >&2; exit 2 ;;
esac

# ------------------------------------------------------------------ --reconfigure (no rebuild)
if [ "$RECONFIGURE" -eq 1 ]; then
  [ -n "$CONFIG_PATH" ] || CONFIG_PATH="$REPO_DIR/hydragen.json"
  case "$CONFIG_PATH" in /*|[A-Za-z]:/*|[A-Za-z]:\\*) ;; *) CONFIG_PATH="$REPO_DIR/$CONFIG_PATH" ;; esac
  CFG_PY_RC=""
  if [ -x "$REPO_DIR/.venv/bin/python" ]; then
    CFG_PY_RC="$REPO_DIR/.venv/bin/python"
  else
    for c in python3 python; do
      if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys' >/dev/null 2>&1; then
        CFG_PY_RC="$c"; break
      fi
    done
  fi
  [ -n "$CFG_PY_RC" ] || { echo "install.sh: python3 not found; cannot run configure.py" >&2; exit 1; }
  CFG_CONFIG_ARG="$CONFIG_PATH"
  if command -v cygpath >/dev/null 2>&1; then
    case "$CFG_PY_RC" in
      *.exe|*.EXE) CFG_CONFIG_ARG="$(cygpath -m "$CONFIG_PATH")" ;;
    esac
  fi
  RC_ARGS=(engine/tools/configure.py --config "$CFG_CONFIG_ARG")
  [ -n "$MODEL" ] && RC_ARGS+=(--model "$MODEL")
  [ -n "$GGUF_ARG" ] && RC_ARGS+=(--gguf "$GGUF_ARG")
  [ -n "$EXPERT_PROFILE_ARG" ] && RC_ARGS+=(--expert-profile "$EXPERT_PROFILE_ARG")
  [ -n "$MODEL_DIR" ] && RC_ARGS+=(--model-dir "$MODEL_DIR")
  [ -n "$GPU_ARG" ] && RC_ARGS+=(--gpu "$GPU_ARG")
  [ -n "$MMPROJ_ARG" ] && RC_ARGS+=(--mmproj "$MMPROJ_ARG")
  [ -n "$VISION_ARG" ] && RC_ARGS+=(--vision "$VISION_ARG")
  [ -n "$PROFILE" ] && [ "$DRY_RUN" -eq 0 ] && RC_ARGS+=(--profile "$PROFILE")
  [ "$DRY_RUN" -eq 1 ] && RC_ARGS+=(--dry-run)
  echo "install.sh: Reconfiguring $CONFIG_PATH (no rebuild) ..."
  "$CFG_PY_RC" "${RC_ARGS[@]}"
  exit $?
fi

MODEL_OMITTED=0
if [ -z "$MODEL" ]; then
  MODEL_OMITTED=1
  MODEL="auto"
fi

# ------------------------------------------------------------------ hardware auto-detection
# Probe GPU VRAM/CC and host RAM before preset resolution so `auto` selects the preset by VRAM.
GPU_INDEX=0
GPU_NAME=""
VRAM_MIB="${HYDRAGEN_DETECT_VRAM_MIB:-0}"
CC="${HYDRAGEN_DETECT_CC:-}"
DISPLAY_ACTIVE=0
if [ "${HYDRAGEN_DETECT_DISPLAY_ACTIVE:-0}" = "1" ]; then
  DISPLAY_ACTIVE=1
fi
if [ -n "$GPU_ARG" ]; then
  case "$GPU_ARG" in
    ''|*[!0-9]*) echo "install.sh: --gpu must be a non-negative integer (got '$GPU_ARG')" >&2; exit 2 ;;
  esac
  GPU_INDEX="$GPU_ARG"
fi
if [ -z "${HYDRAGEN_DETECT_VRAM_MIB:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LINES="$(nvidia-smi --query-gpu=index,name,memory.total,compute_cap,display_active --format=csv,noheader,nounits 2>/dev/null || true)"
  GPU_LINE=""
  if [ -n "$GPU_ARG" ] && [ -n "$GPU_LINES" ]; then
    GPU_LINE="$(printf '%s\n' "$GPU_LINES" | awk -F',' -v idx="$GPU_ARG" '{g=$1; gsub(/^[ \t]+|[ \t]+$/,"",g); if (g==idx) {print; exit}}')"
  elif [ -n "$GPU_LINES" ]; then
    GPU_LINE="$(printf '%s\n' "$GPU_LINES" | sort -t, -k3 -rn | head -n 1 || true)"
  fi
  if [ -n "$GPU_LINE" ]; then
    GPU_INDEX="$(printf '%s' "$GPU_LINE" | awk -F',' '{gsub(/[^0-9]/,"",$1); print $1}')"
    GPU_NAME="$(printf '%s' "$GPU_LINE" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/,"",$2); print $2}')"
    VRAM_MIB="$(printf '%s' "$GPU_LINE" | awk -F',' '{gsub(/[^0-9]/,"",$3); print $3}')"
    CC="$(printf '%s' "$GPU_LINE" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/,"",$4); print $4}')"
    DA_RAW="$(printf '%s' "$GPU_LINE" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/,"",$5); print $5}')"
    if [ -z "${HYDRAGEN_DETECT_DISPLAY_ACTIVE:-}" ] && [ "$(printf '%s' "$DA_RAW" | tr '[:upper:]' '[:lower:]')" = "enabled" ]; then
      DISPLAY_ACTIVE=1
    fi
  fi
fi
GPU_INDEX="${GPU_INDEX:-0}"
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

# ------------------------------------------------------------------ model preset resolution
# HF_REPO / HF_INCLUDE are the published shards; the on-disk layout mirrors docs/MODELS.md
# and the standard layout: <model-dir>/models/<tier>/<tier>/<shards> for the pack presets,
# <model-dir>/models/<preset-dir>/<tier>/<shards> for the direct-GGUF presets.
# Keeps a fresh --model auto install on a direct 2-shard GGUF (zero pack step, embedded MTP + ngram)
# on both 12-16 GB and 24 GB+ GPUs, including 24 GB / 32 GB RAM hosts. Flash-Next stays explicit.
MODEL_AUTO=0
if [ "$(printf '%s' "$MODEL" | tr '[:upper:]' '[:lower:]')" = "auto" ]; then
  MODEL_AUTO=1
  if [ "$VRAM_MIB" -ge 20000 ] 2>/dev/null; then
    MODEL="qwen4-35b-a3b-ud-q4_k_xl"
  else
    MODEL="qwen4-35b-a3b-ud-iq3_xxs"
  fi
fi
PRESET=""
MODE="pack"                 # pack = --pack/--native/--ple-gguf ; gguf = direct --gguf
TIER=""
GGUF_BASE=""                # pack preset: <GGUF_BASE>-0000N-of-00002.gguf under models/<TIER>/<TIER>/
GGUF_REL=""                 # gguf preset: shard 1 lives in <model-dir>/<GGUF_REL>
PACK_SUB=""
MODEL_NAME=""
ALIASES=""
HF_REPO=""
HF_INCLUDE=""
EXPERT_PROFILE_DEFAULT=""   # per-artifact STRP profile; empty = let the engine learn routing

case "$MODEL" in
  IQ3_XXS|iq3_xxs|qwen3.8-flash-next|qwen3.8-flash-next-iq3_xxs)
    PRESET="qwen3.8-flash-next-iq3_xxs"; MODE="pack"; TIER="IQ3_XXS"
    GGUF_BASE="Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS"; PACK_SUB="iq3_xxs"
    MODEL_NAME="qwen3.8-flash-next-iq3_xxs"; ALIASES="qwen3.8-flash-next hydragen default"
    HF_REPO="ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"; HF_INCLUDE="IQ3_XXS/*"
    EXPERT_PROFILE_DEFAULT="$REPO_DIR/engine/data/expert-profile.bin" ;;
  IQ3_S|iq3_s|qwen3.8-flash-next-iq3_s)
    PRESET="qwen3.8-flash-next-iq3_s"; MODE="pack"; TIER="IQ3_S"
    GGUF_BASE="Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S"; PACK_SUB="iq3_s"
    MODEL_NAME="qwen3.8-flash-next-iq3_s"; ALIASES="qwen3.8-flash-next hydragen default"
    HF_REPO="ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"; HF_INCLUDE="IQ3_S/*"
    EXPERT_PROFILE_DEFAULT="$REPO_DIR/engine/data/expert-profile.bin" ;;
  qwen4-35b-a3b|qwen4-35b-a3b-ud-iq3_xxs|qwen4-iq3_xxs)
    PRESET="qwen4-35b-a3b-ud-iq3_xxs"; MODE="gguf"; TIER="UD-IQ3_XXS"
    GGUF_REL="models/qwen4-35b-a3b"
    MODEL_NAME="qwen4-35b-a3b-ud-iq3_xxs"; ALIASES="qwen4-35b-a3b hydragen default"
    HF_REPO="unsloth/Qwen4-35B-A3B-GGUF"; HF_INCLUDE="UD-IQ3_XXS/*" ;;
  qwen4-35b-a3b-ud-q4_k_xl|qwen4-q4_k_xl)
    PRESET="qwen4-35b-a3b-ud-q4_k_xl"; MODE="gguf"; TIER="UD-Q4_K_XL"
    GGUF_REL="models/qwen4-35b-a3b"
    MODEL_NAME="qwen4-35b-a3b-ud-q4_k_xl"; ALIASES="qwen4-35b-a3b hydragen default"
    HF_REPO="unsloth/Qwen4-35B-A3B-GGUF"; HF_INCLUDE="UD-Q4_K_XL/*" ;;
  *)
    echo "install.sh: unknown --model '$MODEL' (try --help)" >&2; exit 2 ;;
esac

# The short tier names and family names still resolve, but they are ambiguous now that two model
# families ship: say which canonical preset they landed on. Never warn for auto or omitted --model.
if [ "$MODEL_AUTO" -eq 0 ] && [ "$MODEL_OMITTED" -eq 0 ] && \
   [ "$(printf '%s' "$MODEL" | tr '[:upper:]' '[:lower:]')" != "$PRESET" ]; then
  echo "install.sh: note: '--model $MODEL' is a compatibility alias for '$PRESET'; prefer the full name." >&2
fi

case "$PORT" in
  ''|*[!0-9]*) echo "install.sh: --port must be a positive integer (got '$PORT')" >&2; exit 2 ;;
esac
case "$DRAFTER" in
  ""|auto|hybrid|dflash2|ngram|none) ;;
  *) echo "install.sh: --drafter must be auto|hybrid|dflash2|ngram|none (got '$DRAFTER')" >&2; exit 2 ;;
esac
if [ -n "$SPEC" ]; then
  case "$SPEC" in
    ''|*[!0-9]*) echo "install.sh: --spec must be an integer 1..8 (got '$SPEC')" >&2; exit 2 ;;
  esac
  [ "$SPEC" -ge 1 ] && [ "$SPEC" -le 8 ] || { echo "install.sh: --spec must be 1..8 (got '$SPEC')" >&2; exit 2; }
fi
[ -n "$DRAFTER" ] || DRAFTER="auto"
[ -n "$SPEC" ] || SPEC=6

[ -n "$MODEL_DIR" ] || MODEL_DIR="$REPO_DIR/models"
case "$MODEL_DIR" in /*) ;; *) MODEL_DIR="$REPO_DIR/$MODEL_DIR" ;; esac

[ -n "$CONFIG_PATH" ] || CONFIG_PATH="$REPO_DIR/hydragen.json"
case "$CONFIG_PATH" in /*|[A-Za-z]:/*|[A-Za-z]:\\*) ;; *) CONFIG_PATH="$REPO_DIR/$CONFIG_PATH" ;; esac

# ------------------------------------------------------------------ resolved model paths
PACK_DIR="$MODEL_DIR/packs/$PACK_SUB"
[ -n "$PACK_ARG" ] || PACK_ARG="$PACK_DIR"
[ -n "$TOKENIZER_ARG" ] || TOKENIZER_ARG="$PACK_DIR/tokenizer"
WEIGHTS_DIR="$MODEL_DIR/models/$TIER"
GGUF_SUBDIR="$MODEL_DIR/models/$TIER/$TIER"
if [ "$MODE" = "pack" ]; then
  NATIVE_GGUF="$GGUF_SUBDIR/${GGUF_BASE}-00001-of-00002.gguf"
  PLE_GGUF="$GGUF_SUBDIR/${GGUF_BASE}-00002-of-00002.gguf"
else
  WEIGHTS_DIR="$MODEL_DIR/$GGUF_REL"
  NATIVE_GGUF="$WEIGHTS_DIR/$TIER/Qwen4-35B-A3B-${TIER}-00001-of-00002.gguf"
  PLE_GGUF=""
fi
[ -z "$GGUF_ARG" ] || { NATIVE_GGUF="$GGUF_ARG"; MODE="gguf"; PLE_GGUF=""; WEIGHTS_DIR="$(dirname "$GGUF_ARG")"; EXPERT_PROFILE_DEFAULT=""; }

# --expert-profile is a per-artifact STRP profile (header n_layers x n_expert): read_expert_profile
# refuses a profile that does not match the model, so it ships only with the preset it was cut for.
EXPERT_PROFILE="$EXPERT_PROFILE_ARG"
[ -n "$EXPERT_PROFILE" ] || EXPERT_PROFILE="$EXPERT_PROFILE_DEFAULT"

# DFlash2 pack auto-discovery: <model-dir>/dflash2/*<family>*.pack only. A pack from another family
# would be attached to the wrong trunk and hard-fail the geometry check at boot, so non-standard
# filenames must come in through --draft-model instead.
DRAFT_MODEL="$DRAFT_MODEL_ARG"
if [ -z "$DRAFT_MODEL" ] && [ "$DRAFTER" != "none" ]; then
  FAMILY_TAG="${MODEL_NAME%%-*}"          # qwen3.8 | qwen4
  FOUND=""
  for cand in "$MODEL_DIR/dflash2/"*"$FAMILY_TAG"*.pack; do
    if [ -f "$cand" ]; then FOUND="$cand"; break; fi
  done
  DRAFT_MODEL="$FOUND"
fi
if [ -n "$DRAFT_MODEL" ] && [ "$DRAFTER" = "auto" ]; then DRAFTER="hybrid"; fi
DRAFT_VOCAB=""
if [ -n "$DRAFT_MODEL" ] && [ "$VRAM_MIB" -ge 16000 ] 2>/dev/null; then
  DV_CAND="$(dirname "$DRAFT_MODEL")/draft_vocab.bin"
  if [ -f "$DV_CAND" ]; then
    DRAFT_VOCAB="$DV_CAND"
  fi
fi

BUILD_DIR="$REPO_DIR/build-release"
BIN="$BUILD_DIR/hydragen_serve"
USED_PREBUILT=0
PARK_DIR="$REPO_DIR/park-disk"
LOG_DIR="$REPO_DIR/logs"
LOG_FILE="$LOG_DIR/hydragen-serve.log"

# Prebuilt release asset naming (matches docs/archive/CHANGES-pre-rewrite.md §171 and release SOP).
if [ -z "$RELEASE_TAG" ]; then
  HG_VER="$(sed -n 's/^set(HYDRAGEN_VERSION "\([^"]*\)").*/\1/p' "$REPO_DIR/engine/CMakeLists.txt" 2>/dev/null | head -n 1 || true)"
  [ -n "$HG_VER" ] || HG_VER="0.4.0"
  RELEASE_TAG="v${HG_VER}"
fi
PREBUILT_ASSET="hydragen-linux-cuda-x86_64.tar.gz"
if [ -z "$PREBUILT_URL" ]; then
  PREBUILT_URL="https://github.com/thirteenthd/hydragen/releases/download/${RELEASE_TAG}"
fi
PREBUILT_URL="${PREBUILT_URL%/}"

# ------------------------------------------------------------------ host policy (configure.py)
# Single source of truth: delegate HG_HOST_EXPERT_*, HG_ARENA_PIN_GIB, --vram-reserve-mib,
# --park-budget, and explicit STRP validation to engine/tools/configure.py.
# HG_ARENA_PIN_GIB is the HydraGen name of the Windows arena pin since v0.3.4; the old name of the same
# knob is STRATA_ARENA_PIN_GIB.  This installer reads the new name first and still accepts the old one,
# which is what pairs a NEW installer with an OLD configure.py.  The opposite pairing - an OLD installer
# against a NEW configure.py - is the one that fails silently today (the new name matches no case arm, so
# the cap is dropped without an error), and no installer-side arm can close it: only configure.py can
# speak the old name, and v0.3.4 deliberately does not write it into a config.  The pairing is kept safe
# by shipping install.sh, install.ps1 and configure.py from the same release tag.
CFG_PY_HOST=""
if [ -x "$REPO_DIR/.venv/bin/python" ]; then
  CFG_PY_HOST="$REPO_DIR/.venv/bin/python"
else
  for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys' >/dev/null 2>&1; then
      CFG_PY_HOST="$c"; break
    fi
  done
fi

if [ -n "$EXPERT_PROFILE_ARG" ] && [ -n "$CFG_PY_HOST" ]; then
  if ! "$CFG_PY_HOST" engine/tools/configure.py --validate-expert-profile "$EXPERT_PROFILE_ARG" >/dev/null; then
    echo "install.sh: invalid --expert-profile '$EXPERT_PROFILE_ARG' (failed STRP header validation)" >&2
    exit 1
  fi
fi

EXPERT_MODE=""
EXPERT_PIN_MIB=""
ARENA_PIN_GIB=""
PARK_BUDGET_BYTES="17179869184"
if [ -n "$CFG_PY_HOST" ]; then
  VR_ARGS=(engine/tools/configure.py --vram-reserve --vram-mib "$VRAM_MIB")
  [ "$DISPLAY_ACTIVE" -eq 1 ] && VR_ARGS+=(--display-active)
  VRAM_RESERVE_MIB="$("$CFG_PY_HOST" "${VR_ARGS[@]}" | tr -d '\r')"
  PARK_BUDGET_BYTES="$("$CFG_PY_HOST" engine/tools/configure.py --park-budget --park-dir "$PARK_DIR" | tr -d '\r')"
  CFG_ARGS=(engine/tools/configure.py --model "$MODEL_NAME" --ram-mib "$RAM_MIB" --format env)
  if [ -n "$GGUF_ARG" ]; then
    CFG_ARGS+=(--gguf "$GGUF_ARG")
  fi
  CFG_ENV_OUT="$("$CFG_PY_HOST" "${CFG_ARGS[@]}")"
  if [ -n "$CFG_ENV_OUT" ]; then
    while IFS='=' read -r k v; do
      v="${v%$'\r'}"
      case "$k" in
        HG_HOST_EXPERT_MODE) EXPERT_MODE="$v" ;;
        HG_HOST_EXPERT_PIN_MIB) EXPERT_PIN_MIB="$v" ;;
        # New name first; the old name is the fallback that pairs this installer with a
        # configure.py from before the rename.  The reverse pairing is documented at line
        # "host policy (configure.py)" above: it cannot be closed from here.
        HG_ARENA_PIN_GIB) ARENA_PIN_GIB="$v" ;;
        STRATA_ARENA_PIN_GIB) if [ -z "$ARENA_PIN_GIB" ]; then ARENA_PIN_GIB="$v"; fi ;;
      esac
    done <<< "$CFG_ENV_OUT"
  fi
fi

if [ "$EXPERT_MODE" = "hybrid" ]; then
  PROFILE_TAG="$PROFILE_TAG + Profile C (hybrid host experts, pin=${EXPERT_PIN_MIB} MiB)"
elif [ "$EXPERT_MODE" = "mmap" ]; then
  PROFILE_TAG="$PROFILE_TAG + Profile C (mmap host experts)"
fi

echo "install.sh: Model preset -> $PRESET ($MODE layout)"
echo "install.sh: Hardware sizing -> $PROFILE_TAG"
if [ -n "$GPU_NAME" ]; then
  echo "install.sh: GPU[$GPU_INDEX]: $GPU_NAME (${VRAM_MIB} MiB VRAM, compute_cap=${CC:-unknown}, display_active=$DISPLAY_ACTIVE) -> CUDA arch=$ARCH, --vram-reserve-mib=$VRAM_RESERVE_MIB"
else
  echo "install.sh: GPU[$GPU_INDEX] VRAM=${VRAM_MIB} MiB, compute_cap=${CC:-default}, display_active=$DISPLAY_ACTIVE -> CUDA arch=$ARCH, --vram-reserve-mib=$VRAM_RESERVE_MIB"
fi
echo "install.sh: Host RAM: ${RAM_MIB} MiB (host_expert_mode=${EXPERT_MODE:-arena}, park_budget=${PARK_BUDGET_BYTES})"
if [ -n "$DRAFT_MODEL" ]; then
  echo "install.sh: Drafter -> --drafter $DRAFTER --draft-model $DRAFT_MODEL --spec $SPEC"
else
  echo "install.sh: Drafter -> --drafter $DRAFTER --spec $SPEC (no DFlash2 pack under $MODEL_DIR/dflash2; auto falls back to the zero-VRAM n-gram leg)"
fi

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
  HYDRAGEN_CFG_MODE="$MODE" \
  HYDRAGEN_CFG_NATIVE="$NATIVE_GGUF" \
  HYDRAGEN_CFG_PLE="$PLE_GGUF" \
  HYDRAGEN_CFG_PACK="$PACK_ARG" \
  HYDRAGEN_CFG_TOKENIZER="$TOKENIZER_ARG" \
  HYDRAGEN_CFG_EXPERT_PROFILE="$EXPERT_PROFILE" \
  HYDRAGEN_CFG_MODEL_NAME="$MODEL_NAME" \
  HYDRAGEN_CFG_ALIASES="$ALIASES" \
  HYDRAGEN_CFG_DRAFTER="$DRAFTER" \
  HYDRAGEN_CFG_SPEC="$SPEC" \
  HYDRAGEN_CFG_DRAFT_MODEL="$DRAFT_MODEL" \
  HYDRAGEN_CFG_DRAFT_VOCAB="$DRAFT_VOCAB" \
  HYDRAGEN_CFG_MODEL_DIR="$MODEL_DIR" \
  HYDRAGEN_CFG_REPO="$REPO_DIR" \
  HYDRAGEN_CFG_PARK="$PARK_DIR" \
  HYDRAGEN_CFG_PARK_BUDGET="$PARK_BUDGET_BYTES" \
  HYDRAGEN_CFG_LOG="$LOG_FILE" \
  HYDRAGEN_CFG_HOST="$HOST" \
  HYDRAGEN_CFG_PORT="$PORT" \
  HYDRAGEN_CFG_GPU="$GPU_INDEX" \
  HYDRAGEN_CFG_LAN="$LAN" \
  HYDRAGEN_CFG_RESERVE="$VRAM_RESERVE_MIB" \
  HYDRAGEN_CFG_EXPERT_MODE="$EXPERT_MODE" \
  HYDRAGEN_CFG_EXPERT_PIN="$EXPERT_PIN_MIB" \
  HYDRAGEN_CFG_ARENA_PIN_GIB="$ARENA_PIN_GIB" \
  HYDRAGEN_CFG_MMPROJ="$MMPROJ_ARG" \
  HYDRAGEN_CFG_VISION="$VISION_ARG" \
  "$pybin" - <<'PYEOF'
import json, os, sys

repo = os.environ["HYDRAGEN_CFG_REPO"]
mode = os.environ["HYDRAGEN_CFG_MODE"]
args = []
if mode == "pack":
    args += ["--pack", os.environ["HYDRAGEN_CFG_PACK"]]
args += ["--max-context", "131072", "--batch", "auto"]
if mode == "pack":
    args += ["--native", os.environ["HYDRAGEN_CFG_NATIVE"],
             "--ple-gguf", os.environ["HYDRAGEN_CFG_PLE"]]
else:
    args += ["--gguf", os.environ["HYDRAGEN_CFG_NATIVE"]]
profile = os.environ["HYDRAGEN_CFG_EXPERT_PROFILE"]
if profile:
    args += ["--expert-profile", profile]
args += ["--vram-reserve-mib", os.environ["HYDRAGEN_CFG_RESERVE"],
         "--prefill-chunk", "7168",
         "--park", os.environ["HYDRAGEN_CFG_PARK"],
         "--park-budget", os.environ["HYDRAGEN_CFG_PARK_BUDGET"]]

drafter = os.environ["HYDRAGEN_CFG_DRAFTER"]
if drafter not in ("", "none"):
    args += ["--drafter", drafter]
    draft_model = os.environ["HYDRAGEN_CFG_DRAFT_MODEL"]
    if draft_model:
        args += ["--draft-model", draft_model]
        draft_vocab = os.environ.get("HYDRAGEN_CFG_DRAFT_VOCAB", "")
        if draft_vocab:
            args += ["--draft-vocab", draft_vocab]
    args += ["--spec", os.environ["HYDRAGEN_CFG_SPEC"]]

env_map = {"CUDA_MODULE_LOADING": "LAZY"}
expert_mode = os.environ.get("HYDRAGEN_CFG_EXPERT_MODE", "")
if expert_mode:
    env_map["HG_HOST_EXPERT_MODE"] = expert_mode
    expert_pin = os.environ.get("HYDRAGEN_CFG_EXPERT_PIN", "")
    if expert_pin:
        env_map["HG_HOST_EXPERT_PIN_MIB"] = expert_pin
arena_pin = os.environ.get("HYDRAGEN_CFG_ARENA_PIN_GIB", "")
if arena_pin:
    # The engine has read HG_ARENA_PIN_GIB since v0.3.4 (engine/src/core/pinned.cu still accepts the
    # old STRATA_ARENA_PIN_GIB name, so an older engine keeps its cap with no change here).
    env_map["HG_ARENA_PIN_GIB"] = arena_pin

cfg = {
    "exe": os.environ["HYDRAGEN_CFG_BIN"],
    "args": args,
    "cwd": repo,
    "model_name": os.environ["HYDRAGEN_CFG_MODEL_NAME"],
    "aliases": os.environ["HYDRAGEN_CFG_ALIASES"].split(),
    "log": os.environ["HYDRAGEN_CFG_LOG"],
    "host": os.environ["HYDRAGEN_CFG_HOST"],
    "port": int(os.environ["HYDRAGEN_CFG_PORT"]),
    "gpu": int(os.environ["HYDRAGEN_CFG_GPU"]),
    "open_browser": False,
    "env": env_map,
}
if mode == "pack":
    cfg["tokenizer"] = os.environ["HYDRAGEN_CFG_TOKENIZER"]
if os.environ["HYDRAGEN_CFG_LAN"] == "1":
    cfg["allowed_hosts"] = ["*"]

# v0.3.5 Lane 4: the picture-encoder posture.  Same rule as engine/tools/configure.py --config (which
# this installer already delegates the host posture to): the block is written when the projector and the
# encoder are both present, or --mmproj was given explicitly; "gpu" is false unless --vision gpu was
# asked for; the bare --vision engine arg goes with the block.  --vision off writes no block.
vision_mode = os.environ.get("HYDRAGEN_CFG_VISION", "")
vision_mmproj = os.environ.get("HYDRAGEN_CFG_MMPROJ", "")
if vision_mode != "off":
    sys.path.insert(0, os.path.join(repo, "engine", "tools"))
    try:
        import configure as hg_configure
    except ImportError:
        hg_configure = None
    if hg_configure is not None:
        try:
            vision_block = hg_configure.compute_vision_block(
                {},
                gguf_path=os.environ["HYDRAGEN_CFG_NATIVE"],
                pack_dir=os.environ.get("HYDRAGEN_CFG_PACK") or None,
                exe_dir=os.path.dirname(os.environ["HYDRAGEN_CFG_BIN"]),
                mmproj=vision_mmproj,
                vision_mode=vision_mode or None,
                platform_name="linux",
            )
        except ValueError as exc:
            print("install.sh: %s" % exc, file=sys.stderr)
            sys.exit(2)
        if vision_block is not None:
            cfg["vision"] = vision_block
            if hg_configure.VISION_ARG_FLAG not in args:
                args.append(hg_configure.VISION_ARG_FLAG)

print(json.dumps(cfg, indent=2))
PYEOF
}

# The systemd user unit.  It carries no Alias= line: since v0.3.4 the server answers as HydraGen
# (serve/server.py --engine hydragen, /health {"service": "hydragen"}), so the unit is reachable as
# hydragen.service only - an older release also answered to the old product name, and update.sh
# --reconfigure clears that leftover alias (the Alias= line and the strata.service symlink beside the
# unit) from a tree installed before the rename.
render_service_unit() {
  cat <<EOF
[Unit]
Description=HydraGen Inference Server ($MODEL_NAME)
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

# ------------------------------------------------------------------ strata-vision (picture encoder) build
# v0.3.5 Lane 4: a config's "vision" block names strata-vision beside hydragen_serve, so a tree built
# from source has to produce the encoder too.  engine/tools/vision is its own CMake project; it is
# configured with the CUDA architecture this build already chose and the portable (AVX2 baseline)
# default, and its bin/strata-vision is copied beside the engine binary.  A failure here is reported
# and is not fatal: the engine serves text without an encoder, and configure.py writes the vision
# block only when the encoder is actually present beside the binary.
build_strata_vision() {
  local vision_src="$REPO_DIR/engine/tools/vision"
  local vision_build="$REPO_DIR/build-vision"
  if [ "$VISION_ARG" = "off" ]; then
    echo "install.sh: --vision off: not building strata-vision."
    return 0
  fi
  if [ ! -f "$vision_src/CMakeLists.txt" ]; then
    echo "install.sh: no engine/tools/vision in this tree; the encoder is not built." >&2
    return 0
  fi
  echo "install.sh: Configuring and building strata-vision (CUDA arch=$ARCH) ..."
  if ! "$REPO_DIR/.venv/bin/cmake" -S "$vision_src" -B "$vision_build" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_VISION_CUDA=ON \
      -DSTRATA_PORTABLE=ON \
      "-DCMAKE_CUDA_ARCHITECTURES=$ARCH" \
      "-DCMAKE_CUDA_COMPILER=$NVCC_PATH" \
      "-DCMAKE_MAKE_PROGRAM=$REPO_DIR/.venv/bin/ninja"; then
    echo "install.sh: strata-vision configure failed; the engine serves text without the encoder." >&2
    return 0
  fi
  if ! "$REPO_DIR/.venv/bin/cmake" --build "$vision_build" --target strata-vision -j "$(nproc 2>/dev/null || echo 4)"; then
    echo "install.sh: strata-vision build failed; the engine serves text without the encoder." >&2
    return 0
  fi
  if [ -f "$vision_build/bin/strata-vision" ]; then
    cp -f "$vision_build/bin/strata-vision" "$BUILD_DIR/strata-vision"
    chmod +x "$BUILD_DIR/strata-vision"
    echo "install.sh: Encoder built OK -> $BUILD_DIR/strata-vision"
  else
    echo "install.sh: strata-vision built but $vision_build/bin/strata-vision is missing." >&2
  fi
  return 0
}

# ------------------------------------------------------------------ model fetch plan (hf download + iq_pack.py)
hf_tool() {
  if [ -x "$REPO_DIR/.venv/bin/hf" ]; then printf '%s' "$REPO_DIR/.venv/bin/hf"
  elif command -v uvx >/dev/null 2>&1; then printf '%s' "uvx hf"
  elif command -v hf >/dev/null 2>&1; then printf '%s' "hf"
  else printf '%s' ""; fi
}

PACK_OUT="$PACK_ARG"
print_fetch_plan() {
  local hf; hf="$(hf_tool)"
  [ -n "$hf" ] || hf="uvx hf"
  echo "  1. weights ($HF_REPO, $HF_INCLUDE):"
  echo "    $hf download $HF_REPO --include \"$HF_INCLUDE\" --local-dir \"$WEIGHTS_DIR\""
  if [ "$MODE" = "pack" ]; then
    echo "  2. pack + tokenizer export (seconds to build, no re-download):"
    echo "    .venv/bin/python engine/tools/iq_pack.py --gguf \"$NATIVE_GGUF\" --out \"$PACK_OUT\""
  else
    echo "  2. no pack needed: v0.3.1 loads the 2-shard GGUF directly and reads the embedded tokenizer."
  fi
}

try_install_prebuilt() {
  local pybin="$1"
  local tmpdir archive manifest expected actual stage prev floor_val glibc_msg
  if [ "$BUILD_FROM_SOURCE" -eq 1 ]; then
    echo "install.sh: --build-from-source set; skipping prebuilt release download."
    return 1
  fi
  if [ -n "$CUDA_ARCH_ARG" ]; then
    echo "install.sh: --cuda-arch '$CUDA_ARCH_ARG' passed explicitly; skipping prebuilt release download."
    return 1
  fi
  tmpdir="$(mktemp -d 2>/dev/null || mktemp -d -t hydragen-prebuilt)"
  archive="$tmpdir/$PREBUILT_ASSET"
  manifest="$tmpdir/SHA256SUMS.txt"
  echo "install.sh: Checking prebuilt release asset: ${PREBUILT_URL}/${PREBUILT_ASSET} -> ${BUILD_DIR}"
  if ! "$pybin" - "$PREBUILT_URL" "$PREBUILT_ASSET" "$archive" "$manifest" <<'PYEOF'
import os, sys, urllib.request, urllib.error, urllib.parse

base, asset, archive_path, manifest_path = sys.argv[1:5]

def _is_not_found(exc):
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 404
    if isinstance(exc, FileNotFoundError):
        return True
    if isinstance(exc, urllib.error.URLError):
        return isinstance(exc.reason, FileNotFoundError)
    return False

try:
    urllib.request.urlretrieve(f"{base}/{asset}", archive_path)
except (urllib.error.URLError, OSError) as exc:
    print(f"install.sh: prebuilt asset unavailable ({exc}); falling back to source build.", file=sys.stderr)
    sys.exit(1)

try:
    urllib.request.urlretrieve(f"{base}/SHA256SUMS.txt", manifest_path)
except (urllib.error.URLError, OSError) as exc:
    if not _is_not_found(exc):
        print(f"install.sh: SHA256SUMS.txt download failed ({exc}); falling back to source build.", file=sys.stderr)
        sys.exit(1)
    try:
        urllib.request.urlretrieve(f"{base}/SHA256SUMS", manifest_path)
    except (urllib.error.URLError, OSError) as exc2:
        print(f"install.sh: neither SHA256SUMS.txt nor SHA256SUMS available ({exc2}); falling back to source build.", file=sys.stderr)
        sys.exit(1)
PYEOF
  then
    rm -rf "$tmpdir"
    return 1
  fi

  expected="$(awk -v name="$PREBUILT_ASSET" '{f=$2; sub(/^\*/, "", f); if (f == name || f ~ ("/" name "$")) {print tolower($1); exit}}' "$manifest" 2>/dev/null || true)"
  if [ -z "$expected" ]; then
    echo "install.sh: checksum manifest missing entry for $PREBUILT_ASSET; falling back to source build." >&2
    rm -rf "$tmpdir"
    return 1
  fi
  actual="$("$pybin" - "$archive" <<'PYEOF'
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
print(h.hexdigest().lower())
PYEOF
)"
  if [ "$actual" != "$expected" ]; then
    echo "install.sh: SHA-256 mismatch for $PREBUILT_ASSET (expected $expected, got $actual); falling back to source build." >&2
    rm -rf "$tmpdir"
    return 1
  fi

  mkdir -p "$tmpdir/extract"
  if ! tar -xzf "$archive" -C "$tmpdir/extract"; then
    echo "install.sh: failed to extract $PREBUILT_ASSET; falling back to source build." >&2
    rm -rf "$tmpdir"
    return 1
  fi

  # Flatten either flat layout or nested bin/ + lib/ layout into staging dir for build-release/.
  stage="${BUILD_DIR}.new"
  rm -rf "$stage"
  mkdir -p "$stage"
  "$pybin" - "$tmpdir/extract" "$stage" <<'PYEOF'
import shutil, sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
entries = [p for p in src.iterdir()]
# Unwrap a single enclosing top-level directory if present.
if len(entries) == 1 and entries[0].is_dir() and entries[0].name not in ("bin", "lib"):
    src = entries[0]

for item in src.iterdir():
    if item.is_dir() and item.name in ("bin", "lib"):
        for sub in item.iterdir():
            target = dst / sub.name
            if target.exists():
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
            if sub.is_dir():
                shutil.copytree(sub, target)
            else:
                shutil.copy2(sub, target)
    else:
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)
PYEOF
  rm -rf "$tmpdir"

  if [ ! -f "$stage/hydragen_serve" ]; then
    echo "install.sh: prebuilt archive did not contain hydragen_serve; falling back to source build." >&2
    rm -rf "$stage"
    return 1
  fi
  chmod +x "$stage/hydragen_serve"

  # Check GLIBC_FLOOR on Linux (or when HYDRAGEN_DETECT_GLIBC_VERSION is set).
  if [ -f "$stage/GLIBC_FLOOR" ] && { [ "$(uname -s)" = "Linux" ] || [ -n "${HYDRAGEN_DETECT_GLIBC_VERSION:-}" ]; }; then
    floor_val="$(tr -d '[:space:]' < "$stage/GLIBC_FLOOR")"
    if ! glibc_msg="$("$pybin" engine/tools/configure.py --check-glibc-floor "$floor_val" 2>&1)"; then
      echo "install.sh: $glibc_msg; falling back to source build." >&2
      rm -rf "$stage"
      return 1
    fi
    echo "install.sh: $glibc_msg"
  fi

  prev="${BUILD_DIR}.prev"
  rm -rf "$prev"
  if [ -d "$BUILD_DIR" ]; then
    mv "$BUILD_DIR" "$prev"
  fi
  if ! mv "$stage" "$BUILD_DIR"; then
    [ -d "$prev" ] && mv "$prev" "$BUILD_DIR"
    rm -rf "$stage"
    echo "install.sh: failed to swap prebuilt binary into $BUILD_DIR; falling back to source build." >&2
    return 1
  fi
  rm -rf "$prev"

  BIN="$BUILD_DIR/hydragen_serve"
  USED_PREBUILT=1
  echo "install.sh: Installed verified prebuilt binary -> $BIN"
  return 0
}

# ------------------------------------------------------------------ dry-run exit
if [ "$DRY_RUN" -eq 1 ]; then
  DRY_PY=""
  for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys' >/dev/null 2>&1; then DRY_PY="$c"; break; fi
  done
  echo "=== DRY RUN (no files written, no build executed) ==="
  if [ "$BUILD_FROM_SOURCE" -eq 1 ]; then
    echo "Prebuilt release check: skipped (--build-from-source)"
  elif [ -n "$CUDA_ARCH_ARG" ]; then
    echo "Prebuilt release check: skipped (--cuda-arch $CUDA_ARCH_ARG)"
  else
    echo "Prebuilt release check:"
    echo "  tag=$RELEASE_TAG asset=$PREBUILT_ASSET"
    echo "  dest=$BUILD_DIR"
    echo "  url=${PREBUILT_URL}/${PREBUILT_ASSET}"
    echo "  manifest=${PREBUILT_URL}/SHA256SUMS.txt (fallback: SHA256SUMS on 404)"
    echo "  fallback=source build (if download, SHA-256 verification, GLIBC_FLOOR, or extraction fails)"
  fi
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
  if [ "$DOWNLOAD_MODELS" -eq 1 ]; then
    echo "Model fetch plan:"
    print_fetch_plan
  fi
  if [ "$INSTALL_SERVICE" -eq 1 ]; then
    echo "Systemd user unit (~/.config/systemd/user/hydragen.service):"
    render_service_unit
  fi
  exit 0
fi

# ------------------------------------------------------------------ python & self-contained .venv
PY=""
for c in python3 python; do
  if command -v "$c" >/dev/null 2>&1 && \
     "$c" -c 'import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  if [ -e /run/ostree-booted ] || command -v rpm-ostree >/dev/null 2>&1; then
    echo "install.sh: Python 3.10+ with venv and pip is required (e.g. rpm-ostree install python3-pip; then reboot or apply-live)." >&2
  elif command -v dnf >/dev/null 2>&1; then
    echo "install.sh: Python 3.10+ with venv and pip is required (e.g. sudo dnf install python3 python3-pip)." >&2
  else
    echo "install.sh: Python 3.10+ with venv and pip is required (e.g. sudo apt install python3 python3-venv python3-pip)." >&2
  fi
  exit 1
fi

[ -x "$REPO_DIR/.venv/bin/python" ] || "$PY" -m venv "$REPO_DIR/.venv"
"$REPO_DIR/.venv/bin/python" -m pip -q install -U pip
echo "install.sh: Installing Python runtime and monitor tools into .venv ..."
"$REPO_DIR/.venv/bin/python" -m pip -q install \
  -r "$REPO_DIR/engine/requirements.txt" \
  -r "$REPO_DIR/engine/requirements-monitor.txt"

# ------------------------------------------------------------------ prebuilt release or source build
if ! try_install_prebuilt "$REPO_DIR/.venv/bin/python"; then
  if [ -z "$CUDA" ]; then
    echo "install.sh: no nvcc found. Install a CUDA toolkit (https://developer.nvidia.com/cuda-downloads) or set CUDA_HOME." >&2
    exit 1
  fi
  echo "install.sh: CUDA toolkit: $CUDA ($("$CUDA/bin/nvcc" --version | grep -o 'release [0-9.]*' || true))"
  echo "install.sh: Installing Python build tools into .venv ..."
  "$REPO_DIR/.venv/bin/python" -m pip -q install -r "$REPO_DIR/engine/requirements-build.txt"
  echo "install.sh: Configuring and building hydragen_serve (T=16, CUDA arch=$ARCH) ..."
  "${CMAKE_CONFIGURE_CMD[@]}"
  "${CMAKE_BUILD_CMD[@]}"
  [ -x "$BIN" ] || { echo "install.sh: build finished but $BIN is missing" >&2; exit 1; }
  echo "install.sh: Engine built OK -> $BIN"
  build_strata_vision
fi

# ------------------------------------------------------------------ runtime dirs & config
PARK_DIR_NEW=0
[ -d "$PARK_DIR" ] || PARK_DIR_NEW=1
mkdir -p "$LOG_DIR" "$PARK_DIR" "$MODEL_DIR"
if [ "$PARK_DIR_NEW" -eq 1 ] && [ -d "$PARK_DIR" ] && [ -z "$(ls -A "$PARK_DIR" 2>/dev/null)" ]; then
  chattr +C "$PARK_DIR" 2>/dev/null || true
fi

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

if [ -n "$PROFILE" ] && [ -f "$CONFIG_PATH" ] && [ -x "$REPO_DIR/.venv/bin/python" ] && [ -f "$REPO_DIR/engine/tools/configure.py" ]; then
  CFG_PROF_ARG="$CONFIG_PATH"
  if command -v cygpath >/dev/null 2>&1; then
    case "$REPO_DIR/.venv/bin/python" in
      *.exe|*.EXE) CFG_PROF_ARG="$(cygpath -m "$CONFIG_PATH")" ;;
    esac
  fi
  echo "install.sh: Applying structural profile '$PROFILE' to $CONFIG_PATH ..."
  "$REPO_DIR/.venv/bin/python" "$REPO_DIR/engine/tools/configure.py" --config "$CFG_PROF_ARG" --profile "$PROFILE"
fi

# ------------------------------------------------------------------ optional model download
if [ "$DOWNLOAD_MODELS" -eq 1 ]; then
  HF="$(hf_tool)"
  [ -n "$HF" ] || { echo "install.sh: no hf tool. Install it with: .venv/bin/pip install -U huggingface_hub (or pip install -U uv for uvx)." >&2; exit 1; }
  echo "install.sh: Downloading $HF_REPO ($HF_INCLUDE) into $WEIGHTS_DIR ..."
  mkdir -p "$WEIGHTS_DIR"
  # shellcheck disable=SC2086   # hf_tool is intentionally word-split when it is "uvx hf"
  $HF download "$HF_REPO" --include "$HF_INCLUDE" --local-dir "$WEIGHTS_DIR"
  if [ "$MODE" = "pack" ]; then
    [ -f "$NATIVE_GGUF" ] || { echo "install.sh: expected $NATIVE_GGUF after the download; check --include '$HF_INCLUDE'" >&2; exit 1; }
    echo "install.sh: Building the pack with engine/tools/iq_pack.py -> $PACK_OUT ..."
    "$REPO_DIR/.venv/bin/python" "$REPO_DIR/engine/tools/iq_pack.py" --gguf "$NATIVE_GGUF" --out "$PACK_OUT"
  fi
else
  MISSING=""
  if [ "$MODE" = "pack" ]; then
    [ -d "$PACK_ARG/tokenizer" ] || MISSING="$PACK_ARG/tokenizer"
    [ -f "$NATIVE_GGUF" ] || MISSING="$NATIVE_GGUF"
  else
    [ -f "$NATIVE_GGUF" ] || MISSING="$NATIVE_GGUF"
  fi
  if [ -n "$MISSING" ]; then
    echo ""
    echo "install.sh: Model weights were not found under $MODEL_DIR (missing: $MISSING)."
    echo "  Fetch them with:"
    print_fetch_plan
    echo "  (Or point --pack / --gguf / --tokenizer in $CONFIG_PATH at existing files.)"
  fi
fi

# ------------------------------------------------------------------ optional systemd user unit
if [ "$INSTALL_SERVICE" -eq 1 ]; then
  UNIT_DIR="$HOME/.config/systemd/user"
  UNIT_FILE="$UNIT_DIR/hydragen.service"
  mkdir -p "$UNIT_DIR"
  render_service_unit > "$UNIT_FILE"
  echo "install.sh: Wrote systemd user unit -> $UNIT_FILE"
  # An install from before v0.3.4 also left systemd's alias of this unit next to it.  This release
  # writes no Alias= line, so the old alias goes with it; update.sh --reconfigure clears the same
  # leftover, plus the Alias= line in the unit, on a tree installed earlier.
  if [ -L "$UNIT_DIR/strata.service" ]; then
    rm -f "$UNIT_DIR/strata.service"
    echo "install.sh: Removed the stale systemd alias $UNIT_DIR/strata.service (this unit carries no Alias= line)"
  fi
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

# ------------------------------------------------------------------ advisory host-environment doctor & tuneup offer
if [ -x "$REPO_DIR/.venv/bin/python" ] && [ -f "$REPO_DIR/engine/tools/configure.py" ]; then
  echo ""
  echo "install.sh: Running advisory host environment check ..."
  DOC_JSON="$("$REPO_DIR/.venv/bin/python" "$REPO_DIR/engine/tools/configure.py" --check-env --config "$CONFIG_PATH" || true)"
  WARN_COUNT=0
  if [ -n "$DOC_JSON" ]; then
    WARN_COUNT="$("$REPO_DIR/.venv/bin/python" -c 'import json,sys; print(int((json.loads(sys.argv[1]) or {}).get("warning_count", 0)))' "$DOC_JSON" 2>/dev/null || echo 0)"
  fi
  if [ "${WARN_COUNT:-0}" -gt 0 ] 2>/dev/null; then
    TUNEUP_EXTRA=()
    [ -n "$PROFILE" ] && TUNEUP_EXTRA+=(--profile "$PROFILE")
    [ -n "$OS_TUNEUP" ] && TUNEUP_EXTRA+=(--os-tuneup "$OS_TUNEUP")
    if [ "$TUNEUP_FLAG" = "no" ]; then
      echo "Tip: run ./tuneup.sh to apply recommended host tuning."
    elif [ "$TUNEUP_FLAG" = "yes" ]; then
      if [ -x "$REPO_DIR/tuneup.sh" ]; then
        "$REPO_DIR/tuneup.sh" --config "$CONFIG_PATH" --yes ${TUNEUP_EXTRA[@]+"${TUNEUP_EXTRA[@]}"}
      fi
    elif ([ -t 0 ] && [ -t 1 ]) || [ "${HYDRAGEN_ASSUME_TTY:-0}" = "1" ]; then
      printf "Untuned host settings detected. Run ./tuneup.sh now for optimal MoE performance? [Y/n] "
      REPLY=""
      read -r REPLY || true
      case "$REPLY" in
        ""|[Yy]|[Yy][Ee][Ss])
          if [ -x "$REPO_DIR/tuneup.sh" ]; then
            "$REPO_DIR/tuneup.sh" --config "$CONFIG_PATH" ${TUNEUP_EXTRA[@]+"${TUNEUP_EXTRA[@]}"}
          fi
          ;;
        *)
          echo "Tip: run ./tuneup.sh to apply recommended host tuning."
          ;;
      esac
    elif [ "$OS_TUNEUP" = "print" ] && [ -x "$REPO_DIR/tuneup.sh" ]; then
      "$REPO_DIR/tuneup.sh" --config "$CONFIG_PATH" --os-only --os-tuneup print
    else
      echo "Tip: run ./tuneup.sh to apply recommended host tuning."
    fi
  fi
fi
