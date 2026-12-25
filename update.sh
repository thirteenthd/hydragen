#!/usr/bin/env bash
# HydraGen in-place updater (Linux, NVIDIA CUDA).
#
# Updates the checkout to the latest semantic release tag (v*) by default (or --main / --tag),
# updates .venv requirements, builds build-release/hydragen_serve BEFORE restarting any live
# systemd user service (hydragen.service), and waits for /health {"loaded": true}.
#
# Untracked local files (hydragen.json, build-release/, .venv/, park-disk/, logs/, models/)
# are never overwritten or deleted.
#
# Usage:
#   ./update.sh
#   ./update.sh --tag v0.3.3
#   ./update.sh --main --no-restart
#   ./update.sh --reconfigure
#   ./update.sh --dry-run
set -euo pipefail

main() {
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

USE_MAIN=0
TARGET_TAG=""
FORCE_REBUILD=0
NO_RESTART=0
DRY_RUN=0
SKIP_FETCH=0
RECONFIGURE=0
CONFIG_PATH=""
MODEL_ARG=""
GGUF_ARG=""

usage() {
  cat <<'EOF'
HydraGen in-place updater (Linux)

Options:
  --main              Update to origin/main instead of latest v* release tag
  --tag vX.Y.Z        Update to a specific release tag (default: newest v* tag)
  --reconfigure       Re-run engine/tools/configure.py against the installed tree (no rebuild)
  --config PATH       Config JSON path for --reconfigure (default: <repo>/hydragen.json)
  --model SLUG        Optional model id override for --reconfigure
  --gguf PATH         Optional GGUF path override for --reconfigure
  --force-rebuild     Rebuild hydragen_serve even if HEAD already matches target
  --no-restart        Do not restart hydragen.service after building/reconfiguring
  --dry-run           Print resolved target, build plan, and restart plan without mutating disk
  -h, --help          Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --main) USE_MAIN=1; shift ;;
    --tag) TARGET_TAG="${2:?--tag requires a tag name}"; shift 2 ;;
    --reconfigure) RECONFIGURE=1; shift ;;
    --config) CONFIG_PATH="${2:?--config requires a file path}"; shift 2 ;;
    --model) MODEL_ARG="${2:?--model requires a preset slug}"; shift 2 ;;
    --gguf) GGUF_ARG="${2:?--gguf requires a GGUF path}"; shift 2 ;;
    --force-rebuild) FORCE_REBUILD=1; shift ;;
    --no-restart) NO_RESTART=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --skip-fetch) SKIP_FETCH=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "update.sh: unknown argument: $1 (try --help)" >&2; exit 2 ;;
  esac
done

[ -n "$CONFIG_PATH" ] || CONFIG_PATH="$REPO_DIR/hydragen.json"
case "$CONFIG_PATH" in /*|[A-Za-z]:/*|[A-Za-z]:\\*) ;; *) CONFIG_PATH="$REPO_DIR/$CONFIG_PATH" ;; esac

if [ "$USE_MAIN" -eq 1 ] && [ -n "$TARGET_TAG" ]; then
  echo "update.sh: --main and --tag are mutually exclusive" >&2
  exit 2
fi

# ------------------------------------------------------------------ --reconfigure (no rebuild)
if [ "$RECONFIGURE" -eq 1 ]; then
  CFG_PY=""
  if [ -x "$REPO_DIR/.venv/bin/python" ]; then
    CFG_PY="$REPO_DIR/.venv/bin/python"
  else
    for c in python3 python; do
      if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys' >/dev/null 2>&1; then
        CFG_PY="$c"; break
      fi
    done
  fi
  [ -n "$CFG_PY" ] || { echo "update.sh: python3 not found; cannot run engine/tools/configure.py" >&2; exit 1; }
  CFG_SCRIPT="engine/tools/configure.py"
  CFG_CONFIG_ARG="$CONFIG_PATH"
  if command -v cygpath >/dev/null 2>&1; then
    case "$CFG_PY" in
      *.exe|*.EXE) CFG_CONFIG_ARG="$(cygpath -m "$CONFIG_PATH")" ;;
    esac
  fi
  CFG_CMD=("$CFG_PY" "$CFG_SCRIPT" --config "$CFG_CONFIG_ARG")
  [ -n "$MODEL_ARG" ] && CFG_CMD+=(--model "$MODEL_ARG")
  [ -n "$GGUF_ARG" ] && CFG_CMD+=(--gguf "$GGUF_ARG")
  [ "$DRY_RUN" -eq 1 ] && CFG_CMD+=(--dry-run)
  echo "update.sh: Reconfiguring $CONFIG_PATH (no rebuild) ..."
  "${CFG_CMD[@]}"
  if [ "$DRY_RUN" -eq 0 ] && [ "$NO_RESTART" -eq 0 ] && \
     command -v systemctl >/dev/null 2>&1 && systemctl --user is-active --quiet hydragen.service 2>/dev/null; then
    echo "update.sh: Restarting hydragen.service to apply updated config ..."
    systemctl --user restart hydragen.service
  fi
  echo "update.sh: Reconfigure complete."
  exit 0
fi

# ------------------------------------------------------------------ safety: dirty tracked files
DIRTY="$(git status --porcelain --untracked-files=no)"
if [ -n "$DIRTY" ]; then
  echo "update.sh: tracked files have uncommitted changes; refusing to update:" >&2
  printf '%s\n' "$DIRTY" >&2
  exit 1
fi

# ------------------------------------------------------------------ fetch & resolve target
if [ "$SKIP_FETCH" -eq 0 ] && [ "${HYDRAGEN_UPDATE_SKIP_FETCH:-0}" != "1" ]; then
  if [ "$DRY_RUN" -eq 1 ]; then
    git fetch origin --tags --prune >/dev/null 2>&1 || true
  else
    git fetch origin --tags --prune
  fi
fi

TARGET_REF=""
TARGET_KIND="tag"
if [ "$USE_MAIN" -eq 1 ]; then
  TARGET_REF="origin/main"
  TARGET_KIND="main"
elif [ -n "$TARGET_TAG" ]; then
  TARGET_REF="$TARGET_TAG"
  TARGET_KIND="tag"
else
  LATEST_TAG="$(git tag -l 'v*' --sort=-v:refname | head -n 1 || true)"
  if [ -n "$LATEST_TAG" ]; then
    TARGET_REF="$LATEST_TAG"
    TARGET_KIND="tag"
  else
    TARGET_REF="origin/main"
    TARGET_KIND="main"
  fi
fi

if ! TARGET_SHA="$(git rev-parse --verify "${TARGET_REF}^{commit}" 2>/dev/null)"; then
  echo "update.sh: target ref '$TARGET_REF' could not be resolved" >&2
  exit 1
fi
CUR_SHA="$(git rev-parse HEAD)"
SHORT_SHA="$(git rev-parse --short "$TARGET_SHA")"
BUILD_DIR="$REPO_DIR/build-release"
BIN="$BUILD_DIR/hydragen_serve"

# ------------------------------------------------------------------ up-to-date short-circuit
if [ "$CUR_SHA" = "$TARGET_SHA" ] && [ -x "$BIN" ] && [ "$FORCE_REBUILD" -eq 0 ]; then
  echo "HydraGen is already up to date at $TARGET_REF ($SHORT_SHA)"
  exit 0
fi

# ------------------------------------------------------------------ preserve CMake settings
CACHE_FILE="$BUILD_DIR/CMakeCache.txt"
ARCH=""
WINDOW_MAX_T="16"
CACHED_T=""
if [ -f "$CACHE_FILE" ]; then
  ARCH="$(awk -F= '/^CMAKE_CUDA_ARCHITECTURES:[^=]*=/{print $2; exit}' "$CACHE_FILE" || true)"
  CACHED_T="$(awk -F= '/^STRATA_WINDOW_MAX_T:[^=]*=/{print $2; exit}' "$CACHE_FILE" || true)"
  [ -n "$CACHED_T" ] && WINDOW_MAX_T="$CACHED_T"
fi
if [ -z "$ARCH" ]; then
  if [ -n "${HYDRAGEN_CUDA_ARCH:-}" ]; then
    ARCH="$HYDRAGEN_CUDA_ARCH"
  elif command -v nvidia-smi >/dev/null 2>&1; then
    CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || true)"
    case "$CC" in
      8.0) ARCH="80-real" ;;
      8.6) ARCH="86-real" ;;
      8.9) ARCH="89-real" ;;
      9.0) ARCH="90-real" ;;
      12.0) ARCH="120-real" ;;
      *) ARCH="86-real" ;;
    esac
  else
    ARCH="86-real"
  fi
fi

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

SVC_ACTIVE=0
if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active --quiet hydragen.service 2>/dev/null; then
  SVC_ACTIVE=1
fi

CMAKE_CONFIGURE_CMD=(
  "$REPO_DIR/.venv/bin/cmake" -S "$REPO_DIR/engine" -B "$BUILD_DIR" -G Ninja
  -DCMAKE_BUILD_TYPE=Release
  -DSTRATA_ENABLE_CUDA=ON
  -DHYDRAGEN_V2_KERNELS=ON
  "-DSTRATA_WINDOW_MAX_T=$WINDOW_MAX_T"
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
  echo "=== DRY RUN (no git checkout, no build, no service restart) ==="
  echo "Current HEAD: $CUR_SHA"
  echo "Target ref:   $TARGET_REF ($SHORT_SHA, kind=$TARGET_KIND)"
  echo "CMake flags:  STRATA_WINDOW_MAX_T=$WINDOW_MAX_T CMAKE_CUDA_ARCHITECTURES=$ARCH"
  echo "CMake configure:"
  printf '  %q' "${CMAKE_CONFIGURE_CMD[@]}"; echo
  echo "CMake build:"
  printf '  %q' "${CMAKE_BUILD_CMD[@]}"; echo
  echo "Service active: $SVC_ACTIVE (would_restart=$(( SVC_ACTIVE == 1 && NO_RESTART == 0 ? 1 : 0 )))"
  exit 0
fi

# ------------------------------------------------------------------ checkout target ref
echo "update.sh: Updating $CUR_SHA -> $TARGET_REF ($SHORT_SHA) ..."
if [ "$TARGET_KIND" = "main" ]; then
  CUR_BRANCH="$(git symbolic-ref --short -q HEAD || true)"
  if [ "$CUR_BRANCH" = "main" ]; then
    git merge --ff-only origin/main
  else
    git checkout -B main origin/main
  fi
else
  git checkout --detach "$TARGET_REF"
fi

# ------------------------------------------------------------------ .venv update
if [ ! -x "$REPO_DIR/.venv/bin/python" ]; then
  PY=""
  for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1 && \
       "$c" -c 'import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
      PY="$c"; break
    fi
  done
  [ -n "$PY" ] || { echo "update.sh: Python 3.10+ with venv+pip required" >&2; exit 1; }
  "$PY" -m venv "$REPO_DIR/.venv"
fi
"$REPO_DIR/.venv/bin/python" -m pip -q install \
  -r "$REPO_DIR/engine/requirements.txt" \
  -r "$REPO_DIR/engine/requirements-monitor.txt" \
  -r "$REPO_DIR/engine/requirements-build.txt"

# ------------------------------------------------------------------ build BEFORE service restart
if [ ! -f "$CACHE_FILE" ] || [ -z "$CACHED_T" ] || [ "$FORCE_REBUILD" -eq 1 ]; then
  [ -n "$CUDA" ] || { echo "update.sh: no nvcc found; set CUDA_HOME or install CUDA toolkit" >&2; exit 1; }
  "${CMAKE_CONFIGURE_CMD[@]}"
fi
"${CMAKE_BUILD_CMD[@]}"
[ -x "$BIN" ] || { echo "update.sh: build completed but $BIN is missing" >&2; exit 1; }
echo "update.sh: Built $BIN successfully."

# ------------------------------------------------------------------ atomic restart & /health gate
if [ "$SVC_ACTIVE" -eq 1 ] && [ "$NO_RESTART" -eq 0 ]; then
  PORT=8080
  if [ -f "$REPO_DIR/hydragen.json" ]; then
    PARSED_PORT="$("$REPO_DIR/.venv/bin/python" -c 'import json; d=json.load(open("hydragen.json")); print(int(d.get("port", 8080)))' 2>/dev/null || echo 8080)"
    [ -n "$PARSED_PORT" ] && PORT="$PARSED_PORT"
  fi
  echo "update.sh: Restarting hydragen.service and polling http://127.0.0.1:${PORT}/health ..."
  systemctl --user restart hydragen.service
  READY_ENGINE=""
  for _ in $(seq 1 60); do
    READY_ENGINE="$("$REPO_DIR/.venv/bin/python" - "$PORT" <<'PYEOF' 2>/dev/null || true
import json, sys, urllib.request
port = sys.argv[1]
with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
    if r.status == 200:
        d = json.loads(r.read())
        if d.get("loaded") is True:
            eng = d.get("engine") or d.get("version") or "unknown"
            mdl = d.get("model") or ""
            print(eng + ((" model=" + mdl) if mdl else ""))
PYEOF
)"
    if [ -n "$READY_ENGINE" ]; then
      echo "update.sh: hydragen.service is LIVE ($READY_ENGINE, port=$PORT)."
      exit 0
    fi
    sleep 2
  done
  echo "update.sh: timed out waiting for http://127.0.0.1:${PORT}/health loaded=true (check: journalctl --user -u hydragen.service -n 50)" >&2
  exit 1
fi

echo "update.sh: Update complete at $TARGET_REF ($SHORT_SHA)."
}

main "$@"; exit $?
