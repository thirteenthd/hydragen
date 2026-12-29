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
#   ./update.sh --tag v0.3.6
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
TUNEUP_FLAG=""
PROFILE=""
OS_TUNEUP=""
SKIP_FETCH=0
RECONFIGURE=0
BUILD_FROM_SOURCE=0
PREBUILT_URL="${HYDRAGEN_RELEASE_BASE_URL:-${HYDRAGEN_PREBUILT_URL:-}}"
CONFIG_PATH=""
MODEL_ARG=""
GGUF_ARG=""
EXPERT_PROFILE_ARG=""
MODEL_DIR_ARG=""
GPU_ARG=""
MMPROJ_ARG=""
VISION_ARG=""

usage() {
  cat <<'EOF'
HydraGen in-place updater (Linux)

Options:
  --main              Update to origin/main instead of latest v* release tag
  --tag vX.Y.Z        Update to a specific release tag (default: newest v* tag)
  --build-from-source Skip prebuilt release download and compile from source
  --prebuilt-url URL  Base URL containing prebuilt asset and SHA256SUMS.txt (supports file://;
                      also honors HYDRAGEN_RELEASE_BASE_URL / HYDRAGEN_PREBUILT_URL)
  --reconfigure       Re-run engine/tools/configure.py against the installed tree (no rebuild);
                      also clears a pre-v0.3.4 systemd alias (Alias=strata.service, strata.service)
  --config PATH       Config JSON path for --reconfigure (default: <repo>/hydragen.json)
  --model SLUG        Optional model id override for --reconfigure (switches model and args)
  --gguf PATH         Optional GGUF path override for --reconfigure
  --expert-profile P  Optional STRP profile path for --reconfigure (validated)
  --model-dir DIR     Optional model dir override for --reconfigure --model
  --gpu INDEX         Optional GPU index override for --reconfigure
  --mmproj PATH       Optional vision projector (mmproj) GGUF for --reconfigure; omit it and
                      configure.py searches the model GGUF directory for an unambiguous *mmproj*.gguf
  --vision MODE       auto | cpu | gpu | off for --reconfigure (default: auto - the encoder runs on
                      the CPU on every VRAM tier, "gpu": false; only gpu asks it for VRAM; off removes
                      the config's vision block and the encoder build)
  --force-rebuild     Rebuild hydragen_serve even if HEAD already matches target
  --no-restart        Do not restart hydragen.service after building/reconfiguring
  --dry-run           Print resolved target, prebuilt/build plan, and restart plan without mutating disk
  --tuneup            Automatically run ./tuneup.sh --yes when host warnings are detected
  --no-tuneup         Skip interactive ./tuneup.sh offer (print 1-line tip instead)
  --profile LEVEL     Structural profile: high-precision|precision|balanced|high-speed|speed
  --os-tuneup MODE    OS kernel tuning mode: auto|print|skip
  -h, --help          Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --main) USE_MAIN=1; shift ;;
    --tag) TARGET_TAG="${2:?--tag requires a tag name}"; shift 2 ;;
    --build-from-source) BUILD_FROM_SOURCE=1; shift ;;
    --prebuilt-url) PREBUILT_URL="${2:?--prebuilt-url requires a URL}"; shift 2 ;;
    --reconfigure) RECONFIGURE=1; shift ;;
    --config) CONFIG_PATH="${2:?--config requires a file path}"; shift 2 ;;
    --model) MODEL_ARG="${2:?--model requires a preset slug}"; shift 2 ;;
    --gguf) GGUF_ARG="${2:?--gguf requires a GGUF path}"; shift 2 ;;
    --expert-profile) EXPERT_PROFILE_ARG="${2:?--expert-profile requires a path}"; shift 2 ;;
    --model-dir) MODEL_DIR_ARG="${2:?--model-dir requires a directory}"; shift 2 ;;
    --gpu) GPU_ARG="${2:?--gpu requires an integer index}"; shift 2 ;;
    --mmproj) MMPROJ_ARG="${2:?--mmproj requires a mmproj GGUF path}"; shift 2 ;;
    --vision) VISION_ARG="${2:?--vision requires auto|cpu|gpu|off}"; shift 2 ;;
    --force-rebuild) FORCE_REBUILD=1; shift ;;
    --no-restart) NO_RESTART=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --tuneup) TUNEUP_FLAG="yes"; shift ;;
    --no-tuneup) TUNEUP_FLAG="no"; shift ;;
    --profile) PROFILE="${2:?--profile requires high-precision|precision|balanced|high-speed|speed}"; shift 2 ;;
    --os-tuneup) OS_TUNEUP="${2:?--os-tuneup requires auto|print|skip}"; shift 2 ;;
    --skip-fetch) SKIP_FETCH=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "update.sh: unknown argument: $1 (try --help)" >&2; exit 2 ;;
  esac
done

# --vision is forwarded to configure.py, which owns the posture; validating it here keeps a typo from
# reaching Python as an argparse error mid-update.
case "$VISION_ARG" in
  ""|auto|cpu|gpu|off) ;;
  *) echo "update.sh: --vision requires auto|cpu|gpu|off" >&2; exit 2 ;;
esac
case "$PROFILE" in
  ""|high-precision|precision|balanced|high-speed|speed) ;;
  *) echo "update.sh: --profile requires high-precision|precision|balanced|high-speed|speed" >&2; exit 2 ;;
esac
case "$OS_TUNEUP" in
  ""|auto|print|skip) ;;
  *) echo "update.sh: --os-tuneup requires auto|print|skip" >&2; exit 2 ;;
esac

[ -n "$CONFIG_PATH" ] || CONFIG_PATH="$REPO_DIR/hydragen.json"
case "$CONFIG_PATH" in /*|[A-Za-z]:/*|[A-Za-z]:\\*) ;; *) CONFIG_PATH="$REPO_DIR/$CONFIG_PATH" ;; esac

if [ "$USE_MAIN" -eq 1 ] && [ -n "$TARGET_TAG" ]; then
  echo "update.sh: --main and --tag are mutually exclusive" >&2
  exit 2
fi

# ------------------------------------------------------------------ stale systemd alias (v0.3.4 C4.3)
# A unit written by an install.sh from before v0.3.4 carried "Alias=strata.service", and systemd saved
# that as ~/.config/systemd/user/strata.service pointing at hydragen.service, so the server answered to
# the old product name as well.  The unit this release renders carries no alias (the server reports
# "service": "hydragen" now), but a tree installed earlier still has the line in its unit file and the
# symlink beside it.  This clears both, and only both: it never writes a unit, never starts or stops a
# service, and never touches a unit file that is not HydraGen's own or a symlink that does not target
# hydragen.service.  With nothing stale it changes nothing, and --dry-run changes nothing either.
clear_stale_strata_alias() {
  UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
  [ -d "$UNIT_DIR" ] || return 0
  stale=0
  unit="$UNIT_DIR/hydragen.service"
  if [ -f "$unit" ] && grep -qE '^[[:space:]]*Alias=strata\.service[[:space:]]*$' "$unit"; then
    if [ "$DRY_RUN" -eq 1 ]; then
      echo "update.sh: dry run: would drop the stale Alias=strata.service line from $unit"
    else
      grep -vE '^[[:space:]]*Alias=strata\.service[[:space:]]*$' "$unit" > "$unit.v034-tmp" \
        && mv "$unit.v034-tmp" "$unit" \
        && { echo "update.sh: dropped the stale Alias=strata.service line from $unit"; stale=1; }
    fi
  fi
  alias_link="$UNIT_DIR/strata.service"
  if [ -L "$alias_link" ]; then
    case "$(readlink -f "$alias_link" 2>/dev/null || readlink "$alias_link" 2>/dev/null || echo "")" in
      */hydragen.service|hydragen.service)
        if [ "$DRY_RUN" -eq 1 ]; then
          echo "update.sh: dry run: would remove $alias_link (an older install's alias of hydragen.service)"
        else
          rm -f "$alias_link" \
            && { echo "update.sh: removed $alias_link (an older install's alias of hydragen.service)"; stale=1; }
        fi
        ;;
      *) echo "update.sh: $alias_link points somewhere else; left alone" >&2 ;;
    esac
  fi
  [ "$stale" -eq 1 ] || return 0
  if command -v systemctl >/dev/null 2>&1; then
    systemctl --user daemon-reload        # systemd re-reads the units, so the alias leaves its view too
  fi
}

# ------------------------------------------------------------------ advisory host-environment doctor & tuneup offer
run_env_doctor_advisory() {
  [ "$DRY_RUN" -eq 0 ] || return 0
  [ -z "${HG_UPDATER_REEXEC:-}" ] || return 0
  local pybin="$1"
  local cfg_arg="$CONFIG_PATH"
  [ -x "$pybin" ] || return 0
  [ -f "$REPO_DIR/engine/tools/configure.py" ] || return 0
  if command -v cygpath >/dev/null 2>&1; then
    case "$pybin" in
      *.exe|*.EXE) cfg_arg="$(cygpath -m "$CONFIG_PATH")" ;;
    esac
  fi
  echo "update.sh: Running advisory host environment check ..."
  local doc_json warn_count reply
  doc_json="$("$pybin" "$REPO_DIR/engine/tools/configure.py" --check-env --config "$cfg_arg" || true)"
  warn_count=0
  if [ -n "$doc_json" ]; then
    warn_count="$("$pybin" -c 'import json,sys; print(int((json.loads(sys.argv[1]) or {}).get("warning_count", 0)))' "$doc_json" 2>/dev/null || echo 0)"
  fi
  if [ "${warn_count:-0}" -gt 0 ] 2>/dev/null; then
    local tuneup_extra=()
    [ -n "$PROFILE" ] && tuneup_extra+=(--profile "$PROFILE")
    [ -n "$OS_TUNEUP" ] && tuneup_extra+=(--os-tuneup "$OS_TUNEUP")
    if [ "$TUNEUP_FLAG" = "no" ]; then
      echo "Tip: run ./tuneup.sh to apply recommended host tuning."
    elif [ "$TUNEUP_FLAG" = "yes" ]; then
      if [ -x "$REPO_DIR/tuneup.sh" ]; then
        "$REPO_DIR/tuneup.sh" --config "$CONFIG_PATH" --yes ${tuneup_extra[@]+"${tuneup_extra[@]}"}
      fi
    elif ([ -t 0 ] && [ -t 1 ]) || [ "${HYDRAGEN_ASSUME_TTY:-0}" = "1" ]; then
      printf "Untuned host settings detected. Run ./tuneup.sh now for optimal MoE performance? [Y/n] "
      reply=""
      read -r reply || true
      case "$reply" in
        ""|[Yy]|[Yy][Ee][Ss])
          if [ -x "$REPO_DIR/tuneup.sh" ]; then
            "$REPO_DIR/tuneup.sh" --config "$CONFIG_PATH" ${tuneup_extra[@]+"${tuneup_extra[@]}"}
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
}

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
  [ -n "$EXPERT_PROFILE_ARG" ] && CFG_CMD+=(--expert-profile "$EXPERT_PROFILE_ARG")
  [ -n "$MODEL_DIR_ARG" ] && CFG_CMD+=(--model-dir "$MODEL_DIR_ARG")
  [ -n "$GPU_ARG" ] && CFG_CMD+=(--gpu "$GPU_ARG")
  [ -n "$MMPROJ_ARG" ] && CFG_CMD+=(--mmproj "$MMPROJ_ARG")
  [ -n "$VISION_ARG" ] && CFG_CMD+=(--vision "$VISION_ARG")
  [ -n "$PROFILE" ] && [ "$DRY_RUN" -eq 0 ] && CFG_CMD+=(--profile "$PROFILE")
  [ "$DRY_RUN" -eq 1 ] && CFG_CMD+=(--dry-run)
  echo "update.sh: Reconfiguring $CONFIG_PATH (no rebuild) ..."
  "${CFG_CMD[@]}"
  clear_stale_strata_alias              # C4.3: an installed unit may still carry the pre-v0.3.4 alias
  if [ "$DRY_RUN" -eq 0 ] && [ "$NO_RESTART" -eq 0 ] && \
     command -v systemctl >/dev/null 2>&1 && systemctl --user is-active --quiet hydragen.service 2>/dev/null; then
    echo "update.sh: Restarting hydragen.service to apply updated config ..."
    systemctl --user restart hydragen.service
  fi
  echo "update.sh: Reconfigure complete."
  run_env_doctor_advisory "$CFG_PY"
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
PREBUILT_ASSET="hydragen-linux-cuda-x86_64.tar.gz"
EFFECTIVE_PREBUILT_URL="$PREBUILT_URL"
if [ -z "$EFFECTIVE_PREBUILT_URL" ] && [ "$TARGET_KIND" = "tag" ]; then
  EFFECTIVE_PREBUILT_URL="https://github.com/thirteenthd/hydragen/releases/download/${TARGET_REF}"
fi
EFFECTIVE_PREBUILT_URL="${EFFECTIVE_PREBUILT_URL%/}"

try_update_prebuilt() {
  local pybin="$1"
  local tmpdir archive manifest expected actual stage prev floor_val glibc_msg
  if [ "$TARGET_KIND" != "tag" ]; then
    echo "update.sh: target kind is '$TARGET_KIND'; using source build."
    return 1
  fi
  if [ "$BUILD_FROM_SOURCE" -eq 1 ]; then
    echo "update.sh: --build-from-source set; skipping prebuilt release download."
    return 1
  fi
  tmpdir="$(mktemp -d 2>/dev/null || mktemp -d -t hydragen-update-prebuilt)"
  archive="$tmpdir/$PREBUILT_ASSET"
  manifest="$tmpdir/SHA256SUMS.txt"
  echo "update.sh: Checking prebuilt release asset: ${EFFECTIVE_PREBUILT_URL}/${PREBUILT_ASSET} -> ${BUILD_DIR}"
  if ! "$pybin" - "$EFFECTIVE_PREBUILT_URL" "$PREBUILT_ASSET" "$archive" "$manifest" <<'PYEOF'
import sys, urllib.request, urllib.error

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
    print(f"update.sh: prebuilt asset unavailable ({exc}); falling back to source build.", file=sys.stderr)
    sys.exit(1)

try:
    urllib.request.urlretrieve(f"{base}/SHA256SUMS.txt", manifest_path)
except (urllib.error.URLError, OSError) as exc:
    if not _is_not_found(exc):
        print(f"update.sh: SHA256SUMS.txt download failed ({exc}); falling back to source build.", file=sys.stderr)
        sys.exit(1)
    try:
        urllib.request.urlretrieve(f"{base}/SHA256SUMS", manifest_path)
    except (urllib.error.URLError, OSError) as exc2:
        print(f"update.sh: neither SHA256SUMS.txt nor SHA256SUMS available ({exc2}); falling back to source build.", file=sys.stderr)
        sys.exit(1)
PYEOF
  then
    rm -rf "$tmpdir"
    return 1
  fi

  expected="$(awk -v name="$PREBUILT_ASSET" '{f=$2; sub(/^\*/, "", f); if (f == name || f ~ ("/" name "$")) {print tolower($1); exit}}' "$manifest" 2>/dev/null || true)"
  if [ -z "$expected" ]; then
    echo "update.sh: checksum manifest missing entry for $PREBUILT_ASSET; falling back to source build." >&2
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
    echo "update.sh: SHA-256 mismatch for $PREBUILT_ASSET (expected $expected, got $actual); falling back to source build." >&2
    rm -rf "$tmpdir"
    return 1
  fi

  mkdir -p "$tmpdir/extract"
  if ! tar -xzf "$archive" -C "$tmpdir/extract"; then
    echo "update.sh: failed to extract $PREBUILT_ASSET; falling back to source build." >&2
    rm -rf "$tmpdir"
    return 1
  fi

  stage="${BUILD_DIR}.new"
  rm -rf "$stage"
  mkdir -p "$stage"
  "$pybin" - "$tmpdir/extract" "$stage" <<'PYEOF'
import shutil, sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
entries = [p for p in src.iterdir()]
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
    echo "update.sh: prebuilt archive did not contain hydragen_serve; falling back to source build." >&2
    rm -rf "$stage"
    return 1
  fi
  chmod +x "$stage/hydragen_serve"

  if [ -f "$stage/GLIBC_FLOOR" ] && { [ "$(uname -s)" = "Linux" ] || [ -n "${HYDRAGEN_DETECT_GLIBC_VERSION:-}" ]; }; then
    floor_val="$(tr -d '[:space:]' < "$stage/GLIBC_FLOOR")"
    if ! glibc_msg="$("$pybin" engine/tools/configure.py --check-glibc-floor "$floor_val" 2>&1)"; then
      echo "update.sh: $glibc_msg; falling back to source build." >&2
      rm -rf "$stage"
      return 1
    fi
    echo "update.sh: $glibc_msg"
  fi

  prev="${BUILD_DIR}.prev"
  rm -rf "$prev"
  if [ -d "$BUILD_DIR" ]; then
    mv "$BUILD_DIR" "$prev"
  fi
  if ! mv "$stage" "$BUILD_DIR"; then
    [ -d "$prev" ] && mv "$prev" "$BUILD_DIR"
    rm -rf "$stage"
    echo "update.sh: failed to swap prebuilt binary into $BUILD_DIR; falling back to source build." >&2
    return 1
  fi
  rm -rf "$prev"
  echo "update.sh: Installed verified prebuilt binary -> $BIN"
  return 0
}

# ------------------------------------------------------------------ stale systemd alias, before any exit
# C4.3 banked polish: this scrub used to sit only AFTER the up-to-date short-circuit below (at the
# --reconfigure, dry-run and post-build calls), so the common case - a no-op upgrade - printed "already
# up to date" and left a pre-v0.3.4 Alias=strata.service line and its symlink in place.  It now runs on
# every path that gets this far, including the short-circuit and the dry run; the --reconfigure path has
# its own call because it exits before reaching here.
clear_stale_strata_alias              # C4.3: scrub before the short-circuit, not only after it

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

# ------------------------------------------------------------------ strata-vision (picture encoder) build
# v0.3.5 Lane 4: a config's "vision" block names strata-vision beside hydragen_serve, so a tree built
# from source has to produce the encoder too.  engine/tools/vision is its own CMake project; it is
# configured with the CUDA architecture this build already carries and the portable (AVX2 baseline)
# default, and its bin/strata-vision is copied beside the engine binary.  A failure here is reported and
# is not fatal: the engine serves text without an encoder, and configure.py writes the vision block only
# when the encoder is actually present beside the binary.
build_strata_vision() {
  local vision_src="$REPO_DIR/engine/tools/vision"
  local vision_build="$REPO_DIR/build-vision"
  if [ "$VISION_ARG" = "off" ]; then
    echo "update.sh: --vision off: not building strata-vision."
    return 0
  fi
  if [ ! -f "$vision_src/CMakeLists.txt" ]; then
    echo "update.sh: no engine/tools/vision in this tree; the encoder is not built." >&2
    return 0
  fi
  echo "update.sh: Configuring and building strata-vision (CUDA arch=$ARCH) ..."
  if ! "$REPO_DIR/.venv/bin/cmake" -S "$vision_src" -B "$vision_build" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_VISION_CUDA=ON \
      -DSTRATA_PORTABLE=ON \
      "-DCMAKE_CUDA_ARCHITECTURES=$ARCH" \
      "-DCMAKE_CUDA_COMPILER=$NVCC_PATH" \
      "-DCMAKE_MAKE_PROGRAM=$REPO_DIR/.venv/bin/ninja"; then
    echo "update.sh: strata-vision configure failed; the engine serves text without the encoder." >&2
    return 0
  fi
  if ! "$REPO_DIR/.venv/bin/cmake" --build "$vision_build" --target strata-vision -j "$(nproc 2>/dev/null || echo 4)"; then
    echo "update.sh: strata-vision build failed; the engine serves text without the encoder." >&2
    return 0
  fi
  if [ -f "$vision_build/bin/strata-vision" ]; then
    cp -f "$vision_build/bin/strata-vision" "$BUILD_DIR/strata-vision"
    chmod +x "$BUILD_DIR/strata-vision"
    echo "update.sh: Built $BUILD_DIR/strata-vision."
  else
    echo "update.sh: strata-vision built but $vision_build/bin/strata-vision is missing." >&2
  fi
  return 0
}

# ------------------------------------------------------------------ dry-run exit
if [ "$DRY_RUN" -eq 1 ]; then
  echo "=== DRY RUN (no git checkout, no build, no service restart) ==="
  echo "Current HEAD: $CUR_SHA"
  echo "Target ref:   $TARGET_REF ($SHORT_SHA, kind=$TARGET_KIND)"
  if [ "$TARGET_KIND" = "tag" ] && [ "$BUILD_FROM_SOURCE" -eq 0 ]; then
    echo "Prebuilt release check:"
    echo "  tag=$TARGET_REF asset=$PREBUILT_ASSET"
    echo "  dest=$BUILD_DIR"
    echo "  url=${EFFECTIVE_PREBUILT_URL}/${PREBUILT_ASSET}"
    echo "  manifest=${EFFECTIVE_PREBUILT_URL}/SHA256SUMS.txt (fallback: SHA256SUMS on 404)"
    echo "  fallback=source build (if download, SHA-256 verification, GLIBC_FLOOR, or extraction fails)"
  else
    echo "Prebuilt release check: skipped (kind=$TARGET_KIND, build_from_source=$BUILD_FROM_SOURCE)"
  fi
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

# C4.3 banked polish: the checkout above just replaced update.sh with the target release's own copy.
# Remember that HEAD advanced, so the end of this run can hand the rest of the hygiene to that copy.
NEW_SHA="$(git rev-parse HEAD)"
if [ "$NEW_SHA" != "$CUR_SHA" ]; then
  HEAD_ADVANCED=1
else
  HEAD_ADVANCED=0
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
  -r "$REPO_DIR/engine/requirements-monitor.txt"

# ------------------------------------------------------------------ prebuilt-first (tag) or source build BEFORE service restart
if ! try_update_prebuilt "$REPO_DIR/.venv/bin/python"; then
  "$REPO_DIR/.venv/bin/python" -m pip -q install -r "$REPO_DIR/engine/requirements-build.txt"
  if [ ! -f "$CACHE_FILE" ] || [ -z "$CACHED_T" ] || [ "$FORCE_REBUILD" -eq 1 ]; then
    [ -n "$CUDA" ] || { echo "update.sh: no nvcc found; set CUDA_HOME or install CUDA toolkit" >&2; exit 1; }
    "${CMAKE_CONFIGURE_CMD[@]}"
  fi
  "${CMAKE_BUILD_CMD[@]}"
  [ -x "$BIN" ] || { echo "update.sh: build completed but $BIN is missing" >&2; exit 1; }
  echo "update.sh: Built $BIN successfully."
  build_strata_vision
fi

# C4.3 banked polish: HEAD just advanced, so the script that got here is the previous release's copy of
# update.sh.  Re-run the checked-out copy exactly once: its alias scrub now sits before its up-to-date
# short-circuit, so this pass does the post-checkout unit hygiene against the new script and returns
# without a second build and without a second --reconfigure.  HG_UPDATER_REEXEC=1 is what keeps it to one
# pass; --skip-fetch and --no-restart keep it from fetching again or restarting the service this run is
# about to restart and health-gate below.
if [ "$HEAD_ADVANCED" -eq 1 ] && [ -z "${HG_UPDATER_REEXEC:-}" ] && [ -x "$REPO_DIR/update.sh" ]; then
  echo "update.sh: Re-running the checked-out update.sh once for post-checkout unit hygiene ..."
  HG_UPDATER_REEXEC=1 "$REPO_DIR/update.sh" --skip-fetch --no-restart --no-tuneup || \
    echo "update.sh: the hygiene pass reported a problem; the upgrade result stands." >&2
fi

if [ -n "$PROFILE" ] && [ -f "$CONFIG_PATH" ] && [ -x "$REPO_DIR/.venv/bin/python" ] && [ -f "$REPO_DIR/engine/tools/configure.py" ]; then
  CFG_PROF_ARG="$CONFIG_PATH"
  if command -v cygpath >/dev/null 2>&1; then
    case "$REPO_DIR/.venv/bin/python" in
      *.exe|*.EXE) CFG_PROF_ARG="$(cygpath -m "$CONFIG_PATH")" ;;
    esac
  fi
  echo "update.sh: Applying structural profile '$PROFILE' to $CONFIG_PATH ..."
  "$REPO_DIR/.venv/bin/python" "$REPO_DIR/engine/tools/configure.py" --config "$CFG_PROF_ARG" --profile "$PROFILE"
fi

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
      run_env_doctor_advisory "$REPO_DIR/.venv/bin/python"
      exit 0
    fi
    sleep 2
  done
  echo "update.sh: timed out waiting for http://127.0.0.1:${PORT}/health loaded=true (check: journalctl --user -u hydragen.service -n 50)" >&2
  exit 1
fi

echo "update.sh: Update complete at $TARGET_REF ($SHORT_SHA)."
run_env_doctor_advisory "$REPO_DIR/.venv/bin/python"
}

main "$@"; exit $?
