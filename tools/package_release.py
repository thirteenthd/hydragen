#!/usr/bin/env python3
"""HydraGen precompiled release packager (v0.3.3 Stage C, Worker 7b).

The contract is read from the landed installers (commit 8abd6b20: install.sh,
install.ps1, update.sh, update.ps1), not from any report:

- Asset names carry no version (the release tag in the URL carries it):
      hydragen-windows-cuda-x86_64.zip
      hydragen-linux-cuda-x86_64.tar.gz
- Checksum manifest: SHA256SUMS.txt, strict "<sha256>  <asset>" lines.
  install.sh/update.sh parse it with awk ($1 = hash, $2 = name, leading "*"
  stripped); install.ps1 matches ^([0-9a-fA-F]{64})\\s+\\*?(.+)$ on every line.
  A manifest line whose hash disagrees with the published asset, or a published
  asset with no line, fails the run.
- Layout is flat and consumable at build-release/: both installers copy root
  entries as-is (and flatten a nested bin/ + lib/), then require the binary at
  the staging root. Flat keeps every bundled library adjacent to the binary, so
  the Linux RUNPATH $ORIGIN:$ORIGIN/lib (two-entry form, never $ORIGIN/lib
  alone) and the Windows adjacent-DLL lookup resolve without any
  LD_LIBRARY_PATH wrapper.
- Provenance: BUILD_INFO.json inside every archive, carrying the agreed field
  set - version, git_commit, platform, cuda_version, cuda_architectures,
  window_max_t, glibc_floor - plus binary_md5 / binary_sha256 / cuda_libraries
  and, since v0.3.5, vision_binary_md5 / vision_binary_sha256.  A null pair means
  the encoder was deliberately left out (--no-vision-binary), and BUILD_INFO.json
  says so by those two fields being null.
- v0.3.5 (Lane 3 V4a): the CPU-default picture encoder ships in the same archive,
  flat at the root beside hydragen_serve(.exe), under the name strata-vision /
  strata-vision.exe.  That name is fixed by engine/strata_control/vision_reader.py
  (CPU_READER = "strata-vision") and by the serve vision suites: the packager never
  renames it and never adds an alias.  It is discovered from the build directory in
  this order - vision/bin/strata-vision(.exe), bin/strata-vision(.exe), then the
  build-directory root - and --vision-binary <path> overrides that search for a
  Stage 4 run whose encoder lives in another build folder.  The encoder is required:
  an archive with no encoder found fails the run (exit 3) with every searched path
  named, because serving pictures on the CPU is the point of v0.3.5.  A partial
  build is packaged deliberately, not by accident, with --no-vision-binary.
- Linux archives also carry GLIBC_FLOOR (the build host's glibc version;
  engine/tools/configure.py --check-glibc-floor compares it against the target
  host's getconf GNU_LIBC_VERSION and the installer falls back to a source
  build when the host is older). Windows archives carry no GLIBC_FLOOR file and
  null glibc_floor.
- Bundled libraries are CUDA runtime shared libraries only, derived from the
  binary's own import table (PE import directory / ELF DT_NEEDED), never from a
  guessed list. Never bundled: libc, libstdc++, libgcc, the NVIDIA driver
  (nvcuda.dll, nvml.dll, nvcudart*.dll, libcuda.so.1, libnvidia-*, ...), the
  Visual C runtime, or UCRT -
  the archive assumes the target machine already has the driver and the VC
  runtime; a missing driver has to fail loudly, not be papered over.

Honesty law: exactly the platforms whose binary exists in build-release/ and
whose own bytes prove the platform (PE machine / ELF class+machine) are claimed;
a platform with no built binary is printed as "not claimed" and emits no asset.

Pre-publish gate (every archive, before anything is publishable):
  1. re-open the archive; assert every expected member is present
  2. extract it; re-hash the binary; compare against BUILD_INFO.json and the
     on-disk build product
  3. SHA256SUMS.txt: every line re-proved against the file it names on disk
  4. self-containment, with no CUDA toolkit environment consulted, over every
      executable the archive carries - hydragen_serve(.exe) and, since v0.3.5,
      strata-vision(.exe):
     Windows - walk the extracted exe's PE import table (and every bundled
     DLL's): every import must be a documented host class (system / VC runtime
     / driver) or present next to the extracted binary; an unexplained import
     fails the run.
     Linux - readelf -d on the packaged binary must show a RUNPATH/RPATH entry
     containing the two-entry form $ORIGIN:$ORIGIN/lib (never $ORIGIN/lib alone),
     and ldd run from the archive directory with CUDA_PATH / CUDA_HOME /
     CUDA_TOOLKIT_ROOT_DIR / LD_LIBRARY_PATH / LD_PRELOAD / LD_RUN_PATH removed
     and CUDA directories stripped from PATH must resolve every library (no
     "not found" line).

Usage:
    python tools/package_release.py [--repo DIR] [--out DIR] [--cuda-toolkit DIR]
                                    [--vision-binary PATH | --no-vision-binary]

Exit codes:
    0  assets packaged, every archive passed the pre-publish gate
    2  no built binary found for any platform (nothing to package - say so plainly)
    3  the pre-publish gate failed (member missing, digest mismatch, manifest
       disagreement, unresolved import, missing $ORIGIN, ldd "not found", or
       no strata-vision encoder found in the build tree)
    4  environment error (no HYDRAGEN_VERSION, no git commit, no CUDA toolkit,
       unclassified import, no EULA text, readelf/ldd unavailable)

The release steps around this tool are documented in docs/RELEASE_WORKFLOW.md.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

MD5_RE = re.compile(r"[0-9a-f]{32}")
SHA256_RE = re.compile(r"[0-9a-f]{64}")
COMMIT_RE = re.compile(r"[0-9a-f]{12,40}")
MIN_BINARY_BYTES = 512          # a real executable; anything smaller is not a build product
VERSION_RE = re.compile(r'set\(HYDRAGEN_VERSION\s+"([0-9][0-9.]*)"\)')
GLIBC_TUPLE_RE = re.compile(r"(\d+(?:\.\d+)+)")     # same extraction as configure.py

# The canonical build output directory install.sh / install.ps1 / update.sh / update.ps1 use.
BUILD_DIR_NAME = "build-release"
BINARY_NAMES = ("hydragen_serve", "hydragen_serve.exe")

# v0.3.5 (Lane 3 V4a): the CPU-default picture encoder ships in the same archive, flat at
# the root beside the serve binary.  Its name is fixed by
# engine/strata_control/vision_reader.py (CPU_READER = "strata-vision",
# GPU_READER = "strata-vision-hip", SYCL_READER = "strata-vision-sycl") and by the
# engine/serve/test_vision_*.py suites: the packager ships the CPU reader under exactly
# that name, never renamed and never aliased (the GPU readers are separate programs and
# are not what a release archive carries).
VISION_BINARY_NAMES = ("strata-vision", "strata-vision.exe")
VISION_MEMBER_NAMES = {"windows-x86_64": "strata-vision.exe", "linux-x86_64": "strata-vision"}
#: The encoder is searched for inside the build directory in this order; "" is the root
#: itself (a build folder that puts its programs straight in build-release/).
VISION_SEARCH_DIRS = ("vision/bin", "bin", "")

# The asset names the landed installers fetch (install.sh:382, install.ps1:322,
# update.sh:175). No version in the name: the release tag in the URL carries it.
ASSET_NAMES = {
    "windows-x86_64": "hydragen-windows-cuda-x86_64.zip",
    "linux-x86_64": "hydragen-linux-cuda-x86_64.tar.gz",
}
MANIFEST_NAME = "SHA256SUMS.txt"
BUILD_INFO_NAME = "BUILD_INFO.json"
GLIBC_FLOOR_NAME = "GLIBC_FLOOR"
EULA_NAME = "EULA.txt"

# The seven agreed BUILD_INFO.json fields, in order; anything else in the file is
# an extra key (binary_md5 / binary_sha256 / cuda_libraries and, since v0.3.5,
# vision_binary_md5 / vision_binary_sha256 are the endorsed additions; the vision pair is
# null exactly when the encoder was left out on purpose with --no-vision-binary).
BUILD_INFO_AGREED_FIELDS = ("version", "git_commit", "platform", "cuda_version",
                            "cuda_architectures", "window_max_t", "glibc_floor")
BUILD_INFO_EXTRA_FIELDS = ("binary_md5", "binary_sha256", "cuda_libraries",
                           "vision_binary_md5", "vision_binary_sha256")

# Windows import classification. Host classes are never bundled; everything else
# must come from the CUDA toolkit; anything unclassified fails the run.
VC_RUNTIME_PREFIXES = ("vcruntime140", "msvcp140", "concrt140", "msvcp140_mono")
DRIVER_PREFIXES = ("nvcuda", "nvml", "nvcuvid", "nvapi", "nvcudart", "nvngx")
SYSTEM_WIN_PREFIXES = ("api-ms-win-", "ext-ms-win-")
SYSTEM_WIN_NAMES = {
    "kernel32.dll", "kernelbase.dll", "advapi32.dll", "user32.dll", "gdi32.dll",
    "shell32.dll", "ole32.dll", "oleaut32.dll", "ws2_32.dll", "mswsock.dll",
    "bcrypt.dll", "ncrypt.dll", "crypt32.dll", "secur32.dll", "setupapi.dll",
    "cfgmgr32.dll", "version.dll", "msvcrt.dll", "ucrtbase.dll", "dxgi.dll",
    "d3d11.dll", "d3d12.dll", "dwrite.dll", "dwmapi.dll", "shlwapi.dll",
    "winmm.dll", "psapi.dll", "dbghelp.dll", "imagehlp.dll", "gdiplus.dll",
    "opengl32.dll", "comdlg32.dll", "winspool.dll", "uxtheme.dll", "oleacc.dll",
    "netapi32.dll", "mfplat.dll", "mfreadwrite.dll", "wmvcore.dll", "audioses.dll",
    "wsock32.dll", "userenv.dll", "iphlpapi.dll", "powrprof.dll", "ntdll.dll",
}

# Linux: the host's own libraries (ldd on the certified Linux binary shows
# exactly libcudart.so.13, libcublas.so.13, libcublasLt.so.13 beyond these).
SYSTEM_LINUX_PREFIXES = (
    "libc.so", "libm.so", "libstdc++", "libgcc_s", "libpthread", "librt.so",
    "libdl.so", "ld-linux", "linux-vdso", "libcrypt", "libresolv", "libnsl",
    "libutil", "libanl", "libBrokenLocale", "libSegFault", "libuuid",
)

# Linux driver sonames: installed by the NVIDIA driver package, never
# redistributable - the same law that keeps nvcuda.dll out of the Windows
# archive.  hydragen_serve reaches the driver through libcudart and carries no
# driver DT_NEEDED, but a binary that links the driver API directly does:
# strata-vision's CUDA backend needs libcuda.so.1 outright.  These prefixes must
# not swallow the redistributable toolkit libraries - libcudart.so.13 and
# libcublasLt.so.13 start differently and still have to ship in the archive.
DRIVER_LINUX_PREFIXES = ("libcuda.so", "libnvidia-", "libnvml")

# Platform dynamic loaders probed in order by verify_linux_self_contained so
# --inhibit-cache forces bundled libraries to resolve via DT_RUNPATH (never
# pass --library-path, which would mask a missing or wrong DT_RUNPATH).
LINUX_LOADERS = (
    "/lib64/ld-linux-x86-64.so.2",
    "/lib/ld-linux-aarch64.so.1",
)
LOAD_ADDR_LINE_RE = re.compile(r"^(\S+)\s+\(0x[0-9a-fA-F]+\)$")


class PackageError(Exception):
    """Environment or input error (exit 4)."""


class GateError(Exception):
    """The pre-publish archive gate failed (exit 3)."""


# ------------------------------------------------------------------ version & commit

def read_version(repo: Path) -> str:
    cmake = repo / "engine" / "CMakeLists.txt"
    if not cmake.is_file():
        raise PackageError(f"no engine/CMakeLists.txt under {repo}")
    m = VERSION_RE.search(cmake.read_text(encoding="utf-8"))
    if not m:
        raise PackageError(f'no set(HYDRAGEN_VERSION "...") in {cmake}')
    return m.group(1)


def source_commit(repo: Path) -> str:
    r = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                       capture_output=True, text=True)
    commit = r.stdout.strip() if r.returncode == 0 else ""
    if not COMMIT_RE.fullmatch(commit):
        raise PackageError("cannot stamp a source commit: set COMMIT in a git tree "
                            f"(git rev-parse HEAD gave {commit!r})")
    return commit


# ------------------------------------------------------------------ build facts

def read_build_facts(repo: Path) -> dict:
    """cuda_version / cuda_architectures / window_max_t / cuda_toolkit_root, read
    from the CMake cache of the actual build (never hand-typed)."""
    cache = repo / BUILD_DIR_NAME / "CMakeCache.txt"
    facts: dict = {}
    text = cache.read_text(encoding="utf-8", errors="replace") if cache.is_file() else ""
    m = re.search(r"^CMAKE_CUDA_ARCHITECTURES:[A-Z]+=([^\r\n]+)", text, re.M)
    if m:
        facts["cuda_architectures"] = [a for a in re.split(r"[;\s]+", m.group(1).strip()) if a]
    m = re.search(r"^STRATA_WINDOW_MAX_T:[A-Z]+=([^\r\n]+)", text, re.M)
    if m:
        facts["window_max_t"] = int(m.group(1).strip())
    toolkit_path = ""
    m = re.search(r"^CMAKE_CUDA_COMPILER:[A-Z]+=([^\r\n]+)", text, re.M)
    if m:
        toolkit_path = m.group(1).strip()
    if not toolkit_path:
        m = re.search(r"^CUDA_CUDART:[A-Z]+=([^\r\n]+)", text, re.M)
        if m:
            toolkit_path = m.group(1).strip()
    if toolkit_path:
        facts["cuda_toolkit_root"], facts["cuda_version"] = _toolkit_from_path(toolkit_path)
    return facts


def _toolkit_from_path(path_str: str) -> tuple[Path, str]:
    """Derive (toolkit root, version) from a path inside the toolkit, e.g.
    C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/nvcc.exe
    or /usr/local/cuda-13.1/bin/nvcc."""
    norm = path_str.replace("\\", "/")
    m = re.search(r"/CUDA/v?(\d+\.\d+)/", norm + "/")
    if m:
        version = m.group(1)
        marker = f"/CUDA/v{version}/"
        if marker not in norm + "/":
            raise PackageError(f"cannot read a CUDA toolkit root out of {path_str!r}")
        root = Path((norm + "/").split(marker)[0] + f"/CUDA/v{version}")
    else:
        m = re.search(r"/(cuda-(\d+\.\d+))/", norm + "/")
        if not m:
            raise PackageError(f"cannot read a CUDA version out of {path_str!r}")
        marker, version = f"/{m.group(1)}/", m.group(2)
        root = Path((norm + "/").split(marker)[0] + f"/{m.group(1)}")
    if not root.is_dir():
        raise PackageError(f"CUDA toolkit root {root} does not exist")
    return root, version


# ------------------------------------------------------------------ binary classification

def classify_binary(path: Path) -> str | None:
    """Return the platform tag proven by the file's own bytes, or None.

    PE:  b"MZ" + a PE header whose Machine is 0x8664 (x86-64)  -> windows-x86_64
    ELF: 64-bit class, x86-64 machine (0x3E)                     -> linux-x86_64
    Anything else is not claimed (we never guess a platform from a file name).
    """
    try:
        head = path.read_bytes()[:1024]
    except OSError:
        return None
    if len(head) >= 2 and head[:2] == b"MZ":
        if len(head) < 0x42:
            return None
        pe_off = int.from_bytes(head[0x3C:0x40], "little")
        if pe_off + 6 > len(head) or head[pe_off:pe_off + 4] != b"PE\x00\x00":
            return None
        machine = int.from_bytes(head[pe_off + 4:pe_off + 6], "little")
        return "windows-x86_64" if machine == 0x8664 else None
    if len(head) >= 20 and head[:4] == b"\x7fELF":
        elf_class = head[4]           # 2 = 64-bit
        elf_data = head[5]            # 1 = little endian
        machine = int.from_bytes(head[18:20], "little" if elf_data == 1 else "big")
        if elf_class == 2 and machine == 0x3E:
            return "linux-x86_64"
        return None
    return None


def collect_binaries(repo: Path) -> list[dict]:
    """Find the built binaries that exist. Returns one record per platform, in a stable
    order, and prints what was checked and what is therefore NOT claimed."""
    build_dir = repo / BUILD_DIR_NAME
    found: dict[str, dict] = {}
    checked: list[str] = []
    for name in BINARY_NAMES:
        candidate = build_dir / name
        checked.append(str(candidate.relative_to(repo)).replace("\\", "/"))
        if not candidate.is_file():
            print(f"  {candidate.relative_to(repo)}: not present")
            continue
        if candidate.stat().st_size < MIN_BINARY_BYTES:
            print(f"  {candidate.relative_to(repo)}: present but only "
                  f"{candidate.stat().st_size} bytes - not a build product, not claimed")
            continue
        platform = classify_binary(candidate)
        if platform is None:
            print(f"  {candidate.relative_to(repo)}: present but its bytes are neither an x64 PE "
                  f"nor an x64 ELF - platform not provable, not claimed")
            continue
        if platform in found:
            raise PackageError(f"two build products claim platform {platform}: "
                               f"{found[platform]['src']} and {candidate}")
        found[platform] = {"platform": platform, "src": candidate, "member": name}
        print(f"  {candidate.relative_to(repo)}: classified {platform} from its own bytes")
    if not found:
        print(f"package_release.py: no built binary found under {BUILD_DIR_NAME}/ "
              f"(checked: {', '.join(checked)}). Zero assets emitted - build the engine "
              f"first (install.sh / install.ps1, or the README manual build) and re-run.")
    else:
        platforms = sorted(found)
        print(f"package_release.py: packaging exactly {len(platforms)} platform(s): "
              f"{', '.join(platforms)}. Platforms without a built binary above are not claimed.")
    return [found[p] for p in sorted(found)]


# ------------------------------------------------------------------ the vision encoder

def vision_search_paths(build_dir: Path) -> list[Path]:
    """Every place the encoder is looked for under a build directory, in the order it is
    searched: vision/bin first (the separate vision build folder Stage 4 copies from),
    then bin (the vision CMakeLists' RUNTIME_OUTPUT_DIRECTORY), then the build directory
    itself - each location under both spellings."""
    paths: list[Path] = []
    for rel in VISION_SEARCH_DIRS:
        base = build_dir if rel == "" else build_dir / rel
        for name in VISION_BINARY_NAMES:
            paths.append(base / name)
    return paths


def describe_vision_search(build_dir: Path) -> str:
    """The searched locations in one line, so a gate failure says what was looked for
    (an encoder that was never built and an encoder in a folder nobody expected look
    exactly the same from here)."""
    shown = []
    for rel in VISION_SEARCH_DIRS:
        base = str(build_dir if rel == "" else build_dir / rel).replace("\\", "/")
        shown.append(f"{base}/strata-vision(.exe)")
    return ", ".join(shown)


def find_vision_binary(repo: Path, override: Path | None) -> Path | None:
    """The built encoder to ship: --vision-binary when it is given (a Stage 4 run with
    the vision build in its own folder), otherwise the first hit of the search order
    above.  None when this build tree has no encoder."""
    if override is not None:
        cand = Path(override)
        if not cand.is_file():
            raise PackageError(f"--vision-binary {cand} is not a file (the build directory "
                               f"was searched at {describe_vision_search(repo / BUILD_DIR_NAME)})")
        print(f"  vision encoder: {cand} ({cand.stat().st_size} bytes, from --vision-binary)")
        return cand
    for cand in vision_search_paths(repo / BUILD_DIR_NAME):
        if cand.is_file():
            print(f"  vision encoder: {cand} ({cand.stat().st_size} bytes)")
            return cand
    return None


def collect_vision_binary(repo: Path, asset: dict, override: Path | None,
                          no_vision: bool) -> dict | None:
    """The encoder record for one platform's archive, or None for a deliberate
    --no-vision-binary run.  Fails closed otherwise: v0.3.5's point is a picture encoder
    that runs on the CPU by default, so an archive without it is not a release."""
    if no_vision:
        print(f"  {asset['platform']}: packaging WITHOUT the strata-vision encoder "
              f"(--no-vision-binary); {BUILD_INFO_NAME} records the omission as null "
              f"vision_binary_md5 / vision_binary_sha256")
        return None
    src = find_vision_binary(repo, override)
    if src is None:
        raise GateError(
            f"no strata-vision encoder to package: searched "
            f"{describe_vision_search(repo / BUILD_DIR_NAME)}, each as strata-vision and "
            f"strata-vision.exe.  Build it (cmake --build <the vision build folder> "
            f"--target strata-vision), name it with --vision-binary <path> when it lives in "
            f"another build folder, or package this partial build deliberately with "
            f"--no-vision-binary")
    if src.stat().st_size < MIN_BINARY_BYTES:
        raise GateError(f"{src}: only {src.stat().st_size} bytes - not a build product, and "
                        f"the archive has to carry a real encoder")
    proven = classify_binary(src)
    if proven != asset["platform"]:
        raise GateError(f"{src}: its own bytes prove {proven or 'no platform this tool packages'}, "
                        f"this archive is {asset['platform']} - the encoder that ships must be "
                        f"one this platform runs")
    member = VISION_MEMBER_NAMES[asset["platform"]]
    record = {"src": src, "member": member, "digest": digest_file(src)}
    print(f"  {asset['platform']}: shipping {member} at the archive root "
          f"(md5 {record['digest']['md5']})")
    return record


def _merge_bundles(*bundles: list[Path]) -> list[Path]:
    """The libraries every executable in the archive needs, one entry per library name:
    two binaries sharing libcudart must not make the packager write it twice."""
    merged: dict[str, Path] = {}
    for bundle in bundles:
        for lib in bundle:
            key = lib.name.lower()
            if key not in merged:
                merged[key] = lib
    return sorted(merged.values(), key=lambda p: p.name.lower())


# ------------------------------------------------------------------ digests

def digest_file(path: Path) -> dict:
    """md5 + sha256 + size of the file on disk, with the length law asserted before
    anything is written anywhere (32 hex for md5, 64 for sha256)."""
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
            size += len(chunk)
    md5_hex, sha_hex = md5.hexdigest(), sha.hexdigest()
    if not MD5_RE.fullmatch(md5_hex):
        raise PackageError(f"md5 digest of {path} is not 32 hex chars: {md5_hex!r}")
    if not SHA256_RE.fullmatch(sha_hex):
        raise PackageError(f"sha256 digest of {path} is not 64 hex chars: {sha_hex!r}")
    return {"md5": md5_hex, "sha256": sha_hex, "size": size}


# ------------------------------------------------------------------ PE import table

def parse_pe_imports(path: Path) -> list[str]:
    """DLL names (lowercased) referenced by the PE import directory, delay-load
    directory included. stdlib-only PE32+ parsing; raises PackageError on a
    truncated or non-PE32+ file."""
    data = path.read_bytes()
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise PackageError(f"{path}: not a PE file")
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if pe_off + 24 > len(data) or data[pe_off:pe_off + 4] != b"PE\x00\x00":
        raise PackageError(f"{path}: no PE signature")
    coff = pe_off + 4
    num_sections = struct.unpack_from("<H", data, coff + 2)[0]
    size_opt = struct.unpack_from("<H", data, coff + 16)[0]
    opt = coff + 20
    if opt + 2 > len(data):
        raise PackageError(f"{path}: truncated optional header")
    magic = struct.unpack_from("<H", data, opt)[0]
    if magic != 0x20B:
        raise PackageError(f"{path}: only PE32+ (x86-64) import parsing is supported, "
                           f"magic {magic:#x}")
    dd_off = opt + 112                      # PE32+ data directories start here
    if dd_off + 14 * 8 > len(data):
        raise PackageError(f"{path}: truncated data directories")
    import_rva, import_size = struct.unpack_from("<II", data, dd_off + 1 * 8)
    delay_rva, delay_size = struct.unpack_from("<II", data, dd_off + 13 * 8)

    sections = []
    sh = opt + size_opt
    for i in range(num_sections):
        base = sh + i * 40
        if base + 40 > len(data):
            raise PackageError(f"{path}: truncated section header {i}")
        vsize, vaddr, rawsize, rawptr = struct.unpack_from("<IIII", data, base + 8)
        sections.append((vaddr, max(vsize, rawsize), rawptr))

    def rva_to_off(rva: int) -> int:
        for vaddr, span, rawptr in sections:
            if vaddr <= rva < vaddr + span:
                off = rawptr + (rva - vaddr)
                if off < len(data):
                    return off
        raise PackageError(f"{path}: RVA {rva:#x} is not inside any section")

    names: list[str] = []

    def import_dll_name(noff: int) -> str:
        """Modern PE files (MSVC link.exe, NVIDIA's toolchain, and Microsoft's own
        system DLLs - verified against all three) store the DLL name as a plain
        ASCIIZ string at the descriptor's Name RVA; only very old binaries prepend
        a 2-byte hint (which is 0x0000 in every toolchain that emits hints). Try
        the plain read first, fall back to hint+name when the plain read is not a
        clean name."""
        for off in (noff, noff + 2):
            end = data.find(b"\x00", off)
            if end < 0:
                continue
            s = data[off:end]
            if s and all(32 < c < 127 for c in s):
                return s.decode("ascii")
        raise PackageError(f"{path}: cannot read a DLL name at file offset {noff:#x}")

    def walk_import_dir(rva: int, size: int, delay: bool) -> None:
        if not rva or not size:
            return
        off = rva_to_off(rva)
        limit = min(off + size, len(data) - 20)
        while off + 20 <= limit:
            if delay:
                name_rva = struct.unpack_from("<I", data, off + 4)[0]
            else:
                name_rva = struct.unpack_from("<I", data, off + 12)[0]
            if name_rva == 0:
                break                        # zero descriptor terminates the table
            name = import_dll_name(rva_to_off(name_rva)).lower()
            if name and name not in names:
                names.append(name)
            off += 20 if not delay else 32   # IMAGE_IMPORT_DESCRIPTOR / DELAY descriptor

    walk_import_dir(import_rva, import_size, delay=False)
    walk_import_dir(delay_rva, delay_size, delay=True)
    return names


# ------------------------------------------------------------------ ELF DT_NEEDED

def parse_elf_needed(path: Path) -> list[str]:
    """DT_NEEDED sonames of an ELF64 little-endian binary, in table order.
    Raises PackageError on anything else (only x86-64 Linux is packaged)."""
    data = path.read_bytes()
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise PackageError(f"{path}: only ELF64 little-endian parsing is supported")
    e_shoff = struct.unpack_from("<Q", data, 0x28)[0]
    e_shentsize = struct.unpack_from("<H", data, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", data, 0x3C)[0]
    dyn = None
    for i in range(e_shnum):
        base = e_shoff + i * e_shentsize
        if base + 64 > len(data):
            raise PackageError(f"{path}: truncated section header {i}")
        sh_type = struct.unpack_from("<I", data, base + 4)[0]
        if sh_type == 6:                     # SHT_DYNAMIC
            sh_link = struct.unpack_from("<I", data, base + 0x28)[0]
            sh_offset = struct.unpack_from("<Q", data, base + 0x18)[0]
            sh_size = struct.unpack_from("<Q", data, base + 0x20)[0]
            dyn = (sh_link, sh_offset, sh_size)
            break
    if dyn is None:
        return []
    sh_link, sh_offset, sh_size = dyn
    strtab_base = e_shoff + sh_link * e_shentsize
    if strtab_base + 0x20 > len(data):
        raise PackageError(f"{path}: truncated string-table section header")
    strtab_off = struct.unpack_from("<Q", data, strtab_base + 0x18)[0]
    names: list[str] = []
    for off in range(sh_offset, sh_offset + sh_size - 15, 16):
        tag, val = struct.unpack_from("<qQ", data, off)
        if tag == 1:                         # DT_NEEDED
            s = strtab_off + val
            if s >= len(data):
                raise PackageError(f"{path}: DT_NEEDED offset out of range")
            end = data.find(b"\x00", s)
            if end < 0:
                raise PackageError(f"{path}: unterminated DT_NEEDED string")
            names.append(data[s:end].decode("ascii", errors="replace"))
    return names


# ------------------------------------------------------------------ CUDA bundle resolution

def _classify_windows_import(name: str) -> str:
    """host-vc / host-driver / host-system / unexplained (unexplained = must come
    from the CUDA toolkit, or the run fails)."""
    n = name.lower()
    if n.startswith(VC_RUNTIME_PREFIXES):
        return "host-vc"
    if n.startswith(DRIVER_PREFIXES):
        return "host-driver"
    if n.startswith(SYSTEM_WIN_PREFIXES) or n in SYSTEM_WIN_NAMES:
        return "host-system"
    return "unexplained"


def _classify_linux_import(name: str) -> str:
    """host-system / host-driver / unexplained (unexplained = must come from the
    CUDA toolkit, or the run fails)."""
    n = name.lower()
    if n.startswith(SYSTEM_LINUX_PREFIXES):
        return "host-system"
    if n.startswith(DRIVER_LINUX_PREFIXES):
        return "host-driver"
    return "unexplained"


def _find_in_dirs(name: str, dirs: list[Path]) -> Path | None:
    for d in dirs:
        if not d.is_dir():
            continue
        try:
            children = list(d.iterdir())
        except OSError:
            continue
        for c in children:
            if c.name.lower() == name.lower():
                return c
    return None


def _toolkit_bin_dirs(root: Path, platform: str) -> list[Path]:
    if platform == "windows-x86_64":
        return [root / "bin", root / "bin" / "x64", root / "lib"]
    return [root / "lib64", root / "lib", root / "targets" / "x86_64" / "linux" / "lib"]


def resolve_windows_bundle(exe: Path, toolkit_root: Path) -> list[Path]:
    """The DLLs the exe's import closure needs from the CUDA toolkit, found by
    walking the import tables transitively. Host classes (system / VC runtime /
    driver) are never bundled; anything else that is not in the toolkit fails
    the run instead of being silently dropped."""
    bin_dirs = _toolkit_bin_dirs(toolkit_root, "windows-x86_64")
    bundle: dict[str, Path] = {}
    queue: list[Path] = [exe]
    seen: set[str] = set()
    while queue:
        path = queue.pop(0)
        key = path.name.lower()
        if key in seen:
            continue
        seen.add(key)
        for imp in parse_pe_imports(path):
            found = _find_in_dirs(imp, bin_dirs)
            if found is not None:
                if imp not in bundle:
                    bundle[imp] = found
                    queue.append(found)
                continue
            cls = _classify_windows_import(imp)
            if cls == "unexplained":
                raise PackageError(
                    f"{path.name} imports {imp!r}: not a host DLL (system / VC runtime / "
                    f"driver) and not present under the CUDA toolkit {toolkit_root}. "
                    f"Classify it in package_release.py or fix the build; the run fails "
                    f"rather than ship an archive that cannot resolve.")
    return sorted(bundle.values(), key=lambda p: p.name.lower())


def _resolve_bundled_library(lib: Path, toolkit_root: Path) -> Path:
    """Resolve a located CUDA library through every symlink to the regular file
    inside toolkit_root. Rejects dangling symlinks, loops, non-regular targets,
    and resolutions that escape toolkit_root."""
    tk_real = toolkit_root.resolve()
    try:
        resolved = lib.resolve(strict=True)
    except (OSError, RuntimeError) as e:
        raise PackageError(
            f"cannot resolve bundled CUDA library {lib}: {e}") from e
    try:
        resolved.relative_to(tk_real)
    except ValueError as e:
        raise PackageError(
            f"bundled CUDA library {lib} resolves to {resolved}, which escapes "
            f"the CUDA toolkit root {tk_real}") from e
    if not resolved.is_file():
        raise PackageError(
            f"bundled CUDA library {lib} resolves to {resolved}, which is not a "
            f"regular file")
    return resolved


def resolve_linux_bundle(binary: Path, toolkit_root: Path) -> list[Path]:
    """The .so files the ELF's DT_NEEDED closure requires from the CUDA toolkit.
    Host libraries (libc, libstdc++, libgcc, the NVIDIA driver) are never
    bundled."""
    lib_dirs = _toolkit_bin_dirs(toolkit_root, "linux-x86_64")
    bundle: dict[str, Path] = {}
    queue: list[Path] = [binary]
    seen: set[str] = set()
    while queue:
        path = queue.pop(0)
        key = path.name.lower()
        if key in seen:
            continue
        seen.add(key)
        for imp in parse_elf_needed(path):
            found = _find_in_dirs(imp, lib_dirs)
            if found is not None:
                _resolve_bundled_library(found, toolkit_root)
                if imp not in bundle:
                    bundle[imp] = found
                    queue.append(found)
                continue
            if _classify_linux_import(imp) == "unexplained":
                raise PackageError(
                    f"{path.name} needs {imp!r}: not a host library and not present under "
                    f"the CUDA toolkit {toolkit_root}. The run fails rather than ship an "
                    f"archive that cannot resolve.")
    return sorted(bundle.values(), key=lambda p: p.name.lower())


def find_cuda_toolkit(repo: Path, override: Path | None, facts: dict) -> Path:
    if override is not None:
        root = override.resolve()
        if not root.is_dir():
            raise PackageError(f"--cuda-toolkit {root} does not exist")
        return root
    root = facts.get("cuda_toolkit_root")
    if root is not None:
        return Path(root)
    raise PackageError("no CUDA toolkit root: build with CMake first (build-release/"
                       "CMakeCache.txt carries it) or pass --cuda-toolkit DIR")


def find_eula(toolkit_root: Path) -> Path:
    """The CUDA license text that must ship alongside the redistributable
    libraries (docs/archive/CHANGES-pre-rewrite.md section 171 precedent)."""
    for name in ("EULA.txt", "EULA", "LICENSE.txt", "LICENSE"):
        cand = toolkit_root / name
        if cand.is_file():
            return cand
    raise PackageError(f"no CUDA EULA/license text under {toolkit_root}: the release "
                       f"contract ships the license text with the redistributable "
                       f"libraries; refusing to pack an unlicensed binary bundle")


def read_glibc_floor() -> str:
    """The build host's glibc version as a dotted tuple (the value
    engine/tools/configure.py --check-glibc-floor compares against the target)."""
    for cmd in (["getconf", "GNU_LIBC_VERSION"], ["ldd", "--version"]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if r.returncode == 0:
            m = GLIBC_TUPLE_RE.search(r.stdout or "")
            if m:
                return m.group(1)
    raise PackageError("cannot read the host glibc version (getconf GNU_LIBC_VERSION / "
                       "ldd --version both failed): a Linux archive must carry GLIBC_FLOOR")


# ------------------------------------------------------------------ archive assembly

def _build_info(version: str, commit: str, platform: str, facts: dict,
                binary_digest: dict, bundled: list[Path],
                vision_digest: dict | None = None) -> dict:
    """The agreed field set first, in order; endorsed extras after.  A null
    vision_binary_md5 / vision_binary_sha256 pair says the encoder is not in this archive
    (--no-vision-binary); a real pair is the encoder the archive carries."""
    info = {
        "version": version,
        "git_commit": commit,
        "platform": platform,
        "cuda_version": facts.get("cuda_version"),
        "cuda_architectures": facts.get("cuda_architectures"),
        "window_max_t": facts.get("window_max_t"),
        "glibc_floor": facts.get("glibc_floor"),
        "binary_md5": binary_digest["md5"],
        "binary_sha256": binary_digest["sha256"],
        "cuda_libraries": [p.name for p in bundled],
        "vision_binary_md5": vision_digest["md5"] if vision_digest is not None else None,
        "vision_binary_sha256": vision_digest["sha256"] if vision_digest is not None else None,
    }
    for field in BUILD_INFO_AGREED_FIELDS:
        if field not in info:
            raise PackageError(f"BUILD_INFO field {field!r} is missing")
    return info


def _check_build_info(info: dict, where: str) -> None:
    missing = [f for f in BUILD_INFO_AGREED_FIELDS if f not in info]
    if missing:
        raise GateError(f"{where}: {BUILD_INFO_NAME} is missing the agreed field(s) "
                        f"{missing}; the field set is exactly "
                        f"{list(BUILD_INFO_AGREED_FIELDS)} plus the endorsed extras")


def build_windows_archive(asset: dict, binary_digest: dict, out_dir: Path, info: dict,
                          toolkit_root: Path) -> Path:
    """Flat zip: exe + the strata-vision encoder + bundled CUDA DLLs + BUILD_INFO.json +
    EULA.txt, all at the archive root so the installer's flatten leaves them adjacent in
    build-release/ (the encoder beside the exe is what serve's CPU picture reader looks for
    by name, so it is packed under that name and no other)."""
    archive_path = out_dir / ASSET_NAMES["windows-x86_64"]
    out_dir.mkdir(parents=True, exist_ok=True)
    eula = find_eula(toolkit_root)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(asset["src"], arcname=asset["member"])
        if asset.get("vision") is not None:
            zf.write(asset["vision"]["src"], arcname=asset["vision"]["member"])
        for lib in asset["bundle"]:
            zf.write(lib, arcname=lib.name)
        zf.writestr(BUILD_INFO_NAME, json.dumps(info, indent=1) + "\n")
        zf.write(eula, arcname=EULA_NAME)
    return archive_path


def build_linux_archive(asset: dict, binary_digest: dict, out_dir: Path, info: dict,
                        toolkit_root: Path) -> Path:
    """Flat gzip tarball: binary + the strata-vision encoder + bundled CUDA .so files +
    GLIBC_FLOOR + EULA.txt, all at the archive root. Bundled libraries are
    dereferenced to their final regular file inside toolkit_root and stored
    under their SONAME.  Both executables are packed mode 0755: the encoder is started
    by name from the archive directory."""
    archive_path = out_dir / ASSET_NAMES["linux-x86_64"]
    out_dir.mkdir(parents=True, exist_ok=True)
    eula = find_eula(toolkit_root)
    resolved_libs: dict[str, Path] = {}
    for lib in asset["bundle"]:
        resolved_libs[lib.name] = _resolve_bundled_library(lib, toolkit_root)
    with tarfile.open(archive_path, "w:gz", compresslevel=6) as tf:
        def _add(src: Path, arcname: str) -> None:
            ti = tf.gettarinfo(str(src), arcname=arcname)
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            ti.mode = 0o755 if arcname in _packaged_members(asset) else 0o644
            with open(src, "rb") as f:
                tf.addfile(ti, f)
        _add(asset["src"], asset["member"])
        if asset.get("vision") is not None:
            _add(asset["vision"]["src"], asset["vision"]["member"])
        for lib in asset["bundle"]:
            _add(resolved_libs[lib.name], lib.name)
        info_bytes = (json.dumps(info, indent=1) + "\n").encode("utf-8")
        ti = tarfile.TarInfo(BUILD_INFO_NAME)
        ti.size = len(info_bytes)
        ti.mode = 0o644
        tf.addfile(ti, io.BytesIO(info_bytes))
        floor_bytes = (str(info["glibc_floor"]) + "\n").encode("utf-8")
        ti = tarfile.TarInfo(GLIBC_FLOOR_NAME)
        ti.size = len(floor_bytes)
        ti.mode = 0o644
        tf.addfile(ti, io.BytesIO(floor_bytes))
        _add(eula, EULA_NAME)
    if resolved_libs:
        with tarfile.open(archive_path, "r:gz") as tf:
            members = {m.name: m for m in tf.getmembers()}
            for arcname, resolved in resolved_libs.items():
                member = members.get(arcname)
                if member is None:
                    raise GateError(
                        f"{archive_path.name}: bundled library member {arcname!r} "
                        f"is missing after packing")
                if not member.isreg():
                    raise GateError(
                        f"{archive_path.name}: bundled library member {arcname!r} "
                        f"is not a regular file (type={member.type!r}, "
                        f"linkname={member.linkname!r})")
                expected_size = resolved.stat().st_size
                if member.size != expected_size:
                    raise GateError(
                        f"{archive_path.name}: bundled library member {arcname!r} "
                        f"size {member.size} does not match resolved file {resolved} "
                        f"size {expected_size}")
    return archive_path


# ------------------------------------------------------------------ the pre-publish gate

def _packaged_members(asset: dict) -> list[str]:
    """Every executable the archive carries: the serve binary and, since v0.3.5, the
    strata-vision encoder when this run shipped one.  Every self-containment proof runs
    over each of them, in this order."""
    members = [asset["member"]]
    vision = asset.get("vision")
    if vision is not None:
        members.append(vision["member"])
    return members


def _expected_members(asset: dict, platform: str) -> set[str]:
    members = set(_packaged_members(asset))
    members.update({BUILD_INFO_NAME, EULA_NAME})
    members.update(p.name for p in asset["bundle"])
    if platform == "linux-x86_64":
        members.add(GLIBC_FLOOR_NAME)
    return members


def verify_archive(archive_path: Path, asset: dict, binary_digest: dict) -> dict:
    """The pre-publish gate. Re-open the archive, assert every expected member is
    present, prove every packaged executable inside hashes to its on-disk build product
    and to what BUILD_INFO.json says about it, and walk the extracted imports for
    self-containment. Raises GateError on anything short of proof - the packager must
    then exit non-zero."""
    platform = asset["platform"]
    expected = _expected_members(asset, platform)
    is_zip = archive_path.suffix == ".zip"
    with tempfile.TemporaryDirectory(prefix="hg-pack-gate-") as td:
        td_path = Path(td)
        if is_zip:
            try:
                with zipfile.ZipFile(archive_path) as zf:
                    names = set(zf.namelist())
                    zf.extractall(td_path)
            except zipfile.BadZipFile as e:
                raise GateError(f"{archive_path.name}: not a readable zip archive: {e}") from e
        else:
            try:
                with tarfile.open(archive_path, "r:gz") as tf:
                    members = tf.getmembers()
                    names = {m.name for m in members}
                    by_name = {m.name: m for m in members}
                    for lib in asset["bundle"]:
                        member = by_name.get(lib.name)
                        if member is not None and not member.isreg():
                            raise GateError(
                                f"{archive_path.name}: member {lib.name!r} is not a "
                                f"regular file (type={member.type!r}, "
                                f"linkname={member.linkname!r})")
                    tf.extractall(td_path, filter="tar")
            except (tarfile.TarError, OSError) as e:
                raise GateError(f"{archive_path.name}: not a readable tar.gz archive: {e}") from e
        if not expected <= names:
            raise GateError(f"{archive_path.name}: missing members "
                            f"{sorted(expected - names)} (have {sorted(names)})")

        info = json.loads((td_path / BUILD_INFO_NAME).read_text(encoding="utf-8"))
        _check_build_info(info, archive_path.name)
        if info.get("binary_md5") != binary_digest["md5"] or \
                info.get("binary_sha256") != binary_digest["sha256"]:
            raise GateError(f"{archive_path.name}: {BUILD_INFO_NAME} binary digests do not "
                            f"match the on-disk build product")
        if info.get("platform") != platform:
            raise GateError(f"{archive_path.name}: {BUILD_INFO_NAME} says platform "
                            f"{info.get('platform')!r}, packed as {platform!r}")

        # The encoder, and the two ways an archive can lie about it: shipping a
        # strata-vision nobody recorded, or recording digests for one that is not there.
        vision = asset.get("vision")
        unrecorded = sorted((set(VISION_BINARY_NAMES) & names) - set(_packaged_members(asset)))
        if unrecorded:
            raise GateError(f"{archive_path.name}: carries {unrecorded} while this run packaged "
                            f"no encoder for it - an unaccounted program in a release archive")
        if vision is not None:
            if info.get("vision_binary_md5") != vision["digest"]["md5"] or \
                    info.get("vision_binary_sha256") != vision["digest"]["sha256"]:
                raise GateError(f"{archive_path.name}: {BUILD_INFO_NAME} vision_binary digests "
                                f"do not match the encoder on disk")
        else:
            claimed = [f for f in ("vision_binary_md5", "vision_binary_sha256")
                       if info.get(f) is not None]
            if claimed:
                raise GateError(f"{archive_path.name}: {BUILD_INFO_NAME} records {claimed} for an "
                                f"archive that carries no encoder")

        inner = td_path / asset["member"]
        if not inner.is_file():
            raise GateError(f"{archive_path.name}: member {asset['member']} did not "
                            f"extract to a file")
        got = digest_file(inner)
        if (got["md5"], got["sha256"]) != (binary_digest["md5"], binary_digest["sha256"]):
            raise GateError(f"{archive_path.name}: the binary inside hashes to "
                            f"md5={got['md5']} sha256={got['sha256']}, the build product is "
                            f"md5={binary_digest['md5']} sha256={binary_digest['sha256']}")

        if vision is not None:
            inner_vision = td_path / vision["member"]
            if not inner_vision.is_file():
                raise GateError(f"{archive_path.name}: member {vision['member']} did not "
                                f"extract to a file")
            got_vision = digest_file(inner_vision)
            if (got_vision["md5"], got_vision["sha256"]) != \
                    (vision["digest"]["md5"], vision["digest"]["sha256"]):
                raise GateError(f"{archive_path.name}: the {vision['member']} inside hashes to "
                                f"md5={got_vision['md5']} sha256={got_vision['sha256']}, the "
                                f"encoder on disk is md5={vision['digest']['md5']} "
                                f"sha256={vision['digest']['sha256']}")

        if platform == "windows-x86_64":
            verify_windows_self_contained(td_path, asset)
        else:
            verify_linux_self_contained(td_path, asset)
    return info


def verify_windows_self_contained(extracted_dir: Path, asset: dict) -> None:
    """Walk the extracted exe's import table (and every bundled DLL's): every
    import must be a documented host class or present next to the extracted
    binary. The walk consults no environment and no PATH - that is the point:
    with the CUDA toolkit removed from the environment, everything must resolve
    from the archive directory alone.  Every executable the archive carries is
    walked, so the encoder is held to the same law as the serve binary (a static
    cudart shows up here as no cudart64_*.dll import at all)."""
    seen: set[str] = set()
    queue = [extracted_dir / name for name in _packaged_members(asset)]
    while queue:
        path = queue.pop(0)
        key = path.name.lower()
        if key in seen:
            continue
        seen.add(key)
        for imp in parse_pe_imports(path):
            found = _find_in_dirs(imp, [extracted_dir])
            if found is not None:
                queue.append(found)          # inside the archive: walk its imports too
                continue
            if _classify_windows_import(imp) == "unexplained":
                raise GateError(
                    f"{archive_name_of(asset)}: extracted {path.name} imports {imp!r}, "
                    f"which is neither a host DLL (system / VC runtime / driver) nor "
                    f"present next to the extracted binary - the archive is not "
                    f"self-contained")
            # host-vc / host-driver / host-system: the target host's business,
            # never bundled (driver + VC runtime are assumed present; a missing
            # driver has to fail loudly, not be papered over with a bundled DLL)


def archive_name_of(asset: dict) -> str:
    return ASSET_NAMES[asset["platform"]]


def _strip_cuda_env(env: dict[str, str]) -> dict[str, str]:
    """Remove CUDA toolkit variables and CUDA toolkit PATH entries from env."""
    clean = {k: v for k, v in env.items()
             if k.upper() not in ("CUDA_PATH", "CUDA_HOME", "CUDA_TOOLKIT_ROOT_DIR",
                                  "LD_LIBRARY_PATH", "LD_PRELOAD", "LD_RUN_PATH")}
    path_key = next((k for k in clean if k.upper() == "PATH"), None)
    if path_key is not None:
        kept = [p for p in clean[path_key].split(os.pathsep)
                if "cuda" not in p.lower() and "nvidia gpu computing toolkit" not in p.lower()]
        clean[path_key] = os.pathsep.join(kept)
    return clean


def find_linux_loader() -> str | None:
    """Return the first existing platform dynamic loader, or None."""
    for cand in LINUX_LOADERS:
        if Path(cand).is_file():
            return cand
    return None


def verify_linux_self_contained(extracted_dir: Path, asset: dict) -> None:
    """readelf -d must show RUNPATH/RPATH with the two-entry form
    $ORIGIN:$ORIGIN/lib (never $ORIGIN/lib alone), and the dynamic loader with
    --inhibit-cache --list (no --library-path, so a missing or wrong DT_RUNPATH
    cannot be masked; falling back to ldd only when neither platform loader
    exists) run from the archive directory with the CUDA toolkit environment
    removed must resolve every library (no "not found" or bare unresolved line)
    and every bundled CUDA SONAME inside the extracted archive directory - for every
    executable the archive carries, the serve binary and the encoder alike."""
    readelf = shutil.which("readelf")
    loader = find_linux_loader()
    ldd = None if loader is not None else shutil.which("ldd")
    if readelf is None or (loader is None and ldd is None):
        raise PackageError(f"{archive_name_of(asset)}: readelf/loader/ldd not available on "
                           f"this host - cannot verify Linux self-containment (exit 4)")
    clean_env = _strip_cuda_env(dict(os.environ))
    bundle_names = [p.name for p in asset["bundle"]]
    for member in _packaged_members(asset):
        binary = extracted_dir / member
        where = f"{archive_name_of(asset)}: {member}"
        if not binary.is_file():
            raise GateError(f"{where}: did not extract to a file")
        r = subprocess.run([readelf, "-d", str(binary)], capture_output=True, text=True,
                           timeout=120)
        if r.returncode != 0:
            raise GateError(f"{where}: readelf -d failed: {r.stderr.strip()}")
        assert_rpath_origin(r.stdout, where)

        if loader is not None:
            cmd = [loader, "--inhibit-cache", "--list", str(binary)]
            probe_name = "ld.so --list"
        else:
            cmd = [ldd, str(binary)]
            probe_name = "ldd"
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=120, cwd=str(extracted_dir), env=clean_env)
        if r.returncode != 0:
            detail = (r.stderr or r.stdout).strip()
            raise GateError(f"{where}: {probe_name} failed: {detail}")
        assert_ldd_resolves(r.stdout, extracted_dir, bundle_names, where)


def assert_rpath_origin(readelf_output: str, where: str) -> None:
    """The RUNPATH/RPATH entry must use the two-entry form $ORIGIN:$ORIGIN/lib
    (never the lib-only $ORIGIN/lib form). Parses standard GNU/LLVM readelf -d
    output: `0x... (RUNPATH)  Library runpath: [$ORIGIN:$ORIGIN/lib]`."""
    found = []
    for line in readelf_output.splitlines():
        m = re.search(r"\((RUNPATH|RPATH)\)\s+Library (?:runpath|rpath):\s*\[([^\]]*)\]", line)
        if m:
            found.append((m.group(1), m.group(2)))
    if not found:
        raise GateError(f"{where}: readelf -d shows no RUNPATH/RPATH entry at all - the "
                        f"packaged binary cannot find its bundled libraries via "
                        f"$ORIGIN:$ORIGIN/lib")
    for tag, value in found:
        entries = [e.strip() for e in value.split(":") if e.strip()]
        if "$ORIGIN" not in entries or "$ORIGIN/lib" not in entries:
            raise GateError(f"{where}: {tag} entry {value!r} does not contain the two-entry "
                            f"form $ORIGIN:$ORIGIN/lib (the lib-only $ORIGIN/lib form fails "
                            f"with flat archive layout)")


def _is_inside_extract_dir(path_str: str, resolved_root: Path) -> bool:
    if not path_str or path_str.startswith("("):
        return False
    try:
        Path(path_str).resolve().relative_to(resolved_root)
        return True
    except (ValueError, OSError, RuntimeError):
        return False


def assert_ldd_resolves(ldd_output: str, extract_dir: Path, cuda_lib_names: list[str],
                        where: str) -> None:
    """No "not found" or bare unresolved line, and every bundled CUDA SONAME
    present in the closure must resolve to a path inside the extracted archive
    directory."""
    cuda_set = set(cuda_lib_names)
    resolved: dict[str, str] = {}
    bad: list[str] = []
    for raw in ldd_output.splitlines():
        line = raw.strip()
        if not line:
            continue
        if "not found" in line:
            bad.append(line)
            continue
        if "=>" in line:
            left, right = line.split("=>", 1)
            lib_name = left.strip()
            rhs = right.strip()
            if not rhs:
                bad.append(line)
                continue
            if rhs.startswith("("):
                # Virtual DSO entry such as: linux-vdso.so.1 =>  (0x...)
                if lib_name in cuda_set:
                    bad.append(line)
                continue
            path_part = rhs.split()[0]
            if not path_part or path_part.startswith("("):
                bad.append(line)
                continue
            resolved[lib_name] = path_part
            continue
        m = LOAD_ADDR_LINE_RE.fullmatch(line)
        if m:
            if m.group(1) in cuda_set:
                bad.append(line)
            continue
        bad.append(line)
    if bad:
        raise GateError(f"{where}: loader --list / ldd (CUDA toolkit environment "
                        f"removed) reports unresolved libraries: {bad}")
    resolved_root = extract_dir.resolve()
    for name in cuda_lib_names:
        if name not in resolved:
            continue        # not in this binary's closure; nothing to prove
        path_part = resolved[name]
        if not _is_inside_extract_dir(path_part, resolved_root):
            raise GateError(f"{where}: {name} resolves to {path_part!r}, not from the "
                            f"archive directory {str(resolved_root)!r}")


# ------------------------------------------------------------------ SHA256SUMS.txt manifest

def write_manifest(records: list[dict], out_dir: Path, version: str) -> Path:
    """SHA256SUMS.txt: strict "<sha256>  <asset>" lines, one per published asset,
    generated from the files on disk in this same run. This is the exact format
    install.sh/update.sh awk ($1/$2) and install.ps1 (^[0-9a-f]{64}\\s+) parse."""
    manifest = out_dir / MANIFEST_NAME
    lines = [
        f"# HydraGen {version} release asset checksums",
        f"# generated {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} by "
        f"tools/package_release.py from the files on disk (same run, never hand-typed)",
        "# format: <sha256>  <asset>  (install.sh awk $1/$2; install.ps1 "
        "^[0-9a-fA-F]{64}\\s+\\*?(.+)$)",
    ]
    for rec in records:
        d = digest_file(rec["archive"])      # recomputed from disk; lengths asserted
        lines.append(f"{d['sha256']}  {rec['archive'].name}")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def check_manifest(manifest: Path, records: list[dict]) -> None:
    """Re-read the manifest from disk and re-prove every line against the file it
    names: a line that disagrees with its asset, or a published asset with no
    line, fails the run (this is the failure the installer would silently hit)."""
    published = {rec["archive"].name for rec in records}
    seen: set[str] = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 2:
            raise GateError(f"{manifest.name}: line is not '<sha256>  <asset>': {line!r}")
        sha_hex, name = fields
        if not SHA256_RE.fullmatch(sha_hex):
            raise GateError(f"{manifest.name}: line hash is not 64 hex chars: {line!r}")
        if name not in published:
            raise GateError(f"{manifest.name}: line names an asset that is not published "
                            f"in this run: {line!r}")
        if name in seen:
            raise GateError(f"{manifest.name}: duplicate line for {name}")
        seen.add(name)
        path = manifest.parent / name
        if not path.is_file():
            raise GateError(f"{manifest.name}: line names {name}, which is not on disk")
        d = digest_file(path)
        if d["sha256"] != sha_hex:
            raise GateError(f"{manifest.name}: line disagrees with {name} on disk: "
                            f"manifest {sha_hex}, disk {d['sha256']} - the installer "
                            f"would fall back to a source build")
    missing = published - seen
    if missing:
        raise GateError(f"{manifest.name}: no line for published asset(s) {sorted(missing)}")


def warn_stale(out_dir: Path, records: list[dict], manifest: Path) -> None:
    """Anything else sitting in the output directory is not part of this release."""
    current = {rec["archive"].name for rec in records} | {manifest.name}
    for p in sorted(out_dir.iterdir()):
        if p.name not in current:
            print(f"  stale: {p.name} is in the output directory but is NOT part of this "
                  f"release - do not publish it")


# ------------------------------------------------------------------ main

def package(repo: Path, out_dir: Path, commit: str | None = None,
            cuda_toolkit: Path | None = None, vision_binary: Path | None = None,
            no_vision_binary: bool = False) -> int:
    """Package every platform that has a built binary, shipping the strata-vision encoder
    in each archive (discovered from the build directory, or --vision-binary <path>), or
    shipping without it only when --no-vision-binary says so deliberately."""
    version = read_version(repo)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets = collect_binaries(repo)
    if not assets:
        return 2
    if commit is None:
        commit = source_commit(repo)
    facts = read_build_facts(repo)
    toolkit = find_cuda_toolkit(repo, cuda_toolkit, facts)
    if "cuda_version" not in facts:
        facts["cuda_version"] = _toolkit_from_path(str(toolkit))[1]

    records = []
    for asset in assets:
        platform = asset["platform"]
        binary_digest = digest_file(asset["src"])
        asset["vision"] = collect_vision_binary(repo, asset, vision_binary, no_vision_binary)
        vision_digest = asset["vision"]["digest"] if asset["vision"] is not None else None
        if platform == "windows-x86_64":
            bundles = [resolve_windows_bundle(asset["src"], toolkit)]
            if asset["vision"] is not None:
                bundles.append(resolve_windows_bundle(asset["vision"]["src"], toolkit))
            asset["bundle"] = _merge_bundles(*bundles)
            facts["glibc_floor"] = None
            libs = ", ".join(p.name for p in asset["bundle"]) or "(none in the import closure)"
            print(f"  {platform}: bundling CUDA libraries from {toolkit}: {libs}")
            archive = build_windows_archive(asset, binary_digest, out_dir,
                                            _build_info(version, commit, platform, facts,
                                                        binary_digest, asset["bundle"],
                                                        vision_digest),
                                            toolkit)
        else:
            bundles = [resolve_linux_bundle(asset["src"], toolkit)]
            if asset["vision"] is not None:
                bundles.append(resolve_linux_bundle(asset["vision"]["src"], toolkit))
            asset["bundle"] = _merge_bundles(*bundles)
            facts["glibc_floor"] = read_glibc_floor()
            libs = ", ".join(p.name for p in asset["bundle"]) or "(none in the DT_NEEDED closure)"
            print(f"  {platform}: bundling CUDA libraries from {toolkit}: {libs}")
            print(f"  {platform}: GLIBC_FLOOR = {facts['glibc_floor']} (build host)")
            archive = build_linux_archive(asset, binary_digest, out_dir,
                                          _build_info(version, commit, platform, facts,
                                                      binary_digest, asset["bundle"],
                                                      vision_digest),
                                          toolkit)
        print(f"  packed {archive.name} ({archive.stat().st_size} bytes, "
              f"binary md5 {binary_digest['md5']})")
        verify_archive(archive, asset, binary_digest)     # the gate; GateError aborts the run
        print(f"  gate OK: {archive.name} round-trips, members present, packaged binary digests "
              f"match {BUILD_INFO_NAME}, every packaged import resolves from the archive "
              f"directory alone")
        records.append({**asset, "archive": archive})

    manifest = write_manifest(records, out_dir, version)
    check_manifest(manifest, records)
    warn_stale(out_dir, records, manifest)
    print(f"package_release.py: {len(records)} asset(s) + {MANIFEST_NAME} in {out_dir}; "
          f"every archive passed the pre-publish gate")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_repo = Path(__file__).resolve().parents[1]
    ap.add_argument("--repo", type=Path, default=default_repo,
                    help=f"repository root (default: {default_repo})")
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: <repo>/dist)")
    ap.add_argument("--cuda-toolkit", type=Path, default=None,
                    help="CUDA toolkit root (default: from build-release/CMakeCache.txt)")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--vision-binary", type=Path, default=None,
                       help="ship this strata-vision build as the encoder, instead of searching "
                            f"the {BUILD_DIR_NAME}/ build directory (vision/bin, then bin, then "
                            "its root) for strata-vision / strata-vision.exe")
    group.add_argument("--no-vision-binary", action="store_true",
                       help="package without the encoder (a partial build, on purpose); "
                            f"{BUILD_INFO_NAME} records the omission as null "
                            "vision_binary_md5 / vision_binary_sha256")
    args = ap.parse_args(argv)
    repo = args.repo.resolve()
    out_dir = (args.out or repo / "dist").resolve()
    try:
        return package(repo, out_dir, cuda_toolkit=args.cuda_toolkit,
                       vision_binary=args.vision_binary,
                       no_vision_binary=args.no_vision_binary)
    except PackageError as e:
        print(f"package_release.py: {e}", file=sys.stderr)
        return 4
    except GateError as e:
        print(f"package_release.py: PRE-PUBLISH GATE FAILED: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
