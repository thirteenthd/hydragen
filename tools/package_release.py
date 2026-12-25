#!/usr/bin/env python3
"""HydraGen precompiled release packager (v0.3.3 Stage C, Worker 7b).

Collects the built `hydragen_serve` binaries that exist in this tree, packs one zip
archive per platform, writes a single checksum sidecar (md5 + sha256 for every asset,
generated from the files on disk in the same run - never hand-typed), and gates every
archive BEFORE it is published: the archive is re-opened, the expected members are
asserted present, and the binary inside is re-hashed and compared against the sidecar
entry. A packager that cannot prove the archive round-trips exits non-zero.

Honesty law: the packager claims exactly the platforms whose binary it found and
classified from the file's own bytes (PE machine / ELF class+machine). A platform with
no built binary in `build-release/` is printed as "not claimed" and emits no asset.

Usage:
    python tools/package_release.py [--repo DIR] [--out DIR]

Exit codes:
    0  assets packaged, every archive passed the round-trip gate
    2  no built binary found for any platform (nothing to package - say so plainly)
    3  the pre-publish archive gate failed (member missing, digest mismatch, unreadable)
    4  environment error (no HYDRAGEN_VERSION, no git commit, ambiguous platform)

The release steps around this tool are documented in docs/RELEASE_WORKFLOW.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

MD5_RE = re.compile(r"[0-9a-f]{32}")
SHA256_RE = re.compile(r"[0-9a-f]{64}")
COMMIT_RE = re.compile(r"[0-9a-f]{12,40}")
MIN_BINARY_BYTES = 512          # a real executable; anything smaller is not a build product
VERSION_RE = re.compile(r'set\(HYDRAGEN_VERSION\s+"([0-9][0-9.]*)"\)')

# The canonical build output directory install.sh / install.ps1 / update.sh / update.ps1 use.
BUILD_DIR_NAME = "build-release"
BINARY_NAMES = ("hydragen_serve", "hydragen_serve.exe")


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


# ------------------------------------------------------------------ archive assembly

def build_archive(asset: dict, binary_digest: dict, out_dir: Path, version: str,
                  commit: str) -> Path:
    """One zip per platform: the binary under its own name + BUILD-INFO.json provenance."""
    archive_path = out_dir / f"hydragen-{version}-{asset['platform']}.zip"
    build_info = {
        "version": version,
        "platform": asset["platform"],
        "source_commit": commit,
        "binary": {"name": asset["member"], **binary_digest},
        "packed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "packed_by": "tools/package_release.py",
    }
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(asset["src"], arcname=asset["member"])
        zf.writestr("BUILD-INFO.json", json.dumps(build_info, indent=1) + "\n")
    return archive_path


def verify_archive(archive_path: Path, asset: dict, binary_digest: dict) -> None:
    """The pre-publish gate: re-open the archive, assert the expected members are present,
    and prove the binary inside matches the checksum sidecar's entry for it. Raises
    GateError on anything short of proof - the packager must then exit non-zero."""
    expected_members = {asset["member"], "BUILD-INFO.json"}
    try:
        with zipfile.ZipFile(archive_path) as zf:
            names = set(zf.namelist())
            if not expected_members <= names:
                raise GateError(f"{archive_path.name}: missing members "
                                f"{sorted(expected_members - names)} (have {sorted(names)})")
            info = json.loads(zf.read("BUILD-INFO.json"))
            if info.get("binary", {}).get("md5") != binary_digest["md5"] or \
                    info.get("binary", {}).get("sha256") != binary_digest["sha256"]:
                raise GateError(f"{archive_path.name}: BUILD-INFO.json digests do not match "
                                f"the on-disk binary")
            with tempfile.TemporaryDirectory(prefix="hg-pack-gate-") as td:
                zf.extract(asset["member"], td)
                inner = Path(td) / asset["member"]
                if not inner.is_file():
                    raise GateError(f"{archive_path.name}: member {asset['member']} did not "
                                    f"extract to a file")
                got = digest_file(inner)
            if got["md5"] != binary_digest["md5"] or got["sha256"] != binary_digest["sha256"]:
                raise GateError(f"{archive_path.name}: the binary inside hashes to "
                                f"md5={got['md5']} sha256={got['sha256']}, sidecar says "
                                f"md5={binary_digest['md5']} sha256={binary_digest['sha256']}")
    except zipfile.BadZipFile as e:
        raise GateError(f"{archive_path.name}: not a readable zip archive: {e}") from e


# ------------------------------------------------------------------ sidecar

def write_sidecar(records: list[dict], out_dir: Path, version: str) -> Path:
    """One checksum file for every asset: md5 AND sha256 per asset, generated from the
    files on disk in this same run. Digest lengths are asserted by digest_file() before
    any of it reaches the disk."""
    sidecar = out_dir / f"hydragen-{version}-checksums.txt"
    lines = [
        f"# HydraGen {version} release asset checksums",
        f"# generated {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} by "
        f"tools/package_release.py from the files on disk (same run, never hand-typed)",
        "# format: md5  sha256  size_bytes  kind  name",
    ]
    for rec in records:
        for kind, path in (("binary", rec["src"]), ("archive", rec["archive"])):
            d = digest_file(path)          # recomputed from disk; lengths asserted here
            lines.append(f"{d['md5']}  {d['sha256']}  {d['size']}  {kind}  {path.name}")
    sidecar.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sidecar


def check_sidecar(sidecar: Path, records: list[dict]) -> None:
    """Close the loop: re-read the sidecar from disk and re-prove every line against the
    files it names (a sidecar that does not match its own assets fails the run)."""
    for line in sidecar.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        md5_hex, sha_hex, size_s, kind, name = line.split("  ")
        if not MD5_RE.fullmatch(md5_hex) or not SHA256_RE.fullmatch(sha_hex):
            raise GateError(f"{sidecar.name}: line is not md5(32 hex)+sha256(64 hex): {line!r}")
        path = None
        for rec in records:
            if kind == "binary" and rec["src"].name == name:
                path = rec["src"]
            elif kind == "archive" and rec["archive"].name == name:
                path = rec["archive"]
        if path is None or not path.is_file():
            raise GateError(f"{sidecar.name}: line names no asset on disk: {line!r}")
        d = digest_file(path)
        if (d["md5"], d["sha256"], d["size"]) != (md5_hex, sha_hex, int(size_s)):
            raise GateError(f"{sidecar.name}: line does not match {path} on disk: {line!r}")


# ------------------------------------------------------------------ main

def package(repo: Path, out_dir: Path, commit: str | None = None) -> int:
    version = read_version(repo)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets = collect_binaries(repo)
    if not assets:
        return 2
    if commit is None:
        commit = source_commit(repo)
    records = []
    for asset in assets:
        binary_digest = digest_file(asset["src"])
        archive = build_archive(asset, binary_digest, out_dir, version, commit)
        print(f"  packed {archive.relative_to(out_dir)} "
              f"({archive.stat().st_size} bytes, binary md5 {binary_digest['md5']})")
        verify_archive(archive, asset, binary_digest)     # the gate; GateError aborts the run
        print(f"  gate OK: {archive.name} round-trips, member digests match the sidecar entry")
        records.append({**asset, "archive": archive})
    sidecar = write_sidecar(records, out_dir, version)
    check_sidecar(sidecar, records)
    print(f"package_release.py: {len(records)} asset(s) + {sidecar.name} in {out_dir}; "
          f"every archive passed the pre-publish gate")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_repo = Path(__file__).resolve().parents[1]
    ap.add_argument("--repo", type=Path, default=default_repo,
                    help=f"repository root (default: {default_repo})")
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: <repo>/dist)")
    args = ap.parse_args(argv)
    repo = args.repo.resolve()
    out_dir = (args.out or repo / "dist").resolve()
    try:
        return package(repo, out_dir)
    except PackageError as e:
        print(f"package_release.py: {e}", file=sys.stderr)
        return 4
    except GateError as e:
        print(f"package_release.py: PRE-PUBLISH GATE FAILED: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())