"""v0.3.3 Stage C Worker 7b: release packager gate tests.

Three suites:

1. Packager unit tests for tools/package_release.py: asset collection (a platform is
   claimed only when a built binary exists there and its own bytes prove the platform),
   the checksum sidecar (md5 + sha256 per asset, generated from the files on disk,
   lengths asserted), and the pre-publish archive round-trip gate - including the
   negative case: an archive missing a member must fail the gate.
2. A pin that docs/RELEASE_WORKFLOW.md documents the release steps the tool actually
   implements (every step string the tool honours must appear in the document).
3. A repo-wide forbidden-hostname scan: ms01, modelserver01, bazzite, chung.lan,
   /home/thirteenthd and Users/thirt may appear only in the files allowed to name them
   (the frozen engine trees, the other workers' and the coordinator's files, the
   historical records, and this scanner itself). The allowlist is built from the tree by
   walking every tracked text file and checking each hit against it.

Everything runs offline against temporary fake build trees; no engine is compiled and
no network is touched.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_packager():
    spec = importlib.util.spec_from_file_location(
        "hg_package_release", REPO_ROOT / "tools" / "package_release.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PR = _load_packager()

FAKE_COMMIT = "0123456789abcdef0123456789abcdef01234567"

# The six forbidden hostname tokens, scanned case-sensitively (the literals as given).
FORBIDDEN = ["ms01", "modelserver01", "bazzite", "chung.lan", "/home/thirteenthd", "Users/thirt"]

# Files allowed to name the hosts at this stage: frozen read-only trees, the other
# workers' and the coordinator's files, the historical record trees, and this scanner
# (which names the tokens in order to scan for them). Built as path patterns; every
# tracked text file in the tree is checked against it.
ALLOWED = (
    "engine/src/", "engine/include/",                                    # frozen, zero bytes
    "install.sh", "install.ps1", "update.sh", "update.ps1",             # Worker 7a
    "engine/tools/configure.py", "engine/serve/test_v033_configure_and_prebuilt.py",
    "engine/serve/test_hydragen_install_update_v022.py",                # frozen
    "docs/CHANGES.md", "docs/MODELS.md", "configs/",                    # coordinator, merge cut
    "docs/changes/", "docs/archive/", "doc/", "bench/",                 # historical records
    "engine/serve/test_v033_package_release.py",                        # this scanner
)

# Files this worker owns that must be clean.
OWNED_CLEAN = (
    "docs/RELEASE_WORKFLOW.md", "README.md", "docs/AGENT_INSTALL.md", "docs/TUNING.md",
    "docs/BENCHMARKS.md", "tools/package_release.py",
)

SKIP_EXT = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".zip", ".gz", ".tgz", ".tar",
            ".exe", ".dll", ".so", ".dylib", ".bin", ".pack", ".gguf", ".safetensors",
            ".pdf", ".woff", ".woff2", ".ttf", ".eot", ".mp4", ".webm", ".pyc"}


def _fake_pe(size: int = 4096) -> bytes:
    """A byte string that passes the packager's x64-PE classification (junk body)."""
    buf = bytearray(size)
    for i in range(size):
        buf[i] = (i * 7 + 3) & 0xFF
    buf[0:2] = b"MZ"
    pe_off = 0x80
    buf[0x3C:0x40] = pe_off.to_bytes(4, "little")
    buf[pe_off:pe_off + 4] = b"PE\x00\x00"
    buf[pe_off + 4:pe_off + 6] = (0x8664).to_bytes(2, "little")   # x86-64
    return bytes(buf)


def _fake_elf(size: int = 4096) -> bytes:
    """A byte string that passes the packager's x64-ELF classification (junk body)."""
    buf = bytearray(size)
    for i in range(size):
        buf[i] = (i * 11 + 5) & 0xFF
    buf[0:4] = b"\x7fELF"
    buf[4] = 2                      # ELFCLASS64
    buf[5] = 1                      # little endian
    buf[16:18] = (2).to_bytes(2, "little")     # ET_EXEC
    buf[18:20] = (0x3E).to_bytes(2, "little")  # EM_X86_64
    return bytes(buf)


def _make_repo(tmp: Path, *, windows: bool = True, linux: bool = False,
               version: str = "9.9.9") -> Path:
    (tmp / "engine").mkdir(parents=True, exist_ok=True)
    (tmp / "engine" / "CMakeLists.txt").write_text(
        'project(strata VERSION 0.1.60 LANGUAGES CXX)\n'
        f'set(HYDRAGEN_VERSION "{version}")\n', encoding="utf-8")
    build = tmp / "build-release"
    build.mkdir(exist_ok=True)
    if windows:
        (build / "hydragen_serve.exe").write_bytes(_fake_pe())
    if linux:
        (build / "hydragen_serve").write_bytes(_fake_elf())
    return tmp


def _run_package(tmp: Path, **kw) -> tuple[int, str, list[dict]]:
    """Run the packager end to end on a fake repo; return (exit code, stdout, records)."""
    buf = io.StringIO()
    out_dir = tmp / "dist"
    with contextlib.redirect_stdout(buf):
        rc = PR.package(tmp, out_dir, commit=kw.pop("commit", FAKE_COMMIT))
    records = []
    for line in buf.getvalue().splitlines():
        m = re.search(r"packed (hydragen-[\w.\-]+\.zip)", line)
        if m:
            records.append({"archive": out_dir / m.group(1)})
    return rc, buf.getvalue(), records


class PackagerUnitTests(unittest.TestCase):
    def test_classify_claims_platform_from_bytes_not_names(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            pe = p / "hydragen_serve"            # a PE under the Linux name
            pe.write_bytes(_fake_pe())
            self.assertEqual(PR.classify_binary(pe), "windows-x86_64")
            elf = p / "hydragen_serve.exe"       # an ELF under the Windows name
            elf.write_bytes(_fake_elf())
            self.assertEqual(PR.classify_binary(elf), "linux-x86_64")
            junk = p / "hydragen_serve.exe"
            junk.write_bytes(b"not a binary at all" * 100)
            self.assertIsNone(PR.classify_binary(junk))
            tiny = p / "tiny"
            tiny.write_bytes(b"MZ" + b"\x00" * 16)
            self.assertIsNone(PR.classify_binary(tiny))

    def test_collect_emits_exactly_the_assets_that_exist(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), windows=True, linux=False)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                assets = PR.collect_binaries(repo)
            self.assertEqual([a["platform"] for a in assets], ["windows-x86_64"])
            self.assertEqual(assets[0]["member"], "hydragen_serve.exe")
            self.assertEqual(assets[0]["src"], repo / "build-release" / "hydragen_serve.exe")
            # the missing platform is said plainly, not claimed
            self.assertIn("hydragen_serve: not present", buf.getvalue())
            self.assertIn("not claimed", buf.getvalue())
            self.assertNotIn("linux-x86_64 asset", buf.getvalue())

    def test_collect_refuses_unknown_magic(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), windows=False, linux=False)
            (repo / "build-release" / "hydragen_serve.exe").write_bytes(b"junk" * 400)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                assets = PR.collect_binaries(repo)
            self.assertEqual(assets, [])
            self.assertIn("platform not provable, not claimed", buf.getvalue())

    def test_collect_refuses_two_builds_claiming_one_platform(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), windows=True, linux=False)
            (repo / "build-release" / "hydragen_serve").write_bytes(_fake_pe())
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(PR.PackageError):
                    PR.collect_binaries(repo)

    def test_no_binaries_exits_2_with_a_plain_message(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), windows=False, linux=False)
            rc, out, _ = _run_package(repo)
            self.assertEqual(rc, 2)
            self.assertIn("Zero assets emitted", out)
            self.assertFalse((repo / "dist" / "hydragen-9.9.9-checksums.txt").exists())

    def test_sidecar_is_generated_from_disk_with_asserted_lengths(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), windows=True, linux=True)
            rc, _, _ = _run_package(repo)
            self.assertEqual(rc, 0)
            sidecar = repo / "dist" / "hydragen-9.9.9-checksums.txt"
            self.assertTrue(sidecar.is_file())
            rows = [ln for ln in sidecar.read_text(encoding="utf-8").splitlines()
                    if ln and not ln.startswith("#")]
            # two platforms x (binary + archive) = four rows
            self.assertEqual(len(rows), 4)
            by_name: dict[str, tuple[str, str, str, int]] = {}
            for row in rows:
                md5_hex, sha_hex, size_s, kind, name = row.split("  ")
                self.assertRegex(md5_hex, r"^[0-9a-f]{32}$")     # length law, asserted
                self.assertRegex(sha_hex, r"^[0-9a-f]{64}$")
                self.assertNotIn(name, by_name, f"duplicate sidecar row for {name}")
                by_name[name] = (kind, md5_hex, sha_hex, int(size_s))
            # exactly the four assets that exist: one binary + one archive per platform
            self.assertEqual(set(by_name), {
                "hydragen_serve.exe", "hydragen-9.9.9-windows-x86_64.zip",
                "hydragen_serve", "hydragen-9.9.9-linux-x86_64.zip"})
            for name, (kind, md5_hex, sha_hex, size_bytes) in by_name.items():
                path = ((repo / "build-release") if kind == "binary" else (repo / "dist")) / name
                disk = path.read_bytes()
                self.assertEqual(md5_hex, hashlib.md5(disk).hexdigest())
                self.assertEqual(sha_hex, hashlib.sha256(disk).hexdigest())
                self.assertEqual(size_bytes, len(disk))

    def test_archive_round_trip_gate_passes_on_a_good_pack(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), windows=True, linux=True)
            rc, _, _ = _run_package(repo)
            self.assertEqual(rc, 0)
            for platform, member in (("windows-x86_64", "hydragen_serve.exe"),
                                     ("linux-x86_64", "hydragen_serve")):
                archive = repo / "dist" / f"hydragen-9.9.9-{platform}.zip"
                with zipfile.ZipFile(archive) as zf:
                    self.assertEqual(set(zf.namelist()), {member, "BUILD-INFO.json"})
                    info = json.loads(zf.read("BUILD-INFO.json"))
                    self.assertEqual(info["version"], "9.9.9")
                    self.assertEqual(info["platform"], platform)
                    self.assertEqual(info["source_commit"], FAKE_COMMIT)
                    with tempfile.TemporaryDirectory() as td2:
                        zf.extract(member, td2)
                        inner = (Path(td2) / member).read_bytes()
                original = (repo / "build-release" / member).read_bytes()
                self.assertEqual(inner, original)               # byte-exact round trip
                self.assertEqual(info["binary"]["md5"], hashlib.md5(original).hexdigest())
                self.assertEqual(info["binary"]["sha256"], hashlib.sha256(original).hexdigest())
                # the gate itself passes on the good archive
                PR.verify_archive(archive, {"member": member}, info["binary"])

    def test_gate_fails_when_the_archive_is_missing_a_member(self):
        # the required negative case: an archive without the binary must fail the gate
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / "bad.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("BUILD-INFO.json", json.dumps({"binary": {"md5": "0" * 32,
                                                                      "sha256": "0" * 64}}))
            with self.assertRaises(PR.GateError) as ctx:
                PR.verify_archive(archive, {"member": "hydragen_serve.exe"},
                                  {"md5": "0" * 32, "sha256": "0" * 64})
            self.assertIn("missing members", str(ctx.exception))

    def test_gate_fails_when_the_inner_binary_was_tampered_with(self):
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / "tampered.zip"
            real = _fake_pe()
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("hydragen_serve.exe", b"tampered body that is not the build")
                zf.writestr("BUILD-INFO.json", json.dumps(
                    {"binary": {"md5": hashlib.md5(real).hexdigest(),
                                "sha256": hashlib.sha256(real).hexdigest()}}))
            with self.assertRaises(PR.GateError) as ctx:
                PR.verify_archive(archive, {"member": "hydragen_serve.exe"},
                                  {"md5": hashlib.md5(real).hexdigest(),
                                   "sha256": hashlib.sha256(real).hexdigest()})
            self.assertIn("sidecar says", str(ctx.exception))

    def test_gate_fails_on_a_corrupt_archive(self):
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / "corrupt.zip"
            archive.write_bytes(b"this is not a zip file" * 100)
            with self.assertRaises(PR.GateError):
                PR.verify_archive(archive, {"member": "hydragen_serve.exe"},
                                  {"md5": "0" * 32, "sha256": "0" * 64})

    def test_main_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            # no built binaries -> 2 (and no git needed for this path)
            repo = _make_repo(Path(td) / "empty", windows=False, linux=False)
            rc = PR.main(["--repo", str(repo), "--out", str(Path(td) / "out1")])
            self.assertEqual(rc, 2)
            # a real git tree -> 0
            gitrepo = _make_repo(Path(td) / "gitrepo", windows=True, linux=False)
            for cmd in (["init", "-q"], ["add", "-A"],
                        ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "x"]):
                r = subprocess.run(["git", "-C", str(gitrepo), *cmd], capture_output=True)
                self.assertEqual(r.returncode, 0, r.stderr)
            rc = PR.main(["--repo", str(gitrepo), "--out", str(Path(td) / "out2")])
            self.assertEqual(rc, 0)
            self.assertTrue((Path(td) / "out2" / "hydragen-9.9.9-windows-x86_64.zip").is_file())
            # a tree without git and without a COMMIT -> 4 (environment error)
            nogit = _make_repo(Path(td) / "nogit", windows=True, linux=False)
            rc = PR.main(["--repo", str(nogit), "--out", str(Path(td) / "out3")])
            self.assertEqual(rc, 4)


class ReleaseWorkflowPinTests(unittest.TestCase):
    """docs/RELEASE_WORKFLOW.md must document the steps the packager implements."""

    REQUIRED_STRINGS = (
        "tools/package_release.py",                    # the tool itself
        "engine/CMakeLists.txt",                       # version source
        "HYDRAGEN_VERSION",
        "build-release/hydragen_serve",                # the canonical build output
        "windows-x86_64",                              # claimed platforms
        "linux-x86_64",
        "BUILD-INFO.json",                             # the in-archive provenance member
        "hydragen-<version>-<platform>.zip",           # the archive name
        "hydragen-<version>-checksums.txt",            # the sidecar name
        "md5", "sha256",                               # both digests per asset
        "32 hex chars for md5, 64 for sha256",         # the length law
        "exactly the assets that exist",               # the honesty law
        "not claimed",                                 # missing platforms said plainly
        "re-opens it",                                 # the gate re-opens the archive
        "round-trips",                                 # the gate's proof wording
        "same run",                                    # sidecar generated in the same run
        "`0` — assets packaged",                       # exit codes as implemented
        "`2` — no built binary found",
        "`3` — the pre-publish archive gate failed",
        "`4` — environment error",
    )

    def test_release_workflow_documents_the_implemented_steps(self):
        doc = (REPO_ROOT / "docs" / "RELEASE_WORKFLOW.md").read_text(encoding="utf-8")
        missing = [s for s in self.REQUIRED_STRINGS if s not in doc]
        self.assertEqual(missing, [], f"RELEASE_WORKFLOW.md is missing: {missing}")

    def test_release_workflow_names_no_forbidden_host(self):
        doc = (REPO_ROOT / "docs" / "RELEASE_WORKFLOW.md").read_text(encoding="utf-8")
        for tok in FORBIDDEN:
            self.assertNotIn(tok, doc)


class ForbiddenHostnameScanTests(unittest.TestCase):
    """Repo-wide scan: the forbidden hosts may appear only where they are allowed."""

    def _tracked_text_files(self):
        r = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files", "-z"],
                           capture_output=True)
        if r.returncode == 0:
            rels = [x for x in r.stdout.decode("utf-8").split("\0") if x]
        else:
            rels = []
            for p in REPO_ROOT.rglob("*"):
                if p.is_file() and ".git" not in p.parts:
                    rels.append(str(p.relative_to(REPO_ROOT)).replace("\\", "/"))
        for rel in rels:
            p = REPO_ROOT / rel
            if p.suffix.lower() in SKIP_EXT or not p.is_file():
                continue
            try:
                with open(p, "rb") as f:
                    if b"\x00" in f.read(4096):
                        continue          # binary file: never a hostname reference
            except OSError:
                continue
            yield rel, p

    def test_no_forbidden_host_outside_the_allowlist(self):
        hits: dict[str, list[str]] = {}
        for rel, p in self._tracked_text_files():
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            found = [t for t in FORBIDDEN if t in text]
            if found:
                hits[rel] = found
        outside = {rel: toks for rel, toks in hits.items()
                   if not any(rel.startswith(a) for a in ALLOWED)}
        self.assertEqual(outside, {},
                         "forbidden hostname tokens outside the allowlist: "
                         + json.dumps(outside, indent=1))
        # the scan actually saw the tree (a vacuous pass would be a broken test)
        self.assertGreater(len(hits), 0,
                           "the scan found no token anywhere - the allowlist logic is "
                           "not being exercised; check the token list")
        print(f"\n  allowlist hits ({len(hits)} files, allowed to name the hosts):")
        for rel in sorted(hits):
            print(f"    {rel}: {hits[rel]}")

    def test_files_this_worker_owns_are_clean(self):
        for rel in OWNED_CLEAN:
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"{rel} is missing")
            text = p.read_text(encoding="utf-8")
            for tok in FORBIDDEN:
                self.assertNotIn(tok, text, f"{rel} contains forbidden token {tok!r}")
        for p in sorted((REPO_ROOT / "docs" / "reports").glob("*.md")):
            text = p.read_text(encoding="utf-8")
            for tok in FORBIDDEN:
                self.assertNotIn(tok, text,
                                 f"{p.relative_to(REPO_ROOT)} contains forbidden token {tok!r}")


if __name__ == "__main__":
    unittest.main(verbosity=2)