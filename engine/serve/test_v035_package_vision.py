"""v0.3.5 Lane 3 (V4a): the release archive carries the strata-vision picture encoder.

The contract under test is the one the serve side depends on.  The CPU-default picture
reader starts the encoder by name from the directory it lives in
(engine/strata_control/vision_reader.py: CPU_READER = "strata-vision",
GPU_READER = "strata-vision-hip", SYCL_READER = "strata-vision-sycl"), so a release
archive that installs hydragen_serve(.exe) into build-release/ must install the encoder
beside it under exactly that name - or say plainly, in the provenance file, that it
deliberately did not.

What this suite pins:

1. Discovery: the encoder is looked for in the build directory in a fixed order -
   vision/bin, then bin, then the build directory itself, each under both spellings -
   and the first hit wins.  --vision-binary <path> overrides that search for a build
   whose encoder lives elsewhere; a --vision-binary that is not a file is a packaging
   error (exit 4), not a silent fall back to the search.
2. Failing closed: an archive with no encoder found aborts the run (exit 3) naming every
   searched location.  Shipping a partial build is possible only on purpose, through
   --no-vision-binary, and BUILD_INFO.json then records the omission as a null
   vision_binary_md5 / vision_binary_sha256 pair.  An encoder that is not an executable
   of this archive's platform is refused for the same reason the serve binary is.
3. Layout and provenance: the encoder sits flat at the archive root beside the serve
   binary, under the reader's name (never renamed, never aliased), mode 0755 in the
   tarball, and its digests on disk are what BUILD_INFO.json claims.
4. The pre-publish gate over the encoder: a missing member, a tampered member, an
   unrecorded encoder, a recorded pair with no encoder, and the self-containment walk
   (PE imports on Windows, RUNPATH plus the loader on Linux) run over the encoder exactly
   as they run over the serve binary.

Everything runs offline against temporary fake build trees: no engine is compiled, no
network is touched, and no Linux binutils is needed - the Linux self-containment walk is
exercised through fixtures, the way the v0.3.3 suite does it.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import re
import struct
import subprocess
import tarfile
import tempfile
import unittest
from unittest import mock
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
RUNPATH_OK = " 0x000000000000001d (RUNPATH) Library runpath: [$ORIGIN:$ORIGIN/lib]\n"
RUNPATH_ONE = " 0x000000000000001d (RUNPATH) Library runpath: [$ORIGIN]\n"
VISION_READER_SOURCE = REPO_ROOT / "engine" / "strata_control" / "vision_reader.py"


# ------------------------------------------------------------------ synthetic binaries

def _fake_pe(size: int = 4096) -> bytes:
    """An x64-PE header with a junk body and NO import directory."""
    buf = bytearray(size)
    for i in range(size):
        buf[i] = (i * 7 + 3) & 0xFF
    buf[0:2] = b"MZ"
    pe_off = 0x80
    buf[0x3C:0x40] = pe_off.to_bytes(4, "little")
    buf[pe_off:pe_off + 4] = b"PE\x00\x00"
    buf[pe_off + 4:pe_off + 6] = (0x8664).to_bytes(2, "little")     # Machine: x86-64
    buf[pe_off + 6:pe_off + 8] = (1).to_bytes(2, "little")          # NumberOfSections
    buf[pe_off + 20:pe_off + 22] = (240).to_bytes(2, "little")      # SizeOfOptionalHeader
    opt = pe_off + 24
    buf[opt:opt + 2] = (0x20B).to_bytes(2, "little")                # PE32+ magic
    buf[opt + 112:opt + 112 + 128] = b"\x00" * 128                  # zero data directories
    return bytes(buf)


def _fake_pe_with_imports(import_dlls: list[str]) -> bytes:
    """A structurally valid PE32+ whose import directory names import_dlls (the layout
    every modern toolchain emits: a plain ASCIIZ name at the descriptor's Name RVA)."""
    SEC_VA, SEC_RAW = 0x1000, 0x200
    opt_size = 240
    n = len(import_dlls)
    desc_area = (n + 1) * 20
    name_rvas, names_blob = [], b""
    for d in import_dlls:
        name_rvas.append(SEC_VA + desc_area + len(names_blob))
        names_blob += d.encode() + b"\x00"
    ith_area = SEC_VA + desc_area + len(names_blob)
    descs = b""
    for i in range(n):
        ith_rva = ith_area + i * 8
        descs += struct.pack("<IIIII", ith_rva, 0, 0, name_rvas[i], ith_rva)
    descs += b"\x00" * 20
    iat = b"".join(struct.pack("<Q", r) for r in name_rvas)
    content = descs + names_blob + iat
    content += b"\xcc" * ((512 - len(content) % 512) % 512)

    dos = bytearray(0x40)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x40)
    nt = bytearray(b"PE\x00\x00")
    nt += struct.pack("<HHIIIHH", 0x8664, 1, 0, 0, 0, opt_size, 0x22)
    opt = bytearray(opt_size)
    struct.pack_into("<H", opt, 0, 0x20B)
    struct.pack_into("<II", opt, 112 + 1 * 8, SEC_VA, len(content))   # dir 1: import
    nt += opt
    nt += struct.pack("<8sIIIIIIHHI", b".rdata\x00\x00\x00", len(content), SEC_VA,
                      len(content), SEC_RAW, 0, 0, 0, 0, 0)
    headers = bytes(dos) + bytes(nt)
    headers += b"\x00" * (SEC_RAW - len(headers))
    return headers + content


def _fake_elf(size: int = 4096) -> bytes:
    buf = bytearray(size)
    for i in range(size):
        buf[i] = (i * 11 + 5) & 0xFF
    buf[0:4] = b"\x7fELF"
    buf[4] = 2                       # ELFCLASS64
    buf[5] = 1                       # little endian
    buf[16:18] = (2).to_bytes(2, "little")     # ET_EXEC
    buf[18:20] = (0x3E).to_bytes(2, "little")  # EM_X86_64
    return bytes(buf)


# ------------------------------------------------------------------ fake build trees

def _make_toolkit(tmp: Path) -> Path:
    root = tmp / "faketk" / "CUDA" / "v13.5"
    (root / "bin" / "x64").mkdir(parents=True)
    (root / "lib").mkdir(parents=True)
    (root / "EULA.txt").write_text("Fake CUDA EULA for offline tests.\n", encoding="utf-8")
    return root


def _make_repo(tmp: Path, *, windows: bool = True, linux: bool = False,
               version: str = "9.9.9", toolkit: Path | None = None,
               encoder: str | None = "vision/bin") -> Path:
    """A fake repo whose build-release/ carries the serve binary and, unless encoder is
    None, a strata-vision build under `encoder` (a path relative to build-release/, or ""
    for the build directory root)."""
    (tmp / "engine").mkdir(parents=True, exist_ok=True)
    (tmp / "engine" / "CMakeLists.txt").write_text(
        'project(strata VERSION 0.1.60 LANGUAGES CXX)\n'
        f'set(HYDRAGEN_VERSION "{version}")\n', encoding="utf-8")
    tk = toolkit or _make_toolkit(tmp)
    build = tmp / PR.BUILD_DIR_NAME
    build.mkdir(exist_ok=True)
    cache = [
        "CMAKE_BUILD_TYPE:STRING=Release",
        "CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=86-real",
        "STRATA_WINDOW_MAX_T:STRING=16",
        f"CMAKE_CUDA_COMPILER:STRING={tk / 'bin' / 'nvcc.exe'}",
    ]
    (build / "CMakeCache.txt").write_text("\n".join(cache) + "\n", encoding="utf-8")
    if windows:
        (build / "hydragen_serve.exe").write_bytes(_fake_pe())
    if linux:
        (build / "hydragen_serve").write_bytes(_fake_elf())
    if encoder is not None:
        if windows:
            _place_encoder(build, encoder, "strata-vision.exe", _fake_pe())
        if linux:
            _place_encoder(build, encoder, "strata-vision", _fake_elf())
    return tmp


def _place_encoder(build: Path, rel: str, name: str, body: bytes) -> Path:
    where = build if rel == "" else build / rel
    where.mkdir(parents=True, exist_ok=True)
    path = where / name
    path.write_bytes(body)
    return path


def _run_package(repo: Path, **kw) -> tuple[int, str]:
    """Run the packager end to end on a fake repo; return (exit code, stdout)."""
    buf = io.StringIO()
    kw.setdefault("commit", FAKE_COMMIT)
    with contextlib.redirect_stdout(buf):
        rc = PR.package(repo, repo / "dist", **kw)
    return rc, buf.getvalue()


def _asset(build: Path, *, platform: str, with_encoder: bool,
           encoder_body: bytes | None = None) -> dict:
    """An assembled asset dict of the shape package() hands the archive writers and the
    gate: the serve binary plus, when with_encoder is set, the encoder record."""
    serve_member = "hydragen_serve.exe" if platform == "windows-x86_64" else "hydragen_serve"
    asset = {"platform": platform, "member": serve_member,
             "src": build / serve_member, "bundle": []}
    if with_encoder:
        vis_member = PR.VISION_MEMBER_NAMES[platform]
        vis_src = build / vis_member
        if not vis_src.is_file():
            vis_src.write_bytes(encoder_body or _fake_pe())
        asset["vision"] = {"src": vis_src, "member": vis_member,
                           "digest": PR.digest_file(vis_src)}
    return asset


def _linux_tools(name):
    """shutil.which stand-in: a Linux binutils path for readelf/ldd, nothing else."""
    return f"/usr/bin/{name}" if name in ("readelf", "ldd") else None


def _facts() -> dict:
    return {"cuda_version": "13.5", "cuda_architectures": ["86-real"],
            "window_max_t": 16, "glibc_floor": None}


# ------------------------------------------------------------------ discovery

class VisionDiscoveryTests(unittest.TestCase):
    def test_search_order_is_vision_bin_then_bin_then_the_build_root(self):
        with tempfile.TemporaryDirectory() as td:
            build = Path(td) / PR.BUILD_DIR_NAME
            paths = PR.vision_search_paths(build)
            shown = [p.relative_to(build).as_posix() for p in paths]
            self.assertEqual(shown, [
                "vision/bin/strata-vision", "vision/bin/strata-vision.exe",
                "bin/strata-vision", "bin/strata-vision.exe",
                "strata-vision", "strata-vision.exe"])
            # the search order and the failure message agree with each other
            described = PR.describe_vision_search(build).replace("\\", "/")
            for part in ("vision/bin/strata-vision(.exe)", "bin/strata-vision(.exe)"):
                self.assertIn(part, described)
            self.assertIn(f"{PR.BUILD_DIR_NAME}/strata-vision(.exe)", described)

    def test_encoder_is_found_and_the_first_location_wins(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), encoder="vision/bin")
            build = repo / PR.BUILD_DIR_NAME
            first = _place_encoder(build, "bin", "strata-vision.exe", _fake_pe(2048))
            _place_encoder(build, "", "strata-vision.exe", _fake_pe(1024))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                found = PR.find_vision_binary(repo, None)
            self.assertEqual(found, build / "vision" / "bin" / "strata-vision.exe")
            self.assertTrue(found.stat().st_size > first.stat().st_size)   # the deepest hit is
            self.assertIn("vision encoder", buf.getvalue())                 # not the last one

    def test_discovery_falls_through_bin_then_the_build_directory_root(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), encoder=None)
            build = repo / PR.BUILD_DIR_NAME
            in_bin = _place_encoder(build, "bin", "strata-vision.exe", _fake_pe())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(PR.find_vision_binary(repo, None), in_bin)
            in_bin.unlink()
            at_root = _place_encoder(build, "", "strata-vision.exe", _fake_pe())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(PR.find_vision_binary(repo, None), at_root)

    def test_vision_binary_flag_overrides_the_search_order(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            repo = _make_repo(tmp, encoder="vision/bin")
            elsewhere = tmp / "other-build" / "strata-vision.exe"
            elsewhere.parent.mkdir(parents=True, exist_ok=True)
            elsewhere.write_bytes(_fake_pe(2048))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                found = PR.find_vision_binary(repo, elsewhere)
            self.assertEqual(found, elsewhere)
            self.assertIn("from --vision-binary", buf.getvalue())
            # and through the packaging entry point the flag is what ships
            rc, out = _run_package(repo, vision_binary=elsewhere)
            self.assertEqual(rc, 0, out)
            with zipfile.ZipFile(repo / "dist" / "hydragen-windows-cuda-x86_64.zip") as zf:
                self.assertIn("strata-vision.exe", zf.namelist())
                self.assertEqual(hashlib.md5(zf.read("strata-vision.exe")).hexdigest(),
                                 hashlib.md5(elsewhere.read_bytes()).hexdigest())

    def test_vision_binary_flag_that_is_not_a_file_is_a_packaging_error(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            repo = _make_repo(tmp, encoder="vision/bin")
            missing = tmp / "nowhere" / "strata-vision.exe"
            with self.assertRaises(PR.PackageError) as ctx:
                PR.find_vision_binary(repo, missing)
            self.assertIn("--vision-binary", str(ctx.exception))
            self.assertIn("is not a file", str(ctx.exception))
            # the searched locations are named too, so the miss is diagnosable
            self.assertIn("was searched at", str(ctx.exception))
            # and it is exit 4 (a bad argument), not the encoder-missing gate exit 3
            rc = PR.main(["--repo", str(repo), "--out", str(tmp / "out"),
                          "--vision-binary", str(missing)])
            self.assertEqual(rc, 4)

    def test_missing_encoder_fails_closed_naming_every_searched_location(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), encoder=None)
            with self.assertRaises(PR.GateError) as ctx:
                _run_package(repo)
            msg = str(ctx.exception).replace("\\", "/")
            self.assertIn("no strata-vision encoder to package", msg)
            searched = PR.describe_vision_search(repo / PR.BUILD_DIR_NAME).replace("\\", "/")
            for part in searched.split(", "):
                self.assertIn(part, msg)
            self.assertIn("each as strata-vision and strata-vision.exe", msg)
            self.assertIn("--no-vision-binary", msg)        # the deliberate way out is named
            self.assertIn("--vision-binary", msg)

    def test_encoder_that_is_not_a_build_product_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), encoder=None)
            stub = _place_encoder(repo / PR.BUILD_DIR_NAME, "vision/bin",
                                  "strata-vision.exe", b"MZ" + b"\x00" * 40)
            with self.assertRaises(PR.GateError) as ctx:
                _run_package(repo)
            self.assertIn(str(stub.stat().st_size), str(ctx.exception))
            self.assertIn("not a build product", str(ctx.exception))

    def test_encoder_of_another_platform_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), encoder=None)
            wrong = _place_encoder(repo / PR.BUILD_DIR_NAME, "vision/bin",
                                   "strata-vision.exe", _fake_elf())
            with self.assertRaises(PR.GateError) as ctx:
                _run_package(repo)
            self.assertIn(str(wrong), str(ctx.exception))
            self.assertIn("this archive is windows-x86_64", str(ctx.exception))


# ------------------------------------------------------------------ layout and provenance

class VisionArchiveTests(unittest.TestCase):
    def test_encoder_ships_flat_at_the_archive_root_under_its_reader_name(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), encoder="vision/bin")
            rc, out = _run_package(repo)
            self.assertEqual(rc, 0, out)
            archive = repo / "dist" / "hydragen-windows-cuda-x86_64.zip"
            with zipfile.ZipFile(archive) as zf:
                names = set(zf.namelist())
            # flat: both executables at the root, no folder, no rename, no alias
            self.assertEqual(names, {"hydragen_serve.exe", "strata-vision.exe",
                                     "BUILD_INFO.json", "EULA.txt"})
            self.assertIn("shipping strata-vision.exe at the archive root", out)

    def test_shipped_names_are_the_reader_names_and_nothing_else(self):
        # engine/strata_control/vision_reader.py starts the CPU reader by name; the archive
        # must carry exactly that name (plus the .exe suffix Windows requires).
        source = VISION_READER_SOURCE.read_text(encoding="utf-8")
        names = dict(re.findall(r'^(CPU|GPU|SYCL)_READER\s*=\s*"([^"]+)"', source,
                                re.MULTILINE))
        self.assertEqual(names["CPU"], "strata-vision")
        self.assertEqual(PR.VISION_MEMBER_NAMES["linux-x86_64"], names["CPU"])
        self.assertEqual(PR.VISION_MEMBER_NAMES["windows-x86_64"], names["CPU"] + ".exe")
        self.assertEqual(set(PR.VISION_BINARY_NAMES), {names["CPU"], names["CPU"] + ".exe"})
        # the GPU readers are separate programs, and the packager never invents or ships a
        # name for them: in its code (comments stripped) the only quoted strata-vision names
        # are the two spellings of the CPU reader
        packager = (REPO_ROOT / "tools" / "package_release.py").read_text(encoding="utf-8")
        code = "\n".join(line.split("#")[0] for line in packager.splitlines())
        literals = set(re.findall(r'"(strata-vision[\w.-]*)"', code))
        self.assertEqual(literals, {names["CPU"], names["CPU"] + ".exe"})
        self.assertNotIn("hydragen-vision", packager)

    def test_build_info_records_both_vision_digests_of_the_file_on_disk(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), encoder="bin")
            rc, _ = _run_package(repo)
            self.assertEqual(rc, 0)
            archive = repo / "dist" / "hydragen-windows-cuda-x86_64.zip"
            with zipfile.ZipFile(archive) as zf:
                info = json.loads(zf.read("BUILD_INFO.json"))
                inside = zf.read("strata-vision.exe")
            on_disk = PR.digest_file(repo / PR.BUILD_DIR_NAME / "bin" / "strata-vision.exe")
            self.assertEqual(info["vision_binary_md5"], on_disk["md5"])
            self.assertEqual(info["vision_binary_sha256"], on_disk["sha256"])
            self.assertEqual(info["vision_binary_md5"], hashlib.md5(inside).hexdigest())
            self.assertEqual(info["vision_binary_sha256"], hashlib.sha256(inside).hexdigest())
            # the field set is still exactly the agreed set plus the endorsed extras
            self.assertEqual(set(info), set(PR.BUILD_INFO_AGREED_FIELDS)
                             | set(PR.BUILD_INFO_EXTRA_FIELDS))
            self.assertIn("vision_binary_md5", PR.BUILD_INFO_EXTRA_FIELDS)
            self.assertIn("vision_binary_sha256", PR.BUILD_INFO_EXTRA_FIELDS)

    def test_no_vision_binary_packages_cleanly_and_records_a_null_pair(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), encoder=None)
            rc, out = _run_package(repo, no_vision_binary=True)
            self.assertEqual(rc, 0, out)
            archive = repo / "dist" / "hydragen-windows-cuda-x86_64.zip"
            with zipfile.ZipFile(archive) as zf:
                names = set(zf.namelist())
                info = json.loads(zf.read("BUILD_INFO.json"))
            self.assertEqual(names, {"hydragen_serve.exe", "BUILD_INFO.json", "EULA.txt"})
            self.assertIsNone(info["vision_binary_md5"])
            self.assertIsNone(info["vision_binary_sha256"])
            self.assertIn("--no-vision-binary", out)
            self.assertIn("null vision_binary_md5 / vision_binary_sha256", out)
            # the gate accepts the null pair for an archive that carries no encoder
            digest = PR.digest_file(repo / PR.BUILD_DIR_NAME / "hydragen_serve.exe")
            asset = {**_asset(repo / PR.BUILD_DIR_NAME, platform="windows-x86_64",
                              with_encoder=False), "vision": None, "bundle": []}
            PR.verify_archive(archive, asset, digest)

    def test_tarball_carries_the_encoder_as_an_executable(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            build = tmp / PR.BUILD_DIR_NAME
            build.mkdir()
            serve = build / "hydragen_serve"
            serve.write_bytes(_fake_elf())
            enc = build / "strata-vision"
            enc.write_bytes(_fake_elf(2048))
            asset = {"platform": "linux-x86_64", "member": "hydragen_serve", "src": serve,
                     "bundle": [], "vision": {"src": enc, "member": "strata-vision",
                                              "digest": PR.digest_file(enc)}}
            facts = _facts()
            facts["glibc_floor"] = "2.28"
            info = PR._build_info("9.9.9", FAKE_COMMIT, "linux-x86_64", facts,
                                  PR.digest_file(serve), [], asset["vision"]["digest"])
            archive = PR.build_linux_archive(asset, PR.digest_file(serve), tmp / "dist",
                                             info, _make_toolkit(tmp))
            with tarfile.open(archive, "r:gz") as tf:
                members = {m.name: m for m in tf.getmembers()}
            self.assertEqual(set(members), {"hydragen_serve", "strata-vision",
                                            "BUILD_INFO.json", "GLIBC_FLOOR", "EULA.txt"})
            self.assertEqual(members["strata-vision"].mode & 0o777, 0o755)
            self.assertEqual(members["hydragen_serve"].mode & 0o777, 0o755)
            self.assertEqual(members["BUILD_INFO.json"].mode & 0o777, 0o644)

    def test_bundled_libraries_are_written_once_even_with_two_executables(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "libcudart.so.13"
            b = Path(td) / "libcublas.so.13"
            c = Path(td) / "libcudart.so.13"          # the same library name from the other binary
            a.write_bytes(b"x")
            b.write_bytes(b"y")
            c.write_bytes(b"x")
            merged = PR._merge_bundles([a, b], [c, b])
            self.assertEqual([p.name for p in merged], ["libcublas.so.13", "libcudart.so.13"])


# ------------------------------------------------------------------ the gate over the encoder

class VisionGateTests(unittest.TestCase):
    def _packaged(self, td: Path) -> tuple[Path, dict, dict]:
        """A real windows archive with an encoder, plus the asset/digest the gate expects."""
        repo = _make_repo(td, encoder="vision/bin")
        rc, out = _run_package(repo)
        assert rc == 0, out
        build = repo / PR.BUILD_DIR_NAME
        asset = {**_asset(build, platform="windows-x86_64", with_encoder=True),
                 "vision": {"src": build / "vision" / "bin" / "strata-vision.exe",
                            "member": "strata-vision.exe",
                            "digest": PR.digest_file(build / "vision" / "bin"
                                                     / "strata-vision.exe")}}
        return repo / "dist" / "hydragen-windows-cuda-x86_64.zip", asset, \
            PR.digest_file(build / "hydragen_serve.exe")

    def test_encoder_missing_from_the_archive_fails_the_gate(self):
        with tempfile.TemporaryDirectory() as td:
            archive, asset, digest = self._packaged(Path(td))
            stripped = Path(td) / "stripped.zip"
            with zipfile.ZipFile(archive) as src, zipfile.ZipFile(stripped, "w") as dst:
                for item in src.infolist():
                    if item.filename != "strata-vision.exe":
                        dst.writestr(item, src.read(item.filename))
            with self.assertRaises(PR.GateError) as ctx:
                PR.verify_archive(stripped, asset, digest)
            self.assertIn("missing members", str(ctx.exception))
            self.assertIn("strata-vision.exe", str(ctx.exception))

    def test_tampered_encoder_inside_the_archive_fails_the_gate(self):
        with tempfile.TemporaryDirectory() as td:
            archive, asset, digest = self._packaged(Path(td))
            tampered = Path(td) / "tampered.zip"
            with zipfile.ZipFile(archive) as src, zipfile.ZipFile(tampered, "w") as dst:
                for item in src.infolist():
                    body = src.read(item.filename)
                    if item.filename == "strata-vision.exe":
                        body = body[:-8] + b"HACK"
                    dst.writestr(item, body)
            with self.assertRaises(PR.GateError) as ctx:
                PR.verify_archive(tampered, asset, digest)
            self.assertIn("the strata-vision.exe inside hashes to", str(ctx.exception))
            self.assertIn("the encoder on disk is", str(ctx.exception))

    def test_encoder_in_the_archive_without_a_recorded_digest_fails_the_gate(self):
        with tempfile.TemporaryDirectory() as td:
            archive, asset, digest = self._packaged(Path(td))
            silent = Path(td) / "silent.zip"
            info = PR._build_info("9.9.9", FAKE_COMMIT, "windows-x86_64", _facts(), digest, [])
            with zipfile.ZipFile(archive) as src, zipfile.ZipFile(silent, "w") as dst:
                for item in src.infolist():
                    if item.filename == "BUILD_INFO.json":
                        dst.writestr(item, (json.dumps(info, indent=1) + "\n").encode("utf-8"))
                    else:
                        dst.writestr(item, src.read(item.filename))
            asset = {**asset, "vision": None}
            with self.assertRaises(PR.GateError) as ctx:
                PR.verify_archive(silent, asset, digest)
            self.assertIn("carries ['strata-vision.exe']", str(ctx.exception))
            self.assertIn("unaccounted program", str(ctx.exception))

    def test_recorded_digests_with_no_encoder_member_fail_the_gate(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), encoder=None)
            rc, out = _run_package(repo, no_vision_binary=True)
            assert rc == 0, out
            archive = repo / "dist" / "hydragen-windows-cuda-x86_64.zip"
            build = repo / PR.BUILD_DIR_NAME
            digest = PR.digest_file(build / "hydragen_serve.exe")
            # the provenance claims an encoder the archive does not carry
            fake_enc = build / "strata-vision.exe"
            fake_enc.write_bytes(_fake_pe())
            claimed = PR.digest_file(fake_enc)
            with zipfile.ZipFile(archive) as zf:
                info = json.loads(zf.read("BUILD_INFO.json"))
            info["vision_binary_md5"] = claimed["md5"]
            info["vision_binary_sha256"] = claimed["sha256"]
            lied = Path(td) / "lied.zip"
            with zipfile.ZipFile(archive) as src, zipfile.ZipFile(lied, "w") as dst:
                for item in src.infolist():
                    if item.filename == "BUILD_INFO.json":
                        dst.writestr(item, (json.dumps(info, indent=1) + "\n").encode("utf-8"))
                    else:
                        dst.writestr(item, src.read(item.filename))
            asset = _asset(build, platform="windows-x86_64", with_encoder=False)
            asset["vision"] = None
            with self.assertRaises(PR.GateError) as ctx:
                PR.verify_archive(lied, asset, digest)
            self.assertIn("vision_binary_md5", str(ctx.exception))
            self.assertIn("records", str(ctx.exception))
            self.assertIn("carries no encoder", str(ctx.exception))

    def test_windows_self_containment_walk_runs_over_the_encoder_too(self):
        with tempfile.TemporaryDirectory() as td:
            ex = Path(td).resolve()
            (ex / "hydragen_serve.exe").write_bytes(_fake_pe())
            (ex / "strata-vision.exe").write_bytes(
                _fake_pe_with_imports(["cudart64_13.dll", "kernel32.dll"]))
            asset = {"platform": "windows-x86_64", "member": "hydragen_serve.exe",
                     "bundle": [], "vision": {"member": "strata-vision.exe"}}
            with self.assertRaises(PR.GateError) as ctx:
                PR.verify_windows_self_contained(ex, asset)
            msg = str(ctx.exception)
            self.assertIn("extracted strata-vision.exe imports 'cudart64_13.dll'", msg)
            self.assertIn("hydragen-windows-cuda-x86_64.zip", msg)
            # the same encoder becomes self-contained when the library travels with it
            (ex / "cudart64_13.dll").write_bytes(_fake_pe())
            PR.verify_windows_self_contained(ex, asset)

    def test_linux_self_containment_runs_over_every_packaged_executable(self):
        with tempfile.TemporaryDirectory() as td:
            ex = Path(td).resolve()
            serve = ex / "hydragen_serve"
            serve.write_bytes(_fake_elf())
            enc = ex / "strata-vision"
            enc.write_bytes(_fake_elf())
            lib = ex / "libcudart.so.13"
            asset = {"platform": "linux-x86_64", "member": "hydragen_serve", "bundle": [lib],
                     "vision": {"member": "strata-vision"}}
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append((cmd, kwargs))
                if cmd[0] == "/usr/bin/readelf":
                    return subprocess.CompletedProcess(cmd, 0, stdout=RUNPATH_OK, stderr="")
                return subprocess.CompletedProcess(
                    cmd, 0,
                    stdout=f"\tlibcudart.so.13 => {ex / 'libcudart.so.13'} (0x00007f0000000000)\n",
                    stderr="")

            def fake_which(name):
                return f"/usr/bin/{name}" if name in ("readelf", "ldd") else None

            with mock.patch.object(PR.shutil, "which", side_effect=fake_which), \
                 mock.patch.object(PR, "find_linux_loader",
                                   return_value="/lib64/ld-linux-x86-64.so.2"), \
                 mock.patch.object(PR.subprocess, "run", side_effect=fake_run):
                    PR.verify_linux_self_contained(ex, asset)

            # two probes per packaged executable, in the packaged order
            self.assertEqual([cmd[0] for cmd, _ in calls],
                             ["/usr/bin/readelf", "/lib64/ld-linux-x86-64.so.2",
                              "/usr/bin/readelf", "/lib64/ld-linux-x86-64.so.2"])
            self.assertEqual([cmd[-1] for cmd, _ in calls],
                             [str(serve), str(serve), str(enc), str(enc)])
            for cmd, kwargs in calls[1::2]:
                self.assertIn("--inhibit-cache", cmd)
                self.assertIn("--list", cmd)
                self.assertNotIn("--library-path", cmd)
                self.assertEqual(kwargs["cwd"], str(ex))
                for stripped in ("CUDA_PATH", "CUDA_HOME", "CUDA_TOOLKIT_ROOT_DIR",
                                 "LD_LIBRARY_PATH", "LD_PRELOAD", "LD_RUN_PATH"):
                    self.assertNotIn(stripped, kwargs["env"])

    def test_encoder_with_a_one_entry_runpath_fails_the_gate(self):
        with tempfile.TemporaryDirectory() as td:
            ex = Path(td).resolve()
            (ex / "hydragen_serve").write_bytes(_fake_elf())
            (ex / "strata-vision").write_bytes(_fake_elf())
            asset = {"platform": "linux-x86_64", "member": "hydragen_serve", "bundle": [],
                     "vision": {"member": "strata-vision"}}

            def fake_run(cmd, **kwargs):
                is_encoder = cmd[-1].endswith("strata-vision")
                if cmd[0] == "/usr/bin/readelf":
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout=RUNPATH_ONE if is_encoder else RUNPATH_OK, stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch.object(PR.shutil, "which", side_effect=_linux_tools), \
                 mock.patch.object(PR, "find_linux_loader",
                                   return_value="/lib64/ld-linux-x86-64.so.2"), \
                 mock.patch.object(PR.subprocess, "run", side_effect=fake_run):
                with self.assertRaises(PR.GateError) as ctx:
                    PR.verify_linux_self_contained(ex, asset)
            self.assertIn("hydragen-linux-cuda-x86_64.tar.gz: strata-vision",
                          str(ctx.exception))
            self.assertIn("two-entry", str(ctx.exception))


# ------------------------------------------------------------------ command line

class VisionCommandLineTests(unittest.TestCase):
    def test_encoder_flags_are_mutually_exclusive(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), encoder=None)
            with self.assertRaises(SystemExit) as ctx:
                PR.main(["--repo", str(repo), "--out", str(Path(td) / "out"),
                         "--vision-binary", str(repo / "x"), "--no-vision-binary"])
            self.assertEqual(ctx.exception.code, 2)

    def test_no_vision_binary_flag_packages_an_encoderless_build(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), encoder=None)
            # main() stamps the source commit from git, so the tree needs one (the v0.3.3
            # suite's exit-code test does the same)
            for cmd in (["init", "-q"], ["add", "-A"],
                        ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "x"]):
                r = subprocess.run(["git", "-C", str(repo), *cmd], capture_output=True)
                self.assertEqual(r.returncode, 0, r.stderr)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = PR.main(["--repo", str(repo), "--out", str(Path(td) / "out"),
                              "--no-vision-binary"])
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertIn("gate OK", buf.getvalue())      # the gate ran and passed
            self.assertIn("WITHOUT the strata-vision encoder", buf.getvalue())

    def test_missing_encoder_exits_three_through_the_cli(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), encoder=None)
            for cmd in (["init", "-q"], ["add", "-A"],
                        ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "x"]):
                r = subprocess.run(["git", "-C", str(repo), *cmd], capture_output=True)
                self.assertEqual(r.returncode, 0, r.stderr)
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                rc = PR.main(["--repo", str(repo), "--out", str(Path(td) / "out")])
            self.assertEqual(rc, 3, err.getvalue())
            self.assertIn("PRE-PUBLISH GATE FAILED", err.getvalue())
            self.assertIn("no strata-vision encoder to package", err.getvalue())
            for part in PR.describe_vision_search(repo / PR.BUILD_DIR_NAME).split(", "):
                self.assertIn(part.split("/strata-vision")[0], err.getvalue())

    def test_usage_names_both_encoder_flags(self):
        doc = PR.__doc__ or ""
        self.assertIn("--vision-binary PATH | --no-vision-binary", doc)
        self.assertIn("no strata-vision encoder found", doc)
        self.assertIn("strata-vision(.exe)", doc)


if __name__ == "__main__":
    unittest.main(verbosity=2)
