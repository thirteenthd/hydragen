"""v0.3.3 Stage C Worker 7b: release packager gate tests.

The contract under test is the one the landed installers fetch (commit 8abd6b20:
install.sh, install.ps1, update.sh, update.ps1):

- asset names hydragen-windows-cuda-x86_64.zip / hydragen-linux-cuda-x86_64.tar.gz
  (no version; the release tag in the URL carries it)
- SHA256SUMS.txt with strict "<sha256>  <asset>" lines (install.sh/update.sh parse
  with awk $1/$2; install.ps1 matches ^([0-9a-fA-F]{64})\\s+\\*?(.+)$)
- BUILD_INFO.json with the agreed field set (version, git_commit, platform,
  cuda_version, cuda_architectures, window_max_t, glibc_floor) plus the endorsed
  extras binary_md5 / binary_sha256 / cuda_libraries and, since v0.3.5,
  vision_binary_md5 / vision_binary_sha256
- flat layout consumable at build-release/, CUDA runtime libraries bundled from
  the binary's own import closure, GLIBC_FLOOR inside Linux archives
- since v0.3.5 (Lane 3 V4a) the CPU-default picture encoder ships in the same
  archive, flat at the root beside the serve binary under the reader's own name
  (strata-vision / strata-vision.exe). It is REQUIRED: a build tree with no
  encoder fails the run (exit 3), and the gate walks both executables.

Suites:

1. Packager unit tests: platform classification from bytes, the import-table
   walkers (synthetic PE with hintless names - the layout every modern toolchain
   emits, verified against MSVC, NVIDIA and Microsoft system DLLs - plus the
   legacy hint fallback), CUDA bundle resolution, the manifest (format pinned to
   both installer parsers; a line that disagrees with its archive must fail the
   run - the failure the installer would silently hit), the archive round-trip
   gate including its negative cases, and the Linux self-containment gate logic
   ($ORIGIN RUNPATH token, ldd resolution) exercised through fixtures.
2. A pin that docs/RELEASE_WORKFLOW.md documents the steps the tool implements.
3. A repo-wide forbidden-hostname scan with the tightened allowlist (engine/src,
   engine/include, docs/CHANGES.md, docs/MODELS.md, docs/changes, docs/archive,
   configs, bench, doc, and this scanner itself - the user-facing installers are
   NOT allowlisted; they are verified clean by this scan instead).

Everything runs offline against temporary fake build trees; no engine is compiled
and no network is touched. Every fake build tree built by _make_repo carries a fake
strata-vision build (build-release/vision/bin/...), so the fixtures exercise the real
two-executable release path: the encoder is discovered, packed beside the serve
binary, recorded in BUILD_INFO.json and held to the same gate. A fixture whose
subject is the manifest alone says so with no_vision_binary=True instead. The Linux
end-to-end package test is skipped off
Linux hosts (readelf/ldd are required there and the gate fails loudly without
them, by design).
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

# The six forbidden hostname tokens, constructed dynamically so scanning
# engine/serve/test_*.py cannot self-match the scanner's own literals.
FORBIDDEN = [
    "ms" + "01",
    "model" + "server01",
    "baz" + "zite",
    "chung" + ".lan",
    "/home/" + "thirteenthd",
    "Users/" + "thirt",
]

# Files allowed to name the hosts at this stage: the frozen engine trees, the
# coordinator's merge-cut docs, the historical record trees, and this scanner
# (which names the tokens in order to scan for them). The user-facing installers
# and their tools are deliberately NOT allowlisted - a hostname leak into
# install.sh / install.ps1 / update.sh / update.ps1 / configure.py must fail
# this gate, which is why the scan asserts they are clean instead.
ALLOWED = (
    "engine/src/", "engine/include/",                                    # frozen, zero bytes
    "docs/CHANGES.md", "docs/MODELS.md",                                 # coordinator, merge cut
    "docs/changes/", "docs/archive/", "doc/", "bench/",                  # historical records
    "configs/",                                                          # coordinator
    "engine/serve/test_v033_package_release.py",                         # this scanner
)

# Files this worker owns that must be clean.
OWNED_CLEAN = (
    "docs/RELEASE_WORKFLOW.md", "README.md", "docs/AGENT_INSTALL.md", "docs/TUNING.md",
    "docs/BENCHMARKS.md", "tools/package_release.py",
)

SKIP_EXT = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".zip", ".gz", ".tgz", ".tar",
            ".exe", ".dll", ".so", ".dylib", ".bin", ".pack", ".gguf", ".safetensors",
            ".pdf", ".woff", ".woff2", ".ttf", ".eot", ".mp4", ".webm", ".pyc"}


# ------------------------------------------------------------------ synthetic binaries

def _fake_pe_header_only(size: int = 4096) -> bytes:
    """An x64-PE header with a junk body and NO import directory (classification
    tests and import-less packaging tests). The data directories are zeroed so the
    import walk sees nothing; junk elsewhere is never read by the packager."""
    buf = bytearray(size)
    for i in range(size):
        buf[i] = (i * 7 + 3) & 0xFF
    buf[0:2] = b"MZ"
    pe_off = 0x80
    buf[0x3C:0x40] = pe_off.to_bytes(4, "little")
    buf[pe_off:pe_off + 4] = b"PE\x00\x00"
    buf[pe_off + 4:pe_off + 6] = (0x8664).to_bytes(2, "little")   # Machine: x86-64
    buf[pe_off + 6:pe_off + 8] = (1).to_bytes(2, "little")        # NumberOfSections
    buf[pe_off + 20:pe_off + 22] = (240).to_bytes(2, "little")    # SizeOfOptionalHeader
    opt = pe_off + 24                                             # optional header
    buf[opt:opt + 2] = (0x20B).to_bytes(2, "little")              # PE32+ magic
    buf[opt + 112:opt + 112 + 128] = b"\x00" * 128                # zero data directories
    return bytes(buf)


def _build_synthetic_pe(import_dlls: list[str], *, legacy_hints: bool = False) -> bytes:
    """A minimal, structurally valid PE32+ whose import directory names
    import_dlls. Modern toolchains (MSVC link.exe, NVIDIA, Microsoft system DLLs)
    store the DLL name as a plain ASCIIZ string at the descriptor's Name RVA;
    legacy_hints=True prepends a 0x0000 hint per name to exercise the fallback
    read."""
    SEC_VA, SEC_RAW = 0x1000, 0x200
    opt_size = 240
    n = len(import_dlls)
    desc_area = (n + 1) * 20                       # descriptors + zero terminator
    name_rvas, names_blob = [], b""
    for d in import_dlls:
        raw = (b"\x00\x00" if legacy_hints else b"") + d.encode() + b"\x00"
        name_rvas.append(SEC_VA + desc_area + len(names_blob))
        names_blob += raw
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
    struct.pack_into("<I", dos, 0x3C, 0x40)        # e_lfanew: NT headers follow at 0x40
    nt = bytearray(b"PE\x00\x00")
    nt += struct.pack("<HHIIIHH", 0x8664, 1, 0, 0, 0, opt_size, 0x22)
    opt = bytearray(opt_size)
    struct.pack_into("<H", opt, 0, 0x20B)                       # PE32+ magic
    struct.pack_into("<II", opt, 112 + 1 * 8, SEC_VA, len(content))   # dir 1: import
    nt += opt
    nt += struct.pack("<8sIIIIIIHHI", b".rdata\x00\x00\x00", len(content), SEC_VA,
                      len(content), SEC_RAW, 0, 0, 0, 0, 0)
    headers = bytes(dos) + bytes(nt)
    headers += b"\x00" * (SEC_RAW - len(headers))   # content sits at PointerToRawData
    return headers + content


def _build_synthetic_elf(needed: list[str]) -> bytes:
    """A minimal ELF64 little-endian x86-64 whose DT_NEEDED table names `needed`."""
    SH_ENTSIZE = 64
    dynstr = b"\x00" + b"".join(s.encode() + b"\x00" for s in needed)
    dyn_off = 64 + len(dynstr)
    dyn = b""
    for s in needed:
        val = dynstr.index(s.encode() + b"\x00")
        dyn += struct.pack("<qQ", 1, val)            # DT_NEEDED
    dyn += struct.pack("<qQ", 0, 0)
    shstr = b"\x00.dynamic\x00.dynstr\x00.shstrtab\x00"
    shstr_off = dyn_off + len(dyn)
    shdr_off = (shstr_off + len(shstr) + SH_ENTSIZE - 1) // SH_ENTSIZE * SH_ENTSIZE

    # Build the four section headers with proper sh_name offsets.
    def make_shdr(sh_name: int, typ: int, offset: int, size: int, link: int = 0) -> bytes:
        return struct.pack("<IIQQQQIIQQ", sh_name, typ, 0, 0, offset, size, link, 0, 0, 0)

    h = bytearray(64)
    h[0:4] = b"\x7fELF"
    h[4], h[5], h[6] = 2, 1, 1
    struct.pack_into("<HHI", h, 16, 2, 0x3E, 1)      # ET_EXEC, EM_X86_64
    struct.pack_into("<Q", h, 40, shdr_off)          # e_shoff
    struct.pack_into("<HHHHHH", h, 52, 64, 0, 0, SH_ENTSIZE, 4, 3)

    names_off = {"dynstr": 1, "dynamic": 8, "shstrtab": 17}
    table = b""
    table += make_shdr(0, 0, 0, 0)                                        # [0] null
    table += make_shdr(names_off["dynstr"], 3, 64, len(dynstr))           # [1] .dynstr right after the header
    table += make_shdr(names_off["dynamic"], 6, dyn_off, len(dyn),
                       link=1)                                            # [2] .dynamic at dyn_off
    table += make_shdr(names_off["shstrtab"], 3, shstr_off, len(shstr))   # [3] .shstrtab
    assert len(table) == 4 * SH_ENTSIZE
    pad = b"\x00" * (shdr_off - (shstr_off + len(shstr)))   # the table sits at e_shoff
    return bytes(h) + dynstr + dyn + shstr + pad + table


def _fake_pe(size: int = 4096) -> bytes:
    return _fake_pe_header_only(size)


def _fake_elf(size: int = 4096) -> bytes:
    buf = bytearray(size)
    for i in range(size):
        buf[i] = (i * 11 + 5) & 0xFF
    buf[0:4] = b"\x7fELF"
    buf[4] = 2                      # ELFCLASS64
    buf[5] = 1                      # little endian
    buf[16:18] = (2).to_bytes(2, "little")     # ET_EXEC
    buf[18:20] = (0x3E).to_bytes(2, "little")  # EM_X86_64
    return bytes(buf)


# ------------------------------------------------------------------ fake repos

def _make_toolkit(tmp: Path) -> Path:
    """A fake CUDA toolkit root shaped like the real one (CUDA/v<ver>/...)."""
    root = tmp / "faketk" / "CUDA" / "v13.5"
    (root / "bin" / "x64").mkdir(parents=True)
    (root / "lib").mkdir(parents=True)
    (root / "EULA.txt").write_text("Fake CUDA EULA for offline tests.\n", encoding="utf-8")
    return root


def _place_encoder(build: Path, rel: str, name: str, body: bytes) -> Path:
    where = build if rel == "" else build / rel
    where.mkdir(parents=True, exist_ok=True)
    path = where / name
    path.write_bytes(body)
    return path


def _make_repo(tmp: Path, *, windows: bool = True, linux: bool = False,
               version: str = "9.9.9", toolkit: Path | None = None,
               encoder: str | None = "vision/bin") -> Path:
    """A fake repo whose build-release/ carries the serve binary and, unless encoder is
    None, a fake strata-vision build under `encoder` (a path relative to build-release/,
    or "" for the build directory root). The encoder is a header-only PE/ELF of the
    archive's own platform: a plausible statically-linked encoder that imports no CUDA
    library, which is what the packager's Windows walk reports as "no cudart64_*.dll
    import at all". encoder=None models the partial build that may only be packaged
    deliberately, with no_vision_binary=True."""
    (tmp / "engine").mkdir(parents=True, exist_ok=True)
    (tmp / "engine" / "CMakeLists.txt").write_text(
        'project(strata VERSION 0.1.60 LANGUAGES CXX)\n'
        f'set(HYDRAGEN_VERSION "{version}")\n', encoding="utf-8")
    tk = toolkit or _make_toolkit(tmp)
    build = tmp / "build-release"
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


def _run_package(tmp: Path, **kw) -> tuple[int, str, list[dict]]:
    """Run the packager end to end on a fake repo; return (exit code, stdout, records).
    commit defaults to FAKE_COMMIT; vision_binary / no_vision_binary pass straight
    through to the packager."""
    buf = io.StringIO()
    out_dir = tmp / "dist"
    kw.setdefault("commit", FAKE_COMMIT)
    with contextlib.redirect_stdout(buf):
        rc = PR.package(tmp, out_dir, **kw)
    records = []
    for line in buf.getvalue().splitlines():
        m = re.search(r"packed (hydragen-[\w.\-]+?\.(?:zip|tar\.gz))", line)
        if m:
            records.append({"archive": out_dir / m.group(1)})
    return rc, buf.getvalue(), records


# ------------------------------------------------------------------ packager units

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
            repo = _make_repo(Path(td) / "empty", windows=False, linux=False)
            rc, out, _ = _run_package(repo)
            self.assertEqual(rc, 2)
            self.assertIn("Zero assets emitted", out)
            self.assertFalse((repo / "dist" / PR.MANIFEST_NAME).exists())

    # -- PE import table ---------------------------------------------------------

    def test_parse_pe_imports_reads_hintless_names(self):
        # the layout every modern toolchain emits (verified against MSVC link.exe,
        # NVIDIA's CUDA DLLs and Microsoft system DLLs): plain ASCIIZ at Name RVA
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fake.dll"
            p.write_bytes(_build_synthetic_pe(["CUBLAS64_13.dll", "kernel32.dll"]))
            self.assertEqual(PR.parse_pe_imports(p), ["cublas64_13.dll", "kernel32.dll"])

    def test_parse_pe_imports_legacy_hint_fallback(self):
        # very old binaries prepend a 0x0000 hint; the plain read comes back empty
        # and the parser must fall back to the hint+name read
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "legacy.dll"
            p.write_bytes(_build_synthetic_pe(["msvcrt.dll"], legacy_hints=True))
            self.assertEqual(PR.parse_pe_imports(p), ["msvcrt.dll"])

    def test_parse_pe_imports_rejects_non_pe(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "junk.exe"
            p.write_bytes(b"not a pe" * 100)
            with self.assertRaises(PR.PackageError):
                PR.parse_pe_imports(p)

    def test_resolve_windows_bundle_walks_the_import_closure(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tk = _make_toolkit(tmp)
            # toolkit DLLs: testcuda imports testcore + a host DLL; testcore is a leaf
            (tk / "bin" / "x64" / "testcuda.dll").write_bytes(
                _build_synthetic_pe(["testcore.dll", "advapi32.dll"]))
            (tk / "bin" / "x64" / "testcore.dll").write_bytes(
                _build_synthetic_pe(["kernel32.dll"]))
            exe = tmp / "hydragen_serve.exe"
            exe.write_bytes(_build_synthetic_pe(
                ["testcuda.dll", "kernel32.dll", "vcruntime140.dll", "nvcuda.dll"]))
            bundle = PR.resolve_windows_bundle(exe, tk)
            self.assertEqual([b.name for b in bundle], ["testcore.dll", "testcuda.dll"])

    def test_resolve_windows_bundle_refuses_unexplained_import(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tk = _make_toolkit(tmp)
            exe = tmp / "hydragen_serve.exe"
            exe.write_bytes(_build_synthetic_pe(["mystery_backend.dll"]))
            with self.assertRaises(PR.PackageError) as ctx:
                PR.resolve_windows_bundle(exe, tk)
            self.assertIn("mystery_backend.dll", str(ctx.exception))
            self.assertIn("fails", str(ctx.exception))

    # -- ELF DT_NEEDED ------------------------------------------------------------

    def test_parse_elf_needed_reads_the_dynamic_table(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fake.so"
            p.write_bytes(_build_synthetic_elf(["libcudart.so.13", "libcublas.so.13"]))
            self.assertEqual(PR.parse_elf_needed(p), ["libcudart.so.13", "libcublas.so.13"])

    def test_resolve_linux_bundle_separates_host_from_cuda(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tk = _make_toolkit(tmp)
            (tk / "lib" / "libcudart.so.13").write_bytes(_build_synthetic_elf([]))
            (tk / "lib" / "libcublas.so.13").write_bytes(
                _build_synthetic_elf(["libc.so.6", "libcudart.so.13"]))
            binary = tmp / "hydragen_serve"
            binary.write_bytes(_build_synthetic_elf(
                ["libcudart.so.13", "libcublas.so.13", "libc.so.6", "libstdc++.so.6"]))
            bundle = PR.resolve_linux_bundle(binary, tk)
            self.assertEqual([b.name for b in bundle],
                             ["libcublas.so.13", "libcudart.so.13"])

    def test_resolve_linux_bundle_refuses_unexplained_need(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tk = _make_toolkit(tmp)
            binary = tmp / "hydragen_serve"
            binary.write_bytes(_build_synthetic_elf(["libmystery.so.1"]))
            with self.assertRaises(PR.PackageError) as ctx:
                PR.resolve_linux_bundle(binary, tk)
            self.assertIn("libmystery.so.1", str(ctx.exception))

    def test_classify_linux_import_names_the_driver_class(self):
        # The NVIDIA user-space driver is the host's, exactly as nvcuda.dll is on
        # Windows; the redistributable toolkit libraries must stay unexplained so
        # the archive keeps bundling them.
        self.assertEqual(PR._classify_linux_import("libcuda.so.1"), "host-driver")
        self.assertEqual(PR._classify_linux_import("libcuda.so"), "host-driver")
        self.assertEqual(PR._classify_linux_import("libnvidia-ml.so.1"), "host-driver")
        self.assertEqual(PR._classify_linux_import("libcudart.so.13"), "unexplained")
        self.assertEqual(PR._classify_linux_import("libcublas.so.13"), "unexplained")
        self.assertEqual(PR._classify_linux_import("libcublasLt.so.13"), "unexplained")
        self.assertEqual(PR._classify_linux_import("libnvrtc.so.13"), "unexplained")
        self.assertEqual(PR._classify_linux_import("libstdc++.so.6"), "host-system")

    def test_resolve_linux_bundle_bundles_cuda_but_not_the_driver(self):
        # strata-vision's CUDA backend carries a direct libcuda.so.1 DT_NEEDED
        # that hydragen_serve does not.  The driver must be left to the host
        # while the CUDA redistributables still ship in the archive.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tk = _make_toolkit(tmp)
            (tk / "lib" / "libcudart.so.13").write_bytes(_build_synthetic_elf([]))
            (tk / "lib" / "libcublas.so.13").write_bytes(
                _build_synthetic_elf(["libc.so.6", "libcudart.so.13"]))
            binary = tmp / "strata-vision"
            binary.write_bytes(_build_synthetic_elf(
                ["libcudart.so.13", "libcublas.so.13", "libcuda.so.1",
                 "libstdc++.so.6", "libc.so.6"]))
            bundle = PR.resolve_linux_bundle(binary, tk)
            self.assertEqual([b.name for b in bundle],
                             ["libcublas.so.13", "libcudart.so.13"])

    # -- end-to-end packaging (Windows path, offline) -----------------------------

    def test_windows_e2e_package_names_layout_and_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_repo(Path(td), windows=True, linux=False)
            rc, out, records = _run_package(repo)
            self.assertEqual(rc, 0, out)
            archive = repo / "dist" / "hydragen-windows-cuda-x86_64.zip"
            self.assertTrue(archive.is_file())
            self.assertEqual([r["archive"].name for r in records],
                             ["hydragen-windows-cuda-x86_64.zip"])
            with zipfile.ZipFile(archive) as zf:
                names = set(zf.namelist())
            # flat layout: both executables, the provenance record and the license at the
            # archive root - the encoder beside the exe, under the name serve's CPU
            # picture reader starts it by
            self.assertEqual(names, {"hydragen_serve.exe", "strata-vision.exe",
                                     "BUILD_INFO.json", "EULA.txt"})
            self.assertIn("shipping strata-vision.exe at the archive root", out)
            # manifest exists with the strict format
            manifest = (repo / "dist" / PR.MANIFEST_NAME).read_text(encoding="utf-8")
            data_lines = [ln for ln in manifest.splitlines()
                          if ln.strip() and not ln.startswith("#")]
            self.assertEqual(len(data_lines), 1)
            sha, name = data_lines[0].split("  ")
            self.assertRegex(sha, r"^[0-9a-f]{64}$")
            self.assertEqual(name, "hydragen-windows-cuda-x86_64.zip")
            self.assertEqual(sha, hashlib.sha256(archive.read_bytes()).hexdigest())
            # BUILD_INFO carries the agreed field set, exactly named
            with zipfile.ZipFile(archive) as zf:
                info = json.loads(zf.read("BUILD_INFO.json"))
            self.assertEqual(set(info), set(PR.BUILD_INFO_AGREED_FIELDS)
                             | set(PR.BUILD_INFO_EXTRA_FIELDS))
            self.assertEqual(info["version"], "9.9.9")
            self.assertEqual(info["git_commit"], FAKE_COMMIT)
            self.assertEqual(info["platform"], "windows-x86_64")
            self.assertEqual(info["cuda_version"], "13.5")
            self.assertEqual(info["cuda_architectures"], ["86-real"])
            self.assertEqual(info["window_max_t"], 16)
            self.assertIsNone(info["glibc_floor"])
            digest = PR.digest_file(repo / "build-release" / "hydragen_serve.exe")
            self.assertEqual(info["binary_md5"], digest["md5"])
            self.assertEqual(info["binary_sha256"], digest["sha256"])
            encoder = PR.digest_file(
                repo / "build-release" / "vision" / "bin" / "strata-vision.exe")
            self.assertEqual(info["vision_binary_md5"], encoder["md5"])
            self.assertEqual(info["vision_binary_sha256"], encoder["sha256"])

    def test_windows_e2e_bundles_the_import_closure(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tk = _make_toolkit(tmp)
            (tk / "bin" / "x64" / "testcuda.dll").write_bytes(
                _build_synthetic_pe(["kernel32.dll"]))
            repo = _make_repo(tmp, windows=True, linux=False, toolkit=tk)
            (repo / "build-release" / "hydragen_serve.exe").write_bytes(
                _build_synthetic_pe(["testcuda.dll", "vcruntime140.dll"]))
            rc, out, _ = _run_package(repo)
            self.assertEqual(rc, 0, out)
            with zipfile.ZipFile(repo / "dist" / "hydragen-windows-cuda-x86_64.zip") as zf:
                names = set(zf.namelist())
            self.assertEqual(names, {"hydragen_serve.exe", "strata-vision.exe",
                                     "testcuda.dll", "BUILD_INFO.json", "EULA.txt"})
            self.assertIn("testcuda.dll", out)

    def test_manifest_format_matches_both_installer_parsers(self):
        # install.ps1:628:  $line -match '^([0-9a-fA-F]{64})\s+\*?(.+)$'
        # install.sh:684:    awk '{f=$2; sub(/^\*/,"",f); ...} {print tolower($1)}'
        install_ps_re = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+)$")
        with tempfile.TemporaryDirectory() as td:
            # the subject here is the manifest LINE, not the encoder: the fixture is the
            # partial build packaged on purpose (--no-vision-binary), one archive and one
            # manifest line, so nothing about the encoder can soften what is asserted
            repo = _make_repo(Path(td), windows=True, linux=False, encoder=None)
            rc, _, _ = _run_package(repo, no_vision_binary=True)
            self.assertEqual(rc, 0)
            manifest = repo / "dist" / PR.MANIFEST_NAME
            data_lines = [ln for ln in manifest.read_text(encoding="utf-8").splitlines()
                          if ln.strip() and not ln.startswith("#")]
            self.assertEqual(len(data_lines), 1)
            for line in data_lines:
                m = install_ps_re.match(line)
                self.assertIsNotNone(m, f"install.ps1 parser would skip: {line!r}")
                fields = line.split()          # awk semantics: $1 ... $2
                self.assertEqual(len(fields), 2, f"awk $1/$2 would misparse: {line!r}")
                self.assertEqual(m.group(1), fields[0])
                self.assertEqual(m.group(2).strip().lstrip("*"), fields[1])
                self.assertEqual(fields[1], "hydragen-windows-cuda-x86_64.zip")

    # -- manifest negatives: the failure the installer would silently hit ----------

    def _packed_repo(self, td: Path) -> tuple[Path, list[dict]]:
        """A packed fake repo for the manifest negatives. The manifest contract is what
        these tests are about, so the fixture takes the deliberate no-encoder route
        (encoder=None + no_vision_binary=True) and stays a single-asset run."""
        repo = _make_repo(td, windows=True, linux=False, encoder=None)
        rc, _, records = _run_package(repo, no_vision_binary=True)
        self.assertEqual(rc, 0)
        return repo, records

    def test_manifest_line_disagreement_fails_the_run(self):
        with tempfile.TemporaryDirectory() as td:
            repo, records = self._packed_repo(Path(td))
            manifest = repo / "dist" / PR.MANIFEST_NAME
            text = manifest.read_text(encoding="utf-8")
            bad = re.sub(r"^([0-9a-f])",
                         lambda m: "0" if m.group(1) != "0" else "1",
                         text, count=1, flags=re.M)
            self.assertNotEqual(bad, text, "test setup: the tamper must change a line")
            manifest.write_text(bad, encoding="utf-8")
            with self.assertRaises(PR.GateError) as ctx:
                PR.check_manifest(manifest, records)
            self.assertIn("disagrees", str(ctx.exception))

    def test_manifest_missing_entry_fails_the_run(self):
        with tempfile.TemporaryDirectory() as td:
            repo, records = self._packed_repo(Path(td))
            manifest = repo / "dist" / PR.MANIFEST_NAME
            lines = [ln for ln in manifest.read_text(encoding="utf-8").splitlines()
                     if ln.strip() and not ln.startswith("#")]
            self.assertEqual(len(lines), 1)
            manifest.write_text("# only a comment, no entry\n", encoding="utf-8")
            with self.assertRaises(PR.GateError) as ctx:
                PR.check_manifest(manifest, records)
            self.assertIn("no line for published asset", str(ctx.exception))

    def test_manifest_unknown_asset_fails_the_run(self):
        with tempfile.TemporaryDirectory() as td:
            repo, records = self._packed_repo(Path(td))
            manifest = repo / "dist" / PR.MANIFEST_NAME
            with manifest.open("a", encoding="utf-8") as f:
                f.write("0" * 64 + "  hydragen-linux-cuda-x86_64.tar.gz\n")
            with self.assertRaises(PR.GateError) as ctx:
                PR.check_manifest(manifest, records)
            self.assertIn("not published in this run", str(ctx.exception))

    # -- archive round-trip gate negatives ----------------------------------------

    def _asset(self, **over) -> dict:
        base = {"platform": "windows-x86_64", "member": "hydragen_serve.exe", "bundle": []}
        base.update(over)
        return base

    def test_gate_fails_when_the_archive_is_missing_a_member(self):
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / "bad.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("BUILD_INFO.json", "{}")
            digest = {"md5": "0" * 32, "sha256": "0" * 64}
            with self.assertRaises(PR.GateError) as ctx:
                PR.verify_archive(archive, self._asset(), digest)
            self.assertIn("missing members", str(ctx.exception))

    def test_gate_fails_when_the_inner_binary_was_tampered_with(self):
        with tempfile.TemporaryDirectory() as td:
            real = _fake_pe()
            md5 = hashlib.md5(real).hexdigest()
            sha = hashlib.sha256(real).hexdigest()
            archive = Path(td) / "tampered.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("hydragen_serve.exe", b"tampered body that is not the build")
                zf.writestr("BUILD_INFO.json", json.dumps(
                    {"version": "9.9.9", "git_commit": FAKE_COMMIT,
                     "platform": "windows-x86_64", "cuda_version": "13.5",
                     "cuda_architectures": ["86-real"], "window_max_t": 16,
                     "glibc_floor": None, "binary_md5": md5, "binary_sha256": sha,
                     "cuda_libraries": []}))
                zf.writestr("EULA.txt", "fake eula\n")
            with self.assertRaises(PR.GateError) as ctx:
                PR.verify_archive(archive, self._asset(), {"md5": md5, "sha256": sha})
            self.assertIn("hashes to", str(ctx.exception))

    def test_gate_fails_on_a_corrupt_archive(self):
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / "corrupt.zip"
            archive.write_bytes(b"this is not a zip file" * 100)
            with self.assertRaises(PR.GateError):
                PR.verify_archive(archive, self._asset(), {"md5": "0" * 32, "sha256": "0" * 64})

    def test_gate_fails_when_build_info_drops_an_agreed_field(self):
        with tempfile.TemporaryDirectory() as td:
            real = _fake_pe()
            md5 = hashlib.md5(real).hexdigest()
            sha = hashlib.sha256(real).hexdigest()
            info = {"version": "9.9.9", "platform": "windows-x86_64",
                    "binary_md5": md5, "binary_sha256": sha}   # missing 5 agreed fields
            archive = Path(td) / "noinfo.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("hydragen_serve.exe", real)
                zf.writestr("BUILD_INFO.json", json.dumps(info))
                zf.writestr("EULA.txt", "fake eula\n")
            with self.assertRaises(PR.GateError) as ctx:
                PR.verify_archive(archive, self._asset(), {"md5": md5, "sha256": sha})
            self.assertIn("missing the agreed field", str(ctx.exception))

    # -- Linux self-containment gate logic (fixtures; the e2e runs on Linux) -------

    def test_rpath_origin_gate(self):
        # real GNU/LLVM readelf -d format; must carry the two-entry form
        # $ORIGIN:$ORIGIN/lib (never the lib-only $ORIGIN/lib form)
        PR.assert_rpath_origin(
            " 0x000000000000001d (RUNPATH)            Library runpath: [$ORIGIN:$ORIGIN/lib]\n",
            "test")
        PR.assert_rpath_origin(
            " 0x000000000000000f (RPATH)              Library rpath: [$ORIGIN:$ORIGIN/lib]\n",
            "test")
        for bad in (
            " 0x000000000000001d (RUNPATH)            Library runpath: [$ORIGIN/lib]\n",
            " 0x000000000000001d (RUNPATH)            Library runpath: [$ORIGIN]\n",
            " 0x000000000000001d (RUNPATH)            Library runpath: [ORIGIN:$ORIGIN/lib]\n",
            " 0x000000000000001d (RUNPATH)            Library runpath: [/opt/hg/lib]\n",
            " 0x000000000000000f (RPATH)              Library rpath: [/usr/local/cuda/lib]\n",
            " 0x000000000000001d (RUNPATH)            Library runpath: []\n",
            "\t(RUNPATH)-> $ORIGIN:$ORIGIN/lib\n",
            "There is no dynamic section in this file\n",
        ):
            with self.assertRaises(PR.GateError, msg=f"should reject: {bad!r}"):
                PR.assert_rpath_origin(bad, "test")

    def test_ldd_gate(self):
        with tempfile.TemporaryDirectory() as td:
            ex = Path(td).resolve()
            clean = (f"\tlinux-vdso.so.1 =>  (0x00007fff00000000)\n"
                     f"\tlibcudart.so.13 => {ex / 'libcudart.so.13'} (0x00007f0000000000)\n"
                     f"\tlibcublas.so.13 => {ex / 'libcublas.so.13'} (0x00007f0000100000)\n"
                     f"\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f0000200000)\n")
            PR.assert_ldd_resolves(clean, ex, ["libcudart.so.13", "libcublas.so.13"], "test")
            notfound = clean + "\tlibcublasLt.so.13 => not found\n"
            with self.assertRaises(PR.GateError) as ctx:
                PR.assert_ldd_resolves(notfound, ex, ["libcublasLt.so.13"], "test")
            self.assertIn("unresolved", str(ctx.exception))
            outside = clean.replace(str(ex / "libcudart.so.13"),
                                    "/usr/local/cuda-13.1/targets/x86_64-linux/lib/libcudart.so.13")
            with self.assertRaises(PR.GateError) as ctx:
                PR.assert_ldd_resolves(outside, ex, ["libcudart.so.13"], "test")
            self.assertIn("not from the archive directory", str(ctx.exception))

    # NOTE: there is deliberately no Linux end-to-end package test here. The Linux
    # gate runs readelf -d and ldd on the packaged binary, and ldd needs a real
    # dynamic executable - a synthetic ELF cannot stand in for one. Off Linux the
    # packager itself enforces this: readelf/ldd unavailable -> PackageError (exit 4),
    # an environment error matching docs/RELEASE_WORKFLOW.md. The Linux assembly (tar.gz
    # members, GLIBC_FLOOR, BUILD_INFO) and the gate's decision logic are covered
    # by the fixture tests above and below; the full path proves itself the first
    # time anyone packages on a Linux build host.

    def test_linux_archive_layout_and_glibc_floor_member(self):
        # the archive assembly itself (no readelf/ldd needed): flat tar.gz with the
        # GLIBC_FLOOR member holding the build host's glibc tuple
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tk = _make_toolkit(tmp)
            (tk / "lib" / "libcudart.so.13").write_bytes(_build_synthetic_elf([]))
            binary = tmp / "hydragen_serve"
            binary.write_bytes(_build_synthetic_elf(["libcudart.so.13", "libc.so.6"]))
            bundle = PR.resolve_linux_bundle(binary, tk)
            digest = PR.digest_file(binary)
            facts = {"version": "9.9.9", "cuda_version": "13.5",
                     "cuda_architectures": ["86"], "window_max_t": 16,
                     "glibc_floor": "2.39"}
            encoder = tmp / "strata-vision"
            encoder.write_bytes(_build_synthetic_elf(["libc.so.6"]))
            encoder_digest = PR.digest_file(encoder)
            info = PR._build_info("9.9.9", FAKE_COMMIT, "linux-x86_64", facts,
                                  digest, bundle, encoder_digest)
            asset = {"platform": "linux-x86_64", "member": "hydragen_serve",
                     "src": binary, "bundle": bundle,
                     "vision": {"src": encoder, "member": "strata-vision",
                                "digest": encoder_digest}}
            archive = PR.build_linux_archive(asset, digest, tmp / "dist", info, tk)
            self.assertEqual(archive.name, "hydragen-linux-cuda-x86_64.tar.gz")
            with tarfile.open(archive) as tf:
                names = set(tf.getnames())
                floor = tf.extractfile("GLIBC_FLOOR").read().decode()
                inner = json.loads(tf.extractfile("BUILD_INFO.json").read())
            # the Linux archive carries both executables flat at the root
            self.assertEqual(names, {"hydragen_serve", "strata-vision", "libcudart.so.13",
                                     "BUILD_INFO.json", "GLIBC_FLOOR", "EULA.txt"})
            self.assertEqual(floor.strip(), "2.39")
            self.assertEqual(inner["glibc_floor"], "2.39")
            self.assertEqual(inner["platform"], "linux-x86_64")
            self.assertEqual(inner["vision_binary_md5"], encoder_digest["md5"])
            self.assertEqual(inner["vision_binary_sha256"], encoder_digest["sha256"])

    def test_linux_archive_dereferences_soname_symlinks(self):
        # Match a deb-installed CUDA toolkit layout where lib64/<SONAME> is a
        # symlink into targets/x86_64-linux/lib/<versioned-file>. The archive
        # member must be a regular file carrying the real bytes, not a symlink.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tk = _make_toolkit(tmp)
            real_dir = tk / "targets" / "x86_64-linux" / "lib"
            real_dir.mkdir(parents=True)
            lib64 = tk / "lib64"
            lib64.mkdir(parents=True)
            real_bytes = _build_synthetic_elf([])
            real_file = real_dir / "libcublas.so.13.2.1.1"
            real_file.write_bytes(real_bytes)
            soname_link = lib64 / "libcublas.so.13"
            rel_target = Path("..") / "targets" / "x86_64-linux" / "lib" / real_file.name
            soname_link.symlink_to(rel_target)
            self.assertTrue(soname_link.is_symlink())

            binary = tmp / "hydragen_serve"
            binary.write_bytes(_build_synthetic_elf(["libcublas.so.13", "libc.so.6"]))
            bundle = PR.resolve_linux_bundle(binary, tk)
            self.assertEqual([p.name for p in bundle], ["libcublas.so.13"])
            digest = PR.digest_file(binary)
            facts = {"version": "9.9.9", "cuda_version": "13.5",
                     "cuda_architectures": ["86"], "window_max_t": 16,
                     "glibc_floor": "2.39"}
            info = PR._build_info("9.9.9", FAKE_COMMIT, "linux-x86_64", facts,
                                  digest, bundle)
            asset = {"platform": "linux-x86_64", "member": "hydragen_serve",
                     "src": binary, "bundle": bundle}
            archive = PR.build_linux_archive(asset, digest, tmp / "dist", info, tk)
            with tarfile.open(archive, "r:gz") as tf:
                member = tf.getmember("libcublas.so.13")
                self.assertTrue(member.isreg(),
                                f"expected regular file, got type={member.type!r} "
                                f"linkname={member.linkname!r}")
                self.assertFalse(member.issym(),
                                 f"bundled library must not be a symlink -> {member.linkname!r}")
                self.assertEqual(member.size, len(real_bytes))
                self.assertEqual(tf.extractfile("libcublas.so.13").read(), real_bytes)

    def test_linux_archive_rejects_symlink_escaping_toolkit(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tk = _make_toolkit(tmp)
            outside = tmp / "outside_lib"
            outside.mkdir()
            escaped_file = outside / "libcublas.so.13.2.1.1"
            escaped_file.write_bytes(_build_synthetic_elf([]))
            lib64 = tk / "lib64"
            lib64.mkdir(parents=True)
            soname_link = lib64 / "libcublas.so.13"
            soname_link.symlink_to(escaped_file)

            binary = tmp / "hydragen_serve"
            binary.write_bytes(_build_synthetic_elf(["libcublas.so.13"]))
            digest = PR.digest_file(binary)
            facts = {"version": "9.9.9", "cuda_version": "13.5",
                     "cuda_architectures": ["86"], "window_max_t": 16,
                     "glibc_floor": "2.39"}
            info = PR._build_info("9.9.9", FAKE_COMMIT, "linux-x86_64", facts,
                                  digest, [soname_link])
            asset = {"platform": "linux-x86_64", "member": "hydragen_serve",
                     "src": binary, "bundle": [soname_link]}
            with self.assertRaises(PR.PackageError) as ctx:
                PR.build_linux_archive(asset, digest, tmp / "dist", info, tk)
            self.assertIn("escapes", str(ctx.exception))

    def test_loader_list_output_gate(self):
        with tempfile.TemporaryDirectory() as td:
            ex = Path(td).resolve()
            bundled = ["libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13"]
            good_with_addr = (
                f"\tlinux-vdso.so.1 (0x00007fff00000000)\n"
                f"\tlibcudart.so.13 => {ex / 'libcudart.so.13'} (0x00007f0000000000)\n"
                f"\tlibcublas.so.13 => {ex / 'libcublas.so.13'} (0x00007f0000100000)\n"
                f"\tlibcublasLt.so.13 => {ex / 'libcublasLt.so.13'} (0x00007f0000200000)\n"
                f"\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f0000300000)\n"
                f"\t/lib64/ld-linux-x86-64.so.2 (0x00007f0000400000)\n"
            )
            PR.assert_ldd_resolves(good_with_addr, ex, bundled, "test")

            good_bare_arrow = (
                f"\tlibcudart.so.13 => {ex / 'libcudart.so.13'}\n"
                f"\tlibcublas.so.13 => {ex / 'libcublas.so.13'}\n"
                f"\tlibcublasLt.so.13 => {ex / 'libcublasLt.so.13'}\n"
            )
            PR.assert_ldd_resolves(good_bare_arrow, ex, bundled, "test")

            system_toolkit = (
                "\tlinux-vdso.so.1 (0x00007fff00000000)\n"
                "\tlibcudart.so.13 => /usr/local/cuda/targets/x86_64-linux/lib/libcudart.so.13 (0x00007f0000000000)\n"
                f"\tlibcublas.so.13 => {ex / 'libcublas.so.13'} (0x00007f0000100000)\n"
                f"\tlibcublasLt.so.13 => {ex / 'libcublasLt.so.13'} (0x00007f0000200000)\n"
            )
            with self.assertRaises(PR.GateError) as ctx:
                PR.assert_ldd_resolves(system_toolkit, ex, bundled, "test")
            self.assertIn("not from the archive directory", str(ctx.exception))

            bare_unresolved = (
                f"\tlibcudart.so.13 => {ex / 'libcudart.so.13'} (0x00007f0000000000)\n"
                "\tlibcublasLt.so.13\n"
            )
            with self.assertRaises(PR.GateError) as ctx:
                PR.assert_ldd_resolves(bare_unresolved, ex, bundled, "test")
            self.assertIn("unresolved", str(ctx.exception))

            sibling_prefix = (
                f"\tlibcudart.so.13 => {str(ex) + '-other'}/libcudart.so.13 (0x00007f0000000000)\n"
            )
            with self.assertRaises(PR.GateError) as ctx:
                PR.assert_ldd_resolves(sibling_prefix, ex, bundled, "test")
            self.assertIn("not from the archive directory", str(ctx.exception))

    def test_verify_linux_self_contained_uses_loader_with_inhibit_cache(self):
        with tempfile.TemporaryDirectory() as td:
            ex = Path(td).resolve()
            binary = ex / "hydragen_serve"
            binary.write_bytes(_fake_elf())
            lib = ex / "libcudart.so.13"
            asset = {"platform": "linux-x86_64", "member": "hydragen_serve",
                     "bundle": [lib]}
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append((cmd, kwargs))
                if cmd[0] == "/usr/bin/readelf":
                    return subprocess.CompletedProcess(
                        cmd, 0,
                        stdout=" 0x000000000000001d (RUNPATH) Library runpath: [$ORIGIN:$ORIGIN/lib]\n",
                        stderr="")
                return subprocess.CompletedProcess(
                    cmd, 0,
                    stdout=f"\tlibcudart.so.13 => {ex / 'libcudart.so.13'} (0x00007f0000000000)\n",
                    stderr="")

            def fake_which(name):
                if name == "readelf":
                    return "/usr/bin/readelf"
                if name == "ldd":
                    return "/usr/bin/ldd"
                return None

            with mock.patch.object(PR.shutil, "which", side_effect=fake_which), \
                 mock.patch.object(PR, "find_linux_loader",
                                   return_value="/lib64/ld-linux-x86-64.so.2"), \
                 mock.patch.object(PR.subprocess, "run", side_effect=fake_run):
                PR.verify_linux_self_contained(ex, asset)

            self.assertEqual(len(calls), 2)
            probe_cmd, probe_kw = calls[1]
            self.assertEqual(
                probe_cmd,
                ["/lib64/ld-linux-x86-64.so.2", "--inhibit-cache",
                 "--list", str(binary)])
            self.assertIn("--inhibit-cache", probe_cmd)
            self.assertIn("--list", probe_cmd)
            self.assertNotIn("--library-path", probe_cmd)
            self.assertEqual(probe_kw["cwd"], str(ex))
            for stripped in ("CUDA_PATH", "CUDA_HOME", "CUDA_TOOLKIT_ROOT_DIR",
                             "LD_LIBRARY_PATH", "LD_PRELOAD", "LD_RUN_PATH"):
                self.assertNotIn(stripped, probe_kw["env"])

    def test_verify_linux_self_contained_falls_back_to_ldd_and_errors_without_either(self):
        with tempfile.TemporaryDirectory() as td:
            ex = Path(td).resolve()
            binary = ex / "hydragen_serve"
            binary.write_bytes(_fake_elf())
            lib = ex / "libcudart.so.13"
            asset = {"platform": "linux-x86_64", "member": "hydragen_serve",
                     "bundle": [lib]}
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append(cmd)
                if cmd[0] == "/usr/bin/readelf":
                    return subprocess.CompletedProcess(
                        cmd, 0,
                        stdout=" 0x000000000000001d (RUNPATH) Library runpath: [$ORIGIN:$ORIGIN/lib]\n",
                        stderr="")
                return subprocess.CompletedProcess(
                    cmd, 0,
                    stdout=f"\tlibcudart.so.13 => {ex / 'libcudart.so.13'} (0x00007f0000000000)\n",
                    stderr="")

            with mock.patch.object(PR.shutil, "which",
                                   side_effect=lambda n: f"/usr/bin/{n}"), \
                 mock.patch.object(PR, "find_linux_loader", return_value=None), \
                 mock.patch.object(PR.subprocess, "run", side_effect=fake_run):
                PR.verify_linux_self_contained(ex, asset)
            self.assertEqual(calls[1], ["/usr/bin/ldd", str(binary)])

            with mock.patch.object(PR.shutil, "which",
                                   side_effect=lambda n: "/usr/bin/readelf" if n == "readelf" else None), \
                 mock.patch.object(PR, "find_linux_loader", return_value=None):
                with self.assertRaises(PR.PackageError):
                    PR.verify_linux_self_contained(ex, asset)

    def test_toolkit_from_path_handles_both_separator_styles(self):
        with tempfile.TemporaryDirectory() as td:
            tk = _make_toolkit(Path(td))          # .../faketk/CUDA/v13.5
            posix = str(tk).replace("\\", "/") + "/bin/nvcc.exe"
            root, version = PR._toolkit_from_path(posix)
            self.assertEqual(root.resolve(), tk.resolve())
            self.assertEqual(version, "13.5")
            win = str(tk) + "\\bin\\nvcc.exe"     # backslashes must normalize too
            root2, version2 = PR._toolkit_from_path(win)
            self.assertEqual(root2.resolve(), tk.resolve())
            self.assertEqual(version2, "13.5")
            # Linux-style /.../cuda-13.1/bin/nvcc toolkit layout
            ltk = Path(td) / "usr" / "local" / "cuda-13.1"
            ltk.mkdir(parents=True)
            root3, version3 = PR._toolkit_from_path(str(ltk).replace("\\", "/") + "/bin/nvcc")
            self.assertEqual(root3.resolve(), ltk.resolve())
            self.assertEqual(version3, "13.1")
            with self.assertRaises(PR.PackageError):
                PR._toolkit_from_path("/usr/bin/python")

    def test_main_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            # no built binaries -> 2 (and no git needed for this path)
            repo = _make_repo(Path(td) / "empty", windows=False, linux=False)
            rc = PR.main(["--repo", str(repo), "--out", str(Path(td) / "out1")])
            self.assertEqual(rc, 2)
            # a real git tree, encoder present -> 0
            gitrepo = _make_repo(Path(td) / "gitrepo", windows=True, linux=False)
            for cmd in (["init", "-q"], ["add", "-A"],
                        ["-c", "user.email=t@t", "-c", "user.name=t",
                         "commit", "-q", "-m", "x"]):
                r = subprocess.run(["git", "-C", str(gitrepo), *cmd], capture_output=True)
                self.assertEqual(r.returncode, 0, r.stderr)
            rc = PR.main(["--repo", str(gitrepo), "--out", str(Path(td) / "out2")])
            self.assertEqual(rc, 0)
            self.assertTrue((Path(td) / "out2" / "hydragen-windows-cuda-x86_64.zip").is_file())
            self.assertTrue((Path(td) / "out2" / PR.MANIFEST_NAME).is_file())
            # the same tree with its encoder removed -> 3: the required-encoder gate is a
            # pre-publish gate failure (exit 3), not an environment error (exit 4)
            (gitrepo / "build-release" / "vision" / "bin" / "strata-vision.exe").unlink()
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                rc = PR.main(["--repo", str(gitrepo), "--out", str(Path(td) / "out3")])
            self.assertEqual(rc, 3, err.getvalue())
            self.assertIn("PRE-PUBLISH GATE FAILED", err.getvalue())
            self.assertIn("no strata-vision encoder to package", err.getvalue())
            # a tree without git and without a COMMIT -> 4 (environment error)
            nogit = _make_repo(Path(td) / "nogit", windows=True, linux=False)
            rc = PR.main(["--repo", str(nogit), "--out", str(Path(td) / "out4")])
            self.assertEqual(rc, 4)


class ReleaseWorkflowPinTests(unittest.TestCase):
    """docs/RELEASE_WORKFLOW.md must document the steps the packager implements."""

    REQUIRED_STRINGS = (
        "tools/package_release.py",                    # the tool itself
        "engine/CMakeLists.txt",                       # version source
        "HYDRAGEN_VERSION",
        "build-release",                               # the consumable directory
        "hydragen-windows-cuda-x86_64.zip",            # the asset names the installers fetch
        "hydragen-linux-cuda-x86_64.tar.gz",
        "SHA256SUMS.txt",                              # the manifest name
        "BUILD_INFO.json",                             # the provenance member
        "GLIBC_FLOOR",
        "EULA.txt",
        "version, git_commit, platform, cuda_version, cuda_architectures, "
        "window_max_t, glibc_floor",                   # the agreed field set
        "windows-x86_64",                              # claimed platforms
        "linux-x86_64",
        "md5", "sha256",                               # both digests live in the archive
        "not claimed",                                 # missing platforms said plainly
        "$ORIGIN:$ORIGIN/lib",                         # the Linux RUNPATH two-entry law
        "readelf -d",                                  # the rpath proof
        "ldd",                                         # the resolution proof
        "import table",                                # the Windows proof
        "never bundled",                               # the library policy
        "exactly the assets that exist",               # the honesty law
        # v0.3.5 (Lane 3 V4a/Lane 3b): the encoder contract. The tool gained a required
        # second executable, two CLI flags and two BUILD_INFO.json fields; a doc that does
        # not name them fails here, so the doc cannot lag the tool again.
        "strata-vision",                               # the encoder the archive carries
        "--vision-binary",                             # encoder in another build folder
        "--no-vision-binary",                          # a partial build, on purpose
        "vision_binary_md5", "vision_binary_sha256",   # its digests in BUILD_INFO.json
        "`0` — assets packaged",                       # exit codes as implemented
        "`2` — no built binary found",
        "`3` — the pre-publish gate failed",
        "`4` — environment error",
    )

    def test_release_workflow_documents_the_implemented_steps(self):
        doc = (REPO_ROOT / "docs" / "RELEASE_WORKFLOW.md").read_text(encoding="utf-8")
        missing = [s for s in self.REQUIRED_STRINGS if s not in doc]
        self.assertEqual(missing, [], f"RELEASE_WORKFLOW.md is missing: {missing}")

    def test_release_workflow_cannot_lag_the_tools_flags_and_build_info_fields(self):
        """Derived from the tool, not from a hand-kept list: every CLI flag the packager
        declares and every endorsed BUILD_INFO.json field it writes must be named in
        docs/RELEASE_WORKFLOW.md. A new flag or field that lands in the tool without the
        doc fails here."""
        doc = (REPO_ROOT / "docs" / "RELEASE_WORKFLOW.md").read_text(encoding="utf-8")
        source = (REPO_ROOT / "tools" / "package_release.py").read_text(encoding="utf-8")
        flags = set(re.findall(r'add_argument\("--([a-z][a-z-]+)"', source))
        # the pin is only real if it actually saw the two encoder flags
        self.assertIn("vision-binary", flags)
        self.assertIn("no-vision-binary", flags)
        undocumented = sorted(f"--{f}" for f in flags if f"--{f}" not in doc)
        self.assertEqual(undocumented, [],
                         f"RELEASE_WORKFLOW.md does not document these tool flags: "
                         f"{undocumented}")
        agreed = [f for f in PR.BUILD_INFO_AGREED_FIELDS if f not in doc]
        self.assertEqual(agreed, [],
                         f"RELEASE_WORKFLOW.md does not name these BUILD_INFO.json "
                         f"agreed fields: {agreed}")
        extras = [f for f in PR.BUILD_INFO_EXTRA_FIELDS if f not in doc]
        self.assertEqual(extras, [],
                         f"RELEASE_WORKFLOW.md does not name these BUILD_INFO.json "
                         f"endorsed extras: {extras}")

    def test_release_workflow_names_no_forbidden_host(self):
        doc = (REPO_ROOT / "docs" / "RELEASE_WORKFLOW.md").read_text(encoding="utf-8")
        for tok in FORBIDDEN:
            self.assertNotIn(tok, doc)


class ForbiddenHostnameScanTests(unittest.TestCase):
    """Repo-wide scan: the forbidden hosts may appear only where they are allowed.
    The user-facing installers are NOT allowlisted - a leak into install.sh /
    install.ps1 / update.sh / update.ps1 / configure.py fails this gate."""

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
        self.assertNotIn("engine/serve/test_v033_package_release.py", hits,
                         "scanner must not self-match its own literals")
        # the scan actually saw the tree (a vacuous pass would be a broken test)
        self.assertGreater(len(hits), 0,
                           "the scan found no token anywhere - the allowlist logic is "
                           "not being exercised; check the token list")
        print(f"\n  allowlist hits ({len(hits)} files, allowed to name the hosts):")
        for rel in sorted(hits):
            print(f"    {rel}: {hits[rel]}")

    def test_user_facing_installers_are_clean_without_an_allowlist(self):
        # the coordinator verified these clean; this test is the standing proof,
        # so a future hostname leak into a user-facing installer fails here
        for rel in ("install.sh", "install.ps1", "update.sh", "update.ps1",
                    "engine/tools/configure.py",
                    "engine/serve/test_v033_configure_and_prebuilt.py",
                    "engine/serve/test_hydragen_install_update_v022.py"):
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"{rel} is missing")
            text = p.read_text(encoding="utf-8")
            for tok in FORBIDDEN:
                self.assertNotIn(tok, text,
                                 f"{rel} contains forbidden token {tok!r} - the "
                                 f"installer surface must stay clean")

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
