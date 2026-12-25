# HydraGen Release Workflow (v0.3.3)

The steps below are exactly what `tools/package_release.py` implements, and
`engine/serve/test_v033_package_release.py` pins them against the tool. The asset
names, manifest format and archive layout are fixed by what the landed installers
fetch (`install.sh`, `install.ps1`, `update.sh`, `update.ps1`) — a release is a git
tag plus the precompiled asset pack this workflow produces; nothing is published
until every archive has passed the pre-publish gate.

## 1. Version source

The release version is read from `engine/CMakeLists.txt`
(`set(HYDRAGEN_VERSION "0.3.3")`). The packager reads it from the tree; it is never
hand-typed into an asset name, a checksum line, or a document. The version is not in
the asset names: installers resolve it through the release tag in the download URL.

## 2. Build the binaries you will package

`./install.sh` (Linux) / `.\install.ps1` (Windows) build the canonical T=16 binary
into `build-release/hydragen_serve` (`.exe` on Windows). A manual build uses the
README's "Manual Build from Source" CMake lines (`-DSTRATA_WINDOW_MAX_T=16`,
`-DHYDRAGEN_V2_KERNELS=ON`, `-DSTRATA_ENABLE_CUDA=ON`). The packager collects
binaries from `build-release/` only — a binary that was not built there is not a
release asset. The archive layout is flat and consumable at `build-release/`: the
installers copy the archive's root entries straight into `build-release/`, so the
binary lands exactly where `configs/*.json` and the updaters expect it.

## 3. Package

```bash
python tools/package_release.py [--repo DIR] [--out DIR] [--cuda-toolkit DIR]
```

The packager then does exactly four things:

1. **Collect** the built binaries that exist in `build-release/`, and classify each
   one from the file's own bytes, never from its name: an x64 PE (`Machine 0x8664`)
   is claimed as `windows-x86_64`, a 64-bit x86-64 ELF (`e_machine 0x3E`) as
   `linux-x86_64`. Anything else is refused.
2. **Emit exactly the assets that exist**: `hydragen-windows-cuda-x86_64.zip` and/or
   `hydragen-linux-cuda-x86_64.tar.gz` (a gzip tarball, not a zip — that is what the
   installers extract), each flat at the archive root with:
   - the binary under its own name (`hydragen_serve` / `hydragen_serve.exe`),
   - the CUDA runtime shared libraries the binary's import closure needs, taken from
     the CUDA toolkit the build used: on Windows the `cudart64`/`cublas64`/
     `cublasLt64` DLLs next to the exe (adjacent-DLL lookup), on Linux the
     `libcudart`/`libcublas`/`libcublasLt` `.so` files beside the binary so the
     `RUNPATH` of `$ORIGIN:$ORIGIN/lib` (the two-entry form; never `$ORIGIN/lib`
     alone — in a double-quoted shell string escape the `$`, and in Python pass
     arguments as a list rather than through a shell) resolves them with no
     `LD_LIBRARY_PATH` wrapper. The set
     is derived from the binary's own import table (PE import directory / ELF
     `DT_NEEDED`), never from a guessed list. The CUDA license text ships as
     `EULA.txt`, because these libraries are CUDA redistributables. libc, libstdc++,
     libgcc, the NVIDIA driver (`nvcuda.dll`, `nvml.dll`, `nvcudart*.dll`), the
     Visual C runtime, and UCRT are never bundled — the archive assumes the target
     machine already has the driver and the VC runtime, and a missing driver has to
     fail loudly rather than be papered over with a bundled DLL.
   - `BUILD_INFO.json`, the provenance record, whose field set is exactly
     version, git_commit, platform, cuda_version, cuda_architectures, window_max_t, glibc_floor
     plus the endorsed extras `binary_md5`, `binary_sha256` and `cuda_libraries`.
     `glibc_floor` is `null` on Windows.
   - on Linux only, `GLIBC_FLOOR`: the build host's glibc version as a dotted
     tuple. The installers read it and compare it against the target host's
     `getconf GNU_LIBC_VERSION` (via `engine/tools/configure.py --check-glibc-floor`),
     falling back to a source build when the host glibc is older — a prebuilt whose
     glibc floor is above the target fails with a message users would not recognise,
     so the fact is written inside the archive.
   A platform with no built binary is printed as not claimed and emits no asset; the
   packager never promises an asset it did not build. If this host could only build
   one platform, the release carries exactly that one platform's archive.
3. **Write the checksum manifest** `SHA256SUMS.txt` (the name the installers fetch
   first; `SHA256SUMS` is only a 404 fallback they keep): strict
   `<sha256>  <asset>` lines, one per published asset, generated from the files on
   disk in the same run — never hand-typed — with the 64-hex sha256 length asserted
   before writing. This is the exact format both installer parsers accept
   (`install.sh`/`update.sh` awk on `$1`/`$2`; `install.ps1` matches
   `^([0-9a-fA-F]{64})\s+\*?(.+)$`), so a line in any other shape silently costs the
   whole prebuilt path. The per-binary md5 lives in `BUILD_INFO.json` inside the
   archive, not in the manifest (the manifest's first column is the sha256 the
   installers verify).
4. **Gate every archive before it is published**: after assembling each archive the
   packager re-opens it, asserts every expected member is present, extracts the
   binary, re-hashes it and compares it against `BUILD_INFO.json` and the on-disk
   build product; re-reads `SHA256SUMS.txt` from disk and re-proves every line
   against the file it names (a manifest entry that disagrees with its archive fails
   the run — that is the failure the installer would silently hit); and proves
   self-containment with no CUDA toolkit environment consulted: on Windows it walks
   the extracted exe's import table (and every bundled DLL's) and every import must
   be a documented host class (system / VC runtime / driver) or present next to the
   extracted binary; on Linux it runs `readelf -d` on the packaged binary and asserts
   the `RUNPATH`/`RPATH` entry contains the two-entry `$ORIGIN:$ORIGIN/lib` token
   (never `$ORIGIN/lib` alone), then runs `ldd` from the archive directory with
   `CUDA_PATH`/`CUDA_HOME`/`CUDA_TOOLKIT_ROOT_DIR`/`LD_LIBRARY_PATH`/`LD_PRELOAD`/
   `LD_RUN_PATH` removed and CUDA directories stripped from `PATH`, and asserts no
   library is "not found". An archive that cannot prove it
   round-trips and resolves fails the run.

## 4. Exit codes

- `0` — assets packaged and every archive passed the pre-publish gate.
- `2` — no built binary found under `build-release/`: nothing to package, said
  plainly, no manifest emitted.
- `3` — the pre-publish gate failed (member missing, digest mismatch, manifest
  disagreement, unresolved import, missing `$ORIGIN:$ORIGIN/lib`, `ldd` "not found").
- `4` — environment error (no `HYDRAGEN_VERSION` in `engine/CMakeLists.txt`, no git
  commit to stamp, no CUDA toolkit, unclassified import, no EULA text, `readelf` or
  `ldd` unavailable on a Linux pack).

## 5. Publish

Attach every file in the output directory (default `dist/`, which git ignores) to the
GitHub Release for the tag, and nothing else: the per-platform archives plus the
single `SHA256SUMS.txt`. The manifest travels with the assets so a user can verify
the sha256 of every download; anything else sitting in `dist/` is printed as stale
and must not be published.

## 6. What is not in a release asset

Model weights are never packaged. Users fetch them with `./install.sh --download-models`
(the fetch plan is printed by the dry-run) or `hf download` per `docs/MODELS.md`. The
asset is the engine binary, its CUDA runtime libraries, the license text and the
provenance record — nothing else.
