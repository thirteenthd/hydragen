# HydraGen Release Workflow (v0.3.3)

The steps below are exactly what `tools/package_release.py` implements, and
`engine/serve/test_v033_package_release.py` pins them against the tool. A release is a
git tag plus the precompiled asset pack this workflow produces; nothing is published
until every archive has passed the pre-publish gate.

## 1. Version source

The release version is read from `engine/CMakeLists.txt`
(`set(HYDRAGEN_VERSION "0.3.3")`). The packager reads it from the tree; it is never
hand-typed into an asset name, a checksum line, or a document.

## 2. Build the binaries you will package

`./install.sh` (Linux) / `.\install.ps1` (Windows) build the canonical T=16 binary into
`build-release/hydragen_serve` (`.exe` on Windows). A manual build uses the README's
"Manual Build from Source" CMake lines (`-DSTRATA_WINDOW_MAX_T=16`,
`-DHYDRAGEN_V2_KERNELS=ON`, `-DSTRATA_ENABLE_CUDA=ON`). The packager collects binaries
from `build-release/` only — a binary that was not built there is not a release asset.

## 3. Package

```bash
python tools/package_release.py [--repo DIR] [--out DIR]
```

The packager then does exactly four things:

1. **Collect** the built binaries that exist in `build-release/`, and classify each one
   from the file's own bytes, never from its name: an x64 PE (`Machine 0x8664`) is
   claimed as `windows-x86_64`, a 64-bit x86-64 ELF (`e_machine 0x3E`) as
   `linux-x86_64`. Anything else is refused.
2. **Emit exactly the assets that exist**: one zip per platform,
   `hydragen-<version>-<platform>.zip`, containing the binary under its own name plus a
   `BUILD-INFO.json` provenance stamp (version, platform, source commit, binary md5 and
   sha256, pack time). A platform with no built binary is printed as not claimed and
   emits no asset; the packager never promises an asset it did not build. If this host
   could only build one platform, the release carries exactly that one platform's zip.
3. **Write the checksum sidecar**: one file, `hydragen-<version>-checksums.txt`, holding
   md5 and sha256 for every asset (binary and archive), generated from the files on disk
   in the same run — never hand-typed — with the digest lengths asserted before writing
   (32 hex chars for md5, 64 for sha256).
4. **Gate every archive before it is published**: after assembling each zip, the
   packager re-opens it, asserts the expected members (the binary and
   `BUILD-INFO.json`) are present, extracts the binary, re-hashes it, and compares it
   against the checksum sidecar entry. The sidecar is then re-read from disk and every
   line re-proved against the files it names. An archive that cannot prove it
   round-trips fails the run.

## 4. Exit codes

- `0` — assets packaged and every archive passed the pre-publish gate.
- `2` — no built binary found under `build-release/`: nothing to package, said plainly,
  no manifest emitted.
- `3` — the pre-publish archive gate failed (member missing, digest mismatch, unreadable
  archive, or a sidecar line that does not match its asset).
- `4` — environment error (no `HYDRAGEN_VERSION` in `engine/CMakeLists.txt`, no git
  commit to stamp, or two build products claiming one platform).

## 5. Publish

Attach every file in the output directory (default `dist/`, which git ignores) to the
GitHub Release for the tag, and nothing else: the per-platform zips plus the single
checksum sidecar. The sidecar travels with the assets so a user can verify both digests
of every download.

## 6. What is not in a release asset

Model weights are never packaged. Users fetch them with `./install.sh --download-models`
(the fetch plan is printed by the dry-run) or `hf download` per `docs/MODELS.md`. The
asset is the engine binary and its provenance stamp only.