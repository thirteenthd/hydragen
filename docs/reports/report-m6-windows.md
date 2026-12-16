# M6-Win — Windows MSVC + CUDA build bring-up (§358)

Date: 2026-12-16 (UTC-7). Branch `feat/m6-v010-release-357`, worktree `C:/DevOps/HydraGen/m6`.
Contract: `docs/CHANGES.md` §439 (counter 289), gate amended by §440 (coordinator ruling, dev tip `66beb46d`).
Commits: `df0318b3` (portability shims) → `0df10fa2` (/W4 warning-clean pass) → `319b3003` (last three sites) → this report.
Host: Windows 11, RTX 3090 SM86 (driver 621.40). STRICT OFFLINE LAW honored: zero contact with modelserver01.chung.lan.

## 1. Gate as amended (§440)

Original §439 W1 said "/W4 /WX". The first build hit three C4996-as-error (C2220) and then
C4244/C4458 in forbidden files (`engine/src/kernels/ngram.cpp`, `engine/include/strata/kernels/ngram.hpp`).
Worker question `msg_179ffd15b8d9` → coordinator ruling `msg_a8f3a51f2ac7` banked as §440:
**option (a) approved permanently** — W1 is `/W4` with `STRATA_WERROR=OFF` (the shipped default at
`engine/CMakeLists.txt:209`), ZERO warnings strictly enforced across all HydraGen-owned sources
(`engine/include/hydragen/*`, `engine/src/hydragen/*`), proven by compile-log grep; NO global
`/wd4244 /wd4458`; out-of-scope Strata warnings inventoried verbatim (below).

## 2. Toolchain and exact commands

- MSVC 19.44.35229.0 (VS 2022 BuildTools 14.44.35207), CUDA 13.5.37 (`nvcc.exe` at
  `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/nvcc.exe`), CMake 4.4.3, Ninja 1.13.2.
- Build dir outside the tracked tree: `C:/DevOps/HydraGen/build-m6-win`. `CMAKE_BUILD_TYPE=Debug`
  (project default when unset — disclosed; the Phase-A MSVC harness used the same default). ccache active.

Configure (after `call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"`):

```
"C:\DevOps\toolchains\mingw64\bin\cmake.exe" -S "C:\DevOps\HydraGen\m6\engine" -B "C:\DevOps\HydraGen\build-m6-win" -G Ninja ^
  -DSTRATA_ENABLE_CUDA=ON -DHYDRAGEN_V2_KERNELS=ON -DCMAKE_CUDA_ARCHITECTURES=86 ^
  -DSTRATA_BUILD_TESTS=ON -DSTRATA_WERROR=OFF ^
  -DCMAKE_MAKE_PROGRAM=C:/DevOps/toolchains/mingw64/bin/ninja.exe
```

(The first configure ran with `-DSTRATA_WERROR=ON` per §439; it was re-run with `OFF` after the §440
ruling. The full cmake path plus explicit `CMAKE_MAKE_PROGRAM` are required: a bare `cmake`/`ninja` on
PATH resolves to mingw64 builds whose `windres` broke the RC step.)

Build:

```
C:\DevOps\toolchains\mingw64\bin\ninja.exe -C C:\DevOps\HydraGen\build-m6-win hydragen_v2_core hydragen_v2_serve hydragen_v2_core_test
```

## 3. W1 result — PASS (as amended)

Clean rebuild from zero (`ninja -t clean` then the build line): **150/150 edges, zero errors, zero FAILED**.
All three targets produced: `hydragen_v2_core.lib`, `hydragen_v2_serve.exe`, `hydragen_v2_core_test.exe`.

Zero warnings across HydraGen-owned sources — grep over the full clean-build log:

```
$ grep -cE "engine[/\\](src|include)[/\\]hydragen[/\\][^ ]+ ?(\([0-9]+(,[0-9]+)?\))? ?: warning" m6_w1_full.log
0
$ grep -cE "engine[/\\](src|include)[/\\]hydragen[/\\][^ ]+ ?(\([0-9]+(,[0-9]+)?\))? ?: error" m6_w1_full.log
0
$ grep -c "warning C" m6_w1_full.log     # total, all out of scope
433
$ grep -c ": error" m6_w1_full.log
0
```

Zero `strata_engine` link dependency — the ninja build statements for all three targets carry no
`strata_engine` reference (`LINK_LIBRARIES` for `hydragen_v2_serve.exe` / `hydragen_v2_core_test.exe` =
`hydragen_v2_core.lib cudart cublas ggml-cpu strata_kernels_cpu.lib ...`, no `strata_engine.lib`), and
`strata_engine.lib` is not even produced by this target set. `dumpbin /dependents` on both exes lists only:
`cublas64_13.dll KERNEL32.dll ADVAPI32.dll MSVCP140D.dll VCRUNTIME140D.dll VCRUNTIME140_1D.dll ucrtbased.dll`
(CUDA runtime statically linked; no Strata DLLs).

### Out-of-scope warning inventory (verbatim, per §440)

433 warnings total, none in HydraGen-owned files. Unique non-generated sites (46):

```
engine\src\core\pinned.cu(1185): warning C4100: 'drop_behind': unreferenced parameter
engine\src\kernels\cuda\s2_expert_grouped.cu(40): warning C4244: 'initializing': conversion from 'const int64_t' to 'const int', possible loss of data
engine\src\kernels\cuda\s2_expert_grouped.cu(41): warning C4244: 'initializing': conversion from 'const int64_t' to 'const int', possible loss of data
engine\src\kernels\cuda\native_moe.cu(35): warning C4244: 'initializing': conversion from 'const int64_t' to 'const int', possible loss of data
engine\include\strata/kernels/ngram.hpp(34): warning C4244: 'initializing': conversion from 'const int64_t' to 'const int', possible loss of data
engine\include\strata/kernels/ngram.hpp(41): warning C4244: 'initializing': conversion from 'const int64_t' to 'const int', possible loss of data
engine\src\kernels\cuda\native_ple_postops.cu(36): warning C4244: 'initializing': conversion from 'const int64_t' to 'const int', possible loss of data
engine\src\kernels\cuda\ple.cu(377): warning C4189: 'hc': local variable is initialized but not referenced
engine\src\kernels\cuda\qsa_decode_attn.cu(24): warning C4244: 'initializing': conversion from 'int64_t' to 'const int', possible loss of data
engine\src\kernels\cuda\qsa_prompt_attn.cu(32): warning C4244: 'initializing': conversion from 'int64_t' to 'const int', possible loss of data
engine\src\kernels\cuda\verify_kernels.cu(1623): warning C4127: conditional expression is constant
engine\include\strata/kernels/cpu/expert.hpp(36): warning C4244: 'initializing': conversion from 'const int64_t' to 'const int', possible loss of data
engine\include\strata/kernels/cpu/expert.hpp(37): warning C4244: 'initializing': conversion from 'const int64_t' to 'const int', possible loss of data
engine\include\strata/kernels/cpu/expert.hpp(38): warning C4244: 'initializing': conversion from 'const int64_t' to 'const int', possible loss of data
engine\include\strata/kernels/cpu/expert.hpp(78): warning C4324: 'strata::kernels::cpu::ActQ': structure was padded due to alignment specifier
engine\src\kernels\cuda\iq_kernels.cu(4224): warning C4459: declaration of 'g_no_sub16_gu' hides global declaration
engine\src\kernels\cuda\i8_expert.cuh(1127): warning C4127: conditional expression is constant
engine\src\kernels\cuda\i8_expert.cuh(1150): warning C4127: conditional expression is constant
engine\src\kernels\cuda\fused_gr.cu(34): warning C4244: 'initializing': conversion from 'const int64_t' to 'const int', possible loss of data
engine\src\kernels\cuda\fused_gr.cu(35): warning C4244: 'initializing': conversion from 'const int64_t' to 'const int', possible loss of data
engine\src\kernels\cuda\fused_gr.cu(37): warning C4244: 'initializing': conversion from 'const int64_t' to 'const int', possible loss of data
engine\src\kernels\cuda\fused_gr.cu(1549): warning C4127: conditional expression is constant
engine\src\kernels\cuda\fused_gr.cu(2749): warning C4127: conditional expression is constant
engine\src\kernels\cuda\fused_gr.cu(2750): warning C4127: conditional expression is constant
engine\src\kernels\cuda\fused_gr.cu(2781): warning C4127: conditional expression is constant
engine\src\kernels\cuda\fused_gr.cu(2782): warning C4127: conditional expression is constant
engine\src\kernels\cuda\fused_gr.cu(2809): warning C4127: conditional expression is constant
engine\src\kernels\cuda\fused_gr.cu(2810): warning C4127: conditional expression is constant
engine\src\kernels\cuda\fused_gr.cu(2885): warning C4127: conditional expression is constant
engine\src\kernels\cpu\tq_avx2.cpp(110): warning C4068: unknown pragma 'GCC'
engine\src\kernels\cpu\tq_avx2.cpp(120): warning C4068: unknown pragma 'GCC'
engine\include\strata/kernels/cpu/pool.hpp(339): warning C4324: 'strata::kernels::cpu::ExpertPool': structure was padded due to alignment specifier
engine\include\strata/kernels/cpu/pool.hpp(340): warning C4324: 'strata::kernels::cpu::ExpertPool': structure was padded due to alignment specifier
engine\include\strata/kernels/cpu/pool.hpp(341): warning C4324: 'strata::kernels::cpu::ExpertPool': structure was padded due to alignment specifier
engine\include\strata/kernels/cpu/pool.hpp(342): warning C4324: 'strata::kernels::cpu::ExpertPool': structure was padded due to alignment specifier
engine\include\strata/kernels/cpu/pool.hpp(343): warning C4324: 'strata::kernels::cpu::ExpertPool': structure was padded due to alignment specifier
engine\include\strata/kernels/cpu/pool.hpp(346): warning C4324: 'strata::kernels::cpu::ExpertPool': structure was padded due to alignment specifier
engine\include\strata/kernels/cpu/pool.hpp(386): warning C4324: 'strata::kernels::cpu::ExpertPool::NodeSync': structure was padded due to alignment specifier
engine\include\strata/kernels/cpu/pool.hpp(387): warning C4324: 'strata::kernels::cpu::ExpertPool::NodeSync': structure was padded due to alignment specifier
engine\include\strata/kernels/cpu/pool.hpp(388): warning C4324: 'strata::kernels::cpu::ExpertPool::NodeSync': structure was padded due to alignment specifier
engine\include\strata/kernels/cpu/pool.hpp(390): warning C4324: 'strata::kernels::cpu::ExpertPool::NodeSync': structure was padded due to alignment specifier
engine\src\kernels\ngram.cpp(284): warning C4458: declaration of 'raw' hides class member
engine\src\kernels\ngram.cpp(292): warning C4458: declaration of 'file' hides class member
engine\src\core\expert_source.cpp(1070): warning C4100: 'exact': unreferenced parameter
engine\src\core\expert_source.cpp(6368): warning C4127: conditional expression is constant
engine\src\core\expert_source.cpp(6372): warning C4127: conditional expression is constant
engine\src\kernels\cuda\sampler.cu(1392) : warning C4702: unreachable code
```

Plus one generated-code class: **C4211 `nonstandard extension used: redefined extern to static` — 243
occurrences (162 unique lines) across the nvcc-generated `tmpxft_*-7_<name>.cudafe1.stub.c` files**
(temp paths regenerate per build, so the class is summarized, not listed line-by-line). Per-code totals
over the whole log: `C4211:243, C4324:111, C4244:57, C4127:13, C4100:2, C4189:2, C4068:2, C4458:2, C4459:1, C4702:1`.

Note: `hydragen_v2_core` compiles three pre-existing files from `engine/src/core/` (`vmm.cpp`,
`pinned.cu`, `expert_source.cpp`) per `engine/cmake/hydragen_v2.cmake` — untouched by this stage; their
warnings appear above.

## 4. Portability shims (`df0318b3`) — every edit `#ifdef _WIN32`-guarded

| File | Site | Fix |
|---|---|---|
| `composition.cpp` | :230 `setenv("STRATA_IDX_POOL_F16","1",1)` | `#ifdef _WIN32 _putenv_s(...) #else setenv(...) #endif` |
| `hydragen_v2_serve.cpp` | :46/:48 `<poll.h>`, `<unistd.h>` | `#ifdef _WIN32` `WIN32_LEAN_AND_MEAN`/`NOMINMAX` + `<windows.h>`+`<io.h>` `#else` originals `#endif`; `typedef SSIZE_T ssize_t` under `_WIN32` |
| `hydragen_v2_serve.cpp` | reader_loop (~:1876) `poll`/`read` | `#ifdef _WIN32` `PeekNamedPipe` + `WaitForSingleObject` (200 ms cadence kept) + `_read`, `ERROR_BROKEN_PIPE` → EOF break `#else` poll/read `#endif` (thread is detached; no shutdown coupling) |
| `hydragen_v2_core_test.cpp` | :31 `<execinfo.h>` | `#ifndef _WIN32` guard; crash handler :~8741 backtrace block `#ifdef _WIN32 (void)sig #else … #endif` |
| `hydragen_v2_core_test.cpp` | [m6 hg_env] `setenv`/`unsetenv` | `_WIN32` shims via `_putenv_s` (`unsetenv` = `_putenv_s(name,"")`) |
| `state_io_service.cpp` | :6-7 `<sys/stat.h>`, `mkdir`/`stat`/`S_ISDIR` | `#ifdef _WIN32` `<direct.h>` + `_stat64`/`_S_IFMT`/`_mkdir` `#else` POSIX `#endif` |
| `model_core.cpp` | existing `_WIN32` ProcessMemMiB block | `WIN32_LEAN_AND_MEAN` + `NOMINMAX` before `windows.h`/`psapi.h` (windows.h `min`/`max` macros poisoned `std::min`, C2589); no psapi link needed — `K32GetProcessMemoryInfo` comes from kernel32 |
| `engine/CMakeLists.txt` | `strata_warnings` | MSVC-only `target_compile_definitions(strata_warnings INTERFACE _CRT_SECURE_NO_WARNINGS)` (kills the C4996→C2220 class in forbidden files without touching them; accepted by §440) |

Already-guarded sites verified, no edit needed: `composition.cpp:953` dlfcn (`#if defined(__linux__)`),
`expert_source.cpp` (all POSIX hits guarded), `native_dense.cpp:651` setenv (non-Windows branch),
`basin_kv.cpp` (no mmap).

## 5. /W4 warning-clean pass (`0df10fa2`, `319b3003`) — warning-only, zero Linux logic drift

Classes (all in `engine/include/hydragen/*` + `engine/src/hydragen/*`):
- **C4244 narrowing**: explicit casts where the callee signature already fixes the width —
  `(int) (2 * HD)` at the `native_qsa_rms_norm_rope` `in_stride` args (`composition.cpp:3079,:3089`,
  `bulk_prefill.cpp:2535`); `std::max<uint32_t>(1u, (uint32_t)(held[vi].first >> cfg_.swap_margin_shift))`
  (`residency_service.cpp:453`); `(int32_t)` on the two int64_t geometry dims in
  `state_io_service.cpp` `geometry_hash` (GCC `-Wnarrowing` fires on the same brace-init today — verified
  with mingw g++ — so the hashed bytes and both platforms' codegen are unchanged); split chained
  assignment `tele_.ms_since_restore = 0; tele_.windows_since_restore = 0;` (`composition.cpp:3817`).
- **C4456/C4458 shadowing**: renames only — `cap→pcie_cap`, `HC→tap_hc`, `take→take_lru`,
  `hs→hstats` (serve telemetry block), `c→cc` (core_test loops).
- **C4100/C4189 unused**: `(void) k;` (`state_io_service.cpp release_held`), `(void) N; (void) HD;`
  (`dflash2_drafter.cpp record_kv/record_block`), `[[maybe_unused]]` on `hg_env.hpp warn_once`'s
  documentation-only `modern` parameter.
- **C4477/C4473 printf**: format fixes in `hydragen_v2_core_test.cpp` — `%lld`/`PRId64` widths, and two
  latent argument bugs fixed (a missing segment index at :4504 and a missing `err.c_str()` at :5964-5968;
  test-only TU, the printed text was garbage before).
- **C4018 signed/unsigned**: cast at `hydragen_v2_core_test.cpp:3041`.
- **C4127**: `hydragen_v2_core_test.cpp:1679` sentinel made deliberately non-const so MSVC does not
  constant-fold the CHECK compare (value identical).
- **C4702 unreachable**: `composition.cpp` `graph_window_eligible`/`spec_graph_eligible` — the
  `#if !defined(__linux__) return false; #else … #endif` tails restructured so MSVC sees no code after
  the unconditional return; Linux branch byte-identical.

## 6. W2 smoke — partial, gated by the LOCAL-GPU SAFETY LAW

`hydragen_v2_serve.exe` **has no `--help`/`--version` flag** (parse_args routes unknown flags to
`o.ignored`; the HydraGen 0.1.0 banner prints only after model open, i.e. after GPU load). Adding the
flag would change Linux behavior (it previously fell through to the ignored-flag path) and therefore
violates the STRICT LINUX-PARITY INVARIANT — disclosed as a deviation instead of patched.

Verbatim, zero GPU load (parse fails before any CUDA call; exit 2):

```
$ ./hydragen_v2_serve.exe --version
ERR --pack and --native are required
$ ./hydragen_v2_serve.exe --help
ERR --pack and --native are required
```

The run itself is the PE bring-up proof: both exes start, resolve every DLL import
(`dumpbin /dependents` list in §3), and exit cleanly.

Unit smoke: `nvidia-smi --query-gpu=memory.free` → **1188 MiB free** (the hermes backend on
127.0.0.1:8080 holds ~23 GiB of the 24 GiB card). The W2 gate requires ≥ 2 GiB free before
`hydragen_v2_core_test.exe --unit`; 1188 MiB < 2048 MiB, so per the LOCAL-GPU SAFETY LAW the unit smoke
was **skipped, nothing evicted**. `hydragen_v2_core_unit` (ctest label) is registered and ready for a
box where the backend is idle.

## 7. W3 Linux-safety & hygiene

- Diff scope `23bee451..HEAD`: 11 files — `engine/CMakeLists.txt`, `engine/include/hydragen/{hg_env,composition,step_executor}.hpp`,
  `engine/src/hydragen/{composition,model_core,bulk_prefill,hydragen_v2_serve,hydragen_v2_core_test,residency_service,state_io_service,dflash2_drafter}.cpp`.
  Forbidden-path grep (`engine/src/core/`, `engine/src/kernels/`, `engine/src/prefill/`, `engine/sycl/`,
  `engine/serve/`, `generate.cpp`, `verify.cpp`, `dflash2.cpp`, `mtp.cpp`, `strata_engine`, `docs/CHANGES.md`): **0 hits**.
- Every C++ edit is either inside a `#ifdef _WIN32` / `#if defined(_WIN32)` block or a warning-only
  cross-platform narrowing/rename/cast with identical values — Linux codegen unaffected.
  `engine/CMakeLists.txt` change is `if(MSVC)`-gated; Linux flags byte-identical.
- Python suites (contract interpreter `C:/Users/thirt/AppData/Local/Programs/Python/Python312/python`,
  3.12.10 — the default 3.14.9 lacks `regex`), run from `engine/`:
  `serve.test_hg_env` Ran 6 tests OK; `serve.test_monitor` Ran 13 tests OK (4.581 s);
  `serve.test_prometheus` Ran 8 tests OK (2.173 s).

## 8. Deviations & disclosures

1. W1 gate amended to `/W4` + `STRATA_WERROR=OFF` per §440 (coordinator-approved); no global `/wd` flags added.
2. `_CRT_SECURE_NO_WARNINGS` on `strata_warnings` (MSVC-only) — accepted by §440.
3. `hydragen_v2_serve.exe` has no `--help`/`--version`; the "HydraGen 0.1.0 banner" sub-gate is
   unsatisfiable on Windows without a Linux-visible behavior change. Clean parse-failure output above.
4. `hydragen_v2_core_test.exe --unit` skipped: 1188 MiB free VRAM < 2 GiB gate (backend on :8080 untouched).
5. Build type is the project default `Debug` (Debug CRT: `ucrtbased.dll`/`MSVCP140D.dll`); same default as the M6-A3 MSVC harness.
6. Windows configure registers 278 strata test labels; two are not registered on this box: the
   pack/full/experts.bin expert-arena load test (no pack present) and the iq_parity fixture test
   (no python3 with numpy on the probed interpreters).
7. Two latent printf argument bugs in `hydragen_v2_core_test.cpp` (missing seg index, missing `err.c_str()`)
   were fixed as part of the C4473 cleanup — test-only output text, no logic change.
8. `vcvars64.bat` prints a benign `'vswhere.exe' is not recognized` line when invoked from a bash-spawned
   cmd context; the environment still initializes (all builds used it).

---

# M6-Win2 — Windows nvcuda.dll CUDA Graphs + drafting.py DFlash2 passthrough (§443)

Date: 2026-12-16 (UTC-7), same host/toolchain as above. Branch `feat/m6-v010-release-357`, worktree
`C:/DevOps/HydraGen/m6`, base `13cf4f4a`. Contract: `docs/CHANGES.md` §443 (counter 293).
Commits: `c00e3bce` (engine + Python + tests) → `1cd0d47d` (C4456 rename) → this report.
Safety laws honored: zero ms01 contact; ZERO GPU load — no serve launch, no `--unit`, no captures, no
benchmarks; Strata on 127.0.0.1:8080 untouched (netstat verified before and during).

## 9. Changes (per §443)

(a) `engine/src/hydragen/composition.cpp`: the CgDriver gate widens to
`#if defined(__linux__) || defined(_WIN32)`; the Linux `dlopen("libcuda.so.1")`/`dlsym` branch stays
verbatim; a new `#elif defined(_WIN32)` branch resolves the same three `_v2` entry points from
`nvcuda.dll` (`LoadLibraryA` + `GetProcAddress`, `CUDAAPI` function-pointer typedefs,
`WIN32_LEAN_AND_MEAN` + `NOMINMAX` per the `model_core.cpp` precedent). The six
`#if !defined(__linux__)` graph guards — `graph_eligible`, `capture_graph_layer`, `patch_graph_layer`,
`spec_graph_eligible`, `capture_spec_graph_layer`, `patch_spec_graph_layer` — flip to
`#if !defined(__linux__) && !defined(_WIN32)`, so DEC_GRAPH / SPEC_GRAPH / dual-lane PINGPONG compile
and run on Windows. One warning-only rename inside the spec capture (`k` → `di`, C4456, §440 law).
(b) `engine/strata_control/drafting.py`: `FORM_HYDRAGEN = "hydragen-v2"` +
`_MARK_HYDRAGEN = b"hydragen v2 serve"`, checked FIRST in `_read_form` (the v2 binary carries
`--mtp-draft-vocab` as an alias, so the legacy marks would misread it). `apply()` passes a HydraGen v2
binary's arguments through untouched: never strips `--draft dflash2` / `--draft-model` / `--draft-vocab`
/ `--spec` / `--draft-conf`, never injects the legacy `--draft-fallback none`. Legacy strata-engine
behavior unchanged: the `engine_form()` call is hoisted (pure, memoized) and every non-HYDRAGEN path
flows exactly as before.
(c) `engine/serve/server.py`: the INFO `draft_mode` sync (§436 4e) now also rewrites
`drafting_note` from the engine's own word — `"Drafting: DFlash2"` / `"Drafting: off"` — so a stale
launcher note never leaks into /metrics.
(d) `engine/src/hydragen/hydragen_v2_core_test.cpp`: the `--unit` park dir and the M2-A probe park dir
move to `std::filesystem::temp_directory_path() / "m2a-unit-park"` (resp. `"m2a-probe-park"`) under
`#ifdef _WIN32`, cleared with `remove_all(ec)` instead of `std::system("rm -rf ...")` — zero `'rm' is
not recognized` from `--unit` on Windows. The `<filesystem>` include sits inside the existing `_WIN32`
block; the POSIX branches are byte-identical.
(e) This section.

## 10. W1-Rel — PASS

Clean configure into `C:/DevOps/HydraGen/build-m6-win-rel` (dir wiped first; after
`call "...\vcvars64.bat"`):

```
"C:\DevOps\toolchains\mingw64\bin\cmake.exe" -S "C:\DevOps\HydraGen\m6\engine" -B "C:\DevOps\HydraGen\build-m6-win-rel" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DGGML_AVX=ON -DGGML_AVX2=ON ^
  -DSTRATA_WERROR=OFF -DSTRATA_BUILD_TESTS=OFF ^
  -DSTRATA_ENABLE_CUDA=ON -DHYDRAGEN_V2_KERNELS=ON -DCMAKE_CUDA_ARCHITECTURES=86 ^
  -DCMAKE_MAKE_PROGRAM=C:/DevOps/toolchains/mingw64/bin/ninja.exe
```

Build (then a second pass after the C4456 fix: `ninja -t clean` + the same line — the final log is the
clean-rebuild one): `[150/150] Linking CXX executable hydragen_v2_serve.exe` /
`hydragen_v2_core_test.exe`, zero FAILED.

Zero-warning proof, grep over the final clean-build log (`m6win2_w1rel_final.log`):

```
$ grep -cE "engine[/\\](src|include)[/\\]hydragen[/\\][^ ]+ ?(\([0-9]+(,[0-9]+)?\))? ?: warning" m6win2_w1rel_final.log
0
$ grep -cE "engine[/\\](src|include)[/\\]hydragen[/\\][^ ]+ ?(\([0-9]+(,[0-9]+)?\))? ?: error" m6win2_w1rel_final.log
0
$ grep -c "warning C" m6win2_w1rel_final.log     # total, all out of scope (same 433 as §440 inventory)
433
$ grep -c ": error" m6win2_w1rel_final.log
0
```

Zero `strata_engine` dependency — `dumpbin /dependents` on both exes lists only
`cublas64_13.dll KERNEL32.dll ADVAPI32.dll MSVCP140.dll VCRUNTIME140.dll VCRUNTIME140_1.dll
api-ms-win-crt-*` (Release CRT; CUDA runtime statically linked). No `nvcuda.dll` import either — the
driver is resolved at runtime by `LoadLibraryA`, never linked, same law as the Linux branch.

Artifacts (built 2026-12-16 15:25 local):

```
C:\DevOps\HydraGen\build-m6-win-rel\hydragen_v2_serve.exe      54,369,792 B
  SHA256 6da87316579cabcf2c384623d79099233fda0fbecd7a7c7a70a51bdb9a701dce
C:\DevOps\HydraGen\build-m6-win-rel\hydragen_v2_core_test.exe  54,720,512 B
  SHA256 2b9b0cda759bb892a4799650458782f9a9e47939acfc932ab8ff0852770188e3
```

Marker scan (static file read, no launch): `b"hydragen v2 serve"` occurs 10× in
`hydragen_v2_serve.exe` (first at offset 4150744), and the real code path confirms
`drafting.engine_form(<that exe>) == "hydragen-v2"`.

## 11. W2-Py — PASS (zero regressions vs the 13cf4f4a control on this box)

Interpreter `C:/Users/thirt/AppData/Local/Programs/Python/Python312/python.exe` (3.12.10), run from
`engine/`. New tests: `tests/terminal/test_drafting.py::TheHydraGenV2EnginePassesItsOwnFlags` 4/4 OK
(v2 form read; `--draft dflash2 --draft-model --draft-vocab --spec 4 --draft-conf` preserved with no
`--draft-fallback` injected on a fake binary containing `b"hydragen v2 serve"`; config-choice
passthrough; legacy no-`--draft-fallback` binary still FORM_NONE) and
`serve/test_drafting_retry.py::TheEngineDraftModeClearsStaleNotes` 2/2 OK (INFO
`draft_mode=dflash2`/`none` clears a stale launcher `drafting_note`); the suite total went 7 → 9 OK.

Drafting suites (branch): test_drafting Ran 67 errors=1; auto_mtp 9 OK; card_window 9 OK; file_fit 16
OK; hardware Ran 23 errors=4; selector_q4 Ran 5 errors=1; single 22 OK; slot_default 18 OK;
streaming_class 15 OK; switch Ran 6 errors=1; tuned 103 OK; vocab_language 23 OK (skipped=1);
app_first_load_drafter_0214 1 OK; feed_model_plan_drafter 2 OK. Every error is a pre-existing
`ModuleNotFoundError: numpy` / `rich` on this interpreter — the same counts at the 13cf4f4a control
worktree (test_drafting 63→67 = exactly my 4 new tests, errors 1/4/1/1 identical before and after).
Phase-A trio re-run: `serve.test_hg_env` Ran 6 OK; `serve.test_monitor` Ran 13 OK;
`serve.test_prometheus` Ran 8 OK — matches §7.

Full serve suite (`python -m unittest discover -s serve -t . -p "test_*.py"`), like-for-like on this
Windows box: branch `1cd0d47d` **Ran 1540 failures=4 errors=6 skipped=39** vs control `13cf4f4a`
**Ran 1538 failures=4 errors=6 skipped=39** — +2 tests (my two new serve tests), identical
failure/error/skip sets (same leading `AssertionError: 512 != 3`), i.e. zero regressions. The Linux
branch reference (§437 M6-A2) was Ran 1538 failures=4 errors=1 skipped=24; the errors 6-vs-1 and
skipped 39-vs-24 deltas are this box's environment (numpy/rich imports, platform skips), present
identically at the control tip.

## 12. W3 Linux-parity audit

`git diff --name-only 13cf4f4a..HEAD` = exactly `engine/serve/server.py`,
`engine/serve/test_drafting_retry.py`, `engine/src/hydragen/composition.cpp`,
`engine/src/hydragen/hydragen_v2_core_test.cpp`, `engine/strata_control/drafting.py`,
`engine/tests/terminal/test_drafting.py` (+ this report) — forbidden-path grep 0 hits.

- `composition.cpp`: the outer `#if defined(__linux__) || defined(_WIN32)` is true on Linux and the
  inner `#if defined(__linux__)` selects the same branch as before — the Linux token stream is
  unchanged. The `#elif defined(_WIN32)` block never preprocesses on Linux. Each guard flip
  `#if !defined(__linux__)` → `#if !defined(__linux__) && !defined(_WIN32)`: on Linux the first
  operand is false and `&&` short-circuits — identical value, identical branch. The `k`→`di` rename is
  warning-only with identical values on both platforms (§440 law).
- `hydragen_v2_core_test.cpp`: the `<filesystem>` include sits inside the existing `#ifdef _WIN32`
  block; all four park-dir sites are `#ifdef _WIN32` / `#else` with the POSIX branch byte-identical.
- `drafting.py` / `server.py`: platform-neutral Python; the legacy engine path is unchanged by
  construction (hoisted pure `engine_form`, early return only for `FORM_HYDRAGEN`), and the control
  suite comparison above shows the same deterministic outcome set.

## 13. Deviations & disclosures (M6-Win2)

1. CUDA arch flag: the contract's `-DCUDA_ARCHITECTURES=86` is not a name this repo honors —
   `engine/cmake/backends/cuda.cmake:19-33` reads `CMAKE_CUDA_ARCHITECTURES` (default 120 when unset).
   The gate ran with `-DCMAKE_CUDA_ARCHITECTURES=86` (same value; the name M6-Win §2 used).
2. `STRATA_BUILD_TESTS=OFF` per contract: `hydragen_v2_core_test` is still BUILT — its
   `add_executable` lives outside the test-registration guard (`engine/cmake/hydragen_v2.cmake:76-79`);
   only the ctest registration `hydragen_v2_core_unit` (:80-83) is skipped. Both gate targets were
   produced under OFF, so no pre-choice mail was needed; the Architect runs `--unit` directly against
   the exe.
3. `-DSTRATA_ENABLE_CUDA=ON -DHYDRAGEN_V2_KERNELS=ON` carried from M6-Win §2 (without them the CUDA
   kernel libraries are silently skipped and the failure surfaces only at link).
4. One C4456 (`k` hides the `SpecGraphKey` reference at composition.cpp:2070) was exposed by the newly
   Windows-compiled spec-capture block; fixed by the §440 warning-only rename (`k`→`di`, commit
   `1cd0d47d`). The first clean build (before the fix) showed exactly that one hydragen-TU warning;
   the final clean rebuild shows 0.
5. `hydragen_v2_core_test.cpp`: two more `rm` sites beyond the contract's :1355/:1399 — the M2-A probe
   park cleanup (:7169) and the probe default park dir (:8785) — got the same `_WIN32` guard. Same
   defect class (`rm` does not exist on Windows); probe-only paths, zero Linux delta.
6. First build attempt no-oped: `cmd //c '...'` from git-bash does not pass the command on this host
   (MSYS conversion disabled) — cmd went interactive and the log held only its banner. Re-launched via
   a `.bat` under `cmd /c`; all numbers above come from the `.bat` runs.
7. Out-of-scope warning total is 433 in this Release build — the same count as the §440 Debug-build
   inventory; none in HydraGen-owned files.
