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
