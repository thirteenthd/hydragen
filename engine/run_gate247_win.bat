@echo off
rem §247 Track 2: Windows gates - CUDA hydragen.exe (p1-cuda-t16) + CPU conversation tests incl. batch_draft_gate_test (parkv2-tests).
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d C:\DevOps\HydraGen\engine
set "PATH=C:\DevOps\toolchains\mingw64\bin;%PATH%"
echo === CUDA hydragen.exe ===
ninja -C build\p1-cuda-t16 hydragen.exe || exit /b 1
build\p1-cuda-t16\hydragen.exe --version || exit /b 1
echo === CPU tests build ===
ninja -k 0 -C build\parkv2-tests || echo (dot_x4_bench compile failure is pre-existing; continuing)
echo === batch_draft_gate_test ===
build\parkv2-tests\batch_draft_gate_test.exe || exit /b 1
echo === ctest ===
ctest --test-dir build\parkv2-tests --output-on-failure -E "dot_x4_bench|park_disk_boot_test" || exit /b 1
echo === park_disk_boot_test standalone ===
build\parkv2-tests\park_disk_boot_test.exe || exit /b 1
echo GATE247-WIN-OK
