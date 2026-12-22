<#
.SYNOPSIS
HydraGen v0.2.2 first-time installer (Windows 10/11, NVIDIA CUDA).

.DESCRIPTION
Builds the canonical T=16 Release binary (build-release\hydragen_serve.exe) using a
self-contained Python .venv (pip-installed cmake + ninja), auto-detects GPU VRAM,
CUDA compute capability, and host RAM (docs/TUNING.md Profiles A / B / C), creates
logs\ + park-disk\, and generates hydragen.json.

.EXAMPLE
.\install.ps1
.\install.ps1 -Model IQ3_S -ModelDir D:\Models -Lan
.\install.ps1 -DownloadModels -ModelDir D:\Models
.\install.ps1 -DryRun
#>
param(
  [string]$ModelDir = "",
  [ValidateSet("IQ3_XXS", "IQ3_S")]
  [string]$Model = "IQ3_XXS",
  [switch]$DownloadModels,
  [string]$CudaArch = "",
  [string]$HostAddr = "127.0.0.1",
  [int]$Port = 8080,
  [switch]$Lan,
  [string]$ConfigPath = "",
  [switch]$OverwriteConfig,
  [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoDir = $PSScriptRoot
Set-Location $RepoDir

if ($Lan) { $HostAddr = "0.0.0.0" }
if (-not $ModelDir) { $ModelDir = Join-Path $RepoDir "models" }
if (-not [System.IO.Path]::IsPathRooted($ModelDir)) { $ModelDir = Join-Path $RepoDir $ModelDir }
if (-not $ConfigPath) { $ConfigPath = Join-Path $RepoDir "hydragen.json" }
if (-not [System.IO.Path]::IsPathRooted($ConfigPath)) { $ConfigPath = Join-Path $RepoDir $ConfigPath }

$ModelLower = $Model.ToLowerInvariant()
$BuildDir = Join-Path $RepoDir "build-release"
$BinPath = Join-Path $BuildDir "hydragen_serve.exe"
$ParkDir = Join-Path $RepoDir "park-disk"
$LogDir = Join-Path $RepoDir "logs"
$LogFile = Join-Path $LogDir "hydragen-serve.log"

function Resolve-CudaArch {
  param([string]$ComputeCap)
  switch ($ComputeCap) {
    "8.0"  { return "80-real" }
    "8.6"  { return "86-real" }
    "8.9"  { return "89-real" }
    "9.0"  { return "90-real" }
    "12.0" { return "120-real" }
    default {
      if ($ComputeCap -match '^(8|9|1[0-9])\.[0-9]+$') {
        return ($ComputeCap -replace '\.', '') + "-real"
      }
      return "86-real"
    }
  }
}

# ------------------------------------------------------------------ hardware auto-detection
$GpuName = ""
$VramMib = 0
$ComputeCap = ""

if ($env:HYDRAGEN_DETECT_VRAM_MIB) {
  $VramMib = [int]$env:HYDRAGEN_DETECT_VRAM_MIB
  if ($env:HYDRAGEN_DETECT_CC) { $ComputeCap = $env:HYDRAGEN_DETECT_CC }
} else {
  $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
  if (-not $smi) { $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue }
  if ($smi) {
    $lines = & $smi.Source --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits 2>$null
    $best = $lines | Where-Object { $_ -and ($_ -match ',') } |
      Sort-Object { [int](($_ -split ',')[1].Trim()) } -Descending | Select-Object -First 1
    if ($best) {
      $parts = $best -split ','
      $GpuName = $parts[0].Trim()
      $VramMib = [int]($parts[1].Trim())
      $ComputeCap = $parts[2].Trim()
    }
  }
}

if ($CudaArch) {
  $Arch = $CudaArch
} elseif ($env:HYDRAGEN_CUDA_ARCH) {
  $Arch = $env:HYDRAGEN_CUDA_ARCH
} elseif ($ComputeCap) {
  $Arch = Resolve-CudaArch $ComputeCap
} else {
  $Arch = "86-real"
}

if ($VramMib -ge 20000) {
  $VramReserveMib = 512
  $ProfileTag = "Profile B (24 GB+ VRAM)"
} else {
  $VramReserveMib = 1536
  $ProfileTag = "Profile A (12-16 GB VRAM)"
}

$RamMib = 0
if ($env:HYDRAGEN_DETECT_RAM_MIB) {
  $RamMib = [int]$env:HYDRAGEN_DETECT_RAM_MIB
} else {
  $cs = Get-CimInstance Win32_ComputerSystem -ErrorAction SilentlyContinue
  if ($cs -and $cs.TotalPhysicalMemory) {
    $RamMib = [int]([math]::Floor($cs.TotalPhysicalMemory / 1MB))
  }
}

$HybridHost = $false
$HybridPinMib = 0
if ($RamMib -gt 0 -and $RamMib -lt 56000) {
  $HybridHost = $true
  $HybridPinMib = [Math]::Min(24576, [Math]::Max(8192, $RamMib - 16384))
  $ProfileTag = "$ProfileTag + Profile C (hybrid host experts, pin=$HybridPinMib MiB)"
}

Write-Host "install.ps1: Hardware sizing -> $ProfileTag"
if ($GpuName) {
  Write-Host "install.ps1: GPU: $GpuName ($VramMib MiB VRAM, compute_cap=$ComputeCap) -> CUDA arch=$Arch, --vram-reserve-mib=$VramReserveMib"
} else {
  Write-Host "install.ps1: GPU VRAM=$VramMib MiB, compute_cap=$ComputeCap -> CUDA arch=$Arch, --vram-reserve-mib=$VramReserveMib"
}
Write-Host "install.ps1: Host RAM: $RamMib MiB (hybrid_host_experts=$HybridHost)"

# ------------------------------------------------------------------ CUDA toolkit lookup
function Find-CudaToolkit {
  $cands = @()
  if ($env:CUDA_PATH -and (Test-Path (Join-Path $env:CUDA_PATH "bin\nvcc.exe"))) {
    $cands += $env:CUDA_PATH
  }
  $pf = ${env:ProgramFiles}
  if ($pf) {
    $cudaRoot = Join-Path $pf "NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path $cudaRoot) {
      $cands += (Get-ChildItem $cudaRoot -Directory |
        Where-Object { Test-Path (Join-Path $_.FullName "bin\nvcc.exe") } |
        Sort-Object Name -Descending | ForEach-Object { $_.FullName })
    }
  }
  if (-not $cands) {
    $nv = Get-Command nvcc.exe -ErrorAction SilentlyContinue
    if ($nv) { $cands += (Split-Path (Split-Path $nv.Source)) }
  }
  if ($cands) { return $cands[0] }
  return $null
}

$CudaDir = Find-CudaToolkit
$NvccPath = if ($CudaDir) { Join-Path $CudaDir "bin\nvcc.exe" } else { "nvcc.exe" }

# ------------------------------------------------------------------ config object
function New-HydraGenConfig {
  $mdFwd = $ModelDir -replace '\\', '/'
  $repoFwd = $RepoDir -replace '\\', '/'
  $ggufDir = "$mdFwd/models/$Model/$Model"
  $envMap = [ordered]@{ "CUDA_MODULE_LOADING" = "LAZY" }
  if ($HybridHost) {
    $envMap["HG_HOST_EXPERT_MODE"] = "hybrid"
    $envMap["HG_HOST_EXPERT_PIN_MIB"] = "$HybridPinMib"
  }
  $cfg = [ordered]@{
    "exe" = ($BinPath -replace '\\', '/')
    "args" = @(
      "--pack", "$mdFwd/packs/$ModelLower",
      "--native", "$ggufDir/Qwen3.8-Flash-Next-GSQ-RCO-$Model-00001-of-00002.gguf",
      "--ple-gguf", "$ggufDir/Qwen3.8-Flash-Next-GSQ-RCO-$Model-00002-of-00002.gguf",
      "--expert-profile", "$repoFwd/engine/data/expert-profile.bin",
      "--max-context", "131072",
      "--batch", "auto",
      "--vram-reserve-mib", "$VramReserveMib",
      "--prefill-chunk", "7168",
      "--park", ($ParkDir -replace '\\', '/'),
      "--park-budget", "17179869184"
    )
    "cwd" = $repoFwd
    "tokenizer" = "$mdFwd/packs/$ModelLower/tokenizer"
    "model_name" = "qwen3.8-flash-next-$ModelLower"
    "aliases" = @("qwen3.8-flash-next", "hydragen", "default")
    "log" = ($LogFile -replace '\\', '/')
    "host" = $HostAddr
    "port" = $Port
    "gpu" = 0
    "open_browser" = $false
    "env" = $envMap
  }
  if ($Lan) {
    $cfg["allowed_hosts"] = @("*")
  }
  return $cfg
}

$VenvPy = Join-Path $RepoDir ".venv\Scripts\python.exe"
$VenvCmake = Join-Path $RepoDir ".venv\Scripts\cmake.exe"
$VenvNinja = Join-Path $RepoDir ".venv\Scripts\ninja.exe"

$CmakeConfigureArgs = @(
  "-S", (Join-Path $RepoDir "engine"),
  "-B", $BuildDir,
  "-G", "Ninja",
  "-DCMAKE_BUILD_TYPE=Release",
  "-DSTRATA_ENABLE_CUDA=ON",
  "-DHYDRAGEN_V2_KERNELS=ON",
  "-DSTRATA_WINDOW_MAX_T=16",
  "-DGGML_AVX=ON",
  "-DGGML_AVX2=ON",
  "-DSTRATA_BUILD_TESTS=OFF",
  "-DSTRATA_WERROR=OFF",
  "-DCMAKE_CUDA_ARCHITECTURES=$Arch",
  "-DCMAKE_CUDA_COMPILER=$NvccPath",
  "-DCMAKE_MAKE_PROGRAM=$VenvNinja"
)
$CmakeBuildArgs = @(
  "--build", $BuildDir,
  "--target", "hydragen_serve",
  "--parallel", "$(([Environment]::ProcessorCount))"
)

# ------------------------------------------------------------------ dry-run exit
if ($DryRun) {
  Write-Host "=== DRY RUN (no files written, no build executed) ==="
  Write-Host ("CMake configure: `"{0}`" {1}" -f $VenvCmake, ($CmakeConfigureArgs -join " "))
  Write-Host ("CMake build: `"{0}`" {1}" -f $VenvCmake, ($CmakeBuildArgs -join " "))
  Write-Host "Generated config ($ConfigPath):"
  (New-HydraGenConfig | ConvertTo-Json -Depth 5) | Write-Host
  exit 0
}

# ------------------------------------------------------------------ CUDA & MSVC activation
if (-not $CudaDir) {
  Write-Error "install.ps1: no nvcc.exe found. Install a CUDA toolkit (https://developer.nvidia.com/cuda-downloads) or set CUDA_PATH."
}
Write-Host "install.ps1: CUDA toolkit: $CudaDir"

if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
  $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
  $vsPath = $null
  if (Test-Path $vswhere) {
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
  }
  if (-not $vsPath) {
    Write-Error "install.ps1: no MSVC C++ toolchain found. Install Visual Studio 2022 Build Tools (Microsoft.VisualStudio.Workload.VCTools)."
  }
  $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
  if (-not (Test-Path $vcvars)) {
    Write-Error "install.ps1: vcvars64.bat not found under $vsPath"
  }
  cmd /c "`"$vcvars`" >nul 2>&1 && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] }
  }
  Write-Host "install.ps1: Activated MSVC x64 environment ($vsPath)"
}

# ------------------------------------------------------------------ Python + self-contained .venv
$PyExe = $null
$PyArgs = @()
foreach ($cand in @("py", "python")) {
  $cmd = Get-Command $cand -ErrorAction SilentlyContinue
  if (-not $cmd) { continue }
  $checkArgs = if ($cand -eq "py") { @("-3", "-c", "import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) else 1)") } else { @("-c", "import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) else 1)") }
  & $cmd.Source @checkArgs 2>$null
  if ($LASTEXITCODE -eq 0) {
    $PyExe = $cmd.Source
    $PyArgs = if ($cand -eq "py") { @("-3") } else { @() }
    break
  }
}
if (-not $PyExe) {
  Write-Error "install.ps1: Python 3.10+ with venv and pip is required."
}

if (-not (Test-Path $VenvPy)) {
  & $PyExe @PyArgs -m venv (Join-Path $RepoDir ".venv")
  if ($LASTEXITCODE -ne 0) { Write-Error "install.ps1: venv creation failed" }
}
& $VenvPy -m pip -q install -U pip
if ($LASTEXITCODE -ne 0) { Write-Error "install.ps1: pip upgrade failed" }
Write-Host "install.ps1: Installing Python runtime, monitor, and build tools into .venv ..."
& $VenvPy -m pip -q install `
  -r (Join-Path $RepoDir "engine\requirements.txt") `
  -r (Join-Path $RepoDir "engine\requirements-monitor.txt") `
  -r (Join-Path $RepoDir "engine\requirements-build.txt")
if ($LASTEXITCODE -ne 0) { Write-Error "install.ps1: pip install failed" }

# ------------------------------------------------------------------ canonical T=16 build
Write-Host "install.ps1: Configuring and building hydragen_serve (T=16, CUDA arch=$Arch) ..."
& $VenvCmake @CmakeConfigureArgs
if ($LASTEXITCODE -ne 0) { Write-Error "install.ps1: CMake configure failed" }
& $VenvCmake @CmakeBuildArgs
if ($LASTEXITCODE -ne 0) { Write-Error "install.ps1: CMake build failed" }
if (-not (Test-Path $BinPath)) { Write-Error "install.ps1: build finished but $BinPath is missing" }
Write-Host "install.ps1: Engine built OK -> $BinPath"

# ------------------------------------------------------------------ runtime dirs & config
New-Item -ItemType Directory -Force -Path $LogDir, $ParkDir, $ModelDir | Out-Null

if ((Test-Path $ConfigPath) -and (-not $OverwriteConfig)) {
  Write-Host "install.ps1: Preserving existing config $ConfigPath (updating exe -> $BinPath; pass -OverwriteConfig to regenerate)"
  $existing = Get-Content -Raw -Path $ConfigPath | ConvertFrom-Json
  $existing.exe = ($BinPath -replace '\\', '/')
  [System.IO.File]::WriteAllText($ConfigPath, (($existing | ConvertTo-Json -Depth 8) + "`n"), [System.Text.UTF8Encoding]::new($false))
} else {
  $json = (New-HydraGenConfig | ConvertTo-Json -Depth 5) + "`n"
  [System.IO.File]::WriteAllText($ConfigPath, $json, [System.Text.UTF8Encoding]::new($false))
  Write-Host "install.ps1: Wrote config -> $ConfigPath"
}

# ------------------------------------------------------------------ optional model download
if ($DownloadModels) {
  Write-Host "install.ps1: Downloading models ($Model) into $ModelDir ..."
  cmd /c "`"$(Join-Path $RepoDir 'engine\SETUP.bat')`" --model $Model --data-dir `"$ModelDir`""
  if ($LASTEXITCODE -ne 0) { Write-Error "install.ps1: SETUP.bat failed with exit code $LASTEXITCODE" }
} else {
  $packPath = Join-Path $ModelDir "packs\$ModelLower"
  $gguf1 = Join-Path $ModelDir "models\$Model\$Model\Qwen3.8-Flash-Next-GSQ-RCO-$Model-00001-of-00002.gguf"
  if ((-not (Test-Path $packPath)) -or (-not (Test-Path $gguf1))) {
    Write-Host ""
    Write-Host "install.ps1: Model weights were not found under $ModelDir."
    Write-Host "  Fetch weights & build the pack with:"
    Write-Host "    cmd /c engine\SETUP.bat --model $Model --data-dir `"$ModelDir`""
    Write-Host "  (Or point --pack / --native / --ple-gguf in $ConfigPath at existing files.)"
  }
}

Write-Host ""
Write-Host "HydraGen install complete."
Write-Host "  Binary: $BinPath"
Write-Host "  Config: $ConfigPath"
Write-Host "  Start:  .venv\Scripts\python.exe engine\serve\server.py --engine hydragen --config `"$ConfigPath`" --port $Port --api-monitor"
