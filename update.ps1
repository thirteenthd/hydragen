<#
.SYNOPSIS
HydraGen in-place updater (Windows 10/11, NVIDIA CUDA).

.DESCRIPTION
Updates the checkout to the latest semantic release tag (v*) by default (or -Main / -Tag),
updates .venv requirements, preserves existing STRATA_WINDOW_MAX_T=16 and
CMAKE_CUDA_ARCHITECTURES from build-release\CMakeCache.txt, and builds
build-release\hydragen_serve.exe without touching untracked hydragen.json, park-disk\,
logs\, or models\.

.EXAMPLE
.\update.ps1
.\update.ps1 -Tag v0.4.3
.\update.ps1 -Main -ForceRebuild
.\update.ps1 -Reconfigure
.\update.ps1 -Profile balanced -OsTuneup print
.\update.ps1 -DryRun
#>
# Optional two-track tuning parameters:
#   -Profile LEVEL   Structural profile: high-precision|precision|balanced|high-speed|speed
#   -OsTuneup MODE   OS kernel tuning mode: auto|print|skip
param(
  [switch]$Main,
  [string]$Tag = "",
  [switch]$BuildFromSource,
  [string]$PrebuiltUrl = "",
  [switch]$Reconfigure,
  [string]$ConfigPath = "",
  [string]$Model = "",
  [string]$Gguf = "",
  [string]$ExpertProfile = "",
  [string]$ModelDir = "",
  [string]$Gpu = "",
  [string]$Mmproj = "",
  [ValidateSet("auto", "cpu", "gpu", "off", "")]
  [string]$Vision = "",
  [switch]$ForceRebuild,
  [switch]$NoRestart,
  [switch]$DryRun,
  [switch]$SkipFetch,
  [switch]$Tuneup,
  [switch]$NoTuneup,
  [string]$Profile = "",
  [string]$OsTuneup = ""
)

$ErrorActionPreference = "Stop"
$RepoDir = $PSScriptRoot
Set-Location $RepoDir

if ($Profile) {
  $Profile = $Profile.ToLowerInvariant()
  if ($Profile -notin @("high-precision", "precision", "balanced", "high-speed", "speed")) {
    [Console]::Error.WriteLine("update.ps1: -Profile requires high-precision|precision|balanced|high-speed|speed")
    exit 2
  }
}
if ($OsTuneup) {
  $OsTuneup = $OsTuneup.ToLowerInvariant()
  if ($OsTuneup -notin @("auto", "print", "skip")) {
    [Console]::Error.WriteLine("update.ps1: -OsTuneup requires auto|print|skip")
    exit 2
  }
}

if (-not $ConfigPath) { $ConfigPath = Join-Path $RepoDir "hydragen.json" }
if (-not [System.IO.Path]::IsPathRooted($ConfigPath)) { $ConfigPath = Join-Path $RepoDir $ConfigPath }

if ($Main -and $Tag) {
  Write-Error "update.ps1: -Main and -Tag are mutually exclusive"
}

# ------------------------------------------------------------------ stale service alias (v0.3.4 C4.3)
# install.sh used to end its systemd user unit with "Alias=strata.service", and update.sh --reconfigure
# strips that leftover - the Alias= line and the strata.service symlink beside the unit - from a tree
# installed before the rename, because the server now answers as HydraGen.  Windows has no equivalent
# artifact: install.ps1 and update.ps1 never created a service, a scheduled task or any other named
# handle for HydraGen (the server here is a process the operator starts), so there is no alias to strip
# and nothing here is renamed, stopped or deleted.  What these scripts can do safely is say so: a
# service actually named "strata" on this machine was not created by them, and it is left alone.
function Show-StaleStrataServiceNote {
  $legacy = Get-Service -Name "strata" -ErrorAction SilentlyContinue
  if ($legacy) {
    Write-Host "update.ps1: a Windows service named 'strata' exists here (state: $($legacy.Status)); it was not created by install.ps1 or update.ps1."
    Write-Host "update.ps1: nothing is renamed or removed - HydraGen on Windows is the server process you start (or your own service around it)."
  }
}

function Invoke-TuneupOfferIfNeeded {
  param([string]$PyExe, [string[]]$PyPrefix = @(), [string]$CfgPath)
  if ($DryRun) { return }
  $cfgScript = Join-Path $RepoDir "engine\tools\configure.py"
  if ((-not $PyExe) -or (-not (Test-Path $cfgScript))) { return }
  Write-Host "update.ps1: Running advisory host environment check ..."
  [string[]]$docArgs = @()
  $docArgs += $PyPrefix
  $docArgs += @($cfgScript, "--check-env", "--config", $CfgPath)
  $prevEap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    $docOut = & $PyExe @docArgs
  } finally {
    $ErrorActionPreference = $prevEap
  }
  $warnCount = 0
  if ($docOut) {
    try {
      $docObj = ($docOut -join "`n").Trim() | ConvertFrom-Json
      if ($docObj -and $null -ne $docObj.warning_count) { $warnCount = [int]$docObj.warning_count }
    } catch {
      $warnCount = 0
    }
  }
  if ($warnCount -gt 0) {
    $tuneupScript = Join-Path $RepoDir "tuneup.ps1"
    [string[]]$tuneupExtra = @()
    if ($Profile) { $tuneupExtra += @("-Profile", $Profile) }
    if ($OsTuneup) { $tuneupExtra += @("-OsTuneup", $OsTuneup) }
    if ($NoTuneup) {
      Write-Host "Tip: run .\tuneup.ps1 to apply recommended host tuning."
    } elseif ($Tuneup) {
      if (Test-Path $tuneupScript) { & $tuneupScript -Config $CfgPath -Yes @tuneupExtra }
    } elseif (([Environment]::UserInteractive -and -not [Console]::IsInputRedirected) -or ($env:HYDRAGEN_ASSUME_TTY -eq "1")) {
      $reply = Read-Host "Untuned host settings detected. Run .\tuneup.ps1 now for optimal MoE performance? [Y/n]"
      if ((-not $reply) -or ($reply.Trim() -match '^(y|yes)$')) {
        if (Test-Path $tuneupScript) { & $tuneupScript -Config $CfgPath @tuneupExtra }
      } else {
        Write-Host "Tip: run .\tuneup.ps1 to apply recommended host tuning."
      }
    } elseif (($OsTuneup -eq "print") -and (Test-Path $tuneupScript)) {
      & $tuneupScript -Config $CfgPath -OsOnly -OsTuneup print
    } else {
      Write-Host "Tip: run .\tuneup.ps1 to apply recommended host tuning."
    }
  }
}

# ------------------------------------------------------------------ -Reconfigure (no rebuild)
if ($Reconfigure) {
  $VenvPy = Join-Path $RepoDir ".venv\Scripts\python.exe"
  $CfgPy = $null
  $IsPyLauncher = $false
  if (Test-Path $VenvPy) {
    $CfgPy = $VenvPy
  } else {
    foreach ($cand in @("py", "python")) {
      $cmd = Get-Command $cand -ErrorAction SilentlyContinue
      if ($cmd) {
        $CfgPy = $cmd.Source
        $IsPyLauncher = ($cand -eq "py")
        break
      }
    }
  }
  if (-not $CfgPy) {
    Write-Error "update.ps1: Python not found; cannot run engine\tools\configure.py"
  }
  [string[]]$cfgArgs = @()
  if ($IsPyLauncher) { $cfgArgs += "-3" }
  $cfgArgs += @((Join-Path $RepoDir "engine\tools\configure.py"), "--config", $ConfigPath)
  if ($Model) { $cfgArgs += @("--model", $Model) }
  if ($Gguf) { $cfgArgs += @("--gguf", $Gguf) }
  if ($ExpertProfile) { $cfgArgs += @("--expert-profile", $ExpertProfile) }
  if ($ModelDir) { $cfgArgs += @("--model-dir", $ModelDir) }
  if ($Gpu -ne "") { $cfgArgs += @("--gpu", $Gpu) }
  if ($Mmproj) { $cfgArgs += @("--mmproj", $Mmproj) }
  if ($Vision) { $cfgArgs += @("--vision", $Vision) }
  if ($Profile -and (-not $DryRun)) { $cfgArgs += @("--profile", $Profile) }
  if ($DryRun) { $cfgArgs += "--dry-run" }
  Write-Host "update.ps1: Reconfiguring $ConfigPath (no rebuild) ..."
  & $CfgPy @cfgArgs
  if ($LASTEXITCODE -ne 0) {
    Write-Error "update.ps1: configure.py failed with exit code $LASTEXITCODE"
  }
  Show-StaleStrataServiceNote             # C4.3: the Windows side of the alias scrub has nothing to strip
  Write-Host "update.ps1: Reconfigure complete."
  if ((-not $DryRun) -and (-not $NoRestart)) {
    Write-Host "update.ps1: If HydraGen is running, restart your server process (or its Windows service) to apply the updated config."
  }
  Invoke-TuneupOfferIfNeeded -PyExe $CfgPy -PyPrefix $(if ($IsPyLauncher) { @("-3") } else { @() }) -CfgPath $ConfigPath
  exit 0
}

# ------------------------------------------------------------------ safety: dirty tracked files
$dirty = git status --porcelain --untracked-files=no
if ($dirty) {
  Write-Error ("update.ps1: tracked files have uncommitted changes; refusing to update:`n" + ($dirty -join "`n"))
}

# ------------------------------------------------------------------ fetch & resolve target
if ((-not $SkipFetch) -and ($env:HYDRAGEN_UPDATE_SKIP_FETCH -ne "1")) {
  if ($DryRun) {
    git fetch origin --tags --prune 2>$null | Out-Null
  } else {
    git fetch origin --tags --prune
    if ($LASTEXITCODE -ne 0) { Write-Error "update.ps1: git fetch failed" }
  }
}

$TargetRef = ""
$TargetKind = "tag"
if ($Main) {
  $TargetRef = "origin/main"
  $TargetKind = "main"
} elseif ($Tag) {
  $TargetRef = $Tag
  $TargetKind = "tag"
} else {
  $latest = git tag -l "v*" --sort=-v:refname | Select-Object -First 1
  if ($latest) {
    $TargetRef = $latest.Trim()
    $TargetKind = "tag"
  } else {
    $TargetRef = "origin/main"
    $TargetKind = "main"
  }
}

$TargetSha = (git rev-parse --verify "$TargetRef^{commit}" 2>$null)
if ($LASTEXITCODE -ne 0 -or -not $TargetSha) {
  Write-Error "update.ps1: target ref '$TargetRef' could not be resolved"
}
$TargetSha = $TargetSha.Trim()
$CurSha = (git rev-parse HEAD).Trim()
$ShortSha = (git rev-parse --short $TargetSha).Trim()

$BuildDir = Join-Path $RepoDir "build-release"
$BinPath = Join-Path $BuildDir "hydragen_serve.exe"
$PrebuiltAsset = "hydragen-windows-cuda-x86_64.zip"
$EffectivePrebuiltUrl = $PrebuiltUrl
if (-not $EffectivePrebuiltUrl) {
  if ($env:HYDRAGEN_RELEASE_BASE_URL) {
    $EffectivePrebuiltUrl = $env:HYDRAGEN_RELEASE_BASE_URL
  } elseif ($env:HYDRAGEN_PREBUILT_URL) {
    $EffectivePrebuiltUrl = $env:HYDRAGEN_PREBUILT_URL
  } elseif ($TargetKind -eq "tag") {
    $EffectivePrebuiltUrl = "https://github.com/thirteenthd/hydragen/releases/download/$TargetRef"
  }
}
$EffectivePrebuiltUrl = if ($EffectivePrebuiltUrl) { $EffectivePrebuiltUrl.TrimEnd('/') } else { "" }

function Update-PrebuiltRelease {
  if ($TargetKind -ne "tag") {
    Write-Host "update.ps1: target kind is '$TargetKind'; using source build."
    return $false
  }
  if ($BuildFromSource) {
    Write-Host "update.ps1: -BuildFromSource set; skipping prebuilt release download."
    return $false
  }
  $tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("hydragen-update-prebuilt-" + [Guid]::NewGuid().ToString("N"))
  New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null
  $archive = Join-Path $tmpDir $PrebuiltAsset
  $manifest = Join-Path $tmpDir "SHA256SUMS.txt"
  Write-Host "update.ps1: Checking prebuilt release asset: $EffectivePrebuiltUrl/$PrebuiltAsset -> $BuildDir"
  try {
    $wc = [System.Net.WebClient]::new()
    try {
      $wc.DownloadFile("$EffectivePrebuiltUrl/$PrebuiltAsset", $archive)
    } finally {
      $wc.Dispose()
    }
  } catch {
    Write-Host "update.ps1: prebuilt asset unavailable ($($_.Exception.Message)); falling back to source build."
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
    return $false
  }

  $gotManifest = $false
  try {
    $wc = [System.Net.WebClient]::new()
    try {
      $wc.DownloadFile("$EffectivePrebuiltUrl/SHA256SUMS.txt", $manifest)
      $gotManifest = $true
    } finally {
      $wc.Dispose()
    }
  } catch {
    $inner = $_.Exception
    if ($inner.InnerException) { $inner = $inner.InnerException }
    $isNotFound = $false
    if ($inner -is [System.Net.WebException]) {
      $resp = $inner.Response
      if ($resp -is [System.Net.HttpWebResponse] -and [int]$resp.StatusCode -eq 404) { $isNotFound = $true }
      elseif ($inner.Message -match 'Could not find file|404') { $isNotFound = $true }
    } elseif ($inner -is [System.IO.FileNotFoundException] -or $inner.Message -match 'Could not find file') {
      $isNotFound = $true
    }
    if (-not $isNotFound) {
      Write-Host "update.ps1: SHA256SUMS.txt download failed ($($_.Exception.Message)); falling back to source build."
      Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
      return $false
    }
    try {
      $wc = [System.Net.WebClient]::new()
      try {
        $wc.DownloadFile("$EffectivePrebuiltUrl/SHA256SUMS", $manifest)
        $gotManifest = $true
      } finally {
        $wc.Dispose()
      }
    } catch {
      Write-Host "update.ps1: neither SHA256SUMS.txt nor SHA256SUMS available ($($_.Exception.Message)); falling back to source build."
      Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
      return $false
    }
  }
  if (-not $gotManifest) {
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
    return $false
  }

  $expected = $null
  foreach ($line in (Get-Content -Path $manifest -ErrorAction SilentlyContinue)) {
    if ($line -match '^([0-9a-fA-F]{64})\s+\*?(.+)$') {
      $leaf = Split-Path -Leaf $matches[2].Trim()
      if ($leaf -eq $PrebuiltAsset) {
        $expected = $matches[1].ToLowerInvariant()
        break
      }
    }
  }
  if (-not $expected) {
    Write-Host "update.ps1: checksum manifest missing entry for $PrebuiltAsset; falling back to source build."
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
    return $false
  }

  $actual = (Get-FileHash -Algorithm SHA256 -Path $archive).Hash.ToLowerInvariant()
  if ($actual -ne $expected) {
    Write-Host "update.ps1: SHA-256 mismatch for $PrebuiltAsset (expected $expected, got $actual); falling back to source build."
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
    return $false
  }

  $extractDir = Join-Path $tmpDir "extract"
  try {
    Expand-Archive -LiteralPath $archive -DestinationPath $extractDir -Force
  } catch {
    Write-Host "update.ps1: failed to extract $PrebuiltAsset ($($_.Exception.Message)); falling back to source build."
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
    return $false
  }

  $stageDir = "$BuildDir.new"
  if (Test-Path $stageDir) { Remove-Item -Recurse -Force $stageDir }
  New-Item -ItemType Directory -Force -Path $stageDir | Out-Null
  $srcRoot = $extractDir
  $topEntries = @(Get-ChildItem -LiteralPath $extractDir)
  if ($topEntries.Count -eq 1 -and $topEntries[0].PSIsContainer -and ($topEntries[0].Name -notin @("bin", "lib"))) {
    $srcRoot = $topEntries[0].FullName
  }
  foreach ($item in (Get-ChildItem -LiteralPath $srcRoot)) {
    if ($item.PSIsContainer -and ($item.Name -in @("bin", "lib"))) {
      foreach ($sub in (Get-ChildItem -LiteralPath $item.FullName)) {
        Copy-Item -LiteralPath $sub.FullName -Destination (Join-Path $stageDir $sub.Name) -Recurse -Force
      }
    } else {
      Copy-Item -LiteralPath $item.FullName -Destination (Join-Path $stageDir $item.Name) -Recurse -Force
    }
  }
  Get-ChildItem -LiteralPath $stageDir -Recurse -File -ErrorAction SilentlyContinue | Unblock-File -ErrorAction SilentlyContinue
  Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue

  if (-not (Test-Path (Join-Path $stageDir "hydragen_serve.exe"))) {
    Write-Host "update.ps1: prebuilt archive did not contain hydragen_serve.exe; falling back to source build."
    Remove-Item -Recurse -Force $stageDir -ErrorAction SilentlyContinue
    return $false
  }

  $prevDir = "$BuildDir.prev"
  if (Test-Path $prevDir) { Remove-Item -Recurse -Force $prevDir }
  if (Test-Path $BuildDir) { Rename-Item -LiteralPath $BuildDir -NewName (Split-Path -Leaf $prevDir) }
  try {
    Rename-Item -LiteralPath $stageDir -NewName (Split-Path -Leaf $BuildDir)
  } catch {
    if (Test-Path $prevDir) { Rename-Item -LiteralPath $prevDir -NewName (Split-Path -Leaf $BuildDir) }
    Remove-Item -Recurse -Force $stageDir -ErrorAction SilentlyContinue
    Write-Host "update.ps1: failed to swap prebuilt binary into $BuildDir ($($_.Exception.Message)); falling back to source build."
    return $false
  }
  if (Test-Path $prevDir) { Remove-Item -Recurse -Force $prevDir }
  Write-Host "update.ps1: Installed verified prebuilt binary -> $BinPath"
  return $true
}

# ------------------------------------------------------------------ up-to-date short-circuit
if (($CurSha -eq $TargetSha) -and (Test-Path $BinPath) -and (-not $ForceRebuild)) {
  Write-Host "HydraGen is already up to date at $TargetRef ($ShortSha)"
  exit 0
}

# ------------------------------------------------------------------ preserve CMake settings
$CacheFile = Join-Path $BuildDir "CMakeCache.txt"
$Arch = ""
$WindowMaxT = "16"
$tLine = $null
if (Test-Path $CacheFile) {
  $cacheLines = Get-Content $CacheFile
  $archLine = $cacheLines | Where-Object { $_ -match '^CMAKE_CUDA_ARCHITECTURES:[^=]*=' } | Select-Object -First 1
  if ($archLine) { $Arch = ($archLine -split '=', 2)[1].Trim() }
  $tLine = $cacheLines | Where-Object { $_ -match '^STRATA_WINDOW_MAX_T:[^=]*=' } | Select-Object -First 1
  if ($tLine) { $WindowMaxT = ($tLine -split '=', 2)[1].Trim() }
}
if (-not $Arch) {
  if ($env:HYDRAGEN_CUDA_ARCH) {
    $Arch = $env:HYDRAGEN_CUDA_ARCH
  } else {
    $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    if (-not $smi) { $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue }
    $cc = if ($smi) { (& $smi.Source --query-gpu=compute_cap --format=csv,noheader,nounits 2>$null | Select-Object -First 1) } else { "" }
    $cc = if ($cc) { $cc.Trim() } else { "" }
    switch ($cc) {
      "8.0"  { $Arch = "80-real" }
      "8.6"  { $Arch = "86-real" }
      "8.9"  { $Arch = "89-real" }
      "9.0"  { $Arch = "90-real" }
      "12.0" { $Arch = "120-real" }
      default { $Arch = "86-real" }
    }
  }
}

function Find-CudaToolkit {
  $cands = @()
  if ($env:CUDA_PATH -and (Test-Path (Join-Path $env:CUDA_PATH "bin\nvcc.exe"))) { $cands += $env:CUDA_PATH }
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
  "-DSTRATA_WINDOW_MAX_T=$WindowMaxT",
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

# ------------------------------------------------------------------ strata-vision (picture encoder) build
# v0.3.5 Lane 4: a config's "vision" block names strata-vision.exe beside hydragen_serve.exe, so a tree
# built from source has to produce the encoder too.  engine\tools\vision is its own CMake project; it is
# configured with the CUDA architecture this build already carries and the portable (AVX2 baseline)
# default, and its bin\strata-vision.exe is copied beside the engine binary.  A failure here is reported
# and is not fatal: the engine serves text without an encoder.
function Build-StrataVision {
  if ($Vision -eq "off") {
    Write-Host "update.ps1: -Vision off: not building strata-vision."
    return
  }
  $visionSrc = Join-Path $RepoDir "engine\tools\vision"
  if (-not (Test-Path (Join-Path $visionSrc "CMakeLists.txt"))) {
    Write-Host "update.ps1: no engine\tools\vision in this tree; the encoder is not built."
    return
  }
  $visionBuild = Join-Path $RepoDir "build-vision"
  Write-Host "update.ps1: Configuring and building strata-vision (CUDA arch=$Arch) ..."
  & $VenvCmake -S $visionSrc -B $visionBuild -G Ninja `
    "-DCMAKE_BUILD_TYPE=Release" `
    "-DSTRATA_VISION_CUDA=ON" `
    "-DSTRATA_PORTABLE=ON" `
    "-DCMAKE_CUDA_ARCHITECTURES=$Arch" `
    "-DCMAKE_CUDA_COMPILER=$NvccPath" `
    "-DCMAKE_MAKE_PROGRAM=$VenvNinja"
  if ($LASTEXITCODE -ne 0) {
    Write-Host "update.ps1: strata-vision configure failed; the engine serves text without the encoder."
    return
  }
  & $VenvCmake --build $visionBuild --target strata-vision --parallel "$(([Environment]::ProcessorCount))"
  if ($LASTEXITCODE -ne 0) {
    Write-Host "update.ps1: strata-vision build failed; the engine serves text without the encoder."
    return
  }
  $visionBin = Join-Path $visionBuild "bin\strata-vision.exe"
  if (Test-Path $visionBin) {
    Copy-Item -Force $visionBin (Join-Path $BuildDir "strata-vision.exe")
    Write-Host "update.ps1: Built $(Join-Path $BuildDir 'strata-vision.exe')."
  } else {
    Write-Host "update.ps1: strata-vision built but $visionBin is missing."
  }
}

# ------------------------------------------------------------------ dry-run exit
if ($DryRun) {
  Write-Host "=== DRY RUN (no git checkout, no build) ==="
  Write-Host "Current HEAD: $CurSha"
  Write-Host "Target ref:   $TargetRef ($ShortSha, kind=$TargetKind)"
  if (($TargetKind -eq "tag") -and (-not $BuildFromSource)) {
    Write-Host "Prebuilt release check:"
    Write-Host "  tag=$TargetRef asset=$PrebuiltAsset"
    Write-Host "  dest=$BuildDir"
    Write-Host "  url=$EffectivePrebuiltUrl/$PrebuiltAsset"
    Write-Host "  manifest=$EffectivePrebuiltUrl/SHA256SUMS.txt (fallback: SHA256SUMS on 404)"
    Write-Host "  fallback=source build (if download, SHA-256 verification, or extraction fails)"
  } else {
    Write-Host "Prebuilt release check: skipped (kind=$TargetKind, build_from_source=$BuildFromSource)"
  }
  Write-Host "CMake flags:  STRATA_WINDOW_MAX_T=$WindowMaxT CMAKE_CUDA_ARCHITECTURES=$Arch"
  Write-Host ("CMake configure: `"{0}`" {1}" -f $VenvCmake, ($CmakeConfigureArgs -join " "))
  Write-Host ("CMake build: `"{0}`" {1}" -f $VenvCmake, ($CmakeBuildArgs -join " "))
  exit 0
}

# ------------------------------------------------------------------ checkout target ref
Write-Host "update.ps1: Updating $CurSha -> $TargetRef ($ShortSha) ..."
if ($TargetKind -eq "main") {
  $curBranch = (git symbolic-ref --short -q HEAD 2>$null)
  if ($curBranch -and $curBranch.Trim() -eq "main") {
    git merge --ff-only origin/main
  } else {
    git checkout -B main origin/main
  }
} else {
  git checkout --detach $TargetRef
}
if ($LASTEXITCODE -ne 0) { Write-Error "update.ps1: git checkout failed" }

# ------------------------------------------------------------------ .venv update
if (-not (Test-Path $VenvPy)) {
  $pyCmd = Get-Command py -ErrorAction SilentlyContinue
  if ($pyCmd) { & $pyCmd.Source -3 -m venv (Join-Path $RepoDir ".venv") }
  else { & python -m venv (Join-Path $RepoDir ".venv") }
  if ($LASTEXITCODE -ne 0) { Write-Error "update.ps1: venv creation failed" }
}
& $VenvPy -m pip -q install `
  -r (Join-Path $RepoDir "engine\requirements.txt") `
  -r (Join-Path $RepoDir "engine\requirements-monitor.txt")
if ($LASTEXITCODE -ne 0) { Write-Error "update.ps1: pip install failed" }

# ------------------------------------------------------------------ prebuilt-first (tag) or MSVC activation & source build
if (-not (Update-PrebuiltRelease)) {
  & $VenvPy -m pip -q install -r (Join-Path $RepoDir "engine\requirements-build.txt")
  if ($LASTEXITCODE -ne 0) { Write-Error "update.ps1: pip build-tools install failed" }

  if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    $vsPath = if (Test-Path $vswhere) { & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath } else { $null }
    if ($vsPath) {
      $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
      if (Test-Path $vcvars) {
        cmd /c "`"$vcvars`" >nul 2>&1 && set" | ForEach-Object {
          if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] }
        }
      }
    }
  }

  if ((-not (Test-Path $CacheFile)) -or (-not $tLine) -or $ForceRebuild) {
    if (-not $CudaDir) { Write-Error "update.ps1: no nvcc.exe found; set CUDA_PATH or install CUDA toolkit" }
    & $VenvCmake @CmakeConfigureArgs
    if ($LASTEXITCODE -ne 0) { Write-Error "update.ps1: CMake configure failed" }
  }
  & $VenvCmake @CmakeBuildArgs
  if ($LASTEXITCODE -ne 0) { Write-Error "update.ps1: CMake build failed" }
  if (-not (Test-Path $BinPath)) { Write-Error "update.ps1: build completed but $BinPath is missing" }
  Build-StrataVision
}

if ($Profile -and (Test-Path $ConfigPath) -and (Test-Path $VenvPy) -and (Test-Path (Join-Path $RepoDir "engine\tools\configure.py"))) {
  Write-Host "update.ps1: Applying structural profile '$Profile' to $ConfigPath ..."
  $prevEapProf = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    & $VenvPy (Join-Path $RepoDir "engine\tools\configure.py") --config $ConfigPath --profile $Profile
    if ($LASTEXITCODE -ne 0) {
      Write-Warning "update.ps1: configure.py --profile exited with code $LASTEXITCODE"
    }
  } finally {
    $ErrorActionPreference = $prevEapProf
  }
}

Write-Host "update.ps1: Update complete at $TargetRef ($ShortSha) -> $BinPath"
if (-not $NoRestart) {
  Write-Host "update.ps1: If HydraGen is running, restart your server process (or its Windows service) to load the updated binary."
}
Invoke-TuneupOfferIfNeeded -PyExe $VenvPy -CfgPath $ConfigPath
