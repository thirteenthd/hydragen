<#
.SYNOPSIS
HydraGen first-time installer (Windows 10/11, NVIDIA CUDA).

.DESCRIPTION
Builds the canonical T=16 Release binary (build-release\hydragen_serve.exe) using a
self-contained Python .venv (pip-installed cmake + ninja), auto-detects GPU VRAM,
CUDA compute capability, and host RAM (docs/TUNING.md Profiles A / B / C), creates
logs\ + park-disk\, and generates hydragen.json.

Model weights are addressed by preset slug (docs/MODELS.md).  The Qwen3.8-Flash-Next
presets use the Strata pack layout (--pack / --native / --ple-gguf); the Qwen4-35B-A3B
presets load the published 2-shard GGUFs directly (--Gguf, v0.3.1, no pack, no external
tokenizer).  -Gguf PATH overrides a preset for any other model.

.EXAMPLE
.\install.ps1
.\install.ps1 -Model qwen4-35b-a3b-ud-q4_k_xl -ModelDir D:\Models -Lan
.\install.ps1 -Model IQ3_S -DownloadModels -ModelDir D:\Models
.\install.ps1 -Gguf D:\Models\qwen4-35b-a3b\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
.\install.ps1 -Profile balanced -OsTuneup print
.\install.ps1 -DryRun
#>
# Optional two-track tuning parameters:
#   -Profile LEVEL   Structural profile: high-precision|precision|balanced|high-speed|speed
#   -OsTuneup MODE   OS kernel tuning mode: auto|print|skip
param(
  [string]$Model = "",
  [string]$ModelDir = "",
  [string]$Gguf = "",
  [string]$Pack = "",
  [string]$Tokenizer = "",
  [string]$ExpertProfile = "",
  [ValidateSet("auto", "hybrid", "dflash2", "ngram", "none")]
  [string]$Drafter = "auto",
  [ValidateRange(1, 8)]
  [int]$Spec = 6,
  [string]$DraftModel = "",
  [switch]$DownloadModels,
  [string]$CudaArch = "",
  [string]$Gpu = "",
  [string]$Mmproj = "",
  [ValidateSet("auto", "cpu", "gpu", "off", "")]
  [string]$Vision = "",
  [switch]$Reconfigure,
  [string]$HostAddr = "127.0.0.1",
  [int]$Port = 8080,
  [switch]$Lan,
  [string]$ConfigPath = "",
  [switch]$OverwriteConfig,
  [switch]$BuildFromSource,
  [string]$ReleaseTag = "",
  [string]$PrebuiltUrl = "",
  [switch]$DryRun,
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
    [Console]::Error.WriteLine("install.ps1: -Profile requires high-precision|precision|balanced|high-speed|speed")
    exit 2
  }
}
if ($OsTuneup) {
  $OsTuneup = $OsTuneup.ToLowerInvariant()
  if ($OsTuneup -notin @("auto", "print", "skip")) {
    [Console]::Error.WriteLine("install.ps1: -OsTuneup requires auto|print|skip")
    exit 2
  }
}

if ($Lan) { $HostAddr = "0.0.0.0" }
if (-not $ModelDir) { $ModelDir = Join-Path $RepoDir "models" }
if (-not [System.IO.Path]::IsPathRooted($ModelDir)) { $ModelDir = Join-Path $RepoDir $ModelDir }
if (-not $ConfigPath) { $ConfigPath = Join-Path $RepoDir "hydragen.json" }
if (-not [System.IO.Path]::IsPathRooted($ConfigPath)) { $ConfigPath = Join-Path $RepoDir $ConfigPath }

# ------------------------------------------------------------------ -Reconfigure (no rebuild)
if ($Reconfigure) {
  $VenvPyRc = Join-Path $RepoDir ".venv\Scripts\python.exe"
  $CfgPyRc = $null
  $IsPyLauncherRc = $false
  if (Test-Path $VenvPyRc) {
    $CfgPyRc = $VenvPyRc
  } else {
    foreach ($cand in @("py", "python")) {
      $cmd = Get-Command $cand -ErrorAction SilentlyContinue
      if ($cmd) {
        $CfgPyRc = $cmd.Source
        $IsPyLauncherRc = ($cand -eq "py")
        break
      }
    }
  }
  if (-not $CfgPyRc) {
    Write-Error "install.ps1: Python not found; cannot run engine\tools\configure.py"
  }
  [string[]]$rcArgs = @()
  if ($IsPyLauncherRc) { $rcArgs += "-3" }
  $rcArgs += @((Join-Path $RepoDir "engine\tools\configure.py"), "--config", $ConfigPath)
  if ($Model) { $rcArgs += @("--model", $Model) }
  if ($Gguf) { $rcArgs += @("--gguf", $Gguf) }
  if ($ExpertProfile) { $rcArgs += @("--expert-profile", $ExpertProfile) }
  if ($ModelDir -and $PSBoundParameters.ContainsKey("ModelDir")) { $rcArgs += @("--model-dir", $ModelDir) }
  if ($Gpu -ne "") { $rcArgs += @("--gpu", $Gpu) }
  if ($Mmproj) { $rcArgs += @("--mmproj", $Mmproj) }
  if ($Vision) { $rcArgs += @("--vision", $Vision) }
  if ($Profile -and (-not $DryRun)) { $rcArgs += @("--profile", $Profile) }
  if ($DryRun) { $rcArgs += "--dry-run" }
  Write-Host "install.ps1: Reconfiguring $ConfigPath (no rebuild) ..."
  & $CfgPyRc @rcArgs
  if ($LASTEXITCODE -ne 0) {
    Write-Error "install.ps1: configure.py failed with exit code $LASTEXITCODE"
  }
  exit 0
}

# ------------------------------------------------------------------ hardware auto-detection
# Probe GPU VRAM/CC and host RAM before preset resolution so `auto` selects the preset by VRAM.
$GpuIndex = 0
$GpuName = ""
$VramMib = 0
$ComputeCap = ""
$DisplayActive = ($env:HYDRAGEN_DETECT_DISPLAY_ACTIVE -eq "1")
if ($Gpu -ne "") {
  $GpuIndex = [int]$Gpu
}

if ($env:HYDRAGEN_DETECT_VRAM_MIB) {
  $VramMib = [int]$env:HYDRAGEN_DETECT_VRAM_MIB
  if ($env:HYDRAGEN_DETECT_CC) { $ComputeCap = $env:HYDRAGEN_DETECT_CC }
} else {
  $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
  if (-not $smi) { $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue }
  if ($smi) {
    $lines = @(& $smi.Source --query-gpu=index,name,memory.total,compute_cap,display_active --format=csv,noheader,nounits 2>$null | Where-Object { $_ -and ($_ -match ',') })
    $best = $null
    if ($Gpu -ne "") {
      $best = $lines | Where-Object { (($_ -split ',')[0].Trim()) -eq "$GpuIndex" } | Select-Object -First 1
    } else {
      $best = $lines | Sort-Object { [int](($_ -split ',')[2].Trim()) } -Descending | Select-Object -First 1
    }
    if ($best) {
      $parts = $best -split ','
      $GpuIndex = [int]($parts[0].Trim())
      $GpuName = $parts[1].Trim()
      $VramMib = [int]($parts[2].Trim())
      $ComputeCap = $parts[3].Trim()
      if ((-not $env:HYDRAGEN_DETECT_DISPLAY_ACTIVE) -and ($parts.Count -ge 5) -and ($parts[4].Trim().ToLowerInvariant() -eq "enabled")) {
        $DisplayActive = $true
      }
    }
  }
}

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

# ------------------------------------------------------------------ model preset resolution
# HfRepo / HfInclude are the published shards; the on-disk layout mirrors docs/MODELS.md and the
# standard layout: <model-dir>\models\<tier>\<tier>\<shards> for pack presets, and
# <model-dir>\<ggufRel>\<tier>\<shards> for the direct-GGUF presets.
# Keeps a fresh -Model auto install on a direct 2-shard GGUF (zero pack step, embedded MTP + ngram)
# on both 12-16 GB and 24 GB+ GPUs, including 24 GB / 32 GB RAM hosts. Flash-Next stays explicit.
$ModelOmitted = (-not $Model)
$ModelAuto = $false
if ($ModelOmitted -or $Model.ToLowerInvariant() -eq "auto") {
  $ModelAuto = $true
  if ($VramMib -ge 20000) {
    $Model = "qwen4-35b-a3b-ud-q4_k_xl"
  } else {
    $Model = "qwen4-35b-a3b-ud-iq3_xxs"
  }
}
$Preset = ""
$Mode = "pack"            # pack = --pack/--native/--ple-gguf ; gguf = direct --gguf
$Tier = ""
$GgufBase = ""            # pack preset: <GgufBase>-0000N-of-00002.gguf
$GgufRel = ""             # gguf preset: hf --local-dir, relative to ModelDir
$PackSub = ""
$ModelName = ""
$Aliases = @()
$HfRepo = ""
$HfInclude = ""
$ExpertProfileDefault = ""

switch ($Model.ToLowerInvariant()) {
  { $_ -in @("iq3_xxs", "qwen3.8-flash-next", "qwen3.8-flash-next-iq3_xxs") } {
    $Preset = "qwen3.8-flash-next-iq3_xxs"; $Mode = "pack"; $Tier = "IQ3_XXS"
    $GgufBase = "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS"; $PackSub = "iq3_xxs"
    $ModelName = "qwen3.8-flash-next-iq3_xxs"; $Aliases = @("qwen3.8-flash-next", "hydragen", "default")
    $HfRepo = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"; $HfInclude = "IQ3_XXS/*"
    $ExpertProfileDefault = Join-Path $RepoDir "engine\data\expert-profile.bin"
    break
  }
  { $_ -in @("iq3_s", "qwen3.8-flash-next-iq3_s") } {
    $Preset = "qwen3.8-flash-next-iq3_s"; $Mode = "pack"; $Tier = "IQ3_S"
    $GgufBase = "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S"; $PackSub = "iq3_s"
    $ModelName = "qwen3.8-flash-next-iq3_s"; $Aliases = @("qwen3.8-flash-next", "hydragen", "default")
    $HfRepo = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"; $HfInclude = "IQ3_S/*"
    $ExpertProfileDefault = Join-Path $RepoDir "engine\data\expert-profile.bin"
    break
  }
  { $_ -in @("qwen4-35b-a3b", "qwen4-35b-a3b-ud-iq3_xxs", "qwen4-iq3_xxs") } {
    $Preset = "qwen4-35b-a3b-ud-iq3_xxs"; $Mode = "gguf"; $Tier = "UD-IQ3_XXS"
    $GgufRel = "models/qwen4-35b-a3b"
    $ModelName = "qwen4-35b-a3b-ud-iq3_xxs"; $Aliases = @("qwen4-35b-a3b", "hydragen", "default")
    $HfRepo = "unsloth/Qwen4-35B-A3B-GGUF"; $HfInclude = "UD-IQ3_XXS/*"
    break
  }
  { $_ -in @("qwen4-35b-a3b-ud-q4_k_xl", "qwen4-q4_k_xl") } {
    $Preset = "qwen4-35b-a3b-ud-q4_k_xl"; $Mode = "gguf"; $Tier = "UD-Q4_K_XL"
    $GgufRel = "models/qwen4-35b-a3b"
    $ModelName = "qwen4-35b-a3b-ud-q4_k_xl"; $Aliases = @("qwen4-35b-a3b", "hydragen", "default")
    $HfRepo = "unsloth/Qwen4-35B-A3B-GGUF"; $HfInclude = "UD-Q4_K_XL/*"
    break
  }
  default {
    Write-Error "install.ps1: unknown -Model '$Model' (try Get-Help .\install.ps1 -Parameter Model)"
  }
}

# The short tier names and family names still resolve, but they are ambiguous now that two model
# families ship: say which canonical preset they landed on. Never warn for auto or omitted -Model.
if ((-not $ModelAuto) -and (-not $ModelOmitted) -and ($Model.ToLowerInvariant() -ne $Preset)) {
  Write-Host "install.ps1: note: -Model $Model is a compatibility alias for '$Preset'; prefer the full name."
}

# ------------------------------------------------------------------ resolved model paths
# Join-Path resolves PSDrive roots, so it throws on a drive letter that does not exist yet
# (-DryRun -ModelDir D:\Models on a machine with no D:). Build these paths by text instead.
function Join-Under { param([string]$Root, [string]$Leaf) ($Root.TrimEnd('\', '/') + '\' + $Leaf) }
function Test-PathSafe { param([string]$Path) try { return [bool](Test-Path -LiteralPath $Path) } catch { return $false } }

$PackDir = Join-Under $ModelDir "packs\$PackSub"
if (-not $Pack) { $Pack = $PackDir }
if (-not $Tokenizer) { $Tokenizer = Join-Under $PackDir "tokenizer" }
$WeightsDir = Join-Under $ModelDir "models\$Tier"
$GgufDir = Join-Under $WeightsDir $Tier
if ($Mode -eq "pack") {
  $NativeGguf = Join-Under $GgufDir "$GgufBase-00001-of-00002.gguf"
  $PleGguf = Join-Under $GgufDir "$GgufBase-00002-of-00002.gguf"
} else {
  $WeightsDir = Join-Under $ModelDir ($GgufRel -replace '/', '\')
  $NativeGguf = Join-Under (Join-Under $WeightsDir $Tier) "Qwen4-35B-A3B-$Tier-00001-of-00002.gguf"
  $PleGguf = ""
}
if ($Gguf) {
  $NativeGguf = $Gguf
  $Mode = "gguf"
  $PleGguf = ""
  $WeightsDir = Split-Path -Parent $Gguf
  $ExpertProfileDefault = ""
}

# --expert-profile is a per-artifact STRP profile (header n_layers x n_expert): read_expert_profile
# refuses a profile that does not match the model, so it ships only with the preset it was cut for.
if (-not $ExpertProfile) { $ExpertProfile = $ExpertProfileDefault }

# DFlash2 pack auto-discovery: <model-dir>\dflash2\*<family>*.pack only. A pack from another family
# would be attached to the wrong trunk and hard-fail the geometry check at boot, so non-standard
# filenames must come in through -DraftModel instead.
if (-not $DraftModel -and $Drafter -ne "none") {
  $familyTag = ($ModelName -split '-')[0]
  $cands = @()
  $dflashDir = Join-Under $ModelDir "dflash2"
  if (Test-PathSafe $dflashDir) {
    $cands = @(Get-ChildItem -LiteralPath $dflashDir -Filter "*.pack" -ErrorAction SilentlyContinue |
      Sort-Object Name | Where-Object { $_.Name -like "*$familyTag*" } | ForEach-Object { $_.FullName })
  }
  if ($cands) { $DraftModel = $cands[0] }
}
if ($DraftModel -and $Drafter -eq "auto") { $Drafter = "hybrid" }
$DraftVocab = ""
if ($DraftModel -and ($VramMib -ge 16000)) {
  $dvCand = Join-Under (Split-Path -Parent $DraftModel) "draft_vocab.bin"
  if (Test-PathSafe $dvCand) { $DraftVocab = $dvCand }
}

$BuildDir = Join-Path $RepoDir "build-release"
$BinPath = Join-Path $BuildDir "hydragen_serve.exe"
$UsedPrebuilt = $false
$ParkDir = Join-Path $RepoDir "park-disk"
$LogDir = Join-Path $RepoDir "logs"
$LogFile = Join-Path $LogDir "hydragen-serve.log"

# Prebuilt release asset naming (matches docs/archive/CHANGES-pre-rewrite.md §171 and release SOP).
if (-not $ReleaseTag) {
  if ($env:HYDRAGEN_RELEASE_TAG) {
    $ReleaseTag = $env:HYDRAGEN_RELEASE_TAG
  } else {
    $hgVer = "0.4.1"
    $cmPath = Join-Path $RepoDir "engine\CMakeLists.txt"
    if (Test-Path $cmPath) {
      $verLine = Get-Content $cmPath | Where-Object { $_ -match '^set\(HYDRAGEN_VERSION "([^"]+)"\)' } | Select-Object -First 1
      if ($verLine) { $hgVer = $matches[1] }
    }
    $ReleaseTag = "v$hgVer"
  }
}
$PrebuiltAsset = "hydragen-windows-cuda-x86_64.zip"
if (-not $PrebuiltUrl) {
  if ($env:HYDRAGEN_RELEASE_BASE_URL) {
    $PrebuiltUrl = $env:HYDRAGEN_RELEASE_BASE_URL
  } elseif ($env:HYDRAGEN_PREBUILT_URL) {
    $PrebuiltUrl = $env:HYDRAGEN_PREBUILT_URL
  } else {
    $PrebuiltUrl = "https://github.com/thirteenthd/hydragen/releases/download/$ReleaseTag"
  }
}
$PrebuiltUrl = $PrebuiltUrl.TrimEnd('/')

# ------------------------------------------------------------------ host policy (configure.py)
# Single source of truth: delegate HG_HOST_EXPERT_*, HG_ARENA_PIN_GIB, --vram-reserve-mib,
# --park-budget, and explicit STRP validation to engine\tools\configure.py.
# HG_ARENA_PIN_GIB is the HydraGen name of the Windows arena pin since v0.3.4; the old name of the same
# knob is STRATA_ARENA_PIN_GIB.  This installer reads the new name first and still accepts the old one,
# which is what pairs a NEW installer with an OLD configure.py.  The opposite pairing - an OLD installer
# against a NEW configure.py - is the one that fails silently today (the new name matches no pattern, so
# the cap is dropped without an error), and no installer-side pattern can close it: only configure.py can
# speak the old name, and v0.3.4 deliberately does not write it into a config.  The pairing is kept safe
# by shipping install.ps1, install.sh and configure.py from the same release tag.
$ExpertMode = ""
$ExpertPinMib = ""
$ArenaPinGib = ""
$ParkBudgetBytes = "17179869184"
$VenvPyProbe = Join-Path $RepoDir ".venv\Scripts\python.exe"
$CfgPyHost = $null
$CfgPyIsLauncher = $false
if (Test-Path $VenvPyProbe) {
  $CfgPyHost = $VenvPyProbe
} else {
  foreach ($cand in @("py", "python")) {
    $cmd = Get-Command $cand -ErrorAction SilentlyContinue
    if ($cmd) {
      $CfgPyHost = $cmd.Source
      $CfgPyIsLauncher = ($cand -eq "py")
      break
    }
  }
}
if ($CfgPyHost) {
  if ($ExpertProfile) {
    [string[]]$valArgs = @()
    if ($CfgPyIsLauncher) { $valArgs += "-3" }
    $valArgs += @((Join-Path $RepoDir "engine\tools\configure.py"), "--validate-expert-profile", $ExpertProfile)
    & $CfgPyHost @valArgs | Out-Null
    if ($LASTEXITCODE -ne 0) {
      Write-Error "install.ps1: invalid -ExpertProfile '$ExpertProfile' (failed STRP header validation)"
    }
  }
  [string[]]$vrArgs = @()
  if ($CfgPyIsLauncher) { $vrArgs += "-3" }
  $vrArgs += @((Join-Path $RepoDir "engine\tools\configure.py"), "--vram-reserve", "--vram-mib", "$VramMib", "--platform", "windows")
  if ($DisplayActive) { $vrArgs += "--display-active" }
  $vrOut = (& $CfgPyHost @vrArgs)
  if ($LASTEXITCODE -eq 0 -and $vrOut) { $VramReserveMib = [int]("$vrOut".Trim()) }

  [string[]]$pbArgs = @()
  if ($CfgPyIsLauncher) { $pbArgs += "-3" }
  $pbArgs += @((Join-Path $RepoDir "engine\tools\configure.py"), "--park-budget", "--park-dir", $ParkDir)
  $pbOut = (& $CfgPyHost @pbArgs)
  if ($LASTEXITCODE -eq 0 -and $pbOut) { $ParkBudgetBytes = "$pbOut".Trim() }

  [string[]]$cfgArgs = @()
  if ($CfgPyIsLauncher) { $cfgArgs += "-3" }
  $cfgArgs += @((Join-Path $RepoDir "engine\tools\configure.py"), "--model", $ModelName, "--ram-mib", "$RamMib", "--platform", "windows", "--format", "env")
  if ($Gguf) { $cfgArgs += @("--gguf", $Gguf) }
  $cfgOut = & $CfgPyHost @cfgArgs
  if ($LASTEXITCODE -eq 0 -and $cfgOut) {
    foreach ($line in $cfgOut) {
      if ($line -match '^HG_HOST_EXPERT_MODE=(.+)$') { $ExpertMode = $matches[1].Trim() }
      if ($line -match '^HG_HOST_EXPERT_PIN_MIB=(.+)$') { $ExpertPinMib = $matches[1].Trim() }
      # New name first; the old name is the fallback that pairs this installer with a
      # configure.py from before the rename.  The reverse pairing is documented at the
      # "host policy (configure.py)" header above: it cannot be closed from here.
      if ($line -match '^HG_ARENA_PIN_GIB=(.+)$') { $ArenaPinGib = $matches[1].Trim() }
      if (-not $ArenaPinGib -and $line -match '^STRATA_ARENA_PIN_GIB=(.+)$') { $ArenaPinGib = $matches[1].Trim() }
    }
  }
}

if ($ExpertMode -eq "hybrid") {
  $ProfileTag = "$ProfileTag + Profile C (hybrid host experts, pin=$ExpertPinMib MiB)"
} elseif ($ExpertMode -eq "mmap") {
  $ProfileTag = "$ProfileTag + Profile C (mmap host experts)"
}

Write-Host "install.ps1: Model preset -> $Preset ($Mode layout)"
Write-Host "install.ps1: Hardware sizing -> $ProfileTag"
if ($GpuName) {
  Write-Host "install.ps1: GPU[$GpuIndex]: $GpuName ($VramMib MiB VRAM, compute_cap=$ComputeCap, display_active=$DisplayActive) -> CUDA arch=$Arch, --vram-reserve-mib=$VramReserveMib"
} else {
  Write-Host "install.ps1: GPU[$GpuIndex] VRAM=$VramMib MiB, compute_cap=$ComputeCap, display_active=$DisplayActive -> CUDA arch=$Arch, --vram-reserve-mib=$VramReserveMib"
}
Write-Host "install.ps1: Host RAM: $RamMib MiB (host_expert_mode=$(if ($ExpertMode) { $ExpertMode } else { 'arena' }), park_budget=$ParkBudgetBytes)"
if ($DraftModel) {
  Write-Host "install.ps1: Drafter -> --drafter $Drafter --draft-model $DraftModel --spec $Spec"
} else {
  Write-Host "install.ps1: Drafter -> --drafter $Drafter --spec $Spec (no DFlash2 pack under $ModelDir\dflash2; auto falls back to the zero-VRAM n-gram leg)"
}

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
# v0.3.5 Lane 4: the picture-encoder posture is configure.py's to decide (item 1 of this lane).  -Mmproj
# and -Vision are forwarded to it; its --format json decision carries the "vision" block that belongs in
# the config, and the block is written only when configure.py finds both a projector and an encoder beside
# build-release\hydragen_serve.exe.  Under auto/cpu the block says "gpu": false, so the encoder touches no
# VRAM; only -Vision gpu asks for any.  A resolve failure never fails the install: the engine serves text.
function Resolve-HydraGenVisionBlock {
  if (-not $CfgPyHost) { return $null }
  if ($Vision -eq "off") { return $null }
  [string[]]$vArgs = @()
  if ($CfgPyIsLauncher) { $vArgs += "-3" }
  $vArgs += @((Join-Path $RepoDir "engine\tools\configure.py"), "--format", "json", "--gguf", $NativeGguf, "--platform", "windows")
  if ($Mmproj) { $vArgs += @("--mmproj", $Mmproj) }
  # configure.py reserves a missing --vision for preserving an existing config's block; this is a fresh
  # config, so the lane default (auto) is stated explicitly and decides the posture from what is present.
  if ($Vision) { $vArgs += @("--vision", $Vision) } else { $vArgs += @("--vision", "auto") }
  $vOut = (& $CfgPyHost @vArgs)
  if ($LASTEXITCODE -ne 0) {
    Write-Host "install.ps1: configure.py resolved no vision posture (exit code $LASTEXITCODE); writing the config without one."
    return $null
  }
  try { $decision = ($vOut -join "`n") | ConvertFrom-Json } catch { return $null }
  if (-not $decision) { return $null }
  $block = $decision.PSObject.Properties["vision"]
  if (-not $block -or -not $block.Value) { return $null }
  return $block.Value
}

function New-HydraGenConfig {
  $mdFwd = $ModelDir -replace '\\', '/'
  $repoFwd = $RepoDir -replace '\\', '/'
  $envMap = [ordered]@{ "CUDA_MODULE_LOADING" = "LAZY" }
  if ($ExpertMode) {
    $envMap["HG_HOST_EXPERT_MODE"] = $ExpertMode
    if ($ExpertPinMib) {
      $envMap["HG_HOST_EXPERT_PIN_MIB"] = $ExpertPinMib
    }
  }
  if ($ArenaPinGib) {
    # The engine has read HG_ARENA_PIN_GIB since v0.3.4 (engine/src/core/pinned.cu still accepts the
    # old STRATA_ARENA_PIN_GIB name, so an older engine keeps its cap with no change here).
    $envMap["HG_ARENA_PIN_GIB"] = $ArenaPinGib
  }

  $argsList = [System.Collections.Generic.List[string]]::new()
  if ($Mode -eq "pack") { $argsList.Add("--pack"); $argsList.Add(($Pack -replace '\\', '/')) }
  $argsList.Add("--max-context"); $argsList.Add("131072")
  $argsList.Add("--batch"); $argsList.Add("auto")
  if ($Mode -eq "pack") {
    $argsList.Add("--native"); $argsList.Add(($NativeGguf -replace '\\', '/'))
    $argsList.Add("--ple-gguf"); $argsList.Add(($PleGguf -replace '\\', '/'))
  } else {
    $argsList.Add("--gguf"); $argsList.Add(($NativeGguf -replace '\\', '/'))
  }
  if ($ExpertProfile) { $argsList.Add("--expert-profile"); $argsList.Add(($ExpertProfile -replace '\\', '/')) }
  $argsList.Add("--vram-reserve-mib"); $argsList.Add("$VramReserveMib")
  $argsList.Add("--prefill-chunk"); $argsList.Add("7168")
  $argsList.Add("--park"); $argsList.Add(($ParkDir -replace '\\', '/'))
  $argsList.Add("--park-budget"); $argsList.Add("$ParkBudgetBytes")
  if ($Drafter -ne "none") {
    $argsList.Add("--drafter"); $argsList.Add($Drafter)
    if ($DraftModel) {
      $argsList.Add("--draft-model"); $argsList.Add(($DraftModel -replace '\\', '/'))
      if ($DraftVocab) {
        $argsList.Add("--draft-vocab"); $argsList.Add(($DraftVocab -replace '\\', '/'))
      }
    }
    $argsList.Add("--spec"); $argsList.Add("$Spec")
  }

  $cfg = [ordered]@{
    "exe" = ($BinPath -replace '\\', '/')
    "args" = $argsList.ToArray()
    "cwd" = $repoFwd
    "model_name" = $ModelName
    "aliases" = $Aliases
    "log" = ($LogFile -replace '\\', '/')
    "host" = $HostAddr
    "port" = $Port
    "gpu" = $GpuIndex
    "open_browser" = $false
    "env" = $envMap
  }
  if ($Mode -eq "pack") {
    $cfg["tokenizer"] = ($Tokenizer -replace '\\', '/')
  }
  if ($Lan) {
    $cfg["allowed_hosts"] = @("*")
  }
  $visionBlock = Resolve-HydraGenVisionBlock
  if ($visionBlock) {
    $cfg["vision"] = $visionBlock
    if (-not $argsList.Contains("--vision")) {
      $argsList.Add("--vision")
      $cfg["args"] = $argsList.ToArray()
    }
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

# ------------------------------------------------------------------ strata-vision (picture encoder) build
# v0.3.5 Lane 4: a config's "vision" block names strata-vision.exe beside hydragen_serve.exe, so a tree
# built from source has to produce the encoder too.  engine\tools\vision is its own CMake project; it is
# configured with the CUDA architecture this build already chose and the portable (AVX2 baseline) default,
# and its bin\strata-vision.exe is copied beside the engine binary.  A failure here is reported and is not
# fatal: the engine serves text without an encoder, and the vision block is written only when the encoder
# is actually present.
function Build-StrataVision {
  if ($Vision -eq "off") {
    Write-Host "install.ps1: -Vision off: not building strata-vision."
    return
  }
  $visionSrc = Join-Path $RepoDir "engine\tools\vision"
  if (-not (Test-Path (Join-Path $visionSrc "CMakeLists.txt"))) {
    Write-Host "install.ps1: no engine\tools\vision in this tree; the encoder is not built."
    return
  }
  $visionBuild = Join-Path $RepoDir "build-vision"
  Write-Host "install.ps1: Configuring and building strata-vision (CUDA arch=$Arch) ..."
  & $VenvCmake -S $visionSrc -B $visionBuild -G Ninja `
    "-DCMAKE_BUILD_TYPE=Release" `
    "-DSTRATA_VISION_CUDA=ON" `
    "-DSTRATA_PORTABLE=ON" `
    "-DCMAKE_CUDA_ARCHITECTURES=$Arch" `
    "-DCMAKE_CUDA_COMPILER=$NvccPath" `
    "-DCMAKE_MAKE_PROGRAM=$VenvNinja"
  if ($LASTEXITCODE -ne 0) {
    Write-Host "install.ps1: strata-vision configure failed; the engine serves text without the encoder."
    return
  }
  & $VenvCmake --build $visionBuild --target strata-vision --parallel "$(([Environment]::ProcessorCount))"
  if ($LASTEXITCODE -ne 0) {
    Write-Host "install.ps1: strata-vision build failed; the engine serves text without the encoder."
    return
  }
  $visionBin = Join-Path $visionBuild "bin\strata-vision.exe"
  if (Test-Path $visionBin) {
    Copy-Item -Force $visionBin (Join-Path $BuildDir "strata-vision.exe")
    Write-Host "install.ps1: Encoder built OK -> $(Join-Path $BuildDir 'strata-vision.exe')"
  } else {
    Write-Host "install.ps1: strata-vision built but $visionBin is missing."
  }
}

# ------------------------------------------------------------------ model fetch plan (hf download + iq_pack.py)
# uvx runs the huggingface_hub CLI as a package, so it needs the `hf` prefix word; a real hf
# executable does not. Return both parts so the invocation and the printed plan stay identical.
function Resolve-HfTool {
  $venvHf = Join-Path $RepoDir ".venv\Scripts\hf.exe"
  if (Test-Path $venvHf) { return @{ Exe = $venvHf; Pre = @() } }
  $uvx = Get-Command uvx.exe -ErrorAction SilentlyContinue
  if ($uvx) { return @{ Exe = $uvx.Source; Pre = @("hf") } }
  $hf = Get-Command hf.exe -ErrorAction SilentlyContinue
  if ($hf) { return @{ Exe = $hf.Source; Pre = @() } }
  return $null
}

function Write-FetchPlan {
  $hf = Resolve-HfTool
  $call = if ($hf) { (($hf.Exe -replace '\\', '/') + ' ' + ($hf.Pre -join ' ')).Trim() } else { "uvx hf" }
  Write-Host "  1. weights ($HfRepo, $HfInclude):"
  Write-Host "    $call download $HfRepo --include `"$HfInclude`" --local-dir `"$($WeightsDir -replace '\\', '/')`""
  if ($Mode -eq "pack") {
    Write-Host "  2. pack + tokenizer export (seconds to build, no re-download):"
    Write-Host "    .venv\Scripts\python.exe engine\tools\iq_pack.py --gguf `"$(($NativeGguf -replace '\\', '/'))`" --out `"$(($Pack -replace '\\', '/'))`""
  } else {
    Write-Host "  2. no pack needed: v0.3.1 loads the 2-shard GGUF directly and reads the embedded tokenizer."
  }
}

function Install-PrebuiltRelease {
  if ($BuildFromSource) {
    Write-Host "install.ps1: -BuildFromSource set; skipping prebuilt release download."
    return $false
  }
  if ($CudaArch) {
    Write-Host "install.ps1: -CudaArch '$CudaArch' passed explicitly; skipping prebuilt release download."
    return $false
  }
  $tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("hydragen-prebuilt-" + [Guid]::NewGuid().ToString("N"))
  New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null
  $archive = Join-Path $tmpDir $PrebuiltAsset
  $manifest = Join-Path $tmpDir "SHA256SUMS.txt"
  Write-Host "install.ps1: Checking prebuilt release asset: $PrebuiltUrl/$PrebuiltAsset -> $BuildDir"
  try {
    $wc = [System.Net.WebClient]::new()
    try {
      $wc.DownloadFile("$PrebuiltUrl/$PrebuiltAsset", $archive)
    } finally {
      $wc.Dispose()
    }
  } catch {
    Write-Host "install.ps1: prebuilt asset unavailable ($($_.Exception.Message)); falling back to source build."
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
    return $false
  }

  # Primary checksum sidecar: SHA256SUMS.txt; fallback to SHA256SUMS only on 404 / file-not-found.
  $gotManifest = $false
  try {
    $wc = [System.Net.WebClient]::new()
    try {
      $wc.DownloadFile("$PrebuiltUrl/SHA256SUMS.txt", $manifest)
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
      Write-Host "install.ps1: SHA256SUMS.txt download failed ($($_.Exception.Message)); falling back to source build."
      Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
      return $false
    }
    try {
      $wc = [System.Net.WebClient]::new()
      try {
        $wc.DownloadFile("$PrebuiltUrl/SHA256SUMS", $manifest)
        $gotManifest = $true
      } finally {
        $wc.Dispose()
      }
    } catch {
      Write-Host "install.ps1: neither SHA256SUMS.txt nor SHA256SUMS available ($($_.Exception.Message)); falling back to source build."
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
    Write-Host "install.ps1: checksum manifest missing entry for $PrebuiltAsset; falling back to source build."
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
    return $false
  }

  $actual = (Get-FileHash -Algorithm SHA256 -Path $archive).Hash.ToLowerInvariant()
  if ($actual -ne $expected) {
    Write-Host "install.ps1: SHA-256 mismatch for $PrebuiltAsset (expected $expected, got $actual); falling back to source build."
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
    return $false
  }

  $extractDir = Join-Path $tmpDir "extract"
  try {
    Expand-Archive -LiteralPath $archive -DestinationPath $extractDir -Force
  } catch {
    Write-Host "install.ps1: failed to extract $PrebuiltAsset ($($_.Exception.Message)); falling back to source build."
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
    return $false
  }

  # Flatten either flat layout or nested bin/ + lib/ layout into staging dir for build-release\.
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

  $stageBin = Join-Path $stageDir "hydragen_serve.exe"
  if (-not (Test-Path $stageBin)) {
    Write-Host "install.ps1: prebuilt archive did not contain hydragen_serve.exe; falling back to source build."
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
    Write-Host "install.ps1: failed to swap prebuilt binary into $BuildDir ($($_.Exception.Message)); falling back to source build."
    return $false
  }
  if (Test-Path $prevDir) { Remove-Item -Recurse -Force $prevDir }

  $script:BinPath = Join-Path $BuildDir "hydragen_serve.exe"
  $script:UsedPrebuilt = $true
  Write-Host "install.ps1: Installed verified prebuilt binary -> $script:BinPath"
  return $true
}

# ------------------------------------------------------------------ dry-run exit
if ($DryRun) {
  Write-Host "=== DRY RUN (no files written, no build executed) ==="
  if ($BuildFromSource) {
    Write-Host "Prebuilt release check: skipped (-BuildFromSource)"
  } elseif ($CudaArch) {
    Write-Host "Prebuilt release check: skipped (-CudaArch $CudaArch)"
  } else {
    Write-Host "Prebuilt release check:"
    Write-Host "  tag=$ReleaseTag asset=$PrebuiltAsset"
    Write-Host "  dest=$BuildDir"
    Write-Host "  url=$PrebuiltUrl/$PrebuiltAsset"
    Write-Host "  manifest=$PrebuiltUrl/SHA256SUMS.txt (fallback: SHA256SUMS on 404)"
    Write-Host "  fallback=source build (if download, SHA-256 verification, or extraction fails)"
  }
  Write-Host ("CMake configure: `"{0}`" {1}" -f $VenvCmake, ($CmakeConfigureArgs -join " "))
  Write-Host ("CMake build: `"{0}`" {1}" -f $VenvCmake, ($CmakeBuildArgs -join " "))
  Write-Host "Generated config ($ConfigPath):"
  (New-HydraGenConfig | ConvertTo-Json -Depth 5) | Write-Host
  if ($DownloadModels) {
    Write-Host "Model fetch plan:"
    Write-FetchPlan
  }
  exit 0
}

# ------------------------------------------------------------------ Python + self-contained .venv
$PyExe = $null
[string[]]$PyArgs = @()
foreach ($cand in @("py", "python")) {
  $cmd = Get-Command $cand -ErrorAction SilentlyContinue
  if (-not $cmd) { continue }
  [string[]]$checkArgs = if ($cand -eq "py") { [string[]]@("-3", "-c", "import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) else 1)") } else { [string[]]@("-c", "import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) else 1)") }
  & $cmd.Source @checkArgs 2>$null
  if ($LASTEXITCODE -eq 0) {
    $PyExe = $cmd.Source
    [string[]]$PyArgs = if ($cand -eq "py") { [string[]]@("-3") } else { [string[]]@() }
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
Write-Host "install.ps1: Installing Python runtime and monitor tools into .venv ..."
& $VenvPy -m pip -q install `
  -r (Join-Path $RepoDir "engine\requirements.txt") `
  -r (Join-Path $RepoDir "engine\requirements-monitor.txt")
if ($LASTEXITCODE -ne 0) { Write-Error "install.ps1: pip install failed" }

# ------------------------------------------------------------------ prebuilt release or source build
if (-not (Install-PrebuiltRelease)) {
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

  Write-Host "install.ps1: Installing Python build tools into .venv ..."
  & $VenvPy -m pip -q install -r (Join-Path $RepoDir "engine\requirements-build.txt")
  if ($LASTEXITCODE -ne 0) { Write-Error "install.ps1: pip build-tools install failed" }

  Write-Host "install.ps1: Configuring and building hydragen_serve (T=16, CUDA arch=$Arch) ..."
  & $VenvCmake @CmakeConfigureArgs
  if ($LASTEXITCODE -ne 0) { Write-Error "install.ps1: CMake configure failed" }
  & $VenvCmake @CmakeBuildArgs
  if ($LASTEXITCODE -ne 0) { Write-Error "install.ps1: CMake build failed" }
  if (-not (Test-Path $BinPath)) { Write-Error "install.ps1: build finished but $BinPath is missing" }
  Write-Host "install.ps1: Engine built OK -> $BinPath"
  Build-StrataVision
}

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

if ($Profile -and (Test-Path $ConfigPath) -and (Test-Path $VenvPy) -and (Test-Path (Join-Path $RepoDir "engine\tools\configure.py"))) {
  Write-Host "install.ps1: Applying structural profile '$Profile' to $ConfigPath ..."
  $prevEapProf = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    & $VenvPy (Join-Path $RepoDir "engine\tools\configure.py") --config $ConfigPath --profile $Profile
    if ($LASTEXITCODE -ne 0) {
      Write-Warning "install.ps1: configure.py --profile exited with code $LASTEXITCODE"
    }
  } finally {
    $ErrorActionPreference = $prevEapProf
  }
}

# ------------------------------------------------------------------ optional model download
if ($DownloadModels) {
  $hf = Resolve-HfTool
  if (-not $hf) {
    Write-Error "install.ps1: no hf tool. Install it with: .venv\Scripts\pip.exe install -U huggingface_hub (or pip install -U uv for uvx)."
  }
  Write-Host "install.ps1: Downloading $HfRepo ($HfInclude) into $WeightsDir ..."
  New-Item -ItemType Directory -Force -Path $WeightsDir | Out-Null
  & $hf.Exe @($hf.Pre + @("download", $HfRepo, "--include", $HfInclude, "--local-dir", $WeightsDir))
  if ($LASTEXITCODE -ne 0) { Write-Error "install.ps1: hf download failed with exit code $LASTEXITCODE" }
  if ($Mode -eq "pack") {
    if (-not (Test-Path $NativeGguf)) {
      Write-Error "install.ps1: expected $NativeGguf after the download; check --include '$HfInclude'"
    }
    Write-Host "install.ps1: Building the pack with engine\tools\iq_pack.py -> $Pack ..."
    & $VenvPy (Join-Path $RepoDir "engine\tools\iq_pack.py") --gguf $NativeGguf --out $Pack
    if ($LASTEXITCODE -ne 0) { Write-Error "install.ps1: iq_pack.py failed with exit code $LASTEXITCODE" }
  }
} else {
  $missing = ""
  if ($Mode -eq "pack") {
    if (-not (Test-PathSafe (Join-Under $Pack "tokenizer"))) { $missing = $Pack }
    if (-not (Test-PathSafe $NativeGguf)) { $missing = $NativeGguf }
  } else {
    if (-not (Test-PathSafe $NativeGguf)) { $missing = $NativeGguf }
  }
  if ($missing) {
    Write-Host ""
    Write-Host "install.ps1: Model weights were not found under $ModelDir (missing: $missing)."
    Write-Host "  Fetch them with:"
    Write-FetchPlan
    Write-Host "  (Or point --pack / --gguf / --tokenizer in $ConfigPath at existing files.)"
  }
}

Write-Host ""
Write-Host "HydraGen install complete."
Write-Host "  Binary: $BinPath"
Write-Host "  Config: $ConfigPath"
Write-Host "  Start:  .venv\Scripts\python.exe engine\serve\server.py --engine hydragen --config `"$ConfigPath`" --port $Port --api-monitor"

# ------------------------------------------------------------------ advisory host-environment doctor & tuneup offer
if ((Test-Path $VenvPy) -and (Test-Path (Join-Path $RepoDir "engine\tools\configure.py"))) {
  Write-Host ""
  Write-Host "install.ps1: Running advisory host environment check ..."
  $prevEap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    $docOut = & $VenvPy (Join-Path $RepoDir "engine\tools\configure.py") --check-env --config $ConfigPath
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
      if (Test-Path $tuneupScript) { & $tuneupScript -Config $ConfigPath -Yes @tuneupExtra }
    } elseif (([Environment]::UserInteractive -and -not [Console]::IsInputRedirected) -or ($env:HYDRAGEN_ASSUME_TTY -eq "1")) {
      $reply = Read-Host "Untuned host settings detected. Run .\tuneup.ps1 now for optimal MoE performance? [Y/n]"
      if ((-not $reply) -or ($reply.Trim() -match '^(y|yes)$')) {
        if (Test-Path $tuneupScript) { & $tuneupScript -Config $ConfigPath @tuneupExtra }
      } else {
        Write-Host "Tip: run .\tuneup.ps1 to apply recommended host tuning."
      }
    } elseif (($OsTuneup -eq "print") -and (Test-Path $tuneupScript)) {
      & $tuneupScript -Config $ConfigPath -OsOnly -OsTuneup print
    } else {
      Write-Host "Tip: run .\tuneup.ps1 to apply recommended host tuning."
    }
  }
}
