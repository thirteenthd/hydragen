<#
.SYNOPSIS
HydraGen two-track engine profile and host OS tuneup helper (Windows 10/11).

.DESCRIPTION
Track 1 (unprivileged user-space):
  Applies an engine structural profile to hydragen.json via
  engine\tools\configure.py --config ... --profile ... (never elevates).

Track 2 (privileged OS tuning, strictly separated):
  Runs engine\tools\configure.py --check-env to inspect the host, builds a
  minimal idempotent remediation plan for ONLY the warnings detected on this
  host, and lets you apply via UAC ([A]), print manual commands ([M]), or
  skip ([S]).

.EXAMPLE
.\tuneup.ps1
.\tuneup.ps1 -Check
.\tuneup.ps1 -DryRun
.\tuneup.ps1 -Profile balanced -EngineOnly
.\tuneup.ps1 -PrintOsCommands
.\tuneup.ps1 -Yes -Config .\hydragen.json
#>
param(
  [string]$Config = "",
  [string]$Profile = "",
  [switch]$EngineOnly,
  [switch]$OsOnly,
  [string]$OsTuneup = "",
  [switch]$PrintOsCommands,
  [switch]$DryRun,
  [switch]$Yes,
  [switch]$Check,
  [switch]$NoServiceRestart,
  [switch]$ElevatedChild,
  [string]$TargetSid = ""
)

$ErrorActionPreference = "Stop"
$RepoDir = $PSScriptRoot
Set-Location $RepoDir

$ValidProfiles = @("high-precision", "precision", "balanced", "high-speed", "speed")
if ($Profile) {
  $ProfileNorm = $Profile.Trim().ToLowerInvariant()
  if ($ValidProfiles -notcontains $ProfileNorm) {
    Write-Host "tuneup.ps1: invalid -Profile '$Profile' (expected: high-precision|precision|balanced|high-speed|speed)" -ForegroundColor Red
    exit 2
  }
  $Profile = $ProfileNorm
}

$ValidOsModes = @("auto", "print", "skip")
if ($OsTuneup) {
  $OsTuneupNorm = $OsTuneup.Trim().ToLowerInvariant()
  if ($ValidOsModes -notcontains $OsTuneupNorm) {
    Write-Host "tuneup.ps1: invalid -OsTuneup '$OsTuneup' (expected: auto|print|skip)" -ForegroundColor Red
    exit 2
  }
  $OsTuneup = $OsTuneupNorm
}

if ($PrintOsCommands) {
  $OsOnly = $true
  $OsTuneup = "print"
}

if (-not $Config) { $Config = Join-Path $RepoDir "hydragen.json" }
if (-not [System.IO.Path]::IsPathRooted($Config)) { $Config = Join-Path $RepoDir $Config }

function Resolve-PythonCommand {
  $venvPy = Join-Path $RepoDir ".venv\Scripts\python.exe"
  if (Test-Path $venvPy) {
    return @{ Exe = $venvPy; Prefix = @() }
  }
  foreach ($cand in @("py", "python")) {
    $cmd = Get-Command $cand -ErrorAction SilentlyContinue
    if ($cmd) {
      if ($cand -eq "py") {
        return @{ Exe = $cmd.Source; Prefix = @("-3") }
      }
      return @{ Exe = $cmd.Source; Prefix = @() }
    }
  }
  return $null
}

function Test-IsInteractiveSession {
  return (([Environment]::UserInteractive -and -not [Console]::IsInputRedirected) -or ($env:HYDRAGEN_ASSUME_TTY -eq "1"))
}

function Test-IsElevated {
  $identity = [System.Security.Principal.WindowsIdentity]::GetCurrent()
  $principal = New-Object System.Security.Principal.WindowsPrincipal($identity)
  return $principal.IsInRole([System.Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Get-EngineConfigInfo {
  param([string]$CfgPath)
  $result = @{
    Exists = $false
    HasEngineCfg = $false
    TuningProfile = ""
  }
  if (-not (Test-Path $CfgPath)) { return $result }
  $result.Exists = $true
  try {
    $raw = Get-Content -Path $CfgPath -Raw -Encoding UTF8
    if (-not $raw) { return $result }
    $obj = $raw | ConvertFrom-Json
    if ($obj -and $obj.PSObject) {
      $propNames = @($obj.PSObject.Properties | ForEach-Object { $_.Name })
      if (($propNames -contains "args") -or ($propNames -contains "model_name")) {
        $result.HasEngineCfg = $true
      }
      if ($propNames -contains "tuning_profile") {
        $tp = $obj.tuning_profile
        if ($tp -is [string]) {
          $result.TuningProfile = $tp.Trim()
        }
      }
    }
  } catch {
    # Non-JSON or unreadable config; leave defaults.
  }
  return $result
}

function Invoke-DoctorReport {
  param($PyInfo, [string]$CfgPath)
  $cfgScript = Join-Path $RepoDir "engine\tools\configure.py"
  [string[]]$argsList = @()
  $argsList += $PyInfo.Prefix
  $argsList += @($cfgScript, "--check-env", "--config", $CfgPath)
  $prevEap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    $stdout = & $PyInfo.Exe @argsList 2>$null
    $rc = $LASTEXITCODE
  } finally {
    $ErrorActionPreference = $prevEap
  }
  if ($rc -ne 0 -or -not $stdout) {
    return $null
  }
  $text = ($stdout -join "`n").Trim()
  if (-not $text) { return $null }
  return ($text | ConvertFrom-Json)
}

function Invoke-ConfigureProfile {
  param(
    $PyInfo,
    [string]$CfgPath,
    [string]$ProfileName,
    [switch]$DryRunFlag
  )
  $cfgScript = Join-Path $RepoDir "engine\tools\configure.py"
  [string[]]$argsList = @()
  $argsList += $PyInfo.Prefix
  $argsList += @($cfgScript, "--config", $CfgPath, "--profile", $ProfileName)
  if ($DryRunFlag) { $argsList += "--dry-run" }

  $prevEap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    $allOut = & $PyInfo.Exe @argsList 2>&1
    $rc = $LASTEXITCODE
  } finally {
    $ErrorActionPreference = $prevEap
  }

  $stdoutLines = @()
  $stderrLines = @()
  foreach ($item in $allOut) {
    if ($item -is [System.Management.Automation.ErrorRecord]) {
      $stderrLines += $item.ToString()
    } else {
      $stdoutLines += [string]$item
    }
  }
  foreach ($line in $stdoutLines) {
    Write-Host $line
  }
  if ($rc -ne 0) {
    $errText = ($stderrLines -join "`n")
    if ($errText -match "unrecognized arguments:.*--profile") {
      $drySuffix = if ($DryRunFlag) { " --dry-run" } else { "" }
      Write-Host "tuneup.ps1: note: configure.py does not yet support --profile (planned command: configure.py --config `"$CfgPath`" --profile `"$ProfileName`"$drySuffix)."
      return $true
    }
    foreach ($line in $stderrLines) {
      Write-Host $line -ForegroundColor Red
    }
    return $false
  }
  foreach ($line in $stderrLines) {
    Write-Host $line
  }
  return $true
}

function Invoke-ServiceRestartOrNote {
  if ($NoServiceRestart) { return }
  if (Test-IsElevated) {
    $svc = Get-Service -Name "HydraGen" -ErrorAction SilentlyContinue
    if ($svc -and $svc.Status -eq "Running") {
      Write-Host "tuneup.ps1: restarting active HydraGen service..."
      Restart-Service -Name "HydraGen" -Force
      return
    }
  }
  Write-Host "tuneup.ps1: Restart HydraGen server/service to load the updated hydragen.json."
}

function Write-ManualCommandsBlock {
  param([string[]]$Commands)
  Write-Host ""
  Write-Host "# Run in an elevated PowerShell terminal:"
  foreach ($c in $Commands) {
    Write-Host $c
  }
}

$PyInfo = Resolve-PythonCommand
if (-not $PyInfo) {
  Write-Error "tuneup.ps1: Python not found; cannot run engine\tools\configure.py"
  exit 1
}

# =====================================================================
# Track 1: Engine Structural Profile (unprivileged user-space ONLY)
# =====================================================================
$ActiveProfile = ""
$EngineChanged = $false
$CfgInfo = Get-EngineConfigInfo -CfgPath $Config

if (-not $OsOnly -and -not $Check -and -not $PrintOsCommands -and -not $ElevatedChild) {
  if ($DryRun) {
    if ($Profile -and $CfgInfo.Exists) {
      Write-Host "tuneup.ps1: [Track 1 -DryRun] previewing engine structural profile '$Profile'..."
      [void](Invoke-ConfigureProfile -PyInfo $PyInfo -CfgPath $Config -ProfileName $Profile -DryRunFlag)
    }
  } else {
    if ($Profile -and $CfgInfo.Exists) {
      Write-Host "tuneup.ps1: [Track 1] applying engine structural profile '$Profile' (unprivileged)..."
      if (-not (Invoke-ConfigureProfile -PyInfo $PyInfo -CfgPath $Config -ProfileName $Profile)) {
        exit 1
      }
      $ActiveProfile = $Profile
      $EngineChanged = $true
    } elseif ((Test-IsInteractiveSession) -and -not $Yes -and $CfgInfo.Exists) {
      Write-Host "Engine Structural Profile (unprivileged, edits hydragen.json only):"
      Write-Host "  [1] High precision  (int8 KV, bf16 GDN, conservative VRAM reserve, manual runtime knobs)"
      Write-Host "  [2] Balanced        (default: k8v4 <20GB / int8 >=20GB, runtime auto-tuners ON)"
      Write-Host "  [3] High speed      (q4 KV, --spec 6, direct DMA when unlocked, runtime auto-tuners ON)"
      Write-Host "  [S] Skip engine profile changes"
      $engReply = Read-Host "Choose engine profile [1/2/3/S] (default: 2)"
      $chosenProfile = ""
      switch (($engReply | ForEach-Object { $_.Trim() })) {
        "1" { $chosenProfile = "high-precision" }
        ""  { $chosenProfile = "balanced" }
        "2" { $chosenProfile = "balanced" }
        "3" { $chosenProfile = "high-speed" }
        default { $chosenProfile = "" }
      }
      if ($chosenProfile) {
        Write-Host "tuneup.ps1: [Track 1] applying engine structural profile '$chosenProfile' (unprivileged)..."
        if (-not (Invoke-ConfigureProfile -PyInfo $PyInfo -CfgPath $Config -ProfileName $chosenProfile)) {
          exit 1
        }
        $ActiveProfile = $chosenProfile
        $EngineChanged = $true
      } else {
        Write-Host "tuneup.ps1: [Track 1] skipped engine profile changes."
      }
    } elseif ($Yes -and $CfgInfo.Exists -and $CfgInfo.HasEngineCfg) {
      $targetProfile = if ($CfgInfo.TuningProfile) { $CfgInfo.TuningProfile } else { "balanced" }
      Write-Host "tuneup.ps1: [Track 1] applying engine structural profile '$targetProfile' (unprivileged)..."
      if (-not (Invoke-ConfigureProfile -PyInfo $PyInfo -CfgPath $Config -ProfileName $targetProfile)) {
        exit 1
      }
      $ActiveProfile = $targetProfile
      $EngineChanged = $true
    }
  }

  if ($EngineOnly) {
    if ($EngineChanged -and -not $DryRun) {
      Invoke-ServiceRestartOrNote
    }
    exit 0
  }
}

# =====================================================================
# Track 2: Privileged OS Kernel & Privilege Tuning (strictly separated)
# =====================================================================
$Report = Invoke-DoctorReport -PyInfo $PyInfo -CfgPath $Config
if (-not $Report) {
  Write-Error "tuneup.ps1: configure.py --check-env returned no readable JSON report"
  exit 1
}

$Warnings = @()
if ($Report.warnings) { $Warnings = @($Report.warnings) }
$WarnIds = @($Warnings | ForEach-Object { [string]$_.id })

if ($Check) {
  if ($Warnings.Count -eq 0) {
    Write-Host "tuneup.ps1: host environment clean (0 warnings)."
    exit 0
  }
  Write-Host "tuneup.ps1: $($Warnings.Count) host environment warning(s) detected:"
  foreach ($w in $Warnings) {
    Write-Host "  - $($w.id): $($w.summary)"
  }
  exit 2
}

if ($Warnings.Count -eq 0) {
  Write-Host "tuneup.ps1: host environment clean (0 warnings); nothing to apply."
  if ($EngineChanged -and -not $DryRun) {
    Invoke-ServiceRestartOrNote
  }
  exit 0
}

$NeedPowerPlan = ($WarnIds -contains "windows_power_plan")
$NeedLockMem = ($WarnIds -contains "windows_lock_memory_privilege")
$NeedCommitNote = ($WarnIds -contains "windows_commit_headroom")

$CurSid = if ($TargetSid) { $TargetSid } else { [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value }

$Planned = @()
$ManualCmds = @()
if ($NeedPowerPlan) {
  $Planned += "powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c (High performance)"
  $ManualCmds += "powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"
}
if ($NeedLockMem) {
  $Planned += "secedit export/configure to grant SeLockMemoryPrivilege (Lock pages in memory) to user SID"
  $ManualCmds += ('$sid = "*' + $CurSid + '"; $d = Join-Path $env:TEMP ("hydragen-sec-" + [Guid]::NewGuid().ToString("N")); New-Item -ItemType Directory -Force -Path $d | Out-Null; $in = Join-Path $d "in.inf"; $out = Join-Path $d "out.inf"; $db = Join-Path $d "sec.sdb"; secedit /export /cfg $in /areas USER_RIGHTS | Out-Null; $lines = Get-Content $in; $found = $false; $res = foreach ($ln in $lines) { if ($ln -match "^\s*SeLockMemoryPrivilege\s*=\s*(.*)$") { $found = $true; $p = @($matches[1].Trim() -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ }); if ($p -notcontains $sid) { $p += $sid }; "SeLockMemoryPrivilege = " + ($p -join ",") } else { $ln } }; if (-not $found) { $res += "[Privilege Rights]"; $res += "SeLockMemoryPrivilege = $sid" }; [IO.File]::WriteAllLines($out, $res, [Text.Encoding]::Unicode); secedit /configure /db $db /cfg $out /areas USER_RIGHTS /quiet | Out-Null; Remove-Item -Recurse -Force $d -ErrorAction SilentlyContinue')
}

Write-Host "tuneup.ps1: detected $($Warnings.Count) warning(s):"
foreach ($w in $Warnings) {
  Write-Host "  - $($w.id): $($w.summary)"
}

if ($NeedCommitNote) {
  Write-Host ""
  Write-Host "tuneup.ps1: note on windows_commit_headroom (non-destructive):"
  Write-Host "  Increase the Windows paging file so commit limit >= RAM + host pin:"
  Write-Host "  Settings -> System -> About -> Advanced system settings -> Performance Settings -> Advanced -> Virtual memory -> Change."
}

if ($Planned.Count -eq 0) {
  Write-Host "tuneup.ps1: no automated elevated remediation actions needed."
  if ($EngineChanged -and -not $DryRun) {
    Invoke-ServiceRestartOrNote
  }
  exit 0
}

Write-Host ""
Write-Host "tuneup.ps1: planned remediation:"
foreach ($p in $Planned) {
  Write-Host "  * $p"
}

if ($DryRun) {
  Write-ManualCommandsBlock -Commands $ManualCmds
  Write-Host ""
  Write-Host "tuneup.ps1: -DryRun set; no elevation requested and no system settings modified."
  exit 0
}

if ($PrintOsCommands -or $OsTuneup -eq "print") {
  Write-ManualCommandsBlock -Commands $ManualCmds
  exit 0
}

if ($OsTuneup -eq "skip") {
  Write-Host "tuneup.ps1: skipped OS tuning (hydragen.json remains safely capability-gated)."
  if ($EngineChanged) {
    Invoke-ServiceRestartOrNote
  }
  exit 0
}

if ($OsTuneup -ne "auto" -and -not $ElevatedChild -and -not $Yes) {
  if (-not (Test-IsInteractiveSession)) {
    Write-Host "tuneup.ps1: non-interactive session without -Yes or -OsTuneup; exiting without changes."
    Write-Host "tuneup.ps1: tip: run .\tuneup.ps1 -OsTuneup auto to apply or .\tuneup.ps1 -PrintOsCommands to preview elevated PowerShell commands."
    exit 0
  }
  Write-Host ""
  Write-Host "OS Kernel & Privilege Tuning (requires root/Administrator):"
  Write-Host "  [A] Apply automatically now (prompts for sudo / Administrator UAC)"
  Write-Host "  [M] Show manual commands to run yourself (no elevation)"
  Write-Host "  [S] Skip OS tuning for now"
  $reply = Read-Host "Choose OS tuning action [A/M/S] (default: A)"
  $replyTrim = if ($reply) { $reply.Trim() } else { "" }
  if ($replyTrim -match '^[Mm]$') {
    Write-ManualCommandsBlock -Commands $ManualCmds
    exit 0
  }
  if ($replyTrim -and ($replyTrim -notmatch '^[Aa]$')) {
    Write-Host "tuneup.ps1: skipped OS tuning (hydragen.json remains safely capability-gated)."
    if ($EngineChanged) {
      Invoke-ServiceRestartOrNote
    }
    exit 0
  }
}

if (-not (Test-IsElevated)) {
  if ($ElevatedChild) {
    Write-Error "tuneup.ps1: elevated child is not running with Administrator privileges."
    exit 1
  }
  $argList = @(
    "-NoProfile",
    "-ExecutionPolicy", "Bypass",
    "-File", "`"$PSCommandPath`"",
    "-OsOnly",
    "-OsTuneup", "auto",
    "-ElevatedChild",
    "-Yes",
    "-TargetSid", "`"$CurSid`"",
    "-Config", "`"$Config`""
  )
  if ($NoServiceRestart) { $argList += "-NoServiceRestart" }
  Write-Host "tuneup.ps1: requesting UAC elevation to apply host tuning..."
  $proc = Start-Process -FilePath "powershell.exe" -Verb RunAs -ArgumentList $argList -Wait -PassThru
  if ($proc.ExitCode -ne 0) {
    Write-Error "tuneup.ps1: elevated remediation exited with code $($proc.ExitCode)"
    exit $proc.ExitCode
  }

  # Post-OS-apply capability refresh (unprivileged parent process ONLY).
  $refreshProfile = $ActiveProfile
  if (-not $refreshProfile) {
    $latestCfg = Get-EngineConfigInfo -CfgPath $Config
    $refreshProfile = $latestCfg.TuningProfile
  }
  if ($refreshProfile -and (Test-Path $Config)) {
    Write-Host "tuneup.ps1: refreshing engine profile '$refreshProfile' in user-space..."
    [void](Invoke-ConfigureProfile -PyInfo $PyInfo -CfgPath $Config -ProfileName $refreshProfile)
  }

  Write-Host ""
  Write-Host "tuneup.ps1: post-tuneup check:"
  [void](Invoke-DoctorReport -PyInfo $PyInfo -CfgPath $Config)
  exit 0
}

if ($NeedPowerPlan) {
  Write-Host "tuneup.ps1: setting active Windows power plan to High performance..."
  & powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c
  if ($LASTEXITCODE -ne 0) {
    Write-Warning "tuneup.ps1: powercfg /setactive exited with code $LASTEXITCODE"
  }
}

if ($NeedLockMem) {
  Write-Host "tuneup.ps1: granting SeLockMemoryPrivilege to SID $CurSid ..."
  $tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("hydragen-tuneup-" + [Guid]::NewGuid().ToString("N"))
  New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null
  $cfgIn = Join-Path $tmpDir "sec-export.inf"
  $cfgOut = Join-Path $tmpDir "sec-apply.inf"
  $secDb = Join-Path $tmpDir "sec.sdb"
  try {
    & secedit /export /cfg $cfgIn /areas USER_RIGHTS | Out-Null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $cfgIn)) {
      Write-Warning "tuneup.ps1: secedit /export failed (exit code $LASTEXITCODE)"
    } else {
      $lines = Get-Content -Path $cfgIn
      $sidToken = "*$CurSid"
      $foundLine = $false
      $updated = New-Object System.Collections.Generic.List[string]
      foreach ($line in $lines) {
        if ($line -match '^\s*SeLockMemoryPrivilege\s*=\s*(.*)$') {
          $foundLine = $true
          $existing = $matches[1].Trim()
          $parts = @()
          if ($existing) {
            $parts = @($existing -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
          }
          if ($parts -notcontains $sidToken) {
            $parts += $sidToken
          }
          $updated.Add("SeLockMemoryPrivilege = " + ($parts -join ","))
        } else {
          $updated.Add($line)
        }
      }
      if (-not $foundLine) {
        $inserted = $false
        $withPriv = New-Object System.Collections.Generic.List[string]
        foreach ($line in $updated) {
          $withPriv.Add($line)
          if ((-not $inserted) -and ($line -match '^\s*\[Privilege Rights\]\s*$')) {
            $withPriv.Add("SeLockMemoryPrivilege = $sidToken")
            $inserted = $true
          }
        }
        if (-not $inserted) {
          $withPriv.Add("[Privilege Rights]")
          $withPriv.Add("SeLockMemoryPrivilege = $sidToken")
        }
        $updated = $withPriv
      }
      [System.IO.File]::WriteAllLines($cfgOut, $updated, [System.Text.Encoding]::Unicode)
      & secedit /configure /db $secDb /cfg $cfgOut /areas USER_RIGHTS /quiet | Out-Null
      if ($LASTEXITCODE -ne 0) {
        Write-Warning "tuneup.ps1: secedit /configure exited with code $LASTEXITCODE"
      } else {
        Write-Host "tuneup.ps1: SeLockMemoryPrivilege granted (sign out and back in for the new token to take effect)."
      }
    }
  } finally {
    if (Test-Path $tmpDir) {
      Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
    }
  }
}

if (-not $NoServiceRestart) {
  $svc = Get-Service -Name "HydraGen" -ErrorAction SilentlyContinue
  if ($svc -and $svc.Status -eq "Running") {
    Write-Host "tuneup.ps1: restarting active HydraGen service..."
    Restart-Service -Name "HydraGen" -Force
  }
}

if (-not $ElevatedChild) {
  Write-Host ""
  Write-Host "tuneup.ps1: post-tuneup check:"
  [void](Invoke-DoctorReport -PyInfo $PyInfo -CfgPath $Config)
}
