<#
.SYNOPSIS
HydraGen idempotent host tuneup helper (Windows 10/11).

.DESCRIPTION
Runs engine\tools\configure.py --check-env to inspect the host, builds a
minimal idempotent remediation plan for ONLY the warnings detected on this
host, and applies them after confirmation (or immediately with -Yes).

.EXAMPLE
.\tuneup.ps1
.\tuneup.ps1 -Check
.\tuneup.ps1 -DryRun
.\tuneup.ps1 -Yes -Config .\hydragen.json
#>
param(
  [string]$Config = "",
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

function Test-IsElevated {
  $identity = [System.Security.Principal.WindowsIdentity]::GetCurrent()
  $principal = New-Object System.Security.Principal.WindowsPrincipal($identity)
  return $principal.IsInRole([System.Security.Principal.WindowsBuiltInRole]::Administrator)
}

$PyInfo = Resolve-PythonCommand
if (-not $PyInfo) {
  Write-Error "tuneup.ps1: Python not found; cannot run engine\tools\configure.py"
  exit 1
}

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
  exit 0
}

$NeedPowerPlan = ($WarnIds -contains "windows_power_plan")
$NeedLockMem = ($WarnIds -contains "windows_lock_memory_privilege")
$NeedCommitNote = ($WarnIds -contains "windows_commit_headroom")

$Planned = @()
if ($NeedPowerPlan) {
  $Planned += "powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c (High performance)"
}
if ($NeedLockMem) {
  $Planned += "secedit export/configure to grant SeLockMemoryPrivilege (Lock pages in memory) to user SID"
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
  exit 0
}

Write-Host ""
Write-Host "tuneup.ps1: planned remediation:"
foreach ($p in $Planned) {
  Write-Host "  * $p"
}

if ($DryRun) {
  Write-Host ""
  Write-Host "tuneup.ps1: -DryRun set; no elevation requested and no system settings modified."
  exit 0
}

if (-not $ElevatedChild -and -not $Yes) {
  $isInteractive = (([Environment]::UserInteractive -and -not [Console]::IsInputRedirected) -or ($env:HYDRAGEN_ASSUME_TTY -eq "1"))
  if (-not $isInteractive) {
    Write-Host "tuneup.ps1: non-interactive session without -Yes; tip: run .\tuneup.ps1 -Yes to apply."
    exit 0
  }
  $reply = Read-Host "Apply these host tuning changes now? [Y/n]"
  if ($reply -and ($reply.Trim() -notmatch '^(y|yes)$')) {
    Write-Host "tuneup.ps1: aborted by user; no changes applied."
    exit 0
  }
}

$CurSid = if ($TargetSid) { $TargetSid } else { [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value }

if (-not (Test-IsElevated)) {
  if ($ElevatedChild) {
    Write-Error "tuneup.ps1: elevated child is not running with Administrator privileges."
    exit 1
  }
  $argList = @(
    "-NoProfile",
    "-ExecutionPolicy", "Bypass",
    "-File", "`"$PSCommandPath`"",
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
