# Build the Windows setup program for simpipe:
#
#   dist\simpipe-<version>-windows-x86_64-setup.exe
#
# It installs the same folder as the zip (build-zip.ps1): simpipe.exe,
# simpipe-ui.exe, the examples, the completion script, the icon and the
# license notices. By default it installs for the current user, without
# administrator rights, into %LOCALAPPDATA%\Programs\simpipe, adds that
# folder to the user PATH and adds simpipe to the Start menu; see simpipe.iss
# for the command-line options (all users, folder, tasks, silent install).
#
# Usage (PowerShell 7 or Windows PowerShell 5.1, from anywhere in the checkout):
#   pwsh packaging/windows/build-setup.ps1              # builds the zip folder first if needed
#   pwsh packaging/windows/build-setup.ps1 -NoBuild     # package binaries that are already built
#   pwsh packaging/windows/build-setup.ps1 -SetupVersion 0.1.99 -Out dist/test-setup.exe
#
# Needs: what build-zip.ps1 needs, and Inno Setup 6.3 or newer (ISCC.exe).
# GitHub's Windows runners have it; elsewhere the script installs it with
# Chocolatey when it is missing (or get it from https://jrsoftware.org).
# -Iscc or SIMPIPE_ISCC points to a particular ISCC.exe. Code signing: see
# sign.ps1.
param(
    [string]$Target = "",        # cargo --target triple; empty: the host
    [switch]$NoBuild,            # package binaries that are already built
    [string]$SetupVersion = "",  # the version inside the setup program; default: the crate version
    [string]$Out = "",           # output file; default: dist\simpipe-<version>-windows-x86_64-setup.exe
    [string]$Iscc = ""           # the Inno Setup compiler; default: found or installed
)
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

# Any error stops the build with its line and the call stack.
trap {
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host $_.InvocationInfo.PositionMessage
    Write-Host "Call stack:"
    Write-Host $_.ScriptStackTrace
    exit 1
}

$Root = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
Set-Location $Root
$Version = (Select-String -Path Cargo.toml -Pattern '^version = "(.*)"' | Select-Object -First 1).Matches[0].Groups[1].Value
$TargetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $Root "target" }
$Name = "simpipe-$Version-windows-x86_64"
$Stage = Join-Path (Join-Path $TargetDir "package-windows") $Name
$SetupWork = Join-Path $TargetDir "package-setup"
$OnWindows = ($PSVersionTable.PSEdition -eq "Desktop") -or (Get-Variable IsWindows -ValueOnly -ErrorAction SilentlyContinue)

function Invoke-Native {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe $($Arguments -join ' ') failed with exit code $LASTEXITCODE" }
}

# The version: the crate's, or another for testing upgrades. The file
# version needs the numeric part only (0.1.7-rc.1 -> 0.1.7).
if (-not $SetupVersion) { $SetupVersion = $Version }
if ($SetupVersion -notmatch '^(\d+)\.(\d+)\.(\d+)([-+][0-9A-Za-z.+-]+)?$') { throw "not a release version: $SetupVersion" }
$NumericVersion = "{0}.{1}.{2}" -f $Matches[1], $Matches[2], $Matches[3]
if (-not $Out) { $Out = Join-Path $Root "dist/simpipe-$SetupVersion-windows-x86_64-setup.exe" }
$Out = [IO.Path]::GetFullPath($Out)
if ([IO.Path]::GetExtension($Out) -ne ".exe") { throw "the output file must end in .exe: $Out" }
$OutDir = [IO.Path]::GetDirectoryName($Out)
$OutBase = [IO.Path]::GetFileNameWithoutExtension($Out)

# The release folder, shared with the zip.
if (-not (Test-Path (Join-Path $Stage "simpipe.exe"))) {
    Write-Host "the release folder is missing: building it with build-zip.ps1"
    $zipArgs = @{}
    if ($Target) { $zipArgs.Target = $Target }
    if ($NoBuild) { $zipArgs.NoBuild = $true }
    $global:LASTEXITCODE = 0
    & (Join-Path $PSScriptRoot "build-zip.ps1") @zipArgs
    if ($LASTEXITCODE -ne 0) { throw "build-zip.ps1 failed with exit code $LASTEXITCODE" }
    Set-Location $Root
}
foreach ($f in "simpipe.exe", "simpipe-ui.exe", "simpipe.ico", "LICENSE.txt", "THIRD-PARTY-LICENSES.txt") {
    if (-not (Test-Path (Join-Path $Stage $f))) { throw "the release folder $Stage has no $f" }
}
if (-not (Test-Path (Join-Path $Stage "examples/bin"))) { throw "the release folder $Stage has no examples" }

# The Inno Setup compiler: given, on PATH, in its usual folders, or installed.
function Find-Iscc {
    if ($Iscc) { return $Iscc }
    if ($env:SIMPIPE_ISCC) { return $env:SIMPIPE_ISCC }
    foreach ($name in "ISCC.exe", "iscc") {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($cmd) { return $cmd.Source }
    }
    $bases = @(${env:ProgramFiles(x86)}, $env:ProgramFiles)
    if ($env:LOCALAPPDATA) { $bases += Join-Path $env:LOCALAPPDATA "Programs" }
    $candidates = @()
    foreach ($base in $bases) {
        if ($base) { $candidates += Join-Path (Join-Path $base "Inno Setup 6") "ISCC.exe" }
    }
    if ($OnWindows) {
        foreach ($key in "HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup 6_is1",
            "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup 6_is1",
            "HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup 6_is1") {
            $entry = Get-ItemProperty -Path $key -Name InstallLocation -ErrorAction SilentlyContinue
            if ($entry -and $entry.InstallLocation) { $candidates += Join-Path $entry.InstallLocation "ISCC.exe" }
        }
    }
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }
    return $null
}
$compiler = Find-Iscc
if (-not $compiler) {
    if ($OnWindows -and (Get-Command choco -ErrorAction SilentlyContinue)) {
        Write-Host "Inno Setup was not found: installing it with Chocolatey"
        Invoke-Native choco @("install", "innosetup", "-y", "--no-progress")
        $compiler = Find-Iscc
    }
    if (-not $compiler) {
        throw "the Inno Setup compiler (ISCC.exe) was not found; install Inno Setup 6.3 or newer from https://jrsoftware.org/isdl.php, or pass -Iscc"
    }
}
Write-Host "Inno Setup compiler: $compiler"

# The wizard artwork, the license page and the license notices: the zip's,
# with Inno Setup's notice added, since the setup program and the
# uninstaller it leaves in the folder are built from Inno Setup.
if (Test-Path $SetupWork) { Remove-Item -Recurse -Force $SetupWork }
$assets = Join-Path $SetupWork "assets"
New-Item -ItemType Directory -Force -Path $assets, $OutDir | Out-Null
$python = if (Get-Command python3 -ErrorAction SilentlyContinue) { "python3" } else { "python" }
Invoke-Native $python @((Join-Path $PSScriptRoot "make-setup-assets.py"), $assets)

$notices = Join-Path $SetupWork "THIRD-PARTY-LICENSES.txt"
$innoLicense = [IO.File]::ReadAllText((Join-Path $PSScriptRoot "inno-setup-license.txt")).Replace("`r`n", "`n").Trim()
$section = @(
    "",
    "The setup program",
    "-----------------",
    "",
    "The Windows setup program (simpipe-$SetupVersion-windows-x86_64-setup.exe) and",
    "the uninstaller it places in the installation folder (unins000.exe) are built",
    "with Inno Setup (https://jrsoftware.org/isinfo.php), which is distributed",
    "under the following license.",
    "",
    ("=" * 78),
    "Inno Setup",
    ("=" * 78),
    "",
    $innoLicense,
    ""
) -join "`n"
$base = [IO.File]::ReadAllText((Join-Path $Stage "THIRD-PARTY-LICENSES.txt")).Replace("`r`n", "`n").TrimEnd("`n")
[IO.File]::WriteAllText($notices, ($base + "`n" + $section).Replace("`n", "`r`n"), (New-Object Text.UTF8Encoding($false)))

# The compiler's options. Paths never end in a backslash, which would
# escape the closing quote on the command line.
$isccArgs = @(
    "/DAppVersion=$SetupVersion",
    "/DNumericVersion=$NumericVersion",
    "/DStageDir=$($Stage.TrimEnd('\', '/'))",
    "/DAssetsDir=$($assets.TrimEnd('\', '/'))",
    "/DThirdPartyFile=$notices",
    "/O$($OutDir.TrimEnd('\', '/'))",
    "/F$OutBase"
)

# Signing: Inno Setup signs the setup program and its uninstaller through
# sign.ps1, when a certificate or a signing command is configured.
. (Join-Path $PSScriptRoot "sign.ps1")
if (Test-SimpipeSigning) {
    $signScript = Join-Path $PSScriptRoot "sign.ps1"
    $isccArgs += "/DSignTool=simpipesign"
    $isccArgs += "/Ssimpipesign=powershell.exe -NoProfile -ExecutionPolicy Bypass -File `$q$signScript`$q `$f"
    Write-Host "signing is on: the setup program and its uninstaller are signed"
}

Write-Host "simpipe $SetupVersion (windows x86_64): building the setup program"
if (Test-Path $Out) { Remove-Item -Force $Out }
Invoke-Native $compiler ($isccArgs + @((Join-Path $PSScriptRoot "simpipe.iss")))
if (-not (Test-Path $Out)) { throw "the compiler did not write $Out" }

Write-Host "built:"
Get-Item $Out | ForEach-Object { "  {0:N1} MB  {1}" -f ($_.Length / 1MB), $_.FullName }
"  SHA-256 {0}" -f (Get-FileHash -Algorithm SHA256 $Out).Hash
