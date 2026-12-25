# Build the Windows installer for simpipe:
#
#   dist\simpipe-<version>-windows-x86_64.msi
#
# It installs the same folder as the zip (build-zip.ps1): simpipe.exe,
# simpipe-ui.exe, the examples, the completion script, the icon and the
# license notices. By default it installs for the current user, without
# administrator rights, into %LOCALAPPDATA%\Programs\simpipe, adds that
# folder to the user PATH and adds simpipe to the Start menu; see simpipe.wxs
# for the msiexec properties (per-machine install, desktop shortcut, ...).
#
# Usage (PowerShell 7, from anywhere in the checkout):
#   pwsh packaging/windows/build-msi.ps1                # builds the zip folder first if needed
#   pwsh packaging/windows/build-msi.ps1 -NoBuild       # package binaries that are already built
#   pwsh packaging/windows/build-msi.ps1 -MsiVersion 0.1.99 -Out dist/test.msi
#
# Needs: what build-zip.ps1 needs, and the .NET SDK 6 or newer (for the
# WiX Toolset, which this script installs as a .NET tool when it is missing).
# Building an .msi needs Windows. Code signing: see sign.ps1.
param(
    [string]$Target = "",       # cargo --target triple; empty: the host
    [switch]$NoBuild,           # package binaries that are already built
    [string]$MsiVersion = "",   # the version inside the .msi; default: the crate version
    [string]$Out = "",          # output file; default: dist\simpipe-<version>-windows-x86_64.msi
    [switch]$SkipValidation     # skip the ICE checks of the finished .msi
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

# The WiX Toolset release the installer is built and tested with.
$WixVersion = "6.0.2"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
Set-Location $Root
$Version = (Select-String -Path Cargo.toml -Pattern '^version = "(.*)"' | Select-Object -First 1).Matches[0].Groups[1].Value
$TargetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $Root "target" }
$Name = "simpipe-$Version-windows-x86_64"
$Work = Join-Path $TargetDir "package-windows"
$Stage = Join-Path $Work $Name
$MsiWork = Join-Path $TargetDir "package-msi"
if (-not $Out) { $Out = Join-Path $Root "dist/$Name.msi" }
$Out = [IO.Path]::GetFullPath($Out)

function Invoke-Native {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe $($Arguments -join ' ') failed with exit code $LASTEXITCODE" }
}

# Windows Installer versions are numeric (major.minor.build, each part at
# most 255.255.65535): drop a pre-release or build suffix such as -rc.1.
if (-not $MsiVersion) { $MsiVersion = ($Version -split "[-+]")[0] }
if ($MsiVersion -notmatch '^\d+\.\d+\.\d+$') { throw "not a Windows Installer version: $MsiVersion" }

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

# The WiX Toolset, as a .NET tool, with the dialog and utility extensions.
$toolDir = Join-Path $HOME ".dotnet/tools"
if (($env:PATH -split [IO.Path]::PathSeparator) -notcontains $toolDir) {
    $env:PATH = "$toolDir$([IO.Path]::PathSeparator)$env:PATH"
}
$haveWix = $null
if (Get-Command wix -ErrorAction SilentlyContinue) { $haveWix = (& wix --version 2>$null | Select-Object -First 1) }
if (-not $haveWix -or -not $haveWix.StartsWith($WixVersion)) {
    if (-not (Get-Command dotnet -ErrorAction SilentlyContinue)) {
        throw "the WiX Toolset needs the .NET SDK (https://dot.net); then run this script again"
    }
    Write-Host "installing the WiX Toolset $WixVersion"
    if ($haveWix) { Invoke-Native dotnet @("tool", "uninstall", "--global", "wix") }
    Invoke-Native dotnet @("tool", "install", "--global", "wix", "--version", $WixVersion)
}
Invoke-Native wix @("extension", "add", "-g", "WixToolset.UI.wixext/$WixVersion", "WixToolset.Util.wixext/$WixVersion")

# The dialog artwork and the license text.
if (Test-Path $MsiWork) { Remove-Item -Recurse -Force $MsiWork }
New-Item -ItemType Directory -Force -Path $MsiWork, (Split-Path $Out) | Out-Null
$assets = Join-Path $MsiWork "assets"
$python = if (Get-Command python3 -ErrorAction SilentlyContinue) { "python3" } else { "python" }
Invoke-Native $python @((Join-Path $PSScriptRoot "make-msi-assets.py"), $assets)

Write-Host "simpipe $Version (msi $MsiVersion, windows x86_64): building the installer"
if (Test-Path $Out) { Remove-Item $Out }
Invoke-Native wix @("build", "-arch", "x64",
    "-ext", "WixToolset.UI.wixext/$WixVersion", "-ext", "WixToolset.Util.wixext/$WixVersion",
    "-d", "Version=$MsiVersion", "-d", "StageDir=$Stage", "-d", "AssetsDir=$assets",
    "-intermediatefolder", (Join-Path $MsiWork "obj"),
    (Join-Path $PSScriptRoot "simpipe.wxs"), "-o", $Out)

# The Windows Installer consistency checks (ICEs). A dual-purpose package
# (per-user by default, per-machine with ALLUSERS=1) keeps its shortcuts'
# key paths in HKMU, which ICE38, ICE43 and ICE57 cannot follow: they assume
# a per-user package must use HKCU. Every other ICE error fails the build.
if (-not $SkipValidation) {
    Write-Host "validating"
    Invoke-Native wix @("msi", "validate", "-sice", "ICE38", "-sice", "ICE43", "-sice", "ICE57",
        "-intermediateFolder", (Join-Path $MsiWork "validate"), $Out)
}

. (Join-Path $PSScriptRoot "sign.ps1")
Invoke-SimpipeSign @($Out) "simpipe $Version installer"

# The .wixpdb is only for debugging the build.
Remove-Item -Force -ErrorAction SilentlyContinue ([IO.Path]::ChangeExtension($Out, ".wixpdb"))
Write-Host "built:"
Get-Item $Out | ForEach-Object { "  {0:N1} MB  {1}" -f ($_.Length / 1MB), $_.FullName }
