# Build the Windows package for simpipe:
#
#   dist\simpipe-<version>-windows-x86_64.zip
#
# It unpacks into one folder with simpipe.exe (the CLI), simpipe-ui.exe (the
# desktop app), the bundled benchmarks and examples, the PowerShell
# completion script, the icon, README, LICENSE, CHANGELOG and the license
# notices of the Rust crates the programs are built from. scripts/install.ps1
# installs it into %LOCALAPPDATA%\simpipe; build-setup.ps1 packs the same
# folder into the setup program.
#
# Usage (PowerShell 7, from anywhere in the checkout):
#   pwsh packaging/windows/build-zip.ps1
#   pwsh packaging/windows/build-zip.ps1 -Target x86_64-pc-windows-gnu -NoBuild
# Needs: Rust (MSVC toolchain), git, Python 3.
param(
    [string]$Target = "",   # cargo --target triple; empty: the host
    [switch]$NoBuild        # package binaries that are already built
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
$Release = if ($Target) { Join-Path $TargetDir "$Target/release" } else { Join-Path $TargetDir "release" }
$Name = "simpipe-$Version-windows-x86_64"
$Work = Join-Path $TargetDir "package-windows"
$Stage = Join-Path $Work $Name
$Out = Join-Path $Root "dist"
$OnWindows = ($PSVersionTable.PSEdition -eq "Desktop") -or $IsWindows

function Invoke-Native {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe $($Arguments -join ' ') failed with exit code $LASTEXITCODE" }
}

Write-Host "simpipe $Version (windows x86_64): building"
if (-not $NoBuild) {
    $cargoArgs = @("build", "--release", "--locked", "-p", "simpipe-cli", "-p", "simpipe-ui")
    if ($Target) { $cargoArgs += @("--target", $Target) }
    Invoke-Native cargo $cargoArgs
}

if (Test-Path $Work) { Remove-Item -Recurse -Force $Work }
New-Item -ItemType Directory -Force -Path $Stage, $Out | Out-Null
foreach ($b in "simpipe.exe", "simpipe-ui.exe") {
    Copy-Item (Join-Path $Release $b) (Join-Path $Stage $b)
}
# Signed only when a certificate is configured (see sign.ps1); the setup
# program built from this folder by build-setup.ps1 then carries the signed
# programs.
. (Join-Path $PSScriptRoot "sign.ps1")
Invoke-SimpipeSign @((Join-Path $Stage "simpipe.exe"), (Join-Path $Stage "simpipe-ui.exe"))

# The examples (bundled benchmarks, assembly, kernels, configs) as committed.
$examplesZip = Join-Path $Work "examples.zip"
Invoke-Native git @("archive", "--format=zip", "-o", $examplesZip, "HEAD", "examples")
Expand-Archive -Path $examplesZip -DestinationPath $Stage
Remove-Item $examplesZip

# Completion script, from the binary just built (when it runs here).
$exe = Join-Path $Stage "simpipe.exe"
if ($OnWindows) {
    $completion = & $exe completions powershell
    if ($LASTEXITCODE -ne 0 -or -not $completion) { throw "simpipe completions powershell failed" }
    Set-Content -Path (Join-Path $Stage "_simpipe.ps1") -Value $completion -Encoding utf8
} else {
    Write-Warning "not on Windows: the PowerShell completion script is left out"
}

# License notices of the Rust crates in the two programs.
$python = if (Get-Command python3 -ErrorAction SilentlyContinue) { "python3" } else { "python" }
$licenseTarget = if ($Target) { $Target } else { "x86_64-pc-windows-msvc" }
Invoke-Native $python @("scripts/third_party_licenses.py", "-p", "simpipe-cli", "-p", "simpipe-ui",
    "--target", $licenseTarget, "--examples", "examples\", "-o", (Join-Path $Stage "THIRD-PARTY-LICENSES.txt"))

Copy-Item README.md, CHANGELOG.md $Stage
Copy-Item LICENSE (Join-Path $Stage "LICENSE.txt")
Copy-Item packaging/assets/simpipe.ico $Stage

$zip = Join-Path $Out "$Name.zip"
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path $Stage -DestinationPath $zip -CompressionLevel Optimal

if ($OnWindows) {
    Write-Host "smoke test"
    Invoke-Native $exe @("--version")
    Invoke-Native $exe @("run", "coremark", "-q")
}
Write-Host "built:"
Get-Item $zip | ForEach-Object { "  {0:N1} MB  {1}" -f ($_.Length / 1MB), $_.FullName }
