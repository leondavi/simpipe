# Install, check and uninstall the Windows installer, silently. The Packages
# workflow runs it on a fresh Windows machine; on your own machine it installs
# and removes simpipe several times, so run it where simpipe is not installed.
#
#   pwsh packaging/windows/test-msi.ps1 -Msi dist\simpipe-0.1.6-windows-x86_64.msi `
#        -UpgradeMsi target\package-msi-test\simpipe-upgrade.msi
#
# -UpgradeMsi is the same installer built with a higher version
# (build-msi.ps1 -MsiVersion ...): it checks that a newer installer replaces
# the older one and keeps its options, and that an older one is refused.
# -PerMachine also checks the all-users install (needs an elevated prompt).
param(
    [Parameter(Mandatory = $true)][string]$Msi,
    [string]$UpgradeMsi = "",
    [switch]$PerMachine
)
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

# Any error stops the test with its line and the call stack.
trap {
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host $_.InvocationInfo.PositionMessage
    Write-Host "Call stack:"
    Write-Host $_.ScriptStackTrace
    exit 1
}

$Msi = (Resolve-Path $Msi).Path
if ($UpgradeMsi) { $UpgradeMsi = (Resolve-Path $UpgradeMsi).Path }
$Logs = Join-Path ([IO.Path]::GetTempPath()) "simpipe-msi-logs"
New-Item -ItemType Directory -Force -Path $Logs | Out-Null
$script:step = 0

function Ok([string]$Message) { Write-Host "  ok: $Message" }
function Fail([string]$Message) { throw "FAILED: $Message" }

# msiexec, silently, with a verbose log that is printed when it fails.
function Invoke-Msiexec {
    param([string[]]$Arguments, [int[]]$Expect = @(0, 3010))
    $script:step++
    $log = Join-Path $Logs ("{0:D2}.log" -f $script:step)
    $all = $Arguments + @("/qn", "/norestart", "/l*v", "`"$log`"")
    Write-Host "msiexec $($all -join ' ')"
    $p = Start-Process -FilePath msiexec.exe -ArgumentList $all -Wait -PassThru
    if ($Expect -notcontains $p.ExitCode) {
        if (Test-Path $log) { Get-Content $log | Select-Object -Last 80 | ForEach-Object { Write-Host "    $_" } }
        Fail "msiexec exited with $($p.ExitCode), expected $($Expect -join ' or ') (log: $log)"
    }
    return $p.ExitCode
}

function Get-PathEntries([string]$Scope) {
    $value = [Environment]::GetEnvironmentVariable("Path", $Scope)
    return @(if ($value) { $value -split ";" | Where-Object { $_ } | ForEach-Object { $_.TrimEnd("\") } })
}

# The Windows Installer API, late bound (works in Windows PowerShell 5.1 and 7).
# Returning a collection from a function unrolls it (an empty one becomes
# $null), so the StringList of RelatedProducts is fetched without Invoke-Com.
$Installer = New-Object -ComObject WindowsInstaller.Installer
function Invoke-Com($Object, [string]$Name, [string]$Kind, [object[]]$Arguments) {
    if ($null -eq $Object) { throw "Windows Installer API: $Name called on nothing" }
    return $Object.GetType().InvokeMember($Name, $Kind, $null, $Object, $Arguments)
}

function Get-MsiProperty([string]$Path, [string]$Property) {
    $db = Invoke-Com $Installer "OpenDatabase" "InvokeMethod" @($Path, 0)
    $view = Invoke-Com $db "OpenView" "InvokeMethod" @("SELECT Value FROM Property WHERE Property = '$Property'")
    Invoke-Com $view "Execute" "InvokeMethod" $null | Out-Null
    $record = Invoke-Com $view "Fetch" "InvokeMethod" $null
    if ($null -eq $record) { Fail "$Path has no property $Property" }
    $value = Invoke-Com $record "StringData" "GetProperty" @(1)
    Invoke-Com $view "Close" "InvokeMethod" $null | Out-Null
    return $value
}

# The installed products of this UpgradeCode, as Add/Remove Programs lists
# them, with their registration details.
function Get-ArpEntries {
    $list = $Installer.GetType().InvokeMember("RelatedProducts", "GetProperty", $null, $Installer, @($UpgradeCode))
    if ($null -eq $list) { Fail "the Windows Installer API returned no product list" }
    $count = [int](Invoke-Com $list "Count" "GetProperty" $null)
    $codes = @(for ($i = 0; $i -lt $count; $i++) { Invoke-Com $list "Item" "GetProperty" @($i) })
    return @(foreach ($code in $codes) {
        $info = @{ ProductCode = $code }
        foreach ($p in "ProductName", "VersionString", "Publisher", "InstallLocation", "HelpLink", "URLInfoAbout", "ProductIcon") {
            try { $info[$p] = Invoke-Com $Installer "ProductInfo" "GetProperty" @($code, $p) } catch { $info[$p] = "" }
        }
        [pscustomobject]$info
    })
}

function Get-ShortcutTarget([string]$Lnk) {
    $shell = New-Object -ComObject WScript.Shell
    return $shell.CreateShortcut($Lnk).TargetPath
}

# Everything an install should leave behind.
function Test-Installed {
    param([string]$Dir, [string]$Scope, [string]$Version, [bool]$Desktop)
    $Dir = $Dir.TrimEnd("\")
    foreach ($f in "simpipe.exe", "simpipe-ui.exe", "simpipe.ico", "LICENSE.txt", "THIRD-PARTY-LICENSES.txt",
        "README.md", "_simpipe.ps1", "examples\bin\riscv\coremark", "examples\third_party\README.md") {
        if (-not (Test-Path (Join-Path $Dir $f))) { Fail "missing $Dir\$f" }
    }
    Ok "files in $Dir"

    $entries = @(Get-PathEntries $Scope)
    $count = @($entries | Where-Object { $_ -eq $Dir }).Count
    if ($count -ne 1) { Fail "$Dir is $count times on the $Scope PATH: $($entries -join ';')" }
    Ok "$Dir is on the $Scope PATH"

    $programs = [Environment]::GetFolderPath($(if ($Scope -eq "Machine") { "CommonPrograms" } else { "Programs" }))
    $lnk = Join-Path $programs "simpipe.lnk"
    if (-not (Test-Path $lnk)) { Fail "no Start menu shortcut $lnk" }
    $target = Get-ShortcutTarget $lnk
    if ($target -ne (Join-Path $Dir "simpipe-ui.exe")) { Fail "the Start menu shortcut points to $target" }
    Ok "Start menu shortcut $lnk"

    $desktopLnk = Join-Path ([Environment]::GetFolderPath($(if ($Scope -eq "Machine") { "CommonDesktopDirectory" } else { "Desktop" }))) "simpipe.lnk"
    if ($Desktop -and -not (Test-Path $desktopLnk)) { Fail "no desktop shortcut $desktopLnk" }
    if (-not $Desktop -and (Test-Path $desktopLnk)) { Fail "an unrequested desktop shortcut $desktopLnk" }
    Ok "desktop shortcut: $Desktop"

    $arp = @(Get-ArpEntries)
    if ($arp.Count -ne 1) { Fail "$($arp.Count) simpipe products are installed" }
    $e = $arp[0]
    if ($e.ProductName -ne "simpipe") { Fail "the product name is $($e.ProductName)" }
    if ($e.Publisher -ne "David Leon") { Fail "the publisher is $($e.Publisher)" }
    if ($e.VersionString -ne $Version) { Fail "the version is $($e.VersionString), expected $Version" }
    foreach ($p in "ProductIcon", "URLInfoAbout", "HelpLink", "InstallLocation") {
        if (-not $e.$p) { Fail "Add/Remove Programs has no $p" }
    }
    if ($e.InstallLocation.TrimEnd("\") -ne $Dir) { Fail "InstallLocation is $($e.InstallLocation)" }
    Ok "Add/Remove Programs: simpipe $($e.VersionString) by $($e.Publisher), $($e.URLInfoAbout)"

    # The command, found through PATH as a new terminal would see it, run
    # from another folder: the bundled benchmarks are found next to it.
    $saved = $env:Path
    try {
        $env:Path = (@(Get-PathEntries "Machine") + @(Get-PathEntries "User")) -join ";"
        $cmd = Get-Command simpipe -ErrorAction SilentlyContinue
        if (-not $cmd) { Fail "simpipe is not found on PATH" }
        if ((Split-Path $cmd.Source) -ne $Dir) { Fail "PATH finds $($cmd.Source)" }
        Push-Location ([IO.Path]::GetTempPath())
        try {
            & simpipe --version
            if ($LASTEXITCODE -ne 0) { Fail "simpipe --version exited with $LASTEXITCODE" }
            & simpipe run coremark -q
            if ($LASTEXITCODE -ne 0) { Fail "simpipe run coremark -q exited with $LASTEXITCODE" }
        } finally { Pop-Location }
    } finally { $env:Path = $saved }
    Ok "simpipe run coremark -q"
}

# Nothing may be left after an uninstall.
function Test-Removed {
    param([string]$Dir, [string]$Scope)
    $Dir = $Dir.TrimEnd("\")
    if (Test-Path $Dir) { Fail "$Dir is still there: $((Get-ChildItem -Recurse $Dir | Select-Object -First 10) -join ', ')" }
    if (@(Get-PathEntries $Scope) -contains $Dir) { Fail "$Dir is still on the $Scope PATH" }
    foreach ($folder in "Programs", "CommonPrograms", "Desktop", "CommonDesktopDirectory") {
        $lnk = Join-Path ([Environment]::GetFolderPath($folder)) "simpipe.lnk"
        if (Test-Path $lnk) { Fail "$lnk is still there" }
    }
    if (@(Get-ArpEntries).Count -ne 0) { Fail "simpipe is still in Add/Remove Programs" }
    $root = if ($Scope -eq "Machine") { "HKLM:" } else { "HKCU:" }
    if (Test-Path "$root\Software\simpipe") { Fail "$root\Software\simpipe is still there" }
    Ok "nothing left of $Dir"
}

$UpgradeCode = Get-MsiProperty $Msi "UpgradeCode"
$version = Get-MsiProperty $Msi "ProductVersion"
if (@(Get-ArpEntries).Count -ne 0) { Fail "simpipe is already installed here; uninstall it first" }
$userDir = Join-Path $env:LOCALAPPDATA "Programs\simpipe"

Write-Host "== per-user install with the defaults ($version)"
Invoke-Msiexec @("/i", "`"$Msi`"") | Out-Null
Test-Installed -Dir $userDir -Scope "User" -Version $version -Desktop $false
Invoke-Msiexec @("/x", "`"$Msi`"") | Out-Null
Test-Removed -Dir $userDir -Scope "User"

if ($UpgradeMsi) {
    $newVersion = Get-MsiProperty $UpgradeMsi "ProductVersion"
    $custom = Join-Path $env:LOCALAPPDATA "simpipe test folder"
    Write-Host "== upgrade $version -> $newVersion, keeping a custom folder and the desktop shortcut"
    Invoke-Msiexec @("/i", "`"$Msi`"", "INSTALLFOLDER=`"$custom`"", "DESKTOPSHORTCUT=1") | Out-Null
    Test-Installed -Dir $custom -Scope "User" -Version $version -Desktop $true
    Invoke-Msiexec @("/i", "`"$UpgradeMsi`"") | Out-Null
    Test-Installed -Dir $custom -Scope "User" -Version $newVersion -Desktop $true

    Write-Host "== an older installer is refused"
    Invoke-Msiexec @("/i", "`"$Msi`"") -Expect @(1603, 1638) | Out-Null
    Test-Installed -Dir $custom -Scope "User" -Version $newVersion -Desktop $true

    Invoke-Msiexec @("/x", "`"$UpgradeMsi`"") | Out-Null
    Test-Removed -Dir $custom -Scope "User"
}

if ($PerMachine) {
    $machineDir = Join-Path $env:ProgramFiles "simpipe"
    Write-Host "== per-machine install (ALLUSERS=1)"
    Invoke-Msiexec @("/i", "`"$Msi`"", "ALLUSERS=1") | Out-Null
    Test-Installed -Dir $machineDir -Scope "Machine" -Version $version -Desktop $false
    if (@(Get-PathEntries "User") -contains $machineDir) { Fail "the per-machine install changed the user PATH" }
    Invoke-Msiexec @("/x", "`"$Msi`"") | Out-Null
    Test-Removed -Dir $machineDir -Scope "Machine"
}

Write-Host "all installer checks passed"
