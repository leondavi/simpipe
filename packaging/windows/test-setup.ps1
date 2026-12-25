# Install, check and uninstall the Windows setup program, silently
# (Windows PowerShell 5.1 or PowerShell 7). The Packages workflow runs it on
# a fresh Windows machine; on your own machine it installs and removes
# simpipe several times, so run it where simpipe is not installed.
#
#   powershell -File packaging/windows/test-setup.ps1 `
#       -Setup dist\simpipe-0.1.6-windows-x86_64-setup.exe `
#       -UpgradeSetup target\upgrade\simpipe-upgrade-setup.exe -AllUsers
#
# Checks, each followed by an uninstall that must leave nothing behind:
# - an install with the defaults: the files, PATH (exactly once, also after
#   installing the same version again), the Start menu shortcut, the
#   Add/Remove Programs entry, and `simpipe --version` and
#   `simpipe run coremark -q` from another folder through the new PATH;
# - with -UpgradeSetup (the same setup program built with a higher version,
#   build-setup.ps1 -SetupVersion ...): an install into a folder with a space
#   and a desktop shortcut, upgraded in place keeping both, then a refused
#   downgrade;
# - with -AllUsers: an install for all users (needs an elevated prompt).
param(
    [Parameter(Mandatory = $true)][string]$Setup,
    [string]$UpgradeSetup = "",
    [switch]$AllUsers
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

$Setup = (Resolve-Path $Setup).Path
if ($UpgradeSetup) { $UpgradeSetup = (Resolve-Path $UpgradeSetup).Path }
$Logs = Join-Path ([IO.Path]::GetTempPath()) "simpipe-setup-logs"
New-Item -ItemType Directory -Force -Path $Logs | Out-Null
$script:step = 0

# The AppId, from simpipe.iss: the key of the Add/Remove Programs entry.
$iss = Get-Content (Join-Path $PSScriptRoot "simpipe.iss") -Raw
if ($iss -notmatch '#define AppGuid "([0-9A-Fa-f-]+)"') { throw "no AppGuid in simpipe.iss" }
$UninstallKey = "Software\Microsoft\Windows\CurrentVersion\Uninstall\{$($Matches[1])}_is1"

function Ok([string]$Message) { Write-Host "  ok: $Message" }
function Fail([string]$Message) { throw "FAILED: $Message" }

# The setup program, silently, with a log that is printed when it fails.
function Invoke-Setup {
    param([string]$Exe, [string[]]$Arguments = @(), [switch]$ExpectFailure)
    $script:step++
    $log = Join-Path $Logs ("{0:D2}-setup.log" -f $script:step)
    $all = @("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/SP-", "/LOG=`"$log`"") + $Arguments
    Write-Host "$(Split-Path -Leaf $Exe) $($all -join ' ')"
    $p = Start-Process -FilePath $Exe -ArgumentList $all -Wait -PassThru
    $failed = $p.ExitCode -ne 0
    if ($failed -ne [bool]$ExpectFailure) {
        if (Test-Path $log) { Get-Content $log | Select-Object -Last 60 | ForEach-Object { Write-Host "    $_" } }
        if ($ExpectFailure) { Fail "the setup program succeeded, but it should have refused (log: $log)" }
        Fail "the setup program exited with $($p.ExitCode) (log: $log)"
    }
    return $p.ExitCode
}

function Get-RegistryRoot([string]$Scope) {
    if ($Scope -eq "Machine") { return "HKLM:" } else { return "HKCU:" }
}

# The Add/Remove Programs entries of simpipe, in both scopes.
function Get-UninstallEntries {
    return @(foreach ($root in "HKCU:", "HKLM:") {
        $path = "$root\$UninstallKey"
        if (Test-Path $path) {
            $props = Get-ItemProperty -Path $path
            $props | Add-Member -NotePropertyName Root -NotePropertyValue $root -PassThru
        }
    })
}

function Get-Value($Object, [string]$Name) {
    $p = $Object.PSObject.Properties[$Name]
    if ($p) { return [string]$p.Value } else { return "" }
}

function Get-PathEntries([string]$Scope) {
    $value = [Environment]::GetEnvironmentVariable("Path", $Scope)
    return @(if ($value) { $value -split ";" | Where-Object { $_ } | ForEach-Object { $_.TrimEnd("\") } })
}

function Get-ShortcutTarget([string]$Lnk) {
    $shell = New-Object -ComObject WScript.Shell
    return $shell.CreateShortcut($Lnk).TargetPath
}

function Get-FolderFor([string]$Scope, [string]$Kind) {
    if ($Scope -eq "Machine") {
        if ($Kind -eq "Programs") { return [Environment]::GetFolderPath("CommonPrograms") }
        return [Environment]::GetFolderPath("CommonDesktopDirectory")
    }
    if ($Kind -eq "Programs") { return [Environment]::GetFolderPath("Programs") }
    return [Environment]::GetFolderPath("Desktop")
}

# Waits up to $Seconds for $Condition to hold: the uninstaller finishes
# deleting its own files a moment after it exits.
function Wait-Until([scriptblock]$Condition, [int]$Seconds = 60) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while (-not (& $Condition)) {
        if ((Get-Date) -gt $deadline) { return $false }
        Start-Sleep -Milliseconds 500
    }
    return $true
}

# Everything an install should leave behind.
function Test-Installed {
    param([string]$Dir, [string]$Scope, [string]$Version, [bool]$Desktop)
    $Dir = $Dir.TrimEnd("\")
    foreach ($f in "simpipe.exe", "simpipe-ui.exe", "simpipe.ico", "LICENSE.txt", "THIRD-PARTY-LICENSES.txt",
        "README.md", "CHANGELOG.md", "_simpipe.ps1", "unins000.exe",
        "examples\bin\riscv\coremark", "examples\third_party\README.md") {
        if (-not (Test-Path (Join-Path $Dir $f))) { Fail "missing $Dir\$f" }
    }
    if (-not (Select-String -Path (Join-Path $Dir "THIRD-PARTY-LICENSES.txt") -Pattern "Inno Setup License" -SimpleMatch -Quiet)) {
        Fail "THIRD-PARTY-LICENSES.txt has no Inno Setup notice"
    }
    Ok "files in $Dir"

    $entries = @(Get-PathEntries $Scope)
    $count = @($entries | Where-Object { $_ -eq $Dir }).Count
    if ($count -ne 1) { Fail "$Dir is $count times on the $Scope PATH: $($entries -join ';')" }
    Ok "$Dir is once on the $Scope PATH"

    $lnk = Join-Path (Get-FolderFor $Scope "Programs") "simpipe.lnk"
    if (-not (Test-Path $lnk)) { Fail "no Start menu shortcut $lnk" }
    $target = Get-ShortcutTarget $lnk
    if ($target -ne (Join-Path $Dir "simpipe-ui.exe")) { Fail "the Start menu shortcut points to $target" }
    Ok "Start menu shortcut $lnk"

    $desktopLnk = Join-Path (Get-FolderFor $Scope "Desktop") "simpipe.lnk"
    if ($Desktop -and -not (Test-Path $desktopLnk)) { Fail "no desktop shortcut $desktopLnk" }
    if (-not $Desktop -and (Test-Path $desktopLnk)) { Fail "an unrequested desktop shortcut $desktopLnk" }
    Ok "desktop shortcut: $Desktop"

    $arp = @(Get-UninstallEntries)
    if ($arp.Count -ne 1) { Fail "$($arp.Count) simpipe entries in Add/Remove Programs" }
    $e = $arp[0]
    if ($e.Root -ne (Get-RegistryRoot $Scope)) { Fail "the Add/Remove Programs entry is in $($e.Root), expected the $Scope scope" }
    if ((Get-Value $e "DisplayName") -ne "simpipe") { Fail "the name is $(Get-Value $e 'DisplayName')" }
    if ((Get-Value $e "Publisher") -ne "David Leon") { Fail "the publisher is $(Get-Value $e 'Publisher')" }
    if ((Get-Value $e "DisplayVersion") -ne $Version) { Fail "the version is $(Get-Value $e 'DisplayVersion'), expected $Version" }
    foreach ($p in "DisplayIcon", "URLInfoAbout", "HelpLink", "URLUpdateInfo", "UninstallString", "QuietUninstallString") {
        if (-not (Get-Value $e $p)) { Fail "Add/Remove Programs has no $p" }
    }
    if (-not (Test-Path (Get-Value $e "DisplayIcon").Trim('"'))) { Fail "the icon $(Get-Value $e 'DisplayIcon') does not exist" }
    if ((Get-Value $e "InstallLocation").TrimEnd("\") -ne $Dir) { Fail "InstallLocation is $(Get-Value $e 'InstallLocation')" }
    Ok "Add/Remove Programs: $(Get-Value $e 'DisplayName') $(Get-Value $e 'DisplayVersion') by $(Get-Value $e 'Publisher'), $(Get-Value $e 'URLInfoAbout')"

    # The command, found through PATH as a new terminal would see it, run
    # from another folder: the bundled benchmarks are found next to it.
    $saved = $env:Path
    try {
        $env:Path = (@(Get-PathEntries "Machine") + @(Get-PathEntries "User")) -join ";"
        $cmd = @(Get-Command simpipe -CommandType Application -ErrorAction SilentlyContinue)
        if ($cmd.Count -eq 0) { Fail "simpipe is not found on PATH" }
        if ((Split-Path $cmd[0].Source) -ne $Dir) { Fail "PATH finds $($cmd[0].Source)" }
        Push-Location ([IO.Path]::GetTempPath())
        try {
            & simpipe --version
            if ($LASTEXITCODE -ne 0) { Fail "simpipe --version exited with $LASTEXITCODE" }
            & simpipe run coremark -q
            if ($LASTEXITCODE -ne 0) { Fail "simpipe run coremark -q exited with $LASTEXITCODE" }
        } finally { Pop-Location }
    } finally { $env:Path = $saved }
    Ok "simpipe --version and simpipe run coremark -q through PATH"
}

# The uninstaller from the Add/Remove Programs entry, silently.
function Invoke-Uninstall {
    $arp = @(Get-UninstallEntries)
    if ($arp.Count -ne 1) { Fail "$($arp.Count) simpipe entries in Add/Remove Programs" }
    $exe = (Get-Value $arp[0] "UninstallString").Trim('"')
    $script:step++
    $log = Join-Path $Logs ("{0:D2}-uninstall.log" -f $script:step)
    $all = @("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/LOG=`"$log`"")
    Write-Host "$exe $($all -join ' ')"
    $p = Start-Process -FilePath $exe -ArgumentList $all -Wait -PassThru
    if ($p.ExitCode -ne 0) {
        if (Test-Path $log) { Get-Content $log | Select-Object -Last 60 | ForEach-Object { Write-Host "    $_" } }
        Fail "the uninstaller exited with $($p.ExitCode) (log: $log)"
    }
}

# Nothing may be left after an uninstall.
function Test-Removed {
    param([string]$Dir, [string]$Scope)
    $Dir = $Dir.TrimEnd("\")
    if (-not (Wait-Until { -not (Test-Path $Dir) })) {
        Fail "$Dir is still there: $(@(Get-ChildItem -Recurse -Force $Dir | Select-Object -First 10 | ForEach-Object { $_.FullName }) -join ', ')"
    }
    if (@(Get-PathEntries $Scope) -contains $Dir) { Fail "$Dir is still on the $Scope PATH" }
    foreach ($folder in "Programs", "CommonPrograms", "Desktop", "CommonDesktopDirectory") {
        $lnk = Join-Path ([Environment]::GetFolderPath($folder)) "simpipe.lnk"
        if (Test-Path $lnk) { Fail "$lnk is still there" }
    }
    if (-not (Wait-Until { @(Get-UninstallEntries).Count -eq 0 })) { Fail "simpipe is still in Add/Remove Programs" }
    $appPaths = "$(Get-RegistryRoot $Scope)\Software\Microsoft\Windows\CurrentVersion\App Paths\simpipe-ui.exe"
    if (Test-Path $appPaths) { Fail "$appPaths is still there" }
    Ok "nothing left of $Dir"
}

function Get-SetupVersion([string]$Exe) {
    $v = (Get-Item $Exe).VersionInfo.ProductVersion
    if (-not $v) { Fail "$Exe has no product version" }
    return $v.Trim()
}

$version = Get-SetupVersion $Setup
if (@(Get-UninstallEntries).Count -ne 0) { Fail "simpipe is already installed here; uninstall it first" }
$userDir = Join-Path $env:LOCALAPPDATA "Programs\simpipe"
$userPathBefore = @(Get-PathEntries "User")

Write-Host "== install for the current user with the defaults ($version)"
Invoke-Setup $Setup | Out-Null
Test-Installed -Dir $userDir -Scope "User" -Version $version -Desktop $false
Write-Host "== the same version again: still one PATH entry and one Add/Remove Programs entry"
Invoke-Setup $Setup | Out-Null
Test-Installed -Dir $userDir -Scope "User" -Version $version -Desktop $false
Invoke-Uninstall
Test-Removed -Dir $userDir -Scope "User"
$userPathAfter = @(Get-PathEntries "User")
if (($userPathBefore -join ";") -ne ($userPathAfter -join ";")) {
    Fail "the user PATH changed: before '$($userPathBefore -join ';')', after '$($userPathAfter -join ';')'"
}
Ok "the user PATH is as it was"

if ($UpgradeSetup) {
    $newVersion = Get-SetupVersion $UpgradeSetup
    $custom = Join-Path $env:LOCALAPPDATA "simpipe test folder"
    Write-Host "== upgrade $version -> $newVersion, keeping a folder with a space and the desktop shortcut"
    Invoke-Setup $Setup @("/DIR=`"$custom`"", "/TASKS=`"addtopath,desktopicon`"") | Out-Null
    Test-Installed -Dir $custom -Scope "User" -Version $version -Desktop $true
    # A file from an older release that the newer one no longer ships.
    $stale = Join-Path $custom "examples\stale-file.txt"
    Set-Content -Path $stale -Value "left over"
    Invoke-Setup $UpgradeSetup | Out-Null
    Test-Installed -Dir $custom -Scope "User" -Version $newVersion -Desktop $true
    if (Test-Path $stale) { Fail "the upgrade kept $stale from the older examples" }
    if (Test-Path $userDir) { Fail "the upgrade installed into $userDir instead of keeping $custom" }
    Ok "upgraded in place"

    Write-Host "== an older setup program is refused"
    $code = Invoke-Setup $Setup -ExpectFailure
    Ok "refused with exit code $code"
    Test-Installed -Dir $custom -Scope "User" -Version $newVersion -Desktop $true

    Invoke-Uninstall
    Test-Removed -Dir $custom -Scope "User"
}

if ($AllUsers) {
    $machineDir = Join-Path $env:ProgramFiles "simpipe"
    $machinePathBefore = @(Get-PathEntries "Machine")
    Write-Host "== install for all users (/ALLUSERS)"
    Invoke-Setup $Setup @("/ALLUSERS") | Out-Null
    Test-Installed -Dir $machineDir -Scope "Machine" -Version $version -Desktop $false
    if (@(Get-PathEntries "User") -contains $machineDir) { Fail "the install for all users changed the user PATH" }
    Invoke-Uninstall
    Test-Removed -Dir $machineDir -Scope "Machine"
    $machinePathAfter = @(Get-PathEntries "Machine")
    if (($machinePathBefore -join ";") -ne ($machinePathAfter -join ";")) {
        Fail "the system PATH changed: before '$($machinePathBefore -join ';')', after '$($machinePathAfter -join ';')'"
    }
    Ok "the system PATH is as it was"
}

Write-Host "all setup program checks passed"
exit 0
