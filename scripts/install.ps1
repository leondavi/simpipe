# simpipe installer for Windows (PowerShell 5.1 or 7).
#
#   irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1 | iex
#
# Downloads the latest release from GitHub and installs simpipe.exe (the
# CLI), simpipe-ui.exe (the desktop app) and the bundled examples into
# %LOCALAPPDATA%\simpipe, adds that folder to your user PATH and adds simpipe
# to the Start menu. No administrator rights are needed.
#
# With SIMPIPE_USE_MSI=1 it downloads the Windows installer (.msi) instead and
# runs it silently: simpipe then goes into %LOCALAPPDATA%\Programs\simpipe and
# is listed in Settings > Apps, where you can uninstall it. When simpipe was
# installed from the .msi before, the script updates it with the .msi
# without being asked.
#
# Settings (environment variables):
#   SIMPIPE_VERSION=0.1.4       install this version instead of the latest
#   SIMPIPE_INSTALL_DIR=DIR     install into DIR instead of the default folder
#   SIMPIPE_NO_MODIFY_PATH=1    do not change the user PATH
#   SIMPIPE_USE_MSI=1           install with the Windows installer (.msi)
#   SIMPIPE_DOWNLOAD_BASE=URL   download from URL/v<version>/ instead of the
#                               GitHub releases (a mirror, or a local test server)
#
# Uninstall: powershell -ExecutionPolicy Bypass -File "$env:LOCALAPPDATA\simpipe\uninstall.ps1"
# (an .msi install: Settings > Apps > simpipe > Uninstall)
# Source: https://github.com/leondavi/simpipe/blob/master/scripts/install.ps1

& {
    $ErrorActionPreference = "Stop"
    $ProgressPreference = "SilentlyContinue"   # much faster downloads in PowerShell 5.1
    Set-StrictMode -Version Latest

    # On an error, say where it happened before stopping.
    trap {
        Write-Host "simpipe install failed: $($_.Exception.Message)" -ForegroundColor Red
        Write-Host $_.InvocationInfo.PositionMessage
        Write-Host $_.ScriptStackTrace
        break
    }

    $Repo = "leondavi/simpipe"
    $Base = if ($env:SIMPIPE_DOWNLOAD_BASE) { $env:SIMPIPE_DOWNLOAD_BASE.TrimEnd("/") } else { "https://github.com/$Repo/releases/download" }
    $OnWindows = ($PSVersionTable.PSEdition -eq "Desktop") -or (Get-Variable IsWindows -ValueOnly -ErrorAction SilentlyContinue)

    function Step([string]$Message) { Write-Host "==> $Message" -ForegroundColor Blue }

    if ($PSVersionTable.PSVersion.Major -lt 6) {
        # PowerShell 5.1 may default to TLS 1.0, which GitHub refuses.
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    }
    if ($OnWindows -and -not [Environment]::Is64BitOperatingSystem) {
        throw "simpipe needs 64-bit Windows"
    }

    # --- Which version.
    $Version = $env:SIMPIPE_VERSION
    if (-not $Version) {
        try {
            $latest = Invoke-RestMethod -UseBasicParsing -Uri "https://api.github.com/repos/$Repo/releases/latest"
        } catch {
            throw "cannot reach GitHub to find the latest release: $($_.Exception.Message)"
        }
        $Version = $latest.tag_name
    }
    $Version = $Version -replace "^v", ""
    if ($Version -notmatch "^[0-9]+\.[0-9]+") { throw "not a version: $Version" }

    $Name = "simpipe-$Version-windows-x86_64"

    # --- The Windows installer (.msi): asked for, or how simpipe was installed
    # before (its folder is recorded in the registry).
    $msiUser = $null
    $msiMachine = $null
    if ($OnWindows) {
        $msiUser = Get-ItemProperty -Path "HKCU:\Software\simpipe" -Name InstallDir -ErrorAction SilentlyContinue
        $msiMachine = Get-ItemProperty -Path "HKLM:\Software\simpipe" -Name InstallDir -ErrorAction SilentlyContinue
    }
    $useMsi = ($env:SIMPIPE_USE_MSI -eq "1") -or $msiUser -or $msiMachine
    if ($useMsi) {
        if (-not $OnWindows) { throw "the .msi installs only on Windows" }
        $allUsers = $false
        if ($msiMachine -and -not $msiUser) {
            $identity = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
            if (-not $identity.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
                throw "simpipe is installed for all users in $($msiMachine.InstallDir); run this again in an administrator PowerShell to update it"
            }
            $allUsers = $true
        }
        if ($msiUser -or $msiMachine) {
            Step "simpipe was installed with the Windows installer: updating it with the new .msi"
        }

        # An earlier install by this script, in the default folder, would put
        # a second simpipe on PATH and share the Start menu entry: remove it.
        $scriptDir = Join-Path $env:LOCALAPPDATA "simpipe"
        if ((Test-Path (Join-Path $scriptDir "simpipe.exe")) -and (Test-Path (Join-Path $scriptDir "uninstall.ps1"))) {
            Step "Removing the earlier install in $scriptDir"
            & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $scriptDir "uninstall.ps1") | Out-Null
        }

        $Tmp = Join-Path ([IO.Path]::GetTempPath()) ("simpipe-install-" + [Guid]::NewGuid().ToString("N"))
        New-Item -ItemType Directory -Path $Tmp | Out-Null
        try {
            $msi = Join-Path $Tmp "$Name.msi"
            $url = "$Base/v$Version/$Name.msi"
            Step "Downloading $Name.msi"
            try {
                Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $msi
            } catch {
                throw "download failed: $url ($($_.Exception.Message))"
            }
            $log = Join-Path ([IO.Path]::GetTempPath()) "simpipe-install.log"
            $msiArgs = @("/i", "`"$msi`"", "/qn", "/norestart", "/l*v", "`"$log`"")
            if ($allUsers) { $msiArgs += "ALLUSERS=1" }
            if ($env:SIMPIPE_INSTALL_DIR) { $msiArgs += "INSTALLFOLDER=`"$($env:SIMPIPE_INSTALL_DIR)`"" }
            if ($env:SIMPIPE_NO_MODIFY_PATH) { $msiArgs += "ADDTOPATH=0" }
            Step "Running the installer"
            $p = Start-Process -FilePath msiexec.exe -ArgumentList $msiArgs -Wait -PassThru
            if ($p.ExitCode -ne 0 -and $p.ExitCode -ne 3010) {
                $why = switch ($p.ExitCode) {
                    1602 { "it was cancelled" }
                    1618 { "another installation is running; try again when it has finished" }
                    1925 { "it needs administrator rights" }
                    default { "exit code $($p.ExitCode)" }
                }
                throw "the installer failed: $why. The log is in $log"
            }
        } finally {
            Remove-Item -Recurse -Force $Tmp -ErrorAction SilentlyContinue
        }

        $root = if ($allUsers) { "HKLM:" } else { "HKCU:" }
        $installed = (Get-ItemProperty -Path "$root\Software\simpipe" -Name InstallDir -ErrorAction SilentlyContinue)
        $msiDir = if ($installed) { $installed.InstallDir.TrimEnd("\") } else { "" }
        if ($msiDir -and -not $env:SIMPIPE_NO_MODIFY_PATH -and (($env:Path -split ";") -notcontains $msiDir)) {
            $env:Path = "$env:Path;$msiDir"
        }
        Write-Host ""
        Step "simpipe $Version is installed"
        if ($msiDir) {
            Write-Host "  Command:  $(Join-Path $msiDir 'simpipe.exe')"
            Write-Host "  App:      simpipe in the Start menu"
            Write-Host "  Examples: $(Join-Path $msiDir 'examples')"
        }
        Write-Host "  Uninstall: Settings > Apps > simpipe"
        Write-Host ""
        Write-Host "Open a new terminal, then try:  simpipe run coremark"
        return
    }

    $Dir = if ($env:SIMPIPE_INSTALL_DIR) { $env:SIMPIPE_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "simpipe" }
    if (-not $Dir) { throw "set LOCALAPPDATA or SIMPIPE_INSTALL_DIR" }
    $Tmp = Join-Path ([IO.Path]::GetTempPath()) ("simpipe-install-" + [Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $Tmp | Out-Null
    try {
        $zip = Join-Path $Tmp "$Name.zip"
        $url = "$Base/v$Version/$Name.zip"
        Step "Downloading $Name.zip"
        try {
            Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $zip
        } catch {
            throw "download failed: $url ($($_.Exception.Message))"
        }
        Expand-Archive -Path $zip -DestinationPath $Tmp
        $src = Join-Path $Tmp $Name
        if (-not (Test-Path (Join-Path $src "simpipe.exe"))) { throw "the archive does not contain simpipe.exe" }

        Step "Installing into $Dir"
        if (Test-Path $Dir) {
            # Replace an earlier install, but never empty a folder that is not one.
            if (-not (Test-Path (Join-Path $Dir "simpipe.exe"))) {
                if (Get-ChildItem -Force $Dir | Select-Object -First 1) {
                    throw "$Dir exists and does not hold simpipe; set SIMPIPE_INSTALL_DIR to another folder"
                }
            }
            Get-ChildItem -Force $Dir | Remove-Item -Recurse -Force
        } else {
            New-Item -ItemType Directory -Force -Path $Dir | Out-Null
        }
        Get-ChildItem -Force $src | Move-Item -Destination $Dir
    } finally {
        Remove-Item -Recurse -Force $Tmp -ErrorAction SilentlyContinue
    }

    # --- Start menu entry and PATH (Windows only).
    $startMenu = $null
    $pathChanged = $false
    if ($OnWindows) {
        $programs = [Environment]::GetFolderPath("Programs")
        if ($programs) {
            $startMenu = Join-Path $programs "simpipe.lnk"
            $shell = New-Object -ComObject WScript.Shell
            $link = $shell.CreateShortcut($startMenu)
            $link.TargetPath = Join-Path $Dir "simpipe-ui.exe"
            $link.WorkingDirectory = $Dir
            $link.IconLocation = (Join-Path $Dir "simpipe.ico") + ",0"
            $link.Description = "Cycle-level CPU and GPU micro-architecture simulator"
            $link.Save()
        }
        if (-not $env:SIMPIPE_NO_MODIFY_PATH) {
            $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
            $parts = @(if ($userPath) { $userPath -split ";" | Where-Object { $_ } })
            if ($parts -notcontains $Dir) {
                [Environment]::SetEnvironmentVariable("Path", (($parts + $Dir) -join ";"), "User")
                $pathChanged = $true
            }
            if (($env:Path -split ";") -notcontains $Dir) { $env:Path = "$env:Path;$Dir" }
        }
    }

    # --- An uninstaller next to the programs.
    $uninstall = @'
# Uninstall simpipe: removes this folder, its Start menu entry and its PATH entry.
$ErrorActionPreference = "Stop"
$dir = $PSScriptRoot
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($userPath) {
    $kept = ($userPath -split ";" | Where-Object { $_ -and $_ -ne $dir }) -join ";"
    [Environment]::SetEnvironmentVariable("Path", $kept, "User")
}
$programs = [Environment]::GetFolderPath("Programs")
if ($programs) { Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $programs "simpipe.lnk") }
Set-Location ([IO.Path]::GetTempPath())
Remove-Item -Recurse -Force $dir
Write-Host "simpipe is uninstalled."
'@
    Set-Content -Path (Join-Path $Dir "uninstall.ps1") -Value $uninstall -Encoding UTF8

    Write-Host ""
    Step "simpipe $Version is installed"
    Write-Host "  Command:  $(Join-Path $Dir 'simpipe.exe')"
    Write-Host "  App:      $(Join-Path $Dir 'simpipe-ui.exe')$(if ($startMenu) { '  (simpipe in the Start menu)' })"
    Write-Host "  Examples: $(Join-Path $Dir 'examples')"
    if ($pathChanged) {
        Write-Host ""
        Write-Host "  $Dir was added to your user PATH; open a new terminal to use ``simpipe`` there."
    }
    Write-Host ""
    Write-Host "  Tab completion:  add this line to your PowerShell profile (notepad `$PROFILE):"
    Write-Host "    . `"$(Join-Path $Dir '_simpipe.ps1')`""
    Write-Host "  Uninstall:       powershell -ExecutionPolicy Bypass -File `"$(Join-Path $Dir 'uninstall.ps1')`""
    Write-Host ""
    Write-Host "Try:  simpipe run coremark      (a bundled benchmark on a 4-wide out-of-order core)"
    Write-Host "      simpipe-ui                 (the desktop app)"
}
