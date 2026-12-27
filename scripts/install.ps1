# simpipe installer for Windows (PowerShell 5.1 or 7).
#
#   irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1 | iex
#
# Downloads the latest release from GitHub and installs simpipe.exe (the
# CLI), simpipe-ui.exe (the desktop app) and the bundled examples into
# %LOCALAPPDATA%\simpipe, adds that folder to your user PATH and adds simpipe
# to the Start menu. No administrator rights are needed.
#
# With SIMPIPE_USE_SETUP=1 it downloads the setup program
# (simpipe-<version>-windows-x86_64-setup.exe) instead and runs it silently:
# simpipe then goes into %LOCALAPPDATA%\Programs\simpipe and is listed in
# Settings > Apps, where you can uninstall it. When simpipe was installed
# with the setup program before, the script updates it with the setup
# program without being asked.
#
# With Python mode (custom hardware components written in Python; optional,
# see https://leondavi.github.io/simpipe/guide/python-mode.html):
#
#   & ([scriptblock]::Create((irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1))) -WithPython
#   $env:SIMPIPE_WITH_PYTHON = "1"; irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1 | iex
#
# With OpenCL support (the compiler that opens OpenCL C kernels; optional,
# see https://leondavi.github.io/simpipe/guide/opencl.html#setup):
#
#   & ([scriptblock]::Create((irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1))) -WithOpenCL
#   $env:SIMPIPE_WITH_OPENCL = "1"; irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1 | iex
#
# Options (when the script is run as a file or a script block):
#   -WithPython   after installing, set up Python mode: a private Python
#                 environment with NumPy and the simpipe package, made by
#                 `simpipe python enable` (needs Python 3.9+ and network)
#   -Torch        with -WithPython: also install PyTorch (CPU build)
#   -WithOpenCL   after installing, set up OpenCL support: a private Python
#                 environment with ziglang (an open-source clang with the
#                 SPIR-V backend, about 400 MB), made by `simpipe opencl
#                 enable` (needs Python 3.9+ and network)
#
# Settings (environment variables):
#   SIMPIPE_VERSION=0.1.4       install this version instead of the latest
#   SIMPIPE_INSTALL_DIR=DIR     install into DIR instead of the default folder
#   SIMPIPE_NO_MODIFY_PATH=1    do not change the user PATH
#   SIMPIPE_USE_SETUP=1         install with the setup program
#   SIMPIPE_DOWNLOAD_BASE=URL   download from URL/v<version>/ instead of the
#                               GitHub releases (a mirror, or a local test server)
#   SIMPIPE_WITH_PYTHON=1       the same as -WithPython (also yes or true)
#   SIMPIPE_WITH_TORCH=1        the same as -Torch (also yes or true)
#   SIMPIPE_WITH_OPENCL=1       the same as -WithOpenCL (also yes or true)
#
# Uninstall: powershell -ExecutionPolicy Bypass -File "$env:LOCALAPPDATA\simpipe\uninstall.ps1"
# (installed with the setup program: Settings > Apps > simpipe > Uninstall)
# The uninstaller also removes the Python environment of Python mode and
# the OpenCL support environment.
# Source: https://github.com/leondavi/simpipe/blob/master/scripts/install.ps1

param(
    [switch]$WithPython,
    [switch]$Torch,
    [switch]$WithOpenCL
)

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

    # Python mode: asked for with -WithPython / -Torch or the environment
    # (for `irm | iex`, which cannot pass parameters).
    # Get-Variable, because under `iex` the parameters may not be bound.
    # The variables take 1, yes or true (any case), as in install.sh.
    function Test-Yes([string]$Value) { @("1", "yes", "true") -contains "$Value".Trim().ToLowerInvariant() }
    $withTorch = [bool](Get-Variable Torch -ValueOnly -ErrorAction SilentlyContinue) -or (Test-Yes $env:SIMPIPE_WITH_TORCH)
    $withPython = [bool](Get-Variable WithPython -ValueOnly -ErrorAction SilentlyContinue) -or (Test-Yes $env:SIMPIPE_WITH_PYTHON) -or $withTorch
    $withOpenCL = [bool](Get-Variable WithOpenCL -ValueOnly -ErrorAction SilentlyContinue) -or (Test-Yes $env:SIMPIPE_WITH_OPENCL)

    # Set up Python mode with the installed simpipe.exe. Asking for it is the
    # consent, hence --yes. A failure (no suitable Python, no network) leaves
    # the base install as it is.
    function Enable-PythonMode([string]$Exe) {
        if (-not $withPython) { return }
        Write-Host ""
        Step "Setting up Python mode (simpipe python enable)"
        $pyArgs = @("python", "enable", "--yes")
        if ($withTorch) { $pyArgs += "--torch" }
        $why = $null
        try {
            if (-not ($Exe -and (Test-Path $Exe))) {
                $cmd = Get-Command simpipe -ErrorAction SilentlyContinue
                if (-not $cmd) { throw "the simpipe command was not found" }
                $Exe = $cmd.Source
            }
            & $Exe @pyArgs
            if ($LASTEXITCODE -ne 0) { $why = "``simpipe python enable`` exited with status $LASTEXITCODE" }
        } catch {
            $why = $_.Exception.Message
        }
        Write-Host ""
        if ($why) {
            # The install itself succeeded: do not leave the failed command's
            # exit code behind for the caller.
            $global:LASTEXITCODE = 0
            Write-Host "  Python mode was not set up ($why)." -ForegroundColor Yellow
            Write-Host "  simpipe itself is installed and works. To try again later:"
            Write-Host "    simpipe python enable"
        } else {
            Write-Host "  Python mode is on: architectures with hardware components written in"
            Write-Host "  Python run from the command line and the desktop app."
        }
    }

    # Set up OpenCL support with the installed simpipe.exe (asking for it is
    # the consent, hence --yes); a failure leaves the base install as it is.
    function Enable-OpenCL([string]$Exe) {
        if (-not $withOpenCL) { return }
        Write-Host ""
        Step "Setting up OpenCL support (simpipe opencl enable)"
        $why = $null
        try {
            if (-not ($Exe -and (Test-Path $Exe))) {
                $cmd = Get-Command simpipe -ErrorAction SilentlyContinue
                if (-not $cmd) { throw "the simpipe command was not found" }
                $Exe = $cmd.Source
            }
            & $Exe opencl enable --yes
            if ($LASTEXITCODE -ne 0) { $why = "``simpipe opencl enable`` exited with status $LASTEXITCODE" }
        } catch {
            $why = $_.Exception.Message
        }
        Write-Host ""
        if ($why) {
            $global:LASTEXITCODE = 0
            Write-Host "  OpenCL support was not set up ($why)." -ForegroundColor Yellow
            Write-Host "  simpipe itself is installed and works. To try again later:"
            Write-Host "    simpipe opencl enable"
        } else {
            Write-Host "  OpenCL support is on: OpenCL C kernels (.cl) open from the command line,"
            Write-Host "  Python and the desktop app."
        }
    }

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

    # --- The setup program: asked for, or how simpipe was installed before
    # (its Add/Remove Programs entry, for the current user or for all users).
    $setupKey = "Software\Microsoft\Windows\CurrentVersion\Uninstall\{EF631854-EA8A-40F5-9AD8-78117EB358CE}_is1"
    $setupUser = $null
    $setupMachine = $null
    if ($OnWindows) {
        $setupUser = Get-ItemProperty -Path "HKCU:\$setupKey" -ErrorAction SilentlyContinue
        $setupMachine = Get-ItemProperty -Path "HKLM:\$setupKey" -ErrorAction SilentlyContinue
    }
    $useSetup = ($env:SIMPIPE_USE_SETUP -eq "1") -or $setupUser -or $setupMachine
    if ($useSetup) {
        if (-not $OnWindows) { throw "the setup program runs only on Windows" }
        $allUsers = [bool]($setupMachine -and -not $setupUser)
        if ($setupUser -or $setupMachine) {
            $scope = if ($allUsers) { "for all users" } else { "for your account" }
            Step "simpipe was installed $scope with the setup program: updating it with the new one"
            if ($allUsers) { Write-Host "    Windows asks for administrator rights to update it." }
        }

        # An earlier install by this script in its default folder would put a
        # second simpipe on PATH and share the Start menu entry: remove it.
        $scriptDir = Join-Path $env:LOCALAPPDATA "simpipe"
        if ((Test-Path (Join-Path $scriptDir "simpipe.exe")) -and (Test-Path (Join-Path $scriptDir "uninstall.ps1"))) {
            Step "Removing the earlier install in $scriptDir"
            & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $scriptDir "uninstall.ps1") | Out-Null
        }

        $Tmp = Join-Path ([IO.Path]::GetTempPath()) ("simpipe-install-" + [Guid]::NewGuid().ToString("N"))
        New-Item -ItemType Directory -Path $Tmp | Out-Null
        try {
            $exe = Join-Path $Tmp "$Name-setup.exe"
            $url = "$Base/v$Version/$Name-setup.exe"
            Step "Downloading $Name-setup.exe"
            try {
                Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $exe
            } catch {
                throw "download failed: $url ($($_.Exception.Message))"
            }
            $log = Join-Path ([IO.Path]::GetTempPath()) "simpipe-setup.log"
            $setupArgs = @("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/SP-", "/LOG=`"$log`"")
            if ($allUsers) { $setupArgs += "/ALLUSERS" } elseif (-not $setupUser) { $setupArgs += "/CURRENTUSER" }
            if ($env:SIMPIPE_INSTALL_DIR) { $setupArgs += "/DIR=`"$($env:SIMPIPE_INSTALL_DIR.TrimEnd('\'))`"" }
            if ($env:SIMPIPE_NO_MODIFY_PATH) { $setupArgs += "/MERGETASKS=`"!addtopath`"" }
            Step "Running the setup program"
            $p = Start-Process -FilePath $exe -ArgumentList $setupArgs -Wait -PassThru
            if ($p.ExitCode -ne 0) {
                $why = switch ($p.ExitCode) {
                    1 { "it could not start; a newer simpipe may be installed already" }
                    2 { "it was cancelled" }
                    5 { "it was cancelled" }
                    default { "exit code $($p.ExitCode)" }
                }
                throw "the setup program failed: $why. The log is in $log"
            }
        } finally {
            Remove-Item -Recurse -Force $Tmp -ErrorAction SilentlyContinue
        }

        $root = if ($allUsers) { "HKLM:" } else { "HKCU:" }
        $installed = Get-ItemProperty -Path "$root\$setupKey" -Name InstallLocation -ErrorAction SilentlyContinue
        $setupDir = if ($installed) { $installed.InstallLocation.TrimEnd("\") } else { "" }
        if ($setupDir -and -not $env:SIMPIPE_NO_MODIFY_PATH -and (($env:Path -split ";") -notcontains $setupDir)) {
            $env:Path = "$env:Path;$setupDir"
        }
        Write-Host ""
        Step "simpipe $Version is installed"
        if ($setupDir) {
            Write-Host "  Command:  $(Join-Path $setupDir 'simpipe.exe')"
            Write-Host "  App:      simpipe in the Start menu"
            Write-Host "  Examples: $(Join-Path $setupDir 'examples')"
            Write-Host ""
            Write-Host "  Tab completion:  add this line to your PowerShell profile (notepad `$PROFILE):"
            Write-Host "    . `"$(Join-Path $setupDir '_simpipe.ps1')`""
        }
        Write-Host "  Uninstall:       Settings > Apps > Installed apps > simpipe"
        Write-Host ""
        Write-Host "Open a new terminal, then try:  simpipe run coremark"
        Enable-PythonMode $(if ($setupDir) { Join-Path $setupDir "simpipe.exe" } else { "" })
        Enable-OpenCL $(if ($setupDir) { Join-Path $setupDir "simpipe.exe" } else { "" })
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
            # simpipe.exe goes last, so an interrupted removal leaves a
            # folder that the next run still recognizes as an install.
            Get-ChildItem -Force $Dir | Sort-Object { $_.Name -eq "simpipe.exe" } | Remove-Item -Recurse -Force
        } else {
            New-Item -ItemType Directory -Force -Path $Dir | Out-Null
        }
        # simpipe.exe first, for the same reason.
        Get-ChildItem -Force $src | Sort-Object { $_.Name -ne "simpipe.exe" } | Move-Item -Destination $Dir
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
# Uninstall simpipe: removes this folder, its Start menu entry, its PATH entry
# and the Python environment of Python mode (kept with -KeepPython, which the
# setup program passes when it replaces this install). Saved architectures
# are kept.
param([switch]$KeepPython)
$ErrorActionPreference = "Stop"
$dir = $PSScriptRoot
$exe = Join-Path $dir "simpipe.exe"
if ($env:SIMPIPE_HOME) {
    $pyRoot = Join-Path $env:SIMPIPE_HOME "python"
    $oclRoot = Join-Path $env:SIMPIPE_HOME "opencl"
    $home_ = $env:SIMPIPE_HOME
} else {
    $pyRoot = Join-Path $env:LOCALAPPDATA "simpipe-python"
    $oclRoot = Join-Path $env:LOCALAPPDATA "simpipe-opencl"
    $home_ = Join-Path $env:APPDATA "simpipe"
}
if (Test-Path $exe) {
    try { & $exe opencl disable --remove --yes *> $null } catch { }
}
if (Test-Path $oclRoot) {
    Write-Host "Removing the OpenCL environment in $oclRoot"
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $oclRoot
}
Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $home_ "opencl-state.json")
if (-not $KeepPython) {
    if (Test-Path $exe) {
        try { & $exe python disable --remove --yes *> $null } catch { }
    }
    if (Test-Path $pyRoot) {
        Write-Host "Removing the Python environment in $pyRoot"
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $pyRoot
    }
    Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $home_ "python-state.json")
}
$archDir = Join-Path $home_ "architectures"
if (Test-Path $archDir) { Write-Host "Your saved architectures are kept in $archDir" }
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
    Enable-PythonMode (Join-Path $Dir "simpipe.exe")
    Enable-OpenCL (Join-Path $Dir "simpipe.exe")
}
