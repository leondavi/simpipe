# Code signing for the Windows packages (Windows PowerShell 5.1 or 7).
#
# Dot-source it, then call Invoke-SimpipeSign on the files to sign:
#
#   . "$PSScriptRoot/sign.ps1"
#   Invoke-SimpipeSign @("simpipe.exe", "simpipe-ui.exe")
#
# or run it with the files to sign, as the Inno Setup compiler does for the
# setup program and its uninstaller (build-setup.ps1 sets this up):
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File sign.ps1 FILE...
#
# Nothing is signed unless one of these is set (the release builds are
# unsigned today, so Windows SmartScreen asks users to confirm the first run):
#
#   SIMPIPE_SIGN_PFX=FILE           a code-signing certificate (.pfx), used with
#   SIMPIPE_SIGN_PFX_BASE64=DATA    signtool; or the .pfx encoded in base64,
#                                   for a CI secret
#   SIMPIPE_SIGN_PFX_PASSWORD=...   its password
#   SIMPIPE_SIGN_TIMESTAMP_URL=URL  the RFC 3161 timestamp server
#                                   (default http://timestamp.digicert.com)
#   SIMPIPE_SIGNTOOL=FILE           signtool.exe (default: the newest one in
#                                   the Windows SDK, or signtool on PATH)
#
#   SIMPIPE_SIGN_COMMAND=COMMAND    any other signing tool (a cloud key, a
#                                   hardware token): a PowerShell command run
#                                   once per file, with {file} replaced by the
#                                   quoted path, e.g.
#     SIMPIPE_SIGN_COMMAND='my-signer sign --key $env:KEY_ID {file}'
#
# A file that fails to sign stops the build.
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$SignFiles)

function Get-SimpipeSigntool {
    if ($env:SIMPIPE_SIGNTOOL) { return $env:SIMPIPE_SIGNTOOL }
    $kits = Join-Path ${env:ProgramFiles(x86)} "Windows Kits\10\bin"
    if (Test-Path $kits) {
        $found = Get-ChildItem -Path $kits -Filter signtool.exe -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match "\\x64\\" } |
            Sort-Object FullName -Descending | Select-Object -First 1
        if ($found) { return $found.FullName }
    }
    $onPath = Get-Command signtool.exe -ErrorAction SilentlyContinue
    if ($onPath) { return $onPath.Source }
    throw "signing was requested but signtool.exe was not found; install the Windows SDK or set SIMPIPE_SIGNTOOL"
}

function Test-SimpipeSigning {
    return [bool]($env:SIMPIPE_SIGN_COMMAND -or $env:SIMPIPE_SIGN_PFX -or $env:SIMPIPE_SIGN_PFX_BASE64)
}

function Invoke-SimpipeSign {
    param([string[]]$Files, [string]$Description = "simpipe")
    if (-not (Test-SimpipeSigning)) { return }

    if ($env:SIMPIPE_SIGN_COMMAND) {
        foreach ($f in $Files) {
            Write-Host "signing $f"
            $command = $env:SIMPIPE_SIGN_COMMAND.Replace("{file}", "'" + $f.Replace("'", "''") + "'")
            $global:LASTEXITCODE = 0
            Invoke-Expression $command
            if ($LASTEXITCODE -ne 0) { throw "signing $f failed with exit code $LASTEXITCODE" }
        }
        return
    }

    $pfx = $env:SIMPIPE_SIGN_PFX
    $tempPfx = $null
    if (-not $pfx) {
        $tempPfx = Join-Path ([IO.Path]::GetTempPath()) ("simpipe-sign-" + [Guid]::NewGuid().ToString("N") + ".pfx")
        [IO.File]::WriteAllBytes($tempPfx, [Convert]::FromBase64String($env:SIMPIPE_SIGN_PFX_BASE64))
        $pfx = $tempPfx
    }
    try {
        $signtool = Get-SimpipeSigntool
        $timestamp = if ($env:SIMPIPE_SIGN_TIMESTAMP_URL) { $env:SIMPIPE_SIGN_TIMESTAMP_URL } else { "http://timestamp.digicert.com" }
        foreach ($f in $Files) {
            Write-Host "signing $f"
            $signArgs = @("sign", "/fd", "SHA256", "/td", "SHA256", "/tr", $timestamp, "/f", $pfx,
                "/d", $Description, "/du", "https://leondavi.github.io/simpipe")
            if ($env:SIMPIPE_SIGN_PFX_PASSWORD) { $signArgs += @("/p", $env:SIMPIPE_SIGN_PFX_PASSWORD) }
            & $signtool @signArgs $f
            if ($LASTEXITCODE -ne 0) { throw "signtool failed on $f with exit code $LASTEXITCODE" }
        }
    } finally {
        if ($tempPfx) { Remove-Item -Force -ErrorAction SilentlyContinue $tempPfx }
    }
}

# Run as a script with files: sign them (dot-sourcing only defines the functions).
if ($MyInvocation.InvocationName -ne "." -and $SignFiles) {
    $ErrorActionPreference = "Stop"
    try {
        Invoke-SimpipeSign $SignFiles
    } catch {
        Write-Host "ERROR: $($_.Exception.Message)"
        Write-Host $_.InvocationInfo.PositionMessage
        exit 1
    }
    exit 0
}
