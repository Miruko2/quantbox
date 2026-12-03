[CmdletBinding()]
param(
    [ValidateSet("Deploy", "Rollback", "Status", "Initialize")]
    [string]$Mode = "Deploy"
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$configPath = Join-Path $env:USERPROFILE ".quantbox\rainyun-deploy.json"

function Invoke-External {
    param([string]$File, [string[]]$Arguments)
    & $File @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$File failed with exit code $LASTEXITCODE"
    }
}

function Get-ExternalText {
    param([string]$File, [string[]]$Arguments)
    $output = & $File @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$File failed with exit code $LASTEXITCODE"
    }
    return ($output -join "`n")
}

function Get-FileSha256 {
    param([Parameter(Mandatory = $true)][string]$Path)

    # Do not depend on Get-FileHash/module auto-loading here.  The updater runs
    # under Windows PowerShell 5.1 and a long-lived parent process can supply a
    # different PowerShell module environment.  .NET SHA256 is available in
    # both Windows PowerShell 5.1 and PowerShell 7 and computes the same bytes.
    $stream = [IO.File]::OpenRead($Path)
    $hasher = $null
    try {
        $hasher = [Security.Cryptography.SHA256]::Create()
        $digest = $hasher.ComputeHash($stream)
        return ([BitConverter]::ToString($digest)).Replace("-", "").ToLowerInvariant()
    } finally {
        if ($null -ne $hasher) { $hasher.Dispose() }
        $stream.Dispose()
    }
}

if (-not (Test-Path -LiteralPath $configPath -PathType Leaf)) {
    throw "Deployment config missing. Run configure_quantbox_server.bat once."
}
$cfg = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($cfg.host -notmatch '^[A-Za-z0-9._\[\]:-]+$') { throw "Invalid host in config" }
if ($cfg.user -ne "quantops") { throw "Deployment user must be quantops" }
$identity = [Environment]::ExpandEnvironmentVariables([string]$cfg.identityFile)
if (-not (Test-Path -LiteralPath $identity -PathType Leaf)) { throw "SSH key missing: $identity" }
$target = "$($cfg.user)@$($cfg.host)"
$sshBase = @(
    "-o", "BatchMode=yes",
    "-o", "IdentitiesOnly=yes",
    "-o", "StrictHostKeyChecking=yes",
    "-i", $identity
)

if ($Mode -eq "Status") {
    Invoke-External "ssh" ($sshBase + @($target, "/usr/local/sbin/quantbox-release status"))
    exit 0
}

if ($Mode -eq "Rollback") {
    Invoke-External "ssh" ($sshBase + @($target, "sudo -n /usr/local/sbin/quantbox-release rollback"))
    exit 0
}

if ($Mode -eq "Initialize") {
    $remoteDir = "/tmp/quantbox-release-init"
    Invoke-External "ssh" ($sshBase + @($target, "rm -rf $remoteDir && mkdir -m 700 $remoteDir"))
    $commit = (Get-ExternalText "git" @("-C", $repo, "rev-parse", "HEAD")).Trim()
    if ($commit -notmatch '^[0-9a-f]{40}$') { throw "Unexpected git commit: $commit" }
    $initArchive = Join-Path ([IO.Path]::GetTempPath()) "quantbox-release-init-$commit.tar.gz"
    try {
        if (Test-Path -LiteralPath $initArchive) { Remove-Item -LiteralPath $initArchive -Force }
        # Use committed Git bytes, exactly like a normal release archive. Directly
        # uploading a Windows checkout can change LF unit files to CRLF and make
        # the trusted policy hash disagree with the subsequent deployment.
        Invoke-External "git" @(
            "-C", $repo, "archive", "--format=tar.gz", "-o", $initArchive,
            $commit, "deploy/linux"
        )
        Invoke-External "scp" ($sshBase + @($initArchive, "${target}:${remoteDir}/init.tar.gz"))
        $extract = "tar -xzf $remoteDir/init.tar.gz -C $remoteDir --strip-components=2 && rm -f $remoteDir/init.tar.gz"
        Invoke-External "ssh" ($sshBase + @($target, $extract))
    } finally {
        if (Test-Path -LiteralPath $initArchive) { Remove-Item -LiteralPath $initArchive -Force }
    }
    Write-Host "One-time sudo initialization follows. It may ask once in this terminal." -ForegroundColor Yellow
    $init = "sudo /bin/bash $remoteDir/install_release_helper.sh $remoteDir/quantbox-release $remoteDir/quantbox-release.sudoers"
    & ssh @sshBase -t $target $init
    if ($LASTEXITCODE -ne 0) {
        throw "Initialization failed. If quantops has no sudo password, run the uploaded installer once from the Rainyun root console."
    }
    exit 0
}

Push-Location $repo
try {
    $commit = (Get-ExternalText "git" @("rev-parse", "HEAD")).Trim()
    if ($commit -notmatch '^[0-9a-f]{40}$') { throw "Unexpected git commit: $commit" }
    $short = $commit.Substring(0, 12)

    $statusText = Get-ExternalText "ssh" ($sshBase + @($target, "/usr/local/sbin/quantbox-release status"))
    $currentLine = ($statusText -split "`n" | Where-Object { $_ -match '^current=' } | Select-Object -First 1)
    $current = if ($currentLine) { $currentLine.Substring(8).Trim() } else { "LEGACY" }

    $scope = "all"
    if ($current -match '^[0-9a-f]{7,40}$') {
        & git cat-file -e "$current^{commit}" 2>$null
        if ($LASTEXITCODE -eq 0) {
            $changed = @(& git diff --name-only "$current..$commit")
            if ($LASTEXITCODE -ne 0) { throw "git diff failed" }
            $runtime = @($changed | Where-Object { $_ -match '^(quantbox/|requirements\.txt$|deploy/linux/)' })
            if ($runtime.Count -eq 0) {
                $scope = "none"
            } elseif (@($runtime | Where-Object { $_ -notmatch '^quantbox/web/' }).Count -eq 0) {
                $scope = "dashboard"
            }
        }
    }

    $dirty = @(& git status --short)
    if ($dirty.Count -gt 0) {
        Write-Host "Uncommitted files are NOT included; deployment always uses committed HEAD:" -ForegroundColor Yellow
        $dirty | ForEach-Object { Write-Host "  $_" }
    }

    $python = Join-Path $repo ".venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Local venv missing" }
    $baseTemp = Join-Path $repo "data\_tmp\deploy_release_$short"
    Invoke-External $python @(
        "-m", "pytest",
        "tests/test_deploy_linux_units.py", "tests/test_deploy_release_scripts.py",
        "-q", "-p", "no:cacheprovider", "--basetemp", $baseTemp
    )
    Invoke-External $python @("-m", "quantbox.cli", "qeval", "smoke")

    $stage = Join-Path (Split-Path $repo -Parent) "deploy_stage"
    New-Item -ItemType Directory -Force -Path $stage | Out-Null
    $archive = Join-Path $stage "quantbox-src-$commit.tar.gz"
    if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive -Force }
    Invoke-External "git" @("archive", "--format=tar.gz", "-o", $archive, $commit)
    $sha = Get-FileSha256 -Path $archive
    if ($sha -notmatch '^[0-9a-f]{64}$') { throw "Unexpected archive SHA256: $sha" }

    $remoteArchive = "/var/lib/quantbox/incoming/$(Split-Path $archive -Leaf)"
    Invoke-External "scp" ($sshBase + @($archive, "${target}:${remoteArchive}"))
    $remoteCommand = "sudo -n /usr/local/sbin/quantbox-release deploy $remoteArchive $sha $commit $scope"
    Invoke-External "ssh" ($sshBase + @($target, $remoteCommand))
    Write-Host "Quantbox deployment succeeded: $short (scope=$scope)" -ForegroundColor Green
} finally {
    Pop-Location
}
