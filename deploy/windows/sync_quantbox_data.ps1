[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$configPath = Join-Path $env:USERPROFILE ".quantbox\rainyun-deploy.json"
$syncRoot = Join-Path $repo "data\sync"
$incoming = Join-Path $syncRoot "incoming"
$sftpBatchSize = 200

function Invoke-External {
    param([string]$File, [string[]]$Arguments)
    & $File @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$File failed with exit code $LASTEXITCODE"
    }
}

function Invoke-SftpBatch {
    param([string[]]$Arguments)
    # OpenSSH sftp echoes every command from a batch file even with -q. Capture
    # successful output so daily logs retain only batch-level progress; replay
    # the complete native diagnostic before failing if transport returns nonzero.
    $diagnostic = & sftp @Arguments 2>&1
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        $diagnostic | ForEach-Object { Write-Host $_ }
        throw "sftp failed with exit code $exitCode"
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

function Assert-SafeRelativePath {
    param([string]$Relative)
    if (-not $Relative -or $Relative -notmatch '^[A-Za-z0-9][A-Za-z0-9._/-]*$') {
        throw "Unsafe manifest path: $Relative"
    }
    $parts = @($Relative -split '/')
    if ($parts.Count -eq 0 -or @($parts | Where-Object { -not $_ -or $_ -in @('.', '..') }).Count -gt 0) {
        throw "Unsafe manifest path: $Relative"
    }
}

if (-not (Test-Path -LiteralPath $configPath -PathType Leaf)) {
    throw "Deployment config missing. Run configure_quantbox_server.bat once."
}
$cfg = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($cfg.host -notmatch '^[A-Za-z0-9._\[\]:-]+$') { throw "Invalid host in config" }
if ($cfg.user -ne "quantops") { throw "Data sync user must be quantops" }
$identity = [Environment]::ExpandEnvironmentVariables([string]$cfg.identityFile)
if (-not (Test-Path -LiteralPath $identity -PathType Leaf)) { throw "SSH key missing: $identity" }
$target = "$($cfg.user)@$($cfg.host)"
$sshBase = @(
    "-o", "BatchMode=yes",
    "-o", "IdentitiesOnly=yes",
    "-o", "StrictHostKeyChecking=yes",
    "-i", $identity
)

$python = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Local venv missing" }
$commit = (Get-ExternalText "git" @("-C", $repo, "rev-parse", "HEAD")).Trim()
if ($commit -notmatch '^[0-9a-f]{40}$') { throw "Unexpected git commit: $commit" }
$runId = [guid]::NewGuid().ToString("N").ToLowerInvariant()

New-Item -ItemType Directory -Force -Path $incoming | Out-Null
$remoteFreeze = "/tmp/quantbox-public-sync-$runId"
$remoteManifest = "$remoteFreeze/sync_manifest.json"
$localManifest = Join-Path $incoming "sync_manifest_$commit.json"
$remoteRepo = "/opt/quantbox/current"
$remoteData = $remoteFreeze
$freezeCreated = $false

Push-Location -LiteralPath $repo
try {
    $generate = "cd $remoteRepo && $remoteRepo/.venv/bin/python -m quantbox.cli data-sync freeze --output-root $remoteFreeze --source rainyun-public-data"
    $freezeCreated = $true
    Invoke-External "ssh" ($sshBase + @($target, $generate))
    Invoke-External "scp" ($sshBase + @("${target}:${remoteManifest}", $localManifest))

    $manifest = Get-Content -LiteralPath $localManifest -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($manifest.schema_version -ne 1 -or $manifest.kind -ne "quantbox-public-data-sync") {
        throw "Unexpected sync manifest schema/kind"
    }
    if ([string]$manifest.snapshot_sha256 -notmatch '^[0-9a-f]{64}$') {
        throw "Invalid snapshot SHA-256"
    }
    if (-not $manifest.files -or @($manifest.files).Count -eq 0) {
        throw "Sync manifest has no closed files"
    }
    foreach ($entry in @($manifest.files)) {
        Assert-SafeRelativePath ([string]$entry.path)
        if ([string]$entry.sha256 -notmatch '^[0-9a-f]{64}$') { throw "Invalid file SHA-256" }
        if ([long]$entry.bytes -lt 0) { throw "Invalid file size" }
    }

    $preparedText = Get-ExternalText $python @(
        "-m", "quantbox.cli", "data-sync", "prepare-staging",
        "--manifest", $localManifest, "--sync-root", $syncRoot
    )
    $prepared = $preparedText | ConvertFrom-Json
    $staging = [IO.Path]::GetFullPath([string]$prepared.staging)
    $managedStaging = [IO.Path]::GetFullPath((Join-Path $syncRoot "staging"))
    if (-not $staging.StartsWith($managedStaging + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Prepared staging escaped managed sync root"
    }

    $missing = @($prepared.missing)
    for ($batchStart = 0; $batchStart -lt $missing.Count; $batchStart += $sftpBatchSize) {
        $batchEnd = [Math]::Min($batchStart + $sftpBatchSize, $missing.Count)
        $batchPath = Join-Path $incoming "sftp_batch_${commit}_${batchStart}.txt"
        $commands = [Collections.Generic.List[string]]::new()
        $commands.Add("cd $remoteData")
        $records = [Collections.Generic.List[object]]::new()

        try {
            for ($index = $batchStart; $index -lt $batchEnd; $index += 1) {
                $relative = [string]$missing[$index]
                Assert-SafeRelativePath $relative
                $entry = @($manifest.files | Where-Object { $_.path -eq $relative })
                if ($entry.Count -ne 1) { throw "Manifest path lookup is not unique: $relative" }
                $entry = $entry[0]
                $localRelative = $relative.Replace('/', [IO.Path]::DirectorySeparatorChar)
                $localFile = [IO.Path]::GetFullPath((Join-Path $staging $localRelative))
                if (-not $localFile.StartsWith($staging + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
                    throw "Local target escaped staging: $relative"
                }
                $parent = Split-Path -Parent $localFile
                New-Item -ItemType Directory -Force -Path $parent | Out-Null
                $partial = "$localFile.partial"
                if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial -Force }

                # OpenSSH sftp accepts forward slashes for local Windows paths.  The
                # repository may contain spaces, so quote it; quotes/newlines are not
                # representable in this deliberately narrow batch-file contract.
                $sftpLocal = $partial.Replace('\', '/')
                if ($sftpLocal.IndexOf('"') -ge 0 -or $sftpLocal.IndexOf("`r") -ge 0 -or $sftpLocal.IndexOf("`n") -ge 0) {
                    throw "Unsafe local SFTP path: $partial"
                }
                $commands.Add("get `"$relative`" `"$sftpLocal`"")
                $records.Add([pscustomobject]@{
                    Relative = $relative
                    LocalFile = $localFile
                    Partial = $partial
                    Bytes = [long]$entry.bytes
                    Sha256 = [string]$entry.sha256
                })
            }

            # A single authenticated SFTP session per batch avoids one SSH handshake
            # per tiny liquidation file.  Files still land as .partial and are not
            # promoted until every byte count and SHA-256 has passed locally.
            [IO.File]::WriteAllLines(
                $batchPath,
                $commands.ToArray(),
                [Text.UTF8Encoding]::new($false)
            )
            Write-Host "[$($batchStart + 1)-$batchEnd/$($missing.Count)] downloading in one SFTP session"
            Invoke-SftpBatch ((@("-q", "-b", $batchPath) + $sshBase + @($target)))

            foreach ($record in $records) {
                $downloaded = Get-Item -LiteralPath $record.Partial
                $digest = (Get-FileHash -LiteralPath $record.Partial -Algorithm SHA256).Hash.ToLowerInvariant()
                if ($downloaded.Length -ne $record.Bytes -or $digest -ne $record.Sha256) {
                    Remove-Item -LiteralPath $record.Partial -Force
                    throw "Downloaded file failed size/SHA-256 verification: $($record.Relative)"
                }
                Move-Item -LiteralPath $record.Partial -Destination $record.LocalFile -Force
            }
            Write-Host "[$batchEnd/$($missing.Count)] verified and promoted"
        } finally {
            if (Test-Path -LiteralPath $batchPath) { Remove-Item -LiteralPath $batchPath -Force }
        }
    }

    Invoke-External $python @(
        "-m", "quantbox.cli", "data-sync", "verify-staging", "--staging", $staging
    )
    Invoke-External $python @(
        "-m", "quantbox.cli", "data-sync", "import-staging",
        "--staging", $staging, "--sync-root", $syncRoot
    )
    Write-Host "Quantbox public-data sync succeeded: $($manifest.snapshot_sha256.Substring(0, 12))" -ForegroundColor Green
} finally {
    try {
        if (Test-Path -LiteralPath $localManifest) { Remove-Item -LiteralPath $localManifest -Force }
        if ($freezeCreated) {
            $discard = "cd $remoteRepo && $remoteRepo/.venv/bin/python -m quantbox.cli data-sync discard-freeze --output-root $remoteFreeze"
            & ssh @sshBase $target $discard 2>$null
            if ($LASTEXITCODE -ne 0) { Write-Warning "Remote frozen snapshot cleanup did not complete" }
        }
    } finally {
        Pop-Location
    }
}
