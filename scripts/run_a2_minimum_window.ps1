$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repoRoot

$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Missing virtualenv interpreter: $python"
}

$logDir = Join-Path $repoRoot "logs"
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$logPath = Join-Path $logDir "run_a2_minimum_window-$stamp.log"
$target = "2026-07-28"

function Write-Step([string]$Text) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $Text"
    Write-Host $line
    Add-Content -LiteralPath $logPath -Value $line -Encoding UTF8
}

function Invoke-LoggedPython([string[]]$PythonArgs) {
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $python @PythonArgs 2>&1 |
            Tee-Object -FilePath $logPath -Append |
            ForEach-Object { Write-Host $_ }
        return [int]$LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousPreference
    }
}

Write-Step "A2 minimum-window runner started"
Write-Step "Log: $logPath"
Write-Step "Existing manifest is preserved; completed symbols are not downloaded again."

$refreshRc = 1
$maxAttempts = 6
for ($attempt = 1; $attempt -le $maxAttempts; $attempt++) {
    Write-Step "Refresh attempt $attempt/$maxAttempts (serial, unseen symbols first)"
    $refreshRc = Invoke-LoggedPython @(
        "scripts\refresh_ashare_daily.py",
        "--target", $target,
        "--chunk-size", "100"
    )
    Write-Step "Refresh attempt exit code: $refreshRc"
    if ($refreshRc -eq 0) {
        break
    }
    if ($attempt -lt $maxAttempts) {
        if ($refreshRc -eq 2) {
            Write-Step "Some symbols are still failed/unseen; retrying only remaining work."
        } else {
            Write-Step "Python exited abnormally; restarting from the atomic manifest."
        }
        Start-Sleep -Seconds 10
    }
}

if ($refreshRc -ne 0) {
    Write-Step "STOP: refresh did not reach an honest completion state."
    Write-Step "A2 was NOT started. Re-run later; do not delete the manifest."
    exit $refreshRc
}

Write-Step "Refresh gate passed. Starting frozen A2 protocol (no hand-entered parameters)."
$a2Rc = Invoke-LoggedPython @("-m", "quantbox.cli", "run-protocol", "A2")
Write-Step "A2 exit code: $a2Rc"

if ($a2Rc -eq 0) {
    Write-Step "A2 data gates passed. Verifying all immutable strict evidence."
    $verifyRc = Invoke-LoggedPython @(
        "-m", "quantbox.cli", "strict-evidence-verify"
    )
    Write-Step "Evidence verification exit code: $verifyRc"
    if ($verifyRc -ne 0) {
        exit $verifyRc
    }
} elseif ($a2Rc -eq 2) {
    Write-Step "A2 was honestly blocked by a data gate. Do not tune or rerun parameters."
} elseif ($a2Rc -eq 3) {
    Write-Step "A2 gates passed but evidence failed closed. Investigate; do not tune."
} else {
    Write-Step "A2 process failed unexpectedly. Inspect the log."
}

Write-Step "Runner finished. This five-day window is diagnostic only and never authorizes trading."
exit $a2Rc
