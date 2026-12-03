[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$configDir = Join-Path $env:USERPROFILE ".quantbox"
$configPath = Join-Path $configDir "rainyun-deploy.json"
$defaultKey = Join-Path $env:USERPROFILE ".ssh\quantbox_rainyun"

$hostName = Read-Host "Rainyun server IP or SSH host alias"
if ($hostName -notmatch '^[A-Za-z0-9._\[\]:-]+$') {
    throw "Invalid host name"
}
$keyInput = Read-Host "SSH private key [$defaultKey]"
$keyPath = if ([string]::IsNullOrWhiteSpace($keyInput)) { $defaultKey } else { $keyInput }
$keyPath = [Environment]::ExpandEnvironmentVariables($keyPath)
if (-not (Test-Path -LiteralPath $keyPath -PathType Leaf)) {
    throw "SSH key not found: $keyPath"
}

New-Item -ItemType Directory -Force -Path $configDir | Out-Null
@{
    host = $hostName
    user = "quantops"
    identityFile = (Resolve-Path -LiteralPath $keyPath).Path
} | ConvertTo-Json | Set-Content -LiteralPath $configPath -Encoding UTF8

Write-Host "Saved: $configPath" -ForegroundColor Green
Write-Host "No password or private-key content was stored in the repository."
