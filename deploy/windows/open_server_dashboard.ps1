[CmdletBinding()]
param(
    [int]$LocalPort = 18321,
    [switch]$NoBrowser
)

# 打开服务器面板（只读）：开一条 SSH 隧道（本机 $LocalPort -> 服务器 127.0.0.1:8321），
# 连通后用默认浏览器打开 M1 模拟交易页。这个窗口开着隧道就在，关掉窗口就断开。
# 服务器地址与钥匙沿用部署脚本的外置配置 %USERPROFILE%\.quantbox\rainyun-deploy.json，不写进仓库。
# 要在普通窗口里双击 open_server_dashboard.bat：管理员窗口拿不到 ssh-agent 里解锁好的钥匙。
# 本文件含中文，存为带 BOM 的 UTF-8，Windows PowerShell 5.1 才不会按 GBK 误读。

$ErrorActionPreference = "Stop"

$configPath = Join-Path $env:USERPROFILE ".quantbox\rainyun-deploy.json"
if (-not (Test-Path -LiteralPath $configPath -PathType Leaf)) {
    throw "找不到服务器配置 $configPath 。先双击 configure_quantbox_server.bat 配置一次。"
}
$cfg = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($cfg.host -notmatch '^[A-Za-z0-9._\[\]:-]+$') { throw "配置里的服务器地址不合法：$($cfg.host)" }
if ($cfg.user -ne "quantops") { throw "配置里的用户必须是 quantops" }
$identity = [Environment]::ExpandEnvironmentVariables([string]$cfg.identityFile)
if (-not (Test-Path -LiteralPath $identity -PathType Leaf)) { throw "找不到 SSH 钥匙：$identity" }
$target = "$($cfg.user)@$($cfg.host)"
$url = "http://127.0.0.1:${LocalPort}/#paper"

# 只有 Windows 自带的 OpenSSH 能用 ssh-agent 里解锁好的钥匙。
$ssh = Join-Path $env:WINDIR "System32\OpenSSH\ssh.exe"
if (-not (Test-Path -LiteralPath $ssh -PathType Leaf)) { $ssh = "ssh" }

function Test-LocalPort {
    param([int]$Port)
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $pending = $client.BeginConnect("127.0.0.1", $Port, $null, $null)
        if (-not $pending.AsyncWaitHandle.WaitOne(300)) { return $false }
        $client.EndConnect($pending)
        return $true
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

function Get-BeijingClock {
    $now = [TimeZoneInfo]::ConvertTimeBySystemTimeZoneId([DateTime]::UtcNow, "China Standard Time")
    $clock = $now.TimeOfDay
    $weekday = ($now.DayOfWeek -ne [DayOfWeek]::Saturday) -and ($now.DayOfWeek -ne [DayOfWeek]::Sunday)
    $closeHours = $weekday -and ($clock -ge [TimeSpan]"15:30") -and ($clock -lt [TimeSpan]"17:30")
    $morningHours = ($clock -ge [TimeSpan]"06:00") -and ($clock -lt [TimeSpan]"08:30")
    return [pscustomobject]@{ Text = $now.ToString("HH:mm"); Busy = ($closeHours -or $morningHours) }
}

# 服务器页面加载时会自动做“每日数据准备”，可能让服务器多跑一次 A 股补采。
# 交易日 15:30-17:30 与每天 06:00-08:30 正是定时任务在跑的时候，打开前先确认。
$clockNow = Get-BeijingClock
Write-Host "北京时间 $($clockNow.Text)"
if ($clockNow.Busy -and -not $NoBrowser) {
    Write-Host "现在是服务器跑 A 股数据任务的时段。打开页面可能让服务器多跑一次 A 股补采，和定时任务撞在一起。" -ForegroundColor Yellow
    $answer = Read-Host "仍要打开吗？输入 y 回车继续，直接回车取消"
    if ($answer -notmatch '^\s*[yY]') {
        Write-Host "已取消，没有连接服务器。"
        exit 0
    }
}

if (Test-LocalPort $LocalPort) {
    Write-Host "本机端口 $LocalPort 已有程序在监听，多半是之前打开的隧道窗口还开着，直接用它就行。"
    Write-Host "页面：$url"
    if (-not $NoBrowser) { Start-Process $url }
    exit 0
}

$sshArgs = "-o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes " +
    "-o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 " +
    "-o ConnectTimeout=20 -i `"$identity`" -N -L ${LocalPort}:127.0.0.1:8321 $target"
Write-Host "正在连接服务器 $target ..."
$proc = Start-Process -FilePath $ssh -ArgumentList $sshArgs -NoNewWindow -PassThru
$null = $proc.Handle  # Windows PowerShell 要先取过句柄，退出后才读得到 ExitCode

$ready = $false
for ($i = 0; $i -lt 50; $i++) {
    if ($proc.HasExited) { break }
    if (Test-LocalPort $LocalPort) { $ready = $true; break }
    Start-Sleep -Milliseconds 400
}
if (-not $ready) {
    if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
    Write-Host "隧道没有建起来（ssh 退出码 $($proc.ExitCode)）。" -ForegroundColor Red
    Write-Host "请确认是在普通窗口里双击的（不是“以管理员身份运行”），并且网络能连到服务器。还不行就把这个窗口截图发给助手。" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "已连通。M1 模拟交易页：$url" -ForegroundColor Green
Write-Host "控制台首页：http://127.0.0.1:${LocalPort}/"
Write-Host "看完直接关掉这个窗口，隧道随之断开。"
if (-not $NoBrowser) { Start-Process $url }
$proc.WaitForExit()
Write-Host "隧道已断开（ssh 退出码 $($proc.ExitCode)）。"
exit 0
