[CmdletBinding()]
param(
    [ValidateSet("Install", "Check", "Disable")]
    [string]$Mode = "Check"
)

# 公网只读页（不要密码，拿到链接的人都能看模拟交易页；看不到其它页面，也不能触发任何任务）。
#   Install：把本地已提交的 deploy/linux/public_entrance 打包上传，先免密只读预检，再开 ssh -t 运行
#            sudo /bin/bash install_public_entrance.sh install（只在这个窗口输一次 sudo 密码），最后自动 Check。
#   Check：  不用 SSH，从本机检查网页、白名单、跳转和证书。
#   Disable：同样上传后 sudo 运行 disable：停用 Caddy，公网页随即打不开。
# 服务器地址与钥匙沿用 %USERPROFILE%\.quantbox\rainyun-deploy.json；公网主机名存在
# %USERPROFILE%\.quantbox\public-entrance.json（{"publicHost": "..."}），都不写进仓库。
# 要在普通窗口里双击 bat，不要“以管理员身份运行”：管理员窗口拿不到 ssh-agent 里解锁好的钥匙。
# 本文件含中文，存为带 BOM 的 UTF-8，Windows PowerShell 5.1 才不会按 GBK 误读。

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$configDir = Join-Path $env:USERPROFILE ".quantbox"
$configPath = Join-Path $configDir "rainyun-deploy.json"
$publicPath = Join-Path $configDir "public-entrance.json"
$remoteDir = "/tmp/quantbox-public-entrance"
$hostPattern = '^(?=.{4,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$'
$octet = '(25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])'
$ipv4Pattern = '^' + $octet + '\.' + $octet + '\.' + $octet + '\.' + $octet + '$'

# 只有 Windows 自带的 OpenSSH 能用 ssh-agent 里解锁好的钥匙。
$ssh = Join-Path $env:WINDIR "System32\OpenSSH\ssh.exe"
if (-not (Test-Path -LiteralPath $ssh -PathType Leaf)) { $ssh = "ssh" }
$scp = Join-Path $env:WINDIR "System32\OpenSSH\scp.exe"
if (-not (Test-Path -LiteralPath $scp -PathType Leaf)) { $scp = "scp" }
$curl = Join-Path $env:WINDIR "System32\curl.exe"
if (-not (Test-Path -LiteralPath $curl -PathType Leaf)) { $curl = "curl.exe" }

function Invoke-External {
    param([string]$File, [string[]]$Arguments)
    # 输出直接显示，不混进调用方函数的返回值
    & $File @Arguments | Out-Host
    if ($LASTEXITCODE -ne 0) {
        throw "$File 失败，退出码 $LASTEXITCODE"
    }
}

function Read-ServerConfig {
    param([switch]$NeedKey)
    if (-not (Test-Path -LiteralPath $configPath -PathType Leaf)) {
        throw "找不到服务器配置 $configPath 。先双击 configure_quantbox_server.bat 配置一次。"
    }
    $cfg = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $ip = [string]$cfg.host
    if ($ip -cnotmatch $ipv4Pattern) { throw "rainyun-deploy.json 里的 host 要是服务器的 IPv4 地址，现在是：$ip" }
    if ($cfg.user -ne "quantops") { throw "配置里的用户必须是 quantops" }
    $identity = [Environment]::ExpandEnvironmentVariables([string]$cfg.identityFile)
    if ($NeedKey -and -not (Test-Path -LiteralPath $identity -PathType Leaf)) { throw "找不到 SSH 钥匙：$identity" }
    return [pscustomobject]@{ Ip = $ip; Target = "quantops@$ip"; Identity = $identity }
}

function Get-PublicHost {
    param([switch]$Ask)
    $value = ""
    if (Test-Path -LiteralPath $publicPath -PathType Leaf) {
        $value = [string](Get-Content -LiteralPath $publicPath -Raw -Encoding UTF8 | ConvertFrom-Json).publicHost
    }
    if ([string]::IsNullOrWhiteSpace($value)) {
        if (-not $Ask) { throw "找不到公网主机名配置 $publicPath 。先双击 install_public_entrance.bat。" }
        $value = Read-Host "公网主机名（例如 trade.example.com）"
    }
    $value = $value.Trim().ToLowerInvariant()
    if ($value -cnotmatch $hostPattern) { throw "主机名不合法：$value（要完整的域名，不能是 IP）" }
    if ($Ask) {
        New-Item -ItemType Directory -Force -Path $configDir | Out-Null
        @{ publicHost = $value } | ConvertTo-Json | Set-Content -LiteralPath $publicPath -Encoding UTF8
    }
    return $value
}

function Resolve-ViaDoh {
    param([string]$Name)
    $answers = @{}
    $sources = @(
        @{ Name = "cloudflare-dns.com"; Url = "https://cloudflare-dns.com/dns-query?name=$Name&type=A"; Headers = @{ accept = "application/dns-json" } },
        @{ Name = "dns.google"; Url = "https://dns.google/resolve?name=$Name&type=A"; Headers = @{} },
        @{ Name = "dns.alidns.com"; Url = "https://dns.alidns.com/resolve?name=$Name&type=1"; Headers = @{} }
    )
    foreach ($s in $sources) {
        try {
            $r = Invoke-RestMethod -Uri $s.Url -Headers $s.Headers -TimeoutSec 10
            if ($r.Status -ne 0) {
                $answers[$s.Name] = @()
                continue
            }
            $answers[$s.Name] = @($r.Answer | Where-Object { $_.type -eq 1 } | ForEach-Object { [string]$_.data })
        } catch {
            Write-Host "  DoH 查询失败：$($s.Name)（$($_.Exception.Message)）" -ForegroundColor DarkYellow
        }
    }
    return $answers
}

# 返回 $null 表示解析正确，否则返回原因
function Test-DnsPointsTo {
    param([string]$Name, [string]$Ip)
    $answers = Resolve-ViaDoh $Name
    if ($answers.Count -eq 0) { return "三个 DoH 服务都查不了，无法确认 $Name 指向服务器" }
    foreach ($k in @($answers.Keys)) {
        $got = @($answers[$k] | Sort-Object -Unique)
        if ($got.Count -ne 1 -or $got[0] -ne $Ip) {
            return "$Name 在 $k 上解析到 [$($got -join ', ')]，不是服务器 $Ip"
        }
    }
    return $null
}

function Get-SshBase {
    param($Server)
    return @(
        "-o", "BatchMode=yes",
        "-o", "IdentitiesOnly=yes",
        "-o", "StrictHostKeyChecking=yes",
        "-o", "ConnectTimeout=20",
        "-i", $Server.Identity
    )
}

# 用 git archive 取已提交的字节（LF），上传并解到 $remoteDir
function Send-Kit {
    param($Server, [string[]]$SshBase)
    $commit = (& git -C $repo rev-parse HEAD | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or $commit -notmatch '^[0-9a-f]{40}$') { throw "读不到本地 git 提交" }
    $dirty = @(& git -C $repo status --short -- deploy/linux/public_entrance)
    if ($dirty.Count -gt 0) {
        Write-Host "注意：deploy/linux/public_entrance 有未提交的改动；上传的是已提交的版本。" -ForegroundColor Yellow
    }
    $archive = Join-Path ([IO.Path]::GetTempPath()) "quantbox-public-entrance-$commit.tar.gz"
    try {
        if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive -Force }
        Invoke-External "git" @("-C", $repo, "archive", "--format=tar.gz", "-o", $archive, $commit, "deploy/linux/public_entrance")
        Invoke-External $ssh ($SshBase + @($Server.Target, "rm -rf $remoteDir && mkdir -m 700 $remoteDir"))
        Invoke-External $scp ($SshBase + @($archive, "$($Server.Target):$remoteDir/kit.tar.gz"))
        $extract = "tar -xzf $remoteDir/kit.tar.gz -C $remoteDir --strip-components=3 && rm -f $remoteDir/kit.tar.gz" +
            " && test -f $remoteDir/install_public_entrance.sh && test -f $remoteDir/Caddyfile.template"
        Invoke-External $ssh ($SshBase + @($Server.Target, $extract))
    } finally {
        if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive -Force }
    }
    return $commit
}

function Remove-Kit {
    param($Server, [string[]]$SshBase)
    & $ssh @SshBase $Server.Target "rm -rf $remoteDir" | Out-Null
}

# curl.exe 一次请求：-s 不往 stderr 写东西；返回状态码、退出码和正文
function Invoke-Curl {
    param([string[]]$CurlArgs)
    $tmp = [IO.Path]::GetTempFileName()
    try {
        $code = (& $curl -s -o $tmp -w "%{http_code}" --max-time 20 @CurlArgs | Out-String).Trim()
        $exit = $LASTEXITCODE
        $body = [IO.File]::ReadAllText($tmp, [Text.Encoding]::UTF8)
        return [pscustomobject]@{ Code = $code; Exit = $exit; Body = $body }
    } finally {
        Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
    }
}

function Get-RemoteCertificate {
    param([string]$PublicHost, [string]$Ip)
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $pending = $client.BeginConnect($Ip, 443, $null, $null)
        if (-not $pending.AsyncWaitHandle.WaitOne(15000)) { throw "连接 ${Ip}:443 超时" }
        $client.EndConnect($pending)
        # 只取证书的细节；证书链是否可信由上面不带 -k 的 curl 请求验证
        $accept = [System.Net.Security.RemoteCertificateValidationCallback] { param($s, $c, $ch, $e) return $true }
        $ssl = New-Object System.Net.Security.SslStream($client.GetStream(), $false, $accept)
        try {
            $ssl.AuthenticateAsClient($PublicHost)
            return New-Object System.Security.Cryptography.X509Certificates.X509Certificate2($ssl.RemoteCertificate)
        } finally {
            $ssl.Dispose()
        }
    } finally {
        $client.Close()
    }
}

function Invoke-Check {
    param([string]$PublicHost, [string]$Ip)
    $results = New-Object System.Collections.Generic.List[object]
    $base = "https://$PublicHost"
    # 证书链照常校验；不查吊销列表（本机连不上 CRL 地址时 Windows 的 curl 会误报失败）
    $tls = @("--ssl-no-revoke", "--resolve", "${PublicHost}:443:${Ip}")
    Write-Host "检查 https://$PublicHost/ （直连服务器 $Ip，不带任何凭据）..."

    $dns = Test-DnsPointsTo $PublicHost $Ip
    $results.Add([pscustomobject]@{ Ok = ($null -eq $dns); Name = "域名解析指向服务器"; Detail = $(if ($dns) { $dns } else { "$PublicHost -> $Ip" }) })

    $r = Invoke-Curl ($tls + @("$base/"))
    $results.Add([pscustomobject]@{ Ok = ($r.Code -eq "200" -and $r.Body.Contains('data-qb-access="public"')); Name = "GET / 是公网版模拟交易页"; Detail = "HTTP $($r.Code)" })

    $r = Invoke-Curl ($tls + @("$base/api/paper-trading"))
    $paperOk = $false
    if ($r.Code -eq "200") {
        try { $paperOk = $null -ne ($r.Body | ConvertFrom-Json).schema_version } catch { $paperOk = $false }
    }
    $results.Add([pscustomobject]@{ Ok = $paperOk; Name = "GET /api/paper-trading 有数据"; Detail = "HTTP $($r.Code)" })

    $r = Invoke-Curl ($tls + @("$base/static/js/paper.js"))
    $results.Add([pscustomobject]@{ Ok = ($r.Code -eq "200"); Name = "GET /static/js/paper.js"; Detail = "HTTP $($r.Code)" })

    foreach ($path in @("/api/holdings", "/static/js/tasks.js", "/docs")) {
        $r = Invoke-Curl ($tls + @("$base$path"))
        $results.Add([pscustomobject]@{ Ok = ($r.Code -eq "403"); Name = "GET $path 被拒"; Detail = "HTTP $($r.Code)，应为 403" })
    }
    foreach ($path in @("/api/tasks/run?kind=screen", "/api/paper-trading")) {
        # 不传空字符串参数：Windows PowerShell 5.1 会把它丢掉，--data 就吞掉了后面的网址
        $r = Invoke-Curl ($tls + @("-X", "POST", "--data", "qbcheck=1", "$base$path"))
        $results.Add([pscustomobject]@{ Ok = ($r.Code -eq "403"); Name = "POST $path 被拒"; Detail = "HTTP $($r.Code)，应为 403" })
    }

    $redir = (& $curl -s -o NUL -w "%{http_code} %{redirect_url}" --max-time 20 --resolve "${PublicHost}:80:${Ip}" "http://$PublicHost/" | Out-String).Trim()
    $results.Add([pscustomobject]@{ Ok = ($redir -eq "301 https://$PublicHost/"); Name = "http 跳到 https"; Detail = $redir })

    $r = Invoke-Curl @("http://$Ip/")
    $results.Add([pscustomobject]@{ Ok = ($r.Code -eq "000" -and $r.Body.Length -eq 0); Name = "直接用 IP 的 http 被断开"; Detail = "HTTP $($r.Code)，curl 退出码 $($r.Exit)" })
    $r = Invoke-Curl @("-k", "https://$Ip/")
    $results.Add([pscustomobject]@{ Ok = ($r.Code -eq "000" -and $r.Body.Length -eq 0); Name = "直接用 IP 的 https 拿不到页面"; Detail = "HTTP $($r.Code)，curl 退出码 $($r.Exit)" })

    try {
        $cert = Get-RemoteCertificate $PublicHost $Ip
        $sanExt = $cert.Extensions | Where-Object { $_.Oid.Value -eq "2.5.29.17" } | Select-Object -First 1
        $sans = @()
        if ($sanExt) {
            $sans = @(($sanExt.Format($false) -split '[,\r\n]+') | ForEach-Object { ($_ -split '=', 2)[-1].Trim() } | Where-Object { $_ })
        }
        $left = ($cert.NotAfter - (Get-Date)).TotalDays
        $life = ($cert.NotAfter - $cert.NotBefore).TotalDays
        $need = [Math]::Max(7, 0.25 * $life)
        $results.Add([pscustomobject]@{ Ok = ($cert.Issuer -match "Let's Encrypt"); Name = "证书由 Let's Encrypt 签发"; Detail = $cert.Issuer })
        $results.Add([pscustomobject]@{ Ok = ($sans.Count -eq 1 -and $sans[0] -eq $PublicHost); Name = "证书只写了这个主机名"; Detail = ($sans -join ", ") })
        $detail = "{0:yyyy-MM-dd} 到期，还剩 {1:N1} 天（低于 {2:N1} 天算不合格）" -f $cert.NotAfter, $left, $need
        $results.Add([pscustomobject]@{ Ok = ($left -ge $need); Name = "证书剩余天数"; Detail = $detail })
    } catch {
        $results.Add([pscustomobject]@{ Ok = $false; Name = "读取证书"; Detail = $_.Exception.Message })
    }

    $failed = 0
    foreach ($item in $results) {
        if ($item.Ok) {
            Write-Host ("  通过  {0}：{1}" -f $item.Name, $item.Detail) -ForegroundColor Green
        } else {
            Write-Host ("  失败  {0}：{1}" -f $item.Name, $item.Detail) -ForegroundColor Red
            $failed++
        }
    }
    return $failed
}

$prevEncoding = $null
try {
    # 服务器脚本输出 UTF-8 中文：让 ssh 共用的控制台按 UTF-8 显示（输出被重定向时没有控制台，跳过）
    try {
        $prevEncoding = [Console]::OutputEncoding
        [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
    } catch {
        $prevEncoding = $null
    }

    if ($Mode -eq "Check") {
        $server = Read-ServerConfig
        $publicHost = Get-PublicHost
        $failed = Invoke-Check $publicHost $server.Ip
        if ($failed -gt 0) {
            Write-Host "有 $failed 项没通过。把这个窗口截图发给助手。" -ForegroundColor Red
            exit 1
        }
        Write-Host "全部通过：https://$publicHost/" -ForegroundColor Green
        exit 0
    }

    if ($Mode -eq "Disable") {
        $server = Read-ServerConfig -NeedKey
        $sshBase = Get-SshBase $server
        Write-Host "关闭公网只读页：停用服务器上的 Caddy，之后链接打不开；控制台和数据采集不受影响。"
        $answer = Read-Host "确定要关闭吗？输入 y 回车继续，直接回车取消"
        if ($answer -notmatch '^\s*[yY]') {
            Write-Host "已取消，没有连接服务器。"
            exit 0
        }
        $null = Send-Kit $server $sshBase
        try {
            Write-Host "下面会让你输入一次 sudo 密码（服务器 quantops 用户的密码，输入时不显示）。" -ForegroundColor Yellow
            & $ssh @sshBase -t $server.Target "sudo /bin/bash $remoteDir/install_public_entrance.sh disable"
            $rc = $LASTEXITCODE
        } finally {
            Remove-Kit $server $sshBase
        }
        if ($rc -ne 0) { throw "没能关闭（退出码 $rc）。把这个窗口截图发给助手。" }
        Write-Host "公网只读页已关闭。要重新打开，双击 install_public_entrance.bat。" -ForegroundColor Green
        exit 0
    }

    # Install
    $server = Read-ServerConfig -NeedKey
    $publicHost = Get-PublicHost -Ask
    $sshBase = Get-SshBase $server
    Write-Host "开通公网只读页 https://$publicHost/ ：不要密码，拿到链接的人都能看模拟交易页。"
    Write-Host "1/4 检查域名解析 ..."
    $dns = Test-DnsPointsTo $publicHost $server.Ip
    if ($dns) { throw "$dns。先在 Cloudflare 把 $publicHost 的 A 记录指向服务器（仅 DNS，不开代理）。" }
    Write-Host "  $publicHost -> $($server.Ip)"
    Write-Host "2/4 上传安装件（本地已提交的版本）..."
    $commit = Send-Kit $server $sshBase
    Write-Host "  提交 $($commit.Substring(0, 12))"
    $rc = 1
    try {
        Write-Host "3/4 只读预检（不需要密码，不改服务器）..."
        $pre = "bash $remoteDir/install_public_entrance.sh preflight $remoteDir/Caddyfile.template $publicHost $($server.Ip)"
        Invoke-External $ssh ($sshBase + @($server.Target, $pre))
        Write-Host ""
        Write-Host "4/4 安装 Caddy 并开通。下面会让你输入一次 sudo 密码（服务器 quantops 用户的密码，输入时不显示）。" -ForegroundColor Yellow
        $inst = "sudo /bin/bash $remoteDir/install_public_entrance.sh install $remoteDir/Caddyfile.template $publicHost $($server.Ip)"
        & $ssh @sshBase -t $server.Target $inst
        $rc = $LASTEXITCODE
    } finally {
        Remove-Kit $server $sshBase
    }
    if ($rc -ne 0) {
        throw "安装没有完成（退出码 $rc）。服务器上的 Caddy 已停用，没有对外开放任何页面。把这个窗口截图发给助手。"
    }
    Write-Host ""
    Write-Host "服务器自检通过，再从本机检查一遍 ..." -ForegroundColor Green
    $failed = Invoke-Check $publicHost $server.Ip
    if ($failed -gt 0) {
        Write-Host "本机检查有 $failed 项没通过（服务器自检已通过，可能是本机网络）。把这个窗口截图发给助手。" -ForegroundColor Red
        exit 1
    }
    Write-Host "已开通：https://$publicHost/ 把这个链接发给别人就能看。" -ForegroundColor Green
    exit 0
} finally {
    if ($null -ne $prevEncoding) {
        try { [Console]::OutputEncoding = $prevEncoding } catch { }
    }
}
