# Quantbox 雨云一键更新

这组脚本解决“每次改完都要在 SSH 面板手敲部署命令”的问题。日常发布只需双击；服务器 IP 和私钥路径保存在 Windows 用户目录，不写进仓库，私钥内容和密码从不上传。

## 只做一次

1. 双击 `configure_quantbox_server.bat`，输入雨云服务器 IP（或 SSH alias）。私钥直接回车会使用 `%USERPROFILE%\.ssh\quantbox_rainyun`。
2. 双击 `initialize_quantbox_updater.bat`。它从本地已提交的 `HEAD` 打包并安装 root 所有的发布助手、可信 systemd 单元包和最小 sudoers 规则；不会混入未提交文件，也不会切代码、启动或重启服务。
3. 如果 `quantops` 没有 sudo 密码，第 2 步会安全失败。此时只需在雨云的 root 控制台执行一次：

   ```bash
   /bin/bash /tmp/quantbox-release-init/install_release_helper.sh \
     /tmp/quantbox-release-init/quantbox-release \
     /tmp/quantbox-release-init/quantbox-release.sudoers
   ```

4. 回到 Windows，双击 `update_quantbox_server.bat` 完成第一次原子迁移。

## 以后每次更新

代码修改完成并提交到本地 Git 后，双击 `update_quantbox_server.bat`。脚本会：

- 只打包已提交的 `HEAD`，未提交文件不会混入服务器；
- 本地先跑部署专项测试和 `qeval smoke`；
- 校验 SSH host key、源码 SHA256、压缩包路径/属主/大小/内容；
- 服务器创建独立 release，共享原有 `data/logs/reports`，依赖没变则复用 venv；
- 以 `quantbox` 用户再次跑服务端测试和 smoke；
- 测试通过后原子切换 `/opt/quantbox/current`，按变更范围重启并检查 dashboard/timer/watch；
- 任一步失败保持旧版，切换后的健康检查失败则自动恢复旧版。

双击 `status_quantbox_server.bat` 可看当前和上一版本；确需回退时双击 `rollback_quantbox_server.bat`。回退会交换当前/上一版本，因此可再次双击恢复。

## 只读同步服务器公开数据

发布包含 `data-sync` 命令的版本后，可双击 `sync_quantbox_data.bat`。它复用同一份外置 SSH 配置，但方向固定为
服务器 → 本地：服务器先把已闭合且审计通过的公开数据物理冻结到带 marker 的临时目录，再基于冻结字节生成
SHA-256 manifest（避免累计文件在传输中变化）；本地先从 last-good 快照硬链接
复用相同内容，只下载新增/变化文件到受管 staging。每个文件先落 `.partial`，尺寸和 SHA-256 一致后才原子改名；
整批再次通过 Python 协议校验后，才原子激活到 `data/sync/snapshots/<snapshot_sha256>/` 并更新
`data/sync/current.json`。失败或中断不会覆盖上一份 current，重跑可断点续传。
大量小文件使用持久 SFTP 分批传输（每批 200 个），避免为每个文件重复 SSH 握手；每个文件仍先落
`.partial` 并逐一核对大小/SHA-256，任一批失败都不会激活不完整快照。成功时只保留批次级进度，
SFTP 的逐命令诊断仅在失败时回放。

同步不会上传本地数据，不会覆盖现有 `data/ashare` / `data/crypto_perp`，不会复制活动 JSONL WAL，不会同步账户、
持仓、API key、模型、日志或未提交文件，也不会删除服务器数据。Binance 强平的当前 UTC 日 JSONL 与
`liquidations_ws/_stream/{health,provenance,blind_windows}` 始终排除；已过去 UTC 日的 JSONL 经过逐行
结构审计后，会以 `binance_liquidation_cumulative` 的 manifest entry 回拉。该 entry 是 manifest 时刻冻结的
采样流快照（不是完整 tape），同路径后续只允许行数增加，不允许缩水。历史 PIT/事件文件若没有成功 sidecar，
不会被追认；从此版本开始，新成功快照会自动生成 sidecar，待下一自然日闭合后进入 manifest。
2026-08-21 已完成 Binance 首次回流：快照共 2870 个文件、66,790,607 bytes，其中
`binance_liquidation_cumulative` 占 1700 个；当前日文件和 `_stream` 状态文件均为 0。
后续重复运行仍会复用 last-good 快照，只拉取新增或变化文件。

## 查看服务器面板

双击 `open_server_dashboard.bat`，要在普通窗口里双击，不要“以管理员身份运行”：管理员窗口拿不到 ssh-agent 里解锁好的钥匙。

- 它沿用同一份外置 SSH 配置，开一条隧道（本机 18321 → 服务器 `127.0.0.1:8321`），连通后用默认浏览器打开 `http://127.0.0.1:18321/#paper`（M1 模拟交易页）。
- 窗口开着隧道就在，关掉窗口即断开。
- 本地端口用 18321，避开本机自己的控制台（8321）。端口已被占用时，多半是之前的隧道窗口还开着，脚本会直接打开页面。
- 服务器页面加载时会自动做每日数据准备，可能让服务器多跑一次 A 股补采。在交易日 15:30–17:30 或每天 06:00–08:30 运行时，脚本会先问一句再连接。

手动方式（同样在普通窗口里）：先运行 `ssh -N -L 18321:127.0.0.1:8321 quantops@<服务器>`，窗口保持打开，再用浏览器打开上面的地址。

## 公网只读页（不要密码，可以分享）

`https://<公网主机名>/` 只显示 M1 模拟交易页，不要密码，拿到链接的人都能看；看不到其它页面，也不能触发任何任务、改持仓、碰 AI 配置或 Demo 账户。服务器上由 Caddy 提供 HTTPS（Let's Encrypt 证书，只为这一个主机名服务），开放 80/443 两个端口。

- **开通**：先双击 `update_quantbox_server.bat` 把带公网闸门的版本发布上去，再在普通窗口里双击 `install_public_entrance.bat`。第一次会问公网主机名（存到 `%USERPROFILE%\.quantbox\public-entrance.json`，不进仓库）；它先检查域名解析、做只读预检，再开一个 SSH 窗口，在这个窗口里输一次 sudo 密码。证书拿不到或自检没过时会自动停用 Caddy，服务器不对外开放任何页面。雨云如果启用了安全组，要先在控制台入方向放行 TCP 80、443。
- **检查**：双击 `check_public_entrance.bat`。不用 SSH，会检查首页、数据接口、被拒的路径、http 跳转、直接用 IP 打不开，以及证书签发者、主机名和剩余天数。
- **关闭**：双击 `disable_public_entrance.bat`，同样输一次 sudo 密码；之后链接打不开，控制台和数据采集不受影响。要重新打开，再双击 `install_public_entrance.bat`。
- 改了 `quantbox/web/public_entrance.py` 的白名单或 `deploy/linux/public_entrance/Caddyfile.template` 之后：先发布，再重跑 `install_public_entrance.bat`。
- 回滚到 `b6c7b86` 或更早的版本（那时 App 里还没有公网闸门）之前，先双击 `disable_public_entrance.bat`。
- 剩余风险：有人大量刷请求时，公网页和控制台可能变慢；数据采集是独立的服务，不受影响。

## 边界和注意事项

- 第一次部署会有一次受控的完整服务重启；通常是数秒，采集器按 WAL 断点继续。
- 只有本地 commit 会发布。想让某项改动上服务器，必须先把它作为干净、审查过的 commit 提交。
- systemd 单元、root 发布助手和 sudoers 属于 root 策略，不能被普通源码包替换。如果以后确实修改了这些文件，发布会拒绝并提示重新执行一次初始化；这是安全闸，不是故障。
- 日常发布不上传 `data/`、账户配置、API key、日志、报告或未提交文件，也不会删除服务器历史数据。
- 面板仍只监听 `127.0.0.1:8321`，完整控制台只走 SSH 隧道。唯一的公网入口是不要密码的只读 HTTPS 页面（Caddy，开 80/443，只为一个主机名服务，只开放模拟交易页），见「公网只读页」。
