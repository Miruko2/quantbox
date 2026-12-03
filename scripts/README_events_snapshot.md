# 每日事件归档自动化

## 为什么需要它

价量已深挖约 8 年，但回测事件默认只有约 15 个月。`backfill-events` 可追溯拉深
已有 7 类可回溯事件；本脚本从今天起**逐日归档**，避免以后再靠接口“回忆”历史。

- 落盘：`data/events/daily/YYYYMMDD.parquet`，并并入 `data/events/hist_events.parquet`
- 全部在仓库 `data/`；CLI 会把 `TEMP/TMP` 钉到 `data/_tmp`，不写 C 盘
- 空结果不落盘

## 手动

```
.venv\Scripts\python.exe -m quantbox.cli snapshot-events
.venv\Scripts\python.exe -m quantbox.cli backfill-events --years 3
```

## 推荐：随 QuantBox 每日首次启动自动执行

双击仓库根目录 `start_quantbox.bat` 即可。系统只在确认今天是交易日且 15:40 后，先跑 PIT、
再跑事件快照；不需要 Windows 更新、管理员权限或任务计划程序。失败可在 Web「任务中心」手动重试。

## 可选：注册 Windows 每日任务

在 PowerShell 中（若权限不足请“以管理员身份运行”）：

```powershell
powershell -ExecutionPolicy Bypass -File "<path-to-quantbox>\scripts\register_daily_events_task.ps1"
```

默认周一至周五 15:40（PIT 任务 15:35 之后）。任务设置包含错过补跑、20 分钟超时和
`IgnoreNew`（避免重叠实例）。命令返回非零表示空结果或部分数据源失败；此时快照即使
已落盘也只作诊断，不视为完整归档。

注册脚本会显式传入 `--enable-scheduled`。仓库内批处理默认跳过未带该参数的旧任务，
避免它与 `start_quantbox.bat` 的每日数据准备重复运行。

查看：`Get-ScheduledTask -TaskName QuantboxDailyEvents`
