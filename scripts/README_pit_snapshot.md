# 每日 PIT 快照自动化

## 为什么需要它

A股选股回测最大的隐性偏差是**幸存者偏差**：默认股票池只有"今天还活着"的股票，
历史上的 ST、退市、被风控过滤掉的标的无法回溯。要消除它，需要从今天起**逐日存一张
"当时真实可交易池"的点时(point-in-time)快照** `data/pit/spot_YYYYMMDD.parquet`。

快照无法补历史（事后无法精确重建某天的可交易池），只能从现在开始积累。积攒约 3 个月后，
一个完整的回测 validation 窗口才算落在"无幸存者偏差"的数据上。

- 快照写入逻辑：`AShareScreener.snapshot_pit()`（只拉 spot + 风控过滤 + 落盘，轻量、快）。
- 数据质量守卫：数据源降级/未刷新（close 大量为 0、或风控通过 0 只）时**拒绝落盘**，
  避免污染 PIT 历史。周末/非交易日误触发也安全（不会写入垃圾）。
- 回测消费：`ScreenBacktest` 的 `pit_aware=True`（默认）会用"信号日 <= 快照日"的最近一张。

## 手动落一张

```
.venv\Scripts\python.exe -m quantbox.cli snapshot-pit
```

## 推荐：随 QuantBox 每日首次启动自动执行

双击仓库根目录 `start_quantbox.bat` 即可。系统只在确认今天是交易日且 15:40 后自动执行，
不需要 Windows 更新、管理员权限或任务计划程序；任务失败时可在 Web「任务中心」手动重试。

## 可选：Windows 任务计划程序（不推荐与启动器同时使用）

在**管理员** PowerShell/cmd 里运行（交易日 15:35 收盘后触发，只跑周一至周五）：

```cmd
schtasks /Create /TN "QuantboxDailyPIT" /TR "\"<path-to-quantbox>\scripts\daily_pit_snapshot.bat\" --enable-scheduled" /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 15:35 /F
```

批处理默认会跳过旧任务计划调用；只有显式传入 `--enable-scheduled` 才会执行，以避免和新启动器重复抓取。

说明：
- `/SC WEEKLY /D MON..FRI`：只在工作日触发（A股交易日的超集；节假日误触发被守卫兜住）。
- `/ST 15:35`：本地时间下午 3:35（A股 15:00 收盘后，留时间让行情数据结算）。
  若你的机器不在中国时区，请把时间换算成机器本地时区的"收盘后"。
- 机器需在触发时开机；若关机错过，下次开机不会自动补跑（可手动补一张）。

### 查看 / 删除任务

```cmd
schtasks /Query /TN "QuantboxDailyPIT"
schtasks /Run   /TN "QuantboxDailyPIT"    :: 立即测试已带 --enable-scheduled 的任务
schtasks /Delete /TN "QuantboxDailyPIT" /F
```

## 检查积累进度

```
.venv\Scripts\python.exe -c "from pathlib import Path; fs=sorted(Path('data/pit').glob('spot_*.parquet')); print(len(fs),'张:', fs[0].stem[5:] if fs else '-', '~', fs[-1].stem[5:] if fs else '-')"
```

运行日志：`data/pit/_snapshot_log.txt`（每次自动任务的输出追加到这里）。
