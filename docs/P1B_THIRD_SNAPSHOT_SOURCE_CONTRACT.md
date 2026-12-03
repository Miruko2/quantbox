# 全市场快照第三源契约（P1-B，D0 自洽版，仍未授权）

> 本文件是 P1-B 的**冻结契约**，不是已上线实现。在用户授权 Tushare token 或大陆采集节点前，
> 任何第三源代码只能停留在适配器接口与失败关闭测试桩阶段；不得真实联网拉取、不得冒充服务器源、
> 不得把 Baostock 逐股日线拼成伪同一时点估值快照。依据：`AI_HANDOFF_NEXT.md` 第 6 节 P1-B、
> 第 4.2 节东财诊断结论。

## 1. 范围与边界

- 第三源的角色是**全市场同一时点估值快照**的第三冗余源，与东财 `stock_zh_a_spot_em`、新浪
  `_fetch_spot_sina_full` 并列；不是日线降级链的一部分。
- 入口仍只能是 `quantbox/data/ashare.py::fetch_spot()` 的第三降级层；不得新增第二个 spot 入口。
- 第三源必须复用 `_normalise_spot()` 与 `_validate_spot_snapshot()`，输出 schema 与前两源
  在规范字段与统一单位上可比较；原始响应、来源标签和质量标签不得要求逐字节相同。
- 数据不足时必须 `pending`、`inconclusive` 或 fail-closed；禁止降低门槛凑结论
  （`AI_HANDOFF_NEXT.md` 第 0.3 节绝对安全边界）。

## 2. 第三源候选与授权前提

| 候选 | 字段覆盖 | 授权前提 | 当前状态 |
|---|---|---|---|
| Tushare `daily_basic` + `daily` | close/volume/amount/turnover/pe_ttm/pb/`float_cap`/`total_mv`/`pct_chg`；**无 `pct_60d`/`pct_ytd`** | 用户授权 Tushare token；token 不得写入仓库 | 未授权：只做接口与测试桩 |
| 大陆采集节点（代理东财 push2 / 新浪） | 与东财/新浪同口径（视节点出口路由） | 用户授权大陆节点出口与白名单 | 未授权：只做接口与测试桩 |
| Baostock 逐股日线拼接 | 仅 OHLCV，无市值/PE/PB/换手 | — | **禁止**：非同一时点估值快照 |

授权前 `quantbox/data/ashare_third_source.py::fetch_third_spot()` 必须返回
`ThirdSourceUnavailable(reason="not_authorized")`；不得抛 `NotImplementedError`、不得返回空表伪装
成功、不得读取 token。真实拉取实现属于授权后的独立任务。

## 3. 冻结字段契约（与现有两源按规范字段和统一单位比较）

第三源成功输出最多 15 列：13 个必需列 + 2 个可选列（顺序无强制要求，命名严格）。`?`
表示该字段允许省略；不得用 0 / 全 NaN 假冒存在。`spot_source`/`snapshot_quality` 是审计列，
不是跨源数值比较列。

| QuantBox 列名 | 单位 | 类型 | 东财来源 | 新浪来源 | 第三源(Tushare daily_basic) | 备注 |
|---|---|---|---|---|---|---|
| `symbol` | — | str，正则 `\d{6}`，去 `sh|sz|bj` 前缀 | `代码` | `symbol` | `ts_code` 去后缀 | 6 位裸代码 |
| `name` | — | str | `名称` | `name` | 同次 `fetch()` 内查询的 `stock_basic` 左连接 | 允许个别空串；不得用未来缓存补历史快照 |
| `close` | 元 | float，>0 占比 ≥ 0.5 | `最新价` | `trade` | `close` | 当日收盘 / 实时最新价 |
| `pct_change` | 百分数 | float | `涨跌幅` | `changepercent` | `pct_chg` | 如 1.2 表示 1.2% |
| `volume` | 手 | float | `成交量` | `volume`/100 | `vol`（不换算） | Tushare 原始为手，不得再除；新浪原始为股须除 100 |
| `amount` | 元 | float，覆盖率 ≥ 0.8 | `成交额` | `amount` | `amount`*1000 | Tushare 原始为千元，须乘 1000 |
| `turnover` | 百分数 | float，覆盖率 ≥ 0.8 | `换手率` | `turnoverratio` | `turnover_rate` | 如 1.25 表示 1.25% |
| `pe_ttm` | 倍 | float，覆盖率 ≥ 0.8 | `市盈率-动态` | `per` | `pe_ttm` | 允许负值（亏损） |
| `pb` | 倍 | float，覆盖率 ≥ 0.8 | `市净率` | `pb` | `pb` | 允许负值 |
| `market_cap` | 元 | float，覆盖率 ≥ 0.8 | `总市值` | `mktcap`*10000 | `total_mv`*10000 | Tushare 原始为万元，须乘 10000；新浪同 |
| `float_cap` | 元 | float，>0 占比 ≥ 0.8，中位数 ∈ [1e8, 1e13] | `流通市值` | `nmc`*10000 | `circ_mv`*10000 | Tushare 原始为万元，须乘 10000；单位守卫见 §5 |
| `pct_60d`? | 百分数 | float | `60日涨跌幅` | **不存在** | **不存在** | Tushare daily_basic 不提供；缺则省列 |
| `pct_ytd`? | 百分数 | float | `年初至今涨跌幅` | **不存在** | **不存在** | Tushare daily_basic 不提供；缺则省列 |
| `spot_source` | — | str | 字面量 `"eastmoney"` | `"sina"` | `"tushare_daily_basic"`（候选） | 必须为契约白名单内值 |
| `snapshot_quality` | — | str | `"full"` | `"rich_without_pct_60d"` | 见 §6 | 必须诚实反映字段覆盖 |

### 3.1 单位换算常量（冻结，第三源实现必须严格沿用）

- `VOLUME_SHOU_PER_GU = 100.0`（股 -> 手）
- `CAP_YUAN_PER_WAN = 10_000.0`（万元 -> 元）
- `AMOUNT_YUAN_PER_QIAN = 1_000.0`（千元 -> 元，Tushare 专用）
- 百分数字段保持原样，**不做 `/100`**（东财/新浪均已是百分数口径，契约一致）。

## 4. PIT（point-in-time）契约

第三源本身**不写 PIT**。PIT 落盘完全由 `screener/ashare_screener.py::_save_pit_snapshot`
负责，第三源只须保证以下三项契约可被下游正确写入：

1. **目标交易日 vs 抓取时刻分离**：调用方把已由交易日历选定的目标日显式传给
   `fetch(market_date=...)`，适配器再映射为 Tushare `trade_date`；同一日期继续传给
   `_save_pit_snapshot(snapshot_date=...)`，写入 `metadata.market_date` 与文件名
   `spot_YYYYMMDD.parquet`。第三源不得从本机时钟猜日期，也不得用抓取时刻覆盖目标日。
2. **来源溯源**：第三源必须在每行 `spot_source`/`snapshot_quality` 列写入正确字面量；
   `_save_pit_snapshot` 会聚合到 sidecar `metadata.spot_sources` / `metadata.snapshot_qualities`。
3. **同一时点**：第三源一次性返回全市场快照；**不得逐股分多次请求后再拼接**——这是 P1-B
   严禁的伪快照模式。若底层 API 必须分页（如 Tushare 单次限 6000 条），分页必须在**同一次
   `fetch()` 调用内**完成，且每页须带同一 `trade_date` 过滤；任一页缺失即 fail-closed
   返回空表，与现有新浪分页校验 `_fetch_spot_sina_full` 的 `len(raw) < total * 0.98` 同口径。

`snapshot_at`（每行抓取时刻 ISO）仍由 `_save_pit_snapshot` 统一写入，第三源不重复写。

## 5. 单位守卫（fail-closed，冻结）

第三源返回的 DataFrame 必须通过 `_validate_spot_snapshot(df, <source>)` 全部断言，
任一失败必须抛 `ValueError` 并被 `fetch_spot()` 捕获后降级，禁止返回半残 DataFrame：

- 行数 ≥ 3000
- 6 位代码比例 ≥ 0.98
- 代码唯一比 ≥ 0.98
- `close > 0` 占比 ≥ 0.5
- `amount/turnover/pe_ttm/pb/market_cap/float_cap` 均存在且覆盖率 ≥ 0.8
- `float_cap > 0` 占比 ≥ 0.8
- `float_cap` 正值中位数 ∈ [1e8, 1e13] 元（单位守卫，防止万元漏除）

单位守卫是 P1-B 的**核心诚实约束**：Tushare `total_mv`/`circ_mv` 单位为万元，若漏乘 10000
会被此守卫拦截；新浪 `mktcap`/`nmc` 同口径已有此保护。第三源不得通过放宽此区间绕过。

## 6. 质量标签契约（冻结枚举）

`snapshot_quality` 取值受白名单约束，新值必须经设计评审、不得实现时即兴新增：

| `snapshot_quality` | 含义 | 字段覆盖要求 |
|---|---|---|
| `"full"` | 含两个可选收益字段 | 13 个必需列 + `pct_60d`/`pct_ytd` 均存在 |
| `"rich_without_pct_60d"` | 缺 `pct_60d`/`pct_ytd`（新浪现状、Tushare 候选） | 13 个必需列存在，两个可选列省略 |
| `"degraded_partial_fields"` | 部分核心字段缺失 | **拒绝标签**：只进错误审计，不得成为成功 DataFrame 的 `snapshot_quality` |

- 第三源 Tushare daily_basic 路径若上线，默认质量标签为 `"rich_without_pct_60d"`。
- 大陆采集节点出口若透传东财 push2 完整字段，可为 `"full"`。
- 允许进入 PIT 的白名单只有 `full` / `rich_without_pct_60d`；
  `degraded_partial_fields` 仅在已知语义注册表中，`_normalise_spot` 必须直接拒绝它。

## 7. `spot_source` 白名单（冻结枚举）

来源分成两个集合，禁止把“代码中登记候选字面量”写成“已上线”：

- **当前启用白名单**：`"eastmoney"`、`"sina"`。
- **候选注册表**：`"tushare_daily_basic"`、`"mainland_node_eastmoney"`；只有授权、实现、
  离线契约与一次服务器联网验收全部通过后，才能单独修改启用白名单。

`tests/test_data_contracts.py::test_spot_snapshot_schema` 现有断言
`set(spot["spot_source"].unique()).issubset({"eastmoney", "sina"})`；第三源上线时必须
同步扩展此白名单。授权前此测试**不得修改**——这是 fail-closed 的契约保护。

### 7.1 跨源比较边界

- 只比较归一化后的共同字段：代码集合、close、volume、amount、turnover、PE/PB 和市值单位；
- `spot_source`、`snapshot_quality`、抓取时间与原始响应结构天然不同，不参与逐字节比较；
- 一源缺少 `pct_60d`/`pct_ytd` 时只能披露降级，不能填 0、前值或从另一时点补列；
- `name` 只用于 ST/展示，比较时报告缺失率与冲突率，不要求所有字符逐字节相同；
- 任何单位、目标交易日或代码集合的大幅偏差均使整份候选快照失败关闭，不保存 partial PIT。

## 8. 适配器接口契约（抽象基类）

第三源必须实现 `quantbox.data.ashare_third_source.SpotSnapshotAdapter`（详见该模块 docstring）：

```python
class SpotSnapshotAdapter(Protocol):
    name: str                      # spot_source 白名单值
    quality: str                   # snapshot_quality 白名单值
    timeout_s: float               # 来自 config.DataSourceGroup

    def fetch(self, *, market_date: date) -> pd.DataFrame: ...
        # 返回经过 _normalise_spot + _validate_spot_snapshot 的 DataFrame。
        # 任一失败必须抛 ValueError/TimeoutError；禁止返回半残表。
        # 禁止内部写文件、写 PIT、调参、消费 validation/holdout。
```

- 现有东财/新浪适配器**不强制**改造为该 Protocol 的实现（避免修改 dirty 文件与扩大爆炸半径）；
  第三源是新代码，从第一天起即满足该 Protocol。
- `fetch_spot()` 在授权前**不得修改**——任何第三源接入必须以独立任务 + 评审通过后才能加入
  降级链，本契约文件不构成接入许可。

## 9. 失败关闭测试契约（冻结）

测试桩文件 `tests/test_ashare_third_source_contract.py` 必须覆盖以下场景，全部不联网：

1. **字段缺失 fail-closed**：第三源返回的 DataFrame 缺 `float_cap`/`pb` 等核心字段时，
   `_validate_spot_snapshot` 必须抛 `ValueError`。
2. **单位异常 fail-closed**：`float_cap` 仍为万元（中位数 ~1e4 量级）时，
   `_validate_spot_snapshot` 必须抛 `ValueError`（unit guard）。
3. **行数不足 fail-closed**：返回 < 3000 行时必须抛 `ValueError`，禁止降级凑结论。
4. **超时 fail-closed**：拉取超过 `timeout_s` 时必须抛 `TimeoutError`，禁止挂起。
5. **`spot_source` 注册与启用边界**：未知字面量必须拒绝；候选字面量不得出现在当前
   启用白名单或未授权的 `fetch_spot()` 输出中。
6. **`snapshot_quality` 白名单**：非白名单字面量必须被契约测试拒绝。
7. **未授权 fail-closed**：`ashare_third_source.fetch_third_spot(market_date=...)` 在未授权时
   必须返回 `ThirdSourceUnavailable(reason="not_authorized")`，**不得抛未实现异常、读取 token、
   返回空表或静默返回伪数据**；`market_date` 必须显式给出。
8. **不污染 PIT**：第三源失败时，`fetch_spot()` 仍返回现有两源的结果或空表，
   不写任何 PIT 文件。

## 10. 授权前的明确禁止项

- 禁止在本机强跑真实联网拉取 Tushare / 大陆节点。
- 禁止把 token 或节点凭证写入仓库、配置或日志。
- 禁止修改 `fetch_spot()` 的降级链顺序或新增第三 try/except 分支。
- 禁止修改 `tests/test_data_contracts.py::test_spot_snapshot_schema` 的白名单断言。
- 禁止修改 dirty 文件（`swing_probe.py`/`swing_signals.py`/`test_swing_backtest.py` 等）。
- 禁止部署服务器、自动调参、消费 holdout、晋级或下单。
- 禁止把 Baostock 逐股日线拼成伪同一时点估值快照。

## 11. 授权后的最小实现路径（参考，非本次任务）

1. 用户授权 Tushare token（环境变量 `TUSHARE_TOKEN`，不入仓库）。
2. 在 `quantbox/data/ashare_third_source.py` 实现
   `TushareDailyBasicAdapter.fetch(market_date=...)`，内部单次 `fetch()` 内完成同一
   `trade_date` 的 `daily` + `daily_basic` 获取，并用同次调用内的 `stock_basic(ts_code,name)`
   左连接名称；随后完成单位换算、归一化与 `_validate_spot_snapshot`。
3. 扩展 `config.DataSourceGroup` 增加 `spot_tushare_timeout_s: float = 30.0`。
4. 在 `fetch_spot()` 末尾新增第三 try/except 分支（仅授权后）。
5. 扩展 `tests/test_data_contracts.py::test_spot_snapshot_schema` 的 `spot_source` 白名单。
6. 新增联网契约测试 `test_tushare_snapshot_schema`（skip on network error）。
7. 仍不自动消费 holdout、不调参、不晋级。
