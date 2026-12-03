# QuantBox — 轻量级 A 股 & 多市场量化研究工具箱与 Web 控制台

QuantBox 是一套面向个人研究者的轻量级量化工具箱，主打 **A 股多因子选股、无幸存者偏差 PIT 严格回测、跨资产场内 ETF 风险平价轮动**，并附带一套开箱即用的 **FastAPI + ECharts Web 量化面板**（自带本地静态资源，支持桌面与移动端浏览）以及开源历史数据包。

> **免责声明与安全边界**
> - 本项目仅供**量化研究、历史回测与纸面模拟观察**使用，**不构成任何投资或交易建议**。
> - 默认无任何实盘下单入口、不包含任何交易所/券商 API Key 或个人配置；所有实盘相关能力均处于关闭状态。
> - 历史回测和纸面追踪表现不代表未来收益；数据不足或数据源异常时系统默认 **fail-closed（拒绝产出伪造结论）**。

---

## 核心特性（A 股主线 + Web 网站）

### 1. A 股跨资产场内 ETF 风险平价轮动（纯多头、免印花税）
- 覆盖 7 支高流动性场内旗舰 ETF：沪深300（`510300`）、中证500（`510500`）、创业板（`159915`）、红利（`510880`）、纳指100 QDII（`513100`）、黄金（`518880`）+ 防守资产 5 年国债（`511010`）。
- 策略引擎 `ashare_etf_risk_parity_trend_v1`（`quantbox/research/etf_rotation.py`）：四支柱逆波动率风险平价 + 月度 200 日慢趋势刹车 + 5% 调仓死区，内置 A 股场内 ETF 真实费率模型（免印花税、万 2.5 佣金最低 5 元、双边滑点）。
- **实时 QDII 溢价守卫**：自动检查 `513100` 二级市场相对净值溢价，高溢价或净值缺失时拦截新增买入并切入防守端。
- **不可变哈希链纸面账本**（`etf-paper`）：按 100 股整数手模拟调仓，每次记录链式哈希留痕，可一键运行 `deploy/windows/run_paper_etf.bat`。

### 2. A 股每日多因子选股与 PIT 严格回测
- **本土化撮合规则**：完整模拟 A 股 T+1、涨跌停拒单、100 股整手交易、卖出印花税、ST/次新/流动性风控过滤。
- **多源免费数据降级链**：全市场快照（东方财富 → 新浪完整适配器）；单股日线（东方财富 → 腾讯 → 新浪 → Baostock）；7 类事件数据（龙虎榜、大宗交易、回购、业绩预告、股东增减持、解禁、研报）。
- **无幸存者偏差（Point-in-Time）**：支持每日收盘落盘全市场横截面快照（`data/pit/`）与事件快照（`data/events/`），严格按信号日截断前瞻，杜绝未来函数。
- **自动前向追踪**：固定配置观察 → 不可变报告 → 次日开盘成交判定 → T+5 / T+20 自动结算与盯市诊断。

### 3. 开箱即用的 Web 量化网站（`quantbox/web/`）
- 内置 FastAPI 后端与原生前端（`echarts.min.js` 本地化，无前端构建步骤），默认监听 `http://127.0.0.1:8321`：
  - **今日决策驾驶舱**：A 股每日观察摘要、聪明钱榜 ∩ ML 排序榜、四榜 Top5（聪明钱 / 业绩预增 / ML 排序 / 技术启动）、大盘状态闸门、最近 3 期榜单追踪与盯市。
  - **选股 / 回测 / 持仓 / 任务中心**：网页端查看榜单明细、管理观察持仓、触发数据刷新与数据源健康体检、对接自定义 OpenAI 兼容 API 做 AI 复盘。
  - **模拟交易页（`/#paper`）**：毛玻璃 + 点阵仪表盘、资金曲线、每日盈亏日历、交易周报卡片、移动端自适应。
  - **可选公网只读入口**：`deploy/linux/public_entrance/` 提供 Caddy + HTTPS 零密码只读反代模板（严格路径白名单，绝不暴露控制台写接口）。

### 4. 其他内置研究模块
- 同时保留通用多市场回测引擎、参数稳健性扫描、风控管道（`quantbox/risk/`）与加密货币研究框架（OKX/Binance 公共数据、反过拟合多门验证流水线），适合对照研究。

---

## 快速开始（3 分钟上手）

### 第一步：克隆仓库并安装依赖

建议使用 **Python 3.11–3.13**（推荐 3.13）：

```powershell
git clone https://github.com/Miruko2/quantbox.git
cd quantbox

# 创建虚拟环境
python -m venv .venv

# Windows 安装运行依赖
.venv\Scripts\python.exe -m pip install -r requirements.txt

# Linux / macOS 安装运行依赖
# .venv/bin/python -m pip install -r requirements.txt
```

> **依赖说明**：`requirements.txt` 精确锁定了运行期直接依赖（防止数据源解析库升级造成静默数据漂移）；完整传递闭包见 `requirements-lock.txt`；如需运行代码检查等开发工具，可额外安装 `requirements-dev.txt`：
> ```powershell
> .venv\Scripts\python.exe -m pip install -r requirements-dev.txt
> ```

---

### 第二步：获取 A 股历史数据（两种方式任选）

#### 方式 A：一键导入开源历史数据包（推荐，开箱即用）

我们在 [GitHub Releases](https://github.com/Miruko2/quantbox/releases) 提供了打包好的 A 股历史数据包（约 240 MB），包含：
- `data/ashare/`：4,210 只 A 股前复权日线（2018-07 起）
- `data/etf/`：7 支旗舰场内 ETF 后复权日线（2015-01 至 2026-11-30）
- `data/pit/` & `data/events/`：A 股 Point-in-Time 全市场横截面快照与每日事件快照样本
- `data/calendar/`：A 股交易日历

运行自带脚本自动下载并校验解压到 `data/`：

```powershell
# 自动从 GitHub Release 下载并安全解压到 ./data/
.venv\Scripts\python.exe scripts\setup_ashare_data.py --download

# 如果已手动下载 .tar.gz 压缩包，也可本地解压校验：
# .venv\Scripts\python.exe scripts\setup_ashare_data.py --from-archive quantbox-ashare-data-v1.0.0.tar.gz
```

> 数据来源声明：数据包整理自东方财富、新浪财经、腾讯行情与 Baostock 等公开免费接口，仅供个人学习与量化研究，请勿用于商业用途。

#### 方式 B：直接在线拉取/增量更新最新行情（免费公开源，无需 Token）

```powershell
# 1. 拉取/更新 7 支旗舰场内 ETF 历史日线（Baostock + 腾讯双源校验）
.venv\Scripts\python.exe -m quantbox.cli etf-paper update-data

# 2. 拉取/更新指定 A 股个股日线
.venv\Scripts\python.exe -m quantbox.cli update --market ashare --symbols "600519,300750,000001"

# 3. 交易日收盘后（15:40+）落盘当日全市场 PIT 快照与事件快照
.venv\Scripts\python.exe -m quantbox.cli snapshot-pit
.venv\Scripts\python.exe -m quantbox.cli snapshot-events
```

---

### 第三步：启动量化 Web 网站

#### Windows 一键启动（双击即可）

直接双击根目录的 **`start_quantbox.bat`**，会自动在后台拉起本地服务并打开浏览器 `http://127.0.0.1:8321`。

#### 命令行启动（Windows / Linux / macOS 通用）

```powershell
.venv\Scripts\python.exe -m quantbox.cli dashboard --host 127.0.0.1 --port 8321
```

打开浏览器访问 `http://127.0.0.1:8321` 即可进入 **今日决策驾驶舱**。

> 安全提示：面板默认只绑定 `127.0.0.1`。若要在局域网或服务器上开放，请阅读 `deploy/linux/README.md`，切勿将完整控制台无鉴权直接暴露到公网。

---

## A 股常用命令速查

### 场内 ETF 风险平价轮动与纸面追踪

```powershell
# 查看当前 ETF 风险平价目标权重与趋势信号（纯只读）
.venv\Scripts\python.exe -m quantbox.cli qeval etf-rotation --signal-only

# 运行完整历史评估（Discovery / Validation）
.venv\Scripts\python.exe -m quantbox.cli qeval etf-rotation

# 初始化本地不可变 ETF 纸面账本并执行一次刷新 + 调仓计划检查
.venv\Scripts\python.exe -m quantbox.cli etf-paper init
.venv\Scripts\python.exe -m quantbox.cli etf-paper cycle --refresh
.venv\Scripts\python.exe -m quantbox.cli etf-paper status
.venv\Scripts\python.exe -m quantbox.cli etf-paper plan
```

Windows 下也可以每天收盘后直接双击 `deploy\windows\run_paper_etf.bat` 自动刷新数据、检查 `513100` QDII 溢价并记账。

### A 股个股选股、回测与追踪

```powershell
# 运行 A 股每日选股观察（含聪明钱多因子打分与大盘风控闸门）
.venv\Scripts\python.exe -m quantbox.cli screen

# 单股/多股策略回测（自动应用 T+1 / 涨跌停 / 整手 / 印花税）
.venv\Scripts\python.exe -m quantbox.cli backtest --market ashare --symbols "600519,300750" --strategy trend_follow

# 刷新已生成榜单的 T+5 / T+20 前向追踪结果
.venv\Scripts\python.exe -m quantbox.cli track-outcomes

# 数据源健康体检（实时联网契约测试）
.venv\Scripts\python.exe -m quantbox.cli data-contract-check --trigger manual_cli
```

---

## 目录结构

```text
quantbox/
├── core/           # 核心数据模型 (Bar/Order/Position)、费用模型 (含 A 股与 ETF 费率)、哈希与工具
├── data/           # A 股多源行情 (东财/新浪/腾讯/Baostock)、场内 ETF 双源校验、事件与公共行情
├── screener/       # A 股多因子选股器、聪明钱打分、大盘状态闸门、PIT 快照落盘
├── engine/         # 事件驱动回测引擎、A 股撮合约束与绩效统计
├── strategies/     # 内置经典策略 (趋势跟踪、动量轮动、布林突破、海龟、均值回归等)
├── research/       # ETF 风险平价与纸面账本、严格 PIT 回放、前向追踪、反过拟合验证框架
├── risk/           # 组合风控引擎、仓位预算、止损与熔断守卫
├── production/     # 不可变账本、语料缺口监控、数据契约巡检、快照归档
├── web/            # FastAPI Web 控制台后端与本地化前端静态资源 (static/)
├── ai/             # 可选 AI 复盘接口 (自行配置兼容 OpenAI 格式的 API Key)
└── cli*.py         # 命令行主入口与各子命令模块
scripts/            # 数据集安装脚本、每日 PIT/事件定时归档与批量刷新工具
deploy/             # Linux systemd 服务、原子发布脚本与 Caddy 只读公网入口模板
tests/              # 全量离线单元测试套件 (默认拦截外网请求，确保可复现)
```

---

## 开发测试与质量检查

测试套件默认**拦截所有出站联网请求**，保证离线可复现：

```powershell
# 运行离线单测（Windows 可直接用 run_tests.bat fast 或 run_tests.bat full）
.venv\Scripts\python.exe -m pytest tests -q

# 运行针对活数据源的联网契约校验
.venv\Scripts\python.exe -m pytest tests/test_data_contracts.py --run-network -v

# 运行静态代码检查（窄而强的 Bug 闸门，应保持 exit 0）
.venv\Scripts\python.exe -m ruff check quantbox tests
```

---

## 部署到 Linux 服务器（可选）

如果你希望把 A 股每日采集与 Web 展示放到自己的 Linux 服务器上，可参考：
- [deploy/linux/README.md](deploy/linux/README.md)：systemd 定时任务、原子发布机制与 Caddy 公网只读页说明
- [deploy/windows/README.md](deploy/windows/README.md)：Windows 侧部署/隧道/同步脚本使用说明（所有服务器 IP 与 SSH 私钥均保存在仓库外的 `%USERPROFILE%\.quantbox\` 目录，绝不写入仓库）

---

## License

本项目采用 [MIT License](LICENSE) 开源。
