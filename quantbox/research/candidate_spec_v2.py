# -*- coding: utf-8 -*-
"""批次 0-C：v2 研究程序候选规格 schema + 试运转验证。

按 CRYPTO_RESEARCH_PROGRAM_V2_PROPOSAL.md（v2.0）§2.1/§2.2 实现：
- 挖矿机只输出「声明式信号规格」（本模块定义的 CandidateSpec），不自写回测代码；
- 规格校验 fail-closed：缺字段 / 字段类型错 / 猎场不在允许清单 / 币种不在
  audit-passed 池 / 缺机制可证伪预测 / 时间窗侵入 funding 空洞 → 拒绝；
- 本模块本身不联网、不写业务数据，纯 schema 与校验层（批次 0 试运转对象）。

真实回测执行壳（as_of 截断 + 成本模型）是下一个施工包，不在批次 0 范围内。
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# —— 数据审计（CRYPTO_DATA_AUDIT_BATCH0.md）给出的硬约束常量 ——

AUDIT_PASSED_SYMBOLS = frozenset({
    # —— 批次 0（2026-08-14 审计，okx top-35 成交量里数据完整的 24 个）——
    "AAVE", "ADA", "ARB", "AVAX", "BCH", "BNB", "BTC", "DOGE", "ETH", "FIL",
    "HMSTR", "HYPE", "KAITO", "LINK", "NEAR", "PARTI", "PEPE", "SOL", "SUI",
    "UNI", "VIRTUAL", "WLD", "XLM", "XRP",
    # —— 批次 1 扩池（2026-08-18，审计 §7）：5 个。两条准入缺一不可 ——
    #  ① 上市 <= 2022-02-27 = earliest_legal_window_start()。晚于它的币会**抬高
    #     整个篮子的窗口起点**，扩宽度反而缩窗口（v2.17 实测的耦合）。
    #  ② 长窗口（2022-02-27~2025-09-06）内**小时美元成交额的 10 分位 >= 0.296M**
    #     = 长窗口可参与的 14 个老币该指标的 25 分位。
    #     **不用池内最低值（XLM 0.061M）当线**是刻意的：截面模板专挑最被拉伸的
    #     币，那正是盘口最薄的时刻，而成本假设里的滑点是固定 5bps（对薄盘系统性
    #     低估，见提案 §26 复核末条）。按最低值扩会让这个薄尾更糟。
    #     比较基准只取长窗口可参与的老币：HYPE/PARTI/KAITO/HMSTR/VIRTUAL 这些
    #     2024~2025 上市的币在长窗口里根本不可能出现，拿它们压低门槛不成立。
    # **口径是在测量之前声明的，没有因为看到候选数据而调整**：稀疏采样初筛出
    # 11 个候选并全部落盘 + 审计通过，全量实测后只有 5 个真的过线，另 6 个
    # （ATOM 0.228 / DYDX 0.281 / GALA 0.239 / MASK 0.094 / PEOPLE 0.231 /
    # TRX 0.158）数据留在盘上但**不准入**，等逐币滑点模型落地后再议。
    # 效果：长窗口下截面可用币 14 -> 19。
    "CRV", "DOT", "ETC", "LTC", "SHIB",
})

# 已实现信号模板的猎场（与 v2_execution_shell.prepare_backtest_inputs 的分支
# 一一对应）。**必须与执行壳同步**：猎场在数据上被允许 ≠ 引擎能跑它。
# 不校验这一条的后果（实测）：矿机产一个 cross_sectional_structure 规格 ->
# 规格闸放行 -> 执行壳抛「has no signal template yet」-> 该规格按 v2.3 语义
# 已「进过执行壳」要计 N -> 白烧一次全局试验预算，且抬高后续所有候选的 DSR 门槛。
IMPLEMENTED_TEMPLATES = frozenset({
    "funding_extreme_reversion",
    # Binance metrics v3 / M1：OI 名义金额收缩伴随价格急动后的固定 24h 反转。
    # 这是预注册假设的唯一可执行版本；参数、币池和主窗口都在下方固定，避免
    # 正式读收益后再换持有期、阈值或子币池重试。
    "oi_deleveraging_reversal",
    # Binance metrics v3 / M2：OI 新增、主动流与价格同向确认后的固定 8h 延续。
    "oi_taker_flow_continuation",
    # Binance metrics v3 / M3: fixed 24h sectional basket from top-trader tilt.
    "large_trader_tilt_sectional",
    # v2.15：跨币 basis 张力截面（排序键 = 各币自身 basis 的 expanding-z）。
    # 两批实测指路：funding 极端度作为**择时**信号在 5 个参数化下门 7 全灭
    # （随机择时结果一样好），唯一正 edge 出现在山寨币组 -> 转截面。
    "cross_sectional_structure",
    # v2.21：跨币异常波动截面（排序键 = 各币 7 天已实现波动相对自身历史的
    # expanding-z）。选地依据：v119 判定「唯一还能显著提高边际信息量的动作是
    # 第三个模板族」；四个候选方向经只读探针机械查证（零绩效结算，不计 N），
    # 本方向与 14d 价格动量排序的平均 Spearman 仅 +0.09、430/430 调仓可用，
    # 机理分界最干净（提案 §28）。
    "cross_sectional_abnormal_vol",
})

ALLOWED_HUNTING_GROUNDS = frozenset({
    "funding_extreme_reversion",      # 猎场 1：funding 极端后均值回归
    "oi_deleveraging_reversal",       # Binance metrics v3 / M1：去杠杆衰竭反转
    "oi_taker_flow_continuation",     # Binance metrics v3 / M2：新增杠杆主动流延续
    "large_trader_tilt_sectional",    # Binance metrics v3 / M3 top-trader tilt
    "cross_sectional_structure",      # 猎场 2：跨币 basis 张力截面
    "cross_sectional_abnormal_vol",   # 猎场 6：跨币异常波动截面（v2.21 新地）
    "price_momentum_low_priority",    # 猎场 5：价格动量（明确降权，仍允许注册以便正交性记账）
})

# 篮子路径的猎场闭集：这三个口径在规格闸/执行壳/装载层共享——
# ① 参数域走同一套结构档位（rebalance_hours / basket_size）；
# ② 可判定性前置（窗口 >= 201 天、篮子数 >= 60）；
# ③ **评估消耗 funding**（永续持仓必然逐 8h 结算资金费，窗口不得压空洞）。
# 闭集而不是到处写字符串比对，是为了加下一个篮子猎场时不会漏掉其中一处
# （v2.16 的教训：装载与校验各写一份判据，就漂移出过一条免费通道）。
BASKET_HUNTING_GROUNDS = frozenset({
    "cross_sectional_structure",
    "cross_sectional_abnormal_vol",
    "large_trader_tilt_sectional",
})

# funding 已登记空洞（段间禁区，fail-closed；审计 §3）
#
# 这是**全局并集**口径：任一币在某段没有 funding，那一段对整个币池就是禁区
# （`_overlaps_gap` 不看 symbols）。所以它必须 >= 逐币
# `funding_known_gaps.json` 的并集，否则就是 fail-open。
#
# **v2.30 修正（2026-08-22）**：第二段右沿原为 `2026-04-07T08:00`，而逐币登记里
# 有 9 个研究准入币的右沿晚于它 —— CRV/DOT/ETC/LTC 到 `2026-05-14T16:00`、
# SHIB 到 `2026-05-18T08:00`、DOGE/HMSTR/WLD 到 `2026-04-08T08:00`、PARTI 到
# `2026-04-07T12:00`。于是"起点取 2026-04-08"的窗口能通过规格闸，而那 9 个币在
# 该段仍无 funding：规格闸放行、执行壳再逐币 fail-closed 丢事件，声明的币池与
# 实际参与的币池悄悄不一致。方向上本次修正是**更严**，且对 M1/M2/M3 中性
# （它们的窗口止于 2025-09-06，本来就不与第二段重叠）。
#
# 守卫见 `test_research_window_planner.py::test_spec_gate_gap_union_covers_registry`
# ——它读盘上逐币登记，右沿一旦再漂移就硬失败。
FUNDING_GAP_INTERVALS: tuple[tuple[str, str], ...] = (
    ("2022-02-22T08:00:00", "2022-02-26T00:00:00"),
    ("2025-09-07T16:00:00", "2026-05-18T08:00:00"),
)

HISTORY_END = "2026-07-12"  # 历史沙盒数据截止（审计 §5.3；之后是前瞻专用）

# —— 显著性政策声明（2026-09-28 用户裁定，protocols/validation_channel_v1.json）——
# 规格可以（且只能）声明这一种政策：发现期门 2（全局 N 的 DSR）只披露不阻断，显著性
# 改在冻结名单后的未读前瞻窗口上以 N=名单大小检验。**不声明 = 历史口径（门 2 照旧
# 阻断）**，所以旧规格与旧判决一个字节都不受影响；该键只在出现时才进 trial_id
# （见 `v2_trial_ledger.trial_id_for_spec`），同一规则换政策就是另一个试验、另计 N。
SIGNIFICANCE_POLICY_KEY = "significance_policy"
VALIDATION_CHANNEL_V1 = "validation_channel_v1"
SIGNIFICANCE_POLICIES = frozenset({VALIDATION_CHANNEL_V1})
# M1/M2/M3 已收官：给它们换一个显著性政策不是新假设，是免费重跑。
_POLICY_CLOSED_HUNTING_GROUNDS = frozenset({
    "oi_deleveraging_reversal",
    "oi_taker_flow_continuation",
    "large_trader_tilt_sectional",
})


def spec_uses_validation_channel(spec: dict[str, Any]) -> bool:
    """规格是否显式选择了验证通道 v1（顶层声明）。"""
    return isinstance(spec, dict) and spec.get(SIGNIFICANCE_POLICY_KEY) == VALIDATION_CHANNEL_V1

# 冻结成本模型（与 v2_execution_shell.BacktestConfig 一字对应）。执行壳**只用
# 自己的**成本模型算钱，规格里的 cost_assumption 不参与计算；但宪章向矿机承诺
# 「固定为这三个值」，所以规格闸必须兑现该承诺--否则这个字段就是个装饰，矿机
# 可以填一套乐观成本，人读审计制品时以为那是回测用的成本（口径误导）。
FROZEN_COST_ASSUMPTION: dict[str, Any] = {
    "taker_bps": 5,
    "slippage_bps": 5,
    "funding": "settled_per_8h",
}

# —— 成本模型 v3（2026-09-28 用户裁定第 3 条，`cost_model_v3`）——
# 与验证通道**绑定**、一一对应：声明通道的规格**必须**用实测快照，历史口径的规格
# **不得**用它。否则同一类规格就有两套可选的成本口径（快照对多数币更便宜、对
# 四个撮不满的薄币更贵），选哪套本身就成了调参旋钮。执行壳会真的按快照算钱
# （`v2_execution_shell.backtest_config_for_spec`），所以这里的声明不是装饰。
COST_MODEL_KEY = "model"
MEASURED_TAKER_V3 = "measured_taker_v3"


def _measured_cost_errors(spec: dict[str, Any], cost: dict[str, Any]) -> list[str]:
    if not spec_uses_validation_channel(spec):
        return [
            f"cost_assumption.{COST_MODEL_KEY}={cost.get(COST_MODEL_KEY)!r} is only for specs "
            f"that declare {SIGNIFICANCE_POLICY_KEY}={VALIDATION_CHANNEL_V1!r}; historical "
            "specs keep the frozen v2.27 cost model"
        ]
    if cost.get(COST_MODEL_KEY) != MEASURED_TAKER_V3:
        return [
            f"{VALIDATION_CHANNEL_V1} requires cost_assumption.{COST_MODEL_KEY}="
            f"{MEASURED_TAKER_V3!r} (new candidates are costed with the frozen measured "
            "snapshot; offering the old tiers as well would make the cost basis a choice)"
        ]
    # 延迟导入：本模块保持零项目依赖，快照校验只在真的声明了 v3 时才需要。
    from quantbox.research.cost_model_v3 import declaration_errors

    symbols = spec.get("symbols")
    return declaration_errors(cost, symbols if isinstance(symbols, list) else [])

# 机制可证伪检验闭集（提案层②门 6）：矿机只能引用已实现的检验 id，不能交自由
# 文本--自由文本没人能执行，等于没有可证伪性。新猎场模板落地时在此登记新 id。
# v2.1 评审补充项：单一形状会系统性偏向某类策略（叙事洗白），至少 3~4 形状。
MECHANISM_CHECKS = frozenset({
    # 形状 1（funding 极端反转模板）：edge 应随入场 |z|（funding 极端度）增强。
    # 层②实现 = 三分位对比（高 |z| 箱 edge - 低 |z| 箱 edge 的 bootstrap CI 下界 > 0）。
    "edge_increases_in_entry_abs_z",
    # 形状 2（分位单调）：edge 随某连续条件变量的分位单调增强（升序或降序，
    # 由注册时的 direction 声明）。Spearman 显著且顶底三分位对比同向。
    "edge_monotonic_in_condition_quantile",
    # 形状 3（阈值符号翻转）：条件变量越过阈值后 edge 符号翻转（注册声明
    # 阈值与两侧各自符号）。两侧子样本均值差的 bootstrap CI 不含零且方向符合。
    "edge_sign_flip_across_threshold",
    # 形状 4（regime 交互）：效应集中在声明的 regime 子样本内，regime 外
    # 应显著减弱。regime 内/外均值差的 bootstrap CI 下界 > 0。
    "edge_concentrates_in_regime",
    # M2：保持同一数据可用域、同一主动流/价格触发与同一执行纪律，只移除
    # `oi24>0` 过滤；正式 M2 的成本后 edge 必须显著强于这条无 OI 反事实。
    "edge_weakens_without_oi_growth",
})

# —— 门 6 形状 2/3/4 的条件变量闭集（v2.13） ——
#
# 为什么需要这张表：形状 2/3/4 在此之前**物理不可达**。唯一的模板只产出
# entry_abs_z，per_event 里的 condition_var / regime_var 恒为 None，矿机即使
# 声明了形状 2/3/4，门 6 也只能拿到 0 行 -> 报「样本太薄」出局。实测三次生成
# 100% 选形状 1，不是模型不会选，是没得选（提案 §17.6 / §20.5 观察 1）。
#
# 三条纪律：
# 1. **条件变量只进机制检验，不进入场规则**。它不改变任何一笔成交--入场仍由
#    funding 极端度触发。所以引入 basis 作为条件变量**不构成新信号家族**，
#    不消费 look 额度（对比 §18.2：单币 basis 作为**信号**是死地，不碰）。
#    entry_rule.data_inputs 因此**不需要**声明条件变量的数据源。
# 2. 统一换算成 **expanding 分位 ∈ [0,1]**（只用 <=t 的历史，无前视），所以
#    阈值档对三个变量含义一致、单位无关，也不会因为 bps 与标准差量纲不同而
#    需要三套阈值。
# 3. 与 MECHANISM_CHECKS 同一纪律：闭集，只能引用已实现 id，自由文本不可执行。
CONDITION_VARS: dict[str, dict[str, str]] = {
    "realized_vol_24h": {
        "data": "ohlcv_1h",
        "desc": "过去 24 根 1h 对数收益的标准差（波动档）",
    },
    "abs_mark_basis_bps": {
        "data": "basis_1h",
        "desc": "过去 24h |mark_basis_bps| 均值（期现基差张力）",
    },
    "adx_14": {
        "data": "ohlcv_1h",
        "desc": "ADX(14) 趋势强度（>25 趋势市 / <20 震荡市）",
    },
    "oi_contraction_strength_24h": {
        "data": "binance_metrics_oi",
        "desc": "M1 的 24h OI 名义金额收缩强度（-oi24）的先验 expanding 分位",
    },
}

# 阈值 / regime 分界只允许**结构性档位**，且档位是 expanding 分位而非原始单位。
# 与 stop_fraction ∈ {0.5, 1.0} 同一纪律：自由阈值 = 在回测上网格搜分界点，
# 等于把拟合搬进机制声明，而机制声明的全部意义是「事前可证伪」。
CONDITION_TIERS: tuple[float, ...] = (0.3, 0.5, 0.7)

CONDITION_DIRECTIONS: tuple[str, ...] = ("increasing", "decreasing")

# 每个形状必须声明的参数。声明不全 -> 规格闸拒绝（不进执行壳、不计 N）。
# 为什么必须拦在闸上而不是让门 6 自己 fail-closed：门 6 缺字段时给的死因是
# 「样本太薄 / 未确认」，那会把「矿机没声明清楚」误读成「机制不成立」，污染
# 死因分布--而死因分布正是形态 A/B 归因的输入（提案 §14.1）。
MECHANISM_CHECK_PARAMS: dict[str, tuple[str, ...]] = {
    "edge_increases_in_entry_abs_z": (),  # 模板自带 entry_abs_z，无需声明
    "edge_monotonic_in_condition_quantile": ("var", "direction"),
    "edge_sign_flip_across_threshold": ("var", "threshold_tier"),
    "edge_concentrates_in_regime": ("var", "threshold_tier"),
    "edge_weakens_without_oi_growth": (),
}

REQUIRED_FIELDS = (
    "spec_id",
    "created_at",
    "hunting_ground",
    "symbols",
    "entry_rule",
    "exit_rule",
    "cost_assumption",
    "economic_mechanism",
    "falsifiable_prediction",
    "orthogonality_claim",
    "backtest_window",
)


class CandidateSpecError(ValueError):
    """候选规格不合法。fail-closed：调用方必须拒绝该候选，不得降级放行。"""


# funding_extreme_reversion 模板参数域（与矿机宪章 configs/miner_constitution.md
# 「可用模板」节一字不差；宪章承诺「域外取值 = 规格闸拒绝」由本表兑现）
FUNDING_TEMPLATE_BOUNDS: tuple[tuple[str, float, float], ...] = (
    ("k_periods", 2, 24),
    ("z_threshold", 1.5, 5.0),
    ("z_neutral", 0.1, 1.5),
    ("max_hold_hours", 12, 168),
)

# 截面 basis 模板的参数域（v2.15）。**只给档位不给区间**：这个模板的两个旋钮
# 都是结构性选择（多久换一次、每边几条腿），不是可以在回测上连续搜的数字。
# 与 stop_fraction ∈ {0.5,1.0} 同一纪律。
CROSS_SECTIONAL_TEMPLATE_TIERS: dict[str, tuple[float, ...]] = {
    # 168h 档（v2.22）：成本按调仓次数付、毛 edge 随持仓累积，拉长间隔把同一笔
    # 往返成本摊到 2.3 倍时长。funding/MAE 随持仓变长的恶化与信号新鲜度衰减
    # 不在这里预设结论——由门 3/7 判。仍是结构档位，不是连续可搜的数字。
    "rebalance_hours": (24.0, 48.0, 72.0, 168.0),
    "basket_size": (1.0, 2.0, 3.0),
    # v2.28 事件驱动入场：只在截面价差处于自身历史高分位时换仓。
    # 0.0 = 关闭（与旧行为逐位等价，既有判决仍可复现）。
    "entry_dispersion_pct": (0.0, 0.5, 0.75),
}
# 币集下界：截面信号需要足够宽的横截面才有「相对」可言。少于这个数就不是截面
# 策略，而是几个币的对冲赌注（且门 4 会与已死的截面家族高度重合）。
CROSS_SECTIONAL_MIN_SYMBOLS = 8

# Binance metrics v3 / M1 的**唯一正式版本**（2026-08-22，N=83 时冻结）。
# 这些不是可搜索档位：任一项不同都不是本次获准的 M1，必须另行预注册并计新 look。
M1_FIXED_ENTRY_RULE: dict[str, Any] = {
    "data_inputs": ["ohlcv_1h", "binance_metrics_oi", "funding"],
    "leverage": 5,
    "price_lookback_hours": 24,
    "oi_lookback_hours": 24,
    "abs_return_prior_quantile": 0.90,
    "min_prior_valid_hours": 720,
    "min_calendar_days": 30,
    "min_cross_section_width": 8,
    "same_symbol_cooldown_hours": 24,
}
M1_FIXED_WINDOW = {"start": "2022-02-27", "end": "2025-09-06"}
M1_FIXED_HOLD_HOURS = 24

# Binance metrics v3 / M2 的唯一零收益冻结版本（2026-08-22，N=84）。
M2_FIXED_ENTRY_RULE: dict[str, Any] = {
    "data_inputs": [
        "ohlcv_1h", "binance_metrics_oi", "binance_metrics_taker_ratio", "funding",
    ],
    "leverage": 5,
    "price_lookback_hours": 24,
    "oi_lookback_hours": 24,
    "flow_mean_hours": 3,
    "abs_flow_prior_quantile": 0.90,
    "min_prior_valid_hours": 720,
    "min_calendar_days": 30,
    "min_cross_section_width": 8,
    "same_symbol_cooldown_hours": 8,
}
M2_FIXED_WINDOW = {"start": "2022-02-27", "end": "2025-09-06"}
M2_FIXED_HOLD_HOURS = 8

# The only zero-return frozen M3 version (2026-08-22, N=85).
# `basket_size` is per side; six equal legs give each side 50% of gross notional.
M3_FIXED_ENTRY_RULE: dict[str, Any] = {
    "data_inputs": ["ohlcv_1h", "binance_metrics_top_trader_ratios"],
    "leverage": 5,
    "rebalance_hours": 24,
    "decision_hour_utc": 0,
    "entry_delay_hours": 1,
    "basket_size": 3,
    "min_cross_section_width": 8,
    "market_neutral": True,
    "ranking_tie_policy": "skip_if_cutoff_tied",
}
M3_FIXED_WINDOW = {"start": "2022-02-27", "end": "2025-09-06"}
M3_FIXED_HOLD_HOURS = 24


def _overlaps_gap(start: str, end: str) -> bool:
    for gs, ge in FUNDING_GAP_INTERVALS:
        if start < ge and end > gs:
            return True
    return False


# 截面候选的**可判定性**前置条件（v2.17）。两条都是确定性的、光看规格就能算出来
# 的东西，所以必须拦在规格闸（不计 N），而不是让它进执行壳白烧一次 N--
# 与「允许注册但无模板」同一纪律。
#
# ① 门 7 篮子版只抽**一个**全局平移量，可取值数 = 最短腿的 block 数 - 1，
#    要求 >= n_permutations(200)，即窗口 >= (200+1) x 24h = 201 天，否则门 7
#    **拒绝给判定**（不是给个宽松的 p）。
# ② 门 5 要求独立事件 >= 60，而截面模板一个非重叠篮子 = 一个事件，
#    所以 窗口天数 x 24 / rebalance_hours >= 60。
# 两个数字不 import 上游模块（避免 candidate_spec_v2 -> layer2 的循环依赖），
# 由 tests 里的守卫钉住它们等于 ShuffleTestConfig / BacktestConfig 的真值。
CROSS_SECTIONAL_MIN_WINDOW_DAYS = 201
MIN_INDEPENDENT_EVENTS = 60
# 事件驱动入场的分位校准热身点数。与执行壳的
# `ENTRY_DISPERSION_WARMUP_POINTS` 必须一致（守卫测试钉住），此处不 import
# 上游模块以免 candidate_spec_v2 -> 执行壳的循环依赖。
CROSS_SECTIONAL_ENTRY_WARMUP_POINTS = 20


def earliest_legal_window_start() -> str:
    """会消耗 funding 的候选的**最早合法** `backtest_window.start`（YYYY-MM-DD）。

    为什么要算而不是手写（v2.17 实测踩到）：空洞边界带时分秒
    （`2022-02-26T00:00:00`），而窗口比较是**字符串**比较，于是
    `"2022-02-26" < "2022-02-26T00:00:00"` 成立 -> 起点写空洞结束那天**仍然算压
    空洞**。真正的下界是**次日**。我第一次写宪章时手写了 `2022-02-26`，实测被闸门
    拒——一个错的边界值会让矿机每轮都撞、白烧生成额度。

    只看第一段空洞：它把 2022 年初切开，是「长段窗口起点」的实际下界。
    """
    ends = [ge for _gs, ge in FUNDING_GAP_INTERVALS]
    first_gap_end = min(ends)              # 2022-02-26T00:00:00
    return (date.fromisoformat(first_gap_end[:10]) + timedelta(days=1)).isoformat()


def evaluation_consumes_funding(spec: dict[str, Any]) -> bool:
    """该规格的**评估**是否会消耗 funding 数据（规格闸与执行壳的单一真相）。

    为什么不能只看 `data_inputs`（v2.16 实测发现的 fail-closed 漏口）：
    截面模板声明的是 `["ohlcv_1h", "basis_1h"]`，但**永续持仓必然逐 8h 结算资金费**，
    所以执行壳对它 `needs_funding = True` 强制装载（v2.15 有意为之，理由是
    「按 data_inputs 决定装载会让 funding 静默按 0 结算 -> 成本低估 -> 门 1 放水」）。

    v2.15 只关了「装载」那一半，**「窗口校验」那一半仍条件在 `data_inputs` 上**，
    于是三段拼起来是一条免费通道：
      ① 规格闸的空洞检查跳过（`"funding" not in data_inputs`）；
      ② 篮子信号生成当时没有空洞 fail-closed；
      ③ `settle_funding` 在窗口落进空洞时 mask 选不到行，**静默返回 0**。
    净效果：截面候选可以把窗口整段放进 `2025-09-07 ~ 2026-04-07` 那个空洞，
    funding 成本按 0 算、门 1 被放水。而那正好是最新几个币（KAITO/HYPE/PARTI）
    唯一有数据的区间——鼓励矿机用更宽的币集时，它会被**推向**这个洞。

    所以「要不要装 funding」与「窗口能不能压空洞」必须用同一个判据，本函数即是。
    执行壳的 `needs_funding` 也改为调用它，两处不可能再漂移（有测试钉住）。
    """
    entry = spec.get("entry_rule")
    inputs = entry.get("data_inputs", []) if isinstance(entry, dict) else []
    if "funding" in (inputs or []):
        return True
    # 篮子路径猎场：信号不用 funding，但持仓一定付 funding（执行壳强制装载）。
    # 闭集见 BASKET_HUNTING_GROUNDS——新增篮子猎场时这里自动跟上。
    return spec.get("hunting_ground") in BASKET_HUNTING_GROUNDS


_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _iso_date_errors(field: str, value: Any) -> list[str]:
    """严格 YYYY-MM-DD 校验（提案 §20.5 观察 2）。

    为什么必须严格：本模块与编排器全靠**字符串比较**判断窗口是否侵入前瞻区
    （`end > HISTORY_END`）与是否压到 funding 空洞。实测模型产出过
    `"2025-09-07T16:00:00"`--当前逻辑恰好还能处理（日期前缀可比 + 下游 `[:10]`），
    但那是运气不是设计：`"2025-9-7"` 这类不补零的写法会让字符串比较给出
    **静默错误**的结论（"2025-9-7" > "2026-07-12" 为真，一个 2025 年的窗口会
    被判成侵入前瞻区；反向的漏放行同样可能）。fail-closed 拦在闸上。
    """
    if not isinstance(value, str) or not _ISO_DATE_RE.match(value):
        return [
            f"backtest_window.{field}={value!r} must be a strict YYYY-MM-DD date "
            "string (window bounds are compared lexicographically; loose formats "
            "silently corrupt the forward-zone and funding-gap checks)"
        ]
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return [f"backtest_window.{field}={value!r} is not a real calendar date"]
    return []


def _mechanism_param_errors(fp: dict[str, Any]) -> list[str]:
    """形状 2/3/4 的参数声明校验（形状 1 无参数，保持向后兼容）。"""
    errors: list[str] = []
    check = fp["check_method"]
    required = MECHANISM_CHECK_PARAMS.get(check, ())
    params = fp.get("parameters")

    if not required:
        return errors
    if not isinstance(params, dict):
        return [
            f"falsifiable_prediction.parameters must be an object declaring "
            f"{list(required)} for check_method {check!r} "
            "(gate 6 reads the declaration; a missing one would surface as "
            "'thin sample' and be misread as a dead mechanism)"
        ]

    missing = [k for k in required if params.get(k) is None]
    if missing:
        errors.append(
            f"falsifiable_prediction.parameters missing {missing} for "
            f"check_method {check!r}"
        )

    var = params.get("var")
    if var is not None and var not in CONDITION_VARS:
        errors.append(
            f"falsifiable_prediction.parameters.var {var!r} not in implemented "
            f"condition variables {sorted(CONDITION_VARS)} (closed registry; "
            "free text is not executable)"
        )

    if "direction" in required:
        direction = params.get("direction")
        if direction is not None and direction not in CONDITION_DIRECTIONS:
            errors.append(
                f"falsifiable_prediction.parameters.direction {direction!r} must be "
                f"one of {list(CONDITION_DIRECTIONS)}"
            )

    if "threshold_tier" in required:
        tier = params.get("threshold_tier")
        if tier is not None and (
            isinstance(tier, bool) or not isinstance(tier, (int, float))
            or float(tier) not in CONDITION_TIERS
        ):
            errors.append(
                f"falsifiable_prediction.parameters.threshold_tier {tier!r} outside "
                f"structural tiers {list(CONDITION_TIERS)} (expanding-percentile "
                "tiers; free thresholds = grid-searching the mechanism claim)"
            )

    return errors


def validate_candidate_spec(spec: dict[str, Any]) -> list[str]:
    """校验候选规格，返回错误清单（空列表 = 通过）。

    只做结构/约束校验，不做任何统计判断——那些是层②执行壳的职责。
    """
    errors: list[str] = []

    if not isinstance(spec, dict):
        return ["spec is not a JSON object"]

    for field in REQUIRED_FIELDS:
        if field not in spec:
            errors.append(f"missing field: {field}")

    if errors:
        return errors  # 缺关键字段时后续校验没有意义

    # **类型闸先过**（v2.17）：本函数的输入是不可信的 LLM 输出，而下面所有
    # `x not in FROZEN_SET` / `for s in x` 的写法在拿到 dict / 标量时会抛
    # `TypeError`（实测撞到 `check_method` 是 dict 那一例）。规格闸抛异常不是
    # 「拒绝」--它会把整批次带走、批次报告写不出来，总止损的连击计数器就看不见
    # 这一批。所以字段类型不对一律变成一条 error，先判类型再比值。
    for field, want in (
        ("hunting_ground", str), ("symbols", list),
        ("entry_rule", dict), ("exit_rule", dict),
        ("economic_mechanism", str), ("orthogonality_claim", str),
    ):
        if not isinstance(spec.get(field), want):
            errors.append(
                f"{field} must be {want.__name__}, got "
                f"{type(spec.get(field)).__name__}"
            )
    if errors:
        return errors  # 类型不对时继续比值只会抛异常

    if spec["hunting_ground"] not in ALLOWED_HUNTING_GROUNDS:
        errors.append(
            f"hunting_ground {spec['hunting_ground']!r} not in allowed set; "
            f"OI/orderbook grounds are data-blocked until backfilled (audit §4)"
        )
    elif spec["hunting_ground"] not in IMPLEMENTED_TEMPLATES:
        # 数据上允许但引擎还没模板：拦在规格闸（不计 N），不要拦在执行壳（计 N）
        errors.append(
            f"hunting_ground {spec['hunting_ground']!r} has no signal template in "
            f"the execution shell yet (implemented: {sorted(IMPLEMENTED_TEMPLATES)}); "
            "rejected at the spec gate so it does not burn a global trial"
        )

    if SIGNIFICANCE_POLICY_KEY in spec:
        policy = spec[SIGNIFICANCE_POLICY_KEY]
        if not isinstance(policy, str) or policy not in SIGNIFICANCE_POLICIES:
            errors.append(
                f"{SIGNIFICANCE_POLICY_KEY}={policy!r} not in {sorted(SIGNIFICANCE_POLICIES)} "
                "(omit the key for the historical policy)"
            )
        elif spec["hunting_ground"] in _POLICY_CLOSED_HUNTING_GROUNDS:
            errors.append(
                f"{spec['hunting_ground']} is a closed preregistered look (M1/M2/M3); "
                "declaring a new significance policy would be a free re-run"
            )

    bad_symbols = [s for s in spec["symbols"] if s not in AUDIT_PASSED_SYMBOLS]
    if bad_symbols:
        errors.append(
            f"symbols outside audit-passed pool (audit §2): {sorted(bad_symbols)}"
        )

    # 机制可证伪性（提案层②门 6）：必须有非空的条件预测，且检验方式必须是
    # 已实现的闭集 id--自由文本没人能执行（LLM 不写回测代码，也不写检验代码）。
    fp = spec.get("falsifiable_prediction")
    if not isinstance(fp, dict) or not fp.get("statement") or not fp.get("check_method"):
        errors.append(
            "falsifiable_prediction must be {statement, check_method} and non-empty "
            "(proposal layer-2 gate 6: narrative is not evidence)"
        )
    # **类型先判、再比值**（v2.17 实测：模型把 `check_method` 写成了对象，
    # `not in MECHANISM_CHECKS` 直接抛 `TypeError: unhashable type: 'dict'`）。
    # 规格闸崩溃不是「拒绝」：它会把整批次带走，而批次报告写不出来，
    # 总止损的连击计数器（读 batch_report.json）就看不见这一批--
    # 与 v2.14 修过的那个漏口同一条链。畸形类型必须变成一条 error，不是异常。
    elif not isinstance(fp["check_method"], str):
        errors.append(
            f"falsifiable_prediction.check_method must be a string id, got "
            f"{type(fp['check_method']).__name__} (implemented set: "
            f"{sorted(MECHANISM_CHECKS)})"
        )
    elif fp["check_method"] not in MECHANISM_CHECKS:
        errors.append(
            f"falsifiable_prediction.check_method {fp['check_method']!r} not in "
            f"implemented set {sorted(MECHANISM_CHECKS)} (miner may only reference "
            "implemented checks; free text is not executable)"
        )
    else:
        errors.extend(_mechanism_param_errors(fp))

    # 成本假设必须与冻结成本模型一致（宪章承诺的兑现）：执行壳不读这个字段，
    # 但审计制品会展示它，填错就是把读者引到错误的成本口径上。
    cost = spec.get("cost_assumption")
    if not isinstance(cost, dict):
        errors.append("cost_assumption must be an object")
    elif COST_MODEL_KEY in cost or spec_uses_validation_channel(spec):
        errors.extend(_measured_cost_errors(spec, cost))
    else:
        for key, expected in FROZEN_COST_ASSUMPTION.items():
            got = cost.get(key)
            if isinstance(expected, str):
                if got != expected:
                    errors.append(
                        f"cost_assumption.{key}={got!r} must be {expected!r} "
                        "(frozen cost model; execution shell ignores this field, "
                        "so a wrong value only misleads readers)"
                    )
            elif got is None or float(got) != float(expected):
                errors.append(
                    f"cost_assumption.{key}={got!r} must be {expected} "
                    "(frozen cost model, miner constitution 'Output Contract')"
                )

    # 数据依赖必须显式声明（结构化字段），禁止从自由文本里嗅探——
    # 文本里写「不含 funding」也会被子串匹配误伤（批次 0 试运转实测踩过）。
    entry = spec.get("entry_rule")
    if not isinstance(entry, dict) or not isinstance(entry.get("data_inputs"), list):
        errors.append(
            "entry_rule.data_inputs must be a list of declared data dependencies "
            "(e.g. ['ohlcv_1h','funding'])"
        )

    # 回测窗口约束（审计 §3/§5）
    window = spec.get("backtest_window") or {}
    start, end = window.get("start"), window.get("end")
    if not start or not end:
        errors.append("backtest_window must have start and end (ISO date strings)")
    else:
        fmt_errors = _iso_date_errors("start", start) + _iso_date_errors("end", end)
        errors.extend(fmt_errors)
        # 格式不合法时**不再**做语义判断：字符串比较对畸形日期给出的结论本身
        # 不可信，叠一条「侵入前瞻区」只会把读者引向错误的修法。
        if not fmt_errors:
            if start >= end:
                errors.append(
                    f"backtest_window.start {start} must be strictly before end {end}"
                )
            if end > HISTORY_END:
                errors.append(
                    f"backtest_window.end {end} invades forward-only zone "
                    f"(>{HISTORY_END})"
                )
            # 判据与执行壳共用（v2.16）：截面模板虽不声明 funding，但持仓必然
            # 结算资金费，窗口压空洞会让成本静默按 0 算。见
            # `evaluation_consumes_funding` 的 docstring。
            if evaluation_consumes_funding(spec) and _overlaps_gap(start, end):
                errors.append(
                    "backtest_window overlaps a registered funding gap "
                    "(fail-closed; split around it, audit §3)"
                )

    # 模板参数域（宪章承诺的规格闸兑现：域外取值直接拒，不进执行壳烧预算）
    if spec["hunting_ground"] == "funding_extreme_reversion":
        for key, lo, hi in FUNDING_TEMPLATE_BOUNDS:
            val = entry.get(key)
            if val is None:
                continue  # 缺省走模板默认值（默认值本身在域内）
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                errors.append(f"entry_rule.{key} must be numeric, got {val!r}")
            elif not (lo <= float(val) <= hi):
                errors.append(
                    f"entry_rule.{key}={val} outside template bounds [{lo}, {hi}] "
                    "(miner constitution 'Available Templates'; out-of-bound = reject)"
                )
        sf = entry.get("stop_fraction")
        if sf is not None and sf not in (0.5, 1.0):
            errors.append(
                f"entry_rule.stop_fraction {sf} outside structural tiers (0.5/1.0)"
            )

    elif spec["hunting_ground"] == "oi_deleveraging_reversal":
        # M1 已在零收益阶段把所有执行选择钉死。这里不提供缺省值：少写一个字段
        # 就无法证明正式运行用的正是那份预注册规则，必须在规格闸拒绝（不计 N）。
        for key, expected in M1_FIXED_ENTRY_RULE.items():
            got = entry.get(key)
            if isinstance(expected, list):
                if got != expected:
                    errors.append(
                        f"entry_rule.{key}={got!r} must equal the preregistered "
                        f"M1 value {expected!r} (no parameter or input scan)"
                    )
            elif isinstance(expected, float):
                if (
                    isinstance(got, bool)
                    or not isinstance(got, (int, float))
                    or float(got) != expected
                ):
                    errors.append(
                        f"entry_rule.{key}={got!r} must equal the preregistered "
                        f"M1 value {expected} (no parameter scan)"
                    )
            elif got != expected:
                errors.append(
                    f"entry_rule.{key}={got!r} must equal the preregistered "
                    f"M1 value {expected!r} (no parameter scan)"
                )
        if "stop_fraction" in entry:
            errors.append(
                "M1 has no execution stop in its preregistered fixed-24h rule; "
                "adding one after approval would change the hypothesis"
            )
        if spec.get("exit_rule", {}).get("fixed_hold_hours") != M1_FIXED_HOLD_HOURS:
            errors.append(
                f"exit_rule.fixed_hold_hours must be {M1_FIXED_HOLD_HOURS} for M1 "
                "(8/24/72h scanning is forbidden)"
            )
        if spec.get("backtest_window") != M1_FIXED_WINDOW:
            errors.append(
                f"M1 formal window must be {M1_FIXED_WINDOW!r}; changing the window "
                "requires a separately preregistered look"
            )
        if (
            set(spec.get("symbols") or []) != set(AUDIT_PASSED_SYMBOLS)
            or len(spec.get("symbols") or []) != len(AUDIT_PASSED_SYMBOLS)
        ):
            errors.append(
                "M1 formal symbol pool must equal the full audit-passed research "
                "pool (no post-result subset selection)"
            )

    elif spec["hunting_ground"] == "oi_taker_flow_continuation":
        for key, expected in M2_FIXED_ENTRY_RULE.items():
            got = entry.get(key)
            if isinstance(expected, list):
                if got != expected:
                    errors.append(
                        f"entry_rule.{key}={got!r} must equal the preregistered "
                        f"M2 value {expected!r} (no parameter or input scan)"
                    )
            elif isinstance(expected, float):
                if (
                    isinstance(got, bool)
                    or not isinstance(got, (int, float))
                    or float(got) != expected
                ):
                    errors.append(
                        f"entry_rule.{key}={got!r} must equal the preregistered "
                        f"M2 value {expected} (no parameter scan)"
                    )
            elif got != expected:
                errors.append(
                    f"entry_rule.{key}={got!r} must equal the preregistered "
                    f"M2 value {expected!r} (no parameter scan)"
                )
        if "stop_fraction" in entry:
            errors.append(
                "M2 has no execution stop in its preregistered fixed-8h rule; "
                "adding one would change the hypothesis"
            )
        if spec.get("exit_rule", {}).get("fixed_hold_hours") != M2_FIXED_HOLD_HOURS:
            errors.append(
                f"exit_rule.fixed_hold_hours must be {M2_FIXED_HOLD_HOURS} for M2 "
                "(holding-period scanning is forbidden)"
            )
        if spec.get("backtest_window") != M2_FIXED_WINDOW:
            errors.append(
                f"M2 formal window must be {M2_FIXED_WINDOW!r}; changing the window "
                "requires a separately preregistered look"
            )
        if (
            set(spec.get("symbols") or []) != set(AUDIT_PASSED_SYMBOLS)
            or len(spec.get("symbols") or []) != len(AUDIT_PASSED_SYMBOLS)
        ):
            errors.append(
                "M2 formal symbol pool must equal the full audit-passed research "
                "pool (no post-result subset selection)"
            )

    elif spec["hunting_ground"] == "large_trader_tilt_sectional":
        # Freeze phase, leg count, tie handling, horizon, and universe before returns.
        # These choices materially change baskets, so generic searchable tiers do not apply.
        for key, expected in M3_FIXED_ENTRY_RULE.items():
            got = entry.get(key)
            if isinstance(expected, list):
                if got != expected:
                    errors.append(
                        f"entry_rule.{key}={got!r} must equal the preregistered "
                        f"M3 value {expected!r} (no parameter or input scan)"
                    )
            elif got != expected:
                errors.append(
                    f"entry_rule.{key}={got!r} must equal the preregistered "
                    f"M3 value {expected!r} (no parameter scan)"
                )
        forbidden = sorted({"stop_fraction", "entry_dispersion_pct"} & set(entry))
        if forbidden:
            errors.append(
                f"M3 fixed daily basket forbids {forbidden!r}; adding an entry/stop "
                "gate would change the preregistered hypothesis"
            )
        if spec.get("exit_rule", {}).get("fixed_hold_hours") != M3_FIXED_HOLD_HOURS:
            errors.append(
                f"exit_rule.fixed_hold_hours must be {M3_FIXED_HOLD_HOURS} for M3 "
                "(holding-period scanning is forbidden)"
            )
        if spec.get("backtest_window") != M3_FIXED_WINDOW:
            errors.append(
                f"M3 formal window must be {M3_FIXED_WINDOW!r}; changing the window "
                "requires a separately preregistered look"
            )
        if (
            set(spec.get("symbols") or []) != set(AUDIT_PASSED_SYMBOLS)
            or len(spec.get("symbols") or []) != len(AUDIT_PASSED_SYMBOLS)
        ):
            errors.append(
                "M3 formal symbol pool must equal the full audit-passed research "
                "pool (no post-result subset selection)"
            )
        errors.extend(_cross_sectional_measurability_errors(spec))

    elif spec["hunting_ground"] in BASKET_HUNTING_GROUNDS:
        # v2.21 起两个篮子猎场共享这一分支：结构旋钮是同一组（多久换仓/每边几腿），
        # 可判定性前置也是同一组（201 天窗口 / 60 篮子 / 币集下界）。
        for key, tiers in CROSS_SECTIONAL_TEMPLATE_TIERS.items():
            val = entry.get(key)
            if val is None:
                continue  # 缺省走模板默认（默认值本身是档位之一）
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                errors.append(f"entry_rule.{key} must be numeric, got {val!r}")
            elif float(val) not in tiers:
                errors.append(
                    f"entry_rule.{key}={val} outside structural tiers "
                    f"{[int(t) for t in tiers]} (cross-sectional knobs are "
                    "structural choices, not numbers to grid-search)"
                )
        n_syms = len(spec.get("symbols") or [])
        if n_syms < CROSS_SECTIONAL_MIN_SYMBOLS:
            errors.append(
                f"cross-sectional template needs >= {CROSS_SECTIONAL_MIN_SYMBOLS} "
                f"symbols to have a cross-section at all, got {n_syms} "
                "(fewer = a hedged bet on a few coins, and gate 4 will find it "
                "overlapping the already-rejected sectional families)"
            )
        sf = entry.get("stop_fraction")
        if sf is not None and sf not in (0.5, 1.0):
            errors.append(
                f"entry_rule.stop_fraction {sf} outside structural tiers (0.5/1.0)"
            )
        errors.extend(_cross_sectional_measurability_errors(spec))

    return errors


def _cross_sectional_measurability_errors(spec: dict[str, Any]) -> list[str]:
    """截面候选的可判定性前置条件（v2.17 实测逼出来的）。

    实测触发：试运转产出过 `2025-03-26 ~ 2025-09-07` = 165 天的截面候选（它把窗口
    起点对齐到最新上市的币），而门 7 需要 >= 201 天，否则**拒绝给判定**。
    这种候选进执行壳一定拿不到判决，**却照样烧一次 N**--确定性的前置条件必须拦在
    规格闸。宪章里已经写明这两条，但「写了」不等于「模型每次都算对」。
    """
    errors: list[str] = []
    w = spec.get("backtest_window")
    if not isinstance(w, dict):
        return errors
    start, end = w.get("start"), w.get("end")
    if not (isinstance(start, str) and isinstance(end, str)):
        return errors      # 格式错误已由 `_iso_date_errors` 报过，不重复报
    if not (_ISO_DATE_RE.match(start) and _ISO_DATE_RE.match(end)):
        return errors
    try:
        days = (date.fromisoformat(end) - date.fromisoformat(start)).days
    except ValueError:
        return errors
    if days < CROSS_SECTIONAL_MIN_WINDOW_DAYS:
        errors.append(
            f"cross-sectional window is {days} days but gate 7 needs >= "
            f"{CROSS_SECTIONAL_MIN_WINDOW_DAYS} to have enough distinct global "
            "shifts (below that it refuses to give a verdict, so evaluating it "
            "would burn a global trial for no answer)"
        )
    rebalance = spec.get("entry_rule", {}).get("rebalance_hours")
    if isinstance(rebalance, (int, float)) and not isinstance(rebalance, bool):
        if rebalance > 0:
            n_grid = int(days * 24 // float(rebalance))
            # **事件驱动入场必须算进这条前置**（v2.28）：闸只放过高分位的调仓，
            # 实际事件数约为网格点数 x (1 - pct)，再减去分位校准的热身点。
            # 不算进来的后果与 v2.17 那次一样：候选过了规格闸、进执行壳后事件不足
            # 60 拿不到判决，**却照样烧一次 N**。保留率用 (1-pct) 是渐进值，
            # 热身按上界扣——两处都往保守方向取，宁可误拒不可放过。
            pct = spec.get("entry_rule", {}).get("entry_dispersion_pct") or 0.0
            try:
                pct = float(pct)
            except (TypeError, ValueError):
                pct = 0.0
            n_baskets = n_grid
            if pct > 0.0:
                n_baskets = int(
                    max(0, n_grid - CROSS_SECTIONAL_ENTRY_WARMUP_POINTS) * (1.0 - pct)
                )
            if n_baskets < MIN_INDEPENDENT_EVENTS:
                extra = (
                    f" after the entry_dispersion_pct={pct} gate keeps only "
                    f"~{1.0 - pct:.0%} of the {n_grid} grid points"
                    if pct > 0.0 else ""
                )
                errors.append(
                    f"window {days}d at rebalance_hours={int(rebalance)} yields only "
                    f"{n_baskets} non-overlapping baskets{extra} but gate 5 needs >= "
                    f"{MIN_INDEPENDENT_EVENTS} independent events"
                )
    return errors


def load_candidate_spec(path: Path) -> dict[str, Any]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    errors = validate_candidate_spec(raw)
    if errors:
        raise CandidateSpecError("; ".join(errors))
    return raw


# —— 批次 0-C 试运转用例：两个规格，一个应通过、一个应被拒 ——

TRIAL_SPEC_OK: dict[str, Any] = {
    "spec_id": "trial_batch0_001",
    "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "hunting_ground": "funding_extreme_reversion",
    "symbols": ["BTC", "ETH", "SOL"],
    "entry_rule": {
        "description": "8h funding 连续 k=6 期同向且累计幅度进入该币历史分布前 5% 时，下一根 1h bar 开盘反向开仓",
        "data_inputs": ["ohlcv_1h", "funding"],
        "leverage": 5,
        "stop_fraction": 0.5,
    },
    "exit_rule": {"description": "funding 回落到中性带（|累计 z|<0.5）或 72h 时间止损"},
    "cost_assumption": {"taker_bps": 5, "funding": "settled_per_8h", "slippage_bps": 5},
    "economic_mechanism": "拥挤仓位付费维持 → 极端 funding 后的减仓流有利于对手方",
    "falsifiable_prediction": {
        "statement": "效应应集中在 funding 极端度前 5% 的样本；中性样本内效应应消失",
        "check_method": "edge_increases_in_entry_abs_z",
    },
    # 参照集口径 = 4 个可审计家族（提案 §12.2 ①：原「16 家族」字样已作废）。
    # 声明只是叙事，实际判定由层②门 4（v2_orthogonality）用持仓序列相关性做。
    "orthogonality_claim": (
        "与 4 个可审计被拒家族（atr_trailing / 截面动量 / funding carry / 8 周反转）"
        "不同源：排序键是 funding 极端度而非价格收益，且为单币 1h 事件而非截面篮子"
    ),
    "backtest_window": {"start": "2022-03-01", "end": "2025-08-31"},
}

TRIAL_SPEC_BAD: dict[str, Any] = {
    **TRIAL_SPEC_OK,
    "spec_id": "trial_batch0_002",
    "symbols": ["BTC", "LIT"],          # LIT 不在 audit-passed 池
    "backtest_window": {"start": "2021-01-01", "end": "2026-07-01"},  # 侵入 funding 空洞 + 前瞻区
}


def run_trial() -> dict[str, Any]:
    """批次 0 试运转：验证规格闸门对「应过的过、应拒的拒」。"""
    ok_errors = validate_candidate_spec(TRIAL_SPEC_OK)
    bad_errors = validate_candidate_spec(TRIAL_SPEC_BAD)
    trial_passed = (not ok_errors) and len(bad_errors) >= 2
    return {
        "trial": "batch0_pipeline_trial",
        "spec_ok_rejected": bool(ok_errors),
        "spec_ok_errors": ok_errors,
        "spec_bad_error_count": len(bad_errors),
        "spec_bad_errors": bad_errors,
        "trial_passed": trial_passed,
        "expectation": "ok spec must pass; bad spec must be rejected with >=2 specific errors",
    }


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    result = run_trial()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    sys.exit(0 if result["trial_passed"] else 1)
