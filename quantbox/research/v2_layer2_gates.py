# -*- coding: utf-8 -*-
"""层②准入门 6/7：机制可证伪交互项检验 + 块置换洗牌检验。

CRYPTO_RESEARCH_PROGRAM_V2_PROPOSAL.md（v2.0）§2.2：

- **门 6（机制可证伪性）**：注册的条件预测必须在回测内实测成立。叙事不是证据
  --LLM 极擅长为噪声生成无懈可击的故事。
- **门 7（洗牌检验/块置换）**：打乱「信号时刻 vs 市场」的对齐后 edge 必须消失。
  若随机时刻入场也稳定盈利，edge 来自结构性 carry/市场漂移，而不是注册的机制
  --这恰是 funding 反转类策略最容易踩的坑：正 funding 市场里做空随时收钱。

实现口径（评审记录 ③ 的修正案）：**块置换而非 iid 置换**。本模块用「24h 整数倍
轮转」构造零假设：

- 轮转偏移取 24h 的整数倍 -> 保留 hour-of-day 结构与 8h funding 结算相位
  （24 是 8 的倍数，入场时刻相对结算的相位不变）；
- 整段历史一起搬 -> 价格自相关/波动聚集结构原样保留；
- 只破坏一样东西：信号时刻与市场路径的对齐。

轮转在**可行起点范围**内进行（`(T - hold)` 向下取 24h 整数倍，逐事件取模），
不做带接缝的全长循环轮转：强趋势市场的「窗口尾->窗口首」接缝是一条假跳变，
会污染零假设分布。

两个判定（都用置换分布的一阶计数，无二阶统计量）：

1. `perm_p_value`：观察 edge 在零假设分布中的单侧 p。不过 -> blocker
   `SHUFFLE_EDGE_NOT_DISTINCTIVE`（edge 与随机择时无法区分）。
2. `vanish_p_value`：随机择时 edge <= 0 的概率。结构性伪影
   `SHUFFLE_EDGE_STRUCTURAL` **只在 carry 能解释全部时触发**
   （vanish_p <= alpha 且 perm_p > alpha）——随机择时也稳定赚钱、且观察
   edge 不比随机择时更好，钱全部来自结构性 carry/漂移。
   若 perm_p <= alpha（择时确有区分度）而 vanish_p <= alpha（随机择时也
   赚 carry），说明「真择时 alpha 叠加在结构性 carry 上」：放行，但打
   `timing_alpha_on_structural_carry` 审计标（carry 腿的持续性由门 3 的
   funding 场景管辖）--单独按 vanish_p 判死会误杀这类双真策略
   （v2.1 评审 Q5 修正案）。

门 6 实现（check_method=edge_increases_in_entry_abs_z）：事件按入场 |z| 三分位
分箱，高箱减低箱 edge 的 bootstrap 95% CI 下界必须 > 0。附 Spearman 秩相关
（仅报告，不作判定--逐事件噪声大，分箱对比才是判定量）。

门 6 的角色（2026-09-28，用户选 1）：历史规格照旧判死；声明 validation_channel_v1
的规格照算照报（审计 `gate_6_mechanism.is_blocking = false`），不进 blockers--
显著性由冻结名单后的前瞻窗口检验，门 6 在合成世界里挡掉了大部分真实弱 edge
（依据见协议 `discovery.gate_6_decision`）。

种子冻结、全程确定性；本模块不联网、不写业务数据；审计制品由调用方落盘。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from quantbox.research.candidate_spec_v2 import (
    SIGNIFICANCE_POLICY_KEY,
    CandidateSpecError,
    spec_uses_validation_channel,
    validate_candidate_spec,
)
from quantbox.research.v2_execution_shell import (
    BacktestConfig,
    ExecutionShellError,
    FUNDING_SETTLEMENT_HOURS,
    PreparedBacktest,
    SignalEvent,
    SymbolData,
    describe_cost_model,
    load_symbol,
    prepare_backtest_inputs,
    resolve_backtest_config,
    round_trip_cost,
    run_backtest,
    settle_event,
)
from quantbox.research.v2_orthogonality import (
    ORTHOGONALITY_AS_OF,
    OrthogonalityConfig,
    ReferenceSeries,
    orthogonality_test,
    orthogonality_to_audit_dict,
)
from quantbox.research.execution_wrapper_standard import wrapper_standard_compliance
from quantbox.research.v2_survival_gates import (
    SurvivalConfig,
    run_basket_survival_gates,
    run_survival_gates,
)
from quantbox.research.v2_trial_ledger import (
    GlobalTrialLedger,
    MultipleTestingConfig,
    deflated_sharpe,
    trial_id_for_spec,
)


# --------------------------------------------
# 门 7：块置换洗牌检验
# --------------------------------------------


@dataclass(frozen=True)
class ShuffleTestConfig:
    n_permutations: int = 200
    block_hours: int = 24      # 偏移必须是它的整数倍（保留日内/funding 相位）
    alpha: float = 0.05
    seed: int = 20260814       # 冻结种子：同种子必须复现同分布


@dataclass
class ShuffleTestResult:
    n_permutations: int
    block_hours: int
    observed_avg_net: float
    shuffled_mean: float
    shuffled_p05: float
    shuffled_p50: float
    shuffled_p95: float
    perm_p_value: float        # 观察值在零假设下的单侧 p（越小越有择时信息）
    vanish_p_value: float      # 随机择时 edge<=0 的概率（越小伪影越实锤）
    artifact_detected: bool    # vanish_p<=alpha 且 perm_p>alpha：carry 解释全部
    distinctive: bool          # perm_p<=alpha：edge 显著异于随机择时
    timing_on_carry: bool      # 真择时 alpha 叠加在结构性 carry 上（审计标，放行）
    passed: bool
    blocker: str | None
    shuffled_avg_nets: list[float] = field(default_factory=list)
    # 平移量的作用域与分辨率（v2.16）。单币版每个币各抽一个平移量，互异组合数
    # 远大于排列数，这三项留 None；篮子版是**单个**全局平移量，可取值数由最短
    # 历史的腿决定，必须如实报出来--否则读者无法判断 perm_p 的粒度。
    shift_scope: str | None = None
    distinct_shifts_available: int | None = None
    distinct_shifts_drawn: int | None = None


@dataclass(frozen=True)
class _EventGeometry:
    """事件在（窗口内）bar/funding 数组上的位置几何，供轮转复用。"""

    symbol: str
    entry_pos: int
    hold_bars: int
    direction: int
    settle_lo: int             # funding 数组上 (entry, exit] 结算区间的起始下标
    settle_hi: int


def _event_geometries(
    events: list[SignalEvent], symbol_data: dict[str, SymbolData]
) -> list[_EventGeometry]:
    geoms: list[_EventGeometry] = []
    for e in events:
        data = symbol_data[e.symbol]
        if e.exit_ts is None:
            continue
        entry_pos = int(data.ohlcv.index.searchsorted(e.entry_ts))
        exit_pos = int(data.ohlcv.index.searchsorted(e.exit_ts))
        hold = max(exit_pos - entry_pos, 0)
        settle_lo = int(data.funding.index.searchsorted(e.entry_ts, side="right"))
        settle_hi = int(data.funding.index.searchsorted(e.exit_ts, side="right"))
        geoms.append(
            _EventGeometry(e.symbol, entry_pos, hold, e.direction, settle_lo, settle_hi)
        )
    return geoms


def block_shuffle_test(
    observed_avg_net: float,
    events: list[SignalEvent],
    symbol_data: dict[str, SymbolData],
    *,
    leverage: float,
    backtest_config: BacktestConfig,
    config: ShuffleTestConfig | None = None,
) -> ShuffleTestResult:
    """块置换洗牌：破坏信号-市场对齐，edge 必须随之消失。

    funding 的零假设近似：把事件的结算区间按「偏移小时数/8」整体平移（偏移是
    24h 倍数 -> 平移量为整数个结算；跨已登记空洞时计数近似，可接受--空洞窗口
    的信号本就被 fail-closed 剔除，存活事件远离空洞边界）。
    """
    config = config or ShuffleTestConfig()
    if config.n_permutations < 1:
        raise ExecutionShellError("n_permutations must be >= 1")
    if config.block_hours % FUNDING_SETTLEMENT_HOURS != 0:
        raise ExecutionShellError(
            f"block_hours {config.block_hours} must be a multiple of "
            f"{FUNDING_SETTLEMENT_HOURS} to preserve funding settlement phase"
        )

    closes = {
        s: d.ohlcv["close"].to_numpy(dtype=float) for s, d in symbol_data.items()
    }
    # 逐 bar 步进收益（非循环：窗口永不跨越人为接缝，见模块 docstring）
    step_ret = {
        s: c[1:] / c[:-1] - 1.0 for s, c in closes.items()
    }
    fund_vals = {
        s: d.funding["rate"].to_numpy(dtype=float) if not d.funding.empty
        else np.array([])
        for s, d in symbol_data.items()
    }

    for s, c in closes.items():
        max_blocks = len(c) // config.block_hours
        if max_blocks < 3:
            raise ExecutionShellError(
                f"{s}: window too short for block shuffle "
                f"({len(c)} bars, need >= {3 * config.block_hours})"
            )

    geoms = _event_geometries(events, symbol_data)
    if not geoms:
        raise ExecutionShellError("no settled events available for shuffle test")

    # 逐事件可行起点范围：24h 整数倍对齐（保相位），且 entry+hold 不越界
    admissible = {}
    for g in geoms:
        key = (g.symbol, g.hold_bars)
        if key not in admissible:
            span = (len(closes[g.symbol]) - g.hold_bars) // config.block_hours
            if span < 1:
                raise ExecutionShellError(
                    f"{g.symbol}: hold {g.hold_bars}h leaves no admissible "
                    "rotation range"
                )
            admissible[key] = span * config.block_hours

    # 逐币成本（v2.27 滑点分档）：洗牌零分布必须与真实结算用**同一套**成本，
    # 否则观测值按逐币扣、零分布按平档扣，perm_p 的差异里混进成本口径差。
    cost_by_symbol = {
        s: round_trip_cost(leverage, backtest_config, s) for s in closes
    }
    rng = np.random.default_rng(config.seed)
    shuffled = np.empty(config.n_permutations, dtype=float)

    for p in range(config.n_permutations):
        offsets = {
            s: int(rng.integers(1, len(c) // config.block_hours)) * config.block_hours
            for s, c in closes.items()
        }
        nets = np.empty(len(geoms), dtype=float)
        for i, g in enumerate(geoms):
            k = offsets[g.symbol]
            pos = (g.entry_pos + k) % admissible[(g.symbol, g.hold_bars)]
            seg = step_ret[g.symbol][np.arange(pos, pos + g.hold_bars)]
            price_ret = float(np.prod(1.0 + seg) - 1.0)

            fv = fund_vals[g.symbol]
            if len(fv) and g.settle_hi > g.settle_lo:
                shift = (g.settle_lo + k // FUNDING_SETTLEMENT_HOURS) % len(fv)
                # 结算区间按整数个结算平移；区间本身不跨轮转接缝时即为精确映射
                span = g.settle_hi - g.settle_lo
                fsum = float(fv[(np.arange(shift, shift + span)) % len(fv)].sum())
            else:
                fsum = 0.0

            gross = g.direction * price_ret * leverage
            funding_margin = -g.direction * fsum * leverage
            nets[i] = gross + funding_margin - cost_by_symbol[g.symbol]
        shuffled[p] = float(nets.mean())

    return _shuffle_verdict(observed_avg_net, shuffled, config)


def _shuffle_verdict(
    observed_avg_net: float,
    shuffled: "np.ndarray",
    config: ShuffleTestConfig,
) -> ShuffleTestResult:
    """洗牌双判定的**唯一**实现（单币与篮子共用）。

    抽出来的理由：这里住着评审 Q5 的修正（「真择时 + 结构性 carry」双真案例不算
    伪影，打标放行）。篮子口径若另写一份判定，那个修正迟早只在一边生效。
    """
    perm_p = (
        (1.0 + float(np.sum(shuffled >= observed_avg_net)))
        / (1.0 + config.n_permutations)
    )
    vanish_p = (
        (1.0 + float(np.sum(shuffled <= 0.0)))
        / (1.0 + config.n_permutations)
    )
    distinctive = perm_p <= config.alpha
    # 伪影 = carry 解释全部：随机择时稳定赚钱 **且** 观察值不比随机择时更好。
    # 择时有区分度 + carry 底仓（双真）不算伪影，打审计标放行（评审 Q5 修正）。
    artifact = vanish_p <= config.alpha and not distinctive
    timing_on_carry = vanish_p <= config.alpha and distinctive

    if artifact:
        blocker = "SHUFFLE_EDGE_STRUCTURAL"
    elif not distinctive:
        blocker = "SHUFFLE_EDGE_NOT_DISTINCTIVE"
    else:
        blocker = None

    return ShuffleTestResult(
        n_permutations=config.n_permutations,
        block_hours=config.block_hours,
        observed_avg_net=round(observed_avg_net, 6),
        shuffled_mean=round(float(shuffled.mean()), 6),
        shuffled_p05=round(float(np.percentile(shuffled, 5)), 6),
        shuffled_p50=round(float(np.percentile(shuffled, 50)), 6),
        shuffled_p95=round(float(np.percentile(shuffled, 95)), 6),
        perm_p_value=round(perm_p, 6),
        vanish_p_value=round(vanish_p, 6),
        artifact_detected=artifact,
        distinctive=distinctive,
        timing_on_carry=timing_on_carry,
        passed=blocker is None,
        blocker=blocker,
        shuffled_avg_nets=[round(float(x), 6) for x in shuffled],
    )


# --------------------------------------------
# 门 6：机制可证伪交互项检验
# --------------------------------------------


@dataclass(frozen=True)
class MechanismTestConfig:
    n_bins: int = 3            # 三分位（>=60 事件时每箱 >=20）
    n_bootstrap: int = 2000
    alpha: float = 0.05
    seed: int = 20260815       # 冻结种子
    min_events_per_bin: int = 10


@dataclass
class MechanismTestResult:
    check_method: str
    n_events: int
    bin_edges: list[float]     # n_bins-1 个切点（按 entry_abs_z）
    bin_mean_nets: list[float]
    top_bottom_contrast: float
    contrast_ci_low: float
    contrast_ci_high: float
    spearman: float
    passed: bool
    blocker: str | None
    audit_details: dict[str, Any] = field(default_factory=dict)


def mechanism_interaction_test(
    per_event: list[dict[str, Any]],
    *,
    check_method: str,
    params: dict[str, Any] | None = None,
    counterfactual_per_event: list[dict[str, Any]] | None = None,
    config: MechanismTestConfig | None = None,
) -> MechanismTestResult:
    """实测注册的条件预测。

    支持四种形状（v2.1 评审补充项--单一形状会系统性偏向某类策略）：

    - ``edge_increases_in_entry_abs_z``：edge 随入场 |z| 增强（funding 反转模板）；
    - ``edge_monotonic_in_condition_quantile``：edge 随条件变量分位单调增强
      （通用；per_event 里的 ``condition_var`` 字段，方向由 ``direction`` 声明）；
    - ``edge_sign_flip_across_threshold``：条件变量越阈值后 edge 符号翻转
      （``threshold`` 声明）；
    - ``edge_concentrates_in_regime``：效应集中在 regime 子样本（``regime_var``
      布尔字段声明 regime 内 = True）。

    判定量统一为「对比组的 bootstrap 95% CI 下界 > 0 且方向符合声明」。
    叙事再漂亮，交互项方向不对或置信区间含零 -> NOT_CONFIRMED，出局。
    """
    config = config or MechanismTestConfig()
    params = params or {}
    if check_method == "edge_increases_in_entry_abs_z":
        rows = [r for r in per_event if r.get("entry_abs_z") is not None]
        return _tercile_contrast(
            rows, z_key="entry_abs_z", net_key="net_margin_ret",
            check_method=check_method, config=config,
        )
    if check_method == "edge_monotonic_in_condition_quantile":
        rows = [r for r in per_event if r.get("condition_var") is not None]
        # direction 是**声明**，不是拟合出来的：声明 decreasing 就把自变量取负，
        # 于是「顶三分位减底三分位 > 0」在两个方向下含义一致。不允许事后按哪个
        # 方向显著就报哪个方向--那正是门 6 要挡的叙事洗白。
        if params.get("direction") == "decreasing":
            rows = [dict(r, condition_var=-float(r["condition_var"])) for r in rows]
        return _tercile_contrast(
            rows, z_key="condition_var", net_key="net_margin_ret",
            check_method=check_method, config=config,
        )
    if check_method == "edge_sign_flip_across_threshold":
        return _threshold_sign_flip(
            per_event, check_method=check_method, config=config,
            threshold=params.get("threshold_tier"),
        )
    if check_method == "edge_concentrates_in_regime":
        return _regime_contrast(per_event, check_method=check_method, config=config)
    if check_method == "edge_weakens_without_oi_growth":
        return _m2_oi_filter_ablation(
            per_event,
            counterfactual_per_event or [],
            check_method=check_method,
            config=config,
        )
    raise ExecutionShellError(
        f"mechanism check {check_method!r} not implemented in layer-2 "
        "(candidate_spec_v2.MECHANISM_CHECKS is the closed registry)"
    )


def _m2_oi_filter_ablation(
    primary_rows: list[dict[str, Any]],
    without_oi_rows: list[dict[str, Any]],
    *,
    check_method: str,
    config: MechanismTestConfig,
) -> MechanismTestResult:
    """M2 门 6：正式策略均值必须显著高于只移除 ``oi24>0`` 的反事实。"""
    primary = np.asarray(
        [float(row["net_margin_ret"]) for row in primary_rows], dtype=float
    )
    without_oi = np.asarray(
        [float(row["net_margin_ret"]) for row in without_oi_rows], dtype=float
    )
    min_events = config.n_bins * config.min_events_per_bin
    timestamps_present = all(row.get("entry_ts") for row in [
        *primary_rows, *without_oi_rows,
    ])
    all_days = sorted({
        pd.Timestamp(row["entry_ts"]).floor("D")
        for row in [*primary_rows, *without_oi_rows]
        if row.get("entry_ts")
    })
    if (
        len(primary) < min_events
        or len(without_oi) < min_events
        or not timestamps_present
        or len(all_days) < min_events
    ):
        return MechanismTestResult(
            check_method=check_method,
            n_events=int(len(primary)),
            bin_edges=[],
            bin_mean_nets=[],
            top_bottom_contrast=0.0,
            contrast_ci_low=0.0,
            contrast_ci_high=0.0,
            spearman=0.0,
            passed=False,
            blocker=(
                "mechanism_sample_too_thin("
                f"primary={len(primary)},without_oi={len(without_oi)},"
                f"utc_days={len(all_days)},timestamps_present={timestamps_present})"
            ),
            audit_details={
                "primary_n_events": int(len(primary)),
                "without_oi_n_events": int(len(without_oi)),
                "utc_day_blocks": int(len(all_days)),
                "timestamps_present": timestamps_present,
            },
        )

    primary_mean = float(primary.mean())
    without_oi_mean = float(without_oi.mean())
    contrast = primary_mean - without_oi_mean

    day_pos = {day: i for i, day in enumerate(all_days)}
    primary_sum = np.zeros(len(all_days), dtype=float)
    primary_count = np.zeros(len(all_days), dtype=int)
    without_sum = np.zeros(len(all_days), dtype=float)
    without_count = np.zeros(len(all_days), dtype=int)
    for row in primary_rows:
        i = day_pos[pd.Timestamp(row["entry_ts"]).floor("D")]
        primary_sum[i] += float(row["net_margin_ret"])
        primary_count[i] += 1
    for row in without_oi_rows:
        i = day_pos[pd.Timestamp(row["entry_ts"]).floor("D")]
        without_sum[i] += float(row["net_margin_ret"])
        without_count[i] += 1

    rng = np.random.default_rng(config.seed)
    boots = np.empty(config.n_bootstrap, dtype=float)
    for i in range(config.n_bootstrap):
        # 配对抽取同一批 UTC 日，保留日内跨币共振和两策略之间的市场状态相关性。
        selected = rng.integers(0, len(all_days), len(all_days))
        p_count = int(primary_count[selected].sum())
        w_count = int(without_count[selected].sum())
        if p_count == 0 or w_count == 0:
            raise ExecutionShellError(
                "M2 daily block bootstrap sampled an empty strategy path"
            )
        p_mean = float(primary_sum[selected].sum() / p_count)
        w_mean = float(without_sum[selected].sum() / w_count)
        boots[i] = p_mean - w_mean
    ci_low, ci_high = (float(x) for x in np.percentile(boots, [2.5, 97.5]))
    passed = primary_mean > 0.0 and ci_low > 0.0
    blocker = None if passed else "M2_OI_GROWTH_FILTER_NOT_CONFIRMED"
    return MechanismTestResult(
        check_method=check_method,
        n_events=int(len(primary)),
        bin_edges=[],
        # 保持既有通用字段，同时在 audit_details 里给出不含歧义的标签。
        bin_mean_nets=[round(without_oi_mean, 6), round(primary_mean, 6)],
        top_bottom_contrast=round(contrast, 6),
        contrast_ci_low=round(ci_low, 6),
        contrast_ci_high=round(ci_high, 6),
        spearman=0.0,
        passed=passed,
        blocker=blocker,
        audit_details={
            "comparison": "primary_minus_without_oi_growth_filter",
            "primary_n_events": int(len(primary)),
            "without_oi_n_events": int(len(without_oi)),
            "utc_day_blocks": int(len(all_days)),
            "bootstrap_block": "paired_UTC_calendar_day",
            "primary_avg_net": round(primary_mean, 6),
            "without_oi_avg_net": round(without_oi_mean, 6),
            "requires_primary_avg_net_positive": True,
            "requires_contrast_ci_low_positive": True,
        },
    )


def _tercile_contrast(
    rows: list[dict[str, Any]],
    *,
    z_key: str,
    net_key: str,
    check_method: str,
    config: MechanismTestConfig,
) -> MechanismTestResult:
    """三分位顶底对比（形状 1/2 共用）：高箱 - 低箱 edge 的 CI 下界 > 0。"""
    n = len(rows)
    thin = n < config.n_bins * config.min_events_per_bin

    if thin:
        return MechanismTestResult(
            check_method=check_method,
            n_events=n,
            bin_edges=[],
            bin_mean_nets=[],
            top_bottom_contrast=0.0,
            contrast_ci_low=0.0,
            contrast_ci_high=0.0,
            spearman=0.0,
            passed=False,
            blocker=f"mechanism_sample_too_thin({n}_events)",
        )

    z = np.array([float(r[z_key]) for r in rows])
    net = np.array([float(r[net_key]) for r in rows])

    def _contrast(zv: np.ndarray, nv: np.ndarray) -> tuple[float, list[float], list[float]]:
        order = np.argsort(zv, kind="stable")
        bins = np.array_split(order, config.n_bins)
        means = [float(nv[b].mean()) for b in bins]
        edges = [float(zv[b][-1]) for b in bins[:-1]]
        return means[-1] - means[0], means, edges

    contrast, bin_means, bin_edges = _contrast(z, net)

    rng = np.random.default_rng(config.seed)
    boots = np.empty(config.n_bootstrap, dtype=float)
    for b in range(config.n_bootstrap):
        idx = rng.integers(0, n, n)
        boots[b] = _contrast(z[idx], net[idx])[0]
    ci_low, ci_high = (float(x) for x in np.percentile(boots, [2.5, 97.5]))

    spearman = float(pd.Series(net).corr(pd.Series(z), method="spearman"))

    passed = ci_low > 0.0
    return MechanismTestResult(
        check_method=check_method,
        n_events=n,
        bin_edges=[round(e, 4) for e in bin_edges],
        bin_mean_nets=[round(m, 6) for m in bin_means],
        top_bottom_contrast=round(contrast, 6),
        contrast_ci_low=round(ci_low, 6),
        contrast_ci_high=round(ci_high, 6),
        spearman=round(spearman, 4),
        passed=passed,
        blocker=None if passed else "MECHANISM_PREDICTION_NOT_CONFIRMED",
    )


def _threshold_sign_flip(
    per_event: list[dict[str, Any]],
    *,
    check_method: str,
    config: MechanismTestConfig,
    threshold: float | None = None,
) -> MechanismTestResult:
    """形状 3：条件变量越过阈值后 edge 符号翻转。

    判定：两侧子样本均值差的 bootstrap 95% CI 不含零（翻转显著），
    且两侧各自均值符号相反（真的翻转而不是整体偏移）。声明见
    ``falsifiable_prediction.parameters = {var, threshold_tier}``。

    阈值口径（v2.13 修正）：**用声明的结构性档位**（condition_var 已是
    expanding 分位，档位 ∈ {0.3,0.5,0.7} 与之同尺度）。此前缺省用样本中位数
    分半--那是从数据里读出分界点，等于让「阈值在哪」由结果决定，而形状 3 的
    全部意义是事前指定分界点再看符号有没有翻。缺省中位数仅在未声明时保留，
    并在 blocker 里显式标注 `unregistered_threshold`，不让它静默通过。
    """
    rows = [r for r in per_event if r.get("condition_var") is not None]
    n = len(rows)
    if n < 2 * config.min_events_per_bin:
        return MechanismTestResult(
            check_method=check_method, n_events=n, bin_edges=[], bin_mean_nets=[],
            top_bottom_contrast=0.0, contrast_ci_low=0.0, contrast_ci_high=0.0,
            spearman=0.0, passed=False,
            blocker=f"mechanism_sample_too_thin({n}_events)",
        )

    z = np.array([float(r["condition_var"]) for r in rows])
    net = np.array([float(r["net_margin_ret"]) for r in rows])
    registered = threshold is not None
    thr = float(threshold) if registered else float(np.median(z))
    below, above = net[z < thr], net[z >= thr]
    if len(below) < config.min_events_per_bin or len(above) < config.min_events_per_bin:
        # 声明的档位把样本切得太偏（例如 0.7 档下高侧只剩 3 个事件）：
        # fail-closed，不换档位重切--换档位就是网格搜阈值。
        return MechanismTestResult(
            check_method=check_method, n_events=n, bin_edges=[round(thr, 4)],
            bin_mean_nets=[], top_bottom_contrast=0.0,
            contrast_ci_low=0.0, contrast_ci_high=0.0, spearman=0.0, passed=False,
            blocker=(
                f"mechanism_sample_too_thin(below={len(below)},above={len(above)}"
                f"@tier={thr})"
            ),
        )
    m_below, m_above = float(below.mean()), float(above.mean())

    rng = np.random.default_rng(config.seed)
    boots = np.empty(config.n_bootstrap, dtype=float)
    for b in range(config.n_bootstrap):
        i1 = rng.integers(0, len(below), len(below))
        i2 = rng.integers(0, len(above), len(above))
        boots[b] = float(above[i2].mean() - below[i1].mean())
    ci_low, ci_high = (float(x) for x in np.percentile(boots, [2.5, 97.5]))

    flipped = (m_below < 0 < m_above) or (m_above < 0 < m_below)
    significant = not (ci_low <= 0.0 <= ci_high)
    passed = flipped and significant and registered
    return MechanismTestResult(
        check_method=check_method,
        n_events=n,
        bin_edges=[round(thr, 4)],
        bin_mean_nets=[round(m_below, 6), round(m_above, 6)],
        top_bottom_contrast=round(m_above - m_below, 6),
        contrast_ci_low=round(ci_low, 6),
        contrast_ci_high=round(ci_high, 6),
        spearman=0.0,
        passed=passed,
        blocker=(
            None if passed
            else "MECHANISM_THRESHOLD_UNREGISTERED(median_fallback)" if not registered
            else "MECHANISM_PREDICTION_NOT_CONFIRMED"
        ),
    )


def _regime_contrast(
    per_event: list[dict[str, Any]],
    *,
    check_method: str,
    config: MechanismTestConfig,
) -> MechanismTestResult:
    """形状 4：效应集中在声明的 regime 子样本内，regime 外显著减弱。

    判定：regime 内均值 - 外均值的 bootstrap 95% CI 下界 > 0。
    regime 布尔字段见 per_event 的 ``regime_var``。
    """
    rows = [r for r in per_event if r.get("regime_var") is not None]
    inside = np.array([
        float(r["net_margin_ret"]) for r in rows if bool(r["regime_var"])
    ])
    outside = np.array([
        float(r["net_margin_ret"]) for r in rows if not bool(r["regime_var"])
    ])
    n = len(rows)
    if len(inside) < config.min_events_per_bin or len(outside) < config.min_events_per_bin:
        return MechanismTestResult(
            check_method=check_method, n_events=n, bin_edges=[], bin_mean_nets=[],
            top_bottom_contrast=0.0, contrast_ci_low=0.0, contrast_ci_high=0.0,
            spearman=0.0, passed=False,
            blocker=f"mechanism_sample_too_thin({n}_events)",
        )

    m_in, m_out = float(inside.mean()), float(outside.mean())
    rng = np.random.default_rng(config.seed)
    boots = np.empty(config.n_bootstrap, dtype=float)
    for b in range(config.n_bootstrap):
        i1 = rng.integers(0, len(inside), len(inside))
        i2 = rng.integers(0, len(outside), len(outside))
        boots[b] = float(inside[i1].mean() - outside[i2].mean())
    ci_low, ci_high = (float(x) for x in np.percentile(boots, [2.5, 97.5]))

    passed = ci_low > 0.0
    return MechanismTestResult(
        check_method=check_method,
        n_events=n,
        bin_edges=[],
        bin_mean_nets=[round(m_in, 6), round(m_out, 6)],
        top_bottom_contrast=round(m_in - m_out, 6),
        contrast_ci_low=round(ci_low, 6),
        contrast_ci_high=round(ci_high, 6),
        spearman=0.0,
        passed=passed,
        blocker=None if passed else "MECHANISM_PREDICTION_NOT_CONFIRMED",
    )


# Gate 6's role (user decision 2026-09-28, option 1): it keeps blocking every spec
# without the declaration; for specs that declare validation_channel_v1 it is computed
# and reported exactly as before but does not enter `blockers`.  Same pattern as gate 2.
GATE_6_CHANNEL_ROLE = (
    "disclosure_only: validation_channel_v1 computes and reports the mechanism "
    "interaction test but does not block on it (user decision 2026-09-28)"
)


def mechanism_gate_is_blocking(spec: dict[str, Any]) -> bool:
    """Gate 6 blocks every spec except those that declare the validation channel."""
    return not spec_uses_validation_channel(spec)


def run_mechanism_gate(
    spec: dict[str, Any],
    per_event: list[dict[str, Any]],
    prepared: PreparedBacktest,
    *,
    backtest_config: BacktestConfig,
    config: MechanismTestConfig | None = None,
) -> MechanismTestResult:
    """Gate 6 on one run: the declared prediction, with M2's counterfactual rows.

    Shared by the layer-2 suite (discovery) and the validation runner (a disclosure on
    the window events), so both test the same thing in the same way.
    """
    counterfactual_rows: list[dict[str, Any]] | None = None
    if prepared.mechanism_events:
        counterfactual_rows = []
        for event in prepared.mechanism_events:
            if event.exit_price is None:
                continue
            pnl = settle_event(
                event,
                prepared.symbol_data[event.symbol],
                prepared.leverage,
                backtest_config,
            )
            counterfactual_rows.append({
                "symbol": event.symbol,
                "entry_ts": str(event.entry_ts),
                "exit_ts": str(event.exit_ts),
                "net_margin_ret": pnl.net_margin_ret,
            })
    prediction = spec["falsifiable_prediction"]
    return mechanism_interaction_test(
        per_event,
        check_method=prediction["check_method"],
        params=prediction.get("parameters"),
        counterfactual_per_event=counterfactual_rows,
        config=config,
    )


def mechanism_to_audit_dict(
    spec: dict[str, Any],
    mechanism: MechanismTestResult,
    *,
    is_blocking: bool,
    role: str,
) -> dict[str, Any]:
    """Gate 6 audit block: `blocker` is always reported, `is_blocking` says if it counts."""
    return {
        "check_method": mechanism.check_method,
        # 声明参数必须进审计：否则半年后读制品的人无法回答「这次机制检验用的是
        # 哪个条件变量、哪个档位」，而那两项恰好决定了 n_events 与分箱口径。
        "declared_parameters": spec["falsifiable_prediction"].get("parameters"),
        "n_events": mechanism.n_events,
        "bin_edges": mechanism.bin_edges,
        "bin_mean_nets": mechanism.bin_mean_nets,
        "top_bottom_contrast": mechanism.top_bottom_contrast,
        "contrast_ci": [mechanism.contrast_ci_low, mechanism.contrast_ci_high],
        "spearman": mechanism.spearman,
        "details": mechanism.audit_details,
        "passed": mechanism.passed,
        "blocker": mechanism.blocker,
        "is_blocking": bool(is_blocking),
        "role": role,
    }


# --------------------------------------------
# 层②套件入口：回测（门 1/3/5）+ 门 6 + 门 7
# --------------------------------------------


def gates_to_audit_json(
    spec: dict[str, Any],
    backtest_summary: dict[str, Any],
    backtest_blockers: list[str],
    shuffle: ShuffleTestResult,
    mechanism: MechanismTestResult,
    load_reports: list[Any],
    *,
    code_commit: str,
    survival: dict[str, Any] | None = None,
    multiple_testing: dict[str, Any] | None = None,
    orthogonality: dict[str, Any] | None = None,
    extra_blockers: list[str] | None = None,
    per_side_disclosure: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """层②套件审计制品（调用方落盘）。blockers 聚合 = 各硬门之并。

    per_side_disclosure 是门 7 按边平移的并列读数，**不进入 blockers**。
    声明验证通道的规格，门 6 同样只披露（`mechanism_gate_is_blocking`）。
    """
    mechanism_blocks = mechanism_gate_is_blocking(spec)
    blockers = [*backtest_blockers]
    if shuffle.blocker:
        blockers.append(shuffle.blocker)
    if mechanism.blocker and mechanism_blocks:
        blockers.append(mechanism.blocker)
    if survival:
        blockers.extend(survival.get("blockers") or [])
    # Gate 2 blocks unless the spec declared the validation channel (2026-09-28), in
    # which case significance is tested on a frozen forward window and the global-N
    # DSR here is disclosure only.  Missing key = historical behaviour (blocking).
    if (
        multiple_testing
        and multiple_testing.get("blocker")
        and multiple_testing.get("is_blocking", True)
    ):
        blockers.append(multiple_testing["blocker"])
    if orthogonality:
        blockers.extend(orthogonality.get("blockers") or [])
    blockers.extend(extra_blockers or [])
    return {
        "kind": "v2_layer2_gate_suite",
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "spec_id": spec["spec_id"],
        "hunting_ground": spec["hunting_ground"],
        "code_commit": code_commit,
        # 显著性政策（2026-09-28）：None = 历史口径（门 2 阻断）。
        "significance_policy": spec.get(SIGNIFICANCE_POLICY_KEY),
        # 成本口径（2026-09-28）：历史规格 = 冻结 v2.27 档位；v3 = 声明的实测快照。
        "cost_model": describe_cost_model(spec),
        # 执行包装是否合程序层标准（v2.28）。**只披露、不进 blockers**：强制点在
        # 注册前（`prereg_feasibility`，零 N），这里是让任何一份正式结果都能被看出
        # 它用的是哪种包装。历史猎场记 grandfathered，与"通过了标准"区分开。
        "wrapper_standard_compliance": wrapper_standard_compliance(spec),
        "backtest_summary": backtest_summary,
        # Same computation either way; only the role differs (gate 2 / MAE v2 pattern).
        "gate_6_mechanism": mechanism_to_audit_dict(
            spec,
            mechanism,
            is_blocking=mechanism_blocks,
            role="hard_gate" if mechanism_blocks else GATE_6_CHANNEL_ROLE,
        ),
        "gate_7_shuffle": {
            "n_permutations": shuffle.n_permutations,
            "block_hours": shuffle.block_hours,
            "observed_avg_net": shuffle.observed_avg_net,
            "shuffled_mean": shuffle.shuffled_mean,
            "shuffled_p05_p50_p95": [
                shuffle.shuffled_p05, shuffle.shuffled_p50, shuffle.shuffled_p95,
            ],
            "perm_p_value": shuffle.perm_p_value,
            "vanish_p_value": shuffle.vanish_p_value,
            "artifact_detected": shuffle.artifact_detected,
            "distinctive": shuffle.distinctive,
            "timing_alpha_on_structural_carry": shuffle.timing_on_carry,
            # 平移分辨率（v2.16）：篮子版只有**一个**全局平移量，可取值数由最短
            # 历史的腿决定。读 perm_p 的人必须看得见它是在多少个互异平移量上算出
            # 来的--否则一个被量化到 1/24 粒度的 p 值和一个真正 200 次排列的
            # p 值在制品里长得一模一样。单币版每币各抽一个，组合数远大于排列数，
            # 三项为 None。
            "shift_scope": shuffle.shift_scope,
            "distinct_shifts_available": shuffle.distinct_shifts_available,
            "distinct_shifts_drawn": shuffle.distinct_shifts_drawn,
            "passed": shuffle.passed,
            "blocker": shuffle.blocker,
            "shuffled_avg_nets": shuffle.shuffled_avg_nets,
        },
        **({"gate_7_per_side_disclosure": per_side_disclosure} if per_side_disclosure else {}),
        **({"gate_3_survival": survival} if survival else {}),
        **({"gate_2_multiple_testing": multiple_testing} if multiple_testing else {}),
        **({"gate_4_orthogonality": orthogonality} if orthogonality else {}),
        "load_reports": [getattr(r, "__dict__", r) for r in load_reports],
        "blockers": blockers,
        "eligible_for_validation": not blockers,
        "eligible_for_holdout": False,
        "eligible_for_promotion": False,
    }


def run_layer2_gate_suite(
    spec: dict[str, Any],
    *,
    as_of: str,
    backtest_config: BacktestConfig | None = None,
    shuffle_config: ShuffleTestConfig | None = None,
    mechanism_config: MechanismTestConfig | None = None,
    survival_config: SurvivalConfig | None = None,
    multiple_testing_config: MultipleTestingConfig | None = None,
    orthogonality_config: OrthogonalityConfig | None = None,
    orthogonality_references: tuple[ReferenceSeries, ...] | None = None,
    orthogonality_as_of: str = ORTHOGONALITY_AS_OF,
    trial_ledger: GlobalTrialLedger | None = None,
    code_commit: str = "uncommitted",
) -> dict[str, Any]:
    """层②完整准入套件：门 1/3/5（回测器）+ 门 2（DSR）+ 门 3 生存组 +
    门 4（正交性）+ 门 6（机制）+ 门 7（洗牌）。

    即使回测器已有 blocker 也继续跑全部门：诊断信息必须完整产出，淘汰也要
    淘汰得明白（后续批次编排器据此做形态 A/B 归因）。

    门 2 口径：DSR 的试验数 N 取**全局账本**（种子历史 8（v2.4）+ 已登记条目），
    不接受调用方自报 N（防放水）；PBO 需要试验矩阵（矿机网格），单候选评估
    记 not_applicable。评估完成后**自动登记**本次试验（source=layer2，幂等：
    同一规格重复评估不膨胀 N）--账本自动统计，不许手填（提案 §2.2 门 2）。

    门 4 口径：参照集 = rejection_ledger 的 **4 个可审计家族**（提案 §12.1 已证
    「16 家族」无实体出处），判定走**持仓序列相关性**而非候选自我声明；参照序列
    的 as_of 冻结（`orthogonality_as_of`），且**不重算家族绩效**--重算等于对被拒
    家族再评估一次，踩 rejection_ledger 的 forbidden_revivals。

    声明 validation_channel_v1 的规格：门 2 与门 6 照算照报、不进 blockers
    （`is_blocking = false`），其余各门照旧阻断。
    """
    errors = validate_candidate_spec(spec)
    if errors:
        raise CandidateSpecError("; ".join(errors))
    # 成本口径在读账本、登记试验之前定下：快照读不出来就不该消耗一次 N。
    backtest_config = resolve_backtest_config(spec, backtest_config)

    ledger = trial_ledger if trial_ledger is not None else GlobalTrialLedger.load()
    trial_id = trial_id_for_spec(spec)
    already_registered = any(e["trial_id"] == trial_id for e in ledger.entries)
    # 本候选已经越过执行边界，DSR 的 N 必须包含它自己。旧口径在首次运行时用
    # “登记前 N”，等到幂等复跑才把自己算进去，会让同一份结果首跑/复跑门槛不同。
    n_trials = ledger.n_trials() if already_registered else ledger.n_trials() + 1

    prepared: PreparedBacktest = prepare_backtest_inputs(spec, as_of=as_of)
    result, load_reports = run_backtest(
        spec, as_of=as_of, config=backtest_config, prepared=prepared
    )

    significance_blocks = not spec_uses_validation_channel(spec)
    multiple_testing: dict[str, Any] = {
        "trial_id": trial_id,
        "n_trials_global": n_trials,
        "ledger_entries": len(ledger.entries),
        "pbo": "not_applicable_single_candidate",
        **deflated_sharpe(
            [p["net_margin_ret"] for p in result.per_event],
            n_trials=n_trials,
            config=multiple_testing_config,
        ),
        # Same computation either way; only the role differs (MAE v2 pattern).
        "is_blocking": significance_blocks,
        "role": "hard_gate" if significance_blocks else (
            "disclosure_only: validation_channel_v1 tests significance on a frozen "
            "forward window with N = shortlist size"
        ),
    }

    # 门 7 按样本单位分派：截面模板的样本是篮子，单币模板的样本是事件。
    # 分派而不是「篮子跳过门 7」--门 7 测的正是「择时有没有信息」，跳过它等于
    # 给新模板开后门（批次 1/2 的 5 个候选全死在这道门上，它是最有信息量的一道）。
    per_side_disclosure: dict[str, Any] | None = None
    if prepared.baskets:
        shuffle = block_shuffle_test_baskets(
            result.avg_net_return,
            prepared.baskets,
            prepared.symbol_data,
            leverage=prepared.leverage,
            backtest_config=backtest_config,
            config=shuffle_config,
        )
        try:
            per_side = block_shuffle_test_baskets_per_side(
                result.avg_net_return,
                prepared.baskets,
                prepared.symbol_data,
                leverage=prepared.leverage,
                backtest_config=backtest_config,
                config=shuffle_config,
            )
            per_side_disclosure = {
                "shift_scope": per_side.shift_scope,
                "distinct_shifts_available": per_side.distinct_shifts_available,
                "distinct_shifts_drawn": per_side.distinct_shifts_drawn,
                "perm_p_value": per_side.perm_p_value,
                "vanish_p_value": per_side.vanish_p_value,
                "distinctive": per_side.distinctive,
                "artifact_detected": per_side.artifact_detected,
                "passed_under_this_null": per_side.passed,
                "blocker_under_this_null": per_side.blocker,
                "decidable_under": "both",
                "note": "并列披露，判定仍用全局平移（提案 §40.3）",
            }
        except ExecutionShellError as exc:
            per_side_disclosure = {
                "measurable": False,
                "reason": str(exc),
                "note": "并列披露，判定仍用全局平移（提案 §40.3）",
            }
    else:
        shuffle = block_shuffle_test(
            result.avg_net_return,
            prepared.events,
            prepared.symbol_data,
            leverage=prepared.leverage,
            backtest_config=backtest_config,
            config=shuffle_config,
        )
    mechanism = run_mechanism_gate(
        spec,
        result.per_event,
        prepared,
        backtest_config=backtest_config,
        config=mechanism_config,
    )
    orthogonality = orthogonality_to_audit_dict(
        orthogonality_test(
            result.per_event,
            candidate_data_inputs=tuple(spec["entry_rule"].get("data_inputs", [])),
            references=orthogonality_references,
            config=orthogonality_config,
            as_of=orthogonality_as_of,
        ),
        hunting_ground=spec["hunting_ground"],
    )
    if prepared.baskets:
        # 门 3 的篮子口径（v2.15）：冲击形状是**离散**而非共同暴走--市场中性篮子
        # 在共同暴走里多空互相抵消，真正杀死它的是各腿同时朝各自不利方向走。
        sf = spec["entry_rule"].get("stop_fraction")
        survival = run_basket_survival_gates(
            prepared.baskets,
            prepared.symbol_data,
            leverage=prepared.leverage,
            backtest_config=backtest_config,
            stop_fraction=float(sf) if sf is not None else None,
            config=survival_config,
            wick_symbol_data={
                sym: load_symbol(sym, as_of, require_funding=True, require_basis=True)[0]
                for sym in spec["symbols"]
            },
            per_event=result.per_event,
        )
    else:
        survival = run_survival_gates(
            prepared.events,
            prepared.symbol_data,
            leverage=prepared.leverage,
            backtest_config=backtest_config,
            stop_fraction=float(spec["entry_rule"].get("stop_fraction", 1.0)),
            config=survival_config,
            wick_symbol_data={
                sym: load_symbol(
                    sym, as_of,
                    require_funding=(
                        "funding" in spec["entry_rule"].get("data_inputs", [])
                    ),
                )[0]
                for sym in spec["symbols"]
            },
        )

    doc = gates_to_audit_json(
        spec,
        backtest_summary={
            "n_events": result.n_events,
            "avg_gross_margin_ret": result.avg_gross_return,
            "avg_net_margin_ret": result.avg_net_return,
            "median_net_margin_ret": result.median_net_return,
            "positive_rate": result.positive_rate,
            "max_drawdown_on_margin": result.max_drawdown_on_margin,
            "liquidation_events": result.liquidation_events,
            "edge_over_cost_ratio": result.edge_over_cost_ratio,
            "exit_reasons": dict(
                Counter(p["exit_reason"] for p in result.per_event)
            ),
        },
        backtest_blockers=result.blockers,
        shuffle=shuffle,
        mechanism=mechanism,
        load_reports=load_reports,
        code_commit=code_commit,
        survival=survival,
        multiple_testing=multiple_testing,
        orthogonality=orthogonality,
        per_side_disclosure=per_side_disclosure,
    )
    if prepared.preparation_audit:
        doc["preparation_audit"] = dict(prepared.preparation_audit)

    # 自动登记（幂等）：本次评估计入全局 N，供后续候选的 DSR 校正
    ledger.record(
        spec,
        source="layer2",
        stats={
            "n_events": result.n_events,
            "avg_net_margin_ret": result.avg_net_return,
            "edge_over_cost_ratio": result.edge_over_cost_ratio,
        },
        blockers=doc["blockers"],
    )
    return doc


def layer2_smoke() -> dict[str, Any]:
    """批次 0/1 冒烟入口：trial 规格在真实本地数据上跑完整层②套件。"""
    import copy

    from quantbox.research.candidate_spec_v2 import TRIAL_SPEC_OK

    return run_layer2_gate_suite(
        copy.deepcopy(TRIAL_SPEC_OK), as_of="2026-07-12", code_commit="smoke"
    )


if __name__ == "__main__":
    import json
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    doc = layer2_smoke()
    n_shown = len(doc["gate_7_shuffle"].pop("shuffled_avg_nets"))
    print(f"[shuffled_avg_nets: {n_shown} values, omitted for console]")
    print(json.dumps(doc, indent=2, ensure_ascii=False))


def _settle_shifted_leg(
    g: _EventGeometry,
    k: int,
    *,
    admissible: dict[tuple[str, int], int],
    step_ret: dict[str, "np.ndarray"],
    fund_vals: dict[str, "np.ndarray"],
    leverage: float,
    cost_by_symbol: dict[str, float],
) -> float:
    """把一条腿平移 k 根 bar 后结算（价格段 + funding 段 + 逐币成本）。"""
    pos = (g.entry_pos + k) % admissible[(g.symbol, g.hold_bars)]
    seg = step_ret[g.symbol][np.arange(pos, pos + g.hold_bars)]
    price_ret = float(np.prod(1.0 + seg) - 1.0)
    fv = fund_vals[g.symbol]
    if len(fv) and g.settle_hi > g.settle_lo:
        shift = (g.settle_lo + k // FUNDING_SETTLEMENT_HOURS) % len(fv)
        span = g.settle_hi - g.settle_lo
        fsum = float(fv[(np.arange(shift, shift + span)) % len(fv)].sum())
    else:
        fsum = 0.0
    return (
        g.direction * price_ret * leverage
        - g.direction * fsum * leverage
        - cost_by_symbol[g.symbol]
    )


def block_shuffle_test_baskets(
    observed_avg_net: float,
    baskets: list[Any],
    symbol_data: dict[str, SymbolData],
    *,
    leverage: float,
    backtest_config: BacktestConfig,
    config: ShuffleTestConfig | None = None,
) -> ShuffleTestResult:
    """门 7 的截面篮子口径（v2.15）。

    与单币版有**两处**结构差别（v2.16 更正：原注写「唯一」，漏了第二条）：

    1. **平移量的作用域**（有意）：单币版给每个币各抽一个平移量，篮子版每个排列
       只抽**一个全局平移量**、所有腿一起移。理由：各腿独立平移会打散腿间同步性，
       市场中性结构随之消失，那检验的就不是「基差排名信号与市场的对齐是否有
       信息」，而是「把一个对冲组合拆成互不相关的裸腿会怎样」--另一个零假设。
       方向上这条是**保守的**：同步平移让零分布更宽、更难拒绝。
    2. **平移量的抽样范围**（原先未记录，v2.16 补上 fail-closed）：全局平移只有
       `min_blocks - 1` 个可取值，其中 `min_blocks` 由**历史最短的那个币**决定。
       原实现对 `symbol_data` 里所有币取 min，包括从未进过任何篮子腿的币--
       宇宙里混进一个上市晚的币就会静默压窄整个零分布。现改为只看**实际用到**
       的腿，并要求可取值数 >= `n_permutations`，否则拒绝给判定：可取值太少时
       200 次排列会大量重复，`perm_p` 被量化到 `1/可取值数` 的粒度上，而观测到的
       perm_p 恰在 α 附近（0.02~0.045），那个量化误差足以翻转判决。
       既有守卫（每币 >= 3 个 block）远不足以保证这一点：min_blocks=3 时 k 只有
       2 个取值，零分布会塌缩成两个点重复 200 次，而报告照旧写 n_permutations=200。

    样本单位仍是篮子（篮子净收益 = 各腿满杠杆净收益的均值，与 `settle_basket`
    同一公式），腿**不是**样本（look_003 教训）。判定复用 `_shuffle_verdict`。
    """
    from quantbox.research.v2_execution_shell import SignalEvent

    config = config or ShuffleTestConfig()
    if config.block_hours % FUNDING_SETTLEMENT_HOURS != 0:
        raise ExecutionShellError(
            f"block_hours {config.block_hours} must be a multiple of "
            f"{FUNDING_SETTLEMENT_HOURS} to preserve funding settlement phase"
        )

    closes = {
        s: d.ohlcv["close"].to_numpy(dtype=float) for s, d in symbol_data.items()
    }
    step_ret = {s: c[1:] / c[:-1] - 1.0 for s, c in closes.items()}
    fund_vals = {
        s: d.funding["rate"].to_numpy(dtype=float) if not d.funding.empty
        else np.array([])
        for s, d in symbol_data.items()
    }
    for s, c in closes.items():
        if len(c) // config.block_hours < 3:
            raise ExecutionShellError(
                f"{s}: window too short for block shuffle ({len(c)} bars)"
            )

    # 逐篮子的腿几何：复用单币的 `_event_geometries`（单一实现），按篮子分组
    grouped: list[list[Any]] = []
    for ev in baskets:
        if ev.exit_ts is None:
            continue
        proxies = [
            SignalEvent(
                symbol=leg.symbol, entry_ts=ev.entry_ts, direction=leg.direction,
                entry_price=leg.entry_price, exit_ts=ev.exit_ts,
                exit_price=leg.exit_price, funding_paid=leg.funding_paid,
            )
            for leg in ev.legs
        ]
        geoms = _event_geometries(proxies, symbol_data)
        if len(geoms) == len(proxies):
            grouped.append(geoms)
    if not grouped:
        raise ExecutionShellError("no settled baskets available for shuffle test")

    admissible: dict[tuple[str, int], int] = {}
    for geoms in grouped:
        for g in geoms:
            key = (g.symbol, g.hold_bars)
            if key in admissible:
                continue
            span = (len(closes[g.symbol]) - g.hold_bars) // config.block_hours
            if span < 1:
                raise ExecutionShellError(
                    f"{g.symbol}: hold {g.hold_bars}h leaves no admissible range"
                )
            admissible[key] = span * config.block_hours

    # 逐币成本（v2.27）：逐腿扣再对篮子取均值，恰好等于按名义加权的
    # `basket_round_trip_cost`，也保持「成本不随腿数放大」这条不变式。
    cost_by_symbol = {
        s: round_trip_cost(leverage, backtest_config, s) for s in closes
    }
    rng = np.random.default_rng(config.seed)
    shuffled = np.empty(config.n_permutations, dtype=float)
    # 只让**实际进过腿**的币约束平移范围（未被选中的宇宙成员不该压窄零分布）
    used_symbols = {g.symbol for geoms in grouped for g in geoms}
    min_blocks = min(len(closes[s]) // config.block_hours for s in used_symbols)
    available_shifts = max(0, min_blocks - 1)
    if available_shifts < config.n_permutations:
        raise ExecutionShellError(
            f"only {available_shifts} distinct global shifts available "
            f"(shortest used symbol has {min_blocks} blocks of "
            f"{config.block_hours}h) but {config.n_permutations} permutations "
            "requested - perm_p would be quantised to "
            f"1/{max(available_shifts, 1)}; refusing to give a verdict"
        )
    drawn_shifts: set[int] = set()

    for p in range(config.n_permutations):
        k_blocks = int(rng.integers(1, min_blocks))
        drawn_shifts.add(k_blocks)
        k = k_blocks * config.block_hours
        basket_nets = np.empty(len(grouped), dtype=float)
        for bi, geoms in enumerate(grouped):
            leg_nets = np.empty(len(geoms), dtype=float)
            for i, g in enumerate(geoms):
                leg_nets[i] = _settle_shifted_leg(
                    g, k, admissible=admissible, step_ret=step_ret,
                    fund_vals=fund_vals, leverage=leverage,
                    cost_by_symbol=cost_by_symbol,
                )
            basket_nets[bi] = float(leg_nets.mean())
        shuffled[p] = float(basket_nets.mean())

    verdict = _shuffle_verdict(observed_avg_net, shuffled, config)
    # 全局平移的分辨率如实进审计：读 perm_p 的人必须能看到它是在多少个互异
    # 平移量上算出来的（单币版每个币各抽一个平移量，组合数远大于此，故为 None）
    verdict.shift_scope = "global_per_permutation"
    verdict.distinct_shifts_available = available_shifts
    verdict.distinct_shifts_drawn = len(drawn_shifts)
    return verdict


def block_shuffle_test_baskets_per_side(
    observed_avg_net: float,
    baskets: list[Any],
    symbol_data: dict[str, SymbolData],
    *,
    leverage: float,
    backtest_config: BacktestConfig,
    config: ShuffleTestConfig | None = None,
) -> ShuffleTestResult:
    """门 7 按边平移（提案 §40）——**另一个零假设**，只作并列披露。

    多头腿共一个 δ_L、空头腿共一个 δ_S，独立抽取。检验的是「两侧相对择时」
    而不是「篮子整体择时」。零分布被市场方向性噪声抬宽，方向保守。
    可取值数为 (B_L-1)×(B_S-1)，抽样从组合网格无放回；对角线 δ_L=δ_S 合法。
    """
    from quantbox.research.v2_execution_shell import SignalEvent

    config = config or ShuffleTestConfig()
    if config.block_hours % FUNDING_SETTLEMENT_HOURS != 0:
        raise ExecutionShellError(
            f"block_hours {config.block_hours} must be a multiple of "
            f"{FUNDING_SETTLEMENT_HOURS} to preserve funding settlement phase"
        )

    closes = {s: d.ohlcv["close"].to_numpy(dtype=float) for s, d in symbol_data.items()}
    step_ret = {s: c[1:] / c[:-1] - 1.0 for s, c in closes.items()}
    fund_vals = {
        s: d.funding["rate"].to_numpy(dtype=float) if not d.funding.empty
        else np.array([])
        for s, d in symbol_data.items()
    }
    grouped: list[list[Any]] = []
    for ev in baskets:
        if ev.exit_ts is None:
            continue
        proxies = [
            SignalEvent(
                symbol=leg.symbol, entry_ts=ev.entry_ts, direction=leg.direction,
                entry_price=leg.entry_price, exit_ts=ev.exit_ts,
                exit_price=leg.exit_price, funding_paid=leg.funding_paid,
            )
            for leg in ev.legs
        ]
        geoms = _event_geometries(proxies, symbol_data)
        if len(geoms) == len(proxies):
            grouped.append(geoms)
    if not grouped:
        raise ExecutionShellError("no settled baskets available for per-side shuffle")

    admissible: dict[tuple[str, int], int] = {}
    for geoms in grouped:
        for g in geoms:
            key = (g.symbol, g.hold_bars)
            if key in admissible:
                continue
            span = (len(closes[g.symbol]) - g.hold_bars) // config.block_hours
            if span < 1:
                raise ExecutionShellError(
                    f"{g.symbol}: hold {g.hold_bars}h leaves no admissible range"
                )
            admissible[key] = span * config.block_hours

    long_syms = {g.symbol for geoms in grouped for g in geoms if g.direction > 0}
    short_syms = {g.symbol for geoms in grouped for g in geoms if g.direction < 0}
    if not long_syms or not short_syms:
        raise ExecutionShellError("per-side shift needs both long and short legs")
    min_L = min(len(closes[s]) // config.block_hours for s in long_syms)
    min_S = min(len(closes[s]) // config.block_hours for s in short_syms)
    if min_L < 3 or min_S < 3:
        raise ExecutionShellError(
            f"per-side shift needs >=3 blocks each side (long={min_L}, short={min_S})"
        )
    available = (min_L - 1) * (min_S - 1)
    if available < config.n_permutations:
        raise ExecutionShellError(
            f"only {available} distinct per-side shift pairs available "
            f"(long blocks={min_L}, short blocks={min_S}) but "
            f"{config.n_permutations} permutations requested"
        )

    cost_by_symbol = {s: round_trip_cost(leverage, backtest_config, s) for s in closes}
    pairs = [(dl, ds) for dl in range(1, min_L) for ds in range(1, min_S)]
    rng = np.random.default_rng(config.seed)
    chosen = rng.choice(len(pairs), size=config.n_permutations, replace=False)
    shuffled = np.empty(config.n_permutations, dtype=float)
    drawn: set[tuple[int, int]] = set()
    for p, idx in enumerate(chosen):
        d_long, d_short = pairs[int(idx)]
        drawn.add((d_long, d_short))
        k_long = d_long * config.block_hours
        k_short = d_short * config.block_hours
        basket_nets = np.empty(len(grouped), dtype=float)
        for bi, geoms in enumerate(grouped):
            leg_nets = np.empty(len(geoms), dtype=float)
            for i, g in enumerate(geoms):
                k = k_long if g.direction > 0 else k_short
                leg_nets[i] = _settle_shifted_leg(
                    g, k, admissible=admissible, step_ret=step_ret,
                    fund_vals=fund_vals, leverage=leverage,
                    cost_by_symbol=cost_by_symbol,
                )
            basket_nets[bi] = float(leg_nets.mean())
        shuffled[p] = float(basket_nets.mean())

    verdict = _shuffle_verdict(observed_avg_net, shuffled, config)
    verdict.shift_scope = "per_side"
    verdict.distinct_shifts_available = available
    verdict.distinct_shifts_drawn = len(drawn)
    return verdict
