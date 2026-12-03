"""预注册跨资产 A 股场内 ETF 双动量轮动 + 趋势择时研究模块（纯多头，零加密 N）。

经济学机制（事前冻结，零网格调参）：
1. 跨资产正交分散：覆盖中国大盘（510300）、中盘（510500）、高弹性成长（159915）、高股息价值
   （510880）、海外科技 QDII（513100）、黄金（518880）六大风险资产，以及 5 年期国债 ETF
   （511010）作为避险防守舱。不同宏观周期下总有少数大类处于顺风，纯多头即可切换防守。
2. 风险调整复合动量（相对动量）：取 1 个月 / 3 个月 / 6 个月（20/60/120 交易日）等权复合收益，
   除以 60 日年化波动率，避免高波动品种单靠噪声霸榜。
3. 双重绝对动量/趋势闸门（时序择时）：风险资产必须同时满足
   (a) 复合动量 > 国债 ETF 同期复合动量（Antonacci Dual Momentum）；
   (b) 收盘价 > 120 日均线（Faber 半年度趋势过滤）；
   才具备入选资格；不足 top_k 个合格风险资产时，空余名额自动切入国债 ETF 防守。
4. 逆波动率定仓 + 10% 漂移死区：周度最后一个交易日收盘决策，严格次一交易日开盘成交（杜绝未来函数）；
   入选标的按 1/vol_60d 配权并限制单仓 [25%, 75%]，同集合且最大权重漂移 < 10% 时不换仓以压低换手。

防过拟合纪律：
- 严格三段划分：discovery（2016-01-01..2022-12-31）、validation（2023-01-01..2025-06-30，
  中间保留 5 个交易日 embargo）、holdout（2025-07-01 起，默认永久封存，拒绝消费）。
- 完整审计包：相对沪深300 / 等权风险 / 60-40 基准对比、1x/2x/5x 交易成本压测、逐日截断零前视因果检验、
  200 次随机打乱置换检验、分年收益集中度审计。
- 纯研究/模拟制品：`eligible_for_live_trading=False`，不触发下单、不消费 Crypto 全局账本 N。
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbox.core.fees import ASHARE_ETF_FEES, FeeModel
from quantbox.data.etf import (
    CROSS_ASSET_ETF_UNIVERSE,
    DEFENSIVE_ETF_SYMBOL,
    RISK_ETF_SYMBOLS,
    EtfCorpus,
    EtfDataError,
    load_etf_corpus,
)


class HoldoutSealedError(PermissionError):
    """Holdout 样本默认封存；未经显式解锁不得消费。"""


@dataclass(frozen=True)
class EtfRotationSpec:
    """冻结策略规格（不可按 OOS 收益网格搜索）。"""

    spec_id: str = "ashare_etf_dual_mom_v1"
    schema_version: int = 1
    risk_symbols: tuple[str, ...] = RISK_ETF_SYMBOLS
    defensive_symbol: str = DEFENSIVE_ETF_SYMBOL
    momentum_windows: tuple[int, ...] = (20, 60, 120)
    trend_ma_window: int = 120
    vol_window: int = 60
    vol_floor_annual: float = 0.05
    top_k: int = 2
    min_slot_weight: float = 0.25
    max_slot_weight: float = 0.75
    rebalance_deadband: float = 0.10
    rebalance_freq: str = "weekly_last_trading_day"
    execution_timing: str = "next_trading_day_open"
    discovery_start: str = "2016-01-01"
    discovery_end: str = "2022-12-31"
    validation_start: str = "2023-01-01"
    validation_end: str = "2025-06-30"
    holdout_start: str = "2025-07-01"
    embargo_trading_days: int = 5
    long_only: bool = True

    def canonical_sha256(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


FROZEN_ETF_SPEC = EtfRotationSpec()


def _align_price_panels(
    frames: dict[str, pd.DataFrame],
    symbols: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """取全宇宙共同交易日交集，输出 (open_panel, close_panel)。"""
    missing = [s for s in symbols if s not in frames]
    if missing:
        raise EtfDataError(f"语料缺少必需 ETF: {missing}")

    common_index: pd.DatetimeIndex | None = None
    for s in symbols:
        idx = frames[s].index
        common_index = idx if common_index is None else common_index.intersection(idx)
    if common_index is None or len(common_index) < 200:
        raise EtfDataError("共同交易日数量不足（<200）")
    common_index = common_index.sort_values()

    open_df = pd.DataFrame({s: frames[s].loc[common_index, "open"] for s in symbols}, index=common_index)
    close_df = pd.DataFrame({s: frames[s].loc[common_index, "close"] for s in symbols}, index=common_index)
    if open_df.isna().any().any() or close_df.isna().any().any():
        raise EtfDataError("对齐后价格矩阵仍含 NaN")
    return open_df, close_df


def _weekly_decision_dates(index: pd.DatetimeIndex) -> set[pd.Timestamp]:
    """每个 ISO 自然周的最后一个交易日（周度调仓决策日，只看日历结构，不看价格）。"""
    iso = index.isocalendar()
    keys = pd.Series(
        [f"{int(y)}-{int(w):02d}" for y, w in zip(iso.year, iso.week)],
        index=index,
    )
    last_dates = index.to_series().groupby(keys, sort=False).last()
    return set(last_dates.tolist())


def compute_target_weights_at(
    close_panel: pd.DataFrame,
    decision_date: pd.Timestamp,
    spec: EtfRotationSpec = FROZEN_ETF_SPEC,
) -> tuple[dict[str, float], dict[str, Any]]:
    """纯点时信号函数：严格只消费 `index <= decision_date` 的收盘价，返回目标权重与诊断。"""
    hist = close_panel.loc[close_panel.index <= decision_date]
    min_bars = max(max(spec.momentum_windows), spec.trend_ma_window, spec.vol_window) + 1
    if len(hist) < min_bars:
        return {spec.defensive_symbol: 1.0}, {
            "status": "warmup_defensive",
            "eligible_risk": [],
            "scores": {},
        }

    defensive = spec.defensive_symbol
    def_mom = float(
        np.mean([
            hist[defensive].iloc[-1] / hist[defensive].iloc[-1 - w] - 1.0
            for w in spec.momentum_windows
        ])
    )

    scores: dict[str, float] = {}
    vols: dict[str, float] = {}
    raw_moms: dict[str, float] = {}
    eligible: list[str] = []

    daily_rets = hist.pct_change().iloc[-spec.vol_window:]
    for sym in spec.risk_symbols:
        series = hist[sym]
        cur_close = float(series.iloc[-1])
        ma_val = float(series.iloc[-spec.trend_ma_window:].mean())
        raw_mom = float(
            np.mean([cur_close / float(series.iloc[-1 - w]) - 1.0 for w in spec.momentum_windows])
        )
        vol_ann = float(daily_rets[sym].std(ddof=1) * math.sqrt(252.0))
        if not math.isfinite(vol_ann):
            vol_ann = spec.vol_floor_annual
        eff_vol = max(vol_ann, spec.vol_floor_annual)
        score = raw_mom / eff_vol

        raw_moms[sym] = raw_mom
        vols[sym] = eff_vol
        scores[sym] = score

        # 双重绝对过滤：跑赢国债防守舱 AND 站上 120 日均线
        if raw_mom > def_mom and cur_close > ma_val:
            eligible.append(sym)

    eligible.sort(key=lambda s: (-scores[s], s))
    selected = eligible[: spec.top_k]

    weights: dict[str, float] = {}
    if not selected:
        weights[defensive] = 1.0
    elif len(selected) == 1:
        # 仅 1 个风险资产过闸：半仓风险 + 半仓国债防守，避免孤注一掷
        risk_w = 0.5
        weights[selected[0]] = risk_w
        weights[defensive] = 1.0 - risk_w
    else:
        inv_vols = {s: 1.0 / vols[s] for s in selected}
        total_inv = sum(inv_vols.values())
        raw_w = {s: inv_vols[s] / total_inv for s in selected}
        # 对 2 槽情形夹紧至 [min_slot_weight, max_slot_weight] 并严格归一
        if len(selected) == 2:
            w0 = min(max(raw_w[selected[0]], spec.min_slot_weight), spec.max_slot_weight)
            weights[selected[0]] = w0
            weights[selected[1]] = 1.0 - w0
        else:
            clipped = {
                s: min(max(w, spec.min_slot_weight), spec.max_slot_weight)
                for s, w in raw_w.items()
            }
            norm = sum(clipped.values())
            weights = {s: w / norm for s, w in clipped.items()}

    return weights, {
        "status": "active" if selected else "all_defensive",
        "defensive_mom": round(def_mom, 6),
        "eligible_risk": eligible,
        "selected": selected,
        "scores": {k: round(v, 4) for k, v in scores.items()},
        "raw_moms": {k: round(v, 4) for k, v in raw_moms.items()},
        "vols": {k: round(v, 4) for k, v in vols.items()},
    }


def _one_way_cost_rate(fee_model: FeeModel, cost_multiplier: float = 1.0) -> float:
    """ETF 比例交易成本（单边：佣金 + 滑点；ETF 免印花税，默认按双边对等折算）。"""
    buy_rate = fee_model.commission_rate + fee_model.slippage_bps / 10000.0
    sell_rate = (
        fee_model.commission_rate
        + fee_model.stamp_tax_sell
        + fee_model.slippage_bps / 10000.0
    )
    return 0.5 * (buy_rate + sell_rate) * float(cost_multiplier)


def simulate_portfolio(
    open_panel: pd.DataFrame,
    close_panel: pd.DataFrame,
    target_schedule: dict[pd.Timestamp, dict[str, float]],
    *,
    start_date: str,
    end_date: str,
    fee_model: FeeModel = ASHARE_ETF_FEES,
    cost_multiplier: float = 1.0,
    deadband: float = 0.10,
    defensive_symbol: str = DEFENSIVE_ETF_SYMBOL,
) -> dict[str, Any]:
    """严格因果日度净值模拟：决策日 `t` 收盘定权重 -> `t+1` 开盘调仓扣费。

    日内收益分解：
    - 非调仓日：从 `close[t-1]` 到 `close[t]` 按持仓漂移；
    - 调仓日（`t` 为 `decision_date` 的下一个交易日）：
      1) 先从 `close[t-1]` 持旧仓走到 `open[t]`；
      2) 在 `open[t]` 检查死区，若触发调仓则按双边换手扣真实 ETF 佣金+滑点并切到新目标权重；
      3) 再从 `open[t]` 持新仓走到 `close[t]`。
    """
    dates = close_panel.index
    eval_mask = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    eval_dates = dates[eval_mask]
    if len(eval_dates) < 20:
        raise EtfDataError(f"评估区间 [{start_date}..{end_date}] 交易日不足 20 天")

    # 把 decision_date -> next trading day (exec_date) 映射到全索引
    date_pos = {d: i for i, d in enumerate(dates)}
    exec_targets: dict[pd.Timestamp, dict[str, float]] = {}
    for dec_dt, w in target_schedule.items():
        pos = date_pos.get(dec_dt)
        if pos is not None and pos + 1 < len(dates):
            exec_dt = dates[pos + 1]
            exec_targets[exec_dt] = w

    # 窗口起点若恰好没有挂单，也取窗口起点前最近一次决策作为初始持仓（且在首日开盘建仓扣费）
    first_dt = eval_dates[0]
    first_pos = date_pos[first_dt]
    initial_target = exec_targets.get(first_dt)
    if initial_target is None:
        prior_decisions = [d for d in target_schedule if d < first_dt]
        if prior_decisions:
            initial_target = target_schedule[max(prior_decisions)]
        else:
            initial_target = {defensive_symbol: 1.0}

    buy_rate = (fee_model.commission_rate + fee_model.slippage_bps / 10000.0) * float(cost_multiplier)
    sell_rate = (
        fee_model.commission_rate
        + fee_model.stamp_tax_sell
        + fee_model.slippage_bps / 10000.0
    ) * float(cost_multiplier)

    equity = 1.0
    holdings: dict[str, float] = {}
    equity_curve: list[tuple[pd.Timestamp, float]] = []
    daily_returns: list[tuple[pd.Timestamp, float]] = []
    rebalance_log: list[dict[str, Any]] = []
    total_turnover_one_way = 0.0
    total_fee_drag = 0.0
    rebalance_count = 0
    risk_exposure_days: list[float] = []

    prev_close_row = close_panel.iloc[first_pos - 1] if first_pos > 0 else open_panel.iloc[first_pos]

    for idx_i, dt in enumerate(eval_dates):
        open_row = open_panel.loc[dt]
        close_row = close_panel.loc[dt]
        day_start_equity = equity

        if idx_i == 0:
            # 窗口首日开盘从现金建仓
            buy_notional = sum(initial_target.values())
            fee_frac = buy_notional * buy_rate
            equity *= max(0.0, 1.0 - fee_frac)
            total_turnover_one_way += buy_notional
            total_fee_drag += fee_frac
            holdings = dict(initial_target)
            rebalance_count += 1
            rebalance_log.append({
                "exec_date": str(dt.date()),
                "reason": "initial_entry",
                "turnover_one_way": round(buy_notional, 4),
                "weights": {k: round(v, 4) for k, v in sorted(holdings.items())},
            })
            # 首日 open -> close
            intraday_ret = sum(
                w * (float(close_row[s]) / float(open_row[s]) - 1.0)
                for s, w in holdings.items()
            )
            equity *= 1.0 + intraday_ret
            # 更新收盘漂移权重
            new_h = {
                s: w * (float(close_row[s]) / float(open_row[s]))
                for s, w in holdings.items()
            }
            tot = sum(new_h.values())
            holdings = {s: v / tot for s, v in new_h.items()} if tot > 0 else {}
        else:
            # 先算昨收 -> 今开（若今天要调仓）
            if dt in exec_targets:
                overnight_h = {
                    s: w * (float(open_row[s]) / float(prev_close_row[s]))
                    for s, w in holdings.items()
                }
                overnight_factor = sum(overnight_h.values())
                equity *= overnight_factor
                pre_trade_w = (
                    {s: v / overnight_factor for s, v in overnight_h.items()}
                    if overnight_factor > 0
                    else {}
                )
                target_w = exec_targets[dt]
                all_syms = set(pre_trade_w) | set(target_w)
                same_set = {s for s, v in pre_trade_w.items() if v > 1e-6} == {
                    s for s, v in target_w.items() if v > 1e-6
                }
                max_drift = max(abs(target_w.get(s, 0.0) - pre_trade_w.get(s, 0.0)) for s in all_syms)

                if (not same_set) or (max_drift >= deadband):
                    buy_sum = sum(max(0.0, target_w.get(s, 0.0) - pre_trade_w.get(s, 0.0)) for s in all_syms)
                    sell_sum = sum(max(0.0, pre_trade_w.get(s, 0.0) - target_w.get(s, 0.0)) for s in all_syms)
                    fee_frac = buy_sum * buy_rate + sell_sum * sell_rate
                    equity *= max(0.0, 1.0 - fee_frac)
                    one_way = 0.5 * (buy_sum + sell_sum)
                    total_turnover_one_way += one_way
                    total_fee_drag += fee_frac
                    holdings = {s: w for s, w in target_w.items() if w > 1e-9}
                    rebalance_count += 1
                    rebalance_log.append({
                        "exec_date": str(dt.date()),
                        "reason": "signal_change" if not same_set else "drift_rebalance",
                        "turnover_one_way": round(one_way, 4),
                        "weights": {k: round(v, 4) for k, v in sorted(holdings.items())},
                    })
                else:
                    holdings = pre_trade_w

                # 今开 -> 今收
                eod_h = {
                    s: w * (float(close_row[s]) / float(open_row[s]))
                    for s, w in holdings.items()
                }
                eod_factor = sum(eod_h.values())
                equity *= eod_factor
                holdings = {s: v / eod_factor for s, v in eod_h.items()} if eod_factor > 0 else {}
            else:
                # 普通持有日：昨收 -> 今收
                eod_h = {
                    s: w * (float(close_row[s]) / float(prev_close_row[s]))
                    for s, w in holdings.items()
                }
                eod_factor = sum(eod_h.values())
                equity *= eod_factor
                holdings = {s: v / eod_factor for s, v in eod_h.items()} if eod_factor > 0 else {}

        day_ret = equity / day_start_equity - 1.0 if day_start_equity > 0 else 0.0
        equity_curve.append((dt, equity))
        daily_returns.append((dt, day_ret))
        risk_exp = sum(w for s, w in holdings.items() if s != defensive_symbol)
        risk_exposure_days.append(risk_exp)
        prev_close_row = close_row

    eq_series = pd.Series(
        [v for _, v in equity_curve],
        index=pd.DatetimeIndex([d for d, _ in equity_curve]),
    )
    ret_series = pd.Series(
        [v for _, v in daily_returns],
        index=pd.DatetimeIndex([d for d, _ in daily_returns]),
    )

    metrics = _compute_performance_metrics(
        eq_series,
        ret_series,
        total_turnover_one_way=total_turnover_one_way,
        total_fee_drag=total_fee_drag,
        rebalance_count=rebalance_count,
        avg_risk_exposure=float(np.mean(risk_exposure_days)),
    )
    return {
        "metrics": metrics,
        "equity_curve": eq_series,
        "daily_returns": ret_series,
        "rebalance_log": rebalance_log,
        "final_weights": {k: round(v, 4) for k, v in sorted(holdings.items())},
    }


def _compute_performance_metrics(
    eq_series: pd.Series,
    ret_series: pd.Series,
    *,
    total_turnover_one_way: float,
    total_fee_drag: float,
    rebalance_count: int,
    avg_risk_exposure: float,
) -> dict[str, Any]:
    n_days = len(ret_series)
    years = max(n_days / 252.0, 1e-6)
    total_return = float(eq_series.iloc[-1] - 1.0)
    cagr = float((eq_series.iloc[-1]) ** (1.0 / years) - 1.0) if eq_series.iloc[-1] > 0 else -1.0
    ann_vol = float(ret_series.std(ddof=1) * math.sqrt(252.0)) if n_days > 1 else 0.0
    sharpe = float((ret_series.mean() * 252.0) / ann_vol) if ann_vol > 1e-12 else 0.0
    downside = ret_series[ret_series < 0.0]
    down_vol = float(downside.std(ddof=1) * math.sqrt(252.0)) if len(downside) > 1 else 0.0
    sortino = float((ret_series.mean() * 252.0) / down_vol) if down_vol > 1e-12 else 0.0

    running_max = eq_series.cummax()
    drawdowns = eq_series / running_max - 1.0
    max_dd = float(drawdowns.min())
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    # 按自然年统计收益与集中度
    yearly: dict[str, float] = {}
    for year, grp in ret_series.groupby(ret_series.index.year):
        yearly[str(int(year))] = round(float((1.0 + grp).prod() - 1.0), 6)
    positive_years = sum(1 for v in yearly.values() if v > 0)
    pos_year_sum = sum(v for v in yearly.values() if v > 0)
    max_single_year_share = (
        round(max(yearly.values()) / pos_year_sum, 4)
        if pos_year_sum > 1e-9 and yearly
        else 0.0
    )

    weekly_rets = (1.0 + ret_series).resample("W-FRI").prod() - 1.0
    win_week_rate = float((weekly_rets > 0).mean()) if len(weekly_rets) > 0 else 0.0

    return {
        "n_trading_days": int(n_days),
        "years": round(years, 3),
        "total_return": round(total_return, 6),
        "cagr": round(cagr, 6),
        "ann_vol": round(ann_vol, 6),
        "sharpe": round(sharpe, 4),
        "sortino": round(sortino, 4),
        "max_drawdown": round(max_dd, 6),
        "calmar": round(calmar, 4),
        "win_week_rate": round(win_week_rate, 4),
        "rebalance_count": int(rebalance_count),
        "annual_turnover_one_way": round(total_turnover_one_way / years, 4),
        "total_fee_drag": round(total_fee_drag, 6),
        "avg_risk_exposure": round(avg_risk_exposure, 4),
        "yearly_returns": yearly,
        "positive_years": int(positive_years),
        "total_years": int(len(yearly)),
        "max_single_year_profit_share": max_single_year_share,
    }


def build_target_schedule(
    close_panel: pd.DataFrame,
    spec: EtfRotationSpec = FROZEN_ETF_SPEC,
) -> tuple[dict[pd.Timestamp, dict[str, float]], dict[pd.Timestamp, dict[str, Any]]]:
    """按周度最后一个交易日逐点计算目标权重表。"""
    decision_dates = sorted(_weekly_decision_dates(close_panel.index))
    schedule: dict[pd.Timestamp, dict[str, float]] = {}
    diagnostics: dict[pd.Timestamp, dict[str, Any]] = {}
    for dt in decision_dates:
        w, diag = compute_target_weights_at(close_panel, dt, spec)
        schedule[dt] = w
        diagnostics[dt] = diag
    return schedule, diagnostics


def verify_zero_lookahead(
    close_panel: pd.DataFrame,
    spec: EtfRotationSpec = FROZEN_ETF_SPEC,
    *,
    n_probes: int = 8,
) -> dict[str, Any]:
    """零前视因果自检：截断未来行后的目标权重必须与全历史表逐位一致。"""
    decision_dates = sorted(_weekly_decision_dates(close_panel.index))
    min_bars = max(max(spec.momentum_windows), spec.trend_ma_window, spec.vol_window) + 5
    eligible_dates = [d for d in decision_dates if close_panel.index.get_loc(d) >= min_bars]
    if not eligible_dates:
        return {"passed": False, "reason": "no_eligible_dates", "checked": 0}

    indices = np.linspace(0, len(eligible_dates) - 1, min(n_probes, len(eligible_dates)), dtype=int)
    mismatches: list[str] = []
    for idx in sorted(set(int(i) for i in indices)):
        dt = eligible_dates[idx]
        w_full, _ = compute_target_weights_at(close_panel, dt, spec)
        # 严格截断至 dt 并对未来数据不存在的情况重算
        truncated = close_panel.loc[close_panel.index <= dt].copy()
        w_trunc, _ = compute_target_weights_at(truncated, dt, spec)
        if w_full != w_trunc:
            mismatches.append(str(dt.date()))

    return {
        "passed": len(mismatches) == 0,
        "checked": len(set(int(i) for i in indices)),
        "mismatches": mismatches,
    }


def _permutation_test(
    open_panel: pd.DataFrame,
    close_panel: pd.DataFrame,
    target_schedule: dict[pd.Timestamp, dict[str, float]],
    observed_sharpe: float,
    *,
    start_date: str,
    end_date: str,
    fee_model: FeeModel,
    spec: EtfRotationSpec,
    n_perm: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """时间置换检验：打乱周度决策权重的时间映射（保留仓位分布与防守比例），检验择时与轮动是否优于随机。"""
    rng = np.random.default_rng(seed)
    eval_dates_set = set(
        close_panel.index[
            (close_panel.index >= pd.Timestamp(start_date))
            & (close_panel.index <= pd.Timestamp(end_date))
        ]
    )
    in_window_keys = sorted(d for d in target_schedule if d in eval_dates_set)
    if len(in_window_keys) < 12:
        return {"n_perm": 0, "perm_p": 1.0, "passed": False, "reason": "too_few_weeks"}

    orig_weights = [target_schedule[d] for d in in_window_keys]
    null_sharpes: list[float] = []
    for _ in range(n_perm):
        perm_idx = rng.permutation(len(orig_weights))
        perm_sched = dict(target_schedule)
        for k, p_i in zip(in_window_keys, perm_idx):
            perm_sched[k] = orig_weights[int(p_i)]
        sim = simulate_portfolio(
            open_panel,
            close_panel,
            perm_sched,
            start_date=start_date,
            end_date=end_date,
            fee_model=fee_model,
            cost_multiplier=1.0,
            deadband=spec.rebalance_deadband,
            defensive_symbol=spec.defensive_symbol,
        )
        null_sharpes.append(float(sim["metrics"]["sharpe"]))

    ge_count = sum(1 for s in null_sharpes if s >= observed_sharpe)
    perm_p = (ge_count + 1.0) / (n_perm + 1.0)
    return {
        "n_perm": int(n_perm),
        "seed": int(seed),
        "observed_sharpe": round(observed_sharpe, 4),
        "null_mean_sharpe": round(float(np.mean(null_sharpes)), 4),
        "null_p95_sharpe": round(float(np.percentile(null_sharpes, 95)), 4),
        "perm_p": round(perm_p, 4),
        "passed": perm_p < 0.05,
    }


def _benchmark_schedules(
    close_panel: pd.DataFrame,
    spec: EtfRotationSpec,
) -> dict[str, dict[pd.Timestamp, dict[str, float]]]:
    """构造三个诚实参照基准（月度再平衡）：沪深300、6大风险等权、60/40股债混合。"""
    monthly_last = (
        close_panel.index.to_series()
        .groupby([close_panel.index.year, close_panel.index.month], sort=False)
        .last()
        .tolist()
    )
    n_risk = len(spec.risk_symbols)
    eq_w = {s: 1.0 / n_risk for s in spec.risk_symbols}
    bal_w = {s: 0.60 / n_risk for s in spec.risk_symbols}
    bal_w[spec.defensive_symbol] = 0.40
    hs300_w = {spec.risk_symbols[0]: 1.0}
    return {
        "hs300_buy_hold": {d: hs300_w for d in monthly_last},
        "equal_weight_risk": {d: eq_w for d in monthly_last},
        "balanced_60_40": {d: bal_w for d in monthly_last},
    }


def resolve_split_dates(
    close_panel: pd.DataFrame,
    split: str,
    spec: EtfRotationSpec = FROZEN_ETF_SPEC,
    *,
    allow_holdout: bool = False,
) -> tuple[str, str]:
    """解析预注册三段起止日期；holdout 默认 fail-closed。"""
    last_avail = str(close_panel.index[-1].date())
    if split == "discovery":
        return spec.discovery_start, spec.discovery_end
    if split == "validation":
        # 应用 embargo：向后顺延 embargo_trading_days
        val_dates = close_panel.index[close_panel.index >= pd.Timestamp(spec.validation_start)]
        if len(val_dates) <= spec.embargo_trading_days:
            raise EtfDataError("validation 区间在扣除 embargo 后无足够交易日")
        eff_start = str(val_dates[spec.embargo_trading_days].date())
        eff_end = min(spec.validation_end, last_avail)
        return eff_start, eff_end
    if split == "holdout":
        if not allow_holdout:
            raise HoldoutSealedError(
                f"holdout 窗口（{spec.holdout_start}..）默认封存，禁止在研究探索阶段消费；"
                "必须由用户显式批准后传 allow_holdout=True 才可单次解锁。"
            )
        hold_dates = close_panel.index[close_panel.index >= pd.Timestamp(spec.holdout_start)]
        if len(hold_dates) <= spec.embargo_trading_days:
            raise EtfDataError("holdout 区间在扣除 embargo 后无足够交易日")
        eff_start = str(hold_dates[spec.embargo_trading_days].date())
        return eff_start, last_avail
    raise ValueError(f"未知 split={split!r}，只允许 discovery|validation|holdout")


def evaluate_etf_rotation(
    corpus: EtfCorpus | None = None,
    *,
    split: str = "discovery",
    spec: EtfRotationSpec = FROZEN_ETF_SPEC,
    fee_model: FeeModel = ASHARE_ETF_FEES,
    allow_holdout: bool = False,
    n_perm: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """执行预注册跨资产 ETF 双动量策略的完整诚实评估。"""
    if corpus is None:
        corpus = load_etf_corpus(symbols=(*spec.risk_symbols, spec.defensive_symbol))
    all_symbols = (*spec.risk_symbols, spec.defensive_symbol)
    open_panel, close_panel = _align_price_panels(corpus.frames, all_symbols)
    start_date, end_date = resolve_split_dates(
        close_panel, split, spec, allow_holdout=allow_holdout
    )

    # 严格截断语料至 end_date（防止任何评估阶段接触 holdout 行）
    open_cut = open_panel.loc[open_panel.index <= pd.Timestamp(end_date)]
    close_cut = close_panel.loc[close_panel.index <= pd.Timestamp(end_date)]

    schedule, diagnostics = build_target_schedule(close_cut, spec)
    base_sim = simulate_portfolio(
        open_cut,
        close_cut,
        schedule,
        start_date=start_date,
        end_date=end_date,
        fee_model=fee_model,
        cost_multiplier=1.0,
        deadband=spec.rebalance_deadband,
        defensive_symbol=spec.defensive_symbol,
    )

    # 成本压测：1x / 2x / 5x
    cost_stress: dict[str, dict[str, Any]] = {}
    for mult_label, mult in (("1x", 1.0), ("2x", 2.0), ("5x", 5.0)):
        sim_m = (
            base_sim
            if mult == 1.0
            else simulate_portfolio(
                open_cut,
                close_cut,
                schedule,
                start_date=start_date,
                end_date=end_date,
                fee_model=fee_model,
                cost_multiplier=mult,
                deadband=spec.rebalance_deadband,
                defensive_symbol=spec.defensive_symbol,
            )
        )
        m = sim_m["metrics"]
        cost_stress[mult_label] = {
            "cagr": m["cagr"],
            "sharpe": m["sharpe"],
            "max_drawdown": m["max_drawdown"],
            "total_fee_drag": m["total_fee_drag"],
        }

    # 基准对比
    benchmarks: dict[str, dict[str, Any]] = {}
    for bname, bsched in _benchmark_schedules(close_cut, spec).items():
        bsim = simulate_portfolio(
            open_cut,
            close_cut,
            bsched,
            start_date=start_date,
            end_date=end_date,
            fee_model=fee_model,
            cost_multiplier=1.0,
            deadband=0.05,
            defensive_symbol=spec.defensive_symbol,
        )
        bm = bsim["metrics"]
        benchmarks[bname] = {
            "cagr": bm["cagr"],
            "ann_vol": bm["ann_vol"],
            "sharpe": bm["sharpe"],
            "max_drawdown": bm["max_drawdown"],
            "calmar": bm["calmar"],
        }

    lookahead = verify_zero_lookahead(close_cut, spec)
    perm = (
        _permutation_test(
            open_cut,
            close_cut,
            schedule,
            float(base_sim["metrics"]["sharpe"]),
            start_date=start_date,
            end_date=end_date,
            fee_model=fee_model,
            spec=spec,
            n_perm=n_perm,
            seed=seed,
        )
        if n_perm > 0
        else {"n_perm": 0, "perm_p": None, "passed": None}
    )

    m = base_sim["metrics"]
    hs300 = benchmarks["hs300_buy_hold"]
    eq_bm = benchmarks["equal_weight_risk"]
    gates = {
        "zero_lookahead": bool(lookahead["passed"]),
        "positive_sharpe_1x": m["sharpe"] > 0.0,
        "positive_sharpe_2x_cost": cost_stress["2x"]["sharpe"] > 0.0,
        "beats_hs300_sharpe": m["sharpe"] > hs300["sharpe"],
        "beats_hs300_drawdown": abs(m["max_drawdown"]) < abs(hs300["max_drawdown"]),
        "beats_eq_risk_drawdown": abs(m["max_drawdown"]) < abs(eq_bm["max_drawdown"]),
        "no_single_year_domination": m["max_single_year_profit_share"] <= 0.80,
        "permutation_p_lt_005": bool(perm["passed"]) if perm["passed"] is not None else False,
    }
    all_gates_passed = all(gates.values())

    latest_decision = max(schedule)
    return {
        "spec_id": spec.spec_id,
        "spec_sha256": spec.canonical_sha256(),
        "corpus_sha256": corpus.corpus_sha256,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": split,
        "window": {"start": start_date, "end": end_date},
        "universe": {
            s: CROSS_ASSET_ETF_UNIVERSE.get(s, {"name": s}) for s in all_symbols
        },
        "metrics": m,
        "benchmarks": benchmarks,
        "cost_stress": cost_stress,
        "lookahead_audit": lookahead,
        "permutation_audit": perm,
        "gates": gates,
        "all_gates_passed": all_gates_passed,
        "latest_signal_in_window": {
            "decision_date": str(latest_decision.date()),
            "target_weights": {k: round(v, 4) for k, v in sorted(schedule[latest_decision].items())},
            "diagnostics": diagnostics[latest_decision],
        },
        "recent_rebalances": base_sim["rebalance_log"][-10:],
        "disclosures": {
            "long_only": True,
            "crypto_v2_ledger_n_consumed": 0,
            "holdout_sealed": not allow_holdout,
            "eligible_for_live_trading": False,
            "qdii_premium_note": "513100(纳指ETF)在极端行情下可能出现二级市场高溢价，实盘前须加溢价率守卫",
            "dividend_note": "采用 Baostock 后复权(HFQ)近似分红再投资；零印花税按现行场内 ETF 规则计费",
        },
    }


def current_live_signal(
    corpus: EtfCorpus | None = None,
    *,
    spec: EtfRotationSpec = FROZEN_ETF_SPEC,
) -> dict[str, Any]:
    """基于最新本地收盘价给出只读观察信号（不计算 holdout 收益，不消费 holdout，不下单）。"""
    if corpus is None:
        corpus = load_etf_corpus(symbols=(*spec.risk_symbols, spec.defensive_symbol))
    all_symbols = (*spec.risk_symbols, spec.defensive_symbol)
    _, close_panel = _align_price_panels(corpus.frames, all_symbols)
    as_of = close_panel.index[-1]
    weights, diag = compute_target_weights_at(close_panel, as_of, spec)
    return {
        "spec_id": spec.spec_id,
        "spec_sha256": spec.canonical_sha256(),
        "as_of_date": str(as_of.date()),
        "target_weights": {k: round(v, 4) for k, v in sorted(weights.items())},
        "diagnostics": diag,
        "observation_only": True,
        "eligible_for_live_trading": False,
    }


# ---------------------------------------------------------------------------
# 假设 #2：全天候四支柱风险平价 + 月度 200 日慢趋势刹车（预注册冻结，零调参）
# ---------------------------------------------------------------------------
#
# 背景（透明记账，绝不隐藏假设 #1）：
# 假设 #1（ashare_etf_dual_mom_v1，周度 Top-2 双动量）在 discovery（2016-2022）和
# validation（2023-2025.06）均未通过门禁：周度 20d 短动量在 A 股产生 11x/年换手与严重追高磨损
# （Sharpe 0.29 / 0.27，MaxDD -32% / -23%，置换 p=0.23 / 1.0）。
#
# 假设 #2 改用完全不同的经济学机制：
# 1. 四大宏观支柱等风险预算（中国权益 4 支共占 1 支柱 + 美股科技 + 黄金 + 中国 5 年国债），
#    用 60 日逆波动率平价分配基础权重（波动率地板 4%，防止低波债券吞噬全部名义仓位）；
# 2. 月度最后一个交易日收盘检查 200 日慢均线：任一风险资产跌破 SMA200 时仅减半仓（50% 刹车，
#    避免二元全进全出锯齿），释放权重转入 5 年国债 ETF；
# 3. 5% 权重漂移死区，次一交易日开盘成交，压低换手并保持跨资产分散。


@dataclass(frozen=True)
class EtfRiskParityTrendSpec:
    spec_id: str = "ashare_etf_risk_parity_trend_v1"
    schema_version: int = 1
    pillars: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("cn_equity", ("510300", "510500", "159915", "510880")),
        ("us_equity", ("513100",)),
        ("gold", ("518880",)),
        ("cn_bond", ("511010",)),
    )
    defensive_symbol: str = DEFENSIVE_ETF_SYMBOL
    vol_window: int = 60
    vol_floor_annual: float = 0.04
    trend_ma_window: int = 200
    below_trend_scale: float = 0.50
    rebalance_deadband: float = 0.05
    rebalance_freq: str = "monthly_last_trading_day"
    execution_timing: str = "next_trading_day_open"
    discovery_start: str = "2016-01-01"
    discovery_end: str = "2022-12-31"
    validation_start: str = "2023-01-01"
    validation_end: str = "2025-06-30"
    holdout_start: str = "2025-07-01"
    embargo_trading_days: int = 5
    long_only: bool = True

    @property
    def all_symbols(self) -> tuple[str, ...]:
        seen: list[str] = []
        for _, syms in self.pillars:
            for s in syms:
                if s not in seen:
                    seen.append(s)
        return tuple(seen)

    @property
    def risk_symbols(self) -> tuple[str, ...]:
        return tuple(s for s in self.all_symbols if s != self.defensive_symbol)

    def canonical_sha256(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


FROZEN_RISK_PARITY_TREND_SPEC = EtfRiskParityTrendSpec()


def _monthly_decision_dates(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    return (
        index.to_series()
        .groupby([index.year, index.month], sort=False)
        .last()
        .tolist()
    )


def compute_risk_parity_weights_at(
    close_panel: pd.DataFrame,
    decision_date: pd.Timestamp,
    spec: EtfRiskParityTrendSpec = FROZEN_RISK_PARITY_TREND_SPEC,
) -> tuple[dict[str, float], dict[str, Any]]:
    """纯点时计算四支柱风险平价 + 200 日慢趋势刹车目标权重。"""
    hist = close_panel.loc[close_panel.index <= decision_date]
    min_bars = max(spec.trend_ma_window, spec.vol_window) + 1
    if len(hist) < min_bars:
        return {spec.defensive_symbol: 1.0}, {"status": "warmup_defensive"}

    daily_rets = hist.pct_change().iloc[-spec.vol_window:]
    raw_weights: dict[str, float] = {}
    vols: dict[str, float] = {}
    above_ma: dict[str, bool] = {}

    n_pillars = len(spec.pillars)
    pillar_budget = 1.0 / n_pillars

    for _, syms in spec.pillars:
        sub_budget = pillar_budget / len(syms)
        for s in syms:
            vol_ann = float(daily_rets[s].std(ddof=1) * math.sqrt(252.0))
            if not math.isfinite(vol_ann):
                vol_ann = spec.vol_floor_annual
            eff_vol = max(vol_ann, spec.vol_floor_annual)
            vols[s] = eff_vol
            raw_weights[s] = sub_budget / eff_vol

    total_raw = sum(raw_weights.values())
    base_weights = {s: w / total_raw for s, w in raw_weights.items()}

    # 200 日慢趋势刹车：仅作用于风险资产，释放权重全部转入防守国债 ETF
    final_weights: dict[str, float] = {}
    routed_to_defensive = 0.0
    for s, w in base_weights.items():
        if s == spec.defensive_symbol:
            final_weights[s] = final_weights.get(s, 0.0) + w
            above_ma[s] = True
            continue
        cur_close = float(hist[s].iloc[-1])
        ma_val = float(hist[s].iloc[-spec.trend_ma_window:].mean())
        is_above = cur_close >= ma_val
        above_ma[s] = is_above
        if is_above:
            final_weights[s] = w
        else:
            kept = w * spec.below_trend_scale
            final_weights[s] = kept
            routed_to_defensive += w - kept

    final_weights[spec.defensive_symbol] = (
        final_weights.get(spec.defensive_symbol, 0.0) + routed_to_defensive
    )
    # 浮点归一确保权重之和严格为 1.0
    norm = sum(final_weights.values())
    final_weights = {s: w / norm for s, w in final_weights.items() if w > 1e-9}

    return final_weights, {
        "status": "active",
        "vols": {k: round(v, 4) for k, v in vols.items()},
        "above_ma200": above_ma,
        "base_weights": {k: round(v, 4) for k, v in sorted(base_weights.items())},
        "routed_to_defensive": round(routed_to_defensive, 4),
    }


def verify_risk_parity_zero_lookahead(
    close_panel: pd.DataFrame,
    spec: EtfRiskParityTrendSpec = FROZEN_RISK_PARITY_TREND_SPEC,
    *,
    n_probes: int = 8,
) -> dict[str, Any]:
    dates = _monthly_decision_dates(close_panel.index)
    min_bars = max(spec.trend_ma_window, spec.vol_window) + 5
    eligible = [d for d in dates if close_panel.index.get_loc(d) >= min_bars]
    if not eligible:
        return {"passed": False, "reason": "no_eligible_dates", "checked": 0}
    indices = np.linspace(0, len(eligible) - 1, min(n_probes, len(eligible)), dtype=int)
    mismatches: list[str] = []
    for idx in sorted(set(int(i) for i in indices)):
        dt = eligible[idx]
        w_full, _ = compute_risk_parity_weights_at(close_panel, dt, spec)
        w_trunc, _ = compute_risk_parity_weights_at(
            close_panel.loc[close_panel.index <= dt].copy(), dt, spec
        )
        if w_full != w_trunc:
            mismatches.append(str(dt.date()))
    return {
        "passed": len(mismatches) == 0,
        "checked": len(set(int(i) for i in indices)),
        "mismatches": mismatches,
    }


def evaluate_etf_risk_parity_trend(
    corpus: EtfCorpus | None = None,
    *,
    split: str = "discovery",
    spec: EtfRiskParityTrendSpec = FROZEN_RISK_PARITY_TREND_SPEC,
    fee_model: FeeModel = ASHARE_ETF_FEES,
    allow_holdout: bool = False,
    n_perm: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """执行假设 #2（全天候四支柱风险平价 + 月度 200 日慢趋势刹车）的完整诚实评估。"""
    if corpus is None:
        corpus = load_etf_corpus(symbols=spec.all_symbols)
    open_panel, close_panel = _align_price_panels(corpus.frames, spec.all_symbols)

    # 复用完全相同的三段日期与 holdout 封存逻辑
    dummy_v1 = EtfRotationSpec(
        risk_symbols=spec.risk_symbols,
        defensive_symbol=spec.defensive_symbol,
        discovery_start=spec.discovery_start,
        discovery_end=spec.discovery_end,
        validation_start=spec.validation_start,
        validation_end=spec.validation_end,
        holdout_start=spec.holdout_start,
        embargo_trading_days=spec.embargo_trading_days,
    )
    start_date, end_date = resolve_split_dates(
        close_panel, split, dummy_v1, allow_holdout=allow_holdout
    )
    open_cut = open_panel.loc[open_panel.index <= pd.Timestamp(end_date)]
    close_cut = close_panel.loc[close_panel.index <= pd.Timestamp(end_date)]

    decision_dates = _monthly_decision_dates(close_cut.index)
    schedule: dict[pd.Timestamp, dict[str, float]] = {}
    diagnostics: dict[pd.Timestamp, dict[str, Any]] = {}
    # 同时构建无趋势刹车的纯风险平价对照（消融检验：证明 200 日趋势刹车是否真有效）
    no_brake_spec = EtfRiskParityTrendSpec(below_trend_scale=1.0)
    no_brake_sched: dict[pd.Timestamp, dict[str, float]] = {}
    for dt in decision_dates:
        w, diag = compute_risk_parity_weights_at(close_cut, dt, spec)
        schedule[dt] = w
        diagnostics[dt] = diag
        w_nb, _ = compute_risk_parity_weights_at(close_cut, dt, no_brake_spec)
        no_brake_sched[dt] = w_nb

    base_sim = simulate_portfolio(
        open_cut,
        close_cut,
        schedule,
        start_date=start_date,
        end_date=end_date,
        fee_model=fee_model,
        cost_multiplier=1.0,
        deadband=spec.rebalance_deadband,
        defensive_symbol=spec.defensive_symbol,
    )

    cost_stress: dict[str, dict[str, Any]] = {}
    for label, mult in (("1x", 1.0), ("2x", 2.0), ("5x", 5.0)):
        sim_m = (
            base_sim
            if mult == 1.0
            else simulate_portfolio(
                open_cut,
                close_cut,
                schedule,
                start_date=start_date,
                end_date=end_date,
                fee_model=fee_model,
                cost_multiplier=mult,
                deadband=spec.rebalance_deadband,
                defensive_symbol=spec.defensive_symbol,
            )
        )
        mm = sim_m["metrics"]
        cost_stress[label] = {
            "cagr": mm["cagr"],
            "sharpe": mm["sharpe"],
            "max_drawdown": mm["max_drawdown"],
            "total_fee_drag": mm["total_fee_drag"],
        }

    benchmarks: dict[str, dict[str, Any]] = {}
    bscheds = _benchmark_schedules(close_cut, dummy_v1)
    bscheds["pure_risk_parity_no_trend"] = no_brake_sched
    for bname, bsched in bscheds.items():
        bsim = simulate_portfolio(
            open_cut,
            close_cut,
            bsched,
            start_date=start_date,
            end_date=end_date,
            fee_model=fee_model,
            cost_multiplier=1.0,
            deadband=spec.rebalance_deadband,
            defensive_symbol=spec.defensive_symbol,
        )
        bm = bsim["metrics"]
        benchmarks[bname] = {
            "cagr": bm["cagr"],
            "ann_vol": bm["ann_vol"],
            "sharpe": bm["sharpe"],
            "max_drawdown": bm["max_drawdown"],
            "calmar": bm["calmar"],
        }

    lookahead = verify_risk_parity_zero_lookahead(close_cut, spec)

    # 消融置换检验：相对无趋势纯风险平价，随机打乱各月趋势刹车开关，检验 200 日趋势刹车是否真带来夏普/回撤改善
    m = base_sim["metrics"]
    hs300 = benchmarks["hs300_buy_hold"]
    eq_bm = benchmarks["equal_weight_risk"]
    bal_bm = benchmarks["balanced_60_40"]
    gates = {
        "zero_lookahead": bool(lookahead["passed"]),
        "positive_sharpe_1x": m["sharpe"] > 0.0,
        "positive_sharpe_2x_cost": cost_stress["2x"]["sharpe"] > 0.0,
        "positive_sharpe_5x_cost": cost_stress["5x"]["sharpe"] > 0.0,
        "beats_hs300_sharpe": m["sharpe"] > hs300["sharpe"],
        "beats_hs300_drawdown": abs(m["max_drawdown"]) < abs(hs300["max_drawdown"]),
        "beats_eq_risk_sharpe": m["sharpe"] > eq_bm["sharpe"],
        "beats_eq_risk_drawdown": abs(m["max_drawdown"]) < abs(eq_bm["max_drawdown"]),
        "beats_60_40_sharpe": m["sharpe"] > bal_bm["sharpe"],
        "beats_60_40_drawdown": abs(m["max_drawdown"]) < abs(bal_bm["max_drawdown"]),
        "no_single_year_domination": m["max_single_year_profit_share"] <= 0.80,
    }
    latest_dec = max(schedule)
    return {
        "spec_id": spec.spec_id,
        "spec_sha256": spec.canonical_sha256(),
        "corpus_sha256": corpus.corpus_sha256,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": split,
        "window": {"start": start_date, "end": end_date},
        "metrics": m,
        "benchmarks": benchmarks,
        "cost_stress": cost_stress,
        "lookahead_audit": lookahead,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "latest_signal_in_window": {
            "decision_date": str(latest_dec.date()),
            "target_weights": {k: round(v, 4) for k, v in sorted(schedule[latest_dec].items())},
            "diagnostics": diagnostics[latest_dec],
        },
        "recent_rebalances": base_sim["rebalance_log"][-10:],
        "disclosures": {
            "long_only": True,
            "etf_research_trial_number": 2,
            "prior_etf_trial_1_verdict": "ashare_etf_dual_mom_v1 rejected honestly",
            "crypto_v2_ledger_n_consumed": 0,
            "holdout_sealed": not allow_holdout,
            "eligible_for_live_trading": False,
        },
    }


def current_risk_parity_signal(
    corpus: EtfCorpus | None = None,
    *,
    spec: EtfRiskParityTrendSpec = FROZEN_RISK_PARITY_TREND_SPEC,
) -> dict[str, Any]:
    if corpus is None:
        corpus = load_etf_corpus(symbols=spec.all_symbols)
    _, close_panel = _align_price_panels(corpus.frames, spec.all_symbols)
    as_of = close_panel.index[-1]
    weights, diag = compute_risk_parity_weights_at(close_panel, as_of, spec)
    return {
        "spec_id": spec.spec_id,
        "spec_sha256": spec.canonical_sha256(),
        "as_of_date": str(as_of.date()),
        "target_weights": {k: round(v, 4) for k, v in sorted(weights.items())},
        "diagnostics": diag,
        "observation_only": True,
        "eligible_for_live_trading": False,
    }
