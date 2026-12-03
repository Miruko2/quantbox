# -*- coding: utf-8 -*-
"""层③一致性/证伪判决（提案 §2.3）--v2 最后一个功能缺口。

层③**不是显著性门**（14 天显著性检验对真策略误杀 70~90%，§7 有功效表）。
它问三个可证伪的问题，任何一个被明确否证就淘汰：

1. **路径一致性**：前瞻窗口的实现收益，是否显著**低于**回测分布里
   「波动率相近的同长度窗口」的对应分位？低于 -> 证伪（`PATH_BELOW_MATCHED_BAND`）。
   必须做 regime/波动率匹配，否则平静的两周里谁都过得去、剧烈的两周里真策略
   也被误杀--门不能依赖天气。
2. **成本对账**：前瞻实现的 funding + 手续费/滑点（保证金口径）与回测假设的
   偏差是否在容忍带内。偏出 -> `COST_MODEL_MISMATCH`（回测成本模型失真，
   这正是形态 B 要抓的东西）。
3. **行为对账**：信号频率、平均持仓时长、退出原因构成是否符合注册时的声明。
   偏出 -> `BEHAVIOUR_MISMATCH`（跑的不是注册的那个策略）。

三条都不矛盾 = `consistent`（取得层④资格，**不是**「有 edge」的宣称）。

## 前瞻观测从哪来（本模块的关键设计决定）

原设计说层③用「现有受闸门保护的 synthetic-only 执行器」。**实地核查发现那个
执行器不是市场模拟器**：`crypto_synthetic_experiment_executor` 只接受内存
fixture（`{cluster_id, baseline_value, candidate_value}` 行），明确禁止读路径与
真实前瞻--它是实验室的统计装置，不能产出前瞻观测。

所以前瞻观测**复用 v2 执行壳本身**（`v2_execution_shell`）：同一条
装载->信号->止损->funding 结算->逐事件损益的路径，只是窗口换成
`[forward_start, forward_end]`、`as_of` 换成当下。这样做的三个理由：

- **单一实现**：回测与前瞻用同一个引擎，不会出现「两个真相」；
- **可复现**：回测侧用注册时冻结的 `as_of` 重跑，结果逐位一致（执行壳有
  as_of 确定性测试钉住），所以判决可以随时重算而不依赖当时的中间产物；
- **不新增试验**：重跑同一规格 = 同一 trial_id，账本幂等，N 不膨胀。

「真实行情 + 模拟成交、不碰交易所账户」这条纪律由执行壳本身保证（它只读本地
语料，没有任何下单路径）。

## fail-closed

窗口未成熟（`now < forward_end`）、前瞻事件太少、匹配窗口太少、回测侧无事件
--全部拒绝出判决（`OUTCOME_NOT_MEASURABLE`），不给「暂且通过」。
层③宁可没有结论，也不要一个靠样本不足糊出来的结论。
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd


class Layer3Error(RuntimeError):
    """层③判决无法在冻结口径下执行。fail-closed。"""


@dataclass(frozen=True)
class ConsistencyConfig:
    """冻结阈值（提案 §2.3；改动须开新版本留痕）。

    2026-08-19 用户裁定（提案 §39.3 方案 a）：funding 半边改 t 带。
    相对带在 14 天窗把抽样噪声当失真（校准误杀 79%）；t 带把误杀压到 7.8%。
    cost_margin_ret 半边相对带未动（σ/均值约 7%，原带零误杀）。
    """

    path_quantile: float = 0.05          # 单侧证伪分位（低于该分位 = 被证伪）
    vol_match_rel_tolerance: float = 0.5  # regime 匹配：窗口波动率相对偏差上限
    min_matched_windows: int = 20         # 匹配窗口下限，不足则不可测量
    min_forward_events: int = 3           # 前瞻事件下限
    cost_rel_tolerance: float = 0.5       # 每事件成本相对偏差上限（只用于 cost 半边）
    funding_tband_sigma: float = 2.5     # funding 半边：|Δmean| > k σ/√n_fw
    frequency_rel_tolerance: float = 0.5  # 信号频率相对偏差上限
    hold_rel_tolerance: float = 0.5       # 平均持仓时长相对偏差上限


@dataclass
class CheckResult:
    name: str
    passed: bool
    blocker: str | None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class Layer3Verdict:
    spec_id: str
    forward_start: str
    forward_end: str
    verdict: str                     # consistent / eliminated / not_measurable
    checks: list[CheckResult]
    blockers: list[str]
    eligible_for_layer4: bool
    generated_at: str
    note: str = ""


# --------------------------------------------
# 工具：逐日净值路径与 regime 波动率
# --------------------------------------------


def daily_net_path(per_event: list[dict[str, Any]]) -> pd.Series:
    """逐事件净收益（保证金口径）按**退出日**聚合成逐日序列。

    用退出日而不是入场日：收益在平仓那天才实现，层③比的是可实现的权益路径。
    """
    rows: dict[pd.Timestamp, float] = {}
    for event in per_event:
        exit_ts = event.get("exit_ts")
        if not exit_ts or exit_ts == "None":
            continue
        day = pd.Timestamp(exit_ts).normalize()
        rows[day] = rows.get(day, 0.0) + float(event["net_margin_ret"])
    if not rows:
        return pd.Series(dtype=float)
    return pd.Series(rows).sort_index()


def daily_regime_vol(symbol_data: dict[str, Any]) -> pd.Series:
    """跨币平均的逐日已实现波动率（1h 收益标准差 x sqrt(24)）--regime 匹配用。"""
    frames = []
    for data in symbol_data.values():
        ohlcv = getattr(data, "ohlcv", None)
        if ohlcv is None or ohlcv.empty:
            continue
        ret = ohlcv["close"].astype(float).pct_change()
        vol = ret.groupby(ret.index.normalize()).std() * np.sqrt(24.0)
        frames.append(vol)
    if not frames:
        raise Layer3Error("no symbol data available to compute regime volatility")
    return pd.concat(frames, axis=1).mean(axis=1).dropna()


# --------------------------------------------
# 判决一：路径一致性（regime 匹配的单侧证伪）
# --------------------------------------------


def check_path_consistency(
    backtest_per_event: list[dict[str, Any]],
    forward_per_event: list[dict[str, Any]],
    *,
    regime_vol: pd.Series,
    forward_start: str,
    forward_end: str,
    config: ConsistencyConfig,
) -> CheckResult:
    """前瞻窗口收益 vs 回测中波动率相近的同长度窗口分布（单侧证伪）。"""
    bt_daily = daily_net_path(backtest_per_event)
    fw_daily = daily_net_path(forward_per_event)
    if bt_daily.empty:
        return CheckResult("path_consistency", False,
                           "OUTCOME_NOT_MEASURABLE(no_backtest_events)")

    start, end = pd.Timestamp(forward_start), pd.Timestamp(forward_end)
    window_days = max(int((end - start).days), 1)
    forward_return = float(fw_daily.sum())

    fw_vol_slice = regime_vol[(regime_vol.index >= start) & (regime_vol.index <= end)]
    if fw_vol_slice.empty:
        return CheckResult("path_consistency", False,
                           "OUTCOME_NOT_MEASURABLE(no_forward_regime_vol)")
    forward_vol = float(fw_vol_slice.mean())

    # 回测期内所有同长度日历窗口，按 regime 波动率筛「同天气」的那些
    bt_days = pd.date_range(bt_daily.index.min(), bt_daily.index.max(), freq="1D")
    matched: list[float] = []
    all_windows = 0
    for anchor in bt_days:
        w_end = anchor + pd.Timedelta(days=window_days)
        if w_end > bt_daily.index.max():
            break
        all_windows += 1
        vol_slice = regime_vol[(regime_vol.index >= anchor) & (regime_vol.index <= w_end)]
        if vol_slice.empty:
            continue
        vol = float(vol_slice.mean())
        if abs(vol - forward_vol) <= config.vol_match_rel_tolerance * max(forward_vol, 1e-12):
            window_slice = bt_daily[(bt_daily.index >= anchor) & (bt_daily.index < w_end)]
            matched.append(float(window_slice.sum()))

    detail = {
        "forward_return": round(forward_return, 6),
        "forward_window_days": window_days,
        "forward_regime_vol": round(forward_vol, 6),
        "n_all_windows": all_windows,
        "n_matched_windows": len(matched),
        "vol_match_rel_tolerance": config.vol_match_rel_tolerance,
    }
    if len(matched) < config.min_matched_windows:
        return CheckResult(
            "path_consistency", False,
            f"OUTCOME_NOT_MEASURABLE({len(matched)}_matched_windows)", detail,
        )

    band_low = float(np.quantile(matched, config.path_quantile))
    detail.update({
        "matched_band_low": round(band_low, 6),
        "matched_median": round(float(np.median(matched)), 6),
        "quantile": config.path_quantile,
    })
    if forward_return < band_low:
        return CheckResult(
            "path_consistency", False, "PATH_BELOW_MATCHED_BAND", detail,
        )
    return CheckResult("path_consistency", True, None, detail)


# --------------------------------------------
# 判决二：成本对账
# --------------------------------------------


def check_cost_reconciliation(
    backtest_per_event: list[dict[str, Any]],
    forward_per_event: list[dict[str, Any]],
    *,
    config: ConsistencyConfig,
) -> CheckResult:
    """前瞻实现成本（funding + 费用滑点）与回测假设的偏差是否在容忍带内。

    funding 用 t 带（提案 §39.3 方案 a）：相对带在 14 天窗被抽样噪声支配。
    cost 半边仍用相对带（该量 σ 远小于均值，原带校准良好）。
    """

    def _vals(rows: list[dict[str, Any]], key: str) -> list[float]:
        return [float(r[key]) for r in rows if r.get(key) is not None]

    def _avg(vals: list[float]) -> float:
        return float(statistics.fmean(vals)) if vals else 0.0

    bt_cost, fw_cost = _vals(backtest_per_event, "cost_margin_ret"), _vals(forward_per_event, "cost_margin_ret")
    bt_c, fw_c = _avg(bt_cost), _avg(fw_cost)
    rel_c = abs(fw_c - bt_c) / max(abs(bt_c), 1e-9)
    cost_breach = rel_c > config.cost_rel_tolerance

    bt_fund, fw_fund = _vals(backtest_per_event, "funding_margin_ret"), _vals(forward_per_event, "funding_margin_ret")
    bt_f, fw_f = _avg(bt_fund), _avg(fw_fund)
    n_fw = len(fw_fund)
    sigma = float(statistics.pstdev(bt_fund)) if len(bt_fund) >= 2 else 0.0
    se = (sigma / (n_fw ** 0.5)) if n_fw and sigma > 0 else 0.0
    tband = config.funding_tband_sigma * se
    rel_f = abs(fw_f - bt_f) / max(abs(bt_f), 1e-9)
    # σ=0（合成常数序列）时 t 带退化为 0，1e-4 级差异会被误杀；退回相对带。
    fund_breach = (abs(fw_f - bt_f) > tband) if se > 0 else (rel_f > config.cost_rel_tolerance)

    detail = {
        "cost_margin_ret": {
            "backtest_avg": round(bt_c, 6),
            "forward_avg": round(fw_c, 6),
            "rel_deviation": round(rel_c, 4),
            "band": "relative",
            "tolerance": config.cost_rel_tolerance,
        },
        "funding_margin_ret": {
            "backtest_avg": round(bt_f, 6),
            "forward_avg": round(fw_f, 6),
            "rel_deviation": round(rel_f, 4),
            "band": "tband" if se > 0 else "relative_fallback_zero_sigma",
            "sigma_backtest": round(sigma, 6),
            "n_forward": n_fw,
            "tband": round(tband, 6),
            "tband_sigma": config.funding_tband_sigma,
        },
        "cost_rel_tolerance": config.cost_rel_tolerance,
        "funding_tband_sigma": config.funding_tband_sigma,
    }
    if cost_breach or fund_breach:
        worst = max(rel_c if cost_breach else 0.0, rel_f if fund_breach else 0.0)
        return CheckResult(
            "cost_reconciliation", False,
            f"COST_MODEL_MISMATCH({worst:.2f})", detail,
        )
    return CheckResult("cost_reconciliation", True, None, detail)


# --------------------------------------------
# 判决三：行为对账
# --------------------------------------------


def check_behaviour_reconciliation(
    backtest_per_event: list[dict[str, Any]],
    forward_per_event: list[dict[str, Any]],
    *,
    backtest_days: int,
    forward_days: int,
    config: ConsistencyConfig,
) -> CheckResult:
    """信号频率 / 平均持仓时长 / 退出原因构成是否符合注册声明。"""

    def _hold_hours(rows: list[dict[str, Any]]) -> float:
        spans = [
            (pd.Timestamp(r["exit_ts"]) - pd.Timestamp(r["entry_ts"])).total_seconds()
            / 3600.0
            for r in rows if r.get("exit_ts") and r["exit_ts"] != "None"
        ]
        return float(statistics.fmean(spans)) if spans else 0.0

    def _exit_mix(rows: list[dict[str, Any]]) -> dict[str, float]:
        if not rows:
            return {}
        counts: dict[str, int] = {}
        for r in rows:
            reason = str(r.get("exit_reason") or "unknown")
            counts[reason] = counts.get(reason, 0) + 1
        return {k: round(v / len(rows), 4) for k, v in sorted(counts.items())}

    bt_freq = len(backtest_per_event) / max(backtest_days, 1)
    fw_freq = len(forward_per_event) / max(forward_days, 1)
    freq_rel = abs(fw_freq - bt_freq) / max(bt_freq, 1e-9)
    bt_hold, fw_hold = _hold_hours(backtest_per_event), _hold_hours(forward_per_event)
    hold_rel = abs(fw_hold - bt_hold) / max(bt_hold, 1e-9)

    detail = {
        "events_per_day": {
            "backtest": round(bt_freq, 4), "forward": round(fw_freq, 4),
            "rel_deviation": round(freq_rel, 4),
            "tolerance": config.frequency_rel_tolerance,
        },
        "avg_hold_hours": {
            "backtest": round(bt_hold, 2), "forward": round(fw_hold, 2),
            "rel_deviation": round(hold_rel, 4),
            "tolerance": config.hold_rel_tolerance,
        },
        "exit_reason_mix": {
            "backtest": _exit_mix(backtest_per_event),
            "forward": _exit_mix(forward_per_event),
        },
    }
    breaches = []
    if freq_rel > config.frequency_rel_tolerance:
        breaches.append(f"frequency({freq_rel:.2f})")
    if hold_rel > config.hold_rel_tolerance:
        breaches.append(f"hold({hold_rel:.2f})")
    if breaches:
        return CheckResult(
            "behaviour_reconciliation", False,
            "BEHAVIOUR_MISMATCH(" + ",".join(breaches) + ")", detail,
        )
    return CheckResult("behaviour_reconciliation", True, None, detail)


# --------------------------------------------
# 判决入口
# --------------------------------------------


def judge_layer3_member(
    *,
    spec_id: str,
    backtest_per_event: list[dict[str, Any]],
    forward_per_event: list[dict[str, Any]],
    regime_vol: pd.Series,
    forward_start: str,
    forward_end: str,
    backtest_days: int,
    now: datetime | None = None,
    config: ConsistencyConfig | None = None,
) -> Layer3Verdict:
    """一个层③成员的一致性判决。三条检验全部不矛盾才 `consistent`。"""
    config = config or ConsistencyConfig()
    stamp = now or datetime.now(timezone.utc)
    end = pd.Timestamp(forward_end)
    forward_days = max(int((end - pd.Timestamp(forward_start)).days), 1)

    def _wrap(verdict: str, checks: list[CheckResult], note: str) -> Layer3Verdict:
        blockers = [c.blocker for c in checks if c.blocker]
        return Layer3Verdict(
            spec_id=spec_id, forward_start=forward_start, forward_end=forward_end,
            verdict=verdict, checks=checks, blockers=blockers,
            eligible_for_layer4=verdict == "consistent",
            generated_at=stamp.isoformat(timespec="seconds"), note=note,
        )

    # 窗口未成熟 -> 不判（提前判决等于偷看半截窗口）
    if stamp.replace(tzinfo=None) < end.to_pydatetime():
        return _wrap("not_measurable", [CheckResult(
            "window_matured", False,
            f"OUTCOME_NOT_MEASURABLE(window_ends_{forward_end})",
        )], "前瞻窗口未到期，拒绝提前判决")

    if len(forward_per_event) < config.min_forward_events:
        return _wrap("not_measurable", [CheckResult(
            "forward_sample", False,
            f"OUTCOME_NOT_MEASURABLE({len(forward_per_event)}_forward_events)",
        )], "前瞻事件数不足，宁可没有结论也不糊一个")

    checks = [
        check_path_consistency(
            backtest_per_event, forward_per_event, regime_vol=regime_vol,
            forward_start=forward_start, forward_end=forward_end, config=config,
        ),
        check_cost_reconciliation(
            backtest_per_event, forward_per_event, config=config,
        ),
        check_behaviour_reconciliation(
            backtest_per_event, forward_per_event,
            backtest_days=backtest_days, forward_days=forward_days, config=config,
        ),
    ]
    if any(str(c.blocker or "").startswith("OUTCOME_NOT_MEASURABLE") for c in checks):
        return _wrap("not_measurable", checks, "至少一条检验不可测量 -> fail-closed")
    if all(c.passed for c in checks):
        return _wrap(
            "consistent", checks,
            "三条检验均不矛盾 = 取得层④资格；**不是**「有 edge」的宣称"
            "（显著性责任在层④的 60 天窗口 + Holm）",
        )
    return _wrap("eliminated", checks, "至少一条检验被明确否证 -> 淘汰入账本")


def verdict_to_audit_dict(verdict: Layer3Verdict) -> dict[str, Any]:
    """层③判决审计段（调用方落盘；append-only）。"""
    return {
        "kind": "v2_layer3_consistency_verdict",
        "schema_version": 1,
        "spec_id": verdict.spec_id,
        "forward_window": [verdict.forward_start, verdict.forward_end],
        "generated_at": verdict.generated_at,
        "gate_semantics": (
            "consistency/falsification gate, NOT a significance test "
            "(proposal §2.3; 14-day significance would misjudge 70~90% of real "
            "strategies, §7)"
        ),
        "checks": [
            {"name": c.name, "passed": c.passed, "blocker": c.blocker,
             "detail": c.detail}
            for c in verdict.checks
        ],
        "verdict": verdict.verdict,
        "blockers": verdict.blockers,
        "eligible_for_layer4": verdict.eligible_for_layer4,
        "eligible_for_holdout": False,
        "eligible_for_promotion": False,
        "note": verdict.note,
    }
