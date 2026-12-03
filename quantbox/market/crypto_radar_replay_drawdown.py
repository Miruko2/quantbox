"""Crypto radar replay drawdown & risk analysis.

Purely descriptive, read-only risk metrics computed from replay signal
outcomes. Complements the return-focused replay-analysis module with:

- Cumulative return curve (equity curve)
- Maximum drawdown (peak-to-trough)
- Longest losing / winning streaks
- Rolling window performance
- Recovery time statistics
- Per-symbol risk breakdown

Constraints:
- Read-only: never modifies replay artifacts or live data.
- Descriptive only: no parameter search, no trade recommendations.
- Deterministic: same input → same output (SHA256 verified).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantbox.market.crypto_radar_replay_analysis import (
    REPORTS_DIR,
    _filter_starting,
    load_replay_signals,
)

DRAWDOWN_SCHEMA_VERSION = "1.0.0"


class DrawdownAnalysisError(Exception):
    """Raised when drawdown analysis encounters invalid input."""


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------


def compute_equity_curve(returns: list[float]) -> list[float]:
    """Compute cumulative return curve from a sequence of per-trade returns.

    Returns a list of length len(returns)+1 starting at 0.0.
    """
    curve = [0.0]
    for r in returns:
        curve.append(curve[-1] + r)
    return curve


def compute_max_drawdown(equity_curve: list[float]) -> dict[str, Any]:
    """Compute maximum drawdown from an equity curve.

    Returns dict with:
    - max_drawdown: largest peak-to-trough decline (negative number)
    - peak_index: index of the peak before max drawdown
    - trough_index: index of the trough
    - recovery_index: index where curve first exceeds peak again (or None)
    """
    if len(equity_curve) < 2:
        return {
            "max_drawdown": 0.0,
            "peak_index": 0,
            "trough_index": 0,
            "recovery_index": None,
        }

    peak = equity_curve[0]
    peak_idx = 0
    max_dd = 0.0
    best_peak_idx = 0
    best_trough_idx = 0

    for i, val in enumerate(equity_curve):
        if val > peak:
            peak = val
            peak_idx = i
        dd = val - peak
        if dd < max_dd:
            max_dd = dd
            best_peak_idx = peak_idx
            best_trough_idx = i

    # Find recovery: first index after trough where curve >= peak value
    peak_value = equity_curve[best_peak_idx]
    recovery_idx = None
    for i in range(best_trough_idx + 1, len(equity_curve)):
        if equity_curve[i] >= peak_value:
            recovery_idx = i
            break

    return {
        "max_drawdown": round(max_dd, 6),
        "peak_index": best_peak_idx,
        "trough_index": best_trough_idx,
        "recovery_index": recovery_idx,
    }


def compute_streaks(returns: list[float]) -> dict[str, Any]:
    """Compute winning/losing streak statistics.

    A win is return > 0, a loss is return <= 0.
    """
    if not returns:
        return {
            "max_win_streak": 0,
            "max_loss_streak": 0,
            "avg_win_streak": 0.0,
            "avg_loss_streak": 0.0,
            "current_streak_type": None,
            "current_streak_length": 0,
        }

    win_streaks: list[int] = []
    loss_streaks: list[int] = []
    current_type = "win" if returns[0] > 0 else "loss"
    current_len = 1

    for r in returns[1:]:
        r_type = "win" if r > 0 else "loss"
        if r_type == current_type:
            current_len += 1
        else:
            if current_type == "win":
                win_streaks.append(current_len)
            else:
                loss_streaks.append(current_len)
            current_type = r_type
            current_len = 1

    # Flush last streak
    if current_type == "win":
        win_streaks.append(current_len)
    else:
        loss_streaks.append(current_len)

    return {
        "max_win_streak": max(win_streaks) if win_streaks else 0,
        "max_loss_streak": max(loss_streaks) if loss_streaks else 0,
        "avg_win_streak": round(sum(win_streaks) / len(win_streaks), 2) if win_streaks else 0.0,
        "avg_loss_streak": round(sum(loss_streaks) / len(loss_streaks), 2) if loss_streaks else 0.0,
        "current_streak_type": current_type,
        "current_streak_length": current_len,
    }


def compute_rolling_performance(
    returns: list[float], window: int = 30
) -> list[dict[str, Any]]:
    """Compute rolling window mean return.

    Returns a list of dicts with index, window_mean, window_positive_ratio.
    Only includes windows with full data (starts at index=window-1).
    """
    if len(returns) < window:
        return []

    results = []
    for i in range(window - 1, len(returns)):
        w = returns[i - window + 1 : i + 1]
        mean = sum(w) / len(w)
        pos_ratio = sum(1 for r in w if r > 0) / len(w)
        results.append({
            "end_index": i,
            "window_mean": round(mean, 6),
            "window_positive_ratio": round(pos_ratio, 4),
        })
    return results


def compute_recovery_stats(equity_curve: list[float]) -> dict[str, Any]:
    """Compute statistics about all drawdown episodes (not just the max).

    Identifies drawdown episodes as periods where curve is below a prior peak.
    """
    if len(equity_curve) < 2:
        return {"n_episodes": 0, "avg_recovery_signals": None, "max_recovery_signals": None}

    episodes: list[dict[str, int]] = []
    peak = equity_curve[0]
    in_drawdown = False
    dd_start = 0

    for i in range(1, len(equity_curve)):
        if equity_curve[i] >= peak:
            if in_drawdown:
                episodes.append({"start": dd_start, "end": i, "duration": i - dd_start})
                in_drawdown = False
            peak = equity_curve[i]
        else:
            if not in_drawdown:
                in_drawdown = True
                dd_start = i

    # If still in drawdown at end, count as unresolved
    if in_drawdown:
        episodes.append({"start": dd_start, "end": -1, "duration": len(equity_curve) - dd_start})

    if not episodes:
        return {"n_episodes": 0, "avg_recovery_signals": None, "max_recovery_signals": None}

    durations = [e["duration"] for e in episodes]
    resolved = [e["duration"] for e in episodes if e["end"] != -1]

    return {
        "n_episodes": len(episodes),
        "avg_recovery_signals": round(sum(resolved) / len(resolved), 1) if resolved else None,
        "max_recovery_signals": max(resolved) if resolved else None,
        "unresolved_at_end": any(e["end"] == -1 for e in episodes),
    }


# ---------------------------------------------------------------------------
# Full risk analysis
# ---------------------------------------------------------------------------


def run_drawdown_analysis(
    *,
    reports_root: Path | str = REPORTS_DIR,
    rolling_window: int = 30,
) -> dict[str, Any]:
    """Run full drawdown/risk analysis on replay signals.

    Returns a structured dict with overall and per-symbol risk metrics.
    """
    signals = load_replay_signals(reports_root)
    starting = _filter_starting(signals)

    # Extract T+24h returns in chronological order
    dated_returns: list[tuple[str, str, float]] = []  # (timestamp, symbol, return)
    for sig in starting:
        outcomes = sig.get("outcomes") or {}
        t24 = outcomes.get("T+24h")
        if not t24 or t24.get("net_return") is None:
            continue
        ts = sig.get("signal_close") or sig.get("timestamp", "")
        symbol = sig.get("symbol", "?")
        dated_returns.append((str(ts), symbol, float(t24["net_return"])))

    if not dated_returns:
        return {
            "source": "replay_drawdown_analysis",
            "schema_version": DRAWDOWN_SCHEMA_VERSION,
            "status": "no_data",
            "message": "No mature T+24h signals found.",
        }

    # Sort chronologically
    dated_returns.sort(key=lambda x: x[0])
    all_returns = [r[2] for r in dated_returns]

    # Overall metrics
    equity = compute_equity_curve(all_returns)
    max_dd = compute_max_drawdown(equity)
    streaks = compute_streaks(all_returns)
    rolling = compute_rolling_performance(all_returns, window=rolling_window)
    recovery = compute_recovery_stats(equity)

    # Per-symbol breakdown
    symbol_returns: dict[str, list[float]] = {}
    for _, sym, ret in dated_returns:
        symbol_returns.setdefault(sym, []).append(ret)

    per_symbol: dict[str, dict] = {}
    for sym, rets in sorted(symbol_returns.items()):
        if len(rets) < 5:
            continue
        sym_equity = compute_equity_curve(rets)
        sym_dd = compute_max_drawdown(sym_equity)
        sym_streaks = compute_streaks(rets)
        per_symbol[sym] = {
            "n": len(rets),
            "cumulative_return": round(sym_equity[-1], 6),
            "max_drawdown": sym_dd["max_drawdown"],
            "max_loss_streak": sym_streaks["max_loss_streak"],
            "max_win_streak": sym_streaks["max_win_streak"],
        }

    # Summary stats
    n = len(all_returns)
    cumulative = equity[-1]
    mean_ret = sum(all_returns) / n

    result: dict[str, Any] = {
        "source": "replay_drawdown_analysis",
        "schema_version": DRAWDOWN_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
        "sample_size": n,
        "rolling_window": rolling_window,
        "overall": {
            "cumulative_return": round(cumulative, 6),
            "mean_return": round(mean_ret, 6),
            "max_drawdown": max_dd["max_drawdown"],
            "max_drawdown_peak_index": max_dd["peak_index"],
            "max_drawdown_trough_index": max_dd["trough_index"],
            "max_drawdown_recovery_index": max_dd["recovery_index"],
            "streaks": streaks,
            "recovery": recovery,
        },
        "rolling_performance": rolling,
        "per_symbol": per_symbol,
        "observation_only": True,
    }

    # Deterministic hash (excludes generated_at)
    hashable = {k: v for k, v in result.items() if k != "generated_at"}
    result["drawdown_sha256"] = hashlib.sha256(
        json.dumps(hashable, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()

    return result


def generate_drawdown_markdown(
    *,
    reports_root: Path | str = REPORTS_DIR,
    rolling_window: int = 30,
) -> str:
    """Generate a markdown risk report from drawdown analysis."""
    result = run_drawdown_analysis(reports_root=reports_root, rolling_window=rolling_window)

    if result.get("status") == "no_data":
        return "# Crypto 雷达回放风险报告\n\n无可用回放数据。\n"

    overall = result["overall"]
    streaks = overall["streaks"]
    recovery = overall["recovery"]
    n = result["sample_size"]

    lines: list[str] = []
    lines.append("## Crypto 雷达 v1 回放风险/回撤报告")
    lines.append("")
    lines.append(f"生成时间：{result['generated_at']}")
    lines.append(f"样本量：{n} starting signals（T+24h 已结算）")
    lines.append("")

    # Overall risk
    lines.append("### 整体风险指标")
    lines.append("")
    lines.append(f"- 累计收益：{overall['cumulative_return']*100:.2f}%")
    lines.append(f"- 平均单笔：{overall['mean_return']*100:.2f}%")
    lines.append(f"- 最大回撤：{overall['max_drawdown']*100:.2f}%")
    lines.append(
        f"  - 峰值位置：第 {overall['max_drawdown_peak_index']} 笔 → "
        f"谷底：第 {overall['max_drawdown_trough_index']} 笔"
    )
    rec_idx = overall["max_drawdown_recovery_index"]
    if rec_idx is not None:
        lines.append(f"  - 恢复位置：第 {rec_idx} 笔（耗时 {rec_idx - overall['max_drawdown_trough_index']} 笔）")
    else:
        lines.append("  - 截至样本结束未恢复")
    lines.append("")

    # Streaks
    lines.append("### 连续盈亏")
    lines.append("")
    lines.append(f"- 最大连胜：{streaks['max_win_streak']} 笔")
    lines.append(f"- 最大连亏：{streaks['max_loss_streak']} 笔")
    lines.append(f"- 平均连胜长度：{streaks['avg_win_streak']}")
    lines.append(f"- 平均连亏长度：{streaks['avg_loss_streak']}")
    lines.append(
        f"- 当前状态：{streaks['current_streak_type']} × {streaks['current_streak_length']}"
    )
    lines.append("")

    # Recovery
    lines.append("### 回撤恢复统计")
    lines.append("")
    lines.append(f"- 回撤 episodes 总数：{recovery['n_episodes']}")
    if recovery["avg_recovery_signals"] is not None:
        lines.append(f"- 平均恢复时间：{recovery['avg_recovery_signals']} 笔")
        lines.append(f"- 最长恢复时间：{recovery['max_recovery_signals']} 笔")
    if recovery.get("unresolved_at_end"):
        lines.append("- ⚠ 样本结束时仍处于回撤中")
    lines.append("")

    # Per-symbol table
    per_symbol = result.get("per_symbol", {})
    if per_symbol:
        lines.append("### 分币种风险")
        lines.append("")
        lines.append("| 币种 | n | 累计收益 | 最大回撤 | 最大连亏 | 最大连胜 |")
        lines.append("|------|---|---------|---------|---------|---------|")
        for sym, data in sorted(per_symbol.items(), key=lambda x: x[1]["max_drawdown"]):
            lines.append(
                f"| {sym} | {data['n']} | {data['cumulative_return']*100:.2f}% "
                f"| {data['max_drawdown']*100:.2f}% | {data['max_loss_streak']} "
                f"| {data['max_win_streak']} |"
            )
        lines.append("")

    # Rolling performance summary
    rolling = result.get("rolling_performance", [])
    if rolling:
        worst_window = min(rolling, key=lambda x: x["window_mean"])
        best_window = max(rolling, key=lambda x: x["window_mean"])
        lines.append(f"### 滚动 {result['rolling_window']} 笔表现")
        lines.append("")
        lines.append(
            f"- 最佳窗口：mean={best_window['window_mean']*100:.2f}% "
            f"(结束于第 {best_window['end_index']} 笔)"
        )
        lines.append(
            f"- 最差窗口：mean={worst_window['window_mean']*100:.2f}% "
            f"(结束于第 {worst_window['end_index']} 笔)"
        )
        # Count how many windows are negative
        neg_windows = sum(1 for w in rolling if w["window_mean"] < 0)
        lines.append(f"- 负期望窗口占比：{neg_windows}/{len(rolling)} ({neg_windows/len(rolling)*100:.1f}%)")
        lines.append("")

    # Caveats
    lines.append("### 局限")
    lines.append("")
    lines.append("- 回撤按信号序号计算，非按日历时间（信号密度不均匀）")
    lines.append("- 未考虑仓位大小/资金管理（等权单笔模型）")
    lines.append("- 不构成交易建议")
    lines.append("")
    lines.append(f"---\n*drawdown_sha256: {result.get('drawdown_sha256', '?')[:16]}*")

    return "\n".join(lines)
