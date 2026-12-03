"""参数扫描优化器: 网格/随机搜索 × 杠杆 × 策略, 多进程并行回测。

防过拟合措施:
- 权益曲线按时间 70/30 切分, 分别报告样本内(IS)/样本外(OOS)收益
- 结果按总收益率排序(用户偏好), 但同时输出回撤/夏普/强平次数供判断
- OOS 大幅衰减的组合基本可以判定过拟合

用法(CLI):
  python -m quantbox.cli optimize --market crypto --symbols top8 --timeframe 4h \
      --strategies "donchian,supertrend" --leverage-grid "5,10,20" --workers 4
"""

from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from quantbox.core.models import Market
from quantbox.engine.backtest import BacktestEngine
from quantbox.paths import REPORTS_DIR
from quantbox.strategies import STRATEGIES

# ---------------- 默认参数网格 ----------------

DEFAULT_GRIDS: dict[str, dict[str, list]] = {
    # 趋势类默认用ATR风险仓位(sizing=risk): 高杠杆下名义由波动率决定, 杠杆只提升保证金效率
    "donchian": {
        "entry_n": [20, 55],
        "exit_n": [10, 20],
        "atr_stop": [2.5, 3.5],
        "adx_min": [0, 22],
        "risk_pct": [0.005, 0.01, 0.02],
    },
    "supertrend": {
        "period": [7, 10],
        "mult": [3.0, 4.0],
        "risk_pct": [0.005, 0.01, 0.02],
    },
    "momentum_rotation": {
        "lookback": [60, 90],
        "top_k": [2, 3],
        "rebalance_every": [7, 14],
        "position_pct": [0.5, 0.95],
    },
    "dual_ma": {
        "fast": [10, 20, 30],
        "slow": [50, 100, 150],
    },
    "rsi_reversion": {
        "rsi_n": [2, 3, 14],
        "buy_below": [10, 20, 30],
        "exit_above": [55, 65, 75],
        "ma_filter": [100, 200],
    },
    "boll_breakout": {
        "n": [20, 30],
        "k": [2.0, 2.5],
        "squeeze_q": [0.25, 0.4],
        "position_pct": [0.1, 0.2],
    },
    "trend_follow": {
        "breakout_n": [40, 55, 70],
        "trailing_stop": [0.1, 0.15],
        "position_pct": [0.05, 0.1],
    },
}


@dataclass
class OptTask:
    strategy: str
    params: dict
    leverage: float


# ---------------- 多进程 worker ----------------

_G: dict = {}


def _init_worker(data: dict, market_value: str, cash: float) -> None:
    _G["data"] = data
    _G["market"] = Market(market_value)
    _G["cash"] = cash


def _run_one(task: OptTask) -> dict:
    try:
        strat = STRATEGIES[task.strategy](dict(task.params))
        engine = BacktestEngine(
            _G["data"],
            strat,
            _G["market"],
            initial_cash=_G["cash"],
            leverage=task.leverage,
        )
        result = engine.run()
        m = result.metrics

        # IS/OOS 70/30 切分
        eq = result.equity
        split = int(len(eq) * 0.7)
        ret_is = float(eq.iloc[split - 1] / eq.iloc[0] - 1) if split > 1 else 0.0
        base_oos = float(eq.iloc[split - 1]) if split >= 1 else float(eq.iloc[0])
        ret_oos = float(eq.iloc[-1] / base_oos - 1) if base_oos > 0 else -1.0
        oos_seg = eq.iloc[split - 1 :]
        dd_oos = float((oos_seg / oos_seg.cummax() - 1).min()) if len(oos_seg) > 1 else 0.0

        # 三段走样一致性: 时间轴均分3段, 各段独立收益; 稳健策略应各段都不深亏
        n3 = len(eq) // 3
        segs = []
        for k in range(3):
            a = k * n3
            b = (k + 1) * n3 if k < 2 else len(eq) - 1
            base = float(eq.iloc[a])
            segs.append(float(eq.iloc[b] / base - 1) if base > 0 else -1.0)

        return {
            "strategy": task.strategy,
            "leverage": task.leverage,
            "params": json.dumps(task.params, ensure_ascii=False),
            "total_return": m["total_return"],
            "ret_is": ret_is,
            "ret_oos": ret_oos,
            "seg1": segs[0],
            "seg2": segs[1],
            "seg3": segs[2],
            "cagr": m["cagr"],
            "max_drawdown": m["max_drawdown"],
            "dd_oos": dd_oos,
            "sharpe": m["sharpe"],
            "num_trades": m["num_trades"],
            "win_rate": m["win_rate"],
            "liquidations": m.get("liquidations", 0.0),
            "funding_paid": m.get("funding_paid", 0.0),
            "error": "",
        }
    except Exception as exc:  # noqa: BLE001 单组合失败不中断整个扫描
        return {
            "strategy": task.strategy,
            "leverage": task.leverage,
            "params": json.dumps(task.params, ensure_ascii=False),
            "total_return": float("nan"),
            "error": f"{type(exc).__name__}: {exc}",
        }


# ---------------- 主入口 ----------------


def build_tasks(
    strategies: list[str],
    leverage_grid: list[float],
    max_combos: int,
    grids_override: dict | None = None,
    seed: int = 42,
) -> list[OptTask]:
    tasks: list[OptTask] = []
    for name in strategies:
        grid = (grids_override or {}).get(name) or DEFAULT_GRIDS.get(name)
        if not grid:
            print(f"  {name}: 无参数网格, 使用默认参数")
            combos = [{}]
        else:
            keys = list(grid)
            combos = [dict(zip(keys, vals)) for vals in itertools.product(*grid.values())]
        for lev in leverage_grid:
            for combo in combos:
                tasks.append(OptTask(name, combo, lev))

    if len(tasks) > max_combos:
        random.seed(seed)
        tasks = random.sample(tasks, max_combos)
    return tasks


def run_sweep(
    data: dict[str, pd.DataFrame],
    market: Market,
    strategies: list[str],
    leverage_grid: list[float],
    cash: float = 10_000.0,
    max_combos: int = 60,
    workers: int = 4,
    report_dir: str | Path | None = None,
) -> pd.DataFrame:
    if report_dir is None:
        report_dir = REPORTS_DIR
    tasks = build_tasks(strategies, leverage_grid, max_combos)
    print(f"共 {len(tasks)} 个组合, {workers} 进程并行, {len(data)} 个标的...")

    rows: list[dict] = []
    with Pool(workers, initializer=_init_worker, initargs=(data, market.value, cash)) as pool:
        for i, row in enumerate(pool.imap_unordered(_run_one, tasks), 1):
            rows.append(row)
            if i % 10 == 0 or i == len(tasks):
                print(f"  进度 {i}/{len(tasks)}")

    df = pd.DataFrame(rows)
    errors = df[df["error"] != ""]
    if not errors.empty:
        print(f"  {len(errors)} 个组合失败, 示例: {errors.iloc[0]['error']}")
    df = df[df["error"] == ""].drop(columns=["error"])
    if df.empty:
        raise RuntimeError("所有组合都失败了")

    df = df.sort_values("total_return", ascending=False).reset_index(drop=True)

    report_dir = Path(report_dir)
    report_dir.mkdir(exist_ok=True)
    tag = f"opt_{market.value}_{datetime.now():%Y%m%d_%H%M%S}"
    df.to_csv(report_dir / f"{tag}.csv", index=False)
    best = df.iloc[0].to_dict()
    (report_dir / f"{tag}_best.json").write_text(
        json.dumps(best, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(f"结果已保存: reports/{tag}.csv")
    return df


def robust_picks(df: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """稳健推荐: 模拟真实研究流程——只用样本内(前70%)选参数, 再看样本外表现。

    条件: 无强平、样本内为正、交易数>=30(样本量)、三段中最差一段>-30%(各时期不深亏)。
    在满足条件的组合里取样本内收益前50%, 然后按样本外收益重排。
    """
    cand = df[
        (df["liquidations"] == 0)
        & (df["ret_is"] > 0)
        & (df["num_trades"] >= 30)
        & (df[["seg1", "seg2", "seg3"]].min(axis=1) > -0.30)
    ].copy()
    if cand.empty:
        return cand
    is_median = cand["ret_is"].median()
    shortlist = cand[cand["ret_is"] >= is_median]
    return shortlist.sort_values("ret_oos", ascending=False).head(top).reset_index(drop=True)
