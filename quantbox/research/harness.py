"""qeval 统一评估入口 —— 让"没有眼睛的 AI"用一条命令得到结构化判定。

evaluate(config, split, seed) 跑一次完整评估, 返回纯字典(可 json.dumps):
  primary       主指标(A股选股 = 该配置排序因子的 Rank IC 均值)
  metrics       ic/icir/收益/夏普/回撤/胜率/换手 等
  robustness    窗口分段的分段收益(多市况稳健性)
  cost_stress   base / 2x / 5x 成本下的收益(成本压力)
  look_ahead    前视自检(causality + permutation)
  n_samples / window / split / seed / config_hash

三段数据纪律: train / validation / holdout, holdout 受 registry 文件锁保护。
promote_or_reject 给出客观、写死的晋级门槛(见函数 docstring)。
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import pandas as pd

from quantbox.core.fees import ASHARE_FEES
from quantbox.data import ashare
from quantbox.data.events import effective_weights
from quantbox.data.store import DataStore
from quantbox.paths import DATA_DIR
from quantbox.research import lookahead_checks, registry

# 因子列映射: 每个选股配置的"排序因子"(primary IC 以此列计算)
_CONFIG_FACTOR = {
    "combined": "combined",
    "tech": "tech",
    "event": "event",
    "smart": "event",
    "smart_regime": "event",
}

# 默认三段划分(月): holdout=最近3个月, validation=其前3个月, 之间留 embargo
DEFAULT_HOLDOUT_MONTHS = 3
DEFAULT_VAL_MONTHS = 3
DEFAULT_EMBARGO_DAYS = 7


def _index_end() -> pd.Timestamp:
    idx = ashare.fetch_index_daily("sh000300", bars=600)
    if idx.empty:
        raise RuntimeError("沪深300指数不可用, 无法划分数据窗口")
    return idx["close"].index[-1]


# ---------------- 数据指纹(可复现性护栏, P0-G) ----------------
#
# 血泪(轮26-27): 前复权每次重下载重定基 + 数据深度变化 → 历史回测非确定性, 冠军指标随
# 数据漂移甚至翻号(smart_regime validation 浅数据 +1.26 → 深数据 -0.77)。指纹把"用了哪
# 版数据"钉进每次评估结果: 换了数据(深度/文件变化)→指纹变→旧结论自动失效, 不再静默骗人。


def _paths_fingerprint(paths, base: "Path | None" = None) -> dict:
    """对明确文件集合做流式 SHA-256 内容哈希；同尺寸内容变化也必须改变指纹。"""
    base = Path(base) if base is not None else None
    manifest = hashlib.sha256()
    n_files = 0
    total = 0
    for f in sorted({Path(p) for p in paths}, key=lambda p: str(p).lower()):
        if not f.is_file():
            continue
        try:
            rel = str(f.relative_to(base)) if base is not None else f.name
        except ValueError:
            rel = str(f)
        file_hash = hashlib.sha256()
        try:
            with f.open("rb") as fh:
                while True:
                    chunk = fh.read(1024 * 1024)
                    if not chunk:
                        break
                    file_hash.update(chunk)
            size = f.stat().st_size
        except OSError:
            continue
        manifest.update(rel.replace("\\", "/").encode("utf-8"))
        manifest.update(b"\0")
        manifest.update(file_hash.digest())
        manifest.update(b"\0")
        n_files += 1
        total += size
    return {
        "data_hash": manifest.hexdigest()[:12],
        "n_files": n_files,
        "total_bytes": total,
        "hash_mode": "sha256-content",
    }


def _dir_fingerprint(folder: "Path", pattern: str) -> dict:
    """对目录中匹配文件做完整内容哈希(点3轻量版, 约180MB A股池可接受)。"""
    folder = Path(folder)
    files = sorted(folder.glob(pattern)) if folder.exists() else []
    return _paths_fingerprint(files, base=folder)


def _frame_fingerprint(data) -> dict:
    """对评估实际使用的指数 Series/DataFrame 做确定性内容哈希，不额外联网。"""
    if data is None or not isinstance(data, (pd.Series, pd.DataFrame)) or data.empty:
        return {"data_hash": hashlib.sha256(b"").hexdigest()[:12], "n_rows": 0,
                "hash_mode": "pandas-content"}
    frame = data.to_frame() if isinstance(data, pd.Series) else data.copy()
    frame = frame.sort_index().sort_index(axis=1)
    digest = hashlib.sha256()
    digest.update("|".join(map(str, frame.columns)).encode("utf-8"))
    digest.update("|".join(map(str, frame.dtypes)).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    return {"data_hash": digest.hexdigest()[:12], "n_rows": int(len(frame)),
            "hash_mode": "pandas-content"}


def resolve_config(config: dict) -> dict:
    """把会漂移的外部研究制品展开进配置，使实验和 holdout 可复现。

    screener/ML 都会消费 reports/event_weights.json。旧实现只哈希配置文件路径外的
    参数，换权重后 config_hash 不变，可能让验证和 holdout 实际使用不同策略。
    这里把当前完整有效权重复制进配置；调用方原 dict 不会被修改。
    """
    resolved = dict(config)
    kind = resolved.get("kind", "screener")
    uses_events = kind == "ml" or (
        kind == "screener" and bool(resolved.get("with_events", True))
    )
    if uses_events:
        overrides = resolved.get("event_weights")
        resolved["event_weights"] = (
            effective_weights()
            if overrides is None
            else effective_weights(overrides, use_calibrated=False)
        )
    return resolved


def data_fingerprint(kind: str, config: dict, root: "Path | None" = None,
                     index_data=None, event_paths=None) -> dict:
    """关键输入的组合内容指纹；价格/事件/基本面/行业/PIT/指数任一变化都会 stale。"""
    root = Path(root) if root is not None else DATA_DIR
    if kind == "crypto_strategy":
        market, tf = "crypto", config.get("timeframe", "4h")
    else:
        market, tf = "ashare", "1d"

    prices = _dir_fingerprint(root / market, f"*_{tf}.parquet")
    components: dict[str, dict] = {"prices": prices}
    if kind == "crypto_strategy":
        perp_root = root / "crypto_perp"
        perp_files = []
        if perp_root.exists():
            for pattern in (
                f"**/ohlcv_{tf}.parquet", f"**/mark_{tf}.parquet", f"**/index_{tf}.parquet",
                f"**/basis_{tf}.parquet", "**/funding.parquet", "**/specs.jsonl", "**/costs.json",
                "**/funding_provenance.json", "**/funding_known_gaps.json",
            ):
                perp_files.extend(perp_root.glob(pattern))
        components["perpetual"] = _paths_fingerprint(perp_files, base=root)
    if kind in ("screener", "ml"):
        months = int(config.get("months", 12)) + 3
        if event_paths is None:
            # 深史优先(backfill-events → data/events/hist_events.parquet), 否则当日浅缓存
            deep = root / "events" / "hist_events.parquet"
            if deep.exists():
                event_paths = [deep]
            else:
                candidates = sorted(root.glob(f"_events_hist_{months}m_*.parquet"))
                event_paths = candidates[-1:]
        components.update({
            "events": _paths_fingerprint(event_paths or [], base=root),
            "fundamentals": _paths_fingerprint([root / "fundamentals.parquet"], base=root),
            "industry": _paths_fingerprint([root / "industry_map.parquet"], base=root),
            "pit": _dir_fingerprint(root / "pit", "spot_*.parquet"),
            "index": _frame_fingerprint(index_data),
        })
    elif bool(config.get("use_real_funding", False)):
        components["funding"] = _dir_fingerprint(root / "crypto", "funding_*.parquet")

    composite_payload = {
        "market": market,
        "timeframe": tf,
        "adjust": "qfq" if market == "ashare" else None,
        "components": {name: comp["data_hash"] for name, comp in sorted(components.items())},
    }
    composite_hash = hashlib.sha256(
        json.dumps(composite_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:12]
    fp = {
        "data_hash": composite_hash,
        "price_hash": prices["data_hash"],
        "n_files": prices["n_files"],
        "total_bytes": prices["total_bytes"],
        "input_files_total": sum(int(c.get("n_files", 0)) for c in components.values()),
        "market": market,
        "timeframe": tf,
        "adjust": "qfq" if market == "ashare" else None,
        "hash_mode": "composite-sha256-content",
        "components": components,
    }
    if kind in ("screener", "ml"):
        weights = config.get("event_weights")
        if weights is None:
            weights = effective_weights()
        else:
            weights = effective_weights(weights, use_calibrated=False)
        blob = json.dumps(weights, sort_keys=True, ensure_ascii=False, default=str)
        fp["event_weights_hash"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]
        fp["n_event_weights"] = len(weights)
    return fp


def compute_splits(months: int = 12,
                   holdout_months: int = DEFAULT_HOLDOUT_MONTHS,
                   val_months: int = DEFAULT_VAL_MONTHS,
                   embargo_days: int = DEFAULT_EMBARGO_DAYS,
                   end: pd.Timestamp | None = None) -> dict:
    """按数据末端日期切出 train/validation/holdout 三段(不重叠, 段间留 embargo)。"""
    end = end if end is not None else _index_end()
    emb = pd.Timedelta(days=embargo_days)
    mo = lambda m: pd.Timedelta(days=int(m * 30.5))  # noqa: E731

    holdout_start = end - mo(holdout_months)
    val_end = holdout_start - emb
    val_start = val_end - mo(val_months)
    train_end = val_start - emb
    train_start = train_end - mo(max(months - holdout_months - val_months, 3))
    return {
        "train": (train_start, train_end),
        "validation": (val_start, val_end),
        "holdout": (holdout_start, end),
    }


def _scaled_fees(k: float):
    """成本压力测试: 所有交易成本分量放大 k 倍。"""
    return replace(
        ASHARE_FEES,
        commission_rate=ASHARE_FEES.commission_rate * k,
        min_commission=ASHARE_FEES.min_commission * k,
        stamp_tax_sell=ASHARE_FEES.stamp_tax_sell * k,
        slippage_bps=ASHARE_FEES.slippage_bps * k,
    )


def _scaled_crypto_fees(k: float):
    """crypto 成本压力: 放大佣金 + 滑点 k 倍(资金费/杠杆维持另计, 见引擎)。"""
    from quantbox.core.fees import CRYPTO_FEES, FeeModel
    return replace(
        CRYPTO_FEES,
        commission_rate=CRYPTO_FEES.commission_rate * k,
        slippage_bps=CRYPTO_FEES.slippage_bps * k,
    )


# 点7(双门槛): A股因子不仅要有 RankIC, 还必须证明 TopK 组合能在保守成本后变现。
# 阈值是晋级纪律, 不是从当前 validation/holdout 反推出来的参数:
# - 至少两个自然月有正主动收益, 防单月运气;
# - 单月最多贡献 80% 的正主动收益;
# - 单只股票最多贡献 50% 的已实现正盈利。
MIN_POSITIVE_EXCESS_MONTHS = 2
MAX_MONTH_EXCESS_SHARE = 0.80
MAX_SYMBOL_PROFIT_SHARE = 0.50


def _tradability_stats(sim: dict, benchmark: pd.Series) -> dict:
    """从 2x 成本组合计算主动收益/Beta/集中度, 供 validation+holdout 同一硬门槛。

    `sim` 必须是 ScreenBacktest._simulate 的结果。股票集中度使用已平仓交易的净 PnL;
    未平仓收益无法可靠分摊时宁可保守地让门槛报"证据不足", 不把它误当分散收益。
    """
    eq = sim.get("equity")
    if not isinstance(eq, pd.Series) or eq.empty or benchmark is None or len(benchmark) < 2:
        return {}

    aligned = pd.concat(
        [eq.astype(float).rename("strategy"), benchmark.astype(float).rename("benchmark")],
        axis=1,
    ).sort_index().ffill().dropna()
    if len(aligned) < 3:
        return {}

    rets = aligned.pct_change().dropna()
    if rets.empty:
        return {}
    var_bench = float(rets["benchmark"].var())
    if var_bench > 0:
        beta = float(rets["strategy"].cov(rets["benchmark"]) / var_bench)
    else:
        beta = 0.0
    beta_adjusted_alpha = float((rets["strategy"] - beta * rets["benchmark"]).mean() * 242)

    month_key = rets.index.to_period("M")
    monthly_strategy = (1.0 + rets["strategy"]).groupby(month_key).prod() - 1.0
    monthly_benchmark = (1.0 + rets["benchmark"]).groupby(month_key).prod() - 1.0
    monthly_excess = monthly_strategy - monthly_benchmark
    positive_months = monthly_excess[monthly_excess > 0]
    max_month_share = (
        float(positive_months.max() / positive_months.sum())
        if not positive_months.empty and float(positive_months.sum()) > 0
        else None
    )

    pnl_by_symbol: dict[str, float] = {}
    for trade in sim.get("trades") or []:
        symbol = str(trade.get("symbol") or "")
        if not symbol:
            continue
        pnl_by_symbol[symbol] = pnl_by_symbol.get(symbol, 0.0) + float(trade.get("pnl", 0.0) or 0.0)
    positive_symbols = [pnl for pnl in pnl_by_symbol.values() if pnl > 0]
    top_symbol_share = (
        float(max(positive_symbols) / sum(positive_symbols)) if positive_symbols else None
    )

    strategy_total = float(aligned["strategy"].iloc[-1] / aligned["strategy"].iloc[0] - 1.0)
    benchmark_total = float(aligned["benchmark"].iloc[-1] / aligned["benchmark"].iloc[0] - 1.0)
    return {
        "two_x_cost_excess_return": round(strategy_total - benchmark_total, 4),
        "portfolio_beta": round(beta, 4),
        "beta_adjusted_alpha_annualized": round(beta_adjusted_alpha, 4),
        "n_months": int(len(monthly_excess)),
        "positive_excess_months": int((monthly_excess > 0).sum()),
        "max_positive_month_excess_share": round(max_month_share, 4) if max_month_share is not None else None,
        "n_profitable_symbols": int(len(positive_symbols)),
        "top_symbol_profit_share": round(top_symbol_share, 4) if top_symbol_share is not None else None,
    }


def _tradability_failure(result: dict) -> str | None:
    """返回 A股组合层硬门槛的首个失败原因; None 表示全部通过。"""
    cost = result.get("cost_stress") or {}
    stats = result.get("tradability") or {}
    excess_2x = cost.get("2x_cost_excess")
    if excess_2x is None:
        excess_2x = stats.get("two_x_cost_excess_return")
    if excess_2x is None or excess_2x <= 0:
        return f"2x成本后相对基准超额非正({excess_2x})"

    alpha = stats.get("beta_adjusted_alpha_annualized")
    if alpha is None or alpha <= 0:
        return f"Beta调整后年化alpha非正({alpha})"

    n_months = int(stats.get("n_months") or 0)
    n_positive = int(stats.get("positive_excess_months") or 0)
    if n_months < MIN_POSITIVE_EXCESS_MONTHS or n_positive < MIN_POSITIVE_EXCESS_MONTHS:
        return f"正超额月份不足({n_positive}/{n_months}, 至少{MIN_POSITIVE_EXCESS_MONTHS}个月)"
    month_share = stats.get("max_positive_month_excess_share")
    if month_share is None or month_share > MAX_MONTH_EXCESS_SHARE:
        return f"正超额过度集中于单月({month_share}, 上限{MAX_MONTH_EXCESS_SHARE:.0%})"

    symbol_share = stats.get("top_symbol_profit_share")
    if symbol_share is None or symbol_share > MAX_SYMBOL_PROFIT_SHARE:
        return f"已实现正盈利过度集中于单只股票({symbol_share}, 上限{MAX_SYMBOL_PROFIT_SHARE:.0%})"
    return None


def _segment_returns(sb, prep: dict, config: str, n_segments: int = 3) -> dict:
    """把窗口按日期切成 n 段, 每段单独跑组合模拟, 返回分段收益(多市况稳健性)。"""
    calendar = prep["calendar"]
    signal_days = prep["signal_days"]
    scored_by_day = prep["scored_by_day"]
    idx_close = prep["idx_close"]
    universe = prep["universe"]
    if len(calendar) < n_segments * 8:
        return {}
    bounds = [calendar[int(len(calendar) * i / n_segments)] for i in range(n_segments)] + [calendar[-1]]
    out = {}
    for s in range(n_segments):
        lo, hi = bounds[s], bounds[s + 1]
        seg_cal = calendar[(calendar >= lo) & (calendar <= hi)]
        seg_days = [t for t in signal_days if lo <= t < seg_cal[-2]] if len(seg_cal) > 2 else []
        if len(seg_cal) < 8 or not seg_days:
            continue
        sim = sb._simulate(universe, seg_cal, seg_days, scored_by_day, config, idx_close=idx_close)
        bench = idx_close.loc[seg_cal[0]:seg_cal[-1]]
        bench_ret = float(bench.iloc[-1] / bench.iloc[0] - 1) if len(bench) > 1 else 0.0
        out[f"seg{s + 1}"] = {
            "window": [str(lo.date()), str(hi.date())],
            "total_return": sim["metrics"]["total_return"],
            "sharpe": sim["metrics"]["sharpe"],
            "max_drawdown": sim["metrics"]["max_drawdown"],
            "benchmark_return": round(bench_ret, 4),
            "excess": round(sim["metrics"]["total_return"] - bench_ret, 4),
        }
    return out


def _evaluate_screener(config: dict, split: str, seed: int,
                       end: "pd.Timestamp | None" = None, light: bool = False) -> dict:
    from quantbox.research.screen_backtest import ScreenBacktest

    conf_name = config.get("config", "smart")
    factor_col = _CONFIG_FACTOR.get(conf_name, "event")
    months = int(config.get("months", 12))
    top_n = int(config.get("top_n", 10))
    rebalance = int(config.get("rebalance", 5))
    with_events = bool(config.get("with_events", True))

    splits = compute_splits(months=months,
                            holdout_months=config.get("holdout_months", DEFAULT_HOLDOUT_MONTHS),
                            val_months=config.get("val_months", DEFAULT_VAL_MONTHS),
                            embargo_days=config.get("embargo_days", DEFAULT_EMBARGO_DAYS),
                            end=end)
    if split not in splits:
        raise ValueError(f"未知 split: {split} (可选 {list(splits)})")
    start_date, end_date = splits[split]

    sb = ScreenBacktest(
        months=months, rebalance_days=rebalance, top_n=top_n,
        with_events=with_events, store=DataStore(),
        start_date=start_date, end_date=end_date, verbose=False,
        pit_aware=bool(config.get("pit_aware", True)),
        pit_max_age_days=int(config.get("pit_max_age_days", 10)),
        event_weights=config.get("event_weights"),
        max_stale_days=int(config.get("max_stale_days", 15)),
        event_decay=bool(config.get("event_decay", False)),
        event_sources=(tuple(config["event_sources"]) if config.get("event_sources") else None),
        strict_event_coverage=bool(config.get("strict_event_coverage", True)),
    )
    prep = sb.prepare()

    # ---- 因子分析(IC/分层) ----
    analytics = sb._factor_analytics(prep["universe"], prep["calendar"],
                                     prep["signal_days"], prep["scored_by_day"])
    ic = analytics["ic"].get(factor_col) or analytics["ic"].get("combined") or {}
    primary = ic.get("ic_mean")

    # ---- 组合模拟(base) ----
    sim = sb._simulate(prep["universe"], prep["calendar"], prep["signal_days"],
                       prep["scored_by_day"], conf_name, idx_close=prep["idx_close"])
    m = sim["metrics"]
    bench = prep["idx_close"].loc[prep["calendar"][0]:prep["calendar"][-1]]
    bench_ret = float(bench.iloc[-1] / bench.iloc[0] - 1) if len(bench) > 1 else 0.0

    if light:
        # 轻量: 只保留 primary + 核心指标(多窗口审计用), 跳过成本压力/稳健性/前视置换
        cost_stress, robustness, tradability = {}, {}, {}
        look_ahead = {"passed": None, "skipped": True}
    else:
        # ---- 成本压力 ----
        sim_2x = sb._simulate(
            prep["universe"], prep["calendar"], prep["signal_days"], prep["scored_by_day"],
            conf_name, idx_close=prep["idx_close"], fees=_scaled_fees(2.0),
        )
        sim_5x = sb._simulate(
            prep["universe"], prep["calendar"], prep["signal_days"], prep["scored_by_day"],
            conf_name, idx_close=prep["idx_close"], fees=_scaled_fees(5.0),
        )
        cost_stress = {
            "base": m["total_return"],
            "2x_cost": sim_2x["metrics"]["total_return"],
            "5x_cost": sim_5x["metrics"]["total_return"],
            "base_excess": round(m["total_return"] - bench_ret, 4),
            "2x_cost_excess": round(sim_2x["metrics"]["total_return"] - bench_ret, 4),
            "5x_cost_excess": round(sim_5x["metrics"]["total_return"] - bench_ret, 4),
        }
        tradability = _tradability_stats(sim_2x, bench)

        # ---- 稳健性分段 ----
        robustness = _segment_returns(sb, prep, conf_name)

        # ---- 前视自检 ----
        look_ahead = lookahead_checks.run_screener_checks(sb, prep, factor_col=factor_col, seed=seed)

    metrics = {
        "ic_mean": ic.get("ic_mean"),
        "icir": ic.get("icir"),
        "ic_pos_rate": ic.get("ic_pos_rate"),
        "total_return": m["total_return"],
        "cagr": m["cagr"],
        "sharpe": m["sharpe"],
        "max_drawdown": m["max_drawdown"],
        "win_rate": m["win_rate"],
        "num_trades": m["num_trades"],
        "benchmark_return": round(bench_ret, 4),
        "excess_return": round(m["total_return"] - bench_ret, 4),
        "quintile_spread": (round(analytics["quintile_fwd_ret"].get("Q5", 0)
                                  - analytics["quintile_fwd_ret"].get("Q1", 0), 4)
                            if analytics.get("quintile_fwd_ret") else None),
    }
    return {
        "primary": primary,
        "metrics": metrics,
        "robustness": robustness,
        "cost_stress": cost_stress,
        "tradability": tradability,
        "look_ahead": look_ahead,
        "n_samples": int(ic.get("n", 0)),
        "window": [str(prep["calendar"][0].date()), str(prep["calendar"][-1].date())],
        "pit_coverage": prep.get("pit_coverage", 0.0),
        "event_lineage": sb._event_lineage_report,
        "_fingerprint_inputs": {
            "index_data": prep.get("idx_close"),
            "event_paths": ([sb._events_cache_path] if sb._events_cache_path is not None else []),
        },
    }


def _evaluate_ml(config: dict, split: str, seed: int,
                 end: "pd.Timestamp | None" = None, light: bool = False) -> dict:
    """ML 截面排序器(LightGBM walk-forward)按 split 窗口评估。

    primary = 样本外 Rank IC 均值(MLRanker.train_eval 的 report["ic"]["ic_mean"])。
    OOS 测试日严格落在 split 窗口内(oos_start_date=split起点, end_date=split末端),
    训练只用其之前的数据(walk-forward + embargo), 前视自检用 embargo + 置换检验。
    组合层(成本压力/稳健性分段)复用 MLRanker 内部 TopK 的同一执行引擎(ScreenBacktest)。
    """
    from quantbox.research.ml_ranker import MLRanker

    months = int(config.get("months", 12))
    top_n = int(config.get("top_n", 10))
    rebalance = int(config.get("rebalance", 5))
    ml_objective = config.get("ml_objective", "regression")  # regression | lambdarank

    splits = compute_splits(months=months,
                            holdout_months=config.get("holdout_months", DEFAULT_HOLDOUT_MONTHS),
                            val_months=config.get("val_months", DEFAULT_VAL_MONTHS),
                            embargo_days=config.get("embargo_days", DEFAULT_EMBARGO_DAYS),
                            end=end)
    if split not in splits:
        raise ValueError(f"未知 split: {split} (可选 {list(splits)})")
    start_date, end_date = splits[split]

    ranker = MLRanker(
        months=months, rebalance_days=rebalance, top_n=top_n,
        store=DataStore(), verbose=False, objective=ml_objective,
        end_date=end_date, oos_start_date=start_date,
        event_weights=config.get("event_weights"),
        pit_aware=bool(config.get("pit_aware", True)),
        pit_max_age_days=int(config.get("pit_max_age_days", 10)),
        event_sources=(tuple(config["event_sources"]) if config.get("event_sources") else None),
        strict_event_coverage=bool(config.get("strict_event_coverage", True)),
    )
    # CHK-2 护栏: 数据不足(walk-forward 训练样本不足/无 OOS 预测日)时优雅降级, 而非让
    # qeval run 崩溃。多窗口审计最老窗(数据饥饿)会走到这里; evaluate_multiwindow 已在
    # 调用层 try/except 容错, 但单次 qeval run 没有--这里统一兜底, 返回同 schema 的降级结果。
    # 注: 不在 train_eval 内部吞异常--ml-train CLI 直接调 train_eval 时仍应明确报错。
    try:
        rep = ranker.train_eval(save_model=False)
    except (RuntimeError, IndexError) as exc:
        return {
            "primary": None,
            "metrics": {},
            "robustness": {},
            "cost_stress": {},
            "look_ahead": {"passed": None, "skipped": True},
            "n_samples": 0,
            "window": None,
            "insufficient_data": True,
            "insufficient_reason": f"{type(exc).__name__}: {exc}",
        }

    ic = rep.get("ic") or {}
    primary = ic.get("ic_mean")
    topk = rep.get("oos_topk") or {}
    bench_ret = rep.get("oos_benchmark_return")

    metrics = {
        "ic_mean": ic.get("ic_mean"),
        "icir": ic.get("icir"),
        "ic_pos_rate": ic.get("ic_pos_rate"),
        "total_return": topk.get("total_return"),
        "cagr": topk.get("cagr"),
        "sharpe": topk.get("sharpe"),
        "max_drawdown": topk.get("max_drawdown"),
        "win_rate": topk.get("win_rate"),
        "num_trades": topk.get("num_trades"),
        "benchmark_return": bench_ret,
        "excess_return": (round((topk.get("total_return") or 0.0) - (bench_ret or 0.0), 4)
                          if topk.get("total_return") is not None else None),
    }

    # ---- 前视自检(embargo + 置换检验) ----
    if light:
        look_ahead = {"passed": None, "skipped": True}
    else:
        look_ahead = lookahead_checks.run_ml_checks(
            rep.get("_wf_audit", []), rep.get("_oos_pairs", {}), ranker.embargo_days, seed=seed)

    # ---- 成本压力 + 稳健性分段(复用 OOS TopK 的同一执行引擎) ----
    cost_stress: dict = {}
    robustness: dict = {}
    tradability: dict = {}
    ctx = rep.get("_oos_ctx")
    if ctx and not light:
        sb = ctx["sb"]

        sim_2x = sb._simulate(
            ctx["universe"], ctx["calendar"], ctx["signal_days"], ctx["scored_by_day"],
            "combined", fees=_scaled_fees(2.0),
        )
        sim_5x = sb._simulate(
            ctx["universe"], ctx["calendar"], ctx["signal_days"], ctx["scored_by_day"],
            "combined", fees=_scaled_fees(5.0),
        )
        _bench = ctx["idx_close"].loc[ctx["calendar"][0]:ctx["calendar"][-1]]
        _bench_ret = float(_bench.iloc[-1] / _bench.iloc[0] - 1.0) if len(_bench) > 1 else 0.0
        cost_stress = {
            "base": topk.get("total_return"),
            "2x_cost": sim_2x["metrics"]["total_return"],
            "5x_cost": sim_5x["metrics"]["total_return"],
            "base_excess": round((topk.get("total_return") or 0.0) - _bench_ret, 4),
            "2x_cost_excess": round(sim_2x["metrics"]["total_return"] - _bench_ret, 4),
            "5x_cost_excess": round(sim_5x["metrics"]["total_return"] - _bench_ret, 4),
        }
        tradability = _tradability_stats(sim_2x, _bench)
        robustness = _segment_returns(sb, {
            "universe": ctx["universe"], "idx_close": ctx["idx_close"],
            "calendar": ctx["calendar"], "signal_days": ctx["signal_days"],
            "scored_by_day": ctx["scored_by_day"],
        }, "combined")

    return {
        "primary": primary,
        "metrics": metrics,
        "robustness": robustness,
        "cost_stress": cost_stress,
        "tradability": tradability,
        "look_ahead": look_ahead,
        "n_samples": int(ic.get("n", 0) or 0),
        "window": rep.get("oos_window"),
        "ml_retrains": rep.get("retrains"),
        "ml_samples": rep.get("samples"),
        "pit_coverage": rep.get("pit_coverage", 0.0),
        "event_lineage": ranker._event_lineage_report,
        "_fingerprint_inputs": rep.get("_fingerprint_inputs", {}),
    }


def _evaluate_crypto_strategy(config: dict, split: str, seed: int,
                              end: "pd.Timestamp | None" = None, light: bool = False) -> dict:
    """加密货币规则型策略按 split 窗口回测评估(primary=样本外夏普)。

    config: {"kind":"crypto_strategy","strategy":"donchian","symbols":"top8",
             "timeframe":"4h","leverage":1,"params":{...},"months":18,...}
    三段窗口按 crypto 数据末端切分(compute_splits 的 end 参数); 组合层目标 risk_adjusted:
    夏普领先 + 回撤不恶化 + 收益不塌。成本压力放大 CRYPTO_FEES; 前视自检=打乱K线置换。
    """
    from quantbox.core.models import Market
    from quantbox.data.universe import expand_symbols
    from quantbox.strategies import STRATEGIES
    from quantbox.engine.backtest import BacktestEngine
    # FeeModel 是 cost_source="perpetual_snapshot" 分支要用的; 漏导入会让该分支
    # 抛 NameError(ruff F821 查出)。同文件另一处 (crypto 组合评估) 一直导了两个名字。
    from quantbox.core.fees import CRYPTO_FEES, FeeModel

    strat_name = config.get("strategy", "donchian")
    if strat_name not in STRATEGIES:
        raise ValueError(f"未知 crypto 策略: {strat_name} (可选 {list(STRATEGIES)})")
    symbols = expand_symbols(config.get("symbols", "top8"), "crypto")
    timeframe = config.get("timeframe", "4h")
    leverage = float(config.get("leverage", 1.0))
    params = dict(config.get("params", {}))
    months = int(config.get("months", 18))
    # 默认用常数资金费率(确定性 + 无网络依赖 + qeval 可复现); config 可开真实费率做终校
    use_real_funding = bool(config.get("use_real_funding", False))

    cost_source = str(config.get("cost_source", "legacy_crypto_default"))
    fee_role = str(config.get("fee_role", "taker"))
    if cost_source == "perpetual_snapshot":
        from quantbox.data.perpetual import load_cost_snapshot
        cost = load_cost_snapshot(symbols, role=fee_role)
        base_fees = FeeModel(
            commission_rate=cost["commission_rate"],
            slippage_bps=cost["slippage_bps"],
        )
    elif cost_source == "legacy_crypto_default":
        base_fees = CRYPTO_FEES
    else:
        raise ValueError(f"未知 cost_source: {cost_source}")

    store = DataStore()
    data_full: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        df = store.load(Market.CRYPTO, sym, timeframe)
        if df is not None and not df.empty:
            data_full[sym] = df.sort_index()
    if not data_full:
        raise RuntimeError("无 crypto 本地数据(先 quantbox update --market crypto)")

    # 三段窗口: 按各 symbol 共同数据末端(min last)切分, 保证所有标的都有该段数据;
    # end 锚点(多窗口审计)优先, 但不得晚于数据末端
    data_end = min(df.index[-1] for df in data_full.values())
    end = min(end, data_end) if end is not None else data_end
    splits = compute_splits(months=months,
                            holdout_months=config.get("holdout_months", DEFAULT_HOLDOUT_MONTHS),
                            val_months=config.get("val_months", DEFAULT_VAL_MONTHS),
                            embargo_days=config.get("embargo_days", DEFAULT_EMBARGO_DAYS),
                            end=end)
    if split not in splits:
        raise ValueError(f"未知 split: {split} (可选 {list(splits)})")
    start_date, end_date = splits[split]

    def _slice(dmap):
        out = {}
        for s, df in dmap.items():
            sl = df[(df.index >= start_date) & (df.index <= end_date)]
            if len(sl) >= 60:  # 至少 60 根 bar 才够 warmup + 交易
                out[s] = sl
        return out

    data = _slice(data_full)
    if not data:
        raise RuntimeError(f"split={split} 窗口内 crypto 数据不足({start_date.date()}~{end_date.date()})")

    def _run(fees, data_in, funding_multiplier=1.0):
        strat = STRATEGIES[strat_name](dict(params))
        eng = BacktestEngine(data_in, strat, Market.CRYPTO, fees=fees,
                             leverage=leverage, verbose=False, use_real_funding=use_real_funding,
                             funding_multiplier=funding_multiplier)
        return eng.run()

    res = _run(base_fees, data)
    m = res.metrics
    primary = m.get("sharpe")
    all_idx = sorted(set().union(*[df.index for df in data.values()]))

    if light:
        # 轻量: 只保留 primary + 核心指标(多窗口审计用)
        return {
            "primary": primary,
            "metrics": {
                "sharpe": m.get("sharpe"), "total_return": m.get("total_return"),
                "cagr": m.get("cagr"), "max_drawdown": m.get("max_drawdown"),
                "win_rate": m.get("win_rate"), "num_trades": m.get("num_trades"),
                "leverage": m.get("leverage"), "liquidations": m.get("liquidations"),
            },
            "robustness": {}, "cost_stress": {},
            "look_ahead": {"passed": None, "skipped": True},
            "n_samples": len(all_idx),
            "window": [str(start_date.date()), str(end_date.date())],
            "symbols": list(data), "strategy": strat_name, "timeframe": timeframe,
        }

    # ---- 成本压力 ----
    def _ret_at_cost(k):
        stressed = replace(
            base_fees,
            commission_rate=base_fees.commission_rate * k,
            slippage_bps=base_fees.slippage_bps * k,
        )
        return _run(stressed, data, funding_multiplier=k).metrics["total_return"]

    cost_stress = {"base": m["total_return"], "2x_cost": _ret_at_cost(2.0), "5x_cost": _ret_at_cost(5.0)}

    # ---- 稳健性分段(窗口 3 等分, 每段单独回测) ----
    robustness = {}
    if len(all_idx) >= 24:
        bounds = [all_idx[int(len(all_idx) * i / 3)] for i in range(3)] + [all_idx[-1]]
        for s in range(3):
            lo, hi = bounds[s], bounds[s + 1]
            seg = {sym: df[(df.index >= lo) & (df.index <= hi)] for sym, df in data.items()}
            seg = {sym: d for sym, d in seg.items() if len(d) >= 30}
            if not seg:
                continue
            try:
                sm = _run(base_fees, seg).metrics
                robustness[f"seg{s + 1}"] = {
                    "window": [str(lo.date()), str(hi.date())],
                    "total_return": round(sm["total_return"], 4),
                    "sharpe": round(sm["sharpe"], 3),
                    "max_drawdown": round(sm["max_drawdown"], 4),
                }
            except Exception:  # noqa: BLE001 单段失败不阻断
                continue

    # ---- 前视自检(打乱 K 线置换; 复用同一回测闭包取夏普) ----
    def _run_sharpe(data_in):
        return _run(base_fees, data_in).metrics.get("sharpe")

    look_ahead = lookahead_checks.run_crypto_checks(_run_sharpe, data, seed=seed, n_shuffle=12)

    metrics = {
        "sharpe": m.get("sharpe"),
        "total_return": m.get("total_return"),
        "cagr": m.get("cagr"),
        "max_drawdown": m.get("max_drawdown"),
        "win_rate": m.get("win_rate"),
        "num_trades": m.get("num_trades"),
        "leverage": m.get("leverage"),
        "liquidations": m.get("liquidations"),
        "funding_paid": m.get("funding_paid"),
        "total_commission": m.get("total_commission"),
        "cost_source": cost_source,
        "fee_role": fee_role,
        "commission_rate": base_fees.commission_rate,
        "slippage_bps": base_fees.slippage_bps,
    }
    return {
        "primary": primary,
        "metrics": metrics,
        "robustness": robustness,
        "cost_stress": cost_stress,
        "look_ahead": look_ahead,
        "n_samples": len(all_idx),
        "window": [str(start_date.date()), str(end_date.date())],
        "symbols": list(data),
        "strategy": strat_name,
        "timeframe": timeframe,
    }


def evaluate(config: dict, split: str = "validation", seed: int = 42,
             end: "pd.Timestamp | None" = None, light: bool = False,
             hypothesis_family_id: str | None = None) -> dict:
    """跑一次完整评估, 返回结构化指标(纯字典)。

    config: {"kind": "screener", "config": "smart", "months": 12, "top_n": 10, ...}
    split:  "train" | "validation" | "holdout"  —— holdout 受 registry 文件锁保护
    end:    窗口划分的锚点日期(None=数据末端)。多窗口审计(evaluate_multiwindow)据此把
            validation 窗口向历史回滚, 得到不同 regime 的窗口。**绝不用于 holdout**(锁不变)。
    light:  轻量模式——跳过成本压力/稳健性分段/前视置换(只算 primary+核心指标), 供多窗口审计
            快速跑多次; 晋级判定(promote)绝不用 light 结果(前视自检为 None)。
    """
    config = resolve_config(config)
    kind = config.get("kind", "screener")
    chash = registry.config_hash(config)

    # 点6: holdout 按预登记假设家族锁；config_hash 旧锁继续作为第二道兼容护栏。
    if split == "holdout":
        if end is not None or light:
            raise ValueError("holdout 评估不接受 end 锚点/light 模式(神圣 holdout 只走标准全套评估)")
        if not hypothesis_family_id:
            raise ValueError("holdout 必须提供预登记 hypothesis_family_id，禁止按 config_hash 变体偷看")
        family_id = registry.validate_hypothesis_family_id(hypothesis_family_id)
        if not registry.can_consume_holdout(chash, family_id):
            raise RuntimeError(
                f"holdout 已被家族={family_id}或config_hash={chash}消费过 "
                f"(family={registry.family_holdout_consumed_count(family_id)}次, "
                f"config={registry.holdout_consumed_count(chash)}次), 神圣 holdout 不可重复使用。"
            )

    if kind == "screener":
        result = _evaluate_screener(config, split, seed, end=end, light=light)
    elif kind == "ml":
        result = _evaluate_ml(config, split, seed, end=end, light=light)
    elif kind == "crypto_strategy":
        result = _evaluate_crypto_strategy(config, split, seed, end=end, light=light)
    else:
        raise ValueError(f"未知 kind: {kind}")

    result.update({"split": split, "seed": seed, "config_hash": chash, "kind": kind})
    # CLI 保存实验时取走此字段，保证后续 holdout 复用完全相同的外部制品快照。
    result["_resolved_config"] = config
    # P0-G: 记录数据指纹, 让"换了数据"可被检测(旧结论不再静默失效)
    fingerprint_inputs = result.pop("_fingerprint_inputs", {}) or {}
    try:
        result["data_fingerprint"] = data_fingerprint(
            kind, config,
            index_data=fingerprint_inputs.get("index_data"),
            event_paths=fingerprint_inputs.get("event_paths"),
        )
    except Exception:  # noqa: BLE001 指纹失败不阻断评估
        result["data_fingerprint"] = None

    if split == "holdout":
        registry.record_holdout_consumed(chash, family_id)
    return result


# ---------------- 多窗口(多 regime)稳健性审计 ----------------
#
# 动机(见 AI_SELF_IMPROVE_LOG 轮次12-15): 系统里每个结论(含已 promote 的 smart_regime
# 冠军)都只由**单一** validation 窗口(单一 regime)裁判。crypto 反复被同一个震荡下行
# 窗口否决; 反过来, 一个策略也可能只因为撞上一个有利 regime 就被 promote(单窗口过拟合)。
# 本审计把 validation 窗口沿历史向前回滚出 K 个**不重叠**窗口(覆盖不同 regime), 看结论
# 是否跨 regime 成立。纯诊断: **绝不消费 holdout, 绝不自动 promote**——是给"没有眼睛的
# AI"在下判定前多问一句"这是真稳健还是单 regime 运气"的镜子。


def multiwindow_windows(base_end: pd.Timestamp, n_windows: int,
                        holdout_months: int = DEFAULT_HOLDOUT_MONTHS,
                        val_months: int = DEFAULT_VAL_MONTHS,
                        embargo_days: int = DEFAULT_EMBARGO_DAYS) -> list:
    """纯日期计算: 从 base_end 向历史回滚出 n_windows 个不重叠的 validation 窗口。

    锚点 E_i = base_end - i*(val_months + embargo); 每个 compute_splits(end=E_i)["validation"]
    给出一个更早的、与相邻窗口不重叠的 validation 窗口。i=0 即"当前真实 validation 窗口"。
    所有窗口都 <= (base_end - holdout) 即真实 holdout 起点, **从不触碰 holdout 数据**。
    返回 [(anchor, (val_start, val_end)), ...](按时间从新到旧)。
    """
    step = pd.Timedelta(days=int(val_months * 30.5) + embargo_days)
    out = []
    for i in range(n_windows):
        anchor = base_end - i * step
        sp = compute_splits(holdout_months=holdout_months, val_months=val_months,
                            embargo_days=embargo_days, end=anchor)
        out.append((anchor, sp["validation"]))
    return out


def _natural_end(config: dict) -> pd.Timestamp:
    """各 kind 的自然数据末端(多窗口审计的 i=0 锚点)。"""
    kind = config.get("kind", "screener")
    if kind == "crypto_strategy":
        from quantbox.core.models import Market
        from quantbox.data.universe import expand_symbols
        store = DataStore()
        symbols = expand_symbols(config.get("symbols", "top8"), "crypto")
        ends = []
        for sym in symbols:
            df = store.load(Market.CRYPTO, sym, config.get("timeframe", "4h"))
            if df is not None and not df.empty:
                ends.append(df.index[-1])
        if not ends:
            raise RuntimeError("无 crypto 本地数据")
        return min(ends)
    return _index_end()


def _regime_label(bench_ret: "float | None") -> str:
    """按基准区间收益给窗口贴 regime 标签(粗分)。ASCII 标签: 跨 GBK 控制台重定向不乱码,
    便于"没有眼睛的 AI"稳健解析(up=涨/down=跌/chop=震荡)。"""
    if bench_ret is None:
        return "?"
    if bench_ret > 0.05:
        return "up"
    if bench_ret < -0.05:
        return "down"
    return "chop"


def _bench_return_for_window(kind: str, start_date, end_date) -> "float | None":
    """窗口内的基准区间收益: screener/ml=沪深300, crypto=BTC。"""
    try:
        if kind == "crypto_strategy":
            from quantbox.core.models import Market
            df = DataStore().load(Market.CRYPTO, "BTC/USDT", "4h")
            if df is None or df.empty:
                return None
            seg = df[(df.index >= start_date) & (df.index <= end_date)]["close"]
        else:
            idx = ashare.fetch_index_daily("sh000300", bars=1200)
            if idx.empty:
                return None
            seg = idx["close"].loc[start_date:end_date]
        if len(seg) > 1:
            return float(seg.iloc[-1] / seg.iloc[0] - 1)
    except Exception:  # noqa: BLE001 基准取不到不阻断审计
        return None
    return None


def evaluate_multiwindow(config: dict, n_windows: int = 4, seed: int = 42) -> dict:
    """跨多个不重叠历史窗口(不同 regime)评估同一 config, 返回逐窗口 + 聚合稳健性。

    纯诊断(light 模式跑每个窗口): 不消费 holdout, 不写注册表, 不动冠军。objective 决定
    "正结果"口径: ic→primary(IC)>0; risk_adjusted→sharpe>0 且 total_return>0。
    """
    kind = config.get("kind", "screener")
    objective = config.get("objective", "ic")
    base_end = _natural_end(config)
    windows = multiwindow_windows(
        base_end, n_windows,
        holdout_months=config.get("holdout_months", DEFAULT_HOLDOUT_MONTHS),
        val_months=config.get("val_months", DEFAULT_VAL_MONTHS),
        embargo_days=config.get("embargo_days", DEFAULT_EMBARGO_DAYS),
    )

    per_window = []
    for anchor, (vstart, vend) in windows:
        row = {"anchor": str(anchor.date()), "window": [str(vstart.date()), str(vend.date())]}
        try:
            r = evaluate(config, split="validation", seed=seed, end=anchor, light=True)
            bench = r["metrics"].get("benchmark_return")
            if bench is None:
                bench = _bench_return_for_window(kind, vstart, vend)
            row.update({
                "primary": r.get("primary"),
                "sharpe": r["metrics"].get("sharpe"),
                "total_return": r["metrics"].get("total_return"),
                "num_trades": r["metrics"].get("num_trades"),
                "n_samples": r.get("n_samples"),
                "benchmark_return": round(bench, 4) if bench is not None else None,
                "regime": _regime_label(bench),
                "actual_window": r.get("window"),
                # CHK-2: 透传数据不足标记(比笼统 error 更明确: 是已知良性原因而非意外崩溃)
                "insufficient_data": r.get("insufficient_data", False),
            })
        except Exception as exc:  # noqa: BLE001 单窗口数据不足等不阻断整体
            row.update({"error": f"{type(exc).__name__}: {exc}", "primary": None,
                        "sharpe": None, "total_return": None, "regime": "?"})
        per_window.append(row)

    # ---- 聚合: 按 objective 定义"正结果" ----
    def _is_positive(row) -> "bool | None":
        if objective == "risk_adjusted":
            s, t = row.get("sharpe"), row.get("total_return")
            return None if s is None or t is None else (s > 0 and t > 0)
        p = row.get("primary")
        return None if p is None else (p > 0)

    flags = [_is_positive(r) for r in per_window]
    valid = [f for f in flags if f is not None]
    prims = [r["primary"] for r in per_window if r.get("primary") is not None]
    n_pos = sum(1 for f in valid if f)
    pos_rate = round(n_pos / len(valid), 3) if valid else None
    agg = {
        "n_windows": len(per_window),
        "n_evaluated": len(valid),
        "n_positive": n_pos,
        "positive_rate": pos_rate,
        "primary_mean": round(sum(prims) / len(prims), 4) if prims else None,
        "primary_min": round(min(prims), 4) if prims else None,
        "primary_max": round(max(prims), 4) if prims else None,
        "objective": objective,
    }
    # 跨 regime 稳健 = 大多数窗口(>=70%)为正 且 最差窗口不深亏
    worst_ok = True
    if objective == "risk_adjusted":
        worst_ret = min([r["total_return"] for r in per_window if r.get("total_return") is not None] or [0.0])
        worst_ok = worst_ret > -0.20
    robust = bool(pos_rate is not None and pos_rate >= 0.70 and worst_ok)
    agg["cross_regime_robust"] = robust
    return {"config_hash": registry.config_hash(config), "kind": kind,
            "base_end": str(base_end.date()), "aggregate": agg, "windows": per_window}


# ---------------- 晋级判定 ----------------

def _required_lead(base_lead: float, n_trials: int) -> float:
    """多重检验惩罚: 试的想法越多, 胜出要求的边际越高(近似 Deflated 思路)。"""
    if n_trials <= 1:
        return base_lead
    return base_lead * (1.0 + 0.25 * math.log2(n_trials))


_DENSE_MULTIWINDOW_KINDS = frozenset({"ml", "crypto_strategy"})
_PROMOTION_MULTIWINDOWS = 6
_MIN_PROMOTION_WINDOWS_EVALUATED = 4


def _multiwindow_gate_failure(val_result: dict, kind: str) -> str | None:
    """稠密策略的跨 regime 硬门槛；稀疏事件 screener 明确不适用。

    轮18已经证明事件型 screener 的深史窗口会因历史事件稀疏而失真，因此只对
    价量历史稠密的 ML / crypto 强制。报告必须来自至少 6 个请求窗口，且其中至少
    4 个可评；最终仍沿用 evaluate_multiwindow 写死的 70% 正窗口率和最差窗口护栏。
    """
    if kind not in _DENSE_MULTIWINDOW_KINDS:
        return None
    report = val_result.get("multiwindow")
    if not isinstance(report, dict):
        return "缺少多窗口稳健性报告(ML/crypto 不得仅凭单一 validation 进入 holdout)"
    agg = report.get("aggregate") or {}
    requested = int(agg.get("n_windows") or 0)
    evaluated = int(agg.get("n_evaluated") or 0)
    if requested < _PROMOTION_MULTIWINDOWS:
        return f"多窗口请求数不足({requested} < {_PROMOTION_MULTIWINDOWS})"
    if evaluated < _MIN_PROMOTION_WINDOWS_EVALUATED:
        return f"多窗口有效样本不足({evaluated} < {_MIN_PROMOTION_WINDOWS_EVALUATED})"
    if not agg.get("cross_regime_robust"):
        rate = agg.get("positive_rate")
        rate_text = "缺失" if rate is None else f"{float(rate):.0%}"
        return f"跨 regime 不稳健(正窗口率 {rate_text}, 要求至少70%并通过最差窗口护栏)"
    return None


def promote_or_reject(val_result: dict, champion: dict | None, n_trials: int,
                      kind: str = "screener", objective: str = "ic",
                      enforce_multiwindow: bool = True) -> dict:
    """客观、写死的晋级门槛。返回 {"verdict": ..., "reason": ..., "deltas": {...}}。

    verdict:
      reject         —— 未过前视/未领先/稳健性差/成本压力崩 -> 拒绝
      needs_holdout  —— 全部关卡通过，或无冠军候选通过基础门槛；都必须消费 holdout 终审

    两种评估目标(objective), 对应两类改动, 都必须先过前视+成本压力关:
      "ic"(默认, 因子改动): 主指标=事件 RankIC。IC 领先冠军 >= required_lead
          且 ICIR 不显著下降。
      "risk_adjusted"(组合层改动, 如 regime 闸门/仓位分配): 主指标=夏普。三重门槛
          同时满足才算数——(a)夏普领先冠军 >= 阈值(随 n_trials 收紧); (b)最大回撤
          不恶化(容差 2pct); (c)总收益不为降回撤而大幅牺牲(不低于冠军的 70%)。
          这是收紧而非放松裁判: 组合层改动要同时更稳、不更亏、收益不塌才通过。

    多重检验惩罚: 领先幅度随 n_trials 提高(见 _required_lead)。
    """
    la = val_result.get("look_ahead", {})
    if not la.get("passed"):
        return {"verdict": "reject", "reason": "前视自检未通过(look_ahead.passed=False)", "deltas": {}}

    cs = val_result.get("cost_stress", {})
    if cs.get("2x_cost") is not None and cs["2x_cost"] <= 0:
        return {"verdict": "reject",
                "reason": f"2x 成本下收益非正({cs['2x_cost']:+.4f}), 疑似靠低成本/高换手撑收益", "deltas": {}}
    if cs.get("5x_cost") is not None and cs["5x_cost"] < -0.5:
        return {"verdict": "reject", "reason": f"5x 成本下崩溃({cs['5x_cost']:+.4f})", "deltas": {}}

    # 点7: A股因子必须同时证明"有截面信号"和"TopK 能在保守成本后交易"。
    # risk_adjusted/crypto 沿用各自组合门槛, 不套 A股 RankIC 的主动收益规则。
    if objective == "ic" and kind in ("screener", "ml"):
        tradability_failure = _tradability_failure(val_result)
        if tradability_failure:
            return {"verdict": "reject", "reason": f"组合可交易性未通过: {tradability_failure}", "deltas": {}}

    # 点5: 稠密策略在单窗口基础门槛之外，必须有跨 regime 证据。放在昂贵的冠军
    # 对比之前，但允许 qeval run 先以 enforce_multiwindow=False 做便宜预筛，只有
    # 单窗口过关的候选才实际跑 6 窗口，避免明显失败者浪费数十分钟。
    if enforce_multiwindow:
        multiwindow_failure = _multiwindow_gate_failure(val_result, kind)
        if multiwindow_failure:
            return {"verdict": "reject", "reason": f"多窗口硬门槛未通过: {multiwindow_failure}", "deltas": {}}

    if champion is None:
        metrics = val_result.get("metrics") or {}
        if objective == "risk_adjusted":
            sharpe = metrics.get("sharpe")
            total_return = metrics.get("total_return")
            if sharpe is None or total_return is None or sharpe <= 0 or total_return <= 0:
                return {
                    "verdict": "reject",
                    "reason": "无冠军候选的 validation 夏普/收益必须同时为正",
                    "deltas": {},
                }
        else:
            primary = val_result.get("primary")
            if primary is None or primary <= 0:
                return {
                    "verdict": "reject",
                    "reason": "无冠军候选的 validation 主指标必须为正",
                    "deltas": {},
                }
        return {
            "verdict": "needs_holdout",
            "reason": "无现存冠军；候选通过 validation 基础门槛，仍须 holdout 终审",
            "deltas": {},
        }

    champ_m = champion.get("metrics") or {}
    my_m = val_result.get("metrics") or {}

    if objective == "risk_adjusted":
        champ_sharpe = champ_m.get("sharpe") or 0.0
        my_sharpe = my_m.get("sharpe") or 0.0
        champ_dd = champ_m.get("max_drawdown") or 0.0        # 负数, 越接近0越好
        my_dd = my_m.get("max_drawdown") or 0.0
        champ_ret = champ_m.get("total_return") or 0.0
        my_ret = my_m.get("total_return") or 0.0
        sharpe_lead = my_sharpe - champ_sharpe
        req = _required_lead(0.2, n_trials)
        deltas = {"sharpe": round(sharpe_lead, 3), "max_drawdown": round(my_dd - champ_dd, 4),
                  "total_return": round(my_ret - champ_ret, 4), "required_sharpe_lead": round(req, 3)}
        # (a) 夏普领先
        if sharpe_lead < req:
            return {"verdict": "reject",
                    "reason": f"夏普领先 {sharpe_lead:+.2f} < 门槛 {req:.2f}(n_trials={n_trials})",
                    "deltas": deltas}
        # (b) 最大回撤不恶化(容差 2pct)
        if my_dd < champ_dd - 0.02:
            return {"verdict": "reject",
                    "reason": f"最大回撤恶化({my_dd:.2%} < 冠军 {champ_dd:.2%})", "deltas": deltas}
        # (c) 总收益不为降回撤而大幅牺牲(冠军收益为正时不低于其 70%)
        if champ_ret > 0 and my_ret < champ_ret * 0.7:
            return {"verdict": "reject",
                    "reason": f"总收益为降回撤牺牲过多({my_ret:+.2%} < 冠军 {champ_ret:+.2%} 的 70%)",
                    "deltas": deltas}
        return {"verdict": "needs_holdout",
                "reason": f"组合层门槛全过(夏普领先 {sharpe_lead:+.2f}, 回撤不恶化, 收益不塌), 待 holdout 确认",
                "deltas": deltas}

    # objective == "ic"(默认): 因子预测力路径
    champ_primary = (champion.get("primary") or champ_m.get("ic_mean") or 0.0)
    champ_icir = champ_m.get("icir") or 0.0
    my_primary = val_result.get("primary") or 0.0
    my_icir = my_m.get("icir") or 0.0
    lead = my_primary - champ_primary

    # screener/ml 的 primary 都是 Rank IC(同量纲), 用同一基准领先门槛;
    # 其它 kind(如 crypto 的夏普) primary 量纲不同, 保留更高默认。
    base_lead = 0.005 if kind in ("screener", "ml") else 0.2
    req = _required_lead(base_lead, n_trials)
    deltas = {"primary": round(lead, 4), "icir": round(my_icir - champ_icir, 3),
              "required_lead": round(req, 4)}

    if lead < req:
        return {"verdict": "reject",
                "reason": f"validation 主指标领先 {lead:+.4f} < 门槛 {req:.4f}(n_trials={n_trials})",
                "deltas": deltas}
    if champ_icir > 0 and my_icir < champ_icir - 0.05:
        return {"verdict": "reject",
                "reason": f"ICIR 下降({my_icir:.2f} < 冠军 {champ_icir:.2f})", "deltas": deltas}

    return {"verdict": "needs_holdout",
            "reason": f"因子门槛通过(IC 领先 {lead:+.4f} >= {req:.4f}), 待 holdout 确认", "deltas": deltas}


def promotion_verdict_with_multiwindow(
    val_result: dict,
    champion: dict | None,
    n_trials: int,
    config: dict,
    seed: int = 42,
) -> dict:
    """validation 晋级编排：便宜单窗预筛通过后，自动补跑稠密策略多窗口硬门槛。

    函数会把报告钉进 ``val_result['multiwindow']``，随实验一起落盘；不消费
    holdout、不写冠军。screener 因历史事件稀疏直接沿用单窗口+可交易性双门槛。
    """
    kind = config.get("kind", "screener")
    objective = config.get("objective", "ic")
    precheck = promote_or_reject(
        val_result, champion, n_trials, kind=kind, objective=objective,
        enforce_multiwindow=False,
    )
    if precheck.get("verdict") != "needs_holdout" or kind not in _DENSE_MULTIWINDOW_KINDS:
        return precheck
    val_result["multiwindow"] = evaluate_multiwindow(
        config, n_windows=_PROMOTION_MULTIWINDOWS, seed=seed,
    )
    return promote_or_reject(
        val_result, champion, n_trials, kind=kind, objective=objective,
        enforce_multiwindow=True,
    )


def holdout_verdict(holdout_result: dict, val_result: dict, retain_ratio: float = 0.7,
                    objective: str = "ic", kind: str = "screener") -> dict:
    """holdout 最终确认: 主指标不显著衰减(>= validation 的 retain_ratio) 才 promote。

    objective="ic": 主指标=事件 RankIC(primary)。
    objective="risk_adjusted": 主指标=夏普, 且额外要求 holdout 回撤不比 validation 显著恶化。
    """
    if not holdout_result.get("look_ahead", {}).get("passed"):
        return {"verdict": "reject", "reason": "holdout 前视自检未通过"}

    # 点7: holdout 不能只保留 IC；同一份未见数据上的组合层也必须完整过关。
    if objective == "ic" and kind in ("screener", "ml"):
        tradability_failure = _tradability_failure(holdout_result)
        if tradability_failure:
            return {"verdict": "reject", "reason": f"holdout 组合可交易性未通过: {tradability_failure}"}

    if objective == "risk_adjusted":
        hs = (holdout_result.get("metrics") or {}).get("sharpe")
        vs = (val_result.get("metrics") or {}).get("sharpe")
        if hs is None or vs is None:
            return {"verdict": "reject", "reason": "夏普缺失, 无法确认"}
        if vs <= 0:
            return {"verdict": "reject", "reason": f"validation 夏普非正({vs:+.2f})"}
        hd = (holdout_result.get("metrics") or {}).get("max_drawdown") or 0.0
        vd = (val_result.get("metrics") or {}).get("max_drawdown") or 0.0
        ratio = hs / vs
        if hd < vd - 0.05:
            return {"verdict": "reject",
                    "reason": f"holdout 回撤显著恶化({hd:.2%} vs validation {vd:.2%})"}
        if hs > 0 and ratio >= retain_ratio:
            return {"verdict": "promote",
                    "reason": f"holdout 夏普 {hs:+.2f} 保留 validation 的 {ratio:.0%}(>= {retain_ratio:.0%}), 回撤未恶化"}
        return {"verdict": "reject",
                "reason": f"holdout 夏普衰减({hs:+.2f}, 仅 validation 的 {ratio:.0%}), 疑似验证区过拟合"}

    hp = holdout_result.get("primary")
    vp = val_result.get("primary")
    if hp is None or vp is None:
        return {"verdict": "reject", "reason": "主指标缺失, 无法确认"}
    if vp <= 0:
        # validation 主指标非正本不该走到这, 保守拒绝
        return {"verdict": "reject", "reason": f"validation 主指标非正({vp:+.4f})"}
    ratio = hp / vp
    if hp > 0 and ratio >= retain_ratio:
        return {"verdict": "promote",
                "reason": f"holdout 主指标 {hp:+.4f} 保留 validation 的 {ratio:.0%}(>= {retain_ratio:.0%})"}
    return {"verdict": "reject",
            "reason": f"holdout 主指标衰减({hp:+.4f}, 仅 validation 的 {ratio:.0%}), 疑似验证区过拟合"}
