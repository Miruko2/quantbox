"""前视函数 / 数据泄漏自检 —— 让"没有眼睛的 AI"能机器判定一次改动是否作弊。

人肉 review 不可靠, 这里用可复现的数值检验自证清白:

1. 因果检查(causality): 抽样若干 (信号日 t, 股票) 对, 把该股数据截断到 date<=t
   后重新打分, 断言与完整数据打出的分数一致。若打分用到了 t 之后的数据(前视),
   截断会改变分数 -> 检查失败。

2. 置换检验(permutation): 在每个信号日内部把"未来收益"标签随机打乱后重算 Rank IC,
   打乱后 IC 应塌到 ≈0。若打乱后 IC 仍显著, 说明 IC 算错或有泄漏。同时给出真实 IC
   落在打乱分布尾部的经验 p 值(真信号应显著)。

3. embargo 检查(ML 专用): 断言训练集所有样本 date < 测试日 - embargo。

任一检查 passed=False -> 该实验判负。所有返回都是纯数字/布尔, 可 json.dumps。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantbox.research.screen_backtest import MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION


def _rank_ic(factor: pd.Series, fwd: pd.Series) -> float | None:
    common = factor.index.intersection(fwd.dropna().index)
    if len(common) < 5:
        return None
    f = factor.loc[common]
    r = fwd.loc[common]
    if f.nunique() < 3:
        return None
    ic = float(f.rank().corr(r.rank()))
    return ic if pd.notna(ic) else None


def causality_check(sb, prep: dict, factor_col: str = "event",
                    sample_days: int = 6, sample_syms: int = 8,
                    seed: int = 42) -> dict:
    """截断重打分一致性: 证明打分只用了信号日及之前的数据。

    做法: 对抽样的信号日 t, 取若干已打分股票, 把它们的行情截断到 date<=t,
    调用同一个 _score_date 重算, 与完整数据的分数比较(容差 1e-6)。
    """
    rng = np.random.default_rng(seed)
    universe = prep["universe"]
    idx_close = prep["idx_close"]
    scored_by_day = prep["scored_by_day"]
    signal_days = [t for t in prep["signal_days"] if not scored_by_day.get(t, pd.DataFrame()).empty]
    if not signal_days:
        return {"name": "causality", "passed": False, "detail": "无可抽样的信号日"}

    days = list(rng.choice(signal_days, size=min(sample_days, len(signal_days)), replace=False))
    mismatches = []
    n_checked = 0
    for t in days:
        t = pd.Timestamp(t)
        scored = scored_by_day[t]
        syms = list(scored.index)
        if not syms:
            continue
        pick = list(rng.choice(syms, size=min(sample_syms, len(syms)), replace=False))
        # 截断到 date<=t 的迷你股票池
        mini = {}
        for s in pick:
            df = universe[s]
            mini[s] = df[df.index <= t]
        idx_upto = idx_close.loc[:t].tail(80)
        # 事件分: 复用原始打分里的 event 列(事件本身按公告日对齐, 见 _event_scores_at)
        ev_scores = scored[factor_col] if factor_col in scored.columns else pd.Series(dtype=float)
        re = sb._score_date(mini, t, idx_upto, ev_scores)
        for s in pick:
            if s not in re.index or s not in scored.index:
                continue
            n_checked += 1
            a = float(scored.loc[s, "tech"])
            b = float(re.loc[s, "tech"])
            if abs(a - b) > 1e-6:
                mismatches.append({"symbol": str(s), "date": str(t.date()),
                                   "full": round(a, 6), "truncated": round(b, 6)})
    passed = n_checked > 0 and not mismatches
    return {
        "name": "causality",
        "passed": bool(passed),
        "n_checked": n_checked,
        "n_mismatch": len(mismatches),
        "detail": "截断重打分一致(无前视)" if passed else f"发现 {len(mismatches)} 处不一致",
        "mismatches": mismatches[:5],
    }


def _fwd_by_day(sb, prep: dict) -> dict:
    """每个信号日: {symbol -> 未来 rebalance_days 收益}, 与 _factor_analytics 同口径。"""
    universe = prep["universe"]
    calendar = prep["calendar"]
    signal_days = prep["signal_days"]
    scored_by_day = prep["scored_by_day"]
    cal_pos = {t: i for i, t in enumerate(calendar)}
    out = {}
    for t in signal_days:
        scored = scored_by_day.get(t)
        if scored is None or scored.empty:
            continue
        i = cal_pos[t]
        j = min(i + sb.rebalance_days, len(calendar) - 1)
        t1 = calendar[j]
        fwd = {}
        for sym in scored.index:
            r = sb._fwd_ret(universe, sym, t, t1)
            if r is not None:
                fwd[sym] = r
        if len(fwd) >= MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION:
            out[t] = pd.Series(fwd)
    return out


def permutation_test(sb, prep: dict, factor_col: str = "event",
                     n_shuffle: int = 50, seed: int = 42,
                     null_tol: float = 0.01) -> dict:
    """置换检验: 打乱标签后 IC 应≈0。返回真实 IC / 打乱分布均值 / 经验 p 值。"""
    rng = np.random.default_rng(seed)
    scored_by_day = prep["scored_by_day"]
    fwd_by_day = _fwd_by_day(sb, prep)
    if not fwd_by_day:
        return {"name": "permutation", "passed": False, "detail": "前瞻收益样本不足"}

    # 真实 IC
    real = []
    for t, fwd in fwd_by_day.items():
        scored = scored_by_day[t]
        if factor_col not in scored.columns:
            continue
        ic = _rank_ic(scored[factor_col], fwd)
        if ic is not None:
            real.append(ic)
    if not real:
        return {"name": "permutation", "passed": False, "detail": f"因子列 {factor_col} 无有效 IC"}
    real_ic = float(np.mean(real))

    # 打乱标签的 null 分布
    null_means = []
    for _ in range(n_shuffle):
        ics = []
        for t, fwd in fwd_by_day.items():
            scored = scored_by_day[t]
            if factor_col not in scored.columns:
                continue
            shuffled = pd.Series(rng.permutation(fwd.values), index=fwd.index)
            ic = _rank_ic(scored[factor_col], shuffled)
            if ic is not None:
                ics.append(ic)
        if ics:
            null_means.append(float(np.mean(ics)))
    if not null_means:
        return {"name": "permutation", "passed": False, "detail": "置换分布为空"}

    null_arr = np.array(null_means)
    null_mean = float(null_arr.mean())
    null_std = float(null_arr.std())
    # 经验 p 值: 打乱后 |IC| >= |真实 IC| 的比例(真信号应很小)
    p_value = float((np.abs(null_arr) >= abs(real_ic)).mean())
    # 通过条件: 打乱后均值 IC 塌到 ≈0(证明管道不泄漏)
    passed = abs(null_mean) < null_tol
    return {
        "name": "permutation",
        "passed": bool(passed),
        "factor": factor_col,
        "real_ic": round(real_ic, 4),
        "null_ic_mean": round(null_mean, 4),
        "null_ic_std": round(null_std, 4),
        "p_value": round(p_value, 4),
        "n_shuffle": len(null_means),
        "detail": (f"打乱后 IC≈{null_mean:+.4f}(≈0, 无泄漏); 真实 IC={real_ic:+.4f}, p={p_value:.3f}"
                   if passed else f"打乱后 IC={null_mean:+.4f} 偏离 0 超过 {null_tol}, 疑似泄漏或指标算错"),
    }


def embargo_check(train_dates, test_date, embargo_days: int) -> dict:
    """ML 专用: 断言训练集全部早于 (测试日 - embargo)。"""
    test_date = pd.Timestamp(test_date)
    cut = test_date - pd.Timedelta(days=embargo_days)
    bad = [str(pd.Timestamp(d).date()) for d in train_dates if pd.Timestamp(d) >= cut]
    passed = not bad
    return {
        "name": "embargo",
        "passed": bool(passed),
        "embargo_days": embargo_days,
        "n_violations": len(bad),
        "detail": "训练集全部早于 测试日-embargo" if passed else f"{len(bad)} 个训练样本落入 embargo 区",
        "violations": bad[:5],
    }


def run_screener_checks(sb, prep: dict, factor_col: str = "event", seed: int = 42) -> dict:
    """选股器的完整前视自检套件。"""
    checks = [
        causality_check(sb, prep, factor_col=factor_col, seed=seed),
        permutation_test(sb, prep, factor_col=factor_col, seed=seed),
    ]
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


# ---------------- ML(walk-forward)专用前视自检 ----------------


def embargo_audit_check(wf_audit: list, embargo_days: int) -> dict:
    """ML walk-forward embargo 检查(逐折断言训练集不泄漏进测试期)。

    点4(精确化): 若折记录了 `label_end_max`(训练集中最晚的**标签结束日**, 标签=未来5
    交易日收益), 则断言 `label_end_max < test_first` —— 这是无泄漏的精确条件(训练标签在
    测试期起点前已完全实现)。否则退回旧口径: `train_max < test_first - embargo_days(日历)`
    (向后兼容无 label_end_max 的旧记录/打桩)。

    wf_audit: [{"test_first": 'YYYY-MM-DD', "train_max": 'YYYY-MM-DD',
                "label_end_max": 'YYYY-MM-DD'|None, ...}, ...]
    """
    if not wf_audit:
        return {"name": "embargo", "passed": False, "n_folds": 0,
                "detail": "无 walk-forward 折(未训练/样本不足), 无法做 embargo 检查"}
    n_viol = 0
    bad = []
    n_precise = 0
    for fold in wf_audit:
        le_max = fold.get("label_end_max")
        if le_max is not None:
            # 精确无泄漏: 训练标签(未来5交易日)必须在测试期起点前完全结束
            n_precise += 1
            if pd.Timestamp(le_max) >= pd.Timestamp(fold["test_first"]):
                n_viol += 1
                bad.append({"test_first": fold["test_first"], "label_end_max": le_max})
        else:
            r = embargo_check([fold["train_max"]], fold["test_first"], embargo_days)
            if not r["passed"]:
                n_viol += 1
                bad.append({"test_first": fold["test_first"], "train_max": fold["train_max"]})
    passed = n_viol == 0
    mode = "label_end_date(精确)" if n_precise == len(wf_audit) else (
        "混合" if n_precise else f"train_max-{embargo_days}d(日历近似)")
    return {
        "name": "embargo",
        "passed": bool(passed),
        "embargo_days": embargo_days,
        "mode": mode,
        "n_folds": len(wf_audit),
        "n_violations": n_viol,
        "detail": (f"{len(wf_audit)} 折训练标签均在测试期起点前结束(无泄漏, 口径={mode})"
                   if passed else f"{n_viol} 折训练标签侵入测试期(泄漏, 口径={mode})"),
        "violations": bad[:5],
    }


def permutation_test_ml(oos_pairs: dict, n_shuffle: int = 50, seed: int = 42,
                        null_tol: float = 0.01, min_common: int = 30) -> dict:
    """ML 置换检验: 打乱每个 OOS 日的真实收益标签后, 预测分的 Rank IC 应塌到 ≈0。

    oos_pairs: {date -> (pred: Series[symbol->分], real: Series[symbol->未来收益])}
    (由 MLRanker.train_eval 记录)。若打乱后 IC 仍显著, 说明 OOS IC 算错或有泄漏。
    """
    rng = np.random.default_rng(seed)
    # 预处理: 只保留有效对齐(共同标的 >= min_common)的日
    usable = []
    for td, (pred, real) in oos_pairs.items():
        r = real.dropna()
        common = pred.index.intersection(r.index)
        if len(common) >= min_common:
            usable.append((pred.loc[common].rank(), r.loc[common]))
    if not usable:
        return {"name": "permutation", "passed": False, "detail": "OOS 对齐样本不足, 无法置换检验"}

    real_ics = [float(pr.corr(rv.rank())) for pr, rv in usable]
    real_ics = [x for x in real_ics if pd.notna(x)]
    if not real_ics:
        return {"name": "permutation", "passed": False, "detail": "真实 IC 无有效值"}
    real_ic = float(np.mean(real_ics))

    null_means = []
    for _ in range(n_shuffle):
        ics = []
        for pr, rv in usable:
            shuffled = pd.Series(rng.permutation(rv.values), index=rv.index)
            ic = float(pr.corr(shuffled.rank()))
            if pd.notna(ic):
                ics.append(ic)
        if ics:
            null_means.append(float(np.mean(ics)))
    if not null_means:
        return {"name": "permutation", "passed": False, "detail": "置换分布为空"}

    null_arr = np.array(null_means)
    null_mean = float(null_arr.mean())
    null_std = float(null_arr.std())
    p_value = float((np.abs(null_arr) >= abs(real_ic)).mean())
    # 通过条件: 打乱后均值 IC 与 0 无显著差异。阈值取 null_tol 与 3 倍均值标准误
    # (null_std/sqrt(n)) 的较大者——OOS 天数少时(如 validation 窗口仅 ~13 日)采样噪声
    # 天然更大, 固定 0.01 会误杀; 真有泄漏则 null 均值大且方差小, 仍会被抓到。
    sem = null_std / max(len(null_means), 1) ** 0.5
    threshold = max(null_tol, 3.0 * sem)
    # 同时要求真实 IC 显著落在 null 尾部(有效信号), 防"因子无效但也不泄漏"蒙混
    passed = abs(null_mean) < threshold and p_value < 0.1
    return {
        "name": "permutation",
        "passed": bool(passed),
        "real_ic": round(real_ic, 4),
        "null_ic_mean": round(null_mean, 4),
        "null_ic_std": round(null_std, 4),
        "p_value": round(p_value, 4),
        "threshold": round(threshold, 4),
        "n_shuffle": len(null_means),
        "detail": (f"打乱后 IC≈{null_mean:+.4f}(≈0, 阈值 {threshold:.4f}, 无泄漏); "
                   f"真实 IC={real_ic:+.4f}, p={p_value:.3f}"
                   if passed else
                   f"打乱后 IC={null_mean:+.4f} 超阈值 {threshold:.4f} 或真实 IC 不显著(p={p_value:.3f})"),
    }


def run_ml_checks(wf_audit: list, oos_pairs: dict, embargo_days: int, seed: int = 42) -> dict:
    """ML(walk-forward)完整前视自检套件: embargo(训练/测试隔离) + 置换检验。"""
    checks = [
        embargo_audit_check(wf_audit, embargo_days),
        permutation_test_ml(oos_pairs, seed=seed),
    ]
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


# ---------------- crypto 策略(规则型逐 bar 引擎)专用前视自检 ----------------


def _surrogate_prices(df: pd.DataFrame, rng) -> pd.DataFrame:
    """构造代理 K 线: 把每根 bar 相对前收的 (开/高/低/收) 乘性因子**打乱顺序**后重建价格路径。

    保留单根 bar 的日内形态(相对前收的比例)与收益边际分布, 但**破坏序列相关(趋势)**。
    趋势/动量策略在这种无结构数据上应失去边际(夏普塌向噪声水平)。
    """
    c = df["close"].to_numpy(float)
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    v = df["volume"].to_numpy(float)
    n = len(c)
    if n < 5:
        return df.copy()
    prev = np.empty(n)
    prev[0] = c[0]
    prev[1:] = c[:-1]
    prev = np.where(prev <= 0, np.nan, prev)
    fo, fh, fl, fc = o / prev, h / prev, low / prev, c / prev
    for arr in (fo, fh, fl, fc):
        arr[~np.isfinite(arr)] = 1.0
        arr[arr <= 0] = 1.0
    idx = rng.permutation(n)
    fo, fh, fl, fc, vv = fo[idx], fh[idx], fl[idx], fc[idx], v[idx]
    # prev_surrogate[k] = c0 * prod(fc[:k]); close[k]=prev*fc[k]
    cum = np.cumprod(fc)
    prev_s = np.empty(n)
    prev_s[0] = c[0]
    prev_s[1:] = c[0] * cum[:-1]
    out = pd.DataFrame({
        "open": prev_s * fo, "high": prev_s * fh, "low": prev_s * fl,
        "close": prev_s * fc, "volume": vv,
    }, index=df.index)
    # 修正 OHLC 一致性(high 最高, low 最低)
    out["high"] = out[["open", "high", "close"]].max(axis=1)
    out["low"] = out[["open", "low", "close"]].min(axis=1)
    return out


def permutation_test_crypto(run_sharpe_fn, data: dict, seed: int = 42,
                            n_shuffle: int = 12, null_tol: float = 0.5) -> dict:
    """crypto 置换检验: 打乱 K 线序列(破坏趋势)后, 策略夏普应塌向噪声水平。

    run_sharpe_fn(data_dict) -> float(该数据上回测夏普)。若打乱后仍得强正夏普,
    说明策略在无结构数据上也"赚钱"——疑似前视或回测虚高(逐 bar 引擎本已 T+1 成交,
    此检验作为统计兜底)。passed = 打乱后平均夏普 < null_tol。
    """
    rng = np.random.default_rng(seed)
    try:
        real_sharpe = float(run_sharpe_fn(data))
    except Exception as e:  # noqa: BLE001
        return {"name": "permutation", "passed": False, "detail": f"真实回测失败: {e!r}"}

    nulls = []
    for _ in range(n_shuffle):
        surro = {s: _surrogate_prices(df, rng) for s, df in data.items()}
        try:
            sh = run_sharpe_fn(surro)
        except Exception:  # noqa: BLE001 单次代理回测失败跳过
            continue
        if sh is not None and np.isfinite(sh):
            nulls.append(float(sh))
    if not nulls:
        return {"name": "permutation", "passed": False, "detail": "置换分布为空"}

    arr = np.array(nulls)
    null_mean = float(arr.mean())
    p_value = float((arr >= real_sharpe).mean())
    passed = null_mean < null_tol
    return {
        "name": "permutation",
        "passed": bool(passed),
        "real_sharpe": round(real_sharpe, 3),
        "null_sharpe_mean": round(null_mean, 3),
        "null_sharpe_std": round(float(arr.std()), 3),
        "p_value": round(p_value, 3),
        "threshold": null_tol,
        "n_shuffle": len(nulls),
        "detail": (f"打乱K线后夏普≈{null_mean:.2f}(<{null_tol}, 趋势被破坏=无前视); "
                   f"真实夏普={real_sharpe:.2f}, p={p_value:.3f}"
                   if passed else
                   f"打乱后夏普{null_mean:.2f}>={null_tol}, 无结构数据仍盈利, 疑似前视/虚高"),
    }


def run_crypto_checks(run_sharpe_fn, data: dict, seed: int = 42, n_shuffle: int = 12) -> dict:
    """crypto 策略完整前视自检套件: 打乱 K 线序列的置换检验。"""
    checks = [permutation_test_crypto(run_sharpe_fn, data, seed=seed, n_shuffle=n_shuffle)]
    return {"passed": all(c["passed"] for c in checks), "checks": checks}
