"""波段信号库（1h crypto 单资产适配）。

来源公式来自 references 调研，适配到 1h crypto 单资产时序：
- 原日度 lookback 按 24x 放大（crypto 24/7）。
- 无截面（单资产），cs_rank 退化为时序 z-score 或分位数（在 fit 段冻结）。
- 所有信号在 fit 段冻结阈值后，OOS 段仅产出 side（+1/-1/0），不在 OOS 调参。

每个信号函数签名统一：
    compute(ohlcv: DataFrame, **frozen_params) -> pd.Series (side: +1/-1/0 per bar)
fit 段冻结参数的提取函数：
    freeze_params(fit: DataFrame) -> dict
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 辅助算子（1h 适配）
# ---------------------------------------------------------------------------


def _delta(series: pd.Series, n: int) -> pd.Series:
    return series.diff(n)


def _ts_min(series: pd.Series, n: int) -> pd.Series:
    return series.rolling(n, min_periods=max(n // 4, 1)).min()


def _ts_max(series: pd.Series, n: int) -> pd.Series:
    return series.rolling(n, min_periods=max(n // 4, 1)).max()


def _ts_argmax(series: pd.Series, n: int) -> pd.Series:
    """窗口内最大值的相对位置（0..n-1，最早最大返回 0）。"""
    def _argmax_window(x):
        if len(x) == 0:
            return np.nan
        return float(np.argmax(x.values))  # first occurrence on ties
    return series.rolling(n, min_periods=max(n // 4, 1)).apply(_argmax_window, raw=False)


def _rolling_mean(series: pd.Series, n: int) -> pd.Series:
    return series.rolling(n, min_periods=max(n // 4, 1)).mean()


def _rolling_std(series: pd.Series, n: int) -> pd.Series:
    return series.rolling(n, min_periods=max(n // 4, 1)).std(ddof=1)


def _ewma(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=max(span // 4, 1)).mean()


def _time_zscore(series: pd.Series, n: int) -> pd.Series:
    """时序 z-score（替代截面 cs_rank，单资产用滚动窗口）。"""
    m = series.rolling(n, min_periods=max(n // 4, 1)).mean()
    s = series.rolling(n, min_periods=max(n // 4, 1)).std(ddof=1)
    return (series - m) / s.replace(0.0, np.nan)


# ---------------------------------------------------------------------------
# 方向① 趋势确认动量（alpha009 适配）
# ---------------------------------------------------------------------------


def trend_momentum_freeze_params(fit: pd.DataFrame, *, lookback_bars: int = 120) -> dict:
    """fit 段冻结：lookback 用 5d*24=120h（alpha009 的 5 日）。
    alpha009 不需分位数阈值（输出直接是 side），但为一致性记录 lookback。
    额外冻结趋势斜率 z-score 阈值（强趋势才入场，过滤混势噪声）。
    """
    close = fit["close"].astype(float)
    # 趋势斜率 = lookback 窗口收益率
    slope = close.pct_change(lookback_bars)
    z = _time_zscore(slope, lookback_bars * 2)
    z_pos = z.dropna()
    return {
        "lookback_bars": int(lookback_bars),
        "slope_z_q80": float(z_pos.quantile(0.80)) if len(z_pos) else 0.5,
        "slope_z_q20": float(z_pos.quantile(0.20)) if len(z_pos) else -0.5,
    }


def trend_momentum_signal(
    ohlcv: pd.DataFrame, *,
    lookback_bars: int = 120, slope_z_q80: float = 0.5, slope_z_q20: float = -0.5,
) -> pd.Series:
    """alpha009 适配 1h crypto + 强趋势过滤。

    原日度公式（趋势确认）：
      d1 = delta(close, 1)
      if ts_min(d1, 5) > 0:  d1           # 一致上行 -> 跟
      elif ts_max(d1, 5) < 0: d1          # 一致下行 -> 跟
      else: -d1                            # 混势 -> 反转
    适配：5日 -> lookback_bars(默认120h)；额外要求趋势斜率 z-score 强（>|q80|）才入场。
    混势反转分支在 crypto 1h 噪声过大，这里改为只在强趋势确认时跟踪（不做混势反转，
    避免高换手和频繁止损）。输出 side=sign(value)，无强趋势时 side=0。
    """
    close = ohlcv["close"].astype(float)
    d1 = _delta(close, 1)
    n = max(int(lookback_bars // 24), 2)  # 原是 5 日，1h 用 lookback/24 近似日数；保守下界 2
    ts_min_d1 = _ts_min(d1, n)
    ts_max_d1 = _ts_max(d1, n)
    # 趋势斜率 z-score
    slope = close.pct_change(lookback_bars)
    slope_z = _time_zscore(slope, lookback_bars * 2)
    # 一致上行 + 强上行斜率 -> 做多
    cond_up = (ts_min_d1 > 0) & (slope_z > slope_z_q80)
    cond_dn = (ts_max_d1 < 0) & (slope_z < slope_z_q20)
    side = pd.Series(0, index=close.index, dtype=int)
    side = side.where(~cond_up, 1)
    side = side.where(~cond_dn, -1)
    return side.astype(int)


# ---------------------------------------------------------------------------
# 方向② 波动率收缩 + 量能突破（bb_width squeeze + vol_breakout）
# ---------------------------------------------------------------------------


def vol_squeeze_breakout_freeze_params(
    fit: pd.DataFrame, *, bb_window: int = 480, vol_fast: int = 120, vol_slow: int = 480
) -> dict:
    """fit 段冻结：bb_width 分位数阈值 + vol_breakout 分位数阈值。
    bb_window=480(20d*24), vol_fast=120(5d*24), vol_slow=480(20d*24)。
    信号：bb_width 处于 fit 段 q20 以下（收缩）+ vol_breakout 突破 fit 段 q80 -> 方向=最近动量。
    """
    close = fit["close"].astype(float)
    vol = fit["volume"].astype(float)
    ma = _rolling_mean(close, bb_window)
    sd = _rolling_std(close, bb_window)
    bb_w = (sd / ma.replace(0.0, np.nan)).dropna()
    v_fast = _rolling_mean(vol, vol_fast)
    v_slow = _rolling_mean(vol, vol_slow)
    vb = (v_fast / v_slow.replace(0.0, np.nan)).dropna()
    return {
        "bb_window": int(bb_window),
        "vol_fast": int(vol_fast),
        "vol_slow": int(vol_slow),
        "bb_width_q20": float(bb_w.quantile(0.20)) if len(bb_w) else 0.0,
        "vol_breakout_q80": float(vb.quantile(0.80)) if len(vb) else 1.0,
        "momentum_lookback": int(vol_fast),  # 突破方向用近期动量
    }


def vol_squeeze_breakout_signal(
    ohlcv: pd.DataFrame, *,
    bb_window: int = 480, vol_fast: int = 120, vol_slow: int = 480,
    bb_width_q20: float = 0.0, vol_breakout_q80: float = 1.0,
    momentum_lookback: int = 120,
) -> pd.Series:
    """bb_width 收缩 + vol_breakout 突破 -> 沿近期动量方向入场。

    bb_width < q20 表示波动率收缩（挤压），vol_breakout > q80 表示量能突破，
    两者同时满足时按近期 close 动量方向入场（涨做多/跌做空）。
    单独的收缩或单独的量能都不入场（双重确认过滤假信号）。
    """
    close = ohlcv["close"].astype(float)
    vol = ohlcv["volume"].astype(float)
    ma = _rolling_mean(close, bb_window)
    sd = _rolling_std(close, bb_window)
    bb_w = sd / ma.replace(0.0, np.nan)
    v_fast = _rolling_mean(vol, vol_fast)
    v_slow = _rolling_mean(vol, vol_slow)
    vb = v_fast / v_slow.replace(0.0, np.nan)
    mom = close.pct_change(momentum_lookback)
    squeeze = bb_w < bb_width_q20
    breakout = vb > vol_breakout_q80
    trigger = squeeze & breakout
    side = np.sign(mom).fillna(0.0)
    side = side.where(trigger, 0)
    return side.astype(int)


# ---------------------------------------------------------------------------
# 方向③ 动量加速度 + 峰值新鲜度（mom_accel + argmax_recent）
# ---------------------------------------------------------------------------


def mom_accel_peak_freeze_params(
    fit: pd.DataFrame, *, short_p: int = 1512, long_p: int = 3024, peak_window: int = 480
) -> dict:
    """fit 段冻结：mom_accel z-score 阈值 + argmax_recent 阈值。
    short_p=1512(63d*24), long_p=3024(126d*24), peak_window=480(20d*24)。
    信号：mom_accel z-score > q80（加速）+ argmax_recent 接近窗口末端（峰值新鲜）-> 沿动量方向。
    """
    close = fit["close"].astype(float)
    mom_s = close.pct_change(short_p)
    mom_l = close.pct_change(long_p)
    accel = (mom_s - mom_l).dropna()
    z = _time_zscore(accel, peak_window).dropna()
    argmax = _ts_argmax(close, peak_window).dropna()
    # argmax 接近窗口末端 = 新鲜（argmax/peak_window > 0.7）
    freshness = argmax / peak_window
    return {
        "short_p": int(short_p), "long_p": int(long_p), "peak_window": int(peak_window),
        "mom_accel_z_q80": float(z.quantile(0.80)) if len(z) else 0.0,
        "freshness_threshold": 0.7,  # argmax 在窗口后 30%
    }


def mom_accel_peak_signal(
    ohlcv: pd.DataFrame, *,
    short_p: int = 1512, long_p: int = 3024, peak_window: int = 480,
    mom_accel_z_q80: float = 0.0, freshness_threshold: float = 0.7,
) -> pd.Series:
    """mom_accel 加速 + argmax 峰值新鲜 -> 沿动量方向入场。

    mom_accel = pct_change(short) - pct_change(long)，z-score > q80 表示近期动量加速。
    argmax(close, peak_window)/peak_window > freshness 表示峰值在窗口末端（趋势仍新鲜）。
    两者同时满足时按 short 动量方向入场。
    """
    close = ohlcv["close"].astype(float)
    mom_s = close.pct_change(short_p)
    mom_l = close.pct_change(long_p)
    accel = mom_s - mom_l
    z = _time_zscore(accel, peak_window)
    argmax = _ts_argmax(close, peak_window)
    freshness = argmax / peak_window
    accel_ok = z > mom_accel_z_q80
    fresh_ok = freshness > freshness_threshold
    trigger = accel_ok & fresh_ok
    side = np.sign(mom_s).fillna(0.0)
    side = side.where(trigger, 0)
    return side.astype(int)


# ---------------------------------------------------------------------------
# 方向④ funding/basis 高频反转（2-3 天持有 + 高杠杆）
# ---------------------------------------------------------------------------


def funding_reversal_freeze_params(
    fit: pd.DataFrame, funding: pd.DataFrame, *, lookback: int = 2160
) -> dict:
    """fit 段冻结：funding rate q10/q90 分位数阈值。
    lookback=2160(90d*24) 仅用于文档记录（fit 段算分位数的窗口参考），不传给信号。
    与 REF-6C 区别：本家族是 bar 驱动 2-3 天持有 + 杠杆放大，非结算区间驱动。
    """
    rates = funding["rate"].astype(float).dropna()
    return {
        "funding_q10": float(rates.quantile(0.10)) if len(rates) else -0.001,
        "funding_q90": float(rates.quantile(0.90)) if len(rates) else 0.001,
    }


def funding_reversal_signal(
    ohlcv: pd.DataFrame, funding: pd.DataFrame, *,
    funding_q10: float, funding_q90: float,
) -> pd.Series:
    """funding 极端反转：funding<=q10 做多（空头拥挤反转），>=q90 做空（多头拥挤反转）。

    bar 驱动：每 bar 取最近已知 funding（无前视），极端时入场。
    与 REF-6C 的区别：bar 级触发 + 2-3 天持有 + 杠杆成本模型（非结算区间）。
    """
    close_idx = ohlcv.index
    # 对每 bar，取 funding.index <= bar_ts 的最近一个（forward-fill，无前视）
    rates_ff = funding["rate"].reindex(close_idx, method="ffill")
    side = pd.Series(0, index=close_idx, dtype=int)
    side = side.where(~(rates_ff <= funding_q10), 1)   # funding 极低 -> 做多
    side = side.where(~(rates_ff >= funding_q90), -1)  # funding 极高 -> 做空
    return side.astype(int)


# ---------------------------------------------------------------------------
# 方向⑤+ RSI 背离（额外尝试，非 references）
# ---------------------------------------------------------------------------


def rsi_divergence_freeze_params(
    fit: pd.DataFrame, *, rsi_window: int = 336, lookback: int = 2160
) -> dict:
    """fit 段冻结：RSI 超买/超卖阈值 + 价格新高/新低回看。
    rsi_window=336(14d*24), lookback=2160(90d*24)。
    信号：价格创 lookback 新高但 RSI 未创新高（顶背离）-> 做空；
          价格创 lookback 新低但 RSI 未创新低（底背离）-> 做多。
    """
    close = fit["close"].astype(float)
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(span=rsi_window, adjust=False).mean()
    avg_loss = loss.ewm(span=rsi_window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return {
        "rsi_window": int(rsi_window), "lookback": int(lookback),
        "rsi_overbought": 70.0, "rsi_oversold": 30.0,
    }


def rsi_divergence_signal(
    ohlcv: pd.DataFrame, *,
    rsi_window: int = 336, lookback: int = 2160,
    rsi_overbought: float = 70.0, rsi_oversold: float = 30.0,
) -> pd.Series:
    """RSI 背离：价格新高/新低 + RSI 反向。

    顶背离：close 创 lookback 新高 AND RSI < rsi_overbought（未同步新高）-> 做空。
    底背离：close 创 lookback 新低 AND RSI > rsi_oversold（未同步新低）-> 做多。
    """
    close = ohlcv["close"].astype(float)
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(span=rsi_window, adjust=False).mean()
    avg_loss = loss.ewm(span=rsi_window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rolling_max = close.rolling(lookback, min_periods=max(lookback // 4, 1)).max()
    rolling_min = close.rolling(lookback, min_periods=max(lookback // 4, 1)).min()
    is_new_high = close >= rolling_max
    is_new_low = close <= rolling_min
    side = pd.Series(0, index=close.index, dtype=int)
    # 顶背离
    bear_div = is_new_high & (rsi < rsi_overbought)
    # 底背离
    bull_div = is_new_low & (rsi > rsi_oversold)
    side = side.where(~bull_div, 1)
    side = side.where(~bear_div, -1)
    return side.astype(int)


# ---------------------------------------------------------------------------
# 方向⑥ 突破回踩（额外尝试，非 references）
# ---------------------------------------------------------------------------


def breakout_pullback_freeze_params(
    fit: pd.DataFrame, *, breakout_window: int = 720, ma_window: int = 480
) -> dict:
    """fit 段冻结：突破回看窗口 + 回踩 MA。
    breakout_window=720(30d*24), ma_window=480(20d*24)。
    信号：close 创 breakout_window 新高后回踩 MA(ma_window) 不破 -> 做多；
          创新低后反弹至 MA 不破 -> 做空。
    """
    return {
        "breakout_window": int(breakout_window),
        "ma_window": int(ma_window),
    }


def breakout_pullback_signal(
    ohlcv: pd.DataFrame, *, breakout_window: int = 720, ma_window: int = 480
) -> pd.Series:
    """突破回踩：创新高/新低后回踩均线确认。

    近期（breakout_window/2 内）曾创 breakout_window 新高，
    且当前 close 回踩至 MA(ma_window) 附近（±0.5% 内）且仍高于 MA -> 做多。
    对称做空。
    """
    close = ohlcv["close"].astype(float)
    rolling_max = close.rolling(breakout_window, min_periods=max(breakout_window // 4, 1)).max()
    rolling_min = close.rolling(breakout_window, min_periods=max(breakout_window // 4, 1)).min()
    ma = _rolling_mean(close, ma_window)
    # 近期是否曾创区间新高（用滚动 max 的 shift）
    recent_high = rolling_max.rolling(breakout_window // 2, min_periods=1).max().shift(1)
    recent_low = rolling_min.rolling(breakout_window // 2, min_periods=1).min().shift(1)
    had_breakout_up = (recent_high >= rolling_max.shift(breakout_window // 2)).fillna(False)
    had_breakout_dn = (recent_low <= rolling_min.shift(breakout_window // 2)).fillna(False)
    # 回踩 MA 附近（close 在 MA ±0.5%）
    near_ma = (close - ma).abs() / ma.replace(0.0, np.nan) <= 0.005
    above_ma = close > ma
    below_ma = close < ma
    bull = had_breakout_up & near_ma & above_ma
    bear = had_breakout_dn & near_ma & below_ma
    side = pd.Series(0, index=close.index, dtype=int)
    side = side.where(~bull, 1)
    side = side.where(~bear, -1)
    return side.astype(int)


# ---------------------------------------------------------------------------
# 方向⑦ 均值回归波段（新尝试：针对 crypto 突破回调的失败模式）
# ---------------------------------------------------------------------------


def mean_reversion_swing_freeze_params(
    fit: pd.DataFrame, *, z_window: int = 720, rsi_window: int = 336
) -> dict:
    """fit 段冻结：价格 z-score 极值阈值 + RSI 极值阈值。
    z_window=720(30d*24), rsi_window=336(14d*24)。
    信号：价格 z-score < q10 且 RSI < q10（超卖）-> 做多；
          价格 z-score > q90 且 RSI > q90（超买）-> 做空。
    双重确认避免单维假信号。
    """
    close = fit["close"].astype(float)
    z = _time_zscore(close, z_window)
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(span=rsi_window, adjust=False).mean()
    avg_loss = loss.ewm(span=rsi_window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    z_clean = z.dropna()
    rsi_clean = rsi.dropna()
    return {
        "z_window": int(z_window),
        "rsi_window": int(rsi_window),
        "price_z_q10": float(z_clean.quantile(0.10)) if len(z_clean) else -1.5,
        "price_z_q90": float(z_clean.quantile(0.90)) if len(z_clean) else 1.5,
        "rsi_oversold": float(rsi_clean.quantile(0.10)) if len(rsi_clean) else 25.0,
        "rsi_overbought": float(rsi_clean.quantile(0.90)) if len(rsi_clean) else 75.0,
    }


def mean_reversion_swing_signal(
    ohlcv: pd.DataFrame, *,
    z_window: int = 720, rsi_window: int = 336,
    price_z_q10: float = -1.5, price_z_q90: float = 1.5,
    rsi_oversold: float = 25.0, rsi_overbought: float = 75.0,
) -> pd.Series:
    """均值回归波段：价格 z-score 极值 + RSI 极值双重确认反转。

    crypto 突破常回调（趋势跟踪证伪），本信号反向：超卖（价格 z<q10 且 RSI<q10）
    做多博反弹，超买（z>q90 且 RSI>q90）做空博回落。
    双重确认过滤单维假信号，2-3 天持有捕捉回归波段。
    """
    close = ohlcv["close"].astype(float)
    z = _time_zscore(close, z_window)
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(span=rsi_window, adjust=False).mean()
    avg_loss = loss.ewm(span=rsi_window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    oversold = (z < price_z_q10) & (rsi < rsi_oversold)
    overbought = (z > price_z_q90) & (rsi > rsi_overbought)
    side = pd.Series(0, index=close.index, dtype=int)
    side = side.where(~oversold, 1)
    side = side.where(~overbought, -1)
    return side.astype(int)


# ---------------------------------------------------------------------------
# 方向⑧ 多周期动量对齐（新尝试：更稳健的趋势确认）
# ---------------------------------------------------------------------------


def multi_tf_momentum_freeze_params(
    fit: pd.DataFrame, *, short_p: int = 168, mid_p: int = 720, long_p: int = 2160
) -> dict:
    """fit 段冻结：三周期动量对齐阈值。
    short_p=168(7d*24), mid_p=720(30d*24), long_p=2160(90d*24)。
    信号：短/中/长三周期动量同向且各超过 fit 段 q70 强度 -> 入场沿同向。
    比 alpha009 单窗口更稳健（三重确认减少假趋势）。
    """
    close = fit["close"].astype(float)
    m_s = close.pct_change(short_p)
    m_m = close.pct_change(mid_p)
    m_l = close.pct_change(long_p)
    # 各自的 q70 强度（正向）和 q30 强度（负向）
    return {
        "short_p": int(short_p), "mid_p": int(mid_p), "long_p": int(long_p),
        "short_up_thr": float(m_s.quantile(0.70)) if len(m_s.dropna()) else 0.01,
        "short_dn_thr": float(m_s.quantile(0.30)) if len(m_s.dropna()) else -0.01,
        "mid_up_thr": float(m_m.quantile(0.70)) if len(m_m.dropna()) else 0.02,
        "mid_dn_thr": float(m_m.quantile(0.30)) if len(m_m.dropna()) else -0.02,
        "long_up_thr": float(m_l.quantile(0.70)) if len(m_l.dropna()) else 0.05,
        "long_dn_thr": float(m_l.quantile(0.30)) if len(m_l.dropna()) else -0.05,
    }


def multi_tf_momentum_signal(
    ohlcv: pd.DataFrame, *,
    short_p: int = 168, mid_p: int = 720, long_p: int = 2160,
    short_up_thr: float = 0.01, short_dn_thr: float = -0.01,
    mid_up_thr: float = 0.02, mid_dn_thr: float = -0.02,
    long_up_thr: float = 0.05, long_dn_thr: float = -0.05,
) -> pd.Series:
    """多周期动量对齐：短/中/长三周期动量同向且强 -> 入场。

    三周期全部 > 各自 q70 上行阈值 -> 做多；全部 < q30 下行阈值 -> 做空。
    比 alpha009 单窗口更稳健（三重确认减少假趋势），仍捕捉 2-3 天波段。
    """
    close = ohlcv["close"].astype(float)
    m_s = close.pct_change(short_p)
    m_m = close.pct_change(mid_p)
    m_l = close.pct_change(long_p)
    all_up = (m_s > short_up_thr) & (m_m > mid_up_thr) & (m_l > long_up_thr)
    all_dn = (m_s < short_dn_thr) & (m_m < mid_dn_thr) & (m_l < long_dn_thr)
    side = pd.Series(0, index=close.index, dtype=int)
    side = side.where(~all_up, 1)
    side = side.where(~all_dn, -1)
    return side.astype(int)


# ---------------------------------------------------------------------------
# 方向⑨ 成交量异常 + 价格反转（新尝试：量价背离反转）
# ---------------------------------------------------------------------------


def vol_anomaly_reversal_freeze_params(
    fit: pd.DataFrame, *, vol_window: int = 720, z_window: int = 720
) -> dict:
    """fit 段冻结：成交量异常倍数阈值 + 价格 z-score 阈值。
    vol_window=720(30d*24), z_window=720(30d*24)。
    信号：成交量 > q90（异常放量）+ 价格 z-score 极值（q10/q90）-> 反向入场。
    量价背离：放量上涨到极值->做空（派发），放量下跌到极值->做多（吸筹）。
    """
    close = fit["close"].astype(float)
    vol = fit["volume"].astype(float)
    vol_ma = _rolling_mean(vol, vol_window)
    vol_ratio = vol / vol_ma.replace(0.0, np.nan)
    z = _time_zscore(close, z_window)
    vr_clean = vol_ratio.dropna()
    z_clean = z.dropna()
    return {
        "vol_window": int(vol_window),
        "z_window": int(z_window),
        "vol_ratio_q90": float(vr_clean.quantile(0.90)) if len(vr_clean) else 2.0,
        "price_z_q10": float(z_clean.quantile(0.10)) if len(z_clean) else -1.5,
        "price_z_q90": float(z_clean.quantile(0.90)) if len(z_clean) else 1.5,
    }


def vol_anomaly_reversal_signal(
    ohlcv: pd.DataFrame, *,
    vol_window: int = 720, z_window: int = 720,
    vol_ratio_q90: float = 2.0, price_z_q10: float = -1.5, price_z_q90: float = 1.5,
) -> pd.Series:
    """成交量异常 + 价格反转：放量 + 价格 z 极值 -> 反向。

    放量（vol_ratio > q90）+ 价格 z-score < q10（放量下跌超卖）-> 做多（吸筹反转）。
    放量 + 价格 z-score > q90（放量上涨超买）-> 做空（派发反转）。
    量价背离是经典反转信号，2-3 天持有捕捉反转波段。
    """
    close = ohlcv["close"].astype(float)
    vol = ohlcv["volume"].astype(float)
    vol_ma = _rolling_mean(vol, vol_window)
    vol_ratio = vol / vol_ma.replace(0.0, np.nan)
    z = _time_zscore(close, z_window)
    vol_spike = vol_ratio > vol_ratio_q90
    oversold = vol_spike & (z < price_z_q10)
    overbought = vol_spike & (z > price_z_q90)
    side = pd.Series(0, index=close.index, dtype=int)
    side = side.where(~oversold, 1)
    side = side.where(~overbought, -1)
    return side.astype(int)


# ---------------------------------------------------------------------------
# 方向⑩ ATR 自适应止损突破（新尝试：止损随波动率自适应，非固定百分比）
# ---------------------------------------------------------------------------


def atr_breakout_freeze_params(
    fit: pd.DataFrame, *, atr_window: int = 336, breakout_window: int = 720
) -> dict:
    """fit 段冻结：ATR 窗口 + 突破回看 + ATR 倍数（用于自适应止损）。
    atr_window=336(14d*24), breakout_window=720(30d*24)。
    信号：close 突破 breakout_window 高点 -> 做多；突破低点 -> 做空。
    止损 = entry ± 1.5*ATR（自适应波动率，非固定 3%）。
    """
    close = fit["close"].astype(float)
    high = fit["high"].astype(float)
    low = fit["low"].astype(float)
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=max(atr_window // 4, 1)).mean()
    atr_clean = atr.dropna()
    return {
        "atr_window": int(atr_window),
        "breakout_window": int(breakout_window),
        "atr_stop_mult": 1.5,  # 止损 = 1.5 * ATR
        "atr_tp_mult": 3.0,    # 止盈 = 3.0 * ATR（2:1 RR）
    }


def atr_breakout_signal(
    ohlcv: pd.DataFrame, *,
    atr_window: int = 336, breakout_window: int = 720,
    atr_stop_mult: float = 1.5, atr_tp_mult: float = 3.0,
) -> pd.Series:
    """ATR 自适应止损突破：突破区间高低点入场，止损/止盈按 ATR 自适应。

    与固定百分比止损的区别：高波动期止损更宽（避免被噪声扫损），
    低波动期止损更窄（减少损失）。突破方向沿趋势。
    注意：ATR 止损距离在 backtest 时由 SwingConfig.stop_distance 控制，
    本信号只产出方向；ATR 止损的实现需 backtest 框架支持（当前用固定止损近似）。
    """
    close = ohlcv["close"].astype(float)
    rolling_max = close.rolling(breakout_window, min_periods=max(breakout_window // 4, 1)).max().shift(1)
    rolling_min = close.rolling(breakout_window, min_periods=max(breakout_window // 4, 1)).min().shift(1)
    breakout_up = close > rolling_max
    breakout_dn = close < rolling_min
    side = pd.Series(0, index=close.index, dtype=int)
    side = side.where(~breakout_up, 1)
    side = side.where(~breakout_dn, -1)
    return side.astype(int)


# ---------------------------------------------------------------------------
# 方向⑪ 波动率regime过滤的动量（新尝试：只在低波动期跟趋势）
# ---------------------------------------------------------------------------


def low_vol_momentum_freeze_params(
    fit: pd.DataFrame, *, vol_window: int = 720, mom_window: int = 168
) -> dict:
    """fit 段冻结：已实现波动率分位数 + 动量阈值。
    vol_window=720(30d*24), mom_window=168(7d*24)。
    信号：只在已实现波动率 < q30（低波动期）+ 动量 > q70 时做多；
          低波动 + 动量 < q30 时做空。
    经济假设：crypto 低波动期趋势更可靠（高波动期噪声大假突破多）。
    """
    close = fit["close"].astype(float)
    logret = np.log(close / close.shift(1))
    rv = logret.rolling(vol_window, min_periods=max(vol_window // 4, 1)).std() * np.sqrt(vol_window)
    mom = close.pct_change(mom_window)
    rv_clean = rv.dropna()
    mom_clean = mom.dropna()
    return {
        "vol_window": int(vol_window),
        "mom_window": int(mom_window),
        "rv_q30": float(rv_clean.quantile(0.30)) if len(rv_clean) else 0.3,
        "mom_q70": float(mom_clean.quantile(0.70)) if len(mom_clean) else 0.02,
        "mom_q30": float(mom_clean.quantile(0.30)) if len(mom_clean) else -0.02,
    }


def low_vol_momentum_signal(
    ohlcv: pd.DataFrame, *,
    vol_window: int = 720, mom_window: int = 168,
    rv_q30: float = 0.3, mom_q70: float = 0.02, mom_q30: float = -0.02,
) -> pd.Series:
    """低波动regime+动量：只在低波动期(rv<q30)跟动量方向。

    高波动期空仓（避免假突破）。低波动+强动量做多，低波动+弱动量做空。
    经济假设：crypto 低波动期趋势更可靠，高波动期噪声主导。
    """
    close = ohlcv["close"].astype(float)
    logret = np.log(close / close.shift(1))
    rv = logret.rolling(vol_window, min_periods=max(vol_window // 4, 1)).std() * np.sqrt(vol_window)
    mom = close.pct_change(mom_window)
    low_vol = rv < rv_q30
    bull = low_vol & (mom > mom_q70)
    bear = low_vol & (mom < mom_q30)
    side = pd.Series(0, index=close.index, dtype=int)
    side = side.where(~bull, 1)
    side = side.where(~bear, -1)
    return side.astype(int)


# ---------------------------------------------------------------------------
# 方向⑫ 限价回踩突破（轮70：突破后等回踩限价入场，非追涨）
# ---------------------------------------------------------------------------


def limit_pullback_breakout_freeze_params(
    fit: pd.DataFrame, *, breakout_window: int = 720, pullback_pct: float = 0.005
) -> dict:
    """fit 段冻结：突破回看窗口 + 回踩幅度。
    breakout_window=720(30d*24), pullback_pct=0.5%。
    信号：close 突破 breakout_window 高点后，等价格回踩至突破点 -pullback_pct 以内才入场做多。
    与 breakout_pullback 区别：后者回踩MA；本信号回踩至突破点本身（更精确的支撑确认）。
    """
    return {
        "breakout_window": int(breakout_window),
        "pullback_pct": float(pullback_pct),
    }


def limit_pullback_breakout_signal(
    ohlcv: pd.DataFrame, *, breakout_window: int = 720, pullback_pct: float = 0.005
) -> pd.Series:
    """限价回踩突破：突破后等回踩至突破点附近才入场。

    记录最近 breakout_window 高点；突破后等 close 回踩至高点*(1-pullback_pct) 以内才入场。
    避免追涨（直接在突破点买入常被回调扫损）。
    """
    close = ohlcv["close"].astype(float)
    rolling_max = close.rolling(breakout_window, min_periods=max(breakout_window // 4, 1)).max().shift(1)
    rolling_min = close.rolling(breakout_window, min_periods=max(breakout_window // 4, 1)).min().shift(1)
    breakout_up = close > rolling_max
    breakout_dn = close < rolling_min
    lookback = breakout_window // 6
    recent_breakout_up = breakout_up.rolling(lookback, min_periods=1).max().fillna(0).astype(bool)
    recent_breakout_dn = breakout_dn.rolling(lookback, min_periods=1).max().fillna(0).astype(bool)
    pullback_up = recent_breakout_up & (close <= rolling_max * (1.0 + pullback_pct)) & (close >= rolling_max * (1.0 - pullback_pct))
    pullback_dn = recent_breakout_dn & (close >= rolling_min * (1.0 - pullback_pct)) & (close <= rolling_min * (1.0 + pullback_pct))
    side = pd.Series(0, index=close.index, dtype=int)
    side = side.where(~pullback_up, 1)
    side = side.where(~pullback_dn, -1)
    return side.astype(int)


# ---------------------------------------------------------------------------
# 方向⑬ 美盘时段突破（轮70：时间过滤+ATR自适应止损，返回DataFrame）
# ---------------------------------------------------------------------------


def us_session_breakout_freeze_params(
    fit: pd.DataFrame, *, breakout_window: int = 480, atr_window: int = 336
) -> dict:
    """fit 段冻结：突破窗口 + ATR窗口 + ATR止损倍数。
    breakout_window=480(20d*24), atr_window=336(14d*24)。
    信号：仅在美国时段(UTC 13:00-21:00)突破 breakout_window 高低点时入场。
    ATR自适应止损：每笔止损距离 = atr_stop_mult * ATR / close。
    """
    close = fit["close"].astype(float)
    high = fit["high"].astype(float)
    low = fit["low"].astype(float)
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=max(atr_window // 4, 1)).mean()
    atr_pct = (atr / close).dropna()
    return {
        "breakout_window": int(breakout_window),
        "atr_window": int(atr_window),
        "atr_stop_mult": 1.5,
        "atr_tp_mult": 3.0,
        "median_atr_pct": float(atr_pct.median()) if len(atr_pct) else 0.02,
    }


def us_session_breakout_compute(
    ohlcv: pd.DataFrame, *,
    breakout_window: int = 480, atr_window: int = 336,
    atr_stop_mult: float = 1.5, atr_tp_mult: float = 3.0,
    median_atr_pct: float = 0.02,
) -> pd.DataFrame:
    """美盘时段突破：仅 UTC 13:00-21:00 突破时入场，附 ATR 自适应止损/止盈。

    返回 DataFrame（非 Series），含 entry_bar/side/stop_distance/take_profit_distance 列。
    backtest_signals 支持每笔自定义止损（通过 stop_distance 列）。
    """
    close = ohlcv["close"].astype(float)
    high = ohlcv["high"].astype(float)
    low = ohlcv["low"].astype(float)
    rolling_max = close.rolling(breakout_window, min_periods=max(breakout_window // 4, 1)).max().shift(1)
    rolling_min = close.rolling(breakout_window, min_periods=max(breakout_window // 4, 1)).min().shift(1)
    hours = ohlcv.index.hour
    us_session = (hours >= 13) & (hours <= 21)
    breakout_up = (close > rolling_max) & us_session
    breakout_dn = (close < rolling_min) & us_session
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=max(atr_window // 4, 1)).mean()
    atr_pct = (atr / close).fillna(median_atr_pct)
    side = pd.Series(0, index=close.index, dtype=int)
    side = side.where(~breakout_up, 1)
    side = side.where(~breakout_dn, -1)
    entries = signals_to_entries(side, ohlcv, cooldown_bars=48)
    if entries.empty:
        return entries
    stop_dists = []
    tp_dists = []
    for _, row in entries.iterrows():
        bar_idx = int(row["entry_bar"])
        ap = float(atr_pct.iloc[bar_idx]) if bar_idx < len(atr_pct) else median_atr_pct
        stop_dists.append(min(ap * atr_stop_mult, 0.06))
        tp_dists.append(min(ap * atr_tp_mult, 0.12))
    entries["stop_distance"] = stop_dists
    entries["take_profit_distance"] = tp_dists
    return entries


# ---------------------------------------------------------------------------
# 方向⑭ 波动率压缩后趋势延续（轮70：压缩后等方向确认再入场）
# ---------------------------------------------------------------------------


def vol_compression_continuation_freeze_params(
    fit: pd.DataFrame, *, bb_window: int = 480, confirm_window: int = 24
) -> dict:
    """fit 段冻结：bb_width 窗口 + 确认窗口。
    bb_window=480(20d*24), confirm_window=24(1d)。
    信号：bb_width 处于 q20 以下（压缩）后，confirm_window 内出现方向性突破才入场。
    与 vol_squeeze_breakout 区别：后者要量能+压缩同时；本信号先压缩后等方向突破（两步分离）。
    """
    close = fit["close"].astype(float)
    ma = _rolling_mean(close, bb_window)
    sd = _rolling_std(close, bb_window)
    bb_w = (sd / ma.replace(0.0, np.nan)).dropna()
    return {
        "bb_window": int(bb_window),
        "confirm_window": int(confirm_window),
        "bb_width_q20": float(bb_w.quantile(0.20)) if len(bb_w) else 0.01,
    }


def vol_compression_continuation_signal(
    ohlcv: pd.DataFrame, *,
    bb_window: int = 480, confirm_window: int = 24, bb_width_q20: float = 0.01,
) -> pd.Series:
    """波动率压缩后趋势延续：先压缩，再等方向突破确认。

    bb_width < q20（压缩）后，confirm_window 内 close 创近 confirm_window 新高 -> 做多；
    创新低 -> 做空。两步分离减少假突破。
    """
    close = ohlcv["close"].astype(float)
    ma = _rolling_mean(close, bb_window)
    sd = _rolling_std(close, bb_window)
    bb_w = sd / ma.replace(0.0, np.nan)
    compressed = bb_w < bb_width_q20
    recent_compressed = compressed.rolling(confirm_window, min_periods=1).max().fillna(0).astype(bool)
    confirm_max = close.rolling(confirm_window, min_periods=1).max()
    confirm_min = close.rolling(confirm_window, min_periods=1).min()
    direction_up = (close >= confirm_max) & recent_compressed
    direction_dn = (close <= confirm_min) & recent_compressed
    side = pd.Series(0, index=close.index, dtype=int)
    side = side.where(~direction_up, 1)
    side = side.where(~direction_dn, -1)
    return side.astype(int)


# ---------------------------------------------------------------------------
# 方向⑮ 趋势确认回撤（轮71：只在确认趋势中回撤入场，趋势+回撤结合）
# ---------------------------------------------------------------------------


def trend_pullback_freeze_params(
    fit: pd.DataFrame, *, trend_window: int = 2160, ma_window: int = 480, pullback_pct: float = 0.02
) -> dict:
    """fit 段冻结：趋势窗口 + 回撤 MA + 回撤幅度。
    trend_window=2160(90d*24), ma_window=480(20d*24), pullback_pct=2%。
    信号：close > MA(trend_window)（长期上升趋势）+ close 回撤至 MA(ma_window) 附近(±pullback_pct) -> 做多。
    对称做空（下降趋势+反弹至MA）。
    经济假设：只在确认趋势中回撤入场，趋势过滤掉逆势假回撤。
    """
    return {
        "trend_window": int(trend_window),
        "ma_window": int(ma_window),
        "pullback_pct": float(pullback_pct),
    }


def trend_pullback_signal(
    ohlcv: pd.DataFrame, *,
    trend_window: int = 2160, ma_window: int = 480, pullback_pct: float = 0.02,
) -> pd.Series:
    """趋势确认回撤：长期趋势确认 + 回撤至中期 MA 附近入场。

    close > MA(trend_window) = 上升趋势；close 回撤至 MA(ma_window) ±pullback_pct -> 做多。
    close < MA(trend_window) = 下降趋势；close 反弹至 MA(ma_window) ±pullback_pct -> 做空。
    与 breakout_pullback/limit_pullback 区别：本信号要求趋势确认（MA 方向），非突破。
    """
    close = ohlcv["close"].astype(float)
    trend_ma = _rolling_mean(close, trend_window)
    pullback_ma = _rolling_mean(close, ma_window)
    uptrend = close > trend_ma
    downtrend = close < trend_ma
    near_ma = (close - pullback_ma).abs() / pullback_ma.replace(0.0, np.nan) <= pullback_pct
    bull = uptrend & near_ma & (close >= pullback_ma * (1.0 - pullback_pct))
    bear = downtrend & near_ma & (close <= pullback_ma * (1.0 + pullback_pct))
    side = pd.Series(0, index=close.index, dtype=int)
    side = side.where(~bull, 1)
    side = side.where(~bear, -1)
    return side.astype(int)


# ---------------------------------------------------------------------------
# 方向⑯ 追踪止损趋势（轮71：无固定止盈，追踪止损锁定利润）
# ---------------------------------------------------------------------------


def trailing_stop_trend_freeze_params(
    fit: pd.DataFrame, *, trend_window: int = 720, trail_pct: float = 0.03
) -> dict:
    """fit 段冻结：趋势窗口 + 追踪止损回撤幅度。
    trend_window=720(30d*24), trail_pct=3%。
    信号：close 突破 trend_window 高点做多（趋势起点），无固定止盈，
    用追踪止损（从持仓最高点回撤 trail_pct 止损）。
    经济假设：趋势延续时利润奔跑，回撤 trail_pct 时确认趋势结束。
    返回 DataFrame 含动态 stop_distance（用 trail_pct）。
    """
    return {
        "trend_window": int(trend_window),
        "trail_pct": float(trail_pct),
        # 固定止损（初始止损）= trail_pct 的 1.5 倍（给趋势发展空间）
        "initial_stop_mult": 1.5,
    }


def trailing_stop_trend_compute(
    ohlcv: pd.DataFrame, *,
    trend_window: int = 720, trail_pct: float = 0.03, initial_stop_mult: float = 1.5,
) -> pd.DataFrame:
    """追踪止损趋势：突破入场 + 追踪止损（无固定止盈）。

    返回 DataFrame 含 stop_distance（初始止损 = trail_pct * initial_stop_mult）。
    注意：真正的追踪止损需要修改 _exit_one_position 逻辑（从最高点回撤），
    当前框架用固定止损近似（止损 = initial_stop * trail_pct）。
    止盈设很大（10x 止损）让趋势奔跑，实际靠 max_hold 退出。
    """
    close = ohlcv["close"].astype(float)
    rolling_max = close.rolling(trend_window, min_periods=max(trend_window // 4, 1)).max().shift(1)
    rolling_min = close.rolling(trend_window, min_periods=max(trend_window // 4, 1)).min().shift(1)
    breakout_up = close > rolling_max
    breakout_dn = close < rolling_min
    side = pd.Series(0, index=close.index, dtype=int)
    side = side.where(~breakout_up, 1)
    side = side.where(~breakout_dn, -1)
    entries = signals_to_entries(side, ohlcv, cooldown_bars=48)
    if entries.empty:
        return entries
    sd = trail_pct * initial_stop_mult
    tp = sd * 10.0  # 很大止盈让趋势奔跑
    entries["stop_distance"] = sd
    entries["take_profit_distance"] = tp
    return entries


# ---------------------------------------------------------------------------
# 方向⑰ 短持有均值回归（轮71：24h 持有减少 regime 暴露）
# ---------------------------------------------------------------------------


def short_mean_reversion_freeze_params(
    fit: pd.DataFrame, *, z_window: int = 336, rsi_window: int = 168
) -> dict:
    """fit 段冻结：短窗口 z-score + RSI。
    z_window=336(14d*24), rsi_window=168(7d*24)。
    信号：价格 z-score < q10 且 RSI < q10（超卖）-> 做多博 24h 反弹。
    与 mean_reversion_swing 区别：更短窗口(14d vs 30d)+更短持有(24h vs 72h)。
    经济假设：短窗口捕捉近期超卖，24h 持有减少 regime 暴露。
    """
    close = fit["close"].astype(float)
    z = _time_zscore(close, z_window)
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(span=rsi_window, adjust=False).mean()
    avg_loss = loss.ewm(span=rsi_window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    z_clean = z.dropna()
    rsi_clean = rsi.dropna()
    return {
        "z_window": int(z_window),
        "rsi_window": int(rsi_window),
        "price_z_q10": float(z_clean.quantile(0.10)) if len(z_clean) else -1.5,
        "price_z_q90": float(z_clean.quantile(0.90)) if len(z_clean) else 1.5,
        "rsi_oversold": float(rsi_clean.quantile(0.10)) if len(rsi_clean) else 25.0,
        "rsi_overbought": float(rsi_clean.quantile(0.90)) if len(rsi_clean) else 75.0,
        "max_hold_bars": 24,  # 24h 持有
    }


def short_mean_reversion_signal(
    ohlcv: pd.DataFrame, *,
    z_window: int = 336, rsi_window: int = 168,
    price_z_q10: float = -1.5, price_z_q90: float = 1.5,
    rsi_oversold: float = 25.0, rsi_overbought: float = 75.0,
    max_hold_bars: int = 24,
) -> pd.Series:
    """短持有均值回归：z-score + RSI 双重确认，24h 持有。

    更短窗口(14d z-score, 7d RSI)捕捉近期超卖，24h 持有减少 regime 暴露。
    """
    close = ohlcv["close"].astype(float)
    z = _time_zscore(close, z_window)
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(span=rsi_window, adjust=False).mean()
    avg_loss = loss.ewm(span=rsi_window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    oversold = (z < price_z_q10) & (rsi < rsi_oversold)
    overbought = (z > price_z_q90) & (rsi > rsi_overbought)
    side = pd.Series(0, index=close.index, dtype=int)
    side = side.where(~oversold, 1)
    side = side.where(~overbought, -1)
    return side.astype(int)


# ---------------------------------------------------------------------------
# 方向⑱ 趋势过滤追踪止损（轮72：趋势+追踪止损结合，改进trailing_stop_trend）
# ---------------------------------------------------------------------------


def trend_filtered_trailing_freeze_params(
    fit: pd.DataFrame, *, trend_window: int = 2160, breakout_window: int = 720, trail_pct: float = 0.03
) -> dict:
    """fit 段冻结：趋势窗口 + 突破窗口 + 追踪止损幅度。
    trend_window=2160(90d), breakout_window=720(30d), trail_pct=3%。
    信号：close>MA(trend_window)（上升趋势）+ 突破 breakout_window 高点 -> 做多+追踪止损。
    与 trailing_stop_trend 区别：加趋势过滤（只在确认趋势中突破入场）。
    """
    return {
        "trend_window": int(trend_window),
        "breakout_window": int(breakout_window),
        "trail_pct": float(trail_pct),
        "initial_stop_mult": 1.5,
    }


def trend_filtered_trailing_compute(
    ohlcv: pd.DataFrame, *,
    trend_window: int = 2160, breakout_window: int = 720,
    trail_pct: float = 0.03, initial_stop_mult: float = 1.5,
) -> pd.DataFrame:
    """趋势过滤追踪止损：趋势确认 + 突破 + 追踪止损。

    只在 close>MA(trend_window)（上升趋势）且突破 breakout_window 高点时做多。
    对称做空。返回 DataFrame 含 stop_distance（trail_pct*initial_stop_mult）。
    """
    close = ohlcv["close"].astype(float)
    trend_ma = _rolling_mean(close, trend_window)
    uptrend = close > trend_ma
    downtrend = close < trend_ma
    rolling_max = close.rolling(breakout_window, min_periods=max(breakout_window // 4, 1)).max().shift(1)
    rolling_min = close.rolling(breakout_window, min_periods=max(breakout_window // 4, 1)).min().shift(1)
    breakout_up = (close > rolling_max) & uptrend
    breakout_dn = (close < rolling_min) & downtrend
    side = pd.Series(0, index=close.index, dtype=int)
    side = side.where(~breakout_up, 1)
    side = side.where(~breakout_dn, -1)
    entries = signals_to_entries(side, ohlcv, cooldown_bars=48)
    if entries.empty:
        return entries
    sd = trail_pct * initial_stop_mult
    tp = sd * 10.0
    entries["stop_distance"] = sd
    entries["take_profit_distance"] = tp
    return entries


# ---------------------------------------------------------------------------
# 方向⑲ 量能确认追踪止损（轮72：放量突破+追踪止损）
# ---------------------------------------------------------------------------


def volume_confirmed_trailing_freeze_params(
    fit: pd.DataFrame, *, breakout_window: int = 720, vol_window: int = 720, trail_pct: float = 0.03
) -> dict:
    """fit 段冻结：突破窗口 + 量能窗口 + 追踪幅度。
    breakout_window=720(30d), vol_window=720(30d), trail_pct=3%。
    信号：突破 breakout_window 高低点 + 成交量>vol_MA*q90（放量确认）-> 追踪止损。
    与 trailing_stop_trend 区别：加量能确认过滤低量假突破。
    """
    vol = fit["volume"].astype(float)
    vol_ma = _rolling_mean(vol, vol_window)
    vol_ratio = vol / vol_ma.replace(0.0, np.nan)
    vr_clean = vol_ratio.dropna()
    return {
        "breakout_window": int(breakout_window),
        "vol_window": int(vol_window),
        "vol_ratio_q90": float(vr_clean.quantile(0.90)) if len(vr_clean) else 2.0,
        "trail_pct": float(trail_pct),
        "initial_stop_mult": 1.5,
    }


def volume_confirmed_trailing_compute(
    ohlcv: pd.DataFrame, *,
    breakout_window: int = 720, vol_window: int = 720,
    vol_ratio_q90: float = 2.0, trail_pct: float = 0.03, initial_stop_mult: float = 1.5,
) -> pd.DataFrame:
    """量能确认追踪止损：放量突破 + 追踪止损。

    突破 + 成交量>vol_MA*q90（放量）才入场，追踪止损让盈利奔跑。
    返回 DataFrame 含 stop_distance。
    """
    close = ohlcv["close"].astype(float)
    vol = ohlcv["volume"].astype(float)
    rolling_max = close.rolling(breakout_window, min_periods=max(breakout_window // 4, 1)).max().shift(1)
    rolling_min = close.rolling(breakout_window, min_periods=max(breakout_window // 4, 1)).min().shift(1)
    vol_ma = _rolling_mean(vol, vol_window)
    vol_ratio = vol / vol_ma.replace(0.0, np.nan)
    vol_spike = vol_ratio > vol_ratio_q90
    breakout_up = (close > rolling_max) & vol_spike
    breakout_dn = (close < rolling_min) & vol_spike
    side = pd.Series(0, index=close.index, dtype=int)
    side = side.where(~breakout_up, 1)
    side = side.where(~breakout_dn, -1)
    entries = signals_to_entries(side, ohlcv, cooldown_bars=48)
    if entries.empty:
        return entries
    sd = trail_pct * initial_stop_mult
    tp = sd * 10.0
    entries["stop_distance"] = sd
    entries["take_profit_distance"] = tp
    return entries


# ---------------------------------------------------------------------------
# 方向⑳ ATR自适应追踪止损（轮72：ATR止损+追踪，不同regime自适应）
# ---------------------------------------------------------------------------


def atr_trailing_freeze_params(
    fit: pd.DataFrame, *, breakout_window: int = 720, atr_window: int = 336
) -> dict:
    """fit 段冻结：突破窗口 + ATR窗口 + ATR止损倍数。
    breakout_window=720(30d), atr_window=336(14d)。
    信号：突破 breakout_window 高低点 + ATR自适应追踪止损。
    与 trailing_stop_trend 区别：止损按 ATR 自适应（高波动止损宽，低波动止损窄）。
    与 us_session_breakout 区别：无时段过滤（全时段入场），专注 ATR 自适应。
    """
    close = fit["close"].astype(float)
    high = fit["high"].astype(float)
    low = fit["low"].astype(float)
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=max(atr_window // 4, 1)).mean()
    atr_pct = (atr / close).dropna()
    return {
        "breakout_window": int(breakout_window),
        "atr_window": int(atr_window),
        "atr_stop_mult": 1.5,
        "median_atr_pct": float(atr_pct.median()) if len(atr_pct) else 0.02,
    }


def atr_trailing_compute(
    ohlcv: pd.DataFrame, *,
    breakout_window: int = 720, atr_window: int = 336,
    atr_stop_mult: float = 1.5, median_atr_pct: float = 0.02,
) -> pd.DataFrame:
    """ATR自适应追踪止损：突破 + ATR止损 + 大止盈让趋势奔跑。

    止损 = ATR * atr_stop_mult（自适应波动率），止盈 = 10x止损（让趋势奔跑）。
    返回 DataFrame 含每笔 stop_distance（ATR自适应）。
    """
    close = ohlcv["close"].astype(float)
    high = ohlcv["high"].astype(float)
    low = ohlcv["low"].astype(float)
    rolling_max = close.rolling(breakout_window, min_periods=max(breakout_window // 4, 1)).max().shift(1)
    rolling_min = close.rolling(breakout_window, min_periods=max(breakout_window // 4, 1)).min().shift(1)
    breakout_up = close > rolling_max
    breakout_dn = close < rolling_min
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=max(atr_window // 4, 1)).mean()
    atr_pct = (atr / close).fillna(median_atr_pct)
    side = pd.Series(0, index=close.index, dtype=int)
    side = side.where(~breakout_up, 1)
    side = side.where(~breakout_dn, -1)
    entries = signals_to_entries(side, ohlcv, cooldown_bars=48)
    if entries.empty:
        return entries
    stop_dists = []
    tp_dists = []
    for _, row in entries.iterrows():
        bar_idx = int(row["entry_bar"])
        ap = float(atr_pct.iloc[bar_idx]) if bar_idx < len(atr_pct) else median_atr_pct
        sd = min(ap * atr_stop_mult, 0.06)
        stop_dists.append(sd)
        tp_dists.append(sd * 10.0)
    entries["stop_distance"] = stop_dists
    entries["take_profit_distance"] = tp_dists
    return entries


# ---------------------------------------------------------------------------
# 信号注册表（在所有信号函数定义之后）
# ---------------------------------------------------------------------------

SIGNAL_REGISTRY = {
    "trend_momentum": {
        "freeze": trend_momentum_freeze_params,
        "compute": trend_momentum_signal,
        "needs_funding": False,
    },
    "vol_squeeze_breakout": {
        "freeze": vol_squeeze_breakout_freeze_params,
        "compute": vol_squeeze_breakout_signal,
        "needs_funding": False,
    },
    "mom_accel_peak": {
        "freeze": mom_accel_peak_freeze_params,
        "compute": mom_accel_peak_signal,
        "needs_funding": False,
    },
    "funding_reversal": {
        "freeze": funding_reversal_freeze_params,
        "compute": funding_reversal_signal,
        "needs_funding": True,
    },
    "rsi_divergence": {
        "freeze": rsi_divergence_freeze_params,
        "compute": rsi_divergence_signal,
        "needs_funding": False,
    },
    "breakout_pullback": {
        "freeze": breakout_pullback_freeze_params,
        "compute": breakout_pullback_signal,
        "needs_funding": False,
    },
    "mean_reversion_swing": {
        "freeze": mean_reversion_swing_freeze_params,
        "compute": mean_reversion_swing_signal,
        "needs_funding": False,
    },
    "multi_tf_momentum": {
        "freeze": multi_tf_momentum_freeze_params,
        "compute": multi_tf_momentum_signal,
        "needs_funding": False,
    },
    "vol_anomaly_reversal": {
        "freeze": vol_anomaly_reversal_freeze_params,
        "compute": vol_anomaly_reversal_signal,
        "needs_funding": False,
    },
    "atr_breakout": {
        "freeze": atr_breakout_freeze_params,
        "compute": atr_breakout_signal,
        "needs_funding": False,
    },
    "low_vol_momentum": {
        "freeze": low_vol_momentum_freeze_params,
        "compute": low_vol_momentum_signal,
        "needs_funding": False,
    },
    "limit_pullback_breakout": {
        "freeze": limit_pullback_breakout_freeze_params,
        "compute": limit_pullback_breakout_signal,
        "needs_funding": False,
    },
    "us_session_breakout": {
        "freeze": us_session_breakout_freeze_params,
        "compute": us_session_breakout_compute,
        "needs_funding": False,
        "returns_entries": True,
    },
    "vol_compression_continuation": {
        "freeze": vol_compression_continuation_freeze_params,
        "compute": vol_compression_continuation_signal,
        "needs_funding": False,
    },
    "trend_pullback": {
        "freeze": trend_pullback_freeze_params,
        "compute": trend_pullback_signal,
        "needs_funding": False,
    },
    "trailing_stop_trend": {
        "freeze": trailing_stop_trend_freeze_params,
        "compute": trailing_stop_trend_compute,
        "needs_funding": False,
        "returns_entries": True,
    },
    "short_mean_reversion": {
        "freeze": short_mean_reversion_freeze_params,
        "compute": short_mean_reversion_signal,
        "needs_funding": False,
    },
    "trend_filtered_trailing": {
        "freeze": trend_filtered_trailing_freeze_params,
        "compute": trend_filtered_trailing_compute,
        "needs_funding": False,
        "returns_entries": True,
    },
    "volume_confirmed_trailing": {
        "freeze": volume_confirmed_trailing_freeze_params,
        "compute": volume_confirmed_trailing_compute,
        "needs_funding": False,
        "returns_entries": True,
    },
    "atr_trailing": {
        "freeze": atr_trailing_freeze_params,
        "compute": atr_trailing_compute,
        "needs_funding": False,
        "returns_entries": True,
    },
}


def signals_to_entries(
    side: pd.Series, ohlcv: pd.DataFrame, *, cooldown_bars: int = 48
) -> pd.DataFrame:
    """把 per-bar side 序列转成入场信号 DataFrame（entry_bar, side, entry_ts）。

    去重 + 冷却：连续同向只取第一个 bar 入场；新入场后 cooldown_bars 内不再入场
    （避免高换手）。默认 cooldown=48h=2d（与 max_hold 同量级，允许持有结束后观察
    1 个周期再入场）。波段策略 2-3 天持有，冷却不宜过长（否则样本过少）。
    """
    if side.empty:
        return pd.DataFrame(columns=["entry_bar", "side", "entry_ts"])
    s = side.astype(int)
    n = len(s)
    entry_bars: list[int] = []
    entry_sides: list[int] = []
    entry_ts: list = []
    last_entry_bar = -10**9
    last_side = 0
    for i in range(n):
        cur = int(s.iloc[i])
        if cur == 0:
            continue
        # 只在方向变化时入场（连续同向不重复）
        if cur == last_side:
            continue
        # 冷却：距上次入场不足 cooldown_bars 则跳过
        if i - last_entry_bar < cooldown_bars:
            continue
        entry_bars.append(i)
        entry_sides.append(cur)
        entry_ts.append(s.index[i])
        last_entry_bar = i
        last_side = cur
    return pd.DataFrame({
        "entry_bar": entry_bars,
        "side": entry_sides,
        "entry_ts": entry_ts,
    }).reset_index(drop=True)
