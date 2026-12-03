"""常用技术指标(纯pandas实现, 无talib依赖)"""

from __future__ import annotations

import pandas as pd


def sma(series: pd.Series, n: int) -> pd.Series:
    return series.rolling(n).mean()


def ema(series: pd.Series, n: int) -> pd.Series:
    return series.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, 1e-12)
    return 100 - 100 / (1 + rs)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    dif = ema(close, fast) - ema(close, slow)
    dea = ema(dif, signal)
    hist = (dif - dea) * 2
    return dif, dea, hist


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    mid = sma(close, n)
    std = close.rolling(n).std()
    return mid + k * std, mid, mid - k * std


def momentum(close: pd.Series, n: int) -> pd.Series:
    """n周期动量(收益率)"""
    return close / close.shift(n) - 1


def kdj(df: pd.DataFrame, n: int = 9, m1: int = 3, m2: int = 3):
    """KDJ随机指标(A股常用)。返回(K, D, J)。"""
    low_n = df["low"].rolling(n).min()
    high_n = df["high"].rolling(n).max()
    rsv = 100 * (df["close"] - low_n) / (high_n - low_n).replace(0, 1e-12)
    k = rsv.ewm(alpha=1 / m1, adjust=False).mean()
    d = k.ewm(alpha=1 / m2, adjust=False).mean()
    return k, d, 3 * k - 2 * d


def donchian(close: pd.Series, n: int):
    """唐奇安通道(基于收盘价): 上轨=前n根最高收盘, 下轨=前n根最低收盘。
    shift(1)保证当前bar不参与通道计算(否则突破永远不成立)。"""
    upper = close.rolling(n).max().shift(1)
    lower = close.rolling(n).min().shift(1)
    return upper, lower


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """平均趋向指数(Wilder), 衡量趋势强度: >25 趋势市, <20 震荡市。"""
    high, low, close = df["high"], df["low"], df["close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)

    alpha = 1 / n
    atr_ = tr.ewm(alpha=alpha, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=alpha, adjust=False).mean() / atr_.replace(0, 1e-12)
    minus_di = 100 * minus_dm.ewm(alpha=alpha, adjust=False).mean() / atr_.replace(0, 1e-12)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1e-12)
    return dx.ewm(alpha=alpha, adjust=False).mean()


def supertrend(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> pd.Series:
    """SuperTrend方向序列: +1 多头趋势, -1 空头趋势。

    经典ATR通道棘轮算法(因果, 每个t只依赖≤t的数据)。
    内部用python list循环, 对几百根bar的窗口足够快。
    """
    atr_ = atr(df, period)
    mid = (df["high"] + df["low"]) / 2
    upper_raw = (mid + mult * atr_).tolist()
    lower_raw = (mid - mult * atr_).tolist()
    closes = df["close"].tolist()

    n = len(closes)
    direction = [1] * n
    upper = upper_raw[:]
    lower = lower_raw[:]
    for i in range(1, n):
        # 通道棘轮: 上轨只降不升(空头), 下轨只升不降(多头)
        if closes[i - 1] <= upper[i - 1]:
            upper[i] = min(upper_raw[i], upper[i - 1])
        if closes[i - 1] >= lower[i - 1]:
            lower[i] = max(lower_raw[i], lower[i - 1])

        if closes[i] > upper[i - 1]:
            direction[i] = 1
        elif closes[i] < lower[i - 1]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]
    return pd.Series(direction, index=df.index, dtype=float)


def keltner(df: pd.DataFrame, n: int = 20, mult: float = 2.0):
    """肯特纳通道(EMA ± mult*ATR)"""
    mid = ema(df["close"], n)
    rng = atr(df, n)
    return mid + mult * rng, mid, mid - mult * rng


def stoch_rsi(close: pd.Series, n: int = 14, k: int = 3) -> pd.Series:
    """StochRSI(0~100): RSI在自身n周期区间内的位置, 比RSI更灵敏。"""
    r = rsi(close, n)
    lo = r.rolling(n).min()
    hi = r.rolling(n).max()
    raw = (r - lo) / (hi - lo).replace(0, 1e-12) * 100
    return raw.rolling(k).mean()


def obv(df: pd.DataFrame) -> pd.Series:
    """能量潮: 量价配合确认突破有效性。"""
    sign = (df["close"].diff() > 0).astype(int) * 2 - 1
    sign.iloc[0] = 0
    return (sign * df["volume"]).cumsum()


def bandwidth(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.Series:
    """布林带宽度(上轨-下轨)/中轨, 用于识别挤压(squeeze)。"""
    upper, mid, lower = bollinger(close, n, k)
    return (upper - lower) / mid.replace(0, 1e-12)
