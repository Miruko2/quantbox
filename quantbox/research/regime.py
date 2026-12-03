"""大盘 regime 闸门: 用沪深300判断牛熊状态, 给面板红绿灯 + 回测 risk_off 空仓对比。

"低位启动"波段风格在熊市里是接飞刀策略; regime 闸门让系统知道当前市况,
提示使用者减仓或观望, 并在回测里验证"空头期空仓"是否改善风险调整收益。

规则(基于沪深300日线):
- close > MA200 且 20日收益年化波动 < 过去一年80分位 → risk_on (正常参与)
- close < MA200 → risk_off (只看不做)
- 其余 → neutral (减半仓位)

advice 文案对应: 正常参与 / 减半仓位 / 只看不做
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def detect(index_close: pd.Series) -> dict:
    """判断大盘 regime。返回 {state, close_vs_ma200, vol_pct, advice}。

    index_close: 沪深300日线 close 序列(index=日期), 至少需 200+ 根 bar。
    """
    if index_close is None or len(index_close) < 210:
        return {"state": "unknown", "close_vs_ma200": None, "vol_pct": None,
                "advice": "指数数据不足, 无法判断"}

    close = index_close.astype(float)
    last = float(close.iloc[-1])
    ma200 = float(close.tail(200).mean())
    above_ma = last > ma200

    # 20日收益年化波动率
    rets = close.pct_change().tail(20)
    vol20 = float(rets.std() * np.sqrt(252)) if len(rets) >= 10 else 0.0

    # 过去一年(250日)波动率分位
    rets_1y = close.pct_change().tail(250).dropna()
    if len(rets_1y) >= 60:
        # 滚动20日年化波动, 取80分位
        rolling_vol = rets_1y.rolling(20).std() * np.sqrt(252)
        rolling_vol = rolling_vol.dropna()
        vol_pct = float(np.percentile(rolling_vol, 80)) if len(rolling_vol) > 0 else 1.0
    else:
        vol_pct = 1.0

    # 当前波动在历史分位
    vol_rank = 0.5
    if len(rets_1y) >= 60:
        rolling_vol = rets_1y.rolling(20).std() * np.sqrt(252)
        rolling_vol = rolling_vol.dropna()
        if len(rolling_vol) > 0:
            vol_rank = float((rolling_vol < vol20).sum() / len(rolling_vol))

    if not above_ma:
        state = "risk_off"
        advice = "只看不做(指数跌破MA200, 接飞刀风险高)"
    elif vol_rank > 0.8:
        state = "neutral"
        advice = "减半仓位(波动率高位, 震荡加剧)"
    else:
        state = "risk_on"
        advice = "正常参与(指数>MA200 且波动率不高)"

    return {
        "state": state,
        "close_vs_ma200": round(last / ma200 - 1, 4),  # 偏离MA200的百分比
        "vol_pct": round(vol_rank, 2),  # 当前波动在历史分位(0-1)
        "vol20_annualized": round(vol20, 3),
        "advice": advice,
    }
