"""波段策略探针：6 个家族 × (train-only OOS + 多窗口诊断)。

每个家族：
1. 预注册（family_id + hypothesis + forbid + 冻结参数）
2. train-only 探针（fit_frac=0.70 内 OOS，双倍成本压力+最少30笔硬门槛）
3. 多窗口诊断（6 窗不重叠历史，看是否跨 regime 稳健）

复用 swing_backtest 框架（bar 驱动、止盈止损、杠杆成本模型）和 swing_signals 信号库。
不消费 validation/holdout；不在 OOS 调参；不插值空洞。

CLI:
    python -m quantbox.research.swing_probe --family trend_momentum
    python -m quantbox.research.swing_probe --family trend_momentum --multiwindow
    python -m quantbox.research.swing_probe --family all            # 跑全部
    python -m quantbox.research.swing_probe --family all --multiwindow
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from quantbox.paths import DATA_DIR, REPORTS_DIR
from quantbox.research.harness import data_fingerprint
from quantbox.research.swing_backtest import (
    PROTOCOL_VERSION,
    GAP_EXCLUDE_END,
    GAP_EXCLUDE_START,
    LeverageModel,
    SwingConfig,
    SwingFamilyBase,
    backtest_signals,
    load_costs,
    load_swing_data,
    multiwindow_split,
    split_train_oos,
    stop_safety_report,
    summarize_trades,
    verdict_2x_gate,
    verdict_leverage_gate,
)
from quantbox.research.swing_signals import (
    SIGNAL_REGISTRY,
    signals_to_entries,
)


# ---------------------------------------------------------------------------
# 家族定义（family_id + hypothesis + forbid）
# ---------------------------------------------------------------------------

FAMILY_DEFS = {
    "trend_momentum": {
        "family_id": "swing-a-okx-btc-trend-momentum-v1",
        "hypothesis": (
            "alpha009 趋势确认动量适配 1h crypto：当近 5 日(120h)的 close 一阶差分全正（一致上行）"
            "或全负（一致下行）时跟踪动量，混势时反转。bar 驱动 2-3 天持有，5-20x 杠杆放大敞口。"
            "经济假设：crypto 趋势一旦确认有短期持续性（2-3 天），杠杆放大捕捉波段。"
            "已登记资金费空洞整段排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 lookback/止损/止盈/持有期",
            "币种×周期网格",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "trend_confirmed_momentum_alpha009",
    },
    "vol_squeeze_breakout": {
        "family_id": "swing-b-okx-btc-vol-squeeze-breakout-v1",
        "hypothesis": (
            "波动率收缩(bb_width q20)+量能突破(vol_breakout q80)双重确认入场，沿近期动量方向。"
            "经济假设：crypto 低波动挤压后放量突破常启动新波段，双重确认过滤假突破。"
            "bar 驱动 2-3 天持有，5-20x 杠杆。已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 bb_window/vol_fast/vol_slow/分位数",
            "币种×周期网格",
            "去掉双重确认降级为单维（那是同家族调参）",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "vol_squeeze_double_confirm_breakout",
    },
    "mom_accel_peak": {
        "family_id": "swing-c-okx-btc-mom-accel-peak-freshness-v1",
        "hypothesis": (
            "mom_accel(63d-126d 动量差) z-score>q80 加速 + argmax(close,20d) 峰值新鲜(后30%) -> 沿动量方向。"
            "经济假设：动量加速且峰值新鲜表示趋势仍在加速期，2-3 天持有捕捉加速波段。"
            "bar 驱动，5-20x 杠杆。已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 short_p/long_p/peak_window/z阈值/freshness阈值",
            "币种×周期网格",
            "去掉 freshness 确认降级为单维（那是同家族调参）",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "mom_accel_plus_peak_freshness",
    },
    "funding_reversal": {
        "family_id": "swing-d-okx-btc-funding-reversal-bar-v1",
        "hypothesis": (
            "funding q10/q90 极端反转，bar 驱动 2-3 天持有 + 杠杆放大。"
            "与 REF-6C 区别：REF-6C 是结算区间驱动固定持有 1 区间 1x 名义；"
            "本家族是 bar 级触发 + 2-3 天持有 + 5-20x 杠杆，评估框架完全不同。"
            "经济假设：funding 极端=拥挤交易，价格向 -sign(funding) 反转，波段持有赚反转 alpha。"
            "已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 q10/q90/持有期/止损",
            "币种×周期网格",
            "改回结算区间驱动（那是 REF-6C 家族域）",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "funding_extreme_reversal_bar_driven",
    },
    "rsi_divergence": {
        "family_id": "swing-e-okx-btc-rsi-divergence-v1",
        "hypothesis": (
            "RSI 顶/底背离：价格创 lookback 新高但 RSI 未创新高(顶背离)做空；"
            "价格创新低但 RSI 未创新低(底背离)做多。"
            "经济假设：背离是经典反转信号，crypto 2-3 天持有 + 杠杆放大捕捉反转波段。"
            "bar 驱动，5-20x 杠杆。已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 rsi_window/lookback/超买超卖阈值",
            "币种×周期网格",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "rsi_top_bottom_divergence",
    },
    "breakout_pullback": {
        "family_id": "swing-f-okx-btc-breakout-pullback-v1",
        "hypothesis": (
            "突破回踩：近期创 breakout_window 新高后回踩 MA(ma_window) 不破 -> 做多；"
            "创新低后反弹至 MA 不破 -> 做空。"
            "经济假设：真突破后回踩均线确认是经典趋势延续入场点，2-3 天持有捕捉延续波段。"
            "bar 驱动，5-20x 杠杆。已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 breakout_window/ma_window/回踩容差",
            "币种×周期网格",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "breakout_then_pullback_to_ma",
    },
    "mean_reversion_swing": {
        "family_id": "swing-g-okx-btc-mean-reversion-swing-v1",
        "hypothesis": (
            "均值回归波段：价格 z-score 极值(q10/q90) + RSI 极值双重确认反转。"
            "经济假设：crypto 突破常回调（趋势跟踪已证伪买顶部），本信号反向--"
            "超卖（价格 z<q10 且 RSI<q10）做多博反弹，超买做空博回落。"
            "双重确认过滤单维假信号，2-3 天持有捕捉回归波段。"
            "bar 驱动，5-20x 杠杆。已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 z_window/rsi_window/分位数",
            "币种×周期网格",
            "去掉 RSI 确认降级为单维（那是同家族调参）",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "mean_reversion_z_plus_rsi_double_confirm",
    },
    "multi_tf_momentum": {
        "family_id": "swing-h-okx-btc-multi-tf-momentum-v1",
        "hypothesis": (
            "多周期动量对齐：短(7d)/中(30d)/长(90d)三周期动量同向且强(>各q70) -> 入场。"
            "经济假设：三周期对齐比单窗口(如 alpha009)更稳健，减少假趋势，"
            "确认后 2-3 天持有捕捉延续波段。"
            "bar 驱动，5-20x 杠杆。已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 short_p/mid_p/long_p/各阈值",
            "币种×周期网格",
            "去掉任一周期降级为双周期（那是同家族调参）",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "multi_timeframe_momentum_alignment",
    },
    "vol_anomaly_reversal": {
        "family_id": "swing-i-okx-btc-vol-anomaly-reversal-v1",
        "hypothesis": (
            "成交量异常+价格反转：放量(vol_ratio>q90)+价格 z-score 极值 -> 反向入场。"
            "经济假设：放量下跌到极值=吸筹（做多），放量上涨到极值=派发（做空）。"
            "量价背离是经典反转信号，2-3 天持有捕捉反转波段。"
            "bar 驱动，5-20x 杠杆。已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 vol_window/z_window/分位数",
            "币种×周期网格",
            "去掉放量确认降级为纯价格反转（那是同家族调参）",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "volume_anomaly_price_reversal",
    },
    "atr_breakout": {
        "family_id": "swing-j-okx-btc-atr-breakout-v1",
        "hypothesis": (
            "ATR 自适应止损突破：突破 breakout_window(30d) 高低点入场，止损/止盈按 ATR 自适应。"
            "经济假设：高波动期止损更宽（避免被噪声扫损），低波动期更窄（减少损失）。"
            "bar 驱动 2-3 天持有，5-20x 杠杆。已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 atr_window/breakout_window/atr_stop_mult",
            "币种×周期网格",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "atr_adaptive_stop_breakout",
    },
    "low_vol_momentum": {
        "family_id": "swing-k-okx-btc-low-vol-momentum-v1",
        "hypothesis": (
            "低波动regime+动量：只在已实现波动率<q30（低波动期）跟动量方向。"
            "经济假设：crypto 低波动期趋势更可靠（高波动期噪声大假突破多），"
            "低波动+强动量做多，低波动+弱动量做空，2-3 天持有。"
            "bar 驱动，5-20x 杠杆。已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 vol_window/mom_window/分位数",
            "币种×周期网格",
            "去掉低波动过滤降级为纯动量（那是同家族调参）",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "low_vol_regime_filtered_momentum",
    },
    "limit_pullback_breakout": {
        "family_id": "swing-l-okx-btc-limit-pullback-breakout-v1",
        "hypothesis": (
            "限价回踩突破：突破 breakout_window 高低点后等回踩至突破点±0.5%才入场，非追涨。"
            "经济假设：直接在突破点买入常被回调扫损（breakout_pullback stop_rate=0.43），"
            "等回踩确认支撑后入场减少假突破损失。ATR未用（与 atr_breakout 正交）。"
            "bar 驱动 2-3 天持有，5-20x 杠杆。已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 breakout_window/pullback_pct",
            "币种×周期网格",
            "改成回踩MA（那是 breakout_pullback 家族域）",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "limit_pullback_to_breakout_point",
    },
    "us_session_breakout": {
        "family_id": "swing-m-okx-btc-us-session-atr-breakout-v1",
        "hypothesis": (
            "美盘时段突破+ATR自适应止损：仅 UTC 13:00-21:00 突破时入场，止损/止盈按 ATR 自适应。"
            "经济假设：crypto 美盘时段波动最大流动性最好，突破更可靠；"
            "ATR自适应止损高波动期更宽（避免噪声扫损）低波动期更窄（减少损失）。"
            "返回 DataFrame 含每笔 stop_distance（ATR自适应），非固定3%。"
            "bar 驱动 2-3 天持有，5-20x 杠杆。已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 breakout_window/atr_window/atr_stop_mult/时段",
            "币种×周期网格",
            "去掉时段过滤或ATR止损（那是同家族调参）",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "us_session_time_filtered_atr_breakout",
    },
    "vol_compression_continuation": {
        "family_id": "swing-n-okx-btc-vol-compression-continuation-v1",
        "hypothesis": (
            "波动率压缩后趋势延续：bb_width<q20（压缩）后等 confirm_window 内方向突破确认才入场。"
            "经济假设：低波动压缩后常启动新趋势，但直接预测方向易错（vol_squeeze_breakout "
            "双重确认太严导致4窗仅2窗触发）；本信号两步分离：先压缩再等方向，更灵活。"
            "bar 驱动 2-3 天持有，5-20x 杠杆。已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 bb_window/confirm_window/bb_width_q20",
            "币种×周期网格",
            "改成量能+压缩同时确认（那是 vol_squeeze_breakout 家族域）",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "vol_compression_then_direction_confirm",
    },
    "trend_pullback": {
        "family_id": "swing-o-okx-btc-trend-pullback-v1",
        "hypothesis": (
            "趋势确认回撤：长期趋势确认(close>MA90d) + 回撤至中期MA20d±2%才入场。"
            "经济假设：只在确认趋势中回撤入场，趋势过滤掉逆势假回撤。"
            "与 breakout_pullback 区别：要求趋势确认（MA方向），非突破。"
            "bar 驱动 2-3 天持有，5-20x 杠杆。已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 trend_window/ma_window/pullback_pct",
            "币种×周期网格",
            "去掉趋势确认降级为纯回撤（那是 breakout_pullback 家族域）",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "trend_confirmed_pullback_to_ma",
    },
    "trailing_stop_trend": {
        "family_id": "swing-p-okx-btc-trailing-stop-trend-v1",
        "hypothesis": (
            "追踪止损趋势：突破30d高低点入场，无固定止盈让趋势奔跑，追踪止损(回撤3%)退出。"
            "经济假设：趋势延续时利润奔跑，固定止盈(6%)过早退出限制利润；"
            "追踪止损让赢家奔跑、输家快速退出。"
            "bar 驱动 2-3 天持有(max_hold 兜底)，5-20x 杠杆。已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 trend_window/trail_pct/initial_stop_mult",
            "币种×周期网格",
            "改成固定止盈（那是其他家族域）",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "trailing_stop_let_winners_run",
    },
    "short_mean_reversion": {
        "family_id": "swing-q-okx-btc-short-mean-reversion-v1",
        "hypothesis": (
            "短持有均值回归：14d z-score + 7d RSI 双重确认超卖，24h 持有博反弹。"
            "经济假设：短窗口捕捉近期超卖，24h 持有减少 regime 暴露（vs 72h）。"
            "与 mean_reversion_swing 区别：更短窗口+更短持有。"
            "bar 驱动 24h 持有，5-20x 杠杆。已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 z_window/rsi_window/分位数/max_hold",
            "币种×周期网格",
            "改回 72h 持有（那是 mean_reversion_swing 家族域）",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "short_holding_mean_reversion_24h",
    },
    "trend_filtered_trailing": {
        "family_id": "swing-r-okx-btc-trend-filtered-trailing-v1",
        "hypothesis": (
            "趋势过滤追踪止损：趋势确认(close>MA90d)+突破30d高点+追踪止损。"
            "经济假设：trailing_stop_trend 的 w2/w3 负可能是趋势错误时突破；"
            "加趋势过滤只做顺势突破。追踪止损让盈利奔跑。"
            "bar 驱动 2-3 天持有，5-20x 杠杆。已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 trend_window/breakout_window/trail_pct",
            "币种×周期网格",
            "去掉趋势过滤（那是 trailing_stop_trend 家族域）",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "trend_filtered_breakout_with_trailing_stop",
    },
    "volume_confirmed_trailing": {
        "family_id": "swing-s-okx-btc-volume-confirmed-trailing-v1",
        "hypothesis": (
            "量能确认追踪止损：突破+放量(vol>q90)+追踪止损。"
            "经济假设：trailing_stop_trend 的假突破可用量能过滤；放量突破更可靠。"
            "追踪止损让盈利奔跑。"
            "bar 驱动 2-3 天持有，5-20x 杠杆。已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 breakout_window/vol_window/vol_ratio_q90/trail_pct",
            "币种×周期网格",
            "去掉量能确认（那是 trailing_stop_trend 家族域）",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "volume_confirmed_breakout_with_trailing_stop",
    },
    "atr_trailing": {
        "family_id": "swing-t-okx-btc-atr-trailing-v1",
        "hypothesis": (
            "ATR自适应追踪止损：突破+ATR自适应止损+大止盈让趋势奔跑。"
            "经济假设：trailing_stop_trend 用固定3%止损，不同regime需不同止损宽度；"
            "ATR自适应高波动止损宽低波动止损窄。与us_session_breakout区别：无时段过滤。"
            "bar 驱动 2-3 天持有，5-20x 杠杆。已登记空洞排除，禁止插值。杠杆是风险层不是 alpha。"
        ),
        "forbid": (
            "validation/holdout 调 breakout_window/atr_window/atr_stop_mult",
            "币种×周期网格",
            "加时段过滤（那是 us_session_breakout 家族域）",
            "把动态杠杆包装成alpha",
            "空洞插值或常数funding回填",
            "复活 donchian/walk-forward/ADX 旧参数搜索",
        ),
        "primary_rule": "atr_adaptive_trailing_stop_breakout",
    },
}


# ---------------------------------------------------------------------------
# 通用 train-only 探针（适配任意信号）
# ---------------------------------------------------------------------------


def run_swing_train_only_probe(
    family_key: str,
    *,
    leverage: float = 10.0,
    size_frac: float = 0.10,
    max_hold_bars: int = 72,
    stop_distance: float = 0.03,
    take_profit_distance: float = 0.06,
    root: Path | str = DATA_DIR,
    reports_dir: Path | str = REPORTS_DIR,
) -> dict:
    """对单个家族跑 train-only 探针：fit 冻结参数 -> OOS 跑回测 -> 2x 硬门槛判 verdict。"""
    if family_key not in FAMILY_DEFS:
        raise ValueError(f"未知家族: {family_key}")
    if family_key not in SIGNAL_REGISTRY:
        raise ValueError(f"信号未注册: {family_key}")
    fdef = FAMILY_DEFS[family_key]
    sig = SIGNAL_REGISTRY[family_key]

    root = Path(root)
    reports_dir = Path(reports_dir)
    exp_dir = reports_dir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)

    ohlcv_raw, funding_raw, known_gaps = load_swing_data(root=root)
    # 保留连续价格历史；只在单笔交易触及已知 funding 空洞时 fail-closed 跳过。
    ohlcv = ohlcv_raw
    funding = funding_raw
    costs = load_costs(root=root)
    lev = LeverageModel.from_costs(costs, leverage=leverage, size_frac=size_frac)
    cfg = SwingConfig(
        max_hold_bars=max_hold_bars,
        stop_distance=stop_distance,
        take_profit_distance=take_profit_distance,
    )

    fit, oos, train_start, train_end = split_train_oos(ohlcv, months=36, fit_frac=0.70)
    if len(fit) < 500 or len(oos) < 200:
        raise RuntimeError(f"fit/oos bar 过少: fit={len(fit)} oos={len(oos)}")

    # fit 段冻结信号参数
    freeze_kwargs = sig["freeze"](fit) if not sig["needs_funding"] else sig["freeze"](fit, funding)
    returns_entries = sig.get("returns_entries", False)

    def _compute_entries(df, funding_df):
        if returns_entries:
            return sig["compute"](df, **freeze_kwargs)
        if sig["needs_funding"]:
            side = sig["compute"](df, funding_df, **freeze_kwargs)
        else:
            side = sig["compute"](df, **freeze_kwargs)
        return signals_to_entries(side, df, cooldown_bars=48)

    # 计算 fit 段信号（诊断对照，不参与选参）
    fit_entries = _compute_entries(fit, funding)

    # OOS 段信号 + 回测（主判据）
    oos_entries = _compute_entries(oos, funding)
    primary_fit_safety = stop_safety_report(fit_entries, cfg, lev)
    primary_oos_safety = stop_safety_report(oos_entries, cfg, lev)
    stop_safe = bool(primary_fit_safety["passed"] and primary_oos_safety["passed"])
    if stop_safe:
        primary_kwargs = {"funding": funding, "known_funding_gaps": known_gaps}
        fit_trades_1x = backtest_signals(fit, fit_entries, lev=lev, cfg=cfg, cost_tier="1x", **primary_kwargs)
    else:
        fit_trades_1x = pd.DataFrame()

    # 多杠杆档对比：5x / 10x / 20x，用 scaled 口径（杠杆放大后账户收益）
    leverage_levels = [5.0, 10.0, 20.0]
    per_leverage = {}
    for lv in leverage_levels:
        lev_lv = LeverageModel.from_costs(costs, leverage=lv, size_frac=size_frac)
        fit_safety = stop_safety_report(fit_entries, cfg, lev_lv)
        oos_safety = stop_safety_report(oos_entries, cfg, lev_lv)
        leverage_stop_safe = bool(fit_safety["passed"] and oos_safety["passed"])
        if not leverage_stop_safe:
            empty = summarize_trades(pd.DataFrame())
            per_leverage[f"lev{int(lv)}"] = {
                "leverage": float(lv),
                "exposure_mult": lev_lv.exposure_mult(),
                "liq_distance": lev_lv.liq_distance,
                "stop_safe": False,
                "stop_safety": {"fit": fit_safety, "oos": oos_safety},
                "verdict": "reject",
                "reason": f"止损不安全: fit={fit_safety['n_unsafe']} oos={oos_safety['n_unsafe']}",
                "fit_2x": empty,
                "oos_1x": empty,
                "oos_2x": empty,
            }
            continue
        call_kwargs = {"funding": funding, "known_funding_gaps": known_gaps}
        oos_t1x = backtest_signals(oos, oos_entries, lev=lev_lv, cfg=cfg, cost_tier="1x", **call_kwargs)
        oos_t2x = backtest_signals(oos, oos_entries, lev=lev_lv, cfg=cfg, cost_tier="2x", **call_kwargs)
        fit_t2x = backtest_signals(fit, fit_entries, lev=lev_lv, cfg=cfg, cost_tier="2x", **call_kwargs)
        m_oos_2x = summarize_trades(oos_t2x)
        m_oos_1x = summarize_trades(oos_t1x)
        m_fit_2x = summarize_trades(fit_t2x)
        v, r = verdict_leverage_gate(m_oos_2x, use_scaled=True, min_trades=30)
        per_leverage[f"lev{int(lv)}"] = {
            "leverage": float(lv),
            "exposure_mult": lev_lv.exposure_mult(),
            "liq_distance": lev_lv.liq_distance,
            "stop_safe": leverage_stop_safe,
            "stop_safety": {"fit": fit_safety, "oos": oos_safety},
            "verdict": v, "reason": r,
            "fit_2x": m_fit_2x,
            "oos_1x": m_oos_1x,
            "oos_2x": m_oos_2x,
        }

    # 主 verdict 用主杠杆档（10x），但报告所有档
    primary_lev_key = "lev10"
    oos_2x_metrics = per_leverage[primary_lev_key]["oos_2x"]
    oos_1x_metrics = per_leverage[primary_lev_key]["oos_1x"]
    fit_2x_metrics = per_leverage[primary_lev_key]["fit_2x"]
    verdict = per_leverage[primary_lev_key]["verdict"]
    reason = per_leverage[primary_lev_key]["reason"]

    fp = data_fingerprint(
        "crypto_strategy",
        {"kind": "crypto_strategy", "timeframe": "1h", "family": family_key},
        root=root,
    )

    # 预注册 JSON
    base = SwingFamilyBase(
        family_id=fdef["family_id"],
        hypothesis=fdef["hypothesis"],
        forbid=fdef["forbid"],
        primary_rule=fdef["primary_rule"],
        leverage=leverage,
        size_frac=size_frac,
        max_hold_bars=max_hold_bars,
        stop_distance=stop_distance,
        take_profit_distance=take_profit_distance,
    )
    prereg = {
        "schema_version": PROTOCOL_VERSION,
        "family_id": fdef["family_id"],
        "family_key": family_key,
        "protocol": asdict(base),
        "frozen_signal_params": freeze_kwargs,
        "frozen_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "data_fingerprint": fp,
        "known_gaps_file": [g for g in known_gaps],
        "gap_exclude": {
            "start": str(GAP_EXCLUDE_START),
            "end": str(GAP_EXCLUDE_END),
            "policy": "drop_bars_inside_gap_no_entry_no_exit",
        },
        "leverage_model": {
            "leverage": lev.leverage,
            "size_frac": lev.size_frac,
            "exposure_mult": lev.exposure_mult(),
            "rt_cost_1x": lev.rt_cost_1x,
            "rt_cost_2x": lev.rt_cost_2x,
            "liq_distance": lev.liq_distance,
            "stop_distance_cap": lev.stop_distance_cap(),
            "stop_safe": stop_safe,
        },
        "fit_frozen": {
            "fit_bars": int(len(fit)),
            "oos_bars": int(len(oos)),
            "train_window": [str(train_start), str(train_end)],
            "fit_window": [str(fit.index[0]), str(fit.index[-1])],
            "oos_window": [str(oos.index[0]), str(oos.index[-1])],
        },
    }
    prereg_path = exp_dir / f"swing_{family_key}_prereg.json"
    prereg_path.write_text(json.dumps(prereg, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    result = {
        "family_id": fdef["family_id"],
        "family_key": family_key,
        "verdict": verdict,
        "reason": reason,
        "split": "train-only-inner-oos",
        "verdict_basis": "compounded scaled account return; min 30 OOS closed trades",
        "stop_safe": stop_safe,
        "windows": {
            "harness_train": [str(train_start), str(train_end)],
            "fit": [str(fit.index[0]), str(fit.index[-1])],
            "oos": [str(oos.index[0]), str(oos.index[-1])],
        },
        "metrics": {
            "fit_1x": summarize_trades(fit_trades_1x),
            "fit_2x": fit_2x_metrics,
            "oos_1x": oos_1x_metrics,
            "oos_2x_primary": oos_2x_metrics,
        },
        "per_leverage": per_leverage,
        "data_fingerprint": fp,
        "prereg_path": str(prereg_path),
        "n_fit_signals": int(len(fit_entries)),
        "n_oos_signals": int(len(oos_entries)),
    }
    probe_path = exp_dir / f"swing_{family_key}_train_probe.json"
    probe_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    result["probe_path"] = str(probe_path)
    return result


# ---------------------------------------------------------------------------
# 多窗口诊断
# ---------------------------------------------------------------------------


def run_swing_multiwindow_diagnostic(
    family_key: str,
    *,
    n_windows: int = 6,
    leverage: float = 10.0,
    size_frac: float = 0.10,
    max_hold_bars: int = 72,
    stop_distance: float = 0.03,
    take_profit_distance: float = 0.06,
    root: Path | str = DATA_DIR,
    reports_dir: Path | str = REPORTS_DIR,
) -> dict:
    """对单个家族跑多窗口诊断：6 窗不重叠历史，每窗 fit_frac 切 fit/oos，看是否跨 regime 稳健。"""
    if family_key not in FAMILY_DEFS:
        raise ValueError(f"未知家族: {family_key}")
    if family_key not in SIGNAL_REGISTRY:
        raise ValueError(f"信号未注册: {family_key}")
    fdef = FAMILY_DEFS[family_key]
    sig = SIGNAL_REGISTRY[family_key]

    root = Path(root)
    reports_dir = Path(reports_dir)
    exp_dir = reports_dir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)

    ohlcv_raw, funding_raw, known_gaps = load_swing_data(root=root)
    ohlcv = ohlcv_raw
    funding = funding_raw
    costs = load_costs(root=root)
    lev = LeverageModel.from_costs(costs, leverage=leverage, size_frac=size_frac)
    cfg = SwingConfig(
        max_hold_bars=max_hold_bars,
        stop_distance=stop_distance,
        take_profit_distance=take_profit_distance,
    )

    windows = multiwindow_split(ohlcv, n_windows=n_windows, fit_frac=0.70)
    per_window: list[dict] = []
    for i, fitw, oosw, vs, ve in windows:
        if len(fitw) < 200 or len(oosw) < 100:
            per_window.append({
                "window_index": i, "val_window": [str(vs), str(ve)],
                "status": "skipped_too_few_bars",
                "n_fit": int(len(fitw)), "n_oos": int(len(oosw)),
            })
            continue
        freeze_kwargs = sig["freeze"](fitw) if not sig["needs_funding"] else sig["freeze"](fitw, funding)
        returns_entries = sig.get("returns_entries", False)
        if returns_entries:
            oos_entries = sig["compute"](oosw, **freeze_kwargs)
        elif sig["needs_funding"]:
            oos_side = sig["compute"](oosw, funding, **freeze_kwargs)
            oos_entries = signals_to_entries(oos_side, oosw, cooldown_bars=48)
        else:
            oos_side = sig["compute"](oosw, **freeze_kwargs)
            oos_entries = signals_to_entries(oos_side, oosw, cooldown_bars=48)
        safety = stop_safety_report(oos_entries, cfg, lev)
        if not safety["passed"]:
            per_window.append({
                "window_index": i, "val_window": [str(vs), str(ve)],
                "status": "rejected_unsafe_stop",
                "n_fit": int(len(fitw)), "n_oos": int(len(oosw)),
                "n_oos_signals": int(len(oos_entries)), "stop_safety": safety,
            })
            continue
        call_kwargs = {"funding": funding, "known_funding_gaps": known_gaps}
        oos_t1x = backtest_signals(oosw, oos_entries, lev=lev, cfg=cfg, cost_tier="1x", **call_kwargs)
        oos_t2x = backtest_signals(oosw, oos_entries, lev=lev, cfg=cfg, cost_tier="2x", **call_kwargs)
        m1x = summarize_trades(oos_t1x)
        m2x = summarize_trades(oos_t2x)
        window_status = "ok" if m2x["n_trades"] >= 10 else "insufficient_trades"
        per_window.append({
            "window_index": i,
            "val_window": [str(vs), str(ve)],
            "status": window_status,
            "n_fit": int(len(fitw)), "n_oos": int(len(oosw)),
            "n_oos_signals": int(len(oos_entries)),
            "frozen_params": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in freeze_kwargs.items()},
            "oos_1x": m1x,
            "oos_2x": m2x,
            # scaled 口径（杠杆放大后账户）
            "scaled_2x_total_net": m2x["scaled_total_net"],
            "scaled_2x_total_return_compounded": m2x["scaled_total_return_compounded"],
            "scaled_2x_sharpe": m2x["scaled_sharpe"],
        })

    # 跨窗聚合（用 scaled 口径判稳健）
    ok_windows = [w for w in per_window if w.get("status") == "ok"]
    aggregation = {
        "n_windows_total": int(len(per_window)),
        "n_windows_ok": int(len(ok_windows)),
        "verdict_basis": "compounded scaled account return; min 10 closed trades per window",
        "n_windows_scaled_positive": int(sum(
            1 for w in ok_windows if w.get("scaled_2x_total_return_compounded", 0) > 0
        )),
        "n_windows_scaled_sharpe_positive": int(sum(
            1 for w in ok_windows if w.get("scaled_2x_sharpe") is not None and w["scaled_2x_sharpe"] > 0
        )),
        "cross_regime_robust": bool(
            len(ok_windows) >= 4
            and sum(1 for w in ok_windows if w.get("scaled_2x_total_return_compounded", 0) > 0) >= 3
            and sum(1 for w in ok_windows if w.get("scaled_2x_sharpe") is not None and w["scaled_2x_sharpe"] > 0) >= 3
        ),
        "median_scaled_2x_total_net": float(np.median([w.get("scaled_2x_total_return_compounded", 0) for w in ok_windows])) if ok_windows else None,
        "median_scaled_2x_sharpe": float(np.median([w["scaled_2x_sharpe"] for w in ok_windows if w.get("scaled_2x_sharpe") is not None])) if any(w.get("scaled_2x_sharpe") is not None for w in ok_windows) else None,
        # 兼容旧字段
        "n_windows_2x_positive": int(sum(1 for w in ok_windows if w.get("scaled_2x_total_return_compounded", 0) > 0)),
        "n_windows_2x_sharpe_positive": int(sum(1 for w in ok_windows if w.get("scaled_2x_sharpe") is not None and w["scaled_2x_sharpe"] > 0)),
    }
    aggregation["verdict"] = "robust" if aggregation["cross_regime_robust"] else "falsified_regime_dependent"

    result = {
        "family_id": fdef["family_id"],
        "family_key": family_key,
        "diagnostic": "multiwindow_robustness",
        "n_windows": int(n_windows),
        "per_window": per_window,
        "aggregation": aggregation,
        "leverage": leverage,
        "max_hold_bars": max_hold_bars,
        "stop_distance": stop_distance,
        "take_profit_distance": take_profit_distance,
    }
    diag_path = exp_dir / f"swing_{family_key}_multiwindow_diagnostic.json"
    diag_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    result["diag_path"] = str(diag_path)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="波段策略探针 + 多窗口诊断")
    parser.add_argument("--family", default="trend_momentum",
                        choices=list(FAMILY_DEFS.keys()) + ["all"],
                        help="家族 key 或 all")
    parser.add_argument("--multiwindow", action="store_true", help="跑多窗口诊断")
    parser.add_argument("--leverage", type=float, default=10.0)
    parser.add_argument("--size-frac", type=float, default=0.10)
    parser.add_argument("--max-hold-bars", type=int, default=72)
    parser.add_argument("--stop-distance", type=float, default=0.03)
    parser.add_argument("--take-profit-distance", type=float, default=0.06)
    parser.add_argument("--n-windows", type=int, default=6)
    args = parser.parse_args(argv)

    families = list(FAMILY_DEFS.keys()) if args.family == "all" else [args.family]
    results = []
    for fam in families:
        print(f"\n=== {fam} ===", flush=True)
        if not args.multiwindow:
            r = run_swing_train_only_probe(
                fam, leverage=args.leverage, size_frac=args.size_frac,
                max_hold_bars=args.max_hold_bars,
                stop_distance=args.stop_distance,
                take_profit_distance=args.take_profit_distance,
            )
        else:
            r = run_swing_multiwindow_diagnostic(
                fam, n_windows=args.n_windows,
                leverage=args.leverage, size_frac=args.size_frac,
                max_hold_bars=args.max_hold_bars,
                stop_distance=args.stop_distance,
                take_profit_distance=args.take_profit_distance,
            )
        results.append(r)
        # 打印关键数字：lev5/10/20 是交易杠杆；oos_2x 是双倍成本压力。
        if "verdict" in r and "per_leverage" in r:
            print(f"  verdict={r['verdict']} (10x leverage, 2x-cost stress)", flush=True)
            for lk, lv in r["per_leverage"].items():
                m = lv["oos_2x"]
                print(
                    f"    {lk}: verdict={lv['verdict']} n={m['n_trades']} "
                    f"compound={m['scaled_total_return_compounded']:+.4f} "
                    f"scaled_sh={m['scaled_sharpe']} hit={m['scaled_hit_rate']}",
                    flush=True,
                )
        elif "verdict" in r:
            m = r["metrics"]["oos_2x_primary"]
            print(
                f"  verdict={r['verdict']} n={m['n_trades']} "
                f"compound={m['scaled_total_return_compounded']:+.4f} scaled_sh={m['scaled_sharpe']}",
                flush=True,
            )
        else:
            agg = r["aggregation"]
            print(f"  robust={agg['cross_regime_robust']} ok={agg['n_windows_ok']}/scaled+={agg['n_windows_scaled_positive']} sh+={agg['n_windows_scaled_sharpe_positive']} median={agg.get('median_scaled_2x_total_net')}", flush=True)
    print("\nDONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
