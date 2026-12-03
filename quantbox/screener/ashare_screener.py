"""A股每日多因子选股器 (波段风格: 找"低位启动"而非"高位接力")。

核心思想:
- 新闻热度是滞后指标 → 事件驱动的领先信号才有前瞻性(增持/回购/业绩预告/机构调研/龙虎榜机构)
- 反追高: 位置分(250日区间百分位)偏好20-70%的启动区, 惩罚>85%的高位股和短线暴涨股
- 相对强度(RS): 跑赢沪深300的才是真强, 普涨行情里不追平庸股
- 量能形态: 温和放量(1.3-3倍)是建仓特征, 爆量(>5倍)在高位是出货特征

流程:
1. 全市场快照 → 风险过滤(ST/低价/市值/流动性/暴涨)
2. 事件快照(一次性拉全市场事件, 不逐股请求)
3. 候选池逐只拉日线 → 技术面打分 + 事件分 + 位置调整
4. 输出Top N + 每只的入选理由和事件标签
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import pandas as pd

from quantbox import indicators as ind
from quantbox.core.models import Market
from quantbox.data import ashare
from quantbox.data.events import effective_weights
from quantbox.data.signal_defs import (
    SMART_MA60_TOL,
    SMART_MIN_EVENT,
    SMART_MOM5_MAX,
    SMART_POS_MAX,
)
from quantbox.research.smart_money import (
    SMART_MAX_PER_INDUSTRY,
    SmartCandidate,
    allocate_smart_positions,
    categories_of,
    dominant_category,
    max_per_category,
    select_smart_money,
    smart_veto,
)
from quantbox.config import get_config
from quantbox.data.store import DataStore

_cfg_screen = get_config().screen

# Single source of truth for the deterministic technical scorer.  Historical
# replay and the daily screener must not silently use stricter 140/160-bar
# prefilters than the scorer that actually produces the live ranking.
MIN_TECHNICAL_HISTORY_BARS = 120


@dataclass
class ScreenConfig:
    # ---- 风险过滤 ----
    min_price: float = field(default_factory=lambda: _cfg_screen.min_price)  # 低价股流动性差且退市风险高
    min_float_cap: float = field(default_factory=lambda: _cfg_screen.min_float_cap)  # 流通市值下限(30亿)
    max_float_cap: float = field(default_factory=lambda: _cfg_screen.max_float_cap)  # 上限(800亿), 太大弹性差
    min_amount: float = field(default_factory=lambda: _cfg_screen.min_amount)  # 当日成交额下限(1亿)
    exclude_boards: tuple = field(default_factory=lambda: _cfg_screen.exclude_boards)  # 默认排除北交所
    max_pct_60d: float = field(default_factory=lambda: _cfg_screen.max_pct_60d)  # 60日涨幅超60%的排除(追高风险)
    # ---- 因子筛选 ----
    top_n: int = field(default_factory=lambda: _cfg_screen.top_n)  # 输出前N名
    candidate_pool: int = field(default_factory=lambda: _cfg_screen.candidate_pool)  # 初筛后进入技术面分析的最大数量
    history_days: int = field(default_factory=lambda: _cfg_screen.history_days)
    # ---- 事件与消息面 ----
    with_events: bool = field(default_factory=lambda: _cfg_screen.with_events)  # 事件驱动信号(增持/回购/业绩预告/调研/龙虎榜/解禁)
    with_news: bool = field(default_factory=lambda: _cfg_screen.with_news)  # 对最终入选股票拉新闻热度加速度
    event_weight: float = field(default_factory=lambda: _cfg_screen.event_weight)  # 每1分事件分折算成综合分的倍数
    # ---- 聪明钱赛道 ----
    smart_min_score: float = SMART_MIN_EVENT  # 进入聪明钱榜的最低事件分(B7: 引用 signal_defs)
    smart_pool: int = field(default_factory=lambda: _cfg_screen.smart_pool)  # 聪明钱赛道最多分析的股票数
    smart_fetch_budget: int = field(default_factory=lambda: _cfg_screen.smart_fetch_budget)  # 聪明钱赛道最多新下载多少只日线(超出的跳过)


@dataclass
class ScreenResult:
    date: datetime
    picks: pd.DataFrame  # 主榜(=聪明钱榜, B1起从综合榜退役为legacy_combined)
    universe_size: int  # 全市场股票数
    after_risk_filter: int  # 风险过滤后剩余
    radar: dict | None = None  # 事件雷达(全市场视角)
    tracks: dict = field(default_factory=dict)  # 分道榜单 {key: {title, rows}}
    calibrated: bool = False  # 事件权重是否来自event-study校准
    notes: list[str] = field(default_factory=list)
    regime: dict | None = None  # B4: 大盘状态 {state, close_vs_ma200, vol_pct, advice}
    regime_gate: str = "open"  # P1-C: regime 闸门 open/closed(risk_off 时关闭, 聪明钱榜空仓观望)
    data_warnings: list[str] = field(default_factory=list)  # 数据降级警告(快照降级/事件源失败等), 影响榜单可信度

    def to_dict(self) -> dict:
        import json as _json

        # to_json往返: numpy标量转原生类型, NaN转null
        records = _json.loads(self.picks.to_json(orient="records", force_ascii=False))
        return {
            "date": self.date.strftime("%Y-%m-%d"),
            "universe_size": self.universe_size,
            "after_risk_filter": self.after_risk_filter,
            "picks": records,
            "tracks": self.tracks,
            "calibrated": self.calibrated,
            "radar": self.radar,
            "regime": self.regime,
            "regime_gate": self.regime_gate,
            "data_warnings": self.data_warnings,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# A股选股报告 {self.date:%Y-%m-%d}",
            "",
            f"- 全市场: {self.universe_size} 只",
            f"- 风险过滤后: {self.after_risk_filter} 只",
            f"- 最终入选: {len(self.picks)} 只",
            "",
        ]
        if self.data_warnings:
            lines.append("> ⚠ **数据降级警告(榜单可信度下降)**:")
            lines.extend(f"> - {w}" for w in self.data_warnings)
            lines.append("")
        if not self.picks.empty:
            show = self.picks.copy()
            if "float_cap" in show.columns and show["float_cap"].notna().any():
                show["float_cap"] = (show["float_cap"] / 1e8).round(1)
                show = show.rename(columns={"float_cap": "流通市值(亿)"})
            else:
                show = show.drop(columns=["float_cap"], errors="ignore")
            lines.append(show.to_markdown(index=False))
        for tr in self.tracks.values():
            rows = tr.get("rows") or []
            if not rows:
                continue
            lines.extend(["", f"## {tr['title']}", ""])
            lines.append(pd.DataFrame(rows).to_markdown(index=False))
        if self.radar and self.radar.get("sections"):
            lines.extend(["", "## 事件雷达", ""])
            for sec in self.radar["sections"]:
                lines.append(f"### {sec['title']}")
                rows = sec.get("rows") or []
                if rows:
                    df = pd.DataFrame(rows)
                    lines.append(df.to_markdown(index=False))
                lines.append("")
        if self.regime_gate == "closed":
            lines.extend(["", "> 🚫 **regime 闸门关闭**: 大盘 risk_off(跌破MA200), 聪明钱策略"
                          "**空仓观望**(建议仓位已归零); 下列个股仅供大盘修复后参考。", ""])
        if self.regime and self.regime.get("state") and self.regime["state"] != "unknown":
            r = self.regime
            lines.extend(["", "## 大盘状态", "",
                          f"- 状态: {r['state']} ({r['advice']})",
                          f"- regime 闸门: {self.regime_gate}",
                          f"- 沪深300偏离MA200: {r.get('close_vs_ma200', 0):+.1%}",
                          f"- 波动率分位: {r.get('vol_pct', 0):.0%}"])
        lines.extend(["", "> 仅供研究参考, 不构成投资建议"])
        return "\n".join(lines)


def _picks_frame_from_smart_rows(smart_rows: list[dict]) -> pd.DataFrame:
    """聪明钱行 -> 主 picks 表, 列结构对齐 legacy picks(供 CLI/面板/消息面块兼容)。

    血泪(2026-07-21 服务器): smart 行缺 event_tags 列, 消息面 cold_surge 分支
    picks.loc[..., "event_tags"] 赋值时 KeyError, 整日观察 fail-closed。
    """
    picks = pd.DataFrame(smart_rows).rename(columns={"detail": "reasons"})
    # 补齐 legacy picks 有但 smart 缺的列(tech_score/vol_ratio/float_cap/board 等)
    for col in ["tech_score", "vol_ratio", "float_cap", "board"]:
        if col not in picks.columns:
            picks[col] = None
    if "event_tags" not in picks.columns:
        picks["event_tags"] = ""
    return picks


class AShareScreener:
    def __init__(self, store: DataStore, config: ScreenConfig | None = None) -> None:
        self.store = store
        self.cfg = config or ScreenConfig()

    # ---------------- 第一层: 风险过滤 ----------------

    def risk_filter(self, spot: pd.DataFrame) -> pd.DataFrame:
        """按可用字段过滤；新浪完整适配器只缺60日涨幅，未知残缺源按列跳过。"""
        cfg = self.cfg
        df = spot.copy()
        df["board"] = df["symbol"].map(ashare.board_of)

        mask = (
            ~df["name"].map(ashare.is_st)
            & ~df["board"].isin(cfg.exclude_boards)
            & (df["close"] >= cfg.min_price)
        )
        if "float_cap" in df.columns:
            mask &= df["float_cap"].between(cfg.min_float_cap, cfg.max_float_cap)
        if "amount" in df.columns:
            mask &= df["amount"] >= cfg.min_amount
        if "pct_60d" in df.columns:
            mask &= df["pct_60d"].fillna(0) <= cfg.max_pct_60d
        # 排除破净且亏损的(pb<1且pe为负通常是基本面恶化)
        if {"pb", "pe_ttm"}.issubset(df.columns):
            mask &= ~((df["pb"] < 1) & (df["pe_ttm"] < 0))
        return df[mask].reset_index(drop=True)

    # ---------------- 第二层: 技术因子打分 ----------------

    @staticmethod
    def score_technical(df: pd.DataFrame, index_close: pd.Series | None = None) -> tuple[float, list[str], dict]:
        """对单只股票日线打分。返回(分数, 理由, 特征dict)。

        风格: 波段启动。奖励"趋势刚转好+位置不高+量能配合", 惩罚"高位+过热+爆量"。
        """
        if len(df) < MIN_TECHNICAL_HISTORY_BARS:
            return -1e9, [], {}
        close = df["close"]
        px = float(close.iloc[-1])
        score = 0.0
        reasons: list[str] = []

        ma20 = float(ind.sma(close, 20).iloc[-1])
        # MA60 序列下面算斜率还要用一次; 算两遍 rolling(60) 是纯浪费, 复用同一份
        # (同一次调用同一输入, 逐位相同)。
        ma60_series = ind.sma(close, 60)
        ma60 = float(ma60_series.iloc[-1])
        ma120 = float(ind.sma(close, 120).iloc[-1])

        # ---- 位置分: 250日区间百分位(核心反追高因子) ----
        lookback = close.tail(250)
        lo, hi = float(lookback.min()), float(lookback.max())
        pos = (px - lo) / (hi - lo) if hi > lo else 0.5
        if 0.20 <= pos <= 0.70:
            score += 20
            reasons.append(f"位置{pos:.0%}(启动区)")
        elif pos < 0.20:
            score += 5  # 太低说明还在下降通道, 只轻微加分
        elif pos > 0.85:
            score -= 20  # 高位股: 上涨最肥的一段已经走完

        # ---- 趋势分: 均线结构 ----
        if px > ma20 > ma60 > ma120:
            score += 22
            reasons.append("均线多头排列")
        elif px > ma20 > ma60:
            score += 12
            reasons.append("站上MA20/60")
        elif px < ma60:
            score -= 10  # 中期趋势向下不碰

        # MA60斜率: 趋势刚拐头的比走了很久的好(复用上面已算好的 ma60_series)
        ma60_slope = float(ma60_series.iloc[-1] / ma60_series.iloc[-10] - 1) if len(ma60_series) >= 10 else 0
        if 0 < ma60_slope <= 0.04:
            score += 8
            reasons.append("MA60刚拐头")

        # ---- 动量分: 中期温和上涨, 短期严禁暴涨(反追高) ----
        mom20 = float(ind.momentum(close, 20).iloc[-1])
        mom5 = float(ind.momentum(close, 5).iloc[-1])
        if 0.03 <= mom20 <= 0.20:
            score += 15
            reasons.append(f"20日{mom20:+.0%}")
        elif mom20 > 0.30:
            score -= 10
        if mom5 > 0.15:
            score -= 15  # 5日涨15%+, 大概率短线过热
        elif mom5 < -0.08:
            score -= 8  # 短线破位

        # ---- 相对强度: 跑赢沪深300才算真强 ----
        if index_close is not None and len(index_close) >= 21:
            idx_mom20 = float(index_close.iloc[-1] / index_close.iloc[-21] - 1)
            rs = mom20 - idx_mom20
            if rs > 0.03:
                score += 12
                reasons.append(f"RS+{rs:.0%}")
            elif rs < -0.03:
                score -= 8
        else:
            rs = None

        # ---- 量能分: 温和放量好, 高位爆量坏 ----
        vol5 = float(df["volume"].tail(5).mean())
        vol20 = float(df["volume"].iloc[-25:-5].mean())
        vol_ratio = vol5 / vol20 if vol20 > 0 else 1.0
        if 1.3 <= vol_ratio <= 3.0:
            score += 12
            reasons.append(f"温和放量{vol_ratio:.1f}x")
        elif vol_ratio > 5.0 and pos > 0.7:
            score -= 12  # 高位爆量=派发嫌疑
        elif vol_ratio < 0.6:
            score -= 5  # 缩量到没人玩

        # ---- 低位放量启动形态(加分项): 位置低 + 突破20日高点 + 放量 ----
        high20_prev = float(close.iloc[-21:-1].max()) if len(close) >= 21 else px
        if pos <= 0.55 and px >= high20_prev and vol_ratio >= 1.3:
            score += 15
            reasons.append("低位放量突破")

        # ---- 过热惩罚 ----
        rsi14 = float(ind.rsi(close, 14).iloc[-1])
        if rsi14 > 78:
            score -= 12
        elif 45 <= rsi14 <= 68:
            score += 6

        # MACD零上金叉(确认信号, 小权重)。只用 dif/dea, 不需要 hist ——
        # 直接按 ind.macd 的定义算这两条, 省掉一次 Series 减法+乘法(逐位相同)。
        dif = ind.ema(close, 12) - ind.ema(close, 26)
        dea = ind.ema(dif, 9)
        if dif.iloc[-1] > dea.iloc[-1] and dif.iloc[-1] > 0:
            score += 6
            reasons.append("MACD零上金叉")

        # 波动惩罚: 近20日日波动过大(妖股/情绪票)
        volatility = float(close.pct_change().tail(20).std())
        if volatility > 0.045:
            score -= 12

        # ATR(14): 最近14根K线的真实波幅均值, 供 ATR2.5 跟踪止损参考位计算
        # 口径与 screen_backtest.py atr2.5 离场规则一致(B10消融验证最优)
        atr14 = 0.0
        if "high" in df.columns and "low" in df.columns and len(df) >= 15:
            full = df.iloc[-15:]
            tr = pd.concat([
                full["high"] - full["low"],
                (full["high"] - full["close"].shift(1)).abs(),
                (full["low"] - full["close"].shift(1)).abs(),
            ], axis=1).max(axis=1)
            atr14 = float(tr.iloc[1:].mean()) if len(tr) > 1 else 0.0
        # ATR2.5 跟踪止损位: 以近期最高收盘(20日内)为锚 - 2.5*ATR
        high_close20 = float(close.tail(20).max()) if len(close) >= 20 else px
        atr_trail = round(high_close20 - 2.5 * atr14, 2) if atr14 > 0 else None

        features = {
            "pos_250d": round(pos, 3),
            "mom20": round(mom20, 4),
            "mom5": round(mom5, 4),
            "rs20": round(rs, 4) if rs is not None else None,
            "vol_ratio": round(vol_ratio, 2),
            "rsi14": round(rsi14, 1),
            # 操作建议分类用的参考价位
            "px": round(px, 2),
            "ma10": round(float(ind.sma(close, 10).iloc[-1]), 2),
            "ma20": round(ma20, 2),
            "ma60": round(ma60, 2),
            "ma60_slope": round(ma60_slope, 4),
            "high20_prev": round(high20_prev, 2),
            # ATR2.5 跟踪止损参考位(B10消融验证: 收益+14.3%最高/回撤-6.5%改善/不增交易次数)
            "atr14": round(atr14, 3) if atr14 > 0 else None,
            "atr_trail": atr_trail,
            # 近20日日收益率标准差, 供智能仓位计算(高波动->降仓位)
            "volatility": round(volatility, 4),
        }
        return score, reasons, features

    # ---------------- 操作建议分类 ----------------

    @staticmethod
    def classify_action(feats: dict, event_score: float, event_tags: str) -> tuple[str, str]:
        """基于量化特征给出操作分类和参考位。规则透明, 仅供研究参考。

        分类: 短线关注(5-15交易日) / 中线跟踪(1-3月) / 观望 / 回避

        B10 离场规则消融验证(2025-07~2026-07, smart配置):
        - 跌破20日线止损: 收益+10.9% vs 无规则+13.4%, 频繁止损(128笔vs98)吃手续费 -> 降为"参考位"非严格止损
        - 跌破60日线离场: 回撤改善-5.7% vs -6.8%, 收益略降+12.1% -> 保留为中线离场参考
        - ATR2.5跟踪止损: 收益+14.3%(最高)+回撤-6.5%改善+交易次数不增(99笔) -> 已写入默认文案(主推荐)
        """
        px = feats["px"]
        ma10, ma20, ma60 = feats["ma10"], feats["ma20"], feats["ma60"]
        pos, mom5, mom20 = feats["pos_250d"], feats["mom5"], feats["mom20"]
        rsi, vr, slope = feats["rsi14"], feats["vol_ratio"], feats["ma60_slope"]
        tags = event_tags or ""
        # ATR2.5 跟踪止损位(B10消融验证最优, 优先于均线止损作为主参考位)
        atr_trail = feats.get("atr_trail")

        has_neg_event = event_score <= -3 or (("解禁" in tags or "减持" in tags) and event_score < 0)
        if has_neg_event:
            return "回避", "负面事件主导(解禁/减持), 等事件落地再看"
        if mom5 > 0.12 or rsi > 75:
            return "观望", f"短线过热(5日{mom5:+.0%}/RSI{rsi:.0f}), 回踩10日线{ma10:.2f}企稳再评估"
        if px >= feats["high20_prev"] and vr >= 1.3 and pos <= 0.75:
            trail_txt = f", ATR2.5跟踪止损{atr_trail:.2f}(回测最优)" if atr_trail else ""
            return "短线关注", f"刚突破平台且放量, 观察5-15个交易日{trail_txt}"
        if px > ma20 > ma60 and slope > 0 and (event_score >= 3 or 0.03 <= mom20 <= 0.25):
            trail_txt = f", ATR2.5跟踪止损{atr_trail:.2f}(回测最优)" if atr_trail else f", 参考离场位{ma60:.2f}(60日线)"
            return "中线跟踪", f"趋势结构完整{'+事件催化' if event_score >= 3 else ''}{trail_txt}, 周期1-3个月"
        if px > ma20 > ma60:
            if px > ma20 * 1.06:
                return "观望", f"多头结构但偏离20日线较远, 等回踩{ma20:.2f}附近"
            trail_txt = f", ATR2.5跟踪止损{atr_trail:.2f}" if atr_trail else f", 离场位{ma60:.2f}(60日线)"
            return "中线跟踪", f"多头结构, 参考位{ma20:.2f}(20日线){trail_txt}"
        return "观望", f"信号不完整, 等待站稳20日线{ma20:.2f}"

    # ---------------- 智能仓位建议 ----------------

    @staticmethod
    def apply_regime_gate(rows: list[dict], regime_state: str | None) -> str:
        """P1-C regime 闸门: 大盘 risk_off(跌破MA200)时聪明钱策略空仓观望。

        与回测 smart_regime 口径一致(已过 qeval holdout 确认: 夏普 0.99->1.26, 回撤
        -12%->-10.5%)。榜单保留供观察, 但建议仓位归零、动作改"空仓观望"、标注闸门关闭。
        只有明确 risk_off 才关闸; unknown/neutral/risk_on 不误伤。返回闸门状态 open/closed。
        """
        if regime_state != "risk_off":
            return "open"
        for r in rows:
            r["suggested_pos"] = 0.0
            r["gate"] = "closed"
            r["action"] = "空仓观望"
            n = "regime闸门关闭(大盘跌破MA200, 弱市空仓)"
            r["action_note"] = f"{n}; {r['action_note']}" if r.get("action_note") else n
        return "closed"

    @staticmethod
    def suggest_positions(rows: list[dict], regime_state: str | None) -> list[dict]:
        """对一批榜单股票算建议仓位%(手动执行, 非自动下单)。

        公式: pos% = rank_pct × (1/vol_norm) × regime_coef × MAX_SINGLE
        - rank_pct: 榜内 score 排名百分位(0-1), 高分给更大仓位
        - vol_norm: 波动率归一化(1/vol 后再归一), 低波动给更大仓位
        - regime_coef: risk_on=1.0 / neutral=0.7 / risk_off=0.3
        - MAX_SINGLE: 单股上限 risk_on=15% / 其他=10%
        约束: 同行业合计不超过 30%(risk_on) / 20%(其他), 超限按 rank 等比缩放。

        rows: 每行需含 score(数值) / volatility(可空) / industry(可空)
        返回: 每行加 suggested_pos(float 0-100) 字段的新列表(不修改原行)。
        """
        return allocate_smart_positions(rows, regime_state)

    # ---------------- 轻量特征(聪明钱/预增赛道的反追高否决用) ----------------

    @staticmethod
    def _stale(hist: pd.DataFrame | None, index_close: pd.Series | None) -> bool:
        """日线缓存是否过旧, 不能直接拿来算 mom5/位置做否决判断。

        以指数最新交易日为基准(比"距今天数"更能容忍长假), 落后3天以上视为
        过期; 指数不可用时退化为距今10天。停牌股会反复触发重拉, 由预算兜底。
        """
        if hist is None or len(hist) < 70:
            return True
        last = hist.index[-1]
        if index_close is not None and len(index_close) > 0:
            return bool(last < index_close.index[-1] - pd.Timedelta(days=3))
        return (pd.Timestamp.now() - last).days > 10

    @staticmethod
    def light_feats(df: pd.DataFrame, index_close: pd.Series | None = None) -> dict | None:
        if df is None or len(df) < 70:
            return None
        close = df["close"]
        px = float(close.iloc[-1])
        lookback = close.tail(250)
        lo, hi = float(lookback.min()), float(lookback.max())
        pos = (px - lo) / (hi - lo) if hi > lo else 0.5
        ma60 = float(ind.sma(close, 60).iloc[-1])
        mom5 = float(ind.momentum(close, 5).iloc[-1]) if len(close) >= 6 else 0.0
        mom20 = float(ind.momentum(close, 20).iloc[-1]) if len(close) >= 21 else 0.0
        rs = None
        if index_close is not None and len(index_close) >= 21:
            rs = mom20 - float(index_close.iloc[-1] / index_close.iloc[-21] - 1)
        return {
            "pos_250d": round(pos, 3),
            "mom5": round(mom5, 4),
            "rs20": round(rs, 4) if rs is not None else None,
            "above_ma60": px >= ma60 * SMART_MA60_TOL,
        }

    # ---------------- PIT快照 ----------------

    def _save_pit_snapshot(
        self,
        spot: pd.DataFrame,
        risk_pool: pd.DataFrame,
        *,
        snapshot_date: datetime | None = None,
        now: datetime | None = None,
    ) -> bool:
        """每日把全市场快照落盘 data/pit/spot_YYYYMMDD.parquet (同日覆盖)。

        选股回测最大的缺陷是股票池只有"今天还活着"的股票(幸存者偏差),
        且无法回溯历史ST状态/流通市值/成交额。从今天起逐日积累点时
        (point-in-time)快照, 未来 screen-backtest 即可用真实历史池重建
        风险过滤(见 ROADMAP.md P0)。

        数据质量守卫: 数据源降级/未刷新时(新浪偶发返回 close/amount 全 0),
        快照会记录空的可交易池, 落盘反而污染 PIT 历史(那天回测选不出票)。
        故仅在数据健康时落盘: 过半标的 close>0 且风控通过数>0。返回是否已落盘。

        时间守卫: 当日快照只有收盘后才代表收盘价, 盘中采集一律拒写(见下方注释)。
        ``now`` 只为测试注入时钟, 生产调用点不传。
        """
        from pathlib import Path

        n = len(spot)
        valid_close = int((spot["close"] > 0).sum()) if n and "close" in spot.columns else 0
        passed = len(risk_pool)
        if n == 0 or valid_close < n * 0.5 or passed == 0:
            print(
                f"  (PIT快照跳过: 数据降级/未刷新 — 有效close {valid_close}/{n}, "
                f"风控通过 {passed} 只; 不落盘以免污染PIT历史)"
            )
            return False

        captured = now or datetime.now()
        market_day = snapshot_date or captured
        market_day_date = market_day.date() if isinstance(market_day, datetime) else market_day
        from quantbox.production.ashare_observer import (  # noqa: PLC0415 - 避免模块级循环导入
            PREOPEN_CAPTURE_MODE,
            SAME_DAY_CAPTURE_MODE,
            SAME_DAY_CLOSE_CUTOFF,
        )

        if captured.date() == market_day_date:
            # 当日快照只有在收盘之后才代表收盘价。盘中（开盘到 15:10）落盘等于把盘中价
            # 贴成收盘 PIT：2026-11-26 14:54:57 那次开机补跑就是这么产生的，校验侧只看
            # sidecar 的 closed=true 也查不出来。这里在写入侧先挡住。
            if captured.time() < SAME_DAY_CLOSE_CUTOFF:
                print(
                    f"  (PIT快照拒绝: 当日尚未收盘 — 采集 {captured:%H:%M:%S} < "
                    f"{SAME_DAY_CLOSE_CUTOFF:%H:%M}; 盘中快照不得冒充收盘 PIT)"
                )
                return False
        folder = Path(self.store.root) / "pit"
        folder.mkdir(parents=True, exist_ok=True)
        snap = spot.copy()
        snap["is_st"] = snap["name"].map(ashare.is_st)
        snap["board"] = snap["symbol"].map(ashare.board_of)
        snap["passed_risk_filter"] = snap["symbol"].isin(set(risk_pool["symbol"]))
        snap["snapshot_at"] = captured.isoformat(timespec="seconds")
        path = folder / f"spot_{market_day:%Y%m%d}.parquet"
        tmp = path.with_suffix(path.suffix + ".tmp")
        snap.to_parquet(tmp)
        tmp.replace(path)
        from quantbox.data.sync_manifest import write_dataset_sidecar

        sources = sorted(set(snap.get("spot_source", pd.Series(dtype=str)).dropna().astype(str)))
        qualities = sorted(set(snap.get("snapshot_quality", pd.Series(dtype=str)).dropna().astype(str)))
        write_dataset_sidecar(path, {
            "dataset": "ashare_pit",
            "schema_version": 1,
            "date": market_day.strftime("%Y%m%d"),
            "row_count": int(len(snap)),
            "min_timestamp": captured.isoformat(timespec="seconds"),
            "max_timestamp": captured.isoformat(timespec="seconds"),
            "closed": True,
            "audit_passed": True,
            "metadata": {
                "universe": int(n),
                "valid_close": int(valid_close),
                "passed_risk_filter": int(passed),
                "spot_sources": sources,
                "snapshot_qualities": qualities,
                "captured_at": captured.isoformat(timespec="seconds"),
                "market_date": market_day.strftime("%Y-%m-%d"),
                "capture_mode": (
                    SAME_DAY_CAPTURE_MODE
                    if captured.date() == market_day_date
                    else PREOPEN_CAPTURE_MODE
                ),
                "quality_claim": "pit_snapshot_guard_passed",
            },
        })
        print(f"  PIT快照: {path.name} ({len(snap)} 只, 风控通过 {passed} 只)")
        return True

    def snapshot_pit(self, *, snapshot_date: datetime | None = None) -> dict:
        """轻量 PIT 快照: 只拉全市场 spot + 风险过滤 + 落盘, 不做评分/事件/ML/新闻。

        供每日定时任务调用, 为未来"无幸存者偏差"的回测逐日积累点时(point-in-time)数据。
        比完整 run() 快得多、网络故障点少(只依赖 ashare.fetch_spot, 有新浪 fallback),
        因此更适合无人值守的每日自动落盘。数据降级时不落盘(见 _save_pit_snapshot 守卫)。
        返回 {ok, path, universe, passed, date}。
        """
        from pathlib import Path

        print("拉取全市场快照(轻量 PIT)...")
        spot = ashare.fetch_spot()
        if spot.empty:
            print("⚠ 全市场快照不可用(东财+新浪均被拦截), 未落 PIT 快照")
            return {"ok": False, "reason": "spot_unavailable", "universe": 0, "passed": 0}
        universe_size = len(spot)
        risk_pool = self.risk_filter(spot)
        print(f"风险过滤: {universe_size} -> {len(risk_pool)}")
        market_day = snapshot_date or datetime.now()
        saved = self._save_pit_snapshot(spot, risk_pool, snapshot_date=market_day)
        if not saved:
            return {
                "ok": False,
                "reason": "degraded_data",
                "universe": universe_size,
                "passed": len(risk_pool),
            }
        path = Path(self.store.root) / "pit" / f"spot_{market_day:%Y%m%d}.parquet"
        return {
            "ok": True,
            "path": str(path),
            "universe": universe_size,
            "passed": len(risk_pool),
            "date": f"{market_day:%Y%m%d}",
        }

    # ---------------- 主流程 ----------------

    def run(
        self,
        refresh_history: bool = True,
        *,
        report_date: datetime | None = None,
    ) -> ScreenResult:
        from quantbox.data.events import effective_weights, load_calibrated_weights

        cfg = self.cfg
        weights = effective_weights()
        calibrated = bool(load_calibrated_weights())
        if calibrated:
            print("事件权重: 使用event-study校准值 (reports/event_weights.json)")

        print("拉取全市场快照...")
        spot = ashare.fetch_spot()
        universe_size = len(spot)

        # 数据降级检测: 快照降级直接影响风险过滤与候选质量, 需在榜单上醒目标注
        data_warnings: list[str] = []
        # 冠军闸门(点1): 无有效冠军时醒目提示——榜单为"研究观察", 非经验证的推荐
        from quantbox.research import registry as _reg
        if not _reg.has_valid_champion("screener"):
            data_warnings.append(
                "无经验证的冠军策略(champion.json 无 screener 冠军): 本榜单仅为研究观察, "
                "非经深数据/成本/holdout 验证的推荐, 请勿据此直接交易或据仓位建议下单"
            )
        if spot.empty:
            # 全市场快照完全拿不到(两源皆挂): 优雅退出, 不再往下走(否则 sort_values("amount") 会因缺列崩溃)
            data_warnings.append("全市场快照不可用(东财+新浪均被拦截), 无候选股, 结果不可信——请检查网络/代理后重试")
            print("⚠ 全市场快照不可用, 本次选股无候选(数据源降级)")
            return ScreenResult(
                date=report_date or datetime.now(),
                picks=pd.DataFrame(),
                universe_size=0,
                after_risk_filter=0,
                data_warnings=data_warnings,
            )
        spot_source = (
            str(spot["spot_source"].iloc[0])
            if "spot_source" in spot.columns and not spot.empty
            else "unknown"
        )
        if spot_source == "sina":
            data_warnings.append(
                "快照降级到新浪完整适配器: 市值/PE/PB/换手字段已保留, "
                "但新浪不提供60日涨幅, 仅跳过60日追高过滤; 榜单可信度仍低于东财完整快照"
            )
        elif "float_cap" not in spot.columns:
            data_warnings.append(
                "快照来源未知且缺市值/PE/换手字段, 风险过滤退化"
                "(流通市值/破净/60日涨幅条件被跳过), 榜单可信度下降"
            )

        risk_pool = self.risk_filter(spot)
        after_risk = len(risk_pool)
        print(f"风险过滤: {universe_size} -> {after_risk}")

        # ---- PIT快照: 为未来无幸存者偏差的回测逐日积累点时数据 ----
        try:
            self._save_pit_snapshot(spot, risk_pool, snapshot_date=report_date)
        except Exception as exc:  # noqa: BLE001 快照失败不影响选股
            print(f"  (PIT快照保存失败: {exc})")

        # ---- 事件快照: 一次性拉全市场事件源(不逐股请求) ----
        snap = None
        radar = None
        event_feat_all = None
        if cfg.with_events:
            from quantbox.data.events import EventSnapshot

            print("拉取事件快照(增持/回购/业绩预告/调研/大宗/解禁/龙虎榜)...")
            snap = EventSnapshot.collect(verbose=True)
            radar = snap.radar(top=12)
            # 事件源大面积失败时事件分不完整, 聪明钱榜(纯事件驱动)首当其冲
            if snap.failures and len(snap.failures) >= 3:
                data_warnings.append(
                    f"{len(snap.failures)} 个事件源失败({', '.join(snap.failures[:5])}"
                    f"{'...' if len(snap.failures) > 5 else ''}), 事件分不完整, 聪明钱/预增榜可信度下降"
                )
            # 事件特征对整个风险过滤后的池子算(聪明钱赛道要全市场视野)
            event_feat_all = snap.features_for(risk_pool["symbol"].tolist(), weights=weights)

        # 按成交额降序取前N进入技术面分析, 控制数据拉取量
        candidates = (
            risk_pool.sort_values("amount", ascending=False)
            .head(cfg.candidate_pool)
            .reset_index(drop=True)
        )
        print(f"技术面分析候选池: {len(candidates)} 只 (按成交额取前{cfg.candidate_pool})")

        # ---- 指数日线(相对强度基准) ----
        # B3: RS 分市值基准——拉沪深300/中证500/中证1000, 按个股 float_cap 选
        index_closes: dict[str, pd.Series] = {}
        for sym_idx, code in [("hs300", "sh000300"), ("zz500", "sh000905"), ("zz1000", "sh000852")]:
            try:
                idx_df = ashare.fetch_index_daily(code, bars=80)
                if not idx_df.empty:
                    index_closes[sym_idx] = idx_df["close"]
            except Exception:
                pass
        # 默认基准: 沪深300(其他拉取失败时回退)
        index_close = index_closes.get("hs300")

        # B4: 大盘 regime 闸门(用沪深300日线判断牛熊)
        # 注意: 上面的 index_close 只拉了 80 根(供 RS 基准用), regime 需 >=210 根。
        # 必须先拉长历史(600根)再判断 len, 不能用 80 根的 index_close 做 >=210 门槛
        # (否则 80<210 永远进不去, 重拉逻辑成死代码, regime 恒为 None)。
        regime = None
        try:
            from quantbox.research.regime import detect as _detect_regime
            idx_full = index_close
            if idx_full is None or len(idx_full) < 250:
                try:
                    idx_full_df = ashare.fetch_index_daily("sh000300", bars=600)
                    if not idx_full_df.empty:
                        idx_full = idx_full_df["close"]
                except Exception:  # noqa: BLE001 长历史拉取失败用短历史兜底
                    pass
            if idx_full is not None and len(idx_full) >= 210:
                regime = _detect_regime(idx_full)
                if regime.get("state") != "unknown":
                    print(f"大盘状态: {regime['state']} ({regime['advice']})")
        except Exception as exc:  # noqa: BLE001 regime 失败不阻塞选股
            print(f"  (regime 判断失败: {exc})")

        def _pick_index(float_cap) -> pd.Series | None:
            """B3: 按流通市值选 RS 基准(>500亿→300, 100-500亿→500, <100亿→1000)。"""
            if float_cap is None or pd.isna(float_cap):
                return index_close  # 缺市值字段统一用沪深300
            fc = float(float_cap)
            if fc > 5e10:  # >500亿
                return index_closes.get("hs300", index_close)
            if fc > 1e10:  # 100-500亿
                return index_closes.get("zz500", index_close)
            return index_closes.get("zz1000", index_close)

        # B3: 行业映射(榜单加行业列 + 每行业限额)
        industry_map: dict[str, str] = {}
        try:
            from quantbox.data.industry import industry_of
            industry_map = industry_of(risk_pool["symbol"].tolist() if hasattr(risk_pool, "columns") else [])
            if industry_map:
                print(f"行业映射: {len(industry_map)} 只覆盖")
        except Exception as exc:  # noqa: BLE001 行业失败不阻塞选股
            print(f"  (行业映射失败, 榜单行业列显示'-': {exc})")

        start = datetime.now() - timedelta(days=int(cfg.history_days * 1.6))

        def _get_hist(symbol: str, allow_fetch: bool) -> pd.DataFrame | None:
            if refresh_history and allow_fetch:
                return self.store.update(Market.ASHARE, symbol, "1d", start=start)
            return self.store.load(Market.ASHARE, symbol, "1d")

        # A5: 候选池日线并发拉取(HTTP IO, 线程池提速), 结果存 dict 后串行打分(避免共享状态)
        candidate_syms = [r["symbol"] for _, r in candidates.iterrows()]
        hist_cache: dict[str, pd.DataFrame | None] = {}
        from concurrent.futures import ThreadPoolExecutor
        import threading as _th
        _nworkers = get_config().data_source.max_workers
        sem = _th.Semaphore(get_config().data_source.same_source_semaphore)  # 同源限流防封

        def _fetch_one(sym: str) -> tuple[str, pd.DataFrame | None]:
            with sem:
                try:
                    return sym, _get_hist(sym, allow_fetch=True)
                except Exception:  # noqa: BLE001 单只失败不阻塞
                    return sym, None

        print(f"并发拉取 {len(candidate_syms)} 只候选日线({_nworkers}线程)...")
        batch_scope = ashare.daily_fetch_batch() if refresh_history else nullcontext()
        with batch_scope:
            with ThreadPoolExecutor(max_workers=_nworkers) as ex:
                for sym, df in ex.map(_fetch_one, candidate_syms):
                    hist_cache[sym] = df

        rows = []
        for i, row in candidates.iterrows():
            symbol = row["symbol"]
            try:
                hist = hist_cache.get(symbol)
                if hist is None or len(hist) < MIN_TECHNICAL_HISTORY_BARS:
                    continue
                # B3: 按该股 float_cap 选 RS 基准(中小票对标中证500/1000更公平)
                idx_close_sym = _pick_index(row.get("float_cap"))
                score, reasons, feats = self.score_technical(
                    hist.tail(cfg.history_days), index_close=idx_close_sym
                )
                if score <= 0 or not reasons:
                    continue

                # ---- 事件分融合 ----
                event_score = 0.0
                event_tags = ""
                if event_feat_all is not None and symbol in event_feat_all.index:
                    ef = event_feat_all.loc[symbol]
                    event_score = float(ef["event_score"])
                    event_tags = str(ef["event_tags"])
                    # 人气榜位置调整: 高位+人气榜前50 = 烂大街(反向); 低位+飙升榜 = 关注度刚启动
                    pos = feats.get("pos_250d", 0.5)
                    if int(ef["hot_rank"]) <= 50 and pos > 0.7:
                        event_score += weights.get("hot_crowded", -2.0)
                        event_tags = (event_tags + " | " if event_tags else "") + "高位人气股(拥挤)"
                    elif int(ef["hot_up_rank"]) <= 100 and pos < 0.6:
                        event_score += weights.get("attention_surge", 1.5)
                        event_tags = (event_tags + " | " if event_tags else "") + "关注度飙升"

                total = score + event_score * cfg.event_weight
                action, action_note = self.classify_action(feats, event_score, event_tags)
                rows.append(
                    {
                        "symbol": symbol,
                        "name": row["name"],
                        "close": row["close"],
                        "score": round(total, 1),
                        "tech_score": round(score, 1),
                        "event_score": round(event_score, 1),
                        "pos_250d": feats.get("pos_250d"),
                        "rs20": feats.get("rs20"),
                        "vol_ratio": feats.get("vol_ratio"),
                        "float_cap": row.get("float_cap"),
                        "board": row["board"],
                        "industry": industry_map.get(symbol, "-"),
                        "action": action,
                        "action_note": action_note,
                        "reasons": " | ".join(reasons),
                        "event_tags": event_tags,
                    }
                )
            except Exception as exc:  # noqa: BLE001 单只失败不中断全场扫描
                print(f"  {symbol} 分析失败: {exc}")
            if (i + 1) % 50 == 0:
                print(f"  进度 {i + 1}/{len(candidates)}")

        scored = pd.DataFrame(rows)
        legacy_combined = scored
        if not legacy_combined.empty:
            legacy_combined = legacy_combined.sort_values("score", ascending=False).head(cfg.top_n)
            legacy_combined = legacy_combined.reset_index(drop=True)

        # ---- 分道榜单 ----
        tracks: dict = {}
        if not scored.empty:
            tech_rows = scored.sort_values("tech_score", ascending=False).head(cfg.top_n)
            tracks["tech"] = {
                "title": "技术启动榜 (纯技术面, 不含事件分)",
                "rows": [
                    {
                        "symbol": r["symbol"], "name": r["name"], "close": r["close"],
                        "score": r["tech_score"], "pos_250d": r["pos_250d"],
                        "rs20": r["rs20"], "action": r["action"],
                        "action_note": r["action_note"], "detail": r["reasons"],
                        "industry": r.get("industry", "-"),
                    }
                    for _, r in tech_rows.iterrows()
                ],
            }
        if snap is not None and event_feat_all is not None:
            tracks["smart"] = self._build_smart_track(
                risk_pool, event_feat_all, index_close, refresh_history, industry_map
            )
            tracks["forecast"] = self._build_forecast_track(
                snap, risk_pool, index_close, refresh_history, industry_map
            )
            # 智能仓位建议: 对聪明钱榜按 score×1/波动率×regime 系数算建议仓位%
            smart_regime = (regime or {}).get("state") if regime else None
            if tracks["smart"].get("rows"):
                tracks["smart"]["rows"] = self.suggest_positions(
                    tracks["smart"]["rows"], smart_regime
                )
                # P1-C regime 闸门(与回测 smart_regime 口径一致, 已过 qeval holdout 确认)
                self.apply_regime_gate(tracks["smart"]["rows"], smart_regime)

        # ---- ML排序榜(有训练好的模型时) ----
        try:
            from quantbox.research.ml_ranker import MODEL_PATH, score_today

            if MODEL_PATH.exists():
                ev_s = event_feat_all["event_score"] if event_feat_all is not None else None
                rel_s = event_feat_all["release_ratio"] if event_feat_all is not None else None
                ml_rows = score_today(
                    candidates, self.store, index_close, ev_s, rel_s, top_n=cfg.top_n,
                    event_features=event_feat_all,
                )
                if ml_rows:
                    # 冠军闸门(点1): 无有效 ML 冠军时, 不得当成"经验证/回测最优"展示,
                    # 只标为研究观察(旧失效模型文件仍在磁盘, 不能因文件存在就自动当有效冠军)。
                    _ml_valid = _reg.has_valid_champion("ml")
                    tracks["ml"] = {
                        "title": (
                            "ML排序榜 (LightGBM 25因子, 预测未来5日截面分位)"
                            if _ml_valid else
                            "ML排序榜 [⚠ 未验证-无有效ML冠军, 仅研究观察, 勿据此交易]"
                        ),
                        "rows": ml_rows,
                        "unvalidated": not _ml_valid,
                    }
                    print(f"ML排序榜: {len(ml_rows)} 只" + ("" if _ml_valid else " [未验证-无有效冠军]"))
        except Exception as exc:  # noqa: BLE001 ML榜失败不影响主流程
            print(f"  (ML排序跳过: {exc})")

        # ---- 主榜=picks: 改用聪明钱榜(B1起综合榜退役为legacy_combined) ----
        # 聪明钱榜无行时回退空表, 列结构对齐原picks(供CLI/面板兼容)
        smart_rows = (tracks.get("smart") or {}).get("rows") or []
        if smart_rows:
            picks = _picks_frame_from_smart_rows(smart_rows)
        else:
            picks = pd.DataFrame(columns=[
                "symbol", "name", "close", "score", "tech_score", "event_score",
                "pos_250d", "rs20", "vol_ratio", "float_cap", "board",
                "action", "action_note", "reasons", "event_tags",
            ])

        # ---- 综合榜退役为 legacy_combined(回测证伪: 12个月-8.3% vs 聪明钱+15.2%, 仅存档) ----
        if not legacy_combined.empty:
            tracks["legacy_combined"] = {
                "title": "综合榜 (已被回测证伪: 12个月-8.3% vs 聪明钱+15.2%, 仅存档)",
                "rows": [
                    {
                        "symbol": r["symbol"], "name": r["name"], "close": r["close"],
                        "score": r["score"], "tech_score": r["tech_score"],
                        "event_score": r["event_score"], "pos_250d": r["pos_250d"],
                        "rs20": r["rs20"], "action": r["action"],
                        "action_note": r["action_note"], "detail": r["reasons"],
                        "event_tags": r.get("event_tags", ""),
                    }
                    for _, r in legacy_combined.iterrows()
                ],
            }

        # ---- 消息面: 只对最终入选的股票拉新闻热度加速度(控制请求量) ----
        if cfg.with_news and not picks.empty:
            from quantbox.data.news import news_heat

            print("拉取入选股票消息面...")
            heats = []
            misses = 0
            for i, sym in enumerate(picks["symbol"]):
                # 前2只全部失败视为接口不可用(代理拦截), 跳过剩余避免浪费时间
                if misses >= 2 and i == misses:
                    print("  个股新闻接口不可用, 跳过消息面")
                    heats.extend(
                        {"news_count": 0, "latest_news": "", "heat_accel": None, "cold_surge": False}
                        for _ in range(len(picks) - len(heats))
                    )
                    break
                try:
                    h = news_heat(sym, days=3)
                except Exception:
                    h = {"news_count": 0, "latest_news": "", "heat_accel": None, "cold_surge": False}
                if not h["latest_news"]:
                    misses += 1
                heats.append(h)
            picks["news_count"] = [h["news_count"] for h in heats]
            picks["latest_news"] = [h["latest_news"] for h in heats]
            picks["heat_accel"] = [h.get("heat_accel") for h in heats]
            picks["cold_surge"] = [bool(h.get("cold_surge")) for h in heats]
            # 冷门股突发关注 = 最领先的消息形态, 直接加到综合分并重排
            if picks["cold_surge"].any():
                picks.loc[picks["cold_surge"], "score"] += weights.get("cold_surge", 8.0)
                picks.loc[picks["cold_surge"], "event_tags"] = picks.loc[
                    picks["cold_surge"], "event_tags"
                ].map(lambda t: (t + " | " if t else "") + "冷门股突发关注")
                picks = picks.sort_values("score", ascending=False).reset_index(drop=True)

        if data_warnings:
            print("⚠ 数据降级警告(榜单可信度下降):")
            for w in data_warnings:
                print(f"  - {w}")

        return ScreenResult(
            date=report_date or datetime.now(),
            picks=picks,
            universe_size=universe_size,
            after_risk_filter=after_risk,
            radar=radar,
            tracks=tracks,
            calibrated=calibrated,
            regime=regime,
            regime_gate=("closed" if (regime and regime.get("state") == "risk_off") else "open"),
            data_warnings=data_warnings,
        )

    # ---------------- 聪明钱赛道 ----------------

    # 点2 同源: 信号 key→类别映射与 dominant_category 已挪到 research.smart_money
    # (KEY_CATEGORY / dominant_category), 实盘与回测共用同一份, 消除口径漂移。

    def _build_smart_track(
        self,
        risk_pool: pd.DataFrame,
        event_feat: pd.DataFrame,
        index_close: pd.Series | None,
        refresh_history: bool,
        industry_map: dict[str, str] | None = None,
    ) -> dict:
        """事件面主导的全市场榜: 不管成交额排名, 只看"聪明钱在买"。

        技术面只做否决(下降趋势/极端高位/短线暴涨不碰), 不参与排序。
        B2: 多信号共振加成 + 单一来源占比上限(防退化成"预增榜二号")。
        B3: 每行业最多 3 只(防扎堆热门赛道), 与 B2 占比约束同一个填榜循环。
        """
        cfg = self.cfg
        weights = effective_weights()
        title = "聪明钱榜 (事件驱动, 全市场; 技术面仅否决)"
        pool = event_feat[event_feat["event_score"] >= cfg.smart_min_score]
        if pool.empty:
            return {"title": title, "rows": []}
        spot_idx = risk_pool.set_index("symbol")
        pool = pool.sort_values("event_score", ascending=False).head(cfg.smart_pool)

        print(f"聪明钱赛道: {len(pool)} 只候选 (事件分>={cfg.smart_min_score:g})")
        # 点2 同源: 候选归一到 SmartCandidate, 过滤/排序/多样性约束全部走共享的
        # research.smart_money(与回测 _pick 同一套纯函数)。排序键=原始 event_score,
        # 不再叠加实盘专有的 低位/RS/共振 加成(共振加成已被轮1回测 REJECT, 另两项未验证)。
        cands: list[SmartCandidate] = []
        fetch_used = 0
        vetoed = 0
        for sym in pool.index:
            if sym not in spot_idx.index:
                continue
            ev = pool.loc[sym]
            hist = self.store.load(Market.ASHARE, sym, "1d")
            # 缓存过旧也要重拉: 几个月前的价格算出的mom5/位置会让否决判断失真
            if self._stale(hist, index_close):
                if refresh_history and fetch_used < cfg.smart_fetch_budget:
                    fetch_used += 1
                    try:
                        hist = self.store.update(
                            Market.ASHARE, sym, "1d",
                            start=datetime.now() - timedelta(days=400),
                        )
                    except Exception:
                        pass  # 拉取失败: 退回已有缓存(可能为None)
            if hist is None or len(hist) < 70:
                continue
            feats = self.light_feats(hist, index_close)
            if feats is None:
                continue
            # 否决规则(共享 smart_veto: 趋势向下/极端高位/短线暴涨) — 与回测 _pick 等价
            if smart_veto(feats["above_ma60"], feats["pos_250d"], feats["mom5"]):
                vetoed += 1
                continue
            srow = spot_idx.loc[sym]
            event_score = float(ev["event_score"])
            tags = str(ev["event_tags"])
            keys_str = str(ev.get("event_keys") or "")
            # 多信号共振仅作展示 tag(命中≥2类), 不再加分(加成已被回测证伪)。
            if len(categories_of(keys_str)) >= 2:
                tags = (tags + " | " if tags else "") + "多信号共振"
            if ("预增" in tags or "扭亏" in tags) and feats["pos_250d"] <= 0.7:
                action, action_note = "中线跟踪", "业绩催化+位置不高, 按事件驱动逻辑跟踪1-3个月"
            else:
                action, action_note = "观望", "事件面积极但需等技术面确认(站稳20日线/放量)"
            # 近20日波动率(供智能仓位计算)
            smart_vol = float(hist["close"].pct_change().tail(20).std()) if len(hist) >= 21 else None
            row = {
                "symbol": sym,
                "name": srow["name"],
                "close": float(srow["close"]),
                "score": round(event_score, 1),  # 排序键=原始事件分(与回测同源)
                "event_score": round(event_score, 1),
                "pos_250d": feats["pos_250d"],
                "rs20": feats["rs20"],
                "volatility": round(smart_vol, 4) if smart_vol else None,
                "action": action,
                "action_note": action_note,
                "detail": tags,
                "industry": (industry_map or {}).get(sym, "-"),
            }
            cands.append(
                SmartCandidate(
                    symbol=sym,
                    event_score=event_score,
                    above_ma60=bool(feats["above_ma60"]),
                    pos_250d=float(feats["pos_250d"]),
                    mom5=float(feats["mom5"]),
                    dominant_cat=dominant_category(keys_str, weights),
                    industry=(industry_map or {}).get(sym, ""),
                    payload=row,
                )
            )
        print(
            f"  聪明钱赛道: 否决{vetoed}只(趋势/追高), 补拉日线{fetch_used}只, "
            f"候选{len(cands)}只"
        )
        # B2 单类上限 + B3 每行业上限 + 回填: 全部走共享 select_smart_money(与回测同源)
        chosen = select_smart_money(cands, cfg.top_n, max_per_industry=SMART_MAX_PER_INDUSTRY)
        selected = [c.payload for c in chosen]
        print(
            f"  聪明钱赛道入榜: {len(selected)}只 "
            f"(单类上限{max_per_category(cfg.top_n)}, 行业上限{SMART_MAX_PER_INDUSTRY})"
        )
        return {"title": title, "rows": selected}

    # ---------------- 业绩预增赛道 ----------------

    def _build_forecast_track(
        self,
        snap,
        risk_pool: pd.DataFrame,
        index_close: pd.Series | None,
        refresh_history: bool,
        industry_map: dict[str, str] | None = None,
    ) -> dict:
        """业绩预告驱动(公告后漂移效应): 预增/扭亏 + 位置不追高。

        反追高否决必须基于新鲜日线: 缓存过旧则在预算内重拉;
        拿不到可靠特征的股票直接跳过(无法验证是否已被爆炒的预增不推荐)。
        """
        title = "业绩预增榜 (预增/扭亏, 45日内公告)"
        fc = snap.forecast
        if fc is None or fc.empty:
            return {"title": title, "rows": []}
        fc = fc[fc["ftype"].isin(["预增", "扭亏"])]
        if fc.empty:
            return {"title": title, "rows": []}
        spot_idx = risk_pool.set_index("symbol")
        rows = []
        fetch_used = 0
        for _, r in fc.iterrows():
            sym = r["symbol"]
            if sym not in spot_idx.index:
                continue
            hist = self.store.load(Market.ASHARE, sym, "1d")
            if self._stale(hist, index_close):
                if refresh_history and fetch_used < self.cfg.smart_fetch_budget:
                    fetch_used += 1
                    try:
                        hist = self.store.update(
                            Market.ASHARE, sym, "1d",
                            start=datetime.now() - timedelta(days=400),
                        )
                    except Exception:
                        pass
            feats = self.light_feats(hist, index_close)
            if feats is None:
                continue  # 无日线特征 = 无法做反追高否决, 宁缺毋滥
            if feats["pos_250d"] > SMART_POS_MAX or feats["mom5"] > SMART_MOM5_MAX or not feats["above_ma60"]:
                continue  # 已被爆炒或趋势差的预增不追
            # B5: 低基数扭亏过滤——最近一期净利润<3000万的预增可能是"去年亏100万今年赚1万"的水分
            from quantbox.data.fundamentals import latest_net_profit, get_asof

            np_val = latest_net_profit(sym)
            if np_val is not None and np_val < 3e7:
                continue  # 净利润绝对额下限3000万, 过滤低基数噪声
            # 质量过滤加强: 用最新一期基本面验证预增"含金量"
            fund = get_asof(sym, datetime.now())
            quality_tag = ""
            if fund is not None:
                # ROE 下限: 预增股至少 ROE>0(盈利能力为正), 低于 2% 视为低质量
                roe_v = fund.get("roe")
                if roe_v is not None and roe_v < 2.0:
                    quality_tag = "低ROE"
                # 营收同比应正: 预增但营收下滑 = 靠降本/非经常损益, 质量存疑
                rev_v = fund.get("rev_yoy")
                if rev_v is not None and rev_v < 0:
                    quality_tag = (quality_tag + "/营收下滑") if quality_tag else "营收下滑"
            else:
                quality_tag = "基本面未验证"
            srow = spot_idx.loc[sym]
            pct = float(r["change_pct"]) if pd.notna(r["change_pct"]) else 0.0
            days_ago = (datetime.now() - r["notice_date"].to_pydatetime()).days if pd.notna(r["notice_date"]) else 45
            # 幅度开方压缩(防天文数字霸榜) + 越新公告越值钱
            score = min(max(pct, 0.0), 3000) ** 0.5 / 5 + max(0, (45 - days_ago)) * 0.15
            # 质量过滤: 低ROE/营收下滑的预增降分(不剔除, 但降低优先级)
            if quality_tag and quality_tag != "基本面未验证":
                score *= 0.7
            pos_v = feats["pos_250d"]
            action = "中线跟踪" if pos_v <= 0.7 else "观望"
            if quality_tag:
                action = f"{action}({quality_tag})"
            rows.append(
                {
                    "symbol": sym,
                    "name": srow["name"],
                    "close": float(srow["close"]),
                    "score": round(score, 1),
                    "ftype": r["ftype"],
                    "change_pct": round(pct, 1),
                    "notice_date": str(pd.Timestamp(r["notice_date"]).date()) if pd.notna(r["notice_date"]) else "",
                    "pos_250d": pos_v,
                    "rs20": feats["rs20"],
                    "action": action,
                    "quality": quality_tag or "达标",
                    "industry": (industry_map or {}).get(sym, "-"),
                }
            )
        rows.sort(key=lambda x: -x["score"])
        return {"title": title, "rows": rows[: self.cfg.top_n]}
