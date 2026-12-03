"""聪明钱选股的单一事实来源(实盘 screener 与回测 screen_backtest 共用)。

轮37(硬化闸门 Tier1 点2, 实盘/回测同源):
之前实盘 `ashare_screener._build_smart_track` 与回测 `screen_backtest._pick`(smart/
smart_regime)的"候选过滤 / 评分排序 / 多样性约束"各写一份且**口径不同** —— 于是
**回测验证的根本不是每天实盘输出的榜单**(见 AI_HANDOFF_NEXT.md 5.7 点2、AI_SELF_IMPROVE_LOG
轮36 附录)。本模块把"聪明钱榜"的选股逻辑抽成**唯一一套纯函数**, 两条路径共调, 保证同一
时点、同一输入产出**完全相同的顺序与目标持仓**(见 tests/test_smart_source_parity.py 黄金测试)。

关键决策(哪套是准的): **统一到回测 `_pick` 的已验证口径 = 原始 event_score 排序**。
理由(守铁律"不默认保留被否特征、不 p-hack"):
- 实盘曾在排序键上叠加三项加成 —— `+1.0`(pos_250d∈[0.15,0.65] 低位)/`+0.5`(rs20>0)/
  `+1.0`(多信号共振≥2类)。其中 **多信号共振加成在轮1回测已被 REJECT**(共振股验证区更差,
  组合 +6.46%→-1.34%), 低位/RS 两项加成**从未独立回测验证**。
- 因此同源时**移除这三项加成**, 回到已被验证的纯 event_score 排序。共振/低位等信息仍作为
  展示 tag 保留(不影响排序), 不作为打分依据。
- 多样性约束(B2 单一类别占比上限 + B3 每行业上限)是组合层风险约束(非 alpha 主张), 纳入
  共享函数后两条路径同调 —— 回测据此验证的就是实盘真正会持有的多样化组合。

注意: 仓位大小(实盘 `suggest_positions` 的波动率加权 vs 回测等权 top_n)仍是遗留差异,
属组合层权重问题, 不改变"选哪些股/顺序", 留作后续(需回测引擎支持按权重下单)。见 handoff。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from quantbox.data.signal_defs import (
    SMART_MAX_SINGLE_SOURCE,
    SMART_MIN_EVENT,
    SMART_MOM5_MAX,
    SMART_POS_MAX,
)

# B3: 每行业最多入榜只数(top_n=20 时的经验值, 与历史 _build_smart_track 一致)
SMART_MAX_PER_INDUSTRY = 3

# 信号 key -> 类别映射(B2 多样性约束 + 多信号共振判定用)。
# 单一来源(此前散落在 ashare_screener._KEY_CATEGORY), 实盘/回测共用。
KEY_CATEGORY: dict[str, str] = {
    "holder_inc_big": "holder", "holder_inc": "holder",
    "holder_dec_big": "holder", "holder_dec": "holder",
    "buyback_done": "buyback", "buyback_plan": "buyback",
    "forecast_up_big": "forecast", "forecast_up": "forecast",
    "forecast_mild_up": "forecast", "forecast_down": "forecast",
    "forecast_loss": "forecast",
    "research_hot": "research", "research_mid": "research",
    "block_premium": "block", "block_discount": "block",
    "release_big": "release", "release_mid": "release", "release_small": "release",
    "lhb_inst_buy": "lhb", "lhb_inst_sell": "lhb",
    "fund_in": "fund", "fund_out": "fund",
    "zt_streak": "zt", "hot_crowded": "hot", "attention_surge": "hot",
    "cold_surge": "cold",
}


def categories_of(keys: str) -> set[str]:
    """事件 keys 字符串(逗号分隔)命中的类别集合(去空)。多信号共振判定用。"""
    cats = {KEY_CATEGORY.get(k.strip(), "") for k in (keys or "").split(",") if k.strip()}
    cats.discard("")
    return cats


def dominant_category(keys: str, weights: dict[str, float]) -> str:
    """该股命中的信号里, 权重绝对值最大的 key 的类别(B2 单类占比约束用)。"""
    if not keys:
        return ""
    best_cat, best_w = "", 0.0
    for k in keys.split(","):
        k = k.strip()
        if not k:
            continue
        w = abs((weights or {}).get(k, 0.0))
        cat = KEY_CATEGORY.get(k, "")
        if w > best_w and cat:
            best_w, best_cat = w, cat
    return best_cat


def max_per_category(top_n: int) -> int:
    """B2: 单一主导类别入榜上限 = ceil(top_n * SMART_MAX_SINGLE_SOURCE)。"""
    return max(1, math.ceil(top_n * SMART_MAX_SINGLE_SOURCE))


@dataclass
class SmartCandidate:
    """聪明钱选股的标准候选记录(实盘/回测都归一到这个形状后交给共享函数)。"""

    symbol: str
    event_score: float
    above_ma60: bool
    pos_250d: float
    mom5: float
    dominant_cat: str = ""
    industry: str = ""
    payload: dict = field(default_factory=dict)  # 调用方自带的展示信息(不参与选股)


def smart_veto(above_ma60: bool, pos_250d: float, mom5: float) -> bool:
    """技术面否决(True=不入榜): 趋势向下 / 极端高位 / 短线暴涨(追高)。

    与回测 `_pick` 的 (close>=ma60*tol & pos<=POS_MAX & mom5<=MOM5_MAX) 完全等价。
    """
    return (not above_ma60) or (pos_250d > SMART_POS_MAX) or (mom5 > SMART_MOM5_MAX)


def passes_smart_filter(c: SmartCandidate) -> bool:
    """候选是否通过聪明钱榜的过滤(事件分下限 + 技术否决)。"""
    return c.event_score >= SMART_MIN_EVENT and not smart_veto(
        c.above_ma60, c.pos_250d, c.mom5
    )


def rank_candidates(cands: list[SmartCandidate]) -> list[SmartCandidate]:
    """过滤 + 排序: 按 event_score 降序, symbol 升序做确定性 tiebreak。

    确定性 tiebreak 保证实盘/回测在相同输入下产出**完全相同**的顺序(黄金测试要求)。
    """
    passed = [c for c in cands if passes_smart_filter(c)]
    passed.sort(key=lambda c: (-c.event_score, c.symbol))
    return passed


def select_smart_money(
    cands: list[SmartCandidate],
    top_n: int,
    max_per_industry: int = SMART_MAX_PER_INDUSTRY,
) -> list[SmartCandidate]:
    """聪明钱榜选股(单一事实来源): 过滤 -> 排序 -> B2/B3 多样性填榜 -> 回填。

    返回入榜候选(有序, 长度 <= top_n)。实盘与回测都调用此函数, 保证同源。
    """
    ranked = rank_candidates(cands)
    max_cat = max_per_category(top_n)
    selected: list[SmartCandidate] = []
    cat_counts: dict[str, int] = {}
    ind_counts: dict[str, int] = {}
    skipped: list[SmartCandidate] = []
    for c in ranked:
        cat, ind = c.dominant_cat, c.industry
        if cat and cat_counts.get(cat, 0) >= max_cat:
            skipped.append(c)
            continue
        if ind and ind_counts.get(ind, 0) >= max_per_industry:
            skipped.append(c)
            continue
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        if ind:
            ind_counts[ind] = ind_counts.get(ind, 0) + 1
        selected.append(c)
    # 候选不足时回填: 仍受单类上限约束(宁可少几只也不破坏多样性), 行业放宽到 2x
    if len(selected) < top_n and skipped:
        selected_syms = {c.symbol for c in selected}
        for c in skipped:
            if len(selected) >= top_n:
                break
            if c.symbol in selected_syms:
                continue
            cat, ind = c.dominant_cat, c.industry
            if cat and cat_counts.get(cat, 0) >= max_cat:
                continue
            if ind and ind_counts.get(ind, 0) >= max_per_industry * 2:
                continue
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
            if ind:
                ind_counts[ind] = ind_counts.get(ind, 0) + 1
            selected.append(c)
            selected_syms.add(c.symbol)
    return selected[:top_n]


def select_smart_symbols(
    cands: list[SmartCandidate],
    top_n: int,
    max_per_industry: int = SMART_MAX_PER_INDUSTRY,
) -> list[str]:
    """select_smart_money 的便捷封装: 只返回有序 symbol 列表(回测 _pick 用)。"""
    return [c.symbol for c in select_smart_money(cands, top_n, max_per_industry)]


def allocate_smart_positions(rows: list[dict], regime_state: str | None) -> list[dict]:
    """聪明钱榜目标仓位的单一事实来源，返回带 ``suggested_pos`` 百分比的副本。

    输入行需含 symbol/score/volatility/industry。公式保持原实盘建议口径：榜内分数
    排名 × 逆波动归一 × regime 系数 × 单股上限，并对行业总仓位封顶。回测把结果
    除以 100 作为目标资产权重，因此验证和每日榜单不再各用一套仓位公式。

    ``risk_off`` 这里仍算出缩放后的原始建议；是否清零由共享策略的 regime 闸门
    决定（实盘 ``apply_regime_gate``、回测 smart_regime 空仓），以保留 smart 与
    smart_regime 两个配置的语义差异。
    """
    if not rows:
        return rows
    coefs = {"risk_on": (1.0, 15.0), "neutral": (0.7, 10.0), "risk_off": (0.3, 10.0)}
    regime_coef, max_single = coefs.get(regime_state, (0.7, 10.0))
    max_industry = 30.0 if regime_state == "risk_on" else 20.0

    scores = sorted([r.get("score") or 0 for r in rows], reverse=True)
    n = len(scores)
    rank_pct: dict[str, float] = {}
    for r in rows:
        score = r.get("score") or 0
        rank = sum(1 for x in scores if x >= score)
        rank_pct[str(r["symbol"])] = (n - rank + 1) / n if n > 1 else 1.0

    vols = [r.get("volatility") for r in rows if r.get("volatility")]
    inv_vols = [1 / v for v in vols] if vols else []
    vol_norm: dict[str, float] = {}
    if inv_vols:
        lo, hi = min(inv_vols), max(inv_vols)
        for r in rows:
            v = r.get("volatility")
            if v and v > 0 and hi > lo:
                vol_norm[str(r["symbol"])] = (1 / v - lo) / (hi - lo)
            else:
                vol_norm[str(r["symbol"])] = 0.5

    out = [dict(r) for r in rows]
    for r in out:
        sym = str(r["symbol"])
        r["suggested_pos"] = round(
            rank_pct.get(sym, 0.5) * vol_norm.get(sym, 0.5) * regime_coef * max_single,
            1,
        )

    by_industry: dict[str, list[dict]] = {}
    for r in out:
        by_industry.setdefault(r.get("industry") or "-", []).append(r)
    for industry, group in by_industry.items():
        if industry == "-":
            continue
        total = sum(r["suggested_pos"] for r in group)
        if total > max_industry and total > 0:
            scale = max_industry / total
            for r in group:
                r["suggested_pos"] = round(r["suggested_pos"] * scale, 1)
    return out
