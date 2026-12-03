"""A股领先事件数据层: 公开但少有人系统性盯的"聪明钱"信号。

设计思想: 新闻热度是滞后指标(热度高=行情已走完), 真正领先的是这些公开数据:
- 重要股东增减持: 大股东/高管真金白银买入, 最接近"合法内幕"的信号
- 回购: 公司层面的增持, 预案公告日往往领先股价
- 业绩预告: 预增/扭亏在正式财报前1-2个月披露
- 机构调研: 机构密集调研的公司, 后续被建仓概率高(学术上有超额收益证据)
- 大宗交易折溢价: 溢价成交=有人急着要货; 深度折价=出货
- 解禁: 未来解禁比例大 = 抛压, 负面信号
- 龙虎榜机构席位: 机构净买入(区别于游资对倒)
- 主力资金流: 5日主力净流入占比
- 人气榜/飙升榜: 人气榜靠前=散户扎堆(反向); 飙升榜=注意力刚启动(领先)

所有接口带硬超时, 单源失败返回空表并记录, 不阻塞选股主流程。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import akshare as ak
import pandas as pd
import requests

from quantbox.data._util import call_with_timeout as _call
from quantbox.config import get_config
from quantbox.data.signal_defs import (
    BLOCK_DISCOUNT_TH,
    BLOCK_PREMIUM_TH,
    FUND_RATIO_TH,
    FORECAST_BIG_PCT,
    HOLDER_DEC_BIG_RATIO,
    HOLDER_INC_BIG_RATIO,
    RELEASE_BIG_RATIO,
    RELEASE_MID_RATIO,
    RELEASE_SMALL_RATIO,
    RESEARCH_HOT_ORGS,
    RESEARCH_MID_ORGS,
)
from quantbox.paths import WEIGHTS_PATH

_DATACENTER_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"

# ---------------- 信号权重体系 ----------------
# 每个信号一个key。默认值是保守的经验值; 跑过 `event-study` 命令后,
# reports/event_weights.json 里存的是用历史行情实测出的校准权重, 自动覆盖默认。

DEFAULT_WEIGHTS: dict[str, float] = {
    "holder_inc_big": 3.0,   # 增持占流通>=0.5%
    "holder_inc": 2.0,       # 增持(小额)
    "holder_dec_big": -3.0,  # 减持占流通>=1%
    "holder_dec": -2.0,      # 减持(小额)
    "buyback_done": 2.0,     # 已有真金白银回购
    "buyback_plan": 2.0,     # 回购预案
    "forecast_up_big": 4.0,  # 预增/扭亏且幅度>=100%
    "forecast_up": 3.0,      # 预增/扭亏
    "forecast_mild_up": 1.0,  # 略增/续盈
    "forecast_down": -2.0,   # 预减/略减
    "forecast_loss": -3.0,   # 首亏/续亏
    "research_hot": 2.0,     # 30日调研机构>=30家
    "research_mid": 1.0,     # >=10家
    "block_premium": 1.0,    # 大宗溢价成交
    "block_discount": -1.0,  # 大宗深度折价(<=-10%)
    "release_big": -4.0,     # 45日内解禁>=8%流通
    "release_mid": -3.0,     # 3-8%
    "release_small": -1.0,   # 1-3%
    "lhb_inst_buy": 2.0,     # 龙虎榜机构净买入
    "lhb_inst_sell": -1.0,   # 龙虎榜机构净卖出
    "fund_in": 1.0,          # 5日主力净流入占比>=3%
    "fund_out": -1.0,        # <=-3%
    "zt_streak": -3.0,       # 2连板及以上(情绪票追高风险)
    "hot_crowded": -2.0,     # 高位+人气榜前50(拥挤)
    "attention_surge": 1.5,  # 低位+飙升榜(关注度刚启动)
    "cold_surge": 8.0,       # 冷门股突发新闻(选股器消息面用)
}

_WEIGHTS_PATH = str(WEIGHTS_PATH)

# ---------------- 事件时间衰减半衰期(天) ----------------
# 不同事件类型的信号持续性不同: 业绩预告催化到财报, 股东动作中期信号,
# 龙虎榜纯短期资金行为。decay = 0.5 ** (days_ago / half_life)。
# None = 不衰减(未来事件如解禁/实时指标如资金流)。
EVENT_HALF_LIFE: dict[str, float | None] = {
    # 业绩预告: 财报前 1-2 月披露, 催化持续到财报发布, 半衰期 45 天
    "forecast_up_big": 45, "forecast_up": 45, "forecast_mild_up": 45,
    "forecast_down": 45, "forecast_loss": 45,
    # 股东增减持: 中期方向信号, 半衰期 20 天
    "holder_inc_big": 20, "holder_inc": 20, "holder_dec_big": 20, "holder_dec": 20,
    # 回购: 执行周期长, 信号持续, 半衰期 60 天
    "buyback_done": 60, "buyback_plan": 60,
    # 机构调研: 短期热度现象, 半衰期 15 天
    "research_hot": 15, "research_mid": 15,
    # 大宗交易: 一次性事件, 衰减快, 半衰期 10 天
    "block_premium": 10, "block_discount": 10,
    # 龙虎榜: 纯短期资金行为, 半衰期 7 天
    "lhb_inst_buy": 7, "lhb_inst_sell": 7,
    # 解禁: 未来事件, 不衰减(固定权重预警)
    "release_big": None, "release_mid": None, "release_small": None,
    # 资金流/涨停/人气: 实时指标(已是短期窗口), 不衰减
    "fund_in": None, "fund_out": None, "zt_streak": None,
    "hot_crowded": None, "attention_surge": None, "cold_surge": None,
}


def _decay_factor(key: str, event_date, as_of=None) -> float:
    """按事件类型半衰期算衰减系数。event_date 为 None 或半衰期为 None 时返回 1.0(不衰减)。

    `as_of` 是衰减的参照时点。**显式传入才可复现**：不传则退回 `datetime.now()`,
    那样同一份事件快照在不同时刻重算会得到不同权重
    （原缺陷, 见 ashare_event_known_at_semantics_v1.production_decay_uses_wall_clock）。
    `features_for` 会传入快照自身的 `collected_at`, 使快照自洽。
    """
    hl = EVENT_HALF_LIFE.get(key)
    if hl is None or event_date is None:
        return 1.0
    try:
        ref = pd.Timestamp(as_of) if as_of is not None else datetime.now()
        days_ago = (ref - pd.Timestamp(event_date)).days
    except Exception:
        return 1.0
    if days_ago <= 0:
        return 1.0
    return 0.5 ** (days_ago / hl)


# 事件类别映射(key 前缀 -> 类别名), 供 ML 特征分列用。
# event_score 仍为聚合分(向后兼容), 各类别分额外输出为 ev_forecast/ev_holder/... 列。
EVENT_CATEGORY: dict[str, str] = {}
for _k in DEFAULT_WEIGHTS:
    if _k.startswith("forecast"):
        EVENT_CATEGORY[_k] = "forecast"
    elif _k.startswith("holder"):
        EVENT_CATEGORY[_k] = "holder"
    elif _k.startswith("buyback"):
        EVENT_CATEGORY[_k] = "buyback"
    elif _k.startswith("research"):
        EVENT_CATEGORY[_k] = "research"
    elif _k.startswith("block"):
        EVENT_CATEGORY[_k] = "block"
    elif _k.startswith("lhb"):
        EVENT_CATEGORY[_k] = "lhb"
    elif _k.startswith("release"):
        EVENT_CATEGORY[_k] = "release"
# 实时指标(fund/zt/hot/cold)不拆列, 仍并入 event_score 聚合
EVENT_CATEGORIES = ["forecast", "holder", "buyback", "research", "block", "lhb"]


def load_calibrated_weights(path: str | None = None) -> dict[str, float]:
    """读取事件研究校准出的权重(不存在返回空dict)。"""
    import json
    from pathlib import Path

    p = Path(path or _WEIGHTS_PATH)
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return {k: float(v) for k, v in raw.items() if not k.startswith("_") and k in DEFAULT_WEIGHTS}
    except Exception:
        return {}


def effective_weights(
    overrides: dict[str, float] | None = None,
    *,
    use_calibrated: bool = True,
) -> dict[str, float]:
    """返回实际事件权重。

    ``use_calibrated=False`` 用于研究/回测里的显式权重快照：此时只从默认权重
    起步再应用 overrides，避免实验在稍后读取到已变化的全局 event_weights.json。
    日常 screen 等调用保持默认行为，仍自动读取最新校准文件。
    """
    w = dict(DEFAULT_WEIGHTS)
    if use_calibrated:
        w.update(load_calibrated_weights())
    if overrides:
        w.update(overrides)
    return w


def _norm_code(x) -> str:
    """统一成6位纯数字代码(去掉SH/SZ前缀)。"""
    s = str(x).strip().upper()
    for p in ("SH", "SZ", "BJ"):
        if s.startswith(p):
            s = s[len(p):]
    return s.zfill(6) if s.isdigit() else s


def _datacenter_report(
    report_name: str,
    filter_str: str = "",
    sort_columns: str = "",
    sort_types: str = "",
    pages: int = 1,
    page_size: int = 500,
    timeout: float = 12,
    until: tuple[str, str] | None = None,
) -> pd.DataFrame:
    """直连东财数据中心报表接口, 最多拉pages页(akshare全量翻页在代理下会超时)。

    until=(字段名, ISO日期串): 结果按该时间字段降序时, 一旦某页出现早于
    该日期的记录就停止翻页(该页仍保留, 由调用方精确过滤)。避免固定页数
    在披露密集期盖不满时间窗口(静默漏事件), 平时也不多翻无用页。
    """
    rows: list[dict] = []
    ses = requests.Session()
    for page in range(1, pages + 1):
        params = {
            "sortColumns": sort_columns,
            "sortTypes": sort_types,
            "pageSize": str(page_size),
            "pageNumber": str(page),
            "reportName": report_name,
            "columns": "ALL",
            "source": "WEB",
            "client": "WEB",
            "filter": filter_str,
        }
        r = ses.get(_DATACENTER_URL, params=params, timeout=timeout)
        result = r.json().get("result") or {}
        data = result.get("data") or []
        rows.extend(data)
        if until and data:
            field, min_val = until
            vals = [str(d.get(field) or "") for d in data if d.get(field)]
            if vals and min(vals) < str(min_val):
                break
        if page >= int(result.get("pages") or 1):
            break
    return pd.DataFrame(rows)


# ---------------- 各事件源 ----------------


def holder_changes(days: int | None = None) -> pd.DataFrame:
    """重要股东增减持(东财数据中心直连), 近N日公告。

    返回: symbol, name, direction(增持/减持), ratio_float(占流通股比例%), notice_date, holder
    """
    if days is None:
        days = get_config().event_window.lookback_event_days
    # 服务端按公告日过滤(与event_study同一模式), 披露密集期固定页数也盖得满窗口
    start_str = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    frames = []
    for direction in ("增持", "减持"):
        df = _call(
            _datacenter_report,
            "RPT_SHARE_HOLDER_INCREASE",
            filter_str=f'(DIRECTION="{direction}")(NOTICE_DATE>=\'{start_str}\')',
            sort_columns="NOTICE_DATE",
            sort_types="-1",
            pages=6,
            timeout=get_config().data_source.event_holder_timeout_s,
        )
        if df is not None and not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    raw = pd.concat(frames, ignore_index=True)
    out = pd.DataFrame(
        {
            "symbol": raw["SECURITY_CODE"].map(_norm_code),
            "name": raw["SECURITY_NAME_ABBR"],
            "direction": raw["DIRECTION"],
            "ratio_float": pd.to_numeric(raw["CHANGE_FREE_RATIO"], errors="coerce"),
            "notice_date": pd.to_datetime(raw["NOTICE_DATE"], errors="coerce"),
            "holder": raw["HOLDER_NAME"],
        }
    )
    cutoff = datetime.now() - timedelta(days=days)
    out = out[out["notice_date"] >= cutoff].dropna(subset=["symbol"])
    return out.reset_index(drop=True)


def buybacks(days: int | None = None) -> pd.DataFrame:
    """股票回购动态(东财直连), 近N日有更新的。

    返回: symbol, name, done_amount(已回购金额元), plan_cap(计划金额上限元), update_date
    """
    if days is None:
        days = get_config().event_window.lookback_event_days
    cutoff = datetime.now() - timedelta(days=days)
    raw = _call(
        _datacenter_report,
        "RPTA_WEB_GETHGLIST_NEW",
        sort_columns="UPD,DIM_DATE,DIM_SCODE",
        sort_types="-1,-1,-1",
        pages=8,
        page_size=300,
        timeout=get_config().data_source.event_buyback_timeout_s,
        until=("UPDATEDATE", cutoff.strftime("%Y-%m-%d")),
    )
    if raw is None or raw.empty:
        return pd.DataFrame()
    out = pd.DataFrame(
        {
            "symbol": raw["DIM_SCODE"].map(_norm_code),
            "name": raw["SECURITYSHORTNAME"],
            "done_amount": pd.to_numeric(raw.get("REPURAMOUNT"), errors="coerce"),
            "plan_cap": pd.to_numeric(raw.get("REPURAMOUNTLIMIT"), errors="coerce"),
            "update_date": pd.to_datetime(raw.get("UPDATEDATE"), errors="coerce"),
        }
    )
    out = out[out["update_date"] >= cutoff]
    # 同一公司多条回购记录只保留最新
    out = out.sort_values("update_date", ascending=False).drop_duplicates("symbol")
    return out.reset_index(drop=True)


def _latest_quarter_end(now: datetime | None = None) -> str:
    d = (now or datetime.now()).date().replace(day=1)
    while d.month not in (3, 6, 9, 12):
        d = (d - timedelta(days=1)).replace(day=1)
    # 该月最后一天
    nxt = (d + timedelta(days=32)).replace(day=1)
    return (nxt - timedelta(days=1)).strftime("%Y%m%d")


def earnings_forecast(days: int = 45) -> pd.DataFrame:
    """业绩预告(东财), 最近一期财报期, 近N日公告的。

    返回: symbol, name, ftype(预增/预减/扭亏/首亏...), change_pct, notice_date
    """
    period = _latest_quarter_end()
    raw = _call(ak.stock_yjyg_em, date=period, timeout=get_config().data_source.event_forecast_timeout_s)
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.rename(
        columns={
            "股票代码": "symbol",
            "股票简称": "name",
            "预告类型": "ftype",
            "业绩变动幅度": "change_pct",
            "公告日期": "notice_date",
            "预测指标": "indicator",
        }
    )
    df["symbol"] = df["symbol"].map(_norm_code)
    df["notice_date"] = pd.to_datetime(df["notice_date"], errors="coerce")
    df["change_pct"] = pd.to_numeric(df["change_pct"], errors="coerce")
    cutoff = datetime.now() - timedelta(days=days)
    df = df[df["notice_date"] >= cutoff]
    # 每股保留一条: 优先"归属于上市公司股东的净利润"口径
    if "indicator" in df.columns:
        df["_pri"] = (~df["indicator"].astype(str).str.contains("归属")).astype(int)
        df = df.sort_values(["symbol", "_pri"]).drop_duplicates("symbol")
    keep = [c for c in ["symbol", "name", "ftype", "change_pct", "notice_date"] if c in df.columns]
    return df[keep].reset_index(drop=True)


def institutional_research(days: int | None = None) -> pd.DataFrame:
    """机构调研统计(东财), 近N日公告。返回按股聚合: orgs(机构家数合计), visits, last_date"""
    if days is None:
        days = get_config().event_window.lookback_event_days
    start = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
    raw = _call(ak.stock_jgdy_tj_em, date=start, timeout=get_config().data_source.event_research_timeout_s)
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.rename(columns={"代码": "symbol", "名称": "name", "接待机构数量": "orgs", "公告日期": "notice_date"})
    df["symbol"] = df["symbol"].map(_norm_code)
    df["orgs"] = pd.to_numeric(df["orgs"], errors="coerce").fillna(0)
    agg = (
        df.groupby("symbol")
        .agg(name=("name", "first"), orgs=("orgs", "sum"), visits=("orgs", "size"), last_date=("notice_date", "max"))
        .reset_index()
    )
    return agg.sort_values("orgs", ascending=False).reset_index(drop=True)


def block_trades(days: int = 14) -> pd.DataFrame:
    """大宗交易每日按股统计(东财), 近N日。返回按股聚合: premium(金额加权折溢率), amount(总额万元)"""
    end = datetime.now()
    start = end - timedelta(days=days)
    raw = _call(
        ak.stock_dzjy_mrtj,
        start_date=start.strftime("%Y%m%d"),
        end_date=end.strftime("%Y%m%d"),
        timeout=get_config().data_source.event_block_timeout_s,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.rename(columns={"证券代码": "symbol", "证券简称": "name", "折溢率": "premium", "成交总额": "amount"})
    df["symbol"] = df["symbol"].map(_norm_code)
    df["premium"] = pd.to_numeric(df["premium"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0)
    # 交易日期(用于时间衰减; 部分数据源无此列则跳过)
    date_col = "交易日期" if "交易日期" in df.columns else None
    if date_col:
        df["_tdate"] = pd.to_datetime(raw[date_col], errors="coerce")
    df = df.dropna(subset=["premium"])
    if df.empty:
        return pd.DataFrame()

    def _w(g: pd.DataFrame) -> pd.Series:
        w = g["amount"].clip(lower=1)
        return pd.Series(
            {
                "name": g["name"].iloc[0],
                "premium": float((g["premium"] * w).sum() / w.sum()),
                "amount": float(g["amount"].sum()),
                "trades": len(g),
                "last_date": g["_tdate"].max() if "_tdate" in g.columns else None,
            }
        )

    agg = df.groupby("symbol").apply(_w, include_groups=False).reset_index()
    return agg.reset_index(drop=True)


def restricted_release(days_ahead: int = 45) -> pd.DataFrame:
    """未来N日解禁明细(东财)。返回按股聚合: ratio_float(占流通市值比例%), release_date(最近一批)"""
    start = datetime.now()
    end = start + timedelta(days=days_ahead)
    raw = _call(
        ak.stock_restricted_release_detail_em,
        start_date=start.strftime("%Y%m%d"),
        end_date=end.strftime("%Y%m%d"),
        timeout=get_config().data_source.event_release_timeout_s,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.rename(columns={"股票代码": "symbol", "股票简称": "name", "解禁时间": "release_date", "占解禁前流通市值比例": "ratio"})
    df["symbol"] = df["symbol"].map(_norm_code)
    # 原始口径是小数(0.05=5%), 统一转成百分数
    df["ratio"] = pd.to_numeric(df["ratio"], errors="coerce").fillna(0) * 100
    agg = (
        df.groupby("symbol")
        .agg(name=("name", "first"), ratio_float=("ratio", "sum"), release_date=("release_date", "min"))
        .reset_index()
    )
    return agg.sort_values("ratio_float", ascending=False).reset_index(drop=True)


def lhb_institutions(days: int = 10) -> pd.DataFrame:
    """龙虎榜机构买卖统计(东财), 近N日。返回按股聚合: inst_net(机构净买额元), days_on"""
    end = datetime.now()
    start = end - timedelta(days=days)
    raw = _call(
        ak.stock_lhb_jgmmtj_em,
        start_date=start.strftime("%Y%m%d"),
        end_date=end.strftime("%Y%m%d"),
        timeout=get_config().data_source.event_lhb_timeout_s,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.rename(columns={"代码": "symbol", "名称": "name", "机构买入净额": "inst_net", "上榜日期": "date"})
    df["symbol"] = df["symbol"].map(_norm_code)
    df["inst_net"] = pd.to_numeric(df["inst_net"], errors="coerce").fillna(0)
    agg = (
        df.groupby("symbol")
        .agg(name=("name", "first"), inst_net=("inst_net", "sum"), days_on=("inst_net", "size"), last_date=("date", "max"))
        .reset_index()
    )
    return agg.sort_values("inst_net", ascending=False).reset_index(drop=True)


def fund_flow_5d() -> pd.DataFrame:
    """5日主力资金净流入排行(东财push2, 全市场)。代理环境下偶发失败, 调用方需容忍空表。

    返回: symbol, name, main_net(净额元), main_ratio(净占比%)
    """
    raw = _call(ak.stock_individual_fund_flow_rank, indicator="5日", timeout=get_config().data_source.event_fund_flow_timeout_s)
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.rename(
        columns={
            "代码": "symbol",
            "名称": "name",
            "5日主力净流入-净额": "main_net",
            "5日主力净流入-净占比": "main_ratio",
        }
    )
    df["symbol"] = df["symbol"].map(_norm_code)
    df["main_net"] = pd.to_numeric(df["main_net"], errors="coerce")
    df["main_ratio"] = pd.to_numeric(df["main_ratio"], errors="coerce")
    keep = [c for c in ["symbol", "name", "main_net", "main_ratio"] if c in df.columns]
    return df[keep].dropna(subset=["main_net"]).reset_index(drop=True)


def hot_ranks() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(人气榜, 飙升榜)。人气榜靠前=散户扎堆(反向指标); 飙升榜=注意力加速(领先)。"""
    hot = pd.DataFrame()
    up = pd.DataFrame()
    try:
        raw = _call(ak.stock_hot_rank_em, timeout=get_config().data_source.event_hot_timeout_s)
        if raw is not None and not raw.empty:
            hot = pd.DataFrame(
                {
                    "symbol": raw["代码"].map(_norm_code),
                    "name": raw["股票名称"],
                    "rank": pd.to_numeric(raw["当前排名"], errors="coerce"),
                }
            )
    except Exception:
        pass
    try:
        raw = _call(ak.stock_hot_up_em, timeout=get_config().data_source.event_hot_timeout_s)
        if raw is not None and not raw.empty:
            up = pd.DataFrame(
                {
                    "symbol": raw["代码"].map(_norm_code),
                    "name": raw["股票名称"],
                    "rank": pd.to_numeric(raw["当前排名"], errors="coerce"),
                    "rank_change": pd.to_numeric(raw["排名较昨日变动"], errors="coerce"),
                }
            )
    except Exception:
        pass
    return hot, up


def zt_pool() -> pd.DataFrame:
    """最近交易日涨停池(市场情绪 + 连板高度)。往前找最多5天。"""
    for back in range(0, 6):
        date = (datetime.now() - timedelta(days=back)).strftime("%Y%m%d")
        try:
            raw = _call(ak.stock_zt_pool_em, date=date, timeout=get_config().data_source.event_zt_timeout_s)
        except Exception:
            continue
        if raw is not None and not raw.empty:
            df = raw.rename(columns={"代码": "symbol", "名称": "name", "连板数": "streak", "涨停统计": "stat"})
            df["symbol"] = df["symbol"].map(_norm_code)
            if "streak" in df.columns:
                df["streak"] = pd.to_numeric(df["streak"], errors="coerce").fillna(1)
            else:
                df["streak"] = 1
            df["date"] = date
            keep = [c for c in ["symbol", "name", "streak", "stat", "date"] if c in df.columns]
            return df[keep].reset_index(drop=True)
    return pd.DataFrame()


# ---------------- 快照聚合 ----------------

_SOURCES: list[tuple[str, str]] = [
    ("holder", "股东增减持"),
    ("buyback", "回购"),
    ("forecast", "业绩预告"),
    ("research", "机构调研"),
    ("block", "大宗交易"),
    ("release", "解禁"),
    ("lhb", "龙虎榜机构"),
    ("fund_flow", "主力资金流"),
    ("hot", "人气/飙升榜"),
    ("zt", "涨停池"),
]


@dataclass
class EventSnapshot:
    """一次性拉取全部事件源的快照, 供选股器打分和事件雷达展示。"""

    holder: pd.DataFrame = field(default_factory=pd.DataFrame)
    buyback: pd.DataFrame = field(default_factory=pd.DataFrame)
    forecast: pd.DataFrame = field(default_factory=pd.DataFrame)
    research: pd.DataFrame = field(default_factory=pd.DataFrame)
    block: pd.DataFrame = field(default_factory=pd.DataFrame)
    release: pd.DataFrame = field(default_factory=pd.DataFrame)
    lhb: pd.DataFrame = field(default_factory=pd.DataFrame)
    fund_flow: pd.DataFrame = field(default_factory=pd.DataFrame)
    hot: pd.DataFrame = field(default_factory=pd.DataFrame)
    hot_up: pd.DataFrame = field(default_factory=pd.DataFrame)
    zt: pd.DataFrame = field(default_factory=pd.DataFrame)
    failures: list[str] = field(default_factory=list)
    collected_at: datetime = field(default_factory=datetime.now)

    @classmethod
    def collect(cls, verbose: bool = True, with_fund_flow: bool = True) -> "EventSnapshot":
        snap = cls()
        import threading as _th
        from concurrent.futures import ThreadPoolExecutor

        _fail_lock = _th.Lock()

        def _run(label: str, fn, *args, **kwargs):
            from quantbox.data.health import record as _health
            try:
                out = fn(*args, **kwargs)
                if verbose:
                    n = len(out) if out is not None else 0
                    print(f"  事件源[{label}]: {n} 条")
                _health(f"event.{fn.__name__}", True)
                return out
            except Exception as exc:  # noqa: BLE001 单源失败不阻塞
                with _fail_lock:
                    snap.failures.append(label)
                if verbose:
                    print(f"  事件源[{label}]: 失败 ({type(exc).__name__})")
                _health(f"event.{fn.__name__}", False, f"{type(exc).__name__}: {exc}")
                return pd.DataFrame()

        # A5: 各事件源天然独立, 提交线程池并发(每源一线程)
        # hot_ranks 返回 tuple(hot, hot_up), 其余返回 DataFrame
        tasks = [
            ("holder", "股东增减持", holder_changes),
            ("buyback", "回购", buybacks),
            ("forecast", "业绩预告", earnings_forecast),
            ("research", "机构调研", institutional_research),
            ("block", "大宗交易", block_trades),
            ("release", "解禁", restricted_release),
            ("lhb", "龙虎榜机构", lhb_institutions),
        ]
        if with_fund_flow:
            tasks.append(("fund_flow", "主力资金流(约25s)", fund_flow_5d))
        tasks.append(("hot_pair", "人气/飙升榜", hot_ranks))
        tasks.append(("zt", "涨停池", zt_pool))

        print(f"并发采集 {len(tasks)} 个事件源({get_config().data_source.max_workers}线程)...")
        with ThreadPoolExecutor(max_workers=get_config().data_source.max_workers) as ex:
            futures = {ex.submit(_run, label, fn): attr for attr, label, fn in tasks}
            for fut in futures:
                attr = futures[fut]
                result = fut.result()
                if attr == "hot_pair" and isinstance(result, tuple):
                    snap.hot, snap.hot_up = result
                else:
                    setattr(snap, attr, result)
        return snap

    # ---------- 选股器打分 ----------

    def features_for(
        self,
        symbols: list[str],
        weights: dict[str, float] | None = None,
        as_of=None,
    ) -> pd.DataFrame:
        """对给定股票列表计算事件分和标签。

        weights不传则使用 DEFAULT_WEIGHTS + reports/event_weights.json 校准覆盖。
        返回DataFrame(index=symbol): event_score, event_tags,
        以及 hot_rank / hot_up_rank / release_ratio / zt_streak 等原始值。
        """
        W = weights or effective_weights()
        # 衰减参照时点: 默认用快照自身的采集时刻, 而不是 datetime.now()。
        # 这让"同一份快照 -> 同一组分数"永远成立; 生产路径上 collected_at 与 now() 同日,
        # 因此数值不变（原缺陷只影响事后重算历史某日特征)。
        decay_ref = as_of if as_of is not None else self.collected_at
        idx = list(dict.fromkeys(_norm_code(s) for s in symbols))
        out = pd.DataFrame(index=idx)
        out["event_score"] = 0.0
        out["event_tags"] = [[] for _ in idx]
        out["event_keys"] = [[] for _ in idx]  # B2: 命中的信号 key 列表, 供多样性约束用
        # ML 特征分列: 按事件类别独立累加(供 ml_ranker 拆分事件类型)
        for cat in EVENT_CATEGORIES:
            out[f"ev_{cat}"] = 0.0

        def _add(sym: str, key: str, tag: str, event_date=None) -> None:
            w = W.get(key, 0.0)
            if sym in out.index and w != 0:
                # 时间衰减: 按事件类型半衰期, 旧事件权重打折
                w = w * _decay_factor(key, event_date, decay_ref)
                if abs(w) < 0.05:  # 衰减后太小则不计入
                    return
                out.at[sym, "event_score"] += w
                out.at[sym, "event_tags"].append(tag)
                out.at[sym, "event_keys"].append(key)
                # 类别分列(ML 用); release 类别不拆(已有 release_ratio 单独输出)
                cat = EVENT_CATEGORY.get(key)
                if cat and cat in EVENT_CATEGORIES:
                    out.at[sym, f"ev_{cat}"] += w

        # 增减持: 大股东真金白银的方向
        if not self.holder.empty:
            g = self.holder.groupby(["symbol", "direction"]).agg(
                ratio_float=("ratio_float", "sum"), last_date=("notice_date", "max")
            )
            for (sym, direction), row in g.iterrows():
                if sym not in out.index:
                    continue
                r = float(row["ratio_float"] or 0)
                if direction == "增持":
                    key = "holder_inc_big" if r >= HOLDER_INC_BIG_RATIO else "holder_inc"
                    _add(sym, key, f"增持{r:.2f}%流通" if r > 0 else "股东增持", row["last_date"])
                else:
                    key = "holder_dec_big" if r >= HOLDER_DEC_BIG_RATIO else "holder_dec"
                    _add(sym, key, f"减持{r:.2f}%流通" if r > 0 else "股东减持", row["last_date"])

        # 回购
        if not self.buyback.empty:
            for _, r in self.buyback.iterrows():
                sym = r["symbol"]
                if sym not in out.index:
                    continue
                done = float(r.get("done_amount") or 0)
                bd = r.get("update_date")
                if done > 0:
                    _add(sym, "buyback_done", f"已回购{done / 1e8:.2f}亿", bd)
                else:
                    _add(sym, "buyback_plan", "回购预案", bd)

        # 业绩预告
        if not self.forecast.empty:
            for _, r in self.forecast.iterrows():
                sym = r["symbol"]
                if sym not in out.index:
                    continue
                ftype = str(r.get("ftype") or "")
                pct = r.get("change_pct")
                fd = r.get("notice_date")
                if ftype in ("预增", "扭亏"):
                    key = "forecast_up_big" if (pd.notna(pct) and pct >= FORECAST_BIG_PCT) else "forecast_up"
                    tag = f"{ftype}{pct:+.0f}%" if pd.notna(pct) else ftype
                    _add(sym, key, tag, fd)
                elif ftype in ("略增", "续盈"):
                    _add(sym, "forecast_mild_up", ftype, fd)
                elif ftype in ("预减", "略减"):
                    _add(sym, "forecast_down", ftype, fd)
                elif ftype in ("首亏", "续亏"):
                    _add(sym, "forecast_loss", ftype, fd)

        # 机构调研
        if not self.research.empty:
            for _, r in self.research.iterrows():
                sym = r["symbol"]
                if sym not in out.index:
                    continue
                orgs = int(r.get("orgs") or 0)
                rd = r.get("last_date")
                if orgs >= RESEARCH_HOT_ORGS:
                    _add(sym, "research_hot", f"调研{orgs}家", rd)
                elif orgs >= RESEARCH_MID_ORGS:
                    _add(sym, "research_mid", f"调研{orgs}家", rd)

        # 大宗交易折溢价
        if not self.block.empty:
            for _, r in self.block.iterrows():
                sym = r["symbol"]
                if sym not in out.index:
                    continue
                prem = float(r.get("premium") or 0)
                bd = r.get("last_date")
                if prem >= BLOCK_PREMIUM_TH:
                    _add(sym, "block_premium", f"大宗溢价{prem:+.1%}", bd)
                elif prem <= BLOCK_DISCOUNT_TH:
                    _add(sym, "block_discount", f"大宗折价{prem:+.1%}", bd)

        # 解禁(负面)
        out["release_ratio"] = 0.0
        if not self.release.empty:
            for _, r in self.release.iterrows():
                sym = r["symbol"]
                if sym not in out.index:
                    continue
                ratio = float(r.get("ratio_float") or 0)
                out.at[sym, "release_ratio"] = ratio
                if ratio >= RELEASE_BIG_RATIO:
                    _add(sym, "release_big", f"解禁{ratio:.1f}%")
                elif ratio >= RELEASE_MID_RATIO:
                    _add(sym, "release_mid", f"解禁{ratio:.1f}%")
                elif ratio >= RELEASE_SMALL_RATIO:
                    _add(sym, "release_small", f"解禁{ratio:.1f}%")

        # 龙虎榜机构净买
        if not self.lhb.empty:
            for _, r in self.lhb.iterrows():
                sym = r["symbol"]
                if sym not in out.index:
                    continue
                net = float(r.get("inst_net") or 0)
                ld = r.get("last_date")
                if net > 0:
                    _add(sym, "lhb_inst_buy", f"龙虎榜机构+{net / 1e8:.2f}亿", ld)
                elif net < 0:
                    _add(sym, "lhb_inst_sell", f"龙虎榜机构{net / 1e8:.2f}亿", ld)

        # 主力资金5日
        if not self.fund_flow.empty:
            ff = self.fund_flow.set_index("symbol")
            for sym in out.index:
                if sym in ff.index:
                    ratio = float(ff.at[sym, "main_ratio"] or 0)
                    if ratio >= FUND_RATIO_TH:
                        _add(sym, "fund_in", f"主力5日+{ratio:.1f}%")
                    elif ratio <= -FUND_RATIO_TH:
                        _add(sym, "fund_out", f"主力5日{ratio:.1f}%")

        # 连板股: 高连板=情绪票, 波段选股里是追高风险
        out["zt_streak"] = 0
        if not self.zt.empty:
            z = self.zt.set_index("symbol")["streak"]
            for sym in out.index:
                if sym in z.index:
                    streak = int(z[sym])
                    out.at[sym, "zt_streak"] = streak
                    if streak >= 2:
                        _add(sym, "zt_streak", f"{streak}连板")

        # 人气/飙升榜(原始名次, 位置相关的加减分放在选股器里做)
        out["hot_rank"] = 10_000
        out["hot_up_rank"] = 10_000
        if not self.hot.empty:
            h = self.hot.set_index("symbol")["rank"]
            for sym in out.index:
                if sym in h.index:
                    out.at[sym, "hot_rank"] = int(h[sym])
        if not self.hot_up.empty:
            h = self.hot_up.set_index("symbol")["rank"]
            for sym in out.index:
                if sym in h.index:
                    out.at[sym, "hot_up_rank"] = int(h[sym])

        out["event_tags"] = out["event_tags"].map(lambda ts: " | ".join(ts))
        out["event_keys"] = out["event_keys"].map(lambda ks: ",".join(ks))
        return out

    # ---------- 事件雷达(展示用) ----------

    def radar(self, top: int = 12) -> dict:
        """输出结构化事件雷达, 给CLI表格和Web面板渲染。"""
        sections: list[dict] = []

        def _sec(key: str, title: str, df: pd.DataFrame, cols: list[tuple[str, str]], rows: list[dict]) -> None:
            sections.append({"key": key, "title": title, "columns": [{"key": k, "label": v} for k, v in cols], "rows": rows})

        if not self.holder.empty:
            inc = self.holder[self.holder["direction"] == "增持"]
            g = (
                inc.groupby("symbol")
                .agg(name=("name", "first"), ratio=("ratio_float", "sum"), cnt=("symbol", "size"), date=("notice_date", "max"))
                .reset_index()
                .sort_values("ratio", ascending=False)
                .head(top)
            )
            _sec(
                "holder_inc", "重要股东增持(近30日)", g,
                [("symbol", "代码"), ("name", "名称"), ("ratio", "占流通%"), ("cnt", "次数"), ("date", "最新公告")],
                [
                    {"symbol": r["symbol"], "name": r["name"], "ratio": round(float(r["ratio"] or 0), 2),
                     "cnt": int(r["cnt"]), "date": str(pd.Timestamp(r["date"]).date()) if pd.notna(r["date"]) else ""}
                    for _, r in g.iterrows()
                ],
            )
            dec = self.holder[self.holder["direction"] == "减持"]
            g = (
                dec.groupby("symbol")
                .agg(name=("name", "first"), ratio=("ratio_float", "sum"), cnt=("symbol", "size"), date=("notice_date", "max"))
                .reset_index()
                .sort_values("ratio", ascending=False)
                .head(top)
            )
            _sec(
                "holder_dec", "重要股东减持警示(近30日)", g,
                [("symbol", "代码"), ("name", "名称"), ("ratio", "占流通%"), ("cnt", "次数"), ("date", "最新公告")],
                [
                    {"symbol": r["symbol"], "name": r["name"], "ratio": round(float(r["ratio"] or 0), 2),
                     "cnt": int(r["cnt"]), "date": str(pd.Timestamp(r["date"]).date()) if pd.notna(r["date"]) else ""}
                    for _, r in g.iterrows()
                ],
            )

        if not self.buyback.empty:
            g = self.buyback.copy()
            g["done_yi"] = (g["done_amount"].fillna(0) / 1e8).round(2)
            g["plan_yi"] = (g["plan_cap"].fillna(0) / 1e8).round(2)
            g = g.sort_values("update_date", ascending=False).head(top)
            _sec(
                "buyback", "回购动态(近30日)", g,
                [("symbol", "代码"), ("name", "名称"), ("done_yi", "已回购(亿)"), ("plan_yi", "计划上限(亿)"), ("date", "更新日")],
                [
                    {"symbol": r["symbol"], "name": r["name"], "done_yi": float(r["done_yi"]), "plan_yi": float(r["plan_yi"]),
                     "date": str(pd.Timestamp(r["update_date"]).date()) if pd.notna(r["update_date"]) else ""}
                    for _, r in g.iterrows()
                ],
            )

        if not self.forecast.empty:
            up = self.forecast[self.forecast["ftype"].isin(["预增", "扭亏", "略增", "续盈"])]
            up = up.sort_values("change_pct", ascending=False).head(top)
            _sec(
                "forecast_up", "业绩预告向好(近45日公告)", up,
                [("symbol", "代码"), ("name", "名称"), ("ftype", "类型"), ("pct", "变动幅度%"), ("date", "公告日")],
                [
                    {"symbol": r["symbol"], "name": r["name"], "ftype": r["ftype"],
                     "pct": round(float(r["change_pct"]), 1) if pd.notna(r["change_pct"]) else None,
                     "date": str(pd.Timestamp(r["notice_date"]).date()) if pd.notna(r["notice_date"]) else ""}
                    for _, r in up.iterrows()
                ],
            )

        if not self.research.empty:
            g = self.research.head(top)
            _sec(
                "research", "机构调研热门(近30日)", g,
                [("symbol", "代码"), ("name", "名称"), ("orgs", "机构家数"), ("visits", "批次")],
                [
                    {"symbol": r["symbol"], "name": r["name"], "orgs": int(r["orgs"]), "visits": int(r["visits"])}
                    for _, r in g.iterrows()
                ],
            )

        if not self.block.empty:
            prem = self.block[self.block["premium"] > 0].sort_values("premium", ascending=False).head(top)
            if not prem.empty:
                _sec(
                    "block_premium", "大宗溢价成交(近14日, 有人抢货)", prem,
                    [("symbol", "代码"), ("name", "名称"), ("premium", "折溢率%"), ("amount_yi", "总额(亿)")],
                    [
                        {"symbol": r["symbol"], "name": r["name"], "premium": round(float(r["premium"]) * 100, 2),
                         "amount_yi": round(float(r["amount"]) / 1e4, 2)}
                        for _, r in prem.iterrows()
                    ],
                )

        if not self.release.empty:
            g = self.release[self.release["ratio_float"] >= 1].head(top)
            _sec(
                "release", "解禁警示(未来45日, 占流通>1%)", g,
                [("symbol", "代码"), ("name", "名称"), ("ratio", "占流通%"), ("date", "解禁日")],
                [
                    {"symbol": r["symbol"], "name": r["name"], "ratio": round(float(r["ratio_float"]), 1),
                     "date": str(r["release_date"])[:10]}
                    for _, r in g.iterrows()
                ],
            )

        if not self.lhb.empty:
            g = self.lhb[self.lhb["inst_net"] > 0].head(top)
            _sec(
                "lhb_inst", "龙虎榜机构净买入(近10日)", g,
                [("symbol", "代码"), ("name", "名称"), ("net_yi", "净买(亿)"), ("days_on", "上榜次数")],
                [
                    {"symbol": r["symbol"], "name": r["name"], "net_yi": round(float(r["inst_net"]) / 1e8, 2),
                     "days_on": int(r["days_on"])}
                    for _, r in g.iterrows()
                ],
            )

        if not self.fund_flow.empty:
            g = self.fund_flow.sort_values("main_net", ascending=False).head(top)
            _sec(
                "fund_flow", "5日主力净流入Top", g,
                [("symbol", "代码"), ("name", "名称"), ("net_yi", "净流入(亿)"), ("ratio", "净占比%")],
                [
                    {"symbol": r["symbol"], "name": r["name"], "net_yi": round(float(r["main_net"]) / 1e8, 2),
                     "ratio": round(float(r["main_ratio"]), 1) if pd.notna(r["main_ratio"]) else None}
                    for _, r in g.iterrows()
                ],
            )

        if not self.hot_up.empty:
            g = self.hot_up.sort_values("rank").head(top)
            _sec(
                "hot_up", "注意力飙升榜(散户关注刚启动)", g,
                [("symbol", "代码"), ("name", "名称"), ("rank", "当前排名"), ("chg", "较昨日")],
                [
                    {"symbol": r["symbol"], "name": r["name"], "rank": int(r["rank"]),
                     "chg": f"+{int(r['rank_change'])}" if pd.notna(r["rank_change"]) else ""}
                    for _, r in g.iterrows()
                ],
            )

        if not self.zt.empty:
            streak_max = int(self.zt["streak"].max())
            g = self.zt.sort_values("streak", ascending=False).head(top)
            _sec(
                "zt", f"涨停池({self.zt['date'].iloc[0]}: {len(self.zt)}家, 最高{streak_max}连板)", g,
                [("symbol", "代码"), ("name", "名称"), ("streak", "连板"), ("stat", "涨停统计")],
                [
                    {"symbol": r["symbol"], "name": r["name"], "streak": int(r["streak"]), "stat": str(r.get("stat") or "")}
                    for _, r in g.iterrows()
                ],
            )

        return {
            "collected_at": self.collected_at.strftime("%Y-%m-%d %H:%M"),
            "failures": self.failures,
            "sections": sections,
        }
