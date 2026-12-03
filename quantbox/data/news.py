"""A股消息流: 个股新闻 + 7x24市场快讯 + 龙虎榜。

数据源均为akshare免费接口, 多源降级:
- 个股新闻: 东财 stock_news_em
- 市场快讯: 财联社电报 stock_info_global_cls → 东财 stock_info_global_em
- 龙虎榜: 东财 stock_lhb_detail_em
所有接口失败时返回空DataFrame, 不中断上层流程。
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta

import akshare as ak
import pandas as pd
import requests

from quantbox.data._util import call_with_timeout as _call
from quantbox.config import get_config

NEWS_COLUMNS = ["dt", "title", "content", "source", "url"]


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=NEWS_COLUMNS)


def _stock_news_em_direct(symbol: str, page_size: int = 30) -> pd.DataFrame:
    """东财个股资讯列表接口(np-listapi)直连实现。

    akshare的stock_news_em走search-api(需要有效cookie且pandas3下有解析bug),
    np-listapi端点无需cookie且在代理环境实测可达。
    """
    market = "1" if symbol.startswith(("6", "9", "5")) else "0"
    url = "https://np-listapi.eastmoney.com/comm/web/getListInfo"
    params = {
        "cfh": "1",
        "client": "web",
        "mTypeAndCode": f"{market}.{symbol}",
        "type": "1",
        "pageSize": str(page_size),
        "req_trace": str(int(time.time() * 1000)),
    }
    r = requests.get(url, params=params, timeout=get_config().data_source.stock_news_timeout_s)
    data = r.json()
    articles = ((data.get("data") or {}).get("list")) or []
    rows = []
    for a in articles:
        rows.append(
            {
                "dt": a.get("Art_ShowTime", ""),
                "title": a.get("Art_Title", ""),
                "content": "",
                "source": a.get("Author") or a.get("Np_dst", "东财"),
                "url": a.get("Art_Url", ""),
            }
        )
    return pd.DataFrame(rows, columns=NEWS_COLUMNS)


def stock_news(symbol: str, limit: int = 20) -> pd.DataFrame:
    """个股新闻(东财搜索接口直连), symbol为6位代码。返回[dt, title, content, source, url]。"""
    from quantbox.data.health import record as _health
    try:
        df = _call(_stock_news_em_direct, symbol, page_size=max(limit, 30))
    except Exception as exc:
        _health("news.stock_news", False, f"{type(exc).__name__}: {exc}")
        return _empty()
    if df is None or df.empty:
        _health("news.stock_news", False, "返回空")
        return _empty()
    _health("news.stock_news", True)
    df["dt"] = pd.to_datetime(df["dt"], errors="coerce")
    df = df.dropna(subset=["dt"]).sort_values("dt", ascending=False)
    return df.head(limit).reset_index(drop=True)


def market_telegraph(limit: int = 30) -> pd.DataFrame:
    """7x24快讯: 财联社电报优先, 失败降级到东财全球快讯。"""
    try:
        raw = _call(ak.stock_info_global_cls, symbol="全部")
        df = raw.rename(columns={"标题": "title", "内容": "content"})
        if {"发布日期", "发布时间"}.issubset(raw.columns):
            df["dt"] = pd.to_datetime(
                raw["发布日期"].astype(str) + " " + raw["发布时间"].astype(str),
                errors="coerce",
            )
        df["source"] = "财联社"
        df["url"] = ""
    except Exception:
        try:
            raw = _call(ak.stock_info_global_em)
            df = raw.rename(
                columns={"标题": "title", "摘要": "content", "发布时间": "dt", "链接": "url"}
            )
            df["dt"] = pd.to_datetime(df["dt"], errors="coerce")
            df["source"] = "东财"
        except Exception:
            return _empty()

    keep = [c for c in NEWS_COLUMNS if c in df.columns]
    df = df[keep].dropna(subset=["dt"]).sort_values("dt", ascending=False)
    return df.head(limit).reset_index(drop=True)


def news_heat(symbol: str, days: int = 3) -> dict:
    """个股新闻热度: 看"加速度"而非绝对条数。

    高热度是滞后指标(新闻满天飞时行情往往已走完), 有意义的是变化率:
    - heat_accel: 近N日日均条数 / 之前27日日均条数, >3表示关注度刚启动
    - cold_surge: 平时几乎没新闻(月均<=3条)的冷门股突然出新闻, 最领先的形态
    """
    df = stock_news(symbol, limit=50)
    if df.empty:
        return {"news_count": 0, "latest_news": "", "heat_accel": None, "cold_surge": False}
    now = datetime.now()
    cutoff = now - timedelta(days=days)
    recent = df[df["dt"] >= cutoff]
    older = df[(df["dt"] < cutoff) & (df["dt"] >= now - timedelta(days=30))]
    latest = str(df.iloc[0]["title"]) if len(df) else ""

    base_daily = len(older) / max(30 - days, 1)
    accel = None
    if base_daily > 0:
        accel = round((len(recent) / days) / base_daily, 1)
    # 窗口完整性: 50条全落在近几天说明是热股(样本被截断), 不能据此判断"平时冷门"
    window_complete = bool(len(df) < 50 or df["dt"].min() < cutoff)
    cold_surge = window_complete and len(recent) >= 2 and len(older) <= 3
    return {
        "news_count": int(len(recent)),
        "latest_news": latest[:60],
        "heat_accel": accel,
        "cold_surge": bool(cold_surge),
    }


def lhb_today(limit: int = 40) -> pd.DataFrame:
    """最近一个交易日龙虎榜(东财)。失败返回空。"""
    try:
        end = datetime.now()
        start = end - timedelta(days=7)
        raw = _call(
            ak.stock_lhb_detail_em,
            start_date=start.strftime("%Y%m%d"),
            end_date=end.strftime("%Y%m%d"),
        )
        if raw is None or raw.empty:
            return pd.DataFrame()
        df = raw.rename(
            columns={
                "代码": "symbol",
                "名称": "name",
                "上榜日": "date",
                "解读": "reason",
                "收盘价": "close",
                "涨跌幅": "pct_change",
                "龙虎榜净买额": "net_buy",
            }
        )
        keep = [c for c in ["symbol", "name", "date", "close", "pct_change", "net_buy", "reason"] if c in df.columns]
        df = df[keep].sort_values("date", ascending=False)
        return df.head(limit).reset_index(drop=True)
    except Exception:
        return pd.DataFrame()
