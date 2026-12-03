"""事件研究: 用历史行情实测各事件信号的前瞻超额收益, 自动校准选股权重。

方法(标准event study, 简化版):
1. 拉过去N个月的历史事件(增减持/回购/业绩预告/机构调研/龙虎榜机构/大宗/解禁)
2. 每个事件: 以公告日的下一个交易日收盘为基准, 计算+5/+10/+20交易日收益,
   减去沪深300同期收益 = 超额收益
3. 按信号key汇总: 样本数/平均超额/中位数/胜率/t值
4. 权重映射: weight = 平均10日超额 / 0.4%, |t|<1时减半, 截断到±5,
   样本<30的信号保留默认权重不校准
5. 结果写 reports/event_study_*.json + reports/event_weights.json(选股器自动读取)

解禁信号特殊处理: 衡量"解禁日前10个交易日"的超额(选股器惩罚的是临近解禁的抛压预期)。
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import akshare as ak
import pandas as pd

from quantbox.core.models import Market
from quantbox.data import ashare
from quantbox.data._util import call_with_timeout as _call
from quantbox.data.events import DEFAULT_WEIGHTS, _datacenter_report, _norm_code
from quantbox.data.signal_defs import (
    BLOCK_DISCOUNT_TH,
    BLOCK_PREMIUM_TH,
    FORECAST_BIG_PCT,
    HOLDER_DEC_BIG_RATIO,
    HOLDER_INC_BIG_RATIO,
    RESEARCH_HOT_ORGS,
    RESEARCH_MID_ORGS,
    RELEASE_BIG_RATIO,
    RELEASE_MID_RATIO,
    RELEASE_SMALL_RATIO,
)
from quantbox.data.store import DataStore
from quantbox.config import get_config
from quantbox.paths import REPORTS_DIR, WEIGHTS_PATH

HORIZONS = (5, 10, 20)
# 权重映射: 每0.4%的10日平均超额 = 1分, 与DEFAULT_WEIGHTS的量级对齐
EXCESS_PER_POINT = 0.004
MIN_SAMPLE = 30
WEIGHT_CAP = get_config().backtest.weight_cap


@dataclass
class RawEvent:
    key: str  # 信号key, 对应DEFAULT_WEIGHTS
    symbol: str
    date: pd.Timestamp  # 公告日(解禁为解禁日)


@dataclass
class EventStudy:
    months: int = 12
    max_per_signal: int = 300
    fetch_budget: int = 400  # 最多新下载多少只股票的日线
    time_budget_min: float = 25.0
    decluster: bool = True  # 每(信号,股票)最多留2个事件; 选股回测需要全量时间线时关闭
    store: DataStore = field(default_factory=lambda: DataStore())
    verbose: bool = True
    # 研究锚点。None=截至今天；qeval 校准必须传 train 截止日，禁止偷看 validation/holdout。
    as_of: datetime | pd.Timestamp | str | None = None
    # False=严格只读已有价格缓存；用于绑定数据指纹的 qeval 校准，禁止静默刷新 qfq 数据。
    refresh_cached: bool = True

    def _anchor(self) -> datetime:
        ts = pd.Timestamp(self.as_of) if self.as_of is not None else pd.Timestamp.now()
        if ts.tzinfo is not None:
            ts = ts.tz_localize(None)
        return ts.normalize().to_pydatetime()

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    # ---------------- 1. 历史事件采集 ----------------

    def collect_events(self) -> list[RawEvent]:
        now = self._anchor()
        # 留出20个交易日(约30天)的前瞻窗口, 否则最近事件算不出收益
        start = now - timedelta(days=int(self.months * 30.5) + 30)
        cutoff_fwd = now - timedelta(days=30)
        start_str = start.strftime("%Y-%m-%d")
        events: list[RawEvent] = []

        def _push(key: str, sym, dt) -> None:
            sym = _norm_code(sym)
            ts = pd.to_datetime(dt, errors="coerce")
            if not sym or pd.isna(ts):
                return
            # 北交所流动性差且数据源支持不稳, 与选股器口径一致直接排除
            if ashare.board_of(sym) == "北交所":
                return
            if ts < pd.Timestamp(start) or ts > pd.Timestamp(cutoff_fwd):
                return
            events.append(RawEvent(key, sym, ts.normalize()))

        # --- 增减持(东财datacenter直连, 带日期过滤) ---
        for direction, big_key, small_key, big_th in (
            ("增持", "holder_inc_big", "holder_inc", HOLDER_INC_BIG_RATIO),
            ("减持", "holder_dec_big", "holder_dec", HOLDER_DEC_BIG_RATIO),
        ):
            try:
                raw = _call(
                    _datacenter_report,
                    "RPT_SHARE_HOLDER_INCREASE",
                    filter_str=f'(DIRECTION="{direction}")(NOTICE_DATE>=\'{start_str}\')',
                    sort_columns="NOTICE_DATE",
                    sort_types="-1",
                    pages=30,
                    timeout=get_config().data_source.es_history_holder_timeout_s,
                )
                if raw is None or raw.empty:
                    raise RuntimeError("empty")
                # 同一(股票,公告日)可能多位股东, 按占流通合并成一个事件
                raw["ratio"] = pd.to_numeric(raw["CHANGE_FREE_RATIO"], errors="coerce").fillna(0)
                g = raw.groupby(["SECURITY_CODE", raw["NOTICE_DATE"].str[:10]])["ratio"].sum().reset_index()
                for _, r in g.iterrows():
                    key = big_key if float(r["ratio"]) >= big_th else small_key
                    _push(key, r["SECURITY_CODE"], r["NOTICE_DATE"])
                self._log(f"  历史[{direction}]: {len(g)} 个事件")
            except Exception as exc:  # noqa: BLE001
                self._log(f"  历史[{direction}]: 失败 {type(exc).__name__}")

        # --- 回购(预案日=leading信号) ---
        try:
            raw = _call(
                _datacenter_report,
                "RPTA_WEB_GETHGLIST_NEW",
                sort_columns="UPD,DIM_DATE,DIM_SCODE",
                sort_types="-1,-1,-1",
                pages=12,
                page_size=300,
                timeout=get_config().data_source.es_history_buyback_timeout_s,
            )
            if raw is None or raw.empty:
                raise RuntimeError("empty")
            n0 = len(events)
            plan = raw.dropna(subset=["REPURADVANCEDATE"]).drop_duplicates(["DIM_SCODE", "REPURADVANCEDATE"])
            for _, r in plan.iterrows():
                _push("buyback_plan", r["DIM_SCODE"], r["REPURADVANCEDATE"])
            done = raw[pd.to_numeric(raw["REPURAMOUNT"], errors="coerce").fillna(0) > 0]
            done = done.drop_duplicates(["DIM_SCODE", "UPDATEDATE"])
            for _, r in done.iterrows():
                _push("buyback_done", r["DIM_SCODE"], r["UPDATEDATE"])
            self._log(f"  历史[回购]: {len(events) - n0} 个事件")
        except Exception as exc:  # noqa: BLE001
            self._log(f"  历史[回购]: 失败 {type(exc).__name__}")

        # --- 业绩预告(近N个季度) ---
        n0 = len(events)
        q = now.replace(day=1)
        quarters = []
        while len(quarters) < max(2, self.months // 3 + 1):
            q = q - timedelta(days=1)
            q = q.replace(day=1)
            if q.month in (3, 6, 9, 12):
                nxt = (q + timedelta(days=32)).replace(day=1)
                quarters.append((nxt - timedelta(days=1)).strftime("%Y%m%d"))
        # 加上当前正在披露的一期
        cur = _latest_quarter_end_str(now)
        if cur not in quarters:
            quarters.insert(0, cur)
        for period in quarters:
            try:
                raw = _call(ak.stock_yjyg_em, date=period, timeout=get_config().data_source.es_history_forecast_timeout_s)
            except Exception:
                continue
            if raw is None or raw.empty:
                continue
            df = raw.drop_duplicates("股票代码")
            for _, r in df.iterrows():
                ftype = str(r.get("预告类型") or "")
                pct = pd.to_numeric(r.get("业绩变动幅度"), errors="coerce")
                if ftype in ("预增", "扭亏"):
                    key = "forecast_up_big" if pd.notna(pct) and pct >= FORECAST_BIG_PCT else "forecast_up"
                elif ftype in ("略增", "续盈"):
                    key = "forecast_mild_up"
                elif ftype in ("预减", "略减"):
                    key = "forecast_down"
                elif ftype in ("首亏", "续亏"):
                    key = "forecast_loss"
                else:
                    continue
                _push(key, r["股票代码"], r["公告日期"])
        self._log(f"  历史[业绩预告]: {len(events) - n0} 个事件 ({len(quarters)}期)")

        # --- 机构调研(逐条=一次调研公告) ---
        try:
            raw = _call(ak.stock_jgdy_tj_em, date=start.strftime("%Y%m%d"), timeout=get_config().data_source.es_history_research_timeout_s)
            if raw is None or raw.empty:
                raise RuntimeError("empty")
            n0 = len(events)
            raw["orgs"] = pd.to_numeric(raw["接待机构数量"], errors="coerce").fillna(0)
            raw = raw.drop_duplicates(["代码", "公告日期"])
            for _, r in raw.iterrows():
                if r["orgs"] >= RESEARCH_HOT_ORGS:
                    _push("research_hot", r["代码"], r["公告日期"])
                elif r["orgs"] >= RESEARCH_MID_ORGS:
                    _push("research_mid", r["代码"], r["公告日期"])
            self._log(f"  历史[机构调研]: {len(events) - n0} 个事件")
        except Exception as exc:  # noqa: BLE001
            self._log(f"  历史[机构调研]: 失败 {type(exc).__name__}")

        # --- 龙虎榜机构(按季度分块) ---
        n0 = len(events)
        chunk_end = now
        while chunk_end > start:
            chunk_start = max(chunk_end - timedelta(days=92), start)
            try:
                raw = _call(
                    ak.stock_lhb_jgmmtj_em,
                    start_date=chunk_start.strftime("%Y%m%d"),
                    end_date=chunk_end.strftime("%Y%m%d"),
                    timeout=get_config().data_source.es_history_lhb_timeout_s,
                )
                if raw is not None and not raw.empty:
                    raw["net"] = pd.to_numeric(raw["机构买入净额"], errors="coerce").fillna(0)
                    for _, r in raw.iterrows():
                        key = "lhb_inst_buy" if r["net"] > 0 else "lhb_inst_sell"
                        _push(key, r["代码"], r["上榜日期"])
            except Exception:
                pass
            chunk_end = chunk_start
        self._log(f"  历史[龙虎榜机构]: {len(events) - n0} 个事件")

        # --- 大宗交易(按月分块) ---
        n0 = len(events)
        chunk_end = now
        while chunk_end > start:
            chunk_start = max(chunk_end - timedelta(days=30), start)
            try:
                raw = _call(
                    ak.stock_dzjy_mrtj,
                    start_date=chunk_start.strftime("%Y%m%d"),
                    end_date=chunk_end.strftime("%Y%m%d"),
                    timeout=get_config().data_source.es_history_block_timeout_s,
                )
                if raw is not None and not raw.empty:
                    raw["prem"] = pd.to_numeric(raw["折溢率"], errors="coerce")
                    for _, r in raw.iterrows():
                        p = r["prem"]
                        if pd.isna(p):
                            continue
                        # 折溢率为小数口径(0.05=5%, 实测范围约±0.3),
                        # 阈值与 events.block_trades 的线上口径保持一致
                        if p >= BLOCK_PREMIUM_TH:
                            _push("block_premium", r["证券代码"], r["交易日期"])
                        elif p <= BLOCK_DISCOUNT_TH:
                            _push("block_discount", r["证券代码"], r["交易日期"])
            except Exception:
                pass
            chunk_end = chunk_start
        self._log(f"  历史[大宗交易]: {len(events) - n0} 个事件")

        # --- 解禁(事件日=解禁日, 研究其前10个交易日的抛压) ---
        try:
            raw = _call(
                ak.stock_restricted_release_detail_em,
                start_date=start.strftime("%Y%m%d"),
                end_date=cutoff_fwd.strftime("%Y%m%d"),
                timeout=get_config().data_source.es_history_release_timeout_s,
            )
            if raw is None or raw.empty:
                raise RuntimeError("empty")
            n0 = len(events)
            raw["ratio"] = pd.to_numeric(raw["占解禁前流通市值比例"], errors="coerce").fillna(0) * 100
            g = raw.groupby(["股票代码", "解禁时间"])["ratio"].sum().reset_index()
            for _, r in g.iterrows():
                ratio = float(r["ratio"])
                if ratio >= RELEASE_BIG_RATIO:
                    key = "release_big"
                elif ratio >= RELEASE_MID_RATIO:
                    key = "release_mid"
                elif ratio >= RELEASE_SMALL_RATIO:
                    key = "release_small"
                else:
                    continue
                _push(key, r["股票代码"], r["解禁时间"])
            self._log(f"  历史[解禁]: {len(events) - n0} 个事件")
        except Exception as exc:  # noqa: BLE001
            self._log(f"  历史[解禁]: 失败 {type(exc).__name__}")

        # 去重 + 单股去聚集 + 每信号采样
        uniq: dict[tuple, RawEvent] = {}
        for e in events:
            uniq[(e.key, e.symbol, e.date)] = e
        events = list(uniq.values())
        if self.decluster:
            # 同一(信号,股票)最多保留2个最近事件: 龙虎榜常客/连环减持股会贡献大量
            # 高度相关的样本, 把统计拉向"高波动动量股"
            per_ks: dict[tuple, list[RawEvent]] = {}
            for e in events:
                per_ks.setdefault((e.key, e.symbol), []).append(e)
            declustered: list[RawEvent] = []
            for evs in per_ks.values():
                evs.sort(key=lambda x: x.date, reverse=True)
                declustered.extend(evs[:2])
        else:
            declustered = events
        rng = random.Random(42)
        by_key: dict[str, list[RawEvent]] = {}
        for e in declustered:
            by_key.setdefault(e.key, []).append(e)
        sampled: list[RawEvent] = []
        for key, evs in by_key.items():
            if len(evs) > self.max_per_signal:
                evs = rng.sample(evs, self.max_per_signal)
            sampled.extend(evs)
        self._log(
            f"事件采集完成: {len(events)} -> 去聚集 {len(declustered)} -> 采样后 {len(sampled)}"
            f" (每信号<={self.max_per_signal}{', 每股每信号<=2' if self.decluster else ''})"
        )
        return sampled

    # ---------------- 2. 前瞻收益计算 ----------------

    def compute(self, events: list[RawEvent]) -> pd.DataFrame:
        """返回逐事件收益表: key, symbol, date, ret5/10/20, exc5/10/20"""
        t_start = time.monotonic()
        idx_df = ashare.fetch_index_daily("sh000300", bars=600)
        if idx_df.empty:
            raise RuntimeError("沪深300指数不可用, 无法计算超额")
        idx_close = idx_df["close"]

        by_symbol: dict[str, list[RawEvent]] = {}
        for e in events:
            by_symbol.setdefault(e.symbol, []).append(e)
        # 已有缓存的优先, 其余按事件数降序用下载预算
        cached = {s for s in by_symbol if self.store.load(Market.ASHARE, s) is not None}
        order = sorted(by_symbol, key=lambda s: (s not in cached, -len(by_symbol[s])))

        rows = []
        fetched_new = 0
        skipped_budget = 0
        consec_fail = 0
        cooled_down = False
        start_hist = self._anchor() - timedelta(days=550)
        for n_sym, sym in enumerate(order):
            if time.monotonic() - t_start > self.time_budget_min * 60:
                self._log(f"  时间预算用尽, 剩余 {len(order) - n_sym} 只股票跳过")
                break
            df = None
            try:
                if sym in cached:
                    df = self.store.load(Market.ASHARE, sym)
                    # 缓存太旧会算不出近期事件的前瞻收益, 增量补一下
                    if (
                        self.refresh_cached
                        and df is not None
                        and (datetime.now() - df.index[-1].to_pydatetime()).days > 7
                    ):
                        try:
                            df = self.store.update(Market.ASHARE, sym)
                        except Exception:
                            pass  # 更新失败就用旧缓存, 老事件仍可计算
                else:
                    if fetched_new >= self.fetch_budget:
                        skipped_budget += 1
                        continue
                    fetched_new += 1
                    df = self.store.update(Market.ASHARE, sym, start=start_hist)
                    time.sleep(0.3)  # 节流, 避免连环下载触发数据源限流
                consec_fail = 0
            except Exception:
                consec_fail += 1
                # 连续失败大概率是限流/断网: 先冷却一次, 再不行就只用缓存
                if consec_fail >= 8:
                    if not cooled_down:
                        self._log("  连续下载失败, 冷却30s后重试...")
                        time.sleep(30)
                        cooled_down = True
                        consec_fail = 0
                    else:
                        self._log("  数据源持续不可用, 剩余股票只用本地缓存")
                        self.fetch_budget = 0
                        consec_fail = 0
                continue
            if df is None or len(df) < 30:
                continue
            close = df["close"]
            dates = df.index
            for e in by_symbol[sym]:
                if e.key.startswith("release"):
                    # 解禁: 解禁日前10个交易日 -> 解禁日
                    i_rel = int(dates.searchsorted(e.date))
                    i0 = i_rel - 10
                    if i0 < 0 or i_rel >= len(dates):
                        continue
                    r = {"key": e.key, "symbol": sym, "date": e.date}
                    ret = float(close.iloc[i_rel] / close.iloc[i0] - 1)
                    exc = ret - _index_ret(idx_close, dates[i0], dates[i_rel])
                    # 统一放在10日档口径
                    r["ret10"], r["exc10"] = ret, exc
                    r["mom20"] = float(close.iloc[i0] / close.iloc[i0 - 20] - 1) if i0 >= 20 else None
                    rows.append(r)
                    continue
                # 常规事件: 公告日后第一个交易日收盘起算
                i0 = int(dates.searchsorted(e.date, side="right"))
                if i0 >= len(dates):
                    continue
                r = {"key": e.key, "symbol": sym, "date": e.date}
                # 事件时点的20日动量: 用于动量分层去偏(牛市里事件效应会被动量效应淹没)
                r["mom20"] = float(close.iloc[i0] / close.iloc[i0 - 20] - 1) if i0 >= 20 else None
                got = False
                for h in HORIZONS:
                    i1 = i0 + h
                    if i1 >= len(dates):
                        continue
                    ret = float(close.iloc[i1] / close.iloc[i0] - 1)
                    exc = ret - _index_ret(idx_close, dates[i0], dates[i1])
                    r[f"ret{h}"], r[f"exc{h}"] = ret, exc
                    got = True
                if got:
                    rows.append(r)
            if self.verbose and (n_sym + 1) % 100 == 0:
                self._log(f"  行情进度 {n_sym + 1}/{len(order)} (新下载{fetched_new})")

        if skipped_budget:
            self._log(f"  下载预算({self.fetch_budget})用尽, {skipped_budget} 只未缓存股票跳过")
        return pd.DataFrame(rows)

    # ---------------- 2.5 动量匹配对照组 ----------------

    def control_panel(self, n_symbols: int = 700, per_symbol: int = 2) -> pd.DataFrame:
        """随机(股票,日期)对照样本, 只用本地缓存不联网。

        事件股常是高动量/高波动股, 牛市里它们本来就跑赢指数——直接对比指数会把
        "动量效应"错记成"事件效应"。对照组按事件时点的20日动量分桶做基准。
        """
        idx_df = ashare.fetch_index_daily("sh000300", bars=600)
        idx_close = idx_df["close"] if not idx_df.empty else None
        if idx_close is None:
            return pd.DataFrame()
        start_ts, cutoff_ts = self._window()
        rng = random.Random(7)

        folder = Path(self.store.root) / "ashare"
        files = sorted(folder.glob("*_1d.parquet"))
        rng.shuffle(files)
        rows = []
        used = 0
        for f in files:
            if used >= n_symbols:
                break
            sym = f.stem.rsplit("_", 1)[0]
            if ashare.board_of(sym) == "北交所":
                continue
            try:
                df = pd.read_parquet(f)
            except Exception:
                continue
            if df is None or len(df) < 60:
                continue
            used += 1
            close = df["close"]
            dates = df.index
            lo = int(dates.searchsorted(start_ts))
            hi = int(dates.searchsorted(cutoff_ts))
            eligible = [i for i in range(max(lo, 25), min(hi, len(dates) - 21))]
            if not eligible:
                continue
            for i0 in rng.sample(eligible, min(per_symbol, len(eligible))):
                r = {
                    "symbol": sym,
                    "mom20": float(close.iloc[i0] / close.iloc[i0 - 20] - 1),
                }
                for h in HORIZONS:
                    ret = float(close.iloc[i0 + h] / close.iloc[i0] - 1)
                    r[f"exc{h}"] = ret - _index_ret(idx_close, dates[i0], dates[i0 + h])
                rows.append(r)
        self._log(f"  对照组: {used} 只股票 x {per_symbol} = {len(rows)} 个随机样本")
        return pd.DataFrame(rows)

    def _window(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        now = self._anchor()
        start = now - timedelta(days=int(self.months * 30.5) + 30)
        cutoff = now - timedelta(days=30)
        # normalize去掉时分秒: parquet索引可能是秒级单位, 带微秒的时间戳无法无损转换
        return pd.Timestamp(start).normalize(), pd.Timestamp(cutoff).normalize()

    # ---------------- 3. 汇总与权重 ----------------

    # 动量分桶边界(事件时点20日涨幅): 对照组按同桶均值做基准
    MOM_BINS = (-1e9, -0.05, 0.02, 0.10, 0.25, 1e9)

    @classmethod
    def _mom_bucket(cls, v) -> int:
        if v is None or pd.isna(v):
            return 2  # 无动量数据归中性桶
        for i in range(len(cls.MOM_BINS) - 1):
            if cls.MOM_BINS[i] <= v < cls.MOM_BINS[i + 1]:
                return i
        return len(cls.MOM_BINS) - 2

    @classmethod
    def summarize(cls, detail: pd.DataFrame, control: pd.DataFrame | None = None) -> pd.DataFrame:
        """按信号汇总。若给了对照组, 额外算动量匹配调整后超额(adj*)。

        adj = 事件超额 - 同动量桶随机样本的平均超额, 剔除"事件股本来就是动量股"的混淆。
        """
        detail = detail.copy()
        ctrl_mean: dict[tuple[int, int], float] = {}
        have_ctrl = control is not None and not control.empty
        if have_ctrl:
            control = control.copy()
            control["bucket"] = control["mom20"].map(cls._mom_bucket)
            for h in HORIZONS:
                col = f"exc{h}"
                if col in control.columns:
                    for b, g in control.groupby("bucket"):
                        s = g[col].dropna()
                        if len(s) >= 20:
                            ctrl_mean[(b, h)] = float(s.mean())
            detail["bucket"] = detail["mom20"].map(cls._mom_bucket)
            for h in HORIZONS:
                col = f"exc{h}"
                if col in detail.columns:
                    detail[f"adj{h}"] = detail.apply(
                        lambda r, hh=h: r[f"exc{hh}"] - ctrl_mean.get((r["bucket"], hh), 0.0)
                        if pd.notna(r.get(f"exc{hh}")) else None,
                        axis=1,
                    )

        out = []
        for key, g in detail.groupby("key"):
            row: dict = {"key": key, "n": len(g)}
            # B6: 分段一致性(前/后半年各算 adj10/exc 10日均值, 符号不一致权重减半)
            if "date" in g.columns:
                _dates = pd.to_datetime(g["date"], errors="coerce").dropna()
                if len(_dates) >= 10:
                    _mid = _dates.median()
                    for _prefix in ("adj", "exc"):
                        _col = f"{_prefix}10"
                        if _col not in g.columns:
                            continue
                        _s1 = g.loc[_dates <= _mid, _col].dropna()
                        _s2 = g.loc[_dates > _mid, _col].dropna()
                        if len(_s1) >= 5 and len(_s2) >= 5:
                            _m1 = float(_s1.mean())
                            _m2 = float(_s2.mean())
                            row[f"{_col}_mean_split1"] = _m1
                            row[f"{_col}_mean_split2"] = _m2
                            row[f"{_col}_split_agree"] = bool((_m1 > 0) == (_m2 > 0))
            for h in HORIZONS:
                for prefix in ("exc", "adj"):
                    col = f"{prefix}{h}"
                    if col not in g.columns:
                        continue
                    s = g[col].dropna()
                    if s.empty:
                        continue
                    row[f"{col}_mean"] = float(s.mean())
                    row[f"{col}_med"] = float(s.median())
                    row[f"{col}_win"] = float((s > 0).mean())
                    if len(s) > 2 and s.std() > 0:
                        row[f"{col}_t"] = float(s.mean() / (s.std() / len(s) ** 0.5))
            out.append(row)
        df = pd.DataFrame(out).set_index("key")
        sort_col = "adj10_mean" if have_ctrl and "adj10_mean" in df.columns else "exc10_mean"
        return df.sort_values(sort_col, ascending=False, na_position="last")

    @staticmethod
    def derive_weights(summary: pd.DataFrame) -> tuple[dict[str, float], dict]:
        """动量调整后的10日超额 -> 权重(无调整列时退回原始超额)。

        B6 稳健化:
        - 校准只调"幅度"不翻"方向": 实测方向与先验相反的信号最终权重归零
        - 分段一致性: 前/后半年 adj10 符号不一致 -> 权重再乘0.5
        - 权重收缩: final = 0.5*DEFAULT + 0.5*calibrated (校准是对先验的修正不是替换)
        - 顶格(|w|==WEIGHT_CAP)信号记录警示

        返回 (weights, meta) 其中 meta 含 split_agreement/capped_signals。
        """
        weights: dict[str, float] = {}
        split_agreement: dict[str, bool] = {}
        capped_signals: list[str] = []
        direction_conflicts: list[str] = []
        for key, r in summary.iterrows():
            if key not in DEFAULT_WEIGHTS:
                continue
            n = int(r.get("n") or 0)
            mean10 = r.get("adj10_mean")
            t = r.get("adj10_t")
            if mean10 is None or pd.isna(mean10):
                mean10 = r.get("exc10_mean")
                t = r.get("exc10_t")
            if n < MIN_SAMPLE or mean10 is None or pd.isna(mean10):
                continue
            w = float(mean10) / EXCESS_PER_POINT
            if t is None or pd.isna(t) or abs(t) < 1.0:
                w *= 0.5  # 统计不显著 -> 向0收缩
            prior = DEFAULT_WEIGHTS[key]
            if prior * w < 0:
                # 方向与先验矛盾：信号视为无效而不是反向使用。必须在最终权重层
                # 直接归零；旧实现随后又做 0.5*prior 收缩，实际残留半个先验，
                # 与规则/报告“归零”的语义不符。
                weights[key] = 0.0
                direction_conflicts.append(key)
                continue
            # B6: 分段一致性(前/后半年符号不一致 -> 权重再减半)
            agree = r.get("adj10_split_agree")
            if agree is None:
                agree = r.get("exc10_split_agree")
            if agree is not None and not bool(agree):
                w *= 0.5
                split_agreement[key] = False
            elif agree is not None:
                split_agreement[key] = True
            # agree is None(无分段数据/样本不足)时不写入 split_agreement, 省略键表示"未知"
            # 截断(记录顶格信号: 校准值触及±WEIGHT_CAP=过拟合指标, 收缩后可能已低于cap)
            if abs(w) >= WEIGHT_CAP:
                capped_signals.append(key)
            w = max(-WEIGHT_CAP, min(WEIGHT_CAP, w))
            # B6: 权重收缩(校准是对先验的修正, 不是替换)
            w = 0.5 * prior + 0.5 * w
            weights[key] = round(w, 1)
        return weights, {
            "split_agreement": split_agreement,
            "capped_signals": capped_signals,
            "direction_conflicts": direction_conflicts,
        }

    # ---------------- 入口 ----------------

    def run(self, report_dir: str | Path | None = None, apply: bool = True) -> tuple[pd.DataFrame, dict]:
        if report_dir is None:
            report_dir = REPORTS_DIR
        report_dir = Path(report_dir)
        self._log("== 1/3 采集历史事件 ==")
        events = self.collect_events()
        if not events:
            raise RuntimeError("未采集到任何历史事件")
        self._log("== 2/3 计算前瞻超额收益(行情按需下载, 有缓存则快) ==")
        detail = self.compute(events)
        if detail.empty:
            raise RuntimeError("无法计算任何事件收益(行情不可用)")
        self._log(f"== 3/3 汇总 {len(detail)} 个有效事件 (动量匹配对照去偏) ==")
        control = self.control_panel()
        summary = self.summarize(detail, control=control)
        weights, wmeta = self.derive_weights(summary)

        report_dir.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d")
        # B6: 顶格信号警示文案
        capped = wmeta.get("capped_signals", [])
        capped_warn = ""
        if capped:
            capped_warn = f" ⚠ 校准值顶格(触及±{WEIGHT_CAP:g}): {','.join(capped)} - 过拟合信号, 建议看分段一致性(收缩后最终权重可能已低于上限)"
        payload = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "as_of": self._anchor().strftime("%Y-%m-%d"),
            "event_window": [str(x.date()) for x in self._window()],
            "months": self.months,
            "num_events": int(len(detail)),
            "horizons": list(HORIZONS),
            "stats": json.loads(summary.reset_index().to_json(orient="records", force_ascii=False)),
            "derived_weights": weights,
            "split_agreement": wmeta.get("split_agreement", {}),
            "capped_signals": capped,
            "direction_conflicts": wmeta.get("direction_conflicts", []),
            "note": (
                "exc*=相对沪深300超额; adj*=再减去同20日动量桶随机对照的均值(动量去偏); "
                "解禁类为解禁日前10交易日, 记在10日档; 方向与先验矛盾的信号权重归零; "
                "B6: 分段不一致权重减半, 权重收缩0.5*默认+0.5*校准"
            ),
        }
        report_name = f"event_study_{stamp}"
        if self.as_of is not None:
            report_name += f"_asof_{self._anchor():%Y%m%d}"
        (report_dir / f"{report_name}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if apply and weights:
            wpath = report_dir / "event_weights.json"
            data = {**weights, "_meta": {
                "generated_at": payload["generated_at"],
                "as_of": payload["as_of"],
                "event_window": payload["event_window"],
                "months": self.months,
                "num_events": payload["num_events"],
                "split_agreement": wmeta.get("split_agreement", {}),
                "capped_signals": capped,
                "direction_conflicts": wmeta.get("direction_conflicts", []),
            }}
            wpath.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            self._log(f"校准权重已写入 {wpath} (选股器自动生效){capped_warn}")
        return summary, weights


def _latest_quarter_end_str(now: datetime) -> str:
    d = now.date().replace(day=1)
    while d.month not in (3, 6, 9, 12):
        d = (d - timedelta(days=1)).replace(day=1)
    nxt = (d + timedelta(days=32)).replace(day=1)
    return (nxt - timedelta(days=1)).strftime("%Y%m%d")


def _index_ret(idx_close: pd.Series, d0, d1) -> float:
    i0 = idx_close.index.searchsorted(d0, side="right") - 1
    i1 = idx_close.index.searchsorted(d1, side="right") - 1
    if i0 < 0 or i1 < 0 or i1 <= i0:
        return 0.0
    return float(idx_close.iloc[i1] / idx_close.iloc[i0] - 1)
