"""ML截面排序器 (LightGBM): 学习"哪些特征组合预示未来一周跑赢"。

qlib的核心思想, 不带qlib的框架税:
1. 特征: 每(股票,信号日)一行 —— 动量/位置/量能/波动/相对强度/事件分 + B5基本面(roe/np_yoy/rev_yoy) 共19个因子
2. 标签: 未来5个交易日收益的截面分位(rank pct, 只学"相对强弱"不学绝对涨跌)
3. walk-forward: 前6个月起步训练, 每月滚动重训, 预测下个月(带5日embargo防泄漏)
4. 评估: 样本外Rank IC/ICIR + TopK轮动净值(与选股回测同一执行引擎, 直接可比)

产出:
- data/ml_model.txt: 最终全量训练的模型(今日打分用)
- reports/ml_eval_*.json: walk-forward评估报告
- screen命令检测到模型文件时自动输出"ML排序榜"

局限: 训练池在有PIT快照的日期使用当时可交易池，未覆盖日期仍退回本地缓存并标 pit_coverage;
样本约14个月, 每季度应重训;
事件特征训练用历史采集器、线上用实时快照, 口径有细微差异。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from quantbox.data import ashare
from quantbox.data.store import DataStore
from quantbox.paths import ML_MODEL_PATH, REPORTS_DIR

FEATURES = [
    "ret5", "ret10", "ret20", "ret60",
    "pos_250", "dist_ma20", "dist_ma60", "ma60_slope",
    "vol_ratio", "amt_ratio", "volat20", "rsi14", "macd_hist",
    "rs20", "event_score", "release_fwd",
    # ML 特征分列: 事件按类别拆分(forecast/holder/buyback/research/block/lhb)
    # event_score 仍保留(聚合分, 向后兼容旧模型); 新模型重训后可学各类别独立贡献
    "ev_forecast", "ev_holder", "ev_buyback", "ev_research", "ev_block", "ev_lhb",
    # B5: 基本面因子(PIT, 按信号日 get_asof 填充, 缺失填 NaN 由 LightGBM 原生处理)
    "roe", "np_yoy", "rev_yoy",
]
LABEL_FWD_DAYS = 5
MODEL_PATH = ML_MODEL_PATH


# ---------------- 特征工程(向量化, 全历史一次算完) ----------------


def build_features(df: pd.DataFrame, index_close: pd.Series | None) -> pd.DataFrame:
    """对单只股票整段日线算特征矩阵(index=日期)。仅用截至当日的数据, 无未来函数。"""
    close = df["close"]
    out = pd.DataFrame(index=df.index)

    for n in (5, 10, 20, 60):
        out[f"ret{n}"] = close.pct_change(n)

    roll_min = close.rolling(250, min_periods=120).min()
    roll_max = close.rolling(250, min_periods=120).max()
    rng = (roll_max - roll_min).replace(0, np.nan)
    out["pos_250"] = (close - roll_min) / rng

    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()
    out["dist_ma20"] = close / ma20 - 1
    out["dist_ma60"] = close / ma60 - 1
    out["ma60_slope"] = ma60.pct_change(10)

    vol = df["volume"].astype(float)
    out["vol_ratio"] = vol.rolling(5).mean() / vol.rolling(20).mean().shift(5)
    if "amount" in df.columns and df["amount"].notna().any():
        amt = df["amount"].astype(float)
    else:
        amt = vol * 100 * close
    out["amt_ratio"] = amt.rolling(5).mean() / amt.rolling(60).mean()

    out["volat20"] = close.pct_change().rolling(20).std()

    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    out["rsi14"] = 100 - 100 / (1 + rs)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    out["macd_hist"] = (dif - dea) / close

    if index_close is not None:
        idx_ret20 = index_close.pct_change(20)
        idx_aligned = idx_ret20.reindex(df.index, method="ffill")
        out["rs20"] = out["ret20"] - idx_aligned
    else:
        out["rs20"] = 0.0

    # 事件特征由调用方按symbol填充(训练:历史采集器 / 线上:实时快照)
    out["event_score"] = 0.0
    out["release_fwd"] = 0.0
    # ML 特征分列: 各事件类别独立 30 日滚动和
    for cat in ("forecast", "holder", "buyback", "research", "block", "lhb"):
        out[f"ev_{cat}"] = 0.0
    return out


def _event_series(ev_sym: pd.DataFrame, dates: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series, dict[str, pd.Series]]:
    """单只股票的事件分时间线: (常规事件30日滚动和, 解禁未来45日负担, 各类别分)。

    各类别分: forecast/holder/buyback/research/block/lhb 各自 30 日滚动和,
    供 ML 特征分列(区分事件类型驱动)。
    """
    regular = pd.Series(0.0, index=dates)
    release = pd.Series(0.0, index=dates)
    cats = {c: pd.Series(0.0, index=dates) for c in ("forecast", "holder", "buyback", "research", "block", "lhb")}
    if ev_sym is None or ev_sym.empty:
        return regular, release, cats
    from quantbox.data.events import EVENT_CATEGORY
    for _, e in ev_sym.iterrows():
        d, w = e["date"], float(e["weight"])
        key = str(e["key"])
        known = pd.to_datetime(e.get("known_at"), errors="coerce")
        if key.startswith("release"):
            if pd.isna(known):
                continue
            # 解禁日前45天开始计入"临近解禁负担"
            mask = (
                (dates >= known)
                & (dates > d - pd.Timedelta(days=45))
                & (dates <= d)
            )
            release[mask] += w
        else:
            visible = max(pd.Timestamp(d), pd.Timestamp(known)) if pd.notna(known) else pd.Timestamp(d)
            mask = (dates >= visible) & (dates < d + pd.Timedelta(days=30))
            regular[mask] += w
            # 类别分列
            cat = EVENT_CATEGORY.get(key)
            if cat and cat in cats:
                cats[cat][mask] += w
    return regular, release, cats


# ---------------- 训练器 ----------------


@dataclass
class MLRanker:
    months: int = 12  # 样本月数(受事件历史限制, 与screen-backtest共用缓存)
    rebalance_days: int = 5
    top_n: int = 10
    min_price: float = 3.0
    min_amount: float = 1e8
    train_min_months: int = 6
    embargo_days: int = 5
    store: DataStore = field(default_factory=lambda: DataStore())
    verbose: bool = True
    objective: str = "regression"  # B9: "regression" | "lambdarank"
    # qeval(P2-A): 可选日期窗口, 供 harness 按 train/validation/holdout 三段评估。
    #   end_date       —— 数据末端(默认 None=最新交易日), 用于切掉未来数据划 split。
    #   oos_start_date —— 样本外评估窗口起点(默认 None=按 train_min_months 起步)。
    #                     设为 split 起点时, OOS 测试日严格落在该 split 窗口内, 训练只用
    #                     其之前的数据(walk-forward + embargo), 让 OOS IC 对齐 split 语义。
    # 二者均 None 时行为与历史完全一致(最新往前 months, train_min_months 后开始 OOS)。
    end_date: pd.Timestamp | None = None
    oos_start_date: pd.Timestamp | None = None
    # qeval 传入的事件权重快照；避免训练/holdout 间全局权重文件漂移。
    event_weights: dict[str, float] | None = None
    # 点3: 与 screener 共用 PIT 股票池和陈旧规则，避免 ML 训练在另一套历史可交易池上。
    pit_aware: bool = True
    pit_max_age_days: int = 10
    event_sources: tuple[str, ...] | list[str] | None = None
    strict_event_coverage: bool = False
    _pit_coverage: float = field(default=0.0, init=False, repr=False)
    _events_cache_path: Path | None = field(default=None, init=False, repr=False)
    _event_lineage_report: dict = field(default_factory=dict, init=False, repr=False)

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    # ---- 数据集 ----

    def build_dataset(self):
        from quantbox.research.screen_backtest import ScreenBacktest

        sb = ScreenBacktest(
            months=self.months,
            store=self.store,
            verbose=self.verbose,
            event_weights=self.event_weights,
            pit_aware=self.pit_aware,
            pit_max_age_days=self.pit_max_age_days,
            event_sources=self.event_sources,
            strict_event_coverage=self.strict_event_coverage,
        )
        universe = sb._load_universe()
        self._log(f"股票池: {len(universe)} 只")
        ev_df = sb._load_events()
        self._events_cache_path = sb._events_cache_path
        self._event_lineage_report = dict(sb._event_lineage_report)
        ev_by_sym = dict(tuple(ev_df.groupby("symbol"))) if not ev_df.empty else {}

        idx_df = ashare.fetch_index_daily("sh000300", bars=600)
        if idx_df.empty:
            raise RuntimeError("沪深300指数不可用")
        idx_close = idx_df["close"]

        # qeval(P2-A): end_date 切掉未来数据划 split; 默认最新交易日(行为不变)
        end = pd.Timestamp(self.end_date) if self.end_date is not None else idx_close.index[-1]
        start = end - pd.Timedelta(days=int(self.months * 30.5))
        calendar = idx_close.index[(idx_close.index >= start) & (idx_close.index <= end)]
        signal_days = list(calendar[:: self.rebalance_days])
        pit_snaps = sb._load_pit_snapshots() if self.pit_aware else []
        pit_by_day = {
            pd.Timestamp(t): sb._pit_set_for(pit_snaps, pd.Timestamp(t), self.pit_max_age_days)
            for t in signal_days
        } if pit_snaps else {}
        self._pit_coverage = (
            sum(1 for value in pit_by_day.values() if value is not None) / len(signal_days)
            if signal_days else 0.0
        )

        rows = []
        n_done = 0
        # B5: 预加载基本面数据, 按symbol分组, 用searchsorted做PIT查找(高效)
        from quantbox.data.fundamentals import _load as _load_fund
        _fund_df = _load_fund()
        _fund_by_sym: dict[str, pd.DataFrame] = {}
        if not _fund_df.empty:
            _fund_by_sym = {s: g.sort_values("ann_date") for s, g in _fund_df.groupby("symbol")}
        for sym, df in universe.items():
            feats = build_features(df, idx_close)
            reg, rel, cats = _event_series(ev_by_sym.get(sym), df.index)
            feats["event_score"] = reg
            feats["release_fwd"] = rel
            # ML 特征分列: 各事件类别独立填充
            for cat, ser in cats.items():
                feats[f"ev_{cat}"] = ser
            # B5: 基本面因子按信号日 PIT 填充(ann_date <= 信号日的最新财报, 缺失填 NaN)
            feats["roe"] = np.nan
            feats["np_yoy"] = np.nan
            feats["rev_yoy"] = np.nan
            _fsym = _fund_by_sym.get(str(sym).zfill(6))
            if _fsym is not None and not _fsym.empty:
                _ann = _fsym["ann_date"].values  # datetime64 数组(已排序)
                for t in signal_days:
                    _idx = int(np.searchsorted(_ann, np.datetime64(t), side="right")) - 1
                    if _idx >= 0:
                        _r = _fsym.iloc[_idx]
                        _mask = feats.index == t
                        if _mask.any():
                            # 与 score_today 保持一致: 显式 pd.notna 守卫, 防止 None/对象类型混入训练帧
                            feats.loc[_mask, "roe"] = float(_r["roe"]) if pd.notna(_r["roe"]) else np.nan
                            feats.loc[_mask, "np_yoy"] = float(_r["np_yoy"]) if pd.notna(_r["np_yoy"]) else np.nan
                            feats.loc[_mask, "rev_yoy"] = float(_r["rev_yoy"]) if pd.notna(_r["rev_yoy"]) else np.nan
            close = df["close"]
            fwd = close.shift(-LABEL_FWD_DAYS) / close - 1  # 标签: 未来5日收益

            # 只在信号日采样
            pos_idx = df.index.searchsorted(signal_days)
            for k, t in enumerate(signal_days):
                pit_set = pit_by_day.get(pd.Timestamp(t))
                if pit_set is not None and sym not in pit_set:
                    continue
                i = pos_idx[k]
                if i >= len(df.index) or df.index[i] != t:
                    continue
                if i < 140:
                    continue
                px = float(close.iloc[i])
                if px < self.min_price:
                    continue
                if "amount" in df.columns and pd.notna(df["amount"].iloc[i]):
                    amt5 = float(df["amount"].iloc[max(0, i - 4): i + 1].mean())
                else:
                    amt5 = float((df["volume"].iloc[max(0, i - 4): i + 1] * 100 * close.iloc[max(0, i - 4): i + 1]).mean())
                if amt5 < self.min_amount:
                    continue
                row = feats.iloc[i]
                if row[["ret20", "pos_250", "volat20"]].isna().any():
                    continue
                # 点4(embargo精确化): 标签是"未来 LABEL_FWD_DAYS 个**交易日**"收益, 其覆盖到
                # 该股自身第 i+LABEL_FWD_DAYS 根 bar 的收盘。记录这个 label_end_date, 供
                # walk-forward 训练时按"标签结束日 < 测试期起点"精确隔离(而非按日历日近似)。
                le_pos = i + LABEL_FWD_DAYS
                label_end = df.index[le_pos] if le_pos < len(df.index) else pd.NaT
                rows.append({
                    "symbol": sym, "date": t, "label_raw": float(fwd.iloc[i]) if pd.notna(fwd.iloc[i]) else np.nan,
                    "label_end_date": label_end,
                    **{f: float(row[f]) if pd.notna(row[f]) else np.nan for f in FEATURES},
                })
            n_done += 1
            if self.verbose and n_done % 400 == 0:
                self._log(f"  特征进度 {n_done}/{len(universe)}")

        data = pd.DataFrame(rows)
        # 点4: label_end_date 归一为 datetime, 供 walk-forward 精确 embargo(下游按它切训练集)
        if "label_end_date" in data.columns:
            data["label_end_date"] = pd.to_datetime(data["label_end_date"])
        # 标签: 截面分位(每个信号日内部rank), 稳健且天然消除市场整体涨跌
        data["label"] = data.groupby("date")["label_raw"].transform(
            lambda s: s.rank(pct=True) if s.notna().sum() > 10 else pd.Series(np.nan, index=s.index)
        )
        self._log(f"数据集: {len(data)} 样本, {data['date'].nunique()} 个信号日")
        return data, universe, idx_close, calendar, signal_days

    # ---- walk-forward训练 ----

    def train_eval(self, save_model: bool = True) -> dict:
        import lightgbm as lgb

        data, universe, idx_close, calendar, signal_days = self.build_dataset()
        dates = sorted(data["date"].unique())
        if len(dates) < 20:
            raise RuntimeError("信号日太少, 无法walk-forward")

        # qeval(P2-A): oos_start_date 若指定, OOS 测试日严格从 split 窗口起点开始,
        # 训练只用其之前的数据(下方 train_cut 已保证 embargo); 否则按 train_min_months 起步。
        if self.oos_start_date is not None:
            first_test = pd.Timestamp(self.oos_start_date)
        else:
            first_test = pd.Timestamp(dates[0]) + pd.Timedelta(days=int(self.train_min_months * 30.5))
        test_dates = [d for d in dates if d >= first_test]
        if not test_dates:
            raise RuntimeError("样本不足以留出测试期")

        params = {
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 60,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "verbosity": -1,
            "seed": 42,
            # qeval(P2-A): 确定性——同 config 多跑结果一致, 晋级判定才可复现。
            # deterministic + 单线程消除 LightGBM 的浮点非确定性(直方图并行归约顺序)。
            "deterministic": True,
            "num_threads": 1,
            "force_row_wise": True,
        }
        # B9: objective 支持 regression(默认) | lambdarank
        # lambdarank: label 转每期内 10 档整数(按截面分位 qcut), group 按信号日分组
        is_lambdarank = self.objective == "lambdarank"
        if is_lambdarank:
            params["objective"] = "lambdarank"
            params["metric"] = "ndcg"
            params["lambdarank_truncation_level"] = 10
            # label 转档: 每个 date 内部按 label(截面分位) 切 10 档整数(0=最弱..9=最强)
            def _to_int_ranks(s):
                try:
                    return pd.qcut(s.rank(method="first"), 10, labels=False, duplicates="drop")
                except Exception:  # noqa: BLE001 样本太少/同分多时降级
                    return pd.Series(0, index=s.index)
            data["label_lr"] = data.groupby("date")["label"].transform(_to_int_ranks)
            label_col = "label_lr"
        else:
            params["objective"] = "regression"
            label_col = "label"

        def _make_dataset(df_subset):
            """按 objective 构造 lgb.Dataset(lambdarank 需 group)。"""
            sub = df_subset[df_subset[label_col].notna()]
            if is_lambdarank:
                # group: 每个信号日的样本数(按 date 出现顺序)
                grp = sub.groupby("date", sort=False).size().values
                return lgb.Dataset(sub[FEATURES], label=sub[label_col].astype(int), group=grp)
            return lgb.Dataset(sub[FEATURES], label=sub[label_col])

        preds_by_day: dict[pd.Timestamp, pd.Series] = {}
        month_marks = []
        # qeval(P2-A): 记录每次重训的 (训练集最大日期, 该月首个测试日), 供 harness
        # embargo_check 断言"训练集全部早于 测试日-embargo"(前视自检)。
        wf_audit: list[dict] = []
        booster = None
        # 点4(embargo精确化): 优先用 label_end_date 隔离(标签是5**交易日**, 按日历日近似会漏)。
        # 合成/旧数据无该列时退回原"date < td - embargo_days(日历)"口径(向后兼容打桩测试)。
        use_label_end = "label_end_date" in data.columns and data["label_end_date"].notna().any()
        # 按月分组测试日, 每月重训一次
        cur_month = None
        for td in test_dates:
            m = (pd.Timestamp(td).year, pd.Timestamp(td).month)
            if m != cur_month:
                cur_month = m
                td_ts = pd.Timestamp(td)  # 该月首个测试日 = 测试期起点
                if use_label_end:
                    # 只允许"标签(未来5交易日)已在测试期起点前完全结束"的样本进训练 → 无泄漏
                    tr = data[(data["label_end_date"] < td_ts) & data[label_col].notna()]
                    train_cut = td_ts
                else:
                    train_cut = td_ts - pd.Timedelta(days=self.embargo_days)
                    tr = data[(data["date"] < train_cut) & data[label_col].notna()]
                if len(tr) < 3000:
                    continue
                dtrain = _make_dataset(tr)
                booster = lgb.train(params, dtrain, num_boost_round=300)
                month_marks.append(str(pd.Timestamp(td).date()))
                _le_max = tr["label_end_date"].max() if use_label_end else pd.NaT
                wf_audit.append({
                    "test_first": str(pd.Timestamp(td).date()),
                    "train_max": str(pd.Timestamp(tr["date"].max()).date()),
                    # 点4: 训练集中最晚的标签结束日; embargo 自检据此断言 < test_first(精确无泄漏)
                    "label_end_max": (str(pd.Timestamp(_le_max).date()) if pd.notna(_le_max) else None),
                    "train_cut": str(pd.Timestamp(train_cut).date()),
                    "n_train": int(len(tr)),
                })
            if booster is None:
                continue
            te = data[data["date"] == td]
            if te.empty:
                continue
            p = booster.predict(te[FEATURES])
            preds_by_day[pd.Timestamp(td)] = pd.Series(p, index=te["symbol"].values)

        self._log(f"walk-forward: {len(month_marks)} 次重训, {len(preds_by_day)} 个OOS信号日")

        # ---- OOS IC ----
        ics = []
        # qeval(P2-A): 保存每个 OOS 信号日的 (预测分, 真实未来收益), 供 harness 置换检验
        oos_pairs: dict[pd.Timestamp, tuple[pd.Series, pd.Series]] = {}
        for td, pred in preds_by_day.items():
            real = data[data["date"] == td].set_index("symbol")["label_raw"]
            oos_pairs[pd.Timestamp(td)] = (pred, real)
            common = pred.index.intersection(real.dropna().index)
            if len(common) < 30:
                continue
            ic = float(pred[common].rank().corr(real[common].rank()))
            if pd.notna(ic):
                ics.append(ic)
        ic_s = pd.Series(ics)
        ic_stats = {
            "n": int(len(ic_s)),
            "ic_mean": round(float(ic_s.mean()), 4) if len(ic_s) else None,
            "icir": round(float(ic_s.mean() / ic_s.std()), 2) if len(ic_s) > 2 and ic_s.std() > 0 else None,
            "ic_pos_rate": round(float((ic_s > 0).mean()), 2) if len(ic_s) else None,
        }

        # ---- OOS TopK组合(与选股回测同一执行引擎) ----
        from quantbox.research.screen_backtest import ScreenBacktest

        sb = ScreenBacktest(
            months=self.months, rebalance_days=self.rebalance_days, top_n=self.top_n,
            store=self.store, verbose=False,
        )
        oos_days = sorted(preds_by_day)
        oos_calendar = calendar[(calendar >= oos_days[0])]
        scored_by_day = {}
        for td in oos_days:
            pred = preds_by_day[td]
            # combined配置只用tech>0过滤 + combined排序, 其余列是event/smart配置才用的占位
            frame = pd.DataFrame({
                "combined": pred, "tech": 1.0, "event": 0.0,
                "close": 0.0, "ma60": 0.0, "pos": 0.5, "mom5": 0.0,
            })
            scored_by_day[td] = frame
        sim = sb._simulate(universe, oos_calendar, oos_days, scored_by_day, "combined")

        bench = idx_close.loc[oos_calendar[0]:oos_calendar[-1]]
        bench_ret = float(bench.iloc[-1] / bench.iloc[0] - 1)

        # ---- 全量重训最终模型(今日打分用) ----
        full = data[data[label_col].notna()]
        dfull = _make_dataset(full)
        final_model = lgb.train(params, dfull, num_boost_round=300)
        if save_model:
            MODEL_PATH.parent.mkdir(exist_ok=True)
            final_model.save_model(str(MODEL_PATH))
        imp = pd.Series(final_model.feature_importance(importance_type="gain"), index=FEATURES)
        imp = (imp / imp.sum()).sort_values(ascending=False)

        report = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "objective": self.objective,  # B9: 标注本次用的目标函数
            "samples": int(len(data)),
            "signal_days": int(data["date"].nunique()),
            "oos_days": len(oos_days),
            "oos_window": [str(oos_days[0].date()), str(oos_days[-1].date())],
            "retrains": len(month_marks),
            "ic": ic_stats,
            "oos_topk": sim["metrics"],
            "oos_benchmark_return": round(bench_ret, 4),
            "feature_importance": {k: round(float(v), 4) for k, v in imp.items()},
            "pit_coverage": round(float(self._pit_coverage), 4),
            "model_path": str(MODEL_PATH),
        }
        out = REPORTS_DIR / f"ml_eval_{datetime.now():%Y%m%d_%H%M}.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        report["_equity"] = sim["equity"]
        # qeval(P2-A): 下划线键仅供 harness 在内存里消费(不落盘, 与 _equity 同约定):
        #   _wf_audit  —— walk-forward 各折的训练/测试边界, 供 embargo 前视自检
        #   _oos_pairs —— 各 OOS 日的 (预测, 真实收益), 供置换检验
        #   _oos_ctx   —— OOS 组合模拟上下文, 供成本压力 + 稳健性分段复用同一引擎
        report["_wf_audit"] = wf_audit
        report["_oos_pairs"] = oos_pairs
        report["_oos_ctx"] = {
            "sb": sb,
            "universe": universe,
            "idx_close": idx_close,
            "calendar": oos_calendar,
            "signal_days": oos_days,
            "scored_by_day": scored_by_day,
        }
        report["_fingerprint_inputs"] = {
            "index_data": idx_close,
            "event_paths": ([self._events_cache_path] if self._events_cache_path is not None else []),
        }
        return report

    def train_compare(self) -> dict:
        """B9: 跑 regression + lambdarank 两版, OOS RankIC 高者存 MODEL_PATH。

        诚实原则: lambdarank 不一定赢, 输了保留 regression 并如实记录。
        返回 {regression: {ic, oos_topk}, lambdarank: {...}, winner, winner_ic}。
        """
        self._log("== B9 对比训练: regression vs lambdarank ==")
        # 先跑 lambdarank(不存盘), 再跑 regression(不存盘), 比完存赢家
        orig_obj = self.objective
        results = {}
        for obj in ("regression", "lambdarank"):
            self.objective = obj
            self._log(f"-- 训练 objective={obj} --")
            rep = self.train_eval(save_model=False)
            results[obj] = {
                "ic_mean": (rep.get("ic") or {}).get("ic_mean"),
                "icir": (rep.get("ic") or {}).get("icir"),
                "oos_return": (rep.get("oos_topk") or {}).get("total_return"),
                "oos_sharpe": (rep.get("oos_topk") or {}).get("sharpe"),
                "eval_report": rep,
            }
        self.objective = orig_obj

        # 赢家判定: OOS RankIC 高者(IC 为 None 视为 -inf)
        def _ic(o):
            v = results[o]["ic_mean"]
            return v if v is not None else -9.0
        winner = "lambdarank" if _ic("lambdarank") > _ic("regression") else "regression"
        # 平局(IC 相等)默认 regression(更简单, 避免无谓切换)
        if _ic("lambdarank") == _ic("regression"):
            winner = "regression"

        # 存赢家模型(重跑一次 train_eval 并存盘)
        self._log(f"-- 赢家: {winner} (regression IC={_ic('regression'):.4f} vs lambdarank IC={_ic('lambdarank'):.4f}), 重训并存盘 --")
        self.objective = winner
        win_rep = self.train_eval(save_model=True)
        self.objective = orig_obj

        compare = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "regression": {k: results["regression"][k] for k in ("ic_mean", "icir", "oos_return", "oos_sharpe")},
            "lambdarank": {k: results["lambdarank"][k] for k in ("ic_mean", "icir", "oos_return", "oos_sharpe")},
            "winner": winner,
            "winner_ic": results[winner]["ic_mean"],
            "note": "winner = OOS RankIC 高者; 平局默认 regression; 赢家模型已存 data/ml_model.txt",
        }
        cmp_path = REPORTS_DIR / f"ml_compare_{datetime.now():%Y%m%d_%H%M}.json"
        cmp_path.write_text(json.dumps(compare, ensure_ascii=False, indent=2), encoding="utf-8")
        self._log(f"== 对比报告写入 {cmp_path.name}: winner={winner} ==")
        return compare


# ---------------- 今日打分(screen集成) ----------------


def score_today(
    candidates: pd.DataFrame,
    store: DataStore,
    index_close: pd.Series | None,
    event_scores: pd.Series | None,
    release_ratios: pd.Series | None = None,
    top_n: int = 20,
    event_features: pd.DataFrame | None = None,
) -> list[dict]:
    """用已训练模型对今日候选打分。candidates需含symbol/name/close列。

    特征口径对齐训练集(_event_series): event_score=常规事件分(不含解禁),
    release_fwd=解禁负担(由release_ratios按当前权重映射)。线上快照的
    event_score含解禁负项, 这里减回去拆成两列。
    event_features(可选): features_for 输出的 DataFrame, 含 ev_forecast/ev_holder/...
    各类别分列; 不传则类别列填 0(向后兼容旧模型)。
    模型文件不存在或lightgbm不可用时返回空列表(调用方静默跳过)。
    """
    if not MODEL_PATH.exists():
        return []
    try:
        import lightgbm as lgb
    except ImportError:
        return []
    from quantbox.core.models import Market
    from quantbox.data.events import effective_weights

    W = effective_weights()

    # B5 修复: 线上打分也要 PIT 填充基本面特征(训练时 build_dataset 填了, 线上漏了)
    import numpy as np
    _fund_by_sym: dict[str, "pd.DataFrame"] = {}
    try:
        from quantbox.data.fundamentals import _load as _load_fund
        _fund_df = _load_fund()
        if not _fund_df.empty:
            for sym, g in _fund_df.groupby("symbol"):
                _fund_by_sym[str(sym)] = g.sort_values("ann_date")
    except Exception:  # noqa: BLE001 基本面缺失时填 NaN, LightGBM 原生处理
        pass
    _today = pd.Timestamp.now()
    def _release_weight(ratio: float) -> float:
        if ratio >= 8:
            return W.get("release_big", -4.0)
        if ratio >= 3:
            return W.get("release_mid", -3.0)
        if ratio >= 1:
            return W.get("release_small", -1.0)
        return 0.0

    booster = lgb.Booster(model_file=str(MODEL_PATH))
    rows = []
    for _, r in candidates.iterrows():
        sym = r["symbol"]
        df = store.load(Market.ASHARE, sym, "1d")
        if df is None or len(df) < 140:
            continue
        feats = build_features(df, index_close)
        last = feats.iloc[-1].copy()
        if pd.isna(last["ret20"]) or pd.isna(last["pos_250"]):
            continue
        ev = float(event_scores.get(sym, 0.0)) if event_scores is not None else 0.0
        rel = float(release_ratios.get(sym, 0.0)) if release_ratios is not None else 0.0
        w_rel = _release_weight(rel)
        last["event_score"] = ev - w_rel
        last["release_fwd"] = w_rel
        # ML 特征分列: 从 event_features 取各类别分(已含时间衰减), 缺失填 0
        for cat in ("forecast", "holder", "buyback", "research", "block", "lhb"):
            col = f"ev_{cat}"
            if event_features is not None and sym in event_features.index and col in event_features.columns:
                last[col] = float(event_features.at[sym, col] or 0.0)
            else:
                last[col] = 0.0
        # B5 修复: 基本面 PIT 填充(ann_date <= 今天的最新财报, 缺失填 NaN)
        last["roe"] = np.nan
        last["np_yoy"] = np.nan
        last["rev_yoy"] = np.nan
        _fsym = _fund_by_sym.get(str(sym).zfill(6))
        if _fsym is not None and not _fsym.empty:
            _ann = _fsym["ann_date"].values
            _idx = int(np.searchsorted(_ann, np.datetime64(_today), side="right")) - 1
            if _idx >= 0:
                _r = _fsym.iloc[_idx]
                last["roe"] = float(_r["roe"]) if pd.notna(_r["roe"]) else np.nan
                last["np_yoy"] = float(_r["np_yoy"]) if pd.notna(_r["np_yoy"]) else np.nan
                last["rev_yoy"] = float(_r["rev_yoy"]) if pd.notna(_r["rev_yoy"]) else np.nan
        x = pd.DataFrame([last[FEATURES]])
        # 模型特征数兼容: 旧模型(19特征) vs 新模型(25特征含 ev_* 分列)
        try:
            pred = float(booster.predict(x)[0])
        except Exception:
            # 旧模型特征数不足: 只用前 N 个特征(向后兼容, 提示重训)
            n_feat = int(booster.num_feature())
            if n_feat < len(FEATURES):
                x_old = pd.DataFrame([last[FEATURES[:n_feat]]])
                pred = float(booster.predict(x_old)[0])
            else:
                raise
        rows.append({
            "symbol": sym, "name": r["name"], "close": float(r["close"]),
            "score": round(pred, 4),
            "pos_250d": round(float(last["pos_250"]), 3) if pd.notna(last["pos_250"]) else None,
            "rs20": round(float(last["rs20"]), 4) if pd.notna(last["rs20"]) else None,
            "detail": f"ML预测分位{pred:.2f} (1=最强)",
        })
    rows.sort(key=lambda x: -x["score"])
    # B9: 落盘前50预测分供 track_record 回填 RankIC(监控模型衰减)。
    # 文件 reports/ml_preds/pred_{YYYYMMDD}.json, 日期取今日(信号日)。
    try:
        _pred_dir = REPORTS_DIR / "ml_preds"
        _pred_dir.mkdir(parents=True, exist_ok=True)
        _today_str = datetime.now().strftime("%Y%m%d")
        _pred_path = _pred_dir / f"pred_{_today_str}.json"
        _top50 = [{"symbol": r["symbol"], "score": r["score"]} for r in rows[:50]]
        _pred_path.write_text(
            json.dumps({"date": _today_str, "predictions": _top50}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
    except Exception:  # noqa: BLE001 落盘失败不影响选股主流程
        pass
    return rows[:top_n]
