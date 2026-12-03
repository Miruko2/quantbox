"""榜单追踪: 回头验证"上期推荐后来涨了没"——系统自我审计。

遍历 reports/screen_*.json, 对每期每榜 Top10:
- 入选日次一交易日开盘买入(与回测口径一致, T+1 无未来函数)
- T+5 / T+20 交易日后收盘估值
- 等权收益减同期沪深300 = 超额
交易日历用指数日线索引; 个股价格用 store 日线(qfq, 除权安全)
缓存缺失的股票按预算补拉(复用 _stale 思路)

S3 口径校正(2026-07-14):
- _price_at 不再 `<= day` 回退旧 bar; 停牌/缺精确日期返回 None(对齐 screen_backtest._bar_at)
- entry 改用次日开盘价(旧实现误用收盘价), 涨停开盘标记 unfilled_limit_up
- 成本从 frozen config 的 cost_model 派生 FeeModel(佣金+印花税+滑点), 与 screen_backtest 对齐
- 旧 ASHARE_FEES(slippage_bps=10) 仅作无 config 回退; 生产追踪必须传 config

产出 reports/track_record.json:
{
  "by_period": [{date, track, n, ret5, exc5, ret20, exc20, detail:[逐股]}],
  "rolling": {track: {win_rate_5, avg_exc_5, win_rate_20, avg_exc_20, n_periods}}
}

注意: 期数少时不下"有效/无效"结论, 标注样本量。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from quantbox.core.cost_model import ashare_fees_fallback, fee_model_from_config
from quantbox.core.fees import FeeModel
from quantbox.core.models import Market
from quantbox.data import ashare
from quantbox.data.store import DataStore
from quantbox.paths import REPORTS_DIR

TRACKS_TO_EVAL = ["smart", "forecast", "ml", "tech", "legacy_combined"]
TOP_N = 10
EVAL_DAYS = [5, 20]
FETCH_BUDGET = 30  # 缓存缺失时最多补拉多少只
# 追踪报告按 Top10 等权观察，和 ScreenBacktest 默认 100 万初始资金一致：
# 每个标的用 10 万元名义金额计算最低佣金。旧实现用 1 股套用最低 5 元佣金，
# 会把最低佣金错误放大成每股 5 元，导致所有净收益严重失真。
DEFAULT_TRACKING_POSITION_NOTIONAL = 100_000.0

# 涨跌停阈值(与 screen_backtest._limit_pct 一致, 留 0.3% 余量防数据精度)。
def _limit_pct(symbol: str) -> float:
    return 0.197 if ashare.board_of(symbol) in ("创业板", "科创板") else 0.097


@dataclass
class TrackRecord:
    store: DataStore = field(default_factory=lambda: DataStore())
    fetch_budget: int = FETCH_BUDGET
    verbose: bool = True
    # S3: 成本从 frozen config 派生; None 时回退 ASHARE_FEES(仅离线研究, 标注 provenance)。
    fees: FeeModel | None = None
    assumed_position_notional: float = DEFAULT_TRACKING_POSITION_NOTIONAL

    def __post_init__(self) -> None:
        value = float(self.assumed_position_notional)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("assumed_position_notional must be finite and > 0")
        self.assumed_position_notional = value

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def _load_index(self) -> pd.Series:
        """沪深300日线, 用于交易日历与超额基准。缓存缺失则现场拉取。"""
        # fetch_index_daily 直接返回 DataFrame, 不走 store.update(后者是为个股日线设计的)
        try:
            df = ashare.fetch_index_daily("sh000300", bars=400)
        except Exception as exc:  # noqa: BLE001
            self._log(f"  指数拉取失败: {exc}")
            df = None
        if df is None or df.empty:
            self._log("  指数不可用, 无法算超额/交易日历")
            return pd.Series(dtype=float)
        return df["close"] if "close" in df.columns else df.iloc[:, 0]

    def _trading_days_after(self, index_close: pd.Series, anchor: str, n: int) -> str | None:
        """anchor 后第 n 个交易日的日期(字符串 YYYY-MM-DD)。anchor 不含在内。"""
        idx = index_close.index
        # anchor 可能是 "YYYY-MM-DD" 字符串或 Timestamp
        anchor_ts = pd.Timestamp(anchor)
        future = idx[idx > anchor_ts]
        if len(future) < n:
            return None
        return str(future[n - 1])[:10]

    def _trading_days_before(self, index_close: pd.Series, day: str) -> str | None:
        """day 前一交易日的日期(字符串), 用于涨停开盘判定。

        S3: screen_backtest 用 last_close(前一日收盘)判断开盘是否涨停(:820)。
        track_record 需取同样的 prev_day 才能正确判定涨停买不进。
        """
        idx = index_close.index
        day_ts = pd.Timestamp(day)
        past = idx[idx < day_ts]
        if len(past) == 0:
            return None
        return str(past[-1])[:10]

    def _price_at(self, symbol: str, day: str, field: str = "close") -> float | None:
        """取某股某日某字段价格; 精确匹配当日 bar, 不回退旧 bar。

        S3 校正: 旧实现用 `df.index <= day_ts` 回退到上一根更旧的 bar, 把停牌/缺精确
        日期静默当作"价格不变", 与 screen_backtest._bar_at(精确相等)和 _fwd_ret
        (searchsorted 不回退)口径不一致。停牌/退市/缺 bar 现在明确返回 None,
        由调用方标记 suspended/missing_bar, 不得用旧价冒充当日成交。
        """
        df = self.store.load(Market.ASHARE, symbol, "1d")
        if df is None or df.empty:
            return None
        day_ts = pd.Timestamp(day)
        # searchsorted 精确定位; 不相等说明当日无 bar(停牌/退市/数据缺), 返回 None。
        i = int(df.index.searchsorted(day_ts))
        if i >= len(df.index) or df.index[i] != day_ts:
            return None
        try:
            return float(df[field].iloc[i])
        except (KeyError, TypeError, ValueError):
            return None

    def _ensure_hist(self, symbol: str, index_close: pd.Series, used: int) -> int:
        """缓存缺失或过期时补拉, 返回新的 used 计数。"""
        df = self.store.load(Market.ASHARE, symbol, "1d")
        if df is not None and not df.empty and len(df) >= 30:
            return used
        if used >= self.fetch_budget:
            return used
        try:
            self.store.update(
                Market.ASHARE, symbol, "1d",
                start=datetime.now() - timedelta(days=400),
            )
            self._log(f"  补拉 {symbol} 日线")
            return used + 1
        except Exception:  # noqa: BLE001
            return used

    def _entry_open(self, symbol: str, entry_day: str, prev_day: str | None) -> tuple[float | None, str | None]:
        """取次日开盘成交价并判定可成交性。

        S3 口径: 信号日收盘生成目标, 次一交易日开盘成交(对齐 screen_backtest)。
        返回 ``(fill_price, status)``:
        - ``(open_price * (1+slip), None)``: 可成交, 价格已含买入滑点抬价。
        - ``(None, "unfilled_limit_up")``: 开盘涨停买不进(参考 screen_backtest :820-821)。
        - ``(None, "suspended")``: entry_day 无 bar(停牌/退市)。
        - ``(None, "missing_prev")``: 无法判断涨停(缺前一日收盘), fail-closed 而非误判。
        """
        open_px = self._price_at(symbol, entry_day, "open")
        if open_px is None or open_px <= 0:
            return None, "suspended"
        if prev_day is None:
            # 无前一日参考价, 不能判断涨停, fail-closed 而非假成交。
            return None, "missing_prev"
        prev_close = self._price_at(symbol, prev_day, "close")
        if prev_close is None or prev_close <= 0:
            return None, "missing_prev"
        if open_px / prev_close - 1 >= _limit_pct(symbol):
            return None, "unfilled_limit_up"
        fees = self.fees or ashare_fees_fallback()
        slip = fees.slippage_bps / 10_000.0
        return open_px * (1 + slip), None

    def _eval_close(self, symbol: str, eval_day: str) -> tuple[float | None, str | None]:
        """取 T+N 收盘估值价(含卖出滑点压价)。

        返回 ``(eval_price, status)``: 估值价用于 mark-to-close(与 screen_backtest 收盘
        估值一致), 不含卖出佣金/印花税(成本在 _net_return 里扣)。缺 bar 返回
        ``(None, "suspended")``。
        """
        close_px = self._price_at(symbol, eval_day, "close")
        if close_px is None or close_px <= 0:
            return None, "suspended"
        fees = self.fees or ashare_fees_fallback()
        slip = fees.slippage_bps / 10_000.0
        return close_px * (1 - slip), None

    def _net_return(self, entry_px: float, eval_px: float) -> tuple[float, dict]:
        """算单股净收益(扣双边成本: 买入佣金、卖出佣金+印花税)。

        与 screen_backtest 内联公式对齐:
        - 买入: gross_buy = entry_px(已含抬价滑点); fee_buy = max(gross*commission_rate, min_commission)
        - 卖出: gross_sell = eval_px(已含压价滑点); fee_sell = max(gross*commission_rate, min_commission) + gross*stamp_tax_sell
        最低佣金是每笔绝对金额，不能用 1 股直接归一化。追踪按冻结的
        ``assumed_position_notional`` 计算等价数量，再把绝对费用折回收益率；默认
        10 万元对应 ScreenBacktest 的 100 万资金 / Top10 等权口径。
        """
        if not all(math.isfinite(float(v)) and float(v) > 0 for v in (entry_px, eval_px)):
            raise ValueError("entry/eval price must be finite and > 0")
        fees = self.fees or ashare_fees_fallback()
        qty = self.assumed_position_notional / entry_px
        buy_notional = qty * entry_px
        sell_notional = qty * eval_px
        fee_buy = max(buy_notional * fees.commission_rate, fees.min_commission)
        fee_sell = (
            max(sell_notional * fees.commission_rate, fees.min_commission)
            + sell_notional * fees.stamp_tax_sell
        )
        net = (sell_notional - fee_sell) / (buy_notional + fee_buy) - 1
        return net, {
            "assumed_position_notional": round(self.assumed_position_notional, 2),
            "equivalent_qty": round(qty, 6),
            "fee_buy": round(fee_buy, 6),
            "fee_sell": round(fee_sell, 6),
            "fee_buy_per_share": round(fee_buy / qty, 6),
            "fee_sell_per_share": round(fee_sell / qty, 6),
            "gross_return": round(eval_px / entry_px - 1, 6),
        }

    def _mark_to_market(
        self,
        symbol: str,
        entry_px: float,
        entry_day: str,
        as_of_day: str,
    ) -> dict:
        """Best-effort close-to-close diagnostic for one already-entered symbol.

        This never changes T+5/T+20 maturity.  It only reads exact persisted
        daily bars, requires an exact as-of close, and reports the current
        liquidation-equivalent net return plus the worst close observed since
        entry.  Missing/stale data stays explicit and does not fail the core
        outcome cycle because the diagnostic is not promotion evidence.
        """
        df = self.store.load(Market.ASHARE, symbol, "1d")
        if df is None or df.empty or "close" not in df.columns:
            return {"status": "unavailable", "reason": "history_missing"}
        frame = df.copy()
        try:
            frame.index = pd.to_datetime(frame.index).normalize()
        except (TypeError, ValueError):
            return {"status": "unavailable", "reason": "invalid_index"}
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        as_of_ts = pd.Timestamp(as_of_day)
        if as_of_ts not in frame.index:
            return {"status": "unavailable", "reason": "as_of_close_missing"}
        path = frame.loc[pd.Timestamp(entry_day):as_of_ts, "close"]
        path = pd.to_numeric(path, errors="coerce")
        path = path[path.notna() & (path > 0)]
        if path.empty or path.index[-1] != as_of_ts:
            return {"status": "unavailable", "reason": "exact_path_missing"}
        fees = self.fees or ashare_fees_fallback()
        slip = fees.slippage_bps / 10_000.0
        returns = []
        for close_px in path.astype(float):
            net, _ = self._net_return(entry_px, close_px * (1 - slip))
            returns.append(float(net))
        return {
            "status": "available",
            "as_of_day": as_of_day,
            "n_sessions": len(returns),
            "net_return": round(returns[-1], 6),
            "max_adverse_return": round(min(returns), 6),
        }

    def evaluate(self) -> dict:
        """跑全部历史 screen 报告的追踪。"""
        files = sorted(REPORTS_DIR.glob("screen_*.json"))
        if not files:
            self._log("无 screen_*.json 报告可追踪")
            return {"by_period": [], "rolling": {}, "n_periods": 0}

        self._log(f"== 榜单追踪: {len(files)} 期报告 ==")
        index_close = self._load_index()
        if index_close.empty:
            self._log("  指数不可用, 无法算超额/交易日历, 中止")
            return {"by_period": [], "rolling": {}, "n_periods": 0, "error": "index_unavailable"}

        by_period: list[dict] = []
        rolling: dict[str, dict] = {t: {"exc5_list": [], "exc20_list": []} for t in TRACKS_TO_EVAL}
        fetch_used = 0

        for f in files:
            try:
                rep = json.loads(f.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            date_str = rep.get("date") or f.stem.replace("screen_", "")
            # screen 报告日期是信号日, 次日开盘买入
            # 用 index_close 找次日交易日
            anchor = date_str
            entry_day = self._trading_days_after(index_close, anchor, 1)
            if entry_day is None:
                self._log(f"  {date_str}: 入场日无法确定(可能未来日或指数数据不足), 跳过")
                continue

            # 收集所有 tracks 的 TopN + picks(主榜)
            track_picks: dict[str, list[dict]] = {}
            for tkey in TRACKS_TO_EVAL:
                tr = (rep.get("tracks") or {}).get(tkey)
                if tr and tr.get("rows"):
                    track_picks[tkey] = tr["rows"][:TOP_N]
            # picks(主榜=聪明钱) 也算 smart 的一份(若 smart track 空)
            if "smart" not in track_picks and rep.get("picks"):
                # 旧报告 picks 是综合榜格式, 新报告 picks=聪明钱
                # 用 date 判断: B1 后(2026-07-06起) picks=smart; 之前 picks=综合
                # 简单处理: smart track 空时, 新报告用 picks 当 smart
                track_picks["smart"] = rep["picks"][:TOP_N]

            # S3: entry 前一交易日, 用于涨停开盘判定(对齐 screen_backtest last_close)。
            prev_day = self._trading_days_before(index_close, entry_day)

            for tkey, rows in track_picks.items():
                syms = [r.get("symbol") for r in rows if r.get("symbol")]
                if not syms:
                    continue
                # 补拉缺失日线
                for sym in syms:
                    fetch_used = self._ensure_hist(sym, index_close, fetch_used)

                # 算每只股票的 entry 开盘价与 T+n 收盘价(已校正口径)
                detail = []
                rets = {n: [] for n in EVAL_DAYS}
                idx_rets = {n: None for n in EVAL_DAYS}
                for n in EVAL_DAYS:
                    eval_day = self._trading_days_after(index_close, entry_day, n)
                    if eval_day is None:
                        continue
                    # 指数收益(用 entry_day 收盘到 eval_day 收盘; 已拆回退, 缺则 None)
                    idx_entry = self._idx_close_at(index_close, entry_day)
                    idx_eval = self._idx_close_at(index_close, eval_day)
                    if idx_entry and idx_eval:
                        idx_rets[n] = idx_eval / idx_entry - 1

                for sym in syms:
                    entry_px, status = self._entry_open(sym, entry_day, prev_day)
                    if entry_px is None or entry_px <= 0:
                        # 不可成交: 涨停/停牌/缺前日参考, 不得用旧价冒充成交。
                        d = {"symbol": sym, "status": status or "no_entry_price"}
                        for n in EVAL_DAYS:
                            d[f"ret{n}"] = None
                            d[f"exc{n}"] = None
                            d[f"eval_day{n}"] = None
                        detail.append(d)
                        continue
                    d = {"symbol": sym, "entry": round(entry_px, 3)}
                    for n in EVAL_DAYS:
                        eval_day = self._trading_days_after(index_close, entry_day, n)
                        if eval_day is None:
                            d[f"ret{n}"] = None
                            d[f"exc{n}"] = None
                            d[f"eval_day{n}"] = None
                            continue
                        eval_px, ev_status = self._eval_close(sym, eval_day)
                        if eval_px is None or eval_px <= 0:
                            d[f"ret{n}"] = None
                            d[f"exc{n}"] = None
                            d[f"eval_day{n}"] = eval_day + " (未到期)" if eval_day > str(datetime.now().date()) else eval_day
                            if ev_status:
                                d[f"eval_status{n}"] = ev_status
                            continue
                        net_ret, costs = self._net_return(entry_px, eval_px)
                        d[f"ret{n}"] = round(net_ret, 4)
                        d[f"exc{n}"] = round(net_ret - (idx_rets[n] or 0), 4) if idx_rets[n] is not None else None
                        d[f"eval_day{n}"] = eval_day
                        rets[n].append(net_ret)
                    detail.append(d)
                # 等权组合收益
                rec = {
                    "date": date_str,
                    "track": tkey,
                    "n": len(syms),
                    "entry_day": entry_day,
                }
                for n in EVAL_DAYS:
                    if rets[n]:
                        eq_ret = sum(rets[n]) / len(rets[n])
                        rec[f"ret{n}"] = round(eq_ret, 4)
                        rec[f"exc{n}"] = round(eq_ret - (idx_rets[n] or 0), 4) if idx_rets[n] is not None else None
                        if idx_rets[n] is not None:
                            rolling[tkey][f"exc{n}_list"].append(eq_ret - idx_rets[n])
                    else:
                        rec[f"ret{n}"] = None
                        rec[f"exc{n}"] = None
                    rec[f"idx_ret{n}"] = round(idx_rets[n], 4) if idx_rets[n] is not None else None
                rec["detail"] = detail
                by_period.append(rec)
                self._log(
                    f"  {date_str} [{tkey}]: n={len(syms)} "
                    + " ".join(f"T+{n}: exc={rec.get(f'exc{n}')} (idx={rec.get(f'idx_ret{n}')})"
                               for n in EVAL_DAYS if rec.get(f'exc{n}') is not None)
                    + (" (T+20 未到期)" if any((str(d.get(f'eval_day{n}') or '')).endswith('(未到期)') for d in detail for n in EVAL_DAYS) else "")
                )

        # 滚动统计
        rolling_out: dict[str, dict] = {}
        for tkey, lists in rolling.items():
            out = {"n_periods": len(lists["exc5_list"])}
            for n in EVAL_DAYS:
                lst = lists[f"exc{n}_list"]
                if lst:
                    wins = [x for x in lst if x > 0]
                    out[f"win_rate_{n}"] = round(len(wins) / len(lst), 4)
                    out[f"avg_exc_{n}"] = round(sum(lst) / len(lst), 4)
                    out[f"n_periods_{n}"] = len(lst)
                else:
                    out[f"win_rate_{n}"] = None
                    out[f"avg_exc_{n}"] = None
                    out[f"n_periods_{n}"] = 0
            rolling_out[tkey] = out

        # ---- B9: 回填 ML 模型 RankIC 到 reports/ml_ic_history.csv (监控衰减) ----
        self._backfill_ml_ic(by_period)

        result = {
            "by_period": by_period,
            "rolling": rolling_out,
            "n_periods": len(files),
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "note": "期数少(<5)时结论仅供参考, 不下'有效/无效'判断; T+20 未到期字段为 null",
            # S3 口径审计: 记录本次追踪用的成本假设与成交口径, 便于复算与口径校验。
            "price_path": {
                "entry_rule": "next_trading_day_open_with_slippage",
                "eval_rule": "close_with_slippage",
                "price_match": "exact_no_backfill",
                "limit_up_guard": True,
                "cost_model": self._cost_audit(),
            },
        }
        out_path = REPORTS_DIR / "track_record.json"
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        self._log(f"== 完成: {len(by_period)} 条记录, 写入 {out_path} ==")
        return result

    def _backfill_ml_ic(self, by_period: list[dict]) -> None:
        """B9: 对每期 ml track, 若有 pred 文件且 T+5 已到期, 算 RankIC 追加 csv。

        RankIC = pred.rank().corr(ret5.rank()), 取两者都有的股票(≥10只才算)。
        pred 文件 reports/ml_preds/pred_{YYYYMMDD}.json (score_today 落盘)。
        csv: reports/ml_ic_history.csv, 列 date,rank_ic,n。
        同一 date 不重复追加(去重: 已存在的 date 跳过)。
        """
        ic_path = REPORTS_DIR / "ml_ic_history.csv"
        # 读已有 csv 拿已回填的 date 集合(去重)
        done_dates: set[str] = set()
        if ic_path.exists():
            try:
                old = pd.read_csv(ic_path)
                if "date" in old.columns:
                    done_dates = set(old["date"].astype(str))
            except Exception:  # noqa: BLE001
                pass
        new_rows: list[dict] = []
        for rec in by_period:
            if rec.get("track") != "ml":
                continue
            date_str = str(rec.get("date") or "")
            if not date_str or date_str in done_dates:
                continue
            # pred 文件名用 YYYYMMDD; screen 报告 date 可能是 YYYY-MM-DD
            date_compact = date_str.replace("-", "")
            pred_path = REPORTS_DIR / "ml_preds" / f"pred_{date_compact}.json"
            if not pred_path.exists():
                continue
            try:
                pred_data = json.loads(pred_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            pred_map = {p["symbol"]: float(p["score"]) for p in pred_data.get("predictions", [])}
            # 收集 (pred, ret5) 交集, ret5 非 null 且已到期
            preds, rets = [], []
            for d in rec.get("detail", []):
                sym = d.get("symbol")
                r5 = d.get("ret5")
                if sym in pred_map and r5 is not None and pd.notna(r5):
                    preds.append(pred_map[sym])
                    rets.append(float(r5))
            if len(preds) < 10:
                continue  # 样本太少, IC 不可信
            ic = float(pd.Series(preds).rank().corr(pd.Series(rets).rank()))
            if pd.isna(ic):
                continue
            new_rows.append({"date": date_str, "rank_ic": round(ic, 4), "n": len(preds)})
            done_dates.add(date_str)
        if new_rows:
            # 追加写(保留旧数据)
            import pandas as _pd
            new_df = _pd.DataFrame(new_rows)
            if ic_path.exists():
                old = _pd.read_csv(ic_path)
                out = _pd.concat([old, new_df], ignore_index=True)
            else:
                out = new_df
            out.to_csv(ic_path, index=False, encoding="utf-8")
            self._log(f"  B9: 回填 ML RankIC {len(new_rows)} 期 → {ic_path.name}")

    def _idx_close_at(self, index_close: pd.Series, day: str) -> float | None:
        """取指数某日收盘; 精确匹配, 不回退(与个股口径一致)。

        S3 校正: 旧实现 `<= day` 回退会让指数缺精确日期时用旧值, 破坏基准与个股
        口径一致性。指数缺 bar 视为基准不可用, 由调用方决定整期 fail-closed。
        """
        day_ts = pd.Timestamp(day)
        idx = index_close.index
        i = int(idx.searchsorted(day_ts))
        if i >= len(idx) or idx[i] != day_ts:
            return None
        try:
            return float(index_close.iloc[i])
        except (KeyError, TypeError, ValueError):
            return None

    def _cost_audit(self) -> dict:
        """记录本次追踪用的成本假设来源, 便于复算与口径审计。"""
        from quantbox.core.cost_model import ashare_fees_fallback
        fees = self.fees or ashare_fees_fallback()
        return {
            "commission_bps": round(fees.commission_rate * 10_000.0, 6),
            "stamp_duty_sell_bps": round(fees.stamp_tax_sell * 10_000.0, 6),
            "slippage_bps": fees.slippage_bps,
            "min_commission": fees.min_commission,
            "assumed_position_notional": round(self.assumed_position_notional, 2),
            "notional_provenance": "screen_backtest_default_cash_1m_div_top10",
            # provenance: "frozen_config" 表示从 config 派生(生产路径);
            # "fallback_no_config" 表示用 ASHARE_FEES(离线研究, 与 config 滑点可能不一致)。
            "provenance": "frozen_config" if self.fees is not None else "fallback_no_config",
        }


def run(verbose: bool = True, config: dict | None = None) -> dict:
    """CLI 入口。

    S3: ``config`` 为 frozen config dict 时, 从其 ``cost_model`` 块派生 FeeModel(生产
    口径, slippage_bps=5)。``config=None`` 时回退 ASHARE_FEES(离线研究, 标注
    provenance="fallback_no_config", 不得用于不可变 outcome)。
    """
    fees = None
    if config is not None:
        from quantbox.core.cost_model import fee_model_from_config
        fees = fee_model_from_config(config.get("cost_model"))
    return TrackRecord(verbose=verbose, fees=fees).evaluate()


# =========================================================================== #
# S3 提交 2: 不可变 outcome artifact + 原子聚合
# =========================================================================== #
# 把旧的可变 track_record.json 改造为"不可变 outcome artifact(每 report 一份) +
# 可重建聚合"双层结构, 严格复用 S2 observer 的模式:
#   - artifact 路径: 新制品沿用 outcome.json; schema 迁移写 outcome.vN.json 并保留旧文件
#   - 幂等 key: (report_sha256, evaluation_as_of); 已存在且 hash 匹配 -> already_present
#   - 自引用 outcome_sha256(canonical JSON sha256, 对齐 observer.observation_sha256)
#   - 原子写(tmp + replace, 复用 sync_manifest._atomic_write_json 的 symlink 拒写)
#   - 防未来: eval_day 超过 evaluation_as_of -> pending, 不算收益; as_of 超过今天 -> fail-closed
#   - 指数缺失 -> 整期 fail-closed(不把基准缺失当 0)
# track_record.json 保留为可重建聚合缓存, 原子写, 含 source_artifacts 列表可复算。
# ------------------------------------------------------------------------- #

import hashlib as _hashlib
from datetime import date as _date

# 内容寻址哈希：唯一实现在 quantbox/core/hashing.py。此处保留私有别名以免
# 改动调用点与测试导入；不要在本文件重新实现，副本漂移会让跨模块交叉校验失效。
from quantbox.core.hashing import (
    canonical_json as _canonical_bytes,
)

OUTCOME_KIND = "ashare-track-outcome"
OUTCOME_SCHEMA_VERSION = 2
_OUTCOME_LEGACY_FILENAME = "outcome.json"

# 少样本阈值: 期数 < 此值时统计字段标 null, 不下"有效/无效"结论。
_MIN_PERIODS_FOR_VERDICT = 5


class TrackRecordError(RuntimeError):
    """前向追踪 outcome 违反口径契约(future data / index missing / corrupt artifact)。"""
def _outcome_sha(value: dict) -> str:
    """对 outcome(不含 outcome_sha256 自身)算 canonical JSON sha256。

    对齐 observer.observation_sha256 的自引用模式: 先算不含自身的 payload, 再回写。
    """
    body = {k: v for k, v in value.items() if k != "outcome_sha256"}
    return _hashlib.sha256(_canonical_bytes(body)).hexdigest()


def _atomic_write_json(path: Path, payload: dict) -> None:
    """原子写 JSON(tmp + replace), 拒绝 symlink(复用 sync_manifest 的更安全版本)。"""
    if path.is_symlink():
        raise TrackRecordError(f"refusing to replace symlink: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if tmp.is_symlink():
        raise TrackRecordError(f"refusing to write through symlink: {tmp.name}")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def outcome_artifact_path(
    reports_root: Path | str,
    report_sha256: str,
    evaluation_as_of: str,
    *,
    schema_version: int | None = None,
) -> Path:
    """artifact 落盘路径(对齐 observer _observation_artifact_path 模式)。

    ``schema_version=None`` 保持历史路径 ``outcome.json``；受控 schema
    迁移使用 ``outcome.vN.json`` 旁路文件，绝不覆盖旧制品。
    用 report_sha[:12] 而非全 sha(够用且路径短); eval_as_of 作第二层目录隔离不同
    评估日的 outcome(同 report 不同 as_of 是不同的 outcome, 不互相覆盖)。
    """
    filename = (
        _OUTCOME_LEGACY_FILENAME
        if schema_version is None
        else f"outcome.v{int(schema_version)}.json"
    )
    return (Path(reports_root) / "automation" / "outcomes"
            / report_sha256[:12] / evaluation_as_of / filename)


def _is_outcome_artifact_name(name: str) -> bool:
    if name == _OUTCOME_LEGACY_FILENAME:
        return True
    prefix = "outcome.v"
    suffix = ".json"
    return (
        name.startswith(prefix)
        and name.endswith(suffix)
        and name[len(prefix):-len(suffix)].isdigit()
    )


def _iter_outcome_artifact_paths(outcomes_dir: Path) -> list[Path]:
    """Return only supported outcome artifact names, excluding temp files."""
    if not outcomes_dir.is_dir():
        return []
    return sorted(
        p
        for p in outcomes_dir.glob("*/*/outcome*.json")
        if _is_outcome_artifact_name(p.name)
    )


def _schema_version(value: dict) -> int:
    try:
        return int(value.get("schema_version") or 0)
    except (TypeError, ValueError):
        return 0


def _outcome_filename_matches_schema(path: Path, value: dict) -> bool:
    schema = _schema_version(value)
    return (
        path.name == _OUTCOME_LEGACY_FILENAME
        or path.name == f"outcome.v{schema}.json"
    )


def _select_highest_schema_versions(outcomes: list[dict]) -> list[dict]:
    """Keep the highest valid schema for each immutable outcome identity."""
    selected: dict[tuple[str, str], dict] = {}
    for outcome in outcomes:
        key = (
            str(outcome.get("report_sha256") or ""),
            str(outcome.get("evaluation_as_of") or ""),
        )
        if not all(key):
            continue
        previous = selected.get(key)
        order = (_schema_version(outcome), str(outcome.get("generated_at") or ""))
        previous_order = (
            _schema_version(previous),
            str(previous.get("generated_at") or ""),
        ) if previous else (-1, "")
        if previous is None or order > previous_order:
            selected[key] = outcome
    return list(selected.values())


def current_outcome_artifact_path(
    reports_root: Path | str,
    report_sha256: str,
    evaluation_as_of: str,
) -> Path | None:
    """Resolve a valid current-schema artifact without mutating legacy files.

    Both the historical ``outcome.json`` layout and versioned migration
    siblings are accepted.  A matching but corrupt/tampered artifact is an
    audit failure, not a cache miss.
    """
    legacy_path = outcome_artifact_path(
        reports_root, report_sha256, evaluation_as_of,
    )
    paths = sorted(
        p for p in legacy_path.parent.glob("outcome*.json")
        if _is_outcome_artifact_name(p.name)
    )
    current: list[tuple[int, Path]] = []
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise TrackRecordError(
                f"refusing unsafe outcome artifact: {path.name}"
            )
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise TrackRecordError(
                f"existing outcome artifact corrupt, refusing to reuse: {exc}"
            ) from exc
        schema = _schema_version(value) if isinstance(value, dict) else 0
        if not (
            isinstance(value, dict)
            and value.get("kind") == OUTCOME_KIND
            and value.get("report_sha256") == report_sha256
            and value.get("evaluation_as_of") == evaluation_as_of
            and value.get("outcome_sha256") == _outcome_sha(value)
            and _outcome_filename_matches_schema(path, value)
        ):
            raise TrackRecordError(
                "existing outcome artifact identity/schema/hash mismatch; "
                "refusing to reuse tampered artifact"
            )
        if schema > OUTCOME_SCHEMA_VERSION:
            raise TrackRecordError(
                f"outcome schema v{schema} is newer than supported "
                f"v{OUTCOME_SCHEMA_VERSION}"
            )
        if schema == OUTCOME_SCHEMA_VERSION:
            current.append((0 if path.name == _OUTCOME_LEGACY_FILENAME else 1, path))
    return max(current, default=(0, None))[1]


def compute_outcome_artifact(
    tracker: "TrackRecord",
    report: dict,
    report_sha256: str,
    evaluation_as_of: str,
    index_close: pd.Series,
    reports_root: Path | str,
    *,
    trading_calendar: pd.DatetimeIndex | None = None,
    force: bool = False,
) -> dict:
    """对单个 screen report 算一份不可变 outcome artifact(含全部 track × T+5/T+20)。

    幂等: 同 ``(report_sha256, evaluation_as_of)`` 已存在当前 schema 且非 force ->
    already_present, 直接复用。旧 schema 则保留原始字节并把新 schema 写入
    ``outcome.vN.json``。force=True 仍可重算当前 schema，但不会覆盖迁移源文件。

    fail-closed:
    - 指数缺 entry_day 的 bar -> 整期失败(不把基准缺失当 0)。
    - 不可成交的股票(涨停/停牌)标记 status, 不假成交。
    - eval_day 超过 as_of -> 该 horizon 标 pending, 不算收益(防未来)。
    评估日 as_of 允许晚于今天(表示"截至该日算到期"是合法的假设性评估), 但不得晚于
    指数数据已覆盖的最后交易日(否则基准本身不可用)。
    """
    # 幂等检查在前(不依赖 today)。
    legacy_path = outcome_artifact_path(
        reports_root, report_sha256, evaluation_as_of,
    )
    artifact_path = legacy_path
    migration_source: dict | None = None
    migration_source_bytes: bytes | None = None

    # Idempotent reuse accepts both pre-versioning v2 files and versioned v2
    # migration siblings.  It validates every artifact at the identity first,
    # so a tampered sibling cannot be silently hidden by a healthy one.
    if not force:
        current_path = current_outcome_artifact_path(
            reports_root, report_sha256, evaluation_as_of,
        )
        if current_path is not None:
            existing = json.loads(current_path.read_text(encoding="utf-8"))
            existing["status"] = "already_present"
            existing["idempotent_reuse"] = True
            return existing

    # A valid older schema at the historical path is never overwritten.  The
    # recomputed current schema is written beside it as outcome.vN.json.
    if legacy_path.is_file() and not legacy_path.is_symlink():
        try:
            legacy_bytes = legacy_path.read_bytes()
            legacy = json.loads(legacy_bytes.decode("utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            legacy = None
        if (
            isinstance(legacy, dict)
            and legacy.get("kind") == OUTCOME_KIND
            and legacy.get("report_sha256") == report_sha256
            and legacy.get("evaluation_as_of") == evaluation_as_of
            and legacy.get("outcome_sha256") == _outcome_sha(legacy)
            and 0 < _schema_version(legacy) < OUTCOME_SCHEMA_VERSION
        ):
            migration_source = legacy
            migration_source_bytes = legacy_bytes
            artifact_path = outcome_artifact_path(
                reports_root,
                report_sha256,
                evaluation_as_of,
                schema_version=OUTCOME_SCHEMA_VERSION,
            )

    date_str = str(report.get("date") or "")
    if not date_str:
        raise TrackRecordError("screen report missing date")

    # The price index only contains sessions that have already closed, while a
    # freshly published observation needs a pending record whose next-open and
    # T+5/T+20 due dates are still in the future.  Production therefore passes
    # the published A-share calendar (which includes future sessions).  The
    # index remains the sole source of benchmark prices and is never extended
    # with synthetic/future values.
    if trading_calendar is None:
        calendar_index = pd.DatetimeIndex(index_close.index)
    else:
        calendar_index = pd.DatetimeIndex(trading_calendar)
    calendar_index = calendar_index.dropna().normalize().sort_values().unique()
    calendar_view = pd.Series(index=calendar_index, dtype=float)

    entry_day = tracker._trading_days_after(calendar_view, date_str, 1)
    if entry_day is None:
        raise TrackRecordError(
            f"cannot resolve entry_day for signal_date={date_str} (trade calendar insufficient)"
        )

    # 防未来: evaluation_as_of 不得晚于指数数据覆盖的最后交易日, 否则基准/eval
    # 用了未发生的指数 bar, 把 pending 误算成 matured。
    idx_last = str(index_close.index[-1])[:10] if len(index_close) else ""
    if not idx_last or evaluation_as_of > idx_last:
        raise TrackRecordError(
            f"evaluation_as_of {evaluation_as_of} is beyond index last bar "
            f"({idx_last or 'empty'}); cannot mark outcomes mature with unknown benchmark"
        )

    eval_days: dict[str, str | None] = {}
    for n in EVAL_DAYS:
        eval_day = tracker._trading_days_after(calendar_view, entry_day, n)
        # Backward-compatible research calls historically used the already-
        # closed index as their calendar and represented an unresolved future
        # horizon with eval_day=None.  Production explicitly supplies the full
        # published calendar and must fail closed if a due date is unavailable.
        if eval_day is None and trading_calendar is not None:
            raise TrackRecordError(
                f"cannot resolve T+{n} for entry_day={entry_day} (trade calendar insufficient)"
            )
        eval_days[str(n)] = eval_day

    entry_due = entry_day <= evaluation_as_of
    idx_entry = tracker._idx_close_at(index_close, entry_day) if entry_due else None
    # Once the entry session has closed, the exact benchmark entry bar is
    # mandatory.  Before then a pending record is valid and must not invent a
    # price merely to make the pipeline look complete.
    if entry_due and (idx_entry is None or idx_entry <= 0):
        raise TrackRecordError(
            f"index missing bar on entry_day={entry_day}; cannot compute benchmark, fail-closed"
        )

    prev_day = tracker._trading_days_before(calendar_view, entry_day)
    idx_mark_ret = None
    if entry_due and idx_entry:
        idx_mark = tracker._idx_close_at(index_close, evaluation_as_of)
        if idx_mark is not None and idx_mark > 0:
            idx_mark_ret = round(idx_mark / idx_entry - 1, 6)

    # 收集 tracks(与 evaluate 同逻辑)
    track_picks: dict[str, list[dict]] = {}
    for tkey in TRACKS_TO_EVAL:
        tr = (report.get("tracks") or {}).get(tkey)
        if tr and tr.get("rows"):
            track_picks[tkey] = tr["rows"][:TOP_N]
    if "smart" not in track_picks and report.get("picks"):
        track_picks["smart"] = report["picks"][:TOP_N]

    per_track: dict[str, dict] = {}
    for tkey, rows in track_picks.items():
        syms = [r.get("symbol") for r in rows if r.get("symbol")]
        per_symbol = []
        n_filled = 0
        horizons = {}
        for n in EVAL_DAYS:
            eval_day = eval_days[str(n)]
            idx_ret = None
            status = "pending"
            # eval_day 超过 as_of -> 未到期, 不算收益(防未来)
            if eval_day is not None and eval_day <= evaluation_as_of:
                idx_eval = tracker._idx_close_at(index_close, eval_day)
                if idx_eval is not None and idx_entry:
                    idx_ret = round(idx_eval / idx_entry - 1, 6)
                    status = "matured"
                else:
                    # 指数缺 eval_day bar -> 该 horizon fail(基准缺失不静默当 0)
                    status = "index_missing"
            horizons[str(n)] = {
                "eval_day": eval_day, "idx_ret": idx_ret, "status": status,
            }

        for sym in syms:
            if not entry_due:
                per_symbol.append({
                    "symbol": sym,
                    "status": "pending_entry",
                    "entry_px": None,
                    "horizons": {
                        str(n): {"ret": None, "exc": None, "status": "pending"}
                        for n in EVAL_DAYS
                    },
                })
                continue
            entry_px, ent_status = tracker._entry_open(sym, entry_day, prev_day)
            if entry_px is None or entry_px <= 0:
                per_symbol.append({
                    "symbol": sym, "status": ent_status or "no_entry_price",
                    "entry_px": None, "horizons": {},
                })
                continue
            # Entry fill is known as soon as the next-open session closes.  It
            # counts toward execution coverage even while both evaluation
            # horizons are pending; otherwise the dashboard would misleadingly
            # show 0% fills for the first five sessions.
            n_filled += 1
            mark = tracker._mark_to_market(
                sym, entry_px, entry_day, evaluation_as_of,
            )
            if mark.get("status") == "available" and idx_mark_ret is not None:
                mark["idx_return"] = idx_mark_ret
                mark["excess_return"] = round(
                    float(mark["net_return"]) - idx_mark_ret, 6,
                )
            sym_h = {}
            sym_filled_any = False
            for n in EVAL_DAYS:
                h = horizons[str(n)]
                if h["status"] != "matured":
                    sym_h[str(n)] = {"ret": None, "exc": None, "status": h["status"]}
                    continue
                eval_px, ev_status = tracker._eval_close(sym, h["eval_day"])
                if eval_px is None or eval_px <= 0:
                    sym_h[str(n)] = {"ret": None, "exc": None, "status": "suspended"}
                    continue
                net_ret, _costs = tracker._net_return(entry_px, eval_px)
                exc = round(net_ret - (h["idx_ret"] or 0), 6) if h["idx_ret"] is not None else None
                sym_h[str(n)] = {
                    "ret": round(net_ret, 6), "exc": exc, "status": "filled",
                }
                sym_filled_any = True
            per_symbol.append({
                "symbol": sym,
                "status": "filled" if sym_filled_any else "entered_pending",
                "entry_px": round(entry_px, 6),
                "mark_to_market": mark,
                "horizons": sym_h,
            })

        marked = [
            s.get("mark_to_market") or {}
            for s in per_symbol
            if (s.get("mark_to_market") or {}).get("status") == "available"
        ]
        if not entry_due:
            mark_summary = {
                "diagnostic_only": True,
                "status": "pending_entry",
                "as_of_day": evaluation_as_of,
                "n_marked": 0,
                "n_entered": 0,
                "coverage": 0.0,
                "net_return": None,
                "idx_return": None,
                "excess_return": None,
                "avg_symbol_max_adverse_return": None,
                "worst_symbol_return": None,
            }
        else:
            net_values = [float(m["net_return"]) for m in marked]
            adverse_values = [float(m["max_adverse_return"]) for m in marked]
            n_marked = len(marked)
            coverage = round(n_marked / n_filled, 6) if n_filled else 0.0
            net_return = round(sum(net_values) / n_marked, 6) if marked else None
            mark_summary = {
                "diagnostic_only": True,
                "status": (
                    "available" if n_filled > 0 and n_marked == n_filled
                    else "partial" if n_marked > 0
                    else "unavailable"
                ),
                "as_of_day": evaluation_as_of,
                "n_marked": n_marked,
                "n_entered": n_filled,
                "coverage": coverage,
                "net_return": net_return,
                "idx_return": idx_mark_ret,
                "excess_return": (
                    round(net_return - idx_mark_ret, 6)
                    if net_return is not None and idx_mark_ret is not None else None
                ),
                "avg_symbol_max_adverse_return": (
                    round(sum(adverse_values) / n_marked, 6) if marked else None
                ),
                "worst_symbol_return": round(min(net_values), 6) if marked else None,
            }

        per_track[tkey] = {
            "n_targeted": len(syms), "n_filled": n_filled,
            "fill_coverage": round(n_filled / len(syms), 6) if syms else 0.0,
            "mark_to_market": mark_summary,
            "horizons": horizons, "per_symbol": per_symbol,
        }

    outcome = {
        "schema_version": OUTCOME_SCHEMA_VERSION,
        "kind": OUTCOME_KIND,
        "signal_date": date_str,
        "entry_day": entry_day,
        "report_sha256": report_sha256,
        "evaluation_as_of": evaluation_as_of,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "price_path": {
            "entry_rule": "next_trading_day_open_with_slippage",
            "eval_rule": "close_with_slippage",
            "price_match": "exact_no_backfill",
            "limit_up_guard": True,
            "cost_model": tracker._cost_audit(),
        },
        "diagnostic_policy": {
            "mark_to_market": "diagnostic_only_not_a_maturity_endpoint",
            "counts_as_independent_sample": False,
            "eligible_for_promotion": False,
        },
        "per_track": per_track,
    }
    if migration_source is not None and migration_source_bytes is not None:
        outcome["schema_migration"] = {
            "from_schema_version": _schema_version(migration_source),
            "source_artifact": legacy_path.name,
            "source_file_sha256": _hashlib.sha256(migration_source_bytes).hexdigest(),
            "source_outcome_sha256": migration_source.get("outcome_sha256"),
            "source_preserved": True,
        }
    outcome["outcome_sha256"] = _outcome_sha(outcome)

    if (
        migration_source_bytes is not None
        and legacy_path.read_bytes() != migration_source_bytes
    ):
        raise TrackRecordError(
            "legacy outcome bytes changed before schema migration write"
        )
    _atomic_write_json(artifact_path, outcome)
    if (
        migration_source_bytes is not None
        and legacy_path.read_bytes() != migration_source_bytes
    ):
        raise TrackRecordError(
            "legacy outcome bytes changed during schema migration"
        )
    outcome["status"] = "ok"
    return outcome


def aggregate_outcomes(
    reports_root: Path | str, evaluation_as_of: str,
) -> dict:
    """从 ``reports/automation/outcomes/`` 下的不可变 artifact 重建聚合。

    产出原子写的 ``reports/track_record.json`` 聚合缓存, 含 source_artifacts 列表
    (outcome_sha 列表, 可复算校验)。聚合是纯函数: 删掉 track_record.json 后重跑,
    结果与原聚合一致(对齐 observer 的可重建语义)。

    少样本(n_outcomes < _MIN_PERIODS_FOR_VERDICT)时统计字段标 null,
    不下"有效/无效"结论。
    """
    root = Path(reports_root)
    outcomes_dir = root / "automation" / "outcomes"
    artifacts: list[dict] = []
    if outcomes_dir.is_dir():
        for p in _iter_outcome_artifact_paths(outcomes_dir):
            if p.is_symlink() or not p.is_file():
                continue
            try:
                o = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if (isinstance(o, dict) and o.get("kind") == OUTCOME_KIND
                    and o.get("evaluation_as_of") == evaluation_as_of
                    and o.get("outcome_sha256") == _outcome_sha(o)
                    and 0 < _schema_version(o) <= OUTCOME_SCHEMA_VERSION
                    and _outcome_filename_matches_schema(p, o)):
                artifacts.append(o)

    # A schema migration keeps the old file as immutable audit evidence.  It
    # must not double-count the same (report_sha, evaluation_as_of) identity.
    artifacts = _select_highest_schema_versions(artifacts)

    # A report may be force-regenerated on the same signal date, producing a
    # different immutable report hash.  The statistical cluster is still the
    # report date, not the number of file versions.  Keep the latest generated
    # valid artifact for that date so a retry cannot inflate n_outcomes.
    latest_by_signal: dict[str, dict] = {}
    for artifact in artifacts:
        signal = str(artifact.get("signal_date") or "")
        previous = latest_by_signal.get(signal)
        if previous is None or str(artifact.get("generated_at") or "") > str(
            previous.get("generated_at") or ""
        ):
            latest_by_signal[signal] = artifact
    artifacts = list(latest_by_signal.values())

    # 按信号日聚合(同一天多只股票不是独立试验, 以 signal_date 为聚类单位)
    by_period = []
    rolling: dict[str, dict] = {t: {"exc5": [], "exc20": []} for t in TRACKS_TO_EVAL}
    source_shas: list[str] = []
    for o in artifacts:
        source_shas.append(o["outcome_sha256"])
        rec = {
            "date": o["signal_date"], "entry_day": o["entry_day"],
            "report_sha256": o["report_sha256"], "outcome_sha256": o["outcome_sha256"],
        }
        for tkey, tp in o.get("per_track", {}).items():
            if tkey not in rolling:
                continue
            rec_t = {
                "track": tkey, "n": tp["n_targeted"], "n_filled": tp["n_filled"],
                "fill_coverage": tp["fill_coverage"],
            }
            for n in EVAL_DAYS:
                h = tp["horizons"].get(str(n), {})
                rets = [s["horizons"][str(n)]["ret"] for s in tp["per_symbol"]
                        if s.get("horizons", {}).get(str(n), {}).get("ret") is not None]
                idx_ret = h.get("idx_ret")
                if rets and idx_ret is not None:
                    eq = sum(rets) / len(rets)
                    rec_t[f"ret{n}"] = round(eq, 4)
                    rec_t[f"exc{n}"] = round(eq - idx_ret, 4)
                    rec_t[f"idx_ret{n}"] = round(idx_ret, 4)
                    rolling[tkey][f"exc{n}"].append(eq - idx_ret)
                else:
                    rec_t[f"ret{n}"] = None
                    rec_t[f"exc{n}"] = None
                    rec_t[f"idx_ret{n}"] = round(idx_ret, 4) if idx_ret is not None else None
            by_period.append(rec_t)

    rolling_out: dict[str, dict] = {}
    for tkey, lists in rolling.items():
        out = {"n_periods": len(lists["exc5"])}
        for n in EVAL_DAYS:
            lst = lists[f"exc{n}"]
            if lst:
                wins = [x for x in lst if x > 0]
                out[f"win_rate_{n}"] = round(len(wins) / len(lst), 4)
                out[f"avg_exc_{n}"] = round(sum(lst) / len(lst), 4)
                out[f"n_periods_{n}"] = len(lst)
            else:
                out[f"win_rate_{n}"] = None
                out[f"avg_exc_{n}"] = None
                out[f"n_periods_{n}"] = 0
        rolling_out[tkey] = out

    n_outcomes = len(artifacts)
    inconclusive = n_outcomes < _MIN_PERIODS_FOR_VERDICT

    aggregate = {
        "by_period": by_period,
        "rolling": rolling_out,
        "n_outcomes": n_outcomes,
        "n_periods": n_outcomes,
        "evaluation_as_of": evaluation_as_of,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "source_artifacts": source_shas,
        "inconclusive_small_sample": inconclusive,
        "note": "期数少(<5)时结论仅供参考, 不下'有效/无效'判断; "
                "T+20 未到期字段为 null; 可从 outcomes 目录重建",
    }
    _atomic_write_json(Path(reports_root) / "track_record.json", aggregate)
    return aggregate
