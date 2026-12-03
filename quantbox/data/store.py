"""本地数据仓库: parquet缓存 + 增量更新"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from quantbox.core.models import Market
from quantbox.data import ashare, crypto
from quantbox.paths import DATA_DIR


class DataStore:
    def __init__(self, root: str | Path | None = None) -> None:
        # 默认锚定到仓库根下的 data/(防换 cwd 丢缓存); 显式传参时尊重调用方
        self.root = Path(root) if root is not None else DATA_DIR
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, market: Market, symbol: str, timeframe: str) -> Path:
        safe = symbol.replace("/", "_").replace(":", "_")
        folder = self.root / market.value
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{safe}_{timeframe}.parquet"

    def load(self, market: Market, symbol: str, timeframe: str = "1d") -> pd.DataFrame | None:
        path = self._path(market, symbol, timeframe)
        return pd.read_parquet(path) if path.exists() else None

    def update(
        self,
        market: Market,
        symbol: str,
        timeframe: str = "1d",
        start: datetime | None = None,
    ) -> pd.DataFrame:
        """更新缓存并返回全量数据。

        crypto: 从最后一根bar增量续拉后合并(历史K线不可变, 增量安全)。
        A股: 每次全量重拉并整体替换缓存——前复权价在每次除权除息后整段
        历史都会重设基准, "旧缓存+新增量"跨基准拼接会在接缝处产生假跳空,
        静默污染均线/动量/位置因子; 而日线接口一次请求即返回全区间,
        全量重拉与增量的请求成本相同。
        """
        cached = self.load(market, symbol, timeframe)

        if market == Market.CRYPTO:
            if cached is not None and not cached.empty:
                fetch_since = cached.index[-1].to_pydatetime() + timedelta(seconds=1)
            else:
                fetch_since = start or datetime.now() - timedelta(days=365 * 3)
            fresh = crypto.fetch_ohlcv(symbol, timeframe=timeframe, since=fetch_since)
            if cached is not None and not cached.empty:
                merged = pd.concat([cached, fresh])
                merged = merged[~merged.index.duplicated(keep="last")].sort_index()
            else:
                merged = fresh
            if not merged.empty:
                # C2: 缺口检测与自动补拉(相邻bar间隔>2×timeframe)
                merged = self._fill_crypto_gaps(symbol, timeframe, merged)
                merged.to_parquet(self._path(market, symbol, timeframe))
            return merged

        if timeframe != "1d":
            raise ValueError("A股目前仅支持日线(1d)")
        fetch_start = start or datetime.now() - timedelta(days=365 * 3)
        if cached is not None and not cached.empty:
            # 不缩短已有缓存的历史区间
            fetch_start = min(fetch_start, cached.index[0].to_pydatetime())
        fresh = ashare.fetch_daily(symbol, start=fetch_start)
        if fresh is None or fresh.empty:
            return cached if cached is not None else pd.DataFrame()
        if cached is not None and len(fresh) < min(len(cached), 260):
            # 数据源异常截断(返回区间远短于缓存): 退回增量合并, 好过丢历史
            merged = pd.concat([cached, fresh])
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        else:
            merged = fresh.sort_index()
        merged.to_parquet(self._path(market, symbol, timeframe))
        return merged

    def _fill_crypto_gaps(
        self, symbol: str, timeframe: str, merged: pd.DataFrame, max_gaps: int = 3
    ) -> pd.DataFrame:
        """C2: 检测K线缺口(相邻bar间隔>2×timeframe), 自动补拉, 最多max_gaps段防死循环。

        返回补全后的 DataFrame; 仍缺的打印警告(可能数据源不提供该时段)。
        """
        if len(merged) < 2:
            return merged
        # timeframe -> timedelta(pd.Timedelta 支持 "1D"/"4h"/"1h"/"15m")
        # pandas 3 起日频要用大写 "D"(小写 "d" 已弃用); ccxt 的周期是小写 "1d",
        # 这里只为 Timedelta 计算做转换, 不改 ccxt/缓存用的原始 timeframe 字符串
        try:
            tf_delta = pd.Timedelta(timeframe.replace("d", "D"))
        except ValueError:
            tf_delta = pd.Timedelta("1D")  # 未知格式按日线兜底
        threshold = tf_delta * 2
        diffs = merged.index.to_series().diff()
        # >= 而非 > : 单根缺失(diff==2×tf)也要补, 否则最常见的一根空洞会被漏掉
        gap_bars = merged.index[diffs >= threshold]
        if len(gap_bars) == 0:
            return merged
        print(f"  {symbol}: 检测到 {len(gap_bars)} 个缺口(≥2×{timeframe}), 尝试补拉...")
        filled = merged.copy()
        n_tried = 0  # 按"尝试次数"计数(含补拉返回空的), 防止不可补的缺口导致 >max_gaps 次 API 请求
        for gap_bar in gap_bars:
            if n_tried >= max_gaps:
                print(f"  {symbol}: 已尝试 {max_gaps} 段, 停止(防 API 轰炸), 剩余缺口可能需手动处理")
                break
            n_tried += 1
            prev_idx = filled.index[filled.index < gap_bar]
            if len(prev_idx) == 0:
                continue
            prev_bar = prev_idx[-1]
            try:
                since = prev_bar.to_pydatetime() + timedelta(seconds=1)
                patch = crypto.fetch_ohlcv(symbol, timeframe=timeframe, since=since)
                if patch is not None and not patch.empty:
                    before = len(filled)
                    filled = pd.concat([filled, patch])
                    filled = filled[~filled.index.duplicated(keep="last")].sort_index()
                    added = len(filled) - before
                    if added > 0:
                        print(f"  {symbol}: 补拉缺口 {prev_bar:%Y-%m-%d %H:%M}~{gap_bar:%Y-%m-%d %H:%M} (+{added} bars)")
            except Exception:  # noqa: BLE001 单缺口补拉失败不阻塞
                continue
        # 检查剩余缺口
        remaining = int((filled.index.to_series().diff() >= threshold).sum())
        if remaining > 0:
            print(f"  {symbol}: 仍有 {remaining} 个缺口未补全(可能数据源不提供该时段)")
        return filled

    def update_many(
        self,
        market: Market,
        symbols: list[str],
        timeframe: str = "1d",
        start: datetime | None = None,
    ) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            try:
                df = self.update(market, sym, timeframe, start)
                if not df.empty:
                    out[sym] = df
                    print(f"  {sym}: {len(df)} bars ({df.index[0]:%Y-%m-%d} ~ {df.index[-1]:%Y-%m-%d})")
                else:
                    print(f"  {sym}: 无数据, 跳过")
            except Exception as exc:  # noqa: BLE001 外部数据源单symbol失败不应中断批量任务
                print(f"  {sym}: 拉取失败 - {exc}")
        return out
