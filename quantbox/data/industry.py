"""申万一级行业映射: symbol → industry_name。

数据源: akshare 东财行业板块接口(约90个板块, 每板块1请求取成分)。
- stock_board_industry_name_em(): 取板块列表
- stock_board_industry_cons_em(symbol=板块名): 取该板块成分股

缓存: data/industry_map.parquet, 过期(默认30天)或缺失自动重建。
失败降级: 构建失败时用旧文件; 旧文件也没有则返回空映射(榜单行业列显示"-")。
任务中心可手动刷新。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import akshare as ak
import pandas as pd

from quantbox.data._util import call_with_timeout
from quantbox.config import get_config
from quantbox.paths import DATA_DIR

_MAP_PATH = DATA_DIR / "industry_map.parquet"
_CACHE: pd.DataFrame | None = None
_CACHE_TS: datetime | None = None


def _build_map() -> pd.DataFrame:
    """拉取全部行业板块成分, 返回 DataFrame[symbol, industry]。

    多源降级: 优先东财(stock_board_industry_*_em); 失败/空表时退回新浪行业板块
    (stock_sector_spot/detail)。不同环境下总有一个可用的源。
    """
    df = _build_map_em()
    if df is not None and not df.empty:
        return df
    print("  东财行业源不可用, 改用新浪行业板块...")
    return _build_map_sina()


def _build_map_sina() -> pd.DataFrame:
    """新浪行业板块: stock_sector_spot(行业列表) + stock_sector_detail(成分)。

    symbol 形如 'sh600598'/'sz000001', 归一化为 6 位代码。
    """
    try:
        spot = call_with_timeout(ak.stock_sector_spot, indicator="行业",
                                 timeout=get_config().data_source.industry_name_timeout_s)
    except Exception as exc:  # noqa: BLE001
        print(f"  新浪行业列表失败: {exc}")
        return pd.DataFrame(columns=["symbol", "industry"])
    if spot is None or spot.empty or "label" not in spot.columns:
        return pd.DataFrame(columns=["symbol", "industry"])
    name_col = spot.columns[1]  # 第2列为行业中文名(编码显示可能乱码, 逻辑不受影响)
    labels = list(zip(spot["label"].tolist(), spot[name_col].astype(str).tolist()))
    _nworkers = get_config().data_source.max_workers
    print(f"新浪行业: {len(labels)} 个板块, 逐板块取成分(并发{_nworkers}线程)...")

    import threading
    from concurrent.futures import ThreadPoolExecutor
    sem = threading.Semaphore(get_config().data_source.same_source_semaphore)
    lock = threading.Lock()
    rows: list[dict] = []

    def _fetch_one(item) -> list[dict]:
        label, iname = item
        with sem:
            try:
                cons = call_with_timeout(ak.stock_sector_detail, sector=label,
                                         timeout=get_config().data_source.industry_cons_timeout_s)
                if cons is None or cons.empty or "symbol" not in cons.columns:
                    return []
                out = []
                for s in cons["symbol"]:
                    code = str(s)[-6:]  # 'sh600598' -> '600598'
                    if code.isdigit():
                        out.append({"symbol": code, "industry": iname})
                return out
            except Exception:  # noqa: BLE001 单板块失败不阻塞
                return []

    with ThreadPoolExecutor(max_workers=_nworkers) as ex:
        for result in ex.map(_fetch_one, labels):
            with lock:
                rows.extend(result)
    if not rows:
        return pd.DataFrame(columns=["symbol", "industry"])
    df = pd.DataFrame(rows).drop_duplicates(subset=["symbol"], keep="first")
    print(f"  新浪行业映射完成: {len(df)} 只股票覆盖")
    return df


def _build_map_em() -> pd.DataFrame:
    """东财行业板块成分, 返回 DataFrame[symbol, industry]。"""
    # 1. 板块列表
    try:
        boards = call_with_timeout(ak.stock_board_industry_name_em, timeout=get_config().data_source.industry_name_timeout_s)
    except Exception as exc:  # noqa: BLE001 东财不可用则交由上层降级新浪
        print(f"  东财行业列表失败: {exc}")
        return pd.DataFrame(columns=["symbol", "industry"])
    if boards is None or boards.empty:
        return pd.DataFrame(columns=["symbol", "industry"])
    # 兼容列名: 东财返回"板块名称"
    name_col = "板块名称" if "板块名称" in boards.columns else boards.columns[1]
    board_names = boards[name_col].tolist()
    _nworkers = get_config().data_source.max_workers
    print(f"行业映射: {len(board_names)} 个板块, 逐板块取成分(并发{_nworkers}线程)...")

    rows: list[dict] = []
    import threading
    from concurrent.futures import ThreadPoolExecutor
    sem = threading.Semaphore(get_config().data_source.same_source_semaphore)
    lock = threading.Lock()

    def _fetch_one(bname: str) -> list[dict]:
        with sem:
            try:
                cons = call_with_timeout(
                    ak.stock_board_industry_cons_em, symbol=bname, timeout=get_config().data_source.industry_cons_timeout_s
                )
                if cons is None or cons.empty:
                    return []
                # 东财成分表含"代码"列
                code_col = "代码" if "代码" in cons.columns else cons.columns[0]
                out = [{"symbol": str(c), "industry": bname} for c in cons[code_col] if str(c).strip()]
                return out
            except Exception:  # noqa: BLE001 单板块失败不阻塞
                return []

    with ThreadPoolExecutor(max_workers=_nworkers) as ex:
        for result in ex.map(_fetch_one, board_names):
            with lock:
                rows.extend(result)

    if not rows:
        return pd.DataFrame(columns=["symbol", "industry"])
    df = pd.DataFrame(rows).drop_duplicates(subset=["symbol"], keep="first")
    print(f"  行业映射完成: {len(df)} 只股票覆盖")
    return df


def get_industry_map(max_age_days: int = 30) -> pd.DataFrame:
    """获取 symbol→industry 映射。缓存过期或缺失时重建, 构建失败用旧文件。"""
    global _CACHE, _CACHE_TS
    # 内存缓存(同进程多次调用)
    if _CACHE is not None and _CACHE_TS is not None:
        if (datetime.now() - _CACHE_TS).days < max_age_days:
            return _CACHE

    # 文件缓存
    if _MAP_PATH.exists():
        mtime = datetime.fromtimestamp(_MAP_PATH.stat().st_mtime)
        if (datetime.now() - mtime).days < max_age_days:
            try:
                df = pd.read_parquet(_MAP_PATH)
                _CACHE, _CACHE_TS = df, datetime.now()
                return df
            except Exception:  # noqa: BLE001 文件损坏则重建
                pass

    # 重建
    try:
        df = _build_map()
        if not df.empty:
            _MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(_MAP_PATH, index=False)
            _CACHE, _CACHE_TS = df, datetime.now()
            return df
    except Exception as exc:  # noqa: BLE001 构建失败降级到旧文件
        print(f"  行业映射构建失败: {exc}")

    # 降级: 用旧文件(哪怕过期)
    if _MAP_PATH.exists():
        try:
            df = pd.read_parquet(_MAP_PATH)
            _CACHE, _CACHE_TS = df, datetime.now()
            print(f"  行业映射用旧文件({len(df)} 只, 可能过期)")
            return df
        except Exception:  # noqa: BLE001
            pass

    return pd.DataFrame(columns=["symbol", "industry"])


def industry_of(symbols: list[str]) -> dict[str, str]:
    """批量查行业, 返回 {symbol: industry_name}。无映射的 symbol 不在返回 dict 里。"""
    df = get_industry_map()
    if df.empty:
        return {}
    m = df.set_index("symbol")["industry"].to_dict()
    return {s: m.get(s) for s in symbols if m.get(s)}


def refresh() -> pd.DataFrame:
    """强制重建(任务中心手动刷新用)。"""
    global _CACHE, _CACHE_TS
    _CACHE, _CACHE_TS = None, None
    # 删旧文件强制重建
    if _MAP_PATH.exists():
        try:
            _MAP_PATH.unlink()
        except Exception:  # noqa: BLE001
            pass
    return get_industry_map(max_age_days=0)
