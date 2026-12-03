"""数据源契约测试: 校验akshare/东财接口的列名与数值单位没有变化。

这类测试的意义: 解析层对上游接口的列名/单位是强耦合的, 上游一变就是
静默错数据而不是报错。网络不可用时自动skip(代理环境常态), 但只要能
连上, 单位口径不对就必须FAIL。
"""

from datetime import datetime, timedelta

import pandas as pd
import pytest

from quantbox.data._util import call_with_timeout

# 本文件每一项都读取活数据源。模块级标记同时保证：
# 1) 普通单测默认整模块跳过、绝不拨外网；
# 2) data-contract-check --run-network 时十项全部真正执行，而不是只放行其中五项。
pytestmark = pytest.mark.network


def _try(fn, *args, timeout=45, **kwargs):
    """联网拉数据; 网络失败skip(不算测试失败), 返回结果。"""
    try:
        out = call_with_timeout(fn, *args, timeout=timeout, **kwargs)
    except Exception as exc:  # noqa: BLE001 网络/代理问题一律skip
        pytest.skip(f"数据源不可用: {type(exc).__name__}: {exc}")
    if out is None or (hasattr(out, "empty") and out.empty):
        pytest.skip("数据源返回空")
    return out


def test_block_trade_premium_is_decimal():
    """大宗交易折溢率必须是小数口径(0.05=5%)。

    events.block_trades 和 event_study 都按小数设阈值;
    若上游改成百分数口径, 此测试立刻FAIL。
    """
    import akshare as ak

    end = datetime.now()
    start = end - timedelta(days=10)
    raw = _try(
        ak.stock_dzjy_mrtj,
        start_date=start.strftime("%Y%m%d"),
        end_date=end.strftime("%Y%m%d"),
    )
    prem = pd.to_numeric(raw["折溢率"], errors="coerce").dropna()
    assert not prem.empty
    assert prem.abs().max() <= 0.6, "折溢率疑似变成百分数口径, 检查 events/event_study 阈值"


def test_release_ratio_is_decimal():
    """解禁占流通市值比例是小数口径(events.restricted_release里×100转百分数)。"""
    import akshare as ak

    now = datetime.now()
    raw = _try(
        ak.stock_restricted_release_detail_em,
        start_date=now.strftime("%Y%m%d"),
        end_date=(now + timedelta(days=30)).strftime("%Y%m%d"),
    )
    col = [c for c in raw.columns if "流通市值" in c]
    assert col, "解禁接口缺少'占解禁前流通市值比例'列"
    ratio = pd.to_numeric(raw[col[0]], errors="coerce").dropna()
    ratio = ratio[ratio > 0]
    if len(ratio) < 10:
        pytest.skip("样本太少")
    assert ratio.median() < 1.5, "解禁比例疑似变成百分数口径, 检查 events/event_study 的×100"


def test_forecast_change_pct_is_percent():
    """业绩预告变动幅度是百分数口径(阈值 pct>=100 判定'翻倍以上预增')。"""
    from quantbox.data import events as ev

    df = _try(ev.earnings_forecast, days=60, timeout=40)
    pct = pd.to_numeric(df["change_pct"], errors="coerce").dropna()
    if len(pct) < 20:
        pytest.skip("样本太少")
    assert (pct.abs() > 10).mean() > 0.2, "变动幅度疑似变成小数口径, 检查 forecast_up_big 阈值"


@pytest.mark.network
def test_spot_snapshot_schema():
    """全市场快照的完整风险字段与单位契约。

    东财和新浪完整适配器现在都必须提供市值/换手/PE/PB；只有两源全挂或
    行数不足才按网络环境 skip。拿到3000+行后缺字段属于解析回归，必须 FAIL。
    """
    from quantbox.data import ashare

    try:
        spot = ashare.fetch_spot()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"快照不可用: {exc}")
    if spot is None or spot.empty or len(spot) < 3000:
        pytest.skip("快照数据源降级/不可用(行数不足), 非 schema 问题")
    required = {
        "symbol", "name", "close", "amount", "turnover", "pe_ttm", "pb",
        "market_cap", "float_cap", "spot_source", "snapshot_quality",
    }
    assert required.issubset(spot.columns)
    assert spot["symbol"].str.len().eq(6).all()
    assert spot["symbol"].nunique() >= len(spot) * 0.98
    assert (spot["close"] > 0).mean() > 0.5
    assert (spot["float_cap"] > 0).mean() > 0.8
    assert spot["float_cap"].dropna().median() > 1e8, "流通市值疑似仍是万元而非元"
    assert spot["float_cap"].dropna().median() < 1e13, "流通市值单位疑似放大过度"
    assert set(spot["spot_source"].dropna().unique()).issubset({"eastmoney", "sina"})


@pytest.mark.network
def test_daily_ohlcv_schema():
    """单只日线契约: OHLCV列齐全, 索引为日期升序。"""
    from quantbox.data import ashare

    try:
        df = ashare.fetch_daily("600519", start=datetime.now() - timedelta(days=120))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"日线不可用: {exc}")
    if df.empty:
        pytest.skip("日线返回空")
    assert {"open", "high", "low", "close", "volume"}.issubset(df.columns)
    assert df.index.is_monotonic_increasing
    assert len(df) > 30


def test_holder_changes_covers_window():
    """增减持翻页修复后, 30日窗口必须被完整覆盖(而不是只有最近几天)。"""
    from quantbox.data import events as ev

    df = _try(ev.holder_changes, days=30, timeout=60)
    assert (df["notice_date"] >= pd.Timestamp.now() - pd.Timedelta(days=31)).all()
    if len(df) < 50:
        pytest.skip("窗口内事件太少, 覆盖检查无意义")
    oldest = df["notice_date"].min()
    assert oldest <= pd.Timestamp.now() - pd.Timedelta(days=20), (
        "最老公告距今不足20天, 疑似翻页截断(窗口未盖满)"
    )


def test_buybacks_covers_window():
    from quantbox.data import events as ev

    df = _try(ev.buybacks, days=30, timeout=60)
    if len(df) < 50:
        pytest.skip("窗口内事件太少, 覆盖检查无意义")
    oldest = df["update_date"].min()
    assert oldest <= pd.Timestamp.now() - pd.Timedelta(days=15), (
        "最老回购更新距今不足15天, 疑似翻页截断"
    )


@pytest.mark.network
def test_index_daily_fresh():
    """沪深300指数日线可用且不陈旧(相对强度与stale判断的基准)。"""
    from quantbox.data import ashare

    try:
        df = ashare.fetch_index_daily("sh000300", bars=30)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"指数不可用: {exc}")
    if df.empty:
        pytest.skip("指数返回空")
    assert (pd.Timestamp.now() - df.index[-1]).days <= 10


@pytest.mark.network
def test_baostock_daily_schema():
    """A3: baostock 日线 schema 契约 — OHLCV 列齐全, volume 单位是手(已除100)。"""
    from quantbox.data.ashare import _fetch_daily_baostock, _ensure_baostock_login

    if not _ensure_baostock_login():
        pytest.skip("baostock 登录失败(网络不可用)")
    df = _fetch_daily_baostock(
        "600519", start=datetime.now() - timedelta(days=30), end=None, adjust="qfq"
    )
    if df.empty:
        pytest.skip("baostock 返回空")
    assert {"open", "high", "low", "close", "volume"}.issubset(df.columns)
    assert df.index.is_monotonic_increasing
    # volume 单位是手, 典型值几千~几十万(若是股则上百万)
    assert df["volume"].median() < 5_000_000, f"volume 中位数 {df['volume'].median()} 偏大, 可能未除100"


@pytest.mark.network
def test_baostock_parity_with_chain():
    """A3: baostock 与降级链(东财/新浪)close 相对差 <1%(一致性校验)。东财不可用则 skip。"""
    from quantbox.data.ashare import _fetch_daily_baostock, _fetch_daily_em, _fetch_daily_sina

    try:
        df_bao = _fetch_daily_baostock("600519", start=datetime.now() - timedelta(days=10), end=None, adjust="qfq")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"baostock 不可用: {exc}")
    if df_bao.empty:
        pytest.skip("baostock 返回空")
    # 试东财
    try:
        df_em = _fetch_daily_em("600519", start=datetime.now() - timedelta(days=10), end=None, adjust="qfq")
    except Exception:
        df_em = None
    # 东财失败试新浪
    if df_em is None or df_em.empty:
        try:
            df_em = _fetch_daily_sina("600519", start=datetime.now() - timedelta(days=10), end=None, adjust="qfq")
        except Exception:
            pytest.skip("东财/新浪都不可用, 无法做一致性校验")
    if df_em is None or df_em.empty:
        pytest.skip("对比源返回空")
    # 取共同日期的 close 比较
    common = df_bao.index.intersection(df_em.index)
    if len(common) < 2:
        pytest.skip(f"共同日期仅 {len(common)} 天, 不足比较")
    bao_close = df_bao.loc[common, "close"].astype(float)
    em_close = df_em.loc[common, "close"].astype(float)
    rel_diff = (bao_close - em_close).abs() / em_close
    max_diff = float(rel_diff.max())
    assert max_diff < 0.01, f"baostock 与对比源 close 相对差 {max_diff:.2%} > 1%"
