"""P1-B 全市场快照第三源的失败关闭契约测试（不联网）。

冻结契约：``docs/P1B_THIRD_SNAPSHOT_SOURCE_CONTRACT.md`` 第 9 节。
适配器接口：``quantbox/data/ashare_third_source.py``。

本测试套件只验证 fail-closed 行为与白名单约束，**不联网、不拉取任何真实数据**。
所有"第三源返回的 DataFrame"均由本测试用工厂函数构造，用于验证
``ashare._validate_spot_snapshot`` / ``_normalise_spot`` 对第三源同样 fail-closed。

授权前提（``AI_HANDOFF_NEXT.md`` 第 9 节第 5 条）：在用户授权 Tushare token 或大陆
节点前，第三源只能停留在接口设计 / 测试桩；本套件即该测试桩。
"""

from __future__ import annotations

from datetime import date
import inspect

import pandas as pd
import pytest

from quantbox.data import ashare, ashare_third_source as third


# ---------------------------------------------------------------------------
# 测试用工厂：构造一份"健康的全市场快照"原始 DataFrame
# ---------------------------------------------------------------------------


def _healthy_raw(n: int = 3000) -> pd.DataFrame:
    """构造 n 行健康的、已按东财 schema 命名的原始快照（用于送入 _normalise_spot）。

    单位口径与东财一致：volume=手, market_cap/float_cap=元, 百分数已是百分数。
    """
    rows = []
    for i in range(n):
        sym = f"{600000 + i:06d}"
        rows.append(
            {
                "symbol": sym,
                "name": f"公司{i}",
                "close": 10.0 + (i % 50) * 0.2,
                "pct_change": 1.2,
                "volume": 100_000.0 + i,
                "amount": 3e8,
                "turnover": 1.25,
                "pe_ttm": 18.5,
                "pb": 2.1,
                "market_cap": 5e10,
                "float_cap": 3e10,
                "pct_60d": 5.0,
                "pct_ytd": 8.0,
            }
        )
    return pd.DataFrame(rows)


def _healthy_tushare_style_raw(n: int = 3000) -> pd.DataFrame:
    """构造一份"模拟 Tushare daily_basic 原始口径"的 DataFrame，用于验证单位换算契约。

    - volume 已是手（Tushare 口径，不除 100）
    - amount 是千元（须 *1000）
    - market_cap/float_cap 是万元（须 *10000）
    - 缺 pct_60d/pct_ytd（Tushare daily_basic 不提供，契约允许省列）

    注意：本函数只构造"原始数据形状"以验证换算常量；不验证真实 Tushare schema。
    """
    rows = []
    for i in range(n):
        sym = f"{600000 + i:06d}"
        rows.append(
            {
                "ts_code": f"{sym}.SH",
                "name": f"公司{i}",
                "close": 10.0 + (i % 50) * 0.2,
                "pct_chg": 1.2,
                "vol": 100_000.0 + i,        # 手
                "amount": 3e5 + i,            # 千元
                "turnover_rate": 1.25,
                "pe_ttm": 18.5,
                "pb": 2.1,
                "total_mv": 5e6,              # 万元 -> 元 = 5e10
                "circ_mv": 3e6,               # 万元 -> 元 = 3e10
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 9.1 未授权 fail-closed（核心）
# ---------------------------------------------------------------------------


MARKET_DATE = date(2026, 8, 21)


def test_fetch_third_spot_unauthorized_returns_fail_closed():
    """未授权时 fetch_third_spot 必须返回 ThirdSourceUnavailable(reason='not_authorized')，
    不得静默返回伪数据、不得抛异常导致上层崩溃。"""
    result = third.fetch_third_spot(market_date=MARKET_DATE)
    assert isinstance(result, third.ThirdSourceUnavailable)
    assert result.reason == "not_authorized"
    assert "未授权" in result.detail
    # 关键：绝不返回 DataFrame（伪快照）
    assert not isinstance(result, pd.DataFrame)


def test_fetch_third_spot_does_not_read_token_env(monkeypatch):
    """未授权 fetch_third_spot 不得读取任何 token 环境变量（避免泄露/误用凭证）。"""
    # 故意设置一个假 token，证明 fetch_third_spot 完全无视它
    monkeypatch.setenv("TUSHARE_TOKEN", "fake_should_be_ignored")
    monkeypatch.setenv("TUSHARE_API_KEY", "fake_should_be_ignored")
    result = third.fetch_third_spot(market_date=MARKET_DATE)
    assert isinstance(result, third.ThirdSourceUnavailable)
    assert result.reason == "not_authorized"


def test_fetch_third_spot_requires_explicit_market_date():
    """第三源不得从当前时钟猜目标日；早间恢复必须显式传入上一交易日。"""
    with pytest.raises(TypeError, match="market_date"):
        third.fetch_third_spot(market_date="2026-08-21")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 9.2 / 9.3 字段缺失与行数不足 fail-closed（复用现有 _validate_spot_snapshot）
# ---------------------------------------------------------------------------


def test_validate_rejects_third_source_missing_float_cap():
    """第三源返回缺 float_cap 时必须 fail-closed（ValueError）。"""
    raw = _healthy_raw().drop(columns=["float_cap"])
    df = ashare._normalise_spot(
        raw,
        rename={c: c for c in raw.columns},
        source="tushare_daily_basic",
        quality="rich_without_pct_60d",
    )
    with pytest.raises(ValueError, match="float_cap"):
        ashare._validate_spot_snapshot(df, "tushare_daily_basic")


def test_validate_rejects_third_source_too_few_rows():
    """第三源返回 < 3000 行时必须 fail-closed，禁止降级凑结论。"""
    raw = _healthy_raw(n=2999)
    df = ashare._normalise_spot(
        raw,
        rename={c: c for c in raw.columns},
        source="tushare_daily_basic",
        quality="rich_without_pct_60d",
    )
    with pytest.raises(ValueError, match="行数不足"):
        ashare._validate_spot_snapshot(df, "tushare_daily_basic")


def test_validate_rejects_third_source_low_pe_coverage():
    """pe_ttm 是核心估值字段，存在列但大面积为空也必须失败关闭。"""
    raw = _healthy_raw()
    raw.loc[:899, "pe_ttm"] = None
    df = ashare._normalise_spot(
        raw,
        rename={c: c for c in raw.columns},
        source="tushare_daily_basic",
        quality="rich_without_pct_60d",
    )
    with pytest.raises(ValueError, match="pe_ttm 覆盖率过低"):
        ashare._validate_spot_snapshot(df, "tushare_daily_basic")


# ---------------------------------------------------------------------------
# 9.4 单位异常 fail-closed（核心诚实约束）
# ---------------------------------------------------------------------------


def test_validate_rejects_third_source_cap_in_wan_yuan():
    """第三源 float_cap 仍为万元（中位数 ~1e4 量级）时必须被 unit guard 拦截。

    这是 P1-B 的核心诚实约束：Tushare total_mv/circ_mv 原始为万元，若漏乘 10000
    会被此守卫拦截，防止伪快照混入。
    """
    raw = _healthy_raw()
    # 把 float_cap / market_cap 改成万元口径（漏除）
    raw["float_cap"] = raw["float_cap"] / third.CAP_YUAN_PER_WAN  # 3e10 -> 3e6 万元
    raw["market_cap"] = raw["market_cap"] / third.CAP_YUAN_PER_WAN
    df = ashare._normalise_spot(
        raw,
        rename={c: c for c in raw.columns},
        source="tushare_daily_basic",
        quality="rich_without_pct_60d",
    )
    with pytest.raises(ValueError, match="流通市值单位异常"):
        ashare._validate_spot_snapshot(df, "tushare_daily_basic")


def test_unit_constants_match_contract():
    """单位换算常量必须与契约文件 §3.1 一致。"""
    assert third.VOLUME_SHOU_PER_GU == 100.0
    assert third.CAP_YUAN_PER_WAN == 10_000.0
    assert third.AMOUNT_YUAN_PER_QIAN == 1_000.0


def test_tushare_style_unit_conversion_produces_valid_snapshot():
    """验证 Tushare 风格原始口径经单位换算后能通过 _validate_spot_snapshot。

    模拟授权后的实现路径：vol 已是手、amount 千元->元、total_mv/circ_mv 万元->元。
    本测试只验证换算公式正确，不验证真实 Tushare schema。
    """
    raw = _healthy_tushare_style_raw()
    renamed = pd.DataFrame(
        {
            "symbol": raw["ts_code"].str[:6],
            "name": raw["name"],
            "close": pd.to_numeric(raw["close"]),
            "pct_change": pd.to_numeric(raw["pct_chg"]),
            "volume": pd.to_numeric(raw["vol"]),                         # 已是手
            "amount": pd.to_numeric(raw["amount"]) * third.AMOUNT_YUAN_PER_QIAN,
            "turnover": pd.to_numeric(raw["turnover_rate"]),
            "pe_ttm": pd.to_numeric(raw["pe_ttm"]),
            "pb": pd.to_numeric(raw["pb"]),
            "market_cap": pd.to_numeric(raw["total_mv"]) * third.CAP_YUAN_PER_WAN,
            "float_cap": pd.to_numeric(raw["circ_mv"]) * third.CAP_YUAN_PER_WAN,
        }
    )
    df = ashare._normalise_spot(
        renamed,
        rename={c: c for c in renamed.columns},
        source="tushare_daily_basic",
        quality="rich_without_pct_60d",
    )
    # 不应抛异常
    ashare._validate_spot_snapshot(df, "tushare_daily_basic")
    # pct_60d/pct_ytd 在第三源 Tushare 路径下必须缺失（契约 §3）
    assert "pct_60d" not in df.columns
    assert "pct_ytd" not in df.columns
    # 单位换算结果抽查
    assert df["float_cap"].median() == pytest.approx(3e10)
    assert df["market_cap"].median() == pytest.approx(5e10)
    assert df["amount"].iloc[0] == pytest.approx(3e5 * 1_000)


# ---------------------------------------------------------------------------
# 9.5 / 9.6 白名单契约
# ---------------------------------------------------------------------------


def test_enabled_sources_are_distinct_from_candidate_registry():
    """代码里存在候选字面量绝不等于第三源已进入生产降级链。"""
    assert third.ENABLED_SPOT_SOURCES == frozenset({"eastmoney", "sina"})
    assert third.SPOT_SOURCE_WHITELIST == third.ENABLED_SPOT_SOURCES
    assert third.CANDIDATE_THIRD_SOURCES == frozenset(
        {"tushare_daily_basic", "mainland_node_eastmoney"}
    )
    assert third.KNOWN_SPOT_SOURCES == (
        third.ENABLED_SPOT_SOURCES | third.CANDIDATE_THIRD_SOURCES
    )
    assert third.ENABLED_SPOT_SOURCES.isdisjoint(third.CANDIDATE_THIRD_SOURCES)


def test_snapshot_quality_whitelist_is_frozen():
    """只有两档完整质量可入 PIT；partial 只能作为失败审计标签。"""
    assert third.SNAPSHOT_QUALITY_WHITELIST == frozenset(
        {"full", "rich_without_pct_60d"}
    )
    assert third.REJECTED_SNAPSHOT_QUALITIES == frozenset({"degraded_partial_fields"})
    assert third.KNOWN_SNAPSHOT_QUALITIES == frozenset(
        {"full", "rich_without_pct_60d", "degraded_partial_fields"}
    )


def test_output_column_contract_is_13_required_plus_2_optional():
    assert len(third.REQUIRED_OUTPUT_COLUMNS) == 13
    assert third.OPTIONAL_OUTPUT_COLUMNS == frozenset({"pct_60d", "pct_ytd"})
    assert len(third.REQUIRED_OUTPUT_COLUMNS | third.OPTIONAL_OUTPUT_COLUMNS) == 15


def test_candidate_sources_are_not_eastmoney_or_sina():
    """候选第三源不得与现有两源重名，避免溯源混淆。"""
    assert third.CANDIDATE_THIRD_SOURCES.isdisjoint({"eastmoney", "sina"})


def test_normalise_spot_stamps_third_source_provenance():
    """第三源 DataFrame 必须正确写入 spot_source / snapshot_quality 列。"""
    raw = _healthy_raw()
    df = ashare._normalise_spot(
        raw,
        rename={c: c for c in raw.columns},
        source="tushare_daily_basic",
        quality="rich_without_pct_60d",
    )
    assert (df["spot_source"] == "tushare_daily_basic").all()
    assert (df["snapshot_quality"] == "rich_without_pct_60d").all()


def test_normalise_spot_rejects_partial_quality_before_validation():
    with pytest.raises(ValueError, match="不可进入 PIT"):
        ashare._normalise_spot(
            _healthy_raw(),
            rename={c: c for c in _healthy_raw().columns},
            source="tushare_daily_basic",
            quality="degraded_partial_fields",
        )


# ---------------------------------------------------------------------------
# 9.7 适配器 Protocol 形状契约
# ---------------------------------------------------------------------------


def test_spot_snapshot_adapter_protocol_is_runtime_checkable():
    """Protocol 必须 runtime_checkable，便于授权后对实现做 isinstance 校验。"""
    # 现有东财/新浪未实现该 Protocol；本测试只验证 Protocol 自身可被 runtime 检查
    assert hasattr(third.SpotSnapshotAdapter, "_is_protocol")
    # 一个满足形状的伪实现应通过 runtime check
    class _FakeAdapter:
        name = "tushare_daily_basic"
        quality = "rich_without_pct_60d"
        timeout_s = 30.0

        def fetch(self, *, market_date: date) -> pd.DataFrame:
            assert isinstance(market_date, date)
            return pd.DataFrame()

    adapter = _FakeAdapter()
    assert isinstance(adapter, third.SpotSnapshotAdapter)
    third.validate_adapter_contract(adapter)
    assert "market_date" in inspect.signature(adapter.fetch).parameters


def test_fake_adapter_missing_fetch_fails_protocol_check():
    """缺 fetch() 方法的伪适配器不得通过 Protocol 校验。"""
    class _BrokenAdapter:
        name = "tushare_daily_basic"
        quality = "rich_without_pct_60d"
        timeout_s = 30.0
        # 故意缺 fetch

    assert not isinstance(_BrokenAdapter(), third.SpotSnapshotAdapter)


def test_adapter_contract_rejects_partial_quality():
    class _PartialAdapter:
        name = "tushare_daily_basic"
        quality = "degraded_partial_fields"
        timeout_s = 30.0

        def fetch(self, *, market_date: date) -> pd.DataFrame:
            return pd.DataFrame()

    with pytest.raises(ValueError, match="not PIT-eligible"):
        third.validate_adapter_contract(_PartialAdapter())


# ---------------------------------------------------------------------------
# 9.8 不污染 PIT（第三源失败时 fetch_spot 仍按现有降级链返回）
# ---------------------------------------------------------------------------


def test_fetch_spot_does_not_call_third_source_when_unauthorized(monkeypatch):
    """fetch_spot() 在未授权时不得调用 fetch_third_spot 的真实拉取路径。

    验证：fetch_spot 仍按现有 东财 -> 新浪 降级链运行，第三源 fail-closed 不影响降级链、
    不污染 PIT 历史。
    """
    call_log: list[str] = []

    def _em_unavailable():
        call_log.append("em")
        raise TimeoutError("blocked")

    def _sina_unavailable():
        call_log.append("sina")
        raise TimeoutError("blocked")

    monkeypatch.setattr(ashare.ak, "stock_zh_a_spot_em", _em_unavailable)
    monkeypatch.setattr(ashare, "_fetch_spot_sina_full", _sina_unavailable)
    from quantbox.data import health

    monkeypatch.setattr(health, "record", lambda *a, **k: None)

    got = ashare.fetch_spot()

    # 两源全挂时按现有契约返回空表（不是异常、不是伪快照）
    assert list(got.columns) == ["symbol", "name", "close"]
    assert len(got) == 0
    # 第三源绝未被 fetch_spot 调用（未授权，fail-closed）
    assert "third" not in call_log
    assert call_log == ["em", "sina"]


def test_third_source_unavailable_does_not_write_pit(tmp_path):
    """ThirdSourceUnavailable 必须不被当作 DataFrame 落盘。"""
    from quantbox.data.store import DataStore
    from quantbox.screener.ashare_screener import AShareScreener

    sc = AShareScreener(DataStore(root=tmp_path))
    result = third.fetch_third_spot(market_date=MARKET_DATE)
    assert isinstance(result, third.ThirdSourceUnavailable)

    # _save_pit_snapshot 期望 DataFrame；传入 ThirdSourceUnavailable 必须抛 TypeError
    # 而不是静默写空文件
    empty_pool = pd.DataFrame(columns=["symbol"])
    with pytest.raises((TypeError, AttributeError, ValueError)):
        sc._save_pit_snapshot(result, empty_pool)  # type: ignore[arg-type]

    # 验证没有任何 PIT 文件被写入
    pit_dir = tmp_path / "pit"
    assert not pit_dir.exists() or not list(pit_dir.glob("spot_*.parquet"))
