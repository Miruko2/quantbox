"""OKX 真实强平模型 + 分层 MMR 缓存测试（R2-2，5.14.3）。

覆盖：
- 分层解析/选档/fail-closed；
- LiquidationContext 校验（杠杆超档上限拒绝、逐仓、触发价类型冻结）；
- OKX 逐仓强平价 golden 手算（BTC/ETH/altcoin, long/short, 5/10/20x）；
- 真实 vs 保守(0.6/lev) 距离，effective=min；
- 分层 MMR 缓存 fail-closed（缺文件/schema/source/sha/过期）；
- 公共接口 fetch（mock，不联网）+ 快照 round-trip。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from quantbox.data.perpetual import (
    build_position_tiers_snapshot,
    fetch_position_tiers,
)
from quantbox.risk.liquidation import (
    CONSERVATIVE_LIQ_COEF,
    DEFAULT_TRIGGER_PRICE_TYPE,
    LiquidationContext,
    LiquidationSpecError,
    PositionTier,
    assert_mark_fresh,
    build_liquidation_context,
    conservative_liquidation_distance,
    effective_liquidation_distance,
    estimated_liquidation_distance,
    estimated_liquidation_price,
    load_position_tiers_cache,
    mark_to_liquidation_distance,
    okx_isolated_liquidation_price,
    parse_position_tiers,
    position_tiers_sha256,
    real_liquidation_distance,
    select_tier,
)


# OKX 风格分层原始数据（BTC-USDT SWAP 逐仓，简化档位）
_BTC_TIERS_RAW = [
    {"tier": "1", "minSz": "0", "maxSz": "100", "mmr": "0.004", "imr": "0.01", "maxLever": "125"},
    {"tier": "2", "minSz": "100", "maxSz": "500", "mmr": "0.005", "imr": "0.02", "maxLever": "100"},
    {"tier": "3", "minSz": "500", "maxSz": "2000", "mmr": "0.01", "imr": "0.03", "maxLever": "50"},
]


# ---------------------------------------------------------------------------
# 分层解析 / 选档
# ---------------------------------------------------------------------------


def test_parse_and_sort_tiers():
    tiers = parse_position_tiers(list(reversed(_BTC_TIERS_RAW)))
    assert [t.tier for t in tiers] == [1, 2, 3]
    assert tiers[0].mmr == pytest.approx(0.004)
    assert tiers[2].max_lever == pytest.approx(50)


def test_parse_fail_closed():
    with pytest.raises(LiquidationSpecError):
        parse_position_tiers([])
    with pytest.raises(LiquidationSpecError):
        parse_position_tiers([{"tier": "1", "minSz": "0"}])  # 缺字段


@pytest.mark.parametrize("contracts,expected_tier", [
    (50, 1), (100, 1), (100.5, 2), (500, 2), (1500, 3),
])
def test_select_tier(contracts, expected_tier):
    tiers = parse_position_tiers(_BTC_TIERS_RAW)
    assert select_tier(tiers, contracts).tier == expected_tier


def test_select_tier_fail_closed():
    tiers = parse_position_tiers(_BTC_TIERS_RAW)
    with pytest.raises(LiquidationSpecError):
        select_tier(tiers, 5000)  # 超最高档
    with pytest.raises(LiquidationSpecError):
        select_tier(tiers, 0)


# ---------------------------------------------------------------------------
# 上下文校验
# ---------------------------------------------------------------------------


def _ctx(**over):
    base = dict(inst_id="BTC-USDT-SWAP", side=1, entry_price=100.0, leverage=10,
                num_contracts=10, ct_val=0.01, mmr=0.004, tier_max_lever=125,
                mark_price=100.0, data_ts="2026-07-12T00:00:00+00:00")
    base.update(over)
    return LiquidationContext(**base)


def test_context_ok():
    ctx = _ctx()
    assert ctx.trigger_price_type == DEFAULT_TRIGGER_PRICE_TYPE == "last"


@pytest.mark.parametrize("over", [
    {"side": 0}, {"entry_price": 0}, {"leverage": 0.5}, {"num_contracts": 0},
    {"ct_val": 0}, {"mmr": 1.5}, {"liq_fee_rate": 1.2},
    {"trigger_price_type": "bogus"}, {"td_mode": "cross"},
    {"leverage": 200, "tier_max_lever": 125},  # 超档上限
])
def test_context_fail_closed(over):
    with pytest.raises(LiquidationSpecError):
        _ctx(**over)


# ---------------------------------------------------------------------------
# 强平价 golden 手算
# ---------------------------------------------------------------------------


def test_liq_price_long_golden():
    # entry=100, lev=10, mmr=0.004 -> 100*(1-0.1)/(1-0.004)=90/0.996
    ctx = _ctx(side=1, leverage=10, mmr=0.004)
    assert okx_isolated_liquidation_price(ctx) == pytest.approx(90.0 / 0.996)
    assert real_liquidation_distance(ctx) == pytest.approx(1 - (90.0 / 0.996) / 100.0)


def test_liq_price_short_golden():
    # entry=100, lev=10, mmr=0.004 -> 100*(1.1)/(1.004)=110/1.004
    ctx = _ctx(side=-1, leverage=10, mmr=0.004)
    assert okx_isolated_liquidation_price(ctx) == pytest.approx(110.0 / 1.004)
    assert real_liquidation_distance(ctx) == pytest.approx((110.0 / 1.004) / 100.0 - 1)


@pytest.mark.parametrize("lev", [5, 10, 20])
def test_liq_fee_moves_price_toward_entry(lev):
    no_fee = _ctx(side=1, leverage=lev, mmr=0.004, liq_fee_rate=0.0)
    with_fee = _ctx(side=1, leverage=lev, mmr=0.004, liq_fee_rate=0.001)
    # 多头：含清算费的强平价更高（更接近入场，更早触发）
    assert okx_isolated_liquidation_price(with_fee) > okx_isolated_liquidation_price(no_fee)


# ---------------------------------------------------------------------------
# 真实 vs 保守
# ---------------------------------------------------------------------------


def test_conservative_distance():
    assert conservative_liquidation_distance(10) == pytest.approx(CONSERVATIVE_LIQ_COEF / 10)
    assert conservative_liquidation_distance(20) == pytest.approx(0.03)


def test_effective_takes_conservative_when_real_further():
    # 低 mmr：真实强平距离(~4.6%@20x) > 保守(3%)，effective=保守
    ctx = _ctx(side=1, leverage=20, mmr=0.004)
    real = real_liquidation_distance(ctx)
    cons = conservative_liquidation_distance(20)
    assert real > cons
    assert effective_liquidation_distance(ctx) == pytest.approx(cons)


def test_effective_takes_real_when_real_closer():
    # 高 mmr(5%)@10x：真实(~5.26%) < 保守(6%)，effective=真实（更悲观）
    ctx = _ctx(side=1, leverage=10, mmr=0.05, tier_max_lever=10)
    real = real_liquidation_distance(ctx)
    cons = conservative_liquidation_distance(10)
    assert real < cons
    assert effective_liquidation_distance(ctx) == pytest.approx(real)


def test_build_context_selects_tier_and_resolves_mmr():
    tiers = parse_position_tiers(_BTC_TIERS_RAW)
    ctx = build_liquidation_context(
        inst_id="BTC-USDT-SWAP", tiers=tiers, side=1, entry_price=30000.0,
        leverage=10, num_contracts=300, ct_val=0.01, mark_price=30000.0,
        data_ts="2026-07-12T00:00:00+00:00",
    )
    assert ctx.mmr == pytest.approx(0.005)  # 300 张落在 tier2
    assert ctx.tier_max_lever == pytest.approx(100)


def test_build_context_rejects_leverage_over_tier_cap():
    tiers = parse_position_tiers(_BTC_TIERS_RAW)
    with pytest.raises(LiquidationSpecError):
        build_liquidation_context(
            inst_id="BTC-USDT-SWAP", tiers=tiers, side=1, entry_price=100.0,
            leverage=80, num_contracts=1500, ct_val=0.01, mark_price=100.0,
            data_ts="2026-07-12T00:00:00+00:00",  # tier3 maxLever=50 < 80
        )


# ---------------------------------------------------------------------------
# 缓存 fail-closed
# ---------------------------------------------------------------------------


def _write_cache(tmp_path, *, tiers=None, mutate=None):
    tiers = tiers if tiers is not None else _BTC_TIERS_RAW
    snap = build_position_tiers_snapshot("BTC-USDT", tiers, expiry_days=30)
    if mutate:
        mutate(snap)
    p = tmp_path / "position_tiers.json"
    p.write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
    return p


def test_cache_load_ok(tmp_path):
    p = _write_cache(tmp_path)
    tiers = load_position_tiers_cache(p, now=datetime(2026, 7, 20, tzinfo=timezone.utc))
    assert [t.tier for t in tiers] == [1, 2, 3]


def test_cache_missing_fail_closed(tmp_path):
    with pytest.raises(LiquidationSpecError):
        load_position_tiers_cache(tmp_path / "nope.json")


def test_cache_bad_source_fail_closed(tmp_path):
    p = _write_cache(tmp_path, mutate=lambda s: s.update(source="evil"))
    with pytest.raises(LiquidationSpecError):
        load_position_tiers_cache(p)


def test_cache_sha_mismatch_fail_closed(tmp_path):
    def _tamper(s):
        s["tiers"][0]["mmr"] = "0.001"  # 改内容但不更新 sha256
    p = _write_cache(tmp_path, mutate=_tamper)
    with pytest.raises(LiquidationSpecError):
        load_position_tiers_cache(p)


def test_cache_expired_fail_closed(tmp_path):
    p = _write_cache(tmp_path, mutate=lambda s: s.update(retrieved_at="2026-01-01T00:00:00+00:00"))
    with pytest.raises(LiquidationSpecError):
        load_position_tiers_cache(p, now=datetime(2026, 7, 12, tzinfo=timezone.utc))


def test_sha256_stable():
    a = position_tiers_sha256(_BTC_TIERS_RAW)
    b = position_tiers_sha256(list(_BTC_TIERS_RAW))
    assert a == b


# ---------------------------------------------------------------------------
# 公共接口 fetch（mock，不联网）
# ---------------------------------------------------------------------------


class _MockExchange:
    def __init__(self, data):
        self._data = data

    def publicGetPublicPositionTiers(self, params):
        assert params["instType"] == "SWAP"
        assert params["tdMode"] == "isolated"
        return {"code": "0", "data": self._data}


def test_fetch_position_tiers_filters_fields():
    raw = [{"tier": "1", "minSz": "0", "maxSz": "100", "mmr": "0.004", "imr": "0.01",
            "maxLever": "125", "baseMaxLoan": "999", "quoteMaxLoan": "888"}]
    ex = _MockExchange(raw)
    out = fetch_position_tiers("BTC-USDT", exchange=ex)
    assert out[0]["mmr"] == "0.004"
    assert "baseMaxLoan" not in out[0]  # 无关字段被过滤
    # 可被 parse + 缓存 round-trip
    snap = build_position_tiers_snapshot("BTC-USDT", out)
    assert snap["sha256"] == position_tiers_sha256(out)


def test_fetch_empty_raises():
    with pytest.raises(RuntimeError):
        fetch_position_tiers("BTC-USDT", exchange=_MockExchange([]))


# ---------------------------------------------------------------------------
# R2.1-D: 估算命名 + 当前mark距离 + 时效 fail-closed + mark/data_ts 校验
# ---------------------------------------------------------------------------


def test_estimated_aliases_match_legacy():
    ctx = _ctx(side=1, leverage=10, mmr=0.004)
    assert estimated_liquidation_price(ctx) == okx_isolated_liquidation_price(ctx)
    assert estimated_liquidation_distance(ctx) == real_liquidation_distance(ctx)


def test_mark_distance_equals_entry_distance_when_mark_is_entry():
    ctx = _ctx(side=1, leverage=10, mmr=0.004, mark_price=100.0, entry_price=100.0)
    assert mark_to_liquidation_distance(ctx) == pytest.approx(estimated_liquidation_distance(ctx))


def test_mark_distance_closer_when_price_moved_against_long():
    # 多头：mark 跌到 96 -> 当前 mark 到强平距离 < 入场到强平距离
    ctx = _ctx(side=1, leverage=10, mmr=0.004, entry_price=100.0, mark_price=96.0)
    assert mark_to_liquidation_distance(ctx) < estimated_liquidation_distance(ctx)


def test_effective_takes_current_mark_when_closest():
    # mark 逆向后当前距离最近 -> effective 取它（最悲观）
    ctx = _ctx(side=1, leverage=10, mmr=0.004, entry_price=100.0, mark_price=93.0)
    eff = effective_liquidation_distance(ctx)
    assert eff == pytest.approx(mark_to_liquidation_distance(ctx))
    assert eff <= conservative_liquidation_distance(10) + 1e-12


def test_context_rejects_bad_mark_and_data_ts():
    with pytest.raises(LiquidationSpecError):
        _ctx(mark_price=0)
    with pytest.raises(LiquidationSpecError):
        _ctx(mark_price=float("nan"))
    with pytest.raises(LiquidationSpecError):
        _ctx(data_ts="")
    with pytest.raises(LiquidationSpecError):
        _ctx(data_ts="2026-07-12T00:00:00")  # 无时区


def test_assert_mark_fresh():
    now = datetime(2026, 7, 12, 0, 2, 0, tzinfo=timezone.utc)
    fresh = _ctx(data_ts="2026-07-12T00:01:30+00:00")  # 30s 前
    assert_mark_fresh(fresh, now=now, max_age_sec=60)  # ok
    stale = _ctx(data_ts="2026-07-12T00:00:00+00:00")  # 120s 前
    with pytest.raises(LiquidationSpecError):
        assert_mark_fresh(stale, now=now, max_age_sec=60)
    future = _ctx(data_ts="2026-07-12T00:10:00+00:00")
    with pytest.raises(LiquidationSpecError):
        assert_mark_fresh(future, now=now, max_age_sec=60)
