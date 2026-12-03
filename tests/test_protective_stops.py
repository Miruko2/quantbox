"""通用保护止损 + 整篮同步退出协议的 property/fuzz + golden 测试。

对应 AI_HANDOFF_NEXT v46l 的下一主线（风险/执行层基础设施）。
不依赖第三方 property 库：用固定 seed 的随机 OHLC 做确定性 fuzz，
每个 seed 断言不变式（invariants），失败可复现。

覆盖的核心不变式：
- P1 结构性距离：stop_distance 永远严格 < liq_distance；上限=liq*0.5。
- P2 安全闸：assert_stop_safe 拒绝 <=0 或 > 上限的止损。
- P3 止损先于强平：保护退出 bar <= 首个强平 bar（除非同 bar 跳空穿过强平价）。
- P4 亏损有界：无跳空时触发腿的不利价距 <= stop_distance。
- P5 跳空诚实：open 穿止损时按 open 成交（stop_gap），可超出止损界。
- P6 整篮原子：所有腿共享同一 exit_offset，无孤儿腿。
- P7 同步语义：触发腿用保护价、同步腿用 close+单边成本；多腿同 bar 触发标 intrabar_unknown。
- P8 确定性：同输入同输出。
- P9 单调性：更紧的止损 -> 退出不晚于更松的止损。
"""
from __future__ import annotations

import random

import pytest

from quantbox.research.protective_stops import (
    LIQ_COEF,
    STOP_CAP_FRACTION,
    UnsafeStopError,
    BasketLegSpec,
    apply_basket_sync_exit,
    assert_stop_safe,
    basket_bounded_loss_per_leg,
    find_leg_protective_exit,
    liq_distance_for_leverage,
    realized_leg_return,
    stop_distance_cap,
    stop_distance_from_fraction,
)


# ---------------------------------------------------------------------------
# 合成 bar 构造工具
# ---------------------------------------------------------------------------


def _random_walk_bars(rng, n, entry_price, *, drift=0.0, vol=0.02):
    """生成 n 根连续（无跳空）的 OHLC：open[b]=close[b-1]。

    连续性保证：open 等于上一根 close，因此不会人工制造跳空。
    """
    opens, highs, lows, closes = [], [], [], []
    prev_close = entry_price
    for _ in range(n):
        op = prev_close
        ret = drift + rng.gauss(0.0, vol)
        cl = max(op * (1.0 + ret), 1e-6)
        hi = max(op, cl) * (1.0 + abs(rng.gauss(0.0, vol / 2)))
        lo = min(op, cl) * (1.0 - abs(rng.gauss(0.0, vol / 2)))
        lo = max(lo, 1e-9)
        opens.append(op)
        highs.append(hi)
        lows.append(lo)
        closes.append(cl)
        prev_close = cl
    return opens, highs, lows, closes


# ---------------------------------------------------------------------------
# P1/P2 结构性距离 + 安全闸
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lev", [1, 2, 3, 5, 10, 20, 50])
def test_liq_and_cap_relationship(lev):
    liq = liq_distance_for_leverage(lev)
    cap = stop_distance_cap(lev)
    assert liq == pytest.approx(LIQ_COEF / max(lev, 1.0))
    assert cap == pytest.approx(liq * STOP_CAP_FRACTION)
    # 上限严格小于强平价距
    assert cap < liq


@pytest.mark.parametrize("lev", [1, 5, 10, 20])
@pytest.mark.parametrize("frac", [0.01, 0.25, 0.5, 0.99, 1.0])
def test_stop_from_fraction_always_inside_liq(lev, frac):
    stop = stop_distance_from_fraction(lev, frac)
    liq = liq_distance_for_leverage(lev)
    assert 0.0 < stop <= stop_distance_cap(lev) + 1e-15
    assert stop < liq  # 永远在强平价之内
    assert_stop_safe(stop, lev)  # 不应抛异常


@pytest.mark.parametrize("lev", [5, 20])
def test_assert_stop_safe_rejects_unsafe(lev):
    cap = stop_distance_cap(lev)
    with pytest.raises(UnsafeStopError):
        assert_stop_safe(0.0, lev)
    with pytest.raises(UnsafeStopError):
        assert_stop_safe(-0.01, lev)
    with pytest.raises(UnsafeStopError):
        assert_stop_safe(cap * 2, lev)  # 超过上限
    # 恰好在上限内应通过
    assert_stop_safe(cap, lev)


def test_stop_from_fraction_rejects_bad_fraction():
    with pytest.raises(ValueError):
        stop_distance_from_fraction(10, 0.0)
    with pytest.raises(ValueError):
        stop_distance_from_fraction(10, 1.5)


# ---------------------------------------------------------------------------
# 单腿：基本成交口径 golden
# ---------------------------------------------------------------------------


def test_long_intrabar_stop_fills_at_stop_price():
    entry = 100.0
    lev = 20  # liq=0.03, cap=0.015
    stop = stop_distance_from_fraction(lev, 1.0)  # =0.015
    stop_price = entry * (1 - stop)  # 98.5
    # bar0 正常，bar1 盘中触及止损（low 穿 stop，但 open 未跳空）
    opens = [100.0, 99.5]
    highs = [101.0, 99.8]
    lows = [99.5, 98.0]  # bar1 low=98.0 <= 98.5
    closes = [99.5, 98.7]
    ex = find_leg_protective_exit(opens, highs, lows, closes,
                                  side=1, entry_price=entry, stop_distance=stop, leverage=lev)
    assert ex.exit_offset == 1
    assert ex.exit_reason == "stop"
    assert ex.exit_price == pytest.approx(stop_price)
    assert ex.protective is True


def test_long_gap_through_stop_fills_at_open():
    entry = 100.0
    lev = 20
    stop = stop_distance_from_fraction(lev, 1.0)  # 0.015 -> stop_price 98.5
    opens = [100.0, 97.0]  # bar1 open 跳空到 97.0 < 98.5
    highs = [101.0, 97.5]
    lows = [99.0, 96.0]
    closes = [99.5, 96.5]
    ex = find_leg_protective_exit(opens, highs, lows, closes,
                                  side=1, entry_price=entry, stop_distance=stop, leverage=lev)
    assert ex.exit_offset == 1
    assert ex.exit_reason == "stop_gap"
    assert ex.exit_price == pytest.approx(97.0)  # 按 open 成交（比 stop 更差）


def test_short_intrabar_stop():
    entry = 100.0
    lev = 20
    stop = stop_distance_from_fraction(lev, 1.0)  # 0.015 -> stop_price 101.5
    opens = [100.0, 100.5]
    highs = [100.8, 102.0]  # bar1 high=102 >= 101.5
    lows = [99.5, 100.2]
    closes = [100.5, 101.8]
    ex = find_leg_protective_exit(opens, highs, lows, closes,
                                  side=-1, entry_price=entry, stop_distance=stop, leverage=lev)
    assert ex.exit_offset == 1
    assert ex.exit_reason == "stop"
    assert ex.exit_price == pytest.approx(entry * (1 + stop))


def test_time_exit_when_no_stop_hit():
    entry = 100.0
    lev = 5  # liq=0.12, cap=0.06
    stop = stop_distance_from_fraction(lev, 1.0)  # 0.06 -> stop_price 94
    opens = [100.0, 100.5, 101.0]
    highs = [101.0, 101.5, 102.0]
    lows = [99.5, 100.0, 100.5]  # 从不跌破 94
    closes = [100.5, 101.0, 101.5]
    ex = find_leg_protective_exit(opens, highs, lows, closes,
                                  side=1, entry_price=entry, stop_distance=stop, leverage=lev)
    assert ex.exit_reason == "time_exit"
    assert ex.exit_offset == 2
    assert ex.exit_price == pytest.approx(101.5)
    assert ex.protective is False


# ---------------------------------------------------------------------------
# P3/P4/P5 fuzz：止损先于强平 + 亏损有界 + 跳空诚实
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(60))
def test_fuzz_stop_before_liquidation_and_bounded(seed):
    rng = random.Random(seed)
    lev = rng.choice([5, 10, 20])
    frac = rng.choice([0.25, 0.5, 0.75, 1.0])
    stop = stop_distance_from_fraction(lev, frac)
    liq = liq_distance_for_leverage(lev)
    side = rng.choice([1, -1])
    entry = rng.uniform(10.0, 5000.0)
    n = rng.randint(3, 40)
    # 连续 random walk（无人工跳空），带轻微不利漂移增加触发概率
    drift = -0.01 * side  # 对该方向不利
    opens, highs, lows, closes = _random_walk_bars(rng, n, entry, drift=drift, vol=0.05)

    ex = find_leg_protective_exit(opens, highs, lows, closes,
                                  side=side, entry_price=entry,
                                  stop_distance=stop, leverage=lev, max_hold=n)

    # P3：若无止损会强平，保护退出必然不晚于首个强平 bar
    if ex.liq_would_breach_offset is not None:
        assert ex.exit_offset <= ex.liq_would_breach_offset
        # 连续 walk 情况下（open=前一 close），触发腿绝不会跳空穿过强平价
        # （下跌先碰 stop_price 再碰 liq_price）——除非单根 bar 内 low 一次探到 liq 之下，
        # 但那也意味着先穿过了 stop，exit_reason 应是 stop 且 offset <= liq offset。
        assert ex.exit_reason in ("stop", "stop_gap")

    # P4：无跳空触发（reason=="stop"）时，已实现亏损幅度 <= stop_distance 且严格 < liq。
    # long 在 entry*(1-stop) 成交 -> 恰为 -stop；short 在 entry*(1+stop) 成交 ->
    # -stop/(1+stop)（做空收益不对称，幅度略小于 stop）。两者都 <= stop 且 > -liq。
    if ex.exit_reason == "stop":
        realized = realized_leg_return(ex, side=side, entry_price=entry)
        assert -realized <= stop + 1e-9
        assert realized > -liq  # 绝不接近全额保证金损失
        if side == 1:
            assert realized == pytest.approx(-stop, abs=1e-9)

    # P5：stop_gap 时成交价即该 bar 的 open，可能超出 stop（诚实跳空）
    if ex.exit_reason == "stop_gap":
        assert ex.exit_price == pytest.approx(opens[ex.exit_offset])


@pytest.mark.parametrize("seed", range(40))
def test_fuzz_determinism(seed):
    rng = random.Random(seed)
    lev = rng.choice([5, 10, 20])
    stop = stop_distance_from_fraction(lev, rng.choice([0.3, 0.6, 1.0]))
    side = rng.choice([1, -1])
    entry = rng.uniform(10.0, 1000.0)
    n = rng.randint(3, 30)
    bars = _random_walk_bars(rng, n, entry, drift=-0.005 * side, vol=0.04)
    kw = dict(side=side, entry_price=entry, stop_distance=stop, leverage=lev, max_hold=n)
    ex1 = find_leg_protective_exit(*bars, **kw)
    ex2 = find_leg_protective_exit(*bars, **kw)
    assert ex1 == ex2  # 冻结 dataclass 相等


@pytest.mark.parametrize("seed", range(40))
def test_fuzz_tighter_stop_exits_no_later(seed):
    """P9 单调性：更紧的止损 -> 退出偏移不晚于更松的止损。"""
    rng = random.Random(seed)
    lev = rng.choice([5, 10, 20])
    side = rng.choice([1, -1])
    entry = rng.uniform(10.0, 1000.0)
    n = rng.randint(5, 40)
    bars = _random_walk_bars(rng, n, entry, drift=-0.008 * side, vol=0.05)
    tight = stop_distance_from_fraction(lev, 0.3)
    loose = stop_distance_from_fraction(lev, 1.0)
    ex_tight = find_leg_protective_exit(*bars, side=side, entry_price=entry,
                                        stop_distance=tight, leverage=lev, max_hold=n)
    ex_loose = find_leg_protective_exit(*bars, side=side, entry_price=entry,
                                        stop_distance=loose, leverage=lev, max_hold=n)
    assert ex_tight.exit_offset <= ex_loose.exit_offset


# ---------------------------------------------------------------------------
# P6/P7 整篮同步退出
# ---------------------------------------------------------------------------


def _leg(symbol, side, entry, bars):
    o, h, l, c = bars
    return BasketLegSpec(symbol=symbol, side=side, entry_price=entry,
                         opens=o, highs=h, lows=l, closes=c)


def test_basket_atomic_all_legs_same_exit_offset():
    lev = 20
    stop = stop_distance_from_fraction(lev, 1.0)  # 0.015
    # long 腿在 bar1 触发止损；short 腿本身不触发
    long_bars = ([100.0, 99.0], [100.5, 99.2], [99.0, 98.0], [99.0, 98.3])  # bar1 low 98<98.5
    short_bars = ([50.0, 50.1], [50.2, 50.3], [49.8, 49.9], [50.1, 50.2])  # 平稳
    legs = [_leg("A", 1, 100.0, long_bars), _leg("B", -1, 50.0, short_bars)]
    res = apply_basket_sync_exit(legs, leverage=lev, stop_distance=stop,
                                 sync_exit_cost=0.002, max_hold=2)
    # 所有腿共享同一 exit_offset（无孤儿腿）
    offsets = {leg.exit_offset for leg in res.legs}
    assert len(offsets) == 1
    assert res.exit_offset == 1
    assert res.any_protective is True
    assert res.trigger_symbols == ["A"]
    # 触发腿 A 用保护价、无额外成本
    a = next(l for l in res.legs if l.symbol == "A")
    assert a.is_trigger and not a.is_sync
    assert a.extra_exit_cost == 0.0
    # 同步腿 B 用 close + 单边成本
    b = next(l for l in res.legs if l.symbol == "B")
    assert b.is_sync and not b.is_trigger
    assert b.exit_reason == "protective_sync_exit"
    assert b.exit_price == pytest.approx(short_bars[3][1])  # closes[1]
    assert b.extra_exit_cost == pytest.approx(0.002)


def test_basket_multiple_legs_trigger_same_bar():
    lev = 20
    stop = stop_distance_from_fraction(lev, 1.0)  # 0.015
    # 两腿都在 bar0 触发（都做多，都大跌）
    a_bars = ([100.0], [100.2], [98.0], [98.2])  # low 98 < 98.5
    b_bars = ([200.0], [200.2], [196.0], [196.5])  # stop_price=197 > low 196
    legs = [_leg("A", 1, 100.0, a_bars), _leg("B", 1, 200.0, b_bars)]
    res = apply_basket_sync_exit(legs, leverage=lev, stop_distance=stop,
                                 sync_exit_cost=0.002, max_hold=1)
    assert res.exit_offset == 0
    assert set(res.trigger_symbols) == {"A", "B"}
    assert res.intrabar_order_unknown is True
    # 两腿都是触发腿，都无额外成本
    for leg in res.legs:
        assert leg.is_trigger and not leg.is_sync
        assert leg.extra_exit_cost == 0.0


def test_basket_time_exit_when_no_leg_triggers():
    lev = 5
    stop = stop_distance_from_fraction(lev, 1.0)  # 0.06
    a_bars = ([100.0, 100.5, 101.0], [101, 101.5, 102], [99.5, 100, 100.5], [100.5, 101, 101.5])
    b_bars = ([50.0, 50.1, 50.2], [50.3, 50.4, 50.5], [49.8, 49.9, 50.0], [50.1, 50.2, 50.3])
    legs = [_leg("A", 1, 100.0, a_bars), _leg("B", -1, 50.0, b_bars)]
    res = apply_basket_sync_exit(legs, leverage=lev, stop_distance=stop,
                                 sync_exit_cost=0.002, max_hold=3)
    assert res.any_protective is False
    assert res.exit_offset == 2
    assert res.trigger_symbols == []
    for leg in res.legs:
        assert leg.exit_reason == "time_exit"
        assert leg.extra_exit_cost == 0.0
        assert leg.exit_offset == 2


@pytest.mark.parametrize("seed", range(60))
def test_fuzz_basket_atomicity_and_no_orphans(seed):
    rng = random.Random(seed)
    lev = rng.choice([5, 10, 20])
    stop = stop_distance_from_fraction(lev, rng.choice([0.3, 0.6, 1.0]))
    n = rng.randint(3, 25)
    n_legs = rng.randint(2, 6)
    legs = []
    for k in range(n_legs):
        side = rng.choice([1, -1])
        entry = rng.uniform(10.0, 2000.0)
        bars = _random_walk_bars(rng, n, entry, drift=rng.uniform(-0.02, 0.01) * side, vol=0.05)
        legs.append(_leg(f"S{k}", side, entry, bars))
    res = apply_basket_sync_exit(legs, leverage=lev, stop_distance=stop,
                                 sync_exit_cost=0.002, max_hold=n)
    # P6 原子性：所有腿共享同一 exit_offset
    offsets = {leg.exit_offset for leg in res.legs}
    assert len(offsets) == 1
    assert res.exit_offset in range(n)
    # 腿数守恒（无孤儿、无凭空多出的腿）
    assert len(res.legs) == n_legs
    assert {leg.symbol for leg in res.legs} == {f"S{k}" for k in range(n_legs)}
    # P7：触发腿无额外成本；同步腿有单边成本且 reason 正确
    n_trigger = sum(1 for leg in res.legs if leg.is_trigger)
    if res.any_protective:
        assert n_trigger == len(res.trigger_symbols) >= 1
        for leg in res.legs:
            if leg.is_trigger:
                assert leg.extra_exit_cost == 0.0
                assert leg.exit_reason in ("stop", "stop_gap")
            else:
                assert leg.is_sync
                assert leg.extra_exit_cost == pytest.approx(0.002)
                assert leg.exit_reason == "protective_sync_exit"
        # 多腿同 bar 触发 -> intrabar_order_unknown
        assert res.intrabar_order_unknown == (n_trigger > 1)
    else:
        # 全篮时间到期
        assert n_trigger == 0
        assert all(leg.exit_reason == "time_exit" for leg in res.legs)


# ---------------------------------------------------------------------------
# 亏损上界工具
# ---------------------------------------------------------------------------


def test_bounded_loss_formula():
    # 20x, size_frac=0.10 -> exposure=2.0; stop=0.015, sync_cost=0.002
    bound = basket_bounded_loss_per_leg(0.015, 20, 0.10, 0.002)
    assert bound == pytest.approx((0.015 + 0.002) * 2.0)


@pytest.mark.parametrize("seed", range(40))
def test_fuzz_trigger_leg_loss_within_bound_no_gap(seed):
    """无跳空的触发腿，已实现不利价距不超过 stop_distance。"""
    rng = random.Random(seed)
    lev = rng.choice([5, 10, 20])
    stop = stop_distance_from_fraction(lev, rng.choice([0.4, 0.7, 1.0]))
    side = rng.choice([1, -1])
    entry = rng.uniform(10.0, 1000.0)
    n = rng.randint(3, 30)
    bars = _random_walk_bars(rng, n, entry, drift=-0.01 * side, vol=0.04)
    ex = find_leg_protective_exit(*bars, side=side, entry_price=entry,
                                  stop_distance=stop, leverage=lev, max_hold=n)
    if ex.exit_reason == "stop":  # 盘中触及（非跳空）
        realized = realized_leg_return(ex, side=side, entry_price=entry)
        # 亏损幅度 <= stop_distance，绝不接近全额保证金
        assert -realized <= stop + 1e-9
        assert -realized < liq_distance_for_leverage(lev)
        if side == 1:
            assert realized == pytest.approx(-stop, abs=1e-9)
