"""原生止损状态机 + 离线故障矩阵测试（R2-4，5.14.5）。

锁定铁律不变式：任何"有仓无已确认止损"的状态一律 fail-closed（拒开新仓），
只有 PROTECTED 才放行开仓；一切不确定态保守 fail-closed。
"""
from __future__ import annotations

import pytest

from quantbox.live.stop_state_machine import (
    Action,
    Decision,
    ProtectionState,
    assert_protection_invariant,
    requires_emergency_reduce,
    step,
)


# 故障矩阵：event -> (期望状态, 是否 fail_closed)
_MATRIX = {
    "position_opened_stop_submitted": (ProtectionState.STOP_PENDING, True),
    "stop_confirmed": (ProtectionState.PROTECTED, False),
    "position_closed": (ProtectionState.NO_POSITION, False),
    "stop_create_timeout": (ProtectionState.UNKNOWN, True),
    "reconcile_found_stop": (ProtectionState.PROTECTED, False),
    "reconcile_no_stop": (ProtectionState.PROTECTION_MISSING, True),
    "stop_rejected": (ProtectionState.PROTECTION_MISSING, True),
    "position_qty_changed_stop_stale": (ProtectionState.PROTECTION_MISSING, True),
    "sync_leg_reject": (ProtectionState.PROTECTION_MISSING, True),
    "network_disconnect": (ProtectionState.UNKNOWN, True),
    "process_crash_restart": (ProtectionState.UNKNOWN, True),
    "restart_reclaim_found": (ProtectionState.PROTECTED, False),
    "restart_reclaim_missing": (ProtectionState.PROTECTION_MISSING, True),
    "orphan_algo_detected": (ProtectionState.NO_POSITION, False),
    "quantization_mismatch": (ProtectionState.PROTECTION_MISSING, True),
    "emergency_flatten_done": (ProtectionState.FLATTENED, False),
}


@pytest.mark.parametrize("event,expected", _MATRIX.items())
def test_matrix_state_and_failclosed(event, expected):
    exp_state, exp_fc = expected
    d = step(event)
    assert d.state == exp_state
    assert d.fail_closed is exp_fc


@pytest.mark.parametrize("event", list(_MATRIX))
def test_failclosed_implies_reject_new_opens(event):
    d = step(event)
    if d.fail_closed:
        assert d.has_action(Action.REJECT_NEW_OPENS)
    else:
        # 非 fail-closed 的态要么放行开仓，要么是已平仓终态
        assert d.has_action(Action.ALLOW_NEW_OPENS) or d.state == ProtectionState.FLATTENED


def test_unknown_event_fail_closed():
    d = step("some_never_seen_event")
    assert d.fail_closed is True
    assert d.state == ProtectionState.UNKNOWN
    assert d.has_action(Action.REJECT_NEW_OPENS)


def test_timeout_queries_not_resubmit():
    """创建超时结果未知：查询对账，不盲目重发（防重复挂单）。"""
    d = step("stop_create_timeout")
    assert d.has_action(Action.QUERY_RECONCILE)
    assert not d.has_action(Action.RESUBMIT_STOP)


@pytest.mark.parametrize("event", ["stop_rejected", "sync_leg_reject"])
def test_emergency_reduce_events(event):
    assert requires_emergency_reduce(event) is True


@pytest.mark.parametrize("event", ["reconcile_no_stop", "restart_reclaim_missing", "quantization_mismatch"])
def test_missing_stop_resubmits_or_halts_not_blind_reduce(event):
    # 这些是"无保护但可恢复/需人工"，不一定立即平仓，但一定拒开新仓
    d = step(event)
    assert d.fail_closed is True
    assert d.has_action(Action.REJECT_NEW_OPENS)


def test_quantization_mismatch_halts():
    d = step("quantization_mismatch")
    assert d.has_action(Action.HALT)
    assert not d.has_action(Action.RESUBMIT_STOP)  # 不在不一致下盲目下单


def test_orphan_algo_cancelled():
    d = step("orphan_algo_detected")
    assert d.has_action(Action.CANCEL_ORPHAN)
    assert d.state == ProtectionState.NO_POSITION


# ---------------------------------------------------------------------------
# 不变式检查器
# ---------------------------------------------------------------------------


def test_invariant_ok_when_protected():
    assert_protection_invariant(step("stop_confirmed"), has_open_position=True)  # 不抛


def test_invariant_ok_when_no_position():
    # 有 PROTECTION_MISSING 决策但当前无仓 -> 不适用不变式
    assert_protection_invariant(step("stop_rejected"), has_open_position=False)


@pytest.mark.parametrize("event", [
    "position_opened_stop_submitted", "stop_create_timeout", "reconcile_no_stop",
    "stop_rejected", "position_qty_changed_stop_stale", "sync_leg_reject",
    "network_disconnect", "process_crash_restart", "restart_reclaim_missing",
    "quantization_mismatch",
])
def test_invariant_holds_for_all_unprotected_with_position(event):
    # 有仓 + 非 PROTECTED -> 不变式必须成立（内部已 fail_closed + REJECT）
    assert_protection_invariant(step(event), has_open_position=True)  # 不应抛


def test_invariant_detects_violation():
    # 人为构造违反：有仓、非 PROTECTED、却未 fail_closed
    bad = Decision(ProtectionState.PROTECTION_MISSING, False, (Action.NONE,), "bad")
    with pytest.raises(AssertionError):
        assert_protection_invariant(bad, has_open_position=True)
