"""原生止损下单状态机 + 离线故障矩阵（R2-4，AI_HANDOFF_NEXT 5.14.5）。

对"某个受管仓位的保护状态"建模，覆盖故障矩阵：止损创建超时但交易所已接受、止损拒单、
部分成交致数量不符、同步腿拒单、网络断开、进程崩溃、重启认领、孤儿算法单、价量量化不符。

铁律不变式（本模块强制并由测试锁定）：
  **任何"有仓但无已确认原生止损"的状态一律 fail-closed**——立即拒绝新开仓，
  并根据情况紧急减仓/平仓。只有 PROTECTED（有仓 + 已确认且数量匹配的止损）才放行开仓。
  一切不确定态（超时/断网/崩溃/未知）都保守当作 PROTECTION_MISSING 处理，绝不乐观放行。

本模块纯离线、不联网、不下单；用 mock/合成事件驱动，供 runner/broker 对接同一策略。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ProtectionState(str, Enum):
    NO_POSITION = "no_position"          # 无仓位，无需保护
    STOP_PENDING = "stop_pending"        # 已提交止损，未确认（有仓即未受保护）
    PROTECTED = "protected"              # 有仓 + 已确认且数量匹配的原生止损
    PROTECTION_MISSING = "protection_missing"  # 有仓但止损缺失/不符
    UNKNOWN = "unknown"                  # 不确定（超时/断网/崩溃）——保守 fail-closed
    FLATTENED = "flattened"              # 已紧急平仓


class Action(str, Enum):
    NONE = "none"
    ALLOW_NEW_OPENS = "allow_new_opens"
    REJECT_NEW_OPENS = "reject_new_opens"
    EMERGENCY_REDUCE = "emergency_reduce"      # 紧急减仓/平仓
    RESUBMIT_STOP = "resubmit_stop"            # 重挂/改止损
    QUERY_RECONCILE = "query_reconcile"        # 按 client_id 查询对账（不盲目重发）
    ADOPT_EXISTING = "adopt_existing"          # 认领已存在的算法单
    CANCEL_ORPHAN = "cancel_orphan"            # 撤销孤儿算法单
    HALT = "halt"                              # 停机，等人工


@dataclass(frozen=True)
class Decision:
    state: ProtectionState
    fail_closed: bool
    actions: tuple[Action, ...]
    reason: str

    def has_action(self, action: Action) -> bool:
        return action in self.actions


# 故障矩阵：event -> Decision 工厂。所有"有仓未受保护"分支都 fail_closed + REJECT_NEW_OPENS。
def step(event: str) -> Decision:
    """根据事件返回保护状态决策。未知事件 fail-closed（不乐观放行）。"""
    table = {
        # 正常路径
        "position_opened_stop_submitted": Decision(
            ProtectionState.STOP_PENDING, True,
            (Action.REJECT_NEW_OPENS, Action.QUERY_RECONCILE),
            "止损已提交未确认：有仓未受保护，暂拒开新仓，等确认",
        ),
        "stop_confirmed": Decision(
            ProtectionState.PROTECTED, False,
            (Action.ALLOW_NEW_OPENS,),
            "止损已确认且数量匹配：仓位受保护",
        ),
        "position_closed": Decision(
            ProtectionState.NO_POSITION, False, (Action.ALLOW_NEW_OPENS,),
            "无仓位",
        ),
        # 故障矩阵
        "stop_create_timeout": Decision(
            ProtectionState.UNKNOWN, True,
            (Action.QUERY_RECONCILE, Action.REJECT_NEW_OPENS),
            "创建超时结果未知：按 client_id 查询确认，绝不盲目重发",
        ),
        "reconcile_found_stop": Decision(
            ProtectionState.PROTECTED, False, (Action.ADOPT_EXISTING, Action.ALLOW_NEW_OPENS),
            "对账发现交易所已接受该止损：认领为受保护",
        ),
        "reconcile_no_stop": Decision(
            ProtectionState.PROTECTION_MISSING, True,
            (Action.RESUBMIT_STOP, Action.REJECT_NEW_OPENS),
            "对账确认无止损：重挂，期间拒开新仓",
        ),
        "stop_rejected": Decision(
            ProtectionState.PROTECTION_MISSING, True,
            (Action.EMERGENCY_REDUCE, Action.REJECT_NEW_OPENS),
            "止损被拒：有仓无保护，紧急减仓 + 拒开新仓",
        ),
        "position_qty_changed_stop_stale": Decision(
            ProtectionState.PROTECTION_MISSING, True,
            (Action.RESUBMIT_STOP, Action.REJECT_NEW_OPENS),
            "部分成交/加减仓致止损数量不符：改止损数量，期间视为未保护",
        ),
        "sync_leg_reject": Decision(
            ProtectionState.PROTECTION_MISSING, True,
            (Action.EMERGENCY_REDUCE, Action.REJECT_NEW_OPENS),
            "篮子某腿止损/退出被拒：整篮紧急平仓（不留孤儿腿）",
        ),
        "network_disconnect": Decision(
            ProtectionState.UNKNOWN, True,
            (Action.QUERY_RECONCILE, Action.REJECT_NEW_OPENS),
            "网络断开：状态未知，重连后对账，期间拒开新仓",
        ),
        "process_crash_restart": Decision(
            ProtectionState.UNKNOWN, True,
            (Action.QUERY_RECONCILE, Action.REJECT_NEW_OPENS),
            "进程崩溃重启：从状态盘 + client_id 查询认领，未认领前拒开新仓",
        ),
        "restart_reclaim_found": Decision(
            ProtectionState.PROTECTED, False, (Action.ADOPT_EXISTING, Action.ALLOW_NEW_OPENS),
            "重启按 client_id 认领到止损：受保护",
        ),
        "restart_reclaim_missing": Decision(
            ProtectionState.PROTECTION_MISSING, True,
            (Action.RESUBMIT_STOP, Action.REJECT_NEW_OPENS),
            "重启未认领到止损：重挂，期间拒开新仓",
        ),
        "orphan_algo_detected": Decision(
            ProtectionState.NO_POSITION, False,
            (Action.CANCEL_ORPHAN, Action.ALLOW_NEW_OPENS),
            "有算法单但无对应仓位：撤销孤儿单",
        ),
        "quantization_mismatch": Decision(
            ProtectionState.PROTECTION_MISSING, True,
            (Action.HALT, Action.REJECT_NEW_OPENS),
            "计划张数/价与交易所量化不符：停机不下单，等人工，拒开新仓",
        ),
        "emergency_flatten_done": Decision(
            ProtectionState.FLATTENED, False, (Action.NONE,),
            "已紧急平仓",
        ),
    }
    if event not in table:
        # 未知事件保守 fail-closed
        return Decision(
            ProtectionState.UNKNOWN, True,
            (Action.QUERY_RECONCILE, Action.REJECT_NEW_OPENS),
            f"未知事件 {event}：保守 fail-closed",
        )
    return table[event]


# 需要紧急减仓/平仓的事件（有仓无保护且需主动降险）
def requires_emergency_reduce(event: str) -> bool:
    return step(event).has_action(Action.EMERGENCY_REDUCE)


def assert_protection_invariant(decision: Decision, *, has_open_position: bool) -> None:
    """铁律不变式检查：有仓且非 PROTECTED -> 必须 fail_closed 且 REJECT_NEW_OPENS。

    供 runner/测试在每次状态转移后调用，防止任何路径悄悄放行未受保护的开仓。
    """
    if not has_open_position:
        return
    if decision.state == ProtectionState.PROTECTED:
        return
    if not decision.fail_closed or not decision.has_action(Action.REJECT_NEW_OPENS):
        raise AssertionError(
            f"保护不变式被破坏：有仓且状态={decision.state} 却未 fail-closed/未拒开新仓 "
            f"({decision.reason})"
        )
