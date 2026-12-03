# -*- coding: utf-8 -*-
"""执行包装标准 v1（程序层冻结）：杠杆 / 止损档 / 持有期归谁决定。

## 问题

M1、M2、M3 三份预注册各自声明"不加执行止损"，而门 3 的设计前提恰好相反——
`v2_survival_gates` 的模块 docstring 一直写着「未声明 stop_fraction 的裸奔规格
会被…一起淘汰」。于是三次 look 在注册那一刻，生存门的结局就已经由算术决定了
（见 `prereg_feasibility.wrapper_gate_arithmetic`）。

根因不是某一次判断失误，而是**自由度放错了层级**：杠杆、止损档、持有期是
「执行包装」，属于整个研究程序的一次性选择；而每个机制自己声明一遍，就等于把
一个程序级参数变成了逐机制可调的旋钮。它既没有多重检验校正管着（不进
`trial_id` 的数值形状比较里也曾漏过，见 `_REVIVAL_SHAPE_EXCLUDED` 的两次修补），
又能决定生存门的成败。

## 标准 v1

| 项 | 冻结值 | 谁能改 |
|---|---|---|
| 杠杆 | 5x | 程序层，改动开新版本 |
| 止损档 | **必须显式声明**，5x 下须为 0.5 | 程序层 |
| 止损档取值域 | 0.5 / 1.0（结构档，不可网格搜索） | 沿用门 3 既有冻结 |

「必须显式声明」这条比「值等于 0.5」更重要：省略 = 裸奔 = 1.0，而省略与写 1.0
在字符层面看不出区别，`is_forbidden_revival` 就为这件事补过两次漏。

## 为什么止损是硬要求（依据换过一次，这里记清楚）

最初的依据是门 3 的 MAE：裸奔 5x 下 stop_dist = liq_dist = 0.196 > 容忍值 0.10，
算术上注定判死。但 v2.28 已把 MAE 降为纯披露（`v2_survival_gates` 的「MAE 降级」），
所以那条依据失效了。

现在的依据是**放大冲击门**——它仍在判死，而且在真实语料上确实咬人：M1 裸奔 5x
被它判出 151 笔死亡事件。机制是 `_basket_shock_verdict` / `amplified_shock_test`
里的止损承接语义：盘内插针在止损在位时按止损价成交（损失有界），裸奔时同一根
插针直接走到强平。真实语料里逐币最差插针是 0.15~0.95，乘 k=1.5~2 之后没有一个
裸奔仓位活得下来。

换句话说：止损不是为了让 MAE 好看，是因为在 5x 上裸奔本身活不过压力检验。

## 代价（必须说清，这不是让候选更好过）

5x 下 0.5 档止损 = 标的 9.8% 就出场。打在 24 小时山寨币持仓上会**经常**触发，
会实质改变收益分布，而且很可能对"急动之后反转"这类机制特别不利——进场前提就是
刚发生过剧烈波动，后面继续抖的概率不低。所以这不是放水，是换了一个不同的、
但自洽的策略族在测。正因为它不中性，才必须在程序层做一次并留痕，而不是每个
机制自己决定。

## 适用边界

- **只对新注册生效。** M1/M2/M3 的猎场在 `candidate_spec_v2` 里被明令禁止声明
  止损（"adding one after approval would change the hypothesis"），它们的规格已
  冻结、判决已登记，不得回溯适用；那三个猎场也已收官。
- 本模块**不改规格闸**。历史批次里大量已判死的规格是裸奔的，改规格闸会让那些
  制品无法复算，而可复算性比标准的追溯覆盖更重要。
- 强制点在**注册前**（`prereg_feasibility`，零 N），披露点在层②审计制品
  （`wrapper_standard_compliance`）。前者拦住新的错误注册，后者让任何一份正式
  结果都能被看出它是否合标。
"""
from __future__ import annotations

from typing import Any

from quantbox.research.candidate_spec_v2 import spec_uses_validation_channel

WRAPPER_STANDARD_VERSION = "v1"
# 冻结值。改动须开新版本（把新版本号写进来并保留旧值的说明），不得原地改数字。
STANDARD_LEVERAGE = 5.0
STANDARD_STOP_FRACTION = 0.5
ALLOWED_STOP_TIERS = (0.5, 1.0)   # 与 apply_stop_execution 的结构档一致

# 这三个猎场的预注册**禁止**声明止损，标准不回溯适用（见模块 docstring）。
GRANDFATHERED_HUNTING_GROUNDS = frozenset({
    "oi_deleveraging_reversal",        # M1
    "oi_taker_flow_continuation",      # M2
    "large_trader_tilt_sectional",     # M3
})


def wrapper_standard_compliance(spec: dict[str, Any]) -> dict[str, Any]:
    """规格的执行包装是否合标准 v1。只读、不抛、不改 spec。

    返回 `compliant`（bool）+ `violations`（人读得懂的原因）+ 被判定的生效值。
    `grandfathered=True` 时 `compliant` 记 True 并说明理由——历史猎场不是"通过
    了标准"，是"标准不适用"，两者在制品里必须区分得开。
    """
    entry = spec.get("entry_rule") or {}
    ground = spec.get("hunting_ground")
    declared = entry.get("stop_fraction")
    leverage = entry.get("leverage")
    effective_leverage = (
        float(leverage) if isinstance(leverage, (int, float))
        and not isinstance(leverage, bool) else STANDARD_LEVERAGE
    )

    if ground in GRANDFATHERED_HUNTING_GROUNDS:
        return {
            "standard_version": WRAPPER_STANDARD_VERSION,
            "hunting_ground": ground,
            "grandfathered": True,
            "compliant": True,
            "stop_fraction_declared": declared,
            "effective_leverage": effective_leverage,
            "violations": [],
            "reason": (
                "preregistered before wrapper standard v1 and its spec gate forbids "
                "declaring a stop; the standard does not apply retroactively"
            ),
        }

    if spec_uses_validation_channel(spec):
        return _standard_v2_compliance(spec, ground, declared, leverage)

    violations: list[str] = []
    if declared is None:
        violations.append(
            "WRAPPER_STOP_NOT_DECLARED(omitted stop_fraction means naked; "
            "declare it explicitly)"
        )
    elif float(declared) not in ALLOWED_STOP_TIERS:
        violations.append(
            f"WRAPPER_STOP_OUTSIDE_TIERS({declared} not in {list(ALLOWED_STOP_TIERS)})"
        )
    elif float(declared) != STANDARD_STOP_FRACTION:
        violations.append(
            f"WRAPPER_STOP_NOT_STANDARD({declared}!={STANDARD_STOP_FRACTION} under "
            f"standard {WRAPPER_STANDARD_VERSION})"
        )
    if effective_leverage != STANDARD_LEVERAGE:
        violations.append(
            f"WRAPPER_LEVERAGE_NOT_STANDARD({effective_leverage}!={STANDARD_LEVERAGE})"
        )

    return {
        "standard_version": WRAPPER_STANDARD_VERSION,
        "hunting_ground": ground,
        "grandfathered": False,
        "compliant": not violations,
        "stop_fraction_declared": declared,
        "effective_leverage": effective_leverage,
        "violations": violations,
        "reason": None if not violations else (
            "execution wrapper is a program-level choice; per-mechanism deviation "
            "is what let M1/M2/M3 each register a wrapper that frozen-gate "
            "arithmetic had already doomed"
        ),
    }


# ----------------------------------------------------------------------------
# Standard v2 (2026-09-28, user decision; only for specs that declare
# significance_policy=validation_channel_v1)
# ----------------------------------------------------------------------------
#
# Evidence: the gate-suite power calibration (`power_calibration_leverage.json`,
# N=87/T=430/q=0.7/stop=0.5) put amplified-shock deaths at 26.5 (5x) vs 0.375 (3x)
# vs 0 (2x) with gates 1/2/7 unchanged, because gross, funding and cost all scale
# with leverage while the liquidation distance does not.  v2 therefore lets a new
# candidate choose 2x, 3x or 5x -- **declared, never defaulted** (an omitted value
# would silently mean 5x, the same trap as an omitted stop) -- and keeps the v1
# stop rule.  Historical specs never declare the policy, so v1 still applies to
# them and every past verdict is untouched.
WRAPPER_STANDARD_V2_VERSION = "v2"
V2_ALLOWED_LEVERAGE = (2.0, 3.0, 5.0)


def _standard_v2_compliance(
    spec: dict[str, Any],
    ground: Any,
    declared_stop: Any,
    leverage: Any,
) -> dict[str, Any]:
    violations: list[str] = []
    numeric_leverage = (
        isinstance(leverage, (int, float)) and not isinstance(leverage, bool)
    )
    if not numeric_leverage:
        violations.append(
            "WRAPPER_LEVERAGE_NOT_DECLARED(standard v2 requires an explicit "
            f"entry_rule.leverage in {list(V2_ALLOWED_LEVERAGE)})"
        )
    elif float(leverage) not in V2_ALLOWED_LEVERAGE:
        violations.append(
            f"WRAPPER_LEVERAGE_OUTSIDE_V2_TIERS({leverage} not in {list(V2_ALLOWED_LEVERAGE)})"
        )
    if declared_stop is None:
        violations.append(
            "WRAPPER_STOP_NOT_DECLARED(omitted stop_fraction means naked; "
            "declare it explicitly)"
        )
    elif float(declared_stop) not in ALLOWED_STOP_TIERS:
        violations.append(
            f"WRAPPER_STOP_OUTSIDE_TIERS({declared_stop} not in {list(ALLOWED_STOP_TIERS)})"
        )
    elif float(declared_stop) != STANDARD_STOP_FRACTION:
        violations.append(
            f"WRAPPER_STOP_NOT_STANDARD({declared_stop}!={STANDARD_STOP_FRACTION} under "
            f"standard {WRAPPER_STANDARD_V2_VERSION})"
        )
    return {
        "standard_version": WRAPPER_STANDARD_V2_VERSION,
        "hunting_ground": ground,
        "grandfathered": False,
        "compliant": not violations,
        "stop_fraction_declared": declared_stop,
        "effective_leverage": float(leverage) if numeric_leverage else None,
        "violations": violations,
        "reason": None if not violations else (
            "standard v2 (validation channel) allows 2x/3x/5x only when declared, "
            "and keeps the v1 stop rule"
        ),
    }
