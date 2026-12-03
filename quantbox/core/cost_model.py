"""从 frozen config 的 ``cost_model`` 块实例化 ``FeeModel``。

S3 校正: screen_backtest 历来硬编码 ``ASHARE_FEES``(slippage_bps=10), 而 frozen config
``ashare_observer_v1.json`` 声明 ``slippage_bps=5``。这两者口径不一致会让"榜单追踪"与
"回测"对同一信号给出不同的成本假设, 破坏前向追踪与回测的可比性。

本模块让 track_record / screen_backtest 在持有 frozen config 时, 优先从 ``cost_model``
块派生 ``FeeModel``, 保证追踪与回测用同一份成本。``ASHARE_FEES`` 常量保留作"无 config
时"的回退(研究/离线路径), 但不得用于生产观察或前向追踪的不可变 outcome。

口径约定(与 screen_backtest 内联公式一致):
- 佣金: 双边 ``commission_rate = commission_bps / 1e4``, 单笔最低 ``min_commission``(A股常见5元)
- 印花税: 仅卖出 ``stamp_tax_sell = stamp_duty_sell_bps / 1e4``
- 滑点: 买入抬价、卖出压价 ``slippage_bps``

frozen config 缺 ``min_commission`` 时补默认 5.0(与 ``ASHARE_FEES`` 对齐), 但生产
config 应显式声明该字段, 避免隐式默认。
"""
from __future__ import annotations

import math

from quantbox.core.fees import ASHARE_FEES, FeeModel

# frozen config 的 cost_model 块必填字段(与 ashare_observer_v1.json 对齐)。
# min_commission 不在此列: 历史上 frozen config 未声明它, 旧版回测用 ASHARE_FEES.min_commission=5.0。
# 这里允许缺省并补默认, 但解析结果会标注 ``min_commission_defaulted`` 以便 outcome 审计。
_REQUIRED_COST_FIELDS = ("commission_bps", "stamp_duty_sell_bps", "slippage_bps")

# config 声明的 fill_rule / eval_rule 当前仅作契约校验(screen_backtest 实际行为已对齐),
# 解析器不把行为写进 FeeModel(FeeModel 只描述成本, 不描述成交时点)。
_REQUIRED_RULE_FIELDS = ("fill_rule", "eval_rule")
_FILL_RULE = "next_trading_day_open"
_EVAL_RULE = "close"

# 与 ASHARE_FEES.min_commission 一致; 仅在 config 未显式声明时使用。
_DEFAULT_MIN_COMMISSION = 5.0


class CostModelError(ValueError):
    """frozen config 的 cost_model 块违反口径契约。"""


def fee_model_from_config(cost_model: object) -> FeeModel:
    """从 frozen config 的 ``cost_model`` 块派生 ``FeeModel``。

    参数 ``cost_model`` 必须是 dict, 至少含 ``commission_bps`` /
    ``stamp_duty_sell_bps`` / ``slippage_bps`` 三个数值字段(均 >= 0)。
    缺 ``min_commission`` 时补 ``_DEFAULT_MIN_COMMISSION``。

    fail-closed: 任一字段缺失、非数值、负值、NaN/Inf 均抛 ``CostModelError``,
    不得静默用零或 ASHARE_FEES 兜底(那会让 outcome 的成本假设不可审计)。
    """
    if not isinstance(cost_model, dict):
        raise CostModelError("cost_model must be an object")
    missing = [f for f in _REQUIRED_COST_FIELDS if f not in cost_model]
    if missing:
        raise CostModelError(f"cost_model missing fields: {missing}")
    parsed: dict[str, float] = {}
    for f in _REQUIRED_COST_FIELDS:
        v = cost_model[f]
        # bool 是 int 的子类, 显式拒绝--config 里不该出现 true/false 当数值。
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise CostModelError(f"cost_model.{f} must be a number, got {type(v).__name__}")
        fv = float(v)
        if math.isnan(fv) or math.isinf(fv):
            raise CostModelError(f"cost_model.{f} is NaN/Inf")
        if fv < 0:
            raise CostModelError(f"cost_model.{f} must be >= 0, got {fv}")
        parsed[f] = fv
    min_commission = cost_model.get("min_commission", _DEFAULT_MIN_COMMISSION)
    if isinstance(min_commission, bool) or not isinstance(min_commission, (int, float)):
        raise CostModelError(
            f"cost_model.min_commission must be a number, got {type(min_commission).__name__}"
        )
    min_commission = float(min_commission)
    if math.isnan(min_commission) or math.isinf(min_commission) or min_commission < 0:
        raise CostModelError(f"cost_model.min_commission invalid: {min_commission}")
    return FeeModel(
        commission_rate=parsed["commission_bps"] / 10_000.0,
        min_commission=min_commission,
        stamp_tax_sell=parsed["stamp_duty_sell_bps"] / 10_000.0,
        slippage_bps=parsed["slippage_bps"],
    )


def validate_cost_rules(cost_model: object) -> None:
    """校验 ``fill_rule`` / ``eval_rule`` 与 screen_backtest 实际行为一致。

    track_record 的前向追踪必须复现 screen_backtest 的成交口径: 信号日收盘生成,
    次一交易日开盘成交, T+N 收盘估值。任何其它口径会让追踪与回测不可比。
    生产 config 声明别的口径时, 解析器 fail-closed 而非静默采用。
    """
    if not isinstance(cost_model, dict):
        raise CostModelError("cost_model must be an object")
    missing = [f for f in _REQUIRED_RULE_FIELDS if f not in cost_model]
    if missing:
        raise CostModelError(f"cost_model missing rule fields: {missing}")
    if cost_model["fill_rule"] != _FILL_RULE:
        raise CostModelError(
            f"cost_model.fill_rule must be {_FILL_RULE!r} (screen_backtest 口径), "
            f"got {cost_model['fill_rule']!r}"
        )
    if cost_model["eval_rule"] != _EVAL_RULE:
        raise CostModelError(
            f"cost_model.eval_rule must be {_EVAL_RULE!r} (screen_backtest 口径), "
            f"got {cost_model['eval_rule']!r}"
        )


def cost_model_audit(cost_model: object) -> dict:
    """返回 cost_model 的审计摘要(不含敏感信息, 可写入 outcome artifact)。

    用于在 outcome 里记录"本次追踪用了哪份成本假设", 便于复算与口径审计。
    """
    fees = fee_model_from_config(cost_model)
    min_defaulted = (
        isinstance(cost_model, dict) and "min_commission" not in cost_model
    )
    return {
        "commission_bps": round(fees.commission_rate * 10_000.0, 6),
        "stamp_duty_sell_bps": round(fees.stamp_tax_sell * 10_000.0, 6),
        "slippage_bps": fees.slippage_bps,
        "min_commission": fees.min_commission,
        "min_commission_defaulted": bool(min_defaulted),
        "fill_rule": cost_model.get("fill_rule") if isinstance(cost_model, dict) else None,
        "eval_rule": cost_model.get("eval_rule") if isinstance(cost_model, dict) else None,
    }


def ashare_fees_fallback() -> FeeModel:
    """无 frozen config 时(纯离线研究路径)的回退 FeeModel。

    生产观察/前向追踪不得使用本回退: 它与 frozen config 的 slippage_bps(5) 不一致
    (ASHARE_FEES.slippage_bps=10), 会破坏 outcome 与回测的可比性。
    """
    return ASHARE_FEES
