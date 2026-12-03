"""S3: cost_model 解析器 -- frozen config 的成本假设实例化为 FeeModel。

口径校正核心: screen_backtest 硬编码 ASHARE_FEES(slippage_bps=10), frozen config 声明
slippage_bps=5。track_record 前向追踪必须从 frozen config 派生 FeeModel, 否则追踪与
回测成本假设不可比。fail-closed: 缺字段/负值/NaN 不得静默兜底。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from quantbox.core.cost_model import (
    CostModelError,
    cost_model_audit,
    fee_model_from_config,
    validate_cost_rules,
)
from quantbox.core.fees import ASHARE_FEES

# 与 quantbox/production/configs/ashare_observer_v1.json 的 cost_model 对齐
V1_COST = {
    "commission_bps": 2.5,
    "stamp_duty_sell_bps": 5.0,
    "slippage_bps": 5.0,
    "fill_rule": "next_trading_day_open",
    "eval_rule": "close",
}


def test_v1_config_cost_model_parses_with_slippage_5():
    """关键: 从 frozen config 派生的 FeeModel.slippage_bps 必须是 5, 而非 ASHARE_FEES 的 10。"""
    fees = fee_model_from_config(V1_COST)
    assert fees.commission_rate == pytest.approx(0.00025)  # 2.5 bps -> 万2.5
    assert fees.stamp_tax_sell == pytest.approx(0.0005)   # 5 bps -> 0.05%
    assert fees.slippage_bps == 5.0
    assert fees.min_commission == 5.0  # config 缺 min_commission, 补默认 5.0
    # 与 ASHARE_FEES 的关键差异: 滑点
    assert fees.slippage_bps != ASHARE_FEES.slippage_bps


def test_min_commission_defaults_to_5_when_absent():
    fees = fee_model_from_config({k: v for k, v in V1_COST.items() if k != "min_commission"})
    assert fees.min_commission == 5.0


def test_explicit_min_commission_respected():
    fees = fee_model_from_config({**V1_COST, "min_commission": 1.0})
    assert fees.min_commission == 1.0


def test_missing_required_field_fails_closed():
    for field in ("commission_bps", "stamp_duty_sell_bps", "slippage_bps"):
        with pytest.raises(CostModelError, match="missing"):
            fee_model_from_config({k: v for k, v in V1_COST.items() if k != field})


def test_non_dict_rejected():
    with pytest.raises(CostModelError):
        fee_model_from_config("not a dict")  # type: ignore[arg-type]
    with pytest.raises(CostModelError):
        fee_model_from_config(None)  # type: ignore[arg-type]
    with pytest.raises(CostModelError):
        fee_model_from_config([1, 2, 3])  # type: ignore[arg-type]


def test_non_numeric_value_rejected():
    for bad in ("5.0", True, False, None, [5.0]):
        with pytest.raises(CostModelError, match="must be a number"):
            fee_model_from_config({**V1_COST, "slippage_bps": bad})


def test_bool_not_accepted_as_number():
    # bool 是 int 子类, 必须显式拒绝(防 config 写 true 当 1)
    with pytest.raises(CostModelError, match="must be a number"):
        fee_model_from_config({**V1_COST, "slippage_bps": True})


def test_negative_value_rejected():
    with pytest.raises(CostModelError, match=">= 0"):
        fee_model_from_config({**V1_COST, "slippage_bps": -1.0})
    with pytest.raises(CostModelError, match=">= 0"):
        fee_model_from_config({**V1_COST, "commission_bps": -2.5})


def test_nan_inf_rejected():
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(CostModelError, match="NaN/Inf"):
            fee_model_from_config({**V1_COST, "slippage_bps": bad})


def test_zero_slippage_is_legal():
    # 滑点为 0 是合法的(无成本口径研究), 不应 fail
    fees = fee_model_from_config({**V1_COST, "slippage_bps": 0.0})
    assert fees.slippage_bps == 0.0


def test_validate_cost_rules_accepts_screen_backtest_pact():
    validate_cost_rules(V1_COST)  # 不抛即通过


def test_validate_cost_rules_rejects_wrong_fill_rule():
    bad = {**V1_COST, "fill_rule": "same_day_close"}
    with pytest.raises(CostModelError, match="fill_rule"):
        validate_cost_rules(bad)


def test_validate_cost_rules_rejects_wrong_eval_rule():
    bad = {**V1_COST, "eval_rule": "open"}
    with pytest.raises(CostModelError, match="eval_rule"):
        validate_cost_rules(bad)


def test_validate_cost_rules_rejects_missing_rules():
    with pytest.raises(CostModelError, match="missing rule"):
        validate_cost_rules({"commission_bps": 2.5, "stamp_duty_sell_bps": 5.0, "slippage_bps": 5.0})


def test_cost_model_audit_records_provenance():
    """outcome 必须记录用了哪份成本假设, 含 min_commission 是否为默认补值。"""
    audit = cost_model_audit(V1_COST)
    assert audit["commission_bps"] == pytest.approx(2.5)
    assert audit["slippage_bps"] == 5.0
    assert audit["stamp_duty_sell_bps"] == pytest.approx(5.0)
    assert audit["min_commission"] == 5.0
    assert audit["min_commission_defaulted"] is True  # V1_COST 未声明 min_commission
    assert audit["fill_rule"] == "next_trading_day_open"
    assert audit["eval_rule"] == "close"


def test_cost_model_audit_marks_explicit_min_commission():
    audit = cost_model_audit({**V1_COST, "min_commission": 1.0})
    assert audit["min_commission_defaulted"] is False


def test_real_v1_config_cost_model_loads():
    """真实 frozen config 的 cost_model 必须可解析, 且 slippage_bps=5(非 ASHARE_FEES 的 10)。"""
    path = Path("quantbox/production/configs/ashare_observer_v1.json")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    fees = fee_model_from_config(cfg["cost_model"])
    assert fees.slippage_bps == 5.0
    assert fees.commission_rate == pytest.approx(0.00025)
    validate_cost_rules(cfg["cost_model"])
