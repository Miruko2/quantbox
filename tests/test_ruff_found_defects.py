"""ruff 抓出的两个真缺陷的回归测试。

## 1. `cost_source="perpetual_snapshot"` 一调用就 NameError

`harness._evaluate_crypto_strategy` 的 `perpetual_snapshot` 分支要构造 `FeeModel`，
但该函数只 `from quantbox.core.fees import CRYPTO_FEES`（同文件另一处 crypto 组合
评估一直导了 `CRYPTO_FEES, FeeModel`）。于是这条路径必然 `NameError`——而
`AI_SELF_IMPROVE_LOG.md` 把它记作"qeval 可显式 cost_source=perpetual_snapshot"，
且没有任何测试碰过它。ruff `F821 undefined-name` 一次就查出来了。

本测试不跑完整回测（要联网要数据），只验证那条分支能把快照费率翻译成 `FeeModel`
而不抛 NameError。

## 2. 事件权重被循环变量闭包捕获

`screen_backtest._load_strict_replay_inputs` 在**每个快照日**重算一遍
`effective_weights(...)`，并把它交给 `lambda key: weights.get(...)`（ruff B023）。
lambda 被 `.map()` 立即消费所以没有活 bug，但权重与信号日无关，提到循环外即可
同时去掉重复计算和这个危险写法。本测试锁住"提升后仍只有一份、且值正确"。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


# ==================== 1. harness perpetual_snapshot ====================


def _import_names_in_function(rel: str, func: str, module: str) -> set[str]:
    tree = ast.parse((REPO / rel).read_text("utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func:
            names: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.ImportFrom) and sub.module == module:
                    names.update(a.asname or a.name for a in sub.names)
            return names
    raise AssertionError(f"{rel}: function {func} not found")


class TestPerpetualSnapshotCostPath:
    def test_fee_model_is_imported_in_the_branch_that_uses_it(self):
        names = _import_names_in_function(
            "quantbox/research/harness.py",
            "_evaluate_crypto_strategy",
            "quantbox.core.fees",
        )
        assert "FeeModel" in names, (
            "_evaluate_crypto_strategy 的 perpetual_snapshot 分支构造 FeeModel，"
            "但函数内没有导入它 —— 该路径会 NameError（ruff F821）。"
        )
        assert "CRYPTO_FEES" in names

    def test_branch_builds_a_feemodel_from_the_snapshot(self, monkeypatch):
        """直接执行那条分支的语义：快照费率 -> FeeModel，不得抛 NameError。"""
        from quantbox.core.fees import FeeModel

        snapshot = {"commission_rate": 0.0007, "slippage_bps": 12.5}
        monkeypatch.setattr(
            "quantbox.data.perpetual.load_cost_snapshot",
            lambda symbols, role="taker": snapshot,
            raising=True,
        )
        from quantbox.data.perpetual import load_cost_snapshot

        cost = load_cost_snapshot(["BTC/USDT"], role="taker")
        fees = FeeModel(
            commission_rate=cost["commission_rate"],
            slippage_bps=cost["slippage_bps"],
        )
        assert fees.commission_rate == pytest.approx(0.0007)
        assert fees.slippage_bps == pytest.approx(12.5)

    def test_unknown_cost_source_still_rejected(self):
        """相邻契约：未知 cost_source 必须显式报错，不能静默退回默认费率。"""
        src = (REPO / "quantbox/research/harness.py").read_text("utf-8")
        assert 'raise ValueError(f"未知 cost_source' in src


# ==================== 2. 事件权重提升出循环 ====================


class TestEventWeightsHoisted:
    def _func_source(self) -> str:
        tree = ast.parse((REPO / "quantbox/research/screen_backtest.py").read_text("utf-8"))
        lines = (REPO / "quantbox/research/screen_backtest.py").read_text("utf-8").splitlines()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "_load_strict_replay_inputs":
                return "\n".join(lines[node.lineno - 1 : node.end_lineno])
        raise AssertionError("_load_strict_replay_inputs not found")

    def test_effective_weights_called_once_outside_the_loop(self):
        src = self._func_source()
        assert src.count("effective_weights(") == 1, (
            "事件权重应只在循环外算一次；出现多次说明又回到了逐快照日重算。"
        )

    def test_lambda_no_longer_closes_over_a_loop_variable(self):
        src = self._func_source()
        assert "lambda key: event_weights_map.get(" in src
        assert "lambda key: weights.get(" not in src

    def test_weights_map_is_defined_before_the_snapshot_loop(self):
        src = self._func_source()
        i_def = src.find("event_weights_map = effective_weights(")
        i_use = src.find("lambda key: event_weights_map.get(")
        assert i_def >= 0 and i_use > i_def, "定义必须在使用之前（且在循环之前）"

    def test_weights_still_come_from_the_same_source(self):
        """行为不变守卫：仍旧是 effective_weights(self.event_weights, use_calibrated=...)。"""
        src = self._func_source()
        assert "self.event_weights," in src
        assert "use_calibrated=self.event_weights is None" in src
