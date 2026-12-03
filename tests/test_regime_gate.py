"""P1-C regime 闸门单测: 锁定线上聪明钱榜在大盘 risk_off 时空仓观望的行为。

与回测 smart_regime 口径一致(已过 qeval holdout 确认)。这是实盘选股输出逻辑,
用测试锁死"只有 risk_off 才关闸、其余状态不误伤"。
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from quantbox.screener.ashare_screener import AShareScreener, ScreenResult


def test_gate_closes_on_risk_off():
    rows = [
        {"symbol": "600000", "suggested_pos": 8.0, "action": "买入", "action_note": "事件强"},
        {"symbol": "600001", "suggested_pos": 5.0, "action": "买入", "action_note": ""},
    ]
    state = AShareScreener.apply_regime_gate(rows, "risk_off")
    assert state == "closed"
    assert all(r["suggested_pos"] == 0.0 for r in rows)
    assert all(r["gate"] == "closed" for r in rows)
    assert all(r["action"] == "空仓观望" for r in rows)
    # 保留原因供参考(原 note 拼在闸门说明后)
    assert "闸门" in rows[0]["action_note"] and "事件强" in rows[0]["action_note"]


def test_gate_open_on_other_states():
    for st in ["risk_on", "neutral", "unknown", None]:
        rows = [{"symbol": "600000", "suggested_pos": 8.0, "action": "买入"}]
        state = AShareScreener.apply_regime_gate(rows, st)
        assert state == "open"
        assert rows[0]["suggested_pos"] == 8.0    # 未被归零
        assert "gate" not in rows[0]               # 未标注闸门


def test_screenresult_gate_in_dict_and_markdown():
    res = ScreenResult(
        date=datetime(2026, 7, 8), picks=pd.DataFrame(),
        universe_size=100, after_risk_filter=50,
        regime={"state": "risk_off", "advice": "只看不做", "close_vs_ma200": -0.05, "vol_pct": 0.6},
        regime_gate="closed",
    )
    d = res.to_dict()
    assert d["regime_gate"] == "closed"
    md = res.to_markdown()
    assert "闸门关闭" in md


def test_screenresult_default_gate_open():
    res = ScreenResult(date=datetime(2026, 7, 8), picks=pd.DataFrame(),
                       universe_size=10, after_risk_filter=5)
    assert res.to_dict()["regime_gate"] == "open"
