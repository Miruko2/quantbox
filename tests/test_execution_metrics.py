from __future__ import annotations

import json
import time
from datetime import datetime

import pytest

from quantbox.core.models import Order, OrderSide
from quantbox.live.execution_metrics import (
    ExecutionMetricsRecorder,
    summarize_execution_metrics,
)
from tests.test_okx_perp import FakeOkx, _broker


def test_metrics_summary_percentiles_and_broken_line(tmp_path):
    path = tmp_path / "metrics.jsonl"
    recorder = ExecutionMetricsRecorder(path)
    for value in (10.0, 20.0, 30.0):
        recorder.record(
            outcome="filled",
            signal_to_submit_ms=value,
            submit_to_ack_ms=value + 1,
            ack_to_fill_ms=value + 2,
            total_ms=value + 3,
            slippage_bps=value / 10,
        )
    with path.open("a", encoding="utf-8") as fh:
        fh.write("{broken\n")
        fh.write(json.dumps({"outcome": "submit_error"}) + "\n")
    summary = summarize_execution_metrics(path)
    assert summary["samples"] == 4
    assert summary["filled"] == 3
    assert summary["errors"] == 1
    assert summary["signal_to_submit_ms"]["p50"] == 20.0
    assert summary["signal_to_submit_ms"]["p95"] == pytest.approx(29.0)
    assert summary["total_ms"]["max"] == 33.0


def test_broker_records_filled_execution_and_slippage(tmp_path):
    ex = FakeOkx()
    path = tmp_path / "metrics.jsonl"
    broker = _broker(ex, execution_metrics_path=path)
    order = Order("BTC/USDT", OrderSide.BUY, 0.025, created_at=datetime.now())
    order._cl_ord_id = "qbmetricsfilled"
    order._signal_monotonic = time.perf_counter() - 0.001
    fill = broker.submit(order, 49900.0)
    assert fill is not None
    summary = summarize_execution_metrics(path)
    assert summary["samples"] == 1
    assert summary["filled"] == 1
    assert summary["total_ms"]["p50"] >= 1.0
    assert summary["slippage_bps"]["p50"] > 0


def test_broker_records_submit_error_without_changing_exception(tmp_path):
    ex = FakeOkx()
    path = tmp_path / "metrics.jsonl"
    broker = _broker(ex, execution_metrics_path=path)
    ex.create_order = lambda *args, **kwargs: (_ for _ in ()).throw(ConnectionError("down"))
    order = Order("BTC/USDT", OrderSide.BUY, 0.025, created_at=datetime.now())
    with pytest.raises(ConnectionError, match="down"):
        broker.submit(order, 50000.0)
    summary = summarize_execution_metrics(path)
    assert summary["samples"] == 1
    assert summary["errors"] == 1
    assert summary["filled"] == 0
