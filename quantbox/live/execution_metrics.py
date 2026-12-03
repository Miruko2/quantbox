"""Execution-quality samples and summaries for OKX Demo orders."""

from __future__ import annotations

import json
import math
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ExecutionMetricsRecorder:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def record(self, **sample: Any) -> None:
        row = {"ts": datetime.now(timezone.utc).isoformat(), **sample}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _percentile(values: list[float], q: float) -> float | None:
    clean = sorted(v for v in values if math.isfinite(v))
    if not clean:
        return None
    if len(clean) == 1:
        return clean[0]
    rank = (len(clean) - 1) * q
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return clean[lo]
    return clean[lo] + (clean[hi] - clean[lo]) * (rank - lo)


def summarize_execution_metrics(path: str | Path, limit: int = 500) -> dict[str, Any]:
    p = Path(path)
    rows: list[dict[str, Any]] = []
    if p.exists():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    filled = [row for row in rows if row.get("outcome") == "filled"]
    result: dict[str, Any] = {
        "samples": len(rows),
        "filled": len(filled),
        "errors": sum(1 for row in rows if str(row.get("outcome", "")).endswith("error")),
    }
    for key in (
        "signal_to_submit_ms",
        "submit_to_ack_ms",
        "ack_to_fill_ms",
        "total_ms",
        "slippage_bps",
    ):
        values = [float(row[key]) for row in filled if isinstance(row.get(key), (int, float))]
        result[key] = {
            "p50": _percentile(values, 0.50),
            "p95": _percentile(values, 0.95),
            "max": max(values) if values else None,
        }
    return result
