"""Pre-registered 8-week cross-sectional reversal research runner.

Family: crossasset-8w-reversal-basket-v1 (look_004).

The module intentionally supports only the pre-registered research-OOS stage.
Validation, holdout and post-gap forward data are rejected at the CLI boundary.
Every historical run must first pass immutable protocol/run-manifest bindings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from quantbox.paths import DATA_DIR
from quantbox.research.harness import data_fingerprint
from quantbox.research.sectional_basket import (
    _risk_weights,
    backtest_sectional_basket,
)
from quantbox.research.sectional_momentum import load_daily_ohlcv

# 内容寻址哈希：唯一实现在 quantbox/core/hashing.py。此处保留私有别名以免
# 改动调用点与测试导入；不要在本文件重新实现，副本漂移会让跨模块交叉校验失效。
from quantbox.core.hashing import (
    sha256_file as _sha256_file,
)


FAMILY_ID = "crossasset-8w-reversal-basket-v1"
LOOK_ID = "look_004"
SUPPORTED_STAGE = "research-oos"
REPO_ROOT = Path(__file__).resolve().parents[2]


FULLY_AUDITED_SYMBOLS = (
    "AAVE/USDT", "ADA/USDT", "ARB/USDT", "AVAX/USDT", "BCH/USDT", "BNB/USDT",
    "BTC/USDT", "DOGE/USDT", "ETH/USDT", "FIL/USDT", "HMSTR/USDT", "HYPE/USDT",
    "KAITO/USDT", "LINK/USDT", "NEAR/USDT", "PARTI/USDT", "PEPE/USDT", "SOL/USDT",
    "SUI/USDT", "UNI/USDT", "VIRTUAL/USDT", "WLD/USDT", "XLM/USDT", "XRP/USDT",
)


class ProtocolBindingError(RuntimeError):
    """Raised when a run cannot prove its pre-registered input bindings."""


@dataclass(frozen=True)
class ReversalConfig:
    formation_days: int = 56
    skip_recent_days: int = 7
    holding_days: int = 7
    quantile: float = 0.20
    min_per_side: int = 3
    vol_lookback: int = 20
    signal_weekday: int = 6  # Sunday; Monday open entry on UTC daily bars.
def _resolve_repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _naive_utc(value: str | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def _git_commit_exists(commit: str) -> bool:
    if len(commit) != 40 or any(ch not in "0123456789abcdef" for ch in commit.lower()):
        return False
    proc = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


def _cost_snapshot_sha256(symbols: Iterable[str], *, root: Path) -> tuple[str, int]:
    rows: list[str] = []
    for symbol in sorted(symbols):
        inst_id = symbol.replace("/", "-") + "-SWAP"
        path = root / "crypto_perp" / "okx" / inst_id / "costs.json"
        if not path.is_file():
            raise ProtocolBindingError(f"missing cost file: {path}")
        rows.append(f"{inst_id} {_sha256_file(path)}")
    payload = "\n".join(rows).encode("utf-8")
    return hashlib.sha256(payload).hexdigest(), len(rows)


def load_pit_eligibility(snapshot_path: Path, *, allowed_symbols: Iterable[str]) -> tuple[dict, dict]:
    payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if payload.get("rule_version") != "u3c2_v1_full_dimension_pit":
        raise ProtocolBindingError("unexpected universe rule_version")
    if payload.get("survivorship_limited") is not True:
        raise ProtocolBindingError("snapshot must retain survivorship_limited=true")
    allowed = set(allowed_symbols)
    eligible_by_date: dict[str, set[str]] = {}
    for date_key, row in payload.get("per_date", {}).items():
        eligible_by_date[date_key] = {
            item["symbol"] for item in row.get("eligible", [])
            if item.get("symbol") in allowed
        }
    if not eligible_by_date:
        raise ProtocolBindingError("universe snapshot contains no dates")
    return eligible_by_date, payload


def verify_run_manifest(manifest_path: Path, *, data_root: Path = DATA_DIR) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("family_id") != FAMILY_ID or manifest.get("look_id") != LOOK_ID:
        raise ProtocolBindingError("manifest family/look mismatch")
    if manifest.get("stage") != SUPPORTED_STAGE:
        raise ProtocolBindingError("only research-oos is supported")

    protocol_path = _resolve_repo_path(manifest["protocol_path"])
    snapshot_path = _resolve_repo_path(manifest["universe_snapshot_path"])
    runner_path = _resolve_repo_path(manifest["runner_path"])
    expected = manifest["hashes"]
    actual = {
        "protocol_sha256": _sha256_file(protocol_path),
        "universe_snapshot_sha256": _sha256_file(snapshot_path),
        "runner_sha256": _sha256_file(runner_path),
    }
    for key, value in actual.items():
        if value != expected.get(key):
            raise ProtocolBindingError(f"{key} mismatch: {value} != {expected.get(key)}")

    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("family_id") != FAMILY_ID or protocol.get("look_id") != LOOK_ID:
        raise ProtocolBindingError("protocol identity mismatch")
    if protocol["data_and_universe_binding"]["data_fingerprint"] != expected.get("data_fingerprint"):
        raise ProtocolBindingError("manifest/protocol data fingerprint mismatch")
    if protocol["data_and_universe_binding"]["cost_snapshot_sha256"] != expected.get("cost_snapshot_sha256"):
        raise ProtocolBindingError("manifest/protocol cost snapshot mismatch")

    current_fp = data_fingerprint(
        "crypto_strategy", {"kind": "crypto_strategy", "timeframe": "1h"}, root=data_root
    )
    if current_fp.get("data_hash") != expected.get("data_fingerprint"):
        raise ProtocolBindingError(
            f"data fingerprint drift: {current_fp.get('data_hash')} != {expected.get('data_fingerprint')}"
        )

    cost_hash, n_cost_files = _cost_snapshot_sha256(FULLY_AUDITED_SYMBOLS, root=data_root)
    if cost_hash != expected.get("cost_snapshot_sha256"):
        raise ProtocolBindingError(f"cost snapshot drift: {cost_hash}")
    if n_cost_files != int(manifest.get("cost_files_count", -1)):
        raise ProtocolBindingError("cost file count mismatch")

    for field in ("protocol_commit", "implementation_commit"):
        if not _git_commit_exists(str(manifest.get(field, ""))):
            raise ProtocolBindingError(f"missing/invalid {field}")

    _, snapshot = load_pit_eligibility(snapshot_path, allowed_symbols=FULLY_AUDITED_SYMBOLS)
    if snapshot.get("data_fingerprint", {}).get("data_hash") != expected.get("data_fingerprint"):
        raise ProtocolBindingError("snapshot/data fingerprint mismatch")
    if snapshot.get("symbols_source_hash") != manifest.get("symbols_source_hash"):
        raise ProtocolBindingError("symbols_source_hash mismatch")

    return {
        "manifest": manifest,
        "protocol": protocol,
        "protocol_path": protocol_path,
        "snapshot_path": snapshot_path,
        "runner_path": runner_path,
        "current_data_fingerprint": current_fp,
        "manifest_sha256": _sha256_file(manifest_path),
    }


def long_horizon_reversal_signals(
    daily: pd.DataFrame,
    eligible_by_date: dict[str, set[str]],
    *,
    config: ReversalConfig = ReversalConfig(),
) -> list[dict]:
    """Build deterministic weekly loser-long/winner-short PIT baskets."""
    close = daily["close"] if isinstance(daily.columns, pd.MultiIndex) else daily
    returns = close.pct_change(fill_method=None)
    volatility = returns.rolling(config.vol_lookback).std()
    rank_metric = close.shift(config.skip_recent_days).div(
        close.shift(config.formation_days + config.skip_recent_days)
    ) - 1.0

    signals: list[dict] = []
    dates = close.index
    min_index = max(config.formation_days + config.skip_recent_days, config.vol_lookback)
    for i in range(min_index, len(close) - config.holding_days - 1):
        signal_date = pd.Timestamp(dates[i])
        if signal_date.weekday() != config.signal_weekday:
            continue
        date_key = signal_date.isoformat()
        eligible = eligible_by_date.get(date_key, set())
        row = rank_metric.iloc[i]
        pairs = [
            (symbol, float(row[symbol]))
            for symbol in eligible
            if symbol in row.index and pd.notna(row[symbol]) and math.isfinite(float(row[symbol]))
        ]
        pairs.sort(key=lambda item: (item[1], item[0]))
        n_available = len(pairs)
        n_side = max(config.min_per_side, math.floor(n_available * config.quantile))
        if n_available < 2 * n_side:
            continue

        long_symbols = [symbol for symbol, _ in pairs[:n_side]]
        short_symbols = [symbol for symbol, _ in pairs[-n_side:]]
        vol_row = volatility.iloc[i]
        long_weights = _risk_weights(vol_row, long_symbols)
        short_weights = _risk_weights(vol_row, short_symbols)
        entry_idx = i + 1
        exit_idx = i + 1 + config.holding_days
        signals.append({
            "signal_idx": i,
            "entry_idx": entry_idx,
            "exit_idx": exit_idx,
            "signal_date": signal_date,
            "entry_date": pd.Timestamp(dates[entry_idx]),
            "exit_date": pd.Timestamp(dates[exit_idx]),
            "long_symbols": long_symbols,
            "short_symbols": short_symbols,
            "long_weights": long_weights,
            "short_weights": short_weights,
            "n_eligible": n_available,
            "n_per_side": n_side,
            "formation_return": {symbol: value for symbol, value in pairs},
        })
    return signals


def _signals_in_window(signals: list[dict], start: pd.Timestamp, end: pd.Timestamp) -> list[dict]:
    return [
        signal for signal in signals
        if pd.Timestamp(signal["entry_date"]) >= start and pd.Timestamp(signal["exit_date"]) <= end
    ]


def _run_window(
    daily: pd.DataFrame,
    funding_by_symbol: dict,
    gaps_by_symbol: dict,
    costs_by_symbol: dict,
    signals: list[dict],
    *,
    cost_tier: str,
) -> dict:
    return backtest_sectional_basket(
        daily,
        funding_by_symbol,
        gaps_by_symbol,
        costs_by_symbol,
        signals,
        leverage=5,
        cost_tier=cost_tier,
        size_frac=0.10,
    )


def _multiwindow(
    daily: pd.DataFrame,
    funding_by_symbol: dict,
    gaps_by_symbol: dict,
    costs_by_symbol: dict,
    signals: list[dict],
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict:
    boundaries = pd.date_range(start=start, end=end + pd.Timedelta(seconds=1), periods=7)
    windows: list[dict] = []
    for idx in range(6):
        window_start = _naive_utc(boundaries[idx])
        window_end = _naive_utc(boundaries[idx + 1] - pd.Timedelta(seconds=1))
        window_signals = _signals_in_window(signals, window_start, window_end)
        result = _run_window(
            daily, funding_by_symbol, gaps_by_symbol, costs_by_symbol, window_signals,
            cost_tier="2x",
        )
        n_baskets = int(result.get("n_accepted_baskets", 0))
        windows.append({
            "window": idx + 1,
            "start": window_start.isoformat(),
            "end": window_end.isoformat(),
            "n_generated_baskets": len(window_signals),
            "n_independent_baskets": n_baskets,
            "n_legs": int(result.get("n_legs", 0)),
            "scaled_return": result["portfolio"].get("scaled_total_return_compounded"),
            "scaled_sharpe": result["portfolio"].get("scaled_sharpe"),
            "max_drawdown": result["portfolio"].get("max_drawdown"),
            "n_liquidation_events": int(result.get("n_liquidation_events", 0)),
            "status": "ok" if n_baskets >= 10 else "insufficient_independent_baskets",
        })

    ok = [window for window in windows if window["status"] == "ok"]
    positive_return = sum(float(window.get("scaled_return") or 0.0) > 0 for window in ok)
    positive_sharpe = sum(float(window.get("scaled_sharpe") or 0.0) > 0 for window in ok)
    median_return = float(pd.Series([window["scaled_return"] for window in ok]).median()) if ok else None
    liquidations = sum(window["n_liquidation_events"] for window in windows)
    passed = bool(
        len(ok) == 6
        and positive_return >= 4
        and positive_sharpe >= 4
        and median_return is not None
        and median_return > 0
        and liquidations == 0
    )
    return {
        "n_windows": 6,
        "n_windows_ok": len(ok),
        "n_positive_return": positive_return,
        "n_positive_sharpe": positive_sharpe,
        "median_scaled_return": median_return,
        "n_liquidation_events": liquidations,
        "passed": passed,
        "windows": windows,
    }


def evaluate_research_oos(bindings: dict, *, data_root: Path = DATA_DIR) -> dict:
    protocol = bindings["protocol"]
    split = protocol["frozen_time_splits"]["research_oos"]
    split_start = _naive_utc(split["start"])
    split_end = _naive_utc(split["end"])
    eligible_by_date, _ = load_pit_eligibility(
        bindings["snapshot_path"], allowed_symbols=FULLY_AUDITED_SYMBOLS
    )

    daily, funding_by_symbol, gaps_by_symbol, costs_by_symbol = load_daily_ohlcv(
        FULLY_AUDITED_SYMBOLS, root=data_root
    )
    signals_all = long_horizon_reversal_signals(daily, eligible_by_date)
    signals = _signals_in_window(signals_all, split_start, split_end)

    results = {
        cost_tier: _run_window(
            daily, funding_by_symbol, gaps_by_symbol, costs_by_symbol, signals,
            cost_tier=cost_tier,
        )
        for cost_tier in ("1x", "2x", "3x")
    }
    primary = results["2x"]
    multiwindow = _multiwindow(
        daily, funding_by_symbol, gaps_by_symbol, costs_by_symbol, signals,
        start=split_start, end=split_end,
    )

    n_baskets = int(primary.get("n_accepted_baskets", 0))
    metrics = primary["portfolio"]
    hard_gates = {
        "independent_baskets_gte_60": n_baskets >= 60,
        "scaled_return_positive": float(metrics.get("scaled_total_return_compounded") or 0.0) > 0,
        "daily_sharpe_positive": float(metrics.get("scaled_sharpe") or 0.0) > 0,
        "max_drawdown_lte_25pct": float(metrics.get("max_drawdown") or 0.0) <= 0.25,
        "zero_liquidation_events": int(primary.get("n_liquidation_events", 0)) == 0,
        "multiwindow_passed": bool(multiwindow["passed"]),
    }
    if int(primary.get("n_liquidation_events", 0)) > 0:
        verdict = "REJECT_LIQUIDATION"
    elif all(hard_gates.values()):
        verdict = "NEEDS_VALIDATION_USER_CONFIRMATION"
    else:
        verdict = "REJECT_FAMILY"

    return {
        "family_id": FAMILY_ID,
        "look_id": LOOK_ID,
        "stage": SUPPORTED_STAGE,
        "binding": {
            "manifest_sha256": bindings["manifest_sha256"],
            "protocol_sha256": bindings["manifest"]["hashes"]["protocol_sha256"],
            "protocol_commit": bindings["manifest"]["protocol_commit"],
            "implementation_commit": bindings["manifest"]["implementation_commit"],
            "runner_sha256": bindings["manifest"]["hashes"]["runner_sha256"],
            "data_fingerprint": bindings["manifest"]["hashes"]["data_fingerprint"],
            "universe_snapshot_sha256": bindings["manifest"]["hashes"]["universe_snapshot_sha256"],
            "cost_snapshot_sha256": bindings["manifest"]["hashes"]["cost_snapshot_sha256"],
        },
        "split": {"start": split_start.isoformat(), "end": split_end.isoformat()},
        "signal_config": ReversalConfig().__dict__,
        "symbols": list(FULLY_AUDITED_SYMBOLS),
        "n_generated_baskets": len(signals),
        "n_independent_baskets": n_baskets,
        "n_legs": int(primary.get("n_legs", 0)),
        "results_5x": results,
        "multiwindow_5x_2x": multiwindow,
        "hard_gates": hard_gates,
        "validation_consumed": False,
        "holdout_consumed": False,
        "verdict": verdict,
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-registered 8-week reversal research runner")
    parser.add_argument("--stage", required=True, choices=[SUPPORTED_STAGE])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)

    manifest_path = _resolve_repo_path(args.manifest)
    try:
        bindings = verify_run_manifest(manifest_path)
        if args.verify_only:
            print(json.dumps({
                "passed": True,
                "family_id": FAMILY_ID,
                "stage": SUPPORTED_STAGE,
                "manifest_sha256": bindings["manifest_sha256"],
                "data_fingerprint": bindings["current_data_fingerprint"]["data_hash"],
            }, ensure_ascii=False, indent=2))
            return 0
        if not args.output:
            raise ProtocolBindingError("--output is required for a historical run")
        report = evaluate_research_oos(bindings)
        output_path = _resolve_repo_path(args.output)
        _write_json(output_path, report)
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        return 0 if report["verdict"] == "NEEDS_VALIDATION_USER_CONFIRMATION" else 3
    except (KeyError, OSError, ValueError, ProtocolBindingError) as exc:
        blocked = {
            "family_id": FAMILY_ID,
            "look_id": LOOK_ID,
            "stage": args.stage,
            "verdict": "BLOCKED_PROTOCOL",
            "reason": str(exc),
            "validation_consumed": False,
            "holdout_consumed": False,
        }
        if args.output:
            _write_json(_resolve_repo_path(args.output), blocked)
        print(json.dumps(blocked, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
