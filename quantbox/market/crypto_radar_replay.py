"""Historical replay of the frozen crypto radar v1 config on past OHLCV data.

Purpose: accelerate forward-sample accumulation by replaying the deterministic
scoring logic on historical 1h candles.  This is research tooling, NOT a
production signal source.

Design constraints:
- Reuses the frozen v1 scoring (``score_radar_rows`` / ``_metric_from_frame``)
  without modification.
- Uses a fixed symbol list (not dynamic universe selection).  This is a known
  simplification: the live radar selects top-20 by volume each hour, but
  historical volume rankings are not reconstructed.
- Funding rate and open interest are unavailable historically; they are set to
  None, which triggers warnings but does not block signals.  This makes the
  replay slightly conservative (misses some risk penalties).
- All artifacts are stored under ``crypto_radar_replay/`` (separate from live
  ``crypto_radar/`` and ``crypto_radar_forward/``).
- Every artifact carries ``source=historical_replay`` and
  ``eligible_for_formal_judgment=false``.
- Idempotent: re-running with the same parameters and data produces identical
  output (checked via replay_sha256).
- Does NOT read accounts, create orders, modify live events, or consume
  holdout/validation budgets.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from quantbox.data import crypto
from quantbox.market.crypto_radar import (
    CryptoRadarError,
    _metric_from_frame,
    _ohlcv_frame,
    load_radar_config,
    score_radar_rows,
    DEFAULT_CONFIG_PATH,
)
from quantbox.market.crypto_radar_forward import _path_metrics as _forward_path_metrics
from quantbox.paths import DATA_DIR, REPORTS_DIR

# 内容寻址哈希：唯一实现在 quantbox/core/hashing.py。此处保留私有别名以免
# 改动调用点与测试导入；不要在本文件重新实现，副本漂移会让跨模块交叉校验失效。
from quantbox.core.hashing import (
    canonical_json as _canonical_bytes,  # noqa: F401 - 有意 re-export: 调用点与测试按模块私有名导入
    sha256_payload as _sha256_payload,
)


REPLAY_ROOT_NAME = "crypto_radar_replay"
REPLAY_SCHEMA_VERSION = 2
REPLAY_SCHEMA_DIR = "v2"
SETTLEMENT_SEMANTICS_ID = "forward_v1_signal_close_open_horizon_bars"


class CryptoRadarReplayError(RuntimeError):
    """A fail-closed replay contract or input error."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _iso_z(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_z(value: Any) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def _read_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CryptoRadarReplayError(f"invalid existing replay artifact {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise CryptoRadarReplayError(f"existing replay artifact is not an object: {path}")
    return payload


def _persist_immutable_run(run_dir: Path, summary: dict, signals: dict) -> dict:
    """Create a replay run once; an identical rerun reuses it byte-for-byte."""
    summary_path = run_dir / "summary.json"
    signals_path = run_dir / "signals.json"
    if run_dir.exists():
        if not summary_path.is_file() or not signals_path.is_file():
            raise CryptoRadarReplayError(f"partial replay run already exists: {run_dir}")
        existing_summary = _read_json(summary_path)
        existing_signals = _read_json(signals_path)
        existing_signals_sha = existing_signals.get("signals_sha256")
        calculated_signals_sha = _sha256_payload({
            key: value for key, value in existing_signals.items()
            if key != "signals_sha256"
        })
        existing_replay_sha = existing_summary.get("replay_sha256")
        calculated_replay_sha = _sha256_payload({
            key: value for key, value in existing_summary.items()
            if key not in {"replay_sha256", "generated_at"}
        })
        summary_window = existing_summary.get("replay_window")
        signals_window = existing_signals.get("replay_window")
        if not isinstance(summary_window, dict):
            summary_window = {}
        if not isinstance(signals_window, dict):
            signals_window = {}
        bindings_valid = (
            existing_summary.get("schema_version") == REPLAY_SCHEMA_VERSION
            and existing_signals.get("schema_version") == REPLAY_SCHEMA_VERSION
            and existing_summary.get("source") == "historical_replay"
            and existing_signals.get("source") == "historical_replay"
            and existing_summary.get("settlement_semantics") == SETTLEMENT_SEMANTICS_ID
            and existing_signals.get("settlement_semantics") == SETTLEMENT_SEMANTICS_ID
            and existing_summary.get("run_id") == run_dir.name
            and existing_signals.get("run_id") == run_dir.name
            and existing_summary.get("signals_sha256") == existing_signals_sha
            and existing_summary.get("config_sha256") == existing_signals.get("config_sha256")
            and isinstance(summary_window.get("start"), str)
            and isinstance(summary_window.get("end"), str)
            and summary_window.get("start") == signals_window.get("start")
            and summary_window.get("end") == signals_window.get("end")
        )
        if (
            existing_signals_sha != calculated_signals_sha
            or existing_replay_sha != calculated_replay_sha
            or not bindings_valid
        ):
            raise CryptoRadarReplayError(
                f"existing replay run failed integrity validation: {run_dir}"
            )
        if (
            existing_replay_sha == summary.get("replay_sha256")
            and existing_signals_sha == signals.get("signals_sha256")
        ):
            return existing_summary
        raise CryptoRadarReplayError(
            f"immutable replay run already exists with different content: {run_dir}"
        )

    run_dir.mkdir(parents=True, exist_ok=False)
    _atomic_write_json(summary_path, summary)
    _atomic_write_json(signals_path, signals)
    return summary


# ---------------------------------------------------------------------------
# Historical data download
# ---------------------------------------------------------------------------

@dataclass
class ReplayDataBudget:
    """Track public API calls during data download."""
    limit: int = 500
    used: int = 0
    failures: int = 0

    def check(self, label: str) -> None:
        if self.used >= self.limit:
            raise CryptoRadarReplayError(
                f"replay data budget exhausted ({self.used}/{self.limit}) before {label}"
            )
        self.used += 1


def download_history(
    symbols: list[str],
    *,
    start: datetime,
    end: datetime,
    exchange_id: str = "okx",
    budget: ReplayDataBudget | None = None,
    exchange=None,
) -> dict[str, pd.DataFrame]:
    """Download 1h OHLCV history for each symbol via paginated ccxt calls.

    Returns {symbol: DataFrame} with UTC-naive DatetimeIndex and columns
    [open, high, low, close, volume].
    """
    if budget is None:
        budget = ReplayDataBudget()
    if exchange is None:
        exchange = crypto.make_exchange(exchange_id, timeout=15000)

    start_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    results: dict[str, pd.DataFrame] = {}

    skipped: list[dict] = []
    for symbol in symbols:
        # Convert display symbol to exchange symbol
        exchange_symbol = symbol.replace("/", "/") + ":USDT" if ":" not in symbol else symbol
        all_rows: list[list] = []
        cursor = start_ms
        symbol_failed = False
        while cursor < end_ms:
            budget.check(f"fetch_ohlcv:{symbol}")
            try:
                rows = exchange.fetch_ohlcv(
                    exchange_symbol, timeframe="1h", since=cursor, limit=200,
                )
            except Exception as exc:
                budget.failures += 1
                exc_name = type(exc).__name__
                # BadSymbol / MarketNotFound: token delisted or renamed, skip gracefully
                if exc_name in ("BadSymbol", "MarketNotFound"):
                    skipped.append({"symbol": symbol, "reason": f"{exc_name}: {str(exc)[:120]}"})
                    symbol_failed = True
                    break
                raise CryptoRadarReplayError(
                    f"failed to fetch {symbol} at cursor {cursor}: "
                    f"{exc_name}: {str(exc)[:200]}"
                ) from exc
            if not rows:
                break
            all_rows.extend(rows)
            # Advance cursor past last received bar
            last_ts = rows[-1][0]
            cursor = last_ts + 3_600_000  # +1h in ms
            time.sleep(0.1)  # gentle rate limit

        if symbol_failed:
            results[symbol] = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
            continue
        frame = _ohlcv_frame(all_rows)
        if not frame.empty:
            # Trim to requested window
            start_naive = pd.Timestamp(start.replace(tzinfo=None))
            end_naive = pd.Timestamp(end.replace(tzinfo=None))
            frame = frame[(frame.index >= start_naive) & (frame.index < end_naive)]
        results[symbol] = frame

    if skipped:
        import sys
        for item in skipped:
            print(f"[replay] skipped {item['symbol']}: {item['reason']}", file=sys.stderr)

    return results


# ---------------------------------------------------------------------------
# Core replay logic
# ---------------------------------------------------------------------------

def _compute_hour_metrics(
    frames: dict[str, pd.DataFrame],
    hour: datetime,
    config: dict,
) -> list[dict]:
    """Compute radar metrics for all symbols at a given signal-bar-close hour."""
    hour_naive = pd.Timestamp(hour.replace(tzinfo=None))
    raw_metrics: list[dict] = []

    for symbol, frame in frames.items():
        # Only use bars strictly before the signal close (no look-ahead)
        available = frame[frame.index < hour_naive]
        if available.empty:
            raw_metrics.append({
                "symbol": symbol,
                "exchange_symbol": symbol.replace("/", "/") + ":USDT",
                "quote_volume_usdt_24h": None,
                "spread_bps": None,
                "funding_rate": None,
                "open_interest_value": None,
                "open_interest_change": None,
                "metrics": None,
                "critical_reasons": ["no_data_before_signal_close"],
                "warnings": [],
            })
            continue

        metric, critical = _metric_from_frame(
            available, signal_close=hour, config=config,
        )
        raw_metrics.append({
            "symbol": symbol,
            "exchange_symbol": symbol.replace("/", "/") + ":USDT",
            "quote_volume_usdt_24h": None,
            "spread_bps": None,
            "funding_rate": None,
            "open_interest_value": None,
            "open_interest_change": None,
            "metrics": metric,
            "critical_reasons": critical,
            "warnings": [],
        })

    return raw_metrics


def _settle_forward(
    frame: pd.DataFrame,
    signal_close: datetime,
    horizons_hours: list[int],
    round_trip_bps: float,
) -> dict[int, dict | None]:
    """Settle returns with the exact path semantics used by live forward.

    ``signal_close`` is also the open timestamp of the first tradable bar.
    A horizon of ``N`` therefore consumes exactly ``N`` bars starting at
    ``signal_close``.  Delegating to the live helper keeps replay and forward
    from developing separate entry/exit conventions again.
    """
    one_side_bps = round_trip_bps / 2
    results: dict[int, dict | None] = {}

    for horizon in horizons_hours:
        results[horizon] = _forward_path_metrics(
            frame, signal_close, horizon, one_side_bps,
        )

    return results


# ---------------------------------------------------------------------------
# Main replay entry point
# ---------------------------------------------------------------------------

def run_replay(
    symbols: list[str],
    *,
    start: datetime,
    end: datetime,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    data_root: Path | str = DATA_DIR,
    reports_root: Path | str = REPORTS_DIR,
    exchange=None,
    budget: ReplayDataBudget | None = None,
    download: bool = True,
    preloaded: dict[str, pd.DataFrame] | None = None,
) -> dict:
    """Run a full historical replay of the frozen radar v1 config.

    Parameters
    ----------
    symbols : list of display symbols like ["BTC/USDT", "ETH/USDT", ...]
    start : first signal-bar-close to evaluate (inclusive)
    end : last signal-bar-close to evaluate (exclusive)
    download : if True, fetch historical OHLCV from exchange
    preloaded : if provided, use these frames instead of downloading

    Returns a summary dict with signal counts and settlement results.
    """
    config, config_sha = load_radar_config(config_path)
    start = start.astimezone(timezone.utc) if start.tzinfo else start.replace(tzinfo=timezone.utc)
    end = end.astimezone(timezone.utc) if end.tzinfo else end.replace(tzinfo=timezone.utc)

    if start >= end:
        raise CryptoRadarReplayError("start must be before end")
    if (end - start).total_seconds() > 366 * 24 * 3600:
        raise CryptoRadarReplayError("replay window exceeds 1 year; narrow the range")

    reports_root = Path(reports_root)
    replay_root = reports_root / "automation" / REPLAY_ROOT_NAME

    # --- Load or download data ---
    # C0: 始终创建显式 budget，确保 summary 记录 used/failures（不再写 null）。
    if budget is None:
        budget = ReplayDataBudget()
    if preloaded is not None:
        frames = preloaded
    elif download:
        # Need extra lookback for indicators (200 bars = ~8.3 days)
        data_start = start - timedelta(hours=250)
        # Need extra forward for T+72 settlement
        data_end = end + timedelta(hours=80)
        frames = download_history(
            symbols, start=data_start, end=data_end,
            exchange_id=config["exchange_id"], budget=budget, exchange=exchange,
        )
    else:
        raise CryptoRadarReplayError("either download=True or preloaded must be provided")

    # --- Slide through each hour ---
    horizons = [1, 4, 24, 72]  # from frozen forward config
    round_trip_bps = 20.0  # from frozen forward config
    cooldown_hours = 12  # starting_episode_cooldown_hours

    signal_hours = pd.date_range(
        start=start.replace(tzinfo=None),
        end=end.replace(tzinfo=None),
        freq="h",
        inclusive="left",
    )

    all_signals: list[dict] = []
    last_starting: dict[str, datetime] = {}  # symbol -> last starting signal_close
    hourly_summaries: list[dict] = []
    n_starting = 0
    n_watch = 0
    n_overheated = 0

    for hour_ts in signal_hours:
        hour = hour_ts.to_pydatetime().replace(tzinfo=timezone.utc)
        raw_metrics = _compute_hour_metrics(frames, hour, config)
        scored = score_radar_rows(raw_metrics, config)

        hour_signals: list[dict] = []
        for row in scored:
            state = row.get("state", "")
            if state == "starting":
                n_starting += 1
                # Episode cooldown
                prev = last_starting.get(row["symbol"])
                is_episode_start = (prev is None or (hour - prev).total_seconds() > cooldown_hours * 3600)
                last_starting[row["symbol"]] = hour
            elif state == "watch":
                n_watch += 1
                is_episode_start = False
            elif state == "overheated":
                n_overheated += 1
                continue
            else:
                continue

            # Settle forward outcomes
            symbol_frame = frames.get(row["symbol"], pd.DataFrame())
            outcomes = _settle_forward(symbol_frame, hour, horizons, round_trip_bps)

            signal_record = {
                "signal_close": _iso_z(hour),
                "symbol": row["symbol"],
                "state": state,
                "score": row.get("score"),
                "score_components": row.get("score_components", {}),
                "is_episode_start": is_episode_start if state == "starting" else None,
                "relative_btc_24h": row.get("relative_btc_24h"),
                "signal_snapshot": {
                    k: row.get(k) for k in (
                        "close", "return_1h", "return_4h", "return_24h",
                        "volume_ratio", "volatility_release", "breakout_pct",
                    )
                },
                "outcomes": {
                    f"T+{h}h": outcomes.get(h) for h in horizons
                },
            }
            hour_signals.append(signal_record)
            all_signals.append(signal_record)

        if hour_signals:
            hourly_summaries.append({
                "hour": _iso_z(hour),
                "n_signals": len(hour_signals),
                "starting": sum(1 for s in hour_signals if s["state"] == "starting"),
                "watch": sum(1 for s in hour_signals if s["state"] == "watch"),
            })

    # --- Build replay summary ---
    # Compute aggregate stats for starting episodes with mature T+24
    starting_signals = [s for s in all_signals if s["state"] == "starting"]
    episode_starts = [s for s in starting_signals if s.get("is_episode_start")]
    mature_t24 = [
        s for s in starting_signals
        if s["outcomes"].get("T+24h") is not None
    ]

    t24_net_returns = [
        s["outcomes"]["T+24h"]["net_return"]
        for s in mature_t24
        if s["outcomes"]["T+24h"] is not None
    ]

    # BTC benchmark for relative returns
    btc_frame = frames.get("BTC/USDT", pd.DataFrame())

    summary = {
        "schema_version": REPLAY_SCHEMA_VERSION,
        "source": "historical_replay",
        "settlement_semantics": SETTLEMENT_SEMANTICS_ID,
        "eligible_for_formal_judgment": False,
        "eligible_for_promotion": False,
        "account_access": False,
        "order_entry": False,
        "replay_window": {
            "start": _iso_z(start),
            "end": _iso_z(end),
            "total_hours": len(signal_hours),
        },
        "config_sha256": config_sha,
        "radar_version": config["radar_version"],
        "symbols": sorted(symbols),
        "n_symbols": len(symbols),
        "signal_counts": {
            "starting": n_starting,
            "watch": n_watch,
            "overheated": n_overheated,
            "total_eligible": n_starting + n_watch,
        },
        "episode_stats": {
            "starting_episode_starts": len(episode_starts),
            "mature_t24_starting": len(mature_t24),
            "t24_net_return_mean": (
                sum(t24_net_returns) / len(t24_net_returns) if t24_net_returns else None
            ),
            "t24_net_return_median": (
                sorted(t24_net_returns)[len(t24_net_returns) // 2]
                if t24_net_returns else None
            ),
            "t24_positive_ratio": (
                sum(1 for r in t24_net_returns if r > 0) / len(t24_net_returns)
                if t24_net_returns else None
            ),
        },
        "data_budget": {
            "used": budget.used,
            "failures": budget.failures,
            "limit": budget.limit,
        },
        "generated_at": _iso_z(datetime.now(timezone.utc)),
        "limitations": [
            "fixed_symbol_list_not_dynamic_universe",
            "no_historical_funding_rate",
            "no_historical_open_interest",
            "no_historical_spread_data",
            "research_only_not_production_signal",
        ],
    }
    # --- Build an immutable, schema-isolated signal artifact.  The content
    # hash is part of the run id so a corrected data pull cannot overwrite an
    # earlier run with the same date window.
    signals_body = {
        "schema_version": REPLAY_SCHEMA_VERSION,
        "source": "historical_replay",
        "settlement_semantics": SETTLEMENT_SEMANTICS_ID,
        "config_sha256": config_sha,
        "replay_window": {
            "start": _iso_z(start),
            "end": _iso_z(end),
        },
        "signals": all_signals,
        "count": len(all_signals),
    }
    content_sha = _sha256_payload(signals_body)
    run_id = (
        f"{start.strftime('%Y%m%dT%H')}Z_{end.strftime('%Y%m%dT%H')}Z_"
        f"{config_sha[:12]}_{content_sha[:12]}"
    )
    signals_artifact = {**signals_body, "run_id": run_id}
    signals_artifact["signals_sha256"] = _sha256_payload(signals_artifact)

    summary["run_id"] = run_id
    summary["signals_sha256"] = signals_artifact["signals_sha256"]
    summary["replay_sha256"] = _sha256_payload(
        {k: v for k, v in summary.items() if k not in ("replay_sha256", "generated_at")}
    )

    # Legacy v1 runs remain untouched directly under REPLAY_ROOT_NAME.  New
    # runs live under the v2 namespace and are never written over.
    run_dir = replay_root / REPLAY_SCHEMA_DIR / run_id
    return _persist_immutable_run(run_dir, summary, signals_artifact)


# ---------------------------------------------------------------------------
# CLI-friendly wrapper
# ---------------------------------------------------------------------------

def replay_from_cli(
    *,
    symbols: str | list[str] | None = None,
    start: str,
    end: str,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    reports_root: str | Path = REPORTS_DIR,
    data_root: str | Path = DATA_DIR,
) -> dict:
    """CLI entry: parse dates, default symbols, run replay."""
    if symbols is None:
        # Default: major liquid perps that have been listed >30 days
        symbols = [
            "BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "DOGE/USDT",
            "ADA/USDT", "AVAX/USDT", "LINK/USDT", "DOT/USDT", "POL/USDT",
            "UNI/USDT", "ATOM/USDT", "LTC/USDT", "ARB/USDT", "OP/USDT",
            "APT/USDT", "NEAR/USDT", "FIL/USDT", "INJ/USDT", "SUI/USDT",
        ]
    elif isinstance(symbols, str):
        symbols = [s.strip() for s in symbols.split(",") if s.strip()]

    start_dt = _parse_z(start) if "T" in start or "Z" in start else datetime(
        *map(int, start.split("-")), tzinfo=timezone.utc
    )
    end_dt = _parse_z(end) if "T" in end or "Z" in end else datetime(
        *map(int, end.split("-")), tzinfo=timezone.utc
    )

    return run_replay(
        symbols,
        start=start_dt,
        end=end_dt,
        config_path=config_path,
        data_root=data_root,
        reports_root=reports_root,
    )
