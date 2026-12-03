"""Budgeted, read-only crypto market radar.

The radar is intentionally separate from the high-resolution BTC/ETH execution
collector.  It uses public low-frequency data, a committed v1 configuration,
closed bars only, and immutable hourly reports.  It never reads an account and
does not create order objects.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from quantbox.data import crypto
from quantbox.paths import DATA_DIR, REPORTS_DIR

# 内容寻址哈希：唯一实现在 quantbox/core/hashing.py。此处保留私有别名以免
# 改动调用点与测试导入；不要在本文件重新实现，副本漂移会让跨模块交叉校验失效。
from quantbox.core.hashing import (
    canonical_json as _canonical_bytes,  # noqa: F401 - 有意 re-export: 调用点与测试按模块私有名导入
    sha256_payload as _sha256_payload,
)

# code_commit 解析：唯一实现在 quantbox/core/provenance.py。
from quantbox.core.provenance import (  # noqa: F401 - 有意 re-export
    resolve_code_commit as _resolve_code_commit,
    resolve_code_commit_str as _resolve_code_commit_str,
)


DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "production"
    / "configs"
    / "crypto_radar_v1.json"
)
RADAR_ROOT_NAME = "crypto_radar"
REPORT_SCHEMA_VERSION = 1


class CryptoRadarError(RuntimeError):
    """A fail-closed radar contract or input error."""
def _current_code_commit() -> str:
    """委托给 quantbox/core/provenance.py（唯一实现）。

    本函数原是三份副本里唯一认得原子 release 目录名的那份；解析顺序被原样搬进
    共享实现，并补上了"git toplevel 必须是预期仓库根"这道校验。
    """
    return _resolve_code_commit_str(Path(__file__).resolve().parents[2])


def _scoring_code_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def report_sha256(report: dict) -> str:
    body = dict(report)
    body.pop("report_sha256", None)
    body.pop("idempotent_reuse", None)
    return _sha256_payload(body)


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def _atomic_write_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    frame.to_parquet(tmp)
    tmp.replace(path)


def _utc(now: datetime | None = None) -> datetime:
    value = now or datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _iso_z(value: datetime) -> str:
    return _utc(value).isoformat().replace("+00:00", "Z")


def signal_bar_close(now: datetime | None = None) -> datetime:
    """Return the close of the latest fully closed 1h UTC bar."""
    value = _utc(now)
    return value.replace(minute=0, second=0, microsecond=0)


def load_radar_config(path: Path | str = DEFAULT_CONFIG_PATH) -> tuple[dict, str]:
    config_path = Path(path)
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CryptoRadarError(f"invalid radar config: {exc}") from exc
    required = {
        "schema_version", "radar_version", "exchange_id", "market_type",
        "quote", "timeframe", "universe", "history", "request", "signal",
        "semantics",
    }
    missing = sorted(required - set(config))
    if missing:
        raise CryptoRadarError(f"radar config missing fields: {missing}")
    if config["schema_version"] != 1 or config["timeframe"] != "1h":
        raise CryptoRadarError("radar v1 requires schema_version=1 and timeframe=1h")
    if config["universe"].get("quote_volume_method") != "linear_swap_base_ccy_times_last_v1":
        raise CryptoRadarError("radar v1 requires normalized linear-swap quote notional")
    if config["universe"].get("require_active_spot_pair") is not True:
        raise CryptoRadarError("radar v1 requires an active matching USDT spot pair")
    numeric_positive = (
        ("universe.max_symbols", config["universe"].get("max_symbols")),
        ("universe.min_quote_volume_usdt_24h", config["universe"].get("min_quote_volume_usdt_24h")),
        ("history.fetch_bars", config["history"].get("fetch_bars")),
        ("history.min_bars", config["history"].get("min_bars")),
        ("request.max_public_calls", config["request"].get("max_public_calls")),
        ("signal.starting_score", config["signal"].get("starting_score")),
    )
    for name, value in numeric_positive:
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise CryptoRadarError(f"radar config {name} must be finite and positive")
    if config["history"]["fetch_bars"] < config["history"]["min_bars"]:
        raise CryptoRadarError("history.fetch_bars must be >= history.min_bars")
    if config["universe"]["max_symbols"] + 4 > config["request"]["max_public_calls"]:
        raise CryptoRadarError("request budget cannot cover the configured universe")
    return config, _sha256_payload(config)


@dataclass
class PublicRequestBudget:
    limit: int
    retries: int = 0
    backoff_seconds: float = 0.0
    used: int = 0
    failures: int = 0

    def __post_init__(self) -> None:
        self.calls: list[dict] = []

    def call(self, label: str, fn: Callable, *args, retries: int | None = None, **kwargs):
        max_retries = self.retries if retries is None else retries
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            if self.used >= self.limit:
                raise CryptoRadarError(
                    f"public request budget exhausted ({self.used}/{self.limit}) before {label}"
                )
            self.used += 1
            started = time.monotonic()
            try:
                result = fn(*args, **kwargs)
                self.calls.append({
                    "label": label,
                    "attempt": attempt + 1,
                    "ok": True,
                    "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
                })
                return result
            except Exception as exc:  # noqa: BLE001 public exchange boundary
                last_exc = exc
                self.failures += 1
                self.calls.append({
                    "label": label,
                    "attempt": attempt + 1,
                    "ok": False,
                    "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
                    "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                })
                if attempt < max_retries and self.backoff_seconds > 0:
                    time.sleep(self.backoff_seconds * (2 ** attempt))
        assert last_exc is not None
        raise last_exc

    def summary(self) -> dict:
        return {
            "limit": self.limit,
            "used": self.used,
            "remaining": max(self.limit - self.used, 0),
            "failed_calls": self.failures,
            "calls": list(self.calls),
        }


def _safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _display_symbol(market: dict) -> str:
    base = str(market.get("base") or "").upper()
    quote = str(market.get("quote") or "").upper()
    return f"{base}/{quote}" if base and quote else str(market.get("symbol") or "")


def _listing_time(market: dict) -> datetime | None:
    raw = (market.get("info") or {}).get("listTime")
    try:
        return datetime.fromtimestamp(int(raw) / 1000, tz=timezone.utc)
    except (TypeError, ValueError, OSError):
        return None


def _quote_volume(ticker: dict, market: dict) -> float | None:
    # OKX linear-swap ``volCcy24h`` is base-currency amount, while ``vol24h``
    # (and CCXT's baseVolume projection) is contract count.  Ranking either as
    # USDT would make tiny-price meme tokens dominate.  Normalize to quote
    # notional explicitly: base currency amount * last price.
    if market.get("swap") and market.get("linear") is not False:
        info = ticker.get("info") or {}
        last = _safe_float(ticker.get("last"))
        base_ccy_volume = _safe_float(info.get("volCcy24h"))
        if base_ccy_volume is not None and last is not None and last > 0:
            return base_ccy_volume * last
        contracts = _safe_float(info.get("vol24h") or ticker.get("baseVolume"))
        contract_size = _safe_float(market.get("contractSize"))
        if (
            contracts is not None
            and contract_size is not None
            and last is not None
            and contract_size > 0
            and last > 0
        ):
            return contracts * contract_size * last
    value = _safe_float(ticker.get("quoteVolume"))
    if value is not None:
        return value
    info = ticker.get("info") or {}
    return _safe_float(info.get("volUsd24h"))


def _spread_bps(ticker: dict) -> float | None:
    bid = _safe_float(ticker.get("bid"))
    ask = _safe_float(ticker.get("ask"))
    if bid is None or ask is None or bid <= 0 or ask < bid:
        return None
    mid = (bid + ask) / 2
    return (ask - bid) / mid * 10_000 if mid > 0 else None


def _is_leveraged_base(base: str, suffixes: list[str]) -> bool:
    upper = base.upper()
    return any(upper.endswith(suffix.upper()) and upper != suffix.upper() for suffix in suffixes)


def build_universe_snapshot(
    exchange,
    budget: PublicRequestBudget,
    config: dict,
    *,
    now: datetime,
) -> dict:
    """Build a point-in-time, liquidity-ranked USDT swap universe."""
    markets = budget.call("load_markets", exchange.load_markets)
    if not isinstance(markets, dict):
        raise CryptoRadarError("load_markets did not return a mapping")
    quote = str(config["quote"]).upper()
    rules = config["universe"]
    excluded_bases = {str(x).upper() for x in rules["excluded_bases"]}
    suffixes = [str(x).upper() for x in rules["leveraged_suffixes"]]
    candidates: list[dict] = []
    excluded: list[dict] = []
    market_by_symbol: dict[str, dict] = {}
    spot_bases = {
        str(market.get("base") or "").upper()
        for market in markets.values()
        if (
            isinstance(market, dict)
            and market.get("spot")
            and market.get("active") is not False
            and str(market.get("quote") or "").upper() == quote
        )
    }
    for exchange_symbol, market in markets.items():
        if not isinstance(market, dict):
            continue
        base = str(market.get("base") or "").upper()
        market_quote = str(market.get("quote") or "").upper()
        display = _display_symbol(market)
        reasons: list[str] = []
        if market_quote != quote or not market.get("swap") or market.get("linear") is False:
            continue
        if market.get("active") is False:
            reasons.append("inactive")
        if base in excluded_bases:
            reasons.append("stable_or_excluded_base")
        if _is_leveraged_base(base, suffixes):
            reasons.append("leveraged_token")
        if rules.get("require_active_spot_pair") and base not in spot_bases:
            # OKX also lists stock/commodity perpetuals under the same SWAP
            # schema and exposes no reliable asset-class field.  Requiring a
            # matching active USDT spot pair is a stable, conservative crypto
            # identity gate and records excluded perp-only assets explicitly.
            reasons.append("no_active_spot_pair")
        listed_at = _listing_time(market)
        listing_age_days = ((now - listed_at).total_seconds() / 86400) if listed_at else None
        if listed_at is None:
            reasons.append("unknown_listing_time")
        elif listing_age_days < float(rules["min_listing_age_days"]):
            reasons.append("new_listing")
        row = {
            "symbol": display,
            "exchange_symbol": str(market.get("symbol") or exchange_symbol),
            "base": base,
            "listed_at": _iso_z(listed_at) if listed_at else None,
            "listing_age_days": round(listing_age_days, 2) if listing_age_days is not None else None,
        }
        if reasons:
            excluded.append({**row, "reasons": reasons})
        else:
            candidates.append(row)
            market_by_symbol[row["exchange_symbol"]] = market

    exchange_symbols = [row["exchange_symbol"] for row in candidates]
    tickers = budget.call("fetch_tickers", exchange.fetch_tickers, exchange_symbols)
    if not isinstance(tickers, dict):
        raise CryptoRadarError("fetch_tickers did not return a mapping")
    eligible: list[dict] = []
    minimum = float(rules["min_quote_volume_usdt_24h"])
    for row in candidates:
        ticker = tickers.get(row["exchange_symbol"]) or tickers.get(row["symbol"]) or {}
        volume = _quote_volume(ticker, market_by_symbol[row["exchange_symbol"]])
        bid = _safe_float(ticker.get("bid"))
        ask = _safe_float(ticker.get("ask"))
        last = _safe_float(ticker.get("last"))
        enriched = {
            **row,
            "quote_volume_usdt_24h": volume,
            "bid": bid,
            "ask": ask,
            "last": last,
            "spread_bps": _spread_bps(ticker),
        }
        if volume is None:
            excluded.append({**enriched, "reasons": ["missing_quote_volume"]})
        elif volume < minimum:
            excluded.append({**enriched, "reasons": ["low_liquidity"]})
        else:
            eligible.append(enriched)
    eligible.sort(key=lambda row: (-float(row["quote_volume_usdt_24h"]), row["symbol"]))
    selected = eligible[: int(rules["max_symbols"])]
    for row in eligible[int(rules["max_symbols"]):]:
        excluded.append({**row, "reasons": ["outside_top_n"]})
    body = {
        "schema_version": 1,
        "captured_at": _iso_z(now),
        "exchange_id": config["exchange_id"],
        "market_type": config["market_type"],
        "quote": quote,
        "market_count": len(markets),
        "candidate_count": len(candidates),
        "liquid_count": len(eligible),
        "selected_count": len(selected),
        "selected": selected,
        "excluded": sorted(excluded, key=lambda row: row["symbol"]),
        "active_spot_bases_count": len(spot_bases),
        "rules": rules,
    }
    body["universe_sha256"] = _sha256_payload(body)
    return body


def _ohlcv_frame(rows: Any) -> pd.DataFrame:
    if not isinstance(rows, list) or not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    clean = [row[:6] for row in rows if isinstance(row, (list, tuple)) and len(row) >= 6]
    if not clean:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    frame = pd.DataFrame(clean, columns=["ts", "open", "high", "low", "close", "volume"])
    frame["dt"] = pd.to_datetime(frame["ts"], unit="ms", utc=True).dt.tz_localize(None)
    frame = frame.set_index("dt")[["open", "high", "low", "close", "volume"]]
    frame = frame.apply(pd.to_numeric, errors="coerce").dropna()
    frame = frame[(frame[["open", "high", "low", "close"]] > 0).all(axis=1)]
    return frame[~frame.index.duplicated(keep="last")].sort_index().astype(float)


def _cache_path(data_root: Path, exchange_id: str, symbol: str) -> Path:
    safe = symbol.replace("/", "_").replace(":", "_")
    return data_root / RADAR_ROOT_NAME / exchange_id / safe / "ohlcv_1h.parquet"


def _merge_closed_cache(path: Path, fresh: pd.DataFrame, signal_close: datetime) -> pd.DataFrame:
    cutoff = pd.Timestamp(signal_close.replace(tzinfo=None))
    fresh = fresh[fresh.index < cutoff]
    cached = pd.DataFrame()
    if path.exists():
        try:
            cached = pd.read_parquet(path)
        except Exception:  # corrupted cache is replaced only by verified fresh rows
            cached = pd.DataFrame()
    full = pd.concat([cached, fresh]) if not cached.empty else fresh
    if full.empty:
        return full
    full = full[~full.index.duplicated(keep="last")].sort_index()
    full = full[full.index < cutoff]
    _atomic_write_parquet(path, full)
    return full


def _frame_sha256(frame: pd.DataFrame) -> str:
    text = frame.to_json(orient="split", date_format="iso", double_precision=15)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _metric_from_frame(
    frame: pd.DataFrame,
    *,
    signal_close: datetime,
    config: dict,
) -> tuple[dict | None, list[str]]:
    history = config["history"]
    signal = config["signal"]
    reasons: list[str] = []
    if frame.empty or len(frame) < int(history["min_bars"]):
        return None, [f"insufficient_history:{len(frame)}/{history['min_bars']}"]
    frame = frame.tail(int(history["fetch_bars"]))
    last_open = frame.index[-1].to_pydatetime()
    last_close = last_open + timedelta(hours=1)
    age_hours = (signal_close.replace(tzinfo=None) - last_close).total_seconds() / 3600
    if age_hours > float(history["max_stale_hours"]):
        reasons.append(f"stale_bars:{age_hours:.1f}h")
    recent = frame.tail(73)
    gaps = int((recent.index.to_series().diff().dropna() > pd.Timedelta(hours=1.5)).sum())
    if gaps > int(history["max_gaps_last_72h"]):
        reasons.append(f"too_many_gaps:{gaps}")
    close = frame["close"]
    high = frame["high"]
    low = frame["low"]
    volume = frame["volume"]
    donchian = int(signal["donchian_hours"])
    fast = int(signal["fast_ma_hours"])
    slow = int(signal["slow_ma_hours"])
    baseline = int(signal["volume_baseline_hours"])
    prior_high = float(high.iloc[-donchian - 1:-1].max())
    previous_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()], axis=1
    ).max(axis=1)
    tr_base = float(tr.iloc[-baseline - 1:-1].median())
    vol_base = float(volume.iloc[-baseline - 1:-1].median())
    latest = float(close.iloc[-1])
    metric = {
        "latest_bar_open": last_open.isoformat() + "Z",
        "latest_bar_close": last_close.isoformat() + "Z",
        "bar_age_hours": round(age_hours, 3),
        "n_bars": len(frame),
        "gap_count_72h": gaps,
        "close": latest,
        "return_1h": latest / float(close.iloc[-2]) - 1,
        "return_4h": latest / float(close.iloc[-5]) - 1,
        "return_24h": latest / float(close.iloc[-25]) - 1,
        "breakout_pct": latest / prior_high - 1 if prior_high > 0 else None,
        "ma_fast": float(close.tail(fast).mean()),
        "ma_slow": float(close.tail(slow).mean()),
        "volume_ratio": float(volume.iloc[-1]) / vol_base if vol_base > 0 else None,
        "volatility_release": float(tr.iloc[-1]) / tr_base if tr_base > 0 else None,
        "realized_range_24h": float(tr.tail(24).sum() / close.iloc[-25]),
        "data_sha256": _frame_sha256(frame),
    }
    if any(value is None or not math.isfinite(float(value)) for key, value in metric.items()
           if key in {"breakout_pct", "volume_ratio", "volatility_release"}):
        reasons.append("invalid_feature")
    return metric, reasons


def _value_for_symbol(raw: Any, exchange_symbol: str, display_symbol: str) -> dict:
    if not isinstance(raw, dict):
        return {}
    value = raw.get(exchange_symbol) or raw.get(display_symbol)
    return value if isinstance(value, dict) else {}


def _previous_oi_values(reports_root: Path) -> dict[str, float]:
    try:
        previous = read_latest_report(reports_root=reports_root)
    except CryptoRadarError:
        return {}
    out: dict[str, float] = {}
    for row in (previous or {}).get("rows", []):
        value = _safe_float(row.get("open_interest_value"))
        if value is not None and value > 0:
            out[str(row.get("symbol"))] = value
    return out


def score_radar_rows(metrics: list[dict], config: dict) -> list[dict]:
    """Apply the frozen v1 scoring family and deterministic tie-break."""
    valid = [row for row in metrics if row.get("metrics") is not None and not row.get("critical_reasons")]
    returns = sorted(float(row["metrics"]["return_24h"]) for row in valid)
    btc = next((row for row in valid if row["symbol"] == "BTC/USDT"), None)
    btc_return = float(btc["metrics"]["return_24h"]) if btc else 0.0
    signal = config["signal"]
    output: list[dict] = []
    for source in metrics:
        row = dict(source)
        metric = row.pop("metrics", None)
        critical = list(row.pop("critical_reasons", []))
        warnings = list(row.pop("warnings", []))
        if metric is None or critical:
            output.append({
                **row,
                "state": "insufficient_data",
                "score": None,
                "score_components": {},
                "reasons": critical or ["missing_metrics"],
                "warnings": warnings,
                **(metric or {}),
            })
            continue
        ret24 = float(metric["return_24h"])
        rank_index = sum(value <= ret24 for value in returns)
        percentile = rank_index / len(returns) if returns else 0.5
        breakout = float(metric["breakout_pct"])
        volume_ratio = float(metric["volume_ratio"])
        volatility_release = float(metric["volatility_release"])
        trend_score = 0.0
        trend_score += 18.0 if breakout >= 0 else max(0.0, 8.0 + breakout * 400)
        trend_score += 8.0 if metric["close"] > metric["ma_fast"] else 0.0
        trend_score += 9.0 if metric["ma_fast"] > metric["ma_slow"] else 0.0
        volume_score = min(max((volume_ratio - 1.0) * 14.0, 0.0), 20.0)
        relative_btc = ret24 - btc_return
        relative_score = min(max(percentile * 15.0 + relative_btc * 200.0, 0.0), 25.0)
        volatility_score = min(max((volatility_release - 0.8) * 14.0, 0.0), 20.0)
        penalties = 0.0
        funding = _safe_float(row.get("funding_rate"))
        if funding is None:
            warnings.append("funding_missing")
        elif abs(funding) >= float(signal["extreme_funding_abs"]):
            penalties += 15.0
            warnings.append("extreme_funding_crowding")
        spread = _safe_float(row.get("spread_bps"))
        if spread is None:
            warnings.append("spread_missing")
        elif spread > float(signal["max_spread_bps"]):
            penalties += 25.0
            warnings.append("wide_spread")
        oi_change = _safe_float(row.get("open_interest_change"))
        if oi_change is None:
            warnings.append("oi_history_missing")
        elif (
            float(metric["return_4h"]) >= float(signal["oi_divergence_price_4h"])
            and oi_change <= float(signal["oi_divergence_drop"])
        ):
            penalties += 10.0
            warnings.append("price_up_oi_down_divergence")
        total = min(max(trend_score + volume_score + relative_score + volatility_score - penalties, 0.0), 100.0)
        overheated = (
            float(metric["return_4h"]) >= float(signal["overheated_return_4h"])
            or ret24 >= float(signal["overheated_return_24h"])
        )
        if overheated:
            state = "overheated"
        elif (
            total >= float(signal["starting_score"])
            and breakout >= float(signal["min_breakout_pct"])
            and volume_ratio >= float(signal["min_volume_ratio"])
            and "wide_spread" not in warnings
        ):
            state = "starting"
        else:
            state = "watch"
        output.append({
            **row,
            **metric,
            "state": state,
            "score": round(total, 2),
            "score_components": {
                "trend": round(trend_score, 2),
                "volume": round(volume_score, 2),
                "relative_strength": round(relative_score, 2),
                "volatility_release": round(volatility_score, 2),
                "risk_penalty": round(penalties, 2),
            },
            "relative_btc_24h": round(relative_btc, 8),
            "universe_percentile_24h": round(percentile, 4),
            "reasons": [],
            "warnings": sorted(set(warnings)),
        })
    state_priority = {"starting": 0, "watch": 1, "overheated": 2, "insufficient_data": 3}
    output.sort(key=lambda row: (
        state_priority.get(str(row.get("state")), 9),
        -(float(row["score"]) if row.get("score") is not None else -1.0),
        str(row.get("symbol")),
    ))
    for rank, row in enumerate(output, start=1):
        row["rank"] = rank
    return output


def _artifact_dir(reports_root: Path, close: datetime, config_sha: str) -> Path:
    stamp = close.strftime("%Y%m%dT%H00Z")
    return reports_root / "automation" / RADAR_ROOT_NAME / stamp / config_sha[:16]


def _validate_existing_report(report: dict, *, close: datetime, config_sha: str) -> None:
    if report.get("config_sha256") != config_sha:
        raise CryptoRadarError("existing immutable radar report config hash mismatch")
    if report.get("signal_bar_close") != _iso_z(close):
        raise CryptoRadarError("existing immutable radar report bar close mismatch")
    if report.get("report_sha256") != report_sha256(report):
        raise CryptoRadarError("existing immutable radar report hash mismatch")


def run_crypto_radar(
    *,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    data_root: Path | str = DATA_DIR,
    reports_root: Path | str = REPORTS_DIR,
    exchange=None,
    now: datetime | None = None,
) -> dict:
    """Run one idempotent hourly radar observation and publish immutable output."""
    config, config_sha = load_radar_config(config_path)
    current = _utc(now)
    close = signal_bar_close(current)
    data_root = Path(data_root)
    reports_root = Path(reports_root)
    artifact_dir = _artifact_dir(reports_root, close, config_sha)
    report_path = artifact_dir / "report.json"
    if report_path.exists():
        try:
            existing = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CryptoRadarError(f"existing immutable radar report unreadable: {exc}") from exc
        _validate_existing_report(existing, close=close, config_sha=config_sha)
        return {**existing, "idempotent_reuse": True}

    request_cfg = config["request"]
    budget = PublicRequestBudget(
        limit=int(request_cfg["max_public_calls"]),
        retries=int(request_cfg["max_retries"]),
        backoff_seconds=float(request_cfg["retry_backoff_seconds"]),
    )
    if exchange is None:
        exchange = crypto.make_exchange(
            config["exchange_id"],
            timeout=int(request_cfg["timeout_ms"]),
        )
    errors: list[str] = []
    warnings: list[str] = []
    try:
        universe = build_universe_snapshot(exchange, budget, config, now=current)
    except Exception as exc:  # noqa: BLE001 publish an honest failed observation
        errors.append(f"universe_failed:{type(exc).__name__}:{str(exc)[:300]}")
        universe = {
            "schema_version": 1,
            "captured_at": _iso_z(current),
            "selected_count": 0,
            "selected": [],
            "excluded": [],
            "universe_sha256": None,
        }

    selected = list(universe.get("selected") or [])
    exchange_symbols = [row["exchange_symbol"] for row in selected]
    funding_raw: dict = {}
    oi_raw: dict = {}
    has = getattr(exchange, "has", {}) or {}
    if selected and hasattr(exchange, "fetch_funding_rates") and has.get("fetchFundingRates", True):
        try:
            funding_raw = budget.call(
                "fetch_funding_rates", exchange.fetch_funding_rates, exchange_symbols, retries=0
            )
        except Exception as exc:  # noqa: BLE001 optional public dimension
            warnings.append(f"funding_unavailable:{type(exc).__name__}:{str(exc)[:160]}")
    else:
        warnings.append("funding_unavailable:unsupported")
    if selected and hasattr(exchange, "fetch_open_interests") and has.get("fetchOpenInterests", True):
        try:
            oi_raw = budget.call(
                "fetch_open_interests", exchange.fetch_open_interests, exchange_symbols, retries=0
            )
        except Exception as exc:  # noqa: BLE001 optional public dimension
            warnings.append(f"open_interest_unavailable:{type(exc).__name__}:{str(exc)[:160]}")
    else:
        warnings.append("open_interest_unavailable:unsupported")

    previous_oi = _previous_oi_values(reports_root)
    raw_metrics: list[dict] = []
    ohlcv_ok = 0
    for entry in selected:
        display = entry["symbol"]
        exchange_symbol = entry["exchange_symbol"]
        funding = _value_for_symbol(funding_raw, exchange_symbol, display)
        oi = _value_for_symbol(oi_raw, exchange_symbol, display)
        funding_rate = _safe_float(funding.get("fundingRate"))
        oi_value = _safe_float(
            oi.get("openInterestValue")
            or (oi.get("info") or {}).get("oiUsd")
            or oi.get("openInterestAmount")
        )
        previous = previous_oi.get(display)
        oi_change = (oi_value / previous - 1) if oi_value and previous and previous > 0 else None
        base = {
            "symbol": display,
            "exchange_symbol": exchange_symbol,
            "quote_volume_usdt_24h": entry.get("quote_volume_usdt_24h"),
            "spread_bps": entry.get("spread_bps"),
            "funding_rate": funding_rate,
            "open_interest_value": oi_value,
            "open_interest_change": oi_change,
        }
        try:
            rows = budget.call(
                f"fetch_ohlcv:{display}",
                exchange.fetch_ohlcv,
                exchange_symbol,
                timeframe="1h",
                limit=int(config["history"]["fetch_bars"]),
            )
            fresh = _ohlcv_frame(rows)
            cache = _merge_closed_cache(
                _cache_path(data_root, config["exchange_id"], display), fresh, close
            )
            metric, critical = _metric_from_frame(cache, signal_close=close, config=config)
            if metric is not None and not critical:
                ohlcv_ok += 1
            raw_metrics.append({
                **base,
                "metrics": metric,
                "critical_reasons": critical,
                "warnings": [],
            })
        except Exception as exc:  # noqa: BLE001 per-symbol coverage, never silently drop
            raw_metrics.append({
                **base,
                "metrics": None,
                "critical_reasons": [f"ohlcv_fetch_failed:{type(exc).__name__}:{str(exc)[:160]}"],
                "warnings": [],
            })
    rows = score_radar_rows(raw_metrics, config)
    funding_count = sum(row.get("funding_rate") is not None for row in rows)
    oi_count = sum(row.get("open_interest_value") is not None for row in rows)
    coverage = {
        "selected_symbols": len(selected),
        "ohlcv_usable": ohlcv_ok,
        "ohlcv_failed_or_insufficient": len(selected) - ohlcv_ok,
        "funding_available": funding_count,
        "open_interest_available": oi_count,
        "complete_ratio": round(ohlcv_ok / len(selected), 4) if selected else 0.0,
    }
    if errors:
        status = "failed"
    elif not selected:
        status = "empty"
    elif ohlcv_ok == 0:
        status = "failed"
    elif ohlcv_ok < len(selected) or funding_count < len(selected) or oi_count < len(selected):
        status = "degraded"
    else:
        status = "ok"
    universe_path = artifact_dir / "universe.json"
    if universe.get("universe_sha256"):
        _atomic_write_json(universe_path, universe)
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "radar_version": config["radar_version"],
        "status": status,
        "generated_at": _iso_z(current),
        "signal_bar_close": _iso_z(close),
        "config_sha256": config_sha,
        "code_commit": _current_code_commit(),
        "scoring_code_sha256": _scoring_code_sha256(),
        "universe_sha256": universe.get("universe_sha256"),
        "universe": {
            "selected_count": universe.get("selected_count", 0),
            "candidate_count": universe.get("candidate_count", 0),
            "liquid_count": universe.get("liquid_count", 0),
            "artifact": str(universe_path.relative_to(reports_root)).replace("\\", "/")
                if universe_path.exists() else None,
        },
        "coverage": coverage,
        "request_budget": budget.summary(),
        "rows": rows,
        "warnings": sorted(set(warnings)),
        "errors": errors,
        "semantics": config["semantics"],
        "public_market_data_only": True,
        "account_access": False,
        "order_entry": False,
        "automatic_parameter_search": False,
    }
    report["report_sha256"] = report_sha256(report)
    _atomic_write_json(report_path, report)
    pointer = {
        "schema_version": 1,
        "report_path": str(report_path.relative_to(reports_root)).replace("\\", "/"),
        "report_sha256": report["report_sha256"],
        "config_sha256": config_sha,
        "universe_sha256": universe.get("universe_sha256"),
        "signal_bar_close": report["signal_bar_close"],
        "updated_at": report["generated_at"],
    }
    _atomic_write_json(reports_root / "automation" / RADAR_ROOT_NAME / "latest.json", pointer)
    return report


def read_latest_report(*, reports_root: Path | str = REPORTS_DIR) -> dict | None:
    """Read and verify the latest radar pointer without network or filesystem writes."""
    reports_root = Path(reports_root)
    radar_root = (reports_root / "automation" / RADAR_ROOT_NAME).resolve()
    pointer_path = radar_root / "latest.json"
    if not pointer_path.exists():
        return None
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        relative = Path(str(pointer["report_path"]))
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise CryptoRadarError(f"invalid latest radar pointer: {exc}") from exc
    if relative.is_absolute():
        raise CryptoRadarError("latest radar pointer must be relative")
    report_path = (reports_root / relative).resolve()
    try:
        report_path.relative_to(radar_root)
    except ValueError as exc:
        raise CryptoRadarError("latest radar pointer escapes radar root") from exc
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CryptoRadarError(f"latest radar report unreadable: {exc}") from exc
    actual = report_sha256(report)
    if actual != report.get("report_sha256") or actual != pointer.get("report_sha256"):
        raise CryptoRadarError("latest radar report hash mismatch")
    if report.get("config_sha256") != pointer.get("config_sha256"):
        raise CryptoRadarError("latest radar config hash mismatch")
    if report.get("universe_sha256") != pointer.get("universe_sha256"):
        raise CryptoRadarError("latest radar universe hash mismatch")
    return report
