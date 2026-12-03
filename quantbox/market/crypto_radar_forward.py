"""Immutable forward outcomes for the read-only crypto startup radar.

The tracker consumes already-published radar reports.  It never changes a
signal, never searches thresholds, and never reads an account.  Each signal
row becomes an immutable event artifact; each horizon is finalized once after
the required closed bars exist (or after a frozen data grace period expires).
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from typing import Any

import pandas as pd

from quantbox.data import crypto
from quantbox.market.crypto_radar import (
    CryptoRadarError,
    PublicRequestBudget,
    _cache_path,
    _merge_closed_cache,
    _ohlcv_frame,
    _safe_float,
    report_sha256,
    signal_bar_close,
)
from quantbox.paths import DATA_DIR, REPORTS_DIR
from quantbox.market.crypto_forward_artifact_index import (
    CryptoForwardArtifactIndex,
    CryptoForwardArtifactIndexError,
)

# 内容寻址哈希：唯一实现在 quantbox/core/hashing.py。此处保留私有别名以免
# 改动调用点与测试导入；不要在本文件重新实现，副本漂移会让跨模块交叉校验失效。
from quantbox.core.hashing import (
    canonical_json as _canonical_bytes,  # noqa: F401 - 有意 re-export: 调用点与测试按模块私有名导入
    sha256_payload as _sha256_payload,
)


DEFAULT_FORWARD_CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "production"
    / "configs"
    / "crypto_radar_forward_v1.json"
)
FORWARD_ROOT_NAME = "crypto_radar_forward"
EVENT_KIND = "crypto_radar_forward_event_v1"
OUTCOME_KIND = "crypto_radar_forward_outcome_v1"
SUMMARY_KIND = "crypto_radar_forward_summary_v1"
MAX_SOURCE_SIGNAL_LAG_HOURS = 2.0
# 交易所已不认识的合约（ccxt BadSymbol，例如退市）永远补不到行情：连续失败达到
# 该阈值后记为终态并停止逐小时重试。终态只影响运维侧重试与告警归属；已落盘的
# permanent missing 披露不变，也不改变任何 outcome 的结算语义。
MARKET_UNAVAILABLE_ERROR = "BadSymbol"
MARKET_UNAVAILABLE_THRESHOLD = 3
MARKET_UNAVAILABLE_FILE = "market_unavailable.json"
# 终态不是永久判决。BadSymbol 也可能来自 ccxt 侧的符号命名变更或重新上市，
# 而"跳过"会让这类误判永远无法自愈（跳过 -> 不请求 -> 永不成功 -> 永不清零）。
# 因此每个终态符号每 N 小时放行一次单发再探测：成功即彻底清除终态。
MARKET_UNAVAILABLE_REPROBE_HOURS = 168.0
# 终态机制的前提是"个别合约退市"。当终态符号多到不像退市（例如 ccxt 升级把
# 整个宇宙都判成 BadSymbol），前提不成立，此时必须 fail-closed：不信任终态、
# 继续重试、继续告警——否则整条补采链会在页面全绿的情况下静默死掉。
MARKET_UNAVAILABLE_MAX_SYMBOLS = 5
MARKET_UNAVAILABLE_MAX_FRACTION = 0.25


class CryptoRadarForwardError(RuntimeError):
    """A fail-closed forward-tracking contract or artifact error."""


# ---------------------------------------------------------------------------
# 内存投影：链内只保留下游真正读到的字段
#
# 每小时链把**整份**不可变账本装进内存，只为了追加 1 小时的新数据。服务器实测
# （2026-08-23，tracemalloc 抽样外推）：outcome 68,004 件 x 7,826 B = 508 MiB、
# event 17,466 件 x 7,203 B = 120 MiB、radar report 894 件 x 54,838 B = 47 MiB，
# 合计 674 MiB —— 正是 1.9 GiB 机器上 cgroup 峰值 1.47 GiB 的主体（当时还叠了
# analysis 步骤的第二份，见 CRYPTO_BRIEF_HANDOFF.md §8/§9）。
#
# 盘上制品**一字不改**（仍是一文件一件、逐件 sha256、append-only）；改的只是
# "校验完之后在内存里留下什么"。字段闭集不是猜的：由 AST + grep 逐个调用点
# 穷举得到，被丢弃的字段在整条前向链里没有任何读者。
# ---------------------------------------------------------------------------


class _ProjectedMapping(dict):
    """字段闭集投影：读到被丢弃的字段时**硬失败**，而不是静默返回 None。

    静默 None 是这里最危险的形状：`.get("net_return")` 拿到 None 会被下游读成
    "这条没有收益"，于是样本静静地少一条，没人会看到错误。所以投影必须能区分
    "字段在闭集里但这条确实为空"（照常返回 None）与"字段被投影丢掉了"（抛错）。
    """

    __slots__ = ()
    _KEPT: frozenset[str] = frozenset()
    _WHAT = "artifact"

    def __missing__(self, key):
        if key in self._KEPT:
            raise KeyError(key)
        raise CryptoRadarForwardError(self._explain(key))

    def get(self, key, default=None):
        if key not in self._KEPT:
            raise CryptoRadarForwardError(self._explain(key))
        return super().get(key, default)

    @classmethod
    def _explain(cls, key) -> str:
        return (
            f"{cls._WHAT} 字段 {key!r} 不在链内内存投影的字段闭集里。盘上制品仍是"
            "完整的；要在链内使用它，请把它加进对应的字段闭集常量并补一条测试，"
            "不要靠 .get() 拿到 None。"
        )


_OUTCOME_METRIC_FIELDS = ("net_return", "mfe", "mae")
_OUTCOME_BENCHMARK_FIELDS = ("relative_btc_return",)
_OUTCOME_SCALAR_FIELDS = (
    "event_id", "horizon_hours", "status", "state", "symbol", "signal_close",
    "outcome_sha256", "forward_config_sha256",
)
_EVENT_FIELDS = (
    "event_id", "event_sha256", "symbol", "exchange_symbol", "state", "score",
    "signal_close", "next_bar_open_time", "source_report_sha256",
    "source_universe_sha256", "source_data_sha256", "forward_config_sha256",
    # regime / episode 是嵌套结构，且会被逐字写进 summary 与新 outcome，
    # 所以整块保留、不做二级投影。
    "regime", "episode",
)


class _ProjectedOutcomeMetrics(_ProjectedMapping):
    __slots__ = ()
    _KEPT = frozenset(_OUTCOME_METRIC_FIELDS)
    _WHAT = "outcome.metrics"


class _ProjectedOutcomeBenchmark(_ProjectedMapping):
    __slots__ = ()
    _KEPT = frozenset(_OUTCOME_BENCHMARK_FIELDS)
    _WHAT = "outcome.benchmark"


class _ProjectedOutcome(_ProjectedMapping):
    __slots__ = ()
    _KEPT = frozenset(_OUTCOME_SCALAR_FIELDS) | {"metrics", "benchmark"}
    _WHAT = "outcome"


class _ProjectedEvent(_ProjectedMapping):
    __slots__ = ()
    _KEPT = frozenset(_EVENT_FIELDS)
    _WHAT = "event"


def _project_outcome(outcome: dict) -> _ProjectedOutcome:
    """把校验通过的完整 outcome 收缩成链内视图（盘上文件不变）。

    只搬**源里真实存在**的键：若补成 None，"制品缺字段"就会从原来的 KeyError
    退化成静默 None，那正是这套投影要防的形状。
    """
    projected = _ProjectedOutcome(
        (field, outcome[field]) for field in _OUTCOME_SCALAR_FIELDS if field in outcome
    )
    if "metrics" in outcome:
        metrics = outcome["metrics"]
        projected["metrics"] = (
            _ProjectedOutcomeMetrics(
                (f, metrics[f]) for f in _OUTCOME_METRIC_FIELDS if f in metrics
            )
            if isinstance(metrics, dict) else metrics
        )
    if "benchmark" in outcome:
        benchmark = outcome["benchmark"]
        projected["benchmark"] = (
            _ProjectedOutcomeBenchmark(
                (f, benchmark[f]) for f in _OUTCOME_BENCHMARK_FIELDS if f in benchmark
            )
            if isinstance(benchmark, dict) else benchmark
        )
    return projected


def _project_event(event: dict) -> _ProjectedEvent:
    """把校验通过的完整 event 收缩成链内视图（盘上文件不变，缺键语义同上）。"""
    return _ProjectedEvent((field, event[field]) for field in _EVENT_FIELDS if field in event)
def _self_hash(payload: dict, field: str) -> str:
    body = dict(payload)
    body.pop(field, None)
    return _sha256_payload(body)


def _iso_z(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_z(value: Any) -> datetime:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise CryptoRadarForwardError(f"invalid UTC timestamp: {value}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _finite_positive(value: Any, name: str) -> float:
    number = _safe_float(value)
    if number is None or number <= 0:
        raise CryptoRadarForwardError(f"{name} must be finite and positive")
    return number


def load_forward_config(
    path: Path | str = DEFAULT_FORWARD_CONFIG_PATH,
) -> tuple[dict, str]:
    try:
        config = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CryptoRadarForwardError(f"invalid forward config: {exc}") from exc
    required = {
        "schema_version", "protocol_version", "source_radar_version",
        "source_radar_config_sha256",
        "eligible_states", "horizons_hours", "entry_rule", "exit_rule",
        "bar_timeframe", "data_grace_hours", "max_gap_minutes",
        "starting_episode_cooldown_hours", "cost_model", "regime", "refresh",
        "maturity", "semantics",
    }
    missing = sorted(required - set(config))
    if missing:
        raise CryptoRadarForwardError(f"forward config missing fields: {missing}")
    if config["schema_version"] != 1:
        raise CryptoRadarForwardError("forward v1 requires schema_version=1")
    if config["protocol_version"] != "crypto_radar_forward_v1":
        raise CryptoRadarForwardError("unexpected forward protocol version")
    if not isinstance(config["source_radar_config_sha256"], str) or len(config["source_radar_config_sha256"]) != 64:
        raise CryptoRadarForwardError("source_radar_config_sha256 must be a full sha256")
    if config["bar_timeframe"] != "1h":
        raise CryptoRadarForwardError("forward v1 requires 1h bars")
    if config["entry_rule"] != "next_bar_open_after_signal_close":
        raise CryptoRadarForwardError("forward v1 entry rule is frozen")
    horizons = config["horizons_hours"]
    if horizons != sorted(set(horizons)) or not horizons:
        raise CryptoRadarForwardError("horizons_hours must be non-empty, unique and sorted")
    for horizon in horizons:
        _finite_positive(horizon, "horizon")
    if set(config["eligible_states"]) != {"starting", "watch"}:
        raise CryptoRadarForwardError("eligible states are frozen to starting/watch")
    costs = config["cost_model"]
    computed_round_trip = 2 * sum(
        _finite_positive(costs[name], f"cost_model.{name}")
        for name in ("fee_bps_per_side", "slippage_bps_per_side", "spread_bps_per_side")
    )
    if not math.isclose(computed_round_trip, float(costs["round_trip_bps"]), abs_tol=1e-9):
        raise CryptoRadarForwardError("cost_model.round_trip_bps does not match per-side costs")
    if any(config["semantics"].get(name) is not False for name in (
        "automatic_parameter_search", "champion_promotion", "account_access", "order_entry"
    )):
        raise CryptoRadarForwardError("forward v1 must remain observation-only")
    if config["semantics"].get("observation_only") is not True:
        raise CryptoRadarForwardError("forward v1 observation_only must be true")
    _finite_positive(config["refresh"].get("max_public_calls"), "refresh.max_public_calls")
    _finite_positive(config["refresh"].get("fetch_bars"), "refresh.fetch_bars")
    return config, _sha256_payload(config)


def _within(root: Path, target: Path) -> Path:
    resolved_root = root.resolve()
    resolved = target.resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise CryptoRadarForwardError(f"artifact escapes forward root: {target}") from exc
    return resolved


def _atomic_write_json(root: Path, path: Path, payload: dict) -> None:
    _within(root, path)
    if path.is_symlink():
        raise CryptoRadarForwardError(f"refusing to replace symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    _within(root, path)
    tmp = path.with_name(f".{path.name}.tmp")
    if tmp.is_symlink():
        raise CryptoRadarForwardError(f"refusing temporary symlink: {tmp}")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def _forward_root(reports_root: Path) -> Path:
    return reports_root / "automation" / FORWARD_ROOT_NAME


def _market_unavailable_path(reports_root: Path) -> Path:
    return _forward_root(reports_root) / MARKET_UNAVAILABLE_FILE


def _load_market_unavailable(reports_root: Path) -> tuple[dict, bool]:
    """Read the operational retry state; returns (state, was_reset_from_disk).

    Unreadable content resets to empty and the caller rewrites the clean file.
    This file is mutable ops state next to the rewritten summary.json, not
    immutable evidence.  Resetting on corruption only restores the retry (and
    its warning), which is the fail-safe direction; it never widens skips.
    """
    empty = {"schema_version": 1, "symbols": {}}
    path = _market_unavailable_path(reports_root)
    if not path.exists():
        return empty, False
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        symbols = state["symbols"]
        if state.get("schema_version") != 1 or not isinstance(symbols, dict):
            raise ValueError("unsupported market-unavailable schema")
        return {"schema_version": 1, "symbols": symbols}, False
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return empty, True


def _market_unavailable_view(state: dict, universe_size: int) -> dict:
    """把持久化的终态状态翻译成"本轮可信的退市集合"。

    `trusted=False` 时调用方必须当作"没有任何终态"处理：照常重试、照常告警。
    判据只用符号个数，不用比例单独判——小宇宙下比例会失真。
    """
    terminal = sorted(
        symbol for symbol, entry in (state.get("symbols") or {}).items()
        if entry.get("terminal")
    )
    limit = max(
        MARKET_UNAVAILABLE_MAX_SYMBOLS,
        int(max(int(universe_size), 0) * MARKET_UNAVAILABLE_MAX_FRACTION),
    )
    trusted = len(terminal) <= limit
    return {
        "terminal_symbols": terminal,
        "trusted": trusted,
        "limit": limit,
        "reason": None if trusted else "too_many_terminal_symbols",
    }


def _reprobe_due(entry: dict, now: datetime) -> bool:
    """终态符号是否到了本周期的单发再探测时点。"""
    last = entry.get("last_failure_at")
    if not isinstance(last, str) or not last:
        return True
    try:
        elapsed = (now - _parse_z(last)).total_seconds()
    except (ValueError, TypeError):
        return True
    return elapsed >= MARKET_UNAVAILABLE_REPROBE_HOURS * 3600


def _event_id(report_sha: str, symbol: str, forward_config_sha: str) -> str:
    return hashlib.sha256(
        f"{report_sha}\n{symbol}\n{forward_config_sha}".encode("utf-8")
    ).hexdigest()


def _event_path(reports_root: Path, event: dict) -> Path:
    close = _parse_z(event["signal_close"])
    return (
        _forward_root(reports_root)
        / "events"
        / close.strftime("%Y%m%dT%H00Z")
        / str(event["event_id"])
        / "event.json"
    )


def _outcome_path(reports_root: Path, event_id: str, horizon: int) -> Path:
    return (
        _forward_root(reports_root)
        / "outcomes"
        / event_id
        / f"{int(horizon)}h.json"
    )


def _validate_event(event: dict) -> None:
    if event.get("kind") != EVENT_KIND:
        raise CryptoRadarForwardError("unexpected event kind")
    if event.get("event_sha256") != _self_hash(event, "event_sha256"):
        raise CryptoRadarForwardError(f"event hash mismatch: {event.get('event_id')}")


def _validate_outcome(outcome: dict) -> None:
    if outcome.get("kind") != OUTCOME_KIND:
        raise CryptoRadarForwardError("unexpected outcome kind")
    if outcome.get("outcome_sha256") != _self_hash(outcome, "outcome_sha256"):
        raise CryptoRadarForwardError(
            f"outcome hash mismatch: {outcome.get('event_id')}/{outcome.get('horizon_hours')}h"
        )


def _read_immutable(path: Path, validator) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CryptoRadarForwardError(f"invalid immutable artifact {path}: {exc}") from exc
    validator(payload)
    return payload


def scan_radar_reports(reports_root: Path | str = REPORTS_DIR) -> list[dict]:
    """Read and verify all immutable S4 reports in chronological order."""
    root = Path(reports_root)
    radar_root = root / "automation" / "crypto_radar"
    reports: list[dict] = []
    if not radar_root.exists():
        return reports
    for path in sorted(radar_root.glob("20*/[0-9a-f]*/report.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CryptoRadarForwardError(f"invalid radar report {path}: {exc}") from exc
        if report.get("report_sha256") != report_sha256(report):
            raise CryptoRadarForwardError(f"radar report hash mismatch: {path}")
        reports.append(report)
    reports.sort(key=lambda item: (str(item.get("signal_bar_close")), str(item.get("report_sha256"))))
    return reports


def _regime_for_report(report: dict, config: dict) -> dict:
    btc = next((row for row in report.get("rows", []) if row.get("symbol") == "BTC/USDT"), {})
    ret = _safe_float(btc.get("return_24h"))
    realized_range = _safe_float(btc.get("realized_range_24h"))
    rules = config["regime"]
    threshold = float(rules["btc_trend_threshold_24h"])
    if ret is None:
        trend = "unknown"
    elif ret >= threshold:
        trend = "trend_up"
    elif ret <= -threshold:
        trend = "trend_down"
    else:
        trend = "range"
    if realized_range is None:
        volatility = "unknown"
    elif realized_range >= float(rules["btc_high_range_24h"]):
        volatility = "high"
    else:
        volatility = "normal"
    return {
        "trend": trend,
        "volatility": volatility,
        "btc_return_24h": ret,
        "btc_realized_range_24h": realized_range,
    }


def ingest_radar_events(
    reports: list[dict],
    *,
    reports_root: Path | str = REPORTS_DIR,
    config: dict,
    forward_config_sha: str,
    cached_events: dict[Path, dict] | None = None,
    artifact_index: CryptoForwardArtifactIndex | None = None,
) -> list[dict]:
    """Materialize deterministic immutable events for every eligible row."""
    reports_root = Path(reports_root)
    root = _forward_root(reports_root)
    eligible = set(config["eligible_states"])
    cooldown = timedelta(hours=float(config["starting_episode_cooldown_hours"]))
    last_start: dict[str, tuple[datetime, str]] = {}
    events: list[dict] = []
    for report in reports:
        if report.get("config_sha256") != config["source_radar_config_sha256"]:
            # Multiple immutable reports can legitimately coexist for an hour
            # after development trials.  S5 is bound to exactly one frozen S4
            # config and must never blend those historical trial universes.
            continue
        if report.get("radar_version") != config["source_radar_version"]:
            raise CryptoRadarForwardError(
                f"source radar version mismatch: {report.get('radar_version')}"
            )
        signal_close = _parse_z(report.get("signal_bar_close"))
        regime = _regime_for_report(report, config)
        for row in sorted(report.get("rows", []), key=lambda item: str(item.get("symbol"))):
            state = str(row.get("state") or "")
            if state not in eligible:
                continue
            symbol = str(row.get("symbol") or "")
            if not symbol or not row.get("data_sha256"):
                raise CryptoRadarForwardError(
                    f"eligible row lacks symbol/data hash: {report.get('report_sha256')}"
                )
            event_id = _event_id(report["report_sha256"], symbol, forward_config_sha)
            is_episode_start = False
            episode_id = None
            if state == "starting":
                prior = last_start.get(symbol)
                if prior is None or signal_close - prior[0] > cooldown:
                    episode_id = event_id
                    is_episode_start = True
                else:
                    episode_id = prior[1]
                last_start[symbol] = (signal_close, episode_id)
            funding = _safe_float(row.get("funding_rate"))
            crowded = (
                funding is not None
                and abs(funding) >= float(config["regime"]["funding_crowded_abs"])
            )
            event = {
                "schema_version": 1,
                "kind": EVENT_KIND,
                "event_id": event_id,
                "symbol": symbol,
                "exchange_symbol": str(row.get("exchange_symbol") or symbol),
                "state": state,
                "signal_close": _iso_z(signal_close),
                "next_bar_open_time": _iso_z(signal_close),
                "source_report_sha256": report["report_sha256"],
                "source_radar_config_sha256": report.get("config_sha256"),
                "source_universe_sha256": report.get("universe_sha256"),
                "source_data_sha256": row.get("data_sha256"),
                "source_scoring_code_sha256": report.get("scoring_code_sha256"),
                "forward_config_sha256": forward_config_sha,
                "score": _safe_float(row.get("score")),
                "score_components": row.get("score_components") or {},
                "signal_snapshot": {
                    name: row.get(name) for name in (
                        "close", "return_1h", "return_4h", "return_24h",
                        "relative_btc_24h", "volume_ratio", "volatility_release",
                        "breakout_pct", "quote_volume_usdt_24h", "spread_bps",
                        "funding_rate", "open_interest_value", "open_interest_change",
                    )
                },
                "regime": {
                    **regime,
                    "funding_crowded": crowded,
                },
                "episode": {
                    "episode_id": episode_id,
                    "is_starting_episode_start": is_episode_start,
                    "cooldown_hours": config["starting_episode_cooldown_hours"],
                },
                "horizons_hours": list(config["horizons_hours"]),
                "entry_rule": config["entry_rule"],
                "exit_rule": config["exit_rule"],
                "cost_model": config["cost_model"],
                "observation_only": True,
                "account_access": False,
                "order_entry": False,
            }
            event["event_sha256"] = _self_hash(event, "event_sha256")
            path = _event_path(reports_root, event)
            if path.exists():
                cached = (cached_events or {}).get(path)
                if cached is not None:
                    if cached.get("event_sha256") != event["event_sha256"]:
                        raise CryptoRadarForwardError(f"immutable event conflict: {event_id}")
                    event = cached
                else:
                    existing = _read_immutable(path, _validate_event)
                    if existing != event:
                        raise CryptoRadarForwardError(f"immutable event conflict: {event_id}")
                    event = existing
                    if artifact_index is not None:
                        projected = _project_event(event)
                        artifact_index.record_new(
                            kind="event", path=path, payload=event, projected=projected,
                            hash_field="event_sha256",
                        )
                        event = projected
            else:
                _atomic_write_json(root, path, event)
                projected = _project_event(event)
                if artifact_index is not None:
                    artifact_index.record_new(
                        kind="event", path=path, payload=event, projected=projected,
                        hash_field="event_sha256",
                    )
                event = projected
            if not isinstance(event, _ProjectedEvent):
                # 冲突比对与落盘都用完整制品；只有留在内存里的那份被收缩。
                event = _project_event(event)
            events.append(event)
    return events


def scan_events(reports_root: Path | str = REPORTS_DIR) -> list[dict]:
    root = _forward_root(Path(reports_root))
    if not root.exists():
        return []
    events = [
        _project_event(_read_immutable(path, _validate_event))
        for path in sorted((root / "events").glob("20*/*/event.json"))
    ] if (root / "events").exists() else []
    events.sort(key=lambda item: (item["signal_close"], item["symbol"], item["event_id"]))
    return events


def scan_outcomes(reports_root: Path | str = REPORTS_DIR) -> list[dict]:
    root = _forward_root(Path(reports_root))
    if not (root / "outcomes").exists():
        return []
    outcomes = [
        _project_outcome(_read_immutable(path, _validate_outcome))
        for path in sorted((root / "outcomes").glob("[0-9a-f]*/[0-9]*h.json"))
    ]
    outcomes.sort(key=lambda item: (item["signal_close"], item["symbol"], item["horizon_hours"]))
    return outcomes


def _read_cache(data_root: Path, exchange_id: str, symbol: str) -> pd.DataFrame:
    path = _cache_path(data_root, exchange_id, symbol)
    if not path.exists():
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    try:
        frame = pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001 local evidence boundary
        raise CryptoRadarForwardError(f"unreadable radar cache {path}: {exc}") from exc
    if frame.empty:
        return frame
    frame.index = pd.to_datetime(frame.index, utc=True).tz_localize(None)
    return frame.sort_index()


def _cache_last_close(frame: pd.DataFrame) -> datetime | None:
    if frame.empty:
        return None
    return frame.index[-1].to_pydatetime().replace(tzinfo=timezone.utc) + timedelta(hours=1)


def refresh_pending_caches(
    events: list[dict],
    *,
    data_root: Path | str = DATA_DIR,
    reports_root: Path | str = REPORTS_DIR,
    config: dict,
    now: datetime,
    exchange=None,
) -> dict:
    """Bounded refresh for matured events that left the current Top20 universe."""
    data_root = Path(data_root)
    reports_root = Path(reports_root)
    cutoff = signal_bar_close(now)
    max_horizon = max(int(value) for value in config["horizons_hours"])
    required: dict[str, tuple[str, datetime]] = {}
    for event in events:
        due = _parse_z(event["signal_close"]) + timedelta(hours=max_horizon)
        if due > cutoff:
            due = cutoff
        symbol = event["symbol"]
        previous = required.get(symbol)
        if previous is None or due > previous[1]:
            required[symbol] = (event["exchange_symbol"], due)
    if events and "BTC/USDT" not in required:
        required["BTC/USDT"] = ("BTC/USDT:USDT", cutoff)
    unavailable_state, state_was_reset = _load_market_unavailable(reports_root)
    view = _market_unavailable_view(unavailable_state, len(required))
    terminal = set(view["terminal_symbols"]) if view["trusted"] else set()
    reprobe = {
        symbol for symbol in terminal
        if _reprobe_due(unavailable_state["symbols"].get(symbol) or {}, now)
    }
    stale: list[tuple[str, str]] = []
    skipped_unavailable: list[str] = []
    for symbol, (exchange_symbol, needed_close) in sorted(required.items()):
        if symbol in terminal and symbol not in reprobe:
            # 交易所已不存在的合约（退市等）没有可补行情，重试只会把
            # refresh_failed 变成一条永不消失的运维告警。
            skipped_unavailable.append(symbol)
            continue
        frame = _read_cache(data_root, "okx", symbol)
        if _cache_last_close(frame) is None or _cache_last_close(frame) < needed_close:
            stale.append((symbol, exchange_symbol))
    refresh_cfg = config["refresh"]
    budget = PublicRequestBudget(
        limit=int(refresh_cfg["max_public_calls"]),
        retries=int(refresh_cfg["max_retries"]),
        backoff_seconds=float(refresh_cfg["retry_backoff_seconds"]),
    )
    if stale and exchange is None:
        exchange = crypto.make_exchange("okx", timeout=int(refresh_cfg["timeout_ms"]))
    refreshed: list[str] = []
    failed: list[dict] = []
    reprobe_failed: list[dict] = []
    deferred: list[str] = []
    state_changed = False
    for symbol, exchange_symbol in stale:
        if budget.used >= budget.limit:
            deferred.append(symbol)
            continue
        try:
            rows = budget.call(
                f"forward_ohlcv:{symbol}",
                exchange.fetch_ohlcv,
                exchange_symbol,
                timeframe="1h",
                limit=int(refresh_cfg["fetch_bars"]),
            )
            fresh = _ohlcv_frame(rows)
            _merge_closed_cache(_cache_path(data_root, "okx", symbol), fresh, cutoff)
            refreshed.append(symbol)
            if symbol in unavailable_state["symbols"]:
                unavailable_state["symbols"].pop(symbol, None)
                state_changed = True
        except Exception as exc:  # noqa: BLE001 per-symbol coverage is explicit
            record = {"symbol": symbol, "error": f"{type(exc).__name__}: {str(exc)[:180]}"}
            if symbol in reprobe and type(exc).__name__ == MARKET_UNAVAILABLE_ERROR:
                # 周期再探测确认"还是下架"属于预期结果，不是新故障。记进 failed 会让
                # 每个再探测周期出现一次假黄，那只会训练人忽略真黄。
                reprobe_failed.append(record)
            else:
                failed.append(record)
            if type(exc).__name__ == MARKET_UNAVAILABLE_ERROR:
                entry = unavailable_state["symbols"].setdefault(symbol, {})
                entry["consecutive_failures"] = int(entry.get("consecutive_failures") or 0) + 1
                entry["last_failure_at"] = _iso_z(now)
                entry.setdefault("first_failure_at", entry["last_failure_at"])
                if (
                    not entry.get("terminal")
                    and entry["consecutive_failures"] >= MARKET_UNAVAILABLE_THRESHOLD
                ):
                    entry["terminal"] = True
                    entry["terminal_since"] = _iso_z(now)
                state_changed = True
    if state_changed or state_was_reset:
        unavailable_state["updated_at"] = _iso_z(now)
        _atomic_write_json(
            _forward_root(reports_root),
            _market_unavailable_path(reports_root),
            unavailable_state,
        )
    final_view = _market_unavailable_view(unavailable_state, len(required))
    return {
        "needed_symbols": len(required),
        "stale_symbols": len(stale),
        "refreshed_symbols": refreshed,
        "failed": failed,
        "deferred_budget": deferred,
        # 归属集合取"持久化的可信终态"，不取"本轮碰巧被跳过的符号"：后者会随
        # 再探测周期和 --no-refresh 这类运行模式变动，把同一份语料读成两种健康度。
        "market_unavailable_symbols": final_view["terminal_symbols"] if final_view["trusted"] else [],
        "market_unavailable_trusted": final_view["trusted"],
        "market_unavailable_distrust_reason": final_view["reason"],
        "market_unavailable_terminal_count": len(final_view["terminal_symbols"]),
        "market_unavailable_skipped": sorted(skipped_unavailable),
        "market_unavailable_reprobed": sorted(reprobe),
        "market_unavailable_reprobe_failed": reprobe_failed,
        "request_budget": budget.summary(),
    }


def _idle_refresh_result(reports_root: Path, events: list[dict]) -> dict:
    """不补采时的 refresh 结果：零请求，但退市归属仍按持久化状态读。

    只读，不写状态文件——一次 `--no-refresh` 的诊断运行不该改运维状态。归属若
    改成空集，同一份语料会在"小时链"与"--no-refresh"两种模式下给出不同健康度。
    """
    state, _ = _load_market_unavailable(Path(reports_root))
    view = _market_unavailable_view(state, len({event["symbol"] for event in events}))
    return {
        "needed_symbols": 0,
        "stale_symbols": 0,
        "refreshed_symbols": [],
        "failed": [],
        "deferred_budget": [],
        "market_unavailable_symbols": view["terminal_symbols"] if view["trusted"] else [],
        "market_unavailable_trusted": view["trusted"],
        "market_unavailable_distrust_reason": view["reason"],
        "market_unavailable_terminal_count": len(view["terminal_symbols"]),
        "market_unavailable_skipped": [],
        "market_unavailable_reprobed": [],
        "market_unavailable_reprobe_failed": [],
        "request_budget": {"limit": 0, "used": 0, "remaining": 0, "failed_calls": 0, "calls": []},
    }


def _exact_path(frame: pd.DataFrame, start: datetime, horizon: int) -> pd.DataFrame:
    start_naive = start.astimezone(timezone.utc).replace(tzinfo=None)
    wanted = pd.date_range(start=start_naive, periods=horizon, freq="h")
    if frame.empty:
        return frame.reindex(wanted)
    return frame.reindex(wanted)


def _path_metrics(frame: pd.DataFrame, start: datetime, horizon: int, one_side_bps: float) -> dict | None:
    path = _exact_path(frame, start, horizon)
    required = ["open", "high", "low", "close"]
    if len(path) != horizon or path[required].isna().any(axis=None):
        return None
    entry_raw = float(path.iloc[0]["open"])
    exit_raw = float(path.iloc[-1]["close"])
    if entry_raw <= 0 or exit_raw <= 0:
        return None
    entry_cost = entry_raw * (1 + one_side_bps / 10_000)
    exit_cost = exit_raw * (1 - one_side_bps / 10_000)
    gross = exit_raw / entry_raw - 1
    net = exit_cost / entry_cost - 1
    return {
        "entry_price_raw": entry_raw,
        "exit_price_raw": exit_raw,
        "entry_price_after_cost": entry_cost,
        "exit_price_after_cost": exit_cost,
        "gross_return": gross,
        "net_return": net,
        "mfe": float(path["high"].max()) / entry_raw - 1,
        "mae": float(path["low"].min()) / entry_raw - 1,
        "max_adverse_move": float(path["low"].min()) / entry_raw - 1,
        "observed_bars": horizon,
        "expected_bars": horizon,
    }


def compute_outcomes(
    events: list[dict],
    *,
    reports_root: Path | str = REPORTS_DIR,
    data_root: Path | str = DATA_DIR,
    config: dict,
    forward_config_sha: str,
    now: datetime,
    cached_outcomes: dict[Path, dict] | None = None,
    artifact_index: CryptoForwardArtifactIndex | None = None,
) -> list[dict]:
    """Finalize newly matured horizon artifacts without rewriting old ones."""
    reports_root = Path(reports_root)
    data_root = Path(data_root)
    root = _forward_root(reports_root)
    as_of = signal_bar_close(now)
    grace = timedelta(hours=float(config["data_grace_hours"]))
    one_side_bps = float(config["cost_model"]["round_trip_bps"]) / 2
    frames: dict[str, pd.DataFrame] = {}
    for symbol in sorted({event["symbol"] for event in events} | ({"BTC/USDT"} if events else set())):
        frames[symbol] = _read_cache(data_root, "okx", symbol)
    by_report: dict[str, list[dict]] = {}
    for event in events:
        by_report.setdefault(event["source_report_sha256"], []).append(event)
    outcomes: list[dict] = []
    for event in events:
        start = _parse_z(event["next_bar_open_time"])
        for raw_horizon in config["horizons_hours"]:
            horizon = int(raw_horizon)
            path = _outcome_path(reports_root, event["event_id"], horizon)
            if path.exists():
                cached = (cached_outcomes or {}).get(path)
                if cached is not None:
                    outcomes.append(cached)
                else:
                    # 无索引/索引刚好错过该文件时仍走原来的完整校验路径。
                    full = _read_immutable(path, _validate_outcome)
                    projected = _project_outcome(full)
                    if artifact_index is not None:
                        artifact_index.record_new(
                            kind="outcome", path=path, payload=full, projected=projected,
                            hash_field="outcome_sha256",
                        )
                    outcomes.append(projected)
                continue
            due = start + timedelta(hours=horizon)
            if as_of < due:
                continue
            metrics = _path_metrics(frames[event["symbol"]], start, horizon, one_side_bps)
            btc_metrics = _path_metrics(frames.get("BTC/USDT", pd.DataFrame()), start, horizon, 0.0)
            market_values: list[float] = []
            for peer in by_report[event["source_report_sha256"]]:
                peer_metrics = _path_metrics(frames[peer["symbol"]], start, horizon, 0.0)
                if peer_metrics is not None:
                    market_values.append(float(peer_metrics["gross_return"]))
            missing_reasons: list[str] = []
            if metrics is None:
                missing_reasons.append("symbol_path_incomplete")
            if btc_metrics is None:
                missing_reasons.append("btc_benchmark_incomplete")
            if (metrics is None or btc_metrics is None) and as_of < due + grace:
                continue
            status = "mature" if metrics is not None else "missing_data"
            gross = float(metrics["gross_return"]) if metrics else None
            market_mean = sum(market_values) / len(market_values) if market_values else None
            outcome = {
                "schema_version": 1,
                "kind": OUTCOME_KIND,
                "event_id": event["event_id"],
                "event_sha256": event["event_sha256"],
                "symbol": event["symbol"],
                "state": event["state"],
                "signal_close": event["signal_close"],
                "entry_time": _iso_z(start),
                "due_time": _iso_z(due),
                "evaluation_as_of": _iso_z(as_of),
                "horizon_hours": horizon,
                "status": status,
                "forward_config_sha256": forward_config_sha,
                "source_report_sha256": event["source_report_sha256"],
                "source_universe_sha256": event["source_universe_sha256"],
                "source_data_sha256": event["source_data_sha256"],
                "entry_rule": config["entry_rule"],
                "exit_rule": config["exit_rule"],
                "cost_model": config["cost_model"],
                "metrics": metrics,
                "benchmark": {
                    "btc_gross_return": (
                        float(btc_metrics["gross_return"]) if btc_metrics is not None else None
                    ),
                    "relative_btc_return": (
                        gross - float(btc_metrics["gross_return"])
                        if gross is not None and btc_metrics is not None else None
                    ),
                    "market_equal_weight_gross_return": market_mean,
                    "relative_market_return": (
                        gross - market_mean if gross is not None and market_mean is not None else None
                    ),
                    "market_symbols_available": len(market_values),
                    "market_symbols_expected": len(by_report[event["source_report_sha256"]]),
                },
                "coverage": {
                    "symbol_complete": metrics is not None,
                    "btc_complete": btc_metrics is not None,
                    "market_complete_ratio": (
                        len(market_values) / len(by_report[event["source_report_sha256"]])
                        if by_report[event["source_report_sha256"]] else 0.0
                    ),
                    "missing_reasons": missing_reasons,
                },
                "regime": event["regime"],
                "episode": event["episode"],
                "observation_only": True,
                "alpha_validated": False,
                "champion_promotion": False,
                "account_access": False,
                "order_entry": False,
            }
            outcome["outcome_sha256"] = _self_hash(outcome, "outcome_sha256")
            _atomic_write_json(root, path, outcome)
            projected = _project_outcome(outcome)
            if artifact_index is not None:
                artifact_index.record_new(
                    kind="outcome", path=path, payload=outcome, projected=projected,
                    hash_field="outcome_sha256",
                )
            outcomes.append(projected)
    outcomes.sort(key=lambda item: (item["signal_close"], item["symbol"], item["horizon_hours"]))
    return outcomes


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _aggregate_slice(outcomes: list[dict]) -> dict:
    mature = [item for item in outcomes if item.get("status") == "mature" and item.get("metrics")]
    net = [float(item["metrics"]["net_return"]) for item in mature]
    rel_btc = [
        float(item["benchmark"]["relative_btc_return"])
        for item in mature if item.get("benchmark", {}).get("relative_btc_return") is not None
    ]
    mfe = [float(item["metrics"]["mfe"]) for item in mature]
    mae = [float(item["metrics"]["mae"]) for item in mature]
    clusters: dict[str, list[float]] = {}
    for item in mature:
        clusters.setdefault(item["signal_close"], []).append(float(item["metrics"]["net_return"]))
    cluster_returns = [_mean(values) for values in clusters.values()]
    return {
        "n": len(mature),
        "signal_time_clusters": len(clusters),
        "mean_net_return": _mean(net),
        "median_net_return": median(net) if net else None,
        "positive_rate": sum(value > 0 for value in net) / len(net) if net else None,
        "mean_relative_btc_return": _mean(rel_btc),
        "mean_mfe": _mean(mfe),
        "mean_mae": _mean(mae),
        "cluster_mean_net_return": _mean([value for value in cluster_returns if value is not None]),
        "descriptive_only": True,
        "alpha_validated": False,
    }


def _build_reliability(
    events: list[dict],
    outcomes: list[dict],
    *,
    horizons: list[int],
    config: dict,
    refresh: dict,
    source_reports: dict,
    now: datetime,
) -> dict:
    """Build operational closure facts without changing the frozen signal protocol."""
    current_close = signal_bar_close(now)
    expected_keys = {
        (event["event_id"], horizon)
        for event in events
        for horizon in horizons
    }
    outcome_keys = [
        (item["event_id"], int(item["horizon_hours"]))
        for item in outcomes
    ]
    outcome_key_set = set(outcome_keys)
    artifact_count_consistent = (
        len(outcome_keys) == len(outcome_key_set)
        and outcome_key_set.issubset(expected_keys)
    )
    grace = timedelta(hours=float(config["data_grace_hours"]))
    overdue_pending = 0
    for event in events:
        start = _parse_z(event["next_bar_open_time"])
        for horizon in horizons:
            if (event["event_id"], horizon) in outcome_key_set:
                continue
            if current_close >= start + timedelta(hours=horizon) + grace:
                overdue_pending += 1

    latest_source = source_reports.get("latest_signal_close")
    if latest_source is None and events:
        latest_source = max(event["signal_close"] for event in events)
    source_signal_age_hours: float | None = None
    if latest_source is not None:
        source_signal_age_hours = round(
            (current_close - _parse_z(latest_source)).total_seconds() / 3600,
            1,
        )

    permanent_missing_total = sum(item.get("status") == "missing_data" for item in outcomes)
    # 退市（market-unavailable）符号的永久缺失是已定案的事实披露，不是可行动的
    # 运维降级：告警只挂在仍有补救可能的缺失上，总数照报不遮掩。
    market_unavailable_trusted = bool(refresh.get("market_unavailable_trusted", True))
    unavailable_symbols = (
        set(refresh.get("market_unavailable_symbols") or []) if market_unavailable_trusted else set()
    )
    permanent_missing_unavailable = sum(
        item.get("status") == "missing_data" and item.get("symbol") in unavailable_symbols
        for item in outcomes
    )
    permanent_missing_actionable = permanent_missing_total - permanent_missing_unavailable
    refresh_failed = len(refresh.get("failed") or [])
    refresh_deferred = len(refresh.get("deferred_budget") or [])
    alerts: list[dict] = []

    def add(severity: str, code: str, count: int, message: str) -> None:
        alerts.append({
            "severity": severity,
            "code": code,
            "count": int(count),
            "message": message,
        })

    if not artifact_count_consistent:
        add("error", "forward_artifact_count_mismatch", 1, "事件与结果制品数量无法闭合")
    if overdue_pending:
        add("error", "forward_outcomes_overdue", overdue_pending, "到期结果超过数据宽限期仍未结算")
    if source_signal_age_hours is not None and source_signal_age_hours < 0:
        add("error", "source_radar_signal_from_future", 1, "上游雷达信号时间晚于当前闭合小时")
    elif (
        source_signal_age_hours is not None
        and source_signal_age_hours > MAX_SOURCE_SIGNAL_LAG_HOURS
    ):
        add("warning", "source_radar_stale", 1, "上游启动雷达已超过两小时没有新信号报告")
    if permanent_missing_actionable:
        add(
            "warning",
            "forward_permanent_missing",
            permanent_missing_actionable,
            "部分到期结果已永久标记为数据缺失",
        )
    if refresh_failed:
        add("warning", "forward_refresh_failed", refresh_failed, "部分公开行情补取失败，将按冻结规则重试或记缺失")
    if refresh_deferred:
        add("warning", "forward_refresh_budget_deferred", refresh_deferred, "部分行情补取因公开请求预算延后")
    if not market_unavailable_trusted:
        # 静默跳过的前提已经不成立：宁可吵，也不要在补采链整体死亡时页面全绿。
        add(
            "warning",
            "forward_market_unavailable_implausible",
            int(refresh.get("market_unavailable_terminal_count") or 0),
            "标记为已下架的合约过多，已停止按退市处理并恢复重试",
        )
    elif unavailable_symbols:
        # info 不参与 status 判定：退市是既成事实披露，不是可行动的运维降级；
        # 但它必须在页面上留一行，否则"缺数据不告警"会变成完全看不见。
        add(
            "info",
            "forward_market_unavailable",
            len(unavailable_symbols),
            "部分合约已从交易所下架，其缺失结果按事实披露并停止重试",
        )

    severities = {item["severity"] for item in alerts}
    if "error" in severities:
        status = "failed"
    elif "warning" in severities:
        status = "degraded"
    elif events:
        status = "healthy"
    else:
        status = "not_started"
    return {
        "status": status,
        "artifact_count_consistent": artifact_count_consistent,
        "expected_outcomes": len(expected_keys),
        "accounted_outcomes": len(outcome_keys),
        "overdue_pending": overdue_pending,
        "source_signal_age_hours": source_signal_age_hours,
        "max_source_lag_hours": MAX_SOURCE_SIGNAL_LAG_HOURS,
        "permanent_missing": permanent_missing_total,
        "permanent_missing_actionable": permanent_missing_actionable,
        "permanent_missing_market_unavailable": permanent_missing_unavailable,
        "market_unavailable_symbols": sorted(unavailable_symbols),
        "market_unavailable_trusted": market_unavailable_trusted,
        "refresh_failed_symbols": refresh_failed,
        "refresh_deferred_symbols": refresh_deferred,
        "alerts": alerts,
    }


def build_forward_summary(
    events: list[dict],
    outcomes: list[dict],
    *,
    config: dict,
    forward_config_sha: str,
    refresh: dict,
    source_reports: dict,
    now: datetime,
) -> dict:
    outcome_index = {
        (item["event_id"], int(item["horizon_hours"])): item for item in outcomes
    }
    horizons = [int(value) for value in config["horizons_hours"]]
    signal_closes = sorted({event["signal_close"] for event in events})
    calendar_dates = sorted({event["signal_close"][:10] for event in events})
    starting = [event for event in events if event["state"] == "starting"]
    episode_starts = [
        event for event in starting if event.get("episode", {}).get("is_starting_episode_start")
    ]
    first = _parse_z(signal_closes[0]) if signal_closes else None
    last = _parse_z(signal_closes[-1]) if signal_closes else None
    current_close = signal_bar_close(now)
    span_hours = max((current_close - first).total_seconds() / 3600, 0.0) if first else 0.0
    maturity_cfg = config["maturity"]
    gates = {
        "pipeline_health_48h": span_hours >= float(maturity_cfg["pipeline_health_hours"]),
        "preliminary": (
            len(calendar_dates) >= int(maturity_cfg["preliminary_min_calendar_days"])
            and len(episode_starts) >= int(maturity_cfg["preliminary_min_starting_episodes"])
        ),
        "formal": (
            len(calendar_dates) >= int(maturity_cfg["formal_min_calendar_days"])
            and len(episode_starts) >= int(maturity_cfg["formal_min_starting_episodes"])
        ),
        "preferred": (
            len(calendar_dates) >= int(maturity_cfg["preferred_min_calendar_days"])
            and len(episode_starts) >= int(maturity_cfg["preferred_min_starting_episodes"])
        ),
    }
    if not events:
        maturity_status = "not_started"
    elif not gates["pipeline_health_48h"]:
        maturity_status = "pipeline_warmup"
    elif not episode_starts:
        maturity_status = "collecting_no_starting_events"
    elif not gates["preliminary"]:
        maturity_status = "collecting"
    elif not gates["formal"]:
        maturity_status = "preliminary_facts_only"
    elif not gates["preferred"]:
        maturity_status = "formal_sample_ready"
    else:
        maturity_status = "preferred_sample_ready"
    reliability = _build_reliability(
        events,
        outcomes,
        horizons=horizons,
        config=config,
        refresh=refresh,
        source_reports=source_reports,
        now=now,
    )
    per_horizon: dict[str, dict] = {}
    for horizon in horizons:
        horizon_outcomes = [item for item in outcomes if int(item["horizon_hours"]) == horizon]
        per_horizon[str(horizon)] = {
            "all": _aggregate_slice(horizon_outcomes),
            "starting": _aggregate_slice([item for item in horizon_outcomes if item["state"] == "starting"]),
            "watch": _aggregate_slice([item for item in horizon_outcomes if item["state"] == "watch"]),
            "missing_data": sum(item.get("status") == "missing_data" for item in horizon_outcomes),
            "pending": sum((event["event_id"], horizon) not in outcome_index for event in events),
        }
    ordered_events = sorted(
        events,
        key=lambda item: (
            item["signal_close"],
            item["state"] == "starting",
            float(item.get("score") or -1),
            item["symbol"],
        ),
        reverse=True,
    )
    recent_events = ordered_events[:20]
    matured_event_ids = {
        item["event_id"] for item in outcomes if item.get("status") == "mature"
    }
    recent_ids = {event["event_id"] for event in recent_events}
    recent_events.extend(
        event for event in ordered_events
        if event["event_id"] in matured_event_ids and event["event_id"] not in recent_ids
    )
    recent_events = recent_events[:30]
    recent: list[dict] = []
    for event in recent_events:
        states = {}
        for horizon in horizons:
            outcome = outcome_index.get((event["event_id"], horizon))
            states[str(horizon)] = {
                "status": outcome.get("status") if outcome else "pending",
                "net_return": (
                    outcome.get("metrics", {}).get("net_return")
                    if outcome and outcome.get("metrics") else None
                ),
                "relative_btc_return": (
                    outcome.get("benchmark", {}).get("relative_btc_return") if outcome else None
                ),
                "mfe": (
                    outcome.get("metrics", {}).get("mfe")
                    if outcome and outcome.get("metrics") else None
                ),
                "mae": (
                    outcome.get("metrics", {}).get("mae")
                    if outcome and outcome.get("metrics") else None
                ),
            }
        recent.append({
            "event_id": event["event_id"],
            "symbol": event["symbol"],
            "state": event["state"],
            "score": event["score"],
            "signal_close": event["signal_close"],
            "regime": event["regime"],
            "is_starting_episode_start": event["episode"]["is_starting_episode_start"],
            "horizons": states,
        })
    summary = {
        "schema_version": 1,
        "kind": SUMMARY_KIND,
        "status": "ok" if events else "empty",
        "generated_at": _iso_z(now),
        "forward_config_sha256": forward_config_sha,
        "protocol_version": config["protocol_version"],
        "horizons_hours": horizons,
        "cost_model": config["cost_model"],
        "ledger": {
            "kind": "immutable_event_artifacts",
            "events": len(events),
            "starting_events": len(starting),
            "watch_events": len(events) - len(starting),
            "starting_episode_starts": len(episode_starts),
            "signal_time_clusters": len(signal_closes),
            "calendar_days": len(calendar_dates),
            "first_signal_close": _iso_z(first) if first else None,
            "last_signal_close": _iso_z(last) if last else None,
            "span_hours": round(span_hours, 1),
        },
        "outcomes": {
            "artifacts": len(outcomes),
            "mature": sum(item.get("status") == "mature" for item in outcomes),
            "missing_data": sum(item.get("status") == "missing_data" for item in outcomes),
            "pending": len(events) * len(horizons) - len(outcomes),
        },
        "maturity": {
            "status": maturity_status,
            "gates": gates,
            "requirements": maturity_cfg,
            "calendar_days": len(calendar_dates),
            "starting_episode_starts": len(episode_starts),
            "alpha_validated": False,
            "conclusion": None,
        },
        "per_horizon": per_horizon,
        "recent_events": recent,
        "refresh": refresh,
        "source_reports": source_reports,
        "reliability": reliability,
        "source_artifacts": {
            "event_count": len(events),
            "event_set_sha256": _sha256_payload({
                "hashes": sorted(event["event_sha256"] for event in events)
            }),
            "outcome_count": len(outcomes),
            "outcome_set_sha256": _sha256_payload({
                "hashes": sorted(item["outcome_sha256"] for item in outcomes)
            }),
        },
        "semantics": config["semantics"],
        "observation_only": True,
        "automatic_parameter_search": False,
        "alpha_validated": False,
        "champion_promotion": False,
        "account_access": False,
        "order_entry": False,
    }
    summary["summary_sha256"] = _self_hash(summary, "summary_sha256")
    return summary


def update_crypto_radar_forward(
    *,
    config_path: Path | str = DEFAULT_FORWARD_CONFIG_PATH,
    reports_root: Path | str = REPORTS_DIR,
    data_root: Path | str = DATA_DIR,
    now: datetime | None = None,
    exchange=None,
    refresh_caches: bool = True,
    use_artifact_index: bool = True,
) -> dict:
    """Ingest all reports, backfill pending bars, finalize outcomes and aggregate."""
    config, config_sha = load_forward_config(config_path)
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    current = current.astimezone(timezone.utc)
    reports_root = Path(reports_root)
    reports = scan_radar_reports(reports_root)
    matched_reports = [
        report for report in reports
        if report.get("config_sha256") == config["source_radar_config_sha256"]
    ]
    latest_matching_signal_close = max(
        (str(report.get("signal_bar_close") or "") for report in matched_reports),
        default=None,
    )
    if reports:
        latest_close = max(str(report.get("signal_bar_close") or "") for report in reports)
        latest_reports = [
            report for report in reports if str(report.get("signal_bar_close") or "") == latest_close
        ]
        if not any(
            report.get("config_sha256") == config["source_radar_config_sha256"]
            for report in latest_reports
        ):
            raise CryptoRadarForwardError(
                "latest radar close has no report matching frozen source config"
            )
    def run_with_index(index: CryptoForwardArtifactIndex | None) -> tuple[list[dict], dict, list[dict]]:
        root = _forward_root(reports_root)
        cached_events = (
            index.prime(
                kind="event",
                paths=sorted((root / "events").glob("20*/*/event.json"))
                if (root / "events").exists() else [],
                reader=lambda path: _read_immutable(path, _validate_event),
                projector=_project_event,
                hash_field="event_sha256",
            )
            if index is not None else None
        )
        cached_outcomes = (
            index.prime(
                kind="outcome",
                paths=sorted((root / "outcomes").glob("[0-9a-f]*/[0-9]*h.json"))
                if (root / "outcomes").exists() else [],
                reader=lambda path: _read_immutable(path, _validate_outcome),
                projector=_project_outcome,
                hash_field="outcome_sha256",
            )
            if index is not None else None
        )
        indexed_events = ingest_radar_events(
            reports,
            reports_root=reports_root,
            config=config,
            forward_config_sha=config_sha,
            cached_events=cached_events,
            artifact_index=index,
        )
        indexed_refresh = (
            refresh_pending_caches(
                indexed_events,
                data_root=data_root,
                reports_root=reports_root,
                config=config,
                now=current,
                exchange=exchange,
            )
            if refresh_caches else _idle_refresh_result(reports_root, indexed_events)
        )
        indexed_outcomes = compute_outcomes(
            indexed_events,
            reports_root=reports_root,
            data_root=data_root,
            config=config,
            forward_config_sha=config_sha,
            now=current,
            cached_outcomes=cached_outcomes,
            artifact_index=index,
        )
        return indexed_events, indexed_refresh, indexed_outcomes

    try:
        if use_artifact_index:
            with CryptoForwardArtifactIndex(_forward_root(reports_root)) as artifact_index:
                events, refresh, outcomes = run_with_index(artifact_index)
        else:
            events, refresh, outcomes = run_with_index(None)
    except CryptoForwardArtifactIndexError as exc:
        raise CryptoRadarForwardError(f"derived forward artifact index failed: {exc}") from exc
    summary = build_forward_summary(
        events,
        outcomes,
        config=config,
        forward_config_sha=config_sha,
        refresh=refresh,
        source_reports={
            "verified_total": len(reports),
            "matched_frozen_config": len(matched_reports),
            "ignored_other_config": len(reports) - len(matched_reports),
            "source_radar_config_sha256": config["source_radar_config_sha256"],
            "latest_signal_close": latest_matching_signal_close,
        },
        now=current,
    )
    root = _forward_root(reports_root)
    _atomic_write_json(root, root / "summary.json", summary)
    # The statistical protocol is a separate frozen artifact: rebuilding its
    # readiness projection cannot alter this forward config hash or event IDs.
    # The already-verified in-memory populations are handed over so the
    # analysis step does not re-scan (and double) the whole ledger.
    from quantbox.market.crypto_radar_forward_analysis import update_forward_analysis

    update_forward_analysis(
        reports_root=reports_root, now=current, events=events, outcomes=outcomes
    )
    return summary


def read_forward_summary(reports_root: Path | str = REPORTS_DIR) -> dict | None:
    """Read and verify the derived summary without network or filesystem writes."""
    path = _forward_root(Path(reports_root)) / "summary.json"
    if not path.exists():
        return None
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CryptoRadarForwardError(f"invalid forward summary: {exc}") from exc
    if summary.get("kind") != SUMMARY_KIND:
        raise CryptoRadarForwardError("unexpected forward summary kind")
    if summary.get("summary_sha256") != _self_hash(summary, "summary_sha256"):
        raise CryptoRadarForwardError("forward summary hash mismatch")
    return summary
