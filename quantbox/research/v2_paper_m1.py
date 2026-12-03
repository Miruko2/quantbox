"""M1 paper forward test (protocols/paper_m1_v1.json): ledger, reads and the one verdict.

The user asked on 2026-09-28 to paper-trade the best strategy the project had blocked.
That is M1 (OI deleveraging reversal): the only look in the global ledger whose deflated
Sharpe passed at the global N, blocked for tail risk (102 liquidations at 5x) and an
unconfirmed mechanism.  This module runs the frozen rule on data that arrived after the
rule was frozen and keeps score, under a protocol committed before the first read.

A read (`run_paper_read(confirm=True)`) goes in this order and refuses at the first
failure:

1. the protocol file is the committed pre-registration (canonical sha pinned below) and
   the spec is the one the protocol names (M1_FORMAL_SPEC);
2. the paper ledger's hash chain verifies, no verdict exists, the evaluation modules have
   no uncommitted changes, and the paper corpus covers hours after the start;
3. `register` (first read only) and `read_open` are appended - before anything past
   HISTORY_END is joined and before any signal or return exists;
4. a PaperForwardGrant bound to that entry lets the unchanged PIT join run to as_of; its
   rows up to the registration boundary (HISTORY_END 2026-07-12, the frozen v1 join's
   end) must equal the frozen v1 join, column by column;
5. the frozen signal builder runs continuously from the spec's window start; only signals
   entering inside (start, end] are kept and only those whose exit has happened are
   settled, by the execution shell's own M1 functions, at 5x (primary) and 1x (secondary);
6. the artifact is written and `read_result` appended; in the final read (data covering
   the whole membership) the one `verdict` follows.  Any error after step 3 appends
   `read_failure`: the read still counts.

Paper reads are forward reads under this protocol.  They are logged here, not in the look
log (which covers history-scope backtests), and they settle no historical trade.

Nothing here places an order, holds a key or talks to an account.
"""
from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbox.core.hashing import sha256_bytes, sha256_file
from quantbox.core.provenance import SOURCE_RELEASE_DIR, UNKNOWN_COMMIT, resolve_code_commit
from quantbox.data.perpetual import _atomic_write_bytes, _atomic_write_json, _atomic_write_parquet
from quantbox.live.process_lock import AlreadyRunningError, ProcessLock
from quantbox.paths import REPORTS_DIR, ROOT
from quantbox.research import v2_paper_data as paper_data
from quantbox.research.binance_metrics_m1 import (
    M1_FORMAL_SPEC,
    build_m1_signal_frame,
    load_m1_pit_panel,
)
from quantbox.research.binance_metrics_v3_join import (
    DEFAULT_JOIN_PATH,
    JOIN_COLUMNS,
    PaperForwardGrant,
    build_pit_join,
)
from quantbox.research.v2_execution_shell import (
    SignalEvent,
    apply_unstopped_liquidation_execution,
    backtest_config_for_spec,
    m1_signal_rows_to_events,
    settle_event,
    settle_funding,
)
from quantbox.research.v2_trial_ledger import deflated_sharpe
from quantbox.research.v2_validation_channel import document_sha256

PROTOCOL_PATH = Path(__file__).resolve().parent / "protocols" / "paper_m1_v1.json"
PROTOCOL_ID = "paper_m1_v1"
PROTOCOL_KIND = "v2_paper_forward_test_protocol"
# Canonical sha256 (document_sha256) of the protocol committed in 02b33ed, before any read.
PROTOCOL_SHA256 = "28564616e18e92d93afe1f2093679527779e1d33371346e63f4ad709b8ae50df"

ENTRY_KIND = "v2_paper_ledger_entry"
# Genesis of the chain.  Changing it declares every existing chain void, so it is frozen.
CHAIN_DOMAIN = "v2_paper_ledger/chain/v1"
ENTRY_TYPES = ("register", "read_open", "read_result", "read_failure", "verdict")
DEFAULT_LEDGER_PATH = REPORTS_DIR / "v2_paper_ledger.jsonl"
DEFAULT_ARTIFACT_DIR = REPORTS_DIR / "v2_paper" / "m1"
DEFAULT_V1_JOIN_PATH = DEFAULT_JOIN_PATH
PAPER_JOIN_RELPATH = Path("pit") / "binance_metrics_okx_pit_paper.parquet"
# HISTORY_END when this protocol was registered, and the end of the frozen v1 join it
# checks against.  Pinned here so a scheduled advance of HISTORY_END (2027-01-01 onward)
# does not change what a paper read compares.
REGISTRATION_BOUNDARY = pd.Timestamp("2026-07-12")
LOCK_TIMEOUT_SECONDS = 30.0
HOUR = pd.Timedelta(hours=1)
LIQUIDATION_REASONS = frozenset({"gap_liquidation", "wick_liquidation"})

# A read refuses to run while any of these has uncommitted changes: its result must be
# reproducible from the commit it records.
EVALUATION_PATHS = (
    "quantbox/research/v2_paper_m1.py",
    "quantbox/research/v2_paper_data.py",
    "quantbox/research/protocols/paper_m1_v1.json",
    "quantbox/research/binance_metrics_v3_join.py",
    "quantbox/research/binance_metrics_m1.py",
    "quantbox/research/v2_execution_shell.py",
    "quantbox/research/candidate_spec_v2.py",
    "quantbox/research/v2_trial_ledger.py",
    "quantbox/data/binance_metrics_panel.py",
    "quantbox/data/binance_vision.py",
    "quantbox/data/perpetual.py",
)


class PaperTestError(RuntimeError):
    """A paper read is refused, or the paper ledger is not intact."""


def _utcnow() -> datetime:
    """The module's only clock.  Tests replace it; no caller can pass a time in."""
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _jsonable(doc: Any) -> Any:
    """Plain JSON types only, so what is hashed is what is on disk."""

    def default(obj: Any) -> Any:
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, (pd.Timestamp, datetime)):
            return str(obj)
        if isinstance(obj, (pd.Timedelta,)):
            return str(obj)
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"not JSON serialisable: {type(obj).__name__}")

    return json.loads(json.dumps(doc, default=default, allow_nan=False))


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


# ----------------------------------------------------------------------------
# Protocol
# ----------------------------------------------------------------------------


def load_paper_protocol(path: Path | str | None = None) -> tuple[dict[str, Any], str]:
    """The protocol and its canonical sha256.  The default file must be the committed one."""
    target = PROTOCOL_PATH if path is None else Path(path)
    try:
        doc = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PaperTestError(f"paper protocol unreadable: {target}: {exc}") from exc
    if doc.get("kind") != PROTOCOL_KIND or doc.get("protocol_id") != PROTOCOL_ID:
        raise PaperTestError(f"{target} is not the {PROTOCOL_ID} protocol")
    digest = document_sha256(doc)
    if path is None and digest != PROTOCOL_SHA256:
        raise PaperTestError(
            "the paper protocol differs from the committed pre-registration "
            f"(sha {digest[:12]} != {PROTOCOL_SHA256[:12]}); a change is a new protocol version"
        )
    return doc, digest


def membership_bounds(protocol: dict[str, Any]) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(start, end): members enter strictly after start and at or before end, 00:00 UTC."""
    start = pd.Timestamp(protocol["schedule"]["start"])
    end = pd.Timestamp(protocol["schedule"]["end"])
    if not start < end:
        raise PaperTestError("protocol schedule end must be after its start")
    return start, end


# ----------------------------------------------------------------------------
# Ledger (JSON lines, hash-chained)
# ----------------------------------------------------------------------------


def genesis_hash() -> str:
    return sha256_bytes(CHAIN_DOMAIN.encode("utf-8"))


def _entry_hash(body: dict[str, Any], prev_hash: str) -> str:
    return sha256_bytes(f"{prev_hash}\n{_canonical(body)}".encode("utf-8"))


def _ledger_path(path: Path | str | None) -> Path:
    return Path(path) if path is not None else Path(DEFAULT_LEDGER_PATH)


def verify_ledger(entries: list[dict[str, Any]]) -> str:
    """Check kind, index, type and the hash chain; return the tip."""
    prev = genesis_hash()
    for index, entry in enumerate(entries):
        body = {k: v for k, v in entry.items() if k not in ("prev_hash", "entry_hash")}
        if (
            entry.get("kind") != ENTRY_KIND
            or body.get("index") != index
            or body.get("type") not in ENTRY_TYPES
        ):
            raise PaperTestError(f"paper ledger entry {index} is malformed")
        if entry.get("prev_hash") != prev or entry.get("entry_hash") != _entry_hash(body, prev):
            raise PaperTestError(f"paper ledger chain broken at entry {index}")
        prev = entry["entry_hash"]
    return prev


def read_ledger(path: Path | str | None = None) -> list[dict[str, Any]]:
    """All entries, chain verified.  A missing file is an empty ledger."""
    target = _ledger_path(path)
    if not target.exists():
        return []
    entries: list[dict[str, Any]] = []
    try:
        with target.open("r", encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, 1):
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise PaperTestError(
                        f"paper ledger {target} line {lineno} is not JSON (torn write or edit)"
                    ) from exc
                if not isinstance(entry, dict):
                    raise PaperTestError(f"paper ledger {target} line {lineno} is not an object")
                entries.append(entry)
    except OSError as exc:
        raise PaperTestError(f"paper ledger {target} unreadable: {exc}") from exc
    verify_ledger(entries)
    return entries


def _acquire(lock: ProcessLock, what: str) -> None:
    deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
    while True:
        try:
            lock.acquire()
            return
        except AlreadyRunningError as exc:
            if time.monotonic() > deadline:
                raise PaperTestError(f"{what} is locked by another process") from exc
            time.sleep(0.05)


def _append_entry(path: Path, entry_type: str, fields: dict[str, Any]) -> dict[str, Any]:
    """Append one entry under the ledger's process lock.  Raises instead of returning."""
    if entry_type not in ENTRY_TYPES:
        raise PaperTestError(f"unknown paper ledger entry type {entry_type!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = ProcessLock(path.with_name(path.name + ".lock"))
    _acquire(lock, f"paper ledger {path}")
    try:
        entries = read_ledger(path)
        body = {
            "kind": ENTRY_KIND,
            "index": len(entries),
            "type": entry_type,
            "recorded_at": _iso(_utcnow()),
            **_jsonable(fields),
        }
        prev = entries[-1]["entry_hash"] if entries else genesis_hash()
        entry = {**body, "prev_hash": prev, "entry_hash": _entry_hash(body, prev)}
        try:
            with path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            raise PaperTestError(f"paper ledger {path} not writable: {exc}") from exc
        return entry
    finally:
        lock.release()


def ledger_state(entries: list[dict[str, Any]], protocol_sha256: str) -> dict[str, Any]:
    """What the ledger says so far; refuses a ledger registered under another protocol."""
    registers = [e for e in entries if e["type"] == "register"]
    if registers and (len(registers) > 1 or entries[0]["type"] != "register"):
        raise PaperTestError("paper ledger must hold exactly one register entry, first")
    if registers and registers[0].get("protocol_sha256") != protocol_sha256:
        raise PaperTestError("paper ledger was registered under a different protocol")
    opens = [e for e in entries if e["type"] == "read_open"]
    results = [e for e in entries if e["type"] == "read_result"]
    failures = [e for e in entries if e["type"] == "read_failure"]
    verdicts = [e for e in entries if e["type"] == "verdict"]
    if len(verdicts) > 1:
        raise PaperTestError("paper ledger holds more than one verdict")
    return {
        "registered": bool(registers),
        "reads": len(opens),
        "results": len(results),
        "failures": len(failures),
        "last_result": results[-1] if results else None,
        "last_failure": failures[-1] if failures else None,
        "verdict": verdicts[0] if verdicts else None,
        "tip": entries[-1]["entry_hash"] if entries else genesis_hash(),
    }


# ----------------------------------------------------------------------------
# The grant (the package's only construction site) and code identity
# ----------------------------------------------------------------------------


def _mint_grant(*, protocol_sha256: str, as_of: pd.Timestamp, read_entry_hash: str) -> PaperForwardGrant:
    """The package's only construction site of a paper forward grant."""
    return PaperForwardGrant(
        protocol_id=PROTOCOL_ID,
        protocol_sha256=protocol_sha256,
        as_of=str(as_of),
        read_entry_hash=read_entry_hash,
    )


def _code_identity() -> dict[str, Any]:
    """The commit a read runs on, and any uncommitted change in the evaluation modules."""
    resolved = resolve_code_commit()
    if resolved["source"] == SOURCE_RELEASE_DIR:
        # A server release is `git archive <commit>` unpacked by the root-owned release
        # helper (archive sha256 checked, directory root:root, read-only to the service
        # under ProtectSystem=strict) into releases/<commit>.  It has no .git, so `git
        # status` cannot run, and it has no working tree in which an uncommitted change
        # could exist: the code is exactly the commit its directory is named after.
        return {
            "commit": resolved["commit"],
            "source": resolved["source"],
            "dirty": [],
            "detail": "release_dir: immutable unpacked archive of this commit, no working tree",
        }
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--", *EVALUATION_PATHS],
            cwd=str(ROOT), capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"commit": resolved["commit"], "source": resolved["source"], "dirty": None,
                "detail": f"git status failed: {type(exc).__name__}"}
    if out.returncode != 0:
        return {"commit": resolved["commit"], "source": resolved["source"], "dirty": None,
                "detail": f"git status exit {out.returncode}"}
    dirty = sorted(line[3:].strip() for line in out.stdout.splitlines() if line.strip())
    return {"commit": resolved["commit"], "source": resolved["source"], "dirty": dirty}


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------


def summarize_returns(values: list[float]) -> dict[str, Any]:
    """Descriptive figures of per-trade net margin returns (no test, no threshold)."""
    x = np.asarray(list(values), dtype=float)
    n = int(x.size)
    if n == 0:
        return {"n": 0}
    mean = float(x.mean())
    out: dict[str, Any] = {
        "n": n,
        "mean": round(mean, 6),
        "median": round(float(np.median(x)), 6),
        "positive_rate": round(float((x > 0).mean()), 4),
        "sum": round(float(x.sum()), 6),
        "min": round(float(x.min()), 6),
        "max": round(float(x.max()), 6),
    }
    if n >= 2:
        std = float(x.std(ddof=1))
        out["std"] = round(std, 6)
        if std > 0:
            sr = mean / std
            half = 1.96 * std / math.sqrt(n)
            out["per_event_sr"] = round(sr, 6)
            out["t"] = round(sr * math.sqrt(n - 1), 3)
            out["mean_ci95"] = [round(mean - half, 6), round(mean + half, 6)]
    return out


def decide_paper_verdict(values: list[float]) -> dict[str, Any]:
    """The protocol's verdict rule: DSR(N=1) >= 0.95 and a positive mean, else not supported."""
    significance = deflated_sharpe(list(values), n_trials=1)
    mean = float(np.mean(values)) if len(values) else None
    reasons: list[str] = []
    if not significance.get("passed"):
        reasons.append(str(significance.get("blocker") or "DSR_NOT_PASSED"))
    if mean is None or not mean > 0:
        reasons.append(f"MEAN_NET_NOT_POSITIVE({mean})")
    return {
        "verdict": "not_supported" if reasons else "supported",
        "reasons": reasons,
        "n": len(values),
        "mean_net_margin_ret": round(mean, 6) if mean is not None else None,
        "significance": significance,
    }


def _peak_concurrent(intervals: list[tuple[pd.Timestamp, pd.Timestamp | None]]) -> int:
    """Most positions open at once; an exit frees its margin before an entry at that hour."""
    points: list[tuple[pd.Timestamp, int]] = []
    for entry, exit_ in intervals:
        points.append((entry, 1))
        if exit_ is not None:
            points.append((exit_, -1))
    peak = current = 0
    for _, delta in sorted(points, key=lambda p: (p[0], p[1])):
        current += delta
        peak = max(peak, current)
    return peak


# ----------------------------------------------------------------------------
# History equality (paper join vs the frozen v1 join)
# ----------------------------------------------------------------------------


def _verify_v1_join(path: Path) -> dict[str, Any]:
    provenance_path = path.with_suffix(".provenance.json")
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PaperTestError(f"v1 PIT join provenance unreadable: {exc}") from exc
    digest = sha256_file(path)
    if provenance.get("panel_sha256") != digest or not provenance.get("ready"):
        raise PaperTestError("v1 PIT join differs from its frozen provenance or is not ready")
    if provenance.get("contains_performance_labels"):
        raise PaperTestError("v1 PIT join claims performance labels")
    return {"path": str(path), "sha256": digest, "start": str(provenance["start"]),
            "end": str(provenance["end"])}


def _comparable(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return pd.to_datetime(series).astype("datetime64[ns]").to_numpy().view("i8")
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(series.dtype):
        return series.to_numpy(dtype=float)
    return series.astype(str).to_numpy()


def _columns_equal(left: pd.Series, right: pd.Series) -> bool:
    x, y = _comparable(left), _comparable(right)
    if x.shape != y.shape:
        return False
    if x.dtype.kind == "f" and y.dtype.kind == "f":
        return bool(np.array_equal(x, y, equal_nan=True))
    return bool(np.array_equal(x, y))


def _normalised_index(frame: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays([
        pd.DatetimeIndex(frame.index.get_level_values("decision_ts")).as_unit("ns"),
        frame.index.get_level_values("ccy").astype(str),
    ], names=["decision_ts", "ccy"])


def history_equality(
    paper_join: pd.DataFrame, v1_path: Path, symbols: list[str], *, through: pd.Timestamp
) -> dict[str, Any]:
    """Every paper-join row at or before `through` must equal the frozen v1 join.

    `through` is the frozen v1 join's own end, the HISTORY_END at registration
    (REGISTRATION_BOUNDARY), not the live constant: a scheduled advance of HISTORY_END
    (validation_channel_v1 discovery.history_end_schedule) leaves this check as registered.
    """
    v1 = pd.read_parquet(v1_path)
    if list(v1.columns) != JOIN_COLUMNS:
        raise PaperTestError("the frozen v1 join has a different column set")
    v1 = v1.loc[v1.index.get_level_values("ccy").isin(symbols)].sort_index()
    decisions = pd.DatetimeIndex(paper_join.index.get_level_values("decision_ts"))
    history = paper_join.loc[decisions <= through]
    if len(history) != len(v1) or not _normalised_index(history).equals(_normalised_index(v1)):
        raise PaperTestError(
            f"paper join history grid differs from the frozen v1 join ({len(history)} vs {len(v1)} rows)"
        )
    mismatched = [c for c in JOIN_COLUMNS if not _columns_equal(history[c], v1[c])]
    if mismatched:
        raise PaperTestError(f"paper join history differs from the frozen v1 join in {mismatched}")
    return {"rows": int(len(history)), "columns": len(JOIN_COLUMNS),
            "through": str(through), "equal": True}


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------


def _is_liquidation(reason: str, pnl_liquidated: bool) -> bool:
    return bool(pnl_liquidated or reason in LIQUIDATION_REASONS)


def _open_position(
    ccy: str, decision_ts: pd.Timestamp, row: pd.Series, data: Any, *, leverage: float, config: Any
) -> dict[str, Any]:
    entry_ts = pd.Timestamp(row["entry_bar_open_ts"])
    planned_exit = pd.Timestamp(row["exit_bar_open_ts"])
    base = {
        "symbol": ccy,
        "decision_ts": str(decision_ts),
        "entry_ts": str(entry_ts),
        "planned_exit_ts": str(planned_exit),
        "direction": int(row["direction"]),
    }
    ohlcv = data.ohlcv
    if ohlcv.empty or entry_ts not in ohlcv.index:
        return {**base, "status": "entry_bar_after_the_data_horizon"}
    event = SignalEvent(
        symbol=ccy,
        entry_ts=entry_ts,
        direction=int(row["direction"]),
        entry_price=float(ohlcv.loc[entry_ts, "open"]),
        exit_ts=ohlcv.index[-1],
        exit_price=float(ohlcv.iloc[-1]["close"]),
        exit_reason="marked_at_last_close",
    )
    apply_unstopped_liquidation_execution([event], data, leverage=leverage)
    event.funding_paid = settle_funding(event, data)
    mark = settle_event(event, data, leverage, config)
    liquidated = _is_liquidation(event.exit_reason, mark.liquidated)
    return {
        **base,
        "status": "liquidated" if liquidated else "open",
        "entry_price": event.entry_price,
        "marked_at": str(event.exit_ts),
        "mark_price": event.exit_price,
        "mark_net_margin_ret_if_closed": mark.net_margin_ret,
    }


def evaluate_paper_read(
    *,
    spec: dict[str, Any],
    protocol: dict[str, Any],
    grant: PaperForwardGrant,
    as_of: pd.Timestamp,
    coverage: dict[str, Any],
    root: Path,
    v1_join_path: Path,
    final_read: bool,
) -> dict[str, Any]:
    """Steps 4-5 of a read.  Only `run_paper_read` calls it, after read_open is written."""
    symbols = list(spec["symbols"])
    start, end = membership_bounds(protocol)
    v1 = _verify_v1_join(v1_join_path)
    registered_boundary = pd.Timestamp(v1["end"])
    if registered_boundary != REGISTRATION_BOUNDARY:
        raise PaperTestError(
            f"the frozen v1 join ends at {registered_boundary}, not at the registration "
            f"boundary {REGISTRATION_BOUNDARY}"
        )
    join = build_pit_join(
        v1["start"], as_of,
        metrics_panel_path=paper_data.panel_path(root),
        okx_root=paper_data.okx_root(root),
        ccys=symbols,
        forward_grant=grant,
    )
    equality = history_equality(join, v1_join_path, symbols, through=registered_boundary)
    join_path = Path(root) / PAPER_JOIN_RELPATH
    _atomic_write_parquet(join_path, join)
    del join
    join_sha = sha256_file(join_path)
    _atomic_write_json(join_path.with_suffix(".provenance.json"), {
        "kind": "v2_paper_pit_join",
        "protocol_id": PROTOCOL_ID,
        "protocol_sha256": grant.protocol_sha256,
        "read_entry_hash": grant.read_entry_hash,
        "start": v1["start"],
        "end": str(as_of),
        "panel_sha256": join_sha,
        "ready": True,
        "research_only": True,
        "contains_performance_labels": False,
        "history_equality": equality,
        "note": "built past HISTORY_END under a PaperForwardGrant for one logged paper read",
    })

    panel = load_m1_pit_panel(path=join_path, as_of=str(as_of), symbols=symbols)
    forward_spec = copy.deepcopy(spec)
    forward_spec["backtest_window"] = {
        **spec["backtest_window"], "end": str(as_of + pd.Timedelta(hours=25)),
    }
    build = build_m1_signal_frame(panel, spec=forward_spec)
    del panel
    signals = build.signals
    leverage = float(spec["entry_rule"]["leverage"])
    config = backtest_config_for_spec(spec)
    window_start = pd.Timestamp(spec["backtest_window"]["start"])
    window_end = pd.Timestamp(forward_spec["backtest_window"]["end"])

    trades: list[dict[str, Any]] = []
    open_positions: list[dict[str, Any]] = []
    ccy_level = signals.index.get_level_values("ccy")
    members_total = 0
    for ccy in symbols:
        rows = signals.xs(ccy, level="ccy") if (ccy_level == ccy).any() else signals.iloc[0:0]
        if rows.empty:
            continue
        entries = pd.DatetimeIndex(pd.to_datetime(rows["entry_bar_open_ts"]))
        members = rows.loc[(entries > start) & (entries <= end)]
        if members.empty:
            continue
        members_total += len(members)
        horizon = pd.Timestamp(coverage["okx"][ccy]["horizon"])
        exits = pd.DatetimeIndex(pd.to_datetime(members["exit_bar_open_ts"]))
        closed = members.loc[exits <= horizon]
        pending = members.loc[exits > horizon]
        data = paper_data.load_paper_symbol(root, ccy, cutoff=horizon)
        # The shell's window filter (`_prepare_inputs`), after the as-of truncation.
        data.ohlcv = data.ohlcv[(data.ohlcv.index >= window_start) & (data.ohlcv.index <= window_end)]
        data.funding = data.funding[
            (data.funding.index >= window_start) & (data.funding.index <= window_end)
        ]
        if not closed.empty:
            primary = m1_signal_rows_to_events(ccy, closed, data, leverage=leverage)
            unlevered = m1_signal_rows_to_events(ccy, closed, data, leverage=1.0)
            for (decision_ts, row), e5, e1 in zip(closed.iterrows(), primary, unlevered):
                p5 = settle_event(e5, data, leverage, config)
                p1 = settle_event(e1, data, 1.0, config)
                trades.append({
                    "symbol": ccy,
                    "decision_ts": str(decision_ts),
                    "entry_ts": str(e5.entry_ts),
                    "planned_exit_ts": str(pd.Timestamp(row["exit_bar_open_ts"])),
                    "direction": int(e5.direction),
                    "r24": float(row["r24"]),
                    "oi24": float(row["oi24"]),
                    "entry_price": e5.entry_price,
                    "exit_ts": str(e5.exit_ts),
                    "exit_price": e5.exit_price,
                    "exit_reason": e5.exit_reason,
                    "gross_margin_ret": p5.gross_margin_ret,
                    "funding_margin_ret": p5.funding_margin_ret,
                    "cost_margin_ret": p5.cost_margin_ret,
                    "net_margin_ret": p5.net_margin_ret,
                    "liquidated": _is_liquidation(e5.exit_reason, p5.liquidated),
                    "net_margin_ret_1x": p1.net_margin_ret,
                    "exit_reason_1x": e1.exit_reason,
                })
        for decision_ts, row in pending.iterrows():
            open_positions.append(_open_position(
                ccy, decision_ts, row, data, leverage=leverage, config=config,
            ))
    if final_read and open_positions:
        raise PaperTestError(
            f"final read with {len(open_positions)} members still open: coverage is inconsistent"
        )

    trades.sort(key=lambda t: (t["entry_ts"], t["symbol"]))
    open_positions.sort(key=lambda t: (t["entry_ts"], t["symbol"]))
    nets = [t["net_margin_ret"] for t in trades]
    nets_1x = [t["net_margin_ret_1x"] for t in trades]
    margin = float(protocol["evaluation"]["notional_margin_usdt"])
    intervals = [(pd.Timestamp(t["entry_ts"]), pd.Timestamp(t["exit_ts"])) for t in trades]
    intervals += [(pd.Timestamp(p["entry_ts"]), None) for p in open_positions]
    per_symbol: dict[str, dict[str, Any]] = {}
    for trade in trades:
        slot = per_symbol.setdefault(trade["symbol"], {"n": 0, "sum_net": 0.0, "liquidations": 0})
        slot["n"] += 1
        slot["sum_net"] = round(slot["sum_net"] + trade["net_margin_ret"], 6)
        slot["liquidations"] += int(trade["liquidated"])
    worst = min(trades, key=lambda t: t["net_margin_ret"]) if trades else None
    best = max(trades, key=lambda t: t["net_margin_ret"]) if trades else None
    formal = protocol["candidate"]["formal_look"]
    evaluation = {
        "signals": {
            "generated_over_data_span": int(len(signals)),
            "members": members_total,
            "closed": len(trades),
            "open": len(open_positions),
            "build_audit": build.audit,
        },
        "primary": {
            "measure": "net_margin_ret at 5x, no stop (the formal look's execution path)",
            "summary": summarize_returns(nets),
            "liquidations": sum(int(t["liquidated"]) for t in trades),
            "exit_reasons": dict(Counter(t["exit_reason"] for t in trades)),
            "dsr_n1": deflated_sharpe(nets, n_trials=1),
            "dsr_label": "final" if final_read else "interim, display only",
        },
        "secondary_1x": {
            "measure": "the same signal rows at 1x, same per-side costs",
            "summary": summarize_returns(nets_1x),
            "dsr_n1": deflated_sharpe(nets_1x, n_trials=1),
        },
        "in_sample_formal_look": {
            "n_events": formal["n_events"],
            "avg_net_margin_ret": formal["avg_net_margin_ret"],
            "median_net_margin_ret": formal["median_net_margin_ret"],
            "positive_rate": formal["positive_rate"],
            "per_event_sr": formal["per_event_sr"],
            "liquidation_rate": round(formal["liquidation_events"] / formal["n_events"], 4),
            "events_per_day": formal["events_per_day"],
        },
        "paper_account": {
            "margin_per_trade_usdt": margin,
            "notional_per_trade_usdt": margin * leverage,
            "closed_pnl_usdt": round(sum(nets) * margin, 2),
            "open_marks_usdt_if_closed_now": round(sum(
                p.get("mark_net_margin_ret_if_closed", 0.0) for p in open_positions
            ) * margin, 2),
            "peak_positions_open": _peak_concurrent(intervals),
            "peak_margin_in_use_usdt": _peak_concurrent(intervals) * margin,
        },
        "per_symbol": dict(sorted(per_symbol.items())),
        "worst_trade": worst,
        "best_trade": best,
        "trades": trades,
        "open_positions": open_positions,
        "inputs": {
            "paper_join": {"path": str(join_path), "sha256": join_sha},
            "v1_join": v1,
            "history_equality": equality,
        },
    }
    if final_read:
        evaluation["verdict"] = decide_paper_verdict(nets)
    return evaluation


# ----------------------------------------------------------------------------
# Read orchestration
# ----------------------------------------------------------------------------


def _final_ready(coverage: dict[str, Any], end: pd.Timestamp) -> bool:
    """The data cover every member: decisions to end - 1h, every symbol past end + 24h."""
    if not coverage.get("as_of") or not coverage.get("min_horizon"):
        return False
    return bool(
        pd.Timestamp(coverage["as_of"]) >= end - HOUR
        and pd.Timestamp(coverage["min_horizon"]) >= end + pd.Timedelta(hours=24)
    )


def _headline(evaluation: dict[str, Any], as_of: pd.Timestamp) -> dict[str, Any]:
    summary = evaluation["primary"]["summary"]
    return {
        "as_of": str(as_of),
        "closed": summary.get("n", 0),
        "open": evaluation["signals"]["open"],
        "mean_net_margin_ret": summary.get("mean"),
        "per_event_sr": summary.get("per_event_sr"),
        "t": summary.get("t"),
        "liquidations": evaluation["primary"]["liquidations"],
        "mean_net_margin_ret_1x": evaluation["secondary_1x"]["summary"].get("mean"),
        "closed_pnl_usdt": evaluation["paper_account"]["closed_pnl_usdt"],
    }


def run_paper_read(
    *,
    confirm: bool = False,
    root: Path | str | None = None,
    ledger_path: Path | str | None = None,
    artifact_dir: Path | str | None = None,
    protocol_path: Path | str | None = None,
    spec: dict[str, Any] | None = None,
    v1_join_path: Path | str | None = None,
) -> dict[str, Any]:
    """Without `confirm`: what a read would cover (no ledger write, no performance).

    With `confirm`: one logged read.  See the module docstring for the order of steps.
    """
    protocol, protocol_sha = load_paper_protocol(protocol_path)
    candidate = M1_FORMAL_SPEC if spec is None else spec
    if document_sha256(candidate) != protocol["candidate"]["spec_sha256"]:
        raise PaperTestError("the spec is not the one the protocol names (spec_sha256 differs)")
    start, end = membership_bounds(protocol)
    target_root = Path(root) if root is not None else Path(paper_data.DEFAULT_PAPER_ROOT)
    ledger = _ledger_path(ledger_path)
    artifacts = Path(artifact_dir) if artifact_dir is not None else Path(DEFAULT_ARTIFACT_DIR)
    v1_path = Path(v1_join_path) if v1_join_path is not None else Path(DEFAULT_V1_JOIN_PATH)

    read_lock = ProcessLock(ledger.with_name(ledger.name + ".read.lock"))
    _acquire(read_lock, "paper read")
    try:
        state = ledger_state(read_ledger(ledger), protocol_sha)
        coverage = paper_data.paper_coverage(root=target_root, symbols=candidate["symbols"])
        identity = _code_identity()
        problems = list(coverage.get("problems") or [])
        as_of = pd.Timestamp(coverage["as_of"]) if coverage.get("as_of") else None
        if state["verdict"] is not None:
            problems.append("the verdict is recorded; the test is over")
        if as_of is None:
            problems.append("the paper corpus covers no decision hour yet")
        elif as_of < start:
            problems.append(f"the data end at {as_of}, before the start {start}")
        if identity.get("commit") in (None, UNKNOWN_COMMIT):
            problems.append("the code commit cannot be established")
        if identity.get("dirty") is None:
            problems.append("uncommitted changes cannot be checked (git status failed)")
        elif identity["dirty"]:
            problems.append(f"uncommitted changes in evaluation modules: {identity['dirty']}")
        final_read = _final_ready(coverage, end)
        plan = {
            "protocol_id": PROTOCOL_ID,
            "protocol_sha256": protocol_sha,
            "membership": {"start": str(start), "end": str(end),
                           "rule": "start < entry_ts <= end (00:00 UTC)"},
            "as_of": str(as_of) if as_of is not None else None,
            "final_read": final_read,
            "reads_so_far": state["reads"],
            "coverage": {k: coverage.get(k) for k in (
                "metrics_panel_end", "min_horizon", "max_horizon", "okx_state_sha256",
                "binance_state_sha256", "metrics_panel_sha256")},
            "code": identity,
            "problems": problems,
        }
        if not confirm:
            return {"confirmed": False, **plan}
        if problems:
            raise PaperTestError("read refused: " + "; ".join(problems))

        if not state["registered"]:
            _append_entry(ledger, "register", {
                "protocol_id": PROTOCOL_ID,
                "protocol_sha256": protocol_sha,
                "trial_id": protocol["candidate"]["trial_id"],
                "spec_sha256": protocol["candidate"]["spec_sha256"],
                "start": str(start),
                "end": str(end),
            })
        read_index = state["reads"]
        opened = _append_entry(ledger, "read_open", {
            "read_index": read_index,
            "protocol_sha256": protocol_sha,
            "as_of": str(as_of),
            "final_read": final_read,
            "coverage": plan["coverage"],
            "code_commit": identity["commit"],
        })
        try:
            grant = _mint_grant(
                protocol_sha256=protocol_sha, as_of=as_of, read_entry_hash=opened["entry_hash"],
            )
            evaluation = evaluate_paper_read(
                spec=candidate, protocol=protocol, grant=grant, as_of=as_of,
                coverage=coverage, root=target_root, v1_join_path=v1_path,
                final_read=final_read,
            )
            artifact = _jsonable({
                "kind": "v2_paper_read",
                "schema_version": 1,
                "protocol_id": PROTOCOL_ID,
                "protocol_sha256": protocol_sha,
                "trial_id": protocol["candidate"]["trial_id"],
                "read_index": read_index,
                "read_open_hash": opened["entry_hash"],
                "written_at": _iso(_utcnow()),
                "as_of": str(as_of),
                "final_read": final_read,
                "membership": plan["membership"],
                "coverage": coverage,
                "code": identity,
                "label": (
                    "final read: the verdict below is the protocol's one verdict" if final_read
                    else "interim read: display only; no claim, no early verdict"
                ),
                **evaluation,
            })
            name = f"read_{read_index:04d}_{as_of:%Y%m%dT%H%M}Z.json"
            path = artifacts / name
            payload = (json.dumps(artifact, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            _atomic_write_bytes(path, payload)
            artifact_sha = sha256_bytes(payload)
            headline = _headline(evaluation, as_of)
            _append_entry(ledger, "read_result", {
                "read_index": read_index,
                "read_open_hash": opened["entry_hash"],
                "artifact": name,
                "artifact_sha256": artifact_sha,
                "headline": headline,
            })
            verdict = evaluation.get("verdict")
            if verdict is not None:
                _append_entry(ledger, "verdict", {
                    "read_index": read_index,
                    "read_open_hash": opened["entry_hash"],
                    "artifact_sha256": artifact_sha,
                    "verdict": verdict["verdict"],
                    "reasons": verdict["reasons"],
                    "n": verdict["n"],
                    "mean_net_margin_ret": verdict["mean_net_margin_ret"],
                    "dsr": verdict["significance"].get("dsr"),
                })
        except Exception as exc:
            _append_entry(ledger, "read_failure", {
                "read_index": read_index,
                "read_open_hash": opened["entry_hash"],
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
            })
            raise
        return {
            "confirmed": True,
            "read_index": read_index,
            "as_of": str(as_of),
            "final_read": final_read,
            "artifact": str(path),
            "artifact_sha256": artifact_sha,
            "headline": headline,
            "paper_account": evaluation["paper_account"],
            "verdict": verdict,
        }
    finally:
        read_lock.release()


def paper_status(
    *,
    root: Path | str | None = None,
    ledger_path: Path | str | None = None,
    protocol_path: Path | str | None = None,
    symbols: list[str] | None = None,
) -> dict[str, Any]:
    """Protocol, ledger and coverage (read-only; recorded figures only, nothing computed)."""
    protocol, protocol_sha = load_paper_protocol(protocol_path)
    start, end = membership_bounds(protocol)
    ledger = _ledger_path(ledger_path)
    entries = read_ledger(ledger)
    state = ledger_state(entries, protocol_sha)
    try:
        coverage = paper_data.paper_coverage(
            root=root, symbols=symbols if symbols is not None else M1_FORMAL_SPEC["symbols"],
        )
    except paper_data.PaperDataError as exc:
        coverage = {"as_of": None, "problems": [str(exc)]}
    last = state["last_result"]
    verdict = state["verdict"]
    return {
        "protocol_id": PROTOCOL_ID,
        "protocol_sha256": protocol_sha,
        "trial_id": protocol["candidate"]["trial_id"],
        "membership": {"start": str(start), "end": str(end),
                       "rule": "start < entry_ts <= end (00:00 UTC)"},
        "ledger": {
            "path": str(ledger), "entries": len(entries), "tip": state["tip"],
            "registered": state["registered"], "reads": state["reads"],
            "results": state["results"], "failures": state["failures"],
        },
        "last_result": (
            {"read_index": last["read_index"], "artifact": last["artifact"], **last["headline"]}
            if last else None
        ),
        "last_failure": (
            {k: state["last_failure"][k] for k in ("read_index", "error_type", "error")}
            if state["last_failure"] else None
        ),
        "verdict": (
            {k: verdict[k] for k in ("verdict", "reasons", "n", "mean_net_margin_ret", "dsr")}
            if verdict else None
        ),
        "coverage": {k: coverage.get(k) for k in ("as_of", "metrics_panel_end", "min_horizon",
                                                   "problems")},
        "final_read_possible": _final_ready(coverage, end) if coverage.get("as_of") else False,
    }


__all__ = [
    "CHAIN_DOMAIN",
    "DEFAULT_ARTIFACT_DIR",
    "DEFAULT_LEDGER_PATH",
    "ENTRY_KIND",
    "PROTOCOL_ID",
    "PROTOCOL_SHA256",
    "PaperTestError",
    "decide_paper_verdict",
    "evaluate_paper_read",
    "genesis_hash",
    "history_equality",
    "ledger_state",
    "load_paper_protocol",
    "membership_bounds",
    "paper_status",
    "read_ledger",
    "run_paper_read",
    "summarize_returns",
    "verify_ledger",
]
