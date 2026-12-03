"""Read-only maturity ledger for v3 taker/IOC shadow evidence.

The ledger audits closed OKX public microstructure UTC days and immutable v3
admission decisions.  It never authenticates, simulates an account, or places an
order.  Execution-data maturity is deliberately separate from alpha evidence.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from quantbox.core.hashing import sha256_payload
from quantbox.data.okx_microstructure import (
    BUCKET_KIND,
    SCHEMA_VERSION as MICRO_SCHEMA_VERSION,
    TRUST_MODE,
    audit_microstructure_jsonl,
    audit_okx_microstructure,
    normalize_inst_id,
    stream_dir,
)
from quantbox.market.crypto_taker_admission import (
    ADMISSION_KIND,
    ADMISSION_PROTOCOL_VERSION,
    ADMISSION_SCHEMA_VERSION,
    load_taker_admission_config,
)
from quantbox.paths import DATA_DIR, REPORTS_DIR


SHADOW_SCHEMA_VERSION = 3
SHADOW_PROTOCOL_VERSION = "crypto_taker_shadow_v3"
SHADOW_STATUS_KIND = "crypto_taker_shadow_status_v3"
DEFAULT_SHADOW_CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "production"
    / "configs"
    / "crypto_taker_shadow_v3.json"
)
_DAY_FILE_RE = re.compile(r"^micro_(\d{8})\.jsonl$")
_INDEX_SCHEMA_VERSION = 1


class CryptoTakerShadowError(RuntimeError):
    """Closed execution evidence or immutable admission evidence is invalid."""


class _MaturityIndex:
    """Rebuildable projection cache; immutable JSONL remains authoritative."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.connection = sqlite3.connect(path, timeout=30)
            self.connection.execute("PRAGMA journal_mode=DELETE")
            self.connection.execute("PRAGMA synchronous=FULL")
            self.connection.execute(
                "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_audits (
                    config_sha256 TEXT NOT NULL,
                    relative_path TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    ctime_ns INTEGER NOT NULL,
                    inode INTEGER NOT NULL,
                    audit_json TEXT NOT NULL,
                    audit_sha256 TEXT NOT NULL,
                    PRIMARY KEY (config_sha256, relative_path)
                )
                """
            )
            observed = self.connection.execute(
                "SELECT value FROM metadata WHERE key='schema_version'"
            ).fetchone()
            if observed is None:
                self.connection.execute(
                    "INSERT INTO metadata(key, value) VALUES('schema_version', ?)",
                    (str(_INDEX_SCHEMA_VERSION),),
                )
            elif observed[0] != str(_INDEX_SCHEMA_VERSION):
                raise CryptoTakerShadowError("taker shadow derived index schema mismatch")
            self.connection.commit()
        except sqlite3.DatabaseError as exc:
            raise CryptoTakerShadowError(f"invalid taker shadow derived index: {exc}") from exc

    def known_paths(self, config_sha256: str) -> set[str]:
        try:
            rows = self.connection.execute(
                "SELECT relative_path FROM daily_audits WHERE config_sha256=?",
                (config_sha256,),
            ).fetchall()
        except sqlite3.DatabaseError as exc:
            raise CryptoTakerShadowError(f"cannot read taker shadow derived index: {exc}") from exc
        return {str(row[0]) for row in rows}

    def get(
        self,
        config_sha256: str,
        relative_path: str,
        signature: tuple[int, int, int, int],
    ) -> dict | None:
        try:
            row = self.connection.execute(
                """
                SELECT size, mtime_ns, ctime_ns, inode, audit_json, audit_sha256
                FROM daily_audits
                WHERE config_sha256=? AND relative_path=?
                """,
                (config_sha256, relative_path),
            ).fetchone()
        except sqlite3.DatabaseError as exc:
            raise CryptoTakerShadowError(f"cannot read taker shadow derived index: {exc}") from exc
        if row is None or tuple(int(value) for value in row[:4]) != signature:
            return None
        try:
            audit = json.loads(row[4])
        except json.JSONDecodeError as exc:
            raise CryptoTakerShadowError("derived daily audit is invalid JSON") from exc
        if row[5] != sha256_payload(audit):
            raise CryptoTakerShadowError("derived daily audit hash mismatch")
        return audit

    def put(
        self,
        config_sha256: str,
        relative_path: str,
        signature: tuple[int, int, int, int],
        audit: dict,
    ) -> None:
        encoded = json.dumps(audit, ensure_ascii=False, sort_keys=True, allow_nan=False)
        try:
            self.connection.execute(
                """
                INSERT INTO daily_audits(
                    config_sha256, relative_path, size, mtime_ns, ctime_ns, inode,
                    audit_json, audit_sha256
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(config_sha256, relative_path) DO UPDATE SET
                    size=excluded.size,
                    mtime_ns=excluded.mtime_ns,
                    ctime_ns=excluded.ctime_ns,
                    inode=excluded.inode,
                    audit_json=excluded.audit_json,
                    audit_sha256=excluded.audit_sha256
                """,
                (
                    config_sha256,
                    relative_path,
                    *signature,
                    encoded,
                    sha256_payload(audit),
                ),
            )
            self.connection.commit()
        except sqlite3.DatabaseError as exc:
            raise CryptoTakerShadowError(f"cannot update taker shadow derived index: {exc}") from exc

    def close(self) -> None:
        self.connection.close()


def _utc(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError) as exc:
            raise CryptoTakerShadowError(f"invalid UTC timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        raise CryptoTakerShadowError("timestamp must be timezone-aware")
    return parsed.astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    return _utc(value).isoformat().replace("+00:00", "Z")


def _finite(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise CryptoTakerShadowError(f"{name} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise CryptoTakerShadowError(f"{name} must be numeric") from exc
    if not math.isfinite(number) or (positive and number <= 0):
        raise CryptoTakerShadowError(f"{name} must be finite and positive")
    return number


def _stat_signature(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return (
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
        int(stat.st_ino),
    )


def _assert_under(path: Path, root: Path, label: str) -> None:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise CryptoTakerShadowError(f"{label} escapes its evidence root: {path}") from exc


def load_taker_shadow_config(
    path: str | Path = DEFAULT_SHADOW_CONFIG_PATH,
) -> tuple[dict, str, str]:
    try:
        config = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CryptoTakerShadowError(f"invalid taker shadow config: {exc}") from exc
    if config.get("schema_version") != SHADOW_SCHEMA_VERSION:
        raise CryptoTakerShadowError("taker shadow config schema mismatch")
    if config.get("protocol_version") != SHADOW_PROTOCOL_VERSION:
        raise CryptoTakerShadowError("taker shadow protocol mismatch")
    eligible = config.get("eligible_inst_ids")
    if not isinstance(eligible, list) or not eligible:
        raise CryptoTakerShadowError("eligible_inst_ids must be non-empty")
    normalized = sorted(set(normalize_inst_id(item) for item in eligible))
    if eligible != normalized:
        raise CryptoTakerShadowError(
            "eligible_inst_ids must be normalized, sorted and unique"
        )
    admission_config, admission_config_sha = load_taker_admission_config()
    if eligible != admission_config["eligible_inst_ids"]:
        raise CryptoTakerShadowError("shadow/admission eligible instruments differ")
    quality = config.get("execution_evidence") or {}
    minimum_days_raw = _finite(
        quality.get("minimum_complete_utc_days"),
        "execution_evidence.minimum_complete_utc_days",
        positive=True,
    )
    minimum_days = int(minimum_days_raw)
    if minimum_days != minimum_days_raw:
        raise CryptoTakerShadowError("minimum complete UTC days must be integer")
    if minimum_days < 90:
        raise CryptoTakerShadowError("execution evidence gate cannot be below 90 days")
    interval_ms = int(
        _finite(
            quality.get("sampling_interval_ms"),
            "execution_evidence.sampling_interval_ms",
            positive=True,
        )
    )
    if interval_ms < 1_000 or interval_ms % 1_000 or 86_400_000 % interval_ms:
        raise CryptoTakerShadowError("sampling interval must evenly divide one UTC day")
    coverage = _finite(
        quality.get("minimum_executable_bucket_coverage"),
        "execution_evidence.minimum_executable_bucket_coverage",
        positive=True,
    )
    if coverage > 1:
        raise CryptoTakerShadowError("minimum executable coverage must be <= 1")
    for name in ("edge_tolerance_intervals", "maximum_gap_intervals"):
        value = int(
            _finite(quality.get(name), f"execution_evidence.{name}", positive=True)
        )
        if value != float(quality[name]):
            raise CryptoTakerShadowError(f"execution_evidence.{name} must be integer")
    semantics = config.get("semantics") or {}
    required_semantics = {
        "observation_only": True,
        "public_market_data_only": True,
        "account_access": False,
        "demo_account_access": False,
        "order_entry": False,
        "live_order_allowed": False,
        "maker_allowed": False,
        "alpha_validated": False,
        "promotion_allowed": False,
    }
    if any(semantics.get(key) is not value for key, value in required_semantics.items()):
        raise CryptoTakerShadowError("taker shadow semantics must remain read-only")
    return config, sha256_payload(config), admission_config_sha


def _valid_level(level: Any) -> bool:
    if not isinstance(level, list) or len(level) < 2:
        return False
    try:
        price = float(level[0])
        size = float(level[1])
    except (TypeError, ValueError):
        return False
    return math.isfinite(price) and price > 0 and math.isfinite(size) and size > 0


def _executable_bucket(row: dict) -> bool:
    bbo = row.get("bbo") or {}
    books = row.get("books5") or {}
    last = bbo.get("last") or {}
    bid = last.get("bid")
    ask = last.get("ask")
    bids = books.get("bids")
    asks = books.get("asks")
    return bool(
        _valid_level(bid)
        and _valid_level(ask)
        and isinstance(bids, list)
        and isinstance(asks, list)
        and len(bids) >= 5
        and len(asks) >= 5
        and all(_valid_level(level) for level in bids[:5])
        and all(_valid_level(level) for level in asks[:5])
    )


def _load_blind_windows(root: Path) -> tuple[list[tuple[datetime, datetime]], str]:
    path = stream_dir(root) / "_stream" / "blind_windows.jsonl"
    if not path.exists():
        return [], sha256_payload([])
    if path.is_symlink() or not path.is_file():
        raise CryptoTakerShadowError("blind-window ledger is not a regular file")
    _assert_under(path, stream_dir(root), "blind-window ledger")
    before = _stat_signature(path)
    windows: list[tuple[datetime, datetime]] = []
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for line_no, raw_line in enumerate(handle, 1):
                digest.update(raw_line)
                if not raw_line.strip():
                    raise CryptoTakerShadowError(
                        f"blind-window ledger contains blank row {line_no}"
                    )
                row = json.loads(raw_line)
                start = _utc(row.get("started_at"))
                end = _utc(row.get("ended_at"))
                if end < start or not str(row.get("reason") or "").strip():
                    raise CryptoTakerShadowError(
                        f"blind-window ledger row {line_no} is invalid"
                    )
                windows.append((start, end))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CryptoTakerShadowError(f"invalid blind-window ledger: {exc}") from exc
    after = _stat_signature(path)
    if before != after:
        raise CryptoTakerShadowError("blind-window ledger changed during audit")
    return windows, digest.hexdigest()


def _blind_overlap_seconds(
    windows: list[tuple[datetime, datetime]], file_day: date
) -> float:
    start = datetime.combine(file_day, datetime.min.time(), tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    return sum(
        max((min(window_end, end) - max(window_start, start)).total_seconds(), 0.0)
        for window_start, window_end in windows
    )


def _audit_execution_day(
    path: Path,
    *,
    evidence_root: Path,
    inst_id: str,
    file_day: date,
    quality: dict,
) -> dict:
    try:
        structural = audit_microstructure_jsonl(
            path,
            expected_inst_id=inst_id,
            expected_day=file_day,
        )
    except (OSError, UnicodeError, ValueError) as exc:
        raise CryptoTakerShadowError(f"invalid closed microstructure day {path}: {exc}") from exc
    interval_ms = int(quality["sampling_interval_ms"])
    if int(structural["sampling_interval_ms"]) != interval_ms:
        raise CryptoTakerShadowError(
            f"sampling interval mismatch for {path}: {structural['sampling_interval_ms']}"
        )
    _assert_under(path, evidence_root, "closed microstructure day")
    before = _stat_signature(path)
    if before[:2] != (int(structural["bytes"]), int(structural["mtime_ns"])):
        raise CryptoTakerShadowError(f"closed microstructure day changed after audit: {path}")
    executable: list[int] = []
    bbo_rows = 0
    books_rows = 0
    trades_rows = 0
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for raw_line in handle:
                digest.update(raw_line)
                row = json.loads(raw_line)
                if row.get("schema_version") != MICRO_SCHEMA_VERSION:
                    raise CryptoTakerShadowError(f"micro schema mismatch in {path}")
                if row.get("kind") != BUCKET_KIND or row.get("trust_mode") != TRUST_MODE:
                    raise CryptoTakerShadowError(f"micro provenance mismatch in {path}")
                bbo_rows += row.get("bbo") is not None
                books_rows += row.get("books5") is not None
                trades_rows += row.get("trades") is not None
                if _executable_bucket(row):
                    executable.append(int(row["bucket_ms"]))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CryptoTakerShadowError(f"cannot audit execution depth in {path}: {exc}") from exc
    after = _stat_signature(path)
    if before != after:
        raise CryptoTakerShadowError(f"closed microstructure day changed during audit: {path}")

    expected = 86_400_000 // interval_ms
    minimum = math.ceil(
        expected * float(quality["minimum_executable_bucket_coverage"])
    )
    day_start_ms = int(
        datetime.combine(file_day, datetime.min.time(), tzinfo=timezone.utc).timestamp()
        * 1000
    )
    edge_ms = int(quality["edge_tolerance_intervals"]) * interval_ms
    gap_limit_ms = int(quality["maximum_gap_intervals"]) * interval_ms
    maximum_gap_ms = max(
        (right - left for left, right in zip(executable, executable[1:])),
        default=None,
    )
    checks = {
        "coverage": len(executable) >= minimum,
        "left_edge": bool(executable and executable[0] <= day_start_ms + edge_ms),
        "right_edge": bool(
            executable
            and executable[-1] >= day_start_ms + 86_400_000 - interval_ms - edge_ms
        ),
        "maximum_gap": bool(
            maximum_gap_ms is not None and maximum_gap_ms <= gap_limit_ms
        ),
    }
    return {
        "inst_id": inst_id,
        "utc_day": file_day.isoformat(),
        "complete": all(checks.values()),
        "checks": checks,
        "row_count": int(structural["row_count"]),
        "expected_buckets": expected,
        "minimum_executable_buckets": minimum,
        "executable_buckets": len(executable),
        "executable_coverage": round(len(executable) / expected, 8),
        "bbo_rows": bbo_rows,
        "books5_rows": books_rows,
        "trades_rows": trades_rows,
        "first_executable_bucket_ms": executable[0] if executable else None,
        "last_executable_bucket_ms": executable[-1] if executable else None,
        "maximum_gap_seconds": (
            round(maximum_gap_ms / 1000, 3) if maximum_gap_ms is not None else None
        ),
        "bytes": after[0],
        "file_sha256": digest.hexdigest(),
    }


def _execution_gate(complete_days: list[str], required_days: int) -> dict:
    ordered = sorted(set(complete_days))
    passed = len(ordered) >= required_days
    return {
        "passed": passed,
        "required_complete_utc_days": required_days,
        "complete_utc_days": len(ordered),
        "remaining_complete_utc_days": max(required_days - len(ordered), 0),
        "first_complete_utc_day": ordered[0] if ordered else None,
        "last_complete_utc_day": ordered[-1] if ordered else None,
        "gate_reached_on_utc_day": ordered[required_days - 1] if passed else None,
    }


def _load_admission_ledger(reports_root: Path) -> dict:
    root = reports_root / "automation" / "crypto_taker_admission"
    decisions: dict[str, int] = {"shadow_admit": 0, "reject": 0}
    candidates: set[str] = set()
    generated: list[str] = []
    artifacts: list[dict] = []
    if not root.exists():
        return {
            "artifacts": 0,
            "unique_candidates": 0,
            "decisions": decisions,
            "first_generated_at": None,
            "last_generated_at": None,
            "artifact_set_sha256": sha256_payload([]),
        }
    for path in sorted(root.glob("20*/[A-Za-z0-9._-]*/admission.json")):
        if path.is_symlink() or not path.is_file():
            raise CryptoTakerShadowError(f"admission artifact is not regular: {path}")
        _assert_under(path, root, "admission artifact")
        before = _stat_signature(path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CryptoTakerShadowError(f"invalid admission artifact {path}: {exc}") from exc
        after = _stat_signature(path)
        if before != after:
            raise CryptoTakerShadowError(f"admission artifact changed during scan: {path}")
        body = dict(payload)
        observed = body.pop("admission_sha256", None)
        if observed != sha256_payload(body):
            raise CryptoTakerShadowError(f"admission hash mismatch: {path}")
        if (
            payload.get("schema_version") != ADMISSION_SCHEMA_VERSION
            or payload.get("kind") != ADMISSION_KIND
            or payload.get("protocol_version") != ADMISSION_PROTOCOL_VERSION
        ):
            raise CryptoTakerShadowError(f"admission protocol mismatch: {path}")
        decision = str(payload.get("decision"))
        if decision not in decisions:
            raise CryptoTakerShadowError(f"admission decision invalid: {path}")
        semantics = payload.get("semantics") or {}
        if (
            semantics.get("order_entry") is not False
            or semantics.get("live_order_allowed") is not False
            or semantics.get("maker_allowed") is not False
        ):
            raise CryptoTakerShadowError(f"admission semantics unsafe: {path}")
        stamp = _utc(payload.get("generated_at")).strftime("%Y%m%dT%H%M%SZ")
        if path.parent.parent.name != stamp or path.parent.name != payload.get("candidate_id"):
            raise CryptoTakerShadowError(f"admission path identity mismatch: {path}")
        decisions[decision] += 1
        candidates.add(str(payload["candidate_id"]))
        generated.append(_iso(_utc(payload["generated_at"])))
        artifacts.append({
            "admission_sha256": observed,
            "candidate_id": payload["candidate_id"],
            "generated_at": generated[-1],
            "decision": decision,
        })
    return {
        "artifacts": len(artifacts),
        "unique_candidates": len(candidates),
        "decisions": decisions,
        "first_generated_at": min(generated) if generated else None,
        "last_generated_at": max(generated) if generated else None,
        "artifact_set_sha256": sha256_payload(artifacts),
    }


def build_taker_shadow_status(
    *,
    data_root: str | Path = DATA_DIR,
    reports_root: str | Path = REPORTS_DIR,
    config_path: str | Path = DEFAULT_SHADOW_CONFIG_PATH,
    now: datetime | None = None,
    use_derived_index: bool = True,
) -> dict:
    """Audit all closed public execution days and immutable shadow decisions."""
    current = _utc(now or datetime.now(timezone.utc))
    config, config_sha, admission_config_sha = load_taker_shadow_config(config_path)
    data_root = Path(data_root)
    evidence_root = stream_dir(data_root)
    blind_windows, blind_sha = _load_blind_windows(data_root)
    closed_before = current.date()
    by_inst: dict[str, dict[str, Path]] = {}
    all_dates: set[str] = set()
    for inst_id in config["eligible_inst_ids"]:
        files: dict[str, Path] = {}
        folder = evidence_root / inst_id
        if folder.exists():
            _assert_under(folder, stream_dir(data_root), "instrument evidence folder")
            for path in sorted(folder.glob("micro_????????.jsonl")):
                match = _DAY_FILE_RE.fullmatch(path.name)
                if match is None:
                    continue
                file_day = datetime.strptime(match.group(1), "%Y%m%d").date()
                if file_day >= closed_before:
                    continue
                files[file_day.isoformat()] = path
                all_dates.add(file_day.isoformat())
        by_inst[inst_id] = files

    if all_dates:
        first = date.fromisoformat(min(all_dates))
        last = closed_before - timedelta(days=1)
        calendar_dates = [
            (first + timedelta(days=offset)).isoformat()
            for offset in range((last - first).days + 1)
        ]
    else:
        calendar_dates = []

    per_instrument: dict[str, dict] = {}
    instrument_complete: dict[str, set[str]] = {}
    source_files: list[dict] = []
    daily: list[dict] = []
    relative_paths = {
        path.relative_to(evidence_root).as_posix()
        for files in by_inst.values()
        for path in files.values()
    }
    index_path = evidence_root / "_derived" / "taker_shadow_maturity_v3.sqlite3"
    _assert_under(index_path, evidence_root, "taker shadow derived index")
    index = _MaturityIndex(index_path) if use_derived_index else None
    try:
        if index is not None:
            disappeared = sorted(index.known_paths(config_sha) - relative_paths)
            if disappeared:
                raise CryptoTakerShadowError(
                    f"indexed closed microstructure evidence disappeared: {disappeared[:3]}"
                )
        for inst_id, files in by_inst.items():
            audits: dict[str, dict] = {}
            for day_text, path in sorted(files.items()):
                relative = path.relative_to(evidence_root).as_posix()
                signature = _stat_signature(path)
                audit = index.get(config_sha, relative, signature) if index else None
                if index is not None and _stat_signature(path) != signature:
                    raise CryptoTakerShadowError(
                        f"closed microstructure day changed while checking index: {path}"
                    )
                if audit is not None:
                    if audit.get("inst_id") != inst_id or audit.get("utc_day") != day_text:
                        raise CryptoTakerShadowError("derived daily audit identity mismatch")
                else:
                    audit = _audit_execution_day(
                        path,
                        evidence_root=evidence_root,
                        inst_id=inst_id,
                        file_day=date.fromisoformat(day_text),
                        quality=config["execution_evidence"],
                    )
                    if index is not None:
                        index.put(config_sha, relative, _stat_signature(path), audit)
                audit = {**audit, "checks": dict(audit["checks"])}
                blind_seconds = _blind_overlap_seconds(
                    blind_windows, date.fromisoformat(day_text)
                )
                gap_limit_ms = (
                    int(config["execution_evidence"]["maximum_gap_intervals"])
                    * int(config["execution_evidence"]["sampling_interval_ms"])
                )
                audit["checks"]["blind_windows"] = blind_seconds * 1000 <= gap_limit_ms
                audit["blind_overlap_seconds"] = round(blind_seconds, 3)
                audit["complete"] = all(audit["checks"].values())
                audits[day_text] = audit
                source_files.append({
                    "inst_id": inst_id,
                    "utc_day": day_text,
                    "row_count": audit["row_count"],
                    "file_sha256": audit["file_sha256"],
                })
            complete = {day for day, audit in audits.items() if audit["complete"]}
            instrument_complete[inst_id] = complete
            per_instrument[inst_id] = {
                "closed_files": len(files),
                "complete_utc_days": len(complete),
                "incomplete_utc_days": len(files) - len(complete),
                "first_file_utc_day": min(files) if files else None,
                "last_file_utc_day": max(files) if files else None,
            }
            for day_text in calendar_dates:
                daily.append({
                    "inst_id": inst_id,
                    "utc_day": day_text,
                    "file_present": day_text in audits,
                    "audit": audits.get(day_text),
                })
    finally:
        if index is not None:
            index.close()

    complete_intersection = sorted(
        set.intersection(*instrument_complete.values()) if instrument_complete else set()
    )
    required_days = int(config["execution_evidence"]["minimum_complete_utc_days"])
    gate = _execution_gate(complete_intersection, required_days)
    admissions = _load_admission_ledger(Path(reports_root))
    if not all_dates:
        status = "not_started"
    elif not gate["passed"]:
        status = "collecting_execution_evidence"
    elif admissions["artifacts"] == 0:
        status = "execution_ready_no_shadow_candidate"
    else:
        status = "execution_ready_shadow_observations_present"
    try:
        current_health = audit_okx_microstructure(data_root, now=current)
    except (OSError, TypeError, ValueError) as exc:
        current_health = {"passed": False, "reason": "health_audit_error", "error": str(exc)}

    payload = {
        "schema_version": SHADOW_SCHEMA_VERSION,
        "kind": SHADOW_STATUS_KIND,
        "protocol_version": SHADOW_PROTOCOL_VERSION,
        "generated_at": _iso(current),
        "status": status,
        "shadow_config_sha256": config_sha,
        "admission_config_sha256": admission_config_sha,
        "execution_evidence": {
            "source": "okx_public_microstructure_ws",
            "trust_mode": TRUST_MODE,
            "closed_utc_day_only": True,
            "eligible_inst_ids": list(config["eligible_inst_ids"]),
            "requirements": dict(config["execution_evidence"]),
            "calendar_days_since_first_file": len(calendar_dates),
            "gate": gate,
            "per_instrument": per_instrument,
            "daily": daily,
            "blind_window_ledger_sha256": blind_sha,
            "source_file_count": len(source_files),
            "source_file_set_sha256": sha256_payload(source_files),
            "derived_index": {
                "authoritative": False,
                "relative_path": index_path.relative_to(evidence_root).as_posix(),
            },
            "current_watch_health": current_health,
        },
        "shadow_admissions": admissions,
        "semantics": dict(config["semantics"]),
        "conclusion": {
            "execution_data_ready": gate["passed"],
            "alpha_validated": False,
            "promotion_allowed": False,
            "demo_start_allowed": False,
            "order_entry_allowed": False,
        },
    }
    payload["status_sha256"] = sha256_payload(payload)
    return payload


def write_taker_shadow_status(
    status: dict,
    *,
    reports_root: str | Path = REPORTS_DIR,
) -> Path:
    """Atomically publish the mutable projection derived from immutable evidence."""
    body = dict(status)
    observed = body.pop("status_sha256", None)
    if observed != sha256_payload(body):
        raise CryptoTakerShadowError("taker shadow status hash mismatch")
    path = Path(reports_root) / "automation" / "crypto_taker_shadow" / "status.json"
    _assert_under(path, Path(reports_root), "taker shadow status")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(status, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    staging = path.with_name(f".{path.name}.tmp")
    try:
        staging.write_text(encoded + "\n", encoding="utf-8")
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
    return path
