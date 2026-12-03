"""A0: 严格回放不可变证据包。

将严格 PIT 回放的完整审计结果写入不可变 evidence 目录，绑定：
- protocol_id + protocol SHA256
- config (smart_regime) + config_hash
- code_commit (git rev-parse HEAD)
- 全部固定参数
- exact signal dates
- 每个 PIT/events 文件与 sidecar SHA
- 完整 audit JSON
- 逐日前向覆盖与缺失 symbol
- 指标和自引用逻辑 SHA

价格同时保存原始文件 physical SHA 与"规范化且截断到 <=as_of 的输入投影"logical SHA；
run/evidence 绑定 logical SHA，因未来 bar 追加造成的 physical SHA 变化不能改变既有逻辑结果。

参数必须符合冻结协议 `fixed_parameters` 与预注册窗口规则，否则 fail-closed：
预注册协议的意义就在于运行前钉死参数，事后拿别的参数生成"合规"证据包等于自证。

run_id 绑定窗口标识 + 全部内容（parameters/audit/metrics/价格逻辑 SHA）：
同一窗口的不同尝试写成同 window_key 下的不同 run_id（只增不改），
相同输入幂等返回；同 run_id 内容不同、缺文件、hash 不符、未来 schema/protocol 一律 fail-closed。
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

# 内容寻址哈希：唯一实现在 quantbox/core/hashing.py。此处保留私有别名以免
# 改动调用点与测试导入；不要在本文件重新实现，副本漂移会让跨模块交叉校验失效。
from quantbox.core.hashing import (
    canonical_json as _canonical_json,
    sha256_bytes as _sha256_bytes,
    sha256_file as _sha256_file,
)

# code_commit 解析：唯一实现在 quantbox/core/provenance.py。同样保留私有别名。
from quantbox.core.provenance import (  # noqa: F401 - 有意 re-export
    describe_code_commit_source as _describe_code_commit_source,
    resolve_code_commit as _resolve_code_commit,
    resolve_code_commit_str as _resolve_code_commit_str,
)

PROTOCOL_PATH = Path(__file__).parent / "protocols" / "ashare_strict_pit_decision_v1.json"

# 协议 fixed_parameters 中必须逐字段一致的键；缺失或不符一律 fail-closed。
PROTOCOL_FIXED_PARAMETER_KEYS = (
    "rebalance_days",
    "top_n",
    "cash",
    "primary_config",
    "with_events",
    "pit_aware",
    "strict_pit_replay",
    "min_technical_history_bars",
    "max_stale_days",
)

# 协议 fees 字段是自然语言描述，无法逐字比对；这里把它翻译成可校验的数值。
PROTOCOL_EXPECTED_FEES = {
    "slippage_bps": 10.0,
    "commission_rate": 0.00025,
    "min_commission": 5.0,
    "stamp_tax_sell": 0.0005,
}

_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
def load_protocol() -> dict:
    """Load and return the frozen protocol, raising on any issue."""
    if not PROTOCOL_PATH.is_file():
        raise RuntimeError(f"protocol file missing: {PROTOCOL_PATH}")
    try:
        return json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"protocol file unreadable: {exc}") from exc


def protocol_sha256() -> str:
    """SHA256 of the canonical protocol document.

    Hashing the parsed document (not raw bytes) keeps the digest identical
    across checkouts with different line endings; a CRLF clone must not look
    like a tampered protocol.  Any real field change still changes the digest.
    """
    return _sha256_bytes(_canonical_json(load_protocol()))


def protocol_file_sha256() -> str:
    """SHA256 of the raw protocol file bytes (recorded for reference only)."""
    return _sha256_file(PROTOCOL_PATH)


def check_protocol_conformance(
    parameters: dict,
    *,
    start_date: str | None,
    as_of: str | None,
    protocol: dict | None = None,
) -> list[str]:
    """Return protocol violations for this run; empty list means conformant.

    Binding a protocol SHA proves *which* protocol was claimed, not that the
    run obeyed it.  This check closes that gap: frozen parameters, fees and the
    pre-registered window rule (fixed start, forward-only as_of) are compared
    against the actual run parameters.
    """
    proto = protocol if protocol is not None else load_protocol()
    fixed = proto.get("fixed_parameters") or {}
    violations: list[str] = []

    for key in PROTOCOL_FIXED_PARAMETER_KEYS:
        if key not in fixed:
            continue
        expected = fixed[key]
        if key not in parameters:
            violations.append(
                f"parameter {key} missing; protocol freezes it at {expected!r}"
            )
        elif parameters[key] != expected:
            violations.append(
                f"parameter {key}={parameters[key]!r} violates frozen protocol "
                f"value {expected!r}"
            )

    fees = parameters.get("fees")
    if not isinstance(fees, dict):
        violations.append("parameter fees missing; protocol freezes ASHARE_FEES")
    else:
        for key, expected in PROTOCOL_EXPECTED_FEES.items():
            actual = fees.get(key)
            if actual is None or abs(float(actual) - expected) > 1e-12:
                violations.append(
                    f"fees.{key}={actual!r} violates frozen protocol value {expected!r}"
                )

    windows = proto.get("windows") or {}
    minimum = windows.get("minimum_window") or {}
    expanding = windows.get("expanding_window") or {}
    frozen_start = minimum.get("start_date")
    if frozen_start:
        if not start_date:
            violations.append(
                f"start_date missing; protocol freezes start at {frozen_start}"
            )
        elif start_date != frozen_start:
            violations.append(
                f"start_date={start_date} violates frozen protocol start "
                f"{frozen_start} (rolling windows are prohibited)"
            )

    minimum_as_of = minimum.get("as_of")
    if not as_of or not _ISO_DATE.match(str(as_of)):
        violations.append(f"as_of={as_of!r} must be an ISO YYYY-MM-DD date")
    elif minimum_as_of and expanding.get("as_of_rule") == "only_forward_expansion":
        if str(as_of) < str(minimum_as_of):
            violations.append(
                f"as_of={as_of} precedes the pre-registered minimum window "
                f"as_of {minimum_as_of} (only_forward_expansion)"
            )
    if start_date and not _ISO_DATE.match(str(start_date)):
        violations.append(f"start_date={start_date!r} must be an ISO YYYY-MM-DD date")

    return violations


def get_code_commit() -> str:
    """当前代码血缘 commit，解析不出来时返回 ``'unknown'``（调用方 fail-closed）。

    委托给 `quantbox.core.provenance`（唯一实现）：原子 release 目录名 ->
    校验过归属的 git HEAD -> unknown。此前这里只跑 `git rev-parse HEAD` 且
    **不校验返回格式**，因此在服务器 release（无 .git）上一律 unknown，而在
    落到无关父级 git 仓库下时又会返回格式正确但归属错误的 commit。
    """
    return _resolve_code_commit_str()


def get_code_commit_provenance() -> dict:
    """完整解析结果（含 ``source``/``detail``），供报告层留痕。

    ``source`` 是**非绑定**字段：不得加进 content_sha / evidence_logical_sha 的
    哈希载荷，否则会改变既有摘要并让已封存的 A2 证据校验失败。
    """
    return _resolve_code_commit()


def compute_run_id(
    protocol_id: str,
    start_date: str,
    as_of: str,
    signal_dates: list[str],
    config: str = "smart_regime",
    content_sha: str | None = None,
) -> str:
    """Deterministic run ID from protocol + window + signal dates + config.

    Without ``content_sha`` this is the *window key*: the identity of the
    pre-registered window, shared by every attempt on it.  With ``content_sha``
    it additionally binds the produced content, so a re-run that turns from
    blocked into valid gets its own immutable directory instead of colliding
    with the earlier attempt.
    """
    payload_obj = {
        "protocol_id": protocol_id,
        "start_date": start_date,
        "as_of": as_of,
        "signal_dates": sorted(signal_dates),
        "config": config,
    }
    if content_sha:
        payload_obj["content_sha256"] = content_sha
    return _sha256_bytes(_canonical_json(payload_obj))[:24]


def compute_price_logical_sha(
    price_manifest: dict[str, str],
) -> str:
    """Compute logical SHA from the truncated price manifest.

    price_manifest: {symbol: sha256_of_truncated_projection}
    The logical SHA binds the exact input projection (<=as_of), not the
    physical file which may grow with future bars.
    """
    payload = _canonical_json(price_manifest)
    return _sha256_bytes(payload)


def build_price_manifest(
    universe: dict,
    as_of: str | None = None,
) -> dict[str, str]:
    """Build {symbol: sha256} for the as_of-truncated price projection.

    Each symbol hashes a canonical JSON of (date, OHLCV) rows with
    ``date <= as_of`` when as_of is set. Future bar appends to the physical
    parquet must not change these digests for a frozen as_of.
    """
    import pandas as pd

    as_of_ts = pd.Timestamp(as_of).normalize() if as_of else None
    manifest: dict[str, str] = {}
    for sym in sorted(str(s) for s in universe):
        df = universe[sym]
        if df is None or getattr(df, "empty", True):
            continue
        frame = df
        if as_of_ts is not None:
            frame = df[df.index <= as_of_ts]
        if frame.empty:
            continue
        cols = [c for c in ("open", "high", "low", "close", "volume") if c in frame.columns]
        if "close" not in cols:
            continue
        rows = []
        for ts, row in frame[cols].iterrows():
            item = {"date": str(pd.Timestamp(ts).date())}
            for c in cols:
                val = row[c]
                item[c] = None if pd.isna(val) else float(val)
            rows.append(item)
        manifest[str(sym)] = _sha256_bytes(_canonical_json(rows))
    return manifest


def build_price_physical_manifest(
    price_dir: Path | str,
    symbols,
    *,
    suffix: str = "_1d.parquet",
) -> dict[str, dict]:
    """Build {symbol: {file, sha256, bytes}} for the raw price files on disk.

    Recorded alongside the logical manifest for provenance only: appending
    future bars legitimately changes these digests, so nothing binds to them.
    """
    folder = Path(price_dir)
    out: dict[str, dict] = {}
    for sym in sorted(str(s) for s in symbols):
        path = folder / f"{sym}{suffix}"
        if not path.is_file():
            out[sym] = {"file": path.name, "sha256": None, "bytes": None,
                        "status": "missing"}
            continue
        try:
            out[sym] = {
                "file": path.name,
                "sha256": _sha256_file(path),
                "bytes": path.stat().st_size,
                "status": "present",
            }
        except OSError as exc:
            out[sym] = {"file": path.name, "sha256": None, "bytes": None,
                        "status": f"unreadable:{type(exc).__name__}"}
    return out


def extract_pit_events_binding(audit: dict) -> dict[str, dict]:
    """Extract per-date PIT/events file+sidecar SHAs from strict replay audit."""
    binding: dict[str, dict] = {}
    for row in audit.get("dates") or []:
        if not isinstance(row, dict) or row.get("status") != "accepted":
            continue
        date_key = str(row.get("date") or "")
        if not date_key:
            continue
        binding[date_key] = {
            "pit_sha256": row.get("pit_sha256"),
            "pit_sidecar_sha256": row.get("pit_sidecar_sha256"),
            "event_sha256": row.get("event_sha256"),
            "event_sidecar_sha256": row.get("event_sidecar_sha256"),
        }
    return binding


def build_evidence(
    *,
    audit: dict,
    parameters: dict,
    signal_dates: list[str],
    start_date: str,
    as_of: str,
    price_manifest: dict[str, str] | None = None,
    price_physical_manifest: dict[str, dict] | None = None,
    metrics: dict | None = None,
) -> dict:
    """Build the complete evidence package.

    Returns a dict ready to be serialized as evidence.json.
    Fails closed if any required binding is missing or if the run parameters
    violate the frozen protocol.
    """
    protocol = load_protocol()
    proto_id = protocol.get("protocol_id")
    if proto_id != "ashare_strict_pit_decision_v1":
        raise RuntimeError(
            f"protocol_id mismatch: expected ashare_strict_pit_decision_v1, got {proto_id}"
        )

    if not as_of:
        raise RuntimeError("evidence requires as_of for reproducible price binding")
    if price_manifest is None:
        raise RuntimeError(
            "evidence requires price_manifest (truncated <=as_of logical projection); "
            "fail-closed to prevent unbound evidence"
        )
    if not isinstance(price_manifest, dict):
        raise RuntimeError("price_manifest must be a dict")

    proto_sha = protocol_sha256()
    code_commit = get_code_commit()
    if not code_commit or code_commit == "unknown":
        raise RuntimeError(
            "evidence requires resolvable git code_commit; fail-closed on unknown HEAD "
            f"({get_code_commit_provenance()['detail']})"
        )
    config = parameters.get("primary_config", "smart_regime")
    config_hash = parameters.get("config_hash")
    if not config_hash:
        raise RuntimeError(
            "evidence parameters must include config_hash; fail-closed on missing binding"
        )

    violations = check_protocol_conformance(
        parameters, start_date=start_date, as_of=as_of, protocol=protocol,
    )
    if violations:
        raise RuntimeError(
            "run violates frozen protocol "
            f"{proto_id}; fail-closed instead of issuing conformant-looking "
            "evidence: " + "; ".join(violations)
        )

    price_logical_sha = compute_price_logical_sha(price_manifest)
    pit_events_binding = extract_pit_events_binding(audit)

    window_key = compute_run_id(
        protocol_id=proto_id,
        start_date=start_date,
        as_of=as_of,
        signal_dates=signal_dates,
        config=config,
    )
    # run_id binds the produced content too, so a later attempt on the same
    # window (e.g. blocked -> valid on the same signal dates) lands in its own
    # immutable directory instead of being refused as a conflicting overwrite.
    content_sha = _sha256_bytes(_canonical_json({
        "protocol_sha256": proto_sha,
        "code_commit": code_commit,
        "config_hash": config_hash,
        "parameters": parameters,
        "price_logical_sha256": price_logical_sha,
        "price_physical_manifest": price_physical_manifest,
        "pit_events_binding": pit_events_binding,
        "audit": audit,
        "metrics": metrics,
    }))
    run_id = compute_run_id(
        protocol_id=proto_id,
        start_date=start_date,
        as_of=as_of,
        signal_dates=signal_dates,
        config=config,
        content_sha=content_sha,
    )

    # Self-referential logical SHA: hash of all bindings except itself
    binding_payload = _canonical_json({
        "run_id": run_id,
        "window_key": window_key,
        "content_sha256": content_sha,
        "protocol_id": proto_id,
        "protocol_sha256": proto_sha,
        "code_commit": code_commit,
        "config_hash": config_hash,
        "parameters": parameters,
        "signal_dates": sorted(signal_dates),
        "start_date": start_date,
        "as_of": as_of,
        "price_logical_sha256": price_logical_sha,
        "price_physical_manifest": price_physical_manifest,
        "pit_events_binding": pit_events_binding,
        "audit": audit,
        "metrics": metrics,
    })
    evidence_logical_sha = _sha256_bytes(binding_payload)

    evidence = {
        "schema_version": 1,
        "kind": "ashare_strict_pit_evidence",
        "run_id": run_id,
        "window_key": window_key,
        "content_sha256": content_sha,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protocol_id": proto_id,
        "protocol_sha256": proto_sha,
        "protocol_file_sha256": protocol_file_sha256(),
        "protocol_conformance": {
            "checked": True,
            "violations": [],
            "fixed_parameter_keys": list(PROTOCOL_FIXED_PARAMETER_KEYS),
        },
        "code_commit": code_commit,
        # 非绑定留痕：release_dir 与 git_head 的信任程度不同，把两条路径压成一个
        # "可解析"布尔值会让排查失去方向。刻意**不**进 content_sha /
        # evidence_logical_sha 的哈希载荷——加进去会改变既有摘要并让已封存的
        # A2 证据校验失败。
        "code_commit_source": _describe_code_commit_source(code_commit),
        "config_hash": config_hash,
        "parameters": parameters,
        "start_date": start_date,
        "as_of": as_of,
        "signal_dates": sorted(signal_dates),
        "price_logical_sha256": price_logical_sha,
        "price_manifest": price_manifest,
        "price_physical_manifest": price_physical_manifest,
        "pit_events_binding": pit_events_binding,
        "audit": audit,
        "metrics": metrics,
        "evidence_logical_sha256": evidence_logical_sha,
        "eligible_for_parameter_selection": False,
        "eligible_for_validation": False,
        "eligible_for_holdout": False,
        "eligible_for_promotion": False,
    }
    return evidence


def write_evidence(
    evidence_dir: Path,
    evidence: dict,
) -> Path:
    """Write evidence to immutable directory. Idempotent: same run_id with
    same content returns existing path; different content fails closed.

    Returns the path to evidence.json.
    """
    run_id = evidence.get("run_id")
    if not run_id:
        raise RuntimeError("evidence missing run_id")

    # Attempts on the same pre-registered window are grouped under window_key
    # and never overwrite each other (append-only audit trail).
    window_key = evidence.get("window_key")
    base_dir = evidence_dir / str(window_key) if window_key else evidence_dir
    target_dir = base_dir / run_id
    target_file = target_dir / "evidence.json"

    if target_file.exists():
        # Idempotent check: same logical SHA = OK, different = fail closed
        # (created_at is excluded from evidence_logical_sha256)
        try:
            existing_obj = json.loads(target_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            raise RuntimeError(
                f"existing evidence at {target_file} is corrupt; "
                "manual intervention required"
            )
        if existing_obj.get("evidence_logical_sha256") != evidence.get("evidence_logical_sha256"):
            raise RuntimeError(
                f"evidence run_id={run_id} already exists with different content; "
                "fail-closed to prevent overwrite. Use a new run_id or investigate."
            )
        return target_file

    target_dir.mkdir(parents=True, exist_ok=True)
    content = json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False)
    tmp = target_file.with_name("evidence.json.tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(target_file)
    return target_file


def verify_evidence(evidence_path: Path) -> dict:
    """Verify an existing evidence file's integrity.

    Returns {"valid": True/False, "errors": [...]}.
    """
    errors: list[str] = []
    if not evidence_path.is_file():
        return {"valid": False, "errors": ["evidence file missing"]}

    try:
        obj = json.loads(evidence_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"valid": False, "errors": [f"unreadable: {exc}"]}

    # Check schema
    if obj.get("schema_version") != 1:
        errors.append(f"unexpected schema_version: {obj.get('schema_version')}")
    if obj.get("kind") != "ashare_strict_pit_evidence":
        errors.append(f"unexpected kind: {obj.get('kind')}")

    # Verify protocol SHA still matches (canonical document, EOL independent)
    protocol: dict | None = None
    try:
        protocol = load_protocol()
        if obj.get("protocol_sha256") != protocol_sha256():
            errors.append(
                "protocol document has changed since evidence was created; "
                "evidence is no longer reproducible"
            )
    except RuntimeError:
        errors.append("protocol file missing or unreadable; cannot verify")

    # Re-check protocol conformance from the stored parameters
    params = obj.get("parameters")
    if not isinstance(params, dict):
        errors.append("parameters missing or not an object")
    elif protocol is not None:
        violations = check_protocol_conformance(
            params,
            start_date=obj.get("start_date"),
            as_of=obj.get("as_of"),
            protocol=protocol,
        )
        errors.extend(f"protocol violation: {v}" for v in violations)

    # Verify price logical SHA against stored manifest when present
    manifest = obj.get("price_manifest")
    if not isinstance(manifest, dict):
        errors.append("price_manifest missing or not an object")
    else:
        expected_price_sha = compute_price_logical_sha(manifest)
        if obj.get("price_logical_sha256") != expected_price_sha:
            errors.append(
                "price_logical_sha256 mismatch: price projection may have been tampered"
            )

    if not obj.get("config_hash"):
        errors.append("config_hash missing from evidence")

    # Verify self-referential logical SHA
    binding_payload = _canonical_json({
        "run_id": obj.get("run_id"),
        "window_key": obj.get("window_key"),
        "content_sha256": obj.get("content_sha256"),
        "protocol_id": obj.get("protocol_id"),
        "protocol_sha256": obj.get("protocol_sha256"),
        "code_commit": obj.get("code_commit"),
        "config_hash": obj.get("config_hash"),
        "parameters": obj.get("parameters"),
        "signal_dates": obj.get("signal_dates"),
        "start_date": obj.get("start_date"),
        "as_of": obj.get("as_of"),
        "price_logical_sha256": obj.get("price_logical_sha256"),
        "price_physical_manifest": obj.get("price_physical_manifest"),
        "pit_events_binding": obj.get("pit_events_binding"),
        "audit": obj.get("audit"),
        "metrics": obj.get("metrics"),
    })
    expected_sha = _sha256_bytes(binding_payload)
    if obj.get("evidence_logical_sha256") != expected_sha:
        errors.append("evidence_logical_sha256 mismatch: content may have been tampered")

    # Verify content SHA (binds parameters/audit/metrics into the run identity)
    expected_content_sha = _sha256_bytes(_canonical_json({
        "protocol_sha256": obj.get("protocol_sha256"),
        "code_commit": obj.get("code_commit"),
        "config_hash": obj.get("config_hash"),
        "parameters": obj.get("parameters"),
        "price_logical_sha256": obj.get("price_logical_sha256"),
        "price_physical_manifest": obj.get("price_physical_manifest"),
        "pit_events_binding": obj.get("pit_events_binding"),
        "audit": obj.get("audit"),
        "metrics": obj.get("metrics"),
    }))
    if obj.get("content_sha256") != expected_content_sha:
        errors.append("content_sha256 mismatch: content may have been tampered")

    # Verify window key and run_id
    common = dict(
        protocol_id=obj.get("protocol_id", ""),
        start_date=obj.get("start_date", ""),
        as_of=obj.get("as_of", ""),
        signal_dates=obj.get("signal_dates", []),
        config=(obj.get("parameters") or {}).get("primary_config", "smart_regime"),
    )
    expected_window_key = compute_run_id(**common)
    if obj.get("window_key") != expected_window_key:
        errors.append(f"window_key mismatch: expected {expected_window_key}")
    expected_run_id = compute_run_id(**common, content_sha=obj.get("content_sha256"))
    if obj.get("run_id") != expected_run_id:
        errors.append(f"run_id mismatch: expected {expected_run_id}")

    return {"valid": not errors, "errors": errors}
