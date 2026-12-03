"""A 股交易日历的不可变本地快照（唯一权威来源）。

为什么需要这个模块：`ashare_strict_pit_decision_v1` 的
`formal_gate_two_complete_months` 要求"该月**所有交易日**均有 accepted PIT/events"，
而 `strict_adjudicator.complete_months()` 拿到的日历是
``screen_backtest.prepare()`` 里的 ``idx_close.index`` 切片——也就是**从实时抓取的
指数日线推导出来的**。那个来源可重下、无 sidecar、无逐日 SHA 绑定，而且在本仓库
有前科：v81 修掉的 ``DEFAULT_INDEX_BARS=600`` 静默截断，正是它无声地给出比请求更
短的窗口。

用它当完整性判定的基准尺，后果是不对称的：

  * 指数日线**少**了 8 月某一天 -> 那天从日历里消失 -> 该天没有 accepted 快照也
    不再算缺失 -> 月份被判为完整 -> **假通过**。这是危险的那个方向。
  * 指数日线**多**出一天 -> 假不完整。这个方向只是白等，能自己暴露。

因此完整性判定必须对照一把**被钉住的**尺子。

设计边界（冻结，改动会改变判定语义）：

  * **联网只发生在 `refresh_calendar_snapshot()`**（"日历刷新任务"）。
    `load_trading_days()` / `cross_check_index_calendar()` 全程只读本地快照，
    gap monitor 与 A3 判定都走后两者，禁止联网。baostock 只在刷新函数体内 import。
  * **按版本追加，禁止覆盖**。快照文件名带 UTC 时间戳；已存在的文件一律不改写。
  * **刷新失败时保留上一份已验证快照**。旧快照若仍覆盖目标日期即可继续使用；
    否则 fail-closed，**禁止**退回 ``bdate_range`` 工作日推算，也禁止从 PIT
    已 accepted 的日期反推（那与被测物同源，等于自己证明自己）。
  * 仓库测试 fixture 只能用于测试，不得成为生产日历的静默 fallback（有测试钉住）。

sidecar 校验的五条：日期格式、严格单调递增、无重复、覆盖目标区间、内容 SHA。
"""

from __future__ import annotations

import json
import os
import re
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from quantbox.core.hashing import canonical_json, sha256_bytes, sha256_file
from quantbox.paths import DATA_DIR

__all__ = [
    "CALENDAR_DIR",
    "CALENDAR_KIND",
    "CALENDAR_SCHEMA_VERSION",
    "CALENDAR_SIDECAR_SCHEMA_VERSION",
    "SOURCE_BAOSTOCK",
    "TradingCalendarError",
    "cross_check_index_calendar",
    "fetch_baostock_trading_days",
    "list_calendar_snapshots",
    "load_trading_days",
    "refresh_calendar_snapshot",
    "sidecar_path_for",
    "verify_calendar_snapshot",
]

CALENDAR_DIR = DATA_DIR / "calendar"
CALENDAR_KIND = "ashare_trading_calendar_snapshot"
CALENDAR_SCHEMA_VERSION = 1
CALENDAR_SIDECAR_SCHEMA_VERSION = 1
SOURCE_BAOSTOCK = "baostock"

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SNAPSHOT_RE = re.compile(r"ashare_trading_days_(\d{8}T\d{6}Z)\.parquet")
_TRADE_DATE_COLUMN = "trade_date"


class TradingCalendarError(RuntimeError):
    """交易日历的 fail-closed 契约错误。"""


def sidecar_path_for(data_path: Path | str) -> Path:
    """快照 sidecar 路径（与 sync_manifest 同一命名约定，便于人工核对）。"""
    path = Path(data_path)
    return path.with_suffix(path.suffix + ".sync.json")


def _iso(value: object) -> str:
    """把日期类输入规范成 ``YYYY-MM-DD``；不合法直接抛。"""
    if isinstance(value, str) and _DATE_RE.fullmatch(value):
        return value
    try:
        return pd.Timestamp(value).date().isoformat()
    except (ValueError, TypeError) as exc:
        raise TradingCalendarError(f"not a date: {value!r}") from exc


def _content_sha(trade_dates: list[str]) -> str:
    """交易日集合的内容摘要——与文件字节无关，parquet 编码变化不改变它。"""
    return sha256_bytes(canonical_json({
        "kind": CALENDAR_KIND,
        "schema_version": CALENDAR_SCHEMA_VERSION,
        "trade_dates": trade_dates,
    }))


def _check_date_sequence(trade_dates: object) -> list[str]:
    """格式 + 严格单调递增 + 无重复。任何一条不满足即抛。"""
    if not isinstance(trade_dates, (list, tuple)) or not trade_dates:
        raise TradingCalendarError("trade_dates must be a non-empty list")
    out: list[str] = []
    previous: str | None = None
    for raw in trade_dates:
        if not isinstance(raw, str) or not _DATE_RE.fullmatch(raw):
            raise TradingCalendarError(f"trade date not ISO YYYY-MM-DD: {raw!r}")
        try:
            date.fromisoformat(raw)
        except ValueError as exc:
            raise TradingCalendarError(f"impossible trade date: {raw!r}") from exc
        if previous is not None and raw <= previous:
            # 重复与乱序合成一条：两者都会让"逐日比对"静默错位。
            raise TradingCalendarError(
                f"trade_dates must be strictly increasing: {previous!r} -> {raw!r}"
            )
        previous = raw
        out.append(raw)
    return out


# ---------------------------------------------------------------- 联网：仅刷新

def fetch_baostock_trading_days(start: object, end: object) -> list[str]:
    """从 baostock 取 ``[start, end]`` 内的交易日（**唯一联网入口**）。

    baostock 独立于当前新浪/东财行情链路，因此它对行情源的故障不敏感；同时它自己
    维护临时休市与交易安排修订，比仓库内人工维护的年度日历更不容易腐烂。
    """
    start_s, end_s = _iso(start), _iso(end)
    if start_s > end_s:
        raise TradingCalendarError(f"empty range: {start_s} > {end_s}")

    # 局部 import：本模块的只读路径不得因为 baostock 缺失或联网而受影响。
    from quantbox.data.ashare import _ensure_baostock_login

    if not _ensure_baostock_login():
        raise TradingCalendarError("baostock login failed; refusing to guess a calendar")
    import baostock as bs

    rs = bs.query_trade_dates(start_date=start_s, end_date=end_s)
    if rs.error_code != "0":
        raise TradingCalendarError(
            f"baostock query_trade_dates failed: {rs.error_code} {rs.error_msg}"
        )
    days: list[str] = []
    while rs.next():
        row = rs.get_row_data()
        if len(row) < 2:
            raise TradingCalendarError(f"unexpected baostock row: {row!r}")
        day, is_trading = str(row[0]).strip(), str(row[1]).strip()
        if is_trading == "1":
            days.append(_iso(day))
    if not days:
        raise TradingCalendarError(
            f"baostock returned no trading day in {start_s}..{end_s}; fail-closed "
            "instead of publishing an empty calendar that would make every month "
            "look complete"
        )
    return _check_date_sequence(sorted(days))


def refresh_calendar_snapshot(
    start: object,
    end: object,
    *,
    calendar_dir: Path | str | None = None,
    fetcher=None,
    now: datetime | None = None,
) -> dict:
    """抓一份新交易日历并按版本追加落盘。

    ``fetcher`` 只为测试注入；生产默认走 `fetch_baostock_trading_days`。
    返回 ``{"path", "sidecar", "trade_dates", "created", ...}``。
    """
    directory = Path(calendar_dir) if calendar_dir is not None else CALENDAR_DIR
    fetch = fetcher or fetch_baostock_trading_days
    start_s, end_s = _iso(start), _iso(end)

    queried_at = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    trade_dates = _check_date_sequence(list(fetch(start_s, end_s)))
    if trade_dates[0] < start_s or trade_dates[-1] > end_s:
        raise TradingCalendarError(
            "fetched calendar exceeds the requested range: "
            f"{trade_dates[0]}..{trade_dates[-1]} not within {start_s}..{end_s}"
        )

    directory.mkdir(parents=True, exist_ok=True)
    stamp = queried_at.strftime("%Y%m%dT%H%M%SZ")
    target = directory / f"ashare_trading_days_{stamp}.parquet"
    if target.exists() or sidecar_path_for(target).exists():
        # 追加式：同一秒内重复刷新也不覆盖既有版本。
        raise TradingCalendarError(
            f"refusing to overwrite an existing calendar snapshot: {target.name}"
        )

    frame = pd.DataFrame({_TRADE_DATE_COLUMN: trade_dates})
    tmp = target.with_name(target.name + ".tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, target)

    sidecar = {
        "sidecar_schema_version": CALENDAR_SIDECAR_SCHEMA_VERSION,
        "kind": CALENDAR_KIND,
        "schema_version": CALENDAR_SCHEMA_VERSION,
        "source": SOURCE_BAOSTOCK if fetcher is None else "injected_fetcher",
        "queried_at": queried_at.isoformat(),
        "requested_start": start_s,
        "requested_end": end_s,
        "coverage_start": trade_dates[0],
        "coverage_end": trade_dates[-1],
        "trade_day_count": len(trade_dates),
        "content_sha256": _content_sha(trade_dates),
        "data_sha256": sha256_file(target),
        "closed": True,
        "audit_passed": True,
    }
    sidecar_target = sidecar_path_for(target)
    tmp_side = sidecar_target.with_name(sidecar_target.name + ".tmp")
    tmp_side.write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(tmp_side, sidecar_target)

    # 自校验：刚写出来的东西必须能通过只读校验，否则删掉，不留半成品。
    check = verify_calendar_snapshot(target)
    if not check["valid"]:
        target.unlink(missing_ok=True)
        sidecar_target.unlink(missing_ok=True)
        raise TradingCalendarError(
            f"self-check failed for a freshly written snapshot: {check['errors']}"
        )
    return {
        "path": target,
        "sidecar_path": sidecar_target,
        "sidecar": sidecar,
        "trade_dates": trade_dates,
        "created": True,
    }


# ------------------------------------------------------------ 只读：校验与读取

def list_calendar_snapshots(calendar_dir: Path | str | None = None) -> list[Path]:
    """按版本时间戳升序列出快照（最新在最后）。"""
    directory = Path(calendar_dir) if calendar_dir is not None else CALENDAR_DIR
    if not directory.is_dir():
        return []
    found = [
        p for p in directory.glob("ashare_trading_days_*.parquet")
        if not p.is_symlink() and _SNAPSHOT_RE.fullmatch(p.name)
    ]
    return sorted(found, key=lambda p: p.name)


def verify_calendar_snapshot(path: Path | str) -> dict:
    """只读校验一份快照。返回 ``{"valid", "errors", "trade_dates", "sidecar"}``。

    五条：日期格式、严格单调递增（含无重复）、sidecar 覆盖字段与实际一致、
    内容 SHA、数据文件 SHA。
    """
    path = Path(path)
    errors: list[str] = []
    if path.is_symlink() or not path.is_file():
        return {"valid": False, "errors": ["snapshot missing or not a regular file"],
                "trade_dates": [], "sidecar": {}}
    side_path = sidecar_path_for(path)
    if side_path.is_symlink() or not side_path.is_file():
        return {"valid": False, "errors": ["sidecar missing or not a regular file"],
                "trade_dates": [], "sidecar": {}}
    try:
        sidecar = json.loads(side_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return {"valid": False, "errors": [f"unreadable sidecar: {exc}"],
                "trade_dates": [], "sidecar": {}}
    if not isinstance(sidecar, dict):
        return {"valid": False, "errors": ["sidecar is not an object"],
                "trade_dates": [], "sidecar": {}}

    if sidecar.get("kind") != CALENDAR_KIND:
        errors.append(f"unexpected kind: {sidecar.get('kind')!r}")
    if sidecar.get("sidecar_schema_version") != CALENDAR_SIDECAR_SCHEMA_VERSION:
        errors.append(
            f"unexpected sidecar_schema_version: {sidecar.get('sidecar_schema_version')!r}"
        )
    if sidecar.get("schema_version") != CALENDAR_SCHEMA_VERSION:
        errors.append(f"unexpected schema_version: {sidecar.get('schema_version')!r}")
    if sidecar.get("closed") is not True or sidecar.get("audit_passed") is not True:
        errors.append("snapshot not closed/audited")
    if not sidecar.get("source"):
        errors.append("sidecar missing source")
    if not sidecar.get("queried_at"):
        errors.append("sidecar missing queried_at")

    try:
        frame = pd.read_parquet(path, columns=[_TRADE_DATE_COLUMN])
    except Exception as exc:  # noqa: BLE001 - 只记录类型，不吞掉判定
        return {"valid": False, "errors": [f"unreadable snapshot: {type(exc).__name__}"],
                "trade_dates": [], "sidecar": sidecar}

    trade_dates: list[str] = []
    try:
        trade_dates = _check_date_sequence([str(v) for v in frame[_TRADE_DATE_COLUMN]])
    except TradingCalendarError as exc:
        errors.append(str(exc))

    if trade_dates:
        if sidecar.get("coverage_start") != trade_dates[0]:
            errors.append(
                f"coverage_start mismatch: sidecar={sidecar.get('coverage_start')!r} "
                f"data={trade_dates[0]!r}"
            )
        if sidecar.get("coverage_end") != trade_dates[-1]:
            errors.append(
                f"coverage_end mismatch: sidecar={sidecar.get('coverage_end')!r} "
                f"data={trade_dates[-1]!r}"
            )
        if int(sidecar.get("trade_day_count", -1)) != len(trade_dates):
            errors.append("trade_day_count mismatch")
        if sidecar.get("content_sha256") != _content_sha(trade_dates):
            errors.append("content_sha256 mismatch: calendar content may be tampered")
    if sidecar.get("data_sha256") != sha256_file(path):
        errors.append("data_sha256 mismatch: snapshot bytes changed after sealing")

    return {
        "valid": not errors,
        "errors": errors,
        "trade_dates": trade_dates,
        "sidecar": sidecar,
    }


def load_trading_days(
    required_start: object,
    required_end: object,
    *,
    calendar_dir: Path | str | None = None,
) -> dict:
    """只读取出覆盖 ``[required_start, required_end]`` 的交易日（**不联网**）。

    选最新的一份**校验通过且覆盖目标区间**的快照。找不到就 fail-closed：
    绝不退回工作日推算，也绝不从已 accepted 的 PIT 日期反推。
    """
    start_s, end_s = _iso(required_start), _iso(required_end)
    if start_s > end_s:
        raise TradingCalendarError(f"empty range: {start_s} > {end_s}")

    snapshots = list_calendar_snapshots(calendar_dir)
    rejected: list[dict] = []
    for path in reversed(snapshots):
        check = verify_calendar_snapshot(path)
        if not check["valid"]:
            rejected.append({"path": path.name, "reason": check["errors"]})
            continue
        side = check["sidecar"]
        # 覆盖判定用**被查询的区间**（requested_*），不是交易日极值（coverage_*）。
        # 前者才是"这一段我们问过了，答案是完整的"；用后者会让 1 月 1 日休市这类
        # 情况被误判成没覆盖（实测快照 requested 2026-01-01..12-31，
        # coverage 2026-01-05..12-31，冻结 2026-01 会无故 fail-closed）。
        asked_start = side.get("requested_start") or side.get("coverage_start")
        asked_end = side.get("requested_end") or side.get("coverage_end")
        if (asked_start or "9999") > start_s or (asked_end or "") < end_s:
            rejected.append({
                "path": path.name,
                "reason": [
                    "does not cover the required range: "
                    f"queried {asked_start}..{asked_end} "
                    f"(trading days {side.get('coverage_start')}.."
                    f"{side.get('coverage_end')}) vs {start_s}..{end_s}"
                ],
            })
            continue
        window = [d for d in check["trade_dates"] if start_s <= d <= end_s]
        return {
            "trade_dates": window,
            "snapshot": path,
            "snapshot_name": path.name,
            "sidecar": side,
            "required_start": start_s,
            "required_end": end_s,
            "rejected_snapshots": rejected,
        }
    raise TradingCalendarError(
        f"no verified calendar snapshot covers {start_s}..{end_s}; fail-closed. "
        "Refresh the calendar (networked task) — do not fall back to business-day "
        f"arithmetic or to accepted PIT dates. rejected={rejected}"
    )


# -------------------------------------------------------------------- 交叉校验

def cross_check_index_calendar(
    trade_dates,
    index_trading_days,
    *,
    start: object | None = None,
    end: object | None = None,
) -> dict:
    """把权威日历与 ``fetch_index_daily`` 派生的已收盘交易日逐日比对。

    冲突**不自动择一**：返回冲突清单与 ``blocked_dates``，由调用方阻止这些日期进入
    accepted ledger。两个方向都要报：

      * ``index_day_missing_from_calendar``：指数有 bar、权威日历没有这一天；
      * ``calendar_day_missing_from_index``：权威日历有、指数没有（可能是指数源
        静默漏了一天——正是会把不完整月假判为完整的那个方向）。

    比对窗口截到两侧共同覆盖的区间：指数数据天然滞后于日历，把滞后当成冲突只会
    制造噪音，掩盖真冲突。
    """
    authoritative = sorted({_iso(d) for d in trade_dates})
    observed = sorted({_iso(d) for d in index_trading_days})
    if not authoritative:
        raise TradingCalendarError("authoritative calendar is empty; nothing to check")

    low = _iso(start) if start is not None else authoritative[0]
    high = _iso(end) if end is not None else authoritative[-1]
    if observed:
        # 共同窗口：不把"指数还没更新到最新一天"算成冲突。
        low = max(low, observed[0])
        high = min(high, observed[-1])

    auth_window = [d for d in authoritative if low <= d <= high]
    obs_window = [d for d in observed if low <= d <= high]
    auth_set, obs_set = set(auth_window), set(obs_window)

    conflicts = [
        {"date": d, "kind": "index_day_missing_from_calendar"}
        for d in sorted(obs_set - auth_set)
    ] + [
        {"date": d, "kind": "calendar_day_missing_from_index"}
        for d in sorted(auth_set - obs_set)
    ]
    return {
        "agree": not conflicts,
        "comparison_window": [low, high] if auth_window or obs_window else None,
        "authoritative_days": len(auth_window),
        "index_days": len(obs_window),
        "conflicts": conflicts,
        "blocked_dates": sorted({c["date"] for c in conflicts}),
        "note": (
            "conflicts are never auto-resolved; blocked_dates must not enter the "
            "accepted corpus ledger"
        ),
    }
