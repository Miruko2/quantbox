"""A 股严格语料的 append-only 权威台账（corpus ledger）。

它填的是逐日 SHA 填不上的那个洞：证据包里的 per-date SHA 能证明"这一天是什么"，
但**完整性是一个关于缺失的断言，而缺失没法被哈希**。因此需要一份只增不改的台账，
逐条登记"哪一天被权威轨接受过"，以及"某个月的分母当时被冻结成哪些交易日"。

三条不变量，全部是被强制的，不是约定：

  1. **只增不改**。每条 entry 绑定前一条的 ``entry_sha256`` 形成哈希链；链的顺序
     是**实际追加顺序**，不是 market date 顺序（允许历史日期后来补登，但禁止为了
     排序而重写旧链）。读者不得假设链是按 market date 时间序的——schema 里用
     ``chain_order_is_append_order`` 明说这件事。
  2. **同一 market date 重复登记必须逐字节一致**。SHA 相同 = 幂等 no-op；SHA 不同
     = fail-closed，绝不覆盖、也绝不追加第二个"新版真相"。
  3. **月份分母先冻结后使用**。A3 用的是 ledger 里被冻结的月份交易日清单，不是运行时
     重读"最新日历"。

关于第 3 条的一个刻意设计（与最初方案不同，理由写在这里以免被当成实现疏漏）：
在 8 月开始前冻结 2026-08 / 2026-09，冻的其实是一份**尚未发生的预告日历**。
交易所的休市与调休安排偶尔会在事后修订，因此"冻结"必须配一条可审计的修订通道，
否则只有两个坏结局——要么运行时静默重读最新日历（等于没冻），要么带着一份已知错误的
分母去做正式判定。所以：

  * 每次 reconcile 都把冻结清单与当前权威快照逐日比对；
  * 不一致即 blocker ``frozen_month_calendar_diverged``，并**拒绝**追加该月任何
    accepted 日，直到有人显式处理；
  * 处理方式是追加一条 ``month_denominator_amendment``（带 reason 与新清单），
    **原冻结条目永久保留**，A3 使用最新一条有效冻结并在制品里同时报出修订历史。

只读/离线契约：``reconcile()`` 只读本地日历快照、PIT/events 与它们的 sidecar，
不联网。指数交叉校验的结果由调用方传入；传不进来就记 ``degraded``，**不**因此抹掉
已经满足冻结契约的 accepted 日。真实日历冲突则阻止受影响日期入账。

接受判据复用 `corpus_gap_monitor._verify_day`（它本身复用
`ScreenBacktest._verify_replay_sidecar`），本模块不复制 closed/audit_passed/
date/dataset 任何一条。
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import time
from contextlib import contextmanager

from quantbox.core.hashing import canonical_json, sha256_bytes, sha256_file
from quantbox.core.provenance import resolve_code_commit_str
from quantbox.data.trading_calendar import TradingCalendarError, load_trading_days
from quantbox.live.process_lock import AlreadyRunningError, ProcessLock
from quantbox.paths import DATA_DIR

__all__ = [
    "AUTHORITY_ID",
    "LEDGER_SCHEMA_VERSION",
    "ROLE_AUTHORITATIVE",
    "ROLE_REPLAY_ONLY",
    "CorpusLedgerError",
    "ENTRY_ACCEPTED_DAY",
    "ENTRY_HEADER",
    "ENTRY_MONTH_AMENDMENT",
    "ENTRY_MONTH_DENOMINATOR",
    "amend_month_denominator",
    "append_entry",
    "CORPUS_AUTHORITY_BINDING_SCHEMA_VERSION",
    "CORPUS_BINDING_KIND",
    "authority_contract_path",
    "build_corpus_authority_binding",
    "create_authority_contract",
    "frozen_month_divergence",
    "default_ledger_path",
    "freeze_month_denominator",
    "frozen_month_denominator",
    "load_authority_contract",
    "read_ledger",
    "reconcile",
    "verify_authority",
    "verify_chain",
]

# 轨道族标识。刻意与主机名/路径无关：从校验过的备份在另一台机器上恢复出同一份
# ledger 与同样的字节，仍应是合法的同一条轨。
#
# **但它单独不足以区分权威轨与本机回放轨**——它只是一个可以照抄的字符串，本机实测
# 生成的 ledger 里写的也是同一个值。区分身份靠的是 authority contract：它绑定该
# ledger 的 genesis（header）entry SHA（含 appended_at 与 code_commit，因此每条
# ledger 实例唯一）与显式的 role，并有自引用 contract SHA。A3 校验的是 contract SHA
# 与 genesis，而不是这个字符串。
AUTHORITY_ID = "ashare_corpus_authority_v1"
LEDGER_SCHEMA_VERSION = 1

# 角色：只有 authoritative 的 ledger 能进 A3；本机回放/测试制品必须是 replay_only。
ROLE_AUTHORITATIVE = "authoritative"
ROLE_REPLAY_ONLY = "replay_only"
AUTHORITY_CONTRACT_SCHEMA_VERSION = 1

# 事务锁等待上限：timer 与手工补跑并发时短暂排队是正常的。
LOCK_TIMEOUT_S = 30.0

ENTRY_HEADER = "header"
ENTRY_MONTH_DENOMINATOR = "month_denominator"
ENTRY_MONTH_AMENDMENT = "month_denominator_amendment"
ENTRY_ACCEPTED_DAY = "accepted_day"

_GENESIS = "0" * 64


class CorpusLedgerError(RuntimeError):
    """台账契约违反（fail-closed；绝不覆盖既有条目）。"""


def default_ledger_path(data_root: Path | str = DATA_DIR) -> Path:
    return Path(data_root) / "ledger" / "ashare_corpus_ledger.jsonl"


def authority_contract_path(ledger_path: Path | str) -> Path:
    """authority contract 与 ledger 同目录同名（.authority.json）。"""
    path = Path(ledger_path)
    return path.with_name(path.name + ".authority.json")


@contextmanager
def _ledger_lock(path: Path, *, timeout_s: float = LOCK_TIMEOUT_S):
    """跨进程独占锁，覆盖**整个** read/check/append 事务。

    只锁最后那次 write 是不够的：append 的形状是"读全链 -> 校验 -> 追加"，两个
    writer（服务器 timer 与手工补跑）可能同时读到同一个 seq 与 prev_sha256，
    随后各写一行，直接把链写断。所以锁必须包住读与写。
    """
    lock_path = path.with_name(path.name + ".lock")
    if lock_path.is_symlink():
        raise CorpusLedgerError(f"ledger lock must not be a symlink: {lock_path}")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = ProcessLock(lock_path)
    deadline = time.monotonic() + max(0.0, timeout_s)
    while True:
        try:
            lock.acquire()
            break
        except AlreadyRunningError as exc:
            if time.monotonic() >= deadline:
                raise CorpusLedgerError(
                    f"timed out waiting for the ledger lock: {lock_path}"
                ) from exc
            time.sleep(0.02)
    try:
        yield
    finally:
        lock.release()


# ------------------------------------------------------------------ 链：读与校验

def _entry_sha(body: dict) -> str:
    payload = {k: v for k, v in body.items() if k != "entry_sha256"}
    return sha256_bytes(canonical_json(payload))


def read_ledger(path: Path | str) -> list[dict]:
    """读出全部条目；空文件返回 []。损坏行 fail-closed（不跳过）。"""
    path = Path(path)
    if path.is_symlink():
        raise CorpusLedgerError(f"ledger must not be a symlink: {path}")
    if not path.is_file():
        return []
    entries: list[dict] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CorpusLedgerError(
                f"corrupt ledger line {lineno}: {exc}; refusing to skip it"
            ) from exc
        if not isinstance(obj, dict):
            raise CorpusLedgerError(f"ledger line {lineno} is not an object")
        entries.append(obj)
    return entries


def verify_chain(entries: list[dict]) -> dict:
    """逐条重算哈希链。返回 ``{"valid", "errors", "tail_sha256", "length"}``。"""
    errors: list[str] = []
    previous = _GENESIS
    for index, entry in enumerate(entries):
        if entry.get("seq") != index:
            errors.append(f"entry {index}: seq mismatch ({entry.get('seq')!r})")
        if entry.get("prev_sha256") != previous:
            errors.append(
                f"entry {index}: prev_sha256 broken (chain may have been rewritten)"
            )
        expected = _entry_sha(entry)
        if entry.get("entry_sha256") != expected:
            errors.append(f"entry {index}: entry_sha256 mismatch")
            previous = entry.get("entry_sha256") or expected
        else:
            previous = expected
    return {
        "valid": not errors,
        "errors": errors,
        "tail_sha256": previous,
        "length": len(entries),
    }


def append_entry(path: Path | str, body: dict) -> dict:
    """原子追加一条 entry（持锁完成读/校验/写整个事务）。"""
    path = Path(path)
    with _ledger_lock(path):
        return _append_locked(path, body)


def _append_locked(path: Path, body: dict) -> dict:
    """追加实现；**调用方必须已持有 `_ledger_lock`**（ProcessLock 不可重入）。"""
    entries = read_ledger(path)
    chain = verify_chain(entries)
    if not chain["valid"]:
        raise CorpusLedgerError(
            f"refusing to append onto a broken chain: {chain['errors']}"
        )
    entry = {
        "seq": len(entries),
        "prev_sha256": chain["tail_sha256"],
        "appended_at": datetime.now(timezone.utc).isoformat(),
        "authority_id": AUTHORITY_ID,
        "code_commit": resolve_code_commit_str(),
        **body,
    }
    entry["entry_sha256"] = _entry_sha(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, ensure_ascii=False, sort_keys=True, allow_nan=False)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return entry


def _ensure_header_locked(path: Path) -> None:
    """持锁下确保 header 存在（幂等）。"""
    if read_ledger(path):
        return
    _append_locked(path, {
        "kind": ENTRY_HEADER,
        "schema_version": LEDGER_SCHEMA_VERSION,
        # 读者不得假设链是按 market date 时间序的：允许历史日期后来补登。
        "chain_order_is_append_order": True,
        "note": (
            "append-only; a market date is registered at most once, and a differing "
            "SHA for an already registered date is fail-closed, never a second truth"
        ),
    })


# ------------------------------------------------------------ authority contract

def _contract_sha(body: dict) -> str:
    payload = {k: v for k, v in body.items() if k != "contract_sha256"}
    return sha256_bytes(canonical_json(payload))


def create_authority_contract(
    role: str,
    *,
    ledger_path: Path | str | None = None,
    data_root: Path | str = DATA_DIR,
    note: str | None = None,
) -> dict:
    """为一条 ledger 冻结它的身份契约。已存在则幂等（不同内容 fail-closed）。

    为什么需要它：``authority_id`` 只是一个可以照抄的字符串——本机实测生成的 ledger
    里写的也是同一个值。契约绑定**这一条** ledger 的 genesis entry SHA（header 含
    appended_at 与 code_commit，因此逐实例唯一）与显式 role，A3 校验的是契约 SHA
    与 genesis，而不是那个字符串。
    """
    if role not in (ROLE_AUTHORITATIVE, ROLE_REPLAY_ONLY):
        raise CorpusLedgerError(
            f"role must be {ROLE_AUTHORITATIVE!r} or {ROLE_REPLAY_ONLY!r}: {role!r}"
        )
    path = Path(ledger_path) if ledger_path else default_ledger_path(data_root)
    with _ledger_lock(path):
        _ensure_header_locked(path)
        entries = read_ledger(path)
        chain = verify_chain(entries)
        if not chain["valid"]:
            raise CorpusLedgerError(f"ledger chain is broken: {chain['errors']}")
        genesis = entries[0]
        body = {
            "schema_version": AUTHORITY_CONTRACT_SCHEMA_VERSION,
            "kind": "ashare_corpus_authority_contract",
            "authority_id": AUTHORITY_ID,
            "authoritative_corpus_role": role,
            "ledger_schema_version": LEDGER_SCHEMA_VERSION,
            "ledger_file_name": path.name,
            "genesis_entry_sha256": genesis["entry_sha256"],
            "genesis_appended_at": genesis.get("appended_at"),
            "genesis_code_commit": genesis.get("code_commit"),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "note": note or "",
            "eligible_for_formal_gate": role == ROLE_AUTHORITATIVE,
        }
        body["contract_sha256"] = _contract_sha(body)

        target = authority_contract_path(path)
        if target.is_symlink():
            raise CorpusLedgerError(f"authority contract must not be a symlink: {target}")
        if target.is_file():
            existing = load_authority_contract(path)
            comparable = ("genesis_entry_sha256", "authoritative_corpus_role",
                          "authority_id", "ledger_schema_version")
            if all(existing.get(k) == body[k] for k in comparable):
                return {"created": False, "idempotent": True, "contract": existing}
            raise CorpusLedgerError(
                "an authority contract already exists with different bindings; "
                "refusing to relabel a ledger in place"
            )
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(
            json.dumps(body, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(tmp, target)
        return {"created": True, "idempotent": False, "contract": body}


def load_authority_contract(ledger_path: Path | str) -> dict:
    target = authority_contract_path(ledger_path)
    if target.is_symlink() or not target.is_file():
        raise CorpusLedgerError(
            f"no authority contract next to {Path(ledger_path).name}; run "
            "`corpus-ledger init --role ...` before using this ledger"
        )
    try:
        obj = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CorpusLedgerError(f"unreadable authority contract: {exc}") from exc
    if not isinstance(obj, dict):
        raise CorpusLedgerError("authority contract is not an object")
    return obj


def verify_authority(
    ledger_path: Path | str | None = None,
    *,
    data_root: Path | str = DATA_DIR,
    require_role: str | None = ROLE_AUTHORITATIVE,
) -> dict:
    """校验契约自身、契约与 ledger genesis 的绑定、以及整条链。

    A3 必须走这里：只比 ``authority_id`` 字符串等于什么都没验。
    """
    path = Path(ledger_path) if ledger_path else default_ledger_path(data_root)
    contract = load_authority_contract(path)
    errors: list[str] = []
    if contract.get("schema_version") != AUTHORITY_CONTRACT_SCHEMA_VERSION:
        errors.append(f"unexpected contract schema_version: {contract.get('schema_version')!r}")
    if contract.get("contract_sha256") != _contract_sha(contract):
        errors.append("contract_sha256 mismatch: the contract may have been edited")
    if contract.get("authority_id") != AUTHORITY_ID:
        errors.append(f"unexpected authority_id: {contract.get('authority_id')!r}")
    if contract.get("ledger_schema_version") != LEDGER_SCHEMA_VERSION:
        errors.append("ledger_schema_version mismatch")

    entries = read_ledger(path)
    chain = verify_chain(entries)
    if not entries:
        errors.append("ledger is empty; no genesis to bind")
    else:
        if not chain["valid"]:
            errors.extend(f"chain: {e}" for e in chain["errors"])
        if entries[0].get("entry_sha256") != contract.get("genesis_entry_sha256"):
            errors.append(
                "genesis mismatch: this contract does not belong to this ledger "
                "(a copied contract or a different corpus)"
            )
    role = contract.get("authoritative_corpus_role")
    if require_role is not None and role != require_role:
        errors.append(
            f"role is {role!r}, but {require_role!r} is required for this operation"
        )
    return {
        "valid": not errors,
        "errors": errors,
        "role": role,
        "contract_sha256": contract.get("contract_sha256"),
        "genesis_entry_sha256": contract.get("genesis_entry_sha256"),
        "ledger_tail_sha256": chain["tail_sha256"],
        "chain_length": chain["length"],
        "ledger_path": path.as_posix(),
    }


# -------------------------------------------------------------- 月份分母：冻结

def _month_days(month: str, *, calendar_dir=None) -> dict:
    """从权威日历快照取出该月交易日清单（只读）。"""
    if len(month) != 7 or month[4] != "-":
        raise CorpusLedgerError(f"month must be YYYY-MM: {month!r}")
    year, mon = int(month[:4]), int(month[5:])
    last = 31
    while True:
        try:
            datetime(year, mon, last)
            break
        except ValueError:
            last -= 1
    try:
        loaded = load_trading_days(
            f"{month}-01", f"{month}-{last:02d}", calendar_dir=calendar_dir,
        )
    except TradingCalendarError as exc:
        raise CorpusLedgerError(str(exc)) from exc
    return loaded


def _denominator_body(month: str, loaded: dict) -> dict:
    days = list(loaded["trade_dates"])
    side = loaded["sidecar"]
    return {
        "month": month,
        "trade_dates": days,
        "trade_date_count": len(days),
        "trade_dates_sha256": sha256_bytes(canonical_json(days)),
        "calendar_snapshot": loaded["snapshot_name"],
        "calendar_data_sha256": side.get("data_sha256"),
        "calendar_content_sha256": side.get("content_sha256"),
        "calendar_source": side.get("source"),
        "calendar_queried_at": side.get("queried_at"),
    }


def freeze_month_denominator(
    month: str,
    *,
    ledger_path: Path | str | None = None,
    calendar_dir: Path | str | None = None,
    data_root: Path | str = DATA_DIR,
) -> dict:
    """冻结某个月的交易日分母。幂等；内容不同则 fail-closed。"""
    path = Path(ledger_path) if ledger_path else default_ledger_path(data_root)
    loaded = _month_days(month, calendar_dir=calendar_dir)
    body = _denominator_body(month, loaded)
    with _ledger_lock(path):
        _ensure_header_locked(path)
        existing = frozen_month_denominator(month, read_ledger(path))
        if existing is not None:
            same = all(
                existing.get(k) == body.get(k)
                for k in (
                    "trade_dates_sha256", "trade_date_count", "calendar_data_sha256",
                )
            )
            if same:
                return {"frozen": False, "idempotent": True, "entry": existing}
            raise CorpusLedgerError(
                f"month {month} is already frozen with a different denominator "
                f"(frozen trade_dates_sha256={existing.get('trade_dates_sha256')} vs "
                f"{body['trade_dates_sha256']}); append an amendment instead of "
                "overwriting a frozen month"
            )
        entry = _append_locked(path, {"kind": ENTRY_MONTH_DENOMINATOR, **body})
    return {"frozen": True, "idempotent": False, "entry": entry}


def amend_month_denominator(
    month: str,
    reason: str,
    *,
    ledger_path: Path | str | None = None,
    calendar_dir: Path | str | None = None,
    data_root: Path | str = DATA_DIR,
    now: datetime | None = None,
) -> dict:
    """显式修订一个已冻结月份的分母（原条目永久保留）。

    刻意**不提供**手填日期的入口：新清单只能从当前已验证的日历快照生成，否则这条
    通道就会变成"事后改分母"的合法化路径。另外三道闸：

      * 已 accepted 并入账的日期不得从分母中消失（否则等于事后删掉一天证据）；
      * 月份**开始之后**的修订，该月默认 ``invalidated_for_formal_gate``——不得
        悄悄作为完整月进入 A3；要用必须走新协议 / 显式治理决策；
      * added/removed、旧新快照 SHA、旧新清单 SHA、reason 与时间全部进链。
    """
    if not reason or not reason.strip():
        raise CorpusLedgerError("amendment requires an explicit reason")
    path = Path(ledger_path) if ledger_path else default_ledger_path(data_root)
    loaded = _month_days(month, calendar_dir=calendar_dir)
    body = _denominator_body(month, loaded)
    now_utc = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)

    with _ledger_lock(path):
        entries = read_ledger(path)
        existing = frozen_month_denominator(month, entries)
        if existing is None:
            raise CorpusLedgerError(f"month {month} is not frozen yet; nothing to amend")
        if body["trade_dates_sha256"] == existing.get("trade_dates_sha256"):
            return {"amended": False, "idempotent": True, "entry": existing}

        previous_days = set(existing.get("trade_dates") or [])
        new_days = set(body["trade_dates"])
        removed = sorted(previous_days - new_days)
        added = sorted(new_days - previous_days)

        registered = {
            e["market_date"] for e in entries
            if e.get("kind") == ENTRY_ACCEPTED_DAY
            and str(e.get("market_date", "")).startswith(month)
        }
        dropped_accepted = sorted(registered & set(removed))
        if dropped_accepted:
            raise CorpusLedgerError(
                f"refusing to remove already-accepted dates from the {month} "
                f"denominator: {dropped_accepted}; that would retroactively delete "
                "evidence that was registered as accepted"
            )

        month_started = now_utc.date().isoformat() >= f"{month}-01"
        entry = _append_locked(path, {
            "kind": ENTRY_MONTH_AMENDMENT,
            "amends_seq": existing.get("seq"),
            "previous_trade_dates_sha256": existing.get("trade_dates_sha256"),
            "previous_trade_date_count": existing.get("trade_date_count"),
            "previous_calendar_snapshot": existing.get("calendar_snapshot"),
            "previous_calendar_data_sha256": existing.get("calendar_data_sha256"),
            "added_dates": added,
            "removed_dates": removed,
            "amended_at": now_utc.isoformat(),
            "month_already_started": month_started,
            # 月份开始后才修订的分母不得静默充当完整月：A3 侧据此拒绝。
            "invalidated_for_formal_gate": month_started,
            "reason": reason.strip(),
            **body,
        })
    return {
        "amended": True,
        "idempotent": False,
        "entry": entry,
        "added_dates": added,
        "removed_dates": removed,
        "invalidated_for_formal_gate": month_started,
    }


def frozen_month_divergence(
    months: list[str],
    entries: list[dict],
    *,
    calendar_dir: Path | str | None = None,
) -> list[dict]:
    """已冻结月份的分母与当前权威日历是否一致（只读；供 reconcile 与 gap-check 共用）。

    共用一份实现是刻意的：如果 reconcile 已经因偏离停止入账、而每日监控仍显示正常，
    问题会被延迟很久才暴露。
    """
    diverged: list[dict] = []
    for month in months:
        frozen = frozen_month_denominator(month, entries)
        if frozen is None:
            continue
        current = _denominator_body(month, _month_days(month, calendar_dir=calendar_dir))
        if current["trade_dates_sha256"] != frozen.get("trade_dates_sha256"):
            diverged.append({
                "month": month,
                "frozen_trade_dates_sha256": frozen.get("trade_dates_sha256"),
                "current_trade_dates_sha256": current["trade_dates_sha256"],
                "frozen_count": frozen.get("trade_date_count"),
                "current_count": current["trade_date_count"],
                "frozen_entry_sha256": frozen.get("entry_sha256"),
            })
    return diverged


def frozen_month_denominator(month: str, entries: list[dict]) -> dict | None:
    """该月当前有效的冻结分母（最后一条 denominator/amendment）；未冻结返回 None。"""
    found = None
    for entry in entries:
        if entry.get("month") == month and entry.get("kind") in (
            ENTRY_MONTH_DENOMINATOR, ENTRY_MONTH_AMENDMENT,
        ):
            found = entry
    return found


# ----------------------------------------------------------------- reconciliation

def _day_binding(data_root: Path, day: str) -> dict:
    compact = day.replace("-", "")
    pit = data_root / "pit" / f"spot_{compact}.parquet"
    events = data_root / "events" / "daily" / f"{compact}.parquet"
    return {
        "market_date": day,
        "pit_path": pit.relative_to(data_root).as_posix(),
        "pit_sha256": sha256_file(pit),
        "pit_sidecar_sha256": sha256_file(pit.with_name(pit.name + ".sync.json")),
        "events_path": events.relative_to(data_root).as_posix(),
        "events_sha256": sha256_file(events),
        "events_sidecar_sha256": sha256_file(
            events.with_name(events.name + ".sync.json"),
        ),
    }


_BINDING_KEYS = (
    "pit_sha256", "pit_sidecar_sha256", "events_sha256", "events_sidecar_sha256",
)


def reconcile(
    *,
    start: str,
    end: str,
    data_root: Path | str = DATA_DIR,
    ledger_path: Path | str | None = None,
    calendar_dir: Path | str | None = None,
    now: datetime | None = None,
    cross_check: dict | None = None,
) -> dict:
    """幂等对账：扫描区间内**所有已到期**交易日，把尚未登记的 accepted 日补登。

    timer 漏跑一天后，下一次运行会自动补上；历史日期也能事后补登（链按实际追加
    顺序增长）。不联网：``cross_check`` 由调用方（gap-check）传入，缺省记 degraded。

    整个 read/check/append 事务持跨进程独占锁：服务器 timer 与手工补跑并发时，
    只锁最后一次写是不够的，两个 writer 会读到同一个 seq/prev_sha256 并把链写断。
    """
    path = Path(ledger_path) if ledger_path else default_ledger_path(Path(data_root))
    with _ledger_lock(path):
        return _reconcile_locked(
            start=start, end=end, data_root=data_root, ledger_path=path,
            calendar_dir=calendar_dir, now=now, cross_check=cross_check,
        )


def _reconcile_locked(
    *,
    start: str,
    end: str,
    data_root: Path | str,
    ledger_path: Path,
    calendar_dir: Path | str | None,
    now: datetime | None,
    cross_check: dict | None,
) -> dict:
    """reconcile 实现；**调用方必须已持有 `_ledger_lock`**。"""
    from quantbox.production.corpus_gap_monitor import (
        STATUS_FUTURE,
        STATUS_PENDING,
        _as_shanghai,
        _classify_timing,
        _verify_day,
    )

    data_root = Path(data_root)
    path = Path(ledger_path)
    now_sh = _as_shanghai(now)
    _ensure_header_locked(path)

    if start > end:
        # 空窗口是安全的 no-op（例如正式起点之前的每日 maintenance run）。
        final = read_ledger(path)
        return {
            "kind": "ashare_corpus_ledger_reconciliation",
            "authority_id": AUTHORITY_ID,
            "ledger_path": path.as_posix(),
            "window": {"start": start, "end": end},
            "generated_at": now_sh.isoformat(),
            "expected_trading_days": 0,
            "appended": [], "skipped_idempotent": [], "not_yet_due": [],
            "not_accepted": [], "blocked": [], "frozen_month_divergence": [],
            "months_invalidated_for_formal_gate": [],
            "cross_check_status": "empty_window_no_op",
            "cross_check_note": "empty window: nothing to reconcile",
            "blockers": [],
            "chain": verify_chain(final),
            "registered_total": sum(
                1 for e in final if e.get("kind") == ENTRY_ACCEPTED_DAY
            ),
            "exit_code": 0,
        }

    try:
        loaded = load_trading_days(start, end, calendar_dir=calendar_dir)
    except TradingCalendarError as exc:
        raise CorpusLedgerError(str(exc)) from exc
    trade_dates = list(loaded["trade_dates"])

    entries = read_ledger(path)
    chain = verify_chain(entries)
    if not chain["valid"]:
        raise CorpusLedgerError(f"ledger chain is broken: {chain['errors']}")
    registered = {
        e["market_date"]: e for e in entries if e.get("kind") == ENTRY_ACCEPTED_DAY
    }

    # 冻结月份与当前权威日历的偏离检查（见模块 docstring 的设计说明）。
    diverged = frozen_month_divergence(
        sorted({d[:7] for d in trade_dates}), entries, calendar_dir=calendar_dir,
    )
    diverged_months = {d["month"] for d in diverged}

    blocked_by_calendar = set((cross_check or {}).get("blocked_dates") or [])
    cross_status = (cross_check or {}).get("status") or "degraded_not_supplied"

    appended: list[str] = []
    skipped_idempotent: list[str] = []
    not_yet_due: list[str] = []
    not_accepted: list[str] = []
    blocked: list[dict] = []

    for day in trade_dates:
        accepted, reasons = _verify_day(data_root, day)
        if not accepted:
            if _classify_timing(day, now_sh) in (STATUS_FUTURE, STATUS_PENDING):
                not_yet_due.append(day)
            else:
                not_accepted.append(day)
            continue
        if day in blocked_by_calendar:
            blocked.append({"date": day, "reason": "trading_calendar_conflict"})
            continue
        if day[:7] in diverged_months:
            blocked.append({"date": day, "reason": "frozen_month_calendar_diverged"})
            continue

        binding = _day_binding(data_root, day)
        previous = registered.get(day)
        if previous is not None:
            if all(previous.get(k) == binding[k] for k in _BINDING_KEYS):
                skipped_idempotent.append(day)
                continue
            raise CorpusLedgerError(
                f"market date {day} is already registered with different bytes "
                f"(ledger seq={previous.get('seq')}); fail-closed — a sealed "
                "snapshot must never get a second version in the ledger"
            )
        entry = _append_locked(path, {
            "kind": ENTRY_ACCEPTED_DAY,
            "verified_at": now_sh.isoformat(),
            "calendar_snapshot": loaded["snapshot_name"],
            "calendar_data_sha256": loaded["sidecar"].get("data_sha256"),
            **binding,
        })
        registered[day] = entry
        appended.append(day)

    blockers: list[str] = []
    if diverged:
        blockers.append("frozen_month_calendar_diverged")
    if blocked_by_calendar & set(trade_dates):
        blockers.append("trading_calendar_conflict_with_index")

    final = read_ledger(path)
    return {
        "kind": "ashare_corpus_ledger_reconciliation",
        "authority_id": AUTHORITY_ID,
        "ledger_path": path.as_posix(),
        "window": {"start": start, "end": end},
        "generated_at": now_sh.isoformat(),
        "expected_trading_days": len(trade_dates),
        "appended": appended,
        "skipped_idempotent": skipped_idempotent,
        "not_yet_due": not_yet_due,
        "not_accepted": not_accepted,
        "blocked": blocked,
        "frozen_month_divergence": diverged,
        # 月份开始后才修订过分母的月份：不得静默充当完整月。
        "months_invalidated_for_formal_gate": sorted({
            e["month"] for e in final
            if e.get("kind") == ENTRY_MONTH_AMENDMENT
            and e.get("invalidated_for_formal_gate") is True
        }),
        "cross_check_status": cross_status,
        "cross_check_note": (
            "an unavailable index cross-check is recorded as degraded and never "
            "removes an already accepted day; a real conflict blocks that day"
        ),
        "blockers": blockers,
        "chain": verify_chain(final),
        "registered_total": sum(
            1 for e in final if e.get("kind") == ENTRY_ACCEPTED_DAY
        ),
        "exit_code": 2 if blockers else 0,
    }


# ------------------------------------------------ A3 权威语料绑定（corpus binding）

CORPUS_BINDING_KIND = "corpus_authority_binding_v1"
CORPUS_AUTHORITY_BINDING_SCHEMA_VERSION = 1


def _matured(day: str, as_of: str, trade_dates: list[str], rebalance_days: int) -> bool:
    """该信号日的 T+rebalance 是否已在 <=as_of 的交易日内成熟。"""
    try:
        idx = trade_dates.index(day)
    except ValueError:
        return False
    target = idx + int(rebalance_days)
    return target < len(trade_dates) and trade_dates[target] <= as_of


def build_corpus_authority_binding(
    *,
    months: list[str],
    as_of: str,
    rebalance_days: int,
    data_root: Path | str = DATA_DIR,
    ledger_path: Path | str | None = None,
    calendar_dir: Path | str | None = None,
    require_role: str | None = ROLE_AUTHORITATIVE,
    now: datetime | None = None,
) -> dict:
    """为一次 A3 正式判定构造**稳定的**权威语料绑定。

    刻意**不**绑定运行时整条 ledger 的最新 tail：ledger 每天增长，绑最新 tail 会让
    同一个历史 ``as_of`` 在几天后重跑得到不同 run_id，即使实际输入一个字节都没变。
    改为绑定 ``ledger_anchor_seq/sha``——本次**实际使用的**全部条目里 seq 最大那条的
    链锚。因为链是 append-only 且每条 entry_sha256 递归绑定全部前序条目，seq=N 的
    锚就是对 ledger 前缀 [0..N] 的紧凑承诺：as_of 之后追加的未来日期不影响它，而
    as_of 范围内的补登会把锚推后（run_id 因此改变，这正是我们要的）。

    双向核对，任一条不满足即 fail-closed：
      * ledger 登记的使用日期在磁盘上仍能通过统一 sidecar 校验，且四个文件 SHA 与
        台账逐字节一致；
      * 磁盘上已到期且 accepted 的范围内日期必须都已入 ledger（否则提示先 reconcile）；
      * 缔约月份的所有分母日期必须 accepted、已入账并成熟 T+rebalance。
    """
    from quantbox.production.corpus_gap_monitor import (
        STATUS_FUTURE,
        STATUS_PENDING,
        _as_shanghai,
        _classify_timing,
        _verify_day,
    )

    if not months:
        raise CorpusLedgerError("corpus binding requires at least one formal month")
    data_root = Path(data_root)
    path = Path(ledger_path) if ledger_path else default_ledger_path(data_root)
    now_sh = _as_shanghai(now)
    months = sorted(set(months))

    authority = verify_authority(path, require_role=require_role)
    if not authority["valid"]:
        raise CorpusLedgerError(
            "corpus authority is not usable for a formal adjudication: "
            + "; ".join(authority["errors"])
        )
    contract = load_authority_contract(path)
    entries = read_ledger(path)
    registered = {
        e["market_date"]: e for e in entries if e.get("kind") == ENTRY_ACCEPTED_DAY
    }

    window_start = f"{months[0]}-01"
    calendar = load_trading_days(window_start, as_of, calendar_dir=calendar_dir)
    calendar_days = list(calendar["trade_dates"])

    used_seqs: list[int] = []
    month_bindings: list[dict] = []
    day_bindings: list[dict] = []
    seen_days: set[str] = set()

    divergence = frozen_month_divergence(months, entries, calendar_dir=calendar_dir)
    if divergence:
        raise CorpusLedgerError(
            "frozen month denominator diverged from the authoritative calendar; "
            f"resolve it explicitly before adjudicating: {divergence}"
        )

    for month in months:
        frozen = frozen_month_denominator(month, entries)
        if frozen is None:
            raise CorpusLedgerError(
                f"month {month} has no frozen denominator in the ledger; freeze it "
                "before adjudicating (A3 must not read the latest calendar at runtime)"
            )
        if frozen.get("invalidated_for_formal_gate") is True:
            raise CorpusLedgerError(
                f"month {month} was amended after the month had started and is "
                "marked invalidated_for_formal_gate; it must not silently serve as a "
                "complete month (a new protocol / explicit governance decision is "
                "required)"
            )
        used_seqs.append(int(frozen["seq"]))
        month_bindings.append({
            "month": month,
            "denominator_seq": int(frozen["seq"]),
            "denominator_entry_sha256": frozen["entry_sha256"],
            "trade_dates_sha256": frozen["trade_dates_sha256"],
            "trade_date_count": frozen["trade_date_count"],
            "calendar_snapshot": frozen.get("calendar_snapshot"),
            "calendar_data_sha256": frozen.get("calendar_data_sha256"),
        })

        for day in frozen.get("trade_dates") or []:
            if not _matured(day, as_of, calendar_days, rebalance_days):
                raise CorpusLedgerError(
                    f"{day} (month {month}) has no matured T+{rebalance_days} within "
                    f"as_of={as_of}; the month is not complete yet"
                )
            entry = registered.get(day)
            if entry is None:
                raise CorpusLedgerError(
                    f"{day} is in the frozen {month} denominator but is not registered "
                    "in the ledger; run `corpus-ledger reconcile` first"
                )
            accepted, reasons = _verify_day(data_root, day)
            if not accepted:
                raise CorpusLedgerError(
                    f"{day} is registered as accepted but no longer passes the strict "
                    f"replay sidecar checks on disk: {reasons}"
                )
            binding = _day_binding(data_root, day)
            drift = [k for k in _BINDING_KEYS if binding[k] != entry.get(k)]
            if drift:
                raise CorpusLedgerError(
                    f"{day} bytes on disk no longer match the ledger for {drift}; "
                    "fail-closed instead of adjudicating on substituted inputs"
                )
            used_seqs.append(int(entry["seq"]))
            seen_days.add(day)
            day_bindings.append({
                "market_date": day,
                "accepted_seq": int(entry["seq"]),
                "accepted_entry_sha256": entry["entry_sha256"],
                **{k: binding[k] for k in _BINDING_KEYS},
            })

    # 反向：范围内已到期且 accepted 的日期必须都已入账，否则语料是"部分登记"的。
    unregistered: list[str] = []
    for day in calendar_days:
        if day > as_of or day in seen_days:
            continue
        if day[:7] not in months:
            continue
        if _classify_timing(day, now_sh) in (STATUS_FUTURE, STATUS_PENDING):
            continue
        accepted, _ = _verify_day(data_root, day)
        if accepted and day not in registered:
            unregistered.append(day)
    if unregistered:
        raise CorpusLedgerError(
            "these due dates are accepted on disk but not registered in the ledger: "
            f"{unregistered}; run `corpus-ledger reconcile` before adjudicating"
        )

    anchor_seq = max(used_seqs)
    anchor = next(e for e in entries if int(e.get("seq", -1)) == anchor_seq)
    day_bindings.sort(key=lambda row: row["market_date"])

    binding = {
        "kind": CORPUS_BINDING_KIND,
        "corpus_authority_binding_schema_version": (
            CORPUS_AUTHORITY_BINDING_SCHEMA_VERSION
        ),
        "authority_contract_sha256": contract["contract_sha256"],
        "authority_id": contract["authority_id"],
        "authoritative_corpus_role": contract["authoritative_corpus_role"],
        "ledger_genesis_sha256": contract["genesis_entry_sha256"],
        "ledger_anchor_seq": anchor_seq,
        "ledger_anchor_sha256": anchor["entry_sha256"],
        "as_of": as_of,
        "rebalance_days": int(rebalance_days),
        "months": month_bindings,
        "accepted_days": day_bindings,
    }
    binding["authority_view_sha256"] = sha256_bytes(canonical_json(binding))
    return {
        "binding": binding,
        # 非绑定诊断：当前整条 ledger 的最新 tail 会随每日追加变化，不得进 run_id。
        "diagnostics": {
            "ledger_current_tail_sha256": verify_chain(entries)["tail_sha256"],
            "ledger_current_length": len(entries),
            "ledger_path": path.as_posix(),
            "calendar_snapshot_used_for_maturity": calendar["snapshot_name"],
            "note": (
                "ledger_current_tail_sha256 is diagnostic only; binding uses "
                "ledger_anchor_sha256 so that later appends cannot change the "
                "run_id of an unchanged historical as_of"
            ),
        },
    }
