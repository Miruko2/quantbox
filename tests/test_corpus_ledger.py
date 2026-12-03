"""append-only 权威语料台账的回归。

台账要证明的是逐日 SHA 证明不了的那件事：**哪些天应该存在、哪些天被接受过**。
完整性是关于缺失的断言，缺失没法被哈希，所以它只能靠一份只增不改的台账。
"""

from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from quantbox.production import corpus_ledger as led
from quantbox.production.corpus_ledger import (
    AUTHORITY_ID,
    ENTRY_ACCEPTED_DAY,
    ENTRY_HEADER,
    ENTRY_MONTH_AMENDMENT,
    ENTRY_MONTH_DENOMINATOR,
    CorpusLedgerError,
    amend_month_denominator,
    append_entry,
    freeze_month_denominator,
    frozen_month_denominator,
    read_ledger,
    reconcile,
    verify_chain,
)

SHANGHAI = ZoneInfo("Asia/Shanghai")
AUG = ["2026-08-03", "2026-08-04", "2026-08-05"]
AFTER = datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI)


def _calendar(tmp_path, days=AUG, *, stamp=(2026, 7, 1, 1, 2, 3)):
    from quantbox.data.trading_calendar import (
        list_calendar_snapshots,
        refresh_calendar_snapshot,
    )

    directory = tmp_path / "calendar"
    if any(
        p.name.endswith(
            "%04d%02d%02dT%02d%02d%02dZ.parquet" % stamp,
        ) for p in list_calendar_snapshots(directory)
    ):
        return directory
    # 请求整个自然月：冻结月份分母需要"这一整月都问过了"的快照。
    refresh_calendar_snapshot(
        f"{days[0][:7]}-01", f"{days[-1][:7]}-31",
        calendar_dir=directory,
        fetcher=lambda s, e: [d for d in days if s <= d <= e],
        now=datetime(*stamp, tzinfo=ZoneInfo("UTC")),
    )
    return directory


def _accept_day(data_root, day, *, audited=True, payload="600000"):
    compact = day.replace("-", "")
    pit_dir = data_root / "pit"
    pit_dir.mkdir(parents=True, exist_ok=True)
    path = pit_dir / f"spot_{compact}.parquet"
    pd.DataFrame({"symbol": [payload], "passed_risk_filter": [True]}).to_parquet(
        path, index=False,
    )
    (path.parent / (path.name + ".sync.json")).write_text(json.dumps({
        "dataset": "ashare_pit", "date": compact,
        "closed": True, "audit_passed": audited,
    }), encoding="utf-8")
    ev_dir = data_root / "events" / "daily"
    ev_dir.mkdir(parents=True, exist_ok=True)
    path = ev_dir / f"{compact}.parquet"
    pd.DataFrame({"symbol": [payload], "key": ["lhb_buy"]}).to_parquet(path, index=False)
    (path.parent / (path.name + ".sync.json")).write_text(json.dumps({
        "dataset": "ashare_events", "date": compact,
        "closed": True, "audit_passed": audited,
    }), encoding="utf-8")


def _reconcile(tmp_path, *, days=AUG, now=AFTER, cross_check=None):
    return reconcile(
        start=days[0], end=days[-1],
        data_root=tmp_path / "data",
        ledger_path=tmp_path / "ledger.jsonl",
        calendar_dir=_calendar(tmp_path, days),
        now=now,
        cross_check=cross_check,
    )


class TestChainInvariants:
    def test_header_is_written_first(self, tmp_path):
        _reconcile(tmp_path)
        entries = read_ledger(tmp_path / "ledger.jsonl")
        assert entries[0]["kind"] == ENTRY_HEADER
        assert entries[0]["authority_id"] == AUTHORITY_ID
        assert entries[0]["chain_order_is_append_order"] is True

    def test_authority_id_is_not_host_bound(self):
        """轨道族标识与主机无关（可移植性），但**因此**它单独无法区分身份。

        身份区分由 authority contract 承担（见 TestAuthorityContract）：这两件事是
        不同的需求，早先只测前者给了虚假的安心。
        """
        assert AUTHORITY_ID == "ashare_corpus_authority_v1"
        for token in ("C:", "F:", "/opt/", "alice", "localhost", "server"):
            assert token not in AUTHORITY_ID

    def test_chain_links_every_entry(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        _reconcile(tmp_path)
        entries = read_ledger(tmp_path / "ledger.jsonl")
        chain = verify_chain(entries)
        assert chain["valid"], chain["errors"]
        assert chain["length"] == 1 + len(AUG)

    def test_rewriting_history_breaks_the_chain(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        _reconcile(tmp_path)
        path = tmp_path / "ledger.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        obj = json.loads(lines[2])
        obj["market_date"] = "2026-08-31"
        lines[2] = json.dumps(obj, ensure_ascii=False, sort_keys=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        assert verify_chain(read_ledger(path))["valid"] is False
        with pytest.raises(CorpusLedgerError, match="chain is broken"):
            _reconcile(tmp_path)

    def test_corrupt_line_is_not_skipped(self, tmp_path):
        path = tmp_path / "ledger.jsonl"
        path.write_text("{not json}\n", encoding="utf-8")
        with pytest.raises(CorpusLedgerError, match="corrupt ledger line"):
            read_ledger(path)

    def test_append_refuses_a_broken_chain(self, tmp_path):
        path = tmp_path / "ledger.jsonl"
        append_entry(path, {"kind": ENTRY_HEADER})
        text = path.read_text(encoding="utf-8").replace('"seq": 0', '"seq": 7')
        path.write_text(text, encoding="utf-8")
        with pytest.raises(CorpusLedgerError, match="broken chain"):
            append_entry(path, {"kind": ENTRY_HEADER})

    def test_backfilled_history_grows_the_chain_in_append_order(self, tmp_path):
        """历史日期后来补登：链按追加顺序增长，不按 market date 重排。"""
        data_root = tmp_path / "data"
        _accept_day(data_root, AUG[2])
        _reconcile(tmp_path)
        _accept_day(data_root, AUG[0])
        _reconcile(tmp_path)
        entries = [
            e for e in read_ledger(tmp_path / "ledger.jsonl")
            if e.get("kind") == ENTRY_ACCEPTED_DAY
        ]
        assert [e["market_date"] for e in entries] == [AUG[2], AUG[0]]
        assert verify_chain(read_ledger(tmp_path / "ledger.jsonl"))["valid"]


class TestIdempotentReconciliation:
    def test_second_run_is_a_noop(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        first = _reconcile(tmp_path)
        assert first["appended"] == AUG
        second = _reconcile(tmp_path)
        assert second["appended"] == []
        assert second["skipped_idempotent"] == AUG
        assert second["registered_total"] == len(AUG)

    def test_missed_timer_day_is_backfilled_next_run(self, tmp_path):
        """timer 漏跑一天后，下一次运行必须自动补登，而不是永久缺一条。"""
        data_root = tmp_path / "data"
        _accept_day(data_root, AUG[0])
        assert _reconcile(tmp_path)["appended"] == [AUG[0]]
        for day in AUG[1:]:
            _accept_day(data_root, day)
        out = _reconcile(tmp_path)
        assert out["appended"] == AUG[1:]
        assert out["registered_total"] == len(AUG)

    def test_changed_bytes_for_a_registered_date_fail_closed(self, tmp_path):
        data_root = tmp_path / "data"
        _accept_day(data_root, AUG[0])
        _reconcile(tmp_path)
        _accept_day(data_root, AUG[0], payload="000001")  # 同一天，不同字节
        with pytest.raises(CorpusLedgerError, match="different bytes"):
            _reconcile(tmp_path)
        # 没有产生第二条"新版真相"
        entries = [
            e for e in read_ledger(tmp_path / "ledger.jsonl")
            if e.get("kind") == ENTRY_ACCEPTED_DAY
        ]
        assert len(entries) == 1

    def test_entry_binds_all_four_shas(self, tmp_path):
        data_root = tmp_path / "data"
        _accept_day(data_root, AUG[0])
        _reconcile(tmp_path)
        entry = next(
            e for e in read_ledger(tmp_path / "ledger.jsonl")
            if e.get("kind") == ENTRY_ACCEPTED_DAY
        )
        for key in (
            "pit_sha256", "pit_sidecar_sha256",
            "events_sha256", "events_sidecar_sha256",
        ):
            assert len(entry[key]) == 64
        assert entry["calendar_snapshot"].startswith("ashare_trading_days_")
        assert entry["code_commit"]

    def test_not_accepted_and_not_yet_due_are_reported_not_appended(self, tmp_path):
        data_root = tmp_path / "data"
        _accept_day(data_root, AUG[0])
        _accept_day(data_root, AUG[1], audited=False)
        out = _reconcile(tmp_path, now=datetime(2026, 8, 5, 16, 0, tzinfo=SHANGHAI))
        assert out["appended"] == [AUG[0]]
        assert out["not_accepted"] == [AUG[1]]
        assert out["not_yet_due"] == [AUG[2]]


class TestReusesSharedVerifier:
    def test_does_not_duplicate_the_acceptance_predicate(self):
        from pathlib import Path

        text = Path(led.__file__).read_text(encoding="utf-8")
        assert "_verify_day" in text
        for banned in ('"closed"', '"audit_passed"', "audit_sidecar_date_mismatch"):
            assert banned not in text, f"duplicated predicate: {banned}"

    def test_ledger_append_is_offline(self):
        """对账只读本地日历/PIT/events；不得联网。"""
        import ast
        from pathlib import Path

        tree = ast.parse(Path(led.__file__).read_text(encoding="utf-8"))
        names: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names.append(node.module or "")
        for banned in ("requests", "baostock", "akshare", "quantbox.data.ashare"):
            assert banned not in names, names


class TestFrozenMonthDenominator:
    def test_freeze_records_calendar_and_list_sha(self, tmp_path):
        out = freeze_month_denominator(
            "2026-08",
            ledger_path=tmp_path / "ledger.jsonl",
            calendar_dir=_calendar(tmp_path),
        )
        entry = out["entry"]
        assert out["frozen"] is True
        assert entry["kind"] == ENTRY_MONTH_DENOMINATOR
        assert entry["trade_dates"] == AUG
        assert len(entry["trade_dates_sha256"]) == 64
        assert len(entry["calendar_data_sha256"]) == 64
        assert entry["calendar_source"]

    def test_freeze_is_idempotent(self, tmp_path):
        args = dict(
            ledger_path=tmp_path / "ledger.jsonl",
            calendar_dir=_calendar(tmp_path),
        )
        freeze_month_denominator("2026-08", **args)
        again = freeze_month_denominator("2026-08", **args)
        assert again["idempotent"] is True and again["frozen"] is False

    def test_a3_reads_the_frozen_denominator_not_the_latest_calendar(self, tmp_path):
        """冻结后即使又来了一份更新的日历，分母仍以 ledger 里的为准。"""
        ledger = tmp_path / "ledger.jsonl"
        freeze_month_denominator(
            "2026-08", ledger_path=ledger, calendar_dir=_calendar(tmp_path),
        )
        _calendar(tmp_path, [*AUG, "2026-08-06"], stamp=(2026, 8, 20, 1, 2, 3))
        frozen = frozen_month_denominator("2026-08", read_ledger(ledger))
        assert frozen["trade_dates"] == AUG

    def test_divergence_blocks_appends_and_is_reported(self, tmp_path):
        """冻结分母与当前权威日历不一致 -> 阻止该月入账，不静默重读。"""
        ledger = tmp_path / "ledger.jsonl"
        freeze_month_denominator(
            "2026-08", ledger_path=ledger, calendar_dir=_calendar(tmp_path),
        )
        _calendar(tmp_path, [*AUG, "2026-08-06"], stamp=(2026, 8, 20, 1, 2, 3))
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        out = _reconcile(tmp_path)
        assert out["appended"] == []
        assert "frozen_month_calendar_diverged" in out["blockers"]
        assert out["frozen_month_divergence"][0]["month"] == "2026-08"
        assert out["exit_code"] == 2
        assert all(
            b["reason"] == "frozen_month_calendar_diverged" for b in out["blocked"]
        )

    def test_amendment_keeps_the_original_entry(self, tmp_path):
        ledger = tmp_path / "ledger.jsonl"
        freeze_month_denominator(
            "2026-08", ledger_path=ledger, calendar_dir=_calendar(tmp_path),
        )
        _calendar(tmp_path, [*AUG, "2026-08-06"], stamp=(2026, 8, 20, 1, 2, 3))
        out = amend_month_denominator(
            "2026-08", "exchange published a schedule revision",
            ledger_path=ledger, calendar_dir=tmp_path / "calendar",
        )
        assert out["amended"] is True
        entries = read_ledger(ledger)
        kinds = [e["kind"] for e in entries if e.get("month") == "2026-08"]
        assert kinds == [ENTRY_MONTH_DENOMINATOR, ENTRY_MONTH_AMENDMENT]
        assert frozen_month_denominator("2026-08", entries)["trade_dates"] == [
            *AUG, "2026-08-06",
        ]
        assert verify_chain(entries)["valid"]

    def test_amendment_requires_a_reason(self, tmp_path):
        ledger = tmp_path / "ledger.jsonl"
        freeze_month_denominator(
            "2026-08", ledger_path=ledger, calendar_dir=_calendar(tmp_path),
        )
        with pytest.raises(CorpusLedgerError, match="explicit reason"):
            amend_month_denominator(
                "2026-08", "  ", ledger_path=ledger,
                calendar_dir=tmp_path / "calendar",
            )

    def test_appends_resume_after_amendment(self, tmp_path):
        ledger = tmp_path / "ledger.jsonl"
        freeze_month_denominator(
            "2026-08", ledger_path=ledger, calendar_dir=_calendar(tmp_path),
        )
        _calendar(tmp_path, [*AUG, "2026-08-06"], stamp=(2026, 8, 20, 1, 2, 3))
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        assert _reconcile(tmp_path)["exit_code"] == 2
        amend_month_denominator(
            "2026-08", "schedule revision", ledger_path=ledger,
            calendar_dir=tmp_path / "calendar",
        )
        out = _reconcile(tmp_path)
        assert out["appended"] == AUG
        assert out["blockers"] == []


class TestCrossCheckHandling:
    def test_degraded_cross_check_does_not_remove_accepted_days(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        out = _reconcile(tmp_path, cross_check=None)
        assert out["cross_check_status"] == "degraded_not_supplied"
        assert out["appended"] == AUG
        assert out["blockers"] == []
        assert out["exit_code"] == 0

    def test_unavailable_cross_check_is_recorded_not_blocking(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        out = _reconcile(tmp_path, cross_check={
            "status": "cross_check_unavailable", "blocked_dates": [],
        })
        assert out["cross_check_status"] == "cross_check_unavailable"
        assert out["appended"] == AUG
        assert out["exit_code"] == 0

    def test_real_conflict_blocks_the_affected_date_only(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        out = _reconcile(tmp_path, cross_check={
            "status": "ok", "blocked_dates": [AUG[1]],
        })
        assert out["appended"] == [AUG[0], AUG[2]]
        assert out["blocked"] == [
            {"date": AUG[1], "reason": "trading_calendar_conflict"},
        ]
        assert "trading_calendar_conflict_with_index" in out["blockers"]
        assert out["exit_code"] == 2


class TestNecessaryInputs:
    def test_missing_calendar_fails_closed(self, tmp_path):
        with pytest.raises(CorpusLedgerError, match="no verified calendar snapshot"):
            reconcile(
                start=AUG[0], end=AUG[-1],
                data_root=tmp_path / "data",
                ledger_path=tmp_path / "ledger.jsonl",
                calendar_dir=tmp_path / "empty",
                now=AFTER,
            )

    def test_bad_month_format_rejected(self, tmp_path):
        with pytest.raises(CorpusLedgerError, match="month must be YYYY-MM"):
            freeze_month_denominator(
                "202608", ledger_path=tmp_path / "ledger.jsonl",
                calendar_dir=_calendar(tmp_path),
            )


class TestArchiveScope:
    def test_ledger_is_inside_the_irreplaceable_scope(self):
        from quantbox.paths import ROOT
        from quantbox.production.corpus_ledger import default_ledger_path
        from quantbox.production.data_archive import (
            IRREPLACEABLE,
            SERVER_IRREPLACEABLE,
        )

        rel = default_ledger_path().relative_to(ROOT).as_posix()
        assert rel.startswith("data/ledger/")
        assert "data/ledger/**/*" in IRREPLACEABLE["pit_and_events"]
        assert "data/ledger" in SERVER_IRREPLACEABLE


class TestConcurrentWriters:
    """P0：append 的形状是"读全链 -> 校验 -> 追加"，整个事务必须持跨进程锁。

    只锁最后一次 write 是不够的：两个 writer（服务器 timer + 手工补跑）会读到同一个
    seq 与 prev_sha256，随后各写一行，直接把链写断。
    """

    def test_transaction_is_locked_not_just_the_write(self):
        """源码层面：三个写入入口都必须在锁内完成读/校验/追加。"""
        from pathlib import Path

        text = Path(led.__file__).read_text(encoding="utf-8")
        for func in ("def freeze_month_denominator", "def amend_month_denominator"):
            body = text.split(func, 1)[1].split("\ndef ", 1)[0]
            assert "_ledger_lock(path)" in body, func
            assert "_append_locked(" in body, func
        # reconcile 的事务由公开入口加锁后转调 _reconcile_locked
        rec = text.split("def reconcile(", 1)[1].split("\ndef ", 1)[0]
        assert "_ledger_lock(path)" in rec and "_reconcile_locked(" in rec

    def test_two_writers_on_different_dates_do_not_break_the_chain(self, tmp_path):
        import threading

        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        calendar_dir = _calendar(tmp_path)
        ledger = tmp_path / "ledger.jsonl"
        errors: list[BaseException] = []

        def worker(days):
            try:
                reconcile(
                    start=days[0], end=days[-1], data_root=data_root,
                    ledger_path=ledger, calendar_dir=calendar_dir,
                    now=AFTER, cross_check=None,
                )
            except BaseException as exc:  # noqa: BLE001 - 汇总到主线程断言
                errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=(AUG[:2],)),
            threading.Thread(target=worker, args=(AUG[1:],)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == [], errors
        entries = read_ledger(ledger)
        chain = verify_chain(entries)
        assert chain["valid"], chain["errors"]
        days = [e["market_date"] for e in entries if e.get("kind") == ENTRY_ACCEPTED_DAY]
        assert sorted(days) == AUG
        assert len(days) == len(set(days)), "同一天不得被登记两次"

    def test_two_writers_on_the_same_date_yield_one_entry(self, tmp_path):
        import threading

        data_root = tmp_path / "data"
        _accept_day(data_root, AUG[0])
        calendar_dir = _calendar(tmp_path)
        ledger = tmp_path / "ledger.jsonl"
        results: list[dict] = []
        errors: list[BaseException] = []

        def worker():
            try:
                results.append(reconcile(
                    start=AUG[0], end=AUG[0], data_root=data_root,
                    ledger_path=ledger, calendar_dir=calendar_dir,
                    now=AFTER, cross_check=None,
                ))
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == [], errors
        assert sorted(len(r["appended"]) for r in results) == [0, 1]
        assert sorted(len(r["skipped_idempotent"]) for r in results) == [0, 1]
        entries = [
            e for e in read_ledger(ledger) if e.get("kind") == ENTRY_ACCEPTED_DAY
        ]
        assert len(entries) == 1
        assert verify_chain(read_ledger(ledger))["valid"]


class TestAuthorityContract:
    """P0：authority_id 是可照抄的字符串，单独不能区分权威轨与本机回放轨。"""

    def test_authority_id_alone_cannot_discriminate(self, tmp_path):
        """两条互不相干的 ledger 会写同一个 authority_id —— 所以不能只比它。"""
        from quantbox.production.corpus_ledger import AUTHORITY_ID, append_entry

        a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
        append_entry(a, {"kind": ENTRY_HEADER})
        append_entry(b, {"kind": ENTRY_HEADER})
        ea, eb = read_ledger(a)[0], read_ledger(b)[0]
        assert ea["authority_id"] == eb["authority_id"] == AUTHORITY_ID
        # 但 genesis 逐实例唯一（含 appended_at 与 code_commit）
        assert ea["entry_sha256"] != eb["entry_sha256"]

    def test_contract_binds_genesis_and_role(self, tmp_path):
        from quantbox.production.corpus_ledger import (
            ROLE_AUTHORITATIVE,
            create_authority_contract,
            verify_authority,
        )

        ledger = tmp_path / "ledger.jsonl"
        out = create_authority_contract(ROLE_AUTHORITATIVE, ledger_path=ledger)
        contract = out["contract"]
        assert contract["authoritative_corpus_role"] == ROLE_AUTHORITATIVE
        assert contract["genesis_entry_sha256"] == read_ledger(ledger)[0]["entry_sha256"]
        assert contract["eligible_for_formal_gate"] is True
        assert verify_authority(ledger)["valid"] is True

    def test_replay_only_ledger_is_rejected_for_the_formal_gate(self, tmp_path):
        from quantbox.production.corpus_ledger import (
            ROLE_REPLAY_ONLY,
            create_authority_contract,
            verify_authority,
        )

        ledger = tmp_path / "ledger.jsonl"
        create_authority_contract(ROLE_REPLAY_ONLY, ledger_path=ledger)
        out = verify_authority(ledger)
        assert out["valid"] is False
        assert any("role is" in e for e in out["errors"])
        assert verify_authority(ledger, require_role=None)["valid"] is True

    def test_copied_contract_is_detected(self, tmp_path):
        """把权威轨的契约复制到另一条 ledger 旁边必须被 genesis 绑定挡住。"""
        import shutil

        from quantbox.production.corpus_ledger import (
            ROLE_AUTHORITATIVE,
            authority_contract_path,
            create_authority_contract,
            verify_authority,
        )

        real = tmp_path / "real.jsonl"
        create_authority_contract(ROLE_AUTHORITATIVE, ledger_path=real)
        fake = tmp_path / "fake.jsonl"
        append_entry(fake, {"kind": ENTRY_HEADER})
        shutil.copyfile(
            authority_contract_path(real), authority_contract_path(fake),
        )
        out = verify_authority(fake)
        assert out["valid"] is False
        assert any("genesis mismatch" in e for e in out["errors"])

    def test_edited_contract_is_detected(self, tmp_path):
        from quantbox.production.corpus_ledger import (
            ROLE_AUTHORITATIVE,
            ROLE_REPLAY_ONLY,
            authority_contract_path,
            create_authority_contract,
            verify_authority,
        )

        ledger = tmp_path / "ledger.jsonl"
        create_authority_contract(ROLE_REPLAY_ONLY, ledger_path=ledger)
        target = authority_contract_path(ledger)
        obj = json.loads(target.read_text(encoding="utf-8"))
        obj["authoritative_corpus_role"] = ROLE_AUTHORITATIVE  # 手工提权
        target.write_text(json.dumps(obj), encoding="utf-8")
        out = verify_authority(ledger)
        assert out["valid"] is False
        assert any("contract_sha256 mismatch" in e for e in out["errors"])

    def test_relabelling_in_place_is_refused(self, tmp_path):
        from quantbox.production.corpus_ledger import (
            ROLE_AUTHORITATIVE,
            ROLE_REPLAY_ONLY,
            create_authority_contract,
        )

        ledger = tmp_path / "ledger.jsonl"
        create_authority_contract(ROLE_REPLAY_ONLY, ledger_path=ledger)
        with pytest.raises(CorpusLedgerError, match="relabel"):
            create_authority_contract(ROLE_AUTHORITATIVE, ledger_path=ledger)

    def test_missing_contract_fails_closed(self, tmp_path):
        from quantbox.production.corpus_ledger import verify_authority

        ledger = tmp_path / "ledger.jsonl"
        append_entry(ledger, {"kind": ENTRY_HEADER})
        with pytest.raises(CorpusLedgerError, match="no authority contract"):
            verify_authority(ledger)

    def test_bad_role_rejected(self, tmp_path):
        from quantbox.production.corpus_ledger import create_authority_contract

        with pytest.raises(CorpusLedgerError, match="role must be"):
            create_authority_contract("server", ledger_path=tmp_path / "l.jsonl")


class TestAmendmentIsNotABackdoor:
    def test_no_manual_date_input(self):
        """修订只能从已验证日历快照生成新清单，不接受手填日期。"""
        import inspect

        from quantbox.production.corpus_ledger import amend_month_denominator

        params = set(inspect.signature(amend_month_denominator).parameters)
        assert params == {
            "month", "reason", "ledger_path", "calendar_dir", "data_root", "now",
        }
        assert not params & {"trade_dates", "days", "dates", "override"}

    def test_records_added_removed_and_both_shas(self, tmp_path):
        ledger = tmp_path / "ledger.jsonl"
        freeze_month_denominator(
            "2026-08", ledger_path=ledger, calendar_dir=_calendar(tmp_path),
        )
        _calendar(tmp_path, [*AUG, "2026-08-06"], stamp=(2026, 7, 20, 1, 2, 3))
        out = amend_month_denominator(
            "2026-08", "schedule revision", ledger_path=ledger,
            calendar_dir=tmp_path / "calendar",
            now=datetime(2026, 7, 25, tzinfo=ZoneInfo("UTC")),
        )
        entry = out["entry"]
        assert entry["added_dates"] == ["2026-08-06"]
        assert entry["removed_dates"] == []
        assert entry["previous_trade_dates_sha256"] != entry["trade_dates_sha256"]
        assert entry["previous_calendar_data_sha256"] != entry["calendar_data_sha256"]
        assert entry["reason"] == "schedule revision"
        assert entry["amended_at"].startswith("2026-07-25")

    def test_amendment_before_the_month_stays_usable(self, tmp_path):
        ledger = tmp_path / "ledger.jsonl"
        freeze_month_denominator(
            "2026-08", ledger_path=ledger, calendar_dir=_calendar(tmp_path),
        )
        _calendar(tmp_path, [*AUG, "2026-08-06"], stamp=(2026, 7, 20, 1, 2, 3))
        out = amend_month_denominator(
            "2026-08", "pre-month revision", ledger_path=ledger,
            calendar_dir=tmp_path / "calendar",
            now=datetime(2026, 7, 25, tzinfo=ZoneInfo("UTC")),
        )
        assert out["invalidated_for_formal_gate"] is False
        assert out["entry"]["month_already_started"] is False

    def test_amendment_after_the_month_starts_invalidates_it(self, tmp_path):
        ledger = tmp_path / "ledger.jsonl"
        freeze_month_denominator(
            "2026-08", ledger_path=ledger, calendar_dir=_calendar(tmp_path),
        )
        _calendar(tmp_path, [*AUG, "2026-08-06"], stamp=(2026, 8, 20, 1, 2, 3))
        out = amend_month_denominator(
            "2026-08", "late revision", ledger_path=ledger,
            calendar_dir=tmp_path / "calendar",
            now=datetime(2026, 8, 21, tzinfo=ZoneInfo("UTC")),
        )
        assert out["invalidated_for_formal_gate"] is True
        assert out["entry"]["invalidated_for_formal_gate"] is True

    def test_accepted_dates_cannot_be_removed_from_the_denominator(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        ledger = tmp_path / "ledger.jsonl"
        freeze_month_denominator(
            "2026-08", ledger_path=ledger, calendar_dir=_calendar(tmp_path),
        )
        _reconcile(tmp_path)
        # 新日历少了一天，而那一天已经被登记为 accepted
        _calendar(tmp_path, [AUG[0], AUG[2]], stamp=(2026, 8, 20, 1, 2, 3))
        with pytest.raises(CorpusLedgerError, match="already-accepted dates"):
            amend_month_denominator(
                "2026-08", "shrink", ledger_path=ledger,
                calendar_dir=tmp_path / "calendar",
            )

    def test_reconcile_reports_invalidated_months(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        ledger = tmp_path / "ledger.jsonl"
        freeze_month_denominator(
            "2026-08", ledger_path=ledger, calendar_dir=_calendar(tmp_path),
        )
        _calendar(tmp_path, [*AUG, "2026-08-06"], stamp=(2026, 8, 20, 1, 2, 3))
        amend_month_denominator(
            "2026-08", "late revision", ledger_path=ledger,
            calendar_dir=tmp_path / "calendar",
            now=datetime(2026, 8, 21, tzinfo=ZoneInfo("UTC")),
        )
        out = _reconcile(tmp_path)
        assert out["months_invalidated_for_formal_gate"] == ["2026-08"]
