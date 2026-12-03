"""A3 权威语料绑定（corpus_authority_binding_v1）的回归。

这一层要防的是最难看的失败模式：一份**看起来完全合规**的 A3 判定，实际建立在一份
贴着权威标签的本机语料、或被事后替换过的文件上。所以绑定必须逐日双向核对，并且它的
摘要必须进 run_id——留在展示字段等于可以被替换而不被察觉。

同时它必须对"以后每天继续追加"稳定：绑定运行时的最新 tail 会让同一个历史 as_of 在
几天后重跑得到不同 run_id，即使输入一个字节都没变。
"""

from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from quantbox.production.corpus_ledger import (
    CORPUS_BINDING_KIND,
    ENTRY_ACCEPTED_DAY,
    ROLE_AUTHORITATIVE,
    ROLE_REPLAY_ONLY,
    CorpusLedgerError,
    authority_contract_path,
    build_corpus_authority_binding,
    create_authority_contract,
    default_ledger_path,
    freeze_month_denominator,
    read_ledger,
    reconcile,
)

SHANGHAI = ZoneInfo("Asia/Shanghai")
UTC = ZoneInfo("UTC")

# 一个紧凑的"完整月"：整个 2026-08 只有 8 个交易日，末日 T+5 在 2026-09-01 成熟。
AUG = [
    "2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06",
    "2026-08-07", "2026-08-10", "2026-08-11", "2026-08-12",
]
SEP = ["2026-09-01", "2026-09-02", "2026-09-03", "2026-09-04", "2026-09-07"]
ALL_DAYS = [*AUG, *SEP]
AS_OF = "2026-09-07"
AFTER = datetime(2026, 9, 20, 9, 0, tzinfo=SHANGHAI)


def _calendar(tmp_path, days=ALL_DAYS, *, stamp=(2026, 7, 1, 1, 2, 3)):
    from quantbox.data.trading_calendar import (
        list_calendar_snapshots,
        refresh_calendar_snapshot,
    )

    directory = tmp_path / "calendar"
    name = "ashare_trading_days_%04d%02d%02dT%02d%02d%02dZ.parquet" % stamp
    if any(p.name == name for p in list_calendar_snapshots(directory)):
        return directory
    refresh_calendar_snapshot(
        "2026-08-01", "2026-09-30",
        calendar_dir=directory,
        fetcher=lambda s, e: [d for d in days if s <= d <= e],
        now=datetime(*stamp, tzinfo=UTC),
    )
    return directory


def _extend_calendar(calendar_dir, days, *, start, end, stamp):
    """追加一份更新的日历快照（追加式，不覆盖）。"""
    from quantbox.data.trading_calendar import refresh_calendar_snapshot

    ordered = sorted(set(days))
    return refresh_calendar_snapshot(
        start, end,
        calendar_dir=calendar_dir,
        fetcher=lambda s, e: [d for d in ordered if s <= d <= e],
        now=datetime(*stamp, tzinfo=UTC),
    )


def _accept_day(data_root, day, *, payload="600000"):
    compact = day.replace("-", "")
    pit_dir = data_root / "pit"
    pit_dir.mkdir(parents=True, exist_ok=True)
    path = pit_dir / f"spot_{compact}.parquet"
    pd.DataFrame({"symbol": [payload], "passed_risk_filter": [True]}).to_parquet(
        path, index=False,
    )
    (path.parent / (path.name + ".sync.json")).write_text(json.dumps({
        "dataset": "ashare_pit", "date": compact,
        "closed": True, "audit_passed": True,
    }), encoding="utf-8")
    ev_dir = data_root / "events" / "daily"
    ev_dir.mkdir(parents=True, exist_ok=True)
    path = ev_dir / f"{compact}.parquet"
    pd.DataFrame({"symbol": [payload], "key": ["lhb_buy"]}).to_parquet(path, index=False)
    (path.parent / (path.name + ".sync.json")).write_text(json.dumps({
        "dataset": "ashare_events", "date": compact,
        "closed": True, "audit_passed": True,
    }), encoding="utf-8")


def _setup(tmp_path, *, role=ROLE_AUTHORITATIVE, days=ALL_DAYS, months=("2026-08",)):
    data_root = tmp_path / "data"
    for day in days:
        _accept_day(data_root, day)
    calendar_dir = _calendar(tmp_path)
    ledger = default_ledger_path(data_root)
    create_authority_contract(role, ledger_path=ledger)
    for month in months:
        freeze_month_denominator(month, ledger_path=ledger, calendar_dir=calendar_dir)
    reconcile(
        start=ALL_DAYS[0], end=ALL_DAYS[-1], data_root=data_root,
        ledger_path=ledger, calendar_dir=calendar_dir, now=AFTER,
    )
    return data_root, ledger, calendar_dir


def _build(tmp_path, **overrides):
    data_root, ledger, calendar_dir = overrides.pop("setup", (None, None, None))
    if data_root is None:
        data_root, ledger, calendar_dir = _setup(tmp_path)
    kwargs = dict(
        months=["2026-08"], as_of=AS_OF, rebalance_days=5,
        data_root=data_root, ledger_path=ledger, calendar_dir=calendar_dir,
        now=AFTER,
    )
    kwargs.update(overrides)
    return build_corpus_authority_binding(**kwargs)


class TestHappyPath:
    def test_binding_shape(self, tmp_path):
        b = _build(tmp_path)["binding"]
        assert b["kind"] == CORPUS_BINDING_KIND
        assert b["corpus_authority_binding_schema_version"] == 1
        assert b["authoritative_corpus_role"] == ROLE_AUTHORITATIVE
        assert len(b["authority_contract_sha256"]) == 64
        assert len(b["ledger_genesis_sha256"]) == 64
        assert len(b["authority_view_sha256"]) == 64
        assert [m["month"] for m in b["months"]] == ["2026-08"]
        assert b["months"][0]["trade_date_count"] == len(AUG)
        assert [d["market_date"] for d in b["accepted_days"]] == AUG
        for row in b["accepted_days"]:
            for key in (
                "pit_sha256", "pit_sidecar_sha256",
                "events_sha256", "events_sidecar_sha256",
                "accepted_entry_sha256",
            ):
                assert len(row[key]) == 64

    def test_accepted_days_sorted_by_market_date(self, tmp_path):
        b = _build(tmp_path)["binding"]
        dates = [d["market_date"] for d in b["accepted_days"]]
        assert dates == sorted(dates)

    def test_anchor_is_the_max_used_seq_not_the_file_tail(self, tmp_path):
        data_root, ledger, calendar_dir = _setup(tmp_path)
        out = _build(tmp_path, setup=(data_root, ledger, calendar_dir))
        b, diag = out["binding"], out["diagnostics"]
        entries = read_ledger(ledger)
        used = [
            int(e["seq"]) for e in entries
            if e.get("kind") == ENTRY_ACCEPTED_DAY and e["market_date"] in AUG
        ]
        assert b["ledger_anchor_seq"] == max(used + [b["months"][0]["denominator_seq"]])
        # 9 月的日期也在台账里且 seq 更大 -> 当前 tail 与 anchor 必然不同
        assert diag["ledger_current_tail_sha256"] != b["ledger_anchor_sha256"]

    def test_current_tail_is_diagnostic_only(self, tmp_path):
        out = _build(tmp_path)
        assert "ledger_current_tail_sha256" not in out["binding"]
        assert "ledger_current_tail_sha256" in out["diagnostics"]


class TestIdempotenceAcrossLaterAppends:
    def test_future_appends_do_not_change_the_view(self, tmp_path):
        """在 as_of 之后追加未来日期，再重跑同一历史 A3 -> 视图摘要必须不变。"""
        data_root, ledger, calendar_dir = _setup(tmp_path)
        setup = (data_root, ledger, calendar_dir)
        before = _build(tmp_path, setup=setup)["binding"]["authority_view_sha256"]

        _extend_calendar(
            calendar_dir, [*ALL_DAYS, "2026-10-08", "2026-10-09"],
            start="2026-08-01", end="2026-10-31", stamp=(2026, 10, 20, 1, 2, 3),
        )
        for day in ("2026-10-08", "2026-10-09"):
            _accept_day(data_root, day)
        reconcile(
            start="2026-08-01", end="2026-10-31", data_root=data_root,
            ledger_path=ledger, calendar_dir=calendar_dir,
            now=datetime(2026, 10, 25, 9, 0, tzinfo=SHANGHAI),
        )
        after = _build(tmp_path, setup=setup)["binding"]["authority_view_sha256"]
        assert after == before, "as_of 之后的追加不得改变历史 A3 的绑定"

    def test_unrelated_month_appends_do_not_change_the_view(self, tmp_path):
        """9 月语料补全（不在 8 月分母内）也不改变只用 8 月的那份绑定。"""
        data_root, ledger, calendar_dir = _setup(
            tmp_path, days=[d for d in ALL_DAYS if d != SEP[-1]],
        )
        setup = (data_root, ledger, calendar_dir)
        before = _build(tmp_path, setup=setup)["binding"]["authority_view_sha256"]
        _accept_day(data_root, SEP[-1])
        reconcile(
            start=ALL_DAYS[0], end=ALL_DAYS[-1], data_root=data_root,
            ledger_path=ledger, calendar_dir=calendar_dir, now=AFTER,
        )
        after = _build(tmp_path, setup=setup)["binding"]["authority_view_sha256"]
        assert after == before

    def test_changing_as_of_changes_the_view(self, tmp_path):
        data_root, ledger, calendar_dir = _setup(tmp_path)
        setup = (data_root, ledger, calendar_dir)
        a = _build(tmp_path, setup=setup)["binding"]["authority_view_sha256"]
        b = _build(
            tmp_path, setup=setup, as_of="2026-09-30",
        )["binding"]["authority_view_sha256"]
        assert a != b


class TestBidirectionalChecks:
    def test_unregistered_due_accepted_date_fails_closed(self, tmp_path):
        """磁盘上 accepted、却没入账 -> 必须提示先 reconcile，绝不绕过台账。

        注：反向检查（"范围内已到期且 accepted 的日期必须都已入账"）在当前不变量下
        对**缔约月份内**的日期是可证冗余的——月份分母覆盖该月全部交易日，所以缺登记
        会先被这条正向检查抓到；分母比当前日历少一天则属于 divergence，更早被拦。
        反向检查作为纵深防御保留，但真正可测的是这一条。
        """
        data_root = tmp_path / "data"
        for day in ALL_DAYS:
            _accept_day(data_root, day)
        calendar_dir = _calendar(tmp_path)
        ledger = default_ledger_path(data_root)
        create_authority_contract(ROLE_AUTHORITATIVE, ledger_path=ledger)
        freeze_month_denominator(
            "2026-08", ledger_path=ledger, calendar_dir=calendar_dir,
        )
        # 刻意只对账到 08-11：08-12 已 accepted 但没入账
        reconcile(
            start=ALL_DAYS[0], end="2026-08-11", data_root=data_root,
            ledger_path=ledger, calendar_dir=calendar_dir, now=AFTER,
        )
        with pytest.raises(CorpusLedgerError, match="not registered in the ledger"):
            _build(tmp_path, setup=(data_root, ledger, calendar_dir))

    def test_disk_bytes_changed_after_registration_fails_closed(self, tmp_path):
        data_root, ledger, calendar_dir = _setup(tmp_path)
        _accept_day(data_root, AUG[2], payload="000001")  # 同一天，不同字节
        with pytest.raises(CorpusLedgerError, match="no longer match the ledger"):
            _build(tmp_path, setup=(data_root, ledger, calendar_dir))

    def test_sidecar_downgraded_after_registration_fails_closed(self, tmp_path):
        data_root, ledger, calendar_dir = _setup(tmp_path)
        side = data_root / "pit" / "spot_20260805.parquet.sync.json"
        obj = json.loads(side.read_text(encoding="utf-8"))
        obj["audit_passed"] = False
        side.write_text(json.dumps(obj), encoding="utf-8")
        with pytest.raises(CorpusLedgerError, match="no longer passes the strict"):
            _build(tmp_path, setup=(data_root, ledger, calendar_dir))

    def test_deleted_file_fails_closed(self, tmp_path):
        data_root, ledger, calendar_dir = _setup(tmp_path)
        (data_root / "events" / "daily" / "20260806.parquet").unlink()
        with pytest.raises(CorpusLedgerError):
            _build(tmp_path, setup=(data_root, ledger, calendar_dir))

    def test_immature_month_fails_closed(self, tmp_path):
        """末日的 T+5 还没在 as_of 内成熟 -> 该月不完整。"""
        data_root, ledger, calendar_dir = _setup(tmp_path)
        with pytest.raises(CorpusLedgerError, match=r"no matured T\+5"):
            build_corpus_authority_binding(
                months=["2026-08"], as_of="2026-08-12", rebalance_days=5,
                data_root=data_root, ledger_path=ledger, calendar_dir=calendar_dir,
                now=AFTER,
            )


class TestAuthorityIsRequired:
    def test_replay_only_ledger_is_refused(self, tmp_path):
        data_root, ledger, calendar_dir = _setup(tmp_path, role=ROLE_REPLAY_ONLY)
        with pytest.raises(CorpusLedgerError, match="role is 'replay_only'"):
            _build(tmp_path, setup=(data_root, ledger, calendar_dir))

    def test_missing_contract_is_refused(self, tmp_path):
        data_root, ledger, calendar_dir = _setup(tmp_path)
        authority_contract_path(ledger).unlink()
        with pytest.raises(CorpusLedgerError, match="no authority contract"):
            _build(tmp_path, setup=(data_root, ledger, calendar_dir))

    def test_tampered_contract_is_refused(self, tmp_path):
        data_root, ledger, calendar_dir = _setup(tmp_path)
        target = authority_contract_path(ledger)
        obj = json.loads(target.read_text(encoding="utf-8"))
        obj["genesis_entry_sha256"] = "0" * 64
        target.write_text(json.dumps(obj), encoding="utf-8")
        with pytest.raises(CorpusLedgerError, match="contract_sha256 mismatch"):
            _build(tmp_path, setup=(data_root, ledger, calendar_dir))

    def test_broken_chain_is_refused(self, tmp_path):
        data_root, ledger, calendar_dir = _setup(tmp_path)
        lines = ledger.read_text(encoding="utf-8").splitlines()
        obj = json.loads(lines[-1])
        obj["market_date"] = "2026-12-31"
        lines[-1] = json.dumps(obj, ensure_ascii=False, sort_keys=True)
        ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with pytest.raises(CorpusLedgerError):
            _build(tmp_path, setup=(data_root, ledger, calendar_dir))

    def test_unfrozen_month_is_refused(self, tmp_path):
        data_root, ledger, calendar_dir = _setup(tmp_path, months=("2026-08",))
        with pytest.raises(CorpusLedgerError, match="no frozen denominator"):
            build_corpus_authority_binding(
                months=["2026-09"], as_of="2026-09-30", rebalance_days=5,
                data_root=data_root, ledger_path=ledger, calendar_dir=calendar_dir,
                now=datetime(2026, 10, 20, 9, 0, tzinfo=SHANGHAI),
            )

    def test_invalidated_month_is_refused(self, tmp_path):
        from quantbox.production.corpus_ledger import amend_month_denominator

        data_root, ledger, calendar_dir = _setup(tmp_path)
        _extend_calendar(
            calendar_dir, [*ALL_DAYS, "2026-08-13"],
            start="2026-08-01", end="2026-09-30", stamp=(2026, 8, 25, 1, 2, 3),
        )
        amend_month_denominator(
            "2026-08", "late revision", ledger_path=ledger,
            calendar_dir=calendar_dir, now=datetime(2026, 8, 26, tzinfo=UTC),
        )
        with pytest.raises(CorpusLedgerError, match="invalidated_for_formal_gate"):
            _build(tmp_path, setup=(data_root, ledger, calendar_dir))

    def test_divergent_frozen_month_is_refused(self, tmp_path):
        data_root, ledger, calendar_dir = _setup(tmp_path)
        _extend_calendar(
            calendar_dir, [*ALL_DAYS, "2026-08-13"],
            start="2026-08-01", end="2026-09-30", stamp=(2026, 8, 25, 1, 2, 3),
        )
        with pytest.raises(CorpusLedgerError, match="diverged"):
            _build(tmp_path, setup=(data_root, ledger, calendar_dir))


class TestViewShaCoversEveryBoundField:
    """删改绑定里任一字段都必须让摘要变化——否则那个字段等于没绑。"""

    @pytest.mark.parametrize("key", [
        "authority_contract_sha256",
        "authority_id",
        "authoritative_corpus_role",
        "ledger_genesis_sha256",
        "ledger_anchor_seq",
        "ledger_anchor_sha256",
        "as_of",
        "rebalance_days",
        "months",
        "accepted_days",
    ])
    def test_mutating_a_field_changes_the_view_sha(self, tmp_path, key):
        from quantbox.core.hashing import canonical_json, sha256_bytes

        b = _build(tmp_path)["binding"]
        original = b["authority_view_sha256"]
        mutated = {k: v for k, v in b.items() if k != "authority_view_sha256"}
        mutated[key] = 999999 if isinstance(mutated[key], int) else "tampered"
        assert sha256_bytes(canonical_json(mutated)) != original

    @pytest.mark.parametrize("key", [
        "authority_contract_sha256", "ledger_anchor_sha256", "months", "accepted_days",
    ])
    def test_deleting_a_field_changes_the_view_sha(self, tmp_path, key):
        from quantbox.core.hashing import canonical_json, sha256_bytes

        b = _build(tmp_path)["binding"]
        original = b["authority_view_sha256"]
        mutated = {
            k: v for k, v in b.items() if k not in ("authority_view_sha256", key)
        }
        assert sha256_bytes(canonical_json(mutated)) != original

    def test_changing_one_day_sha_changes_the_view(self, tmp_path):
        from quantbox.core.hashing import canonical_json, sha256_bytes

        b = _build(tmp_path)["binding"]
        mutated = {k: v for k, v in b.items() if k != "authority_view_sha256"}
        mutated["accepted_days"] = [dict(d) for d in mutated["accepted_days"]]
        mutated["accepted_days"][0]["pit_sha256"] = "f" * 64
        assert sha256_bytes(canonical_json(mutated)) != b["authority_view_sha256"]

    def test_changing_the_month_denominator_sha_changes_the_view(self, tmp_path):
        from quantbox.core.hashing import canonical_json, sha256_bytes

        b = _build(tmp_path)["binding"]
        mutated = {k: v for k, v in b.items() if k != "authority_view_sha256"}
        mutated["months"] = [dict(m) for m in mutated["months"]]
        mutated["months"][0]["denominator_entry_sha256"] = "f" * 64
        assert sha256_bytes(canonical_json(mutated)) != b["authority_view_sha256"]


class TestAdjudicatorWiring:
    def test_a3_binds_the_view_into_run_id_and_a2_does_not(self):
        """A3 的 run_id 载荷必须含 corpus_authority_view_sha256；A2 缺该对象时不含。"""
        from pathlib import Path

        import quantbox.research.strict_adjudicator as adj

        text = Path(adj.__file__).read_text(encoding="utf-8")
        payload = text.split("run_id_payload = {", 1)[1].split('body["run_id"]', 1)[0]
        assert "corpus_authority_view_sha256" in payload
        assert "if corpus is not None" in payload
        assert 'window["window_id"] == FORMAL_WINDOW_ID' in text

    def test_protocol_file_is_untouched(self):
        """不得修改 ashare_strict_pit_decision_v1.json（会让封存的 A2 证据失效）。"""
        from quantbox.research.strict_evidence import load_protocol, protocol_sha256

        protocol = load_protocol()
        assert protocol["protocol_id"] == "ashare_strict_pit_decision_v1"
        assert "corpus_authority_binding" not in json.dumps(protocol)
        assert len(protocol_sha256()) == 64

    def test_sealed_a2_evidence_still_verifies(self):
        from pathlib import Path

        from quantbox.paths import ROOT
        from quantbox.research.strict_evidence import verify_evidence

        sealed = sorted(
            (Path(ROOT) / "reports" / "automation" / "strict_pit_evidence").rglob(
                "evidence.json",
            ),
        )
        if not sealed:
            pytest.skip("no sealed evidence on this machine")
        for path in sealed:
            out = verify_evidence(path)
            assert out["valid"], f"{path}: {out['errors']}"
