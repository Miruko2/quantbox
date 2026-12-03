"""Look log (2026-09-28): every real-corpus backtest leaves a record before any return exists.

Pins:
1. a historical backtest on the real corpus appends exactly one entry, before the first
   trade is settled, carrying identity and an event count but no result;
2. synthetic corpora (tests, pipeline calibration) are not recorded;
3. no record, no backtest: an unreadable log stops the backtest before it settles anything;
4. the chain exposes edits, and a broken log stops the channel from counting the search;
5. n_screened counts every spec first computed in the channel era, registered or not, once,
   and never a pre-channel trial that is merely re-run.

The "real corpus" here is a synthetic world in a temp directory that the test declares to be
the data tree (`v2_look_log.DATA_DIR`); nothing reads or writes the real data or logs.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from quantbox.research import v2_execution_shell as shell
from quantbox.research import v2_look_log as looks
from quantbox.research import v2_validation_channel as channel
from quantbox.research.candidate_spec_v2 import HISTORY_END
from quantbox.research.pipeline_calibration import WorldConfig, candidate_spec, write_world
from quantbox.research.v2_trial_ledger import GlobalTrialLedger, trial_id_for_spec

SMALL = WorldConfig(symbols=("SOL", "XRP", "DOGE"))
RESULT_WORDS = ("ret", "sharpe", "sr", "pnl", "net", "gross", "dsr", "edge")


def _world(tmp_path, monkeypatch, *, counted_as_real: bool) -> dict:
    root = tmp_path / "data" / "okx"
    write_world(root, SMALL, 11)
    monkeypatch.setattr(shell, "PERP_OKX_DIR", root)
    if counted_as_real:
        monkeypatch.setattr(looks, "DATA_DIR", tmp_path / "data")
    return candidate_spec(2, 2.0, 24, symbols=SMALL.symbols)


def test_a_real_corpus_backtest_is_recorded_once_before_any_trade_is_settled(tmp_path, monkeypatch):
    spec = _world(tmp_path, monkeypatch, counted_as_real=True)
    prepared = shell.prepare_backtest_inputs(spec, as_of=HISTORY_END)
    assert prepared.events, "the synthetic world must produce events"
    assert looks.read_looks() == [], "preparing inputs is not a look"

    seen_before_settling: list[int] = []
    real_settle = shell.settle_event

    def settle(*args, **kwargs):
        seen_before_settling.append(len(looks.read_looks()))
        return real_settle(*args, **kwargs)

    monkeypatch.setattr(shell, "settle_event", settle)
    shell.run_backtest(spec, as_of=HISTORY_END, prepared=prepared)
    assert seen_before_settling and set(seen_before_settling) == {1}

    [entry] = looks.read_looks()
    assert entry["trial_id"] == trial_id_for_spec(spec)
    assert entry["spec_sha256"] == channel.document_sha256(spec)
    assert entry["scope"] == looks.SCOPE_HISTORY and entry["as_of"] == HISTORY_END
    assert entry["n_candidate_events"] == len(prepared.events) and entry["sample_unit"] == "event"
    assert entry["caller"].endswith(":test_a_real_corpus_backtest_is_recorded_once_before_any_trade_is_settled")
    assert entry["significance_policy"] == "validation_channel_v1"
    # Identity and counts only: no result of any kind is written.
    assert not [k for k in entry if any(word in k.lower().split("_") for word in RESULT_WORDS)]

    shell.run_backtest(spec, as_of=HISTORY_END)
    assert [e["index"] for e in looks.read_looks()] == [0, 1], "every run is a look, same trial"
    summary = looks.summarize_looks()
    assert summary["n_entries"] == 2 and summary["distinct_trial_ids"] == 1


def test_synthetic_corpora_are_not_recorded(tmp_path, monkeypatch):
    spec = _world(tmp_path, monkeypatch, counted_as_real=False)
    shell.run_backtest(spec, as_of=HISTORY_END)
    assert looks.read_looks() == []
    assert not looks.DEFAULT_LOOK_LOG_PATH.exists()


def test_no_record_no_backtest(tmp_path, monkeypatch):
    spec = _world(tmp_path, monkeypatch, counted_as_real=True)
    looks.DEFAULT_LOOK_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    looks.DEFAULT_LOOK_LOG_PATH.write_text('{"kind": "v2_look_log_entry", "ind', encoding="utf-8")
    settled: list[bool] = []
    monkeypatch.setattr(shell, "settle_event", lambda *a, **k: settled.append(True))
    with pytest.raises(looks.LookLogError, match="torn write or edit"):
        shell.run_backtest(spec, as_of=HISTORY_END)
    assert settled == [], "nothing was settled without a record"


def test_edits_break_the_chain_and_stop_the_count(tmp_path, monkeypatch):
    spec = _world(tmp_path, monkeypatch, counted_as_real=True)
    shell.run_backtest(spec, as_of=HISTORY_END)
    shell.run_backtest(spec, as_of=HISTORY_END)
    path = looks.DEFAULT_LOOK_LOG_PATH
    lines = path.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["as_of"] = "2025-01-01"  # quietly rewrite what was looked at
    path.write_text("\n".join([json.dumps(first, sort_keys=True), lines[1]]) + "\n", encoding="utf-8")
    with pytest.raises(looks.LookLogError, match="chain broken at entry 0"):
        looks.read_looks()
    with pytest.raises(channel.ValidationChannelError, match="look log not intact"):
        channel.channel_era_screened(GlobalTrialLedger(path=tmp_path / "trials.json"))
    # Deleting a middle line breaks it too.
    path.write_text(lines[1] + "\n", encoding="utf-8")
    with pytest.raises(looks.LookLogError, match="malformed|chain broken"):
        looks.read_looks()


def _utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def _look(spec_id: str, at: datetime) -> str:
    spec = candidate_spec(2, 2.0, 24, symbols=SMALL.symbols)
    spec["spec_id"] = spec_id
    spec["entry_rule"] = {**spec["entry_rule"], "z_threshold": 1.5 + len(spec_id) / 10}
    trial_id = trial_id_for_spec(spec)
    looks.record_look(
        spec=spec, trial_id=trial_id, as_of=HISTORY_END, n_candidate_events=100,
        sample_unit="event", corpus_root="synthetic", now=at,
    )
    return trial_id


def test_n_screened_counts_every_spec_first_computed_in_the_channel_era(tmp_path):
    assert channel.channel_era_screened(GlobalTrialLedger(path=tmp_path / "empty.json")) == 1

    b = _look("registered_b", _utc(2026, 9, 28, 10))
    c = _look("unregistered_c", _utc(2026, 9, 30, 9))
    d = _look("unregistered_dd", _utc(2026, 10, 5, 9))
    pre = "0123456789abcdef"
    looks.record_look(  # a pre-channel trial re-run in the channel era
        spec={"spec_id": "old_a"}, trial_id=pre, as_of=HISTORY_END, n_candidate_events=50,
        sample_unit="event", corpus_root="synthetic", now=_utc(2026, 9, 29),
    )
    ledger = GlobalTrialLedger(path=tmp_path / "trials.json", entries=[
        {"trial_id": pre, "recorded_at": "2026-08-20T10:00:00+00:00"},
        {"trial_id": b, "recorded_at": "2026-09-28T10:05:00+00:00"},
    ])
    # b (registered, and looked at), c and d (never registered); the old trial adds nothing.
    assert channel.channel_era_screened(ledger) == 3
    assert channel.channel_era_screened(ledger, until="2026-10-01T00:00:00Z") == 2
    assert channel.channel_era_screened(ledger, until="2026-09-28T10:00:00Z") == 1
    assert {c, d}.isdisjoint(e["trial_id"] for e in ledger.entries)


def test_the_look_log_hash_is_the_channel_document_hash():
    spec = candidate_spec(3, 2.5, 48, symbols=SMALL.symbols)
    assert looks.spec_sha256(spec) == channel.document_sha256(spec)
    assert looks.corpus_is_real(looks.DATA_DIR / "crypto_perp" / "okx")
