"""`v2-paper cycle`（服务器定时任务）、交接后的本机拒写、release 目录里的代码身份。

cycle 只是编排：真正的数据更新与读取由 test_v2_paper_m1.py 覆盖，这里把它们换成桩，
钉住"什么时候读、什么时候不读、什么时候必须红"。
"""
from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from quantbox.research import v2_paper_data as paper_data
from quantbox.research import v2_paper_m1 as paper
from quantbox.research import v2_paper_seed as seed


def _status(as_of="2026-10-20 23:00:00", verdict=None):
    return {"verdict": verdict,
            "last_result": {"read_index": 3, "as_of": as_of} if as_of else None}


def _update(ok=True):
    return {"ok": ok, "okx": {"errors": {} if ok else {"BTC": "boom"}}, "binance": {"errors": {}},
            "panel": {}, "coverage": {"as_of": "2026-10-21 23:00:00", "problems": []}}


@pytest.fixture
def calls(monkeypatch, tmp_path):
    record: dict[str, list] = {"read": [], "update": 0}
    ledger = tmp_path / "v2_paper_ledger.jsonl"
    ledger.write_text("", encoding="utf-8")
    corpus_root = tmp_path / "crypto_paper"
    corpus_root.mkdir()
    (corpus_root / paper_data.CORPUS_FILE).write_text('{"kind": "v2_paper_corpus"}', encoding="utf-8")
    monkeypatch.setattr(paper, "DEFAULT_LEDGER_PATH", ledger)
    monkeypatch.setattr(paper_data, "DEFAULT_PAPER_ROOT", corpus_root)

    def fake_read(*, confirm=False, **_):
        record["read"].append(confirm)
        if not confirm:
            return {"as_of": record.get("plan_as_of", "2026-10-21 23:00:00"),
                    "final_read": record.get("final", False), "problems": record.get("problems", [])}
        return {"read_index": 4, "as_of": "2026-10-21 23:00:00", "final_read": False,
                "headline": {"closed": 80}, "verdict": None}

    def fake_update(**_):
        record["update"] += 1
        return _update(record.get("update_ok", True))

    monkeypatch.setattr(paper, "run_paper_read", fake_read)
    monkeypatch.setattr(paper, "paper_status", lambda **_: record.get("status", _status()))
    monkeypatch.setattr(paper_data, "update_paper_data", fake_update)
    return record


def _cycle():
    from quantbox.cli import app

    return CliRunner().invoke(app, ["v2-paper", "cycle"])


def test_cycle_reads_once_when_the_data_moved_on(calls):
    result = _cycle()
    assert result.exit_code == 0, result.output
    assert calls["update"] == 1 and calls["read"] == [False, True]
    assert json.loads(result.stdout)["cycle"] == "read"


def test_cycle_does_not_read_twice_at_the_same_as_of(calls):
    calls["plan_as_of"] = "2026-10-20 23:00:00"
    result = _cycle()
    assert result.exit_code == 0, result.output
    assert calls["read"] == [False], "same as_of: the logged read would add nothing"
    assert json.loads(result.stdout)["cycle"] == "no_new_data"


def test_cycle_makes_the_final_read_even_at_the_same_as_of(calls):
    calls["plan_as_of"] = "2026-10-20 23:00:00"
    calls["final"] = True
    assert _cycle().exit_code == 0
    assert calls["read"] == [False, True]


def test_a_failed_update_or_a_refused_preflight_stays_red_without_a_read(calls):
    calls["update_ok"] = False
    result = _cycle()
    assert result.exit_code == 2 and calls["read"] == []
    calls["update_ok"] = True
    calls["problems"] = ["BTC: funding blocked (gap)"]
    result = _cycle()
    assert result.exit_code == 2 and calls["read"] == [False]


def test_after_the_verdict_the_cycle_only_reports(calls):
    calls["status"] = _status(verdict={"verdict": "not_supported"})
    result = _cycle()
    assert result.exit_code == 0 and calls["update"] == 0 and calls["read"] == []
    assert json.loads(result.stdout)["cycle"] == "test_complete"


def test_cycle_never_seeds_on_its_own(calls, tmp_path):
    """服务器上种子只能来自 import-seed：就地播种会复制服务器更新的研究语料，换掉种子。"""
    corpus = tmp_path / "crypto_paper" / paper_data.CORPUS_FILE
    corpus.unlink()
    result = _cycle()
    assert result.exit_code == 2, result.output
    assert calls["update"] == 0 and calls["read"] == []
    assert json.loads(result.stdout)["cycle"] == "not_seeded"

    corpus.write_text("{}", encoding="utf-8")
    (tmp_path / "v2_paper_ledger.jsonl").unlink()
    assert _cycle().exit_code == 2, "没有账本时同样不动：首读会另起一条链"
    assert calls["update"] == 0 and calls["read"] == []


def test_a_handed_over_ledger_refuses_local_writes(calls):
    marker = seed.marker_path(paper.DEFAULT_LEDGER_PATH)
    marker.write_text(json.dumps({"kind": seed.MARKER_KIND, "migrated_at": "2026-10-22"}),
                      encoding="utf-8")
    from quantbox.cli import app

    cli = CliRunner()
    for args in (["v2-paper", "cycle"], ["v2-paper", "read", "--confirm"],
                 ["v2-paper", "update-data"]):
        result = cli.invoke(app, args)
        assert result.exit_code == 2, args
        assert "交给服务器" in result.output
    assert calls["read"] == [] and calls["update"] == 0
    # 只读预检照常可用
    assert cli.invoke(app, ["v2-paper", "read"]).exit_code == 0
    assert calls["read"] == [False]


def test_code_identity_inside_a_release_directory_needs_no_git(monkeypatch):
    commit = "b" * 40
    monkeypatch.setattr(paper, "resolve_code_commit", lambda: {
        "commit": commit, "source": "release_dir", "root": f"/opt/quantbox/releases/{commit}",
        "detail": "release_directory_name_is_the_commit",
    })

    def no_git(*_, **__):
        raise AssertionError("git must not be called inside a release directory")

    monkeypatch.setattr(paper.subprocess, "run", no_git)
    identity = paper._code_identity()
    assert identity["commit"] == commit and identity["dirty"] == []
    assert identity["source"] == "release_dir"


def test_code_identity_in_a_checkout_still_checks_the_working_tree(monkeypatch):
    monkeypatch.setattr(paper, "resolve_code_commit", lambda: {
        "commit": "c" * 40, "source": "git_head", "root": ".", "detail": "",
    })

    class Done:
        returncode = 0
        stdout = " M quantbox/research/v2_paper_m1.py\n"

    monkeypatch.setattr(paper.subprocess, "run", lambda *a, **k: Done())
    assert paper._code_identity()["dirty"] == ["quantbox/research/v2_paper_m1.py"]
