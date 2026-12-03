"""M1 paper forward test (protocol paper_m1_v1): corpus, grant, ledger, reads, verdict.

Everything runs on a synthetic world (8 symbols, 2026-05-01 .. 2026-09-09) written to
temporary directories: the research OKX layout, a v1 hourly metrics panel built from the
same Vision-format daily CSVs that the forward downloader later fetches, and a v1 PIT
join written by the unchanged `write_pit_join`.  No network, no real corpus.
"""
from __future__ import annotations

import copy
import inspect
import io
import json
import zipfile
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import quantbox
from quantbox.core.hashing import sha256_bytes, sha256_file
from quantbox.data.binance_metrics_panel import PANEL_COLUMNS, align_metrics_asof
from quantbox.data.binance_vision import (
    BINANCE_SYMBOL_MAP,
    METRICS_COLUMNS,
    VISION_BASE,
    parse_metrics_csv,
)
from quantbox.research import binance_metrics_v3_join as join_mod
from quantbox.research import v2_execution_shell as shell
from quantbox.research import v2_paper_data as paper_data
from quantbox.research import v2_paper_m1 as paper
from quantbox.research.binance_metrics_m1 import M1_FORMAL_SPEC
from quantbox.research.candidate_spec_v2 import HISTORY_END
from quantbox.research.v2_trial_ledger import trial_id_for_spec
from quantbox.research.v2_validation_channel import (
    document_sha256,
    horizon_for_planning_sr,
    load_validation_protocol,
    window_start_for_freeze,
)

SYMBOLS = ("ADA", "BTC", "DOGE", "ETH", "LINK", "LTC", "SOL", "XRP")
WORLD_START = pd.Timestamp("2026-05-01 00:00")
V1_PANEL_END = pd.Timestamp("2026-08-20 23:00")
RAW_END = pd.Timestamp("2026-09-09 23:55")
OKX_LAST_BAR = pd.Timestamp("2026-09-09 12:00")
CAPTURED_AT = "2026-09-09T13:05:00+00:00"
# BTC: 48 calm hours, then an 18-hour rally with falling open interest right before the
# data end, so the frozen rule fires late and leaves a position open at every read.
PLANT_START = OKX_LAST_BAR - pd.Timedelta(hours=18)
CALM_START = PLANT_START - pd.Timedelta(hours=48)
TODAY = date(2026, 9, 10)
EXPECTED_AS_OF = pd.Timestamp("2026-09-09 11:00")
EXPECTED_HORIZON = pd.Timestamp("2026-09-09 12:00")
CLEAN_CODE = {"commit": "a" * 40, "source": "git_head", "dirty": []}


# ----------------------------------------------------------------------------
# Synthetic world
# ----------------------------------------------------------------------------


def _csv_for_day(raw: pd.DataFrame, symbol: str, day: date) -> str:
    return _csv(raw.loc[raw.index.normalize() == pd.Timestamp(day)], symbol)


def _csv(rows: pd.DataFrame, symbol: str) -> str:
    frame = rows.reset_index(names="create_time")
    frame["create_time"] = frame["create_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    frame.insert(1, "symbol", symbol)
    return frame.to_csv(index=False)


def _zip(name: str, text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as handle:
        handle.writestr(name.replace(".zip", ".csv"), text)
    return buffer.getvalue()


def _metrics_raw(rng: np.random.Generator, ccy: str) -> pd.DataFrame:
    hours = pd.date_range(WORLD_START, RAW_END.floor("h"), freq="1h")
    steps = rng.normal(0.0, 0.01, len(hours))
    if ccy == "BTC":
        steps[(hours >= CALM_START) & (hours < PLANT_START)] = 0.0
        steps[hours >= PLANT_START] = -0.01
    oi_value = np.round(np.exp(np.log(1e8) + np.cumsum(steps)), 2)
    five = pd.date_range(WORLD_START, RAW_END, freq="5min")
    hourly = pd.Series(oi_value, index=hours).reindex(five, method="ffill").to_numpy()
    n = len(five)
    frame = pd.DataFrame({
        "sum_open_interest": np.round(hourly / 50.0, 4),
        "sum_open_interest_value": hourly,
        "count_toptrader_long_short_ratio": np.round(rng.uniform(0.8, 1.2, n), 4),
        "sum_toptrader_long_short_ratio": np.round(rng.uniform(0.8, 1.2, n), 4),
        "count_long_short_ratio": np.round(rng.uniform(0.8, 1.2, n), 4),
        "sum_taker_long_short_vol_ratio": np.round(rng.uniform(0.8, 1.2, n), 4),
    }, index=five)
    return frame[METRICS_COLUMNS]


def _okx_frames(rng: np.random.Generator, ccy: str, i: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    hours = pd.date_range(WORLD_START, OKX_LAST_BAR, freq="1h")
    steps = rng.normal(0.0, 0.01, len(hours))
    if ccy == "BTC":
        steps[(hours >= CALM_START) & (hours < PLANT_START)] = 0.0
        steps[hours >= PLANT_START] = 0.025
    close = (10.0 + 10.0 * i) * np.exp(np.cumsum(steps))
    open_ = np.r_[close[0] / np.exp(steps[0]), close[:-1]]
    wick = np.abs(rng.normal(0.0, 0.002, (2, len(hours))))
    ohlcv = pd.DataFrame({
        "open": open_,
        "high": np.maximum(open_, close) * (1.0 + wick[0]),
        "low": np.minimum(open_, close) * (1.0 - wick[1]),
        "close": close,
        "volume": rng.uniform(1e3, 2e3, len(hours)),
    }, index=pd.DatetimeIndex(hours, name="dt").as_unit("ms"))
    stamps = pd.date_range(WORLD_START, OKX_LAST_BAR, freq="8h")
    funding = pd.DataFrame(
        {"rate": rng.normal(1e-4, 2e-4, len(stamps)), "source": "okx_realized"},
        index=pd.DatetimeIndex(stamps).as_unit("ms"),
    )
    return ohlcv, funding


def _write_research_okx(root: Path, frames: dict[str, tuple[pd.DataFrame, pd.DataFrame]]) -> None:
    for ccy, (ohlcv, funding) in frames.items():
        folder = root / f"{ccy}-USDT-SWAP"
        folder.mkdir(parents=True, exist_ok=True)
        ohlcv.to_parquet(folder / "ohlcv_1h.parquet")
        funding.to_parquet(folder / "funding.parquet")
        (folder / "manifest_1h.json").write_text(
            json.dumps({"captured_at": CAPTURED_AT, "errors": {}}), encoding="utf-8"
        )


def _v1_panel(path: Path, raws: dict[str, pd.DataFrame]) -> None:
    grid = pd.date_range(WORLD_START, V1_PANEL_END, freq="1h", name="decision_ts")
    parts = []
    for ccy in SYMBOLS:
        raw = raws[ccy].loc[:pd.Timestamp("2026-08-20 23:55")]
        aligned = align_metrics_asof(raw, grid.as_unit(raw.index.unit))
        aligned["ccy"] = ccy
        parts.append(aligned.set_index("ccy", append=True))
    panel = pd.concat(parts).sort_index()
    panel.index = panel.index.set_names(["decision_ts", "ccy"])
    panel = panel[PANEL_COLUMNS]
    panel.to_parquet(path)
    path.with_suffix(".provenance.json").write_text(json.dumps({
        "ready": True, "panel_sha256": sha256_file(path), "data_inputs_registered": False,
        "research_only": True, "start": str(WORLD_START), "end": str(V1_PANEL_END),
    }), encoding="utf-8")


def _getter(archives: dict[str, bytes]):
    def get(url: str) -> bytes:
        if url not in archives:
            raise HTTPError(url, 404, "Not Found", hdrs=None, fp=None)
        return archives[url]

    return get


def _synthetic_spec() -> dict:
    spec = copy.deepcopy(M1_FORMAL_SPEC)
    spec["spec_id"] = "paper_test_synthetic_m1"
    spec["symbols"] = list(SYMBOLS)
    spec["backtest_window"] = {"start": "2026-06-01", "end": "2026-07-12"}
    return spec


def _protocol(path: Path, spec: dict, *, end: str) -> Path:
    doc, _ = paper.load_paper_protocol()
    doc = copy.deepcopy(doc)
    doc["candidate"]["spec_sha256"] = document_sha256(spec)
    doc["candidate"]["trial_id"] = trial_id_for_spec(spec)
    doc["schedule"]["end"] = end
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


@dataclass(frozen=True)
class World:
    base: Path
    research_okx: Path
    v1_panel: Path
    v1_join: Path
    paper_root: Path
    archives: dict
    spec: dict
    final_protocol: Path
    interim_protocol: Path

    def read(self, tmp: Path, *, protocol: Path | None = None, confirm: bool = True, **kw):
        return paper.run_paper_read(
            confirm=confirm,
            root=kw.pop("root", self.paper_root),
            ledger_path=kw.pop("ledger_path", tmp / "ledger.jsonl"),
            artifact_dir=kw.pop("artifact_dir", tmp / "artifacts"),
            protocol_path=protocol or self.final_protocol,
            spec=self.spec,
            v1_join_path=kw.pop("v1_join_path", self.v1_join),
        )


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> World:
    base = tmp_path_factory.mktemp("paper_world")
    rng = np.random.default_rng(20260928)
    parsed: dict[str, pd.DataFrame] = {}
    archives: dict[str, bytes] = {}
    frames: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for i, ccy in enumerate(SYMBOLS):
        symbol = BINANCE_SYMBOL_MAP[ccy]["symbol"]
        raw = _metrics_raw(rng, ccy)
        pieces = []
        # The v1 panel is built from the same parsed daily CSVs the downloader fetches,
        # as the real one was built from the same Vision archives.
        for stamp, rows in raw.groupby(raw.index.normalize()):
            day = pd.Timestamp(stamp).date()
            text = _csv(rows, symbol)
            pieces.append(parse_metrics_csv(text))
            if day >= paper_data.FORWARD_ARCHIVE_START:
                name = f"{symbol}-metrics-{day.isoformat()}.zip"
                key = f"{VISION_BASE}data/futures/um/daily/metrics/{symbol}/{name}"
                payload = _zip(name, text)
                archives[key] = payload
                archives[key + ".CHECKSUM"] = f"{sha256_bytes(payload)}  {name}\n".encode()
        merged = pd.concat(pieces)
        parsed[ccy] = merged[~merged.index.duplicated(keep="last")].sort_index()
        frames[ccy] = _okx_frames(rng, ccy, i)
    research_okx = base / "research_okx"
    _write_research_okx(research_okx, frames)
    v1_panel = base / "binance_metrics_hourly_v1.parquet"
    _v1_panel(v1_panel, parsed)
    v1_join = base / "binance_metrics_okx_pit_v1.parquet"
    join_mod.write_pit_join(
        WORLD_START, HISTORY_END, metrics_panel_path=v1_panel, okx_root=research_okx,
        ccys=SYMBOLS, output_path=v1_join,
    )
    paper_root = base / "crypto_paper"
    paper_data.seed_paper_corpus(root=paper_root, research_okx_root=research_okx, symbols=SYMBOLS)
    report = paper_data.update_binance_forward(
        root=paper_root, symbols=SYMBOLS, http_get=_getter(archives), today=TODAY,
    )
    assert report["ok"] and report["downloaded"] == len(SYMBOLS) * 22, report
    paper_data.build_paper_metrics_panel(root=paper_root, symbols=SYMBOLS, v1_panel_path=v1_panel)
    spec = _synthetic_spec()
    return World(
        base=base, research_okx=research_okx, v1_panel=v1_panel, v1_join=v1_join,
        paper_root=paper_root, archives=archives, spec=spec,
        final_protocol=_protocol(base / "protocol_final.json", spec, end="2026-09-06"),
        interim_protocol=_protocol(base / "protocol_interim.json", spec, end="2026-09-30"),
    )


@pytest.fixture
def clean_code(monkeypatch):
    monkeypatch.setattr(paper, "_code_identity", lambda: dict(CLEAN_CODE))


def _ledger_types(path: Path) -> list[str]:
    return [entry["type"] for entry in paper.read_ledger(path)]


def _artifact(out: dict) -> dict:
    return json.loads(Path(out["artifact"]).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------
# The pre-registration
# ----------------------------------------------------------------------------


def test_the_protocol_file_is_the_committed_preregistration(tmp_path, monkeypatch):
    doc, digest = paper.load_paper_protocol()
    assert digest == paper.PROTOCOL_SHA256
    assert doc["candidate"]["spec_sha256"] == document_sha256(M1_FORMAL_SPEC)
    assert doc["candidate"]["trial_id"] == trial_id_for_spec(M1_FORMAL_SPEC)
    look = doc["candidate"]["formal_look"]
    start, end = paper.membership_bounds(doc)
    # The start is the channel's rule applied to the moment the formal look completed.
    assert start == pd.Timestamp(window_start_for_freeze(look["completed_at"]))
    rule = load_validation_protocol()[0]["validation"]["horizon_rule"]
    horizon = horizon_for_planning_sr(
        n_shortlist=1, planning_per_event_sr=look["per_event_sr"],
        events_per_day=look["events_per_day"], rule=rule,
    )
    assert horizon == {"feasible": True, "min_events": 390, "days_needed": 205,
                       "horizon_days": 210, "reason": None}
    assert end == start + pd.Timedelta(days=horizon["horizon_days"])
    assert look["events_per_day"] == round(look["n_events"] / 1287, 6)

    edited = copy.deepcopy(doc)
    edited["schedule"]["end"] = "2027-06-01"
    target = tmp_path / "paper_m1_v1.json"
    target.write_text(json.dumps(edited), encoding="utf-8")
    monkeypatch.setattr(paper, "PROTOCOL_PATH", target)
    with pytest.raises(paper.PaperTestError, match="differs from the committed"):
        paper.load_paper_protocol()


def test_the_protocol_matches_the_formal_artifact_when_it_is_present():
    artifact = Path(quantbox.__file__).resolve().parents[1] / "reports" / "binance_metrics_v3" / (
        "m1_formal_result.json"
    )
    if not artifact.is_file():
        pytest.skip("the formal M1 artifact lives in the gitignored reports tree")
    result = json.loads(artifact.read_text(encoding="utf-8"))
    look = paper.load_paper_protocol()[0]["candidate"]["formal_look"]
    summary = result["gate_suite"]["backtest_summary"]
    gate2 = result["gate_suite"]["gate_2_multiple_testing"]
    assert result["trial_id"] == paper.load_paper_protocol()[0]["candidate"]["trial_id"]
    assert result["completed_at"] == look["completed_at"]
    assert summary["n_events"] == look["n_events"]
    assert summary["avg_net_margin_ret"] == look["avg_net_margin_ret"]
    assert summary["liquidation_events"] == look["liquidation_events"]
    assert gate2["observed_sr"] == look["per_event_sr"] and gate2["dsr"] == look["dsr"]
    assert result["gate_suite"]["blockers"] == look["blockers"]


# ----------------------------------------------------------------------------
# The grant on the join
# ----------------------------------------------------------------------------


def _grant(**changes) -> join_mod.PaperForwardGrant:
    base = join_mod.PaperForwardGrant(
        protocol_id="paper_m1_v1", protocol_sha256="b" * 64,
        as_of="2026-09-01 05:00:00", read_entry_hash="c" * 64,
    )
    return replace(base, **changes)


def test_the_join_refuses_forward_grids_without_a_valid_grant():
    with pytest.raises(ValueError, match="侵入"):
        join_mod._hourly_grid("2026-07-01 00:00", "2026-08-01 00:00")
    grid = join_mod._hourly_grid("2026-07-01 00:00", "2026-09-01 05:00", forward_grant=_grant())
    assert grid[-1] == pd.Timestamp("2026-09-01 05:00")
    with pytest.raises(ValueError, match="侵入"):
        join_mod._hourly_grid("2026-07-01 00:00", "2026-09-01 06:00", forward_grant=_grant())
    malformed = (
        _grant(protocol_id="validation_channel_v1"),
        _grant(protocol_sha256="not-a-hash"),
        _grant(read_entry_hash="C" * 64),
        _grant(as_of="2026-09-01 05:30:00"),
        _grant(as_of=HISTORY_END),
    )
    for grant in malformed:
        with pytest.raises(ValueError):
            join_mod._hourly_grid("2026-07-01 00:00", "2026-08-01 00:00", forward_grant=grant)
    with pytest.raises(ValueError, match="PaperForwardGrant"):
        join_mod._hourly_grid("2026-07-01 00:00", "2026-08-01 00:00", forward_grant=object())
    # Inside the sandbox a grant changes nothing; the research writer cannot take one.
    assert join_mod._hourly_grid("2026-07-01 00:00", HISTORY_END).equals(
        join_mod._hourly_grid("2026-07-01 00:00", HISTORY_END, forward_grant=_grant())
    )
    assert "forward_grant" not in inspect.signature(join_mod.write_pit_join).parameters


def test_only_the_paper_module_mints_paper_grants():
    package = Path(quantbox.__file__).resolve().parent
    minted = {
        path.relative_to(package).as_posix(): path.read_text(encoding="utf-8").count(
            "PaperForwardGrant("
        )
        for path in package.rglob("*.py")
    }
    assert {k: v for k, v in minted.items() if v} == {"research/v2_paper_m1.py": 1}


# ----------------------------------------------------------------------------
# Ledger and verdict rule
# ----------------------------------------------------------------------------


def test_the_ledger_chain_detects_edits_and_foreign_protocols(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    paper._append_entry(ledger, "register", {"protocol_sha256": "d" * 64})
    paper._append_entry(ledger, "read_open", {"read_index": 0, "as_of": "2026-09-01 00:00:00"})
    entries = paper.read_ledger(ledger)
    assert [e["index"] for e in entries] == [0, 1]
    assert entries[1]["prev_hash"] == entries[0]["entry_hash"]
    assert paper.ledger_state(entries, "d" * 64)["reads"] == 1
    with pytest.raises(paper.PaperTestError, match="different protocol"):
        paper.ledger_state(entries, "e" * 64)
    with pytest.raises(paper.PaperTestError, match="unknown"):
        paper._append_entry(ledger, "note", {})

    lines = ledger.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1].replace("2026-09-01", "2026-08-01")
    ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(paper.PaperTestError, match="chain broken"):
        paper.read_ledger(ledger)
    ledger.write_text(lines[0] + "\n{torn", encoding="utf-8")
    with pytest.raises(paper.PaperTestError, match="not JSON"):
        paper.read_ledger(ledger)


def test_the_verdict_rule_needs_significance_and_a_positive_mean():
    rng = np.random.default_rng(1)
    strong = list(rng.normal(0.05, 0.1, 400))
    assert paper.decide_paper_verdict(strong)["verdict"] == "supported"
    weak = [0.1, -0.1] * 200
    decision = paper.decide_paper_verdict(weak)
    assert decision["verdict"] == "not_supported"
    assert decision["reasons"][0].startswith("DEFLATED_SHARPE_BELOW_0.95")
    negative = [-abs(v) for v in strong]
    assert any(r.startswith("MEAN_NET_NOT_POSITIVE") for r in paper.decide_paper_verdict(negative)["reasons"])
    thin = paper.decide_paper_verdict([0.1] * 5 + [0.2] * 5)
    assert thin["verdict"] == "not_supported" and "too_thin" in thin["reasons"][0]
    summary = paper.summarize_returns([0.1, -0.05, 0.2])
    assert summary["n"] == 3 and summary["positive_rate"] == round(2 / 3, 4)
    assert summary["mean_ci95"][0] < summary["mean"] < summary["mean_ci95"][1]


# ----------------------------------------------------------------------------
# Paper corpus: Binance archives, forward panel, coverage, loader
# ----------------------------------------------------------------------------


def test_the_forward_panel_extends_v1_and_its_overlap_day_matches(world):
    provenance = json.loads(
        paper_data.panel_path(world.paper_root).with_suffix(".provenance.json").read_text(encoding="utf-8")
    )
    assert provenance["end"] == "2026-09-09 23:00:00" and provenance["start"] == str(WORLD_START)
    assert provenance["overlap_check"]["rows_equal_per_ccy"] == {ccy: 24 for ccy in SYMBOLS}
    panel = pd.read_parquet(paper_data.panel_path(world.paper_root))
    v1 = pd.read_parquet(world.v1_panel)
    history = panel.loc[pd.DatetimeIndex(panel.index.get_level_values("decision_ts")) <= V1_PANEL_END]
    pd.testing.assert_frame_equal(history, v1.loc[history.index])
    # The research inputs were only read.
    assert json.loads(world.v1_panel.with_suffix(".provenance.json").read_text(encoding="utf-8"))[
        "panel_sha256"] == sha256_file(world.v1_panel)


def test_the_forward_panel_refuses_when_the_overlap_day_differs(world, tmp_path):
    archives = dict(world.archives)
    symbol = BINANCE_SYMBOL_MAP["ADA"]["symbol"]
    name = f"{symbol}-metrics-2026-08-20.zip"
    key = f"{VISION_BASE}data/futures/um/daily/metrics/{symbol}/{name}"
    with zipfile.ZipFile(io.BytesIO(archives[key])) as handle:
        text = handle.read(handle.namelist()[0]).decode("utf-8")
    frame = pd.read_csv(io.StringIO(text))
    frame.loc[frame["create_time"] == "2026-08-20 10:00:00", "sum_open_interest_value"] *= 1.01
    payload = _zip(name, frame.to_csv(index=False))
    archives[key] = payload
    archives[key + ".CHECKSUM"] = f"{sha256_bytes(payload)}  {name}\n".encode()
    root = tmp_path / "paper"
    paper_data.update_binance_forward(root=root, symbols=SYMBOLS, http_get=_getter(archives), today=TODAY)
    with pytest.raises(paper_data.PaperDataError, match="ADA: 2026-08-20 re-aligned"):
        paper_data.build_paper_metrics_panel(root=root, symbols=SYMBOLS, v1_panel_path=world.v1_panel)


def test_vision_archives_are_verified_before_they_are_kept(tmp_path):
    symbol = BINANCE_SYMBOL_MAP["BTC"]["symbol"]
    good_day, bad_day, absent_day = (date(2026, 8, 19), date(2026, 8, 20), date(2026, 8, 21))
    raw = pd.DataFrame(
        {column: [1.0, 2.0] for column in METRICS_COLUMNS},
        index=pd.DatetimeIndex(["2026-08-19 00:05:00", "2026-08-19 00:10:00"]),
    )
    archives: dict[str, bytes] = {}
    for day in (good_day, bad_day):
        name = f"{symbol}-metrics-{day.isoformat()}.zip"
        key = f"{VISION_BASE}data/futures/um/daily/metrics/{symbol}/{name}"
        payload = _zip(name, _csv_for_day(raw.set_axis(raw.index + (pd.Timestamp(day) - pd.Timestamp(good_day))), symbol, day))
        archives[key] = payload
        digest = sha256_bytes(payload) if day == good_day else "0" * 64
        archives[key + ".CHECKSUM"] = f"{digest}  {name}\n".encode()
    report = paper_data.update_binance_forward(
        root=tmp_path, symbols=["BTC"], http_get=_getter(archives), today=absent_day + timedelta(days=1),
    )
    state = json.loads((tmp_path / paper_data.BINANCE_STATE_FILE).read_text(encoding="utf-8"))["BTC"]
    assert list(state["archives"]) == [good_day.isoformat()]
    assert state["missing"] == {absent_day.isoformat(): "HTTP 404"}
    assert report["n_errors"] == 1 and "2026-08-20" in next(iter(report["errors"]))
    kept = sorted(p.name for p in paper_data.archive_dir(tmp_path, symbol).iterdir())
    assert kept == [f"{symbol}-metrics-{good_day.isoformat()}.zip"]


def test_the_panel_end_waits_for_unpublished_days_and_passes_permanent_gaps():
    def state(days_by_ccy):
        return {ccy: {"archives": {d: "x" for d in days}} for ccy, days in days_by_ccy.items()}

    full = [f"2026-08-{d:02d}" for d in range(19, 26)]
    assert paper_data.metrics_panel_end(state({"A": full, "B": full}), ["A", "B"]) == pd.Timestamp(
        "2026-08-25 23:00")
    # B lacks 08-24 but already has 08-25: not yet a permanent gap, so the panel stops at 08-23.
    b_recent_gap = [d for d in full if d != "2026-08-24"]
    assert paper_data.metrics_panel_end(state({"A": full, "B": b_recent_gap}), ["A", "B"]) == (
        pd.Timestamp("2026-08-23 23:00"))
    # Three days later the missing day is a permanent gap; the end must be a day both have.
    later = [f"2026-08-{d:02d}" for d in range(19, 29)]
    b_permanent = [d for d in later if d != "2026-08-24"]
    assert paper_data.metrics_panel_end(state({"A": later, "B": b_permanent}), ["A", "B"]) == (
        pd.Timestamp("2026-08-28 23:00"))
    assert paper_data.metrics_panel_end(state({"A": later, "B": []}), ["A", "B"]) is None


def test_coverage_is_bounded_by_bars_funding_fetch_and_metrics(world, tmp_path):
    coverage = paper_data.paper_coverage(root=world.paper_root, symbols=SYMBOLS)
    assert coverage["problems"] == []
    assert pd.Timestamp(coverage["as_of"]) == EXPECTED_AS_OF
    assert pd.Timestamp(coverage["min_horizon"]) == EXPECTED_HORIZON
    # A funding fetch older than the last bar bounds the horizon: exits need funding
    # fetched at least an hour after them.
    import shutil

    root = tmp_path / "paper"
    shutil.copytree(world.paper_root, root, ignore=shutil.ignore_patterns("pit"))
    state_path = root / paper_data.OKX_STATE_FILE
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["ETH"]["funding_checked_at"] = "2026-09-08 20:30:00"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    moved = paper_data.paper_coverage(root=root, symbols=SYMBOLS)
    assert moved["okx"]["ETH"]["horizon"] == "2026-09-08 19:00:00"
    assert moved["as_of"] == "2026-09-08 19:00:00"
    assert moved["okx"]["BTC"]["horizon"] == str(EXPECTED_HORIZON)


def test_the_paper_loader_matches_the_shell_loader_inside_the_sandbox(world, monkeypatch):
    monkeypatch.setattr(shell, "PERP_OKX_DIR", world.research_okx)
    for ccy in ("ADA", "BTC"):
        expected, _ = shell.load_symbol(ccy, HISTORY_END, require_funding=True)
        got = paper_data.load_paper_symbol(world.paper_root, ccy, cutoff=pd.Timestamp(HISTORY_END))
        pd.testing.assert_frame_equal(got.ohlcv, expected.ohlcv)
        pd.testing.assert_frame_equal(got.funding, expected.funding)
        assert got.gap_intervals == expected.gap_intervals and got.basis is None


# ----------------------------------------------------------------------------
# OKX tail: append only, backward funding pages, blocks
# ----------------------------------------------------------------------------


class FakeOkx:
    rateLimit = 0

    def __init__(self, bars: pd.DataFrame, funding: pd.Series):
        self.bars = bars
        self.funding = funding
        self.funding_params: list[dict] = []

    def load_markets(self):
        return {"BTC/USDT:USDT": {"symbol": "BTC/USDT:USDT", "id": "BTC-USDT-SWAP", "swap": True,
                                  "linear": True, "settle": "USDT", "base": "BTC", "quote": "USDT",
                                  "info": {}}}

    def fetch_ohlcv(self, symbol, timeframe="1h", since=None, limit=None, params=None):
        stamps = self.bars.index.as_unit("ms").asi8
        keep = [i for i, ts in enumerate(stamps) if since is None or ts >= since][: limit or 300]
        return [[int(stamps[i]), *map(float, self.bars.iloc[i][["open", "high", "low", "close", "volume"]])]
                for i in keep]

    def fetch_funding_rate_history(self, symbol, since=None, limit=None, params=None):
        params = dict(params or {})
        self.funding_params.append(params)
        stamps = self.funding.index.as_unit("ms").asi8
        rows = [(int(ts), float(v)) for ts, v in zip(stamps, self.funding.to_numpy())
                if "after" not in params or ts < int(params["after"])]
        rows = rows[-(limit or 100):]
        return [{"timestamp": ts, "fundingRate": rate} for ts, rate in rows]


def _tail_world(tmp_path: Path, *, hourly_funding: bool = False):
    hours = pd.date_range("2026-08-10 00:00", "2026-08-20 00:00", freq="1h")
    rng = np.random.default_rng(3)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(hours))))
    bars = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                         "volume": 1000.0}, index=pd.DatetimeIndex(hours, name="dt").as_unit("ms"))
    step = "1h" if hourly_funding else "8h"
    stamps = pd.date_range("2026-08-10 00:00", "2026-08-20 00:00", freq=step)
    rates = pd.Series(rng.normal(1e-4, 1e-4, len(stamps)), index=pd.DatetimeIndex(stamps).as_unit("ms"))
    stored_until = pd.Timestamp("2026-08-15 00:00")
    research = tmp_path / "research"
    folder = research / "BTC-USDT-SWAP"
    folder.mkdir(parents=True)
    bars.loc[:stored_until].to_parquet(folder / "ohlcv_1h.parquet")
    pd.DataFrame({"rate": rates.loc[:stored_until], "source": "okx_realized"}).to_parquet(
        folder / "funding.parquet")
    (folder / "manifest_1h.json").write_text(
        json.dumps({"captured_at": "2026-08-15T01:05:00+00:00", "errors": {}}), encoding="utf-8")
    root = tmp_path / "paper"
    paper_data.seed_paper_corpus(root=root, research_okx_root=research, symbols=["BTC"])
    return root, bars, rates, stored_until


def _ms(stamp: str) -> int:
    return int(pd.Timestamp(stamp).tz_localize("UTC").timestamp() * 1000)


def test_the_okx_tail_is_append_only_and_discloses_revisions(tmp_path):
    root, bars, rates, stored_until = _tail_world(tmp_path)
    before = pd.read_parquet(paper_data.okx_dir(root, "BTC") / "ohlcv_1h.parquet")
    served = bars.copy()
    served.loc[stored_until, "close"] *= 1.001          # the exchange revised a stored bar
    served = served.drop(pd.Timestamp("2026-08-16 05:00"))  # and has a real hole later
    exchange = FakeOkx(served, rates)
    report = paper_data.update_okx_tail(
        root=root, symbols=["BTC"], exchange=exchange, now_ms=_ms("2026-08-17 00:30"),
    )
    assert report["ok"], report
    after = pd.read_parquet(paper_data.okx_dir(root, "BTC") / "ohlcv_1h.parquet")
    pd.testing.assert_frame_equal(after.loc[:stored_until], before)
    # Closed bars only: the bar opening at 2026-08-17 00:00 closes at 01:00, after `now`.
    assert after.index[-1] == pd.Timestamp("2026-08-16 23:00")
    assert pd.Timestamp("2026-08-16 05:00") not in after.index
    state = json.loads((root / paper_data.OKX_STATE_FILE).read_text(encoding="utf-8"))["BTC"]
    assert state["ohlcv_gaps"] == [{"after": "2026-08-16 04:00:00", "before": "2026-08-16 06:00:00",
                                    "missing_hours": 1}]
    revised = state["ohlcv_overlap_mismatches"][0]["rows"]
    assert revised == [{"ts": str(stored_until), "column": "close",
                        "stored": float(before.loc[stored_until, "close"]),
                        "refetched": float(served.loc[stored_until, "close"])}]
    funding = pd.read_parquet(paper_data.okx_dir(root, "BTC") / "funding.parquet")
    assert funding.index[-1] == pd.Timestamp("2026-08-17 00:00")
    assert state["funding_appended_rows"] == 6
    assert state["funding_checked_at"] == "2026-08-17 00:30:00"


def test_funding_pages_backward_past_one_hundred_settlements(tmp_path):
    root, bars, rates, stored_until = _tail_world(tmp_path, hourly_funding=True)
    exchange = FakeOkx(bars, rates)
    report = paper_data.update_okx_tail(
        root=root, symbols=["BTC"], exchange=exchange, now_ms=_ms("2026-08-20 00:30"),
    )
    assert report["ok"], report
    funding = pd.read_parquet(paper_data.okx_dir(root, "BTC") / "funding.parquet")
    expected = rates.loc[:pd.Timestamp("2026-08-20 00:00")]
    assert list(funding.index) == list(expected.index)
    assert np.array_equal(funding["rate"].to_numpy(), expected.to_numpy())
    assert report["appended_funding"] == 120
    assert sum("after" in p for p in exchange.funding_params) >= 1


def test_funding_blocks_when_history_stops_reaching_the_stored_rows(tmp_path):
    root, bars, rates, stored_until = _tail_world(tmp_path)
    trimmed = rates.loc[rates.index > stored_until + pd.Timedelta(hours=40)]
    report = paper_data.update_okx_tail(
        root=root, symbols=["BTC"], exchange=FakeOkx(bars, trimmed), now_ms=_ms("2026-08-20 00:30"),
    )
    assert not report["ok"] and "BTC" in report["funding_blocked"]
    state = json.loads((root / paper_data.OKX_STATE_FILE).read_text(encoding="utf-8"))["BTC"]
    assert state["funding_checked_at"] == "2026-08-15 01:05:00"
    assert "no longer reaches" in state["funding_blocked"]["reason"]
    funding = pd.read_parquet(paper_data.okx_dir(root, "BTC") / "funding.parquet")
    assert funding.index[-1] == stored_until
    coverage = paper_data.paper_coverage(root=root, symbols=["BTC"])
    assert any("funding blocked" in p for p in coverage["problems"])

    root2, bars2, rates2, stored2 = _tail_world(tmp_path / "gap")
    holed = rates2.drop(rates2.loc[stored2 + pd.Timedelta(hours=1):stored2 + pd.Timedelta(hours=40)].index)
    report2 = paper_data.update_okx_tail(
        root=root2, symbols=["BTC"], exchange=FakeOkx(bars2, holed), now_ms=_ms("2026-08-20 00:30"),
    )
    assert "BTC" in report2["funding_blocked"]
    assert "after the last stored settlement" in report2["funding_blocked"]["BTC"]["reason"]

    root3, bars3, _, _ = _tail_world(tmp_path / "empty")
    report3 = paper_data.update_okx_tail(
        root=root3, symbols=["BTC"], exchange=FakeOkx(bars3, rates2.iloc[0:0]),
        now_ms=_ms("2026-08-20 00:30"),
    )
    state3 = json.loads((root3 / paper_data.OKX_STATE_FILE).read_text(encoding="utf-8"))["BTC"]
    assert "returned no rows" in report3["errors"]["BTC"]
    assert state3["funding_checked_at"] == "2026-08-15 01:05:00"


# ----------------------------------------------------------------------------
# Reads
# ----------------------------------------------------------------------------


def test_preflight_and_refusals_write_nothing(world, tmp_path, monkeypatch, clean_code):
    plan = world.read(tmp_path, confirm=False)
    assert plan["confirmed"] is False and plan["problems"] == []
    assert pd.Timestamp(plan["as_of"]) == EXPECTED_AS_OF and plan["final_read"] is True
    assert not (tmp_path / "ledger.jsonl").exists() and not (tmp_path / "artifacts").exists()

    monkeypatch.setattr(paper, "_code_identity", lambda: {**CLEAN_CODE, "dirty": [
        "quantbox/research/v2_paper_m1.py"]})
    with pytest.raises(paper.PaperTestError, match="uncommitted changes"):
        world.read(tmp_path)
    assert not (tmp_path / "ledger.jsonl").exists()

    monkeypatch.setattr(paper, "_code_identity", lambda: dict(CLEAN_CODE))
    other = copy.deepcopy(world.spec)
    other["entry_rule"]["leverage"] = 3
    with pytest.raises(paper.PaperTestError, match="spec_sha256 differs"):
        paper.run_paper_read(confirm=True, root=world.paper_root, ledger_path=tmp_path / "ledger.jsonl",
                             artifact_dir=tmp_path / "artifacts", protocol_path=world.final_protocol,
                             spec=other, v1_join_path=world.v1_join)
    assert not (tmp_path / "ledger.jsonl").exists()


def test_read_open_is_written_before_the_forward_join_and_failures_count(world, tmp_path, monkeypatch,
                                                                         clean_code):
    seen: dict = {}

    def exploding_join(*args, forward_grant=None, **kwargs):
        entries = paper.read_ledger(tmp_path / "ledger.jsonl")
        seen["types"] = [e["type"] for e in entries]
        seen["grant"] = forward_grant
        seen["open_hash"] = entries[-1]["entry_hash"]
        raise RuntimeError("boom")

    monkeypatch.setattr(paper, "build_pit_join", exploding_join)
    with pytest.raises(RuntimeError, match="boom"):
        world.read(tmp_path)
    assert seen["types"] == ["register", "read_open"]
    assert seen["grant"].read_entry_hash == seen["open_hash"]
    assert pd.Timestamp(seen["grant"].as_of) == EXPECTED_AS_OF
    entries = paper.read_ledger(tmp_path / "ledger.jsonl")
    assert [e["type"] for e in entries] == ["register", "read_open", "read_failure"]
    assert entries[2]["read_open_hash"] == entries[1]["entry_hash"]
    assert entries[2]["error_type"] == "RuntimeError"


def test_a_history_mismatch_with_the_frozen_join_fails_the_read(world, tmp_path, clean_code):
    tampered = tmp_path / "v1_join.parquet"
    frame = pd.read_parquet(world.v1_join)
    row = (pd.Timestamp("2026-07-01 12:00"), "ETH")
    frame.loc[row, "closed_close"] = frame.loc[row, "closed_close"] * 1.0001
    frame.to_parquet(tampered)
    provenance = json.loads(world.v1_join.with_suffix(".provenance.json").read_text(encoding="utf-8"))
    provenance["panel_sha256"] = sha256_file(tampered)
    tampered.with_suffix(".provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
    with pytest.raises(paper.PaperTestError, match=r"differs from the frozen v1 join in \['closed_close'\]"):
        world.read(tmp_path, v1_join_path=tampered)
    assert _ledger_types(tmp_path / "ledger.jsonl") == ["register", "read_open", "read_failure"]


def test_the_final_read_settles_members_only_and_records_the_one_verdict(world, tmp_path, monkeypatch,
                                                                         clean_code):
    settled_rows: list[pd.DataFrame] = []
    real = paper.m1_signal_rows_to_events

    def spy(symbol, rows, data, *, leverage):
        settled_rows.append(rows)
        return real(symbol, rows, data, leverage=leverage)

    monkeypatch.setattr(paper, "m1_signal_rows_to_events", spy)
    out = world.read(tmp_path)
    assert out["final_read"] is True
    ledger = tmp_path / "ledger.jsonl"
    entries = paper.read_ledger(ledger)
    assert [e["type"] for e in entries] == ["register", "read_open", "read_result", "verdict"]
    artifact = _artifact(out)
    assert sha256_file(Path(out["artifact"])) == entries[2]["artifact_sha256"] == out["artifact_sha256"]
    start, end = pd.Timestamp("2026-08-23"), pd.Timestamp("2026-09-06")

    # Only members reach the settlement functions: nothing entered at or before the start.
    for rows in settled_rows:
        entries_ts = pd.to_datetime(rows["entry_bar_open_ts"])
        assert ((entries_ts > start) & (entries_ts <= end)).all()
    trades = artifact["trades"]
    assert len(trades) >= 20 and artifact["open_positions"] == []
    assert artifact["signals"]["members"] == len(trades)
    assert artifact["signals"]["generated_over_data_span"] > len(trades)
    for trade in trades:
        entry = pd.Timestamp(trade["entry_ts"])
        assert start < entry <= end
        assert entry == pd.Timestamp(trade["decision_ts"]) + pd.Timedelta(hours=1)
        assert pd.Timestamp(trade["planned_exit_ts"]) == entry + pd.Timedelta(hours=24)
        assert trade["direction"] == (-1 if trade["r24"] > 0 else 1) and trade["oi24"] < 0
        if not trade["liquidated"]:
            # The secondary measure is the same trade unlevered.
            assert abs(trade["net_margin_ret_1x"] * 5 - trade["net_margin_ret"]) < 2e-5

    # One trade by hand, straight from the paper files.
    trade = next(t for t in trades if not t["liquidated"])
    folder = paper_data.okx_dir(world.paper_root, trade["symbol"])
    ohlcv = pd.read_parquet(folder / "ohlcv_1h.parquet")
    funding = pd.read_parquet(folder / "funding.parquet")
    entry_ts, exit_ts = pd.Timestamp(trade["entry_ts"]), pd.Timestamp(trade["planned_exit_ts"])
    entry_px, exit_px = ohlcv.loc[entry_ts, "open"], ohlcv.loc[exit_ts, "open"]
    d = trade["direction"]
    rates = funding.loc[(funding.index > entry_ts) & (funding.index <= exit_ts), "rate"]
    slip = shell.SLIPPAGE_TIER_BPS[shell.SYMBOL_SLIPPAGE_TIER[trade["symbol"]]]
    by_hand = ((exit_px - entry_px) / entry_px * d * 5 + float((-d * rates).sum()) * 5
               - 2 * (5 + slip) / 10_000 * 5)
    assert abs(by_hand - trade["net_margin_ret"]) < 2e-6

    nets = [t["net_margin_ret"] for t in trades]
    verdict = paper.decide_paper_verdict(nets)
    assert artifact["verdict"]["verdict"] == verdict["verdict"] == entries[3]["verdict"]
    assert entries[3]["n"] == len(trades)
    assert artifact["primary"]["summary"] == paper.summarize_returns(nets)
    assert artifact["paper_account"]["closed_pnl_usdt"] == round(sum(nets) * 100, 2)

    status = paper.paper_status(root=world.paper_root, ledger_path=ledger,
                                protocol_path=world.final_protocol, symbols=list(SYMBOLS))
    assert status["verdict"]["verdict"] == verdict["verdict"]
    assert status["ledger"]["reads"] == 1 and status["last_result"]["closed"] == len(trades)
    with pytest.raises(paper.PaperTestError, match="verdict is recorded"):
        world.read(tmp_path)
    assert len(paper.read_ledger(ledger)) == 4


def test_an_interim_read_reports_open_positions_apart_and_gives_no_verdict(world, tmp_path, clean_code):
    out = world.read(tmp_path, protocol=world.interim_protocol)
    assert out["final_read"] is False and out["verdict"] is None
    assert _ledger_types(tmp_path / "ledger.jsonl") == ["register", "read_open", "read_result"]
    artifact = _artifact(out)
    assert artifact["label"].startswith("interim read")
    assert artifact["primary"]["dsr_label"] == "interim, display only"
    opened = artifact["open_positions"]
    assert any(p["symbol"] == "BTC" and p["direction"] == -1 for p in opened)
    for position in opened:
        assert pd.Timestamp(position["planned_exit_ts"]) > EXPECTED_HORIZON
        assert pd.Timestamp(position["entry_ts"]) > pd.Timestamp("2026-08-23")
        assert position["status"] in {"open", "liquidated"}
    closed_keys = {(t["symbol"], t["entry_ts"]) for t in artifact["trades"]}
    assert not closed_keys & {(p["symbol"], p["entry_ts"]) for p in opened}
    assert all(pd.Timestamp(t["planned_exit_ts"]) <= EXPECTED_HORIZON for t in artifact["trades"])
    assert artifact["signals"]["members"] == len(artifact["trades"]) + len(opened)

    second = world.read(tmp_path, protocol=world.interim_protocol)
    assert second["read_index"] == 1
    assert _ledger_types(tmp_path / "ledger.jsonl") == [
        "register", "read_open", "read_result", "read_open", "read_result"]


def test_a_scheduled_history_end_advance_leaves_a_paper_read_unchanged(world, tmp_path, monkeypatch,
                                                                       clean_code):
    """The history check is bound to the registration boundary (the frozen v1 join's end),
    not to the live HISTORY_END, which moves on its own schedule from 2027-01-01."""
    before = _artifact(world.read(tmp_path / "before", protocol=world.interim_protocol))
    monkeypatch.setattr(join_mod, "HISTORY_END", "2026-09-01")
    after = _artifact(world.read(tmp_path / "after", protocol=world.interim_protocol))
    assert after["inputs"]["history_equality"] == before["inputs"]["history_equality"]
    assert after["inputs"]["history_equality"]["through"] == str(paper.REGISTRATION_BOUNDARY)
    assert after["trades"] == before["trades"]
    assert after["open_positions"] == before["open_positions"]


def test_cli_status_and_preflight_write_nothing(tmp_path):
    from quantbox.cli import app

    cli = CliRunner()
    status = cli.invoke(app, ["v2-paper", "status"])
    assert status.exit_code == 0, status.output
    body = json.loads(status.stdout)
    assert body["protocol_sha256"] == paper.PROTOCOL_SHA256
    assert body["ledger"]["registered"] is False and body["verdict"] is None
    preflight = cli.invoke(app, ["v2-paper", "read"])
    assert preflight.exit_code == 2
    assert "paper corpus not seeded" in preflight.stdout
    assert not Path(paper.DEFAULT_LEDGER_PATH).exists()
