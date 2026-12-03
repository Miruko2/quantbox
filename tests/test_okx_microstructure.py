"""OKX public microstructure parsing, aggregation and blind-window tests."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import types
from datetime import datetime, timedelta, timezone

import pytest

from quantbox.data.okx_microstructure import (
    BUCKET_KIND,
    CHANNELS,
    DEFAULT_STREAM_NAME,
    UNIVERSE_STREAM_NAME,
    OkxSubscriptionError,
    ExecutionBucketAggregator,
    audit_microstructure_jsonl,
    audit_okx_microstructure,
    bootstrap_state,
    normalize_inst_id,
    normalize_stream_name,
    parse_public_message,
    run_okx_microstructure_watch,
    run_watch_from_events,
    stream_dir,
    subscription_args,
    watch_lock_name,
)


INST = "BTC-USDT-SWAP"
NOW = datetime.now(timezone.utc).replace(microsecond=0)
T0 = int(NOW.timestamp() * 1000) // 5_000 * 5_000


def _ack(channel: str, inst_id: str = INST) -> dict:
    return {"event": "subscribe", "arg": {"channel": channel, "instId": inst_id}}


def _book(
    channel: str,
    ts_ms: int,
    *,
    bid: float = 100.0,
    ask: float = 100.1,
    seq_id: int = 10,
    inst_id: str = INST,
) -> dict:
    levels = 1 if channel == "bbo-tbt" else 5
    bids = [[f"{bid - i * 0.1:.1f}", str(10 + i), "0", str(2 + i)] for i in range(levels)]
    asks = [[f"{ask + i * 0.1:.1f}", str(11 + i), "0", str(3 + i)] for i in range(levels)]
    return {
        "arg": {"channel": channel, "instId": inst_id},
        "data": [{"bids": bids, "asks": asks, "ts": str(ts_ms), "seqId": seq_id}],
    }


def _trade(
    ts_ms: int,
    *,
    side: str = "buy",
    trade_id: str = "1001",
    price: float = 100.05,
    size: float = 2.0,
    count: int = 1,
    inst_id: str = INST,
) -> dict:
    return {
        "arg": {"channel": "trades", "instId": inst_id},
        "data": [{
            "instId": inst_id,
            "tradeId": trade_id,
            "px": str(price),
            "sz": str(size),
            "side": side,
            "count": str(count),
            "source": "0",
            "seqId": "12",
            "ts": str(ts_ms),
        }],
    }


def _events(payload: dict) -> list[dict]:
    parsed = parse_public_message(payload, allowed_inst_ids={INST})
    assert parsed["kind"] == "data"
    return parsed["events"]


def test_normalization_and_subscription_matrix():
    assert normalize_inst_id("btc/usdt") == INST
    assert normalize_inst_id("BTC/USDT:USDT") == INST
    args = subscription_args(["BTC/USDT", INST])
    assert args == [{"channel": channel, "instId": INST} for channel in CHANNELS]
    with pytest.raises(ValueError):
        normalize_inst_id("BTC-USDT")


def test_parse_books_and_taker_trades_fail_closed():
    bbo = _events(_book("bbo-tbt", T0))[0]
    assert bbo["bids"][0] == [100.0, 10.0, 2]
    assert bbo["asks"][0] == [100.1, 11.0, 3]
    books = _events(_book("books5", T0))[0]
    assert len(books["bids"]) == len(books["asks"]) == 5
    trade = _events(_trade(T0, side="sell", count=3))[0]
    assert trade["taker_side"] == "sell"
    assert trade["match_count"] == 3

    crossed = _book("bbo-tbt", T0, bid=101.0, ask=100.0)
    with pytest.raises(ValueError, match="crossed"):
        parse_public_message(crossed, allowed_inst_ids={INST})
    wrong = _trade(T0, inst_id="ETH-USDT-SWAP")
    with pytest.raises(ValueError, match="allowlist"):
        parse_public_message(wrong, allowed_inst_ids={INST})


def test_control_messages_and_subscription_errors():
    subscribed = parse_public_message(_ack("books5"), allowed_inst_ids={INST})
    assert subscribed == {"kind": "subscribed", "subscription": f"{INST}:books5"}
    assert parse_public_message("pong") == {"kind": "pong"}
    with pytest.raises(OkxSubscriptionError, match="60012"):
        parse_public_message({"event": "error", "code": "60012", "msg": "bad"})


def test_five_second_bucket_combines_bbo_books_and_taker_flow():
    aggregator = ExecutionBucketAggregator(bucket_ms=5_000)
    flushed = []
    for payload in (
        _book("bbo-tbt", T0 + 100, bid=100.0, ask=100.1, seq_id=1),
        _book("bbo-tbt", T0 + 200, bid=100.0, ask=100.2, seq_id=2),
        _book("books5", T0 + 300, seq_id=3),
        _trade(T0 + 400, side="buy", trade_id="10", price=100.1, size=2, count=2),
        _trade(T0 + 500, side="sell", trade_id="11", price=100.0, size=3),
    ):
        for event in _events(payload):
            flushed.extend(aggregator.add(event))
    assert flushed == []
    for event in _events(_book("bbo-tbt", T0 + 10_100, seq_id=9)):
        flushed.extend(aggregator.add(event))
    assert len(flushed) == 1
    row = flushed[0]
    assert row["kind"] == BUCKET_KIND
    assert row["raw_updates"] == 5
    assert row["bbo"]["updates"] == 2
    assert row["bbo"]["spread_bps_max"] > row["bbo"]["spread_bps_min"]
    assert len(row["books5"]["bids"]) == 5
    assert row["trades"]["buy_contracts"] == 2.0
    assert row["trades"]["sell_contracts"] == 3.0
    assert row["trades"]["buy_matches"] == 2


def test_watch_persists_bucket_health_provenance_and_process_gap(tmp_path):
    events = [("connect", "connected")]
    events.extend(("message", _ack(channel)) for channel in CHANNELS)
    events.extend([
        ("message", _book("bbo-tbt", T0 + 100)),
        ("message", _book("books5", T0 + 200)),
        ("message", _trade(T0 + 300)),
    ])
    state = run_watch_from_events(events, root=tmp_path, inst_ids=[INST])
    assert state.raw_events_total == 3
    assert state.persisted_buckets == 1
    day = datetime.fromtimestamp(T0 / 1000, timezone.utc).strftime("%Y%m%d")
    path = stream_dir(tmp_path) / INST / f"micro_{day}.jsonl"
    audit = audit_microstructure_jsonl(path, expected_inst_id=INST)
    assert audit["row_count"] == 1
    health = json.loads(
        (stream_dir(tmp_path) / "_stream" / "health.json").read_text(encoding="utf-8")
    )
    assert health["subscriptions_ready"] is True
    assert health["persisted_buckets"] == 1
    provenance = json.loads(
        (stream_dir(tmp_path) / "_stream" / "provenance.json").read_text(encoding="utf-8")
    )
    assert provenance["trade_side_semantics"] == "taker_side"
    assert "不是完整tick tape" in provenance["note"]

    recovered = bootstrap_state(tmp_path, inst_ids=[INST], bucket_ms=5_000)
    assert recovered.open_blind_reason == "process_gap"
    assert recovered.last_persisted[INST] == T0


def test_watch_deduplicates_trade_ids_within_process(tmp_path):
    state = run_watch_from_events(
        [
            ("connect", "connected"),
            ("message", _trade(T0 + 100, trade_id="77")),
            ("message", _trade(T0 + 200, trade_id="77")),
        ],
        root=tmp_path,
        inst_ids=[INST],
    )
    assert state.raw_events_total == 1
    assert state.raw_events_by_channel["trades"] == 1


def test_health_audit_detects_subscription_silence_and_open_blind(tmp_path):
    events = [("connect", "connected")]
    events.extend(("message", _ack(channel)) for channel in CHANNELS)
    events.extend([
        ("message", _book("bbo-tbt", T0 + 100)),
        ("message", _book("books5", T0 + 200)),
        ("message", _trade(T0 + 300)),
    ])
    run_watch_from_events(events, root=tmp_path, inst_ids=[INST])
    fresh = audit_okx_microstructure(tmp_path, now=NOW + timedelta(seconds=1))
    assert fresh["passed"] is True
    silent = audit_okx_microstructure(
        tmp_path,
        now=NOW + timedelta(minutes=10),
        stale_after_s=3600,
        channel_silent_after_s=60,
    )
    assert silent["reason"] == "channel_silent"

    run_watch_from_events(
        [("connect", "connected"), ("disconnect", "ws_closed")],
        root=tmp_path / "blind",
        inst_ids=[INST],
    )
    blind = audit_okx_microstructure(
        tmp_path / "blind",
        now=datetime.now(timezone.utc) + timedelta(minutes=10),
        stale_after_s=3600,
        blind_open_after_s=60,
    )
    assert blind["reason"] == "blind_window_open"


def test_stream_names_are_a_closed_shape_and_default_paths_are_unchanged(tmp_path):
    """流名是闭集：默认流路径/锁名一个字节不变（服务器上正在跑的 BTC/ETH 采集器依赖它），
    宇宙流拿独立目录与独立锁；任何能逃出 okx 数据根的名字都被拒。"""
    assert normalize_stream_name(None) == DEFAULT_STREAM_NAME
    assert normalize_stream_name(" microstructure_ws_universe ") == UNIVERSE_STREAM_NAME
    assert stream_dir(tmp_path) == tmp_path / "crypto_perp" / "okx" / "microstructure_ws"
    assert stream_dir(tmp_path, UNIVERSE_STREAM_NAME) == (
        tmp_path / "crypto_perp" / "okx" / "microstructure_ws_universe"
    )
    assert watch_lock_name() == "okx_micro_watch.lock"
    assert watch_lock_name(UNIVERSE_STREAM_NAME) == "okx_micro_watch.microstructure_ws_universe.lock"
    for bad in ("", "../etc", "microstructure_ws/../x", "MICROSTRUCTURE_WS", "liquidations_ws",
                "microstructure_ws_", "microstructure_ws_" + "a" * 25):
        with pytest.raises(ValueError, match="stream"):
            normalize_stream_name(bad)


def test_universe_stream_is_physically_isolated_from_the_execution_evidence_stream(tmp_path):
    """29 币宇宙流写自己的目录、health、盲窗账本；BTC/ETH 90 日证据流的目录不得被创建，
    它的 audit 必须仍报 missing_health —— 否则一次山寨断流就能把执行证据的某天判成不完整。"""
    alt = "SOL-USDT-SWAP"
    events = [("connect", "connected")]
    events.extend(("message", _ack(channel, alt)) for channel in CHANNELS)
    events.extend([
        ("message", _book("bbo-tbt", T0 + 100, inst_id=alt)),
        ("message", _book("books5", T0 + 200, inst_id=alt)),
        ("message", _trade(T0 + 300, inst_id=alt)),
        ("disconnect", "ws_closed"),
        ("connect", "reconnected"),
    ])
    state = run_watch_from_events(
        events, root=tmp_path, inst_ids=[alt], bucket_ms=60_000, stream=UNIVERSE_STREAM_NAME
    )
    assert state.stream == UNIVERSE_STREAM_NAME
    universe = stream_dir(tmp_path, UNIVERSE_STREAM_NAME)
    assert (universe / alt).is_dir()
    assert (universe / "_stream" / "health.json").is_file()
    assert (universe / "_stream" / "blind_windows.jsonl").is_file()
    assert not stream_dir(tmp_path).exists(), "宇宙流不得在默认流目录留下任何东西"

    health = json.loads((universe / "_stream" / "health.json").read_text(encoding="utf-8"))
    assert health["stream"] == UNIVERSE_STREAM_NAME
    assert health["sampling_interval_ms"] == 60_000
    provenance = json.loads((universe / "_stream" / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["stream"] == UNIVERSE_STREAM_NAME
    assert provenance["inst_ids"] == [alt]

    day = datetime.fromtimestamp(T0 / 1000, timezone.utc).strftime("%Y%m%d")
    audit = audit_microstructure_jsonl(universe / alt / f"micro_{day}.jsonl", expected_inst_id=alt)
    assert audit["sampling_interval_ms"] == 60_000

    default_audit = audit_okx_microstructure(tmp_path, now=NOW + timedelta(seconds=1))
    assert default_audit["reason"] == "missing_health"
    assert default_audit["stream"] == DEFAULT_STREAM_NAME
    universe_audit = audit_okx_microstructure(
        tmp_path, now=NOW + timedelta(seconds=1), stream=UNIVERSE_STREAM_NAME
    )
    assert universe_audit["stream"] == UNIVERSE_STREAM_NAME
    assert universe_audit["reason"] in {"ok", "subscriptions_incomplete"}

    recovered = bootstrap_state(
        tmp_path, inst_ids=[alt], bucket_ms=60_000, stream=UNIVERSE_STREAM_NAME
    )
    assert recovered.stream == UNIVERSE_STREAM_NAME
    assert recovered.last_persisted[alt] == T0 // 60_000 * 60_000
    assert bootstrap_state(tmp_path, inst_ids=[alt], bucket_ms=60_000).last_persisted == {}


def test_audit_refuses_a_health_file_written_by_another_stream(tmp_path):
    """把宇宙流的 health 复制到默认流目录：默认流 audit 不得据此报绿。"""
    events = [("connect", "connected")]
    events.extend(("message", _ack(channel)) for channel in CHANNELS)
    events.extend([
        ("message", _book("bbo-tbt", T0 + 100)),
        ("message", _book("books5", T0 + 200)),
        ("message", _trade(T0 + 300)),
    ])
    run_watch_from_events(events, root=tmp_path, inst_ids=[INST], stream=UNIVERSE_STREAM_NAME)
    source = stream_dir(tmp_path, UNIVERSE_STREAM_NAME) / "_stream" / "health.json"
    target = stream_dir(tmp_path) / "_stream" / "health.json"
    target.parent.mkdir(parents=True)
    target.write_bytes(source.read_bytes())
    report = audit_okx_microstructure(tmp_path, now=NOW + timedelta(seconds=1))
    assert report["passed"] is False
    assert report["reason"] == "stream_mismatch"


def test_slim_cli_routes_stream_to_audit_and_watch_lock(tmp_path, capsys):
    from quantbox.cli_okx_micro import main

    events = [("connect", "connected")]
    events.extend(("message", _ack(channel)) for channel in CHANNELS)
    events.extend([
        ("message", _book("bbo-tbt", T0 + 100)),
        ("message", _book("books5", T0 + 200)),
        ("message", _trade(T0 + 300)),
    ])
    run_watch_from_events(events, root=tmp_path, inst_ids=[INST], stream=UNIVERSE_STREAM_NAME)
    assert main(["okx-micro-audit", "--stream", UNIVERSE_STREAM_NAME], root=tmp_path) == 0
    assert json.loads(capsys.readouterr().out)["stream"] == UNIVERSE_STREAM_NAME
    assert main(["okx-micro-audit"], root=tmp_path) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "missing_health"
    with pytest.raises(SystemExit):
        main(["okx-micro-audit", "--stream", "../escape"], root=tmp_path)
    capsys.readouterr()


def test_daily_audit_rejects_duplicate_or_cross_day_bucket(tmp_path):
    run_watch_from_events(
        [("message", _trade(T0 + 100))], root=tmp_path, inst_ids=[INST]
    )
    day = datetime.fromtimestamp(T0 / 1000, timezone.utc).strftime("%Y%m%d")
    path = stream_dir(tmp_path) / INST / f"micro_{day}.jsonl"
    original = path.read_text(encoding="utf-8")
    path.write_text(original + original, encoding="utf-8")
    with pytest.raises(ValueError, match="重复/逆序"):
        audit_microstructure_jsonl(path)


def test_async_watch_sends_public_subscriptions_and_flushes(tmp_path):
    class MsgType:
        name = "TEXT"

    class Msg:
        type = MsgType()

        def __init__(self, data):
            self.data = json.dumps(data)

    class Ws:
        def __init__(self):
            self.sent = []
            self.messages = [
                *(Msg(_ack(channel)) for channel in CHANNELS),
                Msg(_book("bbo-tbt", T0 + 100)),
                Msg(_book("books5", T0 + 200)),
                Msg(_trade(T0 + 300)),
            ]
            self.closed = False

        async def send_str(self, text):
            self.sent.append(text)

        async def receive(self):
            return self.messages.pop(0)

        async def close(self):
            self.closed = True

    class Session:
        def __init__(self):
            self.closed = False

        async def close(self):
            self.closed = True

    ws = Ws()
    session = Session()

    async def connect(url):
        assert url.startswith("wss://")
        return session, ws

    result = run_okx_microstructure_watch(
        inst_ids=[INST],
        root=tmp_path,
        max_events=3,
        connect_factory=connect,
        install_signals=False,
    )
    assert result["raw_events_total"] == 3
    assert result["ready"] is True
    assert result["run_raw_events_by_channel"] == {
        "bbo-tbt": 1,
        "books5": 1,
        "trades": 1,
    }
    assert result["run_missing_subscriptions"] == []
    assert result["persisted_buckets"] == 1
    request = json.loads(ws.sent[0])
    assert request["op"] == "subscribe"
    assert request["id"].isalnum()
    assert request["args"] == subscription_args([INST])
    assert ws.closed is True and session.closed is True


def test_default_connect_factory_closes_session_when_handshake_fails(monkeypatch):
    import asyncio
    import sys
    import types

    from quantbox.data.okx_microstructure import _default_connect_factory

    sessions = []

    class Timeout:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class Session:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.closed = False
            sessions.append(self)

        async def ws_connect(self, *args, **kwargs):
            raise OSError("synthetic handshake failure")

        async def close(self):
            self.closed = True

    fake_aiohttp = types.SimpleNamespace(ClientTimeout=Timeout, ClientSession=Session)
    monkeypatch.setitem(sys.modules, "aiohttp", fake_aiohttp)
    connect = _default_connect_factory("wss://example.test")
    with pytest.raises(OSError, match="synthetic"):
        asyncio.run(connect("wss://example.test"))
    assert len(sessions) == 1 and sessions[0].closed is True


def test_collector_import_does_not_load_dataframe_or_exchange_stacks():
    script = """
import sys
import quantbox.data.okx_microstructure
assert 'DataStore' in __import__('quantbox.data', fromlist=['']).__all__
heavy = sorted(
    name for name in sys.modules
    if name == 'pandas' or name.startswith('pandas.')
    or name == 'ccxt' or name.startswith('ccxt.')
)
assert not heavy, heavy
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_main_cli_uses_slim_okx_audit_fast_path():
    env = os.environ.copy()
    env["PYTHONPROFILEIMPORTTIME"] = "1"
    result = subprocess.run(
        [sys.executable, "-m", "quantbox.cli", "perp-data", "okx-micro-audit"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
    )
    assert result.returncode in {0, 2}, result.stderr
    heavy = [line for line in result.stderr.splitlines() if "pandas" in line or "ccxt" in line]
    assert heavy == []


def test_process_lock_import_does_not_load_live_trading_stack():
    probe = """
import sys
import quantbox.live.process_lock
heavy = sorted(
    name for name in sys.modules
    if name == 'pandas' or name.startswith('pandas.')
    or name == 'ccxt' or name.startswith('ccxt.')
)
assert not heavy, heavy
"""
    result = subprocess.run(
        [sys.executable, "-c", probe],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_slim_okx_audit_reports_ready_state(tmp_path, capsys):
    from quantbox.cli_okx_micro import main

    events = [("connect", "connected")]
    events.extend(("message", _ack(channel)) for channel in CHANNELS)
    events.extend([
        ("message", _book("bbo-tbt", T0 + 100)),
        ("message", _book("books5", T0 + 200)),
        ("message", _trade(T0 + 300)),
    ])
    run_watch_from_events(events, root=tmp_path, inst_ids=[INST])

    assert main(["okx-micro-audit"], root=tmp_path) == 0
    assert json.loads(capsys.readouterr().out)["reason"] == "ok"


# --- 2026-09-28: data-silence watchdog, honest blind windows, capped backoff -------------

_REAL_SLEEP = asyncio.sleep


def _ws_frame(kind: str, data=None, extra=None):
    return types.SimpleNamespace(type=types.SimpleNamespace(name=kind), data=data, extra=extra)


def _text_frame(payload: dict):
    return _ws_frame("TEXT", json.dumps(payload))


def _full_feed(ts_ms: int, *, trade_id: str) -> list:
    return [
        *(_text_frame(_ack(channel)) for channel in CHANNELS),
        _text_frame(_book("bbo-tbt", ts_ms + 100)),
        _text_frame(_book("books5", ts_ms + 200)),
        _text_frame(_trade(ts_ms + 300, trade_id=trade_id)),
    ]


class _ScriptedWs:
    """Plays its frames, then stays open and silent (the 09-04 / 09-05 failure shape)."""

    def __init__(self, frames, *, close_code=None):
        self.frames = list(frames)
        self.sent = []
        self.closed = False
        self.close_code = close_code

    async def send_str(self, text):
        self.sent.append(text)

    async def receive(self):
        if self.frames:
            return self.frames.pop(0)
        await _REAL_SLEEP(3600)

    async def close(self):
        self.closed = True

    def exception(self):
        return None


class _FakeSession:
    def __init__(self):
        self.closed = False

    async def close(self):
        self.closed = True


def _blind_rows(root) -> list[dict]:
    path = stream_dir(root) / "_stream" / "blind_windows.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_async_watch_reconnects_on_data_silence_and_books_the_whole_stall(tmp_path):
    """Open socket + fresh heartbeats + no data must not look healthy: reconnect, and
    start the blind window at the last data frame so the stall is visible in the ledger."""
    first = _ScriptedWs(_full_feed(T0, trade_id="501"))
    second = _ScriptedWs(_full_feed(T0 + 5_000, trade_id="502"))
    sockets = [first, second]
    calls = []

    async def connect(url):
        calls.append(url)
        return _FakeSession(), sockets.pop(0)

    result = run_okx_microstructure_watch(
        inst_ids=[INST],
        root=tmp_path,
        max_events=6,
        max_seconds=20,
        connect_factory=connect,
        install_signals=False,
        data_silence_reconnect_s=0.3,
    )
    assert len(calls) == 2
    assert first.closed and second.closed
    assert result["raw_events_total"] == 6
    assert result["ready"] is True
    assert result["last_error"] is None, "a fully re-acked connection clears the silence error"
    rows = _blind_rows(tmp_path)
    assert [row["reason"] for row in rows] == ["data_silence"]
    started = datetime.fromisoformat(rows[0]["started_at"])
    ended = datetime.fromisoformat(rows[0]["ended_at"])
    assert 0.25 <= (ended - started).total_seconds() < 10
    assert "threshold 0.3s" in rows[0]["detail"]


def test_async_watch_backoff_is_capped_and_only_reset_by_data(tmp_path, monkeypatch):
    slept = []

    async def fake_sleep(delay, *args, **kwargs):
        slept.append(delay)
        await _REAL_SLEEP(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    attempts = {"n": 0}
    good = _ScriptedWs(_full_feed(T0, trade_id="601"))

    async def connect(url):
        attempts["n"] += 1
        if attempts["n"] <= 7:
            raise OSError("synthetic handshake failure")
        return _FakeSession(), good

    result = run_okx_microstructure_watch(
        inst_ids=[INST],
        root=tmp_path,
        max_events=3,
        max_seconds=20,
        connect_factory=connect,
        install_signals=False,
    )
    assert slept[:7] == [1.0, 2.0, 4.0, 8.0, 10.0, 10.0, 10.0]
    assert result["raw_events_total"] == 3
    rows = _blind_rows(tmp_path)
    assert len(rows) == 1 and rows[0]["reason"].startswith("OSError: synthetic")


def test_close_frame_detail_is_kept_and_a_short_lived_close_backs_off(tmp_path, monkeypatch):
    slept = []

    async def fake_sleep(delay, *args, **kwargs):
        slept.append(delay)
        await _REAL_SLEEP(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    first = _ScriptedWs(
        [*_full_feed(T0, trade_id="701"), _ws_frame("CLOSE", 1006, "abnormal closure")],
        close_code=1006,
    )
    second = _ScriptedWs(_full_feed(T0 + 5_000, trade_id="702"))
    sockets = [first, second]

    async def connect(url):
        return _FakeSession(), sockets.pop(0)

    run_okx_microstructure_watch(
        inst_ids=[INST],
        root=tmp_path,
        max_events=6,
        max_seconds=20,
        connect_factory=connect,
        install_signals=False,
    )
    rows = _blind_rows(tmp_path)
    assert [row["reason"] for row in rows] == ["ws_close"]
    assert "close_code=1006" in rows[0]["detail"]
    assert "abnormal closure" in rows[0]["detail"]
    assert slept == [1.0], "a peer close < 5 s after connect backs off instead of looping"


def test_bootstrap_books_a_process_gap_even_when_prior_health_is_unreadable(tmp_path):
    health = stream_dir(tmp_path) / "_stream" / "health.json"
    health.parent.mkdir(parents=True)
    health.write_text("{not json", encoding="utf-8")
    state = bootstrap_state(tmp_path, inst_ids=[INST], bucket_ms=5_000)
    assert state.open_blind_reason == "process_gap"
    assert state.open_blind_since == datetime.fromtimestamp(
        health.stat().st_mtime, timezone.utc
    ).isoformat()
    assert "unreadable" in state.open_blind_detail
