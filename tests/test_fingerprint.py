"""数据指纹(P0-G 可复现性护栏)测试: 确定性、对数据变化敏感。确定性无联网。"""
import pandas as pd

from quantbox.research.harness import _dir_fingerprint, data_fingerprint


def _mk(folder, name, n):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"close": range(n)}).to_parquet(folder / name)


def test_fingerprint_deterministic(tmp_path):
    _mk(tmp_path, "600000_1d.parquet", 100)
    _mk(tmp_path, "600001_1d.parquet", 200)
    a = _dir_fingerprint(tmp_path, "*_1d.parquet")
    b = _dir_fingerprint(tmp_path, "*_1d.parquet")
    assert a == b
    assert a["n_files"] == 2 and a["total_bytes"] > 0


def test_fingerprint_changes_on_depth(tmp_path):
    _mk(tmp_path, "600000_1d.parquet", 100)
    before = _dir_fingerprint(tmp_path, "*_1d.parquet")["data_hash"]
    # 模拟深数据重下载: 同名文件变大(更多 bar)
    _mk(tmp_path, "600000_1d.parquet", 5000)
    after = _dir_fingerprint(tmp_path, "*_1d.parquet")["data_hash"]
    assert before != after, "深度变化必须改变指纹(否则护栏失效)"


def test_fingerprint_changes_on_new_symbol(tmp_path):
    _mk(tmp_path, "600000_1d.parquet", 100)
    h1 = _dir_fingerprint(tmp_path, "*_1d.parquet")["data_hash"]
    _mk(tmp_path, "600001_1d.parquet", 100)
    h2 = _dir_fingerprint(tmp_path, "*_1d.parquet")["data_hash"]
    assert h1 != h2


def test_fingerprint_changes_when_content_changes_but_size_is_same(tmp_path):
    folder = tmp_path / "ashare"
    folder.mkdir()
    path = folder / "600000_1d.parquet"
    path.write_bytes(b"A" * 4096)
    before = _dir_fingerprint(folder, "*_1d.parquet")["data_hash"]
    path.write_bytes(b"B" * 4096)  # 文件大小完全相同，只有内容变化
    after = _dir_fingerprint(folder, "*_1d.parquet")["data_hash"]
    assert before != after, "同尺寸内容变化也必须使指纹失效"


def test_empty_dir_stable(tmp_path):
    fp = _dir_fingerprint(tmp_path / "nope", "*_1d.parquet")
    assert fp["n_files"] == 0 and fp["data_hash"]


def test_data_fingerprint_market_routing(tmp_path):
    _mk(tmp_path / "ashare", "600000_1d.parquet", 100)
    _mk(tmp_path / "crypto", "BTC_USDT_4h.parquet", 100)
    a = data_fingerprint("screener", {}, root=tmp_path)
    c = data_fingerprint("crypto_strategy", {"timeframe": "4h"}, root=tmp_path)
    assert a["market"] == "ashare" and a["timeframe"] == "1d" and a["n_files"] == 1
    assert c["market"] == "crypto" and c["timeframe"] == "4h" and c["n_files"] == 1
    assert a["data_hash"] != c["data_hash"]


def test_data_fingerprint_tracks_event_weights(tmp_path):
    _mk(tmp_path / "ashare", "600000_1d.parquet", 100)
    a = data_fingerprint("screener", {"event_weights": {"forecast_up": 1.0}}, root=tmp_path)
    b = data_fingerprint("screener", {"event_weights": {"forecast_up": 2.0}}, root=tmp_path)
    assert a["data_hash"] == b["data_hash"]
    assert a["event_weights_hash"] != b["event_weights_hash"]


def test_data_fingerprint_covers_all_ashare_inputs(tmp_path):
    _mk(tmp_path / "ashare", "600000_1d.parquet", 100)
    _mk(tmp_path / "pit", "spot_20260101.parquet", 3)
    _mk(tmp_path, "_events_hist_15m_20260101.parquet", 4)
    _mk(tmp_path, "fundamentals.parquet", 5)
    _mk(tmp_path, "industry_map.parquet", 6)
    idx = pd.Series([100.0, 101.0], index=pd.to_datetime(["2026-01-01", "2026-01-02"]))
    first = data_fingerprint("screener", {"months": 12}, root=tmp_path, index_data=idx)
    assert set(first["components"]) == {"prices", "events", "fundamentals", "industry", "pit", "index"}
    # 基本面同路径内容变化必须推动组合 data_hash 变化。
    _mk(tmp_path, "fundamentals.parquet", 50)
    second = data_fingerprint("screener", {"months": 12}, root=tmp_path, index_data=idx)
    assert first["data_hash"] != second["data_hash"]
