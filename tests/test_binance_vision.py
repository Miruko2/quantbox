"""binance_vision：校验/解析/分页/续传/映射闭集。不碰网络。"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile

import pandas as pd
import pytest

from quantbox.data.binance_vision import (
    BINANCE_SYMBOL_MAP,
    DELISTED_BINANCE_SYMBOL_MAP,
    FUNDING_COLUMNS,
    KLINE_COLUMNS,
    METRICS_COLUMNS,
    audit_vision_metrics,
    binance_dir,
    import_vision_dataset,
    list_vision_keys,
    metrics_time_quality,
    parse_funding_csv,
    parse_kline_csv,
    parse_metrics_csv,
    verify_checksum,
)


def _zip_bytes(csv_text: str, name: str = "data.csv") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr(name, csv_text)
    return buffer.getvalue()


def _kline_line(ts_ms: int, price: float = 100.0) -> str:
    return (
        f"{ts_ms},{price},{price + 1},{price - 1},{price},12.5,"
        f"{ts_ms + 3_599_999},1250.0,42,6.25,625.0,0"
    )


def test_verify_checksum_accepts_official_format_and_rejects_mismatch():
    payload = b"hello-binance"
    good = hashlib.sha256(payload).hexdigest()
    assert verify_checksum(payload, f"{good}  BTCUSDT-1h-2024-01.zip", "x") == good
    with pytest.raises(ValueError):
        verify_checksum(payload, f"{'0' * 64}  f.zip", "f.zip")
    with pytest.raises(ValueError):
        verify_checksum(payload, "not-a-checksum-line", "f.zip")


def test_parse_kline_csv_handles_header_ms_and_us_timestamps():
    ts_ms = int(pd.Timestamp("2024-01-01", tz="UTC").value // 1_000_000)
    no_header = parse_kline_csv(_kline_line(ts_ms))
    assert list(no_header.columns) == KLINE_COLUMNS
    assert no_header.index[0] == pd.Timestamp("2024-01-01")
    with_header = parse_kline_csv(
        "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n"
        + _kline_line(ts_ms)
    )
    assert len(with_header) == 1
    micro = parse_kline_csv(_kline_line(ts_ms).replace(str(ts_ms), str(ts_ms * 1000), 1))
    assert micro.index[0] == pd.Timestamp("2024-01-01")
    with pytest.raises(ValueError):
        parse_kline_csv(_kline_line(ts_ms).replace(str(ts_ms), "12345", 1))  # 未知位数


def test_parse_metrics_csv_requires_columns_and_dedupes():
    text = (
        "create_time,symbol,sum_open_interest,sum_open_interest_value,"
        "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
        "count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        "2023-01-21 00:00:00,BTCUSDT,98666.163,2236289208.19,0.766,1.136,0.833,0.925\n"
        "2023-01-21 00:00:00,BTCUSDT,98700.0,2236289300.0,0.77,1.14,0.83,0.93\n"
    )
    frame = parse_metrics_csv(text)
    assert len(frame) == 1  # 同刻后见者胜
    assert frame.iloc[0]["sum_open_interest"] == 98700.0
    with pytest.raises(ValueError):
        parse_metrics_csv("create_time,symbol\n2023-01-21,BTCUSDT\n")


def test_parse_metrics_csv_keeps_nan_as_missing_observation():
    """早期归档的比率列有空值=缺观测（官方如实），保留 NaN 不拒文件；±inf 才拒。"""
    header = (
        "create_time,symbol,sum_open_interest,sum_open_interest_value,"
        "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
        "count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
    )
    frame = parse_metrics_csv(header + "2020-09-27 00:00:00,BTCUSDT,39080.2,4.5e8,,,0.83,\n")
    assert len(frame) == 1
    assert pd.isna(frame.iloc[0]["sum_toptrader_long_short_ratio"])
    assert frame.iloc[0]["sum_open_interest"] == 39080.2
    with pytest.raises(ValueError):
        parse_metrics_csv(header + "2020-09-27 00:00:00,BTCUSDT,inf,4.5e8,1,1,1,1\n")


def test_metrics_keeps_capture_delay_but_rejects_wrong_minute_grid():
    header = (
        "create_time,symbol,sum_open_interest,sum_open_interest_value,"
        "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
        "count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
    )
    delayed = parse_metrics_csv(
        header
        + "2024-05-01 00:00:00,AAVEUSDT,1,2,3,4,5,6\n"
        + "2024-05-01 00:00:01,AAVEUSDT,2,3,4,5,6,7\n"
    )
    quality = metrics_time_quality(delayed)
    assert quality["minute_grid_ok"]
    assert quality["n_delayed_rows"] == 1
    assert quality["max_capture_delay_seconds"] == 1.0
    assert quality["n_bucket_collision_rows"] == 2
    assert quality["n_bucket_collisions"] == 1

    with pytest.raises(ValueError, match="偏离 5 分钟网格"):
        parse_metrics_csv(header + "2024-05-01 00:01:00,AAVEUSDT,1,2,3,4,5,6\n")


def test_parse_funding_csv_matches_measured_archive_format():
    ts0 = int(pd.Timestamp("2020-01-01", tz="UTC").value // 1_000_000)
    text = (
        "calc_time,funding_interval_hours,last_funding_rate\n"
        f"{ts0},8,-0.00012359\n"
        f"{ts0 + 28_800_000},4,0.0001\n"
    )
    frame = parse_funding_csv(text)
    assert list(frame.columns) == FUNDING_COLUMNS
    assert len(frame) == 2 and frame.index[0] == pd.Timestamp("2020-01-01")
    assert frame.iloc[1]["funding_interval_hours"] == 4.0
    with pytest.raises(ValueError):
        parse_funding_csv(f"{ts0},0,-0.0001\n")  # interval<=0
    with pytest.raises(ValueError):
        parse_funding_csv(f"{ts0},8,NaN\n")


def test_import_vision_dataset_verifies_skips_imported_and_writes_provenance(tmp_path):
    ts_ms = int(pd.Timestamp("2024-01-01", tz="UTC").value // 1_000_000)
    zip_a = _zip_bytes(_kline_line(ts_ms))
    zip_b = _zip_bytes(_kline_line(ts_ms + 3_600_000, 200.0))
    prefix = "data/futures/um/monthly/klines/BTCUSDT/1h/"
    store = {
        prefix + "BTCUSDT-1h-2024-01.zip": zip_a,
        prefix + "BTCUSDT-1h-2024-02.zip": zip_b,
    }
    fetches = []

    def fake_get(url: str) -> bytes:
        fetches.append(url)
        if "s3-ap-northeast-1" in url:
            keys = "".join(
                f"<Contents><Key>{k}</Key></Contents>" for k in sorted(store)
            )
            return (
                "<ListBucketResult xmlns='http://s3.amazonaws.com/doc/2006-03-01/'>"
                f"{keys}<IsTruncated>false</IsTruncated></ListBucketResult>"
            ).encode()
        for key, payload in store.items():
            if url.endswith(key + ".CHECKSUM"):
                sha = hashlib.sha256(payload).hexdigest()
                return f"{sha}  {key.rsplit('/', 1)[-1]}".encode()
            if url.endswith(key):
                return payload
        raise AssertionError(f"unexpected url {url}")

    result = import_vision_dataset("BTC", "klines_1h", root=tmp_path, http_get=fake_get, max_workers=2)
    assert result["ready"] and result["files_new"] == 2 and result["rows"] == 2
    folder = binance_dir(tmp_path, "BTCUSDT")
    provenance = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["trust_mode"] == "binance_vision_archive"
    assert len(provenance["imported_files"]["klines_1h"]) == 2
    assert provenance["price_scale"] == 1

    # 第二次导入：已导入文件不再下载 zip（只有 listing 请求）
    fetches.clear()
    result2 = import_vision_dataset("BTC", "klines_1h", root=tmp_path, http_get=fake_get, max_workers=2)
    assert result2["files_new"] == 0 and result2["rows"] == 2
    assert all("s3-ap-northeast-1" in url for url in fetches)


def test_import_vision_dataset_checkpoints_each_batch_and_resumes(tmp_path):
    ts_ms = int(pd.Timestamp("2024-01-01", tz="UTC").value // 1_000_000)
    prefix = "data/futures/um/monthly/klines/BTCUSDT/1h/"
    store = {
        prefix + f"BTCUSDT-1h-2024-0{month}.zip": _zip_bytes(
            _kline_line(ts_ms + (month - 1) * 3_600_000, 100.0 + month)
        )
        for month in range(1, 4)
    }

    def fake_get(url: str) -> bytes:
        if "s3-ap-northeast-1" in url:
            keys = "".join(f"<Contents><Key>{key}</Key></Contents>" for key in store)
            return (
                "<ListBucketResult xmlns='http://s3.amazonaws.com/doc/2006-03-01/'>"
                f"{keys}<IsTruncated>false</IsTruncated></ListBucketResult>"
            ).encode()
        for key, payload in store.items():
            if url.endswith(key + ".CHECKSUM"):
                return f"{hashlib.sha256(payload).hexdigest()}  x.zip".encode()
            if url.endswith(key):
                return payload
        raise AssertionError(f"unexpected url {url}")

    progress = []

    def interrupt_after_first_batch(item: dict) -> None:
        progress.append(item)
        raise RuntimeError("simulated process interruption")

    with pytest.raises(RuntimeError, match="simulated process interruption"):
        import_vision_dataset(
            "BTC",
            "klines_1h",
            root=tmp_path,
            http_get=fake_get,
            batch_files=1,
            progress=interrupt_after_first_batch,
        )

    folder = binance_dir(tmp_path, "BTCUSDT")
    checkpoint = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    assert len(checkpoint["imported_files"]["klines_1h"]) == 1
    assert len(pd.read_parquet(folder / "ohlcv_1h.parquet")) == 1
    assert progress[0]["files_remaining"] == 2

    resumed = import_vision_dataset(
        "BTC",
        "klines_1h",
        root=tmp_path,
        http_get=fake_get,
        batch_files=1,
    )
    assert resumed["ready"]
    assert resumed["files_new"] == 2
    assert resumed["batches_completed"] == 2
    assert resumed["files_remaining"] == 0
    assert resumed["rows"] == 3


def test_same_basename_across_datasets_does_not_skip(tmp_path):
    """klines 与 premium 的月包同名（实测）；清单必须按数据集分桶，否则后者被静默跳过。"""
    ts_ms = int(pd.Timestamp("2024-01-01", tz="UTC").value // 1_000_000)
    kline_key = "data/futures/um/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2024-01.zip"
    premium_key = "data/futures/um/monthly/premiumIndexKlines/BTCUSDT/1h/BTCUSDT-1h-2024-01.zip"
    kline_zip = _zip_bytes(_kline_line(ts_ms, 100.0))
    premium_zip = _zip_bytes(_kline_line(ts_ms, 0.0002))

    def fake_get(url: str) -> bytes:
        if "s3-ap-northeast-1" in url:
            key = kline_key if "monthly/klines" in url else premium_key
            return (
                "<ListBucketResult xmlns='http://s3.amazonaws.com/doc/2006-03-01/'>"
                f"<Contents><Key>{key}</Key></Contents>"
                "<IsTruncated>false</IsTruncated></ListBucketResult>"
            ).encode()
        payload = kline_zip if "monthly/klines" in url else premium_zip
        if url.endswith(".CHECKSUM"):
            return f"{hashlib.sha256(payload).hexdigest()}  x.zip".encode()
        return payload

    first = import_vision_dataset("BTC", "klines_1h", root=tmp_path, http_get=fake_get)
    second = import_vision_dataset("BTC", "premium_1h", root=tmp_path, http_get=fake_get)
    assert first["ready"] and first["rows"] == 1
    assert second["ready"] and second["files_new"] == 1 and second["rows"] == 1
    provenance = json.loads(
        (binance_dir(tmp_path, "BTCUSDT") / "provenance.json").read_text(encoding="utf-8")
    )
    assert set(provenance["imported_files"]) == {"klines_1h", "premium_1h"}


def test_same_timestamp_in_adjacent_archives_has_deterministic_later_winner(tmp_path):
    ts_ms = int(pd.Timestamp("2024-02-01", tz="UTC").value // 1_000_000)
    prefix = "data/futures/um/monthly/klines/BTCUSDT/1h/"
    older_key = prefix + "BTCUSDT-1h-2024-01.zip"
    newer_key = prefix + "BTCUSDT-1h-2024-02.zip"
    store = {
        older_key: _zip_bytes(_kline_line(ts_ms, 100.0)),
        newer_key: _zip_bytes(_kline_line(ts_ms, 200.0)),
    }

    def fake_get(url: str) -> bytes:
        if "s3-ap-northeast-1" in url:
            # listing 顺序也刻意反转；结果不能依赖 listing 或线程完成顺序。
            keys = "".join(
                f"<Contents><Key>{key}</Key></Contents>" for key in (newer_key, older_key)
            )
            return (
                "<ListBucketResult xmlns='http://s3.amazonaws.com/doc/2006-03-01/'>"
                f"{keys}<IsTruncated>false</IsTruncated></ListBucketResult>"
            ).encode()
        for key, payload in store.items():
            if url.endswith(key + ".CHECKSUM"):
                return f"{hashlib.sha256(payload).hexdigest()}  x.zip".encode()
            if url.endswith(key):
                return payload
        raise AssertionError(f"unexpected url {url}")

    result = import_vision_dataset(
        "BTC", "klines_1h", root=tmp_path, http_get=fake_get, max_workers=2,
    )
    assert result["ready"] and result["rows"] == 1
    frame = pd.read_parquet(binance_dir(tmp_path, "BTCUSDT") / "ohlcv_1h.parquet")
    assert frame.iloc[0]["open"] == 200.0


def test_audit_vision_metrics_checks_panel_and_provenance(tmp_path):
    index = pd.date_range("2026-08-20 23:50:00", periods=2, freq="5min")

    def write_symbol(ccy: str, *, last_offset_minutes: int = 0) -> None:
        mapping = BINANCE_SYMBOL_MAP[ccy]
        folder = binance_dir(tmp_path, mapping["symbol"])
        folder.mkdir(parents=True, exist_ok=True)
        symbol_index = index - pd.Timedelta(minutes=last_offset_minutes)
        frame = pd.DataFrame(
            [[1.0] * len(METRICS_COLUMNS), [2.0] * len(METRICS_COLUMNS)],
            index=symbol_index,
            columns=METRICS_COLUMNS,
        )
        frame.to_parquet(folder / "metrics_1d.parquet")
        summary = {
            "rows": len(frame),
            "first": str(frame.index[0]),
            "last": str(frame.index[-1]),
            "time_quality": metrics_time_quality(frame),
        }
        (folder / "provenance.json").write_text(json.dumps({
            "trust_mode": "binance_vision_archive",
            "symbol": mapping["symbol"],
            "price_scale": mapping["scale"],
            "imported_files": {"metrics_1d": {"day.zip": "a" * 64}},
            "datasets": {"metrics_1d": summary},
        }), encoding="utf-8")

    write_symbol("BTC")
    write_symbol("ETH")
    passed = audit_vision_metrics(root=tmp_path, ccys=("BTC", "ETH"))
    assert passed["passed"] and passed["ready"] == 2
    assert passed["archives_total"] == 2 and passed["rows_total"] == 4

    write_symbol("ETH", last_offset_minutes=5)
    failed = audit_vision_metrics(root=tmp_path, ccys=("BTC", "ETH"))
    assert failed["passed"] is False and failed["ready"] == 1
    eth = next(item for item in failed["items"] if item["ccy"] == "ETH")
    assert eth["checks"]["last_matches_panel"] is False


def test_import_vision_dataset_checksum_mismatch_fails_that_file(tmp_path):
    ts_ms = int(pd.Timestamp("2024-01-01", tz="UTC").value // 1_000_000)
    prefix = "data/futures/um/monthly/klines/BTCUSDT/1h/"
    key = prefix + "BTCUSDT-1h-2024-01.zip"
    payload = _zip_bytes(_kline_line(ts_ms))

    def fake_get(url: str) -> bytes:
        if "s3-ap-northeast-1" in url:
            return (
                "<ListBucketResult xmlns='http://s3.amazonaws.com/doc/2006-03-01/'>"
                f"<Contents><Key>{key}</Key></Contents>"
                "<IsTruncated>false</IsTruncated></ListBucketResult>"
            ).encode()
        if url.endswith(".CHECKSUM"):
            return f"{'0' * 64}  BTCUSDT-1h-2024-01.zip".encode()
        return payload

    result = import_vision_dataset("BTC", "klines_1h", root=tmp_path, http_get=fake_get)
    assert result["ready"] is False and result["files_failed"] == 1
    provenance_path = binance_dir(tmp_path, "BTCUSDT") / "provenance.json"
    assert not provenance_path.exists() or "BTCUSDT-1h-2024-01.zip" not in json.loads(
        provenance_path.read_text(encoding="utf-8")
    ).get("imported_files", {}).get("klines_1h", {})


def test_import_funding_dataset_records_intervals_and_scale(tmp_path):
    ts0 = int(pd.Timestamp("2020-01-01", tz="UTC").value // 1_000_000)
    csv = f"calc_time,funding_interval_hours,last_funding_rate\n{ts0},8,0.0001\n{ts0 + 14_400_000},4,0.0002\n"
    key = "data/futures/um/monthly/fundingRate/1000SHIBUSDT/1000SHIBUSDT-fundingRate-2020-01.zip"
    payload = _zip_bytes(csv)

    def fake_get(url: str) -> bytes:
        if "s3-ap-northeast-1" in url:
            return (
                "<ListBucketResult xmlns='http://s3.amazonaws.com/doc/2006-03-01/'>"
                f"<Contents><Key>{key}</Key></Contents>"
                "<IsTruncated>false</IsTruncated></ListBucketResult>"
            ).encode()
        if url.endswith(".CHECKSUM"):
            sha = hashlib.sha256(payload).hexdigest()
            return f"{sha}  x.zip".encode()
        return payload

    result = import_vision_dataset("SHIB", "funding", root=tmp_path, http_get=fake_get)
    assert result["ready"] and result["rows"] == 2
    provenance = json.loads(
        (binance_dir(tmp_path, "1000SHIBUSDT") / "provenance.json").read_text(encoding="utf-8")
    )
    assert provenance["price_scale"] == 1000
    assert provenance["datasets"]["funding"]["intervals_seen_hours"] == [4.0, 8.0]


def test_symbol_map_covers_all_35_and_scales_are_honest(tmp_path):
    assert len(BINANCE_SYMBOL_MAP) == 35
    assert BINANCE_SYMBOL_MAP["SHIB"] == {"symbol": "1000SHIBUSDT", "scale": 1000}
    assert BINANCE_SYMBOL_MAP["PEPE"] == {"symbol": "1000PEPEUSDT", "scale": 1000}
    assert all(v["scale"] in (1, 1000) for v in BINANCE_SYMBOL_MAP.values())
    assert set(DELISTED_BINANCE_SYMBOL_MAP) == {"LUNA", "SRM", "FTT"}
    with pytest.raises(ValueError, match="allow_delisted"):
        import_vision_dataset("LUNA", "funding", root=tmp_path)


def test_list_vision_keys_paginates_with_marker():
    pages = [
        ("<ListBucketResult xmlns='http://s3.amazonaws.com/doc/2006-03-01/'>"
         "<Contents><Key>a.zip</Key></Contents><IsTruncated>true</IsTruncated>"
         "</ListBucketResult>"),
        ("<ListBucketResult xmlns='http://s3.amazonaws.com/doc/2006-03-01/'>"
         "<Contents><Key>b.zip</Key></Contents><IsTruncated>false</IsTruncated>"
         "</ListBucketResult>"),
    ]
    seen = []

    def fake_get(url: str) -> bytes:
        seen.append(url)
        return pages[len(seen) - 1].encode()

    keys = list_vision_keys("data/x/", http_get=fake_get)
    assert keys == ["a.zip", "b.zip"]
    assert "marker=a.zip" in seen[1]
    audit_vision_metrics,
