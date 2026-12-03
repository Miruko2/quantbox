"""funding 空洞复检探针：有数据标红不改档、全空绿、异常不给绿。不碰网络。"""

from __future__ import annotations

import io
import json
import zipfile
from urllib.error import HTTPError

import pandas as pd

from quantbox.data.funding_gap_recheck import (
    list_registered_gaps,
    recheck_all_gaps,
    recheck_gap,
)


def _write_registry(root, inst_id="BTC-USDT-SWAP"):
    folder = root / "crypto_perp" / "okx" / inst_id
    folder.mkdir(parents=True, exist_ok=True)
    payload = {"gaps": [{
        "after": "2025-09-07 16:00:00",
        "before": "2026-04-07 08:00:00",
        "reason": "okx_cdn_swaprate_stopped_publishing_2025-09-07",
    }]}
    path = folder / "funding_known_gaps.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _http_404(url: str) -> bytes:
    raise HTTPError(url, 404, "Not Found", None, None)


def _rest_empty(url: str, params: dict) -> dict:
    return {"code": "0", "data": [{"fundingTime": "1757260800000"}]}  # 2025-09-07 16:00 = 空洞左沿，不在内部


def _swaprate_zip(rows: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("BTC-USDT-SWAP-swaprate.csv", rows)
    return buffer.getvalue()


def test_all_empty_is_green_and_report_written(tmp_path):
    _write_registry(tmp_path)
    report = recheck_all_gaps(
        tmp_path, reports_root=tmp_path / "reports",
        http_get=_http_404, fetch_json=_rest_empty, sleep_s=0,
    )
    assert report["passed"] is True
    assert report["still_empty"] == 1 and report["data_found"] == 0
    assert (tmp_path / "reports" / "funding_gap_recheck").exists()


def test_cdn_data_found_flags_red_and_registry_untouched(tmp_path):
    registry = _write_registry(tmp_path)
    before = registry.read_text(encoding="utf-8")
    zip_bytes = _swaprate_zip("SWAP,0.0001,0.0001,1760000000000\n")

    def cdn_has_data(url: str) -> bytes:
        return zip_bytes

    report = recheck_all_gaps(
        tmp_path, reports_root=tmp_path / "reports",
        http_get=cdn_has_data, fetch_json=_rest_empty, sample_days=2, sleep_s=0,
    )
    assert report["passed"] is False and report["data_found"] == 1
    assert registry.read_text(encoding="utf-8") == before  # 绝不自动改登记


def test_rest_row_inside_gap_flags_red(tmp_path):
    _write_registry(tmp_path)

    def rest_inside(url: str, params: dict) -> dict:
        # 2025-12-01 00:00 UTC，落在空洞内部
        return {"code": "0", "data": [{"fundingTime": str(int(pd.Timestamp('2025-12-01', tz='UTC').value // 1_000_000))}]}

    report = recheck_all_gaps(
        tmp_path, reports_root=tmp_path / "reports",
        http_get=_http_404, fetch_json=rest_inside, sleep_s=0,
    )
    assert report["passed"] is False and report["data_found"] == 1
    rest_hits = [f for f in report["results"][0]["findings"] if f["path"] == "rest"]
    assert rest_hits and rest_hits[0]["rows_inside_gap"] == 1


def test_network_error_is_inconclusive_not_green(tmp_path):
    _write_registry(tmp_path)

    def cdn_500(url: str) -> bytes:
        raise HTTPError(url, 500, "boom", None, None)

    report = recheck_all_gaps(
        tmp_path, reports_root=tmp_path / "reports",
        http_get=cdn_500, fetch_json=_rest_empty, sample_days=1, sleep_s=0,
    )
    assert report["passed"] is False
    assert report["inconclusive"] == 1


def test_list_registered_gaps_reads_all_symbols(tmp_path):
    _write_registry(tmp_path, "BTC-USDT-SWAP")
    _write_registry(tmp_path, "ETH-USDT-SWAP")
    gaps = list_registered_gaps(tmp_path)
    assert len(gaps) == 2
    assert {g["inst_id"] for g in gaps} == {"BTC-USDT-SWAP", "ETH-USDT-SWAP"}
