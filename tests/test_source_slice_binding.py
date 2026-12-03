"""T6 sandbox-slice binding: digest semantics, proof before binding, opt-in acceptance."""
from __future__ import annotations

import inspect
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from quantbox.research import (
    binance_metrics_m1_formal as m1,
    binance_metrics_m2_formal as m2,
    binance_metrics_m3_formal as m3,
)
from quantbox.research.candidate_spec_v2 import HISTORY_END
from quantbox.research.source_slice_binding import (
    SIDECAR_KIND,
    SliceBindingError,
    bind_okx_slices,
    file_sha256,
    prove_and_write_slice_binding,
    slice_digest,
    verify_okx_slices,
    verify_okx_sources,
)

END = pd.Timestamp(HISTORY_END)


def _ohlcv(hours_after_end: int, *, unit: str = "ms", bump: pd.Timestamp | None = None) -> pd.DataFrame:
    index = pd.date_range(END - pd.Timedelta(hours=47), END + pd.Timedelta(hours=hours_after_end), freq="h")
    base = np.arange(len(index), dtype=float) + 100.0
    frame = pd.DataFrame(
        {"open": base, "high": base + 1, "low": base - 1, "close": base + 0.5, "volume": base * 10},
        index=index.as_unit(unit),
    )
    frame.index.name = "dt"
    if bump is not None:
        frame.loc[bump, "close"] += 0.25
    return frame


def _funding(hours_after_end: int, *, label: str = "api") -> pd.DataFrame:
    index = pd.date_range(END - pd.Timedelta(hours=48), END + pd.Timedelta(hours=hours_after_end), freq="8h")
    return pd.DataFrame(
        {"rate": np.linspace(-1e-4, 1e-4, len(index)), "source": [label] * len(index)},
        index=index.as_unit("ms"),
    )


def _write(root, ccy, ohlcv, funding):
    folder = root / f"{ccy}-USDT-SWAP"
    folder.mkdir(parents=True, exist_ok=True)
    ohlcv.to_parquet(folder / "ohlcv_1h.parquet")
    funding.to_parquet(folder / "funding.parquet")


def test_slice_digest_binds_the_sandbox_rows_only(tmp_path):
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    _ohlcv(5).to_parquet(a)
    _ohlcv(40).to_parquet(b)                          # tail append, as on 2026-08-22
    assert file_sha256(a) != file_sha256(b)
    da, db = slice_digest(a), slice_digest(b)
    assert da["sha256"] == db["sha256"] and da["rows"] == 48
    assert da["last_ts"] == str(END), "the boundary bar is inside the sandbox (<=)"

    ns = tmp_path / "ns.parquet"
    _ohlcv(5, unit="ns").to_parquet(ns)
    shuffled = tmp_path / "shuffled.parquet"
    _ohlcv(5).sample(frac=1.0, random_state=7).to_parquet(shuffled)
    assert slice_digest(ns)["sha256"] == da["sha256"]
    assert slice_digest(shuffled)["sha256"] == da["sha256"]

    for when, changes in ((END, True), (END - pd.Timedelta(hours=30), True), (END + pd.Timedelta(hours=1), False)):
        path = tmp_path / f"bump_{when.value}.parquet"
        _ohlcv(5, bump=when).to_parquet(path)
        assert (slice_digest(path)["sha256"] != da["sha256"]) is changes, when


def test_string_columns_are_part_of_the_slice(tmp_path):
    api, cdn = tmp_path / "api.parquet", tmp_path / "cdn.parquet"
    _funding(16).to_parquet(api)
    _funding(16, label="cdn").to_parquet(cdn)
    digest = slice_digest(api)
    assert digest["columns"] == [["rate", "float64"], ["source", "str_json"]]
    assert slice_digest(cdn)["sha256"] != digest["sha256"]


def _phase1(tmp_path):
    """Two coins, a fake frozen panel and a provenance bound to the 'Phase-1' files."""
    root = tmp_path / "okx"
    for ccy in ("BTC", "SOL"):
        _write(root, ccy, _ohlcv(5), _funding(8))
    panel = tmp_path / "research" / "pit_v1.parquet"
    panel.parent.mkdir()
    pd.DataFrame({"x": [1.0, 2.0]}).to_parquet(panel)
    metrics = tmp_path / "research" / "metrics_v1.parquet"
    pd.DataFrame({"m": [3.0]}).to_parquet(metrics)
    metrics.with_suffix(".provenance.json").write_text("{}", encoding="utf-8")
    provenance = {
        "ready": True,
        "contains_performance_labels": False,
        "history_end_guard": HISTORY_END,
        "start": "2026-07-10 00:00:00",
        "end": str(END),
        "ccys": ["BTC", "SOL"],
        "funding_max_age_seconds": 43200.0,
        "panel_sha256": file_sha256(panel),
        "source_hashes": {
            "metrics_panel": file_sha256(metrics),
            "metrics_provenance": file_sha256(metrics.with_suffix(".provenance.json")),
            "okx": {
                ccy: {
                    "ohlcv_1h": file_sha256(root / f"{ccy}-USDT-SWAP" / "ohlcv_1h.parquet"),
                    "funding": file_sha256(root / f"{ccy}-USDT-SWAP" / "funding.parquet"),
                }
                for ccy in ("BTC", "SOL")
            },
        },
    }
    provenance_path = panel.with_suffix(".provenance.json")
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    return root, panel, metrics, provenance, provenance_path


def _copy_rebuild(frozen):
    def rebuild(**kwargs):
        shutil.copyfile(frozen, kwargs["output_path"])
        return {}
    return rebuild


def test_proof_comes_before_the_binding(tmp_path):
    root, panel, metrics, _, _ = _phase1(tmp_path)
    _write(root, "BTC", _ohlcv(30), _funding(40))     # tail append after Phase 1
    kwargs = {"panel_path": panel, "okx_root": root, "metrics_panel_path": metrics}

    def different(**kw):
        pd.DataFrame({"x": [1.0, 2.5]}).to_parquet(kw["output_path"])
        return {}

    with pytest.raises(SliceBindingError, match="do not reproduce"):
        prove_and_write_slice_binding(**kwargs, rebuild=different)
    assert not (panel.with_suffix(".slice_binding.json")).exists()

    doc = prove_and_write_slice_binding(**kwargs, rebuild=_copy_rebuild(panel))
    assert doc["kind"] == SIDECAR_KIND and doc["proof"]["bytes_equal"] is True
    assert doc["phase1_whole_file_hashes_still_matching"] == 2   # SOL's two files
    assert verify_okx_slices(root, ["BTC", "SOL"], doc["okx_slices"])["passed"] is True
    # Idempotent; a rebind that disagrees with the recorded slices is refused.
    assert prove_and_write_slice_binding(**kwargs, rebuild=_copy_rebuild(panel)) == doc
    _write(root, "SOL", _ohlcv(5, bump=END), _funding(8))
    with pytest.raises(SliceBindingError, match="never rebind silently"):
        prove_and_write_slice_binding(**kwargs, rebuild=_copy_rebuild(panel))

    metrics.write_bytes(metrics.read_bytes() + b"x")
    with pytest.raises(SliceBindingError, match="metrics panel changed"):
        prove_and_write_slice_binding(**kwargs, rebuild=_copy_rebuild(panel))


def test_acceptance_is_opt_in_and_bound_to_this_exact_provenance(tmp_path):
    root, panel, metrics, provenance, provenance_path = _phase1(tmp_path)
    panel_sha = provenance["panel_sha256"]

    def verify(**overrides):
        args = {
            "provenance": provenance, "provenance_path": provenance_path,
            "panel_sha256": panel_sha, "symbols": ["BTC", "SOL"], "okx_root": root,
        }
        return verify_okx_sources(**{**args, **overrides})

    assert verify()["binding_mode"] == "whole_file"
    _write(root, "BTC", _ohlcv(30), _funding(40))
    with pytest.raises(RuntimeError, match="BTC: current OKX source differs from Phase-1"):
        verify()
    with pytest.raises(RuntimeError, match="no usable slice binding"):
        verify(allow_slice_binding=True)

    prove_and_write_slice_binding(
        panel_path=panel, okx_root=root, metrics_panel_path=metrics, rebuild=_copy_rebuild(panel),
    )
    ok = verify(allow_slice_binding=True)
    assert ok["binding_mode"] == "sandbox_slice" and ok["files_bound_by_slice"] == 2
    assert set(ok["okx_slice_digests"]) == {"BTC"}

    with pytest.raises(RuntimeError, match=r"rejected \(panel\)"):
        verify(allow_slice_binding=True, panel_sha256="0" * 64)
    original = provenance_path.read_text(encoding="utf-8")
    provenance_path.write_text(original + " ", encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"rejected \(provenance\)"):
        verify(allow_slice_binding=True)
    provenance_path.write_text(original, encoding="utf-8")

    _write(root, "BTC", _ohlcv(30, bump=END - pd.Timedelta(hours=3)), _funding(40))
    with pytest.raises(RuntimeError, match="sandbox slice differs"):
        verify(allow_slice_binding=True)


@pytest.mark.parametrize(
    ("module", "verify_name", "run_name"),
    [
        (m1, "_verify_frozen_inputs", "run_formal_m1"),
        (m2, "verify_frozen_inputs", "run_formal_m2"),
        (m3, "verify_frozen_inputs", "run_formal_m3"),
    ],
)
def test_runners_enable_it_explicitly_and_the_default_stays_off(
    module, verify_name, run_name, tmp_path, monkeypatch
):
    verify_fn = getattr(module, verify_name)
    assert inspect.signature(verify_fn).parameters["allow_slice_binding"].default is False
    seen = {}

    class Stop(Exception):
        pass

    def fake_verify(**kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(module, "FORMAL_RESULT_PATH", tmp_path / "result.json")
    monkeypatch.setattr(module, "FORMAL_FAILURE_PATH", tmp_path / "failed.json")
    monkeypatch.setattr(module, verify_name, fake_verify)
    with pytest.raises(Stop):
        getattr(module, run_name)()
    assert seen == {"allow_slice_binding": True}
