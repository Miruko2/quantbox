"""REF-6 / REF-6B funding carry train-only 探针契约。"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from quantbox.research import funding_carry_probe as probe


def _synthetic_mark_funding(tmp_path):
    folder = tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP"
    folder.mkdir(parents=True)
    idx = pd.date_range("2024-01-01", periods=2000, freq="h")
    close = 40000 + np.asarray(range(len(idx)), dtype=float) * 0.5
    mark = pd.DataFrame({"close": close}, index=idx)
    mark.to_parquet(folder / "mark_1h.parquet")
    fund_idx = idx[::8]
    rates = [0.0001 if (i % 5) else -0.00005 for i in range(len(fund_idx))]
    funding = pd.DataFrame({"rate": rates, "source": "test"}, index=fund_idx)
    funding.to_parquet(folder / "funding.parquet")
    (folder / "costs.json").write_text(json.dumps({
        "base": {"round_trip_taker_cost_bps_ex_funding": 20.0, "taker_fee_rate": 0.0005,
                 "slippage_bps_per_side": 5.0, "maker_fee_rate": 0.0002, "funding_multiplier": 1.0},
        "2x": {"round_trip_taker_cost_bps_ex_funding": 40.0, "taker_fee_rate": 0.001,
               "slippage_bps_per_side": 10.0, "maker_fee_rate": 0.0004, "funding_multiplier": 2.0},
        "schema_version": 1, "source": "test", "symbol": "BTC/USDT:USDT",
    }), encoding="utf-8")
    # basis parquet (REF-6D/6E 需要)；让 basis 有变化以便 delta 非全 0
    basis_vals = np.sin(np.asarray(range(len(idx))) * 0.05) * 5.0  # 振荡 5bps
    basis = pd.DataFrame({
        "contract_close": close, "mark_close": close, "index_close": close * (1 - basis_vals / 1e4),
        "mark_basis_bps": basis_vals, "contract_basis_bps": basis_vals,
    }, index=idx)
    basis.to_parquet(folder / "basis_1h.parquet")
    return folder


def test_exclude_gap_and_drop_gt24h_intervals():
    idx = pd.to_datetime([
        "2025-09-01 00:00:00",
        "2025-09-07 16:00:00",
        "2025-10-01 00:00:00",
        "2026-04-07 08:00:00",
        "2026-04-08 00:00:00",
    ])
    funding = pd.DataFrame({"rate": [0.1, 0.2, 0.3, 0.4, 0.5]}, index=idx)
    clipped = probe.exclude_known_funding_gap(funding)
    assert pd.Timestamp("2025-10-01 00:00:00") not in clipped.index
    assert pd.Timestamp("2025-09-07 16:00:00") in clipped.index
    assert pd.Timestamp("2026-04-07 08:00:00") in clipped.index
    intervals = probe.build_settlement_intervals(clipped)
    spans = list(zip(intervals["start"], intervals["end"])) if len(intervals) else []
    assert all((b - a).total_seconds() / 3600 <= 24.0001 for a, b in spans)


def test_sign_carry_funding_sign_and_low_vol_gate():
    intervals = pd.DataFrame({
        "start": pd.to_datetime(["2024-01-01 00:00:00", "2024-01-01 08:00:00"]),
        "end": pd.to_datetime(["2024-01-01 08:00:00", "2024-01-01 16:00:00"]),
        "funding_rate": [0.001, -0.001],
        "hours": [8.0, 8.0],
        "px0": [100.0, 100.0],
        "px1": [101.0, 99.0],
        "gross_price_ret": [0.01, -0.01],
        "vol": [0.01, 0.50],
    })
    out = probe.apply_sign_carry_rule(intervals, vol_median=0.1, low_vol_only=True, round_trip_cost=0.0)
    assert out.loc[0, "side"] == -1.0
    assert out.loc[0, "active"]
    assert abs(out.loc[0, "funding_pnl"] - 0.001) < 1e-12
    assert out.loc[1, "side"] == 0.0
    assert not out.loc[1, "active"]


def test_hold_until_sign_flip_charges_only_on_turnover():
    intervals = pd.DataFrame({
        "start": pd.to_datetime([
            "2024-01-01 00:00:00",
            "2024-01-01 08:00:00",
            "2024-01-01 16:00:00",
            "2024-01-02 00:00:00",
        ]),
        "end": pd.to_datetime([
            "2024-01-01 08:00:00",
            "2024-01-01 16:00:00",
            "2024-01-02 00:00:00",
            "2024-01-02 08:00:00",
        ]),
        "funding_rate": [0.001, 0.002, -0.001, -0.001],
        "hours": [8.0, 8.0, 8.0, 8.0],
        "px0": [100.0, 100.0, 100.0, 100.0],
        "px1": [100.0, 100.0, 100.0, 100.0],
        "gross_price_ret": [0.0, 0.0, 0.0, 0.0],
        "vol": [0.1, 0.1, 0.1, 0.1],
    })
    rt = 0.002
    out = probe.apply_hold_until_sign_flip_rule(intervals, round_trip_cost=rt, force_flat_at_end=True)
    # open short @0 (half), hold @1 (0), reverse to long @2 (full), hold @3 (0) + end flat (half)
    assert out.loc[0, "side"] == -1.0
    assert abs(out.loc[0, "cost"] - 0.5 * rt) < 1e-12
    assert out.loc[1, "side"] == -1.0
    assert abs(out.loc[1, "cost"] - 0.0) < 1e-12
    assert out.loc[2, "side"] == 1.0
    assert abs(out.loc[2, "cost"] - rt) < 1e-12
    assert out.loc[3, "side"] == 1.0
    assert abs(out.loc[3, "cost"] - 0.5 * rt) < 1e-12
    assert abs(out.loc[0, "funding_pnl"] - 0.001) < 1e-12
    assert abs(out.loc[2, "funding_pnl"] - 0.001) < 1e-12


def test_run_ref6_probe_writes_prereg(monkeypatch, tmp_path):
    _synthetic_mark_funding(tmp_path)
    reports = tmp_path / "reports"
    (tmp_path / "crypto").mkdir(exist_ok=True)

    def _fake_splits(**kwargs):
        end = kwargs.get("end")
        train_end = end - pd.Timedelta(days=10)
        train_start = end - pd.Timedelta(days=70)
        return {
            "train": (train_start, train_end),
            "validation": (train_end + pd.Timedelta(days=1), end - pd.Timedelta(days=3)),
            "holdout": (end - pd.Timedelta(days=2), end),
        }

    monkeypatch.setattr(probe, "compute_splits", _fake_splits)
    protocol = probe.Ref6Protocol(months=6, fit_frac=0.7, vol_lookback_bars=48)
    result = probe.run_ref6_train_only_probe(
        root=tmp_path, reports_dir=reports, protocol=protocol,
    )
    assert result["family_id"] == probe.FAMILY_ID
    assert result["verdict"] in {"reject", "needs_validation"}
    assert (reports / "experiments" / "ref6_funding_carry_prereg.json").exists()
    assert (reports / "experiments" / "ref6_funding_carry_train_probe.json").exists()
    prereg = json.loads((reports / "experiments" / "ref6_funding_carry_prereg.json").read_text(encoding="utf-8"))
    assert prereg["family_id"] == probe.FAMILY_ID
    assert prereg["protocol"]["primary_rule"] == "sign_carry_low_vol_only"
    assert "revive" not in prereg["protocol"]["primary_rule"]


def test_run_ref6b_probe_writes_prereg(monkeypatch, tmp_path):
    _synthetic_mark_funding(tmp_path)
    reports = tmp_path / "reports"
    (tmp_path / "crypto").mkdir(exist_ok=True)

    def _fake_splits(**kwargs):
        end = kwargs.get("end")
        train_end = end - pd.Timedelta(days=10)
        train_start = end - pd.Timedelta(days=70)
        return {
            "train": (train_start, train_end),
            "validation": (train_end + pd.Timedelta(days=1), end - pd.Timedelta(days=3)),
            "holdout": (end - pd.Timedelta(days=2), end),
        }

    monkeypatch.setattr(probe, "compute_splits", _fake_splits)
    protocol = probe.Ref6bProtocol(months=6, fit_frac=0.7, vol_lookback_bars=48)
    result = probe.run_ref6b_train_only_probe(
        root=tmp_path, reports_dir=reports, protocol=protocol,
    )
    assert result["family_id"] == probe.FAMILY_ID_HOLD_FLIP
    assert result["verdict"] in {"reject", "needs_validation"}
    assert (reports / "experiments" / "ref6b_funding_hold_flip_prereg.json").exists()
    assert (reports / "experiments" / "ref6b_funding_hold_flip_train_probe.json").exists()
    prereg = json.loads((reports / "experiments" / "ref6b_funding_hold_flip_prereg.json").read_text(encoding="utf-8"))
    assert prereg["family_id"] == probe.FAMILY_ID_HOLD_FLIP
    assert prereg["protocol"]["primary_rule"] == "hold_until_funding_sign_flip"
    assert prereg["fit_frozen"]["vol_gate"] is False


def test_extreme_reversal_only_enters_at_thresholds_and_fixed_hold():
    intervals = pd.DataFrame({
        "start": pd.to_datetime([
            "2024-01-01 00:00:00", "2024-01-01 08:00:00",
            "2024-01-01 16:00:00", "2024-01-02 00:00:00",
            "2024-01-02 08:00:00", "2024-01-02 16:00:00",
        ]),
        "end": pd.to_datetime([
            "2024-01-01 08:00:00", "2024-01-01 16:00:00",
            "2024-01-02 00:00:00", "2024-01-02 08:00:00",
            "2024-01-02 16:00:00", "2024-01-03 00:00:00",
        ]),
        "funding_rate": [-0.001, 0.00005, 0.001, -0.00002, 0.00003, -0.001],
        "hours": [8.0] * 6,
        "px0": [100.0] * 6,
        "px1": [101.0, 100.0, 99.0, 100.0, 101.0, 102.0],
        "gross_price_ret": [0.01, 0.0, -0.01, 0.0, 0.01, 0.02],
        "vol": [0.1] * 6,
    })
    rt = 0.002
    # lower=-0.0005 (做多), upper=0.0005 (做空), hold=1
    out = probe.apply_extreme_reversal_rule(
        intervals, lower_threshold=-0.0005, upper_threshold=0.0005,
        hold_intervals=1, round_trip_cost=rt,
    )
    half = 0.5 * rt
    # @0: funding=-0.001<=-0.0005 -> 开多, cost=half, side=1, funding_pnl=+0.001, price=+0.01
    assert out.loc[0, "side"] == 1.0
    assert abs(out.loc[0, "cost"] - half) < 1e-12
    assert abs(out.loc[0, "funding_pnl"] - 0.001) < 1e-12
    assert abs(out.loc[0, "price_pnl"] - 0.01) < 1e-12
    # @1: 持有到期平仓 cost+=half, funding=0.00005 中性不平 -> 0 仓（已平）, 不重开
    assert out.loc[1, "side"] == 0.0
    assert abs(out.loc[1, "cost"] - half) < 1e-12
    # @2: funding=0.001>=0.0005 -> 开空, cost=half, side=-1
    assert out.loc[2, "side"] == -1.0
    assert abs(out.loc[2, "cost"] - half) < 1e-12
    assert abs(out.loc[2, "funding_pnl"] - 0.001) < 1e-12  # -1 * -(0.001) = +0.001
    assert abs(out.loc[2, "price_pnl"] - 0.01) < 1e-12  # -1 * -0.01 = +0.01
    # @3: 平仓 cost+=half, funding=-0.00002 中性
    assert out.loc[3, "side"] == 0.0
    # @4: funding=0.00003 中性不入场
    assert out.loc[4, "side"] == 0.0
    # @5: funding=-0.001 -> 开多, 切片末 force flat -> cost=half+half
    assert out.loc[5, "side"] == 1.0
    assert abs(out.loc[5, "cost"] - rt) < 1e-12  # 开 half + 末平 half


def test_run_ref6c_probe_writes_prereg(monkeypatch, tmp_path):
    _synthetic_mark_funding(tmp_path)
    reports = tmp_path / "reports"
    (tmp_path / "crypto").mkdir(exist_ok=True)

    def _fake_splits(**kwargs):
        end = kwargs.get("end")
        train_end = end - pd.Timedelta(days=10)
        train_start = end - pd.Timedelta(days=70)
        return {
            "train": (train_start, train_end),
            "validation": (train_end + pd.Timedelta(days=1), end - pd.Timedelta(days=3)),
            "holdout": (end - pd.Timedelta(days=2), end),
        }

    monkeypatch.setattr(probe, "compute_splits", _fake_splits)
    protocol = probe.Ref6cProtocol(months=6, fit_frac=0.7, vol_lookback_bars=48)
    result = probe.run_ref6c_train_only_probe(
        root=tmp_path, reports_dir=reports, protocol=protocol,
    )
    assert result["family_id"] == probe.FAMILY_ID_EXTREME_REVERSAL
    assert result["verdict"] in {"reject", "needs_validation"}
    assert (reports / "experiments" / "ref6c_funding_extreme_reversal_prereg.json").exists()
    assert (reports / "experiments" / "ref6c_funding_extreme_reversal_train_probe.json").exists()
    prereg = json.loads((reports / "experiments" / "ref6c_funding_extreme_reversal_prereg.json").read_text(encoding="utf-8"))
    assert prereg["family_id"] == probe.FAMILY_ID_EXTREME_REVERSAL
    assert prereg["protocol"]["primary_rule"] == "funding_extreme_reversal_fixed_hold"
    assert prereg["fit_frozen"]["vol_gate"] is False
    assert prereg["fit_frozen"]["alpha_source"] == "price_reversal_not_funding_carry"
    # 阈值在 fit 段冻结
    assert "lower_threshold" in prereg["fit_frozen"]
    assert "upper_threshold" in prereg["fit_frozen"]
    assert prereg["fit_frozen"]["hold_intervals"] == 1


def test_run_ref6c_multiwindow_diagnostic(monkeypatch, tmp_path):
    _synthetic_mark_funding(tmp_path)
    reports = tmp_path / "reports"

    def _fake_mw_windows(base_end, n_windows, **kwargs):
        # 造 3 个不重叠的小窗口，每个落在合成数据的覆盖内
        end = pd.Timestamp(base_end)
        step = pd.Timedelta(days=20)
        out = []
        for i in range(n_windows):
            anchor = end - i * step
            vs = anchor - pd.Timedelta(days=15)
            out.append((anchor, (vs, anchor)))
        return out

    monkeypatch.setattr(probe, "multiwindow_windows", _fake_mw_windows)
    protocol = probe.Ref6cProtocol(months=6, fit_frac=0.7, vol_lookback_bars=48)
    result = probe.run_ref6c_multiwindow_diagnostic(
        n_windows=3, root=tmp_path, reports_dir=reports, protocol=protocol,
    )
    assert result["family_id"] == probe.FAMILY_ID_EXTREME_REVERSAL
    assert result["diagnostic"] == "multiwindow_robustness_pure_diagnostic"
    assert "disclaimer" in result
    assert result["n_windows"] == 3
    assert (reports / "experiments" / "ref6c_multiwindow_diagnostic.json").exists()
    agg = result["aggregation"]
    assert agg["n_windows_requested"] == 3
    assert "n_windows_ok" in agg
    # 每窗要么 ok 要么 skipped，且 ok 窗有 oos_1x/oos_2x
    for w in result["per_window"]:
        if w["status"] == "ok":
            assert "oos_1x" in w and "oos_2x" in w
            assert "lower_threshold" in w and "upper_threshold" in w
        else:
            assert w["status"] == "skipped_too_few_intervals"


def test_extreme_reversal_uses_signal_column_for_basis():
    """REF-6D: signal_column='basis_bps' 时按 basis 而非 funding 入场。"""
    intervals = pd.DataFrame({
        "start": pd.to_datetime(["2024-01-01 00:00:00", "2024-01-01 08:00:00",
                                 "2024-01-01 16:00:00", "2024-01-02 00:00:00"]),
        "end": pd.to_datetime(["2024-01-01 08:00:00", "2024-01-01 16:00:00",
                               "2024-01-02 00:00:00", "2024-01-02 08:00:00"]),
        "funding_rate": [0.0, 0.0, 0.0, 0.0],  # funding 全 0，确保不触发 funding 入场
        "basis_bps": [5.0, 0.0, -5.0, 0.0],  # basis 极端才入场
        "hours": [8.0] * 4,
        "px0": [100.0] * 4,
        "px1": [99.0, 100.0, 101.0, 100.0],
        "gross_price_ret": [-0.01, 0.0, 0.01, 0.0],
        "vol": [0.1] * 4,
    })
    rt = 0.002
    out = probe.apply_extreme_reversal_rule(
        intervals, lower_threshold=-1.0, upper_threshold=1.0,
        hold_intervals=1, round_trip_cost=rt, signal_column="basis_bps",
    )
    # @0: basis=5>=1 -> 做空, side=-1
    assert out.loc[0, "side"] == -1.0
    # @1: 平仓(持有1到期), basis=0 不入场
    assert out.loc[1, "side"] == 0.0
    # @2: basis=-5<=-1 -> 做多, side=+1
    assert out.loc[2, "side"] == 1.0
    # @3: 平仓
    assert out.loc[3, "side"] == 0.0
    # funding_pnl 应全 0（funding_rate 全 0），price_pnl 按 side*gross_ret
    assert abs(out.loc[0, "funding_pnl"] - 0.0) < 1e-12
    assert abs(out.loc[0, "price_pnl"] - 0.01) < 1e-12  # -1 * -0.01


def test_run_ref6d_probe_writes_prereg(monkeypatch, tmp_path):
    _synthetic_mark_funding(tmp_path)
    reports = tmp_path / "reports"

    def _fake_splits(**kwargs):
        end = kwargs.get("end")
        train_end = end - pd.Timedelta(days=10)
        train_start = end - pd.Timedelta(days=70)
        return {
            "train": (train_start, train_end),
            "validation": (train_end + pd.Timedelta(days=1), end - pd.Timedelta(days=3)),
            "holdout": (end - pd.Timedelta(days=2), end),
        }

    monkeypatch.setattr(probe, "compute_splits", _fake_splits)
    protocol = probe.Ref6dProtocol(months=6, fit_frac=0.7, vol_lookback_bars=48)
    result = probe.run_ref6d_train_only_probe(
        root=tmp_path, reports_dir=reports, protocol=protocol,
    )
    assert result["family_id"] == probe.FAMILY_ID_BASIS_REVERSAL
    assert result["verdict"] in {"reject", "needs_validation"}
    assert (reports / "experiments" / "ref6d_basis_extreme_reversal_prereg.json").exists()
    assert (reports / "experiments" / "ref6d_basis_extreme_reversal_train_probe.json").exists()
    prereg = json.loads((reports / "experiments" / "ref6d_basis_extreme_reversal_prereg.json").read_text(encoding="utf-8"))
    assert prereg["family_id"] == probe.FAMILY_ID_BASIS_REVERSAL
    assert prereg["protocol"]["primary_rule"] == "basis_extreme_reversal_fixed_hold"
    assert prereg["fit_frozen"]["signal_column"] == "basis_bps"
    assert prereg["fit_frozen"]["alpha_source"] == "basis_extreme_reversal_not_funding"


def test_run_ref6d_multiwindow_diagnostic(monkeypatch, tmp_path):
    _synthetic_mark_funding(tmp_path)
    reports = tmp_path / "reports"

    def _fake_mw_windows(base_end, n_windows, **kwargs):
        end = pd.Timestamp(base_end)
        step = pd.Timedelta(days=20)
        return [(end - i * step, (end - i * step - pd.Timedelta(days=15), end - i * step))
                for i in range(n_windows)]

    monkeypatch.setattr(probe, "multiwindow_windows", _fake_mw_windows)
    protocol = probe.Ref6dProtocol(months=6, fit_frac=0.7, vol_lookback_bars=48)
    result = probe.run_ref6d_multiwindow_diagnostic(
        n_windows=3, root=tmp_path, reports_dir=reports, protocol=protocol,
    )
    assert result["family_id"] == probe.FAMILY_ID_BASIS_REVERSAL
    assert result["diagnostic"] == "multiwindow_robustness_pure_diagnostic"
    assert (reports / "experiments" / "ref6d_multiwindow_diagnostic.json").exists()
    assert result["aggregation"]["n_windows_requested"] == 3


def test_run_ref6e_probe_writes_prereg(monkeypatch, tmp_path):
    _synthetic_mark_funding(tmp_path)
    reports = tmp_path / "reports"

    def _fake_splits(**kwargs):
        end = kwargs.get("end")
        return {"train": (end - pd.Timedelta(days=70), end - pd.Timedelta(days=10)),
                "validation": (end - pd.Timedelta(days=9), end - pd.Timedelta(days=3)),
                "holdout": (end - pd.Timedelta(days=2), end)}

    monkeypatch.setattr(probe, "compute_splits", _fake_splits)
    protocol = probe.Ref6eProtocol(months=6, fit_frac=0.7, vol_lookback_bars=48)
    result = probe.run_ref6e_train_only_probe(root=tmp_path, reports_dir=reports, protocol=protocol)
    assert result["family_id"] == probe.FAMILY_ID_BASIS_MOMENTUM
    assert result["verdict"] in {"reject", "needs_validation"}
    assert (reports / "experiments" / "ref6e_basis_momentum_prereg.json").exists()
    assert (reports / "experiments" / "ref6e_basis_momentum_train_probe.json").exists()
    prereg = json.loads((reports / "experiments" / "ref6e_basis_momentum_prereg.json").read_text(encoding="utf-8"))
    assert prereg["fit_frozen"]["signal_column"] == "basis_delta"
    assert prereg["fit_frozen"]["alpha_source"] == "basis_momentum_asymmetric_short_only"
    # 单侧做空：lower_threshold 应是 neg_inf 标记
    assert prereg["fit_frozen"]["lower_threshold"] == "neg_inf_no_long_side"


def test_run_ref6e_multiwindow_diagnostic(monkeypatch, tmp_path):
    _synthetic_mark_funding(tmp_path)
    reports = tmp_path / "reports"

    def _fake_mw_windows(base_end, n_windows, **kwargs):
        end = pd.Timestamp(base_end)
        return [(end - i * pd.Timedelta(days=20), (end - i * pd.Timedelta(days=20) - pd.Timedelta(days=15), end - i * pd.Timedelta(days=20)))
                for i in range(n_windows)]

    monkeypatch.setattr(probe, "multiwindow_windows", _fake_mw_windows)
    protocol = probe.Ref6eProtocol(months=6, fit_frac=0.7, vol_lookback_bars=48)
    result = probe.run_ref6e_multiwindow_diagnostic(n_windows=3, root=tmp_path, reports_dir=reports, protocol=protocol)
    assert result["family_id"] == probe.FAMILY_ID_BASIS_MOMENTUM
    assert (reports / "experiments" / "ref6e_multiwindow_diagnostic.json").exists()
    assert result["aggregation"]["n_windows_requested"] == 3


def test_joint_reversal_only_enters_when_both_signals_extreme():
    """REF-6F: 只有 level>=thr 且 delta>=thr 才做空。"""
    intervals = pd.DataFrame({
        "start": pd.to_datetime(["2024-01-01 00:00:00", "2024-01-01 08:00:00",
                                 "2024-01-01 16:00:00", "2024-01-02 00:00:00"]),
        "end": pd.to_datetime(["2024-01-01 08:00:00", "2024-01-01 16:00:00",
                               "2024-01-02 00:00:00", "2024-01-02 08:00:00"]),
        "funding_rate": [0.0, 0.0, 0.0, 0.0],
        "basis_bps": [5.0, 0.5, 5.0, 0.5],
        "basis_delta": [0.5, 5.0, 5.0, 0.5],
        "hours": [8.0] * 4,
        "px0": [100.0] * 4,
        "px1": [99.0, 100.0, 99.0, 100.0],
        "gross_price_ret": [-0.01, 0.0, -0.01, 0.0],
        "vol": [0.1] * 4,
    })
    rt = 0.002
    out = probe.apply_joint_reversal_rule(
        intervals, level_column="basis_bps", delta_column="basis_delta",
        level_threshold=1.0, delta_threshold=1.0, hold_intervals=1, round_trip_cost=rt,
    )
    assert out.loc[0, "side"] == 0.0  # level高但delta低
    assert out.loc[1, "side"] == 0.0  # level低
    assert out.loc[2, "side"] == -1.0  # 两者都高->做空
    assert abs(out.loc[2, "cost"] - 0.5 * rt) < 1e-12
    assert out.loc[3, "side"] == 0.0  # 平仓


def test_run_ref6f_probe_writes_prereg(monkeypatch, tmp_path):
    _synthetic_mark_funding(tmp_path)
    reports = tmp_path / "reports"

    def _fake_splits(**kwargs):
        end = kwargs.get("end")
        return {"train": (end - pd.Timedelta(days=70), end - pd.Timedelta(days=10)),
                "validation": (end - pd.Timedelta(days=9), end - pd.Timedelta(days=3)),
                "holdout": (end - pd.Timedelta(days=2), end)}

    monkeypatch.setattr(probe, "compute_splits", _fake_splits)
    protocol = probe.Ref6fProtocol(months=6, fit_frac=0.7, vol_lookback_bars=48)
    result = probe.run_ref6f_train_only_probe(root=tmp_path, reports_dir=reports, protocol=protocol)
    assert result["family_id"] == probe.FAMILY_ID_JOINT
    assert result["verdict"] in {"reject", "needs_validation"}
    assert (reports / "experiments" / "ref6f_basis_joint_prereg.json").exists()
    assert (reports / "experiments" / "ref6f_basis_joint_train_probe.json").exists()
    prereg = json.loads((reports / "experiments" / "ref6f_basis_joint_prereg.json").read_text(encoding="utf-8"))
    assert prereg["fit_frozen"]["alpha_source"] == "basis_level_plus_momentum_joint_short"
