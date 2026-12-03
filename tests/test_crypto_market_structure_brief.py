"""市场结构简报：确定性、免责声明、无方向字段、缺数据如实标注。不联网。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantbox.data.crypto_universe import universe_fingerprint
from quantbox.data.perpetual import _atomic_write_parquet
from quantbox.market.crypto_market_structure_brief import (
    BRIEF_MIN_HISTORY_ROWS,
    CROSS_SECTION_MAX_AGE_HOURS,
    DAILY_BUCKET_MAX_DAYS_BEHIND,
    TRACKED_STREAMS,
    build_brief,
    write_brief,
)

_FORBIDDEN_WORDS = ("buy", "sell", "long", "short", "做多", "做空", "买入", "卖出", "建议")

def _expected(root):
    """fixture 造了哪些币目录 = 该用例的期望集。"""
    base = root / "crypto_perp" / "okx"
    return sorted(p.name.split("-")[0] for p in base.iterdir()
                  if p.name.endswith("-USDT-SWAP"))


def _brief(root, **kwargs):
    """默认期望集 = 当前盘上的目录。

    简报判定基准是**声明宇宙**（`COLLECT_CCYS`，35 币），而 fixture 只造 8~10 个，
    所以测试显式声明自己的期望集；专测「目录整体消失」的用例反过来把消失前的
    清单传进去。
    """
    kwargs.setdefault("expected_ccys", _expected(root))
    return build_brief(root=root, **kwargs)



def _make_corpus(root, ccys=("BTC", "ETH", "SOL", "ADA", "XRP", "DOGE", "LTC", "BCH")):
    rng = np.random.default_rng(7)
    hours = BRIEF_MIN_HISTORY_ROWS + 200
    idx = pd.date_range("2025-01-01", periods=hours, freq="h")
    for i, ccy in enumerate(ccys):
        folder = root / "crypto_perp" / "okx" / f"{ccy}-USDT-SWAP"
        basis = pd.DataFrame({
            "mark_basis_bps": rng.normal(i - 3, 1.0, hours),
            "contract_basis_bps": rng.normal(0, 1.0, hours),
            "contract_close": rng.uniform(90, 110, hours),
            "mark_close": rng.uniform(90, 110, hours),
            "index_close": rng.uniform(90, 110, hours),
        }, index=idx)
        _atomic_write_parquet(folder / "basis_1h.parquet", basis)
        funding_idx = pd.date_range("2025-01-01", periods=hours // 8, freq="8h")
        funding = pd.DataFrame({
            "rate": rng.normal(0.0001, 0.0002, len(funding_idx)),
            "source": "test",
        }, index=funding_idx)
        _atomic_write_parquet(folder / "funding.parquet", funding)
        close = pd.Series(100.0 + np.cumsum(rng.normal(0, 0.5, hours)), index=idx)
        ohlcv = pd.DataFrame({
            "open": close, "high": close + 1, "low": close - 1,
            "close": close, "volume": rng.uniform(1, 5, hours),
        }, index=idx)
        _atomic_write_parquet(folder / "ohlcv_1h.parquet", ohlcv)
    # 一个 ccy 的 rubik OI。1D 桶钉在 16:00 UTC（真实口径），末桶落在 as_of 前
    # 一天的 16:00，模拟"采集健康"的常态落后，避免 fixture 自带假 stale。
    oi_idx = pd.date_range(end=idx[-1].normalize() - pd.Timedelta(hours=8), periods=30, freq="D")
    oi = pd.DataFrame({
        "open_interest_usd": np.linspace(1e9, 1.2e9, 30),
        "volume_usd": np.linspace(2e9, 2.2e9, 30),
    }, index=oi_idx)
    _atomic_write_parquet(root / "crypto_perp" / "okx" / "rubik_oi" / "BTC" / "oi_1D.parquet", oi)


def test_brief_is_deterministic_and_has_disclaimer(tmp_path):
    _make_corpus(tmp_path)
    a = _brief(tmp_path)
    b = _brief(tmp_path)
    assert a == b
    assert "不构成交易信号" in a["disclaimer"]
    assert a["basis_dispersion"]["n_symbols_with_z"] == 8
    assert "cross_z_std" in a["basis_dispersion"]
    assert a["basis_dispersion"]["cross_z_std_pctile"] is not None
    assert 0.0 <= a["basis_dispersion"]["cross_z_std_pctile"] <= 100.0
    assert a["basis_dispersion"]["most_stretched_high"]["ccy"]


def test_brief_contains_no_direction_advice(tmp_path):
    _make_corpus(tmp_path)
    payload = _brief(tmp_path)
    scannable = {k: v for k, v in payload.items() if k != "disclaimer"}  # 免责声明里"没有方向建议"是否定句
    text = json.dumps(scannable, ensure_ascii=False).lower()
    for word in _FORBIDDEN_WORDS:
        assert word not in text, f"简报出现方向性词汇: {word}"


def test_write_brief_persists_with_stable_payload_hash(tmp_path):
    _make_corpus(tmp_path)
    first = write_brief(root=tmp_path, reports_root=tmp_path / "reports",
                        expected_ccys=_expected(tmp_path))
    second = write_brief(root=tmp_path, reports_root=tmp_path / "reports",
                        expected_ccys=_expected(tmp_path))
    assert first["payload_sha256"] == second["payload_sha256"]
    doc = json.loads((tmp_path / "reports" / "crypto_market_structure" /
                      f"brief_{first['as_of'][:10].replace('-', '')}.json").read_text(encoding="utf-8"))
    assert doc["payload_sha256"] == first["payload_sha256"]
    assert doc["disclaimer"]


def test_thin_history_symbol_gets_null_not_fabricated(tmp_path):
    _make_corpus(tmp_path)
    short_idx = pd.date_range("2025-01-01", periods=48, freq="h")
    folder = tmp_path / "crypto_perp" / "okx" / "NEW-USDT-SWAP"
    _atomic_write_parquet(folder / "basis_1h.parquet", pd.DataFrame({
        "mark_basis_bps": np.zeros(48),
    }, index=short_idx))
    brief = _brief(tmp_path)
    assert brief["per_symbol"]["NEW"]["basis_z"] is None
    assert brief["basis_dispersion"]["n_symbols_with_z"] == 8  # 短史币没混进截面


def test_stale_inputs_flags_lagging_symbol(tmp_path):
    _make_corpus(tmp_path)
    folder = tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP"
    basis = pd.read_parquet(folder / "basis_1h.parquet")
    _atomic_write_parquet(folder / "basis_1h.parquet", basis.iloc[:-48])
    brief = _brief(tmp_path)
    stale = brief["stale_inputs"]
    assert stale["inputs_aligned"] is False
    assert stale["n_stale"] >= 1
    assert any(row["ccy"] == "BTC" and row["stream"] == "basis_1h" for row in stale["stale"])
    assert any(row["hours_behind"] >= 48 for row in stale["stale"])


def test_stale_inputs_aligned_when_all_current(tmp_path):
    _make_corpus(tmp_path)
    brief = _brief(tmp_path)
    assert brief["stale_inputs"]["inputs_aligned"] is True
    assert brief["stale_inputs"]["n_stale"] == 0
    assert brief["stale_inputs"]["n_missing"] == 0


def test_cross_section_value_and_pctile_come_from_the_same_timestamp(tmp_path):
    """截面口径一致性：两个币停在 100 小时前（复现真实语料的参差形态）。

    修复前当前值取"各币各自最后一行"（混时点）、分位取"同时有效>=8 的末点"，
    两个数不同源。修复后必须同源：报出的 cross_z_std 就是 cross_section_ts
    那一行的标准差，入选币数与落后币数如实披露。
    """
    ccys = ("BTC", "ETH", "SOL", "ADA", "XRP", "DOGE", "LTC", "BCH", "BNB", "TRX")
    _make_corpus(tmp_path, ccys=ccys)
    for ccy in ccys[:2]:  # 落后两个币，剩 8 个当期（刚好够门槛）
        folder = tmp_path / "crypto_perp" / "okx" / f"{ccy}-USDT-SWAP"
        basis = pd.read_parquet(folder / "basis_1h.parquet")
        _atomic_write_parquet(folder / "basis_1h.parquet", basis.iloc[:-100])
    disp = _brief(tmp_path)["basis_dispersion"]
    assert disp["cross_section_ts"]
    assert disp["cross_section_age_hours"] <= CROSS_SECTION_MAX_AGE_HOURS
    assert disp["n_symbols_in_cross_section"] == 8
    assert disp["n_symbols_lagging_cross_section"] == 2  # 落后的两个不进截面
    # 同源核对：用制品自己披露的时点重算那一行的标准差
    z_at_ts = {}
    for ccy in ccys:
        folder = tmp_path / "crypto_perp" / "okx" / f"{ccy}-USDT-SWAP"
        series = pd.read_parquet(folder / "basis_1h.parquet")["mark_basis_bps"]
        window = series.loc[series.index <= pd.Timestamp(disp["cross_section_ts"])]
        if len(window) >= BRIEF_MIN_HISTORY_ROWS and window.index[-1] == pd.Timestamp(disp["cross_section_ts"]):
            history = window.iloc[:-1]
            z_at_ts[ccy] = (float(window.iloc[-1]) - history.mean()) / history.std(ddof=0)
    assert len(z_at_ts) == disp["n_symbols_in_cross_section"]
    recomputed = pd.Series(z_at_ts)
    assert abs(disp["cross_z_std"] - float(recomputed.std(ddof=0))) < 5e-5  # 制品保留 4 位
    assert disp["most_stretched_high"]["ccy"] == str(recomputed.idxmax())
    assert disp["most_stretched_low"]["ccy"] == str(recomputed.idxmin())


def test_stale_inputs_covers_ohlcv_and_rubik_oi(tmp_path):
    """象限表两条腿（ohlcv 与 rubik OI）也必须进新鲜度监控。"""
    _make_corpus(tmp_path)
    assert set(TRACKED_STREAMS) == {"basis_1h", "funding", "ohlcv_1h", "oi_1D"}
    brief = _brief(tmp_path)
    assert "oi_1D" in brief["per_symbol"]["BTC"]["freshness"]
    assert "ohlcv_1h" in brief["per_symbol"]["BTC"]["freshness"]

    folder = tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP"
    ohlcv = pd.read_parquet(folder / "ohlcv_1h.parquet")
    _atomic_write_parquet(folder / "ohlcv_1h.parquet", ohlcv.iloc[:-60])
    oi_path = tmp_path / "crypto_perp" / "okx" / "rubik_oi" / "BTC" / "oi_1D.parquet"
    oi = pd.read_parquet(oi_path)
    _atomic_write_parquet(oi_path, oi.iloc[:-20])  # OI 停在 20 天前
    stale = _brief(tmp_path)["stale_inputs"]
    streams = {(row["ccy"], row["stream"]) for row in stale["stale"]}
    assert ("BTC", "ohlcv_1h") in streams
    assert ("BTC", "oi_1D") in streams
    oi_row = next(row for row in stale["stale"] if row["stream"] == "oi_1D")
    assert oi_row["criterion"] == "daily_bucket"
    assert oi_row["days_behind"] > DAILY_BUCKET_MAX_DAYS_BEHIND

    # 目录还在但 parquet 消失 = missing，不许隐形
    oi_path.unlink()
    stale = _brief(tmp_path)["stale_inputs"]
    assert {"ccy": "BTC", "stream": "oi_1D"} in stale["missing"]


def test_oi_daily_bucket_rule_separates_healthy_from_one_missed_run(tmp_path):
    """日频流按**日历桶**判，不按小时门槛。

    采集器保留在途 1D 桶（`end_ms=now`），所以健康桶龄只有 ~8h、漏跑一次约 32h。
    原先 48h 的小时门槛要连漏两次才报警——本机真实语料里 35 个币的 oi_1D 落后
    40h（整整漏一天）却一个都没被报出来。
    """
    _make_corpus(tmp_path)
    oi_path = tmp_path / "crypto_perp" / "okx" / "rubik_oi" / "BTC" / "oi_1D.parquet"
    oi = pd.read_parquet(oi_path)
    as_of = pd.Timestamp(_brief(tmp_path)["as_of"])

    def _shift(last_ts):
        frame = oi.copy()
        frame.index = pd.date_range(end=last_ts, periods=len(oi), freq="D")
        _atomic_write_parquet(oi_path, frame)
        return _brief(tmp_path)

    # 健康：末桶 = as_of 前一天的 16:00（~8h 龄，日历差 1 天）
    healthy = _shift(as_of.normalize() - pd.Timedelta(hours=8))
    row = healthy["per_symbol"]["BTC"]["freshness"]["oi_1D"]
    assert row["hours_behind"] < 24
    assert not any(r["stream"] == "oi_1D" for r in healthy["stale_inputs"]["stale"])

    # 漏跑一次：末桶再退一天（~32h 龄，日历差 2 天）——必须报警
    missed = _shift(as_of.normalize() - pd.Timedelta(hours=32))
    row = missed["per_symbol"]["BTC"]["freshness"]["oi_1D"]
    assert 24 < row["hours_behind"] < 48  # 旧的 48h 小时门槛会漏掉这一档
    flagged = [r for r in missed["stale_inputs"]["stale"] if r["stream"] == "oi_1D"]
    assert flagged and flagged[0]["days_behind"] == 2


def test_stale_cross_section_gets_no_reading_instead_of_an_old_one(tmp_path):
    """同时点截面太旧就不给读数：此前会一路回退到历史深处还显示"落后 0"。

    实测形态：10 个币里只有 5 个续到当期，截面回退到 100 小时前，
    `n_symbols_lagging_cross_section` 读作 0，页面看着健康。
    """
    ccys = ("BTC", "ETH", "SOL", "ADA", "XRP", "DOGE", "LTC", "BCH", "BNB", "TRX")
    _make_corpus(tmp_path, ccys=ccys)
    for ccy in ccys[5:]:  # 半数币停在 100 小时前 -> 当期不足 8 币
        folder = tmp_path / "crypto_perp" / "okx" / f"{ccy}-USDT-SWAP"
        basis = pd.read_parquet(folder / "basis_1h.parquet")
        _atomic_write_parquet(folder / "basis_1h.parquet", basis.iloc[:-100])
    disp = _brief(tmp_path)["basis_dispersion"]
    assert disp["cross_section_age_hours"] > CROSS_SECTION_MAX_AGE_HOURS
    assert "不给截面读数" in disp["note"]
    for key in ("cross_z_std", "cross_z_std_pctile", "most_stretched_high", "most_stretched_low"):
        assert key not in disp, f"超龄截面不许给出 {key}"
    assert disp["cross_section_ts"]  # 但要说明是哪个时点、多旧


def test_universe_is_directories_not_surviving_files(tmp_path):
    """basis 文件消失 = 记 missing，不是该币悄悄退出简报（监控假绿的来源）。"""
    _make_corpus(tmp_path)
    (tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP" / "basis_1h.parquet").unlink()
    brief = _brief(tmp_path)
    assert "BTC" in brief["per_symbol"], "币不许因为文件没了就从宇宙里消失"
    assert {"ccy": "BTC", "stream": "basis_1h"} in brief["stale_inputs"]["missing"]
    assert brief["stale_inputs"]["inputs_aligned"] is False


def test_whole_oi_stream_vanishing_turns_inputs_red(tmp_path):
    """rubik_oi 根目录整体消失必须拉红；单币缺 OI 只列出（无 universe 清单）。"""
    _make_corpus(tmp_path)
    aligned = _brief(tmp_path)["stale_inputs"]
    cov = aligned["oi_coverage"]
    assert cov["root_present"] is True and cov["n_with_oi"] == 1
    assert len(cov["ccys_without_oi"]) == 7  # fixture 只有 BTC 有 OI，如实列出
    assert aligned["oi_stream_gone"] is False

    import shutil

    shutil.rmtree(tmp_path / "crypto_perp" / "okx" / "rubik_oi")
    gone = _brief(tmp_path)["stale_inputs"]
    assert gone["oi_coverage"]["root_present"] is False
    assert gone["oi_stream_gone"] is True
    assert gone["inputs_aligned"] is False


def test_document_exposes_unhashed_wall_clock_age(tmp_path):
    """均匀腐烂只能靠壁钟龄看见；它必须在制品里，且不进 payload 哈希。"""
    _make_corpus(tmp_path)
    result = write_brief(root=tmp_path, reports_root=tmp_path / "reports",
                        expected_ccys=_expected(tmp_path))
    doc = json.loads((tmp_path / "reports" / "crypto_market_structure" /
                      f"brief_{result['as_of'][:10].replace('-', '')}.json").read_text(encoding="utf-8"))
    assert doc["as_of_age_hours"] > 0  # 语料是 2025 年造的，壁钟龄必然很大
    assert doc["as_of_age_hours"] == result["as_of_age_hours"]
    payload = {k: v for k, v in doc.items()
               if k not in ("payload_sha256", "generated_at", "as_of_age_hours")}
    from quantbox.core.hashing import sha256_payload

    assert sha256_payload(payload) == doc["payload_sha256"]


def test_uniformly_frozen_corpus_still_reports_aligned_inputs(tmp_path):
    """钉住已知局限：语料整份冻住时 as_of 随之后退，逐流落后全为 0。

    这正是 as_of_age_hours 存在的理由——制品内部对齐不等于语料是新的。
    """
    _make_corpus(tmp_path)
    brief = _brief(tmp_path)
    assert brief["stale_inputs"]["inputs_aligned"] is True
    result = write_brief(root=tmp_path, reports_root=tmp_path / "reports",
                        expected_ccys=_expected(tmp_path))
    assert result["as_of_age_hours"] > 36  # 语料很旧，只有壁钟龄能揭发


def test_oi_quadrant_is_display_only(tmp_path):
    _make_corpus(tmp_path)
    brief = _brief(tmp_path)
    rows = brief["oi_quadrants_display_only"]
    assert rows and rows[0]["ccy"] == "BTC"
    assert rows[0]["oi_chg_7d_pct"] > 0
    assert set(rows[0]) == {"ccy", "oi_chg_7d_pct", "price_chg_7d_pct", "quadrant", "oi_last_day"}


def test_absent_symbol_dir_is_missing_not_a_shrunken_universe(tmp_path):
    """目录整体消失 = 四条流全记 missing。这一层从现存文件反推不出来。

    审查方指出的最后一个假绿：宇宙靠文件系统推断时，删掉一个币的整个目录，
    简报只会"少一个币"，不会说少了谁。
    """
    ccys = ("BTC", "ETH", "SOL", "ADA", "XRP", "DOGE", "LTC", "BCH")
    _make_corpus(tmp_path, ccys=ccys)
    import shutil

    shutil.rmtree(tmp_path / "crypto_perp" / "okx" / "SOL-USDT-SWAP")
    # 期望集仍是消失前的 8 个：声明在先，才有"该有却没了"
    brief = build_brief(root=tmp_path, expected_ccys=ccys)
    stale = brief["stale_inputs"]
    assert stale["expected_universe"]["n_expected"] == 8
    assert stale["expected_universe"]["n_present"] == 7
    assert stale["expected_universe"]["absent_ccys"] == ["SOL"]
    gone = [m for m in stale["missing"] if m["ccy"] == "SOL"]
    assert {m["stream"] for m in gone} == set(TRACKED_STREAMS)
    assert all(m["reason"] == "symbol_dir_absent" for m in gone)
    assert stale["inputs_aligned"] is False


def test_unexpected_symbols_are_listed_but_do_not_turn_the_page_yellow(tmp_path):
    """声明宇宙之外的币照常展示、如实列出，但不参与判定。

    否则本机 11 个从来没有 OI 的展示币会让页面永久变黄，真落后反而看不见
    （上一轮遗留的"简报币集与续采清单解耦"由此闭合）。
    """
    ccys = ("BTC", "ETH", "SOL", "ADA", "XRP", "DOGE", "LTC", "BCH")
    _make_corpus(tmp_path, ccys=ccys)
    # 造一个只有 funding、没有 basis/ohlcv 的展示币（本机 BASED/CAP/... 的形态）
    extra = tmp_path / "crypto_perp" / "okx" / "ZZZ-USDT-SWAP"
    idx = pd.date_range("2025-01-01", periods=100, freq="8h")
    _atomic_write_parquet(extra / "funding.parquet",
                          pd.DataFrame({"rate": np.zeros(100), "source": "test"}, index=idx))
    brief = build_brief(root=tmp_path, expected_ccys=ccys)
    stale = brief["stale_inputs"]
    assert "ZZZ" in brief["per_symbol"], "展示币仍要展示"
    assert stale["expected_universe"]["unexpected_ccys"] == ["ZZZ"]
    assert {u["ccy"] for u in stale["unexpected"]} == {"ZZZ"}
    assert not any(m["ccy"] == "ZZZ" for m in stale["missing"])
    assert not any(s["ccy"] == "ZZZ" for s in stale["stale"])
    assert stale["inputs_aligned"] is True  # 展示币的缺口不是事故


def test_collector_status_reads_existing_artifacts(tmp_path):
    """采集器自述来自**已有**制品：manifest 的 ready/errors + rubik provenance。

    不新建控制面 schema、不改任何采集器，就能让"续采已红"在简报里可见
    （审查方要的 refresh_failed）。
    """
    ccys = ("BTC", "ETH", "SOL", "ADA", "XRP", "DOGE", "LTC", "BCH")
    _make_corpus(tmp_path, ccys=ccys)
    okx = tmp_path / "crypto_perp" / "okx"
    (okx / "BTC-USDT-SWAP" / "manifest_1h.json").write_text(json.dumps({
        "ready": True, "captured_at": "2026-08-18T00:10:00+00:00", "errors": {},
    }), encoding="utf-8")
    (okx / "ETH-USDT-SWAP" / "manifest_1h.json").write_text(json.dumps({
        "ready": False, "captured_at": "2026-08-18T00:10:00+00:00",
        "errors": {"funding": "HTTPError: 451"},
    }), encoding="utf-8")
    (okx / "rubik_oi" / "BTC" / "provenance.json").write_text(json.dumps({
        "periods": {"1D": {"updated_at": "2026-08-18T00:20:00+00:00",
                           "last": "2026-08-17 16:00:00"}},
    }), encoding="utf-8")

    status = build_brief(root=tmp_path, expected_ccys=ccys)["collector_status"]
    assert status["source"] == "existing_collector_artifacts"
    assert status["ccys_not_ready"] == ["ETH"]
    assert status["n_not_ready"] == 1
    assert status["per_ccy"]["ETH"]["perp_update"]["errors"] == ["funding"]
    assert status["per_ccy"]["BTC"]["perp_update"]["ready"] is True
    assert status["per_ccy"]["BTC"]["rubik_oi"]["last_bucket"] == "2026-08-17 16:00:00"
    # 没有 manifest 的币记 None，不假装成功
    assert status["per_ccy"]["SOL"]["perp_update"]["ready"] is None


def test_universe_and_formula_are_versioned_in_the_payload(tmp_path):
    """宇宙指纹与 z 口径都要在制品里，否则"同一已验证资产"这种话没法核。"""
    _make_corpus(tmp_path)
    payload = _brief(tmp_path)
    assert payload["universe"]["schema_version"]
    assert len(payload["universe"]["collect"]) == 35
    assert payload["stale_inputs"]["expected_universe"]["fingerprint"] == universe_fingerprint()
    formula = payload["basis_dispersion"]["z_formula"]
    assert formula["min_history_rows"] == BRIEF_MIN_HISTORY_ROWS
    assert formula["excludes_current_point"] is True and formula["ddof"] == 0
    assert "不可互换引用" in formula["note"]


def test_brief_does_not_import_the_frozen_research_shell():
    """展示模块不许 import 研究壳（裁定：披露口径差异，不复用特征函数）。

    复用会把只读展示制品绑到冻结研究壳上，以后壳一重构页面数字就跟着动；
    实测差异只有 1.08 个分位（71.98 vs 73.06），不值这个耦合。
    注释里可以指名道姓说明差异——被禁的是 import，不是提及。
    """
    import ast

    path = Path(__file__).parents[1] / "quantbox/market/crypto_market_structure_brief.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    offenders = [m for m in imported if m.startswith("quantbox.research")]
    assert offenders == [], f"展示模块不该 import 研究壳: {offenders}"
