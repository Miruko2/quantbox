import pandas as pd
import pytest

from quantbox.research import index_rebalance as ir


def test_effective_date_is_parsed_from_official_wording():
    html = "<p>本次调整于2025年6月13日收市后生效。</p>"
    assert str(ir._parse_effective_date(html)) == "2025-06-13"
    old_html = "<p>中证指数有限公司决定于2020年12月14日调整沪深300等指数样本。</p>"
    assert str(ir._parse_effective_date(old_html)) == "2020-12-14"
    close_html = "<p>决定调整相关指数样本，于2021年6月11日收盘后生效。</p>"
    assert str(ir._parse_effective_date(close_html)) == "2021-06-11"
    since_html = "<p>决定调整相关指数样本，自2021年12月10日收市后生效。</p>"
    assert str(ir._parse_effective_date(since_html)) == "2021-12-10"


def test_section_detection_ignores_stock_codes_and_a_series():
    assert ir._section_from_text("沪深300指数样本调整名单") == "000300"
    assert ir._section_from_text("中证500指数样本调整名单") == "000905"
    assert ir._section_from_text("中证1000指数样本调整名单") == "000852"
    assert ir._section_from_text("中证A500指数样本调整名单") == "skip"
    assert ir._section_from_text("中证2000指数样本调整名单") == "skip"
    assert ir._section_from_text("证券代码 000300") is ir._NO_SECTION


def test_adjustment_table_extracts_only_six_digit_codes():
    rows = [
        ["调出名单", None, "调入名单", None],
        ["证券代码", "证券名称", "证券代码", "证券名称"],
        ["002007", "华兰生物", "001391", "国货航"],
        ["bad", "x", "600001", "y"],
    ]
    out = ir._adjustment_rows(rows, "000300")
    assert out == [
        {"index_code": "000300", "action": "remove", "symbol": "002007"},
        {"index_code": "000300", "action": "add", "symbol": "001391"},
        {"index_code": "000300", "action": "add", "symbol": "600001"},
    ]


def test_old_inline_html_adjustment_table_is_supported():
    html = """
    <p>沪深300指数样本调整名单：</p>
    <table>
      <tr><th>调出名单</th><th></th><th>调入名单</th><th></th></tr>
      <tr><th>证券代码</th><th>证券名称</th><th>证券代码</th><th>证券名称</th></tr>
      <tr><td>000709</td><td>河钢股份</td><td>002049</td><td>紫光国微</td></tr>
    </table>
    """
    assert ir.parse_adjustment_html(html) == [
        {"index_code": "000300", "action": "remove", "symbol": "000709"},
        {"index_code": "000300", "action": "add", "symbol": "002049"},
    ]


def test_cluster_summary_gives_each_rebalance_date_equal_inference_weight():
    # 第一周期100只股票全+1%，第二周期1只股票-1%。股票级均值接近+1%，但真正的
    # 独立样本只有两个调样日，周期等权后的主均值必须是0，不能制造虚假显著性。
    obs = pd.DataFrame({
        "cycle_id": ["2024-06-17"] * 100 + ["2024-12-16"],
        "net_excess_return": [0.01] * 100 + [-0.01],
    })
    summary = ir._cluster_summary(obs)
    assert summary["n_events"] == 101
    assert summary["n_cycles"] == 2
    assert summary["mean_net_excess"] == 0.0
    assert summary["positive_cycle_rate"] == 0.5


def test_next_open_row_supports_exact_date_without_nanosecond_hack():
    frame = pd.DataFrame(
        {"open": [10.0, 11.0]},
        index=pd.to_datetime(["2025-06-03", "2025-06-04"]).astype("datetime64[s]"),
    )
    exact = ir._next_open_row(frame, pd.Timestamp("2025-06-03"), inclusive=True)
    following = ir._next_open_row(frame, pd.Timestamp("2025-06-03"))
    assert exact == (pd.Timestamp("2025-06-03"), 10.0)
    assert following == (pd.Timestamp("2025-06-04"), 11.0)


def test_official_builder_uses_pdf_rows_and_never_third_party(tmp_path, monkeypatch):
    cycle = ir.OfficialPdfCycle(
        "fixture", ir.date(2025, 5, 30), ir.date(2025, 6, 13),
        "https://official.example/rebalance.pdf",
    )
    monkeypatch.setattr(ir, "_OFFICIAL_PDF_CYCLES", (cycle,))
    rows = []
    for index_code in ir.STUDY_INDICES:
        rows.extend([
            {"index_code": index_code, "action": "remove", "symbol": "000001"},
            {"index_code": index_code, "action": "add", "symbol": "000002"},
        ])
    monkeypatch.setattr(ir, "parse_adjustment_pdf", lambda _: rows)

    class Response:
        content = b"%PDF-fixture"

        @staticmethod
        def raise_for_status():
            return None

    class Session:
        def __init__(self):
            self.headers = {}

        @staticmethod
        def get(url, timeout):
            assert url == cycle.pdf_url
            assert timeout == 60
            return Response()

    events = ir.build_official_events(
        tmp_path, start_year=2025, end_year=2025, session=Session(),
    )
    assert len(events) == 6
    assert set(events["membership_source"]) == {"csi_official_pdf"}
    assert set(events["source_pdf_url"]) == {cycle.pdf_url}


def test_official_builder_rejects_years_without_verified_pdfs(tmp_path, monkeypatch):
    monkeypatch.setattr(ir, "_OFFICIAL_PDF_CYCLES", ())
    with pytest.raises(ValueError, match="拒绝自动改用第三方历史成分"):
        ir.build_official_events(tmp_path, start_year=2020, end_year=2021)
