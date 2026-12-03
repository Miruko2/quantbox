"""中证宽基指数调样事件研究：官方公告日因果口径 + 按调样日聚类。

研究假设（预注册 v1，运行结果前写死）：中证指数公布沪深300/中证500/中证1000
定期调入名单后，被动基金在生效日收盘前需要配置新样本。公告后首个可交易日开盘买入
调入股，并在生效日后的首个交易日开盘退出，可能取得相对其目标指数的净超额收益。

事件名单只接受中证指数官网 PDF，不用“当前成分倒推历史”，也不用无法证明逐日准确的
第三方历史快照。统计推断的独立单位是调样日（不是股票数）；同一调样日数百只股票先
等权聚合，再跨调样日计算 t 值和 bootstrap 区间，避免伪造样本量。官网当前可稳定核验
的连续深度不足十期，因此协议会诚实拒绝晋级，而不是用次级数据补齐后声称发现 alpha。
"""

from __future__ import annotations

import hashlib
import io
import math
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pdfplumber
import requests
from bs4 import BeautifulSoup

from quantbox.core.fees import ASHARE_FEES, FeeModel
from quantbox.core.models import Market
from quantbox.data import ashare
from quantbox.data.store import DataStore

TARGET_INDICES = ("000300", "000905", "000852")
STUDY_INDICES = TARGET_INDICES
INDEX_NAMES = {"000300": "沪深300", "000905": "中证500", "000852": "中证1000"}
BENCHMARK_SYMBOLS = {"000300": "sh000300", "000905": "sh000905", "000852": "sh000852"}
PROTOCOL_VERSION = "index-rebalance-announcement-v1"

@dataclass(frozen=True)
class OfficialPdfCycle:
    notice_id: str
    announcement_date: date
    effective_date: date
    pdf_url: str


# 只列入能从中证官方 OSS 稳定下载并逐页核验的附件。旧官网详情接口对部分年份已返回
# 空数据/WAF，宁可让“至少10个周期”硬门槛失败，也不拿第三方成分快照冒充官方历史。
_OFFICIAL_PDF_CYCLES = (
    OfficialPdfCycle(
        "20241129172348", date(2024, 11, 29), date(2024, 12, 13),
        "https://oss-ch.csindex.com.cn/notice/"
        "20241129172348-%E9%99%84%E4%BB%B6%EF%BC%9A%E9%83%A8%E5%88%86%E6%8C%87%E6%95%B0"
        "%E6%A0%B7%E6%9C%AC%E8%B0%83%E6%95%B4%E5%90%8D%E5%8D%95.pdf",
    ),
    OfficialPdfCycle(
        "20250530154409", date(2025, 5, 30), date(2025, 6, 13),
        "https://oss-ch.csindex.com.cn/notice/"
        "20250530154409-%E9%99%84%E4%BB%B6%EF%BC%9A%E9%83%A8%E5%88%86%E6%8C%87%E6%95%B0"
        "%E6%A0%B7%E6%9C%AC%E8%B0%83%E6%95%B4%E5%90%8D%E5%8D%95.pdf",
    ),
    OfficialPdfCycle(
        "20251128165753", date(2025, 11, 28), date(2025, 12, 12),
        "https://oss-ch.csindex.com.cn/notice/"
        "20251128165753-%E9%99%84%E4%BB%B6%EF%BC%9A%E9%83%A8%E5%88%86%E6%8C%87%E6%95%B0"
        "%E6%A0%B7%E6%9C%AC%E8%B0%83%E6%95%B4%E5%90%8D%E5%8D%95.pdf",
    ),
    OfficialPdfCycle(
        "20260529155822", date(2026, 5, 29), date(2026, 6, 12),
        "https://oss-ch.csindex.com.cn/notice/"
        "20260529155822-%E9%99%84%E4%BB%B6%EF%BC%9A%E9%83%A8%E5%88%86%E6%8C%87%E6%95%B0"
        "%E6%A0%B7%E6%9C%AC%E8%B0%83%E6%95%B4%E5%90%8D%E5%8D%95.pdf",
    ),
)


def _parse_effective_date(html: str) -> date:
    text = BeautifulSoup(html or "", "lxml").get_text(" ", strip=True)
    explicit = re.search(
        r"(?:于|将于|自)\s*(20\d{2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日"
        r"(?:\s*收(?:市|盘)后)?(?:\s*正式)?\s*生效",
        text,
    )
    # 2020/2021 年旧公告写法是“决定于 YYYY年M月D日 调整……样本”，该“调整日”
    # 就是实施日；只在明确出现“决定于...调整”时接受，避免误取正文其他日期。
    match = explicit or re.search(
        r"决定于\s*(20\d{2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日\s*调整",
        text,
    )
    if not match:
        raise ValueError("公告正文未找到明确生效日")
    return date(*(int(x) for x in match.groups()))


_NO_SECTION = object()


def _section_from_text(text: str):
    """从两个表格之间的标题识别研究指数；任何其他指数标题都切到 skip。"""
    compact = re.sub(r"\s+", "", text or "")
    if not compact:
        return _NO_SECTION
    headings = re.findall(
        r"((?:沪深|中证|上证)[A-ZＡ-Ｚ]?\d+)指数样本(?:股)?调整名单",
        compact,
        flags=re.IGNORECASE,
    )
    if not headings:
        return _NO_SECTION
    return {
        "沪深300": "000300",
        "中证500": "000905",
        "中证1000": "000852",
    }.get(headings[-1].upper(), "skip")


def _stock_code(cell) -> str | None:
    text = re.sub(r"\s+", "", str(cell or ""))
    return text if re.fullmatch(r"\d{6}", text) else None


def _adjustment_rows(table_rows: list[list], index_code: str) -> list[dict]:
    """解析 4 列“调出代码/名称/调入代码/名称”表；候选名单等其他表形状忽略。"""
    out = []
    for row in table_rows or []:
        if len(row) != 4:
            continue
        removed, added = _stock_code(row[0]), _stock_code(row[2])
        if removed:
            out.append({"index_code": index_code, "action": "remove", "symbol": removed})
        if added:
            out.append({"index_code": index_code, "action": "add", "symbol": added})
    return out


def parse_adjustment_html(html: str) -> list[dict]:
    """解析旧版公告正文内嵌表格（2020/2021 部分公告无 PDF 附件）。"""
    soup = BeautifulSoup(html or "", "lxml")
    parsed = []
    title_pattern = re.compile(r"(沪深300|中证500|中证1000)指数样本(?:股)?调整名单")
    for table in soup.find_all("table"):
        title_node = table.find_previous(string=title_pattern)
        if title_node is None:
            continue
        title_match = title_pattern.search(str(title_node))
        if not title_match:
            continue
        index_code = {
            "沪深300": "000300", "中证500": "000905", "中证1000": "000852",
        }[title_match.group(1)]
        rows = []
        for tr in table.find_all("tr"):
            cells = tr.find_all(["th", "td"])
            rows.append([cell.get_text(" ", strip=True) for cell in cells])
        parsed.extend(_adjustment_rows(rows, index_code))
    seen = set()
    unique = []
    for row in parsed:
        key = (row["index_code"], row["action"], row["symbol"])
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def parse_adjustment_pdf(pdf_bytes: bytes) -> list[dict]:
    """从一份官方名单 PDF 提取三大宽基调入/调出证券代码。"""
    parsed: list[dict] = []
    current_index: str | None = None
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            previous_bottom = 0.0
            for table in page.find_tables():
                top = max(float(table.bbox[1]), previous_bottom)
                between = page.crop((0, previous_bottom, page.width, top)).extract_text() or ""
                section = _section_from_text(between)
                if section is not _NO_SECTION:
                    current_index = section if section != "skip" else None
                rows = table.extract() or []
                if current_index in TARGET_INDICES:
                    parsed.extend(_adjustment_rows(rows, current_index))
                previous_bottom = float(table.bbox[3])

    # 同一附件不应重复列出相同动作；去重同时保持 PDF 顺序。
    seen = set()
    unique = []
    for row in parsed:
        key = (row["index_code"], row["action"], row["symbol"])
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def build_official_events(
    cache_dir: str | Path,
    start_year: int = 2024,
    end_year: int = 2026,
    refresh: bool = False,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """下载/缓存已核验的官方附件，返回调入调出事件表。

    年份筛选只限制固定清单，不推断“每年必有两期”。周期深度是否足够由研究硬门槛
    判断；这样旧官网资料缺口会得到 reject，而不会被第三方数据静默填平。
    """
    if start_year > end_year:
        raise ValueError("start_year 不能晚于 end_year")
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    sess = session or requests.Session()
    sess.headers.setdefault(
        "User-Agent",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/138.0 Safari/537.36",
    )
    cycles = [
        cycle for cycle in _OFFICIAL_PDF_CYCLES
        if start_year <= cycle.announcement_date.year <= end_year
    ]
    if not cycles:
        raise ValueError(
            f"{start_year}-{end_year} 没有已核验的中证官方 PDF 周期；"
            "拒绝自动改用第三方历史成分"
        )
    records = []
    for cycle in cycles:
        path = cache / f"{cycle.notice_id}.pdf"
        if refresh or not path.exists():
            response = sess.get(cycle.pdf_url, timeout=60)
            response.raise_for_status()
            path.write_bytes(response.content)
        content = path.read_bytes()
        if not content.startswith(b"%PDF"):
            raise ValueError(f"官方附件不是 PDF: {cycle.pdf_url}")
        digest = hashlib.sha256(content).hexdigest()
        cycle_rows = [{
            **row,
            "index_name": INDEX_NAMES[row["index_code"]],
            "announcement_date": pd.Timestamp(cycle.announcement_date),
            "effective_date": pd.Timestamp(cycle.effective_date),
            "cycle_id": str(cycle.effective_date),
            "notice_id": cycle.notice_id,
            "source_url": cycle.pdf_url,
            "source_pdf_url": cycle.pdf_url,
            "source_sha256": digest,
            "membership_source": "csi_official_pdf",
        } for row in parse_adjustment_pdf(content) if row["index_code"] in STUDY_INDICES]
        frame = pd.DataFrame(cycle_rows).drop_duplicates(
            subset=["index_code", "action", "symbol"]
        )
        if frame.empty:
            raise ValueError(f"官方附件 {cycle.notice_id} 未解析出三大宽基调整名单")
        for index_code, group in frame.groupby("index_code"):
            counts = group["action"].value_counts().to_dict()
            if counts.get("add", 0) != counts.get("remove", 0):
                raise ValueError(
                    f"官方附件 {cycle.notice_id}/{index_code} 调入调出不平: {counts}"
                )
        present = set(frame["index_code"])
        if present != set(STUDY_INDICES):
            raise ValueError(
                f"官方附件 {cycle.notice_id} 指数不完整: "
                f"present={sorted(present)}, expected={sorted(STUDY_INDICES)}"
            )
        records.extend(frame.to_dict("records"))

    events = pd.DataFrame(records)
    if events.empty:
        raise ValueError("官方调样事件为空")
    return events.sort_values(
        ["effective_date", "index_code", "action", "symbol"]
    ).reset_index(drop=True)


def _next_open_row(
    df: pd.DataFrame,
    after: pd.Timestamp,
    *,
    inclusive: bool = False,
):
    if df is None or df.empty or "open" not in df:
        return None
    idx = pd.DatetimeIndex(df.index)
    pos = int(idx.searchsorted(
        pd.Timestamp(after), side="left" if inclusive else "right",
    ))
    if pos >= len(idx):
        return None
    value = float(df["open"].iloc[pos])
    if not np.isfinite(value) or value <= 0:
        return None
    return idx[pos], value


def _net_round_trip_return(entry_open: float, exit_open: float, fees: FeeModel) -> float:
    slip = fees.slippage_bps / 10_000
    buy_px = entry_open * (1 + slip)
    sell_px = exit_open * (1 - slip)
    # 大额指数调样组合按比例费率，不把单笔最低5元错误套在单位名义本金上。
    buy_cash = buy_px * (1 + fees.commission_rate)
    sell_cash = sell_px * (1 - fees.commission_rate - fees.stamp_tax_sell)
    return sell_cash / buy_cash - 1


def _cluster_summary(observations: pd.DataFrame) -> dict:
    """先按调样日等权聚合，再以周期均值做 t 检验/bootstrap（主推断口径）。"""
    if observations.empty:
        return {
            "n_events": 0, "n_cycles": 0, "mean_net_excess": None,
            "median_net_excess": None, "positive_cycle_rate": None,
            "cluster_t": None, "bootstrap_ci95": [None, None],
        }
    cycles = observations.groupby("cycle_id", sort=True)["net_excess_return"].mean()
    n = len(cycles)
    mean = float(cycles.mean())
    std = float(cycles.std(ddof=1)) if n > 1 else float("nan")
    t_stat = mean / (std / math.sqrt(n)) if n > 1 and std > 0 else None
    rng = np.random.default_rng(42)
    if n > 1:
        draws = rng.choice(cycles.to_numpy(), size=(10_000, n), replace=True).mean(axis=1)
        ci = [float(x) for x in np.quantile(draws, [0.025, 0.975])]
    else:
        ci = [None, None]
    return {
        "n_events": int(len(observations)),
        "n_cycles": int(n),
        "mean_net_excess": round(mean, 6),
        "median_net_excess": round(float(cycles.median()), 6),
        "positive_cycle_rate": round(float((cycles > 0).mean()), 4),
        "cluster_t": round(float(t_stat), 3) if t_stat is not None else None,
        "bootstrap_ci95": [round(x, 6) if x is not None else None for x in ci],
    }


def evaluate_index_rebalance(
    events: pd.DataFrame,
    store: DataStore | None = None,
    benchmark_loader: Callable[[str], pd.DataFrame] | None = None,
    fees: FeeModel = ASHARE_FEES,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """执行预注册公告->生效事件研究；返回报告、股票观察、调样日聚类表。"""
    adds = events[events["action"] == "add"].copy()
    data_store = store or DataStore()
    load_benchmark = benchmark_loader or (
        lambda symbol: ashare.fetch_index_daily(symbol, bars=3000)
    )
    benchmarks = {
        code: load_benchmark(symbol) for code, symbol in BENCHMARK_SYMBOLS.items()
        if code in set(adds["index_code"])
    }

    observations = []
    missing_price = 0
    missing_benchmark = 0
    for row in adds.itertuples(index=False):
        prices = data_store.load(Market.ASHARE, str(row.symbol), "1d")
        entry = _next_open_row(prices, pd.Timestamp(row.announcement_date))
        exit_ = _next_open_row(prices, pd.Timestamp(row.effective_date))
        if entry is None or exit_ is None or entry[0] >= pd.Timestamp(row.effective_date) or exit_[0] <= entry[0]:
            missing_price += 1
            continue
        benchmark = benchmarks.get(str(row.index_code))
        bench_entry = _next_open_row(benchmark, entry[0], inclusive=True)
        bench_exit = _next_open_row(benchmark, exit_[0], inclusive=True)
        if (
            bench_entry is None or bench_exit is None
            or bench_entry[0] != entry[0] or bench_exit[0] != exit_[0]
        ):
            missing_benchmark += 1
            continue
        stock_net = _net_round_trip_return(entry[1], exit_[1], fees)
        bench_return = bench_exit[1] / bench_entry[1] - 1
        observations.append({
            "cycle_id": str(row.cycle_id),
            "announcement_date": str(pd.Timestamp(row.announcement_date).date()),
            "effective_date": str(pd.Timestamp(row.effective_date).date()),
            "index_code": str(row.index_code),
            "index_name": INDEX_NAMES[str(row.index_code)],
            "symbol": str(row.symbol),
            "entry_date": str(entry[0].date()),
            "exit_date": str(exit_[0].date()),
            "holding_days": int((exit_[0] - entry[0]).days),
            "stock_net_return": stock_net,
            "benchmark_return": bench_return,
            "net_excess_return": stock_net - bench_return,
            "source_url": str(row.source_url),
        })

    obs = pd.DataFrame(observations)
    if obs.empty:
        raise ValueError("无可评估的指数调样调入事件")
    cycle_table = (
        obs.groupby("cycle_id", sort=True)
        .agg(
            n_events=("symbol", "size"),
            mean_net_excess=("net_excess_return", "mean"),
            median_net_excess=("net_excess_return", "median"),
            positive_event_rate=("net_excess_return", lambda x: float((x > 0).mean())),
        )
        .reset_index()
    )

    primary = _cluster_summary(obs)
    by_index = {
        code: _cluster_summary(group)
        for code, group in obs.groupby("index_code", sort=True)
    }
    positive_indices = sum(
        1 for summary in by_index.values()
        if (summary.get("mean_net_excess") or 0) > 0
    )
    coverage = len(obs) / len(adds) if len(adds) else 0.0
    ci_low = primary["bootstrap_ci95"][0]
    gates = {
        "at_least_10_cycles": primary["n_cycles"] >= 10,
        "coverage_at_least_70pct": coverage >= 0.70,
        "cycle_mean_positive": (primary["mean_net_excess"] or 0) > 0,
        "cluster_t_at_least_2": (primary["cluster_t"] or -999) >= 2.0,
        "bootstrap_ci_low_positive": ci_low is not None and ci_low > 0,
        "positive_cycle_rate_at_least_60pct": (primary["positive_cycle_rate"] or 0) >= 0.60,
        "at_least_2_indices_positive": positive_indices >= 2,
    }
    passed = all(gates.values())
    failed_gates = [name for name, ok in gates.items() if not ok]
    source_cycle_ids = sorted(str(x) for x in events["cycle_id"].unique())
    report = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol": {
            "universe": "CSI regular additions for 000300/000905/000852, official-PDF-only cycles",
            "source_cycles": source_cycle_ids,
            "entry": "first stock open strictly after official announcement date",
            "exit": "first stock open strictly after effective date (captures effective-close flow)",
            "benchmark": "same target index, matched to actual stock entry/exit dates",
            "costs": {
                "commission_rate": fees.commission_rate,
                "stamp_tax_sell": fees.stamp_tax_sell,
                "slippage_bps_each_side": fees.slippage_bps,
            },
            "inference": "equal-weight stocks within effective date, then t/bootstrap across dates",
            "bootstrap_seed": 42,
            "bootstrap_draws": 10_000,
            "note": "research-only evidence; never consumes or substitutes the champion holdout",
        },
        "source": {
            "announcement_dates": "fixed from the corresponding CSI official announcements",
            "membership_history": "CSI official rebalance-list PDFs only",
            "official_pdf_crosscheck": "each cached file is parsed directly and pinned by SHA-256",
            "official_only": True,
            "known_gap": (
                "the current official archive path does not provide ten stably retrievable cycles; "
                "third-party snapshots are intentionally not used to fill the gap"
            ),
        },
        "coverage": {
            "official_add_events": int(len(adds)),
            "evaluated_events": int(len(obs)),
            "rate": round(float(coverage), 4),
            "missing_price": int(missing_price),
            "missing_benchmark": int(missing_benchmark),
        },
        "primary_clustered_by_effective_date": primary,
        "by_index_exploratory": by_index,
        "hard_gate": gates,
        "failed_gates": failed_gates,
        "verdict": "promising_research_only" if passed else "reject",
        "verdict_reason": (
            "跨调样日、成本后、指数相对超额全部预注册门槛通过；仍非冠军，需新增未来周期确认"
            if passed else
            (
                f"官方可核验周期仅 {primary['n_cycles']} 个，少于预注册的 10 个独立周期；"
                "证据深度不足，不建策略、不消费 holdout、不启动近实盘工程"
                if not gates["at_least_10_cycles"] else
                "至少一项预注册稳健性门槛未通过；不建策略、不消费 holdout、不启动近实盘工程"
            )
        ),
    }
    return report, obs, cycle_table
