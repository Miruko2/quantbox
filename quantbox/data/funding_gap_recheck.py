"""已登记 funding 空洞的季度复检探针：fail-closed 到人工，绝不自动改登记。

存在理由（§8.6 教训 3 / v2.25 缺陷 1）：已登记空洞在质量检查里是**永久免检**的，
而一次本机代理抖动曾差点被登记成"官方数据事实"。凡"登记后不再检查"的机制都
需要人工核实闸——本探针就是那道闸的采样端。

判定口径：
- 对每个已登记空洞，抽样若干天打官方 CDN swaprate 日 ZIP：404 = 仍空；
  能解析出结算行 = **官方开始有数据**，标红交人工（可能该缩窄/撤销登记）。
- 对 REST funding-rate-history 只需一次询问：`after=<空洞右沿>` 返回"早于
  右沿"的最新行，若其时间戳落进空洞 = 标红。
- 任何网络/解析异常 = inconclusive，同样不给绿（宁可让人工白看一次）。
- **本模块只读官方端点 + 写报告，绝不修改 funding_known_gaps.json**。
"""

from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from quantbox.data.perpetual import (
    _atomic_write_json,
    _utc_iso,
    okx_cdn_swaprate_url,
    parse_okx_cdn_swaprate_zip,
)
from quantbox.paths import DATA_DIR, REPORTS_DIR

SCHEMA_VERSION = 1
RECHECK_USER_AGENT = "Mozilla/5.0 (compatible; quantbox-gap-recheck/1.0)"
FUNDING_HISTORY_URL = "https://www.okx.com/api/v5/public/funding-rate-history"
DEFAULT_SAMPLE_DAYS = 6


def _default_http_get(url: str) -> bytes:
    req = Request(url, headers={"User-Agent": RECHECK_USER_AGENT})
    with urlopen(req, timeout=30.0) as resp:
        return resp.read()


def _default_fetch_json(url: str, params: dict) -> dict:
    req = Request(
        url + "?" + urlencode(params),
        headers={"User-Agent": RECHECK_USER_AGENT, "Accept": "application/json"},
    )
    with urlopen(req, timeout=30.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_registered_gaps(root: str | Path = DATA_DIR) -> list[dict]:
    """收集全部已登记空洞（只读）。inst 目录名即 instId。"""
    found: list[dict] = []
    base = Path(root) / "crypto_perp" / "okx"
    if not base.exists():
        return found
    for path in sorted(base.glob("*/funding_known_gaps.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        gaps = data.get("gaps") if isinstance(data, dict) else data
        if not isinstance(gaps, list):
            raise ValueError(f"funding_known_gaps.json 格式无效: {path}")
        for gap in gaps:
            found.append({
                "inst_id": path.parent.name,
                "after": str(gap.get("after")),
                "before": str(gap.get("before")),
                "reason": str(gap.get("reason") or ""),
                "registry_path": str(path),
            })
    return found


def _sample_days(after: pd.Timestamp, before: pd.Timestamp, n: int) -> list[date]:
    """空洞内部均匀抽样 n 个自然日（不含两个边沿日，边沿本来就有数据）。"""
    start = (after + pd.Timedelta(days=1)).normalize()
    end = (before - pd.Timedelta(days=1)).normalize()
    if end < start:
        return []
    total = (end - start).days
    if total <= 0:
        return [start.date()]
    count = max(1, min(n, total + 1))
    step = total / max(1, count - 1) if count > 1 else 0
    days = sorted({(start + pd.Timedelta(days=round(i * step))).date() for i in range(count)})
    return [d if isinstance(d, date) else d for d in days]


def recheck_gap(
    gap: dict,
    *,
    sample_days: int = DEFAULT_SAMPLE_DAYS,
    http_get: Callable[[str], bytes] | None = None,
    fetch_json: Callable[[str, dict], dict] | None = None,
    sleep_s: float = 0.1,
) -> dict:
    """复检一个空洞。verdict ∈ still_empty | data_found | inconclusive。"""
    getter = http_get or _default_http_get
    fetcher = fetch_json or _default_fetch_json
    inst_id = str(gap["inst_id"])
    after_ts = pd.Timestamp(gap["after"])
    before_ts = pd.Timestamp(gap["before"])
    findings: list[dict] = []
    inconclusive: list[dict] = []

    for day in _sample_days(after_ts, before_ts, sample_days):
        url = okx_cdn_swaprate_url(inst_id, day)
        try:
            payload = getter(url)
            frame = parse_okx_cdn_swaprate_zip(payload)
            findings.append({
                "path": "cdn", "day": day.isoformat(), "rows": int(len(frame)), "url": url,
            })
        except HTTPError as exc:
            if exc.code != 404:
                inconclusive.append({"path": "cdn", "day": day.isoformat(), "error": f"HTTP {exc.code}"})
        except Exception as exc:
            inconclusive.append({
                "path": "cdn", "day": day.isoformat(),
                "error": f"{type(exc).__name__}: {str(exc)[:160]}",
            })
        if sleep_s > 0:
            time.sleep(sleep_s)

    # REST：向右沿要"更早"的最新行，落进空洞即数据出现。
    before_ms = int(before_ts.tz_localize("UTC").value // 1_000_000)
    after_ms = int(after_ts.tz_localize("UTC").value // 1_000_000)
    try:
        payload = fetcher(FUNDING_HISTORY_URL, {
            "instId": inst_id, "after": str(before_ms), "limit": "100",
        })
        if payload.get("code") not in (None, "0", 0):
            inconclusive.append({"path": "rest", "error": f"code={payload.get('code')} {payload.get('msg')}"})
        else:
            inside = [
                int(row.get("fundingTime"))
                for row in payload.get("data") or []
                if str(row.get("fundingTime") or "").isdigit()
                and after_ms < int(row["fundingTime"]) < before_ms
            ]
            if inside:
                findings.append({
                    "path": "rest", "rows_inside_gap": len(inside),
                    "newest_inside": str(pd.Timestamp(max(inside), unit="ms", tz="UTC").tz_localize(None)),
                })
    except Exception as exc:
        inconclusive.append({"path": "rest", "error": f"{type(exc).__name__}: {str(exc)[:160]}"})

    if findings:
        verdict = "data_found"
    elif inconclusive:
        verdict = "inconclusive"
    else:
        verdict = "still_empty"
    return {
        "inst_id": inst_id,
        "after": str(gap["after"]),
        "before": str(gap["before"]),
        "reason": gap.get("reason", ""),
        "verdict": verdict,
        "findings": findings,
        "inconclusive": inconclusive,
    }


def recheck_all_gaps(
    root: str | Path = DATA_DIR,
    *,
    reports_root: str | Path = REPORTS_DIR,
    sample_days: int = DEFAULT_SAMPLE_DAYS,
    http_get: Callable[[str], bytes] | None = None,
    fetch_json: Callable[[str, dict], dict] | None = None,
    sleep_s: float = 0.1,
) -> dict:
    """复检全部登记空洞并落报告。passed = 全部 still_empty。"""
    gaps = list_registered_gaps(root)
    results = [
        recheck_gap(
            gap, sample_days=sample_days,
            http_get=http_get, fetch_json=fetch_json, sleep_s=sleep_s,
        )
        for gap in gaps
    ]
    verdicts = [r["verdict"] for r in results]
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _utc_iso(),
        "gaps_checked": len(results),
        "data_found": sum(1 for v in verdicts if v == "data_found"),
        "inconclusive": sum(1 for v in verdicts if v == "inconclusive"),
        "still_empty": sum(1 for v in verdicts if v == "still_empty"),
        "passed": bool(results) and all(v == "still_empty" for v in verdicts),
        "note": (
            "data_found/inconclusive 一律交人工复核；本探针绝不修改 "
            "funding_known_gaps.json（登记变更必须人工走 register-funding-gap）"
        ),
        "results": results,
    }
    out_dir = Path(reports_root) / "funding_gap_recheck"
    out_path = out_dir / f"recheck_{pd.Timestamp.now(tz='UTC').strftime('%Y%m%d')}.json"
    _atomic_write_json(out_path, report)
    report["report_path"] = str(out_path)
    return report
