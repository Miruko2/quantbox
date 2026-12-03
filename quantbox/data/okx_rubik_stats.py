"""OKX rubik 合约持仓/流向统计采集：多空人数比 + taker 主动买卖量。

与 okx_rubik_oi.py 同族：第一方、滑动保留期、增量可续传、ccy 级聚合。
只访问公共数据，不读取账户、不下单。

实测保留期（2026-08-19 探针，见提案 §41.2）：两个端点与 OI **完全同构**——
1D 在 180 天可用 / 270 天起 `Illegal time range`；1H 在 30 天可用 / 45 天起
非法；5m 仅 ~2 天；单响应 720 行封顶。OKX 无归档，停采即永久流失。
采集 1D+1H（与 OI 相同的取舍：5m 保留期太短且无消费方）。

行形状（实测）：
- long_short: [ts, ratio]（多空人数比，无量纲）
- taker_volume: [ts, sellVol, buyVol]（instType=CONTRACTS；数值按端点原值
  落盘，不做单位换算——换算口径属于消费方）
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Callable
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from quantbox.data.okx_rate_limit import RUBIK_THROTTLE, fetch_with_retry
from quantbox.data.perpetual import (
    _atomic_write_json,
    _atomic_write_parquet,
    _load_frame,
    _merge_frames,
    _utc_iso,
)
from quantbox.paths import DATA_DIR

SCHEMA_VERSION = 1
RUBIK_STATS_USER_AGENT = "Mozilla/5.0 (compatible; quantbox-rubik-stats/1.0)"
RUBIK_STATS_MEASURED_RETENTION_DAYS = {"1D": 180, "1H": 30, "5m": 2}
RUBIK_STATS_MEASURED_AT = "2026-08-19"

STAT_KINDS: dict[str, dict] = {
    "long_short": {
        "url": "https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio",
        "extra_params": {},
        "columns": ["long_short_ratio"],
        "min_row_len": 2,
        "source_name": "okx_rubik_contracts_long_short_account_ratio",
    },
    "taker_volume": {
        "url": "https://www.okx.com/api/v5/rubik/stat/taker-volume",
        "extra_params": {"instType": "CONTRACTS"},
        "columns": ["taker_sell_vol", "taker_buy_vol"],
        "min_row_len": 3,
        "source_name": "okx_rubik_taker_volume_contracts",
    },
}

_PERIOD_MS = {"5m": 5 * 60_000, "1H": 3_600_000, "1D": 86_400_000}
# 与 OI 采集器同一预算：绕开单响应 720 行封顶，行数留余量。
_CHUNK_ROWS = {"5m": 600, "1H": 650, "1D": 180}
_CCY_RE = re.compile(r"^[A-Z0-9]{1,10}$")


def rubik_stats_dir(root: str | Path, kind: str, ccy: str) -> Path:
    return Path(root) / "crypto_perp" / "okx" / f"rubik_{kind}" / ccy.upper()


def _validate_kind(kind: str) -> dict:
    if kind not in STAT_KINDS:
        raise ValueError(f"kind 只能是 {'|'.join(STAT_KINDS)}，收到: {kind!r}")
    return STAT_KINDS[kind]


def _validate_period(period: str) -> None:
    if period not in _PERIOD_MS:
        raise ValueError(f"period 只能是 {'|'.join(_PERIOD_MS)}，收到: {period!r}")


def _validate_ccy(ccy: str) -> str:
    text = ccy.strip().upper()
    if not _CCY_RE.match(text):
        raise ValueError(f"ccy 必须是基础币代码（如 BTC），收到: {ccy!r}")
    return text


def _default_fetch_json(url: str, params: dict) -> dict:
    """真实网络取数：请求级节流 + 确认限流才重试（与 OI 采集器共用同一节流器）。

    本采集器的请求量是 OI 的两倍（35 币 × 2 kind × 2 周期 = 140 个），
    2026-08-20 实测同样被 429 成片拒绝，`rubik_long_short/` 只落了 26 个币。
    """
    def _call() -> dict:
        RUBIK_THROTTLE.wait()
        req = Request(
            url + "?" + urlencode(params),
            headers={"User-Agent": RUBIK_STATS_USER_AGENT, "Accept": "application/json"},
        )
        with urlopen(req, timeout=30.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    return fetch_with_retry(_call)


def fetch_rubik_stat(
    kind: str,
    ccy: str,
    *,
    begin_ms: int,
    end_ms: int,
    period: str,
    fetch_json: Callable[[str, dict], dict] | None = None,
    max_requests: int = 60,
    sleep_s: float = 0.2,
) -> pd.DataFrame:
    """取 [begin_ms, end_ms] 内的统计行，升序、去重、fail-closed。"""
    spec = _validate_kind(kind)
    _validate_period(period)
    ccy = _validate_ccy(ccy)
    fetch = fetch_json or _default_fetch_json
    if end_ms <= begin_ms:
        raise ValueError("end_ms 必须晚于 begin_ms")

    n_cols = len(spec["columns"])
    period_ms = _PERIOD_MS[period]
    chunk_ms = _CHUNK_ROWS[period] * period_ms
    records: dict[int, tuple] = {}
    cursor = begin_ms
    requests = 0
    while cursor <= end_ms:
        window_end = min(cursor + chunk_ms - 1, end_ms)
        payload = fetch(spec["url"], {
            "ccy": ccy, "period": period,
            "begin": cursor, "end": window_end,
            **spec["extra_params"],
        })
        requests += 1
        if payload.get("code") not in (None, "0", 0):
            raise ValueError(
                f"rubik {kind} 端点返回错误: {payload.get('code')} {payload.get('msg')}"
            )
        for row in payload.get("data") or []:
            if not isinstance(row, (list, tuple)) or len(row) < spec["min_row_len"]:
                raise ValueError(f"rubik {kind} 行格式异常: {row!r}")
            ts = int(row[0])
            values = tuple(float(v) for v in row[1:1 + n_cols])
            if not (begin_ms <= ts <= end_ms):
                continue
            for value in values:
                if value != value or abs(value) == float("inf") or value < 0:
                    raise ValueError(f"rubik {kind} 行含非有限或负值: {row!r}")
            records[ts] = values
        if window_end >= end_ms or requests >= max_requests:
            break
        cursor = window_end + 1
        if sleep_s > 0:
            time.sleep(sleep_s)
    if not records:
        return pd.DataFrame(columns=spec["columns"])
    index = pd.DatetimeIndex(
        [pd.Timestamp(ts, unit="ms", tz="UTC").tz_localize(None) for ts in sorted(records)]
    )
    return pd.DataFrame(
        [records[ts] for ts in sorted(records)], index=index, columns=spec["columns"],
    )


def update_rubik_stat(
    kind: str,
    ccy: str,
    *,
    period: str = "1D",
    root: str | Path = DATA_DIR,
    begin: str | None = None,
    fetch_json: Callable[[str, dict], dict] | None = None,
    now_ms: int | None = None,
    sleep_s: float = 0.2,
) -> dict:
    """增量更新一个 kind/ccy/period，写 parquet + 溯源 JSON。

    begin 缺省时按实测保留期回看（首次运行即尽 salvage 之责）；已有历史时
    只拉尾部，固定重拉最后 2 个周期以吸收端点对在途行的修订（与 OI 同口径）。
    """
    spec = _validate_kind(kind)
    _validate_period(period)
    ccy = _validate_ccy(ccy)
    now = now_ms if now_ms is not None else int(time.time() * 1000)
    folder = rubik_stats_dir(root, kind, ccy)
    frame_path = folder / f"{kind}_{period}.parquet"
    existing = _load_frame(frame_path)

    if begin is not None:
        begin_ms = int(pd.Timestamp(begin, tz="UTC").value // 1_000_000)
    elif existing.empty:
        lookback_days = RUBIK_STATS_MEASURED_RETENTION_DAYS[period] + 5
        begin_ms = now - lookback_days * 86_400_000
    else:
        period_ms = _PERIOD_MS[period]
        begin_ms = max(
            0,
            int(pd.Timestamp(existing.index[-1]).value // 1_000_000) - 2 * period_ms,
        )

    fresh = fetch_rubik_stat(
        kind, ccy, begin_ms=begin_ms, end_ms=now, period=period,
        fetch_json=fetch_json, sleep_s=sleep_s,
    )
    merged = _merge_frames(existing, fresh)  # 新值覆盖同时间戳旧值
    if merged.empty:
        raise ValueError(f"{kind} {ccy} {period} 窗口内无任何行（保留期外？）")
    if not merged[spec["columns"]].map(lambda v: v == v).all().all():
        raise ValueError(f"{kind} {ccy} {period} 合并后含非有限值")
    _atomic_write_parquet(frame_path, merged)

    provenance_path = folder / "provenance.json"
    provenance = {}
    if provenance_path.exists():
        loaded = json.loads(provenance_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            provenance = loaded
    periods = provenance.get("periods") if isinstance(provenance.get("periods"), dict) else {}
    periods[period] = {
        "rows": int(len(merged)),
        "first": str(merged.index[0]),
        "last": str(merged.index[-1]),
        "updated_at": _utc_iso(),
    }
    provenance.update({
        "schema_version": SCHEMA_VERSION,
        "trust_mode": "okx_public_rubik",
        "exchange": "okx",
        "ccy": ccy,
        "kind": kind,
        "source_name": spec["source_name"],
        "source_url": spec["url"],
        "periods": periods,
        "measured_retention_days": dict(RUBIK_STATS_MEASURED_RETENTION_DAYS),
        "measured_retention_at": RUBIK_STATS_MEASURED_AT,
        "note": (
            "ccy级聚合；OKX无官方归档，停采即永久流失；保留期外缺口不插值；"
            "taker_volume 为端点原值未换算，列序=[sell,buy]（实测 2026-08-19）"
        ),
    })
    _atomic_write_json(provenance_path, provenance)

    return {
        "ready": True,
        "kind": kind,
        "ccy": ccy,
        "period": period,
        "rows": int(len(merged)),
        "new_rows": int(len(fresh)),
        "first": str(merged.index[0]),
        "last": str(merged.index[-1]),
        "folder": str(folder),
    }


def update_rubik_stats_many(
    ccys: list[str] | str,
    *,
    kinds: list[str] | str = ("long_short", "taker_volume"),
    periods: list[str] | str = ("1D", "1H"),
    root: str | Path = DATA_DIR,
    fetch_json: Callable[[str, dict], dict] | None = None,
    now_ms: int | None = None,
    sleep_s: float = 0.2,
) -> list[dict]:
    """批量更新；单项失败不中断其余，失败项带 error 字段返回。"""
    if isinstance(ccys, str):
        ccys = [item for item in ccys.split(",") if item.strip()]
    if isinstance(kinds, str):
        kinds = [item for item in kinds.split(",") if item.strip()]
    if isinstance(periods, str):
        periods = [item for item in periods.split(",") if item.strip()]
    results: list[dict] = []
    for ccy in ccys:
        for kind in kinds:
            for period in periods:
                try:
                    results.append(update_rubik_stat(
                        kind, ccy, period=period, root=root,
                        fetch_json=fetch_json, now_ms=now_ms, sleep_s=sleep_s,
                    ))
                except Exception as exc:  # 单项失败继续，调用方按 ready 分流
                    results.append({
                        "ready": False,
                        "kind": str(kind),
                        "ccy": str(ccy),
                        "period": str(period),
                        "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                    })
    return results
