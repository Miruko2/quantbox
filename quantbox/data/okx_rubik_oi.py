"""OKX rubik 合约 OI（持仓量）历史采集：第一方、滑动保留期、增量可续传。

只访问交易所公共数据，不读取账户、不下单。与 perpetual.py 的 inst 级数据不同，
本数据是 **ccy 级聚合**（该币全部 USDT/USD 保证金永续合并），单位 USD，
来自 /api/v5/rubik/stat/contracts/open-interest-volume。

实测保留期（2026-08-17 探针，见提案 §30）：1D≈180 天 / 1H≈30 天 / 5m≈2 天。
OKX 对这段历史**没有任何官方归档**，停止续采即永久流失——这是本模块存在的
理由：先把还来得及抢救的历史落盘，然后定期追加。

口径注意：
- 行情端点按 [ts, oi_usd, vol_usd] 返回，**新行在前**；本模块统一转成升序。
- 保留期边界附近的行（当日在途的 1D 行、当前小时的 1H 行）会随后被端点修订，
  因此增量刷新固定重拉尾部 2 个周期的重叠区，合并时新值覆盖旧值。
- 保留期之外的历史（含 2026-02-18 之前的 1D）在本端点上是拿不到的；缺口不做
  插值，研究侧使用时按"无观测"处理，与 funding 空洞同一纪律。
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
RUBIK_OI_SOURCE_NAME = "okx_rubik_contracts_open_interest_volume"
RUBIK_OI_SOURCE_URL = (
    "https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-volume"
)
RUBIK_OI_USER_AGENT = "Mozilla/5.0 (compatible; quantbox-rubik-oi/1.0)"
RUBIK_OI_MEASURED_RETENTION_DAYS = {"1D": 180, "1H": 30, "5m": 2}
RUBIK_OI_MEASURED_AT = "2026-08-17"
OI_COLUMNS = ["open_interest_usd", "volume_usd"]

_PERIOD_MS = {"5m": 5 * 60_000, "1H": 3_600_000, "1D": 86_400_000}
# 单次响应行数上限按 720（1H 实测封顶）预算；分块行数留 10% 余量。
_CHUNK_ROWS = {"5m": 600, "1H": 650, "1D": 180}
_CCY_RE = re.compile(r"^[A-Z0-9]{1,10}$")


def rubik_oi_dir(root: str | Path, ccy: str) -> Path:
    return Path(root) / "crypto_perp" / "okx" / "rubik_oi" / ccy.upper()


def _default_fetch_json(params: dict) -> dict:
    """真实网络取数：**请求级**节流 + 确认限流才重试（见 okx_rate_limit 模块）。

    节流刻意挂在这里而不是 `fetch_rubik_oi` 的分窗循环里：增量刷新每币每周期只有
    一个窗，循环里的 `sleep_s` 因此从不生效，35 币 × 2 周期是背靠背 70 个请求
    （2026-08-20 实测 4 秒打完并被 429 拒）。测试注入自己的 `fetch_json`，
    不经过这里，所以既不休眠也不重试。
    """
    def _call() -> dict:
        RUBIK_THROTTLE.wait()
        url = RUBIK_OI_SOURCE_URL + "?" + urlencode(params)
        req = Request(url, headers={"User-Agent": RUBIK_OI_USER_AGENT})
        with urlopen(req, timeout=30.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    return fetch_with_retry(_call)


def _validate_period(period: str) -> None:
    if period not in _PERIOD_MS:
        raise ValueError(f"period 只能是 {'|'.join(_PERIOD_MS)}，收到: {period!r}")


def _validate_ccy(ccy: str) -> str:
    text = ccy.strip().upper()
    if not _CCY_RE.match(text):
        raise ValueError(f"ccy 必须是基础币代码（如 BTC），收到: {ccy!r}")
    return text


def fetch_rubik_oi(
    ccy: str,
    *,
    begin_ms: int,
    end_ms: int,
    period: str,
    fetch_json: Callable[[dict], dict] | None = None,
    max_requests: int = 60,
    sleep_s: float = 0.2,
) -> pd.DataFrame:
    """取 [begin_ms, end_ms] 内的 rubik OI 行，升序、去重、带列名校验。

    窗口按分块行数预算切小窗请求，绕开端点的单响应行数封顶；任何一窗的
    非有限值或负值都视为脏数据立即抛错（fail-closed），不做静默剔除。
    """
    _validate_period(period)
    ccy = _validate_ccy(ccy)
    fetch = fetch_json or _default_fetch_json
    if end_ms <= begin_ms:
        raise ValueError("end_ms 必须晚于 begin_ms")

    period_ms = _PERIOD_MS[period]
    chunk_ms = _CHUNK_ROWS[period] * period_ms
    records: dict[int, tuple[float, float]] = {}
    cursor = begin_ms
    requests = 0
    while cursor <= end_ms:
        window_end = min(cursor + chunk_ms - 1, end_ms)
        payload = fetch({
            "ccy": ccy, "period": period, "begin": cursor, "end": window_end,
        })
        requests += 1
        if payload.get("code") not in (None, "0", 0):
            raise ValueError(f"rubik OI 端点返回错误: {payload.get('code')} {payload.get('msg')}")
        for row in payload.get("data") or []:
            if not isinstance(row, (list, tuple)) or len(row) < 3:
                raise ValueError(f"rubik OI 行格式异常: {row!r}")
            ts = int(row[0])
            oi = float(row[1])
            vol = float(row[2])
            if not (begin_ms <= ts <= end_ms):
                continue
            if oi != oi or vol != vol or oi < 0 or vol < 0:  # NaN 或负值
                raise ValueError(f"rubik OI 行含非有限或负值: {row!r}")
            records[ts] = (oi, vol)
        if window_end >= end_ms or requests >= max_requests:
            break
        cursor = window_end + 1
        if sleep_s > 0:
            time.sleep(sleep_s)
    if not records:
        return pd.DataFrame(columns=OI_COLUMNS)
    index = pd.DatetimeIndex(
        [pd.Timestamp(ts, unit="ms", tz="UTC").tz_localize(None) for ts in sorted(records)]
    )
    return pd.DataFrame(
        [records[ts] for ts in sorted(records)], index=index, columns=OI_COLUMNS,
    )


def update_rubik_oi(
    ccy: str,
    *,
    period: str = "1D",
    root: str | Path = DATA_DIR,
    begin: str | None = None,
    fetch_json: Callable[[dict], dict] | None = None,
    now_ms: int | None = None,
    sleep_s: float = 0.2,
) -> dict:
    """增量更新一个 ccy 一个周期的 OI 历史，写 parquet + 溯源 JSON。

    begin 缺省时按实测保留期回看（首次运行即尽 salvage 之责）；已有一段历史时
    只拉尾部，且固定重拉最后 2 个周期以吸收端点对在途行的修订。
    """
    _validate_period(period)
    ccy = _validate_ccy(ccy)
    now = now_ms if now_ms is not None else int(time.time() * 1000)
    folder = rubik_oi_dir(root, ccy)
    frame_path = folder / f"oi_{period}.parquet"
    existing = _load_frame(frame_path)

    if begin is not None:
        begin_ms = int(pd.Timestamp(begin, tz="UTC").value // 1_000_000)
    elif existing.empty:
        lookback_days = RUBIK_OI_MEASURED_RETENTION_DAYS[period] + 5
        begin_ms = now - lookback_days * 86_400_000
    else:
        period_ms = _PERIOD_MS[period]
        begin_ms = max(
            0,
            int(pd.Timestamp(existing.index[-1]).value // 1_000_000) - 2 * period_ms,
        )

    fresh = fetch_rubik_oi(
        ccy, begin_ms=begin_ms, end_ms=now, period=period,
        fetch_json=fetch_json, sleep_s=sleep_s,
    )
    merged = _merge_frames(existing, fresh)  # 新值覆盖同时间戳旧值
    if merged.empty:
        raise ValueError(f"{ccy} {period} 窗口内无任何 rubik OI 行（保留期外？）")
    if not merged[OI_COLUMNS].map(lambda v: v == v).all().all():
        raise ValueError(f"{ccy} {period} 合并后含非有限值")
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
        "source_name": RUBIK_OI_SOURCE_NAME,
        "source_url": RUBIK_OI_SOURCE_URL,
        "periods": periods,
        "measured_retention_days": dict(RUBIK_OI_MEASURED_RETENTION_DAYS),
        "measured_retention_at": RUBIK_OI_MEASURED_AT,
        "note": (
            "ccy级聚合(USDT/USD保证金合约合并)，单位USD；OKX无官方归档，"
            "停采即永久流失；保留期外缺口不插值，按无观测处理"
        ),
    })
    _atomic_write_json(provenance_path, provenance)

    return {
        "ready": True,
        "ccy": ccy,
        "period": period,
        "rows": int(len(merged)),
        "new_rows": int(len(fresh)),
        "first": str(merged.index[0]),
        "last": str(merged.index[-1]),
        "folder": str(folder),
    }


def update_rubik_oi_many(
    ccys: list[str] | str,
    *,
    periods: list[str] | str = ("1D", "1H"),
    root: str | Path = DATA_DIR,
    fetch_json: Callable[[dict], dict] | None = None,
    now_ms: int | None = None,
    sleep_s: float = 0.2,
) -> list[dict]:
    """批量更新；单个 ccy/周期失败不中断其余，失败项带 error 字段返回。"""
    if isinstance(ccys, str):
        ccys = [item for item in ccys.split(",") if item.strip()]
    if isinstance(periods, str):
        periods = [item for item in periods.split(",") if item.strip()]
    results: list[dict] = []
    for ccy in ccys:
        for period in periods:
            try:
                results.append(update_rubik_oi(
                    ccy, period=period, root=root, fetch_json=fetch_json,
                    now_ms=now_ms, sleep_s=sleep_s,
                ))
            except Exception as exc:  # 单项失败继续，最终由调用方按 ready 分流
                results.append({
                    "ready": False,
                    "ccy": str(ccy),
                    "period": str(period),
                    "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                })
    return results
