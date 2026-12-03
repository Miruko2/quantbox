"""OKX 公开强平订单采集：第一方、~23 小时滑动窗、增量可续传。

只访问交易所公共数据，不读取账户、不下单。端点
/api/v5/public/liquidation-orders（instType=SWAP, state=filled，必须带
instFamily 或 uly）。

实测保留期（2026-08-18 探针，见提案 §37）：**约 23 小时，不是第三方说的 90 天**。
BTC/ETH/KAITO 窗宽 22.5~23.1h；`after` 推到窗外即空。OKX 对这段历史没有归档，
停止续采即永久流失。因此采集节奏必须短于窗口（小时级），每日一次会漏。

口径注意：
- 一行 = 一条已成交强平明细。端点按 instFamily 分组，details 才是事件。
- 响应里会夹 Jackson 风格 `{"$ref": "$.data[0]"}` 重复引用，**不是新数据**，解析时跳过。
- 端点无唯一 id。去重键 = (ts_ms, inst_id, side, sz, bk_px)，2026-08-18 BTC 531
  条真实行碰撞 0（第一轮探针的 14 次碰撞是 $ref 空组被误展成行的制品）。
- 同一毫秒可以有多条不同键的事件，**不能**用 DatetimeIndex 去重（那会把它们压成一条）。
- 缺口不插值；某族窗口内零成交是合法观测，不是错误。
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

from quantbox.data.perpetual import _atomic_write_json, _atomic_write_parquet, _utc_iso
from quantbox.paths import DATA_DIR

SCHEMA_VERSION = 1
LIQ_SOURCE_NAME = "okx_public_liquidation_orders"
LIQ_SOURCE_URL = "https://www.okx.com/api/v5/public/liquidation-orders"
LIQ_USER_AGENT = "Mozilla/5.0 (compatible; quantbox-okx-liq/1.0)"
# 厚币实测 22.5~23.1h。端点只给当前窗，采集器整窗重拉，不按这个数截断。
LIQ_MEASURED_RETENTION_HOURS = 23
LIQ_MEASURED_AT = "2026-08-18"
ALL_LIVE = "all-live"
LIQ_COLUMNS = [
    "ts", "ts_ms", "inst_id", "inst_family", "uly",
    "side", "pos_side", "sz", "bk_px", "bk_loss", "ccy",
]
_FAMILY_RE = re.compile(r"^[A-Z0-9]{1,20}-[A-Z0-9]{1,20}$")
_SIDES = frozenset({"buy", "sell"})
FetchJson = Callable[[str, dict], dict]


def liquidations_dir(root: str | Path, inst_family: str) -> Path:
    return Path(root) / "crypto_perp" / "okx" / "liquidations" / inst_family


def _default_fetch_json(path: str, params: dict) -> dict:
    url = "https://www.okx.com" + path
    if params:
        url += "?" + urlencode(params)
    req = Request(url, headers={"User-Agent": LIQ_USER_AGENT, "Accept": "application/json"})
    with urlopen(req, timeout=30.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _validate_family(inst_family: str) -> str:
    text = inst_family.strip().upper()
    if not _FAMILY_RE.match(text):
        raise ValueError(f"instFamily 必须是 BASE-QUOTE（如 BTC-USDT），收到: {inst_family!r}")
    return text


def _okx_code_ok(payload: dict) -> bool:
    return payload.get("code") in (None, "0", 0)


def _finite_nonneg(value: object, *, allow_zero: bool) -> float:
    number = float(value)
    if number != number or abs(number) == float("inf"):
        raise ValueError(f"非有限值: {value!r}")
    if number < 0 or (not allow_zero and number == 0):
        raise ValueError(f"非法数值: {value!r}")
    return number


def _row_key(ts_ms: int, inst_id: str, side: str, sz: float, bk_px: float) -> tuple:
    return (int(ts_ms), inst_id, side, float(sz), float(bk_px))


def _parse_detail(group: dict, detail: dict) -> dict:
    if not isinstance(detail, dict):
        raise ValueError(f"liquidation detail 不是对象: {detail!r}")
    ts_raw = detail.get("ts") if detail.get("ts") not in (None, "") else detail.get("time")
    ts_text = str(ts_raw).strip()
    if not ts_text.isdigit():
        raise ValueError(f"liquidation ts 非法: {detail!r}")
    ts_ms = int(ts_text)
    inst_id = str(group.get("instId") or "").strip()
    if not inst_id:
        raise ValueError(f"liquidation 缺 instId: {group!r}")
    side = str(detail.get("side") or "").strip().lower()
    if side not in _SIDES:
        raise ValueError(f"liquidation side 非法: {detail!r}")
    sz = _finite_nonneg(detail.get("sz"), allow_zero=False)
    bk_px = _finite_nonneg(detail.get("bkPx"), allow_zero=False)
    # 实测 BTC 行出现过负 bkLoss（破产亏损，与 liqPenalty 同号约定），只要求有限。
    bk_loss_raw = detail.get("bkLoss")
    bk_loss = 0.0 if bk_loss_raw in (None, "") else float(bk_loss_raw)
    if bk_loss != bk_loss or abs(bk_loss) == float("inf"):
        raise ValueError(f"liquidation bkLoss 非有限: {detail!r}")
    return {
        "ts": pd.Timestamp(ts_ms, unit="ms", tz="UTC").tz_localize(None),
        "ts_ms": ts_ms,
        "inst_id": inst_id,
        "inst_family": str(group.get("instFamily") or ""),
        "uly": str(group.get("uly") or ""),
        "side": side,
        "pos_side": str(detail.get("posSide") or ""),
        "sz": sz,
        "bk_px": bk_px,
        "bk_loss": bk_loss,
        "ccy": str(detail.get("ccy") or ""),
    }


def parse_liquidation_payload(payload: dict) -> pd.DataFrame:
    """把端点 JSON 展平为升序表。跳过 $ref；脏行 fail-closed。"""
    if not isinstance(payload, dict):
        raise ValueError(f"liquidation 响应不是对象: {type(payload).__name__}")
    if not _okx_code_ok(payload):
        raise ValueError(f"liquidation 端点返回错误: {payload.get('code')} {payload.get('msg')}")
    records: dict[tuple, dict] = {}
    for group in payload.get("data") or []:
        if not isinstance(group, dict):
            raise ValueError(f"liquidation 组格式异常: {group!r}")
        if "$ref" in group:
            continue
        details = group.get("details")
        if not isinstance(details, list):
            raise ValueError(f"liquidation 组缺 details: {group!r}")
        for detail in details:
            row = _parse_detail(group, detail)
            records[_row_key(row["ts_ms"], row["inst_id"], row["side"], row["sz"], row["bk_px"])] = row
    if not records:
        return pd.DataFrame(columns=LIQ_COLUMNS)
    frame = pd.DataFrame(list(records.values()), columns=LIQ_COLUMNS)
    return frame.sort_values(["ts_ms", "inst_id", "side", "sz", "bk_px"]).reset_index(drop=True)


def fetch_liquidations(
    inst_family: str,
    *,
    fetch_json: FetchJson | None = None,
    after_ms: int | None = None,
    max_requests: int = 20,
    sleep_s: float = 0.2,
) -> pd.DataFrame:
    """拉取一个 instFamily 当前窗口内的已成交强平，必要时用 after 往更旧翻页。"""
    family = _validate_family(inst_family)
    fetch = fetch_json or _default_fetch_json
    merged: dict[tuple, dict] = {}
    cursor = after_ms
    last_oldest: int | None = None
    for _ in range(max_requests):
        params = {"instType": "SWAP", "state": "filled", "instFamily": family}
        if cursor is not None:
            params["after"] = str(int(cursor))
        payload = fetch("/api/v5/public/liquidation-orders", params)
        page = parse_liquidation_payload(payload)
        if page.empty:
            break
        for row in page.to_dict(orient="records"):
            merged[_row_key(row["ts_ms"], row["inst_id"], row["side"], row["sz"], row["bk_px"])] = row
        oldest = int(page["ts_ms"].min())
        if last_oldest is not None and oldest >= last_oldest:
            break
        last_oldest = oldest
        cursor = oldest
        if sleep_s > 0:
            time.sleep(sleep_s)
    if not merged:
        return pd.DataFrame(columns=LIQ_COLUMNS)
    frame = pd.DataFrame(list(merged.values()), columns=LIQ_COLUMNS)
    return frame.sort_values(["ts_ms", "inst_id", "side", "sz", "bk_px"]).reset_index(drop=True)


def list_live_swap_families(*, fetch_json: FetchJson | None = None) -> list[str]:
    """当前 live SWAP 的 instFamily（全品种族，含非 USDT）。"""
    fetch = fetch_json or _default_fetch_json
    payload = fetch("/api/v5/public/instruments", {"instType": "SWAP"})
    if not _okx_code_ok(payload):
        raise ValueError(f"instruments 端点返回错误: {payload.get('code')} {payload.get('msg')}")
    families: set[str] = set()
    for row in payload.get("data") or []:
        if not isinstance(row, dict):
            raise ValueError(f"instrument 行格式异常: {row!r}")
        if row.get("state") != "live":
            continue
        family = str(row.get("instFamily") or "").strip().upper()
        if not family:
            continue
        if not _FAMILY_RE.match(family):
            raise ValueError(f"instrument 给出非法 instFamily: {family!r}")
        families.add(family)
    return sorted(families)


def _load_liq_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=LIQ_COLUMNS)
    frame = pd.read_parquet(path)
    missing = [col for col in LIQ_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"{path} 缺列 {missing}")
    return frame[LIQ_COLUMNS].copy()


def _merge_liq_frames(existing: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    records: dict[tuple, dict] = {}
    for frame in (existing, fresh):
        if frame.empty:
            continue
        for row in frame.to_dict(orient="records"):
            records[_row_key(row["ts_ms"], row["inst_id"], row["side"], row["sz"], row["bk_px"])] = row
    if not records:
        return pd.DataFrame(columns=LIQ_COLUMNS)
    merged = pd.DataFrame(list(records.values()), columns=LIQ_COLUMNS)
    return merged.sort_values(["ts_ms", "inst_id", "side", "sz", "bk_px"]).reset_index(drop=True)


def update_liquidations(
    inst_family: str,
    *,
    root: str | Path = DATA_DIR,
    fetch_json: FetchJson | None = None,
    sleep_s: float = 0.2,
) -> dict:
    """增量更新一个 instFamily：整窗重拉 + 复合键合并，新值覆盖旧值。"""
    family = _validate_family(inst_family)
    folder = liquidations_dir(root, family)
    frame_path = folder / "liq_orders.parquet"
    existing = _load_liq_frame(frame_path)
    # 实测整窗一页返回（ETH 783 行仍一页）；日常采集不翻 after，避免每族双倍请求。
    fresh = fetch_liquidations(
        family, fetch_json=fetch_json, sleep_s=0.0, max_requests=1,
    )
    merged = _merge_liq_frames(existing, fresh)
    _atomic_write_parquet(frame_path, merged)
    first = str(merged["ts"].min()) if not merged.empty else None
    last = str(merged["ts"].max()) if not merged.empty else None
    provenance = {
        "schema_version": SCHEMA_VERSION,
        "trust_mode": "okx_public_liquidation",
        "exchange": "okx",
        "inst_family": family,
        "source_name": LIQ_SOURCE_NAME,
        "source_url": LIQ_SOURCE_URL,
        "rows": int(len(merged)),
        "first": first,
        "last": last,
        "updated_at": _utc_iso(),
        "measured_retention_hours": LIQ_MEASURED_RETENTION_HOURS,
        "measured_retention_at": LIQ_MEASURED_AT,
        "note": (
            "REST public/liquidation-orders；实测窗约23h（2026-08-18），不是90天；"
            "响应中的$ref是重复引用须跳过；去重键=ts+instId+side+sz+bkPx；"
            "停采即永久流失；缺口不插值；零成交是合法观测"
        ),
    }
    _atomic_write_json(folder / "provenance.json", provenance)
    return {
        "ready": True,
        "inst_family": family,
        "rows": int(len(merged)),
        "new_rows": int(len(fresh)),
        "first": first,
        "last": last,
        "folder": str(folder),
    }


def resolve_families(
    families: list[str] | str,
    *,
    fetch_json: FetchJson | None = None,
) -> list[str]:
    if isinstance(families, str):
        items = [item.strip() for item in families.split(",") if item.strip()]
    else:
        items = [str(item).strip() for item in families if str(item).strip()]
    if items == [ALL_LIVE] or (len(items) == 1 and items[0].lower() == ALL_LIVE):
        return list_live_swap_families(fetch_json=fetch_json)
    return [_validate_family(item) for item in items]


def update_liquidations_many(
    families: list[str] | str,
    *,
    root: str | Path = DATA_DIR,
    fetch_json: FetchJson | None = None,
    sleep_s: float = 0.2,
) -> list[dict]:
    """批量更新；单族失败不中断其余，失败项带 error 返回。"""
    if isinstance(families, str):
        items = [item.strip() for item in families.split(",") if item.strip()]
    else:
        items = [str(item).strip() for item in families if str(item).strip()]
    if items == [ALL_LIVE] or (len(items) == 1 and items[0].lower() == ALL_LIVE):
        try:
            items = list_live_swap_families(fetch_json=fetch_json)
        except Exception as exc:
            return [{"ready": False, "inst_family": ALL_LIVE, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}]
    results: list[dict] = []
    for family in items:
        try:
            results.append(update_liquidations(
                family, root=root, fetch_json=fetch_json, sleep_s=sleep_s,
            ))
        except Exception as exc:  # 单项失败继续，最终由调用方按 ready 分流
            results.append({
                "ready": False,
                "inst_family": str(family),
                "error": f"{type(exc).__name__}: {str(exc)[:300]}",
            })
        if sleep_s > 0:
            time.sleep(sleep_s)
    return results
