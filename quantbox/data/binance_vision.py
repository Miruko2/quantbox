"""Binance USDS-M 历史回拉：Vision 官方归档（funding/K线/premium/metrics）。

只访问公开数据，不读账户、不下单。落盘与 OKX 语料**平行独立**，不接矿机
`data_inputs` 闭集——建猎场是另一个需授权的决定。

单一信任轨 = **Vision 归档**（https://data.binance.vision）：月度/日度 zip +
官方 `.CHECKSUM`（sha256），逐文件校验后才解析；`trust_mode=binance_vision_archive`。

为什么不用 fapi REST（2026-08-19 实测）：`fapi.binance.com` 从本机位返回
**HTTP 451**（法律原因封锁），而 Vision CDN 与 fstream WS 都可达。所以
funding 也走月度归档；代价是覆盖止于最后闭合月（尾巴 <=1 个月），且
`funding_interval_hours` 本来就是归档列之一，被封锁的 fundingInfo 端点
并不需要。服务器机位可达性可能不同，届时另测。

实测格式锚点（2026-08-19，BTCUSDT）：
- fundingRate 月包：表头 `calc_time,funding_interval_hours,last_funding_rate`，
  首月 2020-01；
- klines/premiumIndexKlines 1h 月包：12 列无表头（新文件可能带表头，两者都接受）；
  premium 的 OHLC 是溢价率本身（basis 原料）；
- metrics 日包：带表头，自 2020-09-01 起。

口径注意：
- 1000 系合约（1000SHIBUSDT / 1000PEPEUSDT）价格是原币的 1000 倍，映射表带
  `scale` 字段如实登记，本模块**不做换算**（换算属消费方）。
- kline 时间戳 13 位=毫秒、16 位=微秒（Vision 2025 起部分数据集改微秒），
  按位数归一；其它位数 fail-closed。
- 缺月/缺日如实留缺口，不插值。
- 退市合约在 Vision **仍可得**（LUNAUSDT 含 2022-05 崩盘月、SRMUSDT、FTTUSDT
  实测在档）。要不要在 Binance 侧语料含退市币属用户裁定，本模块只提供探针。
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree

import pandas as pd
from numpy import isinf as np_isinf

from quantbox.data.perpetual import _atomic_write_json, _atomic_write_parquet, _utc_iso
from quantbox.paths import DATA_DIR

SCHEMA_VERSION = 1
VISION_BASE = "https://data.binance.vision/"
VISION_LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
BINANCE_USER_AGENT = "Mozilla/5.0 (compatible; quantbox-binance-vision/1.0)"

# 研究白名单（29，AUDIT_PASSED_SYMBOLS）+ 6 个已落盘未准入币 -> Binance USDT 永续。
# 显式写死：映射错误应表现为"审阅得到的差异"，不是运行时的猜测。
# scale=1000 的合约价格是原币 1000 倍（Binance 的 1000 系），只登记不换算。
BINANCE_SYMBOL_MAP: dict[str, dict] = {
    "AAVE": {"symbol": "AAVEUSDT", "scale": 1},
    "ADA": {"symbol": "ADAUSDT", "scale": 1},
    "ARB": {"symbol": "ARBUSDT", "scale": 1},
    "ATOM": {"symbol": "ATOMUSDT", "scale": 1},
    "AVAX": {"symbol": "AVAXUSDT", "scale": 1},
    "BCH": {"symbol": "BCHUSDT", "scale": 1},
    "BNB": {"symbol": "BNBUSDT", "scale": 1},
    "BTC": {"symbol": "BTCUSDT", "scale": 1},
    "CRV": {"symbol": "CRVUSDT", "scale": 1},
    "DOGE": {"symbol": "DOGEUSDT", "scale": 1},
    "DOT": {"symbol": "DOTUSDT", "scale": 1},
    "DYDX": {"symbol": "DYDXUSDT", "scale": 1},
    "ETC": {"symbol": "ETCUSDT", "scale": 1},
    "ETH": {"symbol": "ETHUSDT", "scale": 1},
    "FIL": {"symbol": "FILUSDT", "scale": 1},
    "GALA": {"symbol": "GALAUSDT", "scale": 1},
    "HMSTR": {"symbol": "HMSTRUSDT", "scale": 1},
    "HYPE": {"symbol": "HYPEUSDT", "scale": 1},
    "KAITO": {"symbol": "KAITOUSDT", "scale": 1},
    "LINK": {"symbol": "LINKUSDT", "scale": 1},
    "LTC": {"symbol": "LTCUSDT", "scale": 1},
    "MASK": {"symbol": "MASKUSDT", "scale": 1},
    "NEAR": {"symbol": "NEARUSDT", "scale": 1},
    "PARTI": {"symbol": "PARTIUSDT", "scale": 1},
    "PEOPLE": {"symbol": "PEOPLEUSDT", "scale": 1},
    "PEPE": {"symbol": "1000PEPEUSDT", "scale": 1000},
    "SHIB": {"symbol": "1000SHIBUSDT", "scale": 1000},
    "SOL": {"symbol": "SOLUSDT", "scale": 1},
    "SUI": {"symbol": "SUIUSDT", "scale": 1},
    "TRX": {"symbol": "TRXUSDT", "scale": 1},
    "UNI": {"symbol": "UNIUSDT", "scale": 1},
    "VIRTUAL": {"symbol": "VIRTUALUSDT", "scale": 1},
    "WLD": {"symbol": "WLDUSDT", "scale": 1},
    "XLM": {"symbol": "XLMUSDT", "scale": 1},
    "XRP": {"symbol": "XRPUSDT", "scale": 1},
}

# 退市合约：Vision 仍保留全史（2026-08-19 探针）。用户 2026-08-19 裁定纳入
# Binance 侧落盘（免费官方归档，减轻幸存者偏差）。不进研究白名单、不接猎场。
DELISTED_BINANCE_SYMBOL_MAP: dict[str, dict] = {
    "LUNA": {"symbol": "LUNAUSDT", "scale": 1, "delisted": True},
    "SRM": {"symbol": "SRMUSDT", "scale": 1, "delisted": True},
    "FTT": {"symbol": "FTTUSDT", "scale": 1, "delisted": True},
}

# 数据集注册表（闭集）。prefix 用 {sym} 占位；kind 决定解析器与目标文件。
VISION_DATASETS: dict[str, dict] = {
    "funding": {
        "prefix": "data/futures/um/monthly/fundingRate/{sym}/",
        "target": "funding.parquet",
        "kind": "funding",
    },
    "klines_1h": {
        "prefix": "data/futures/um/monthly/klines/{sym}/1h/",
        "target": "ohlcv_1h.parquet",
        "kind": "kline",
    },
    "premium_1h": {
        "prefix": "data/futures/um/monthly/premiumIndexKlines/{sym}/1h/",
        "target": "premium_index_1h.parquet",
        "kind": "kline",
    },
    "metrics_1d": {
        "prefix": "data/futures/um/daily/metrics/{sym}/",
        "target": "metrics_1d.parquet",
        "kind": "metrics",
    },
}

KLINE_COLUMNS = [
    "open", "high", "low", "close", "volume",
    "quote_volume", "n_trades", "taker_buy_volume", "taker_buy_quote_volume",
]
METRICS_COLUMNS = [
    "sum_open_interest", "sum_open_interest_value",
    "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
    "count_long_short_ratio", "sum_taker_long_short_vol_ratio",
]
FUNDING_COLUMNS = ["rate", "funding_interval_hours"]

_CHECKSUM_RE = re.compile(r"^([0-9a-fA-F]{64})[\s*]+(.+)$")


def binance_dir(root: str | Path, symbol: str) -> Path:
    return Path(root) / "crypto_perp" / "binance" / symbol


def _http_get(url: str, *, timeout: float = 60.0) -> bytes:
    req = Request(url, headers={"User-Agent": BINANCE_USER_AGENT})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def list_vision_keys(
    prefix: str,
    *,
    http_get: Callable[[str], bytes] | None = None,
    max_pages: int = 200,
) -> list[str]:
    """列出 Vision 归档某前缀下的全部对象键（S3 ListObjects XML，marker 分页）。"""
    getter = http_get or _http_get
    keys: list[str] = []
    marker = ""
    for _ in range(max_pages):
        params = {"delimiter": "/", "prefix": prefix}
        if marker:
            params["marker"] = marker
        xml_bytes = getter(VISION_LIST_URL + "?" + urlencode(params))
        rootel = ElementTree.fromstring(xml_bytes)
        ns = rootel.tag.split("}")[0] + "}" if rootel.tag.startswith("{") else ""
        page = [el.text for el in rootel.iter(f"{ns}Key") if el.text]
        keys.extend(page)
        truncated = (rootel.findtext(f"{ns}IsTruncated") or "").lower() == "true"
        if not truncated or not page:
            break
        marker = rootel.findtext(f"{ns}NextMarker") or page[-1]
    return keys


def verify_checksum(zip_bytes: bytes, checksum_text: str, filename: str) -> str:
    """校验官方 .CHECKSUM（sha256sum 格式），不匹配即抛错。返回十六进制哈希。"""
    match = _CHECKSUM_RE.match(checksum_text.strip().splitlines()[0])
    if not match:
        raise ValueError(f"CHECKSUM 格式异常: {checksum_text[:80]!r}")
    expected = match.group(1).lower()
    actual = hashlib.sha256(zip_bytes).hexdigest()
    if actual != expected:
        raise ValueError(f"{filename} 校验失败: expected {expected[:12]}.. actual {actual[:12]}..")
    return actual


def _read_zip_single_csv(zip_bytes: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as handle:
        names = [n for n in handle.namelist() if not n.endswith("/")]
        if len(names) != 1:
            raise ValueError(f"zip 应恰好含 1 个数据文件，实际={names}")
        return handle.read(names[0]).decode("utf-8-sig")


def _normalise_epoch(value: str) -> int:
    """按位数归一到毫秒：13 位=ms，16 位=µs；其它 fail-closed。"""
    text = value.strip()
    if not text.lstrip("-").isdigit():
        raise ValueError(f"时间戳非整数: {value!r}")
    digits = len(text.lstrip("-"))
    if digits == 13:
        return int(text)
    if digits == 16:
        return int(text) // 1000
    raise ValueError(f"未知时间戳位数({digits}): {value!r}")


def parse_kline_csv(text: str) -> pd.DataFrame:
    """解析 kline / premiumIndexKlines 月度 CSV（有无表头都接受）。"""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("kline CSV 为空")
    start = 0
    first = lines[0].split(",")[0].strip()
    if not first.lstrip("-").isdigit():
        start = 1
    records: dict[int, list[float]] = {}
    for line in lines[start:]:
        fields = [part.strip() for part in line.split(",")]
        if len(fields) < 11:
            raise ValueError(f"kline 行字段不足: {line[:80]}")
        ts = _normalise_epoch(fields[0])
        values = [float(fields[i]) for i in (1, 2, 3, 4, 5, 7, 8, 9, 10)]
        for value in values:
            if value != value or abs(value) == float("inf"):
                raise ValueError(f"kline 行含非有限值: {line[:80]}")
        records[ts] = values
    index = pd.DatetimeIndex(
        [pd.Timestamp(ts, unit="ms", tz="UTC").tz_localize(None) for ts in sorted(records)]
    )
    return pd.DataFrame([records[ts] for ts in sorted(records)], index=index, columns=KLINE_COLUMNS)


def parse_funding_csv(text: str) -> pd.DataFrame:
    """解析 fundingRate 月度 CSV（实测表头 calc_time,funding_interval_hours,last_funding_rate）。"""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("funding CSV 为空")
    start = 0
    if not lines[0].split(",")[0].strip().lstrip("-").isdigit():
        start = 1
    records: dict[int, tuple[float, float]] = {}
    for line in lines[start:]:
        fields = [part.strip() for part in line.split(",")]
        if len(fields) < 3:
            raise ValueError(f"funding 行字段不足: {line[:80]}")
        ts = _normalise_epoch(fields[0])
        interval = float(fields[1])
        rate = float(fields[2])
        if rate != rate or abs(rate) == float("inf") or interval <= 0:
            raise ValueError(f"funding 行非法: {line[:80]}")
        records[ts] = (rate, interval)
    index = pd.DatetimeIndex(
        [pd.Timestamp(ts, unit="ms", tz="UTC").tz_localize(None) for ts in sorted(records)]
    )
    return pd.DataFrame(
        [records[ts] for ts in sorted(records)], index=index, columns=FUNDING_COLUMNS,
    )


def parse_metrics_csv(text: str) -> pd.DataFrame:
    """解析 metrics 日度 CSV（5 分钟粒度；含 OI、多空比、taker 比；有表头）。

    早期文件（2020-09~2021）的比率列存在空值=官方归档如实的缺观测（当年没采），
    按"缺口不插值、如实保留缺失"的纪律**保留 NaN**；只有 ±inf 才是脏数据。
    首版把 NaN 当脏拒掉了 347 个文件——真跑纠正的口径。
    """
    frame = pd.read_csv(io.StringIO(text))
    required = {"create_time", *METRICS_COLUMNS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"metrics CSV 缺列 {missing}；实际列={list(frame.columns)}")
    idx = pd.to_datetime(frame["create_time"], utc=True).dt.tz_localize(None)
    # 官方归档偶有标准 5 分钟刻度后的 1~4 秒采集延迟，原样保留以免向下取整造成
    # 秒级前视；但分钟位偏离 5 分钟网格不是已知形状，必须 fail-closed。
    if not bool(((idx.dt.minute % 5) == 0).all()):
        bad = idx[(idx.dt.minute % 5) != 0].iloc[0]
        raise ValueError(f"metrics 时间戳偏离 5 分钟网格: {bad}")
    out = frame[METRICS_COLUMNS].astype(float)
    out.index = pd.DatetimeIndex(idx)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    if out.empty:
        raise ValueError("metrics CSV 无数据行")
    if bool(np_isinf(out).any().any()):
        raise ValueError("metrics 含无穷值（真脏数据）")
    return out


def metrics_time_quality(frame: pd.DataFrame) -> dict:
    """汇总 metrics 原始时间质量；保留秒级采集延迟与跨日近重复，不改时间戳。"""
    if frame.empty:
        return {
            "minute_grid_ok": True,
            "n_delayed_rows": 0,
            "max_capture_delay_seconds": 0.0,
            "n_bucket_collision_rows": 0,
            "n_bucket_collisions": 0,
        }
    floor = frame.index.floor("5min")
    offsets = (frame.index - floor).total_seconds()
    duplicated = pd.Index(floor).duplicated(keep=False)
    collision_floors = pd.Index(floor[duplicated]).unique()
    return {
        "minute_grid_ok": bool(((frame.index.minute % 5) == 0).all()),
        "n_delayed_rows": int((offsets > 0).sum()),
        "max_capture_delay_seconds": float(offsets.max()),
        "n_bucket_collision_rows": int(duplicated.sum()),
        "n_bucket_collisions": int(len(collision_floors)),
        "timestamp_policy": (
            "保留官方原始 create_time；秒级延迟不向下取整，消费方须按原始时点做 as-of"
        ),
    }


def _load_provenance(folder: Path) -> dict:
    path = folder / "provenance.json"
    if not path.exists():
        return {}
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def _frame_summary(frame: pd.DataFrame) -> dict:
    return {
        "rows": int(len(frame)),
        "first": str(frame.index[0]) if len(frame) else None,
        "last": str(frame.index[-1]) if len(frame) else None,
    }


def import_vision_dataset(
    ccy: str,
    dataset: str,
    *,
    root: str | Path = DATA_DIR,
    http_get: Callable[[str], bytes] | None = None,
    max_workers: int = 8,
    allow_delisted: bool = False,
    batch_files: int = 250,
    progress: Callable[[dict], None] | None = None,
) -> dict:
    """导入一个 ccy 的一个 Vision 数据集：列举 -> 校验 -> 解析 -> 合并 -> 落盘。

    断点续传：provenance 里记 `imported_files {文件名: sha256}`，命中即跳过
    （官方归档不可变，跳过安全）。未导入归档按 `batch_files` 分批；每批先原子写
    parquet、再原子写 provenance，进程中断时最多重下当前批次，不会重下整段历史。
    """
    if batch_files < 1:
        raise ValueError(f"batch_files 必须 >= 1，收到: {batch_files}")
    if dataset not in VISION_DATASETS:
        raise ValueError(f"dataset 只能是 {'|'.join(VISION_DATASETS)}，收到: {dataset!r}")
    mapping = BINANCE_SYMBOL_MAP.get(ccy)
    if mapping is None:
        mapping = DELISTED_BINANCE_SYMBOL_MAP.get(ccy)
        if mapping is None:
            raise ValueError(f"{ccy!r} 不在 BINANCE_SYMBOL_MAP")
        if not allow_delisted:
            raise ValueError(f"{ccy!r} 是退市合约，需显式 allow_delisted=True")
    spec = VISION_DATASETS[dataset]
    symbol = mapping["symbol"]
    getter = http_get or _http_get
    folder = binance_dir(root, symbol)
    prefix = spec["prefix"].format(sym=symbol)

    keys = list_vision_keys(prefix, http_get=getter)
    zip_keys = sorted(k for k in keys if k.endswith(".zip"))
    if not zip_keys:
        return {
            "ready": False, "ccy": ccy, "symbol": symbol, "dataset": dataset,
            "error": f"Vision 无该前缀对象（未上市或名字不对）: {prefix}",
        }

    provenance = _load_provenance(folder)
    # imported_files 按数据集分桶。klines 与 premiumIndexKlines 的月包**同名**
    # （都是 <SYM>-1h-YYYY-MM.zip，实测 2026-08-19），共享清单会让后导入的数据集
    # 被整个静默跳过——这是真跑抓到的 bug，不是假设。旧的扁平清单（值是 str）
    # 无法归属数据集，按不存在处理（重新校验导入是幂等的，只多花下载）。
    imported_all = provenance.get("imported_files")
    if not isinstance(imported_all, dict) or any(
        not isinstance(v, dict) for v in imported_all.values()
    ):
        imported_all = {}
    imported = imported_all.get(dataset) or {}
    pending = [k for k in zip_keys if Path(k).name not in imported]

    parsers = {"kline": parse_kline_csv, "metrics": parse_metrics_csv, "funding": parse_funding_csv}
    parser = parsers[spec["kind"]]

    def _one(key: str) -> tuple[str, str, pd.DataFrame | None, str | None]:
        name = Path(key).name
        try:
            payload = getter(VISION_BASE + key)
            checksum_text = getter(VISION_BASE + key + ".CHECKSUM").decode("utf-8")
            sha = verify_checksum(payload, checksum_text, name)
            frame = parser(_read_zip_single_csv(payload))
            return name, sha, frame, None
        except HTTPError as exc:
            return name, "", None, f"HTTP {exc.code}"
        except Exception as exc:
            return name, "", None, f"{type(exc).__name__}: {str(exc)[:160]}"

    new_imports: dict[str, str] = {}
    errors: dict[str, str] = {}
    target_path = folder / spec["target"]
    existing = pd.read_parquet(target_path) if target_path.exists() else pd.DataFrame()
    merged = existing

    def _write_checkpoint() -> None:
        imported_all[dataset] = imported
        provenance.update({
            "schema_version": SCHEMA_VERSION,
            "trust_mode": "binance_vision_archive",
            "exchange": "binance",
            "ccy": ccy,
            "symbol": symbol,
            "price_scale": mapping["scale"],
            "delisted": bool(mapping.get("delisted")),
            "source_url": VISION_BASE,
            "imported_files": imported_all,
            "updated_at": _utc_iso(),
            "note": (
                "官方归档逐文件 sha256 校验；1000系合约价格未换算（scale 字段）；"
                "缺月/缺日如实留缺口不插值；月度包不含当月，coverage 止于最后闭合期"
            ),
        })
        datasets_meta = (
            provenance.get("datasets")
            if isinstance(provenance.get("datasets"), dict)
            else {}
        )
        meta = {**_frame_summary(merged), "updated_at": _utc_iso()}
        if dataset == "metrics_1d":
            meta["time_quality"] = metrics_time_quality(merged)
        if dataset == "funding" and len(merged):
            # 结算间隔是归档列之一；逐 symbol 登记见过的间隔（替代被 451 封锁的 fundingInfo）
            meta["intervals_seen_hours"] = sorted(
                float(v) for v in pd.unique(merged["funding_interval_hours"])
            )
        datasets_meta[dataset] = meta
        provenance["datasets"] = datasets_meta
        _atomic_write_json(folder / "provenance.json", provenance)

    batches_completed = 0
    for offset in range(0, len(pending), batch_files):
        batch = pending[offset:offset + batch_files]
        frames: dict[str, pd.DataFrame] = {}
        batch_imports: dict[str, str] = {}
        batch_errors: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            futures = [pool.submit(_one, key) for key in batch]
            for future in as_completed(futures):
                name, sha, frame, err = future.result()
                if err is not None:
                    batch_errors[name] = err
                else:
                    batch_imports[name] = sha
                    frames[name] = frame

        if frames:
            # futures 完成顺序不确定；相邻归档偶有同一原始时点，必须固定为
            # 文件名（即月份/日期）顺序，让较晚归档确定性覆盖较早归档。
            ordered_frames = [frames[name] for name in sorted(frames)]
            merged = (
                pd.concat([merged, *ordered_frames])
                if not merged.empty
                else pd.concat(ordered_frames)
            )
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
            _atomic_write_parquet(target_path, merged)
        imported.update(batch_imports)
        new_imports.update(batch_imports)
        errors.update(batch_errors)
        _write_checkpoint()
        batches_completed += 1
        if progress is not None:
            progress({
                "ccy": ccy,
                "symbol": symbol,
                "dataset": dataset,
                "batch": batches_completed,
                "files_processed": len(batch),
                "files_imported": len(batch_imports),
                "files_failed": len(batch_errors),
                "files_remaining": len(zip_keys) - len(imported),
                **_frame_summary(merged),
            })

    if not pending:
        # 保持旧行为：幂等重跑仍刷新数据集摘要与 provenance 时间。
        _write_checkpoint()

    # 有文件在档却零行落盘 = 出了结构性问题（如清单误跳过），不许算 ready。
    empty_despite_archive = bool(zip_keys) and merged.empty
    return {
        "ready": not errors and not empty_despite_archive,
        "ccy": ccy,
        "symbol": symbol,
        "dataset": dataset,
        "files_total": len(zip_keys),
        "files_new": len(new_imports),
        "files_failed": len(errors),
        "files_remaining": len(zip_keys) - len(imported),
        "batches_completed": batches_completed,
        "errors": dict(sorted(errors.items())[:5]),
        **({"time_quality": metrics_time_quality(merged)} if dataset == "metrics_1d" else {}),
        **({"error": "归档有文件但落盘零行（清单/解析异常）"} if empty_despite_archive and not errors else {}),
        **_frame_summary(merged),
        "folder": str(folder),
    }


def audit_vision_metrics(
    *,
    root: str | Path = DATA_DIR,
    ccys: tuple[str, ...] | None = None,
) -> dict:
    """只读审计本地 Binance metrics 闭集；不联网、不修复、不填补官方缺观测。"""
    selected = ccys or tuple(BINANCE_SYMBOL_MAP)
    items: list[dict] = []
    for ccy in selected:
        mapping = BINANCE_SYMBOL_MAP.get(ccy)
        if mapping is None:
            items.append({"ccy": ccy, "ready": False, "error": "symbol_not_mapped"})
            continue
        symbol = mapping["symbol"]
        folder = binance_dir(root, symbol)
        target = folder / VISION_DATASETS["metrics_1d"]["target"]
        provenance_path = folder / "provenance.json"
        if not target.is_file() or not provenance_path.is_file():
            items.append({
                "ccy": ccy,
                "symbol": symbol,
                "ready": False,
                "error": "metrics_or_provenance_missing",
            })
            continue
        try:
            frame = pd.read_parquet(target)
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        except Exception as exc:
            items.append({
                "ccy": ccy,
                "symbol": symbol,
                "ready": False,
                "error": f"{type(exc).__name__}: {str(exc)[:160]}",
            })
            continue

        quality = metrics_time_quality(frame)
        dataset_meta = (
            provenance.get("datasets", {}).get("metrics_1d", {})
            if isinstance(provenance.get("datasets"), dict)
            else {}
        )
        imported_all = provenance.get("imported_files")
        imported = (
            imported_all.get("metrics_1d", {})
            if isinstance(imported_all, dict)
            else {}
        )
        summary = _frame_summary(frame)
        checks = {
            "columns_exact": list(frame.columns) == METRICS_COLUMNS,
            "nonempty": not frame.empty,
            "index_unique": bool(frame.index.is_unique),
            "index_monotonic": bool(frame.index.is_monotonic_increasing),
            "minute_grid_ok": bool(quality["minute_grid_ok"]),
            "no_inf": not bool(np_isinf(frame).any().any()),
            "trust_mode": provenance.get("trust_mode") == "binance_vision_archive",
            "symbol_matches": provenance.get("symbol") == symbol,
            "price_scale_matches": provenance.get("price_scale") == mapping["scale"],
            "archive_ledger_present": isinstance(imported, dict) and bool(imported),
            "rows_match_provenance": dataset_meta.get("rows") == summary["rows"],
            "first_matches_provenance": dataset_meta.get("first") == summary["first"],
            "last_matches_provenance": dataset_meta.get("last") == summary["last"],
            "time_quality_matches_provenance": dataset_meta.get("time_quality") == quality,
        }
        items.append({
            "ccy": ccy,
            "symbol": symbol,
            "ready": all(checks.values()),
            "archives": len(imported) if isinstance(imported, dict) else 0,
            "rows": summary["rows"],
            "first": summary["first"],
            "last": summary["last"],
            "missing_cells": int(frame.isna().sum().sum()),
            "time_quality": quality,
            "checks": checks,
        })

    observed_last = [item["last"] for item in items if item.get("last")]
    latest = max(observed_last) if observed_last else None
    for item in items:
        if "checks" not in item:
            continue
        item["checks"]["last_matches_panel"] = item["last"] == latest
        item["ready"] = all(item["checks"].values())

    ready = [item for item in items if item.get("ready")]
    return {
        "passed": len(ready) == len(items) == len(selected),
        "ready": len(ready),
        "total": len(items),
        "latest": latest,
        "archives_total": sum(int(item.get("archives", 0)) for item in items),
        "rows_total": sum(int(item.get("rows", 0)) for item in items),
        "delayed_rows_total": sum(
            int(item.get("time_quality", {}).get("n_delayed_rows", 0)) for item in items
        ),
        "bucket_collisions_total": sum(
            int(item.get("time_quality", {}).get("n_bucket_collisions", 0)) for item in items
        ),
        "items": items,
    }


def probe_delisted_retention(
    symbols: tuple[str, ...] = ("FTTUSDT", "SRMUSDT", "LUNAUSDT"),
    *,
    http_get: Callable[[str], bytes] | None = None,
) -> list[dict]:
    """探针：已退市合约在 Vision 归档里是否仍可得。只报告，不落语料。"""
    out = []
    for symbol in symbols:
        prefix = f"data/futures/um/monthly/klines/{symbol}/1h/"
        try:
            keys = [k for k in list_vision_keys(prefix, http_get=http_get) if k.endswith(".zip")]
            out.append({
                "symbol": symbol,
                "monthly_kline_zips": len(keys),
                "first": Path(keys[0]).name if keys else None,
                "last": Path(keys[-1]).name if keys else None,
            })
        except Exception as exc:
            out.append({"symbol": symbol, "error": f"{type(exc).__name__}: {str(exc)[:120]}"})
    return out
