"""每日市场结构简报：把已收官程序的唯一正资产变成只读决策支持。

背景（施工书 T6）：v2 程序唯一的阳性发现是 72h 跨币 basis 张力择时
（门 7 五次独立通过），但 DSR 0.13 << 注册门槛 2.97——**信号是真的、太小、
不构成策略**。本简报把"当前市场结构处于历史什么位置"做成状态快照，
明确不是信号、不给方向。

硬边界（写进制品，不只写文档）：
- **只有状态分位数**：当前值处于自身历史的第几分位。没有方向建议、
  没有预期收益、没有模拟盈亏、没有任何"该做什么"。
- 只读本地语料（OKX 1h basis/funding/ohlcv + rubik OI parquet），不联网。
- 确定性：同一份输入 -> 逐字节相同的 payload 与 SHA256（生成时间戳与壁钟龄
  单列在 payload 之外，不进哈希）。
- 每个输入的新鲜度如实标注；缺失/落后的数据显示为缺失，不插值。四条流全覆盖：
  basis/funding/ohlcv/rubik oi_1D（见 `TRACKED_STREAMS`）。
- **截面读数只取同一时点**：`cross_z_std` 与 `cross_z_std_pctile` 同源于一条
  截面标准差序列的末点，并披露 `cross_section_ts` 与入选币数；`per_symbol.basis_z`
  仍是各币自己的最后一根（配 freshness 看），二者口径不同、刻意不混用。

排序键口径说明：逐币 basis z 用 **expanding z**（对齐 v2 模板二"vs 自身
历史"的要害论证——按水平排序=押静态名单），但这是**展示口径**，与矿机
执行壳无代码共享；简报不做任何事件结算。
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from quantbox.core.hashing import sha256_payload as _sha256_payload
from quantbox.data.crypto_universe import (
    COLLECT_CCYS,
    universe_fingerprint,
    universe_layers,
)
from quantbox.data.perpetual import _atomic_write_json, _utc_iso
from quantbox.paths import DATA_DIR, REPORTS_DIR

BRIEF_SCHEMA_VERSION = "1.0.0"
# 落盘文档里**不属于 hashed payload** 的键。写方与读方共用这一份定义，
# 否则以后加一个文档级字段就会让 web 侧的哈希校验假报无效。
DOCUMENT_ONLY_FIELDS = ("payload_sha256", "generated_at", "as_of_age_hours")
DISCLAIMER = (
    "本简报不构成交易信号。其唯一相关的已验证发现（72h 跨币 basis 张力择时）"
    "DSR=0.13，远低于注册门槛 2.97，已随 v2 程序于 2026-08-18 收官封存。"
    "这里只有状态分位数，没有方向建议。"
)
# 与研究白名单同源的展示币集；简报是只读展示，缺数据的币如实标缺失。
BRIEF_MIN_HISTORY_ROWS = 24 * 30  # 逐币至少 30 天历史才给分位数
CROSS_SECTION_MIN_SYMBOLS = 8  # 少于此数不给任何截面读数
# 截面时点相对 as_of 的最大龄。没有这道闸时，"最后一个同时有效>=8 的时点"会一路
# 回退到历史深处：实测只有 5 个币是当期时，截面回退到 100 小时前，而
# n_symbols_lagging_cross_section 读作 0（因为那个旧时点上大家都在），页面看着健康。
# 超龄即**不给读数**（fail-closed），但把时点与龄如实报出来说明为什么没有。
CROSS_SECTION_MAX_AGE_HOURS = 6
# z 口径版本：这是**展示口径**，与冻结研究的特征函数不同源（后者
# `v2_execution_shell.basis_zscore_series`：热身 24*60 根、含当期点、ddof=1）。
# 两者算出的分位实测差约 1 个分位（71.98 vs 73.06），故必须版本化披露，
# 不能让读者以为简报数字就是那个已验证资产的数字。
Z_FORMULA = {
    "definition": "expanding_z",
    "min_history_rows": BRIEF_MIN_HISTORY_ROWS,
    "excludes_current_point": True,
    "ddof": 0,
    "note": (
        "展示口径；与冻结研究特征 v2_execution_shell.basis_zscore_series"
        "（热身 1440 根 / 含当期点 / ddof=1）不同源，数值不可互换引用"
    ),
}
# 相对快照时点落后超过此时长，记入顶层 stale_inputs（与 web 壁钟 36h 同门槛）。
# 壁钟龄（as_of vs now）不进 hashed payload：同一份语料必须逐字节相同；
# 它作为**不进哈希的文档级字段** as_of_age_hours 与 generated_at 并列落盘，
# 这样直接读 JSON 的消费方也能看见"整份语料一起冻住"这种均匀腐烂
# （均匀腐烂时 as_of 随语料一起后退，逐流 hours_behind 全是 0）。
STALE_INPUT_HOURS = 36
# 日频流不用小时门槛。理由是实测的：采集器保留**在途 1D 桶**（`end_ms=now` +
# 固定重拉最后 2 个周期），所以 00:20 采集、00:50 出简报时健康桶龄只有 ~8h50m，
# 漏跑一次是 ~32h50m，漏跑两次才 ~56h50m——48h 的小时门槛要连漏两次才报警。
# 本机真实语料就有 35 个币的 oi_1D 落后 40h（整整漏了一天）而一个都没被报出来。
# 改为**日历桶口径**：末桶所在日比 as_of 所在日早超过 1 天即为落后（健康=1 天，
# 漏一次=2 天），与采集节奏同构，且仍是 as_of 的纯函数（可进 payload 哈希）。
DAILY_BUCKET_STREAMS = ("oi_1D",)
DAILY_BUCKET_MAX_DAYS_BEHIND = 1
# 逐输入新鲜度覆盖的流（写进制品，使覆盖面可审计而不是靠读代码推断）。
TRACKED_STREAMS = ("basis_1h", "funding", "ohlcv_1h", "oi_1D")


def _okx_root(root: str | Path) -> Path:
    return Path(root) / "crypto_perp" / "okx"


def _present_symbol_ccys(root: str | Path) -> list[str]:
    """盘上现有的 `<CCY>-USDT-SWAP` 目录（**不要求** basis 文件存在）。

    要求文件存在会让"文件被删/写坏"表现为该币**退出简报**而不是记一条 missing。
    目录整体被删这一层由声明式宇宙 `COLLECT_CCYS` 兜住（§41.10 裁定）。
    """
    base = _okx_root(root)
    if not base.exists():
        return []
    return sorted(
        p.name.split("-")[0] for p in base.iterdir()
        if p.is_dir() and p.name.endswith("-USDT-SWAP")
    )


def _symbol_dir(root: str | Path, ccy: str) -> Path:
    return _okx_root(root) / f"{ccy}-USDT-SWAP"


def _collector_status(root: str | Path, ccys: list[str]) -> dict:
    """读采集器**已有的**自述制品，把"上次采集成功没有"变成简报里的字段。

    数据早就在盘上，只是简报此前不读：`manifest_<tf>.json` 有 `ready` / `errors`
    / `captured_at`（perp-data update 写），rubik `provenance.json` 有
    `periods.1D.updated_at`。所以不必新建控制面 schema、也不必改任何采集器，
    就能让页面显示"续采已红"，而不是靠猜文件时间（§41.10 裁定 ②）。

    这里只放**制品里记录的时间戳**（同一份语料 -> 同样的值，可进 payload 哈希）；
    "距今多久"这种壁钟量由 web 层另算。
    """
    per_ccy: dict[str, dict] = {}
    not_ready: list[str] = []
    for ccy in ccys:
        entry: dict = {}
        manifest_path = _symbol_dir(root, ccy) / "manifest_1h.json"
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                manifest = {"ready": False, "errors": {"manifest": "unreadable"}}
            entry["perp_update"] = {
                "ready": bool(manifest.get("ready")),
                "captured_at": manifest.get("captured_at"),
                "errors": sorted((manifest.get("errors") or {}).keys()),
            }
            if not manifest.get("ready"):
                not_ready.append(ccy)
        else:
            entry["perp_update"] = {"ready": None, "captured_at": None, "errors": []}
        oi_prov = _okx_root(root) / "rubik_oi" / ccy / "provenance.json"
        if oi_prov.exists():
            try:
                prov = json.loads(oi_prov.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                prov = {}
            period = ((prov.get("periods") or {}).get("1D") or {})
            entry["rubik_oi"] = {
                "updated_at": period.get("updated_at"),
                "last_bucket": period.get("last"),
            }
        per_ccy[ccy] = entry
    return {
        "source": "existing_collector_artifacts",
        "n_not_ready": len(not_ready),
        "ccys_not_ready": sorted(not_ready),
        "per_ccy": {k: per_ccy[k] for k in sorted(per_ccy)},
    }


def _expanding_z_last(series: pd.Series) -> float | None:
    """最后一个观测相对自身全部历史（不含未来）的 z。样本不足给 None。"""
    values = series.dropna()
    if len(values) < BRIEF_MIN_HISTORY_ROWS:
        return None
    history = values.iloc[:-1]
    std = float(history.std(ddof=0))
    if not math.isfinite(std) or std <= 0:
        return None
    z = (float(values.iloc[-1]) - float(history.mean())) / std
    return round(z, 4) if math.isfinite(z) else None


def _expanding_z_series(series: pd.Series) -> pd.Series:
    """逐点 expanding z（每点只用它之前的历史，与 `_expanding_z_last` 同口径）。"""
    values = series.dropna()
    if len(values) < BRIEF_MIN_HISTORY_ROWS:
        return pd.Series(dtype="float64")
    prior = values.shift(1)
    # last() 在总长 720 时用 719 点历史；min_periods 对齐该门槛。
    mean = prior.expanding(min_periods=BRIEF_MIN_HISTORY_ROWS - 1).mean()
    std = prior.expanding(min_periods=BRIEF_MIN_HISTORY_ROWS - 1).std(ddof=0)
    z = (values - mean) / std
    return z.where(std > 0).replace([math.inf, -math.inf], math.nan)


def _cross_section_z_matrix(basis_by_ccy: dict[str, pd.Series]) -> pd.DataFrame:
    """逐币 expanding z 对齐成 时点 × 币 矩阵（截面读数与其历史的唯一真相）。"""
    z_cols = {}
    for ccy, series in basis_by_ccy.items():
        z = _expanding_z_series(series)
        if len(z):
            z_cols[ccy] = z
    if not z_cols:
        return pd.DataFrame()
    return pd.DataFrame(z_cols).sort_index()


def _cross_section_std_history(matrix: pd.DataFrame) -> pd.Series:
    """逐时点截面标准差，只保留同时有效币数达标的时点。"""
    if matrix.empty:
        return pd.Series(dtype="float64")
    valid = matrix.notna().sum(axis=1)
    return matrix.std(axis=1, ddof=0).where(valid >= CROSS_SECTION_MIN_SYMBOLS).dropna()


def _std_history_pctile(cross_std: pd.Series, value: float) -> float | None:
    """给定值在截面标准差历史（日频）里的分位。样本不足给 None。"""
    if len(cross_std) < 30:
        return None
    # 日频：同一指标的历史分位不需要小时分辨率，省掉 24 倍重复点。
    daily = cross_std.resample("1D").last().dropna()
    if len(daily) < 30:
        daily = cross_std
    return round(float((daily <= value).mean()) * 100.0, 2)


def _percentile_of_last(series: pd.Series) -> float | None:
    values = series.dropna()
    if len(values) < BRIEF_MIN_HISTORY_ROWS:
        return None
    last = float(values.iloc[-1])
    rank = float((values <= last).mean())
    return round(rank * 100.0, 2)


def _freshness(index: pd.DatetimeIndex, as_of: pd.Timestamp) -> dict:
    if len(index) == 0:
        return {"rows": 0, "last": None, "hours_behind": None}
    last = pd.Timestamp(index[-1])
    return {
        "rows": int(len(index)),
        "last": str(last),
        "hours_behind": round(float((as_of - last).total_seconds()) / 3600.0, 2),
    }


def _is_stale(stream: str, info: dict, as_of: pd.Timestamp) -> tuple[bool, dict]:
    """判定一条流是否落后，并给出判据字段（小时门槛 / 日历桶口径）。"""
    if stream in DAILY_BUCKET_STREAMS:
        days = int((as_of.normalize() - pd.Timestamp(info["last"]).normalize()).days)
        return days > DAILY_BUCKET_MAX_DAYS_BEHIND, {
            "criterion": "daily_bucket",
            "days_behind": days,
            "max_days_behind": DAILY_BUCKET_MAX_DAYS_BEHIND,
        }
    behind = info.get("hours_behind")
    return bool(behind is not None and behind > STALE_INPUT_HOURS), {
        "criterion": "hours",
        "threshold_hours": STALE_INPUT_HOURS,
    }


def _stale_inputs(
    per_symbol: dict[str, dict],
    *,
    as_of: pd.Timestamp,
    expected_ccys: Sequence[str],
    extra: list[tuple[str, str, dict]] | None = None,
    oi_coverage: dict | None = None,
) -> dict:
    """相对 as_of 的语料内落后/缺失汇总。壁钟龄由 write_brief/web 按 as_of 另算。

    覆盖 `TRACKED_STREAMS` 全部四条流：basis/funding（简报头条输入）、ohlcv
    （price_chg_7d 与象限表的另一条腿）、rubik oi_1D（滑窗资产，断了不可回补）。
    `extra` 收留"有 OI 但没有 basis 目录"这类不在 per_symbol 里的输入。

    判定只针对**声明宇宙**（`COLLECT_CCYS`）：目录整体消失 -> 四条流全记 missing；
    盘上多出来的币走 `unexpected`，如实列出但不参与判定（否则本机 11 个从来没有
    OI 的展示币会让页面永久变黄）。
    """
    expected = set(expected_ccys)
    entries: list[tuple[str, str, dict]] = [
        (ccy, stream, info)
        for ccy, entry in per_symbol.items()
        for stream, info in (entry.get("freshness") or {}).items()
    ]
    entries.extend(extra or [])
    # 声明存在却连目录都没有的币：四条流全部记缺失，这一层文件系统反推不出来。
    absent_ccys = sorted(expected - set(per_symbol))
    unexpected_ccys = sorted(set(per_symbol) - expected)
    stale: list[dict] = []
    missing: list[dict] = [
        {"ccy": ccy, "stream": stream, "reason": "symbol_dir_absent"}
        for ccy in absent_ccys for stream in sorted(TRACKED_STREAMS)
    ]
    unexpected: list[dict] = []
    for ccy, stream, info in list(entries):
        if ccy in expected:
            continue
        entries.remove((ccy, stream, info))
        unexpected.append({
            "ccy": ccy, "stream": stream,
            "rows": (info or {}).get("rows", 0),
            "last": (info or {}).get("last"),
            "hours_behind": (info or {}).get("hours_behind"),
        })
    for ccy, stream, info in entries:
        if not info or not info.get("rows") or info.get("last") is None:
            missing.append({"ccy": ccy, "stream": stream})
            continue
        is_stale, criterion = _is_stale(stream, info, as_of)
        if is_stale:
            stale.append({
                "ccy": ccy,
                "stream": stream,
                "hours_behind": info.get("hours_behind"),
                "last": info.get("last"),
                **criterion,
            })
    stale.sort(key=lambda item: (-(item["hours_behind"] or 0.0), item["ccy"], item["stream"]))
    missing.sort(key=lambda item: (item["ccy"], item["stream"]))
    unexpected.sort(key=lambda item: (item["ccy"], item["stream"]))
    coverage = oi_coverage or {}
    # 整条流消失（rubik_oi 根目录不在，或一个币的 OI 都没有）= 一定出错了，拉红。
    # 单个币缺 OI 只列出不拉红：没有版本化 universe 清单时，无法区分"该有却没了"
    # 与"本来就不在 OI 宇宙里"（本机 41 币里有 6 个展示币从来没有 OI）。
    oi_stream_gone = bool(coverage) and (
        not coverage.get("root_present") or coverage.get("n_with_oi") == 0
    )
    return {
        "threshold_hours": STALE_INPUT_HOURS,
        "daily_bucket_streams": sorted(DAILY_BUCKET_STREAMS),
        "daily_bucket_max_days_behind": DAILY_BUCKET_MAX_DAYS_BEHIND,
        "streams_tracked": sorted(TRACKED_STREAMS),
        "expected_universe": {
            "n_expected": len(expected),
            "n_present": len(expected & set(per_symbol)),
            "absent_ccys": absent_ccys,
            "unexpected_ccys": unexpected_ccys,
            "fingerprint": universe_fingerprint(),
        },
        "n_stale": len(stale),
        "n_missing": len(missing),
        "stale": stale,
        "missing": missing,
        # 声明宇宙之外的币：照常展示、如实列出，但不参与 inputs_aligned 判定。
        "unexpected": unexpected,
        "oi_coverage": coverage,
        "oi_stream_gone": oi_stream_gone,
        "inputs_aligned": not stale and not missing and not oi_stream_gone and bool(entries),
    }


def _as_of_age_hours(as_of: str, generated_at: str) -> float | None:
    """快照语料距生成时刻的壁钟龄（小时）。文档级字段，不进 payload 哈希。"""
    try:
        as_of_ts = pd.Timestamp(as_of)
        generated_ts = pd.Timestamp(generated_at)
        if as_of_ts.tzinfo is None:
            as_of_ts = as_of_ts.tz_localize("UTC")
        if generated_ts.tzinfo is None:
            generated_ts = generated_ts.tz_localize("UTC")
    except (TypeError, ValueError):
        return None
    return round(max((generated_ts - as_of_ts).total_seconds() / 3600.0, 0.0), 2)


def build_brief(
    *,
    root: str | Path = DATA_DIR,
    as_of: str | None = None,
    expected_ccys: Sequence[str] | None = None,
) -> dict:
    """构建简报 payload（纯函数：同输入同输出；as_of 缺省取语料最新时刻）。

    `expected_ccys` 缺省 = 声明宇宙 `COLLECT_CCYS`（35）。留成参数是为了让测试
    与"只播种了一部分语料"的机器能声明自己的期望集，而不是把判定退化成
    "现存文件就是全部"——后者正是被审查方打掉的假绿。
    """
    expected = tuple(sorted(expected_ccys if expected_ccys is not None else COLLECT_CCYS))
    per_symbol: dict[str, dict] = {}
    latest_seen: pd.Timestamp | None = None

    frames: dict[str, dict[str, pd.DataFrame]] = {}
    for ccy in sorted(_present_symbol_ccys(root)):
        folder = _symbol_dir(root, ccy)
        loaded: dict[str, pd.DataFrame] = {}
        for name in ("basis_1h", "funding", "ohlcv_1h"):
            path = folder / f"{name}.parquet"
            loaded[name] = pd.read_parquet(path) if path.exists() else pd.DataFrame()
        frames[ccy] = loaded
        for frame in loaded.values():
            if len(frame):
                ts = pd.Timestamp(frame.index[-1])
                latest_seen = ts if latest_seen is None else max(latest_seen, ts)

    as_of_ts = pd.Timestamp(as_of) if as_of else (latest_seen or pd.Timestamp(0))

    basis_z_by_ccy: dict[str, float] = {}
    basis_series_by_ccy: dict[str, pd.Series] = {}
    for ccy, loaded in frames.items():
        basis = loaded["basis_1h"]
        funding = loaded["funding"]
        ohlcv = loaded["ohlcv_1h"]
        entry: dict = {
            "freshness": {
                "basis_1h": _freshness(basis.index if len(basis) else pd.DatetimeIndex([]), as_of_ts),
                "funding": _freshness(funding.index if len(funding) else pd.DatetimeIndex([]), as_of_ts),
                # ohlcv 是 price_chg_7d 与 OI 象限表的另一条腿，同样要监控。
                "ohlcv_1h": _freshness(ohlcv.index if len(ohlcv) else pd.DatetimeIndex([]), as_of_ts),
            },
        }
        if len(basis) and "mark_basis_bps" in basis.columns:
            window = basis.loc[basis.index <= as_of_ts, "mark_basis_bps"]
            z = _expanding_z_last(window)
            entry["basis_z"] = z
            entry["basis_bps_last"] = round(float(window.iloc[-1]), 4) if len(window) else None
            if len(window):
                basis_series_by_ccy[ccy] = window
            if z is not None:
                basis_z_by_ccy[ccy] = z
        if len(funding) and "rate" in funding.columns:
            window = funding.loc[funding.index <= as_of_ts, "rate"]
            entry["funding_z"] = _expanding_z_last(window)
            entry["funding_pctile"] = _percentile_of_last(window)
            entry["funding_last"] = round(float(window.iloc[-1]), 8) if len(window) else None
        if len(ohlcv) and "close" in ohlcv.columns:
            closes = ohlcv.loc[ohlcv.index <= as_of_ts, "close"]
            if len(closes) > 24 * 7:
                entry["price_chg_7d_pct"] = round(
                    (float(closes.iloc[-1]) / float(closes.iloc[-24 * 7 - 1]) - 1.0) * 100.0, 3,
                )
        per_symbol[ccy] = entry

    # 跨币 basis 离散度：**同一时点**的横截面标准差 + 该时点两端极值币。
    # 当前值与其历史分位取自同一条序列的同一个末点。此前当前值用"各币各自最后
    # 一行"（参差时点）、分位用"同时有效>=8 的末点"，两个数不同源：语料参差时
    # 实测 cross_z_std=0.6961(n=41,混 7/12 与 8/18) 而 71.98 是 0.5719(n=11)
    # 的分位，差 14 个分位。截面时点与入选币数一并披露。
    z_matrix = _cross_section_z_matrix(basis_series_by_ccy)
    cross_std_history = _cross_section_std_history(z_matrix)
    dispersion: dict = {
        "n_symbols_with_z": len(basis_z_by_ccy),
        "min_symbols_required": CROSS_SECTION_MIN_SYMBOLS,
    }
    dispersion["cross_section_max_age_hours"] = CROSS_SECTION_MAX_AGE_HOURS
    dispersion["z_formula"] = dict(Z_FORMULA)
    cross_ts = cross_std_history.index[-1] if len(cross_std_history) else None
    cross_age = None if cross_ts is None else round(
        float((as_of_ts - cross_ts).total_seconds()) / 3600.0, 2,
    )
    if cross_ts is not None:
        dispersion["cross_section_ts"] = str(cross_ts)
        dispersion["cross_section_age_hours"] = cross_age
    if cross_ts is not None and cross_age is not None and cross_age > CROSS_SECTION_MAX_AGE_HOURS:
        # 最新的同时点截面已经太旧：不给读数，只说明为什么。
        dispersion["note"] = (
            f"最新同时点截面龄 {cross_age}h > {CROSS_SECTION_MAX_AGE_HOURS}h，不给截面读数"
        )
        dispersion["n_symbols_in_cross_section"] = int(len(z_matrix.loc[cross_ts].dropna()))
    elif cross_ts is not None:
        row = z_matrix.loc[cross_ts].dropna()
        cross_std_raw = float(cross_std_history.iloc[-1])
        dispersion.update({
            "n_symbols_in_cross_section": int(len(row)),
            "n_symbols_lagging_cross_section": max(0, len(basis_z_by_ccy) - int(len(row))),
            "cross_z_std": round(cross_std_raw, 4),
            "cross_z_std_pctile": _std_history_pctile(cross_std_history, cross_std_raw),
            "cross_z_spread": round(float(row.max() - row.min()), 4),
            "most_stretched_high": {
                "ccy": str(row.idxmax()), "z": round(float(row.max()), 4),
            },
            "most_stretched_low": {
                "ccy": str(row.idxmin()), "z": round(float(row.min()), 4),
            },
        })
    else:
        dispersion["note"] = f"同时有效币数 <{CROSS_SECTION_MIN_SYMBOLS}，不给截面读数"

    funding_extremes = sorted(
        (
            {"ccy": ccy, "funding_z": e["funding_z"], "funding_pctile": e.get("funding_pctile")}
            for ccy, e in per_symbol.items()
            if e.get("funding_z") is not None and abs(e["funding_z"]) >= 2.0
        ),
        key=lambda item: -abs(item["funding_z"]),
    )

    # OI 象限（rubik 1D，纯展示）：OI 7 天变化 vs 价格 7 天变化
    oi_quadrants: list[dict] = []
    extra_freshness: list[tuple[str, str, dict]] = []
    oi_root = _okx_root(root) / "rubik_oi"
    oi_ccys: set[str] = set()
    if oi_root.exists():
        for folder in sorted(oi_root.iterdir()):
            if not folder.is_dir():
                continue
            path = folder / "oi_1D.parquet"
            # 目录在而 parquet 不在 = 该币的 OI 消失了，必须记成 missing；
            # 早先的 `continue` 会让这种情形彻底隐形。
            oi = pd.read_parquet(path) if path.exists() else pd.DataFrame()
            if len(oi):
                oi = oi.loc[oi.index <= as_of_ts]
            # OI 是滑窗资产（断了不可回补），新鲜度必须进 stale_inputs——哪怕行数
            # 不够画象限。有 OI 但没有 basis 目录的币走 extra，不混进 per_symbol。
            oi_fresh = _freshness(oi.index if len(oi) else pd.DatetimeIndex([]), as_of_ts)
            oi_ccys.add(folder.name)
            if folder.name in per_symbol:
                per_symbol[folder.name]["freshness"]["oi_1D"] = oi_fresh
            else:
                extra_freshness.append((folder.name, "oi_1D", oi_fresh))
            if len(oi) < 8:
                continue
            oi_chg = (float(oi["open_interest_usd"].iloc[-1]) /
                      float(oi["open_interest_usd"].iloc[-8]) - 1.0) * 100.0
            price_chg = per_symbol.get(folder.name, {}).get("price_chg_7d_pct")
            quadrant = None
            if price_chg is not None:
                quadrant = ("oi_up" if oi_chg >= 0 else "oi_down") + \
                           ("_price_up" if price_chg >= 0 else "_price_down")
            oi_quadrants.append({
                "ccy": folder.name,
                "oi_chg_7d_pct": round(oi_chg, 3),
                "price_chg_7d_pct": price_chg,
                "quadrant": quadrant,
                "oi_last_day": str(oi.index[-1]),
            })

    payload = {
        "schema_version": BRIEF_SCHEMA_VERSION,
        "disclaimer": DISCLAIMER,
        "as_of": str(as_of_ts),
        "basis_dispersion": dispersion,
        "funding_extremes_abs_z_ge_2": funding_extremes,
        "oi_quadrants_display_only": oi_quadrants,
        "per_symbol": {k: per_symbol[k] for k in sorted(per_symbol)},
        "universe": universe_layers(),
        # 采集器自述（读已有制品，不新建控制面、不改采集器）：让"续采已红"能被看见。
        "collector_status": _collector_status(root, list(expected)),
        "stale_inputs": _stale_inputs(
            per_symbol,
            as_of=as_of_ts,
            expected_ccys=expected,
            extra=extra_freshness,
            oi_coverage={
                "root_present": bool(oi_root.exists()),
                # 覆盖率只按声明宇宙算：展示币本来就不在 OI 宇宙里。
                "n_expected": len(expected),
                "n_with_oi": len(oi_ccys & set(expected)),
                "ccys_without_oi": sorted(set(expected) - oi_ccys),
            },
        ),
    }
    return payload


def write_brief(
    *,
    root: str | Path = DATA_DIR,
    reports_root: str | Path = REPORTS_DIR,
    as_of: str | None = None,
    expected_ccys: Sequence[str] | None = None,
) -> dict:
    """落盘 reports/crypto_market_structure/brief_<date>.json（payload 哈希不含生成时间）。"""
    payload = build_brief(root=root, as_of=as_of, expected_ccys=expected_ccys)
    digest = _sha256_payload(payload)
    date_key = str(payload["as_of"])[:10].replace("-", "")
    out_dir = Path(reports_root) / "crypto_market_structure"
    out_path = out_dir / f"brief_{date_key}.json"
    generated_at = _utc_iso()
    # as_of_age_hours 与 generated_at 同层、**不进 payload 哈希**（同一份语料仍
    # 逐字节相同）。没有它时，整份语料一起冻住的均匀腐烂在制品里看不出来：
    # as_of 随语料后退，逐流 hours_behind 全是 0，inputs_aligned 还报 true。
    document = {
        **payload,
        "payload_sha256": digest,
        "generated_at": generated_at,
        "as_of_age_hours": _as_of_age_hours(payload["as_of"], generated_at),
    }
    _atomic_write_json(out_path, document)
    return {
        "path": str(out_path),
        "payload_sha256": digest,
        "as_of": payload["as_of"],
        "as_of_age_hours": document["as_of_age_hours"],
        "n_symbols": len(payload["per_symbol"]),
        "n_funding_extremes": len(payload["funding_extremes_abs_z_ge_2"]),
    }
