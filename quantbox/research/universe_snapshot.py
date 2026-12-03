"""PIT 动态币池构建器（crossasset_epoch_v2_protocol.json 的 U3-B 实现）。

每个历史时点只用当时已知信息决定哪些币可交易，避免幸存者偏差。
规则（协议冻结，提交后不得根据结果修改）：
- 已上市（specs.okx.listTime <= 当日）
- 至少 180 天历史（listTime 到当日 >= 180d）
- 过去 30 天滚动成交额/数据完整性达门槛
- 排除稳定币/杠杆代币/重基代币/规格异常/长期缺数据
- 上市前绝不回填，下市后强制退出
- 若无法取得历史下市合约，标 survivorship_limited=true

输出：universe snapshot JSON，每个调仓日记录 eligible/ineligible + 原因 + 滚动流动性。
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from quantbox.paths import DATA_DIR
from quantbox.research.history_sandbox import (
    clamp_to_history_sandbox,
    history_sandbox_cutoff,
)
from quantbox.research.swing_backtest import (
    detect_funding_gaps,
    interval_overlaps_known_funding_gap,
    _merge_gap_intervals,
)

# 规则版本：任何资格口径变更都必须提升此版本并让旧 snapshot 失效。
RULE_VERSION = "u3c2_v1_full_dimension_pit"

# 协议冻结的资格参数（crossasset_epoch_v2_protocol.json）
MIN_HISTORY_DAYS = 180
ROLLING_LIQUIDITY_WINDOW_DAYS = 30
ROLLING_LIQUIDITY_THRESHOLD_USDT = 1_000_000  # 30天滚动日均成交额 >= 100万 USDT
MIN_DATA_INTEGRITY_RATIO = 0.95  # 30天窗口内有效1h bar占比 >= 95%
FUNDING_LOOKBACK_DAYS = 7  # funding 排名所需过去7天数据必须完整（无空洞）
# 全维度：调仓日必须同时具备以下每类数据（当日+所需回看区间可用且对齐）。
REQUIRED_DIMENSIONS = ("ohlcv", "mark", "index", "basis")

# 排除清单（粗筛，PIT 时再细筛）
STABLECOINS = {"USDT", "USDC", "TUSD", "DAI", "FDUSD", "USD1"}
STOCK_TOKENS = {
    "AAPL", "AMZN", "AMD", "ADBE", "ALAB", "AAOI", "AMAT", "ANTHROPIC",
    "GOOGL", "MSTR", "COIN", "HOOD", "NFLX", "NVDA", "META", "MSFT",
    "TSLA", "BABA", "NIO", "PLTR", "SNDK", "MU", "SPCX", "SKHYNIX",
}
COMMODITY_LEVER_TOKENS = {"XAU", "XPL", "SLX", "CL", "SOXL", "TRUMP", "MAGA"}
EXCLUDED_BASES = STABLECOINS | STOCK_TOKENS | COMMODITY_LEVER_TOKENS


def _load_specs(symbol_dir: Path) -> dict | None:
    """读取 specs.jsonl，返回最新一条 spec（含 listTime/state/ctValCcy）。"""
    specs_file = symbol_dir / "specs.jsonl"
    if not specs_file.exists():
        return None
    lines = [l.strip() for l in specs_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not lines:
        return None
    # 取最后一条（最新 spec 快照）
    spec = json.loads(lines[-1])
    return spec


def _load_ohlcv(symbol_dir: Path) -> pd.DataFrame | None:
    """读取 ohlcv_1h.parquet，返回含 volume 的 DataFrame。"""
    ohlcv_file = symbol_dir / "ohlcv_1h.parquet"
    if not ohlcv_file.exists():
        return None
    try:
        df = pd.read_parquet(ohlcv_file)
        if "volume" not in df.columns:
            return None
        # 与 `_load_dim_frame` 对齐：这里原先既不校验索引类型也不归一时区，而下游
        # 全部拿 naive 时间戳做比较——tz-aware 语料今天就会在比较处抛错、然后被
        # 本函数的 except 静默吞成 None（币被判 no_ohlcv）。补齐这两步既消掉那个
        # 静默降级，也让沙盒截断的前置条件成立（截断对 tz-aware 是 fail-closed）。
        if not isinstance(df.index, pd.DatetimeIndex):
            return None
        if df.index.tz is not None:
            df.index = df.index.tz_convert("UTC").tz_localize(None)
        return clamp_to_history_sandbox(df, name=f"{symbol_dir.name} ohlcv_1h")
    except Exception:
        return None


def _load_dim_frame(symbol_dir: Path, name: str) -> pd.DataFrame | None:
    """读取 mark_1h/index_1h/basis_1h/ohlcv_1h parquet，统一 naive UTC 索引。"""
    fname = f"{name}_1h.parquet"
    path = symbol_dir / fname
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        if not isinstance(df.index, pd.DatetimeIndex):
            return None
        if df.index.tz is not None:
            df.index = df.index.tz_convert("UTC").tz_localize(None)
        return clamp_to_history_sandbox(df.sort_index(), name=f"{symbol_dir.name} {name}_1h")
    except Exception:
        return None


def _load_funding_frame(symbol_dir: Path) -> pd.DataFrame | None:
    """读取 funding.parquet（rate 列），naive UTC。"""
    path = symbol_dir / "funding.parquet"
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        if "rate" not in df.columns or not isinstance(df.index, pd.DatetimeIndex):
            return None
        if df.index.tz is not None:
            df.index = df.index.tz_convert("UTC").tz_localize(None)
        # 截断放在 `detect_funding_gaps` 之前（调用方顺序），空洞检测因此与逐日
        # 资格判定看到同一份 funding 序列。砍尾不会造出内部空洞：末端保留的两个
        # 结算点之间的间隔没有变化。
        return clamp_to_history_sandbox(df.sort_index(), name=f"{symbol_dir.name} funding")
    except Exception:
        return None


def _load_known_gaps(symbol_dir: Path) -> list[dict]:
    """读取手工登记的 funding 空洞。"""
    path = symbol_dir / "funding_known_gaps.json"
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload.get("gaps") or []
    except Exception:
        return []


def _listing_date(spec: dict) -> datetime | None:
    """从 spec 提取上市时间（UTC naive）。"""
    okx = spec.get("okx", {})
    list_time_ms = okx.get("listTime")
    if not list_time_ms:
        return None
    try:
        return datetime.utcfromtimestamp(int(list_time_ms) / 1000.0)
    except (ValueError, TypeError):
        return None


def _is_excluded_base(spec: dict) -> bool:
    """检查 base 是否在排除清单（稳定币/股票/商品/杠杆）。"""
    unified = spec.get("unified", {})
    base = unified.get("base", "")
    return base in EXCLUDED_BASES


def compute_universe_snapshot(
    symbols: list[str],
    *,
    rebalance_dates: list[datetime] | None = None,
    root: Path | str = DATA_DIR,
    exchange_id: str = "okx",
    require_all_dimensions: bool = True,
    funding_lookback_days: int = FUNDING_LOOKBACK_DAYS,
    historical_delisted_contracts_provided: bool = False,
    data_fingerprint: str | None = None,
) -> dict:
    """构建 PIT 动态币池快照（U3-C2：全维度 PIT 资格 + 幸存者留痕）。

    对每个调仓日，判定每个 symbol 是否 eligible，只用当时已知信息（listTime <= 调仓日、
    且当日+所需回看区间的**全维度**数据可用）。全维度 = OHLCV/mark/index/basis 当日及
    30 天回看窗覆盖，且 funding 过去 funding_lookback_days 天无空洞（含检测出的未登记空洞）。

    survivorship_limited 规则（5.13.3）：当前下载清单来自 2026-07-12 仍 live 的合约，
    无法覆盖历史下市但曾可交易的合约。除非显式传入
    historical_delisted_contracts_provided=True 且输入中无非 live 合约，否则一律
    survivorship_limited=True，并写 survivorship_limited_reason。

    默认调仓日按**日级**生成（非小时级），避免 249MB 级冗余输出。

    返回 dict：per_date / symbol_meta / survivorship_limited / survivorship_limited_reason /
    rule_version / symbols_source_hash / data_fingerprint / params。
    """
    root = Path(root)
    perp_root = root / "crypto_perp" / exchange_id
    symbols_source_hash = hashlib.sha256(
        ("|".join(sorted(symbols))).encode("utf-8")
    ).hexdigest()[:16]

    # 1. 加载每个 symbol 的元数据和全维度数据
    symbol_meta = {}
    symbol_ohlcv = {}
    symbol_dims = {}      # sym -> {mark, index, basis} DataFrame
    symbol_funding = {}   # sym -> funding DataFrame
    symbol_gaps = {}      # sym -> 手工登记 ∪ 检测出的 funding 空洞
    symbol_costs = {}     # sym -> bool（costs.json 是否存在）
    non_live_states = []  # 输入中出现的非 live 合约
    for sym in symbols:
        inst_id = sym.replace("/", "-") + "-SWAP"  # BTC/USDT -> BTC-USDT-SWAP
        sym_dir = perp_root / inst_id
        if not sym_dir.exists():
            symbol_meta[sym] = {"status": "no_data_dir", "listing_date": None, "base": None}
            continue
        spec = _load_specs(sym_dir)
        if spec is None:
            symbol_meta[sym] = {"status": "no_specs", "listing_date": None, "base": None}
            continue
        listing = _listing_date(spec)
        base = spec.get("unified", {}).get("base", "")
        excluded = _is_excluded_base(spec)
        state = spec.get("okx", {}).get("state", "unknown")
        if state != "live":
            non_live_states.append(sym)
        symbol_meta[sym] = {
            "status": "loaded",
            "listing_date": listing.isoformat() if listing else None,
            "base": base,
            "excluded_base": excluded,
            "state": state,
            "inst_id": inst_id,
        }
        if not excluded and listing is not None:
            ohlcv = _load_ohlcv(sym_dir)
            if ohlcv is not None:
                symbol_ohlcv[sym] = ohlcv
            symbol_dims[sym] = {
                "mark": _load_dim_frame(sym_dir, "mark"),
                "index": _load_dim_frame(sym_dir, "index"),
                "basis": _load_dim_frame(sym_dir, "basis"),
            }
            funding = _load_funding_frame(sym_dir)
            symbol_funding[sym] = funding
            # 手工登记 ∪ 从序列检测的空洞（与回测闸同源，U3-C1）
            manual_gaps = _load_known_gaps(sym_dir)
            detected = detect_funding_gaps(funding) if funding is not None else []
            symbol_gaps[sym] = _merge_gap_intervals(manual_gaps, detected)
            symbol_costs[sym] = (sym_dir / "costs.json").exists()

    # 2. 确定调仓日（默认按**日级**生成，避免小时级冗余）
    if rebalance_dates is None:
        starts = [df.index.min() for df in symbol_ohlcv.values() if len(df)]
        ends = [df.index.max() for df in symbol_ohlcv.values() if len(df)]
        if not starts:
            return {"per_date": {}, "symbol_meta": symbol_meta, "survivorship_limited": True,
                    "survivorship_limited_reason": "无可用 OHLCV 数据",
                    "rule_version": RULE_VERSION, "symbols_source_hash": symbols_source_hash,
                    "note": "无可用 OHLCV 数据"}
        day_start = pd.Timestamp(min(starts)).normalize()
        # 历史沙盒上界：`max(ends)` 是语料末端，与 swing / funding-carry 两条线的
        # `data_end = mark.index.max()` 是同一个形状。2026-07-12 的那份快照恰好止
        # 于边界**纯属时间巧合**（当天语料正好到那里）；语料刷新后同一条命令会往
        # 前瞻专用区铺 41 天。装载器已经截过，所以这里通常是 no-op——留着是因为
        # bug 就住在这一行，意图要写在它旁边。
        day_end = min(
            pd.Timestamp(max(ends)).normalize(),
            history_sandbox_cutoff().normalize(),
        )
        if day_end < day_start:
            return {"per_date": {}, "symbol_meta": symbol_meta, "survivorship_limited": True,
                    "survivorship_limited_reason": "语料全部晚于历史沙盒上界",
                    "rule_version": RULE_VERSION, "symbols_source_hash": symbols_source_hash,
                    "note": f"corpus starts after the sandbox boundary {history_sandbox_cutoff()}"}
        rebalance_dates = list(pd.date_range(day_start, day_end, freq="1D"))

    # 3. 对每个调仓日判定 eligibility
    per_date = {}
    survivorship_limited = False
    for rb_date in rebalance_dates:
        rb_date_naive = rb_date.to_pydatetime() if hasattr(rb_date, "to_pydatetime") else rb_date
        rb_date_naive = rb_date_naive.replace(tzinfo=None) if rb_date_naive.tzinfo else rb_date_naive
        eligible = []
        ineligible = []
        for sym, meta in symbol_meta.items():
            if meta.get("status") != "loaded":
                ineligible.append({"symbol": sym, "reason": f"meta_status_{meta.get('status')}"})
                continue
            if meta.get("excluded_base"):
                ineligible.append({"symbol": sym, "reason": f"excluded_base_{meta.get('base')}"})
                continue
            listing = meta.get("listing_date")
            if listing is None:
                ineligible.append({"symbol": sym, "reason": "no_listing_date"})
                continue
            listing_dt = datetime.fromisoformat(listing)
            # 上市前不可交易
            if rb_date_naive < listing_dt:
                ineligible.append({"symbol": sym, "reason": "pre_listing", "listing_date": listing})
                continue
            # 下市检查：若 state != live 且快照日 < captured_at，可能已下市
            if meta.get("state") != "live":
                # 无法确认下市时间，标记 survivorship_limited
                survivorship_limited = True
                ineligible.append({"symbol": sym, "reason": "delisted_or_unknown_state",
                                   "state": meta.get("state")})
                continue
            # 至少 180 天历史
            days_since_listing = (rb_date_naive - listing_dt).days
            if days_since_listing < MIN_HISTORY_DAYS:
                ineligible.append({"symbol": sym, "reason": "insufficient_history",
                                   "days_since_listing": days_since_listing,
                                   "min_required": MIN_HISTORY_DAYS})
                continue
            # 过去 30 天滚动成交额/数据完整性
            ohlcv = symbol_ohlcv.get(sym)
            if ohlcv is None:
                ineligible.append({"symbol": sym, "reason": "no_ohlcv"})
                continue
            window_start = rb_date_naive - timedelta(days=ROLLING_LIQUIDITY_WINDOW_DAYS)
            window = ohlcv[(ohlcv.index >= window_start) & (ohlcv.index <= rb_date_naive)]
            if len(window) == 0:
                ineligible.append({"symbol": sym, "reason": "no_data_in_window"})
                continue
            # 数据完整性：有效 bar 占比
            expected_bars = ROLLING_LIQUIDITY_WINDOW_DAYS * 24
            integrity_ratio = len(window) / expected_bars if expected_bars > 0 else 0
            if integrity_ratio < MIN_DATA_INTEGRITY_RATIO:
                ineligible.append({"symbol": sym, "reason": "low_data_integrity",
                                   "integrity_ratio": round(integrity_ratio, 4),
                                   "threshold": MIN_DATA_INTEGRITY_RATIO})
                continue
            # 滚动日均成交额（用 volume * close 近似 USDT 成交额；若无 close 用 volume）
            if "close" in window.columns and "volume" in window.columns:
                vol_usdt = float((window["volume"] * window["close"]).sum())
            elif "volume" in window.columns:
                vol_usdt = float(window["volume"].sum())
            else:
                ineligible.append({"symbol": sym, "reason": "no_volume_column"})
                continue
            daily_avg_vol = vol_usdt / ROLLING_LIQUIDITY_WINDOW_DAYS
            if daily_avg_vol < ROLLING_LIQUIDITY_THRESHOLD_USDT:
                ineligible.append({"symbol": sym, "reason": "low_liquidity",
                                   "daily_avg_vol_usdt": round(daily_avg_vol, 2),
                                   "threshold": ROLLING_LIQUIDITY_THRESHOLD_USDT})
                continue
            # ---- 全维度 PIT 资格（U3-C2, 5.13.3）----
            if require_all_dimensions:
                dims = symbol_dims.get(sym) or {}
                # mark/index/basis 必须存在，且当日(窗口末)有数据、覆盖回看窗起点
                dim_fail = None
                for dim_name in ("mark", "index", "basis"):
                    dframe = dims.get(dim_name)
                    if dframe is None or len(dframe) == 0:
                        dim_fail = f"missing_{dim_name}"
                        break
                    dwin = dframe[(dframe.index >= window_start) & (dframe.index <= rb_date_naive)]
                    if len(dwin) == 0:
                        dim_fail = f"no_{dim_name}_in_window"
                        break
                    # 与 OHLCV 对齐度：回看窗内维度 bar 数不应远少于 OHLCV
                    if len(dwin) < MIN_DATA_INTEGRITY_RATIO * len(window):
                        dim_fail = f"misaligned_{dim_name}"
                        break
                if dim_fail is not None:
                    ineligible.append({"symbol": sym, "reason": dim_fail})
                    continue
                # spec/cost 可用
                if not symbol_costs.get(sym, False):
                    ineligible.append({"symbol": sym, "reason": "missing_costs"})
                    continue
                # funding 过去 funding_lookback_days 天必须完整（无空洞、有观测）
                fwin_start = rb_date_naive - timedelta(days=funding_lookback_days)
                gaps = symbol_gaps.get(sym) or []
                if interval_overlaps_known_funding_gap(fwin_start, rb_date_naive, gaps):
                    ineligible.append({"symbol": sym, "reason": "funding_gap_in_lookback",
                                       "funding_lookback_days": funding_lookback_days})
                    continue
                funding = symbol_funding.get(sym)
                if funding is None or len(funding) == 0:
                    ineligible.append({"symbol": sym, "reason": "missing_funding"})
                    continue
                fwin = funding[(funding.index >= fwin_start) & (funding.index <= rb_date_naive)]
                if len(fwin) == 0:
                    ineligible.append({"symbol": sym, "reason": "no_funding_in_lookback"})
                    continue
            eligible.append({
                "symbol": sym,
                "daily_avg_vol_usdt": round(daily_avg_vol, 2),
                "integrity_ratio": round(integrity_ratio, 4),
                "days_since_listing": days_since_listing,
            })
        per_date[rb_date_naive.isoformat()] = {
            "date": rb_date_naive.isoformat(),
            "n_eligible": len(eligible),
            "n_ineligible": len(ineligible),
            "eligible": eligible,
            "ineligible": ineligible,
        }

    # 幸存者偏差判定（5.13.3）：区分“输入中没有下市币”与“已证明历史无遗漏下市币”。
    # 下载清单来自当前 live 合约，无法覆盖历史下市但曾可交易的合约，因此默认 True。
    if non_live_states:
        survivorship_limited = True
        survivorship_reason = (
            "输入中存在非 live 合约 " + ",".join(sorted(non_live_states)) +
            "；且下载清单来自当前 live 合约，无法覆盖历史已下市合约。"
        )
    elif not historical_delisted_contracts_provided:
        survivorship_limited = True
        survivorship_reason = (
            "下载清单来自 2026-07-12 仍 live 的合约，未纳入历史下市但曾可交易的合约；"
            "未提供可审计的历史下市合约清单，无法证明历史无遗漏，故保守标 true。"
        )
    else:
        survivorship_limited = False
        survivorship_reason = "已提供可审计的历史下市合约清单，且输入中无非 live 合约。"

    return {
        "rule_version": RULE_VERSION,
        "generated_at": datetime.utcnow().isoformat(),
        "symbols_source_hash": symbols_source_hash,
        "data_fingerprint": data_fingerprint,
        "per_date": per_date,
        "symbol_meta": symbol_meta,
        "survivorship_limited": survivorship_limited,
        "survivorship_limited_reason": survivorship_reason,
        "non_live_states": sorted(non_live_states),
        "params": {
            "require_all_dimensions": require_all_dimensions,
            "required_dimensions": list(REQUIRED_DIMENSIONS),
            "min_history_days": MIN_HISTORY_DAYS,
            "rolling_liquidity_window_days": ROLLING_LIQUIDITY_WINDOW_DAYS,
            "rolling_liquidity_threshold_usdt": ROLLING_LIQUIDITY_THRESHOLD_USDT,
            "min_data_integrity_ratio": MIN_DATA_INTEGRITY_RATIO,
            "funding_lookback_days": funding_lookback_days,
            "excluded_bases": sorted(EXCLUDED_BASES),
        },
    }


if __name__ == "__main__":
    # CLI: 构建并保存 universe snapshot
    import argparse

    ap = argparse.ArgumentParser(description="构建 PIT 动态币池快照（U3-C2 全维度）")
    ap.add_argument("--symbols", required=True, help="逗号分隔的 X/USDT 列表")
    ap.add_argument("--out", default="reports/experiments/cross_asset/universe_snapshot.json",
                    help="输出 JSON 路径")
    ap.add_argument("--timeframe", default="1h", help="纳入数据指纹的 K 线周期")
    args = ap.parse_args()

    syms = [s.strip() for s in args.symbols.split(",") if s.strip()]

    # 组合数据指纹（与 qeval crypto_strategy 同源），绑定 snapshot 到具体数据版本
    fp = None
    try:
        from quantbox.research.harness import data_fingerprint as _dfp
        fp = _dfp("crypto_strategy", {"kind": "crypto_strategy", "timeframe": args.timeframe})
    except Exception as exc:  # 指纹不可用不阻断 snapshot 生成，但记录
        fp = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}

    snap = compute_universe_snapshot(syms, data_fingerprint=fp)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(snap, f, ensure_ascii=False, indent=2, default=str)
    print(f"universe snapshot written: {out}")
    print(f"rule_version: {snap['rule_version']}")
    print(f"symbols_source_hash: {snap['symbols_source_hash']}")
    print(f"n_dates: {len(snap['per_date'])}")
    print(f"survivorship_limited: {snap['survivorship_limited']}")
    print(f"survivorship_limited_reason: {snap.get('survivorship_limited_reason')}")
    # 打印几个采样日的 eligible 数
    dates = sorted(snap["per_date"].keys())
    for d in dates[::max(1, len(dates)//8)][:8]:
        print(f"  {d}: n_eligible={snap['per_date'][d]['n_eligible']}")
