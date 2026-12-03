"""A 股跨资产场内 ETF 不可变前向纸面追踪引擎（纯模拟、零下单、哈希链账本）。

本模块将已通过三段检验（Discovery / Validation / Holdout）的冻结策略
`ashare_etf_risk_parity_trend_v1` 推进到不可变前向纸面追踪：

- 协议锚定：`quantbox/research/protocols/paper_etf_risk_parity_v1.json`，启动前强校验
  `spec_sha256` 与 `FROZEN_RISK_PARITY_TREND_SPEC.canonical_sha256()` 一致；
- 哈希链账本：`reports/etf_paper_ledger.jsonl`（domain=`etf_paper_ledger/chain/v1`），
  每条记录绑定不可变快照制品的 `artifact_sha256`，篡改任意行或制品即 fail-closed；
- 真实交易约束：100 股整数手（lot_size=100）、零印花税、万 2.5 佣金（单笔最低 5 元）
  与 5 bps 保守单边滑点，严格“决策日收盘定权重 -> 次一交易日开盘成交”；
- QDII 二级市场溢价守卫：针对 `513100`（纳指 100 ETF），当二级市场溢价率 > +3.0% 或
  无法核实净值时（fail-closed），拦截新增买入/加仓并将对应权重自动转入 5 年国债 ETF `511010`。

安全边界：不接券商、不读密钥、不发单、不消费 Crypto 全局账本 N。
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from quantbox.core.fees import ASHARE_ETF_FEES, FeeModel
from quantbox.core.models import OrderSide
from quantbox.data.etf import (
    CROSS_ASSET_ETF_UNIVERSE,
    DEFENSIVE_ETF_SYMBOL,
    EtfCorpus,
    fetch_etf_qdii_premium,
    load_etf_corpus,
    sync_etf_universe,
)
from quantbox.data.perpetual import _atomic_write_json
from quantbox.paths import DATA_DIR, REPORTS_DIR
from quantbox.research.etf_rotation import (
    FROZEN_RISK_PARITY_TREND_SPEC,
    EtfRiskParityTrendSpec,
    _align_price_panels,
    _monthly_decision_dates,
    compute_risk_parity_weights_at,
)

PROTOCOL_PATH = Path(__file__).parent / "protocols" / "paper_etf_risk_parity_v1.json"
DEFAULT_LEDGER_PATH = REPORTS_DIR / "etf_paper_ledger.jsonl"
DEFAULT_ARTIFACT_DIR = REPORTS_DIR / "etf_paper" / "risk_parity_v1"
DEFAULT_ETF_ROOT = DATA_DIR / "etf"
CHAIN_DOMAIN = "etf_paper_ledger/chain/v1"


class EtfPaperError(RuntimeError):
    """ETF 纸面账本或协议完整性校验失败（fail-closed）。"""


from quantbox.core.hashing import (
    canonical_json as _canonical_bytes,
    sha256_bytes as _sha256_bytes,
    sha256_file as _sha256_file,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_protocol(path: Path | str = PROTOCOL_PATH) -> tuple[dict[str, Any], str]:
    """加载冻结纸面协议并验证其与代码冻结规格的一致性。"""
    p = Path(path)
    if not p.is_file():
        raise EtfPaperError(f"缺少 ETF 纸面协议文件: {p}")
    proto = json.loads(p.read_text(encoding="utf-8"))
    if proto.get("protocol_id") != "paper_etf_risk_parity_v1":
        raise EtfPaperError(f"协议 ID 不匹配: {proto.get('protocol_id')!r}")
    expected_spec_sha = FROZEN_RISK_PARITY_TREND_SPEC.canonical_sha256()
    declared_spec_sha = (proto.get("strategy") or {}).get("spec_sha256")
    if declared_spec_sha != expected_spec_sha:
        raise EtfPaperError(
            f"冻结策略规格哈希漂移（protocol={declared_spec_sha}, code={expected_spec_sha}），拒绝运行"
        )
    safety = proto.get("safety") or {}
    if safety.get("paper_only") is not True or safety.get("orders") is not False:
        raise EtfPaperError("协议安全边界异常：必须 paper_only=true 且 orders=false")
    return proto, _sha256_bytes(_canonical_bytes(proto))


def _compute_entry_hash(entry_without_hash: dict[str, Any]) -> str:
    body = f"{CHAIN_DOMAIN}\n".encode("utf-8") + _canonical_bytes(entry_without_hash)
    return _sha256_bytes(body)


def _append_ledger_entry(
    ledger_path: Path,
    payload: dict[str, Any],
    *,
    expected_seq: int,
    prev_hash: str,
) -> dict[str, Any]:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "seq": expected_seq,
        "prev_hash": prev_hash,
        **payload,
    }
    record["entry_hash"] = _compute_entry_hash(record)
    line = json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
    with ledger_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line)
        fh.flush()
    return record


def verify_ledger_integrity(
    ledger_path: Path | str = DEFAULT_LEDGER_PATH,
    *,
    protocol_path: Path | str = PROTOCOL_PATH,
) -> dict[str, Any]:
    """验证 ETF 纸面哈希链账本与磁盘制品的端到端完整性（纯只读）。"""
    proto, proto_sha = load_protocol(protocol_path)
    p = Path(ledger_path)
    if not p.is_file():
        return {
            "exists": False,
            "valid": False,
            "reason": "ledger_not_initialized",
            "entries": [],
            "protocol_id": proto["protocol_id"],
            "protocol_sha256": proto_sha,
        }

    raw_lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not raw_lines:
        return {
            "exists": True,
            "valid": False,
            "reason": "empty_ledger",
            "entries": [],
            "protocol_id": proto["protocol_id"],
            "protocol_sha256": proto_sha,
        }

    entries: list[dict[str, Any]] = []
    prev_hash = ""
    for expected_seq, line in enumerate(raw_lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            return {
                "exists": True,
                "valid": False,
                "reason": f"json_decode_error_at_seq_{expected_seq}:{exc}",
                "entries": entries,
            }
        if row.get("seq") != expected_seq:
            return {
                "exists": True,
                "valid": False,
                "reason": f"seq_mismatch_at_{expected_seq}:got_{row.get('seq')}",
                "entries": entries,
            }
        if row.get("prev_hash") != prev_hash:
            return {
                "exists": True,
                "valid": False,
                "reason": f"prev_hash_mismatch_at_{expected_seq}",
                "entries": entries,
            }
        claimed_hash = row.get("entry_hash")
        recomputed = _compute_entry_hash({k: v for k, v in row.items() if k != "entry_hash"})
        if claimed_hash != recomputed:
            return {
                "exists": True,
                "valid": False,
                "reason": f"entry_hash_mismatch_at_{expected_seq}",
                "entries": entries,
            }
        if expected_seq == 0:
            if row.get("kind") != "register":
                return {
                    "exists": True,
                    "valid": False,
                    "reason": "first_entry_must_be_register",
                    "entries": entries,
                }
            if row.get("protocol_sha256") != proto_sha:
                return {
                    "exists": True,
                    "valid": False,
                    "reason": "protocol_sha256_mismatch",
                    "entries": entries,
                }
        if row.get("kind") == "cycle_snapshot":
            art_path = Path(row.get("artifact_path", ""))
            art_sha = row.get("artifact_sha256", "")
            if not art_path.is_file():
                return {
                    "exists": True,
                    "valid": False,
                    "reason": f"missing_artifact_at_seq_{expected_seq}:{art_path}",
                    "entries": entries,
                }
            if _sha256_file(art_path) != art_sha:
                return {
                    "exists": True,
                    "valid": False,
                    "reason": f"artifact_sha256_mismatch_at_seq_{expected_seq}",
                    "entries": entries,
                }
        entries.append(row)
        prev_hash = str(claimed_hash)

    return {
        "exists": True,
        "valid": True,
        "reason": "ok",
        "entries": entries,
        "n_entries": len(entries),
        "tip_hash": prev_hash,
        "protocol_id": proto["protocol_id"],
        "protocol_sha256": proto_sha,
    }


def apply_qdii_premium_guard(
    target_weights: dict[str, float],
    current_weights: dict[str, float],
    qdii_checks: dict[str, dict[str, Any]],
    *,
    guarded_symbols: tuple[str, ...] = ("513100",),
    defensive_symbol: str = DEFENSIVE_ETF_SYMBOL,
    max_buy_premium_pct: float = 0.03,
    fail_closed_on_unavailable: bool = True,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """对受保护 QDII ETF 执行二级市场高溢价拦截（只拦新增买入/加仓，不强制卖出旧仓）。"""
    effective = dict(target_weights)
    events: list[dict[str, Any]] = []

    for sym in guarded_symbols:
        tgt_w = float(effective.get(sym, 0.0))
        cur_w = float(current_weights.get(sym, 0.0))
        if tgt_w <= cur_w + 1e-9:
            continue

        check = qdii_checks.get(sym) or {"symbol": sym, "status": "unavailable", "reason": "not_checked"}
        status = check.get("status")
        prem = check.get("premium_pct")
        should_block = False
        block_reason = ""

        if status != "ok" or prem is None:
            if fail_closed_on_unavailable:
                should_block = True
                block_reason = f"qdii_nav_unavailable_fail_closed:{check.get('reason', 'unknown')}"
        elif float(prem) > max_buy_premium_pct:
            should_block = True
            block_reason = f"qdii_premium_{float(prem):.2%}_exceeds_{max_buy_premium_pct:.2%}"

        if should_block:
            blocked_delta = tgt_w - cur_w
            if cur_w > 1e-9:
                effective[sym] = cur_w
            else:
                effective.pop(sym, None)
            effective[defensive_symbol] = float(effective.get(defensive_symbol, 0.0)) + blocked_delta
            events.append({
                "symbol": sym,
                "action": "blocked_buy_routed_to_defensive",
                "raw_target_weight": round(tgt_w, 4),
                "current_weight": round(cur_w, 4),
                "effective_target_weight": round(cur_w, 4),
                "routed_to": defensive_symbol,
                "routed_weight": round(blocked_delta, 4),
                "premium_pct": prem,
                "reason": block_reason,
            })

    total = sum(effective.values())
    if total > 0.0:
        effective = {k: v / total for k, v in effective.items() if v > 1e-9}
    return effective, events


def plan_rebalance_orders(
    *,
    cash_rmb: float,
    current_shares: dict[str, int],
    target_weights: dict[str, float],
    prices: dict[str, float],
    lot_size: int = 100,
    fee_model: FeeModel = ASHARE_ETF_FEES,
    deadband: float = 0.05,
    force_rebalance: bool = False,
) -> dict[str, Any]:
    """按 100 股整数手与真实 ETF 费用规划调仓订单（先卖后买，现金绝不为负）。"""
    holdings_value = sum(int(sh) * float(prices[s]) for s, sh in current_shares.items() if int(sh) > 0)
    equity_before = float(cash_rmb) + holdings_value
    if equity_before <= 0.0:
        raise EtfPaperError(f"账户权益非正: {equity_before}")

    current_weights = {
        s: (int(sh) * float(prices[s])) / equity_before
        for s, sh in current_shares.items()
        if int(sh) > 0
    }
    all_syms = sorted(set(current_weights) | set(target_weights))
    same_set = {s for s, w in current_weights.items() if w > 1e-6} == {
        s for s, w in target_weights.items() if w > 1e-6
    }
    max_drift = max(
        (abs(float(target_weights.get(s, 0.0)) - float(current_weights.get(s, 0.0))) for s in all_syms),
        default=0.0,
    )

    should_trade = force_rebalance or (not same_set) or (max_drift >= deadband)
    if not should_trade:
        return {
            "triggered": False,
            "reason": f"within_deadband(max_drift={max_drift:.4f}<{deadband:.2f})",
            "max_drift": round(max_drift, 4),
            "orders": [],
            "cash_after_rmb": round(cash_rmb, 2),
            "shares_after": {s: int(sh) for s, sh in sorted(current_shares.items()) if int(sh) > 0},
            "total_fees_rmb": 0.0,
            "turnover_one_way": 0.0,
        }

    # 目标整手股数
    desired_shares: dict[str, int] = {}
    for s in all_syms:
        tgt_w = float(target_weights.get(s, 0.0))
        if tgt_w <= 1e-9:
            desired_shares[s] = 0
            continue
        px = float(prices[s])
        lot_cost = px * lot_size
        desired_lots = int(math.floor((equity_before * tgt_w) / lot_cost))
        desired_shares[s] = desired_lots * lot_size

    cash = float(cash_rmb)
    shares_after = {s: int(current_shares.get(s, 0)) for s in all_syms}
    orders: list[dict[str, Any]] = []
    total_fees = 0.0
    sell_notional = 0.0
    buy_notional = 0.0

    # 1. 先执行卖出释放现金
    for s in all_syms:
        delta = desired_shares[s] - shares_after[s]
        if delta < 0:
            qty = abs(delta)
            exec_px = fee_model.slipped_price(float(prices[s]), OrderSide.SELL)
            notional = qty * exec_px
            fee = fee_model.commission(qty, exec_px, OrderSide.SELL)
            cash += notional - fee
            shares_after[s] -= qty
            total_fees += fee
            sell_notional += notional
            orders.append({
                "symbol": s,
                "name": CROSS_ASSET_ETF_UNIVERSE.get(s, {}).get("name", s),
                "side": "SELL",
                "shares": int(qty),
                "ref_price": round(float(prices[s]), 4),
                "exec_price": round(exec_px, 4),
                "notional_rmb": round(notional, 2),
                "fee_rmb": round(fee, 2),
            })

    # 2. 按目标资金缺口从大到小执行买入，现金不足时缩减整手数
    buy_queue = sorted(
        [(s, desired_shares[s] - shares_after[s]) for s in all_syms if desired_shares[s] > shares_after[s]],
        key=lambda item: (-item[1] * float(prices[item[0]]), item[0]),
    )
    for s, want_qty in buy_queue:
        exec_px = fee_model.slipped_price(float(prices[s]), OrderSide.BUY)
        max_lots = want_qty // lot_size
        chosen_qty = 0
        for lots in range(max_lots, 0, -1):
            qty = lots * lot_size
            cost = qty * exec_px + fee_model.commission(qty, exec_px, OrderSide.BUY)
            if cost <= cash + 1e-6:
                chosen_qty = qty
                break
        if chosen_qty <= 0:
            continue
        notional = chosen_qty * exec_px
        fee = fee_model.commission(chosen_qty, exec_px, OrderSide.BUY)
        cash -= notional + fee
        shares_after[s] += chosen_qty
        total_fees += fee
        buy_notional += notional
        orders.append({
            "symbol": s,
            "name": CROSS_ASSET_ETF_UNIVERSE.get(s, {}).get("name", s),
            "side": "BUY",
            "shares": int(chosen_qty),
            "ref_price": round(float(prices[s]), 4),
            "exec_price": round(exec_px, 4),
            "notional_rmb": round(notional, 2),
            "fee_rmb": round(fee, 2),
        })

    clean_shares = {s: int(sh) for s, sh in sorted(shares_after.items()) if int(sh) > 0}
    turnover_one_way = 0.5 * (buy_notional + sell_notional) / equity_before if equity_before > 0 else 0.0
    return {
        "triggered": len(orders) > 0,
        "reason": "initial_entry" if force_rebalance else ("signal_change" if not same_set else "drift_rebalance"),
        "max_drift": round(max_drift, 4),
        "orders": orders,
        "cash_after_rmb": round(max(0.0, cash), 2),
        "shares_after": clean_shares,
        "total_fees_rmb": round(total_fees, 2),
        "turnover_one_way": round(turnover_one_way, 4),
    }


def register_paper_ledger(
    *,
    ledger_path: Path | str = DEFAULT_LEDGER_PATH,
    protocol_path: Path | str = PROTOCOL_PATH,
) -> dict[str, Any]:
    """初始化并登记 ETF 前向纸面账本（幂等：已登记且链合法时直接返回）。"""
    proto, proto_sha = load_protocol(protocol_path)
    p = Path(ledger_path)
    if p.is_file():
        check = verify_ledger_integrity(p, protocol_path=protocol_path)
        if not check["valid"]:
            raise EtfPaperError(f"现有 ETF 纸面账本损坏，拒绝覆写: {check['reason']}")
        return {
            "status": "already_registered",
            "ledger_path": str(p),
            "n_entries": check["n_entries"],
            "tip_hash": check["tip_hash"],
            "protocol_sha256": proto_sha,
        }

    entry = _append_ledger_entry(
        p,
        {
            "kind": "register",
            "written_at_utc": _utc_now(),
            "protocol_id": proto["protocol_id"],
            "protocol_sha256": proto_sha,
            "spec_id": proto["strategy"]["spec_id"],
            "spec_sha256": proto["strategy"]["spec_sha256"],
            "forward_start": proto["schedule"]["forward_start"],
            "initial_capital_rmb": float(proto["execution"]["initial_capital_rmb"]),
            "lot_size": int(proto["execution"]["lot_size"]),
            "safety": proto["safety"],
        },
        expected_seq=0,
        prev_hash="",
    )
    return {
        "status": "registered",
        "ledger_path": str(p),
        "seq": entry["seq"],
        "entry_hash": entry["entry_hash"],
        "protocol_sha256": proto_sha,
    }


def _collect_qdii_checks(
    proto: dict[str, Any],
    qdii_fetcher: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    guard_cfg = proto.get("qdii_premium_guard") or {}
    syms = tuple(guard_cfg.get("guarded_symbols") or ("513100",))
    fn = qdii_fetcher or fetch_etf_qdii_premium
    return {s: fn(s) for s in syms}


def _mark_positions(
    cash_rmb: float,
    shares: dict[str, int],
    close_row: pd.Series,
) -> tuple[float, list[dict[str, Any]], dict[str, float]]:
    pos_rows: list[dict[str, Any]] = []
    pos_val = 0.0
    for s in sorted(shares):
        sh = int(shares[s])
        if sh <= 0:
            continue
        px = float(close_row[s])
        mv = sh * px
        pos_val += mv
        pos_rows.append({
            "symbol": s,
            "name": CROSS_ASSET_ETF_UNIVERSE.get(s, {}).get("name", s),
            "shares": sh,
            "close_price": round(px, 4),
            "market_value_rmb": round(mv, 2),
        })
    equity = float(cash_rmb) + pos_val
    weights: dict[str, float] = {}
    for row in pos_rows:
        w = row["market_value_rmb"] / equity if equity > 0 else 0.0
        row["weight"] = round(w, 4)
        weights[row["symbol"]] = w
    return equity, pos_rows, weights


def build_paper_plan(
    *,
    corpus: EtfCorpus | None = None,
    etf_root: Path | str = DEFAULT_ETF_ROOT,
    ledger_path: Path | str = DEFAULT_LEDGER_PATH,
    protocol_path: Path | str = PROTOCOL_PATH,
    qdii_fetcher: Callable[[str], dict[str, Any]] | None = None,
    capital_override_rmb: float | None = None,
) -> dict[str, Any]:
    """只读预览当前最新收盘日下的目标权重、QDII 溢价守卫与 100 股整手调仓单（不写账本）。"""
    proto, proto_sha = load_protocol(protocol_path)
    spec = FROZEN_RISK_PARITY_TREND_SPEC
    if corpus is None:
        corpus = load_etf_corpus(symbols=spec.all_symbols, root=etf_root)
    _, close_panel = _align_price_panels(corpus.frames, spec.all_symbols)
    as_of = close_panel.index[-1]
    close_row = close_panel.loc[as_of]

    raw_weights, diag = compute_risk_parity_weights_at(close_panel, as_of, spec)

    # 读取当前纸面持仓（若尚未建账则按全现金预览）
    cash_rmb = float(capital_override_rmb or proto["execution"]["initial_capital_rmb"])
    current_shares: dict[str, int] = {}
    ledger_state = "uninitialized"
    p = Path(ledger_path)
    if p.is_file() and capital_override_rmb is None:
        ver = verify_ledger_integrity(p, protocol_path=protocol_path)
        if not ver["valid"]:
            raise EtfPaperError(f"账本校验失败: {ver['reason']}")
        snaps = [e for e in ver["entries"] if e.get("kind") == "cycle_snapshot"]
        if snaps:
            last_art = json.loads(Path(snaps[-1]["artifact_path"]).read_text(encoding="utf-8"))
            cash_rmb = float(last_art["portfolio"]["cash_rmb"])
            current_shares = {
                row["symbol"]: int(row["shares"]) for row in last_art["portfolio"]["positions"]
            }
            ledger_state = last_art.get("phase", "active")
        else:
            ledger_state = "registered_empty"

    equity_now, pos_rows, cur_weights = _mark_positions(cash_rmb, current_shares, close_row)
    qdii_checks = _collect_qdii_checks(proto, qdii_fetcher=qdii_fetcher)
    guard_cfg = proto["qdii_premium_guard"]
    eff_weights, guard_events = apply_qdii_premium_guard(
        raw_weights,
        cur_weights,
        qdii_checks,
        guarded_symbols=tuple(guard_cfg["guarded_symbols"]),
        defensive_symbol=guard_cfg["defensive_fallback_symbol"],
        max_buy_premium_pct=float(guard_cfg["max_buy_premium_pct"]),
        fail_closed_on_unavailable=bool(guard_cfg["fail_closed_on_unavailable"]),
    )

    prices = {s: float(close_row[s]) for s in spec.all_symbols}
    order_plan = plan_rebalance_orders(
        cash_rmb=cash_rmb,
        current_shares=current_shares,
        target_weights=eff_weights,
        prices=prices,
        lot_size=int(proto["execution"]["lot_size"]),
        fee_model=ASHARE_ETF_FEES,
        deadband=float(spec.rebalance_deadband),
        force_rebalance=(len(current_shares) == 0),
    )

    return {
        "protocol_id": proto["protocol_id"],
        "protocol_sha256": proto_sha,
        "spec_id": spec.spec_id,
        "as_of_date": str(as_of.date()),
        "ledger_state": ledger_state,
        "equity_rmb": round(equity_now, 2),
        "cash_rmb": round(cash_rmb, 2),
        "current_positions": pos_rows,
        "raw_target_weights": {k: round(v, 4) for k, v in sorted(raw_weights.items())},
        "effective_target_weights": {k: round(v, 4) for k, v in sorted(eff_weights.items())},
        "qdii_premium_checks": qdii_checks,
        "qdii_guard_events": guard_events,
        "signal_diagnostics": diag,
        "order_plan": order_plan,
        "safety": proto["safety"],
    }


def run_paper_cycle(
    *,
    refresh_data: bool = False,
    corpus: EtfCorpus | None = None,
    etf_root: Path | str = DEFAULT_ETF_ROOT,
    ledger_path: Path | str = DEFAULT_LEDGER_PATH,
    artifact_dir: Path | str = DEFAULT_ARTIFACT_DIR,
    protocol_path: Path | str = PROTOCOL_PATH,
    qdii_fetcher: Callable[[str], dict[str, Any]] | None = None,
    auto_register: bool = False,
) -> dict[str, Any]:
    """执行一次幂等前向纸面周期：刷新数据 -> 执行到期开盘调仓 -> 收盘盯市 -> 写不可变快照与哈希链。"""
    proto, proto_sha = load_protocol(protocol_path)
    spec: EtfRiskParityTrendSpec = FROZEN_RISK_PARITY_TREND_SPEC
    p_ledger = Path(ledger_path)
    if not p_ledger.is_file():
        if auto_register:
            register_paper_ledger(ledger_path=p_ledger, protocol_path=protocol_path)
        else:
            raise EtfPaperError(f"纸面账本尚未初始化: {p_ledger}（请先运行 etf-paper init）")

    ver = verify_ledger_integrity(p_ledger, protocol_path=protocol_path)
    if not ver["valid"]:
        raise EtfPaperError(f"账本完整性校验失败，拒绝继续写入: {ver['reason']}")

    if refresh_data:
        sync_etf_universe(symbols=spec.all_symbols, root=etf_root)

    if corpus is None:
        corpus = load_etf_corpus(symbols=spec.all_symbols, root=etf_root)
    open_panel, close_panel = _align_price_panels(corpus.frames, spec.all_symbols)
    as_of_ts = close_panel.index[-1]
    as_of_str = str(as_of_ts.date())

    entries = ver["entries"]
    snaps = [e for e in entries if e.get("kind") == "cycle_snapshot"]
    last_snap_entry = snaps[-1] if snaps else None
    last_art: dict[str, Any] | None = None
    if last_snap_entry is not None:
        if last_snap_entry.get("as_of_date") == as_of_str:
            return {
                "status": "already_recorded",
                "as_of_date": as_of_str,
                "seq": last_snap_entry["seq"],
                "artifact_path": last_snap_entry["artifact_path"],
                "equity_rmb": last_snap_entry["equity_rmb"],
            }
        if str(last_snap_entry.get("as_of_date")) > as_of_str:
            raise EtfPaperError(
                f"语料日期回退（last_recorded={last_snap_entry.get('as_of_date')}, current={as_of_str}），fail-closed"
            )
        last_art = json.loads(Path(last_snap_entry["artifact_path"]).read_text(encoding="utf-8"))

    init_capital = float(proto["execution"]["initial_capital_rmb"])
    lot_size = int(proto["execution"]["lot_size"])
    forward_start_ts = pd.Timestamp(proto["schedule"]["forward_start"])
    guard_cfg = proto["qdii_premium_guard"]
    qdii_checks = _collect_qdii_checks(proto, qdii_fetcher=qdii_fetcher)

    # 恢复上一快照状态
    if last_art is None:
        cash_rmb = init_capital
        shares: dict[str, int] = {}
        cumulative_fees = 0.0
        total_rebalances = 0
        peak_equity = init_capital
        entered = False
        pending_target: dict[str, float] | None = None
        pending_decision_date: str | None = None
        bm_hs300_base: float | None = None
        bm_6040_nav = 1.0
        bm_6040_last_date: pd.Timestamp | None = None
    else:
        port = last_art["portfolio"]
        cash_rmb = float(port["cash_rmb"])
        shares = {row["symbol"]: int(row["shares"]) for row in port["positions"]}
        cumulative_fees = float(last_art["stats"]["cumulative_fees_rmb"])
        total_rebalances = int(last_art["stats"]["total_rebalances"])
        peak_equity = float(last_art["stats"]["peak_equity_rmb"])
        entered = bool(last_art.get("phase") == "active")
        pending_target = (last_art.get("pending_rebalance") or {}).get("effective_target_weights")
        pending_decision_date = (last_art.get("pending_rebalance") or {}).get("decision_date")
        bm_info = last_art.get("benchmarks") or {}
        bm_hs300_base = bm_info.get("hs300_entry_open")
        bm_6040_nav = float(bm_info.get("balanced_60_40_nav", 1.0))
        bm_6040_last_date = (
            pd.Timestamp(bm_info["last_benchmark_date"])
            if bm_info.get("last_benchmark_date")
            else None
        )

    all_dates = close_panel.index
    monthly_set = set(_monthly_decision_dates(all_dates))
    executed_rebalances: list[dict[str, Any]] = []
    guard_events_log: list[dict[str, Any]] = []

    if as_of_ts < forward_start_ts:
        # 前向起点尚未收盘：保持 100% 现金，只登记次日开盘的预备建仓单（绝不提前虚拟成交）
        raw_w, sig_diag = compute_risk_parity_weights_at(close_panel, as_of_ts, spec)
        eff_w, g_ev = apply_qdii_premium_guard(
            raw_w,
            {},
            qdii_checks,
            guarded_symbols=tuple(guard_cfg["guarded_symbols"]),
            defensive_symbol=guard_cfg["defensive_fallback_symbol"],
            max_buy_premium_pct=float(guard_cfg["max_buy_premium_pct"]),
            fail_closed_on_unavailable=bool(guard_cfg["fail_closed_on_unavailable"]),
        )
        guard_events_log.extend(g_ev)
        pending_target = eff_w
        pending_decision_date = as_of_str
        phase = "pre_start_ready"
    else:
        # 逐交易日推进 (last_recorded_date, as_of_ts]
        start_after = pd.Timestamp(last_snap_entry["as_of_date"]) if last_snap_entry else (forward_start_ts - pd.Timedelta(days=1))
        step_dates = [d for d in all_dates if d > start_after and d <= as_of_ts and d >= forward_start_ts]

        for dt in step_dates:
            pos_idx = int(all_dates.get_loc(dt))
            open_row = open_panel.loc[dt]
            close_row = close_panel.loc[dt]

            # 1) 若尚未首次建仓：以前一交易日收盘权重 + QDII 守卫在今日开盘建仓
            if not entered:
                if pending_target is None and pos_idx > 0:
                    prev_dt = all_dates[pos_idx - 1]
                    raw_w, _ = compute_risk_parity_weights_at(close_panel, prev_dt, spec)
                    eff_w, g_ev = apply_qdii_premium_guard(
                        raw_w,
                        {},
                        qdii_checks,
                        guarded_symbols=tuple(guard_cfg["guarded_symbols"]),
                        defensive_symbol=guard_cfg["defensive_fallback_symbol"],
                        max_buy_premium_pct=float(guard_cfg["max_buy_premium_pct"]),
                        fail_closed_on_unavailable=bool(guard_cfg["fail_closed_on_unavailable"]),
                    )
                    guard_events_log.extend(g_ev)
                    pending_target = eff_w
                    pending_decision_date = str(prev_dt.date())

                if pending_target is not None:
                    open_prices = {s: float(open_row[s]) for s in spec.all_symbols}
                    plan = plan_rebalance_orders(
                        cash_rmb=cash_rmb,
                        current_shares=shares,
                        target_weights=pending_target,
                        prices=open_prices,
                        lot_size=lot_size,
                        fee_model=ASHARE_ETF_FEES,
                        deadband=float(spec.rebalance_deadband),
                        force_rebalance=True,
                    )
                    cash_rmb = float(plan["cash_after_rmb"])
                    shares = dict(plan["shares_after"])
                    cumulative_fees += float(plan["total_fees_rmb"])
                    total_rebalances += 1
                    entered = True
                    executed_rebalances.append({
                        "exec_date": str(dt.date()),
                        "decision_date": pending_decision_date,
                        "reason": "initial_entry",
                        "total_fees_rmb": plan["total_fees_rmb"],
                        "turnover_one_way": plan["turnover_one_way"],
                        "orders": plan["orders"],
                    })
                    pending_target = None
                    pending_decision_date = None
                    # 锚定基准起点（同日开盘）
                    bm_hs300_base = float(open_row["510300"])
                    bm_6040_nav = 1.0
                    bm_6040_last_date = dt
            elif pending_target is not None:
                # 2) 已建仓且今日有待执行的月度调仓单 -> 今日开盘成交
                open_prices = {s: float(open_row[s]) for s in spec.all_symbols}
                plan = plan_rebalance_orders(
                    cash_rmb=cash_rmb,
                    current_shares=shares,
                    target_weights=pending_target,
                    prices=open_prices,
                    lot_size=lot_size,
                    fee_model=ASHARE_ETF_FEES,
                    deadband=float(spec.rebalance_deadband),
                    force_rebalance=False,
                )
                if plan["triggered"]:
                    cash_rmb = float(plan["cash_after_rmb"])
                    shares = dict(plan["shares_after"])
                    cumulative_fees += float(plan["total_fees_rmb"])
                    total_rebalances += 1
                    executed_rebalances.append({
                        "exec_date": str(dt.date()),
                        "decision_date": pending_decision_date,
                        "reason": plan["reason"],
                        "total_fees_rmb": plan["total_fees_rmb"],
                        "turnover_one_way": plan["turnover_one_way"],
                        "orders": plan["orders"],
                    })
                pending_target = None
                pending_decision_date = None

            # 3) 基准逐日更新（60/40 固定日度近似再平衡参照）
            if bm_6040_last_date is not None and dt >= bm_6040_last_date:
                if dt == bm_6040_last_date and bm_hs300_base is not None:
                    # 首日 open -> close
                    r_risk = sum(float(close_row[s]) / float(open_row[s]) - 1.0 for s in spec.risk_symbols) / len(spec.risk_symbols)
                    r_bond = float(close_row[spec.defensive_symbol]) / float(open_row[spec.defensive_symbol]) - 1.0
                    bm_6040_nav *= 1.0 + 0.60 * r_risk + 0.40 * r_bond
                elif pos_idx > 0:
                    prev_close = close_panel.iloc[pos_idx - 1]
                    r_risk = sum(float(close_row[s]) / float(prev_close[s]) - 1.0 for s in spec.risk_symbols) / len(spec.risk_symbols)
                    r_bond = float(close_row[spec.defensive_symbol]) / float(prev_close[spec.defensive_symbol]) - 1.0
                    bm_6040_nav *= 1.0 + 0.60 * r_risk + 0.40 * r_bond
                bm_6040_last_date = dt

            # 4) 收盘后检查是否月末决策日 -> 生成下一交易日开盘的待执行目标权重
            if dt in monthly_set:
                _, _, cur_w_eod = _mark_positions(cash_rmb, shares, close_row)
                raw_w, _ = compute_risk_parity_weights_at(close_panel, dt, spec)
                eff_w, g_ev = apply_qdii_premium_guard(
                    raw_w,
                    cur_w_eod,
                    qdii_checks if dt == as_of_ts else {},
                    guarded_symbols=tuple(guard_cfg["guarded_symbols"]),
                    defensive_symbol=guard_cfg["defensive_fallback_symbol"],
                    max_buy_premium_pct=float(guard_cfg["max_buy_premium_pct"]),
                    fail_closed_on_unavailable=bool(guard_cfg["fail_closed_on_unavailable"]),
                )
                guard_events_log.extend(g_ev)
                pending_target = eff_w
                pending_decision_date = str(dt.date())

        phase = "active" if entered else "pre_start_ready"
        _, sig_diag = compute_risk_parity_weights_at(close_panel, as_of_ts, spec)

    close_row_now = close_panel.loc[as_of_ts]
    equity_now, pos_rows, cur_weights = _mark_positions(cash_rmb, shares, close_row_now)
    peak_equity = max(peak_equity, equity_now)
    drawdown_now = equity_now / peak_equity - 1.0 if peak_equity > 0 else 0.0
    total_return = equity_now / init_capital - 1.0

    hs300_nav = (
        float(close_row_now["510300"]) / float(bm_hs300_base)
        if bm_hs300_base is not None and bm_hs300_base > 0
        else 1.0
    )

    next_seq = len(entries)
    art_dir = Path(artifact_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    art_path = art_dir / f"snapshot_{next_seq:04d}_{as_of_str.replace('-', '')}.json"

    # 若存在待执行的次日开盘计划，一并生成预览清单
    pending_preview = None
    if pending_target is not None:
        ref_prices = {s: float(close_row_now[s]) for s in spec.all_symbols}
        pending_preview = {
            "decision_date": pending_decision_date,
            "effective_target_weights": {k: round(v, 4) for k, v in sorted(pending_target.items())},
            "estimated_orders_at_last_close": plan_rebalance_orders(
                cash_rmb=cash_rmb,
                current_shares=shares,
                target_weights=pending_target,
                prices=ref_prices,
                lot_size=lot_size,
                fee_model=ASHARE_ETF_FEES,
                deadband=float(spec.rebalance_deadband),
                force_rebalance=(not entered),
            ),
        }

    snapshot = {
        "schema_version": 1,
        "kind": "etf_paper_snapshot",
        "protocol_id": proto["protocol_id"],
        "protocol_sha256": proto_sha,
        "spec_id": spec.spec_id,
        "spec_sha256": spec.canonical_sha256(),
        "corpus_sha256": corpus.corpus_sha256,
        "seq": next_seq,
        "written_at_utc": _utc_now(),
        "as_of_date": as_of_str,
        "phase": phase,
        "portfolio": {
            "initial_capital_rmb": init_capital,
            "equity_rmb": round(equity_now, 2),
            "cash_rmb": round(cash_rmb, 2),
            "cash_weight": round(cash_rmb / equity_now, 4) if equity_now > 0 else 1.0,
            "positions": pos_rows,
        },
        "stats": {
            "total_return": round(total_return, 6),
            "pnl_rmb": round(equity_now - init_capital, 2),
            "peak_equity_rmb": round(peak_equity, 2),
            "current_drawdown": round(drawdown_now, 6),
            "cumulative_fees_rmb": round(cumulative_fees, 2),
            "total_rebalances": int(total_rebalances),
        },
        "benchmarks": {
            "hs300_entry_open": bm_hs300_base,
            "hs300_nav": round(hs300_nav, 6),
            "hs300_return": round(hs300_nav - 1.0, 6),
            "balanced_60_40_nav": round(bm_6040_nav, 6),
            "balanced_60_40_return": round(bm_6040_nav - 1.0, 6),
            "last_benchmark_date": str(bm_6040_last_date.date()) if bm_6040_last_date is not None else None,
        },
        "qdii_premium_checks": qdii_checks,
        "qdii_guard_events": guard_events_log,
        "executed_rebalances": executed_rebalances,
        "pending_rebalance": pending_preview,
        "signal_diagnostics": sig_diag,
        "safety": proto["safety"],
    }
    _atomic_write_json(art_path, snapshot)
    art_sha = _sha256_file(art_path)

    ledger_entry = _append_ledger_entry(
        p_ledger,
        {
            "kind": "cycle_snapshot",
            "written_at_utc": snapshot["written_at_utc"],
            "as_of_date": as_of_str,
            "phase": phase,
            "corpus_sha256": corpus.corpus_sha256,
            "equity_rmb": snapshot["portfolio"]["equity_rmb"],
            "total_return": snapshot["stats"]["total_return"],
            "total_rebalances": total_rebalances,
            "artifact_path": str(art_path),
            "artifact_sha256": art_sha,
        },
        expected_seq=next_seq,
        prev_hash=ver["tip_hash"],
    )
    return {
        "status": "recorded",
        "seq": ledger_entry["seq"],
        "as_of_date": as_of_str,
        "phase": phase,
        "equity_rmb": snapshot["portfolio"]["equity_rmb"],
        "pnl_rmb": snapshot["stats"]["pnl_rmb"],
        "total_return": snapshot["stats"]["total_return"],
        "executed_rebalances": len(executed_rebalances),
        "qdii_guard_events": guard_events_log,
        "artifact_path": str(art_path),
        "artifact_sha256": art_sha,
        "entry_hash": ledger_entry["entry_hash"],
    }


def paper_status(
    *,
    ledger_path: Path | str = DEFAULT_LEDGER_PATH,
    protocol_path: Path | str = PROTOCOL_PATH,
) -> dict[str, Any]:
    """只读投影：验证哈希链并返回当前 ETF 纸面追踪状态与历史曲线（供 CLI 与 `/api/etf-paper` 共用）。"""
    try:
        ver = verify_ledger_integrity(ledger_path, protocol_path=protocol_path)
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "invalid",
            "reason": str(exc),
            "paper_only": True,
            "orders": False,
        }

    if not ver["exists"]:
        return {
            "status": "not_initialized",
            "reason": ver["reason"],
            "protocol_id": ver.get("protocol_id"),
            "protocol_sha256": ver.get("protocol_sha256"),
            "paper_only": True,
            "orders": False,
        }
    if not ver["valid"]:
        return {
            "status": "invalid",
            "reason": ver["reason"],
            "paper_only": True,
            "orders": False,
        }

    entries = ver["entries"]
    reg = entries[0]
    snaps = [e for e in entries if e.get("kind") == "cycle_snapshot"]
    curve = [
        {
            "as_of_date": e["as_of_date"],
            "equity_rmb": e["equity_rmb"],
            "total_return": e["total_return"],
            "phase": e["phase"],
        }
        for e in snaps
    ]

    latest_snapshot = None
    if snaps:
        latest_snapshot = json.loads(Path(snaps[-1]["artifact_path"]).read_text(encoding="utf-8"))

    return {
        "status": "ok",
        "protocol_id": reg["protocol_id"],
        "protocol_sha256": reg["protocol_sha256"],
        "spec_id": reg["spec_id"],
        "spec_sha256": reg["spec_sha256"],
        "forward_start": reg["forward_start"],
        "initial_capital_rmb": reg["initial_capital_rmb"],
        "ledger_entries": ver["n_entries"],
        "ledger_tip_hash": ver["tip_hash"],
        "snapshots_recorded": len(snaps),
        "latest_as_of_date": snaps[-1]["as_of_date"] if snaps else None,
        "latest_snapshot": latest_snapshot,
        "equity_curve": curve,
        "paper_only": True,
        "orders": False,
        "eligible_for_live_trading": False,
    }
