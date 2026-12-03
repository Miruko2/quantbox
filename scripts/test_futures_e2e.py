"""期货模拟盘端到端验证: 用极短周期参数强制触发真实开仓(临时账户, 不污染正式账户)。

验证链路: OKX实时数据 → donchian信号 → guard风控 → 保证金开仓 → 止损注册 → 快照。
"""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, ".")

from quantbox.live.broker import FuturesPaperBroker  # noqa: E402
from quantbox.live.guards import default_guards  # noqa: E402
from quantbox.live.runner import LiveRunner  # noqa: E402
from quantbox.strategies import STRATEGIES  # noqa: E402

STATE = Path("test_e2e_account.json")
LOGS = Path("logs_test")
if STATE.exists():
    STATE.unlink()

symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "DOGE/USDT"]
broker = FuturesPaperBroker(state_file=STATE, initial_cash=10_000, leverage=10)
# entry_n=3 几乎必然有标的刚创3根bar新高/新低 → 强制触发开仓
strat = STRATEGIES["donchian"]({"entry_n": 3, "exit_n": 2, "atr_stop": 3.5, "risk_pct": 0.02})
# 测试用宽松guard上限(5x权益): 15m的ATR极小导致风险仓位名义偏大, 4h正式盘不会这样
runner = LiveRunner(
    symbols, strat, broker, timeframe="15m",
    guards=default_guards(symbols, max_position_pct=5.0),
    leverage=10, log_dir=LOGS,
)

runner.run_once()

pf = broker.portfolio
held = pf.held_symbols()
print(f"\n开仓标的: {held}")
for s in held:
    p = pf.position(s)
    side = "多" if p.qty > 0 else "空"
    print(f"  {s}: {side} qty={abs(p.qty):.6f} entry={p.entry:.4f} margin={p.margin:.2f}")
print(f"现金: {broker.cash():.2f}  成交笔数: {len(broker._history)}")
print(f"止损注册: { {k: round(v, 4) for k, v in runner._stops.items()} }")

assert len(held) > 0, "没有触发任何开仓(极不可能, 检查逻辑)"
assert broker.cash() < 10_000, "保证金未扣除"
assert all(s in runner._stops for s in held), "止损未注册"
# 保证金 = 名义/杠杆 验证
for s in held:
    p = pf.position(s)
    expected_margin = abs(p.qty) * p.entry / 10
    assert abs(p.margin - expected_margin) / expected_margin < 0.01, f"{s} 保证金错误"

print("\n端到端验证通过: 数据→信号→风控→保证金开仓→止损注册 全链路OK")

STATE.unlink(missing_ok=True)
shutil.rmtree(LOGS, ignore_errors=True)
print("临时文件已清理")
