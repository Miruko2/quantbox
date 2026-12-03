"""FuturesPaperBroker 离线冒烟测试: 开多/开空/平仓/资金费/强平/持久化恢复"""

import os
import sys

sys.path.insert(0, ".")

from quantbox.core.models import Order, OrderSide  # noqa: E402
from quantbox.live.broker import FuturesPaperBroker  # noqa: E402

STATE = "test_futures_state.json"
if os.path.exists(STATE):
    os.remove(STATE)

ok = 0


def check(name, cond):
    global ok
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    if not cond:
        sys.exit(1)
    ok += 1


b = FuturesPaperBroker(state_file=STATE, initial_cash=10_000, leverage=10)

# 1) 开多 BTC 0.1 @ 60000 → 名义6000, 保证金600
f1 = b.submit(Order(symbol="BTC/USDT", side=OrderSide.BUY, qty=0.1), 60000)
check("开多成交", f1 is not None and f1.qty == 0.1)
check("保证金锁定", abs(b.portfolio.position("BTC/USDT").margin - 0.1 * f1.price / 10) < 1e-6)
check("现金减少", b.cash() < 10_000 - 590)

# 2) 价格涨到 63000, 权益应包含浮盈~300
eq = b.equity({"BTC/USDT": 63000})
check("浮盈计入权益", 10_150 < eq < 10_450)

# 3) 平多 → 实现盈亏为正
f2 = b.submit(
    Order(symbol="BTC/USDT", side=OrderSide.SELL, qty=0.1, note="平多", reduce_only=True), 63000
)
check("平多成交", f2 is not None)
check("持仓归零", abs(b.position_qty("BTC/USDT")) < 1e-9)
check("实现盈亏为正", b.portfolio.realized_pnl > 200)

# 4) 开空 ETH 2 @ 1800
f3 = b.submit(Order(symbol="ETH/USDT", side=OrderSide.SELL, qty=2.0), 1800)
check("开空成交(带符号持仓)", b.position_qty("ETH/USDT") < 0)

# 5) 资金费: 手动把上次结算时间拨回1天
from datetime import datetime, timedelta, timezone  # noqa: E402

b._last_funding = datetime.now(timezone.utc) - timedelta(days=1)
res = b.mark({"ETH/USDT": 1800})
expect = 2 * 1800 * 0.0003
check("资金费按1天计提", abs(res["funding"] - expect) / expect < 0.05)

# 6) 空头方向价格暴涨 → 强平(保证金360, 亏损超过360*(1-...))
res2 = b.mark({"ETH/USDT": 2000})  # 亏损 (2000-1800)*2=400 > 360保证金
check("空头强平触发", "ETH/USDT" in res2["liquidated"])
check("强平后持仓归零", abs(b.position_qty("ETH/USDT")) < 1e-9)
check("强平计数", b.portfolio.liquidation_count == 1)

# 7) 保证金不足拒单: 名义 20*60000=120万, 需保证金12万 >> 现金
f4 = b.submit(Order(symbol="BTC/USDT", side=OrderSide.BUY, qty=20), 60000)
check("保证金不足拒单", f4 is None)

# 8) 持久化恢复
b2 = FuturesPaperBroker(state_file=STATE, initial_cash=999, leverage=10)
check("恢复现金(忽略initial_cash)", abs(b2.cash() - b.cash()) < 1e-6)
check("恢复已实现盈亏", abs(b2.portfolio.realized_pnl - b.portfolio.realized_pnl) < 1e-6)
check("恢复强平计数", b2.portfolio.liquidation_count == 1)
check("恢复成交历史", len(b2._history) == len(b._history))

os.remove(STATE)
print(f"\n全部 {ok} 项通过")
