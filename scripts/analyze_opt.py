"""扫描结果分析: 排行/杠杆分层/稳健推荐。用法: python scripts/analyze_opt.py <csv路径>"""

import sys

import pandas as pd

sys.path.insert(0, ".")
from quantbox.optimize import robust_picks  # noqa: E402

pd.set_option("display.width", 240)
pd.set_option("display.max_colwidth", 100)

df = pd.read_csv(sys.argv[1])
print(f"共 {len(df)} 个组合\n")

cols = ["strategy", "leverage", "total_return", "ret_is", "ret_oos",
        "seg1", "seg2", "seg3", "max_drawdown", "sharpe", "num_trades", "liquidations", "params"]
pct_cols = ["total_return", "ret_is", "ret_oos", "seg1", "seg2", "seg3", "max_drawdown"]


def show(d, title, n=10):
    print(f"=== {title} ===")
    out = d.head(n)[cols].copy()
    for c in pct_cols:
        out[c] = (out[c] * 100).round(1)
    print(out.to_string(index=False))
    print()


show(df, "Top10 按总收益")

g = df.groupby("leverage").agg(
    n=("total_return", "size"),
    avg_ret=("total_return", "mean"),
    med_ret=("total_return", "median"),
    avg_mdd=("max_drawdown", "mean"),
    liq_rate=("liquidations", lambda s: (s > 0).mean()),
    ruin_rate=("total_return", lambda s: (s < -0.9).mean()),
)
print("=== 按杠杆分层 ===")
print((g * 100).round(1).astype(str))
print()

rob = robust_picks(df, top=10)
if rob.empty:
    print("=== 稳健推荐: 空(无组合满足条件) ===")
else:
    show(rob, "稳健推荐(无强平+IS前50%里按OOS重排)")
