"""统计冠军策略的持仓周期分布。用法: python scripts/holding_stats.py <logs csv前缀>"""

import sys
from collections import defaultdict

import pandas as pd

tag = sys.argv[1]
fills_src = pd.read_csv(f"reports/{tag}_trades.csv")

# closed_trades里有exit_dt和note; 持仓时长需要配对入场时间。
# 用events思路: 从回测logs无法直接拿, 改用简化统计——相邻同symbol交易的时间差近似持仓周期。
df = fills_src.copy()
df["exit_dt"] = pd.to_datetime(df["exit_dt"])
df = df.sort_values(["symbol", "exit_dt"])

# 每笔平仓与该symbol上一笔平仓的间隔(包含空仓期), 作为交易节奏
gaps = df.groupby("symbol")["exit_dt"].diff().dropna()
print(f"交易笔数: {len(df)}")
print(f"每symbol年均交易: {len(df) / 8 / 3:.1f} 笔")
print(f"相邻交易间隔中位数: {gaps.median()}")
print(f"相邻交易间隔均值:   {gaps.mean()}")

# 盈利单 vs 亏损单
win = df[df["pnl"] > 0]
loss = df[df["pnl"] <= 0]
print(f"\n盈利单 {len(win)} 笔, 平均盈利 {win['pnl'].mean():.1f}")
print(f"亏损单 {len(loss)} 笔, 平均亏损 {loss['pnl'].mean():.1f}")
print(f"盈亏比: {abs(win['pnl'].mean() / loss['pnl'].mean()):.2f}")
print(f"\n出场原因分布:")
print(df["note"].value_counts().to_string())
