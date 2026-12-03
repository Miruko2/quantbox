"""信号阈值单一来源(B7): 消除三处重复定义导致的口径漂移。

之前同一信号的阈值在三处各写一份:
- 线上快照 events.features_for
- 历史采集 event_study.collect_events
- 回测 screen_backtest._pick + screener 否决

大宗单位 bug(0.5/-10 当百分数, 实为小数)正是这种重复的产物。
本模块集中所有信号阈值常量, 三处统一 import, 改阈值只改这里一处。

阈值含义与出处见各常量注释。
"""

from __future__ import annotations

# ---------------- 增持/减持 ----------------
# 增持占流通股比例: >=0.5% 视为大额(信号更强), 否则普通增持
HOLDER_INC_BIG_RATIO = 0.5
# 减持占流通股比例: >=1.0% 视为大额(负面更强)
HOLDER_DEC_BIG_RATIO = 1.0

# ---------------- 业绩预告 ----------------
# 预增/扭亏的变动幅度: >=100% 视为大额预增(forecast_up_big), 否则普通预增
FORECAST_BIG_PCT = 100.0

# ---------------- 机构调研 ----------------
# 调研机构数: >=30 家为热点(research_hot), 10-29 为中等(research_mid)
RESEARCH_HOT_ORGS = 30
RESEARCH_MID_ORGS = 10

# ---------------- 大宗交易折溢价 ----------------
# premium 是小数(0.005 = 0.5%), 不是百分数。>=0.005 溢价成交=有人急着要货
BLOCK_PREMIUM_TH = 0.005
# <=-0.10 深度折价=-10%, 出货信号
BLOCK_DISCOUNT_TH = -0.10

# ---------------- 解禁 ----------------
# 解禁占流通股比例: >=8% 大额抛压, 3-8% 中等, 1-3% 小额
RELEASE_BIG_RATIO = 8.0
RELEASE_MID_RATIO = 3.0
RELEASE_SMALL_RATIO = 1.0

# ---------------- 主力资金流 ----------------
# 5日主力净流入占流通比: >=3% 正面(fund_in), <=-3% 负面(fund_out)
FUND_RATIO_TH = 3.0

# ---------------- 聪明钱榜否决阈值(线上 _build_smart_track 与回测 _pick 共用) ----------------
# 进入聪明钱榜的最低事件分(要有实质正面事件, 非零星噪音)
SMART_MIN_EVENT = 2.0
# 250日区间百分位上限: >88% 视为极端高位, 否决(追高风险)
SMART_POS_MAX = 0.88
# 5日涨幅上限: >18% 视为短线暴涨, 否决
SMART_MOM5_MAX = 0.18
# 收盘价相对 MA60 的容忍度: close >= ma60*0.97 视为趋势向上(允许小幅跌破)
SMART_MA60_TOL = 0.97

# ---------------- 聪明钱榜多样性约束(B2) ----------------
# 单一信号来源占比上限: ceil(top_n * 0.6), 防 forecast_up_big 顶格后霸占榜单
SMART_MAX_SINGLE_SOURCE = 0.6
