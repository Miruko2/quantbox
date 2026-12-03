"""路径锚定: 所有相对路径常量统一从这里取, 防止换工作目录后静默丢配置/丢缓存。

仓库布局(全部相对仓库根):
  data/       本地数据缓存(parquet/模型)
  reports/    回测/选股/事件研究产出物
  logs/       实时引擎日志 + 数据源健康记录
  <根>/       paper_account.json / live_config.json 等账户/配置文件

历史问题: events._WEIGHTS_PATH / ml_ranker.MODEL_PATH / 各处 "reports" 字符串
都是相对当前工作目录的, 从 C:\\ 运行 CLI 会读到 C:\\reports\\event_weights.json
(不存在则静默退回默认权重, 只少打一行提示, 难以察觉)。这里统一锚定到
__file__ 所在的 quantbox 包的上一级目录(=仓库根)。
"""

from __future__ import annotations

from pathlib import Path

# 仓库根: quantbox/paths.py 的父目录的父目录
ROOT = Path(__file__).resolve().parents[1]

# 子目录(导入时确保存在, 后续 mkdir 是幂等的)
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
LOGS_DIR = ROOT / "logs"

for _d in (DATA_DIR, REPORTS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# 常用文件路径(原散落在各模块的常量)
WEIGHTS_PATH = REPORTS_DIR / "event_weights.json"
ML_MODEL_PATH = DATA_DIR / "ml_model.txt"
ML_EVAL_DIR = REPORTS_DIR  # ml_eval_*.json 与其他报告同目录
