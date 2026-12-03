"""打印最新一期事件研究统计摘要。"""
import json
import sys
from pathlib import Path

files = sorted(Path("reports").glob("event_study_*.json"), reverse=True)
if not files:
    sys.exit("无事件研究报告")
d = json.load(open(files[0], encoding="utf-8"))
print(f"报告: {files[0].name} | 事件数: {d['num_events']}")
print(f"{'信号':<20}{'n':>6}{'原始10日':>10}{'调整后':>9}{'胜率':>7}{'t':>7}")
print("-" * 60)
for s in d["stats"]:
    def _f(v, pct=True):
        if v is None:
            return "-"
        return f"{v * 100:+.2f}%" if pct else f"{v:.1f}"
    print(
        f"{s['key']:<20}{s.get('n', 0):>6}"
        f"{_f(s.get('exc10_mean')):>10}{_f(s.get('adj10_mean')):>9}"
        f"{_f(s.get('adj10_win')):>7}{_f(s.get('adj10_t'), False):>7}"
    )
print("\n校准权重:", json.dumps(d["derived_weights"], ensure_ascii=False))
