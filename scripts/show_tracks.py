"""打印最新选股报告的四榜摘要。"""
import json
from pathlib import Path

files = sorted(Path("reports").glob("screen_*.json"), reverse=True)
d = json.load(open(files[0], encoding="utf-8"))
print(f"报告 {d['date']} | 校准权重: {d.get('calibrated')} | 综合榜 {len(d['picks'])} 只")

print("\n== 综合榜 Top10 ==")
for p in d["picks"][:10]:
    print(f"  {p['symbol']} {p['name']:<6} 总分{p['score']:>6} (技{p['tech_score']:>5} 事{p['event_score']:+.1f}) "
          f"位置{(p['pos_250d'] or 0):.0%} | {(p['event_tags'] or '-')[:40]}")

for key, label in (("tech", "技术启动榜"), ("smart", "聪明钱榜"), ("forecast", "业绩预增榜")):
    tr = (d.get("tracks") or {}).get(key) or {}
    rows = tr.get("rows") or []
    print(f"\n== {tr.get('title', label)} ({len(rows)}只) ==")
    for r in rows[:10]:
        if key == "forecast":
            print(f"  {r['symbol']} {r['name']:<6} {r['ftype']}{r['change_pct']:+.0f}% 公告{r['notice_date']} "
                  f"位置{(r['pos_250d'] or 0):.0%}")
        else:
            detail = (r.get("detail") or "")[:46]
            print(f"  {r['symbol']} {r['name']:<6} 分{r['score']:>6} 位置{(r['pos_250d'] or 0):.0%} | {detail}")
