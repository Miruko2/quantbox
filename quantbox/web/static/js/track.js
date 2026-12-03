/* ---------- 榜单追踪 ---------- */
let trData = null;
async function loadTrack() {
  try {
    trData = await fetch("/api/track-record").then(r=>r.ok?r.json():null);
  } catch (e) { trData = null; }
  if (!trData) {
    $("#tr-rolling").innerHTML = `<div class="empty">暂无追踪数据, 先在任务中心跑"榜单追踪"或命令行: python -m quantbox.cli track-record</div>`;
    $("#tr-periods").innerHTML = "";
    return;
  }
  // 滚动统计表
  const rolling = trData.rolling || {};
  const tracks = Object.entries(rolling).filter(([_,s]) => (s.n_periods_5||0) + (s.n_periods_20||0) > 0);
  if (!tracks.length) {
    $("#tr-rolling").innerHTML = `<div class="empty">无有效追踪记录</div>`;
  } else {
    $("#tr-rolling").innerHTML = `<table><tr>
      <th class="left">榜单</th><th>T+5期数</th><th>T+5胜率</th><th>T+5平均超额</th>
      <th>T+20期数</th><th>T+20胜率</th><th>T+20平均超额</th></tr>` +
      tracks.map(([t, s]) => `<tr>
        <td class="left"><b>${esc(t)}</b></td>
        <td>${s.n_periods_5||0}</td>
        <td>${s.win_rate_5!=null ? (s.win_rate_5*100).toFixed(0)+"%" : "-"}</td>
        <td class="${cls(s.avg_exc_5)}">${s.avg_exc_5!=null ? pct(s.avg_exc_5) : "-"}</td>
        <td>${s.n_periods_20||0}</td>
        <td>${s.win_rate_20!=null ? (s.win_rate_20*100).toFixed(0)+"%" : "-"}</td>
        <td class="${cls(s.avg_exc_20)}">${s.avg_exc_20!=null ? pct(s.avg_exc_20) : "-"}</td>
      </tr>`).join("") + "</table>";
  }
  // 每期超额柱状图
  const periods = (trData.by_period || []).filter(p => p.exc5 != null || p.exc20 != null);
  if (!periods.length) {
    $("#tr-periods").innerHTML = `<div class="empty">无已到期的追踪记录(T+5/T+20 未到期或数据缺失)</div>`;
    return;
  }
  const c = chart("tr-periods");
  if (c) c.clear();
  // 按 track 分组, 每组 T+5/T+20 两柱
  const allTracks = [...new Set(periods.map(p=>p.track))];
  const xData = periods.map(p => `${p.date.slice(4)}|${p.track}`);
  c.setOption({
    tooltip: {trigger: "axis", axisPointer: {type: "shadow"}},
    legend: {data: ["T+5超额", "T+20超额"], textStyle:{color:"#8b949e"}},
    grid: {left: 60, right: 20, top: 40, bottom: 60},
    xAxis: {type: "category", data: xData, axisLabel: {color:"#8b949e", rotate: 35, fontSize: 10}, axisLine:{lineStyle:{color:"#30363d"}}},
    yAxis: {type: "value", axisLabel: {color:"#8b949e", formatter: v => (v*100).toFixed(0)+"%"}, splitLine:{lineStyle:{color:"#21262d"}}},
    dataZoom: [{type:"inside"}, {type:"slider", height:18, bottom:0}],
    series: [
      {name:"T+5超额", type:"bar", data: periods.map(p => p.exc5),
        itemStyle: {color: p => p.value>=0 ? "#3fb950" : "#f85149"}},
      {name:"T+20超额", type:"bar", data: periods.map(p => p.exc20),
        itemStyle: {color: p => p.value>=0 ? "rgba(63,185,80,.5)" : "rgba(248,81,73,.5)"}},
    ],
  }, true);
  // 点击柱子展开逐股明细
  c.off("click");
  c.on("click", params => {
    const p = periods[params.dataIndex];
    if (!p) return;
    const detail = (p.detail||[]).map(d => {
      const r5 = d.ret5!=null ? pct(d.ret5) : "-";
      const e5 = d.exc5!=null ? pct(d.exc5) : "-";
      const r20 = d.ret20!=null ? pct(d.ret20) : "(未到期)";
      const e20 = d.exc20!=null ? pct(d.exc20) : "(未到期)";
      return `<tr><td class="left">${esc(d.symbol)}</td><td>${fmt(d.entry,2)}</td>
        <td class="${cls(d.ret5)}">${r5}</td><td class="${cls(d.exc5)}">${e5}</td>
        <td class="${cls(d.ret20)}">${r20}</td><td class="${cls(d.exc20)}">${e20}</td></tr>`;
    }).join("");
    let box = document.getElementById("tr-detail");
    if (!box) {
      box = document.createElement("div"); box.id = "tr-detail";
      box.style.cssText = "position:fixed;top:80px;right:20px;z-index:1000;background:#0d1117;border:1px solid #30363d;border-radius:8px;padding:14px;max-width:560px;max-height:70vh;overflow-y:auto;box-shadow:0 8px 24px rgba(0,0,0,.4)";
      document.body.appendChild(box);
    }
    box.innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
        <b>${esc(p.date)} [${esc(p.track)}] n=${p.n}</b>
        <button class="btn ghost" style="padding:2px 8px" onclick="document.getElementById('tr-detail').remove()">×</button>
      </div>
      <table style="font-size:12px"><tr><th class="left">代码</th><th>入场价</th>
        <th>T+5收益</th><th>T+5超额</th><th>T+20收益</th><th>T+20超额</th></tr>${detail}</table>`;
  });
  // B9: ML IC 衰减曲线
  loadMLIcChart();
}

async function loadMLIcChart() {
  const warnEl = document.getElementById("tr-ic-warn");
  const c = chart("tr-ic");
  let d;
  try { d = await api("/api/ml-ic-history"); }
  catch (e) { d = {dates: [], ics: [], suggest_retrain: false}; }
  if (!d || !d.dates || !d.dates.length) {
    c.clear();
    c.setOption({title:{text:"暂无 IC 历史(跑 screen 落盘预测 + track-record 回填后积累)",left:"center",top:"middle",textStyle:{color:"#8b949e",fontSize:13}}});
    if (warnEl) warnEl.style.display = "none";
    return;
  }
  if (warnEl) warnEl.style.display = d.suggest_retrain ? "inline" : "none";
  const ics = d.ics.map(v => v == null ? null : +(+v).toFixed(4));
  c.setOption({
    grid: {left: 50, right: 20, top: 20, bottom: 50},
    tooltip: {trigger: "axis", formatter: p => `${p[0].axisValue}<br/>RankIC: ${p[0].data==null?'-':(+p[0].data*100).toFixed(2)+'%'}`},
    xAxis: {type: "category", data: d.dates, axisLabel: {color:"#8b949e", rotate: 30, fontSize: 10}, axisLine:{lineStyle:{color:"#30363d"}}},
    yAxis: {type: "value", axisLabel: {color:"#8b949e", formatter: v => (v*100).toFixed(0)+"%"}, splitLine:{lineStyle:{color:"#21262d"}}},
    series: [{
      name: "RankIC", type: "line", data: ics, showSymbol: true, symbolSize: 6,
      lineStyle: {color: "#58a6ff", width: 2},
      itemStyle: {color: p => p.value == null ? "#8b949e" : (p.value >= 0 ? "#3fb950" : "#f85149")},
      markLine: {silent: true, symbol: "none", lineStyle: {color: "#30363d", type: "dashed"}, data: [{yAxis: 0}]},
    }],
  }, true);
}
loaders.track = loadTrack;
