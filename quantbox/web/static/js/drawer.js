/* ---------- D3: 个股详情抽屉 ---------- */
let sdSymbol = "";
function closeStockDrawer() { $("#stock-drawer").style.display = "none"; }
async function openStockDrawer(symbol) {
  if (!symbol) return;
  sdSymbol = symbol;
  $("#stock-drawer").style.display = "block";
  $("#sd-title").textContent = `个股详情 · ${symbol}`;
  $("#sd-events").innerHTML = `<div class="empty">加载中...</div>`;
  $("#sd-history").innerHTML = `<div class="empty">加载中...</div>`;
  $("#sd-news").innerHTML = `<div class="empty">加载中...</div>`;
  // 1. K线(复用 /api/kline ashare, 120根)
  try {
    const kd = await api(`/api/kline?market=ashare&symbol=${encodeURIComponent(symbol)}&timeframe=1d&bars=120`);
    renderDrawerKline(kd.bars);
  } catch (e) {
    $("#sd-kline").innerHTML = `<div class="empty">K线加载失败: ${esc(e.message)}</div>`;
  }
  // 2. 详情聚合(事件/历史/新闻)
  try {
    const d = await api(`/api/stock-detail?symbol=${encodeURIComponent(symbol)}`);
    renderDrawerEvents(d.events || []);
    renderDrawerHistory(d.picks_history || []);
    renderDrawerNews(d.news || []);
  } catch (e) {
    $("#sd-events").innerHTML = `<div class="empty">详情加载失败: ${esc(e.message)}</div>`;
  }
}
function renderDrawerKline(bars) {
  if (!bars || !bars.length) { $("#sd-kline").innerHTML = `<div class="empty">无K线数据</div>`; return; }
  const c = chart("sd-kline");
  const dts = bars.map(b=>b.dt);
  const closes = bars.map(b=>b.close);
  const ma20 = calcMA(closes, 20), ma60 = calcMA(closes, 60);
  c.setOption({
    animation: false,
    grid: {left:50, right:10, top:10, bottom:50},
    tooltip: {trigger:"axis", axisPointer:{type:"cross"}},
    xAxis: {type:"category", data:dts, axisLabel:{color:"#8b949e",rotate:35,fontSize:9}, axisLine:{lineStyle:{color:"#30363d"}}},
    yAxis: {type:"value", scale:true, axisLabel:{color:"#8b949e"}, splitLine:{lineStyle:{color:"#21262d"}}},
    dataZoom: [{type:"inside"}, {type:"slider", height:14, bottom:0}],
    series: [
      {name:"K线", type:"candlestick", data: bars.map(b=>[b.open,b.close,b.low,b.high]),
        itemStyle:{color:"#3fb950", color0:"#f85149", borderColor:"#3fb950", borderColor0:"#f85149"}},
      {name:"MA20", type:"line", data:ma20, showSymbol:false, lineStyle:{color:"#d29922",width:1}},
      {name:"MA60", type:"line", data:ma60, showSymbol:false, lineStyle:{color:"#a371f7",width:1}},
    ],
  }, true);
}
function renderDrawerEvents(events) {
  if (!events.length) { $("#sd-events").innerHTML = `<div class="empty">暂无事件记录</div>`; return; }
  // 按日期降序
  events.sort((a,b) => (b.date||"").localeCompare(a.date||""));
  $("#sd-events").innerHTML = `<table style="font-size:12px"><tr><th class="left">日期</th><th class="left">来源</th><th class="left">事件</th></tr>` +
    events.map(e => `<tr><td class="left" style="white-space:nowrap">${esc(e.date||"-")}</td>
      <td class="left" style="color:var(--muted)">${esc(e.source||"")}</td>
      <td class="left">${esc(e.tag||"")}</td></tr>`).join("") + "</table>";
}
function renderDrawerHistory(history) {
  if (!history.length) { $("#sd-history").innerHTML = `<div class="empty">暂无入选记录</div>`; return; }
  $("#sd-history").innerHTML = history.map(h => {
    const entries = (h.entries||[]).map(e => `<span class="tag" style="margin:2px">${esc(e.track)} ${e.score!=null?'· '+e.score:''} ${e.action?'· '+esc(e.action):''}</span>`).join(" ");
    return `<div style="margin-bottom:8px"><b>${esc(h.date)}</b> ${entries}</div>`;
  }).join("");
}
function renderDrawerNews(news) {
  if (!news.length) { $("#sd-news").innerHTML = `<div class="empty">暂无新闻(接口可能不可用)</div>`; return; }
  $("#sd-news").innerHTML = news.map(n => `<div style="margin-bottom:8px;font-size:13px">
    <span style="color:var(--muted)">${esc(n.dt)}</span> <b>${esc(n.title)}</b>
    <span style="color:var(--muted);font-size:11px"> ${esc(n.source||"")}</span></div>`).join("");
}
// 抽屉的"查看完整K线"按钮 → 跳行情图表页
document.getElementById("sd-goto-chart").onclick = () => {
  if (sdSymbol) { closeStockDrawer(); gotoChart(sdSymbol, "ashare"); }
};
